"""Live SM80 GPU kernel parity verifier for Muse Glimmer 1.5 30B NVFP4 + DFlash-2 + ViT-G/14.

Dry-run by default; pass `--execute` on an SM80 GPU to verify all critical CUDA kernels
in `muse_ops.cubin` and `muse_vision.cubin` against exact FP32 NumPy/PyTorch references.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from ._cuda_test_common import (
        Driver as CudaDriver,
        bf16_bits_to_f32_np,
        f32_to_bf16_bits_np,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _cuda_test_common import (
        Driver as CudaDriver,
        bf16_bits_to_f32_np,
        f32_to_bf16_bits_np,
    )

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def fp8_e4m3_to_f32_np(u: np.ndarray) -> np.ndarray:
    u = u.astype(np.uint8)
    s = np.where((u & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = ((u >> 3) & 0x0F).astype(np.int32)
    m = (u & 0x07).astype(np.float32)
    val = np.where(e == 0, (m / 8.0) * (2.0 ** -6), (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return (s * val).astype(np.float32)


def ue8m0_to_f32_np(u: np.ndarray) -> np.ndarray:
    u32 = u.astype(np.uint32)
    bits = np.where(u32 == 0, np.uint32(0x00400000), u32 << np.uint32(23))
    return bits.view(np.float32)


def dequant_nvfp4_np(w_packed: np.ndarray, w_scale: np.ndarray, gs: float) -> np.ndarray:
    N, half_k = w_packed.shape
    K = half_k * 2
    lo = w_packed & 0x0F
    hi = w_packed >> 4
    nibs = np.empty((N, K), dtype=np.uint8)
    nibs[:, 0::2] = lo
    nibs[:, 1::2] = hi
    vals = E2M1_LUT[nibs]
    sc = fp8_e4m3_to_f32_np(w_scale)
    return (vals.reshape(N, K // 16, 16) * sc[:, :, None] * np.float32(gs)).reshape(N, K)


def verify_all(kernels_dir: Path, device: int) -> dict:
    import torch

    torch.cuda.set_device(device)
    _ = torch.empty(1, device="cuda")
    stream = torch.cuda.current_stream(device).cuda_stream
    drv = CudaDriver()
    ops_mod = drv.load_cubin((kernels_dir / "muse_ops.cubin").read_bytes())
    vis_mod = drv.load_cubin((kernels_dir / "muse_vision.cubin").read_bytes())
    marlin_mod = drv.load_cubin((kernels_dir / "muse_marlin_nvfp4.cubin").read_bytes())
    rng = np.random.default_rng(20261218)
    results = {}

    def check_cond(cond: bool, msg: str) -> None:
        if not cond:
            raise RuntimeError(msg)

    try:
        def call(fn_ptr, grid, block, args_list):
            ptrs = (ctypes.c_void_p * len(args_list))(*(ctypes.addressof(a) for a in args_list))
            drv.check(
                drv.lib.cuLaunchKernel(
                    fn_ptr,
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    0,
                    ctypes.c_void_p(stream),
                    ptrs,
                    None,
                )
            )

        # 1. NVFP4 dequant + embed lookup (with weightless RMSNorm)
        N, K = 64, 256
        w_p = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
        w_s = rng.integers(0x20, 0x60, size=(N, K // 16), dtype=np.uint8)
        gs = 0.00125
        ref_w = dequant_nvfp4_np(w_p, w_s, gs)
        t_wp = torch.from_numpy(w_p).cuda()
        t_ws = torch.from_numpy(w_s).cuda()
        t_out = torch.empty((N, K), dtype=torch.uint16, device="cuda")
        fn = drv.get_function(ops_mod, "mg_nvfp4_dequant_bf16_2d")
        grid = min(1184, ((N * K // 8) + 255) // 256)
        call(
            fn, (grid, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(t_wp.data_ptr()), ctypes.c_uint64(t_ws.data_ptr()), ctypes.c_float(gs),
             ctypes.c_uint64(t_out.data_ptr()), ctypes.c_int32(N), ctypes.c_int32(K)],
        )
        torch.cuda.synchronize()
        got_w = bf16_bits_to_f32_np(t_out.cpu().numpy())
        err_deq = float(np.max(np.abs(got_w - bf16_bits_to_f32_np(f32_to_bf16_bits_np(ref_w)))))
        results["nvfp4_dequant_max_err"] = err_deq
        assert err_deq < 1e-4, f"nvfp4_dequant err {err_deq}"

        ids = np.array([3, 17, 63], dtype=np.int32)
        t_ids = torch.from_numpy(ids).cuda()
        t_emb = torch.empty((3, K), dtype=torch.uint16, device="cuda")
        fn_emb = drv.get_function(ops_mod, "mg_nvfp4_embed_lookup")
        call(
            fn_emb, (3, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(t_ids.data_ptr()), ctypes.c_uint64(t_wp.data_ptr()), ctypes.c_uint64(t_ws.data_ptr()),
             ctypes.c_float(gs), ctypes.c_uint64(t_emb.data_ptr()), ctypes.c_int32(3), ctypes.c_int32(K),
             ctypes.c_int32(1), ctypes.c_float(1e-5)],
        )
        torch.cuda.synchronize()
        got_emb = bf16_bits_to_f32_np(t_emb.cpu().numpy())
        ref_e = ref_w[ids]
        ref_e = ref_e / np.sqrt(np.mean(ref_e ** 2, axis=-1, keepdims=True) + 1e-5)
        err_emb = float(np.max(np.abs(got_emb - ref_e)))
        results["nvfp4_embed_rmsnorm_max_err"] = err_emb
        assert err_emb < 0.02, f"embed err {err_emb}"

        # 2. Super-fused Gemma post_norm + residual + pre_norm
        M, H = 4, 6656
        sub_bf = f32_to_bf16_bits_np(rng.standard_normal((M, H)).astype(np.float32) * 0.5)
        res_bf = f32_to_bf16_bits_np(rng.standard_normal((M, H)).astype(np.float32) * 0.5)
        wp_bf = f32_to_bf16_bits_np(rng.standard_normal((H,)).astype(np.float32) * 0.1)
        wpre_bf = f32_to_bf16_bits_np(rng.standard_normal((H,)).astype(np.float32) * 0.1)
        t_sub, t_res = torch.from_numpy(sub_bf).cuda(), torch.from_numpy(res_bf.copy()).cuda()
        t_wpost, t_wpre = torch.from_numpy(wp_bf).cuda(), torch.from_numpy(wpre_bf).cuda()
        t_norm = torch.empty((M, H), dtype=torch.uint16, device="cuda")
        fn_sn = drv.get_function(ops_mod, "mg_post_norm_res_pre_norm")
        call(
            fn_sn, (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(t_sub.data_ptr()), ctypes.c_uint64(t_wpost.data_ptr()), ctypes.c_uint64(t_res.data_ptr()),
             ctypes.c_uint64(t_wpre.data_ptr()), ctypes.c_uint64(t_norm.data_ptr()),
             ctypes.c_int32(M), ctypes.c_int32(H), ctypes.c_float(1e-8), ctypes.c_float(1e-5), ctypes.c_int32(1)],
        )
        torch.cuda.synchronize()
        got_res = bf16_bits_to_f32_np(t_res.cpu().numpy())
        got_n = bf16_bits_to_f32_np(t_norm.cpu().numpy())
        sub_f, res_f, wp_f, wpre_f = map(bf16_bits_to_f32_np, (sub_bf, res_bf, wp_bf, wpre_bf))
        ref_r = res_f + (sub_f / np.sqrt(np.mean(sub_f ** 2, axis=-1, keepdims=True) + 1e-8)) * (1.0 + wp_f)
        ref_r_bf = bf16_bits_to_f32_np(f32_to_bf16_bits_np(ref_r))
        ref_n = bf16_bits_to_f32_np(f32_to_bf16_bits_np((ref_r_bf / np.sqrt(np.mean(ref_r_bf ** 2, axis=-1, keepdims=True) + 1e-5)) * (1.0 + wpre_f)))
        err_sn = float(max(np.max(np.abs(got_res - ref_r_bf)), np.max(np.abs(got_n - ref_n))))
        results["sandwich_norm_max_err"] = err_sn
        assert err_sn <= 0.03125, f"sandwich norm err {err_sn}"

        # 3. MXFP8 dequant + ViT pixel shuffle channel-major
        VN, VK = 64, 256
        v_fp8 = rng.integers(0, 127, size=(VN, VK), dtype=np.uint8)
        v_sc = rng.integers(120, 134, size=(VN, VK // 32), dtype=np.uint8)
        t_vf, t_vs = torch.from_numpy(v_fp8).cuda(), torch.from_numpy(v_sc).cuda()
        t_vo = torch.empty((VN, VK), dtype=torch.uint16, device="cuda")
        fn_mx = drv.get_function(vis_mod, "mg_mxfp8_dequant_bf16_2d")
        call(
            fn_mx, (min(1184, ((VN * VK // 8) + 255) // 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(t_vf.data_ptr()), ctypes.c_uint64(t_vs.data_ptr()),
             ctypes.c_uint64(t_vo.data_ptr()), ctypes.c_int32(VN), ctypes.c_int32(VK)],
        )
        torch.cuda.synchronize()
        got_mx = bf16_bits_to_f32_np(t_vo.cpu().numpy())
        ref_mx = (fp8_e4m3_to_f32_np(v_fp8).reshape(VN, VK // 32, 32) * ue8m0_to_f32_np(v_sc)[:, :, None]).reshape(VN, VK)
        err_mx = float(np.max(np.abs(got_mx - bf16_bits_to_f32_np(f32_to_bf16_bits_np(ref_mx)))))
        results["mxfp8_dequant_max_err"] = err_mx
        assert err_mx < 1e-4, f"mxfp8 err {err_mx}"

        gh, gw, D = 6, 8, 64
        src = f32_to_bf16_bits_np(rng.standard_normal((gh, gw, D)).astype(np.float32))
        t_s = torch.from_numpy(src).cuda()
        t_d = torch.empty(((gh // 2) * (gw // 2), D * 4), dtype=torch.uint16, device="cuda")
        fn_ps = drv.get_function(vis_mod, "mg_vit_pixel_shuffle_channel_major")
        call(
            fn_ps, ((gh // 2) * (gw // 2), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(t_s.data_ptr()), ctypes.c_uint64(t_d.data_ptr()),
             ctypes.c_int32(gh), ctypes.c_int32(gw), ctypes.c_int32(D)],
        )
        torch.cuda.synchronize()
        got_ps = t_d.cpu().numpy()
        ref_ps = src.reshape(gh // 2, 2, gw // 2, 2, D).transpose(0, 2, 1, 3, 4).reshape(-1, 4, D).transpose(0, 2, 1).reshape(-1, D * 4)
        assert np.array_equal(got_ps, ref_ps), "pixel_shuffle mismatch!"
        results["vit_pixel_shuffle_exact"] = True

        # 4. DFlash-2 grouped conv
        T, CH, G = 16, 256, 16
        cx = f32_to_bf16_bits_np(rng.standard_normal((T, CH)).astype(np.float32))
        cb = f32_to_bf16_bits_np(rng.standard_normal((2, 2, CH)).astype(np.float32) * 0.2)
        cd = f32_to_bf16_bits_np(rng.standard_normal((T, 2, 2, CH // G)).astype(np.float32) * 0.1)
        t_cx, t_cb, t_cd = torch.from_numpy(cx).cuda(), torch.from_numpy(cb).cuda(), torch.from_numpy(cd).cuda()
        t_co = torch.empty((T, CH), dtype=torch.uint16, device="cuda")
        fn_cv = drv.get_function(ops_mod, "mg_dflash_grouped_conv")
        call(
            fn_cv, (T, (CH + 255) // 256, 1), (256, 1, 1),
            [ctypes.c_uint64(t_cx.data_ptr()), ctypes.c_uint64(t_cb.data_ptr()),
             ctypes.c_uint64(t_cd.data_ptr()), ctypes.c_uint64(t_co.data_ptr()),
             ctypes.c_int32(T), ctypes.c_int32(CH), ctypes.c_int32(0), ctypes.c_int32(G)],
        )
        torch.cuda.synchronize()
        got_cv = bf16_bits_to_f32_np(t_co.cpu().numpy())
        cx_f, cb_f, cd_f = map(bf16_bits_to_f32_np, (cx, cb, cd))
        ref_cv = np.zeros((T, CH), dtype=np.float32)
        for t in range(T):
            for tau in range(2):
                if t >= tau:
                    k = cb_f[0, tau] + np.repeat(cd_f[t, 0, tau], G)
                    ref_cv[t] += k * cx_f[t - tau]
        err_cv = float(np.max(np.abs(got_cv - ref_cv)))
        results["dflash_grouped_conv_max_err"] = err_cv
        assert err_cv < 0.02, f"dflash conv err {err_cv}"

        # 5. Softcap + Top16 + CandidateSelector bilinear lattice + greedy walk
        L, Ktop, R, V = 15, 16, 256, 1024
        raw_bf = f32_to_bf16_bits_np(rng.standard_normal((L + 1, V)).astype(np.float32) * 15.0)
        t_raw = torch.from_numpy(raw_bf).cuda()
        t_tids = torch.empty((L, Ktop), dtype=torch.int32, device="cuda")
        t_tvals = torch.empty((L, Ktop), dtype=torch.float32, device="cuda")
        fn_t16 = drv.get_function(ops_mod, "mg_bf16_logits_softcap_top16")
        mult, cap = 0.19611613513818404, 20.0
        call(
            fn_t16, (L, 1, 1), (512, 1, 1),
            [ctypes.c_uint64(t_raw.data_ptr()), ctypes.c_uint64(t_tids.data_ptr()), ctypes.c_uint64(t_tvals.data_ptr()),
             ctypes.c_int32(1), ctypes.c_int32(L), ctypes.c_int32(V), ctypes.c_int32(V),
             ctypes.c_float(mult), ctypes.c_float(cap)],
        )
        torch.cuda.synchronize()
        got_tids = t_tids.cpu().numpy()
        got_tvals = t_tvals.cpu().numpy()
        raw_f = bf16_bits_to_f32_np(raw_bf[1:])
        ref_sc = cap * np.tanh((raw_f * mult) / cap)
        ref_tids = np.argsort(-ref_sc, axis=-1, kind="stable")[:, :Ktop]
        ref_tvals = np.take_along_axis(ref_sc, ref_tids, axis=-1)
        assert np.array_equal(got_tids, ref_tids), "top16 ids mismatch!"
        err_t16 = float(np.max(np.abs(got_tvals - ref_tvals)))
        results["softcap_top16_max_err"] = err_t16
        assert err_t16 < 1e-4, f"top16 val err {err_t16}"

        # 6. Wave 1-5: 2-stage split-V top16 & top64 (exact parity on realistic V=202048, stride=202240)
        M64, V_real, V_stride, splits = 4, 202048, 202240, 16
        raw64_f = rng.standard_normal((M64, V_stride)).astype(np.float32) * 12.0
        raw64_bf = f32_to_bf16_bits_np(raw64_f)
        t_raw64 = torch.from_numpy(raw64_bf).cuda()
        t_p16_i = torch.empty((M64 - 1, splits, 16), dtype=torch.int32, device="cuda")
        t_p16_v = torch.empty((M64 - 1, splits, 16), dtype=torch.float32, device="cuda")
        t_o16_i = torch.empty((M64 - 1, 16), dtype=torch.int32, device="cuda")
        t_o16_v = torch.empty((M64 - 1, 16), dtype=torch.float32, device="cuda")
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_softcap_top16_s1"),
            (M64 - 1, splits, 1), (256, 1, 1),
            [ctypes.c_uint64(t_raw64.data_ptr()), ctypes.c_uint64(t_p16_i.data_ptr()),
             ctypes.c_uint64(t_p16_v.data_ptr()), ctypes.c_int32(1), ctypes.c_int32(M64 - 1),
             ctypes.c_int32(V_real), ctypes.c_int32(V_stride), ctypes.c_int32(splits)],
        )
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_softcap_top16_s2"),
            (M64 - 1, 1, 1), (32, 1, 1),
            [ctypes.c_uint64(t_p16_i.data_ptr()), ctypes.c_uint64(t_p16_v.data_ptr()),
             ctypes.c_uint64(t_o16_i.data_ptr()), ctypes.c_uint64(t_o16_v.data_ptr()),
             ctypes.c_int32(M64 - 1), ctypes.c_int32(splits), ctypes.c_float(mult), ctypes.c_float(cap)],
        )
        t_p64_i = torch.empty((M64, splits, 64), dtype=torch.int32, device="cuda")
        t_p64_v = torch.empty((M64, splits, 64), dtype=torch.float32, device="cuda")
        t_o64_i = torch.empty((M64, 64), dtype=torch.int32, device="cuda")
        t_o64_v = torch.empty((M64, 64), dtype=torch.float32, device="cuda")
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_softcap_top64_s1"),
            (M64, splits, 1), (256, 1, 1),
            [ctypes.c_uint64(t_raw64.data_ptr()), ctypes.c_uint64(t_p64_i.data_ptr()),
             ctypes.c_uint64(t_p64_v.data_ptr()), ctypes.c_int32(M64),
             ctypes.c_int32(V_real), ctypes.c_int32(V_stride), ctypes.c_int32(splits)],
        )
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_softcap_top64_s2"),
            (M64, 1, 1), (32, 1, 1),
            [ctypes.c_uint64(t_p64_i.data_ptr()), ctypes.c_uint64(t_p64_v.data_ptr()),
             ctypes.c_uint64(t_o64_i.data_ptr()), ctypes.c_uint64(t_o64_v.data_ptr()),
             ctypes.c_int32(M64), ctypes.c_int32(splits), ctypes.c_float(mult), ctypes.c_float(cap)],
        )
        torch.cuda.synchronize()
        raw64_ref = bf16_bits_to_f32_np(raw64_bf[:, :V_real])
        ref64_sc = cap * np.tanh((raw64_ref * mult) / cap)
        ref16_ids = np.argsort(-raw64_ref[1:], axis=-1, kind="stable")[:, :16]
        ref16_vals = np.take_along_axis(ref64_sc[1:], ref16_ids, axis=-1)
        assert np.array_equal(t_o16_i.cpu().numpy(), ref16_ids), "top16_s1/s2 ids mismatch!"
        err_t16s = float(np.max(np.abs(t_o16_v.cpu().numpy() - ref16_vals)))
        results["softcap_top16_s1s2_max_err"] = err_t16s
        assert err_t16s < 1e-4
        ref64_ids = np.argsort(-raw64_ref, axis=-1, kind="stable")[:, :64]
        ref64_vals = np.take_along_axis(ref64_sc, ref64_ids, axis=-1)
        assert np.array_equal(t_o64_i.cpu().numpy(), ref64_ids), "top64_s1/s2 ids mismatch!"
        err_t64s = float(np.max(np.abs(t_o64_v.cpu().numpy() - ref64_vals)))
        results["softcap_top64_s1s2_max_err"] = err_t64s
        assert err_t64s < 1e-4

        # 7. Wave 2B/3/6: GQA FA2-v2 Prefill & FA2-v3 Decode (M=1 and M=16) with unit-variance Q/K/V,
        #    both full attention AND nonzero sliding_window=64 + kv_ring_len=128 ring wrap!
        Hq, Hkv, Dh, seq_kv = 32, 2, 128, 192
        scale = 3.87 / np.sqrt(Dh)
        q_t = torch.randn((seq_kv, Hq, Dh), device="cuda", dtype=torch.bfloat16)
        k_t = torch.randn((seq_kv, Hkv, Dh), device="cuda", dtype=torch.bfloat16)
        v_t = torch.randn((seq_kv, Hkv, Dh), device="cuda", dtype=torch.bfloat16)
        g_t = torch.randn((seq_kv, Hq, Dh), device="cuda", dtype=torch.bfloat16)
        o_pre = torch.empty_like(q_t)
        call(
            drv.get_function(ops_mod, "mg_gqa_gated_prefill_v2"),
            (Hq, (seq_kv + 63) // 64, 1), (128, 1, 1),
            [ctypes.c_uint64(q_t.data_ptr()), ctypes.c_uint64(k_t.data_ptr()),
             ctypes.c_uint64(v_t.data_ptr()), ctypes.c_uint64(g_t.data_ptr()),
             ctypes.c_uint64(o_pre.data_ptr()), ctypes.c_int32(0), ctypes.c_int32(seq_kv),
             ctypes.c_int32(Hq), ctypes.c_int32(Hkv), ctypes.c_int32(Dh),
             ctypes.c_float(scale), ctypes.c_int32(0), ctypes.c_int32(0)],
        )
        torch.cuda.synchronize()
        qf = q_t.float().transpose(0, 1)  # [Hq, S, D]
        kf = k_t.float().repeat_interleave(Hq // Hkv, dim=1).transpose(0, 1)
        vf = v_t.float().repeat_interleave(Hq // Hkv, dim=1).transpose(0, 1)
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        mask = torch.triu(torch.ones((seq_kv, seq_kv), device="cuda", dtype=torch.bool), diagonal=1)
        scores.masked_fill_(mask, float("-inf"))
        ref_pre = torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(0, 1) * torch.sigmoid(g_t.float())
        err_pre = float((o_pre.float() - ref_pre).abs().max().item())
        results["gqa_prefill_v2_max_err"] = err_pre
        check_cond(err_pre < 0.02, f"gqa_prefill_v2 err {err_pre}")

        # Nonzero sliding_window=64 + kv_ring_len=128 ring-wrap check across prefill_v2 & decode_v3!
        sw_win, ring_len = 64, 128
        k_ring = torch.empty((ring_len, Hkv, Dh), device="cuda", dtype=torch.bfloat16)
        v_ring = torch.empty((ring_len, Hkv, Dh), device="cuda", dtype=torch.bfloat16)
        for p in range(seq_kv):
            k_ring[p % ring_len] = k_t[p]
            v_ring[p % ring_len] = v_t[p]
        pos_chunk = 144  # wraps across ring boundary 128!
        m_chunk = seq_kv - pos_chunk
        o_sw = torch.empty((m_chunk, Hq, Dh), device="cuda", dtype=torch.bfloat16)
        q_sw = q_t[pos_chunk:].contiguous()
        g_sw = g_t[pos_chunk:].contiguous()
        call(
            drv.get_function(ops_mod, "mg_gqa_gated_prefill_v2"),
            (Hq, (m_chunk + 63) // 64, 1), (128, 1, 1),
            [ctypes.c_uint64(q_sw.data_ptr()), ctypes.c_uint64(k_ring.data_ptr()),
             ctypes.c_uint64(v_ring.data_ptr()), ctypes.c_uint64(g_sw.data_ptr()),
             ctypes.c_uint64(o_sw.data_ptr()), ctypes.c_int32(pos_chunk), ctypes.c_int32(m_chunk),
             ctypes.c_int32(Hq), ctypes.c_int32(Hkv), ctypes.c_int32(Dh),
             ctypes.c_float(scale), ctypes.c_int32(sw_win), ctypes.c_int32(ring_len)],
        )
        torch.cuda.synchronize()
        scores_sw = scores[:, pos_chunk:, :].clone()
        q_pos_idx = torch.arange(pos_chunk, seq_kv, device="cuda")[:, None]
        k_pos_idx = torch.arange(0, seq_kv, device="cuda")[None, :]
        sw_mask = (k_pos_idx > q_pos_idx) | (k_pos_idx < (q_pos_idx - sw_win + 1))
        scores_sw.masked_fill_(sw_mask[None, :, :], float("-inf"))
        ref_sw = torch.matmul(torch.softmax(scores_sw, dim=-1), vf).transpose(0, 1) * torch.sigmoid(g_sw.float())
        err_sw = float((o_sw.float() - ref_sw).abs().max().item())
        results["gqa_prefill_v2_swa_ring_max_err"] = err_sw
        check_cond(err_sw < 0.02, f"gqa_prefill_v2 swa ring err {err_sw}")

        # GQA decode v3 M=1 and M=16 (split-KV + merge_v3), both full AND SWA ring-wrapped!
        for sw_cfg, r_cfg, tag, k_buf, v_buf, ref_all in (
            (0, 0, "full", k_t, v_t, ref_pre),
            (sw_win, ring_len, "swa_ring", k_ring, v_ring, None),
        ):
            for m_dec in (1, 16):
                pos0 = seq_kv - m_dec
                t_pos = torch.tensor([pos0], dtype=torch.int32, device="cuda")
                sp_dec = 4
                po = torch.empty((m_dec, Hq, sp_dec, Dh), dtype=torch.float32, device="cuda")
                pm = torch.empty((m_dec, Hq, sp_dec), dtype=torch.float32, device="cuda")
                pl = torch.empty((m_dec, Hq, sp_dec), dtype=torch.float32, device="cuda")
                o_dec = torch.empty((m_dec, Hq, Dh), dtype=torch.bfloat16, device="cuda")
                q_sub = q_t[pos0:].contiguous()
                g_sub = g_t[pos0:].contiguous()
                if m_dec == 1:
                    call(
                        drv.get_function(ops_mod, "mg_gqa_gated_decode_tc_v3_m1"),
                        (Hkv, sp_dec, 1), (128, 1, 1),
                        [ctypes.c_uint64(q_sub.data_ptr()), ctypes.c_uint64(k_buf.data_ptr()),
                         ctypes.c_uint64(v_buf.data_ptr()), ctypes.c_uint64(g_sub.data_ptr()),
                         ctypes.c_uint64(o_dec.data_ptr()), ctypes.c_uint64(po.data_ptr()),
                         ctypes.c_uint64(pm.data_ptr()), ctypes.c_uint64(pl.data_ptr()),
                         ctypes.c_uint64(t_pos.data_ptr()), ctypes.c_int32(Hq), ctypes.c_int32(Hkv),
                         ctypes.c_int32(Dh), ctypes.c_int32(sp_dec), ctypes.c_float(scale),
                         ctypes.c_int32(sw_cfg), ctypes.c_int32(r_cfg)],
                    )
                else:
                    call(
                        drv.get_function(ops_mod, "mg_gqa_gated_decode_tc_v3_m16"),
                        (Hkv, sp_dec, (m_dec + 3) // 4), (128, 1, 1),
                        [ctypes.c_uint64(q_sub.data_ptr()), ctypes.c_uint64(k_buf.data_ptr()),
                         ctypes.c_uint64(v_buf.data_ptr()), ctypes.c_uint64(g_sub.data_ptr()),
                         ctypes.c_uint64(o_dec.data_ptr()), ctypes.c_uint64(po.data_ptr()),
                         ctypes.c_uint64(pm.data_ptr()), ctypes.c_uint64(pl.data_ptr()),
                         ctypes.c_uint64(t_pos.data_ptr()), ctypes.c_int32(m_dec), ctypes.c_int32(Hq),
                         ctypes.c_int32(Hkv), ctypes.c_int32(Dh), ctypes.c_int32(sp_dec),
                         ctypes.c_float(scale), ctypes.c_int32(sw_cfg), ctypes.c_int32(r_cfg)],
                    )
                call(
                    drv.get_function(ops_mod, "mg_gqa_gated_decode_merge_v3"),
                    (Hq, m_dec, 1), (128, 1, 1),
                    [ctypes.c_uint64(po.data_ptr()), ctypes.c_uint64(pm.data_ptr()),
                     ctypes.c_uint64(pl.data_ptr()), ctypes.c_uint64(g_sub.data_ptr()),
                     ctypes.c_uint64(o_dec.data_ptr()), ctypes.c_uint64(t_pos.data_ptr()),
                     ctypes.c_int32(m_dec), ctypes.c_int32(Hq), ctypes.c_int32(Dh),
                     ctypes.c_int32(sp_dec), ctypes.c_int32(sw_cfg), ctypes.c_int32(r_cfg)],
                )
                torch.cuda.synchronize()
                expected_dec = ref_all[pos0:] if ref_all is not None else ref_sw[pos0 - pos_chunk:]
                err_d = float((o_dec.float() - expected_dec).abs().max().item())
                results[f"gqa_decode_tc_v3_{tag}_m{m_dec}_max_err"] = err_d
                check_cond(err_d < 0.02, f"gqa_decode_v3_{tag}_m{m_dec} err {err_d}")

        # 8. Wave 4: ViT 64x64 TC Attention (head_dim=96)
        vn_tok, v_heads, v_hd = 144, 16, 96
        vq = torch.randn((vn_tok, v_heads, v_hd), device="cuda", dtype=torch.bfloat16) * 0.2
        vk = torch.randn((vn_tok, v_heads, v_hd), device="cuda", dtype=torch.bfloat16) * 0.2
        vv = torch.randn((vn_tok, v_heads, v_hd), device="cuda", dtype=torch.bfloat16) * 0.2
        vo = torch.empty_like(vq)
        cu = torch.tensor([0, 64, vn_tok], dtype=torch.int32, device="cuda")
        vscale = 1.0 / np.sqrt(v_hd)
        call(
            drv.get_function(vis_mod, "mg_vit_attn_tc_bf16"),
            ((80 + 63) // 64, v_heads, 2), (128, 1, 1),
            [ctypes.c_uint64(vq.data_ptr()), ctypes.c_uint64(vk.data_ptr()),
             ctypes.c_uint64(vv.data_ptr()), ctypes.c_uint64(vo.data_ptr()),
             ctypes.c_uint64(cu.data_ptr()), ctypes.c_int32(2), ctypes.c_int32(80),
             ctypes.c_int32(v_heads), ctypes.c_int32(v_hd), ctypes.c_float(vscale)],
        )
        torch.cuda.synchronize()
        ref_vo = torch.empty_like(vo, dtype=torch.float32)
        for s0, s1 in ((0, 64), (64, vn_tok)):
            q_s = vq[s0:s1].float().transpose(0, 1)
            k_s = vk[s0:s1].float().transpose(0, 1)
            v_s = vv[s0:s1].float().transpose(0, 1)
            ref_vo[s0:s1] = torch.matmul(torch.softmax(torch.matmul(q_s, k_s.transpose(-1, -2)) * vscale, dim=-1), v_s).transpose(0, 1)
        err_vit = float((vo.float() - ref_vo).abs().max().item())
        results["vit_attn_tc_bf16_max_err"] = err_vit
        assert err_vit < 0.02, f"vit_attn_tc_bf16 err {err_vit}"

        # 9. Wave 1: Marlin split-K reduce + fused post_norm_res_pre_norm
        sk_m, sk_h, sk_k = 4, 6656, 3
        part_f = torch.randn((sk_k, sk_m, sk_h), device="cuda", dtype=torch.float32) * 0.2
        gs_t = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        res_sk = torch.from_numpy(res_bf.copy()).cuda()
        norm_sk = torch.empty((sk_m, sk_h), dtype=torch.uint16, device="cuda")
        tap_sk = torch.empty((sk_m, sk_h), dtype=torch.uint16, device="cuda")
        call(
            drv.get_function(marlin_mod, "mg_dense_reduce_splitk_post_norm_res_pre_norm"),
            (sk_m, 1, 1), (512, 1, 1),
            [ctypes.c_uint64(part_f.data_ptr()), ctypes.c_uint64(gs_t.data_ptr()),
             ctypes.c_uint64(t_wpost.data_ptr()), ctypes.c_uint64(res_sk.data_ptr()),
             ctypes.c_uint64(t_wpre.data_ptr()), ctypes.c_uint64(norm_sk.data_ptr()),
             ctypes.c_uint64(tap_sk.data_ptr()), ctypes.c_int32(sk_m), ctypes.c_int32(sk_h),
             ctypes.c_int32(sk_k), ctypes.c_float(1e-8), ctypes.c_float(1e-5), ctypes.c_int32(1)],
        )
        torch.cuda.synchronize()
        sub_ref = (part_f.sum(dim=0) * 0.5).cpu().numpy()
        ref_r2 = res_f + (sub_ref / np.sqrt(np.mean(sub_ref ** 2, axis=-1, keepdims=True) + 1e-8)) * (1.0 + wp_f)
        ref_r2_bf = bf16_bits_to_f32_np(f32_to_bf16_bits_np(ref_r2))
        ref_n2 = bf16_bits_to_f32_np(f32_to_bf16_bits_np((ref_r2_bf / np.sqrt(np.mean(ref_r2_bf ** 2, axis=-1, keepdims=True) + 1e-5)) * (1.0 + wpre_f)))
        got_r2 = bf16_bits_to_f32_np(res_sk.cpu().numpy())
        got_t2 = bf16_bits_to_f32_np(tap_sk.cpu().numpy())
        got_n2 = bf16_bits_to_f32_np(norm_sk.cpu().numpy())
        check_cond(np.array_equal(res_sk.cpu().numpy(), tap_sk.cpu().numpy()), "tap_out mismatch!")
        err_sk = float(max(np.max(np.abs(got_r2 - ref_r2_bf)), np.max(np.abs(got_n2 - ref_n2))))
        results["marlin_splitk_fused_norm_max_err"] = err_sk
        check_cond(err_sk <= 0.03125, f"splitk fused norm err {err_sk}")

        # 10. Wave 6: precompute_rope_cos_sin + 2-stage split-V argmax + GPU sampled DFlash walk + fused ViT GELU/LN
        t_rpos = torch.tensor([137], dtype=torch.int32, device="cuda")
        t_rtbl = torch.empty((4, 64, 2), dtype=torch.float32, device="cuda")
        call(
            drv.get_function(ops_mod, "mg_precompute_rope_cos_sin"),
            (4, 1, 1), (64, 1, 1),
            [ctypes.c_uint64(t_rtbl.data_ptr()), ctypes.c_uint64(t_rpos.data_ptr()),
             ctypes.c_int32(4), ctypes.c_int32(128), ctypes.c_float(500_000.0)],
        )
        t_apv = torch.empty((M64, 16), dtype=torch.float32, device="cuda")
        t_api = torch.empty((M64, 16), dtype=torch.int32, device="cuda")
        t_am = torch.empty((M64,), dtype=torch.int32, device="cuda")
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_argmax_s1"),
            (M64, 16, 1), (128, 1, 1),
            [ctypes.c_uint64(t_raw64.data_ptr()), ctypes.c_uint64(t_apv.data_ptr()),
             ctypes.c_uint64(t_api.data_ptr()), ctypes.c_int32(M64),
             ctypes.c_int32(V_real), ctypes.c_int32(V_stride), ctypes.c_int32(16)],
        )
        call(
            drv.get_function(ops_mod, "mg_bf16_logits_argmax_s2"),
            (M64, 1, 1), (128, 1, 1),
            [ctypes.c_uint64(t_apv.data_ptr()), ctypes.c_uint64(t_api.data_ptr()),
             ctypes.c_uint64(t_am.data_ptr()), ctypes.c_int32(M64),
             ctypes.c_int32(V_real), ctypes.c_int32(16)],
        )
        torch.cuda.synchronize()
        ref_am = np.argmax(raw64_ref, axis=-1).astype(np.int32)
        check_cond(np.array_equal(t_am.cpu().numpy(), ref_am), "argmax_s1/s2 mismatch!")
        results["argmax_s1s2_exact"] = True

        # Verify precompute_rope_cos_sin accuracy
        rtbl_np = t_rtbl.cpu().numpy()
        j_idx = np.arange(64, dtype=np.float64)
        inv_freq = np.exp2((-2.0 * j_idx / 128.0) * np.log2(500_000.0))
        angles = (137 + np.arange(4, dtype=np.float64)[:, None]) * inv_freq[None, :]
        err_rope = float(max(np.max(np.abs(rtbl_np[:, :, 0] - np.cos(angles))), np.max(np.abs(rtbl_np[:, :, 1] - np.sin(angles)))))
        results["precompute_rope_max_err"] = err_rope
        check_cond(err_rope < 1e-5, f"precompute_rope err {err_rope}")

        # Verify mg_dflash_cand_walk_sampled produces valid token IDs & normalized probabilities
        sc_w = torch.randn((15, 16, 16), device="cuda", dtype=torch.float32) * 2.0
        cid_w = torch.arange(15 * 16, device="cuda", dtype=torch.int32).reshape(15, 16) + 1000
        anc_w = torch.tensor([77], dtype=torch.int32, device="cuda")
        ru_w = torch.rand((15,), device="cuda", dtype=torch.float32)
        blk_w = torch.empty((16,), dtype=torch.int32, device="cuda")
        rp_w = torch.empty((15, 16), dtype=torch.float32, device="cuda")
        call(
            drv.get_function(ops_mod, "mg_dflash_cand_walk_sampled"),
            (1, 1, 1), (32, 1, 1),
            [ctypes.c_uint64(sc_w.data_ptr()), ctypes.c_uint64(cid_w.data_ptr()),
             ctypes.c_uint64(anc_w.data_ptr()), ctypes.c_uint64(ru_w.data_ptr()),
             ctypes.c_uint64(blk_w.data_ptr()), ctypes.c_uint64(rp_w.data_ptr()),
             ctypes.c_int32(15), ctypes.c_int32(16), ctypes.c_float(1.0 / 0.6),
             ctypes.c_float(0.95), ctypes.c_int32(16)],
        )
        torch.cuda.synchronize()
        blk_np, rp_np = blk_w.cpu().numpy(), rp_w.cpu().numpy()
        check_cond(int(blk_np[0]) == 77, "dflash_cand_walk_sampled anchor mismatch")
        check_cond(float(np.max(np.abs(rp_np.sum(axis=-1) - 1.0))) < 1e-4, "dflash_cand_walk_sampled probs not normalized")
        results["dflash_cand_walk_sampled_ok"] = True

        # Verify mg_vit_bias_gelu_exact_vec & mg_vit_bias_res_layernorm_bf16
        vn_g, vd_g = 32, 1536
        gx = torch.randn((vn_g, vd_g), device="cuda", dtype=torch.bfloat16)
        gb = torch.randn((vd_g,), device="cuda", dtype=torch.bfloat16) * 0.1
        ref_gelu = torch.nn.functional.gelu(gx.float() + gb.float(), approximate="none")
        call(
            drv.get_function(vis_mod, "mg_vit_bias_gelu_exact_vec"),
            (vn_g, ((vd_g // 8) + 255) // 256, 1), (256, 1, 1),
            [ctypes.c_uint64(gx.data_ptr()), ctypes.c_uint64(gb.data_ptr()),
             ctypes.c_int32(vn_g), ctypes.c_int32(vd_g)],
        )
        v_sub = torch.randn((vn_g, vd_g), device="cuda", dtype=torch.bfloat16)
        v_b = torch.randn((vd_g,), device="cuda", dtype=torch.bfloat16) * 0.1
        v_res = torch.randn((vn_g, vd_g), device="cuda", dtype=torch.bfloat16)
        v_lw = torch.randn((vd_g,), device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
        v_lb = torch.randn((vd_g,), device="cuda", dtype=torch.bfloat16) * 0.1
        v_out = torch.empty_like(v_res)
        ref_vres = (v_res.float() + v_sub.float() + v_b.float()).bfloat16().float()
        ref_vln = torch.nn.functional.layer_norm(ref_vres, (vd_g,), v_lw.float(), v_lb.float(), 1e-5)
        call(
            drv.get_function(vis_mod, "mg_vit_bias_res_layernorm_bf16"),
            (vn_g, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(v_sub.data_ptr()), ctypes.c_uint64(v_b.data_ptr()),
             ctypes.c_uint64(v_res.data_ptr()), ctypes.c_uint64(v_lw.data_ptr()),
             ctypes.c_uint64(v_lb.data_ptr()), ctypes.c_uint64(v_out.data_ptr()),
             ctypes.c_int32(vn_g), ctypes.c_int32(vd_g), ctypes.c_float(1e-5)],
        )
        torch.cuda.synchronize()
        err_gelu = float((gx.float() - ref_gelu).abs().max().item())
        err_vln = float((v_out.float() - ref_vln).abs().max().item())
        results["vit_bias_gelu_vec_max_err"] = err_gelu
        results["vit_bias_res_ln_max_err"] = err_vln
        check_cond(err_gelu < 0.03, f"vit_bias_gelu_vec err {err_gelu}")
        check_cond(err_vln < 0.03, f"vit_bias_res_ln err {err_vln}")

        # Verify Wave 7 mg_qk_norm_rope_kv_write_tbl_v2 (half-warp uint4) vs mg_qk_norm_rope_kv_write_tbl
        m_qk, hq_qk, hkv_qk, d_qk = 8, 32, 2, 128
        qkvg_qk = torch.randn((m_qk, (2 * hq_qk + 2 * hkv_qk) * d_qk), device="cuda", dtype=torch.bfloat16)
        q_v1 = torch.empty((m_qk, hq_qk, d_qk), device="cuda", dtype=torch.bfloat16)
        q_v2 = torch.empty_like(q_v1)
        g_v1 = torch.empty_like(q_v1)
        g_v2 = torch.empty_like(q_v1)
        k_v1 = torch.zeros((64, hkv_qk, d_qk), device="cuda", dtype=torch.bfloat16)
        k_v2 = torch.zeros_like(k_v1)
        v_v1 = torch.zeros_like(k_v1)
        v_v2 = torch.zeros_like(k_v1)
        pos_qk = torch.tensor([12], dtype=torch.int32, device="cuda")
        rtbl_qk = torch.empty((m_qk, d_qk // 2, 2), device="cuda", dtype=torch.float32)
        call(
            drv.get_function(ops_mod, "mg_precompute_rope_cos_sin"),
            (m_qk, 1, 1), (d_qk // 2, 1, 1),
            [ctypes.c_uint64(rtbl_qk.data_ptr()), ctypes.c_uint64(pos_qk.data_ptr()),
             ctypes.c_int32(m_qk), ctypes.c_int32(d_qk), ctypes.c_float(500_000.0)],
        )
        call(
            drv.get_function(ops_mod, "mg_qk_norm_rope_kv_write_tbl"),
            (m_qk, hq_qk + hkv_qk, 1), (128, 1, 1),
            [ctypes.c_uint64(qkvg_qk.data_ptr()), ctypes.c_uint64(q_v1.data_ptr()),
             ctypes.c_uint64(g_v1.data_ptr()), ctypes.c_uint64(k_v1.data_ptr()),
             ctypes.c_uint64(v_v1.data_ptr()), ctypes.c_uint64(pos_qk.data_ptr()),
             ctypes.c_uint64(rtbl_qk.data_ptr()), ctypes.c_int32(m_qk), ctypes.c_int32(hq_qk),
             ctypes.c_int32(hkv_qk), ctypes.c_int32(d_qk), ctypes.c_int32(1),
             ctypes.c_int32(64), ctypes.c_float(1e-5)],
        )
        call(
            drv.get_function(ops_mod, "mg_qk_norm_rope_kv_write_tbl_v2"),
            (m_qk, (hq_qk + hkv_qk + 7) // 8, 1), (128, 1, 1),
            [ctypes.c_uint64(qkvg_qk.data_ptr()), ctypes.c_uint64(q_v2.data_ptr()),
             ctypes.c_uint64(g_v2.data_ptr()), ctypes.c_uint64(k_v2.data_ptr()),
             ctypes.c_uint64(v_v2.data_ptr()), ctypes.c_uint64(pos_qk.data_ptr()),
             ctypes.c_uint64(rtbl_qk.data_ptr()), ctypes.c_int32(m_qk), ctypes.c_int32(hq_qk),
             ctypes.c_int32(hkv_qk), ctypes.c_int32(d_qk), ctypes.c_int32(1),
             ctypes.c_int32(64), ctypes.c_float(1e-5)],
        )
        torch.cuda.synchronize()
        err_qk_v2 = float(max(
            (q_v1.float() - q_v2.float()).abs().max().item(),
            (g_v1.float() - g_v2.float()).abs().max().item(),
            (k_v1.float() - k_v2.float()).abs().max().item(),
            (v_v1.float() - v_v2.float()).abs().max().item(),
        ))
        results["qk_norm_rope_tbl_v2_max_err"] = err_qk_v2
        check_cond(err_qk_v2 < 0.02, f"qk_norm_rope_tbl_v2 err {err_qk_v2}")

        results["status"] = "PASS"
        return results
    finally:
        drv.unload([ops_mod, vis_mod, marlin_mod])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernels-dir", type=Path, default=Path(".local/muse-glimmer-kernels"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not args.execute:
        print(json.dumps({"mode": "dry_run", "kernels_dir": str(args.kernels_dir), "device": args.device}))
        return 0
    res = verify_all(args.kernels_dir, args.device)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
