"""Live SM80 GPU kernel parity verifier for Mistral 5 NemoChonk against pure-NumPy reference.

Dry-run by default; pass `--execute` on an SM80 GPU (respects CUDA_VISIBLE_DEVICES)
to verify Wide Residual, GDP (rank-3 Householder), DSA Sparse MQA + FP8 KV/Indexer,
Sigmoid+Bias Top-10 Router, MXFP4 w1+ReLU^2 / w2+reduce, and Pixtral ViT kernels
directly through libcuda.so.1 with zero PyTorch dependency.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__:
    from . import reference_nemochonk as ref
    from ._cuda_test_common import Driver as CudaDriver, bf16_bits_to_f32_np, f32_to_bf16_bits_np
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reference_nemochonk as ref
    from _cuda_test_common import Driver as CudaDriver, bf16_bits_to_f32_np, f32_to_bf16_bits_np


class GpuBuf:
    def __init__(self, drv: CudaDriver, nbytes: int) -> None:
        self.drv = drv
        self.nbytes = max(nbytes, 16)
        self.ptr = ctypes.c_uint64(0)
        self.drv.check(self.drv.lib.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes)))

    def upload(self, arr: np.ndarray) -> None:
        c = np.ascontiguousarray(arr)
        self.drv.check(
            self.drv.lib.cuMemcpyHtoD_v2(self.ptr, c.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(c.nbytes))
        )

    def download(self, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self.drv.check(
            self.drv.lib.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), self.ptr, ctypes.c_size_t(out.nbytes))
        )
        return out

    def free(self) -> None:
        if self.ptr.value:
            self.drv.lib.cuMemFree_v2(self.ptr)
            self.ptr.value = 0


def launch(
    drv: CudaDriver,
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: list[Any],
    smem: int = 0,
) -> None:
    c_vals = []
    for a in args:
        if isinstance(a, GpuBuf):
            c_vals.append(ctypes.c_uint64(a.ptr.value))
        elif isinstance(a, ctypes._SimpleCData):
            c_vals.append(a)
        elif isinstance(a, int):
            c_vals.append(ctypes.c_int32(a))
        elif isinstance(a, float):
            c_vals.append(ctypes.c_float(a))
        else:
            raise TypeError(f"unsupported kernel arg type {type(a)}")
    ptrs = (ctypes.c_void_p * len(c_vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_vals])
    drv.check(
        drv.lib.cuLaunchKernel(
            fn,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            smem,
            ctypes.c_void_p(0),
            ptrs,
            ctypes.c_void_p(0),
        )
    )
    drv.check(drv.lib.cuCtxSynchronize())


def run_gpu_parity(kernels_dir: Path, device: int = 0) -> dict[str, Any]:
    drv = CudaDriver()
    drv.lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    drv.lib.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    drv.lib.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    drv.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    drv.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    drv.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    drv.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    dev = ctypes.c_int()
    drv.check(drv.lib.cuDeviceGet(ctypes.byref(dev), device))
    ctx = ctypes.c_void_p()
    drv.check(drv.lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))

    mods = []
    try:
        ops_mod = drv.load_cubin((kernels_dir / "nemochonk_ops.cubin").read_bytes())
        mx_mod = drv.load_cubin((kernels_dir / "nemochonk_mxfp4.cubin").read_bytes())
        vis_mod = drv.load_cubin((kernels_dir / "nemochonk_vision.cubin").read_bytes())
        mods = [ops_mod, mx_mod, vis_mod]

        results: dict[str, Any] = {}
        rng = np.random.default_rng(20261217)

        # 1. Wide Residual dual read+norm & write
        t_n, dim = 4, 3072
        streams = ref.bf16_round(rng.standard_normal((t_n, 3, dim)).astype(np.float32) * 0.5)
        r1 = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        r2 = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        w1 = ref.bf16_round(np.ones(dim, np.float32) + 0.1 * rng.standard_normal(dim).astype(np.float32))
        w2 = ref.bf16_round(np.ones(dim, np.float32) + 0.1 * rng.standard_normal(dim).astype(np.float32))
        ref_o1 = ref.wide_residual_read_norm(streams, r1, w1, eps=1e-5)
        ref_o2 = ref.wide_residual_read_norm(streams, r2, w2, eps=1e-5)

        b_s = GpuBuf(drv, streams.size * 2)
        b_r1, b_w1, b_o1 = GpuBuf(drv, 6), GpuBuf(drv, dim * 2), GpuBuf(drv, t_n * dim * 2)
        b_r2, b_w2, b_o2 = GpuBuf(drv, 6), GpuBuf(drv, dim * 2), GpuBuf(drv, t_n * dim * 2)
        b_s.upload(f32_to_bf16_bits_np(streams))
        b_r1.upload(f32_to_bf16_bits_np(r1))
        b_w1.upload(f32_to_bf16_bits_np(w1))
        b_r2.upload(f32_to_bf16_bits_np(r2))
        b_w2.upload(f32_to_bf16_bits_np(w2))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_wide_read_dual_norm_bf16"),
            (t_n, 1, 1),
            (256, 1, 1),
            [b_s, b_r1, b_w1, b_o1, b_r2, b_w2, b_o2, t_n, dim, 1e-5],
        )
        got1 = bf16_bits_to_f32_np(b_o1.download((t_n, dim), np.uint16))
        got2 = bf16_bits_to_f32_np(b_o2.download((t_n, dim), np.uint16))
        err1 = float(np.max(np.abs(got1 - ref_o1)))
        err2 = float(np.max(np.abs(got2 - ref_o2)))
        results["wide_read_dual_norm"] = {"max_abs": max(err1, err2), "pass": max(err1, err2) <= 0.02}
        for b in (b_s, b_r1, b_w1, b_o1, b_r2, b_w2, b_o2):
            b.free()

        # 2. Sigmoid + Score-Space Bias Top-10 Router (512 -> 10)
        logits = rng.standard_normal((4, 512)).astype(np.float32) * 2.0
        biases = rng.standard_normal(512).astype(np.float32) * 0.1
        ref_tw, ref_ti = ref.sigmoid_bias_topk(logits, biases, topk=10, routed_scale=3.16, bias_space="score")
        b_l, b_b = GpuBuf(drv, logits.nbytes), GpuBuf(drv, biases.nbytes)
        b_ti, b_tw = GpuBuf(drv, 4 * 10 * 4), GpuBuf(drv, 4 * 10 * 4)
        b_l.upload(logits)
        b_b.upload(biases)
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_sigmoid_bias_topk"),
            (4, 1, 1),
            (256, 1, 1),
            [b_l, b_b, b_ti, b_tw, 4, 512, 10, 3.16],
        )
        got_ti = b_ti.download((4, 10), np.int32)
        got_tw = b_tw.download((4, 10), np.float32)
        id_mismatches = int(np.sum(got_ti != ref_ti))
        w_err = float(np.max(np.abs(got_tw - ref_tw)))
        results["sigmoid_bias_topk"] = {"id_mismatches": id_mismatches, "w_max_abs": w_err, "pass": id_mismatches == 0 and w_err < 1e-4}
        for b in (b_l, b_b, b_ti, b_tw):
            b.free()

        # 3. MXFP4 w1+clamped_relu2 + w2+zero-skip+weighted-reduce (16 experts, top-10, 768 <-> 4096)
        n_exp, topk, lat, inter = 16, 10, 768, 4096
        z = ref.bf16_round(rng.standard_normal((2, lat)).astype(np.float32) * 0.5)
        w1_u8 = np.empty((n_exp, inter, lat // 2), dtype=np.uint8)
        s1_u8 = np.empty((n_exp, inter, lat // 32), dtype=np.uint8)
        w2_u8 = np.empty((n_exp, lat, inter // 2), dtype=np.uint8)
        s2_u8 = np.empty((n_exp, lat, inter // 32), dtype=np.uint8)
        w1_f32_list, w2_f32_list = [], []
        for e in range(n_exp):
            a1 = (rng.standard_normal((inter, lat)).astype(np.float32) * 0.05)
            a2 = (rng.standard_normal((lat, inter)).astype(np.float32) * 0.05)
            p1, sc1 = ref.pack_mxfp4(a1)
            p2, sc2 = ref.pack_mxfp4(a2)
            w1_u8[e], s1_u8[e] = p1, sc1
            w2_u8[e], s2_u8[e] = p2, sc2
            w1_f32_list.append(ref.dequant_mxfp4(p1, sc1))
            w2_f32_list.append(ref.dequant_mxfp4(p2, sc2))

        eids = np.array([list(range(10)), list(range(6, 16))], dtype=np.int32)
        ewts = np.full((2, topk), 0.316, dtype=np.float32)
        ref_y = np.zeros((2, lat), dtype=np.float32)
        for ti in range(2):
            for ki in range(topk):
                e = int(eids[ti, ki])
                u = ref.bf16_round(z[ti : ti + 1] @ w1_f32_list[e].T)
                a = ref.clamped_relu2(u, 16.0)
                ye = ref.bf16_round(a @ w2_f32_list[e].T)
                ref_y[ti] += ewts[ti, ki] * ye[0]
        ref_y = ref.bf16_round(ref_y)

        b_z = GpuBuf(drv, z.size * 2)
        b_w1, b_s1 = GpuBuf(drv, w1_u8.nbytes), GpuBuf(drv, s1_u8.nbytes)
        b_w2, b_s2 = GpuBuf(drv, w2_u8.nbytes), GpuBuf(drv, s2_u8.nbytes)
        b_eid, b_ew = GpuBuf(drv, eids.nbytes), GpuBuf(drv, ewts.nbytes)
        b_act = GpuBuf(drv, 2 * topk * inter * 2)
        b_nz = GpuBuf(drv, 2 * topk * 4 * 4)
        b_yout = GpuBuf(drv, 2 * lat * 2)
        b_z.upload(f32_to_bf16_bits_np(z))
        b_w1.upload(w1_u8)
        b_s1.upload(s1_u8)
        b_w2.upload(w2_u8)
        b_s2.upload(s2_u8)
        b_eid.upload(eids)
        b_ew.upload(ewts)
        launch(drv, drv.get_function(mx_mod, "nemochonk_zero_u32"), (1, 1, 1), (128, 1, 1), [b_nz, 2 * topk * 4])
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_mxfp4_w1_relu2_gemv"),
            (inter // 16, 2 * topk, 1),
            (128, 1, 1),
            [b_z, b_w1, b_s1, b_eid, b_act, b_nz, 2, topk, inter, lat, 16.0],
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_mxfp4_w2_reduce_gemv"),
            (lat // 4, 2, 1),
            (128, 1, 1),
            [b_act, b_nz, b_w2, b_s2, b_eid, b_ew, b_yout, 2, topk, lat, inter],
        )
        got_y = bf16_bits_to_f32_np(b_yout.download((2, lat), np.uint16))
        mx_err = float(np.max(np.abs(got_y - ref_y)))
        results["mxfp4_w1_relu2_w2_reduce"] = {"max_abs": mx_err, "pass": mx_err <= 0.05}

        # 3b. Parallel w2_exp_gemv + fused moe_reduce_rmsnorm_bf16 vs reference RMSNorm(ref_y)
        lnw = ref.bf16_round(np.ones(lat, dtype=np.float32) + 0.1 * rng.standard_normal(lat).astype(np.float32))
        ref_yn = ref.rms_norm(ref_y, lnw, eps=1e-5)
        b_yexp = GpuBuf(drv, 2 * topk * lat * 2)
        b_lnw = GpuBuf(drv, lat * 2)
        b_yn = GpuBuf(drv, 2 * lat * 2)
        b_lnw.upload(f32_to_bf16_bits_np(lnw))
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_mxfp4_w2_exp_gemv"),
            (lat // 8, 2 * topk, 1),
            (256, 1, 1),
            [b_act, b_nz, b_w2, b_s2, b_eid, b_yexp, 2, topk, lat, inter],
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_moe_reduce_rmsnorm_bf16"),
            (2, 1, 1),
            (256, 1, 1),
            [b_yexp, b_ew, b_lnw, b_yn, 2, topk, lat, 1e-5],
        )
        got_yn = bf16_bits_to_f32_np(b_yn.download((2, lat), np.uint16))
        yn_err = float(np.max(np.abs(got_yn - ref_yn)))
        results["mxfp4_w2_exp_and_reduce_rmsnorm"] = {"max_abs": yn_err, "pass": yn_err <= 0.05}
        for b in (b_z, b_w1, b_s1, b_w2, b_s2, b_eid, b_ew, b_act, b_nz, b_yout, b_yexp, b_lnw, b_yn):
            b.free()

        # 4. GDP conv1d + rank-3 Householder recurrence + Mamba2 o_norm_gate (full 24 heads, dk=128, dv=64)
        t_g, nh, dk, dv, hu = 4, 24, 128, 64, 3
        q_in = ref.bf16_round(rng.standard_normal((t_g, nh, dk)).astype(np.float32) * 0.3)
        k_in = ref.bf16_round(rng.standard_normal((t_g, nh, hu, dk)).astype(np.float32) * 0.3)
        v_in = ref.bf16_round(rng.standard_normal((t_g, nh, hu, dv)).astype(np.float32) * 0.3)
        dec_in = ref.bf16_round(rng.standard_normal((t_g, nh)).astype(np.float32) * 0.5)
        bet_in = ref.bf16_round(rng.standard_normal((t_g, nh, hu)).astype(np.float32) * 0.5)
        a_log = ref.bf16_round(rng.standard_normal(nh).astype(np.float32) * 0.5)
        dt_bias = ref.bf16_round(rng.standard_normal(nh).astype(np.float32) * 0.5)
        gate_in = ref.bf16_round(rng.standard_normal((t_g, nh, dv)).astype(np.float32) * 0.5)
        o_norm_w = ref.bf16_round(np.ones((nh, dv), np.float32) + 0.1 * rng.standard_normal((nh, dv)).astype(np.float32))

        # Reference recurrence + o_norm_gate (+ capture per-step snapshot at t=1)
        ssm = np.zeros((nh, dv, dk), dtype=np.float32)
        ssm_snap1_ref = None
        y_ref = np.empty((t_g, nh, dv), dtype=np.float32)
        xg = dec_in + dt_bias[None, :]
        sp = np.where(xg <= 20.0, np.log1p(np.exp(np.minimum(xg, 20.0))), xg)
        g_ref = -np.exp(a_log)[None, :] * sp
        beta_ref = ref.sigmoid(bet_in)
        for ti in range(t_g):
            ssm *= np.exp(g_ref[ti])[:, None, None]
            for h in range(hu):
                kh = k_in[ti, :, h, :]
                kh = kh / np.sqrt(np.sum(kh * kh, axis=-1, keepdims=True) + 1e-6)
                vh = v_in[ti, :, h, :]
                delta = beta_ref[ti, :, h : h + 1] * (vh - np.einsum("hvd,hd->hv", ssm, kh))
                ssm += np.einsum("hv,hd->hvd", delta, kh)
            qh = q_in[ti] / np.sqrt(np.sum(q_in[ti] * q_in[ti], axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)
            y_ref[ti] = ref.bf16_round(np.einsum("hvd,hd->hv", ssm, qh))
            if ti == 1:
                ssm_snap1_ref = ssm.copy()
        u_ref = y_ref * ref.silu(gate_in)
        o_ref = ref.bf16_round(u_ref / np.sqrt(np.mean(u_ref * u_ref, axis=-1, keepdims=True) + 1e-5) * o_norm_w[None, :, :])

        b_q, b_k, b_v = GpuBuf(drv, q_in.size * 2), GpuBuf(drv, k_in.size * 2), GpuBuf(drv, v_in.size * 2)
        b_dec, b_bet = GpuBuf(drv, dec_in.size * 2), GpuBuf(drv, bet_in.size * 2)
        b_al, b_db = GpuBuf(drv, a_log.size * 2), GpuBuf(drv, dt_bias.size * 2)
        b_ssm = GpuBuf(drv, ssm.nbytes)
        b_ssm_snap = GpuBuf(drv, (t_g - 1) * ssm.nbytes)
        b_y, b_g, b_onw, b_o = (
            GpuBuf(drv, y_ref.size * 2),
            GpuBuf(drv, gate_in.size * 2),
            GpuBuf(drv, o_norm_w.size * 2),
            GpuBuf(drv, o_ref.size * 2),
        )
        b_q.upload(f32_to_bf16_bits_np(q_in))
        b_k.upload(f32_to_bf16_bits_np(k_in))
        b_v.upload(f32_to_bf16_bits_np(v_in))
        b_dec.upload(f32_to_bf16_bits_np(dec_in))
        b_bet.upload(f32_to_bf16_bits_np(bet_in))
        b_al.upload(f32_to_bf16_bits_np(a_log))
        b_db.upload(f32_to_bf16_bits_np(dt_bias))
        b_ssm.upload(np.zeros_like(ssm))
        b_g.upload(f32_to_bf16_bits_np(gate_in))
        b_onw.upload(f32_to_bf16_bits_np(o_norm_w))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_recurrent"),
            (nh, 4, 1),
            (128, 1, 1),
            [b_q, b_k, b_v, b_dec, b_bet, b_al, b_db, b_ssm, b_y, t_g, nh, b_ssm_snap],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_o_norm_gate"),
            (nh, t_g, 1),
            (64, 1, 1),
            [b_y, b_g, b_onw, b_o, t_g, nh, 1e-5],
        )
        got_o = bf16_bits_to_f32_np(b_o.download((t_g, nh, dv), np.uint16))
        got_snaps = b_ssm_snap.download((t_g - 1, nh, dv, dk), np.float32)
        gdp_err = float(np.max(np.abs(got_o - o_ref)))
        snap_err = float(np.max(np.abs(got_snaps[1] - ssm_snap1_ref)))
        results["gdp_recurrent_and_o_norm"] = {
            "max_abs": gdp_err,
            "snap_t1_max_abs": snap_err,
            "pass": gdp_err <= 0.02 and snap_err <= 1e-4,
        }
        for b in (b_q, b_k, b_v, b_dec, b_bet, b_al, b_db, b_ssm, b_ssm_snap, b_y, b_g, b_onw, b_o):
            b.free()

        # 5. Pixtral 2D RoPE + channel-major 2x2 patch_merge
        hp, wp, vd = 4, 6, 2048
        vx = ref.bf16_round(rng.standard_normal((hp * wp, vd)).astype(np.float32))
        ref_pm = ref.pixtral_patch_merge(vx, hp, wp, merge_size=2)
        b_vx = GpuBuf(drv, vx.size * 2)
        b_pm = GpuBuf(drv, ref_pm.size * 2)
        b_vx.upload(f32_to_bf16_bits_np(vx))
        launch(
            drv,
            drv.get_function(vis_mod, "nemochonk_vit_patch_merge_bf16"),
            (vd // 256, (hp // 2) * (wp // 2), 1),
            (256, 1, 1),
            [b_vx, b_pm, hp, wp, vd],
        )
        got_pm = bf16_bits_to_f32_np(b_pm.download(ref_pm.shape, np.uint16))
        pm_err = float(np.max(np.abs(got_pm - ref_pm)))
        results["vit_patch_merge_channel_major"] = {"max_abs": pm_err, "pass": pm_err == 0.0}
        b_vx.free()
        b_pm.free()

        # 6. Pixtral Interleaved 2D RoPE + Bidirectional ViT Flash Attention (16 heads, hd=128)
        vn, vnh, vhd = hp * wp, 16, 128
        vq = ref.bf16_round(rng.standard_normal((vn, vnh, vhd)).astype(np.float32) * 0.2)
        vk = ref.bf16_round(rng.standard_normal((vn, vnh, vhd)).astype(np.float32) * 0.2)
        vv = ref.bf16_round(rng.standard_normal((vn, vnh, vhd)).astype(np.float32) * 0.2)
        cos_r, sin_r = ref.pixtral_compute_2d_rope(hp, wp, head_dim=vhd, theta=10000.0)
        ref_qr = ref.pixtral_apply_rope_interleaved(vq, cos_r, sin_r)
        ref_kr = ref.pixtral_apply_rope_interleaved(vk, cos_r, sin_r)
        v_logits = np.einsum("ihd,jhd->hij", ref_qr, ref_kr) * (vhd ** -0.5)
        v_logits -= np.max(v_logits, axis=-1, keepdims=True)
        v_probs = np.exp(v_logits)
        v_probs /= np.sum(v_probs, axis=-1, keepdims=True)
        ref_vo = ref.bf16_round(np.einsum("hij,jhd->ihd", v_probs, vv))

        b_vq, b_vk, b_vv, b_vo = (GpuBuf(drv, vq.size * 2) for _ in range(4))
        b_vq.upload(f32_to_bf16_bits_np(vq))
        b_vk.upload(f32_to_bf16_bits_np(vk))
        b_vv.upload(f32_to_bf16_bits_np(vv))
        launch(
            drv,
            drv.get_function(vis_mod, "nemochonk_vit_rope_interleaved_bf16"),
            (vn, vnh, 1),
            (64, 1, 1),
            [b_vq, b_vk, hp, wp, vnh, 10000.0],
        )
        launch(
            drv,
            drv.get_function(vis_mod, "nemochonk_vit_attn_bf16"),
            ((vn + 3) // 4, vnh, 1),
            (128, 1, 1),
            [b_vq, b_vk, b_vv, b_vo, vn, vnh],
        )
        got_vo = bf16_bits_to_f32_np(b_vo.download((vn, vnh, vhd), np.uint16))
        vit_err = float(np.max(np.abs(got_vo - ref_vo)))
        results["vit_rope_and_attn"] = {"max_abs": vit_err, "pass": vit_err <= 0.01}
        for b in (b_vq, b_vk, b_vv, b_vo):
            b.free()

        # 7. DSA FP8 KV + FP8 Indexer write + score + topk + split-KV Sparse MQA + merge (seq_len=12, topk=6)
        seq_l, d_nh, d_hd, idx_h, idx_hd, d_topk = 12, 16, 256, 4, 128, 6
        dq = ref.bf16_round(rng.standard_normal((seq_l, d_nh, d_hd)).astype(np.float32) * 0.2)
        dk_v = ref.bf16_round(rng.standard_normal((seq_l, d_hd)).astype(np.float32) * 0.2)
        dv_v = ref.bf16_round(rng.standard_normal((seq_l, d_hd)).astype(np.float32) * 0.2)
        di_k = ref.bf16_round(rng.standard_normal((seq_l, idx_hd)).astype(np.float32) * 0.2)
        di_q = ref.bf16_round(rng.standard_normal((seq_l, idx_h, idx_hd)).astype(np.float32) * 0.2)
        di_w = ref.bf16_round(rng.standard_normal((seq_l, idx_h)).astype(np.float32) * 0.5)

        # Reference DSA using exact FP8 quantization
        ref_kq, ref_ks = ref._quant_fp8_groups_128(dk_v, 0.0)
        ref_vq2, ref_vs = ref._quant_fp8_groups_128(dv_v, 0.0)
        ref_ikq, ref_iks = ref._quant_fp8_groups_128(di_k, 1e-10)
        ref_iqq, ref_iqs = ref._quant_fp8_groups_128(di_q, 1e-10)
        ref_dsa_o = np.zeros((seq_l, d_nh, d_hd), dtype=np.float32)
        for ti in range(seq_l):
            clen = ti + 1
            if clen <= d_topk:
                sel = np.arange(clen, dtype=np.int32)
            else:
                weff = di_w[ti] * ref_iqs[ti, :, 0] * ((idx_h * idx_hd) ** -0.5)
                dots = ref_iqq[ti] @ ref_ikq[:clen].T
                sc = ref_iks[:clen, 0] * np.sum(weff[:, None] * np.maximum(0.0, dots), axis=0)
                sel = np.lexsort((np.arange(clen, dtype=np.int32), -sc))[:d_topk].astype(np.int32)
            qg = dq[ti].reshape(d_nh, 2, 128)
            kg = ref_kq[sel].reshape(len(sel), 2, 128)
            ks = ref_ks[sel]
            vg = ref_vq2[sel].reshape(len(sel), 2, 128)
            vs = ref_vs[sel]
            lg = np.einsum("hgd,sgd,sg->hs", qg, kg, ks) * (d_hd ** -0.5)
            lg -= np.max(lg, axis=-1, keepdims=True)
            pr = np.exp(lg)
            pr /= np.sum(pr, axis=-1, keepdims=True)
            pv = ref.bf16_round(pr[:, :, None] * vs[None, :, :])
            ref_dsa_o[ti] = ref.bf16_round(np.einsum("hsg,sgd->hgd", pv, vg).reshape(d_nh, d_hd))

        b_dq = GpuBuf(drv, dq.size * 2)
        b_dk, b_dv = GpuBuf(drv, dk_v.size * 2), GpuBuf(drv, dv_v.size * 2)
        b_dik, b_diq, b_diw = GpuBuf(drv, di_k.size * 2), GpuBuf(drv, di_q.size * 2), GpuBuf(drv, di_w.size * 2)
        b_kv = GpuBuf(drv, seq_l * 528)
        b_ikc = GpuBuf(drv, seq_l * 132)
        b_iq8 = GpuBuf(drv, seq_l * idx_h * idx_hd)
        b_iwe = GpuBuf(drv, seq_l * idx_h * 4)
        b_sc = GpuBuf(drv, seq_l * seq_l * 4)
        b_sel = GpuBuf(drv, seq_l * d_topk * 4)
        b_val = GpuBuf(drv, seq_l * 4)
        nsplits = 4
        b_po = GpuBuf(drv, seq_l * d_nh * nsplits * d_hd * 4)
        b_pl = GpuBuf(drv, seq_l * d_nh * nsplits * 4)
        b_do = GpuBuf(drv, seq_l * d_nh * d_hd * 2)

        b_dq.upload(f32_to_bf16_bits_np(dq))
        b_dk.upload(f32_to_bf16_bits_np(dk_v))
        b_dv.upload(f32_to_bf16_bits_np(dv_v))
        b_dik.upload(f32_to_bf16_bits_np(di_k))
        b_diq.upload(f32_to_bf16_bits_np(di_q))
        b_diw.upload(f32_to_bf16_bits_np(di_w))

        null_ptr = ctypes.c_uint64(0)
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_write_fp8_kv_and_idx"),
            (seq_l, 1, 1),
            (256, 1, 1),
            [b_dk, b_dv, b_dik, b_diq, b_diw, b_kv, b_ikc, b_iq8, b_iwe, 0, seq_l, null_ptr],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_indexer_score"),
            ((seq_l + 3) // 4, seq_l, 1),
            (128, 1, 1),
            [b_iq8, b_iwe, b_ikc, b_sc, 0, seq_l, seq_l, d_topk, null_ptr],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_indexer_topk"),
            (seq_l, 1, 1),
            (256, 1, 1),
            [b_sc, b_sel, b_val, 0, seq_l, seq_l, d_topk, null_ptr],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_mqa_splitkv"),
            (d_nh, nsplits, seq_l),
            (128, 1, 1),
            [b_dq, b_kv, b_sel, b_val, b_po, b_pl, seq_l, d_nh, d_topk, nsplits, 1],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_mqa_merge"),
            (d_nh, seq_l, 1),
            (256, 1, 1),
            [b_po, b_pl, b_do, seq_l, d_nh, nsplits],
        )
        got_do = bf16_bits_to_f32_np(b_do.download((seq_l, d_nh, d_hd), np.uint16))
        dsa_err = float(np.max(np.abs(got_do - ref_dsa_o)))
        results["dsa_fp8_kv_indexer_sparse_mqa"] = {"max_abs": dsa_err, "pass": dsa_err <= 0.01}
        for b in (b_dq, b_dk, b_dv, b_dik, b_diq, b_diw, b_kv, b_ikc, b_iq8, b_iwe, b_sc, b_sel, b_val, b_po, b_pl, b_do):
            b.free()

        # 8. Multi-token (M=4) single-weight-read BF16 GEMV -> BF16 & FP32
        gm, gn, gk = 4, 256, 768
        gx = ref.bf16_round(rng.standard_normal((gm, gk)).astype(np.float32) * 0.25)
        gw = ref.bf16_round(rng.standard_normal((gn, gk)).astype(np.float32) * 0.25)
        gy_f32_ref = gx @ gw.T
        gy_bf16_ref = ref.bf16_round(gy_f32_ref)
        b_gx, b_gw = GpuBuf(drv, gx.size * 2), GpuBuf(drv, gw.size * 2)
        b_gyb, b_gyf = GpuBuf(drv, gm * gn * 2), GpuBuf(drv, gm * gn * 4)
        b_gx.upload(f32_to_bf16_bits_np(gx))
        b_gw.upload(f32_to_bf16_bits_np(gw))
        launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_bf16"), ((gn + 3) // 4, 1, 1), (128, 1, 1), [b_gx, b_gw, b_gyb, gm, gn, gk])
        launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_f32"), ((gn + 3) // 4, 1, 1), (128, 1, 1), [b_gx, b_gw, b_gyf, gm, gn, gk])
        got_gyb = bf16_bits_to_f32_np(b_gyb.download((gm, gn), np.uint16))
        got_gyf = b_gyf.download((gm, gn), np.float32)
        e_b = float(np.max(np.abs(got_gyb - gy_bf16_ref)))
        e_f = float(np.max(np.abs(got_gyf - gy_f32_ref)))
        results["multi_token_bf16_gemv_m4"] = {
            "bf16_max_abs": e_b,
            "f32_max_abs": e_f,
            "pass": e_b <= 0.02 and e_f <= 1e-4,
        }
        for b in (b_gx, b_gw, b_gyb, b_gyf):
            b.free()

        all_pass = all(v["pass"] for v in results.values())
        return {"device": device, "all_pass": all_pass, "checks": results}
    finally:
        if mods:
            drv.unload(mods)
        drv.lib.cuCtxDestroy_v2(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify NemoChonk SM80 CUDA kernels against NumPy reference")
    ap.add_argument("--kernels", default=".local/nemochonk-kernels")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    if not args.execute:
        print(json.dumps({"dry_run": True, "kernels": args.kernels, "device": args.device}, indent=2))
        return 0
    report = run_gpu_parity(Path(args.kernels), device=args.device)
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
