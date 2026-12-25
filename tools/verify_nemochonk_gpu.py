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
    drv.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    dev = ctypes.c_int()
    drv.check(drv.lib.cuDeviceGet(ctypes.byref(dev), device))
    sm_count = max(1, int(drv.device_attribute(dev.value, 16)))
    lm_grid = sm_count * 8
    ctx = ctypes.c_void_p()
    drv.check(drv.lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))

    mods = []
    try:
        ops_mod = drv.load_cubin((kernels_dir / "nemochonk_ops.cubin").read_bytes())
        mx_mod = drv.load_cubin((kernels_dir / "nemochonk_mxfp4.cubin").read_bytes())
        vis_mod = drv.load_cubin((kernels_dir / "nemochonk_vision.cubin").read_bytes())
        mods = [ops_mod, mx_mod, vis_mod]
        W1_SMEM = 75_776
        W2_SMEM = 76_048
        drv.check(drv.lib.cuFuncSetAttribute(drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w1_relu2"), 8, W1_SMEM))
        drv.check(drv.lib.cuFuncSetAttribute(drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w2_exp"), 8, W2_SMEM))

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
        b_nz_mask = GpuBuf(drv, 4 * 10 * 4 * 4)
        b_nz_mask.upload(np.full((4, 10, 4), 0xDEADBEEF, dtype=np.uint32))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_sigmoid_bias_topk"),
            (4, 1, 1),
            (256, 1, 1),
            [b_l, b_b, b_ti, b_tw, 4, 512, 10, 3.16, b_nz_mask],
        )
        got_ti = b_ti.download((4, 10), np.int32)
        got_tw = b_tw.download((4, 10), np.float32)
        got_nz_zero = int(np.sum(b_nz_mask.download((4, 10, 4), np.uint32)))
        id_mismatches = int(np.sum(got_ti != ref_ti))
        w_err = float(np.max(np.abs(got_tw - ref_tw)))
        results["sigmoid_bias_topk"] = {
            "id_mismatches": id_mismatches,
            "w_max_abs": w_err,
            "nz_zeroed": got_nz_zero == 0,
            "pass": id_mismatches == 0 and w_err < 1e-4 and got_nz_zero == 0,
        }
        for b in (b_l, b_b, b_ti, b_tw, b_nz_mask):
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
            (inter // 32, 2 * topk, 1),
            (256, 1, 1),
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

        # 3c. Wave 9 Grouped MXFP4 prefill pipeline (group_tokens -> gather_z_fp16 -> grouped_w1 -> grouped_w2 -> reduce_rmsnorm)
        b_sp = GpuBuf(drv, 2 * topk * 4)
        b_te = GpuBuf(drv, 2 * topk * 4)
        b_ts = GpuBuf(drv, 2 * topk * 4)
        b_tl = GpuBuf(drv, 2 * topk * 4)
        b_nt = GpuBuf(drv, 4)
        b_act_g = GpuBuf(drv, 2 * topk * inter * 2)
        b_nz_g = GpuBuf(drv, 2 * topk * 4 * 4)
        b_yexp_g = GpuBuf(drv, 2 * topk * lat * 2)
        b_yn_g = GpuBuf(drv, 2 * lat * 2)
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_moe_group_tokens"),
            (1, 1, 1),
            (512, 1, 1),
            [b_eid, b_sp, b_te, b_ts, b_tl, b_nt, 2 * topk, n_exp],
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_moe_gather_z_fp16"),
            (2 * topk, 1, 1),
            (96, 1, 1),
            [b_z, b_sp, b_yexp_g, b_nz_g, 2 * topk, 2 * topk, topk, lat],
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w1_relu2"),
            (inter // 256, 2 * topk, 1),
            (256, 1, 1),
            [b_yexp_g, b_w1, b_s1, b_te, b_ts, b_tl, b_nt, b_act_g, b_nz_g, inter, lat, 16.0],
            smem=W1_SMEM,
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w2_exp"),
            (lat // 256, 2 * topk, 1),
            (256, 1, 1),
            [b_act_g, b_nz_g, b_w2, b_s2, b_sp, b_te, b_ts, b_tl, b_nt, b_yexp_g, lat, inter],
            smem=W2_SMEM,
        )
        launch(
            drv,
            drv.get_function(mx_mod, "nemochonk_moe_reduce_rmsnorm_bf16"),
            (2, 1, 1),
            (256, 1, 1),
            [b_yexp_g, b_ew, b_lnw, b_yn_g, 2, topk, lat, 1e-5],
        )
        got_yng = bf16_bits_to_f32_np(b_yn_g.download((2, lat), np.uint16))
        yng_err = float(np.max(np.abs(got_yng - ref_yn)))
        results["mxfp4_grouped_prefill_pipeline"] = {"max_abs": yng_err, "pass": yng_err <= 0.05}
        for b in (b_sp, b_te, b_ts, b_tl, b_nt, b_act_g, b_nz_g, b_yexp_g, b_yn_g):
            b.free()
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
            [b_q, b_k, b_v, b_dec, b_bet, b_al, b_db, b_ssm, b_y, t_g, nh, b_ssm_snap, nh, nh * hu],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_o_norm_gate"),
            (nh, t_g, 1),
            (64, 1, 1),
            [b_y, b_g, b_onw, b_o, t_g, nh, 1e-5, nh * dv],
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
            ((vn + 63) // 64, vnh, 1),
            (128, 1, 1),
            [b_vq, b_vk, b_vv, b_vo, vn, vnh],
        )
        got_vo = bf16_bits_to_f32_np(b_vo.download((vn, vnh, vhd), np.uint16))
        vit_err = float(np.max(np.abs(got_vo - ref_vo)))
        results["vit_rope_and_attn"] = {"max_abs": vit_err, "pass": vit_err <= 0.01}
        for b in (b_vq, b_vk, b_vv, b_vo):
            b.free()

        # 6b. Phase 5A: Multi-tile Tensor-Core ViT attention (N=307 non-multiple of 64, 16 heads)
        rng_p5_vit = np.random.default_rng(5001)
        vn2 = 307
        vq2 = ref.bf16_round(rng_p5_vit.standard_normal((vn2, vnh, vhd)).astype(np.float32) * 0.25)
        vk2 = ref.bf16_round(rng_p5_vit.standard_normal((vn2, vnh, vhd)).astype(np.float32) * 0.25)
        vv2 = ref.bf16_round(rng_p5_vit.standard_normal((vn2, vnh, vhd)).astype(np.float32) * 0.25)
        v2_sc = np.einsum("ihd,jhd->hij", vq2, vk2) * (vhd ** -0.5)
        v2_sc -= np.max(v2_sc, axis=-1, keepdims=True)
        v2_pr = np.exp(v2_sc)
        v2_pr /= np.sum(v2_pr, axis=-1, keepdims=True)
        ref_vo2 = ref.bf16_round(np.einsum("hij,jhd->ihd", v2_pr, vv2))
        b_vq2, b_vk2, b_vv2, b_vo2 = (GpuBuf(drv, vq2.size * 2) for _ in range(4))
        b_vq2.upload(f32_to_bf16_bits_np(vq2))
        b_vk2.upload(f32_to_bf16_bits_np(vk2))
        b_vv2.upload(f32_to_bf16_bits_np(vv2))
        launch(
            drv,
            drv.get_function(vis_mod, "nemochonk_vit_attn_bf16"),
            ((vn2 + 63) // 64, vnh, 1),
            (128, 1, 1),
            [b_vq2, b_vk2, b_vv2, b_vo2, vn2, vnh],
        )
        got_vo2 = bf16_bits_to_f32_np(b_vo2.download((vn2, vnh, vhd), np.uint16))
        vit_err2 = float(np.max(np.abs(got_vo2 - ref_vo2)))
        results["vit_attn_tc64_n307"] = {"max_abs": vit_err2, "pass": vit_err2 <= 0.015}
        for b in (b_vq2, b_vk2, b_vv2, b_vo2):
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
            [b_dk, b_dv, b_dik, b_diq, b_diw, b_kv, b_ikc, b_iq8, b_iwe, 0, seq_l, null_ptr, d_hd, idx_h * idx_hd, idx_h],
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
            (nsplits, seq_l, 1),
            (512, 1, 1),
            [b_dq, b_kv, b_sel, b_val, b_po, b_pl, seq_l, d_nh, d_topk, nsplits, 1, d_nh * d_hd],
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

        # 7b. Tensor-Core DSA MQA prefill kernel parity against exact same ref_dsa_o!
        b_do_tc = GpuBuf(drv, seq_l * d_nh * d_hd * 2)
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_mqa_tc_prefill"),
            (seq_l, 1, 1),
            (256, 1, 1),
            [b_dq, b_kv, b_sel, b_val, b_do_tc, seq_l, d_topk, d_nh * d_hd],
        )
        got_do_tc = bf16_bits_to_f32_np(b_do_tc.download((seq_l, d_nh, d_hd), np.uint16))
        dsa_tc_err = float(np.max(np.abs(got_do_tc - ref_dsa_o)))
        results["dsa_mqa_tc_prefill"] = {"max_abs": dsa_tc_err, "pass": dsa_tc_err <= 0.01}
        b_do_tc.free()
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

        # 9. Large-seq DSA indexer topk with heavy ties (seq=6000, topk=2048) + 16-head-shared MQA parity
        ls_n, ls_k = 6000, 2048
        scores_tie = rng.standard_normal((1, ls_n)).astype(np.float32)
        scores_tie[0, 1000:4500] = 0.0  # heavy zero ties!
        ref_sel_tie = np.lexsort((np.arange(ls_n, dtype=np.int32), -scores_tie[0]))[:ls_k].astype(np.int32)
        b_st = GpuBuf(drv, scores_tie.nbytes)
        b_selt = GpuBuf(drv, ls_k * 4)
        b_valt = GpuBuf(drv, 4)
        b_st.upload(scores_tie)
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_dsa_indexer_topk"),
            (1, 1, 1),
            (512, 1, 1),
            [b_st, b_selt, b_valt, ls_n - 1, 1, ls_n, ls_k, null_ptr],
        )
        got_selt = b_selt.download((ls_k,), np.int32)
        got_valt = int(b_valt.download((1,), np.int32)[0])
        ref_sorted = np.sort(ref_sel_tie)
        ordered_match = (got_valt == ls_k) and bool(np.array_equal(got_selt, ref_sorted))
        results["dsa_topk_6k_heavy_ties"] = {
            "valid": got_valt,
            "exact_ordered_match": ordered_match,
            "pass": ordered_match,
        }
        for b in (b_st, b_selt, b_valt):
            b.free()

        # 9b. Phase 5A: 64-CTA deep-context decode top-k (128K, m=2 incl. tie-heavy row + self-reset)
        rng_p5_dc = np.random.default_rng(5002)
        dc_m, dc_n, dc_k, dc_max_eq = 2, 131072, 2048, 65536
        dc_scores = rng_p5_dc.standard_normal((dc_m, dc_n)).astype(np.float32)
        dc_scores[1, 10000:16000] = 2.5  # heavy tie bucket crossing threshold!
        b_dcs = GpuBuf(drv, dc_scores.nbytes); b_dcs.upload(dc_scores)
        b_dc_sel_ref = GpuBuf(drv, dc_m * dc_k * 4)
        b_dc_val_ref = GpuBuf(drv, dc_m * 4)
        b_dc_sel_new = GpuBuf(drv, dc_m * dc_k * 4)
        b_dc_val_new = GpuBuf(drv, dc_m * 4)
        b_dc_h11 = GpuBuf(drv, dc_m * 2048 * 4); b_dc_h11.upload(np.zeros((dc_m * 2048,), np.uint32))
        b_dc_eqo = GpuBuf(drv, dc_m * dc_max_eq * 4)
        b_dc_eqj = GpuBuf(drv, dc_m * dc_max_eq * 4)
        b_dc_cnt = GpuBuf(drv, dc_m * 4 * 4); b_dc_cnt.upload(np.zeros((dc_m * 4,), np.uint32))
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_indexer_topk"), (dc_m, 1, 1), (512, 1, 1),
               [b_dcs, b_dc_sel_ref, b_dc_val_ref, dc_n - 2, dc_m, dc_n, dc_k, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_topk_dec_p1_hist11"), (64, dc_m, 1), (256, 1, 1),
               [b_dcs, b_dc_h11, dc_n - 2, dc_m, dc_n, dc_k, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_topk_dec_p2_collect"), (64, dc_m, 1), (256, 1, 1),
               [b_dcs, b_dc_h11, b_dc_sel_new, b_dc_eqo, b_dc_eqj, b_dc_cnt, dc_n - 2, dc_m, dc_n, dc_k, dc_max_eq, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_topk_dec_p3_finish"), (dc_m, 1, 1), (512, 1, 1),
               [b_dcs, b_dc_h11, b_dc_sel_new, b_dc_val_new, b_dc_eqo, b_dc_eqj, b_dc_cnt, dc_n - 2, dc_m, dc_n, dc_k, dc_max_eq, null_ptr])
        got_dc_ref = b_dc_sel_ref.download((dc_m, dc_k), np.int32)
        got_dc_new = b_dc_sel_new.download((dc_m, dc_k), np.int32)
        got_dc_val = b_dc_val_new.download((dc_m,), np.int32)
        h11_zero = bool(np.all(b_dc_h11.download((dc_m * 2048,), np.uint32) == 0))
        cnt_zero = bool(np.all(b_dc_cnt.download((dc_m * 4,), np.uint32) == 0))
        dc_exact = bool(np.array_equal(got_dc_ref, got_dc_new)) and bool(np.all(got_dc_val == dc_k))
        results["dsa_topk_dec_64cta_128k"] = {
            "exact_ordered_match": dc_exact,
            "self_reset_zero": h11_zero and cnt_zero,
            "pass": dc_exact and h11_zero and cnt_zero,
        }
        for b in (b_dcs, b_dc_sel_ref, b_dc_val_ref, b_dc_sel_new, b_dc_val_new, b_dc_h11, b_dc_eqo, b_dc_eqj, b_dc_cnt):
            b.free()

        # 10. Fused wide_write_read_dual_norm + bf16_gemv_gate_down + argmax_split_bf16
        f_streams = ref.bf16_round(rng.standard_normal((2, 3, dim)).astype(np.float32) * 0.4)
        f_u1 = ref.bf16_round(rng.standard_normal((2, dim)).astype(np.float32) * 0.2)
        f_u2 = ref.bf16_round(rng.standard_normal((2, dim)).astype(np.float32) * 0.2)
        f_wl = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        f_rl = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        f_rd1 = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        f_rd2 = ref.bf16_round(rng.standard_normal(3).astype(np.float32))
        f_nw1 = ref.bf16_round(np.ones(dim, np.float32) + 0.1 * rng.standard_normal(dim).astype(np.float32))
        f_nw2 = ref.bf16_round(np.ones(dim, np.float32) + 0.1 * rng.standard_normal(dim).astype(np.float32))
        ref_s_after = ref.wide_residual_write(f_streams, f_u1 + f_u2, f_wl, f_rl, max_forget=0.2)
        ref_fo1 = ref.wide_residual_read_norm(ref_s_after, f_rd1, f_nw1, eps=1e-5)
        ref_fo2 = ref.wide_residual_read_norm(ref_s_after, f_rd2, f_nw2, eps=1e-5)
        bf_s = GpuBuf(drv, f_streams.size * 2)
        bf_u1, bf_u2 = GpuBuf(drv, f_u1.size * 2), GpuBuf(drv, f_u2.size * 2)
        bf_wl, bf_rl = GpuBuf(drv, 6), GpuBuf(drv, 6)
        bf_rd1, bf_rd2 = GpuBuf(drv, 6), GpuBuf(drv, 6)
        bf_nw1, bf_nw2 = GpuBuf(drv, dim * 2), GpuBuf(drv, dim * 2)
        bf_o1, bf_o2 = GpuBuf(drv, 2 * dim * 2), GpuBuf(drv, 2 * dim * 2)
        for buf, arr in (
            (bf_s, f_streams), (bf_u1, f_u1), (bf_u2, f_u2), (bf_wl, f_wl), (bf_rl, f_rl),
            (bf_rd1, f_rd1), (bf_rd2, f_rd2), (bf_nw1, f_nw1), (bf_nw2, f_nw2),
        ):
            buf.upload(f32_to_bf16_bits_np(arr))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_wide_write_read_dual_norm_bf16"),
            (2, 1, 1),
            (384, 1, 1),
            [bf_s, bf_u1, bf_u2, bf_wl, bf_rl, bf_rd1, bf_nw1, bf_o1, bf_rd2, bf_nw2, bf_o2, 2, dim, 0.2, 1e-5],
        )
        got_fo1 = bf16_bits_to_f32_np(bf_o1.download((2, dim), np.uint16))
        got_fo2 = bf16_bits_to_f32_np(bf_o2.download((2, dim), np.uint16))
        got_fs = bf16_bits_to_f32_np(bf_s.download((2, 3, dim), np.uint16))
        fe = max(
            float(np.max(np.abs(got_fo1 - ref_fo1))),
            float(np.max(np.abs(got_fo2 - ref_fo2))),
            float(np.max(np.abs(got_fs - ref_s_after))),
        )
        results["fused_wide_write_read_dual_norm"] = {"max_abs": fe, "pass": fe <= 0.02}
        for b in (bf_s, bf_u1, bf_u2, bf_wl, bf_rl, bf_rd1, bf_rd2, bf_nw1, bf_nw2, bf_o1, bf_o2):
            b.free()

        # 11. Fused gate_down GEMV + argmax_split_bf16
        gd_x = ref.bf16_round(rng.standard_normal((3, 768)).astype(np.float32) * 0.25)
        gd_w = ref.bf16_round(rng.standard_normal((128 + 192, 768)).astype(np.float32) * 0.25)
        ref_gate = gd_x @ gd_w[:128].T
        ref_down = ref.bf16_round(gd_x @ gd_w[128:].T)
        bg_x, bg_w = GpuBuf(drv, gd_x.size * 2), GpuBuf(drv, gd_w.size * 2)
        bg_g, bg_d = GpuBuf(drv, 3 * 128 * 4), GpuBuf(drv, 3 * 192 * 2)
        bg_x.upload(f32_to_bf16_bits_np(gd_x))
        bg_w.upload(f32_to_bf16_bits_np(gd_w))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_bf16_gemv_gate_down"),
            ((128 + 192) // 4, 1, 1),
            (128, 1, 1),
            [bg_x, bg_w, bg_g, bg_d, 3, 128, 192, 768],
        )
        got_g = bg_g.download((3, 128), np.float32)
        got_d = bf16_bits_to_f32_np(bg_d.download((3, 192), np.uint16))
        ge = max(float(np.max(np.abs(got_g - ref_gate))), float(np.max(np.abs(got_d - ref_down))))
        results["fused_bf16_gemv_gate_down"] = {"max_abs": ge, "pass": ge <= 0.02}
        for b in (bg_x, bg_w, bg_g, bg_d):
            b.free()

        # 12. Native Row-Major W8A16 quantize + GEMV (M=1..4 + fused clamped_relu2) + dequant
        wn, wk = 256, 1024
        wx = ref.bf16_round(rng.standard_normal((4, wk)).astype(np.float32) * 0.3)
        ww = ref.bf16_round(rng.standard_normal((wn, wk)).astype(np.float32) * 0.25)
        b_wx = GpuBuf(drv, wx.size * 2)
        b_ww = GpuBuf(drv, ww.size * 2)
        b_wi8 = GpuBuf(drv, wn * wk)
        b_ws = GpuBuf(drv, wn * 4)
        b_wy = GpuBuf(drv, 4 * wn * 2)
        b_wdeq = GpuBuf(drv, wn * wk * 2)
        b_wx.upload(f32_to_bf16_bits_np(wx))
        b_ww.upload(f32_to_bf16_bits_np(ww))
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"),
            (wn, 1, 1),
            (256, 1, 1),
            [b_ww, b_wi8, b_ws, wn, wk],
        )
        wi8_np = b_wi8.download((wn, wk), np.int8)
        ws_np = b_ws.download((wn,), np.float32)
        w_deq_ref = wi8_np.astype(np.float32) * ws_np[:, None]
        # Verify dequant kernel
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_w8_dequant_bf16"),
            (((wk // 8) + 255) // 256, wn, 1),
            (256, 1, 1),
            [b_wi8, b_ws, b_wdeq, wn, wk],
        )
        got_deq = bf16_bits_to_f32_np(b_wdeq.download((wn, wk), np.uint16))
        deq_err = float(np.max(np.abs(got_deq - ref.bf16_round(w_deq_ref))))
        w8_errs = {"dequant_max_abs": deq_err}
        for m_val, fn_name, gx_div in (
            (1, "nemochonk_w8a16_gemv_bf16_m1", 16),
            (2, "nemochonk_w8a16_gemv_bf16_m2", 8),
            (3, "nemochonk_w8a16_gemv_bf16_m3", 8),
            (4, "nemochonk_w8a16_gemv_bf16_m4", 8),
        ):
            launch(
                drv,
                drv.get_function(ops_mod, fn_name),
                ((wn + gx_div - 1) // gx_div, 1, 1),
                (128, 1, 1),
                [b_wx, b_wi8, b_ws, b_wy, wn, wk, 0.0],
            )
            got_m = bf16_bits_to_f32_np(b_wy.download((4, wn), np.uint16)[:m_val])
            ref_m = ref.bf16_round(wx[:m_val] @ w_deq_ref.T)
            w8_errs[f"m{m_val}_max_abs"] = float(np.max(np.abs(got_m - ref_m)))
        # Test fused clamped_relu2 on M=1 with clamp_scale=16.0
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"),
            ((wn + 15) // 16, 1, 1),
            (128, 1, 1),
            [b_wx, b_wi8, b_ws, b_wy, wn, wk, 16.0],
        )
        got_cr = bf16_bits_to_f32_np(b_wy.download((4, wn), np.uint16)[0])
        lin_ref = wx[0] @ w_deq_ref.T
        cr_ref = ref.bf16_round(np.maximum(0.0, ref.bf16_round(16.0 * np.tanh(lin_ref / 16.0))) ** 2)
        w8_errs["m1_fused_relu2_max_abs"] = float(np.max(np.abs(got_cr - cr_ref)))
        w8_errs["pass"] = (
            deq_err <= 1e-4
            and max(w8_errs[f"m{m}_max_abs"] for m in (1, 2, 3, 4)) <= 0.05
            and w8_errs["m1_fused_relu2_max_abs"] <= 0.25
        )
        results["w8a16_rowmajor_gemv_and_dequant"] = w8_errs
        for b in (b_wx, b_ww, b_wi8, b_ws, b_wy, b_wdeq):
            b.free()

        # 13. Chunkwise Parallel WY Tensor-Core GDP prefill vs sequential nemochonk_gdp_recurrent (T=53!)
        wy_t, wy_h = 53, 24
        wy_ch = (wy_t + 15) // 16
        wy_q = ref.bf16_round(rng.standard_normal((wy_t, wy_h, 128)).astype(np.float32) * 0.4)
        wy_k = ref.bf16_round(rng.standard_normal((wy_t, wy_h, 3, 128)).astype(np.float32) * 0.4)
        wy_v = ref.bf16_round(rng.standard_normal((wy_t, wy_h, 3, 64)).astype(np.float32) * 0.4)
        wy_dec = ref.bf16_round(rng.standard_normal((wy_t, wy_h)).astype(np.float32) * 0.5 - 1.5)
        wy_beta = ref.bf16_round(rng.standard_normal((wy_t, wy_h, 3)).astype(np.float32) * 0.5)
        wy_alog = ref.bf16_round(rng.standard_normal((wy_h,)).astype(np.float32) * 0.3 - 1.0)
        wy_dt = ref.bf16_round(rng.standard_normal((wy_h,)).astype(np.float32) * 0.3)
        wy_s0 = rng.standard_normal((wy_h, 64, 128)).astype(np.float32) * 0.1
        b_wq = GpuBuf(drv, wy_q.size * 2)
        b_wk = GpuBuf(drv, wy_k.size * 2)
        b_wv = GpuBuf(drv, wy_v.size * 2)
        b_wd = GpuBuf(drv, wy_dec.size * 2)
        b_wb = GpuBuf(drv, wy_beta.size * 2)
        b_wa = GpuBuf(drv, wy_alog.size * 2)
        b_wdt = GpuBuf(drv, wy_dt.size * 2)
        b_ws_ref = GpuBuf(drv, wy_s0.nbytes)
        b_ws_wy = GpuBuf(drv, wy_s0.nbytes)
        b_wy_ref = GpuBuf(drv, wy_t * wy_h * 64 * 2)
        b_wy_out = GpuBuf(drv, wy_t * wy_h * 64 * 2)
        b_tw = GpuBuf(drv, wy_ch * wy_h * 48 * 128 * 2)
        b_tu = GpuBuf(drv, wy_ch * wy_h * 48 * 64 * 2)
        b_tkt = GpuBuf(drv, wy_ch * wy_h * 128 * 48 * 2)
        b_tqd = GpuBuf(drv, wy_ch * wy_h * 16 * 128 * 2)
        b_tmq = GpuBuf(drv, wy_ch * wy_h * 16 * 48 * 2)
        b_tdec = GpuBuf(drv, wy_ch * wy_h * 4)
        for buf, arr in (
            (b_wq, wy_q), (b_wk, wy_k), (b_wv, wy_v), (b_wd, wy_dec),
            (b_wb, wy_beta), (b_wa, wy_alog), (b_wdt, wy_dt),
        ):
            buf.upload(f32_to_bf16_bits_np(arr))
        b_ws_ref.upload(wy_s0)
        b_ws_wy.upload(wy_s0)
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_recurrent"),
            (wy_h, 16, 1),
            (128, 1, 1),
            [b_wq, b_wk, b_wv, b_wd, b_wb, b_wa, b_wdt, b_ws_ref, b_wy_ref, wy_t, wy_h, null_ptr, wy_h, wy_h * 3],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_wy_prep"),
            (wy_h, wy_ch, 1),
            (128, 1, 1),
            [b_wq, b_wk, b_wv, b_wd, b_wb, b_wa, b_wdt, b_tw, b_tu, b_tkt, b_tqd, b_tmq, b_tdec, wy_t, wy_h, wy_h, wy_h * 3],
        )
        launch(
            drv,
            drv.get_function(ops_mod, "nemochonk_gdp_wy_scan"),
            (wy_h, 2, 1),
            (256, 1, 1),
            [b_tw, b_tu, b_tkt, b_tqd, b_tmq, b_tdec, b_ws_wy, b_wy_out, wy_t, wy_h],
        )
        got_y_ref = bf16_bits_to_f32_np(b_wy_ref.download((wy_t, wy_h, 64), np.uint16))
        got_y_wy = bf16_bits_to_f32_np(b_wy_out.download((wy_t, wy_h, 64), np.uint16))
        got_s_ref = b_ws_ref.download((wy_h, 64, 128), np.float32)
        got_s_wy = b_ws_wy.download((wy_h, 64, 128), np.float32)
        wy_y_err = float(np.max(np.abs(got_y_wy - got_y_ref)))
        wy_s_err = float(np.max(np.abs(got_s_wy - got_s_ref)))
        results["gdp_wy_tc_prefill_vs_recurrent"] = {
            "y_max_abs": wy_y_err,
            "state_max_abs": wy_s_err,
            "pass": wy_y_err <= 0.015 and wy_s_err <= 0.015,
        }
        for b in (
            b_wq, b_wk, b_wv, b_wd, b_wb, b_wa, b_wdt, b_ws_ref, b_ws_wy,
            b_wy_ref, b_wy_out, b_tw, b_tu, b_tkt, b_tqd, b_tmq, b_tdec,
        ):
            b.free()

        # 14. TILE_M=32 Grouped MXFP4 (T=28 tokens on 1 expert -> exercises all 4 N=8 groups!)
        t32_m, t32_inter, t32_lat = 28, 4096, 768
        t32_z = ref.bf16_round(rng.standard_normal((t32_m, t32_lat)).astype(np.float32) * 0.25)
        t32_w1 = rng.integers(0, 256, size=(1, t32_inter, t32_lat // 2), dtype=np.uint8)
        t32_s1 = rng.integers(116, 121, size=(1, t32_inter, t32_lat // 32), dtype=np.uint8)
        t32_w2 = rng.integers(0, 256, size=(1, t32_lat, t32_inter // 2), dtype=np.uint8)
        t32_s2 = rng.integers(116, 121, size=(1, t32_lat, t32_inter // 32), dtype=np.uint8)
        t32_ids = np.zeros((t32_m, 1), dtype=np.int32)
        bt_z = GpuBuf(drv, t32_z.size * 2)
        bt_w1, bt_s1 = GpuBuf(drv, t32_w1.nbytes), GpuBuf(drv, t32_s1.nbytes)
        bt_w2, bt_s2 = GpuBuf(drv, t32_w2.nbytes), GpuBuf(drv, t32_s2.nbytes)
        bt_ids = GpuBuf(drv, t32_ids.nbytes)
        bt_act_ref, bt_nz_ref = GpuBuf(drv, t32_m * t32_inter * 2), GpuBuf(drv, t32_m * 4 * 4)
        bt_y_ref = GpuBuf(drv, t32_m * t32_lat * 2)
        bt_act_g, bt_nz_g = GpuBuf(drv, t32_m * t32_inter * 2), GpuBuf(drv, t32_m * 4 * 4)
        bt_y_g = GpuBuf(drv, t32_m * t32_lat * 2)
        bt_sp, bt_te, bt_ts, bt_tl, bt_nt = (
            GpuBuf(drv, t32_m * 4), GpuBuf(drv, 16), GpuBuf(drv, 16), GpuBuf(drv, 16), GpuBuf(drv, 4)
        )
        bt_z.upload(f32_to_bf16_bits_np(t32_z))
        bt_w1.upload(t32_w1); bt_s1.upload(t32_s1); bt_w2.upload(t32_w2); bt_s2.upload(t32_s2); bt_ids.upload(t32_ids)
        launch(drv, drv.get_function(mx_mod, "nemochonk_zero_u32"), (1, 1, 1), (128, 1, 1), [bt_nz_ref, t32_m * 4])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_w1_relu2_gemv"), (t32_inter // 32, t32_m, 1), (256, 1, 1),
               [bt_z, bt_w1, bt_s1, bt_ids, bt_act_ref, bt_nz_ref, t32_m, 1, t32_inter, t32_lat, 16.0])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_w2_exp_gemv"), (t32_lat // 8, t32_m, 1), (256, 1, 1),
               [bt_act_ref, bt_nz_ref, bt_w2, bt_s2, bt_ids, bt_y_ref, t32_m, 1, t32_lat, t32_inter])
        launch(drv, drv.get_function(mx_mod, "nemochonk_moe_group_tokens"), (1, 1, 1), (512, 1, 1),
               [bt_ids, bt_sp, bt_te, bt_ts, bt_tl, bt_nt, t32_m, 1])
        launch(drv, drv.get_function(mx_mod, "nemochonk_moe_gather_z_fp16"), (t32_m, 1, 1), (96, 1, 1),
               [bt_z, bt_sp, bt_y_g, bt_nz_g, t32_m, 2, 1, t32_lat])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w1_relu2"), (t32_inter // 256, 2, 1), (256, 1, 1),
               [bt_y_g, bt_w1, bt_s1, bt_te, bt_ts, bt_tl, bt_nt, bt_act_g, bt_nz_g, t32_inter, t32_lat, 16.0], smem=W1_SMEM)
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w2_exp"), (t32_lat // 256, 2, 1), (256, 1, 1),
               [bt_act_g, bt_nz_g, bt_w2, bt_s2, bt_sp, bt_te, bt_ts, bt_tl, bt_nt, bt_y_g, t32_lat, t32_inter], smem=W2_SMEM)
        got_t32_ref = bf16_bits_to_f32_np(bt_y_ref.download((t32_m, t32_lat), np.uint16))
        got_t32_g = bf16_bits_to_f32_np(bt_y_g.download((t32_m, t32_lat), np.uint16))
        t32_err = float(np.max(np.abs(got_t32_g - got_t32_ref)))
        t32_nt = int(bt_nt.download((1,), np.int32)[0])
        results["mxfp4_grouped_tile32_28tok"] = {
            "num_tiles": t32_nt,
            "max_abs": t32_err,
            "pass": t32_nt == 1 and t32_err <= 0.05,
        }
        for b in (bt_z, bt_w1, bt_s1, bt_w2, bt_s2, bt_ids, bt_act_ref, bt_nz_ref, bt_y_ref, bt_act_g, bt_nz_g, bt_y_g, bt_sp, bt_te, bt_ts, bt_tl, bt_nt):
            b.free()

        # 15. Wave 8: Tensor-Core DSA Indexer Score Prefill vs scalar dsa_indexer_score
        tc_m, tc_start, tc_topk = 35, 1100, 1024
        tc_stride = tc_start + tc_m
        tc_q_fp8 = rng.integers(0, 120, size=(tc_m, 4, 128), dtype=np.uint8)
        tc_w_eff = rng.standard_normal((tc_m, 4)).astype(np.float32) * 0.5
        tc_k_cache = np.zeros((tc_stride, 132), dtype=np.uint8)
        tc_k_cache[:, :128] = rng.integers(0, 120, size=(tc_stride, 128), dtype=np.uint8)
        tc_k_scales = (rng.uniform(0.1, 2.0, size=(tc_stride,)).astype(np.float32))
        tc_k_cache[:, 128:132] = tc_k_scales.view(np.uint8).reshape(tc_stride, 4)
        b_tcq, b_tcw, b_tck = GpuBuf(drv, tc_q_fp8.nbytes), GpuBuf(drv, tc_w_eff.nbytes), GpuBuf(drv, tc_k_cache.nbytes)
        b_scs, b_sct = GpuBuf(drv, tc_m * tc_stride * 4), GpuBuf(drv, tc_m * tc_stride * 4)
        b_tcq.upload(tc_q_fp8); b_tcw.upload(tc_w_eff); b_tck.upload(tc_k_cache)
        b_scs.upload(np.zeros((tc_m, tc_stride), np.float32)); b_sct.upload(np.zeros((tc_m, tc_stride), np.float32))
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_indexer_score"), ((tc_stride + 3) // 4, tc_m, 1), (128, 1, 1),
               [b_tcq, b_tcw, b_tck, b_scs, tc_start, tc_m, tc_stride, tc_topk, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_indexer_score_tc"), ((tc_stride + 1023) // 1024, (tc_m + 31) // 32, 1), (256, 1, 1),
               [b_tcq, b_tcw, b_tck, b_sct, tc_start, tc_m, tc_stride, tc_topk])
        got_scs = b_scs.download((tc_m, tc_stride), np.float32)
        got_sct = b_sct.download((tc_m, tc_stride), np.float32)
        # Compare valid causal entries (j < tc_start + t + 1)
        tc_max_err = 0.0
        tc_max_mag = 1.0
        for ti in range(tc_m):
            cl = tc_start + ti + 1
            diff = np.abs(got_sct[ti, :cl] - got_scs[ti, :cl])
            tc_max_err = max(tc_max_err, float(np.max(diff)))
            tc_max_mag = max(tc_max_mag, float(np.max(np.abs(got_scs[ti, :cl]))))
        tc_rel = tc_max_err / tc_max_mag
        results["dsa_indexer_score_tc_vs_scalar"] = {
            "max_abs": tc_max_err,
            "rel_to_peak": tc_rel,
            "pass": tc_rel <= 1e-5,
        }
        for b in (b_tcq, b_tcw, b_tck, b_scs, b_sct):
            b.free()

        # 16. Wave 8: 2D Tiled Conv1D Prefill + Commit State vs 1D Conv1D
        c2_m, c2_q, c2_k, c2_v, c2_g = 37, 3072, 9216, 4608, 1536
        c2_str = c2_q + c2_k + c2_v + c2_g
        c2_in = ref.bf16_round(rng.standard_normal((c2_m, c2_str)).astype(np.float32) * 0.3)
        c2_wq = ref.bf16_round(rng.standard_normal((c2_q, 4)).astype(np.float32) * 0.25)
        c2_wk = ref.bf16_round(rng.standard_normal((c2_k, 4)).astype(np.float32) * 0.25)
        c2_wv = ref.bf16_round(rng.standard_normal((c2_v, 4)).astype(np.float32) * 0.25)
        c2_sq0 = ref.bf16_round(rng.standard_normal((c2_q, 3)).astype(np.float32) * 0.2)
        c2_sk0 = ref.bf16_round(rng.standard_normal((c2_k, 3)).astype(np.float32) * 0.2)
        c2_sv0 = ref.bf16_round(rng.standard_normal((c2_v, 3)).astype(np.float32) * 0.2)
        bc_in = GpuBuf(drv, c2_in.size * 2)
        bc_wq, bc_wk, bc_wv = GpuBuf(drv, c2_wq.size * 2), GpuBuf(drv, c2_wk.size * 2), GpuBuf(drv, c2_wv.size * 2)
        bc_sq1, bc_sk1, bc_sv1 = GpuBuf(drv, c2_sq0.size * 2), GpuBuf(drv, c2_sk0.size * 2), GpuBuf(drv, c2_sv0.size * 2)
        bc_sq2, bc_sk2, bc_sv2 = GpuBuf(drv, c2_sq0.size * 2), GpuBuf(drv, c2_sk0.size * 2), GpuBuf(drv, c2_sv0.size * 2)
        bc_yq1, bc_yk1, bc_yv1 = GpuBuf(drv, c2_m * c2_q * 2), GpuBuf(drv, c2_m * c2_k * 2), GpuBuf(drv, c2_m * c2_v * 2)
        bc_yq2, bc_yk2, bc_yv2 = GpuBuf(drv, c2_m * c2_q * 2), GpuBuf(drv, c2_m * c2_k * 2), GpuBuf(drv, c2_m * c2_v * 2)
        bc_in.upload(f32_to_bf16_bits_np(c2_in))
        bc_wq.upload(f32_to_bf16_bits_np(c2_wq)); bc_wk.upload(f32_to_bf16_bits_np(c2_wk)); bc_wv.upload(f32_to_bf16_bits_np(c2_wv))
        for dst_b, src_a in ((bc_sq1, c2_sq0), (bc_sq2, c2_sq0), (bc_sk1, c2_sk0), (bc_sk2, c2_sk0), (bc_sv1, c2_sv0), (bc_sv2, c2_sv0)):
            dst_b.upload(f32_to_bf16_bits_np(src_a))
        c2_tot = c2_q + c2_k + c2_v
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_silu"), ((c2_tot + 255) // 256, 1, 1), (256, 1, 1),
               [bc_in, bc_wq, bc_wk, bc_wv, bc_sq1, bc_sk1, bc_sv1, bc_yq1, bc_yk1, bc_yv1, c2_m, c2_str, c2_q, c2_k, c2_v, null_ptr, null_ptr, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_silu_prefill"), ((c2_tot + 255) // 256, (c2_m + 15) // 16, 1), (256, 1, 1),
               [bc_in, bc_wq, bc_wk, bc_wv, bc_sq2, bc_sk2, bc_sv2, bc_yq2, bc_yk2, bc_yv2, c2_m, c2_str, c2_q, c2_k, c2_v])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_commit_state"), ((c2_tot + 255) // 256, 1, 1), (256, 1, 1),
               [bc_in, bc_sq2, bc_sk2, bc_sv2, c2_m, c2_str, c2_q, c2_k, c2_v])
        c2_y_exact = (
            np.array_equal(bc_yq1.download((c2_m, c2_q), np.uint16), bc_yq2.download((c2_m, c2_q), np.uint16))
            and np.array_equal(bc_yk1.download((c2_m, c2_k), np.uint16), bc_yk2.download((c2_m, c2_k), np.uint16))
            and np.array_equal(bc_yv1.download((c2_m, c2_v), np.uint16), bc_yv2.download((c2_m, c2_v), np.uint16))
        )
        c2_st_exact = (
            np.array_equal(bc_sq1.download((c2_q, 3), np.uint16), bc_sq2.download((c2_q, 3), np.uint16))
            and np.array_equal(bc_sk1.download((c2_k, 3), np.uint16), bc_sk2.download((c2_k, 3), np.uint16))
            and np.array_equal(bc_sv1.download((c2_v, 3), np.uint16), bc_sv2.download((c2_v, 3), np.uint16))
        )
        results["gdp_conv1d_2d_prefill_vs_1d"] = {
            "y_bit_exact": bool(c2_y_exact),
            "state_bit_exact": bool(c2_st_exact),
            "pass": bool(c2_y_exact and c2_st_exact),
        }
        for b in (bc_in, bc_wq, bc_wk, bc_wv, bc_sq1, bc_sk1, bc_sv1, bc_sq2, bc_sk2, bc_sv2, bc_yq1, bc_yk1, bc_yv1, bc_yq2, bc_yk2, bc_yv2):
            b.free()

        # 17. Wave 8: 3-in-1 Fused GDP M=1 Step vs 3 separate kernels + pre-scaled half2 W8A16 GEMV & fused qkvg+db
        gf_nh = 24
        gf_q, gf_k, gf_v, gf_o = gf_nh * 128, gf_nh * 3 * 128, gf_nh * 3 * 64, gf_nh * 64
        gf_str = gf_q + gf_k + gf_v + gf_o
        gf_qkvg = ref.bf16_round(rng.standard_normal((1, gf_str)).astype(np.float32) * 0.3)
        gf_db = ref.bf16_round(rng.standard_normal((1, gf_nh * 4)).astype(np.float32) * 0.3)
        gf_wq = ref.bf16_round(rng.standard_normal((gf_q, 4)).astype(np.float32) * 0.25)
        gf_wk = ref.bf16_round(rng.standard_normal((gf_k, 4)).astype(np.float32) * 0.25)
        gf_wv = ref.bf16_round(rng.standard_normal((gf_v, 4)).astype(np.float32) * 0.25)
        gf_sq0 = ref.bf16_round(rng.standard_normal((gf_q, 3)).astype(np.float32) * 0.2)
        gf_sk0 = ref.bf16_round(rng.standard_normal((gf_k, 3)).astype(np.float32) * 0.2)
        gf_sv0 = ref.bf16_round(rng.standard_normal((gf_v, 3)).astype(np.float32) * 0.2)
        gf_alog = ref.bf16_round(rng.standard_normal((gf_nh,)).astype(np.float32) * 0.5)
        gf_dt = ref.bf16_round(rng.standard_normal((gf_nh,)).astype(np.float32) * 0.5)
        gf_on = ref.bf16_round(np.ones((gf_nh, 64), np.float32) + 0.1 * rng.standard_normal((gf_nh, 64)).astype(np.float32))
        gf_ssm0 = (rng.standard_normal((gf_nh, 64, 128)).astype(np.float32) * 0.1)
        bg_qkvg, bg_db = GpuBuf(drv, gf_qkvg.size * 2), GpuBuf(drv, gf_db.size * 2)
        bg_wq, bg_wk, bg_wv = GpuBuf(drv, gf_wq.size * 2), GpuBuf(drv, gf_wk.size * 2), GpuBuf(drv, gf_wv.size * 2)
        bg_sq1, bg_sk1, bg_sv1 = GpuBuf(drv, gf_sq0.size * 2), GpuBuf(drv, gf_sk0.size * 2), GpuBuf(drv, gf_sv0.size * 2)
        bg_sq2, bg_sk2, bg_sv2 = GpuBuf(drv, gf_sq0.size * 2), GpuBuf(drv, gf_sk0.size * 2), GpuBuf(drv, gf_sv0.size * 2)
        bg_qc, bg_kc, bg_vc = GpuBuf(drv, gf_q * 2), GpuBuf(drv, gf_k * 2), GpuBuf(drv, gf_v * 2)
        bg_al, bg_dt, bg_on = GpuBuf(drv, gf_alog.size * 2), GpuBuf(drv, gf_dt.size * 2), GpuBuf(drv, gf_on.size * 2)
        bg_s1, bg_s2 = GpuBuf(drv, gf_ssm0.nbytes), GpuBuf(drv, gf_ssm0.nbytes)
        bg_y1, bg_o1, bg_o2 = GpuBuf(drv, gf_o * 2), GpuBuf(drv, gf_o * 2), GpuBuf(drv, gf_o * 2)
        bg_qkvg.upload(f32_to_bf16_bits_np(gf_qkvg)); bg_db.upload(f32_to_bf16_bits_np(gf_db))
        bg_wq.upload(f32_to_bf16_bits_np(gf_wq)); bg_wk.upload(f32_to_bf16_bits_np(gf_wk)); bg_wv.upload(f32_to_bf16_bits_np(gf_wv))
        for db_, sa_ in ((bg_sq1, gf_sq0), (bg_sq2, gf_sq0), (bg_sk1, gf_sk0), (bg_sk2, gf_sk0), (bg_sv1, gf_sv0), (bg_sv2, gf_sv0)):
            db_.upload(f32_to_bf16_bits_np(sa_))
        bg_al.upload(f32_to_bf16_bits_np(gf_alog)); bg_dt.upload(f32_to_bf16_bits_np(gf_dt)); bg_on.upload(f32_to_bf16_bits_np(gf_on))
        bg_s1.upload(gf_ssm0); bg_s2.upload(gf_ssm0)
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_silu"), ((gf_q + gf_k + gf_v + 255) // 256, 1, 1), (256, 1, 1),
               [bg_qkvg, bg_wq, bg_wk, bg_wv, bg_sq1, bg_sk1, bg_sv1, bg_qc, bg_kc, bg_vc, 1, gf_str, gf_q, gf_k, gf_v, null_ptr, null_ptr, null_ptr])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_recurrent"), (gf_nh, 4, 1), (128, 1, 1),
               [bg_qc, bg_kc, bg_vc, bg_db, ctypes.c_uint64(bg_db.ptr.value + gf_nh * 2), bg_al, bg_dt, bg_s1, bg_y1, 1, gf_nh, null_ptr, gf_nh * 4, gf_nh * 4])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_o_norm_gate"), (gf_nh, 1, 1), (64, 1, 1),
               [bg_y1, ctypes.c_uint64(bg_qkvg.ptr.value + (gf_q + gf_k + gf_v) * 2), bg_on, bg_o1, 1, gf_nh, 1e-5, gf_str])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_step_fused_m1"), (gf_nh, 1, 1), (512, 1, 1),
               [bg_qkvg, bg_db, bg_wq, bg_wk, bg_wv, bg_sq2, bg_sk2, bg_sv2, bg_al, bg_dt, bg_on, bg_s2, bg_o2, gf_nh, 1e-5, 0])
        gf_o_err = float(np.max(np.abs(bf16_bits_to_f32_np(bg_o2.download((gf_o,), np.uint16)) - bf16_bits_to_f32_np(bg_o1.download((gf_o,), np.uint16)))))
        gf_s_err = float(np.max(np.abs(bg_s2.download((gf_nh, 64, 128), np.float32) - bg_s1.download((gf_nh, 64, 128), np.float32))))
        results["gdp_step_fused_m1_vs_3kern"] = {
            "o_max_abs": gf_o_err,
            "state_max_abs": gf_s_err,
            "pass": gf_o_err <= 1e-3 and gf_s_err <= 1e-4,
        }
        for b in (bg_qkvg, bg_db, bg_wq, bg_wk, bg_wv, bg_sq1, bg_sk1, bg_sv1, bg_sq2, bg_sk2, bg_sv2, bg_qc, bg_kc, bg_vc, bg_al, bg_dt, bg_on, bg_s1, bg_s2, bg_y1, bg_o1, bg_o2):
            b.free()

        # 18. Wave 8: Pre-scaled half2 W8A16 GEMV (4-row, 2-row, fused qkvg+db) vs BF16 reference
        h2_d, h2_nq, h2_ndb = 3072, 18432, 96
        h2_x = ref.bf16_round(rng.standard_normal((1, h2_d)).astype(np.float32) * 0.5)
        h2_x_fp16 = (h2_x * 0.0625).astype(np.float16).view(np.uint16)
        h2_wq_bf = ref.bf16_round(rng.standard_normal((h2_nq, h2_d)).astype(np.float32) * 0.05)
        h2_wdb_bf = ref.bf16_round(rng.standard_normal((h2_ndb, h2_d)).astype(np.float32) * 0.05)
        b_h2x, b_h2bf = GpuBuf(drv, h2_x_fp16.nbytes), GpuBuf(drv, h2_x.size * 2)
        b_h2wq_bf, b_h2wq_i8, b_h2wq_sc = GpuBuf(drv, h2_wq_bf.size * 2), GpuBuf(drv, h2_nq * h2_d), GpuBuf(drv, h2_nq * 4)
        b_h2wdb = GpuBuf(drv, h2_wdb_bf.size * 2)
        b_h2yq_ref, b_h2yq_f, b_h2yq_2r = GpuBuf(drv, h2_nq * 2), GpuBuf(drv, h2_nq * 2), GpuBuf(drv, h2_nq * 2)
        b_h2ydb_ref, b_h2ydb_f = GpuBuf(drv, h2_ndb * 2), GpuBuf(drv, h2_ndb * 2)
        b_h2x.upload(h2_x_fp16); b_h2bf.upload(f32_to_bf16_bits_np(h2_x))
        b_h2wq_bf.upload(f32_to_bf16_bits_np(h2_wq_bf)); b_h2wdb.upload(f32_to_bf16_bits_np(h2_wdb_bf))
        launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (h2_nq, 1, 1), (256, 1, 1),
               [b_h2wq_bf, b_h2wq_i8, b_h2wq_sc, h2_nq, h2_d])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"), ((h2_nq + 15) // 16, 1, 1), (128, 1, 1),
               [b_h2bf, b_h2wq_i8, b_h2wq_sc, b_h2yq_ref, h2_nq, h2_d, 0.0])
        launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_bf16"), (h2_ndb, 1, 1), (32, 1, 1),
               [b_h2bf, b_h2wdb, b_h2ydb_ref, 1, h2_ndb, h2_d])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_qkvg_bf16_db_h2_m1"), ((h2_nq + 15) // 16 + (h2_ndb + 3) // 4, 1, 1), (128, 1, 1),
               [b_h2bf, b_h2wq_i8, b_h2wq_sc, b_h2wdb, b_h2yq_f, b_h2ydb_f, h2_nq, h2_ndb, h2_d])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_h2_m1_2row"), ((h2_nq + 7) // 8, 1, 1), (128, 1, 1),
               [b_h2x, b_h2wq_i8, b_h2wq_sc, b_h2yq_2r, h2_nq, h2_d, 0.0, 0])
        err_q = float(np.max(np.abs(bf16_bits_to_f32_np(b_h2yq_f.download((h2_nq,), np.uint16)) - bf16_bits_to_f32_np(b_h2yq_ref.download((h2_nq,), np.uint16)))))
        err_2r = float(np.max(np.abs(bf16_bits_to_f32_np(b_h2yq_2r.download((h2_nq,), np.uint16)) - bf16_bits_to_f32_np(b_h2yq_ref.download((h2_nq,), np.uint16)))))
        err_db = float(np.max(np.abs(bf16_bits_to_f32_np(b_h2ydb_f.download((h2_ndb,), np.uint16)) - bf16_bits_to_f32_np(b_h2ydb_ref.download((h2_ndb,), np.uint16)))))
        results["w8a16_h2_and_fused_qkvg_db_m1"] = {
            "qkvg_max_abs": err_q,
            "two_row_max_abs": err_2r,
            "db_max_abs": err_db,
            "pass": err_q <= 0.035 and err_2r <= 0.035 and err_db <= 0.035,
        }
        for b in (b_h2x, b_h2bf, b_h2wq_bf, b_h2wq_i8, b_h2wq_sc, b_h2wdb, b_h2yq_ref, b_h2yq_f, b_h2yq_2r, b_h2ydb_ref, b_h2ydb_f):
            b.free()

        # 19. Wave 8: TILE_M=64 Grouped MXFP4 (T=60 tokens on 1 expert -> exercises all 8 N=8 groups!)
        t64_m, t64_inter, t64_lat = 60, 4096, 768
        t64_z = ref.bf16_round(rng.standard_normal((t64_m, t64_lat)).astype(np.float32) * 0.25)
        t64_w1 = rng.integers(0, 256, size=(1, t64_inter, t64_lat // 2), dtype=np.uint8)
        t64_s1 = rng.integers(116, 121, size=(1, t64_inter, t64_lat // 32), dtype=np.uint8)
        t64_w2 = rng.integers(0, 256, size=(1, t64_lat, t64_inter // 2), dtype=np.uint8)
        t64_s2 = rng.integers(116, 121, size=(1, t64_lat, t64_inter // 32), dtype=np.uint8)
        t64_ids = np.zeros((t64_m, 1), dtype=np.int32)
        b64_z = GpuBuf(drv, t64_z.size * 2)
        b64_w1, b64_s1 = GpuBuf(drv, t64_w1.nbytes), GpuBuf(drv, t64_s1.nbytes)
        b64_w2, b64_s2 = GpuBuf(drv, t64_w2.nbytes), GpuBuf(drv, t64_s2.nbytes)
        b64_ids = GpuBuf(drv, t64_ids.nbytes)
        b64_act_r, b64_nz_r, b64_y_r = GpuBuf(drv, t64_m * t64_inter * 2), GpuBuf(drv, t64_m * 16), GpuBuf(drv, t64_m * t64_lat * 2)
        b64_act_g, b64_nz_g, b64_y_g = GpuBuf(drv, t64_m * t64_inter * 2), GpuBuf(drv, t64_m * 16), GpuBuf(drv, t64_m * t64_lat * 2)
        b64_sp, b64_te, b64_ts, b64_tl, b64_nt = (GpuBuf(drv, t64_m * 4), GpuBuf(drv, 16), GpuBuf(drv, 16), GpuBuf(drv, 16), GpuBuf(drv, 4))
        b64_z.upload(f32_to_bf16_bits_np(t64_z))
        b64_w1.upload(t64_w1); b64_s1.upload(t64_s1); b64_w2.upload(t64_w2); b64_s2.upload(t64_s2); b64_ids.upload(t64_ids)
        launch(drv, drv.get_function(mx_mod, "nemochonk_zero_u32"), (2, 1, 1), (128, 1, 1), [b64_nz_r, t64_m * 4])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_w1_relu2_gemv"), (t64_inter // 32, t64_m, 1), (256, 1, 1),
               [b64_z, b64_w1, b64_s1, b64_ids, b64_act_r, b64_nz_r, t64_m, 1, t64_inter, t64_lat, 16.0])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_w2_exp_gemv"), (t64_lat // 8, t64_m, 1), (256, 1, 1),
               [b64_act_r, b64_nz_r, b64_w2, b64_s2, b64_ids, b64_y_r, t64_m, 1, t64_lat, t64_inter])
        launch(drv, drv.get_function(mx_mod, "nemochonk_moe_group_tokens"), (1, 1, 1), (512, 1, 1),
               [b64_ids, b64_sp, b64_te, b64_ts, b64_tl, b64_nt, t64_m, 1])
        launch(drv, drv.get_function(mx_mod, "nemochonk_moe_gather_z_fp16"), (t64_m, 1, 1), (96, 1, 1),
               [b64_z, b64_sp, b64_y_g, b64_nz_g, t64_m, 2, 1, t64_lat])
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w1_relu2"), (t64_inter // 256, 2, 1), (256, 1, 1),
               [b64_y_g, b64_w1, b64_s1, b64_te, b64_ts, b64_tl, b64_nt, b64_act_g, b64_nz_g, t64_inter, t64_lat, 16.0], smem=W1_SMEM)
        launch(drv, drv.get_function(mx_mod, "nemochonk_mxfp4_grouped_w2_exp"), (t64_lat // 256, 2, 1), (256, 1, 1),
               [b64_act_g, b64_nz_g, b64_w2, b64_s2, b64_sp, b64_te, b64_ts, b64_tl, b64_nt, b64_y_g, t64_lat, t64_inter], smem=W2_SMEM)
        t64_err = float(np.max(np.abs(bf16_bits_to_f32_np(b64_y_g.download((t64_m, t64_lat), np.uint16)) - bf16_bits_to_f32_np(b64_y_r.download((t64_m, t64_lat), np.uint16)))))
        t64_nt = int(b64_nt.download((1,), np.int32)[0])
        results["mxfp4_grouped_tile64_60tok"] = {
            "num_tiles": t64_nt,
            "max_abs": t64_err,
            "pass": t64_nt == 1 and t64_err <= 0.05,
        }
        for b in (b64_z, b64_w1, b64_s1, b64_w2, b64_s2, b64_ids, b64_act_r, b64_nz_r, b64_y_r, b64_act_g, b64_nz_g, b64_y_g, b64_sp, b64_te, b64_ts, b64_tl, b64_nt):
            b.free()

        # 20. Wave 9: 3-Way Fused DSA Projections (w_qkv + w_idx_kw + LN+idx_wq_b) M=1 vs separate
        f_k, f_qkv_n, f_ikw_n, f_iq_n = 3072, 4608, 160, 512
        f_x = ref.bf16_round(rng.standard_normal((1, f_k)).astype(np.float32) * 0.5)
        f_wqkv_bf = ref.bf16_round(rng.standard_normal((f_qkv_n, f_k)).astype(np.float32) * 0.04)
        f_wikw_bf = ref.bf16_round(rng.standard_normal((f_ikw_n, f_k)).astype(np.float32) * 0.05)
        f_ln_w = ref.bf16_round(np.ones((f_k,), np.float32) + 0.1 * rng.standard_normal((f_k,)).astype(np.float32))
        f_ln_b = ref.bf16_round(rng.standard_normal((f_k,)).astype(np.float32) * 0.1)
        f_wiq_bf = ref.bf16_round(rng.standard_normal((f_iq_n, f_k)).astype(np.float32) * 0.05)
        bf_x = GpuBuf(drv, f_k * 2)
        bf_qkv_bf, bf_qkv_i8, bf_qkv_sc = GpuBuf(drv, f_qkv_n * f_k * 2), GpuBuf(drv, f_qkv_n * f_k), GpuBuf(drv, f_qkv_n * 4)
        bf_ikw_w = GpuBuf(drv, f_ikw_n * f_k * 2)
        bf_lnw, bf_lnb, bf_xn = GpuBuf(drv, f_k * 2), GpuBuf(drv, f_k * 2), GpuBuf(drv, f_k * 2)
        bf_iq_bf, bf_iq_i8, bf_iq_sc = GpuBuf(drv, f_iq_n * f_k * 2), GpuBuf(drv, f_iq_n * f_k), GpuBuf(drv, f_iq_n * 4)
        bf_yq_r, bf_yikw_r, bf_yiq_r = GpuBuf(drv, f_qkv_n * 2), GpuBuf(drv, f_ikw_n * 2), GpuBuf(drv, f_iq_n * 2)
        bf_yq_f, bf_yikw_f, bf_yiq_f = GpuBuf(drv, f_qkv_n * 2), GpuBuf(drv, f_ikw_n * 2), GpuBuf(drv, f_iq_n * 2)
        bf_x.upload(f32_to_bf16_bits_np(f_x)); bf_qkv_bf.upload(f32_to_bf16_bits_np(f_wqkv_bf))
        bf_ikw_w.upload(f32_to_bf16_bits_np(f_wikw_bf)); bf_lnw.upload(f32_to_bf16_bits_np(f_ln_w))
        bf_lnb.upload(f32_to_bf16_bits_np(f_ln_b)); bf_iq_bf.upload(f32_to_bf16_bits_np(f_wiq_bf))
        launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (f_qkv_n, 1, 1), (256, 1, 1),
               [bf_qkv_bf, bf_qkv_i8, bf_qkv_sc, f_qkv_n, f_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (f_iq_n, 1, 1), (256, 1, 1),
               [bf_iq_bf, bf_iq_i8, bf_iq_sc, f_iq_n, f_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"), (f_qkv_n // 16, 1, 1), (128, 1, 1),
               [bf_x, bf_qkv_i8, bf_qkv_sc, bf_yq_r, f_qkv_n, f_k, 0.0])
        launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_bf16"), (f_ikw_n // 4, 1, 1), (128, 1, 1),
               [bf_x, bf_ikw_w, bf_yikw_r, 1, f_ikw_n, f_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_layernorm_bf16"), (1, 1, 1), (256, 1, 1),
               [bf_x, bf_lnw, bf_lnb, bf_xn, 1, f_k, 1e-6, f_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"), (f_iq_n // 16, 1, 1), (128, 1, 1),
               [bf_xn, bf_iq_i8, bf_iq_sc, bf_yiq_r, f_iq_n, f_k, 0.0])
        grid_f = f_qkv_n // 16 + f_ikw_n // 4 + f_iq_n // 16
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_qkv_idx_fused_m1"), (grid_f, 1, 1), (128, 1, 1),
               [bf_x, bf_qkv_i8, bf_qkv_sc, bf_ikw_w, bf_lnw, bf_lnb, bf_iq_i8, bf_iq_sc, bf_yq_f, bf_yikw_f, bf_yiq_f, f_qkv_n, f_ikw_n, f_iq_n, f_k, 1e-6])
        err_qkv = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yq_f.download((f_qkv_n,), np.uint16)) - bf16_bits_to_f32_np(bf_yq_r.download((f_qkv_n,), np.uint16)))))
        err_ikw = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yikw_f.download((f_ikw_n,), np.uint16)) - bf16_bits_to_f32_np(bf_yikw_r.download((f_ikw_n,), np.uint16)))))
        err_iq = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yiq_f.download((f_iq_n,), np.uint16)) - bf16_bits_to_f32_np(bf_yiq_r.download((f_iq_n,), np.uint16)))))
        results["dsa_qkv_idx_fused_m1"] = {
            "qkv_max_abs": err_qkv,
            "ikw_max_abs": err_ikw,
            "iq_max_abs": err_iq,
            "pass": err_qkv == 0.0 and err_ikw == 0.0 and err_iq <= 0.015,
        }
        for b in (bf_x, bf_qkv_bf, bf_qkv_i8, bf_qkv_sc, bf_ikw_w, bf_lnw, bf_lnb, bf_xn, bf_iq_bf, bf_iq_i8, bf_iq_sc, bf_yq_r, bf_yikw_r, bf_yiq_r, bf_yq_f, bf_yikw_f, bf_yiq_f):
            b.free()

        # 22. Wave 9: Fused idx_k LN + DSA FP8 KV write vs separate
        dk_k = ref.bf16_round(rng.standard_normal((1, 256)).astype(np.float32))
        dk_v = ref.bf16_round(rng.standard_normal((1, 256)).astype(np.float32))
        dk_ikw = ref.bf16_round(rng.standard_normal((1, 132)).astype(np.float32))
        dk_lnw = ref.bf16_round(np.ones((128,), np.float32) + 0.1 * rng.standard_normal((128,)).astype(np.float32))
        dk_lnb = ref.bf16_round(rng.standard_normal((128,)).astype(np.float32) * 0.1)
        dk_iq = ref.bf16_round(rng.standard_normal((1, 512)).astype(np.float32))
        bdk_k, bdk_v, bdk_ikw = GpuBuf(drv, 512), GpuBuf(drv, 512), GpuBuf(drv, 264)
        bdk_lnw, bdk_lnb, bdk_ikn, bdk_iq = GpuBuf(drv, 256), GpuBuf(drv, 256), GpuBuf(drv, 256), GpuBuf(drv, 1024)
        bdk_kv1, bdk_kv2 = GpuBuf(drv, 528), GpuBuf(drv, 528)
        bdk_ic1, bdk_ic2 = GpuBuf(drv, 132), GpuBuf(drv, 132)
        bdk_qf1, bdk_qf2 = GpuBuf(drv, 512), GpuBuf(drv, 512)
        bdk_we1, bdk_we2 = GpuBuf(drv, 16), GpuBuf(drv, 16)
        bdk_k.upload(f32_to_bf16_bits_np(dk_k)); bdk_v.upload(f32_to_bf16_bits_np(dk_v)); bdk_ikw.upload(f32_to_bf16_bits_np(dk_ikw))
        bdk_lnw.upload(f32_to_bf16_bits_np(dk_lnw)); bdk_lnb.upload(f32_to_bf16_bits_np(dk_lnb)); bdk_iq.upload(f32_to_bf16_bits_np(dk_iq))
        launch(drv, drv.get_function(ops_mod, "nemochonk_layernorm_bf16"), (1, 1, 1), (256, 1, 1),
               [bdk_ikw, bdk_lnw, bdk_lnb, bdk_ikn, 1, 128, 1e-6, 132])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_write_fp8_kv_and_idx"), (1, 1, 1), (256, 1, 1),
               [bdk_k, bdk_v, bdk_ikn, bdk_iq, ctypes.c_uint64(bdk_ikw.ptr.value + 128 * 2),
                bdk_kv1, bdk_ic1, bdk_qf1, bdk_we1, 0, 1, null_ptr, 256, 512, 132])
        launch(drv, drv.get_function(ops_mod, "nemochonk_dsa_write_fp8_kv_and_idx_ln"), (1, 1, 1), (256, 1, 1),
               [bdk_k, bdk_v, bdk_ikw, bdk_lnw, bdk_lnb, bdk_iq, ctypes.c_uint64(bdk_ikw.ptr.value + 128 * 2),
                bdk_kv2, bdk_ic2, bdk_qf2, bdk_we2, 0, 1, null_ptr, 256, 512, 132, 1e-6])
        dk_kv_eq = bool(np.array_equal(bdk_kv1.download((528,), np.uint8), bdk_kv2.download((528,), np.uint8)))
        dk_ic_eq = bool(np.array_equal(bdk_ic1.download((132,), np.uint8), bdk_ic2.download((132,), np.uint8)))
        dk_qf_eq = bool(np.array_equal(bdk_qf1.download((512,), np.uint8), bdk_qf2.download((512,), np.uint8)))
        results["dsa_write_fp8_kv_and_idx_ln"] = {
            "kv_exact": dk_kv_eq,
            "idx_k_exact": dk_ic_eq,
            "idx_q_exact": dk_qf_eq,
            "pass": dk_kv_eq and dk_ic_eq and dk_qf_eq,
        }
        for b in (bdk_k, bdk_v, bdk_ikw, bdk_lnw, bdk_lnb, bdk_ikn, bdk_iq, bdk_kv1, bdk_kv2, bdk_ic1, bdk_ic2, bdk_qf1, bdk_qf2, bdk_we1, bdk_we2):
            b.free()

        # 23. Wave 9: Fused lm_head_w8a16_argmax_m1 vs gemv + argmax_split + argmax_merge
        lm_v, lm_k = 16384, 3072
        lm_x = ref.bf16_round(rng.standard_normal((1, lm_k)).astype(np.float32) * 0.5)
        lm_wbf = ref.bf16_round(rng.standard_normal((lm_v, lm_k)).astype(np.float32) * 0.05)
        blm_x, blm_wbf, blm_wi8, blm_wsc = GpuBuf(drv, lm_k * 2), GpuBuf(drv, lm_v * lm_k * 2), GpuBuf(drv, lm_v * lm_k), GpuBuf(drv, lm_v * 4)
        blm_log, blm_pv, blm_pi = GpuBuf(drv, lm_v * 2), GpuBuf(drv, lm_grid * 4), GpuBuf(drv, lm_grid * 4)
        blm_o1, blm_o2, blm_bc = GpuBuf(drv, 4), GpuBuf(drv, 4), GpuBuf(drv, 4)
        blm_x.upload(f32_to_bf16_bits_np(lm_x)); blm_wbf.upload(f32_to_bf16_bits_np(lm_wbf)); blm_bc.upload(np.zeros((1,), dtype=np.int32))
        launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (lm_v, 1, 1), (256, 1, 1),
               [blm_wbf, blm_wi8, blm_wsc, lm_v, lm_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"), (lm_v // 16, 1, 1), (128, 1, 1),
               [blm_x, blm_wi8, blm_wsc, blm_log, lm_v, lm_k, 0.0])
        launch(drv, drv.get_function(ops_mod, "nemochonk_argmax_split_bf16"), (256, 1, 1), (256, 1, 1),
               [blm_log, blm_pv, blm_pi, lm_v, 256])
        launch(drv, drv.get_function(ops_mod, "nemochonk_argmax_merge_f32"), (1, 1, 1), (256, 1, 1),
               [blm_pv, blm_pi, blm_o1, 256])
        launch(drv, drv.get_function(ops_mod, "nemochonk_lm_head_w8a16_argmax_m1"), (lm_grid, 1, 1), (128, 1, 1),
               [blm_x, blm_wi8, blm_wsc, blm_pv, blm_pi, blm_o2, blm_bc, lm_v, lm_k])
        lm_id1 = int(blm_o1.download((1,), np.int32)[0])
        lm_id2 = int(blm_o2.download((1,), np.int32)[0])
        lm_bc_after = int(blm_bc.download((1,), np.int32)[0])
        results["lm_head_w8a16_argmax_m1"] = {
            "ref_id": lm_id1,
            "fused_id": lm_id2,
            "barrier_reset": lm_bc_after == 0,
            "pass": lm_id1 == lm_id2 and lm_bc_after == 0,
        }
        for b in (blm_x, blm_wbf, blm_wi8, blm_wsc, blm_log, blm_pv, blm_pi, blm_o1, blm_o2, blm_bc):
            b.free()

        # 24. Wave 11: Fused w8a16_qkvg_bf16_db_m2 & _m3 vs separate GEMVs
        for m_val in (2, 3):
            qn_t, dbn_t, k_t = 1024, 96, 3072
            qx = ref.bf16_round(rng.standard_normal((m_val, k_t)).astype(np.float32) * 0.5)
            qw_bf = ref.bf16_round(rng.standard_normal((qn_t, k_t)).astype(np.float32) * 0.05)
            dbw_bf = ref.bf16_round(rng.standard_normal((dbn_t, k_t)).astype(np.float32) * 0.05)
            bx = GpuBuf(drv, m_val * k_t * 2)
            bqw_bf, bqw_i8, bqw_sc = GpuBuf(drv, qn_t * k_t * 2), GpuBuf(drv, qn_t * k_t), GpuBuf(drv, qn_t * 4)
            bdbw = GpuBuf(drv, dbn_t * k_t * 2)
            byq_r, byd_r = GpuBuf(drv, m_val * qn_t * 2), GpuBuf(drv, m_val * dbn_t * 2)
            byq_f, byd_f = GpuBuf(drv, m_val * qn_t * 2), GpuBuf(drv, m_val * dbn_t * 2)
            bx.upload(f32_to_bf16_bits_np(qx)); bqw_bf.upload(f32_to_bf16_bits_np(qw_bf)); bdbw.upload(f32_to_bf16_bits_np(dbw_bf))
            launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (qn_t, 1, 1), (256, 1, 1),
                   [bqw_bf, bqw_i8, bqw_sc, qn_t, k_t])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_w8a16_gemv_bf16_m{m_val}"), (qn_t // 8, 1, 1), (128, 1, 1),
                   [bx, bqw_i8, bqw_sc, byq_r, qn_t, k_t, 0.0])
            launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_bf16"), (dbn_t // 4, 1, 1), (128, 1, 1),
                   [bx, bdbw, byd_r, m_val, dbn_t, k_t])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_w8a16_qkvg_bf16_db_m{m_val}"), (qn_t // 8 + dbn_t // 4, 1, 1), (128, 1, 1),
                   [bx, bqw_i8, bqw_sc, bdbw, byq_f, byd_f, qn_t, dbn_t, k_t])
            eq = float(np.max(np.abs(bf16_bits_to_f32_np(byq_f.download((m_val, qn_t), np.uint16)) - bf16_bits_to_f32_np(byq_r.download((m_val, qn_t), np.uint16)))))
            ed = float(np.max(np.abs(bf16_bits_to_f32_np(byd_f.download((m_val, dbn_t), np.uint16)) - bf16_bits_to_f32_np(byd_r.download((m_val, dbn_t), np.uint16)))))
            results[f"w8a16_qkvg_bf16_db_m{m_val}"] = {
                "qkvg_max_abs": eq,
                "db_max_abs": ed,
                "pass": eq == 0.0 and ed == 0.0,
            }
            for b in (bx, bqw_bf, bqw_i8, bqw_sc, bdbw, byq_r, byd_r, byq_f, byd_f):
                b.free()

        # 25. Wave 11: Fused 3-in-1 multi-token GDP step (M=3, H=24) + snapshots vs unfused
        gm_t, gm_h = 3, 24
        gm_q, gm_k, gm_v, gm_o = gm_h * 128, gm_h * 384, gm_h * 192, gm_h * 64
        gm_qkvg_n, gm_db_n = gm_q + gm_k + gm_v + gm_o, gm_h * 4
        gm_qkvg = ref.bf16_round(rng.standard_normal((gm_t, gm_qkvg_n)).astype(np.float32) * 0.4)
        gm_db = ref.bf16_round(rng.standard_normal((gm_t, gm_db_n)).astype(np.float32) * 0.3)
        gm_wq = ref.bf16_round(rng.standard_normal((gm_q, 4)).astype(np.float32) * 0.25)
        gm_wk = ref.bf16_round(rng.standard_normal((gm_k, 4)).astype(np.float32) * 0.25)
        gm_wv = ref.bf16_round(rng.standard_normal((gm_v, 4)).astype(np.float32) * 0.25)
        gm_sq0 = ref.bf16_round(rng.standard_normal((gm_q, 3)).astype(np.float32) * 0.2)
        gm_sk0 = ref.bf16_round(rng.standard_normal((gm_k, 3)).astype(np.float32) * 0.2)
        gm_sv0 = ref.bf16_round(rng.standard_normal((gm_v, 3)).astype(np.float32) * 0.2)
        gm_alog = ref.bf16_round(rng.standard_normal((gm_h,)).astype(np.float32) * 0.2 - 1.0)
        gm_dt = ref.bf16_round(rng.standard_normal((gm_h,)).astype(np.float32) * 0.2)
        gm_on = ref.bf16_round(np.ones((gm_o,), np.float32) + 0.1 * rng.standard_normal((gm_o,)).astype(np.float32))
        gm_ssm0 = (rng.standard_normal((gm_h, 64, 128)).astype(np.float32) * 0.1)
        bgm_qkvg, bgm_db = GpuBuf(drv, gm_qkvg.size * 2), GpuBuf(drv, gm_db.size * 2)
        bgm_wq, bgm_wk, bgm_wv = GpuBuf(drv, gm_wq.size * 2), GpuBuf(drv, gm_wk.size * 2), GpuBuf(drv, gm_wv.size * 2)
        bgm_alog, bgm_dt, bgm_on = GpuBuf(drv, gm_alog.size * 2), GpuBuf(drv, gm_dt.size * 2), GpuBuf(drv, gm_on.size * 2)
        bgm_sq1, bgm_sk1, bgm_sv1, bgm_ssm1 = GpuBuf(drv, gm_sq0.size * 2), GpuBuf(drv, gm_sk0.size * 2), GpuBuf(drv, gm_sv0.size * 2), GpuBuf(drv, gm_ssm0.nbytes)
        bgm_sq2, bgm_sk2, bgm_sv2, bgm_ssm2 = GpuBuf(drv, gm_sq0.size * 2), GpuBuf(drv, gm_sk0.size * 2), GpuBuf(drv, gm_sv0.size * 2), GpuBuf(drv, gm_ssm0.nbytes)
        bgm_snq1, bgm_snk1, bgm_snv1, bgm_sns1 = GpuBuf(drv, (gm_t - 1) * gm_sq0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_sk0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_sv0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_ssm0.nbytes)
        bgm_snq2, bgm_snk2, bgm_snv2, bgm_sns2 = GpuBuf(drv, (gm_t - 1) * gm_sq0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_sk0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_sv0.size * 2), GpuBuf(drv, (gm_t - 1) * gm_ssm0.nbytes)
        bgm_qc, bgm_kc, bgm_vc, bgm_y = GpuBuf(drv, gm_t * gm_q * 2), GpuBuf(drv, gm_t * gm_k * 2), GpuBuf(drv, gm_t * gm_v * 2), GpuBuf(drv, gm_t * gm_o * 2)
        bgm_o1, bgm_o2 = GpuBuf(drv, gm_t * gm_o * 2), GpuBuf(drv, gm_t * gm_o * 2)
        bgm_qkvg.upload(f32_to_bf16_bits_np(gm_qkvg)); bgm_db.upload(f32_to_bf16_bits_np(gm_db))
        bgm_wq.upload(f32_to_bf16_bits_np(gm_wq)); bgm_wk.upload(f32_to_bf16_bits_np(gm_wk)); bgm_wv.upload(f32_to_bf16_bits_np(gm_wv))
        bgm_alog.upload(f32_to_bf16_bits_np(gm_alog)); bgm_dt.upload(f32_to_bf16_bits_np(gm_dt)); bgm_on.upload(f32_to_bf16_bits_np(gm_on))
        for dst in (bgm_sq1, bgm_sq2): dst.upload(f32_to_bf16_bits_np(gm_sq0))
        for dst in (bgm_sk1, bgm_sk2): dst.upload(f32_to_bf16_bits_np(gm_sk0))
        for dst in (bgm_sv1, bgm_sv2): dst.upload(f32_to_bf16_bits_np(gm_sv0))
        for dst in (bgm_ssm1, bgm_ssm2): dst.upload(gm_ssm0)
        tot_qkv = gm_q + gm_k + gm_v
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_silu"), ((tot_qkv + 255) // 256, 1, 1), (256, 1, 1),
               [bgm_qkvg, bgm_wq, bgm_wk, bgm_wv, bgm_sq1, bgm_sk1, bgm_sv1, bgm_qc, bgm_kc, bgm_vc,
                gm_t, gm_qkvg_n, gm_q, gm_k, gm_v, bgm_snq1, bgm_snk1, bgm_snv1])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_recurrent"), (gm_h, 4, 1), (128, 1, 1),
               [bgm_qc, bgm_kc, bgm_vc, bgm_db, ctypes.c_uint64(bgm_db.ptr.value + gm_h * 2),
                bgm_alog, bgm_dt, bgm_ssm1, bgm_y, gm_t, gm_h, bgm_sns1, gm_db_n, gm_db_n])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_o_norm_gate"), (gm_h, gm_t, 1), (64, 1, 1),
               [bgm_y, ctypes.c_uint64(bgm_qkvg.ptr.value + tot_qkv * 2), bgm_on, bgm_o1, gm_t, gm_h, 1e-6, gm_qkvg_n])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_step_fused_multi"), (gm_h, 1, 1), (512, 1, 1),
               [bgm_qkvg, bgm_db, bgm_wq, bgm_wk, bgm_wv, bgm_sq2, bgm_sk2, bgm_sv2, bgm_alog, bgm_dt, bgm_on,
                bgm_ssm2, bgm_o2, bgm_snq2, bgm_snk2, bgm_snv2, bgm_sns2, gm_t, gm_h, gm_qkvg_n, gm_db_n, 1e-6])
        gm_o_err = float(np.max(np.abs(bf16_bits_to_f32_np(bgm_o2.download((gm_t, gm_o), np.uint16)) - bf16_bits_to_f32_np(bgm_o1.download((gm_t, gm_o), np.uint16)))))
        gm_ssm_err = float(np.max(np.abs(bgm_ssm2.download((gm_h, 64, 128), np.float32) - bgm_ssm1.download((gm_h, 64, 128), np.float32))))
        gm_sn_ssm_err = float(np.max(np.abs(bgm_sns2.download((gm_t - 1, gm_h, 64, 128), np.float32) - bgm_sns1.download((gm_t - 1, gm_h, 64, 128), np.float32))))
        gm_conv_eq = (
            bool(np.array_equal(bgm_sq1.download((gm_q, 3), np.uint16), bgm_sq2.download((gm_q, 3), np.uint16)))
            and bool(np.array_equal(bgm_sk1.download((gm_k, 3), np.uint16), bgm_sk2.download((gm_k, 3), np.uint16)))
            and bool(np.array_equal(bgm_sv1.download((gm_v, 3), np.uint16), bgm_sv2.download((gm_v, 3), np.uint16)))
            and bool(np.array_equal(bgm_snq1.download((gm_t - 1, gm_q, 3), np.uint16), bgm_snq2.download((gm_t - 1, gm_q, 3), np.uint16)))
            and bool(np.array_equal(bgm_snk1.download((gm_t - 1, gm_k, 3), np.uint16), bgm_snk2.download((gm_t - 1, gm_k, 3), np.uint16)))
            and bool(np.array_equal(bgm_snv1.download((gm_t - 1, gm_v, 3), np.uint16), bgm_snv2.download((gm_t - 1, gm_v, 3), np.uint16)))
        )
        results["gdp_step_fused_multi"] = {
            "out_max_abs": gm_o_err,
            "ssm_max_abs": gm_ssm_err,
            "snap_ssm_max_abs": gm_sn_ssm_err,
            "conv_and_snaps_exact": gm_conv_eq,
            "pass": gm_o_err <= 0.015 and gm_ssm_err <= 1e-4 and gm_sn_ssm_err <= 1e-4 and gm_conv_eq,
        }
        for b in (bgm_qkvg, bgm_db, bgm_wq, bgm_wk, bgm_wv, bgm_alog, bgm_dt, bgm_on,
                  bgm_sq1, bgm_sk1, bgm_sv1, bgm_ssm1, bgm_sq2, bgm_sk2, bgm_sv2, bgm_ssm2,
                  bgm_snq1, bgm_snk1, bgm_snv1, bgm_sns1, bgm_snq2, bgm_snk2, bgm_snv2, bgm_sns2,
                  bgm_qc, bgm_kc, bgm_vc, bgm_y, bgm_o1, bgm_o2):
            b.free()

        # 26. Wave 11: 3-way fused DSA projections M=2 & M=3 vs separate kernels
        for m_val in (2, 3):
            f_qkv_n, f_ikw_n, f_iq_n, f_k = 1024, 132, 512, 3072
            fx = ref.bf16_round(rng.standard_normal((m_val, f_k)).astype(np.float32) * 0.5)
            fwqkv = ref.bf16_round(rng.standard_normal((f_qkv_n, f_k)).astype(np.float32) * 0.05)
            fwikw = ref.bf16_round(rng.standard_normal((f_ikw_n, f_k)).astype(np.float32) * 0.05)
            flnw = ref.bf16_round(np.ones((f_k,), np.float32) + 0.1 * rng.standard_normal((f_k,)).astype(np.float32))
            flnb = ref.bf16_round(rng.standard_normal((f_k,)).astype(np.float32) * 0.1)
            fwiq = ref.bf16_round(rng.standard_normal((f_iq_n, f_k)).astype(np.float32) * 0.05)
            bf_x = GpuBuf(drv, m_val * f_k * 2)
            bf_qkv_bf, bf_qkv_i8, bf_qkv_sc = GpuBuf(drv, f_qkv_n * f_k * 2), GpuBuf(drv, f_qkv_n * f_k), GpuBuf(drv, f_qkv_n * 4)
            bf_ikw_w = GpuBuf(drv, f_ikw_n * f_k * 2)
            bf_lnw, bf_lnb, bf_xn = GpuBuf(drv, f_k * 2), GpuBuf(drv, f_k * 2), GpuBuf(drv, m_val * f_k * 2)
            bf_iq_bf, bf_iq_i8, bf_iq_sc = GpuBuf(drv, f_iq_n * f_k * 2), GpuBuf(drv, f_iq_n * f_k), GpuBuf(drv, f_iq_n * 4)
            bf_yq_r, bf_yikw_r, bf_yiq_r = GpuBuf(drv, m_val * f_qkv_n * 2), GpuBuf(drv, m_val * f_ikw_n * 2), GpuBuf(drv, m_val * f_iq_n * 2)
            bf_yq_f, bf_yikw_f, bf_yiq_f = GpuBuf(drv, m_val * f_qkv_n * 2), GpuBuf(drv, m_val * f_ikw_n * 2), GpuBuf(drv, m_val * f_iq_n * 2)
            bf_x.upload(f32_to_bf16_bits_np(fx)); bf_qkv_bf.upload(f32_to_bf16_bits_np(fwqkv))
            bf_ikw_w.upload(f32_to_bf16_bits_np(fwikw)); bf_lnw.upload(f32_to_bf16_bits_np(flnw))
            bf_lnb.upload(f32_to_bf16_bits_np(flnb)); bf_iq_bf.upload(f32_to_bf16_bits_np(fwiq))
            launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (f_qkv_n, 1, 1), (256, 1, 1),
                   [bf_qkv_bf, bf_qkv_i8, bf_qkv_sc, f_qkv_n, f_k])
            launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (f_iq_n, 1, 1), (256, 1, 1),
                   [bf_iq_bf, bf_iq_i8, bf_iq_sc, f_iq_n, f_k])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_w8a16_gemv_bf16_m{m_val}"), (f_qkv_n // 8, 1, 1), (128, 1, 1),
                   [bf_x, bf_qkv_i8, bf_qkv_sc, bf_yq_r, f_qkv_n, f_k, 0.0])
            launch(drv, drv.get_function(ops_mod, "nemochonk_bf16_gemv_bf16"), (f_ikw_n // 4, 1, 1), (128, 1, 1),
                   [bf_x, bf_ikw_w, bf_yikw_r, m_val, f_ikw_n, f_k])
            launch(drv, drv.get_function(ops_mod, "nemochonk_layernorm_bf16"), (m_val, 1, 1), (256, 1, 1),
                   [bf_x, bf_lnw, bf_lnb, bf_xn, m_val, f_k, 1e-6, f_k])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_w8a16_gemv_bf16_m{m_val}"), (f_iq_n // 8, 1, 1), (128, 1, 1),
                   [bf_xn, bf_iq_i8, bf_iq_sc, bf_yiq_r, f_iq_n, f_k, 0.0])
            grid_f = f_qkv_n // 8 + f_ikw_n // 4 + f_iq_n // 8
            launch(drv, drv.get_function(ops_mod, f"nemochonk_dsa_qkv_idx_fused_m{m_val}"), (grid_f, 1, 1), (128, 1, 1),
                   [bf_x, bf_qkv_i8, bf_qkv_sc, bf_ikw_w, bf_lnw, bf_lnb, bf_iq_i8, bf_iq_sc, bf_yq_f, bf_yikw_f, bf_yiq_f, f_qkv_n, f_ikw_n, f_iq_n, f_k, 1e-6])
            eq = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yq_f.download((m_val, f_qkv_n), np.uint16)) - bf16_bits_to_f32_np(bf_yq_r.download((m_val, f_qkv_n), np.uint16)))))
            eikw = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yikw_f.download((m_val, f_ikw_n), np.uint16)) - bf16_bits_to_f32_np(bf_yikw_r.download((m_val, f_ikw_n), np.uint16)))))
            eiq = float(np.max(np.abs(bf16_bits_to_f32_np(bf_yiq_f.download((m_val, f_iq_n), np.uint16)) - bf16_bits_to_f32_np(bf_yiq_r.download((m_val, f_iq_n), np.uint16)))))
            results[f"dsa_qkv_idx_fused_m{m_val}"] = {
                "qkv_max_abs": eq,
                "ikw_max_abs": eikw,
                "iq_max_abs": eiq,
                "pass": eq == 0.0 and eikw == 0.0 and eiq <= 0.015,
            }
            for b in (bf_x, bf_qkv_bf, bf_qkv_i8, bf_qkv_sc, bf_ikw_w, bf_lnw, bf_lnb, bf_xn, bf_iq_bf, bf_iq_i8, bf_iq_sc, bf_yq_r, bf_yikw_r, bf_yiq_r, bf_yq_f, bf_yikw_f, bf_yiq_f):
                b.free()

        # 27. Wave 11: Fused lm_head_w8a16_argmax_m2 & _m3 vs gemv + argmax_split + argmax_merge
        for m_val in (2, 3):
            lm_v, lm_k = 16384, 3072
            lm_x = ref.bf16_round(rng.standard_normal((m_val, lm_k)).astype(np.float32) * 0.5)
            lm_wbf = ref.bf16_round(rng.standard_normal((lm_v, lm_k)).astype(np.float32) * 0.05)
            blm_x, blm_wbf, blm_wi8, blm_wsc = GpuBuf(drv, m_val * lm_k * 2), GpuBuf(drv, lm_v * lm_k * 2), GpuBuf(drv, lm_v * lm_k), GpuBuf(drv, lm_v * 4)
            blm_log = GpuBuf(drv, m_val * lm_v * 2)
            blm_pv, blm_pi = GpuBuf(drv, m_val * lm_grid * 4), GpuBuf(drv, m_val * lm_grid * 4)
            blm_o1, blm_o2, blm_bc = GpuBuf(drv, m_val * 4), GpuBuf(drv, m_val * 4), GpuBuf(drv, 4)
            blm_x.upload(f32_to_bf16_bits_np(lm_x)); blm_wbf.upload(f32_to_bf16_bits_np(lm_wbf)); blm_bc.upload(np.zeros((1,), dtype=np.int32))
            launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w8_rowmajor"), (lm_v, 1, 1), (256, 1, 1),
                   [blm_wbf, blm_wi8, blm_wsc, lm_v, lm_k])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_w8a16_gemv_bf16_m{m_val}"), (lm_v // 8, 1, 1), (128, 1, 1),
                   [blm_x, blm_wi8, blm_wsc, blm_log, lm_v, lm_k, 0.0])
            launch(drv, drv.get_function(ops_mod, "nemochonk_argmax_split_bf16"), (256, m_val, 1), (256, 1, 1),
                   [blm_log, blm_pv, blm_pi, lm_v, 256])
            launch(drv, drv.get_function(ops_mod, "nemochonk_argmax_merge_f32"), (m_val, 1, 1), (256, 1, 1),
                   [blm_pv, blm_pi, blm_o1, 256])
            launch(drv, drv.get_function(ops_mod, f"nemochonk_lm_head_w8a16_argmax_m{m_val}"), (lm_grid, 1, 1), (128, 1, 1),
                   [blm_x, blm_wi8, blm_wsc, blm_pv, blm_pi, blm_o2, blm_bc, lm_v, lm_k])
            ids1 = blm_o1.download((m_val,), np.int32).tolist()
            ids2 = blm_o2.download((m_val,), np.int32).tolist()
            bc_after = int(blm_bc.download((1,), np.int32)[0])
            results[f"lm_head_w8a16_argmax_m{m_val}"] = {
                "ref_ids": ids1,
                "fused_ids": ids2,
                "barrier_reset": bc_after == 0,
                "pass": ids1 == ids2 and bc_after == 0,
            }
            for b in (blm_x, blm_wbf, blm_wi8, blm_wsc, blm_log, blm_pv, blm_pi, blm_o1, blm_o2, blm_bc):
                b.free()

        # 28. Wave 11: Single-launch batched GDP snapshot restore across 4 layers x 3 slots
        rl_layers, rl_slots, rl_slot = 4, 3, 1
        rl_q, rl_k, rl_v, rl_s = 3072 * 3, 9216 * 3, 4608 * 3, 24 * 64 * 128
        rl_bufs = []
        rl_ptrs = []
        rl_exp = []
        for _ in range(rl_layers):
            dq, sq = GpuBuf(drv, rl_q * 2), GpuBuf(drv, rl_slots * rl_q * 2)
            dk, sk = GpuBuf(drv, rl_k * 2), GpuBuf(drv, rl_slots * rl_k * 2)
            dv, sv = GpuBuf(drv, rl_v * 2), GpuBuf(drv, rl_slots * rl_v * 2)
            ds, ss = GpuBuf(drv, rl_s * 4), GpuBuf(drv, rl_slots * rl_s * 4)
            hq = rng.integers(0, 65535, size=(rl_slots, rl_q), dtype=np.uint16)
            hk = rng.integers(0, 65535, size=(rl_slots, rl_k), dtype=np.uint16)
            hv = rng.integers(0, 65535, size=(rl_slots, rl_v), dtype=np.uint16)
            hs = rng.standard_normal((rl_slots, rl_s)).astype(np.float32)
            dq.upload(np.zeros((rl_q,), np.uint16)); sq.upload(hq)
            dk.upload(np.zeros((rl_k,), np.uint16)); sk.upload(hk)
            dv.upload(np.zeros((rl_v,), np.uint16)); sv.upload(hv)
            ds.upload(np.zeros((rl_s,), np.float32)); ss.upload(hs)
            rl_bufs.extend([dq, sq, dk, sk, dv, sv, ds, ss])
            rl_ptrs.extend([dq.ptr.value, sq.ptr.value, dk.ptr.value, sk.ptr.value,
                            dv.ptr.value, sv.ptr.value, ds.ptr.value, ss.ptr.value])
            rl_exp.append((dq, hq[rl_slot], dk, hk[rl_slot], dv, hv[rl_slot], ds, hs[rl_slot]))
        brl_tbl = GpuBuf(drv, len(rl_ptrs) * 8)
        brl_tbl.upload(np.array(rl_ptrs, dtype=np.uint64))
        launch(drv, drv.get_function(ops_mod, "nemochonk_restore_gdp_snapshots_all"), (rl_layers, 16, 1), (256, 1, 1),
               [brl_tbl, rl_layers, rl_slot, rl_q, rl_k, rl_v, rl_s])
        rl_ok = True
        for dq, eq, dk, ek, dv, ev, ds, es in rl_exp:
            rl_ok &= bool(np.array_equal(dq.download((rl_q,), np.uint16), eq))
            rl_ok &= bool(np.array_equal(dk.download((rl_k,), np.uint16), ek))
            rl_ok &= bool(np.array_equal(dv.download((rl_v,), np.uint16), ev))
            rl_ok &= bool(np.array_equal(ds.download((rl_s,), np.float32), es))
        results["restore_gdp_snapshots_all"] = {"layers": rl_layers, "slot": rl_slot, "exact": rl_ok, "pass": rl_ok}
        brl_tbl.free()
        for b in rl_bufs:
            b.free()

        # 29. Wave 11: Native SM80 W4G32 draft lm_head quantizer + fused grid592 argmax parity
        w4_v, w4_k = 16384, 3072
        w4_x = ref.bf16_round(rng.standard_normal((1, w4_k)).astype(np.float32) * 0.5)
        w4_wbf = ref.bf16_round(rng.standard_normal((w4_v, w4_k)).astype(np.float32) * 0.05)
        # Plant a clear top-1 winner so W4G32 and W8A16/BF16 agree unambiguously, plus verify against exact W4G32 NumPy dequant!
        w4_wbf[9876] = ref.bf16_round(w4_x[0] * 0.5)
        bw4_x = GpuBuf(drv, w4_k * 2)
        bw4_wbf = GpuBuf(drv, w4_v * w4_k * 2)
        bw4_u4 = GpuBuf(drv, w4_v * (w4_k // 2))
        bw4_sc = GpuBuf(drv, w4_v * (w4_k // 32) * 2)
        bw4_pv, bw4_pi = GpuBuf(drv, lm_grid * 4), GpuBuf(drv, lm_grid * 4)
        bw4_o, bw4_bc = GpuBuf(drv, 4), GpuBuf(drv, 4)
        bw4_x.upload(f32_to_bf16_bits_np(w4_x)); bw4_wbf.upload(f32_to_bf16_bits_np(w4_wbf)); bw4_bc.upload(np.zeros((1,), dtype=np.int32))
        launch(drv, drv.get_function(ops_mod, "nemochonk_quantize_bf16_to_w4g32_rowmajor"), (w4_v, 1, 1), (256, 1, 1),
               [bw4_wbf, bw4_u4, bw4_sc, w4_v, w4_k])
        launch(drv, drv.get_function(ops_mod, "nemochonk_lm_head_w4g32_argmax_m1"), (lm_grid, 1, 1), (128, 1, 1),
               [bw4_x, bw4_u4, bw4_sc, bw4_pv, bw4_pi, bw4_o, bw4_bc, w4_v, w4_k])
        w4_id = int(bw4_o.download((1,), np.int32)[0])
        w4_bc_after = int(bw4_bc.download((1,), np.int32)[0])
        # Verify dequantized W4G32 dot-product argmax matches GPU kernel!
        u4_host = bw4_u4.download((w4_v, w4_k // 2), np.uint8)
        sc_host = bw4_sc.download((w4_v, w4_k // 32), np.float16).astype(np.float32)
        q_lo = (u4_host & 0x0F).astype(np.int32) - 8
        q_hi = ((u4_host >> 4) & 0x0F).astype(np.int32) - 8
        q_full = np.empty((w4_v, w4_k), dtype=np.float32)
        q_full[:, 0::2] = q_lo
        q_full[:, 1::2] = q_hi
        w4_deq = (q_full.reshape(w4_v, w4_k // 32, 32) * sc_host[:, :, None]).reshape(w4_v, w4_k)
        w4_ref_id = int(np.argmax(w4_deq @ w4_x[0]))
        results["lm_head_w4g32_argmax_m1"] = {
            "ref_id": w4_ref_id,
            "fused_id": w4_id,
            "barrier_reset": w4_bc_after == 0,
            "pass": w4_id == w4_ref_id and w4_id == 9876 and w4_bc_after == 0,
        }
        for b in (bw4_x, bw4_wbf, bw4_u4, bw4_sc, bw4_pv, bw4_pi, bw4_o, bw4_bc):
            b.free()

        # 30. Phase 2: GPU-resident nemochonk_embed_lookup_bf16 parity
        em_v, em_d, em_t = 512, 3072, 17
        em_tbl = rng.integers(0, 65535, size=(em_v, em_d), dtype=np.uint16)
        em_ids = np.array([-3, 0, 7, 19, 511, 999, 42, 128, 255, 1, 2, 3, 4, 5, 6, 8, 510], dtype=np.int32)
        em_clamped = np.clip(em_ids, 0, em_v - 1)
        em_ref = em_tbl[em_clamped]
        bem_tbl = GpuBuf(drv, em_tbl.nbytes)
        bem_ids = GpuBuf(drv, em_ids.nbytes)
        bem_out = GpuBuf(drv, em_ref.nbytes)
        bem_tbl.upload(em_tbl); bem_ids.upload(em_ids)
        launch(drv, drv.get_function(ops_mod, "nemochonk_embed_lookup_bf16"), (em_t, 1, 1), (256, 1, 1),
               [bem_tbl, bem_ids, bem_out, em_t, em_d, em_v])
        em_got = bem_out.download((em_t, em_d), np.uint16)
        em_ok = bool(np.array_equal(em_got, em_ref))
        results["embed_lookup_bf16"] = {"exact": em_ok, "pass": em_ok}
        for b in (bem_tbl, bem_ids, bem_out):
            b.free()

        # 31. Phase 2: w8a16_gemv_bf16_m1_2row parity vs w8a16_gemv_bf16_m1
        g2_n, g2_k = 3072, 3072
        g2_x = ref.bf16_round(rng.standard_normal((1, g2_k)).astype(np.float32) * 0.5)
        g2_w = rng.integers(-127, 127, size=(g2_n, g2_k), dtype=np.int8)
        g2_s = rng.uniform(0.001, 0.02, size=(g2_n,)).astype(np.float32)
        bg2_x = GpuBuf(drv, g2_k * 2)
        bg2_w = GpuBuf(drv, g2_n * g2_k)
        bg2_s = GpuBuf(drv, g2_n * 4)
        bg2_y1 = GpuBuf(drv, g2_n * 2)
        bg2_y2 = GpuBuf(drv, g2_n * 2)
        bg2_x.upload(f32_to_bf16_bits_np(g2_x)); bg2_w.upload(g2_w); bg2_s.upload(g2_s)
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1"), ((g2_n + 15) // 16, 1, 1), (128, 1, 1),
               [bg2_x, bg2_w, bg2_s, bg2_y1, g2_n, g2_k, ctypes.c_float(0.0)])
        launch(drv, drv.get_function(ops_mod, "nemochonk_w8a16_gemv_bf16_m1_2row"), ((g2_n + 7) // 8, 1, 1), (128, 1, 1),
               [bg2_x, bg2_w, bg2_s, bg2_y2, g2_n, g2_k, ctypes.c_float(0.0)])
        y1 = bf16_bits_to_f32_np(bg2_y1.download((g2_n,), np.uint16))
        y2 = bf16_bits_to_f32_np(bg2_y2.download((g2_n,), np.uint16))
        g2_diff = float(np.max(np.abs(y1 - y2)))
        results["w8a16_gemv_bf16_m1_2row"] = {"max_abs_vs_m1": g2_diff, "pass": g2_diff == 0.0}
        for b in (bg2_x, bg2_w, bg2_s, bg2_y1, bg2_y2):
            b.free()

        # 32. Phase 2: 96-CTA 1-wave nemochonk_gdp_wy_scan_96 bit-exact parity vs 48-CTA gdp_wy_scan
        wy_t, wy_nh = 48, 24
        wy_nc = (wy_t + 15) // 16
        wy_w_h = (rng.standard_normal((wy_nc, wy_nh, 48, 128)) * 0.1).astype(np.float16)
        wy_u_h = (rng.standard_normal((wy_nc, wy_nh, 48, 64)) * 0.1).astype(np.float16)
        wy_kt_h = (rng.standard_normal((wy_nc, wy_nh, 128, 48)) * 0.1).astype(np.float16)
        wy_qd_h = (rng.standard_normal((wy_nc, wy_nh, 16, 128)) * 0.1).astype(np.float16)
        wy_mq_h = (rng.standard_normal((wy_nc, wy_nh, 16, 48)) * 0.1).astype(np.float16)
        wy_dec_h = rng.uniform(0.8, 0.99, size=(wy_nc, wy_nh)).astype(np.float32)
        wy_st0 = (rng.standard_normal((wy_nh, 64, 128)) * 0.05).astype(np.float32)
        bwy_w = GpuBuf(drv, wy_w_h.nbytes); bwy_w.upload(wy_w_h)
        bwy_u = GpuBuf(drv, wy_u_h.nbytes); bwy_u.upload(wy_u_h)
        bwy_kt = GpuBuf(drv, wy_kt_h.nbytes); bwy_kt.upload(wy_kt_h)
        bwy_qd = GpuBuf(drv, wy_qd_h.nbytes); bwy_qd.upload(wy_qd_h)
        bwy_mq = GpuBuf(drv, wy_mq_h.nbytes); bwy_mq.upload(wy_mq_h)
        bwy_dec = GpuBuf(drv, wy_dec_h.nbytes); bwy_dec.upload(wy_dec_h)
        bwy_s48 = GpuBuf(drv, wy_st0.nbytes); bwy_s48.upload(wy_st0)
        bwy_s96 = GpuBuf(drv, wy_st0.nbytes); bwy_s96.upload(wy_st0)
        bwy_y48 = GpuBuf(drv, wy_t * wy_nh * 64 * 2)
        bwy_y96 = GpuBuf(drv, wy_t * wy_nh * 64 * 2)
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_wy_scan"), (wy_nh, 2, 1), (256, 1, 1),
               [bwy_w, bwy_u, bwy_kt, bwy_qd, bwy_mq, bwy_dec, bwy_s48, bwy_y48, wy_t, wy_nh])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_wy_scan_96"), (wy_nh, 4, 1), (128, 1, 1),
               [bwy_w, bwy_u, bwy_kt, bwy_qd, bwy_mq, bwy_dec, bwy_s96, bwy_y96, wy_t, wy_nh])
        y48_bits = bwy_y48.download((wy_t, wy_nh, 64), np.uint16)
        y96_bits = bwy_y96.download((wy_t, wy_nh, 64), np.uint16)
        s48_out = bwy_s48.download((wy_nh, 64, 128), np.float32)
        s96_out = bwy_s96.download((wy_nh, 64, 128), np.float32)
        wy96_y_exact = bool(np.array_equal(y48_bits, y96_bits))
        wy96_s_diff = float(np.max(np.abs(s48_out - s96_out)))
        results["gdp_wy_scan_96_vs_48"] = {
            "y_bit_exact": wy96_y_exact,
            "state_max_abs": wy96_s_diff,
            "pass": wy96_y_exact and wy96_s_diff == 0.0,
        }
        for b in (bwy_w, bwy_u, bwy_kt, bwy_qd, bwy_mq, bwy_dec, bwy_s48, bwy_s96, bwy_y48, bwy_y96):
            b.free()

        # 33. Phase 4: Fused GDP conv1d+SiLU + Tensor-Core WY prep parity vs unfused conv1d_prefill + wy_prep
        fp_t, fp_nh = 48, 24
        fp_nc = (fp_t + 15) // 16
        fp_q, fp_k, fp_v, fp_str, fp_db = 3072, 9216, 4608, 18432, 96
        fp_qkvg = ref.bf16_round(rng.standard_normal((fp_t, fp_str)).astype(np.float32) * 0.25)
        fp_db_arr = ref.bf16_round(rng.standard_normal((fp_t, fp_db)).astype(np.float32) * 0.3)
        fp_wq = ref.bf16_round(rng.standard_normal((fp_q, 4)).astype(np.float32) * 0.25)
        fp_wk = ref.bf16_round(rng.standard_normal((fp_k, 4)).astype(np.float32) * 0.25)
        fp_wv = ref.bf16_round(rng.standard_normal((fp_v, 4)).astype(np.float32) * 0.25)
        fp_sq = ref.bf16_round(rng.standard_normal((fp_q, 3)).astype(np.float32) * 0.25)
        fp_sk = ref.bf16_round(rng.standard_normal((fp_k, 3)).astype(np.float32) * 0.25)
        fp_sv = ref.bf16_round(rng.standard_normal((fp_v, 3)).astype(np.float32) * 0.25)
        fp_alog = ref.bf16_round(rng.uniform(-1.0, 0.4, size=(fp_nh,)).astype(np.float32))
        fp_dtb = ref.bf16_round(rng.uniform(-0.5, 0.5, size=(fp_nh,)).astype(np.float32))
        bfp_qkvg = GpuBuf(drv, fp_t * fp_str * 2); bfp_qkvg.upload(f32_to_bf16_bits_np(fp_qkvg))
        bfp_db = GpuBuf(drv, fp_t * fp_db * 2); bfp_db.upload(f32_to_bf16_bits_np(fp_db_arr))
        bfp_wq = GpuBuf(drv, fp_q * 4 * 2); bfp_wq.upload(f32_to_bf16_bits_np(fp_wq))
        bfp_wk = GpuBuf(drv, fp_k * 4 * 2); bfp_wk.upload(f32_to_bf16_bits_np(fp_wk))
        bfp_wv = GpuBuf(drv, fp_v * 4 * 2); bfp_wv.upload(f32_to_bf16_bits_np(fp_wv))
        bfp_sq = GpuBuf(drv, fp_q * 3 * 2); bfp_sq.upload(f32_to_bf16_bits_np(fp_sq))
        bfp_sk = GpuBuf(drv, fp_k * 3 * 2); bfp_sk.upload(f32_to_bf16_bits_np(fp_sk))
        bfp_sv = GpuBuf(drv, fp_v * 3 * 2); bfp_sv.upload(f32_to_bf16_bits_np(fp_sv))
        bfp_alog = GpuBuf(drv, fp_nh * 2); bfp_alog.upload(f32_to_bf16_bits_np(fp_alog))
        bfp_dtb = GpuBuf(drv, fp_nh * 2); bfp_dtb.upload(f32_to_bf16_bits_np(fp_dtb))
        bfp_yq, bfp_yk, bfp_yv = GpuBuf(drv, fp_t * fp_q * 2), GpuBuf(drv, fp_t * fp_k * 2), GpuBuf(drv, fp_t * fp_v * 2)
        bo_w, bn_w = GpuBuf(drv, fp_nc * fp_nh * 48 * 128 * 2), GpuBuf(drv, fp_nc * fp_nh * 48 * 128 * 2)
        bo_u, bn_u = GpuBuf(drv, fp_nc * fp_nh * 48 * 64 * 2), GpuBuf(drv, fp_nc * fp_nh * 48 * 64 * 2)
        bo_kt, bn_kt = GpuBuf(drv, fp_nc * fp_nh * 128 * 48 * 2), GpuBuf(drv, fp_nc * fp_nh * 128 * 48 * 2)
        bo_qd, bn_qd = GpuBuf(drv, fp_nc * fp_nh * 16 * 128 * 2), GpuBuf(drv, fp_nc * fp_nh * 16 * 128 * 2)
        bo_mq, bn_mq = GpuBuf(drv, fp_nc * fp_nh * 16 * 48 * 2), GpuBuf(drv, fp_nc * fp_nh * 16 * 48 * 2)
        bo_dc, bn_dc = GpuBuf(drv, fp_nc * fp_nh * 4), GpuBuf(drv, fp_nc * fp_nh * 4)
        fp_beta_ptr = ctypes.c_uint64(bfp_db.ptr.value + fp_nh * 2)
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_qkv_silu_prefill"),
               ((fp_q + fp_k + fp_v + 255) // 256, fp_nc, 1), (256, 1, 1),
               [bfp_qkvg, bfp_wq, bfp_wk, bfp_wv, bfp_sq, bfp_sk, bfp_sv, bfp_yq, bfp_yk, bfp_yv,
                fp_t, fp_str, fp_q, fp_k, fp_v])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_wy_prep"), (fp_nh, fp_nc, 1), (128, 1, 1),
               [bfp_yq, bfp_yk, bfp_yv, bfp_db, fp_beta_ptr, bfp_alog, bfp_dtb,
                bo_w, bo_u, bo_kt, bo_qd, bo_mq, bo_dc, fp_t, fp_nh, fp_db, fp_db])
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_conv1d_wy_prep_fused"), (fp_nh, fp_nc, 1), (128, 1, 1),
               [bfp_qkvg, bfp_wq, bfp_wk, bfp_wv, bfp_sq, bfp_sk, bfp_sv, bfp_db, fp_beta_ptr, bfp_alog, bfp_dtb,
                bn_w, bn_u, bn_kt, bn_qd, bn_mq, bn_dc, fp_t, fp_nh, fp_str, fp_db, fp_db])
        fp_w_diff = float(np.max(np.abs(bo_w.download((fp_nc, fp_nh, 48, 128), np.float16).astype(np.float32) -
                                        bn_w.download((fp_nc, fp_nh, 48, 128), np.float16).astype(np.float32))))
        fp_u_diff = float(np.max(np.abs(bo_u.download((fp_nc, fp_nh, 48, 64), np.float16).astype(np.float32) -
                                        bn_u.download((fp_nc, fp_nh, 48, 64), np.float16).astype(np.float32))))
        fp_kt_diff = float(np.max(np.abs(bo_kt.download((fp_nc, fp_nh, 128, 48), np.float16).astype(np.float32) -
                                         bn_kt.download((fp_nc, fp_nh, 128, 48), np.float16).astype(np.float32))))
        fp_qd_diff = float(np.max(np.abs(bo_qd.download((fp_nc, fp_nh, 16, 128), np.float16).astype(np.float32) -
                                         bn_qd.download((fp_nc, fp_nh, 16, 128), np.float16).astype(np.float32))))
        fp_mq_diff = float(np.max(np.abs(bo_mq.download((fp_nc, fp_nh, 16, 48), np.float16).astype(np.float32) -
                                         bn_mq.download((fp_nc, fp_nh, 16, 48), np.float16).astype(np.float32))))
        fp_dc_diff = float(np.max(np.abs(bo_dc.download((fp_nc, fp_nh), np.float32) -
                                         bn_dc.download((fp_nc, fp_nh), np.float32))))
        results["gdp_conv1d_wy_prep_fused"] = {
            "w_max_abs": fp_w_diff,
            "u_max_abs": fp_u_diff,
            "kt_max_abs": fp_kt_diff,
            "qd_max_abs": fp_qd_diff,
            "mq_max_abs": fp_mq_diff,
            "decay_max_abs": fp_dc_diff,
            "pass": max(fp_w_diff, fp_u_diff, fp_kt_diff, fp_qd_diff, fp_mq_diff) <= 5e-3 and fp_dc_diff == 0.0,
        }
        for b in (bfp_qkvg, bfp_db, bfp_wq, bfp_wk, bfp_wv, bfp_sq, bfp_sk, bfp_sv, bfp_alog, bfp_dtb,
                  bfp_yq, bfp_yk, bfp_yv, bo_w, bn_w, bo_u, bn_u, bo_kt, bn_kt, bo_qd, bn_qd, bo_mq, bn_mq, bo_dc, bn_dc):
            b.free()

        # 33. Phase 5A: Production cp.async GDP WY scan (nemochonk_gdp_wy_scan_cpasync_96) vs gdp_wy_scan
        sc_t, sc_nh = 48, 24
        sc_nc = (sc_t + 15) // 16
        sc_w = rng.standard_normal((sc_nc, sc_nh, 48, 128)).astype(np.float16) * np.float16(0.1)
        sc_u = rng.standard_normal((sc_nc, sc_nh, 48, 64)).astype(np.float16) * np.float16(0.1)
        sc_kt = rng.standard_normal((sc_nc, sc_nh, 128, 48)).astype(np.float16) * np.float16(0.1)
        sc_qd = rng.standard_normal((sc_nc, sc_nh, 16, 128)).astype(np.float16) * np.float16(0.1)
        sc_mq = rng.standard_normal((sc_nc, sc_nh, 16, 48)).astype(np.float16) * np.float16(0.1)
        sc_dc = rng.uniform(0.3, 0.95, size=(sc_nc, sc_nh)).astype(np.float32)
        sc_s0 = rng.standard_normal((sc_nh, 64, 128)).astype(np.float32) * 0.1
        bsc_w = GpuBuf(drv, sc_w.nbytes); bsc_w.upload(sc_w)
        bsc_u = GpuBuf(drv, sc_u.nbytes); bsc_u.upload(sc_u)
        bsc_kt = GpuBuf(drv, sc_kt.nbytes); bsc_kt.upload(sc_kt)
        bsc_qd = GpuBuf(drv, sc_qd.nbytes); bsc_qd.upload(sc_qd)
        bsc_mq = GpuBuf(drv, sc_mq.nbytes); bsc_mq.upload(sc_mq)
        bsc_dc = GpuBuf(drv, sc_dc.nbytes); bsc_dc.upload(sc_dc)
        bsc_s1 = GpuBuf(drv, sc_s0.nbytes); bsc_s1.upload(sc_s0)
        bsc_s2 = GpuBuf(drv, sc_s0.nbytes); bsc_s2.upload(sc_s0)
        bsc_y1 = GpuBuf(drv, sc_t * sc_nh * 64 * 2)
        bsc_y2 = GpuBuf(drv, sc_t * sc_nh * 64 * 2)
        launch(drv, drv.get_function(ops_mod, "nemochonk_gdp_wy_scan"), (sc_nh, 2, 1), (256, 1, 1),
               [bsc_w, bsc_u, bsc_kt, bsc_qd, bsc_mq, bsc_dc, bsc_s1, bsc_y1, sc_t, sc_nh])
        fn_cp96 = drv.get_function(ops_mod, "nemochonk_gdp_wy_scan_cpasync_96")
        rc_attr = drv.lib.cuFuncSetAttribute(fn_cp96, 8, 63488)
        if rc_attr != 0:
            raise RuntimeError(f"cuFuncSetAttribute(wy_scan_cpasync_96) failed: {rc_attr}")
        launch(drv, fn_cp96, (sc_nh, 4, 1), (128, 1, 1),
               [bsc_w, bsc_u, bsc_kt, bsc_qd, bsc_mq, bsc_dc, bsc_s2, bsc_y2, sc_t, sc_nh], smem=63488)
        sc_y_diff = float(np.max(np.abs(bf16_bits_to_f32_np(bsc_y1.download((sc_t, sc_nh, 64), np.uint16)) -
                                        bf16_bits_to_f32_np(bsc_y2.download((sc_t, sc_nh, 64), np.uint16)))))
        sc_s_diff = float(np.max(np.abs(bsc_s1.download((sc_nh, 64, 128), np.float32) -
                                        bsc_s2.download((sc_nh, 64, 128), np.float32))))
        results["gdp_wy_scan_cpasync_96"] = {
            "y_max_abs": sc_y_diff,
            "ssm_max_abs": sc_s_diff,
            "pass": sc_y_diff <= 0.01 and sc_s_diff <= 1e-3,
        }
        for b in (bsc_w, bsc_u, bsc_kt, bsc_qd, bsc_mq, bsc_dc, bsc_s1, bsc_s2, bsc_y1, bsc_y2):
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
