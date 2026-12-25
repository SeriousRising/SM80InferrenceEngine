"""Live SM80 GPU kernel parity verifier and CMP 170HX roofline benchmark for Qwen3.8-27B.

Dry-run by default; pass `--execute` on an SM80 GPU (respects CUDA_VISIBLE_DEVICES)
to verify FP8/NVFP4/W4G32 GEMVs, dequantizers, direct-HMMA NVFP4 prefill, persistent
lm_head argmax, RMSNorm/Add+RMSNorm, GDN decode/verify/snapshots/prefill, Gated Full
Attention (1+w QK-norm, partial NeoX RoPE 0..64, sigmoid gate), and DFlash2 ops against
exact pure-NumPy references, and run real Qwen3.8-27B shape CUDA-event roofline
benchmarks directly through `libcuda.so.1` with zero PyTorch dependency.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

if __package__:
    from ._cuda_test_common import (
        Driver as CudaDriver,
        bf16_bits_to_f32_np,
        f32_to_bf16_bits_np,
        f32_to_bf16_rn_np,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _cuda_test_common import (
        Driver as CudaDriver,
        bf16_bits_to_f32_np,
        f32_to_bf16_bits_np,
        f32_to_bf16_rn_np,
    )

# ---------------------------------------------------------------------------
# Roofline Constants (CMP 170HX 175W & Unlocked A100 80GB) & Qwen3.8-27B Constants
# ---------------------------------------------------------------------------
CMP170_PEAK_HBM_GB_S = 1588.2
CMP170_PEAK_BF16_TFLOPS = 166.0
A100_80G_PEAK_HBM_GB_S = 1935.0
A100_80G_PEAK_BF16_TFLOPS = 312.0


def resolve_roofline_peaks(
    sm_count: int,
    peak_hbm_gb_s: float | None = None,
    peak_bf16_tflops: float | None = None,
) -> tuple[float, float]:
    default_hbm = A100_80G_PEAK_HBM_GB_S if sm_count >= 100 else CMP170_PEAK_HBM_GB_S
    default_tf = A100_80G_PEAK_BF16_TFLOPS if sm_count >= 100 else CMP170_PEAK_BF16_TFLOPS
    return (
        float(peak_hbm_gb_s) if peak_hbm_gb_s is not None else default_hbm,
        float(peak_bf16_tflops) if peak_bf16_tflops is not None else default_tf,
    )

Q38_HIDDEN = 5120
Q38_INTERMEDIATE = 17408
Q38_VOCAB = 248320
Q38_NUM_GDN_LAYERS = 48
Q38_NUM_GQA_LAYERS = 16
Q38_NUM_LAYERS = Q38_NUM_GDN_LAYERS + Q38_NUM_GQA_LAYERS  # 64

Q38_GDN_HK = 16
Q38_GDN_HV = 48
Q38_GDN_GROUP = 3
Q38_GDN_K = 128
Q38_GDN_V = 128
Q38_GDN_KEY_DIM = Q38_GDN_HK * Q38_GDN_K  # 2048
Q38_GDN_VAL_DIM = Q38_GDN_HV * Q38_GDN_V  # 6144
Q38_GDN_CONV_DIM = 2 * Q38_GDN_KEY_DIM + Q38_GDN_VAL_DIM  # 10240

Q38_ATTN_NQ = 24
Q38_ATTN_NKV = 4
Q38_ATTN_GROUP = 6
Q38_ATTN_D = 256
Q38_ATTN_ROPE_DIM = 64
Q38_ROPE_THETA = 1e7
Q38_RMS_EPS = 1e-6

Q38_DF_NQ = 32
Q38_DF_NKV = 8
Q38_DF_GROUP = 4
Q38_DF_D = 128

GEMM_CUBIN = "qwen38_gemm_fp8_nvfp4.cubin"
GDN_ATTN_CUBIN = "qwen38_gdn_attn.cubin"

PLANNED_PARITY_CHECKS: tuple[str, ...] = (
    "fp8_gemv_bf16_f32_and_dequant",
    "nvfp4_gate_up_swiglu_down_add_dequant",
    "nvfp4_direct_hmma_prefill",
    "lm_head_fp8_argmax",
    "w4g32_quantize_gemv_and_lm_head_argmax",
    "rmsnorm_and_add_rmsnorm",
    "gdn_decode_verify_and_snapshot_restore",
    "gdn_prefill_conv_and_recurrence",
    "gqa_qk_norm_rope_decode_merge_prefill",
    "dflash2_conv_qk_rope_and_swa_attn",
)

PLANNED_BENCHMARKS: tuple[str, ...] = (
    "fp8_gemv_bf16_10240x5120_m1",
    "fp8_gemv_bf16_10240x5120_m8",
    "fp8_gemv_bf16_12288x5120_m1",
    "fp8_gemv_bf16_12288x5120_m8",
    "nvfp4_gate_up_swiglu_17408x5120_m1",
    "nvfp4_gate_up_swiglu_17408x5120_m8",
    "nvfp4_down_add_5120x17408_m1",
    "nvfp4_down_add_5120x17408_m8",
    "lm_head_fp8_argmax_248320x5120_m1",
    "lm_head_fp8_argmax_248320x5120_m8",
    "lm_head_w4g32_argmax_248320x5120_m1",
    "lm_head_w4g32_argmax_248320x5120_m8",
    "nvfp4_direct_hmma_prefill_2048x17408x5120",
    "nvfp4_direct_hmma_prefill_2048x5120x17408",
    "fp8_dequant_bf16_2d_12288x5120",
    "gdn_recurrence_norm_multi_m1",
    "gdn_recurrence_norm_multi_m8",
    "gdn_prefill_recurrence_norm_t2048",
)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Reference Math Helpers
# ---------------------------------------------------------------------------
def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            val = sign * (2.0**-6) * (mant / 8.0)
        elif exp == 15 and mant == 7:
            val = np.nan
        else:
            val = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        lut[b] = val
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
_FP8_POS_MAGS = FP8_E4M3_LUT[:127].copy()  # 0x00..0x7E strictly increasing finite non-negative
_FP8_POS_MIDS = 0.5 * (_FP8_POS_MAGS[:-1] + _FP8_POS_MAGS[1:])

NVFP4_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def bf16_round(arr: np.ndarray) -> np.ndarray:
    return f32_to_bf16_rn_np(arr)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-x32))


def silu_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return x32 / (1.0 + np.exp(-x32))


def softplus_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return np.where(x32 > 20.0, x32, np.log1p(np.exp(np.minimum(x32, 20.0))))


def quantize_f32_to_fp8_e4m3(arr: np.ndarray) -> np.ndarray:
    """Round FP32 array to nearest finite FP8 E4M3FN byte (never emits NaN 0x7F/0xFF)."""
    a = np.asarray(arr, dtype=np.float32)
    sign = (a < 0.0).astype(np.uint8) << np.uint8(7)
    mag = np.clip(np.abs(a), 0.0, 448.0)
    idx = np.searchsorted(_FP8_POS_MIDS, mag, side="right").astype(np.uint8)
    return sign | idx


def quantize_fp8_per_row(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [N, K] FP32 to per-row FP8 E4M3 [N, K] u8 + BF16 scale [N]."""
    w = np.asarray(w_f32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=-1)
    scale = bf16_round(np.maximum(amax / 448.0, 1e-5).astype(np.float32))
    w_q = quantize_f32_to_fp8_e4m3(w / scale[:, None])
    return w_q, scale


def dequant_fp8_per_row(w_u8: np.ndarray, scale_bf16_f32: np.ndarray) -> np.ndarray:
    return FP8_E4M3_LUT[w_u8] * scale_bf16_f32[:, None]


def make_random_nvfp4(
    rng: np.random.Generator,
    n: int,
    k: int,
    *,
    gs: float = 0.125,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Generate random NVFP4 packed weights [N, K/2], FP8 scales [N, K/16], gs, and exact FP32 dequant."""
    assert k % 16 == 0
    w_packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
    # Positive finite FP8 E4M3 scales in [0.125, 2.0] (bytes 0x20..0x40 -> safe normal FP16 after *64/*128)
    w_scale = rng.integers(0x20, 0x41, size=(n, k // 16), dtype=np.uint8)
    w_deq = dequant_nvfp4(w_packed, w_scale, gs)
    return w_packed, w_scale, float(gs), w_deq


def dequant_nvfp4(w_packed: np.ndarray, w_scale: np.ndarray, gs: float) -> np.ndarray:
    n, k_half = w_packed.shape
    k = k_half * 2
    lo = NVFP4_E2M1_LUT[w_packed & 0x0F]
    hi = NVFP4_E2M1_LUT[(w_packed >> 4) & 0x0F]
    vals = np.empty((n, k), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = FP8_E4M3_LUT[w_scale] * np.float32(gs)
    return (vals.reshape(n, k // 16, 16) * sc[:, :, None]).reshape(n, k)


def quantize_bf16_to_w4g32_ref(src_bf16_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy reference for q38_quantize_bf16_to_w4g32."""
    n, k = src_bf16_f32.shape
    assert k % 32 == 0
    ng = k // 32
    g = src_bf16_f32.reshape(n, ng, 32).astype(np.float32)
    amax = np.max(np.abs(g), axis=-1)
    sc = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    inv = np.where(amax > 0.0, 7.0 / np.where(amax > 0.0, amax, 1.0), 0.0).astype(np.float32)
    scale_f16 = sc.astype(np.float16)
    qf = np.clip(np.rint(g * inv[:, :, None]), -7.0, 7.0).astype(np.int32) + 8
    q_u8 = qf.reshape(n, k).astype(np.uint8)
    packed = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
    return packed, scale_f16


def dequant_w4g32(w_packed: np.ndarray, scale_f16: np.ndarray) -> np.ndarray:
    n, k_half = w_packed.shape
    k = k_half * 2
    q_lo = (w_packed & 0x0F).astype(np.int32) - 8
    q_hi = ((w_packed >> 4) & 0x0F).astype(np.int32) - 8
    q_full = np.empty((n, k), dtype=np.float32)
    q_full[:, 0::2] = q_lo
    q_full[:, 1::2] = q_hi
    sc = scale_f16.astype(np.float32)
    return (q_full.reshape(n, k // 32, 32) * sc[:, :, None]).reshape(n, k)


def rmsnorm_ref(x: np.ndarray, w: np.ndarray, eps: float = 1e-6, plus_one: int = 1) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(w, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    wt = (1.0 + w32) if plus_one else w32
    return bf16_round((x32 * inv_rms) * wt)


def rope_neox_cos_sin(pos: int, rope_dim: int, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = rope_dim // 2
    pair_idx = np.arange(half, dtype=np.float64)
    inv_freq = np.float64(rope_theta) ** (-2.0 * pair_idx / np.float64(rope_dim))
    angle = np.float64(pos) * inv_freq
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def gdn_conv_ref(
    qkv_in: np.ndarray,
    conv_w: np.ndarray,
    conv_state_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reference for causal 4-tap GDN conv1d + SiLU across M/T steps."""
    steps, ch = qkv_in.shape
    st = conv_state_init.copy()  # [ch, 3]
    out = np.empty((steps, ch), dtype=np.float32)
    snaps = np.empty((steps, ch, 3), dtype=np.float32)
    w0, w1, w2, w3 = conv_w[:, 0], conv_w[:, 1], conv_w[:, 2], conv_w[:, 3]
    for t in range(steps):
        xt = qkv_in[t]
        acc = st[:, 0] * w0 + st[:, 1] * w1 + st[:, 2] * w2 + xt * w3
        st[:, 0] = st[:, 1]
        st[:, 1] = st[:, 2]
        st[:, 2] = xt
        out[t] = bf16_round(silu_np(acc))
        snaps[t] = st
    return out, st, snaps


def gdn_recurrence_norm_ref(
    conv_out: np.ndarray,
    z_in: np.ndarray,
    a_in: np.ndarray,
    b_in: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    o_norm_w: np.ndarray,
    ssm_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reference for Qwen3.8-27B GDN recurrence (hk=hv//3) + Qwen3_5RMSNormGated."""
    steps = conv_out.shape[0]
    s = ssm_init.astype(np.float32).copy()  # [48, 128, 128]
    y_out = np.empty((steps, Q38_GDN_HV, Q38_GDN_V), dtype=np.float32)
    snaps = np.empty((steps, Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K), dtype=np.float32)

    q_all = conv_out[:, :Q38_GDN_KEY_DIM].reshape(steps, Q38_GDN_HK, Q38_GDN_K)
    k_all = conv_out[:, Q38_GDN_KEY_DIM : 2 * Q38_GDN_KEY_DIM].reshape(steps, Q38_GDN_HK, Q38_GDN_K)
    v_all = conv_out[:, 2 * Q38_GDN_KEY_DIM :].reshape(steps, Q38_GDN_HV, Q38_GDN_V)
    hk_map = np.arange(Q38_GDN_HV) // Q38_GDN_GROUP  # exact hk = hv // 3
    q_scale = np.float32(1.0 / np.sqrt(float(Q38_GDN_K)))
    neg_exp_alog = -np.exp(a_log.astype(np.float32))

    for t in range(steps):
        q_h = q_all[t, hk_map]  # [48, 128]
        q_h = q_h / np.sqrt(np.sum(q_h * q_h, axis=-1, keepdims=True) + np.float32(Q38_RMS_EPS)) * q_scale
        k_h = k_all[t, hk_map]  # [48, 128]
        k_h = k_h / np.sqrt(np.sum(k_h * k_h, axis=-1, keepdims=True) + np.float32(Q38_RMS_EPS))
        v_h = v_all[t]  # [48, 128]

        g = neg_exp_alog * softplus_np(a_in[t] + dt_bias)
        decay = np.exp(g).astype(np.float32)
        beta = sigmoid_np(b_in[t]).astype(np.float32)

        s *= decay[:, None, None]
        kv_mem = np.einsum("hvk,hk->hv", s, k_h)
        dv = (v_h - kv_mem) * beta[:, None]
        s += dv[:, :, None] * k_h[:, None, :]
        snaps[t] = s

        o = np.einsum("hvk,hk->hv", s, q_h)
        inv_rms = 1.0 / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + np.float32(Q38_RMS_EPS))
        y_out[t] = bf16_round((o * inv_rms) * o_norm_w[None, :] * silu_np(z_in[t]))

    return y_out, s, snaps


# ---------------------------------------------------------------------------
# CUDA Driver API Wrapper (ctypes libcuda.so.1, zero PyTorch)
# ---------------------------------------------------------------------------
class GpuBuf:
    def __init__(self, drv: CudaDriver, nbytes: int) -> None:
        self.drv = drv
        self.nbytes = max(int(nbytes), 16)
        self.ptr = ctypes.c_uint64(0)
        self.drv.check(self.drv.lib.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes)))

    def upload(self, arr: np.ndarray) -> None:
        c = np.ascontiguousarray(arr)
        self.drv.check(
            self.drv.lib.cuMemcpyHtoD_v2(self.ptr, c.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(c.nbytes))
        )

    def upload_tiled(self, tile: np.ndarray, total_bytes: int) -> None:
        """Fill GPU buffer with repeated copies of a contiguous host tile (low host RAM footprint)."""
        c = np.ascontiguousarray(tile)
        tbytes = int(c.nbytes)
        src_ptr = c.ctypes.data_as(ctypes.c_void_p)
        off = 0
        while off < total_bytes:
            chunk = min(tbytes, total_bytes - off)
            self.drv.check(
                self.drv.lib.cuMemcpyHtoD_v2(
                    ctypes.c_uint64(self.ptr.value + off),
                    src_ptr,
                    ctypes.c_size_t(chunk),
                )
            )
            off += chunk

    def zero(self) -> None:
        self.drv.check(self.drv.lib.cuMemsetD8_v2(self.ptr, ctypes.c_uint8(0), ctypes.c_size_t(self.nbytes)))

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


def _pack_kernel_args(args: list[Any]) -> tuple[list[Any], Any]:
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
    return c_vals, ptrs


def launch(
    drv: CudaDriver,
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: list[Any],
    smem: int = 0,
    sync: bool = True,
) -> None:
    _c_vals, ptrs = _pack_kernel_args(args)
    drv.check(
        drv.lib.cuLaunchKernel(
            fn,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(smem),
            ctypes.c_void_p(0),
            ptrs,
            ctypes.c_void_p(0),
        )
    )
    if sync:
        drv.check(drv.lib.cuCtxSynchronize())


def bench_kernel_ms(
    drv: CudaDriver,
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: list[Any],
    *,
    smem: int = 0,
    warmup: int = 10,
    reps: int = 30,
) -> float:
    """Measure median GPU kernel runtime in ms using CUDA driver events (10 warmup + 30 reps)."""
    _c_vals, ptrs = _pack_kernel_args(args)
    stream0 = ctypes.c_void_p(0)
    gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
    bx, by, bz = int(block[0]), int(block[1]), int(block[2])
    sm = int(smem)

    for _ in range(warmup):
        drv.check(drv.lib.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sm, stream0, ptrs, ctypes.c_void_p(0)))
    drv.check(drv.lib.cuCtxSynchronize())

    ev_start = ctypes.c_void_p()
    ev_end = ctypes.c_void_p()
    drv.check(drv.lib.cuEventCreate(ctypes.byref(ev_start), 0))
    drv.check(drv.lib.cuEventCreate(ctypes.byref(ev_end), 0))
    samples: list[float] = []
    try:
        for _ in range(reps):
            drv.check(drv.lib.cuEventRecord(ev_start, stream0))
            drv.check(drv.lib.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sm, stream0, ptrs, ctypes.c_void_p(0)))
            drv.check(drv.lib.cuEventRecord(ev_end, stream0))
            drv.check(drv.lib.cuEventSynchronize(ev_end))
            ms = ctypes.c_float(0.0)
            drv.check(drv.lib.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end))
            samples.append(float(ms.value))
    finally:
        drv.lib.cuEventDestroy_v2(ev_start)
        drv.lib.cuEventDestroy_v2(ev_end)
    return float(statistics.median(samples))


def _init_driver_bindings(drv: CudaDriver) -> None:
    drv.lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    drv.lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    drv.lib.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    drv.lib.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    drv.lib.cuCtxSynchronize.argtypes = []
    drv.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    drv.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    drv.lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t]
    drv.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    drv.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    drv.lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    drv.lib.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
    drv.lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    drv.lib.cuEventSynchronize.argtypes = [ctypes.c_void_p]
    drv.lib.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]


# ---------------------------------------------------------------------------
# Section 1: Numerical Parity Tests (Exact NumPy Reference vs SM80 GPU Cubins)
# ---------------------------------------------------------------------------
def run_parity_suite(
    drv: CudaDriver,
    gemm_mod: ctypes.c_void_p,
    gdn_mod: ctypes.c_void_p,
    *,
    sm_count: int = 74,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    rng = np.random.default_rng(20261218)
    null_ptr = ctypes.c_uint64(0)
    grid8 = max(1, sm_count) * 8
    grid16 = max(1, sm_count) * 16

    # -----------------------------------------------------------------------
    # 1. FP8 GEMV (bf16 & f32, M=1, 4, 8 + residual) + FP8 2D Dequant
    # -----------------------------------------------------------------------
    fp8_n, fp8_k = 384, 512
    fp8_w_raw = rng.standard_normal((fp8_n, fp8_k)).astype(np.float32) * 0.25
    fp8_w_u8, fp8_sc = quantize_fp8_per_row(fp8_w_raw)
    fp8_w_ref = dequant_fp8_per_row(fp8_w_u8, fp8_sc)
    fp8_x = bf16_round(rng.standard_normal((8, fp8_k)).astype(np.float32) * 0.35)
    fp8_res0 = bf16_round(rng.standard_normal((8, fp8_n)).astype(np.float32) * 0.2)

    b_fx = GpuBuf(drv, fp8_x.size * 2)
    b_fw = GpuBuf(drv, fp8_w_u8.nbytes)
    b_fs = GpuBuf(drv, fp8_sc.size * 2)
    b_fy_bf = GpuBuf(drv, 8 * fp8_n * 2)
    b_fy_f32 = GpuBuf(drv, 8 * fp8_n * 4)
    b_fdeq = GpuBuf(drv, fp8_n * fp8_k * 2)
    try:
        b_fx.upload(f32_to_bf16_bits_np(fp8_x))
        b_fw.upload(fp8_w_u8)
        b_fs.upload(f32_to_bf16_bits_np(fp8_sc))

        # Dequant parity (1D persistent 8-weight/thread grid)
        launch(
            drv,
            drv.get_function(gemm_mod, "q38_fp8_dequant_bf16_2d"),
            (min(grid16, ((fp8_n * (fp8_k // 8)) + 255) // 256), 1, 1),
            (256, 1, 1),
            [b_fw, b_fs, b_fdeq, fp8_n, fp8_k],
        )
        got_deq = bf16_bits_to_f32_np(b_fdeq.download((fp8_n, fp8_k), np.uint16))
        fp8_deq_err = float(np.max(np.abs(got_deq - bf16_round(fp8_w_ref))))

        fp8_info: dict[str, Any] = {"dequant_max_abs": fp8_deq_err}
        fp8_ok = fp8_deq_err <= 1e-3
        for m_val in (1, 4, 8):
            gx = min(grid8, (fp8_n + 7) // 8) if m_val == 1 else (fp8_n + 15) // 16
            ref_y = fp8_x[:m_val] @ fp8_w_ref.T
            ref_y_bf = bf16_round(ref_y)

            launch(
                drv,
                drv.get_function(gemm_mod, "q38_fp8_gemv_bf16"),
                (gx, 1, 1),
                (128, 1, 1),
                [b_fx, b_fw, b_fs, b_fy_bf, m_val, fp8_n, fp8_k, 0],
            )
            got_bf = bf16_bits_to_f32_np(b_fy_bf.download((8, fp8_n), np.uint16)[:m_val])
            err_bf = float(np.max(np.abs(got_bf - ref_y_bf)))

            # Residual add check
            b_fy_bf.upload(f32_to_bf16_bits_np(fp8_res0))
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_fp8_gemv_bf16"),
                (gx, 1, 1),
                (128, 1, 1),
                [b_fx, b_fw, b_fs, b_fy_bf, m_val, fp8_n, fp8_k, 1],
            )
            got_res = bf16_bits_to_f32_np(b_fy_bf.download((8, fp8_n), np.uint16)[:m_val])
            err_res = float(np.max(np.abs(got_res - bf16_round(fp8_res0[:m_val] + ref_y))))

            launch(
                drv,
                drv.get_function(gemm_mod, "q38_fp8_gemv_f32"),
                (gx, 1, 1),
                (128, 1, 1),
                [b_fx, b_fw, b_fs, b_fy_f32, m_val, fp8_n, fp8_k],
            )
            got_f32 = b_fy_f32.download((8, fp8_n), np.float32)[:m_val]
            err_f32 = float(np.max(np.abs(got_f32 - ref_y)))

            fp8_info[f"m{m_val}_bf16_max_abs"] = err_bf
            fp8_info[f"m{m_val}_bf16_res_max_abs"] = err_res
            fp8_info[f"m{m_val}_f32_max_abs"] = err_f32
            fp8_ok = fp8_ok and (err_bf <= 0.05) and (err_res <= 0.05) and (err_f32 <= 0.02)

        fp8_info["pass"] = fp8_ok
        results["fp8_gemv_bf16_f32_and_dequant"] = fp8_info
    finally:
        for b in (b_fx, b_fw, b_fs, b_fy_bf, b_fy_f32, b_fdeq):
            b.free()

    # -----------------------------------------------------------------------
    # 2. NVFP4 gate_up_swiglu (M=1, 8), down_add (M=1, 8), dequant_bf16_2d
    # -----------------------------------------------------------------------
    nv_n, nv_k = 384, 512
    nv_x = bf16_round(rng.standard_normal((8, nv_k)).astype(np.float32) * 0.25)
    wg_p, wg_s, wg_gs, wg_ref = make_random_nvfp4(rng, nv_n, nv_k, gs=0.125)
    wu_p, wu_s, wu_gs, wu_ref = make_random_nvfp4(rng, nv_n, nv_k, gs=0.1)
    wd_p, wd_s, wd_gs, wd_ref = make_random_nvfp4(rng, nv_k, nv_n, gs=0.125)
    nv_res0 = bf16_round(rng.standard_normal((8, nv_k)).astype(np.float32) * 0.2)

    b_nx = GpuBuf(drv, nv_x.size * 2)
    b_wgp, b_wgs = GpuBuf(drv, wg_p.nbytes), GpuBuf(drv, wg_s.nbytes)
    b_wup, b_wus = GpuBuf(drv, wu_p.nbytes), GpuBuf(drv, wu_s.nbytes)
    b_wdp, b_wds = GpuBuf(drv, wd_p.nbytes), GpuBuf(drv, wd_s.nbytes)
    b_nhid = GpuBuf(drv, 8 * nv_n * 2)
    b_nres = GpuBuf(drv, 8 * nv_k * 2)
    b_ndeq = GpuBuf(drv, nv_n * nv_k * 2)
    try:
        b_nx.upload(f32_to_bf16_bits_np(nv_x))
        b_wgp.upload(wg_p)
        b_wgs.upload(wg_s)
        b_wup.upload(wu_p)
        b_wus.upload(wu_s)
        b_wdp.upload(wd_p)
        b_wds.upload(wd_s)

        # Dequant parity (1D persistent 8-weight/thread grid)
        launch(
            drv,
            drv.get_function(gemm_mod, "q38_nvfp4_dequant_bf16_2d"),
            (min(grid16, ((nv_n * (nv_k // 8)) + 255) // 256), 1, 1),
            (256, 1, 1),
            [b_wgp, b_wgs, wg_gs, b_ndeq, nv_n, nv_k],
        )
        got_ndeq = bf16_bits_to_f32_np(b_ndeq.download((nv_n, nv_k), np.uint16))
        ndeq_err = float(np.max(np.abs(got_ndeq - bf16_round(wg_ref))))

        nv_info: dict[str, Any] = {"dequant_max_abs": ndeq_err}
        nv_ok = ndeq_err <= 1e-3
        for m_val in (1, 8):
            gx_gu = min(grid8, (nv_n + 7) // 8) if m_val == 1 else (nv_n + 31) // 32
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_nvfp4_gate_up_swiglu"),
                (gx_gu, 1, 1),
                (128, 1, 1),
                [b_nx, b_wgp, b_wgs, wg_gs, b_wup, b_wus, wu_gs, b_nhid, m_val, nv_n, nv_k],
            )
            got_gu = bf16_bits_to_f32_np(b_nhid.download((8, nv_n), np.uint16)[:m_val])
            ref_g = nv_x[:m_val] @ wg_ref.T
            ref_u = nv_x[:m_val] @ wu_ref.T
            ref_gu = bf16_round(silu_np(ref_g) * ref_u)
            err_gu = float(np.max(np.abs(got_gu - ref_gu)))

            # Down + residual add using ref_gu as clean BF16 input
            b_nhid.upload(f32_to_bf16_bits_np(np.vstack([ref_gu, np.zeros((8 - m_val, nv_n), np.float32)])))
            b_nres.upload(f32_to_bf16_bits_np(nv_res0))
            gx_dn = min(grid8, (nv_k + 3) // 4) if m_val == 1 else (nv_k + 15) // 16
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_nvfp4_down_add"),
                (gx_dn, 1, 1),
                (128, 1, 1),
                [b_nhid, b_wdp, b_wds, wd_gs, b_nres, m_val, nv_k, nv_n],
            )
            got_dn = bf16_bits_to_f32_np(b_nres.download((8, nv_k), np.uint16)[:m_val])
            ref_dn = bf16_round(nv_res0[:m_val] + (ref_gu @ wd_ref.T))
            err_dn = float(np.max(np.abs(got_dn - ref_dn)))

            nv_info[f"gate_up_m{m_val}_max_abs"] = err_gu
            nv_info[f"down_add_m{m_val}_max_abs"] = err_dn
            nv_ok = nv_ok and (err_gu <= 0.15) and (err_dn <= 0.15)

        nv_info["pass"] = nv_ok
        results["nvfp4_gate_up_swiglu_down_add_dequant"] = nv_info
    finally:
        for b in (b_nx, b_wgp, b_wgs, b_wup, b_wus, b_wdp, b_wds, b_nhid, b_nres, b_ndeq):
            b.free()

    # -----------------------------------------------------------------------
    # 3. NVFP4 Direct-HMMA Prefill (M=64, 128, add_residual=0 & 1)
    # -----------------------------------------------------------------------
    hm_n, hm_k = 512, 512
    hm_wp, hm_ws, hm_gs, hm_wref = make_random_nvfp4(rng, hm_n, hm_k, gs=0.125)
    hm_x = bf16_round(rng.standard_normal((128, hm_k)).astype(np.float32) * 0.25)
    hm_res0 = bf16_round(rng.standard_normal((128, hm_n)).astype(np.float32) * 0.2)

    b_hx = GpuBuf(drv, hm_x.size * 2)
    b_hwp, b_hws = GpuBuf(drv, hm_wp.nbytes), GpuBuf(drv, hm_ws.nbytes)
    b_hy = GpuBuf(drv, 128 * hm_n * 2)
    try:
        b_hx.upload(f32_to_bf16_bits_np(hm_x))
        b_hwp.upload(hm_wp)
        b_hws.upload(hm_ws)
        hm_info: dict[str, Any] = {}
        hm_ok = True
        for m_val in (64, 128):
            grid = ((hm_n + 127) // 128, (m_val + 127) // 128, 1)
            ref_y = hm_x[:m_val] @ hm_wref.T
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_nvfp4_direct_hmma_prefill"),
                grid,
                (256, 1, 1),
                [b_hx, b_hwp, b_hws, hm_gs, b_hy, m_val, hm_n, hm_k, 0],
            )
            got_y = bf16_bits_to_f32_np(b_hy.download((128, hm_n), np.uint16)[:m_val])
            err_0 = float(np.max(np.abs(got_y - bf16_round(ref_y))))

            b_hy.upload(f32_to_bf16_bits_np(hm_res0))
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_nvfp4_direct_hmma_prefill"),
                grid,
                (256, 1, 1),
                [b_hx, b_hwp, b_hws, hm_gs, b_hy, m_val, hm_n, hm_k, 1],
            )
            got_yr = bf16_bits_to_f32_np(b_hy.download((128, hm_n), np.uint16)[:m_val])
            err_1 = float(np.max(np.abs(got_yr - bf16_round(hm_res0[:m_val] + ref_y))))

            hm_info[f"m{m_val}_max_abs"] = err_0
            hm_info[f"m{m_val}_res_max_abs"] = err_1
            hm_ok = hm_ok and (err_0 <= 0.1) and (err_1 <= 0.1)

        hm_info["pass"] = hm_ok
        results["nvfp4_direct_hmma_prefill"] = hm_info
    finally:
        for b in (b_hx, b_hwp, b_hws, b_hy):
            b.free()

    # -----------------------------------------------------------------------
    # 4. q38_lm_head_fp8_argmax (M=1, 8, exact match + barrier reset across 2 launches)
    # -----------------------------------------------------------------------
    lm_v, lm_k, lm_grid = 16384, 512, grid8
    lm_xa = bf16_round(rng.standard_normal((8, lm_k)).astype(np.float32) * 0.4)
    lm_xb = bf16_round(rng.standard_normal((8, lm_k)).astype(np.float32) * 0.4)
    lm_w_raw = rng.standard_normal((lm_v, lm_k)).astype(np.float32) * 0.05
    win_a = [17, 1024, 3333, 5555, 8192, 11111, 13579, 16300]
    win_b = [42, 2048, 4444, 6666, 9001, 12345, 14444, 16001]
    for m_i in range(8):
        lm_w_raw[win_a[m_i]] = lm_xa[m_i] * 0.6
        lm_w_raw[win_b[m_i]] = lm_xb[m_i] * 0.6
    lm_wu8, lm_sc = quantize_fp8_per_row(lm_w_raw)
    lm_wref = dequant_fp8_per_row(lm_wu8, lm_sc)

    b_lmx = GpuBuf(drv, 8 * lm_k * 2)
    b_lmw = GpuBuf(drv, lm_wu8.nbytes)
    b_lms = GpuBuf(drv, lm_sc.size * 2)
    b_lmpv = GpuBuf(drv, 8 * lm_grid * 4)
    b_lmpi = GpuBuf(drv, 8 * lm_grid * 4)
    b_lmbc = GpuBuf(drv, 4)
    b_lmo = GpuBuf(drv, 8 * 4)
    try:
        b_lmw.upload(lm_wu8)
        b_lms.upload(f32_to_bf16_bits_np(lm_sc))
        b_lmbc.upload(np.zeros((1,), dtype=np.int32))
        lm_fn = drv.get_function(gemm_mod, "q38_lm_head_fp8_argmax")
        lm_info: dict[str, Any] = {}
        lm_ok = True
        for m_val in (1, 8):
            ref_a = np.argmax(lm_xa[:m_val] @ lm_wref.T, axis=-1).astype(np.int32).tolist()
            ref_b = np.argmax(lm_xb[:m_val] @ lm_wref.T, axis=-1).astype(np.int32).tolist()
            # Launch 1 (barrier_cnt starts at 0)
            b_lmx.upload(f32_to_bf16_bits_np(lm_xa))
            launch(drv, lm_fn, (lm_grid, 1, 1), (128, 1, 1), [b_lmx, b_lmw, b_lms, b_lmpv, b_lmpi, b_lmbc, b_lmo, m_val, lm_v, lm_k])
            got_a = b_lmo.download((8,), np.int32)[:m_val].tolist()
            bc_1 = int(b_lmbc.download((1,), np.int32)[0])
            # Launch 2 immediately WITHOUT resetting barrier_cnt on host!
            b_lmx.upload(f32_to_bf16_bits_np(lm_xb))
            launch(drv, lm_fn, (lm_grid, 1, 1), (128, 1, 1), [b_lmx, b_lmw, b_lms, b_lmpv, b_lmpi, b_lmbc, b_lmo, m_val, lm_v, lm_k])
            got_b = b_lmo.download((8,), np.int32)[:m_val].tolist()
            bc_2 = int(b_lmbc.download((1,), np.int32)[0])

            m_pass = (got_a == ref_a) and (got_b == ref_b) and (bc_1 == 0) and (bc_2 == 0)
            lm_info[f"m{m_val}"] = {
                "launch1_ref": ref_a,
                "launch1_got": got_a,
                "launch1_barrier_reset": bc_1 == 0,
                "launch2_ref": ref_b,
                "launch2_got": got_b,
                "launch2_barrier_reset": bc_2 == 0,
                "pass": m_pass,
            }
            lm_ok = lm_ok and m_pass
        lm_info["pass"] = lm_ok
        results["lm_head_fp8_argmax"] = lm_info
    finally:
        for b in (b_lmx, b_lmw, b_lms, b_lmpv, b_lmpi, b_lmbc, b_lmo):
            b.free()

    # -----------------------------------------------------------------------
    # 5. W4G32 quantize + w4g32_gemv_bf16 (M=1, 8) + lm_head_w4g32_argmax (M=1, 8)
    # -----------------------------------------------------------------------
    w4_v, w4_k, w4_grid = 16384, 512, grid8
    w4_xa = bf16_round(rng.standard_normal((8, w4_k)).astype(np.float32) * 0.4)
    w4_xb = bf16_round(rng.standard_normal((8, w4_k)).astype(np.float32) * 0.4)
    w4_wbf = bf16_round(rng.standard_normal((w4_v, w4_k)).astype(np.float32) * 0.05)
    w4_win_a = [101, 2222, 4321, 6543, 8765, 10987, 13210, 15999]
    w4_win_b = [202, 3111, 5222, 7333, 9444, 11555, 13666, 15777]
    for m_i in range(8):
        w4_wbf[w4_win_a[m_i]] = bf16_round(w4_xa[m_i] * 0.6)
        w4_wbf[w4_win_b[m_i]] = bf16_round(w4_xb[m_i] * 0.6)

    b_w4x = GpuBuf(drv, 8 * w4_k * 2)
    b_w4src = GpuBuf(drv, w4_wbf.size * 2)
    b_w4pk = GpuBuf(drv, w4_v * (w4_k // 2))
    b_w4sc = GpuBuf(drv, w4_v * (w4_k // 32) * 2)
    b_w4y = GpuBuf(drv, 8 * 512 * 2)
    b_w4pv = GpuBuf(drv, 8 * w4_grid * 4)
    b_w4pi = GpuBuf(drv, 8 * w4_grid * 4)
    b_w4bc = GpuBuf(drv, 4)
    b_w4o = GpuBuf(drv, 8 * 4)
    try:
        b_w4src.upload(f32_to_bf16_bits_np(w4_wbf))
        b_w4bc.upload(np.zeros((1,), dtype=np.int32))
        launch(
            drv,
            drv.get_function(gemm_mod, "q38_quantize_bf16_to_w4g32"),
            (w4_v, 1, 1),
            (256, 1, 1),
            [b_w4src, b_w4pk, b_w4sc, w4_v, w4_k],
        )
        got_pk = b_w4pk.download((w4_v, w4_k // 2), np.uint8)
        got_sc = b_w4sc.download((w4_v, w4_k // 32), np.float16)
        ref_pk, ref_sc = quantize_bf16_to_w4g32_ref(w4_wbf[:512])
        q_scale_err = float(np.max(np.abs(got_sc[:512].astype(np.float32) - ref_sc.astype(np.float32))))
        got_deq_512 = dequant_w4g32(got_pk[:512], got_sc[:512])
        ref_deq_512 = dequant_w4g32(ref_pk, ref_sc)
        q_deq_mean_err = float(np.mean(np.abs(got_deq_512 - ref_deq_512)))

        # GEMV parity on first 512 rows
        w4_info: dict[str, Any] = {
            "quant_scale_max_abs": q_scale_err,
            "quant_deq_mean_abs_vs_ref": q_deq_mean_err,
        }
        w4_ok = (q_scale_err <= 1e-3) and (q_deq_mean_err <= 1e-3)
        b_w4x.upload(f32_to_bf16_bits_np(w4_xa))
        gemv_n = 512
        for m_val in (1, 8):
            gx = min(grid8, (gemv_n + 7) // 8) if m_val == 1 else (gemv_n + 15) // 16
            launch(
                drv,
                drv.get_function(gemm_mod, "q38_w4g32_gemv_bf16"),
                (gx, 1, 1),
                (128, 1, 1),
                [b_w4x, b_w4pk, b_w4sc, b_w4y, m_val, gemv_n, w4_k, 0],
            )
            got_y = bf16_bits_to_f32_np(b_w4y.download((8, gemv_n), np.uint16)[:m_val])
            ref_y = bf16_round(w4_xa[:m_val] @ got_deq_512.T)
            err_y = float(np.max(np.abs(got_y - ref_y)))
            w4_info[f"gemv_bf16_m{m_val}_max_abs"] = err_y
            w4_ok = w4_ok and (err_y <= 0.05)

        # LM-head W4G32 argmax parity (M=1, 8) + barrier reset across 2 consecutive launches
        w4_deq_full = dequant_w4g32(got_pk, got_sc)
        lm_w4_fn = drv.get_function(gemm_mod, "q38_lm_head_w4g32_argmax")
        for m_val in (1, 8):
            ref_a = np.argmax(w4_xa[:m_val] @ w4_deq_full.T, axis=-1).astype(np.int32).tolist()
            ref_b = np.argmax(w4_xb[:m_val] @ w4_deq_full.T, axis=-1).astype(np.int32).tolist()
            b_w4x.upload(f32_to_bf16_bits_np(w4_xa))
            launch(drv, lm_w4_fn, (w4_grid, 1, 1), (128, 1, 1), [b_w4x, b_w4pk, b_w4sc, b_w4pv, b_w4pi, b_w4bc, b_w4o, m_val, w4_v, w4_k])
            got_a = b_w4o.download((8,), np.int32)[:m_val].tolist()
            bc_1 = int(b_w4bc.download((1,), np.int32)[0])

            b_w4x.upload(f32_to_bf16_bits_np(w4_xb))
            launch(drv, lm_w4_fn, (w4_grid, 1, 1), (128, 1, 1), [b_w4x, b_w4pk, b_w4sc, b_w4pv, b_w4pi, b_w4bc, b_w4o, m_val, w4_v, w4_k])
            got_b = b_w4o.download((8,), np.int32)[:m_val].tolist()
            bc_2 = int(b_w4bc.download((1,), np.int32)[0])

            m_pass = (got_a == ref_a) and (got_b == ref_b) and (bc_1 == 0) and (bc_2 == 0)
            w4_info[f"lm_head_m{m_val}"] = {
                "launch1_ref": ref_a,
                "launch1_got": got_a,
                "launch1_barrier_reset": bc_1 == 0,
                "launch2_ref": ref_b,
                "launch2_got": got_b,
                "launch2_barrier_reset": bc_2 == 0,
                "pass": m_pass,
            }
            w4_ok = w4_ok and m_pass

        w4_info["pass"] = w4_ok
        results["w4g32_quantize_gemv_and_lm_head_argmax"] = w4_info
    finally:
        for b in (b_w4x, b_w4src, b_w4pk, b_w4sc, b_w4y, b_w4pv, b_w4pi, b_w4bc, b_w4o):
            b.free()

    # -----------------------------------------------------------------------
    # 6. q38_rmsnorm (plus_one=1 & 0) + q38_add_rmsnorm
    # -----------------------------------------------------------------------
    rm_m, rm_h = 4, Q38_HIDDEN
    rm_x = bf16_round(rng.standard_normal((rm_m, rm_h)).astype(np.float32) * 0.5)
    rm_d = bf16_round(rng.standard_normal((rm_m, rm_h)).astype(np.float32) * 0.3)
    rm_w = bf16_round(rng.standard_normal((rm_h,)).astype(np.float32) * 0.25)

    b_rx = GpuBuf(drv, rm_x.size * 2)
    b_rd = GpuBuf(drv, rm_d.size * 2)
    b_rw = GpuBuf(drv, rm_w.size * 2)
    b_ry = GpuBuf(drv, rm_x.size * 2)
    try:
        b_rw.upload(f32_to_bf16_bits_np(rm_w))
        b_rd.upload(f32_to_bf16_bits_np(rm_d))
        rm_info: dict[str, Any] = {}
        rm_ok = True
        for po in (1, 0):
            b_rx.upload(f32_to_bf16_bits_np(rm_x))
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_rmsnorm"),
                (rm_m, 1, 1),
                (256, 1, 1),
                [b_rx, b_rw, b_ry, rm_m, rm_h, Q38_RMS_EPS, po],
            )
            got_y = bf16_bits_to_f32_np(b_ry.download((rm_m, rm_h), np.uint16))
            ref_y = rmsnorm_ref(rm_x, rm_w, eps=Q38_RMS_EPS, plus_one=po)
            err_rms = float(np.max(np.abs(got_y - ref_y)))

            b_rx.upload(f32_to_bf16_bits_np(rm_x))
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_add_rmsnorm"),
                (rm_m, 1, 1),
                (256, 1, 1),
                [b_rx, b_rd, b_rw, b_ry, rm_m, rm_h, Q38_RMS_EPS, po],
            )
            got_res = bf16_bits_to_f32_np(b_rx.download((rm_m, rm_h), np.uint16))
            got_ay = bf16_bits_to_f32_np(b_ry.download((rm_m, rm_h), np.uint16))
            ref_res = bf16_round(rm_x + rm_d)
            ref_ay = rmsnorm_ref(ref_res, rm_w, eps=Q38_RMS_EPS, plus_one=po)
            err_res = float(np.max(np.abs(got_res - ref_res)))
            err_ay = float(np.max(np.abs(got_ay - ref_ay)))

            rm_info[f"rmsnorm_plus_one_{po}_max_abs"] = err_rms
            rm_info[f"add_rmsnorm_plus_one_{po}_res_max_abs"] = err_res
            rm_info[f"add_rmsnorm_plus_one_{po}_y_max_abs"] = err_ay
            rm_ok = rm_ok and (err_rms <= 0.02) and (err_res == 0.0) and (err_ay <= 0.02)

        rm_info["pass"] = rm_ok
        results["rmsnorm_and_add_rmsnorm"] = rm_info
    finally:
        for b in (b_rx, b_rd, b_rw, b_ry):
            b.free()

    # -----------------------------------------------------------------------
    # 7. GDN conv_step_multi + recurrence_norm_multi (M=1 & M=4, hk=hv//3,
    #    silu(z) gate, snapshot save/restore via q38_gdn_restore_snapshots_all)
    # -----------------------------------------------------------------------
    g_m = 4
    g_qkv = bf16_round(rng.standard_normal((g_m, Q38_GDN_CONV_DIM)).astype(np.float32) * 0.35)
    g_cw = bf16_round(rng.standard_normal((Q38_GDN_CONV_DIM, 4)).astype(np.float32) * 0.25)
    g_cst0 = bf16_round(rng.standard_normal((Q38_GDN_CONV_DIM, 3)).astype(np.float32) * 0.2)
    g_z = bf16_round(rng.standard_normal((g_m, Q38_GDN_HV, Q38_GDN_V)).astype(np.float32) * 0.8)
    g_a = bf16_round(rng.standard_normal((g_m, Q38_GDN_HV)).astype(np.float32) * 0.5)
    g_b = bf16_round(rng.standard_normal((g_m, Q38_GDN_HV)).astype(np.float32) * 0.5)
    g_alog = bf16_round(rng.standard_normal((Q38_GDN_HV,)).astype(np.float32) * 0.3 - 0.5)
    g_dt = bf16_round(rng.standard_normal((Q38_GDN_HV,)).astype(np.float32) * 0.3)
    g_onw = bf16_round(0.8 + 0.25 * rng.standard_normal((Q38_GDN_V,)).astype(np.float32))
    g_ssm0 = (rng.standard_normal((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K)).astype(np.float32) * 0.1)

    b_gqkv = GpuBuf(drv, g_qkv.size * 2)
    b_gcw = GpuBuf(drv, g_cw.size * 2)
    b_gcst = GpuBuf(drv, g_cst0.size * 2)
    b_gsnc = GpuBuf(drv, g_m * g_cst0.size * 2)
    b_gcout = GpuBuf(drv, g_qkv.size * 2)
    b_gz = GpuBuf(drv, g_z.size * 2)
    b_ga = GpuBuf(drv, g_a.size * 2)
    b_gb = GpuBuf(drv, g_b.size * 2)
    b_gal = GpuBuf(drv, g_alog.size * 2)
    b_gdt = GpuBuf(drv, g_dt.size * 2)
    b_gonw = GpuBuf(drv, g_onw.size * 2)
    b_gssm = GpuBuf(drv, g_ssm0.nbytes)
    b_gsns = GpuBuf(drv, g_m * g_ssm0.nbytes)
    b_gy = GpuBuf(drv, g_z.size * 2)
    # Layer 1 extra buffers for multi-layer snapshot restore test
    b_gcst1 = GpuBuf(drv, g_cst0.size * 2)
    b_gsnc1 = GpuBuf(drv, g_m * g_cst0.size * 2)
    b_gssm1 = GpuBuf(drv, g_ssm0.nbytes)
    b_gsns1 = GpuBuf(drv, g_m * g_ssm0.nbytes)
    b_p_sc = GpuBuf(drv, 2 * 8)
    b_p_c = GpuBuf(drv, 2 * 8)
    b_p_ss = GpuBuf(drv, 2 * 8)
    b_p_s = GpuBuf(drv, 2 * 8)
    try:
        b_gqkv.upload(f32_to_bf16_bits_np(g_qkv))
        b_gcw.upload(f32_to_bf16_bits_np(g_cw))
        b_gz.upload(f32_to_bf16_bits_np(g_z))
        b_ga.upload(f32_to_bf16_bits_np(g_a))
        b_gb.upload(f32_to_bf16_bits_np(g_b))
        b_gal.upload(f32_to_bf16_bits_np(g_alog))
        b_gdt.upload(f32_to_bf16_bits_np(g_dt))
        b_gonw.upload(f32_to_bf16_bits_np(g_onw))

        gdn_info: dict[str, Any] = {}
        gdn_ok = True
        for m_val, save_sn in ((1, 0), (4, 1)):
            b_gcst.upload(f32_to_bf16_bits_np(g_cst0))
            b_gssm.upload(g_ssm0)
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_gdn_conv_step_multi"),
                (80, 1, 1),
                (128, 1, 1),
                [b_gqkv, b_gcw, b_gcst, b_gsnc if save_sn else null_ptr, b_gcout, m_val, save_sn],
            )
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_gdn_recurrence_norm_multi"),
                (Q38_GDN_HV, 1, 1),
                (512, 1, 1),
                [b_gcout, b_gz, b_ga, b_gb, b_gal, b_gdt, b_gonw, b_gssm, b_gsns if save_sn else null_ptr, b_gy, m_val, save_sn],
            )
            ref_cout, ref_cst, ref_csn = gdn_conv_ref(g_qkv[:m_val], g_cw, g_cst0)
            ref_y, ref_ssm, ref_ssn = gdn_recurrence_norm_ref(
                ref_cout, g_z[:m_val], g_a[:m_val], g_b[:m_val], g_alog, g_dt, g_onw, g_ssm0
            )
            got_cout = bf16_bits_to_f32_np(b_gcout.download((g_m, Q38_GDN_CONV_DIM), np.uint16)[:m_val])
            got_cst = bf16_bits_to_f32_np(b_gcst.download((Q38_GDN_CONV_DIM, 3), np.uint16))
            got_y = bf16_bits_to_f32_np(b_gy.download((g_m, Q38_GDN_HV, Q38_GDN_V), np.uint16)[:m_val])
            got_ssm = b_gssm.download((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K), np.float32)

            e_cout = float(np.max(np.abs(got_cout - ref_cout)))
            e_cst = float(np.max(np.abs(got_cst - ref_cst)))
            e_y = float(np.max(np.abs(got_y - ref_y)))
            e_ssm = float(np.max(np.abs(got_ssm - ref_ssm)))
            gdn_info[f"m{m_val}_conv_out_max_abs"] = e_cout
            gdn_info[f"m{m_val}_conv_state_max_abs"] = e_cst
            gdn_info[f"m{m_val}_y_max_abs"] = e_y
            gdn_info[f"m{m_val}_ssm_max_abs"] = e_ssm
            gdn_ok = gdn_ok and (e_cout <= 0.02) and (e_cst == 0.0) and (e_y <= 0.02) and (e_ssm <= 2e-3)

            if save_sn:
                # Restore snap_idx = 1 across 2 layers (layer 0 = real M=4 snaps, layer 1 = random snaps)
                snap_idx = 1
                l1_csn = rng.integers(0, 65535, size=(g_m, Q38_GDN_CONV_DIM, 3), dtype=np.uint16)
                l1_ssn = rng.standard_normal((g_m, Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K)).astype(np.float32)
                b_gsnc1.upload(l1_csn)
                b_gsns1.upload(l1_ssn)
                b_gcst1.zero()
                b_gssm1.zero()
                b_p_sc.upload(np.array([b_gsnc.ptr.value, b_gsnc1.ptr.value], dtype=np.uint64))
                b_p_c.upload(np.array([b_gcst.ptr.value, b_gcst1.ptr.value], dtype=np.uint64))
                b_p_ss.upload(np.array([b_gsns.ptr.value, b_gsns1.ptr.value], dtype=np.uint64))
                b_p_s.upload(np.array([b_gssm.ptr.value, b_gssm1.ptr.value], dtype=np.uint64))
                launch(
                    drv,
                    drv.get_function(gdn_mod, "q38_gdn_restore_snapshots_all"),
                    (2, 4, 1),
                    (256, 1, 1),
                    [b_p_sc, b_p_c, b_p_ss, b_p_s, 2, snap_idx],
                )
                rest_c0 = bf16_bits_to_f32_np(b_gcst.download((Q38_GDN_CONV_DIM, 3), np.uint16))
                rest_s0 = b_gssm.download((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K), np.float32)
                rest_c1 = b_gcst1.download((Q38_GDN_CONV_DIM, 3), np.uint16)
                rest_s1 = b_gssm1.download((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K), np.float32)

                snap0_c_exact = bool(np.array_equal(rest_c0, ref_csn[snap_idx]))
                snap0_s_err = float(np.max(np.abs(rest_s0 - ref_ssn[snap_idx])))
                snap1_exact = bool(np.array_equal(rest_c1, l1_csn[snap_idx]) and np.array_equal(rest_s1, l1_ssn[snap_idx]))
                gdn_info["restore_snap_idx"] = snap_idx
                gdn_info["restore_l0_conv_exact"] = snap0_c_exact
                gdn_info["restore_l0_ssm_max_abs"] = snap0_s_err
                gdn_info["restore_l1_bit_exact"] = snap1_exact
                gdn_ok = gdn_ok and snap0_c_exact and (snap0_s_err <= 2e-3) and snap1_exact

        gdn_info["pass"] = gdn_ok
        results["gdn_decode_verify_and_snapshot_restore"] = gdn_info
    finally:
        for b in (
            b_gqkv, b_gcw, b_gcst, b_gsnc, b_gcout, b_gz, b_ga, b_gb, b_gal, b_gdt, b_gonw,
            b_gssm, b_gsns, b_gy, b_gcst1, b_gsnc1, b_gssm1, b_gsns1, b_p_sc, b_p_c, b_p_ss, b_p_s,
        ):
            b.free()

    # -----------------------------------------------------------------------
    # 8. GDN prefill conv_silu + prefill recurrence_norm (T=13 -> crosses B_TILE=8)
    # -----------------------------------------------------------------------
    gp_t = 13
    gp_qkv = bf16_round(rng.standard_normal((gp_t, Q38_GDN_CONV_DIM)).astype(np.float32) * 0.35)
    gp_cw = bf16_round(rng.standard_normal((Q38_GDN_CONV_DIM, 4)).astype(np.float32) * 0.25)
    gp_cst0 = bf16_round(rng.standard_normal((Q38_GDN_CONV_DIM, 3)).astype(np.float32) * 0.2)
    gp_z = bf16_round(rng.standard_normal((gp_t, Q38_GDN_HV, Q38_GDN_V)).astype(np.float32) * 0.8)
    gp_a = bf16_round(rng.standard_normal((gp_t, Q38_GDN_HV)).astype(np.float32) * 0.5)
    gp_b = bf16_round(rng.standard_normal((gp_t, Q38_GDN_HV)).astype(np.float32) * 0.5)
    gp_alog = bf16_round(rng.standard_normal((Q38_GDN_HV,)).astype(np.float32) * 0.3 - 0.5)
    gp_dt = bf16_round(rng.standard_normal((Q38_GDN_HV,)).astype(np.float32) * 0.3)
    gp_onw = bf16_round(0.9 + 0.2 * rng.standard_normal((Q38_GDN_V,)).astype(np.float32))
    gp_ssm0 = (rng.standard_normal((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K)).astype(np.float32) * 0.1)

    bp_qkv = GpuBuf(drv, gp_qkv.size * 2)
    bp_cw = GpuBuf(drv, gp_cw.size * 2)
    bp_cst = GpuBuf(drv, gp_cst0.size * 2)
    bp_cout = GpuBuf(drv, gp_qkv.size * 2)
    bp_z = GpuBuf(drv, gp_z.size * 2)
    bp_a = GpuBuf(drv, gp_a.size * 2)
    bp_b = GpuBuf(drv, gp_b.size * 2)
    bp_al = GpuBuf(drv, gp_alog.size * 2)
    bp_dt = GpuBuf(drv, gp_dt.size * 2)
    bp_onw = GpuBuf(drv, gp_onw.size * 2)
    bp_ssm = GpuBuf(drv, gp_ssm0.nbytes)
    bp_y = GpuBuf(drv, gp_z.size * 2)
    try:
        bp_qkv.upload(f32_to_bf16_bits_np(gp_qkv))
        bp_cw.upload(f32_to_bf16_bits_np(gp_cw))
        bp_cst.upload(f32_to_bf16_bits_np(gp_cst0))
        bp_z.upload(f32_to_bf16_bits_np(gp_z))
        bp_a.upload(f32_to_bf16_bits_np(gp_a))
        bp_b.upload(f32_to_bf16_bits_np(gp_b))
        bp_al.upload(f32_to_bf16_bits_np(gp_alog))
        bp_dt.upload(f32_to_bf16_bits_np(gp_dt))
        bp_onw.upload(f32_to_bf16_bits_np(gp_onw))
        bp_ssm.upload(gp_ssm0)

        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gdn_prefill_conv_silu"),
            (80, 1, 1),
            (128, 1, 1),
            [bp_qkv, bp_cw, bp_cst, bp_cout, gp_t],
        )
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gdn_prefill_recurrence_norm"),
            (Q38_GDN_HV, 1, 1),
            (512, 1, 1),
            [bp_cout, bp_z, bp_a, bp_b, bp_al, bp_dt, bp_onw, bp_ssm, bp_y, gp_t],
        )
        ref_p_cout, ref_p_cst, _ = gdn_conv_ref(gp_qkv, gp_cw, gp_cst0)
        ref_p_y, ref_p_ssm, _ = gdn_recurrence_norm_ref(
            ref_p_cout, gp_z, gp_a, gp_b, gp_alog, gp_dt, gp_onw, gp_ssm0
        )
        got_p_cout = bf16_bits_to_f32_np(bp_cout.download((gp_t, Q38_GDN_CONV_DIM), np.uint16))
        got_p_cst = bf16_bits_to_f32_np(bp_cst.download((Q38_GDN_CONV_DIM, 3), np.uint16))
        got_p_y = bf16_bits_to_f32_np(bp_y.download((gp_t, Q38_GDN_HV, Q38_GDN_V), np.uint16))
        got_p_ssm = bp_ssm.download((Q38_GDN_HV, Q38_GDN_V, Q38_GDN_K), np.float32)

        ep_cout = float(np.max(np.abs(got_p_cout - ref_p_cout)))
        ep_cst = float(np.max(np.abs(got_p_cst - ref_p_cst)))
        ep_y = float(np.max(np.abs(got_p_y - ref_p_y)))
        ep_ssm = float(np.max(np.abs(got_p_ssm - ref_p_ssm)))
        results["gdn_prefill_conv_and_recurrence"] = {
            "T": gp_t,
            "conv_out_max_abs": ep_cout,
            "conv_state_max_abs": ep_cst,
            "y_max_abs": ep_y,
            "ssm_max_abs": ep_ssm,
            "pass": (ep_cout <= 0.02) and (ep_cst == 0.0) and (ep_y <= 0.03) and (ep_ssm <= 5e-3),
        }
    finally:
        for b in (bp_qkv, bp_cw, bp_cst, bp_cout, bp_z, bp_a, bp_b, bp_al, bp_dt, bp_onw, bp_ssm, bp_y):
            b.free()

    # -----------------------------------------------------------------------
    # 9. GQA FullAttn: qk_norm_rope_kv_write + gqa_gated_decode (splits=1 & 4)
    #    + gqa_gated_decode_merge + gqa_gated_prefill
    #    Verifies 1+w QK-norm, partial NeoX RoPE 0..64, passthrough 64..255, sigmoid(gate)
    # -----------------------------------------------------------------------
    max_ctx = 64
    prefix_len = 12
    attn_t = 18  # covers pos 12..29 (non-multiple of 8 for prefill)
    q_gate_in = bf16_round(rng.standard_normal((attn_t, Q38_ATTN_NQ, 2 * Q38_ATTN_D)).astype(np.float32) * 0.4)
    k_in = bf16_round(rng.standard_normal((attn_t, Q38_ATTN_NKV, Q38_ATTN_D)).astype(np.float32) * 0.4)
    v_in = bf16_round(rng.standard_normal((attn_t, Q38_ATTN_NKV, Q38_ATTN_D)).astype(np.float32) * 0.4)
    q_norm_w = bf16_round(rng.standard_normal((Q38_ATTN_D,)).astype(np.float32) * 0.25)
    k_norm_w = bf16_round(rng.standard_normal((Q38_ATTN_D,)).astype(np.float32) * 0.25)
    k_cache_init = bf16_round(rng.standard_normal((max_ctx, Q38_ATTN_NKV, Q38_ATTN_D)).astype(np.float32) * 0.3)
    v_cache_init = bf16_round(rng.standard_normal((max_ctx, Q38_ATTN_NKV, Q38_ATTN_D)).astype(np.float32) * 0.3)

    # Exact NumPy reference for qk_norm_rope_kv_write
    ref_q_raw = q_gate_in[:, :, :Q38_ATTN_D]
    ref_gate = q_gate_in[:, :, Q38_ATTN_D:].copy()
    ref_q_normed = rmsnorm_ref(ref_q_raw, q_norm_w, eps=Q38_RMS_EPS, plus_one=1)
    ref_k_normed = rmsnorm_ref(k_in, k_norm_w, eps=Q38_RMS_EPS, plus_one=1)
    ref_q_rot = ref_q_normed.copy()
    ref_k_rot = ref_k_normed.copy()
    half_r = Q38_ATTN_ROPE_DIM // 2
    for m_i in range(attn_t):
        c, s = rope_neox_cos_sin(prefix_len + m_i, Q38_ATTN_ROPE_DIM, Q38_ROPE_THETA)
        qlo, qhi = ref_q_normed[m_i, :, :half_r], ref_q_normed[m_i, :, half_r:Q38_ATTN_ROPE_DIM]
        ref_q_rot[m_i, :, :half_r] = bf16_round(qlo * c[None, :] - qhi * s[None, :])
        ref_q_rot[m_i, :, half_r:Q38_ATTN_ROPE_DIM] = bf16_round(qhi * c[None, :] + qlo * s[None, :])
        klo, khi = ref_k_normed[m_i, :, :half_r], ref_k_normed[m_i, :, half_r:Q38_ATTN_ROPE_DIM]
        ref_k_rot[m_i, :, :half_r] = bf16_round(klo * c[None, :] - khi * s[None, :])
        ref_k_rot[m_i, :, half_r:Q38_ATTN_ROPE_DIM] = bf16_round(khi * c[None, :] + klo * s[None, :])

    ref_kc = k_cache_init.copy()
    ref_vc = v_cache_init.copy()
    ref_kc[prefix_len : prefix_len + attn_t] = ref_k_rot
    ref_vc[prefix_len : prefix_len + attn_t] = v_in

    # Exact NumPy reference for causal GQA + sigmoid(gate) across all attn_t tokens
    ref_attn_o = np.empty((attn_t, Q38_ATTN_NQ, Q38_ATTN_D), dtype=np.float32)
    scale_gqa = np.float32(1.0 / np.sqrt(float(Q38_ATTN_D)))
    for m_i in range(attn_t):
        kv_len = prefix_len + m_i + 1
        for qh in range(Q38_ATTN_NQ):
            kvh = qh // Q38_ATTN_GROUP
            sc = (ref_kc[:kv_len, kvh] @ ref_q_rot[m_i, qh]) * scale_gqa
            sc -= np.max(sc)
            pr = np.exp(sc)
            pr /= np.sum(pr)
            o_vec = pr @ ref_vc[:kv_len, kvh]
            ref_attn_o[m_i, qh] = bf16_round(o_vec * sigmoid_np(ref_gate[m_i, qh]))

    nsplits = 4
    dec_m = 4
    ba_qg = GpuBuf(drv, q_gate_in.size * 2)
    ba_ki = GpuBuf(drv, k_in.size * 2)
    ba_vi = GpuBuf(drv, v_in.size * 2)
    ba_qw = GpuBuf(drv, q_norm_w.size * 2)
    ba_kw = GpuBuf(drv, k_norm_w.size * 2)
    ba_qo = GpuBuf(drv, ref_q_rot.size * 2)
    ba_go = GpuBuf(drv, ref_gate.size * 2)
    ba_kc = GpuBuf(drv, ref_kc.size * 2)
    ba_vc = GpuBuf(drv, ref_vc.size * 2)
    ba_sm = GpuBuf(drv, dec_m * Q38_ATTN_NQ * nsplits * 4)
    ba_sl = GpuBuf(drv, dec_m * Q38_ATTN_NQ * nsplits * 4)
    ba_so = GpuBuf(drv, dec_m * Q38_ATTN_NQ * nsplits * Q38_ATTN_D * 4)
    ba_o_d1 = GpuBuf(drv, dec_m * Q38_ATTN_NQ * Q38_ATTN_D * 2)
    ba_o_dm = GpuBuf(drv, dec_m * Q38_ATTN_NQ * Q38_ATTN_D * 2)
    ba_o_pf = GpuBuf(drv, attn_t * Q38_ATTN_NQ * Q38_ATTN_D * 2)
    try:
        ba_qg.upload(f32_to_bf16_bits_np(q_gate_in))
        ba_ki.upload(f32_to_bf16_bits_np(k_in))
        ba_vi.upload(f32_to_bf16_bits_np(v_in))
        ba_qw.upload(f32_to_bf16_bits_np(q_norm_w))
        ba_kw.upload(f32_to_bf16_bits_np(k_norm_w))
        ba_kc.upload(f32_to_bf16_bits_np(k_cache_init))
        ba_vc.upload(f32_to_bf16_bits_np(v_cache_init))

        launch(
            drv,
            drv.get_function(gdn_mod, "q38_attn_qk_norm_rope_kv_write"),
            (attn_t, Q38_ATTN_NQ + Q38_ATTN_NKV, 1),
            (256, 1, 1),
            [ba_qg, ba_ki, ba_vi, ba_qw, ba_kw, ba_qo, ba_go, ba_kc, ba_vc, null_ptr, prefix_len, attn_t, max_ctx, Q38_ROPE_THETA],
        )
        got_qo = bf16_bits_to_f32_np(ba_qo.download(ref_q_rot.shape, np.uint16))
        got_go = bf16_bits_to_f32_np(ba_go.download(ref_gate.shape, np.uint16))
        got_kc = bf16_bits_to_f32_np(ba_kc.download(ref_kc.shape, np.uint16))
        got_vc = bf16_bits_to_f32_np(ba_vc.download(ref_vc.shape, np.uint16))

        err_q_rope = float(np.max(np.abs(got_qo[:, :, :Q38_ATTN_ROPE_DIM] - ref_q_rot[:, :, :Q38_ATTN_ROPE_DIM])))
        err_q_pass = float(np.max(np.abs(got_qo[:, :, Q38_ATTN_ROPE_DIM:] - ref_q_normed[:, :, Q38_ATTN_ROPE_DIM:])))
        err_k_rope = float(np.max(np.abs(got_kc[prefix_len : prefix_len + attn_t, :, :Q38_ATTN_ROPE_DIM] - ref_k_rot[:, :, :Q38_ATTN_ROPE_DIM])))
        err_k_pass = float(np.max(np.abs(got_kc[prefix_len : prefix_len + attn_t, :, Q38_ATTN_ROPE_DIM:] - ref_k_normed[:, :, Q38_ATTN_ROPE_DIM:])))
        gate_exact = bool(np.array_equal(got_go, ref_gate))
        v_exact = bool(np.array_equal(got_vc[prefix_len : prefix_len + attn_t], v_in))

        # Decode with num_splits=1 (direct output) on first dec_m=4 tokens
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gqa_gated_decode"),
            (1, Q38_ATTN_NKV, 1),
            (256, 1, 1),
            [ba_qo, ba_go, ba_kc, ba_vc, null_ptr, null_ptr, null_ptr, ba_o_d1, null_ptr, prefix_len, dec_m, max_ctx, 1],
        )
        got_d1 = bf16_bits_to_f32_np(ba_o_d1.download((dec_m, Q38_ATTN_NQ, Q38_ATTN_D), np.uint16))
        err_d1 = float(np.max(np.abs(got_d1 - ref_attn_o[:dec_m])))

        # Decode with num_splits=4 + merge on first dec_m=4 tokens
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gqa_gated_decode"),
            (nsplits, Q38_ATTN_NKV, 1),
            (256, 1, 1),
            [ba_qo, ba_go, ba_kc, ba_vc, ba_sm, ba_sl, ba_so, null_ptr, null_ptr, prefix_len, dec_m, max_ctx, nsplits],
        )
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gqa_gated_decode_merge"),
            (Q38_ATTN_NQ, dec_m, 1),
            (256, 1, 1),
            [ba_sm, ba_sl, ba_so, ba_go, ba_o_dm, dec_m, nsplits],
        )
        got_dm = bf16_bits_to_f32_np(ba_o_dm.download((dec_m, Q38_ATTN_NQ, Q38_ATTN_D), np.uint16))
        err_dm = float(np.max(np.abs(got_dm - ref_attn_o[:dec_m])))

        # Prefill across all attn_t=18 tokens
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_gqa_gated_prefill"),
            ((attn_t + 31) // 32, Q38_ATTN_NQ, 1),
            (256, 1, 1),
            [ba_qo, ba_go, ba_kc, ba_vc, ba_o_pf, prefix_len, attn_t, max_ctx],
        )
        got_pf = bf16_bits_to_f32_np(ba_o_pf.download((attn_t, Q38_ATTN_NQ, Q38_ATTN_D), np.uint16))
        err_pf = float(np.max(np.abs(got_pf - ref_attn_o)))

        results["gqa_qk_norm_rope_decode_merge_prefill"] = {
            "q_rope_0_64_max_abs": err_q_rope,
            "q_passthrough_64_255_max_abs": err_q_pass,
            "k_rope_0_64_max_abs": err_k_rope,
            "k_passthrough_64_255_max_abs": err_k_pass,
            "gate_copy_exact": gate_exact,
            "v_cache_copy_exact": v_exact,
            "decode_split1_max_abs": err_d1,
            "decode_split4_merge_max_abs": err_dm,
            "prefill_max_abs": err_pf,
            "pass": (
                err_q_rope <= 0.02
                and err_q_pass <= 0.02
                and err_k_rope <= 0.02
                and err_k_pass <= 0.02
                and gate_exact
                and v_exact
                and err_d1 <= 0.015
                and err_dm <= 0.015
                and err_pf <= 0.015
            ),
        }
    finally:
        for b in (ba_qg, ba_ki, ba_vi, ba_qw, ba_kw, ba_qo, ba_go, ba_kc, ba_vc, ba_sm, ba_sl, ba_so, ba_o_d1, ba_o_dm, ba_o_pf):
            b.free()

    # -----------------------------------------------------------------------
    # 10. DFlash2 ops: conv_side (side=0/1, res=0/1) + qk_norm_rope_kv (ring wrap)
    #     + swa_attn (non-causal block-8 & causal)
    # -----------------------------------------------------------------------
    df_m, df_h = 8, Q38_HIDDEN
    df_win = 32
    df_pos_off = 28  # wraps across 32-slot ring (28..31, 0..3)
    df_x = bf16_round(rng.standard_normal((df_m, df_h)).astype(np.float32) * 0.4)
    df_base_k = bf16_round(rng.standard_normal((2, 2, df_h)).astype(np.float32) * 0.3)
    df_coef = bf16_round(rng.standard_normal((df_m, 2, 2, df_h // 16)).astype(np.float32) * 0.2)
    df_res0 = bf16_round(rng.standard_normal((df_m, df_h)).astype(np.float32) * 0.25)

    df_qi = bf16_round(rng.standard_normal((df_m, Q38_DF_NQ, Q38_DF_D)).astype(np.float32) * 0.4)
    df_ki = bf16_round(rng.standard_normal((df_m, Q38_DF_NKV, Q38_DF_D)).astype(np.float32) * 0.4)
    df_vi = bf16_round(rng.standard_normal((df_m, Q38_DF_NKV, Q38_DF_D)).astype(np.float32) * 0.4)
    df_qnw = bf16_round(1.0 + 0.2 * rng.standard_normal((Q38_DF_D,)).astype(np.float32))
    df_knw = bf16_round(1.0 + 0.2 * rng.standard_normal((Q38_DF_D,)).astype(np.float32))
    df_kr0 = bf16_round(rng.standard_normal((df_win, Q38_DF_NKV, Q38_DF_D)).astype(np.float32) * 0.3)
    df_vr0 = bf16_round(rng.standard_normal((df_win, Q38_DF_NKV, Q38_DF_D)).astype(np.float32) * 0.3)

    bd_x = GpuBuf(drv, df_x.size * 2)
    bd_bk = GpuBuf(drv, df_base_k.size * 2)
    bd_cf = GpuBuf(drv, df_coef.size * 2)
    bd_res = GpuBuf(drv, df_res0.size * 2)
    bd_co = GpuBuf(drv, df_x.size * 2)
    bd_qi = GpuBuf(drv, df_qi.size * 2)
    bd_ki = GpuBuf(drv, df_ki.size * 2)
    bd_vi = GpuBuf(drv, df_vi.size * 2)
    bd_qnw = GpuBuf(drv, df_qnw.size * 2)
    bd_knw = GpuBuf(drv, df_knw.size * 2)
    bd_qo = GpuBuf(drv, df_qi.size * 2)
    bd_ko = GpuBuf(drv, df_ki.size * 2)
    bd_kr = GpuBuf(drv, df_kr0.size * 2)
    bd_vr = GpuBuf(drv, df_vr0.size * 2)
    bd_ao = GpuBuf(drv, df_qi.size * 2)
    try:
        bd_x.upload(f32_to_bf16_bits_np(df_x))
        bd_bk.upload(f32_to_bf16_bits_np(df_base_k))
        bd_cf.upload(f32_to_bf16_bits_np(df_coef))
        bd_res.upload(f32_to_bf16_bits_np(df_res0))

        # Conv side=0 (no residual) & side=1 (with residual)
        conv_errs = {}
        for side, add_r in ((0, 0), (1, 1)):
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_dflash2_conv_side"),
                (df_m, 1, 1),
                (256, 1, 1),
                [bd_x, bd_bk, bd_cf, bd_co, df_m, df_h, side, add_r, bd_res if add_r else null_ptr],
            )
            got_c = bf16_bits_to_f32_np(bd_co.download((df_m, df_h), np.uint16))
            ref_c = np.empty((df_m, df_h), dtype=np.float32)
            for m_i in range(df_m):
                d0 = np.repeat(df_coef[m_i, side, 0], 16)
                acc = (df_base_k[side, 0] + d0) * df_x[m_i]
                if m_i > 0:
                    d1 = np.repeat(df_coef[m_i, side, 1], 16)
                    acc = acc + (df_base_k[side, 1] + d1) * df_x[m_i - 1]
                c_bf = bf16_round(acc)
                ref_c[m_i] = bf16_round(df_res0[m_i] + c_bf) if add_r else c_bf
            conv_errs[f"conv_side{side}_res{add_r}_max_abs"] = float(np.max(np.abs(got_c - ref_c)))

        # DFlash2 plain QK-norm + full NeoX RoPE + ring write
        bd_qi.upload(f32_to_bf16_bits_np(df_qi))
        bd_ki.upload(f32_to_bf16_bits_np(df_ki))
        bd_vi.upload(f32_to_bf16_bits_np(df_vi))
        bd_qnw.upload(f32_to_bf16_bits_np(df_qnw))
        bd_knw.upload(f32_to_bf16_bits_np(df_knw))
        bd_kr.upload(f32_to_bf16_bits_np(df_kr0))
        bd_vr.upload(f32_to_bf16_bits_np(df_vr0))
        launch(
            drv,
            drv.get_function(gdn_mod, "q38_dflash2_qk_norm_rope_kv"),
            (df_m, Q38_DF_NQ + Q38_DF_NKV, 1),
            (128, 1, 1),
            [bd_qi, bd_ki, bd_vi, bd_qnw, bd_knw, bd_qo, bd_ko, bd_kr, bd_vr, 1, null_ptr, df_pos_off, df_m, df_win, Q38_ROPE_THETA],
        )
        got_dqo = bf16_bits_to_f32_np(bd_qo.download(df_qi.shape, np.uint16))
        got_dko = bf16_bits_to_f32_np(bd_ko.download(df_ki.shape, np.uint16))
        got_dkr = bf16_bits_to_f32_np(bd_kr.download(df_kr0.shape, np.uint16))
        got_dvr = bf16_bits_to_f32_np(bd_vr.download(df_vr0.shape, np.uint16))

        # Reference plain RMSNorm (in FP32 before RoPE, matching kernel line 1575) + full NeoX RoPE (d=128)
        ref_dqo = np.empty_like(df_qi)
        ref_dko = np.empty_like(df_ki)
        ref_dkr = df_kr0.copy()
        ref_dvr = df_vr0.copy()
        df_half = Q38_DF_D // 2
        for m_i in range(df_m):
            pos = df_pos_off + m_i
            c, s = rope_neox_cos_sin(pos, Q38_DF_D, Q38_ROPE_THETA)
            q_inv = 1.0 / np.sqrt(np.mean(df_qi[m_i] ** 2, axis=-1, keepdims=True) + np.float32(Q38_RMS_EPS))
            qy = (df_qi[m_i] * q_inv) * df_qnw[None, :]
            ref_dqo[m_i, :, :df_half] = bf16_round(qy[:, :df_half] * c[None, :] - qy[:, df_half:] * s[None, :])
            ref_dqo[m_i, :, df_half:] = bf16_round(qy[:, df_half:] * c[None, :] + qy[:, :df_half] * s[None, :])

            k_inv = 1.0 / np.sqrt(np.mean(df_ki[m_i] ** 2, axis=-1, keepdims=True) + np.float32(Q38_RMS_EPS))
            ky = (df_ki[m_i] * k_inv) * df_knw[None, :]
            ref_dko[m_i, :, :df_half] = bf16_round(ky[:, :df_half] * c[None, :] - ky[:, df_half:] * s[None, :])
            ref_dko[m_i, :, df_half:] = bf16_round(ky[:, df_half:] * c[None, :] + ky[:, :df_half] * s[None, :])

            rpos = pos % df_win
            ref_dkr[rpos] = ref_dko[m_i]
            ref_dvr[rpos] = df_vi[m_i]

        err_dqo = float(np.max(np.abs(got_dqo - ref_dqo)))
        err_dko = float(np.max(np.abs(got_dko - ref_dko)))
        err_dkr = float(np.max(np.abs(got_dkr - ref_dkr)))
        vring_exact = bool(np.array_equal(got_dvr, ref_dvr))

        # DFlash2 SWA attention with wrapped ring (ctx_len=45 > window=32) for is_causal=0 and is_causal=1
        ctx_len = 45
        df_scale = np.float32(1.0 / np.sqrt(float(Q38_DF_D)))
        swa_errs = {}
        for is_causal in (0, 1):
            launch(
                drv,
                drv.get_function(gdn_mod, "q38_dflash2_swa_attn"),
                (df_m, Q38_DF_NKV, 1),
                (128, 1, 1),
                [bd_qo, bd_ko, bd_vi, bd_kr, bd_vr, bd_ao, null_ptr, ctx_len, df_m, df_win, is_causal],
            )
            got_ao = bf16_bits_to_f32_np(bd_ao.download(df_qi.shape, np.uint16))
            ref_ao = np.empty_like(df_qi)
            for m_i in range(df_m):
                q_pos = ctx_len + m_i
                min_ctx = max(0, max(q_pos - (df_win - 1), ctx_len - df_win))
                vis_ctx = max(0, ctx_len - min_ctx)
                vis_blk = (m_i + 1) if is_causal else df_m
                ring_idx = [(min_ctx + j) % df_win for j in range(vis_ctx)]
                k_cat = np.concatenate([ref_dkr[ring_idx], ref_dko[:vis_blk]], axis=0)
                v_cat = np.concatenate([ref_dvr[ring_idx], df_vi[:vis_blk]], axis=0)
                for qh in range(Q38_DF_NQ):
                    kvh = qh // Q38_DF_GROUP
                    sc = (k_cat[:, kvh] @ ref_dqo[m_i, qh]) * df_scale
                    sc -= np.max(sc)
                    pr = np.exp(sc)
                    pr /= np.sum(pr)
                    ref_ao[m_i, qh] = bf16_round(pr @ v_cat[:, kvh])
            swa_errs[f"swa_causal_{is_causal}_max_abs"] = float(np.max(np.abs(got_ao - ref_ao)))

        df_ok = (
            max(conv_errs.values()) <= 0.02
            and err_dqo <= 0.02
            and err_dko <= 0.02
            and err_dkr <= 0.02
            and vring_exact
            and max(swa_errs.values()) <= 0.015
        )
        results["dflash2_conv_qk_rope_and_swa_attn"] = {
            **conv_errs,
            "q_rot_max_abs": err_dqo,
            "k_rot_max_abs": err_dko,
            "k_ring_max_abs": err_dkr,
            "v_ring_exact": vring_exact,
            **swa_errs,
            "pass": df_ok,
        }
    finally:
        for b in (bd_x, bd_bk, bd_cf, bd_res, bd_co, bd_qi, bd_ki, bd_vi, bd_qnw, bd_knw, bd_qo, bd_ko, bd_kr, bd_vr, bd_ao):
            b.free()

    return results


# ---------------------------------------------------------------------------
# Section 2: Real Qwen3.8-27B Shape CMP 170HX Roofline Benchmarks
# ---------------------------------------------------------------------------
def _bw_entry(
    ms: float,
    total_bytes: int,
    extra: dict[str, Any] | None = None,
    *,
    peak_hbm_gb_s: float = CMP170_PEAK_HBM_GB_S,
) -> dict[str, Any]:
    gb_s = (float(total_bytes) / (ms * 1e6)) if ms > 0.0 else 0.0
    pct = 100.0 * gb_s / peak_hbm_gb_s
    entry: dict[str, Any] = {
        "median_ms": round(ms, 4),
        "bytes": int(total_bytes),
        "achieved_gb_s": round(gb_s, 2),
        "pct_hbm_peak": round(pct, 2),
        "pct_hbm_peak_175w": round(100.0 * gb_s / CMP170_PEAK_HBM_GB_S, 2),
    }
    if extra:
        entry.update(extra)
    return entry


def _compute_entry(
    ms: float,
    flops: int,
    total_bytes: int,
    extra: dict[str, Any] | None = None,
    *,
    peak_bf16_tflops: float = CMP170_PEAK_BF16_TFLOPS,
) -> dict[str, Any]:
    tflops = (float(flops) / (ms * 1e9)) if ms > 0.0 else 0.0
    pct_tf = 100.0 * tflops / peak_bf16_tflops
    gb_s = (float(total_bytes) / (ms * 1e6)) if ms > 0.0 else 0.0
    entry: dict[str, Any] = {
        "median_ms": round(ms, 4),
        "flops": int(flops),
        "achieved_tflops": round(tflops, 2),
        "pct_bf16_peak": round(pct_tf, 2),
        "pct_bf16_peak_175w": round(100.0 * tflops / CMP170_PEAK_BF16_TFLOPS, 2),
        "achieved_gb_s": round(gb_s, 2),
    }
    if extra:
        entry.update(extra)
    return entry


def run_roofline_benchmarks(
    drv: CudaDriver,
    gemm_mod: ctypes.c_void_p,
    gdn_mod: ctypes.c_void_p,
    *,
    sm_count: int = 74,
    peak_hbm_gb_s: float = CMP170_PEAK_HBM_GB_S,
    peak_bf16_tflops: float = CMP170_PEAK_BF16_TFLOPS,
    warmup: int = 10,
    reps: int = 30,
) -> tuple[dict[str, Any], dict[str, Any]]:
    benches: dict[str, Any] = {}
    rng = np.random.default_rng(20261219)
    null_ptr = ctypes.c_uint64(0)
    grid8 = max(1, sm_count) * 8
    grid16 = max(1, sm_count) * 16
    bw = lambda ms, nb, extra=None: _bw_entry(ms, nb, extra, peak_hbm_gb_s=peak_hbm_gb_s)
    comp = lambda ms, fl, nb, extra=None: _compute_entry(ms, fl, nb, extra, peak_bf16_tflops=peak_bf16_tflops)

    # Reusable small random tiles for fast, low-host-RAM VRAM initialization
    fp8_tile = rng.integers(0x10, 0x45, size=(1024, Q38_HIDDEN), dtype=np.uint8)
    nv_tile_u8 = rng.integers(0, 256, size=(1024, Q38_HIDDEN // 2), dtype=np.uint8)
    nv_tile_sc = rng.integers(0x20, 0x41, size=(1024, Q38_HIDDEN // 16), dtype=np.uint8)
    w4_tile_sc = rng.uniform(0.01, 0.05, size=(1024, Q38_HIDDEN // 32)).astype(np.float16)

    # -----------------------------------------------------------------------
    # 1. q38_fp8_gemv_bf16: [10240, 5120] & [12288, 5120] at M=1, M=8
    # -----------------------------------------------------------------------
    fn_fp8 = drv.get_function(gemm_mod, "q38_fp8_gemv_bf16")
    for n_val in (10240, 12288):
        k_val = Q38_HIDDEN
        b_x = GpuBuf(drv, 8 * k_val * 2)
        b_w = GpuBuf(drv, n_val * k_val)
        b_s = GpuBuf(drv, n_val * 2)
        b_y = GpuBuf(drv, 8 * n_val * 2)
        try:
            b_x.upload(f32_to_bf16_bits_np(rng.standard_normal((8, k_val)).astype(np.float32) * 0.25))
            b_w.upload_tiled(fp8_tile, n_val * k_val)
            b_s.upload(f32_to_bf16_bits_np(np.full((n_val,), 0.02, dtype=np.float32)))
            for m_val in (1, 8):
                gx = min(grid8, (n_val + 7) // 8) if m_val == 1 else (n_val + 15) // 16
                ms = bench_kernel_ms(
                    drv, fn_fp8, (gx, 1, 1), (128, 1, 1),
                    [b_x, b_w, b_s, b_y, m_val, n_val, k_val, 0],
                    warmup=warmup, reps=reps,
                )
                nbytes = n_val * k_val + n_val * 2 + m_val * k_val * 2 + m_val * n_val * 2
                benches[f"fp8_gemv_bf16_{n_val}x{k_val}_m{m_val}"] = bw(ms, nbytes)
        finally:
            for b in (b_x, b_w, b_s, b_y):
                b.free()

    # -----------------------------------------------------------------------
    # 2. q38_nvfp4_gate_up_swiglu: N=17408, K=5120 (M=1, M=8)
    # -----------------------------------------------------------------------
    fn_gu = drv.get_function(gemm_mod, "q38_nvfp4_gate_up_swiglu")
    gu_n, gu_k = Q38_INTERMEDIATE, Q38_HIDDEN
    b_x = GpuBuf(drv, 8 * gu_k * 2)
    b_wg = GpuBuf(drv, gu_n * (gu_k // 2))
    b_sg = GpuBuf(drv, gu_n * (gu_k // 16))
    b_wu = GpuBuf(drv, gu_n * (gu_k // 2))
    b_su = GpuBuf(drv, gu_n * (gu_k // 16))
    b_y = GpuBuf(drv, 8 * gu_n * 2)
    try:
        b_x.upload(f32_to_bf16_bits_np(rng.standard_normal((8, gu_k)).astype(np.float32) * 0.2))
        b_wg.upload_tiled(nv_tile_u8, gu_n * (gu_k // 2))
        b_sg.upload_tiled(nv_tile_sc, gu_n * (gu_k // 16))
        b_wu.upload_tiled(nv_tile_u8, gu_n * (gu_k // 2))
        b_su.upload_tiled(nv_tile_sc, gu_n * (gu_k // 16))
        for m_val in (1, 8):
            gx = min(grid8, (gu_n + 7) // 8) if m_val == 1 else (gu_n + 31) // 32
            ms = bench_kernel_ms(
                drv, fn_gu, (gx, 1, 1), (128, 1, 1),
                [b_x, b_wg, b_sg, 0.05, b_wu, b_su, 0.05, b_y, m_val, gu_n, gu_k],
                warmup=warmup, reps=reps,
            )
            nbytes = 2 * (gu_n * (gu_k // 2) + gu_n * (gu_k // 16)) + m_val * gu_k * 2 + m_val * gu_n * 2
            benches[f"nvfp4_gate_up_swiglu_{gu_n}x{gu_k}_m{m_val}"] = bw(ms, nbytes)
    finally:
        for b in (b_x, b_wg, b_sg, b_wu, b_su, b_y):
            b.free()

    # -----------------------------------------------------------------------
    # 3. q38_nvfp4_down_add: N=5120, K=17408 (M=1, M=8)
    # -----------------------------------------------------------------------
    fn_dn = drv.get_function(gemm_mod, "q38_nvfp4_down_add")
    dn_n, dn_k = Q38_HIDDEN, Q38_INTERMEDIATE
    b_x = GpuBuf(drv, 8 * dn_k * 2)
    b_w = GpuBuf(drv, dn_n * (dn_k // 2))
    b_s = GpuBuf(drv, dn_n * (dn_k // 16))
    b_r = GpuBuf(drv, 8 * dn_n * 2)
    try:
        b_x.upload(f32_to_bf16_bits_np(rng.standard_normal((8, dn_k)).astype(np.float32) * 0.02))
        b_w.upload_tiled(nv_tile_u8, dn_n * (dn_k // 2))
        b_s.upload_tiled(nv_tile_sc, dn_n * (dn_k // 16))
        b_r.zero()
        for m_val in (1, 8):
            gx = min(grid8, (dn_n + 3) // 4) if m_val == 1 else (dn_n + 15) // 16
            ms = bench_kernel_ms(
                drv, fn_dn, (gx, 1, 1), (128, 1, 1),
                [b_x, b_w, b_s, 0.01, b_r, m_val, dn_n, dn_k],
                warmup=warmup, reps=reps,
            )
            nbytes = dn_n * (dn_k // 2) + dn_n * (dn_k // 16) + m_val * dn_k * 2 + m_val * dn_n * 4
            benches[f"nvfp4_down_add_{dn_n}x{dn_k}_m{m_val}"] = bw(ms, nbytes)
    finally:
        for b in (b_x, b_w, b_s, b_r):
            b.free()

    # -----------------------------------------------------------------------
    # 4. q38_lm_head_fp8_argmax: V=248320, K=5120 (M=1, M=8)
    # -----------------------------------------------------------------------
    fn_lm_fp8 = drv.get_function(gemm_mod, "q38_lm_head_fp8_argmax")
    lm_v, lm_k, lm_grid = Q38_VOCAB, Q38_HIDDEN, grid8
    b_x = GpuBuf(drv, 8 * lm_k * 2)
    b_w = GpuBuf(drv, lm_v * lm_k)
    b_s = GpuBuf(drv, lm_v * 2)
    b_pv = GpuBuf(drv, 8 * lm_grid * 4)
    b_pi = GpuBuf(drv, 8 * lm_grid * 4)
    b_bc = GpuBuf(drv, 4)
    b_o = GpuBuf(drv, 8 * 4)
    try:
        b_x.upload(f32_to_bf16_bits_np(rng.standard_normal((8, lm_k)).astype(np.float32) * 0.25))
        b_w.upload_tiled(fp8_tile, lm_v * lm_k)
        b_s.upload(f32_to_bf16_bits_np(np.full((lm_v,), 0.02, dtype=np.float32)))
        b_bc.zero()
        for m_val in (1, 8):
            ms = bench_kernel_ms(
                drv, fn_lm_fp8, (lm_grid, 1, 1), (128, 1, 1),
                [b_x, b_w, b_s, b_pv, b_pi, b_bc, b_o, m_val, lm_v, lm_k],
                warmup=warmup, reps=reps,
            )
            nbytes = lm_v * lm_k + lm_v * 2 + m_val * lm_k * 2
            benches[f"lm_head_fp8_argmax_{lm_v}x{lm_k}_m{m_val}"] = bw(ms, nbytes)
    finally:
        for b in (b_x, b_w, b_s, b_pv, b_pi, b_bc, b_o):
            b.free()

    # -----------------------------------------------------------------------
    # 5. q38_lm_head_w4g32_argmax: V=248320, K=5120 (M=1, M=8)
    # -----------------------------------------------------------------------
    fn_lm_w4 = drv.get_function(gemm_mod, "q38_lm_head_w4g32_argmax")
    b_x = GpuBuf(drv, 8 * lm_k * 2)
    b_w = GpuBuf(drv, lm_v * (lm_k // 2))
    b_s = GpuBuf(drv, lm_v * (lm_k // 32) * 2)
    b_pv = GpuBuf(drv, 8 * lm_grid * 4)
    b_pi = GpuBuf(drv, 8 * lm_grid * 4)
    b_bc = GpuBuf(drv, 4)
    b_o = GpuBuf(drv, 8 * 4)
    try:
        b_x.upload(f32_to_bf16_bits_np(rng.standard_normal((8, lm_k)).astype(np.float32) * 0.25))
        b_w.upload_tiled(nv_tile_u8, lm_v * (lm_k // 2))
        b_s.upload_tiled(w4_tile_sc, lm_v * (lm_k // 32) * 2)
        b_bc.zero()
        for m_val in (1, 8):
            ms = bench_kernel_ms(
                drv, fn_lm_w4, (lm_grid, 1, 1), (128, 1, 1),
                [b_x, b_w, b_s, b_pv, b_pi, b_bc, b_o, m_val, lm_v, lm_k],
                warmup=warmup, reps=reps,
            )
            nbytes = lm_v * (lm_k // 2) + lm_v * (lm_k // 32) * 2 + m_val * lm_k * 2
            benches[f"lm_head_w4g32_argmax_{lm_v}x{lm_k}_m{m_val}"] = bw(ms, nbytes)
    finally:
        for b in (b_x, b_w, b_s, b_pv, b_pi, b_bc, b_o):
            b.free()

    # -----------------------------------------------------------------------
    # 6. q38_nvfp4_direct_hmma_prefill: [2048, 17408, 5120] & [2048, 5120, 17408]
    # -----------------------------------------------------------------------
    fn_hmma = drv.get_function(gemm_mod, "q38_nvfp4_direct_hmma_prefill")
    pf_m = 2048
    for pf_n, pf_k in ((Q38_INTERMEDIATE, Q38_HIDDEN), (Q38_HIDDEN, Q38_INTERMEDIATE)):
        b_x = GpuBuf(drv, pf_m * pf_k * 2)
        b_w = GpuBuf(drv, pf_n * (pf_k // 2))
        b_s = GpuBuf(drv, pf_n * (pf_k // 16))
        b_y = GpuBuf(drv, pf_m * pf_n * 2)
        try:
            x_tile = f32_to_bf16_bits_np(rng.standard_normal((64, pf_k)).astype(np.float32) * 0.2)
            b_x.upload_tiled(x_tile, pf_m * pf_k * 2)
            b_w.upload_tiled(nv_tile_u8, pf_n * (pf_k // 2))
            b_s.upload_tiled(nv_tile_sc, pf_n * (pf_k // 16))
            grid = ((pf_n + 127) // 128, (pf_m + 127) // 128, 1)
            ms = bench_kernel_ms(
                drv, fn_hmma, grid, (256, 1, 1),
                [b_x, b_w, b_s, 0.05, b_y, pf_m, pf_n, pf_k, 0],
                warmup=warmup, reps=reps,
            )
            flops = 2 * pf_m * pf_n * pf_k
            nbytes = pf_m * pf_k * 2 + pf_n * (pf_k // 2) + pf_n * (pf_k // 16) + pf_m * pf_n * 2
            benches[f"nvfp4_direct_hmma_prefill_{pf_m}x{pf_n}x{pf_k}"] = comp(ms, flops, nbytes)
        finally:
            for b in (b_x, b_w, b_s, b_y):
                b.free()

    # -----------------------------------------------------------------------
    # 7. q38_fp8_dequant_bf16_2d: N=12288, K=5120
    # -----------------------------------------------------------------------
    fn_deq = drv.get_function(gemm_mod, "q38_fp8_dequant_bf16_2d")
    dq_n, dq_k = 12288, Q38_HIDDEN
    b_w = GpuBuf(drv, dq_n * dq_k)
    b_s = GpuBuf(drv, dq_n * 2)
    b_o = GpuBuf(drv, dq_n * dq_k * 2)
    try:
        b_w.upload_tiled(fp8_tile, dq_n * dq_k)
        b_s.upload(f32_to_bf16_bits_np(np.full((dq_n,), 0.02, dtype=np.float32)))
        ms = bench_kernel_ms(
            drv, fn_deq, (min(grid16, ((dq_n * (dq_k // 8)) + 255) // 256), 1, 1), (256, 1, 1),
            [b_w, b_s, b_o, dq_n, dq_k],
            warmup=warmup, reps=reps,
        )
        nbytes = dq_n * dq_k + dq_n * 2 + dq_n * dq_k * 2
        benches[f"fp8_dequant_bf16_2d_{dq_n}x{dq_k}"] = bw(ms, nbytes)
    finally:
        for b in (b_w, b_s, b_o):
            b.free()

    # -----------------------------------------------------------------------
    # 8. q38_gdn_recurrence_norm_multi (M=1, M=8, projected x48 layers)
    #    + q38_gdn_prefill_recurrence_norm (T=2048, projected x48 layers)
    # -----------------------------------------------------------------------
    fn_gdn_m = drv.get_function(gdn_mod, "q38_gdn_recurrence_norm_multi")
    fn_gdn_pf = drv.get_function(gdn_mod, "q38_gdn_prefill_recurrence_norm")
    gdn_t_max = 2048
    b_cout = GpuBuf(drv, gdn_t_max * Q38_GDN_CONV_DIM * 2)
    b_z = GpuBuf(drv, gdn_t_max * Q38_GDN_VAL_DIM * 2)
    b_a = GpuBuf(drv, gdn_t_max * Q38_GDN_HV * 2)
    b_b = GpuBuf(drv, gdn_t_max * Q38_GDN_HV * 2)
    b_al = GpuBuf(drv, Q38_GDN_HV * 2)
    b_dt = GpuBuf(drv, Q38_GDN_HV * 2)
    b_onw = GpuBuf(drv, Q38_GDN_V * 2)
    b_ssm = GpuBuf(drv, Q38_GDN_HV * Q38_GDN_V * Q38_GDN_K * 4)
    b_y = GpuBuf(drv, gdn_t_max * Q38_GDN_VAL_DIM * 2)
    try:
        b_cout.upload_tiled(f32_to_bf16_bits_np(rng.standard_normal((16, Q38_GDN_CONV_DIM)).astype(np.float32) * 0.25), gdn_t_max * Q38_GDN_CONV_DIM * 2)
        b_z.upload_tiled(f32_to_bf16_bits_np(rng.standard_normal((16, Q38_GDN_VAL_DIM)).astype(np.float32) * 0.5), gdn_t_max * Q38_GDN_VAL_DIM * 2)
        b_a.upload_tiled(f32_to_bf16_bits_np(np.full((16, Q38_GDN_HV), -0.5, dtype=np.float32)), gdn_t_max * Q38_GDN_HV * 2)
        b_b.upload_tiled(f32_to_bf16_bits_np(np.full((16, Q38_GDN_HV), -1.0, dtype=np.float32)), gdn_t_max * Q38_GDN_HV * 2)
        b_al.upload(f32_to_bf16_bits_np(np.full((Q38_GDN_HV,), -1.0, dtype=np.float32)))
        b_dt.upload(f32_to_bf16_bits_np(np.full((Q38_GDN_HV,), 0.0, dtype=np.float32)))
        b_onw.upload(f32_to_bf16_bits_np(np.ones((Q38_GDN_V,), dtype=np.float32)))
        b_ssm.zero()

        ssm_rw_bytes = 2 * Q38_GDN_HV * Q38_GDN_V * Q38_GDN_K * 4  # 6,291,456 B (read + write)
        for m_val in (1, 8):
            ms = bench_kernel_ms(
                drv, fn_gdn_m, (Q38_GDN_HV, 1, 1), (512, 1, 1),
                [b_cout, b_z, b_a, b_b, b_al, b_dt, b_onw, b_ssm, null_ptr, b_y, m_val, 0],
                warmup=warmup, reps=reps,
            )
            tok_io = m_val * (Q38_GDN_CONV_DIM + 2 * Q38_GDN_VAL_DIM + 2 * Q38_GDN_HV) * 2
            nbytes = ssm_rw_bytes + tok_io + (2 * Q38_GDN_HV + Q38_GDN_V) * 2
            benches[f"gdn_recurrence_norm_multi_m{m_val}"] = bw(
                ms,
                nbytes,
                extra={"projected_48l_ms": round(ms * Q38_NUM_GDN_LAYERS, 3)},
            )

        ms_pf = bench_kernel_ms(
            drv, fn_gdn_pf, (Q38_GDN_HV, 1, 1), (512, 1, 1),
            [b_cout, b_z, b_a, b_b, b_al, b_dt, b_onw, b_ssm, b_y, gdn_t_max],
            warmup=warmup, reps=reps,
        )
        tok_io_pf = gdn_t_max * (Q38_GDN_CONV_DIM + 2 * Q38_GDN_VAL_DIM + 2 * Q38_GDN_HV) * 2
        nbytes_pf = ssm_rw_bytes + tok_io_pf + (2 * Q38_GDN_HV + Q38_GDN_V) * 2
        benches["gdn_prefill_recurrence_norm_t2048"] = bw(
            ms_pf,
            nbytes_pf,
            extra={"projected_48l_ms": round(ms_pf * Q38_NUM_GDN_LAYERS, 3)},
        )
    finally:
        for b in (b_cout, b_z, b_a, b_b, b_al, b_dt, b_onw, b_ssm, b_y):
            b.free()

    # -----------------------------------------------------------------------
    # Full-Model Qwen3.8-27B Projections (48 GDN + 16 GQA + 64 NVFP4 MLP + LM Head)
    # -----------------------------------------------------------------------
    # Per-layer FP8 projection row-equivalents (all with K=5120 or transpose 5120x6144):
    #   GDN layer (x48): in_proj_qkv [10240,5120] + in_proj_z [6144,5120] + out_proj [5120,6144] -> 22528 * 5120
    #   GQA layer (x16): q_proj [12288,5120] + k_proj [1024,5120] + v_proj [1024,5120] + o_proj [5120,6144] -> 20480 * 5120
    gdn_fp8_scale = (10240 + 6144 + 6144) / 10240.0  # 2.20
    gqa_fp8_scale = (12288 + 1024 + 1024 + 6144) / 12288.0  # 1.6667

    # M=1 (k=0 decode)
    dec_gdn_fp8_ms = Q38_NUM_GDN_LAYERS * benches["fp8_gemv_bf16_10240x5120_m1"]["median_ms"] * gdn_fp8_scale
    dec_gqa_fp8_ms = Q38_NUM_GQA_LAYERS * benches["fp8_gemv_bf16_12288x5120_m1"]["median_ms"] * gqa_fp8_scale
    dec_mlp_ms = Q38_NUM_LAYERS * (
        benches["nvfp4_gate_up_swiglu_17408x5120_m1"]["median_ms"]
        + benches["nvfp4_down_add_5120x17408_m1"]["median_ms"]
    )
    dec_gdn_rec_ms = Q38_NUM_GDN_LAYERS * benches["gdn_recurrence_norm_multi_m1"]["median_ms"]
    dec_lm_ms = benches["lm_head_fp8_argmax_248320x5120_m1"]["median_ms"]
    dec_total_ms = dec_gdn_fp8_ms + dec_gqa_fp8_ms + dec_mlp_ms + dec_gdn_rec_ms + dec_lm_ms
    dec_tok_s = 1000.0 / dec_total_ms if dec_total_ms > 0.0 else 0.0

    # M=8 (DFlash2 block-8 target verify)
    ver_gdn_fp8_ms = Q38_NUM_GDN_LAYERS * benches["fp8_gemv_bf16_10240x5120_m8"]["median_ms"] * gdn_fp8_scale
    ver_gqa_fp8_ms = Q38_NUM_GQA_LAYERS * benches["fp8_gemv_bf16_12288x5120_m8"]["median_ms"] * gqa_fp8_scale
    ver_mlp_ms = Q38_NUM_LAYERS * (
        benches["nvfp4_gate_up_swiglu_17408x5120_m8"]["median_ms"]
        + benches["nvfp4_down_add_5120x17408_m8"]["median_ms"]
    )
    ver_gdn_rec_ms = Q38_NUM_GDN_LAYERS * benches["gdn_recurrence_norm_multi_m8"]["median_ms"]
    ver_lm_ms = benches["lm_head_fp8_argmax_248320x5120_m8"]["median_ms"]
    ver_total_ms = ver_gdn_fp8_ms + ver_gqa_fp8_ms + ver_mlp_ms + ver_gdn_rec_ms + ver_lm_ms

    # M=2048 prefill projection
    pf_mlp_ms = Q38_NUM_LAYERS * (
        2.0 * benches["nvfp4_direct_hmma_prefill_2048x17408x5120"]["median_ms"]
        + benches["nvfp4_direct_hmma_prefill_2048x5120x17408"]["median_ms"]
    )
    total_fp8_weights = (
        Q38_NUM_GDN_LAYERS * (10240 + 6144 + 6144) * Q38_HIDDEN
        + Q38_NUM_GQA_LAYERS * (12288 + 1024 + 1024 + 6144) * Q38_HIDDEN
    )
    pf_fp8_deq_ms = benches["fp8_dequant_bf16_2d_12288x5120"]["median_ms"] * (total_fp8_weights / (12288.0 * Q38_HIDDEN))
    # Roofline floor for cuBLASLt BF16 GEMMs on dequantized FP8 projections at active peak
    pf_fp8_gemm_roofline_ms = (2.0 * pf_m * total_fp8_weights) / (peak_bf16_tflops * 1e12) * 1000.0
    pf_gdn_rec_ms = Q38_NUM_GDN_LAYERS * benches["gdn_prefill_recurrence_norm_t2048"]["median_ms"]
    pf_total_ms = pf_mlp_ms + pf_fp8_deq_ms + pf_fp8_gemm_roofline_ms + pf_gdn_rec_ms
    pf_tok_s = (pf_m * 1000.0 / pf_total_ms) if pf_total_ms > 0.0 else 0.0

    projections = {
        "decode_k0_m1": {
            "projected_ms_per_tok": round(dec_total_ms, 3),
            "projected_tok_s": round(dec_tok_s, 2),
            "breakdown_ms": {
                "gdn_fp8_proj_48l": round(dec_gdn_fp8_ms, 3),
                "gqa_fp8_proj_16l": round(dec_gqa_fp8_ms, 3),
                "nvfp4_mlp_64l": round(dec_mlp_ms, 3),
                "gdn_recurrence_48l": round(dec_gdn_rec_ms, 3),
                "lm_head_fp8": round(dec_lm_ms, 3),
            },
            "note": "Sum of measured dominant kernels; excludes minor RMSNorm/conv/RoPE/short-ctx GQA/in_proj_ab.",
        },
        "verify_m8": {
            "projected_verify_ms": round(ver_total_ms, 3),
            "ms_per_tok_at_8_accept": round(ver_total_ms / 8.0, 3),
            "tok_s_at_8_accept_target_only": round(8000.0 / ver_total_ms, 2) if ver_total_ms > 0.0 else 0.0,
            "breakdown_ms": {
                "gdn_fp8_proj_48l": round(ver_gdn_fp8_ms, 3),
                "gqa_fp8_proj_16l": round(ver_gqa_fp8_ms, 3),
                "nvfp4_mlp_64l": round(ver_mlp_ms, 3),
                "gdn_recurrence_48l": round(ver_gdn_rec_ms, 3),
                "lm_head_fp8": round(ver_lm_ms, 3),
            },
            "dflash2_lm_head_w4g32_m8_ms": benches["lm_head_w4g32_argmax_248320x5120_m8"]["median_ms"],
        },
        "prefill_m2048": {
            "chunk_tokens": pf_m,
            "projected_chunk_ms": round(pf_total_ms, 3),
            "projected_prefill_tok_s": round(pf_tok_s, 1),
            "breakdown_ms": {
                "nvfp4_direct_hmma_mlp_64l": round(pf_mlp_ms, 3),
                "fp8_dequant_64l": round(pf_fp8_deq_ms, 3),
                "fp8_cublas_bf16_gemm_166tf_floor": round(pf_fp8_gemm_roofline_ms, 3),
                "gdn_prefill_recurrence_48l": round(pf_gdn_rec_ms, 3),
            },
            "note": "Uses measured NVFP4 HMMA MLP + FP8 dequant + GDN prefill plus 166 TF floor for cuBLASLt FP8-dequant GEMMs; excludes 16L GQA prefill/norms.",
        },
    }
    return benches, projections


def run_gpu_verify_and_bench(
    kernels_dir: Path,
    *,
    device: int = 0,
    warmup: int = 10,
    reps: int = 30,
    peak_hbm_gb_s: float | None = None,
    peak_bf16_tflops: float | None = None,
) -> dict[str, Any]:
    drv = CudaDriver()
    _init_driver_bindings(drv)
    dev = ctypes.c_int()
    drv.check(drv.lib.cuDeviceGet(ctypes.byref(dev), device))
    sm_count = max(1, int(drv.device_attribute(dev.value, 16)))
    eff_hbm, eff_tf = resolve_roofline_peaks(sm_count, peak_hbm_gb_s, peak_bf16_tflops)
    name_buf = ctypes.create_string_buffer(256)
    drv.check(drv.lib.cuDeviceGetName(name_buf, 256, dev))
    gpu_name = name_buf.value.decode("utf-8", errors="replace")

    ctx = ctypes.c_void_p()
    drv.check(drv.lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))

    mods: list[ctypes.c_void_p] = []
    try:
        gemm_mod = drv.load_cubin((kernels_dir / GEMM_CUBIN).read_bytes())
        gdn_mod = drv.load_cubin((kernels_dir / GDN_ATTN_CUBIN).read_bytes())
        mods = [gemm_mod, gdn_mod]

        parity_checks = run_parity_suite(drv, gemm_mod, gdn_mod, sm_count=sm_count)
        all_pass = all(bool(v["pass"]) for v in parity_checks.values())
        benchmarks, projections = run_roofline_benchmarks(
            drv,
            gemm_mod,
            gdn_mod,
            sm_count=sm_count,
            peak_hbm_gb_s=eff_hbm,
            peak_bf16_tflops=eff_tf,
            warmup=warmup,
            reps=reps,
        )

        return {
            "device": device,
            "gpu_name": gpu_name,
            "sm_count": sm_count,
            "kernels_dir": str(kernels_dir),
            "roofline_peaks": {
                "hbm_gb_s": eff_hbm,
                "bf16_tflops": eff_tf,
            },
            "roofline_peaks_175w": {
                "hbm_gb_s": CMP170_PEAK_HBM_GB_S,
                "bf16_tflops": CMP170_PEAK_BF16_TFLOPS,
            },
            "timing": {"warmup": warmup, "reps": reps, "stat": "median_ms"},
            "all_pass": all_pass,
            "parity": parity_checks,
            "benchmarks": benchmarks,
            "projections": projections,
        }
    finally:
        if mods:
            drv.unload(mods)
        drv.lib.cuCtxDestroy_v2(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify Qwen3.8-27B SM80 CUDA kernels against NumPy reference and run SM80 roofline benchmarks"
    )
    ap.add_argument("--kernels", default=".local/qwen38-27b-kernels")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--peak-hbm-gbps", type=float, default=None, help="Override HBM2e peak GB/s ceiling (auto-selected by sm_count)")
    ap.add_argument("--peak-bf16-tflops", type=float, default=None, help="Override BF16 Tensor Core peak TFLOPS ceiling (auto-selected by sm_count)")
    ap.add_argument("--execute", action="store_true", help="Run live SM80 parity + roofline benchmarks (dry-run by default)")
    args = ap.parse_args(argv)
    if not args.execute:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "kernels": args.kernels,
                    "device": args.device,
                    "cubins": [GEMM_CUBIN, GDN_ATTN_CUBIN],
                    "timing": {"warmup": args.warmup, "reps": args.reps, "stat": "median_ms"},
                    "roofline_peaks_175w": {
                        "hbm_gb_s": CMP170_PEAK_HBM_GB_S,
                        "bf16_tflops": CMP170_PEAK_BF16_TFLOPS,
                    },
                    "roofline_peaks_a100_80gb": {
                        "hbm_gb_s": A100_80G_PEAK_HBM_GB_S,
                        "bf16_tflops": A100_80G_PEAK_BF16_TFLOPS,
                    },
                    "planned_parity_checks": list(PLANNED_PARITY_CHECKS),
                    "planned_benchmarks": list(PLANNED_BENCHMARKS),
                },
                indent=2,
            )
        )
        return 0
    report = run_gpu_verify_and_bench(
        Path(args.kernels),
        device=args.device,
        warmup=args.warmup,
        reps=args.reps,
        peak_hbm_gb_s=args.peak_hbm_gbps,
        peak_bf16_tflops=args.peak_bf16_tflops,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
