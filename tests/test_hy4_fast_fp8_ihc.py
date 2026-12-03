"""CPU contract, numerical, dry-run, and offline SM80 audit tests for hy4_fast_fp8_ihc."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kernels.hy4_fast_fp8_ihc import build as fast_build
from tools._cuda_test_common import f32_to_bf16_bits_np, f32_to_bf16_rn_np
from tools.build_hy4_kernels import audit as audit_pack
from tools.reference_layer0 import _FP8_E4M3

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "kernels" / "hy4_fast_fp8_ihc"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"


def _bf16_max_ulp_np(a_f32: np.ndarray, b_f32: np.ndarray) -> int:
    ab = f32_to_bf16_bits_np(a_f32).astype(np.int32)
    bb = f32_to_bf16_bits_np(b_f32).astype(np.int32)
    ao = np.where((ab & 0x8000) != 0, 0x8000 - (ab & 0x7FFF), 0x8000 + ab)
    bo = np.where((bb & 0x8000) != 0, 0x8000 - (bb & 0x7FFF), 0x8000 + bb)
    return int(np.abs(ao - bo).max())


def _sim_decode_fp8_scaled256_all256() -> np.ndarray:
    """Bit-exact Python model of the 9-op decode_fp8x4_scaled256 from fp8_decode.cuh."""
    out = np.empty(256, dtype=np.float32)
    for base in range(0, 256, 4):
        w = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24)
        m = w & 0x7F7F7F7F
        t = (m + 0x01010101) & 0xFFFFFFFF
        mt = m | (t & 0x80808080)
        hi = (w & 0x80808080) | ((mt >> 1) & 0x7F7F7F7F)
        lo = (w << 7) & 0x80808080
        for j in range(4):
            lo_b = (lo >> (8 * j)) & 0xFF
            hi_b = (hi >> (8 * j)) & 0xFF
            h16 = np.uint16((hi_b << 8) | lo_b)
            f_scaled = h16.view(np.float16).astype(np.float32)
            out[base + j] = np.float32(f_scaled * np.float32(256.0))
    return out


def _sim_decode_fp8x4_to_bf16x2_scaled256(w: int) -> tuple[int, int]:
    """Bit-exact Python model of decode_fp8x4_to_bf16x2_scaled256 from fp8_decode.cuh."""
    m = w & 0x7F7F7F7F
    t = (m + 0x01010101) & 0xFFFFFFFF
    mt = m | (t & 0x80808080)
    hi = (w & 0x80808080) | ((mt >> 1) & 0x7F7F7F7F)
    lo = (w << 7) & 0x80808080
    u32s = []
    for j in range(4):
        lo_b = (lo >> (8 * j)) & 0xFF
        hi_b = (hi >> (8 * j)) & 0xFF
        f32 = np.uint16((hi_b << 8) | lo_b).view(np.float16).astype(np.float32)
        u32s.append(int(f32.view(np.uint32)))
    # __byte_perm(f0, f1, 0x7632) packs top 16 bits of f0 (low) and f1 (high).
    bf01 = ((u32s[0] >> 16) & 0xFFFF) | (((u32s[1] >> 16) & 0xFFFF) << 16)
    bf23 = ((u32s[2] >> 16) & 0xFFFF) | (((u32s[3] >> 16) & 0xFFFF) << 16)
    return bf01, bf23


def _sim_decode_fp8x4_to_bf16x2_exact(w: int) -> tuple[int, int]:
    """Bit-exact Python model of decode_fp8x4_to_bf16x2_exact (HFMA2.BF16_V2 * 2^120)."""
    m = w & 0x7F7F7F7F
    nan = ((m + 0x01010101) & 0x80808080) & 0xFFFFFFFF
    s4 = (w >> 4) & 0x07070707
    hi0 = s4 | (w & 0x80808080)
    hi = (hi0 + ((nan >> 4) * 15)) & 0xFFFFFFFF
    lo = (w << 4) & 0xF0F0F0F0
    scale = np.float32(2.0**120)
    bf16_u16s = []
    for j in range(4):
        lo_b = (lo >> (8 * j)) & 0xFF
        hi_b = (hi >> (8 * j)) & 0xFF
        raw_u16 = (hi_b << 8) | lo_b
        raw_f32 = np.uint32(raw_u16 << 16).view(np.float32)
        prod_f32 = np.float32(raw_f32 * scale)
        if np.isnan(prod_f32):
            bf16_u16s.append(0x7FC0)
        else:
            bf16_u16s.append(int(f32_to_bf16_bits_np(np.array([prod_f32], dtype=np.float32))[0]))
    bf01 = bf16_u16s[0] | (bf16_u16s[1] << 16)
    bf23 = bf16_u16s[2] | (bf16_u16s[3] << 16)
    return bf01, bf23


def _bf16_u16_to_f32(u16: int) -> np.float32:
    return np.uint32((u16 & 0xFFFF) << 16).view(np.float32)


def _sim_mma_m16n8k16_bf16_warp(
    d_lanes: np.ndarray,
    a_lanes: np.ndarray,
    b_lanes: np.ndarray,
) -> None:
    """Exact PTX SM80 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 warp model.

    Inputs per lane (0..31), group = lane >> 2 (0..7), t = lane & 3 (0..3):
      - a_lanes[lane, 0..3]: uint32 packed BF16x2
          a0 = A[group,   2*t..2*t+1],   a1 = A[group+8, 2*t..2*t+1]
          a2 = A[group,   2*t+8..2*t+9], a3 = A[group+8, 2*t+8..2*t+9]
      - b_lanes[lane, 0..1]: uint32 packed BF16x2 (B is 16x8 col-major == B^T 8x16 row-major)
          b0 = B^T[group, 2*t..2*t+1],   b1 = B^T[group, 2*t+8..2*t+9]
      - d_lanes[lane, 0..3]: float32 accumulators (updated in place)
          d0 = D[group,   2*t],          d1 = D[group,   2*t+1]
          d2 = D[group+8, 2*t],          d3 = D[group+8, 2*t+1]
    """
    A = np.zeros((16, 16), dtype=np.float32)
    Bt = np.zeros((8, 16), dtype=np.float32)
    for lane in range(32):
        group = lane >> 2
        t = lane & 3
        a0, a1, a2, a3 = (int(a_lanes[lane, i]) for i in range(4))
        b0, b1 = int(b_lanes[lane, 0]), int(b_lanes[lane, 1])
        A[group, 2 * t] = _bf16_u16_to_f32(a0 & 0xFFFF)
        A[group, 2 * t + 1] = _bf16_u16_to_f32(a0 >> 16)
        A[group + 8, 2 * t] = _bf16_u16_to_f32(a1 & 0xFFFF)
        A[group + 8, 2 * t + 1] = _bf16_u16_to_f32(a1 >> 16)
        A[group, 2 * t + 8] = _bf16_u16_to_f32(a2 & 0xFFFF)
        A[group, 2 * t + 9] = _bf16_u16_to_f32(a2 >> 16)
        A[group + 8, 2 * t + 8] = _bf16_u16_to_f32(a3 & 0xFFFF)
        A[group + 8, 2 * t + 9] = _bf16_u16_to_f32(a3 >> 16)
        Bt[group, 2 * t] = _bf16_u16_to_f32(b0 & 0xFFFF)
        Bt[group, 2 * t + 1] = _bf16_u16_to_f32(b0 >> 16)
        Bt[group, 2 * t + 8] = _bf16_u16_to_f32(b1 & 0xFFFF)
        Bt[group, 2 * t + 9] = _bf16_u16_to_f32(b1 >> 16)

    prod = (A @ Bt.T).astype(np.float32)
    for lane in range(32):
        group = lane >> 2
        t = lane & 3
        d_lanes[lane, 0] = np.float32(d_lanes[lane, 0] + prod[group, 2 * t])
        d_lanes[lane, 1] = np.float32(d_lanes[lane, 1] + prod[group, 2 * t + 1])
        d_lanes[lane, 2] = np.float32(d_lanes[lane, 2] + prod[group + 8, 2 * t])
        d_lanes[lane, 3] = np.float32(d_lanes[lane, 3] + prod[group + 8, 2 * t + 1])


def _sim_hy4_fp8_gemm_m8_tc_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thread/lane/smem simulation of hy4_fp8_gemm_m8_tc_fast."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    scale_k = (k + 127) // 128
    k_blocks = k >> 7

    # Reinterpret X rows as uint4 = (k//8, 4) uint32 packed BF16x2.
    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 63) // 64
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 64
            scale_row = cta_n >> 7
            sx = np.zeros((2, 8, 17, 4), dtype=np.uint32)

            # Prologue load of k_blk = 0 into sx[0]
            if k_blocks > 0:
                for tid in range(128):
                    x_row = tid >> 4
                    x_vec = tid & 15
                    if x_row < m_tile:
                        sx[0, x_row, x_vec] = x_u32[m_base + x_row, x_vec]
                    else:
                        sx[0, x_row, x_vec] = 0

            # Per-warp total_acc[warp, lane, 4]
            total_acc = np.zeros((4, 32, 4), dtype=np.float32)

            for k_blk in range(k_blocks):
                buf = k_blk & 1
                blk_scale = np.float32(scale_inv[scale_row, k_blk] * np.float32(256.0))

                for warp in range(4):
                    warp_n = cta_n + warp * 16
                    blk_acc = np.zeros((32, 4), dtype=np.float32)

                    for half in range(2):
                        q0_half = np.zeros((32, 4), dtype=np.uint32)
                        q1_half = np.zeros((32, 4), dtype=np.uint32)
                        b0_half = np.zeros((32, 4), dtype=np.uint32)
                        b1_half = np.zeros((32, 4), dtype=np.uint32)
                        for lane in range(32):
                            group = lane >> 2
                            t = lane & 3
                            w_row0 = warp_n + group
                            w_row1 = w_row0 + 8
                            qvec_idx = k_blk * 8 + half * 4 + t
                            if w_row0 < n:
                                q0_half[lane] = q_u32[w_row0, qvec_idx]
                            if w_row1 < n:
                                q1_half[lane] = q_u32[w_row1, qvec_idx]
                            b0_half[lane] = sx[buf, group, half * 8 + 2 * t]
                            b1_half[lane] = sx[buf, group, half * 8 + 2 * t + 1]

                        # Pair (0, 1) from (.x, .z) and pair (2, 3) from (.y, .w)
                        for q_lo_idx, q_hi_idx, b_idx0, b_idx1 in ((0, 2, 0, 1), (1, 3, 2, 3)):
                            a_step0 = np.zeros((32, 4), dtype=np.uint32)
                            a_step1 = np.zeros((32, 4), dtype=np.uint32)
                            b_step0 = np.zeros((32, 2), dtype=np.uint32)
                            b_step1 = np.zeros((32, 2), dtype=np.uint32)
                            for lane in range(32):
                                a0_0, a0_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q0_half[lane, q_lo_idx]))
                                a1_0, a1_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q1_half[lane, q_lo_idx]))
                                a2_0, a2_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q0_half[lane, q_hi_idx]))
                                a3_0, a3_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q1_half[lane, q_hi_idx]))
                                a_step0[lane] = [a0_0, a1_0, a2_0, a3_0]
                                a_step1[lane] = [a0_1, a1_1, a2_1, a3_1]
                                b_step0[lane] = [b0_half[lane, b_idx0], b1_half[lane, b_idx0]]
                                b_step1[lane] = [b0_half[lane, b_idx1], b1_half[lane, b_idx1]]
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step0, b_step0)
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step1, b_step1)

                    total_acc[warp] = (total_acc[warp] + blk_acc * blk_scale).astype(np.float32)

                if k_blk + 1 < k_blocks:
                    for tid in range(128):
                        x_row = tid >> 4
                        x_vec = tid & 15
                        if x_row < m_tile:
                            sx[buf ^ 1, x_row, x_vec] = x_u32[m_base + x_row, (k_blk + 1) * 16 + x_vec]
                        else:
                            sx[buf ^ 1, x_row, x_vec] = 0

            # Epilogue
            for warp in range(4):
                warp_n = cta_n + warp * 16
                for lane in range(32):
                    group = lane >> 2
                    t = lane & 3
                    w_row0 = warp_n + group
                    w_row1 = w_row0 + 8
                    out_m0 = m_base + 2 * t
                    out_m1 = out_m0 + 1
                    if w_row0 < n:
                        if out_m0 < m:
                            v = total_acc[warp, lane, 0]
                            y_f32[out_m0, w_row0] = v
                            y_bf16[out_m0, w_row0] = f32_to_bf16_bits_np(np.array([v], dtype=np.float32))[0]
                        if out_m1 < m:
                            v = total_acc[warp, lane, 1]
                            y_f32[out_m1, w_row0] = v
                            y_bf16[out_m1, w_row0] = f32_to_bf16_bits_np(np.array([v], dtype=np.float32))[0]
                    if w_row1 < n:
                        if out_m0 < m:
                            v = total_acc[warp, lane, 2]
                            y_f32[out_m0, w_row1] = v
                            y_bf16[out_m0, w_row1] = f32_to_bf16_bits_np(np.array([v], dtype=np.float32))[0]
                        if out_m1 < m:
                            v = total_acc[warp, lane, 3]
                            y_f32[out_m1, w_row1] = v
                            y_bf16[out_m1, w_row1] = f32_to_bf16_bits_np(np.array([v], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_hy4_fp8_gemm_m8_tc_sk4_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thread/lane/warp-smem simulation of hy4_fp8_gemm_m8_tc_sk4_fast."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    k_blocks = k >> 7

    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 15) // 16
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 16
            scale_row = cta_n >> 7
            # Private per-warp smem slice sx[warp][8][17] uint4 (aliased with red[warp][32] float4).
            sx = np.zeros((4, 8, 17, 4), dtype=np.uint32)
            total_acc = np.zeros((4, 32, 4), dtype=np.float32)

            for warp in range(4):
                for k_blk in range(warp, k_blocks, 4):
                    blk_scale = np.float32(scale_inv[scale_row, k_blk] * np.float32(256.0))

                    # Warp-local load of 8x16 uint4 X tile into sx[warp] (4 uint4s/lane).
                    for lane in range(32):
                        x_row_in_pair = lane >> 4
                        x_vec = lane & 15
                        for r_off in (0, 2, 4, 6):
                            xr = r_off + x_row_in_pair
                            if xr < m_tile:
                                sx[warp, xr, x_vec] = x_u32[m_base + xr, k_blk * 16 + x_vec]
                            else:
                                sx[warp, xr, x_vec] = 0

                    blk_acc = np.zeros((32, 4), dtype=np.float32)
                    for half in range(2):
                        q0_half = np.zeros((32, 4), dtype=np.uint32)
                        q1_half = np.zeros((32, 4), dtype=np.uint32)
                        b0_half = np.zeros((32, 4), dtype=np.uint32)
                        b1_half = np.zeros((32, 4), dtype=np.uint32)
                        for lane in range(32):
                            group = lane >> 2
                            t = lane & 3
                            w_row0 = cta_n + group
                            w_row1 = w_row0 + 8
                            qvec_idx = k_blk * 8 + half * 4 + t
                            if w_row0 < n:
                                q0_half[lane] = q_u32[w_row0, qvec_idx]
                            if w_row1 < n:
                                q1_half[lane] = q_u32[w_row1, qvec_idx]
                            b0_half[lane] = sx[warp, group, half * 8 + 2 * t]
                            b1_half[lane] = sx[warp, group, half * 8 + 2 * t + 1]

                        for q_lo_idx, q_hi_idx, b_idx0, b_idx1 in ((0, 2, 0, 1), (1, 3, 2, 3)):
                            a_step0 = np.zeros((32, 4), dtype=np.uint32)
                            a_step1 = np.zeros((32, 4), dtype=np.uint32)
                            b_step0 = np.zeros((32, 2), dtype=np.uint32)
                            b_step1 = np.zeros((32, 2), dtype=np.uint32)
                            for lane in range(32):
                                a0_0, a0_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q0_half[lane, q_lo_idx]))
                                a1_0, a1_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q1_half[lane, q_lo_idx]))
                                a2_0, a2_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q0_half[lane, q_hi_idx]))
                                a3_0, a3_1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q1_half[lane, q_hi_idx]))
                                a_step0[lane] = [a0_0, a1_0, a2_0, a3_0]
                                a_step1[lane] = [a0_1, a1_1, a2_1, a3_1]
                                b_step0[lane] = [b0_half[lane, b_idx0], b1_half[lane, b_idx0]]
                                b_step1[lane] = [b0_half[lane, b_idx1], b1_half[lane, b_idx1]]
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step0, b_step0)
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step1, b_step1)

                    total_acc[warp] = (total_acc[warp] + blk_acc * blk_scale).astype(np.float32)

            # Single CTA reduction: warps 1..3 store into wsmem[warp].red[lane], warp 0 reduces.
            red = np.zeros((4, 32, 4), dtype=np.float32)
            for warp in (1, 2, 3):
                red[warp] = total_acc[warp]

            for lane in range(32):
                group = lane >> 2
                t = lane & 3
                w_row0 = cta_n + group
                w_row1 = w_row0 + 8
                out_m0 = m_base + 2 * t
                out_m1 = out_m0 + 1
                s = (total_acc[0, lane] + red[1, lane]) + (red[2, lane] + red[3, lane])
                if w_row0 < n:
                    if out_m0 < m:
                        y_f32[out_m0, w_row0] = s[0]
                        y_bf16[out_m0, w_row0] = f32_to_bf16_bits_np(np.array([s[0]], dtype=np.float32))[0]
                    if out_m1 < m:
                        y_f32[out_m1, w_row0] = s[1]
                        y_bf16[out_m1, w_row0] = f32_to_bf16_bits_np(np.array([s[1]], dtype=np.float32))[0]
                if w_row1 < n:
                    if out_m0 < m:
                        y_f32[out_m0, w_row1] = s[2]
                        y_bf16[out_m0, w_row1] = f32_to_bf16_bits_np(np.array([s[2]], dtype=np.float32))[0]
                    if out_m1 < m:
                        y_f32[out_m1, w_row1] = s[3]
                        y_bf16[out_m1, w_row1] = f32_to_bf16_bits_np(np.array([s[3]], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_tc_v2_half_block_mma_warp(
    blk_acc: np.ndarray,
    q_half: np.ndarray,
    x0_half: np.ndarray,
    x1_half: np.ndarray,
) -> None:
    """Exact warp-level model of tc_v2_half_block_mma (4 x HMMA.16816 with A=X[8M], B^T=W[8N])."""
    steps = (
        (0, x0_half, 0, 1),
        (1, x0_half, 2, 3),
        (2, x1_half, 0, 1),
        (3, x1_half, 2, 3),
    )
    for q_idx, x_src, x_a0, x_a2 in steps:
        a_step = np.zeros((32, 4), dtype=np.uint32)
        b_step = np.zeros((32, 2), dtype=np.uint32)
        for lane in range(32):
            b0, b1 = _sim_decode_fp8x4_to_bf16x2_scaled256(int(q_half[lane, q_idx]))
            a_step[lane] = [x_src[lane, x_a0], 0, x_src[lane, x_a2], 0]
            b_step[lane] = [b0, b1]
        _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step, b_step)


def _sim_hy4_fp8_gemm_m8_tc_v2_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thread/lane simulation of hy4_fp8_gemm_m8_tc_v2_fast (grid=(cdiv(N,32), cdiv(M,8), 1))."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    k_blocks = k >> 7

    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 31) // 32
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 32
            scale_row = cta_n >> 7

            for warp in range(4):
                warp_n = cta_n + warp * 8
                total_acc = np.zeros((32, 2), dtype=np.float32)

                for k_blk in range(k_blocks):
                    blk_scale = np.float32(scale_inv[scale_row, k_blk] * np.float32(256.0))
                    blk_acc = np.zeros((32, 4), dtype=np.float32)

                    for half in range(2):
                        q_half = np.zeros((32, 4), dtype=np.uint32)
                        x0_half = np.zeros((32, 4), dtype=np.uint32)
                        x1_half = np.zeros((32, 4), dtype=np.uint32)
                        for lane in range(32):
                            group = lane >> 2
                            t = lane & 3
                            w_row = warp_n + group
                            if w_row < n:
                                q_half[lane] = q_u32[w_row, k_blk * 8 + half * 4 + t]
                            if group < m_tile:
                                x_off = k_blk * 16 + half * 8 + 2 * t
                                x0_half[lane] = x_u32[m_base + group, x_off]
                                x1_half[lane] = x_u32[m_base + group, x_off + 1]
                        _sim_tc_v2_half_block_mma_warp(blk_acc, q_half, x0_half, x1_half)

                    total_acc = (total_acc + blk_acc[:, :2] * blk_scale).astype(np.float32)

                for lane in range(32):
                    group = lane >> 2
                    t = lane & 3
                    if group < m_tile:
                        out_m = m_base + group
                        out_n0 = warp_n + 2 * t
                        out_n1 = out_n0 + 1
                        if out_n0 < n:
                            v0 = total_acc[lane, 0]
                            y_f32[out_m, out_n0] = v0
                            y_bf16[out_m, out_n0] = f32_to_bf16_bits_np(np.array([v0], dtype=np.float32))[0]
                        if out_n1 < n:
                            v1 = total_acc[lane, 1]
                            y_f32[out_m, out_n1] = v1
                            y_bf16[out_m, out_n1] = f32_to_bf16_bits_np(np.array([v1], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_hy4_fp8_gemm_m8_tc_sk_v2_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thread/lane simulation of hy4_fp8_gemm_m8_tc_sk_v2_fast (grid=(cdiv(N,8), cdiv(M,8), 1))."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    k_blocks = k >> 7

    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 7) // 8
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 8
            scale_row = cta_n >> 7
            total_acc = np.zeros((4, 32, 2), dtype=np.float32)

            for warp in range(4):
                for k_blk in range(warp, k_blocks, 4):
                    blk_scale = np.float32(scale_inv[scale_row, k_blk] * np.float32(256.0))
                    blk_acc = np.zeros((32, 4), dtype=np.float32)

                    for half in range(2):
                        q_half = np.zeros((32, 4), dtype=np.uint32)
                        x0_half = np.zeros((32, 4), dtype=np.uint32)
                        x1_half = np.zeros((32, 4), dtype=np.uint32)
                        for lane in range(32):
                            group = lane >> 2
                            t = lane & 3
                            w_row = cta_n + group
                            if w_row < n:
                                q_half[lane] = q_u32[w_row, k_blk * 8 + half * 4 + t]
                            if group < m_tile:
                                x_off = k_blk * 16 + half * 8 + 2 * t
                                x0_half[lane] = x_u32[m_base + group, x_off]
                                x1_half[lane] = x_u32[m_base + group, x_off + 1]
                        _sim_tc_v2_half_block_mma_warp(blk_acc, q_half, x0_half, x1_half)

                    total_acc[warp] = (total_acc[warp] + blk_acc[:, :2] * blk_scale).astype(np.float32)

            for lane in range(32):
                group = lane >> 2
                t = lane & 3
                if group < m_tile:
                    s = (total_acc[0, lane] + total_acc[1, lane]) + (total_acc[2, lane] + total_acc[3, lane])
                    out_m = m_base + group
                    out_n0 = cta_n + 2 * t
                    out_n1 = out_n0 + 1
                    if out_n0 < n:
                        y_f32[out_m, out_n0] = s[0]
                        y_bf16[out_m, out_n0] = f32_to_bf16_bits_np(np.array([s[0]], dtype=np.float32))[0]
                    if out_n1 < n:
                        y_f32[out_m, out_n1] = s[1]
                        y_bf16[out_m, out_n1] = f32_to_bf16_bits_np(np.array([s[1]], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_hy4_fp8_gemm_m8_tc_v3_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thread/lane/XOR-1 smem simulation of hy4_fp8_gemm_m8_tc_v3_fast (grid=(cdiv(N,32), cdiv(M,8), 1))."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    k_blocks = k >> 7
    k_pairs = (k_blocks + 1) >> 1

    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 31) // 32
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 32
            scale_row = cta_n >> 7
            sx = np.zeros((2, 2, 8, 16, 4), dtype=np.uint32)
            total_acc = np.zeros((2, 2, 32, 4), dtype=np.float32)  # [wn, kw, lane, 4]

            for step in range(k_pairs):
                cur = step & 1
                for tid in range(128):
                    x_row = tid >> 4
                    x_vec = tid & 15
                    x_sw = x_vec ^ (x_row & 1)
                    if x_row < m_tile:
                        sx[cur, 0, x_row, x_sw] = x_u32[m_base + x_row, (step * 2) * 16 + x_vec]
                        if step * 2 + 1 < k_blocks:
                            sx[cur, 1, x_row, x_sw] = x_u32[m_base + x_row, (step * 2 + 1) * 16 + x_vec]
                        else:
                            sx[cur, 1, x_row, x_sw] = 0
                    else:
                        sx[cur, 0, x_row, x_sw] = 0
                        sx[cur, 1, x_row, x_sw] = 0

                for wn in range(2):
                    warp_n = cta_n + wn * 16
                    for kw in range(2):
                        my_k_blk = step * 2 + kw
                        if my_k_blk >= k_blocks:
                            continue
                        blk_scale = np.float32(scale_inv[scale_row, my_k_blk])
                        blk_acc = np.zeros((32, 4), dtype=np.float32)
                        for half in range(2):
                            q0_half = np.zeros((32, 4), dtype=np.uint32)
                            q1_half = np.zeros((32, 4), dtype=np.uint32)
                            b0_half = np.zeros((32, 4), dtype=np.uint32)
                            b1_half = np.zeros((32, 4), dtype=np.uint32)
                            for lane in range(32):
                                group = lane >> 2
                                t = lane & 3
                                w_row0 = warp_n + group
                                w_row1 = w_row0 + 8
                                qvec_idx = my_k_blk * 8 + half * 4 + t
                                if w_row0 < n:
                                    q0_half[lane] = q_u32[w_row0, qvec_idx]
                                if w_row1 < n:
                                    q1_half[lane] = q_u32[w_row1, qvec_idx]
                                g_par = group & 1
                                b0_half[lane] = sx[cur, kw, group, (half * 8 + 2 * t) ^ g_par]
                                b1_half[lane] = sx[cur, kw, group, (half * 8 + 2 * t + 1) ^ g_par]

                            for q_lo_idx, q_hi_idx, b_idx0, b_idx1 in ((0, 2, 0, 1), (1, 3, 2, 3)):
                                a_step0 = np.zeros((32, 4), dtype=np.uint32)
                                a_step1 = np.zeros((32, 4), dtype=np.uint32)
                                b_step0 = np.zeros((32, 2), dtype=np.uint32)
                                b_step1 = np.zeros((32, 2), dtype=np.uint32)
                                for lane in range(32):
                                    a0_0, a0_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q0_half[lane, q_lo_idx]))
                                    a1_0, a1_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q1_half[lane, q_lo_idx]))
                                    a2_0, a2_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q0_half[lane, q_hi_idx]))
                                    a3_0, a3_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q1_half[lane, q_hi_idx]))
                                    a_step0[lane] = [a0_0, a1_0, a2_0, a3_0]
                                    a_step1[lane] = [a0_1, a1_1, a2_1, a3_1]
                                    b_step0[lane] = [b0_half[lane, b_idx0], b1_half[lane, b_idx0]]
                                    b_step1[lane] = [b0_half[lane, b_idx1], b1_half[lane, b_idx1]]
                                _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step0, b_step0)
                                _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step1, b_step1)

                        total_acc[wn, kw] = (total_acc[wn, kw] + blk_acc * blk_scale).astype(np.float32)

            for wn in range(2):
                warp_n = cta_n + wn * 16
                for lane in range(32):
                    group = lane >> 2
                    t = lane & 3
                    w_row0 = warp_n + group
                    w_row1 = w_row0 + 8
                    out_m0 = m_base + 2 * t
                    out_m1 = out_m0 + 1
                    s = (total_acc[wn, 0, lane] + total_acc[wn, 1, lane]).astype(np.float32)
                    if w_row0 < n:
                        if out_m0 < m:
                            y_f32[out_m0, w_row0] = s[0]
                            y_bf16[out_m0, w_row0] = f32_to_bf16_bits_np(np.array([s[0]], dtype=np.float32))[0]
                        if out_m1 < m:
                            y_f32[out_m1, w_row0] = s[1]
                            y_bf16[out_m1, w_row0] = f32_to_bf16_bits_np(np.array([s[1]], dtype=np.float32))[0]
                    if w_row1 < n:
                        if out_m0 < m:
                            y_f32[out_m0, w_row1] = s[2]
                            y_bf16[out_m0, w_row1] = f32_to_bf16_bits_np(np.array([s[2]], dtype=np.float32))[0]
                        if out_m1 < m:
                            y_f32[out_m1, w_row1] = s[3]
                            y_bf16[out_m1, w_row1] = f32_to_bf16_bits_np(np.array([s[3]], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_hy4_fp8_gemm_m8_tc_sk_v3_fast(
    x_bf_u16: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 8-warp XOR-1 smem simulation of hy4_fp8_gemm_m8_tc_sk_v3_fast (grid=(cdiv(N,16), cdiv(M,8), 1))."""
    m, k = x_bf_u16.shape
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    k_blocks = k >> 7

    x_u32 = x_bf_u16.view(np.uint32).reshape(m, k // 8, 4)
    q_u32 = q_u8.view(np.uint32).reshape(n, k // 16, 4)

    y_f32 = np.zeros((m, n), dtype=np.float32)
    y_bf16 = np.zeros((m, n), dtype=np.uint16)

    grid_x = (n + 15) // 16
    grid_y = (m + 7) // 8

    for by in range(grid_y):
        m_base = by * 8
        m_tile = min(8, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 16
            scale_row = cta_n >> 7
            sx = np.zeros((8, 8, 16, 4), dtype=np.uint32)
            total_acc = np.zeros((8, 32, 4), dtype=np.float32)

            for warp in range(8):
                for k_blk in range(warp, k_blocks, 8):
                    blk_scale = np.float32(scale_inv[scale_row, k_blk])
                    for lane in range(32):
                        x_row_in_pair = lane >> 4
                        x_vec = lane & 15
                        x_sw = x_vec ^ x_row_in_pair
                        for r_off in (0, 2, 4, 6):
                            xr = r_off + x_row_in_pair
                            if xr < m_tile:
                                sx[warp, xr, x_sw] = x_u32[m_base + xr, k_blk * 16 + x_vec]
                            else:
                                sx[warp, xr, x_sw] = 0

                    blk_acc = np.zeros((32, 4), dtype=np.float32)
                    for half in range(2):
                        q0_half = np.zeros((32, 4), dtype=np.uint32)
                        q1_half = np.zeros((32, 4), dtype=np.uint32)
                        b0_half = np.zeros((32, 4), dtype=np.uint32)
                        b1_half = np.zeros((32, 4), dtype=np.uint32)
                        for lane in range(32):
                            group = lane >> 2
                            t = lane & 3
                            w_row0 = cta_n + group
                            w_row1 = w_row0 + 8
                            qvec_idx = k_blk * 8 + half * 4 + t
                            if w_row0 < n:
                                q0_half[lane] = q_u32[w_row0, qvec_idx]
                            if w_row1 < n:
                                q1_half[lane] = q_u32[w_row1, qvec_idx]
                            g_par = group & 1
                            b0_half[lane] = sx[warp, group, (half * 8 + 2 * t) ^ g_par]
                            b1_half[lane] = sx[warp, group, (half * 8 + 2 * t + 1) ^ g_par]

                        for q_lo_idx, q_hi_idx, b_idx0, b_idx1 in ((0, 2, 0, 1), (1, 3, 2, 3)):
                            a_step0 = np.zeros((32, 4), dtype=np.uint32)
                            a_step1 = np.zeros((32, 4), dtype=np.uint32)
                            b_step0 = np.zeros((32, 2), dtype=np.uint32)
                            b_step1 = np.zeros((32, 2), dtype=np.uint32)
                            for lane in range(32):
                                a0_0, a0_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q0_half[lane, q_lo_idx]))
                                a1_0, a1_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q1_half[lane, q_lo_idx]))
                                a2_0, a2_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q0_half[lane, q_hi_idx]))
                                a3_0, a3_1 = _sim_decode_fp8x4_to_bf16x2_exact(int(q1_half[lane, q_hi_idx]))
                                a_step0[lane] = [a0_0, a1_0, a2_0, a3_0]
                                a_step1[lane] = [a0_1, a1_1, a2_1, a3_1]
                                b_step0[lane] = [b0_half[lane, b_idx0], b1_half[lane, b_idx0]]
                                b_step1[lane] = [b0_half[lane, b_idx1], b1_half[lane, b_idx1]]
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step0, b_step0)
                            _sim_mma_m16n8k16_bf16_warp(blk_acc, a_step1, b_step1)

                    total_acc[warp] = (total_acc[warp] + blk_acc * blk_scale).astype(np.float32)

            for lane in range(32):
                group = lane >> 2
                t = lane & 3
                w_row0 = cta_n + group
                w_row1 = w_row0 + 8
                out_m0 = m_base + 2 * t
                out_m1 = out_m0 + 1
                s = (
                    ((total_acc[0, lane] + total_acc[1, lane]) + (total_acc[2, lane] + total_acc[3, lane]))
                    + ((total_acc[4, lane] + total_acc[5, lane]) + (total_acc[6, lane] + total_acc[7, lane]))
                ).astype(np.float32)
                if w_row0 < n:
                    if out_m0 < m:
                        y_f32[out_m0, w_row0] = s[0]
                        y_bf16[out_m0, w_row0] = f32_to_bf16_bits_np(np.array([s[0]], dtype=np.float32))[0]
                    if out_m1 < m:
                        y_f32[out_m1, w_row0] = s[1]
                        y_bf16[out_m1, w_row0] = f32_to_bf16_bits_np(np.array([s[1]], dtype=np.float32))[0]
                if w_row1 < n:
                    if out_m0 < m:
                        y_f32[out_m0, w_row1] = s[2]
                        y_bf16[out_m0, w_row1] = f32_to_bf16_bits_np(np.array([s[2]], dtype=np.float32))[0]
                    if out_m1 < m:
                        y_f32[out_m1, w_row1] = s[3]
                        y_bf16[out_m1, w_row1] = f32_to_bf16_bits_np(np.array([s[3]], dtype=np.float32))[0]

    return y_f32, y_bf16


def _sim_hy4_add_bias_strided_bf16(
    src_bf_u16: np.ndarray,
    bias_bf_u16: np.ndarray,
    dst_bf_u16: np.ndarray,
    rows: int,
    width: int,
    dst_stride: int,
    aligned_ptrs: bool = True,
) -> np.ndarray:
    """Exact CTA/thread simulation of hy4_add_bias_strided_bf16 (vectorized + scalar paths)."""
    out = dst_bf_u16.copy()
    grid_x = (width + 1023) // 1024
    vec_ok = (width % 8 == 0) and (dst_stride % 8 == 0) and aligned_ptrs

    for by in range(rows):
        for bx in range(grid_x):
            tile_base = bx * 1024
            if tile_base >= width:
                continue
            if vec_ok:
                for tid in range(128):
                    col = tile_base + tid * 8
                    if col < width:
                        s = (src_bf_u16[by, col : col + 8].astype(np.uint32) << 16).view(np.float32)
                        b = (bias_bf_u16[col : col + 8].astype(np.uint32) << 16).view(np.float32)
                        out[by, col : col + 8] = f32_to_bf16_bits_np((s + b).astype(np.float32))
            else:
                tile_end = min(width, tile_base + 1024)
                for tid in range(128):
                    for col in range(tile_base + tid, tile_end, 128):
                        s = np.uint32(int(src_bf_u16[by, col]) << 16).view(np.float32)
                        b = np.uint32(int(bias_bf_u16[col]) << 16).view(np.float32)
                        out[by, col] = f32_to_bf16_bits_np(np.array([s + b], dtype=np.float32))[0]
    return out


def _u16_to_f32_np(x_u16: np.ndarray) -> np.ndarray:
    return (x_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _collapse_4streams_bf16_bits(s_row_f32: np.ndarray, pre_w: np.ndarray) -> np.ndarray:
    """Exact collapse_pair rounding: sequential FP32 mul+add across 4 streams, then BF16 RN."""
    acc = (np.float32(pre_w[0]) * s_row_f32[0]).astype(np.float32)
    acc = (acc + (np.float32(pre_w[1]) * s_row_f32[1]).astype(np.float32)).astype(np.float32)
    acc = (acc + (np.float32(pre_w[2]) * s_row_f32[2]).astype(np.float32)).astype(np.float32)
    acc = (acc + (np.float32(pre_w[3]) * s_row_f32[3]).astype(np.float32)).astype(np.float32)
    return f32_to_bf16_bits_np(acc)


def _rmsnorm_vec_apply_bf16_bits(x_u16: np.ndarray, w_u16: np.ndarray, inv: np.float32) -> np.ndarray:
    """Exact rmsnorm_uint4 rounding: bf16(bf16(x * inv) * w)."""
    xf = _u16_to_f32_np(x_u16)
    wf = _u16_to_f32_np(w_u16)
    normed = f32_to_bf16_rn_np((xf * np.float32(inv)).astype(np.float32))
    return f32_to_bf16_bits_np((normed * wf).astype(np.float32))


def _sim_hy4_ihc_rmsnorm_fast_3072(x_u16: np.ndarray, weight_u16: np.ndarray) -> np.ndarray:
    """Exact 4-warp (128-thread, 3 uint4/thread) simulation of hy4_ihc_rmsnorm_fast(width=3072)."""
    rows, width = x_u16.shape
    assert width == 3072
    norm_eps = np.float32(1e-5)
    out = np.empty((rows, width), dtype=np.uint16)
    for r in range(rows):
        xf = _u16_to_f32_np(x_u16[r])
        # 128 threads, each holds chunks at tid*8, tid*8+1024, tid*8+2048.
        chunks = xf.reshape(3, 128, 8)
        per_vec_ss = (chunks * chunks).sum(axis=-1, dtype=np.float32)  # (3, 128)
        per_thread_ss = ((per_vec_ss[0] + per_vec_ss[1]) + per_vec_ss[2]).astype(np.float32)
        warp_ss = per_thread_ss.reshape(4, 32).sum(axis=-1, dtype=np.float32)
        total_ss = np.float32(warp_ss.sum(dtype=np.float32))
        inv = np.float32(1.0) / np.sqrt(
            np.float32(total_ss / np.float32(3072.0)) + norm_eps
        ).astype(np.float32)
        out[r] = _rmsnorm_vec_apply_bf16_bits(x_u16[r], weight_u16, inv)
    return out


def _sim_hy4_ihc_pre_unfused_3stage(
    streams_u16: np.ndarray,
    fn_f32: np.ndarray,
    base_f32: np.ndarray,
    scale_f32: np.ndarray,
    norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-kernel simulation: hy4_ihc_pre_dots_fast + hy4_ihc_pre_fast + hy4_ihc_rmsnorm_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    width = streams * hidden
    splits = 8
    norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

    x_f32 = _u16_to_f32_np(streams_u16.reshape(rows, width))
    # Stage 1: 8 K-splits of 1536 elems each.
    x_s = x_f32.reshape(rows, splits, width // splits)
    fn_s = fn_f32.reshape(2 * streams, splits, width // splits)
    dot_partials = np.einsum("msk,gsk->mgs", x_s, fn_s, dtype=np.float32)
    ss_partials = (x_s * x_s).sum(axis=-1, dtype=np.float32)

    # Stage 2: reduce 8 splits, compute pre/post gates, collapse to BF16.
    dots = dot_partials.sum(axis=-1, dtype=np.float32)
    ss = ss_partials.sum(axis=-1, dtype=np.float32)
    inv = (np.float32(1.0) / np.sqrt((ss / np.float32(width)).astype(np.float32) + norm_eps)).astype(np.float32)

    post = np.empty((rows, streams), dtype=np.float32)
    collapsed = np.empty((rows, hidden), dtype=np.uint16)
    for r in range(rows):
        pre_w = np.empty(streams, dtype=np.float32)
        for h in range(streams):
            logit_pre = np.float32(np.float32(dots[r, h] * inv[r]) * scale_f32[0] + base_f32[h])
            sig_pre = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit_pre)))
            pre_w[h] = np.float32(sig_pre + hc_eps)

            logit_post = np.float32(np.float32(dots[r, streams + h] * inv[r]) * scale_f32[1] + base_f32[streams + h])
            sig_post = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit_post)))
            post[r, h] = np.float32(np.float32(2.0) * sig_post + hc_eps)
        collapsed[r] = _collapse_4streams_bf16_bits(x_f32[r].reshape(streams, hidden), pre_w)

    # Stage 3: hy4_ihc_rmsnorm_fast(width=3072).
    out = _sim_hy4_ihc_rmsnorm_fast_3072(collapsed, norm_weight_u16)
    return post, out


def _sim_hy4_ihc_pre_rmsnorm_fast(
    streams_u16: np.ndarray,
    fn_f32: np.ndarray,
    base_f32: np.ndarray,
    scale_f32: np.ndarray,
    norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 8-row-per-CTA (1 warp/row Phase 1 + 4 warps/row Phase 2) simulation of hy4_ihc_pre_rmsnorm_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    width = streams * hidden
    norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

    post = np.empty((rows, streams), dtype=np.float32)
    out = np.empty((rows, hidden), dtype=np.uint16)

    for row_base in range(0, rows, 8):
        sh_pre = np.zeros((8, streams), dtype=np.float32)
        # Phase 1: 48 tiles x 256 floats in XOR-1 swizzled sh_fn; warp w owns row_base + w.
        fn_tiles = fn_f32.reshape(2 * streams, 48, 32, 8)
        for w in range(8):
            r = row_base + w
            if r >= rows:
                continue
            x_flat = _u16_to_f32_np(streams_u16[r].reshape(width))
            x_tiles = x_flat.reshape(48, 32, 8)
            lane_dots = np.zeros((2 * streams, 32), dtype=np.float32)
            lane_ss0 = np.zeros(32, dtype=np.float32)
            lane_ss1 = np.zeros(32, dtype=np.float32)
            for t in range(48):
                xv = x_tiles[t]  # (32, 8)
                for j in (0, 2, 4, 6):
                    lane_ss0 = (lane_ss0 + xv[:, j] * xv[:, j]).astype(np.float32)
                    lane_ss1 = (lane_ss1 + xv[:, j + 1] * xv[:, j + 1]).astype(np.float32)
                for g in range(2 * streams):
                    wv = fn_tiles[g, t]  # (32, 8)
                    d = lane_dots[g]
                    for j in range(8):
                        d = (d + xv[:, j] * wv[:, j]).astype(np.float32)
                    lane_dots[g] = d

            ss_total = np.float32((lane_ss0 + lane_ss1).sum(dtype=np.float32))
            inv = np.float32(1.0) / np.sqrt(np.float32(ss_total / np.float32(width)) + norm_eps).astype(np.float32)
            for g in range(2 * streams):
                gsum = np.float32(lane_dots[g].sum(dtype=np.float32))
                sc = scale_f32[0] if g < streams else scale_f32[1]
                logit = np.float32(np.float32(gsum * inv) * sc + base_f32[g])
                sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit)))
                if g < streams:
                    sh_pre[w, g] = np.float32(sig + hc_eps)
                else:
                    post[r, g - streams] = np.float32(np.float32(2.0) * sig + hc_eps)

        # Phase 2: 2 half-blocks (4 warps = 128 threads x 3 uint4s) x 4 pairs = 8 rows.
        for r_local in range(8):
            r = row_base + r_local
            if r >= rows:
                continue
            x_flat = _u16_to_f32_np(streams_u16[r].reshape(width))
            c_u16 = _collapse_4streams_bf16_bits(x_flat.reshape(streams, hidden), sh_pre[r_local])
            c_f32 = _u16_to_f32_np(c_u16).reshape(3, 128, 8)
            per_vec_ss = (c_f32 * c_f32).sum(axis=-1, dtype=np.float32)  # (3, 128)
            per_thread_ss = ((per_vec_ss[0] + per_vec_ss[1]) + per_vec_ss[2]).astype(np.float32)
            warp_ss = per_thread_ss.reshape(4, 32).sum(axis=-1, dtype=np.float32)
            total_c_ss = np.float32((warp_ss[0] + warp_ss[1]) + (warp_ss[2] + warp_ss[3]))
            inv_rms = np.float32(1.0) / np.sqrt(
                np.float32(total_c_ss / np.float32(hidden)) + norm_eps
            ).astype(np.float32)
            out[r] = _rmsnorm_vec_apply_bf16_bits(c_u16, norm_weight_u16, inv_rms)

    return post, out


def _sim_hy4_rmsnorm_ihc_post_unfused_2stage(
    block_u16: np.ndarray,
    norm_weight_u16: np.ndarray,
    post_f32: np.ndarray,
    streams_in_u16: np.ndarray,
) -> np.ndarray:
    """Exact 2-kernel simulation: hy4_ihc_rmsnorm_fast(width=3072) + hy4_ihc_post_fast."""
    rows, streams, hidden = streams_in_u16.shape
    assert streams == 4 and hidden == 3072
    normed_u16 = _sim_hy4_ihc_rmsnorm_fast_3072(block_u16, norm_weight_u16)
    normed_f32 = _u16_to_f32_np(normed_u16)
    res_f32 = _u16_to_f32_np(streams_in_u16)
    out = np.empty_like(streams_in_u16)
    for r in range(rows):
        for s in range(streams):
            prod = (np.float32(post_f32[r, s]) * normed_f32[r]).astype(np.float32)
            out[r, s] = f32_to_bf16_bits_np((prod + res_f32[r, s]).astype(np.float32))
    return out


def _sim_hy4_rmsnorm_ihc_post_fast(
    block_u16: np.ndarray,
    norm_weight_u16: np.ndarray,
    post_f32: np.ndarray,
    streams_in_u16: np.ndarray,
    in_place: bool = False,
) -> np.ndarray:
    """Exact 8-warp (256-thread) CTA simulation of fused hy4_rmsnorm_ihc_post_fast."""
    rows, streams, hidden = streams_in_u16.shape
    assert streams == 4 and hidden == 3072
    norm_eps = np.float32(1e-5)
    streams_out = streams_in_u16 if in_place else np.empty_like(streams_in_u16)

    for r in range(rows):
        bf = _u16_to_f32_np(block_u16[r])
        x0 = bf[:2048].reshape(256, 8)
        x1 = bf[2048:].reshape(128, 8)
        ss_thread = (x0 * x0).sum(axis=-1, dtype=np.float32)
        ss_thread[:128] = (ss_thread[:128] + (x1 * x1).sum(axis=-1, dtype=np.float32)).astype(np.float32)
        total_ss = np.float32(ss_thread.reshape(8, 32).sum(axis=-1, dtype=np.float32).sum(dtype=np.float32))
        inv_rms = np.float32(1.0) / np.sqrt(
            np.float32(total_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)

        for lo, hi in ((0, 2048), (2048, 3072)):
            nv_u16 = _rmsnorm_vec_apply_bf16_bits(block_u16[r, lo:hi], norm_weight_u16[lo:hi], inv_rms)
            nv_f32 = _u16_to_f32_np(nv_u16)
            # Load all 4 streams before storing (matching alias-safe load-then-store order).
            res_chunks = [_u16_to_f32_np(streams_in_u16[r, s, lo:hi]) for s in range(streams)]
            for s in range(streams):
                prod = (np.float32(post_f32[r, s]) * nv_f32).astype(np.float32)
                streams_out[r, s, lo:hi] = f32_to_bf16_bits_np((prod + res_chunks[s]).astype(np.float32))
    return streams_out


def _sim_hy4_ihc_post_unfused(
    block_u16: np.ndarray,
    post_f32: np.ndarray,
    streams_in_u16: np.ndarray,
) -> np.ndarray:
    """Exact bit-exact simulation of hy4_ihc_post_fast (separate mul + add before BF16 RN)."""
    rows, streams, hidden = streams_in_u16.shape
    assert streams == 4 and hidden == 3072
    blk_f32 = _u16_to_f32_np(block_u16)
    res_f32 = _u16_to_f32_np(streams_in_u16)
    out = np.empty_like(streams_in_u16)
    for r in range(rows):
        for s in range(streams):
            prod = (np.float32(post_f32[r, s]) * blk_f32[r]).astype(np.float32)
            out[r, s] = f32_to_bf16_bits_np((prod + res_f32[r, s]).astype(np.float32))
    return out


def _sim_hy4_ihc_pre_rmsnorm_fused_fast(
    streams_u16: np.ndarray,
    weight_f32: np.ndarray,
    base_f32: np.ndarray,
    scale_f32: np.ndarray,
    norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16-warp (512-thread) simulation of hy4_ihc_pre_rmsnorm_fused_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    width = streams * hidden
    norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

    post = np.empty((rows, streams), dtype=np.float32)
    hidden_out = np.empty((rows, hidden), dtype=np.uint16)

    for r in range(rows):
        x_flat = _u16_to_f32_np(streams_u16[r].reshape(width))
        # Stage 1: 3 iterations x 512 threads x 8 BF16s.
        x_s1 = x_flat.reshape(3, 512, 8)
        thread_ss0 = np.zeros(512, dtype=np.float32)
        thread_ss1 = np.zeros(512, dtype=np.float32)
        for k in range(3):
            for j in range(0, 8, 2):
                thread_ss0 = (thread_ss0 + x_s1[k, :, j] * x_s1[k, :, j]).astype(np.float32)
                thread_ss1 = (thread_ss1 + x_s1[k, :, j + 1] * x_s1[k, :, j + 1]).astype(np.float32)
        warp_ss = (thread_ss0 + thread_ss1).reshape(16, 32).sum(axis=-1, dtype=np.float32)
        ss_total = np.float32(warp_ss.sum(dtype=np.float32))
        inv = np.float32(1.0) / np.sqrt(np.float32(ss_total / np.float32(width)) + norm_eps).astype(np.float32)

        # Stage 2: 6 iterations x 512 threads x 4 elements per gate.
        x_it = x_flat.reshape(6, 512, 4)
        w_it = weight_f32.reshape(8, 6, 512, 4)
        thread_dots = np.zeros((8, 512), dtype=np.float32)
        for it in range(6):
            xv = x_it[it]
            for g in range(8):
                wv = w_it[g, it]
                d = thread_dots[g]
                for j in range(4):
                    d = (d + xv[:, j] * wv[:, j]).astype(np.float32)
                thread_dots[g] = d

        warp_dots = thread_dots.reshape(8, 16, 32).sum(axis=-1, dtype=np.float32)
        pre_w = np.empty(streams, dtype=np.float32)
        for g in range(2 * streams):
            gsum = np.float32(0.0)
            for w in range(16):
                gsum = np.float32(gsum + warp_dots[g, w])
            sc = scale_f32[0] if g < streams else scale_f32[1]
            logit = np.float32(np.float32(gsum * inv) * sc + base_f32[g])
            sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit)))
            if g < streams:
                pre_w[g] = np.float32(sig + hc_eps)
            else:
                post[r, g - streams] = np.float32(np.float32(2.0) * sig + hc_eps)

        # Stage 3: collapse (3 BF16 pairs/thread across 512 threads) + RMSNorm(3072).
        c_u16 = _collapse_4streams_bf16_bits(x_flat.reshape(streams, hidden), pre_w)
        c_f32 = _u16_to_f32_np(c_u16).reshape(3, 512, 2)
        c_ss0 = np.zeros(512, dtype=np.float32)
        c_ss1 = np.zeros(512, dtype=np.float32)
        for k in range(3):
            c_ss0 = (c_ss0 + c_f32[k, :, 0] * c_f32[k, :, 0]).astype(np.float32)
            c_ss1 = (c_ss1 + c_f32[k, :, 1] * c_f32[k, :, 1]).astype(np.float32)
        total_c_ss = np.float32((c_ss0 + c_ss1).reshape(16, 32).sum(axis=-1, dtype=np.float32).sum(dtype=np.float32))
        inv_rms = np.float32(1.0) / np.sqrt(
            np.float32(total_c_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)
        hidden_out[r] = _rmsnorm_vec_apply_bf16_bits(c_u16, norm_weight_u16, inv_rms)

    return post, hidden_out


def _sim_hy4_ihc_pre_rmsnorm_from_smem_512(
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
    next_base_f32: np.ndarray,
    next_scale_f32: np.ndarray,
    next_norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16-warp (512-thread) simulation of Stage 2+3 in fused 512-thread iHC kernels."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    width = streams * hidden
    norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

    next_post = np.empty((rows, streams), dtype=np.float32)
    next_hidden = np.empty((rows, hidden), dtype=np.uint16)

    for r in range(rows):
        x_flat = _u16_to_f32_np(streams_u16[r].reshape(width))
        # Stage 1 accumulated ss across 384 threads (each owning 4 streams x 8 BF16s = 32 elems).
        x_streams_vec = x_flat.reshape(streams, 384, 8)
        thread_ss0 = np.zeros(512, dtype=np.float32)
        thread_ss1 = np.zeros(512, dtype=np.float32)
        for s in range(streams):
            for j in range(0, 8, 2):
                thread_ss0[:384] = (thread_ss0[:384] + x_streams_vec[s, :, j] * x_streams_vec[s, :, j]).astype(np.float32)
                thread_ss1[:384] = (thread_ss1[:384] + x_streams_vec[s, :, j + 1] * x_streams_vec[s, :, j + 1]).astype(np.float32)
        warp_ss = (thread_ss0 + thread_ss1).reshape(16, 32).sum(axis=-1, dtype=np.float32)
        ss_total = np.float32(warp_ss.sum(dtype=np.float32))
        inv = np.float32(1.0) / np.sqrt(np.float32(ss_total / np.float32(width)) + norm_eps).astype(np.float32)

        # Stage 2: 6 iterations x 512 threads x 4 elements per gate.
        x_it = x_flat.reshape(6, 512, 4)
        w_it = next_weight_f32.reshape(8, 6, 512, 4)
        thread_dots = np.zeros((8, 512), dtype=np.float32)
        for it in range(6):
            xv = x_it[it]
            for g in range(8):
                wv = w_it[g, it]
                d = thread_dots[g]
                for j in range(4):
                    d = (d + xv[:, j] * wv[:, j]).astype(np.float32)
                thread_dots[g] = d

        warp_dots = thread_dots.reshape(8, 16, 32).sum(axis=-1, dtype=np.float32)
        pre_w = np.empty(streams, dtype=np.float32)
        for g in range(2 * streams):
            gsum = np.float32(0.0)
            for w in range(16):
                gsum = np.float32(gsum + warp_dots[g, w])
            sc = next_scale_f32[0] if g < streams else next_scale_f32[1]
            logit = np.float32(np.float32(gsum * inv) * sc + next_base_f32[g])
            sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit)))
            if g < streams:
                pre_w[g] = np.float32(sig + hc_eps)
            else:
                next_post[r, g - streams] = np.float32(np.float32(2.0) * sig + hc_eps)

        # Stage 3: collapse (3 BF16 pairs/thread across 512 threads) + RMSNorm(3072).
        c_u16 = _collapse_4streams_bf16_bits(x_flat.reshape(streams, hidden), pre_w)
        c_f32 = _u16_to_f32_np(c_u16).reshape(3, 512, 2)
        c_ss0 = np.zeros(512, dtype=np.float32)
        c_ss1 = np.zeros(512, dtype=np.float32)
        for k in range(3):
            c_ss0 = (c_ss0 + c_f32[k, :, 0] * c_f32[k, :, 0]).astype(np.float32)
            c_ss1 = (c_ss1 + c_f32[k, :, 1] * c_f32[k, :, 1]).astype(np.float32)
        total_c_ss = np.float32((c_ss0 + c_ss1).reshape(16, 32).sum(axis=-1, dtype=np.float32).sum(dtype=np.float32))
        inv_rms = np.float32(1.0) / np.sqrt(
            np.float32(total_c_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)
        next_hidden[r] = _rmsnorm_vec_apply_bf16_bits(c_u16, next_norm_weight_u16, inv_rms)

    return next_post, next_hidden


def _sim_hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
    block_u16: np.ndarray,
    post_norm_weight_u16: np.ndarray,
    post_in_f32: np.ndarray,
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
    next_base_f32: np.ndarray,
    next_scale_f32: np.ndarray,
    next_norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 16-warp (512-thread) simulation of hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    norm_eps = np.float32(1e-5)
    updated_streams = streams_u16.copy()

    for r in range(rows):
        bf = _u16_to_f32_np(block_u16[r]).reshape(384, 8)
        ss_thread = np.zeros(512, dtype=np.float32)
        ss_thread[:384] = (bf * bf).sum(axis=-1, dtype=np.float32)
        total_ss = np.float32(ss_thread.reshape(16, 32).sum(axis=-1, dtype=np.float32).sum(dtype=np.float32))
        inv_post = np.float32(1.0) / np.sqrt(
            np.float32(total_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)
        nb_u16 = _rmsnorm_vec_apply_bf16_bits(block_u16[r], post_norm_weight_u16, inv_post)
        nb_f32 = _u16_to_f32_np(nb_u16)
        for s in range(streams):
            res_f32 = _u16_to_f32_np(updated_streams[r, s])
            prod = (np.float32(post_in_f32[r, s]) * nb_f32).astype(np.float32)
            updated_streams[r, s] = f32_to_bf16_bits_np((prod + res_f32).astype(np.float32))

    next_post, next_hidden = _sim_hy4_ihc_pre_rmsnorm_from_smem_512(
        updated_streams, next_weight_f32, next_base_f32, next_scale_f32, next_norm_weight_u16
    )
    return updated_streams, next_post, next_hidden


def _sim_hy4_ihc_post_pre_rmsnorm_fused_fast(
    block_u16: np.ndarray,
    post_in_f32: np.ndarray,
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
    next_base_f32: np.ndarray,
    next_scale_f32: np.ndarray,
    next_norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 16-warp (512-thread) simulation of hy4_ihc_post_pre_rmsnorm_fused_fast."""
    updated_streams = _sim_hy4_ihc_post_unfused(block_u16, post_in_f32, streams_u16)
    next_post, next_hidden = _sim_hy4_ihc_pre_rmsnorm_from_smem_512(
        updated_streams, next_weight_f32, next_base_f32, next_scale_f32, next_norm_weight_u16
    )
    return updated_streams, next_post, next_hidden


def _sim_split16_stage1_body(
    row: int,
    split: int,
    b_slice_u16: np.ndarray,
    post_in_f32: np.ndarray,
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
    partial_out: np.ndarray,
) -> None:
    """Exact warp/lane/shuffle simulation of ihc_post_pre_split16_stage1_body for one (row, split) CTA."""
    st = split >> 2
    quarter = split & 3
    c_base = quarter * 768
    flat_base = split * 768
    p = np.float32(post_in_f32[row, st])

    # Update streams[row, st, c_base:c_base+768] in-place (96 uint4s across warps 0..2).
    b_f32 = _u16_to_f32_np(b_slice_u16)
    r_f32 = _u16_to_f32_np(streams_u16[row, st, c_base : c_base + 768])
    ov_u16 = f32_to_bf16_bits_np(((p * b_f32).astype(np.float32) + r_f32).astype(np.float32))
    streams_u16[row, st, c_base : c_base + 768] = ov_u16

    # Reinterpret 768 BF16s as (3 warps, 32 lanes, 4 uint32s) matching ov.{x,y,z,w}.
    ov_u32 = ov_u16.view(np.uint32).reshape(3, 32, 4)
    w_f4 = next_weight_f32.reshape(8, 3072, 4)
    sh_red = np.zeros((9, 3), dtype=np.float32)

    for warp in range(3):
        # Sum of squares across 32 lanes x 8 BF16s (ss0 on even, ss1 on odd).
        ov_f32 = _u16_to_f32_np(ov_u16[warp * 256 : (warp + 1) * 256]).reshape(32, 8)
        ss0 = (ov_f32[:, 0::2] * ov_f32[:, 0::2]).sum(axis=-1, dtype=np.float32)
        ss1 = (ov_f32[:, 1::2] * ov_f32[:, 1::2]).sum(axis=-1, dtype=np.float32)
        sh_red[8, warp] = np.float32((ss0 + ss1).sum(dtype=np.float32))

        # Exact warp-local shuffle matching __shfl_sync(src_lo / src_hi).
        lo_u32 = np.empty((32, 2), dtype=np.uint32)
        hi_u32 = np.empty((32, 2), dtype=np.uint32)
        for lane in range(32):
            src_lo = lane >> 1
            src_hi = 16 + src_lo
            if (lane & 1) == 0:
                lo_u32[lane, 0] = ov_u32[warp, src_lo, 0]
                lo_u32[lane, 1] = ov_u32[warp, src_lo, 1]
                hi_u32[lane, 0] = ov_u32[warp, src_hi, 0]
                hi_u32[lane, 1] = ov_u32[warp, src_hi, 1]
            else:
                lo_u32[lane, 0] = ov_u32[warp, src_lo, 2]
                lo_u32[lane, 1] = ov_u32[warp, src_lo, 3]
                hi_u32[lane, 0] = ov_u32[warp, src_hi, 2]
                hi_u32[lane, 1] = ov_u32[warp, src_hi, 3]

        lo_f32 = _u16_to_f32_np(lo_u32.view(np.uint16).reshape(32, 4))
        hi_f32 = _u16_to_f32_np(hi_u32.view(np.uint16).reshape(32, 4))
        base_f4 = (flat_base // 4) + warp * 64

        for g in range(8):
            w_lo = w_f4[g, base_f4 : base_f4 + 32]      # (32, 4)
            w_hi = w_f4[g, base_f4 + 32 : base_f4 + 64] # (32, 4)
            d = (lo_f32[:, 0] * w_lo[:, 0]).astype(np.float32)
            for j in (1, 2, 3):
                d = (d + (lo_f32[:, j] * w_lo[:, j]).astype(np.float32)).astype(np.float32)
            for j in range(4):
                d = (d + (hi_f32[:, j] * w_hi[:, j]).astype(np.float32)).astype(np.float32)
            sh_red[g, warp] = np.float32(d.sum(dtype=np.float32))

    for j in range(9):
        partial_out[row, split, j] = np.float32(
            np.float32(sh_red[j, 0] + sh_red[j, 1]) + sh_red[j, 2]
        )


def _sim_hy4_rmsnorm_ihc_post_pre_split_stage1_fast(
    block_u16: np.ndarray,
    post_norm_weight_u16: np.ndarray,
    post_in_f32: np.ndarray,
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16-CTA (rows, 16, 1) simulation of hy4_rmsnorm_ihc_post_pre_split_stage1_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    norm_eps = np.float32(1e-5)
    updated_streams = streams_u16.copy()
    partial_out = np.empty((rows, 16, 9), dtype=np.float32)

    for r in range(rows):
        # Step 1: 128 threads x 3 uint4s = 384 uint4s -> 4 warps.
        bf = _u16_to_f32_np(block_u16[r]).reshape(3, 128, 8)
        per_vec_ss = (bf * bf).sum(axis=-1, dtype=np.float32)
        per_thread_ss = ((per_vec_ss[0] + per_vec_ss[1]) + per_vec_ss[2]).astype(np.float32)
        sh_bss = per_thread_ss.reshape(4, 32).sum(axis=-1, dtype=np.float32)
        b_total_ss = np.float32(np.float32(sh_bss[0] + sh_bss[1]) + np.float32(sh_bss[2] + sh_bss[3]))
        inv_post_rms = np.float32(1.0) / np.sqrt(
            np.float32(b_total_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)

        for split in range(16):
            c_base = (split & 3) * 768
            nb_slice = _rmsnorm_vec_apply_bf16_bits(
                block_u16[r, c_base : c_base + 768],
                post_norm_weight_u16[c_base : c_base + 768],
                inv_post_rms,
            )
            _sim_split16_stage1_body(
                r, split, nb_slice, post_in_f32, updated_streams, next_weight_f32, partial_out
            )
    return updated_streams, partial_out


def _sim_hy4_ihc_post_pre_split_stage1_fast(
    block_u16: np.ndarray,
    post_in_f32: np.ndarray,
    streams_u16: np.ndarray,
    next_weight_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16-CTA (rows, 16, 1) simulation of hy4_ihc_post_pre_split_stage1_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    updated_streams = streams_u16.copy()
    partial_out = np.empty((rows, 16, 9), dtype=np.float32)

    for r in range(rows):
        for split in range(16):
            c_base = (split & 3) * 768
            b_slice = block_u16[r, c_base : c_base + 768]
            _sim_split16_stage1_body(
                r, split, b_slice, post_in_f32, updated_streams, next_weight_f32, partial_out
            )
    return updated_streams, partial_out


def _sim_hy4_ihc_pre_rmsnorm_split_stage2_fast(
    streams_u16: np.ndarray,
    partial_out_f32: np.ndarray,
    next_base_f32: np.ndarray,
    next_scale_f32: np.ndarray,
    next_norm_weight_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 8-warp (256-thread) simulation of hy4_ihc_pre_rmsnorm_split_stage2_fast."""
    rows, streams, hidden = streams_u16.shape
    assert streams == 4 and hidden == 3072
    width = streams * hidden
    norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

    next_post = np.empty((rows, streams), dtype=np.float32)
    next_hidden = np.empty((rows, hidden), dtype=np.uint16)

    for r in range(rows):
        # Step 1: group16_sum over 16 splits for each of 9 partial channels.
        sh_vals = partial_out_f32[r].sum(axis=0, dtype=np.float32)
        ss_total = np.float32(sh_vals[8])
        inv = np.float32(1.0) / np.sqrt(
            np.float32(ss_total / np.float32(width)) + norm_eps
        ).astype(np.float32)

        pre_w = np.empty(streams, dtype=np.float32)
        for g in range(2 * streams):
            sc = next_scale_f32[0] if g < streams else next_scale_f32[1]
            logit = np.float32(np.float32(sh_vals[g] * inv) * sc + next_base_f32[g])
            sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logit)))
            if g < streams:
                pre_w[g] = np.float32(sig + hc_eps)
            else:
                next_post[r, g - streams] = np.float32(np.float32(2.0) * sig + hc_eps)

        # Step 2: 256 threads collapse (col0=0..2047, col1=2048..3071 for tid<128) + RMSNorm(3072).
        s_f32 = _u16_to_f32_np(streams_u16[r])
        c_u16 = _collapse_4streams_bf16_bits(s_f32, pre_w)
        c_f32 = _u16_to_f32_np(c_u16)
        c0 = c_f32[:2048].reshape(256, 8)
        c1 = c_f32[2048:].reshape(128, 8)
        ss_thread = (c0 * c0).sum(axis=-1, dtype=np.float32)
        ss_thread[:128] = (ss_thread[:128] + (c1 * c1).sum(axis=-1, dtype=np.float32)).astype(np.float32)
        total_c_ss = np.float32(ss_thread.reshape(8, 32).sum(axis=-1, dtype=np.float32).sum(dtype=np.float32))
        inv_rms = np.float32(1.0) / np.sqrt(
            np.float32(total_c_ss / np.float32(hidden)) + norm_eps
        ).astype(np.float32)
        next_hidden[r] = _rmsnorm_vec_apply_bf16_bits(c_u16, next_norm_weight_u16, inv_rms)

    return next_post, next_hidden


def _sim_hy4_fp8_gemv_m1_fast(
    x_bf_f32: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> np.ndarray:
    """Exact CTA/warp/tile simulation of hy4_fp8_gemv_m1_fast (8 warps, 4 outputs/CTA)."""
    assert x_bf_f32.ndim == 1
    k = x_bf_f32.shape[0]
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    decoded_scaled = _sim_decode_fp8_scaled256_all256() / np.float32(256.0)
    w_scaled = decoded_scaled[q_u8].reshape(n, k // 16, 16)
    x_chunks = x_bf_f32.reshape(k // 16, 16)

    y_f32 = np.zeros(n, dtype=np.float32)
    tile_elems = 4096
    tile_qvecs = tile_elems // 16

    for bx in range((n + 3) // 4):
        cta_n = bx * 4
        scale_row = cta_n >> 7
        smem_red = np.zeros((4, 4), dtype=np.float32)

        for pair in range(2):
            row0 = cta_n + pair * 2
            row1 = row0 + 1
            if row0 >= n:
                continue
            r1 = row1 if row1 < n else row0

            for kw in range(4):
                acc0 = np.zeros(32, dtype=np.float32)
                acc1 = np.zeros(32, dtype=np.float32)
                for base_k in range(0, k, tile_elems):
                    t_elems = min(tile_elems, k - base_k)
                    t_qvecs = t_elems // 16
                    base_qv = base_k // 16
                    base_sc = base_k >> 7
                    for step in range(0, t_qvecs, 128):
                        for lane in range(32):
                            v = step + kw * 32 + lane
                            if v < t_qvecs:
                                sc = np.float32(scale_inv[scale_row, base_sc + (v >> 3)] * np.float32(256.0))
                                ga = np.dot(x_chunks[base_qv + v], w_scaled[row0, base_qv + v]).astype(np.float32)
                                gb = np.dot(x_chunks[base_qv + v], w_scaled[r1, base_qv + v]).astype(np.float32)
                                acc0[lane] = np.float32(acc0[lane] + ga * sc)
                                acc1[lane] = np.float32(acc1[lane] + gb * sc)
                smem_red[pair * 2, kw] = np.float32(acc0.sum(dtype=np.float32))
                smem_red[pair * 2 + 1, kw] = np.float32(acc1.sum(dtype=np.float32))

        for r in range(4):
            if cta_n + r < n:
                y_f32[cta_n + r] = np.float32(
                    (smem_red[r, 0] + smem_red[r, 1]) + (smem_red[r, 2] + smem_red[r, 3])
                )
    return y_f32


def _sim_hy4_fp8_gemv_m1_v2_fast(
    x_bf_f32: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> np.ndarray:
    """Vectorized exact CTA/warp/tile simulation of hy4_fp8_gemv_m1_v2_fast (4 warps, 2 outputs/CTA)."""
    assert x_bf_f32.ndim == 1
    k = x_bf_f32.shape[0]
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    decoded_scaled = _sim_decode_fp8_scaled256_all256() / np.float32(256.0)
    tile_elems = 4096
    n_ctas = (n + 1) // 2
    n_pad = n_ctas * 2
    if n_pad > n:
        q_pad = np.vstack([q_u8, q_u8[-1:]])
    else:
        q_pad = q_u8

    # All 2 rows in CTA bx = cta_n // 2 share scale_row = (bx * 2) >> 7.
    cta_scale_rows = (np.arange(n_ctas, dtype=np.int32) * 2) >> 7
    row_scale_rows = np.repeat(cta_scale_rows, 2)  # [n_pad]

    # Accumulate per (row, warp=0..3, lane=0..31) in exact kernel tile order.
    acc = np.zeros((n_pad, 4, 32), dtype=np.float32)
    for base_k in range(0, k, tile_elems):
        t_elems = min(tile_elems, k - base_k)
        t_qvecs = t_elems // 16
        base_sc = base_k >> 7
        x_t = x_bf_f32[base_k : base_k + t_elems].reshape(t_qvecs, 16)
        w_t = decoded_scaled[q_pad[:, base_k : base_k + t_elems]].reshape(n_pad, t_qvecs, 16)
        # g_dots: [n_pad, t_qvecs]
        g_dots = np.einsum("nvk,vk->nv", w_t, x_t, optimize=True).astype(np.float32)
        sc_cols = base_sc + (np.arange(t_qvecs, dtype=np.int32) >> 3)
        sc = (scale_inv[row_scale_rows[:, None], sc_cols[None, :]] * np.float32(256.0)).astype(np.float32)
        prod = (g_dots * sc).astype(np.float32)
        for step in range(0, t_qvecs, 128):
            chunk_n = min(128, t_qvecs - step)
            sub = prod[:, step : step + chunk_n]
            if chunk_n < 128:
                padded = np.zeros((n_pad, 128), dtype=np.float32)
                padded[:, :chunk_n] = sub
                sub = padded
            acc = (acc + sub.reshape(n_pad, 4, 32)).astype(np.float32)

    warp_sums = acc.sum(axis=-1, dtype=np.float32)  # [n_pad, 4]
    y_pad = ((warp_sums[:, 0] + warp_sums[:, 1]) + (warp_sums[:, 2] + warp_sums[:, 3])).astype(np.float32)
    return y_pad[:n]


def _sim_hy4_fp8_gemv_m1_v3_fast(
    x_bf_f32: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> np.ndarray:
    """Vectorized exact CTA/warp/lane simulation of hy4_fp8_gemv_m1_v3_fast (4 warps, 8 outputs/CTA)."""
    assert x_bf_f32.ndim == 1
    k = x_bf_f32.shape[0]
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    decoded_scaled = _sim_decode_fp8_scaled256_all256() / np.float32(256.0)
    q_vecs = k >> 4
    n_ctas = (n + 7) // 8
    n_pad = n_ctas * 8
    if n_pad > n:
        q_pad = np.vstack([q_u8, np.repeat(q_u8[-1:], n_pad - n, axis=0)])
    else:
        q_pad = q_u8

    # All 8 rows in CTA bx = cta_n // 8 share scale_row = (bx * 8) >> 7 (8 divides 128).
    cta_scale_rows = (np.arange(n_ctas, dtype=np.int32) * 8) >> 7
    row_scale_rows = np.repeat(cta_scale_rows, 8)

    x_v = x_bf_f32.reshape(q_vecs, 16)
    w_v = decoded_scaled[q_pad].reshape(n_pad, q_vecs, 16)
    g_dots = np.einsum("nvk,vk->nv", w_v, x_v, optimize=True).astype(np.float32)
    sc_cols = np.arange(q_vecs, dtype=np.int32) >> 3
    sc = (scale_inv[row_scale_rows[:, None], sc_cols[None, :]] * np.float32(256.0)).astype(np.float32)
    prod = (g_dots * sc).astype(np.float32)

    # Each warp owns 2 rows with stride 32 uint4s (512 weights/step across 32 lanes).
    acc = np.zeros((n_pad, 32), dtype=np.float32)
    for step in range(0, q_vecs, 32):
        chunk_n = min(32, q_vecs - step)
        acc[:, :chunk_n] = (acc[:, :chunk_n] + prod[:, step : step + chunk_n]).astype(np.float32)
    y_pad = acc.sum(axis=-1, dtype=np.float32)
    return y_pad[:n]


def _sim_hy4_fp8_gemv_m1_v4_fast(
    x_bf_f32: np.ndarray,
    q_u8: np.ndarray,
    scale_inv: np.ndarray,
) -> np.ndarray:
    """Vectorized exact CTA/warp/lane simulation of hy4_fp8_gemv_m1_v4_fast (4 warps, 4 outputs/CTA, 2x K-split)."""
    assert x_bf_f32.ndim == 1
    k = x_bf_f32.shape[0]
    n, k2 = q_u8.shape
    assert k == k2 and k % 128 == 0
    decoded_scaled = _sim_decode_fp8_scaled256_all256() / np.float32(256.0)
    q_vecs = k >> 4
    n_ctas = (n + 3) // 4
    n_pad = n_ctas * 4
    if n_pad > n:
        q_pad = np.vstack([q_u8, np.repeat(q_u8[-1:], n_pad - n, axis=0)])
    else:
        q_pad = q_u8

    cta_scale_rows = (np.arange(n_ctas, dtype=np.int32) * 4) >> 7
    row_scale_rows = np.repeat(cta_scale_rows, 4)

    x_v = x_bf_f32.reshape(q_vecs, 16)
    w_v = decoded_scaled[q_pad].reshape(n_pad, q_vecs, 16)
    g_dots = np.einsum("nvk,vk->nv", w_v, x_v, optimize=True).astype(np.float32)
    sc_cols = np.arange(q_vecs, dtype=np.int32) >> 3
    sc = (scale_inv[row_scale_rows[:, None], sc_cols[None, :]] * np.float32(256.0)).astype(np.float32)
    prod = (g_dots * sc).astype(np.float32)

    # 2 K-warps per row-pair, stride 64 uint4s (1024 weights/step across 64 lanes).
    acc = np.zeros((n_pad, 2, 32), dtype=np.float32)
    for step in range(0, q_vecs, 64):
        chunk_n = min(64, q_vecs - step)
        sub = prod[:, step : step + chunk_n]
        if chunk_n < 64:
            padded = np.zeros((n_pad, 64), dtype=np.float32)
            padded[:, :chunk_n] = sub
            sub = padded
        acc = (acc + sub.reshape(n_pad, 2, 32)).astype(np.float32)
    warp_sums = acc.sum(axis=-1, dtype=np.float32)  # [n_pad, 2]
    y_pad = (warp_sums[:, 0] + warp_sums[:, 1]).astype(np.float32)
    return y_pad[:n]


class Hy4FastFp8IhcTests(unittest.TestCase):
    def test_source_declarations_match_manifest_abi(self):
        decl_re = re.compile(
            r'extern\s+"C"\s+__global__[^{]*?\bvoid\s+(\w+)\s*\(([^)]*)\)',
            re.DOTALL,
        )
        found: dict[str, list[str]] = {}
        for _, source, _, entries in fast_build.UNITS:
            text = source.read_text(encoding="utf-8")
            unit_found = {}
            for name, raw_params in decl_re.findall(text):
                params = [p.strip() for p in raw_params.split(",") if p.strip()]
                unit_found[name] = [p.split()[-1] for p in params]
            self.assertEqual(set(unit_found), set(entries))
            found.update(unit_found)

        for name, (args, warps, shared, grid) in fast_build.ALL_ENTRIES.items():
            self.assertIn(name, found)
            expected_names = [arg_name for arg_name, _ in args]
            self.assertEqual(found[name], expected_names, f"parameter mismatch for {name}")
            self.assertIn(warps, (1, 2, 4, 8, 16))
            self.assertEqual(shared, 0)
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))

    def test_dry_run_manifest_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            proc = subprocess.run(
                [sys.executable, str(PACK_DIR / "build.py"), "--dry-run", "--output", str(out_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(out_dir.exists(), "--dry-run must not create output directory")
            manifest = json.loads(proc.stdout)
        self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
        self.assertEqual(manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32})
        self.assertEqual([k["name"] for k in manifest["kernels"]], list(fast_build.ALL_ENTRIES))
        for entry in manifest["kernels"]:
            expected_args, expected_warps, expected_shared, expected_grid = fast_build.ALL_ENTRIES[entry["name"]]
            self.assertEqual(entry["entry_symbol"], entry["name"])
            self.assertEqual(entry["num_warps"], expected_warps)
            self.assertEqual(entry["shared_memory_bytes"], expected_shared)
            self.assertEqual(entry["grid"], fast_build.NATIVE_GRID)
            self.assertEqual(entry["logical_grid"], expected_grid)
            self.assertEqual(entry["hidden_arguments"], [])
            self.assertEqual(
                [(a["name"], a["type"]) for a in entry["arguments"]],
                expected_args,
            )

    def test_fp8_register_decoder_matches_e4m3_for_all_256_codes(self):
        decoded = _sim_decode_fp8_scaled256_all256()
        for code in range(256):
            if (code & 0x7F) == 0x7F:
                self.assertTrue(np.isnan(decoded[code]), f"code {code:#x} must decode to NaN")
            else:
                got_bits = int(decoded[code].view(np.uint32))
                ref_bits = int(_FP8_E4M3[code].view(np.uint32))
                self.assertEqual(
                    got_bits,
                    ref_bits,
                    f"FP32 bit mismatch for FP8 code {code:#x}: got {got_bits:#010x}, ref {ref_bits:#010x}",
                )
        # Also verify BF16x2 direct pack across all 256 codes in all 4 byte lanes.
        for shift in range(4):
            for code in range(256):
                w = (0xFF7F8101 & ~(0xFF << (8 * shift))) | (code << (8 * shift))
                bf01, bf23 = _sim_decode_fp8x4_to_bf16x2_scaled256(w)
                packed = bf01 if shift < 2 else bf23
                bf16_u16 = (packed >> (16 * (shift & 1))) & 0xFFFF
                if (code & 0x7F) == 0x7F:
                    self.assertGreater(bf16_u16 & 0x7FFF, 0x7F80, f"BF16 NaN expected for {code:#x}")
                else:
                    val = np.float32(_bf16_u16_to_f32(bf16_u16) * np.float32(256.0))
                    self.assertEqual(
                        int(val.view(np.uint32)),
                        int(_FP8_E4M3[code].view(np.uint32)),
                        f"BF16x2 decode mismatch for code {code:#x} shift {shift}",
                    )
        # Also verify direct HFMA2.BF16_V2 (* 2^120) unscaled decoder across all 256 codes x 4 lanes.
        for shift in range(4):
            for code in range(256):
                w = (0xFF7F8101 & ~(0xFF << (8 * shift))) | (code << (8 * shift))
                bf01, bf23 = _sim_decode_fp8x4_to_bf16x2_exact(w)
                packed = bf01 if shift < 2 else bf23
                bf16_u16 = (packed >> (16 * (shift & 1))) & 0xFFFF
                if (code & 0x7F) == 0x7F:
                    self.assertGreater(bf16_u16 & 0x7FFF, 0x7F80, f"Exact BF16 NaN expected for {code:#x}")
                else:
                    val = _bf16_u16_to_f32(bf16_u16)
                    self.assertEqual(
                        int(val.view(np.uint32)),
                        int(_FP8_E4M3[code].view(np.uint32)),
                        f"Exact BF16x2 decode mismatch for code {code:#x} shift {shift}",
                    )

    def test_fp8_tc_m8_mma_lane_simulation_exact(self):
        """Mathematically prove hy4_fp8_gemm_m8_tc_fast MMA fragment indexing vs numpy."""
        rng = np.random.default_rng(2026)
        # Exact dyadic FP8 codes (0, +-0.25, +-0.5, +-1.0, +-2.0) and dyadic BF16/scales
        # so FP32 accumulation is 100% associative -> exact max_abs_err == 0.0!
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)

        for m, n, k in ((6, 128, 256), (3, 256, 128), (1, 128, 128), (8, 128, 256), (10, 192, 256)):
            x_f32 = rng.choice(dyadic_x_vals, size=(m, k)).astype(np.float32)
            x_u16 = f32_to_bf16_bits_np(x_f32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, got_bf16 = _sim_hy4_fp8_gemm_m8_tc_fast(x_u16, q, scales)
            max_abs_err = float(np.abs(got_f32 - ref).max())
            self.assertEqual(
                max_abs_err,
                0.0,
                f"Exact MMA lane simulation mismatch for {(m, n, k)}: max_abs_err={max_abs_err}",
            )
            np.testing.assert_array_equal(got_bf16, f32_to_bf16_bits_np(ref))

        # Realistic random Gaussian BF16 + all 254 finite FP8 codes + continuous scales
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for m, n, k in ((6, 128, 256), (3, 256, 128)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            x_u16 = f32_to_bf16_bits_np(x_bf)
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, _ = _sim_hy4_fp8_gemm_m8_tc_fast(x_u16, q, scales)
            self.assertLessEqual(float(np.abs(got_f32 - ref).max()), 2e-2)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, ref), 1)

    def test_fp8_tc_m8_sk4_mma_lane_simulation_exact(self):
        """Mathematically prove hy4_fp8_gemm_m8_tc_sk4_fast 4-way split-K lane indexing vs numpy."""
        rng = np.random.default_rng(2028)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)

        # Cover all non-divisible-by-4 K/128 (K=128, 256, 384, 512, 640), M=1, 3, 6, 8, 10, N=128, 3072.
        exact_shapes = (
            (1, 128, 128),
            (3, 128, 256),
            (6, 128, 384),
            (8, 128, 512),
            (10, 128, 640),
            (6, 3072, 128),
            (1, 3072, 384),
        )
        for m, n, k in exact_shapes:
            x_f32 = rng.choice(dyadic_x_vals, size=(m, k)).astype(np.float32)
            x_u16 = f32_to_bf16_bits_np(x_f32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, got_bf16 = _sim_hy4_fp8_gemm_m8_tc_sk4_fast(x_u16, q, scales)
            max_abs_err = float(np.abs(got_f32 - ref).max())
            self.assertEqual(
                max_abs_err,
                0.0,
                f"Exact SK4 MMA lane simulation mismatch for {(m, n, k)}: max_abs_err={max_abs_err}",
            )
            np.testing.assert_array_equal(got_bf16, f32_to_bf16_bits_np(ref))

        # Realistic random Gaussian BF16 + all 254 finite FP8 codes + continuous scales
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for m, n, k in ((6, 128, 384), (3, 128, 640)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            x_u16 = f32_to_bf16_bits_np(x_bf)
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, _ = _sim_hy4_fp8_gemm_m8_tc_sk4_fast(x_u16, q, scales)
            self.assertLessEqual(float(np.abs(got_f32 - ref).max()), 3e-2)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, ref), 1)

    def test_fp8_tc_m8_v2_mma_lane_simulation_exact(self):
        """Mathematically prove hy4_fp8_gemm_m8_tc_v2_fast (A=X[8M], B^T=W[8N], 32 N/CTA) vs numpy."""
        rng = np.random.default_rng(2033)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)

        for m, n, k in ((1, 128, 128), (3, 130, 128), (6, 128, 256), (8, 256, 256), (10, 192, 256), (6, 576, 128)):
            x_f32 = rng.choice(dyadic_x_vals, size=(m, k)).astype(np.float32)
            x_u16 = f32_to_bf16_bits_np(x_f32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, got_bf16 = _sim_hy4_fp8_gemm_m8_tc_v2_fast(x_u16, q, scales)
            self.assertEqual(float(np.abs(got_f32 - ref).max()), 0.0, f"dyadic mismatch for {(m, n, k)}")
            np.testing.assert_array_equal(got_bf16, f32_to_bf16_bits_np(ref))

        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for m, n, k in ((6, 128, 256), (8, 256, 128)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            x_u16 = f32_to_bf16_bits_np(x_bf)
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, _ = _sim_hy4_fp8_gemm_m8_tc_v2_fast(x_u16, q, scales)
            v1_f32, _ = _sim_hy4_fp8_gemm_m8_tc_fast(x_u16, q, scales)
            self.assertLessEqual(float(np.abs(got_f32 - ref).max()), 2e-2)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, ref), 1)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, v1_f32), 1)

    def test_fp8_tc_m8_sk_v2_mma_lane_simulation_exact(self):
        """Mathematically prove hy4_fp8_gemm_m8_tc_sk_v2_fast (8 N/CTA, 4-way in-CTA split-K) vs numpy."""
        rng = np.random.default_rng(2034)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)

        for m, n, k in (
            (1, 128, 128),
            (3, 130, 256),
            (6, 128, 384),
            (8, 128, 512),
            (10, 128, 640),
            (6, 3072, 128),
            (8, 3072, 384),
        ):
            x_f32 = rng.choice(dyadic_x_vals, size=(m, k)).astype(np.float32)
            x_u16 = f32_to_bf16_bits_np(x_f32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, got_bf16 = _sim_hy4_fp8_gemm_m8_tc_sk_v2_fast(x_u16, q, scales)
            self.assertEqual(float(np.abs(got_f32 - ref).max()), 0.0, f"dyadic mismatch for {(m, n, k)}")
            np.testing.assert_array_equal(got_bf16, f32_to_bf16_bits_np(ref))

        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for m, n, k in ((6, 128, 384), (8, 128, 640)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            x_u16 = f32_to_bf16_bits_np(x_bf)
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            got_f32, _ = _sim_hy4_fp8_gemm_m8_tc_sk_v2_fast(x_u16, q, scales)
            sk4_f32, _ = _sim_hy4_fp8_gemm_m8_tc_sk4_fast(x_u16, q, scales)
            self.assertLessEqual(float(np.abs(got_f32 - ref).max()), 3e-2)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, ref), 1)
            self.assertLessEqual(_bf16_max_ulp_np(got_f32, sk4_f32), 1)

    def test_fp8_tc_m8_v3_and_sk_v3_mma_lane_simulation_exact(self):
        """Mathematically prove hy4_fp8_gemm_m8_tc_v3_fast and tc_sk_v3_fast (XOR-1 smem + HFMA2 decode) vs numpy."""
        rng = np.random.default_rng(2037)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)

        # Cover odd & even k_blocks, k_blocks < 8 and >= 8, M=1, 3, 6, 8, 10, N=128, 130, 576.
        for m, n, k in ((1, 128, 128), (3, 130, 256), (6, 128, 384), (8, 192, 512), (10, 128, 1152)):
            x_f32 = rng.choice(dyadic_x_vals, size=(m, k)).astype(np.float32)
            x_u16 = f32_to_bf16_bits_np(x_f32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            v3_f32, v3_bf16 = _sim_hy4_fp8_gemm_m8_tc_v3_fast(x_u16, q, scales)
            self.assertEqual(float(np.abs(v3_f32 - ref).max()), 0.0, f"tc_v3 dyadic mismatch for {(m, n, k)}")
            np.testing.assert_array_equal(v3_bf16, f32_to_bf16_bits_np(ref))

            sk3_f32, sk3_bf16 = _sim_hy4_fp8_gemm_m8_tc_sk_v3_fast(x_u16, q, scales)
            self.assertEqual(float(np.abs(sk3_f32 - ref).max()), 0.0, f"tc_sk_v3 dyadic mismatch for {(m, n, k)}")
            np.testing.assert_array_equal(sk3_bf16, f32_to_bf16_bits_np(ref))

        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for m, n, k in ((6, 128, 384), (8, 128, 1152)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            x_u16 = f32_to_bf16_bits_np(x_bf)
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            v3_f32, _ = _sim_hy4_fp8_gemm_m8_tc_v3_fast(x_u16, q, scales)
            sk3_f32, _ = _sim_hy4_fp8_gemm_m8_tc_sk_v3_fast(x_u16, q, scales)
            self.assertLessEqual(_bf16_max_ulp_np(v3_f32, ref), 1)
            self.assertLessEqual(_bf16_max_ulp_np(sk3_f32, ref), 1)

    def test_fp8_gemv_m1_v4_fast_all_hy4_shapes_bit_exact(self):
        """Verify hy4_fp8_gemv_m1_v4_fast (4 rows/CTA, 2x K-split) across all Hy4 shapes."""
        rng = np.random.default_rng(2038)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-1.0, -0.5, 0.0, 0.5, 1.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0], dtype=np.float32)
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)

        for n, k in ((128, 128), (130, 512), (576, 3072), (3072, 16384), (16384, 2048), (16384, 3072)):
            with self.subTest(mode="dyadic", n=n, k=k):
                x_f32 = rng.choice(dyadic_x_vals, size=(k,)).astype(np.float32)
                q = rng.choice(dyadic_fp8_codes, size=(n, k))
                scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v4 = _sim_hy4_fp8_gemv_m1_v4_fast(x_f32, q, scales)
                self.assertEqual(float(np.abs(got_v4 - ref).max()), 0.0)

        for n, k in ((3072, 16384), (16384, 3072), (576, 3072), (130, 1280)):
            with self.subTest(mode="gaussian", n=n, k=k):
                x_bf = f32_to_bf16_rn_np(rng.standard_normal((k,)).astype(np.float32))
                q = rng.choice(valid_codes, size=(n, k))
                scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v4 = _sim_hy4_fp8_gemv_m1_v4_fast(x_bf, q, scales)
                got_v2 = _sim_hy4_fp8_gemv_m1_v2_fast(x_bf, q, scales)
                ref_rms = np.float32(max(float(np.sqrt(np.mean(ref * ref))), 1.0))
                rel = np.abs(got_v4 - ref) / np.maximum(np.abs(ref), ref_rms)
                self.assertLessEqual(float(rel.max()), 1e-4)
                big = np.abs(ref) >= ref_rms * np.float32(0.05)
                self.assertLessEqual(_bf16_max_ulp_np(got_v4[big], got_v2[big]), 1)
                self.assertLessEqual(_bf16_max_ulp_np(got_v4[big], ref[big]), 1)

    def test_add_bias_strided_bf16_exact(self):
        """Verify hy4_add_bias_strided_bf16 vectorized and scalar paths + stride preservation."""
        rng = np.random.default_rng(2029)
        cases = (
            # (rows, width, dst_stride, aligned_ptrs)
            (1, 3072, 12288, True),    # Engram project into 4-stream IHC (M=1, fast uint4 path)
            (6, 3072, 12288, True),    # Speculative verify batch (M=6, fast uint4 path)
            (9, 1024, 1024, True),     # Exact 1-CTA width, dense stride
            (3, 1032, 2048, True),     # Partial second CTA (fast uint4 path)
            (4, 1029, 1031, True),     # Non-multiple-of-8 width & stride (scalar fallback)
            (2, 13, 20, True),         # Tiny odd width (scalar fallback)
            (2, 16, 32, False),        # Unaligned pointer fallback
        )
        sentinel = np.uint16(0xBEEF)
        for rows, width, dst_stride, aligned_ptrs in cases:
            src_f32 = f32_to_bf16_rn_np(rng.standard_normal((rows, width)).astype(np.float32))
            bias_f32 = f32_to_bf16_rn_np(rng.standard_normal((width,)).astype(np.float32))
            src_u16 = f32_to_bf16_bits_np(src_f32)
            bias_u16 = f32_to_bf16_bits_np(bias_f32)
            dst_init = np.full((rows, dst_stride), sentinel, dtype=np.uint16)

            got = _sim_hy4_add_bias_strided_bf16(
                src_u16, bias_u16, dst_init, rows, width, dst_stride, aligned_ptrs=aligned_ptrs
            )
            expected = f32_to_bf16_bits_np((src_f32 + bias_f32[None, :]).astype(np.float32))
            np.testing.assert_array_equal(got[:, :width], expected)
            if dst_stride > width:
                np.testing.assert_array_equal(got[:, width:], sentinel)

    def test_fp8_gemv_m1_fast_simulation_exact(self):
        """Verify hy4_fp8_gemv_m1_fast 8-warp row-pair indexing for K<=4096 and K>4096."""
        rng = np.random.default_rng(2027)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-1.0, -0.5, 0.0, 0.5, 1.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0], dtype=np.float32)

        for n, k in ((128, 256), (130, 5120)):
            x_f32 = rng.choice(dyadic_x_vals, size=(k,)).astype(np.float32)
            q = rng.choice(dyadic_fp8_codes, size=(n, k))
            scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
            ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
            got = _sim_hy4_fp8_gemv_m1_fast(x_f32, q, scales)
            self.assertEqual(float(np.abs(got - ref).max()), 0.0)

        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        for n, k in ((128, 3072), (128, 5120)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((k,)).astype(np.float32))
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=(n // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
            got = _sim_hy4_fp8_gemv_m1_fast(x_bf, q, scales)
            self.assertLessEqual(_bf16_max_ulp_np(got, ref), 1)

    def test_fp8_gemv_m1_v2_fast_all_hy4_shapes_bit_exact(self):
        """Verify hy4_fp8_gemv_m1_v2_fast parity across N in {576,1024,1536,3072,16384} and K in {512,1024,1536,3072,16384}."""
        rng = np.random.default_rng(2028)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-1.0, -0.5, 0.0, 0.5, 1.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0], dtype=np.float32)
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)

        # 1. Exact dyadic zero-error check across all Hy4 decode shapes (including N=576 non-multiple of 128 and K=16384).
        shapes = [
            (576, 512),
            (576, 3072),
            (1024, 1024),
            (1024, 3072),
            (1536, 1536),
            (1536, 3072),
            (3072, 512),
            (3072, 1024),
            (3072, 1536),
            (3072, 3072),
            (3072, 16384),
            (16384, 512),
            (16384, 1536),
            (16384, 3072),
        ]
        for n, k in shapes:
            with self.subTest(mode="dyadic", n=n, k=k):
                x_f32 = rng.choice(dyadic_x_vals, size=(k,)).astype(np.float32)
                q = rng.choice(dyadic_fp8_codes, size=(n, k))
                scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v2 = _sim_hy4_fp8_gemv_m1_v2_fast(x_f32, q, scales)
                self.assertEqual(float(np.abs(got_v2 - ref).max()), 0.0)

        # 2. Bit-exact parity between hy4_fp8_gemv_m1_fast and hy4_fp8_gemv_m1_v2_fast on continuous Gaussian data.
        for n, k in ((576, 3072), (1024, 1536), (130, 5120)):
            with self.subTest(mode="v1_vs_v2", n=n, k=k):
                x_bf = f32_to_bf16_rn_np(rng.standard_normal((k,)).astype(np.float32))
                q = rng.choice(valid_codes, size=(n, k))
                scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v1 = _sim_hy4_fp8_gemv_m1_fast(x_bf, q, scales)
                got_v2 = _sim_hy4_fp8_gemv_m1_v2_fast(x_bf, q, scales)
                self.assertLessEqual(_bf16_max_ulp_np(got_v2, ref), 1)
                self.assertEqual(_bf16_max_ulp_np(got_v1, got_v2), 0)

        # 3. Continuous Gaussian check on full-scale o_proj (3072 x 16384) and q_b_proj (16384 x 1536) + (16384 x 16384) slice.
        for n, k in ((3072, 16384), (16384, 1536), (576, 16384)):
            with self.subTest(mode="gaussian_large", n=n, k=k):
                x_bf = f32_to_bf16_rn_np(rng.standard_normal((k,)).astype(np.float32))
                q = rng.choice(valid_codes, size=(n, k))
                scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v2 = _sim_hy4_fp8_gemv_m1_v2_fast(x_bf, q, scales)
                self.assertLessEqual(_bf16_max_ulp_np(got_v2, ref), 1)

    def test_fp8_gemv_m1_v3_fast_all_hy4_shapes_bit_exact(self):
        """Verify hy4_fp8_gemv_m1_v3_fast (8 rows/CTA, 2 rows/warp) across Hy4 shapes including (16384, 2048)."""
        rng = np.random.default_rng(2032)
        dyadic_fp8_codes = np.array([
            c for c in range(256)
            if (c & 0x7F) != 0x7F and float(_FP8_E4M3[c]) in (-1.0, -0.5, 0.0, 0.5, 1.0)
        ], dtype=np.uint8)
        dyadic_x_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        dyadic_scales = np.array([0.25, 0.5, 1.0], dtype=np.float32)
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)

        # 1. Exact dyadic zero-error check across Hy4 shapes + odd N + short/unaligned K.
        shapes = [
            (128, 128),
            (128, 256),
            (130, 1280),
            (576, 512),
            (576, 3072),
            (1024, 3072),
            (1536, 1536),
            (3072, 3072),
            (3072, 16384),
            (16384, 2048),
            (16384, 1536),
        ]
        for n, k in shapes:
            with self.subTest(mode="dyadic", n=n, k=k):
                x_f32 = rng.choice(dyadic_x_vals, size=(k,)).astype(np.float32)
                q = rng.choice(dyadic_fp8_codes, size=(n, k))
                scales = rng.choice(dyadic_scales, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_f32 @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v3 = _sim_hy4_fp8_gemv_m1_v3_fast(x_f32, q, scales)
                self.assertEqual(float(np.abs(got_v3 - ref).max()), 0.0)

        # 2. Continuous Gaussian check including exact bottleneck (16384, 2048) and (3072, 16384).
        for n, k in ((16384, 2048), (3072, 16384), (576, 3072), (130, 1280)):
            with self.subTest(mode="gaussian", n=n, k=k):
                x_bf = f32_to_bf16_rn_np(rng.standard_normal((k,)).astype(np.float32))
                q = rng.choice(valid_codes, size=(n, k))
                scales = rng.uniform(1e-3, 5e-2, size=((n + 127) // 128, k // 128)).astype(np.float32)
                s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:n, :k]
                ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)
                got_v3 = _sim_hy4_fp8_gemv_m1_v3_fast(x_bf, q, scales)
                got_v2 = _sim_hy4_fp8_gemv_m1_v2_fast(x_bf, q, scales)
                self.assertLessEqual(_bf16_max_ulp_np(got_v3, got_v2), 1)
                big = np.abs(ref) >= 1e-1
                self.assertLessEqual(_bf16_max_ulp_np(got_v3[big], ref[big]), 1)
                ref_rms = np.float32(max(float(np.sqrt(np.mean(ref * ref))), 1.0))
                rel = np.abs(got_v3 - ref) / np.maximum(np.abs(ref), ref_rms)
                self.assertLessEqual(float(rel.max()), 1e-4)

    def test_fp8_grouped_accumulation_matches_fp32_reference(self):
        rng = np.random.default_rng(1701)
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        decoded_lut = _sim_decode_fp8_scaled256_all256()
        for m, n, k in ((1, 128, 1024), (6, 128, 3072)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=(n // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)
            ref = x_bf @ (_FP8_E4M3[q] * s_exp).T

            # Model 16-element lane chunks scaled once per 128-K group after *256.
            w_scaled256 = (decoded_lut[q] / np.float32(256.0)).reshape(n, k // 128, 128)
            x_g = x_bf.reshape(m, k // 128, 128)
            g_dots = np.einsum("mgk,ngk->mng", x_g, w_scaled256, dtype=np.float32)
            s_rows = np.repeat(scales, 128, axis=0)[None, :, :]
            fast = ((g_dots * np.float32(256.0)) * s_rows).sum(axis=-1, dtype=np.float32)
            self.assertLessEqual(_bf16_max_ulp_np(fast, ref), 1)
            rel = np.abs(fast - ref) / np.maximum(np.abs(ref), np.float32(1.0))
            self.assertLessEqual(float(rel.max()), 1e-3)

    def test_ihc_splitk_and_rmsnorm_math(self):
        rng = np.random.default_rng(1702)
        m, streams, hidden = 2, 4, 3072
        width = streams * hidden
        splits = 8
        norm_eps, hc_eps = np.float32(1e-5), np.float32(1e-6)

        x = f32_to_bf16_rn_np(rng.standard_normal((m, width)).astype(np.float32))
        fn = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
        base = rng.standard_normal(2 * streams).astype(np.float32)
        scale = np.array([1.72, -0.53], dtype=np.float32)

        # Reference single-pass math.
        ss_ref = (x * x).sum(axis=-1, dtype=np.float32)
        inv_ref = np.float32(1.0) / np.sqrt(ss_ref / np.float32(width) + norm_eps)
        dots_ref = (x @ fn.T).astype(np.float32)

        # Stage-1 split-K model: 8 splits of 1536 elements each.
        x_s = x.reshape(m, splits, width // splits)
        fn_s = fn.reshape(2 * streams, splits, width // splits)
        dot_partials = np.einsum("msk,gsk->mgs", x_s, fn_s, dtype=np.float32)
        ss_partials = (x_s * x_s).sum(axis=-1, dtype=np.float32)
        dots_fast = dot_partials.sum(axis=-1, dtype=np.float32)
        ss_fast = ss_partials.sum(axis=-1, dtype=np.float32)
        inv_fast = np.float32(1.0) / np.sqrt(ss_fast / np.float32(width) + norm_eps)

        def finish(dots, inv):
            norm = dots * inv[:, None]
            sc = np.repeat(scale, streams)[None, :]
            logit = norm * sc + base[None, :]
            sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-logit))
            pre = sig[:, :streams] + hc_eps
            post = np.float32(2.0) * sig[:, streams:] + hc_eps
            collapsed = np.einsum("ms,msh->mh", pre, x.reshape(m, streams, hidden), dtype=np.float32)
            return post, collapsed

        post_ref, col_ref = finish(dots_ref, inv_ref)
        post_fast, col_fast = finish(dots_fast, inv_fast)
        self.assertLessEqual(float(np.abs(post_fast - post_ref).max()), 1e-6)
        self.assertLessEqual(_bf16_max_ulp_np(col_fast, col_ref), 1)
        self.assertLessEqual(float(np.abs(col_fast - col_ref).max()), 1e-5)

        # RMSNorm exact BF16 intermediate rounding check across Hy4 widths.
        for norm_w in (1024, 3072, 12288):
            rx = f32_to_bf16_rn_np(rng.standard_normal((m, norm_w)).astype(np.float32))
            rw = f32_to_bf16_rn_np((rng.standard_normal(norm_w) + 1.0).astype(np.float32))
            inv = np.float32(1.0) / np.sqrt((rx * rx).sum(axis=-1, dtype=np.float32) / np.float32(norm_w) + norm_eps)
            normalized = f32_to_bf16_rn_np(rx * inv[:, None])
            expected = f32_to_bf16_bits_np(normalized * rw[None, :])
            # Verify vector-chunked sum of squares matches exact BF16 output.
            ss_vec = (rx * rx).reshape(m, -1, 8).sum(axis=-1, dtype=np.float32).sum(axis=-1, dtype=np.float32)
            inv_vec = np.float32(1.0) / np.sqrt(ss_vec / np.float32(norm_w) + norm_eps)
            got = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rx * inv_vec[:, None]) * rw[None, :])
            np.testing.assert_array_equal(got, expected)

    def test_fused_ihc_pre_rmsnorm_matches_unfused_3stage(self):
        """Verify hy4_ihc_pre_rmsnorm_fast parity vs pre_dots + pre + rmsnorm (dyadic + Gaussian)."""
        rng = np.random.default_rng(2030)
        streams, hidden = 4, 3072
        width = streams * hidden

        # 1. Exact dyadic test: associative FP32 sums -> 0.0 / 0 ULP exact match (including partial & multi-8-row groups)!
        dyadic_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float32)
        for rows in (1, 3, 8, 10):
            s_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))
            fn = rng.choice(np.array([-0.0625, 0.0, 0.0625], dtype=np.float32), size=(2 * streams, width))
            base = rng.choice(dyadic_vals, size=(2 * streams,)).astype(np.float32)
            scale = np.array([0.5, -0.25], dtype=np.float32)
            nw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))

            post_ref, out_ref = _sim_hy4_ihc_pre_unfused_3stage(s_u16, fn, base, scale, nw_u16)
            post_got, out_got = _sim_hy4_ihc_pre_rmsnorm_fast(s_u16, fn, base, scale, nw_u16)
            np.testing.assert_array_equal(post_got, post_ref)
            np.testing.assert_array_equal(out_got, out_ref)

        # 2. Realistic continuous Gaussian BF16/FP32 across decode (M=1), verify (M=6), and prefill groups (M=8, 16).
        for rows in (1, 6, 8, 16):
            s_bf = f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32))
            s_u16 = f32_to_bf16_bits_np(s_bf)
            fn = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
            base = rng.standard_normal(2 * streams).astype(np.float32)
            scale = np.array([1.72, -0.53], dtype=np.float32)
            nw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))

            post_ref, out_ref = _sim_hy4_ihc_pre_unfused_3stage(s_u16, fn, base, scale, nw_u16)
            post_got, out_got = _sim_hy4_ihc_pre_rmsnorm_fast(s_u16, fn, base, scale, nw_u16)
            self.assertLessEqual(float(np.abs(post_got - post_ref).max()), 1e-6)
            f_got, f_ref = _u16_to_f32_np(out_got), _u16_to_f32_np(out_ref)
            self.assertLessEqual(float(np.abs(f_got - f_ref).max()), 2e-2)
            sig = np.abs(f_ref) >= 1e-2
            self.assertLessEqual(_bf16_max_ulp_np(f_got[sig], f_ref[sig]), 2)
            # >99.9% of elements match bit-for-bit (0 ULP); tiny 1-2 ULP deltas arise only at
            # BF16 tie boundaries after FP32 reduction reordering of pre_w.
            exact_frac = float(np.mean(out_got == out_ref))
            self.assertGreaterEqual(exact_frac, 0.999)

    def test_fused_rmsnorm_ihc_post_matches_unfused_2stage_and_inplace(self):
        """Verify hy4_rmsnorm_ihc_post_fast parity vs rmsnorm + ihc_post (out-of-place & in-place)."""
        rng = np.random.default_rng(2031)
        streams, hidden = 4, 3072

        # 1. Exact dyadic test -> bit-exact 0 ULP match!
        dyadic_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        for rows in (1, 3):
            blk_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, hidden)).astype(np.float32))
            nw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))
            post = rng.choice(np.array([0.25, 0.5, 1.0, 1.5], dtype=np.float32), size=(rows, streams))
            s_in = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))

            ref = _sim_hy4_rmsnorm_ihc_post_unfused_2stage(blk_u16, nw_u16, post, s_in)
            got_oop = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, nw_u16, post, s_in, in_place=False)
            s_inplace = s_in.copy()
            got_ip = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, nw_u16, post, s_inplace, in_place=True)
            np.testing.assert_array_equal(got_oop, ref)
            np.testing.assert_array_equal(got_ip, ref)

        # 2. Realistic continuous Gaussian BF16 across decode (M=1) and DFly2 verify (M=6).
        for rows in (1, 6):
            blk_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32)))
            nw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))
            post = rng.uniform(0.05, 1.95, size=(rows, streams)).astype(np.float32)
            s_in = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32)))

            ref = _sim_hy4_rmsnorm_ihc_post_unfused_2stage(blk_u16, nw_u16, post, s_in)
            got_oop = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, nw_u16, post, s_in, in_place=False)
            s_inplace = s_in.copy()
            got_ip = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, nw_u16, post, s_inplace, in_place=True)
            np.testing.assert_array_equal(got_ip, got_oop)
            self.assertLessEqual(_bf16_max_ulp_np(_u16_to_f32_np(got_oop), _u16_to_f32_np(ref)), 1)

    def test_fused_rmsnorm_ihc_post_pre_rmsnorm_matches_unfused(self):
        """Verify hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast parity vs rmsnorm_ihc_post_fast + ihc_pre_rmsnorm_fused_fast."""
        rng = np.random.default_rng(2035)
        streams, hidden = 4, 3072
        width = streams * hidden

        # 1. Exact dyadic test -> bit-exact 0 ULP match vs unfused rmsnorm_ihc_post_fast + ihc_pre_rmsnorm_fused_fast!
        dyadic_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float32)
        for rows in (1, 3):
            blk_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, hidden)).astype(np.float32))
            pnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))
            post_in = rng.choice(np.array([0.25, 0.5, 1.0], dtype=np.float32), size=(rows, streams))
            s_in = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))
            n_w = rng.choice(np.array([-0.0625, 0.0, 0.0625], dtype=np.float32), size=(2 * streams, width))
            n_base = rng.choice(dyadic_vals, size=(2 * streams,)).astype(np.float32)
            n_scale = np.array([0.5, -0.25], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))

            ref_streams = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, pnw_u16, post_in, s_in, in_place=False)
            ref_post, ref_hidden = _sim_hy4_ihc_pre_rmsnorm_fused_fast(ref_streams, n_w, n_base, n_scale, nnw_u16)

            got_streams, got_post, got_hidden = _sim_hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            np.testing.assert_array_equal(got_streams, ref_streams)
            np.testing.assert_array_equal(got_post, ref_post)
            np.testing.assert_array_equal(got_hidden, ref_hidden)

        # 2. Realistic continuous Gaussian BF16/FP32 across M=1, M=6, M=8.
        for rows in (1, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32)))
            pnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))
            post_in = rng.uniform(0.05, 1.95, size=(rows, streams)).astype(np.float32)
            s_in = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32)))
            n_w = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
            n_base = rng.standard_normal(2 * streams).astype(np.float32)
            n_scale = np.array([1.72, -0.53], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))

            ref_streams = _sim_hy4_rmsnorm_ihc_post_fast(blk_u16, pnw_u16, post_in, s_in, in_place=False)
            ref_post, ref_hidden = _sim_hy4_ihc_pre_rmsnorm_fused_fast(ref_streams, n_w, n_base, n_scale, nnw_u16)

            got_streams, got_post, got_hidden = _sim_hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            self.assertLessEqual(_bf16_max_ulp_np(_u16_to_f32_np(got_streams), _u16_to_f32_np(ref_streams)), 1)
            self.assertLessEqual(float(np.abs(got_post - ref_post).max()), 1e-6)
            self.assertLessEqual(_bf16_max_ulp_np(_u16_to_f32_np(got_hidden), _u16_to_f32_np(ref_hidden)), 1)

    def test_fused_ihc_post_pre_rmsnorm_matches_unfused(self):
        """Verify hy4_ihc_post_pre_rmsnorm_fused_fast parity vs ihc_post_fast + ihc_pre_rmsnorm_fused_fast."""
        rng = np.random.default_rng(2036)
        streams, hidden = 4, 3072
        width = streams * hidden

        # 1. Exact dyadic test -> bit-exact 0 ULP match!
        dyadic_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float32)
        for rows in (1, 3):
            blk_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, hidden)).astype(np.float32))
            post_in = rng.choice(np.array([0.25, 0.5, 1.0], dtype=np.float32), size=(rows, streams))
            s_in = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))
            n_w = rng.choice(np.array([-0.0625, 0.0, 0.0625], dtype=np.float32), size=(2 * streams, width))
            n_base = rng.choice(dyadic_vals, size=(2 * streams,)).astype(np.float32)
            n_scale = np.array([0.5, -0.25], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))

            ref_streams = _sim_hy4_ihc_post_unfused(blk_u16, post_in, s_in)
            ref_post, ref_hidden = _sim_hy4_ihc_pre_rmsnorm_fused_fast(ref_streams, n_w, n_base, n_scale, nnw_u16)

            got_streams, got_post, got_hidden = _sim_hy4_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            np.testing.assert_array_equal(got_streams, ref_streams)
            np.testing.assert_array_equal(got_post, ref_post)
            np.testing.assert_array_equal(got_hidden, ref_hidden)

        # 2. Realistic continuous Gaussian BF16/FP32 across M=1, M=6, M=8.
        for rows in (1, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32)))
            post_in = rng.uniform(0.05, 1.95, size=(rows, streams)).astype(np.float32)
            s_in = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32)))
            n_w = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
            n_base = rng.standard_normal(2 * streams).astype(np.float32)
            n_scale = np.array([1.72, -0.53], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))

            ref_streams = _sim_hy4_ihc_post_unfused(blk_u16, post_in, s_in)
            ref_post, ref_hidden = _sim_hy4_ihc_pre_rmsnorm_fused_fast(ref_streams, n_w, n_base, n_scale, nnw_u16)

            got_streams, got_post, got_hidden = _sim_hy4_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            np.testing.assert_array_equal(got_streams, ref_streams)
            self.assertLessEqual(float(np.abs(got_post - ref_post).max()), 1e-6)
            self.assertLessEqual(_bf16_max_ulp_np(_u16_to_f32_np(got_hidden), _u16_to_f32_np(ref_hidden)), 1)

    def test_split16_rmsnorm_ihc_post_pre_matches_fused(self):
        """Verify 16-CTA Stage1+Stage2 (post-norm) parity vs hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast."""
        rng = np.random.default_rng(2039)
        streams, hidden = 4, 3072
        width = streams * hidden

        # 1. Exact dyadic test -> bit-exact 0 ULP match across M=1, 3, 6, 8!
        dyadic_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float32)
        for rows in (1, 3, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, hidden)).astype(np.float32))
            pnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))
            post_in = rng.choice(np.array([0.25, 0.5, 1.0], dtype=np.float32), size=(rows, streams))
            s_in = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))
            n_w = rng.choice(np.array([-0.0625, 0.0, 0.0625], dtype=np.float32), size=(2 * streams, width))
            n_base = rng.choice(dyadic_vals, size=(2 * streams,)).astype(np.float32)
            n_scale = np.array([0.5, -0.25], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))

            ref_streams, ref_post, ref_hidden = _sim_hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            got_streams, partials = _sim_hy4_rmsnorm_ihc_post_pre_split_stage1_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w
            )
            got_post, got_hidden = _sim_hy4_ihc_pre_rmsnorm_split_stage2_fast(
                got_streams, partials, n_base, n_scale, nnw_u16
            )
            self.assertEqual(partials.shape, (rows, 16, 9))
            np.testing.assert_array_equal(got_streams, ref_streams)
            self.assertLessEqual(float(np.abs(got_post - ref_post).max()), 1e-6)
            np.testing.assert_array_equal(got_hidden, ref_hidden)

        # 2. Realistic continuous Gaussian BF16/FP32 across M=1, M=6, M=8.
        for rows in (1, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32)))
            pnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))
            post_in = rng.uniform(0.05, 1.95, size=(rows, streams)).astype(np.float32)
            s_in = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32)))
            n_w = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
            n_base = rng.standard_normal(2 * streams).astype(np.float32)
            n_scale = np.array([1.72, -0.53], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))

            ref_streams, ref_post, ref_hidden = _sim_hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            got_streams, partials = _sim_hy4_rmsnorm_ihc_post_pre_split_stage1_fast(
                blk_u16, pnw_u16, post_in, s_in, n_w
            )
            got_post, got_hidden = _sim_hy4_ihc_pre_rmsnorm_split_stage2_fast(
                got_streams, partials, n_base, n_scale, nnw_u16
            )
            self.assertTrue(np.all(np.isfinite(partials)))
            # Verify split partials sum accurately to full-width dots and stream sum-of-squares.
            got_s_flat = _u16_to_f32_np(got_streams.reshape(rows, width))
            ref_dots = (got_s_flat @ n_w.T).astype(np.float32)
            ref_ss = (got_s_flat * got_s_flat).sum(axis=-1, dtype=np.float32)
            self.assertLessEqual(float(np.abs(partials[:, :, :8].sum(axis=1, dtype=np.float32) - ref_dots).max()), 1e-4)
            self.assertLessEqual(
                float(np.abs(partials[:, :, 8].sum(axis=1, dtype=np.float32) - ref_ss).max()) / float(ref_ss.max()),
                1e-5,
            )
            self.assertLessEqual(_bf16_max_ulp_np(_u16_to_f32_np(got_streams), _u16_to_f32_np(ref_streams)), 1)
            self.assertLessEqual(float(np.abs(got_post - ref_post).max()), 1e-5)
            f_got, f_ref = _u16_to_f32_np(got_hidden), _u16_to_f32_np(ref_hidden)
            self.assertLessEqual(float(np.abs(f_got - f_ref).max()), 2e-2)
            sig = np.abs(f_ref) >= 1e-2
            self.assertLessEqual(_bf16_max_ulp_np(f_got[sig], f_ref[sig]), 2)
            self.assertGreaterEqual(float(np.mean(got_hidden == ref_hidden)), 0.999)

    def test_split16_ihc_post_pre_matches_fused(self):
        """Verify 16-CTA Stage1+Stage2 (non-post-norm) parity vs hy4_ihc_post_pre_rmsnorm_fused_fast."""
        rng = np.random.default_rng(2040)
        streams, hidden = 4, 3072
        width = streams * hidden

        # 1. Exact dyadic test -> bit-exact 0 ULP match across M=1, 3, 6, 8!
        dyadic_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float32)
        for rows in (1, 3, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, hidden)).astype(np.float32))
            post_in = rng.choice(np.array([0.25, 0.5, 1.0], dtype=np.float32), size=(rows, streams))
            s_in = f32_to_bf16_bits_np(rng.choice(dyadic_vals, size=(rows, streams, hidden)).astype(np.float32))
            n_w = rng.choice(np.array([-0.0625, 0.0, 0.0625], dtype=np.float32), size=(2 * streams, width))
            n_base = rng.choice(dyadic_vals, size=(2 * streams,)).astype(np.float32)
            n_scale = np.array([0.5, -0.25], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(rng.choice(np.array([0.5, 1.0, 2.0], dtype=np.float32), size=(hidden,)))

            ref_streams, ref_post, ref_hidden = _sim_hy4_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            got_streams, partials = _sim_hy4_ihc_post_pre_split_stage1_fast(
                blk_u16, post_in, s_in, n_w
            )
            got_post, got_hidden = _sim_hy4_ihc_pre_rmsnorm_split_stage2_fast(
                got_streams, partials, n_base, n_scale, nnw_u16
            )
            self.assertEqual(partials.shape, (rows, 16, 9))
            np.testing.assert_array_equal(got_streams, ref_streams)
            np.testing.assert_array_equal(got_post, ref_post)
            np.testing.assert_array_equal(got_hidden, ref_hidden)

        # 2. Realistic continuous Gaussian BF16/FP32 across M=1, M=6, M=8.
        for rows in (1, 6, 8):
            blk_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32)))
            post_in = rng.uniform(0.05, 1.95, size=(rows, streams)).astype(np.float32)
            s_in = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32)))
            n_w = (rng.standard_normal((2 * streams, width)) * (width ** -0.5)).astype(np.float32)
            n_base = rng.standard_normal(2 * streams).astype(np.float32)
            n_scale = np.array([1.72, -0.53], dtype=np.float32)
            nnw_u16 = f32_to_bf16_bits_np(f32_to_bf16_rn_np((rng.standard_normal(hidden) + 1.0).astype(np.float32)))

            ref_streams, ref_post, ref_hidden = _sim_hy4_ihc_post_pre_rmsnorm_fused_fast(
                blk_u16, post_in, s_in, n_w, n_base, n_scale, nnw_u16
            )
            got_streams, partials = _sim_hy4_ihc_post_pre_split_stage1_fast(
                blk_u16, post_in, s_in, n_w
            )
            got_post, got_hidden = _sim_hy4_ihc_pre_rmsnorm_split_stage2_fast(
                got_streams, partials, n_base, n_scale, nnw_u16
            )
            self.assertTrue(np.all(np.isfinite(partials)))
            np.testing.assert_array_equal(got_streams, ref_streams)
            self.assertLessEqual(float(np.abs(got_post - ref_post).max()), 1e-5)
            f_got, f_ref = _u16_to_f32_np(got_hidden), _u16_to_f32_np(ref_hidden)
            self.assertLessEqual(float(np.abs(f_got - f_ref).max()), 2e-2)
            sig = np.abs(f_ref) >= 1e-2
            self.assertLessEqual(_bf16_max_ulp_np(f_got[sig], f_ref[sig]), 2)
            self.assertGreaterEqual(float(np.mean(got_hidden == ref_hidden)), 0.999)

    def test_offline_sm80_build_and_zero_spill_audit(self):
        nvcc = os.environ.get("NVCC") or (str(LOCAL_NVCC) if LOCAL_NVCC.is_file() else None)
        if nvcc is None:
            self.skipTest("offline SM80 nvcc toolchain not present")
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = fast_build.build_hy4_fast_fp8_ihc(out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(len(manifest["kernels"]), len(fast_build.ALL_ENTRIES))
            for entry in manifest["kernels"]:
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertEqual(entry["cuobjdump"]["LOCAL"], 0)
                self.assertEqual(entry["cuobjdump"]["STACK"], 0)
                self.assertEqual(entry["cuobjdump"]["REG"], ptxas["registers"])
                self.assertLessEqual(entry["cuobjdump"]["REG"], 64)
            audited = audit_pack(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(fast_build.ALL_ENTRIES))

            # Verify SM80 Tensor Core HMMA.16816.F32.BF16 and 128-bit LDG.E.128 emission.
            fp8_cubin = out_dir / next(
                e["cubin"] for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_FAST
            )
            sass = subprocess.check_output([cuobjdump, "--dump-sass", str(fp8_cubin)], text=True)

            def _func_sass(symbol: str) -> str:
                marker = f"Function : {symbol}"
                start = sass.index(marker)
                nxt = sass.find("Function :", start + len(marker))
                return sass[start:] if nxt == -1 else sass[start:nxt]

            tc_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_FAST)
            self.assertGreaterEqual(tc_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("LDG.E.128", tc_sass)
            self.assertIn("LDS.128", tc_sass)

            sk4_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_SK4_FAST)
            self.assertGreaterEqual(sk4_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("LDG.E.128", sk4_sass)
            self.assertIn("LDS.128", sk4_sass)
            self.assertIn("STS.128", sk4_sass)
            self.assertEqual(sk4_sass.count("BAR.SYNC"), 1)
            sk4_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_SK4_FAST
            )
            self.assertLessEqual(sk4_entry["cuobjdump"]["SHARED"], 8704)

            m1_sass = _func_sass(fast_build.FP8_GEMV_M1_FAST)
            self.assertIn("LDG.E.EF.128", m1_sass)
            self.assertIn("LDS.128", m1_sass)

            m1_v2_sass = _func_sass(fast_build.FP8_GEMV_M1_V2_FAST)
            self.assertIn("LDG.E.EF.128", m1_v2_sass)
            self.assertIn("LDS.128", m1_v2_sass)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", m1_v2_sass))
            m1_v2_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMV_M1_V2_FAST
            )
            self.assertEqual(m1_v2_entry["num_warps"], 4)
            self.assertLessEqual(m1_v2_entry["cuobjdump"]["REG"], 64)

            m1_v3_sass = _func_sass(fast_build.FP8_GEMV_M1_V3_FAST)
            self.assertIn("LDG.E.EF.128", m1_v3_sass)
            self.assertIn("LDG.E.128", m1_v3_sass)
            self.assertEqual(m1_v3_sass.count("BAR.SYNC"), 0)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", m1_v3_sass))
            m1_v3_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMV_M1_V3_FAST
            )
            self.assertEqual(m1_v3_entry["num_warps"], 4)
            self.assertEqual(m1_v3_entry["cuobjdump"]["SHARED"], 0)
            self.assertLessEqual(m1_v3_entry["cuobjdump"]["REG"], 44)

            tc_v2_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_V2_FAST)
            self.assertGreaterEqual(tc_v2_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("LDG.E.EF.128", tc_v2_sass)
            self.assertIn("LDG.E.128", tc_v2_sass)
            self.assertEqual(tc_v2_sass.count("BAR.SYNC"), 0)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", tc_v2_sass))
            tc_v2_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_V2_FAST
            )
            self.assertEqual(tc_v2_entry["num_warps"], 4)
            self.assertEqual(tc_v2_entry["cuobjdump"]["SHARED"], 0)
            self.assertLessEqual(tc_v2_entry["cuobjdump"]["REG"], 48)

            sk_v2_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_SK_V2_FAST)
            self.assertGreaterEqual(sk_v2_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("LDG.E.EF.128", sk_v2_sass)
            self.assertIn("LDG.E.128", sk_v2_sass)
            self.assertIn("STS.64", sk_v2_sass)
            self.assertIn("LDS.64", sk_v2_sass)
            self.assertEqual(sk_v2_sass.count("BAR.SYNC"), 1)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sk_v2_sass))
            sk_v2_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_SK_V2_FAST
            )
            self.assertEqual(sk_v2_entry["num_warps"], 4)
            self.assertLessEqual(sk_v2_entry["cuobjdump"]["SHARED"], 768)
            self.assertLessEqual(sk_v2_entry["cuobjdump"]["REG"], 48)

            tc_v3_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_V3_FAST)
            self.assertGreaterEqual(tc_v3_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("HFMA2.BF16_V2", tc_v3_sass)
            self.assertNotIn("HADD2.F32", tc_v3_sass)
            self.assertIn("LDG.E.EF.128", tc_v3_sass)
            self.assertIn("LDGSTS.E.128", tc_v3_sass)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", tc_v3_sass))
            tc_v3_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_V3_FAST
            )
            self.assertEqual(tc_v3_entry["num_warps"], 4)
            self.assertEqual(tc_v3_entry["cuobjdump"]["SHARED"], 8192)
            self.assertLessEqual(tc_v3_entry["cuobjdump"]["REG"], 64)

            sk_v3_sass = _func_sass(fast_build.FP8_GEMM_M8_TC_SK_V3_FAST)
            self.assertGreaterEqual(sk_v3_sass.count("HMMA.16816.F32.BF16"), 8)
            self.assertIn("HFMA2.BF16_V2", sk_v3_sass)
            self.assertNotIn("HADD2.F32", sk_v3_sass)
            self.assertIn("LDG.E.EF.128", sk_v3_sass)
            self.assertIn("LDGSTS.E.128", sk_v3_sass)
            self.assertEqual(sk_v3_sass.count("BAR.SYNC"), 1)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sk_v3_sass))
            sk_v3_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMM_M8_TC_SK_V3_FAST
            )
            self.assertEqual(sk_v3_entry["num_warps"], 8)
            self.assertEqual(sk_v3_entry["cuobjdump"]["SHARED"], 32768)
            self.assertLessEqual(sk_v3_entry["cuobjdump"]["REG"], 64)

            m1_v4_sass = _func_sass(fast_build.FP8_GEMV_M1_V4_FAST)
            self.assertIn("LDG.E.EF.128", m1_v4_sass)
            self.assertIn("LDG.E.128", m1_v4_sass)
            self.assertEqual(m1_v4_sass.count("BAR.SYNC"), 1)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", m1_v4_sass))
            m1_v4_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.FP8_GEMV_M1_V4_FAST
            )
            self.assertEqual(m1_v4_entry["num_warps"], 4)
            self.assertEqual(m1_v4_entry["cuobjdump"]["SHARED"], 32)
            self.assertLessEqual(m1_v4_entry["cuobjdump"]["REG"], 40)

            ihc_cubin = out_dir / next(
                e["cubin"] for e in manifest["kernels"] if e["name"] == fast_build.ADD_BIAS_STRIDED_BF16
            )
            ihc_sass = subprocess.check_output([cuobjdump, "--dump-sass", str(ihc_cubin)], text=True)

            def _ihc_func_sass(symbol: str) -> str:
                marker = f"Function : {symbol}"
                start = ihc_sass.index(marker)
                nxt = ihc_sass.find("Function :", start + len(marker))
                return ihc_sass[start:] if nxt == -1 else ihc_sass[start:nxt]

            bias_sass = _ihc_func_sass(fast_build.ADD_BIAS_STRIDED_BF16)
            self.assertIn("LDG.E.128", bias_sass)
            self.assertIn("STG.E.128", bias_sass)
            self.assertIn("F2FP.BF16", bias_sass)

            pre_rmsnorm_sass = _ihc_func_sass(fast_build.IHC_PRE_RMSNORM_FAST)
            self.assertIn("LDGSTS.E.BYPASS.128", pre_rmsnorm_sass)
            self.assertIn("LDG.E.128", pre_rmsnorm_sass)
            self.assertIn("STG.E.128", pre_rmsnorm_sass)
            self.assertIn("F2FP.BF16", pre_rmsnorm_sass)
            self.assertIn("BAR.SYNC", pre_rmsnorm_sass)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", pre_rmsnorm_sass))
            pre_rmsnorm_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.IHC_PRE_RMSNORM_FAST
            )
            self.assertLessEqual(pre_rmsnorm_entry["cuobjdump"]["SHARED"], 16384)

            rmsnorm_post_sass = _ihc_func_sass(fast_build.RMSNORM_IHC_POST_FAST)
            self.assertIn("LDG.E.128", rmsnorm_post_sass)
            self.assertIn("STG.E.128", rmsnorm_post_sass)
            self.assertIn("F2FP.BF16", rmsnorm_post_sass)
            self.assertIn("BAR.SYNC", rmsnorm_post_sass)
            rmsnorm_post_entry = next(
                e for e in manifest["kernels"] if e["name"] == fast_build.RMSNORM_IHC_POST_FAST
            )
            self.assertLessEqual(rmsnorm_post_entry["cuobjdump"]["SHARED"], 16384)

            rmsnorm_post_pre_sass = _ihc_func_sass(fast_build.RMSNORM_IHC_POST_PRE_RMSNORM_FUSED_FAST)
            self.assertIn("LDG.E.EF.128", rmsnorm_post_pre_sass)
            self.assertIn("LDG.E.128", rmsnorm_post_pre_sass)
            self.assertIn("STG.E.128", rmsnorm_post_pre_sass)
            self.assertIn("STS.128", rmsnorm_post_pre_sass)
            self.assertIn("F2FP.BF16", rmsnorm_post_pre_sass)
            self.assertEqual(rmsnorm_post_pre_sass.count("BAR.SYNC"), 5)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", rmsnorm_post_pre_sass))
            rmsnorm_post_pre_entry = next(
                e for e in manifest["kernels"]
                if e["name"] == fast_build.RMSNORM_IHC_POST_PRE_RMSNORM_FUSED_FAST
            )
            self.assertEqual(rmsnorm_post_pre_entry["num_warps"], 16)
            self.assertLessEqual(rmsnorm_post_pre_entry["cuobjdump"]["SHARED"], 25204)
            self.assertLessEqual(rmsnorm_post_pre_entry["cuobjdump"]["REG"], 64)

            post_pre_sass = _ihc_func_sass(fast_build.IHC_POST_PRE_RMSNORM_FUSED_FAST)
            self.assertIn("LDG.E.EF.128", post_pre_sass)
            self.assertIn("LDG.E.128", post_pre_sass)
            self.assertIn("STG.E.128", post_pre_sass)
            self.assertIn("STS.128", post_pre_sass)
            self.assertIn("F2FP.BF16", post_pre_sass)
            self.assertEqual(post_pre_sass.count("BAR.SYNC"), 4)
            self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", post_pre_sass))
            post_pre_entry = next(
                e for e in manifest["kernels"]
                if e["name"] == fast_build.IHC_POST_PRE_RMSNORM_FUSED_FAST
            )
            self.assertEqual(post_pre_entry["num_warps"], 16)
            self.assertLessEqual(post_pre_entry["cuobjdump"]["SHARED"], 25204)
            self.assertLessEqual(post_pre_entry["cuobjdump"]["REG"], 64)

            split_s1_rms_sass = _ihc_func_sass(fast_build.RMSNORM_IHC_POST_PRE_SPLIT_STAGE1_FAST)
            self.assertEqual(split_s1_rms_sass.count("LDG.E.EF.128"), 16)
            self.assertIn("LDG.E.128", split_s1_rms_sass)
            self.assertIn("STG.E.128", split_s1_rms_sass)
            self.assertIn("F2FP.BF16", split_s1_rms_sass)
            self.assertEqual(split_s1_rms_sass.count("BAR.SYNC"), 2)
            self.assertEqual(split_s1_rms_sass.count("BRA.DIV"), 0)
            self.assertIsNone(re.search(r"\b(?:LDL|STL|ATOM)\b", split_s1_rms_sass))
            split_s1_rms_entry = next(
                e for e in manifest["kernels"]
                if e["name"] == fast_build.RMSNORM_IHC_POST_PRE_SPLIT_STAGE1_FAST
            )
            self.assertEqual(split_s1_rms_entry["num_warps"], 4)
            self.assertLessEqual(split_s1_rms_entry["cuobjdump"]["SHARED"], 256)
            self.assertLessEqual(split_s1_rms_entry["cuobjdump"]["REG"], 48)

            split_s1_sass = _ihc_func_sass(fast_build.IHC_POST_PRE_SPLIT_STAGE1_FAST)
            self.assertEqual(split_s1_sass.count("LDG.E.EF.128"), 16)
            self.assertIn("LDG.E.128", split_s1_sass)
            self.assertIn("STG.E.128", split_s1_sass)
            self.assertIn("F2F.BF16.F32", split_s1_sass)
            self.assertEqual(split_s1_sass.count("BAR.SYNC"), 1)
            self.assertEqual(split_s1_sass.count("BRA.DIV"), 0)
            self.assertIsNone(re.search(r"\b(?:LDL|STL|ATOM)\b", split_s1_sass))
            split_s1_entry = next(
                e for e in manifest["kernels"]
                if e["name"] == fast_build.IHC_POST_PRE_SPLIT_STAGE1_FAST
            )
            self.assertEqual(split_s1_entry["num_warps"], 4)
            self.assertLessEqual(split_s1_entry["cuobjdump"]["SHARED"], 256)
            self.assertLessEqual(split_s1_entry["cuobjdump"]["REG"], 48)

            split_s2_sass = _ihc_func_sass(fast_build.IHC_PRE_RMSNORM_SPLIT_STAGE2_FAST)
            self.assertNotIn("LDG.E.EF.128", split_s2_sass)
            self.assertIn("LDG.E.128", split_s2_sass)
            self.assertIn("STG.E.128", split_s2_sass)
            self.assertIn("F2FP.BF16", split_s2_sass)
            self.assertEqual(split_s2_sass.count("BAR.SYNC"), 2)
            self.assertEqual(split_s2_sass.count("BRA.DIV"), 0)
            self.assertIsNone(re.search(r"\b(?:LDL|STL|ATOM)\b", split_s2_sass))
            split_s2_entry = next(
                e for e in manifest["kernels"]
                if e["name"] == fast_build.IHC_PRE_RMSNORM_SPLIT_STAGE2_FAST
            )
            self.assertEqual(split_s2_entry["num_warps"], 8)
            self.assertLessEqual(split_s2_entry["cuobjdump"]["SHARED"], 512)
            self.assertLessEqual(split_s2_entry["cuobjdump"]["REG"], 40)


if __name__ == "__main__":
    unittest.main()
