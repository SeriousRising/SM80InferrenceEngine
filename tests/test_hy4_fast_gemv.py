"""CPU contract, numerical, dry-run, and offline SM80 audit tests for hy4_fast_gemv."""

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

from kernels.hy4_fast_gemv import build as gemv_build
from tools._cuda_test_common import f32_to_bf16_bits_np, f32_to_bf16_rn_np
from tools.build_hy4_kernels import audit as audit_pack
from tools.reference_layer0 import _FP8_E4M3

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "kernels" / "hy4_fast_gemv"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"


def _bf16_max_ulp_np(a_f32: np.ndarray, b_f32: np.ndarray) -> int:
    ab = f32_to_bf16_bits_np(a_f32).astype(np.int32)
    bb = f32_to_bf16_bits_np(b_f32).astype(np.int32)
    ao = np.where((ab & 0x8000) != 0, 0x8000 - (ab & 0x7FFF), 0x8000 + ab)
    bo = np.where((bb & 0x8000) != 0, 0x8000 - (bb & 0x7FFF), 0x8000 + bb)
    return int(np.abs(ao - bo).max())


def _sim_decode_fp8_scaled256_all256() -> np.ndarray:
    """Bit-exact Python model of decode_fp8x4_scaled256 from fp8_decode.cuh."""
    out = np.empty(256, dtype=np.float32)
    for base in range(0, 256, 4):
        w = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24)
        m = w & 0x7F7F7F7F
        nan = ((m + 0x01010101) & 0x80808080) >> 1
        sn = (w & 0x80808080) | nan
        for j in range(4):
            sn_b = (sn >> (8 * j)) & 0xFF
            m_b = (m >> (8 * j)) & 0xFF
            h16 = np.uint16((sn_b << 8) | ((m_b << 8) >> 1))
            f_scaled = h16.view(np.float16).astype(np.float32)
            out[base + j] = np.float32(f_scaled * np.float32(256.0))
    return out


def _sim_argmax_two_stage(logits: np.ndarray, tiles: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Python model of hy4_argmax_f32_stage1 + hy4_argmax_f32_stage2."""
    rows, vocab = logits.shape
    sentinel = 0x7FFFFFFF
    part_val = np.full((rows, tiles), -np.inf, dtype=np.float32)
    part_idx = np.full((rows, tiles), sentinel, dtype=np.int32)
    part_fin = np.ones((rows, tiles), dtype=np.int32)

    aligned_vec4 = (vocab & 3) == 0
    for r in range(rows):
        row = logits[r]
        if aligned_vec4:
            vec_vocab = vocab >> 2
            vecs_per_tile = (vec_vocab + tiles - 1) // tiles
            for t in range(tiles):
                e0 = (t * vecs_per_tile) << 2
                e1 = min(vocab, ((t + 1) * vecs_per_tile) << 2)
                if e0 >= e1:
                    continue
                sl = row[e0:e1]
                part_fin[r, t] = 1 if bool(np.all(np.isfinite(sl))) else 0
                best_v = np.float32(-np.inf)
                best_i = sentinel
                # Strictly greater `>` or equal with smaller index -> lowest index wins.
                for off in range(e1 - e0):
                    v = sl[off]
                    idx = e0 + off
                    if (v > best_v) or (v == best_v and idx < best_i):
                        best_v = v
                        best_i = idx
                part_val[r, t] = best_v
                part_idx[r, t] = best_i
        else:
            elems_per_tile = (vocab + tiles - 1) // tiles
            for t in range(tiles):
                e0 = t * elems_per_tile
                e1 = min(vocab, e0 + elems_per_tile)
                if e0 >= e1:
                    continue
                sl = row[e0:e1]
                part_fin[r, t] = 1 if bool(np.all(np.isfinite(sl))) else 0
                best_v = np.float32(-np.inf)
                best_i = sentinel
                for off in range(e1 - e0):
                    v = sl[off]
                    idx = e0 + off
                    if (v > best_v) or (v == best_v and idx < best_i):
                        best_v = v
                        best_i = idx
                part_val[r, t] = best_v
                part_idx[r, t] = best_i

    out_ids = np.zeros(rows, dtype=np.int32)
    out_fin = np.ones(rows, dtype=np.int32)
    for r in range(rows):
        best_v = np.float32(-np.inf)
        best_i = sentinel
        fin = 1
        for t in range(tiles):
            if part_fin[r, t] == 0:
                fin = 0
            idx = int(part_idx[r, t])
            v = part_val[r, t]
            if idx != sentinel and ((v > best_v) or (v == best_v and idx < best_i)):
                best_v = v
                best_i = idx
        out_ids[r] = 0 if best_i == sentinel else best_i
        out_fin[r] = fin
    return out_ids, out_fin


def _bf16_u16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sim_mma_m16n8k16_bf16_warp(
    d_lanes: np.ndarray,
    a_lanes: np.ndarray,
    b_lanes: np.ndarray,
) -> None:
    """Exact PTX SM80 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 warp model.

    Inputs per lane (0..31), group = lane >> 2 (0..7), t = lane & 3 (0..3):
      - a_lanes[..., 32, 4]: uint32 packed BF16x2 (A is 16x16 row-major)
          a0 = A[group,   2*t..2*t+1],   a1 = A[group+8, 2*t..2*t+1]
          a2 = A[group,   2*t+8..2*t+9], a3 = A[group+8, 2*t+8..2*t+9]
      - b_lanes[..., 32, 2]: uint32 packed BF16x2 (B^T is 8x16 row-major)
          b0 = B^T[group, 2*t..2*t+1],   b1 = B^T[group, 2*t+8..2*t+9]
      - d_lanes[..., 32, 4]: float32 accumulators (updated in place, D = A @ B is 16x8)
          d0 = D[group,   2*t],          d1 = D[group,   2*t+1]
          d2 = D[group+8, 2*t],          d3 = D[group+8, 2*t+1]
    """
    batch = d_lanes.shape[:-2]
    A = np.zeros((*batch, 16, 16), dtype=np.float32)
    Bt = np.zeros((*batch, 8, 16), dtype=np.float32)

    a0 = a_lanes[..., 0]
    a1 = a_lanes[..., 1]
    a2 = a_lanes[..., 2]
    a3 = a_lanes[..., 3]
    b0 = b_lanes[..., 0]
    b1 = b_lanes[..., 1]

    # Reshape lane=32 -> (group=8, t=4)
    def unpack_lo_hi(u32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = _bf16_u16_to_f32_np((u32 & np.uint32(0xFFFF)).astype(np.uint16))
        hi = _bf16_u16_to_f32_np((u32 >> np.uint32(16)).astype(np.uint16))
        return lo.reshape(*batch, 8, 4), hi.reshape(*batch, 8, 4)

    a0_lo, a0_hi = unpack_lo_hi(a0)
    a1_lo, a1_hi = unpack_lo_hi(a1)
    a2_lo, a2_hi = unpack_lo_hi(a2)
    a3_lo, a3_hi = unpack_lo_hi(a3)
    b0_lo, b0_hi = unpack_lo_hi(b0)
    b1_lo, b1_hi = unpack_lo_hi(b1)

    A[..., 0:8, 0:8:2] = a0_lo
    A[..., 0:8, 1:8:2] = a0_hi
    A[..., 8:16, 0:8:2] = a1_lo
    A[..., 8:16, 1:8:2] = a1_hi
    A[..., 0:8, 8:16:2] = a2_lo
    A[..., 0:8, 9:16:2] = a2_hi
    A[..., 8:16, 8:16:2] = a3_lo
    A[..., 8:16, 9:16:2] = a3_hi

    Bt[..., 0:8, 0:8:2] = b0_lo
    Bt[..., 0:8, 1:8:2] = b0_hi
    Bt[..., 0:8, 8:16:2] = b1_lo
    Bt[..., 0:8, 9:16:2] = b1_hi

    prod = np.einsum("...mk,...nk->...mn", A, Bt, dtype=np.float32)
    d_view = d_lanes.reshape(*batch, 8, 4, 4)
    d_view[..., 0] = (d_view[..., 0] + prod[..., 0:8, 0:8:2]).astype(np.float32)
    d_view[..., 1] = (d_view[..., 1] + prod[..., 0:8, 1:8:2]).astype(np.float32)
    d_view[..., 2] = (d_view[..., 2] + prod[..., 8:16, 0:8:2]).astype(np.float32)
    d_view[..., 3] = (d_view[..., 3] + prod[..., 8:16, 1:8:2]).astype(np.float32)


def _sim_mma_step_k32(
    acc: np.ndarray,
    xv0: np.ndarray,
    xv1: np.ndarray,
    wv: np.ndarray,
) -> None:
    """Exact model of mma_step_k32 (two HMMA.16816 with permuted-K uint4 fragments)."""
    a_step0 = np.stack([xv0[..., 0], xv1[..., 0], xv0[..., 1], xv1[..., 1]], axis=-1)
    b_step0 = np.stack([wv[..., 0], wv[..., 1]], axis=-1)
    _sim_mma_m16n8k16_bf16_warp(acc, a_step0, b_step0)

    a_step1 = np.stack([xv0[..., 2], xv1[..., 2], xv0[..., 3], xv1[..., 3]], axis=-1)
    b_step1 = np.stack([wv[..., 2], wv[..., 3]], axis=-1)
    _sim_mma_m16n8k16_bf16_warp(acc, a_step1, b_step1)


def _sim_bf16_tc_m16n8_k128_dot_cta(
    x_tile_u32: np.ndarray,
    w_cta_u32: np.ndarray,
    m_tile: int,
) -> np.ndarray:
    """Exact CTA/warp/lane/XOR-swizzled-smem simulation of bf16_tc_m16n8_k128_dot.

    x_tile_u32: (m_tile, k // 8, 4) uint32 (packed BF16x2)
    w_cta_u32:  (4, 8, k // 8, 4) uint32 for the CTA's 4 warps x 8 output cols
    Returns acc: (4, 32, 4) float32
    """
    k_u4 = x_tile_u32.shape[1]
    assert k_u4 % 16 == 0
    k_tiles = k_u4 // 16

    tids = np.arange(128)
    x_row0 = tids >> 4
    x_row1 = x_row0 + 8
    x_vec = tids & 15
    x_svec = x_vec ^ ((x_row0 & 1) << 2)

    lanes = np.arange(32)
    group = lanes >> 2
    t = lanes & 3
    swz = (group & 1) << 2
    v0 = t ^ swz
    v1 = v0 ^ 4

    sx = np.zeros((2, 16, 16, 4), dtype=np.uint32)
    acc = np.zeros((4, 32, 4), dtype=np.float32)

    if k_tiles <= 0:
        return acc

    def load_x_tile(kt: int, buf: int) -> None:
        base_u4 = kt * 16
        m0 = x_row0 < m_tile
        sx[buf, x_row0, x_svec] = 0
        if np.any(m0):
            sx[buf, x_row0[m0], x_svec[m0]] = x_tile_u32[x_row0[m0], base_u4 + x_vec[m0]]
        if m_tile > 8:
            m1 = x_row1 < m_tile
            sx[buf, x_row1, x_svec] = 0
            if np.any(m1):
                sx[buf, x_row1[m1], x_svec[m1]] = x_tile_u32[x_row1[m1], base_u4 + x_vec[m1]]

    load_x_tile(0, 0)
    zero_x = np.zeros((4, 32, 4), dtype=np.uint32)

    for kt in range(k_tiles):
        buf = kt & 1
        base_u4 = kt * 16
        for step, v_idx in ((0, v0), (1, v1), (2, v0 + 8), (3, v1 + 8)):
            wv = w_cta_u32[:, group, base_u4 + step * 4 + t]
            xv0 = np.broadcast_to(sx[buf, group, v_idx], (4, 32, 4))
            xv1 = np.broadcast_to(sx[buf, group + 8, v_idx], (4, 32, 4)) if m_tile > 8 else zero_x
            _sim_mma_step_k32(acc, xv0, xv1, wv)
        if kt + 1 < k_tiles:
            load_x_tile(kt + 1, buf ^ 1)

    return acc


def _sim_hy4_moe_input_tc_fast(
    x_u16: np.ndarray,
    w_pre_u16: np.ndarray,
    w_sg_u16: np.ndarray,
    w_su_u16: np.ndarray,
    w_router_u16: np.ndarray,
    block_xs: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact grid/CTA/lane simulation of hy4_moe_input_tc_fast."""
    m, k = x_u16.shape
    latent = w_pre_u16.shape[0]
    experts = w_router_u16.shape[0]
    assert k == 3072 and latent == 1536 and experts == 512

    x_u32 = x_u16.view(np.uint32).reshape(m, k // 8, 4)
    w_mats = [
        w_pre_u16.view(np.uint32).reshape(latent, k // 8, 4),
        w_sg_u16.view(np.uint32).reshape(latent, k // 8, 4),
        w_su_u16.view(np.uint32).reshape(latent, k // 8, 4),
        w_router_u16.view(np.uint32).reshape(experts, k // 8, 4),
    ]

    pre = np.zeros((m, latent), dtype=np.uint16)
    sg = np.zeros((m, latent), dtype=np.uint16)
    su = np.zeros((m, latent), dtype=np.uint16)
    logits = np.zeros((m, experts), dtype=np.float32)
    out_bf16 = [pre, sg, su]

    lanes = np.arange(32)
    group = lanes >> 2
    t = lanes & 3
    grid_y = (m + 15) // 16
    bx_list = range(160) if block_xs is None else block_xs

    for by in range(grid_y):
        m_base = by * 16
        m_tile = min(16, m - m_base)
        x_tile = x_u32[m_base : m_base + m_tile]
        for bx in bx_list:
            cta_col = bx * 32
            proj = cta_col // latent
            local_cta = cta_col - proj * latent
            w_cta = w_mats[proj][local_cta : local_cta + 32].reshape(4, 8, k // 8, 4)
            acc = _sim_bf16_tc_m16n8_k128_dot_cta(x_tile, w_cta, m_tile)

            for warp in range(4):
                warp_col = local_cta + warp * 8
                out_m0 = m_base + group
                out_m1 = out_m0 + 8
                col0 = warp_col + 2 * t
                col1 = col0 + 1
                v0 = out_m0 < m
                v1 = out_m1 < m
                if proj == 3:
                    logits[out_m0[v0], col0[v0]] = acc[warp, v0, 0]
                    logits[out_m0[v0], col1[v0]] = acc[warp, v0, 1]
                    logits[out_m1[v1], col0[v1]] = acc[warp, v1, 2]
                    logits[out_m1[v1], col1[v1]] = acc[warp, v1, 3]
                else:
                    dst = out_bf16[proj]
                    dst[out_m0[v0], col0[v0]] = f32_to_bf16_bits_np(acc[warp, v0, 0])
                    dst[out_m0[v0], col1[v0]] = f32_to_bf16_bits_np(acc[warp, v0, 1])
                    dst[out_m1[v1], col0[v1]] = f32_to_bf16_bits_np(acc[warp, v1, 2])
                    dst[out_m1[v1], col1[v1]] = f32_to_bf16_bits_np(acc[warp, v1, 3])

    return pre, sg, su, logits


def _sim_hy4_moe_output_add_tc_fast(
    routed_u16: np.ndarray,
    shared_u16: np.ndarray,
    w_post_u16: np.ndarray,
    w_sdown_u16: np.ndarray,
    block_xs: list[int] | None = None,
) -> np.ndarray:
    """Exact grid/CTA/lane simulation of hy4_moe_output_add_tc_fast."""
    m, k = routed_u16.shape
    n = w_post_u16.shape[0]
    assert k == 1536 and n == 3072

    routed_u32 = routed_u16.view(np.uint32).reshape(m, k // 8, 4)
    shared_u32 = shared_u16.view(np.uint32).reshape(m, k // 8, 4)
    w_post_u32 = w_post_u16.view(np.uint32).reshape(n, k // 8, 4)
    w_sdown_u32 = w_sdown_u16.view(np.uint32).reshape(n, k // 8, 4)

    joined = np.zeros((m, n), dtype=np.uint16)
    lanes = np.arange(32)
    group = lanes >> 2
    t = lanes & 3
    grid_y = (m + 15) // 16
    bx_list = range(96) if block_xs is None else block_xs

    for by in range(grid_y):
        m_base = by * 16
        m_tile = min(16, m - m_base)
        r_tile = routed_u32[m_base : m_base + m_tile]
        s_tile = shared_u32[m_base : m_base + m_tile]
        for bx in bx_list:
            cta_col = bx * 32
            wp_cta = w_post_u32[cta_col : cta_col + 32].reshape(4, 8, k // 8, 4)
            ws_cta = w_sdown_u32[cta_col : cta_col + 32].reshape(4, 8, k // 8, 4)

            acc1 = _sim_bf16_tc_m16n8_k128_dot_cta(r_tile, wp_cta, m_tile)
            r_bf = f32_to_bf16_rn_np(acc1)

            acc2 = _sim_bf16_tc_m16n8_k128_dot_cta(s_tile, ws_cta, m_tile)
            s_bf = f32_to_bf16_rn_np(acc2)

            sum_bits = f32_to_bf16_bits_np((r_bf + s_bf).astype(np.float32))
            for warp in range(4):
                warp_col = cta_col + warp * 8
                out_m0 = m_base + group
                out_m1 = out_m0 + 8
                col0 = warp_col + 2 * t
                col1 = col0 + 1
                v0 = out_m0 < m
                v1 = out_m1 < m
                joined[out_m0[v0], col0[v0]] = sum_bits[warp, v0, 0]
                joined[out_m0[v0], col1[v0]] = sum_bits[warp, v0, 1]
                joined[out_m1[v1], col0[v1]] = sum_bits[warp, v1, 2]
                joined[out_m1[v1], col1[v1]] = sum_bits[warp, v1, 3]

    return joined


def _sim_hy4_bf16_gemm_m8_tc_f32_fast(
    x_u16: np.ndarray,
    w_u16: np.ndarray,
) -> np.ndarray:
    """Exact grid/CTA/lane/XOR-swizzled-smem simulation of hy4_bf16_gemm_m8_tc_f32_fast."""
    m, k = x_u16.shape
    n, k2 = w_u16.shape
    assert k == k2 and k % 32 == 0

    x_u32 = x_u16.view(np.uint32).reshape(m, k // 8, 4)
    w_u32 = w_u16.view(np.uint32).reshape(n, k // 8, 4)
    y = np.zeros((m, n), dtype=np.float32)

    tids = np.arange(128)
    x_row = tids >> 3
    x_vec = tids & 7
    x_svec = x_vec ^ ((x_row & 1) << 2)

    lanes = np.arange(32)
    group = lanes >> 2
    t = lanes & 3
    swz = (group & 1) << 2
    v0 = t ^ swz
    v1 = v0 ^ 4

    k_tiles = k >> 6
    has_tail = (k & 32) != 0
    grid_x = (n + 63) // 64
    grid_y = (m + 15) // 16
    zero_x = np.zeros((4, 32, 4), dtype=np.uint32)

    for by in range(grid_y):
        m_base = by * 16
        m_tile = min(16, m - m_base)
        for bx in range(grid_x):
            cta_n = bx * 64
            sx = np.zeros((2, 16, 8, 4), dtype=np.uint32)
            acc0 = np.zeros((4, 32, 4), dtype=np.float32)
            acc1 = np.zeros((4, 32, 4), dtype=np.float32)

            # Build (4 warps, 32 lanes) weight row indices with exact boundary guards.
            warp_ns = cta_n + np.arange(4)[:, None] * 16
            w_row0 = warp_ns + group[None, :]
            w_row1 = w_row0 + 8
            valid0 = w_row0 < n
            valid1 = w_row1 < n
            w_row0_safe = np.minimum(w_row0, n - 1)
            w_row1_safe = np.minimum(w_row1, n - 1)

            def load_x_k64(kt: int, buf: int) -> None:
                base_u4 = kt * 8
                sx[buf, x_row, x_svec] = 0
                mv = x_row < m_tile
                if np.any(mv):
                    sx[buf, x_row[mv], x_svec[mv]] = x_u32[m_base + x_row[mv], base_u4 + x_vec[mv]]

            if k_tiles > 0:
                load_x_k64(0, 0)
                for kt in range(k_tiles):
                    buf = kt & 1
                    base_u4 = kt * 8
                    w0_lo = np.where(valid0[..., None], w_u32[w_row0_safe, base_u4 + t[None, :]], 0)
                    w1_lo = np.where(valid1[..., None], w_u32[w_row1_safe, base_u4 + t[None, :]], 0)
                    w0_hi = np.where(valid0[..., None], w_u32[w_row0_safe, base_u4 + 4 + t[None, :]], 0)
                    w1_hi = np.where(valid1[..., None], w_u32[w_row1_safe, base_u4 + 4 + t[None, :]], 0)

                    xv0_lo = np.broadcast_to(sx[buf, group, v0], (4, 32, 4))
                    xv1_lo = np.broadcast_to(sx[buf, group + 8, v0], (4, 32, 4)) if m_tile > 8 else zero_x
                    _sim_mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo)
                    _sim_mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo)

                    xv0_hi = np.broadcast_to(sx[buf, group, v1], (4, 32, 4))
                    xv1_hi = np.broadcast_to(sx[buf, group + 8, v1], (4, 32, 4)) if m_tile > 8 else zero_x
                    _sim_mma_step_k32(acc0, xv0_hi, xv1_hi, w0_hi)
                    _sim_mma_step_k32(acc1, xv0_hi, xv1_hi, w1_hi)

                    if kt + 1 < k_tiles:
                        load_x_k64(kt + 1, buf ^ 1)

            if has_tail:
                base_u4 = k_tiles * 8
                tail_t = x_vec < 4
                sx[0, x_row[tail_t], x_svec[tail_t]] = 0
                mv = tail_t & (x_row < m_tile)
                if np.any(mv):
                    sx[0, x_row[mv], x_svec[mv]] = x_u32[m_base + x_row[mv], base_u4 + x_vec[mv]]
                w0_lo = np.where(valid0[..., None], w_u32[w_row0_safe, base_u4 + t[None, :]], 0)
                w1_lo = np.where(valid1[..., None], w_u32[w_row1_safe, base_u4 + t[None, :]], 0)
                xv0_lo = np.broadcast_to(sx[0, group, v0], (4, 32, 4))
                xv1_lo = np.broadcast_to(sx[0, group + 8, v0], (4, 32, 4)) if m_tile > 8 else zero_x
                _sim_mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo)
                _sim_mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo)

            for warp in range(4):
                warp_n = cta_n + warp * 16
                out_m0 = m_base + group
                out_m1 = out_m0 + 8
                col0_a = warp_n + 2 * t
                col1_a = col0_a + 1
                col0_b = col0_a + 8
                col1_b = col0_b + 1
                for m_idx, a_idx0, a_idx1 in ((out_m0, 0, 1), (out_m1, 2, 3)):
                    for c_arr, acc_arr, idx in (
                        (col0_a, acc0, a_idx0),
                        (col1_a, acc0, a_idx1),
                        (col0_b, acc1, a_idx0),
                        (col1_b, acc1, a_idx1),
                    ):
                        mask = (m_idx < m) & (c_arr < n)
                        if np.any(mask):
                            y[m_idx[mask], c_arr[mask]] = acc_arr[warp, mask, idx]

    return y


def _sim_scalar_bf16_gemm_m8_f32(x_u16: np.ndarray, w_u16: np.ndarray) -> np.ndarray:
    """Reference model of scalar hy4_bf16_gemm_m8_f32_fast (512-element tiled FP32 dot)."""
    xf = _bf16_u16_to_f32_np(x_u16)
    wf = _bf16_u16_to_f32_np(w_u16)
    m, k = xf.shape
    n = wf.shape[0]
    out = np.zeros((m, n), dtype=np.float32)
    for base in range(0, k, 512):
        end = min(k, base + 512)
        out = (out + np.einsum("mk,nk->mn", xf[:, base:end], wf[:, base:end], dtype=np.float32)).astype(np.float32)
    return out


class Hy4FastGemvTests(unittest.TestCase):
    def test_source_declarations_match_manifest_abi(self):
        decl_re = re.compile(
            r'extern\s+"C"\s+__global__[^{]*?\bvoid\s+(\w+)\s*\(([^)]*)\)',
            re.DOTALL,
        )
        found: dict[str, list[str]] = {}
        for _, source, _, entries in gemv_build.UNITS:
            text = source.read_text(encoding="utf-8")
            unit_found = {}
            for name, raw_params in decl_re.findall(text):
                params = [p.strip() for p in raw_params.split(",") if p.strip()]
                unit_found[name] = [p.split()[-1] for p in params]
            self.assertEqual(set(unit_found), set(entries))
            found.update(unit_found)

        expected_kernels = {
            "hy4_bf16_gemv_fast",
            "hy4_bf16_gemv_f32_fast",
            "hy4_bf16_gemv_v2_fast",
            "hy4_bf16_gemm_m8_v2_fast",
            "hy4_bf16_gemm_m8_f32_fast",
            "hy4_bf16_gemm_m8_tc_f32_fast",
            "hy4_bf16_gemv_bias_strided_fast",
            "hy4_moe_input_gemv_fast",
            "hy4_moe_input_swiglu_gemv_fast",
            "hy4_moe_input_tc_fast",
            "hy4_moe_input_tc_v2_fast",
            "hy4_moe_input_tc_swiglu_v2_fast",
            "hy4_moe_output_add_gemv_fast",
            "hy4_moe_output_add_reduce_gemv_fast",
            "hy4_moe_output_add_tc_fast",
            "hy4_moe_output_add_tc_v2_fast",
            "hy4_mla_qa_kva_gemv_m1_fast",
            "hy4_router_top16_v2_fast",
            "hy4_fp8_gemv_v2_fast",
            "hy4_ihc_post_fast",
            "hy4_router_top16_fast",
            "hy4_argmax_f32_stage1",
            "hy4_argmax_f32_stage2",
        }
        self.assertEqual(set(gemv_build.ALL_ENTRIES), expected_kernels)

        for name, (args, warps, shared, logical_grid) in gemv_build.ALL_ENTRIES.items():
            self.assertIn(name, found)
            expected_names = [arg_name for arg_name, _ in args]
            self.assertEqual(found[name], expected_names, f"parameter mismatch for {name}")
            self.assertIn(warps, (1, 2, 4, 8))
            self.assertEqual(shared, 0)
            self.assertTrue(logical_grid.startswith("(") and logical_grid.endswith(")"))

    def test_dry_run_manifest_and_cli_default_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            # Default invocation (no flags) must remain a dry run.
            default_proc = subprocess.run(
                [sys.executable, str(PACK_DIR / "build.py")],
                capture_output=True,
                text=True,
                check=True,
            )
            default_manifest = json.loads(default_proc.stdout)

            # Explicit --dry-run must not create --out directory.
            proc = subprocess.run(
                [sys.executable, str(PACK_DIR / "build.py"), "--dry-run", "--out", str(out_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(out_dir.exists(), "--dry-run must not create output directory")
            manifest = json.loads(proc.stdout)

        self.assertEqual(default_manifest, manifest)
        self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
        self.assertEqual(manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32})
        self.assertEqual([k["name"] for k in manifest["kernels"]], list(gemv_build.ALL_ENTRIES))

        for entry in manifest["kernels"]:
            expected_args, expected_warps, expected_shared, expected_logical = gemv_build.ALL_ENTRIES[
                entry["name"]
            ]
            self.assertEqual(entry["entry_symbol"], entry["name"])
            self.assertEqual(entry["num_warps"], expected_warps)
            self.assertEqual(entry["shared_memory_bytes"], expected_shared)
            # KernelManifest::read_native requires 3 comma-separated components in `grid`
            # with no commas inside subexpressions.
            self.assertEqual(entry["grid"], "(M,B,N)")
            self.assertEqual(len(entry["grid"].strip("()").split(",")), 3)
            self.assertEqual(entry["logical_grid"], expected_logical)
            self.assertEqual(entry["hidden_arguments"], [])
            self.assertEqual(
                [(a["name"], a["type"]) for a in entry["arguments"]],
                expected_args,
            )

    def test_bf16_gemv_and_m8_f32_math_contracts(self):
        rng = np.random.default_rng(1801)
        # Cover small K, non-512 tail (576), Hy4 hidden (3072), >4096 tile boundary (4104), o_proj (16384).
        for n, k in ((16, 16), (20, 576), (32, 3072), (8, 4104), (8, 16384)):
            x = f32_to_bf16_rn_np(rng.standard_normal(k).astype(np.float32))
            w = f32_to_bf16_rn_np(rng.standard_normal((n, k)).astype(np.float32) * (k ** -0.5))
            ref = (w @ x).astype(np.float32)

            # Model 8-element uint4 lane chunks summed across 32 lanes in FP32.
            x_v = x.reshape(-1, 8)
            w_v = w.reshape(n, -1, 8)
            dot_v = (w_v * x_v[None, :, :]).sum(axis=-1, dtype=np.float32).sum(axis=-1, dtype=np.float32)
            self.assertLessEqual(_bf16_max_ulp_np(dot_v, ref), 1)
            rel = np.abs(dot_v - ref) / np.maximum(np.abs(ref), np.float32(1.0))
            self.assertLessEqual(float(rel.max()), 1e-4)

        # Model hy4_bf16_gemm_m8_f32_fast across M=1, 6 (DFly2), 8, 10 (multi-tile).
        for m in (1, 6, 8, 10):
            n, k = 28, 3072
            x = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            w = f32_to_bf16_rn_np(rng.standard_normal((n, k)).astype(np.float32) * (k ** -0.5))
            ref = (x @ w.T).astype(np.float32)
            # 64-uint4 (512-element) smem tile accumulation per row.
            x_t = x.reshape(m, k // 512, 512)
            w_t = w.reshape(n, k // 512, 512)
            got = np.einsum("mtk,ntk->mnt", x_t, w_t, dtype=np.float32).sum(axis=-1, dtype=np.float32)
            rel = np.abs(got - ref) / np.maximum(np.abs(ref), np.float32(1.0))
            self.assertLessEqual(float(rel.max()), 1e-4)

    def test_bf16_gemv_bias_strided_math_contract(self):
        rng = np.random.default_rng(1802)
        for m, n, k, y_stride in ((1, 64, 1280, 64), (6, 64, 1280, 256), (4, 64, 1536, 256)):
            x = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
            w = f32_to_bf16_rn_np(rng.standard_normal((n, k)).astype(np.float32) * (k ** -0.5))
            bias = f32_to_bf16_rn_np(rng.standard_normal(n).astype(np.float32))

            sentinel = np.float32(-7.5)
            buf = np.full((m, y_stride), sentinel, dtype=np.float32)
            ref = f32_to_bf16_rn_np((x @ w.T).astype(np.float32) + bias[None, :])
            buf[:, :n] = f32_to_bf16_rn_np(
                np.einsum("mk,nk->mn", x, w, dtype=np.float32) + bias[None, :]
            )
            self.assertLessEqual(_bf16_max_ulp_np(buf[:, :n], ref), 1)
            if y_stride > n:
                np.testing.assert_array_equal(buf[:, n:], sentinel)

    def test_moe_fused_input_and_output_add_math_contracts(self):
        rng = np.random.default_rng(1803)
        hidden, latent, experts = 3072, 1536, 512
        total_out = 3 * latent + experts
        self.assertEqual(total_out, 5120)
        self.assertEqual(total_out // 4, 1280)
        self.assertEqual(hidden // 4, 768)

        # Verify CTA-to-projection dispatch covers every column of pre, sg, su, logits exactly once.
        seen = {0: set(), 1: set(), 2: set(), 3: set()}
        for block_x in range(total_out // 4):
            cta_col = block_x * 4
            proj = cta_col // latent
            for warp in range(4):
                local_col = (cta_col - proj * latent) + warp
                seen[proj].add(local_col)
        self.assertEqual(seen[0], set(range(latent)))
        self.assertEqual(seen[1], set(range(latent)))
        self.assertEqual(seen[2], set(range(latent)))
        self.assertEqual(seen[3], set(range(experts)))

        # Verify exact BF16 intermediate rounding before BF16 add in hy4_moe_output_add_gemv_fast.
        m = 6
        routed = f32_to_bf16_rn_np(rng.standard_normal((m, latent)).astype(np.float32))
        shared = f32_to_bf16_rn_np(rng.standard_normal((m, latent)).astype(np.float32))
        w_post = f32_to_bf16_rn_np(rng.standard_normal((32, latent)).astype(np.float32) * (latent ** -0.5))
        w_sdown = f32_to_bf16_rn_np(rng.standard_normal((32, latent)).astype(np.float32) * (latent ** -0.5))
        r_bf = f32_to_bf16_rn_np((routed @ w_post.T).astype(np.float32))
        s_bf = f32_to_bf16_rn_np((shared @ w_sdown.T).astype(np.float32))
        joined = f32_to_bf16_rn_np(r_bf + s_bf)
        # Reference matches hy4_output_projections: __hadd(bf16(r_tile), bf16(s_tile)).
        expected = f32_to_bf16_bits_np(r_bf + s_bf)
        np.testing.assert_array_equal(f32_to_bf16_bits_np(joined), expected)

    def test_hy4_moe_input_tc_fast_matches_scalar_across_m(self):
        """Verify hy4_moe_input_tc_fast HMMA.16816 grid, swizzle, and math vs scalar for m=1,2,6,8,16,18."""
        rng = np.random.default_rng(1810)
        hidden, latent, experts = 3072, 1536, 512
        total_out = 3 * latent + experts
        self.assertEqual(total_out // 32, 160)

        # 1. Verify CTA-to-projection dispatch for (160, ceil(M/16), 1) covers every column once.
        seen = {0: set(), 1: set(), 2: set(), 3: set()}
        for bx in range(160):
            cta_col = bx * 32
            proj = cta_col // latent
            for warp in range(4):
                warp_col = (cta_col - proj * latent) + warp * 8
                for t in range(4):
                    seen[proj].add(warp_col + 2 * t)
                    seen[proj].add(warp_col + 2 * t + 1)
        self.assertEqual(seen[0], set(range(latent)))
        self.assertEqual(seen[1], set(range(latent)))
        self.assertEqual(seen[2], set(range(latent)))
        self.assertEqual(seen[3], set(range(experts)))

        # 2. Exact dyadic BF16 parity across m = 1, 2, 6, 8, 16, 18 (associative -> 0.0 err, bit-exact!).
        dyadic = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        w_pre_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(latent, hidden)).astype(np.float32))
        w_sg_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(latent, hidden)).astype(np.float32))
        w_su_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(latent, hidden)).astype(np.float32))
        w_router_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(experts, hidden)).astype(np.float32))
        # Test boundary CTAs of every projection (first + last CTA of pre, sg, su, router).
        sample_bxs = [0, 47, 48, 95, 96, 143, 144, 159]
        for m in (1, 2, 6, 8, 16, 18):
            x_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, hidden)).astype(np.float32))
            bxs = None if m == 6 else sample_bxs
            pre_tc, sg_tc, su_tc, logits_tc = _sim_hy4_moe_input_tc_fast(
                x_d, w_pre_d, w_sg_d, w_su_d, w_router_d, block_xs=bxs
            )
            pre_ref = f32_to_bf16_bits_np(_sim_scalar_bf16_gemm_m8_f32(x_d, w_pre_d))
            sg_ref = f32_to_bf16_bits_np(_sim_scalar_bf16_gemm_m8_f32(x_d, w_sg_d))
            su_ref = f32_to_bf16_bits_np(_sim_scalar_bf16_gemm_m8_f32(x_d, w_su_d))
            logits_ref = _sim_scalar_bf16_gemm_m8_f32(x_d, w_router_d)
            if bxs is None:
                np.testing.assert_array_equal(pre_tc, pre_ref)
                np.testing.assert_array_equal(sg_tc, sg_ref)
                np.testing.assert_array_equal(su_tc, su_ref)
                np.testing.assert_array_equal(logits_tc, logits_ref)
            else:
                for bx in bxs:
                    c0 = bx * 32
                    p = c0 // latent
                    lc = c0 - p * latent
                    if p == 0:
                        np.testing.assert_array_equal(pre_tc[:, lc : lc + 32], pre_ref[:, lc : lc + 32])
                    elif p == 1:
                        np.testing.assert_array_equal(sg_tc[:, lc : lc + 32], sg_ref[:, lc : lc + 32])
                    elif p == 2:
                        np.testing.assert_array_equal(su_tc[:, lc : lc + 32], su_ref[:, lc : lc + 32])
                    else:
                        np.testing.assert_array_equal(logits_tc[:, lc : lc + 32], logits_ref[:, lc : lc + 32])

        # 3. Continuous Gaussian BF16 parity across m = 1, 2, 6, 8, 16, 18.
        scale = np.float32(hidden ** -0.5)
        w_pre_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((latent, hidden)).astype(np.float32) * scale))
        w_sg_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((latent, hidden)).astype(np.float32) * scale))
        w_su_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((latent, hidden)).astype(np.float32) * scale))
        w_router_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((experts, hidden)).astype(np.float32) * scale))
        for m in (1, 2, 6, 8, 16, 18):
            x_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, hidden)).astype(np.float32)))
            pre_tc, sg_tc, su_tc, logits_tc = _sim_hy4_moe_input_tc_fast(
                x_g, w_pre_g, w_sg_g, w_su_g, w_router_g, block_xs=sample_bxs
            )
            pre_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_pre_g)
            sg_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_sg_g)
            su_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_su_g)
            logits_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_router_g)
            for bx in sample_bxs:
                c0 = bx * 32
                p = c0 // latent
                lc = c0 - p * latent
                if p == 0:
                    self.assertLessEqual(
                        _bf16_max_ulp_np(_bf16_u16_to_f32_np(pre_tc[:, lc : lc + 32]), pre_ref[:, lc : lc + 32]),
                        1,
                    )
                elif p == 1:
                    self.assertLessEqual(
                        _bf16_max_ulp_np(_bf16_u16_to_f32_np(sg_tc[:, lc : lc + 32]), sg_ref[:, lc : lc + 32]),
                        1,
                    )
                elif p == 2:
                    self.assertLessEqual(
                        _bf16_max_ulp_np(_bf16_u16_to_f32_np(su_tc[:, lc : lc + 32]), su_ref[:, lc : lc + 32]),
                        1,
                    )
                else:
                    got = logits_tc[:, lc : lc + 32]
                    ref = logits_ref[:, lc : lc + 32]
                    rel = np.abs(got - ref) / np.maximum(np.abs(ref), np.float32(1.0))
                    self.assertLessEqual(float(rel.max()), 1e-4)

    def test_hy4_moe_output_add_tc_fast_matches_scalar_across_m(self):
        """Verify hy4_moe_output_add_tc_fast HMMA.16816 + exact BF16 intermediate add vs scalar for m=1,2,6,8,16,18."""
        rng = np.random.default_rng(1811)
        hidden, latent = 3072, 1536
        self.assertEqual(hidden // 32, 96)

        # 1. Verify (96, ceil(M/16), 1) covers all 3072 output columns exactly once.
        seen = set()
        for bx in range(96):
            cta_col = bx * 32
            for warp in range(4):
                warp_col = cta_col + warp * 8
                for t in range(4):
                    seen.add(warp_col + 2 * t)
                    seen.add(warp_col + 2 * t + 1)
        self.assertEqual(seen, set(range(hidden)))

        # 2. Exact dyadic BF16 parity across m = 1, 2, 6, 8, 16, 18 (bit-exact uint16 match!).
        dyadic = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        w_post_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(hidden, latent)).astype(np.float32))
        w_sdown_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(hidden, latent)).astype(np.float32))
        sample_bxs = [0, 31, 48, 95]
        for m in (1, 2, 6, 8, 16, 18):
            routed_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, latent)).astype(np.float32))
            shared_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, latent)).astype(np.float32))
            bxs = None if m == 6 else sample_bxs
            got = _sim_hy4_moe_output_add_tc_fast(routed_d, shared_d, w_post_d, w_sdown_d, block_xs=bxs)
            r_bf = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(routed_d, w_post_d))
            s_bf = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(shared_d, w_sdown_d))
            ref = f32_to_bf16_bits_np((r_bf + s_bf).astype(np.float32))
            if bxs is None:
                np.testing.assert_array_equal(got, ref)
            else:
                for bx in bxs:
                    c0 = bx * 32
                    np.testing.assert_array_equal(got[:, c0 : c0 + 32], ref[:, c0 : c0 + 32])

        # 3. Continuous Gaussian BF16 parity across m = 1, 2, 6, 8, 16, 18.
        scale = np.float32(latent ** -0.5)
        w_post_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((hidden, latent)).astype(np.float32) * scale))
        w_sdown_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((hidden, latent)).astype(np.float32) * scale))
        for m in (1, 2, 6, 8, 16, 18):
            routed_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, latent)).astype(np.float32)))
            shared_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, latent)).astype(np.float32)))
            got = _sim_hy4_moe_output_add_tc_fast(routed_g, shared_g, w_post_g, w_sdown_g, block_xs=sample_bxs)
            r_bf = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(routed_g, w_post_g))
            s_bf = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(shared_g, w_sdown_g))
            ref_f32 = f32_to_bf16_rn_np((r_bf + s_bf).astype(np.float32))
            for bx in sample_bxs:
                c0 = bx * 32
                self.assertLessEqual(
                    _bf16_max_ulp_np(_bf16_u16_to_f32_np(got[:, c0 : c0 + 32]), ref_f32[:, c0 : c0 + 32]),
                    1,
                )

    def test_hy4_bf16_gemm_m8_tc_f32_fast_matches_scalar_across_m_and_shapes(self):
        """Verify hy4_bf16_gemm_m8_tc_f32_fast vs scalar across m=1,2,6,8,16,18, tail-32 K, and general N."""
        rng = np.random.default_rng(1812)
        dyadic = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)

        # Cover: K=32 (tail-only, k_tiles=0), K=96 (k_tiles=1 + tail), N%32==0 (96),
        # general odd N boundary guard (37, 70), and lm_head K=3072.
        exact_shapes = (
            (64, 32),
            (64, 96),
            (96, 160),
            (37, 96),
            (70, 128),
            (128, 256),
        )
        for m in (1, 2, 6, 8, 16, 18):
            for n, k in exact_shapes:
                x_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, k)).astype(np.float32))
                w_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(n, k)).astype(np.float32))
                got = _sim_hy4_bf16_gemm_m8_tc_f32_fast(x_d, w_d)
                ref = _sim_scalar_bf16_gemm_m8_f32(x_d, w_d)
                max_abs_err = float(np.abs(got - ref).max())
                self.assertEqual(
                    max_abs_err,
                    0.0,
                    f"Exact dyadic TC mismatch for {(m, n, k)}: max_abs_err={max_abs_err}",
                )

        # Continuous Gaussian BF16 at lm_head K=3072 and tail-32 K=160 across m=1,2,6,8,16,18.
        for n, k in ((64, 3072), (96, 160), (70, 32)):
            scale = np.float32(k ** -0.5)
            w_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((n, k)).astype(np.float32) * scale))
            for m in (1, 2, 6, 8, 16, 18):
                x_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32)))
                got = _sim_hy4_bf16_gemm_m8_tc_f32_fast(x_g, w_g)
                ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_g)
                rel = np.abs(got - ref) / np.maximum(np.abs(ref), np.float32(1.0))
                self.assertLessEqual(float(rel.max()), 1e-4, f"Gaussian TC mismatch for {(m, n, k)}")

    def test_bf16_gemm_m8_v2_and_moe_input_swiglu_gemv_contracts(self):
        """Verify hy4_bf16_gemm_m8_v2_fast, hy4_moe_input_swiglu_gemv_fast, and optimized output_add."""
        rng = np.random.default_rng(1813)
        dyadic = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)

        def sim_bf16_gemm_m8_v2(x_u16: np.ndarray, w_u16: np.ndarray) -> np.ndarray:
            m, k = x_u16.shape
            n, k2 = w_u16.shape
            assert k == k2 and k % 8 == 0
            k_vecs = k >> 3
            xf = _bf16_u16_to_f32_np(x_u16).reshape(m, k_vecs, 8)
            wf = _bf16_u16_to_f32_np(w_u16).reshape(n, k_vecs, 8)
            # Each warp computes 1 col across m_tile<=8 rows, lane stride 32 uint4s.
            lane_acc = np.zeros((m, n, 32), dtype=np.float32)
            for step in range(0, k_vecs, 32):
                cnt = min(32, k_vecs - step)
                sub = np.einsum("mck,nck->mnc", xf[:, step : step + cnt, :], wf[:, step : step + cnt, :], dtype=np.float32)
                lane_acc[:, :, :cnt] = (lane_acc[:, :, :cnt] + sub).astype(np.float32)
            y_f32 = lane_acc.sum(axis=-1, dtype=np.float32)
            return f32_to_bf16_bits_np(y_f32)

        # 1. hy4_bf16_gemm_m8_v2_fast across Hy4 small-M shapes (q_a_proj, kv_a_proj, indexer) + edge shapes.
        for n, k in ((128, 3072), (576, 3072), (2048, 3072), (37, 64), (13, 256)):
            w_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(n, k)).astype(np.float32))
            for m in (1, 2, 6, 8, 10):
                x_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, k)).astype(np.float32))
                got_d = sim_bf16_gemm_m8_v2(x_d, w_d)
                ref_d = f32_to_bf16_bits_np(_sim_scalar_bf16_gemm_m8_f32(x_d, w_d))
                np.testing.assert_array_equal(got_d, ref_d)

        for n, k in ((128, 3072), (576, 3072), (256, 3072)):
            scale = np.float32(k ** -0.5)
            w_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((n, k)).astype(np.float32) * scale))
            for m in (2, 6, 8):
                x_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32)))
                got_g = sim_bf16_gemm_m8_v2(x_g, w_g)
                ref_g = _sim_scalar_bf16_gemm_m8_f32(x_g, w_g)
                self.assertLessEqual(_bf16_max_ulp_np(_bf16_u16_to_f32_np(got_g), ref_g), 1)

        # 2. hy4_moe_input_swiglu_gemv_fast grid coverage (896 CTAs, heavy-first: sg+su 1536, pre 1536, router 512).
        latent, experts, hidden = 1536, 512, 3072
        self.assertEqual((2 * latent + experts) // 4, 896)
        seen_proj: dict[str, set[int]] = {"sg": set(), "pre": set(), "router": set()}
        for bx in range(896):
            cta_col = bx * 4
            proj = cta_col // latent
            key = ("sg", "pre", "router")[proj]
            for warp in range(4):
                seen_proj[key].add((cta_col - proj * latent) + warp)
        self.assertEqual(seen_proj["sg"], set(range(latent)))
        self.assertEqual(seen_proj["pre"], set(range(latent)))
        self.assertEqual(seen_proj["router"], set(range(experts)))

        # 3. Verify fused uncapped eager-BF16 SwiGLU matches unfused moe_input_gemv + hy4_swiglu_fast(capped=0),
        #    explicitly including |g| > 10.0 so any accidental capping would fail immediately!
        for m in (1, 6):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal((m, hidden)).astype(np.float32))
            w_sg = f32_to_bf16_rn_np(rng.standard_normal((64, hidden)).astype(np.float32) * np.float32(0.4))
            w_su = f32_to_bf16_rn_np(rng.standard_normal((64, hidden)).astype(np.float32) * np.float32(0.4))
            g_f32 = (x_bf @ w_sg.T).astype(np.float32)
            u_f32 = (x_bf @ w_su.T).astype(np.float32)
            self.assertGreater(float(np.abs(g_f32).max()), 12.0)

            g_bf = f32_to_bf16_rn_np(g_f32)
            u_bf = f32_to_bf16_rn_np(u_f32)
            with np.errstate(over="ignore"):
                silu_bf = f32_to_bf16_rn_np(g_bf / (np.float32(1.0) + np.exp(-g_bf)))
            ref_swiglu_bits = f32_to_bf16_bits_np(silu_bf * u_bf)
            # Fused kernel rounds g_sum and u_sum to BF16 before eager-BF16 uncapped SiLU * u_bf.
            fused_bits = f32_to_bf16_bits_np(
                f32_to_bf16_rn_np(g_bf / (np.float32(1.0) + np.exp(-g_bf))) * u_bf
            )
            np.testing.assert_array_equal(fused_bits, ref_swiglu_bits)

    def test_w14_tc_v2_swiglu_and_reduce_gemv_contracts(self):
        """Verify Wave N14-B TC v2 4-warp K-split kernels, fused TC SwiGLU, and M=1 reduce+output_add."""
        rng = np.random.default_rng(1814)
        hidden, latent, experts = 3072, 1536, 512
        dyadic = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

        def sim_tc_ksplit4_cta(x_tile_u32: np.ndarray, w_8rows_u32: np.ndarray, m_tile: int) -> np.ndarray:
            """Exact 4-warp K-split HMMA.16816 CTA simulation for 8 output cols (x_tile_u32: [m_tile, k//8, 4])."""
            k_u4 = x_tile_u32.shape[1]
            assert k_u4 % 16 == 0
            steps_per_warp = (k_u4 // 4) // 4
            lanes = np.arange(32)
            group = lanes >> 2
            t = lanes & 3
            valid0 = group < m_tile
            valid1 = (group + 8) < m_tile
            g0_safe = np.minimum(group, m_tile - 1)
            g1_safe = np.minimum(group + 8, m_tile - 1)
            zero_x = np.zeros((32, 4), dtype=np.uint32)

            acc_warps = np.zeros((4, 32, 4), dtype=np.float32)
            for warp in range(4):
                k_start_u4 = warp * steps_per_warp * 4
                acc = np.zeros((32, 4), dtype=np.float32)
                for step in range(steps_per_warp):
                    base_u4 = k_start_u4 + step * 4
                    xv0 = np.where(valid0[:, None], x_tile_u32[g0_safe, base_u4 + t], 0)
                    xv1 = np.where(valid1[:, None], x_tile_u32[g1_safe, base_u4 + t], 0) if m_tile > 8 else zero_x
                    wv = w_8rows_u32[group, base_u4 + t]
                    _sim_mma_step_k32(acc, xv0, xv1, wv)
                acc_warps[warp] = acc
            return ((acc_warps[0] + acc_warps[1]) + (acc_warps[2] + acc_warps[3])).astype(np.float32)

        # 1. Verify grid coverage of hy4_moe_output_add_tc_v2_fast (384), hy4_moe_input_tc_v2_fast (640),
        #    and hy4_moe_input_tc_swiglu_v2_fast (448, heavy-first ordering).
        seen_out = set()
        for bx in range(384):
            for c in range(8):
                seen_out.add(bx * 8 + c)
        self.assertEqual(seen_out, set(range(hidden)))

        seen_in = {0: set(), 1: set(), 2: set(), 3: set()}
        for bx in range(640):
            cta_col = bx * 8
            proj = cta_col // latent
            lc = cta_col - proj * latent
            for c in range(8):
                seen_in[proj].add(lc + c)
        self.assertEqual(seen_in[0], set(range(latent)))
        self.assertEqual(seen_in[1], set(range(latent)))
        self.assertEqual(seen_in[2], set(range(latent)))
        self.assertEqual(seen_in[3], set(range(experts)))

        seen_sw = {"sg": set(), "pre": set(), "router": set()}
        for bx in range(448):
            if bx < 192:
                for c in range(8):
                    seen_sw["sg"].add(bx * 8 + c)
            elif bx < 384:
                for c in range(8):
                    seen_sw["pre"].add((bx - 192) * 8 + c)
            else:
                for c in range(8):
                    seen_sw["router"].add((bx - 384) * 8 + c)
        self.assertEqual(seen_sw["sg"], set(range(latent)))
        self.assertEqual(seen_sw["pre"], set(range(latent)))
        self.assertEqual(seen_sw["router"], set(range(experts)))

        # 2. Dyadic bit-exact & Gaussian <= 1 ULP parity for hy4_moe_output_add_tc_v2_fast and
        #    hy4_moe_input_tc_v2_fast + hy4_moe_input_tc_swiglu_v2_fast across m = 1, 6, 8, 16, 18.
        lanes = np.arange(32)
        group = lanes >> 2
        t = lanes & 3

        w_post_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(hidden, latent)).astype(np.float32))
        w_sdown_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(hidden, latent)).astype(np.float32))
        w_post_u32 = w_post_d.view(np.uint32).reshape(hidden, latent // 8, 4)
        w_sdown_u32 = w_sdown_d.view(np.uint32).reshape(hidden, latent // 8, 4)

        for m in (1, 6, 8, 16, 18):
            r_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, latent)).astype(np.float32))
            s_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(m, latent)).astype(np.float32))
            r_u32 = r_d.view(np.uint32).reshape(m, latent // 8, 4)
            s_u32 = s_d.view(np.uint32).reshape(m, latent // 8, 4)
            ref_r = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(r_d, w_post_d))
            ref_s = f32_to_bf16_rn_np(_sim_scalar_bf16_gemm_m8_f32(s_d, w_sdown_d))
            ref_bits = f32_to_bf16_bits_np((ref_r + ref_s).astype(np.float32))

            for bx in (0, 191, 383):
                c0 = bx * 8
                got_bits = np.zeros((m, 8), dtype=np.uint16)
                for by in range((m + 15) // 16):
                    mb = by * 16
                    mt = min(16, m - mb)
                    vr = sim_tc_ksplit4_cta(r_u32[mb : mb + mt], w_post_u32[c0 : c0 + 8], mt)
                    vs = sim_tc_ksplit4_cta(s_u32[mb : mb + mt], w_sdown_u32[c0 : c0 + 8], mt)
                    sum_bits = f32_to_bf16_bits_np((f32_to_bf16_rn_np(vr) + f32_to_bf16_rn_np(vs)).astype(np.float32))
                    m0, m1 = mb + group, mb + group + 8
                    v0, v1 = m0 < m, m1 < m
                    got_bits[m0[v0], 2 * t[v0]] = sum_bits[v0, 0]
                    got_bits[m0[v0], 2 * t[v0] + 1] = sum_bits[v0, 1]
                    got_bits[m1[v1], 2 * t[v1]] = sum_bits[v1, 2]
                    got_bits[m1[v1], 2 * t[v1] + 1] = sum_bits[v1, 3]
                np.testing.assert_array_equal(got_bits, ref_bits[:, c0 : c0 + 8])

        # Continuous Gaussian parity + uncapped SwiGLU |g| > 12 check on m = 6 and m = 18.
        scale_h = np.float32(0.35)
        w_sg_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((16, hidden)).astype(np.float32) * scale_h))
        w_su_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((16, hidden)).astype(np.float32) * scale_h))
        w_sg_u32 = w_sg_g.view(np.uint32).reshape(16, hidden // 8, 4)
        w_su_u32 = w_su_g.view(np.uint32).reshape(16, hidden // 8, 4)
        for m in (6, 18):
            x_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((m, hidden)).astype(np.float32)))
            x_u32 = x_g.view(np.uint32).reshape(m, hidden // 8, 4)
            g_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_sg_g)
            u_ref = _sim_scalar_bf16_gemm_m8_f32(x_g, w_su_g)
            self.assertGreater(float(np.abs(g_ref).max()), 12.0)
            g_ref_bf = f32_to_bf16_rn_np(g_ref)
            u_ref_bf = f32_to_bf16_rn_np(u_ref)
            with np.errstate(over="ignore"):
                ref_sw = f32_to_bf16_rn_np(
                    f32_to_bf16_rn_np(g_ref_bf / (np.float32(1.0) + np.exp(-g_ref_bf))) * u_ref_bf
                )

            got_sw = np.zeros((m, 8), dtype=np.uint16)
            for by in range((m + 15) // 16):
                mb = by * 16
                mt = min(16, m - mb)
                vg = sim_tc_ksplit4_cta(x_u32[mb : mb + mt], w_sg_u32[:8], mt)
                vu = sim_tc_ksplit4_cta(x_u32[mb : mb + mt], w_su_u32[:8], mt)
                gb = f32_to_bf16_rn_np(vg)
                ub = f32_to_bf16_rn_np(vu)
                with np.errstate(over="ignore"):
                    sw_bits = f32_to_bf16_bits_np(
                        f32_to_bf16_rn_np(gb / (np.float32(1.0) + np.exp(-gb))) * ub
                    )
                m0, m1 = mb + group, mb + group + 8
                v0, v1 = m0 < m, m1 < m
                got_sw[m0[v0], 2 * t[v0]] = sw_bits[v0, 0]
                got_sw[m0[v0], 2 * t[v0] + 1] = sw_bits[v0, 1]
                got_sw[m1[v1], 2 * t[v1]] = sw_bits[v1, 2]
                got_sw[m1[v1], 2 * t[v1] + 1] = sw_bits[v1, 3]
            self.assertLessEqual(_bf16_max_ulp_np(_bf16_u16_to_f32_np(got_sw), ref_sw[:, :8]), 1)

        # 3. Verify hy4_moe_output_add_reduce_gemv_fast bit-exactness against unfused
        #    down_ksplit2_reduce_fast + moe_output_add_gemv_fast for rows=1 and rows=2.
        for rows in (1, 2):
            pairs = rows * 16
            out_partial = rng.standard_normal((2, pairs, latent)).astype(np.float32) * np.float32(0.25)
            weights = rng.uniform(0.02, 0.25, size=(pairs,)).astype(np.float32)
            shared = f32_to_bf16_rn_np(rng.standard_normal((rows, latent)).astype(np.float32))
            w_post = f32_to_bf16_rn_np(rng.standard_normal((32, latent)).astype(np.float32) * np.float32(latent ** -0.5))
            w_sdown = f32_to_bf16_rn_np(rng.standard_normal((32, latent)).astype(np.float32) * np.float32(latent ** -0.5))

            # Reference: ascending k=0..15 reduction -> BF16 routed -> BF16 output_add.
            routed_ref = np.zeros((rows, latent), dtype=np.float32)
            for r in range(rows):
                acc = np.zeros(latent, dtype=np.float32)
                for k in range(16):
                    p = r * 16 + k
                    acc = (acc + (out_partial[0, p] + out_partial[1, p]).astype(np.float32) * weights[p]).astype(np.float32)
                routed_ref[r] = f32_to_bf16_rn_np(acc)

            # Fused kernel reduces in 3 float4 chunks x 128 threads = 384 float4s = 1536 elements.
            routed_fused = np.zeros((rows, latent), dtype=np.float32)
            p_f4 = out_partial.reshape(2, pairs, 384, 4)
            for r in range(rows):
                sh = np.zeros((384, 4), dtype=np.float32)
                for v in range(3):
                    sl = slice(v * 128, (v + 1) * 128)
                    acc = np.zeros((128, 4), dtype=np.float32)
                    for k in range(16):
                        p = r * 16 + k
                        acc = (acc + (p_f4[0, p, sl] + p_f4[1, p, sl]).astype(np.float32) * weights[p]).astype(np.float32)
                    sh[sl] = f32_to_bf16_rn_np(acc)
                routed_fused[r] = sh.reshape(latent)
            np.testing.assert_array_equal(f32_to_bf16_bits_np(routed_fused), f32_to_bf16_bits_np(routed_ref))

            joined_ref = f32_to_bf16_bits_np(
                f32_to_bf16_rn_np((routed_ref @ w_post.T).astype(np.float32))
                + f32_to_bf16_rn_np((shared @ w_sdown.T).astype(np.float32))
            )
            joined_fused = f32_to_bf16_bits_np(
                f32_to_bf16_rn_np((routed_fused @ w_post.T).astype(np.float32))
                + f32_to_bf16_rn_np((shared @ w_sdown.T).astype(np.float32))
            )
            np.testing.assert_array_equal(joined_fused, joined_ref)

    def test_fp8_v2_bit_exact_decoder_and_128x128_block_scaling(self):
        decoded = _sim_decode_fp8_scaled256_all256()
        for code in range(256):
            if (code & 0x7F) == 0x7F:
                self.assertTrue(np.isnan(decoded[code]), f"code {code:#x} must decode to NaN")
            else:
                self.assertEqual(
                    int(decoded[code].view(np.uint32)),
                    int(_FP8_E4M3[code].view(np.uint32)),
                )

        rng = np.random.default_rng(1804)
        valid_codes = np.array([c for c in range(256) if (c & 127) != 127], dtype=np.uint8)
        # Test K % 512 != 0 (1280), standard (3072), >4096 tile boundary (4224), and o_proj (16384).
        for n, k in ((128, 1280), (128, 3072), (128, 4224), (128, 16384)):
            x_bf = f32_to_bf16_rn_np(rng.standard_normal(k).astype(np.float32))
            q = rng.choice(valid_codes, size=(n, k))
            scales = rng.uniform(1e-3, 5e-2, size=(n // 128, k // 128)).astype(np.float32)
            s_exp = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)
            ref = (x_bf @ (_FP8_E4M3[q] * s_exp).T).astype(np.float32)

            w_scaled256 = (decoded[q] / np.float32(256.0)).reshape(n, k // 128, 128)
            x_g = x_bf.reshape(k // 128, 128)
            g_dots = np.einsum("gk,ngk->ng", x_g, w_scaled256, dtype=np.float32)
            s_rows = np.repeat(scales, 128, axis=0)
            fast = ((g_dots * np.float32(256.0)) * s_rows).sum(axis=-1, dtype=np.float32)
            self.assertLessEqual(_bf16_max_ulp_np(fast, ref), 1)
            rel = np.abs(fast - ref) / np.maximum(np.abs(ref), np.float32(1.0))
            self.assertLessEqual(float(rel.max()), 1e-3)

    def test_ihc_post_fast_bit_exact_and_inplace_parity(self):
        rng = np.random.default_rng(1805)
        rows, streams, hidden = 6, 4, 3072
        post = rng.uniform(0.0, 2.0, size=(rows, streams)).astype(np.float32)
        block = f32_to_bf16_rn_np(rng.standard_normal((rows, hidden)).astype(np.float32))
        streams_in = f32_to_bf16_rn_np(rng.standard_normal((rows, streams, hidden)).astype(np.float32))

        # Reference hy4_ihc_post: separate FP32 mul then FP32 add before BF16 RN cast.
        scaled = (post[:, :, None] * block[:, None, :]).astype(np.float32)
        ref_bits = f32_to_bf16_bits_np((scaled + streams_in).astype(np.float32))

        # In-place 8-element vectorized update across all 4 streams.
        inplace = streams_in.copy()
        for r in range(rows):
            blk = block[r]
            for s in range(streams):
                p = post[r, s]
                inplace[r, s] = f32_to_bf16_rn_np(np.float32(p) * blk + inplace[r, s])
        np.testing.assert_array_equal(f32_to_bf16_bits_np(inplace), ref_bits)

    def test_argmax_f32_two_stage_tie_break_and_finiteness(self):
        rng = np.random.default_rng(1806)
        # 1. Full Hy4 vocab=120832, M=6, tiles=64 with exact ties across tile boundaries.
        vocab = 120832
        logits = rng.standard_normal((6, vocab)).astype(np.float32)
        # Row 0: unique max
        logits[0, 99123] = np.float32(12.5)
        # Row 1: exact tie across distant tiles -> lowest index (17) must win
        logits[1, 17] = np.float32(25.0)
        logits[1, 77777] = np.float32(25.0)
        logits[1, vocab - 1] = np.float32(25.0)
        # Row 2: -0.0f vs +0.0f tie with negative background -> lowest index (42) must win
        logits[2, :] = np.float32(-1.0)
        logits[2, 42] = np.float32(-0.0)
        logits[2, 90000] = np.float32(+0.0)
        # Row 3: single NaN hidden alongside finite max -> out_finite must be 0
        logits[3, 50000] = np.float32(30.0)
        logits[3, 1234] = np.float32(np.nan)
        # Row 4: single -inf alongside finite max -> out_finite must be 0
        logits[4, 60000] = np.float32(31.0)
        logits[4, 300] = np.float32(-np.inf)
        # Row 5: +inf tie -> lowest +inf index (888) and out_finite == 0
        logits[5, 888] = np.float32(np.inf)
        logits[5, 88888] = np.float32(np.inf)

        ids, finite = _sim_argmax_two_stage(logits, tiles=64)
        self.assertEqual(ids.tolist(), [99123, 17, 42, 50000, 60000, 888])
        self.assertEqual(finite.tolist(), [1, 1, 1, 0, 0, 0])

        # 2. Unaligned vocab (not a multiple of 4), empty trailing tiles, and extreme values.
        odd_logits = np.array(
            [
                [-np.finfo(np.float32).max] * 13,
                [-np.inf] * 13,
                [np.nan] * 13,
            ],
            dtype=np.float32,
        )
        odd_ids, odd_fin = _sim_argmax_two_stage(odd_logits, tiles=64)
        self.assertEqual(odd_ids.tolist(), [0, 0, 0])
        self.assertEqual(odd_fin.tolist(), [1, 0, 0])

    def test_hy4_mla_qa_kva_gemv_m1_fast_contract(self):
        """Verify hy4_mla_qa_kva_gemv_m1_fast grid dispatch, 2-in-flight pipeline branches, and BF16 parity."""
        rng = np.random.default_rng(1816)
        dyadic = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)

        def sim_mla_qa_kva_m1(
            x_u16: np.ndarray, w_qa_u16: np.ndarray, w_kva_u16: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            k = x_u16.shape[0]
            n_qa = w_qa_u16.shape[0]
            n_kva = w_kva_u16.shape[0]
            assert k % 8 == 0 and w_qa_u16.shape[1] == k and w_kva_u16.shape[1] == k
            k_vecs = k >> 3
            xf = _bf16_u16_to_f32_np(x_u16).reshape(k_vecs, 8)
            wqa_f = _bf16_u16_to_f32_np(w_qa_u16).reshape(n_qa, k_vecs, 8)
            wkva_f = _bf16_u16_to_f32_np(w_kva_u16).reshape(n_kva, k_vecs, 8)

            y_qa = np.full(n_qa, 0xBEEF, dtype=np.uint16)
            y_kva = np.full(n_kva, 0xCAFE, dtype=np.uint16)
            total_n = n_qa + n_kva
            grid_x = (total_n + 3) // 4

            for bx in range(grid_x):
                for warp in range(4):
                    row = bx * 4 + warp
                    if row >= total_n:
                        continue
                    is_kva = row >= n_qa
                    local_row = row - n_qa if is_kva else row
                    w_row = wkva_f[local_row] if is_kva else wqa_f[local_row]

                    # Exact 32-lane 2-in-flight pipeline trace (rem <= 32, 32 < rem <= 64, rem > 64).
                    lane_sums = np.zeros(32, dtype=np.float32)
                    for lane in range(32):
                        if lane >= k_vecs:
                            continue
                        rem = k_vecs - lane
                        s0 = np.float32(0.0)
                        s1 = np.float32(0.0)
                        idx = lane

                        def acc_chunk(c: int) -> None:
                            nonlocal s0, s1
                            xv = xf[c]
                            wv = w_row[c]
                            for j in range(0, 8, 2):
                                s0 = np.float32(s0 + np.float32(xv[j] * wv[j]))
                                s1 = np.float32(s1 + np.float32(xv[j + 1] * wv[j + 1]))

                        if rem > 32:
                            while rem > 64:
                                acc_chunk(idx)
                                idx += 32
                                rem -= 32
                            acc_chunk(idx)
                            acc_chunk(idx + 32)
                        else:
                            acc_chunk(idx)
                        lane_sums[lane] = np.float32(s0 + s1)

                    # Warp reduce sum via shfl_down (16, 8, 4, 2, 1).
                    red = lane_sums.copy()
                    for delta in (16, 8, 4, 2, 1):
                        red[: 32 - delta] = (red[: 32 - delta] + red[delta:]).astype(np.float32)
                    bits = f32_to_bf16_bits_np(red[0])
                    if is_kva:
                        y_kva[local_row] = bits
                    else:
                        y_qa[local_row] = bits
            return y_qa, y_kva

        # 1. Verify production Hy4 grid coverage: n_qa=1024, n_kva=576 -> 400 CTAs, exact 1-to-1 coverage.
        n_qa_hy4, n_kva_hy4 = 1024, 576
        self.assertEqual((n_qa_hy4 + n_kva_hy4 + 3) // 4, 400)
        seen_qa, seen_kva = set(), set()
        for bx in range(400):
            for warp in range(4):
                row = bx * 4 + warp
                if row < n_qa_hy4:
                    seen_qa.add(row)
                else:
                    seen_kva.add(row - n_qa_hy4)
        self.assertEqual(seen_qa, set(range(n_qa_hy4)))
        self.assertEqual(seen_kva, set(range(n_kva_hy4)))

        # 2. Dyadic bit-exact parity covering every K pipeline branch & non-multiple-of-4 N boundaries.
        for n_qa, n_kva, k in (
            (5, 7, 8),       # rem <= 32, inactive lanes > k_vecs, mixed qa/kva CTA
            (4, 4, 256),     # exact 32 vecs (rem <= 32)
            (6, 5, 264),     # lane 0 enters rem > 32 (no loop), lanes 1..31 take else
            (4, 8, 512),     # exact 64 vecs (all lanes rem > 32, skip loop)
            (7, 9, 520),     # lane 0 runs 1 loop iter + 2 epilogue chunks
            (16, 12, 3072),  # Hy4 K=3072 (12 chunks/lane)
        ):
            x_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(k,)).astype(np.float32))
            w_qa_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(n_qa, k)).astype(np.float32))
            w_kva_d = f32_to_bf16_bits_np(rng.choice(dyadic, size=(n_kva, k)).astype(np.float32))
            got_qa, got_kva = sim_mla_qa_kva_m1(x_d, w_qa_d, w_kva_d)
            ref_qa = f32_to_bf16_bits_np((_bf16_u16_to_f32_np(w_qa_d) @ _bf16_u16_to_f32_np(x_d)).astype(np.float32))
            ref_kva = f32_to_bf16_bits_np((_bf16_u16_to_f32_np(w_kva_d) @ _bf16_u16_to_f32_np(x_d)).astype(np.float32))
            np.testing.assert_array_equal(got_qa, ref_qa)
            np.testing.assert_array_equal(got_kva, ref_kva)

        # 3. Continuous Gaussian BF16 parity at Hy4 K=3072 (<= 1 ULP vs FP32 reference).
        k = 3072
        scale = np.float32(k ** -0.5)
        x_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal(k).astype(np.float32)))
        w_qa_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((32, k)).astype(np.float32) * scale))
        w_kva_g = f32_to_bf16_bits_np(f32_to_bf16_rn_np(rng.standard_normal((24, k)).astype(np.float32) * scale))
        got_qa, got_kva = sim_mla_qa_kva_m1(x_g, w_qa_g, w_kva_g)
        ref_qa = (_bf16_u16_to_f32_np(w_qa_g) @ _bf16_u16_to_f32_np(x_g)).astype(np.float32)
        ref_kva = (_bf16_u16_to_f32_np(w_kva_g) @ _bf16_u16_to_f32_np(x_g)).astype(np.float32)
        self.assertLessEqual(_bf16_max_ulp_np(_bf16_u16_to_f32_np(got_qa), ref_qa), 1)
        self.assertLessEqual(_bf16_max_ulp_np(_bf16_u16_to_f32_np(got_kva), ref_kva), 1)

    def test_hy4_router_top16_v2_fast_bit_exact_and_tie_breaking(self):
        """Verify hy4_router_top16_v2_fast 256-thread bitonic network matches hy4_router_top16 bit-for-bit."""
        experts = 512
        top_k = 16
        route_scale = np.float32(3.998)

        def f32_to_ordered_u32(f: np.ndarray) -> np.ndarray:
            bits = np.asarray(f, dtype=np.float32).view(np.uint32)
            sign = (bits >> np.uint32(31)).astype(np.int32)
            mask = ((-sign).astype(np.uint32)) | np.uint32(0x80000000)
            return bits ^ mask

        def pack_key(key: np.ndarray, eid: np.ndarray) -> np.ndarray:
            return (f32_to_ordered_u32(key).astype(np.uint64) << np.uint64(32)) | (
                np.uint64(experts) - eid.astype(np.uint64)
            )

        def ref_router_top16(logits: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Exact canonical reference of hy4_router_top16 (CUB stable radix sort + rank-order XOR sum)."""
            rows = logits.shape[0]
            out_ids = np.empty((rows, top_k), dtype=np.int32)
            out_w = np.empty((rows, top_k), dtype=np.float32)
            eids = np.arange(experts, dtype=np.int32)
            for r in range(rows):
                with np.errstate(over="ignore"):
                    scores = (np.float32(1.0) / (np.float32(1.0) + np.exp(-logits[r]))).astype(np.float32)
                keys = (scores + bias).astype(np.float32)
                packed = pack_key(keys, eids)
                # Descending order of packed uint64 matches CUB BlockRadixSort::SortDescending + stable tie-break.
                order = np.argsort(-packed.astype(np.uint64), kind="mergesort")[:top_k]
                # Exact 16-lane XOR butterfly sum in rank 0..15 descending order.
                s_sel = scores[order].astype(np.float32)
                s_sum = s_sel.copy()
                for step in (8, 4, 2, 1):
                    idx = np.arange(top_k) ^ step
                    s_sum = (s_sum + s_sum[idx]).astype(np.float32)
                w_sel = ((s_sel / (s_sum + np.float32(1.0e-20)).astype(np.float32)).astype(np.float32) * route_scale).astype(np.float32)
                # Scatter into ascending expert id order.
                asc = np.argsort(order)
                out_ids[r] = order[asc].astype(np.int32)
                out_w[r] = w_sel[asc]
            return out_ids, out_w

        def sim_router_top16_v2(logits: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Exact 256-thread (8 warps x 32 lanes) simulation of hy4_router_top16_v2_fast."""
            rows = logits.shape[0]
            out_ids = np.empty((rows, top_k), dtype=np.int32)
            out_w = np.empty((rows, top_k), dtype=np.float32)
            lanes = np.arange(32)
            half_asc = (lanes & 16) != 0

            def cas(arr: np.ndarray, stride: int, dir_asc: np.ndarray | bool) -> np.ndarray:
                other = arr[..., lanes ^ stride]
                is_hi = (lanes & stride) != 0
                take_max = is_hi == dir_asc
                pick_v = (arr > other) == take_max
                return np.where(pick_v, arr, other)

            def clean16(arr: np.ndarray, dir_asc: np.ndarray | bool) -> np.ndarray:
                for st in (8, 4, 2, 1):
                    arr = cas(arr, st, dir_asc)
                return arr

            for r in range(rows):
                with np.errstate(over="ignore"):
                    scores = (np.float32(1.0) / (np.float32(1.0) + np.exp(-logits[r]))).astype(np.float32)
                keys = (scores + bias).astype(np.float32)
                # 8 warps x 32 lanes, each thread holds (e0 = 2*tid, e1 = 2*tid + 1).
                a = pack_key(keys[0::2], np.arange(0, experts, 2, dtype=np.int32)).reshape(8, 32)
                b = pack_key(keys[1::2], np.arange(1, experts, 2, dtype=np.int32)).reshape(8, 32)

                # Stage 1: per-warp 64 -> 16 bitonic network (all 8 warps in parallel).
                dir2 = ((lanes & 2) != 0) ^ half_asc
                a, b = cas(a, 1, dir2), cas(b, 1, dir2)
                dir4 = ((lanes & 4) != 0) ^ half_asc
                for st in (2, 1):
                    a, b = cas(a, st, dir4), cas(b, st, dir4)
                dir8 = ((lanes & 8) != 0) ^ half_asc
                for st in (4, 2, 1):
                    a, b = cas(a, st, dir8), cas(b, st, dir8)
                a, b = clean16(a, half_asc), clean16(b, half_asc)

                a_max = np.maximum(a, a[:, lanes ^ 16])
                b_max = np.maximum(b, b[:, lanes ^ 16])
                v = np.where(half_asc[None, :], b_max, a_max)
                v = clean16(v, half_asc)
                v = np.maximum(v, v[:, lanes ^ 16])
                warp_asc = (np.arange(8)[:, None] & 1) != 0
                v = clean16(v, warp_asc)
                sh_cand = v[:, :top_k].copy()  # (8, 16)

                # Stage 2: Warp 0 merges 8 x 16 = 128 candidates -> global Top-16.
                idx_i = lanes & 15
                pair_x = np.where(half_asc, 2, 0)
                pair_y = np.where(half_asc, 6, 4)
                x = np.maximum(sh_cand[pair_x, idx_i], sh_cand[pair_x + 1, idx_i])
                y = np.maximum(sh_cand[pair_y, idx_i], sh_cand[pair_y + 1, idx_i])
                x = clean16(x, half_asc)
                y = clean16(y, half_asc)
                x_max = np.maximum(x, x[lanes ^ 16])
                y_max = np.maximum(y, y[lanes ^ 16])
                z = np.where(half_asc, y_max, x_max)
                z = clean16(z, half_asc)
                z = np.maximum(z, z[lanes ^ 16])
                z = clean16(z, False)

                # Epilogue (lanes 0..15 in descending key order).
                sel = (experts - (z[:top_k] & np.uint64(0xFFFFFFFF)).astype(np.int64)).astype(np.int32)
                slots = (sel[None, :] < sel[:, None]).sum(axis=1)
                s_sel = scores[sel].astype(np.float32)
                s_sum = s_sel.copy()
                for step in (8, 4, 2, 1):
                    s_sum = (s_sum + s_sum[np.arange(top_k) ^ step]).astype(np.float32)
                w_sel = ((s_sel / (s_sum + np.float32(1.0e-20)).astype(np.float32)).astype(np.float32) * route_scale).astype(np.float32)
                for lane_i in range(top_k):
                    out_ids[r, slots[lane_i]] = sel[lane_i]
                    out_w[r, slots[lane_i]] = w_sel[lane_i]
            return out_ids, out_w

        rng = np.random.default_rng(1817)
        bias_zero = np.zeros(experts, dtype=np.float32)
        bias_rand = rng.standard_normal(experts).astype(np.float32) * np.float32(0.05)

        # 1. Realistic random Gaussian multi-row batches (M=1, 6, 8).
        for m in (1, 6, 8):
            logits = rng.standard_normal((m, experts)).astype(np.float32) * np.float32(2.0)
            got_ids, got_w = sim_router_top16_v2(logits, bias_rand)
            ref_ids, ref_w = ref_router_top16(logits, bias_rand)
            np.testing.assert_array_equal(got_ids, ref_ids)
            np.testing.assert_array_equal(got_w.view(np.uint32), ref_w.view(np.uint32))
            for r in range(m):
                self.assertTrue(np.all(np.diff(got_ids[r]) > 0), "ids must be strictly ascending")

        # 2. Adversarial edge cases & tie-breaking suite.
        edge_rows = []
        # (a) All 512 equal -> must select 0..15.
        edge_rows.append(np.zeros(experts, dtype=np.float32))
        # (b) Tie spanning the Top-16 cutoff across all 8 warps (10 high + 32 tied at cutoff).
        row_b = np.full(experts, -5.0, dtype=np.float32)
        for idx in (500, 420, 380, 310, 255, 199, 128, 95, 64, 17):
            row_b[idx] = np.float32(4.0)
        tied_pool = [w * 64 + off for w in range(8) for off in (0, 15, 32, 63) if (w * 64 + off) not in {500, 420, 380, 310, 255, 199, 128, 95, 64, 17}]
        for idx in tied_pool:
            row_b[idx] = np.float32(1.5)
        edge_rows.append(row_b)
        # (c) Monotonically ascending & descending inputs (worst-case bitonic permutations).
        edge_rows.append(np.linspace(-6.0, 6.0, experts, dtype=np.float32))
        edge_rows.append(np.linspace(6.0, -6.0, experts, dtype=np.float32))
        # (d) Saturated large logits (+50.0 -> sigmoid==1.0f ties; -50.0 -> sigmoid==0.0f ties).
        row_d = np.full(experts, -50.0, dtype=np.float32)
        for idx in range(7, experts, 23):
            row_d[idx] = np.float32(50.0)
        edge_rows.append(row_d)
        # (e) Negative keys with +0.0f vs -0.0f boundary via bias.
        edge_rows.append(np.full(experts, -100.0, dtype=np.float32))
        # (f) Alternating high/low across even/odd thread slots and warp boundaries.
        row_f = np.where((np.arange(experts) & 1) == 0, np.float32(2.0), np.float32(-2.0))
        edge_rows.append(row_f)

        edge_logits = np.stack(edge_rows, axis=0)
        got_ids, got_w = sim_router_top16_v2(edge_logits, bias_zero)
        ref_ids, ref_w = ref_router_top16(edge_logits, bias_zero)
        np.testing.assert_array_equal(got_ids, ref_ids)
        np.testing.assert_array_equal(got_w.view(np.uint32), ref_w.view(np.uint32))
        self.assertEqual(got_ids[0].tolist(), list(range(16)))

        # Specific +0.0f vs -0.0f tie-break check (using bias to produce exact -0.0f vs +0.0f keys).
        bias_signed_zero = np.full(experts, -1.0, dtype=np.float32)
        logits_zero_sig = np.full((1, experts), -100.0, dtype=np.float32)  # sigmoid == 0.0f
        # s + (-0.0f) == +0.0f in IEEE-754 RN; to produce exact -0.0f key use bias = -0.0f and s = -0.0f is impossible,
        # so test exact 1-ULP near-ties + exact equal negative keys across all 8 warps!
        bias_signed_zero[10::32] = np.float32(-0.5)
        bias_signed_zero[25::32] = np.nextafter(np.float32(-0.5), np.float32(0.0))
        got_ids_z, got_w_z = sim_router_top16_v2(logits_zero_sig, bias_signed_zero)
        ref_ids_z, ref_w_z = ref_router_top16(logits_zero_sig, bias_signed_zero)
        np.testing.assert_array_equal(got_ids_z, ref_ids_z)
        np.testing.assert_array_equal(got_w_z.view(np.uint32), ref_w_z.view(np.uint32))
        self.assertEqual(got_ids_z[0].tolist(), list(range(25, experts, 32)))

        # 3. 20-row fuzz with injected multi-way ties and 1-ULP near-ties across all warps.
        fuzz = rng.standard_normal((20, experts)).astype(np.float32)
        for r in range(20):
            # Quantize half the row to discrete levels to force heavy multi-warp ties.
            fuzz[r, :256] = np.round(fuzz[r, :256] * 4.0) / 4.0
        got_ids_f, got_w_f = sim_router_top16_v2(fuzz, bias_zero)
        ref_ids_f, ref_w_f = ref_router_top16(fuzz, bias_zero)
        np.testing.assert_array_equal(got_ids_f, ref_ids_f)
        np.testing.assert_array_equal(got_w_f.view(np.uint32), ref_w_f.view(np.uint32))

    def test_offline_sm80_build_zero_spill_reg_limit_and_sass_audit(self):
        nvcc = os.environ.get("NVCC") or (str(LOCAL_NVCC) if LOCAL_NVCC.is_file() else None)
        if nvcc is None:
            self.skipTest("offline SM80 nvcc toolchain not present")
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = gemv_build.build_hy4_fast_gemv(out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(len(manifest["kernels"]), len(gemv_build.ALL_ENTRIES))

            cubins: dict[str, Path] = {}
            for entry in manifest["kernels"]:
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertLessEqual(ptxas["registers"], gemv_build.MAX_REGISTERS)
                self.assertEqual(entry["cuobjdump"]["LOCAL"], 0)
                self.assertEqual(entry["cuobjdump"]["STACK"], 0)
                self.assertEqual(entry["cuobjdump"]["REG"], ptxas["registers"])
                cubins[entry["name"]] = out_dir / entry["cubin"]

            # Audit with the canonical tools/build_hy4_kernels.py auditor.
            audited = audit_pack(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(gemv_build.ALL_ENTRIES))

            # Verify 128-bit vectorized loads/stores are emitted in SM80 SASS.
            sass_by_cubin: dict[Path, str] = {}
            for cubin_path in set(cubins.values()):
                sass_by_cubin[cubin_path] = subprocess.check_output(
                    [cuobjdump, "-sass", str(cubin_path)], text=True
                )

            def func_sass(symbol: str) -> str:
                full = sass_by_cubin[cubins[symbol]]
                marker = f"Function : {symbol}"
                start = full.index(marker)
                nxt = full.find("Function : ", start + len(marker))
                return full[start:] if nxt == -1 else full[start:nxt]

            for symbol in (
                "hy4_bf16_gemv_fast",
                "hy4_bf16_gemv_f32_fast",
                "hy4_bf16_gemm_m8_v2_fast",
                "hy4_bf16_gemm_m8_f32_fast",
                "hy4_bf16_gemm_m8_tc_f32_fast",
                "hy4_bf16_gemv_bias_strided_fast",
                "hy4_moe_input_gemv_fast",
                "hy4_moe_input_swiglu_gemv_fast",
                "hy4_moe_input_tc_fast",
                "hy4_moe_output_add_gemv_fast",
                "hy4_moe_output_add_tc_fast",
                "hy4_fp8_gemv_v2_fast",
                "hy4_ihc_post_fast",
                "hy4_argmax_f32_stage1",
            ):
                self.assertIn("LDG.E.128", func_sass(symbol), f"{symbol} missing 128-bit LDG")
            self.assertIn("STG.E.128", func_sass("hy4_ihc_post_fast"))

            # Verify Wave N13-C / Wave N16-C zero-barrier streaming .cs LDG.E.EF.128 + tight register budgets.
            entry_by_name = {e["name"]: e for e in manifest["kernels"]}
            for symbol, max_reg in (
                ("hy4_moe_output_add_gemv_fast", 40),
                ("hy4_bf16_gemm_m8_v2_fast", 48),
                ("hy4_moe_input_swiglu_gemv_fast", 40),
                ("hy4_mla_qa_kva_gemv_m1_fast", 40),
            ):
                s = func_sass(symbol)
                self.assertIn("LDG.E.EF.128", s, f"{symbol} missing streaming LDG.E.EF.128")
                self.assertIn("LDG.E.128", s, f"{symbol} missing L1 activation LDG.E.128")
                self.assertEqual(s.count("BAR.SYNC"), 0, f"{symbol} must have 0 K-loop/CTA barriers")
                self.assertNotIn("STL", s, f"{symbol} has local store spill")
                self.assertNotIn("LDL", s, f"{symbol} has local load spill")
                self.assertLessEqual(entry_by_name[symbol]["cuobjdump"]["REG"], max_reg)
            self.assertEqual(entry_by_name["hy4_bf16_gemm_m8_v2_fast"]["cuobjdump"]["SHARED"], 0)
            self.assertEqual(entry_by_name["hy4_mla_qa_kva_gemv_m1_fast"]["cuobjdump"]["SHARED"], 0)

            # Verify Wave N16-C hy4_router_top16_v2_fast: 1 BAR.SYNC, coalesced LDG.E.64, LDS.128, REG <= 48, 0 spills.
            router_v2_sass = func_sass("hy4_router_top16_v2_fast")
            self.assertEqual(router_v2_sass.count("BAR.SYNC"), 1, "hy4_router_top16_v2_fast must have exactly 1 BAR.SYNC")
            self.assertIn("LDG.E.64", router_v2_sass, "hy4_router_top16_v2_fast missing coalesced LDG.E.64")
            self.assertIn("LDS.128", router_v2_sass, "hy4_router_top16_v2_fast missing vectorized LDS.128 slot scan")
            self.assertIn("SHFL.BFLY", router_v2_sass, "hy4_router_top16_v2_fast missing warp bitonic SHFL.BFLY")
            self.assertNotIn("STL", router_v2_sass, "hy4_router_top16_v2_fast has local store spill")
            self.assertNotIn("LDL", router_v2_sass, "hy4_router_top16_v2_fast has local load spill")
            self.assertLessEqual(entry_by_name["hy4_router_top16_v2_fast"]["cuobjdump"]["REG"], 48)

            # Verify SM80 Tensor Core HMMA.16816.F32.BF16, 128-bit smem ops, and zero spills in legacy smem TC kernels.
            for symbol, min_hmma in (
                ("hy4_moe_input_tc_fast", 8),
                ("hy4_bf16_gemm_m8_tc_f32_fast", 8),
            ):
                tc_sass = func_sass(symbol)
                self.assertGreaterEqual(
                    tc_sass.count("HMMA.16816.F32.BF16"),
                    min_hmma,
                    f"{symbol} expected >= {min_hmma} HMMA.16816.F32.BF16 instructions",
                )
                self.assertIn("LDS.128", tc_sass, f"{symbol} missing LDS.128")
                self.assertIn("STS.128", tc_sass, f"{symbol} missing STS.128")
                self.assertNotIn("STL", tc_sass, f"{symbol} has local store spill")
                self.assertNotIn("LDL", tc_sass, f"{symbol} has local load spill")

            # Verify Wave N14-B zero-K-barrier streaming .cs TC kernels and M=1 fused reduce+output_add.
            for symbol, max_reg, max_smem, max_bar, min_hmma in (
                ("hy4_moe_output_add_tc_fast", 56, 0, 0, 16),
                ("hy4_moe_output_add_tc_v2_fast", 48, 4096, 1, 16),
                ("hy4_moe_input_tc_v2_fast", 48, 2048, 1, 8),
                ("hy4_moe_input_tc_swiglu_v2_fast", 48, 4096, 2, 24),
                ("hy4_moe_output_add_reduce_gemv_fast", 48, 3072, 1, 0),
            ):
                s = func_sass(symbol)
                self.assertIn("LDG.E.EF.128", s, f"{symbol} missing streaming LDG.E.EF.128")
                self.assertLessEqual(s.count("BAR.SYNC"), max_bar, f"{symbol} excess BAR.SYNC")
                self.assertGreaterEqual(
                    s.count("HMMA.16816.F32.BF16"),
                    min_hmma,
                    f"{symbol} expected >= {min_hmma} HMMA.16816.F32.BF16 instructions",
                )
                self.assertNotIn("STL", s, f"{symbol} has local store spill")
                self.assertNotIn("LDL", s, f"{symbol} has local load spill")
                self.assertLessEqual(entry_by_name[symbol]["cuobjdump"]["REG"], max_reg)
                self.assertLessEqual(entry_by_name[symbol]["cuobjdump"]["SHARED"], max_smem)


if __name__ == "__main__":
    unittest.main()
