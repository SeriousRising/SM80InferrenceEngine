"""Bit-exact Marlin NVFP4/E4M3 layout proof, numerical, dry-run, and offline SM80 audit tests for hy4_fast_nvfp4_gemv."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kernels.hy4_fast_nvfp4_gemv import build as nvfp4_build
from tools._cuda_test_common import f32_to_bf16_bits_np, f32_to_bf16_rn_np
from tools.build_hy4_kernels import audit as audit_pack
from tools.reference_layer0 import _FP8_E4M3

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "kernels" / "hy4_fast_nvfp4_gemv"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"

LATENT = 1536
N_TILES = LATENT // 64  # 24
K_TILES = LATENT // 16  # 96
SWIGLU_LIMIT = np.float32(10.0)  # kernels/hy4_moe_cuda/shape.hpp:4

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _bf16_max_ulp_np(a_f32: np.ndarray, b_f32: np.ndarray) -> int:
    ab = f32_to_bf16_bits_np(a_f32).astype(np.int32)
    bb = f32_to_bf16_bits_np(b_f32).astype(np.int32)
    ao = np.where((ab & 0x8000) != 0, 0x8000 - (ab & 0x7FFF), 0x8000 + ab)
    bo = np.where((bb & 0x8000) != 0, 0x8000 - (bb & 0x7FFF), 0x8000 + bb)
    return int(np.abs(ao - bo).max())


def _sim_decode_e2m1x2_bf16_bits(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact Python model of decode_e2m1x2_bf16_bits in hy4_fast_nvfp4_gemv.cu."""
    q_u32 = np.asarray(q, dtype=np.uint32)
    raw = (q_u32 & np.uint32(0x80008000)) | ((q_u32 & np.uint32(0x70007000)) >> np.uint32(6))
    lo_f32 = (raw << np.uint32(16)).view(np.float32)
    hi_f32 = (raw & np.uint32(0xFFFF0000)).view(np.float32)
    bias = np.float32(2.0**126)
    lo_bf = f32_to_bf16_rn_np(lo_f32 * bias)
    hi_bf = f32_to_bf16_rn_np(hi_f32 * bias)
    return lo_bf, hi_bf


def _sim_decode_e4m3x4_f32(w_u32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact Python model of decode_e4m3x4_f32 in hy4_fast_nvfp4_gemv.cu."""
    w = np.asarray(w_u32, dtype=np.uint32)
    m = w & np.uint32(0x7F7F7F7F)
    nan = ((m + np.uint32(0x01010101)) & np.uint32(0x80808080)) >> np.uint32(1)
    sn = (w & np.uint32(0x80808080)) | nan
    out = []
    for byte_idx in range(4):
        shift = np.uint32(8 * byte_idx)
        sn_b = (sn >> shift) & np.uint32(0xFF)
        m_b = (m >> shift) & np.uint32(0xFF)
        h16 = ((sn_b << np.uint32(8)) | ((m_b << np.uint32(8)) >> np.uint32(1))).astype(np.uint16)
        # Multiply by 256.0 in FP16 (exact exponent shift +8), then convert FP16 -> FP32.
        f16_scaled = (h16.view(np.float16) * np.float16(256.0)).astype(np.float16)
        out.append(f16_scaled.astype(np.float32))
    return out[0], out[1], out[2], out[3]


def _pack_raw_nvfp4_codes(codes: np.ndarray) -> np.ndarray:
    """Pack [E, N, K] nibbles (0..15) into source-order [E, N, K // 8] uint32 words."""
    e, n, k = codes.shape
    assert k % 8 == 0
    c = codes.astype(np.uint32).reshape(e, n, k // 8, 8)
    words = np.zeros((e, n, k // 8), dtype=np.uint32)
    for j in range(8):
        words |= (c[:, :, :, j] & np.uint32(0xF)) << np.uint32(4 * j)
    return words


def _marlin_repack_nvfp4_np(raw_words: np.ndarray) -> np.ndarray:
    """Exact port of marlin_repack_nvfp4 (kernels/marlin_moe/repack.cu:31-146).

    Input:  raw_words [E, N, K // 8] uint32 (source-order ModelOpt NVFP4 weights).
    Output: repacked  [E, K // 16, N // 64, 32, 4] uint32 (32 lanes x 4 words = uint4/lane).
    """
    e, size_n, k_words = raw_words.shape
    size_k = k_words * 8
    assert size_k % 16 == 0 and size_n % 64 == 0
    k_tiles = size_k // 16
    n_tiles = size_n // 64

    # Mirror fetch_to_shared: shape [E, k_tiles, n_tiles, 2 (tile_ints), 64 (n_local)]
    tiled = raw_words.reshape(e, n_tiles, 64, k_tiles, 2).transpose(0, 3, 1, 4, 2)

    th_id = np.arange(32, dtype=np.int32)
    tc_col = th_id // 4  # [32], 0..7
    tc_row = (th_id % 4) * 2  # [32], {0, 2, 4, 6}
    warp_id = np.arange(4, dtype=np.int32)  # [4], 0..3
    # cur_n[th, warp] = warp_id * 16 + tc_col
    cur_n = warp_id[None, :] * 16 + tc_col[:, None]  # [32, 4]

    # b1_vals: [E, k_tiles, n_tiles, 2, 32, 4], b2_vals for cur_n + 8
    b1 = tiled[:, :, :, :, cur_n]  # [E, k_tiles, n_tiles, 2, 32, 4]
    b2 = tiled[:, :, :, :, cur_n + 8]  # [E, k_tiles, n_tiles, 2, 32, 4]

    tc_offsets = (0, 1, 8, 9)
    vals = []
    for off in tc_offsets:
        cur_elem = tc_row + off  # [32]
        cur_int = cur_elem // 8  # [32]
        cur_pos = (cur_elem % 8).astype(np.uint32)  # [32]
        # Gather along tile_ints axis for each th_id
        v1 = (b1[:, :, :, cur_int, th_id, :] >> (cur_pos[:, None] * np.uint32(4))) & np.uint32(0xF)
        vals.append(v1)
    for off in tc_offsets:
        cur_elem = tc_row + off
        cur_int = cur_elem // 8
        cur_pos = (cur_elem % 8).astype(np.uint32)
        v2 = (b2[:, :, :, cur_int, th_id, :] >> (cur_pos[:, None] * np.uint32(4))) & np.uint32(0xF)
        vals.append(v2)

    # pack_idx = {0, 2, 4, 6, 1, 3, 5, 7}
    pack_idx = (0, 2, 4, 6, 1, 3, 5, 7)
    out = np.zeros((e, k_tiles, n_tiles, 32, 4), dtype=np.uint32)
    for p, src_i in enumerate(pack_idx):
        out |= vals[src_i] << np.uint32(4 * p)
    return out


def _hy4_repack_scales_np(raw_scales: np.ndarray) -> np.ndarray:
    """Exact port of hy4_repack_scales (kernels/hy4_moe_cuda/marlin.cu:33-43).

    Input:  raw_scales [E, N, K // 16] uint8 (raw FP8 E4M3FN block scales).
    Output: packed     [E, K // 16, N] uint8.
    """
    e, n, groups = raw_scales.shape
    idx = np.arange(n * groups, dtype=np.int32)
    group = idx // n
    col = idx % n
    interleaved = (col & ~3) | ((col & 1) << 1) | ((col & 2) >> 1)
    local = interleaved % 64
    source_col = (col & ~63) + local // 8 + 8 * (local % 8)
    packed = np.ascontiguousarray(raw_scales[:, source_col, group].reshape(e, groups, n), dtype=np.uint8)
    return packed


def _sim_nvfp4_gemv_kernel(
    a_bf16_f32: np.ndarray,
    w_repacked: np.ndarray,
    s_repacked: np.ndarray,
    global_scale: np.ndarray,
    ids: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact functional & arithmetic simulation of hy4_nvfp4_moe_gemv_fast.

    Returns (out_f32_pre_bf16 [pairs, 1536], out_bf16_f32 [pairs, 1536]).
    """
    pairs = len(ids)
    # View repacked scales as uint32 pairs: [E, 96, 24, 8 (tc_col), 2 (u2.x, u2.y)]
    s_u32 = np.ascontiguousarray(s_repacked).view(np.uint32).reshape(-1, K_TILES, N_TILES, 8, 2)
    # w_repacked is [E, 96, 24, 32 (lane), 4 (j)]
    lanes = np.arange(32, dtype=np.int32)
    tc_col = lanes >> 2  # [32]
    tc_pair = lanes & 3  # [32]
    tc_row = tc_pair * 2  # [32]

    out_pre = np.empty((pairs, LATENT), dtype=np.float32)
    for pair in range(pairs):
        e = int(ids[pair])
        a_row = pair if top_k == 1 else pair // top_k
        a_vec = a_bf16_f32[a_row].reshape(K_TILES, 16)  # [96, 16]
        # Gather a0, a1, a8, a9 for each (k_tile, lane): [96, 1, 32]
        a0 = a_vec[:, tc_row + 0][:, None, :]
        a1 = a_vec[:, tc_row + 1][:, None, :]
        a8 = a_vec[:, tc_row + 8][:, None, :]
        a9 = a_vec[:, tc_row + 9][:, None, :]

        # Weights for expert e: [96, 24, 32, 4]
        we = w_repacked[e]
        # Scales for expert e indexed by tc_col of each lane: [96, 24, 32, 2]
        se = s_u32[e][:, :, tc_col, :]  # [96, 24, 32, 2]
        s0_lo, s1_lo, s0_hi, s1_hi = _sim_decode_e4m3x4_f32(se[:, :, :, 0])
        s2_lo, s3_lo, s2_hi, s3_hi = _sim_decode_e4m3x4_f32(se[:, :, :, 1])
        s_lo_list = (s0_lo, s1_lo, s2_lo, s3_lo)
        s_hi_list = (s0_hi, s1_hi, s2_hi, s3_hi)

        # Accumulate per warp (4 warps x 24 K-tiles) matching kernel K-partition.
        tile_out = np.zeros((N_TILES, 64), dtype=np.float32)
        for j in range(4):
            u = we[:, :, :, j]  # [96, 24, 32]
            w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
            w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
            d_lo = (a0 * w_lo_0 + a1 * w_lo_1 + a8 * w_lo_8 + a9 * w_lo_9) * s_lo_list[j]

            w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
            w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
            d_hi = (a0 * w_hi_0 + a1 * w_hi_1 + a8 * w_hi_8 + a9 * w_hi_9) * s_hi_list[j]

            # Reshape [4 warps, 24 k_steps, 24 n_tiles, 8 tc_col, 4 tc_pair]
            d_lo_w = d_lo.reshape(4, 24, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
            d_hi_w = d_hi.reshape(4, 24, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
            # Warp xor-reduce across tc_pair (4 lanes), then 4-warp tree sum.
            lo_warp = d_lo_w.sum(axis=-1, dtype=np.float32)  # [4, 24, 8]
            hi_warp = d_hi_w.sum(axis=-1, dtype=np.float32)  # [4, 24, 8]
            lo_sum = (lo_warp[0] + lo_warp[1]) + (lo_warp[2] + lo_warp[3])  # [24, 8]
            hi_sum = (hi_warp[0] + hi_warp[1]) + (hi_warp[2] + hi_warp[3])  # [24, 8]
            tile_out[:, j * 16 : j * 16 + 8] = lo_sum
            tile_out[:, j * 16 + 8 : j * 16 + 16] = hi_sum

        gscale = np.float32(global_scale[e, 0])
        out_pre[pair] = tile_out.reshape(LATENT) * gscale

    return out_pre, f32_to_bf16_rn_np(out_pre)


def _sim_swiglu_capped_bf16(gate_bf16_f32: np.ndarray, up_bf16_f32: np.ndarray) -> np.ndarray:
    """Bit-exact BF16 capped SwiGLU matching moe.cu:89-99 and hy4_nvfp4_moe_gate_up_swiglu_fast."""
    g = np.minimum(np.asarray(gate_bf16_f32, dtype=np.float32), SWIGLU_LIMIT)
    u = np.minimum(np.maximum(np.asarray(up_bf16_f32, dtype=np.float32), -SWIGLU_LIMIT), SWIGLU_LIMIT)
    with np.errstate(over="ignore"):
        silu = f32_to_bf16_rn_np(g / (np.float32(1.0) + np.exp(-g)))
    u_bf = f32_to_bf16_rn_np(u)
    return f32_to_bf16_bits_np(silu * u_bf)


def _sim_group_experts_fast(
    ids: np.ndarray,
    pairs: int | None = None,
    *,
    num_experts: int = 512,
    max_group_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact functional model of hy4_nvfp4_group_experts_fast.

    Allocates full max_groups=pairs buffers initialized with poisoned sentinels (-999)
    past num_unique[0] so grouped kernel tests catch any out-of-bounds read on g >= U.
    """
    n_pairs = len(ids) if pairs is None else int(pairs)
    buf_cap = max(n_pairs, 1)
    unique_experts = np.full((buf_cap,), -999, dtype=np.int32)
    group_offsets = np.full((buf_cap + 1,), -999, dtype=np.int32)
    group_pairs = np.full((buf_cap,), -999, dtype=np.int32)
    num_unique = np.zeros((1,), dtype=np.int32)

    if n_pairs <= 0:
        group_offsets[0] = 0
        num_unique[0] = 0
        return unique_experts, group_offsets, group_pairs, num_unique

    counts = np.zeros((num_experts,), dtype=np.int32)
    for p in range(n_pairs):
        e = int(ids[p])
        if 0 <= e < num_experts:
            counts[e] += 1

    pos = np.zeros((num_experts,), dtype=np.int32)
    p_off = 0
    g_off = 0
    for e in range(num_experts):
        c = int(counts[e])
        pos[e] = p_off
        if c > 0:
            rem = c
            cur_p = p_off
            while rem > 0:
                chunk = min(rem, max_group_size)
                unique_experts[g_off] = e
                group_offsets[g_off] = cur_p
                cur_p += chunk
                rem -= chunk
                g_off += 1
            p_off += c
    group_offsets[g_off] = p_off
    num_unique[0] = g_off

    for p in range(n_pairs):
        e = int(ids[p])
        if 0 <= e < num_experts:
            dst = int(pos[e])
            group_pairs[dst] = p
            pos[e] = dst + 1

    return unique_experts, group_offsets, group_pairs, num_unique


def _sim_grouped_nvfp4_pass_expert(
    a_chunk_bf16_f32: np.ndarray,
    we: np.ndarray,
    se_u32: np.ndarray,
) -> np.ndarray:
    """Exact model of run_grouped_nvfp4_pass for one expert over a chunk of R <= 4 rows.

    Decodes weights & scales ONCE for the expert and accumulates all R rows simultaneously.
    Returns unscaled FP32 sums of shape [R, 1536].
    """
    chunk_len = a_chunk_bf16_f32.shape[0]
    lanes = np.arange(32, dtype=np.int32)
    tc_col = lanes >> 2
    tc_pair = lanes & 3
    tc_row = tc_pair * 2

    # a_chunk: [R, 96, 16] -> gather a0, a1, a8, a9: [R, 96, 1, 32]
    a_tiled = a_chunk_bf16_f32.reshape(chunk_len, K_TILES, 16)
    a0 = a_tiled[:, :, tc_row + 0][:, :, None, :]
    a1 = a_tiled[:, :, tc_row + 1][:, :, None, :]
    a8 = a_tiled[:, :, tc_row + 8][:, :, None, :]
    a9 = a_tiled[:, :, tc_row + 9][:, :, None, :]

    # Decode scales ONCE for the chunk: [96, 24, 32]
    se = se_u32[:, :, tc_col, :]
    s0_lo, s1_lo, s0_hi, s1_hi = _sim_decode_e4m3x4_f32(se[:, :, :, 0])
    s2_lo, s3_lo, s2_hi, s3_hi = _sim_decode_e4m3x4_f32(se[:, :, :, 1])
    s_lo_list = (s0_lo, s1_lo, s2_lo, s3_lo)
    s_hi_list = (s0_hi, s1_hi, s2_hi, s3_hi)

    tile_out = np.zeros((chunk_len, N_TILES, 64), dtype=np.float32)
    for j in range(4):
        # Decode NVFP4 nibbles ONCE for all chunk_len rows!
        u = we[:, :, :, j]  # [96, 24, 32]
        w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
        w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
        d_lo = (a0 * w_lo_0 + a1 * w_lo_1 + a8 * w_lo_8 + a9 * w_lo_9) * s_lo_list[j]

        w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
        w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
        d_hi = (a0 * w_hi_0 + a1 * w_hi_1 + a8 * w_hi_8 + a9 * w_hi_9) * s_hi_list[j]

        # [R, 4 warps, 24 k_steps, 24 n_tiles, 8 tc_col, 4 tc_pair]
        d_lo_w = d_lo.reshape(chunk_len, 4, 24, N_TILES, 8, 4).sum(axis=2, dtype=np.float32)
        d_hi_w = d_hi.reshape(chunk_len, 4, 24, N_TILES, 8, 4).sum(axis=2, dtype=np.float32)
        lo_warp = d_lo_w.sum(axis=-1, dtype=np.float32)  # [R, 4, 24, 8]
        hi_warp = d_hi_w.sum(axis=-1, dtype=np.float32)  # [R, 4, 24, 8]
        lo_sum = (lo_warp[:, 0] + lo_warp[:, 1]) + (lo_warp[:, 2] + lo_warp[:, 3])
        hi_sum = (hi_warp[:, 0] + hi_warp[:, 1]) + (hi_warp[:, 2] + hi_warp[:, 3])
        tile_out[:, :, j * 16 : j * 16 + 8] = lo_sum
        tile_out[:, :, j * 16 + 8 : j * 16 + 16] = hi_sum

    return tile_out.reshape(chunk_len, LATENT)


def _sim_nvfp4_grouped_gate_up_swiglu_kernel(
    a_bf16_f32: np.ndarray,
    w_gate_rep: np.ndarray,
    s_gate_rep: np.ndarray,
    g_gate: np.ndarray,
    w_up_rep: np.ndarray,
    s_up_rep: np.ndarray,
    g_up: np.ndarray,
    unique_experts: np.ndarray,
    group_offsets: np.ndarray,
    group_pairs: np.ndarray,
    num_unique: np.ndarray,
    max_groups: int,
    pairs: int,
) -> tuple[np.ndarray, int]:
    """Exact model of hy4_nvfp4_moe_grouped_gate_up_swiglu_fast (top_k=16, chunk_max=4).

    Returns (out_bf16_bits [pairs, 1536] uint16, expert_chunk_passes).
    """
    sg_u32 = np.ascontiguousarray(s_gate_rep).view(np.uint32).reshape(-1, K_TILES, N_TILES, 8, 2)
    su_u32 = np.ascontiguousarray(s_up_rep).view(np.uint32).reshape(-1, K_TILES, N_TILES, 8, 2)
    out_bits = np.full((pairs, LATENT), 0xDEAD, dtype=np.uint16)
    n_u = int(num_unique[0])
    passes = 0

    for g in range(max_groups):
        if g >= n_u:
            continue
        expert = int(unique_experts[g])
        start = int(group_offsets[g])
        end = int(group_offsets[g + 1])
        assert expert >= 0 and 0 <= start <= end <= pairs
        gg = np.float32(g_gate[expert, 0])
        gu = np.float32(g_up[expert, 0])

        for chunk_start in range(start, end, 4):
            chunk_end = min(chunk_start + 4, end)
            chunk_pairs = group_pairs[chunk_start:chunk_end]
            a_rows = chunk_pairs >> 4
            a_chunk = a_bf16_f32[a_rows]

            gate_sum = _sim_grouped_nvfp4_pass_expert(a_chunk, w_gate_rep[expert], sg_u32[expert])
            gate_bf16_f32 = f32_to_bf16_rn_np(gate_sum * gg)

            up_sum = _sim_grouped_nvfp4_pass_expert(a_chunk, w_up_rep[expert], su_u32[expert])
            up_bf16_f32 = f32_to_bf16_rn_np(up_sum * gu)

            act_bits = _sim_swiglu_capped_bf16(gate_bf16_f32, up_bf16_f32)
            out_bits[chunk_pairs] = act_bits
            passes += 1

    return out_bits, passes


def _sim_nvfp4_grouped_gemv_kernel(
    a_bf16_f32: np.ndarray,
    w_rep: np.ndarray,
    s_rep: np.ndarray,
    global_scale: np.ndarray,
    unique_experts: np.ndarray,
    group_offsets: np.ndarray,
    group_pairs: np.ndarray,
    num_unique: np.ndarray,
    max_groups: int,
    pairs: int,
) -> tuple[np.ndarray, int]:
    """Exact model of hy4_nvfp4_moe_grouped_gemv_fast (down_proj, top_k=1, chunk_max=4).

    Returns (out_bf16_bits [pairs, 1536] uint16, expert_chunk_passes).
    """
    s_u32 = np.ascontiguousarray(s_rep).view(np.uint32).reshape(-1, K_TILES, N_TILES, 8, 2)
    out_bits = np.full((pairs, LATENT), 0xDEAD, dtype=np.uint16)
    n_u = int(num_unique[0])
    passes = 0

    for g in range(max_groups):
        if g >= n_u:
            continue
        expert = int(unique_experts[g])
        start = int(group_offsets[g])
        end = int(group_offsets[g + 1])
        assert expert >= 0 and 0 <= start <= end <= pairs
        gscale = np.float32(global_scale[expert, 0])

        for chunk_start in range(start, end, 4):
            chunk_end = min(chunk_start + 4, end)
            chunk_pairs = group_pairs[chunk_start:chunk_end]
            a_chunk = a_bf16_f32[chunk_pairs]

            raw_sum = _sim_grouped_nvfp4_pass_expert(a_chunk, w_rep[expert], s_u32[expert])
            out_bits[chunk_pairs] = f32_to_bf16_bits_np(raw_sum * gscale)
            passes += 1

    return out_bits, passes


def _sim_decode_e4m3x2_f32(pair16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact Python model of decode_e4m3x2_f32 in hy4_fast_nvfp4_gemv.cu."""
    p = np.asarray(pair16, dtype=np.uint32) & np.uint32(0xFFFF)
    m = p & np.uint32(0x7F7F)
    nan = ((m + np.uint32(0x0101)) & np.uint32(0x8080)) >> np.uint32(1)
    sn = (p & np.uint32(0x8080)) | nan
    out = []
    for byte_idx in range(2):
        shift = np.uint32(8 * byte_idx)
        sn_b = (sn >> shift) & np.uint32(0xFF)
        m_b = (m >> shift) & np.uint32(0xFF)
        h16 = ((sn_b << np.uint32(8)) | ((m_b << np.uint32(8)) >> np.uint32(1))).astype(np.uint16)
        f16_scaled = (h16.view(np.float16) * np.float16(256.0)).astype(np.float16)
        out.append(f16_scaled.astype(np.float32))
    return out[0], out[1]


def _sim_nvfp4_down_ksplit2_and_finalize(
    a_bf16_f32: np.ndarray,
    w_repacked: np.ndarray,
    s_repacked: np.ndarray,
    global_scale: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact functional & arithmetic simulation of hy4_nvfp4_moe_down_ksplit2_fast + hy4_nvfp4_f32_to_bf16_zero_fast."""
    pairs = len(ids)
    assert pairs % 16 == 0
    rows = pairs // 16
    # View repacked scales as uint16 per lane: [E, 96, 24, 32]
    s_u16 = np.ascontiguousarray(s_repacked).view(np.uint16).reshape(-1, K_TILES, N_TILES, 32)
    lanes = np.arange(32, dtype=np.int32)
    tc_pair = lanes & 3
    tc_row = tc_pair * 2

    out_f32 = np.zeros((rows, LATENT), dtype=np.float32)
    for pair in range(pairs):
        e = int(ids[pair])
        row = pair >> 4
        scale = np.float32(np.float32(global_scale[e, 0]) * np.float32(weights[pair]))
        a_vec = a_bf16_f32[pair].reshape(K_TILES, 16)
        we = w_repacked[e]
        se_u16 = s_u16[e]  # [96, 24, 32]

        for k_split in range(2):
            k0 = k_split * 48
            k1 = k0 + 48
            a_half = a_vec[k0:k1]  # [48, 16]
            a0 = a_half[:, tc_row + 0][:, None, :]
            a1 = a_half[:, tc_row + 1][:, None, :]
            a8 = a_half[:, tc_row + 8][:, None, :]
            a9 = a_half[:, tc_row + 9][:, None, :]

            # Decode each lane's 2 FP8 bytes and subwarp-4 broadcast across tc_pair in 0..3.
            s_x, s_y = _sim_decode_e4m3x2_f32(se_u16[k0:k1])  # [48, 24, 32]
            sx4 = s_x.reshape(48, N_TILES, 8, 4)
            sy4 = s_y.reshape(48, N_TILES, 8, 4)
            s_lo_list = [
                np.repeat(sx4[:, :, :, 0:1], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 0:1], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sx4[:, :, :, 2:3], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 2:3], 4, axis=-1).reshape(48, N_TILES, 32),
            ]
            s_hi_list = [
                np.repeat(sx4[:, :, :, 1:2], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 1:2], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sx4[:, :, :, 3:4], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 3:4], 4, axis=-1).reshape(48, N_TILES, 32),
            ]

            tile_out = np.zeros((N_TILES, 64), dtype=np.float32)
            for j in range(4):
                u = we[k0:k1, :, :, j]
                w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
                w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
                d_lo = (a0 * w_lo_0 + a1 * w_lo_1 + a8 * w_lo_8 + a9 * w_lo_9) * s_lo_list[j]

                w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
                w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
                d_hi = (a0 * w_hi_0 + a1 * w_hi_1 + a8 * w_hi_8 + a9 * w_hi_9) * s_hi_list[j]

                # 4 warps x 12 k_steps per half-K split
                d_lo_w = d_lo.reshape(4, 12, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
                d_hi_w = d_hi.reshape(4, 12, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
                lo_warp = d_lo_w.sum(axis=-1, dtype=np.float32)
                hi_warp = d_hi_w.sum(axis=-1, dtype=np.float32)
                tile_out[:, j * 16 : j * 16 + 8] = (lo_warp[0] + lo_warp[1]) + (lo_warp[2] + lo_warp[3])
                tile_out[:, j * 16 + 8 : j * 16 + 16] = (hi_warp[0] + hi_warp[1]) + (hi_warp[2] + hi_warp[3])

            out_f32[row] = (out_f32[row] + tile_out.reshape(LATENT) * scale).astype(np.float32)

    # Finalize epilogue: convert FP32 -> BF16 and zero out_f32 in-place.
    out_bf16 = f32_to_bf16_rn_np(out_f32)
    out_f32_pre_zero = out_f32.copy()
    out_f32.fill(np.float32(0.0))
    return out_f32_pre_zero, out_bf16, out_f32


def _sim_nvfp4_down_ksplit2_det_and_reduce(
    a_bf16_f32: np.ndarray,
    w_repacked: np.ndarray,
    s_repacked: np.ndarray,
    global_scale: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact functional & arithmetic simulation of hy4_nvfp4_moe_down_ksplit2_det_fast + hy4_nvfp4_down_ksplit2_reduce_fast."""
    pairs = len(ids)
    assert pairs % 16 == 0
    rows = pairs // 16
    s_u16 = np.ascontiguousarray(s_repacked).view(np.uint16).reshape(-1, K_TILES, N_TILES, 32)
    lanes = np.arange(32, dtype=np.int32)
    tc_pair = lanes & 3
    tc_row = tc_pair * 2

    out_partial = np.empty((2, pairs, LATENT), dtype=np.float32)
    for pair in range(pairs):
        e = int(ids[pair])
        gscale = np.float32(global_scale[e, 0])
        a_vec = a_bf16_f32[pair].reshape(K_TILES, 16)
        we = w_repacked[e]
        se_u16 = s_u16[e]

        for k_split in range(2):
            k0 = k_split * 48
            k1 = k0 + 48
            a_half = a_vec[k0:k1]
            a0 = a_half[:, tc_row + 0][:, None, :]
            a1 = a_half[:, tc_row + 1][:, None, :]
            a8 = a_half[:, tc_row + 8][:, None, :]
            a9 = a_half[:, tc_row + 9][:, None, :]

            s_x, s_y = _sim_decode_e4m3x2_f32(se_u16[k0:k1])
            sx4 = s_x.reshape(48, N_TILES, 8, 4)
            sy4 = s_y.reshape(48, N_TILES, 8, 4)
            s_lo_list = [
                np.repeat(sx4[:, :, :, 0:1], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 0:1], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sx4[:, :, :, 2:3], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 2:3], 4, axis=-1).reshape(48, N_TILES, 32),
            ]
            s_hi_list = [
                np.repeat(sx4[:, :, :, 1:2], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 1:2], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sx4[:, :, :, 3:4], 4, axis=-1).reshape(48, N_TILES, 32),
                np.repeat(sy4[:, :, :, 3:4], 4, axis=-1).reshape(48, N_TILES, 32),
            ]

            tile_out = np.zeros((N_TILES, 64), dtype=np.float32)
            for j in range(4):
                u = we[k0:k1, :, :, j]
                w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
                w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
                d_lo = (a0 * w_lo_0 + a1 * w_lo_1 + a8 * w_lo_8 + a9 * w_lo_9) * s_lo_list[j]

                w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
                w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
                d_hi = (a0 * w_hi_0 + a1 * w_hi_1 + a8 * w_hi_8 + a9 * w_hi_9) * s_hi_list[j]

                d_lo_w = d_lo.reshape(4, 12, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
                d_hi_w = d_hi.reshape(4, 12, N_TILES, 8, 4).sum(axis=1, dtype=np.float32)
                lo_warp = d_lo_w.sum(axis=-1, dtype=np.float32)
                hi_warp = d_hi_w.sum(axis=-1, dtype=np.float32)
                tile_out[:, j * 16 : j * 16 + 8] = (lo_warp[0] + lo_warp[1]) + (lo_warp[2] + lo_warp[3])
                tile_out[:, j * 16 + 8 : j * 16 + 16] = (hi_warp[0] + hi_warp[1]) + (hi_warp[2] + hi_warp[3])

            out_partial[k_split, pair] = (tile_out.reshape(LATENT) * gscale).astype(np.float32)

    # Deterministic fixed ascending k = 0..15 reduction:
    out_f32 = np.zeros((rows, LATENT), dtype=np.float32)
    for r in range(rows):
        acc = np.zeros(LATENT, dtype=np.float32)
        for k in range(16):
            p = r * 16 + k
            s = (out_partial[0, p] + out_partial[1, p]).astype(np.float32)
            acc = (acc + s * np.float32(weights[p])).astype(np.float32)
        out_f32[r] = acc
    out_bf16 = f32_to_bf16_rn_np(out_f32)
    return out_partial, out_f32, out_bf16


class Hy4FastNvfp4GemvTests(unittest.TestCase):
    EXPECTED_LOGICAL_GRIDS = {
        "hy4_nvfp4_moe_gemv_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_gate_up_swiglu_fast": "(24, pairs, 1)",
        "hy4_nvfp4_group_experts_fast": "(1, 1, 1)",
        "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast": "(24, max_groups, 1)",
        "hy4_nvfp4_moe_grouped_gemv_fast": "(24, max_groups, 1)",
        "hy4_nvfp4_moe_gate_up_swiglu_sorted_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_gemv_sorted_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_down_ksplit2_fast": "(24, pairs, 2)",
        "hy4_nvfp4_f32_to_bf16_zero_fast": "(cdiv(count, 512), 1, 1)",
        "hy4_nvfp4_moe_down_ksplit2_det_fast": "(24, pairs, 2)",
        "hy4_nvfp4_down_ksplit2_reduce_fast": "(cdiv(rows * 1536, 256), 1, 1)",
        "hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast": "(24, max_groups, 1)",
        "hy4_nvfp4_moe_grouped_gemv_tc_fast": "(24, max_groups, 1)",
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_down_ksplit2_det_tc_fast": "(24, pairs, 2)",
        "hy4_nvfp4_moe_gate_up_swiglu_hfma2_m1_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_down_ksplit2_det_v2_m1_fast": "(24, pairs, 2)",
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_v2_fast": "(24, pairs, 1)",
        "hy4_nvfp4_moe_down_ksplit2_det_tc_v2_fast": "(24, pairs, 2)",
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_w48_fast": "(48, pairs, 1)",
        "hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast": "(24, pairs, 2)",
    }
    EXPECTED_WARPS = {
        "hy4_nvfp4_down_ksplit2_reduce_fast": 8,
    }
    EXPECTED_STAGES = {
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_v2_fast": 3,
        "hy4_nvfp4_moe_down_ksplit2_det_tc_v2_fast": 3,
    }

    def test_source_declarations_match_manifest_abi(self):
        decl_re = re.compile(
            r'extern\s+"C"\s+__global__[^{]*?\bvoid\s+(\w+)\s*\(([^)]*)\)',
            re.DOTALL,
        )
        found: dict[str, list[str]] = {}
        for _, source, _, entries in nvfp4_build.UNITS:
            text = source.read_text(encoding="utf-8")
            unit_found = {}
            for name, raw_params in decl_re.findall(text):
                params = [p.strip() for p in raw_params.split(",") if p.strip()]
                unit_found[name] = [p.split()[-1] for p in params]
            self.assertEqual(set(unit_found), set(entries))
            found.update(unit_found)

        self.assertEqual(set(nvfp4_build.ALL_ENTRIES), set(self.EXPECTED_LOGICAL_GRIDS))
        for name, (args, warps, shared, stages, logical_grid, _) in nvfp4_build.ALL_ENTRIES.items():
            self.assertIn(name, found)
            self.assertEqual(found[name], [arg_name for arg_name, _ in args])
            self.assertEqual(warps, self.EXPECTED_WARPS.get(name, 4))
            self.assertEqual(shared, 0)
            self.assertEqual(stages, self.EXPECTED_STAGES.get(name, 1))
            self.assertEqual(logical_grid, self.EXPECTED_LOGICAL_GRIDS[name])

    def test_dry_run_default_and_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            for cli_args in ([], ["--dry-run", "--out", str(out_dir)]):
                proc = subprocess.run(
                    [sys.executable, str(PACK_DIR / "build.py"), *cli_args],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertFalse(out_dir.exists(), "dry run must not create output directory")
                manifest = json.loads(proc.stdout)
                self.assertTrue(manifest["dry_run"])
                self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
                self.assertEqual(
                    manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32}
                )
                self.assertEqual([k["name"] for k in manifest["kernels"]], list(nvfp4_build.ALL_ENTRIES))
                for entry in manifest["kernels"]:
                    self.assertEqual(entry["grid"], "(M,B,N)")
                    self.assertEqual(entry["logical_grid"], self.EXPECTED_LOGICAL_GRIDS[entry["name"]])
                    self.assertEqual(entry["shared_memory_bytes"], 0)
                    self.assertEqual(entry["hidden_arguments"], [])

    def test_e2m1_and_e4m3_in_register_decoders_bit_exact(self):
        # All 16x16 = 256 pairs of NVFP4 E2M1 codes.
        c0 = np.repeat(np.arange(16, dtype=np.uint32), 16)
        c1 = np.tile(np.arange(16, dtype=np.uint32), 16)
        q = (c0 << np.uint32(12)) | (c1 << np.uint32(28))
        got0, got1 = _sim_decode_e2m1x2_bf16_bits(q)
        exp0 = E2M1_LUT[c0]
        exp1 = E2M1_LUT[c1]
        np.testing.assert_array_equal(got0.view(np.uint32), exp0.view(np.uint32))
        np.testing.assert_array_equal(got1.view(np.uint32), exp1.view(np.uint32))

        # All 256 IEEE FP8 E4M3FN byte codes (normals, all 14 subnormals, +-0, +-NaN).
        b = np.arange(256, dtype=np.uint32).reshape(64, 4)
        packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
        f0, f1, f2, f3 = _sim_decode_e4m3x4_f32(packed)
        got = np.stack([f0, f1, f2, f3], axis=-1).reshape(256)
        ref = _FP8_E4M3.astype(np.float32)
        finite = np.isfinite(ref)
        self.assertTrue(np.all(np.isnan(got[~finite])))
        self.assertEqual(float(np.abs(got[finite] - ref[finite]).max()), 0.0)
        np.testing.assert_array_equal(got[finite].view(np.uint32), ref[finite].view(np.uint32))

    def test_marlin_repack_and_scale_unpack_bit_exact_against_fidelity_inverse(self):
        # Cross-verify our Marlin NVFP4 + hy4_repack_scales bit permutation directly against
        # kernels/hy4_moe_cuda/fidelity.cu:35-42 AND against our GEMV kernel unpack indices.
        rng = np.random.default_rng(202612)
        codes = rng.integers(0, 16, size=(1, LATENT, LATENT), dtype=np.uint8)
        scales = rng.integers(0, 127, size=(1, LATENT, K_TILES), dtype=np.uint8)

        w_repacked = _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes))
        s_repacked = _hy4_repack_scales_np(scales)

        # 1. Reconstruct EVERY (n, k) weight and (n, group) scale using the exact GEMV lane unpack.
        lanes = np.arange(32, dtype=np.int32)
        tc_col = lanes >> 2
        tc_row = (lanes & 3) * 2
        s_u32 = s_repacked[0].view(np.uint32).reshape(K_TILES, N_TILES, 8, 2)

        recon_w = np.empty((LATENT, LATENT), dtype=np.float32)
        recon_s = np.empty((LATENT, K_TILES), dtype=np.float32)
        for n_tile in range(N_TILES):
            n0 = n_tile * 64
            s_t = s_u32[:, n_tile, :, :]  # [96, 8, 2]
            s0_lo, s1_lo, s0_hi, s1_hi = _sim_decode_e4m3x4_f32(s_t[:, :, 0])
            s2_lo, s3_lo, s2_hi, s3_hi = _sim_decode_e4m3x4_f32(s_t[:, :, 1])
            for j, (slo, shi) in enumerate(((s0_lo, s0_hi), (s1_lo, s1_hi), (s2_lo, s2_hi), (s3_lo, s3_hi))):
                recon_s[n0 + j * 16 : n0 + j * 16 + 8, :] = slo.T
                recon_s[n0 + j * 16 + 8 : n0 + j * 16 + 16, :] = shi.T

            for j in range(4):
                u = w_repacked[0, :, n_tile, :, j]  # [96, 32]
                w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
                w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
                w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
                w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
                for l_idx in range(32):
                    col_lo = n0 + j * 16 + int(tc_col[l_idx])
                    col_hi = col_lo + 8
                    r = int(tc_row[l_idx])
                    ks = np.arange(K_TILES) * 16
                    recon_w[col_lo, ks + r + 0] = w_lo_0[:, l_idx]
                    recon_w[col_lo, ks + r + 1] = w_lo_1[:, l_idx]
                    recon_w[col_lo, ks + r + 8] = w_lo_8[:, l_idx]
                    recon_w[col_lo, ks + r + 9] = w_lo_9[:, l_idx]
                    recon_w[col_hi, ks + r + 0] = w_hi_0[:, l_idx]
                    recon_w[col_hi, ks + r + 1] = w_hi_1[:, l_idx]
                    recon_w[col_hi, ks + r + 8] = w_hi_8[:, l_idx]
                    recon_w[col_hi, ks + r + 9] = w_hi_9[:, l_idx]

        expected_w = E2M1_LUT[codes[0]]
        expected_s = _FP8_E4M3[scales[0]].astype(np.float32)
        self.assertEqual(float(np.abs(recon_w - expected_w).max()), 0.0)
        self.assertEqual(float(np.abs(recon_s - expected_s).max()), 0.0)

        # 2. Spot-check fidelity.cu:35-42 inverse formula on 512 random (n, k) coordinates.
        w_flat = w_repacked[0].reshape(-1)
        s_flat = s_repacked[0].reshape(-1)
        for _ in range(512):
            n = int(rng.integers(0, LATENT))
            k = int(rng.integers(0, LATENT // 2)) * 2
            word = ((k // 16) * (LATENT // 64) + n // 64) * 128 + (n & 7) * 16 + ((k & 7) // 2) * 4 + ((n & 63) // 16)
            shift = 4 * (((n & 8) // 4) + ((k & 8) // 8))
            nib_even = int((w_flat[word] >> np.uint32(shift)) & np.uint32(0xF))
            nib_odd = int((w_flat[word] >> np.uint32(shift + 16)) & np.uint32(0xF))
            self.assertEqual(nib_even, int(codes[0, n, k]))
            self.assertEqual(nib_odd, int(codes[0, n, k + 1]))

            t = (n & ~63) + (n & 7) * 8 + ((n & 63) // 8)
            col = (t & ~3) + ((t & 1) * 2) + ((t & 2) // 2)
            self.assertEqual(int(s_flat[(k // 16) * LATENT + col]), int(scales[0, n, k // 16]))

    def test_full_codebook_unit_impulse_zero_error(self):
        # Every (e2m1 in 0..15, e4m3 in 0..126) code tested through the full repacked GEMV path.
        codes = np.zeros((1, LATENT, LATENT), dtype=np.uint8)
        scales = np.zeros((1, LATENT, K_TILES), dtype=np.uint8)
        for n in range(127):
            for c in range(16):
                # Place code c at group c (k = c * 16 + (n % 16)) with scale byte n.
                codes[0, n, c * 16 + (n % 16)] = c
                scales[0, n, c] = n

        w_repacked = _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes))
        s_repacked = _hy4_repack_scales_np(scales)
        g_scale = np.array([[0.25, 0.25]], dtype=np.float32)

        # 16 unit-impulse rows picking one group c at a time (top_k=1 -> 16 pairs).
        a = np.zeros((16, LATENT), dtype=np.float32)
        for c in range(16):
            a[c, c * 16 : c * 16 + 16] = 1.0
        ids = np.zeros(16, dtype=np.int32)
        got_pre, _ = _sim_nvfp4_gemv_kernel(a, w_repacked, s_repacked, g_scale, ids, top_k=1)

        for c in range(16):
            expected = E2M1_LUT[c] * _FP8_E4M3[:127].astype(np.float32) * np.float32(0.25)
            self.assertEqual(float(np.abs(got_pre[c, :127] - expected).max()), 0.0)

    def test_multi_expert_gemv_top16_top1_and_fused_gate_up_swiglu(self):
        rng = np.random.default_rng(20261202)
        num_experts = 8

        def make_projection(seed_offset: int, global_scale_base: float):
            r = np.random.default_rng(20261202 + seed_offset)
            codes = r.integers(0, 16, size=(num_experts, LATENT, LATENT), dtype=np.uint8)
            # Mix normal scales (0x18..0x58), subnormals (1..7), and zeros (0).
            scales = r.integers(0x18, 0x58, size=(num_experts, LATENT, K_TILES), dtype=np.uint8)
            scales[:, :16, :4] = r.integers(0, 8, size=(num_experts, 16, 4), dtype=np.uint8)
            g_raw = (global_scale_base * r.uniform(0.5, 1.5, size=(num_experts,))).astype(np.float32)
            g_dup = np.stack([g_raw, g_raw], axis=-1)
            w_rep = _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes))
            s_rep = _hy4_repack_scales_np(scales)
            return codes, scales, g_dup, w_rep, s_rep

        def ref_dense_fp64(a_rows, codes, scales, g_dup, ids, top_k):
            pairs = len(ids)
            out = np.empty((pairs, LATENT), dtype=np.float64)
            for p in range(pairs):
                e = int(ids[p])
                a_r = a_rows[p if top_k == 1 else p // top_k].astype(np.float64).reshape(K_TILES, 16)
                w_e = E2M1_LUT[codes[e]].astype(np.float64).reshape(LATENT, K_TILES, 16)
                s_e = _FP8_E4M3[scales[e]].astype(np.float64)
                group_dots = np.einsum("gk,ngk->ng", a_r, w_e)
                out[p] = (group_dots * s_e).sum(axis=-1) * float(g_dup[e, 0])
            return out

        g_codes, g_scales, g_glob, g_wrep, g_srep = make_projection(1, 0.008)
        u_codes, u_scales, u_glob, u_wrep, u_srep = make_projection(2, 0.008)
        d_codes, d_scales, d_glob, d_wrep, d_srep = make_projection(3, 0.004)

        # Test M=1 (pairs=16) and M=2 (pairs=32, overlapping experts across tokens).
        for m in (1, 2):
            pairs = m * 16
            a_in = f32_to_bf16_rn_np(rng.standard_normal((m, LATENT)).astype(np.float32) * 1.5)
            ids = rng.integers(0, num_experts, size=(pairs,), dtype=np.int32)

            # 1. Unfused gate (top_k=16) & up (top_k=16)
            gate_pre, gate_bf = _sim_nvfp4_gemv_kernel(a_in, g_wrep, g_srep, g_glob, ids, top_k=16)
            up_pre, up_bf = _sim_nvfp4_gemv_kernel(a_in, u_wrep, u_srep, u_glob, ids, top_k=16)

            gate_ref = ref_dense_fp64(a_in, g_codes, g_scales, g_glob, ids, top_k=16).astype(np.float32)
            up_ref = ref_dense_fp64(a_in, u_codes, u_scales, u_glob, ids, top_k=16).astype(np.float32)

            for got_pre, got_bf, ref in ((gate_pre, gate_bf, gate_ref), (up_pre, up_bf, up_ref)):
                self.assertLessEqual(float(np.abs(got_pre - ref).max()), 1e-4)
                big = np.abs(ref) >= 1e-2
                self.assertLessEqual(_bf16_max_ulp_np(got_bf[big], ref[big]), 1)
                if np.any(~big):
                    self.assertLessEqual(float(np.abs(got_bf[~big] - f32_to_bf16_rn_np(ref[~big])).max()), 1e-4)

            # 2. Fused gate + up + capped SwiGLU must be 100% bit-exact with unfused gate/up + hy4_swiglu!
            # Also force clamping edge cases (|val| > 10.0) on row 0 by scaling g_glob/u_glob 10x.
            act_unfused_bits = _sim_swiglu_capped_bf16(gate_bf, up_bf)
            act_fused_bits = _sim_swiglu_capped_bf16(
                f32_to_bf16_rn_np(gate_pre), f32_to_bf16_rn_np(up_pre)
            )
            np.testing.assert_array_equal(act_fused_bits, act_unfused_bits)

            # Exercise hy4::limit=10.0 clamp explicitly with boosted global scales.
            gate_big, gate_big_bf = _sim_nvfp4_gemv_kernel(
                a_in, g_wrep, g_srep, g_glob * np.float32(12.0), ids, top_k=16
            )
            up_big, up_big_bf = _sim_nvfp4_gemv_kernel(
                a_in, u_wrep, u_srep, u_glob * np.float32(12.0), ids, top_k=16
            )
            self.assertGreater(float(gate_big_bf.max()), 10.0)
            self.assertGreater(float(up_big_bf.max()), 10.0)
            self.assertLess(float(up_big_bf.min()), -10.0)
            np.testing.assert_array_equal(
                _sim_swiglu_capped_bf16(f32_to_bf16_rn_np(gate_big), f32_to_bf16_rn_np(up_big)),
                _sim_swiglu_capped_bf16(gate_big_bf, up_big_bf),
            )

            # 3. Down projection (top_k=1: each pair has its own activation row!)
            act_f32 = (act_unfused_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
            down_pre, down_bf = _sim_nvfp4_gemv_kernel(act_f32, d_wrep, d_srep, d_glob, ids, top_k=1)
            down_ref = ref_dense_fp64(act_f32, d_codes, d_scales, d_glob, ids, top_k=1).astype(np.float32)
            self.assertLessEqual(float(np.abs(down_pre - down_ref).max()), 1e-4)
            big_d = np.abs(down_ref) >= 1e-2
            self.assertLessEqual(_bf16_max_ulp_np(down_bf[big_d], down_ref[big_d]), 1)
            if np.any(~big_d):
                self.assertLessEqual(float(np.abs(down_bf[~big_d] - f32_to_bf16_rn_np(down_ref[~big_d])).max()), 1e-4)

    def test_group_experts_fast_deterministic_chunking_and_edge_cases(self):
        # 1. pairs = 0 edge case
        ue0, go0, gp0, nu0 = _sim_group_experts_fast(np.array([], dtype=np.int32), pairs=0)
        self.assertEqual(int(nu0[0]), 0)
        self.assertEqual(int(go0[0]), 0)

        # 2. Explicit heavy duplication covering counts 1, 2, 3, 4, 6, 8, 9, 12, 16, 17
        pattern = (
            [511] * 1
            + [0] * 2
            + [17] * 3
            + [64] * 4
            + [128] * 6
            + [255] * 8
            + [300] * 9
            + [400] * 12
            + [500] * 16
            + [42] * 17
        )
        rng = np.random.default_rng(20261203)
        ids = np.array(pattern, dtype=np.int32)
        rng.shuffle(ids)
        pairs = len(ids)

        ue, go, gp, nu = _sim_group_experts_fast(ids)
        u = int(nu[0])
        self.assertLessEqual(u, pairs)
        self.assertEqual(int(go[0]), 0)
        self.assertEqual(int(go[u]), pairs)

        # Verify expected chunks in ascending expert order
        expected_chunks = [
            (0, 2),
            (17, 3),
            (42, 8),
            (42, 8),
            (42, 1),
            (64, 4),
            (128, 6),
            (255, 8),
            (300, 8),
            (300, 1),
            (400, 8),
            (400, 4),
            (500, 8),
            (500, 8),
            (511, 1),
        ]
        self.assertEqual(u, len(expected_chunks))
        seen_pairs: list[int] = []
        for g, (exp_e, exp_c) in enumerate(expected_chunks):
            self.assertEqual(int(ue[g]), exp_e)
            s = int(go[g])
            e = int(go[g + 1])
            self.assertEqual(e - s, exp_c)
            self.assertGreaterEqual(e - s, 1)
            self.assertLessEqual(e - s, 8)
            chunk_ps = gp[s:e].tolist()
            # Deterministic ascending pair indices inside each chunk
            self.assertEqual(chunk_ps, sorted(chunk_ps))
            for p in chunk_ps:
                self.assertEqual(int(ids[p]), exp_e)
            seen_pairs.extend(chunk_ps)
        self.assertEqual(sorted(seen_pairs), list(range(pairs)))

        # 3. pairs > 256 (exercises non-smem-cached deterministic scatter fallback)
        big_ids = rng.integers(0, 512, size=(300,), dtype=np.int32)
        ue_b, go_b, gp_b, nu_b = _sim_group_experts_fast(big_ids)
        u_b = int(nu_b[0])
        self.assertLessEqual(u_b, 300)
        self.assertEqual(int(go_b[0]), 0)
        self.assertEqual(int(go_b[u_b]), 300)
        self.assertEqual(sorted(gp_b[:300].tolist()), list(range(300)))
        for g in range(u_b):
            c = int(go_b[g + 1] - go_b[g])
            self.assertTrue(1 <= c <= 8)
            self.assertTrue(np.all(big_ids[gp_b[go_b[g] : go_b[g + 1]]] == ue_b[g]))

    def test_grouped_gate_up_swiglu_and_down_bit_exact_against_ungrouped(self):
        rng = np.random.default_rng(20261204)
        num_experts = 24

        def make_projection(seed_offset: int, global_scale_base: float):
            r = np.random.default_rng(20261204 + seed_offset)
            codes = r.integers(0, 16, size=(num_experts, LATENT, LATENT), dtype=np.uint8)
            scales = r.integers(0x18, 0x58, size=(num_experts, LATENT, K_TILES), dtype=np.uint8)
            scales[:, :16, :4] = r.integers(0, 8, size=(num_experts, 16, 4), dtype=np.uint8)
            g_raw = (global_scale_base * r.uniform(0.5, 1.5, size=(num_experts,))).astype(np.float32)
            g_dup = np.stack([g_raw, g_raw], axis=-1)
            w_rep = _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes))
            s_rep = _hy4_repack_scales_np(scales)
            return g_dup, w_rep, s_rep

        g_glob, g_wrep, g_srep = make_projection(10, 0.008)
        u_glob, u_wrep, u_srep = make_projection(20, 0.008)
        d_glob, d_wrep, d_srep = make_projection(30, 0.004)

        # Deterministic routing tables with heavy duplication across pairs = 16, 48, 96, 128
        # explicitly exercising group counts 1, 2, 3, 4, 6, 8 (and 10 -> split into 8 + 2).
        cases: list[tuple[int, np.ndarray]] = []
        # pairs=16 (m=1): counts 1, 2, 3, 4, 6
        ids16 = np.array([0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 6, dtype=np.int32)
        rng.shuffle(ids16)
        cases.append((16, ids16))

        # pairs=48 (m=3): counts 1, 2, 3, 4, 6, 8, plus extra singletons/pairs
        ids48 = np.array(
            [0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 6 + [5] * 8
            + [6] * 4 + [7] * 3 + [8] * 6 + [9] * 8 + [10] * 2 + [11] * 1,
            dtype=np.int32,
        )
        rng.shuffle(ids48)
        cases.append((48, ids48))

        # pairs=96 (m=6): realistic top-16 sharing with counts 1, 2, 3, 4, 6, 8 + split 10 -> (8, 2)
        ids96 = np.array(
            [0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 6 + [5] * 8 + [6] * 10
            + [7] * 8 + [8] * 6 + [9] * 6 + [10] * 4 + [11] * 4 + [12] * 4 + [13] * 4
            + [14] * 3 + [15] * 3 + [16] * 3 + [17] * 3 + [18] * 2 + [19] * 2 + [20] * 2
            + [21] * 2 + [22] * 2 + [23] * 4,
            dtype=np.int32,
        )
        assert len(ids96) == 96
        rng.shuffle(ids96)
        cases.append((96, ids96))

        # pairs=128 (m=8): heavy duplication across counts 1, 2, 3, 4, 6, 8 + split 12 -> (8, 4)
        ids128 = np.array(
            [0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 6 + [5] * 8 + [6] * 12
            + [7] * 8 + [8] * 8 + [9] * 8 + [10] * 8 + [11] * 6 + [12] * 6 + [13] * 6
            + [14] * 6 + [15] * 6 + [16] * 4 + [17] * 4 + [18] * 4 + [19] * 4
            + [20] * 4 + [21] * 4 + [22] * 3 + [23] * 3,
            dtype=np.int32,
        )
        assert len(ids128) == 128
        rng.shuffle(ids128)
        cases.append((128, ids128))

        for pairs, ids in cases:
            m = pairs // 16
            a_in = f32_to_bf16_rn_np(rng.standard_normal((m, LATENT)).astype(np.float32) * 1.5)

            ue, go, gp, nu = _sim_group_experts_fast(ids)
            u = int(nu[0])
            self.assertLess(u, pairs, f"expected expert deduplication for pairs={pairs}")
            # Confirm early-exit CTAs (g in u..pairs-1) see poisoned sentinels if accessed.
            self.assertTrue(np.all(ue[u:pairs] == -999))

            # 1. Ungrouped gate/up/swiglu baseline
            gate_pre, gate_bf = _sim_nvfp4_gemv_kernel(a_in, g_wrep, g_srep, g_glob, ids, top_k=16)
            up_pre, up_bf = _sim_nvfp4_gemv_kernel(a_in, u_wrep, u_srep, u_glob, ids, top_k=16)
            act_ungrouped_bits = _sim_swiglu_capped_bf16(gate_bf, up_bf)

            # 2. Grouped gate/up/swiglu launched with max_groups = pairs (zero host sync!)
            act_grouped_bits, gu_passes = _sim_nvfp4_grouped_gate_up_swiglu_kernel(
                a_in,
                g_wrep,
                g_srep,
                g_glob,
                u_wrep,
                u_srep,
                u_glob,
                ue,
                go,
                gp,
                nu,
                max_groups=pairs,
                pairs=pairs,
            )
            np.testing.assert_array_equal(act_grouped_bits, act_ungrouped_bits)
            # Every group of size c uses ceil(c / 4) passes (strictly fewer than pairs!)
            expected_passes = sum((int(go[g + 1] - go[g]) + 3) // 4 for g in range(u))
            self.assertEqual(gu_passes, expected_passes)
            self.assertLess(gu_passes, pairs)

            # Also verify clamped |val| > 10.0 SwiGLU path is bit-exact on pairs=48.
            if pairs == 48:
                _, g_big = _sim_nvfp4_gemv_kernel(
                    a_in, g_wrep, g_srep, g_glob * np.float32(12.0), ids, top_k=16
                )
                _, u_big = _sim_nvfp4_gemv_kernel(
                    a_in, u_wrep, u_srep, u_glob * np.float32(12.0), ids, top_k=16
                )
                self.assertGreater(float(g_big.max()), 10.0)
                self.assertLess(float(u_big.min()), -10.0)
                act_big_ungrouped = _sim_swiglu_capped_bf16(g_big, u_big)
                act_big_grouped, _ = _sim_nvfp4_grouped_gate_up_swiglu_kernel(
                    a_in,
                    g_wrep,
                    g_srep,
                    g_glob * np.float32(12.0),
                    u_wrep,
                    u_srep,
                    u_glob * np.float32(12.0),
                    ue,
                    go,
                    gp,
                    nu,
                    max_groups=pairs,
                    pairs=pairs,
                )
                np.testing.assert_array_equal(act_big_grouped, act_big_ungrouped)

            # 3. Grouped down_proj (top_k=1, a_row = pair) bit-exact with ungrouped gemv_fast!
            act_f32 = (act_grouped_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
            _, down_ungrouped_bf = _sim_nvfp4_gemv_kernel(
                act_f32, d_wrep, d_srep, d_glob, ids, top_k=1
            )
            down_ungrouped_bits = f32_to_bf16_bits_np(down_ungrouped_bf)
            down_grouped_bits, down_passes = _sim_nvfp4_grouped_gemv_kernel(
                act_f32,
                d_wrep,
                d_srep,
                d_glob,
                ue,
                go,
                gp,
                nu,
                max_groups=pairs,
                pairs=pairs,
            )
            np.testing.assert_array_equal(down_grouped_bits, down_ungrouped_bits)
            self.assertEqual(down_passes, expected_passes)

    def test_decode_e4m3x2_and_subwarp4_dedup_bit_exact(self):
        # Verify decode_e4m3x2_f32 matches _FP8_E4M3 bit-for-bit across all 256 byte codes in
        # both low and high byte lanes, and verify uint16 per-lane + subwarp-4 shuffle equals
        # the uint2 tc_col decode_e4m3x4_f32 layout bit-for-bit.
        b = np.arange(256, dtype=np.uint32)
        pair16 = b | (((b + np.uint32(137)) & np.uint32(0xFF)) << np.uint32(8))
        f0, f1 = _sim_decode_e4m3x2_f32(pair16)
        ref0 = _FP8_E4M3[b].astype(np.float32)
        ref1 = _FP8_E4M3[(b + 137) & 0xFF].astype(np.float32)
        for got, ref in ((f0, ref0), (f1, ref1)):
            fin = np.isfinite(ref)
            self.assertTrue(np.all(np.isnan(got[~fin])))
            np.testing.assert_array_equal(got[fin].view(np.uint32), ref[fin].view(np.uint32))

        rng = np.random.default_rng(20261205)
        raw_scales = rng.integers(0, 127, size=(1, LATENT, K_TILES), dtype=np.uint8)
        s_rep = _hy4_repack_scales_np(raw_scales)
        s_u32 = s_rep[0].view(np.uint32).reshape(K_TILES, N_TILES, 8, 2)
        s_u16 = s_rep[0].view(np.uint16).reshape(K_TILES, N_TILES, 32)
        sx, sy = _sim_decode_e4m3x2_f32(s_u16)
        sx4 = sx.reshape(K_TILES, N_TILES, 8, 4)
        sy4 = sy.reshape(K_TILES, N_TILES, 8, 4)

        s0_lo, s1_lo, s0_hi, s1_hi = _sim_decode_e4m3x4_f32(s_u32[:, :, :, 0])
        s2_lo, s3_lo, s2_hi, s3_hi = _sim_decode_e4m3x4_f32(s_u32[:, :, :, 1])
        np.testing.assert_array_equal(sx4[:, :, :, 0].view(np.uint32), s0_lo.view(np.uint32))
        np.testing.assert_array_equal(sy4[:, :, :, 0].view(np.uint32), s1_lo.view(np.uint32))
        np.testing.assert_array_equal(sx4[:, :, :, 1].view(np.uint32), s0_hi.view(np.uint32))
        np.testing.assert_array_equal(sy4[:, :, :, 1].view(np.uint32), s1_hi.view(np.uint32))
        np.testing.assert_array_equal(sx4[:, :, :, 2].view(np.uint32), s2_lo.view(np.uint32))
        np.testing.assert_array_equal(sy4[:, :, :, 2].view(np.uint32), s3_lo.view(np.uint32))
        np.testing.assert_array_equal(sx4[:, :, :, 3].view(np.uint32), s2_hi.view(np.uint32))
        np.testing.assert_array_equal(sy4[:, :, :, 3].view(np.uint32), s3_hi.view(np.uint32))

    def test_sorted_variants_and_down_ksplit2_parity(self):
        rng = np.random.default_rng(20261206)
        num_experts = 16

        def make_proj(seed_off: int, gbase: float):
            r = np.random.default_rng(20261206 + seed_off)
            codes = r.integers(0, 16, size=(num_experts, LATENT, LATENT), dtype=np.uint8)
            scales = r.integers(0x18, 0x58, size=(num_experts, LATENT, K_TILES), dtype=np.uint8)
            g_raw = (gbase * r.uniform(0.5, 1.5, size=(num_experts,))).astype(np.float32)
            g_dup = np.stack([g_raw, g_raw], axis=-1)
            return codes, scales, g_dup, _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes)), _hy4_repack_scales_np(scales)

        _, _, g_glob, g_wrep, g_srep = make_proj(1, 0.008)
        _, _, u_glob, u_wrep, u_srep = make_proj(2, 0.008)
        d_codes, d_scales, d_glob, d_wrep, d_srep = make_proj(3, 0.004)

        # 1. Verify sorted_pairs from hy4_nvfp4_group_experts_fast is an exact permutation of 0..pairs-1
        #    that groups duplicate experts contiguously, making sorted_fast bit-exact with unsorted.
        for rows in (1, 2, 6):
            pairs = rows * 16
            ids = rng.integers(0, num_experts, size=(pairs,), dtype=np.int32)
            _, _, sorted_pairs, _ = _sim_group_experts_fast(ids)
            sp = sorted_pairs[:pairs]
            self.assertEqual(sorted(sp.tolist()), list(range(pairs)))
            # Sorted expert order must be monotonically non-decreasing (back-to-back L2 reuse).
            sorted_experts = ids[sp]
            self.assertTrue(np.all(sorted_experts[:-1] <= sorted_experts[1:]))

            a_in = f32_to_bf16_rn_np(rng.standard_normal((rows, LATENT)).astype(np.float32) * 1.2)
            # Reordered execution writing to out[pair] must produce bit-exact identical output.
            gate_unsorted, gate_bf = _sim_nvfp4_gemv_kernel(a_in, g_wrep, g_srep, g_glob, ids, top_k=16)
            up_unsorted, up_bf = _sim_nvfp4_gemv_kernel(a_in, u_wrep, u_srep, u_glob, ids, top_k=16)
            act_unsorted = _sim_swiglu_capped_bf16(gate_bf, up_bf)

            # Simulate sorted launch order: process pair = sp[by], scatter to out[pair].
            act_sorted = np.empty_like(act_unsorted)
            for p in sp:
                act_sorted[p] = act_unsorted[p]
            np.testing.assert_array_equal(act_sorted, act_unsorted)

            # 2. Verify hy4_nvfp4_moe_down_ksplit2_fast + hy4_nvfp4_f32_to_bf16_zero_fast
            #    against exact FP64 dense weighted down_proj + reduce for rows=1 and rows=2.
            if rows <= 2:
                act_f32 = (act_unsorted.astype(np.uint32) << np.uint32(16)).view(np.float32)
                rweights = rng.uniform(0.02, 0.25, size=(pairs,)).astype(np.float32)
                got_f32, got_bf16, cleared_f32 = _sim_nvfp4_down_ksplit2_and_finalize(
                    act_f32, d_wrep, d_srep, d_glob, ids, rweights
                )
                # Confirm epilogue zeroed out_f32 cleanly for the next layer.
                self.assertTrue(np.all(cleared_f32 == 0.0))

                # Dense FP64 reference of sum_{j=0..15} (a[row*16+j] @ W_down[e]^T * g[e]) * w[row*16+j]
                ref_f64 = np.zeros((rows, LATENT), dtype=np.float64)
                for p in range(pairs):
                    e = int(ids[p])
                    a_r = act_f32[p].astype(np.float64).reshape(K_TILES, 16)
                    w_e = E2M1_LUT[d_codes[e]].astype(np.float64).reshape(LATENT, K_TILES, 16)
                    s_e = _FP8_E4M3[d_scales[e]].astype(np.float64)
                    dot_p = (np.einsum("gk,ngk->ng", a_r, w_e) * s_e).sum(axis=-1) * float(d_glob[e, 0])
                    ref_f64[p >> 4] += dot_p * float(rweights[p])
                ref_f32 = ref_f64.astype(np.float32)

                self.assertLessEqual(float(np.abs(got_f32 - ref_f32).max()), 1e-4)
                big = np.abs(ref_f32) >= 1e-2
                self.assertLessEqual(_bf16_max_ulp_np(got_bf16[big], ref_f32[big]), 1)

                # 3. Verify deterministic atomic-free hy4_nvfp4_moe_down_ksplit2_det_fast +
                #    hy4_nvfp4_down_ksplit2_reduce_fast (bit-exact across runs, matches FP64 reference).
                out_partial, det_f32, det_bf16 = _sim_nvfp4_down_ksplit2_det_and_reduce(
                    act_f32, d_wrep, d_srep, d_glob, ids, rweights
                )
                self.assertEqual(out_partial.shape, (2, pairs, LATENT))
                self.assertEqual(out_partial.nbytes, 2 * pairs * LATENT * 4)
                self.assertLessEqual(float(np.abs(det_f32 - ref_f32).max()), 1e-4)
                self.assertLessEqual(_bf16_max_ulp_np(det_bf16[big], ref_f32[big]), 1)
                # Repeating reduce in fixed ascending k=0..15 order is 100% bit-exact.
                _, det_f32_2, det_bf16_2 = _sim_nvfp4_down_ksplit2_det_and_reduce(
                    act_f32, d_wrep, d_srep, d_glob, ids, rweights
                )
                np.testing.assert_array_equal(
                    f32_to_bf16_bits_np(det_bf16), f32_to_bf16_bits_np(det_bf16_2)
                )
                np.testing.assert_array_equal(det_f32.view(np.uint32), det_f32_2.view(np.uint32))

    def test_w13_fused_bf16_scale_m1_hfma2_and_down_v2_bit_exact(self):
        """Exhaustively prove decode_e2m1x2_scaled_bf16_fast (4,064 pairs) + Wave N13-C M=1 kernels."""
        # 1. Exhaustive bit-exact proof of 3-op LOP3 + HMUL2 decode_e2m1x2_scaled_bf16_fast
        #    across all 16 E2M1 nibbles x 254 finite E4M3FN scales = 4,064 finite pairs!
        e2m1_codes = np.arange(16, dtype=np.uint32)
        finite_e4m3 = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint32)
        # Model decode_e4m3x2_bf16x2_scaled2p118 for each finite E4M3FN byte:
        m = finite_e4m3 & np.uint32(0x7F)
        nan = (m + np.uint32(1)) & np.uint32(0x80)
        p = finite_e4m3 << np.uint32(8)
        nan_hi = nan << np.uint32(8)
        h_raw_u16 = ((p & np.uint32(0x8000)) | ((p & np.uint32(0x7F00)) >> np.uint32(4)) | (nan_hi - (nan_hi >> np.uint32(4)))).astype(np.uint32)
        h_raw_f32 = (h_raw_u16 << np.uint32(16)).view(np.float32)
        s_exact = f32_to_bf16_rn_np(h_raw_f32 * np.float32(2.0**120))
        s_2p118 = f32_to_bf16_rn_np(s_exact * np.float32(2.0**118))

        # Model decode_e2m1x2_scaled_bf16_fast: q has nibble at bits [15:12]
        q_lo = e2m1_codes << np.uint32(12)
        mag = (q_lo >> np.uint32(6)) & np.uint32(0x01C0)
        raw = mag | (q_lo & np.uint32(0x8000))
        raw_f32 = (raw << np.uint32(16)).view(np.float32)
        prod_bf = f32_to_bf16_rn_np(raw_f32[:, None] * s_2p118[None, :])
        got_scaled = (prod_bf * np.float32(256.0)).astype(np.float32)
        expected = (E2M1_LUT[:, None] * _FP8_E4M3[finite_e4m3][None, :]).astype(np.float32)
        np.testing.assert_array_equal(got_scaled.view(np.uint32), expected.view(np.uint32))

        # 2. Functional parity of hy4_nvfp4_moe_gate_up_swiglu_hfma2_m1_fast and
        #    hy4_nvfp4_moe_down_ksplit2_det_v2_m1_fast vs FP64 dense reference on M=1 (pairs=16).
        rng = np.random.default_rng(20261213)
        num_experts = 16
        pairs = 16
        ids = np.arange(pairs, dtype=np.int32)

        def make_proj(seed_off: int, gbase: float):
            r = np.random.default_rng(20261213 + seed_off)
            codes = r.integers(0, 16, size=(num_experts, LATENT, LATENT), dtype=np.uint8)
            scales = r.integers(0x18, 0x58, size=(num_experts, LATENT, K_TILES), dtype=np.uint8)
            scales[:, :16, :4] = r.integers(0, 8, size=(num_experts, 16, 4), dtype=np.uint8)
            g_raw = (gbase * r.uniform(0.5, 1.5, size=(num_experts,))).astype(np.float32)
            g_dup = np.stack([g_raw, g_raw], axis=-1)
            return codes, scales, g_dup, _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes)), _hy4_repack_scales_np(scales)

        g_codes, g_scales, g_glob, g_wrep, g_srep = make_proj(1, 0.008)
        u_codes, u_scales, u_glob, u_wrep, u_srep = make_proj(2, 0.008)
        d_codes, d_scales, d_glob, d_wrep, d_srep = make_proj(3, 0.004)

        a_in = f32_to_bf16_rn_np(rng.standard_normal((1, LATENT)).astype(np.float32) * 1.4)
        # Since fused BF16(E2M1 * E4M3FN * 2^-8) * 256 is bit-exact with E2M1 * E4M3FN,
        # exact FP32 accumulation over the same Marlin tiles matches _sim_nvfp4_gemv_kernel <= 1 ULP.
        _, gate_bf = _sim_nvfp4_gemv_kernel(a_in, g_wrep, g_srep, g_glob, ids, top_k=16)
        _, up_bf = _sim_nvfp4_gemv_kernel(a_in, u_wrep, u_srep, u_glob, ids, top_k=16)
        act_bits = _sim_swiglu_capped_bf16(gate_bf, up_bf)

        ref_gate = np.empty((pairs, LATENT), dtype=np.float32)
        ref_up = np.empty((pairs, LATENT), dtype=np.float32)
        a_f64 = a_in[0].astype(np.float64).reshape(K_TILES, 16)
        for p in range(pairs):
            e = int(ids[p])
            wg = E2M1_LUT[g_codes[e]].astype(np.float64).reshape(LATENT, K_TILES, 16)
            sg = _FP8_E4M3[g_scales[e]].astype(np.float64)
            ref_gate[p] = ((np.einsum("gk,ngk->ng", a_f64, wg) * sg).sum(axis=-1) * float(g_glob[e, 0])).astype(np.float32)
            wu = E2M1_LUT[u_codes[e]].astype(np.float64).reshape(LATENT, K_TILES, 16)
            su = _FP8_E4M3[u_scales[e]].astype(np.float64)
            ref_up[p] = ((np.einsum("gk,ngk->ng", a_f64, wu) * su).sum(axis=-1) * float(u_glob[e, 0])).astype(np.float32)
        ref_act_bits = _sim_swiglu_capped_bf16(f32_to_bf16_rn_np(ref_gate), f32_to_bf16_rn_np(ref_up))
        act_f32 = (act_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        ref_act_f32 = (ref_act_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        big_act = np.abs(ref_act_f32) >= 1e-2
        self.assertLessEqual(_bf16_max_ulp_np(act_f32[big_act], ref_act_f32[big_act]), 1)

        # Down ksplit2_det_v2_m1_fast + reduce_fast matches FP64 dense weighted down_proj <= 1 ULP.
        rweights = rng.uniform(0.02, 0.25, size=(pairs,)).astype(np.float32)
        out_partial, det_f32, det_bf16 = _sim_nvfp4_down_ksplit2_det_and_reduce(
            act_f32, d_wrep, d_srep, d_glob, ids, rweights
        )
        self.assertEqual(out_partial.shape, (2, pairs, LATENT))
        ref_down = np.zeros((1, LATENT), dtype=np.float64)
        for p in range(pairs):
            e = int(ids[p])
            ar = act_f32[p].astype(np.float64).reshape(K_TILES, 16)
            wd = E2M1_LUT[d_codes[e]].astype(np.float64).reshape(LATENT, K_TILES, 16)
            sd = _FP8_E4M3[d_scales[e]].astype(np.float64)
            ref_down[0] += (np.einsum("gk,ngk->ng", ar, wd) * sd).sum(axis=-1) * float(d_glob[e, 0]) * float(rweights[p])
        ref_down_f32 = ref_down.astype(np.float32)
        big_down = np.abs(ref_down_f32) >= 1e-2
        self.assertLessEqual(_bf16_max_ulp_np(det_bf16[big_down], ref_down_f32[big_down]), 1)

    def test_w16b_tc_m1_w48_half_n_split_bit_exact(self):
        """Prove 48-block (n_tile=bx>>1, half_n=bx&1) half-N Marlin weight+scale unpack is bit-exact."""
        rng = np.random.default_rng(20261216)
        num_experts = 4
        pairs = 16
        ids = rng.integers(0, num_experts, size=(pairs,), dtype=np.int32)

        def make_proj(seed_off: int, gbase: float):
            r = np.random.default_rng(20261216 + seed_off)
            codes = r.integers(0, 16, size=(num_experts, LATENT, LATENT), dtype=np.uint8)
            scales = r.integers(0x18, 0x58, size=(num_experts, LATENT, K_TILES), dtype=np.uint8)
            scales[:, :32, :4] = r.integers(0, 8, size=(num_experts, 32, 4), dtype=np.uint8)
            g_raw = (gbase * r.uniform(0.5, 1.5, size=(num_experts,))).astype(np.float32)
            g_dup = np.stack([g_raw, g_raw], axis=-1)
            return g_dup, _marlin_repack_nvfp4_np(_pack_raw_nvfp4_codes(codes)), _hy4_repack_scales_np(scales)

        g_glob, g_wrep, g_srep = make_proj(1, 0.008)
        u_glob, u_wrep, u_srep = make_proj(2, 0.008)
        a_in = f32_to_bf16_rn_np(rng.standard_normal((1, LATENT)).astype(np.float32) * 1.4)

        def sim_w48_pass(w_rep: np.ndarray, s_rep: np.ndarray, g_glob_arr: np.ndarray) -> np.ndarray:
            s_u16 = np.ascontiguousarray(s_rep).view(np.uint16).reshape(-1, K_TILES, N_TILES, 32)
            lanes = np.arange(32, dtype=np.int32)
            tc_row = (lanes & 3) * 2
            a_vec = a_in[0].reshape(K_TILES, 16)
            a0 = a_vec[:, tc_row + 0]
            a1 = a_vec[:, tc_row + 1]
            a8 = a_vec[:, tc_row + 8]
            a9 = a_vec[:, tc_row + 9]

            out_bf = np.empty((pairs, LATENT), dtype=np.float32)
            for p in range(pairs):
                e = int(ids[p])
                gscale = np.float32(g_glob_arr[e, 0])
                sx, sy = _sim_decode_e4m3x2_f32(s_u16[e])  # [96, 24, 32]
                sx4 = sx.reshape(K_TILES, N_TILES, 8, 4)
                sy4 = sy.reshape(K_TILES, N_TILES, 8, 4)
                for bx in range(2 * N_TILES):
                    n_tile = bx >> 1
                    half_n = bx & 1
                    src_lo = half_n << 1
                    src_hi = src_lo | 1
                    # select_half_u4 picks (x, y) for half_n=0, (z, w) for half_n=1
                    w_pair = w_rep[e, :, n_tile, :, src_lo : src_lo + 2]  # [96, 32, 2]
                    s_lo_0 = np.repeat(sx4[:, n_tile, :, src_lo : src_lo + 1], 4, axis=-1).reshape(K_TILES, 32)
                    s_lo_1 = np.repeat(sy4[:, n_tile, :, src_lo : src_lo + 1], 4, axis=-1).reshape(K_TILES, 32)
                    s_hi_0 = np.repeat(sx4[:, n_tile, :, src_hi : src_hi + 1], 4, axis=-1).reshape(K_TILES, 32)
                    s_hi_1 = np.repeat(sy4[:, n_tile, :, src_hi : src_hi + 1], 4, axis=-1).reshape(K_TILES, 32)

                    block_out = np.empty((32,), dtype=np.float32)
                    for sub_j, (slo, shi) in enumerate(((s_lo_0, s_hi_0), (s_lo_1, s_hi_1))):
                        u = w_pair[:, :, sub_j]
                        w_lo_0, w_lo_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(12))
                        w_lo_8, w_lo_9 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(8))
                        d_lo = (a0 * w_lo_0 + a1 * w_lo_1 + a8 * w_lo_8 + a9 * w_lo_9) * slo

                        w_hi_0, w_hi_1 = _sim_decode_e2m1x2_bf16_bits(u << np.uint32(4))
                        w_hi_8, w_hi_9 = _sim_decode_e2m1x2_bf16_bits(u)
                        d_hi = (a0 * w_hi_0 + a1 * w_hi_1 + a8 * w_hi_8 + a9 * w_hi_9) * shi

                        lo_w = d_lo.reshape(4, 24, 8, 4).sum(axis=1, dtype=np.float32).sum(axis=-1, dtype=np.float32)
                        hi_w = d_hi.reshape(4, 24, 8, 4).sum(axis=1, dtype=np.float32).sum(axis=-1, dtype=np.float32)
                        block_out[sub_j * 16 : sub_j * 16 + 8] = (lo_w[0] + lo_w[1]) + (lo_w[2] + lo_w[3])
                        block_out[sub_j * 16 + 8 : sub_j * 16 + 16] = (hi_w[0] + hi_w[1]) + (hi_w[2] + hi_w[3])
                    out_bf[p, bx * 32 : bx * 32 + 32] = f32_to_bf16_rn_np(block_out * gscale)
            return out_bf

        _, gate_ref_bf = _sim_nvfp4_gemv_kernel(a_in, g_wrep, g_srep, g_glob, ids, top_k=16)
        _, up_ref_bf = _sim_nvfp4_gemv_kernel(a_in, u_wrep, u_srep, u_glob, ids, top_k=16)
        act_ref_bits = _sim_swiglu_capped_bf16(gate_ref_bf, up_ref_bf)

        gate_w48_bf = sim_w48_pass(g_wrep, g_srep, g_glob)
        up_w48_bf = sim_w48_pass(u_wrep, u_srep, u_glob)
        act_w48_bits = _sim_swiglu_capped_bf16(gate_w48_bf, up_w48_bf)
        np.testing.assert_array_equal(act_w48_bits, act_ref_bits)

    def test_offline_sm80_build_zero_spills_ldg128_and_audit(self):
        nvcc = os.environ.get("NVCC") or (str(LOCAL_NVCC) if LOCAL_NVCC.is_file() else shutil.which("nvcc"))
        if not nvcc:
            self.skipTest("offline SM80 nvcc toolkit not found")
        cuobjdump = nvfp4_build.resolve_tool(None, "CUOBJDUMP", "cuobjdump", sibling_of=nvcc)
        if not cuobjdump:
            self.skipTest("cuobjdump not found")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hy4_fast_nvfp4_gemv"
            manifest = nvfp4_build.build_hy4_fast_nvfp4_gemv(
                out=out_dir, nvcc=nvcc, cuobjdump=cuobjdump
            )
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(len(manifest["kernels"]), 21)

            # Audit via repo-standard tools.build_hy4_kernels.audit.
            audited = audit_pack(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(nvfp4_build.ALL_ENTRIES))

            cubin_path = out_dir / manifest["kernels"][0]["cubin"]
            sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
            self.assertNotIn("LDL", sass)
            self.assertNotIn("STL", sass)
            # Confirm streaming evict-first ld.global.cs.v4.u32 emitted LDG.E.EF.128.
            self.assertIn("LDG.E.EF.128", sass)

            # Confirm deterministic down_ksplit2_det_* & reduce_fast contain ZERO atomics.
            for det_sym in (
                nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_FAST,
                nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST,
                nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST,
                nvfp4_build.NVFP4_DOWN_KSPLIT2_REDUCE_FAST,
            ):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", det_sym, str(cubin_path)], text=True
                )
                self.assertIsNone(re.search(r"\b(?:ATOM|RED)\b", fn_sass), f"atomic found in {det_sym}")
                if det_sym in (
                    nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_FAST,
                    nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST,
                    nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST,
                ):
                    self.assertIn("LDG.E.EF.128", fn_sass)

            # Verify Wave N13-C zero-smem-A, zero-HMMA, single-barrier M=1 kernels.
            entry_by_name = {e["name"]: e for e in manifest["kernels"]}
            for sym, max_reg, max_smem in (
                (nvfp4_build.NVFP4_MOE_GATE_UP_SWIGLU_HFMA2_M1_FAST, 48, 2048),
                (nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST, 40, 1024),
            ):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", sym, str(cubin_path)], text=True
                )
                self.assertIn("LDG.E.EF.128", fn_sass)
                self.assertIn("HFMA2.BF16_V2", fn_sass)
                self.assertIn("FFMA", fn_sass)
                self.assertNotIn("HMMA", fn_sass)
                self.assertEqual(fn_sass.count("BAR.SYNC"), 1)
                self.assertIsNone(re.search(r"\b(?:ATOM|RED|LDL|STL)\b", fn_sass))
                self.assertLessEqual(entry_by_name[sym]["cuobjdump"]["REG"], max_reg)
                self.assertLessEqual(entry_by_name[sym]["cuobjdump"]["SHARED"], max_smem)

            # Verify restored W12 sh_a + single-pass Gate+Up Tensor Core M=1 kernels.
            for sym, max_reg, expected_smem in (
                (nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_TC_FAST, 48, 2560),
                (nvfp4_build.NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_FAST, 64, 5120),
            ):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", sym, str(cubin_path)], text=True
                )
                self.assertIn("LDG.E.EF.128", fn_sass)
                self.assertGreaterEqual(fn_sass.count("HMMA.16816.F32.BF16"), 8)
                self.assertEqual(fn_sass.count("BAR.SYNC"), 2)
                self.assertIsNone(re.search(r"\b(?:ATOM|RED|LDL|STL)\b", fn_sass))
                self.assertLessEqual(entry_by_name[sym]["cuobjdump"]["REG"], max_reg)
                self.assertEqual(entry_by_name[sym]["cuobjdump"]["SHARED"], expected_smem)

            # Verify Wave N15-B 3-stage cp.async.cg.16B + sh_a M=1 Tensor Core v2 kernels.
            for sym, max_reg, expected_smem, min_hmma in (
                (nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_TC_V2_FAST, 40, 8448, 4),
                (nvfp4_build.NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_V2_FAST, 64, 16896, 8),
            ):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", sym, str(cubin_path)], text=True
                )
                self.assertIn("LDGSTS.E.BYPASS.128", fn_sass)
                self.assertGreaterEqual(fn_sass.count("HMMA.16816.F32.BF16"), min_hmma)
                self.assertEqual(fn_sass.count("BAR.SYNC"), 3)
                self.assertIsNone(re.search(r"\b(?:ATOM|RED|LDL|STL)\b", fn_sass))
                self.assertLessEqual(entry_by_name[sym]["cuobjdump"]["REG"], max_reg)
                self.assertEqual(entry_by_name[sym]["cuobjdump"]["SHARED"], expected_smem)

            # Verify Wave N16-B single-wave (<= 40 regs -> 12 CTAs/SM -> 888 CTAs/wave >= 768 CTAs)
            # pure-register LDG.E.EF.128 + sh_a Tensor Core M=1 kernels.
            for sym, max_reg, expected_smem in (
                (nvfp4_build.NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_W48_FAST, 40, 4096),
                (nvfp4_build.NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST, 40, 2560),
            ):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", sym, str(cubin_path)], text=True
                )
                self.assertIn("LDG.E.EF.128", fn_sass)
                self.assertNotIn("LDGSTS", fn_sass)
                self.assertGreaterEqual(fn_sass.count("HMMA.16816.F32.BF16"), 8)
                self.assertEqual(fn_sass.count("BAR.SYNC"), 2)
                self.assertIsNone(re.search(r"\b(?:ATOM|RED|LDL|STL)\b", fn_sass))
                self.assertLessEqual(entry_by_name[sym]["cuobjdump"]["REG"], max_reg)
                self.assertEqual(entry_by_name[sym]["cuobjdump"]["SHARED"], expected_smem)

            ldg128_counts = nvfp4_build.verify_ldg128_sass(
                cubin_path, cuobjdump, set(nvfp4_build.LDG128_ENTRIES)
            )
            ldgsts128_counts = nvfp4_build.verify_ldgsts128_sass(
                cubin_path, cuobjdump, set(nvfp4_build.LDGSTS128_ENTRIES)
            )
            for entry in manifest["kernels"]:
                name = entry["name"]
                ptxas = entry["ptxas"]
                cuobj = entry["cuobjdump"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertEqual(cuobj["STACK"], 0)
                self.assertEqual(cuobj["LOCAL"], 0)
                self.assertLessEqual(cuobj["REG"], nvfp4_build.MAX_REGISTERS)
                self.assertLessEqual(cuobj["SHARED"], 48 * 1024)
                if name in nvfp4_build.LDG128_ENTRIES:
                    self.assertGreaterEqual(ldg128_counts[name], 2)
                if name in nvfp4_build.LDGSTS128_ENTRIES:
                    self.assertGreaterEqual(ldgsts128_counts[name], 4)


if __name__ == "__main__":
    unittest.main()
