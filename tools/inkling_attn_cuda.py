#!/usr/bin/env python3
"""Build the raw SM80 CUDA Inkling-2 & DSpark attention kernel pack (Unit I5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "inkling_attn_cuda"

QKV_PREP_SOURCE = SOURCE_DIR / "inkling_qkv_prep.cu"
REL_ATTN_SOURCE = SOURCE_DIR / "inkling_rel_attn.cu"
DSPARK_ATTN_SOURCE = SOURCE_DIR / "dspark_attn.cu"

QKV_PREP_CUBIN = "inkling_qkv_prep.cubin"
REL_ATTN_CUBIN = "inkling_rel_attn.cubin"
DSPARK_ATTN_CUBIN = "dspark_attn.cubin"

CUBIN_SOURCES: tuple[tuple[str, Path], ...] = (
    (QKV_PREP_CUBIN, QKV_PREP_SOURCE),
    (REL_ATTN_CUBIN, REL_ATTN_SOURCE),
    (DSPARK_ATTN_CUBIN, DSPARK_ATTN_SOURCE),
)

# Fixed Inkling-2-Mini & DSpark attention geometry.
HEADS = 24
KV_HEADS = 8
GQA = HEADS // KV_HEADS  # 3
HEAD_DIM = 128
D_REL = 16
QRSG_WIDTHS = (HEADS * HEAD_DIM, HEADS * D_REL, HEADS, HEADS * HEAD_DIM)
PACKED_QRSG_DIM = sum(QRSG_WIDTHS)
PACKED_QKV_PREP_GROUPS = 13
REL_EXTENT = 1024
SLIDING_WINDOW = 1024
DSPARK_BLOCK_LEN = 8
BN = 32
BM_Q = 5
BM20_Q = 20
SWA_BM20_FAST_KERNEL = "inkling_swa_prefill_bm20_split_fast_cuda"
GLOBAL_BM20_FAST_KERNEL = "inkling_global_prefill_bm20_fast_cuda"
BM20_FAST_DYNAMIC_SMEM_BYTES = 54_512
BM80_Q = 80
BM80_DYNAMIC_SMEM_BYTES = 92_800
NUM_WARPS = 4
MAX_STATIC_SMEM_BYTES = 48 * 1024
DEFAULT_SM_COUNT = 74
MAX_SPLITS = 32

QK_L2_CLIP_THRESHOLD = 22.627416997969522
REL_L2_CLIP_THRESHOLD = 8.0
LOG_SCALING_N_FLOOR = 8192
LOG_SCALING_ALPHA = 0.1
RMS_NORM_EPS = 1e-6
DSPARK_ROPE_THETA = 1_000_000.0

# Static shared memory budgets (bytes) derived from each kernel's __shared__ declarations.
STATIC_SMEM_BUDGETS: dict[str, int] = {
    "inkling_qkv_prep_cuda": 0,
    "inkling_qkv_prep_packed_cuda": 0,
    "inkling_rel_logits_cuda": 64,
    "inkling_swa_attn_cuda": 19_440,
    "inkling_swa_attn_split_cuda": 20_720,
    "inkling_global_attn_split_cuda": 19_440,
    "inkling_global_attn_merge_cuda": 0,
    "inkling_global_attn_merge_fast_cuda": 0,
    "inkling_swa_prefill_bm5_cuda": 26_592,
    "inkling_swa_prefill_bm5_split_cuda": 27_872,
    "inkling_global_prefill_bm5_cuda": 26_592,
    "inkling_swa_prefill_bm20_cuda": 37_104,
    "inkling_swa_prefill_bm20_split_cuda": 43_008,
    "inkling_swa_prefill_bm20_tc_cuda": 38_912,
    "inkling_swa_prefill_bm20_tc_split_cuda": 38_912,
    "inkling_global_prefill_bm20_cuda": 38_128,
    "inkling_global_prefill_bm20_weighted_cuda": 38_912,
    SWA_BM20_FAST_KERNEL: 43_248,
    GLOBAL_BM20_FAST_KERNEL: 0,
    "inkling_global_prefill_bm80_cuda": 0,
    "dspark_ctx_kv_rope_cache_cuda": 0,
    "dspark_bidir_block_attn_cuda": 23_936,
}

QKV_PREP_ARGUMENTS: list[tuple[str, str]] = [
    ("q_in_ptr", "*bf16"),
    ("r_in_ptr", "*bf16"),
    ("k_in_ptr", "*bf16"),
    ("v_in_ptr", "*bf16"),
    ("q_scale_ptr", "*bf16"),
    ("rel_scale_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("q_out_ptr", "*bf16"),
    ("r_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("is_sliding", "i32"),
    ("log_scaling_n_floor", "i32"),
    ("log_scaling_alpha", "fp32"),
    ("qk_clip_thresh", "fp32"),
    ("rel_clip_thresh", "fp32"),
    ("rms_norm_eps", "fp32"),
    ("use_value_norm", "i32"),
]

REL_LOGITS_ARGUMENTS: list[tuple[str, str]] = [
    ("r_ptr", "*bf16"),
    ("rel_proj_ptr", "*bf16"),
    ("rel_logits_ptr", "*bf16"),
    ("rel_extent", "i32"),
]

QKV_PREP_PACKED_ARGUMENTS: list[tuple[str, str]] = [
    ("packed_qrsg_ptr", "*bf16"),
    ("k_in_ptr", "*bf16"),
    ("v_in_ptr", "*bf16"),
    ("q_scale_ptr", "*bf16"),
    ("rel_scale_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("q_out_ptr", "*bf16"),
    ("r_out_ptr", "*bf16"),
    ("sink_out_ptr", "*bf16"),
    ("gate_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("M", "i32"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("is_sliding", "i32"),
    ("log_scaling_n_floor", "i32"),
    ("log_scaling_alpha", "fp32"),
    ("qk_clip_thresh", "fp32"),
    ("rel_clip_thresh", "fp32"),
    ("rms_norm_eps", "fp32"),
    ("use_value_norm", "i32"),
]

SWA_ATTN_ARGUMENTS: list[tuple[str, str]] = [
    ("q_ptr", "*bf16"),
    ("r_ptr", "*bf16"),
    ("rel_proj_ptr", "*bf16"),
    ("sink_logits_ptr", "*bf16"),
    ("gate_attn_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("out_ptr", "*bf16"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("rel_extent", "i32"),
    ("scale", "fp32"),
]

GLOBAL_SPLIT_ARGUMENTS: list[tuple[str, str]] = [
    ("q_ptr", "*bf16"),
    ("r_ptr", "*bf16"),
    ("rel_proj_ptr", "*bf16"),
    ("sink_logits_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("partial_o_ptr", "*fp32"),
    ("partial_m_ptr", "*fp32"),
    ("partial_l_ptr", "*fp32"),
    ("kv_cache_slot_stride", "i32"),
    ("rel_extent", "i32"),
    ("num_splits", "i32"),
    ("scale", "fp32"),
]

GLOBAL_MERGE_ARGUMENTS: list[tuple[str, str]] = [
    ("partial_o_ptr", "*fp32"),
    ("partial_m_ptr", "*fp32"),
    ("partial_l_ptr", "*fp32"),
    ("gate_attn_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("num_splits", "i32"),
]

SWA_PREFILL_BM5_ARGUMENTS: list[tuple[str, str]] = [
    ("q_ptr", "*bf16"),
    ("r_ptr", "*bf16"),
    ("rel_proj_ptr", "*bf16"),
    ("sink_logits_ptr", "*bf16"),
    ("gate_attn_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("group_starts_ptr", "*i32"),
    ("group_lens_ptr", "*i32"),
    ("out_ptr", "*bf16"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("rel_extent", "i32"),
    ("scale", "fp32"),
]

GLOBAL_PREFILL_BM5_ARGUMENTS: list[tuple[str, str]] = [
    ("q_ptr", "*bf16"),
    ("r_ptr", "*bf16"),
    ("rel_proj_ptr", "*bf16"),
    ("sink_logits_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("group_starts_ptr", "*i32"),
    ("group_lens_ptr", "*i32"),
    ("partial_o_ptr", "*fp32"),
    ("partial_m_ptr", "*fp32"),
    ("partial_l_ptr", "*fp32"),
    ("kv_cache_slot_stride", "i32"),
    ("rel_extent", "i32"),
    ("num_splits", "i32"),
    ("scale", "fp32"),
]

DSPARK_CTX_KV_ARGUMENTS: list[tuple[str, str]] = [
    ("k_ctx_in_ptr", "*bf16"),
    ("v_ctx_in_ptr", "*bf16"),
    ("k_norm_ctx_w_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("positions_ptr", "*i32"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("is_sliding", "i32"),
    ("rope_theta", "fp32"),
    ("rms_norm_eps", "fp32"),
]

DSPARK_BIDIR_ATTN_ARGUMENTS: list[tuple[str, str]] = [
    ("q_in_ptr", "*bf16"),
    ("block_k_in_ptr", "*bf16"),
    ("block_v_in_ptr", "*bf16"),
    ("q_norm_w_ptr", "*bf16"),
    ("k_norm_w_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("slot_ids_ptr", "*i32"),
    ("ctx_kv_lens_ptr", "*i32"),
    ("out_ptr", "*bf16"),
    ("kv_cache_slot_stride", "i32"),
    ("sliding_window_size", "i32"),
    ("is_sliding", "i32"),
    ("block_len", "i32"),
    ("rope_theta", "fp32"),
    ("rms_norm_eps", "fp32"),
    ("scale", "fp32"),
]

# (name, cubin, arguments, num_warps, num_stages, shared_memory_bytes, grid, constexprs)
KERNEL_CONFIGS: list[
    tuple[str, str, list[tuple[str, str]], int, int, int, str, dict[str, int]]
] = [
    (
        "inkling_qkv_prep_cuda",
        QKV_PREP_CUBIN,
        QKV_PREP_ARGUMENTS,
        NUM_WARPS,
        1,
        0,
        "(M, 10, 1)",
        {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "D": HEAD_DIM,
            "D_REL": D_REL,
            "SLIDING_WINDOW": SLIDING_WINDOW,
            "SWA_RING_USES_SLOT_STRIDE": 1,
        },
    ),
    (
        "inkling_qkv_prep_packed_cuda",
        QKV_PREP_CUBIN,
        QKV_PREP_PACKED_ARGUMENTS,
        NUM_WARPS,
        1,
        0,
        f"(M, {PACKED_QKV_PREP_GROUPS}, 1)",
        {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "D": HEAD_DIM,
            "D_REL": D_REL,
            "PACKED_QRSG_DIM": PACKED_QRSG_DIM,
            "SLIDING_WINDOW": SLIDING_WINDOW,
            "SWA_RING_USES_SLOT_STRIDE": 1,
        },
    ),
    (
        "inkling_rel_logits_cuda",
        QKV_PREP_CUBIN,
        REL_LOGITS_ARGUMENTS,
        NUM_WARPS,
        1,
        0,
        "(M, 24, 8)",
        {
            "HEADS": HEADS,
            "D_REL": D_REL,
            "REL_EXTENT": REL_EXTENT,
        },
    ),
    (
        "inkling_swa_attn_cuda",
        REL_ATTN_CUBIN,
        SWA_ATTN_ARGUMENTS,
        NUM_WARPS,
        2,
        0,
        "(M, 8, 1)",
        {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "GQA": GQA,
            "D": HEAD_DIM,
            "D_REL": D_REL,
            "REL_EXTENT": REL_EXTENT,
            "SLIDING_WINDOW": SLIDING_WINDOW,
            "SWA_RING_USES_SLOT_STRIDE": 1,
            "BN": BN,
        },
    ),
    (
        "inkling_global_attn_split_cuda",
        REL_ATTN_CUBIN,
        GLOBAL_SPLIT_ARGUMENTS,
        NUM_WARPS,
        2,
        0,
        "(M, N, 8)",
        {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "GQA": GQA,
            "D": HEAD_DIM,
            "D_REL": D_REL,
            "REL_EXTENT": REL_EXTENT,
            "BN": BN,
        },
    ),
    *[
        (name, REL_ATTN_CUBIN, GLOBAL_MERGE_ARGUMENTS, NUM_WARPS, 1, 0,
         "(M, 6, 1)", {"HEADS": HEADS, "D": HEAD_DIM})
        for name in ("inkling_global_attn_merge_cuda", "inkling_global_attn_merge_fast_cuda")
    ],
    *[
        (
            f"inkling_{kind}_prefill_bm{group_size}_cuda", REL_ATTN_CUBIN, arguments,
            NUM_WARPS, 2, 0, grid,
            {
                "HEADS": HEADS, "KV_HEADS": KV_HEADS, "GQA": GQA, "D": HEAD_DIM,
                "D_REL": D_REL, "REL_EXTENT": REL_EXTENT, "BN": BN, "BM_Q": group_size,
                **window,
            },
        )
        for group_size in (BM_Q, BM20_Q)
        for kind, arguments, grid, window in (
            ("swa", SWA_PREFILL_BM5_ARGUMENTS, "(M, 8, 1)",
             {"SLIDING_WINDOW": SLIDING_WINDOW, "SWA_RING_USES_SLOT_STRIDE": 1}),
            ("global", GLOBAL_PREFILL_BM5_ARGUMENTS, "(M, N, 8)", {}),
        )
    ],
    (
        "inkling_swa_prefill_bm20_tc_cuda", REL_ATTN_CUBIN, SWA_PREFILL_BM5_ARGUMENTS,
        NUM_WARPS, 2, 0, "(M, 8, 1)",
        {
            "HEADS": HEADS, "KV_HEADS": KV_HEADS, "GQA": GQA, "D": HEAD_DIM,
            "D_REL": D_REL, "REL_EXTENT": REL_EXTENT, "BN": BN, "BM_Q": BM20_Q,
            "SLIDING_WINDOW": SLIDING_WINDOW, "SWA_RING_USES_SLOT_STRIDE": 1,
        },
    ),
    *[
        (
            name, REL_ATTN_CUBIN, GLOBAL_PREFILL_BM5_ARGUMENTS,
            NUM_WARPS, 2, shared, "(M, N, 8)",
            {
                "HEADS": HEADS, "KV_HEADS": KV_HEADS, "GQA": GQA, "D": HEAD_DIM,
                "D_REL": D_REL, "REL_EXTENT": REL_EXTENT, "BN": BN, "BM_Q": BM20_Q,
            },
        )
        for name, shared in (
            ("inkling_global_prefill_bm20_weighted_cuda", 0),
            (GLOBAL_BM20_FAST_KERNEL, BM20_FAST_DYNAMIC_SMEM_BYTES),
        )
    ],
    (
        "inkling_global_prefill_bm80_cuda", REL_ATTN_CUBIN, GLOBAL_PREFILL_BM5_ARGUMENTS,
        8, 2, BM80_DYNAMIC_SMEM_BYTES, "(M, N, 8)",
        {
            "HEADS": HEADS, "KV_HEADS": KV_HEADS, "GQA": GQA, "D": HEAD_DIM,
            "D_REL": D_REL, "REL_EXTENT": REL_EXTENT, "BN": BN, "BM_Q": BM80_Q,
        },
    ),
    *[
        (
            name, REL_ATTN_CUBIN,
            [*args[:-3], ("sliding_window_size", "i32"), *args[-3:]],
            NUM_WARPS, 2, 0, "(M, N, 8)",
            {
                "HEADS": HEADS, "KV_HEADS": KV_HEADS, "GQA": GQA, "D": HEAD_DIM,
                "D_REL": D_REL, "REL_EXTENT": REL_EXTENT, "BN": BN,
                "SLIDING_WINDOW": SLIDING_WINDOW, "SWA_RING_USES_SLOT_STRIDE": 1,
                **extra,
            },
        )
        for name, args, extra in (
            ("inkling_swa_attn_split_cuda", GLOBAL_SPLIT_ARGUMENTS, {}),
            ("inkling_swa_prefill_bm5_split_cuda", GLOBAL_PREFILL_BM5_ARGUMENTS, {"BM_Q": BM_Q}),
            ("inkling_swa_prefill_bm20_split_cuda", GLOBAL_PREFILL_BM5_ARGUMENTS, {"BM_Q": BM20_Q}),
            ("inkling_swa_prefill_bm20_tc_split_cuda", GLOBAL_PREFILL_BM5_ARGUMENTS, {"BM_Q": BM20_Q}),
            (SWA_BM20_FAST_KERNEL, GLOBAL_PREFILL_BM5_ARGUMENTS, {"BM_Q": BM20_Q}),
        )
    ],
    (
        "dspark_ctx_kv_rope_cache_cuda",
        DSPARK_ATTN_CUBIN,
        DSPARK_CTX_KV_ARGUMENTS,
        NUM_WARPS,
        1,
        0,
        "(M, 2, 1)",
        {
            "KV_HEADS": KV_HEADS,
            "D": HEAD_DIM,
            "SLIDING_WINDOW": SLIDING_WINDOW,
        },
    ),
    (
        "dspark_bidir_block_attn_cuda",
        DSPARK_ATTN_CUBIN,
        DSPARK_BIDIR_ATTN_ARGUMENTS,
        NUM_WARPS,
        2,
        0,
        "(B, 2, 8)",
        {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "GQA": GQA,
            "D": HEAD_DIM,
            "MAX_BLOCK_LEN": DSPARK_BLOCK_LEN,
            "SLIDING_WINDOW": SLIDING_WINDOW,
            "BN": BN,
        },
    ),
]

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_PROPS = re.compile(r"Function properties for ([^\s:]+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem\[(\d+)\]")


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def global_attn_splits(
    tokens: int,
    max_position: int,
    sm_count: int = DEFAULT_SM_COUNT,
) -> int:
    """Choose wave-balanced Split-K count for `inkling_global_attn_split_cuda`."""
    tokens = max(1, int(tokens))
    sm_count = max(1, int(sm_count))
    attended = max(1, int(max_position) + 1)
    tiles = (attended + BN - 1) // BN
    if tiles <= 4:
        return 1
    base = tokens * KV_HEADS
    min_tiles_per_split = 4 if base < sm_count else 8
    max_s = max(1, min(MAX_SPLITS, tiles // min_tiles_per_split))
    return _wave_balanced_splits(base, max_s, sm_count)


def swa_attn_splits(
    tokens_or_groups: int,
    max_position: int,
    sliding_window: int,
    sm_count: int,
) -> int:
    """Choose a Split-K count for SWA decode rows or BM5 query groups."""
    attended = min(max(0, max_position) + 1, max(1, sliding_window))
    tiles = (attended + BN - 1) // BN
    base = max(1, tokens_or_groups) * KV_HEADS
    sm_count = max(1, sm_count)
    if tiles <= 6 or base >= sm_count:
        return 1
    # Seven tiles also fall back to one split because two need at least eight.
    return _wave_balanced_splits(base, min(tiles // 4, 16), sm_count)


def _wave_balanced_splits(base: int, max_s: int, sm_count: int) -> int:
    if max_s == 1:
        return 1
    target_ctas = sm_count * 4
    desired = max(1, min(max_s, (target_ctas + base - 1) // base))
    # Prefer clean powers/divisors that keep wave occupancy high without tail waves.
    best_s = desired
    best_num = 0
    best_den = 1
    for s in range(desired, max_s + 1):
        ctas = base * s
        waves = (ctas + sm_count - 1) // sm_count
        slots = waves * sm_count
        if ctas * 100 >= slots * 94:
            return s
        if ctas * best_den > best_num * slots:
            best_s = s
            best_num = ctas
            best_den = slots
    return best_s


def swa_bm20_attn_splits(
    num_groups: int,
    max_position: int,
    sliding_window: int = SLIDING_WINDOW,
    sm_count: int = DEFAULT_SM_COUNT,
) -> int:
    """Fill one three-CTA-per-SM wave without crossing into a second wave."""
    attended = min(max_position + 1, max(sliding_window, 1))
    tiles = (attended + BN - 1) // BN
    base = max(num_groups, 1) * KV_HEADS
    slot_cap = max(sm_count, 1) * 3
    if tiles <= 6 or base >= slot_cap:
        return 1
    max_s = min(max(tiles // 6, 1), MAX_SPLITS, slot_cap // base)
    return _wave_balanced_splits(base, max_s, slot_cap)


def swa_fast_attn_splits(
    tokens_or_groups: int, max_position: int, sliding_window: int, sm_count: int,
) -> int:
    """Allow two-tile SWA decode and BM5 groups to split on underfilled grids."""
    attended = min(max_position + 1, max(sliding_window, 1))
    tiles = (attended + BN - 1) // BN
    if tiles > 6:
        return swa_attn_splits(tokens_or_groups, max_position, sliding_window, sm_count)
    base = max(tokens_or_groups, 1) * KV_HEADS
    sm_count = max(sm_count, 1)
    if tiles < 2 or base >= sm_count:
        return 1
    max_s = tiles if tiles <= 3 and base <= 16 else max(tiles // 2, 1)
    return _wave_balanced_splits(base, max_s, sm_count)


def build_prefill_groups(seq_starts: Sequence[int], group_size: int) -> tuple[list[int], list[int]]:
    """Tile each sequence independently so all queries in a group share a KV slot."""
    if group_size not in (BM_Q, BM20_Q, BM80_Q):
        raise ValueError(f"unsupported prefill group size: {group_size}")
    starts = [int(v) for v in seq_starts]
    if len(starts) < 2:
        return [], []
    if starts[0] < 0:
        raise ValueError(f"seq_starts entries must be non-negative, got {starts[0]}")
    group_starts: list[int] = []
    group_lens: list[int] = []
    for idx in range(len(starts) - 1):
        seg_start = starts[idx]
        seg_end = starts[idx + 1]
        if seg_end < seg_start:
            raise ValueError(
                f"seq_starts must be non-decreasing at index {idx}: {seg_start} > {seg_end}"
            )
        pos = seg_start
        while pos < seg_end:
            chunk = min(group_size, seg_end - pos)
            group_starts.append(pos)
            group_lens.append(chunk)
            pos += chunk
    return group_starts, group_lens


def build_bm5_groups(seq_starts: Sequence[int]) -> tuple[list[int], list[int]]:
    return build_prefill_groups(seq_starts, BM_Q)


def bm5_global_attn_splits(
    num_groups: int,
    max_position: int,
    sm_count: int = DEFAULT_SM_COUNT,
) -> int:
    """Choose wave-balanced Split-K count for `inkling_global_prefill_bm5_cuda`."""
    return global_attn_splits(num_groups, max_position, sm_count)


def parse_ptxas_v(output: str) -> dict[str, dict[str, int]]:
    """Parse `nvcc --ptxas-options=-v` / `-Xptxas=-v` output into per-entry resource stats."""
    stats: dict[str, dict[str, int]] = {}
    current: str | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            current = m_entry.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        m_props = _RE_PROPS.search(line)
        if m_props:
            current = m_props.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        if current is None:
            continue
        m_spills = _RE_SPILLS.search(line)
        if m_spills:
            stats[current]["stack_frame_bytes"] = int(m_spills.group(1))
            stats[current]["spill_stores_bytes"] = int(m_spills.group(2))
            stats[current]["spill_loads_bytes"] = int(m_spills.group(3))
            continue
        m_regs = _RE_REGS.search(line)
        if m_regs:
            stats[current]["registers"] = int(m_regs.group(1))
            m_smem = _RE_SMEM.search(line)
            if m_smem:
                stats[current]["smem_bytes"] = int(m_smem.group(1))
            cmem_total = sum(int(m.group(1)) for m in _RE_CMEM.finditer(line))
            if cmem_total:
                stats[current]["cmem_bytes"] = cmem_total
    return stats


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = False,
) -> None:
    """Assert 0 stack frame / 0 register spills and <= 48 KiB static smem per kernel."""
    expected_names = [cfg[0] for cfg in KERNEL_CONFIGS]
    if require_all_kernels:
        missing = [name for name in expected_names if name not in ptxas_stats]
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for kernels: {missing}")
    for name, info in ptxas_stats.items():
        stack = info.get("stack_frame_bytes", 0)
        stores = info.get("spill_stores_bytes", 0)
        loads = info.get("spill_loads_bytes", 0)
        smem = info.get("smem_bytes", 0)
        smem_limit = min(max_smem_bytes, STATIC_SMEM_BUDGETS.get(name, max_smem_bytes))
        if stack != 0 or stores != 0 or loads != 0:
            raise RuntimeError(
                f"{name}: non-zero register spills detected "
                f"(stack={stack} B, spill_stores={stores} B, spill_loads={loads} B)"
            )
        if smem > smem_limit:
            raise RuntimeError(
                f"{name}: static shared memory {smem} B exceeds {smem_limit} B limit"
            )
        if name in (
            "inkling_swa_prefill_bm20_cuda",
            "inkling_swa_prefill_bm20_split_cuda",
            "inkling_swa_prefill_bm20_tc_cuda",
            "inkling_swa_prefill_bm20_tc_split_cuda",
            "inkling_global_prefill_bm20_cuda",
            "inkling_global_prefill_bm20_weighted_cuda",
            SWA_BM20_FAST_KERNEL,
            GLOBAL_BM20_FAST_KERNEL,
            "inkling_global_prefill_bm80_cuda",
        ):
            limit = 255 if name == "inkling_global_prefill_bm80_cuda" else 168
            if not 0 < info.get("registers", 0) <= limit:
                raise RuntimeError(f"{name}: expected a register count between 1 and {limit}")


def compile_cubin(nvcc: str, source: Path, output: Path) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "--cubin",
            "--ptxas-options=-v",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    ptxas_stats = parse_ptxas_v(combined)
    return combined, ptxas_stats


def manifest_for_digests(
    cubin_digests: dict[str, str],
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    kernels = []
    for name, cubin_name, args, warps, stages, shared, grid, constexprs in KERNEL_CONFIGS:
        if cubin_name not in cubin_digests:
            raise KeyError(f"missing SHA-256 digest for cubin {cubin_name}")
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": dict(constexprs),
            "num_warps": warps,
            "num_stages": stages,
            "shared_memory_bytes": shared,
            "grid": grid,
            "cubin": cubin_name,
            "sha256": cubin_digests[cubin_name],
        }
        if ptxas_stats and name in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[name])
        kernels.append(entry)
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_inkling_attn_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required to build inkling_attn_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin_digests: dict[str, str] = {}
    all_ptxas: dict[str, dict[str, int]] = {}
    for cubin_name, source_file in CUBIN_SOURCES:
        cubin_path = out / cubin_name
        _, ptxas_stats = compile_cubin(nvcc, source_file, cubin_path)
        all_ptxas.update(ptxas_stats)
        cubin_digests[cubin_name] = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
    if check_spills:
        verify_ptxas_stats(all_ptxas, require_all_kernels=True)
    manifest = manifest_for_digests(cubin_digests, all_ptxas or None)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output directory for cubins and manifest.json")
    parser.add_argument("--nvcc", type=str, default=None, help="path to nvcc binary")
    parser.add_argument("--no-check-spills", action="store_true", help="skip ptxas spill/smem checks")
    args = parser.parse_args(argv)
    manifest = build_inkling_attn_cuda(
        args.out,
        nvcc=args.nvcc,
        check_spills=not args.no_check_spills,
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
