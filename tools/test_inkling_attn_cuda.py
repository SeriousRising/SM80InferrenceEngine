#!/usr/bin/env python3
"""Parity and microbenchmark harness for Unit I5 SM80 Inkling-2 & DSpark attention kernels.

Default behavior is a safe dry-run that touches no GPU, writes no files, and prints
the planned parity matrix, boundary coverage, and static shared-memory budgets as JSON.
Pass `--host-check` for the packed QKV differential check with a C++ warp simulator.
Pass `--execute --kernels DIR` on an SM80 GPU host to compare all 20 CUDA kernels
against the exact mathematical oracles in `tools/reference_inkling2.py`:
  - `inkling_qkv_prep_cuda` + `inkling_rel_logits_cuda` (SWA wrap, Global `pos > 8192` tau)
  - `inkling_qkv_prep_packed_cuda` (bit-exact against unpack + legacy QKV prep,
    with `--ops-kernels DIR` or a sibling `inkling_ops_cuda` pack)
  - `inkling_swa_attn_cuda` + `inkling_swa_prefill_bm5_cuda` (SWA-1024 ring wrap, `BM_Q=5`, dynamic sink)
  - `inkling_swa_attn_split_cuda` + `inkling_swa_prefill_bm5_split_cuda` with the global merge
  - `inkling_global_attn_split_cuda` + `inkling_global_prefill_bm5_cuda` + `inkling_global_attn_merge_cuda`
    (split-K, `BM_Q=5`, `pos > 8192`, empty splits, `T=1/4/8/256`)
  - `inkling_{swa,global}_prefill_bm20_cuda` (four query-owning warps, partial groups and splits)
  - `inkling_global_prefill_bm20_weighted_cuda` (weighted splits, reversed query groups)
  - `inkling_swa_prefill_bm20_split_cuda` + `inkling_global_prefill_bm80_cuda`
  - `inkling_swa_prefill_bm20_tc_cuda` + `inkling_swa_prefill_bm20_tc_split_cuda`
  - BM20 fast SWA and global Split-K (paired with the legacy BM20 kernels)
    (Tensor Core relative bias, with a scalar path for non-contiguous positions)
  - `inkling_global_attn_merge_fast_cuda` (bit-exact merge across the warp and two-pass paths)
  - `dspark_ctx_kv_rope_cache_cuda` + `dspark_bidir_block_attn_cuda` (NeoX RoPE, SWA ring +
    Global persistent KV, bidirectional block-8 unmasked attention)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import runpy
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.inkling_attn_cuda import (
    BM_Q,
    BM20_Q,
    BM80_Q,
    BN,
    CUBIN_SOURCES,
    DEFAULT_SM_COUNT,
    DSPARK_BLOCK_LEN,
    DSPARK_ROPE_THETA,
    D_REL,
    GQA,
    GLOBAL_BM20_FAST_KERNEL,
    HEADS,
    HEAD_DIM,
    KERNEL_CONFIGS,
    KV_HEADS,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    PACKED_QRSG_DIM,
    PACKED_QKV_PREP_GROUPS,
    QK_L2_CLIP_THRESHOLD,
    QKV_PREP_SOURCE,
    QRSG_WIDTHS,
    REL_EXTENT,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    SLIDING_WINDOW,
    STATIC_SMEM_BUDGETS,
    SWA_BM20_FAST_KERNEL,
    bm5_global_attn_splits,
    build_bm5_groups,
    build_prefill_groups,
    global_attn_splits,
    swa_bm20_attn_splits,
    swa_fast_attn_splits,
)
from tools.inkling_ops_cuda import KERNEL_CONFIGS as OPS_KERNEL_CONFIGS, OPS_SOURCE_FILE
from tools.reference_inkling2 import (
    apply_rope_neox,
    bf16_round,
    l2_clip,
    rms_norm,
    rms_norm_no_gamma,
    sigmoid_f32,
    softmax_f32,
)

TEST_TS = (1, 4, 8, 256)
SWA_BOUNDARY_POSITIONS = (0, 1, 31, 32, 1023, 1024, 1025, 2050)
GLOBAL_BOUNDARY_POSITIONS = (0, 1, 1023, 1024, 1055, 2048, 8191, 8192, 9000)
DIST_BOUNDARIES = (0, 1, 1023, 1024)
SPLIT_SWEEP = (1, 2, 4, 8, 16)
DSPARK_CTX_LENS = (0, 1, 37, 1024, 1025, 1500)
DSPARK_BATCH_SIZES = (1, 4, 8)
MAX_ABS_TOL_BF16 = 2e-2
MAX_ABS_TOL_PREP = 5e-3
PACKED_PREP = "inkling_qkv_prep_packed_cuda"
LEGACY_PREP = "inkling_qkv_prep_cuda"
UNPACK_QRSG = "unpack_qrsg_bf16_cuda"
PACKED_PREP_BATCHES = (1, 2, 5, 17, 64)
PACKED_PREP_MAX_POSITION = int(np.iinfo(np.int32).max)


# Each pair is a two-slot launch. Small positions produce empty splits and the
# second sequence crosses the SWA ring and the global relative-bias boundary.
BM20_GROUP_PAIRS = ((1, 5), (6, 13), (19, 20))
BM20_SPLITS = (1, 4, 16)
BM20_FAST_ORACLE_ATOL = 3.91e-3
BM20_FAST_GLOBAL_CONTEXTS = (32 * 1024, 64 * 1024, 122 * 1024)
BM20_WEIGHTED_KERNEL = "inkling_global_prefill_bm20_weighted_cuda"
BM20_WEIGHTED_SPLITS = (1, 2, 3, 4, 6, 8, 16)
BM20_WEIGHTED_REL_EXTENTS = (0, REL_EXTENT)
SWA_BM20_TC_KERNEL = "inkling_swa_prefill_bm20_tc_cuda"
SWA_BM20_TC_SPLIT_KERNEL = "inkling_swa_prefill_bm20_tc_split_cuda"
SWA_BM20_TC_REL_EXTENTS = (0, 17, REL_EXTENT)
FAST_MERGE_KERNEL = "inkling_global_attn_merge_fast_cuda"
FAST_MERGE_SPLITS = (*range(1, 33), 33, 64)
EMPTY_SPLIT_SINK = 0.0439453125  # BF16 value that loses a float32 ULP in the log-base round trip.
BM80_KERNEL = "inkling_global_prefill_bm80_cuda"
BM80_MAX_DYNAMIC_SMEM_BYTES = 99 * 1024
BM80_SPLITS = (1, 4, 16)
BM80_GROUP_LENGTHS = (1, 5, 17, 40, 79, 80)
SWA_CHUNK_RING_STRIDE = SLIDING_WINDOW + 256
SWA_CHUNK_STARTS = (SLIDING_WINDOW - 1, 2 * SWA_CHUNK_RING_STRIDE - 1)
SWA_SPLIT_RING_STRIDES = (SLIDING_WINDOW, SWA_CHUNK_RING_STRIDE)
SWA_SPLIT_BENCH_POSITIONS = (1023, 4095)
SWA_SPLIT_BENCH_TOKENS = (1, 4, 8)
SWA_SPLIT_KERNELS = (
    ("inkling_swa_attn_split_cuda", "inkling_swa_attn_cuda", 1),
    ("inkling_swa_prefill_bm5_split_cuda", "inkling_swa_prefill_bm5_cuda", BM_Q),
    ("inkling_swa_prefill_bm20_split_cuda", "inkling_swa_prefill_bm20_cuda", BM20_Q),
)
SWA_SPLIT_RTOL = 2e-2
SWA_SPLIT_ORACLE_ATOL = 2e-4
SWA_SPLIT_VS_UNSPLIT_ATOL = 2e-3
SWA_SPLIT_CANCELLATION_CASES = tuple(product(
    (0, 1, 224, 1023, 2**31 - 1),
    (False, True),  # Dominant sink or key.
    (0.4375, 0.875, 1.296875),
))


def assert_swa_split_parity(
    actual: np.ndarray, ref: np.ndarray, baseline: np.ndarray, *, label: str = "SWA Split-K",
) -> tuple[float, float]:
    np.testing.assert_allclose(
        actual, ref, rtol=SWA_SPLIT_RTOL, atol=SWA_SPLIT_ORACLE_ATOL,
        equal_nan=False, err_msg=f"{label}: split vs FP32 oracle",
    )
    # Unsplit rounds P to one BF16 value. Split uses p_hi + p_lo, so signed-V
    # cancellation can make split more accurate even when the two outputs differ.
    np.testing.assert_allclose(
        actual, baseline, rtol=SWA_SPLIT_RTOL, atol=SWA_SPLIT_VS_UNSPLIT_ATOL,
        equal_nan=False, err_msg=f"{label}: split vs unsplit",
    )
    split_error = float(np.max(np.abs(actual - ref)))
    unsplit_error = float(np.max(np.abs(baseline - ref)))
    unsplit_delta = float(np.max(np.abs(actual - baseline)))
    error_limit = max(SWA_SPLIT_ORACLE_ATOL, unsplit_error)
    if split_error > error_limit:
        raise AssertionError(
            f"{label}: split oracle error {split_error:.8g} exceeds {error_limit:.8g} "
            f"(unsplit oracle error {unsplit_error:.8g}, split vs unsplit delta {unsplit_delta:.8g})"
        )
    return split_error, unsplit_delta


def swa_split_cancellation_inputs(
    position: int, *, dominant_key: bool, dominant_logit: float, stride: int = SLIDING_WINDOW,
) -> tuple[np.ndarray, ...]:
    q = np.zeros((1, HEADS, HEAD_DIM), dtype=np.float32)
    r = np.zeros((1, HEADS, D_REL), dtype=np.float32)
    r[:, :, 0] = 1
    proj = np.zeros((D_REL, REL_EXTENT), dtype=np.float32)
    proj[0] = -8
    proj[0, :2] = [-0.0625, 0]
    sink = np.full((1, HEADS), -10 if dominant_key else dominant_logit, dtype=np.float32)
    k = np.zeros((1, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
    v = np.zeros_like(k)
    if position > 0:
        v[:, (position - 1) % stride] = 0.9375
        v[:, position % stride] = -1
    else:
        v[:, 0] = 1 + np.arange(HEAD_DIM, dtype=np.float32) / HEAD_DIM
    if dominant_key:
        oldest_dist = min(position, SLIDING_WINDOW - 1)
        proj[0, oldest_dist] = dominant_logit
        # At position 1 the oldest key also occupies the first signed-value slot.
        if position == 1:
            v[:, 0] = 0
    return q, r, proj, sink, np.zeros_like(q), k, v


def bm20_prefill_cases():
    for first, second in BM20_GROUP_PAIRS:
        seq_starts = [0, first, first + second]
        slots = np.repeat(np.array([1, 0], dtype=np.int32), [first, second])
        positions = np.concatenate((
            np.arange(first, dtype=np.int32),
            np.arange(1022, 1022 + second, dtype=np.int32),
        ))
        yield f"two_slots_{first}_{second}", seq_starts, slots, positions
    for label, tail in (
        ("noncontiguous_positions", [1022, 1025, 1024, 1028, 1031, 1032, 1033, 1034, 1035, 1036]),
        ("int32_max_position", list(range(2**31 - 5, 2**31))),
    ):
        positions = np.array([0, 1, 2, *tail], dtype=np.int32)
        slots = np.repeat(np.array([1, 0], dtype=np.int32), [3, len(tail)])
        yield label, [0, 3, len(positions)], slots, positions


def fast_merge_inputs(rng: np.random.Generator, splits: int) -> tuple[np.ndarray, ...]:
    shape = (2, splits, HEADS)
    o = rng.standard_normal((*shape, HEAD_DIM), dtype=np.float32)
    m = rng.standard_normal(shape, dtype=np.float32) * 3
    l = rng.uniform(0.5, 64, size=shape).astype(np.float32)
    gate = bf16_round(rng.standard_normal((shape[0], HEADS, HEAD_DIM), dtype=np.float32))
    l[0, 1::3, 1::2] = -1
    l[1, ::2, :] = 0
    l[1, :, 1::2] = 0  # Entirely empty heads.
    l[1, 0, 0] = np.nan
    m[l > 0] -= 4
    if splits >= 2:
        # A normalization close to a BF16 midpoint distinguishes a fused add.
        l[0, :, 0] = 0
        l[0, :2, 0] = [5.0296903, 8.86554]
        m[0, :2, 0] = [0, -1]
        o[0, 0, 0] = 8.323527
        o[0, 1, 0] = 0
        gate[0, 0] = 0
        m[0, -1, 2] = np.inf
    empty = ~(l > 0)
    m[empty] = np.nan
    o[empty] = np.nan
    return o, m, l, gate


def bm80_prefill_cases():
    for length in BM80_GROUP_LENGTHS:
        slots = np.zeros(length, dtype=np.int32)
        start = 1 if length <= 5 else 1020
        pos = np.arange(start, start + length, dtype=np.int32)
        yield f"qlen_{length}", [0, length], slots, pos
    boundaries = [0, 33, 113, 130]
    lengths = np.diff(boundaries)
    yield ("sparse_slots", boundaries, np.repeat(np.array([0, 33, 113], dtype=np.int32), lengths),
           np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]))
    yield ("T256_pos_gt_8192", [0, 256], np.zeros(256, dtype=np.int32),
           np.arange(8193, 8449, dtype=np.int32))
    yield ("int32_max_and_noncontiguous", [0, 11], np.zeros(11, dtype=np.int32),
           np.array([1033, 1030, 1032, 1036, 1040, *range(2**31 - 5, 2**31), 1023], dtype=np.int32))


def bm20_weighted_prefill_cases():
    yield from bm20_prefill_cases()
    yield ("mixed_band_multiple_groups", [0, 21], np.zeros(21, dtype=np.int32),
           np.arange(2046, 2067, dtype=np.int32))
    yield ("cancellation_keys", [0, 1], np.zeros(1, dtype=np.int32), np.array([1056], dtype=np.int32))


def bm20_weighted_cancellation_inputs():
    return swa_split_cancellation_inputs(
        1056, dominant_key=False, dominant_logit=EMPTY_SPLIT_SINK, stride=1057,
    )


def bm20_negative_score_overflow_inputs():
    positions = np.array([3 * BN - 1], dtype=np.int32)
    q = np.zeros((1, HEADS, HEAD_DIM), dtype=np.float32)
    r = np.zeros((1, HEADS, D_REL), dtype=np.float32)
    proj = np.zeros((D_REL, REL_EXTENT), dtype=np.float32)
    sink = np.zeros((1, HEADS), dtype=np.float32)
    k = np.zeros((1, 3 * BN, KV_HEADS, HEAD_DIM), dtype=np.float32)
    v = np.zeros_like(k)
    # Split 1 begins with a full tile whose dot products overflow FP32.
    q[..., 0] = 2.0**70
    k[:, BN:2 * BN, :, 0] = -(2.0**70)
    v[:, BN:2 * BN] = -1
    v[:, 2 * BN:] = 2
    return positions, (q, r, proj, sink, np.zeros_like(q), k, v)


def assert_bm20_overflow_recovery(out, ref, o, m, l):
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(m, 0)
    np.testing.assert_array_equal(l[:, 0], BN + 1)
    np.testing.assert_array_equal(l[:, 1], BN)
    np.testing.assert_array_equal(o[:, 0], 0)
    np.testing.assert_array_equal(o[:, 1], 2 * BN)


def swa_splits_for_width(width: int, groups: int, pos: int, sm_count: int) -> int:
    choose_splits = swa_bm20_attn_splits if width == BM20_Q else swa_fast_attn_splits
    return choose_splits(groups, pos, SLIDING_WINDOW, sm_count)


def swa_bench_tokens(width: int) -> tuple[int, ...]:
    return (*SWA_SPLIT_BENCH_TOKENS, 256) if width == BM20_Q else SWA_SPLIT_BENCH_TOKENS


def dry_run_plan(kernels_dir: Path | None, sm_count: int = DEFAULT_SM_COUNT) -> dict[str, Any]:
    global_matrix = []
    bm5_prefill_matrix = []
    for t_len in TEST_TS:
        g_starts, _ = build_bm5_groups([0, t_len])
        num_groups = len(g_starts)
        for max_pos in (1023, 1024, 2048, 8192, 16384):
            splits = global_attn_splits(t_len, max_pos, sm_count)
            global_matrix.append({
                "T": t_len,
                "max_position": max_pos,
                "splits": splits,
                "ctas": t_len * KV_HEADS * splits,
            })
            bm5_splits = bm5_global_attn_splits(num_groups, max_pos, sm_count)
            bm5_prefill_matrix.append({
                "T": t_len,
                "num_groups": num_groups,
                "max_position": max_pos,
                "splits": bm5_splits,
                "ctas": num_groups * KV_HEADS * bm5_splits,
            })
    return {
        "mode": "dry-run",
        "sources": {cubin: str(src) for cubin, src in CUBIN_SOURCES},
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [cfg[0] for cfg in KERNEL_CONFIGS],
        "static_smem_budgets_bytes": dict(STATIC_SMEM_BUDGETS),
        "geometry": {
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "GQA": GQA,
            "D": HEAD_DIM,
            "D_REL": D_REL,
            "REL_EXTENT": REL_EXTENT,
            "SLIDING_WINDOW": SLIDING_WINDOW,
            "DSPARK_BLOCK_LEN": DSPARK_BLOCK_LEN,
            "BN": BN,
            "BM_Q": BM_Q,
            "BM80_Q": BM80_Q,
        },
        "test_T_values": list(TEST_TS),
        "packed_qkv_prep": {
            "batch_sizes": list(PACKED_PREP_BATCHES),
            "is_sliding": [False, True],
            "use_value_norm": [False, True],
            "clip": [False, True],
            "unaligned": [False, True],
            "max_abs_err": 0.0,
            "global_log_scaling_boundary": PACKED_PREP_MAX_POSITION,
        },
        "swa_boundary_positions": list(SWA_BOUNDARY_POSITIONS),
        "swa_chunk_wrap": {
            "ring_stride": SWA_CHUNK_RING_STRIDE,
            "start_positions": list(SWA_CHUNK_STARTS),
            "step_tokens": 8,
        },
        "swa_split_bench_matrix": [
            {
                "kernel": kernel,
                "T": t,
                "max_position": pos,
                "ring_strides": list(SWA_SPLIT_RING_STRIDES),
                "splits": swa_splits_for_width(width, (t + width - 1) // width, pos, sm_count),
            }
            for kernel, _, width in SWA_SPLIT_KERNELS
            for t in swa_bench_tokens(width)
            for pos in SWA_SPLIT_BENCH_POSITIONS
        ],
        "global_boundary_positions": list(GLOBAL_BOUNDARY_POSITIONS),
        "dist_boundaries": list(DIST_BOUNDARIES),
        "global_split_sweep": list(SPLIT_SWEEP),
        "global_matrix": global_matrix,
        "bm5_prefill_matrix": bm5_prefill_matrix,
        "bm20_prefill_matrix": [
            {
                "case": label,
                "group_lengths": build_prefill_groups(seq_starts, BM20_Q)[1],
                "position_range": [int(positions.min()), int(positions.max())],
                "swa": True,
                "global_splits": list(BM20_SPLITS),
            }
            for label, seq_starts, _, positions in bm20_prefill_cases()
        ],
        "swa_bm20_tc": {
            "kernels": [SWA_BM20_TC_KERNEL, SWA_BM20_TC_SPLIT_KERNEL],
            "cases": [case[0] for case in bm20_prefill_cases()] + ["cancellation_keys"],
            "splits": list(BM20_SPLITS),
            "rel_extents": list(SWA_BM20_TC_REL_EXTENTS),
        },
        "bm20_fast": {
            "kernels": [SWA_BM20_FAST_KERNEL, GLOBAL_BM20_FAST_KERNEL],
            "cases": [case[0] for case in bm20_weighted_prefill_cases()],
            "splits": list(BM20_SPLITS),
            "rel_extents": list(SWA_BM20_TC_REL_EXTENTS),
            "negative_score_overflow": {
                "tiles": 3, "splits": 2, "swa_rel_extents": [0, REL_EXTENT], "global_rel_extents": [0],
            },
            "max_abs_err": BM20_FAST_ORACLE_ATOL,
            "timed_queries": 256,
            "timed_swa_positions": list(SWA_SPLIT_BENCH_POSITIONS),
            "timed_global_contexts": list(BM20_FAST_GLOBAL_CONTEXTS),
        },
        "fast_merge_splits": list(FAST_MERGE_SPLITS),
        "bm20_weighted_prefill_matrix": [
            {
                "case": label,
                "group_lengths": build_prefill_groups(seq_starts, BM20_Q)[1],
                "position_range": [int(positions.min()), int(positions.max())],
                "global_splits": list(BM20_WEIGHTED_SPLITS),
                "rel_extents": list(BM20_WEIGHTED_REL_EXTENTS),
            }
            for label, seq_starts, _, positions in bm20_weighted_prefill_cases()
        ],
        "bm80_prefill_matrix": [
            {
                "case": label,
                "group_lengths": build_prefill_groups(seq_starts, BM80_Q)[1],
                "slots": np.unique(slots).tolist(),
                "position_range": [int(positions.min()), int(positions.max())],
                "global_splits": list(BM80_SPLITS),
            }
            for label, seq_starts, slots, positions in bm80_prefill_cases()
        ],
        "dspark_ctx_lens": list(DSPARK_CTX_LENS),
        "dspark_batch_sizes": list(DSPARK_BATCH_SIZES),
        "tolerances": {
            "prep_max_abs": MAX_ABS_TOL_PREP,
            "attn_max_abs": MAX_ABS_TOL_BF16,
            "swa_split_rtol": SWA_SPLIT_RTOL,
            "swa_split_atol": SWA_SPLIT_ORACLE_ATOL,
            "swa_split_vs_unsplit_atol": SWA_SPLIT_VS_UNSPLIT_ATOL,
        },
    }


class Driver:
    MAX_DYNAMIC_SHARED_SIZE_BYTES = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._launch_geometry: dict[int, tuple[tuple[int, int, int], int]] = {}
        self._opted_in_smem: dict[int, int] = {}
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result: int) -> None:
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load_pack(self, directory: Path) -> dict[str, tuple[dict[str, Any], ctypes.c_void_p]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        configs = {
            name: (args, warps, shared, grid)
            for name, _, args, warps, _, shared, grid, _ in KERNEL_CONFIGS
        }
        for spec in manifest["kernels"]:
            name = spec["name"]
            if name not in configs:
                raise RuntimeError(f"unknown inkling_attn_cuda kernel {name}")
            expected_args, expected_warps, min_shared, expected_grid = configs[name]
            if name == PACKED_PREP and spec.get("grid") != expected_grid:
                raise RuntimeError(f"{name}: expected grid {expected_grid}")
            max_shared = BM80_MAX_DYNAMIC_SMEM_BYTES if name == BM80_KERNEL else min_shared
            warps = spec.get("num_warps")
            if type(warps) is not int or warps != expected_warps:
                raise RuntimeError(f"{name}: expected num_warps={expected_warps}, got {warps!r}")
            shared = spec.get("shared_memory_bytes")
            if type(shared) is not int or not min_shared <= shared <= max_shared:
                raise RuntimeError(
                    f"{name}: expected shared_memory_bytes in [{min_shared}, {max_shared}], got {shared!r}"
                )
            if spec.get("entry_symbol") != name:
                raise RuntimeError(f"{name}: entry_symbol must match kernel name")
            args = spec.get("arguments")
            if not isinstance(args, list) or [
                (arg.get("name"), arg.get("type")) if isinstance(arg, dict) else None for arg in args
            ] != expected_args:
                raise RuntimeError(f"{name}: arguments do not match the kernel signature")

        digests: dict[str, str] = {}
        modules: dict[str, ctypes.c_void_p] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        launch_geometry = {}
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in modules:
                image = (directory / cubin_name).read_bytes()
                actual = hashlib.sha256(image).hexdigest()
                digests[cubin_name] = actual
                if actual != spec["sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
                module = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(image)
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), buf))
                modules[cubin_name] = module
            elif digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
            fn = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn), modules[cubin_name], spec["entry_symbol"].encode()
                )
            )
            functions[spec["name"]] = (spec, fn)
            launch_geometry[fn.value] = ((spec["num_warps"] * 32, 1, 1), spec["shared_memory_bytes"])
        self._launch_geometry.update(launch_geometry)
        return functions

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ) -> None:
        spec, fn = entry
        expected_block, expected_shared = self._launch_geometry[fn.value]
        block, shared = tuple(block), int(shared)
        if block != expected_block or shared != expected_shared:
            raise RuntimeError(
                f"{spec['name']}: expected block {expected_block} and shared_memory_bytes={expected_shared}, "
                f"got {block} and {shared}"
            )
        assert len(arguments) == len(spec["arguments"]), (
            f"{spec['name']}: expected {len(spec['arguments'])} args, got {len(arguments)}"
        )
        if spec["name"] == PACKED_PREP:
            m = arguments[13]  # Explicit M in the packed QKV ABI.
            if grid != (m, PACKED_QKV_PREP_GROUPS, 1) or m <= 0:
                raise RuntimeError(
                    f"{PACKED_PREP}: expected grid (M, {PACKED_QKV_PREP_GROUPS}, 1) with M > 0"
                )

        import torch

        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            if arg["type"].startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif arg["type"] == "i32":
                values.append(ctypes.c_int32(int(value)))
            elif arg["type"] == "fp32":
                values.append(ctypes.c_float(float(value)))
            else:
                raise RuntimeError(f"unsupported arg type {arg['type']}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        if shared > 48 * 1024 and shared > self._opted_in_smem.get(fn.value, 0):
            self.check(self.lib.cuFuncSetAttribute(fn, self.MAX_DYNAMIC_SHARED_SIZE_BYTES, shared))
            self._opted_in_smem[fn.value] = shared
        self.check(self.lib.cuLaunchKernel(fn, *grid, *block, shared, stream, pointers, None))


# ---------------------------------------------------------------------------
# Exact NumPy oracles wrapping `tools/reference_inkling2.py`
# ---------------------------------------------------------------------------


def reference_qkv_prep(
    q_in: np.ndarray,
    r_in: np.ndarray,
    k_in: np.ndarray,
    v_in: np.ndarray,
    q_scale: np.ndarray,
    rel_scale: np.ndarray,
    slot_ids: np.ndarray,
    positions: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    sliding_window_size: int,
    is_sliding: bool,
    log_scaling_n_floor: int | None = LOG_SCALING_N_FLOOR,
    log_scaling_alpha: float = LOG_SCALING_ALPHA,
    qk_clip_thresh: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_thresh: float = REL_L2_CLIP_THRESHOLD,
    rms_norm_eps: float = RMS_NORM_EPS,
    use_value_norm: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact oracle matching `tools/reference_inkling2.py:864-891`."""
    q = l2_clip(q_in, qk_clip_thresh, q_scale[None, :, :])
    r = l2_clip(r_in, rel_clip_thresh, rel_scale[None, :, :])
    k = l2_clip(k_in, qk_clip_thresh, None)
    v = bf16_round(rms_norm_no_gamma(v_in, rms_norm_eps)) if use_value_norm else bf16_round(v_in)

    if not is_sliding and log_scaling_n_floor is not None and log_scaling_n_floor > 0:
        pos_1 = np.maximum(positions.astype(np.float32) + np.float32(1.0), np.float32(1.0))
        tau = np.float32(1.0) + np.float32(log_scaling_alpha) * np.log(
            np.maximum(pos_1 / np.float32(log_scaling_n_floor), np.float32(1.0))
        ).astype(np.float32)
        q = bf16_round(q.astype(np.float32) * tau[:, None, None])
        r = bf16_round(r.astype(np.float32) * tau[:, None, None])

    k_out_cache = k_cache.copy()
    v_out_cache = v_cache.copy()
    stride = k_out_cache.shape[1]
    for tok in range(q_in.shape[0]):
        slot = int(slot_ids[tok])
        pos = int(positions[tok])
        if slot < 0 or pos < 0:
            continue
        cpos = (pos % stride) if is_sliding else pos
        if 0 <= cpos < stride:
            k_out_cache[slot, cpos] = k[tok]
            v_out_cache[slot, cpos] = v[tok]
    return q, r, k_out_cache, v_out_cache


def reference_inkling_attn(
    q: np.ndarray,
    r: np.ndarray,
    rel_proj: np.ndarray,
    sink_logits: np.ndarray,
    gate_attn: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    slot_ids: np.ndarray,
    positions: np.ndarray,
    *,
    is_sliding: bool,
    sliding_window_size: int = SLIDING_WINDOW,
    rel_extent: int = REL_EXTENT,
    scale: float = HEAD_DIM**-0.5,
) -> np.ndarray:
    """Exact oracle matching `tools/reference_inkling2.py:917-947` on ring/linear KV caches."""
    m, heads, d = q.shape
    kv_heads = k_cache.shape[2]
    group = heads // kv_heads
    rel_logits = None if rel_extent <= 0 else bf16_round(
        (r.astype(np.float64) @ rel_proj.astype(np.float64)).astype(np.float32)
    )
    out = np.zeros((m, heads, d), dtype=np.float32)
    stride = k_cache.shape[1]
    for row in range(m):
        slot = int(slot_ids[row])
        pos = int(positions[row])
        if slot < 0 or pos < 0:
            continue
        if is_sliding:
            k_end = pos + 1
            window = sliding_window_size if sliding_window_size > 0 else SLIDING_WINDOW
            k_start = max(0, k_end - window)
            cpos = np.arange(k_start, k_end, dtype=np.int64) % stride
        else:
            k_start = 0
            k_end = min(pos + 1, stride)
            cpos = np.arange(k_start, k_end, dtype=np.int64)
        k_seq = k_cache[slot, cpos]  # [S, kv_heads, D]
        v_seq = v_cache[slot, cpos]
        s_len = k_seq.shape[0]
        dists = pos - np.arange(k_start, k_end, dtype=np.int64)
        for h in range(heads):
            kh = h // group
            scores = (
                (q[row, h].astype(np.float64) @ k_seq[:, kh].astype(np.float64).T).astype(np.float32)
                * np.float32(scale)
            ).astype(np.float32)
            if rel_logits is not None:
                in_band = (dists >= 0) & (dists < rel_extent)
                bias = np.where(in_band, rel_logits[row, h, np.clip(dists, 0, rel_extent - 1)], np.float32(0.0))
                scores = (scores + bias).astype(np.float32)
            all_scores = np.concatenate([scores, np.array([sink_logits[row, h]], dtype=np.float32)])
            probs = softmax_f32(all_scores, axis=-1)[:s_len]
            attn_h = bf16_round((probs.astype(np.float64) @ v_seq[:, kh].astype(np.float64)).astype(np.float32))
            out[row, h] = bf16_round(attn_h.astype(np.float32) * sigmoid_f32(gate_attn[row, h]))
    return out


def reference_dspark_ctx_kv_cache(
    k_ctx_in: np.ndarray,
    v_ctx_in: np.ndarray,
    k_norm_ctx_w: np.ndarray,
    slot_ids: np.ndarray,
    positions: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    is_sliding: bool,
    sliding_window_size: int = SLIDING_WINDOW,
    rope_theta: float = DSPARK_ROPE_THETA,
    rms_norm_eps: float = RMS_NORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact oracle matching `tools/reference_inkling2.py:1340-1356`."""
    k_out = k_cache.copy()
    v_out = v_cache.copy()
    stride = k_out.shape[1]
    eff_win = sliding_window_size if sliding_window_size > 0 else stride
    for tok in range(k_ctx_in.shape[0]):
        slot = int(slot_ids[tok])
        pos = int(positions[tok])
        if slot < 0 or pos < 0:
            continue
        cpos = (pos % eff_win) if is_sliding else pos
        if not (0 <= cpos < stride):
            continue
        k_normed = bf16_round(rms_norm(k_ctx_in[tok : tok + 1], k_norm_ctx_w, rms_norm_eps))
        k_roped = apply_rope_neox(k_normed, pos, rope_theta)[0]
        k_out[slot, cpos] = k_roped
        v_out[slot, cpos] = bf16_round(v_ctx_in[tok])
    return k_out, v_out


def reference_dspark_bidir_block_attn(
    q_in: np.ndarray,
    block_k_in: np.ndarray,
    block_v_in: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    slot_ids: np.ndarray,
    ctx_kv_lens: np.ndarray,
    *,
    is_sliding: bool,
    sliding_window_size: int = SLIDING_WINDOW,
    rope_theta: float = DSPARK_ROPE_THETA,
    rms_norm_eps: float = RMS_NORM_EPS,
    scale: float = HEAD_DIM**-0.5,
) -> np.ndarray:
    """Exact oracle matching `tools/reference_inkling2.py:1361-1398`."""
    batch, block_len, heads, d = q_in.shape
    kv_heads = k_cache.shape[2]
    group = heads // kv_heads
    stride = k_cache.shape[1]
    out = np.zeros((batch, block_len, heads, d), dtype=np.float32)

    for req in range(batch):
        slot = int(slot_ids[req])
        offset = max(0, int(ctx_kv_lens[req]))
        q_normed = bf16_round(rms_norm(q_in[req], q_norm_w, rms_norm_eps))
        q_roped = apply_rope_neox(q_normed, offset, rope_theta)
        bk_normed = bf16_round(rms_norm(block_k_in[req], k_norm_w, rms_norm_eps))
        bk_roped = apply_rope_neox(bk_normed, offset, rope_theta)
        bv = bf16_round(block_v_in[req])

        if slot >= 0 and offset > 0:
            if is_sliding:
                k_start = max(0, offset - sliding_window_size)
                cpos = np.arange(k_start, offset, dtype=np.int64) % sliding_window_size
            else:
                k_end = min(offset, stride)
                cpos = np.arange(0, k_end, dtype=np.int64)
            k_all = np.concatenate([k_cache[slot, cpos], bk_roped], axis=0)
            v_all = np.concatenate([v_cache[slot, cpos], bv], axis=0)
        else:
            k_all = bk_roped
            v_all = bv

        for h in range(heads):
            kh = h // group
            scores = (
                (q_roped[:, h].astype(np.float64) @ k_all[:, kh].astype(np.float64).T).astype(np.float32)
                * np.float32(scale)
            ).astype(np.float32)
            probs = softmax_f32(scores, axis=-1)
            out[req, :, h, :] = bf16_round(
                (probs.astype(np.float64) @ v_all[:, kh].astype(np.float64)).astype(np.float32)
            )
    return out


# ---------------------------------------------------------------------------
# Live GPU execution (`--execute`)
# ---------------------------------------------------------------------------


def _time_us(fn, warmup: int = 8, iters: int = 30) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def _np_to_bf16_tensor(arr: np.ndarray, device) -> Any:
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(
        device=device, dtype=torch.bfloat16
    )


def _bf16_tensor_to_np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def bf16_bits(array: np.ndarray) -> np.ndarray:
    return (bf16_round(array).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16_bits(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def check_packed_qkv_prep(upload, download, launch) -> list[dict[str, Any]]:
    """Use identical BF16 fixtures for the host simulator and SM80 differential tests."""
    results = []
    q_dim, r_dim, sink_dim, _ = QRSG_WIDTHS
    for m, sliding, value_norm, clip, unaligned in product(
        PACKED_PREP_BATCHES, (False, True), (False, True), (False, True), (False, True)
    ):
        rng = np.random.default_rng(42 + m)
        case = dict(m=m, is_sliding=sliding, use_value_norm=value_norm, clip=clip, unaligned=unaligned)
        stride = 80
        floor = 32
        positions = np.arange(m, dtype=np.int32) + (stride - 2 if sliding else 12)
        slots = np.arange(m, dtype=np.int32) % 2
        if m > 1:
            slots[1] = -1
            positions[1] = stride + 10
        if m > 2:
            positions[2] = -1
            if not sliding:
                positions[3] = stride
        if m == 1 and value_norm:
            positions[0] = stride if sliding else 56

        packed = bf16_bits(rng.standard_normal((m, PACKED_QRSG_DIM), dtype=np.float32))
        q_bits, r_bits, sink_bits, gate_bits = np.split(
            packed, (q_dim, q_dim + r_dim, q_dim + r_dim + sink_dim), axis=1
        )
        sink_bits[:, 0] = 0x8000
        gate_bits[:, -1] = 0x8000
        kv_shape = (m, KV_HEADS, HEAD_DIM)
        k_bits, v_bits = (bf16_bits(rng.standard_normal(kv_shape, dtype=np.float32)) for _ in range(2))
        v_bits[:, 0, 0] = 0x8000
        scale_q = bf16_bits(rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM)).astype(np.float32))
        scale_r = bf16_bits(rng.uniform(0.5, 1.5, (HEADS, D_REL)).astype(np.float32))
        cache = np.full((2, stride, KV_HEADS, HEAD_DIM), 0xC130, dtype=np.uint16)
        out_shapes = ((m, q_dim), (m, r_dim), (m, sink_dim), (m, q_dim))
        initial = [np.full(shape, 0xC130, dtype=np.uint16) for shape in out_shapes] + [cache, cache]

        packed_d = upload(packed, unaligned)
        meta = [upload(slots, False), upload(positions, False)]
        prep_inputs = (k_bits, v_bits, scale_q, scale_r)
        legacy_inputs = [upload(bits, False) for bits in prep_inputs]
        fused_inputs = [upload(bits, True) for bits in prep_inputs] if unaligned else legacy_inputs
        legacy = [upload(bits, False) for bits in initial]
        fused = [upload(bits, unaligned) for bits in initial]
        unpacked_q, unpacked_r = [upload(bits, False) for bits in initial[:2]]
        qk_clip = 1.75 if clip else 64.0
        rel_clip = 0.75 if clip else 64.0
        params = (
            stride, SLIDING_WINDOW, int(sliding), floor, LOG_SCALING_ALPHA, qk_clip, rel_clip,
            RMS_NORM_EPS, int(value_norm),
        )
        launch(UNPACK_QRSG, (m, (PACKED_QRSG_DIM + 2047) // 2048, 1), (256, 1, 1),
               packed_d, unpacked_q, unpacked_r, *legacy[2:4], m, *QRSG_WIDTHS)
        launch(LEGACY_PREP, (m, 10, 1), (128, 1, 1),
               unpacked_q, unpacked_r, *legacy_inputs, *meta, *legacy[:2], *legacy[4:], *params)
        launch(PACKED_PREP, (m, PACKED_QKV_PREP_GROUPS, 1), (128, 1, 1),
               packed_d, *fused_inputs, *meta, *fused, m, *params)

        ref_q, ref_r, ref_k, ref_v = reference_qkv_prep(
            from_bf16_bits(q_bits).reshape(m, HEADS, HEAD_DIM),
            from_bf16_bits(r_bits).reshape(m, HEADS, D_REL),
            *(from_bf16_bits(bits) for bits in prep_inputs),
            slots, positions, from_bf16_bits(cache), from_bf16_bits(cache),
            sliding_window_size=SLIDING_WINDOW, is_sliding=sliding, log_scaling_n_floor=floor,
            qk_clip_thresh=qk_clip, rel_clip_thresh=rel_clip, use_value_norm=value_norm,
        )
        numpy_ref = (ref_q.reshape(m, q_dim), ref_r.reshape(m, r_dim),
                     from_bf16_bits(sink_bits), from_bf16_bits(gate_bits), ref_k, ref_v)
        errors = {}
        for name, actual, expected, oracle in zip(
            ("q_out", "r_out", "sink_out", "gate_out", "k_cache", "v_cache"),
            fused, legacy, numpy_ref, strict=True,
        ):
            actual_bits, expected_bits = download(actual), download(expected)
            np.testing.assert_array_equal(actual_bits, expected_bits, err_msg=f"{case} {name} BF16 bits")
            actual_fp32, expected_fp32 = from_bf16_bits(actual_bits), from_bf16_bits(expected_bits)
            errors[name] = float(np.max(np.abs(actual_fp32 - expected_fp32)))
            assert errors[name] == 0.0, (case, name, errors[name])
            if name in ("sink_out", "gate_out") or (name == "v_cache" and not value_norm):
                np.testing.assert_array_equal(actual_bits, bf16_bits(oracle), err_msg=f"{case} {name} NumPy")
            else:
                # The NumPy oracle uses different FP32 reductions and transcendental routines.
                np.testing.assert_allclose(actual_fp32, oracle, rtol=1 / 128, atol=1e-6,
                                           err_msg=f"{case} {name} NumPy")
        results.append(dict(case, max_abs_err=errors))

    position = PACKED_PREP_MAX_POSITION
    floor = LOG_SCALING_N_FLOOR
    q_value, r_value = 1.0, -0.5
    qrsg = np.zeros((1, PACKED_QRSG_DIM), dtype=np.float32)
    qrsg[:, :q_dim] = q_value
    qrsg[:, q_dim:q_dim + r_dim] = r_value
    packed = upload(bf16_bits(qrsg), False)
    k, v = [upload(np.zeros((1, KV_HEADS, HEAD_DIM), dtype=np.uint16), False) for _ in range(2)]
    q_scale, r_scale = [upload(np.full((1, width), 0x3F80, dtype=np.uint16), False)
                        for width in (q_dim, r_dim)]
    slot, pos = [upload(np.array([value], dtype=np.int32), False) for value in (0, position)]
    outputs = [upload(np.zeros((1, width), dtype=np.uint16), False) for width in (q_dim, r_dim, sink_dim, q_dim)]
    caches = [upload(np.zeros((1, 1, KV_HEADS, HEAD_DIM), dtype=np.uint16), False) for _ in range(2)]
    launch(PACKED_PREP, (1, PACKED_QKV_PREP_GROUPS, 1), (128, 1, 1),
           packed, k, v, q_scale, r_scale, slot, pos, *outputs, *caches,
           1, 1, SLIDING_WINDOW, 0, floor, LOG_SCALING_ALPHA, 64.0, 64.0, RMS_NORM_EPS, 0)

    tau = 1.0 + LOG_SCALING_ALPHA * math.log((np.int64(position) + 1) / floor)
    expected = bf16_bits(np.array([q_value * tau, r_value * tau], dtype=np.float32))
    for name, actual, bits in zip(("q_out", "r_out"), outputs[:2], expected, strict=True):
        np.testing.assert_array_equal(download(actual), bits, err_msg=f"position={position} {name} BF16 bits")
    results.append(dict(m=1, position=position, is_sliding=False, log_scaling_n_floor=floor,
                        expected_bf16_bits=expected.tolist(), max_abs_err=dict(q_out=0.0, r_out=0.0)))
    return results


PACKED_PREP_HOST_WARPS = r"""
#include <cassert>
#include <ucontext.h>
#include "cuda_runtime.h"

dim3_stub blockIdx{}, threadIdx{};
ucontext_t scheduler, lanes[32];
alignas(16) char stacks[32][16384];
float values[32];
float received[32];
int stops[32];

float __shfl_xor_sync(unsigned mask, float value, int offset) {
    assert(mask == UINT32_MAX);
    const unsigned lane = threadIdx.x % 32;
    values[lane] = value;
    stops[lane] = offset;
    swapcontext(&lanes[lane], &scheduler);
    return received[lane ^ offset];
}

template <typename Kernel>
void run_block(Kernel kernel, unsigned threads) {
    static const Kernel* active;
    active = &kernel;
    for (unsigned warp = 0; warp < threads; warp += 32) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            getcontext(&lanes[lane]);
            lanes[lane].uc_stack.ss_sp = stacks[lane];
            lanes[lane].uc_stack.ss_size = sizeof(stacks[lane]);
            lanes[lane].uc_link = &scheduler;
            makecontext(&lanes[lane], +[] {
                (*active)();
                stops[threadIdx.x % 32] = 0;
            }, 0);
        }
        do {
            for (unsigned lane = 0; lane < 32; ++lane) {
                threadIdx.x = warp + lane;
                swapcontext(&scheduler, &lanes[lane]);
                assert(stops[lane] == stops[0]);
            }
            std::copy_n(values, 32, received);
        } while (stops[0] != 0);
    }
}
"""


def check_packed_qkv_prep_host() -> list[dict[str, Any]]:
    stubs = runpy.run_path(str(ROOT / "tests" / "test_inkling_attn_cuda_pack.py"))
    runtime = stubs["CUDA_RUNTIME_STUB"].replace(
        "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }",
        "float __shfl_xor_sync(unsigned, float, int);",
    ).replace("struct uint2", "struct alignas(8) uint2").replace("struct uint4", "struct alignas(16) uint4")
    bf16 = stubs["CUDA_BF16_STUB"].replace("struct __nv_bfloat162", "struct alignas(4) __nv_bfloat162")
    ops = OPS_SOURCE_FILE.read_text(encoding="utf-8")
    start = ops.rindex('extern "C"', 0, ops.index(f" {UNPACK_QRSG}("))
    unpack = ops[start:ops.index("\n}", start) + 2]
    source = [PACKED_PREP_HOST_WARPS, f'#include "{QKV_PREP_SOURCE.name}"',
              "namespace { constexpr int THREADS = 256; }", unpack]
    signatures = {name: args for name, _, args, *_ in (*KERNEL_CONFIGS, *OPS_KERNEL_CONFIGS)}
    c_type = {"*bf16": "__nv_bfloat16*", "*i32": "int32_t*", "i32": "int32_t", "fp32": "float"}
    ffi_type = {"*bf16": ctypes.c_void_p, "*i32": ctypes.c_void_p, "i32": ctypes.c_int32, "fp32": ctypes.c_float}
    names = (PACKED_PREP, LEGACY_PREP, UNPACK_QRSG)
    for name in names:
        params = ", ".join(f"{c_type[kind]} {arg}" for arg, kind in signatures[name])
        args = ", ".join(arg for arg, _ in signatures[name])
        source.append(f"""
extern "C" void launch_{name}(unsigned x, unsigned y, unsigned threads, {params}) {{
    for (blockIdx.x = 0; blockIdx.x < x; ++blockIdx.x) {{
        for (blockIdx.y = 0; blockIdx.y < y; ++blockIdx.y) {{
            run_block([&] {{ {name}({args}); }}, threads);
        }}
    }}
}}
""")

    with tempfile.TemporaryDirectory(prefix="packed-qkv-host-") as temp:
        work = Path(temp)
        (work / "cuda_runtime.h").write_text(runtime)
        (work / "cuda_bf16.h").write_text(bf16)
        cpp, library = work / "packed_qkv.cpp", work / "packed_qkv.so"
        cpp.write_text("\n".join(source))
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-fPIC", "-shared",
            "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
            "-I", str(work), "-I", str(QKV_PREP_SOURCE.parent), str(cpp), "-o", str(library),
        ], check=True)
        host = ctypes.CDLL(str(library))
        functions = {name: getattr(host, f"launch_{name}") for name in names}
        for name, fn in functions.items():
            fn.restype = None
            fn.argtypes = [ctypes.c_uint] * 3 + [ffi_type[kind] for _, kind in signatures[name]]

        def upload(array, unaligned):
            offset = int(unaligned)
            storage = np.empty(array.size + offset, dtype=array.dtype)
            view = storage[offset:].reshape(array.shape)
            assert view.ctypes.data % 16 == offset * array.itemsize
            view[:] = array
            return view

        def launch(name, grid, block, *args):
            # Overlaunch by one row on the host to exercise the explicit M guard.
            functions[name](grid[0] + (name == PACKED_PREP), grid[1], block[0],
                            *(a.ctypes.data if isinstance(a, np.ndarray) else a for a in args))

        return check_packed_qkv_prep(upload, lambda array: array, launch)


def check_packed_qkv_prep_device(driver, fns, ops_kernels, device, stream) -> list[dict[str, Any]]:
    import torch
    from tools.test_inkling_ops_cuda import Driver as OpsDriver

    ops_driver = OpsDriver()
    unpack = ops_driver.load_pack(ops_kernels)[UNPACK_QRSG]

    def upload(array, unaligned):
        source = torch.from_numpy(np.ascontiguousarray(array)).to(device=device)
        if not unaligned:
            assert source.data_ptr() % 16 == 0
            return source
        storage = torch.empty(array.size + 1, device=device, dtype=source.dtype)
        view = storage[1:].reshape(array.shape)
        assert view.data_ptr() % 16 == array.itemsize
        return view.copy_(source)

    def launch(name, grid, block, *args):
        if name == UNPACK_QRSG:
            ops_driver.launch(unpack, grid, block, ctypes.c_void_p(stream), *(
                ctypes.c_int32(a) if isinstance(a, int) else ctypes.c_uint64(a.data_ptr()) for a in args
            ))
        else:
            driver.launch(fns[name], grid, block, 0, list(args), stream)

    return check_packed_qkv_prep(upload, lambda array: array.cpu().numpy(), launch)


def swa_chunk_wrap_inputs(start: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(start, start + 8, dtype=np.int32)
    v_cache = np.zeros((1, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
    oldest_positions = positions - SLIDING_WINDOW + 1
    v_cache[0, oldest_positions % stride] = 1
    return positions, v_cache


def check_swa_chunk_wrap(driver, fns, device, stream, scale) -> list[dict[str, Any]]:
    import torch

    results = []
    for start in SWA_CHUNK_STARTS:
        sequential = None
        for stride, width in (
            (SLIDING_WINDOW, 1),
            (SWA_CHUNK_RING_STRIDE, 1),
            (SWA_CHUNK_RING_STRIDE, BM_Q),
            (SWA_CHUNK_RING_STRIDE, BM20_Q),
        ):
            kernel = "inkling_swa_attn_cuda" if width == 1 else f"inkling_swa_prefill_bm{width}_cuda"
            if kernel not in fns:
                continue
            positions, initial_v = swa_chunk_wrap_inputs(start, stride)
            m = len(positions)
            pos = torch.from_numpy(positions).to(device=device)
            slots = torch.zeros_like(pos)
            v_cache = _np_to_bf16_tensor(initial_v, device)
            k_cache = torch.zeros_like(v_cache)
            q = v_cache.new_zeros((m, HEADS, HEAD_DIM))
            r = v_cache.new_zeros((m, HEADS, D_REL))
            r[:, :, 0] = 1
            k = v_cache.new_zeros((m, KV_HEADS, HEAD_DIM))
            v = torch.full_like(k, -1)
            q_scale, rel_scale = torch.ones_like(q[0]), torch.ones_like(r[0])
            prepared_q, prepared_r, out = torch.empty_like(q), torch.empty_like(r), torch.empty_like(q)
            projection = v_cache.new_zeros((D_REL, REL_EXTENT))
            # Make overwriting any query's oldest key visible in the rounded output.
            projection[0, SLIDING_WINDOW - 1] = 16
            sink, gate = v_cache.new_zeros((m, HEADS)), torch.zeros_like(q)

            g_starts, g_lens = build_prefill_groups([0, m], width) if width != 1 else ([], [])
            group_args = [torch.tensor(x, dtype=torch.int32, device=device) for x in (g_starts, g_lens)]
            step = 1 if stride == SLIDING_WINDOW else m
            for offset in range(0, m, step):
                rows = slice(offset, offset + step)
                driver.launch(
                    fns["inkling_qkv_prep_cuda"], (step, 10, 1), (128, 1, 1), 0,
                    [q[rows], r[rows], k[rows], v[rows], q_scale, rel_scale, slots[rows],
                     pos[rows], prepared_q[rows], prepared_r[rows], k_cache, v_cache,
                     stride, SLIDING_WINDOW, 1, 0, LOG_SCALING_ALPHA,
                     QK_L2_CLIP_THRESHOLD, REL_L2_CLIP_THRESHOLD, RMS_NORM_EPS, 0],
                    stream,
                )
                driver.launch(
                    fns[kernel], (step if width == 1 else len(g_starts), KV_HEADS, 1), (128, 1, 1), 0,
                    [prepared_q[rows], prepared_r[rows], projection, sink[rows], gate[rows],
                     k_cache, v_cache, slots[rows], pos[rows],
                     *(group_args if width != 1 else []), out[rows],
                     stride, SLIDING_WINDOW, REL_EXTENT, scale],
                    stream,
                )
            torch.cuda.synchronize(device)
            output = _bf16_tensor_to_np(out)
            if stride == SLIDING_WINDOW:
                np.testing.assert_array_equal(output, 0.5)
                sequential = output
            else:
                np.testing.assert_array_equal(output, sequential)
                results.append({"start": start, "group": width, "max_abs_err": 0.0})
    return results


def check_swa_bm20_tc(driver, fns, device, stream, scale) -> list[dict[str, Any]]:
    import torch

    rng = np.random.default_rng(3701)
    stride = SWA_CHUNK_RING_STRIDE

    def random_bf16(shape, std):
        return bf16_round(rng.standard_normal(shape, dtype=np.float32) * np.float32(std))

    def cases():
        k = random_bf16((2, stride, KV_HEADS, HEAD_DIM), 0.35)
        v = random_bf16(k.shape, 0.35)
        proj = random_bf16((D_REL, REL_EXTENT), 0.3)
        proj[0, -1] = 10
        for label, seq_starts, slots, pos in bm20_prefill_cases():
            shape = (len(pos), HEADS)
            q = random_bf16((*shape, HEAD_DIM), 0.35)
            r = random_bf16((*shape, D_REL), 0.35)
            r[:, :, 0] = 1
            sink = random_bf16(shape, 1.5)
            sink[pos < BN] = EMPTY_SPLIT_SINK
            gate = random_bf16(q.shape, 0.8)
            for extent in SWA_BM20_TC_REL_EXTENTS:
                yield label, seq_starts, slots, pos, extent, (q, r, proj[:, :extent], sink, gate, k, v)
        for position, dominant_key, logit in SWA_SPLIT_CANCELLATION_CASES:
            data = swa_split_cancellation_inputs(position, dominant_key=dominant_key,
                                                 dominant_logit=logit, stride=stride)
            label = f"cancellation_keys_{position}_{dominant_key}_{logit}"
            yield label, [0, 1], np.zeros(1, np.int32), np.array([position], np.int32), REL_EXTENT, data

    results = []
    for label, seq_starts, slots, pos, extent, data in cases():
        q, r, proj, sink, gate, k, v = data
        ref = reference_inkling_attn(q, r, proj, sink, gate, k, v, slots, pos, is_sliding=True,
                                    rel_extent=extent, scale=scale)
        # A non-null device pointer keeps the launch ABI valid for an unused extent-zero projection.
        proj_arg = proj if extent else np.zeros(1, dtype=np.float32)
        q_t, r_t, p_t, sink_t, gate_t, k_t, v_t = (
            _np_to_bf16_tensor(arr, device) for arr in (q, r, proj_arg, sink, gate, k, v)
        )
        starts, lens = build_prefill_groups(seq_starts, BM20_Q)
        indices = [torch.tensor(a, dtype=torch.int32, device=device) for a in (slots, pos, starts, lens)]
        kv = [k_t, v_t, *indices]
        sizes = [stride, SLIDING_WINDOW, extent]
        block = (128, 1, 1)
        out = torch.full(q.shape, float("nan"), dtype=torch.bfloat16, device=device)
        driver.launch(fns[SWA_BM20_TC_KERNEL], (len(starts), KV_HEADS, 1), block, 0,
                      [q_t, r_t, p_t, sink_t, gate_t, *kv, out, *sizes, scale], stream)
        torch.cuda.synchronize(device)
        direct = _bf16_tensor_to_np(out)
        np.testing.assert_allclose(direct, ref, rtol=SWA_SPLIT_RTOL, atol=SWA_SPLIT_VS_UNSPLIT_ATOL,
                                   equal_nan=False, err_msg=f"{label}, extent={extent}: TC direct")
        small_group_rows = []
        for start, length in zip(starts, lens, strict=True):
            if pos[start:start + length].max() < BN:
                small_group_rows.extend(range(start, start + length))
        for splits in BM20_SPLITS:
            shape = (len(pos), splits, HEADS)
            partials = [torch.full(s, float("nan"), dtype=torch.float32, device=device)
                        for s in ((*shape, HEAD_DIM), shape, shape)]
            driver.launch(fns[SWA_BM20_TC_SPLIT_KERNEL], (len(starts), splits, KV_HEADS), block, 0,
                          [q_t, r_t, p_t, sink_t, *kv, *partials, *sizes, splits, scale], stream)
            merge = fns.get(FAST_MERGE_KERNEL, fns["inkling_global_attn_merge_cuda"])
            out.fill_(float("nan"))
            driver.launch(merge, (len(pos), HEADS // 4, 1), block, 0,
                          [*partials, gate_t, out, splits], stream)
            torch.cuda.synchronize(device)
            merged = _bf16_tensor_to_np(out)
            context = f"{label}, extent={extent}, splits={splits}"
            if label.startswith("cancellation_keys"):
                assert_swa_split_parity(merged, ref, direct, label=context)
            else:
                np.testing.assert_allclose(merged, ref, rtol=SWA_SPLIT_RTOL, atol=SWA_SPLIT_ORACLE_ATOL,
                                           equal_nan=False, err_msg=context)
            if splits > 1 and small_group_rows:
                o, m, l = (tensor.cpu().numpy()[small_group_rows] for tensor in partials)
                np.testing.assert_array_equal(m[:, 0].view(np.uint32), sink[small_group_rows].view(np.uint32))
                np.testing.assert_array_equal(l[:, 0], 1)
                np.testing.assert_array_equal(o[:, 0], 0)
                np.testing.assert_array_equal(l[:, 1:-1], 0)
            results.append({"case": label, "rel_extent": extent, "splits": splits,
                            "max_abs_err": float(np.max(np.abs(merged - ref)))})
    return results


def check_bm20_fast(driver, fns, device, stream, scale, sm_count) -> dict[str, Any]:
    import torch

    rng = np.random.default_rng(1250)
    parity, timings, skipped = [], [], []
    block = (128, 1, 1)
    for is_swa, legacy, fast, stride in (
        (True, "inkling_swa_prefill_bm20_split_cuda", SWA_BM20_FAST_KERNEL, SWA_CHUNK_RING_STRIDE),
        (False, BM20_WEIGHTED_KERNEL, GLOBAL_BM20_FAST_KERNEL, 2080),
    ):
        if fast not in fns or legacy not in fns:
            skipped.extend(name for name in (legacy, fast) if name not in fns)
            continue

        def random_bf16(shape):
            return bf16_round(rng.standard_normal(shape, dtype=np.float32) * np.float32(0.35))

        def inputs(n):
            q = random_bf16((n, HEADS, HEAD_DIM))
            r = random_bf16((n, HEADS, D_REL))
            sink = np.full((n, HEADS), EMPTY_SPLIT_SINK, dtype=np.float32)
            gate = random_bf16(q.shape)
            return q, r, sink, gate

        def prepare(boundaries, slots, positions, data, cache, cache_stride, extent, splits):
            q, r, proj, sink, gate = data
            q_t, r_t, proj_t, sink_t, gate_t = (
                _np_to_bf16_tensor(a, device) for a in
                (q, r, proj if extent else np.zeros(1, np.float32), sink, gate)
            )
            starts, lengths = build_prefill_groups(boundaries, BM20_Q)
            indices = [torch.as_tensor(a, dtype=torch.int32, device=device)
                       for a in (slots, positions, starts, lengths)]
            shape = (len(positions), splits, HEADS)
            partials = [torch.empty(s, dtype=torch.float32, device=device)
                        for s in ((*shape, HEAD_DIM), shape, shape)]
            sizes = [cache_stride, SLIDING_WINDOW] if is_swa else [cache_stride]
            args = [q_t, r_t, proj_t, sink_t, *cache, *indices, *partials, *sizes, extent, splits, scale]

            def launch(name):
                entry = fns[name]
                driver.launch(entry, (len(starts), splits, KV_HEADS), block,
                              entry[0]["shared_memory_bytes"], args, stream)

            return launch, partials, gate_t, lengths

        k, v = (random_bf16((2, stride, KV_HEADS, HEAD_DIM)) for _ in range(2))
        cache = tuple(_np_to_bf16_tensor(a, device) for a in (k, v))
        projection = random_bf16((D_REL, REL_EXTENT))
        overflow_positions, overflow_inputs = bm20_negative_score_overflow_inputs()
        cases = [
            *bm20_weighted_prefill_cases(),
            ("negative_score_overflow", [0, 1], np.zeros_like(overflow_positions), overflow_positions),
        ]
        for label, boundaries, slots, positions in cases:
            q, r, sink, gate = inputs(len(positions))
            case_proj, case_k, case_v, case_cache = projection, k, v, cache
            if label == "cancellation_keys":
                q, r, case_proj, sink, gate, case_k, case_v = bm20_weighted_cancellation_inputs()
                case_cache = tuple(_np_to_bf16_tensor(a, device) for a in (case_k, case_v))
            overflow = label == "negative_score_overflow"
            extents = SWA_BM20_TC_REL_EXTENTS
            split_cases = BM20_SPLITS
            if overflow:
                q, r, case_proj, sink, gate, case_k, case_v = overflow_inputs
                case_cache = tuple(_np_to_bf16_tensor(a, device) for a in (case_k, case_v))
                extents = (0, REL_EXTENT) if is_swa else (0,)
                split_cases = (2,)
            elif label == "cancellation_keys":
                extents = (REL_EXTENT,)
            for extent in extents:
                proj = case_proj[:, :extent]
                with np.errstate(over="ignore"):
                    ref = reference_inkling_attn(q, r, proj, sink, gate, case_k, case_v, slots, positions,
                                                is_sliding=is_swa, rel_extent=extent, scale=scale)
                out = torch.empty_like(_np_to_bf16_tensor(q, device))
                for splits in split_cases:
                    launch, partials, gate_t, lengths = prepare(
                        boundaries, slots, positions, (q, r, proj, sink, gate), case_cache,
                        case_k.shape[1], extent, splits,
                    )
                    errors = {}
                    for name in (legacy, fast):
                        for partial in partials:
                            partial.fill_(float("nan"))
                        out.fill_(float("nan"))
                        launch(name)
                        driver.launch(fns["inkling_global_attn_merge_cuda"],
                                      (len(positions), HEADS // 4, 1), block, 0,
                                      [*partials, gate_t, out, splits], stream)
                        torch.cuda.synchronize(device)
                        actual = _bf16_tensor_to_np(out)
                        if overflow:
                            assert_bm20_overflow_recovery(actual, ref, *(p.cpu().numpy() for p in partials))
                        err = float(np.max(np.abs(actual - ref)))
                        if not err <= BM20_FAST_ORACLE_ATOL:
                            raise AssertionError(f"{name}: {label}, extent={extent}, splits={splits}, max_abs_err={err}")
                        errors[name] = err
                        if splits > 1 and positions[:lengths[0]].max() < BN:
                            o, m, l = (partial[:lengths[0], :-1].cpu().numpy() for partial in partials)
                            np.testing.assert_array_equal(m[:, 0].view(np.uint32),
                                                          sink[:lengths[0]].view(np.uint32))
                            np.testing.assert_array_equal(l[:, 0], 1)
                            np.testing.assert_array_equal(o, 0)
                            np.testing.assert_array_equal(m[:, 1:], -np.inf)
                            np.testing.assert_array_equal(l[:, 1:], 0)
                    parity.append({"kernel": fast, "case": label, "rel_extent": extent,
                                   "splits": splits, "max_abs_err": errors})

        # Time the attention launch alone. Both entries use the same tensors, grid and split policy.
        n = 256
        contexts = tuple(p + 1 for p in SWA_SPLIT_BENCH_POSITIONS) if is_swa else BM20_FAST_GLOBAL_CONTEXTS
        bench_stride = stride if is_swa else max(contexts)
        if not is_swa:
            generator = torch.Generator(device=device).manual_seed(1250)
            cache = tuple(torch.randn((1, bench_stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16,
                                      device=device, generator=generator) for _ in range(2))
        q, r, sink, gate = inputs(n)
        groups = (n + BM20_Q - 1) // BM20_Q
        for context in contexts:
            slots = np.zeros(n, np.int32)
            positions = np.arange(context - n, context, dtype=np.int32)
            splits = (swa_splits_for_width(BM20_Q, groups, context - 1, sm_count) if is_swa
                      else global_attn_splits(groups, context - 1, sm_count))
            launch, _, _, _ = prepare([0, n], slots, positions, (q, r, projection, sink, gate),
                                       cache, bench_stride, REL_EXTENT, splits)
            us = {name: round(_time_us(lambda: launch(name)), 2) for name in (legacy, fast)}
            timings.append({"kernel": fast, "context": context, "T": n, "splits": splits, "us": us})
    return {"parity": parity, "timings": timings, "skipped_kernels": skipped}


def check_fast_merge(driver, fns, device, stream) -> list[dict[str, int]]:
    import torch

    rng = np.random.default_rng(3702)
    results = []
    for splits in FAST_MERGE_SPLITS:
        o, m, l, gate = fast_merge_inputs(rng, splits)
        args = [torch.from_numpy(arr).to(device) for arr in (o, m, l)]
        args.append(_np_to_bf16_tensor(gate, device))
        outputs = []
        for kernel in ("inkling_global_attn_merge_cuda", FAST_MERGE_KERNEL):
            out = torch.full(gate.shape, float("nan"), dtype=torch.bfloat16, device=device)
            driver.launch(fns[kernel], (gate.shape[0], HEADS // 4, 1), (128, 1, 1), 0,
                          [*args, out, splits], stream)
            outputs.append(out)
        torch.cuda.synchronize(device)
        before, after = (_bf16_tensor_to_np(out) for out in outputs)
        if not np.isfinite(after).all():
            raise AssertionError(f"nonfinite merge output for {splits} splits")
        np.testing.assert_array_equal(after.view(np.uint32), before.view(np.uint32),
                                      err_msg=f"fast merge with {splits} splits")
        results.append({"splits": splits, "max_bf16_ulp": 0})
    return results


def execute_device_checks(
    kernels_dir: Path, device_idx: int = 0, *, ops_kernels: Path | None = None,
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    fns = driver.load_pack(kernels_dir)
    rng = np.random.default_rng(20261121)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    def rand_bf16(shape: tuple[int, ...], std: float = 0.35) -> np.ndarray:
        return bf16_round(rng.standard_normal(shape, dtype=np.float32) * np.float32(std))

    results: dict[str, Any] = {
        "mode": "execute",
        "status": "PASS",
        "device": device_idx,
        "sm_count": sm_count,
        "qkv_prep": [],
        "packed_qkv_prep": check_packed_qkv_prep_device(
            driver, fns, ops_kernels or kernels_dir.with_name("inkling_ops_cuda"), device, stream,
        ),
        "swa_attn": [],
        "swa_prefill_bm5": [],
        "swa_prefill_bm20": [],
        "swa_chunk_wrap": [],
        "swa_split": [],
        "global_prefill_bm20": [],
        "global_prefill_bm20_weighted": [],
        "global_prefill_bm80": [],
        "global_attn": [],
        "global_prefill_bm5": [],
        "dspark_attn": [],
        "skipped_kernels": [],
    }

    # 1. inkling_qkv_prep_cuda + inkling_rel_logits_cuda
    for label, is_sliding, stride, positions in (
        ("swa_ring_wrap", True, SLIDING_WINDOW, np.array(SWA_BOUNDARY_POSITIONS, dtype=np.int32)),
        ("swa_extended_ring_wrap", True, SWA_CHUNK_RING_STRIDE, np.array([1023, 1024, 1279, 1280], dtype=np.int32)),
        ("global_log_scaling", False, 10000, np.array(GLOBAL_BOUNDARY_POSITIONS, dtype=np.int32)),
    ):
        m = int(positions.shape[0])
        slots = np.arange(m, dtype=np.int32) % 2
        q_in = rand_bf16((m, HEADS, HEAD_DIM), std=3.0)
        r_in = rand_bf16((m, HEADS, D_REL), std=3.0)
        k_in = rand_bf16((m, KV_HEADS, HEAD_DIM), std=3.0)
        v_in = rand_bf16((m, KV_HEADS, HEAD_DIM), std=1.5)
        q_scale = bf16_round(1.0 + rand_bf16((HEADS, HEAD_DIM), std=0.3))
        rel_scale = bf16_round(1.0 + rand_bf16((HEADS, D_REL), std=0.3))
        rel_proj = rand_bf16((D_REL, REL_EXTENT), std=0.25)

        k_cache_np = np.zeros((2, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
        v_cache_np = np.zeros((2, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
        ref_q, ref_r, ref_kc, ref_vc = reference_qkv_prep(
            q_in, r_in, k_in, v_in, q_scale, rel_scale, slots, positions,
            k_cache_np, v_cache_np,
            sliding_window_size=SLIDING_WINDOW,
            is_sliding=is_sliding,
        )
        ref_rl = bf16_round((ref_r.astype(np.float64) @ rel_proj.astype(np.float64)).astype(np.float32))

        q_out = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        r_out = torch.empty((m, HEADS, D_REL), dtype=torch.bfloat16, device=device)
        k_cache = torch.zeros((2, stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        v_cache = torch.zeros((2, stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        driver.launch(
            fns["inkling_qkv_prep_cuda"],
            (m, 10, 1),
            (128, 1, 1),
            0,
            [
                _np_to_bf16_tensor(q_in, device),
                _np_to_bf16_tensor(r_in, device),
                _np_to_bf16_tensor(k_in, device),
                _np_to_bf16_tensor(v_in, device),
                _np_to_bf16_tensor(q_scale, device),
                _np_to_bf16_tensor(rel_scale, device),
                torch.from_numpy(slots).to(device=device),
                torch.from_numpy(positions).to(device=device),
                q_out,
                r_out,
                k_cache,
                v_cache,
                stride,
                SLIDING_WINDOW,
                1 if is_sliding else 0,
                LOG_SCALING_N_FLOOR,
                LOG_SCALING_ALPHA,
                QK_L2_CLIP_THRESHOLD,
                REL_L2_CLIP_THRESHOLD,
                RMS_NORM_EPS,
                1,
            ],
            stream,
        )
        rel_logits_out = torch.empty((m, HEADS, REL_EXTENT), dtype=torch.bfloat16, device=device)
        driver.launch(
            fns["inkling_rel_logits_cuda"],
            (m, HEADS, REL_EXTENT // 128),
            (128, 1, 1),
            0,
            [r_out, _np_to_bf16_tensor(rel_proj, device), rel_logits_out, REL_EXTENT],
            stream,
        )
        torch.cuda.synchronize(device)

        q_err = float(np.max(np.abs(_bf16_tensor_to_np(q_out) - ref_q)))
        r_err = float(np.max(np.abs(_bf16_tensor_to_np(r_out) - ref_r)))
        k_err = float(np.max(np.abs(_bf16_tensor_to_np(k_cache) - ref_kc)))
        v_err = float(np.max(np.abs(_bf16_tensor_to_np(v_cache) - ref_vc)))
        rl_err = float(np.max(np.abs(_bf16_tensor_to_np(rel_logits_out) - ref_rl)))
        for name_e, val_e in (("q", q_err), ("r", r_err), ("k_cache", k_err), ("v_cache", v_err), ("rel_logits", rl_err)):
            if val_e > MAX_ABS_TOL_PREP:
                raise AssertionError(f"qkv_prep {label} {name_e}: max_abs_err={val_e}")
        results["qkv_prep"].append({
            "case": label,
            "q_err": round(q_err, 6),
            "r_err": round(r_err, 6),
            "k_cache_err": round(k_err, 6),
            "v_cache_err": round(v_err, 6),
            "rel_logits_err": round(rl_err, 6),
        })

    # 2. inkling_swa_attn_cuda across T in {1, 4, 8, 256} and SWA ring boundaries
    swa_k_np = rand_bf16((2, SLIDING_WINDOW, KV_HEADS, HEAD_DIM), std=0.35)
    swa_v_np = rand_bf16((2, SLIDING_WINDOW, KV_HEADS, HEAD_DIM), std=0.35)
    rel_proj_np = rand_bf16((D_REL, REL_EXTENT), std=0.25)
    swa_k_t = _np_to_bf16_tensor(swa_k_np, device)
    swa_v_t = _np_to_bf16_tensor(swa_v_np, device)
    rel_proj_t = _np_to_bf16_tensor(rel_proj_np, device)

    for label, positions in (
        ("boundaries_wrap", np.array(SWA_BOUNDARY_POSITIONS, dtype=np.int32)),
        ("T1_wrapped", np.array([1500], dtype=np.int32)),
        ("T4_verify", np.array([1022, 1023, 1024, 1025], dtype=np.int32)),
        ("T8_verify", np.arange(1020, 1028, dtype=np.int32)),
        ("T256_prefill", np.arange(900, 1156, dtype=np.int32)),
    ):
        m = int(positions.shape[0])
        slots = np.arange(m, dtype=np.int32) % 2
        q_np = rand_bf16((m, HEADS, HEAD_DIM), std=0.35)
        r_np = rand_bf16((m, HEADS, D_REL), std=0.35)
        sink_np = rand_bf16((m, HEADS), std=1.5)
        gate_np = rand_bf16((m, HEADS, HEAD_DIM), std=0.8)
        ref = reference_inkling_attn(
            q_np, r_np, rel_proj_np, sink_np, gate_np, swa_k_np, swa_v_np, slots, positions,
            is_sliding=True,
        )
        out_t = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        q_t = _np_to_bf16_tensor(q_np, device)
        r_t = _np_to_bf16_tensor(r_np, device)
        sink_t = _np_to_bf16_tensor(sink_np, device)
        gate_t = _np_to_bf16_tensor(gate_np, device)
        slots_t = torch.from_numpy(slots).to(device=device)
        pos_t = torch.from_numpy(positions).to(device=device)

        def run_swa():
            driver.launch(
                fns["inkling_swa_attn_cuda"],
                (m, KV_HEADS, 1),
                (128, 1, 1),
                0,
                [
                    q_t, r_t, rel_proj_t, sink_t, gate_t, swa_k_t, swa_v_t,
                    slots_t, pos_t, out_t, SLIDING_WINDOW, SLIDING_WINDOW, REL_EXTENT, scale,
                ],
                stream,
            )

        run_swa()
        torch.cuda.synchronize(device)
        err = float(np.max(np.abs(_bf16_tensor_to_np(out_t) - ref)))
        if err > MAX_ABS_TOL_BF16:
            raise AssertionError(f"swa_attn {label}: max_abs_err={err}")
        us = _time_us(run_swa)
        results["swa_attn"].append({"case": label, "m": m, "max_abs_err": round(err, 6), "us": round(us, 2)})

    bm20_proj = rel_proj_np.copy()
    bm20_proj[0, REL_EXTENT - 1] = 10.0
    projections = {
        BM_Q: (rel_proj_np, rel_proj_t),
        BM20_Q: (bm20_proj, _np_to_bf16_tensor(bm20_proj, device)),
    }
    projections[BM80_Q] = projections[BM20_Q]

    def prefill_inputs(m, group_size):
        q = rand_bf16((m, HEADS, HEAD_DIM), std=0.35)
        r = rand_bf16((m, HEADS, D_REL), std=0.35)
        sink = rand_bf16((m, HEADS), std=1.5)
        gate = rand_bf16((m, HEADS, HEAD_DIM), std=0.8)
        if group_size in (BM20_Q, BM80_Q):
            r[:, :, 0] = 1.0  # Emphasize the distance-1023 key on either side of the ring wrap.
            sink[::5, :] = 8.0
        return q, r, sink, gate

    # Grouped SWA prefill.
    bm5_swa_cases = [
        (f"qlen_{ql}_causal", [0, ql], np.zeros((ql,), dtype=np.int32), np.arange(100, 100 + ql, dtype=np.int32))
        for ql in range(1, BM_Q + 1)
    ] + [
        (
            "ring_wrap_bm5",
            [0, 5],
            np.zeros((5,), dtype=np.int32),
            np.array([1022, 1023, 1024, 1025, 1026], dtype=np.int32),
        ),
        (
            "multi_slot_batch",
            [0, 7, 12],
            np.array([0] * 7 + [1] * 5, dtype=np.int32),
            np.array([98, 99, 100, 101, 102, 103, 104, 1022, 1023, 1024, 1025, 1026], dtype=np.int32),
        ),
        (
            "T256_prefill_bm5",
            [0, 256],
            np.zeros((256,), dtype=np.int32),
            np.arange(900, 1156, dtype=np.int32),
        ),
    ]
    for group_size in (BM_Q, BM20_Q):
        kernel_name = f"inkling_swa_prefill_bm{group_size}_cuda"
        if kernel_name not in fns:
            results["skipped_kernels"].append(kernel_name)
            continue
        projection_np, projection_t = projections[group_size]
        swa_cases = bm5_swa_cases if group_size == BM_Q else bm20_prefill_cases()
        for label, seq_starts, slots, positions in swa_cases:
            m = int(positions.shape[0])
            g_starts, g_lens = build_prefill_groups(seq_starts, group_size)
            num_groups = len(g_starts)
            q_np, r_np, sink_np, gate_np = prefill_inputs(m, group_size)
            ref = reference_inkling_attn(
                q_np, r_np, projection_np, sink_np, gate_np, swa_k_np, swa_v_np, slots, positions,
                is_sliding=True,
            )
            out_t = torch.full((m, HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
            q_t = _np_to_bf16_tensor(q_np, device)
            r_t = _np_to_bf16_tensor(r_np, device)
            sink_t = _np_to_bf16_tensor(sink_np, device)
            gate_t = _np_to_bf16_tensor(gate_np, device)
            slots_t = torch.from_numpy(slots).to(device=device)
            pos_t = torch.from_numpy(positions).to(device=device)
            gs_t = torch.tensor(g_starts, dtype=torch.int32, device=device)
            gl_t = torch.tensor(g_lens, dtype=torch.int32, device=device)

            def run_swa_prefill():
                driver.launch(
                    fns[kernel_name],
                    (num_groups, KV_HEADS, 1),
                    (128, 1, 1),
                    0,
                    [
                        q_t, r_t, projection_t, sink_t, gate_t, swa_k_t, swa_v_t,
                        slots_t, pos_t, gs_t, gl_t, out_t,
                        SLIDING_WINDOW, SLIDING_WINDOW, REL_EXTENT, scale,
                    ],
                    stream,
                )

            run_swa_prefill()
            torch.cuda.synchronize(device)
            err = float(np.max(np.abs(_bf16_tensor_to_np(out_t) - ref)))
            if not err <= MAX_ABS_TOL_BF16:
                raise AssertionError(f"{kernel_name} {label}: max_abs_err={err}")
            us = _time_us(run_swa_prefill)
            results[f"swa_prefill_bm{group_size}"].append({
                "case": label,
                "m": m,
                "num_groups": num_groups,
                "max_abs_err": round(err, 6),
                "us": round(us, 2),
            })

    results["swa_chunk_wrap"] = check_swa_chunk_wrap(driver, fns, device, stream, scale)

    # 3. inkling_global_attn_split_cuda + inkling_global_attn_merge_cuda
    g_stride = 9216
    gk_np = rand_bf16((1, g_stride, KV_HEADS, HEAD_DIM), std=0.35)
    gv_np = rand_bf16((1, g_stride, KV_HEADS, HEAD_DIM), std=0.35)
    gk_t = _np_to_bf16_tensor(gk_np, device)
    gv_t = _np_to_bf16_tensor(gv_np, device)

    for label, positions, splits_list in (
        ("boundaries_pos_gt_8192", np.array(GLOBAL_BOUNDARY_POSITIONS, dtype=np.int32), (1, 4, 8)),
        ("T1_decode_9000", np.array([9000], dtype=np.int32), SPLIT_SWEEP),
        ("T8_verify_8195", np.arange(8188, 8196, dtype=np.int32), (1, 4, 8)),
        ("T256_prefill_2048", np.arange(1792, 2048, dtype=np.int32), (1, 4)),
    ):
        m = int(positions.shape[0])
        slots = np.zeros((m,), dtype=np.int32)
        q_np = rand_bf16((m, HEADS, HEAD_DIM), std=0.35)
        r_np = rand_bf16((m, HEADS, D_REL), std=0.35)
        sink_np = rand_bf16((m, HEADS), std=1.5)
        gate_np = rand_bf16((m, HEADS, HEAD_DIM), std=0.8)
        ref = reference_inkling_attn(
            q_np, r_np, rel_proj_np, sink_np, gate_np, gk_np, gv_np, slots, positions,
            is_sliding=False,
        )
        q_t = _np_to_bf16_tensor(q_np, device)
        r_t = _np_to_bf16_tensor(r_np, device)
        sink_t = _np_to_bf16_tensor(sink_np, device)
        gate_t = _np_to_bf16_tensor(gate_np, device)
        slots_t = torch.from_numpy(slots).to(device=device)
        pos_t = torch.from_numpy(positions).to(device=device)

        for splits in splits_list:
            p_o = torch.empty((m, splits, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
            p_m = torch.empty((m, splits, HEADS), dtype=torch.float32, device=device)
            p_l = torch.empty((m, splits, HEADS), dtype=torch.float32, device=device)
            out_t = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)

            def run_global(s=splits):
                driver.launch(
                    fns["inkling_global_attn_split_cuda"],
                    (m, s, KV_HEADS),
                    (128, 1, 1),
                    0,
                    [
                        q_t, r_t, rel_proj_t, sink_t, gk_t, gv_t, slots_t, pos_t,
                        p_o, p_m, p_l, g_stride, REL_EXTENT, s, scale,
                    ],
                    stream,
                )
                driver.launch(
                    fns["inkling_global_attn_merge_cuda"],
                    (m, HEADS // 4, 1),
                    (128, 1, 1),
                    0,
                    [p_o, p_m, p_l, gate_t, out_t, s],
                    stream,
                )

            run_global()
            torch.cuda.synchronize(device)
            err = float(np.max(np.abs(_bf16_tensor_to_np(out_t) - ref)))
            if err > MAX_ABS_TOL_BF16:
                raise AssertionError(f"global_attn {label} splits={splits}: max_abs_err={err}")
            us = _time_us(run_global)
            results["global_attn"].append({
                "case": label,
                "m": m,
                "splits": splits,
                "max_abs_err": round(err, 6),
                "us": round(us, 2),
            })

    # Grouped global prefill with the production merge kernel.
    gk2_np = rand_bf16((2, g_stride, KV_HEADS, HEAD_DIM), std=0.35)
    gv2_np = rand_bf16((2, g_stride, KV_HEADS, HEAD_DIM), std=0.35)
    gk2_t = _np_to_bf16_tensor(gk2_np, device)
    gv2_t = _np_to_bf16_tensor(gv2_np, device)

    bm5_global_cases = [
        (
            f"qlen_{ql}_causal",
            [0, ql],
            np.zeros((ql,), dtype=np.int32),
            np.arange(100, 100 + ql, dtype=np.int32),
            (1, 4),
        )
        for ql in range(1, BM_Q + 1)
    ] + [
        (
            "dist1024_empty_splits",
            [0, 6],
            np.zeros((6,), dtype=np.int32),
            np.array([0, 1, 1023, 1024, 1055, 1299], dtype=np.int32),
            (1, 4, 8),
        ),
        (
            "multi_slot_batch",
            [0, 7, 13],
            np.array([0] * 7 + [1] * 6, dtype=np.int32),
            np.array([100, 101, 102, 103, 104, 105, 106, 1022, 1023, 1024, 1025, 1026, 1027], dtype=np.int32),
            (1, 4),
        ),
        (
            "T256_prefill_2048_bm5",
            [0, 256],
            np.zeros((256,), dtype=np.int32),
            np.arange(1792, 2048, dtype=np.int32),
            (1, bm5_global_attn_splits(len(build_bm5_groups([0, 256])[0]), 2047, sm_count)),
        ),
    ]
    for group_size, use_weighted, global_cases in (
        (BM_Q, False, ((*case, REL_EXTENT) for case in bm5_global_cases)),
        (BM20_Q, False, ((*case, BM20_SPLITS, REL_EXTENT) for case in bm20_prefill_cases())),
        (BM80_Q, False, ((*case, BM80_SPLITS, REL_EXTENT) for case in bm80_prefill_cases())),
        (BM20_Q, True, ((*case, BM20_WEIGHTED_SPLITS, extent)
                       for case, extent in product(bm20_weighted_prefill_cases(), BM20_WEIGHTED_REL_EXTENTS))),
    ):
        kernel_name = BM20_WEIGHTED_KERNEL if use_weighted else f"inkling_global_prefill_bm{group_size}_cuda"
        if kernel_name not in fns:
            results["skipped_kernels"].append(kernel_name)
            continue
        entry = fns[kernel_name]
        spec, _ = entry
        saved_rng_state = rng.bit_generator.state if use_weighted else None
        if saved_rng_state is not None:
            rng.bit_generator.state = np.random.default_rng(20261123).bit_generator.state
        for label, seq_starts, slots, positions, splits_list, rel_extent in global_cases:
            projection_np, projection_t = projections[group_size]
            key_np, value_np = gk2_np, gv2_np
            key_t, value_t = gk2_t, gv2_t
            stride = g_stride
            if label == "sparse_slots":
                stride = 80
                shape = (int(slots.max()) + 1, stride, KV_HEADS, HEAD_DIM)
                key_np, value_np = rand_bf16(shape), rand_bf16(shape)
                key_t, value_t = (_np_to_bf16_tensor(x, device) for x in (key_np, value_np))
            m = int(positions.shape[0])
            g_starts, g_lens = build_prefill_groups(seq_starts, group_size)
            num_groups = len(g_starts)
            q_np, r_np, sink_np, gate_np = prefill_inputs(m, group_size)
            if use_weighted and positions[:g_lens[0]].max() < BN:
                sink_np[:g_lens[0]] = EMPTY_SPLIT_SINK
            if label == "cancellation_keys":
                q_np, r_np, projection_np, sink_np, gate_np, key_np, value_np = bm20_weighted_cancellation_inputs()
                stride = key_np.shape[1]
                projection_t, key_t, value_t = (_np_to_bf16_tensor(x, device) for x in (projection_np, key_np, value_np))
            ref = reference_inkling_attn(
                q_np, r_np, projection_np, sink_np, gate_np, key_np, value_np, slots, positions,
                is_sliding=False, rel_extent=rel_extent,
            )
            q_t = _np_to_bf16_tensor(q_np, device)
            r_t = _np_to_bf16_tensor(r_np, device)
            sink_t = _np_to_bf16_tensor(sink_np, device)
            gate_t = _np_to_bf16_tensor(gate_np, device)
            slots_t = torch.from_numpy(slots).to(device=device)
            pos_t = torch.from_numpy(positions).to(device=device)
            gs_t = torch.tensor(g_starts, dtype=torch.int32, device=device)
            gl_t = torch.tensor(g_lens, dtype=torch.int32, device=device)

            for splits in splits_list:
                p_o = torch.full((m, splits, HEADS, HEAD_DIM), float("nan"), dtype=torch.float32, device=device)
                p_m = torch.full((m, splits, HEADS), float("nan"), dtype=torch.float32, device=device)
                p_l = torch.full((m, splits, HEADS), float("nan"), dtype=torch.float32, device=device)
                out_t = torch.full((m, HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)

                def run_global_prefill(s=splits):
                    driver.launch(
                        entry,
                        (num_groups, s, KV_HEADS),
                        (spec["num_warps"] * 32, 1, 1),
                        spec["shared_memory_bytes"],
                        [
                            q_t, r_t, projection_t, sink_t, key_t, value_t, slots_t, pos_t,
                            gs_t, gl_t, p_o, p_m, p_l, stride, rel_extent, s, scale,
                        ],
                        stream,
                    )
                    driver.launch(
                        fns["inkling_global_attn_merge_cuda"],
                        (m, HEADS // 4, 1),
                        (128, 1, 1),
                        0,
                        [p_o, p_m, p_l, gate_t, out_t, s],
                        stream,
                    )

                run_global_prefill()
                torch.cuda.synchronize(device)
                err = float(np.max(np.abs(_bf16_tensor_to_np(out_t) - ref)))
                tol = 2e-4 if label == "cancellation_keys" else MAX_ABS_TOL_BF16
                if not err <= tol:
                    raise AssertionError(f"{kernel_name} {label} splits={splits}: max_abs_err={err}")
                if group_size in (BM20_Q, BM80_Q) and splits > 1 and positions[:g_lens[0]].max() < BN:
                    # The short slot has only one KV tile. Splits 1..s-2 are
                    # empty and split 0 owns the sink even when it owns no tile.
                    rows = slice(0, g_lens[0])
                    np.testing.assert_array_equal(p_l[rows, 0].cpu().numpy(), 1)
                    sink_max = p_m[rows, 0].cpu().numpy()
                    if use_weighted:
                        np.testing.assert_array_equal(sink_max, sink_np[rows])
                    else:
                        np.testing.assert_allclose(sink_max, sink_np[rows], atol=1e-6)
                    np.testing.assert_array_equal(p_l[rows, 1:-1].cpu().numpy(), 0)
                    np.testing.assert_array_equal(p_m[rows, 1:-1].cpu().numpy(), -np.inf)
                    np.testing.assert_array_equal(p_o[rows, :-1].cpu().numpy(), 0)
                us = _time_us(run_global_prefill)
                result_key = "global_prefill_bm20_weighted" if use_weighted else f"global_prefill_bm{group_size}"
                results[result_key].append({
                    "case": label,
                    "m": m,
                    "num_groups": num_groups,
                    "splits": splits,
                    "rel_extent": rel_extent,
                    "max_abs_err": round(err, 6),
                    "us": round(us, 2),
                })
        if saved_rng_state is not None:
            rng.bit_generator.state = saved_rng_state

    # 4. dspark_ctx_kv_rope_cache_cuda + dspark_bidir_block_attn_cuda
    for is_sliding, stride, ctx_lens in (
        (True, SLIDING_WINDOW, np.array([0, 37, 1024, 1300], dtype=np.int32)),
        (False, 2048, np.array([0, 33, 1024, 1500], dtype=np.int32)),
    ):
        batch = int(ctx_lens.shape[0])
        slots = np.arange(batch, dtype=np.int32)
        k_norm_ctx_w = bf16_round(1.0 + rand_bf16((HEAD_DIM,), std=0.1))
        q_norm_w = bf16_round(1.0 + rand_bf16((HEAD_DIM,), std=0.1))
        k_norm_w = bf16_round(1.0 + rand_bf16((HEAD_DIM,), std=0.1))

        dk_cache_np = np.zeros((batch, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
        dv_cache_np = np.zeros((batch, stride, KV_HEADS, HEAD_DIM), dtype=np.float32)
        dk_cache_t = torch.zeros((batch, stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        dv_cache_t = torch.zeros((batch, stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)

        ctx_slots_list, ctx_pos_list = [], []
        for req in range(batch):
            clen = int(ctx_lens[req])
            start = max(0, clen - SLIDING_WINDOW) if is_sliding else 0
            for p in range(start, clen):
                ctx_slots_list.append(req)
                ctx_pos_list.append(p)
        if ctx_slots_list:
            m_ctx = len(ctx_slots_list)
            ctx_slots_np = np.array(ctx_slots_list, dtype=np.int32)
            ctx_pos_np = np.array(ctx_pos_list, dtype=np.int32)
            k_ctx_np = rand_bf16((m_ctx, KV_HEADS, HEAD_DIM), std=0.4)
            v_ctx_np = rand_bf16((m_ctx, KV_HEADS, HEAD_DIM), std=0.4)
            dk_cache_np, dv_cache_np = reference_dspark_ctx_kv_cache(
                k_ctx_np, v_ctx_np, k_norm_ctx_w, ctx_slots_np, ctx_pos_np,
                dk_cache_np, dv_cache_np, is_sliding=is_sliding,
            )
            driver.launch(
                fns["dspark_ctx_kv_rope_cache_cuda"],
                (m_ctx, 2, 1),
                (128, 1, 1),
                0,
                [
                    _np_to_bf16_tensor(k_ctx_np, device),
                    _np_to_bf16_tensor(v_ctx_np, device),
                    _np_to_bf16_tensor(k_norm_ctx_w, device),
                    torch.from_numpy(ctx_slots_np).to(device=device),
                    torch.from_numpy(ctx_pos_np).to(device=device),
                    dk_cache_t,
                    dv_cache_t,
                    stride,
                    SLIDING_WINDOW,
                    1 if is_sliding else 0,
                    DSPARK_ROPE_THETA,
                    RMS_NORM_EPS,
                ],
                stream,
            )
            torch.cuda.synchronize(device)
            got_k = _bf16_tensor_to_np(dk_cache_t)
            k_diff = np.abs(got_k - dk_cache_np)
            k_tol = np.maximum(
                MAX_ABS_TOL_PREP,
                2.01 * np.maximum(np.abs(dk_cache_np), np.abs(got_k)) / 128.0,
            )
            kc_err = float(np.max(k_diff))
            vc_err = float(np.max(np.abs(_bf16_tensor_to_np(dv_cache_t) - dv_cache_np)))
            if bool(np.any(k_diff > k_tol)) or vc_err > MAX_ABS_TOL_PREP:
                raise AssertionError(
                    f"dspark ctx cache sliding={is_sliding}: k_err={kc_err}, v_err={vc_err}"
                )

        q_np = rand_bf16((batch, DSPARK_BLOCK_LEN, HEADS, HEAD_DIM), std=0.4)
        bk_np = rand_bf16((batch, DSPARK_BLOCK_LEN, KV_HEADS, HEAD_DIM), std=0.4)
        bv_np = rand_bf16((batch, DSPARK_BLOCK_LEN, KV_HEADS, HEAD_DIM), std=0.4)
        ref_dspark = reference_dspark_bidir_block_attn(
            q_np, bk_np, bv_np, q_norm_w, k_norm_w, dk_cache_np, dv_cache_np,
            slots, ctx_lens, is_sliding=is_sliding,
        )
        out_t = torch.empty((batch, DSPARK_BLOCK_LEN, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        q_t = _np_to_bf16_tensor(q_np, device)
        bk_t = _np_to_bf16_tensor(bk_np, device)
        bv_t = _np_to_bf16_tensor(bv_np, device)
        qnw_t = _np_to_bf16_tensor(q_norm_w, device)
        knw_t = _np_to_bf16_tensor(k_norm_w, device)
        slots_t = torch.from_numpy(slots).to(device=device)
        lens_t = torch.from_numpy(ctx_lens).to(device=device)

        def run_dspark():
            driver.launch(
                fns["dspark_bidir_block_attn_cuda"],
                (batch, 2, KV_HEADS),
                (128, 1, 1),
                0,
                [
                    q_t, bk_t, bv_t, qnw_t, knw_t, dk_cache_t, dv_cache_t,
                    slots_t, lens_t, out_t, stride, SLIDING_WINDOW,
                    1 if is_sliding else 0, DSPARK_BLOCK_LEN,
                    DSPARK_ROPE_THETA, RMS_NORM_EPS, scale,
                ],
                stream,
            )

        run_dspark()
        torch.cuda.synchronize(device)
        err = float(np.max(np.abs(_bf16_tensor_to_np(out_t) - ref_dspark)))
        if err > MAX_ABS_TOL_BF16:
            raise AssertionError(f"dspark bidir sliding={is_sliding}: max_abs_err={err}")
        us = _time_us(run_dspark)
        results["dspark_attn"].append({
            "is_sliding": is_sliding,
            "batch": batch,
            "ctx_lens": ctx_lens.tolist(),
            "max_abs_err": round(err, 6),
            "us": round(us, 2),
        })

    for stride in SWA_SPLIT_RING_STRIDES:
        if stride == SLIDING_WINDOW:
            cache_np = swa_k_np, swa_v_np
            cache_t = swa_k_t, swa_v_t
        else:
            cache_shape = (2, stride, KV_HEADS, HEAD_DIM)
            cache_np = rand_bf16(cache_shape, std=0.35), rand_bf16(cache_shape, std=0.35)
            cache_t = tuple(_np_to_bf16_tensor(x, device) for x in cache_np)

        bench_cases = [
            (np.arange(pos - t + 1, pos + 1, dtype=np.int32), np.zeros(t, dtype=np.int32), [0, t], True, None)
            for pos in SWA_SPLIT_BENCH_POSITIONS for t in swa_bench_tokens(BM20_Q)
        ]
        edge_case = (
            np.array([0, -1, 2, 2**31 - 1], dtype=np.int32),
            np.array([0, 0, -1, 1], dtype=np.int32), [0, 3, 4], False, None,
        )
        cancellation_cases = [
            (np.array([pos], dtype=np.int32), np.zeros(1, dtype=np.int32), [0, 1], False, (dominant_key, logit))
            for pos, dominant_key, logit in SWA_SPLIT_CANCELLATION_CASES
        ]
        for positions, slots, boundaries, timed, cancellation in [*bench_cases, edge_case, *cancellation_cases]:
            m = len(positions)
            max_pos = int(positions.max())
            cancellation_case = None
            if cancellation is None:
                q_np, r_np, sink_np, gate_np = prefill_inputs(m, BM_Q)
                proj_np, proj_t = rel_proj_np, rel_proj_t
                k_np, v_np = cache_np
                k_t, v_t = cache_t
            else:
                dominant_key, dominant_logit = cancellation
                cancellation_case = "cancellation_key" if dominant_key else "cancellation_sink"
                q_np, r_np, proj_np, sink_np, gate_np, k_np, v_np = swa_split_cancellation_inputs(
                    max_pos, dominant_key=dominant_key, dominant_logit=dominant_logit, stride=stride,
                )
                proj_t, k_t, v_t = (_np_to_bf16_tensor(x, device) for x in (proj_np, k_np, v_np))
            ref = reference_inkling_attn(
                q_np, r_np, proj_np, sink_np, gate_np, k_np, v_np, slots, positions,
                is_sliding=True,
            )
            q_t, r_t, sink_t, gate_t = (
                _np_to_bf16_tensor(x, device) for x in (q_np, r_np, sink_np, gate_np)
            )
            slots_t = torch.from_numpy(slots).to(device=device)
            pos_t = torch.from_numpy(positions).to(device=device)
            for kernel, direct_kernel, width in SWA_SPLIT_KERNELS:
                if timed and m not in swa_bench_tokens(width):
                    continue
                if kernel not in fns:
                    if kernel not in results["skipped_kernels"]:
                        results["skipped_kernels"].append(kernel)
                    continue
                groups = m
                group_args = []
                if width > 1:
                    starts, lens = build_prefill_groups(boundaries, width)
                    groups = len(starts)
                    group_args = [torch.tensor(x, dtype=torch.int32, device=device) for x in (starts, lens)]
                if cancellation is not None:
                    splits = 2
                else:
                    splits = swa_splits_for_width(width, groups, max_pos, sm_count) if timed else 8
                shape = (m, splits, HEADS)
                partials = [
                    torch.full(s, float("nan"), dtype=torch.float32, device=device)
                    for s in ((*shape, HEAD_DIM), shape, shape)
                ]
                out = torch.full_like(q_t, float("nan"))
                direct = torch.full_like(q_t, float("nan"))
                kv_args = [k_t, v_t, slots_t, pos_t, *group_args]
                sizes = [stride, SLIDING_WINDOW, REL_EXTENT]

                def run_split_swa():
                    driver.launch(
                        fns[kernel], (groups, splits, KV_HEADS), (128, 1, 1), 0,
                        [q_t, r_t, proj_t, sink_t, *kv_args, *partials, *sizes, splits, scale],
                        stream,
                    )
                    driver.launch(
                        fns["inkling_global_attn_merge_cuda"], (m, HEADS // 4, 1), (128, 1, 1), 0,
                        [*partials, gate_t, out, splits], stream,
                    )

                def run_direct_swa():
                    driver.launch(
                        fns[direct_kernel], (groups, KV_HEADS, 1), (128, 1, 1), 0,
                        [q_t, r_t, proj_t, sink_t, gate_t, *kv_args, direct, *sizes, scale],
                        stream,
                    )

                run_split_swa()
                run_direct_swa()
                torch.cuda.synchronize(device)
                actual, baseline = (_bf16_tensor_to_np(x) for x in (out, direct))
                label = f"{kernel}, T={m}, pos={max_pos}, stride={stride}, splits={splits}"
                if cancellation_case is not None:
                    label = f"{label}, {cancellation_case}, dominant_logit={dominant_logit}"
                split_error, unsplit_delta = assert_swa_split_parity(actual, ref, baseline, label=label)
                result = {
                    "kernel": kernel, "T": m, "max_position": max_pos, "ring_stride": stride,
                    "splits": splits, "max_abs_err": split_error,
                    "max_abs_delta_vs_unsplit": unsplit_delta,
                }
                if timed:
                    result["split_merge_us"] = round(_time_us(run_split_swa), 2)
                    result["unsplit_us"] = round(_time_us(run_direct_swa), 2)
                if cancellation_case is not None:
                    result["case"] = cancellation_case
                    result["dominant_logit"] = dominant_logit
                results["swa_split"].append(result)

    if SWA_BM20_TC_KERNEL in fns and SWA_BM20_TC_SPLIT_KERNEL in fns:
        results["swa_bm20_tc"] = check_swa_bm20_tc(driver, fns, device, stream, scale)
    else:
        results["skipped_kernels"].extend(
            name for name in (SWA_BM20_TC_KERNEL, SWA_BM20_TC_SPLIT_KERNEL) if name not in fns
        )
    results["bm20_fast"] = check_bm20_fast(driver, fns, device, stream, scale, sm_count)
    results["skipped_kernels"].extend(results["bm20_fast"].pop("skipped_kernels"))
    if FAST_MERGE_KERNEL in fns:
        results["fast_merge"] = check_fast_merge(driver, fns, device, stream)
    else:
        results["skipped_kernels"].append(FAST_MERGE_KERNEL)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=None,
        help="directory built by tools/inkling_attn_cuda.py",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA parity and microbenchmark checks (default: dry run)",
    )
    mode.add_argument("--host-check", action="store_true", help="run C++ packed QKV parity on the CPU")
    parser.add_argument("--ops-kernels", type=Path, help="inkling_ops_cuda pack for the legacy unpack")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    args = parser.parse_args(argv)
    if args.host_check:
        checks = check_packed_qkv_prep_host()
        print(json.dumps({"mode": "host-check", "status": "PASS", "packed_qkv_prep": checks}, indent=2))
        return 0
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    report = execute_device_checks(args.kernels, args.device, ops_kernels=args.ops_kernels)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
