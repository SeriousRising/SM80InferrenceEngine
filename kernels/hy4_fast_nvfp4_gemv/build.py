#!/usr/bin/env python3
"""Offline SM80 builder and zero-spill auditor for the additive hy4_fast_nvfp4_gemv pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

DEFAULT_OUT = ROOT / ".local" / "hillclimb-hy4" / "hy4_fast_nvfp4_gemv"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"
NATIVE_GRID = "(M,B,N)"
MAX_REGISTERS = 64

NVFP4_MOE_GEMV_FAST = "hy4_nvfp4_moe_gemv_fast"
NVFP4_MOE_GATE_UP_SWIGLU_FAST = "hy4_nvfp4_moe_gate_up_swiglu_fast"
NVFP4_GROUP_EXPERTS_FAST = "hy4_nvfp4_group_experts_fast"
NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_FAST = "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast"
NVFP4_MOE_GROUPED_GEMV_FAST = "hy4_nvfp4_moe_grouped_gemv_fast"
NVFP4_MOE_GATE_UP_SWIGLU_SORTED_FAST = "hy4_nvfp4_moe_gate_up_swiglu_sorted_fast"
NVFP4_MOE_GEMV_SORTED_FAST = "hy4_nvfp4_moe_gemv_sorted_fast"
NVFP4_MOE_DOWN_KSPLIT2_FAST = "hy4_nvfp4_moe_down_ksplit2_fast"
NVFP4_F32_TO_BF16_ZERO_FAST = "hy4_nvfp4_f32_to_bf16_zero_fast"
NVFP4_MOE_DOWN_KSPLIT2_DET_FAST = "hy4_nvfp4_moe_down_ksplit2_det_fast"
NVFP4_DOWN_KSPLIT2_REDUCE_FAST = "hy4_nvfp4_down_ksplit2_reduce_fast"
NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_TC_FAST = "hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast"
NVFP4_MOE_GROUPED_GEMV_TC_FAST = "hy4_nvfp4_moe_grouped_gemv_tc_fast"
NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_FAST = "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast"
NVFP4_MOE_DOWN_KSPLIT2_DET_TC_FAST = "hy4_nvfp4_moe_down_ksplit2_det_tc_fast"
NVFP4_MOE_GATE_UP_SWIGLU_HFMA2_M1_FAST = "hy4_nvfp4_moe_gate_up_swiglu_hfma2_m1_fast"
NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST = "hy4_nvfp4_moe_down_ksplit2_det_v2_m1_fast"
NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_V2_FAST = "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_v2_fast"
NVFP4_MOE_DOWN_KSPLIT2_DET_TC_V2_FAST = "hy4_nvfp4_moe_down_ksplit2_det_tc_v2_fast"
NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_W48_FAST = "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_w48_fast"
NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST = "hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast"

LDG128_ENTRIES: frozenset[str] = frozenset(
    {
        NVFP4_MOE_GEMV_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_FAST,
        NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_FAST,
        NVFP4_MOE_GROUPED_GEMV_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_SORTED_FAST,
        NVFP4_MOE_GEMV_SORTED_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_FAST,
        NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_TC_FAST,
        NVFP4_MOE_GROUPED_GEMV_TC_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_HFMA2_M1_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_W48_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST,
    }
)

LDGSTS128_ENTRIES: frozenset[str] = frozenset(
    {
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_V2_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_V2_FAST,
    }
)

HMMA_ENTRIES: frozenset[str] = frozenset(
    {
        NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_TC_FAST,
        NVFP4_MOE_GROUPED_GEMV_TC_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_V2_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_V2_FAST,
        NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_W48_FAST,
        NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST,
    }
)

_ZERO_SPILL_RE = re.compile(
    r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
)
_CUOBJDUMP_FUNC_RE = re.compile(r"(?m)^\s*Function ([^:\n]+):\s*\n\s*([^\n]+)")
_CUOBJDUMP_FIELD_RE = re.compile(r"(\w+):(\d+)")


def _parse_args(signature: str) -> list[tuple[str, str]]:
    return [tuple(field.split(":", 1)) for field in signature.split()]


def _arg_specs(arguments: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in arguments]


# Entry spec:
#   name -> (arguments, num_warps, shared_memory_bytes, num_stages, logical_grid, constexprs)
ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    NVFP4_MOE_GEMV_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out:*bf16 pairs:i32 top_k:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_GROUP_EXPERTS_FAST: (
        _parse_args(
            "ids:*i32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 pairs:i32"
        ),
        4,
        0,
        1,
        "(1, 1, 1)",
        {
            "EXPERTS": 512,
            "MAX_GROUP_SIZE": 8,
            "WARPS": 4,
        },
    ),
    NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 "
            "unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16"
        ),
        4,
        0,
        1,
        "(24, max_groups, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "CHUNK_MAX": 4,
            "MAX_GROUP_SIZE": 8,
            "SWIGLU_CAP_LIMIT": 10,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_MOE_GROUPED_GEMV_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 "
            "unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16"
        ),
        4,
        0,
        1,
        "(24, max_groups, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 1,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "CHUNK_MAX": 4,
            "MAX_GROUP_SIZE": 8,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_SORTED_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 sorted_pairs:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "RAW_E4M3_SCALES": 1,
            "SORTED_L2": 1,
        },
    ),
    NVFP4_MOE_GEMV_SORTED_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 sorted_pairs:*i32 "
            "out:*bf16 pairs:i32 top_k:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "RAW_E4M3_SCALES": 1,
            "SORTED_L2": 1,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 weights:*fp32 "
            "out_f32:*fp32 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "STREAMING_CS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_F32_TO_BF16_ZERO_FAST: (
        _parse_args("in_f32:*fp32 out_bf16:*bf16 count:i32"),
        4,
        0,
        1,
        "(cdiv(count, 512), 1, 1)",
        {
            "ELEMS_PER_CTA": 512,
            "WARPS": 4,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_DET_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "STREAMING_CS": 1,
            "DETERMINISTIC": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    NVFP4_DOWN_KSPLIT2_REDUCE_FAST: (
        _parse_args("out_partial:*fp32 weights:*fp32 out:*bf16 rows:i32"),
        8,
        0,
        1,
        "(cdiv(rows * 1536, 256), 1, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "K_SPLITS": 2,
            "WARPS": 8,
            "DETERMINISTIC": 1,
        },
    ),
    NVFP4_MOE_GROUPED_GATE_UP_SWIGLU_TC_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 "
            "unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16"
        ),
        4,
        0,
        1,
        "(24, max_groups, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "MAX_GROUP_SIZE": 8,
            "SWIGLU_CAP_LIMIT": 10,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_GROUPED_GEMV_TC_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 "
            "unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16"
        ),
        4,
        0,
        1,
        "(24, max_groups, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 1,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "MAX_GROUP_SIZE": 8,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "STREAMING_CS": 1,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_DET_TC_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "STREAMING_CS": 1,
            "DETERMINISTIC": 1,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_HFMA2_M1_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "STREAMING_CS": 1,
            "RAW_E4M3_SCALES": 1,
            "FUSED_BF16_SCALE": 1,
            "ZERO_SMEM_A": 1,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_DET_V2_M1_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "STREAMING_CS": 1,
            "DETERMINISTIC": 1,
            "RAW_E4M3_SCALES": 1,
            "FUSED_BF16_SCALE": 1,
            "ZERO_SMEM_A": 1,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_V2_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        3,
        "(24, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "CP_ASYNC_STAGES": 3,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_DET_TC_V2_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32"
        ),
        4,
        0,
        3,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "CP_ASYNC_STAGES": 3,
            "DETERMINISTIC": 1,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_GATE_UP_SWIGLU_TC_M1_W48_FAST: (
        _parse_args(
            "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 "
            "w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32"
        ),
        4,
        0,
        1,
        "(48, pairs, 1)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 32,
            "K_TILE": 16,
            "WARPS": 4,
            "SWIGLU_CAP_LIMIT": 10,
            "STREAMING_CS": 1,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
    NVFP4_MOE_DOWN_KSPLIT2_DET_TC_1WAVE_FAST: (
        _parse_args(
            "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32"
        ),
        4,
        0,
        1,
        "(24, pairs, 2)",
        {
            "LATENT": 1536,
            "TOP_K": 16,
            "N_TILE": 64,
            "K_TILE": 16,
            "K_SPLITS": 2,
            "WARPS": 4,
            "STREAMING_CS": 1,
            "DETERMINISTIC": 1,
            "RAW_E4M3_SCALES": 1,
            "TENSOR_CORE": 1,
            "MMA_M": 16,
            "MMA_N": 8,
            "MMA_K": 16,
        },
    ),
}

UNITS = (
    (
        "hy4_fast_nvfp4_gemv",
        SOURCE / "hy4_fast_nvfp4_gemv.cu",
        ("--ftz=false",),
        ENTRIES,
    ),
)

ALL_ENTRIES = dict(ENTRIES)


def resolve_tool(
    explicit: str | None,
    env_var: str,
    name: str,
    sibling_of: str | None = None,
    fallback: Path | None = None,
) -> str | None:
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(explicit)
        if found:
            return found
    if sibling_of:
        adjacent = Path(sibling_of).resolve().with_name(name)
        if adjacent.is_file():
            return str(adjacent)
    if env_var and os.environ.get(env_var):
        candidate = Path(os.environ[env_var])
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(os.environ[env_var])
        if found:
            return found
    found = shutil.which(name)
    if found:
        return found
    if fallback and fallback.is_file():
        return str(fallback)
    return None


def audit_cubin_resources(
    cubin_path: Path,
    cuobjdump: str,
    expected_stats: dict[str, dict[str, int]],
    *,
    max_registers: int = MAX_REGISTERS,
) -> dict[str, dict[str, int]]:
    image = cubin_path.read_bytes()
    # ELF64, little endian, EM_CUDA (190), EF_CUDA_SM == 80.
    if (
        image[:6] != b"\x7fELF\x02\x01"
        or len(image) < 64
        or int.from_bytes(image[18:20], "little") != 190
        or image[48] != 80
    ):
        raise RuntimeError(f"expected a native SM80 cubin: {cubin_path}")
    dump = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
    functions: dict[str, dict[str, int]] = {}
    for symbol, usage in _CUOBJDUMP_FUNC_RE.findall(dump):
        fields = {k: int(v) for k, v in _CUOBJDUMP_FIELD_RE.findall(usage)}
        if fields.get("LOCAL") != 0 or fields.get("STACK") != 0 or not fields.get("REG"):
            raise RuntimeError(
                f"{cubin_path}: non-zero LOCAL/STACK or missing REG for {symbol}: {usage}"
            )
        if fields["REG"] > max_registers:
            raise RuntimeError(
                f"{cubin_path}: {symbol} uses {fields['REG']} regs (limit <= {max_registers})"
            )
        functions[symbol] = fields
    for name, ptxas in expected_stats.items():
        if name not in functions:
            raise RuntimeError(f"{cubin_path}: missing cuobjdump entry for {name}")
        if functions[name]["REG"] != ptxas["registers"]:
            raise RuntimeError(
                f"{cubin_path}: register mismatch for {name}: "
                f"ptxas={ptxas['registers']} cuobjdump={functions[name]['REG']}"
            )
    return functions


_LDG128_RE = re.compile(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.128\b")
_LDGSTS128_RE = re.compile(r"\bLDGSTS\.E(?:\.[A-Z0-9]+)*\.128\b")
_HMMA_BF16_RE = re.compile(r"\bHMMA\.16816\.F32\.BF16\b")


def verify_ldg128_sass(cubin_path: Path, cuobjdump: str, expected_names: set[str]) -> dict[str, int]:
    """Verify every kernel in the cubin emits vectorized LDG.E(.EF).128 weight loads."""
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
    counts: dict[str, int] = {}
    current: str | None = None
    for line in sass.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            current = m.group(1)
            counts.setdefault(current, 0)
            continue
        if current is not None and _LDG128_RE.search(line):
            counts[current] += 1
    for name in expected_names:
        if counts.get(name, 0) == 0:
            raise RuntimeError(f"{cubin_path}: {name} did not emit LDG.E(.EF).128 in SM80 SASS")
    return counts


def verify_ldgsts128_sass(cubin_path: Path, cuobjdump: str, expected_names: set[str]) -> dict[str, int]:
    """Verify every cp.async kernel emits SM80 LDGSTS.E(.BYPASS).128 instructions."""
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
    counts: dict[str, int] = {}
    current: str | None = None
    for line in sass.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            current = m.group(1)
            counts.setdefault(current, 0)
            continue
        if current is not None and _LDGSTS128_RE.search(line):
            counts[current] += 1
    for name in expected_names:
        if counts.get(name, 0) == 0:
            raise RuntimeError(f"{cubin_path}: {name} did not emit LDGSTS.E(.BYPASS).128 in SM80 SASS")
    return counts


def verify_hmma_sass(cubin_path: Path, cuobjdump: str, expected_names: set[str]) -> dict[str, int]:
    """Verify every Tensor-Core kernel emits SM80 HMMA.16816.F32.BF16 instructions."""
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
    counts: dict[str, int] = {}
    current: str | None = None
    for line in sass.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            current = m.group(1)
            counts.setdefault(current, 0)
            continue
        if current is not None and _HMMA_BF16_RE.search(line):
            counts[current] += 1
    for name in expected_names:
        if counts.get(name, 0) == 0:
            raise RuntimeError(f"{cubin_path}: {name} did not emit HMMA.16816.F32.BF16 in SM80 SASS")
    return counts


def _manifest_entry(
    name: str,
    cubin_name: str,
    digest: str,
    spec: tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]],
    ptxas: dict[str, int] | None = None,
    cuobj: dict[str, int] | None = None,
) -> dict:
    arguments, warps, shared, stages, logical_grid, constexprs = spec
    entry = {
        "name": name,
        "entry_symbol": name,
        "cubin": cubin_name,
        "sha256": digest,
        "arguments": _arg_specs(arguments),
        "hidden_arguments": [],
        "constexprs": dict(constexprs),
        "num_warps": warps,
        "num_stages": stages,
        "shared_memory_bytes": shared,
        "grid": NATIVE_GRID,
        "logical_grid": logical_grid,
    }
    if ptxas is not None:
        entry["ptxas"] = ptxas
    if cuobj is not None:
        entry["cuobjdump"] = cuobj
    return entry


def dry_run_manifest() -> dict:
    kernels = []
    for stem, _, _, entries in UNITS:
        filename = f"{stem}-dryrun.cubin"
        digest = hashlib.sha256(filename.encode()).hexdigest()
        for name, spec in entries.items():
            kernels.append(_manifest_entry(name, filename, digest, spec))
    return {
        "dry_run": True,
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }


def build_hy4_fast_nvfp4_gemv(
    out: Path = DEFAULT_OUT,
    nvcc: str | None = None,
    cuobjdump: str | None = None,
) -> dict:
    nvcc_cmd = resolve_tool(nvcc, "NVCC", "nvcc", fallback=LOCAL_NVCC)
    if not nvcc_cmd:
        raise RuntimeError("set NVCC or pass --nvcc with the path to an offline CUDA toolkit")
    cuobjdump_cmd = resolve_tool(cuobjdump, "CUOBJDUMP", "cuobjdump", sibling_of=nvcc_cmd)
    if not cuobjdump_cmd:
        raise RuntimeError("cuobjdump not found adjacent to nvcc or on PATH")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    toolkit = Path(nvcc_cmd).resolve().parents[1]
    include_flag = [f"-I{toolkit / 'include'}"] if (toolkit / "include").is_dir() else []

    kernels = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        staged_files: list[tuple[Path, str]] = []
        for stem, source, extra_flags, entries in UNITS:
            image = stage / f"{stem}.cubin"
            cmd = [
                nvcc_cmd,
                "-std=c++17",
                "-O3",
                "-arch=sm_80",
                *extra_flags,
                *include_flag,
                "-Xptxas=-v",
                "--cubin",
                str(source),
                "-o",
                str(image),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode:
                raise RuntimeError(f"nvcc failed for {source.name}:\n{proc.stdout}")

            stats = parse_ptxas_v(proc.stdout)
            if set(stats) != set(entries):
                raise RuntimeError(
                    f"{stem}: unexpected ptxas entries: extra={sorted(set(stats) - set(entries))} "
                    f"missing={sorted(set(entries) - set(stats))}"
                )
            verify_ptxas(stats, expected_names=entries, max_smem_bytes=48 * 1024)

            zero_spills = set(_ZERO_SPILL_RE.findall(proc.stdout))
            missing_zero = set(entries) - zero_spills
            if missing_zero:
                raise RuntimeError(
                    f"{stem}: missing explicit zero stack/spill ptxas record for {sorted(missing_zero)}"
                )

            resources = audit_cubin_resources(image, cuobjdump_cmd, {k: stats[k] for k in entries})
            ldg128_targets = set(entries) & LDG128_ENTRIES
            if ldg128_targets:
                verify_ldg128_sass(image, cuobjdump_cmd, ldg128_targets)
            ldgsts128_targets = set(entries) & LDGSTS128_ENTRIES
            if ldgsts128_targets:
                verify_ldgsts128_sass(image, cuobjdump_cmd, ldgsts128_targets)
            hmma_targets = set(entries) & HMMA_ENTRIES
            if hmma_targets:
                verify_hmma_sass(image, cuobjdump_cmd, hmma_targets)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            filename = f"{stem}-{digest[:16]}.cubin"
            staged_files.append((image, filename))

            for name, spec in entries.items():
                kernels.append(
                    _manifest_entry(name, filename, digest, spec, stats[name], resources[name])
                )

        manifest = {
            "format": "sm80-cuda-kernels/v1",
            "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
            "kernels": kernels,
        }
        record = stage / "manifest.json"
        record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for image, filename in staged_files:
            image.replace(out / filename)
        record.replace(out / "manifest.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=None, help="output directory for cubins and manifest.json"
    )
    parser.add_argument("--nvcc", default=None, help="path to nvcc (defaults to $NVCC or PATH)")
    parser.add_argument(
        "--cuobjdump", default=None, help="path to cuobjdump (defaults to sibling of nvcc)"
    )
    parser.add_argument(
        "--build", action="store_true", help="compile and audit into --out (or default dir)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print planned manifest without invoking nvcc or writing files",
    )
    args = parser.parse_args(argv)

    if args.dry_run or (args.out is None and not args.build):
        print(json.dumps(dry_run_manifest(), indent=2))
        return 0

    out = args.out or DEFAULT_OUT
    manifest = build_hy4_fast_nvfp4_gemv(out=out, nvcc=args.nvcc, cuobjdump=args.cuobjdump)
    report = {
        "dry_run": False,
        "out": str(out.resolve()),
        "manifest": str((out / "manifest.json").resolve()),
        "kernel_count": len(manifest["kernels"]),
        "kernels": [
            {
                "name": k["name"],
                "cubin": k["cubin"],
                "num_warps": k["num_warps"],
                "shared_memory_bytes": k["shared_memory_bytes"],
                "grid": k["grid"],
                "logical_grid": k["logical_grid"],
                "ptxas": k["ptxas"],
                "cuobjdump": k["cuobjdump"],
            }
            for k in manifest["kernels"]
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
