"""Build the raw SM80 CUDA QSA prefill attention kernel pack (Unit P14)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from tools.qsa_scores_cuda import compile_cubin as compile_sm80_cubin, verify_ptxas_stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qsa_prefill_cuda"
SOURCE_FILE = SOURCE_DIR / "qsa_prefill_attn.cu"
CUBIN_NAME = "qsa_prefill_attn.cubin"

HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
BN = 32
TC_QM = 4
TC_NUM_WARPS = 6
TC_V2_KERNEL = "qsa_prefill_attn_tc_v2_cuda"
TC_V2_NUM_WARPS = 12
TC_V2_SHARED_BYTES = 61184
PAGE = 64
SEL_STRIDE = 2052
QKV_STRIDE = 13952
MAX_SPLITS = 32

ATTN_ARGUMENTS: list[tuple[str, str]] = [
    ("q_ptr", "*bf16"),
    ("qkv_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("selection_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("token_request_ptr", "*i32"),
    ("out_ptr", "*bf16"),
    ("partial_out_ptr", "*fp32"),
    ("partial_lse_ptr", "*fp32"),
    ("num_splits", "i32"),
    ("scale", "fp32"),
    ("direct_pages", "i32"),
]

TC_ATTN_ARGUMENTS: list[tuple[str, str]] = [
    *ATTN_ARGUMENTS,
    ("num_tokens", "i32"),
]

TC_V2_ATTN_ARGUMENTS: list[tuple[str, str]] = [
    *TC_ATTN_ARGUMENTS,
    ("positions_ptr", "*i32"),
    ("selections_sorted", "i32"),
]

MERGE_ARGUMENTS: list[tuple[str, str]] = [
    ("partial_out_ptr", "*fp32"),
    ("partial_lse_ptr", "*fp32"),
    ("qkv_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("num_splits", "i32"),
]

ATTN_CONSTEXPRS: dict[str, int] = {
    "HEADS": HEADS,
    "KV_HEADS": KV_HEADS,
    "D": HEAD_DIM,
    "BN": BN,
    "PAGE": PAGE,
    "SEL_STRIDE": SEL_STRIDE,
    "QKV_STRIDE": QKV_STRIDE,
}

TC_ATTN_CONSTEXPRS: dict[str, int] = {
    **ATTN_CONSTEXPRS,
    "QM": TC_QM,
}

MERGE_CONSTEXPRS: dict[str, int] = {
    "HEADS": HEADS,
    "D": HEAD_DIM,
    "QKV_STRIDE": QKV_STRIDE,
    "MAX_SPLITS": MAX_SPLITS,
}

# (name, arguments, num_warps, shared_memory_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        "qsa_prefill_attn_direct_cuda",
        ATTN_ARGUMENTS,
        4,
        0,
        "(M, 2, 1)",
        ATTN_CONSTEXPRS,
    ),
    (
        "qsa_prefill_attn_split_cuda",
        ATTN_ARGUMENTS,
        4,
        0,
        "(M, N, 2)",
        ATTN_CONSTEXPRS,
    ),
    (
        "qsa_prefill_attn_merge_cuda",
        MERGE_ARGUMENTS,
        4,
        0,
        "(M, 6, 1)",
        MERGE_CONSTEXPRS,
    ),
    (
        "qsa_prefill_attn_merge_one_head_cuda",
        MERGE_ARGUMENTS,
        1,
        0,
        "(M, 24, 1)",
        MERGE_CONSTEXPRS,
    ),
    (
        "qsa_prefill_attn_tc_cuda",
        TC_ATTN_ARGUMENTS,
        TC_NUM_WARPS,
        0,
        f"(cdiv(M, {TC_QM}), 2, 1)",
        TC_ATTN_CONSTEXPRS,
    ),
    (
        TC_V2_KERNEL,
        TC_V2_ATTN_ARGUMENTS,
        TC_V2_NUM_WARPS,
        TC_V2_SHARED_BYTES,
        f"(cdiv(M, {TC_QM}), 2, 1)",
        TC_ATTN_CONSTEXPRS,
    ),
]


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def compile_cubin(nvcc: str, source: Path, output: Path, *, fast_exp2: bool = True) -> dict:
    flags = ["-DQSA_PREFILL_FAST_EXP2"] if fast_exp2 else []
    _, stats = compile_sm80_cubin(nvcc, source, output.resolve(), *flags)
    if fast_exp2:
        missing = {entry[0] for entry in KERNEL_CONFIGS} - stats.keys()
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for {sorted(missing)}")
        verify_ptxas_stats(stats)
    return stats


def manifest_for_digest(sha256_hex: str) -> dict[str, Any]:
    kernels = [
        {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": dict(constexprs),
            "num_warps": warps,
            "num_stages": 1,
            "shared_memory_bytes": shared,
            "grid": grid,
            "cubin": CUBIN_NAME,
            "sha256": sha256_hex,
        }
        for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS
    ]
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }


def build_qsa_prefill_cuda(out: Path, nvcc: str | None = None, *, fast_exp2: bool = True) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set qsa_prefill_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    stats = compile_cubin(nvcc, SOURCE_FILE, cubin, fast_exp2=fast_exp2)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest)
    if fast_exp2:
        manifest["qsa_prefill_fast_exp2"] = True
        manifest["ptxas"] = stats
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
