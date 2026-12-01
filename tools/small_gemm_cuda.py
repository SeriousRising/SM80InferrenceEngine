"""Build the raw SM80 CUDA zero-global-split-K Tensor-Core small BF16 GEMM pack (Wave D7 / Q47 + Wave V2A)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "small_gemm_cuda"
SOURCE_FILE = SOURCE_DIR / "bf16_gemm_tc_m8.cu"
CUBIN_NAME = "small_gemm_cuda.cubin"

TC_M8_MAX_M = 8
TC_M8_K_WARPS = 4
TC_M8_THREADS = TC_M8_K_WARPS * 32
TC_M8_K_ALIGN = 64
TC_M8_N_ALIGN = 8
TC_M8_N8_TILE = 8
TC_M8_N16_TILE = 16
TC_M8_SMALL_N_MAX_N = 512
TC_M8_SMALL_N_MAX_SPLIT_K = 8
MAX_STATIC_SMEM_BYTES = 48 * 1024

GEMM_ARGUMENTS: list[tuple[str, str]] = [
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("ldc", "i32"),
]

SMALL_N_SK_GEMM_ARGUMENTS: list[tuple[str, str]] = [
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("partials_ptr", "*fp32"),
    ("locks_ptr", "*u32"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("ldc", "i32"),
    ("split_k", "i32"),
]

SILU_MUL_GEMM_ARGUMENTS: list[tuple[str, str]] = [
    ("gate_up_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("lda", "i32"),
    ("ldc", "i32"),
]

REPACK_B_ARGUMENTS: list[tuple[str, str]] = [
    ("b_in_ptr", "*bf16"),
    ("b_out_ptr", "*bf16"),
    ("n", "i32"),
    ("k", "i32"),
]

# (name, n_tile, grid, num_stages, arguments)
KERNEL_CONFIGS: list[tuple[str, int, str, int, list[tuple[str, str]]]] = [
    ("bf16_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", 4, GEMM_ARGUMENTS),
    ("bf16_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE, "(cdiv(N, 16), 1, 1)", 3, GEMM_ARGUMENTS),
    (
        "bf16_silu_mul_gemm_tc_m8_n8_cuda",
        TC_M8_N8_TILE,
        "(cdiv(N, 8), 1, 1)",
        4,
        SILU_MUL_GEMM_ARGUMENTS,
    ),
    (
        "bf16_silu_mul_gemm_tc_m8_n16_cuda",
        TC_M8_N16_TILE,
        "(cdiv(N, 16), 1, 1)",
        3,
        SILU_MUL_GEMM_ARGUMENTS,
    ),
    ("bf16_repack_b_tc_m8_cuda", TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", 1, REPACK_B_ARGUMENTS),
    (
        "bf16_gemm_tc_m8_n8_prepacked_cuda",
        TC_M8_N8_TILE,
        "(cdiv(N, 8), 1, 1)",
        4,
        GEMM_ARGUMENTS,
    ),
    (
        "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda",
        TC_M8_N8_TILE,
        "(cdiv(N, 8), 1, 1)",
        4,
        SILU_MUL_GEMM_ARGUMENTS,
    ),
    (
        "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda",
        TC_M8_N16_TILE,
        "(cdiv(N, 16), 1, 1)",
        3,
        SILU_MUL_GEMM_ARGUMENTS,
    ),
    (
        "bf16_gemm_tc_m8_small_n_sk_cuda",
        TC_M8_N8_TILE,
        "(cdiv(N, 8), B, 1)",
        4,
        SMALL_N_SK_GEMM_ARGUMENTS,
    ),
]


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = True,
) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=max_smem_bytes)


def compile_cubin(
    nvcc: str, source: Path, output: Path
) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "-Xptxas=-v",
            f"-I{SOURCE_DIR}",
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
    return combined, parse_ptxas_v(combined)


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    kernels = []
    for name, n_tile, grid, num_stages, arg_spec in KERNEL_CONFIGS:
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(arg_spec),
            "hidden_arguments": [],
            "constexprs": {
                "MAX_M": TC_M8_MAX_M,
                "N_TILE": n_tile,
                "K_WARPS": TC_M8_K_WARPS,
                "K_ALIGN": TC_M8_K_ALIGN,
                "N_ALIGN": TC_M8_N_ALIGN,
                "THREADS": TC_M8_THREADS,
            },
            "num_warps": TC_M8_K_WARPS,
            "num_stages": num_stages,
            "shared_memory_bytes": 0,
            "grid": grid,
            "cubin": CUBIN_NAME,
            "sha256": sha256_hex,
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


def build_small_gemm_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set small_gemm_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin)
    if check_spills:
        if not ptxas_stats:
            raise RuntimeError("nvcc -Xptxas=-v produced no kernel resource stats")
        verify_ptxas_stats(ptxas_stats)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
