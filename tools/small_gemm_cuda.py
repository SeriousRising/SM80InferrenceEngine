"""Build the raw SM80 CUDA zero-global-split-K Tensor-Core small BF16 GEMM pack (Wave D7 / Q47 + Wave V2A)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas  # parse_ptxas_v: used by the tests
else:
    import _cuda_pack as pack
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


def verify_ptxas_stats(ptxas_stats: dict[str, dict[str, int]], *, require_all_kernels: bool = True) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=MAX_STATIC_SMEM_BYTES)


def compile_cubin(nvcc: str, source: Path, output: Path, *, sm: int = 80) -> dict[str, dict[str, int]]:
    return pack.run_nvcc(pack.nvcc_command(
        nvcc, source, output, "-cubin", "-Xptxas=-v", f"-I{SOURCE_DIR}", sm=sm
    ))


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    kernels = []
    for name, n_tile, grid, num_stages, arg_spec in KERNEL_CONFIGS:
        constexprs = {
            "MAX_M": TC_M8_MAX_M,
            "N_TILE": n_tile,
            "K_WARPS": TC_M8_K_WARPS,
            "K_ALIGN": TC_M8_K_ALIGN,
            "N_ALIGN": TC_M8_N_ALIGN,
            "THREADS": TC_M8_THREADS,
        }
        kernels.append(pack.kernel_entry(
            name, arg_spec, TC_M8_K_WARPS, 0, grid, constexprs,
            CUBIN_NAME, sha256_hex, ptxas_stats, stages=num_stages,
        ))
    return pack.cuda_manifest(kernels, sm, ptxas_stats)


def build_small_gemm_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "small_gemm_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    if check_spills:
        if not ptxas_stats:
            raise RuntimeError("nvcc -Xptxas=-v produced no kernel resource stats")
        verify_ptxas_stats(ptxas_stats)
    manifest = manifest_for_digest(pack.sha256_file(cubin), ptxas_stats, sm=sm)
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "small_gemm_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--sm", type=int, choices=pack.SM_CHOICES, default=80)
    parser.add_argument("--no-check-spills", action="store_true")
    parser.add_argument("--execute", action="store_true", help="compile cubin and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, sm=args.sm)
        print(json.dumps({
            "dry_run": True,
            "sm": args.sm,
            "target": manifest["target"],
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_small_gemm_cuda(
        args.out, nvcc=args.nvcc, check_spills=not args.no_check_spills, sm=args.sm
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
