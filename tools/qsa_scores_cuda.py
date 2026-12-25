"""Build the raw SM80 CUDA BF16 Tensor-Core tiled QSA index score pack (Unit P25)."""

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
SOURCE_DIR = ROOT / "kernels" / "qsa_scores_cuda"
SOURCE_FILE = SOURCE_DIR / "qsa_index_scores_cuda.cu"
CUBIN_NAME = "qsa_index_scores_cuda.cubin"
VARIANT_CUBIN = "qsa_index_scores_variants.cubin"

INDEX_HEADS = 4
INDEX_DIM = 128
COMPRESS_RATIO = 4
PAGE = 64
CPAGE = PAGE // COMPRESS_RATIO  # 16 compressed blocks per KV page
BLOCK_N = 64
BK = 32
NUM_WARPS = 4
NUM_STAGES = 2
MAX_STATIC_SMEM_BYTES = 48 * 1024

SCORES_ARGUMENTS: list[tuple[str, str]] = [
    ("index_q_ptr", "*bf16"),
    ("compressed_ptr", "*bf16"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("num_tokens", "i32"),
    ("direct_pages", "i32"),
]

# (name, block_m, grid)
KERNEL_CONFIGS: list[tuple[str, int, str]] = [
    ("qsa_index_scores_m1_cuda", 1, "(M, cdiv(N, 64), 1)"),
    ("qsa_index_scores_m8_cuda", 8, "(cdiv(M, 8), cdiv(N, 64), 1)"),
    ("qsa_index_scores_m16_cuda", 16, "(cdiv(M, 16), cdiv(N, 64), 1)"),
    ("qsa_index_scores_m32_cuda", 32, "(cdiv(M, 32), cdiv(N, 64), 1)"),
]

VARIANT_CONFIGS = [
    (f"qsa_index_scores_m{rows}_{suffix}_cuda", rows,
     grid.replace("cdiv(N, 64)", "N") if "persist" in suffix else grid)
    for _, rows, grid in KERNEL_CONFIGS if rows != 32
    for suffix in ("hist", "persist", "persist_hist")
]


def verify_ptxas_stats(ptxas_stats: dict[str, dict[str, int]], *, require_all_kernels: bool = False) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS + VARIANT_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=MAX_STATIC_SMEM_BYTES)


def compile_cubin(
    nvcc: str, source: Path, output: Path, *flags: str, sm: int = 80
) -> dict[str, dict[str, int]]:
    return pack.run_nvcc(pack.nvcc_command(nvcc, source, output, "--cubin", "-Xptxas=-v", *flags, sm=sm))


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    variant_digest: str | None = None,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    kernels = []
    for name, block_m, grid in KERNEL_CONFIGS + (VARIANT_CONFIGS if variant_digest else []):
        variant = (name, block_m, grid) in VARIANT_CONFIGS
        args = SCORES_ARGUMENTS + ([("global_hist_ptr", "*u32")] if name.endswith("_hist_cuda") else [])
        constexprs = {
            "INDEX_HEADS": INDEX_HEADS,
            "D": INDEX_DIM,
            "RATIO": COMPRESS_RATIO,
            "PAGE": PAGE,
            "CPAGE": CPAGE,
            "BLOCK_M": block_m,
            "BLOCK_N": BLOCK_N,
            "BK": BK,
        }
        kernels.append(pack.kernel_entry(
            name, args, NUM_WARPS, 0, grid, constexprs,
            VARIANT_CUBIN if variant else CUBIN_NAME, variant_digest if variant else sha256_hex,
            ptxas_stats, stages=NUM_STAGES,
        ))
    return pack.cuda_manifest(kernels, sm, ptxas_stats)


def build_qsa_scores_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "qsa_scores_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    variants = out / VARIANT_CUBIN
    ptxas_stats.update(compile_cubin(nvcc, SOURCE_FILE, variants, "-DQSA_SCORE_VARIANTS_ONLY", sm=sm))
    if check_spills:
        if not ptxas_stats:
            raise RuntimeError("ptxas -v produced no resource stats; cannot verify 0 B spills")
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)
    manifest = manifest_for_digest(
        pack.sha256_file(cubin), ptxas_stats, variant_digest=pack.sha256_file(variants), sm=sm
    )
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "qsa_scores_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--sm", type=int, choices=pack.SM_CHOICES, default=80)
    parser.add_argument("--no-check-spills", action="store_true")
    parser.add_argument("--execute", action="store_true", help="compile cubins and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, variant_digest="0" * 64, sm=args.sm)
        print(json.dumps({
            "dry_run": True,
            "sm": args.sm,
            "target": manifest["target"],
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_qsa_scores_cuda(
        args.out, nvcc=args.nvcc, check_spills=not args.no_check_spills, sm=args.sm
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
