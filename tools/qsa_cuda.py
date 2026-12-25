"""Build the raw SM80 CUDA 12-bit smem-histogram QSA selector (Unit P4b + Wave Q31)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_test_common import verify_ptxas
else:
    import _cuda_pack as pack
    from _cuda_test_common import verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qsa_cuda"
SOURCE_FILE = SOURCE_DIR / "qsa_select_hist.cu"
CUBIN_NAME = "qsa_select_hist.cubin"

PREP_KERNEL = "qsa_prep_fused_cuda"
PREP_CUBIN = "qsa_prep_fused.cubin"
PREP_SOURCE = SOURCE_DIR / "qsa_prep_fused.cu"

BLOCK_TOPK = 512
RATIO = 4
SEL_STRIDE = BLOCK_TOPK * RATIO + RATIO
HIST12_BINS = 4096
CAND_CAP = 3840
MAX_SPLIT_ROWS = 40
SPLIT_META_STRIDE = 4
MAX_STATIC_SMEM_BYTES = 48 * 1024
QSA_KV_HEADS = 2
QSA_INDEX_HEADS = 4
QSA_RING = 8
ARCH_HEADS = {"qwen38": 24, "qwen4_35b": 16}

SELECT_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)

SPLIT_HIST_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
)

SPLIT_THRESH_ARGUMENTS = (
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
    ("meta_ptr", "*u32"),
)

SPLIT_COMPACT_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
)

SPLIT_FINALIZE_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)

KERNEL_CONFIGS: tuple[tuple[str, tuple[tuple[str, str], ...], dict[str, int], str], ...] = (
    (
        "qsa_select_hist_cuda",
        SELECT_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "SEL_STRIDE": SEL_STRIDE},
        "(M, 1, 1)",
    ),
    (
        "qsa_select_split_hist_cuda",
        SPLIT_HIST_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "HIST12_BINS": HIST12_BINS},
        "(M, N, 1)",
    ),
    (
        "qsa_select_split_thresh_cuda",
        SPLIT_THRESH_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "HIST12_BINS": HIST12_BINS},
        "(M, 1, 1)",
    ),
    (
        "qsa_select_split_compact_cuda",
        SPLIT_COMPACT_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "CAND_CAP": CAND_CAP},
        "(M, N, 1)",
    ),
    (
        "qsa_select_split_finalize_cuda",
        SPLIT_FINALIZE_ARGUMENTS,
        {
            "BLOCK_TOPK": BLOCK_TOPK,
            "RATIO": RATIO,
            "SEL_STRIDE": SEL_STRIDE,
            "CAND_CAP": CAND_CAP,
        },
        "(M, 1, 1)",
    ),
)

PREP_ARGUMENTS = (
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("index_q_norm_ptr", "*bf16"),
    ("index_k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("q_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("index_q_ptr", "*bf16"),
    ("ring_ptr", "*bf16"),
    ("compressed_ptr", "*bf16"),
    ("ring_snapshots_ptr", "*bf16"),
    ("eps", "fp32"),
    ("ring_mode", "i32"),
)


def prep_defines(arch: str = "qwen38") -> tuple[str, ...]:
    heads = pack.for_arch(ARCH_HEADS, arch)
    return () if arch == "qwen38" else (f"-DHEADS={heads}",)


def compile_cubin(
    nvcc: str, source: Path, output: Path, *flags: str, sm: int = 80
) -> dict[str, dict[str, int]]:
    return pack.run_nvcc(pack.nvcc_command(nvcc, source, output, "-cubin", "-Xptxas=-v", *flags, sm=sm))


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    prep_sha256_hex: str,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    prep_work = pack.for_arch(ARCH_HEADS, arch) + 2 * QSA_KV_HEADS + QSA_INDEX_HEADS + 1
    kernels = [
        *(
            pack.kernel_entry(name, args, 16, 0, grid, constexprs, CUBIN_NAME, sha256_hex, ptxas_stats)
            for name, args, constexprs, grid in KERNEL_CONFIGS
        ),
        pack.kernel_entry(
            PREP_KERNEL, PREP_ARGUMENTS, 1, 0, f"(M, {prep_work}, 1)", {"RATIO": RATIO, "RING": QSA_RING},
            PREP_CUBIN, prep_sha256_hex, ptxas_stats,
        ),
    ]
    return pack.cuda_manifest(kernels, sm, ptxas_stats)


def build_qsa_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.for_arch(ARCH_HEADS, arch)
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "qsa_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    select_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    prep_cubin = out / PREP_CUBIN
    prep_stats = compile_cubin(nvcc, PREP_SOURCE, prep_cubin, *prep_defines(arch), sm=sm)
    ptxas_stats = {**select_stats, **prep_stats}
    if not ptxas_stats:
        raise RuntimeError("ptxas -v produced no resource stats; cannot verify 0 B spills")
    if PREP_KERNEL not in prep_stats:
        raise RuntimeError(f"missing ptxas -v stats for {PREP_KERNEL}")
    verify_ptxas(
        ptxas_stats,
        expected_names=[entry[0] for entry in KERNEL_CONFIGS],
        max_smem_bytes=MAX_STATIC_SMEM_BYTES,
    )
    manifest = manifest_for_digest(
        pack.sha256_file(cubin),
        ptxas_stats,
        prep_sha256_hex=pack.sha256_file(prep_cubin),
        arch=arch,
        sm=sm,
    )
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "qsa_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--arch", choices=pack.ARCH_CHOICES, default="qwen38")
    parser.add_argument("--sm", type=int, choices=pack.SM_CHOICES, default=80)
    parser.add_argument("--execute", action="store_true", help="compile cubins and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, prep_sha256_hex="0" * 64, arch=args.arch, sm=args.sm)
        print(json.dumps({
            "dry_run": True,
            "arch": args.arch,
            "sm": args.sm,
            "target": manifest["target"],
            "prep_defines": list(prep_defines(args.arch)),
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_qsa_cuda(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
