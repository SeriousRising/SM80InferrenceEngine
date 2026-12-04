"""Build the raw SM80 CUDA BF16 Tensor-Core tiled QSA index score pack (Unit P25)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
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
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm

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


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = False,
) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS + VARIANT_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=max_smem_bytes)


def compile_cubin(
    nvcc: str, source: Path, output: Path, *flags: str, sm: int = 80
) -> tuple[str, dict[str, dict[str, int]]]:
    _validate_sm(sm)
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
            "--cubin",
            "-Xptxas=-v",
            *flags,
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


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    variant_digest: str | None = None,
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    kernels = []
    for name, block_m, grid in KERNEL_CONFIGS + (VARIANT_CONFIGS if variant_digest else []):
        variant = (name, block_m, grid) in VARIANT_CONFIGS
        args = SCORES_ARGUMENTS + ([("global_hist_ptr", "*u32")] if name.endswith("_hist_cuda") else [])
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": {
                "INDEX_HEADS": INDEX_HEADS,
                "D": INDEX_DIM,
                "RATIO": COMPRESS_RATIO,
                "PAGE": PAGE,
                "CPAGE": CPAGE,
                "BLOCK_M": block_m,
                "BLOCK_N": BLOCK_N,
                "BK": BK,
            },
            "num_warps": NUM_WARPS,
            "num_stages": NUM_STAGES,
            "shared_memory_bytes": 0,
            "grid": grid,
            "cubin": VARIANT_CUBIN if variant else CUBIN_NAME,
            "sha256": variant_digest if variant else sha256_hex,
        }
        if ptxas_stats and name in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[name])
        kernels.append(entry)
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_qsa_scores_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set qsa_scores_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    variants = out / VARIANT_CUBIN
    _, variant_stats = compile_cubin(nvcc, SOURCE_FILE, variants, "-DQSA_SCORE_VARIANTS_ONLY", sm=sm)
    ptxas_stats.update(variant_stats)
    if check_spills:
        if not ptxas_stats:
            raise RuntimeError("ptxas -v produced no resource stats; cannot verify 0 B spills")
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(
        digest,
        ptxas_stats or None,
        variant_digest=hashlib.sha256(variants.read_bytes()).hexdigest(),
        sm=sm,
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "qsa_scores_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80)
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
