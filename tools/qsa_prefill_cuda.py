"""Build the raw SM80 CUDA QSA prefill attention kernel pack (Unit P14)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tools import _cuda_pack as pack
from tools.qsa_scores_cuda import compile_cubin as compile_sm80_cubin, verify_ptxas_stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qsa_prefill_cuda"
SOURCE_FILE = SOURCE_DIR / "qsa_prefill_attn.cu"
CUBIN_NAME = "qsa_prefill_attn.cubin"

HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
BN = 32
PAGE = 64
SEL_STRIDE = 2052
QKV_STRIDE = 13952
MAX_SPLITS = 32
ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {"HEADS": HEADS, "GROUP": 12, "QKV_STRIDE": QKV_STRIDE},
    "qwen4_35b": {"HEADS": 16, "GROUP": 8, "QKV_STRIDE": 9856},
}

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

MERGE_ARGUMENTS: list[tuple[str, str]] = [
    ("partial_out_ptr", "*fp32"),
    ("partial_lse_ptr", "*fp32"),
    ("qkv_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("num_splits", "i32"),
]


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    geom = pack.for_arch(ARCH_GEOMETRY, arch)
    if arch == "qwen38":
        return ()
    return (
        f"-DHEADS={geom['HEADS']}",
        f"-DGROUP={geom['GROUP']}",
        f"-DQKV_STRIDE={geom['QKV_STRIDE']}",
    )


def kernel_configs_for_arch(
    arch: str = "qwen38",
) -> list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]]:
    geom = pack.for_arch(ARCH_GEOMETRY, arch)
    heads = geom["HEADS"]
    qkv_stride = geom["QKV_STRIDE"]
    attn_constexprs = {
        "HEADS": heads,
        "KV_HEADS": KV_HEADS,
        "D": HEAD_DIM,
        "BN": BN,
        "PAGE": PAGE,
        "SEL_STRIDE": SEL_STRIDE,
        "QKV_STRIDE": qkv_stride,
    }
    merge_constexprs = {
        "HEADS": heads,
        "D": HEAD_DIM,
        "QKV_STRIDE": qkv_stride,
        "MAX_SPLITS": MAX_SPLITS,
    }
    # (name, arguments, num_warps, shared_memory_bytes, grid, constexprs)
    return [
        (
            "qsa_prefill_attn_direct_cuda",
            ATTN_ARGUMENTS,
            4,
            0,
            f"(M, {KV_HEADS}, 1)",
            attn_constexprs,
        ),
        (
            "qsa_prefill_attn_split_cuda",
            ATTN_ARGUMENTS,
            4,
            0,
            f"(M, N, {KV_HEADS})",
            attn_constexprs,
        ),
        (
            "qsa_prefill_attn_merge_cuda",
            MERGE_ARGUMENTS,
            4,
            0,
            f"(M, {heads // 4}, 1)",
            merge_constexprs,
        ),
    ]


KERNEL_CONFIGS = kernel_configs_for_arch()


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    fast_exp2: bool = False,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict:
    pack.validate_sm(sm)
    flags = list(arch_defines(arch))
    if fast_exp2:
        flags.append("-DQSA_PREFILL_FAST_EXP2")
    stats = compile_sm80_cubin(nvcc, source, output.resolve(), *flags, sm=sm)
    if fast_exp2:
        missing = {entry[0] for entry in KERNEL_CONFIGS} - stats.keys()
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for {sorted(missing)}")
        verify_ptxas_stats(stats)
    return stats


def manifest_for_digest(sha256_hex: str, *, arch: str = "qwen38", sm: int = 80) -> dict[str, Any]:
    pack.validate_sm(sm)
    kernels = [
        pack.kernel_entry(*config, CUBIN_NAME, sha256_hex) for config in kernel_configs_for_arch(arch)
    ]
    return pack.cuda_manifest(kernels, sm)


def build_qsa_prefill_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    fast_exp2: bool = False,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.for_arch(ARCH_GEOMETRY, arch)
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "qsa_prefill_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    stats = compile_cubin(nvcc, SOURCE_FILE, cubin, fast_exp2=fast_exp2, arch=arch, sm=sm)
    manifest = manifest_for_digest(pack.sha256_file(cubin), arch=arch, sm=sm)
    if fast_exp2:
        manifest["qsa_prefill_fast_exp2"] = True
        manifest["ptxas"] = stats
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "qsa_prefill_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--arch", choices=pack.ARCH_CHOICES, default="qwen38")
    parser.add_argument("--sm", type=int, choices=pack.SM_CHOICES, default=80)
    parser.add_argument("--fast-exp2", action="store_true")
    parser.add_argument("--execute", action="store_true", help="compile cubin and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, arch=args.arch, sm=args.sm)
        print(json.dumps({
            "dry_run": True,
            "arch": args.arch,
            "sm": args.sm,
            "target": manifest["target"],
            "defines": list(arch_defines(args.arch)),
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_qsa_prefill_cuda(
        args.out, nvcc=args.nvcc, fast_exp2=args.fast_exp2, arch=args.arch, sm=args.sm
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
