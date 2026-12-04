"""Build the raw-CUDA SM80 Marlin MoE kernels without a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "marlin_moe"
ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm
ALIGN_KERNELS = (
    "marlin_moe_align8",
    "marlin_moe_align8_warp",
    "marlin_moe_align8_chunk256",
)


def _arch_align_params(arch: str) -> tuple[int, int]:
    if arch == "qwen38":
        return 512, 10
    if arch == "qwen4_35b":
        return 256, 8
    raise ValueError(f"unsupported arch: {arch!r} (expected one of {ARCH_CHOICES})")


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    if arch == "qwen38":
        return ()
    experts, topk = _arch_align_params(arch)
    return (
        f"-DMARLIN_ALIGN_EXPERTS={experts}",
        f"-DMARLIN_ALIGN_TOPK={topk}",
    )

GEMM_ARGUMENTS = [
    ("A", "*bf16"),
    ("B", "*u8"),
    ("C", "*bf16"),
    ("C_tmp", "*fp32"),
    ("b_bias", "*bf16"),
    ("a_scales", "*fp32"),
    ("scales", "*u8"),
    ("global_scale", "*fp32"),
    ("zp", "*u8"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("num_tokens_past_padded", "*i32"),
    ("topk_weights", "*fp32"),
    ("top_k", "i32"),
    ("mul_topk_weights", "i32"),
    ("prob_m", "i32"),
    ("prob_n", "i32"),
    ("prob_k", "i32"),
    ("locks", "*i32"),
    ("has_bias", "i32"),
    ("use_atomic_add", "i32"),
    ("use_fp32_reduce", "i32"),
]

GEMM_CONFIGS = [
    ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57600),
    ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28928),
    ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37120),
]

PREPROCESS_CONFIGS = [
    (
        "marlin_repack_nvfp4",
        [("input", "*u8"), ("output", "*u8"), ("size_k", "i32"), ("size_n", "i32"),
         ("input_expert_stride", "i32"), ("output_expert_stride", "i32")],
        8,
        4096,
    ),
    ("marlin_zero_i32", [("values", "*i32"), ("count", "i32")], 4, 0),
    (
        "marlin_nvfp4_scale_reduce",
        [("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_scales",
        [("input", "*u8"), ("output", "*u8"), ("max_scaled", "*u32"),
         ("groups", "i32"), ("size_n", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_global_scales",
        [("input", "*fp32"), ("output", "*fp32"), ("max_scaled", "*u32"),
         ("experts", "i32"), ("input_stride", "i32")],
        4,
        0,
    ),
    (
        "marlin_moe_align8",
        [("topk_ids", "*i32"), ("sorted_token_ids", "*i32"),
         ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
         ("tokens", "i32"), ("max_num_tokens_padded", "i32"),
         ("max_num_m_blocks", "i32")],
        8,
        0,
    ),
    (
        "marlin_moe_align8_warp",
        [("topk_ids", "*i32"), ("sorted_token_ids", "*i32"),
         ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
         ("tokens", "i32"), ("max_num_tokens_padded", "i32"),
         ("max_num_m_blocks", "i32")],
        8,
        0,
    ),
    (
        "marlin_moe_align8_chunk256",
        [("topk_ids", "*i32"), ("sorted_token_ids", "*i32"),
         ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
         ("tokens", "i32"), ("max_num_tokens_padded", "i32"),
         ("max_num_m_blocks", "i32")],
        8,
        0,
    ),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def kernel_entry(
    name: str,
    cubin: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    constexprs: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": constexprs or {},
        "num_warps": warps,
        "num_stages": 4,
        "shared_memory_bytes": shared,
        "grid": "(1, 1, 1)",
        "cubin": cubin,
        "sha256": hashlib.sha256((cubin).encode()).hexdigest(),
    }


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    defines: tuple[str, ...] = (),
    *,
    sm: int = 80,
) -> None:
    _validate_sm(sm)
    subprocess.run(
        [
            nvcc,
            "-std=c++17", "--expt-relaxed-constexpr",
            "-O3",
            f"-arch=sm_{sm}",
            *defines,
            "-cubin",
            f"-I{SOURCE_DIR}",
            f"-I{SOURCE_DIR.parent / 'marlin_common'}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def manifest_for_digests(
    digests: dict[str, str],
    arch: str = "qwen38",
    *,
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    experts, topk = _arch_align_params(arch)
    kernels = []
    for name, thread_k, thread_n, threads, shared in GEMM_CONFIGS:
        entry = kernel_entry(
            name,
            "marlin_moe.cubin",
            GEMM_ARGUMENTS,
            threads // 32,
            shared,
            {
                "MOE_BLOCK_SIZE": 8,
                "THREAD_K": thread_k,
                "THREAD_N": thread_n,
                "THREADS": threads,
                "STAGES": 4,
                "GROUP_BLOCKS": 1,
                "dual_w13_global_scale": 1,
            },
        )
        entry["sha256"] = digests["marlin_moe.cubin"]
        kernels.append(entry)
    for name, args, warps, shared in PREPROCESS_CONFIGS:
        if name == "marlin_nvfp4_process_global_scales":
            constexprs: dict[str, int] | None = {"dual_w13_global_scale": 1}
        elif arch != "qwen38" and name in ALIGN_KERNELS:
            constexprs = {"EXPERTS": experts, "TOPK": topk}
        else:
            constexprs = None
        entry = kernel_entry(name, "repack.cubin", args, warps, shared, constexprs)
        entry["sha256"] = digests["repack.cubin"]
        kernels.append(entry)

    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472",
        "kernels": kernels,
    }


def build_marlin(
    out: Path,
    nvcc: str | None = None,
    arch: str = "qwen38",
    *,
    sm: int = 80,
) -> dict[str, Any]:
    defines = arch_defines(arch)
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required for --set marlin_moe (serving image: /usr/local/cuda/bin/nvcc)")
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for stem in ("marlin_moe", "repack"):
        cubin = out / f"{stem}.cubin"
        compile_cubin(
            nvcc,
            SOURCE_DIR / f"{stem}.cu",
            cubin,
            defines=defines if stem == "repack" else (),
            sm=sm,
        )
        digests[f"{stem}.cubin"] = hashlib.sha256(cubin.read_bytes()).hexdigest()

    manifest = manifest_for_digests(digests, arch=arch, sm=sm)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build SM80 Marlin MoE CUDA kernels.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".local" / "kernels" / "marlin_moe",
        help="Output directory for cubins and manifest.json.",
    )
    parser.add_argument("--nvcc", default=None, help="Path to nvcc binary.")
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="qwen38",
        help="Target model geometry (default: qwen38).",
    )
    parser.add_argument(
        "--sm",
        type=int,
        choices=SM_CHOICES,
        default=80,
        help="Target CUDA SM architecture (default: 80).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Compile cubins and write manifest.json (default is dry-run).",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digests(
            {"marlin_moe.cubin": "0" * 64, "repack.cubin": "0" * 64},
            arch=args.arch,
            sm=args.sm,
        )
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "arch": args.arch,
                    "sm": args.sm,
                    "out": str(args.out),
                    "defines": list(arch_defines(args.arch)),
                    "manifest": manifest,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    manifest = build_marlin(args.out, args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
