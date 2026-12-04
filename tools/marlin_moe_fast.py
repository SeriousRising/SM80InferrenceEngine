"""Build the raw-CUDA SM80 Marlin NVFP4 MoE fast kernel set without a GPU (Unit P11)."""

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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "marlin_moe_fast"
SOURCE_FILE = SOURCE_DIR / "marlin_moe_fast.cu"
CUBIN_NAME = "marlin_moe_fast.cubin"
GROUP_SIZE = 16
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm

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


def kernel_cache_size(
    thread_k: int,
    thread_n: int,
    stages: int,
    moe_block_size: int = 8,
    zero_lock_dp: bool = False,
) -> int:
    """Shared-memory allocation matching the Marlin pipeline, aliased epilogue, and block metadata."""
    tb_groups = (thread_k + GROUP_SIZE - 1) // GROUP_SIZE
    sh_b = stages * (thread_k * thread_n // 8) * 4
    # Wave D10a (Q50): ZERO_LOCK_DP m8 kernels trim A staging to moe_block_size = 8 rows
    # (marlin_template.h:731), use 1-byte FP8 scales, and offset sh_new by moe_block_size int4s
    # (128 B). Legacy non-DP m8 manifests keep 16 rows and 2-byte scales to preserve occupancy.
    trimmed_dp_m8 = zero_lock_dp and moe_block_size == 8
    m_rows = moe_block_size if trimmed_dp_m8 else max(16, moe_block_size)
    sh_a = stages * m_rows * thread_k * 2
    sh_red = max(16, moe_block_size) * (thread_n + 8) * 2
    sh_bias = thread_n * 2
    tmp = max(sh_b, sh_red, min(sh_b, sh_red) + sh_bias)
    scale_bytes = 2 if (moe_block_size == 8 and not trimmed_dp_m8) else 1
    sh_s = tb_groups * thread_n * scale_bytes * stages
    block_meta = m_rows * 16
    return tmp + sh_a + sh_s + block_meta


# (name, thread_k, thread_n, threads, stages, shared_memory_bytes)
GEMM_CONFIGS: list[tuple[str, int, int, int, int, int]] = [
    ("marlin_nvfp4_fast_m8_k64_n128_t128_s3", 64, 128, 128, 3, kernel_cache_size(64, 128, 3)),
    ("marlin_nvfp4_fast_m8_k128_n128_t256_s3", 128, 128, 256, 3, kernel_cache_size(128, 128, 3)),
    ("marlin_nvfp4_fast_m8_k128_n64_t128_s3", 128, 64, 128, 3, kernel_cache_size(128, 64, 3)),
    ("marlin_nvfp4_fast_m8_k64_n256_t256_s3", 64, 256, 256, 3, kernel_cache_size(64, 256, 3)),
    ("marlin_nvfp4_fast_m8_k64_n256_t128_s3", 64, 256, 128, 3, kernel_cache_size(64, 256, 3)),
    ("marlin_nvfp4_fast_m8_k64_n128_t128_s4", 64, 128, 128, 4, kernel_cache_size(64, 128, 4)),
    ("marlin_nvfp4_fast_m8_k128_n128_t256_s4", 128, 128, 256, 4, kernel_cache_size(128, 128, 4)),
]


# The Qwen parity harness imports GEMM_CONFIGS and supplies only align8 layouts.
M16_GEMM_CONFIGS = [
    ("marlin_nvfp4_fast_m16_k64_n256_t128_s3", 64, 256, 128, 3, kernel_cache_size(64, 256, 3, 16)),
    ("marlin_nvfp4_fast_m16_k64_n128_t128_s3", 64, 128, 128, 3, kernel_cache_size(64, 128, 3, 16)),
]

# Prefill chunks up to M = 1024 pair with the align32 layout.
M32_GEMM_CONFIGS = [
    ("marlin_nvfp4_fast_m32_k64_n128_t128_s3", 64, 128, 128, 3, kernel_cache_size(64, 128, 3, 32)),
    ("marlin_nvfp4_fast_m32_k64_n256_t128_s3", 64, 256, 128, 3, kernel_cache_size(64, 256, 3, 32)),
]

M64_GEMM_CONFIGS = [
    ("marlin_nvfp4_fast_m64_k64_n128_t128_s3", 64, 128, 128, 3, kernel_cache_size(64, 128, 3, 64)),
    ("marlin_nvfp4_fast_m64_k64_n256_t256_s3", 64, 256, 256, 3, kernel_cache_size(64, 256, 3, 64)),
]


def block_size_of(name: str) -> int:
    return int(name.removeprefix("marlin_nvfp4_fast_m").split("_", 1)[0])


# The fused epilogue uses the same tile and launch allocation as its w13 entry.
SWIGLU_GEMM_CONFIGS = [
    (name + "_swiglu", tk, tn, threads, stages, shared)
    for name, tk, tn, threads, stages, shared in GEMM_CONFIGS + M16_GEMM_CONFIGS + M32_GEMM_CONFIGS
    if (tk, threads, stages) == (64, 128, 3)
] + [(name + "_swiglu", *config) for name, *config in M64_GEMM_CONFIGS]

# Wave D1 (Q41) + D10a (Q50): Persistent zero-lock data-parallel m8 Tensor-Core tiles
# (zero Stream-K spin-locks, zero C_tmp global traffic, zero thread_block_reduce, exact m8 smem).
M8_DP_GEMM_CONFIGS: list[tuple[str, int, int, int, int, int]] = [
    ("marlin_nvfp4_fast_m8_k64_n128_t64_s3", 64, 128, 64, 3, kernel_cache_size(64, 128, 3, 8, True)),
    ("marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu", 64, 128, 64, 3, kernel_cache_size(64, 128, 3, 8, True)),
    ("marlin_nvfp4_fast_m8_k64_n64_t32_s3", 64, 64, 32, 3, kernel_cache_size(64, 64, 3, 8, True)),
    ("marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu", 64, 64, 32, 3, kernel_cache_size(64, 64, 3, 8, True)),
    (
        "marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp_swiglu",
        128,
        128,
        128,
        3,
        kernel_cache_size(128, 128, 3, 8, True),
    ),
]

# Wave Q13: load-time half-interleaved W13 repack kernels for --qwen-moe-fused-swiglu.
INTERLEAVED_REPACK_CONFIGS = [
    (
        "marlin_repack_nvfp4_interleaved",
        [
            ("input", "*u8"),
            ("output", "*u8"),
            ("size_k", "i32"),
            ("size_n", "i32"),
            ("input_expert_stride", "i32"),
            ("output_expert_stride", "i32"),
        ],
        8,
        4096,
    ),
    (
        "marlin_nvfp4_process_scales_interleaved",
        [
            ("input", "*u8"),
            ("output", "*u8"),
            ("max_scaled", "*u32"),
            ("groups", "i32"),
            ("size_n", "i32"),
        ],
        4,
        0,
    ),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def manifest_for_digest(
    digest: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    stats = ptxas_stats or {}
    kernels = []
    dp_names = {name for name, *_ in M8_DP_GEMM_CONFIGS}
    for name, thread_k, thread_n, threads, stages, shared in (
        GEMM_CONFIGS
        + M16_GEMM_CONFIGS
        + M32_GEMM_CONFIGS
        + M64_GEMM_CONFIGS
        + SWIGLU_GEMM_CONFIGS
        + M8_DP_GEMM_CONFIGS
    ):
        kernels.append(
            {
                "name": name,
                "entry_symbol": name,
                "arguments": arguments(GEMM_ARGUMENTS),
                "hidden_arguments": [],
                "constexprs": {
                    "MOE_BLOCK_SIZE": block_size_of(name),
                    "THREAD_K": thread_k,
                    "THREAD_N": thread_n,
                    "THREADS": threads,
                    "STAGES": stages,
                    "GROUP_BLOCKS": 1,
                    "dual_w13_global_scale": 1,
                    **({"FUSE_SWIGLU": 1} if name.endswith("_swiglu") else {}),
                    **({"ZERO_LOCK_DP": 1} if name in dp_names else {}),
                },
                "num_warps": threads // 32,
                "num_stages": stages,
                "shared_memory_bytes": shared,
                "grid": "(1, 1, 1)",
                "cubin": CUBIN_NAME,
                "sha256": digest,
                **({"ptxas": stats[name]} if name in stats else {}),
            }
        )
    for name, arg_list, warps, shared in INTERLEAVED_REPACK_CONFIGS:
        kernels.append(
            {
                "name": name,
                "entry_symbol": name,
                "arguments": arguments(arg_list),
                "hidden_arguments": [],
                "constexprs": {},
                "num_warps": warps,
                "num_stages": 4,
                "shared_memory_bytes": shared,
                "grid": "(1, 1, 1)",
                "cubin": CUBIN_NAME,
                "sha256": digest,
                **({"ptxas": stats[name]} if name in stats else {}),
            }
        )
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472-unit-q13",
        "kernels": kernels,
    }


def parse_ptxas_v(stderr_text: str) -> dict[str, dict[str, int]]:
    """Parse `ptxas --verbose` register, smem, and spill stats keyed by entry symbol."""
    stats: dict[str, dict[str, int]] = {}
    current: str | None = None
    for line in stderr_text.splitlines():
        m_entry = re.search(r"Compiling entry function '([^']+)'", line)
        if m_entry:
            current = m_entry.group(1)
            stats.setdefault(current, {})
            continue
        if current is None:
            continue
        m_spill = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            line,
        )
        if m_spill:
            stats[current]["stack_frame_bytes"] = int(m_spill.group(1))
            stats[current]["spill_stores_bytes"] = int(m_spill.group(2))
            stats[current]["spill_loads_bytes"] = int(m_spill.group(3))
            continue
        m_regs = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_regs:
            stats[current]["registers"] = int(m_regs.group(1))
            m_smem = re.search(r"(\d+)\s+bytes smem", line)
            stats[current]["smem_bytes"] = int(m_smem.group(1)) if m_smem else 0
    return stats


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, sm: int = 80
) -> dict[str, dict[str, int]]:
    _validate_sm(sm)
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            "--ptxas-options=-v",
            f"-I{SOURCE_DIR}",
            f"-I{SOURCE_DIR.parent / 'marlin_common'}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        sys.stderr.write(proc.stdout + proc.stderr)
        proc.check_returncode()
    return parse_ptxas_v(proc.stdout + "\n" + proc.stderr)


def build_marlin_fast(out: Path, nvcc: str | None = None, *, sm: int = 80) -> dict[str, Any]:
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set marlin_moe_fast (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats, sm=sm)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "marlin_moe_fast")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80)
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
    manifest = build_marlin_fast(args.out, nvcc=args.nvcc, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
