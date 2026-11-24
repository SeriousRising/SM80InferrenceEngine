#!/usr/bin/env python3
"""Build the raw-CUDA SM80 Inkling-2-Mini MXFP8 Marlin MoE + support kernels without a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "inkling_moe_cuda"
MARLIN_INCLUDE_DIR = ROOT / "kernels" / "marlin_moe"
MARLIN_FAST_INCLUDE_DIR = ROOT / "kernels" / "marlin_moe_fast"

MXFP8_GROUP_SIZE = 32
MXFP8_GROUP_BLOCKS = 2
MXFP8_STAGES = 4
REPACK_MXFP8_SHARED_BYTES = 8192  # 8 stages * 64 int4s/stage * 16 B

MARLIN_MXFP8_CUBIN = "marlin_mxfp8.cubin"
REPACK_MXFP8_CUBIN = "repack_mxfp8.cubin"
INKLING_MOE_CUBIN = "inkling_moe.cubin"

SOURCE_STEMS = ("marlin_mxfp8", "repack_mxfp8", "inkling_moe")

STATIC_SMEM_BUDGETS = {
    "marlin_moe_align8_fast_e128_k8": 8_992,
    "marlin_moe_align16_fast_e128_k8": 8_992,
    "marlin_moe_align32_fast_e128_k8": 8_992,
    "marlin_moe_align64_fast_e128_k8": 8_992,
    "router_sigmoid_top8_align8_m64_e128_k8_cuda": 11_028,
    "router_sigmoid_top8_align16_m64_e128_k8_cuda": 11_028,
    "router_sigmoid_top8_align8_m64_fast_e128_k8_cuda": 11_028,
    "router_sigmoid_top8_align16_m64_fast_e128_k8_cuda": 11_028,
}

GEMM_ARGUMENTS: list[tuple[str, str]] = [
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


def kernel_cache_size_mxfp8(
    thread_k: int, thread_n: int, stages: int = MXFP8_STAGES, moe_block_size: int = 8
) -> int:
    """Dynamic shared bytes for BF16 input, FP8 weights, and byte-wide group-32 scales."""
    tb_groups = (thread_k + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE
    sh_meta = moe_block_size * 16
    sh_b = stages * thread_k * thread_n
    m_rows = max(16, moe_block_size)
    sh_red = m_rows * (thread_n + 8) * 2
    sh_bias = thread_n * 2
    tmp = max(sh_b, sh_red, min(sh_b, sh_red) + sh_bias)
    sh_s = stages * tb_groups * thread_n
    # The last stage addresses a full MMA tile, including predicated lanes.
    sh_a = ((stages - 1) * moe_block_size + m_rows) * thread_k * 2
    return sh_meta + tmp + sh_s + sh_a


# (name, thread_k, thread_n, threads, stages, moe_block_size)
MXFP8_GEMM_CONFIGS = [
    ("marlin_mxfp8_m8_k128_n128_t256", 128, 128, 256, 4, 8),
    ("marlin_mxfp8_m8_k64_n128_t128", 64, 128, 128, 4, 8),
    ("marlin_mxfp8_m8_k128_n64_t128", 128, 64, 128, 4, 8),
    ("marlin_mxfp8_m8_k64_n256_t128_s3", 64, 256, 128, 3, 8),
    ("marlin_mxfp8_m8_k64_n128_t128_s3", 64, 128, 128, 3, 8),
    ("marlin_mxfp8_m16_k64_n256_t128_s3", 64, 256, 128, 3, 16),
    ("marlin_mxfp8_m16_k64_n128_t128_s3", 64, 128, 128, 3, 16),
    ("marlin_mxfp8_m32_k64_n128_t128_s3", 64, 128, 128, 3, 32),
    ("marlin_mxfp8_m32_k64_n256_t128_s3", 64, 256, 128, 3, 32),
    ("marlin_mxfp8_m64_k64_n128_t128_s3", 64, 128, 128, 3, 64),
    ("marlin_mxfp8_m64_k64_n256_t256_s3", 64, 256, 256, 3, 64),
]

MXFP8_SWIGLU_CONFIGS = [
    (name + "_swiglu", tk, tn, threads, stages, block_size)
    for name, tk, tn, threads, stages, block_size in MXFP8_GEMM_CONFIGS
    if tk == 64
]

# (name, arguments, warps, shared_bytes, grid, num_stages, constexprs)
REPACK_CONFIGS: list[
    tuple[str, list[tuple[str, str]], int, int, str, int, dict[str, int]]
] = [
    (
        "marlin_repack_mxfp8",
        [
            ("input", "*u8"),
            ("output", "*u8"),
            ("size_k", "i32"),
            ("size_n", "i32"),
            ("input_expert_stride", "i32"),
            ("output_expert_stride", "i32"),
        ],
        8,
        REPACK_MXFP8_SHARED_BYTES,
        "(1, 1, 1)",
        8,
        {"PACK_FACTOR": 4, "TILE_K": 16, "TILE_N": 64, "STAGES": 8},
    ),
    (
        "marlin_mxfp8_process_scales",
        [
            ("input", "*u8"),
            ("output", "*u8"),
            ("groups", "i32"),
            ("size_n", "i32"),
        ],
        8,
        0,
        "(1, 1, 1)",
        1,
        {"GROUP_SIZE": 32},
    ),
]
ALIGN_ARGUMENTS = [
    ("topk_ids", "*i32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
]
ALIGN_CONSTEXPRS = {"EXPERTS": 128, "TOPK": 8, "MAX_TOKENS": 1024}

for block_size in (8, 16, 32):
    REPACK_CONFIGS.append(
        (
            f"marlin_moe_align{block_size}_e128_k8",
            ALIGN_ARGUMENTS,
            8,
            0,
            "(1, 1, 1)",
            1,
            {**ALIGN_CONSTEXPRS, "MOE_BLOCK_SIZE": block_size},
        )
    )

# (name, arguments, warps, shared_bytes, grid, num_stages, constexprs)
INKLING_MOE_CONFIGS: list[
    tuple[str, list[tuple[str, str]], int, int, str, int, dict[str, int]]
] = [
    (
        "router_sigmoid_top8_bf16_cuda",
        [
            ("logits", "*bf16"),
            ("bias", "*fp32"),
            ("ids", "*i32"),
            ("weights", "*fp32"),
            ("route_scale", "fp32"),
            ("logits_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        1,
        {"E": 128, "TOPK": 8, "WARPS_PER_CTA": 4},
    ),
    (
        "router_sigmoid_top8_f32_cuda",
        [
            ("logits", "*fp32"),
            ("bias", "*fp32"),
            ("ids", "*i32"),
            ("weights", "*fp32"),
            ("route_scale", "fp32"),
            ("logits_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        1,
        {"E": 128, "TOPK": 8, "WARPS_PER_CTA": 4},
    ),
    (
        "softcapped_swiglu_interleaved_cuda",
        [
            ("x", "*bf16"),
            ("out", "*bf16"),
            ("rows", "i32"),
            ("inter", "i32"),
            ("gate_cap", "fp32"),
            ("up_cap", "fp32"),
        ],
        4,
        0,
        "(M, cdiv(N, 256), 1)",
        1,
        {"BLOCK_PAIRS": 128, "ELEMS_PER_CTA": 256},
    ),
    (
        "moe_reduce_top8_bf16_cuda",
        [
            ("partial", "*bf16"),
            ("topk_weights", "*fp32"),
            ("out", "*bf16"),
            ("tokens", "i32"),
            ("hidden", "i32"),
            ("apply_weights", "i32"),
        ],
        4,
        0,
        "(M, cdiv(N, 256), 1)",
        1,
        {"TOPK": 8, "BLOCK_PAIRS": 128, "ELEMS_PER_CTA": 256},
    ),
]


for block_size in (8, 16):
    INKLING_MOE_CONFIGS.append(
        (
            f"router_sigmoid_top8_align{block_size}_e128_k8_cuda",
            [
                ("logits", "*bf16"), ("bias", "*fp32"), ("topk_ids", "*i32"),
                ("topk_weights", "*fp32"), ("sorted_token_ids", "*i32"),
                ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
                ("route_scale", "fp32"), ("logits_stride", "i32"), ("tokens", "i32"),
                ("max_num_tokens_padded", "i32"), ("max_num_m_blocks", "i32"),
            ],
            8, 0, "(1, 1, 1)", 1,
            {"EXPERTS": 128, "TOPK": 8, "MAX_TOKENS": 16, "MOE_BLOCK_SIZE": block_size},
        )
    )


for block_size in (8, 16, 32, 64):
    REPACK_CONFIGS.append(
        (f"marlin_moe_align{block_size}_fast_e128_k8", ALIGN_ARGUMENTS, 32, 0, "(1, 1, 1)", 1,
         {**ALIGN_CONSTEXPRS, "MOE_BLOCK_SIZE": block_size})
    )

for block_size in (8, 16):
    legacy_name = f"router_sigmoid_top8_align{block_size}_e128_k8_cuda"
    _, args, _, shared, grid, stages, constexprs = next(
        cfg for cfg in INKLING_MOE_CONFIGS if cfg[0] == legacy_name
    )
    INKLING_MOE_CONFIGS.append(
        (f"router_sigmoid_top8_align{block_size}_m64_e128_k8_cuda", args, 32,
         shared, grid, stages, {**constexprs, "MAX_TOKENS": 64})
    )

for block_size in (8, 16):
    legacy_name = f"router_sigmoid_top8_align{block_size}_m64_e128_k8_cuda"
    _, args, _, shared, grid, stages, constexprs = next(
        cfg for cfg in INKLING_MOE_CONFIGS if cfg[0] == legacy_name
    )
    INKLING_MOE_CONFIGS.append(
        (f"router_sigmoid_top8_align{block_size}_m64_fast_e128_k8_cuda",
         args, 8, shared, grid, stages, constexprs)
    )


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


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


def compile_cubin(nvcc: str, source: Path, output: Path) -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "--ptxas-options=-v",
            f"-I{MARLIN_FAST_INCLUDE_DIR if source.stem == 'marlin_mxfp8' else MARLIN_INCLUDE_DIR}",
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
    stats = parse_ptxas_v(proc.stdout + "\n" + proc.stderr)
    configs = {"repack_mxfp8": REPACK_CONFIGS, "inkling_moe": INKLING_MOE_CONFIGS}
    for name, *_ in configs.get(source.stem, ()):
        entry = stats.get(name, {})
        smem_budget = STATIC_SMEM_BUDGETS.get(name)
        if smem_budget is not None:
            for key in ("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes"):
                if entry.get(key) != 0:
                    raise RuntimeError(f"{name}: expected {key}=0 from ptxas, got {entry.get(key)}")
            smem_bytes = entry.get("smem_bytes")
            if smem_bytes is None or smem_bytes > smem_budget:
                raise RuntimeError(
                    f"{name}: expected smem_bytes <= {smem_budget} from ptxas, got {smem_bytes}"
                )
    return stats


def kernel_entry(
    name: str,
    cubin: str,
    sha256_hex: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    grid: str,
    num_stages: int,
    constexprs: dict[str, int],
    ptxas: dict[str, int] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": constexprs,
        "num_warps": warps,
        "num_stages": num_stages,
        "shared_memory_bytes": shared,
        "grid": grid,
        "cubin": cubin,
        "sha256": sha256_hex,
    }
    if ptxas:
        entry["ptxas"] = ptxas
    return entry


def manifest_for_digests(
    digests: dict[str, str],
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    stats = ptxas_stats or {}
    kernels: list[dict[str, Any]] = []
    for name, thread_k, thread_n, threads, stages, block_size in MXFP8_GEMM_CONFIGS + MXFP8_SWIGLU_CONFIGS:
        kernels.append(
            kernel_entry(
                name,
                MARLIN_MXFP8_CUBIN,
                digests[MARLIN_MXFP8_CUBIN],
                GEMM_ARGUMENTS,
                threads // 32,
                kernel_cache_size_mxfp8(thread_k, thread_n, stages, block_size),
                "(1, 1, 1)",
                stages,
                {
                    "MOE_BLOCK_SIZE": block_size,
                    "THREAD_K": thread_k,
                    "THREAD_N": thread_n,
                    "THREADS": threads,
                    "STAGES": stages,
                    "GROUP_BLOCKS": MXFP8_GROUP_BLOCKS,
                    **({"FUSE_SWIGLU": 1} if name.endswith("_swiglu") else {}),
                },
                ptxas=stats.get(name),
            )
        )
    for name, args, warps, shared, grid, num_stages, constexprs in REPACK_CONFIGS:
        kernels.append(
            kernel_entry(
                name,
                REPACK_MXFP8_CUBIN,
                digests[REPACK_MXFP8_CUBIN],
                args,
                warps,
                shared,
                grid,
                num_stages,
                constexprs,
                ptxas=stats.get(name),
            )
        )
    for name, args, warps, shared, grid, num_stages, constexprs in INKLING_MOE_CONFIGS:
        kernels.append(
            kernel_entry(
                name,
                INKLING_MOE_CUBIN,
                digests[INKLING_MOE_CUBIN],
                args,
                warps,
                shared,
                grid,
                num_stages,
                constexprs,
                ptxas=stats.get(name),
            )
        )
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472-unit-ik13",
        "kernels": kernels,
    }


def build_inkling_moe_cuda(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for inkling_moe_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    all_ptxas: dict[str, dict[str, int]] = {}
    for stem in SOURCE_STEMS:
        cubin_name = f"{stem}.cubin"
        cubin_path = out / cubin_name
        parsed = compile_cubin(nvcc, SOURCE_DIR / f"{stem}.cu", cubin_path)
        all_ptxas.update(parsed)
        digests[cubin_name] = hashlib.sha256(cubin_path.read_bytes()).hexdigest()

    manifest = manifest_for_digests(digests, all_ptxas)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "build" / "kernels" / "inkling_moe_cuda",
        help="output directory for compiled SM80 cubins and manifest.json",
    )
    parser.add_argument(
        "--nvcc",
        type=str,
        default=None,
        help="path to nvcc (defaults to $NVCC or PATH)",
    )
    args = parser.parse_args(argv)
    manifest = build_inkling_moe_cuda(args.out, nvcc=args.nvcc)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
