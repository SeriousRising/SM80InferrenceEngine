"""Build the raw-CUDA SM80 router and zero-copy MoE/split kernels without a GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "router_cuda"
SOURCE_FILE = SOURCE_DIR / "router_top10.cu"
CUBIN_NAME = "router_top10.cubin"
ALIGN_FAST_KERNELS = {
    block_size: f"marlin_moe_align{block_size}_fast_e512_k10"
    for block_size in (8, 16, 32, 64)
}
FUSED_ROUTER_ALIGN8_KERNEL = "router_top10_align8_fused_e512_k10"
FUSED_ROUTER_ALIGN8_M8_V2_KERNEL = "router_top10_align8_m8_v2_e512_k10"
MOE_REDUCE_SHARED_GATE_V2_KERNEL = "moe_reduce_shared_gate_strided_bf16_v2"
MOE_REDUCE_SHARED_GATE_V3_KERNEL = "moe_reduce_shared_gate_strided_bf16_v3"
EMBED_BROADCAST_PLE_FP8_LUT_KERNEL = "embed_broadcast_ple_fp8_lut_cuda"
ALIGN_ARGS = [
    ("topk_ids", "*i32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
]
FUSED_ROUTER_ALIGN8_ARGS = [
    ("logits", "*bf16"),
    ("topk_ids", "*i32"),
    ("topk_weights", "*fp32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("logits_stride", "i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
]

# (name, arguments, warps, shared_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        "router_top10_cuda",
        [
            ("logits", "*bf16"),
            ("ids", "*i32"),
            ("weights", "*fp32"),
            ("logits_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        {"E": 512, "TOPK": 10, "WARPS_PER_CTA": 4},
    ),
    (
        "silu_and_mul_strided_bf16",
        [
            ("x", "*bf16"),
            ("out", "*bf16"),
            ("row_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(M, 5, 1)",
        {"N": 640, "BLOCK_N": 128},
    ),
    (
        "moe_reduce_shared_gate_strided_bf16",
        [
            ("partial", "*bf16"),
            ("shared", "*bf16"),
            ("shared_gate", "*bf16"),
            ("out", "*bf16"),
            ("shared_gate_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(M, 10, 1)",
        {"H": 2560, "TOPK": 10, "BLOCK_H": 256},
    ),
    (
        "split_ba_bf16",
        [
            ("ba", "*bf16"),
            ("a", "*bf16"),
            ("b", "*bf16"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        {"BA_WIDTH": 96, "HALF_WIDTH": 48},
    ),
    (
        "split_hc_down_bf16",
        [
            ("down", "*bf16"),
            ("lowrank", "*bf16"),
            ("injection", "*bf16"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(M, 1, 1)",
        {"DOWN_WIDTH": 336, "LOWRANK_WIDTH": 320, "INJECTION_WIDTH": 4},
    ),
    (
        "marlin_moe_align8_chunk256",
        ALIGN_ARGS,
        8,
        0,
        "(1, 1, 1)",
        {"EXPERTS": 512, "MAX_TOKENS": 256, "MOE_BLOCK_SIZE": 8},
    ),
    *[
        (
            name,
            ALIGN_ARGS,
            32,
            0,
            "(1, 1, 1)",
            {"EXPERTS": 512, "MAX_TOKENS": 4096, "MOE_BLOCK_SIZE": block_size},
        )
        for block_size, name in ALIGN_FAST_KERNELS.items()
    ],
    (
        FUSED_ROUTER_ALIGN8_KERNEL,
        FUSED_ROUTER_ALIGN8_ARGS,
        16,
        0,
        "(1, 1, 1)",
        {"EXPERTS": 512, "MAX_TOKENS": 16, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
    ),
    (
        FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
        FUSED_ROUTER_ALIGN8_ARGS,
        16,
        0,
        "(1, 1, 1)",
        {"EXPERTS": 512, "MAX_TOKENS": 8, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
    ),
    (
        MOE_REDUCE_SHARED_GATE_V2_KERNEL,
        [
            ("partial", "*bf16"),
            ("shared", "*bf16"),
            ("shared_gate", "*bf16"),
            ("out", "*bf16"),
            ("shared_gate_stride", "i32"),
            ("tokens", "i32"),
        ],
        1,
        0,
        "(M, 10, 1)",
        {"H": 2560, "TOPK": 10, "BLOCK_H": 256, "VEC_WIDTH": 8},
    ),
    (
        MOE_REDUCE_SHARED_GATE_V3_KERNEL,
        [
            ("partial", "*bf16"),
            ("shared", "*bf16"),
            ("shared_gate", "*bf16"),
            ("out", "*bf16"),
            ("shared_gate_stride", "i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 2), 5, 1)",
        {"H": 2560, "TOPK": 10, "VEC_WIDTH": 8},
    ),
    (
        EMBED_BROADCAST_PLE_FP8_LUT_KERNEL,
        [
            ("embed_1x", "*bf16"),
            ("streams_out", "*bf16"),
            ("ple_fp8", "*u8"),
            ("ple_lut", "*u16"),
            ("ple_out", "*bf16"),
            ("tokens", "i32"),
        ],
        2,
        0,
        "(M, 5, 1)",
        {"H": 2560, "HC_STREAMS": 4, "PLE_EMBED": 2560},
    ),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def kernel_entry(
    name: str,
    cubin: str,
    sha256_hex: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    grid: str,
    constexprs: dict[str, int],
) -> dict[str, Any]:
    return {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": constexprs,
        "num_warps": warps,
        "num_stages": 1,
        "shared_memory_bytes": shared,
        "grid": grid,
        "cubin": cubin,
        "sha256": sha256_hex,
    }


def compile_cubin(nvcc: str, source: Path, output: Path) -> None:
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            f"-I{SOURCE_DIR}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def manifest_for_digest(sha256_hex: str) -> dict[str, Any]:
    kernels = [
        kernel_entry(name, CUBIN_NAME, sha256_hex, args, warps, shared, grid, constexprs)
        for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS
    ]
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }


def build_router_cuda(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set router_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    compile_cubin(nvcc, SOURCE_FILE, cubin)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
