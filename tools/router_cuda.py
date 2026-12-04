"""Build the raw-CUDA SM80 router and zero-copy MoE/split kernels without a GPU."""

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
SOURCE_DIR = ROOT / "kernels" / "router_cuda"
SOURCE_FILE = SOURCE_DIR / "router_top10.cu"
CUBIN_NAME = "router_top10.cubin"
ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm
ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {
        "ROUTER_EXPERTS": 512,
        "ROUTER_TOPK": 10,
        "ROUTER_H": 2560,
        "ROUTER_INTER": 640,
        "ROUTER_BA_TOTAL": 96,
        "ROUTER_HC_DOWN_N": 336,
        "ROUTER_HC_R": 320,
        "ROUTER_PLE_C": 10240,
        "PLE_EMBED": 2560,
    },
    "qwen4_35b": {
        "ROUTER_EXPERTS": 256,
        "ROUTER_TOPK": 8,
        "ROUTER_H": 2048,
        "ROUTER_INTER": 512,
        "ROUTER_BA_TOTAL": 64,
        "ROUTER_HC_DOWN_N": 272,
        "ROUTER_HC_R": 256,
        "ROUTER_PLE_C": 8192,
        "PLE_EMBED": 2048,
    },
}
ALIGN_FAST_KERNELS = {
    block_size: f"marlin_moe_align{block_size}_fast_e512_k10"
    for block_size in (8, 16, 32, 64)
}
ALIGN_FAST3072_32_KERNEL = "marlin_moe_align32_fast3072_e512_k10"
FUSED_ROUTER_ALIGN8_KERNEL = "router_top10_align8_fused_e512_k10"
FUSED_ROUTER_ALIGN8_M8_V2_KERNEL = "router_top10_align8_m8_v2_e512_k10"
FUSED_ROUTER_ALIGN8_M64_V2_KERNEL = "router_top10_align8_m64_v2_e512_k10"
MOE_REDUCE_SHARED_GATE_V2_KERNEL = "moe_reduce_shared_gate_strided_bf16_v2"
EMBED_BROADCAST_PLE_FP8_LUT_KERNEL = "embed_broadcast_ple_fp8_lut_cuda"
PLE_SHORT_CONV_PREFILL_KERNEL = "ple_short_conv_prefill_cuda"
BF16_PP_PACK_KERNEL = "bf16_pp_pack_cuda"
BF16_PP_UNPACK_KERNEL = "bf16_pp_unpack_cuda"
BF16_PP_BLOCK_ELEMS = 128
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

SILU_STRIDED_ARGS = [("x", "*bf16"), ("out", "*bf16"),
                     ("row_stride", "i32"), ("tokens", "i32")]
MOE_REDUCE_STRIDED_ARGS = [("partial", "*bf16"), ("shared", "*bf16"),
                          ("shared_gate", "*bf16"), ("out", "*bf16"),
                          ("shared_gate_stride", "i32"), ("tokens", "i32")]
PLE_GATE_ARGS = [
    ("key_ptr", "*bf16"), ("value_ptr", "*bf16"), ("hidden_ptr", "*bf16"),
    ("nk_ptr", "*bf16"), ("nq_ptr", "*bf16"), ("ncw_ptr", "*bf16"),
    ("gated_ptr", "*bf16"), ("normed_ptr", "*bf16"),
    ("key_rs", "i32"), ("value_rs", "i32"), ("eps", "fp32"),
]
PLE_SHORT_CONV_DECODE_ARGS = [
    ("x_ptr", "*bf16"), ("state_ptr", "*bf16"), ("w_ptr", "*bf16"),
    ("residual_ptr", "*bf16"), ("outer_residual_ptr", "*bf16"), ("out_ptr", "*bf16"),
    ("history_ptr", "*bf16"), ("state_indices_ptr", "*i32"),
    ("token_request_ptr", "*i32"), ("query_start_ptr", "*i32"),
    ("snapshot_stride", "i32"),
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
        SILU_STRIDED_ARGS,
        4,
        0,
        "(M, 5, 1)",
        {"N": 640, "BLOCK_N": 128},
    ),
    (
        "moe_reduce_shared_gate_strided_bf16",
        MOE_REDUCE_STRIDED_ARGS,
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
    (
        ALIGN_FAST3072_32_KERNEL,
        ALIGN_ARGS,
        32,
        0,
        "(1, 1, 1)",
        {"EXPERTS": 512, "MAX_TOKENS": 3072, "MOE_BLOCK_SIZE": 32},
    ),
    (
        PLE_SHORT_CONV_PREFILL_KERNEL,
        [
            ("x_ptr", "*bf16"),
            ("state_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("residual_ptr", "*bf16"),
            ("outer_residual_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("state_indices_ptr", "*i32"),
            ("token_request_ptr", "*i32"),
            ("query_start_ptr", "*i32"),
            ("tokens", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 8), 20, 1)",
        {"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4, "STATE_LEN": 9, "TILE_T": 8},
    ),
    (
        BF16_PP_PACK_KERNEL,
        [
            ("src", "*bf16"),
            ("packed_buf", "*u8"),
            ("num_blocks", "i32"),
            ("max_packed_bytes", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        {"BLOCK_ELEMS": BF16_PP_BLOCK_ELEMS},
    ),
    (
        BF16_PP_UNPACK_KERNEL,
        [
            ("packed_buf", "*u8"),
            ("dst", "*bf16"),
            ("num_blocks", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 4), 1, 1)",
        {"BLOCK_ELEMS": BF16_PP_BLOCK_ELEMS},
    ),
    (
        FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
        FUSED_ROUTER_ALIGN8_ARGS,
        32,
        0,
        "(1, 1, 1)",
        {"EXPERTS": 512, "MAX_TOKENS": 64, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
    ),
    (
        "silu_and_mul_strided_bf16_v2", SILU_STRIDED_ARGS,
        5, 0, "(cdiv(M, 2), 1, 1)", {"N": 640, "VEC_WIDTH": 8},
    ),
    (
        "moe_reduce_shared_gate_strided_bf16_v4", MOE_REDUCE_STRIDED_ARGS,
        5, 0, "(M, 2, 1)", {"H": 2560, "TOPK": 10, "VEC_WIDTH": 8},
    ),
    (
        "ple_gate_cuda", PLE_GATE_ARGS,
        4, 0, "(M, 4, 1)", {"H": 2560, "HC": 4},
    ),
    (
        "ple_short_conv_decode_k8_cuda", PLE_SHORT_CONV_DECODE_ARGS,
        4, 0, "(B, 20, 1)",
        {"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4, "STATE_LEN": 9, "MAX_TOKENS": 8},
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


def _arch_geometry(arch: str) -> dict[str, int]:
    if arch not in ARCH_GEOMETRY:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    return ARCH_GEOMETRY[arch]


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    g = _arch_geometry(arch)
    if arch == "qwen38":
        return ()
    return (
        f"-DROUTER_EXPERTS={g['ROUTER_EXPERTS']}",
        f"-DROUTER_TOPK={g['ROUTER_TOPK']}",
        f"-DROUTER_H={g['ROUTER_H']}",
        f"-DROUTER_INTER={g['ROUTER_INTER']}",
        f"-DROUTER_BA_TOTAL={g['ROUTER_BA_TOTAL']}",
        f"-DROUTER_HC_DOWN_N={g['ROUTER_HC_DOWN_N']}",
        f"-DROUTER_HC_R={g['ROUTER_HC_R']}",
        f"-DROUTER_PLE_C={g['ROUTER_PLE_C']}",
    )


def kernel_configs_for_arch(
    arch: str = "qwen38",
) -> list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]]:
    if arch == "qwen38":
        return KERNEL_CONFIGS
    g = _arch_geometry(arch)
    experts = g["ROUTER_EXPERTS"]
    topk = g["ROUTER_TOPK"]
    h = g["ROUTER_H"]
    inter = g["ROUTER_INTER"]
    ba_total = g["ROUTER_BA_TOTAL"]
    hc_down_n = g["ROUTER_HC_DOWN_N"]
    hc_r = g["ROUTER_HC_R"]
    ple_c = g["ROUTER_PLE_C"]
    ple_embed = g["PLE_EMBED"]

    silu_v1_grid = f"(M, {inter // 128}, 1)"
    reduce_grid = f"(M, {h // 256}, 1)"
    embed_grid = f"(M, {h // 512}, 1)"
    ple_prefill_grid = f"(cdiv(M, 8), {ple_c // 512}, 1)"
    ple_decode_grid = f"(B, {ple_c // 512}, 1)"
    silu_v2_warps = (2 * (inter // 8)) // 32
    reduce_v4_warps = (h // 16) // 32

    out: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = []
    for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS:
        updated_warps = warps
        updated_grid = grid
        updated_consts = dict(constexprs)
        if name == "router_top10_cuda":
            updated_consts["E"] = experts
            updated_consts["TOPK"] = topk
        elif name == "silu_and_mul_strided_bf16":
            updated_grid = silu_v1_grid
            updated_consts["N"] = inter
        elif name == "moe_reduce_shared_gate_strided_bf16":
            updated_grid = reduce_grid
            updated_consts["H"] = h
            updated_consts["TOPK"] = topk
        elif name == "split_ba_bf16":
            updated_consts["BA_WIDTH"] = ba_total
            updated_consts["HALF_WIDTH"] = ba_total // 2
        elif name == "split_hc_down_bf16":
            updated_consts["DOWN_WIDTH"] = hc_down_n
            updated_consts["LOWRANK_WIDTH"] = hc_r
        elif name == "marlin_moe_align8_chunk256" or name in ALIGN_FAST_KERNELS.values() or name == ALIGN_FAST3072_32_KERNEL:
            updated_consts["EXPERTS"] = experts
        elif name in (FUSED_ROUTER_ALIGN8_KERNEL, FUSED_ROUTER_ALIGN8_M8_V2_KERNEL, FUSED_ROUTER_ALIGN8_M64_V2_KERNEL):
            updated_consts["EXPERTS"] = experts
            updated_consts["TOPK"] = topk
        elif name == MOE_REDUCE_SHARED_GATE_V2_KERNEL:
            updated_grid = reduce_grid
            updated_consts["H"] = h
            updated_consts["TOPK"] = topk
        elif name == EMBED_BROADCAST_PLE_FP8_LUT_KERNEL:
            updated_grid = embed_grid
            updated_consts["H"] = h
            updated_consts["PLE_EMBED"] = ple_embed
        elif name == PLE_SHORT_CONV_PREFILL_KERNEL:
            updated_grid = ple_prefill_grid
            updated_consts["C"] = ple_c
        elif name == "silu_and_mul_strided_bf16_v2":
            updated_warps = silu_v2_warps
            updated_consts["N"] = inter
        elif name == "moe_reduce_shared_gate_strided_bf16_v4":
            updated_warps = reduce_v4_warps
            updated_consts["H"] = h
            updated_consts["TOPK"] = topk
        elif name == "ple_gate_cuda":
            updated_consts["H"] = h
        elif name == "ple_short_conv_decode_k8_cuda":
            updated_grid = ple_decode_grid
            updated_consts["C"] = ple_c
        out.append((name, args, updated_warps, shared, updated_grid, updated_consts))
    return out


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, arch: str = "qwen38", sm: int = 80
) -> None:
    _validate_sm(sm)
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            f"-I{SOURCE_DIR}",
            *arch_defines(arch),
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def manifest_for_digest(sha256_hex: str, *, arch: str = "qwen38", sm: int = 80) -> dict[str, Any]:
    _validate_sm(sm)
    kernels = [
        kernel_entry(name, CUBIN_NAME, sha256_hex, args, warps, shared, grid, constexprs)
        for name, args, warps, shared, grid, constexprs in kernel_configs_for_arch(arch)
    ]
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }


def build_router_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _arch_geometry(arch)
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set router_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    compile_cubin(nvcc, SOURCE_FILE, cubin, arch=arch, sm=sm)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, arch=arch, sm=sm)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "router_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="qwen38")
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80)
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
    manifest = build_router_cuda(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
