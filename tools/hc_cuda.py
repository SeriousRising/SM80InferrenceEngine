"""Build the raw-CUDA SM80 Hyper-Connections kernel pack without a GPU (Wave Q5d)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "hc_cuda"
SOURCE_FILE = SOURCE_DIR / "hc_cuda.cu"
CUBIN_NAME = "hc_cuda.cubin"

HC_H = 2560
HC_STREAMS = 4
HC_R = 320
HC_MAX_M = 16
HC_V5_MAX_M = 8
HC_M64_MAX_M = 64
HC_SPLIT_K = 4
HC_DOWN_SK5 = 5
HC_DOWN_K_ALIGN = 64
HC_DOWN_REPACKED_K_ALIGN = 256
HC_DOWN_SK5_K_ALIGN = 320
HC_COMBINE_160_THREADS = 160
HC_DOWN_N_TILE = 8
HC_DOWN_V5_N_TILE = 24
HC_DOWN_MAX_N = 336
HC_UP_N_TILE = 8
HC_UP_V5_N_TILE = 16
HC_GATED_MIX_CHUNKS = 5
HC_GATED_MIX_THREADS = 64
HC_DOWN_PARTIALS_FLOATS = HC_SPLIT_K * HC_MAX_M * HC_DOWN_MAX_N
HC_DOWN_M64_PARTIALS_FLOATS = HC_SPLIT_K * HC_M64_MAX_M * HC_DOWN_MAX_N
HC_DOWN_SPLIT_COUNTERS_U32 = (HC_DOWN_MAX_N + HC_DOWN_N_TILE - 1) // HC_DOWN_N_TILE
HC_V5_INJECTION_STAGE_OFFSET_F32 = HC_SPLIT_K * HC_V5_MAX_M * HC_DOWN_MAX_N
MAX_STATIC_SMEM_BYTES = 48 * 1024

ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm
ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {
        "HC_H": 2560,
        "HC_R": 320,
        "HC_DOWN_MAX_N": 336,
        "HC_DOWN_SPLIT_K": 5,
        "HC_COMBINE_160_THREADS": 160,
    },
    "qwen4_35b": {
        "HC_H": 2048,
        "HC_R": 256,
        "HC_DOWN_MAX_N": 272,
        "HC_DOWN_SPLIT_K": 4,
        "HC_COMBINE_160_THREADS": 128,
    },
}

# (name, arguments, warps, shared_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        "hc_combine_norm_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("tokens", "i32"),
        ],
        8,
        0,
        "(M, 4, 1)",
        {"H": HC_H, "HC": HC_STREAMS, "THREADS": 256},
    ),
    (
        "hc_down_bf16_fused_cuda",
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_down_w8a16_fused_cuda",
        [
            ("x", "*bf16"),
            ("w_q", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_bf16_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up", "*bf16"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_repack_w8a16_cuda",
        [
            ("w_up_q", "*i8"),
            ("w_up_q_repacked", "*i8"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_repack_down_w8a16_cuda",
        [
            ("w_down_q", "*i8"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 1, 1)",
        {
            "N_TILE": HC_DOWN_N_TILE,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_combine_norm_down_w8a16_repacked_m8_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("norm_weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("w_down_q_repacked", "*i8"),
            ("w_down_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("m", "i32"),
            ("n", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 24), 4, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_DOWN_V5_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "THREADS": 256,
        },
    ),
    (
        "hc_down_w8a16_repacked_fused_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_REPACKED_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_m8_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("staged_injection", "*bf16"),
            ("injection_out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 16), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_UP_V5_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_down_w8a16_repacked_fused_m64_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_M64_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_REPACKED_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_m64_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_M64_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_gated_mix_chunks_cuda",
        [
            ("normed", "*bf16"),
            ("gates", "*bf16"),
            ("out", "*bf16"),
            ("tokens", "i32"),
        ],
        2,
        0,
        f"(M, {HC_GATED_MIX_CHUNKS}, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "CHUNKS": HC_GATED_MIX_CHUNKS,
            "THREADS": HC_GATED_MIX_THREADS,
        },
    ),
    (
        "hc_down_w8a16_repacked_n24_sk5_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 24), 5, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_DOWN_V5_N_TILE,
            "SPLIT_K": HC_DOWN_SK5,
            "K_ALIGN": HC_DOWN_SK5_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_combine_norm_160_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("tokens", "i32"),
        ],
        5,
        0,
        "(M, 4, 1)",
        {"H": HC_H, "HC": HC_STREAMS, "THREADS": HC_COMBINE_160_THREADS},
    ),
    (
        "hc_down_epilogue_cuda",
        [("x_ptr", "*bf16"), ("lowrank_out_ptr", "*bf16"),
         ("injection_out_ptr", "*bf16"), ("down_n", "i32")],
        3,
        0,
        "(M, 1, 1)",
        {"R": HC_R, "HC": HC_STREAMS},
    ),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = True,
) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=max_smem_bytes)


def kernel_entry(
    name: str,
    cubin: str,
    sha256_hex: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    grid: str,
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
        "num_stages": 1,
        "shared_memory_bytes": shared,
        "grid": grid,
        "cubin": cubin,
        "sha256": sha256_hex,
    }
    if ptxas is not None:
        entry["ptxas"] = dict(ptxas)
    return entry


def _arch_geometry(arch: str) -> dict[str, int]:
    if arch not in ARCH_GEOMETRY:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    return ARCH_GEOMETRY[arch]


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    geom = _arch_geometry(arch)
    if arch == "qwen38":
        return ()
    return (
        f"-DHC_H={geom['HC_H']}",
        f"-DHC_R={geom['HC_R']}",
        f"-DHC_DOWN_MAX_N={geom['HC_DOWN_MAX_N']}",
        f"-DHC_DOWN_SPLIT_K={geom['HC_DOWN_SPLIT_K']}",
        f"-DHC_COMBINE_160_THREADS={geom['HC_COMBINE_160_THREADS']}",
    )


def kernel_configs_for_arch(
    arch: str = "qwen38",
) -> list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]]:
    if arch == "qwen38":
        return KERNEL_CONFIGS
    geom = _arch_geometry(arch)
    hc_h = geom["HC_H"]
    hc_r = geom["HC_R"]
    hc_down_max_n = geom["HC_DOWN_MAX_N"]
    hc_down_split_k = geom["HC_DOWN_SPLIT_K"]
    hc_down_sk_k_align = hc_down_split_k * 64
    hc_combine_160_threads = geom["HC_COMBINE_160_THREADS"]
    hc_combine_160_warps = hc_combine_160_threads // 32
    hc_gated_mix_chunks = hc_h // 512

    out: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = []
    for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS:
        updated_warps = warps
        updated_grid = grid
        updated_consts = dict(constexprs)
        if "H" in updated_consts:
            updated_consts["H"] = hc_h
        if "R" in updated_consts:
            updated_consts["R"] = hc_r
        if name in (
            "hc_down_bf16_fused_cuda",
            "hc_down_w8a16_fused_cuda",
            "hc_combine_norm_down_w8a16_repacked_m8_cuda",
            "hc_down_w8a16_repacked_fused_cuda",
            "hc_down_w8a16_repacked_fused_m64_cuda",
            "hc_down_w8a16_repacked_n24_sk5_cuda",
        ):
            updated_consts["HC_DOWN_MAX_N"] = hc_down_max_n
        if name in (
            "hc_up_gated_mix_bf16_cuda",
            "hc_up_gated_mix_w8a16_cuda",
            "hc_up_repack_w8a16_cuda",
            "hc_up_gated_mix_w8a16_repacked_cuda",
            "hc_up_gated_mix_w8a16_repacked_m64_cuda",
        ):
            updated_grid = f"(cdiv({hc_h}, {HC_UP_N_TILE}), 1, 1)"
        elif name == "hc_up_gated_mix_w8a16_repacked_m8_cuda":
            updated_grid = f"(cdiv({hc_h}, {HC_UP_V5_N_TILE}), 1, 1)"
        elif name == "hc_gated_mix_chunks_cuda":
            updated_grid = f"(M, {hc_gated_mix_chunks}, 1)"
            updated_consts["CHUNKS"] = hc_gated_mix_chunks
        elif name == "hc_down_w8a16_repacked_n24_sk5_cuda":
            updated_grid = f"(cdiv(N, {HC_DOWN_V5_N_TILE}), {hc_down_split_k}, 1)"
            updated_consts["SPLIT_K"] = hc_down_split_k
            updated_consts["K_ALIGN"] = hc_down_sk_k_align
        elif name == "hc_combine_norm_160_cuda":
            updated_warps = hc_combine_160_warps
            updated_consts["THREADS"] = hc_combine_160_threads
            updated_consts["HC_COMBINE_160_THREADS"] = hc_combine_160_threads
        out.append((name, args, updated_warps, shared, updated_grid, updated_consts))
    return out


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    arch: str = "qwen38",
    sm: int = 80,
) -> tuple[str, dict[str, dict[str, int]]]:
    _validate_sm(sm)
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            "-Xptxas=-v",
            f"-I{SOURCE_DIR}",
            *arch_defines(arch),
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
    return combined, parse_ptxas_v(combined)


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    kernels = [
        kernel_entry(
            name,
            CUBIN_NAME,
            sha256_hex,
            args,
            warps,
            shared,
            grid,
            constexprs,
            ptxas_stats.get(name) if ptxas_stats else None,
        )
        for name, args, warps, shared, grid, constexprs in kernel_configs_for_arch(arch)
    ]
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_hc_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _arch_geometry(arch)
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set hc_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, arch=arch, sm=sm)
    if check_spills:
        verify_ptxas_stats(ptxas_stats)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None, arch=arch, sm=sm)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "hc_cuda")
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
    manifest = build_hc_cuda(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
