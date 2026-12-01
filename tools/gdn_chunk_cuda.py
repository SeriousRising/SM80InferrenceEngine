"""Build the raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY GDN prefill kernel pack (Wave Q8b)."""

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
SOURCE_DIR = ROOT / "kernels" / "gdn_chunk_cuda"
SOURCE_FILE = SOURCE_DIR / "gdn_chunk_prefill.cu"
CUBIN_NAME = "gdn_chunk_prefill.cubin"

GDN_H = 16
GDN_HV = 48
GDN_GROUP = GDN_HV // GDN_H
GDN_K = 128
GDN_V = 128
GDN_CHUNK = 64
GDN_BV = 32
GDN_V_TILES = GDN_V // GDN_BV
GDN_NUM_WARPS = 4
GDN_INDICES_SEQ_STRIDE = 5
GDN_KEY_DIM = GDN_H * GDN_K
GDN_VALUE_DIM = GDN_HV * GDN_V
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM
GDN_CONV_CHUNKS = GDN_CONV_DIM // GDN_K
GDN_CONV_STATE_STRIDE = 7
GDN_CONV_STATE_SEQ_STRIDE = GDN_CONV_DIM * GDN_CONV_STATE_STRIDE
GDN_BA_STRIDE = 2 * GDN_HV
MAX_STATIC_SMEM_BYTES = 32 * 1024

WY_PREP_KERNEL = "gdn_chunk64_wy_prep_cuda"
WY_PREP_V5_KERNEL = "gdn_chunk64_wy_prep_v5_cuda"
STATE_SCAN_KERNEL = "gdn_chunk64_state_scan_cuda"
STATE_SCAN_V4_KERNEL = "gdn_chunk64_state_scan_v4_cuda"
STATE_SCAN_V5_KERNEL = "gdn_chunk64_state_scan_v5_cuda"
CONV_PREPARE_BA_PREFILL_KERNEL = "gdn_conv_prepare_ba_prefill_cuda"
CONV_PREPARE_BA_PREFILL_V4_KERNEL = "gdn_conv_prepare_ba_prefill_v4_cuda"
CONV_PREPARE_BA_PREFILL_V5_KERNEL = "gdn_conv_prepare_ba_prefill_v5_cuda"

WY_PREP_ARGUMENTS: list[tuple[str, str]] = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

WY_PREP_V5_ARGUMENTS: list[tuple[str, str]] = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("p_out", "*bf16"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

STATE_SCAN_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

STATE_SCAN_V4_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*bf16"),
    *STATE_SCAN_ARGUMENTS[1:],
]

STATE_SCAN_V5_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("p_in", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

WY_PREP_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CHUNK": GDN_CHUNK,
    "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
}

STATE_SCAN_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CHUNK": GDN_CHUNK,
    "BV": GDN_BV,
    "V_TILES": GDN_V_TILES,
    "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
}

CONV_PREPARE_BA_PREFILL_ARGUMENTS: list[tuple[str, str]] = [
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*fp32"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
]

CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS: list[tuple[str, str]] = [
    (name, "*bf16" if name == "q_ptr" else kind)
    for name, kind in CONV_PREPARE_BA_PREFILL_ARGUMENTS
]

CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS: list[tuple[str, str]] = list(
    CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS
)

CONV_PREPARE_BA_PREFILL_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CONV_DIM": GDN_CONV_DIM,
    "STATE_LEN": GDN_CONV_STATE_STRIDE,
    "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
    "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
    "BA_STRIDE": GDN_BA_STRIDE,
    "TILE_T": GDN_CHUNK,
}

# (name, arguments, num_warps, shared_memory_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        WY_PREP_KERNEL,
        WY_PREP_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        "(cdiv(M, 64), B * 48, 1)",
        WY_PREP_CONSTEXPRS,
    ),
    (
        STATE_SCAN_KERNEL,
        STATE_SCAN_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_KERNEL,
        CONV_PREPARE_BA_PREFILL_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
    (
        STATE_SCAN_V4_KERNEL,
        STATE_SCAN_V4_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_V4_KERNEL,
        CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
    (
        WY_PREP_V5_KERNEL,
        WY_PREP_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        "(cdiv(M, 64), B * 48, 1)",
        WY_PREP_CONSTEXPRS,
    ),
    (
        STATE_SCAN_V5_KERNEL,
        STATE_SCAN_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_V5_KERNEL,
        CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
]


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = True,
) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=max_smem_bytes)
    for name, info in ptxas_stats.items():
        registers = info.get("registers", 0)
        if not 0 < registers <= 168:
            raise RuntimeError(f"{name}: expected register count in 1..168, got {registers}")


def compile_cubin(nvcc: str, source: Path, output: Path) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "--cubin",
            "--ptxas-options=-v",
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
) -> dict[str, Any]:
    kernels = []
    for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS:
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": dict(constexprs),
            "num_warps": warps,
            "num_stages": 1,
            "shared_memory_bytes": shared,
            "grid": grid,
            "cubin": CUBIN_NAME,
            "sha256": sha256_hex,
        }
        if ptxas_stats and name in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[name])
        kernels.append(entry)
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_gdn_chunk_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set gdn_chunk_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin)
    if check_spills:
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None)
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
        default=ROOT / "build" / "kernels" / "gdn_chunk_cuda",
        help="output directory for cubin and manifest.json",
    )
    parser.add_argument("--nvcc", type=str, default=None, help="path to nvcc binary")
    parser.add_argument(
        "--no-check-spills",
        action="store_true",
        help="skip ptxas spill/smem verification",
    )
    args = parser.parse_args(argv)
    manifest = build_gdn_chunk_cuda(
        args.out,
        nvcc=args.nvcc,
        check_spills=not args.no_check_spills,
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
