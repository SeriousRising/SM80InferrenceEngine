"""Build the raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY GDN prefill kernel pack (Wave Q8b)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas  # parse_ptxas_v: used by the tests
else:
    import _cuda_pack as pack
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "gdn_chunk_cuda"
SOURCE_FILE = SOURCE_DIR / "gdn_chunk_prefill.cu"
CUBIN_NAME = "gdn_chunk_prefill.cubin"

ARCH_HV: dict[str, int] = {"qwen38": 48, "qwen4_35b": 32}

GDN_H = 16
GDN_HV = 48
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


def verify_ptxas_stats(ptxas_stats: dict[str, dict[str, int]], *, require_all_kernels: bool = True) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=MAX_STATIC_SMEM_BYTES)
    for name, info in ptxas_stats.items():
        registers = info.get("registers", 0)
        if not 0 < registers <= 168:
            raise RuntimeError(f"{name}: expected register count in 1..168, got {registers}")


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    hv = pack.for_arch(ARCH_HV, arch)
    if arch == "qwen38":
        return ()
    return (f"-DGDN_HV={hv}",)


def kernel_configs_for_arch(
    arch: str = "qwen38",
) -> list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]]:
    hv = pack.for_arch(ARCH_HV, arch)
    value_dim = hv * GDN_V
    conv_dim = 2 * GDN_KEY_DIM + value_dim
    conv_chunks = conv_dim // GDN_K
    conv_state_seq_stride = conv_dim * GDN_CONV_STATE_STRIDE
    ba_stride = 2 * hv
    wy_prep_constexprs = {
        "H": GDN_H,
        "HV": hv,
        "K": GDN_K,
        "V": GDN_V,
        "CHUNK": GDN_CHUNK,
        "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
    }
    state_scan_constexprs = {
        "H": GDN_H,
        "HV": hv,
        "K": GDN_K,
        "V": GDN_V,
        "CHUNK": GDN_CHUNK,
        "BV": GDN_BV,
        "V_TILES": GDN_V_TILES,
        "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
    }
    conv_constexprs = {
        "H": GDN_H,
        "HV": hv,
        "K": GDN_K,
        "V": GDN_V,
        "CONV_DIM": conv_dim,
        "STATE_LEN": GDN_CONV_STATE_STRIDE,
        "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
        "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
        "BA_STRIDE": ba_stride,
        "TILE_T": GDN_CHUNK,
    }
    prep_grid = f"(cdiv(M, 64), B * {hv}, 1)"
    scan_grid = f"({GDN_V_TILES}, B * {hv}, 1)"
    conv_grid = f"(cdiv(M, 64), B * {conv_chunks}, 1)"
    warps = GDN_NUM_WARPS
    # (name, arguments, num_warps, shared_memory_bytes, grid, constexprs)
    return [
        (WY_PREP_KERNEL, WY_PREP_ARGUMENTS, warps, 0, prep_grid, wy_prep_constexprs),
        (STATE_SCAN_KERNEL, STATE_SCAN_ARGUMENTS, warps, 0, scan_grid, state_scan_constexprs),
        (CONV_PREPARE_BA_PREFILL_KERNEL, CONV_PREPARE_BA_PREFILL_ARGUMENTS, warps, 0, conv_grid, conv_constexprs),
        (STATE_SCAN_V4_KERNEL, STATE_SCAN_V4_ARGUMENTS, warps, 0, scan_grid, state_scan_constexprs),
        (CONV_PREPARE_BA_PREFILL_V4_KERNEL, CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS, warps, 0, conv_grid, conv_constexprs),
        (WY_PREP_V5_KERNEL, WY_PREP_V5_ARGUMENTS, warps, 0, prep_grid, wy_prep_constexprs),
        (STATE_SCAN_V5_KERNEL, STATE_SCAN_V5_ARGUMENTS, warps, 0, scan_grid, state_scan_constexprs),
        (CONV_PREPARE_BA_PREFILL_V5_KERNEL, CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS, warps, 0, conv_grid, conv_constexprs),
    ]


KERNEL_CONFIGS = kernel_configs_for_arch()


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, arch: str = "qwen38", sm: int = 80
) -> dict[str, dict[str, int]]:
    return pack.run_nvcc(pack.nvcc_command(
        nvcc, source, output, "--cubin", "--ptxas-options=-v", *arch_defines(arch), sm=sm
    ))


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    kernels = [
        pack.kernel_entry(*config, CUBIN_NAME, sha256_hex, ptxas_stats)
        for config in kernel_configs_for_arch(arch)
    ]
    return pack.cuda_manifest(kernels, sm, ptxas_stats)


def build_gdn_chunk_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.for_arch(ARCH_HV, arch)
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "gdn_chunk_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, arch=arch, sm=sm)
    if check_spills:
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)
    manifest = manifest_for_digest(pack.sha256_file(cubin), ptxas_stats, arch=arch, sm=sm)
    pack.write_manifest(out, manifest)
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
        "--arch",
        choices=pack.ARCH_CHOICES,
        default="qwen38",
        help="target model geometry (default: qwen38)",
    )
    parser.add_argument(
        "--sm",
        type=int,
        choices=pack.SM_CHOICES,
        default=80,
        help="target CUDA SM architecture (default: 80)",
    )
    parser.add_argument(
        "--no-check-spills",
        action="store_true",
        help="skip ptxas spill/smem verification",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="compile cubin and write manifest (default: dry-run)",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, arch=args.arch, sm=args.sm)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "arch": args.arch,
                    "sm": args.sm,
                    "target": manifest["target"],
                    "defines": list(arch_defines(args.arch)),
                    "kernels": len(manifest["kernels"]),
                }
            )
        )
        return 0
    manifest = build_gdn_chunk_cuda(
        args.out,
        nvcc=args.nvcc,
        check_spills=not args.no_check_spills,
        arch=args.arch,
        sm=args.sm,
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
