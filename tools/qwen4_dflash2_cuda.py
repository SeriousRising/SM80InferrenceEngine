"""Build the raw-CUDA SM80 Qwen4 DFlash2 kernel pack without a GPU."""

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
SOURCE_DIR = ROOT / "kernels" / "qwen4_dflash2_cuda"
SOURCE_FILE = SOURCE_DIR / "dflash2_kernels.cu"
CUBIN_NAME = "qwen4_dflash2.cubin"
MAX_STATIC_SMEM_BYTES = 48 * 1024

# (name, arguments, warps, shared_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        "dflash2_hc_combine_mean_2048_cuda",
        [
            ("streams_b", "*bf16"),
            ("pending_block", "*bf16"),
            ("pending_injection", "*bf16"),
            ("taps_out", "*bf16"),
            ("tap_idx", "u32"),
            ("num_taps", "u32"),
            ("rows", "u32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
        {"H": 2048, "HC": 4},
    ),
    (
        "dflash2_rmsnorm_2048_cuda",
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("out", "*bf16"),
            ("rows", "u32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
        {"H": 2048},
    ),
    (
        "dflash2_add_rmsnorm_2048_cuda",
        [
            ("h", "*bf16"),
            ("residual", "*bf16"),
            ("w", "*bf16"),
            ("out", "*bf16"),
            ("rows", "u32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
        {"H": 2048},
    ),
    (
        "dflash2_gconv_prepare_2048_cuda",
        [
            ("x", "*bf16"),
            ("coef", "*bf16"),
            ("base_side0", "*bf16"),
            ("out", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 8, 1)",
        {"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8},
    ),
    (
        "dflash2_gconv_finish_2048_cuda",
        [
            ("x", "*bf16"),
            ("coef", "*bf16"),
            ("base_side1", "*bf16"),
            ("out", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 8, 1)",
        {"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8},
    ),
    (
        "dflash2_gconv_finish_add_rmsnorm_2048_cuda",
        [
            ("x", "*bf16"),
            ("coef", "*bf16"),
            ("base_side1", "*bf16"),
            ("residual", "*bf16"),
            ("w", "*bf16"),
            ("out", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 8, 1)",
        {"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8},
    ),
    (
        "dflash2_k_norm_rope_ring_write_cuda",
        [
            ("kv_in", "*bf16"),
            ("k_norm_w", "*bf16"),
            ("slots", "*i32"),
            ("positions", "*i32"),
            ("k_ring", "*bf16"),
            ("v_ring", "*bf16"),
            ("layer_idx", "u32"),
            ("num_layers", "u32"),
            ("rows", "u32"),
        ],
        2,
        0,
        "(rows, 1, 1)",
        {"KV_HEADS": 2, "D": 128, "WINDOW": 2048},
    ),
    (
        "dflash2_qk_norm_rope_block_cuda",
        [
            ("qkv_in_out", "*bf16"),
            ("q_norm_w", "*bf16"),
            ("k_norm_w", "*bf16"),
            ("positions", "*i32"),
            ("rows", "u32"),
        ],
        4,
        0,
        "(rows, 18, 1)",
        {"Q_HEADS": 16, "KV_HEADS": 2, "D": 128},
    ),
    (
        "dflash2_attn_causal_swa_split_cuda",
        [
            ("qkv_block", "*bf16"),
            ("k_ring", "*bf16"),
            ("v_ring", "*bf16"),
            ("slots", "*i32"),
            ("anchor_positions", "*i32"),
            ("ctx_lens", "*i32"),
            ("layer_idx", "u32"),
            ("num_layers", "u32"),
            ("splits", "u32"),
            ("partial_out", "*fp32"),
            ("partial_lse", "*fp32"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch * 2 * splits, 8, 1)",
        {
            "Q_HEADS": 16,
            "KV_HEADS": 2,
            "D": 128,
            "WINDOW": 2048,
            "BLOCK": 8,
            "MAX_SPLITS": 16,
        },
    ),
    (
        "dflash2_attn_causal_swa_merge_cuda",
        [
            ("partial_out", "*fp32"),
            ("partial_lse", "*fp32"),
            ("out", "*bf16"),
            ("splits", "u32"),
            ("batch", "u32"),
        ],
        4,
        0,
        "(batch * 8, 16, 1)",
        {"Q_HEADS": 16, "D": 128, "BLOCK": 8, "MAX_SPLITS": 16},
    ),
    (
        "dflash2_silu_mul_6144_cuda",
        [
            ("gate_up", "*bf16"),
            ("out", "*bf16"),
            ("rows", "u32"),
        ],
        8,
        0,
        "(rows, 3, 1)",
        {"INTER": 6144},
    ),
    (
        "dflash2_embed_block_2048_cuda",
        [
            ("embed_table", "*bf16"),
            ("anchors", "*i32"),
            ("out", "*bf16"),
            ("mask_token_id", "u32"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 8, 1)",
        {"H": 2048, "BLOCK": 8},
    ),
    (
        "dflash2_selector_walk_cuda",
        [
            ("pred_cb", "*bf16"),
            ("succ_cb", "*bf16"),
            ("hp", "*bf16"),
            ("anchors", "*i32"),
            ("cand_ids", "*i32"),
            ("unary_vals", "*fp32"),
            ("uniforms", "*fp32"),
            ("temperatures", "*fp32"),
            ("greedy_mask", "*u8"),
            ("draft_tokens_out", "*i32"),
            ("q_rows_out", "*fp32"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 1, 1)",
        {"RANK": 256, "TOPK": 16, "STEPS": 7},
    ),
    (
        "dflash2_mtp_fusion_prep_2048_cuda",
        [
            ("res_buf", "*bf16"),
            ("prev_hidden", "*bf16"),
            ("slots", "*i32"),
            ("enorm_w", "*bf16"),
            ("hnorm_w", "*bf16"),
            ("out_4096", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 1, 1)",
        {"H": 2048, "BLOCK": 8},
    ),
    (
        "dflash2_mtp_fusion_apply_2048_cuda",
        [
            ("fused", "*bf16"),
            ("gate", "*bf16"),
            ("ctx_lens", "*i32"),
            ("min_ctx", "u32"),
            ("res_buf", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 1, 1)",
        {"H": 2048, "BLOCK": 8},
    ),
    (
        "dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda",
        [
            ("x", "*bf16"),
            ("coef", "*bf16"),
            ("base_side1", "*bf16"),
            ("residual", "*bf16"),
            ("w", "*bf16"),
            ("out", "*bf16"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch, 8, 1)",
        {"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8},
    ),
    (
        "dflash2_qsa_q_norm_rope_block_cuda",
        [
            ("qg_in_out", "*bf16"),
            ("q_norm_w", "*bf16"),
            ("positions", "*i32"),
            ("rows", "u32"),
        ],
        8,
        0,
        "(rows, 16, 1)",
        {"Q_HEADS": 16, "QSA_D": 256, "QSA_ROTARY": 64},
    ),
    (
        "dflash2_qsa_sparse_attn_split_cuda",
        [
            ("qg_block", "*bf16"),
            ("k_cache", "*bf16"),
            ("v_cache", "*bf16"),
            ("slot_sel", "*i32"),
            ("slots", "*i32"),
            ("anchor_positions", "*i32"),
            ("ctx_lens", "*i32"),
            ("layer_idx", "u32"),
            ("num_layers", "u32"),
            ("max_context", "u32"),
            ("min_ctx", "u32"),
            ("splits", "u32"),
            ("partial_out", "*fp32"),
            ("partial_lse", "*fp32"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch * 2 * splits, 8, 1)",
        {
            "Q_HEADS": 16,
            "KV_HEADS": 2,
            "QSA_D": 256,
            "QSA_SEL_STRIDE": 2052,
            "BLOCK": 8,
            "MAX_SPLITS": 16,
        },
    ),
    (
        "dflash2_qsa_sparse_attn_merge_gate_cuda",
        [
            ("partial_out", "*fp32"),
            ("partial_lse", "*fp32"),
            ("qg_block", "*bf16"),
            ("out", "*bf16"),
            ("splits", "u32"),
            ("batch", "u32"),
        ],
        8,
        0,
        "(batch * 8, 16, 1)",
        {"Q_HEADS": 16, "QSA_D": 256, "BLOCK": 8, "MAX_SPLITS": 16},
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
        "constexprs": dict(constexprs),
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


SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    sm: int = 80,
) -> tuple[str, dict[str, dict[str, int]]]:
    sm = _validate_sm(sm)
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            "-Xptxas=-v",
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
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return combined, parse_ptxas_v(combined)


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    sm: int = 80,
) -> dict[str, Any]:
    sm = _validate_sm(sm)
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
        for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS
    ]
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_qwen4_dflash2_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    sm: int = 80,
) -> dict[str, Any]:
    sm = _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set qwen4_dflash2 (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    if check_spills:
        verify_ptxas_stats(ptxas_stats)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None, sm=sm)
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
        default=ROOT / "build" / "kernels" / "qwen4_dflash2",
        help="output directory for qwen4_dflash2.cubin and manifest.json",
    )
    parser.add_argument("--nvcc", type=str, default=None, help="path to nvcc binary")
    parser.add_argument(
        "--sm",
        type=int,
        choices=SM_CHOICES,
        default=80,
        help="CUDA SM architecture target (default: 80)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="compile cubin and write manifest (default: dry-run)",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, sm=args.sm)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "format": manifest["format"],
                    "sm": args.sm,
                    "cubin": CUBIN_NAME,
                    "source": str(SOURCE_FILE),
                    "out": str(args.out),
                    "kernels": [k["name"] for k in manifest["kernels"]],
                }
            )
        )
        return 0
    manifest = build_qwen4_dflash2_cuda(args.out, nvcc=args.nvcc, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
