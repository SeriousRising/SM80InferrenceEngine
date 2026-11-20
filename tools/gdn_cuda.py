"""Build the raw-CUDA SM80 sub-warp-private-row GDN recurrence kernels without a GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "gdn_cuda"

GDN_PREFILL_LANES_PER_ROW = 8
GDN_PREFILL_R_V = 1
GDN_PREFILL_WARPS_PER_BLOCK = 2

GDN_DECODE_LANES_PER_ROW = 16
GDN_DECODE_R_V = 2
GDN_DECODE_WARPS_PER_BLOCK = 2

GDN_STREAMING_STORE = 0
GDN_V = 128

PREFILL_PREPARE_ARGUMENTS = [
    ("conv_ptr", "*bf16"),
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("dt_bias_ptr", "*bf16"),
    ("prepared_q_ptr", "*fp32"),
    ("prepared_k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
]

RECURRENT_ARGUMENTS = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]


def v_tiles_for(lanes_per_row: int, r_v: int, warps_per_block: int) -> int:
    if lanes_per_row not in (4, 8, 16, 32):
        raise ValueError(f"lanes_per_row must be 4, 8, 16, or 32, got {lanes_per_row}")
    if r_v <= 0 or warps_per_block <= 0:
        raise ValueError(
            f"r_v and warps_per_block must be positive, got r_v={r_v}, warps_per_block={warps_per_block}"
        )
    rows_per_block = (32 // lanes_per_row) * r_v * warps_per_block
    if GDN_V % rows_per_block != 0:
        raise ValueError(f"GDN_V={GDN_V} must be divisible by rows_per_block={rows_per_block}")
    return GDN_V // rows_per_block


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    prefill_lanes: int = GDN_PREFILL_LANES_PER_ROW,
    prefill_r_v: int = GDN_PREFILL_R_V,
    prefill_warps: int = GDN_PREFILL_WARPS_PER_BLOCK,
    decode_lanes: int = GDN_DECODE_LANES_PER_ROW,
    decode_r_v: int = GDN_DECODE_R_V,
    decode_warps: int = GDN_DECODE_WARPS_PER_BLOCK,
    streaming_store: int = GDN_STREAMING_STORE,
    extra_flags: tuple[str, ...] = (),
) -> None:
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            f"-DGDN_PREFILL_LANES_PER_ROW={prefill_lanes}",
            f"-DGDN_PREFILL_R_V={prefill_r_v}",
            f"-DGDN_PREFILL_WARPS_PER_BLOCK={prefill_warps}",
            f"-DGDN_DECODE_LANES_PER_ROW={decode_lanes}",
            f"-DGDN_DECODE_R_V={decode_r_v}",
            f"-DGDN_DECODE_WARPS_PER_BLOCK={decode_warps}",
            f"-DGDN_STREAMING_STORE={streaming_store}",
            *extra_flags,
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def build_gdn_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    lanes_per_row: int | None = None,
    r_v: int | None = None,
    warps_per_block: int | None = None,
    streaming_store: int = GDN_STREAMING_STORE,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set gdn_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    prefill_lanes = GDN_PREFILL_LANES_PER_ROW if lanes_per_row is None else lanes_per_row
    prefill_r_v = GDN_PREFILL_R_V if r_v is None else r_v
    prefill_warps = GDN_PREFILL_WARPS_PER_BLOCK if warps_per_block is None else warps_per_block
    decode_lanes = GDN_DECODE_LANES_PER_ROW if lanes_per_row is None else lanes_per_row
    decode_r_v = GDN_DECODE_R_V if r_v is None else r_v
    decode_warps = GDN_DECODE_WARPS_PER_BLOCK if warps_per_block is None else warps_per_block

    prefill_v_tiles = v_tiles_for(prefill_lanes, prefill_r_v, prefill_warps)
    decode_v_tiles = v_tiles_for(decode_lanes, decode_r_v, decode_warps)
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / "gdn_warp.cubin"
    compile_cubin(
        nvcc,
        SOURCE_DIR / "gdn_warp.cu",
        cubin,
        prefill_lanes=prefill_lanes,
        prefill_r_v=prefill_r_v,
        prefill_warps=prefill_warps,
        decode_lanes=decode_lanes,
        decode_r_v=decode_r_v,
        decode_warps=decode_warps,
        streaming_store=streaming_store,
    )
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()

    kernels = [
        {
            "name": "gdn_prefill_prepare",
            "entry_symbol": "gdn_prefill_prepare",
            "arguments": arguments(PREFILL_PREPARE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"H": 16, "HV": 48, "K": 128, "V": GDN_V, "CONV_DIM": 10240},
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_prefill_warp",
            "entry_symbol": "gdn_prefill_warp",
            "arguments": arguments(RECURRENT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "LANES_PER_ROW": prefill_lanes,
                "R_V": prefill_r_v,
                "WARPS_PER_BLOCK": prefill_warps,
                "V_TILES": prefill_v_tiles,
            },
            "num_warps": prefill_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({prefill_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_warp",
            "entry_symbol": "gdn_recurrent_warp",
            "arguments": arguments(RECURRENT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "LANES_PER_ROW": decode_lanes,
                "R_V": decode_r_v,
                "WARPS_PER_BLOCK": decode_warps,
                "V_TILES": decode_v_tiles,
                "STREAMING_STORE": streaming_store,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
    ]

    manifest = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
