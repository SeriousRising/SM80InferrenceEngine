"""Build the raw-CUDA SM80 Split-V parallel lm_topk+argmax kernels without a GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "topk_cuda"

TOPK_CANDIDATES = 64
TOPK_FAST_CANDIDATES = 20
TOPK_MAX_SPLITS = 64
CHAIN_LINK_THREADS = 128
CHAIN_LINK_WARPS = 4
CHAIN_HIDDEN_SIZE = 2560
CHAIN_HC_STREAMS = 4

SPLIT_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("V", "i32"),
]

SPLIT20_PENALIZED_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
]

SPLIT20_PENALIZED_TREE_ARGUMENTS = SPLIT20_PENALIZED_ARGUMENTS + [
    ("step_anc_mask_ptr", "*u32"),
]

SPLIT20_PENALIZED_BATCH_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("row_to_slot_ptr", "*i32"),
    ("row_to_step_offset_ptr", "*i32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("vocab_words", "i32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
]

GATHER_LAST_ROWS_ARGUMENTS = [
    ("streams_b_ptr", "*bf16"),
    ("pending_block_ptr", "*bf16"),
    ("pending_injection_ptr", "*bf16"),
    ("query_starts_ptr", "*i32"),
    ("out_streams_ptr", "*bf16"),
    ("out_block_ptr", "*bf16"),
    ("out_injection_ptr", "*bf16"),
]

CHAIN_LINK_BATCH_ARGUMENTS = [
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("init_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_starts_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("batch_size", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
    ("streams_a_ptr", "*bf16"),
    ("hidden_norm_weight_ptr", "*bf16"),
    ("hidden_norm_out_ptr", "*bf16"),
    ("eps", "fp32"),
]

MERGE_ARGUMENTS = [
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_logits_ptr", "*fp32"),
    ("out_ids_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
]

ARGMAX_MERGE_ARGUMENTS = [
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
]

CHAIN_LINK_ARGUMENTS = [
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
]

CHAIN_LINK_V2_ARGUMENTS = CHAIN_LINK_ARGUMENTS + [
    ("absorb_last_row_ptr", "*i32"),
    ("streams_a_ptr", "*bf16"),
]

CHAIN_LINK_V4_ARGUMENTS = CHAIN_LINK_V2_ARGUMENTS + [
    ("hidden_norm_weight_ptr", "*bf16"),
    ("hidden_norm_out_ptr", "*bf16"),
    ("eps", "fp32"),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def compile_cubin(nvcc: str, source: Path, output: Path) -> None:
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def build_topk_cuda(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set topk_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / "lm_topk_splitv.cubin"
    compile_cubin(nvcc, SOURCE_DIR / "lm_topk_splitv.cu", cubin)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()

    kernels = [
        {
            "name": "lm_topk_split_cuda",
            "entry_symbol": "lm_topk_split_cuda",
            "arguments": arguments(SPLIT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk_merge_cuda",
            "entry_symbol": "lm_topk_merge_cuda",
            "arguments": arguments(MERGE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_split_cuda",
            "entry_symbol": "lm_topk20_split_cuda",
            "arguments": arguments(SPLIT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_merge_cuda",
            "entry_symbol": "lm_topk20_merge_cuda",
            "arguments": arguments(MERGE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_chain_step_link_cuda",
            "entry_symbol": "mtp_chain_step_link_cuda",
            "arguments": arguments(CHAIN_LINK_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "TOPK": TOPK_CANDIDATES,
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(1, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_chain_step_link_v2_cuda",
            "entry_symbol": "mtp_chain_step_link_v2_cuda",
            "arguments": arguments(CHAIN_LINK_V2_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "TOPK": TOPK_CANDIDATES,
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(1, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_chain_step_link_v3_cuda",
            "entry_symbol": "mtp_chain_step_link_v3_cuda",
            "arguments": arguments(CHAIN_LINK_V2_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "TOPK": TOPK_CANDIDATES,
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(1, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_argmax_split_cuda",
            "entry_symbol": "lm_argmax_split_cuda",
            "arguments": arguments(SPLIT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_argmax_merge_cuda",
            "entry_symbol": "lm_argmax_merge_cuda",
            "arguments": arguments(ARGMAX_MERGE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_chain_step_link_v4_cuda",
            "entry_symbol": "mtp_chain_step_link_v4_cuda",
            "arguments": arguments(CHAIN_LINK_V4_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "TOPK": TOPK_CANDIDATES,
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(1, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_penalized_split_cuda",
            "entry_symbol": "lm_topk20_penalized_split_cuda",
            "arguments": arguments(SPLIT20_PENALIZED_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_penalized_merge_cuda",
            "entry_symbol": "lm_topk20_penalized_merge_cuda",
            "arguments": arguments(MERGE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_penalized_tree_split_cuda",
            "entry_symbol": "lm_topk20_penalized_tree_split_cuda",
            "arguments": arguments(SPLIT20_PENALIZED_TREE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_gather_last_rows_cuda",
            "entry_symbol": "mtp_gather_last_rows_cuda",
            "arguments": arguments(GATHER_LAST_ROWS_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "mtp_chain_step_link_batch_cuda",
            "entry_symbol": "mtp_chain_step_link_batch_cuda",
            "arguments": arguments(CHAIN_LINK_BATCH_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "TOPK": TOPK_CANDIDATES,
                "HIDDEN_SIZE": CHAIN_HIDDEN_SIZE,
                "HC_STREAMS": CHAIN_HC_STREAMS,
            },
            "num_warps": CHAIN_LINK_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk20_penalized_batch_split_cuda",
            "entry_symbol": "lm_topk20_penalized_batch_split_cuda",
            "arguments": arguments(SPLIT20_PENALIZED_BATCH_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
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
