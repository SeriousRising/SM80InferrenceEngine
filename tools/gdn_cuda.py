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
GDN_CONV_DIM = 10240
GDN_VALUE_DIM = 6144
GDN_SEQLEN = 5
GDN_SEQLEN_K8 = 8
GDN_CONV_STATE_LEN = 7
GDN_SNAPSHOT_TOKENS = 5
GDN_SNAPSHOT_TOKENS_K8 = 8
GDN_CONV_STATE_SEQ_STRIDE = GDN_CONV_DIM * GDN_CONV_STATE_LEN
GDN_INDICES_SEQ_STRIDE = 5
GDN_INDICES_SEQ_STRIDE_K8 = 8
GDN_BA_STRIDE = 96
GDN_CONV_PREPARE_WARPS = 4
GDN_GATED_NORM_WARPS = 1
GDN_BATCH_COMMIT_WARPS = 4
QSA_INDEX_DIM = 128
QSA_RING = 8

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

RECURRENT_FUSED_NORM_ARGUMENTS = RECURRENT_ARGUMENTS + [
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("gated_out_ptr", "*bf16"),
    ("cta_sq_ptr", "*fp32"),
    ("cta_done_ptr", "*u32"),
    ("eps", "fp32"),
    ("qkvz_stride", "i32"),
    ("indices_seq_stride", "i32"),
]

CONV_PREPARE_BA_ARGUMENTS = [
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("snapshot_ptr", "*bf16"),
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

GATED_RMS_NORM_ARGUMENTS = [
    ("core_ptr", "*bf16"),
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("eps", "fp32"),
    ("tokens", "i32"),
    ("qkvz_stride", "i32"),
]

BATCH_COMMIT_RESTORE_ARGUMENTS = [
    ("gdn_snap_ptrs", "*u64"),
    ("gdn_conv_ptrs", "*u64"),
    ("qsa_snap_ptrs", "*u64"),
    ("qsa_ring_ptrs", "*u64"),
    ("gdn_slots", "u64"),
    ("gdn_accepted", "u64"),
    ("qsa_pack0", "u64"),
    ("qsa_pack1", "u64"),
    ("qsa_pack2", "u64"),
    ("qsa_pack3", "u64"),
    ("num_gdn_layers", "i32"),
    ("gdn_restores", "i32"),
    ("num_qsa_layers", "i32"),
    ("qsa_restores", "i32"),
    ("snapshot_tokens", "i32"),
]

RECURRENT_TREE_ARGUMENTS = RECURRENT_ARGUMENTS + [
    ("tree_parent", "*i32"),
]

CONV_PREPARE_BA_TREE_ARGUMENTS = CONV_PREPARE_BA_ARGUMENTS + [
    ("tree_conv_anc_ptr", "*i32"),
]

PLE_SHORT_CONV_TREE_ARGUMENTS = [
    ("x_ptr", "*bf16"),
    ("state_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("residual_ptr", "*bf16"),
    ("outer_residual_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("history_ptr", "*bf16"),
    ("state_indices_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("tree_ple_anc_ptr", "*i32"),
    ("tokens", "i32"),
]

DELTA_REPLAY_COMMON_ARGUMENTS = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
]

DELTA_REPLAY_FUSED_NORM_ARGUMENTS = DELTA_REPLAY_COMMON_ARGUMENTS + [
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("gated_out_ptr", "*bf16"),
    ("cta_sq_ptr", "*fp32"),
    ("cta_done_ptr", "*u32"),
    ("eps", "fp32"),
    ("qkvz_stride", "i32"),
]

DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL = "gdn_recurrent_delta_replay_k8_batch_fused_norm"
DELTA_REPLAY_BATCH_FUSED_NORM_ARGUMENTS = [
    arg for arg in DELTA_REPLAY_FUSED_NORM_ARGUMENTS
    if arg[0] not in {"o", "cta_sq_ptr", "cta_done_ptr"}
]

DELTA_REPLAY_TREE_ARGUMENTS = DELTA_REPLAY_COMMON_ARGUMENTS + [
    ("tree_parent", "*i32"),
]

FLUSH_DELTA_REPLAY_ARGUMENTS = [
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("N", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
]

PLE_CHANNELS = 10240
PLE_STATE_LEN = 9
PLE_KERNEL_SIZE = 4
PLE_DILATION = 3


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
        {
            "name": "gdn_conv_prepare_ba_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_cuda",
            "arguments": arguments(CONV_PREPARE_BA_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": GDN_CONV_DIM,
                "SEQLEN": GDN_SEQLEN,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS,
                "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
                "BA_STRIDE": GDN_BA_STRIDE,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_conv_prepare_ba_window_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_window_cuda",
            "arguments": arguments(CONV_PREPARE_BA_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": GDN_CONV_DIM,
                "SEQLEN": GDN_SEQLEN,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS,
                "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
                "BA_STRIDE": GDN_BA_STRIDE,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_conv_prepare_ba_k8_window_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_k8_window_cuda",
            "arguments": arguments(CONV_PREPARE_BA_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": GDN_CONV_DIM,
                "SEQLEN": 8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": 8,
                "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
                "STRIDE_STATE_INDICES": 8,
                "BA_STRIDE": GDN_BA_STRIDE,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_gated_rms_norm_cuda",
            "entry_symbol": "gdn_gated_rms_norm_cuda",
            "arguments": arguments(GATED_RMS_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "HV": 48,
                "V": GDN_V,
                "VALUE_DIM": GDN_VALUE_DIM,
            },
            "num_warps": GDN_GATED_NORM_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_warp_k8",
            "entry_symbol": "gdn_recurrent_warp_k8",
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
                "SEQLEN": GDN_SEQLEN_K8,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_conv_prepare_ba_k8_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_k8_cuda",
            "arguments": arguments(CONV_PREPARE_BA_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": GDN_CONV_DIM,
                "SEQLEN": GDN_SEQLEN_K8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
                "BA_STRIDE": GDN_BA_STRIDE,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_batch_commit_restore_cuda",
            "entry_symbol": "gdn_batch_commit_restore_cuda",
            "arguments": arguments(BATCH_COMMIT_RESTORE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "CONV_DIM": GDN_CONV_DIM,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "INDEX_DIM": QSA_INDEX_DIM,
                "RING": QSA_RING,
            },
            "num_warps": GDN_BATCH_COMMIT_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(80, B, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_warp_k8_fused_norm",
            "entry_symbol": "gdn_recurrent_warp_k8_fused_norm",
            "arguments": arguments(RECURRENT_FUSED_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "VALUE_DIM": GDN_VALUE_DIM,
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
        {
            "name": "gdn_recurrent_warp_tree_k8",
            "entry_symbol": "gdn_recurrent_warp_tree_k8",
            "arguments": arguments(RECURRENT_TREE_ARGUMENTS),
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
                "SEQLEN": GDN_SEQLEN_K8,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_conv_prepare_ba_tree_k8_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_tree_k8_cuda",
            "arguments": arguments(CONV_PREPARE_BA_TREE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": GDN_CONV_DIM,
                "SEQLEN": GDN_SEQLEN_K8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
                "BA_STRIDE": GDN_BA_STRIDE,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "ple_short_conv_tree_k8_cuda",
            "entry_symbol": "ple_short_conv_tree_k8_cuda",
            "arguments": arguments(PLE_SHORT_CONV_TREE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "C": PLE_CHANNELS,
                "STATE_LEN": PLE_STATE_LEN,
                "KERNEL_SIZE": PLE_KERNEL_SIZE,
                "DILATION": PLE_DILATION,
                "MAX_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_gated_rms_norm_v2_cuda",
            "entry_symbol": "gdn_gated_rms_norm_v2_cuda",
            "arguments": arguments(GATED_RMS_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "HV": 48,
                "V": GDN_V,
                "VALUE_DIM": GDN_VALUE_DIM,
            },
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 12, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_delta_replay_k8",
            "entry_symbol": "gdn_recurrent_delta_replay_k8",
            "arguments": arguments(DELTA_REPLAY_COMMON_ARGUMENTS),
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
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_delta_replay_k8_fused_norm",
            "entry_symbol": "gdn_recurrent_delta_replay_k8_fused_norm",
            "arguments": arguments(DELTA_REPLAY_FUSED_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "VALUE_DIM": GDN_VALUE_DIM,
                "LANES_PER_ROW": decode_lanes,
                "R_V": decode_r_v,
                "WARPS_PER_BLOCK": decode_warps,
                "V_TILES": decode_v_tiles,
                "STREAMING_STORE": streaming_store,
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_delta_replay_tree_k8",
            "entry_symbol": "gdn_recurrent_delta_replay_tree_k8",
            "arguments": arguments(DELTA_REPLAY_TREE_ARGUMENTS),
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
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_flush_delta_replay_cuda",
            "entry_symbol": "gdn_flush_delta_replay_cuda",
            "arguments": arguments(FLUSH_DELTA_REPLAY_ARGUMENTS),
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
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": decode_warps,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({decode_v_tiles}, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_recurrent_delta_replay_k8_v2",
            "entry_symbol": "gdn_recurrent_delta_replay_k8_v2",
            "arguments": arguments(DELTA_REPLAY_COMMON_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16,
                "HV": 48,
                "K": 128,
                "V": GDN_V,
                "LANES_PER_ROW": 32,
                "R_V": 4,
                "WARPS_PER_BLOCK": 8,
                "V_TILES": 4,
                "STREAMING_STORE": 1,
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(4, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
    ]

    # The fused kernel preserves the 16-lane reference reduction tree.
    if decode_lanes == GDN_DECODE_LANES_PER_ROW:
        kernels.append({
            "name": DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL,
            "entry_symbol": DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL,
            "arguments": arguments(DELTA_REPLAY_BATCH_FUSED_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": GDN_V,
                "VALUE_DIM": GDN_VALUE_DIM, "LANES_PER_ROW": 16, "R_V": 4,
                "WARPS_PER_BLOCK": 16, "V_TILES": 1, "STREAMING_STORE": 1,
                "MAX_STEPS": GDN_SEQLEN_K8,
            },
            "num_warps": 16,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(1, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        })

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
