"""Build the raw-CUDA SM80 sub-warp-private-row GDN recurrence kernels without a GPU."""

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
SOURCE_DIR = ROOT / "kernels" / "gdn_cuda"

ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm
ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {"HV": 48, "PLE_CHANNELS": 10240},
    "qwen4_35b": {"HV": 32, "PLE_CHANNELS": 8192},
}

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
    sm: int = 80,
) -> None:
    _validate_sm(sm)
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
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


def _arch_params(arch: str) -> dict[str, int]:
    if arch not in ARCH_GEOMETRY:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    hv = ARCH_GEOMETRY[arch]["HV"]
    ple_channels = ARCH_GEOMETRY[arch]["PLE_CHANNELS"]
    value_dim = hv * GDN_V
    conv_dim = 2 * 16 * 128 + value_dim
    return {
        "HV": hv,
        "VALUE_DIM": value_dim,
        "CONV_DIM": conv_dim,
        "CONV_CHUNKS": conv_dim // 128,
        "CONV_STATE_SEQ_STRIDE": conv_dim * GDN_CONV_STATE_LEN,
        "BA_STRIDE": 2 * hv,
        "PLE_CHANNELS": ple_channels,
        "PLE_CHUNKS": ple_channels // 128,
        "GATED_NORM_V2_GROUPS": hv // 4,
    }


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    params = _arch_params(arch)
    if arch == "qwen38":
        return ()
    return (
        f"-DGDN_HV={params['HV']}",
        f"-DPLE_CHANNELS={params['PLE_CHANNELS']}",
    )


def manifest_for_digest(
    digest: str,
    *,
    prefill_lanes: int = GDN_PREFILL_LANES_PER_ROW,
    prefill_r_v: int = GDN_PREFILL_R_V,
    prefill_warps: int = GDN_PREFILL_WARPS_PER_BLOCK,
    decode_lanes: int = GDN_DECODE_LANES_PER_ROW,
    decode_r_v: int = GDN_DECODE_R_V,
    decode_warps: int = GDN_DECODE_WARPS_PER_BLOCK,
    streaming_store: int = GDN_STREAMING_STORE,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    p = _arch_params(arch)
    hv = p["HV"]
    conv_dim = p["CONV_DIM"]
    conv_chunks = p["CONV_CHUNKS"]
    value_dim = p["VALUE_DIM"]
    conv_state_seq_stride = p["CONV_STATE_SEQ_STRIDE"]
    ba_stride = p["BA_STRIDE"]
    ple_channels = p["PLE_CHANNELS"]
    ple_chunks = p["PLE_CHUNKS"]
    v2_groups = p["GATED_NORM_V2_GROUPS"]
    prefill_v_tiles = v_tiles_for(prefill_lanes, prefill_r_v, prefill_warps)
    decode_v_tiles = v_tiles_for(decode_lanes, decode_r_v, decode_warps)

    kernels = [
        {
            "name": "gdn_prefill_prepare",
            "entry_symbol": "gdn_prefill_prepare",
            "arguments": arguments(PREFILL_PREPARE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"H": 16, "HV": hv, "K": 128, "V": GDN_V, "CONV_DIM": conv_dim},
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(M, {conv_chunks}, 1)",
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
                "HV": hv,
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
            "grid": f"({prefill_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": conv_dim,
                "SEQLEN": GDN_SEQLEN,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS,
                "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
                "BA_STRIDE": ba_stride,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(B, {conv_chunks}, 1)",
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
                "HV": hv,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": conv_dim,
                "SEQLEN": GDN_SEQLEN,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS,
                "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
                "BA_STRIDE": ba_stride,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(B, {conv_chunks}, 1)",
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
                "HV": hv,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": conv_dim,
                "SEQLEN": 8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": 8,
                "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
                "STRIDE_STATE_INDICES": 8,
                "BA_STRIDE": ba_stride,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(B, {conv_chunks}, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_gated_rms_norm_cuda",
            "entry_symbol": "gdn_gated_rms_norm_cuda",
            "arguments": arguments(GATED_RMS_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "HV": hv,
                "V": GDN_V,
                "VALUE_DIM": value_dim,
            },
            "num_warps": GDN_GATED_NORM_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(M, {hv}, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": conv_dim,
                "SEQLEN": GDN_SEQLEN_K8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
                "BA_STRIDE": ba_stride,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(B, {conv_chunks}, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_batch_commit_restore_cuda",
            "entry_symbol": "gdn_batch_commit_restore_cuda",
            "arguments": arguments(BATCH_COMMIT_RESTORE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "CONV_DIM": conv_dim,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "INDEX_DIM": QSA_INDEX_DIM,
                "RING": QSA_RING,
            },
            "num_warps": GDN_BATCH_COMMIT_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"({conv_chunks}, B, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
                "K": 128,
                "V": GDN_V,
                "CONV_DIM": conv_dim,
                "SEQLEN": GDN_SEQLEN_K8,
                "STATE_LEN": GDN_CONV_STATE_LEN,
                "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
                "STRIDE_CONV_STATE_SEQ": conv_state_seq_stride,
                "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
                "BA_STRIDE": ba_stride,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(B, {conv_chunks}, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "ple_short_conv_tree_k8_cuda",
            "entry_symbol": "ple_short_conv_tree_k8_cuda",
            "arguments": arguments(PLE_SHORT_CONV_TREE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "C": ple_channels,
                "STATE_LEN": PLE_STATE_LEN,
                "KERNEL_SIZE": PLE_KERNEL_SIZE,
                "DILATION": PLE_DILATION,
                "MAX_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
            },
            "num_warps": GDN_CONV_PREPARE_WARPS,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(M, {ple_chunks}, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
        {
            "name": "gdn_gated_rms_norm_v2_cuda",
            "entry_symbol": "gdn_gated_rms_norm_v2_cuda",
            "arguments": arguments(GATED_RMS_NORM_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "HV": hv,
                "V": GDN_V,
                "VALUE_DIM": value_dim,
            },
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": f"(M, {v2_groups}, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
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
                "HV": hv,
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
            "grid": f"({decode_v_tiles}, B * {hv}, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest,
        },
    ]

    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }


def build_gdn_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    lanes_per_row: int | None = None,
    r_v: int | None = None,
    warps_per_block: int | None = None,
    streaming_store: int = GDN_STREAMING_STORE,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _arch_params(arch)
    _validate_sm(sm)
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

    v_tiles_for(prefill_lanes, prefill_r_v, prefill_warps)
    v_tiles_for(decode_lanes, decode_r_v, decode_warps)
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
        extra_flags=arch_defines(arch),
        sm=sm,
    )
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(
        digest,
        prefill_lanes=prefill_lanes,
        prefill_r_v=prefill_r_v,
        prefill_warps=prefill_warps,
        decode_lanes=decode_lanes,
        decode_r_v=decode_r_v,
        decode_warps=decode_warps,
        streaming_store=streaming_store,
        arch=arch,
        sm=sm,
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "gdn_cuda")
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
    manifest = build_gdn_cuda(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
