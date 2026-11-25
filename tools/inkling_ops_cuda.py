"""Build the raw-CUDA SM80 Inkling-2-Mini & DSpark pack.

Pass --execute on an approved SM80 GPU to check skinny GEMM, small-M AttentionResidual, and LoopCD.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "inkling_ops_cuda"

OPS_SOURCE_FILE = SOURCE_DIR / "inkling_ops.cu"
OPS_CUBIN_NAME = "inkling_ops.cubin"

TOPK_SOURCE_FILE = SOURCE_DIR / "lm_topk_softcap.cu"
TOPK_CUBIN_NAME = "lm_topk_softcap.cubin"

SKINNY_SOURCE_FILE = SOURCE_DIR / "bf16_gemm_skinny.cu"
SKINNY_CUBIN_NAME = "bf16_gemm_skinny.cubin"

SMALLM_SOURCE_FILE = SOURCE_DIR / "attn_residual_smallm.cu"
SMALLM_CUBIN_NAME = "attn_residual_smallm.cubin"
TC_REG_CUBIN_NAME = "bf16_gemm_tc_reg.cubin"
LOOP_CD_SOURCE_FILE = SOURCE_DIR / "loop_cd.cu"
LOOP_CD_CUBIN_NAME = "loop_cd.cubin"

CUBIN_SOURCES = {
    OPS_CUBIN_NAME: OPS_SOURCE_FILE,
    TOPK_CUBIN_NAME: TOPK_SOURCE_FILE,
    SKINNY_CUBIN_NAME: SKINNY_SOURCE_FILE,
    SMALLM_CUBIN_NAME: SMALLM_SOURCE_FILE,
    TC_REG_CUBIN_NAME: SOURCE_DIR / "bf16_gemm_tc_reg.cu",
    LOOP_CD_CUBIN_NAME: LOOP_CD_SOURCE_FILE,
}

# Inkling-2-Mini & DSpark fixed dimensions
HIDDEN_SIZE = 2304
KV_CHANNELS = 1024
GATE_RANK = 64
SCONV_K = 4
MARKOV_RANK = 256
DSPARK_INTERMEDIATE = 9216
VOCAB_SIZE = 201024
UNPADDED_VOCAB_SIZE = 200058
TOPK_CANDIDATES = 64
TOPK_MAX_SPLITS = 64
LOOP_CD_MAX_SPLITS = 64
NUM_WARPS = 8
MAX_STATIC_SMEM_BYTES = 48 * 1024

# (name, cubin, arguments, warps, shared_bytes, grid, constexprs)
KERNEL_CONFIGS: list[
    tuple[str, str, list[tuple[str, str]], int, int, str, dict[str, int]]
] = [
    (
        "attn_residual_cuda",
        OPS_CUBIN_NAME,
        [
            ("blocks_ptr", "*fp32"),
            ("partial_ptr", "*fp32"),
            ("queries_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("num_blocks", "i32"),
            ("num_queries", "i32"),
            ("normalize_values", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE, "MAX_STATES": 16, "MAX_QUERIES": 4},
    ),
    (
        "dual_rmsnorm_concat_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "message_gate_apply_cuda",
        OPS_CUBIN_NAME,
        [
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("forget_pre_ptr", "*fp32"),
            ("gain_pre_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 256), 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "message_gate_fused_cuda",
        OPS_CUBIN_NAME,
        [
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("down_w_ptr", "*bf16"),
            ("forget_w_ptr", "*bf16"),
            ("gain_w_ptr", "*bf16"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("rank", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE, "GATE_RANK": GATE_RANK, "MAX_H": 4096, "MAX_RANK": 128},
    ),
    (
        "rmsnorm_f32_to_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*fp32"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "rmsnorm_bf16_to_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "bf16_to_f32_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("out_ptr", "*fp32"),
            ("N", "i32"),
        ],
        NUM_WARPS,
        0,
        "(cdiv(N, 256), 1, 1)",
        {"THREADS": 256},
    ),
    (
        "residual_add_f32_to_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("a_ptr", "*fp32"),
            ("b_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("N", "i32"),
        ],
        NUM_WARPS,
        0,
        "(cdiv(N, 256), 1, 1)",
        {"THREADS": 256},
    ),
    (
        "static_sconv4_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("window_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K, "H": HIDDEN_SIZE, "KV_C": KV_CHANNELS},
    ),
    (
        "dynamic_sconv4_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("static_w_ptr", "*bf16"),
            ("dynamic_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("window_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("head_dim", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K, "KV_C": KV_CHANNELS, "HEAD_DIM": 128},
    ),
    (
        "sconv4_commit_cuda",
        OPS_CUBIN_NAME,
        [
            ("window_ptr", "*fp32"),
            ("state_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("accepted_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K},
    ),
    (
        "dflare_mix_norm_cuda",
        OPS_CUBIN_NAME,
        [
            ("taps_ptr", "*bf16"),
            ("fuse_w_ptr", "*bf16"),
            ("norm_w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("row_idx", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE, "NUM_TAPS": 4},
    ),
    (
        "fused_add_rmsnorm_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("res_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("res_out_ptr", "*bf16"),
            ("norm_out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("has_residual", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "silu_mul_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("gate_ptr", "*bf16"),
            ("up_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("N", "i32"),
        ],
        NUM_WARPS,
        0,
        "(cdiv(N, 256), 1, 1)",
        {"INTERMEDIATE": DSPARK_INTERMEDIATE},
    ),
    (
        "dspark_markov_rnn_step_cuda",
        OPS_CUBIN_NAME,
        [
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"MARKOV_RANK": MARKOV_RANK},
    ),
    (
        "dspark_add_bias_softcap_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("base_ptr", "*bf16"),
            ("bias_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("B", "i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"VOCAB": VOCAB_SIZE, "UNPADDED_VOCAB": UNPADDED_VOCAB_SIZE},
    ),
    (
        "lm_topk_softcap_f32_split_cuda",
        TOPK_CUBIN_NAME,
        [
            ("logits_ptr", "*fp32"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(64, M, 1)",
        {
            "TOPK": TOPK_CANDIDATES,
            "MAX_SPLITS": TOPK_MAX_SPLITS,
            "VOCAB": VOCAB_SIZE,
            "UNPADDED_VOCAB": UNPADDED_VOCAB_SIZE,
        },
    ),
    (
        "lm_topk_softcap_f32_merge_cuda",
        TOPK_CUBIN_NAME,
        [
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
    ),
    (
        "lm_topk_softcap_bf16_split_cuda",
        TOPK_CUBIN_NAME,
        [
            ("logits_ptr", "*bf16"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(64, M, 1)",
        {
            "TOPK": TOPK_CANDIDATES,
            "MAX_SPLITS": TOPK_MAX_SPLITS,
            "VOCAB": VOCAB_SIZE,
            "UNPADDED_VOCAB": UNPADDED_VOCAB_SIZE,
        },
    ),
    (
        "lm_topk_softcap_bf16_merge_cuda",
        TOPK_CUBIN_NAME,
        [
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
    ),
    (
        "unpack_qrsg_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("packed_ptr", "*bf16"),
            ("q_out_ptr", "*bf16"),
            ("r_out_ptr", "*bf16"),
            ("sink_out_ptr", "*bf16"),
            ("gate_out_ptr", "*bf16"),
            ("M", "i32"),
            ("q_dim", "i32"),
            ("r_dim", "i32"),
            ("s_dim", "i32"),
            ("g_dim", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 2048), 1)",
        {"Q_DIM": 3072, "R_DIM": 384, "S_DIM": 24, "G_DIM": 3072},
    ),
    (
        "unpack_kv_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("packed_kv_ptr", "*bf16"),
            ("k_out_ptr", "*bf16"),
            ("v_out_ptr", "*bf16"),
            ("M", "i32"),
            ("k_dim", "i32"),
            ("v_dim", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 2048), 1)",
        {"K_DIM": KV_CHANNELS, "V_DIM": KV_CHANNELS},
    ),
    (
        "message_gate_apply_fg_cuda",
        OPS_CUBIN_NAME,
        [
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("fg_pre_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 256), 1)",
        {"H": HIDDEN_SIZE},
    ),
    (
        "static_sconv4_epilogue_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("window_ptr", "*fp32"),
            ("residual_in_ptr", "*fp32"),
            ("residual_out_ptr", "*fp32"),
            ("x_bf16_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
            ("epilogue_mode", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K, "H": HIDDEN_SIZE},
    ),
    (
        "attn_residual_fast_cuda",
        OPS_CUBIN_NAME,
        [
            ("blocks_ptr", "*fp32"),
            ("partial_ptr", "*fp32"),
            ("queries_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("num_blocks", "i32"),
            ("num_queries", "i32"),
            ("normalize_values", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE, "MAX_STATES": 16, "MAX_QUERIES": 4},
    ),
    (
        "attn_residual_rmsnorm_bf16_cuda",
        OPS_CUBIN_NAME,
        [
            ("blocks_ptr", "*fp32"),
            ("partial_ptr", "*fp32"),
            ("queries_ptr", "*fp32"),
            ("norm_w_ptr", "*bf16"),
            ("out_bf16_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("num_blocks", "i32"),
            ("num_queries", "i32"),
            ("normalize_values", "i32"),
            ("eps", "fp32"),
        ],
        NUM_WARPS,
        0,
        "(M, 1, 1)",
        {"H": HIDDEN_SIZE, "MAX_STATES": 16, "MAX_QUERIES": 4},
    ),
    (
        "static_sconv4_par_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K},
    ),
    (
        "static_sconv4_epilogue_par_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("residual_in_ptr", "*fp32"),
            ("residual_out_ptr", "*fp32"),
            ("x_bf16_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("epilogue_mode", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K},
    ),
    (
        "dynamic_sconv4_par_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("static_w_ptr", "*bf16"),
            ("dynamic_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("head_dim", "i32"),
        ],
        NUM_WARPS,
        0,
        "(M, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K},
    ),
    (
        "sconv4_advance_state_cuda",
        OPS_CUBIN_NAME,
        [
            ("x_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"SCONV_K": SCONV_K},
    ),
    # Batched commit uses M = num_pools and N = max(pool_channels).
    (
        "sconv4_commit_batched_cuda",
        OPS_CUBIN_NAME,
        [
            ("pool_ptrs_bytes", "*u8"),
            ("pool_channels_ptr", "*i32"),
            ("slot_ids_ptr", "*i32"),
            ("accepted_ptr", "*i32"),
            ("B", "i32"),
            ("num_pools", "i32"),
            ("window_stride", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), M)",
        {"SCONV_K": SCONV_K},
    ),
    (
        "dspark_pack_rnn_in_cuda",
        OPS_CUBIN_NAME,
        [
            ("state_ptr", "*bf16"),
            ("markov_w1_ptr", "*bf16"),
            ("prev_tokens_ptr", "*i32"),
            ("final_x_step_ptr", "*bf16"),
            ("rnn_in_aug_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
            ("H", "i32"),
            ("rnn_in_aug_stride", "i32"),
            ("vocab_size", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"MARKOV_RANK": MARKOV_RANK},
    ),
    (
        "dspark_markov_rnn_step_aug_cuda",
        OPS_CUBIN_NAME,
        [
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_aug_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
            ("rank_aug_stride", "i32"),
        ],
        NUM_WARPS,
        0,
        "(B, cdiv(N, 256), 1)",
        {"MARKOV_RANK": MARKOV_RANK},
    ),
    (
        "lm_argmax_softcap_f32_split_cuda", TOPK_CUBIN_NAME,
        [("logits_ptr", "*fp32"), ("part_keys_ptr", "*u64"), ("part_nan_ptr", "*i32"),
         ("V_stride", "i32"), ("V_active", "i32"), ("cap", "fp32")],
        NUM_WARPS, 0, "(64, M, 1)", {},
    ),
    (
        "lm_argmax_softcap_f32_merge_cuda", TOPK_CUBIN_NAME,
        [("part_keys_ptr", "*u64"), ("part_nan_ptr", "*i32"), ("out_argmax_ptr", "*i32"),
         ("map_ptr", "*i32"), ("splits", "i32"), ("V_active", "i32"), ("mapped", "i32")],
        NUM_WARPS, 0, "(M, 1, 1)", {},
    ),
    (
        "dspark_add_bias_softcap_argmax_bf16_split_cuda", TOPK_CUBIN_NAME,
        [("base_ptr", "*bf16"), ("bias_ptr", "*bf16"), ("part_keys_ptr", "*u64"),
         ("part_nan_ptr", "*i32"), ("V_stride", "i32"), ("V_active", "i32"), ("cap", "fp32")],
        NUM_WARPS, 0, "(64, B, 1)", {},
    ),
    (
        "lm_argmax_softcap_bf16_merge_cuda", TOPK_CUBIN_NAME,
        [("part_keys_ptr", "*u64"), ("part_nan_ptr", "*i32"), ("out_argmax_ptr", "*i32"),
         ("map_ptr", "*i32"), ("splits", "i32"), ("V_active", "i32"), ("mapped", "i32")],
        NUM_WARPS, 0, "(B, 1, 1)", {},
    ),
    (
        "message_gate_up_apply_tc_cuda", OPS_CUBIN_NAME,
        [("hidden_ptr", "*fp32"), ("message_ptr", "*fp32"), ("gate_bf16_ptr", "*bf16"),
         ("forget_gain_w_ptr", "*bf16"), ("out_ptr", "*fp32"), ("M", "i32"),
         ("H", "i32"), ("rank", "i32")],
        NUM_WARPS, 0, "(cdiv(N, 32), cdiv(M, 16), 1)", {},
    ),
    # Branch-batched norms bind B to branches. FIR kernels bind N to channels.
    (
        "attn_residual_fast_v2_cuda", OPS_CUBIN_NAME,
        [("blocks_ptr", "*fp32"), ("partial_ptr", "*fp32"), ("queries_ptr", "*fp32"),
         ("out_ptr", "*fp32"), ("M", "i32"), ("H", "i32"), ("num_blocks", "i32"),
         ("num_queries", "i32"), ("normalize_values", "i32")],
        8, 0, "(M, 1, 1)", {"H": HIDDEN_SIZE, "STAGED_STATES": 5, "MAX_QUERIES": 4},
    ),
    (
        "attn_residual_rmsnorm_bf16_v2_cuda", OPS_CUBIN_NAME,
        [("blocks_ptr", "*fp32"), ("partial_ptr", "*fp32"), ("queries_ptr", "*fp32"),
         ("norm_w_ptr", "*bf16"), ("out_bf16_ptr", "*bf16"), ("M", "i32"), ("H", "i32"),
         ("num_blocks", "i32"), ("num_queries", "i32"), ("normalize_values", "i32"),
         ("eps", "fp32")],
        8, 0, "(M, 1, 1)", {"H": HIDDEN_SIZE, "STAGED_STATES": 5, "MAX_QUERIES": 4},
    ),
    (
        "batched_dual_rmsnorm_concat_bf16_cuda", OPS_CUBIN_NAME,
        [("hidden_ptr", "*fp32"), ("message_ptr", "*fp32"), ("out_ptr", "*bf16"),
         ("M", "i32"), ("H", "i32"), ("branches", "i32"), ("h_branch_stride", "i32"),
         ("eps", "fp32")],
        8, 0, "(M, B, 1)", {"H": HIDDEN_SIZE},
    ),
    (
        "message_gate_apply_fg_rmsnorm_bf16_cuda", OPS_CUBIN_NAME,
        [("hidden_ptr", "*fp32"), ("message_ptr", "*fp32"), ("fg_pre_ptr", "*fp32"),
         ("w_ptr", "*bf16"), ("out_ptr", "*bf16"), ("M", "i32"), ("H", "i32"),
         ("branches", "i32"), ("h_branch_stride", "i32"), ("w_branch_stride", "i32"),
         ("eps", "fp32")],
        8, 0, "(M, B, 1)", {"H": HIDDEN_SIZE},
    ),
    (
        "static_sconv4_moe_epilogue_cuda", OPS_CUBIN_NAME,
        [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32"), ("weight_ptr", "*bf16"),
         ("state_ptr", "*fp32"), ("window_ptr", "*fp32"), ("residual_in_ptr", "*fp32"),
         ("residual_out_ptr", "*fp32"), ("x_bf16_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"),
         ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32"), ("window_stride", "i32"),
         ("record_window", "i32")],
        2, 0, "(B, cdiv(N, 64), 1)", {"SCONV_K": SCONV_K, "TOP_K": 8},
    ),
    (
        "static_sconv4_epilogue_64_cuda", OPS_CUBIN_NAME,
        [("x_ptr", "*bf16"), ("weight_ptr", "*bf16"), ("state_ptr", "*fp32"),
         ("window_ptr", "*fp32"), ("residual_in_ptr", "*fp32"), ("residual_out_ptr", "*fp32"),
         ("x_bf16_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"), ("seq_starts_ptr", "*i32"),
         ("B", "i32"), ("C", "i32"), ("window_stride", "i32"), ("record_window", "i32"),
         ("epilogue_mode", "i32")],
        2, 0, "(B, cdiv(N, 64), 1)", {"SCONV_K": SCONV_K},
    ),
    (
        "static_kv_sconv4_cuda", OPS_CUBIN_NAME,
        [("k_in_ptr", "*bf16"), ("v_in_ptr", "*bf16"), ("k_weight_ptr", "*bf16"),
         ("v_weight_ptr", "*bf16"), ("k_state_ptr", "*fp32"), ("v_state_ptr", "*fp32"),
         ("k_window_ptr", "*fp32"), ("v_window_ptr", "*fp32"), ("k_out_ptr", "*bf16"),
         ("v_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"), ("seq_starts_ptr", "*i32"),
         ("B", "i32"), ("C", "i32"), ("window_stride", "i32"), ("record_window", "i32")],
        2, 0, "(B, 2 * cdiv(N, 64), 1)", {"SCONV_K": SCONV_K},
    ),
    (
        "static_kv_sconv4_par_cuda", OPS_CUBIN_NAME,
        [("k_in_ptr", "*bf16"), ("v_in_ptr", "*bf16"), ("k_weight_ptr", "*bf16"),
         ("v_weight_ptr", "*bf16"), ("k_state_ptr", "*fp32"), ("v_state_ptr", "*fp32"),
         ("k_out_ptr", "*bf16"), ("v_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"),
         ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32")],
        8, 0, "(M, 2 * cdiv(N, 256), 1)", {"SCONV_K": SCONV_K},
    ),
    (
        "sconv4_advance_state_dual_cuda", OPS_CUBIN_NAME,
        [("x0_ptr", "*bf16"), ("st0_ptr", "*fp32"), ("x1_ptr", "*bf16"), ("st1_ptr", "*fp32"),
         ("slot_ids_ptr", "*i32"), ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32")],
        2, 0, "(B, 2 * cdiv(N, 64), 1)", {"SCONV_K": SCONV_K},
    ),
    # The fused head binds M to draft rows and tiles four per CTA. The gather binds M to copied
    # rows and N to row_elems.
    (
        "dspark_markov_head_argmax_split_cuda", TOPK_CUBIN_NAME,
        [("base_ptr", "*bf16"), ("latent_aug_ptr", "*bf16"), ("fold_weight_aug_ptr", "*bf16"),
         ("part_keys_ptr", "*u64"), ("part_nan_ptr", "*i32"), ("B", "i32"), ("V_stride", "i32"),
         ("V_active", "i32"), ("rank_aug", "i32"), ("cap", "fp32")],
        NUM_WARPS, 0, "(64, cdiv(M, 4), 1)", {"MARKOV_RANK": MARKOV_RANK, "TILE_B": 4},
    ),
    (
        "dspark_gather_taps_cuda", OPS_CUBIN_NAME,
        [("src_ptr", "*bf16"), ("dst_ptr", "*bf16"), ("src_rows_ptr", "*i32"),
         ("dst_rows_ptr", "*i32"), ("num_rows", "i32"), ("row_elems", "i32"),
         ("src_limit", "i32"), ("dst_limit", "i32"), ("use_dst_rows", "i32")],
        NUM_WARPS, 0, "(M, cdiv(N, 2048), 1)", {},
    ),
    (
        "router_gemm_bf16_cuda", OPS_CUBIN_NAME,
        [("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", "*bf16"),
         ("M", "i32"), ("N", "i32"), ("K", "i32")],
        4, 0, "(N, 1, 1)", {"MAX_M": 16},
    ),
    (
        "static_sconv4_moe_epilogue_w16_cuda", OPS_CUBIN_NAME,
        [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32"), ("weight_ptr", "*bf16"),
         ("state_ptr", "*fp32"), ("window_ptr", "*fp32"), ("residual_in_ptr", "*fp32"),
         ("residual_out_ptr", "*fp32"), ("x_bf16_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"),
         ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32"), ("window_stride", "i32"),
         ("record_window", "i32"), ("apply_weights", "i32"), ("epilogue_mode", "i32")],
        1, 0, "(B, cdiv(N, 16), 1)", {"SCONV_K": SCONV_K},
    ),
    (
        "moe_reduce_top8_vec8_bf16_cuda", OPS_CUBIN_NAME,
        [("partial", "*bf16"), ("topk_weights", "*fp32"), ("out", "*bf16"),
         ("tokens", "i32"), ("hidden", "i32"), ("apply_weights", "i32")],
        4, 0, "(M, cdiv(N, 1024), 1)", {},
    ),
    *(
        (
            name, OPS_CUBIN_NAME,
            [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32"), ("weight_ptr", "*bf16"),
             ("state_ptr", "*fp32"), ("window_ptr", "*fp32"), ("residual_in_ptr", "*fp32"),
             ("residual_out_ptr", "*fp32"), ("x_bf16_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"),
             ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32"), ("window_stride", "i32"),
             ("record_window", "i32"), ("apply_weights", "i32"), ("epilogue_mode", "i32")],
            1, 0, grid, constexprs,
        )
        for name, grid, constexprs in (
            ("static_sconv4_moe_epilogue_vec8_cuda", "(B, cdiv(N, 16), 1)", {"SCONV_K": SCONV_K}),
            # The launcher binds M to sum(ceil_div(seq_len, 32)).
            ("static_sconv4_moe_epilogue_tiled_cuda", "(M, cdiv(N, 16), 1)",
             {"SCONV_K": SCONV_K, "TILE_T": 32}),
        )
    ),
    (
        "sconv4_advance_state_moe_cuda", OPS_CUBIN_NAME,
        [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32"), ("state_ptr", "*fp32"),
         ("slot_ids_ptr", "*i32"), ("seq_starts_ptr", "*i32"), ("B", "i32"), ("C", "i32"),
         ("apply_weights", "i32")],
        1, 0, "(B, cdiv(N, 16), 1)", {"SCONV_K": SCONV_K},
    ),
    (
        "attn_residual_fast_v3_cuda", OPS_CUBIN_NAME,
        [("blocks_ptr", "*fp32"), ("partial_ptr", "*fp32"), ("queries_ptr", "*fp32"),
         ("out_ptr", "*fp32"), ("M", "i32"), ("H", "i32"), ("num_blocks", "i32"),
         ("num_queries", "i32"), ("normalize_values", "i32")],
        8, 0, "(M, 1, 1)", {"H": HIDDEN_SIZE, "STAGED_STATES": 5, "MAX_STATES": 8, "MAX_QUERIES": 4},
    ),
    (
        "attn_residual_rmsnorm_bf16_v3_cuda", OPS_CUBIN_NAME,
        [("blocks_ptr", "*fp32"), ("partial_ptr", "*fp32"), ("queries_ptr", "*fp32"),
         ("norm_w_ptr", "*bf16"), ("out_bf16_ptr", "*bf16"), ("M", "i32"), ("H", "i32"),
         ("num_blocks", "i32"), ("num_queries", "i32"), ("normalize_values", "i32"),
         ("eps", "fp32")],
        8, 0, "(M, 1, 1)", {"H": HIDDEN_SIZE, "STAGED_STATES": 5, "MAX_STATES": 8, "MAX_QUERIES": 4},
    ),
]

# IK38 uses the legacy launch contracts so callers can select either implementation.
NORM_VEC4_LEGACY = {
    "dual_rmsnorm_concat_vec4_cuda": "dual_rmsnorm_concat_bf16_cuda",
    "batched_dual_rmsnorm_concat_vec4_cuda": "batched_dual_rmsnorm_concat_bf16_cuda",
    "message_gate_apply_fg_rmsnorm_vec4_cuda": "message_gate_apply_fg_rmsnorm_bf16_cuda",
}
_legacy_configs = {name: config for name, *config in KERNEL_CONFIGS}
KERNEL_CONFIGS.extend(
    (name, *_legacy_configs[legacy]) for name, legacy in NORM_VEC4_LEGACY.items()
)

FIR_IK43_LEGACY = {
    "static_sconv4_epilogue_vec8_cuda": "static_sconv4_epilogue_cuda",
    "static_kv_sconv4_strided_vec8_cuda": "static_kv_sconv4_cuda",
    "static_kv_sconv4_strided_par_cuda": "static_kv_sconv4_par_cuda",
    "sconv4_advance_state_dual_strided_cuda": "sconv4_advance_state_dual_cuda",
    "static_sconv4_epilogue_par_vec4_cuda": "static_sconv4_epilogue_par_cuda",
}
for _name, _warps, _grid in (
    ("static_sconv4_epilogue_vec8_cuda", 1, "(B, cdiv(N, 16), 1)"),
    ("static_kv_sconv4_strided_vec8_cuda", 1, "(B, 2 * cdiv(N, 16), 1)"),
    ("static_kv_sconv4_strided_par_cuda", 8, "(M, 2 * cdiv(N, 1024), 1)"),
    ("sconv4_advance_state_dual_strided_cuda", 2, "(B, 2 * cdiv(N, 64), 1)"),
    ("static_sconv4_epilogue_par_vec4_cuda", 8, "(M, cdiv(N, 1024), 1)"),
):
    _cubin, _args, _, _shared, _, _constexprs = _legacy_configs[FIR_IK43_LEGACY[_name]]
    if "_strided" in _name:
        _args = [*_args, ("kv_in_stride", "i32")]
    KERNEL_CONFIGS.append((_name, _cubin, _args, _warps, _shared, _grid, _constexprs))

KERNEL_CONFIGS.extend([
    *(
        (name, OPS_CUBIN_NAME, _legacy_configs[legacy][1], NUM_WARPS, 0,
         "(M, 1, 1)", {"H": HIDDEN_SIZE, "MAX_STATES": 8, "MAX_QUERIES": 4})
        for name, legacy in (
            ("attn_residual_fast_vec4_cuda", "attn_residual_fast_cuda"),
            ("attn_residual_rmsnorm_vec4_cuda", "attn_residual_rmsnorm_bf16_cuda"),
        )
    ),
    (
        "static_sconv4_moe_epilogue_par8_cuda", OPS_CUBIN_NAME,
        [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32"), ("weight_ptr", "*bf16"),
         ("state_ptr", "*fp32"), ("residual_in_ptr", "*fp32"), ("residual_out_ptr", "*fp32"),
         ("x_bf16_out_ptr", "*bf16"), ("slot_ids_ptr", "*i32"), ("seq_starts_ptr", "*i32"),
         ("B", "i32"), ("C", "i32"), ("apply_weights", "i32"), ("epilogue_mode", "i32")],
        NUM_WARPS, 0, "(cdiv(M, 8), cdiv(N, 64), 1)", {"SCONV_K": SCONV_K, "TILE_T": 8},
    ),
    (
        "sconv4_advance_state_moe_vec8_cuda", OPS_CUBIN_NAME,
        _legacy_configs["sconv4_advance_state_moe_cuda"][1],
        NUM_WARPS, 0, "(B, cdiv(N, 64), 1)", {"SCONV_K": SCONV_K},
    ),
])

# Output type, output columns per CTA, batched ABI.
SKINNY_LAYOUTS = {
    "bf16_gemm_skinny_bf16_cuda": ("bf16", 4, False),
    "bf16_gemm_skinny_f32_cuda": ("fp32", 4, False),
    "bf16_gemm_skinny_batched_smalln_bf16_cuda": ("bf16", 1, True),
    "bf16_gemm_skinny_batched_k64_f32_cuda": ("fp32", 16, True),
}
for _name, (_output, _columns, _batched) in SKINNY_LAYOUTS.items():
    _args = [
        ("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", f"*{_output}"),
        ("M", "i32"), ("N", "i32"), ("K", "i32"),
    ]
    if _batched:
        _args += [("batch_count", "i32"), ("x_stride", "i64"),
                  ("w_stride", "i64"), ("out_stride", "i64")]
    _grid_x = "N" if _columns == 1 else f"cdiv(N, {_columns})"
    _grid_y = "B" if _batched else "1"
    KERNEL_CONFIGS.append((_name, SKINNY_CUBIN_NAME, _args, 4, 0, f"({_grid_x}, {_grid_y}, 1)", {}))

IK54_RESOURCE_LIMITS = {
    "bf16_gemm_skinny_bf16_cuda": (80, 0),
    "bf16_gemm_skinny_f32_cuda": (80, 0),
    "bf16_gemm_skinny_batched_smalln_bf16_cuda": (80, 128),
    "bf16_gemm_skinny_batched_k64_f32_cuda": (64, 0),
}

IK47_RESOURCE_LIMITS = {
    "attn_residual_fast_vec4_cuda": (48, 2048),
    "attn_residual_rmsnorm_vec4_cuda": (64, 2048),
    "static_sconv4_moe_epilogue_par8_cuda": (64, 4096),
    "sconv4_advance_state_moe_vec8_cuda": (64, 1024),
}

IK55_LEGACY = {
    "attn_residual_fast_smallm_cuda": "attn_residual_fast_v3_cuda",
    "attn_residual_rmsnorm_smallm_cuda": "attn_residual_rmsnorm_bf16_v3_cuda",
}
KERNEL_CONFIGS.extend(
    (name, SMALLM_CUBIN_NAME, _legacy_configs[legacy][1], 18, 0, "(M, 1, 1)",
     {"H": HIDDEN_SIZE, "FAST_STATES": 5, "FAST_QUERIES": 3, "MAX_STATES": 16, "MAX_QUERIES": 4})
    for name, legacy in IK55_LEGACY.items()
)
IK55_RESOURCE_LIMITS = dict.fromkeys(IK55_LEGACY, (113, 2048))

TC_REG_LAYOUTS = {
    "bf16_gemm_tc_reg_bf16_cuda": ("bf16", 8, False),
    "bf16_gemm_tc_reg_f32_cuda": ("fp32", 8, False),
}
for _name, (_output, _columns, _) in TC_REG_LAYOUTS.items():
    _args = [
        ("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", f"*{_output}"),
        ("M", "i32"), ("N", "i32"), ("K", "i32"),
    ]
    KERNEL_CONFIGS.append((_name, TC_REG_CUBIN_NAME, _args, 1, 0, f"(cdiv(N, {_columns}), 1, 1)", {}))

IK61_RESOURCE_LIMITS = dict.fromkeys(TC_REG_LAYOUTS, (64, 0))
LOOP_CD_STATS = "loop_cd_logits_stats_split_f32_cuda"
LOOP_CD_APPLY = "loop_cd_logits_apply_f32_cuda"
LOOP_CD_CONSTEXPRS = {
    "MAX_SPLITS": LOOP_CD_MAX_SPLITS, "VOCAB": VOCAB_SIZE, "UNPADDED_VOCAB": UNPADDED_VOCAB_SIZE,
}
KERNEL_CONFIGS.extend([
    (
        LOOP_CD_STATS, LOOP_CD_CUBIN_NAME,
        [("z3_ptr", "*fp32"), ("row_active_mask_ptr", "*u8"), ("part_stats_ptr", "*fp32"),
         ("splits", "i32"), ("M", "i32"), ("V_stride", "i32"), ("V_active", "i32"), ("cap", "fp32")],
        NUM_WARPS, 0, "(64, M, 1)", LOOP_CD_CONSTEXPRS,
    ),
    (
        LOOP_CD_APPLY, LOOP_CD_CUBIN_NAME,
        [("z3_ptr", "*fp32"), ("z1_ptr", "*fp32"), ("control_mask_bits_ptr", "*u32"),
         ("row_active_mask_ptr", "*u8"), ("part_stats_ptr", "*fp32"), ("omega_max", "fp32"),
         ("adaptive", "i32"), ("cap", "fp32"), ("splits", "i32"), ("M", "i32"),
         ("V_stride", "i32"), ("V_active", "i32")],
        NUM_WARPS, 0, "(64, M, 1)", LOOP_CD_CONSTEXPRS,
    ),
])
LOOP_CD_RESOURCE_LIMITS = dict.fromkeys((LOOP_CD_STATS, LOOP_CD_APPLY), (48, 512))
RESOURCE_LIMITS = (
    IK47_RESOURCE_LIMITS | IK54_RESOURCE_LIMITS | IK55_RESOURCE_LIMITS | IK61_RESOURCE_LIMITS
    | LOOP_CD_RESOURCE_LIMITS
)
GEMM_LAYOUTS = SKINNY_LAYOUTS | TC_REG_LAYOUTS

IK55_CASES = [
    dict(m=1, h=HIDDEN_SIZE, nb=nb, nq=nq, normalize=normalize)
    for nb in range(5) for nq in range(1, 4) for normalize in (0, 1)
] + [
    dict(m=4, h=HIDDEN_SIZE, nb=4, nq=3, normalize=1),
    dict(m=8, h=HIDDEN_SIZE, nb=1, nq=2, normalize=0),
    dict(m=16, h=HIDDEN_SIZE, nb=3, nq=2, normalize=1),
    dict(m=64, h=HIDDEN_SIZE, nb=4, nq=3, normalize=0),
    dict(m=1, h=HIDDEN_SIZE, nb=2, nq=1, normalize=1, mixed_signs=True),
    dict(m=1, h=HIDDEN_SIZE, nb=5, nq=3, normalize=1),
    dict(m=1, h=512, nb=4, nq=3, normalize=0),
    dict(m=1, h=HIDDEN_SIZE, nb=4, nq=4, normalize=0),
    dict(m=1, h=HIDDEN_SIZE, nb=4, nq=3, normalize=1, fp32_pad=1),
    dict(m=1, h=HIDDEN_SIZE, nb=4, nq=3, normalize=0, bf16_pad=1),
    dict(m=1, h=2305, nb=15, nq=4, normalize=1, fp32_pad=1, bf16_pad=1),
]


_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_PROPS = re.compile(r"Function properties for ([^\s:]+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem\[(\d+)\]")


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def parse_ptxas_v(output: str) -> dict[str, dict[str, int]]:
    """Parse `nvcc --ptxas-options=-v` output into per-entry resource stats."""
    stats: dict[str, dict[str, int]] = {}
    current: str | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            current = m_entry.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        m_props = _RE_PROPS.search(line)
        if m_props:
            current = m_props.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        if current is None:
            continue
        m_spills = _RE_SPILLS.search(line)
        if m_spills:
            stats[current]["stack_frame_bytes"] = int(m_spills.group(1))
            stats[current]["spill_stores_bytes"] = int(m_spills.group(2))
            stats[current]["spill_loads_bytes"] = int(m_spills.group(3))
            continue
        m_regs = _RE_REGS.search(line)
        if m_regs:
            stats[current]["registers"] = int(m_regs.group(1))
            m_smem = _RE_SMEM.search(line)
            if m_smem:
                stats[current]["smem_bytes"] = int(m_smem.group(1))
            cmem_total = sum(int(m.group(1)) for m in _RE_CMEM.finditer(line))
            if cmem_total:
                stats[current]["cmem_bytes"] = cmem_total
    return stats


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = False,
) -> None:
    """Assert 0 stack frame / 0 register spills and bounded static smem."""
    expected_names = [cfg[0] for cfg in KERNEL_CONFIGS]
    if require_all_kernels:
        missing = [name for name in expected_names if name not in ptxas_stats]
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for kernels: {missing}")
    for name, info in ptxas_stats.items():
        stack = info.get("stack_frame_bytes", 0)
        stores = info.get("spill_stores_bytes", 0)
        loads = info.get("spill_loads_bytes", 0)
        smem = info.get("smem_bytes", 0)
        if stack != 0 or stores != 0 or loads != 0:
            raise RuntimeError(
                f"{name}: non-zero register spills detected "
                f"(stack={stack} B, spill_stores={stores} B, spill_loads={loads} B)"
            )
        if smem > max_smem_bytes:
            raise RuntimeError(
                f"{name}: static shared memory {smem} B exceeds {max_smem_bytes} B limit"
            )
        if name in NORM_VEC4_LEGACY and info["registers"] > 48:
            raise RuntimeError(f"{name}: register count exceeds 48")
        if name in RESOURCE_LIMITS:
            max_regs, max_smem = RESOURCE_LIMITS[name]
            if info["registers"] > max_regs or smem > max_smem:
                raise RuntimeError(f"{name}: exceeds {max_regs} registers or {max_smem} B static shared memory")
        if name in (
            "attn_residual_fast_v2_cuda", "attn_residual_rmsnorm_bf16_v2_cuda",
            "attn_residual_fast_v3_cuda", "attn_residual_rmsnorm_bf16_v3_cuda",
        ) and smem > 47616:
            raise RuntimeError(f"{name}: staged residual workspace exceeds 47,616 bytes")


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, defines: tuple[str, ...] = ()
) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "--ptxas-options=-v",
            *(f"-D{define}" for define in defines),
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


def manifest_for_digests(
    digests_by_cubin: dict[str, str],
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    kernels = []
    for name, cubin, args, warps, shared, grid, constexprs in KERNEL_CONFIGS:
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
            "sha256": digests_by_cubin[cubin],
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


def build_inkling_ops_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for inkling_ops_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    ptxas_stats = {}
    digests = {}
    for cubin, source in CUBIN_SOURCES.items():
        output = (out / cubin).resolve()
        _, stats = compile_cubin(nvcc, source, output)
        ptxas_stats.update(stats)
        digests[cubin] = hashlib.sha256(output.read_bytes()).hexdigest()
    if check_spills:
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)

    manifest = manifest_for_digests(digests, ptxas_stats or None)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def skinny_parity_cases() -> Iterator[tuple[str, dict[str, int | bool]]]:
    model_shapes = {
        "bf16_gemm_skinny_bf16_cuda": ((6552, 2304), (2304, 3072), (2048, 2304), (1056, 2304)),
        "bf16_gemm_skinny_f32_cuda": ((201024, 2304),),
        "bf16_gemm_skinny_batched_smalln_bf16_cuda": ((64, 4608),),
        "bf16_gemm_skinny_batched_k64_f32_cuda": ((4608, 64),),
    }
    for name, (_, columns, batched) in SKINNY_LAYOUTS.items():
        for n, k in model_shapes[name]:
            for batch in ((1, 3) if batched else (1,)):
                yield name, {"m": 4, "n": n, "k": k, "batch": batch, "model_shape": True}
        for m in range(1, 9):
            yield name, {"m": m, "n": columns + 1, "k": 64, "batch": 3 if batched else 1}
        for k, x_offset, w_offset, stride_pad in (
            (7, 0, 0, 8), (65, 0, 0, 8), (64, 1, 0, 8), (64, 0, 1, 8),
            (64, 0, 0, 1), (72, 0, 0, 8), (2056, 0, 0, 8),
        ):
            yield name, {
                "m": 7, "n": columns + 1, "k": k, "batch": 3 if batched else 1,
                "x_offset": x_offset, "w_offset": w_offset, "stride_pad": stride_pad,
            }


def tc_reg_parity_cases() -> Iterator[tuple[str, dict[str, int | bool]]]:
    for name in TC_REG_LAYOUTS:
        for m, n, k in ((1, 1024, 2304), (4, 2304, 3072), (8, 6552, 2304), (16, 200704, 272)):
            yield name, dict(m=m, n=n, k=k, batch=1, model_shape=True)
        for m, n, k in (
            (1, 1, 16), (4, 7, 32), (5, 257, 272), (8, 8, 64), (9, 17, 48),
            (16, 9, 80), (9, 257, 264), (16, 3, 7),
        ):
            yield name, dict(m=m, n=n, k=k, batch=1)
        for x_offset, w_offset in ((1, 0), (0, 1)):
            yield name, dict(m=9, n=11, k=64, batch=1, x_offset=x_offset, w_offset=w_offset)


def check_skinny_gemm(
    io: Any, name: str, *, m: int, n: int, k: int, batch: int,
    x_offset: int = 0, w_offset: int = 0, stride_pad: int = 8,
    model_shape: bool = False, sample_model: bool = False,
) -> None:
    import numpy as np

    from tools.test_inkling_ops_cuda import _bf16_bits

    output_type, columns, batched = GEMM_LAYOUTS[name]
    gx = (n + columns - 1) // columns
    if model_shape and sample_model:
        gx = min(gx, 2)
    rows = min(n, gx * columns)
    x_stride, w_stride, out_stride = m * k + stride_pad, n * k + stride_pad, m * n + 11
    x = np.zeros(x_offset + (batch - 1) * x_stride + m * k, dtype=np.uint16)
    w = np.zeros(w_offset + (batch - 1) * w_stride + rows * k, dtype=np.uint16)
    dtype = np.uint16 if output_type == "bf16" else np.float32
    out = np.full(batch * out_stride, 1000, dtype=dtype)
    expected = out.copy()
    rng = np.random.default_rng(54)

    for b in range(batch):
        # Every product and partial sum is exactly representable in FP32.
        x_values = rng.integers(-31, 32, (m, k)).astype(np.float32) / 32
        w_values = rng.integers(-31, 32, (min(rows, 19), k)).astype(np.float32) / 32
        x_start, w_start = x_offset + b * x_stride, w_offset + b * w_stride
        x[x_start:x_start + m * k] = _bf16_bits(x_values).ravel()
        weights = w[w_start:w_start + rows * k].reshape(rows, k)
        pattern = _bf16_bits(w_values)
        whole, tail = divmod(rows, len(pattern))
        weights[:whole * len(pattern)].reshape(whole, *pattern.shape)[:] = pattern
        weights[whole * len(pattern):] = pattern[:tail]

        values = (x_values @ w_values.T)[:, np.arange(rows) % len(pattern)]
        out_start = b * out_stride
        view = expected[out_start:out_start + m * n].reshape(m, n)
        view[:, :rows] = _bf16_bits(values) if output_type == "bf16" else values

    xd, wd, yd = io.upload(x)[x_offset:], io.upload(w)[w_offset:], io.upload(out)
    tail = (batch, x_stride, w_stride, out_stride) if batched else ()
    # For small fixtures, include an extra x block and batch to check the guards.
    grid = (gx + (not model_shape), batch + (batched and not model_shape), 1)
    io.launch(name, grid, xd, wd, yd, m, n, k, *tail)
    bits = np.uint16 if output_type == "bf16" else np.uint32
    np.testing.assert_array_equal(io.download(yd).view(bits), expected.view(bits))


def check_skinny_guards(io: Any, name: str) -> None:
    import numpy as np

    output_type, _, batched = GEMM_LAYOUTS[name]
    dtype = np.uint16 if output_type == "bf16" else np.float32
    values = io.upload(np.full(9, 0x3f80, dtype=np.uint16))
    sentinel = np.full(9, 1000, dtype=dtype)
    out = io.upload(sentinel)
    invalid_m = 17 if name in TC_REG_LAYOUTS else 9
    cases = [(0, 1, 1, 1), (-1, 1, 1, 1), (invalid_m, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1)]
    if batched:
        cases += [(1, 1, 1, 0), (1, 1, 1, -1)]
    for m, n, k, b in cases:
        tail = (b, 9, 9, 9) if batched else ()
        io.launch(name, (1, 1, 1), values, values, out, m, n, k, *tail)
        np.testing.assert_array_equal(io.download(out), sentinel)


def run_skinny_gpu_parity(out: Path, device_index: int) -> None:
    import ctypes
    import torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.test_inkling_ops_cuda import Driver, GpuParity

    device = torch.device(f"cuda:{device_index}")
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("skinny GEMM parity requires an SM80 CUDA device")
    torch.cuda.set_device(device)
    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    class SkinnyGpuParity(GpuParity):
        def launch(self, name: str, grid: tuple, x, w, y, m, n, k, *batch_args) -> None:
            fn = self.fns[name]
            packed = [ctypes.c_void_p(self.address(buf)) for buf in (x, w, y)]
            packed.extend(ctypes.c_int32(value) for value in (m, n, k, *batch_args[:1]))
            packed.extend(ctypes.c_int64(value) for value in batch_args[1:])
            self.driver.launch(fn, grid, fn.block, stream, *packed)

    driver = Driver()
    io = SkinnyGpuParity(torch, device, driver, driver.load_pack(out))
    counts = dict.fromkeys(GEMM_LAYOUTS, 0)
    for cases in (skinny_parity_cases(), tc_reg_parity_cases()):
        for name, case in cases:
            check_skinny_gemm(io, name, **case)
            counts[name] += 1
    for name, count in counts.items():
        check_skinny_guards(io, name)
        print(f"{name}: {count} exact parity cases and invalid-dimension guards passed")


def check_ik55_attention(
    io: Any, *, m: int, h: int, nb: int, nq: int, normalize: int,
    fp32_pad: int = 0, bf16_pad: int = 0, mixed_signs: bool = False,
) -> None:
    import numpy as np
    from tools import reference_inkling2 as ref

    rng = np.random.default_rng(5501)
    states = rng.standard_normal((nb + 1, m, h), dtype=np.float32)
    if not mixed_signs:
        # Shared feature signs avoid near-zero cancellation in the full shape matrix.
        states = (0.125 + np.abs(states)) * np.where(states[-1] < 0, np.float32(-1), np.float32(1))
    states[0] *= np.float32(1e-3)
    queries = rng.standard_normal((nq, h), dtype=np.float32)
    gamma = ref.bf16_round(rng.uniform(-2, 2, (nq, h)).astype(np.float32))
    gamma_bits = (gamma.view(np.uint32) >> 16).astype(np.uint16)
    expected = ref._attention_residual(list(states[:-1]), states[-1], queries, bool(normalize)).swapaxes(0, 1)
    eps = 0.03125

    def upload(values: np.ndarray, pad: int) -> Any:
        return io.upload(np.pad(values.ravel(), (pad, 0)))[pad:]

    inputs = (upload(states[:-1], fp32_pad) if nb else None,
              upload(states[-1], fp32_pad), upload(queries, fp32_pad))
    grid, dims = (m, 1, 1), (m, h, nb, nq, normalize)
    count = m * nq * h
    for fused, (name, legacy) in enumerate(IK55_LEGACY.items()):
        pad = bf16_pad if fused else fp32_pad
        sentinel = np.full(count + 4, 0x7fc0 if fused else np.nan,
                           dtype=np.uint16 if fused else np.float32)
        out, ctl = (upload(sentinel, pad) for _ in range(2))
        args = (*inputs, upload(gamma_bits, bf16_pad)) if fused else inputs
        tail = (*dims, eps) if fused else dims
        io.launch(name, grid, *args, out, *tail)
        io.launch(legacy, grid, *args, ctl, *tail)
        actual, baseline = io.download(out), io.download(ctl)
        np.testing.assert_array_equal(actual[count:], sentinel[count:])
        actual, baseline = (x[:count].reshape(nq, m, h) for x in (actual, baseline))
        if fused:
            expected_bf16 = ref.bf16_round(ref.rms_norm(expected, gamma[:, None, :], eps))
            actual = ref.bf16_to_float32(actual)
            baseline = ref.bf16_to_float32(baseline)
            assert np.isfinite(actual).all() and np.isfinite(baseline).all(), name
            # BF16 values are exactly 2**16 FP32 bit steps apart.
            for target in (expected_bf16, baseline):
                np.testing.assert_array_max_ulp(actual, target, maxulp=1 << 16)
        else:
            for target in (expected, baseline):
                np.testing.assert_allclose(actual, target, atol=1e-5, rtol=0, equal_nan=False)


def execute_ik55(pack: Path, device_index: int) -> None:
    import torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.test_inkling_ops_cuda import Driver, GpuParity

    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("IK55 parity requires an SM80 device")
    driver = Driver()
    io = GpuParity(torch, device, driver, driver.load_pack(pack))
    for case in IK55_CASES:
        check_ik55_attention(io, **case)
        print(json.dumps({"group": "ik55_attention", **case, "parity": "passed"}))


LOOP_CD_PRECISION_CASES = (
    dict(case="many_small_contributions", active=UNPADDED_VOCAB_SIZE, splits=64, cap=0.0),
    dict(case="many_small_contributions", active=UNPADDED_VOCAB_SIZE, splits=1, cap=0.0),
    dict(case="near_tied_top_two", active=3, splits=4, cap=0.0),
)

LOOP_CD_CASES = (
    dict(case="full_vocab", m=4, active=UNPADDED_VOCAB_SIZE, stride=VOCAB_SIZE, splits=64),
    dict(case="tied_top_two", active=3, splits=4),
    dict(case="sharp_peak", active=3, splits=4, cap=0.0),
    dict(case="single_token", active=1, splits=4),
    dict(case="fixed_null_stats", active=7, splits=2, adaptive=0),
    dict(case="null_adaptive_stats", active=7, splits=2, have_stats=False),
    dict(case="wide_logits", active=1025, splits=2, cap=0.0),
    dict(case="nan", active=65, splits=4),
    dict(case="infinity_without_cap", active=19, splits=2, cap=0.0),
    dict(case="infinity_with_cap", active=19, splits=2),
    dict(case="zero_omega", active=7, splits=2, cap=0.0, omega_max=0.0, have_stats=False),
    *LOOP_CD_PRECISION_CASES,
)


def _loop_cd_softcap(values: Any, cap: float) -> Any:
    import numpy as np

    return np.float32(cap) * np.tanh(values / np.float32(cap)) if cap > 0.0 else values


def check_loop_cd_logits(
    io: Any, *, case: str, active: int, splits: int, m: int = 1, stride: int | None = None,
    cap: float = 30.0, omega_max: float = 0.5, adaptive: int = 1, have_stats: bool = True,
    margin_io: Any, host_softcap: Any = None,
) -> dict[str, int]:
    import numpy as np

    stride = active + 5 if stride is None else stride
    rng = np.random.default_rng(20261125)
    z3 = rng.normal(0.0, 3.0, (m, stride)).astype(np.float32)
    z1 = rng.normal(0.0, 3.0, (m, stride)).astype(np.float32)
    row_mask = ctrl_bits = None
    enabled = np.ones(m, dtype=bool)
    controls = np.zeros(active, dtype=bool)
    if case == "full_vocab":
        enabled[[0, 3]] = False
        controls[[0, 31, 32, 199999, 200057]] = True
        row_mask = io.upload(enabled.astype(np.uint8))
        packed = np.zeros((active + 31) // 32, dtype=np.uint32)
        for token in np.flatnonzero(controls):
            packed[token // 32] |= np.uint32(1 << (int(token) % 32))
        ctrl_bits = io.upload(packed.view(np.int32))
    elif case == "tied_top_two":
        z3[0, :active] = [5.0, -3.0, 5.0]
    elif case == "near_tied_top_two":
        z3[0, :active] = [0.0, -1e-6, -2.0]
    elif case == "many_small_contributions":
        z3[0, :active] = -20.0
        chunk = (active + splits - 1) // splits
        for start in range(0, active, chunk):
            z3[0, start:min(start + 256, active)] = -2.0
        z3[0, 0] = 0.0
    elif case == "sharp_peak":
        z3[0, :active] = [0.0, 200.0, -200.0]
    elif case == "wide_logits":
        z3[0, :active] = np.linspace(-200.0, 200.0, active, dtype=np.float32)
    elif case == "nan":
        z3.view(np.uint32)[0, [19, 60]] = [0x7FC00123, 0xFFC00456]
    elif case.startswith("infinity_"):
        z3[0, active - 1] = np.inf
        if cap > 0.0:
            z3[0, 0] = 1000.0  # Tie at the cap with a finite input.

    grid = (splits, m, 1)
    shape = (m, stride, active)
    input_d = io.upload(z3)
    part_d = None
    s3 = _loop_cd_softcap(z3[:, :active], cap)
    # Reference the FP64 reduction to the FP32 logits produced by the same scalar softcap.
    if cap <= 0.0:
        capped = s3
    elif host_softcap is not None:
        capped = host_softcap(z3[:, :active], cap)
    else:
        cap_only = io.upload(z3)
        io.launch(LOOP_CD_APPLY, grid, cap_only, None, None, None, None, 0.0, 0, cap, splits, *shape)
        capped = io.download(cap_only)[:, :active]
    if adaptive and have_stats:
        sentinels = np.full((m, splits, 4), -999, dtype=np.float32)
        part_d = io.upload(sentinels)
        io.launch(LOOP_CD_STATS, grid, input_d, row_mask, part_d, splits, *shape, cap)
        parts = io.download(part_d)
        np.testing.assert_array_equal(parts[~enabled], sentinels[~enabled])
        chunk = (active + splits - 1) // splits
        for split in range(splits):
            segment = capped[enabled, split * chunk:(split + 1) * chunk]
            records = parts[enabled, split]
            bad = np.any(~np.isfinite(segment), axis=1)
            np.testing.assert_array_equal(np.isnan(records[:, 0]), bad)
            np.testing.assert_array_equal(records[bad].view(np.uint32),
                                          np.broadcast_to([0x7FC00000, 0xFF800000, 0, 0], (bad.sum(), 4)))
            if segment.shape[1] == 0:
                empty = np.broadcast_to(np.array([-np.inf, -np.inf, 0, 0], np.float32),
                                        parts[enabled, split].shape)
                np.testing.assert_array_equal(parts[enabled, split], empty)

    expected_omega = np.zeros(m, dtype=np.float32)
    expected_margin = np.zeros(m, dtype=np.float32)
    if not adaptive:
        expected_omega[enabled] = omega_max
    elif have_stats:
        for row in np.flatnonzero(enabled):
            values = capped[row].astype(np.float64)
            if not np.all(np.isfinite(values)):
                continue
            top = np.partition(values, -2)[-2:] if active > 1 else values
            maximum = top[-1]
            total = np.sum(np.exp(values - maximum), dtype=np.float64)
            diff = -np.expm1(top[0] - maximum) if active > 1 else 1.0
            margin = np.clip(diff / total, 0.0, 1.0)
            expected_margin[row] = margin
            expected_omega[row] = float(np.float32(omega_max)) * (1.0 - margin)

    # With a unit logit delta, the output exposes the weight or the test build's raw margin.
    neg_one = io.upload(np.full((m, 1), -1.0, dtype=np.float32))

    def probe(backend: Any) -> Any:
        out = io.upload(np.zeros((m, 1), dtype=np.float32))
        backend.launch(LOOP_CD_APPLY, grid, out, neg_one, None, row_mask, part_d,
                       omega_max, adaptive, 0.0, splits, m, 1, 1)
        return io.download(out)[:, 0]

    actual_omega = probe(io)
    ulps = np.testing.assert_array_max_ulp(actual_omega, expected_omega, maxulp=1)
    metrics = {"omega_max_ulp": int(ulps.max())}
    if adaptive and have_stats:
        ulps = np.testing.assert_array_max_ulp(probe(margin_io), expected_margin, maxulp=1)
        metrics["margin_max_ulp"] = int(ulps.max())

    z1_d = io.upload(z1) if np.any(expected_omega > 0) else None
    io.launch(LOOP_CD_APPLY, grid, input_d, z1_d, ctrl_bits, row_mask, part_d,
              omega_max, adaptive, cap, splits, *shape)
    got = io.download(input_d)
    contrast = (expected_omega[:, None] > 0) & ~controls[None, :]
    s1 = _loop_cd_softcap(z1[:, :active], cap)
    weight = np.broadcast_to(actual_omega[:, None], s3.shape)[contrast]
    delta = s3[contrast] - s1[contrast]
    # Round once after the multiply-add, as fmaf does with FP32 operands.
    expected = (weight.astype(np.float64) * delta + s3[contrast]).astype(np.float32)
    np.testing.assert_allclose(got[:, :active][contrast], expected, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(got[:, active:].view(np.uint32), z3[:, active:].view(np.uint32))
    if np.any(~contrast):
        np.testing.assert_allclose(got[:, :active][~contrast], s3[~contrast], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(got[:, :active][~contrast].view(np.uint32),
                                      capped[~contrast].view(np.uint32))
    if case == "nan":
        np.testing.assert_array_equal(got.view(np.uint32)[0, [19, 60]], [0x7FC00123, 0xFFC00456])
    return metrics


def check_loop_cd_guards(io: Any) -> None:
    import numpy as np

    sentinels = np.full((1, 65, 4), -999, dtype=np.float32)
    parts = io.upload(sentinels)
    values = np.full(8, 2.0, dtype=np.float32)
    logits = io.upload(values)
    for m, stride, active, splits, grid_x in ((0, 2, 2, 1, 1), (1, 2, 0, 1, 1), (1, 1, 2, 1, 1),
                                              (1, 2, 2, 0, 1), (1, 2, 2, 65, 65),
                                              (1, 2, 2, 1, 2), (1, 2, 2, 2, 1)):
        grid = (grid_x, 1, 1)
        io.launch(LOOP_CD_STATS, grid, logits, None, parts, splits, m, stride, active, 30.0)
        io.launch(LOOP_CD_APPLY, grid, logits, None, None, None, None,
                  0.5, 0, 30.0, splits, m, stride, active)
    np.testing.assert_array_equal(io.download(parts), sentinels)
    np.testing.assert_array_equal(io.download(logits), values)

    io.launch(LOOP_CD_STATS, (1, 1, 1), None, None, parts, 1, 1, 4, 2, 0.0)
    np.testing.assert_array_equal(io.download(parts), sentinels)
    io.launch(LOOP_CD_STATS, (1, 2, 1), logits, None, parts, 1, 1, 4, 2, 0.0)
    want = sentinels.copy()
    want[0, 0] = [2.0, 2.0, 2.0, 0.0]
    np.testing.assert_array_equal(io.download(parts), want)
    io.launch(LOOP_CD_APPLY, (1, 1, 1), logits, None, None, None, None,
              0.0, 1, float("nan"), 1, 1, 4, 2)
    np.testing.assert_array_equal(io.download(logits).view(np.uint32), values.view(np.uint32))
    io.launch(LOOP_CD_APPLY, (1, 2, 1), logits, None, None, None, None,
              0.5, 0, 1.0, 1, 1, 4, 2)
    out = io.download(logits)
    np.testing.assert_allclose(out[:2], np.tanh(np.float32(2.0)), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(out[2:], np.float32(2.0))

    expected = out.view(np.uint32).copy()
    z1 = io.upload(np.zeros_like(values))
    for omega in (0.0, -0.5, float("nan"), float("inf")):
        io.launch(LOOP_CD_APPLY, (1, 1, 1), logits, z1, None, None, None,
                  omega, 0, 0.0, 1, 1, 1, 1)
    np.testing.assert_array_equal(io.download(logits).view(np.uint32), expected)

    io.launch(LOOP_CD_STATS, (1, 1, 1), logits, None, None, 1, 1, 4, 2, 0.0)
    io.launch(LOOP_CD_APPLY, (1, 1, 1), None, None, None, None, None,
              0.5, 0, 1.0, 1, 1, 1, 1)


def loop_cd_parity(io: Any, *, nvcc: str | None = None) -> Iterator[dict[str, Any]]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required to build the LoopCD margin probe")
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / LOOP_CD_CUBIN_NAME
        compile_cubin(nvcc, LOOP_CD_SOURCE_FILE, cubin, defines=("LOOP_CD_TEST_MARGIN",))
        module = io.driver.load_module(cubin.read_bytes(), cubin.name)
    fn = io.driver.get_function(module, LOOP_CD_APPLY, NUM_WARPS, 0)
    margin_io = type(io)(io.torch, io.device, io.driver, {LOOP_CD_APPLY: fn})
    for case in LOOP_CD_CASES:
        metrics = check_loop_cd_logits(io, **case, margin_io=margin_io)
        yield {"group": "loop_cd_logits", **case, **metrics, "parity": "passed"}
    check_loop_cd_guards(io)
    io.torch.cuda.synchronize(io.device)
    yield {"group": "loop_cd_logits", "case": "launch_guards", "parity": "passed"}


def execute_loop_cd(pack: Path, device_index: int, *, nvcc: str | None = None) -> None:
    import torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.test_inkling_ops_cuda import Driver, GpuParity

    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("LoopCD parity requires an SM80 device")
    driver = Driver()
    io = GpuParity(torch, device, driver, driver.load_pack(pack))
    for result in loop_cd_parity(io, nvcc=nvcc):
        print(json.dumps(result))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--build-dir", type=Path, required=True)
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--no-check-spills", action="store_true")
    parser.add_argument("--execute", action="store_true", help="run skinny GEMM, small-M AttnRes, and LoopCD parity on SM80")
    parser.add_argument("--device", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_inkling_ops_cuda(
        args.out,
        nvcc=args.nvcc,
        check_spills=not args.no_check_spills,
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    if args.execute:
        run_skinny_gpu_parity(args.out, args.device)
        execute_ik55(args.out, args.device)
        execute_loop_cd(args.out, args.device, nvcc=args.nvcc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
