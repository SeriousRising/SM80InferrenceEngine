#!/usr/bin/env python3
"""Compile the native decoder-layer Triton kernels for SM80 without a GPU."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import struct
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def triton_compiler():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    return triton, GPUTarget, ASTSource


@dataclass(frozen=True)
class KernelSpec:
    name: str
    function: Callable[..., Any]
    types: dict[str, str]
    constants: dict[str, Any]
    num_warps: int
    num_stages: int
    grid: str
    # False builds with separate IEEE multiplies and adds (mul.rn/add.rn, ptxas --fmad=false).
    fp_fusion: bool = True
    # Manifest-only constexpr metadata (not passed as Triton tl.constexpr compile args).
    manifest_constexprs: dict[str, Any] = field(default_factory=dict)


ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm

ARCH_CONFIGS: dict[str, dict[str, Any]] = {
    "qwen38": {
        "H": 2560,
        "HC": 4,
        "HC_BLOCK_H": 4096,
        "HC_NSPLIT_H": 16,
        "HC_R": 320,
        "HC_BLOCK_R": 512,
        "HC_WIDTH": 10240,
        "GDN_CONV_DIM": 10240,
        "GDN_CONV_STATE_SEQ_STRIDE": 71680,
        "GDN_QKVZ_STRIDE": 16384,
        "GDN_KEY_DIM": 2048,
        "GDN_VALUE_DIM": 6144,
        "GDN_HK": 16,
        "GDN_HV": 48,
        "GDN_STATE_STRIDE": 786432,
        "MOE_EXPERTS": 512,
        "MOE_BLOCK_E": 512,
        "MOE_TOPK": 10,
        "MOE_BLOCK_RANK": 16,
        "MOE_INTER": 640,
        "MOE_SPLITS": 5,
        "MOE_FINALIZE_GATE_UP": 1024,
        "MOE_FINALIZE_DOWN": 4096,
        "PLE_CHANNELS": 10240,
        "QSA_HEADS": 24,
        "QSA_KV_HEADS": 2,
        "QSA_QKV_STRIDE": 13952,
        "QSA_INDEX_Q_OFF": 13312,
        "QSA_INDEX_K_OFF": 13824,
    },
    "qwen4_35b": {
        "H": 2048,
        "HC": 4,
        "HC_BLOCK_H": 2048,
        "HC_NSPLIT_H": 8,
        "HC_R": 256,
        "HC_BLOCK_R": 256,
        "HC_WIDTH": 8192,
        "GDN_CONV_DIM": 8192,
        "GDN_CONV_STATE_SEQ_STRIDE": 57344,
        "GDN_QKVZ_STRIDE": 12288,
        "GDN_KEY_DIM": 2048,
        "GDN_VALUE_DIM": 4096,
        "GDN_HK": 16,
        "GDN_HV": 32,
        "GDN_STATE_STRIDE": 524288,
        "MOE_EXPERTS": 256,
        "MOE_BLOCK_E": 256,
        "MOE_TOPK": 8,
        "MOE_BLOCK_RANK": 8,
        "MOE_INTER": 512,
        "MOE_SPLITS": 4,
        "MOE_FINALIZE_GATE_UP": 512,
        "MOE_FINALIZE_DOWN": 2048,
        "PLE_CHANNELS": 8192,
        "QSA_HEADS": 16,
        "QSA_KV_HEADS": 2,
        "QSA_QKV_STRIDE": 9856,
        "QSA_INDEX_Q_OFF": 9216,
        "QSA_INDEX_K_OFF": 9728,
    },
}


def _arch_config(arch: str) -> dict[str, Any]:
    if arch not in ARCH_CONFIGS:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    return ARCH_CONFIGS[arch]


def kernel_specs(arch: str = "qwen38") -> tuple[KernelSpec, ...]:
    from kernels.layer0 import dense, gdn, gdn_chunk, gdn_fast, hc, moe, ple
    from kernels.layer0 import vllm_causal_conv1d as conv
    from kernels.layer0 import vllm_fused_sigmoid_gating as recurrent

    cfg = _arch_config(arch)
    h = cfg["H"]
    hc_streams = cfg["HC"]
    hc_block_h = cfg["HC_BLOCK_H"]
    hc_nsplit_h = cfg["HC_NSPLIT_H"]
    hc_r = cfg["HC_R"]
    hc_block_r = cfg["HC_BLOCK_R"]
    hc_width = cfg["HC_WIDTH"]
    conv_dim = cfg["GDN_CONV_DIM"]
    conv_state_seq_stride = cfg["GDN_CONV_STATE_SEQ_STRIDE"]
    qkvz_stride = cfg["GDN_QKVZ_STRIDE"]
    key_dim = cfg["GDN_KEY_DIM"]
    value_dim = cfg["GDN_VALUE_DIM"]
    gdn_hk = cfg["GDN_HK"]
    gdn_hv = cfg["GDN_HV"]
    gdn_state_stride = cfg["GDN_STATE_STRIDE"]
    moe_experts = cfg["MOE_EXPERTS"]
    moe_block_e = cfg["MOE_BLOCK_E"]
    moe_topk = cfg["MOE_TOPK"]
    moe_block_rank = cfg["MOE_BLOCK_RANK"]
    moe_inter = cfg["MOE_INTER"]
    ple_channels = cfg["PLE_CHANNELS"]
    qsa_qkv_stride = cfg["QSA_QKV_STRIDE"]
    qsa_index_k_off = cfg["QSA_INDEX_K_OFF"]

    bf16 = {"x_ptr": "*bf16", "w_ptr": "*bf16", "out_ptr": "*bf16", "M": "i32", "N": "i32", "K": "i32"}
    return (
        KernelSpec(
            "hc_combine", hc.hc_combine_kernel,
            {"streams_ptr": "*bf16", "block_ptr": "*bf16", "injection_ptr": "*bf16", "has_pending_ptr": "*i32", "out_ptr": "*bf16"},
            {"H": h, "HC": hc_streams, "BLOCK_H": hc_block_h}, 4, 2, f"(M, {hc_streams}, 1)",
        ),
        KernelSpec(
            "lm_argmax", hc.lm_argmax_kernel,
            {"logits_ptr": "*bf16", "out_ptr": "*i32", "map_ptr": "*i32", "V": "i32", "mapped": "i32"},
            {"BLOCK_V": 8192}, 4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "lm_topk", hc.lm_topk_kernel,
            {"logits_ptr": "*bf16", "out_logits_ptr": "*fp32", "out_ids_ptr": "*i32", "V": "i32"},
            {"BLOCK_V": 4096, "TILES": 64, "CANDIDATES": 64}, 4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "hc_gemma_rms_norm", hc.hc_gemma_rms_norm_kernel,
            {"x_ptr": "*bf16", "weight_ptr": "*bf16", "out_ptr": "*bf16", "eps": "fp32"},
            {"H": h, "HC": hc_streams, "BLOCK_H": hc_block_h}, 4, 2, f"(M, {hc_streams}, 1)",
        ),
        KernelSpec(
            "hc_combine_norm", hc.hc_combine_norm_kernel,
            {
                "streams_ptr": "*bf16", "block_ptr": "*bf16", "injection_ptr": "*bf16",
                "has_pending_ptr": "*i32", "weight_ptr": "*bf16", "combined_out_ptr": "*bf16",
                "normed_out_ptr": "*bf16", "combine": "i32", "eps": "fp32",
            },
            {"H": h, "HC": hc_streams, "BLOCK_H": hc_block_h}, 4, 2, f"(M, {hc_streams}, 1)",
        ),
        KernelSpec(
            "hc_combine_norm_partial", hc.hc_combine_norm_partial_kernel,
            {
                "streams_ptr": "*bf16", "block_ptr": "*bf16", "injection_ptr": "*bf16",
                "has_pending_ptr": "*i32", "combined_out_ptr": "*bf16", "stats_out_ptr": "*fp32",
                "combine": "i32",
            },
            {"H": h, "HC": hc_streams, "NSPLIT_H": hc_nsplit_h, "BLOCK_H": 256}, 4, 2, f"(M, {hc_streams * hc_nsplit_h}, 1)",
        ),
        KernelSpec(
            "hc_combine_norm_finish", hc.hc_combine_norm_finish_kernel,
            {"x_ptr": "*bf16", "weight_ptr": "*bf16", "stats_ptr": "*fp32", "out_ptr": "*bf16", "eps": "fp32"},
            {"H": h, "HC": hc_streams, "NSPLIT_H": hc_nsplit_h, "BLOCK_H": 256}, 4, 2, f"(M, {hc_streams * hc_nsplit_h}, 1)",
        ),
        KernelSpec("bf16_gemm", dense.bf16_gemm_kernel, bf16,
                   {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64}, 4, 3,
                   "(cdiv(M, 16), cdiv(N, 32), 1)"),
        KernelSpec(
            "bf16_gemv_splitk", dense.bf16_gemv_splitk_kernel,
            {"x_ptr": "*bf16", "w_ptr": "*bf16", "partial_ptr": "*fp32", "M": "i32", "N": "i32", "K": "i32"},
            {"BLOCK_N": 32, "BLOCK_K": 128, "SPLIT_K": 5}, 4, 3,
            "(cdiv(N, 32), 5, 1)",
        ),
        KernelSpec(
            "bf16_gemv_reduce", dense.bf16_gemv_reduce_kernel,
            {"partial_ptr": "*fp32", "out_ptr": "*bf16", "M": "i32", "N": "i32"},
            {"BLOCK_OUT": 256, "SPLIT_K": 5}, 4, 2,
            "(cdiv(M * N, 256), 1, 1)",
        ),
        KernelSpec(
            "bf16_small_gemm", dense.bf16_small_gemm_kernel,
            {"x_ptr": "*bf16", "w_ptr": "*bf16", "partial_ptr": "*fp32", "M": "i32", "N": "i32", "K": "i32"},
            {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8}, 4, 3,
            "(cdiv(N, 64), 8, 1)",
        ),
        KernelSpec(
            "hc_lowrank_silu", hc.hc_lowrank_silu_kernel,
            {"x_ptr": "*bf16", "out_ptr": "*bf16"},
            {"R": hc_r, "HC": hc_streams, "BLOCK_R": hc_block_r}, 4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "hc_down_epilogue", hc.hc_down_epilogue_kernel,
            {"x_ptr": "*bf16", "lowrank_out_ptr": "*bf16", "injection_out_ptr": "*bf16", "down_n": "i32"},
            # hc_down_epilogue writes injection gates at [R, R + HC), so BLOCK_R must cover R + HC.
            {"R": hc_r, "HC": hc_streams, "BLOCK_R": max(hc_block_r, 1 << (hc_r + hc_streams - 1).bit_length())},
            4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "hc_gated_mix", hc.hc_gated_mix_kernel,
            {"normed_ptr": "*bf16", "gates_ptr": "*bf16", "out_ptr": "*bf16"},
            {"H": h, "HC": hc_streams, "BLOCK_H": hc_block_h}, 4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "hc_gated_mix_chunks", hc.hc_gated_mix_chunks_kernel,
            {"normed_ptr": "*bf16", "gates_ptr": "*bf16", "out_ptr": "*bf16"},
            {"H": h, "HC": hc_streams, "NSPLIT_H": hc_nsplit_h, "BLOCK_H": 256}, 4, 2, f"(M, {hc_nsplit_h}, 1)",
        ),
        KernelSpec(
            "mtp_hidden_norm", hc.mtp_hidden_norm_kernel,
            {
                "x_ptr": "*bf16", "token_request_ptr": "*i32", "query_starts_ptr": "*i32",
                "weight_ptr": "*bf16", "out_ptr": "*bf16", "first_rows_lo": "u64",
                "first_rows_hi": "u64", "eps": "fp32",
            },
            {"W": hc_width, "LANES": 1024}, 4, 2, "(M, 1, 1)", fp_fusion=False,
        ),
        KernelSpec(
            "w8a16_gemm", dense.w8a16_gemm_kernel,
            {"x_ptr": "*bf16", "w_ptr": "*i8", "s_ptr": "*fp32", "out_ptr": "*bf16", "M": "i32", "N": "i32", "K": "i32"},
            {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, 4, 3,
            "(cdiv(M, 16), cdiv(N, 64), 1)",
        ),
        KernelSpec(
            "causal_conv1d_update", conv.causal_conv1d_update_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "bias_ptr": "*bf16",
                "conv_state_ptr": "*bf16", "conv_state_indices_ptr": "*i32",
                "num_accepted_tokens_ptr": "*i32", "query_start_loc_ptr": "*i32",
                "block_idx_last_scheduled_token": "*i32", "initial_state_idx": "*i32",
                "o_ptr": "*bf16", "batch": "i32", "num_cache_lines": "i32",
                "stride_x_token": "i64", "stride_o_token": "i64",
            },
            {
                "dim": conv_dim, "seqlen": 5, "state_len": 7,
                "stride_x_seq": 0, "stride_x_dim": 1,
                "stride_w_dim": 4, "stride_w_width": 1,
                "stride_conv_state_seq": conv_state_seq_stride, "stride_conv_state_dim": 7,
                "stride_conv_state_tok": 1, "stride_state_indices": 5,
                "stride_o_seq": 0, "stride_o_dim": 1, "null_block_id": 0,
                "HAS_BIAS": False, "KERNEL_WIDTH": 4, "SILU_ACTIVATION": True,
                "IS_VARLEN": True, "IS_APC_ENABLED": False,
                "IS_SPEC_DECODING": True, "FINAL_STATE_ONLY": False, "NP2_STATELEN": 8,
                "HAS_NULL_BLOCK": True, "BLOCK_N": 128,
            }, 4, 2, f"(B, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_conv_history", gdn.gdn_conv_history_kernel,
            {"qkv_ptr": "*bf16", "conv_state_ptr": "*bf16", "state_indices_ptr": "*i32", "token_request_ptr": "*i32", "query_start_ptr": "*i32", "snapshot_ptr": "*bf16"},
            {"CONV_DIM": conv_dim, "CONV_STATE_STRIDE": 7, "QKVZ_STRIDE": qkvz_stride, "SNAPSHOT_TOKENS": 5, "BLOCK_C": 128},
            4, 2, f"(M, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_restore_conv", gdn.gdn_restore_conv_kernel,
            {"snapshot_ptr": "*bf16", "conv_state_ptr": "*bf16", "slots": "u64", "accepted": "u64"},
            {"CONV_DIM": conv_dim, "CONV_STATE_STRIDE": 7, "SNAPSHOT_TOKENS": 5, "BLOCK_C": 128},
            4, 2, f"(B, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_unpack_qkv", gdn.gdn_unpack_qkv_kernel,
            {"conv_ptr": "*bf16", "q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16"},
            {"KEY_DIM": key_dim, "VALUE_DIM": value_dim, "CONV_DIM": conv_dim, "HEAD_DIM": 128},
            4, 2, f"(M, {conv_dim // 128}, 1)",
        ),
        KernelSpec(
            "fused_sigmoid_gating_delta_rule_update",
            recurrent.fused_sigmoid_gating_delta_rule_update_kernel,
            {
                "A_log": "*fp32", "a": "*bf16", "b": "*bf16", "dt_bias": "*bf16",
                "beta": "fp32", "threshold": "fp32", "q": "*bf16", "k": "*bf16",
                "v": "*bf16", "o": "*bf16", "h0": "*fp32", "ht": "*fp32",
                "cu_seqlens": "*i32", "ssm_state_indices": "*i32",
                "num_accepted_tokens": "*i32", "scale": "fp32", "N": "i64", "T": "i64",
            },
            {
                "B": 1, "H": gdn_hk, "HV": gdn_hv, "K": 128, "V": 128, "BK": 128, "BV": 32,
                "stride_init_state_token": gdn_state_stride, "stride_final_state_token": gdn_state_stride,
                "stride_indices_seq": 5, "stride_indices_tok": 1,
                "USE_INITIAL_STATE": True, "INPLACE_FINAL_STATE": True,
                "USE_QK_L2NORM_IN_KERNEL": True, "IS_VARLEN": True,
                "IS_CONTINUOUS_BATCHING": True, "IS_SPEC_DECODING": True, "FINAL_STATE_ONLY": False, "IS_KDA": False,
            }, 4, 3, f"(1, 4, B * {gdn_hv})",
        ),
        KernelSpec(
            "gdn_conv_prepare", gdn_fast.gdn_conv_prepare_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "conv_state_ptr": "*bf16",
                "conv_state_indices_ptr": "*i32", "num_accepted_tokens_ptr": "*i32",
                "query_start_loc_ptr": "*i32", "snapshot_ptr": "*bf16", "o_ptr": "*bf16",
                "q_ptr": "*fp32", "k_ptr": "*fp32", "v_ptr": "*bf16",
                "A_log": "*fp32", "a_ptr": "*bf16", "b_ptr": "*bf16", "dt_bias_ptr": "*bf16",
                "decay_ptr": "*fp32", "beta_ptr": "*fp32", "scale": "fp32",
                "softplus_beta": "fp32", "softplus_threshold": "fp32", "batch": "i32",
                "num_cache_lines": "i32", "stride_x_token": "i64", "stride_o_token": "i64",
            },
            {
                "dim": conv_dim, "seqlen": 5, "state_len": 7, "H": gdn_hk, "HV": gdn_hv,
                "K": 128, "V": 128, "stride_conv_state_seq": conv_state_seq_stride,
                "stride_state_indices": 5, "SNAPSHOT_TOKENS": 5,
                "NP2_STATELEN": 8, "BLOCK_N": 128,
            }, 4, 2, f"(B, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_recurrent_prepared", gdn_fast.gdn_recurrent_prepared_kernel,
            {
                "decay": "*fp32", "beta": "*fp32", "q": "*fp32", "k": "*fp32",
                "v": "*bf16", "o": "*bf16", "h0": "*fp32", "ht": "*fp32",
                "cu_seqlens": "*i32", "ssm_state_indices": "*i32",
                "num_accepted_tokens": "*i32", "N": "i64", "T": "i64",
            },
            {
                "B": 1, "H": gdn_hk, "HV": gdn_hv, "K": 128, "V": 128, "BK": 128, "BV": 32,
                "stride_init_state_token": gdn_state_stride, "stride_final_state_token": gdn_state_stride,
                "stride_indices_seq": 5, "stride_indices_tok": 1,
            }, 4, 3, f"(1, 4, B * {gdn_hv})",
        ),
        KernelSpec(
            "gdn_conv_prefill", gdn_chunk.gdn_conv_prefill_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "bias_ptr": "*bf16",
                "conv_state_ptr": "*bf16", "conv_state_indices_ptr": "*i32",
                "num_accepted_tokens_ptr": "*i32", "query_start_loc_ptr": "*i32",
                "block_idx_last_scheduled_token": "*i32", "initial_state_idx": "*i32",
                "o_ptr": "*bf16", "batch": "i32", "num_cache_lines": "i32",
                "stride_x_token": "i64", "stride_o_token": "i64",
            },
            {
                "dim": conv_dim, "stride_conv_state_seq": conv_state_seq_stride,
                "stride_state_indices": 5, "BLOCK_N": 128,
            }, 4, 2, f"(M, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_conv_final_state", gdn_chunk.gdn_conv_final_state_kernel,
            {
                "x_ptr": "*bf16", "conv_state_ptr": "*bf16",
                "conv_state_indices_ptr": "*i32", "num_accepted_tokens_ptr": "*i32",
                "query_start_loc_ptr": "*i32", "stride_x_token": "i64",
            },
            {
                "dim": conv_dim, "stride_conv_state_seq": conv_state_seq_stride,
                "stride_state_indices": 5, "BLOCK_N": 128,
            }, 4, 2, f"(B, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_chunk_prefill", gdn_chunk.gdn_chunk_prefill_kernel,
            {
                "A_log": "*fp32", "a": "*bf16", "b": "*bf16", "dt_bias": "*bf16",
                "beta": "fp32", "threshold": "fp32", "q": "*bf16", "k": "*bf16",
                "v": "*bf16", "o": "*bf16", "h0": "*fp32", "ht": "*fp32",
                "cu_seqlens": "*i32", "ssm_state_indices": "*i32",
                "num_accepted_tokens": "*i32", "scale": "fp32", "N": "i64", "T": "i64",
            },
            {
                "B": 1, "H": gdn_hk, "HV": gdn_hv, "K": 128, "V": 128, "BK": 128, "BV": 32,
                "BT": 16,
                "stride_init_state_token": gdn_state_stride, "stride_final_state_token": gdn_state_stride,
                "stride_indices_seq": 5, "stride_indices_tok": 1,
            }, 4, 3, f"(1, 4, B * {gdn_hv})",
        ),
        KernelSpec(
            "gdn_gated_rms_norm", gdn.gdn_gated_rms_norm_kernel,
            {"core_ptr": "*bf16", "z_ptr": "*bf16", "weight_ptr": "*bf16", "out_ptr": "*bf16", "eps": "fp32"},
            {"NUM_VALUE_HEADS": gdn_hv, "VALUE_DIM": value_dim, "QKVZ_STRIDE": qkvz_stride, "HEAD_DIM": 128},
            4, 2, f"(M, {gdn_hv}, 1)",
        ),
        KernelSpec(
            "router_top10", moe.router_top10_kernel,
            {"logits_ptr": "*bf16", "ids_ptr": "*i32", "weights_ptr": "*fp32"},
            {"E": moe_experts, "TOPK": moe_topk, "BLOCK_E": moe_block_e, "BLOCK_RANK": moe_block_rank}, 4, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "silu_and_mul", moe.silu_and_mul_kernel,
            {"x_ptr": "*bf16", "out_ptr": "*bf16"},
            {"N": moe_inter, "BLOCK_N": 128}, 4, 2, f"(M, cdiv({moe_inter}, 128), 1)",
        ),
        KernelSpec(
            "moe_align_block_size", moe.moe_align_block_size_kernel,
            {"topk_ids": "*i32", "sorted_pairs": "*i32", "block_expert_ids": "*i32", "block_count": "*i32", "M": "i32"},
            {"E": moe_experts, "TOPK": moe_topk, "BLOCK_M": 16, "BLOCK_PAIRS": 1024}, 4, 2, "(1, 1, 1)",
        ),
        KernelSpec(
            "nvfp4_gate_up", moe.nvfp4_gate_up_kernel,
            {"x": "*bf16", "w": "*u8", "scales": "*u8", "global_scales": "*fp32", "topk_ids": "*i32", "act": "*bf16", "sorted_pairs": "*i32", "block_expert_ids": "*i32", "block_count": "*i32", "M": "i32"},
            {"K": h, "N": moe_inter, "TOPK": moe_topk, "GSTRIDE": 2, "BLOCK_N": 32, "BLOCK_K": 128},
            4, 3, f"(M * {moe_topk} * {moe_inter // 32}, 1, 1)",
            manifest_constexprs={"dual_w13_global_scale": 1},
        ),
        KernelSpec(
            "nvfp4_down", moe.nvfp4_down_kernel,
            {"act": "*bf16", "w": "*u8", "scales": "*u8", "global_scales": "*fp32", "topk_weights": "*fp32", "topk_ids": "*i32", "out": "*bf16", "sorted_pairs": "*i32", "block_expert_ids": "*i32", "block_count": "*i32", "M": "i32"},
            {"K": h, "N": moe_inter, "TOPK": moe_topk, "BLOCK_N": 32, "BLOCK_K": 128},
            4, 3, f"(M * {moe_topk} * {h // 32}, 1, 1)",
        ),
        KernelSpec(
            "moe_reduce_shared_gate", moe.moe_reduce_shared_gate_kernel,
            {"partial_ptr": "*bf16", "shared_ptr": "*bf16", "shared_gate_ptr": "*bf16", "out_ptr": "*bf16"},
            {"H": h, "TOPK": moe_topk, "BLOCK_H": 256}, 4, 2, f"(M, cdiv({h}, 256), 1)",
        ),
        KernelSpec(
            "ple_gate", ple.ple_gate_kernel,
            {
                "key_ptr": "*bf16", "value_ptr": "*bf16", "hidden_ptr": "*bf16",
                "nk_ptr": "*bf16", "nq_ptr": "*bf16", "ncw_ptr": "*bf16",
                "gated_ptr": "*bf16", "normed_ptr": "*bf16",
                "key_rs": "i32", "value_rs": "i32", "eps": "fp32",
            },
            {"H": h, "HC": hc_streams, "BLOCK_H": hc_block_h}, 4, 2, f"(M, {hc_streams}, 1)",
        ),
        KernelSpec(
            "ple_short_conv", ple.ple_short_conv_kernel,
            {
                "x_ptr": "*bf16", "state_ptr": "*bf16", "w_ptr": "*bf16",
                "residual_ptr": "*bf16", "outer_residual_ptr": "*bf16", "out_ptr": "*bf16",
                "history_ptr": "*bf16", "state_indices_ptr": "*i32",
                "token_request_ptr": "*i32", "query_start_ptr": "*i32",
            },
            {"C": ple_channels, "BLOCK_C": 512, "STATE_LEN": 9, "DILATION": 3, "KERNEL_SIZE": 4, "MAX_TOKENS": 5},
            8, 2, f"(M, cdiv({ple_channels}, 512), 1)",
        ),
        KernelSpec(
            "ple_final_history", ple.ple_final_history_kernel,
            {
                "x_ptr": "*bf16", "state_ptr": "*bf16", "history_ptr": "*bf16",
                "state_indices_ptr": "*i32", "query_start_ptr": "*i32",
            },
            {"C": ple_channels, "BLOCK_C": 512, "STATE_LEN": 9, "MAX_TOKENS": 5},
            4, 2, f"(B, cdiv({ple_channels}, 512), 1)",
        ),
        # Wave Q27 optional k8 rollback/PLE/QSA-ring kernels (stride/snapshot = 8;
        # legacy k5 packs stay 100% untouched and backward-compatible when max_decode_tokens == 5).
        KernelSpec(
            "gdn_conv_history_k8", gdn.gdn_conv_history_kernel,
            {"qkv_ptr": "*bf16", "conv_state_ptr": "*bf16", "state_indices_ptr": "*i32", "token_request_ptr": "*i32", "query_start_ptr": "*i32", "snapshot_ptr": "*bf16"},
            {"CONV_DIM": conv_dim, "CONV_STATE_STRIDE": 7, "QKVZ_STRIDE": qkvz_stride, "SNAPSHOT_TOKENS": 8, "BLOCK_C": 128},
            4, 2, f"(M, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "gdn_restore_conv_k8", gdn.gdn_restore_conv_kernel,
            {"snapshot_ptr": "*bf16", "conv_state_ptr": "*bf16", "slots": "u64", "accepted": "u64"},
            {"CONV_DIM": conv_dim, "CONV_STATE_STRIDE": 7, "SNAPSHOT_TOKENS": 8, "BLOCK_C": 128},
            4, 2, f"(B, cdiv({conv_dim}, 128), 1)",
        ),
        KernelSpec(
            "ple_short_conv_k8", ple.ple_short_conv_kernel,
            {
                "x_ptr": "*bf16", "state_ptr": "*bf16", "w_ptr": "*bf16",
                "residual_ptr": "*bf16", "outer_residual_ptr": "*bf16", "out_ptr": "*bf16",
                "history_ptr": "*bf16", "state_indices_ptr": "*i32",
                "token_request_ptr": "*i32", "query_start_ptr": "*i32",
            },
            {"C": ple_channels, "BLOCK_C": 512, "STATE_LEN": 9, "DILATION": 3, "KERNEL_SIZE": 4, "MAX_TOKENS": 8},
            8, 2, f"(M, cdiv({ple_channels}, 512), 1)",
        ),
        KernelSpec(
            "ple_final_history_k8", ple.ple_final_history_kernel,
            {
                "x_ptr": "*bf16", "state_ptr": "*bf16", "history_ptr": "*bf16",
                "state_indices_ptr": "*i32", "query_start_ptr": "*i32",
            },
            {"C": ple_channels, "BLOCK_C": 512, "STATE_LEN": 9, "MAX_TOKENS": 8},
            4, 2, f"(B, cdiv({ple_channels}, 512), 1)",
        ),
        KernelSpec(
            "qsa_ring_snapshot_k8", gdn.qsa_ring_snapshot_kernel,
            {
                "qkv_ptr": "*bf16", "token_request_ptr": "*i32", "query_start_ptr": "*i32",
                "request_slot_ptr": "*i32", "snapshot_ptr": "*bf16",
            },
            {"QKV_STRIDE": qsa_qkv_stride, "K_OFFSET": qsa_index_k_off, "D": 128, "MAX_TOKENS": 8},
            2, 2, "(M, 1, 1)",
        ),
    )


# BLOCK_N x BLOCK_K x num_warps from the vLLM overlay's autotune space
# (patches/vllm/w8a16/low_latency_gemm.py). num_stages stays 3: Triton 3.7.1 does not pipeline this
# loop, so stages 2/3/4 compile to identical cubins.
W8A16_TILES = tuple(
    (block_n, block_k, warps)
    for block_n in (16, 32, 64)
    for block_k in (128, 256, 512)
    for warps in (2, 4)
)


def w8a16_variants(default: KernelSpec) -> list[tuple[str, KernelSpec]]:
    """Every W8A16 tile build except the one the manifest entry itself uses."""
    from kernels.layer0 import dense

    variants = []
    for block_n, block_k, warps in W8A16_TILES:
        constants = {**default.constants, "BLOCK_N": block_n, "BLOCK_K": block_k}
        if constants == default.constants and warps == default.num_warps:
            continue
        variants.append((
            f"n{block_n}_k{block_k}_w{warps}",
            replace(default, constants=constants, num_warps=warps,
                    grid=f"(cdiv(M, 16), cdiv(N, {block_n}), 1)"),
        ))
    variants.append((
        "gemv_n32_k128_w4",
        replace(default, function=dense.w8a16_gemv_kernel,
                constants={"BLOCK_N": 32, "BLOCK_K": 128},
                grid="(cdiv(N, 32), 1, 1)"),
    ))
    variants.append((
        "gemv_silu_n32_k128_w4",
        replace(default, function=dense.w8a16_gemv_silu_kernel,
                constants={"BLOCK_N": 32, "BLOCK_K": 128},
                grid="(cdiv(N, 32), 1, 1)"),
    ))
    return variants


MOE_SPLITS = 5


def moe_variants(
    default: KernelSpec, grouped: Callable[..., Any], output_width: int, arch: str = "qwen38",
) -> list[tuple[str, KernelSpec]]:
    from kernels.layer0 import moe

    cfg = _arch_config(arch)
    topk = default.constants["TOPK"]
    experts = cfg["MOE_EXPERTS"]
    moe_splits = cfg["MOE_SPLITS"]
    gate_up = default.name == "nvfp4_gate_up"
    gemv = moe.nvfp4_gate_up_gemv_kernel if gate_up else moe.nvfp4_down_gemv_kernel
    splitk = moe.nvfp4_gate_up_splitk_kernel if gate_up else moe.nvfp4_down_splitk_kernel
    finalize = (
        moe.nvfp4_gate_up_splitk_finalize_kernel if gate_up
        else moe.nvfp4_down_splitk_finalize_kernel
    )
    variants = []
    for block_n, block_k in ((16, 128),):
        constants = {**default.constants, "BLOCK_N": block_n, "BLOCK_K": block_k}
        variants.append((
            f"n{block_n}_k{block_k}_w4",
            replace(default, constants=constants,
                    grid=f"(M * {topk} * {output_width // block_n}, 1, 1)"),
        ))
    fat_k = 256 if gate_up else 128
    constants = {**default.constants, "BLOCK_N": 64, "BLOCK_K": fat_k}
    variants.append((
        f"n64_k{fat_k}_w4",
        replace(default, constants=constants,
                grid=f"(M * {topk} * {output_width // 64}, 1, 1)"),
    ))
    for block_k in (128,):
        constants = {
            **default.constants, "E": experts, "BLOCK_M": 16,
            "BLOCK_N": 32, "BLOCK_K": block_k,
        }
        variants.append((
            f"grouped_m16_n32_k{block_k}_w4",
            replace(default, function=grouped, constants=constants,
                    grid=f"(M * {topk} * {output_width // 32}, 1, 1)"),
        ))
    gemv_tiles = ((32, 256, 4), (16, 128, 2)) if gate_up else ((32, 128, 4), (16, 128, 2))
    for block_n, block_k, warps in gemv_tiles:
        constants = {**default.constants, "BLOCK_N": block_n, "BLOCK_K": block_k}
        variants.append((
            f"gemv_n{block_n}_k{block_k}_w{warps}",
            replace(default, function=gemv, constants=constants, num_warps=warps,
                    grid=f"(M * {topk} * {output_width // block_n}, 1, 1)"),
        ))
    lut16 = moe.nvfp4_gate_up_lut16_kernel if gate_up else moe.nvfp4_down_lut16_kernel
    for block_n, block_k, warps in gemv_tiles:
        constants = {**default.constants, "BLOCK_N": block_n, "BLOCK_K": block_k}
        variants.append((
            f"lut16_n{block_n}_k{block_k}_w{warps}",
            replace(default, function=lut16, constants=constants, num_warps=warps,
                    grid=f"(M * {topk} * {output_width // block_n}, 1, 1)"),
        ))
    # Split-K builds reuse the sorted_pairs argument slot for the FP32 partials
    # buffer; the finalize build is never a tuning candidate on its own.
    splitk_types = {**default.types, "sorted_pairs": "*fp32"}
    constants = {**default.constants, "BLOCK_N": 32, "BLOCK_K": 128, "MOE_SPLITS": moe_splits}
    variants.append((
        f"splitk{moe_splits}_n32_k128_w4",
        replace(default, function=splitk, types=splitk_types, constants=constants,
                grid=f"(M * {topk} * {output_width // 32 * moe_splits}, 1, 1)"),
    ))
    lut16_splitk = (
        moe.nvfp4_gate_up_lut16_splitk_kernel if gate_up
        else moe.nvfp4_down_lut16_splitk_kernel
    )
    variants.append((
        f"splitk{moe_splits}_lut16_n32_k128_w4",
        replace(default, function=lut16_splitk, types=splitk_types, constants=constants,
                grid=f"(M * {topk} * {output_width // 32 * moe_splits}, 1, 1)"),
    ))
    finalize_block = cfg["MOE_FINALIZE_GATE_UP"] if gate_up else cfg["MOE_FINALIZE_DOWN"]
    finalize_constants = {**constants, "BLOCK_N": finalize_block}
    for prefix in (f"splitk{moe_splits}_n32_k128_w4", f"splitk{moe_splits}_lut16_n32_k128_w4"):
        variants.append((
            f"{prefix}_fin",
            replace(default, function=finalize, types=splitk_types,
                    constants=finalize_constants, grid=f"(M * {topk}, 1, 1)"),
        ))
    return variants


def qsa_kernel_specs(arch: str = "qwen38") -> tuple[KernelSpec, ...]:
    """QSA decode kernels; HC, GEMM and MoE launches reuse the layer-0 set."""
    from kernels.qsa import qsa

    cfg = _arch_config(arch)
    heads = cfg["QSA_HEADS"]
    kv_heads = cfg["QSA_KV_HEADS"]
    qkv = {"QKV_STRIDE": cfg["QSA_QKV_STRIDE"]}
    q_offset = cfg["QSA_INDEX_Q_OFF"]
    attention_types = {
        "q_ptr": "*bf16", "qkv_ptr": "*bf16", "k_cache_ptr": "*bf16", "v_cache_ptr": "*bf16",
        "selection_ptr": "*i32", "page_table_ptr": "*i32", "page_table_stride": "i32",
        "token_request_ptr": "*i32", "out_ptr": "*bf16", "partial_out_ptr": "*fp32",
        "partial_lse_ptr": "*fp32", "num_splits": "i32", "scale": "fp32",
    }
    attention_constants = {
        "HEADS": heads, "KV_HEADS": kv_heads, "D": 256, "BLOCK_M": 16, "BLOCK_N": 32,
        "SEL_STRIDE": 2052, "PAGE": 64, **qkv,
    }
    return (
        KernelSpec(
            "qsa_qk_norm_rope_cache", qsa.qsa_qk_norm_rope_cache_kernel,
            {
                "qkv_ptr": "*bf16", "q_norm_ptr": "*bf16", "k_norm_ptr": "*bf16", "cos_sin_ptr": "*bf16",
                "positions_ptr": "*i32", "token_request_ptr": "*i32", "page_table_ptr": "*i32",
                "page_table_stride": "i32", "q_out_ptr": "*bf16", "k_cache_ptr": "*bf16",
                "v_cache_ptr": "*bf16", "eps": "fp32",
            },
            {"HEADS": heads, "KV_HEADS": kv_heads, "D": 256, "ROT": 64, "PAGE": 64, **qkv}, 4, 2, f"(M, {heads + 2 * kv_heads}, 1)",
        ),
        KernelSpec(
            "qsa_index_prep", qsa.qsa_index_prep_kernel,
            {
                "qkv_ptr": "*bf16", "q_norm_ptr": "*bf16", "k_norm_ptr": "*bf16", "cos_sin_ptr": "*bf16",
                "positions_ptr": "*i32", "token_request_ptr": "*i32", "query_start_ptr": "*i32",
                "request_slot_ptr": "*i32", "page_table_ptr": "*i32", "page_table_stride": "i32",
                "index_q_ptr": "*bf16", "ring_ptr": "*bf16", "compressed_ptr": "*bf16", "eps": "fp32",
            },
            {"INDEX_HEADS": 4, "D": 128, "ROT": 64, "Q_OFFSET": q_offset, "RATIO": 4, "RING": 8, "PAGE": 64, **qkv, "WRITE_RING": True},
            2, 2, "(M, 5, 1)",
        ),
        KernelSpec(
            "qsa_index_ring_write", qsa.qsa_index_ring_write_kernel,
            {
                "qkv_ptr": "*bf16", "positions_ptr": "*i32", "token_request_ptr": "*i32",
                "request_slot_ptr": "*i32", "ring_ptr": "*bf16",
            },
            {"INDEX_HEADS": 4, "D": 128, "Q_OFFSET": q_offset, "RING": 8, **qkv},
            2, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "qsa_index_scores", qsa.qsa_index_scores_kernel,
            {
                "index_q_ptr": "*bf16", "compressed_ptr": "*bf16", "page_table_ptr": "*i32",
                "page_table_stride": "i32", "positions_ptr": "*i32", "token_request_ptr": "*i32",
                "scores_ptr": "*fp32", "scores_stride": "i32",
            },
            {"INDEX_HEADS": 4, "HEADS_PAD": 16, "D": 128, "RATIO": 4, "PAGE": 64, "BLOCK_N": 64},
            4, 2, "(M, cdiv(N, 64), 1)",
        ),
        KernelSpec(
            "qsa_select", qsa.qsa_select_kernel,
            {
                "scores_ptr": "*fp32", "scores_stride": "i32", "positions_ptr": "*i32", "selection_ptr": "*i32",
                "scratch_ptr": "*fp32", "scratch_stride": "i32",
            },
            {
                "BLOCK_TOPK": 512, "RATIO": 4, "SEL_STRIDE": 2052, "BLOCK": 4096,
                "SELECT_GROUP": 16, "PREFILTER_MIN": 16384, "SELECT_CANDIDATES": 8192,
            },
            32, 2, "(M, 1, 1)",
        ),
        KernelSpec(
            "qsa_attention", qsa.qsa_attention_kernel, attention_types,
            {**attention_constants, "DIRECT": True}, 4, 2, f"(M, {kv_heads}, 1)",
        ),
        KernelSpec(
            "qsa_attention_split", qsa.qsa_attention_kernel, attention_types,
            {**attention_constants, "DIRECT": False}, 4, 2, f"(M, {kv_heads}, N)",
        ),
        KernelSpec(
            "qsa_attention_merge", qsa.qsa_attention_merge_kernel,
            {"partial_out_ptr": "*fp32", "partial_lse_ptr": "*fp32", "qkv_ptr": "*bf16", "out_ptr": "*bf16", "num_splits": "i32"},
            {"HEADS": heads, "D": 256, "BLOCK_SPLITS": 16, **qkv}, 4, 2, f"(M, {heads}, 1)",
        ),
    )


def qsa_parallel_kernel_specs(arch: str = "qwen38") -> tuple[KernelSpec, ...]:
    """The stock QSA set plus the three exact tree stages."""
    from kernels.qsa import parallel_selector as tree

    constants = {"K": tree.TOP_K, "COMPRESS": tree.RATIO}
    return (*qsa_kernel_specs(arch=arch),
        KernelSpec(
            "qsa_select_tiles", tree._tile_topk,
            {"scores": "*fp32", "score_stride": "i32", "positions": "*i32",
             "runs": "*i64", "run_stride": "i32"},
            {"TILE_SIZE": tree.TILE, **constants}, tree.LEAF_WARPS, tree.STAGES, "(M, N, 1)",
        ),
        KernelSpec(
            "qsa_select_join", tree._join_runs,
            {"positions": "*i32", "source": "*i64", "source_stride": "i32",
             "target": "*i64", "target_stride": "i32", "span": "i32"},
            constants, tree.JOIN_WARPS, tree.STAGES, "(M, N, 1)",
        ),
        KernelSpec(
            "qsa_select_pack", tree._pack_selection,
            {"positions": "*i32", "source": "*i64", "source_stride": "i32",
             "output": "*i32", "span": "i32"},
            constants, tree.JOIN_WARPS, tree.STAGES, "(M, 1, 1)",
        ),
    )


FULL80_MODES = {
    "score-only": ("qsa_index_scores_full80",),
    "attention-only": ("qsa_attention_direct_pages",),
    "both": ("qsa_index_scores_full80", "qsa_attention_direct_pages"),
}


def qsa_full80_kernel_specs(arch: str = "qwen38") -> tuple[KernelSpec, KernelSpec]:
    from kernels.qsa.direct_pages import qsa_attention_direct_pages_kernel
    from kernels.qsa.prefill_scores_round2 import qsa_prefill_scores4_round2_kernel

    stock = {spec.name: spec for spec in qsa_kernel_specs(arch=arch)}
    score = stock["qsa_index_scores"]
    return (
        replace(
            score, name="qsa_index_scores_full80", function=qsa_prefill_scores4_round2_kernel,
            constants={**score.constants, "STOCK_COLUMNS": False}, grid="(cdiv(M, 4), cdiv(N, 64), 1)",
            fp_fusion=False,
        ),
        replace(
            stock["qsa_attention"], name="qsa_attention_direct_pages",
            function=qsa_attention_direct_pages_kernel,
        ),
    )


def qsa_decode_fast_kernel_specs(arch: str = "qwen38") -> tuple[KernelSpec, KernelSpec, KernelSpec]:
    from kernels.qsa.decode_fast import (
        qsa_attention_split_direct_kernel,
        qsa_decode_scores5_direct_kernel,
        qsa_index_scores_direct_kernel,
    )

    stock = {spec.name: spec for spec in qsa_kernel_specs(arch=arch)}
    score = stock["qsa_index_scores"]
    return (
        replace(
            score,
            name="qsa_decode_scores5_direct",
            function=qsa_decode_scores5_direct_kernel,
            constants={**score.constants, "HEADS_PAD": 32},
            grid="(B, cdiv(N, 64), 1)",
            fp_fusion=False,
        ),
        replace(
            score,
            name="qsa_index_scores_direct",
            function=qsa_index_scores_direct_kernel,
            grid="(M, cdiv(N, 64), 1)",
            fp_fusion=False,
        ),
        replace(
            stock["qsa_attention_split"],
            name="qsa_attention_split_direct",
            function=qsa_attention_split_direct_kernel,
        ),
    )


KERNEL_SETS = {"layer0": kernel_specs, "qsa": qsa_kernel_specs,
               "qsa-parallel": qsa_parallel_kernel_specs, "qsa_cuda": None,
               "qsa_prefill_cuda": None, "qsa_scores_cuda": None,
               "marlin_moe": None, "marlin_moe_fast": None, "marlin_dense": None,
               "gdn_cuda": None, "gdn_chunk_cuda": None, "hc_cuda": None, "router_cuda": None, "topk_cuda": None,
               "small_gemm_cuda": None, "qwen4_dflash2": None}


def gdn_batch_variant(spec: KernelSpec) -> KernelSpec:
    """Split independent value rows without changing the key reduction layout."""
    hv = spec.constants["HV"]
    return replace(spec, constants={**spec.constants, "BV": 16},
                   grid=f"(1, 8, B * {hv})")


def compile_kernel(
    spec: KernelSpec, out: Path, stem: str | None = None, *, sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    triton, GPUTarget, ASTSource = triton_compiler()
    stem = stem or spec.name
    params = {param.name: param for param in spec.function.params}
    if set(params) != set(spec.types) | set(spec.constants):
        raise ValueError(f"{spec.name}: incomplete signature/constexpr definition")
    runtime_names = [name for name, param in params.items() if not param.is_constexpr]
    if list(spec.types) != runtime_names:
        raise ValueError(f"{spec.name}: runtime argument order does not match the kernel")
    signature = {
        name: "constexpr" if params[name].is_constexpr else spec.types[name]
        for name in params
    }
    source = ASTSource(fn=spec.function, signature=signature, constexprs=spec.constants)
    compiled = triton.compile(
        source,
        target=GPUTarget("cuda", sm, 32),
        options={
            "num_warps": spec.num_warps, "num_stages": spec.num_stages,
            **({} if spec.fp_fusion else {"enable_fp_fusion": False}),
        },
    )
    cubin = compiled.asm["cubin"]
    ptx = compiled.asm["ptx"]
    (out / f"{stem}.cubin").write_bytes(cubin)
    (out / f"{stem}.ptx").write_text(ptx, encoding="utf-8", newline="\n")
    # Triton appends global and profile scratch pointers after the declared arguments; a launch that
    # omits them makes cuLaunchKernel read past the parameter array.
    hidden = [
        {"name": "global_scratch", "type": "*i8", "bytes": int(getattr(compiled.metadata, "global_scratch_size", 0) or 0)},
        {"name": "profile_scratch", "type": "*i8", "bytes": int(getattr(compiled.metadata, "profile_scratch_size", 0) or 0)},
    ]
    entry = ptx[ptx.index(".entry"):]
    params = entry[: entry.index(")")].count(".param")
    if params != len(spec.types) + len(hidden):
        raise SystemExit(f"{spec.name}: PTX has {params} parameters, manifest declares {len(spec.types)} + {len(hidden)} hidden")
    return {
        **kernel_abi(spec, stem, compiled.metadata.name, compiled.metadata.shared, hidden),
        "sha256": hashlib.sha256(cubin).hexdigest(),
    }


def kernel_abi(
    spec: KernelSpec, stem: str, symbol: str, shared: int, hidden: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "name": spec.name,
        "entry_symbol": symbol,
        "arguments": [{"name": name, "type": spec.types[name]} for name in spec.types],
        "hidden_arguments": hidden,
        "constexprs": {**spec.constants, **spec.manifest_constexprs},
        "num_warps": spec.num_warps,
        "num_stages": spec.num_stages,
        "shared_memory_bytes": shared,
        "grid": spec.grid,
        "cubin": f"{stem}.cubin",
        "ptx": f"{stem}.ptx",
    }


def matches_qsa_abi(actual: dict, expected: dict) -> bool:
    def matches_build(build: dict, reference: dict) -> bool:
        for key, value in reference.items():
            if key in ("sha256", "variants"):
                continue
            field = build.get(key)
            if key in ("arguments", "hidden_arguments") and isinstance(field, list):
                if len(field) != len(value):
                    return False
                field = [
                    {k: arg.get(k) for k in expected_arg} if isinstance(arg, dict) else arg
                    for arg, expected_arg in zip(field, value, strict=True)
                ]
            if json.dumps(field, sort_keys=True) != json.dumps(value, sort_keys=True):
                return False
        return True

    variants = actual.get("variants", [])
    expected_variants = expected.get("variants", [])
    return matches_build(actual, expected) and len(variants) == len(expected_variants) and all(
        matches_build(variant, expected_variant)
        for variant, expected_variant in zip(variants, expected_variants, strict=True)
    )


def check_qsa_cubin(path: Path, data: bytes, sha256: str | None, *, sm: int = 80) -> None:
    _validate_sm(sm)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 mismatch")
    if (len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\xbe\0"
            or data[48] != sm):
        raise ValueError(f"{path}: expected an SM{sm} cubin")


def checked_qsa_base(
    base: Path, reference: dict, optional: dict, selected: dict, arch: str = "qwen38", *, sm: int = 80,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    _validate_sm(sm)
    output_files = {entry[key] for entry in selected.values() for key in ("cubin", "ptx")}
    files = {}
    for path in base.iterdir():
        if path.name in output_files:
            raise ValueError(f"{base}: already contains {path.name}")
        if not path.is_file():
            raise ValueError(f"{path}: expected a regular pack file")
        files[path.name] = path.read_bytes()
    if "manifest.json" not in files:
        raise ValueError(f"{base}: missing manifest.json")
    manifest = json.loads(files.pop("manifest.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("kernels"), list):
        raise ValueError(f"{base}: expected a QSA kernel manifest")
    target = manifest.get("target")
    expected_target = {**reference["target"], "architecture": sm}
    if (not isinstance(target, dict)
            or any(type(target.get(k)) is not type(v) or target[k] != v
                   for k, v in expected_target.items())
            or any(manifest.get(k) != reference[k] for k in ("format", "triton_version"))):
        raise ValueError(f"{base}: expected an SM{sm} Triton 3.7.1 QSA pack")
    stock = reference["kernels"]
    hidden = stock[0]["hidden_arguments"]
    selectors = qsa_parallel_kernel_specs(arch=arch)[len(stock):]
    parallel = [
        kernel_abi(spec, spec.name, spec.function.__name__, shared, hidden)
        for spec, shared in zip(selectors, (16_384, 4_096, 2_048), strict=True)
    ]

    entries = {}
    cubin_references = Counter()
    for entry in manifest["kernels"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError(f"{base}: invalid kernel entry")
        name = entry["name"]
        if name in entries:
            raise ValueError(f"{base}: duplicate kernel {name}")
        if name in selected:
            raise ValueError(f"{base}: already contains kernel {name}")
        entries[name] = entry
        variants = entry.get("variants", [])
        if not isinstance(variants, list) or not all(isinstance(variant, dict) for variant in variants):
            raise ValueError(f"{base}: invalid variants for {name}")
        for image in (entry, *variants):
            for key in ("cubin", "ptx"):
                filename = image.get(key)
                if isinstance(filename, str) and filename in output_files:
                    raise ValueError(f"{base}: kernel {name} already references {filename}")
            if isinstance(image.get("cubin"), str):
                cubin_references[image["cubin"]] += 1

    parallel_names = entries.keys() & {entry["name"] for entry in parallel}
    required = stock + (parallel if parallel_names else [])
    if arch == "qwen38":
        if any(entry["name"] not in entries or not matches_qsa_abi(entries[entry["name"]], entry)
               for entry in required):
            raise ValueError(f"{base}: expected stock QSA or stock QSA with all three parallel selector stages")
        optional_names = entries.keys() & optional.keys()
        for name in optional_names:
            entry = entries[name]
            if not any(matches_qsa_abi(entry, abi) for abi in optional[name]):
                raise ValueError(f"{base}: invalid full-80 QSA ABI for {name}")
    else:
        if any(entry["name"] not in entries for entry in required):
            raise ValueError(f"{base}: expected stock QSA or stock QSA with all three parallel selector stages")
        optional_names = entries.keys() & optional.keys()

    known = {entry["name"] for entry in required} | optional_names
    unique = parallel_names | optional_names
    for name, entry in entries.items():
        if name not in known:
            continue
        if name in unique and cubin_references[entry["cubin"]] != 1:
            raise ValueError(f"{base}: {name} requires a unique cubin")
        for image in (entry, *entry.get("variants", [])):
            filename = image["cubin"]
            if filename not in files:
                raise ValueError(f"{base}: missing {filename}")
            check_qsa_cubin(base / filename, files[filename], image.get("sha256"), sm=sm)
    return manifest, files


def score_cubin_digest(cubin: bytes) -> str:
    # Keep ELF flags and every non-debug section's header and payload. Debug sizes
    # move the file and section offsets even when the loader sees the same code.
    digest = hashlib.sha256(cubin[:32] + cubin[48:64])
    table, = struct.unpack_from("<Q", cubin, 40)
    size, count, strings = struct.unpack_from("<HHH", cubin, 58)
    names, = struct.unpack_from("<Q", cubin, table + strings * size + 24)
    for index in range(1, count):
        start = table + index * size
        section = cubin[start:start + size]
        name_offset, kind = struct.unpack_from("<II", section)
        name = cubin[names + name_offset:cubin.index(0, names + name_offset)]
        if name.startswith((b".debug", b".nv_debug", b".rel.debug", b".rel.nv_debug")):
            continue
        offset, length = struct.unpack_from("<QQ", section, 24)
        digest.update(section[:24] + section[32:])
        if kind != 8:  # SHT_NOBITS
            digest.update(cubin[offset:offset + length])
    return digest.hexdigest()


def publish_pack(stage: Path, out: Path) -> None:
    # Linux renameat2 keeps an empty destination or a dangling symlink intact too.
    at_fdcwd = -100
    rename_noreplace = 1
    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        raise OSError("publishing a full-80 QSA pack requires Linux renameat2")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(out), rename_noreplace):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), out)


def extend_qsa(out: Path, base: Path, mode: str, arch: str = "qwen38", *, sm: int = 80) -> dict[str, Any]:
    _arch_config(arch)
    _validate_sm(sm)
    parent = out.parent.resolve()
    out = parent.parent if out.name == ".." else parent / out.name
    base = base.resolve()
    if out.is_relative_to(base):
        raise ValueError("--out must be outside the input pack")
    if os.path.lexists(out):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), out)
    triton, _, _ = triton_compiler()
    if arch == "qwen38" and sm == 80:
        if triton.__version__ != "3.7.1":
            raise ValueError("full-80 QSA requires Triton 3.7.1")
        from triton.backends.nvidia.compiler import get_ptxas_version

        if "V12.8.93" not in get_ptxas_version(80).split():
            raise ValueError("full-80 QSA requires ptxas 12.8.93")
    score, attention = qsa_full80_kernel_specs(arch=arch)
    kernels = (
        (score, "packed-adjacent", 20_480, False, score_cubin_digest,
         "408c6b4d54f1e1ed1a11b09162122aecad80a005face12414e31b105657a388d"),
        (attention, "qsa_attention_direct_pages", 40_960, True, lambda data: hashlib.sha256(data).hexdigest(),
         "3228925a01b71137a36d7fca0a999df319d5ed5bc2ac093b0ba03b3d00ee1ac8"),
    )
    reference = json.loads((ROOT / "docs/kernels-qsa.manifest.json").read_bytes())
    hidden = reference["kernels"][0]["hidden_arguments"]
    abis = {
        spec.name: kernel_abi(spec, stem, spec.function.__name__, shared, hidden)
        for spec, stem, shared, *_ in kernels
    }
    stock_columns = replace(score, constants={**score.constants, "STOCK_COLUMNS": True})
    optional = {
        score.name: (abis[score.name], kernel_abi(
            stock_columns, "shared-keys-stock-columns", score.function.__name__, 20_480, hidden,
        )),
        attention.name: (abis[attention.name],),
    }
    selected = {name: abis[name] for name in FULL80_MODES[mode]}
    manifest, files = checked_qsa_base(base, reference, optional, selected, arch=arch, sm=sm)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".qsa-build-") as scratch:
        scratch = Path(scratch)
        stage = scratch / "pack"
        stage.mkdir()
        knobs = triton.knobs
        with knobs.cache.scope(), knobs.compilation.scope(), knobs.language.scope():
            knobs.cache.dir = str(scratch / "cache")
            knobs.cache.manager_class = None
            knobs.compilation.override = False
            knobs.language.default_fp_fusion = True
            for spec, stem, _, disable_line_info, digest, expected in kernels:
                if spec.name not in selected:
                    continue
                knobs.compilation.disable_line_info = disable_line_info
                entry = compile_kernel(spec, stage, stem) if sm == 80 else compile_kernel(spec, stage, stem, sm=sm)
                if arch == "qwen38" and not matches_qsa_abi(entry, selected[spec.name]):
                    raise ValueError(f"{spec.name}: invalid rebuilt full-80 QSA ABI")
                path = stage / entry["cubin"]
                cubin = path.read_bytes()
                check_qsa_cubin(path, cubin, entry.get("sha256"), sm=sm)
                if arch == "qwen38" and sm == 80 and digest(cubin) != expected:
                    raise ValueError(f"{spec.name}: rebuilt cubin differs from the measured kernel")
                manifest["kernels"].append(entry)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        write_manifest(stage, manifest)
        publish_pack(stage, out)
    return manifest


def extend_qsa_decode_fast(out: Path, base: Path, arch: str = "qwen38", *, sm: int = 80) -> dict[str, Any]:
    """Copy a verified QSA pack (e.g. qsa-full80) and add Unit P4a decode-fast kernels."""
    _arch_config(arch)
    _validate_sm(sm)
    parent = out.parent.resolve()
    out = parent.parent if out.name == ".." else parent / out.name
    base = base.resolve()
    if out.is_relative_to(base):
        raise ValueError("--out must be outside the input pack")
    if os.path.lexists(out):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), out)
    triton, _, _ = triton_compiler()
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest.json in {base}")
    manifest = json.loads(manifest_path.read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("kernels"), list):
        raise ValueError(f"{base}: expected a QSA kernel manifest")
    target = manifest.get("target")
    if (
        manifest.get("format") != "sm80-triton-kernels/v1"
        or not isinstance(target, dict)
        or target.get("backend") != "cuda"
        or target.get("architecture") != sm
        or target.get("warp_size") != 32
    ):
        raise ValueError(f"{base}: expected an SM{sm} sm80-triton-kernels/v1 QSA pack")
    if not all(isinstance(entry, dict) and isinstance(entry.get("name"), str) for entry in manifest["kernels"]):
        raise ValueError(f"{base}: invalid kernel entry in manifest")
    existing_names = {entry["name"] for entry in manifest["kernels"]}
    stock_qsa_names = {spec.name for spec in qsa_kernel_specs(arch=arch)}
    missing_stock = sorted(stock_qsa_names - existing_names)
    if missing_stock:
        raise ValueError(f"{base}: missing stock QSA kernels {missing_stock}")
    new_specs = list(qsa_decode_fast_kernel_specs(arch=arch))
    for spec in new_specs:
        if spec.name in existing_names:
            raise ValueError(f"{base} already contains {spec.name}")
    # Layer0Executor --qsa-decode-fast requires qsa_attention_direct_pages for splits==1.
    full80_attn_spec = qsa_full80_kernel_specs(arch=arch)[1]
    if full80_attn_spec.name not in existing_names:
        new_specs.append(full80_attn_spec)
    reserved_files = {f"{spec.name}.cubin" for spec in new_specs} | {
        f"{spec.name}.ptx" for spec in new_specs
    }

    files: dict[str, bytes] = {}
    for entry in manifest["kernels"]:
        for build_entry in (entry, *entry.get("variants", ())):
            cubin_name = build_entry["cubin"]
            if (
                not isinstance(cubin_name, str)
                or Path(cubin_name).name != cubin_name
                or cubin_name in ("", ".", "..")
            ):
                raise ValueError(f"{base}: invalid cubin filename {cubin_name!r}")
            if cubin_name in reserved_files:
                raise ValueError(f"{base}: cubin filename collision with {cubin_name}")
            cubin_path = base / cubin_name
            data = cubin_path.read_bytes()
            check_qsa_cubin(cubin_path, data, build_entry.get("sha256"), sm=sm)
            files[cubin_name] = data
            ptx_name = Path(cubin_name).with_suffix(".ptx").name
            if ptx_name in reserved_files:
                raise ValueError(f"{base}: ptx filename collision with {ptx_name}")
            ptx_path = base / ptx_name
            if ptx_path.is_file():
                files[ptx_name] = ptx_path.read_bytes()

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".qsa-decode-fast-") as scratch:
        scratch = Path(scratch)
        stage = scratch / "pack"
        stage.mkdir()
        for name, data in files.items():
            (stage / name).write_bytes(data)
        knobs = triton.knobs
        with knobs.cache.scope(), knobs.compilation.scope(), knobs.language.scope():
            knobs.cache.dir = str(scratch / "cache")
            knobs.cache.manager_class = None
            knobs.compilation.override = False
            knobs.language.default_fp_fusion = True
            for spec in new_specs:
                entry = compile_kernel(spec, stage, spec.name) if sm == 80 else compile_kernel(spec, stage, spec.name, sm=sm)
                path = stage / entry["cubin"]
                cubin = path.read_bytes()
                check_qsa_cubin(path, cubin, entry.get("sha256"), sm=sm)
                manifest["kernels"].append(entry)
        write_manifest(stage, manifest)
        publish_pack(stage, out)
    return manifest


def build(out: Path, kernel_set: str = "layer0", arch: str = "qwen38", *, sm: int = 80) -> dict[str, Any]:
    cfg = _arch_config(arch)
    _validate_sm(sm)
    arch_sm_kwargs: dict[str, Any] = {}
    if arch != "qwen38":
        arch_sm_kwargs["arch"] = arch
    if sm != 80:
        arch_sm_kwargs["sm"] = sm
    sm_kwargs: dict[str, Any] = {"sm": sm} if sm != 80 else {}
    if kernel_set == "marlin_moe":
        from tools.marlin_moe import build_marlin

        return build_marlin(out, **arch_sm_kwargs)
    if kernel_set == "marlin_moe_fast":
        from tools.marlin_moe_fast import build_marlin_fast

        return build_marlin_fast(out, **sm_kwargs)
    if kernel_set == "marlin_dense":
        from tools.marlin_dense import build_marlin_dense

        return build_marlin_dense(out, **sm_kwargs)
    if kernel_set == "router_cuda":
        from tools.router_cuda import build_router_cuda

        return build_router_cuda(out, **arch_sm_kwargs)
    if kernel_set == "qsa_cuda":
        from tools.qsa_cuda import build_qsa_cuda

        return build_qsa_cuda(out, **arch_sm_kwargs)
    if kernel_set == "qsa_prefill_cuda":
        from tools.qsa_prefill_cuda import build_qsa_prefill_cuda

        return build_qsa_prefill_cuda(out, **arch_sm_kwargs)
    if kernel_set == "qsa_scores_cuda":
        from tools.qsa_scores_cuda import build_qsa_scores_cuda

        return build_qsa_scores_cuda(out, **sm_kwargs)
    if kernel_set == "gdn_cuda":
        from tools.gdn_cuda import build_gdn_cuda

        return build_gdn_cuda(out, **arch_sm_kwargs)
    if kernel_set == "gdn_chunk_cuda":
        from tools.gdn_chunk_cuda import build_gdn_chunk_cuda

        return build_gdn_chunk_cuda(out, **arch_sm_kwargs)
    if kernel_set == "hc_cuda":
        from tools.hc_cuda import build_hc_cuda

        return build_hc_cuda(out, **arch_sm_kwargs)
    if kernel_set == "topk_cuda":
        from tools.topk_cuda import build_topk_cuda

        return build_topk_cuda(out, **arch_sm_kwargs)
    if kernel_set == "small_gemm_cuda":
        from tools.small_gemm_cuda import build_small_gemm_cuda

        return build_small_gemm_cuda(out, **sm_kwargs)
    if kernel_set == "qwen4_dflash2":
        from tools.qwen4_dflash2_cuda import build_qwen4_dflash2_cuda

        return build_qwen4_dflash2_cuda(out, **sm_kwargs)
    triton, _, _ = triton_compiler()
    out.mkdir(parents=True, exist_ok=True)
    kernels = []
    for spec in KERNEL_SETS[kernel_set](arch=arch):
        entry = compile_kernel(spec, out) if sm == 80 else compile_kernel(spec, out, sm=sm)
        variants = []
        if spec.name == "w8a16_gemm":
            variants = w8a16_variants(spec)
        elif spec.name == "bf16_gemm":
            from kernels.layer0 import dense

            variants = [(
                "gemv_n32_k128_w4",
                replace(spec, function=dense.bf16_gemv_kernel,
                        constants={"BLOCK_N": 32, "BLOCK_K": 128},
                        grid="(cdiv(N, 32), 1, 1)"),
            )]
        elif spec.name == "bf16_gemv_splitk":
            variants = [(
                "splitk8_n16_k128_w4",
                replace(spec, constants={"BLOCK_N": 16, "BLOCK_K": 128, "SPLIT_K": 8},
                        grid="(cdiv(N, 16), 8, 1)"),
            )]
        elif spec.name == "bf16_gemv_reduce":
            variants = [(
                "splitk8",
                replace(spec, constants={**spec.constants, "SPLIT_K": 8}),
            )]
        elif spec.name in ("causal_conv1d_update", "fused_sigmoid_gating_delta_rule_update"):
            variants = [(
                "prefill",
                replace(spec, constants={**spec.constants, "FINAL_STATE_ONLY": True}),
            )]
        elif spec.name == "gdn_recurrent_prepared":
            variants = [("batch", gdn_batch_variant(spec))]
        elif spec.name == "ple_short_conv":
            from kernels.layer0 import ple

            variants = [("prefill", replace(spec, function=ple.ple_short_conv_prefill_kernel))]
        elif spec.name == "qsa_index_prep":
            variants = [(
                "prefill",
                replace(spec, constants={**spec.constants, "WRITE_RING": False}),
            )]
        elif spec.name in ("nvfp4_gate_up", "nvfp4_down"):
            from kernels.layer0 import moe

            grouped = (moe.nvfp4_gate_up_grouped_kernel if spec.name == "nvfp4_gate_up"
                       else moe.nvfp4_down_grouped_kernel)
            output_width = cfg["MOE_INTER"] if spec.name == "nvfp4_gate_up" else cfg["H"]
            variants = moe_variants(spec, grouped, output_width, arch=arch)
        if variants:
            entry["variants"] = []
            for label, variant in variants:
                compiled = (
                    compile_kernel(variant, out, f"{spec.name}.{label}")
                    if sm == 80
                    else compile_kernel(variant, out, f"{spec.name}.{label}", sm=sm)
                )
                del compiled["arguments"]
                compiled["name"] = label
                entry["variants"].append(compiled)
        kernels.append(entry)
    manifest = {
        "format": "sm80-triton-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "triton_version": triton.__version__,
        "kernels": kernels,
    }
    write_manifest(out, manifest)
    return manifest


def write_manifest(out: Path, manifest: dict[str, Any]) -> None:
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="default: build/kernels/SET")
    parser.add_argument("--set", choices=sorted(KERNEL_SETS), help="default: layer0")
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="qwen38", help="target model geometry (default: qwen38)")
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80, help="target CUDA SM architecture (default: 80)")
    parser.add_argument("--qsa-base", type=Path, help="existing stock QSA or parallel QSA pack")
    parser.add_argument("--full80", choices=FULL80_MODES, help="add full-80 QSA kernels to a copy of --qsa-base")
    parser.add_argument(
        "--decode-fast",
        action="store_true",
        help="add Unit P4a direct-page / packed-5 decode QSA kernels to a copy of --qsa-base",
    )
    parser.add_argument("--qsa-prefill-fast-exp2", action="store_true",
                        help="use the native SM80 base-2 exponential for normal softmax weights")
    args = parser.parse_args(argv)
    if args.qsa_prefill_fast_exp2:
        if args.set != "qsa_prefill_cuda" or args.qsa_base or args.full80 or args.decode_fast:
            parser.error("--qsa-prefill-fast-exp2 requires --set qsa_prefill_cuda")
        from tools.qsa_prefill_cuda import build_qsa_prefill_cuda

        args.out = args.out or Path("build/kernels/qsa_prefill_cuda_fast_exp2")
        prefill_kwargs: dict[str, Any] = {"fast_exp2": True}
        if args.arch != "qwen38":
            prefill_kwargs["arch"] = args.arch
        if args.sm != 80:
            prefill_kwargs["sm"] = args.sm
        manifest = build_qsa_prefill_cuda(args.out, **prefill_kwargs)
    elif args.qsa_base is not None or args.full80 is not None or args.decode_fast:
        if args.full80 is not None and args.decode_fast:
            parser.error("--full80 and --decode-fast are mutually exclusive")
        if args.qsa_base is None or args.out is None or args.set is not None or (
            args.full80 is None and not args.decode_fast
        ):
            parser.error(
                "--qsa-base with --full80 or --decode-fast requires a new --out directory and cannot be used with --set"
            )
        try:
            manifest = (
                extend_qsa_decode_fast(args.out, args.qsa_base, arch=args.arch, sm=args.sm)
                if args.decode_fast
                else extend_qsa(args.out, args.qsa_base, args.full80, arch=args.arch, sm=args.sm)
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        kernel_set = args.set or "layer0"
        args.out = args.out or Path("build/kernels") / kernel_set
        manifest = build(args.out, kernel_set, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out}")


if __name__ == "__main__":
    main()
