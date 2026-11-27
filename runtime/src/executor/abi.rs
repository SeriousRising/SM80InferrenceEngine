/// Kernels every package needs; PLE_KERNEL_NAMES are required only when a layer has PLE.
pub(crate) const KERNEL_NAMES: [&str; 19] = [
    "hc_combine",
    "hc_gemma_rms_norm",
    "bf16_gemm",
    "bf16_gemv_splitk",
    "bf16_gemv_reduce",
    "hc_lowrank_silu",
    "hc_gated_mix",
    "w8a16_gemm",
    "causal_conv1d_update",
    "gdn_conv_history",
    "gdn_unpack_qkv",
    "fused_sigmoid_gating_delta_rule_update",
    "gdn_gated_rms_norm",
    "router_top10",
    "silu_and_mul",
    "moe_align_block_size",
    "nvfp4_gate_up",
    "nvfp4_down",
    "moe_reduce_shared_gate",
];

pub(crate) const PLE_KERNEL_NAMES: [&str; 3] = ["ple_gate", "ple_short_conv", "ple_final_history"];

/// Required only when the final head (docs/rank1.md) is enabled.
pub(crate) const HEAD_KERNEL_NAMES: [&str; 1] = ["lm_argmax"];

pub(crate) const FUSED_HC_KERNEL_NAMES: [&str; 5] = [
    "hc_combine_norm_partial",
    "hc_combine_norm_finish",
    "hc_down_epilogue",
    "hc_gated_mix_chunks",
    "hc_combine_norm",
];

pub(crate) const FUSED_GDN_KERNEL_NAMES: [&str; 2] = ["gdn_conv_prepare", "gdn_recurrent_prepared"];

/// Required only with `--small-gemm triton` (Unit RRR); its reducer is
/// the `bf16_gemv_reduce/splitk8` variant of an always-required kernel.
pub(crate) const SMALL_GEMM_KERNEL_NAMES: [&str; 1] = ["bf16_small_gemm"];

pub(crate) const CHUNK_GDN_KERNEL_NAMES: [&str; 3] = [
    "gdn_conv_prefill",
    "gdn_conv_final_state",
    "gdn_chunk_prefill",
];

pub(crate) const CUDA_WARP_GDN_KERNEL_NAMES: [&str; 3] = [
    "gdn_conv_prepare",
    "gdn_conv_prefill",
    "gdn_conv_final_state",
];

/// Wave Q27 optional k8 rollback/PLE/QSA-ring kernels (required only when `max_decode_tokens > 5`).
pub(crate) const K8_GDN_KERNEL_NAMES: [&str; 2] = ["gdn_conv_history_k8", "gdn_restore_conv_k8"];
pub(crate) const K8_PLE_KERNEL_NAMES: [&str; 2] = ["ple_short_conv_k8", "ple_final_history_k8"];
pub(crate) const K8_QSA_RING_KERNEL_NAMES: [&str; 1] = ["qsa_ring_snapshot_k8"];

pub(crate) fn expected_arguments(name: &str) -> Option<&'static [(&'static str, &'static str)]> {
    const HC_COMBINE: &[(&str, &str)] = &[
        ("streams_ptr", "*bf16"),
        ("block_ptr", "*bf16"),
        ("injection_ptr", "*bf16"),
        ("has_pending_ptr", "*i32"),
        ("out_ptr", "*bf16"),
    ];
    const HC_NORM: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("weight_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
        ("eps", "fp32"),
    ];
    const HC_COMBINE_NORM: &[(&str, &str)] = &[
        ("streams_ptr", "*bf16"),
        ("block_ptr", "*bf16"),
        ("injection_ptr", "*bf16"),
        ("has_pending_ptr", "*i32"),
        ("weight_ptr", "*bf16"),
        ("combined_out_ptr", "*bf16"),
        ("normed_out_ptr", "*bf16"),
        ("combine", "i32"),
        ("eps", "fp32"),
    ];
    const HC_COMBINE_NORM_PARTIAL: &[(&str, &str)] = &[
        ("streams_ptr", "*bf16"),
        ("block_ptr", "*bf16"),
        ("injection_ptr", "*bf16"),
        ("has_pending_ptr", "*i32"),
        ("combined_out_ptr", "*bf16"),
        ("stats_out_ptr", "*fp32"),
        ("combine", "i32"),
    ];
    const HC_COMBINE_NORM_FINISH: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("weight_ptr", "*bf16"),
        ("stats_ptr", "*fp32"),
        ("out_ptr", "*bf16"),
        ("eps", "fp32"),
    ];
    const HC_DOWN_EPILOGUE: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("lowrank_out_ptr", "*bf16"),
        ("injection_out_ptr", "*bf16"),
        ("down_n", "i32"),
    ];
    const BF16_GEMM: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("w_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
        ("M", "i32"),
        ("N", "i32"),
        ("K", "i32"),
    ];
    const BF16_GEMV_SPLITK: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("w_ptr", "*bf16"),
        ("partial_ptr", "*fp32"),
        ("M", "i32"),
        ("N", "i32"),
        ("K", "i32"),
    ];
    const BF16_GEMV_REDUCE: &[(&str, &str)] = &[
        ("partial_ptr", "*fp32"),
        ("out_ptr", "*bf16"),
        ("M", "i32"),
        ("N", "i32"),
    ];
    const LOWRANK: &[(&str, &str)] = &[("x_ptr", "*bf16"), ("out_ptr", "*bf16")];
    const GATED_MIX: &[(&str, &str)] = &[
        ("normed_ptr", "*bf16"),
        ("gates_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
    ];
    const W8A16: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("w_ptr", "*i8"),
        ("s_ptr", "*fp32"),
        ("out_ptr", "*bf16"),
        ("M", "i32"),
        ("N", "i32"),
        ("K", "i32"),
    ];
    const CONV: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("w_ptr", "*bf16"),
        ("bias_ptr", "*bf16"),
        ("conv_state_ptr", "*bf16"),
        ("conv_state_indices_ptr", "*i32"),
        ("num_accepted_tokens_ptr", "*i32"),
        ("query_start_loc_ptr", "*i32"),
        ("block_idx_last_scheduled_token", "*i32"),
        ("initial_state_idx", "*i32"),
        ("o_ptr", "*bf16"),
        ("batch", "i32"),
        ("num_cache_lines", "i32"),
        ("stride_x_token", "i64"),
        ("stride_o_token", "i64"),
    ];
    const HISTORY: &[(&str, &str)] = &[
        ("qkv_ptr", "*bf16"),
        ("conv_state_ptr", "*bf16"),
        ("state_indices_ptr", "*i32"),
        ("token_request_ptr", "*i32"),
        ("query_start_ptr", "*i32"),
        ("snapshot_ptr", "*bf16"),
    ];
    const UNPACK: &[(&str, &str)] = &[
        ("conv_ptr", "*bf16"),
        ("q_ptr", "*bf16"),
        ("k_ptr", "*bf16"),
        ("v_ptr", "*bf16"),
    ];
    const RECURRENT: &[(&str, &str)] = &[
        ("A_log", "*fp32"),
        ("a", "*bf16"),
        ("b", "*bf16"),
        ("dt_bias", "*bf16"),
        ("beta", "fp32"),
        ("threshold", "fp32"),
        ("q", "*bf16"),
        ("k", "*bf16"),
        ("v", "*bf16"),
        ("o", "*bf16"),
        ("h0", "*fp32"),
        ("ht", "*fp32"),
        ("cu_seqlens", "*i32"),
        ("ssm_state_indices", "*i32"),
        ("num_accepted_tokens", "*i32"),
        ("scale", "fp32"),
        ("N", "i64"),
        ("T", "i64"),
    ];
    const GDN_CONV_PREPARE: &[(&str, &str)] = &[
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
        ("A_log", "*fp32"),
        ("a_ptr", "*bf16"),
        ("b_ptr", "*bf16"),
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
    ];
    const GDN_RECURRENT_PREPARED: &[(&str, &str)] = &[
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
    ];
    const GDN_CONV_FINAL_STATE: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("conv_state_ptr", "*bf16"),
        ("conv_state_indices_ptr", "*i32"),
        ("num_accepted_tokens_ptr", "*i32"),
        ("query_start_loc_ptr", "*i32"),
        ("stride_x_token", "i64"),
    ];
    const GDN_NORM: &[(&str, &str)] = &[
        ("core_ptr", "*bf16"),
        ("z_ptr", "*bf16"),
        ("weight_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
        ("eps", "fp32"),
    ];
    const ROUTER: &[(&str, &str)] = &[
        ("logits_ptr", "*bf16"),
        ("ids_ptr", "*i32"),
        ("weights_ptr", "*fp32"),
    ];
    const MOE_ALIGN: &[(&str, &str)] = &[
        ("topk_ids", "*i32"),
        ("sorted_pairs", "*i32"),
        ("block_expert_ids", "*i32"),
        ("block_count", "*i32"),
        ("M", "i32"),
    ];
    const NVFP4_GATE_UP: &[(&str, &str)] = &[
        ("x", "*bf16"),
        ("w", "*u8"),
        ("scales", "*u8"),
        ("global_scales", "*fp32"),
        ("topk_ids", "*i32"),
        ("act", "*bf16"),
        ("sorted_pairs", "*i32"),
        ("block_expert_ids", "*i32"),
        ("block_count", "*i32"),
        ("M", "i32"),
    ];
    const NVFP4_DOWN: &[(&str, &str)] = &[
        ("act", "*bf16"),
        ("w", "*u8"),
        ("scales", "*u8"),
        ("global_scales", "*fp32"),
        ("topk_weights", "*fp32"),
        ("topk_ids", "*i32"),
        ("out", "*bf16"),
        ("sorted_pairs", "*i32"),
        ("block_expert_ids", "*i32"),
        ("block_count", "*i32"),
        ("M", "i32"),
    ];
    const REDUCE: &[(&str, &str)] = &[
        ("partial_ptr", "*bf16"),
        ("shared_ptr", "*bf16"),
        ("shared_gate_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
    ];
    const PLE_GATE: &[(&str, &str)] = &[
        ("key_ptr", "*bf16"),
        ("value_ptr", "*bf16"),
        ("hidden_ptr", "*bf16"),
        ("nk_ptr", "*bf16"),
        ("nq_ptr", "*bf16"),
        ("ncw_ptr", "*bf16"),
        ("gated_ptr", "*bf16"),
        ("normed_ptr", "*bf16"),
        ("key_rs", "i32"),
        ("value_rs", "i32"),
        ("eps", "fp32"),
    ];
    const PLE_SHORT_CONV: &[(&str, &str)] = &[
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
    ];
    const PLE_FINAL_HISTORY: &[(&str, &str)] = &[
        ("x_ptr", "*bf16"),
        ("state_ptr", "*bf16"),
        ("history_ptr", "*bf16"),
        ("state_indices_ptr", "*i32"),
        ("query_start_ptr", "*i32"),
    ];
    const QSA_RING_SNAPSHOT: &[(&str, &str)] = &[
        ("qkv_ptr", "*bf16"),
        ("token_request_ptr", "*i32"),
        ("query_start_ptr", "*i32"),
        ("request_slot_ptr", "*i32"),
        ("snapshot_ptr", "*bf16"),
    ];
    match name {
        "ple_gate" => Some(PLE_GATE),
        "ple_short_conv" | "ple_short_conv_k8" => Some(PLE_SHORT_CONV),
        "ple_final_history" | "ple_final_history_k8" => Some(PLE_FINAL_HISTORY),
        "qsa_ring_snapshot_k8" => Some(QSA_RING_SNAPSHOT),
        "hc_combine" => Some(HC_COMBINE),
        "hc_gemma_rms_norm" => Some(HC_NORM),
        "hc_combine_norm" => Some(HC_COMBINE_NORM),
        "hc_combine_norm_partial" => Some(HC_COMBINE_NORM_PARTIAL),
        "hc_combine_norm_finish" => Some(HC_COMBINE_NORM_FINISH),
        "bf16_gemm" => Some(BF16_GEMM),
        "bf16_gemv_splitk" => Some(BF16_GEMV_SPLITK),
        "bf16_gemv_reduce" => Some(BF16_GEMV_REDUCE),
        "bf16_small_gemm" => Some(BF16_GEMV_SPLITK),
        "hc_lowrank_silu" => Some(LOWRANK),
        "hc_down_epilogue" => Some(HC_DOWN_EPILOGUE),
        "hc_gated_mix" => Some(GATED_MIX),
        "hc_gated_mix_chunks" => Some(GATED_MIX),
        "w8a16_gemm" => Some(W8A16),
        "causal_conv1d_update" => Some(CONV),
        "gdn_conv_history" | "gdn_conv_history_k8" => Some(HISTORY),
        "gdn_restore_conv" | "gdn_restore_conv_k8" => Some(&[
            ("snapshot_ptr", "*bf16"),
            ("conv_state_ptr", "*bf16"),
            ("slots", "u64"),
            ("accepted", "u64"),
        ]),
        "mtp_hidden_norm" => Some(&[
            ("x_ptr", "*bf16"),
            ("token_request_ptr", "*i32"),
            ("query_starts_ptr", "*i32"),
            ("weight_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("first_rows_lo", "u64"),
            ("first_rows_hi", "u64"),
            ("eps", "fp32"),
        ]),
        "gdn_unpack_qkv" => Some(UNPACK),
        "fused_sigmoid_gating_delta_rule_update" => Some(RECURRENT),
        "gdn_conv_prepare" => Some(GDN_CONV_PREPARE),
        "gdn_recurrent_prepared" => Some(GDN_RECURRENT_PREPARED),
        "gdn_conv_prefill" => Some(CONV),
        "gdn_conv_final_state" => Some(GDN_CONV_FINAL_STATE),
        "gdn_chunk_prefill" => Some(RECURRENT),
        "gdn_gated_rms_norm" => Some(GDN_NORM),
        "router_top10" => Some(ROUTER),
        "silu_and_mul" => Some(LOWRANK),
        "moe_align_block_size" => Some(MOE_ALIGN),
        "nvfp4_gate_up" => Some(NVFP4_GATE_UP),
        "nvfp4_down" => Some(NVFP4_DOWN),
        "moe_reduce_shared_gate" => Some(REDUCE),
        "lm_topk" => Some(&[
            ("logits_ptr", "*bf16"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("V", "i32"),
        ]),
        "lm_argmax" => Some(&[
            ("logits_ptr", "*bf16"),
            ("out_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("V", "i32"),
            ("mapped", "i32"),
        ]),
        _ => None,
    }
}
