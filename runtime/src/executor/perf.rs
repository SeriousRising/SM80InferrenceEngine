//! Per-family step timing classification for `--kernel-timing`.

/// The launch section a kernel belongs to; set by the executor before each
/// section launches so generic GEMM names still land in the right family.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TimingSection {
    #[default]
    Other,
    Hc,
    GdnProjection,
    GdnConvRecurrent,
    QsaAttention,
    Router,
    Moe,
    Ple,
    FinalHead,
}

impl TimingSection {
    pub fn family(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::Hc => "hc",
            Self::GdnProjection => "gdn_projection",
            Self::GdnConvRecurrent => "gdn_conv_recurrent",
            Self::QsaAttention => "qsa_attention",
            Self::Router => "router",
            Self::Moe => "moe",
            Self::Ple => "ple",
            Self::FinalHead => "final_head",
        }
    }
}

/// Family fallback for a kernel launched outside a marked section.
pub fn classify_kernel(name: &str) -> &'static str {
    let base = name.split('/').next().unwrap_or(name);
    match base {
        "nvfp4_gate_up"
        | "nvfp4_down"
        | "moe_align_block_size"
        | "moe_reduce_shared_gate"
        | "marlin_moe_align8"
        | "marlin_moe_align8_warp"
        | "marlin_moe_align8_chunk256"
        | "marlin_moe_align8_fast_e512_k10"
        | "marlin_moe_align16_fast_e512_k10"
        | "marlin_moe_align32_fast_e512_k10"
        | "marlin_moe_align32_fast3072_e512_k10"
        | "marlin_moe_align64_fast_e512_k10"
        | "marlin_nvfp4_m8_k128_n128_t256"
        | "marlin_nvfp4_m8_k64_n128_t128"
        | "marlin_nvfp4_m8_k128_n64_t128"
        | "silu_and_mul"
        | "silu_and_mul_strided_bf16"
        | super::router_cuda::SILU_STRIDED_V2_KERNEL
        | "moe_reduce_shared_gate_strided_bf16"
        | "moe_reduce_shared_gate_strided_bf16_v2"
        | super::router_cuda::MOE_REDUCE_SHARED_GATE_V4_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N8_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N16_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N8_PREPACKED_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N16_PREPACKED_KERNEL => "moe",
        name if name.starts_with("marlin_nvfp4_fast_") => "moe",
        "router_top10"
        | "router_top10_cuda"
        | "router_top10_align8_fused_e512_k10"
        | "router_top10_align8_m8_v2_e512_k10"
        | "router_top10_align8_m64_v2_e512_k10"
        | super::small_gemm_cuda::TC_M8_N8_KERNEL
        | super::small_gemm_cuda::TC_M8_N16_KERNEL
        | super::small_gemm_cuda::TC_M8_N8_PREPACKED_KERNEL
        | super::small_gemm_cuda::TC_M8_REPACK_B_KERNEL => "router",
        "gdn_conv_history"
        | "gdn_conv_history_k8"
        | "causal_conv1d_update"
        | "gdn_unpack_qkv"
        | "fused_sigmoid_gating_delta_rule_update"
        | "gdn_conv_prepare"
        | "gdn_recurrent_prepared"
        | "gdn_conv_prefill"
        | "gdn_conv_final_state"
        | "gdn_chunk_prefill"
        | "gdn_prefill_prepare"
        | "gdn_prefill_warp"
        | "gdn_recurrent_warp"
        | super::gdn_cuda::RECURRENT_K8_KERNEL
        | super::gdn_cuda::RECURRENT_K8_FUSED_NORM_KERNEL
        | super::gdn_cuda::RECURRENT_TREE_K8_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_K8_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_WINDOW_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_K8_WINDOW_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_TREE_K8_KERNEL
        | super::gdn_cuda::GATED_RMS_NORM_KERNEL
        | super::gdn_cuda::BATCH_COMMIT_RESTORE_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_V2_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_FUSED_NORM_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_TREE_K8_KERNEL
        | super::gdn_cuda::FLUSH_DELTA_REPLAY_KERNEL
        | super::gdn_chunk_cuda::WY_PREP_KERNEL
        | super::gdn_chunk_cuda::WY_PREP_V5_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_V4_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_V5_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V4_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V5_KERNEL
        | "gdn_gated_rms_norm" => "gdn_conv_recurrent",
        "w8a16_gemm" | "split_ba_bf16" | super::small_gemm_cuda::TC_M8_SMALL_N_SK_KERNEL => {
            "gdn_projection"
        }
        name if name.starts_with("marlin_dense_u8_") => "gdn_projection",
        "qsa_qk_norm_rope_cache"
        | "qsa_index_prep"
        | "qsa_prep_fused_cuda"
        | "qsa_ring_snapshot_k8"
        | "qsa_index_scores"
        | super::qsa::FULL80_SCORES
        | super::qsa::DECODE_FAST_SCORES5
        | super::qsa::DECODE_FAST_SCORES
        | super::qsa_scores_cuda::SCORES_M1_KERNEL
        | super::qsa_scores_cuda::SCORES_M8_KERNEL
        | super::qsa_scores_cuda::SCORES_M16_KERNEL
        | super::qsa_scores_cuda::SCORES_M32_KERNEL => "qsa_attention",
        name if name.starts_with("qsa_index_scores_") => "qsa_attention",
        "qsa_select"
        | super::qsa_cuda::SELECT_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_HIST_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_THRESH_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_COMPACT_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_FINALIZE_KERNEL
        | super::qsa_cuda::TREE_QK_NORM_ROPE_CACHE_KERNEL
        | super::qsa_cuda::TREE_INDEX_PREP_KERNEL
        | super::qsa_cuda::TREE_BLOCK_SCORES_KERNEL
        | super::qsa_cuda::TREE_REMAP_SELECTION_KERNEL
        | super::qsa_cuda::TREE_COMMIT_COMPACT_KERNEL
        | super::qsa::SELECT_TILES
        | super::qsa::SELECT_JOIN
        | super::qsa::SELECT_PACK
        | "qsa_attention"
        | super::qsa::FULL80_ATTENTION
        | "qsa_attention_split"
        | super::qsa::DECODE_FAST_ATTENTION_SPLIT
        | "qsa_attention_merge"
        | super::qsa_prefill_cuda::DIRECT_KERNEL
        | super::qsa_prefill_cuda::SPLIT_KERNEL
        | super::qsa_prefill_cuda::MERGE_KERNEL => "qsa_attention",
        "hc_combine"
        | "hc_gemma_rms_norm"
        | "hc_combine_norm"
        | "hc_combine_norm_partial"
        | "hc_combine_norm_finish"
        | "hc_lowrank_silu"
        | "hc_down_epilogue"
        | super::hc_cuda::DOWN_EPILOGUE_KERNEL
        | "hc_gated_mix"
        | "hc_gated_mix_chunks"
        | "split_hc_down_bf16"
        | super::hc_cuda::COMBINE_NORM_KERNEL
        | super::hc_cuda::COMBINE_NORM_160_KERNEL
        | super::hc_cuda::DOWN_BF16_FUSED_KERNEL
        | super::hc_cuda::DOWN_W8A16_FUSED_KERNEL
        | super::hc_cuda::UP_GATED_MIX_BF16_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_KERNEL
        | super::hc_cuda::UP_REPACK_W8A16_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL
        | super::hc_cuda::REPACK_DOWN_W8A16_KERNEL
        | super::hc_cuda::COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_FUSED_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_N24_SK5_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_FUSED_M64_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL
        | super::hc_cuda::GATED_MIX_CHUNKS_KERNEL => "hc",
        "ple_gate"
        | "ple_short_conv"
        | "ple_short_conv_k8"
        | "ple_short_conv_prefill_cuda"
        | super::router_cuda::PLE_GATE_KERNEL
        | super::router_cuda::PLE_SHORT_CONV_DECODE_KERNEL
        | super::gdn_cuda::PLE_SHORT_CONV_TREE_K8_KERNEL => "ple",
        "lm_argmax"
        | "lm_topk"
        | "lm_topk_split_cuda"
        | "lm_topk_merge_cuda"
        | "lm_topk20_split_cuda"
        | "lm_topk20_merge_cuda"
        | "lm_topk20_penalized_split_cuda"
        | "lm_topk20_penalized_tree_split_cuda"
        | "lm_topk20_penalized_batch_split_cuda"
        | "lm_topk20_penalized_merge_cuda"
        | "lm_argmax_split_cuda"
        | "lm_argmax_merge_cuda"
        | "mtp_gather_last_rows_cuda"
        | "mtp_chain_step_link_cuda"
        | "mtp_chain_step_link_v2_cuda"
        | "mtp_chain_step_link_v3_cuda"
        | "mtp_chain_step_link_v4_cuda"
        | "mtp_chain_step_link_batch_cuda" => "final_head",
        _ => "other",
    }
}
