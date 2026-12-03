//! Opt-in fast SM80 decode, MoE, and verification kernels for native Hy4 execution.
//! Loaded only when `--hy4-fast-decode` is enabled in `MathMode::Native` / `MathMode::Tiled`.

use super::super::manifest::{KernelManifest, KernelSpec, verify_cubins};
use super::attention::visible_tokens;
use super::device::{alloc, err};
use crate::cuda::{Blas, Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
use std::{collections::HashMap, path::Path};

pub(super) const ABSORB_MAX_ROWS: usize = 32;
pub(super) const BATCH_ABSORB_MAX_ROWS: usize = 64;
const MAX_SPLITS: usize = 8;
const MAX_Q1H32_SPLITS: usize = 16;
const MAX_HEADS: usize = 64;
const PARTIAL_SLOTS: usize = ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS;
const LATENT: usize = 512;
const IHC_SCRATCH_WIDTH: usize = 72;
const IHC_SPLIT_CTAS: usize = 16;
const IHC_SPLIT_MAX_ROWS: usize = 6;
const IHC_SPLIT_PARTIAL_STRIDE: usize = IHC_SPLIT_CTAS * 9;

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
}

pub(super) fn index_groups_bucket(total_groups: usize) -> usize {
    total_groups.clamp(512, 262_144).next_power_of_two()
}

const MARLIN_ABI: &str = "A:*bf16 B:*u8 C:*bf16 C_tmp:*fp32 b_bias:*bf16 a_scales:*fp32 scales:*u8 global_scale:*fp32 zp:*u8 sorted_token_ids:*i32 expert_ids:*i32 num_tokens_past_padded:*i32 topk_weights:*fp32 top_k:i32 mul_topk_weights:i32 prob_m:i32 prob_n:i32 prob_k:i32 locks:*i32 has_bias:i32 use_atomic_add:i32 use_fp32_reduce:i32";

const MARLIN_GATE_UP_SWIGLU_ABI: &str = "A:*bf16 B_gate:*u8 scales_gate:*u8 global_scale_gate:*fp32 B_up:*u8 scales_up:*u8 global_scale_up:*fp32 C:*bf16 sorted_token_ids:*i32 expert_ids:*i32 num_tokens_past_padded:*i32 top_k:i32 prob_m:i32 prob_n:i32 prob_k:i32 capped:i32";

const FP8_IHC_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_fp8_gemv_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemv_m1_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_sk4_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_add_bias_strided_bf16",
        "src:*bf16 bias:*bf16 dst:*bf16 rows:i32 width:i32 dst_stride:i32",
    ),
    (
        "hy4_ihc_pre_dots_fast",
        "streams:*bf16 fn:*fp32 scratch:*fp32",
    ),
    (
        "hy4_ihc_pre_fast",
        "streams:*bf16 base:*fp32 scale:*fp32 scratch:*fp32 post:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_head_dots_fast",
        "streams:*bf16 fn:*fp32 scratch:*fp32",
    ),
    (
        "hy4_ihc_head_fast",
        "streams:*bf16 base:*fp32 scale:*fp32 scratch:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_rmsnorm_fast",
        "x:*bf16 weight:*bf16 out:*bf16 width:i32",
    ),
    (
        "hy4_ihc_pre_rmsnorm_fast",
        "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 norm_weight:*bf16 post:*fp32 out:*bf16 rows:i32",
    ),
    (
        "hy4_rmsnorm_ihc_post_fast",
        "block:*bf16 norm_weight:*bf16 post:*fp32 streams_in:*bf16 streams_out:*bf16 rows:i32",
    ),
];

const MLA_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_mla_absorb_q_fast",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32",
    ),
    (
        "hy4_mla_absorb_q_tc_fast",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32 m:i32",
    ),
    (
        "hy4_mla_absorbed_paged_split",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_split_merge",
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 sinks:*fp32 context:*fp32 splits:i32",
    ),
    (
        "hy4_mla_absorbed_short_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_short_warp",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_project_v_gated_fast",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16",
    ),
    (
        "hy4_mla_project_v_gated_tc_fast",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16 m:i32",
    ),
    (
        "hy4_index_pool_fast",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 pooled:*bf16 eps:fp32",
    ),
    (
        "hy4_index_scores_paged_fast",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_index_select_fast",
        "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32",
    ),
];

const MOE_ENTRIES: &[(&str, &str)] = &[
    ("hy4_marlin_m8_s3", MARLIN_ABI),
    ("hy4_marlin_m8_n64_dp", MARLIN_ABI),
    ("hy4_marlin_m8_n128_dp", MARLIN_ABI),
    ("hy4_marlin_m16_n128_s3", MARLIN_ABI),
    ("hy4_marlin_m16_n256_s3", MARLIN_ABI),
    ("hy4_marlin_m32_n256_s3", MARLIN_ABI),
    (
        "hy4_align_m_blocks",
        "ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32 block_size:i32",
    ),
    (
        "hy4_w8a16_head_gemv_f32",
        "x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32",
    ),
    (
        "hy4_w8a16_head_gemv_m6_f32",
        "x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32",
    ),
    (
        "hy4_swiglu_fast",
        "gate:*bf16 up:*bf16 out:*bf16 count:i32 capped:i32",
    ),
    (
        "hy4_reduce_fast",
        "down:*bf16 weights:*fp32 out:*bf16 rows:i32",
    ),
    (
        "hy4_add_output_norm_fast",
        "a:*bf16 b:*bf16 gain:*bf16 out:*bf16 rows:i32",
    ),
];

const PREFILL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_prefill_mla_absorbed_tc",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_apply_gate_bf16",
        "x:*bf16 gate:*bf16 out:*bf16 count:i32",
    ),
    (
        "hy4_qhd_to_hqd_bf16",
        "src:*bf16 dst:*bf16 rows:i32 heads:i32 src_dim:i32 dst_dim:i32",
    ),
    (
        "hy4_hqd_to_qhd_gated_bf16",
        "src:*bf16 gate:*bf16 dst:*bf16 rows:i32 heads:i32 dim:i32",
    ),
    (
        "hy4_prefill_index_scores_tc",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_prefill_index_scores_tiled_tc",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32 rows:i32",
    ),
];

const GEMV_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_bf16_gemv_fast",
        "x:*bf16 w:*bf16 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemv_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemm_m8_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemm_m8_tc_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemv_bias_strided_fast",
        "x:*bf16 w:*bf16 bias:*bf16 y:*bf16 m:i32 n:i32 k:i32 y_stride:i32",
    ),
    (
        "hy4_moe_input_gemv_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_input_tc_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_output_add_gemv_fast",
        "routed:*bf16 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 m:i32",
    ),
    (
        "hy4_moe_output_add_tc_fast",
        "routed:*bf16 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 m:i32",
    ),
    (
        "hy4_fp8_gemv_v2_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_ihc_post_fast",
        "post:*fp32 block:*bf16 streams_in:*bf16 streams_out:*bf16 rows:i32",
    ),
    (
        "hy4_argmax_f32_stage1",
        "logits:*fp32 partial_val:*fp32 partial_idx:*i32 partial_finite:*i32 rows:i32 vocab:i32 tiles:i32",
    ),
    (
        "hy4_argmax_f32_stage2",
        "partial_val:*fp32 partial_idx:*i32 partial_finite:*i32 out_ids:*i32 out_finite:*i32 rows:i32 tiles:i32",
    ),
];

const NVFP4_GEMV_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_nvfp4_moe_gemv_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out:*bf16 pairs:i32 top_k:i32",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_group_experts_fast",
        "ids:*i32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
    (
        "hy4_nvfp4_moe_grouped_gemv_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
];

const FP8_IHC_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_fp8_gemv_m1_v2_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemv_m1_v3_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemv_m1_v4_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_v2_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_sk_v2_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_v3_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_sk_v3_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_ihc_pre_rmsnorm_fused_fast",
        "streams:*bf16 weight:*fp32 base:*fp32 scale:*fp32 norm_weight:*bf16 post:*fp32 hidden:*bf16 rows:i32",
    ),
    (
        "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast",
        "block:*bf16 post_norm_weight:*bf16 post_in:*fp32 streams:*bf16 next_weight:*fp32 next_base:*fp32 next_scale:*fp32 next_norm_weight:*bf16 next_post:*fp32 next_hidden:*bf16 rows:i32",
    ),
    (
        "hy4_ihc_post_pre_rmsnorm_fused_fast",
        "block:*bf16 post_in:*fp32 streams:*bf16 next_weight:*fp32 next_base:*fp32 next_scale:*fp32 next_norm_weight:*bf16 next_post:*fp32 next_hidden:*bf16 rows:i32",
    ),
    (
        "hy4_rmsnorm_ihc_post_pre_split_stage1_fast",
        "block:*bf16 post_norm_weight:*bf16 post_in:*fp32 streams:*bf16 next_weight:*fp32 partial_out:*fp32 rows:i32",
    ),
    (
        "hy4_ihc_post_pre_split_stage1_fast",
        "block:*bf16 post_in:*fp32 streams:*bf16 next_weight:*fp32 partial_out:*fp32 rows:i32",
    ),
    (
        "hy4_ihc_pre_rmsnorm_split_stage2_fast",
        "streams:*bf16 partial_out:*fp32 next_base:*fp32 next_scale:*fp32 next_norm_weight:*bf16 next_post:*fp32 next_hidden:*bf16 rows:i32",
    ),
];

const GEMV_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    ("hy4_bf16_gemv_v2_fast", "x:*bf16 w:*bf16 y:*bf16 n:i32 k:i32"),
    (
        "hy4_bf16_gemm_m8_v2_fast",
        "x:*bf16 w:*bf16 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_moe_input_swiglu_gemv_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_input_tc_v2_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_input_tc_swiglu_v2_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_output_add_tc_v2_fast",
        "routed:*bf16 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 m:i32",
    ),
    (
        "hy4_moe_output_add_reduce_gemv_fast",
        "out_partial:*fp32 weights:*fp32 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 rows:i32",
    ),
    (
        "hy4_router_top16_fast",
        "logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32",
    ),
    (
        "hy4_router_top16_v2_fast",
        "logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32",
    ),
    (
        "hy4_mla_qa_kva_gemv_m1_fast",
        "x:*bf16 w_qa:*bf16 w_kva:*bf16 y_qa:*bf16 y_kva:*bf16 n_qa:i32 n_kva:i32 k:i32",
    ),
];

const MLA_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_cache_commit_bf16_fast",
        "src_ptrs:*u64 dst_ptrs:*u64 byte_lens:*i32 num_ops:i32",
    ),
    (
        "hy4_mla_absorbed_short_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_short_warp_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_short_batch_fast",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 sinks:*fp32 context:*fp32 past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 window:i32 budget:i32 page_stride_rows:i32 batch_slots:i32",
    ),
    (
        "hy4_mla_absorbed_short_batch_warp_fast",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 sinks:*fp32 context:*fp32 past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 window:i32 budget:i32 page_stride_rows:i32 batch_slots:i32",
    ),
    (
        "hy4_text_frequencies_meta_fast",
        "inv_freq:*fp32 cosine:*fp32 sine:*fp32 pos_ptr:*i32 step:i32",
    ),
    (
        "hy4_apply_rope_fast",
        "input:*bf16 cosine:*fp32 sine:*fp32 output:*bf16 dim:i32",
    ),
    (
        "hy4_mla_prepare_kv_fast",
        "raw:*bf16 norm:*bf16 cosine:*fp32 sine:*fp32 chunk:*bf16 eps:fp32",
    ),
    (
        "hy4_mla_absorbed_paged_split_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_paged_split_warp_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_index_pool_indirect_fast",
        "keys_ptr_slot:*u64 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 pooled:*bf16 eps:fp32",
    ),
    (
        "hy4_batch_rope_prepare_kv_fast",
        "q:*bf16 raw_kv:*bf16 kv_norm:*bf16 inv_freq:*fp32 chunk_ptrs:*u64 pos_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 heads:i32 q_dim:i32 eps:fp32 batch_slots:i32",
    ),
    (
        "hy4_index_select_meta_fast",
        "scores:*fp32 selected:*i32 past_ptr:*i32 rows:i32 budget:i32",
    ),
    (
        "hy4_index_scores_paged_meta_fast",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past_ptr:*i32 rows:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_mla_absorbed_mq_short_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    (
        "hy4_mla_absorbed_mq_short_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    (
        "hy4_mla_absorbed_mq_split_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    (
        "hy4_mla_absorbed_mq_split_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    (
        "hy4_mla_absorbed_q1h32_split_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    (
        "hy4_mla_absorbed_q1h32_split_meta_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    (
        "hy4_mla_absorbed_q1h32_batch_split_meta_fast",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32 batch_slots:i32",
    ),
];

const PREFILL_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_prefill_mla_absorbed_tc_mh4",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    (
        "hy4_prefill_mla_absorbed_tc_mh4_occ2",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    (
        "hy4_prefill_mla_absorbed_tc_q1h32",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    (
        "hy4_prefill_mla_absorbed_tc_q1h32_occ2",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
];

const MOE_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    ("hy4_marlin_m64_n256_s3", MARLIN_ABI),
    ("hy4_marlin_m64_n256_dp_s3", MARLIN_ABI),
    ("hy4_marlin_m64_n256_dp_s3_v2", MARLIN_ABI),
    ("hy4_marlin_m64_n256_dp_s4", MARLIN_ABI),
    (
        "hy4_align_m_blocks_v2",
        "ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32 block_size:i32",
    ),
    ("hy4_marlin_m32_n128_s3", MARLIN_ABI),
    ("hy4_marlin_m32_n256_dp_s3", MARLIN_ABI),
    ("hy4_marlin_m32_n128_dp_s3", MARLIN_ABI),
    ("hy4_marlin_m16_n256_dp_s3", MARLIN_ABI),
    (
        "hy4_marlin_m32_n256_gate_up_swiglu_s3",
        MARLIN_GATE_UP_SWIGLU_ABI,
    ),
    (
        "hy4_marlin_m32_n256_gate_up_swiglu_dp_s3",
        MARLIN_GATE_UP_SWIGLU_ABI,
    ),
    (
        "hy4_marlin_m64_n256_gate_up_swiglu_s3",
        MARLIN_GATE_UP_SWIGLU_ABI,
    ),
];

const NVFP4_GEMV_OPTIONAL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_nvfp4_moe_gate_up_swiglu_sorted_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 sorted_pairs:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_gemv_sorted_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 sorted_pairs:*i32 out:*bf16 pairs:i32 top_k:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 weights:*fp32 out_f32:*fp32 pairs:i32",
    ),
    (
        "hy4_nvfp4_f32_to_bf16_zero_fast",
        "in_f32:*fp32 out_bf16:*bf16 count:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_det_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
    ),
    (
        "hy4_nvfp4_down_ksplit2_reduce_fast",
        "out_partial:*fp32 weights:*fp32 out_bf16:*bf16 rows:i32",
    ),
    (
        "hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
    (
        "hy4_nvfp4_moe_grouped_gemv_tc_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_v2_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_hfma2_m1_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_det_tc_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_det_tc_v2_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_det_v2_m1_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_w48_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
    ),
];

const PREFILL_MLA_MH4_MAX_SMEM: u32 = 113_440;
const PREFILL_MLA_Q1H32_MAX_SMEM: u32 = 109_744;

struct LoadedKernel<'c> {
    function: Function<'c>,
    args: usize,
    threads: u32,
    shared_bytes: u32,
}

fn check_entry(spec: &KernelSpec, name: &str, args: &str) -> Result<(), String> {
    let expected = args
        .split_ascii_whitespace()
        .map(|field| field.split_once(':').unwrap());
    let actual = spec
        .arguments
        .iter()
        .map(|a| (a.name.as_str(), a.argument_type.as_str()));
    if spec.entry_symbol != name
        || spec.num_warps == 0
        || spec.num_warps > 32
        || !spec.variants.is_empty()
        || !actual.eq(expected)
    {
        return Err(format!("incompatible Hy4 fast-decode kernel ABI for {name}"));
    }
    Ok(())
}

fn check_optional_entry(spec: &KernelSpec, name: &str, args: &str) -> Result<(), String> {
    let expected_types = args
        .split_ascii_whitespace()
        .map(|field| field.split_once(':').unwrap().1);
    let actual_types = spec.arguments.iter().map(|a| a.argument_type.as_str());
    if spec.entry_symbol != name
        || spec.num_warps == 0
        || spec.num_warps > 32
        || !spec.variants.is_empty()
        || !actual_types.eq(expected_types)
    {
        return Err(format!(
            "incompatible optional Hy4 fast-decode kernel ABI for {name}"
        ));
    }
    Ok(())
}

fn load_pack<'c>(
    ctx: &'c Context,
    root: &Path,
    pack: &str,
    entries: &[(&'static str, &str)],
    optional_entries: &[(&'static str, &str)],
    out: &mut HashMap<&'static str, LoadedKernel<'c>>,
) -> Result<(), String> {
    let dir = root.join(pack);
    let manifest = KernelManifest::read_native(&dir, pack).map_err(err)?;
    let mut selected: Vec<(&'static str, &KernelSpec)> = entries
        .iter()
        .map(|&(name, abi)| {
            let spec = manifest
                .kernels
                .iter()
                .find(|k| k.name == name)
                .ok_or_else(|| format!("missing fast-decode kernel {name} in {}", dir.display()))?;
            check_entry(spec, name, abi)?;
            Ok((name, spec))
        })
        .collect::<Result<_, String>>()?;
    for &(name, abi) in optional_entries {
        if let Some(spec) = manifest.kernels.iter().find(|k| k.name == name) {
            check_optional_entry(spec, name, abi)?;
            selected.push((name, spec));
        }
    }
    let images = verify_cubins(&dir, selected.iter().map(|(_, s)| *s)).map_err(err)?;
    let mut modules = HashMap::new();
    for (name, spec) in selected {
        let module = match modules.entry(spec.cubin.as_str()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(ctx.load_module(&images[&spec.cubin].0).map_err(err)?)
            }
        };
        let func = module.get_function(name).map_err(err)?;
        let optin_smem = if name == "hy4_prefill_mla_absorbed_tc_mh4" {
            spec.shared_memory_bytes.max(PREFILL_MLA_MH4_MAX_SMEM)
        } else if name == "hy4_prefill_mla_absorbed_tc_q1h32" {
            spec.shared_memory_bytes.max(PREFILL_MLA_Q1H32_MAX_SMEM)
        } else {
            spec.shared_memory_bytes
        };
        if optin_smem > 0 {
            func.set_max_dynamic_shared_memory(optin_smem).map_err(err)?;
        }
        let launch_smem = if name == "hy4_prefill_mla_absorbed_tc_mh4"
            && spec.shared_memory_bytes == 0
        {
            PREFILL_MLA_MH4_MAX_SMEM
        } else if name == "hy4_prefill_mla_absorbed_tc_q1h32" && spec.shared_memory_bytes == 0 {
            PREFILL_MLA_Q1H32_MAX_SMEM
        } else {
            spec.shared_memory_bytes
        };
        out.insert(
            name,
            LoadedKernel {
                function: func,
                args: spec.arguments.len(),
                threads: spec.num_warps * 32,
                shared_bytes: launch_smem,
            },
        );
    }
    Ok(())
}

pub(crate) fn validate_packs(root: &Path) -> Result<(), String> {
    for (pack, entries, optional) in [
        ("fast_fp8_ihc", FP8_IHC_ENTRIES, false),
        ("fast_mla", MLA_ENTRIES, false),
        ("fast_moe", MOE_ENTRIES, true),
        ("fast_prefill", PREFILL_ENTRIES, true),
        ("fast_gemv", GEMV_ENTRIES, true),
        ("fast_nvfp4_gemv", NVFP4_GEMV_ENTRIES, true),
    ] {
        let dir = root.join(pack);
        if optional && !dir.join("manifest.json").is_file() {
            continue;
        }
        let manifest = KernelManifest::read_native(&dir, pack).map_err(err)?;
        let specs: Vec<&KernelSpec> = entries
            .iter()
            .map(|&(name, abi)| {
                let spec = manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == name)
                    .ok_or_else(|| format!("missing fast-decode kernel {name} in {}", dir.display()))?;
                check_entry(spec, name, abi)?;
                Ok(spec)
            })
            .collect::<Result<_, String>>()?;
        verify_cubins(&dir, specs).map_err(err)?;
    }
    Ok(())
}

pub(super) struct FastDecode<'c> {
    functions: HashMap<&'static str, LoadedKernel<'c>>,
    has_fast_moe: bool,
    has_fast_prefill: bool,
    has_fast_gemv: bool,
    has_fast_nvfp4_gemv: bool,
    disable_w15_mla: bool,
    disable_w15_fp8: bool,
    disable_w15_prefill: bool,
    disable_w16: bool,
    disable_w17_ihc: bool,
    sms: u32,
    ihc_scratch: DeviceBuffer<'c, f32>,
    ihc_max_rows: usize,
    absorbed: DeviceBuffer<'c, f32>,
    partial_out: DeviceBuffer<'c, f32>,
    partial_max: DeviceBuffer<'c, f32>,
    partial_den: DeviceBuffer<'c, f32>,
    context: DeviceBuffer<'c, f32>,
}

impl<'c> FastDecode<'c> {
    pub(super) fn workspace_bytes(max_rows: usize) -> usize {
        let ihc = max_rows * IHC_SCRATCH_WIDTH * size_of::<f32>();
        let absorbed = BATCH_ABSORB_MAX_ROWS * MAX_HEADS * LATENT * size_of::<f32>();
        let partial_out = ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS * LATENT * size_of::<f32>();
        let partial_meta = 2 * ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS * size_of::<f32>();
        let context = BATCH_ABSORB_MAX_ROWS * MAX_HEADS * LATENT * size_of::<f32>();
        ihc + absorbed + partial_out + partial_meta + context
    }

    pub(super) fn load(ctx: &'c Context, root: &Path, max_rows: usize) -> Result<Self, String> {
        let mut functions = HashMap::new();
        load_pack(
            ctx,
            root,
            "fast_fp8_ihc",
            FP8_IHC_ENTRIES,
            FP8_IHC_OPTIONAL_ENTRIES,
            &mut functions,
        )?;
        load_pack(
            ctx,
            root,
            "fast_mla",
            MLA_ENTRIES,
            MLA_OPTIONAL_ENTRIES,
            &mut functions,
        )?;
        let has_fast_moe = root.join("fast_moe").join("manifest.json").is_file();
        if has_fast_moe {
            load_pack(ctx, root, "fast_moe", MOE_ENTRIES, MOE_OPTIONAL_ENTRIES, &mut functions)?;
        }
        let has_fast_prefill = root.join("fast_prefill").join("manifest.json").is_file();
        if has_fast_prefill {
            load_pack(
                ctx,
                root,
                "fast_prefill",
                PREFILL_ENTRIES,
                PREFILL_OPTIONAL_ENTRIES,
                &mut functions,
            )?;
        }
        let has_fast_gemv = root.join("fast_gemv").join("manifest.json").is_file();
        if has_fast_gemv {
            load_pack(
                ctx,
                root,
                "fast_gemv",
                GEMV_ENTRIES,
                GEMV_OPTIONAL_ENTRIES,
                &mut functions,
            )?;
        }
        let has_fast_nvfp4_gemv = root.join("fast_nvfp4_gemv").join("manifest.json").is_file();
        if has_fast_nvfp4_gemv {
            load_pack(
                ctx,
                root,
                "fast_nvfp4_gemv",
                NVFP4_GEMV_ENTRIES,
                NVFP4_GEMV_OPTIONAL_ENTRIES,
                &mut functions,
            )?;
        }
        let sms = u32::try_from(ctx.multi_processor_count().map_err(err)?).map_err(err)?;
        Ok(Self {
            functions,
            has_fast_moe,
            has_fast_prefill,
            has_fast_gemv,
            has_fast_nvfp4_gemv,
            disable_w15_mla: env_flag("HY4_DISABLE_W15_MLA"),
            disable_w15_fp8: env_flag("HY4_DISABLE_W15_FP8"),
            disable_w15_prefill: env_flag("HY4_DISABLE_W15_PREFILL"),
            disable_w16: env_flag("HY4_DISABLE_W16"),
            disable_w17_ihc: env_flag("HY4_DISABLE_W17_IHC"),
            sms,
            ihc_scratch: alloc(ctx, max_rows, IHC_SCRATCH_WIDTH)?,
            ihc_max_rows: max_rows,
            absorbed: alloc(ctx, BATCH_ABSORB_MAX_ROWS * MAX_HEADS, LATENT)?,
            partial_out: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS, LATENT)?,
            partial_max: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS, MAX_SPLITS)?,
            partial_den: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS, MAX_SPLITS)?,
            context: alloc(ctx, BATCH_ABSORB_MAX_ROWS * MAX_HEADS, LATENT)?,
        })
    }

    pub(super) fn has_fast_moe(&self) -> bool {
        self.has_fast_moe
    }

    pub(super) fn has_fast_prefill(&self) -> bool {
        self.has_fast_prefill
    }

    pub(super) fn has_fast_gemv(&self) -> bool {
        self.has_fast_gemv
    }

    pub(super) fn has_fast_nvfp4_gemv(&self) -> bool {
        self.has_fast_nvfp4_gemv
    }

    pub(super) fn has_marlin_m64(&self) -> bool {
        (!self.disable_w15_prefill && self.functions.contains_key("hy4_marlin_m64_n256_dp_s4"))
            || self.functions.contains_key("hy4_marlin_m64_n256_dp_s3")
            || self.functions.contains_key("hy4_marlin_m64_n256_s3")
    }

    pub(super) fn has_w15_q1h32_split(&self) -> bool {
        !self.disable_w15_mla
            && self.functions.contains_key("hy4_mla_absorbed_q1h32_split_fast")
    }

    pub(super) fn has_w15_q1h32_split_meta(&self) -> bool {
        !self.disable_w15_mla
            && self
                .functions
                .contains_key("hy4_mla_absorbed_q1h32_split_meta_fast")
    }

    pub(super) fn has_w15_q1h32_batch_split_meta(&self) -> bool {
        !self.disable_w15_mla
            && self
                .functions
                .contains_key("hy4_mla_absorbed_q1h32_batch_split_meta_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_marlin_m32_n128(&self) -> bool {
        self.functions.contains_key("hy4_marlin_m32_n128_s3")
    }

    #[allow(dead_code)]
    pub(super) fn has_marlin_m32_gate_up_swiglu(&self) -> bool {
        self.functions
            .contains_key("hy4_marlin_m32_n256_gate_up_swiglu_s3")
    }

    #[allow(dead_code)]
    pub(super) fn has_marlin_m64_gate_up_swiglu(&self) -> bool {
        self.functions
            .contains_key("hy4_marlin_m64_n256_gate_up_swiglu_s3")
    }

    pub(super) fn has_prefill_mla_mh4(&self) -> bool {
        (!self.disable_w15_prefill
            && self
                .functions
                .contains_key("hy4_prefill_mla_absorbed_tc_mh4_occ2"))
            || self.functions.contains_key("hy4_prefill_mla_absorbed_tc_mh4")
    }

    #[allow(dead_code)]
    pub(super) fn has_cache_commit_fast(&self) -> bool {
        self.functions.contains_key("hy4_cache_commit_bf16_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_absorbed_short_meta(&self) -> bool {
        self.functions.contains_key("hy4_mla_absorbed_short_meta_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_absorbed_paged_split_meta(&self) -> bool {
        self.functions
            .contains_key("hy4_mla_absorbed_paged_split_meta_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_index_pool_indirect(&self) -> bool {
        self.functions.contains_key("hy4_index_pool_indirect_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_batch_rope_prepare_kv(&self) -> bool {
        self.functions
            .contains_key("hy4_batch_rope_prepare_kv_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_absorbed_short_batch(&self) -> bool {
        self.functions.contains_key("hy4_mla_absorbed_short_batch_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_text_frequencies_meta(&self) -> bool {
        self.functions.contains_key("hy4_text_frequencies_meta_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_apply_rope_fast(&self) -> bool {
        self.functions.contains_key("hy4_apply_rope_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_mla_prepare_kv_fast(&self) -> bool {
        self.functions.contains_key("hy4_mla_prepare_kv_fast")
    }

    pub(super) fn has_index_select_meta(&self) -> bool {
        self.functions.contains_key("hy4_index_select_meta_fast")
    }

    pub(super) fn has_index_scores_paged_meta(&self) -> bool {
        self.functions
            .contains_key("hy4_index_scores_paged_meta_fast")
    }

    pub(super) fn has_prefill_mla_q1h32(&self) -> bool {
        self.functions
            .contains_key("hy4_prefill_mla_absorbed_tc_q1h32")
    }

    #[allow(dead_code)]
    pub(super) fn has_marlin_m32_gate_up_swiglu_dp(&self) -> bool {
        self.functions
            .contains_key("hy4_marlin_m32_n256_gate_up_swiglu_dp_s3")
    }

    pub(super) fn has_fp8_gemv_m1_v2(&self) -> bool {
        self.functions.contains_key("hy4_fp8_gemv_m1_v2_fast")
    }

    pub(super) fn has_grouped_nvfp4(&self) -> bool {
        self.functions.contains_key("hy4_nvfp4_group_experts_fast")
            && self
                .functions
                .contains_key("hy4_nvfp4_moe_grouped_gate_up_swiglu_fast")
            && self
                .functions
                .contains_key("hy4_nvfp4_moe_grouped_gemv_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_sorted_nvfp4(&self) -> bool {
        self.functions
            .contains_key("hy4_nvfp4_moe_gate_up_swiglu_sorted_fast")
            && self
                .functions
                .contains_key("hy4_nvfp4_moe_gemv_sorted_fast")
    }

    pub(super) fn has_down_ksplit2(&self) -> bool {
        self.functions
            .contains_key("hy4_nvfp4_moe_down_ksplit2_fast")
            && self
                .functions
                .contains_key("hy4_nvfp4_f32_to_bf16_zero_fast")
    }

    #[allow(dead_code)]
    pub(super) fn has_down_ksplit2_det(&self) -> bool {
        self.functions
            .contains_key("hy4_nvfp4_moe_down_ksplit2_det_fast")
            && self
                .functions
                .contains_key("hy4_nvfp4_down_ksplit2_reduce_fast")
    }

    fn launch(
        &self,
        stream: &Stream<'c>,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        let k = self
            .functions
            .get(name)
            .ok_or_else(|| format!("missing fast-decode kernel {name}"))?;
        if args.len() != k.args {
            return Err(format!("{name} expects {} arguments, got {}", k.args, args.len()));
        }
        stream
            .launch(
                &k.function,
                LaunchConfig::new(grid, [k.threads, 1, 1], k.shared_bytes),
                args,
            )
            .map_err(|e| format!("{name}: {e}"))
    }

    pub(super) fn marlin_moe(
        &self,
        stream: &Stream<'c>,
        args: &[KernelArg<'c, '_>],
        pairs: usize,
        block_size: usize,
    ) -> Result<(), String> {
        if block_size == 64 {
            if !self.disable_w15_prefill {
                let prefer_s3_v2 = std::env::var("HY4_MARLIN_M64_VARIANT")
                    .map(|v| v == "s3_v2")
                    .unwrap_or(false);
                if prefer_s3_v2 && self.functions.contains_key("hy4_marlin_m64_n256_dp_s3_v2") {
                    return self.launch(
                        stream,
                        "hy4_marlin_m64_n256_dp_s3_v2",
                        [self.sms * 2, 1, 1],
                        args,
                    );
                }
                if self.functions.contains_key("hy4_marlin_m64_n256_dp_s4") {
                    return self.launch(
                        stream,
                        "hy4_marlin_m64_n256_dp_s4",
                        [self.sms * 2, 1, 1],
                        args,
                    );
                }
                if self.functions.contains_key("hy4_marlin_m64_n256_dp_s3_v2") {
                    return self.launch(
                        stream,
                        "hy4_marlin_m64_n256_dp_s3_v2",
                        [self.sms * 2, 1, 1],
                        args,
                    );
                }
            }
            if self.functions.contains_key("hy4_marlin_m64_n256_dp_s3") {
                return self.launch(stream, "hy4_marlin_m64_n256_dp_s3", [self.sms * 2, 1, 1], args);
            }
            if self.has_marlin_m64() {
                return self.launch(stream, "hy4_marlin_m64_n256_s3", [self.sms * 2, 1, 1], args);
            }
        }
        if block_size == 32 {
            if self.functions.contains_key("hy4_marlin_m32_n256_dp_s3") {
                return self.launch(stream, "hy4_marlin_m32_n256_dp_s3", [self.sms * 4, 1, 1], args);
            }
            return self.launch(stream, "hy4_marlin_m32_n256_s3", [self.sms * 2, 1, 1], args);
        }
        if block_size == 16 {
            if self.functions.contains_key("hy4_marlin_m16_n256_dp_s3") {
                return self.launch(stream, "hy4_marlin_m16_n256_dp_s3", [self.sms * 4, 1, 1], args);
            }
            return self.launch(stream, "hy4_marlin_m16_n256_s3", [self.sms * 2, 1, 1], args);
        }
        if pairs <= 128 {
            // Zero-lock DP m8 N=64 tile (64 threads, 10 KiB smem, 6 CTAs/SM).
            // N=1536 -> 24 N-tiles per expert block.
            let max_tiles = u32::try_from(pairs.saturating_mul(24)).unwrap_or(u32::MAX);
            let grid = (self.sms.saturating_mul(6)).min(max_tiles).max(1);
            self.launch(stream, "hy4_marlin_m8_n64_dp", [grid, 1, 1], args)
        } else {
            // 3-stage L1-preserving Stream-K m8 N=128 tile (matches ws.locks/tmp = 2 * sms).
            self.launch(stream, "hy4_marlin_m8_s3", [self.sms * 2, 1, 1], args)
        }
    }

    pub(super) fn try_router_top16(
        &self,
        stream: &Stream<'c>,
        logits: &DeviceBuffer<'c, f32>,
        bias: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        weights: &DeviceBuffer<'c, f32>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 {
            return None;
        }
        let sym = if !self.disable_w16 && self.functions.contains_key("hy4_router_top16_v2_fast") {
            "hy4_router_top16_v2_fast"
        } else if self.functions.contains_key("hy4_router_top16_fast") {
            "hy4_router_top16_fast"
        } else {
            return None;
        };
        Some(self.launch(
            stream,
            sym,
            [rows as u32, 1, 1],
            &[
                logits.as_arg(),
                bias.as_arg(),
                ids.as_arg(),
                weights.as_arg(),
            ],
        ))
    }

    #[allow(dead_code)]
    pub(super) fn marlin_moe_m32_n128(
        &self,
        stream: &Stream<'c>,
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        self.launch(stream, "hy4_marlin_m32_n128_s3", [self.sms * 2, 1, 1], args)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn marlin_moe_gate_up_swiglu(
        &self,
        stream: &Stream<'c>,
        block_size: usize,
        a: &DeviceBuffer<'c, u16>,
        b_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        b_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        c_out: &DeviceBuffer<'c, u16>,
        sorted_ids: &DeviceBuffer<'c, i32>,
        expert_ids: &DeviceBuffer<'c, i32>,
        num_tokens: &DeviceBuffer<'c, i32>,
        top_k: usize,
        m: usize,
        n: usize,
        k: usize,
        capped: bool,
    ) -> Result<(), String> {
        let (sym, mult) = if block_size == 64 {
            ("hy4_marlin_m64_n256_gate_up_swiglu_s3", 2u32)
        } else if self
            .functions
            .contains_key("hy4_marlin_m32_n256_gate_up_swiglu_dp_s3")
        {
            ("hy4_marlin_m32_n256_gate_up_swiglu_dp_s3", 4u32)
        } else {
            ("hy4_marlin_m32_n256_gate_up_swiglu_s3", 3u32)
        };
        self.launch(
            stream,
            sym,
            [self.sms * mult, 1, 1],
            &[
                a.as_arg(),
                b_gate.as_arg(),
                s_gate.as_arg(),
                g_gate.as_arg(),
                b_up.as_arg(),
                s_up.as_arg(),
                g_up.as_arg(),
                c_out.as_arg(),
                sorted_ids.as_arg(),
                expert_ids.as_arg(),
                num_tokens.as_arg(),
                (top_k as i32).into(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
                i32::from(capped).into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn marlin_moe_m32_gate_up_swiglu(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        b_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        b_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        c_out: &DeviceBuffer<'c, u16>,
        sorted_ids: &DeviceBuffer<'c, i32>,
        expert_ids: &DeviceBuffer<'c, i32>,
        num_tokens: &DeviceBuffer<'c, i32>,
        m: usize,
        n: usize,
        k: usize,
        top_k: usize,
    ) -> Result<(), String> {
        self.marlin_moe_gate_up_swiglu(
            stream, 32, a, b_gate, s_gate, g_gate, b_up, s_up, g_up, c_out, sorted_ids,
            expert_ids, num_tokens, top_k, m, n, k, true,
        )
    }

    pub(super) fn align_m_blocks(
        &self,
        stream: &Stream<'c>,
        ids: &DeviceBuffer<'c, i32>,
        sorted: &DeviceBuffer<'c, i32>,
        blocks: &DeviceBuffer<'c, i32>,
        total: &DeviceBuffer<'c, i32>,
        rows: usize,
        block_size: usize,
    ) -> Result<(), String> {
        let sym = if !self.disable_w15_prefill
            && self.functions.contains_key("hy4_align_m_blocks_v2")
        {
            "hy4_align_m_blocks_v2"
        } else {
            "hy4_align_m_blocks"
        };
        self.launch(
            stream,
            sym,
            [1, 1, 1],
            &[
                ids.as_arg(),
                sorted.as_arg(),
                blocks.as_arg(),
                total.as_arg(),
                (rows as i32).into(),
                (block_size as i32).into(),
            ],
        )
    }

    pub(super) fn swiglu_fast(
        &self,
        stream: &Stream<'c>,
        gate: &DeviceBuffer<'c, u16>,
        up: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        count: usize,
        capped: bool,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_swiglu_fast",
            [count.div_ceil(2048) as u32, 1, 1],
            &[
                gate.as_arg(),
                up.as_arg(),
                out.as_arg(),
                (count as i32).into(),
                i32::from(capped).into(),
            ],
        )
    }

    pub(super) fn reduce_fast(
        &self,
        stream: &Stream<'c>,
        down: &DeviceBuffer<'c, u16>,
        weights: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_reduce_fast",
            [6, rows as u32, 1],
            &[
                down.as_arg(),
                weights.as_arg(),
                out.as_arg(),
                (rows as i32).into(),
            ],
        )
    }

    pub(super) fn add_output_norm_fast(
        &self,
        stream: &Stream<'c>,
        a: KernelArg<'c, '_>,
        b: KernelArg<'c, '_>,
        gain: &DeviceBuffer<'c, u16>,
        out: KernelArg<'c, '_>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_add_output_norm_fast",
            [rows as u32, 1, 1],
            &[a, b, gain.as_arg(), out, (rows as i32).into()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fp8_gemv_m1(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        codes: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let args = [
            x.as_arg(),
            codes.as_arg(),
            scales.as_arg(),
            out.as_arg(),
            (n as i32).into(),
            (k as i32).into(),
        ];
        if !self.disable_w15_fp8
            && (4096..=8192).contains(&n)
            && self.functions.contains_key("hy4_fp8_gemv_m1_v4_fast")
        {
            // Wave N15-B M=1 FP8 GEMV v4: 4 rows/CTA (2 row-pairs x 2-way in-CTA split-K).
            // Hybrid dispatch from CMP 170HX profile: v4 wins on N=8192 (18.7 vs 20.3 us),
            // v3 on N>=16384, and v2 on N<=3072 (36.7 vs 38.0 us).
            self.launch(
                stream,
                "hy4_fp8_gemv_m1_v4_fast",
                [n.div_ceil(4) as u32, 1, 1],
                &args,
            )
        } else if n >= 8192
            && n.is_multiple_of(8)
            && self.functions.contains_key("hy4_fp8_gemv_m1_v3_fast")
        {
            let kernel = &self.functions["hy4_fp8_gemv_m1_v3_fast"];
            stream
                .launch(
                    &kernel.function,
                    LaunchConfig::new([(n / 8) as u32, 1, 1], [128, 1, 1], kernel.shared_bytes),
                    &args,
                )
                .map_err(|e| format!("hy4_fp8_gemv_m1_v3_fast: {e}"))
        } else if self.has_fp8_gemv_m1_v2() {
            let kernel = &self.functions["hy4_fp8_gemv_m1_v2_fast"];
            stream
                .launch(
                    &kernel.function,
                    LaunchConfig::new([n.div_ceil(2) as u32, 1, 1], [128, 1, 1], kernel.shared_bytes),
                    &args,
                )
                .map_err(|e| format!("hy4_fp8_gemv_m1_v2_fast: {e}"))
        } else {
            self.launch(
                stream,
                "hy4_fp8_gemv_m1_fast",
                [n.div_ceil(4) as u32, 1, 1],
                &args,
            )
        }
    }

    pub(super) fn try_fp8_linear(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        codes: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > 32 || n % 128 != 0 || k % 128 != 0 {
            return None;
        }
        if rows == 1 {
            Some(self.fp8_gemv_m1(stream, x, codes, scales, out, n, k))
        } else if n < 8192 && k >= 2048 {
            // CMP 170HX profile: sk4_fast (47.8 us) beats sk_v3_fast (50.5 us) on N<8192, K>=2048.
            Some(self.launch(
                stream,
                "hy4_fp8_gemm_m8_tc_sk4_fast",
                [n.div_ceil(16) as u32, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    codes.as_arg(),
                    scales.as_arg(),
                    out.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else {
            // Wave N15-B FP8 m8 TC v3 (verify tile_n=32 grid formula matches N15-B build),
            // falling back to Wave N14 hybrid: v2 (32 N-cols/CTA) on N<=8192, m8_tc_fast (64) on N=16384.
            let (sym, gx) = if !self.disable_w15_fp8
                && self.functions.contains_key("hy4_fp8_gemm_m8_tc_v3_fast")
            {
                ("hy4_fp8_gemm_m8_tc_v3_fast", n.div_ceil(32) as u32)
            } else if n <= 8192 && self.functions.contains_key("hy4_fp8_gemm_m8_tc_v2_fast") {
                ("hy4_fp8_gemm_m8_tc_v2_fast", n.div_ceil(32) as u32)
            } else {
                ("hy4_fp8_gemm_m8_tc_fast", n.div_ceil(64) as u32)
            };
            Some(self.launch(
                stream,
                sym,
                [gx, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    codes.as_arg(),
                    scales.as_arg(),
                    out.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        }
    }

    pub(super) fn add_bias_strided_bf16(
        &self,
        stream: &Stream<'c>,
        src: &DeviceBuffer<'c, u16>,
        bias: &DeviceBuffer<'c, u16>,
        dst: KernelArg<'c, '_>,
        rows: usize,
        width: usize,
        dst_stride: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_add_bias_strided_bf16",
            [width.div_ceil(1024) as u32, rows as u32, 1],
            &[
                src.as_arg(),
                bias.as_arg(),
                dst,
                (rows as i32).into(),
                (width as i32).into(),
                (dst_stride as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_pre(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        post: &DeviceBuffer<'c, f32>,
        hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > self.ihc_max_rows {
            return None;
        }
        let step1 = self.launch(
            stream,
            "hy4_ihc_pre_dots_fast",
            [rows as u32, 64, 1],
            &[streams.as_arg(), weight.as_arg(), self.ihc_scratch.as_arg()],
        );
        if let Err(e) = step1 {
            return Some(Err(e));
        }
        Some(self.launch(
            stream,
            "hy4_ihc_pre_fast",
            [rows as u32, 12, 1],
            &[
                streams.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                self.ihc_scratch.as_arg(),
                post.as_arg(),
                hidden.as_arg(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_head(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > self.ihc_max_rows {
            return None;
        }
        let step1 = self.launch(
            stream,
            "hy4_ihc_head_dots_fast",
            [rows as u32, 32, 1],
            &[streams.as_arg(), weight.as_arg(), self.ihc_scratch.as_arg()],
        );
        if let Err(e) = step1 {
            return Some(Err(e));
        }
        Some(self.launch(
            stream,
            "hy4_ihc_head_fast",
            [rows as u32, 12, 1],
            &[
                streams.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                self.ihc_scratch.as_arg(),
                hidden.as_arg(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_pre_rmsnorm(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        norm_weight: &DeviceBuffer<'c, u16>,
        post: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 {
            return None;
        }
        let sym = if rows < 32 {
            if self.functions.contains_key("hy4_ihc_pre_rmsnorm_fused_fast") {
                "hy4_ihc_pre_rmsnorm_fused_fast"
            } else {
                return None;
            }
        } else {
            "hy4_ihc_pre_rmsnorm_fast"
        };
        Some(self.launch(
            stream,
            sym,
            [rows as u32, 1, 1],
            &[
                streams.as_arg(),
                weight.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                norm_weight.as_arg(),
                post.as_arg(),
                out.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    pub(super) fn try_rmsnorm_ihc_post(
        &self,
        stream: &Stream<'c>,
        block: &DeviceBuffer<'c, u16>,
        norm_weight: &DeviceBuffer<'c, u16>,
        post: &DeviceBuffer<'c, f32>,
        streams: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_rmsnorm_ihc_post_fast",
            [rows as u32, 1, 1],
            &[
                block.as_arg(),
                norm_weight.as_arg(),
                post.as_arg(),
                streams.as_arg(),
                streams.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    pub(super) fn try_rmsnorm(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        width: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || width == 0 || width % 128 != 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_rmsnorm_fast",
            [rows as u32, 1, 1],
            &[x.as_arg(), weight.as_arg(), out.as_arg(), (width as i32).into()],
        ))
    }

    pub(super) fn absorb_q(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_ABSORB_MAX_ROWS || heads > MAX_HEADS {
            return Err("absorb_q shape exceeds fast-decode workspace".into());
        }
        if rows == 1 {
            self.launch(
                stream,
                "hy4_mla_absorb_q_fast",
                [1, heads as u32, 16],
                &[query.as_arg(), kv_b.as_arg(), self.absorbed.as_arg()],
            )
        } else {
            self.launch(
                stream,
                "hy4_mla_absorb_q_tc_fast",
                [rows.div_ceil(16) as u32, heads as u32, 8],
                &[
                    query.as_arg(),
                    kv_b.as_arg(),
                    self.absorbed.as_arg(),
                    (rows as i32).into(),
                ],
            )
        }
    }

    /// Computes Wave N15-A q1h32 split count for single-sequence / verification absorbed MLA.
    /// Returns `None` when `q1h32` is inapplicable (`rows == 1 && vis <= 64`, or `heads % 32 != 0`).
    pub(super) fn q1h32_mla_splits(
        rows: usize,
        heads: usize,
        indexed: bool,
        past: usize,
    ) -> Option<usize> {
        if rows == 0 || !heads.is_multiple_of(32) || heads > MAX_HEADS {
            return None;
        }
        let vis = visible_tokens(indexed, past + rows - 1);
        if vis <= 64 && rows < 2 {
            return None;
        }
        let cap = (PARTIAL_SLOTS / (rows * heads)).clamp(1, MAX_Q1H32_SPLITS);
        let splits = if rows == 1 {
            if !indexed || vis >= 256 { 16 } else { 8 }
        } else if rows <= 8 {
            if vis >= 512 { 8 } else { 4 }
        } else if vis >= 512 {
            4
        } else {
            2
        };
        Some(splits.min(cap).max(1))
    }

    /// Computes Wave N15-A q1h32 batch split count depending ONLY on `(total_rows, heads)`
    /// so `BatchGraphKey` remains past-invariant with zero CUDA graph recaptures.
    pub(super) fn q1h32_batch_splits(total_rows: usize, heads: usize) -> Option<usize> {
        if total_rows == 0
            || total_rows > BATCH_ABSORB_MAX_ROWS
            || !heads.is_multiple_of(32)
            || heads > MAX_HEADS
        {
            return None;
        }
        let cap = (PARTIAL_SLOTS / (total_rows * heads)).clamp(1, MAX_Q1H32_SPLITS);
        let base_ctas = total_rows * (heads / 32);
        let target = 128usize.div_ceil(base_ctas).next_power_of_two();
        Some(target.clamp(1, cap))
    }

    /// Computes `(use_paged_split, kv_splits)` for absorbed MLA dispatch, honoring
    /// Wave N15-A q1h32 split rules when `use_q1h32` is true.
    pub(super) fn absorbed_mla_splits_for(
        rows: usize,
        heads: usize,
        indexed: bool,
        past: usize,
        use_q1h32: bool,
    ) -> (bool, usize) {
        if use_q1h32 {
            if let Some(splits) = Self::q1h32_mla_splits(rows, heads, indexed, past) {
                return (true, splits);
            }
        }
        Self::absorbed_mla_splits(rows, heads, indexed, past)
    }

    /// Computes `(use_paged_split, kv_splits)` for absorbed MLA dispatch so graph
    /// topology keys and [`Self::absorbed_mla_meta_core_at`] stay strictly aligned.
    pub(super) fn absorbed_mla_splits(
        rows: usize,
        heads: usize,
        indexed: bool,
        past: usize,
    ) -> (bool, usize) {
        let vis = visible_tokens(indexed, past + rows - 1);
        if rows * heads <= 64 {
            if vis <= 64 {
                return (false, 1);
            }
            let splits: usize = if vis >= 1024 { 8 } else { 4 };
            return (true, splits.clamp(1, MAX_SPLITS));
        }
        // Multi-query shared-KV path (rows in 2..=8, e.g. M=6 verify): grid is [1, heads, splits],
        // so splits = 4..8 saturates all 74 SMs (128-512 CTAs) while reading KV ONCE per split.
        // Wave N13 profile: mq_split (61.5 us @ splits=4) beats mq_short (90.6 us @ splits=1).
        if (2..=8).contains(&rows) {
            if vis <= 32 {
                return (false, 1);
            }
            let splits: usize = if vis >= 512 { 8 } else { 4 };
            return (true, splits.clamp(1, MAX_SPLITS));
        }
        if vis <= 256 {
            return (false, 1);
        }
        let splits: usize = if rows * heads <= 128 && vis >= 512 {
            2
        } else {
            1
        };
        (true, splits.clamp(1, MAX_SPLITS))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_core_at(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        row_offset: usize,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        if rows == 0
            || rows > ABSORB_MAX_ROWS
            || row_offset + rows > BATCH_ABSORB_MAX_ROWS
            || heads > MAX_HEADS
        {
            return Err("absorbed MLA core shape exceeds fast-decode workspace".into());
        }
        let indexed = window == 0;
        let use_q1h32 = self.has_w15_q1h32_split() && heads.is_multiple_of(32);
        let (use_split, splits) =
            Self::absorbed_mla_splits_for(rows, heads, indexed, past, use_q1h32);
        let elem_offset = row_offset * heads * LATENT;
        let absorbed_arg = self.absorbed.as_arg_at(elem_offset).map_err(err)?;
        let context_arg = self.context.as_arg_at(elem_offset).map_err(err)?;

        if !use_split || splits == 1 {
            if (2..=8).contains(&rows)
                && self.functions.contains_key("hy4_mla_absorbed_mq_short_fast")
            {
                return self.launch(
                    stream,
                    "hy4_mla_absorbed_mq_short_fast",
                    [1, heads as u32, 1],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        sinks.as_arg(),
                        context_arg,
                        (past as i32).into(),
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (rows as i32).into(),
                    ],
                );
            }
            // 1-warp zero-barrier short_warp needs >= 128 CTAs (rows * heads >= 128) to saturate
            // 74 SMs; smaller grids use 4-warp short_fast for latency hiding.
            let sym = if rows * heads >= 128
                && self.functions.contains_key("hy4_mla_absorbed_short_warp")
            {
                "hy4_mla_absorbed_short_warp"
            } else {
                "hy4_mla_absorbed_short_fast"
            };
            self.launch(
                stream,
                sym,
                [rows as u32, heads as u32, 1],
                &[
                    query.as_arg(),
                    absorbed_arg,
                    old,
                    pages,
                    chunk,
                    groups,
                    sinks.as_arg(),
                    context_arg,
                    (past as i32).into(),
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                ],
            )
        } else {
            if use_q1h32 {
                self.launch(
                    stream,
                    "hy4_mla_absorbed_q1h32_split_fast",
                    [rows as u32, (heads / 32) as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        (past as i32).into(),
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (heads as i32).into(),
                    ],
                )?;
            } else if (2..=8).contains(&rows)
                && self.functions.contains_key("hy4_mla_absorbed_mq_split_fast")
            {
                self.launch(
                    stream,
                    "hy4_mla_absorbed_mq_split_fast",
                    [1, heads as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        (past as i32).into(),
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (rows as i32).into(),
                    ],
                )?;
            } else {
                self.launch(
                    stream,
                    "hy4_mla_absorbed_paged_split",
                    [rows as u32, heads as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        (past as i32).into(),
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                    ],
                )?;
            }
            self.launch(
                stream,
                "hy4_mla_absorbed_split_merge",
                [rows as u32, heads as u32, 1],
                &[
                    self.partial_out.as_arg(),
                    self.partial_max.as_arg(),
                    self.partial_den.as_arg(),
                    sinks.as_arg(),
                    context_arg,
                    (splits as i32).into(),
                ],
            )
        }
    }

    pub(super) fn project_v_gated(
        &self,
        stream: &Stream<'c>,
        kv_b: &DeviceBuffer<'c, u16>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_ABSORB_MAX_ROWS || heads > MAX_HEADS {
            return Err("project_v_gated shape exceeds fast-decode workspace".into());
        }
        if rows == 1 {
            self.launch(
                stream,
                "hy4_mla_project_v_gated_fast",
                [1, heads as u32, 16],
                &[
                    self.context.as_arg(),
                    kv_b.as_arg(),
                    gate.as_arg(),
                    output.as_arg(),
                ],
            )
        } else {
            self.launch(
                stream,
                "hy4_mla_project_v_gated_tc_fast",
                [rows.div_ceil(16) as u32, heads as u32, 4],
                &[
                    self.context.as_arg(),
                    kv_b.as_arg(),
                    gate.as_arg(),
                    output.as_arg(),
                    (rows as i32).into(),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_pool_fast(
        &self,
        stream: &Stream<'c>,
        keys: KernelArg<'c, '_>,
        w_value: KernelArg<'c, '_>,
        w_gate: KernelArg<'c, '_>,
        ape: KernelArg<'c, '_>,
        norm: KernelArg<'c, '_>,
        group_cos: KernelArg<'c, '_>,
        group_sin: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        complete_groups: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_pool_fast",
            [complete_groups as u32, 1, 1],
            &[
                keys,
                w_value,
                w_gate,
                ape,
                norm,
                group_cos,
                group_sin,
                pooled,
                eps.into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_mla(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        self.absorb_q(stream, query, kv_b, rows, heads)?;
        self.absorbed_mla_core_at(
            stream,
            query,
            0,
            old,
            pages,
            chunk,
            groups,
            sinks,
            rows,
            heads,
            past,
            window,
            budget,
            page_stride_rows,
        )?;
        self.project_v_gated(stream, kv_b, gate, output, rows, heads)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_scores_paged(
        &self,
        stream: &Stream<'c>,
        query: KernelArg<'c, '_>,
        head_weights: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        page_ids: KernelArg<'c, '_>,
        fresh: KernelArg<'c, '_>,
        destination: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        stride: i32,
        start: usize,
        count: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_scores_paged_fast",
            [total_groups.div_ceil(16) as u32, count as u32, 1],
            &[
                query,
                head_weights,
                pooled,
                page_ids,
                fresh,
                destination,
                (past as i32).into(),
                (total_groups as i32).into(),
                stride.into(),
                (start as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_scores_paged_meta(
        &self,
        stream: &Stream<'c>,
        query: KernelArg<'c, '_>,
        head_weights: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        page_ids: KernelArg<'c, '_>,
        fresh: KernelArg<'c, '_>,
        destination: KernelArg<'c, '_>,
        past_ptr: KernelArg<'c, '_>,
        rows: usize,
        stride: i32,
        start: usize,
        count: usize,
        max_groups_bucket: usize,
    ) -> Result<(), String> {
        let k = self
            .functions
            .get("hy4_index_scores_paged_meta_fast")
            .ok_or("missing fast-decode kernel hy4_index_scores_paged_meta_fast")?;
        let args = [
            query,
            head_weights,
            pooled,
            page_ids,
            fresh,
            destination,
            past_ptr,
            (rows as i32).into(),
            stride.into(),
            (start as i32).into(),
        ];
        if args.len() != k.args {
            return Err(format!(
                "hy4_index_scores_paged_meta_fast expects {} arguments, got {}",
                k.args,
                args.len()
            ));
        }
        stream
            .launch(
                &k.function,
                LaunchConfig::new(
                    [max_groups_bucket.div_ceil(16) as u32, count as u32, 1],
                    [128, 1, 1],
                    k.shared_bytes,
                ),
                &args,
            )
            .map_err(|e| format!("hy4_index_scores_paged_meta_fast: {e}"))
    }

    pub(super) fn index_select_meta(
        &self,
        stream: &Stream<'c>,
        scores: KernelArg<'c, '_>,
        selected: KernelArg<'c, '_>,
        past_ptr: KernelArg<'c, '_>,
        rows: usize,
        budget: usize,
    ) -> Result<(), String> {
        let k = self
            .functions
            .get("hy4_index_select_meta_fast")
            .ok_or("missing fast-decode kernel hy4_index_select_meta_fast")?;
        let args = [
            scores,
            selected,
            past_ptr,
            (rows as i32).into(),
            (budget as i32).into(),
        ];
        if args.len() != k.args {
            return Err(format!(
                "hy4_index_select_meta_fast expects {} arguments, got {}",
                k.args,
                args.len()
            ));
        }
        stream
            .launch(
                &k.function,
                LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], k.shared_bytes),
                &args,
            )
            .map_err(|e| format!("hy4_index_select_meta_fast: {e}"))
    }

    pub(super) fn index_select(
        &self,
        stream: &Stream<'c>,
        scores: KernelArg<'c, '_>,
        selected: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        budget: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_select_fast",
            [rows as u32, 1, 1],
            &[
                scores,
                selected,
                (past as i32).into(),
                (total_groups as i32).into(),
                (budget as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_index_scores_tc(
        &self,
        stream: &Stream<'c>,
        query: KernelArg<'c, '_>,
        head_weights: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        page_ids: KernelArg<'c, '_>,
        fresh: KernelArg<'c, '_>,
        destination: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        stride: i32,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_prefill_index_scores_tiled_tc",
            [total_groups.div_ceil(64) as u32, rows.div_ceil(8) as u32, 1],
            &[
                query,
                head_weights,
                pooled,
                page_ids,
                fresh,
                destination,
                (past as i32).into(),
                (total_groups as i32).into(),
                stride.into(),
                (start as i32).into(),
                (rows as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_mla_tc(
        &self,
        stream: &Stream<'c>,
        blas: &Blas<'c>,
        blas_ws: &DeviceBuffer<'c, u8>,
        scratch_bf16: &DeviceBuffer<'c, u16>,
        q: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        let half = heads * rows * LATENT;
        if 2 * half > scratch_bf16.len() {
            return Err("prefill_mla_tc scratch overflow".into());
        }
        let q_abs = scratch_bf16.view(0, half).map_err(err)?;
        let q_nope = scratch_bf16.view(half, heads * rows * 192).map_err(err)?;
        let context = scratch_bf16.view(half, half).map_err(err)?;
        let o_hqd = scratch_bf16.view(0, heads * rows * 256).map_err(err)?;
        // Stage 1: [Q, H, 256] -> [H, Q, 192]
        self.launch(
            stream,
            "hy4_qhd_to_hqd_bf16",
            [rows.div_ceil(4) as u32, heads as u32, 1],
            &[
                q.as_arg(),
                q_nope.as_arg(),
                (rows as i32).into(),
                (heads as i32).into(),
                256i32.into(),
                192i32.into(),
            ],
        )?;
        // Stage 2: Q_abs [H, Q, 512] = Q_nope [H, Q, 192] @ W_UK [H, 192, 512]
        blas.gemm_bf16_nn_strided_batched(
            stream,
            blas_ws,
            &q_nope,
            kv_b,
            &q_abs,
            0,
            0,
            0,
            rows as u32,
            LATENT as u32,
            192,
            heads as u32,
            (448 * LATENT) as i64,
            (rows * 192) as i64,
            (rows * LATENT) as i64,
        )
        .map_err(err)?;
        // Stage 3: SM80 TC Absorbed FlashMLA -> context [H, Q, 512]
        // Hybrid dispatch (Wave N13/N14 profile): q1h32_occ2 (2 CTAs/SM, 46 KiB smem) / q1h32
        // eliminates 16-way union bloat on indexed full layers (window == 0), while mh4's BM=16
        // wins on SWA (1.50 vs 1.68 ms).
        if window == 0
            && (self.functions.contains_key("hy4_prefill_mla_absorbed_tc_q1h32_occ2")
                || self.has_prefill_mla_q1h32())
        {
            let sym = if self
                .functions
                .contains_key("hy4_prefill_mla_absorbed_tc_q1h32_occ2")
            {
                "hy4_prefill_mla_absorbed_tc_q1h32_occ2"
            } else {
                "hy4_prefill_mla_absorbed_tc_q1h32"
            };
            self.launch(
                stream,
                sym,
                [rows as u32, heads.div_ceil(32) as u32, 1],
                &[
                    q_abs.as_arg(),
                    q.as_arg(),
                    old,
                    pages,
                    chunk,
                    groups,
                    sinks.as_arg(),
                    context.as_arg(),
                    (rows as i32).into(),
                    (past as i32).into(),
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                    (heads as i32).into(),
                ],
            )?;
        } else if self.has_prefill_mla_mh4() {
            self.prefill_mla_absorbed_tc_mh4(
                stream,
                &q_abs,
                q,
                old,
                pages,
                chunk,
                groups,
                sinks,
                &context,
                rows,
                past,
                window,
                budget,
                page_stride_rows,
                heads,
            )?;
        } else {
            self.launch(
                stream,
                "hy4_prefill_mla_absorbed_tc",
                [rows.div_ceil(16) as u32, heads as u32, 1],
                &[
                    q_abs.as_arg(),
                    q.as_arg(),
                    old,
                    pages,
                    chunk,
                    groups,
                    sinks.as_arg(),
                    context.as_arg(),
                    (rows as i32).into(),
                    (past as i32).into(),
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                ],
            )?;
        }
        // Stage 4: O_hqd [H, Q, 256] = context [H, Q, 512] @ W_UV [H, 256, 512]^T
        blas.gemm_bf16_strided_batched(
            stream,
            blas_ws,
            &context,
            kv_b,
            &o_hqd,
            0,
            192 * LATENT,
            0,
            rows as u32,
            256,
            LATENT as u32,
            heads as u32,
            (448 * LATENT) as i64,
            (rows * LATENT) as i64,
            (rows * 256) as i64,
        )
        .map_err(err)?;
        // Stage 5: [H, Q, 256] -> [Q, H, 256] with fused exact sigmoid(gate)
        self.launch(
            stream,
            "hy4_hqd_to_qhd_gated_bf16",
            [rows.div_ceil(4) as u32, heads as u32, 1],
            &[
                o_hqd.as_arg(),
                gate.as_arg(),
                output.as_arg(),
                (rows as i32).into(),
                (heads as i32).into(),
                256i32.into(),
            ],
        )
    }

    pub(super) fn try_bf16_gemv(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        y: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv || n == 0 || k == 0 || !n.is_multiple_of(4) || !k.is_multiple_of(8) {
            return None;
        }
        let (sym, grid_x) = if self.functions.contains_key("hy4_bf16_gemv_v2_fast") {
            ("hy4_bf16_gemv_v2_fast", n as u32)
        } else {
            ("hy4_bf16_gemv_fast", (n / 4) as u32)
        };
        Some(self.launch(
            stream,
            sym,
            [grid_x, 1, 1],
            &[
                x.as_arg(),
                w.as_arg(),
                y.as_arg(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mla_qa_kva_gemv_m1(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w_qa: &DeviceBuffer<'c, u16>,
        w_kva: &DeviceBuffer<'c, u16>,
        y_qa: &DeviceBuffer<'c, u16>,
        y_kva: &DeviceBuffer<'c, u16>,
        n_qa: usize,
        n_kva: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || self.disable_w16
            || n_qa == 0
            || n_kva == 0
            || k == 0
            || !n_qa.is_multiple_of(4)
            || !n_kva.is_multiple_of(4)
            || !k.is_multiple_of(8)
            || !self.functions.contains_key("hy4_mla_qa_kva_gemv_m1_fast")
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_mla_qa_kva_gemv_m1_fast",
            [(n_qa + n_kva).div_ceil(4) as u32, 1, 1],
            &[
                x.as_arg(),
                w_qa.as_arg(),
                w_kva.as_arg(),
                y_qa.as_arg(),
                y_kva.as_arg(),
                (n_qa as i32).into(),
                (n_kva as i32).into(),
                (k as i32).into(),
            ],
        ))
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn try_bf16_gemm_m8(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        y: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || !(2..=8).contains(&rows)
            || n == 0
            || k == 0
            || !n.is_multiple_of(4)
            || !k.is_multiple_of(8)
            || !self.functions.contains_key("hy4_bf16_gemm_m8_v2_fast")
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_bf16_gemm_m8_v2_fast",
            [(n / 4) as u32, 1, 1],
            &[
                x.as_arg(),
                w.as_arg(),
                y.as_arg(),
                (rows as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_bf16_gemv_f32(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        y: &DeviceBuffer<'c, f32>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || rows == 0
            || rows > 32
            || n == 0
            || k == 0
            || !n.is_multiple_of(4)
            || !k.is_multiple_of(8)
        {
            return None;
        }
        if rows == 1 {
            Some(self.launch(
                stream,
                "hy4_bf16_gemv_f32_fast",
                [(n / 4) as u32, 1, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else if k.is_multiple_of(32) {
            Some(self.launch(
                stream,
                "hy4_bf16_gemm_m8_tc_f32_fast",
                [n.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else if rows <= 8 {
            Some(self.launch(
                stream,
                "hy4_bf16_gemm_m8_f32_fast",
                [(n / 4) as u32, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_engram_project(
        &self,
        stream: &Stream<'c>,
        x: KernelArg<'c, '_>,
        w: &DeviceBuffer<'c, u16>,
        bias: &DeviceBuffer<'c, u16>,
        y: KernelArg<'c, '_>,
        rows: usize,
        n: usize,
        k: usize,
        y_stride: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || rows == 0
            || rows > 8
            || !n.is_multiple_of(4)
            || !k.is_multiple_of(8)
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_bf16_gemv_bias_strided_fast",
            [(n / 4) as u32, rows.div_ceil(8) as u32, 1],
            &[
                x,
                w.as_arg(),
                bias.as_arg(),
                y,
                (rows as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
                (y_stride as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_input_gemv(
        &self,
        stream: &Stream<'c>,
        x: KernelArg<'c, '_>,
        w_pre: &DeviceBuffer<'c, u16>,
        w_sg: &DeviceBuffer<'c, u16>,
        w_su: &DeviceBuffer<'c, u16>,
        w_router: &DeviceBuffer<'c, u16>,
        pre: &DeviceBuffer<'c, u16>,
        sg: &DeviceBuffer<'c, u16>,
        su: &DeviceBuffer<'c, u16>,
        logits: &DeviceBuffer<'c, f32>,
        rows: usize,
    ) -> Result<bool, String> {
        let (kernel, grid, fused_swiglu) = if rows == 1 {
            if self.functions.contains_key("hy4_moe_input_swiglu_gemv_fast") {
                ("hy4_moe_input_swiglu_gemv_fast", [896, 1, 1], true)
            } else {
                ("hy4_moe_input_gemv_fast", [1280, 1, 1], false)
            }
        } else if self
            .functions
            .contains_key("hy4_moe_input_tc_swiglu_v2_fast")
        {
            (
                "hy4_moe_input_tc_swiglu_v2_fast",
                [448, rows.div_ceil(16) as u32, 1],
                true,
            )
        } else if self.functions.contains_key("hy4_moe_input_tc_v2_fast") {
            (
                "hy4_moe_input_tc_v2_fast",
                [640, rows.div_ceil(16) as u32, 1],
                false,
            )
        } else {
            (
                "hy4_moe_input_tc_fast",
                [160, rows.div_ceil(16) as u32, 1],
                false,
            )
        };
        self.launch(
            stream,
            kernel,
            grid,
            &[
                x,
                w_pre.as_arg(),
                w_sg.as_arg(),
                w_su.as_arg(),
                w_router.as_arg(),
                pre.as_arg(),
                sg.as_arg(),
                su.as_arg(),
                logits.as_arg(),
                (rows as i32).into(),
            ],
        )?;
        Ok(fused_swiglu)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_output_add_gemv(
        &self,
        stream: &Stream<'c>,
        routed: &DeviceBuffer<'c, u16>,
        shared: &DeviceBuffer<'c, u16>,
        w_post: &DeviceBuffer<'c, u16>,
        w_sdown: &DeviceBuffer<'c, u16>,
        joined: KernelArg<'c, '_>,
        rows: usize,
    ) -> Result<(), String> {
        let (kernel, grid) = if rows == 1 {
            ("hy4_moe_output_add_gemv_fast", [768, 1, 1])
        } else if self
            .functions
            .contains_key("hy4_moe_output_add_tc_v2_fast")
        {
            (
                "hy4_moe_output_add_tc_v2_fast",
                [384, rows.div_ceil(16) as u32, 1],
            )
        } else {
            (
                "hy4_moe_output_add_tc_fast",
                [96, rows.div_ceil(16) as u32, 1],
            )
        };
        self.launch(
            stream,
            kernel,
            grid,
            &[
                routed.as_arg(),
                shared.as_arg(),
                w_post.as_arg(),
                w_sdown.as_arg(),
                joined,
                (rows as i32).into(),
            ],
        )
    }

    #[allow(dead_code)]
    pub(super) fn has_moe_output_add_reduce_gemv(&self) -> bool {
        self.has_fast_gemv
            && self
                .functions
                .contains_key("hy4_moe_output_add_reduce_gemv_fast")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_output_add_reduce_gemv(
        &self,
        stream: &Stream<'c>,
        out_partial: &DeviceBuffer<'c, f32>,
        weights: &DeviceBuffer<'c, f32>,
        shared: &DeviceBuffer<'c, u16>,
        w_post: &DeviceBuffer<'c, u16>,
        w_sdown: &DeviceBuffer<'c, u16>,
        joined: KernelArg<'c, '_>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_moe_output_add_reduce_gemv_fast",
            [768, rows as u32, 1],
            &[
                out_partial.as_arg(),
                weights.as_arg(),
                shared.as_arg(),
                w_post.as_arg(),
                w_sdown.as_arg(),
                joined,
                (rows as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ihc_pre_rmsnorm_split_stage2(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        next_base: &DeviceBuffer<'c, f32>,
        next_scale: &DeviceBuffer<'c, f32>,
        next_norm_weight: &DeviceBuffer<'c, u16>,
        next_post: &DeviceBuffer<'c, f32>,
        next_hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_ihc_pre_rmsnorm_split_stage2_fast",
            [rows as u32, 1, 1],
            &[
                streams.as_arg(),
                self.partial_den.as_arg(),
                next_base.as_arg(),
                next_scale.as_arg(),
                next_norm_weight.as_arg(),
                next_post.as_arg(),
                next_hidden.as_arg(),
                (rows as i32).into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn try_rmsnorm_ihc_post_pre_rmsnorm(
        &self,
        stream: &Stream<'c>,
        block: &DeviceBuffer<'c, u16>,
        post_norm_weight: &DeviceBuffer<'c, u16>,
        post_in: &DeviceBuffer<'c, f32>,
        streams: &DeviceBuffer<'c, u16>,
        next_weight: &DeviceBuffer<'c, f32>,
        next_base: &DeviceBuffer<'c, f32>,
        next_scale: &DeviceBuffer<'c, f32>,
        next_norm_weight: &DeviceBuffer<'c, u16>,
        next_post: &DeviceBuffer<'c, f32>,
        next_hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows >= 32 {
            return None;
        }
        // Wave N17-A: 2-stage 16-CTA parallel IHC transition for rows <= 8.
        // Reuses self.partial_den (16,384 f32s = 64 KiB >= 8 * 16 * 9 = 1,152 f32s), which is
        // strictly dead outside Attention's MLA split->merge on the same sequential stream.
        if !self.disable_w17_ihc
            && rows <= IHC_SPLIT_MAX_ROWS
            && rows * IHC_SPLIT_PARTIAL_STRIDE <= self.partial_den.len()
            && self
                .functions
                .contains_key("hy4_rmsnorm_ihc_post_pre_split_stage1_fast")
            && self
                .functions
                .contains_key("hy4_ihc_pre_rmsnorm_split_stage2_fast")
        {
            let stage1 = self.launch(
                stream,
                "hy4_rmsnorm_ihc_post_pre_split_stage1_fast",
                [rows as u32, IHC_SPLIT_CTAS as u32, 1],
                &[
                    block.as_arg(),
                    post_norm_weight.as_arg(),
                    post_in.as_arg(),
                    streams.as_arg(),
                    next_weight.as_arg(),
                    self.partial_den.as_arg(),
                    (rows as i32).into(),
                ],
            );
            if let Err(e) = stage1 {
                return Some(Err(e));
            }
            return Some(self.launch_ihc_pre_rmsnorm_split_stage2(
                stream,
                streams,
                next_base,
                next_scale,
                next_norm_weight,
                next_post,
                next_hidden,
                rows,
            ));
        }
        if !self
            .functions
            .contains_key("hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast")
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast",
            [rows as u32, 1, 1],
            &[
                block.as_arg(),
                post_norm_weight.as_arg(),
                post_in.as_arg(),
                streams.as_arg(),
                next_weight.as_arg(),
                next_base.as_arg(),
                next_scale.as_arg(),
                next_norm_weight.as_arg(),
                next_post.as_arg(),
                next_hidden.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn try_ihc_post_pre_rmsnorm(
        &self,
        stream: &Stream<'c>,
        block: &DeviceBuffer<'c, u16>,
        post_in: &DeviceBuffer<'c, f32>,
        streams: &DeviceBuffer<'c, u16>,
        next_weight: &DeviceBuffer<'c, f32>,
        next_base: &DeviceBuffer<'c, f32>,
        next_scale: &DeviceBuffer<'c, f32>,
        next_norm_weight: &DeviceBuffer<'c, u16>,
        next_post: &DeviceBuffer<'c, f32>,
        next_hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows >= 32 {
            return None;
        }
        // Wave N17-A: 2-stage 16-CTA parallel IHC transition for rows <= 8 (reuses self.partial_den).
        if !self.disable_w17_ihc
            && rows <= IHC_SPLIT_MAX_ROWS
            && rows * IHC_SPLIT_PARTIAL_STRIDE <= self.partial_den.len()
            && self
                .functions
                .contains_key("hy4_ihc_post_pre_split_stage1_fast")
            && self
                .functions
                .contains_key("hy4_ihc_pre_rmsnorm_split_stage2_fast")
        {
            let stage1 = self.launch(
                stream,
                "hy4_ihc_post_pre_split_stage1_fast",
                [rows as u32, IHC_SPLIT_CTAS as u32, 1],
                &[
                    block.as_arg(),
                    post_in.as_arg(),
                    streams.as_arg(),
                    next_weight.as_arg(),
                    self.partial_den.as_arg(),
                    (rows as i32).into(),
                ],
            );
            if let Err(e) = stage1 {
                return Some(Err(e));
            }
            return Some(self.launch_ihc_pre_rmsnorm_split_stage2(
                stream,
                streams,
                next_base,
                next_scale,
                next_norm_weight,
                next_post,
                next_hidden,
                rows,
            ));
        }
        if !self
            .functions
            .contains_key("hy4_ihc_post_pre_rmsnorm_fused_fast")
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_post_pre_rmsnorm_fused_fast",
            [rows as u32, 1, 1],
            &[
                block.as_arg(),
                post_in.as_arg(),
                streams.as_arg(),
                next_weight.as_arg(),
                next_base.as_arg(),
                next_scale.as_arg(),
                next_norm_weight.as_arg(),
                next_post.as_arg(),
                next_hidden.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    pub(super) fn try_ihc_post(
        &self,
        stream: &Stream<'c>,
        post: &DeviceBuffer<'c, f32>,
        block: &DeviceBuffer<'c, u16>,
        streams: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv || rows == 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_post_fast",
            [3, rows as u32, 1],
            &[
                post.as_arg(),
                block.as_arg(),
                streams.as_arg(),
                streams.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gate_up_swiglu(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        w_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
    ) -> Result<(), String> {
        // Wave N16 CMP 170HX profile: tc_m1_w48_fast regressed (55.2 us vs W12 tc_m1_fast 45.0 us).
        // Pruned from default dispatch; keep optional entry loaded for pack compatibility.
        let (sym, grid_x) = if self
            .functions
            .contains_key("hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast")
        {
            ("hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast", 24u32)
        } else {
            ("hy4_nvfp4_moe_gate_up_swiglu_fast", 24u32)
        };
        self.launch(
            stream,
            sym,
            [grid_x, pairs as u32, 1],
            &[
                a.as_arg(),
                w_gate.as_arg(),
                s_gate.as_arg(),
                g_gate.as_arg(),
                w_up.as_arg(),
                s_up.as_arg(),
                g_up.as_arg(),
                ids.as_arg(),
                out.as_arg(),
                (pairs as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gemv(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
        top_k: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_gemv_fast",
            [24, pairs as u32, 1],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                ids.as_arg(),
                out.as_arg(),
                (pairs as i32).into(),
                (top_k as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_group_experts(
        &self,
        stream: &Stream<'c>,
        ids: &DeviceBuffer<'c, i32>,
        unique_experts: KernelArg<'c, '_>,
        group_offsets: &DeviceBuffer<'c, i32>,
        group_pairs: KernelArg<'c, '_>,
        num_unique: &DeviceBuffer<'c, i32>,
        pairs: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_group_experts_fast",
            [1, 1, 1],
            &[
                ids.as_arg(),
                unique_experts,
                group_offsets.as_arg(),
                group_pairs,
                num_unique.as_arg(),
                (pairs as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_grouped_gate_up_swiglu(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        w_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        unique_experts: KernelArg<'c, '_>,
        group_offsets: &DeviceBuffer<'c, i32>,
        group_pairs: KernelArg<'c, '_>,
        num_unique: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        max_groups: usize,
    ) -> Result<(), String> {
        let sym = if self
            .functions
            .contains_key("hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast")
        {
            "hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast"
        } else {
            "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast"
        };
        self.launch(
            stream,
            sym,
            [24, max_groups.min(640) as u32, 1],
            &[
                a.as_arg(),
                w_gate.as_arg(),
                s_gate.as_arg(),
                g_gate.as_arg(),
                w_up.as_arg(),
                s_up.as_arg(),
                g_up.as_arg(),
                unique_experts,
                group_offsets.as_arg(),
                group_pairs,
                num_unique.as_arg(),
                out.as_arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_grouped_gemv(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        unique_experts: KernelArg<'c, '_>,
        group_offsets: &DeviceBuffer<'c, i32>,
        group_pairs: KernelArg<'c, '_>,
        num_unique: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        max_groups: usize,
    ) -> Result<(), String> {
        let sym = if self
            .functions
            .contains_key("hy4_nvfp4_moe_grouped_gemv_tc_fast")
        {
            "hy4_nvfp4_moe_grouped_gemv_tc_fast"
        } else {
            "hy4_nvfp4_moe_grouped_gemv_fast"
        };
        self.launch(
            stream,
            sym,
            [24, max_groups.min(640) as u32, 1],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                unique_experts,
                group_offsets.as_arg(),
                group_pairs,
                num_unique.as_arg(),
                out.as_arg(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gate_up_swiglu_sorted(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        w_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        sorted_pairs: KernelArg<'c, '_>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_gate_up_swiglu_sorted_fast",
            [24, pairs as u32, 1],
            &[
                a.as_arg(),
                w_gate.as_arg(),
                s_gate.as_arg(),
                g_gate.as_arg(),
                w_up.as_arg(),
                s_up.as_arg(),
                g_up.as_arg(),
                ids.as_arg(),
                sorted_pairs,
                out.as_arg(),
                (pairs as i32).into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gemv_sorted(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        sorted_pairs: KernelArg<'c, '_>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
        top_k: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_gemv_sorted_fast",
            [24, pairs as u32, 1],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                ids.as_arg(),
                sorted_pairs,
                out.as_arg(),
                (pairs as i32).into(),
                (top_k as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_down_ksplit2(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        weights: &DeviceBuffer<'c, f32>,
        out_f32: &DeviceBuffer<'c, f32>,
        out_bf16: &DeviceBuffer<'c, u16>,
        pairs: usize,
        width: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_down_ksplit2_fast",
            [24, pairs as u32, 2],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                ids.as_arg(),
                weights.as_arg(),
                out_f32.as_arg(),
                (pairs as i32).into(),
            ],
        )?;
        self.launch(
            stream,
            "hy4_nvfp4_f32_to_bf16_zero_fast",
            [width.div_ceil(512) as u32, 1, 1],
            &[out_f32.as_arg(), out_bf16.as_arg(), (width as i32).into()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_mla_absorbed_tc_mh4(
        &self,
        stream: &Stream<'c>,
        q_absorbed: &DeviceBuffer<'c, u16>,
        q_full: &DeviceBuffer<'c, u16>,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        context: &DeviceBuffer<'c, u16>,
        rows: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
        heads: usize,
    ) -> Result<(), String> {
        let sym = if !self.disable_w15_prefill
            && self
                .functions
                .contains_key("hy4_prefill_mla_absorbed_tc_mh4_occ2")
        {
            "hy4_prefill_mla_absorbed_tc_mh4_occ2"
        } else {
            "hy4_prefill_mla_absorbed_tc_mh4"
        };
        self.launch(
            stream,
            sym,
            [rows.div_ceil(16) as u32, heads.div_ceil(4) as u32, 1],
            &[
                q_absorbed.as_arg(),
                q_full.as_arg(),
                old,
                pages,
                chunk,
                groups,
                sinks.as_arg(),
                context.as_arg(),
                (rows as i32).into(),
                (past as i32).into(),
                (window as i32).into(),
                (budget as i32).into(),
                page_stride_rows.into(),
                (heads as i32).into(),
            ],
        )
    }

    #[allow(dead_code)]
    pub(super) fn cache_commit_bf16(
        &self,
        stream: &Stream<'c>,
        src_ptrs: KernelArg<'c, '_>,
        dst_ptrs: KernelArg<'c, '_>,
        byte_lens: KernelArg<'c, '_>,
        num_ops: usize,
    ) -> Result<(), String> {
        if num_ops == 0 {
            return Ok(());
        }
        let kernel = self
            .functions
            .get("hy4_cache_commit_bf16_fast")
            .ok_or("missing fast-decode kernel hy4_cache_commit_bf16_fast")?;
        stream
            .launch(
                &kernel.function,
                LaunchConfig::new([num_ops as u32, 1, 1], [128, 1, 1], kernel.shared_bytes),
                &[src_ptrs, dst_ptrs, byte_lens, (num_ops as i32).into()],
            )
            .map_err(|e| format!("hy4_cache_commit_bf16_fast: {e}"))
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_short_meta_at(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        row_offset: usize,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        rows: usize,
        heads: usize,
        past_ptr: KernelArg<'c, '_>,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        if rows == 0
            || rows > ABSORB_MAX_ROWS
            || row_offset + rows > BATCH_ABSORB_MAX_ROWS
            || heads > MAX_HEADS
        {
            return Err("absorbed MLA short meta shape exceeds fast-decode workspace".into());
        }
        let elem_offset = row_offset * heads * LATENT;
        let absorbed_arg = self.absorbed.as_arg_at(elem_offset).map_err(err)?;
        let context_arg = self.context.as_arg_at(elem_offset).map_err(err)?;
        self.launch(
            stream,
            "hy4_mla_absorbed_short_meta_fast",
            [rows as u32, heads as u32, 1],
            &[
                query.as_arg(),
                absorbed_arg,
                old,
                pages,
                chunk,
                groups,
                sinks.as_arg(),
                context_arg,
                past_ptr,
                (window as i32).into(),
                (budget as i32).into(),
                page_stride_rows.into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_meta_core_at(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        row_offset: usize,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        rows: usize,
        heads: usize,
        past: usize,
        past_ptr: KernelArg<'c, '_>,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        if rows == 0
            || rows > ABSORB_MAX_ROWS
            || row_offset + rows > BATCH_ABSORB_MAX_ROWS
            || heads > MAX_HEADS
        {
            return Err("absorbed MLA meta core shape exceeds fast-decode workspace".into());
        }
        let indexed = window == 0;
        let use_q1h32 = self.has_w15_q1h32_split_meta() && heads.is_multiple_of(32);
        let (use_split, splits) =
            Self::absorbed_mla_splits_for(rows, heads, indexed, past, use_q1h32);
        let elem_offset = row_offset * heads * LATENT;
        let absorbed_arg = self.absorbed.as_arg_at(elem_offset).map_err(err)?;
        let context_arg = self.context.as_arg_at(elem_offset).map_err(err)?;

        if !use_split || splits == 1 {
            if (2..=8).contains(&rows)
                && self
                    .functions
                    .contains_key("hy4_mla_absorbed_mq_short_meta_fast")
            {
                return self.launch(
                    stream,
                    "hy4_mla_absorbed_mq_short_meta_fast",
                    [1, heads as u32, 1],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        sinks.as_arg(),
                        context_arg,
                        past_ptr,
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (rows as i32).into(),
                    ],
                );
            }
            let sym = if rows * heads >= 128
                && self
                    .functions
                    .contains_key("hy4_mla_absorbed_short_warp_meta_fast")
            {
                "hy4_mla_absorbed_short_warp_meta_fast"
            } else {
                "hy4_mla_absorbed_short_meta_fast"
            };
            self.launch(
                stream,
                sym,
                [rows as u32, heads as u32, 1],
                &[
                    query.as_arg(),
                    absorbed_arg,
                    old,
                    pages,
                    chunk,
                    groups,
                    sinks.as_arg(),
                    context_arg,
                    past_ptr,
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                ],
            )
        } else {
            if use_q1h32 {
                self.launch(
                    stream,
                    "hy4_mla_absorbed_q1h32_split_meta_fast",
                    [rows as u32, (heads / 32) as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        past_ptr,
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (heads as i32).into(),
                    ],
                )?;
            } else if (2..=8).contains(&rows)
                && self
                    .functions
                    .contains_key("hy4_mla_absorbed_mq_split_meta_fast")
            {
                self.launch(
                    stream,
                    "hy4_mla_absorbed_mq_split_meta_fast",
                    [1, heads as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        past_ptr,
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                        (rows as i32).into(),
                    ],
                )?;
            } else {
                let split_sym = if self
                    .functions
                    .contains_key("hy4_mla_absorbed_paged_split_warp_meta_fast")
                {
                    "hy4_mla_absorbed_paged_split_warp_meta_fast"
                } else {
                    "hy4_mla_absorbed_paged_split_meta_fast"
                };
                self.launch(
                    stream,
                    split_sym,
                    [rows as u32, heads as u32, splits as u32],
                    &[
                        query.as_arg(),
                        absorbed_arg,
                        old,
                        pages,
                        chunk,
                        groups,
                        self.partial_out.as_arg(),
                        self.partial_max.as_arg(),
                        self.partial_den.as_arg(),
                        past_ptr,
                        (window as i32).into(),
                        (budget as i32).into(),
                        page_stride_rows.into(),
                    ],
                )?;
            }
            self.launch(
                stream,
                "hy4_mla_absorbed_split_merge",
                [rows as u32, heads as u32, 1],
                &[
                    self.partial_out.as_arg(),
                    self.partial_max.as_arg(),
                    self.partial_den.as_arg(),
                    sinks.as_arg(),
                    context_arg,
                    (splits as i32).into(),
                ],
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn index_pool_indirect_fast(
        &self,
        stream: &Stream<'c>,
        keys_ptr_slot: KernelArg<'c, '_>,
        w_value: KernelArg<'c, '_>,
        w_gate: KernelArg<'c, '_>,
        ape: KernelArg<'c, '_>,
        norm: KernelArg<'c, '_>,
        group_cos: KernelArg<'c, '_>,
        group_sin: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        complete_groups: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_pool_indirect_fast",
            [complete_groups as u32, 1, 1],
            &[
                keys_ptr_slot,
                w_value,
                w_gate,
                ape,
                norm,
                group_cos,
                group_sin,
                pooled,
                eps.into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn batch_rope_prepare_kv(
        &self,
        stream: &Stream<'c>,
        q: &DeviceBuffer<'c, u16>,
        raw_kv: &DeviceBuffer<'c, u16>,
        kv_norm: &DeviceBuffer<'c, u16>,
        inv_freq: KernelArg<'c, '_>,
        chunk_ptrs: KernelArg<'c, '_>,
        pos_arr: KernelArg<'c, '_>,
        row_off_arr: KernelArg<'c, '_>,
        row_cnt_arr: KernelArg<'c, '_>,
        max_rows_per_slot: usize,
        heads: usize,
        q_dim: usize,
        eps: f32,
        batch_slots: usize,
    ) -> Result<(), String> {
        if max_rows_per_slot == 0 || batch_slots == 0 || heads == 0 || heads > MAX_HEADS {
            return Err("batch_rope_prepare_kv shape is invalid".into());
        }
        let k = self
            .functions
            .get("hy4_batch_rope_prepare_kv_fast")
            .ok_or("missing fast-decode kernel hy4_batch_rope_prepare_kv_fast")?;
        let args = [
            q.as_arg(),
            raw_kv.as_arg(),
            kv_norm.as_arg(),
            inv_freq,
            chunk_ptrs,
            pos_arr,
            row_off_arr,
            row_cnt_arr,
            (heads as i32).into(),
            (q_dim as i32).into(),
            eps.into(),
            (batch_slots as i32).into(),
        ];
        if args.len() != k.args {
            return Err(format!(
                "hy4_batch_rope_prepare_kv_fast expects {} arguments, got {}",
                k.args,
                args.len()
            ));
        }
        stream
            .launch(
                &k.function,
                LaunchConfig::new(
                    [
                        max_rows_per_slot as u32,
                        (heads + 1) as u32,
                        batch_slots as u32,
                    ],
                    [128, 1, 1],
                    k.shared_bytes,
                ),
                &args,
            )
            .map_err(|e| format!("hy4_batch_rope_prepare_kv_fast: {e}"))
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_short_batch(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_ptrs: KernelArg<'c, '_>,
        page_ptrs: KernelArg<'c, '_>,
        chunk_ptrs: KernelArg<'c, '_>,
        group_ptrs: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        past_arr: KernelArg<'c, '_>,
        row_off_arr: KernelArg<'c, '_>,
        row_cnt_arr: KernelArg<'c, '_>,
        max_rows_per_slot: usize,
        heads: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
        batch_slots: usize,
    ) -> Result<(), String> {
        if max_rows_per_slot == 0 || batch_slots == 0 || heads == 0 || heads > MAX_HEADS {
            return Err("absorbed MLA short batch shape is invalid".into());
        }
        let sym = if self
            .functions
            .contains_key("hy4_mla_absorbed_short_batch_warp_fast")
        {
            "hy4_mla_absorbed_short_batch_warp_fast"
        } else {
            "hy4_mla_absorbed_short_batch_fast"
        };
        self.launch(
            stream,
            sym,
            [max_rows_per_slot as u32, heads as u32, batch_slots as u32],
            &[
                query.as_arg(),
                self.absorbed.as_arg(),
                kv_ptrs,
                page_ptrs,
                chunk_ptrs,
                group_ptrs,
                sinks.as_arg(),
                self.context.as_arg(),
                past_arr,
                row_off_arr,
                row_cnt_arr,
                (window as i32).into(),
                (budget as i32).into(),
                page_stride_rows.into(),
                (batch_slots as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_q1h32_batch_split_meta(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_ptrs: KernelArg<'c, '_>,
        page_ptrs: KernelArg<'c, '_>,
        chunk_ptrs: KernelArg<'c, '_>,
        group_ptrs: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        past_arr: KernelArg<'c, '_>,
        row_off_arr: KernelArg<'c, '_>,
        row_cnt_arr: KernelArg<'c, '_>,
        total_rows: usize,
        heads: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
        batch_slots: usize,
    ) -> Result<(), String> {
        let splits = Self::q1h32_batch_splits(total_rows, heads)
            .ok_or_else(|| "absorbed MLA q1h32 batch shape is invalid".to_string())?;
        if batch_slots == 0 {
            return Err("absorbed MLA q1h32 batch_slots must be positive".into());
        }
        self.launch(
            stream,
            "hy4_mla_absorbed_q1h32_batch_split_meta_fast",
            [total_rows as u32, (heads / 32) as u32, splits as u32],
            &[
                query.as_arg(),
                self.absorbed.as_arg(),
                kv_ptrs,
                page_ptrs,
                chunk_ptrs,
                group_ptrs,
                self.partial_out.as_arg(),
                self.partial_max.as_arg(),
                self.partial_den.as_arg(),
                past_arr,
                row_off_arr,
                row_cnt_arr,
                (window as i32).into(),
                (budget as i32).into(),
                page_stride_rows.into(),
                (heads as i32).into(),
                (batch_slots as i32).into(),
            ],
        )?;
        self.launch(
            stream,
            "hy4_mla_absorbed_split_merge",
            [total_rows as u32, heads as u32, 1],
            &[
                self.partial_out.as_arg(),
                self.partial_max.as_arg(),
                self.partial_den.as_arg(),
                sinks.as_arg(),
                self.context.as_arg(),
                (splits as i32).into(),
            ],
        )
    }

    #[allow(dead_code)]
    pub(super) fn text_frequencies_meta(
        &self,
        stream: &Stream<'c>,
        inv_freq: KernelArg<'c, '_>,
        cosine: KernelArg<'c, '_>,
        sine: KernelArg<'c, '_>,
        pos_ptr: KernelArg<'c, '_>,
        rows: usize,
        step: i32,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_text_frequencies_meta_fast",
            [rows as u32, 1, 1],
            &[inv_freq, cosine, sine, pos_ptr, step.into()],
        )
    }

    #[allow(dead_code)]
    pub(super) fn apply_rope_fast(
        &self,
        stream: &Stream<'c>,
        input: KernelArg<'c, '_>,
        cosine: KernelArg<'c, '_>,
        sine: KernelArg<'c, '_>,
        output: KernelArg<'c, '_>,
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_apply_rope_fast",
            [rows as u32, heads as u32, 1],
            &[input, cosine, sine, output, (dim as i32).into()],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn mla_prepare_kv_fast(
        &self,
        stream: &Stream<'c>,
        raw: KernelArg<'c, '_>,
        norm: KernelArg<'c, '_>,
        cosine: KernelArg<'c, '_>,
        sine: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        rows: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_mla_prepare_kv_fast",
            [rows as u32, 1, 1],
            &[raw, norm, cosine, sine, chunk, eps.into()],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_down_ksplit2_det_only(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out_partial: &DeviceBuffer<'c, f32>,
        pairs: usize,
    ) -> Result<(), String> {
        let down_sym = if !self.disable_w16
            && self
                .functions
                .contains_key("hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast")
        {
            "hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast"
        } else if self
            .functions
            .contains_key("hy4_nvfp4_moe_down_ksplit2_det_tc_fast")
        {
            "hy4_nvfp4_moe_down_ksplit2_det_tc_fast"
        } else {
            "hy4_nvfp4_moe_down_ksplit2_det_fast"
        };
        self.launch(
            stream,
            down_sym,
            [24, pairs as u32, 2],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                ids.as_arg(),
                out_partial.as_arg(),
                (pairs as i32).into(),
            ],
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_down_ksplit2_det(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out_partial: &DeviceBuffer<'c, f32>,
        weights: &DeviceBuffer<'c, f32>,
        out_bf16: &DeviceBuffer<'c, u16>,
        pairs: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.nvfp4_moe_down_ksplit2_det_only(
            stream,
            a,
            w,
            scales,
            global_scale,
            ids,
            out_partial,
            pairs,
        )?;
        let reduce = self
            .functions
            .get("hy4_nvfp4_down_ksplit2_reduce_fast")
            .ok_or("missing fast-decode kernel hy4_nvfp4_down_ksplit2_reduce_fast")?;
        stream
            .launch(
                &reduce.function,
                LaunchConfig::new(
                    [(rows * 1536).div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    reduce.shared_bytes,
                ),
                &[
                    out_partial.as_arg(),
                    weights.as_arg(),
                    out_bf16.as_arg(),
                    (rows as i32).into(),
                ],
            )
            .map_err(|e| format!("hy4_nvfp4_down_ksplit2_reduce_fast: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn argmax_f32(
        &self,
        stream: &Stream<'c>,
        logits: &DeviceBuffer<'c, f32>,
        partial_val: &DeviceBuffer<'c, f32>,
        partial_idx: &DeviceBuffer<'c, i32>,
        partial_finite: &DeviceBuffer<'c, i32>,
        out_ids: &DeviceBuffer<'c, i32>,
        out_finite: &DeviceBuffer<'c, i32>,
        rows: usize,
        vocab: usize,
        tiles: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_argmax_f32_stage1",
            [tiles as u32, rows as u32, 1],
            &[
                logits.as_arg(),
                partial_val.as_arg(),
                partial_idx.as_arg(),
                partial_finite.as_arg(),
                (rows as i32).into(),
                (vocab as i32).into(),
                (tiles as i32).into(),
            ],
        )?;
        self.launch(
            stream,
            "hy4_argmax_f32_stage2",
            [rows as u32, 1, 1],
            &[
                partial_val.as_arg(),
                partial_idx.as_arg(),
                partial_finite.as_arg(),
                out_ids.as_arg(),
                out_finite.as_arg(),
                (rows as i32).into(),
                (tiles as i32).into(),
            ],
        )
    }
}

#[cfg(test)]
mod optional_kernel_tests {
    use super::*;
    use crate::cuda::ffi::mock::{self, Operation};
    use serde_json::json;
    use sha2::{Digest, Sha256};

    fn write_pack(
        root: &Path,
        pack: &str,
        required: &[(&str, &str)],
        optional: &[(&str, &str, u32, u32)],
    ) {
        let dir = root.join(pack);
        std::fs::create_dir_all(&dir).unwrap();
        let cubin_name = format!("{pack}.cubin");
        let bytes = format!("mock-cubin-{pack}").into_bytes();
        std::fs::write(dir.join(&cubin_name), &bytes).unwrap();
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let parse_args = |sig: &str| {
            sig.split_ascii_whitespace()
                .map(|f| {
                    let (n, t) = f.split_once(':').unwrap();
                    json!({ "name": n, "type": t })
                })
                .collect::<Vec<_>>()
        };
        let mut kernels = Vec::new();
        for &(name, sig) in required {
            kernels.push(json!({
                "name": name,
                "entry_symbol": name,
                "cubin": cubin_name,
                "sha256": digest,
                "grid": "(M,B,N)",
                "num_warps": 4,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "arguments": parse_args(sig),
            }));
        }
        for &(name, sig, warps, smem) in optional {
            kernels.push(json!({
                "name": name,
                "entry_symbol": name,
                "cubin": cubin_name,
                "sha256": digest,
                "grid": "(M,B,N)",
                "num_warps": warps,
                "shared_memory_bytes": smem,
                "hidden_arguments": [],
                "arguments": parse_args(sig),
            }));
        }
        let manifest = json!({
            "format": "sm80-cuda-kernels/v1",
            "target": { "backend": "cuda", "architecture": 80, "warp_size": 32 },
            "kernels": kernels,
        });
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn optional_n9_kernels_load_gracefully_when_absent_and_dispatch_when_present() {
        let base = std::env::temp_dir().join(format!(
            "hy4_fast_decode_n9_test_{}",
            std::process::id()
        ));
        let old_root = base.join("old");
        let new_root = base.join("new");
        let _ = std::fs::remove_dir_all(&base);

        // Older pack set: none of the new N9 optional kernels are present.
        write_pack(&old_root, "fast_fp8_ihc", FP8_IHC_ENTRIES, &[]);
        write_pack(&old_root, "fast_mla", MLA_ENTRIES, &[]);
        write_pack(&old_root, "fast_moe", MOE_ENTRIES, &[]);
        write_pack(&old_root, "fast_prefill", PREFILL_ENTRIES, &[]);
        write_pack(&old_root, "fast_nvfp4_gemv", NVFP4_GEMV_ENTRIES, &[]);

        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let old_fd = FastDecode::load(&ctx, &old_root, 8).unwrap();
        assert!(!old_fd.has_prefill_mla_mh4());
        assert!(!old_fd.has_marlin_m32_n128());
        assert!(!old_fd.has_marlin_m32_gate_up_swiglu());
        assert!(!old_fd.has_cache_commit_fast());
        assert!(!old_fd.has_absorbed_short_meta());
        assert!(!old_fd.has_absorbed_paged_split_meta());
        assert!(!old_fd.has_index_pool_indirect());
        assert!(!old_fd.has_batch_rope_prepare_kv());
        assert!(!old_fd.has_absorbed_short_batch());
        assert!(!old_fd.has_index_select_meta());
        assert!(!old_fd.has_index_scores_paged_meta());
        assert!(old_fd.has_grouped_nvfp4());
        assert!(!old_fd.has_fp8_gemv_m1_v2());
        assert!(!old_fd.has_down_ksplit2_det());

        let x = ctx.allocate::<u16>(3072).unwrap();
        let codes = ctx.allocate::<u8>(1024 * 3072).unwrap();
        let scales = ctx.allocate::<f32>(8 * 24).unwrap();
        let out = ctx.allocate::<u16>(1024).unwrap();
        mock::clear_launches();
        old_fd
            .fp8_gemv_m1(&stream, &x, &codes, &scales, &out, 1024, 3072)
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_fp8_gemv_m1_fast");
        assert_eq!(l[0].grid, [256, 1, 1]);

        // Newer pack set: includes all N9-A and N9-B optional kernels.
        write_pack(
            &new_root,
            "fast_fp8_ihc",
            FP8_IHC_ENTRIES,
            &[(
                "hy4_fp8_gemv_m1_v2_fast",
                FP8_IHC_OPTIONAL_ENTRIES[0].1,
                4,
                0,
            )],
        );
        write_pack(
            &new_root,
            "fast_mla",
            MLA_ENTRIES,
            &MLA_OPTIONAL_ENTRIES
                .iter()
                .filter(|&&(n, _)| !n.contains("q1h32_"))
                .map(|&(n, s)| (n, s, 4, 0))
                .collect::<Vec<_>>(),
        );
        write_pack(
            &new_root,
            "fast_moe",
            MOE_ENTRIES,
            &[
                ("hy4_marlin_m32_n128_s3", MARLIN_ABI, 4, 32768),
                (
                    "hy4_marlin_m32_n256_gate_up_swiglu_s3",
                    MARLIN_GATE_UP_SWIGLU_ABI,
                    4,
                    40960,
                ),
            ],
        );
        write_pack(
            &new_root,
            "fast_prefill",
            PREFILL_ENTRIES,
            &[(
                "hy4_prefill_mla_absorbed_tc_mh4",
                PREFILL_OPTIONAL_ENTRIES[0].1,
                16,
                96_512,
            )],
        );
        write_pack(
            &new_root,
            "fast_nvfp4_gemv",
            NVFP4_GEMV_ENTRIES,
            &[
                (
                    "hy4_nvfp4_moe_down_ksplit2_det_fast",
                    "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out_partial:*fp32 pairs:i32",
                    4,
                    0,
                ),
                (
                    "hy4_nvfp4_down_ksplit2_reduce_fast",
                    "out_partial:*fp32 weights:*fp32 out_bf16:*bf16 rows:i32",
                    8,
                    0,
                ),
            ],
        );

        mock::clear_calls();
        let new_fd = FastDecode::load(&ctx, &new_root, 8).unwrap();
        assert!(new_fd.has_prefill_mla_mh4());
        assert!(new_fd.has_marlin_m32_n128());
        assert!(new_fd.has_marlin_m32_gate_up_swiglu());
        assert!(new_fd.has_cache_commit_fast());
        assert!(new_fd.has_absorbed_short_meta());
        assert!(new_fd.has_absorbed_paged_split_meta());
        assert!(new_fd.has_index_pool_indirect());
        assert!(new_fd.has_batch_rope_prepare_kv());
        assert!(new_fd.has_absorbed_short_batch());
        assert!(new_fd.has_index_select_meta());
        assert!(new_fd.has_index_scores_paged_meta());
        assert!(new_fd.has_grouped_nvfp4());
        assert!(new_fd.has_fp8_gemv_m1_v2());
        assert!(new_fd.has_down_ksplit2_det());
        assert!(mock::calls().contains(&Operation::FunctionSetAttribute));

        // fp8_gemv_m1 dispatches to v2 automatically with grid=[cdiv(n,2),1,1], block=[128,1,1].
        mock::clear_launches();
        new_fd
            .fp8_gemv_m1(&stream, &x, &codes, &scales, &out, 1024, 3072)
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_fp8_gemv_m1_v2_fast");
        assert_eq!(l[0].grid, [512, 1, 1]);
        assert_eq!(l[0].block, [128, 1, 1]);

        // cache_commit_bf16 launches grid=[num_ops,1,1], block=[128,1,1].
        let u64_buf = ctx.allocate::<u64>(16).unwrap();
        let i32_buf = ctx.allocate::<i32>(16).unwrap();
        mock::clear_launches();
        new_fd
            .cache_commit_bf16(
                &stream,
                u64_buf.as_arg(),
                u64_buf.as_arg(),
                i32_buf.as_arg(),
                7,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_cache_commit_bf16_fast");
        assert_eq!(l[0].grid, [7, 1, 1]);
        assert_eq!(l[0].block, [128, 1, 1]);

        // nvfp4_moe_down_ksplit2_det launches det ([24,pairs,2], [128,1,1]) + reduce ([cdiv(rows*1536,256),1,1], [256,1,1]).
        let f32_buf = ctx.allocate::<f32>(32).unwrap();
        let u8_buf = ctx.allocate::<u8>(32).unwrap();
        mock::clear_launches();
        new_fd
            .nvfp4_moe_down_ksplit2_det(
                &stream, &x, &u8_buf, &u8_buf, &f32_buf, &i32_buf, &f32_buf, &f32_buf, &out, 16, 2,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_nvfp4_moe_down_ksplit2_det_fast");
        assert_eq!(l[0].grid, [24, 16, 2]);
        assert_eq!(l[0].block, [128, 1, 1]);
        assert_eq!(l[1].name, "hy4_nvfp4_down_ksplit2_reduce_fast");
        assert_eq!(l[1].grid, [(2 * 1536usize).div_ceil(256) as u32, 1, 1]);
        assert_eq!(l[1].block, [256, 1, 1]);

        // absorbed_mla_meta_core_at chooses short_meta_fast for vis <= 256 and
        // paged_split_meta_fast + split_merge for vis > 256.
        mock::clear_launches();
        new_fd
            .absorbed_mla_meta_core_at(
                &stream,
                &x,
                0,
                x.as_arg(),
                i32_buf.as_arg(),
                x.as_arg(),
                i32_buf.as_arg(),
                &f32_buf,
                1,
                32,
                40,
                i32_buf.as_arg(),
                0,
                512,
                64,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_mla_absorbed_short_meta_fast");
        assert_eq!(l[0].grid, [1, 32, 1]);

        mock::clear_launches();
        new_fd
            .absorbed_mla_meta_core_at(
                &stream,
                &x,
                0,
                x.as_arg(),
                i32_buf.as_arg(),
                x.as_arg(),
                i32_buf.as_arg(),
                &f32_buf,
                1,
                32,
                2048,
                i32_buf.as_arg(),
                0,
                512,
                64,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_mla_absorbed_paged_split_warp_meta_fast");
        assert_eq!(l[0].grid, [1, 32, 8]);
        assert_eq!(l[1].name, "hy4_mla_absorbed_split_merge");
        assert_eq!(l[1].grid, [1, 32, 1]);

        // index_pool_indirect_fast launches grid=[complete_groups, 1, 1].
        mock::clear_launches();
        new_fd
            .index_pool_indirect_fast(
                &stream,
                u64_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                x.as_arg(),
                3,
                1e-5,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_index_pool_indirect_fast");
        assert_eq!(l[0].grid, [3, 1, 1]);

        // batch_rope_prepare_kv launches grid=[max_rows_per_slot, heads+1, batch_slots], block=[128,1,1].
        mock::clear_launches();
        new_fd
            .batch_rope_prepare_kv(
                &stream,
                &x,
                &x,
                &x,
                f32_buf.as_arg(),
                u64_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                6,
                32,
                256,
                1e-5,
                4,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_batch_rope_prepare_kv_fast");
        assert_eq!(l[0].grid, [6, 33, 4]);
        assert_eq!(l[0].block, [128, 1, 1]);

        // marlin_moe_m32_gate_up_swiglu launches grid=[sms*2, 1, 1].
        mock::clear_launches();
        new_fd
            .marlin_moe_m32_gate_up_swiglu(
                &stream,
                &x,
                &u8_buf,
                &u8_buf,
                &f32_buf,
                &u8_buf,
                &u8_buf,
                &f32_buf,
                &out,
                &i32_buf,
                &i32_buf,
                &i32_buf,
                64,
                1536,
                1536,
                16,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_marlin_m32_n256_gate_up_swiglu_s3");
        assert_eq!(l[0].grid, [new_fd.sms * 3, 1, 1]);

        // index_select_meta launches grid=[rows, 1, 1], block=[128, 1, 1].
        mock::clear_launches();
        new_fd
            .index_select_meta(
                &stream,
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                6,
                512,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_index_select_meta_fast");
        assert_eq!(l[0].grid, [6, 1, 1]);
        assert_eq!(l[0].block, [128, 1, 1]);

        // index_scores_paged_meta launches grid=[bucket.div_ceil(16), count, 1], block=[128, 1, 1].
        mock::clear_launches();
        new_fd
            .index_scores_paged_meta(
                &stream,
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                i32_buf.as_arg(),
                x.as_arg(),
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                6,
                16,
                0,
                6,
                4096,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_index_scores_paged_meta_fast");
        assert_eq!(l[0].grid, [256, 6, 1]);
        assert_eq!(l[0].block, [128, 1, 1]);

        // nvfp4_moe_grouped_gate_up_swiglu and nvfp4_moe_grouped_gemv launch grid=[24, max_groups.min(512), 1].
        mock::clear_launches();
        new_fd
            .nvfp4_moe_grouped_gate_up_swiglu(
                &stream,
                &x,
                &u8_buf,
                &u8_buf,
                &f32_buf,
                &u8_buf,
                &u8_buf,
                &f32_buf,
                i32_buf.as_arg(),
                &i32_buf,
                i32_buf.as_arg(),
                &i32_buf,
                &out,
                256,
            )
            .unwrap();
        new_fd
            .nvfp4_moe_grouped_gemv(
                &stream,
                &x,
                &u8_buf,
                &u8_buf,
                &f32_buf,
                i32_buf.as_arg(),
                &i32_buf,
                i32_buf.as_arg(),
                &i32_buf,
                &out,
                256,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast");
        assert_eq!(l[0].grid, [24, 256, 1]);
        assert_eq!(l[1].name, "hy4_nvfp4_moe_grouped_gemv_fast");
        assert_eq!(l[1].grid, [24, 256, 1]);

        // ABSORB_MAX_ROWS == 32 supports 25-token and 32-token warm prefix tails cleanly.
        assert_eq!(ABSORB_MAX_ROWS, 32);
        mock::clear_launches();
        new_fd
            .absorbed_mla_core_at(
                &stream,
                &x,
                0,
                x.as_arg(),
                i32_buf.as_arg(),
                x.as_arg(),
                i32_buf.as_arg(),
                &f32_buf,
                25,
                32,
                14_000,
                0,
                512,
                64,
            )
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].name, "hy4_mla_absorbed_short_warp");
        assert_eq!(l[0].grid, [25, 32, 1]);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn index_groups_bucket_covers_all_power_of_two_tiers() {
        for (input, expected) in [
            (0, 512),
            (1, 512),
            (512, 512),
            (513, 1024),
            (1024, 1024),
            (1025, 2048),
            (2048, 2048),
            (3500, 4096),
            (4096, 4096),
            (4097, 8192),
            (12_500, 16_384),
            (16_385, 32_768),
            (61_750, 65_536),
            (65_537, 131_072),
            (247_000, 262_144),
            (262_144, 262_144),
            (300_000, 262_144),
        ] {
            let b = index_groups_bucket(input);
            assert_eq!(b, expected, "total_groups={input}");
            assert!(b.is_power_of_two());
            assert!(b >= 512 && b <= 262_144);
            let log2_off = b.trailing_zeros() - 9;
            assert!(log2_off < 16, "4-bit encoding overflow for bucket {b}");
        }
    }

    #[test]
    fn optional_w15_kernels_dispatch_and_respect_disable_toggles() {
        let base = std::env::temp_dir().join(format!(
            "hy4_fast_decode_w15_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        write_pack(
            &base,
            "fast_fp8_ihc",
            FP8_IHC_ENTRIES,
            &FP8_IHC_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| {
                    (
                        n,
                        s,
                        if n == "hy4_ihc_pre_rmsnorm_split_stage2_fast" {
                            8
                        } else {
                            4
                        },
                        0,
                    )
                })
                .collect::<Vec<_>>(),
        );
        write_pack(
            &base,
            "fast_mla",
            MLA_ENTRIES,
            &MLA_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| (n, s, 4, 0))
                .collect::<Vec<_>>(),
        );
        write_pack(
            &base,
            "fast_moe",
            MOE_ENTRIES,
            &MOE_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| (n, s, if n == "hy4_align_m_blocks_v2" { 32 } else { 8 }, 0))
                .collect::<Vec<_>>(),
        );
        write_pack(
            &base,
            "fast_prefill",
            PREFILL_ENTRIES,
            &PREFILL_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| (n, s, 8, 46_080))
                .collect::<Vec<_>>(),
        );
        write_pack(
            &base,
            "fast_gemv",
            GEMV_ENTRIES,
            &GEMV_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| {
                    (
                        n,
                        s,
                        if n == "hy4_router_top16_v2_fast" { 8 } else { 4 },
                        0,
                    )
                })
                .collect::<Vec<_>>(),
        );
        write_pack(
            &base,
            "fast_nvfp4_gemv",
            NVFP4_GEMV_ENTRIES,
            &NVFP4_GEMV_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| (n, s, 4, 0))
                .collect::<Vec<_>>(),
        );

        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let mut fd = FastDecode::load(&ctx, &base, 8).unwrap();
        fd.disable_w15_mla = false;
        fd.disable_w15_fp8 = false;
        fd.disable_w15_prefill = false;
        fd.disable_w16 = false;

        assert!(fd.has_w15_q1h32_split());
        assert!(fd.has_w15_q1h32_split_meta());
        assert!(fd.has_w15_q1h32_batch_split_meta());
        assert!(fd.has_prefill_mla_mh4());
        assert!(fd.has_marlin_m64());

        let x = ctx.allocate::<u16>(3072).unwrap();
        let u8_buf = ctx.allocate::<u8>(64).unwrap();
        let f32_buf = ctx.allocate::<f32>(64).unwrap();
        let i32_buf = ctx.allocate::<i32>(64).unwrap();
        let u64_buf = ctx.allocate::<u64>(64).unwrap();
        let out = ctx.allocate::<u16>(3072).unwrap();

        // 1. N15-A: q1h32_split (M=1, H=64, SWA -> splits=16, grid=[1,2,16]) + split_merge.
        mock::clear_launches();
        fd.absorbed_mla_core_at(
            &stream,
            &x,
            0,
            x.as_arg(),
            i32_buf.as_arg(),
            x.as_arg(),
            i32_buf.as_arg(),
            &f32_buf,
            1,
            64,
            256,
            2048,
            512,
            64,
        )
        .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_mla_absorbed_q1h32_split_fast");
        assert_eq!(l[0].grid, [1, 2, 16]);
        assert_eq!(l[1].name, "hy4_mla_absorbed_split_merge");
        assert_eq!(l[1].grid, [1, 64, 1]);

        // 2. N15-A: q1h32_split_meta (M=6, H=64, vis>=512 -> splits=8, grid=[6,2,8]).
        mock::clear_launches();
        fd.absorbed_mla_meta_core_at(
            &stream,
            &x,
            0,
            x.as_arg(),
            i32_buf.as_arg(),
            x.as_arg(),
            i32_buf.as_arg(),
            &f32_buf,
            6,
            64,
            1024,
            i32_buf.as_arg(),
            2048,
            512,
            64,
        )
        .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_mla_absorbed_q1h32_split_meta_fast");
        assert_eq!(l[0].grid, [6, 2, 8]);
        assert_eq!(l[1].name, "hy4_mla_absorbed_split_merge");
        assert_eq!(l[1].grid, [6, 64, 1]);

        // 3. N15-A: q1h32_batch_split_meta (total_rows=16, H=64 -> splits=4, grid=[16,2,4]).
        mock::clear_launches();
        fd.absorbed_mla_q1h32_batch_split_meta(
            &stream,
            &x,
            u64_buf.as_arg(),
            u64_buf.as_arg(),
            u64_buf.as_arg(),
            u64_buf.as_arg(),
            &f32_buf,
            i32_buf.as_arg(),
            i32_buf.as_arg(),
            i32_buf.as_arg(),
            16,
            64,
            2048,
            512,
            64,
            16,
        )
        .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_mla_absorbed_q1h32_batch_split_meta_fast");
        assert_eq!(l[0].grid, [16, 2, 4]);
        assert_eq!(l[1].name, "hy4_mla_absorbed_split_merge");
        assert_eq!(l[1].grid, [16, 64, 1]);

        // 4. Pruned W15 regressions + W16 M=1 FP8/NVFP4/GEMV/router dispatch.
        mock::clear_launches();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 1, 3072, 3072)
            .unwrap()
            .unwrap();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 1, 8192, 3072)
            .unwrap()
            .unwrap();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 1, 16384, 3072)
            .unwrap()
            .unwrap();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 6, 3072, 3072)
            .unwrap()
            .unwrap();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 6, 8192, 3072)
            .unwrap()
            .unwrap();
        fd.nvfp4_moe_gate_up_swiglu(
            &stream, &x, &u8_buf, &u8_buf, &f32_buf, &u8_buf, &u8_buf, &f32_buf, &i32_buf, &out, 16,
        )
        .unwrap();
        fd.nvfp4_moe_down_ksplit2_det_only(
            &stream, &x, &u8_buf, &u8_buf, &f32_buf, &i32_buf, &f32_buf, 16,
        )
        .unwrap();
        fd.try_mla_qa_kva_gemv_m1(&stream, &x, &x, &x, &out, &out, 1024, 576, 3072)
            .unwrap()
            .unwrap();
        fd.try_router_top16(&stream, &f32_buf, &f32_buf, &i32_buf, &f32_buf, 1)
            .unwrap()
            .unwrap();
        let l = mock::launches();
        assert_eq!(l[0].name, "hy4_fp8_gemv_m1_v2_fast");
        assert_eq!(l[1].name, "hy4_fp8_gemv_m1_v4_fast");
        assert_eq!(l[2].name, "hy4_fp8_gemv_m1_v3_fast");
        // sk_v3 pruned -> sk4_fast on N<8192, K>=2048; v3 kept on N>=8192.
        assert_eq!(l[3].name, "hy4_fp8_gemm_m8_tc_sk4_fast");
        assert_eq!(l[4].name, "hy4_fp8_gemm_m8_tc_v3_fast");
        // W17-B pruned W16 tc_m1_w48_fast regression (55.2 vs 45.0 us) -> W12 tc_m1_fast [24, pairs, 1];
        // W16 det_tc_1wave_fast winner kept with [24, pairs, 2].
        assert_eq!(l[5].name, "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast");
        assert_eq!(l[5].grid, [24, 16, 1]);
        assert_eq!(l[6].name, "hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast");
        assert_eq!(l[6].grid, [24, 16, 2]);
        // W16 fused MLA qa+kva GEMV (grid=[(1024+576)/4, 1, 1] = [400, 1, 1], block=[128,1,1]).
        assert_eq!(l[7].name, "hy4_mla_qa_kva_gemv_m1_fast");
        assert_eq!(l[7].grid, [400, 1, 1]);
        assert_eq!(l[7].block, [128, 1, 1]);
        // W16 router top16 v2 (grid=[1,1,1], block=[256,1,1] from manifest).
        assert_eq!(l[8].name, "hy4_router_top16_v2_fast");
        assert_eq!(l[8].grid, [1, 1, 1]);
        assert_eq!(l[8].block, [256, 1, 1]);

        // 5. N15-C: align_m_blocks_v2, mh4_occ2, marlin_m64_n256_dp_s4.
        mock::clear_launches();
        fd.align_m_blocks(&stream, &i32_buf, &i32_buf, &i32_buf, &i32_buf, 128, 32)
            .unwrap();
        fd.prefill_mla_absorbed_tc_mh4(
            &stream,
            &x,
            &x,
            x.as_arg(),
            i32_buf.as_arg(),
            x.as_arg(),
            i32_buf.as_arg(),
            &f32_buf,
            &out,
            64,
            0,
            2048,
            512,
            64,
            64,
        )
        .unwrap();
        let l = mock::launches();
        assert_eq!(l[0].name, "hy4_align_m_blocks_v2");
        assert_eq!(l[0].block, [1024, 1, 1]);
        assert_eq!(l[1].name, "hy4_prefill_mla_absorbed_tc_mh4_occ2");

        // 6. Disable toggles cleanly fall back to W12/W14b symbols (never pruned W15 v2_fast!).
        fd.disable_w15_mla = true;
        fd.disable_w15_fp8 = true;
        fd.disable_w15_prefill = true;
        fd.disable_w16 = true;
        assert!(!fd.has_w15_q1h32_split());
        assert!(!fd.has_w15_q1h32_split_meta());
        assert!(!fd.has_w15_q1h32_batch_split_meta());
        assert!(
            fd.try_mla_qa_kva_gemv_m1(&stream, &x, &x, &x, &out, &out, 1024, 576, 3072)
                .is_none()
        );
        mock::clear_launches();
        fd.try_fp8_linear(&stream, &x, &u8_buf, &f32_buf, &out, 1, 8192, 3072)
            .unwrap()
            .unwrap();
        fd.nvfp4_moe_gate_up_swiglu(
            &stream, &x, &u8_buf, &u8_buf, &f32_buf, &u8_buf, &u8_buf, &f32_buf, &i32_buf, &out, 16,
        )
        .unwrap();
        fd.nvfp4_moe_down_ksplit2_det_only(
            &stream, &x, &u8_buf, &u8_buf, &f32_buf, &i32_buf, &f32_buf, 16,
        )
        .unwrap();
        fd.try_router_top16(&stream, &f32_buf, &f32_buf, &i32_buf, &f32_buf, 1)
            .unwrap()
            .unwrap();
        fd.align_m_blocks(&stream, &i32_buf, &i32_buf, &i32_buf, &i32_buf, 128, 32)
            .unwrap();
        let l = mock::launches();
        assert_eq!(l[0].name, "hy4_fp8_gemv_m1_v3_fast");
        assert_eq!(l[1].name, "hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast");
        assert_eq!(l[1].grid, [24, 16, 1]);
        assert_eq!(l[2].name, "hy4_nvfp4_moe_down_ksplit2_det_tc_fast");
        assert_eq!(l[2].grid, [24, 16, 2]);
        assert_eq!(l[3].name, "hy4_router_top16_fast");
        assert_eq!(l[3].block, [128, 1, 1]);
        assert_eq!(l[4].name, "hy4_align_m_blocks");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn optional_w17_ihc_split_dispatches_and_falls_back() {
        let base = std::env::temp_dir().join(format!(
            "hy4_fast_decode_w17_ihc_test_{}",
            std::process::id()
        ));
        let full_root = base.join("full");
        let fused_only_root = base.join("fused_only");
        let legacy_root = base.join("legacy");
        let _ = std::fs::remove_dir_all(&base);

        write_pack(
            &full_root,
            "fast_fp8_ihc",
            FP8_IHC_ENTRIES,
            &FP8_IHC_OPTIONAL_ENTRIES
                .iter()
                .map(|&(n, s)| {
                    (
                        n,
                        s,
                        if n == "hy4_ihc_pre_rmsnorm_split_stage2_fast" {
                            8
                        } else {
                            4
                        },
                        0,
                    )
                })
                .collect::<Vec<_>>(),
        );
        write_pack(&full_root, "fast_mla", MLA_ENTRIES, &[]);

        write_pack(
            &fused_only_root,
            "fast_fp8_ihc",
            FP8_IHC_ENTRIES,
            &FP8_IHC_OPTIONAL_ENTRIES
                .iter()
                .filter(|&&(n, _)| !n.contains("_split_stage"))
                .map(|&(n, s)| (n, s, 4, 0))
                .collect::<Vec<_>>(),
        );
        write_pack(&fused_only_root, "fast_mla", MLA_ENTRIES, &[]);

        write_pack(&legacy_root, "fast_fp8_ihc", FP8_IHC_ENTRIES, &[]);
        write_pack(&legacy_root, "fast_mla", MLA_ENTRIES, &[]);

        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let mut fd = FastDecode::load(&ctx, &full_root, 8).unwrap();
        fd.disable_w17_ihc = false;

        let bf16 = ctx.allocate::<u16>(3072).unwrap();
        let f32_buf = ctx.allocate::<f32>(64).unwrap();

        // 1. rows <= 6 dispatches 2-stage 16-CTA parallel split kernels for both entrypoints.
        for rows in [1usize, 6] {
            mock::clear_launches();
            fd.try_rmsnorm_ihc_post_pre_rmsnorm(
                &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                &f32_buf, &bf16, rows,
            )
            .unwrap()
            .unwrap();
            let l = mock::launches();
            assert_eq!(l.len(), 2);
            assert_eq!(l[0].name, "hy4_rmsnorm_ihc_post_pre_split_stage1_fast");
            assert_eq!(l[0].grid, [rows as u32, 16, 1]);
            assert_eq!(l[0].block, [128, 1, 1]);
            assert_eq!(l[1].name, "hy4_ihc_pre_rmsnorm_split_stage2_fast");
            assert_eq!(l[1].grid, [rows as u32, 1, 1]);
            assert_eq!(l[1].block, [256, 1, 1]);

            mock::clear_launches();
            fd.try_ihc_post_pre_rmsnorm(
                &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16, &f32_buf,
                &bf16, rows,
            )
            .unwrap()
            .unwrap();
            let l = mock::launches();
            assert_eq!(l.len(), 2);
            assert_eq!(l[0].name, "hy4_ihc_post_pre_split_stage1_fast");
            assert_eq!(l[0].grid, [rows as u32, 16, 1]);
            assert_eq!(l[0].block, [128, 1, 1]);
            assert_eq!(l[1].name, "hy4_ihc_pre_rmsnorm_split_stage2_fast");
            assert_eq!(l[1].grid, [rows as u32, 1, 1]);
            assert_eq!(l[1].block, [256, 1, 1]);
        }

        // 2. rows in 7..32 falls back to single-CTA fused kernels (M=8 keeps 1-CTA fused).
        for rows in [8usize, 16] {
            mock::clear_launches();
            fd.try_rmsnorm_ihc_post_pre_rmsnorm(
                &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                &f32_buf, &bf16, rows,
            )
            .unwrap()
            .unwrap();
            fd.try_ihc_post_pre_rmsnorm(
                &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16, &f32_buf,
                &bf16, rows,
            )
            .unwrap()
            .unwrap();
            let l = mock::launches();
            assert_eq!(l.len(), 2);
            assert_eq!(l[0].name, "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast");
            assert_eq!(l[0].grid, [rows as u32, 1, 1]);
            assert_eq!(l[1].name, "hy4_ihc_post_pre_rmsnorm_fused_fast");
            assert_eq!(l[1].grid, [rows as u32, 1, 1]);
        }

        // 3. Out-of-range rows return None.
        for rows in [0usize, 32] {
            assert!(
                fd.try_rmsnorm_ihc_post_pre_rmsnorm(
                    &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                    &f32_buf, &bf16, rows,
                )
                .is_none()
            );
            assert!(
                fd.try_ihc_post_pre_rmsnorm(
                    &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                    &f32_buf, &bf16, rows,
                )
                .is_none()
            );
        }

        // 4. disable_w17_ihc = true falls back cleanly to single-CTA fused for rows <= 8.
        fd.disable_w17_ihc = true;
        mock::clear_launches();
        fd.try_rmsnorm_ihc_post_pre_rmsnorm(
            &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16, &f32_buf,
            &bf16, 1,
        )
        .unwrap()
        .unwrap();
        fd.try_ihc_post_pre_rmsnorm(
            &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16, &f32_buf, &bf16,
            8,
        )
        .unwrap()
        .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast");
        assert_eq!(l[0].grid, [1, 1, 1]);
        assert_eq!(l[1].name, "hy4_ihc_post_pre_rmsnorm_fused_fast");
        assert_eq!(l[1].grid, [8, 1, 1]);

        // 5. Pack without W17 split symbols falls back to single-CTA fused; legacy pack returns None.
        let mut fused_fd = FastDecode::load(&ctx, &fused_only_root, 8).unwrap();
        fused_fd.disable_w17_ihc = false;
        mock::clear_launches();
        fused_fd
            .try_rmsnorm_ihc_post_pre_rmsnorm(
                &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                &f32_buf, &bf16, 1,
            )
            .unwrap()
            .unwrap();
        fused_fd
            .try_ihc_post_pre_rmsnorm(
                &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16, &f32_buf,
                &bf16, 6,
            )
            .unwrap()
            .unwrap();
        let l = mock::launches();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].name, "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast");
        assert_eq!(l[0].grid, [1, 1, 1]);
        assert_eq!(l[1].name, "hy4_ihc_post_pre_rmsnorm_fused_fast");
        assert_eq!(l[1].grid, [6, 1, 1]);

        let legacy_fd = FastDecode::load(&ctx, &legacy_root, 8).unwrap();
        assert!(
            legacy_fd
                .try_rmsnorm_ihc_post_pre_rmsnorm(
                    &stream, &bf16, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                    &f32_buf, &bf16, 1,
                )
                .is_none()
        );
        assert!(
            legacy_fd
                .try_ihc_post_pre_rmsnorm(
                    &stream, &bf16, &f32_buf, &bf16, &f32_buf, &f32_buf, &f32_buf, &bf16,
                    &f32_buf, &bf16, 1,
                )
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
