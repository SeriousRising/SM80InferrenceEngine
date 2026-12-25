//! Loaded SM80 CUDA kernel module handles for `Muse-Glimmer-1.5-30B-NVFP4`
//! (Text + DFlash-2 + 50L ViT-G/14 Perception Encoder).

use std::path::Path;

use crate::cuda::{Context, Function, Module};

pub const OPS_CUBIN: &str = "muse_ops.cubin";
pub const VISION_CUBIN: &str = "muse_vision.cubin";
pub const MARLIN_CUBIN: &str = "muse_marlin_nvfp4.cubin";

pub struct MuseKernels<'ctx> {
    _ops_mod: Module<'ctx>,
    _vis_mod: Module<'ctx>,
    _marlin_mod: Module<'ctx>,

    // Text + NVFP4 + Attention + DFlash-2 (27 kernels)
    pub nvfp4_embed_lookup: Function<'ctx>,
    pub gemma_rmsnorm: Function<'ctx>,
    pub plain_rmsnorm: Function<'ctx>,
    pub post_norm_residual_add: Function<'ctx>,
    pub post_norm_res_pre_norm: Function<'ctx>,
    pub qk_norm_rope_kv_write: Function<'ctx>,
    pub gqa_gated_decode_split: Function<'ctx>,
    pub gqa_gated_decode_merge: Function<'ctx>,
    pub gqa_gated_decode_tc: Function<'ctx>,
    pub gqa_gated_prefill: Function<'ctx>,
    pub nvfp4_dequant_bf16_2d: Function<'ctx>,
    pub nvfp4_gemv_bf16: Function<'ctx>,
    pub nvfp4_lm_head_argmax_m1: Function<'ctx>,
    pub argmax_reduce_592: Function<'ctx>,
    pub bf16_logits_softcap_and_argmax: Function<'ctx>,
    pub bf16_logits_softcap_top16: Function<'ctx>,
    pub swiglu_bf16: Function<'ctx>,
    pub concat_5_taps: Function<'ctx>,
    pub scatter_vision: Function<'ctx>,
    pub dflash_grouped_conv: Function<'ctx>,
    pub dflash_qk_norm_rope_kv_ctx: Function<'ctx>,
    pub dflash_qk_norm_rope_blk: Function<'ctx>,
    pub dflash_bidir_attn: Function<'ctx>,
    pub dflash_bidir_attn_tc: Function<'ctx>,
    pub dflash_cand_scores: Function<'ctx>,
    pub dflash_cand_walk_greedy: Function<'ctx>,
    pub add_bf16: Function<'ctx>,
    pub bf16_logits_softcap_top16_s1: Function<'ctx>,
    pub bf16_logits_softcap_top16_s2: Function<'ctx>,
    pub dflash_conv_finish_res_rmsnorm: Function<'ctx>,
    pub concat_5_taps_dyn: Function<'ctx>,
    pub dflash_kv_ctx_fused_dyn: Function<'ctx>,
    pub dflash_bidir_attn_tc_split: Function<'ctx>,
    pub dflash_bidir_attn_merge: Function<'ctx>,
    pub gqa_gated_decode_tc_v2: Function<'ctx>,
    pub gqa_gated_decode_merge_v2: Function<'ctx>,
    pub gqa_gated_prefill_v2: Function<'ctx>,
    pub gqa_gated_decode_tc_v3_m1: Function<'ctx>,
    pub gqa_gated_decode_tc_v3_m16: Function<'ctx>,
    pub gqa_gated_decode_merge_v3: Function<'ctx>,
    pub bf16_logits_softcap_top64_s1: Function<'ctx>,
    pub bf16_logits_softcap_top64_s2: Function<'ctx>,
    pub precompute_rope_cos_sin: Function<'ctx>,
    pub qk_norm_rope_kv_write_tbl: Function<'ctx>,
    pub qk_norm_rope_kv_write_tbl_v2: Function<'ctx>,
    pub dflash_cand_walk_sampled: Function<'ctx>,
    pub bf16_logits_argmax_s1: Function<'ctx>,
    pub bf16_logits_argmax_s2: Function<'ctx>,
    pub puli_hadamard512_mul_d_bf16: Function<'ctx>,
    pub puli_embed_lookup_bf16: Function<'ctx>,
    pub puli_repack_ternary_and_dequant_bf16: Function<'ctx>,
    pub puli_dequant_quad_bf16: Function<'ctx>,
    pub puli_ternary_gemv_bf16: Function<'ctx>,
    pub puli_quad_gemv_bf16: Function<'ctx>,

    // 50L ViT-G/14 Perception Encoder (14 kernels)
    pub vit_add_pos_emb_ij: Function<'ctx>,
    pub vit_layernorm_bf16: Function<'ctx>,
    pub vit_permute_gather: Function<'ctx>,
    pub vit_rope_2d_neox: Function<'ctx>,
    pub vit_attn_bf16: Function<'ctx>,
    pub mxfp8_dequant_bf16_2d: Function<'ctx>,
    pub vit_bias_gelu_exact: Function<'ctx>,
    pub vit_bias_add_residual: Function<'ctx>,
    pub vit_add_bias: Function<'ctx>,
    pub vit_pixel_shuffle_channel_major: Function<'ctx>,
    pub vit_attn_tc_bf16: Function<'ctx>,
    pub vit_qkv_bias_rope_2d_neox: Function<'ctx>,
    pub vit_bias_gelu_exact_vec: Function<'ctx>,
    pub vit_bias_res_layernorm_bf16: Function<'ctx>,

    // Dense Zero-Lock / Lock-Free L2 Split-K NVFP4 Marlin (21 kernels)
    pub dense_nvfp4_n256_m8_sk1: Function<'ctx>,
    pub dense_nvfp4_n256_m16_sk1: Function<'ctx>,
    pub dense_nvfp4_n256_m8_sk2_swiglu: Function<'ctx>,
    pub dense_nvfp4_n256_m16_sk2_swiglu: Function<'ctx>,
    pub dense_nvfp4_n256_m8_sk8: Function<'ctx>,
    pub dense_nvfp4_n256_m16_sk8: Function<'ctx>,
    pub dense_nvfp4_n64_m8_sk1: Function<'ctx>,
    pub dense_nvfp4_n64_m16_sk1: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m8_sk1_swiglu: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m16_sk1_swiglu: Function<'ctx>,
    pub dense_nvfp4_n64_t32_m8_sk1: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m8_part: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m16_part: Function<'ctx>,
    pub dense_nvfp4_n64_t32_m8_part: Function<'ctx>,
    pub dense_nvfp4_n64_t32_m16_sk1: Function<'ctx>,
    pub dense_nvfp4_n64_t32_m16_part: Function<'ctx>,
    pub dense_reduce_splitk_swiglu_bf16: Function<'ctx>,
    pub dense_reduce_splitk_qk_norm_rope_kv_write: Function<'ctx>,
    pub dense_reduce_splitk_qk_norm_rope_kv_write_tbl: Function<'ctx>,
    pub dense_reduce_splitk_bf16: Function<'ctx>,
    pub dense_reduce_splitk_post_norm_res_pre_norm: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m1_s5_sk1_swiglu: Function<'ctx>,
    pub dense_nvfp4_n64_k128_m1_streamk: Function<'ctx>,
    pub dense_reduce_sk1_post_norm_res_pre_norm_t1024: Function<'ctx>,
    pub dense_reduce_splitk_post_norm_res_pre_norm_t1024: Function<'ctx>,
}

impl<'ctx> MuseKernels<'ctx> {
    pub fn load(ctx: &'ctx Context, dir: &Path) -> Result<Self, String> {
        let ops_path = dir.join(OPS_CUBIN);
        let vis_path = dir.join(VISION_CUBIN);
        let marlin_path = dir.join(MARLIN_CUBIN);
        let ops_bytes = std::fs::read(&ops_path)
            .map_err(|e| format!("failed to read {}: {e}", ops_path.display()))?;
        let vis_bytes = std::fs::read(&vis_path)
            .map_err(|e| format!("failed to read {}: {e}", vis_path.display()))?;
        let marlin_bytes = std::fs::read(&marlin_path)
            .map_err(|e| format!("failed to read {}: {e}", marlin_path.display()))?;

        let ops_mod = ctx
            .load_module(&ops_bytes)
            .map_err(|e| format!("cuModuleLoadData {}: {e}", ops_path.display()))?;
        let vis_mod = ctx
            .load_module(&vis_bytes)
            .map_err(|e| format!("cuModuleLoadData {}: {e}", vis_path.display()))?;
        let marlin_mod = ctx
            .load_module(&marlin_bytes)
            .map_err(|e| format!("cuModuleLoadData {}: {e}", marlin_path.display()))?;

        let gf = |m: &Module<'ctx>, name: &str| -> Result<Function<'ctx>, String> {
            m.get_function(name)
                .map_err(|e| format!("missing kernel `{name}`: {e}"))
        };

        Ok(Self {
            nvfp4_embed_lookup: gf(&ops_mod, "mg_nvfp4_embed_lookup")?,
            gemma_rmsnorm: gf(&ops_mod, "mg_gemma_rmsnorm")?,
            plain_rmsnorm: gf(&ops_mod, "mg_plain_rmsnorm")?,
            post_norm_residual_add: gf(&ops_mod, "mg_post_norm_residual_add")?,
            post_norm_res_pre_norm: gf(&ops_mod, "mg_post_norm_res_pre_norm")?,
            qk_norm_rope_kv_write: gf(&ops_mod, "mg_qk_norm_rope_kv_write")?,
            gqa_gated_decode_split: gf(&ops_mod, "mg_gqa_gated_decode_split")?,
            gqa_gated_decode_merge: gf(&ops_mod, "mg_gqa_gated_decode_merge")?,
            gqa_gated_decode_tc: gf(&ops_mod, "mg_gqa_gated_decode_tc")?,
            gqa_gated_prefill: gf(&ops_mod, "mg_gqa_gated_prefill")?,
            nvfp4_dequant_bf16_2d: gf(&ops_mod, "mg_nvfp4_dequant_bf16_2d")?,
            nvfp4_gemv_bf16: gf(&ops_mod, "mg_nvfp4_gemv_bf16")?,
            nvfp4_lm_head_argmax_m1: gf(&ops_mod, "mg_nvfp4_lm_head_argmax_m1")?,
            argmax_reduce_592: gf(&ops_mod, "mg_argmax_reduce_592")?,
            bf16_logits_softcap_and_argmax: gf(&ops_mod, "mg_bf16_logits_softcap_and_argmax")?,
            bf16_logits_softcap_top16: gf(&ops_mod, "mg_bf16_logits_softcap_top16")?,
            swiglu_bf16: gf(&ops_mod, "mg_swiglu_bf16")?,
            concat_5_taps: gf(&ops_mod, "mg_concat_5_taps")?,
            scatter_vision: gf(&ops_mod, "mg_scatter_vision")?,
            dflash_grouped_conv: gf(&ops_mod, "mg_dflash_grouped_conv")?,
            dflash_qk_norm_rope_kv_ctx: gf(&ops_mod, "mg_dflash_qk_norm_rope_kv_ctx")?,
            dflash_qk_norm_rope_blk: gf(&ops_mod, "mg_dflash_qk_norm_rope_blk")?,
            dflash_bidir_attn: gf(&ops_mod, "mg_dflash_bidir_attn")?,
            dflash_bidir_attn_tc: gf(&ops_mod, "mg_dflash_bidir_attn_tc")?,
            dflash_cand_scores: gf(&ops_mod, "mg_dflash_cand_scores")?,
            dflash_cand_walk_greedy: gf(&ops_mod, "mg_dflash_cand_walk_greedy")?,
            add_bf16: gf(&ops_mod, "mg_add_bf16")?,
            bf16_logits_softcap_top16_s1: gf(&ops_mod, "mg_bf16_logits_softcap_top16_s1")?,
            bf16_logits_softcap_top16_s2: gf(&ops_mod, "mg_bf16_logits_softcap_top16_s2")?,
            dflash_conv_finish_res_rmsnorm: gf(&ops_mod, "mg_dflash_conv_finish_res_rmsnorm")?,
            concat_5_taps_dyn: gf(&ops_mod, "mg_concat_5_taps_dyn")?,
            dflash_kv_ctx_fused_dyn: gf(&ops_mod, "mg_dflash_kv_ctx_fused_dyn")?,
            dflash_bidir_attn_tc_split: gf(&ops_mod, "mg_dflash_bidir_attn_tc_split")?,
            dflash_bidir_attn_merge: gf(&ops_mod, "mg_dflash_bidir_attn_merge")?,
            gqa_gated_decode_tc_v2: gf(&ops_mod, "mg_gqa_gated_decode_tc_v2")?,
            gqa_gated_decode_merge_v2: gf(&ops_mod, "mg_gqa_gated_decode_merge_v2")?,
            gqa_gated_prefill_v2: gf(&ops_mod, "mg_gqa_gated_prefill_v2")?,
            gqa_gated_decode_tc_v3_m1: gf(&ops_mod, "mg_gqa_gated_decode_tc_v3_m1")?,
            gqa_gated_decode_tc_v3_m16: gf(&ops_mod, "mg_gqa_gated_decode_tc_v3_m16")?,
            gqa_gated_decode_merge_v3: gf(&ops_mod, "mg_gqa_gated_decode_merge_v3")?,
            bf16_logits_softcap_top64_s1: gf(&ops_mod, "mg_bf16_logits_softcap_top64_s1")?,
            bf16_logits_softcap_top64_s2: gf(&ops_mod, "mg_bf16_logits_softcap_top64_s2")?,
            precompute_rope_cos_sin: gf(&ops_mod, "mg_precompute_rope_cos_sin")?,
            qk_norm_rope_kv_write_tbl: gf(&ops_mod, "mg_qk_norm_rope_kv_write_tbl")?,
            qk_norm_rope_kv_write_tbl_v2: gf(&ops_mod, "mg_qk_norm_rope_kv_write_tbl_v2")?,
            dflash_cand_walk_sampled: gf(&ops_mod, "mg_dflash_cand_walk_sampled")?,
            bf16_logits_argmax_s1: gf(&ops_mod, "mg_bf16_logits_argmax_s1")?,
            bf16_logits_argmax_s2: gf(&ops_mod, "mg_bf16_logits_argmax_s2")?,
            puli_hadamard512_mul_d_bf16: gf(&ops_mod, "mg_puli_hadamard512_mul_d_bf16")?,
            puli_embed_lookup_bf16: gf(&ops_mod, "mg_puli_embed_lookup_bf16")?,
            puli_repack_ternary_and_dequant_bf16: gf(&ops_mod, "mg_puli_repack_ternary_and_dequant_bf16")?,
            puli_dequant_quad_bf16: gf(&ops_mod, "mg_puli_dequant_quad_bf16")?,
            puli_ternary_gemv_bf16: gf(&ops_mod, "mg_puli_ternary_gemv_bf16")?,
            puli_quad_gemv_bf16: gf(&ops_mod, "mg_puli_quad_gemv_bf16")?,

            vit_add_pos_emb_ij: gf(&vis_mod, "mg_vit_add_pos_emb_ij")?,
            vit_layernorm_bf16: gf(&vis_mod, "mg_vit_layernorm_bf16")?,
            vit_permute_gather: gf(&vis_mod, "mg_vit_permute_gather")?,
            vit_rope_2d_neox: gf(&vis_mod, "mg_vit_rope_2d_neox")?,
            vit_attn_bf16: gf(&vis_mod, "mg_vit_attn_bf16")?,
            mxfp8_dequant_bf16_2d: gf(&vis_mod, "mg_mxfp8_dequant_bf16_2d")?,
            vit_bias_gelu_exact: gf(&vis_mod, "mg_vit_bias_gelu_exact")?,
            vit_bias_add_residual: gf(&vis_mod, "mg_vit_bias_add_residual")?,
            vit_add_bias: gf(&vis_mod, "mg_vit_add_bias")?,
            vit_pixel_shuffle_channel_major: gf(&vis_mod, "mg_vit_pixel_shuffle_channel_major")?,
            vit_attn_tc_bf16: gf(&vis_mod, "mg_vit_attn_tc_bf16")?,
            vit_qkv_bias_rope_2d_neox: gf(&vis_mod, "mg_vit_qkv_bias_rope_2d_neox")?,
            vit_bias_gelu_exact_vec: gf(&vis_mod, "mg_vit_bias_gelu_exact_vec")?,
            vit_bias_res_layernorm_bf16: gf(&vis_mod, "mg_vit_bias_res_layernorm_bf16")?,

            dense_nvfp4_n256_m8_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n256_m8_sk1")?,
            dense_nvfp4_n256_m16_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n256_m16_sk1")?,
            dense_nvfp4_n256_m8_sk2_swiglu: gf(&marlin_mod, "mg_dense_nvfp4_n256_m8_sk2_swiglu")?,
            dense_nvfp4_n256_m16_sk2_swiglu: gf(&marlin_mod, "mg_dense_nvfp4_n256_m16_sk2_swiglu")?,
            dense_nvfp4_n256_m8_sk8: gf(&marlin_mod, "mg_dense_nvfp4_n256_m8_sk8")?,
            dense_nvfp4_n256_m16_sk8: gf(&marlin_mod, "mg_dense_nvfp4_n256_m16_sk8")?,
            dense_nvfp4_n64_m8_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n64_m8_sk1")?,
            dense_nvfp4_n64_m16_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n64_m16_sk1")?,
            dense_nvfp4_n64_k128_m8_sk1_swiglu: gf(&marlin_mod, "mg_dense_nvfp4_n64_k128_m8_sk1_swiglu")?,
            dense_nvfp4_n64_k128_m16_sk1_swiglu: gf(&marlin_mod, "mg_dense_nvfp4_n64_k128_m16_sk1_swiglu")?,
            dense_nvfp4_n64_t32_m8_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n64_t32_m8_sk1")?,
            dense_nvfp4_n64_k128_m8_part: gf(&marlin_mod, "mg_dense_nvfp4_n64_k128_m8_part")?,
            dense_nvfp4_n64_k128_m16_part: gf(&marlin_mod, "mg_dense_nvfp4_n64_k128_m16_part")?,
            dense_nvfp4_n64_t32_m8_part: gf(&marlin_mod, "mg_dense_nvfp4_n64_t32_m8_part")?,
            dense_nvfp4_n64_t32_m16_sk1: gf(&marlin_mod, "mg_dense_nvfp4_n64_t32_m16_sk1")?,
            dense_nvfp4_n64_t32_m16_part: gf(&marlin_mod, "mg_dense_nvfp4_n64_t32_m16_part")?,
            dense_reduce_splitk_swiglu_bf16: gf(&marlin_mod, "mg_dense_reduce_splitk_swiglu_bf16")?,
            dense_reduce_splitk_qk_norm_rope_kv_write: gf(
                &marlin_mod,
                "mg_dense_reduce_splitk_qk_norm_rope_kv_write",
            )?,
            dense_reduce_splitk_qk_norm_rope_kv_write_tbl: gf(
                &marlin_mod,
                "mg_dense_reduce_splitk_qk_norm_rope_kv_write_tbl",
            )?,
            dense_reduce_splitk_bf16: gf(&marlin_mod, "mg_dense_reduce_splitk_bf16")?,
            dense_reduce_splitk_post_norm_res_pre_norm: gf(
                &marlin_mod,
                "mg_dense_reduce_splitk_post_norm_res_pre_norm",
            )?,
            dense_nvfp4_n64_k128_m1_s5_sk1_swiglu: gf(
                &marlin_mod,
                "mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu",
            )?,
            dense_nvfp4_n64_k128_m1_streamk: gf(
                &marlin_mod,
                "mg_dense_nvfp4_n64_k128_m1_streamk",
            )?,
            dense_reduce_sk1_post_norm_res_pre_norm_t1024: gf(
                &marlin_mod,
                "mg_dense_reduce_sk1_post_norm_res_pre_norm_t1024",
            )?,
            dense_reduce_splitk_post_norm_res_pre_norm_t1024: gf(
                &marlin_mod,
                "mg_dense_reduce_splitk_post_norm_res_pre_norm_t1024",
            )?,

            _ops_mod: ops_mod,
            _vis_mod: vis_mod,
            _marlin_mod: marlin_mod,
        })
    }
}
