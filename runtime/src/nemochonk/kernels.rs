//! CUDA module loader for the 85 native SM80 NemoChonk kernels
//! (`nemochonk_ops.cubin`, `nemochonk_mxfp4.cubin`, `nemochonk_vision.cubin`).

use std::path::Path;

use crate::cuda::{Context, Function, Module};

pub struct NemoChonkKernels<'ctx> {
    _ops_mod: Module<'ctx>,
    _mxfp4_mod: Module<'ctx>,
    _vis_mod: Module<'ctx>,

    // Core ops (69)
    pub init_wide_residual_bf16: Function<'ctx>,
    pub scatter_vision_bf16: Function<'ctx>,
    pub embed_lookup_bf16: Function<'ctx>,
    pub wide_read_norm_bf16: Function<'ctx>,
    pub wide_read_dual_norm_bf16: Function<'ctx>,
    pub wide_write_bf16: Function<'ctx>,
    pub wide_write_read_norm_bf16: Function<'ctx>,
    pub wide_write_read_dual_norm_bf16: Function<'ctx>,
    pub rmsnorm_bf16: Function<'ctx>,
    pub layernorm_bf16: Function<'ctx>,
    pub clamped_relu2_bf16: Function<'ctx>,
    pub add_bf16: Function<'ctx>,
    pub concat_2_bf16: Function<'ctx>,
    pub bf16_gemv_bf16: Function<'ctx>,
    pub bf16_gemv_f32: Function<'ctx>,
    pub bf16_gemv_gate_down: Function<'ctx>,
    pub argmax_split_bf16: Function<'ctx>,
    pub argmax_split_f32: Function<'ctx>,
    pub argmax_merge_f32: Function<'ctx>,
    pub gdp_conv1d_silu: Function<'ctx>,
    pub gdp_conv1d_qkv_silu: Function<'ctx>,
    pub gdp_recurrent: Function<'ctx>,
    pub gdp_o_norm_gate: Function<'ctx>,
    pub dsa_write_fp8_kv_and_idx: Function<'ctx>,
    pub dsa_write_bf16_kv_and_idx: Function<'ctx>,
    pub dsa_indexer_score: Function<'ctx>,
    pub dsa_indexer_topk: Function<'ctx>,
    pub dsa_mqa_splitkv: Function<'ctx>,
    pub dsa_mqa_merge: Function<'ctx>,
    pub dsa_mqa_tc_prefill: Function<'ctx>,
    pub sigmoid_bias_topk: Function<'ctx>,
    pub quantize_bf16_to_w8_rowmajor: Function<'ctx>,
    pub w8a16_gemv_bf16_m1: Function<'ctx>,
    pub w8a16_gemv_bf16_m1_2row: Function<'ctx>,
    pub w8a16_gemv_bf16_m2: Function<'ctx>,
    pub w8a16_gemv_bf16_m3: Function<'ctx>,
    pub w8a16_gemv_bf16_m4: Function<'ctx>,
    pub w8_dequant_bf16: Function<'ctx>,
    pub gdp_wy_prep: Function<'ctx>,
    pub gdp_conv1d_wy_prep_fused: Function<'ctx>,
    pub gdp_wy_scan: Function<'ctx>,
    pub gdp_wy_scan_96: Function<'ctx>,
    pub gdp_wy_scan_cpasync: Function<'ctx>,
    pub gdp_wy_scan_cpasync_96: Function<'ctx>,
    pub dsa_indexer_score_tc: Function<'ctx>,
    pub gdp_conv1d_qkv_silu_prefill: Function<'ctx>,
    pub gdp_conv1d_qkv_commit_state: Function<'ctx>,
    pub gdp_step_fused_m1: Function<'ctx>,
    pub w8a16_gemv_h2_m1: Function<'ctx>,
    pub w8a16_gemv_h2_m1_2row: Function<'ctx>,
    pub w8a16_qkvg_bf16_db_h2_m1: Function<'ctx>,
    pub wide_write_read_norm_h2_m1: Function<'ctx>,
    pub wide_write_read_dual_norm_h2_m1: Function<'ctx>,
    pub dsa_qkv_idx_fused_m1: Function<'ctx>,
    pub dsa_write_fp8_kv_and_idx_ln: Function<'ctx>,
    pub lm_head_w8a16_argmax_m1: Function<'ctx>,
    pub w8a16_qkvg_bf16_db_m2: Function<'ctx>,
    pub w8a16_qkvg_bf16_db_m3: Function<'ctx>,
    pub gdp_step_fused_multi: Function<'ctx>,
    pub dsa_qkv_idx_fused_m2: Function<'ctx>,
    pub dsa_qkv_idx_fused_m3: Function<'ctx>,
    pub lm_head_w8a16_argmax_m2: Function<'ctx>,
    pub lm_head_w8a16_argmax_m3: Function<'ctx>,
    pub restore_gdp_snapshots_all: Function<'ctx>,
    pub quantize_bf16_to_w4g32_rowmajor: Function<'ctx>,
    pub lm_head_w4g32_argmax_m1: Function<'ctx>,
    pub dsa_topk_dec_p1_hist11: Function<'ctx>,
    pub dsa_topk_dec_p2_collect: Function<'ctx>,
    pub dsa_topk_dec_p3_finish: Function<'ctx>,

    // MXFP4 MoE (10)
    pub mxfp4_w1_relu2_gemv: Function<'ctx>,
    pub zero_u32: Function<'ctx>,
    pub mxfp4_w2_exp_gemv: Function<'ctx>,
    pub moe_reduce_rmsnorm_bf16: Function<'ctx>,
    pub mxfp4_w2_reduce_gemv: Function<'ctx>,
    pub mxfp4_dequant_bf16: Function<'ctx>,
    pub moe_group_tokens: Function<'ctx>,
    pub moe_gather_z_fp16: Function<'ctx>,
    pub mxfp4_grouped_w1_relu2: Function<'ctx>,
    pub mxfp4_grouped_w2_exp: Function<'ctx>,

    // Pixtral Vision (6)
    pub vit_patchify_bf16: Function<'ctx>,
    pub vit_rope_interleaved_bf16: Function<'ctx>,
    pub vit_attn_bf16: Function<'ctx>,
    pub vit_swiglu_bf16: Function<'ctx>,
    pub vit_patch_merge_bf16: Function<'ctx>,
    pub vit_gelu_tanh_bf16: Function<'ctx>,
}

impl<'ctx> NemoChonkKernels<'ctx> {
    pub fn load(ctx: &'ctx Context, kernels_dir: &Path) -> Result<Self, String> {
        let load_mod = |fname: &str| -> Result<Module<'ctx>, String> {
            let path = kernels_dir.join(fname);
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            ctx.load_module(&bytes)
                .map_err(|e| format!("failed to load {}: {e}", path.display()))
        };
        let ops_mod = load_mod("nemochonk_ops.cubin")?;
        let mxfp4_mod = load_mod("nemochonk_mxfp4.cubin")?;
        let vis_mod = load_mod("nemochonk_vision.cubin")?;

        let f_ops = |name: &str| {
            ops_mod
                .get_function(name)
                .map_err(|e| format!("missing ops kernel `{name}`: {e}"))
        };
        let f_mx = |name: &str| {
            mxfp4_mod
                .get_function(name)
                .map_err(|e| format!("missing mxfp4 kernel `{name}`: {e}"))
        };
        let f_vis = |name: &str| {
            vis_mod
                .get_function(name)
                .map_err(|e| format!("missing vision kernel `{name}`: {e}"))
        };

        Ok(Self {
            init_wide_residual_bf16: f_ops("nemochonk_init_wide_residual_bf16")?,
            scatter_vision_bf16: f_ops("nemochonk_scatter_vision_bf16")?,
            embed_lookup_bf16: f_ops("nemochonk_embed_lookup_bf16")?,
            wide_read_norm_bf16: f_ops("nemochonk_wide_read_norm_bf16")?,
            wide_read_dual_norm_bf16: f_ops("nemochonk_wide_read_dual_norm_bf16")?,
            wide_write_bf16: f_ops("nemochonk_wide_write_bf16")?,
            wide_write_read_norm_bf16: f_ops("nemochonk_wide_write_read_norm_bf16")?,
            wide_write_read_dual_norm_bf16: f_ops("nemochonk_wide_write_read_dual_norm_bf16")?,
            rmsnorm_bf16: f_ops("nemochonk_rmsnorm_bf16")?,
            layernorm_bf16: f_ops("nemochonk_layernorm_bf16")?,
            clamped_relu2_bf16: f_ops("nemochonk_clamped_relu2_bf16")?,
            add_bf16: f_ops("nemochonk_add_bf16")?,
            concat_2_bf16: f_ops("nemochonk_concat_2_bf16")?,
            bf16_gemv_bf16: f_ops("nemochonk_bf16_gemv_bf16")?,
            bf16_gemv_f32: f_ops("nemochonk_bf16_gemv_f32")?,
            bf16_gemv_gate_down: f_ops("nemochonk_bf16_gemv_gate_down")?,
            argmax_split_bf16: f_ops("nemochonk_argmax_split_bf16")?,
            argmax_split_f32: f_ops("nemochonk_argmax_split_f32")?,
            argmax_merge_f32: f_ops("nemochonk_argmax_merge_f32")?,
            gdp_conv1d_silu: f_ops("nemochonk_gdp_conv1d_silu")?,
            gdp_conv1d_qkv_silu: f_ops("nemochonk_gdp_conv1d_qkv_silu")?,
            gdp_recurrent: f_ops("nemochonk_gdp_recurrent")?,
            gdp_o_norm_gate: f_ops("nemochonk_gdp_o_norm_gate")?,
            dsa_write_fp8_kv_and_idx: f_ops("nemochonk_dsa_write_fp8_kv_and_idx")?,
            dsa_write_bf16_kv_and_idx: f_ops("nemochonk_dsa_write_bf16_kv_and_idx")?,
            dsa_indexer_score: f_ops("nemochonk_dsa_indexer_score")?,
            dsa_indexer_topk: f_ops("nemochonk_dsa_indexer_topk")?,
            dsa_mqa_splitkv: f_ops("nemochonk_dsa_mqa_splitkv")?,
            dsa_mqa_merge: f_ops("nemochonk_dsa_mqa_merge")?,
            dsa_mqa_tc_prefill: f_ops("nemochonk_dsa_mqa_tc_prefill")?,
            sigmoid_bias_topk: f_ops("nemochonk_sigmoid_bias_topk")?,
            quantize_bf16_to_w8_rowmajor: f_ops("nemochonk_quantize_bf16_to_w8_rowmajor")?,
            w8a16_gemv_bf16_m1: f_ops("nemochonk_w8a16_gemv_bf16_m1")?,
            w8a16_gemv_bf16_m1_2row: f_ops("nemochonk_w8a16_gemv_bf16_m1_2row")?,
            w8a16_gemv_bf16_m2: f_ops("nemochonk_w8a16_gemv_bf16_m2")?,
            w8a16_gemv_bf16_m3: f_ops("nemochonk_w8a16_gemv_bf16_m3")?,
            w8a16_gemv_bf16_m4: f_ops("nemochonk_w8a16_gemv_bf16_m4")?,
            w8_dequant_bf16: f_ops("nemochonk_w8_dequant_bf16")?,
            gdp_wy_prep: f_ops("nemochonk_gdp_wy_prep")?,
            gdp_conv1d_wy_prep_fused: f_ops("nemochonk_gdp_conv1d_wy_prep_fused")?,
            gdp_wy_scan: f_ops("nemochonk_gdp_wy_scan")?,
            gdp_wy_scan_96: f_ops("nemochonk_gdp_wy_scan_96")?,
            gdp_wy_scan_cpasync: {
                let f = f_ops("nemochonk_gdp_wy_scan_cpasync")?;
                f.set_max_dynamic_shared_memory(66_560)
                    .map_err(|e| format!("set_max_dynamic_shared_memory(wy_scan_cpasync): {e}"))?;
                f
            },
            gdp_wy_scan_cpasync_96: {
                let f = f_ops("nemochonk_gdp_wy_scan_cpasync_96")?;
                f.set_max_dynamic_shared_memory(63_488)
                    .map_err(|e| format!("set_max_dynamic_shared_memory(wy_scan_cpasync_96): {e}"))?;
                f
            },
            dsa_indexer_score_tc: f_ops("nemochonk_dsa_indexer_score_tc")?,
            gdp_conv1d_qkv_silu_prefill: f_ops("nemochonk_gdp_conv1d_qkv_silu_prefill")?,
            gdp_conv1d_qkv_commit_state: f_ops("nemochonk_gdp_conv1d_qkv_commit_state")?,
            gdp_step_fused_m1: f_ops("nemochonk_gdp_step_fused_m1")?,
            w8a16_gemv_h2_m1: f_ops("nemochonk_w8a16_gemv_h2_m1")?,
            w8a16_gemv_h2_m1_2row: f_ops("nemochonk_w8a16_gemv_h2_m1_2row")?,
            w8a16_qkvg_bf16_db_h2_m1: f_ops("nemochonk_w8a16_qkvg_bf16_db_h2_m1")?,
            wide_write_read_norm_h2_m1: f_ops("nemochonk_wide_write_read_norm_h2_m1")?,
            wide_write_read_dual_norm_h2_m1: f_ops("nemochonk_wide_write_read_dual_norm_h2_m1")?,
            dsa_qkv_idx_fused_m1: f_ops("nemochonk_dsa_qkv_idx_fused_m1")?,
            dsa_write_fp8_kv_and_idx_ln: f_ops("nemochonk_dsa_write_fp8_kv_and_idx_ln")?,
            lm_head_w8a16_argmax_m1: f_ops("nemochonk_lm_head_w8a16_argmax_m1")?,
            w8a16_qkvg_bf16_db_m2: f_ops("nemochonk_w8a16_qkvg_bf16_db_m2")?,
            w8a16_qkvg_bf16_db_m3: f_ops("nemochonk_w8a16_qkvg_bf16_db_m3")?,
            gdp_step_fused_multi: f_ops("nemochonk_gdp_step_fused_multi")?,
            dsa_qkv_idx_fused_m2: f_ops("nemochonk_dsa_qkv_idx_fused_m2")?,
            dsa_qkv_idx_fused_m3: f_ops("nemochonk_dsa_qkv_idx_fused_m3")?,
            lm_head_w8a16_argmax_m2: f_ops("nemochonk_lm_head_w8a16_argmax_m2")?,
            lm_head_w8a16_argmax_m3: f_ops("nemochonk_lm_head_w8a16_argmax_m3")?,
            restore_gdp_snapshots_all: f_ops("nemochonk_restore_gdp_snapshots_all")?,
            quantize_bf16_to_w4g32_rowmajor: f_ops("nemochonk_quantize_bf16_to_w4g32_rowmajor")?,
            lm_head_w4g32_argmax_m1: f_ops("nemochonk_lm_head_w4g32_argmax_m1")?,
            dsa_topk_dec_p1_hist11: f_ops("nemochonk_dsa_topk_dec_p1_hist11")?,
            dsa_topk_dec_p2_collect: f_ops("nemochonk_dsa_topk_dec_p2_collect")?,
            dsa_topk_dec_p3_finish: f_ops("nemochonk_dsa_topk_dec_p3_finish")?,

            mxfp4_w1_relu2_gemv: f_mx("nemochonk_mxfp4_w1_relu2_gemv")?,
            zero_u32: f_mx("nemochonk_zero_u32")?,
            mxfp4_w2_exp_gemv: f_mx("nemochonk_mxfp4_w2_exp_gemv")?,
            moe_reduce_rmsnorm_bf16: f_mx("nemochonk_moe_reduce_rmsnorm_bf16")?,
            mxfp4_w2_reduce_gemv: f_mx("nemochonk_mxfp4_w2_reduce_gemv")?,
            mxfp4_dequant_bf16: f_mx("nemochonk_mxfp4_dequant_bf16")?,
            moe_group_tokens: f_mx("nemochonk_moe_group_tokens")?,
            moe_gather_z_fp16: f_mx("nemochonk_moe_gather_z_fp16")?,
            mxfp4_grouped_w1_relu2: {
                let f = f_mx("nemochonk_mxfp4_grouped_w1_relu2")?;
                f.set_max_dynamic_shared_memory(75_776)
                    .map_err(|e| format!("set_max_dynamic_shared_memory(w1): {e}"))?;
                f
            },
            mxfp4_grouped_w2_exp: {
                let f = f_mx("nemochonk_mxfp4_grouped_w2_exp")?;
                f.set_max_dynamic_shared_memory(76_048)
                    .map_err(|e| format!("set_max_dynamic_shared_memory(w2): {e}"))?;
                f
            },

            vit_patchify_bf16: f_vis("nemochonk_vit_patchify_bf16")?,
            vit_rope_interleaved_bf16: f_vis("nemochonk_vit_rope_interleaved_bf16")?,
            vit_attn_bf16: f_vis("nemochonk_vit_attn_bf16")?,
            vit_swiglu_bf16: f_vis("nemochonk_vit_swiglu_bf16")?,
            vit_patch_merge_bf16: f_vis("nemochonk_vit_patch_merge_bf16")?,
            vit_gelu_tanh_bf16: f_vis("nemochonk_vit_gelu_tanh_bf16")?,

            _ops_mod: ops_mod,
            _mxfp4_mod: mxfp4_mod,
            _vis_mod: vis_mod,
        })
    }
}
