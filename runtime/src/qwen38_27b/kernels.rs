//! CUDA module loader for the 30 native SM80 Qwen3.8-27B (+ DFlash2) kernels
//! exported by `qwen38_gemm_fp8_nvfp4.cubin` (13) and `qwen38_gdn_attn.cubin` (17).

use std::path::Path;

use crate::cuda::{Context, Function, Module};

pub const GEMM_CUBIN_NAME: &str = "qwen38_gemm_fp8_nvfp4.cubin";
pub const GDN_ATTN_CUBIN_NAME: &str = "qwen38_gdn_attn.cubin";

pub const GEMM_KERNEL_NAMES: [&str; 13] = [
    "q38_fp8_gemv_bf16",
    "q38_fp8_gemv_f32",
    "q38_fp8_dequant_bf16_2d",
    "q38_nvfp4_gate_up_swiglu",
    "q38_nvfp4_down_add",
    "q38_nvfp4_dequant_bf16_2d",
    "q38_nvfp4_direct_hmma_prefill",
    "q38_lm_head_fp8_argmax",
    "q38_quantize_bf16_to_w4g32",
    "q38_w4g32_gemv_bf16",
    "q38_w4g32_gemv_f32",
    "q38_lm_head_w4g32_argmax",
    "q38_bf16_gemv",
];

pub const GDN_ATTN_KERNEL_NAMES: [&str; 17] = [
    "q38_rmsnorm",
    "q38_add_rmsnorm",
    "q38_embed_lookup",
    "q38_gdn_conv_step_multi",
    "q38_gdn_recurrence_norm_multi",
    "q38_gdn_restore_snapshots_all",
    "q38_gdn_prefill_conv_silu",
    "q38_gdn_prefill_recurrence_norm",
    "q38_attn_qk_norm_rope_kv_write",
    "q38_gqa_gated_decode",
    "q38_gqa_gated_decode_merge",
    "q38_gqa_gated_prefill",
    "q38_swiglu_bf16",
    "q38_dflash2_concat_taps",
    "q38_dflash2_conv_side",
    "q38_dflash2_qk_norm_rope_kv",
    "q38_dflash2_swa_attn",
];

pub struct Qwen38Kernels<'ctx> {
    _gemm_mod: Module<'ctx>,
    _gdn_attn_mod: Module<'ctx>,

    // qwen38_gemm_fp8_nvfp4.cubin (13)
    pub fp8_gemv_bf16: Function<'ctx>,
    pub fp8_gemv_f32: Function<'ctx>,
    pub fp8_dequant_bf16_2d: Function<'ctx>,
    pub nvfp4_gate_up_swiglu: Function<'ctx>,
    pub nvfp4_down_add: Function<'ctx>,
    pub nvfp4_dequant_bf16_2d: Function<'ctx>,
    pub nvfp4_direct_hmma_prefill: Function<'ctx>,
    pub lm_head_fp8_argmax: Function<'ctx>,
    pub quantize_bf16_to_w4g32: Function<'ctx>,
    pub w4g32_gemv_bf16: Function<'ctx>,
    pub w4g32_gemv_f32: Function<'ctx>,
    pub lm_head_w4g32_argmax: Function<'ctx>,
    pub bf16_gemv: Function<'ctx>,

    // qwen38_gdn_attn.cubin (17)
    pub rmsnorm: Function<'ctx>,
    pub add_rmsnorm: Function<'ctx>,
    pub embed_lookup: Function<'ctx>,
    pub gdn_conv_step_multi: Function<'ctx>,
    pub gdn_recurrence_norm_multi: Function<'ctx>,
    pub gdn_restore_snapshots_all: Function<'ctx>,
    pub gdn_prefill_conv_silu: Function<'ctx>,
    pub gdn_prefill_recurrence_norm: Function<'ctx>,
    pub attn_qk_norm_rope_kv_write: Function<'ctx>,
    pub gqa_gated_decode: Function<'ctx>,
    pub gqa_gated_decode_merge: Function<'ctx>,
    pub gqa_gated_prefill: Function<'ctx>,
    pub swiglu_bf16: Function<'ctx>,
    pub dflash2_concat_taps: Function<'ctx>,
    pub dflash2_conv_side: Function<'ctx>,
    pub dflash2_qk_norm_rope_kv: Function<'ctx>,
    pub dflash2_swa_attn: Function<'ctx>,
}

impl<'ctx> Qwen38Kernels<'ctx> {
    pub fn load(ctx: &'ctx Context, kernels_dir: &Path) -> Result<Self, String> {
        let load_mod = |fname: &str| -> Result<Module<'ctx>, String> {
            let path = kernels_dir.join(fname);
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            ctx.load_module(&bytes)
                .map_err(|e| format!("failed to load {}: {e}", path.display()))
        };
        let gemm_mod = load_mod(GEMM_CUBIN_NAME)?;
        let gdn_attn_mod = load_mod(GDN_ATTN_CUBIN_NAME)?;

        let f_gemm = |name: &str| {
            gemm_mod
                .get_function(name)
                .map_err(|e| format!("missing {GEMM_CUBIN_NAME} kernel `{name}`: {e}"))
        };
        let f_gdn = |name: &str| {
            gdn_attn_mod
                .get_function(name)
                .map_err(|e| format!("missing {GDN_ATTN_CUBIN_NAME} kernel `{name}`: {e}"))
        };

        Ok(Self {
            fp8_gemv_bf16: f_gemm("q38_fp8_gemv_bf16")?,
            fp8_gemv_f32: f_gemm("q38_fp8_gemv_f32")?,
            fp8_dequant_bf16_2d: f_gemm("q38_fp8_dequant_bf16_2d")?,
            nvfp4_gate_up_swiglu: f_gemm("q38_nvfp4_gate_up_swiglu")?,
            nvfp4_down_add: f_gemm("q38_nvfp4_down_add")?,
            nvfp4_dequant_bf16_2d: f_gemm("q38_nvfp4_dequant_bf16_2d")?,
            nvfp4_direct_hmma_prefill: f_gemm("q38_nvfp4_direct_hmma_prefill")?,
            lm_head_fp8_argmax: f_gemm("q38_lm_head_fp8_argmax")?,
            quantize_bf16_to_w4g32: f_gemm("q38_quantize_bf16_to_w4g32")?,
            w4g32_gemv_bf16: f_gemm("q38_w4g32_gemv_bf16")?,
            w4g32_gemv_f32: f_gemm("q38_w4g32_gemv_f32")?,
            lm_head_w4g32_argmax: f_gemm("q38_lm_head_w4g32_argmax")?,
            bf16_gemv: f_gemm("q38_bf16_gemv")?,

            rmsnorm: f_gdn("q38_rmsnorm")?,
            add_rmsnorm: f_gdn("q38_add_rmsnorm")?,
            embed_lookup: f_gdn("q38_embed_lookup")?,
            gdn_conv_step_multi: f_gdn("q38_gdn_conv_step_multi")?,
            gdn_recurrence_norm_multi: f_gdn("q38_gdn_recurrence_norm_multi")?,
            gdn_restore_snapshots_all: f_gdn("q38_gdn_restore_snapshots_all")?,
            gdn_prefill_conv_silu: f_gdn("q38_gdn_prefill_conv_silu")?,
            gdn_prefill_recurrence_norm: f_gdn("q38_gdn_prefill_recurrence_norm")?,
            attn_qk_norm_rope_kv_write: f_gdn("q38_attn_qk_norm_rope_kv_write")?,
            gqa_gated_decode: f_gdn("q38_gqa_gated_decode")?,
            gqa_gated_decode_merge: f_gdn("q38_gqa_gated_decode_merge")?,
            gqa_gated_prefill: f_gdn("q38_gqa_gated_prefill")?,
            swiglu_bf16: f_gdn("q38_swiglu_bf16")?,
            dflash2_concat_taps: f_gdn("q38_dflash2_concat_taps")?,
            dflash2_conv_side: f_gdn("q38_dflash2_conv_side")?,
            dflash2_qk_norm_rope_kv: f_gdn("q38_dflash2_qk_norm_rope_kv")?,
            dflash2_swa_attn: f_gdn("q38_dflash2_swa_attn")?,

            _gemm_mod: gemm_mod,
            _gdn_attn_mod: gdn_attn_mod,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn kernel_abi_table_has_30_unique_q38_symbols() {
        let mut all = HashSet::new();
        for name in GEMM_KERNEL_NAMES.iter().chain(GDN_ATTN_KERNEL_NAMES.iter()) {
            assert!(name.starts_with("q38_"), "unexpected prefix: {name}");
            assert!(all.insert(*name), "duplicate kernel symbol: {name}");
        }
        assert_eq!(all.len(), 30);
    }
}
