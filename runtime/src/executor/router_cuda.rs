//! Raw SM80 CUDA router and zero-copy strided MoE/split kernel backend (Unit P6b).
//!
//! Built with `tools/build_kernels.py --set router_cuda` from
//! `kernels/router_cuda/router_top10.cu` (`sm80-cuda-kernels/v1` manifest).
//! Loaded only when `--moe-zero-copy-overlap` is enabled.

use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, Stream};

use super::cuda_pack::{
    check_abi, check_constexprs, constexpr_map, launch_checked, load_functions, read_manifest,
    require_kernels,
};
#[cfg(test)]
use super::cuda_pack_test::{entry, write_pack};
use super::manifest::{KernelSpec, verify_cubins};
use super::{ExecutorError, QwenModelSpec};

pub(crate) const KERNEL_NAMES: [&str; 5] = [
    "router_top10_cuda",
    "silu_and_mul_strided_bf16",
    "moe_reduce_shared_gate_strided_bf16",
    "split_ba_bf16",
    "split_hc_down_bf16",
];
pub(crate) const ALIGN_CHUNK256_KERNEL: &str = "marlin_moe_align8_chunk256";
pub(super) const ALIGN_FAST_8_KERNEL: &str = "marlin_moe_align8_fast_e512_k10";
pub(super) const ALIGN_FAST_16_KERNEL: &str = "marlin_moe_align16_fast_e512_k10";
pub(super) const ALIGN_FAST_32_KERNEL: &str = "marlin_moe_align32_fast_e512_k10";
pub(super) const ALIGN_FAST3072_32_KERNEL: &str = "marlin_moe_align32_fast3072_e512_k10";
pub(super) const ALIGN_FAST_64_KERNEL: &str = "marlin_moe_align64_fast_e512_k10";
pub(super) const FUSED_ROUTER_ALIGN8_KERNEL: &str = "router_top10_align8_fused_e512_k10";
pub(super) const FUSED_ROUTER_ALIGN8_MAX_TOKENS: u32 = 16;
pub(super) const FUSED_ROUTER_ALIGN8_M8_V2_KERNEL: &str = "router_top10_align8_m8_v2_e512_k10";
pub(super) const FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS: u32 = 8;
pub(super) const FUSED_ROUTER_ALIGN8_M64_V2_KERNEL: &str = "router_top10_align8_m64_v2_e512_k10";
pub(super) const FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS: u32 = 64;
pub(super) const SILU_STRIDED_KERNEL: &str = "silu_and_mul_strided_bf16";
pub(super) const SILU_STRIDED_V2_KERNEL: &str = "silu_and_mul_strided_bf16_v2";
pub(super) const MOE_REDUCE_SHARED_GATE_KERNEL: &str = "moe_reduce_shared_gate_strided_bf16";
pub(super) const MOE_REDUCE_SHARED_GATE_V4_KERNEL: &str = "moe_reduce_shared_gate_strided_bf16_v4";
pub(super) const PLE_GATE_KERNEL: &str = "ple_gate_cuda";
pub(super) const PLE_SHORT_CONV_DECODE_KERNEL: &str = "ple_short_conv_decode_k8_cuda";
pub(super) const MOE_REDUCE_SHARED_GATE_V2_KERNEL: &str = "moe_reduce_shared_gate_strided_bf16_v2";
pub(super) const EMBED_BROADCAST_PLE_FP8_LUT_KERNEL: &str = "embed_broadcast_ple_fp8_lut_cuda";
pub(super) const PLE_SHORT_CONV_PREFILL_KERNEL: &str = "ple_short_conv_prefill_cuda";

/// Older packs still hold these; nothing launches them.
const IGNORED_KERNELS: &[&str] = &[
    "moe_reduce_shared_gate_strided_bf16_v3",
    "bf16_pp_pack_cuda",
    "bf16_pp_unpack_cuda",
];

const ALIGN_ARGS: &[(&str, &str)] = &[
    ("topk_ids", "*i32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
];
const FUSED_ROUTER_ALIGN8_ARGS: &[(&str, &str)] = &[
    ("logits", "*bf16"),
    ("topk_ids", "*i32"),
    ("topk_weights", "*fp32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("logits_stride", "i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
];
const PLE_GATE_ARGS: &[(&str, &str)] = &[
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
const PLE_SHORT_CONV_DECODE_ARGS: &[(&str, &str)] = &[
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
    ("snapshot_stride", "i32"),
];
const PLE_SHORT_CONV_PREFILL_ARGS: &[(&str, &str)] = &[
    ("x_ptr", "*bf16"),
    ("state_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("residual_ptr", "*bf16"),
    ("outer_residual_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("state_indices_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("tokens", "i32"),
];

pub(crate) struct RouterCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> RouterCudaBackend<'ctx> {
    pub fn load_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        silu_reduce_v2_enabled: bool,
        ple_decode_enabled: bool,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let manifest = read_manifest(ctx, directory)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "router_cuda kernel set must use sm80-cuda-kernels/v1 format".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            if IGNORED_KERNELS.contains(&spec.name.as_str()) {
                continue;
            }
            validate_abi(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        require_kernels(&specs, "router_cuda", &KERNEL_NAMES)?;
        let images = verify_cubins(directory, specs.values())?;
        let enabled = specs.values().filter(|spec| match spec.name.as_str() {
            SILU_STRIDED_V2_KERNEL | MOE_REDUCE_SHARED_GATE_V4_KERNEL => silu_reduce_v2_enabled,
            PLE_GATE_KERNEL | PLE_SHORT_CONV_DECODE_KERNEL => ple_decode_enabled,
            _ => true,
        });
        let functions = load_functions(ctx, &images, enabled)?;

        Ok(Self { specs, functions })
    }

    pub fn launch_router_top10(
        &self,
        stream: &Stream<'ctx>,
        logits: KernelArg<'ctx, '_>,
        logits_stride: u32,
        ids: &DeviceBuffer<'ctx, i32>,
        weights: &DeviceBuffer<'ctx, f32>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "router_top10_cuda",
            tokens,
            &[
                logits,
                ids.as_arg(),
                weights.as_arg(),
                (logits_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn launch_silu_and_mul_strided(
        &self,
        stream: &Stream<'ctx>,
        kernel: &str,
        x: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        row_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            kernel,
            tokens,
            &[
                x,
                out.as_arg(),
                (row_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_reduce_shared_gate_strided(
        &self,
        stream: &Stream<'ctx>,
        kernel: &str,
        partial: &DeviceBuffer<'ctx, u16>,
        shared: &DeviceBuffer<'ctx, u16>,
        shared_gate: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        shared_gate_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            kernel,
            tokens,
            &[
                partial.as_arg(),
                shared.as_arg(),
                shared_gate,
                out.as_arg(),
                (shared_gate_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn launch_split_ba(
        &self,
        stream: &Stream<'ctx>,
        ba: &DeviceBuffer<'ctx, u16>,
        a: &DeviceBuffer<'ctx, u16>,
        b: &DeviceBuffer<'ctx, u16>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "split_ba_bf16",
            tokens,
            &[ba.as_arg(), a.as_arg(), b.as_arg(), (tokens as i32).into()],
        )
    }

    pub fn launch_split_hc_down(
        &self,
        stream: &Stream<'ctx>,
        down: &DeviceBuffer<'ctx, u16>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        injection: &DeviceBuffer<'ctx, u16>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "split_hc_down_bf16",
            tokens,
            &[
                down.as_arg(),
                lowrank.as_arg(),
                injection.as_arg(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn has_marlin_align_chunk256(&self) -> bool {
        self.specs.contains_key(ALIGN_CHUNK256_KERNEL)
    }

    pub fn has_marlin_align_fast(&self) -> bool {
        self.specs.contains_key(ALIGN_FAST_8_KERNEL)
            && self.specs.contains_key(ALIGN_FAST_16_KERNEL)
            && self.specs.contains_key(ALIGN_FAST_32_KERNEL)
    }

    pub fn has_fast_align_block(&self, block_size: u32) -> bool {
        Self::fast_align_kernel_name(block_size).is_ok_and(|name| self.specs.contains_key(name))
    }

    pub fn fast_align_max_tokens(&self, block_size: u32) -> Option<u32> {
        let name = Self::fast_align_kernel_name(block_size).ok()?;
        self.specs
            .get(name)
            .and_then(|spec| spec.constexprs.get("MAX_TOKENS").copied())
    }

    pub fn has_fused_router_align8(&self) -> bool {
        self.specs.contains_key(FUSED_ROUTER_ALIGN8_KERNEL)
    }

    pub fn has_fused_router_align8_m8_v2(&self) -> bool {
        self.specs.contains_key(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL)
    }

    pub fn has_fused_router_align8_m64_v2(&self) -> bool {
        self.specs.contains_key(FUSED_ROUTER_ALIGN8_M64_V2_KERNEL)
    }

    pub fn has_moe_reduce_shared_gate_v2(&self) -> bool {
        self.specs.contains_key(MOE_REDUCE_SHARED_GATE_V2_KERNEL)
    }

    pub fn has_silu_reduce_v2(&self) -> bool {
        self.functions.contains_key(SILU_STRIDED_V2_KERNEL)
            && self
                .functions
                .contains_key(MOE_REDUCE_SHARED_GATE_V4_KERNEL)
    }

    pub fn has_ple_decode(&self) -> bool {
        self.functions.contains_key(PLE_GATE_KERNEL)
            && self.functions.contains_key(PLE_SHORT_CONV_DECODE_KERNEL)
    }

    pub fn launch_ple_gate(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch(stream, PLE_GATE_KERNEL, tokens, args)
    }

    pub fn launch_ple_short_conv_decode(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch(stream, PLE_SHORT_CONV_DECODE_KERNEL, batch, args)
    }

    pub fn has_embed_broadcast_ple_fp8_lut(&self) -> bool {
        self.specs.contains_key(EMBED_BROADCAST_PLE_FP8_LUT_KERNEL)
    }

    pub fn has_fast_align32_3072(&self) -> bool {
        self.specs.contains_key(ALIGN_FAST3072_32_KERNEL)
    }

    pub fn has_ple_short_conv_prefill(&self) -> bool {
        self.specs.contains_key(PLE_SHORT_CONV_PREFILL_KERNEL)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fast_align32_3072(
        &self,
        stream: &Stream<'ctx>,
        topk_ids: &DeviceBuffer<'ctx, i32>,
        sorted_token_ids: &DeviceBuffer<'ctx, i32>,
        expert_ids: &DeviceBuffer<'ctx, i32>,
        total_tokens_post_pad: &DeviceBuffer<'ctx, i32>,
        tokens: u32,
        max_num_tokens_padded: u32,
        max_num_m_blocks: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_fast_align32_3072() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {ALIGN_FAST3072_32_KERNEL}; rebuild router_cuda for Wave V3 1-pass align32@3072"
            )));
        }
        if tokens > 3072 {
            return Err(ExecutorError::Manifest(format!(
                "{ALIGN_FAST3072_32_KERNEL} supports at most 3072 tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            ALIGN_FAST3072_32_KERNEL,
            1,
            &[
                topk_ids.as_arg(),
                sorted_token_ids.as_arg(),
                expert_ids.as_arg(),
                total_tokens_post_pad.as_arg(),
                (tokens as i32).into(),
                (max_num_tokens_padded as i32).into(),
                (max_num_m_blocks as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_ple_short_conv_prefill(
        &self,
        stream: &Stream<'ctx>,
        x: KernelArg<'ctx, '_>,
        state: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        residual: KernelArg<'ctx, '_>,
        outer_residual: KernelArg<'ctx, '_>,
        out: KernelArg<'ctx, '_>,
        state_indices: KernelArg<'ctx, '_>,
        token_request: KernelArg<'ctx, '_>,
        query_start: KernelArg<'ctx, '_>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_ple_short_conv_prefill() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {PLE_SHORT_CONV_PREFILL_KERNEL}; rebuild router_cuda for Wave V3 PLE prefill CUDA"
            )));
        }
        self.launch(
            stream,
            PLE_SHORT_CONV_PREFILL_KERNEL,
            tokens,
            &[
                x,
                state,
                w,
                residual,
                outer_residual,
                out,
                state_indices,
                token_request,
                query_start,
                (tokens as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_broadcast_ple_fp8_lut(
        &self,
        stream: &Stream<'ctx>,
        embed_1x: KernelArg<'ctx, '_>,
        streams_out: &DeviceBuffer<'ctx, u16>,
        ple_fp8: KernelArg<'ctx, '_>,
        ple_lut: KernelArg<'ctx, '_>,
        ple_out: KernelArg<'ctx, '_>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_embed_broadcast_ple_fp8_lut() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {EMBED_BROADCAST_PLE_FP8_LUT_KERNEL}; rebuild router_cuda for --fast-gpu-embed-ple-upload"
            )));
        }
        self.launch(
            stream,
            EMBED_BROADCAST_PLE_FP8_LUT_KERNEL,
            tokens,
            &[
                embed_1x,
                streams_out.as_arg(),
                ple_fp8,
                ple_lut,
                ple_out,
                (tokens as i32).into(),
            ],
        )
    }

    pub fn fast_align_kernel_name(block_size: u32) -> Result<&'static str, ExecutorError> {
        match block_size {
            8 => Ok(ALIGN_FAST_8_KERNEL),
            16 => Ok(ALIGN_FAST_16_KERNEL),
            32 => Ok(ALIGN_FAST_32_KERNEL),
            64 => Ok(ALIGN_FAST_64_KERNEL),
            _ => Err(ExecutorError::Manifest(format!(
                "unsupported Qwen fast MoE align block size {block_size} (expected 8, 16, 32, or 64)"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fast_align(
        &self,
        stream: &Stream<'ctx>,
        block_size: u32,
        topk_ids: &DeviceBuffer<'ctx, i32>,
        sorted_token_ids: &DeviceBuffer<'ctx, i32>,
        expert_ids: &DeviceBuffer<'ctx, i32>,
        total_tokens_post_pad: &DeviceBuffer<'ctx, i32>,
        tokens: u32,
        max_num_tokens_padded: u32,
        max_num_m_blocks: u32,
    ) -> Result<(), ExecutorError> {
        let name = Self::fast_align_kernel_name(block_size)?;
        let Some(max_tokens) = self.fast_align_max_tokens(block_size) else {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {name}; rebuild router_cuda for fast/large-chunk MoE alignment"
            )));
        };
        if tokens > max_tokens {
            return Err(ExecutorError::Manifest(format!(
                "{name} supports at most {max_tokens} tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            name,
            1,
            &[
                topk_ids.as_arg(),
                sorted_token_ids.as_arg(),
                expert_ids.as_arg(),
                total_tokens_post_pad.as_arg(),
                (tokens as i32).into(),
                (max_num_tokens_padded as i32).into(),
                (max_num_m_blocks as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fused_router_align8(
        &self,
        stream: &Stream<'ctx>,
        kernel: &str,
        logits: KernelArg<'ctx, '_>,
        logits_stride: u32,
        topk_ids: &DeviceBuffer<'ctx, i32>,
        topk_weights: &DeviceBuffer<'ctx, f32>,
        sorted_token_ids: &DeviceBuffer<'ctx, i32>,
        expert_ids: &DeviceBuffer<'ctx, i32>,
        total_tokens_post_pad: &DeviceBuffer<'ctx, i32>,
        tokens: u32,
        max_num_tokens_padded: u32,
        max_num_m_blocks: u32,
    ) -> Result<(), ExecutorError> {
        let Some(spec) = self.specs.get(kernel) else {
            let feature = match kernel {
                FUSED_ROUTER_ALIGN8_KERNEL => "fused decode router+align8",
                FUSED_ROUTER_ALIGN8_M8_V2_KERNEL => "Wave D9 fused router+align8 v2",
                _ => "Wave V5B batched fused router+align8 v2",
            };
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {kernel}; rebuild router_cuda for {feature}"
            )));
        };
        let max_tokens = spec.constexprs["MAX_TOKENS"];
        if tokens > max_tokens {
            return Err(ExecutorError::Manifest(format!(
                "{kernel} supports at most {max_tokens} tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            kernel,
            tokens,
            &[
                logits,
                topk_ids.as_arg(),
                topk_weights.as_arg(),
                sorted_token_ids.as_arg(),
                expert_ids.as_arg(),
                total_tokens_post_pad.as_arg(),
                (logits_stride as i32).into(),
                (tokens as i32).into(),
                (max_num_tokens_padded as i32).into(),
                (max_num_m_blocks as i32).into(),
            ],
        )
    }

    pub fn launch_marlin_align_chunk256(
        &self,
        stream: &Stream<'ctx>,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if !self.has_marlin_align_chunk256() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {ALIGN_CHUNK256_KERNEL}; rebuild router_cuda for max_step_tokens > 80"
            )));
        }
        self.launch(stream, ALIGN_CHUNK256_KERNEL, 1, arguments)
    }

    fn launch(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        launch_checked(
            stream,
            &self.specs[name],
            &self.functions[name],
            tokens,
            1,
            arguments,
        )
    }
}

const SILU_STRIDED_ARGS: &[(&str, &str)] = &[
    ("x", "*bf16"),
    ("out", "*bf16"),
    ("row_stride", "i32"),
    ("tokens", "i32"),
];

const MOE_REDUCE_STRIDED_ARGS: &[(&str, &str)] = &[
    ("partial", "*bf16"),
    ("shared", "*bf16"),
    ("shared_gate", "*bf16"),
    ("out", "*bf16"),
    ("shared_gate_stride", "i32"),
    ("tokens", "i32"),
];

fn validate_abi(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let experts = model.experts as u32;
    let topk = model.top_k as u32;
    let h = model.hidden_size as u32;
    let n = model.moe_intermediate as u32;
    let hc = model.hc_streams as u32;
    let c = model.hc_width() as u32;
    let ple_embed = model.ple_embed as u32;
    let ba_width = model.gdn_ba_stride() as u32;
    let half_ba = model.gdn_num_v_heads as u32;
    let down_width = model.hc_down_n as u32;
    let lowrank_width = model.hc_lowrank as u32;

    let silu_v1_grid = format!("(M, {}, 1)", model.silu_v1_grid_y());
    let reduce_grid = format!("(M, {}, 1)", model.router_reduce_grid_y());
    let embed_grid = format!("(M, {}, 1)", model.embed_ple_grid_y());
    let ple_decode_grid = format!("(B, {}, 1)", model.ple_conv_grid_y());
    let ple_prefill_grid = format!("(cdiv(M, 8), {}, 1)", model.ple_conv_grid_y());

    let align = |max_tokens, block_size, warps| {
        (
            ALIGN_ARGS,
            "(1, 1, 1)",
            vec![
                ("EXPERTS", experts),
                ("MAX_TOKENS", max_tokens),
                ("MOE_BLOCK_SIZE", block_size),
            ],
            warps,
        )
    };
    let fused_router = |max_tokens, warps| {
        (
            FUSED_ROUTER_ALIGN8_ARGS,
            "(1, 1, 1)",
            vec![
                ("EXPERTS", experts),
                ("MAX_TOKENS", max_tokens),
                ("MOE_BLOCK_SIZE", 8),
                ("TOPK", topk),
            ],
            warps,
        )
    };

    let (expected_args, expected_grid_str, expected_consts, expected_warps): (
        &[(&str, &str)],
        &str,
        Vec<(&str, u32)>,
        u32,
    ) = match spec.name.as_str() {
        "router_top10_cuda" => (
            &[
                ("logits", "*bf16"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            vec![("E", experts), ("TOPK", topk), ("WARPS_PER_CTA", 4)],
            4,
        ),
        "silu_and_mul_strided_bf16" => (
            SILU_STRIDED_ARGS,
            &silu_v1_grid,
            vec![("N", n), ("BLOCK_N", 128)],
            4,
        ),
        "moe_reduce_shared_gate_strided_bf16" => (
            MOE_REDUCE_STRIDED_ARGS,
            &reduce_grid,
            vec![("H", h), ("TOPK", topk), ("BLOCK_H", 256)],
            4,
        ),
        "split_ba_bf16" => (
            &[
                ("ba", "*bf16"),
                ("a", "*bf16"),
                ("b", "*bf16"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            vec![("BA_WIDTH", ba_width), ("HALF_WIDTH", half_ba)],
            4,
        ),
        "split_hc_down_bf16" => (
            &[
                ("down", "*bf16"),
                ("lowrank", "*bf16"),
                ("injection", "*bf16"),
                ("tokens", "i32"),
            ],
            "(M, 1, 1)",
            vec![
                ("DOWN_WIDTH", down_width),
                ("LOWRANK_WIDTH", lowrank_width),
                ("INJECTION_WIDTH", hc),
            ],
            4,
        ),
        ALIGN_CHUNK256_KERNEL => align(256, 8, 8),
        ALIGN_FAST_8_KERNEL => align(4096, 8, 32),
        ALIGN_FAST_16_KERNEL => align(4096, 16, 32),
        ALIGN_FAST_32_KERNEL => align(4096, 32, 32),
        ALIGN_FAST_64_KERNEL => align(4096, 64, 32),
        FUSED_ROUTER_ALIGN8_KERNEL => fused_router(FUSED_ROUTER_ALIGN8_MAX_TOKENS, 16),
        FUSED_ROUTER_ALIGN8_M8_V2_KERNEL => fused_router(FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS, 16),
        FUSED_ROUTER_ALIGN8_M64_V2_KERNEL => {
            fused_router(FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS, 32)
        }
        MOE_REDUCE_SHARED_GATE_V2_KERNEL => (
            MOE_REDUCE_STRIDED_ARGS,
            &reduce_grid,
            vec![
                ("H", h),
                ("TOPK", topk),
                ("BLOCK_H", 256),
                ("VEC_WIDTH", 8),
            ],
            1,
        ),
        EMBED_BROADCAST_PLE_FP8_LUT_KERNEL => (
            &[
                ("embed_1x", "*bf16"),
                ("streams_out", "*bf16"),
                ("ple_fp8", "*u8"),
                ("ple_lut", "*u16"),
                ("ple_out", "*bf16"),
                ("tokens", "i32"),
            ],
            &embed_grid,
            vec![("H", h), ("HC_STREAMS", hc), ("PLE_EMBED", ple_embed)],
            2,
        ),
        ALIGN_FAST3072_32_KERNEL => align(3072, 32, 32),
        SILU_STRIDED_V2_KERNEL => (
            SILU_STRIDED_ARGS,
            "(cdiv(M, 2), 1, 1)",
            vec![("N", n), ("VEC_WIDTH", 8)],
            model.silu_v2_warps(),
        ),
        MOE_REDUCE_SHARED_GATE_V4_KERNEL => (
            MOE_REDUCE_STRIDED_ARGS,
            "(M, 2, 1)",
            vec![("H", h), ("TOPK", topk), ("VEC_WIDTH", 8)],
            model.moe_reduce_v4_warps(),
        ),
        PLE_GATE_KERNEL => (PLE_GATE_ARGS, "(M, 4, 1)", vec![("H", h), ("HC", hc)], 4),
        PLE_SHORT_CONV_DECODE_KERNEL => (
            PLE_SHORT_CONV_DECODE_ARGS,
            &ple_decode_grid,
            vec![
                ("C", c),
                ("DILATION", 3),
                ("KERNEL_SIZE", 4),
                ("STATE_LEN", 9),
                ("MAX_TOKENS", 8),
            ],
            4,
        ),
        PLE_SHORT_CONV_PREFILL_KERNEL => (
            PLE_SHORT_CONV_PREFILL_ARGS,
            &ple_prefill_grid,
            vec![
                ("C", c),
                ("DILATION", 3),
                ("KERNEL_SIZE", 4),
                ("STATE_LEN", 9),
                ("TILE_T", 8),
            ],
            4,
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown router_cuda kernel {}",
                spec.name
            )));
        }
    };
    check_abi(
        spec,
        "router_cuda",
        expected_args,
        expected_warps,
        expected_grid_str,
    )?;
    let expected_constexprs = constexpr_map(&expected_consts);
    // Legacy 9-entry packs declared MAX_TOKENS=1024 for fast align {8,16,32};
    // Wave Q7b 11-entry packs declared MAX_TOKENS=2048 for fast align {8,16,32,64};
    // Wave Q15 11-entry packs declare MAX_TOKENS=4096 for fast align {8,16,32,64}.
    let legacy_max_tokens: &[u32] = match spec.name.as_str() {
        ALIGN_FAST_8_KERNEL | ALIGN_FAST_16_KERNEL | ALIGN_FAST_32_KERNEL => &[1024, 2048],
        ALIGN_FAST_64_KERNEL => &[2048],
        _ => &[],
    };
    let legacy_fast_align_ok = legacy_max_tokens.iter().any(|&max_tokens| {
        let mut legacy_expected = expected_constexprs.clone();
        legacy_expected.insert("MAX_TOKENS".to_owned(), max_tokens);
        spec.constexprs == legacy_expected
    });
    if !legacy_fast_align_ok {
        check_constexprs(spec, "router_cuda", &expected_constexprs)?;
    }
    Ok(())
}

#[cfg(test)]
const MOCK_CUBIN: &str = "router_top10.cubin";

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_pack(directory, MOCK_CUBIN, mock_entries());
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v17(directory: &Path) {
    write_pack(directory, MOCK_CUBIN, mock_entries_v17());
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v18(directory: &Path) {
    use serde_json::json;

    let mut entries = mock_entries_v17();
    entries.extend([
        entry(
            SILU_STRIDED_V2_KERNEL,
            SILU_STRIDED_ARGS,
            "(cdiv(M, 2), 1, 1)",
            5,
            json!({"N": 640, "VEC_WIDTH": 8}),
        ),
        entry(
            MOE_REDUCE_SHARED_GATE_V4_KERNEL,
            MOE_REDUCE_STRIDED_ARGS,
            "(M, 2, 1)",
            5,
            json!({"H": 2560, "TOPK": 10, "VEC_WIDTH": 8}),
        ),
        entry(
            PLE_GATE_KERNEL,
            PLE_GATE_ARGS,
            "(M, 4, 1)",
            4,
            json!({"H": 2560, "HC": 4}),
        ),
        entry(
            PLE_SHORT_CONV_DECODE_KERNEL,
            PLE_SHORT_CONV_DECODE_ARGS,
            "(B, 20, 1)",
            4,
            json!({"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4, "STATE_LEN": 9, "MAX_TOKENS": 8}),
        ),
    ]);
    write_pack(directory, MOCK_CUBIN, entries);
}

#[cfg(test)]
fn mock_align_entry(name: &str, max_tokens: u32, block_size: u32, warps: u32) -> serde_json::Value {
    let constexprs =
        serde_json::json!({"EXPERTS": 512, "MAX_TOKENS": max_tokens, "MOE_BLOCK_SIZE": block_size});
    entry(name, ALIGN_ARGS, "(1, 1, 1)", warps, constexprs)
}

#[cfg(test)]
fn mock_fused_router_entry(name: &str, max_tokens: u32, warps: u32) -> serde_json::Value {
    let constexprs = serde_json::json!({
        "EXPERTS": 512, "MAX_TOKENS": max_tokens, "MOE_BLOCK_SIZE": 8, "TOPK": 10
    });
    entry(
        name,
        FUSED_ROUTER_ALIGN8_ARGS,
        "(1, 1, 1)",
        warps,
        constexprs,
    )
}

/// The five required kernels, then the optional chunk256 align kernel.
#[cfg(test)]
fn mock_entries() -> Vec<serde_json::Value> {
    use serde_json::json;

    vec![
        entry(
            "router_top10_cuda",
            &[
                ("logits", "*bf16"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            4,
            json!({"E": 512, "TOPK": 10, "WARPS_PER_CTA": 4}),
        ),
        entry(
            "silu_and_mul_strided_bf16",
            &[
                ("x", "*bf16"),
                ("out", "*bf16"),
                ("row_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(M, 5, 1)",
            4,
            json!({"N": 640, "BLOCK_N": 128}),
        ),
        entry(
            "moe_reduce_shared_gate_strided_bf16",
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(M, 10, 1)",
            4,
            json!({"H": 2560, "TOPK": 10, "BLOCK_H": 256}),
        ),
        entry(
            "split_ba_bf16",
            &[
                ("ba", "*bf16"),
                ("a", "*bf16"),
                ("b", "*bf16"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            4,
            json!({"BA_WIDTH": 96, "HALF_WIDTH": 48}),
        ),
        entry(
            "split_hc_down_bf16",
            &[
                ("down", "*bf16"),
                ("lowrank", "*bf16"),
                ("injection", "*bf16"),
                ("tokens", "i32"),
            ],
            "(M, 1, 1)",
            4,
            json!({"DOWN_WIDTH": 336, "LOWRANK_WIDTH": 320, "INJECTION_WIDTH": 4}),
        ),
        mock_align_entry(ALIGN_CHUNK256_KERNEL, 256, 8, 8),
    ]
}

#[cfg(test)]
fn mock_entries_v17() -> Vec<serde_json::Value> {
    use serde_json::json;

    let mut entries = mock_entries();
    entries.extend([
        mock_align_entry(ALIGN_FAST_8_KERNEL, 4096, 8, 32),
        mock_align_entry(ALIGN_FAST_16_KERNEL, 4096, 16, 32),
        mock_align_entry(ALIGN_FAST_32_KERNEL, 4096, 32, 32),
        mock_align_entry(ALIGN_FAST_64_KERNEL, 4096, 64, 32),
        mock_align_entry(ALIGN_FAST3072_32_KERNEL, 3072, 32, 32),
        entry(
            PLE_SHORT_CONV_PREFILL_KERNEL,
            PLE_SHORT_CONV_PREFILL_ARGS,
            "(cdiv(M, 8), 20, 1)",
            4,
            json!({"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4, "STATE_LEN": 9, "TILE_T": 8}),
        ),
        mock_fused_router_entry(
            FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
            FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS,
            32,
        ),
    ]);
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::{TempDir, argument, edit_manifest, kernel};
    use serde_json::{Value, json};

    fn load<'ctx>(
        ctx: &'ctx Context,
        pack: &TempDir,
    ) -> Result<RouterCudaBackend<'ctx>, ExecutorError> {
        RouterCudaBackend::load_with_spec(
            ctx,
            &pack.0,
            false,
            false,
            QwenModelSpec::QWEN38_FLASH_NEXT,
        )
    }

    /// The error of a pack of `entries` in which `edit` changed the entry `name`.
    fn load_error(
        ctx: &Context,
        entries: &[Value],
        name: &str,
        edit: fn(&mut Value),
    ) -> ExecutorError {
        let pack = TempDir::new("edited");
        write_pack(&pack.0, MOCK_CUBIN, entries.to_vec());
        edit_manifest(&pack.0, |manifest| edit(kernel(manifest, name)));
        load(ctx, &pack).err().unwrap()
    }

    #[test]
    fn load_accepts_fast_align_entries_and_validates_their_launch_config() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("fast_align");
        let variants = [
            (ALIGN_FAST_8_KERNEL, 8),
            (ALIGN_FAST_16_KERNEL, 16),
            (ALIGN_FAST_32_KERNEL, 32),
        ];
        let mut entries = mock_entries();
        entries.extend(variants.map(|(name, block)| mock_align_entry(name, 1024, block, 32)));
        write_pack(&pack.0, MOCK_CUBIN, entries.clone());
        let backend = load(&ctx, &pack).unwrap();
        let stream = ctx.stream().unwrap();
        let buf = ctx.allocate::<i32>(1).unwrap();
        let args = [
            buf.as_arg(),
            buf.as_arg(),
            buf.as_arg(),
            buf.as_arg(),
            0i32.into(),
            0i32.into(),
            0i32.into(),
        ];

        mock::clear_launches();
        for (name, _) in variants {
            backend.launch(&stream, name, 0, &args).unwrap();
        }
        let launches = mock::launches();
        assert_eq!(launches.len(), variants.len());
        for (launch, (name, _)) in launches.iter().zip(variants) {
            assert_eq!(launch.name, name);
            assert_eq!(launch.grid, [1, 1, 1]);
            assert_eq!(launch.block, [1024, 1, 1]);
            assert_eq!(launch.shared_memory_bytes, 0);
        }

        let err = load_error(&ctx, &entries, ALIGN_FAST_32_KERNEL, |k| {
            k["num_warps"] = json!(8)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_32_KERNEL) && msg.contains("launch config")),
            "{err}"
        );
    }

    #[test]
    fn load_validates_sha256_missing_cubin_and_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Missing directory/manifest fails with Io error.
        let missing = TempDir::new("missing");
        let err = load(&ctx, &missing).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid pack loads and dispatches all 5 kernels.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = load(&ctx, &valid).unwrap();
        let stream = ctx.stream().unwrap();
        let logits = ctx.allocate::<u16>(5 * 1793).unwrap();
        let ids = ctx.allocate::<i32>(5 * 10).unwrap();
        let weights = ctx.allocate::<f32>(5 * 10).unwrap();
        mock::clear_launches();
        backend
            .launch_router_top10(&stream, logits.as_arg(), 1793, &ids, &weights, 5)
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].name, "router_top10_cuda");
        assert_eq!(launches[0].grid, [2, 1, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(
            launches[0].arguments,
            vec![logits.address(), ids.address(), weights.address(), 1793, 5,]
        );

        // Corrupt cubin fails with KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("router_top10.cubin"), b"corrupted bytes").unwrap();
        let err = load(&ctx, &corrupt).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Missing cubin fails with Io.
        let no_cubin = TempDir::new("nocubin");
        write_mock_pack(&no_cubin.0);
        std::fs::remove_file(no_cubin.0.join("router_top10.cubin")).unwrap();
        let err = load(&ctx, &no_cubin).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Wrong ABI argument type fails with KernelArgumentMismatch.
        let entries = mock_entries();
        let err = load_error(&ctx, &entries, "router_top10_cuda", |k| {
            argument(k, "logits_stride")["type"] = json!("i64")
        });
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(ref k) if k == "router_top10_cuda"),
            "{err}"
        );

        // Wrong grid fails with Manifest error.
        let err = load_error(&ctx, &entries, "silu_and_mul_strided_bf16", |k| {
            k["grid"] = json!("(M, 1, 1)")
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("silu_and_mul_strided_bf16") && msg.contains("grid")),
            "{err}"
        );

        // Wrong constexprs value fails with Manifest error.
        let err = load_error(&ctx, &entries, "router_top10_cuda", |k| {
            k["constexprs"]["E"] = json!(256)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("router_top10_cuda") && msg.contains("constexprs")),
            "{err}"
        );

        // Missing constexprs fails with Manifest error.
        let err = load_error(&ctx, &entries, "split_ba_bf16", |k| {
            k["constexprs"] = json!({"BA_WIDTH": 96})
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_ba_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Extra constexprs fails with Manifest error.
        let err = load_error(&ctx, &entries, "split_hc_down_bf16", |k| {
            k["constexprs"]["EXTRA"] = json!(1)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_hc_down_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Legacy 5-kernel pack without marlin_moe_align8_chunk256 still loads,
        // reports has_marlin_align_chunk256() == false, and errors cleanly if launched.
        let legacy = TempDir::new("legacy5");
        write_pack(&legacy.0, MOCK_CUBIN, entries[..5].to_vec());
        let legacy_backend = load(&ctx, &legacy).unwrap();
        assert!(!legacy_backend.has_marlin_align_chunk256());

        // 6-kernel pack exposes marlin_moe_align8_chunk256 with 8 warps (256 threads).
        assert!(backend.has_marlin_align_chunk256());
        let sorted = ctx.allocate::<i32>(6_144).unwrap();
        let blocks = ctx.allocate::<i32>(768).unwrap();
        let total = ctx.allocate::<i32>(1).unwrap();
        mock::clear_launches();
        backend
            .launch_marlin_align_chunk256(
                &stream,
                &[
                    ids.as_arg(),
                    sorted.as_arg(),
                    blocks.as_arg(),
                    total.as_arg(),
                    160i32.into(),
                    5_184i32.into(),
                    648i32.into(),
                ],
            )
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].name, ALIGN_CHUNK256_KERNEL);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(
            launches[0].arguments,
            vec![
                ids.address(),
                sorted.address(),
                blocks.address(),
                total.address(),
                160,
                5_184,
                648,
            ]
        );
    }

    #[test]
    fn load_accepts_9_and_11_entry_packs_and_launches_align64_and_fused_router() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let logits = ctx.allocate::<u16>(16 * 1800).unwrap();
        let ids = ctx.allocate::<i32>(2048 * 10).unwrap();
        let weights = ctx.allocate::<f32>(16 * 10).unwrap();
        let sorted = ctx.allocate::<i32>(65_536).unwrap();
        let blocks = ctx.allocate::<i32>(1_024).unwrap();
        let total = ctx.allocate::<i32>(1).unwrap();

        // 1. Legacy 5-entry and 6-entry packs report no fast align / no fused router.
        let pack5 = TempDir::new("compat5");
        write_pack(&pack5.0, MOCK_CUBIN, mock_entries()[..5].to_vec());
        let b5 = load(&ctx, &pack5).unwrap();
        assert!(!b5.has_marlin_align_chunk256());
        assert!(!b5.has_marlin_align_fast());
        assert!(!b5.has_fast_align_block(8));
        assert!(!b5.has_fast_align_block(64));
        assert_eq!(b5.fast_align_max_tokens(8), None);
        assert!(!b5.has_fused_router_align8());

        let pack6 = TempDir::new("compat6");
        write_mock_pack(&pack6.0);
        let b6 = load(&ctx, &pack6).unwrap();
        assert!(b6.has_marlin_align_chunk256());
        assert!(!b6.has_marlin_align_fast());
        assert!(!b6.has_fast_align_block(32));
        assert!(!b6.has_fused_router_align8());

        // 2. Legacy 9-entry pack (MAX_TOKENS=1024, blocks {8,16,32}) loads cleanly.
        let pack9 = TempDir::new("compat9");
        let mut entries9 = mock_entries();
        entries9.extend([
            mock_align_entry(ALIGN_FAST_8_KERNEL, 1024, 8, 32),
            mock_align_entry(ALIGN_FAST_16_KERNEL, 1024, 16, 32),
            mock_align_entry(ALIGN_FAST_32_KERNEL, 1024, 32, 32),
        ]);
        write_pack(&pack9.0, MOCK_CUBIN, entries9);

        let b9 = load(&ctx, &pack9).unwrap();
        assert!(b9.has_marlin_align_fast());
        assert!(b9.has_fast_align_block(8));
        assert!(b9.has_fast_align_block(16));
        assert!(b9.has_fast_align_block(32));
        assert!(!b9.has_fast_align_block(64));
        assert!(!b9.has_fast_align_block(128));
        assert_eq!(b9.fast_align_max_tokens(32), Some(1024));
        assert_eq!(b9.fast_align_max_tokens(64), None);
        assert!(!b9.has_fused_router_align8());

        b9.launch_fast_align(
            &stream, 32, &ids, &sorted, &blocks, &total, 1024, 26_624, 832,
        )
        .unwrap();
        let err = b9
            .launch_fast_align(
                &stream, 32, &ids, &sorted, &blocks, &total, 1025, 26_624, 832,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 1024 tokens"), "{err}");
        let err = b9
            .launch_fast_align(
                &stream, 64, &ids, &sorted, &blocks, &total, 512, 37_888, 592,
            )
            .unwrap_err();
        assert!(err.to_string().contains(ALIGN_FAST_64_KERNEL), "{err}");
        let err = b9
            .launch_fused_router_align8(
                &stream,
                FUSED_ROUTER_ALIGN8_KERNEL,
                logits.as_arg(),
                1800,
                &ids,
                &weights,
                &sorted,
                &blocks,
                &total,
                5,
                4096,
                512,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains(FUSED_ROUTER_ALIGN8_KERNEL),
            "{err}"
        );

        // 3. Full 11-entry pack (MAX_TOKENS=2048 for {8,16,32,64} + fused decode router+align8).
        let pack11 = TempDir::new("pack11");
        let mut entries11 = mock_entries();
        entries11.extend([
            mock_align_entry(ALIGN_FAST_8_KERNEL, 2048, 8, 32),
            mock_align_entry(ALIGN_FAST_16_KERNEL, 2048, 16, 32),
            mock_align_entry(ALIGN_FAST_32_KERNEL, 2048, 32, 32),
            mock_align_entry(ALIGN_FAST_64_KERNEL, 2048, 64, 32),
            mock_fused_router_entry(FUSED_ROUTER_ALIGN8_KERNEL, 16, 16),
        ]);
        write_pack(&pack11.0, MOCK_CUBIN, entries11.clone());

        let b11 = load(&ctx, &pack11).unwrap();
        assert!(b11.has_marlin_align_fast());
        for block_size in [8u32, 16, 32, 64] {
            assert!(b11.has_fast_align_block(block_size));
            assert_eq!(b11.fast_align_max_tokens(block_size), Some(2048));
        }
        assert!(b11.has_fused_router_align8());

        mock::clear_launches();
        b11.launch_fast_align(
            &stream, 32, &ids, &sorted, &blocks, &total, 2048, 36_864, 1_152,
        )
        .unwrap();
        b11.launch_fast_align(
            &stream, 64, &ids, &sorted, &blocks, &total, 2048, 52_736, 824,
        )
        .unwrap();
        b11.launch_fused_router_align8(
            &stream,
            FUSED_ROUTER_ALIGN8_KERNEL,
            logits.as_arg(),
            1800,
            &ids,
            &weights,
            &sorted,
            &blocks,
            &total,
            16,
            1_280,
            160,
        )
        .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 3);
        assert_eq!(launches[0].name, ALIGN_FAST_32_KERNEL);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [1024, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(
            launches[0].arguments,
            vec![
                ids.address(),
                sorted.address(),
                blocks.address(),
                total.address(),
                2048,
                36_864,
                1_152,
            ]
        );
        assert_eq!(launches[1].name, ALIGN_FAST_64_KERNEL);
        assert_eq!(launches[1].grid, [1, 1, 1]);
        assert_eq!(launches[1].block, [1024, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[2].name, FUSED_ROUTER_ALIGN8_KERNEL);
        assert_eq!(launches[2].grid, [1, 1, 1]);
        assert_eq!(launches[2].block, [512, 1, 1]);
        assert_eq!(launches[2].shared_memory_bytes, 0);

        // Token-bound guards reject > 2048 for fast align and > 16 for fused decode.
        let err = b11
            .launch_fast_align(
                &stream, 64, &ids, &sorted, &blocks, &total, 2049, 52_736, 824,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 2048 tokens"), "{err}");
        let err = b11
            .launch_fused_router_align8(
                &stream,
                FUSED_ROUTER_ALIGN8_KERNEL,
                logits.as_arg(),
                1800,
                &ids,
                &weights,
                &sorted,
                &blocks,
                &total,
                17,
                1_280,
                160,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 16 tokens"), "{err}");

        // Invalid align64 MAX_TOKENS (e.g. 1024 or 8192) or fused num_warps (e.g. 32) is rejected.
        let err = load_error(&ctx, &entries11, ALIGN_FAST_64_KERNEL, |k| {
            k["constexprs"]["MAX_TOKENS"] = json!(1024)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_64_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let err = load_error(&ctx, &entries11, ALIGN_FAST_64_KERNEL, |k| {
            k["constexprs"]["MAX_TOKENS"] = json!(8192)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_64_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let err = load_error(&ctx, &entries11, FUSED_ROUTER_ALIGN8_KERNEL, |k| {
            k["num_warps"] = json!(32)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(FUSED_ROUTER_ALIGN8_KERNEL) && msg.contains("launch config")),
            "{err}"
        );

        // 4. Wave Q15 11-entry pack (MAX_TOKENS=4096 for {8,16,32,64}) loads, launches up to
        //    4096 tokens, and rejects > 4096.
        let pack4096 = TempDir::new("pack4096");
        let mut entries4096 = entries11.clone();
        for align in &mut entries4096[6..=9] {
            align["constexprs"]["MAX_TOKENS"] = json!(4096);
        }
        write_pack(&pack4096.0, MOCK_CUBIN, entries4096.clone());
        let b4096 = load(&ctx, &pack4096).unwrap();
        for block_size in [8u32, 16, 32, 64] {
            assert!(b4096.has_fast_align_block(block_size));
            assert_eq!(b4096.fast_align_max_tokens(block_size), Some(4096));
        }
        let ids4096 = ctx.allocate::<i32>(4096 * 10).unwrap();
        let sorted4096 = ctx.allocate::<i32>(73_216).unwrap();
        let blocks4096 = ctx.allocate::<i32>(5_568).unwrap();
        mock::clear_launches();
        b4096
            .launch_fast_align(
                &stream,
                32,
                &ids4096,
                &sorted4096,
                &blocks4096,
                &total,
                3072,
                46_592,
                1_456,
            )
            .unwrap();
        b4096
            .launch_fast_align(
                &stream,
                64,
                &ids4096,
                &sorted4096,
                &blocks4096,
                &total,
                4096,
                73_216,
                1_144,
            )
            .unwrap();
        let launches4096 = mock::launches();
        assert_eq!(launches4096.len(), 2);
        assert_eq!(launches4096[0].name, ALIGN_FAST_32_KERNEL);
        assert_eq!(launches4096[0].arguments[4], 3072);
        assert_eq!(launches4096[1].name, ALIGN_FAST_64_KERNEL);
        assert_eq!(launches4096[1].arguments[4], 4096);
        let err = b4096
            .launch_fast_align(
                &stream,
                64,
                &ids4096,
                &sorted4096,
                &blocks4096,
                &total,
                4097,
                73_216,
                1_144,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 4096 tokens"), "{err}");

        // 5. Backward compatibility: 11-entry v6 pack reports no Wave D9 v2 kernels and errors cleanly.
        assert!(!b4096.has_fused_router_align8_m8_v2());
        assert!(!b4096.has_moe_reduce_shared_gate_v2());
        let err = b4096
            .launch_fused_router_align8(
                &stream,
                FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
                logits.as_arg(),
                1800,
                &ids,
                &weights,
                &sorted,
                &blocks,
                &total,
                7,
                4_096,
                512,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL),
            "{err}"
        );

        // 6. Wave D9 13-entry pack loads router_top10_align8_m8_v2_e512_k10 +
        //    moe_reduce_shared_gate_strided_bf16_v2, launches cleanly, and rejects > 8 tokens.
        let pack13 = TempDir::new("pack13");
        let mut entries13 = entries4096;
        entries13.extend([
            mock_fused_router_entry(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL, 8, 16),
            entry(
                MOE_REDUCE_SHARED_GATE_V2_KERNEL,
                MOE_REDUCE_STRIDED_ARGS,
                "(M, 10, 1)",
                1,
                json!({"H": 2560, "TOPK": 10, "BLOCK_H": 256, "VEC_WIDTH": 8}),
            ),
        ]);
        write_pack(&pack13.0, MOCK_CUBIN, entries13.clone());

        let b13 = load(&ctx, &pack13).unwrap();
        assert!(b13.has_fused_router_align8());
        assert!(b13.has_fused_router_align8_m8_v2());
        assert!(b13.has_moe_reduce_shared_gate_v2());

        let partial = ctx.allocate::<u16>(8 * 10 * 2560).unwrap();
        let shared = ctx.allocate::<u16>(8 * 2560).unwrap();
        let gate = ctx.allocate::<u16>(8 * 1800).unwrap();
        let out = ctx.allocate::<u16>(8 * 2560).unwrap();

        mock::clear_launches();
        b13.launch_fused_router_align8(
            &stream,
            FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
            logits.as_arg(),
            1800,
            &ids,
            &weights,
            &sorted,
            &blocks,
            &total,
            8,
            4_096,
            512,
        )
        .unwrap();
        b13.launch_moe_reduce_shared_gate_strided(
            &stream,
            MOE_REDUCE_SHARED_GATE_V2_KERNEL,
            &partial,
            &shared,
            gate.as_arg(),
            &out,
            1800,
            7,
        )
        .unwrap();
        let launches13 = mock::launches();
        assert_eq!(launches13.len(), 2);
        assert_eq!(launches13[0].name, FUSED_ROUTER_ALIGN8_M8_V2_KERNEL);
        assert_eq!(launches13[0].grid, [1, 1, 1]);
        assert_eq!(launches13[0].block, [512, 1, 1]);
        assert_eq!(launches13[0].shared_memory_bytes, 0);
        assert_eq!(launches13[0].arguments[6], 1800);
        assert_eq!(launches13[0].arguments[7], 8);
        assert_eq!(launches13[1].name, MOE_REDUCE_SHARED_GATE_V2_KERNEL);
        assert_eq!(launches13[1].grid, [7, 10, 1]);
        assert_eq!(launches13[1].block, [32, 1, 1]);
        assert_eq!(launches13[1].shared_memory_bytes, 0);
        assert_eq!(launches13[1].arguments[4], 1800);
        assert_eq!(launches13[1].arguments[5], 7);

        // Token-bound guard rejects > 8 tokens for router_top10_align8_m8_v2_e512_k10.
        let err = b13
            .launch_fused_router_align8(
                &stream,
                FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
                logits.as_arg(),
                1800,
                &ids,
                &weights,
                &sorted,
                &blocks,
                &total,
                9,
                4_096,
                512,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 8 tokens"), "{err}");

        // Invalid v2 constexprs or warps are rejected.
        let err = load_error(&ctx, &entries13, FUSED_ROUTER_ALIGN8_M8_V2_KERNEL, |k| {
            k["constexprs"]["MAX_TOKENS"] = json!(16)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let err = load_error(&ctx, &entries13, MOE_REDUCE_SHARED_GATE_V2_KERNEL, |k| {
            k["num_warps"] = json!(4)
        });
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(MOE_REDUCE_SHARED_GATE_V2_KERNEL) && msg.contains("launch config")),
            "{err}"
        );
    }

    #[test]
    fn ignores_retired_entries() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("retired");
        let mut entries = mock_entries_v17();
        let retired = |name| entry(name, &[], "(1, 1, 1)", 4, json!({}));
        entries.extend(
            [
                "moe_reduce_shared_gate_strided_bf16_v3",
                "bf16_pp_pack_cuda",
                "bf16_pp_unpack_cuda",
            ]
            .map(retired),
        );
        write_pack(&pack.0, MOCK_CUBIN, entries);
        let backend = load(&ctx, &pack).unwrap();
        for name in IGNORED_KERNELS {
            assert!(!backend.specs.contains_key(*name));
        }
    }

    #[test]
    fn w3b_router_symbols_resolve_only_for_their_enabled_feature() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("optional-w3b");
        write_mock_pack_v18(&pack.0);
        let baseline_lookups = mock_entries_v17().len();

        for (silu_reduce, ple_decode) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            mock::clear_calls();
            let backend = RouterCudaBackend::load_with_spec(
                &ctx,
                &pack.0,
                silu_reduce,
                ple_decode,
                QwenModelSpec::QWEN38_FLASH_NEXT,
            )
            .unwrap();
            assert_eq!(backend.has_silu_reduce_v2(), silu_reduce);
            assert_eq!(backend.has_ple_decode(), ple_decode);
            assert_eq!(
                mock::calls()
                    .into_iter()
                    .filter(|op| *op == mock::Operation::ModuleGetFunction)
                    .count(),
                baseline_lookups + 2 * (usize::from(silu_reduce) + usize::from(ple_decode)),
            );
        }
    }

    #[test]
    fn wave_v3_router_cuda_v17_pack_validates_and_launches() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // Legacy 6-entry pack reports no Wave V3 kernels.
        let legacy_dir = TempDir::new("v3_legacy");
        write_mock_pack(&legacy_dir.0);
        let legacy = load(&ctx, &legacy_dir).unwrap();
        assert!(!legacy.has_fast_align32_3072());
        assert!(!legacy.has_ple_short_conv_prefill());

        // Wave V3 v17 pack loads cleanly and exposes all 3 new kernels.
        let v17_dir = TempDir::new("v3_v17");
        write_mock_pack_v17(&v17_dir.0);
        let v17 = load(&ctx, &v17_dir).unwrap();
        assert!(v17.has_fast_align32_3072());
        assert!(v17.has_ple_short_conv_prefill());
        assert!(v17.has_fused_router_align8_m64_v2());

        // 1) 1-pass align32_fast3072: dispatches up to M=3072, rejects M=3073.
        let ids = ctx.allocate::<i32>(3072 * 10).unwrap();
        let sorted = ctx.allocate::<i32>(50_000).unwrap();
        let blocks = ctx.allocate::<i32>(1_600).unwrap();
        let total = ctx.allocate::<i32>(1).unwrap();
        mock::clear_launches();
        v17.launch_fast_align32_3072(&stream, &ids, &sorted, &blocks, &total, 3072, 46_592, 1_456)
            .unwrap();
        let err = v17
            .launch_fast_align32_3072(&stream, &ids, &sorted, &blocks, &total, 3073, 46_592, 1_456)
            .unwrap_err();
        assert!(err.to_string().contains("at most 3072 tokens"), "{err}");

        // 2) ple_short_conv_prefill_cuda: grid (cdiv(M, 8), 20, 1), block (128, 1, 1).
        let x = ctx.allocate::<u16>(64 * 10_240).unwrap();
        let w = ctx.allocate::<u16>(10_240 * 4).unwrap();
        let state = ctx.allocate::<u16>(9 * 10_240).unwrap();
        let resid = ctx.allocate::<u16>(64 * 10_240).unwrap();
        let state_indices = ctx.allocate::<i32>(5).unwrap();
        let token_request = ctx.allocate::<i32>(64).unwrap();
        let query_start = ctx.allocate::<i32>(2).unwrap();
        v17.launch_ple_short_conv_prefill(
            &stream,
            x.as_arg(),
            state.as_arg(),
            w.as_arg(),
            resid.as_arg(),
            resid.as_arg(),
            resid.as_arg(), // in-place aliasing allowed
            state_indices.as_arg(),
            token_request.as_arg(),
            query_start.as_arg(),
            64,
        )
        .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, ALIGN_FAST3072_32_KERNEL);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [1024, 1, 1]);
        assert_eq!(launches[1].name, PLE_SHORT_CONV_PREFILL_KERNEL);
        assert_eq!(launches[1].grid, [8, 20, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);

        // 3) Wave V5B router_top10_align8_m64_v2_e512_k10: dispatches M<=64, rejects M=65.
        let logits64 = ctx.allocate::<u16>(64 * 1800).unwrap();
        let weights64 = ctx.allocate::<f32>(64 * 10).unwrap();
        mock::clear_launches();
        v17.launch_fused_router_align8(
            &stream,
            FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
            logits64.as_arg(),
            1800,
            &ids,
            &weights64,
            &sorted,
            &blocks,
            &total,
            64,
            46_592,
            1_456,
        )
        .unwrap();
        let err = v17
            .launch_fused_router_align8(
                &stream,
                FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
                logits64.as_arg(),
                1800,
                &ids,
                &weights64,
                &sorted,
                &blocks,
                &total,
                65,
                46_592,
                1_456,
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most 64 tokens"), "{err}");
        let m64_launches = mock::launches();
        assert_eq!(m64_launches.len(), 1);
        assert_eq!(m64_launches[0].name, FUSED_ROUTER_ALIGN8_M64_V2_KERNEL);
        assert_eq!(m64_launches[0].grid, [1, 1, 1]);
        assert_eq!(m64_launches[0].block, [1024, 1, 1]);
        assert_eq!(m64_launches[0].arguments[6], 1800);
        assert_eq!(m64_launches[0].arguments[7], 64);
    }
}
