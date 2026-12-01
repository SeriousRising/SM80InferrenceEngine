//! Raw SM80 CUDA router and zero-copy strided MoE/split kernel backend (Unit P6b).
//!
//! Built with `tools/build_kernels.py --set router_cuda` from
//! `kernels/router_cuda/router_top10.cu` (`sm80-cuda-kernels/v1` manifest).
//! Loaded only when `--moe-zero-copy-overlap` is enabled.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};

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
pub(super) const MOE_REDUCE_SHARED_GATE_V3_KERNEL: &str = "moe_reduce_shared_gate_strided_bf16_v3";
pub(super) const EMBED_BROADCAST_PLE_FP8_LUT_KERNEL: &str = "embed_broadcast_ple_fp8_lut_cuda";
pub(super) const PLE_SHORT_CONV_PREFILL_KERNEL: &str = "ple_short_conv_prefill_cuda";
pub(super) const BF16_PP_PACK_KERNEL: &str = "bf16_pp_pack_cuda";
pub(super) const BF16_PP_UNPACK_KERNEL: &str = "bf16_pp_unpack_cuda";
pub(crate) const BF16_PP_BLOCK_ELEMS: usize = 128;

pub(crate) const fn bf16_pp_num_blocks(rows: usize, width: usize) -> usize {
    (rows * width) / BF16_PP_BLOCK_ELEMS
}

pub(crate) const fn bf16_pp_data_base_offset(num_blocks: usize) -> usize {
    16 + ((num_blocks * 4 + 7) & !7)
}

pub(crate) const fn bf16_pp_max_packed_bytes(rows: usize, width: usize) -> usize {
    let num_blocks = bf16_pp_num_blocks(rows, width);
    bf16_pp_data_base_offset(num_blocks) + num_blocks * 264
}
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

pub(crate) struct RouterCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> RouterCudaBackend<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        silu_reduce_v2_enabled: bool,
        ple_decode_enabled: bool,
    ) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "router_cuda kernel set must use sm80-cuda-kernels/v1 format".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        for name in KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "router_cuda kernel set is missing {name}"
                )));
            }
        }
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        for spec in specs.values() {
            match spec.name.as_str() {
                SILU_STRIDED_V2_KERNEL | MOE_REDUCE_SHARED_GATE_V4_KERNEL
                    if !silu_reduce_v2_enabled =>
                {
                    continue;
                }
                PLE_GATE_KERNEL | PLE_SHORT_CONV_DECODE_KERNEL if !ple_decode_enabled => continue,
                _ => {}
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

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

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_reduce_shared_gate_strided_v2(
        &self,
        stream: &Stream<'ctx>,
        partial: &DeviceBuffer<'ctx, u16>,
        shared: &DeviceBuffer<'ctx, u16>,
        shared_gate: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        shared_gate_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_moe_reduce_shared_gate_v2() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {MOE_REDUCE_SHARED_GATE_V2_KERNEL}; rebuild router_cuda for Wave D9 vectorized MoE reduce"
            )));
        }
        self.launch(
            stream,
            MOE_REDUCE_SHARED_GATE_V2_KERNEL,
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

    pub fn has_moe_reduce_shared_gate_v3(&self) -> bool {
        self.specs.contains_key(MOE_REDUCE_SHARED_GATE_V3_KERNEL)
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

    pub fn has_bf16_pp_pack(&self) -> bool {
        self.specs.contains_key(BF16_PP_PACK_KERNEL)
            && self.specs.contains_key(BF16_PP_UNPACK_KERNEL)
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

    pub fn launch_bf16_pp_pack(
        &self,
        stream: &Stream<'ctx>,
        src: KernelArg<'ctx, '_>,
        packed_buf: &DeviceBuffer<'ctx, u8>,
        num_blocks: u32,
        max_packed_bytes: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_bf16_pp_pack() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {BF16_PP_PACK_KERNEL}/{BF16_PP_UNPACK_KERNEL}; rebuild router_cuda for --pp-prefill-lossless-pack"
            )));
        }
        self.launch(
            stream,
            BF16_PP_PACK_KERNEL,
            num_blocks,
            &[
                src,
                packed_buf.as_arg(),
                (num_blocks as i32).into(),
                (max_packed_bytes as i32).into(),
            ],
        )
    }

    pub fn launch_bf16_pp_unpack(
        &self,
        stream: &Stream<'ctx>,
        packed_buf: &DeviceBuffer<'ctx, u8>,
        dst: KernelArg<'ctx, '_>,
        num_blocks: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_bf16_pp_pack() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {BF16_PP_PACK_KERNEL}/{BF16_PP_UNPACK_KERNEL}; rebuild router_cuda for --pp-prefill-lossless-pack"
            )));
        }
        self.launch(
            stream,
            BF16_PP_UNPACK_KERNEL,
            num_blocks,
            &[packed_buf.as_arg(), dst, (num_blocks as i32).into()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_reduce_shared_gate_strided_v3(
        &self,
        stream: &Stream<'ctx>,
        partial: &DeviceBuffer<'ctx, u16>,
        shared: &DeviceBuffer<'ctx, u16>,
        shared_gate: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        shared_gate_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_moe_reduce_shared_gate_v3() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {MOE_REDUCE_SHARED_GATE_V3_KERNEL}; rebuild router_cuda for Wave v16 MoE reduce v3"
            )));
        }
        self.launch(
            stream,
            MOE_REDUCE_SHARED_GATE_V3_KERNEL,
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

    pub fn launch_marlin_align_fast(
        &self,
        stream: &Stream<'ctx>,
        block_size: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let name = Self::fast_align_kernel_name(block_size)?;
        if !self.specs.contains_key(name) {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {name}; rebuild router_cuda for fast/large-chunk MoE alignment"
            )));
        }
        self.launch(stream, name, 1, arguments)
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
        self.launch_marlin_align_fast(
            stream,
            block_size,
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
        let Some(spec) = self.specs.get(FUSED_ROUTER_ALIGN8_KERNEL) else {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {FUSED_ROUTER_ALIGN8_KERNEL}; rebuild router_cuda for fused decode router+align8"
            )));
        };
        let max_tokens = spec
            .constexprs
            .get("MAX_TOKENS")
            .copied()
            .unwrap_or(FUSED_ROUTER_ALIGN8_MAX_TOKENS);
        if tokens > max_tokens {
            return Err(ExecutorError::Manifest(format!(
                "{FUSED_ROUTER_ALIGN8_KERNEL} supports at most {max_tokens} tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            FUSED_ROUTER_ALIGN8_KERNEL,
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

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fused_router_align8_m8_v2(
        &self,
        stream: &Stream<'ctx>,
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
        let Some(spec) = self.specs.get(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL) else {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {FUSED_ROUTER_ALIGN8_M8_V2_KERNEL}; rebuild router_cuda for Wave D9 fused router+align8 v2"
            )));
        };
        let max_tokens = spec
            .constexprs
            .get("MAX_TOKENS")
            .copied()
            .unwrap_or(FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS);
        if tokens > max_tokens {
            return Err(ExecutorError::Manifest(format!(
                "{FUSED_ROUTER_ALIGN8_M8_V2_KERNEL} supports at most {max_tokens} tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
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

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fused_router_align8_m64_v2(
        &self,
        stream: &Stream<'ctx>,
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
        let Some(spec) = self.specs.get(FUSED_ROUTER_ALIGN8_M64_V2_KERNEL) else {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {FUSED_ROUTER_ALIGN8_M64_V2_KERNEL}; rebuild router_cuda for Wave V5B batched fused router+align8 v2"
            )));
        };
        let max_tokens = spec
            .constexprs
            .get("MAX_TOKENS")
            .copied()
            .unwrap_or(FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS);
        if tokens > max_tokens {
            return Err(ExecutorError::Manifest(format!(
                "{FUSED_ROUTER_ALIGN8_M64_V2_KERNEL} supports at most {max_tokens} tokens, got {tokens}"
            )));
        }
        self.launch(
            stream,
            FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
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
        let spec = &self.specs[name];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        let grid = spec.grid.evaluate(GridVariables {
            m: tokens,
            b: tokens,
            n: 1,
        })?;
        stream.launch(
            &self.functions[name],
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            arguments,
        )?;
        Ok(())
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

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_grid_str, expected_consts, expected_warps): (
        &[(&str, &str)],
        &str,
        &[(&str, u32)],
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
            &[("E", 512), ("TOPK", 10), ("WARPS_PER_CTA", 4)],
            4,
        ),
        "silu_and_mul_strided_bf16" => (
            SILU_STRIDED_ARGS,
            "(M, 5, 1)",
            &[("N", 640), ("BLOCK_N", 128)],
            4,
        ),
        "moe_reduce_shared_gate_strided_bf16" => (
            MOE_REDUCE_STRIDED_ARGS,
            "(M, 10, 1)",
            &[("H", 2560), ("TOPK", 10), ("BLOCK_H", 256)],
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
            &[("BA_WIDTH", 96), ("HALF_WIDTH", 48)],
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
            &[
                ("DOWN_WIDTH", 336),
                ("LOWRANK_WIDTH", 320),
                ("INJECTION_WIDTH", 4),
            ],
            4,
        ),
        ALIGN_CHUNK256_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[("EXPERTS", 512), ("MAX_TOKENS", 256), ("MOE_BLOCK_SIZE", 8)],
            8,
        ),
        ALIGN_FAST_8_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 4096),
                ("MOE_BLOCK_SIZE", 8),
            ],
            32,
        ),
        ALIGN_FAST_16_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 4096),
                ("MOE_BLOCK_SIZE", 16),
            ],
            32,
        ),
        ALIGN_FAST_32_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 4096),
                ("MOE_BLOCK_SIZE", 32),
            ],
            32,
        ),
        ALIGN_FAST_64_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 4096),
                ("MOE_BLOCK_SIZE", 64),
            ],
            32,
        ),
        FUSED_ROUTER_ALIGN8_KERNEL => (
            FUSED_ROUTER_ALIGN8_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", FUSED_ROUTER_ALIGN8_MAX_TOKENS),
                ("MOE_BLOCK_SIZE", 8),
                ("TOPK", 10),
            ],
            16,
        ),
        FUSED_ROUTER_ALIGN8_M8_V2_KERNEL => (
            FUSED_ROUTER_ALIGN8_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS),
                ("MOE_BLOCK_SIZE", 8),
                ("TOPK", 10),
            ],
            16,
        ),
        FUSED_ROUTER_ALIGN8_M64_V2_KERNEL => (
            FUSED_ROUTER_ALIGN8_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS),
                ("MOE_BLOCK_SIZE", 8),
                ("TOPK", 10),
            ],
            32,
        ),
        MOE_REDUCE_SHARED_GATE_V2_KERNEL => (
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(M, 10, 1)",
            &[
                ("H", 2560),
                ("TOPK", 10),
                ("BLOCK_H", 256),
                ("VEC_WIDTH", 8),
            ],
            1,
        ),
        MOE_REDUCE_SHARED_GATE_V3_KERNEL => (
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 2), 5, 1)",
            &[("H", 2560), ("TOPK", 10), ("VEC_WIDTH", 8)],
            4,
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
            "(M, 5, 1)",
            &[("H", 2560), ("HC_STREAMS", 4), ("PLE_EMBED", 2560)],
            2,
        ),
        ALIGN_FAST3072_32_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 3072),
                ("MOE_BLOCK_SIZE", 32),
            ],
            32,
        ),
        SILU_STRIDED_V2_KERNEL => (
            SILU_STRIDED_ARGS,
            "(cdiv(M, 2), 1, 1)",
            &[("N", 640), ("VEC_WIDTH", 8)],
            5,
        ),
        MOE_REDUCE_SHARED_GATE_V4_KERNEL => (
            MOE_REDUCE_STRIDED_ARGS,
            "(M, 2, 1)",
            &[("H", 2560), ("TOPK", 10), ("VEC_WIDTH", 8)],
            5,
        ),
        PLE_GATE_KERNEL => (PLE_GATE_ARGS, "(M, 4, 1)", &[("H", 2560), ("HC", 4)], 4),
        PLE_SHORT_CONV_DECODE_KERNEL => (
            PLE_SHORT_CONV_DECODE_ARGS,
            "(B, 20, 1)",
            &[
                ("C", 10240),
                ("DILATION", 3),
                ("KERNEL_SIZE", 4),
                ("STATE_LEN", 9),
                ("MAX_TOKENS", 8),
            ],
            4,
        ),
        PLE_SHORT_CONV_PREFILL_KERNEL => (
            &[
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
            ],
            "(cdiv(M, 8), 20, 1)",
            &[
                ("C", 10240),
                ("DILATION", 3),
                ("KERNEL_SIZE", 4),
                ("STATE_LEN", 9),
                ("TILE_T", 8),
            ],
            4,
        ),
        BF16_PP_PACK_KERNEL => (
            &[
                ("src", "*bf16"),
                ("packed_buf", "*u8"),
                ("num_blocks", "i32"),
                ("max_packed_bytes", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            &[("BLOCK_ELEMS", BF16_PP_BLOCK_ELEMS as u32)],
            4,
        ),
        BF16_PP_UNPACK_KERNEL => (
            &[
                ("packed_buf", "*u8"),
                ("dst", "*bf16"),
                ("num_blocks", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            &[("BLOCK_ELEMS", BF16_PP_BLOCK_ELEMS as u32)],
            4,
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown router_cuda kernel {}",
                spec.name
            )));
        }
    };
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != expected_warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_constexprs: BTreeMap<String, u32> = expected_consts
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect();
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
    if spec.constexprs != expected_constexprs && !legacy_fast_align_ok {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda constexprs for {}: expected {expected_constexprs:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_with_align(directory, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_align(directory: &Path, include_align_chunk256: bool) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock router_top10 cubin";
    std::fs::write(directory.join("router_top10.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries = vec![
        (
            "router_top10_cuda",
            &[
                ("logits", "*bf16"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(cdiv(M, 4), 1, 1)",
            &[("E", 512u32), ("TOPK", 10), ("WARPS_PER_CTA", 4)][..],
            4u32,
        ),
        (
            "silu_and_mul_strided_bf16",
            &[
                ("x", "*bf16"),
                ("out", "*bf16"),
                ("row_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(M, 5, 1)",
            &[("N", 640u32), ("BLOCK_N", 128)][..],
            4u32,
        ),
        (
            "moe_reduce_shared_gate_strided_bf16",
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(M, 10, 1)",
            &[("H", 2560u32), ("TOPK", 10), ("BLOCK_H", 256)][..],
            4u32,
        ),
        (
            "split_ba_bf16",
            &[
                ("ba", "*bf16"),
                ("a", "*bf16"),
                ("b", "*bf16"),
                ("tokens", "i32"),
            ][..],
            "(cdiv(M, 4), 1, 1)",
            &[("BA_WIDTH", 96u32), ("HALF_WIDTH", 48)][..],
            4u32,
        ),
        (
            "split_hc_down_bf16",
            &[
                ("down", "*bf16"),
                ("lowrank", "*bf16"),
                ("injection", "*bf16"),
                ("tokens", "i32"),
            ][..],
            "(M, 1, 1)",
            &[
                ("DOWN_WIDTH", 336u32),
                ("LOWRANK_WIDTH", 320),
                ("INJECTION_WIDTH", 4),
            ][..],
            4u32,
        ),
    ];
    if include_align_chunk256 {
        entries.push((
            ALIGN_CHUNK256_KERNEL,
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512u32),
                ("MAX_TOKENS", 256),
                ("MOE_BLOCK_SIZE", 8),
            ][..],
            8u32,
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, grid, constexprs, num_warps)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in args.iter().enumerate() {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let mut consts_json = String::new();
        for (c_idx, (c_name, c_val)) in constexprs.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": {num_warps}, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"router_top10.cubin\", \"sha256\": \"{digest}\"}}"
        );
    }
    json.push_str("\n  ]\n}\n");
    std::fs::write(directory.join("manifest.json"), json).unwrap();
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v17(directory: &Path) {
    write_mock_pack(directory);
    let path = directory.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let digest = manifest["kernels"][0]["sha256"].clone();
    let chunk256 = manifest["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == ALIGN_CHUNK256_KERNEL)
        .unwrap()
        .clone();
    let kernels = manifest["kernels"].as_array_mut().unwrap();
    for (name, block_size) in [
        (ALIGN_FAST_8_KERNEL, 8u32),
        (ALIGN_FAST_16_KERNEL, 16),
        (ALIGN_FAST_32_KERNEL, 32),
        (ALIGN_FAST_64_KERNEL, 64),
    ] {
        let mut entry = chunk256.clone();
        entry["name"] = name.into();
        entry["entry_symbol"] = name.into();
        entry["num_warps"] = 32.into();
        entry["constexprs"]["MAX_TOKENS"] = 4096.into();
        entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
        kernels.push(entry);
    }
    let mut align3072 = chunk256;
    align3072["name"] = ALIGN_FAST3072_32_KERNEL.into();
    align3072["entry_symbol"] = ALIGN_FAST3072_32_KERNEL.into();
    align3072["num_warps"] = 32.into();
    align3072["constexprs"]["MAX_TOKENS"] = 3072.into();
    align3072["constexprs"]["MOE_BLOCK_SIZE"] = 32.into();
    kernels.push(align3072);

    let make_args = |args: &[(&str, &str)]| -> Vec<serde_json::Value> {
        args.iter()
            .map(|(n, t)| serde_json::json!({"name": n, "type": t}))
            .collect()
    };
    kernels.push(serde_json::json!({
        "name": PLE_SHORT_CONV_PREFILL_KERNEL,
        "entry_symbol": PLE_SHORT_CONV_PREFILL_KERNEL,
        "arguments": make_args(&[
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
        ]),
        "hidden_arguments": [],
        "constexprs": {
            "C": 10240,
            "DILATION": 3,
            "KERNEL_SIZE": 4,
            "STATE_LEN": 9,
            "TILE_T": 8
        },
        "num_warps": 4,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(cdiv(M, 8), 20, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    kernels.push(serde_json::json!({
        "name": BF16_PP_PACK_KERNEL,
        "entry_symbol": BF16_PP_PACK_KERNEL,
        "arguments": make_args(&[
            ("src", "*bf16"),
            ("packed_buf", "*u8"),
            ("num_blocks", "i32"),
            ("max_packed_bytes", "i32"),
        ]),
        "hidden_arguments": [],
        "constexprs": {
            "BLOCK_ELEMS": BF16_PP_BLOCK_ELEMS
        },
        "num_warps": 4,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(cdiv(M, 4), 1, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    kernels.push(serde_json::json!({
        "name": BF16_PP_UNPACK_KERNEL,
        "entry_symbol": BF16_PP_UNPACK_KERNEL,
        "arguments": make_args(&[
            ("packed_buf", "*u8"),
            ("dst", "*bf16"),
            ("num_blocks", "i32"),
        ]),
        "hidden_arguments": [],
        "constexprs": {
            "BLOCK_ELEMS": BF16_PP_BLOCK_ELEMS
        },
        "num_warps": 4,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(cdiv(M, 4), 1, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    kernels.push(serde_json::json!({
        "name": FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
        "entry_symbol": FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
        "arguments": make_args(FUSED_ROUTER_ALIGN8_ARGS),
        "hidden_arguments": [],
        "constexprs": {
            "EXPERTS": 512,
            "MAX_TOKENS": FUSED_ROUTER_ALIGN8_M64_V2_MAX_TOKENS,
            "MOE_BLOCK_SIZE": 8,
            "TOPK": 10
        },
        "num_warps": 32,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(1, 1, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    std::fs::write(&path, manifest.to_string()).unwrap();
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v18(directory: &Path) {
    write_mock_pack_v17(directory);
    let path = directory.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let kernels = manifest["kernels"].as_array_mut().unwrap();
    let template = kernels[0].clone();
    for (name, args, grid, warps, constexprs) in [
        (
            SILU_STRIDED_V2_KERNEL,
            SILU_STRIDED_ARGS,
            "(cdiv(M, 2), 1, 1)",
            5,
            serde_json::json!({"N": 640, "VEC_WIDTH": 8}),
        ),
        (
            MOE_REDUCE_SHARED_GATE_V4_KERNEL,
            MOE_REDUCE_STRIDED_ARGS,
            "(M, 2, 1)",
            5,
            serde_json::json!({"H": 2560, "TOPK": 10, "VEC_WIDTH": 8}),
        ),
        (
            PLE_GATE_KERNEL,
            PLE_GATE_ARGS,
            "(M, 4, 1)",
            4,
            serde_json::json!({"H": 2560, "HC": 4}),
        ),
        (
            PLE_SHORT_CONV_DECODE_KERNEL,
            PLE_SHORT_CONV_DECODE_ARGS,
            "(B, 20, 1)",
            4,
            serde_json::json!({"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4,
                               "STATE_LEN": 9, "MAX_TOKENS": 8}),
        ),
    ] {
        let mut entry = template.clone();
        entry["name"] = name.into();
        entry["entry_symbol"] = name.into();
        entry["grid"] = grid.into();
        entry["num_warps"] = warps.into();
        entry["constexprs"] = constexprs;
        entry["arguments"] = args
            .iter()
            .map(|(name, ty)| serde_json::json!({"name": name, "type": ty}))
            .collect();
        kernels.push(entry);
    }
    std::fs::write(&path, manifest.to_string()).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sm80-router-cuda-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn load_accepts_fast_align_entries_and_validates_their_launch_config() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("fast_align");
        write_mock_pack(&pack.0);
        let path = pack.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let entries = manifest["kernels"].as_array_mut().unwrap();
        let chunk256 = entries
            .iter()
            .find(|entry| entry["name"] == ALIGN_CHUNK256_KERNEL)
            .unwrap()
            .clone();
        let variants = [
            (ALIGN_FAST_8_KERNEL, 8),
            (ALIGN_FAST_16_KERNEL, 16),
            (ALIGN_FAST_32_KERNEL, 32),
        ];
        for (name, block_size) in variants {
            let mut entry = chunk256.clone();
            entry["name"] = name.into();
            entry["entry_symbol"] = name.into();
            entry["num_warps"] = 32.into();
            entry["constexprs"]["MAX_TOKENS"] = 1024.into();
            entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
            entries.push(entry);
        }
        std::fs::write(&path, manifest.to_string()).unwrap();
        let backend = RouterCudaBackend::load(&ctx, &pack.0, false, false).unwrap();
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

        manifest["kernels"][8]["num_warps"] = 8.into();
        std::fs::write(&path, manifest.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack.0, false, false)
            .err()
            .unwrap();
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
        let err = RouterCudaBackend::load(&ctx, &missing.0, false, false)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid pack loads and dispatches all 5 kernels.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = RouterCudaBackend::load(&ctx, &valid.0, false, false).unwrap();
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
        let err = RouterCudaBackend::load(&ctx, &corrupt.0, false, false)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Missing cubin fails with Io.
        let no_cubin = TempDir::new("nocubin");
        write_mock_pack(&no_cubin.0);
        std::fs::remove_file(no_cubin.0.join("router_top10.cubin")).unwrap();
        let err = RouterCudaBackend::load(&ctx, &no_cubin.0, false, false)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Wrong ABI argument type fails with KernelArgumentMismatch.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace(
                "\"logits_stride\", \"type\": \"i32\"",
                "\"logits_stride\", \"type\": \"i64\"",
            ),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_abi.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(ref k) if k == "router_top10_cuda"),
            "{err}"
        );

        // Wrong grid fails with Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replace("\"grid\": \"(M, 5, 1)\"", "\"grid\": \"(M, 1, 1)\""),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_grid.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("silu_and_mul_strided_bf16") && msg.contains("grid")),
            "{err}"
        );

        // Wrong constexprs value fails with Manifest error.
        let bad_const = TempDir::new("badconst");
        write_mock_pack(&bad_const.0);
        let manifest = std::fs::read_to_string(bad_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_const.0.join("manifest.json"),
            manifest.replace("\"E\": 512", "\"E\": 256"),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_const.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("router_top10_cuda") && msg.contains("constexprs")),
            "{err}"
        );

        // Missing constexprs fails with Manifest error.
        let missing_const = TempDir::new("missingconst");
        write_mock_pack(&missing_const.0);
        let manifest = std::fs::read_to_string(missing_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            missing_const.0.join("manifest.json"),
            manifest.replace("\"BA_WIDTH\": 96, \"HALF_WIDTH\": 48", "\"BA_WIDTH\": 96"),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &missing_const.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_ba_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Extra constexprs fails with Manifest error.
        let extra_const = TempDir::new("extraconst");
        write_mock_pack(&extra_const.0);
        let manifest = std::fs::read_to_string(extra_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            extra_const.0.join("manifest.json"),
            manifest.replace(
                "\"INJECTION_WIDTH\": 4",
                "\"INJECTION_WIDTH\": 4, \"EXTRA\": 1",
            ),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &extra_const.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_hc_down_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Legacy 5-kernel pack without marlin_moe_align8_chunk256 still loads,
        // reports has_marlin_align_chunk256() == false, and errors cleanly if launched.
        let legacy = TempDir::new("legacy5");
        write_mock_pack_with_align(&legacy.0, false);
        let legacy_backend = RouterCudaBackend::load(&ctx, &legacy.0, false, false).unwrap();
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
        write_mock_pack_with_align(&pack5.0, false);
        let b5 = RouterCudaBackend::load(&ctx, &pack5.0, false, false).unwrap();
        assert!(!b5.has_marlin_align_chunk256());
        assert!(!b5.has_marlin_align_fast());
        assert!(!b5.has_fast_align_block(8));
        assert!(!b5.has_fast_align_block(64));
        assert_eq!(b5.fast_align_max_tokens(8), None);
        assert!(!b5.has_fused_router_align8());

        let pack6 = TempDir::new("compat6");
        write_mock_pack(&pack6.0);
        let b6 = RouterCudaBackend::load(&ctx, &pack6.0, false, false).unwrap();
        assert!(b6.has_marlin_align_chunk256());
        assert!(!b6.has_marlin_align_fast());
        assert!(!b6.has_fast_align_block(32));
        assert!(!b6.has_fused_router_align8());

        // 2. Legacy 9-entry pack (MAX_TOKENS=1024, blocks {8,16,32}) loads cleanly.
        let pack9 = TempDir::new("compat9");
        write_mock_pack(&pack9.0);
        let path9 = pack9.0.join("manifest.json");
        let mut manifest9: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path9).unwrap()).unwrap();
        let chunk256 = manifest9["kernels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["name"] == ALIGN_CHUNK256_KERNEL)
            .unwrap()
            .clone();
        for (name, block_size) in [
            (ALIGN_FAST_8_KERNEL, 8u32),
            (ALIGN_FAST_16_KERNEL, 16),
            (ALIGN_FAST_32_KERNEL, 32),
        ] {
            let mut entry = chunk256.clone();
            entry["name"] = name.into();
            entry["entry_symbol"] = name.into();
            entry["num_warps"] = 32.into();
            entry["constexprs"]["MAX_TOKENS"] = 1024.into();
            entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
            manifest9["kernels"].as_array_mut().unwrap().push(entry);
        }
        std::fs::write(&path9, manifest9.to_string()).unwrap();

        let b9 = RouterCudaBackend::load(&ctx, &pack9.0, false, false).unwrap();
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
        write_mock_pack(&pack11.0);
        let path11 = pack11.0.join("manifest.json");
        let mut manifest11: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path11).unwrap()).unwrap();
        let digest = manifest11["kernels"][0]["sha256"].clone();
        for (name, block_size) in [
            (ALIGN_FAST_8_KERNEL, 8u32),
            (ALIGN_FAST_16_KERNEL, 16),
            (ALIGN_FAST_32_KERNEL, 32),
            (ALIGN_FAST_64_KERNEL, 64),
        ] {
            let mut entry = chunk256.clone();
            entry["name"] = name.into();
            entry["entry_symbol"] = name.into();
            entry["num_warps"] = 32.into();
            entry["constexprs"]["MAX_TOKENS"] = 2048.into();
            entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
            manifest11["kernels"].as_array_mut().unwrap().push(entry);
        }
        let fused_args: Vec<serde_json::Value> = FUSED_ROUTER_ALIGN8_ARGS
            .iter()
            .map(|(n, t)| serde_json::json!({"name": n, "type": t}))
            .collect();
        manifest11["kernels"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "name": FUSED_ROUTER_ALIGN8_KERNEL,
                "entry_symbol": FUSED_ROUTER_ALIGN8_KERNEL,
                "arguments": fused_args,
                "hidden_arguments": [],
                "constexprs": {
                    "EXPERTS": 512,
                    "MAX_TOKENS": 16,
                    "MOE_BLOCK_SIZE": 8,
                    "TOPK": 10
                },
                "num_warps": 16,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(1, 1, 1)",
                "cubin": "router_top10.cubin",
                "sha256": digest
            }));
        std::fs::write(&path11, manifest11.to_string()).unwrap();

        let b11 = RouterCudaBackend::load(&ctx, &pack11.0, false, false).unwrap();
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
        let mut bad_align64 = manifest11.clone();
        bad_align64["kernels"][9]["constexprs"]["MAX_TOKENS"] = 1024.into();
        std::fs::write(&path11, bad_align64.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack11.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_64_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let mut bad_align64_8k = manifest11.clone();
        bad_align64_8k["kernels"][9]["constexprs"]["MAX_TOKENS"] = 8192.into();
        std::fs::write(&path11, bad_align64_8k.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack11.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_64_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let mut bad_fused = manifest11.clone();
        bad_fused["kernels"][10]["num_warps"] = 32.into();
        std::fs::write(&path11, bad_fused.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack11.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(FUSED_ROUTER_ALIGN8_KERNEL) && msg.contains("launch config")),
            "{err}"
        );

        // 4. Wave Q15 11-entry pack (MAX_TOKENS=4096 for {8,16,32,64}) loads, launches up to
        //    4096 tokens, and rejects > 4096.
        let mut manifest4096 = manifest11.clone();
        for idx in 6..=9 {
            manifest4096["kernels"][idx]["constexprs"]["MAX_TOKENS"] = 4096.into();
        }
        std::fs::write(&path11, manifest4096.to_string()).unwrap();
        let b4096 = RouterCudaBackend::load(&ctx, &pack11.0, false, false).unwrap();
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
            .launch_fused_router_align8_m8_v2(
                &stream,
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
        let mut manifest13 = manifest4096.clone();
        let reduce_args = manifest13["kernels"][2]["arguments"].clone();
        manifest13["kernels"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "name": FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
                "entry_symbol": FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
                "arguments": fused_args,
                "hidden_arguments": [],
                "constexprs": {
                    "EXPERTS": 512,
                    "MAX_TOKENS": 8,
                    "MOE_BLOCK_SIZE": 8,
                    "TOPK": 10
                },
                "num_warps": 16,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(1, 1, 1)",
                "cubin": "router_top10.cubin",
                "sha256": digest
            }));
        manifest13["kernels"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "name": MOE_REDUCE_SHARED_GATE_V2_KERNEL,
                "entry_symbol": MOE_REDUCE_SHARED_GATE_V2_KERNEL,
                "arguments": reduce_args,
                "hidden_arguments": [],
                "constexprs": {
                    "H": 2560,
                    "TOPK": 10,
                    "BLOCK_H": 256,
                    "VEC_WIDTH": 8
                },
                "num_warps": 1,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(M, 10, 1)",
                "cubin": "router_top10.cubin",
                "sha256": digest
            }));
        std::fs::write(&path11, manifest13.to_string()).unwrap();

        let b13 = RouterCudaBackend::load(&ctx, &pack11.0, false, false).unwrap();
        assert!(b13.has_fused_router_align8());
        assert!(b13.has_fused_router_align8_m8_v2());
        assert!(b13.has_moe_reduce_shared_gate_v2());

        let partial = ctx.allocate::<u16>(8 * 10 * 2560).unwrap();
        let shared = ctx.allocate::<u16>(8 * 2560).unwrap();
        let gate = ctx.allocate::<u16>(8 * 1800).unwrap();
        let out = ctx.allocate::<u16>(8 * 2560).unwrap();

        mock::clear_launches();
        b13.launch_fused_router_align8_m8_v2(
            &stream,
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
        b13.launch_moe_reduce_shared_gate_strided_v2(
            &stream,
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
            .launch_fused_router_align8_m8_v2(
                &stream,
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
        let mut bad_v2 = manifest13.clone();
        bad_v2["kernels"][11]["constexprs"]["MAX_TOKENS"] = 16.into();
        std::fs::write(&path11, bad_v2.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack11.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(FUSED_ROUTER_ALIGN8_M8_V2_KERNEL) && msg.contains("constexprs")),
            "{err}"
        );

        let mut bad_reduce_v2 = manifest13.clone();
        bad_reduce_v2["kernels"][12]["num_warps"] = 4.into();
        std::fs::write(&path11, bad_reduce_v2.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack11.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(MOE_REDUCE_SHARED_GATE_V2_KERNEL) && msg.contains("launch config")),
            "{err}"
        );
    }

    #[test]
    fn w3b_router_symbols_resolve_only_for_their_enabled_feature() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("optional-w3b");
        write_mock_pack_v17(&pack.0);
        let path = pack.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let kernels = manifest["kernels"].as_array_mut().unwrap();
        let baseline_lookups = kernels.len();
        let template = kernels[0].clone();
        for (name, args, grid, warps, constexprs) in [
            (
                SILU_STRIDED_V2_KERNEL,
                SILU_STRIDED_ARGS,
                "(cdiv(M, 2), 1, 1)",
                5,
                serde_json::json!({"N": 640, "VEC_WIDTH": 8}),
            ),
            (
                MOE_REDUCE_SHARED_GATE_V4_KERNEL,
                MOE_REDUCE_STRIDED_ARGS,
                "(M, 2, 1)",
                5,
                serde_json::json!({"H": 2560, "TOPK": 10, "VEC_WIDTH": 8}),
            ),
            (
                PLE_GATE_KERNEL,
                PLE_GATE_ARGS,
                "(M, 4, 1)",
                4,
                serde_json::json!({"H": 2560, "HC": 4}),
            ),
            (
                PLE_SHORT_CONV_DECODE_KERNEL,
                PLE_SHORT_CONV_DECODE_ARGS,
                "(B, 20, 1)",
                4,
                serde_json::json!({"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4,
                                   "STATE_LEN": 9, "MAX_TOKENS": 8}),
            ),
        ] {
            let mut entry = template.clone();
            entry["name"] = name.into();
            entry["entry_symbol"] = name.into();
            entry["grid"] = grid.into();
            entry["num_warps"] = warps.into();
            entry["constexprs"] = constexprs;
            entry["arguments"] = args
                .iter()
                .map(|(name, ty)| serde_json::json!({"name": name, "type": ty}))
                .collect();
            kernels.push(entry);
        }
        std::fs::write(path, manifest.to_string()).unwrap();

        for (silu_reduce, ple_decode) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            mock::clear_calls();
            let backend = RouterCudaBackend::load(&ctx, &pack.0, silu_reduce, ple_decode).unwrap();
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
        let legacy = RouterCudaBackend::load(&ctx, &legacy_dir.0, false, false).unwrap();
        assert!(!legacy.has_fast_align32_3072());
        assert!(!legacy.has_ple_short_conv_prefill());
        assert!(!legacy.has_bf16_pp_pack());

        // Wave V3 v17 pack loads cleanly and exposes all 4 new kernels.
        let v17_dir = TempDir::new("v3_v17");
        write_mock_pack_v17(&v17_dir.0);
        let v17 = RouterCudaBackend::load(&ctx, &v17_dir.0, false, false).unwrap();
        assert!(v17.has_fast_align32_3072());
        assert!(v17.has_ple_short_conv_prefill());
        assert!(v17.has_bf16_pp_pack());
        assert!(v17.has_fused_router_align8_m64_v2());

        // Sizing helpers match the exact BF16 exponent-delta stream layout.
        assert_eq!(bf16_pp_num_blocks(0, 10_240), 0);
        assert_eq!(bf16_pp_num_blocks(1, 128), 1);
        assert_eq!(bf16_pp_num_blocks(1, 10_240), 80);
        assert_eq!(bf16_pp_data_base_offset(80), 16 + 80 * 4);
        assert_eq!(bf16_pp_data_base_offset(81), 16 + 82 * 4); // 8B aligned
        assert_eq!(bf16_pp_max_packed_bytes(1, 10_240), 16 + 80 * 4 + 80 * 264);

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

        // 3) bf16_pp_pack_cuda + bf16_pp_unpack_cuda: grid (cdiv(num_blocks, 4), 1, 1), block (128, 1, 1).
        let num_blocks = bf16_pp_num_blocks(16, 10_240) as u32;
        let max_bytes = bf16_pp_max_packed_bytes(16, 10_240);
        let packed = ctx.allocate::<u8>(max_bytes).unwrap();
        v17.launch_bf16_pp_pack(&stream, x.as_arg(), &packed, num_blocks, max_bytes as u32)
            .unwrap();
        v17.launch_bf16_pp_unpack(&stream, &packed, resid.as_arg(), num_blocks)
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 4);
        assert_eq!(launches[0].name, ALIGN_FAST3072_32_KERNEL);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [1024, 1, 1]);
        assert_eq!(launches[1].name, PLE_SHORT_CONV_PREFILL_KERNEL);
        assert_eq!(launches[1].grid, [8, 20, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[2].name, BF16_PP_PACK_KERNEL);
        assert_eq!(launches[2].grid, [320, 1, 1]);
        assert_eq!(launches[2].block, [128, 1, 1]);
        assert_eq!(launches[3].name, BF16_PP_UNPACK_KERNEL);
        assert_eq!(launches[3].grid, [320, 1, 1]);
        assert_eq!(launches[3].block, [128, 1, 1]);

        // 4) Wave V5B router_top10_align8_m64_v2_e512_k10: dispatches M<=64, rejects M=65.
        let logits64 = ctx.allocate::<u16>(64 * 1800).unwrap();
        let weights64 = ctx.allocate::<f32>(64 * 10).unwrap();
        mock::clear_launches();
        v17.launch_fused_router_align8_m64_v2(
            &stream,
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
            .launch_fused_router_align8_m64_v2(
                &stream,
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
