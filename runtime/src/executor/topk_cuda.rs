//! Raw SM80 CUDA Split-V parallel `lm_topk` + fused `lm_argmax` backend
//! (`--fast-draft-sampling`).
//!
//! Sources live in `kernels/topk_cuda/lm_topk_splitv.cu` and compile with
//! `tools/build_kernels.py --set topk_cuda`.

use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig};
#[cfg(test)]
use crate::execution_package::sha256;

use super::manifest::{KernelManifest, KernelSpec};
#[cfg(test)]
use super::{HC_STREAMS, HIDDEN_SIZE};
use super::{ExecutorError, MAX_FLAT_ROWS, QwenModelSpec, sample};

pub(crate) const TOPK_FAST: usize = 20;
pub(crate) const PRESENCE_MASK_WORDS: usize = super::VOCAB_SIZE.div_ceil(32);
pub(crate) const MAX_PRESENCE_STEP_TOKENS: usize = 8;
pub(crate) const MAX_BATCH_TOPK_ROWS: usize = 64;
pub(crate) const SPLIT_KERNEL: &str = "lm_topk_split_cuda";
pub(crate) const MERGE_KERNEL: &str = "lm_topk_merge_cuda";
pub(crate) const SPLIT20_KERNEL: &str = "lm_topk20_split_cuda";
pub(crate) const MERGE20_KERNEL: &str = "lm_topk20_merge_cuda";
pub(crate) const SPLIT20_PENALIZED_KERNEL: &str = "lm_topk20_penalized_split_cuda";
pub(crate) const SPLIT20_PENALIZED_BATCH_KERNEL: &str = "lm_topk20_penalized_batch_split_cuda";
pub(crate) const MERGE20_PENALIZED_KERNEL: &str = "lm_topk20_penalized_merge_cuda";
pub(crate) const SPLIT20_PENALIZED_TREE_KERNEL: &str = "lm_topk20_penalized_tree_split_cuda";
pub(crate) const ARGMAX_SPLIT_KERNEL: &str = "lm_argmax_split_cuda";
pub(crate) const ARGMAX_MERGE_KERNEL: &str = "lm_argmax_merge_cuda";
pub(crate) const CHAIN_LINK_KERNEL: &str = "mtp_chain_step_link_cuda";
pub(crate) const CHAIN_LINK_V2_KERNEL: &str = "mtp_chain_step_link_v2_cuda";
pub(crate) const CHAIN_LINK_V3_KERNEL: &str = "mtp_chain_step_link_v3_cuda";
pub(crate) const CHAIN_LINK_V4_KERNEL: &str = "mtp_chain_step_link_v4_cuda";
pub(crate) const GATHER_LAST_ROWS_KERNEL: &str = "mtp_gather_last_rows_cuda";
pub(crate) const CHAIN_LINK_BATCH_KERNEL: &str = "mtp_chain_step_link_batch_cuda";

const REQUIRED_KERNEL_NAMES: [&str; 2] = [SPLIT_KERNEL, MERGE_KERNEL];
const TOPK20_KERNEL_NAMES: [&str; 2] = [SPLIT20_KERNEL, MERGE20_KERNEL];
const PENALIZED_TOPK20_KERNEL_NAMES: [&str; 2] =
    [SPLIT20_PENALIZED_KERNEL, MERGE20_PENALIZED_KERNEL];
const ARGMAX_KERNEL_NAMES: [&str; 2] = [ARGMAX_SPLIT_KERNEL, ARGMAX_MERGE_KERNEL];
pub(crate) const MAX_SPLITS: usize = 64;
// The fixed-width kernels in lm_topk_splitv.cu read 16 logits per thread.
const LOGITS_PER_SPLIT: usize = 256 * 16;

pub(crate) fn fixed_topk_splits(vocab_rows: usize, target: u32) -> u32 {
    debug_assert!((1..=MAX_SPLITS * LOGITS_PER_SPLIT).contains(&vocab_rows));
    let required = vocab_rows.div_ceil(LOGITS_PER_SPLIT) as u32;
    if target >= required {
        target
    } else {
        required.next_power_of_two()
    }
}

const SPLIT_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("V", "i32"),
];

const SPLIT20_PENALIZED_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
];

const SPLIT20_PENALIZED_TREE_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
    ("step_anc_mask_ptr", "*u32"),
];

const SPLIT20_PENALIZED_BATCH_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("row_to_slot_ptr", "*i32"),
    ("row_to_step_offset_ptr", "*i32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("vocab_words", "i32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
];

const GATHER_LAST_ROWS_ARGS: &[(&str, &str)] = &[
    ("streams_b_ptr", "*bf16"),
    ("pending_block_ptr", "*bf16"),
    ("pending_injection_ptr", "*bf16"),
    ("query_starts_ptr", "*i32"),
    ("out_streams_ptr", "*bf16"),
    ("out_block_ptr", "*bf16"),
    ("out_injection_ptr", "*bf16"),
];

const CHAIN_LINK_BATCH_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("init_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_starts_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("batch_size", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
    ("streams_a_ptr", "*bf16"),
    ("hidden_norm_weight_ptr", "*bf16"),
    ("hidden_norm_out_ptr", "*bf16"),
    ("eps", "fp32"),
];

const MERGE_ARGS: &[(&str, &str)] = &[
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_logits_ptr", "*fp32"),
    ("out_ids_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
];

const ARGMAX_MERGE_ARGS: &[(&str, &str)] = &[
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
];

const CHAIN_LINK_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
];

const CHAIN_LINK_V2_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
    ("absorb_last_row_ptr", "*i32"),
    ("streams_a_ptr", "*bf16"),
];

const CHAIN_LINK_V4_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
    ("absorb_last_row_ptr", "*i32"),
    ("streams_a_ptr", "*bf16"),
    ("hidden_norm_weight_ptr", "*bf16"),
    ("hidden_norm_out_ptr", "*bf16"),
    ("eps", "fp32"),
];

pub(crate) struct TopkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    part_keys: DeviceBuffer<'ctx, u64>,
    part_nan: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> TopkCudaBackend<'ctx> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        Self::load_with_spec(ctx, directory, QwenModelSpec::QWEN38_FLASH_NEXT)
    }

    pub fn load_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        manifest.validate_device(&ctx.device_info())?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec, &model)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "topk_cuda kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        for name in REQUIRED_KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "topk_cuda kernel set is missing {name}"
                )));
            }
        }
        let topk20_present = TOPK20_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if topk20_present != 0 && topk20_present != TOPK20_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete topk20 entries (need both split and merge)"
                    .to_owned(),
            ));
        }
        let penalized_topk20_present = PENALIZED_TOPK20_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if penalized_topk20_present != 0
            && penalized_topk20_present != PENALIZED_TOPK20_KERNEL_NAMES.len()
        {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete penalized topk20 entries (need both split and merge)"
                    .to_owned(),
            ));
        }
        if specs.contains_key(SPLIT20_PENALIZED_BATCH_KERNEL)
            && !specs.contains_key(MERGE20_PENALIZED_KERNEL)
        {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete batch penalized topk20 entries (need lm_topk20_penalized_merge_cuda)"
                    .to_owned(),
            ));
        }
        let argmax_present = ARGMAX_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if argmax_present != 0 && argmax_present != ARGMAX_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete argmax entries (need both split and merge)"
                    .to_owned(),
            ));
        }

        let mut functions = HashMap::new();
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        let part_keys = ctx.allocate(MAX_FLAT_ROWS * MAX_SPLITS * sample::TOP_K_MAX)?;
        let part_nan = ctx.allocate(MAX_FLAT_ROWS * MAX_SPLITS)?;
        Ok(Self {
            specs,
            functions,
            part_keys,
            part_nan,
        })
    }

    /// Select the Split-V factor for a sampled head step, or `None` when
    /// Triton's single-CTA-per-row kernel is already GPU-saturated.
    #[cfg(test)]
    pub fn splits_for_step(tokens: u32, vocab_rows: usize) -> Option<u32> {
        Self::splits_for_step_with_sms(tokens, vocab_rows, 74)
    }

    /// Cover every vocabulary entry even when fewer blocks would fill the GPU.
    pub fn splits_for_step_with_sms(
        tokens: u32,
        vocab_rows: usize,
        sm_count: u32,
    ) -> Option<u32> {
        let target = Self::argmax_splits_for_step_with_sms(tokens, vocab_rows, sm_count)?;
        Some(fixed_topk_splits(vocab_rows, target))
    }

    /// Argmax scans its entire split in a loop. Preserve its SM-aware grid
    /// even when more than 4096 entries belong to one block.
    pub fn argmax_splits_for_step_with_sms(
        tokens: u32,
        vocab_rows: usize,
        sm_count: u32,
    ) -> Option<u32> {
        let max_rows = if sm_count <= 80 {
            16
        } else {
            (sm_count / 4).clamp(16, MAX_BATCH_TOPK_ROWS as u32)
        };
        if tokens == 0
            || tokens > max_rows
            || !(1..=MAX_SPLITS * LOGITS_PER_SPLIT).contains(&vocab_rows)
        {
            return None;
        }
        if sm_count <= 80 {
            return Some(if vocab_rows <= 131_072 { 32 } else { 64 });
        }
        let max_useful = (vocab_rows.div_ceil(2048) as u32).clamp(2, MAX_SPLITS as u32);
        let raw = sm_count.saturating_mul(2).div_ceil(tokens).clamp(2, max_useful);
        Some(raw.next_power_of_two().min(MAX_SPLITS as u32))
    }

    /// Wave P4b (`--fast-batch-topk`): adaptive Split-V factor for `M = 1..=64`
    /// targeting `~64..160` CTAs on 74 SMs across `lm_argmax` and
    /// `lm_topk20_penalized_batch_split_cuda`.
    #[cfg(test)]
    pub fn batch_splits_for_step(tokens: u32, vocab_rows: usize) -> Option<u32> {
        Self::batch_splits_for_step_with_override(tokens, vocab_rows, None)
    }

    /// Wave v16 (`--batch-topk-splits N`): same as [`Self::batch_splits_for_step`]
    /// with an optional explicit split count override in `1..=MAX_SPLITS`.
    #[cfg(test)]
    pub fn batch_splits_for_step_with_override(
        tokens: u32,
        vocab_rows: usize,
        splits_override: Option<u32>,
    ) -> Option<u32> {
        Self::batch_splits_for_step_with_sms(tokens, vocab_rows, 74, splits_override)
    }

    /// Dynamic SM-aware adaptive Split-V factor for `M = 1..=64`.
    /// Preserves the exact 74-SM buckets on `<= 80` SMs and targets `sm_count * 2` CTAs
    /// (power-of-2 splits clamped to `1..=MAX_SPLITS`) on `108/122/126`-SM A100s.
    pub fn batch_splits_for_step_with_sms(
        tokens: u32,
        vocab_rows: usize,
        sm_count: u32,
        splits_override: Option<u32>,
    ) -> Option<u32> {
        if tokens == 0
            || tokens > MAX_BATCH_TOPK_ROWS as u32
            || vocab_rows == 0
            || vocab_rows > MAX_SPLITS * LOGITS_PER_SPLIT
        {
            return None;
        }
        if let Some(custom) = splits_override {
            return (1..=MAX_SPLITS as u32).contains(&custom).then_some(custom);
        }
        if sm_count <= 80 {
            let splits = match tokens {
                1 => {
                    if vocab_rows <= 131_072 {
                        32
                    } else {
                        64
                    }
                }
                2..=4 => 32,
                5..=8 => 16,
                9..=16 => 8,
                17..=40 => 4,
                41..=64 => 2,
                _ => unreachable!(),
            };
            return Some(splits);
        }
        let max_useful = (vocab_rows.div_ceil(2048) as u32).clamp(2, MAX_SPLITS as u32);
        let target = sm_count.saturating_mul(2);
        let needed = target.div_ceil(tokens).clamp(2, max_useful);
        Some(needed.next_power_of_two().min(MAX_SPLITS as u32))
    }

    pub fn split_function(&self) -> &Function<'ctx> {
        &self.functions[SPLIT_KERNEL]
    }

    pub fn split_config(&self, tokens: u32, splits: u32) -> LaunchConfig {
        let spec = &self.specs[SPLIT_KERNEL];
        LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn merge_function(&self) -> &Function<'ctx> {
        &self.functions[MERGE_KERNEL]
    }

    pub fn merge_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[MERGE_KERNEL];
        LaunchConfig::new(
            [tokens, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn has_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_KERNEL) && self.functions.contains_key(MERGE20_KERNEL)
    }

    pub fn split20_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(SPLIT20_KERNEL)
    }

    pub fn split20_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(SPLIT20_KERNEL)?;
        Some(LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn merge20_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(MERGE20_KERNEL)
    }

    pub fn merge20_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(MERGE20_KERNEL)?;
        Some(LaunchConfig::new(
            [tokens, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn has_penalized_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_PENALIZED_KERNEL)
            && self.functions.contains_key(MERGE20_PENALIZED_KERNEL)
    }

    #[cfg(test)]
    pub fn has_penalized_tree_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_PENALIZED_TREE_KERNEL)
            && self.functions.contains_key(MERGE20_PENALIZED_KERNEL)
    }

    pub fn split20_penalized_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(SPLIT20_PENALIZED_KERNEL)
    }

    pub fn split20_penalized_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(SPLIT20_PENALIZED_KERNEL)?;
        Some(LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn merge20_penalized_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(MERGE20_PENALIZED_KERNEL)
    }

    pub fn merge20_penalized_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(MERGE20_PENALIZED_KERNEL)?;
        Some(LaunchConfig::new(
            [tokens, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn has_penalized_batch_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_PENALIZED_BATCH_KERNEL)
            && self.functions.contains_key(MERGE20_PENALIZED_KERNEL)
    }

    pub fn split20_penalized_batch_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(SPLIT20_PENALIZED_BATCH_KERNEL)
    }

    pub fn split20_penalized_batch_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(SPLIT20_PENALIZED_BATCH_KERNEL)?;
        Some(LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn has_gather_last_rows(&self) -> bool {
        self.functions.contains_key(GATHER_LAST_ROWS_KERNEL)
    }

    pub fn gather_last_rows_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(GATHER_LAST_ROWS_KERNEL)
    }

    pub fn gather_last_rows_config(&self, batch: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(GATHER_LAST_ROWS_KERNEL)?;
        Some(LaunchConfig::new(
            [batch, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    #[cfg(test)]
    pub fn has_chain_link_batch(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_BATCH_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_batch_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(CHAIN_LINK_BATCH_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_batch_config(&self, batch: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_BATCH_KERNEL)?;
        Some(LaunchConfig::new(
            [batch, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn has_argmax(&self) -> bool {
        self.functions.contains_key(ARGMAX_SPLIT_KERNEL)
            && self.functions.contains_key(ARGMAX_MERGE_KERNEL)
    }

    pub fn argmax_split_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(ARGMAX_SPLIT_KERNEL)
    }

    pub fn argmax_split_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(ARGMAX_SPLIT_KERNEL)?;
        Some(LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn argmax_merge_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(ARGMAX_MERGE_KERNEL)
    }

    pub fn argmax_merge_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(ARGMAX_MERGE_KERNEL)?;
        Some(LaunchConfig::new(
            [tokens, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn part_keys_buffer(&self) -> &DeviceBuffer<'ctx, u64> {
        &self.part_keys
    }

    pub fn part_nan_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.part_nan
    }

    #[cfg(test)]
    pub fn has_chain_link(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_KERNEL)
    }

    #[cfg(test)]
    pub fn has_chain_link_v2(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_V2_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_v2_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(CHAIN_LINK_V2_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_v2_config(&self) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_V2_KERNEL)?;
        Some(LaunchConfig::new(
            [1, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    #[cfg(test)]
    pub fn has_chain_link_v3(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_V3_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_v3_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(CHAIN_LINK_V3_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_v3_config(&self) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_V3_KERNEL)?;
        Some(LaunchConfig::new(
            [1, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    #[cfg(test)]
    pub fn has_chain_link_v4(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_V4_KERNEL)
    }

    #[cfg(test)]
    pub fn chain_link_v4_config(&self) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_V4_KERNEL)?;
        Some(LaunchConfig::new(
            [1, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    #[cfg(test)]
    pub fn has_any_chain_link(&self) -> bool {
        self.has_chain_link()
            || self.has_chain_link_v2()
            || self.has_chain_link_v3()
            || self.has_chain_link_v4()
    }

    #[cfg(test)]
    pub fn has_device_indirected_chain_link(&self) -> bool {
        self.best_device_indirected_chain_link().is_some()
    }

    #[cfg(test)]
    pub fn best_device_indirected_chain_link(
        &self,
    ) -> Option<(&'static str, &Function<'ctx>, LaunchConfig)> {
        if let (Some(f), Some(cfg)) = (self.chain_link_v3_function(), self.chain_link_v3_config()) {
            Some((CHAIN_LINK_V3_KERNEL, f, cfg))
        } else if let (Some(f), Some(cfg)) =
            (self.chain_link_v2_function(), self.chain_link_v2_config())
        {
            Some((CHAIN_LINK_V2_KERNEL, f, cfg))
        } else {
            None
        }
    }
}

fn validate_spec(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_warps): (&[(&str, &str)], u32) = match spec.name.as_str() {
        SPLIT_KERNEL | SPLIT20_KERNEL | ARGMAX_SPLIT_KERNEL => (SPLIT_ARGS, 8),
        SPLIT20_PENALIZED_KERNEL => (SPLIT20_PENALIZED_ARGS, 8),
        SPLIT20_PENALIZED_TREE_KERNEL => (SPLIT20_PENALIZED_TREE_ARGS, 8),
        SPLIT20_PENALIZED_BATCH_KERNEL => (SPLIT20_PENALIZED_BATCH_ARGS, 8),
        MERGE_KERNEL | MERGE20_KERNEL | MERGE20_PENALIZED_KERNEL => (MERGE_ARGS, 8),
        ARGMAX_MERGE_KERNEL => (ARGMAX_MERGE_ARGS, 8),
        CHAIN_LINK_KERNEL => (CHAIN_LINK_ARGS, 4),
        CHAIN_LINK_V2_KERNEL | CHAIN_LINK_V3_KERNEL => (CHAIN_LINK_V2_ARGS, 4),
        CHAIN_LINK_V4_KERNEL => (CHAIN_LINK_V4_ARGS, 4),
        GATHER_LAST_ROWS_KERNEL => (GATHER_LAST_ROWS_ARGS, 4),
        CHAIN_LINK_BATCH_KERNEL => (CHAIN_LINK_BATCH_ARGS, 4),
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected topk_cuda kernel {other}"
            )));
        }
    };
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.num_warps != expected_warps {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps={expected_warps}, found {}",
            spec.name, spec.num_warps
        )));
    }
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 dynamic shared memory bytes, found {}",
            spec.name, spec.shared_memory_bytes
        )));
    }
    if spec.arguments.len() != expected_args.len()
        || spec
            .arguments
            .iter()
            .zip(expected_args)
            .any(|(actual, (name, kind))| actual.name != *name || actual.argument_type != *kind)
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: argument list does not match the topk_cuda ABI",
            spec.name
        )));
    }
    let get = |key: &str| -> Result<u32, ExecutorError> {
        spec.constexprs.get(key).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name))
        })
    };
    if matches!(
        spec.name.as_str(),
        CHAIN_LINK_KERNEL
            | CHAIN_LINK_V2_KERNEL
            | CHAIN_LINK_V3_KERNEL
            | CHAIN_LINK_V4_KERNEL
            | CHAIN_LINK_BATCH_KERNEL
    ) {
        if get("TOPK")? != sample::TOP_K_MAX as u32
            || get("HIDDEN_SIZE")? != model.hidden_size as u32
            || get("HC_STREAMS")? != model.hc_streams as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda chain-link geometry",
                spec.name
            )));
        }
    } else if spec.name == GATHER_LAST_ROWS_KERNEL {
        if get("HIDDEN_SIZE")? != model.hidden_size as u32
            || get("HC_STREAMS")? != model.hc_streams as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda gather geometry",
                spec.name
            )));
        }
    } else if matches!(
        spec.name.as_str(),
        ARGMAX_SPLIT_KERNEL | ARGMAX_MERGE_KERNEL
    ) {
        if get("MAX_SPLITS")? != MAX_SPLITS as u32 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda argmax geometry",
                spec.name
            )));
        }
    } else if matches!(
        spec.name.as_str(),
        SPLIT20_KERNEL
            | MERGE20_KERNEL
            | SPLIT20_PENALIZED_KERNEL
            | SPLIT20_PENALIZED_TREE_KERNEL
            | SPLIT20_PENALIZED_BATCH_KERNEL
            | MERGE20_PENALIZED_KERNEL
    ) {
        if get("TOPK")? != TOPK_FAST as u32 || get("MAX_SPLITS")? != MAX_SPLITS as u32 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda topk20 geometry",
                spec.name
            )));
        }
    } else if get("TOPK")? != sample::TOP_K_MAX as u32 || get("MAX_SPLITS")? != MAX_SPLITS as u32 {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported topk_cuda geometry",
            spec.name
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true, true, false, false, false, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v3(directory: &Path) {
    write_mock_pack_entries(directory, true, false, false, false, false, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v5(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, false, false, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v6(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, true, false, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v7(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, true, true, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v8(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, true, true, true, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_tree(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, true, true, true, true);
}

#[cfg(test)]
fn write_mock_pack_entries(
    directory: &Path,
    include_v1: bool,
    include_v2: bool,
    include_v5: bool,
    include_v6: bool,
    include_v7: bool,
    include_v8: bool,
    include_tree: bool,
) {
    let cubin = b"fake-topk-cuda-cubin";
    let hash: String = sha256(cubin)
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    std::fs::write(directory.join("lm_topk_splitv.cubin"), cubin).unwrap();
    let args_json = |items: &[(&str, &str)]| -> Vec<serde_json::Value> {
        items
            .iter()
            .map(|(name, kind)| serde_json::json!({ "name": name, "type": kind }))
            .collect()
    };
    let mut kernels = vec![
        serde_json::json!({
            "name": SPLIT_KERNEL,
            "entry_symbol": SPLIT_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": sample::TOP_K_MAX, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT_ARGS),
        }),
        serde_json::json!({
            "name": MERGE_KERNEL,
            "entry_symbol": MERGE_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "TOPK": sample::TOP_K_MAX, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(MERGE_ARGS),
        }),
    ];
    if include_v5 {
        kernels.push(serde_json::json!({
            "name": SPLIT20_KERNEL,
            "entry_symbol": SPLIT20_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": MERGE20_KERNEL,
            "entry_symbol": MERGE20_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(MERGE_ARGS),
        }));
    }
    if include_v1 {
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_KERNEL,
            "entry_symbol": CHAIN_LINK_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_ARGS),
        }));
    }
    if include_v2 {
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_V2_KERNEL,
            "entry_symbol": CHAIN_LINK_V2_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_V2_ARGS),
        }));
    }
    if include_v5 {
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_V3_KERNEL,
            "entry_symbol": CHAIN_LINK_V3_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_V2_ARGS),
        }));
    }
    if include_v6 {
        kernels.push(serde_json::json!({
            "name": ARGMAX_SPLIT_KERNEL,
            "entry_symbol": ARGMAX_SPLIT_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": ARGMAX_MERGE_KERNEL,
            "entry_symbol": ARGMAX_MERGE_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(ARGMAX_MERGE_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_V4_KERNEL,
            "entry_symbol": CHAIN_LINK_V4_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_V4_ARGS),
        }));
    }
    if include_v7 {
        kernels.push(serde_json::json!({
            "name": SPLIT20_PENALIZED_KERNEL,
            "entry_symbol": SPLIT20_PENALIZED_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT20_PENALIZED_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": MERGE20_PENALIZED_KERNEL,
            "entry_symbol": MERGE20_PENALIZED_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(MERGE_ARGS),
        }));
    }
    if include_v8 {
        kernels.push(serde_json::json!({
            "name": GATHER_LAST_ROWS_KERNEL,
            "entry_symbol": GATHER_LAST_ROWS_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 1, 1)",
            "constexprs": {
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(GATHER_LAST_ROWS_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_BATCH_KERNEL,
            "entry_symbol": CHAIN_LINK_BATCH_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_BATCH_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": SPLIT20_PENALIZED_BATCH_KERNEL,
            "entry_symbol": SPLIT20_PENALIZED_BATCH_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT20_PENALIZED_BATCH_ARGS),
        }));
    }
    if include_tree {
        kernels.push(serde_json::json!({
            "name": SPLIT20_PENALIZED_TREE_KERNEL,
            "entry_symbol": SPLIT20_PENALIZED_TREE_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT20_PENALIZED_TREE_ARGS),
        }));
    }
    let manifest = serde_json::json!({
        "format": "sm80-cuda-kernels/v1",
        "target": { "backend": "cuda", "architecture": 80, "warp_size": 32 },
        "kernels": kernels,
    });
    std::fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::TempDir;

    #[test]
    fn loads_v4_and_legacy_v3_packs_and_rejects_bad_v2_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v4 = TempDir::new("topk-cuda");
        write_mock_pack(&v4.0);
        let backend_v4 = TopkCudaBackend::load(&ctx, &v4.0).unwrap();
        assert!(backend_v4.has_chain_link());
        assert!(backend_v4.has_chain_link_v2());
        assert!(backend_v4.chain_link_v2_function().is_some());
        let cfg = backend_v4.chain_link_v2_config().unwrap();
        assert_eq!(cfg.grid, [1, 1, 1]);
        assert_eq!(cfg.block, [128, 1, 1]);
        assert_eq!(cfg.shared_memory_bytes, 0);

        let v3 = TempDir::new("topk-cuda");
        write_mock_pack_v3(&v3.0);
        let backend_v3 = TopkCudaBackend::load(&ctx, &v3.0).unwrap();
        assert!(backend_v3.has_chain_link());
        assert!(!backend_v3.has_chain_link_v2());
        assert!(backend_v3.chain_link_v2_function().is_none());
        assert!(backend_v3.chain_link_v2_config().is_none());

        // Corrupt v2 argument list in manifest -> rejected cleanly.
        let bad = TempDir::new("topk-cuda");
        write_mock_pack(&bad.0);
        let manifest_path = bad.0.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path)
            .unwrap()
            .replace("streams_a_ptr", "wrong_ptr");
        std::fs::write(&manifest_path, text).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(CHAIN_LINK_V2_KERNEL)
        ));
    }

    #[test]
    fn loads_v5_pack_and_rejects_incomplete_topk20_or_bad_v3_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v5 = TempDir::new("topk-cuda");
        write_mock_pack_v5(&v5.0);
        let backend_v5 = TopkCudaBackend::load(&ctx, &v5.0).unwrap();
        assert!(backend_v5.has_topk20());
        assert!(backend_v5.has_chain_link());
        assert!(backend_v5.has_chain_link_v2());
        assert!(backend_v5.has_chain_link_v3());
        assert!(backend_v5.has_any_chain_link());
        assert!(backend_v5.has_device_indirected_chain_link());
        let (best_name, _, best_cfg) = backend_v5.best_device_indirected_chain_link().unwrap();
        assert_eq!(best_name, CHAIN_LINK_V3_KERNEL);
        assert_eq!(best_cfg.grid, [1, 1, 1]);
        assert_eq!(best_cfg.block, [128, 1, 1]);
        assert_eq!(best_cfg.shared_memory_bytes, 0);
        assert_eq!(backend_v5.split20_config(2, 32).unwrap().grid, [32, 2, 1]);
        assert_eq!(backend_v5.merge20_config(2).unwrap().grid, [2, 1, 1]);

        // Legacy v4 pack stays 100% compatible and falls back to v2 + top-64.
        let v4 = TempDir::new("topk-cuda");
        write_mock_pack(&v4.0);
        let backend_v4 = TopkCudaBackend::load(&ctx, &v4.0).unwrap();
        assert!(!backend_v4.has_topk20());
        assert!(!backend_v4.has_chain_link_v3());
        assert!(backend_v4.has_device_indirected_chain_link());
        assert_eq!(
            backend_v4.best_device_indirected_chain_link().unwrap().0,
            CHAIN_LINK_V2_KERNEL
        );

        // Incomplete topk20 pair (split20 without merge20) must be rejected.
        let half = TempDir::new("topk-cuda");
        write_mock_pack_v5(&half.0);
        let manifest_path = half.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        parsed["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|k| k["name"] != MERGE20_KERNEL);
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &half.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains("incomplete topk20")
        ));

        // Bad TOPK constexpr on lm_topk20_split_cuda must be rejected.
        let bad_k = TempDir::new("topk-cuda");
        write_mock_pack_v5(&bad_k.0);
        let bad_k_path = bad_k.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_k_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == SPLIT20_KERNEL {
                k["constexprs"]["TOPK"] = serde_json::json!(64);
            }
        }
        std::fs::write(&bad_k_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_k.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(SPLIT20_KERNEL)
        ));

        // Corrupt v3 argument list -> rejected cleanly.
        let bad_v3 = TempDir::new("topk-cuda");
        write_mock_pack_v5(&bad_v3.0);
        let bad_v3_path = bad_v3.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_v3_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == CHAIN_LINK_V3_KERNEL {
                k["arguments"][23]["name"] = serde_json::json!("bad_streams");
            }
        }
        std::fs::write(&bad_v3_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_v3.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(CHAIN_LINK_V3_KERNEL)
        ));
    }

    #[test]
    fn wave_d10b_loads_v6_pack_and_rejects_incomplete_argmax_or_bad_v4_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v6 = TempDir::new("topk-cuda");
        write_mock_pack_v6(&v6.0);
        let backend_v6 = TopkCudaBackend::load(&ctx, &v6.0).unwrap();
        assert!(backend_v6.has_argmax());
        assert!(backend_v6.has_chain_link_v4());
        assert_eq!(
            backend_v6.argmax_split_config(7, 64).unwrap().grid,
            [64, 7, 1]
        );
        assert_eq!(backend_v6.argmax_merge_config(7).unwrap().grid, [7, 1, 1]);
        let v4_cfg = backend_v6.chain_link_v4_config().unwrap();
        assert_eq!(v4_cfg.grid, [1, 1, 1]);
        assert_eq!(v4_cfg.block, [128, 1, 1]);
        assert_eq!(v4_cfg.shared_memory_bytes, 0);

        // Legacy v5 pack stays 100% compatible with has_argmax() == false and has_chain_link_v4() == false.
        let v5 = TempDir::new("topk-cuda");
        write_mock_pack_v5(&v5.0);
        let backend_v5 = TopkCudaBackend::load(&ctx, &v5.0).unwrap();
        assert!(!backend_v5.has_argmax());
        assert!(!backend_v5.has_chain_link_v4());

        // Incomplete argmax pair (split without merge) must be rejected.
        let half = TempDir::new("topk-cuda");
        write_mock_pack_v6(&half.0);
        let half_path = half.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&half_path).unwrap()).unwrap();
        parsed["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|k| k["name"] != ARGMAX_MERGE_KERNEL);
        std::fs::write(&half_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &half.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains("incomplete argmax")
        ));

        // Corrupt v4 argument list -> rejected cleanly.
        let bad_v4 = TempDir::new("topk-cuda");
        write_mock_pack_v6(&bad_v4.0);
        let bad_v4_path = bad_v4.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_v4_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == CHAIN_LINK_V4_KERNEL {
                k["arguments"][26]["name"] = serde_json::json!("bad_eps");
            }
        }
        std::fs::write(&bad_v4_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_v4.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(CHAIN_LINK_V4_KERNEL)
        ));

        // Consistency invariant: a v4-only manifest (no v2/v3) has has_chain_link_v4() == true,
        // has_device_indirected_chain_link() == false, and best_device_indirected_chain_link() == None.
        let v4_only = TempDir::new("topk-cuda");
        write_mock_pack_v6(&v4_only.0);
        let v4_only_path = v4_only.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&v4_only_path).unwrap()).unwrap();
        parsed["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|k| k["name"] != CHAIN_LINK_V2_KERNEL && k["name"] != CHAIN_LINK_V3_KERNEL);
        std::fs::write(&v4_only_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        let backend_v4_only = TopkCudaBackend::load(&ctx, &v4_only.0).unwrap();
        assert!(backend_v4_only.has_chain_link_v4());
        assert!(!backend_v4_only.has_device_indirected_chain_link());
        assert!(
            backend_v4_only
                .best_device_indirected_chain_link()
                .is_none()
        );
        assert!(backend_v6.has_device_indirected_chain_link());
        assert_eq!(
            backend_v6.best_device_indirected_chain_link().unwrap().0,
            CHAIN_LINK_V3_KERNEL
        );
    }

    #[test]
    fn wave_d12_loads_v7_pack_and_rejects_incomplete_or_bad_penalized_topk20_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v7 = TempDir::new("topk-cuda");
        write_mock_pack_v7(&v7.0);
        let backend_v7 = TopkCudaBackend::load(&ctx, &v7.0).unwrap();
        assert!(backend_v7.has_penalized_topk20());
        assert!(backend_v7.has_topk20());
        assert!(backend_v7.has_argmax());
        assert!(backend_v7.has_chain_link_v4());
        let split_cfg = backend_v7.split20_penalized_config(5, 64).unwrap();
        assert_eq!(split_cfg.grid, [64, 5, 1]);
        assert_eq!(split_cfg.block, [256, 1, 1]);
        assert_eq!(split_cfg.shared_memory_bytes, 0);
        let merge_cfg = backend_v7.merge20_penalized_config(5).unwrap();
        assert_eq!(merge_cfg.grid, [5, 1, 1]);
        assert_eq!(merge_cfg.block, [256, 1, 1]);
        assert_eq!(merge_cfg.shared_memory_bytes, 0);

        // Legacy v6 pack stays 100% compatible with has_penalized_topk20() == false.
        let v6 = TempDir::new("topk-cuda");
        write_mock_pack_v6(&v6.0);
        let backend_v6 = TopkCudaBackend::load(&ctx, &v6.0).unwrap();
        assert!(!backend_v6.has_penalized_topk20());
        assert!(backend_v6.split20_penalized_function().is_none());
        assert!(backend_v6.merge20_penalized_function().is_none());

        // Incomplete penalized topk20 pair (split without merge) must be rejected.
        let half = TempDir::new("topk-cuda");
        write_mock_pack_v7(&half.0);
        let half_path = half.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&half_path).unwrap()).unwrap();
        parsed["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|k| k["name"] != MERGE20_PENALIZED_KERNEL);
        std::fs::write(&half_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &half.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains("incomplete penalized topk20")
        ));

        // Corrupt penalized split argument list -> rejected cleanly.
        let bad_args = TempDir::new("topk-cuda");
        write_mock_pack_v7(&bad_args.0);
        let bad_args_path = bad_args.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_args_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == SPLIT20_PENALIZED_KERNEL {
                k["arguments"][5]["name"] = serde_json::json!("bad_penalty_ptr");
            }
        }
        std::fs::write(&bad_args_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_args.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(SPLIT20_PENALIZED_KERNEL)
        ));

        // Bad TOPK constexpr on penalized split -> rejected cleanly.
        let bad_k = TempDir::new("topk-cuda");
        write_mock_pack_v7(&bad_k.0);
        let bad_k_path = bad_k.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_k_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == SPLIT20_PENALIZED_KERNEL {
                k["constexprs"]["TOPK"] = serde_json::json!(64);
            }
        }
        std::fs::write(&bad_k_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_k.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(SPLIT20_PENALIZED_KERNEL)
        ));
    }

    #[test]
    fn loads_optional_penalized_tree_topk20_and_keeps_v7_compat() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let tree_dir = TempDir::new("topk-cuda");
        write_mock_pack_with_tree(&tree_dir.0);
        let backend = TopkCudaBackend::load(&ctx, &tree_dir.0).unwrap();
        assert!(backend.has_penalized_topk20());
        assert!(backend.has_penalized_tree_topk20());
        assert!(backend.has_penalized_batch_topk20());

        let v7_dir = TempDir::new("topk-cuda");
        write_mock_pack_v7(&v7_dir.0);
        let legacy = TopkCudaBackend::load(&ctx, &v7_dir.0).unwrap();
        assert!(legacy.has_penalized_topk20());
        assert!(!legacy.has_penalized_tree_topk20());
    }

    #[test]
    fn wave_p4_loads_v8_pack_preserves_v7_compat_and_validates_batch_splits() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v8 = TempDir::new("topk-cuda");
        write_mock_pack_v8(&v8.0);
        let backend_v8 = TopkCudaBackend::load(&ctx, &v8.0).unwrap();
        assert!(backend_v8.has_gather_last_rows());
        assert!(backend_v8.has_chain_link_batch());
        assert!(backend_v8.has_penalized_batch_topk20());
        assert!(backend_v8.has_penalized_topk20());
        assert!(backend_v8.has_argmax());
        assert_eq!(
            backend_v8.gather_last_rows_config(8).unwrap().grid,
            [8, 1, 1]
        );
        assert_eq!(
            backend_v8.gather_last_rows_config(8).unwrap().block,
            [128, 1, 1]
        );
        assert_eq!(
            backend_v8.chain_link_batch_config(8).unwrap().grid,
            [8, 1, 1]
        );
        assert_eq!(
            backend_v8.chain_link_batch_config(8).unwrap().block,
            [128, 1, 1]
        );
        assert_eq!(
            backend_v8
                .split20_penalized_batch_config(40, 4)
                .unwrap()
                .grid,
            [4, 40, 1]
        );
        assert_eq!(
            backend_v8
                .split20_penalized_batch_config(40, 4)
                .unwrap()
                .block,
            [256, 1, 1]
        );

        // Legacy v7 pack stays 100% compatible with v8 capabilities false.
        let v7 = TempDir::new("topk-cuda");
        write_mock_pack_v7(&v7.0);
        let backend_v7 = TopkCudaBackend::load(&ctx, &v7.0).unwrap();
        assert!(!backend_v7.has_gather_last_rows());
        assert!(!backend_v7.has_chain_link_batch());
        assert!(!backend_v7.has_penalized_batch_topk20());
        assert!(backend_v7.gather_last_rows_function().is_none());
        assert!(backend_v7.chain_link_batch_function().is_none());
        assert!(backend_v7.split20_penalized_batch_function().is_none());

        // Batch splits cover M=1..=64 and keep legacy splits_for_step untouched (>16 => None).
        assert_eq!(TopkCudaBackend::splits_for_step(16, 248_320), Some(64));
        assert_eq!(TopkCudaBackend::splits_for_step(17, 248_320), None);
        assert_eq!(TopkCudaBackend::batch_splits_for_step(0, 248_320), None);
        assert_eq!(TopkCudaBackend::batch_splits_for_step(1, 248_320), Some(64));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(1, 65_664), Some(32));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(8, 248_320), Some(16));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(16, 248_320), Some(8));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(20, 248_320), Some(4));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(32, 248_320), Some(4));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(40, 248_320), Some(4));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(64, 248_320), Some(2));
        assert_eq!(TopkCudaBackend::batch_splits_for_step(65, 248_320), None);
        assert_eq!(
            TopkCudaBackend::batch_splits_for_step_with_override(32, 248_320, Some(2)),
            Some(2)
        );
        assert_eq!(
            TopkCudaBackend::batch_splits_for_step_with_override(32, 248_320, Some(0)),
            None
        );
        assert_eq!(
            TopkCudaBackend::batch_splits_for_step_with_override(32, 248_320, Some(65)),
            None
        );

        // Batch penalized split without merge must be rejected.
        let incomplete = TempDir::new("topk-cuda");
        write_mock_pack_v8(&incomplete.0);
        let inc_path = incomplete.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&inc_path).unwrap()).unwrap();
        parsed["kernels"].as_array_mut().unwrap().retain(|k| {
            k["name"] != SPLIT20_PENALIZED_KERNEL && k["name"] != MERGE20_PENALIZED_KERNEL
        });
        std::fs::write(&inc_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &incomplete.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains("incomplete batch penalized topk20")
        ));

        // Corrupt chain_link_batch argument list -> rejected cleanly.
        let bad_cb = TempDir::new("topk-cuda");
        write_mock_pack_v8(&bad_cb.0);
        let bad_cb_path = bad_cb.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&bad_cb_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == CHAIN_LINK_BATCH_KERNEL {
                k["arguments"][11]["name"] = serde_json::json!("bad_init_positions");
            }
        }
        std::fs::write(&bad_cb_path, serde_json::to_vec_pretty(&parsed).unwrap()).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad_cb.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(CHAIN_LINK_BATCH_KERNEL)
        ));
    }

    #[test]
    fn sampled_topk_covers_the_last_logit_on_every_verify_row() {
        for sm in [70, 74, 80, 81, 108, 122, 126] {
            for rows in 1..=64 {
                for vocab in [1, 2048, 4096, 4097, 131072, 131073, 248320, 262144] {
                    if let Some(n) = TopkCudaBackend::splits_for_step_with_sms(rows, vocab, sm) {
                        assert!((n as usize) <= MAX_SPLITS && n.is_power_of_two());
                        // The presence kernel rounds partition boundaries to 32-token words.
                        assert!(vocab.div_ceil(32).div_ceil(n as usize) * 32 <= 4096);
                    }
                }
            }
        }
        for sm in [108, 122, 126] {
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(1, 1, sm, None), Some(2));
            assert_eq!(TopkCudaBackend::splits_for_step_with_sms(8, 248320, sm), Some(64));
            assert_eq!(TopkCudaBackend::argmax_splits_for_step_with_sms(8, 248320, sm), Some(32));
            assert_eq!(TopkCudaBackend::splits_for_step_with_sms(8, 262145, sm), None);
        }
    }

    #[test]
    fn topk_splits_scale_dynamically_across_70_to_126_sms() {
        for sms in [70, 74, 80] {
            assert_eq!(TopkCudaBackend::splits_for_step_with_sms(16, 248_320, sms), Some(64));
            assert_eq!(TopkCudaBackend::splits_for_step_with_sms(17, 248_320, sms), None);
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(16, 248_320, sms, None), Some(8));
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(41, 248_320, sms, None), Some(2));
        }
        for sms in [108, 122, 126] {
            // High-SM GPUs extend Split-V cutoff past 16 rows and target 2*sms CTAs.
            assert!(TopkCudaBackend::splits_for_step_with_sms(24, 248_320, sms).is_some());
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(1, 248_320, sms, None), Some(64));
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(16, 248_320, sms, None), Some(16));
            assert_eq!(TopkCudaBackend::batch_splits_for_step_with_sms(41, 248_320, sms, None), Some(8));
        }
    }
}
