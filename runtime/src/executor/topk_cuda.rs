//! Raw SM80 CUDA Split-V parallel `lm_topk` + fused `lm_argmax` backend
//! (`--fast-draft-sampling`).
//!
//! Sources live in `kernels/topk_cuda/lm_topk_splitv.cu` and compile with
//! `tools/build_kernels.py --set topk_cuda`.

use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig};

use super::cuda_pack::{
    check_arguments, check_entry_symbol, check_warps, constexpr, has_only_some, launch_config,
    load_functions, read_native_manifest, require_kernels,
};
use super::manifest::{KernelSpec, verify_cubins};
use super::{ExecutorError, MAX_FLAT_ROWS, sample};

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
pub(crate) const ARGMAX_SPLIT_KERNEL: &str = "lm_argmax_split_cuda";
pub(crate) const ARGMAX_MERGE_KERNEL: &str = "lm_argmax_merge_cuda";

/// Older packs still hold these; nothing launches them.
const IGNORED_KERNELS: &[&str] = &[
    "lm_topk20_penalized_tree_split_cuda",
    "mtp_chain_step_link_cuda",
    "mtp_chain_step_link_v2_cuda",
    "mtp_chain_step_link_v3_cuda",
    "mtp_chain_step_link_v4_cuda",
    "mtp_chain_step_link_batch_cuda",
    "mtp_gather_last_rows_cuda",
];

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

pub(crate) struct TopkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    part_keys: DeviceBuffer<'ctx, u64>,
    part_nan: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> TopkCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let manifest = read_native_manifest(ctx, directory, "topk_cuda")?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            if IGNORED_KERNELS.contains(&spec.name.as_str()) {
                continue;
            }
            validate_spec(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        require_kernels(&specs, "topk_cuda", &REQUIRED_KERNEL_NAMES)?;
        if has_only_some(&specs, &TOPK20_KERNEL_NAMES) {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete topk20 entries (need both split and merge)"
                    .to_owned(),
            ));
        }
        if has_only_some(&specs, &PENALIZED_TOPK20_KERNEL_NAMES) {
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
        if has_only_some(&specs, &ARGMAX_KERNEL_NAMES) {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has incomplete argmax entries (need both split and merge)"
                    .to_owned(),
            ));
        }

        let images = verify_cubins(directory, specs.values())?;
        let functions = load_functions(ctx, &images, specs.values())?;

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

    /// Dynamic SM-aware adaptive Split-V factor for `M = 1..=64` (`--fast-batch-topk`),
    /// or the explicit split count of `--batch-topk-splits`.
    /// Keeps the 74-SM buckets (about 64 to 160 CTAs) on `<= 80` SMs and targets `sm_count * 2`
    /// CTAs (power-of-2 splits clamped to `1..=MAX_SPLITS`) on `108/122/126`-SM A100s.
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
        launch_config(spec, [splits, tokens, 1])
    }

    pub fn merge_function(&self) -> &Function<'ctx> {
        &self.functions[MERGE_KERNEL]
    }

    pub fn merge_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[MERGE_KERNEL];
        launch_config(spec, [tokens, 1, 1])
    }

    pub fn has_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_KERNEL) && self.functions.contains_key(MERGE20_KERNEL)
    }

    pub fn split20_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(SPLIT20_KERNEL)
    }

    pub fn split20_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(SPLIT20_KERNEL)?;
        Some(launch_config(spec, [splits, tokens, 1]))
    }

    pub fn merge20_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(MERGE20_KERNEL)
    }

    pub fn merge20_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(MERGE20_KERNEL)?;
        Some(launch_config(spec, [tokens, 1, 1]))
    }

    pub fn has_penalized_topk20(&self) -> bool {
        self.functions.contains_key(SPLIT20_PENALIZED_KERNEL)
            && self.functions.contains_key(MERGE20_PENALIZED_KERNEL)
    }

    pub fn split20_penalized_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(SPLIT20_PENALIZED_KERNEL)
    }

    pub fn split20_penalized_config(&self, tokens: u32, splits: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(SPLIT20_PENALIZED_KERNEL)?;
        Some(launch_config(spec, [splits, tokens, 1]))
    }

    pub fn merge20_penalized_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(MERGE20_PENALIZED_KERNEL)
    }

    pub fn merge20_penalized_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(MERGE20_PENALIZED_KERNEL)?;
        Some(launch_config(spec, [tokens, 1, 1]))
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
        Some(launch_config(spec, [splits, tokens, 1]))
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
        Some(launch_config(spec, [splits, tokens, 1]))
    }

    pub fn argmax_merge_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(ARGMAX_MERGE_KERNEL)
    }

    pub fn argmax_merge_config(&self, tokens: u32) -> Option<LaunchConfig> {
        let spec = self.specs.get(ARGMAX_MERGE_KERNEL)?;
        Some(launch_config(spec, [tokens, 1, 1]))
    }

    pub fn part_keys_buffer(&self) -> &DeviceBuffer<'ctx, u64> {
        &self.part_keys
    }

    pub fn part_nan_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.part_nan
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected_args = match spec.name.as_str() {
        SPLIT_KERNEL | SPLIT20_KERNEL | ARGMAX_SPLIT_KERNEL => SPLIT_ARGS,
        SPLIT20_PENALIZED_KERNEL => SPLIT20_PENALIZED_ARGS,
        SPLIT20_PENALIZED_BATCH_KERNEL => SPLIT20_PENALIZED_BATCH_ARGS,
        MERGE_KERNEL | MERGE20_KERNEL | MERGE20_PENALIZED_KERNEL => MERGE_ARGS,
        ARGMAX_MERGE_KERNEL => ARGMAX_MERGE_ARGS,
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected topk_cuda kernel {other}"
            )));
        }
    };
    check_entry_symbol(spec)?;
    check_warps(spec, 8)?;
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 dynamic shared memory bytes, found {}",
            spec.name, spec.shared_memory_bytes
        )));
    }
    check_arguments(spec, "topk_cuda", expected_args)?;
    const SPLITS: (&str, u32) = ("MAX_SPLITS", MAX_SPLITS as u32);
    let (geometry, kind): (&[(&str, u32)], &str) = match spec.name.as_str() {
        ARGMAX_SPLIT_KERNEL | ARGMAX_MERGE_KERNEL => (&[SPLITS], "argmax "),
        SPLIT_KERNEL | MERGE_KERNEL => (&[("TOPK", sample::TOP_K_MAX as u32), SPLITS], ""),
        _ => (&[("TOPK", TOPK_FAST as u32), SPLITS], "topk20 "),
    };
    for &(key, expected) in geometry {
        if constexpr(spec, key)? != expected {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda {kind}geometry",
                spec.name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v8(directory: &Path) {
    write_mock_pack_version(directory, 8);
}

/// Writes the kernels a pack of `version` had; 4 is the first.
#[cfg(test)]
fn write_mock_pack_version(directory: &Path, version: u32) {
    use super::cuda_pack_test::{entry, write_pack};
    use serde_json::json;

    let split = |name, args, constexprs| entry(name, args, "(64, M, 1)", 8, constexprs);
    let merge = |name, args, constexprs| entry(name, args, "(M, 1, 1)", 8, constexprs);
    let topk = || json!({ "TOPK": sample::TOP_K_MAX, "MAX_SPLITS": MAX_SPLITS });
    let topk20 = || json!({ "TOPK": TOPK_FAST, "MAX_SPLITS": MAX_SPLITS });
    let argmax = || json!({ "MAX_SPLITS": MAX_SPLITS });
    let entries = [
        (4, split(SPLIT_KERNEL, SPLIT_ARGS, topk())),
        (4, merge(MERGE_KERNEL, MERGE_ARGS, topk())),
        (5, split(SPLIT20_KERNEL, SPLIT_ARGS, topk20())),
        (5, merge(MERGE20_KERNEL, MERGE_ARGS, topk20())),
        (6, split(ARGMAX_SPLIT_KERNEL, SPLIT_ARGS, argmax())),
        (6, merge(ARGMAX_MERGE_KERNEL, ARGMAX_MERGE_ARGS, argmax())),
        (
            7,
            split(SPLIT20_PENALIZED_KERNEL, SPLIT20_PENALIZED_ARGS, topk20()),
        ),
        (7, merge(MERGE20_PENALIZED_KERNEL, MERGE_ARGS, topk20())),
        (
            8,
            split(
                SPLIT20_PENALIZED_BATCH_KERNEL,
                SPLIT20_PENALIZED_BATCH_ARGS,
                topk20(),
            ),
        ),
    ];
    write_pack(
        directory,
        "lm_topk_splitv.cubin",
        entries
            .into_iter()
            .filter(|(since, _)| *since <= version)
            .map(|(_, entry)| entry),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::{TempDir, edit_manifest, kernel};
    use serde_json::{Value, json};

    fn pack(version: u32) -> TempDir {
        let pack = TempDir::new("topk-cuda");
        write_mock_pack_version(&pack.0, version);
        pack
    }

    fn remove(manifest: &mut Value, names: &[&str]) {
        manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|entry| !names.iter().any(|name| entry["name"] == *name));
    }

    /// The message that refuses a pack of `version` after `edit`.
    fn load_error(ctx: &Context, version: u32, edit: impl FnOnce(&mut Value)) -> String {
        let pack = pack(version);
        edit_manifest(&pack.0, edit);
        match load(ctx, &pack) {
            Err(ExecutorError::Manifest(message)) => message,
            Err(error) => panic!("wanted a manifest error, got {error}"),
            Ok(_) => panic!("the edited pack loaded"),
        }
    }

    fn load<'ctx>(
        ctx: &'ctx Context,
        pack: &TempDir,
    ) -> Result<TopkCudaBackend<'ctx>, ExecutorError> {
        TopkCudaBackend::load(ctx, &pack.0)
    }

    #[test]
    fn loads_v5_pack_and_rejects_incomplete_or_bad_topk20_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v5 = load(&ctx, &pack(5)).unwrap();
        assert!(v5.has_topk20());
        assert_eq!(v5.split20_config(2, 32).unwrap().grid, [32, 2, 1]);
        assert_eq!(v5.merge20_config(2).unwrap().grid, [2, 1, 1]);

        // Legacy v4 pack stays 100% compatible and falls back to top-64.
        let v4 = load(&ctx, &pack(4)).unwrap();
        assert!(!v4.has_topk20());

        let message = load_error(&ctx, 5, |manifest| remove(manifest, &[MERGE20_KERNEL]));
        assert!(message.contains("incomplete topk20"));
        let message = load_error(&ctx, 5, |manifest| {
            kernel(manifest, SPLIT20_KERNEL)["constexprs"]["TOPK"] = json!(64);
        });
        assert!(message.contains(SPLIT20_KERNEL));
    }

    #[test]
    fn wave_d10b_loads_v6_pack_and_rejects_incomplete_argmax() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v6 = load(&ctx, &pack(6)).unwrap();
        assert!(v6.has_argmax());
        assert_eq!(v6.argmax_split_config(7, 64).unwrap().grid, [64, 7, 1]);
        assert_eq!(v6.argmax_merge_config(7).unwrap().grid, [7, 1, 1]);

        // Legacy v5 pack stays 100% compatible.
        let v5 = load(&ctx, &pack(5)).unwrap();
        assert!(!v5.has_argmax());

        let message = load_error(&ctx, 6, |manifest| remove(manifest, &[ARGMAX_MERGE_KERNEL]));
        assert!(message.contains("incomplete argmax"));
    }

    #[test]
    fn wave_d12_loads_v7_pack_and_rejects_incomplete_or_bad_penalized_topk20_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v7 = load(&ctx, &pack(7)).unwrap();
        assert!(v7.has_penalized_topk20());
        assert!(v7.has_topk20());
        assert!(v7.has_argmax());
        let split = v7.split20_penalized_config(5, 64).unwrap();
        assert_eq!(split.grid, [64, 5, 1]);
        assert_eq!(split.block, [256, 1, 1]);
        assert_eq!(split.shared_memory_bytes, 0);
        let merge = v7.merge20_penalized_config(5).unwrap();
        assert_eq!(merge.grid, [5, 1, 1]);
        assert_eq!(merge.block, [256, 1, 1]);
        assert_eq!(merge.shared_memory_bytes, 0);

        // Legacy v6 pack stays 100% compatible with has_penalized_topk20() == false.
        let v6 = load(&ctx, &pack(6)).unwrap();
        assert!(!v6.has_penalized_topk20());
        assert!(v6.split20_penalized_function().is_none());
        assert!(v6.merge20_penalized_function().is_none());

        let message = load_error(&ctx, 7, |manifest| {
            remove(manifest, &[MERGE20_PENALIZED_KERNEL]);
        });
        assert!(message.contains("incomplete penalized topk20"));
        let message = load_error(&ctx, 7, |manifest| {
            kernel(manifest, SPLIT20_PENALIZED_KERNEL)["arguments"][5]["name"] =
                json!("bad_penalty_ptr");
        });
        assert!(message.contains(SPLIT20_PENALIZED_KERNEL));
        let message = load_error(&ctx, 7, |manifest| {
            kernel(manifest, SPLIT20_PENALIZED_KERNEL)["constexprs"]["TOPK"] = json!(64);
        });
        assert!(message.contains(SPLIT20_PENALIZED_KERNEL));
    }

    #[test]
    fn wave_p4_loads_v8_pack_preserves_v7_compat_and_validates_batch_splits() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v8 = load(&ctx, &pack(8)).unwrap();
        assert!(v8.has_penalized_batch_topk20());
        assert!(v8.has_penalized_topk20());
        assert!(v8.has_argmax());
        let split = v8.split20_penalized_batch_config(40, 4).unwrap();
        assert_eq!(split.grid, [4, 40, 1]);
        assert_eq!(split.block, [256, 1, 1]);

        // Legacy v7 pack stays 100% compatible with v8 capabilities false.
        let v7 = load(&ctx, &pack(7)).unwrap();
        assert!(!v7.has_penalized_batch_topk20());
        assert!(v7.split20_penalized_batch_function().is_none());

        // Batch splits cover M=1..=64; splits_for_step_with_sms still stops at 16.
        assert_eq!(
            TopkCudaBackend::splits_for_step_with_sms(16, 248_320, 74),
            Some(64)
        );
        assert_eq!(
            TopkCudaBackend::splits_for_step_with_sms(17, 248_320, 74),
            None
        );
        for (rows, vocab, custom, expected) in [
            (0, 248_320, None, None),
            (1, 248_320, None, Some(64)),
            (1, 65_664, None, Some(32)),
            (8, 248_320, None, Some(16)),
            (16, 248_320, None, Some(8)),
            (20, 248_320, None, Some(4)),
            (32, 248_320, None, Some(4)),
            (40, 248_320, None, Some(4)),
            (64, 248_320, None, Some(2)),
            (65, 248_320, None, None),
            (32, 248_320, Some(2), Some(2)),
            (32, 248_320, Some(0), None),
            (32, 248_320, Some(65), None),
        ] {
            assert_eq!(
                TopkCudaBackend::batch_splits_for_step_with_sms(rows, vocab, 74, custom),
                expected,
                "{rows} rows, vocab {vocab}, override {custom:?}"
            );
        }

        // Batch penalized split without merge must be rejected.
        let message = load_error(&ctx, 8, |manifest| {
            remove(
                manifest,
                &[SPLIT20_PENALIZED_KERNEL, MERGE20_PENALIZED_KERNEL],
            );
        });
        assert!(message.contains("incomplete batch penalized topk20"));
    }

    #[test]
    fn ignores_kernels_that_only_older_packs_hold() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let old = pack(8);
        edit_manifest(&old.0, |manifest| {
            let kernels = manifest["kernels"].as_array_mut().unwrap();
            for name in [
                "lm_topk20_penalized_tree_split_cuda",
                "mtp_chain_step_link_cuda",
                "mtp_chain_step_link_v2_cuda",
                "mtp_chain_step_link_v3_cuda",
                "mtp_chain_step_link_v4_cuda",
                "mtp_chain_step_link_batch_cuda",
                "mtp_gather_last_rows_cuda",
            ] {
                let mut kernel = kernels[0].clone();
                kernel["name"] = name.into();
                kernel["entry_symbol"] = name.into();
                kernels.push(kernel);
            }
        });
        assert_eq!(load(&ctx, &old).unwrap().functions.len(), 9);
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
