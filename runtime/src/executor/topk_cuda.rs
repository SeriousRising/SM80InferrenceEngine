//! Raw SM80 CUDA Split-V parallel `lm_topk` + fused `lm_argmax` backend
//! (`--fast-draft-sampling`).
//!
//! Sources live in `kernels/topk_cuda/lm_topk_splitv.cu` and compile with
//! `tools/build_kernels.py --set topk_cuda`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig};
use crate::execution_package::sha256;

use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, MAX_FLAT_ROWS, sample};

pub(crate) const SPLIT_KERNEL: &str = "lm_topk_split_cuda";
pub(crate) const MERGE_KERNEL: &str = "lm_topk_merge_cuda";

const KERNEL_NAMES: [&str; 2] = [SPLIT_KERNEL, MERGE_KERNEL];
const MAX_SPLITS: usize = 64;

const SPLIT_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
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

pub(crate) struct TopkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    part_keys: DeviceBuffer<'ctx, u64>,
    part_nan: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> TopkCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        for name in KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "topk_cuda kernel set is missing {name}"
                )));
            }
        }
        if specs.len() != KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set has unexpected entries".to_owned(),
            ));
        }

        let mut functions = HashMap::new();
        let mut images = HashMap::new();
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if !images.contains_key(&spec.cubin) {
                let cubin_path: PathBuf = directory.join(&spec.cubin);
                let image = std::fs::read(&cubin_path).map_err(|source| ExecutorError::Io {
                    path: cubin_path.clone(),
                    source,
                })?;
                images.insert(spec.cubin.clone(), image);
            }
            let image = &images[&spec.cubin];
            if sha256(image).as_bytes() != &spec.sha256 {
                return Err(ExecutorError::KernelHashMismatch(spec.name.clone()));
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(image)?);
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
    ///
    /// At `tokens <= 16` (every `c1..c16` 1-row-per-request draft step and
    /// small-batch verify `c1..c3`), Split-V saturates all 74 SMs and fuses
    /// `lm_argmax`. Above 16 rows on the 248k target head (`c8` M=40, `c16`
    /// M=80), 64-split launches 2560–5120 CTAs and is slower than Triton.
    pub fn splits_for_step(tokens: u32, vocab_rows: usize) -> Option<u32> {
        if tokens == 0 || tokens > 16 || vocab_rows == 0 || vocab_rows > MAX_SPLITS * 4096 {
            return None;
        }
        Some(if vocab_rows <= 131_072 { 32 } else { 64 })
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

    pub fn part_keys_buffer(&self) -> &DeviceBuffer<'ctx, u64> {
        &self.part_keys
    }

    pub fn part_nan_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.part_nan
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected_args: &[(&str, &str)] = match spec.name.as_str() {
        SPLIT_KERNEL => SPLIT_ARGS,
        MERGE_KERNEL => MERGE_ARGS,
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
    if spec.num_warps != 8 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps=8, found {}",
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
    if get("TOPK")? != sample::TOP_K_MAX as u32 || get("MAX_SPLITS")? != MAX_SPLITS as u32 {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported topk_cuda geometry",
            spec.name
        )));
    }
    Ok(())
}
