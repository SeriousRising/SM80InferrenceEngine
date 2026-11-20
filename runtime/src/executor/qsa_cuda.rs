//! Raw SM80 CUDA 12-bit smem-histogram QSA selector backend (Unit P4b,
//! `--qsa-cuda-select`).
//!
//! Sources live in `kernels/qsa_cuda/qsa_select_hist.cu` and compile with
//! `tools/build_kernels.py --set qsa_cuda`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, LaunchConfig};
use crate::execution_package::sha256;

use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, qsa};

pub(crate) const SELECT_KERNEL: &str = "qsa_select_hist_cuda";

const SELECT_ARGS: &[(&str, &str)] = &[
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"),
];

pub(crate) struct QsaCudaBackend<'ctx> {
    spec: KernelSpec,
    function: Function<'ctx>,
}

impl<'ctx> QsaCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "qsa_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        let Some(spec) = specs.remove(SELECT_KERNEL) else {
            return Err(ExecutorError::Manifest(format!(
                "qsa_cuda kernel set is missing {SELECT_KERNEL}"
            )));
        };
        if !specs.is_empty() {
            return Err(ExecutorError::Manifest(
                "qsa_cuda kernel set has unexpected entries".to_owned(),
            ));
        }
        let cubin_path: PathBuf = directory.join(&spec.cubin);
        let image = std::fs::read(&cubin_path).map_err(|source| ExecutorError::Io {
            path: cubin_path.clone(),
            source,
        })?;
        if sha256(&image).as_bytes() != &spec.sha256 {
            return Err(ExecutorError::KernelHashMismatch(spec.name.clone()));
        }
        let module = ctx.load_module(&image)?;
        let function = module.get_function(&spec.entry_symbol)?;
        Ok(Self { spec, function })
    }

    pub fn function(&self) -> &Function<'ctx> {
        &self.function
    }

    pub fn config(&self, tokens: u32) -> LaunchConfig {
        LaunchConfig::new(
            [tokens, 1, 1],
            [self.spec.num_warps * 32, 1, 1],
            self.spec.shared_memory_bytes,
        )
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if spec.name != SELECT_KERNEL {
        return Err(ExecutorError::Manifest(format!(
            "unexpected qsa_cuda kernel {}",
            spec.name
        )));
    }
    if spec.entry_symbol != SELECT_KERNEL {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.num_warps != 16 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps=16, found {}",
            spec.name, spec.num_warps
        )));
    }
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 dynamic shared memory bytes, found {}",
            spec.name, spec.shared_memory_bytes
        )));
    }
    if spec.arguments.len() != SELECT_ARGS.len()
        || spec
            .arguments
            .iter()
            .zip(SELECT_ARGS)
            .any(|(actual, (name, kind))| actual.name != *name || actual.argument_type != *kind)
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: argument list does not match the qsa_cuda ABI",
            spec.name
        )));
    }
    let get = |key: &str| -> Result<u32, ExecutorError> {
        spec.constexprs.get(key).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name))
        })
    };
    if get("BLOCK_TOPK")? != qsa::BLOCK_TOPK as u32
        || get("RATIO")? != qsa::COMPRESS_RATIO as u32
        || get("SEL_STRIDE")? != qsa::SELECTION_STRIDE as u32
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported qsa_cuda geometry",
            spec.name
        )));
    }
    Ok(())
}
