//! Raw SM80 CUDA sub-warp-private-row GDN recurrence backend (`--gdn-kernels cuda-warp`).
//!
//! Sources live in `kernels/gdn_cuda/gdn_warp.cu` and compile with
//! `tools/build_kernels.py --set gdn_cuda`. Three entry points are loaded:
//! - `gdn_prefill_prepare`: unpacks `conv_output` into L2-normalized FP32 `q`/`k`,
//!   BF16 `v`, and FP32 `decay`/`beta` once per `(token, head)` on prefill.
//! - `gdn_prefill_warp`: prepared sub-warp-private-row recurrence with
//!   `FINAL_STATE_ONLY=true` for prefill chunks.
//! - `gdn_recurrent_warp`: prepared sub-warp-private-row recurrence for decode
//!   and MTP steps (per-token state snapshots written to `ssm_state_indices`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, LaunchConfig};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::abi;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const PREFILL_PREPARE_KERNEL: &str = "gdn_prefill_prepare";
pub(crate) const PREFILL_KERNEL: &str = "gdn_prefill_warp";
pub(crate) const RECURRENT_KERNEL: &str = "gdn_recurrent_warp";

const KERNEL_NAMES: [&str; 3] = [PREFILL_PREPARE_KERNEL, PREFILL_KERNEL, RECURRENT_KERNEL];

const PREFILL_PREPARE_ARGS: &[(&str, &str)] = &[
    ("conv_ptr", "*bf16"),
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("dt_bias_ptr", "*bf16"),
    ("prepared_q_ptr", "*fp32"),
    ("prepared_k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
];

pub(crate) struct GdnCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "gdn_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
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
                    "gdn_cuda kernel set is missing {name}"
                )));
            }
        }
        if specs.len() != KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "gdn_cuda kernel set has unexpected entries".to_owned(),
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
        Ok(Self { specs, functions })
    }

    pub fn prefill_prepare_function(&self) -> &Function<'ctx> {
        &self.functions[PREFILL_PREPARE_KERNEL]
    }

    pub fn prefill_prepare_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[PREFILL_PREPARE_KERNEL];
        LaunchConfig::new(
            [tokens, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn prefill_function(&self) -> &Function<'ctx> {
        &self.functions[PREFILL_KERNEL]
    }

    pub fn prefill_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[PREFILL_KERNEL], batch)
    }

    pub fn recurrent_function(&self) -> &Function<'ctx> {
        &self.functions[RECURRENT_KERNEL]
    }

    pub fn recurrent_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_KERNEL], batch)
    }
}

fn recurrent_config(spec: &KernelSpec, batch: u32) -> LaunchConfig {
    let v_tiles = spec.constexprs["V_TILES"];
    LaunchConfig::new(
        [v_tiles, batch * 48, 1],
        [spec.num_warps * 32, 1, 1],
        spec.shared_memory_bytes,
    )
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected_args: &[(&str, &str)] = match spec.name.as_str() {
        PREFILL_PREPARE_KERNEL => PREFILL_PREPARE_ARGS,
        PREFILL_KERNEL | RECURRENT_KERNEL => {
            abi::expected_arguments("gdn_recurrent_prepared").expect("gdn_recurrent_prepared ABI")
        }
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected gdn_cuda kernel {other}"
            )));
        }
    };
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 shared memory bytes, found {}",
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
            "{}: argument list does not match the gdn_cuda ABI",
            spec.name
        )));
    }
    let get = |key: &str| -> Result<u32, ExecutorError> {
        spec.constexprs.get(key).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name))
        })
    };
    let h = get("H")?;
    let hv = get("HV")?;
    let k = get("K")?;
    let v = get("V")?;
    if h != 16 || hv != 48 || k != 128 || v != 128 {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported head geometry H={h} HV={hv} K={k} V={v}",
            spec.name
        )));
    }
    if spec.name == PREFILL_PREPARE_KERNEL {
        let conv_dim = get("CONV_DIM")?;
        if conv_dim != 10_240 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported CONV_DIM={conv_dim}",
                spec.name
            )));
        }
        if spec.num_warps != 1 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps=1, found {}",
                spec.name, spec.num_warps
            )));
        }
        return Ok(());
    }
    let lanes = get("LANES_PER_ROW")?;
    let r_v = get("R_V")?;
    let warps = get("WARPS_PER_BLOCK")?;
    let v_tiles = get("V_TILES")?;
    if !matches!(lanes, 4 | 8 | 16 | 32) {
        return Err(ExecutorError::Manifest(format!(
            "{}: LANES_PER_ROW must be 4, 8, 16, or 32, found {lanes}",
            spec.name
        )));
    }
    if warps == 0 || warps != spec.num_warps {
        return Err(ExecutorError::Manifest(format!(
            "{}: WARPS_PER_BLOCK ({warps}) must match num_warps ({})",
            spec.name, spec.num_warps
        )));
    }
    let rows = (32 / lanes)
        .checked_mul(r_v)
        .and_then(|x| x.checked_mul(warps))
        .and_then(|x| x.checked_mul(v_tiles));
    if rows != Some(v) || r_v == 0 || v_tiles == 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: invalid tile coverage LANES_PER_ROW={lanes} R_V={r_v} WARPS_PER_BLOCK={warps} V_TILES={v_tiles}",
            spec.name
        )));
    }
    Ok(())
}
