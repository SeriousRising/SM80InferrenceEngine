//! Raw SM80 CUDA sub-warp-private-row GDN recurrence backend (`--gdn-kernels cuda-warp`)
//! and Wave Q21 opt-in decode fusion (`--gdn-decode-fast`).
//!
//! Sources live in `kernels/gdn_cuda/gdn_warp.cu` and compile with
//! `tools/build_kernels.py --set gdn_cuda`. Three core entry points are always loaded:
//! - `gdn_prefill_prepare`: unpacks `conv_output` into L2-normalized FP32 `q`/`k`,
//!   BF16 `v`, and FP32 `decay`/`beta` once per `(token, head)` on prefill.
//! - `gdn_prefill_warp`: prepared sub-warp-private-row recurrence with
//!   `FINAL_STATE_ONLY=true` for prefill chunks.
//! - `gdn_recurrent_warp`: prepared sub-warp-private-row recurrence for decode
//!   and MTP steps (per-token state snapshots written to `ssm_state_indices`).
//!
//! Two additional Wave Q21 entry points are loaded when present (and required when
//! `--gdn-decode-fast` is enabled, keeping legacy 3-kernel packs backward compatible
//! when `--gdn-decode-fast` is off):
//! - `gdn_conv_prepare_ba_cuda`: fused causal-conv1d + SiLU + state update + snapshot +
//!   L2-normalized FP32 `q`/`k` + BF16 `v` + direct `in_proj_ba` `decay`/`beta`.
//! - `gdn_gated_rms_norm_cuda`: 1-warp-per-`(token, head)` vectorized gated RMSNorm.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::abi;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const PREFILL_PREPARE_KERNEL: &str = "gdn_prefill_prepare";
pub(crate) const PREFILL_KERNEL: &str = "gdn_prefill_warp";
pub(crate) const RECURRENT_KERNEL: &str = "gdn_recurrent_warp";
pub(crate) const RECURRENT_K8_KERNEL: &str = "gdn_recurrent_warp_k8";
pub(crate) const CONV_PREPARE_BA_KERNEL: &str = "gdn_conv_prepare_ba_cuda";
pub(crate) const CONV_PREPARE_BA_K8_KERNEL: &str = "gdn_conv_prepare_ba_k8_cuda";
pub(crate) const GATED_RMS_NORM_KERNEL: &str = "gdn_gated_rms_norm_cuda";
pub(crate) const BATCH_COMMIT_RESTORE_KERNEL: &str = "gdn_batch_commit_restore_cuda";

const CORE_KERNEL_NAMES: [&str; 3] = [PREFILL_PREPARE_KERNEL, PREFILL_KERNEL, RECURRENT_KERNEL];
const DECODE_FAST_KERNEL_NAMES: [&str; 2] = [CONV_PREPARE_BA_KERNEL, GATED_RMS_NORM_KERNEL];
const K8_KERNEL_NAMES: [&str; 2] = [RECURRENT_K8_KERNEL, CONV_PREPARE_BA_K8_KERNEL];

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

const CONV_PREPARE_BA_ARGS: &[(&str, &str)] = &[
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("snapshot_ptr", "*bf16"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*fp32"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
];

const GATED_RMS_NORM_ARGS: &[(&str, &str)] = &[
    ("core_ptr", "*bf16"),
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("eps", "fp32"),
    ("tokens", "i32"),
    ("qkvz_stride", "i32"),
];

const BATCH_COMMIT_RESTORE_ARGS: &[(&str, &str)] = &[
    ("gdn_snap_ptrs", "*u64"),
    ("gdn_conv_ptrs", "*u64"),
    ("qsa_snap_ptrs", "*u64"),
    ("qsa_ring_ptrs", "*u64"),
    ("gdn_slots", "u64"),
    ("gdn_accepted", "u64"),
    ("qsa_pack0", "u64"),
    ("qsa_pack1", "u64"),
    ("qsa_pack2", "u64"),
    ("qsa_pack3", "u64"),
    ("num_gdn_layers", "i32"),
    ("gdn_restores", "i32"),
    ("num_qsa_layers", "i32"),
    ("qsa_restores", "i32"),
    ("snapshot_tokens", "i32"),
];

pub(crate) struct GdnCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnCudaBackend<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        require_decode_fast: bool,
        require_k8: bool,
    ) -> Result<Self, ExecutorError> {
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
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "gdn_cuda kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        for name in CORE_KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "gdn_cuda kernel set is missing {name}"
                )));
            }
        }
        if require_decode_fast {
            for name in DECODE_FAST_KERNEL_NAMES {
                if !specs.contains_key(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "--gdn-decode-fast requires {name} in gdn_cuda kernel set \
                         (rebuild with tools/build_kernels.py --set gdn_cuda)"
                    )));
                }
            }
        }
        if require_k8 {
            for name in K8_KERNEL_NAMES {
                if !specs.contains_key(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "max_decode_tokens > 5 requires {name} in gdn_cuda kernel set \
                         (rebuild with tools/build_kernels.py --set gdn_cuda)"
                    )));
                }
            }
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

    pub fn recurrent_k8_function(&self) -> &Function<'ctx> {
        &self.functions[RECURRENT_K8_KERNEL]
    }

    pub fn recurrent_k8_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_K8_KERNEL], batch)
    }

    pub fn conv_prepare_ba_config(&self, batch: u32) -> LaunchConfig {
        let spec = &self.specs[CONV_PREPARE_BA_KERNEL];
        LaunchConfig::new(
            [batch, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn launch_conv_prepare_ba(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_ARGS.len());
        let function = &self.functions[CONV_PREPARE_BA_KERNEL];
        let config = self.conv_prepare_ba_config(batch);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn conv_prepare_ba_k8_config(&self, batch: u32) -> LaunchConfig {
        let spec = &self.specs[CONV_PREPARE_BA_K8_KERNEL];
        LaunchConfig::new(
            [batch, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn launch_conv_prepare_ba_k8(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_ARGS.len());
        let function = &self.functions[CONV_PREPARE_BA_K8_KERNEL];
        let config = self.conv_prepare_ba_k8_config(batch);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn gated_rms_norm_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[GATED_RMS_NORM_KERNEL];
        LaunchConfig::new(
            [tokens, 48, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn launch_gated_rms_norm(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), GATED_RMS_NORM_ARGS.len());
        let function = &self.functions[GATED_RMS_NORM_KERNEL];
        let config = self.gated_rms_norm_config(tokens);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn has_batch_commit_restore(&self) -> bool {
        self.functions.contains_key(BATCH_COMMIT_RESTORE_KERNEL)
    }

    pub fn batch_commit_restore_config(
        &self,
        num_gdn_layers: u32,
        gdn_restores: u32,
        num_qsa_layers: u32,
        qsa_restores: u32,
    ) -> LaunchConfig {
        let spec = &self.specs[BATCH_COMMIT_RESTORE_KERNEL];
        let gdn_work = num_gdn_layers * gdn_restores;
        let qsa_work = num_qsa_layers * qsa_restores;
        let grid_x = if gdn_work > 0 { 80 } else { 1 };
        LaunchConfig::new(
            [grid_x, gdn_work + qsa_work, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batch_commit_restore(
        &self,
        stream: &Stream<'ctx>,
        num_gdn_layers: u32,
        gdn_restores: u32,
        num_qsa_layers: u32,
        qsa_restores: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), BATCH_COMMIT_RESTORE_ARGS.len());
        let function = &self.functions[BATCH_COMMIT_RESTORE_KERNEL];
        let config = self.batch_commit_restore_config(
            num_gdn_layers,
            gdn_restores,
            num_qsa_layers,
            qsa_restores,
        );
        Ok(stream.launch(function, config, args)?)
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
        PREFILL_KERNEL | RECURRENT_KERNEL | RECURRENT_K8_KERNEL => {
            abi::expected_arguments("gdn_recurrent_prepared").expect("gdn_recurrent_prepared ABI")
        }
        CONV_PREPARE_BA_KERNEL | CONV_PREPARE_BA_K8_KERNEL => CONV_PREPARE_BA_ARGS,
        GATED_RMS_NORM_KERNEL => GATED_RMS_NORM_ARGS,
        BATCH_COMMIT_RESTORE_KERNEL => BATCH_COMMIT_RESTORE_ARGS,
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
    if spec.name == GATED_RMS_NORM_KERNEL {
        let hv = get("HV")?;
        let v = get("V")?;
        let value_dim = get("VALUE_DIM")?;
        if hv != 48 || v != 128 || value_dim != 6144 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported norm geometry HV={hv} V={v} VALUE_DIM={value_dim}",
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
    if spec.name == BATCH_COMMIT_RESTORE_KERNEL {
        let conv_dim = get("CONV_DIM")?;
        let state_len = get("STATE_LEN")?;
        let index_dim = get("INDEX_DIM")?;
        let ring = get("RING")?;
        if conv_dim != 10_240 || state_len != 7 || index_dim != 128 || ring != 8 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported batch commit geometry CONV_DIM={conv_dim} STATE_LEN={state_len} \
                 INDEX_DIM={index_dim} RING={ring}",
                spec.name
            )));
        }
        if spec.num_warps != 4 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps=4, found {}",
                spec.name, spec.num_warps
            )));
        }
        return Ok(());
    }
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
    if matches!(
        spec.name.as_str(),
        CONV_PREPARE_BA_KERNEL | CONV_PREPARE_BA_K8_KERNEL
    ) {
        let expected_tokens = if spec.name == CONV_PREPARE_BA_K8_KERNEL {
            8
        } else {
            5
        };
        let conv_dim = get("CONV_DIM")?;
        let seqlen = get("SEQLEN")?;
        let state_len = get("STATE_LEN")?;
        let snapshot_tokens = get("SNAPSHOT_TOKENS")?;
        let stride_conv_state_seq = get("STRIDE_CONV_STATE_SEQ")?;
        let stride_state_indices = get("STRIDE_STATE_INDICES")?;
        let ba_stride = get("BA_STRIDE")?;
        if conv_dim != 10_240
            || seqlen != expected_tokens
            || state_len != 7
            || snapshot_tokens != expected_tokens
            || stride_conv_state_seq != 71_680
            || stride_state_indices != expected_tokens
            || ba_stride != 96
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported conv_prepare_ba geometry CONV_DIM={conv_dim} SEQLEN={seqlen} \
                 STATE_LEN={state_len} SNAPSHOT_TOKENS={snapshot_tokens} \
                 STRIDE_CONV_STATE_SEQ={stride_conv_state_seq} \
                 STRIDE_STATE_INDICES={stride_state_indices} BA_STRIDE={ba_stride}",
                spec.name
            )));
        }
        if spec.num_warps != 4 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps=4, found {}",
                spec.name, spec.num_warps
            )));
        }
        return Ok(());
    }
    if spec.name == RECURRENT_K8_KERNEL {
        let seqlen = get("SEQLEN")?;
        let snapshot_tokens = get("SNAPSHOT_TOKENS")?;
        let stride_state_indices = get("STRIDE_STATE_INDICES")?;
        if seqlen != 8 || snapshot_tokens != 8 || stride_state_indices != 8 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected SEQLEN=8 SNAPSHOT_TOKENS=8 STRIDE_STATE_INDICES=8, found \
                 SEQLEN={seqlen} SNAPSHOT_TOKENS={snapshot_tokens} STRIDE_STATE_INDICES={stride_state_indices}",
                spec.name
            )));
        }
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
