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
use std::path::Path;

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};

use super::abi;
use super::cuda_pack::{
    check_arguments, check_entry_symbol, check_warps, constexpr, launch_config, load_functions,
    read_native_manifest, require_kernels, require_kernels_for,
};
use super::manifest::{KernelSpec, verify_cubins};
use super::{ExecutorError, QwenModelSpec};

pub(crate) const PREFILL_PREPARE_KERNEL: &str = "gdn_prefill_prepare";
pub(crate) const PREFILL_KERNEL: &str = "gdn_prefill_warp";
pub(crate) const RECURRENT_KERNEL: &str = "gdn_recurrent_warp";
pub(crate) const RECURRENT_K8_KERNEL: &str = "gdn_recurrent_warp_k8";
pub(crate) const CONV_PREPARE_BA_KERNEL: &str = "gdn_conv_prepare_ba_cuda";
pub(crate) const CONV_PREPARE_BA_K8_KERNEL: &str = "gdn_conv_prepare_ba_k8_cuda";
pub(crate) const CONV_PREPARE_BA_WINDOW_KERNEL: &str = "gdn_conv_prepare_ba_window_cuda";
pub(crate) const CONV_PREPARE_BA_K8_WINDOW_KERNEL: &str = "gdn_conv_prepare_ba_k8_window_cuda";
pub(crate) const GATED_RMS_NORM_KERNEL: &str = "gdn_gated_rms_norm_cuda";
pub(crate) const GATED_RMS_NORM_V2_KERNEL: &str = "gdn_gated_rms_norm_v2_cuda";
pub(crate) const BATCH_COMMIT_RESTORE_KERNEL: &str = "gdn_batch_commit_restore_cuda";
pub(crate) const DELTA_REPLAY_K8_KERNEL: &str = "gdn_recurrent_delta_replay_k8";
pub(crate) const FLUSH_DELTA_REPLAY_KERNEL: &str = "gdn_flush_delta_replay_cuda";

/// Older packs still hold these; nothing launches them.
const IGNORED_KERNELS: &[&str] = &[
    "gdn_recurrent_warp_k8_fused_norm",
    "gdn_recurrent_delta_replay_k8_fused_norm",
    "gdn_recurrent_delta_replay_k8_v2",
    "gdn_recurrent_warp_tree_k8",
    "gdn_conv_prepare_ba_tree_k8_cuda",
    "gdn_recurrent_delta_replay_tree_k8",
    "ple_short_conv_tree_k8_cuda",
];

const CORE_KERNEL_NAMES: [&str; 3] = [PREFILL_PREPARE_KERNEL, PREFILL_KERNEL, RECURRENT_KERNEL];
const DECODE_FAST_KERNEL_NAMES: [&str; 2] = [CONV_PREPARE_BA_KERNEL, GATED_RMS_NORM_KERNEL];
const K8_KERNEL_NAMES: [&str; 2] = [RECURRENT_K8_KERNEL, CONV_PREPARE_BA_K8_KERNEL];
const DELTA_REPLAY_KERNEL_NAMES: [&str; 2] = [DELTA_REPLAY_K8_KERNEL, FLUSH_DELTA_REPLAY_KERNEL];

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

const DELTA_REPLAY_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
];

const FLUSH_DELTA_REPLAY_ARGS: &[(&str, &str)] = &[
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("N", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
];

pub(crate) struct GdnCudaBackend<'ctx> {
    model: QwenModelSpec,
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnCudaBackend<'ctx> {
    pub fn load_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        require_decode_fast: bool,
        require_gated_rms_norm: bool,
        require_k8: bool,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let manifest = read_native_manifest(ctx, directory, "gdn_cuda")?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            if IGNORED_KERNELS.contains(&spec.name.as_str()) {
                continue;
            }
            validate_spec(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        require_kernels(&specs, "gdn_cuda", &CORE_KERNEL_NAMES)?;
        if require_decode_fast {
            let option = "--gdn-decode-fast";
            require_kernels_for(option, &specs, "gdn_cuda", &DECODE_FAST_KERNEL_NAMES)?;
        }
        if require_gated_rms_norm {
            let option = "--gdn-prefill-norm-cuda";
            require_kernels_for(option, &specs, "gdn_cuda", &[GATED_RMS_NORM_KERNEL])?;
        }
        if require_k8 {
            let option = "max_decode_tokens > 5";
            require_kernels_for(option, &specs, "gdn_cuda", &K8_KERNEL_NAMES)?;
        }

        let images = verify_cubins(directory, specs.values())?;
        let functions = load_functions(ctx, &images, specs.values())?;
        Ok(Self {
            model,
            specs,
            functions,
        })
    }

    pub fn prefill_prepare_function(&self) -> &Function<'ctx> {
        &self.functions[PREFILL_PREPARE_KERNEL]
    }

    pub fn prefill_prepare_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[PREFILL_PREPARE_KERNEL];
        launch_config(spec, [tokens, self.model.gdn_conv_chunks(), 1])
    }

    pub fn prefill_function(&self) -> &Function<'ctx> {
        &self.functions[PREFILL_KERNEL]
    }

    pub fn prefill_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[PREFILL_KERNEL], batch, &self.model)
    }

    pub fn recurrent_function(&self) -> &Function<'ctx> {
        &self.functions[RECURRENT_KERNEL]
    }

    pub fn recurrent_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_KERNEL], batch, &self.model)
    }

    pub fn recurrent_k8_function(&self) -> &Function<'ctx> {
        &self.functions[RECURRENT_K8_KERNEL]
    }

    pub fn recurrent_k8_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_K8_KERNEL], batch, &self.model)
    }

    /// Launches one of the four flat `gdn_conv_prepare_ba*` kernels.
    pub fn launch_conv_prepare_ba(
        &self,
        stream: &Stream<'ctx>,
        kernel: &str,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_ARGS.len());
        let function = &self.functions[kernel];
        let grid = [batch, self.model.gdn_conv_chunks(), 1];
        let config = launch_config(&self.specs[kernel], grid);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn has_conv_window(&self, require_k8: bool) -> bool {
        self.functions.contains_key(CONV_PREPARE_BA_WINDOW_KERNEL)
            && (!require_k8
                || self
                    .functions
                    .contains_key(CONV_PREPARE_BA_K8_WINDOW_KERNEL))
    }

    pub fn has_gated_rms_norm(&self) -> bool {
        self.functions.contains_key(GATED_RMS_NORM_KERNEL)
    }

    pub fn has_gated_rms_norm_v2(&self) -> bool {
        self.functions.contains_key(GATED_RMS_NORM_V2_KERNEL)
    }

    pub fn gated_rms_norm_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[GATED_RMS_NORM_KERNEL];
        launch_config(spec, [tokens, self.model.gdn_num_v_heads as u32, 1])
    }

    pub fn gated_rms_norm_v2_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[GATED_RMS_NORM_V2_KERNEL];
        launch_config(spec, [tokens, (self.model.gdn_num_v_heads / 4) as u32, 1])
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

    pub fn launch_gated_rms_norm_v2(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), GATED_RMS_NORM_ARGS.len());
        let function = &self.functions[GATED_RMS_NORM_V2_KERNEL];
        let config = self.gated_rms_norm_v2_config(tokens);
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
        let grid_x = if gdn_work > 0 {
            self.model.gdn_conv_chunks()
        } else {
            1
        };
        launch_config(spec, [grid_x, gdn_work + qsa_work, 1])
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

    pub fn has_delta_replay(&self) -> bool {
        DELTA_REPLAY_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn launch_delta_replay_k8(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_ARGS.len());
        let function = &self.functions[DELTA_REPLAY_K8_KERNEL];
        let config = recurrent_config(&self.specs[DELTA_REPLAY_K8_KERNEL], batch, &self.model);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn launch_flush_delta_replay(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), FLUSH_DELTA_REPLAY_ARGS.len());
        let function = &self.functions[FLUSH_DELTA_REPLAY_KERNEL];
        let config = recurrent_config(&self.specs[FLUSH_DELTA_REPLAY_KERNEL], batch, &self.model);
        Ok(stream.launch(function, config, args)?)
    }
}

fn recurrent_config(spec: &KernelSpec, batch: u32, model: &QwenModelSpec) -> LaunchConfig {
    let v_tiles = spec.constexprs["V_TILES"];
    launch_config(spec, [v_tiles, batch * model.gdn_num_v_heads as u32, 1])
}

fn validate_spec(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let expected_args: &[(&str, &str)] = match spec.name.as_str() {
        PREFILL_PREPARE_KERNEL => PREFILL_PREPARE_ARGS,
        PREFILL_KERNEL | RECURRENT_KERNEL | RECURRENT_K8_KERNEL => {
            abi::expected_arguments("gdn_recurrent_prepared").expect("gdn_recurrent_prepared ABI")
        }
        CONV_PREPARE_BA_KERNEL
        | CONV_PREPARE_BA_K8_KERNEL
        | CONV_PREPARE_BA_WINDOW_KERNEL
        | CONV_PREPARE_BA_K8_WINDOW_KERNEL => CONV_PREPARE_BA_ARGS,
        GATED_RMS_NORM_KERNEL | GATED_RMS_NORM_V2_KERNEL => GATED_RMS_NORM_ARGS,
        BATCH_COMMIT_RESTORE_KERNEL => BATCH_COMMIT_RESTORE_ARGS,
        DELTA_REPLAY_K8_KERNEL => DELTA_REPLAY_ARGS,
        FLUSH_DELTA_REPLAY_KERNEL => FLUSH_DELTA_REPLAY_ARGS,
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected gdn_cuda kernel {other}"
            )));
        }
    };
    check_entry_symbol(spec)?;
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 shared memory bytes, found {}",
            spec.name, spec.shared_memory_bytes
        )));
    }
    check_arguments(spec, "gdn_cuda", expected_args)?;
    let get = |key: &str| constexpr(spec, key);
    if matches!(
        spec.name.as_str(),
        GATED_RMS_NORM_KERNEL | GATED_RMS_NORM_V2_KERNEL
    ) {
        let hv = get("HV")?;
        let v = get("V")?;
        let value_dim = get("VALUE_DIM")?;
        if hv != model.gdn_num_v_heads as u32
            || v != model.gdn_v_dim as u32
            || value_dim != model.gdn_value_dim() as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported norm geometry HV={hv} V={v} VALUE_DIM={value_dim}",
                spec.name
            )));
        }
        let expected_warps = if spec.name == GATED_RMS_NORM_V2_KERNEL {
            4
        } else {
            1
        };
        return check_warps(spec, expected_warps);
    }
    if spec.name == BATCH_COMMIT_RESTORE_KERNEL {
        let conv_dim = get("CONV_DIM")?;
        let state_len = get("STATE_LEN")?;
        let index_dim = get("INDEX_DIM")?;
        let ring = get("RING")?;
        if conv_dim != model.gdn_conv_dim() as u32
            || state_len != 7
            || index_dim != model.qsa_index_dim as u32
            || ring != 8
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported batch commit geometry CONV_DIM={conv_dim} STATE_LEN={state_len} \
                 INDEX_DIM={index_dim} RING={ring}",
                spec.name
            )));
        }
        return check_warps(spec, 4);
    }
    let h = get("H")?;
    let hv = get("HV")?;
    let k = get("K")?;
    let v = get("V")?;
    if h != model.gdn_num_k_heads as u32
        || hv != model.gdn_num_v_heads as u32
        || k != model.gdn_k_dim as u32
        || v != model.gdn_v_dim as u32
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported head geometry H={h} HV={hv} K={k} V={v}",
            spec.name
        )));
    }
    if spec.name == PREFILL_PREPARE_KERNEL {
        let conv_dim = get("CONV_DIM")?;
        if conv_dim != model.gdn_conv_dim() as u32 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported CONV_DIM={conv_dim}",
                spec.name
            )));
        }
        return check_warps(spec, 1);
    }
    if matches!(
        spec.name.as_str(),
        CONV_PREPARE_BA_KERNEL
            | CONV_PREPARE_BA_K8_KERNEL
            | CONV_PREPARE_BA_WINDOW_KERNEL
            | CONV_PREPARE_BA_K8_WINDOW_KERNEL
    ) {
        let expected_tokens = if matches!(
            spec.name.as_str(),
            CONV_PREPARE_BA_K8_KERNEL | CONV_PREPARE_BA_K8_WINDOW_KERNEL
        ) {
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
        if conv_dim != model.gdn_conv_dim() as u32
            || seqlen != expected_tokens
            || state_len != 7
            || snapshot_tokens != expected_tokens
            || stride_conv_state_seq != model.gdn_conv_state_seq_stride()
            || stride_state_indices != expected_tokens
            || ba_stride != model.gdn_ba_stride() as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported conv_prepare_ba geometry CONV_DIM={conv_dim} SEQLEN={seqlen} \
                 STATE_LEN={state_len} SNAPSHOT_TOKENS={snapshot_tokens} \
                 STRIDE_CONV_STATE_SEQ={stride_conv_state_seq} \
                 STRIDE_STATE_INDICES={stride_state_indices} BA_STRIDE={ba_stride}",
                spec.name
            )));
        }
        return check_warps(spec, 4);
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
    if matches!(
        spec.name.as_str(),
        DELTA_REPLAY_K8_KERNEL | FLUSH_DELTA_REPLAY_KERNEL
    ) {
        let max_steps = get("MAX_STEPS")?;
        if max_steps != 8 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected MAX_STEPS=8, found {max_steps}",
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

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_delta_replay(directory: &Path) {
    write_mock_pack_entries(directory, true);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_delta_replay: bool) {
    use super::cuda_pack_test::{entry, write_pack};
    use serde_json::{Value, json};

    let heads = |mut extra: Value| {
        let mut constexprs = json!({"H": 16, "HV": 48, "K": 128, "V": 128});
        let map = constexprs.as_object_mut().unwrap();
        map.append(extra.as_object_mut().unwrap());
        constexprs
    };
    let conv_prepare = |name, args, grid, tokens: u32| {
        let constexprs = heads(json!({
            "CONV_DIM": 10240, "SEQLEN": tokens, "STATE_LEN": 7, "SNAPSHOT_TOKENS": tokens,
            "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": tokens, "BA_STRIDE": 96,
        }));
        entry(name, args, grid, 4, constexprs)
    };
    let recurrent = |name, args, grid, mut extra: Value| {
        let mut tiles = json!({"LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16});
        let map = tiles.as_object_mut().unwrap();
        map.append(extra.as_object_mut().unwrap());
        entry(name, args, grid, 2, heads(tiles))
    };
    let norm = |name, grid, warps| {
        let constexprs = json!({"HV": 48, "V": 128, "VALUE_DIM": 6144});
        entry(name, GATED_RMS_NORM_ARGS, grid, warps, constexprs)
    };
    // The loader skips retired kernels by name, before it looks at anything else.
    let retired = |name| entry(name, &[], "(16, B * 48, 1)", 2, json!({}));

    let rec_args = abi::expected_arguments("gdn_recurrent_prepared").unwrap();
    let rec_grid = "(16, B * 48, 1)";
    let mut entries = vec![
        entry(
            PREFILL_PREPARE_KERNEL,
            PREFILL_PREPARE_ARGS,
            "(M, 80, 1)",
            1,
            heads(json!({"CONV_DIM": 10240})),
        ),
        entry(
            PREFILL_KERNEL,
            rec_args,
            rec_grid,
            2,
            heads(json!({"LANES_PER_ROW": 8, "R_V": 1, "WARPS_PER_BLOCK": 2, "V_TILES": 16})),
        ),
        recurrent(
            RECURRENT_KERNEL,
            rec_args,
            rec_grid,
            json!({"STREAMING_STORE": 0}),
        ),
        recurrent(
            RECURRENT_K8_KERNEL,
            rec_args,
            rec_grid,
            json!({
                "STREAMING_STORE": 0, "SEQLEN": 8, "SNAPSHOT_TOKENS": 8, "STRIDE_STATE_INDICES": 8
            }),
        ),
        conv_prepare(
            CONV_PREPARE_BA_KERNEL,
            CONV_PREPARE_BA_ARGS,
            "(B, 80, 1)",
            5,
        ),
        conv_prepare(
            CONV_PREPARE_BA_K8_KERNEL,
            CONV_PREPARE_BA_ARGS,
            "(B, 80, 1)",
            8,
        ),
        conv_prepare(
            CONV_PREPARE_BA_WINDOW_KERNEL,
            CONV_PREPARE_BA_ARGS,
            "(B, 80, 1)",
            5,
        ),
        conv_prepare(
            CONV_PREPARE_BA_K8_WINDOW_KERNEL,
            CONV_PREPARE_BA_ARGS,
            "(B, 80, 1)",
            8,
        ),
        norm(GATED_RMS_NORM_KERNEL, "(M, 48, 1)", 1),
        entry(
            BATCH_COMMIT_RESTORE_KERNEL,
            BATCH_COMMIT_RESTORE_ARGS,
            "(80, B, 1)",
            4,
            json!({"CONV_DIM": 10240, "STATE_LEN": 7, "INDEX_DIM": 128, "RING": 8}),
        ),
    ];
    // Spelled out, not taken from IGNORED_KERNELS: a name missing there must fail the tests.
    entries.extend(
        [
            "gdn_recurrent_warp_k8_fused_norm",
            "gdn_recurrent_delta_replay_k8_fused_norm",
            "gdn_recurrent_delta_replay_k8_v2",
            "gdn_recurrent_warp_tree_k8",
            "gdn_conv_prepare_ba_tree_k8_cuda",
            "gdn_recurrent_delta_replay_tree_k8",
            "ple_short_conv_tree_k8_cuda",
        ]
        .map(retired),
    );
    if include_delta_replay {
        entries.extend([
            norm(GATED_RMS_NORM_V2_KERNEL, "(M, 12, 1)", 4),
            recurrent(
                DELTA_REPLAY_K8_KERNEL,
                DELTA_REPLAY_ARGS,
                rec_grid,
                json!({"STREAMING_STORE": 0, "MAX_STEPS": 8}),
            ),
            recurrent(
                FLUSH_DELTA_REPLAY_KERNEL,
                FLUSH_DELTA_REPLAY_ARGS,
                rec_grid,
                json!({"MAX_STEPS": 8}),
            ),
        ]);
    }
    write_pack(directory, "gdn_warp.cubin", entries);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::TempDir;

    const MODEL: QwenModelSpec = QwenModelSpec::QWEN38_FLASH_NEXT;

    #[test]
    fn ignores_retired_entries_and_loads_gated_rms_norm() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("gdn-cuda");
        write_mock_pack_with_delta_replay(&pack.0);
        let backend =
            GdnCudaBackend::load_with_spec(&ctx, &pack.0, true, true, true, MODEL).unwrap();
        for name in IGNORED_KERNELS {
            assert!(!backend.functions.contains_key(*name));
        }
        let config = backend.gated_rms_norm_config(3072);
        assert_eq!(config.grid, [3072, 48, 1]);
        assert_eq!(config.block, [32, 1, 1]);
        assert_eq!(config.shared_memory_bytes, 0);
    }

    #[test]
    fn keeps_legacy_packs_compatible() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let legacy_dir = TempDir::new("gdn-cuda");
        write_mock_pack(&legacy_dir.0);
        let legacy =
            GdnCudaBackend::load_with_spec(&ctx, &legacy_dir.0, true, false, true, MODEL).unwrap();
        assert!(!legacy.has_delta_replay());
        assert!(!legacy.has_gated_rms_norm_v2());
    }

    #[test]
    fn loads_v16_delta_replay_and_gated_rms_norm_v2_entries() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let dir = TempDir::new("gdn-cuda");
        write_mock_pack_with_delta_replay(&dir.0);
        let backend =
            GdnCudaBackend::load_with_spec(&ctx, &dir.0, true, true, true, MODEL).unwrap();
        assert!(backend.has_delta_replay());
        assert!(backend.has_gated_rms_norm_v2());
        let norm_v2 = backend.gated_rms_norm_v2_config(3072);
        assert_eq!(norm_v2.grid, [3072, 12, 1]);
        assert_eq!(norm_v2.block, [128, 1, 1]);
        assert_eq!(norm_v2.shared_memory_bytes, 0);
    }
}
