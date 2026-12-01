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
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::ExecutorError;
use super::abi;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const PREFILL_PREPARE_KERNEL: &str = "gdn_prefill_prepare";
pub(crate) const PREFILL_KERNEL: &str = "gdn_prefill_warp";
pub(crate) const RECURRENT_KERNEL: &str = "gdn_recurrent_warp";
pub(crate) const RECURRENT_K8_KERNEL: &str = "gdn_recurrent_warp_k8";
pub(crate) const RECURRENT_K8_FUSED_NORM_KERNEL: &str = "gdn_recurrent_warp_k8_fused_norm";
pub(crate) const CONV_PREPARE_BA_KERNEL: &str = "gdn_conv_prepare_ba_cuda";
pub(crate) const CONV_PREPARE_BA_K8_KERNEL: &str = "gdn_conv_prepare_ba_k8_cuda";
pub(crate) const CONV_PREPARE_BA_WINDOW_KERNEL: &str = "gdn_conv_prepare_ba_window_cuda";
pub(crate) const CONV_PREPARE_BA_K8_WINDOW_KERNEL: &str = "gdn_conv_prepare_ba_k8_window_cuda";
pub(crate) const GATED_RMS_NORM_KERNEL: &str = "gdn_gated_rms_norm_cuda";
pub(crate) const GATED_RMS_NORM_V2_KERNEL: &str = "gdn_gated_rms_norm_v2_cuda";
pub(crate) const BATCH_COMMIT_RESTORE_KERNEL: &str = "gdn_batch_commit_restore_cuda";
pub(crate) const RECURRENT_TREE_K8_KERNEL: &str = "gdn_recurrent_warp_tree_k8";
pub(crate) const CONV_PREPARE_BA_TREE_K8_KERNEL: &str = "gdn_conv_prepare_ba_tree_k8_cuda";
pub(crate) const PLE_SHORT_CONV_TREE_K8_KERNEL: &str = "ple_short_conv_tree_k8_cuda";
pub(crate) const DELTA_REPLAY_K8_KERNEL: &str = "gdn_recurrent_delta_replay_k8";
pub(crate) const DELTA_REPLAY_K8_V2_KERNEL: &str = "gdn_recurrent_delta_replay_k8_v2";
pub(crate) const DELTA_REPLAY_K8_FUSED_NORM_KERNEL: &str =
    "gdn_recurrent_delta_replay_k8_fused_norm";
pub(crate) const DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL: &str =
    "gdn_recurrent_delta_replay_k8_batch_fused_norm";
pub(crate) const DELTA_REPLAY_TREE_K8_KERNEL: &str = "gdn_recurrent_delta_replay_tree_k8";
pub(crate) const FLUSH_DELTA_REPLAY_KERNEL: &str = "gdn_flush_delta_replay_cuda";

const CORE_KERNEL_NAMES: [&str; 3] = [PREFILL_PREPARE_KERNEL, PREFILL_KERNEL, RECURRENT_KERNEL];
const DECODE_FAST_KERNEL_NAMES: [&str; 2] = [CONV_PREPARE_BA_KERNEL, GATED_RMS_NORM_KERNEL];
const K8_KERNEL_NAMES: [&str; 2] = [RECURRENT_K8_KERNEL, CONV_PREPARE_BA_K8_KERNEL];
const TREE_KERNEL_NAMES: [&str; 3] = [
    RECURRENT_TREE_K8_KERNEL,
    CONV_PREPARE_BA_TREE_K8_KERNEL,
    PLE_SHORT_CONV_TREE_K8_KERNEL,
];
const DELTA_REPLAY_KERNEL_NAMES: [&str; 4] = [
    DELTA_REPLAY_K8_KERNEL,
    DELTA_REPLAY_K8_FUSED_NORM_KERNEL,
    DELTA_REPLAY_TREE_K8_KERNEL,
    FLUSH_DELTA_REPLAY_KERNEL,
];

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

const RECURRENT_FUSED_NORM_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("gated_out_ptr", "*bf16"),
    ("cta_sq_ptr", "*fp32"),
    ("cta_done_ptr", "*u32"),
    ("eps", "fp32"),
    ("qkvz_stride", "i32"),
    ("indices_seq_stride", "i32"),
];

const RECURRENT_TREE_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
    ("tree_parent", "*i32"),
];

const CONV_PREPARE_BA_TREE_ARGS: &[(&str, &str)] = &[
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
    ("tree_conv_anc_ptr", "*i32"),
];

const PLE_SHORT_CONV_TREE_ARGS: &[(&str, &str)] = &[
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
    ("tree_ple_anc_ptr", "*i32"),
    ("tokens", "i32"),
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

const DELTA_REPLAY_FUSED_NORM_ARGS: &[(&str, &str)] = &[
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
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("gated_out_ptr", "*bf16"),
    ("cta_sq_ptr", "*fp32"),
    ("cta_done_ptr", "*u32"),
    ("eps", "fp32"),
    ("qkvz_stride", "i32"),
];

const DELTA_REPLAY_BATCH_FUSED_NORM_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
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
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("gated_out_ptr", "*bf16"),
    ("eps", "fp32"),
    ("qkvz_stride", "i32"),
];

const DELTA_REPLAY_TREE_ARGS: &[(&str, &str)] = &[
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
    ("tree_parent", "*i32"),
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
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnCudaBackend<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        require_decode_fast: bool,
        require_gated_rms_norm: bool,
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
        if require_gated_rms_norm && !specs.contains_key(GATED_RMS_NORM_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "--gdn-prefill-norm-cuda requires {GATED_RMS_NORM_KERNEL} in gdn_cuda kernel set \
                 (rebuild with tools/build_kernels.py --set gdn_cuda)"
            )));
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
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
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

    pub fn has_conv_window(&self, require_k8: bool) -> bool {
        self.functions.contains_key(CONV_PREPARE_BA_WINDOW_KERNEL)
            && (!require_k8
                || self
                    .functions
                    .contains_key(CONV_PREPARE_BA_K8_WINDOW_KERNEL))
    }

    pub fn launch_conv_prepare_ba_window(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_ARGS.len());
        let spec = self.specs.get(CONV_PREPARE_BA_WINDOW_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "--gdn-linear-conv-window-commit requires {CONV_PREPARE_BA_WINDOW_KERNEL} in gdn_cuda \
                 (rebuild with tools/build_kernels.py --set gdn_cuda)"
            ))
        })?;
        let function = &self.functions[CONV_PREPARE_BA_WINDOW_KERNEL];
        let config = LaunchConfig::new(
            [batch, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        Ok(stream.launch(function, config, args)?)
    }

    pub fn launch_conv_prepare_ba_k8_window(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_ARGS.len());
        let spec = self
            .specs
            .get(CONV_PREPARE_BA_K8_WINDOW_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "--gdn-linear-conv-window-commit requires {CONV_PREPARE_BA_K8_WINDOW_KERNEL} in gdn_cuda \
                     (rebuild with tools/build_kernels.py --set gdn_cuda)"
                ))
            })?;
        let function = &self.functions[CONV_PREPARE_BA_K8_WINDOW_KERNEL];
        let config = LaunchConfig::new(
            [batch, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        Ok(stream.launch(function, config, args)?)
    }

    pub fn has_gated_rms_norm(&self) -> bool {
        self.functions.contains_key(GATED_RMS_NORM_KERNEL)
    }

    pub fn has_gated_rms_norm_v2(&self) -> bool {
        self.functions.contains_key(GATED_RMS_NORM_V2_KERNEL)
    }

    pub fn gated_rms_norm_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[GATED_RMS_NORM_KERNEL];
        LaunchConfig::new(
            [tokens, 48, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn gated_rms_norm_v2_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[GATED_RMS_NORM_V2_KERNEL];
        LaunchConfig::new(
            [tokens, 12, 1],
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

    pub fn has_recurrent_k8_fused_norm(&self) -> bool {
        self.functions.contains_key(RECURRENT_K8_FUSED_NORM_KERNEL)
    }

    pub fn recurrent_k8_fused_norm_v_tiles(&self) -> Option<usize> {
        self.specs
            .get(RECURRENT_K8_FUSED_NORM_KERNEL)
            .map(|spec| spec.constexprs["V_TILES"] as usize)
    }

    pub fn recurrent_k8_fused_norm_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_K8_FUSED_NORM_KERNEL], batch)
    }

    pub fn launch_recurrent_k8_fused_norm(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), RECURRENT_FUSED_NORM_ARGS.len());
        let function = &self.functions[RECURRENT_K8_FUSED_NORM_KERNEL];
        let config = self.recurrent_k8_fused_norm_config(batch);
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

    pub fn has_tree(&self) -> bool {
        TREE_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn recurrent_tree_k8_function(&self) -> &Function<'ctx> {
        &self.functions[RECURRENT_TREE_K8_KERNEL]
    }

    pub fn recurrent_tree_k8_config(&self, batch: u32) -> LaunchConfig {
        recurrent_config(&self.specs[RECURRENT_TREE_K8_KERNEL], batch)
    }

    pub fn launch_conv_prepare_ba_tree_k8(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_TREE_ARGS.len());
        let spec = &self.specs[CONV_PREPARE_BA_TREE_K8_KERNEL];
        let function = &self.functions[CONV_PREPARE_BA_TREE_K8_KERNEL];
        let config = LaunchConfig::new(
            [batch, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        Ok(stream.launch(function, config, args)?)
    }

    pub fn launch_ple_short_conv_tree_k8(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), PLE_SHORT_CONV_TREE_ARGS.len());
        let spec = &self.specs[PLE_SHORT_CONV_TREE_K8_KERNEL];
        let function = &self.functions[PLE_SHORT_CONV_TREE_K8_KERNEL];
        let config = LaunchConfig::new(
            [tokens, 80, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        Ok(stream.launch(function, config, args)?)
    }

    pub fn has_delta_replay(&self) -> bool {
        DELTA_REPLAY_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn has_delta_replay_v2(&self) -> bool {
        self.functions.contains_key(DELTA_REPLAY_K8_V2_KERNEL)
    }

    pub fn launch_delta_replay_k8(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_ARGS.len());
        let function = &self.functions[DELTA_REPLAY_K8_KERNEL];
        let config = recurrent_config(&self.specs[DELTA_REPLAY_K8_KERNEL], batch);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn launch_delta_replay_k8_v2(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_ARGS.len());
        let function = &self.functions[DELTA_REPLAY_K8_V2_KERNEL];
        let config = recurrent_config(&self.specs[DELTA_REPLAY_K8_V2_KERNEL], batch);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn has_delta_replay_batch_fused_norm(&self) -> bool {
        self.functions
            .contains_key(DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL)
            && self
                .specs
                .get(DELTA_REPLAY_K8_KERNEL)
                .is_some_and(|spec| spec.constexprs["LANES_PER_ROW"] == 16)
    }

    pub fn launch_delta_replay_batch_fused_norm(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_BATCH_FUSED_NORM_ARGS.len());
        let name = DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL;
        Ok(stream.launch(
            &self.functions[name],
            recurrent_config(&self.specs[name], batch),
            args,
        )?)
    }

    pub fn launch_delta_replay_k8_fused_norm(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_FUSED_NORM_ARGS.len());
        let function = &self.functions[DELTA_REPLAY_K8_FUSED_NORM_KERNEL];
        let config = recurrent_config(&self.specs[DELTA_REPLAY_K8_FUSED_NORM_KERNEL], batch);
        Ok(stream.launch(function, config, args)?)
    }

    pub fn launch_delta_replay_tree_k8(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(args.len(), DELTA_REPLAY_TREE_ARGS.len());
        let function = &self.functions[DELTA_REPLAY_TREE_K8_KERNEL];
        let config = recurrent_config(&self.specs[DELTA_REPLAY_TREE_K8_KERNEL], batch);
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
        let config = recurrent_config(&self.specs[FLUSH_DELTA_REPLAY_KERNEL], batch);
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
        RECURRENT_K8_FUSED_NORM_KERNEL => RECURRENT_FUSED_NORM_ARGS,
        CONV_PREPARE_BA_KERNEL
        | CONV_PREPARE_BA_K8_KERNEL
        | CONV_PREPARE_BA_WINDOW_KERNEL
        | CONV_PREPARE_BA_K8_WINDOW_KERNEL => CONV_PREPARE_BA_ARGS,
        GATED_RMS_NORM_KERNEL | GATED_RMS_NORM_V2_KERNEL => GATED_RMS_NORM_ARGS,
        BATCH_COMMIT_RESTORE_KERNEL => BATCH_COMMIT_RESTORE_ARGS,
        RECURRENT_TREE_K8_KERNEL => RECURRENT_TREE_ARGS,
        CONV_PREPARE_BA_TREE_K8_KERNEL => CONV_PREPARE_BA_TREE_ARGS,
        PLE_SHORT_CONV_TREE_K8_KERNEL => PLE_SHORT_CONV_TREE_ARGS,
        DELTA_REPLAY_K8_KERNEL | DELTA_REPLAY_K8_V2_KERNEL => DELTA_REPLAY_ARGS,
        DELTA_REPLAY_K8_FUSED_NORM_KERNEL => DELTA_REPLAY_FUSED_NORM_ARGS,
        DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL => DELTA_REPLAY_BATCH_FUSED_NORM_ARGS,
        DELTA_REPLAY_TREE_K8_KERNEL => DELTA_REPLAY_TREE_ARGS,
        FLUSH_DELTA_REPLAY_KERNEL => FLUSH_DELTA_REPLAY_ARGS,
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
    if spec.name == DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL {
        for (key, expected) in [
            ("H", 16),
            ("HV", 48),
            ("K", 128),
            ("V", 128),
            ("VALUE_DIM", 6144),
            ("LANES_PER_ROW", 16),
            ("R_V", 4),
            ("WARPS_PER_BLOCK", 16),
            ("V_TILES", 1),
            ("STREAMING_STORE", 1),
            ("MAX_STEPS", 8),
        ] {
            if get(key)? != expected {
                return Err(ExecutorError::Manifest(format!(
                    "{}: expected {key}={expected}",
                    spec.name
                )));
            }
        }
        if spec.num_warps != 16 || spec.grid != Grid::parse("(1, B * 48, 1)")? {
            return Err(ExecutorError::Manifest(format!(
                "{}: invalid batch fused launch geometry",
                spec.name
            )));
        }
        return Ok(());
    }
    if matches!(
        spec.name.as_str(),
        GATED_RMS_NORM_KERNEL | GATED_RMS_NORM_V2_KERNEL
    ) {
        let hv = get("HV")?;
        let v = get("V")?;
        let value_dim = get("VALUE_DIM")?;
        if hv != 48 || v != 128 || value_dim != 6144 {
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
        if spec.num_warps != expected_warps {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps={expected_warps}, found {}",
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
    if spec.name == PLE_SHORT_CONV_TREE_K8_KERNEL {
        let c = get("C")?;
        let state_len = get("STATE_LEN")?;
        let kernel_size = get("KERNEL_SIZE")?;
        let dilation = get("DILATION")?;
        let max_tokens = get("MAX_TOKENS")?;
        if c != 10_240 || state_len != 9 || kernel_size != 4 || dilation != 3 || max_tokens != 8 {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported ple_short_conv_tree geometry C={c} STATE_LEN={state_len} \
                 KERNEL_SIZE={kernel_size} DILATION={dilation} MAX_TOKENS={max_tokens}",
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
        CONV_PREPARE_BA_KERNEL
            | CONV_PREPARE_BA_K8_KERNEL
            | CONV_PREPARE_BA_WINDOW_KERNEL
            | CONV_PREPARE_BA_K8_WINDOW_KERNEL
            | CONV_PREPARE_BA_TREE_K8_KERNEL
    ) {
        let expected_tokens = if matches!(
            spec.name.as_str(),
            CONV_PREPARE_BA_K8_KERNEL
                | CONV_PREPARE_BA_K8_WINDOW_KERNEL
                | CONV_PREPARE_BA_TREE_K8_KERNEL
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
    if matches!(
        spec.name.as_str(),
        RECURRENT_K8_KERNEL | RECURRENT_TREE_K8_KERNEL
    ) {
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
        RECURRENT_K8_FUSED_NORM_KERNEL | DELTA_REPLAY_K8_FUSED_NORM_KERNEL
    ) {
        let value_dim = get("VALUE_DIM")?;
        if value_dim != 6144 {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected VALUE_DIM=6144, found {value_dim}",
                spec.name
            )));
        }
    }
    if matches!(
        spec.name.as_str(),
        DELTA_REPLAY_K8_KERNEL
            | DELTA_REPLAY_K8_V2_KERNEL
            | DELTA_REPLAY_K8_FUSED_NORM_KERNEL
            | DELTA_REPLAY_TREE_K8_KERNEL
            | FLUSH_DELTA_REPLAY_KERNEL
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
pub(crate) fn write_mock_pack_with_fused_norm(directory: &Path, include_fused_norm: bool) {
    write_mock_pack_entries(directory, include_fused_norm, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_tree(directory: &Path) {
    write_mock_pack_entries(directory, true, true, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_delta_replay(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true);
}

#[cfg(test)]
fn write_mock_pack_entries(
    directory: &Path,
    include_fused_norm: bool,
    include_tree: bool,
    include_delta_replay: bool,
) {
    let cubin = b"fake-gdn-cuda-cubin";
    let hash: String = sha256(cubin)
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    std::fs::write(directory.join("gdn_warp.cubin"), cubin).unwrap();
    let args_json = |items: &[(&str, &str)]| -> Vec<serde_json::Value> {
        items
            .iter()
            .map(|(name, kind)| serde_json::json!({ "name": name, "type": kind }))
            .collect()
    };
    let rec_args = abi::expected_arguments("gdn_recurrent_prepared").unwrap();
    let mut kernels = vec![
        serde_json::json!({
            "name": PREFILL_PREPARE_KERNEL,
            "entry_symbol": PREFILL_PREPARE_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 80, 1)",
            "constexprs": { "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240 },
            "arguments": args_json(PREFILL_PREPARE_ARGS),
        }),
        serde_json::json!({
            "name": PREFILL_KERNEL,
            "entry_symbol": PREFILL_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 8, "R_V": 1, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
            },
            "arguments": args_json(rec_args),
        }),
        serde_json::json!({
            "name": RECURRENT_KERNEL,
            "entry_symbol": RECURRENT_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0,
            },
            "arguments": args_json(rec_args),
        }),
        serde_json::json!({
            "name": RECURRENT_K8_KERNEL,
            "entry_symbol": RECURRENT_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0, "SEQLEN": 8, "SNAPSHOT_TOKENS": 8, "STRIDE_STATE_INDICES": 8,
            },
            "arguments": args_json(rec_args),
        }),
        serde_json::json!({
            "name": CONV_PREPARE_BA_KERNEL,
            "entry_symbol": CONV_PREPARE_BA_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 80, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 5, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 5,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 5, "BA_STRIDE": 96,
            },
            "arguments": args_json(CONV_PREPARE_BA_ARGS),
        }),
        serde_json::json!({
            "name": CONV_PREPARE_BA_K8_KERNEL,
            "entry_symbol": CONV_PREPARE_BA_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 80, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 8, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 8,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 8, "BA_STRIDE": 96,
            },
            "arguments": args_json(CONV_PREPARE_BA_ARGS),
        }),
        serde_json::json!({
            "name": CONV_PREPARE_BA_WINDOW_KERNEL,
            "entry_symbol": CONV_PREPARE_BA_WINDOW_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 80, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 5, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 5,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 5, "BA_STRIDE": 96,
            },
            "arguments": args_json(CONV_PREPARE_BA_ARGS),
        }),
        serde_json::json!({
            "name": CONV_PREPARE_BA_K8_WINDOW_KERNEL,
            "entry_symbol": CONV_PREPARE_BA_K8_WINDOW_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(B, 80, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 8, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 8,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 8, "BA_STRIDE": 96,
            },
            "arguments": args_json(CONV_PREPARE_BA_ARGS),
        }),
        serde_json::json!({
            "name": GATED_RMS_NORM_KERNEL,
            "entry_symbol": GATED_RMS_NORM_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 48, 1)",
            "constexprs": { "HV": 48, "V": 128, "VALUE_DIM": 6144 },
            "arguments": args_json(GATED_RMS_NORM_ARGS),
        }),
        serde_json::json!({
            "name": BATCH_COMMIT_RESTORE_KERNEL,
            "entry_symbol": BATCH_COMMIT_RESTORE_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(80, B, 1)",
            "constexprs": { "CONV_DIM": 10240, "STATE_LEN": 7, "INDEX_DIM": 128, "RING": 8 },
            "arguments": args_json(BATCH_COMMIT_RESTORE_ARGS),
        }),
    ];
    if include_fused_norm {
        kernels.push(serde_json::json!({
            "name": RECURRENT_K8_FUSED_NORM_KERNEL,
            "entry_symbol": RECURRENT_K8_FUSED_NORM_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "VALUE_DIM": 6144,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0,
            },
            "arguments": args_json(RECURRENT_FUSED_NORM_ARGS),
        }));
    }
    if include_tree {
        kernels.push(serde_json::json!({
            "name": RECURRENT_TREE_K8_KERNEL,
            "entry_symbol": RECURRENT_TREE_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0, "SEQLEN": 8, "SNAPSHOT_TOKENS": 8, "STRIDE_STATE_INDICES": 8,
            },
            "arguments": args_json(RECURRENT_TREE_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": CONV_PREPARE_BA_TREE_K8_KERNEL,
            "entry_symbol": CONV_PREPARE_BA_TREE_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(80, 1, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 8, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 8,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 8, "BA_STRIDE": 96,
            },
            "arguments": args_json(CONV_PREPARE_BA_TREE_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": PLE_SHORT_CONV_TREE_K8_KERNEL,
            "entry_symbol": PLE_SHORT_CONV_TREE_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(80, 1, 1)",
            "constexprs": {
                "C": 10240, "STATE_LEN": 9, "KERNEL_SIZE": 4, "DILATION": 3, "MAX_TOKENS": 8,
            },
            "arguments": args_json(PLE_SHORT_CONV_TREE_ARGS),
        }));
    }
    if include_delta_replay {
        kernels.push(serde_json::json!({
            "name": GATED_RMS_NORM_V2_KERNEL,
            "entry_symbol": GATED_RMS_NORM_V2_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 12, 1)",
            "constexprs": { "HV": 48, "V": 128, "VALUE_DIM": 6144 },
            "arguments": args_json(GATED_RMS_NORM_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": DELTA_REPLAY_K8_KERNEL,
            "entry_symbol": DELTA_REPLAY_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0, "MAX_STEPS": 8,
            },
            "arguments": args_json(DELTA_REPLAY_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": DELTA_REPLAY_K8_FUSED_NORM_KERNEL,
            "entry_symbol": DELTA_REPLAY_K8_FUSED_NORM_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "VALUE_DIM": 6144,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0, "MAX_STEPS": 8,
            },
            "arguments": args_json(DELTA_REPLAY_FUSED_NORM_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": DELTA_REPLAY_TREE_K8_KERNEL,
            "entry_symbol": DELTA_REPLAY_TREE_K8_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "MAX_STEPS": 8,
            },
            "arguments": args_json(DELTA_REPLAY_TREE_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": FLUSH_DELTA_REPLAY_KERNEL,
            "entry_symbol": FLUSH_DELTA_REPLAY_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(16, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "MAX_STEPS": 8,
            },
            "arguments": args_json(FLUSH_DELTA_REPLAY_ARGS),
        }));
        kernels.push(serde_json::json!({
            "name": DELTA_REPLAY_K8_V2_KERNEL,
            "entry_symbol": DELTA_REPLAY_K8_V2_KERNEL,
            "cubin": "gdn_warp.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(4, B * 48, 1)",
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 32, "R_V": 4, "WARPS_PER_BLOCK": 8, "V_TILES": 4,
                "STREAMING_STORE": 1, "MAX_STEPS": 8,
            },
            "arguments": args_json(DELTA_REPLAY_ARGS),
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
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("sm80-gdn-cuda-test-{}-{id}", std::process::id()));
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
    fn wave_d10c_loads_fused_norm_entry_keeps_v8_compat_and_validates_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v9 = TempDir::new();
        write_mock_pack_with_fused_norm(&v9.0, true);
        let backend = GdnCudaBackend::load(&ctx, &v9.0, true, true, true).unwrap();
        assert!(backend.has_recurrent_k8_fused_norm());
        assert!(backend.has_gated_rms_norm());
        assert_eq!(backend.recurrent_k8_fused_norm_v_tiles(), Some(16));
        let cfg = backend.recurrent_k8_fused_norm_config(1);
        assert_eq!(cfg.grid, [16, 48, 1]);
        assert_eq!(cfg.block, [64, 1, 1]);
        assert_eq!(cfg.shared_memory_bytes, 0);
        let prefill_norm_cfg = backend.gated_rms_norm_config(3072);
        assert_eq!(prefill_norm_cfg.grid, [3072, 48, 1]);
        assert_eq!(prefill_norm_cfg.block, [32, 1, 1]);
        assert_eq!(prefill_norm_cfg.shared_memory_bytes, 0);

        // Legacy 8-entry pack without fused_norm remains 100% compatible.
        let v8 = TempDir::new();
        write_mock_pack_with_fused_norm(&v8.0, false);
        let legacy = GdnCudaBackend::load(&ctx, &v8.0, true, false, true).unwrap();
        assert!(!legacy.has_recurrent_k8_fused_norm());
        assert_eq!(legacy.recurrent_k8_fused_norm_v_tiles(), None);

        // Bad argument name on fused_norm is rejected cleanly.
        let bad = TempDir::new();
        write_mock_pack_with_fused_norm(&bad.0, true);
        let path = bad.0.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace("cta_done_ptr", "wrong_done_ptr");
        std::fs::write(&path, text).unwrap();
        assert!(matches!(
            GdnCudaBackend::load(&ctx, &bad.0, true, false, true),
            Err(ExecutorError::Manifest(msg)) if msg.contains(RECURRENT_K8_FUSED_NORM_KERNEL)
        ));
    }

    #[test]
    fn loads_optional_tree_kernels_and_keeps_legacy_packs_compatible() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let tree_dir = TempDir::new();
        write_mock_pack_with_tree(&tree_dir.0);
        let backend = GdnCudaBackend::load(&ctx, &tree_dir.0, true, false, true).unwrap();
        assert!(backend.has_tree());
        assert_eq!(backend.recurrent_tree_k8_config(1).grid, [16, 48, 1]);

        let legacy_dir = TempDir::new();
        write_mock_pack_with_fused_norm(&legacy_dir.0, true);
        let legacy = GdnCudaBackend::load(&ctx, &legacy_dir.0, true, false, true).unwrap();
        assert!(!legacy.has_tree());
        assert!(!legacy.has_delta_replay());
        assert!(!legacy.has_gated_rms_norm_v2());
    }

    #[test]
    fn loads_v16_delta_replay_and_gated_rms_norm_v2_entries() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let dir = TempDir::new();
        write_mock_pack_with_delta_replay(&dir.0);
        let backend = GdnCudaBackend::load(&ctx, &dir.0, true, true, true).unwrap();
        assert!(backend.has_delta_replay());
        assert!(backend.has_delta_replay_v2());
        assert!(backend.has_gated_rms_norm_v2());
        let norm_v2 = backend.gated_rms_norm_v2_config(3072);
        assert_eq!(norm_v2.grid, [3072, 12, 1]);
        assert_eq!(norm_v2.block, [128, 1, 1]);
        assert_eq!(norm_v2.shared_memory_bytes, 0);
    }
}
