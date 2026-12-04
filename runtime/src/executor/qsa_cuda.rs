//! Raw SM80 CUDA 12-bit smem-histogram QSA selector backend (Unit P4b
//! `--qsa-cuda-select` + Wave Q31 `--qsa-cuda-select-split`).
//!
//! Sources live in `kernels/qsa_cuda/qsa_select_hist.cu` and compile with
//! `tools/build_kernels.py --set qsa_cuda`.
//!
//! Legacy 1-kernel packs containing only `qsa_select_hist_cuda` remain 100%
//! supported (`has_split() == false`). Full 5-kernel packs additionally expose
//! the 4 multi-CTA split-block kernels (`qsa_select_split_{hist,thresh,compact,finalize}_cuda`).

use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, QwenModelSpec, qsa};

pub(crate) const SELECT_KERNEL: &str = "qsa_select_hist_cuda";
pub(crate) const SELECT_SPLIT_HIST_KERNEL: &str = "qsa_select_split_hist_cuda";
pub(crate) const SELECT_SPLIT_THRESH_KERNEL: &str = "qsa_select_split_thresh_cuda";
pub(crate) const SELECT_SPLIT_COMPACT_KERNEL: &str = "qsa_select_split_compact_cuda";
pub(crate) const SELECT_SPLIT_FINALIZE_KERNEL: &str = "qsa_select_split_finalize_cuda";
pub(crate) const TREE_QK_NORM_ROPE_CACHE_KERNEL: &str = "qsa_qk_norm_rope_cache_tree_cuda";
pub(crate) const TREE_INDEX_PREP_KERNEL: &str = "qsa_index_prep_tree_cuda";
pub(crate) const TREE_BLOCK_SCORES_KERNEL: &str = "qsa_tree_block_scores_cuda";
pub(crate) const TREE_REMAP_SELECTION_KERNEL: &str = "qsa_tree_remap_selection_cuda";
pub(crate) const TREE_COMMIT_COMPACT_KERNEL: &str = "qsa_tree_commit_compact_cuda";
pub(crate) const TREE_SHORT_SELECTION_KERNEL: &str = "qsa_tree_short_selection_cuda";

pub(crate) const LEGACY_MAX_SPLIT_ROWS: usize = 16;
pub(crate) const MAX_SPLIT_ROWS: usize = 40;
pub(crate) const PREP_KERNEL: &str = "qsa_prep_fused_cuda";
pub(crate) const HIST12_BINS: usize = 4096;
pub(crate) const CAND_CAP: usize = 3840;
pub(crate) const SPLIT_META_STRIDE: usize = 4;
pub(crate) const SPLIT_MIN_SCORES_TOKENS: u32 = 20480;

pub(crate) fn split_count(tokens: u32) -> u32 {
    (64 / tokens.max(1)).clamp(4, 32)
}

const PREP_ARGS: &[(&str, &str)] = &[
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("index_q_norm_ptr", "*bf16"),
    ("index_k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("q_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("index_q_ptr", "*bf16"),
    ("ring_ptr", "*bf16"),
    ("compressed_ptr", "*bf16"),
    ("ring_snapshots_ptr", "*bf16"),
    ("eps", "fp32"),
    ("ring_mode", "i32"),
];

const SELECT_ARGS: &[(&str, &str)] = &[
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"),
];

const SPLIT_HIST_ARGS: &[(&str, &str)] = &[
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
];

const SPLIT_THRESH_ARGS: &[(&str, &str)] = &[
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
    ("meta_ptr", "*u32"),
];

const SPLIT_COMPACT_ARGS: &[(&str, &str)] = &[
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
];

const SPLIT_FINALIZE_ARGS: &[(&str, &str)] = &[
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
    ("selection_ptr", "*i32"),
];

const TREE_QK_NORM_ROPE_CACHE_ARGS: &[(&str, &str)] = &[
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("rope_positions_ptr", "*i32"),
    ("cache_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("q_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("eps", "fp32"),
];

const TREE_INDEX_PREP_ARGS: &[(&str, &str)] = &[
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("rope_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("tree_conv_anc_ptr", "*i32"),
    ("index_q_ptr", "*bf16"),
    ("ring_ptr", "*bf16"),
    ("ring_snapshots_ptr", "*bf16"),
    ("tree_compressed_ptr", "*bf16"),
    ("eps", "fp32"),
    ("snapshot_tokens", "i32"),
];

const TREE_BLOCK_SCORES_ARGS: &[(&str, &str)] = &[
    ("index_q_ptr", "*bf16"),
    ("tree_compressed_ptr", "*bf16"),
    ("token_request_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("tree_closed_nodes_ptr", "*i32"),
    ("tree_closed_blocks_ptr", "*i32"),
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("snapshot_tokens", "i32"),
];

const TREE_REMAP_SELECTION_ARGS: &[(&str, &str)] = &[
    ("selection_ptr", "*i32"),
    ("tree_path_slots_ptr", "*i32"),
    ("tree_base_len_ptr", "*i32"),
];

const TREE_SHORT_SELECTION_ARGS: &[(&str, &str)] = &[
    ("rope_positions_ptr", "*i32"),
    ("tree_path_slots_ptr", "*i32"),
    ("tree_base_len_ptr", "*i32"),
    ("selection_ptr", "*i32"),
];

const TREE_COMMIT_COMPACT_ARGS: &[(&str, &str)] = &[
    ("k_cache_ptrs", "*u64"),
    ("v_cache_ptrs", "*u64"),
    ("comp_cache_ptrs", "*u64"),
    ("tree_comp_ptrs", "*u64"),
    ("ring_snap_ptrs", "*u64"),
    ("ring_cache_ptrs", "*u64"),
    ("streams_a_ptr", "*bf16"),
    ("path_packed", "u64"),
    ("slot", "i32"),
    ("base_len", "i32"),
    ("accepted_len", "i32"),
    ("snapshot_tokens", "i32"),
    ("page_table_stride", "i32"),
    ("num_qsa_layers", "i32"),
    ("compact_streams", "i32"),
];

/// Scratch buffers for Wave Q31 `--qsa-cuda-select-split` (16 rows = 753,920 B legacy;
/// 40 rows = 1,884,800 B when `--qsa-scores-fused-hist` opts into batched split selection).
/// Allocated ONLY when `options.qsa_cuda_select_split` is enabled (0 B when off).
/// `global_hist` is zeroed once at initialization and self-zeroed by Kernel 2 on every run.
pub(crate) struct QsaCudaSplitScratch<'ctx> {
    max_rows: usize,
    pub global_hist: DeviceBuffer<'ctx, u32>,
    pub meta: DeviceBuffer<'ctx, u32>,
    pub cand_keys: DeviceBuffer<'ctx, u32>,
    pub cand_idx: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> QsaCudaSplitScratch<'ctx> {
    pub const fn device_bytes_for(max_rows: usize) -> usize {
        max_rows * HIST12_BINS * size_of::<u32>()
            + max_rows * SPLIT_META_STRIDE * size_of::<u32>()
            + max_rows * CAND_CAP * size_of::<u32>()
            + max_rows * CAND_CAP * size_of::<i32>()
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn new(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        max_rows: usize,
    ) -> Result<Self, ExecutorError> {
        let hist_len = max_rows * HIST12_BINS;
        let global_hist = ctx.allocate::<u32>(hist_len)?;
        let meta = ctx.allocate::<u32>(max_rows * SPLIT_META_STRIDE)?;
        let cand_keys = ctx.allocate::<u32>(max_rows * CAND_CAP)?;
        let cand_idx = ctx.allocate::<i32>(max_rows * CAND_CAP)?;
        // `allocate_pinned` zeroes host memory; copy once so `global_hist` starts all-zero
        // and stays self-zeroed after every Kernel 2 invocation (zero cuMemset in graphs).
        let zeros = ctx.allocate_pinned::<u32>(hist_len)?;
        stream.copy_from_host_async(&zeros, &global_hist)?;
        stream.record_event()?.synchronize()?;
        Ok(Self {
            max_rows,
            global_hist,
            meta,
            cand_keys,
            cand_idx,
        })
    }
}

struct QsaCudaSplitKernels<'ctx> {
    hist_spec: KernelSpec,
    hist_fn: Function<'ctx>,
    thresh_spec: KernelSpec,
    thresh_fn: Function<'ctx>,
    compact_spec: KernelSpec,
    compact_fn: Function<'ctx>,
    finalize_spec: KernelSpec,
    finalize_fn: Function<'ctx>,
}

struct QsaCudaTreeKernels<'ctx> {
    qk_norm_rope_spec: KernelSpec,
    qk_norm_rope_fn: Function<'ctx>,
    index_prep_spec: KernelSpec,
    index_prep_fn: Function<'ctx>,
    block_scores_spec: KernelSpec,
    block_scores_fn: Function<'ctx>,
    remap_selection_spec: KernelSpec,
    remap_selection_fn: Function<'ctx>,
    commit_compact_spec: KernelSpec,
    commit_compact_fn: Function<'ctx>,
    short_selection: Option<(KernelSpec, Function<'ctx>)>,
}

pub(crate) struct QsaCudaBackend<'ctx> {
    select: Option<(KernelSpec, Function<'ctx>)>,
    split: Option<QsaCudaSplitKernels<'ctx>>,
    tree: Option<QsaCudaTreeKernels<'ctx>>,
    prep: Option<(KernelSpec, Function<'ctx>)>,
}

impl<'ctx> QsaCudaBackend<'ctx> {
    #[cfg(test)]
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        Self::load_for(ctx, directory, true, false)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_for(
        ctx: &'ctx Context,
        directory: &Path,
        select: bool,
        prep: bool,
    ) -> Result<Self, ExecutorError> {
        Self::load_for_with_spec(
            ctx,
            directory,
            select,
            prep,
            QwenModelSpec::QWEN38_FLASH_NEXT,
        )
    }

    pub fn load_for_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        select: bool,
        prep: bool,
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
                "qsa_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        if prep && !specs.contains_key(PREP_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "--qsa-prep-fused-cuda requires {PREP_KERNEL} in qsa_cuda"
            )));
        }
        // Separate cubins let prep alone leave the existing selector and its memory footprint intact.
        specs.retain(|name, _| if name == PREP_KERNEL { prep } else { select });
        if select && !specs.contains_key(SELECT_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "qsa_cuda kernel set is missing {SELECT_KERNEL}"
            )));
        }

        let split_names = [
            SELECT_SPLIT_HIST_KERNEL,
            SELECT_SPLIT_THRESH_KERNEL,
            SELECT_SPLIT_COMPACT_KERNEL,
            SELECT_SPLIT_FINALIZE_KERNEL,
        ];
        let split_present = split_names
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if split_present != 0 && split_present != split_names.len() {
            return Err(ExecutorError::Manifest(
                "qsa_cuda kernel set has an incomplete split-selector entry set (expected 0 or all 4 split kernels)"
                    .to_owned(),
            ));
        }

        let tree_names = [
            TREE_QK_NORM_ROPE_CACHE_KERNEL,
            TREE_INDEX_PREP_KERNEL,
            TREE_BLOCK_SCORES_KERNEL,
            TREE_REMAP_SELECTION_KERNEL,
            TREE_COMMIT_COMPACT_KERNEL,
        ];
        let tree_present = tree_names
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if tree_present != 0 && tree_present != tree_names.len() {
            return Err(ExecutorError::Manifest(
                "qsa_cuda kernel set has an incomplete tree-spec entry set (expected 0 or all 5 tree kernels)"
                    .to_owned(),
            ));
        }

        let images = super::manifest::verify_cubins(directory, specs.values())?;

        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        let select = specs
            .remove(SELECT_KERNEL)
            .zip(functions.remove(SELECT_KERNEL));
        let prep = specs.remove(PREP_KERNEL).zip(functions.remove(PREP_KERNEL));
        let split = if split_present == split_names.len() {
            Some(QsaCudaSplitKernels {
                hist_spec: specs.remove(SELECT_SPLIT_HIST_KERNEL).expect("present"),
                hist_fn: functions.remove(SELECT_SPLIT_HIST_KERNEL).expect("loaded"),
                thresh_spec: specs.remove(SELECT_SPLIT_THRESH_KERNEL).expect("present"),
                thresh_fn: functions
                    .remove(SELECT_SPLIT_THRESH_KERNEL)
                    .expect("loaded"),
                compact_spec: specs.remove(SELECT_SPLIT_COMPACT_KERNEL).expect("present"),
                compact_fn: functions
                    .remove(SELECT_SPLIT_COMPACT_KERNEL)
                    .expect("loaded"),
                finalize_spec: specs.remove(SELECT_SPLIT_FINALIZE_KERNEL).expect("present"),
                finalize_fn: functions
                    .remove(SELECT_SPLIT_FINALIZE_KERNEL)
                    .expect("loaded"),
            })
        } else {
            None
        };
        let tree = if tree_present == tree_names.len() {
            Some(QsaCudaTreeKernels {
                qk_norm_rope_spec: specs
                    .remove(TREE_QK_NORM_ROPE_CACHE_KERNEL)
                    .expect("present"),
                qk_norm_rope_fn: functions
                    .remove(TREE_QK_NORM_ROPE_CACHE_KERNEL)
                    .expect("loaded"),
                index_prep_spec: specs.remove(TREE_INDEX_PREP_KERNEL).expect("present"),
                index_prep_fn: functions.remove(TREE_INDEX_PREP_KERNEL).expect("loaded"),
                block_scores_spec: specs.remove(TREE_BLOCK_SCORES_KERNEL).expect("present"),
                block_scores_fn: functions.remove(TREE_BLOCK_SCORES_KERNEL).expect("loaded"),
                remap_selection_spec: specs.remove(TREE_REMAP_SELECTION_KERNEL).expect("present"),
                remap_selection_fn: functions
                    .remove(TREE_REMAP_SELECTION_KERNEL)
                    .expect("loaded"),
                commit_compact_spec: specs.remove(TREE_COMMIT_COMPACT_KERNEL).expect("present"),
                commit_compact_fn: functions
                    .remove(TREE_COMMIT_COMPACT_KERNEL)
                    .expect("loaded"),
                short_selection: specs
                    .remove(TREE_SHORT_SELECTION_KERNEL)
                    .zip(functions.remove(TREE_SHORT_SELECTION_KERNEL)),
            })
        } else {
            None
        };
        Ok(Self {
            select,
            prep,
            split,
            tree,
        })
    }

    pub fn function(&self) -> &Function<'ctx> {
        &self.select.as_ref().expect("selector loaded").1
    }

    pub fn config(&self, tokens: u32) -> LaunchConfig {
        LaunchConfig::new(
            [tokens, 1, 1],
            [
                self.select.as_ref().expect("selector loaded").0.num_warps * 32,
                1,
                1,
            ],
            0,
        )
    }

    pub fn has_select(&self) -> bool {
        self.select.is_some()
    }

    pub fn launch_prep(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let (spec, function) = self.prep.as_ref().expect("fused prep loaded");
        launch_checked(stream, spec, function, tokens, 1, arguments)
    }

    pub fn has_split(&self) -> bool {
        self.split.is_some()
    }

    pub fn launch_split_hist(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        splits: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let split = self.split.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda split kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &split.hist_spec,
            &split.hist_fn,
            tokens,
            splits,
            arguments,
        )
    }

    pub fn launch_split_thresh(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let split = self.split.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda split kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &split.thresh_spec,
            &split.thresh_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn launch_split_compact(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        splits: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let split = self.split.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda split kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &split.compact_spec,
            &split.compact_fn,
            tokens,
            splits,
            arguments,
        )
    }

    pub fn launch_split_finalize(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let split = self.split.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda split kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &split.finalize_spec,
            &split.finalize_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn has_tree(&self) -> bool {
        self.tree.is_some()
    }

    pub fn has_tree_short_selection(&self) -> bool {
        self.tree
            .as_ref()
            .is_some_and(|tree| tree.short_selection.is_some())
    }

    pub fn launch_tree_short_selection(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let (spec, func) = self
            .tree
            .as_ref()
            .and_then(|tree| tree.short_selection.as_ref())
            .ok_or_else(|| {
                ExecutorError::Manifest(
                    "qsa_cuda tree short-selection kernel not loaded".to_owned(),
                )
            })?;
        launch_checked(stream, spec, func, tokens, 1, arguments)
    }

    pub fn launch_tree_qk_norm_rope_cache(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let tree = self.tree.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda tree kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &tree.qk_norm_rope_spec,
            &tree.qk_norm_rope_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn launch_tree_index_prep(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let tree = self.tree.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda tree kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &tree.index_prep_spec,
            &tree.index_prep_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn launch_tree_block_scores(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let tree = self.tree.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda tree kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &tree.block_scores_spec,
            &tree.block_scores_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn launch_tree_remap_selection(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let tree = self.tree.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda tree kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &tree.remap_selection_spec,
            &tree.remap_selection_fn,
            tokens,
            1,
            arguments,
        )
    }

    pub fn launch_tree_commit_compact(
        &self,
        stream: &Stream<'ctx>,
        blocks_y: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let tree = self.tree.as_ref().ok_or_else(|| {
            ExecutorError::Manifest("qsa_cuda tree kernels not loaded".to_owned())
        })?;
        launch_checked(
            stream,
            &tree.commit_compact_spec,
            &tree.commit_compact_fn,
            1,
            blocks_y,
            arguments,
        )
    }
}

fn launch_checked<'ctx>(
    stream: &Stream<'ctx>,
    spec: &KernelSpec,
    function: &Function<'ctx>,
    tokens: u32,
    splits: u32,
    arguments: &[KernelArg<'ctx, '_>],
) -> Result<(), ExecutorError> {
    if arguments.len() != spec.arguments.len() {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    let grid = spec.grid.evaluate(GridVariables {
        m: tokens,
        b: tokens,
        n: splits,
    })?;
    stream.launch(
        function,
        LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
        arguments,
    )?;
    Ok(())
}

fn expected_constexprs(pairs: &[(&str, u32)]) -> BTreeMap<String, u32> {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

fn validate_spec(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let block_topk = qsa::BLOCK_TOPK as u32;
    let ratio = qsa::COMPRESS_RATIO as u32;
    let sel_stride = qsa::SELECTION_STRIDE as u32;
    let hist12_bins = HIST12_BINS as u32;
    let cand_cap = CAND_CAP as u32;
    let prep_grid = format!("(M, {}, 1)", model.qsa_prep_grid_y());
    let tree_qk_grid = format!("(M, {}, 1)", model.qsa_tree_qk_grid_y());

    let (expected_args, expected_grid_str, expected_consts, expected_warps): (
        &[(&str, &str)],
        &str,
        BTreeMap<String, u32>,
        u32,
    ) = match spec.name.as_str() {
        PREP_KERNEL => (
            PREP_ARGS,
            &prep_grid,
            expected_constexprs(&[("RATIO", ratio), ("RING", qsa::RING as u32)]),
            1,
        ),
        SELECT_KERNEL => (
            SELECT_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
            ]),
            16,
        ),
        SELECT_SPLIT_HIST_KERNEL => (
            SPLIT_HIST_ARGS,
            "(M, N, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
            16,
        ),
        SELECT_SPLIT_THRESH_KERNEL => (
            SPLIT_THRESH_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
            16,
        ),
        SELECT_SPLIT_COMPACT_KERNEL => (
            SPLIT_COMPACT_ARGS,
            "(M, N, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("CAND_CAP", cand_cap),
            ]),
            16,
        ),
        SELECT_SPLIT_FINALIZE_KERNEL => (
            SPLIT_FINALIZE_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
                ("CAND_CAP", cand_cap),
            ]),
            16,
        ),
        TREE_QK_NORM_ROPE_CACHE_KERNEL => (
            TREE_QK_NORM_ROPE_CACHE_ARGS,
            &tree_qk_grid,
            expected_constexprs(&[
                ("HEADS", model.qsa_num_heads as u32),
                ("KV_HEADS", model.qsa_kv_heads as u32),
                ("D", model.qsa_head_dim as u32),
                ("ROT", 64),
                ("PAGE", qsa::PAGE as u32),
            ]),
            8,
        ),
        TREE_INDEX_PREP_KERNEL => (
            TREE_INDEX_PREP_ARGS,
            "(M, 5, 1)",
            expected_constexprs(&[
                ("INDEX_HEADS", qsa::INDEX_HEADS as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                ("ROT", 64),
                ("RATIO", ratio),
                ("RING", qsa::RING as u32),
            ]),
            4,
        ),
        TREE_BLOCK_SCORES_KERNEL => (
            TREE_BLOCK_SCORES_ARGS,
            "(M, 2, 1)",
            expected_constexprs(&[
                ("INDEX_HEADS", qsa::INDEX_HEADS as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                (
                    "MAX_CLOSED_BLOCKS",
                    super::tree_spec::MAX_TREE_CLOSED_BLOCKS as u32,
                ),
            ]),
            4,
        ),
        TREE_REMAP_SELECTION_KERNEL => (
            TREE_REMAP_SELECTION_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("SEL_STRIDE", sel_stride),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ]),
            8,
        ),
        TREE_COMMIT_COMPACT_KERNEL => (
            TREE_COMMIT_COMPACT_ARGS,
            "(1, N, 1)",
            expected_constexprs(&[
                ("KV_HEADS", qsa::KV_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                ("RATIO", ratio),
                ("RING", qsa::RING as u32),
                ("PAGE", qsa::PAGE as u32),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ]),
            8,
        ),
        TREE_SHORT_SELECTION_KERNEL => (
            TREE_SHORT_SELECTION_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("SEL_STRIDE", sel_stride),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ]),
            8,
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected qsa_cuda kernel {}",
                spec.name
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
            "{}: argument list does not match the qsa_cuda ABI",
            spec.name
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "{}: invalid grid (expected {expected_grid_str})",
            spec.name
        )));
    }
    if spec.constexprs != expected_consts {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported qsa_cuda geometry (expected {expected_consts:?}, got {:?})",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_tree(directory: &Path) {
    write_mock_pack_entries(directory, true, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy(directory: &Path) {
    write_mock_pack_entries(directory, false, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_split: bool, include_tree: bool) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock qsa_select_hist cubin";
    std::fs::write(directory.join("qsa_select_hist.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let block_topk = qsa::BLOCK_TOPK as u32;
    let ratio = qsa::COMPRESS_RATIO as u32;
    let sel_stride = qsa::SELECTION_STRIDE as u32;
    let hist12_bins = HIST12_BINS as u32;
    let cand_cap = CAND_CAP as u32;

    let mut entries: Vec<(&str, &[(&str, &str)], Vec<(&str, u32)>, &str, u32)> = vec![(
        SELECT_KERNEL,
        SELECT_ARGS,
        vec![
            ("BLOCK_TOPK", block_topk),
            ("RATIO", ratio),
            ("SEL_STRIDE", sel_stride),
        ],
        "(M, 1, 1)",
        16,
    )];
    if include_split {
        entries.push((
            PREP_KERNEL,
            PREP_ARGS,
            vec![("RATIO", ratio), ("RING", qsa::RING as u32)],
            "(M, 33, 1)",
            1,
        ));
        entries.push((
            SELECT_SPLIT_HIST_KERNEL,
            SPLIT_HIST_ARGS,
            vec![
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ],
            "(M, N, 1)",
            16,
        ));
        entries.push((
            SELECT_SPLIT_THRESH_KERNEL,
            SPLIT_THRESH_ARGS,
            vec![
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ],
            "(M, 1, 1)",
            16,
        ));
        entries.push((
            SELECT_SPLIT_COMPACT_KERNEL,
            SPLIT_COMPACT_ARGS,
            vec![
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("CAND_CAP", cand_cap),
            ],
            "(M, N, 1)",
            16,
        ));
        entries.push((
            SELECT_SPLIT_FINALIZE_KERNEL,
            SPLIT_FINALIZE_ARGS,
            vec![
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
                ("CAND_CAP", cand_cap),
            ],
            "(M, 1, 1)",
            16,
        ));
    }
    if include_tree {
        entries.push((
            TREE_QK_NORM_ROPE_CACHE_KERNEL,
            TREE_QK_NORM_ROPE_CACHE_ARGS,
            vec![
                ("HEADS", qsa::NUM_HEADS as u32),
                ("KV_HEADS", qsa::KV_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("ROT", 64),
                ("PAGE", qsa::PAGE as u32),
            ],
            "(M, 28, 1)",
            8,
        ));
        entries.push((
            TREE_INDEX_PREP_KERNEL,
            TREE_INDEX_PREP_ARGS,
            vec![
                ("INDEX_HEADS", qsa::INDEX_HEADS as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                ("ROT", 64),
                ("RATIO", ratio),
                ("RING", qsa::RING as u32),
            ],
            "(M, 5, 1)",
            4,
        ));
        entries.push((
            TREE_BLOCK_SCORES_KERNEL,
            TREE_BLOCK_SCORES_ARGS,
            vec![
                ("INDEX_HEADS", qsa::INDEX_HEADS as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                (
                    "MAX_CLOSED_BLOCKS",
                    super::tree_spec::MAX_TREE_CLOSED_BLOCKS as u32,
                ),
            ],
            "(M, 2, 1)",
            4,
        ));
        entries.push((
            TREE_REMAP_SELECTION_KERNEL,
            TREE_REMAP_SELECTION_ARGS,
            vec![
                ("SEL_STRIDE", sel_stride),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ],
            "(M, 1, 1)",
            8,
        ));
        entries.push((
            TREE_COMMIT_COMPACT_KERNEL,
            TREE_COMMIT_COMPACT_ARGS,
            vec![
                ("KV_HEADS", qsa::KV_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("INDEX_DIM", qsa::INDEX_DIM as u32),
                ("RATIO", ratio),
                ("RING", qsa::RING as u32),
                ("PAGE", qsa::PAGE as u32),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ],
            "(1, N, 1)",
            8,
        ));
        entries.push((
            TREE_SHORT_SELECTION_KERNEL,
            TREE_SHORT_SELECTION_ARGS,
            vec![
                ("SEL_STRIDE", sel_stride),
                ("MAX_TREE_DEPTH", super::tree_spec::MAX_TREE_DEPTH as u32),
            ],
            "(M, 1, 1)",
            8,
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, consts, grid, num_warps)) in entries.iter().enumerate() {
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
        for (c_idx, (c_name, c_val)) in consts.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": {num_warps}, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"qsa_select_hist.cubin\", \"sha256\": \"{digest}\"}}"
        );
    }
    json.push_str("\n  ]\n}\n");
    std::fs::write(directory.join("manifest.json"), json).unwrap();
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
            let path = std::env::temp_dir()
                .join(format!("sm80-qsa-cuda-{label}-{}-{id}", std::process::id()));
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
    fn loads_full_and_legacy_packs_and_validates_split_kernels() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // 1. Legacy 1-kernel pack loads cleanly with has_split() == false.
        let legacy = TempDir::new("legacy");
        write_mock_pack_legacy(&legacy.0);
        let legacy_backend = QsaCudaBackend::load(&ctx, &legacy.0).unwrap();
        assert!(!legacy_backend.has_split());

        // 2. Full 5-kernel pack loads cleanly with has_split() == true and dispatches 4 kernels.
        let full = TempDir::new("full");
        write_mock_pack(&full.0);
        let backend = QsaCudaBackend::load(&ctx, &full.0).unwrap();
        assert!(backend.has_split());
        assert_eq!(
            QsaCudaSplitScratch::device_bytes_for(LEGACY_MAX_SPLIT_ROWS),
            753_920
        );
        assert_eq!(
            QsaCudaSplitScratch::device_bytes_for(MAX_SPLIT_ROWS),
            1_884_800
        );
        assert_eq!(MAX_SPLIT_ROWS, 40);

        let split_scratch = QsaCudaSplitScratch::new(&ctx, &stream, MAX_SPLIT_ROWS).unwrap();
        let scores = ctx.allocate::<f32>(16 * 8192).unwrap();
        let positions = ctx.allocate::<i32>(16).unwrap();
        let selection = ctx.allocate::<i32>(16 * qsa::SELECTION_STRIDE).unwrap();

        assert_eq!(split_count(1), 32);
        assert_eq!(split_count(5), 12);
        assert_eq!(split_count(7), 9);
        assert_eq!(split_count(16), 4);

        mock::clear_launches();
        let splits = split_count(7);
        backend
            .launch_split_hist(
                &stream,
                7,
                splits,
                &[
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.global_hist.as_arg(),
                ],
            )
            .unwrap();
        backend
            .launch_split_thresh(
                &stream,
                7,
                &[
                    positions.as_arg(),
                    split_scratch.global_hist.as_arg(),
                    split_scratch.meta.as_arg(),
                ],
            )
            .unwrap();
        backend
            .launch_split_compact(
                &stream,
                7,
                splits,
                &[
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.meta.as_arg(),
                    split_scratch.cand_keys.as_arg(),
                    split_scratch.cand_idx.as_arg(),
                ],
            )
            .unwrap();
        backend
            .launch_split_finalize(
                &stream,
                7,
                &[
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.meta.as_arg(),
                    split_scratch.cand_keys.as_arg(),
                    split_scratch.cand_idx.as_arg(),
                    selection.as_arg(),
                ],
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 4);
        assert_eq!(launches[0].name, SELECT_SPLIT_HIST_KERNEL);
        assert_eq!(launches[0].grid, [7, 9, 1]);
        assert_eq!(launches[0].block, [512, 1, 1]);
        assert_eq!(launches[1].name, SELECT_SPLIT_THRESH_KERNEL);
        assert_eq!(launches[1].grid, [7, 1, 1]);
        assert_eq!(launches[2].name, SELECT_SPLIT_COMPACT_KERNEL);
        assert_eq!(launches[2].grid, [7, 9, 1]);
        assert_eq!(launches[3].name, SELECT_SPLIT_FINALIZE_KERNEL);
        assert_eq!(launches[3].grid, [7, 1, 1]);

        // 3. Tampered SHA-256 on a split entry fails with KernelHashMismatch.
        let tampered = TempDir::new("tampered");
        write_mock_pack(&tampered.0);
        let text = std::fs::read_to_string(tampered.0.join("manifest.json")).unwrap();
        let last_sha = text.rfind("\"sha256\": \"").unwrap();
        let mut bad = text.clone();
        bad.replace_range(last_sha + 11..last_sha + 11 + 64, &"0".repeat(64));
        std::fs::write(tampered.0.join("manifest.json"), bad).unwrap();
        let err = QsaCudaBackend::load(&ctx, &tampered.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");
    }

    #[test]
    fn loads_optional_tree_kernels_and_keeps_legacy_packs_compatible() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let tree_dir = TempDir::new("tree");
        write_mock_pack_with_tree(&tree_dir.0);
        let backend = QsaCudaBackend::load(&ctx, &tree_dir.0).unwrap();
        assert!(backend.has_tree());
        assert!(backend.has_split());

        let legacy_dir = TempDir::new("legacy-notree");
        write_mock_pack(&legacy_dir.0);
        let legacy = QsaCudaBackend::load(&ctx, &legacy_dir.0).unwrap();
        assert!(!legacy.has_tree());
        assert!(legacy.has_split());
    }
}
