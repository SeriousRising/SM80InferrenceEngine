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

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, Stream};

use super::cuda_pack::{
    check_arguments, check_entry_symbol, check_warps, constexpr_map, find_kernel, has_only_some,
    launch_checked, load_functions, read_native_manifest, require_kernels,
};
use super::grid::Grid;
use super::manifest::{KernelSpec, verify_cubins};
use super::{ExecutorError, QwenModelSpec, qsa};

pub(crate) const SELECT_KERNEL: &str = "qsa_select_hist_cuda";
pub(crate) const SELECT_SPLIT_HIST_KERNEL: &str = "qsa_select_split_hist_cuda";
pub(crate) const SELECT_SPLIT_THRESH_KERNEL: &str = "qsa_select_split_thresh_cuda";
pub(crate) const SELECT_SPLIT_COMPACT_KERNEL: &str = "qsa_select_split_compact_cuda";
pub(crate) const SELECT_SPLIT_FINALIZE_KERNEL: &str = "qsa_select_split_finalize_cuda";

/// Older packs still hold these; nothing launches them.
const IGNORED_TREE_KERNELS: &[&str] = &[
    "qsa_qk_norm_rope_cache_tree_cuda",
    "qsa_index_prep_tree_cuda",
    "qsa_tree_block_scores_cuda",
    "qsa_tree_remap_selection_cuda",
    "qsa_tree_commit_compact_cuda",
    "qsa_tree_short_selection_cuda",
];

pub(crate) const LEGACY_MAX_SPLIT_ROWS: usize = 16;
pub(crate) const MAX_SPLIT_ROWS: usize = 40;
pub(crate) const PREP_KERNEL: &str = "qsa_prep_fused_cuda";
pub(crate) const HIST12_BINS: usize = 4096;
pub(crate) const CAND_CAP: usize = 3840;
pub(crate) const SPLIT_META_STRIDE: usize = 4;
pub(crate) const SPLIT_MIN_SCORES_TOKENS: u32 = 20480;

/// Dynamic split count for `qsa_select_split_hist_cuda` / `compact_cuda`.
/// Preserves `(64 / tokens).clamp(4, 32)` on `<= 80` SMs and scales to
/// `(sm_count / tokens).clamp(4, 64)` on `108/122/126`-SM A100s (0 B extra scratch).
pub(crate) fn split_count_for_sms(tokens: u32, sm_count: u32) -> u32 {
    let tokens = tokens.max(1);
    if sm_count <= 80 {
        (64 / tokens).clamp(4, 32)
    } else {
        (sm_count / tokens).clamp(4, 64)
    }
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

pub(crate) struct QsaCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> QsaCudaBackend<'ctx> {
    pub fn load_for_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        select: bool,
        prep: bool,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let manifest = read_native_manifest(ctx, directory, "qsa_cuda")?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            if IGNORED_TREE_KERNELS.contains(&spec.name.as_str()) {
                continue;
            }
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
        if select {
            require_kernels(&specs, "qsa_cuda", &[SELECT_KERNEL])?;
        }

        let split_names = [
            SELECT_SPLIT_HIST_KERNEL,
            SELECT_SPLIT_THRESH_KERNEL,
            SELECT_SPLIT_COMPACT_KERNEL,
            SELECT_SPLIT_FINALIZE_KERNEL,
        ];
        if has_only_some(&specs, &split_names) {
            return Err(ExecutorError::Manifest(
                "qsa_cuda kernel set has an incomplete split-selector entry set (expected 0 or all 4 split kernels)"
                    .to_owned(),
            ));
        }

        let images = verify_cubins(directory, specs.values())?;
        let functions = load_functions(ctx, &images, specs.values())?;
        Ok(Self { specs, functions })
    }

    pub fn has_select(&self) -> bool {
        self.functions.contains_key(SELECT_KERNEL)
    }

    pub fn has_split(&self) -> bool {
        self.functions.contains_key(SELECT_SPLIT_HIST_KERNEL)
    }

    /// Launches `kernel`; only the split histogram and compaction grids depend on `splits`.
    pub fn launch(
        &self,
        stream: &Stream<'ctx>,
        kernel: &str,
        tokens: u32,
        splits: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let (spec, function) = find_kernel("qsa_cuda", &self.specs, &self.functions, kernel)?;
        launch_checked(stream, spec, function, tokens, splits, arguments)
    }
}

fn validate_spec(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let block_topk = qsa::BLOCK_TOPK as u32;
    let ratio = qsa::COMPRESS_RATIO as u32;
    let sel_stride = qsa::SELECTION_STRIDE as u32;
    let hist12_bins = HIST12_BINS as u32;
    let cand_cap = CAND_CAP as u32;
    let prep_grid = format!("(M, {}, 1)", model.qsa_prep_grid_y());

    let (expected_args, expected_grid_str, expected_consts, expected_warps): (
        &[(&str, &str)],
        &str,
        BTreeMap<String, u32>,
        u32,
    ) = match spec.name.as_str() {
        PREP_KERNEL => (
            PREP_ARGS,
            &prep_grid,
            constexpr_map(&[("RATIO", ratio), ("RING", qsa::RING as u32)]),
            1,
        ),
        SELECT_KERNEL => (
            SELECT_ARGS,
            "(M, 1, 1)",
            constexpr_map(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
            ]),
            16,
        ),
        SELECT_SPLIT_HIST_KERNEL => (
            SPLIT_HIST_ARGS,
            "(M, N, 1)",
            constexpr_map(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
            16,
        ),
        SELECT_SPLIT_THRESH_KERNEL => (
            SPLIT_THRESH_ARGS,
            "(M, 1, 1)",
            constexpr_map(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
            16,
        ),
        SELECT_SPLIT_COMPACT_KERNEL => (
            SPLIT_COMPACT_ARGS,
            "(M, N, 1)",
            constexpr_map(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("CAND_CAP", cand_cap),
            ]),
            16,
        ),
        SELECT_SPLIT_FINALIZE_KERNEL => (
            SPLIT_FINALIZE_ARGS,
            "(M, 1, 1)",
            constexpr_map(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
                ("CAND_CAP", cand_cap),
            ]),
            16,
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected qsa_cuda kernel {}",
                spec.name
            )));
        }
    };

    check_entry_symbol(spec)?;
    check_warps(spec, expected_warps)?;
    if spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected 0 dynamic shared memory bytes, found {}",
            spec.name, spec.shared_memory_bytes
        )));
    }
    check_arguments(spec, "qsa_cuda", expected_args)?;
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
    write_mock_pack_entries(directory, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy(directory: &Path) {
    write_mock_pack_entries(directory, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_split: bool) {
    use super::cuda_pack_test::{entry, write_pack};
    use serde_json::json;

    let (topk, ratio, stride) = (qsa::BLOCK_TOPK, qsa::COMPRESS_RATIO, qsa::SELECTION_STRIDE);
    let mut entries = vec![entry(
        SELECT_KERNEL,
        SELECT_ARGS,
        "(M, 1, 1)",
        16,
        json!({"BLOCK_TOPK": topk, "RATIO": ratio, "SEL_STRIDE": stride}),
    )];
    if include_split {
        let hist = json!({"BLOCK_TOPK": topk, "RATIO": ratio, "HIST12_BINS": HIST12_BINS});
        entries.extend([
            entry(
                PREP_KERNEL,
                PREP_ARGS,
                "(M, 33, 1)",
                1,
                json!({"RATIO": ratio, "RING": qsa::RING}),
            ),
            entry(
                SELECT_SPLIT_HIST_KERNEL,
                SPLIT_HIST_ARGS,
                "(M, N, 1)",
                16,
                hist.clone(),
            ),
            entry(
                SELECT_SPLIT_THRESH_KERNEL,
                SPLIT_THRESH_ARGS,
                "(M, 1, 1)",
                16,
                hist,
            ),
            entry(
                SELECT_SPLIT_COMPACT_KERNEL,
                SPLIT_COMPACT_ARGS,
                "(M, N, 1)",
                16,
                json!({"BLOCK_TOPK": topk, "RATIO": ratio, "CAND_CAP": CAND_CAP}),
            ),
            entry(
                SELECT_SPLIT_FINALIZE_KERNEL,
                SPLIT_FINALIZE_ARGS,
                "(M, 1, 1)",
                16,
                json!({
                    "BLOCK_TOPK": topk, "RATIO": ratio, "SEL_STRIDE": stride, "CAND_CAP": CAND_CAP,
                }),
            ),
        ]);
    }
    write_pack(directory, "qsa_select_hist.cubin", entries);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::{TempDir, edit_manifest, entry, kernel};
    use serde_json::json;

    const MODEL: QwenModelSpec = QwenModelSpec::QWEN38_FLASH_NEXT;

    #[test]
    fn loads_full_and_legacy_packs_and_validates_split_kernels() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // 1. Legacy 1-kernel pack loads cleanly with has_split() == false.
        let legacy = TempDir::new("legacy");
        write_mock_pack_legacy(&legacy.0);
        let legacy_backend =
            QsaCudaBackend::load_for_with_spec(&ctx, &legacy.0, true, false, MODEL).unwrap();
        assert!(!legacy_backend.has_split());

        // 2. Full 5-kernel pack loads cleanly with has_split() == true and dispatches 4 kernels.
        let full = TempDir::new("full");
        write_mock_pack(&full.0);
        let backend =
            QsaCudaBackend::load_for_with_spec(&ctx, &full.0, true, false, MODEL).unwrap();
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

        assert_eq!(split_count_for_sms(1, 74), 32);
        assert_eq!(split_count_for_sms(5, 74), 12);
        assert_eq!(split_count_for_sms(7, 74), 9);
        assert_eq!(split_count_for_sms(16, 74), 4);

        mock::clear_launches();
        let splits = split_count_for_sms(7, 74);
        let split_launches: [(&str, Vec<KernelArg<'_, '_>>); 4] = [
            (
                SELECT_SPLIT_HIST_KERNEL,
                vec![
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.global_hist.as_arg(),
                ],
            ),
            (
                SELECT_SPLIT_THRESH_KERNEL,
                vec![
                    positions.as_arg(),
                    split_scratch.global_hist.as_arg(),
                    split_scratch.meta.as_arg(),
                ],
            ),
            (
                SELECT_SPLIT_COMPACT_KERNEL,
                vec![
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.meta.as_arg(),
                    split_scratch.cand_keys.as_arg(),
                    split_scratch.cand_idx.as_arg(),
                ],
            ),
            (
                SELECT_SPLIT_FINALIZE_KERNEL,
                vec![
                    scores.as_arg(),
                    8192i32.into(),
                    positions.as_arg(),
                    split_scratch.meta.as_arg(),
                    split_scratch.cand_keys.as_arg(),
                    split_scratch.cand_idx.as_arg(),
                    selection.as_arg(),
                ],
            ),
        ];
        for (kernel, arguments) in &split_launches {
            backend
                .launch(&stream, kernel, 7, splits, arguments)
                .unwrap();
        }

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
        edit_manifest(&tampered.0, |manifest| {
            kernel(manifest, SELECT_SPLIT_FINALIZE_KERNEL)["sha256"] = json!("0".repeat(64));
        });
        let err = QsaCudaBackend::load_for_with_spec(&ctx, &tampered.0, true, false, MODEL)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");
    }

    #[test]
    fn ignores_legacy_tree_kernels_in_staged_manifests() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let dir = TempDir::new("staged-tree-compat");
        write_mock_pack(&dir.0);
        edit_manifest(&dir.0, |manifest| {
            let kernels = manifest["kernels"].as_array_mut().unwrap();
            for name in [
                "qsa_qk_norm_rope_cache_tree_cuda",
                "qsa_index_prep_tree_cuda",
                "qsa_tree_block_scores_cuda",
                "qsa_tree_remap_selection_cuda",
                "qsa_tree_commit_compact_cuda",
                "qsa_tree_short_selection_cuda",
            ] {
                let mut spec = entry(name, &[], "(M, 1, 1)", 8, json!({}));
                spec["cubin"] = json!(format!("{name}.cubin"));
                spec["sha256"] = json!("a".repeat(64));
                kernels.push(spec);
            }
        });
        let backend = QsaCudaBackend::load_for_with_spec(&ctx, &dir.0, true, false, MODEL).unwrap();
        assert!(backend.has_split());
    }
}
