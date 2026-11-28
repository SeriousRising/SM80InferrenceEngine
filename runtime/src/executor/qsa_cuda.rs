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
use std::path::{Path, PathBuf};

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, qsa};

pub(crate) const SELECT_KERNEL: &str = "qsa_select_hist_cuda";
pub(crate) const SELECT_SPLIT_HIST_KERNEL: &str = "qsa_select_split_hist_cuda";
pub(crate) const SELECT_SPLIT_THRESH_KERNEL: &str = "qsa_select_split_thresh_cuda";
pub(crate) const SELECT_SPLIT_COMPACT_KERNEL: &str = "qsa_select_split_compact_cuda";
pub(crate) const SELECT_SPLIT_FINALIZE_KERNEL: &str = "qsa_select_split_finalize_cuda";

pub(crate) const MAX_SPLIT_ROWS: usize = 16;
pub(crate) const HIST12_BINS: usize = 4096;
pub(crate) const CAND_CAP: usize = 3840;
pub(crate) const SPLIT_META_STRIDE: usize = 4;
pub(crate) const SPLIT_MIN_SCORES_TOKENS: u32 = 20480;

pub(crate) fn split_count(tokens: u32) -> u32 {
    (64 / tokens.max(1)).clamp(4, 32)
}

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

/// Scratch buffers for Wave Q31 `--qsa-cuda-select-split` (~0.72 MiB total).
/// Allocated ONLY when `options.qsa_cuda_select_split` is enabled (0 B when off).
/// `global_hist` is zeroed once at initialization and self-zeroed by Kernel 2 on every run.
pub(crate) struct QsaCudaSplitScratch<'ctx> {
    pub global_hist: DeviceBuffer<'ctx, u32>,
    pub meta: DeviceBuffer<'ctx, u32>,
    pub cand_keys: DeviceBuffer<'ctx, u32>,
    pub cand_idx: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> QsaCudaSplitScratch<'ctx> {
    pub const fn device_bytes() -> usize {
        MAX_SPLIT_ROWS * HIST12_BINS * size_of::<u32>()
            + MAX_SPLIT_ROWS * SPLIT_META_STRIDE * size_of::<u32>()
            + MAX_SPLIT_ROWS * CAND_CAP * size_of::<u32>()
            + MAX_SPLIT_ROWS * CAND_CAP * size_of::<i32>()
    }

    pub fn new(ctx: &'ctx Context, stream: &Stream<'ctx>) -> Result<Self, ExecutorError> {
        let hist_len = MAX_SPLIT_ROWS * HIST12_BINS;
        let global_hist = ctx.allocate::<u32>(hist_len)?;
        let meta = ctx.allocate::<u32>(MAX_SPLIT_ROWS * SPLIT_META_STRIDE)?;
        let cand_keys = ctx.allocate::<u32>(MAX_SPLIT_ROWS * CAND_CAP)?;
        let cand_idx = ctx.allocate::<i32>(MAX_SPLIT_ROWS * CAND_CAP)?;
        // `allocate_pinned` zeroes host memory; copy once so `global_hist` starts all-zero
        // and stays self-zeroed after every Kernel 2 invocation (zero cuMemset in graphs).
        let zeros = ctx.allocate_pinned::<u32>(hist_len)?;
        stream.copy_from_host_async(&zeros, &global_hist)?;
        stream.record_event()?.synchronize()?;
        Ok(Self {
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

pub(crate) struct QsaCudaBackend<'ctx> {
    spec: KernelSpec,
    function: Function<'ctx>,
    split: Option<QsaCudaSplitKernels<'ctx>>,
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
        if !specs.contains_key(SELECT_KERNEL) {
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

        let mut images = HashMap::new();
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
        }
        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin])?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        let spec = specs.remove(SELECT_KERNEL).expect("checked present");
        let function = functions.remove(SELECT_KERNEL).expect("loaded");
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
        Ok(Self {
            spec,
            function,
            split,
        })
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

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let block_topk = qsa::BLOCK_TOPK as u32;
    let ratio = qsa::COMPRESS_RATIO as u32;
    let sel_stride = qsa::SELECTION_STRIDE as u32;
    let hist12_bins = HIST12_BINS as u32;
    let cand_cap = CAND_CAP as u32;

    let (expected_args, expected_grid_str, expected_consts): (
        &[(&str, &str)],
        &str,
        BTreeMap<String, u32>,
    ) = match spec.name.as_str() {
        SELECT_KERNEL => (
            SELECT_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("SEL_STRIDE", sel_stride),
            ]),
        ),
        SELECT_SPLIT_HIST_KERNEL => (
            SPLIT_HIST_ARGS,
            "(M, N, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
        ),
        SELECT_SPLIT_THRESH_KERNEL => (
            SPLIT_THRESH_ARGS,
            "(M, 1, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ]),
        ),
        SELECT_SPLIT_COMPACT_KERNEL => (
            SPLIT_COMPACT_ARGS,
            "(M, N, 1)",
            expected_constexprs(&[
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("CAND_CAP", cand_cap),
            ]),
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
    write_mock_pack_entries(directory, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy(directory: &Path) {
    write_mock_pack_entries(directory, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_split: bool) {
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

    let mut entries: Vec<(&str, &[(&str, &str)], Vec<(&str, u32)>, &str)> = vec![(
        SELECT_KERNEL,
        SELECT_ARGS,
        vec![
            ("BLOCK_TOPK", block_topk),
            ("RATIO", ratio),
            ("SEL_STRIDE", sel_stride),
        ],
        "(M, 1, 1)",
    )];
    if include_split {
        entries.push((
            SELECT_SPLIT_HIST_KERNEL,
            SPLIT_HIST_ARGS,
            vec![
                ("BLOCK_TOPK", block_topk),
                ("RATIO", ratio),
                ("HIST12_BINS", hist12_bins),
            ],
            "(M, N, 1)",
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
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, consts, grid)) in entries.iter().enumerate() {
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
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": 16, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"qsa_select_hist.cubin\", \"sha256\": \"{digest}\"}}"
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
        assert_eq!(QsaCudaSplitScratch::device_bytes(), 753_920);
        assert!(QsaCudaSplitScratch::device_bytes() < 768 * 1024);

        let split_scratch = QsaCudaSplitScratch::new(&ctx, &stream).unwrap();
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
}
