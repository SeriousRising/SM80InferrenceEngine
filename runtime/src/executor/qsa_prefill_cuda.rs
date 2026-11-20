//! Raw SM80 CUDA QSA prefill attention backend (Unit P14, `--qsa-prefill-fast`).
//!
//! Sources live in `kernels/qsa_prefill_cuda/qsa_prefill_attn.cu` and compile with
//! `tools/build_kernels.py --set qsa_prefill_cuda` into an `sm80-cuda-kernels/v1`
//! kernel pack containing three entry points:
//! - `qsa_prefill_attn_direct_cuda`: single-split FlashAttention-2 with fused
//!   BF16-round + sigmoid(gate) epilogue, grid `(M, 2, 1)`.
//! - `qsa_prefill_attn_split_cuda`: wave-balanced split-K FlashAttention-2 writing
//!   FP32 partials and log2-sum-exp, grid `(M, N, 2)` (`N = num_splits`).
//! - `qsa_prefill_attn_merge_cuda`: vectorized split-K reduction with fused
//!   BF16-round + sigmoid(gate), grid `(M, 6, 1)`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};
use super::qsa;

pub(crate) const DIRECT_KERNEL: &str = "qsa_prefill_attn_direct_cuda";
pub(crate) const SPLIT_KERNEL: &str = "qsa_prefill_attn_split_cuda";
pub(crate) const MERGE_KERNEL: &str = "qsa_prefill_attn_merge_cuda";

pub(crate) const KERNEL_NAMES: [&str; 3] = [DIRECT_KERNEL, SPLIT_KERNEL, MERGE_KERNEL];

pub(crate) const BN: u32 = 32;

const ATTN_ARGS: &[(&str, &str)] = &[
    ("q_ptr", "*bf16"),
    ("qkv_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("selection_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("token_request_ptr", "*i32"),
    ("out_ptr", "*bf16"),
    ("partial_out_ptr", "*fp32"),
    ("partial_lse_ptr", "*fp32"),
    ("num_splits", "i32"),
    ("scale", "fp32"),
    ("direct_pages", "i32"),
];

const MERGE_ARGS: &[(&str, &str)] = &[
    ("partial_out_ptr", "*fp32"),
    ("partial_lse_ptr", "*fp32"),
    ("qkv_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("num_splits", "i32"),
];

/// Wave-balanced split-K factor for QSA prefill attention on a GPU with `sm_count` SMs.
///
/// Short contexts (`tiles <= 4`, i.e., <= 128 selected tokens) stay on `1` split (the
/// single-launch direct kernel with zero merge overhead). Deeper contexts pick the
/// smallest split count filling at least ~3 SMs-worth of latency-hiding CTAs and
/// achieving >= 94% wave efficiency (or the highest efficiency within the per-split
/// tile floor and `MAX_SPLITS = 16`).
pub fn prefill_splits(tokens: u32, max_position: u32, sm_count: u32) -> u32 {
    let sm_count = sm_count.max(1);
    let attended = (max_position as usize + 1).min(qsa::SELECTION_STRIDE - 1);
    let tiles = attended.div_ceil(BN as usize) as u32;
    if tiles <= 4 {
        return 1;
    }
    let base = tokens.saturating_mul(qsa::KV_HEADS as u32).max(1);
    let min_tiles_per_split = if base < sm_count { 4 } else { 8 };
    let max_splits = (tiles / min_tiles_per_split).clamp(1, qsa::MAX_SPLITS);
    if max_splits == 1 {
        return 1;
    }
    let min_s = (3 * sm_count).div_ceil(base).clamp(1, max_splits);
    let mut best_s = min_s;
    let mut best_num = 0u64;
    let mut best_den = 1u64;
    for s in min_s..=max_splits {
        let ctas = u64::from(base) * u64::from(s);
        let waves = ctas.div_ceil(u64::from(sm_count));
        let slots = waves * u64::from(sm_count);
        if ctas * 100 >= slots * 94 {
            return s;
        }
        if ctas * best_den > best_num * slots {
            best_s = s;
            best_num = ctas;
            best_den = slots;
        }
    }
    best_s
}

pub(crate) struct QsaPrefillCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    sm_count: u32,
}

impl<'ctx> QsaPrefillCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "qsa_prefill_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        for name in KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "qsa_prefill_cuda kernel set is missing {name}"
                )));
            }
        }
        if specs.len() != KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "qsa_prefill_cuda kernel set has unexpected entries".to_owned(),
            ));
        }

        let mut images = HashMap::new();
        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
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

        let sm_count = ctx.multi_processor_count()?.max(1) as u32;
        Ok(Self {
            specs,
            functions,
            sm_count,
        })
    }

    pub fn prefill_splits(&self, tokens: u32, max_position: u32) -> u32 {
        prefill_splits(tokens, max_position, self.sm_count)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_direct(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch(stream, DIRECT_KERNEL, tokens, 1, arguments)
    }

    pub fn launch_split(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        splits: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch(stream, SPLIT_KERNEL, tokens, splits, arguments)
    }

    pub fn launch_merge(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        partial_out: &DeviceBuffer<'ctx, f32>,
        partial_lse: &DeviceBuffer<'ctx, f32>,
        qkv: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        splits: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            MERGE_KERNEL,
            tokens,
            1,
            &[
                partial_out.as_arg(),
                partial_lse.as_arg(),
                qkv.as_arg(),
                out.as_arg(),
                (splits as i32).into(),
            ],
        )
    }

    fn launch(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        tokens: u32,
        splits: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.specs[name];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        let grid = spec.grid.evaluate(GridVariables {
            m: tokens,
            b: tokens,
            n: splits,
        })?;
        stream.launch(
            &self.functions[name],
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            arguments,
        )?;
        Ok(())
    }
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_grid_str, expected_consts): (
        &[(&str, &str)],
        &str,
        &[(&str, u32)],
    ) = match spec.name.as_str() {
        DIRECT_KERNEL => (
            ATTN_ARGS,
            "(M, 2, 1)",
            &[
                ("HEADS", qsa::NUM_HEADS as u32),
                ("KV_HEADS", qsa::KV_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("BN", BN),
                ("PAGE", qsa::PAGE as u32),
                ("SEL_STRIDE", qsa::SELECTION_STRIDE as u32),
                ("QKV_STRIDE", qsa::QKV_INDEX_ROWS as u32),
            ],
        ),
        SPLIT_KERNEL => (
            ATTN_ARGS,
            "(M, N, 2)",
            &[
                ("HEADS", qsa::NUM_HEADS as u32),
                ("KV_HEADS", qsa::KV_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("BN", BN),
                ("PAGE", qsa::PAGE as u32),
                ("SEL_STRIDE", qsa::SELECTION_STRIDE as u32),
                ("QKV_STRIDE", qsa::QKV_INDEX_ROWS as u32),
            ],
        ),
        MERGE_KERNEL => (
            MERGE_ARGS,
            "(M, 6, 1)",
            &[
                ("HEADS", qsa::NUM_HEADS as u32),
                ("D", qsa::HEAD_DIM as u32),
                ("QKV_STRIDE", qsa::QKV_INDEX_ROWS as u32),
                ("MAX_SPLITS", qsa::MAX_SPLITS),
            ],
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown qsa_prefill_cuda kernel {}",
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
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != 4 || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_prefill_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_prefill_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_constexprs: BTreeMap<String, u32> = expected_consts
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect();
    if spec.constexprs != expected_constexprs {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_prefill_cuda constexprs for {}: expected {expected_constexprs:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock qsa_prefill_attn cubin";
    std::fs::write(directory.join("qsa_prefill_attn.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let attn_consts: &[(&str, u32)] = &[
        ("HEADS", qsa::NUM_HEADS as u32),
        ("KV_HEADS", qsa::KV_HEADS as u32),
        ("D", qsa::HEAD_DIM as u32),
        ("BN", BN),
        ("PAGE", qsa::PAGE as u32),
        ("SEL_STRIDE", qsa::SELECTION_STRIDE as u32),
        ("QKV_STRIDE", qsa::QKV_INDEX_ROWS as u32),
    ];
    let merge_consts: &[(&str, u32)] = &[
        ("HEADS", qsa::NUM_HEADS as u32),
        ("D", qsa::HEAD_DIM as u32),
        ("QKV_STRIDE", qsa::QKV_INDEX_ROWS as u32),
        ("MAX_SPLITS", qsa::MAX_SPLITS),
    ];

    let entries = [
        (DIRECT_KERNEL, ATTN_ARGS, "(M, 2, 1)", attn_consts),
        (SPLIT_KERNEL, ATTN_ARGS, "(M, N, 2)", attn_consts),
        (MERGE_KERNEL, MERGE_ARGS, "(M, 6, 1)", merge_consts),
    ];

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, grid, constexprs)) in entries.iter().enumerate() {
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
        for (c_idx, (c_name, c_val)) in constexprs.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": 4, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"qsa_prefill_attn.cubin\", \"sha256\": \"{digest}\"}}"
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
            let path = std::env::temp_dir().join(format!(
                "sm80-qsa-prefill-cuda-{label}-{}-{id}",
                std::process::id()
            ));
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
    fn prefill_splits_balances_waves_across_74_sms() {
        // Short context (<= 4 tiles = 128 tokens) stays single-split direct.
        assert_eq!(prefill_splits(80, 0, 74), 1);
        assert_eq!(prefill_splits(80, 83, 74), 1);
        assert_eq!(prefill_splits(80, 127, 74), 1);
        assert_eq!(prefill_splits(1, 127, 74), 1);
        // Deep context (>= 2048 tokens -> 65 tiles) achieves >= 94% wave efficiency on 74 SMs.
        assert_eq!(prefill_splits(80, 4095, 74), 4);
        assert_eq!(prefill_splits(80, 189_440, 74), 4);
        assert_eq!(prefill_splits(64, 4095, 74), 4);
        assert_eq!(prefill_splits(16, 4095, 74), 9);
        assert_eq!(prefill_splits(1, 4095, 74), 16);
    }

    #[test]
    fn load_validates_manifest_hash_missing_cubin_and_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Missing directory/manifest fails with Io error.
        let missing = TempDir::new("missing");
        let err = QsaPrefillCudaBackend::load(&ctx, &missing.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid pack loads and dispatches direct, split, and merge kernels.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = QsaPrefillCudaBackend::load(&ctx, &valid.0).unwrap();
        let stream = ctx.stream().unwrap();
        let q = ctx.allocate::<u16>(80 * 24 * 256).unwrap();
        let qkv = ctx.allocate::<u16>(80 * 13952).unwrap();
        let k_cache = ctx.allocate::<u16>(4096 * 2 * 256).unwrap();
        let v_cache = ctx.allocate::<u16>(4096 * 2 * 256).unwrap();
        let selection = ctx.allocate::<i32>(80 * 2052).unwrap();
        let page_table = ctx.allocate::<i32>(64).unwrap();
        let token_req = ctx.allocate::<i32>(80).unwrap();
        let out = ctx.allocate::<u16>(80 * 24 * 256).unwrap();
        let partial_out = ctx.allocate::<f32>(80 * 4 * 24 * 256).unwrap();
        let partial_lse = ctx.allocate::<f32>(80 * 4 * 24).unwrap();
        let scale = (256.0_f32).sqrt().recip();

        mock::clear_launches();
        let args = [
            q.as_arg(),
            qkv.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            selection.as_arg(),
            page_table.as_arg(),
            64i32.into(),
            token_req.as_arg(),
            out.as_arg(),
            partial_out.as_arg(),
            partial_lse.as_arg(),
            4i32.into(),
            scale.into(),
            1i32.into(),
        ];
        backend.launch_split(&stream, 80, 4, &args).unwrap();
        backend
            .launch_merge(&stream, 80, &partial_out, &partial_lse, &qkv, &out, 4)
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, SPLIT_KERNEL);
        assert_eq!(launches[0].grid, [80, 4, 2]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments[6], 64);
        assert_eq!(launches[0].arguments[11], 4);
        assert_eq!(launches[0].arguments[13], 1);
        assert_eq!(launches[1].name, MERGE_KERNEL);
        assert_eq!(launches[1].grid, [80, 6, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].arguments[4], 4);

        // Corrupt cubin fails with KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("qsa_prefill_attn.cubin"), b"corrupted").unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &corrupt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Missing cubin fails with Io.
        let no_cubin = TempDir::new("nocubin");
        write_mock_pack(&no_cubin.0);
        std::fs::remove_file(no_cubin.0.join("qsa_prefill_attn.cubin")).unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &no_cubin.0)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Wrong manifest format fails with Manifest error.
        let bad_fmt = TempDir::new("badfmt");
        write_mock_pack(&bad_fmt.0);
        let manifest = std::fs::read_to_string(bad_fmt.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_fmt.0.join("manifest.json"),
            manifest.replace("sm80-cuda-kernels/v1", "sm80-triton-kernels/v1"),
        )
        .unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &bad_fmt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");

        // Wrong ABI argument type fails with KernelArgumentMismatch.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace(
                "\"direct_pages\", \"type\": \"i32\"",
                "\"direct_pages\", \"type\": \"i64\"",
            ),
        )
        .unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &bad_abi.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(_)),
            "{err}"
        );

        // Wrong grid fails with Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replace("\"grid\": \"(M, N, 2)\"", "\"grid\": \"(M, 2, N)\""),
        )
        .unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &bad_grid.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(SPLIT_KERNEL) && msg.contains("grid")),
            "{err}"
        );

        // Wrong constexprs fails with Manifest error.
        let bad_const = TempDir::new("badconst");
        write_mock_pack(&bad_const.0);
        let manifest = std::fs::read_to_string(bad_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_const.0.join("manifest.json"),
            manifest.replace("\"BN\": 32", "\"BN\": 64"),
        )
        .unwrap();
        let err = QsaPrefillCudaBackend::load(&ctx, &bad_const.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("constexprs")),
            "{err}"
        );
    }
}
