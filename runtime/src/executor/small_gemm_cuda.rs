//! Dedicated zero-global-split-K SM80 Tensor-Core BF16 small GEMM backend
//! (Wave D7 / Q47, `--qwen-fused-mlp-tc`).
//!
//! Sources live in `kernels/small_gemm_cuda/bf16_gemm_tc_m8.cu` and compile
//! with `tools/build_kernels.py --set small_gemm_cuda` into an
//! `sm80-cuda-kernels/v1` pack containing:
//! - `bf16_gemm_tc_m8_n8_cuda`: `N_TILE = 8`, 4 K-warps (128 threads/CTA),
//!   grid `(cdiv(N, 8), 1, 1)` (225 CTAs for `FUSED_MLP_N = 1800` = 3.04 CTAs/SM
//!   on CMP 170HX 74 SMs, 100% aligned, 4-deep `LDG.E.128` weight ring pipeline).
//! - `bf16_gemm_tc_m8_n16_cuda`: `N_TILE = 16`, 4 K-warps (128 threads/CTA),
//!   grid `(cdiv(N, 16), 1, 1)` (113 CTAs for `N = 1800` with tail guard,
//!   transposed `mma.m16n8k16`, 3-deep `LDG.E.128` dual-row weight ring pipeline).
//!
//! Both kernels use `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//! with exact fixed-order intra-CTA FP32 reduction in static shared memory:
//! **zero global locks, zero `splitKreduce`, zero workspace VRAM (`0 B`)**.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::cuda::{Context, CudaError, DeviceBuffer, Function, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const TC_M8_N8_KERNEL: &str = "bf16_gemm_tc_m8_n8_cuda";
pub(crate) const TC_M8_N16_KERNEL: &str = "bf16_gemm_tc_m8_n16_cuda";
const CUBIN_NAME: &str = "small_gemm_cuda.cubin";

pub(crate) const TC_M8_MAX_M: u32 = 8;
pub(crate) const TC_M8_K_WARPS: u32 = 4;
pub(crate) const TC_M8_THREADS: u32 = TC_M8_K_WARPS * 32;
pub(crate) const TC_M8_K_ALIGN: u32 = 64;
pub(crate) const TC_M8_N_ALIGN: u32 = 8;
pub(crate) const TC_M8_N8_TILE: u32 = 8;
pub(crate) const TC_M8_N16_TILE: u32 = 16;
/// Wave D11b default tile cutoff: `N >= 1600` (including `FUSED_MLP_N = 1800`, 113 CTAs = 2 waves
/// on CMP 170HX 74 SMs) selects `N16`, while narrower `N < 1600` (e.g. `N = 1280`) keeps `N8`.
pub(crate) const TC_M8_N16_MIN_N: u32 = 1600;

const GEMM_ARGS: &[(&str, &str)] = &[
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("ldc", "i32"),
];

/// Tile selector between the two compiled SM80 `bf16_gemm_tc_m8` variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SmallGemmTile {
    /// `N_TILE = 8`, 4 K-warps (128 threads), 225 CTAs at `N = 1800` (100% aligned).
    N8,
    /// `N_TILE = 16`, 4 K-warps (128 threads), 113 CTAs at `N = 1800` (transposed MMA).
    N16,
}

impl SmallGemmTile {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::N8 => TC_M8_N8_KERNEL,
            Self::N16 => TC_M8_N16_KERNEL,
        }
    }
}

pub(crate) struct SmallGemmCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> SmallGemmCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "small_gemm_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }

        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "small_gemm_cuda manifest contains duplicate kernel entry".to_owned(),
                ));
            }
        }
        for required in [TC_M8_N8_KERNEL, TC_M8_N16_KERNEL] {
            if !specs.contains_key(required) {
                return Err(ExecutorError::Manifest(format!(
                    "small_gemm_cuda kernel set is missing {required}"
                )));
            }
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

        Ok(Self { specs, functions })
    }

    /// Selects the default SM80 tile for `(m, n, k)`, or `None` when the shape
    /// should remain on cuBLASLt (`m == 0`, `m > 8`, unaligned `n`/`k`).
    ///
    /// Uses `N16` for `n >= 1600` (e.g. `fused_mlp` `N = 1800`: 113 CTAs = 2 waves on
    /// CMP 170HX 74 SMs, beating `N8` across every `M = 1..=8` with 0 ULP parity) and
    /// `N8` for `n < 1600` (e.g. `N = 1280`).
    pub fn select(&self, m: u32, n: u32, k: u32) -> Option<SmallGemmTile> {
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
        {
            return None;
        }
        if n >= TC_M8_N16_MIN_N {
            Some(SmallGemmTile::N16)
        } else {
            Some(SmallGemmTile::N8)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &Stream<'ctx>,
        tile: SmallGemmTile,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
            || ldc < n
        {
            return Err(CudaError::InvalidLaunch(
                "small_gemm_cuda requires 1<=M<=8, N%8==0, K%64==0, ldc>=N",
            )
            .into());
        }
        for (what, actual, rows, cols) in [
            ("small_gemm_cuda input", input.len(), m, k),
            ("small_gemm_cuda weight", weight.len(), n, k),
            ("small_gemm_cuda output", output.len(), m, ldc),
        ] {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if actual < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual,
                }
                .into());
            }
        }
        let name = tile.kernel_name();
        let spec = &self.specs[name];
        let grid = spec.grid.evaluate(GridVariables { m, b: m, n })?;
        let args = [
            input.as_arg(),
            weight.as_arg(),
            output.as_arg(),
            (m as i32).into(),
            (n as i32).into(),
            (k as i32).into(),
            (ldc as i32).into(),
        ];
        stream.launch(
            &self.functions[name],
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            &args,
        )?;
        Ok(())
    }
}

fn expected_constexprs(n_tile: u32) -> BTreeMap<String, u32> {
    [
        ("MAX_M", TC_M8_MAX_M),
        ("N_TILE", n_tile),
        ("K_WARPS", TC_M8_K_WARPS),
        ("K_ALIGN", TC_M8_K_ALIGN),
        ("N_ALIGN", TC_M8_N_ALIGN),
        ("THREADS", TC_M8_THREADS),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value))
    .collect()
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (n_tile, expected_grid_str) = match spec.name.as_str() {
        TC_M8_N8_KERNEL => (TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)"),
        TC_M8_N16_KERNEL => (TC_M8_N16_TILE, "(cdiv(N, 16), 1, 1)"),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown small_gemm_cuda kernel {}",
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
    if spec.cubin != CUBIN_NAME {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected cubin {CUBIN_NAME}, got {}",
            spec.name, spec.cubin
        )));
    }
    if !spec.variants.is_empty() {
        return Err(ExecutorError::Manifest(format!(
            "{} does not support variants",
            spec.name
        )));
    }
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != GEMM_ARGS {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != TC_M8_K_WARPS || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_consts = expected_constexprs(n_tile);
    if spec.constexprs != expected_consts {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda constexprs for {}: expected {expected_consts:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock small_gemm_cuda cubin";
    std::fs::write(directory.join(CUBIN_NAME), image).unwrap();
    let digest = sha256(image).hex();

    let entries = [
        (TC_M8_N8_KERNEL, TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", 4u32),
        (
            TC_M8_N16_KERNEL,
            TC_M8_N16_TILE,
            "(cdiv(N, 16), 1, 1)",
            3u32,
        ),
    ];
    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, n_tile, grid, stages)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in GEMM_ARGS.iter().enumerate() {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let consts = expected_constexprs(*n_tile);
        let mut consts_json = String::new();
        for (c_idx, (c_name, c_val)) in consts.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let smem = if *n_tile == TC_M8_N8_TILE { 1024 } else { 2560 };
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": {TC_M8_K_WARPS}, \"num_stages\": {stages}, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"{CUBIN_NAME}\", \"sha256\": \"{digest}\", \"ptxas\": {{\"registers\": 48, \"smem_bytes\": {smem}, \"stack_frame_bytes\": 0, \"spill_stores_bytes\": 0, \"spill_loads_bytes\": 0}}}}"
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
                "sm80-small-gemm-cuda-{label}-{}-{id}",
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
    fn load_validates_manifest_sha256_abi_and_dispatches_n8_and_n16() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let missing = TempDir::new("missing");
        let err = SmallGemmCudaBackend::load(&ctx, &missing.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = SmallGemmCudaBackend::load(&ctx, &valid.0).unwrap();

        // Selection rules: 1..=8, N >= 8 && N % 8 == 0, K >= 64 && K % 64 == 0;
        // N >= 1600 selects N16 (e.g. fused_mlp N=1800), N < 1600 selects N8 (e.g. N=1280).
        assert_eq!(backend.select(1, 1800, 2560), Some(SmallGemmTile::N16));
        assert_eq!(backend.select(5, 1800, 2560), Some(SmallGemmTile::N16));
        assert_eq!(backend.select(7, 1800, 2560), Some(SmallGemmTile::N16));
        assert_eq!(backend.select(8, 1800, 2560), Some(SmallGemmTile::N16));
        assert_eq!(backend.select(1, 1600, 2560), Some(SmallGemmTile::N16));
        assert_eq!(backend.select(1, 1592, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(1, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(5, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(8, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(0, 1800, 2560), None);
        assert_eq!(backend.select(9, 1800, 2560), None);
        assert_eq!(backend.select(16, 1800, 2560), None);
        assert_eq!(backend.select(5, 1796, 2560), None);
        assert_eq!(backend.select(5, 1800, 32), None);

        let stream = ctx.stream().unwrap();
        let input = ctx.allocate::<u16>(8 * 2560).unwrap();
        let weight = ctx.allocate::<u16>(1800 * 2560).unwrap();
        let output = ctx.allocate::<u16>(8 * 1808).unwrap();

        mock::clear_launches();
        backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &output,
                7,
                1800,
                2560,
                1800,
            )
            .unwrap();
        backend
            .launch(
                &stream,
                SmallGemmTile::N16,
                &input,
                &weight,
                &output,
                7,
                1800,
                2560,
                1808,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, TC_M8_N8_KERNEL);
        assert_eq!(launches[0].grid, [225, 1, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments[3..], [7, 1800, 2560, 1800]);

        assert_eq!(launches[1].name, TC_M8_N16_KERNEL);
        assert_eq!(launches[1].grid, [113, 1, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[1].arguments[3..], [7, 1800, 2560, 1808]);

        // Undersized output buffer and invalid ldc rejected cleanly.
        let small_out = ctx.allocate::<u16>(4 * 1800).unwrap();
        let err = backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &small_out,
                5,
                1800,
                2560,
                1800,
            )
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Cuda(CudaError::InvalidLength { .. })),
            "{err}"
        );
        let err = backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &output,
                5,
                1800,
                2560,
                1799,
            )
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Cuda(CudaError::InvalidLaunch(_))),
            "{err}"
        );
    }

    #[test]
    fn load_rejects_tampered_sha_missing_entry_and_wrong_format() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Tampered cubin hash.
        let bad_sha = TempDir::new("bad-sha");
        write_mock_pack(&bad_sha.0);
        std::fs::write(bad_sha.0.join(CUBIN_NAME), b"corrupted").unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_sha.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong format (triton instead of native cuda).
        let bad_fmt = TempDir::new("bad-fmt");
        write_mock_pack(&bad_fmt.0);
        let text = std::fs::read_to_string(bad_fmt.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_fmt.0.join("manifest.json"),
            text.replace("sm80-cuda-kernels/v1", "sm80-triton-kernels/v1"),
        )
        .unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_fmt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");

        // Wrong grid expression.
        let bad_grid = TempDir::new("bad-grid");
        write_mock_pack(&bad_grid.0);
        let text = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            text.replace("(cdiv(N, 8), 1, 1)", "(cdiv(N, 4), 1, 1)"),
        )
        .unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_grid.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");
    }
}
