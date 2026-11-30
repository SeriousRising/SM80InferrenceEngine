//! Raw SM80 CUDA BF16 Tensor-Core tiled QSA index score backend (Unit P25,
//! `--qsa-scores-cuda`).
//!
//! Sources live in `kernels/qsa_scores_cuda/qsa_index_scores_cuda.cu` and
//! compile with `tools/build_kernels.py --set qsa_scores_cuda` into an
//! `sm80-cuda-kernels/v1` kernel pack containing:
//! - `qsa_index_scores_m1_cuda` (optional in manifest, SHA-256 and ABI
//!   verified whenever present; Wave D3): BLOCK_M = 1 specialized single-row
//!   scalar FP32 FMA + 16-lane half-warp XOR butterfly reduction across 4 index
//!   heads x BLOCK_N = 64 compressed key blocks, grid `(M, cdiv(N, 64), 1)`,
//!   block `(128, 1, 1)` (4 warps / 8 half-warps), 0 dynamic shared memory bytes.
//! - `qsa_index_scores_m8_cuda` (optional in manifest, SHA-256 and ABI
//!   verified whenever present; Wave Q31): BLOCK_M = 8 query rows x BLOCK_N = 64
//!   compressed key blocks, grid `(cdiv(M, 8), cdiv(N, 64), 1)`, block
//!   `(128, 1, 1)` (4 warps), 0 dynamic shared memory bytes.
//! - `qsa_index_scores_m16_cuda`: BLOCK_M = 16 query rows x BLOCK_N = 64
//!   compressed key blocks, grid `(cdiv(M, 16), cdiv(N, 64), 1)`, block
//!   `(128, 1, 1)` (4 warps), 0 dynamic shared memory bytes.
//! - `qsa_index_scores_m32_cuda` (optional in manifest, SHA-256 and ABI
//!   verified whenever present): BLOCK_M = 32 x BLOCK_N = 64, grid
//!   `(cdiv(M, 32), cdiv(N, 64), 1)`.
//!
//! Zero extra VRAM: operates purely on existing `QsaScratch::index_query`,
//! `QsaCaches::compressed`, `QsaScratch::page_table`, `QsaScratch::positions`,
//! `Scratch::token_request`, and `QsaCaches::scores`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};
use super::qsa;

pub(crate) const SCORES_M1_KERNEL: &str = "qsa_index_scores_m1_cuda";
pub(crate) const SCORES_M8_KERNEL: &str = "qsa_index_scores_m8_cuda";
pub(crate) const SCORES_M16_KERNEL: &str = "qsa_index_scores_m16_cuda";
pub(crate) const SCORES_M32_KERNEL: &str = "qsa_index_scores_m32_cuda";

pub(crate) const BLOCK_M1: u32 = 1;
pub(crate) const BLOCK_M8: u32 = 8;
pub(crate) const BLOCK_M16: u32 = 16;
pub(crate) const BLOCK_M32: u32 = 32;
pub(crate) const BLOCK_N: u32 = 64;
pub(crate) const BK: u32 = 32;

const SCORES_ARGS: &[(&str, &str)] = &[
    ("index_q_ptr", "*bf16"),
    ("compressed_ptr", "*bf16"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("num_tokens", "i32"),
    ("direct_pages", "i32"),
];

#[derive(Clone, Copy)]
struct ScoreTile {
    rows: u32,
    plain: &'static str,
    hist: &'static str,
    persistent: &'static str,
    persistent_hist: &'static str,
    grid: &'static str,
    persistent_grid: &'static str,
}

impl ScoreTile {
    fn name(self, persistent: bool, hist: bool) -> &'static str {
        match (persistent, hist) {
            (false, false) => self.plain,
            (false, true) => self.hist,
            (true, false) => self.persistent,
            (true, true) => self.persistent_hist,
        }
    }
}

const DECODE_TILES: [ScoreTile; 3] = [
    ScoreTile {
        rows: BLOCK_M1,
        plain: SCORES_M1_KERNEL,
        hist: "qsa_index_scores_m1_hist_cuda",
        persistent: "qsa_index_scores_m1_persist_cuda",
        persistent_hist: "qsa_index_scores_m1_persist_hist_cuda",
        grid: "(M, cdiv(N, 64), 1)",
        persistent_grid: "(M, N, 1)",
    },
    ScoreTile {
        rows: BLOCK_M8,
        plain: SCORES_M8_KERNEL,
        hist: "qsa_index_scores_m8_hist_cuda",
        persistent: "qsa_index_scores_m8_persist_cuda",
        persistent_hist: "qsa_index_scores_m8_persist_hist_cuda",
        grid: "(cdiv(M, 8), cdiv(N, 64), 1)",
        persistent_grid: "(cdiv(M, 8), N, 1)",
    },
    ScoreTile {
        rows: BLOCK_M16,
        plain: SCORES_M16_KERNEL,
        hist: "qsa_index_scores_m16_hist_cuda",
        persistent: "qsa_index_scores_m16_persist_cuda",
        persistent_hist: "qsa_index_scores_m16_persist_hist_cuda",
        grid: "(cdiv(M, 16), cdiv(N, 64), 1)",
        persistent_grid: "(cdiv(M, 16), N, 1)",
    },
];

pub(crate) struct QsaScoresCudaBackend<'ctx> {
    persistent: bool,
    wave_ctas: u32,
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> QsaScoresCudaBackend<'ctx> {
    #[cfg(test)]
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        Self::load_for(ctx, directory, false, false)
    }

    pub fn load_for(
        ctx: &'ctx Context,
        directory: &Path,
        persistent: bool,
        hist: bool,
    ) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "qsa_scores_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }

        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            specs.insert(spec.name.clone(), spec);
        }
        if !specs.contains_key(SCORES_M16_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "qsa_scores_cuda kernel set is missing {SCORES_M16_KERNEL}"
            )));
        }

        for tile in DECODE_TILES {
            for kernel in [
                persistent.then_some(tile.persistent),
                hist.then_some(tile.name(persistent, true)),
            ]
            .into_iter()
            .flatten()
            {
                if !specs.contains_key(kernel) {
                    return Err(ExecutorError::Manifest(format!(
                        "rebuild qsa_scores_cuda: missing {kernel}"
                    )));
                }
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
            if spec.name.contains("_persist") && !persistent
                || spec.name.ends_with("_hist_cuda")
                    && (!hist || spec.name.contains("_persist") != persistent)
            {
                continue;
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin])?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        let wave_ctas = if persistent {
            ctx.multi_processor_count()?.max(1) as u32 * 3
        } else {
            0
        };
        Ok(Self {
            persistent,
            wave_ctas,
            specs,
            functions,
        })
    }

    pub fn has_m32(&self) -> bool {
        self.functions.contains_key(SCORES_M32_KERNEL)
    }

    pub fn prefill_kernel_name(&self, tokens: u32, prefer_m32: bool) -> &'static str {
        if prefer_m32 && tokens >= BLOCK_M32 && self.has_m32() {
            SCORES_M32_KERNEL
        } else {
            DECODE_TILES[2].name(self.persistent, false)
        }
    }

    pub fn launch_scores_prefill(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        max_visible: u32,
        prefer_m32: bool,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if tokens == 0 || max_visible == 0 {
            return Ok(());
        }
        let name = self.prefill_kernel_name(tokens, prefer_m32);
        self.launch(stream, name, tokens, max_visible, arguments)
    }

    #[cfg(test)]
    pub fn launch_scores(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        max_visible: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_scores_prefill(stream, tokens, max_visible, false, arguments)
    }

    pub fn decode_kernel_name(&self, tokens: u32) -> &'static str {
        self.decode_name(tokens, false)
    }

    pub fn decode_name(&self, tokens: u32, hist: bool) -> &'static str {
        let tile = DECODE_TILES
            .iter()
            .find(|tile| tokens <= tile.rows && self.functions.contains_key(tile.plain))
            .unwrap_or(&DECODE_TILES[2]);
        tile.name(self.persistent, hist)
    }

    pub fn launch_scores_decode(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        grid_visible: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if tokens == 0 || grid_visible == 0 {
            return Ok(());
        }
        let name = self.decode_kernel_name(tokens);
        self.launch(stream, name, tokens, grid_visible, arguments)
    }

    pub fn launch(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        tokens: u32,
        max_visible: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.specs[name];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        if tokens == 0 || max_visible == 0 {
            return Ok(());
        }
        let n = if name.contains("_persist") {
            let grid_x = tokens.div_ceil(spec.constexprs["BLOCK_M"]);
            max_visible
                .div_ceil(BLOCK_N)
                .min((self.wave_ctas / grid_x).max(1))
        } else {
            max_visible
        };
        let grid = spec.grid.evaluate(GridVariables {
            m: tokens,
            b: tokens,
            n,
        })?;
        stream.launch(
            &self.functions[name],
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            arguments,
        )?;
        Ok(())
    }
}

fn expected_constexprs(block_m: u32) -> BTreeMap<String, u32> {
    [
        ("INDEX_HEADS", qsa::INDEX_HEADS as u32),
        ("D", qsa::INDEX_DIM as u32),
        ("RATIO", qsa::COMPRESS_RATIO as u32),
        ("PAGE", qsa::PAGE as u32),
        ("CPAGE", (qsa::PAGE / qsa::COMPRESS_RATIO) as u32),
        ("BLOCK_M", block_m),
        ("BLOCK_N", BLOCK_N),
        ("BK", BK),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value))
    .collect()
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let name = spec.name.as_str();
    let hist = name.ends_with("_hist_cuda");
    let persistent = name.contains("_persist");
    let (block_m, expected_grid_str) = if name == SCORES_M32_KERNEL {
        (BLOCK_M32, "(cdiv(M, 32), cdiv(N, 64), 1)")
    } else {
        let tile = DECODE_TILES
            .iter()
            .find(|tile| tile.name(persistent, hist) == name)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!("unknown qsa_scores_cuda kernel {name}"))
            })?;
        (
            tile.rows,
            if persistent {
                tile.persistent_grid
            } else {
                tile.grid
            },
        )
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
    let expected = SCORES_ARGS
        .iter()
        .copied()
        .chain(hist.then_some(("global_hist_ptr", "*u32")));
    if !actual.into_iter().eq(expected) {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != 4 || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_scores_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_scores_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_consts = expected_constexprs(block_m);
    if spec.constexprs != expected_consts {
        return Err(ExecutorError::Manifest(format!(
            "invalid qsa_scores_cuda constexprs for {}: expected {expected_consts:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy_no_m1(directory: &Path) {
    write_mock_pack_entries(directory, false, true, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy_no_m8(directory: &Path) {
    write_mock_pack_entries(directory, false, false, true);
}

#[cfg(test)]
fn write_mock_pack_entries(
    directory: &Path,
    include_m1: bool,
    include_m8: bool,
    include_m32: bool,
) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock qsa_index_scores_cuda cubin";
    std::fs::write(directory.join("qsa_index_scores_cuda.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries = Vec::new();
    if include_m1 {
        entries.push((SCORES_M1_KERNEL, BLOCK_M1, "(M, cdiv(N, 64), 1)"));
    }
    if include_m8 {
        entries.push((SCORES_M8_KERNEL, BLOCK_M8, "(cdiv(M, 8), cdiv(N, 64), 1)"));
    }
    entries.push((
        SCORES_M16_KERNEL,
        BLOCK_M16,
        "(cdiv(M, 16), cdiv(N, 64), 1)",
    ));
    if include_m1 && include_m8 {
        for tile in DECODE_TILES {
            entries.extend([
                (tile.hist, tile.rows, tile.grid),
                (tile.persistent, tile.rows, tile.persistent_grid),
                (tile.persistent_hist, tile.rows, tile.persistent_grid),
            ]);
        }
    }
    if include_m32 {
        entries.push((
            SCORES_M32_KERNEL,
            BLOCK_M32,
            "(cdiv(M, 32), cdiv(N, 64), 1)",
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, block_m, grid)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in SCORES_ARGS
            .iter()
            .copied()
            .chain(
                name.ends_with("_hist_cuda")
                    .then_some(("global_hist_ptr", "*u32")),
            )
            .enumerate()
        {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let consts = expected_constexprs(*block_m);
        let mut consts_json = String::new();
        for (c_idx, (c_name, c_val)) in consts.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": 4, \"num_stages\": 2, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"qsa_index_scores_cuda.cubin\", \"sha256\": \"{digest}\", \"ptxas\": {{\"registers\": 125, \"smem_bytes\": 17044, \"stack_frame_bytes\": 0, \"spill_stores_bytes\": 0, \"spill_loads_bytes\": 0}}}}"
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
                "sm80-qsa-scores-cuda-{label}-{}-{id}",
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
    fn load_validates_manifest_sha256_abi_grid_and_dispatches() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Missing directory/manifest fails with Io error.
        let missing = TempDir::new("missing");
        let err = QsaScoresCudaBackend::load(&ctx, &missing.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid 2-kernel pack (including ptxas metadata) loads and dispatches cleanly.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = QsaScoresCudaBackend::load(&ctx, &valid.0).unwrap();
        let stream = ctx.stream().unwrap();
        let index_q = ctx
            .allocate::<u16>(256 * qsa::INDEX_HEADS * qsa::INDEX_DIM)
            .unwrap();
        let compressed = ctx.allocate::<u16>(1024 * qsa::INDEX_DIM).unwrap();
        let page_table = ctx.allocate::<i32>(64).unwrap();
        let positions = ctx.allocate::<i32>(256).unwrap();
        let token_req = ctx.allocate::<i32>(256).unwrap();
        let scores = ctx.allocate::<f32>(256 * 1024).unwrap();

        mock::clear_launches();
        // Zero max_visible skips launch cleanly.
        let args_m80_dp1 = [
            index_q.as_arg(),
            compressed.as_arg(),
            page_table.as_arg(),
            64i32.into(),
            positions.as_arg(),
            token_req.as_arg(),
            scores.as_arg(),
            1024i32.into(),
            80i32.into(),
            1i32.into(),
        ];
        backend
            .launch_scores(&stream, 80, 0, &args_m80_dp1)
            .unwrap();
        assert!(mock::launches().is_empty());

        // M=80, max_visible=1044 -> grid=(5, 17, 1), block=(128, 1, 1), direct_pages=1.
        backend
            .launch_scores(&stream, 80, 1044, &args_m80_dp1)
            .unwrap();
        // M=256, max_visible=46250 -> grid=(16, 723, 1), block=(128, 1, 1), direct_pages=0.
        let args_m256_dp0 = [
            index_q.as_arg(),
            compressed.as_arg(),
            page_table.as_arg(),
            2891i32.into(),
            positions.as_arg(),
            token_req.as_arg(),
            scores.as_arg(),
            46256i32.into(),
            256i32.into(),
            0i32.into(),
        ];
        backend
            .launch_scores(&stream, 256, 46_250, &args_m256_dp0)
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, SCORES_M16_KERNEL);
        assert_eq!(launches[0].grid, [5, 17, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments[3], 64);
        assert_eq!(launches[0].arguments[7], 1024);
        assert_eq!(launches[0].arguments[8], 80);
        assert_eq!(launches[0].arguments[9], 1);

        assert_eq!(launches[1].name, SCORES_M16_KERNEL);
        assert_eq!(launches[1].grid, [16, 723, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[1].arguments[3], 2891);
        assert_eq!(launches[1].arguments[7], 46256);
        assert_eq!(launches[1].arguments[8], 256);
        assert_eq!(launches[1].arguments[9], 0);

        // Decode dispatch: M == 1 uses m1, 2 <= M <= 8 uses m8, M > 8 uses m16.
        mock::clear_launches();
        backend
            .launch_scores_decode(&stream, 1, 4096, &args_m80_dp1)
            .unwrap();
        backend
            .launch_scores_decode(&stream, 7, 4096, &args_m80_dp1)
            .unwrap();
        backend
            .launch_scores_decode(&stream, 8, 8192, &args_m80_dp1)
            .unwrap();
        backend
            .launch_scores_decode(&stream, 9, 8192, &args_m80_dp1)
            .unwrap();
        let decode_launches = mock::launches();
        assert_eq!(decode_launches.len(), 4);
        assert_eq!(decode_launches[0].name, SCORES_M1_KERNEL);
        assert_eq!(decode_launches[0].grid, [1, 64, 1]);
        assert_eq!(decode_launches[1].name, SCORES_M8_KERNEL);
        assert_eq!(decode_launches[1].grid, [1, 64, 1]);
        assert_eq!(decode_launches[2].name, SCORES_M8_KERNEL);
        assert_eq!(decode_launches[2].grid, [1, 128, 1]);
        assert_eq!(decode_launches[3].name, SCORES_M16_KERNEL);
        assert_eq!(decode_launches[3].grid, [1, 128, 1]);

        // Legacy v2 3-kernel pack (m8 + m16 + m32, without optional m1) loads cleanly and falls back to m8 for M=1.
        let legacy_v2 = TempDir::new("legacyv2");
        write_mock_pack_legacy_no_m1(&legacy_v2.0);
        let backend_v2 = QsaScoresCudaBackend::load(&ctx, &legacy_v2.0).unwrap();
        mock::clear_launches();
        backend_v2
            .launch_scores_decode(&stream, 1, 4096, &args_m80_dp1)
            .unwrap();
        assert_eq!(mock::launches()[0].name, SCORES_M8_KERNEL);
        assert_eq!(mock::launches()[0].grid, [1, 64, 1]);

        // Legacy 2-kernel pack (m16 + m32, without optional m1 or m8) loads cleanly and falls back to m16.
        let legacy_2 = TempDir::new("legacy2");
        write_mock_pack_legacy_no_m8(&legacy_2.0);
        let backend_legacy = QsaScoresCudaBackend::load(&ctx, &legacy_2.0).unwrap();
        mock::clear_launches();
        backend_legacy
            .launch_scores_decode(&stream, 7, 4096, &args_m80_dp1)
            .unwrap();
        assert_eq!(mock::launches()[0].name, SCORES_M16_KERNEL);
        assert_eq!(mock::launches()[0].grid, [1, 64, 1]);

        // m16-only pack (without optional m1, m8, or m32) also loads cleanly.
        let m16_only = TempDir::new("m16only");
        write_mock_pack_entries(&m16_only.0, false, false, false);
        let backend_m16 = QsaScoresCudaBackend::load(&ctx, &m16_only.0).unwrap();
        mock::clear_launches();
        backend_m16
            .launch_scores(&stream, 17, 65, &args_m80_dp1)
            .unwrap();
        assert_eq!(mock::launches()[0].grid, [2, 2, 1]);

        // Corrupt cubin fails with KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("qsa_index_scores_cuda.cubin"), b"corrupted").unwrap();
        let err = QsaScoresCudaBackend::load(&ctx, &corrupt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Tampered SHA-256 on ONLY the optional m32 entry sharing the same cubin fails.
        let bad_m32_sha = TempDir::new("badm32sha");
        write_mock_pack(&bad_m32_sha.0);
        let manifest = std::fs::read_to_string(bad_m32_sha.0.join("manifest.json")).unwrap();
        let last_sha = manifest.rfind("\"sha256\": \"").unwrap();
        let mut tampered = manifest.clone();
        tampered.replace_range(last_sha + 11..last_sha + 11 + 64, &"0".repeat(64));
        std::fs::write(bad_m32_sha.0.join("manifest.json"), tampered).unwrap();
        let err = QsaScoresCudaBackend::load(&ctx, &bad_m32_sha.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::KernelHashMismatch(ref name) if name == SCORES_M32_KERNEL),
            "{err}"
        );

        // Missing cubin fails with Io.
        let no_cubin = TempDir::new("nocubin");
        write_mock_pack(&no_cubin.0);
        std::fs::remove_file(no_cubin.0.join("qsa_index_scores_cuda.cubin")).unwrap();
        let err = QsaScoresCudaBackend::load(&ctx, &no_cubin.0).err().unwrap();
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
        let err = QsaScoresCudaBackend::load(&ctx, &bad_fmt.0).err().unwrap();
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
        let err = QsaScoresCudaBackend::load(&ctx, &bad_abi.0).err().unwrap();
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
            manifest.replace(
                "\"grid\": \"(cdiv(M, 16), cdiv(N, 64), 1)\"",
                "\"grid\": \"(cdiv(M, 32), cdiv(N, 64), 1)\"",
            ),
        )
        .unwrap();
        let err = QsaScoresCudaBackend::load(&ctx, &bad_grid.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(SCORES_M16_KERNEL) && msg.contains("grid")),
            "{err}"
        );

        // Wrong constexprs fails with Manifest error.
        let bad_const = TempDir::new("badconst");
        write_mock_pack(&bad_const.0);
        let manifest = std::fs::read_to_string(bad_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_const.0.join("manifest.json"),
            manifest.replace("\"BLOCK_N\": 64", "\"BLOCK_N\": 128"),
        )
        .unwrap();
        let err = QsaScoresCudaBackend::load(&ctx, &bad_const.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("constexprs")),
            "{err}"
        );
    }

    #[test]
    fn prefill_m32_dispatch_and_fallback() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // 4-kernel pack (m1 + m8 + m16 + m32): m32 activates ONLY when prefer_m32 && tokens >= 32.
        let full = TempDir::new("prefill-m32-full");
        write_mock_pack(&full.0);
        let backend = QsaScoresCudaBackend::load(&ctx, &full.0).unwrap();
        assert!(backend.has_m32());
        assert_eq!(backend.prefill_kernel_name(80, false), SCORES_M16_KERNEL);
        assert_eq!(backend.prefill_kernel_name(16, true), SCORES_M16_KERNEL);
        assert_eq!(backend.prefill_kernel_name(31, true), SCORES_M16_KERNEL);
        assert_eq!(backend.prefill_kernel_name(32, true), SCORES_M32_KERNEL);
        assert_eq!(backend.prefill_kernel_name(37, true), SCORES_M32_KERNEL);
        assert_eq!(backend.prefill_kernel_name(80, true), SCORES_M32_KERNEL);

        let dummy_bf16 = ctx.allocate::<u16>(16).unwrap();
        let dummy_i32 = ctx.allocate::<i32>(16).unwrap();
        let dummy_f32 = ctx.allocate::<f32>(16).unwrap();
        let make_args = |tokens: u32| {
            [
                dummy_bf16.as_arg(),
                dummy_bf16.as_arg(),
                dummy_i32.as_arg(),
                64i32.into(),
                dummy_i32.as_arg(),
                dummy_i32.as_arg(),
                dummy_f32.as_arg(),
                1024i32.into(),
                (tokens as i32).into(),
                1i32.into(),
            ]
        };
        mock::clear_launches();
        backend
            .launch_scores_prefill(&stream, 37, 200, true, &make_args(37))
            .unwrap();
        backend
            .launch_scores_prefill(&stream, 80, 200, false, &make_args(80))
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, SCORES_M32_KERNEL);
        assert_eq!(
            launches[0].grid,
            [37u32.div_ceil(32), 200u32.div_ceil(64), 1]
        );
        assert_eq!(launches[1].name, SCORES_M16_KERNEL);
        assert_eq!(
            launches[1].grid,
            [80u32.div_ceil(16), 200u32.div_ceil(64), 1]
        );

        // Legacy pack without m32 gracefully falls back to m16 even when prefer_m32 is true.
        let legacy = TempDir::new("prefill-m32-legacy");
        write_mock_pack_entries(&legacy.0, false, false, false);
        let legacy_backend = QsaScoresCudaBackend::load(&ctx, &legacy.0).unwrap();
        assert!(!legacy_backend.has_m32());
        assert_eq!(
            legacy_backend.prefill_kernel_name(80, true),
            SCORES_M16_KERNEL
        );
    }
}
