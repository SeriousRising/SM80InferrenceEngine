//! Raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY GDN prefill backend (Wave Q8b, `--gdn-kernels cuda-chunk`).
//!
//! Sources live in `kernels/gdn_chunk_cuda/gdn_chunk_prefill.cu` and compile with
//! `tools/gdn_chunk_cuda.py` / `tools/build_kernels.py --set gdn_chunk_cuda`
//! (`sm80-cuda-kernels/v1`). Two entry points are loaded from `gdn_chunk_prefill.cubin`:
//! - `gdn_chunk64_wy_prep_cuda`: chunk-parallel WY preparation (BF16 `W`, BF16 `U`, FP32 `g_cum`)
//!   via SM80 BF16 Tensor Cores and exact FP32 block triangular inversion.
//! - `gdn_chunk64_state_scan_cuda`: inter-chunk BF16 Tensor-Core recurrence and BF16 output
//!   across `V_TILES = 4` value-row tiles (`BV = 32`), writing final state `ht` once per
//!   sequence (`FINAL_STATE_ONLY=true`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const WY_PREP_KERNEL: &str = "gdn_chunk64_wy_prep_cuda";
pub(crate) const STATE_SCAN_KERNEL: &str = "gdn_chunk64_state_scan_cuda";

pub(crate) const GDN_H: u32 = 16;
pub(crate) const GDN_HV: u32 = 48;
pub(crate) const GDN_K: u32 = 128;
pub(crate) const GDN_V: u32 = 128;
pub(crate) const GDN_CHUNK_SIZE: u32 = 64;
pub(crate) const GDN_BV: u32 = 32;
pub(crate) const GDN_V_TILES: u32 = 4;
pub(crate) const GDN_NUM_WARPS: u32 = 4;
pub(crate) const GDN_INDICES_SEQ_STRIDE: u32 = 5;

const KERNEL_NAMES: [&str; 2] = [WY_PREP_KERNEL, STATE_SCAN_KERNEL];

const WY_PREP_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const STATE_SCAN_ARGS: &[(&str, &str)] = &[
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

pub(crate) struct GdnChunkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnChunkCudaBackend<'ctx> {
    /// Device scratch bytes (`w` and `u` in BF16, `g_cum` in FP32) required by `gdn_chunk_cuda`.
    pub(crate) const fn workspace_bytes(flat_rows: usize) -> usize {
        flat_rows
            * (GDN_HV as usize * (GDN_K as usize + GDN_V as usize) * size_of::<u16>()
                + GDN_HV as usize * size_of::<f32>())
    }

    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "gdn_chunk_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "gdn_chunk_cuda manifest has duplicate kernel entry".to_owned(),
                ));
            }
        }
        for name in KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "gdn_chunk_cuda kernel set is missing {name}"
                )));
            }
        }
        if specs.len() != KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "gdn_chunk_cuda kernel set has unexpected entries".to_owned(),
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

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wy_prep(
        &self,
        stream: &Stream<'ctx>,
        decay: KernelArg<'ctx, '_>,
        beta: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        v: KernelArg<'ctx, '_>,
        w_out: KernelArg<'ctx, '_>,
        u_out: KernelArg<'ctx, '_>,
        g_cum_out: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{WY_PREP_KERNEL} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = &self.specs[WY_PREP_KERNEL];
        let max_chunks = tokens.div_ceil(GDN_CHUNK_SIZE);
        let config = LaunchConfig::new(
            [max_chunks, batch * GDN_HV, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[WY_PREP_KERNEL],
            config,
            &[
                decay,
                beta,
                k,
                v,
                w_out,
                u_out,
                g_cum_out,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_state_scan(
        &self,
        stream: &Stream<'ctx>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        u: KernelArg<'ctx, '_>,
        g_cum: KernelArg<'ctx, '_>,
        o: KernelArg<'ctx, '_>,
        h0: KernelArg<'ctx, '_>,
        ht: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{STATE_SCAN_KERNEL} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = &self.specs[STATE_SCAN_KERNEL];
        let config = LaunchConfig::new(
            [GDN_V_TILES, batch * GDN_HV, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[STATE_SCAN_KERNEL],
            config,
            &[
                q,
                k,
                w,
                u,
                g_cum,
                o,
                h0,
                ht,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_grid): (&[(&str, &str)], &str) = match spec.name.as_str() {
        WY_PREP_KERNEL => (WY_PREP_ARGS, "(cdiv(M, 64), B * 48, 1)"),
        STATE_SCAN_KERNEL => (STATE_SCAN_ARGS, "(4, B * 48, 1)"),
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected gdn_chunk_cuda kernel {other}"
            )));
        }
    };
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.num_warps != GDN_NUM_WARPS || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda launch config (expected num_warps={GDN_NUM_WARPS}, smem=0)",
            spec.name
        )));
    }
    if spec.grid != Grid::parse(expected_grid)? {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda grid (expected {expected_grid})",
            spec.name
        )));
    }
    let actual: Vec<(&str, &str)> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda ABI",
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
    let chunk = get("CHUNK")?;
    let stride = get("INDICES_SEQ_STRIDE")?;
    if h != GDN_H
        || hv != GDN_HV
        || k != GDN_K
        || v != GDN_V
        || chunk != GDN_CHUNK_SIZE
        || stride != GDN_INDICES_SEQ_STRIDE
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported geometry H={h} HV={hv} K={k} V={v} CHUNK={chunk} STRIDE={stride}",
            spec.name
        )));
    }
    if spec.name == STATE_SCAN_KERNEL {
        let bv = get("BV")?;
        let v_tiles = get("V_TILES")?;
        if bv != GDN_BV || v_tiles != GDN_V_TILES {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported tiling BV={bv} V_TILES={v_tiles}",
                spec.name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock gdn_chunk_prefill cubin";
    std::fs::write(directory.join("gdn_chunk_prefill.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let entries: [(&str, &[(&str, &str)], &str, &str); 2] = [
        (
            WY_PREP_KERNEL,
            WY_PREP_ARGS,
            "(cdiv(M, 64), B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"INDICES_SEQ_STRIDE\": 5}",
        ),
        (
            STATE_SCAN_KERNEL,
            STATE_SCAN_ARGS,
            "(4, B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"BV\": 32, \"V_TILES\": 4, \"INDICES_SEQ_STRIDE\": 5}",
        ),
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
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {constexprs}, \"num_warps\": {GDN_NUM_WARPS}, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"gdn_chunk_prefill.cubin\", \"sha256\": \"{digest}\"}}"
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
                "sm80-gdn-chunk-cuda-{label}-{}-{id}",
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
    fn load_validates_manifest_sha_abi_grid_and_launches_both_kernels() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);

        // Corrupt cubin -> KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("gdn_chunk_prefill.cubin"), b"corrupt").unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &corrupt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong ABI -> Manifest error.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace("\"N\", \"type\": \"i64\"", "\"N\", \"type\": \"i32\""),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_abi.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda ABI")),
            "{err}"
        );

        // Wrong warps -> Manifest error.
        let bad_warps = TempDir::new("badwarps");
        write_mock_pack(&bad_warps.0);
        let manifest = std::fs::read_to_string(bad_warps.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_warps.0.join("manifest.json"),
            manifest.replacen("\"num_warps\": 4", "\"num_warps\": 8", 1),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_warps.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda launch config")),
            "{err}"
        );

        // Wrong grid -> Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replace("(4, B * 48, 1)", "(8, B * 48, 1)"),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_grid.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda grid")),
            "{err}"
        );

        // Legacy v1 FP32 w_out/u_out ABI -> Manifest error.
        let legacy_fp32 = TempDir::new("legacyfp32");
        write_mock_pack(&legacy_fp32.0);
        let manifest = std::fs::read_to_string(legacy_fp32.0.join("manifest.json")).unwrap();
        std::fs::write(
            legacy_fp32.0.join("manifest.json"),
            manifest.replace(
                "\"w_out\", \"type\": \"*bf16\"",
                "\"w_out\", \"type\": \"*fp32\"",
            ),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &legacy_fp32.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda ABI")),
            "{err}"
        );

        assert_eq!(
            GdnChunkCudaBackend::workspace_bytes(2048),
            2048 * (2 * 48 * 128 * 2 + 48 * 4)
        );

        // Valid load & launch both kernels.
        let backend = GdnChunkCudaBackend::load(&ctx, &valid.0).unwrap();
        let stream = ctx.stream().unwrap();
        let f32_buf = ctx.allocate::<f32>(128 * 48 * 128).unwrap();
        let bf16_buf = ctx.allocate::<u16>(128 * 48 * 128).unwrap();
        let i32_buf = ctx.allocate::<i32>(16).unwrap();

        mock::clear_launches();
        backend
            .launch_wy_prep(
                &stream,
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                2,
                130,
            )
            .unwrap();
        backend
            .launch_state_scan(
                &stream,
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                2,
                130,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, WY_PREP_KERNEL);
        assert_eq!(launches[0].grid, [3, 96, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments.len(), 12);
        assert_eq!(&launches[0].arguments[10..], &[2, 130]);

        assert_eq!(launches[1].name, STATE_SCAN_KERNEL);
        assert_eq!(launches[1].grid, [4, 96, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[1].arguments.len(), 13);
        assert_eq!(&launches[1].arguments[11..], &[2, 130]);

        // Zero batch/tokens rejected.
        assert!(
            backend
                .launch_wy_prep(
                    &stream,
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    0,
                    64,
                )
                .is_err()
        );
        assert!(
            backend
                .launch_state_scan(
                    &stream,
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    1,
                    0,
                )
                .is_err()
        );
    }
}
