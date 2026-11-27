//! Raw SM80 CUDA router and zero-copy strided MoE/split kernel backend (Unit P6b).
//!
//! Built with `tools/build_kernels.py --set router_cuda` from
//! `kernels/router_cuda/router_top10.cu` (`sm80-cuda-kernels/v1` manifest).
//! Loaded only when `--moe-zero-copy-overlap` is enabled.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const KERNEL_NAMES: [&str; 5] = [
    "router_top10_cuda",
    "silu_and_mul_strided_bf16",
    "moe_reduce_shared_gate_strided_bf16",
    "split_ba_bf16",
    "split_hc_down_bf16",
];
pub(crate) const ALIGN_CHUNK256_KERNEL: &str = "marlin_moe_align8_chunk256";
pub(super) const ALIGN_FAST_8_KERNEL: &str = "marlin_moe_align8_fast_e512_k10";
pub(super) const ALIGN_FAST_16_KERNEL: &str = "marlin_moe_align16_fast_e512_k10";
pub(super) const ALIGN_FAST_32_KERNEL: &str = "marlin_moe_align32_fast_e512_k10";
const ALIGN_ARGS: &[(&str, &str)] = &[
    ("topk_ids", "*i32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
];

pub(crate) struct RouterCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> RouterCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "router_cuda kernel set must use sm80-cuda-kernels/v1 format".to_owned(),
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
                    "router_cuda kernel set is missing {name}"
                )));
            }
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

        Ok(Self { specs, functions })
    }

    pub fn launch_router_top10(
        &self,
        stream: &Stream<'ctx>,
        logits: KernelArg<'ctx, '_>,
        logits_stride: u32,
        ids: &DeviceBuffer<'ctx, i32>,
        weights: &DeviceBuffer<'ctx, f32>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "router_top10_cuda",
            tokens,
            &[
                logits,
                ids.as_arg(),
                weights.as_arg(),
                (logits_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn launch_silu_and_mul_strided(
        &self,
        stream: &Stream<'ctx>,
        x: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        row_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "silu_and_mul_strided_bf16",
            tokens,
            &[
                x,
                out.as_arg(),
                (row_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_reduce_shared_gate_strided(
        &self,
        stream: &Stream<'ctx>,
        partial: &DeviceBuffer<'ctx, u16>,
        shared: &DeviceBuffer<'ctx, u16>,
        shared_gate: KernelArg<'ctx, '_>,
        out: &DeviceBuffer<'ctx, u16>,
        shared_gate_stride: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "moe_reduce_shared_gate_strided_bf16",
            tokens,
            &[
                partial.as_arg(),
                shared.as_arg(),
                shared_gate,
                out.as_arg(),
                (shared_gate_stride as i32).into(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn launch_split_ba(
        &self,
        stream: &Stream<'ctx>,
        ba: &DeviceBuffer<'ctx, u16>,
        a: &DeviceBuffer<'ctx, u16>,
        b: &DeviceBuffer<'ctx, u16>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "split_ba_bf16",
            tokens,
            &[ba.as_arg(), a.as_arg(), b.as_arg(), (tokens as i32).into()],
        )
    }

    pub fn launch_split_hc_down(
        &self,
        stream: &Stream<'ctx>,
        down: &DeviceBuffer<'ctx, u16>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        injection: &DeviceBuffer<'ctx, u16>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch(
            stream,
            "split_hc_down_bf16",
            tokens,
            &[
                down.as_arg(),
                lowrank.as_arg(),
                injection.as_arg(),
                (tokens as i32).into(),
            ],
        )
    }

    pub fn has_marlin_align_chunk256(&self) -> bool {
        self.specs.contains_key(ALIGN_CHUNK256_KERNEL)
    }

    pub fn has_marlin_align_fast(&self) -> bool {
        self.specs.contains_key(ALIGN_FAST_8_KERNEL)
            && self.specs.contains_key(ALIGN_FAST_16_KERNEL)
            && self.specs.contains_key(ALIGN_FAST_32_KERNEL)
    }

    pub fn fast_align_kernel_name(block_size: u32) -> Result<&'static str, ExecutorError> {
        match block_size {
            8 => Ok(ALIGN_FAST_8_KERNEL),
            16 => Ok(ALIGN_FAST_16_KERNEL),
            32 => Ok(ALIGN_FAST_32_KERNEL),
            _ => Err(ExecutorError::Manifest(format!(
                "unsupported Qwen fast MoE align block size {block_size} (expected 8, 16, or 32)"
            ))),
        }
    }

    pub fn launch_marlin_align_fast(
        &self,
        stream: &Stream<'ctx>,
        block_size: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let name = Self::fast_align_kernel_name(block_size)?;
        if !self.specs.contains_key(name) {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {name}; rebuild router_cuda for fast/large-chunk MoE alignment"
            )));
        }
        self.launch(stream, name, 1, arguments)
    }

    pub fn launch_marlin_align_chunk256(
        &self,
        stream: &Stream<'ctx>,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if !self.has_marlin_align_chunk256() {
            return Err(ExecutorError::Manifest(format!(
                "router_cuda kernel set is missing {ALIGN_CHUNK256_KERNEL}; rebuild router_cuda for max_step_tokens > 80"
            )));
        }
        self.launch(stream, ALIGN_CHUNK256_KERNEL, 1, arguments)
    }

    fn launch(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        tokens: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.specs[name];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        let grid = spec.grid.evaluate(GridVariables {
            m: tokens,
            b: tokens,
            n: 1,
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
    let (expected_args, expected_grid_str, expected_consts, expected_warps): (
        &[(&str, &str)],
        &str,
        &[(&str, u32)],
        u32,
    ) = match spec.name.as_str() {
        "router_top10_cuda" => (
            &[
                ("logits", "*bf16"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            &[("E", 512), ("TOPK", 10), ("WARPS_PER_CTA", 4)],
            4,
        ),
        "silu_and_mul_strided_bf16" => (
            &[
                ("x", "*bf16"),
                ("out", "*bf16"),
                ("row_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(M, 5, 1)",
            &[("N", 640), ("BLOCK_N", 128)],
            4,
        ),
        "moe_reduce_shared_gate_strided_bf16" => (
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ],
            "(M, 10, 1)",
            &[("H", 2560), ("TOPK", 10), ("BLOCK_H", 256)],
            4,
        ),
        "split_ba_bf16" => (
            &[
                ("ba", "*bf16"),
                ("a", "*bf16"),
                ("b", "*bf16"),
                ("tokens", "i32"),
            ],
            "(cdiv(M, 4), 1, 1)",
            &[("BA_WIDTH", 96), ("HALF_WIDTH", 48)],
            4,
        ),
        "split_hc_down_bf16" => (
            &[
                ("down", "*bf16"),
                ("lowrank", "*bf16"),
                ("injection", "*bf16"),
                ("tokens", "i32"),
            ],
            "(M, 1, 1)",
            &[
                ("DOWN_WIDTH", 336),
                ("LOWRANK_WIDTH", 320),
                ("INJECTION_WIDTH", 4),
            ],
            4,
        ),
        ALIGN_CHUNK256_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[("EXPERTS", 512), ("MAX_TOKENS", 256), ("MOE_BLOCK_SIZE", 8)],
            8,
        ),
        ALIGN_FAST_8_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 1024),
                ("MOE_BLOCK_SIZE", 8),
            ],
            32,
        ),
        ALIGN_FAST_16_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 1024),
                ("MOE_BLOCK_SIZE", 16),
            ],
            32,
        ),
        ALIGN_FAST_32_KERNEL => (
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512),
                ("MAX_TOKENS", 1024),
                ("MOE_BLOCK_SIZE", 32),
            ],
            32,
        ),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown router_cuda kernel {}",
                spec.name
            )));
        }
    };
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != expected_warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_constexprs: BTreeMap<String, u32> = expected_consts
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect();
    if spec.constexprs != expected_constexprs {
        return Err(ExecutorError::Manifest(format!(
            "invalid router_cuda constexprs for {}: expected {expected_constexprs:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_with_align(directory, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_align(directory: &Path, include_align_chunk256: bool) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock router_top10 cubin";
    std::fs::write(directory.join("router_top10.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries = vec![
        (
            "router_top10_cuda",
            &[
                ("logits", "*bf16"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(cdiv(M, 4), 1, 1)",
            &[("E", 512u32), ("TOPK", 10), ("WARPS_PER_CTA", 4)][..],
            4u32,
        ),
        (
            "silu_and_mul_strided_bf16",
            &[
                ("x", "*bf16"),
                ("out", "*bf16"),
                ("row_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(M, 5, 1)",
            &[("N", 640u32), ("BLOCK_N", 128)][..],
            4u32,
        ),
        (
            "moe_reduce_shared_gate_strided_bf16",
            &[
                ("partial", "*bf16"),
                ("shared", "*bf16"),
                ("shared_gate", "*bf16"),
                ("out", "*bf16"),
                ("shared_gate_stride", "i32"),
                ("tokens", "i32"),
            ][..],
            "(M, 10, 1)",
            &[("H", 2560u32), ("TOPK", 10), ("BLOCK_H", 256)][..],
            4u32,
        ),
        (
            "split_ba_bf16",
            &[
                ("ba", "*bf16"),
                ("a", "*bf16"),
                ("b", "*bf16"),
                ("tokens", "i32"),
            ][..],
            "(cdiv(M, 4), 1, 1)",
            &[("BA_WIDTH", 96u32), ("HALF_WIDTH", 48)][..],
            4u32,
        ),
        (
            "split_hc_down_bf16",
            &[
                ("down", "*bf16"),
                ("lowrank", "*bf16"),
                ("injection", "*bf16"),
                ("tokens", "i32"),
            ][..],
            "(M, 1, 1)",
            &[
                ("DOWN_WIDTH", 336u32),
                ("LOWRANK_WIDTH", 320),
                ("INJECTION_WIDTH", 4),
            ][..],
            4u32,
        ),
    ];
    if include_align_chunk256 {
        entries.push((
            ALIGN_CHUNK256_KERNEL,
            ALIGN_ARGS,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 512u32),
                ("MAX_TOKENS", 256),
                ("MOE_BLOCK_SIZE", 8),
            ][..],
            8u32,
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, grid, constexprs, num_warps)) in entries.iter().enumerate() {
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
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": {num_warps}, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"router_top10.cubin\", \"sha256\": \"{digest}\"}}"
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
                "sm80-router-cuda-{label}-{}-{id}",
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
    fn load_accepts_fast_align_entries_and_validates_their_launch_config() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("fast_align");
        write_mock_pack(&pack.0);
        let path = pack.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let entries = manifest["kernels"].as_array_mut().unwrap();
        let chunk256 = entries
            .iter()
            .find(|entry| entry["name"] == ALIGN_CHUNK256_KERNEL)
            .unwrap()
            .clone();
        let variants = [
            (ALIGN_FAST_8_KERNEL, 8),
            (ALIGN_FAST_16_KERNEL, 16),
            (ALIGN_FAST_32_KERNEL, 32),
        ];
        for (name, block_size) in variants {
            let mut entry = chunk256.clone();
            entry["name"] = name.into();
            entry["entry_symbol"] = name.into();
            entry["num_warps"] = 32.into();
            entry["constexprs"]["MAX_TOKENS"] = 1024.into();
            entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
            entries.push(entry);
        }
        std::fs::write(&path, manifest.to_string()).unwrap();
        let backend = RouterCudaBackend::load(&ctx, &pack.0).unwrap();
        let stream = ctx.stream().unwrap();
        let buf = ctx.allocate::<i32>(1).unwrap();
        let args = [
            buf.as_arg(),
            buf.as_arg(),
            buf.as_arg(),
            buf.as_arg(),
            0i32.into(),
            0i32.into(),
            0i32.into(),
        ];

        mock::clear_launches();
        for (name, _) in variants {
            backend.launch(&stream, name, 0, &args).unwrap();
        }
        let launches = mock::launches();
        assert_eq!(launches.len(), variants.len());
        for (launch, (name, _)) in launches.iter().zip(variants) {
            assert_eq!(launch.name, name);
            assert_eq!(launch.grid, [1, 1, 1]);
            assert_eq!(launch.block, [1024, 1, 1]);
            assert_eq!(launch.shared_memory_bytes, 0);
        }

        manifest["kernels"][8]["num_warps"] = 8.into();
        std::fs::write(&path, manifest.to_string()).unwrap();
        let err = RouterCudaBackend::load(&ctx, &pack.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(ALIGN_FAST_32_KERNEL) && msg.contains("launch config")),
            "{err}"
        );
    }

    #[test]
    fn load_validates_sha256_missing_cubin_and_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Missing directory/manifest fails with Io error.
        let missing = TempDir::new("missing");
        let err = RouterCudaBackend::load(&ctx, &missing.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid pack loads and dispatches all 5 kernels.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = RouterCudaBackend::load(&ctx, &valid.0).unwrap();
        let stream = ctx.stream().unwrap();
        let logits = ctx.allocate::<u16>(5 * 1793).unwrap();
        let ids = ctx.allocate::<i32>(5 * 10).unwrap();
        let weights = ctx.allocate::<f32>(5 * 10).unwrap();
        mock::clear_launches();
        backend
            .launch_router_top10(&stream, logits.as_arg(), 1793, &ids, &weights, 5)
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].name, "router_top10_cuda");
        assert_eq!(launches[0].grid, [2, 1, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(
            launches[0].arguments,
            vec![logits.address(), ids.address(), weights.address(), 1793, 5,]
        );

        // Corrupt cubin fails with KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("router_top10.cubin"), b"corrupted bytes").unwrap();
        let err = RouterCudaBackend::load(&ctx, &corrupt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Missing cubin fails with Io.
        let no_cubin = TempDir::new("nocubin");
        write_mock_pack(&no_cubin.0);
        std::fs::remove_file(no_cubin.0.join("router_top10.cubin")).unwrap();
        let err = RouterCudaBackend::load(&ctx, &no_cubin.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Wrong ABI argument type fails with KernelArgumentMismatch.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace(
                "\"logits_stride\", \"type\": \"i32\"",
                "\"logits_stride\", \"type\": \"i64\"",
            ),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_abi.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(ref k) if k == "router_top10_cuda"),
            "{err}"
        );

        // Wrong grid fails with Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replace("\"grid\": \"(M, 5, 1)\"", "\"grid\": \"(M, 1, 1)\""),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_grid.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("silu_and_mul_strided_bf16") && msg.contains("grid")),
            "{err}"
        );

        // Wrong constexprs value fails with Manifest error.
        let bad_const = TempDir::new("badconst");
        write_mock_pack(&bad_const.0);
        let manifest = std::fs::read_to_string(bad_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_const.0.join("manifest.json"),
            manifest.replace("\"E\": 512", "\"E\": 256"),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &bad_const.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("router_top10_cuda") && msg.contains("constexprs")),
            "{err}"
        );

        // Missing constexprs fails with Manifest error.
        let missing_const = TempDir::new("missingconst");
        write_mock_pack(&missing_const.0);
        let manifest = std::fs::read_to_string(missing_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            missing_const.0.join("manifest.json"),
            manifest.replace("\"BA_WIDTH\": 96, \"HALF_WIDTH\": 48", "\"BA_WIDTH\": 96"),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &missing_const.0)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_ba_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Extra constexprs fails with Manifest error.
        let extra_const = TempDir::new("extraconst");
        write_mock_pack(&extra_const.0);
        let manifest = std::fs::read_to_string(extra_const.0.join("manifest.json")).unwrap();
        std::fs::write(
            extra_const.0.join("manifest.json"),
            manifest.replace(
                "\"INJECTION_WIDTH\": 4",
                "\"INJECTION_WIDTH\": 4, \"EXTRA\": 1",
            ),
        )
        .unwrap();
        let err = RouterCudaBackend::load(&ctx, &extra_const.0).err().unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("split_hc_down_bf16") && msg.contains("constexprs")),
            "{err}"
        );

        // Legacy 5-kernel pack without marlin_moe_align8_chunk256 still loads,
        // reports has_marlin_align_chunk256() == false, and errors cleanly if launched.
        let legacy = TempDir::new("legacy5");
        write_mock_pack_with_align(&legacy.0, false);
        let legacy_backend = RouterCudaBackend::load(&ctx, &legacy.0).unwrap();
        assert!(!legacy_backend.has_marlin_align_chunk256());

        // 6-kernel pack exposes marlin_moe_align8_chunk256 with 8 warps (256 threads).
        assert!(backend.has_marlin_align_chunk256());
        let sorted = ctx.allocate::<i32>(6_144).unwrap();
        let blocks = ctx.allocate::<i32>(768).unwrap();
        let total = ctx.allocate::<i32>(1).unwrap();
        mock::clear_launches();
        backend
            .launch_marlin_align_chunk256(
                &stream,
                &[
                    ids.as_arg(),
                    sorted.as_arg(),
                    blocks.as_arg(),
                    total.as_arg(),
                    160i32.into(),
                    5_184i32.into(),
                    648i32.into(),
                ],
            )
            .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].name, ALIGN_CHUNK256_KERNEL);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(
            launches[0].arguments,
            vec![
                ids.address(),
                sorted.address(),
                blocks.address(),
                total.address(),
                160,
                5_184,
                648,
            ]
        );
    }
}
