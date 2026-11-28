//! Raw SM80 CUDA Split-V parallel `lm_topk` + fused `lm_argmax` backend
//! (`--fast-draft-sampling`).
//!
//! Sources live in `kernels/topk_cuda/lm_topk_splitv.cu` and compile with
//! `tools/build_kernels.py --set topk_cuda`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig};
use crate::execution_package::sha256;

use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, HC_STREAMS, HIDDEN_SIZE, MAX_FLAT_ROWS, sample};

pub(crate) const SPLIT_KERNEL: &str = "lm_topk_split_cuda";
pub(crate) const MERGE_KERNEL: &str = "lm_topk_merge_cuda";
pub(crate) const CHAIN_LINK_KERNEL: &str = "mtp_chain_step_link_cuda";
pub(crate) const CHAIN_LINK_V2_KERNEL: &str = "mtp_chain_step_link_v2_cuda";

const REQUIRED_KERNEL_NAMES: [&str; 2] = [SPLIT_KERNEL, MERGE_KERNEL];
const MAX_SPLITS: usize = 64;

const SPLIT_ARGS: &[(&str, &str)] = &[
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("V", "i32"),
];

const MERGE_ARGS: &[(&str, &str)] = &[
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_logits_ptr", "*fp32"),
    ("out_ids_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
];

const CHAIN_LINK_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
];

const CHAIN_LINK_V2_ARGS: &[(&str, &str)] = &[
    ("topk_vals_ptr", "*fp32"),
    ("topk_ids_ptr", "*i32"),
    ("argmax_id_ptr", "*i32"),
    ("id_map_ptr", "*i32"),
    ("uniform_u_ptr", "*fp64"),
    ("sampling_params_ptr", "*fp32"),
    ("vocab_to_local_ptr", "*i32"),
    ("pre_normed_embed_ptr", "*bf16"),
    ("attn_input_out_ptr", "*bf16"),
    ("pending_injection_out_ptr", "*bf16"),
    ("qsa_positions_ptr", "*i32"),
    ("chain_tokens_out_ptr", "*i32"),
    ("chain_topk_vals_out_ptr", "*fp32"),
    ("chain_topk_ids_out_ptr", "*i32"),
    ("chain_argmax_out_ptr", "*i32"),
    ("step_idx", "i32"),
    ("src_row", "i32"),
    ("is_greedy", "i32"),
    ("mapped", "i32"),
    ("vocab_size", "i32"),
    ("vocab_len", "i32"),
    ("advance_step", "i32"),
    ("absorb_last_row_ptr", "*i32"),
    ("streams_a_ptr", "*bf16"),
];

pub(crate) struct TopkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    part_keys: DeviceBuffer<'ctx, u64>,
    part_nan: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> TopkCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "topk_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "topk_cuda kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        for name in REQUIRED_KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "topk_cuda kernel set is missing {name}"
                )));
            }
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

        let part_keys = ctx.allocate(MAX_FLAT_ROWS * MAX_SPLITS * sample::TOP_K_MAX)?;
        let part_nan = ctx.allocate(MAX_FLAT_ROWS * MAX_SPLITS)?;
        Ok(Self {
            specs,
            functions,
            part_keys,
            part_nan,
        })
    }

    /// Select the Split-V factor for a sampled head step, or `None` when
    /// Triton's single-CTA-per-row kernel is already GPU-saturated.
    ///
    /// At `tokens <= 16` (every `c1..c16` 1-row-per-request draft step and
    /// small-batch verify `c1..c3`), Split-V saturates all 74 SMs and fuses
    /// `lm_argmax`. Above 16 rows on the 248k target head (`c8` M=40, `c16`
    /// M=80), 64-split launches 2560–5120 CTAs and is slower than Triton.
    pub fn splits_for_step(tokens: u32, vocab_rows: usize) -> Option<u32> {
        if tokens == 0 || tokens > 16 || vocab_rows == 0 || vocab_rows > MAX_SPLITS * 4096 {
            return None;
        }
        Some(if vocab_rows <= 131_072 { 32 } else { 64 })
    }

    pub fn split_function(&self) -> &Function<'ctx> {
        &self.functions[SPLIT_KERNEL]
    }

    pub fn split_config(&self, tokens: u32, splits: u32) -> LaunchConfig {
        let spec = &self.specs[SPLIT_KERNEL];
        LaunchConfig::new(
            [splits, tokens, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn merge_function(&self) -> &Function<'ctx> {
        &self.functions[MERGE_KERNEL]
    }

    pub fn merge_config(&self, tokens: u32) -> LaunchConfig {
        let spec = &self.specs[MERGE_KERNEL];
        LaunchConfig::new(
            [tokens, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        )
    }

    pub fn part_keys_buffer(&self) -> &DeviceBuffer<'ctx, u64> {
        &self.part_keys
    }

    pub fn part_nan_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.part_nan
    }

    pub fn has_chain_link(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_KERNEL)
    }

    pub fn chain_link_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(CHAIN_LINK_KERNEL)
    }

    pub fn chain_link_config(&self) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_KERNEL)?;
        Some(LaunchConfig::new(
            [1, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }

    pub fn has_chain_link_v2(&self) -> bool {
        self.functions.contains_key(CHAIN_LINK_V2_KERNEL)
    }

    pub fn chain_link_v2_function(&self) -> Option<&Function<'ctx>> {
        self.functions.get(CHAIN_LINK_V2_KERNEL)
    }

    pub fn chain_link_v2_config(&self) -> Option<LaunchConfig> {
        let spec = self.specs.get(CHAIN_LINK_V2_KERNEL)?;
        Some(LaunchConfig::new(
            [1, 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        ))
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_warps): (&[(&str, &str)], u32) = match spec.name.as_str() {
        SPLIT_KERNEL => (SPLIT_ARGS, 8),
        MERGE_KERNEL => (MERGE_ARGS, 8),
        CHAIN_LINK_KERNEL => (CHAIN_LINK_ARGS, 4),
        CHAIN_LINK_V2_KERNEL => (CHAIN_LINK_V2_ARGS, 4),
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected topk_cuda kernel {other}"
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
            "{}: argument list does not match the topk_cuda ABI",
            spec.name
        )));
    }
    let get = |key: &str| -> Result<u32, ExecutorError> {
        spec.constexprs.get(key).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name))
        })
    };
    if spec.name == CHAIN_LINK_KERNEL || spec.name == CHAIN_LINK_V2_KERNEL {
        if get("TOPK")? != sample::TOP_K_MAX as u32
            || get("HIDDEN_SIZE")? != HIDDEN_SIZE as u32
            || get("HC_STREAMS")? != HC_STREAMS as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported topk_cuda chain-link geometry",
                spec.name
            )));
        }
    } else if get("TOPK")? != sample::TOP_K_MAX as u32 || get("MAX_SPLITS")? != MAX_SPLITS as u32 {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported topk_cuda geometry",
            spec.name
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v3(directory: &Path) {
    write_mock_pack_entries(directory, true, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_v1: bool, include_v2: bool) {
    let cubin = b"fake-topk-cuda-cubin";
    let hash: String = sha256(cubin)
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    std::fs::write(directory.join("lm_topk_splitv.cubin"), cubin).unwrap();
    let args_json = |items: &[(&str, &str)]| -> Vec<serde_json::Value> {
        items
            .iter()
            .map(|(name, kind)| serde_json::json!({ "name": name, "type": kind }))
            .collect()
    };
    let mut kernels = vec![
        serde_json::json!({
            "name": SPLIT_KERNEL,
            "entry_symbol": SPLIT_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(64, M, 1)",
            "constexprs": { "TOPK": sample::TOP_K_MAX, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(SPLIT_ARGS),
        }),
        serde_json::json!({
            "name": MERGE_KERNEL,
            "entry_symbol": MERGE_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "TOPK": sample::TOP_K_MAX, "MAX_SPLITS": MAX_SPLITS },
            "arguments": args_json(MERGE_ARGS),
        }),
    ];
    if include_v1 {
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_KERNEL,
            "entry_symbol": CHAIN_LINK_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_ARGS),
        }));
    }
    if include_v2 {
        kernels.push(serde_json::json!({
            "name": CHAIN_LINK_V2_KERNEL,
            "entry_symbol": CHAIN_LINK_V2_KERNEL,
            "cubin": "lm_topk_splitv.cubin",
            "sha256": hash,
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(1, 1, 1)",
            "constexprs": {
                "TOPK": sample::TOP_K_MAX,
                "HIDDEN_SIZE": HIDDEN_SIZE,
                "HC_STREAMS": HC_STREAMS,
            },
            "arguments": args_json(CHAIN_LINK_V2_ARGS),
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
                .join(format!("sm80-topk-cuda-test-{}-{id}", std::process::id()));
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
    fn loads_v4_and_legacy_v3_packs_and_rejects_bad_v2_abi() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let v4 = TempDir::new();
        write_mock_pack(&v4.0);
        let backend_v4 = TopkCudaBackend::load(&ctx, &v4.0).unwrap();
        assert!(backend_v4.has_chain_link());
        assert!(backend_v4.has_chain_link_v2());
        assert!(backend_v4.chain_link_v2_function().is_some());
        let cfg = backend_v4.chain_link_v2_config().unwrap();
        assert_eq!(cfg.grid, [1, 1, 1]);
        assert_eq!(cfg.block, [128, 1, 1]);
        assert_eq!(cfg.shared_memory_bytes, 0);

        let v3 = TempDir::new();
        write_mock_pack_v3(&v3.0);
        let backend_v3 = TopkCudaBackend::load(&ctx, &v3.0).unwrap();
        assert!(backend_v3.has_chain_link());
        assert!(!backend_v3.has_chain_link_v2());
        assert!(backend_v3.chain_link_v2_function().is_none());
        assert!(backend_v3.chain_link_v2_config().is_none());

        // Corrupt v2 argument list in manifest -> rejected cleanly.
        let bad = TempDir::new();
        write_mock_pack(&bad.0);
        let manifest_path = bad.0.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path)
            .unwrap()
            .replace("streams_a_ptr", "wrong_ptr");
        std::fs::write(&manifest_path, text).unwrap();
        assert!(matches!(
            TopkCudaBackend::load(&ctx, &bad.0),
            Err(ExecutorError::Manifest(msg)) if msg.contains(CHAIN_LINK_V2_KERNEL)
        ));
    }
}
