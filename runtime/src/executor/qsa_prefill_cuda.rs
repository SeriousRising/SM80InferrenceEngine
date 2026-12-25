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
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};

use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, QwenModelSpec, qsa};

pub(crate) const DIRECT_KERNEL: &str = "qsa_prefill_attn_direct_cuda";
pub(crate) const SPLIT_KERNEL: &str = "qsa_prefill_attn_split_cuda";
pub(crate) const MERGE_KERNEL: &str = "qsa_prefill_attn_merge_cuda";
pub(crate) const MERGE_ONE_HEAD_KERNEL: &str = "qsa_prefill_attn_merge_one_head_cuda";
pub(crate) const PREFILL_ATTN_TC_KERNEL: &str = "qsa_prefill_attn_tc_cuda";

pub(crate) const KERNEL_NAMES: [&str; 3] = [DIRECT_KERNEL, SPLIT_KERNEL, MERGE_KERNEL];

pub(crate) const BN: u32 = 32;
pub(crate) const CUDA_MAX_SPLITS: u32 = 32;

/// Minimum `step.max_position` for `--qsa-decode-cuda` dispatch.
///
/// Below `4096` (including all 4k / 16-slot short-context workloads), decode stays
/// on Triton (`qsa-decode-fast`) for zero regression; at `>= 4096` (`8k..262k`),
/// CUDA FlashAttention-2 decode split-K + reduce runs.
pub(crate) const DECODE_CUDA_MIN_POS: u32 = 4096;

/// Whether `--qsa-decode-cuda` dispatches CUDA decode attention at `max_position`.
pub(crate) const fn decode_cuda_active(enabled: bool, max_position: u32) -> bool {
    enabled && max_position >= DECODE_CUDA_MIN_POS
}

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

/// Optional split-K override for `--qsa-decode-cuda` (`--qsa-decode-cuda-splits`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QsaDecodeCudaSplits {
    /// Static wave-balanced power-of-two heuristic (`decode_splits` / `decode_splits_v2`).
    #[default]
    Auto,
    /// Fixed static split count (`1`, `2`, `4`, `8`, `16`, or `32`).
    Fixed(u32),
}

impl QsaDecodeCudaSplits {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "1" => Ok(Self::Fixed(1)),
            "2" => Ok(Self::Fixed(2)),
            "4" => Ok(Self::Fixed(4)),
            "8" => Ok(Self::Fixed(8)),
            "16" => Ok(Self::Fixed(16)),
            "32" => Ok(Self::Fixed(32)),
            _ => Err("--qsa-decode-cuda-splits must be auto, 1, 2, 4, 8, 16 or 32".to_owned()),
        }
    }

    pub(crate) fn validate(self) -> Result<(), ExecutorError> {
        match self {
            Self::Auto | Self::Fixed(1 | 2 | 4 | 8 | 16 | 32) => Ok(()),
            Self::Fixed(_) => Err(ExecutorError::Manifest(
                "--qsa-decode-cuda-splits must be auto, 1, 2, 4, 8, 16 or 32".to_owned(),
            )),
        }
    }

    pub fn resolve(self, tokens: u32, sm_count: u32) -> u32 {
        self.resolve_with_v2(tokens, sm_count, false, CUDA_MAX_SPLITS)
    }

    pub fn resolve_with_v2(self, tokens: u32, sm_count: u32, v2: bool, max_splits: u32) -> u32 {
        let max_s = max_splits.clamp(1, CUDA_MAX_SPLITS);
        match self {
            Self::Auto if v2 => decode_splits_v2(tokens, sm_count, max_s),
            Self::Auto => decode_splits(tokens, sm_count).min(max_s),
            Self::Fixed(splits) => splits.clamp(1, max_s),
        }
    }
}

/// Caps a `--qsa-decode-cuda` split-K factor so `tokens * splits <= partial_slots`
/// and `splits <= max_splits` (pack `MAX_SPLITS`, `16` legacy or `32` Wave D3).
///
/// Under `--qwen-slim-scratch` with extended decode (`16 slots * 8 tokens = 128`
/// rows and `partial_slots = 1280`), `--qsa-decode-cuda-splits 16` would otherwise
/// launch `128 * 16 = 2048 > 1280` partial slots and write OOB into `partial_out`
/// and `partial_lse`. Both `qsa_prefill_attn_split_cuda` and
/// `qsa_prefill_attn_merge_cuda` accept any integer split count in `1..=max_splits`.
pub(crate) fn capped_decode_cuda_splits(
    raw_splits: u32,
    tokens: u32,
    partial_slots: usize,
    max_splits: u32,
) -> u32 {
    let max_s = max_splits.clamp(1, CUDA_MAX_SPLITS);
    let cap = (partial_slots / (tokens.max(1) as usize)).clamp(1, max_s as usize) as u32;
    raw_splits.clamp(1, max_s).min(cap)
}

/// Wave D3 (`--qsa-decode-splits-v2`): balanced split-K heuristic for deep-context
/// QSA decode, scaling dynamically with `sm_count`:
/// - `sm_count <= 80` (70/74-SM CMP 170HX, 80-SM RTX 3080 Ti): `M=1 -> 32`, `M=2..=8 -> 16`
/// - `sm_count > 80` (108/122/126-SM A100s): targets `>= 2 * sm_count` CTAs across `M=1..=8`
///   (`M=1..=4 -> 32` [64..256 CTAs], `M=5..=8 -> 16` [160..256 CTAs]), avoiding 51% GPU underfill at M=2..3
/// - `tokens > 8` -> identical to [`decode_splits`]
///
/// Clamped to `1..=max_splits` so legacy `MAX_SPLITS = 16` packs cleanly clamp at `16`.
pub fn decode_splits_v2(tokens: u32, sm_count: u32, max_splits: u32) -> u32 {
    let tokens = tokens.max(1);
    let sm_count = sm_count.max(1);
    let max_s = max_splits.clamp(1, CUDA_MAX_SPLITS);
    let raw = if sm_count <= 80 {
        match tokens {
            1 => 32,
            2..=8 => 16,
            _ => decode_splits(tokens, sm_count),
        }
    } else {
        match tokens {
            1..=4 => 32,
            5..=8 => 16,
            _ => decode_splits(tokens, sm_count),
        }
    };
    raw.clamp(1, max_s)
}

/// Static, CUDA-graph-safe split-K factor for QSA decode attention (`--qsa-decode-cuda`).
///
/// Unlike [`prefill_splits`], decode steps are captured into CUDA graphs keyed by
/// fixed batch shape rather than dynamic `max_position`. This function therefore
/// depends ONLY on `tokens`, `sm_count`, and static `qsa::MAX_SPLITS` (16) — never
/// on `max_position`.
///
/// Power-of-two splits (`16, 8, 4, 2`) divide the 64-tile (2048-token) QSA budget
/// Empirically tuned on VM131 GA100 (74 SMs, `p19_microbench.json` & `layer0-run`):
/// - `M <= 40` -> `8` (`1.72x`–`1.79x` at M=1/5 with lower merge cost in CUDA graphs:
///   `8.607` vs `8.642 ms` on `r1t5-graph`; `1.09x` at M=20; `1.26x` at M=40 `116.6` vs `147.1 us`)
/// - `M > 40`  -> `4`
pub fn decode_splits(tokens: u32, sm_count: u32) -> u32 {
    let tokens = tokens.max(1);
    let sm_count = sm_count.max(1);
    let raw = if sm_count == 74 {
        match tokens {
            1..=40 => 8,
            _ => 4,
        }
    } else {
        let base = tokens.saturating_mul(qsa::KV_HEADS as u32).max(1);
        let target_ctas = sm_count.saturating_mul(4);
        let ratio = target_ctas.div_ceil(base);
        if ratio >= 16 {
            16
        } else if ratio >= 8 {
            8
        } else if ratio >= 4 {
            4
        } else if ratio >= 2 {
            2
        } else {
            1
        }
    };
    raw.clamp(1, qsa::MAX_SPLITS)
}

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
    max_splits: u32,
}

impl<'ctx> QsaPrefillCudaBackend<'ctx> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        Self::load_with_spec(ctx, directory, QwenModelSpec::QWEN38_FLASH_NEXT)
    }

    pub fn load_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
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
                "qsa_prefill_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            if matches!(
                spec.name.as_str(),
                MERGE_ONE_HEAD_KERNEL | PREFILL_ATTN_TC_KERNEL
            ) {
                continue;
            }
            validate_abi(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        for name in KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "qsa_prefill_cuda kernel set is missing {name}"
                )));
            }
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

        let sm_count = ctx.multi_processor_count()?.max(1) as u32;
        let max_splits = specs[MERGE_KERNEL]
            .constexprs
            .get("MAX_SPLITS")
            .copied()
            .unwrap_or(qsa::MAX_SPLITS);
        Ok(Self {
            specs,
            functions,
            sm_count,
            max_splits,
        })
    }

    pub fn max_splits(&self) -> u32 {
        self.max_splits
    }

    pub fn prefill_splits(&self, tokens: u32, max_position: u32) -> u32 {
        prefill_splits(tokens, max_position, self.sm_count)
    }

    pub fn decode_splits_with_v2(&self, tokens: u32, mode: QsaDecodeCudaSplits, v2: bool) -> u32 {
        mode.resolve_with_v2(tokens, self.sm_count, v2, self.max_splits)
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

fn validate_abi(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let heads = model.qsa_num_heads as u32;
    let kv_heads = model.qsa_kv_heads as u32;
    let head_dim = model.qsa_head_dim as u32;
    let qkv_stride = model.qsa_qkv_index_rows() as u32;
    let merge_grid = format!("(M, {}, 1)", model.qsa_merge_grid_y());
    let (expected_args, expected_grid_str, expected_consts): (
        &[(&str, &str)],
        &str,
        Vec<(&str, u32)>,
    ) = match spec.name.as_str() {
        DIRECT_KERNEL => (
            ATTN_ARGS,
            "(M, 2, 1)",
            vec![
                ("HEADS", heads),
                ("KV_HEADS", kv_heads),
                ("D", head_dim),
                ("BN", BN),
                ("PAGE", qsa::PAGE as u32),
                ("SEL_STRIDE", qsa::SELECTION_STRIDE as u32),
                ("QKV_STRIDE", qkv_stride),
            ],
        ),
        SPLIT_KERNEL => (
            ATTN_ARGS,
            "(M, N, 2)",
            vec![
                ("HEADS", heads),
                ("KV_HEADS", kv_heads),
                ("D", head_dim),
                ("BN", BN),
                ("PAGE", qsa::PAGE as u32),
                ("SEL_STRIDE", qsa::SELECTION_STRIDE as u32),
                ("QKV_STRIDE", qkv_stride),
            ],
        ),
        MERGE_KERNEL => (
            MERGE_ARGS,
            &merge_grid,
            vec![
                ("HEADS", heads),
                ("D", head_dim),
                ("QKV_STRIDE", qkv_stride),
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
    let mut expected_constexprs: BTreeMap<String, u32> = expected_consts
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect();
    if spec.name == MERGE_KERNEL
        && matches!(
            spec.constexprs.get("MAX_SPLITS").copied(),
            Some(v) if v == qsa::MAX_SPLITS || v == CUDA_MAX_SPLITS
        )
    {
        expected_constexprs.insert("MAX_SPLITS".to_owned(), spec.constexprs["MAX_SPLITS"]);
    }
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
    write_mock_pack_inner(directory, CUDA_MAX_SPLITS, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy_16(directory: &Path) {
    write_mock_pack_inner(directory, qsa::MAX_SPLITS, false);
}

#[cfg(test)]
fn write_mock_pack_inner(directory: &Path, max_splits: u32, include_tc: bool) {
    use super::cuda_pack_test::{edit_manifest, entry, write_pack};
    use serde_json::json;

    let attention = json!({
        "HEADS": qsa::NUM_HEADS, "KV_HEADS": qsa::KV_HEADS, "D": qsa::HEAD_DIM,
        "BN": BN, "PAGE": qsa::PAGE, "SEL_STRIDE": qsa::SELECTION_STRIDE,
        "QKV_STRIDE": qsa::QKV_INDEX_ROWS,
    });
    let merge = json!({
        "HEADS": qsa::NUM_HEADS, "D": qsa::HEAD_DIM, "QKV_STRIDE": qsa::QKV_INDEX_ROWS,
        "MAX_SPLITS": max_splits,
    });
    let mut entries = vec![
        entry(DIRECT_KERNEL, ATTN_ARGS, "(M, 2, 1)", 4, attention.clone()),
        entry(SPLIT_KERNEL, ATTN_ARGS, "(M, N, 2)", 4, attention),
        entry(MERGE_KERNEL, MERGE_ARGS, "(M, 6, 1)", 4, merge.clone()),
    ];
    if max_splits == CUDA_MAX_SPLITS {
        entries.push(entry(
            MERGE_ONE_HEAD_KERNEL,
            MERGE_ARGS,
            "(M, 24, 1)",
            1,
            merge,
        ));
    }
    write_pack(directory, "qsa_prefill_attn.cubin", entries);
    if include_tc {
        // The retired entry's cubin is deliberately absent.
        let mut retired = entry(
            PREFILL_ATTN_TC_KERNEL,
            &[],
            "(cdiv(M, 4), 2, 1)",
            6,
            json!({}),
        );
        retired["cubin"] = json!("retired-qsa-prefill.cubin");
        retired["sha256"] = json!("0".repeat(64));
        edit_manifest(directory, |manifest| {
            manifest["kernels"].as_array_mut().unwrap().push(retired);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::{TempDir, argument, edit_manifest, kernel};
    use serde_json::json;

    #[test]
    fn decode_cuda_threshold_gates_below_4096() {
        assert_eq!(DECODE_CUDA_MIN_POS, 4096);
        assert!(!decode_cuda_active(false, 0));
        assert!(!decode_cuda_active(false, 4095));
        assert!(!decode_cuda_active(false, 4096));
        assert!(!decode_cuda_active(false, 262_143));
        assert!(!decode_cuda_active(true, 0));
        assert!(!decode_cuda_active(true, 2047));
        assert!(!decode_cuda_active(true, 4095));
        assert!(decode_cuda_active(true, 4096));
        assert!(decode_cuda_active(true, 8192));
        assert!(decode_cuda_active(true, 262_143));
    }

    #[test]
    fn decode_splits_is_static_wave_balanced_and_bounded() {
        // Pure function of (tokens, sm_count), bounded by qsa::MAX_SPLITS = 16.
        assert_eq!(decode_splits(1, 74), 8);
        assert_eq!(decode_splits(5, 74), 8);
        assert_eq!(decode_splits(16, 74), 8);
        assert_eq!(decode_splits(20, 74), 8);
        assert_eq!(decode_splits(40, 74), 8);
        assert_eq!(decode_splits(41, 74), 4);
        assert_eq!(decode_splits(80, 74), 4);
        for m in 1..=80 {
            let s = decode_splits(m, 74);
            assert!((1..=qsa::MAX_SPLITS).contains(&s), "m={m} splits={s}");
            assert!(s.is_power_of_two(), "m={m} splits={s}");
        }
        // Other SM counts scale cleanly and remain bounded in 1..=16.
        assert_eq!(decode_splits(1, 108), 16);
        assert_eq!(decode_splits(40, 108), 4);
        assert_eq!(decode_splits(80, 16), 1);
    }

    #[test]
    fn decode_splits_override_parses_resolves_and_rejects_invalid() {
        assert_eq!(QsaDecodeCudaSplits::default(), QsaDecodeCudaSplits::Auto);
        assert_eq!(
            QsaDecodeCudaSplits::parse("auto").unwrap(),
            QsaDecodeCudaSplits::Auto
        );
        for (raw, expected) in [
            ("1", 1),
            ("2", 2),
            ("4", 4),
            ("8", 8),
            ("16", 16),
            ("32", 32),
        ] {
            let parsed = QsaDecodeCudaSplits::parse(raw).unwrap();
            assert_eq!(parsed, QsaDecodeCudaSplits::Fixed(expected));
            assert!(parsed.validate().is_ok());
            assert_eq!(parsed.resolve(40, 74), expected);
            assert_eq!(parsed.resolve(5, 74), expected);
        }
        assert_eq!(QsaDecodeCudaSplits::Auto.resolve(5, 74), 8);
        assert_eq!(QsaDecodeCudaSplits::Auto.resolve(40, 74), 8);
        assert_eq!(QsaDecodeCudaSplits::Auto.resolve(80, 74), 4);
        // Wave D3: v2 balanced decode splits (M=1 -> 32, M=2..=8 -> 16, M>8 -> v1) and legacy clamp.
        assert_eq!(decode_splits_v2(1, 74, CUDA_MAX_SPLITS), 32);
        assert_eq!(decode_splits_v2(1, 74, qsa::MAX_SPLITS), 16);
        for m in 2..=8 {
            assert_eq!(decode_splits_v2(m, 74, CUDA_MAX_SPLITS), 16, "m={m}");
            assert_eq!(decode_splits_v2(m, 74, qsa::MAX_SPLITS), 16, "m={m}");
        }
        assert_eq!(decode_splits_v2(9, 74, CUDA_MAX_SPLITS), 8);
        assert_eq!(decode_splits_v2(40, 74, CUDA_MAX_SPLITS), 8);
        assert_eq!(decode_splits_v2(41, 74, CUDA_MAX_SPLITS), 4);
        assert_eq!(decode_splits_v2(80, 74, CUDA_MAX_SPLITS), 4);
        for bad in ["", "0", "3", "5", "6", "12", "64", "default"] {
            assert!(QsaDecodeCudaSplits::parse(bad).is_err(), "bad={bad}");
        }
        assert!(QsaDecodeCudaSplits::Fixed(0).validate().is_err());
        assert!(QsaDecodeCudaSplits::Fixed(3).validate().is_err());
        assert!(QsaDecodeCudaSplits::Fixed(64).validate().is_err());
    }

    #[test]
    fn capped_decode_cuda_splits_respects_partial_slots_budget() {
        // Slim scratch with 16 slots x 8 tokens = 128 rows has partial_slots = 1280.
        assert_eq!(
            capped_decode_cuda_splits(16, 128, 1280, CUDA_MAX_SPLITS),
            10
        );
        assert_eq!(capped_decode_cuda_splits(8, 128, 1280, CUDA_MAX_SPLITS), 8);
        assert_eq!(capped_decode_cuda_splits(4, 128, 1280, CUDA_MAX_SPLITS), 4);
        assert_eq!(capped_decode_cuda_splits(16, 80, 1280, CUDA_MAX_SPLITS), 16);
        assert_eq!(capped_decode_cuda_splits(32, 1, 1280, CUDA_MAX_SPLITS), 32);
        assert_eq!(capped_decode_cuda_splits(32, 1, 1280, qsa::MAX_SPLITS), 16);
        assert_eq!(capped_decode_cuda_splits(32, 1, 20, CUDA_MAX_SPLITS), 20);
        assert_eq!(capped_decode_cuda_splits(16, 7, 1280, CUDA_MAX_SPLITS), 16);
        assert_eq!(capped_decode_cuda_splits(16, 640, 1280, CUDA_MAX_SPLITS), 2);
        assert_eq!(
            capped_decode_cuda_splits(16, 1280, 1280, CUDA_MAX_SPLITS),
            1
        );
        assert_eq!(
            capped_decode_cuda_splits(16, 2000, 1280, CUDA_MAX_SPLITS),
            1
        );
        // Zero tokens clamps denominator to 1 safely.
        assert_eq!(capped_decode_cuda_splits(32, 0, 1280, CUDA_MAX_SPLITS), 32);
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

        // Valid pack loads with MAX_SPLITS=32 and dispatches direct, split, and merge kernels.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = QsaPrefillCudaBackend::load(&ctx, &valid.0).unwrap();
        assert_eq!(backend.max_splits(), CUDA_MAX_SPLITS);
        assert_eq!(
            backend.decode_splits_with_v2(1, QsaDecodeCudaSplits::Auto, true),
            32
        );
        assert_eq!(
            backend.decode_splits_with_v2(7, QsaDecodeCudaSplits::Auto, true),
            16
        );

        // Legacy MAX_SPLITS=16 pack loads cleanly and clamps v2 M=1 to 16.
        let legacy16 = TempDir::new("legacy16");
        write_mock_pack_legacy_16(&legacy16.0);
        let legacy_backend = QsaPrefillCudaBackend::load(&ctx, &legacy16.0).unwrap();
        assert_eq!(legacy_backend.max_splits(), qsa::MAX_SPLITS);
        assert_eq!(
            legacy_backend.decode_splits_with_v2(1, QsaDecodeCudaSplits::Auto, true),
            16
        );
        assert_eq!(
            legacy_backend.decode_splits_with_v2(1, QsaDecodeCudaSplits::Fixed(32), false),
            16
        );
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

        let invalid: [(fn(&mut serde_json::Value), &str); 4] = [
            (
                |manifest| manifest["format"] = json!("sm80-triton-kernels/v1"),
                "",
            ),
            (
                |manifest| {
                    argument(kernel(manifest, DIRECT_KERNEL), "direct_pages")["type"] = json!("i64")
                },
                "ABI",
            ),
            (
                |manifest| kernel(manifest, SPLIT_KERNEL)["grid"] = json!("(M, 2, N)"),
                "grid",
            ),
            (
                |manifest| kernel(manifest, DIRECT_KERNEL)["constexprs"]["BN"] = json!(64),
                "constexprs",
            ),
        ];
        for (mutate, failure) in invalid {
            let pack = TempDir::new("invalid");
            write_mock_pack(&pack.0);
            edit_manifest(&pack.0, mutate);
            let error = QsaPrefillCudaBackend::load(&ctx, &pack.0).err().unwrap();
            match failure {
                "ABI" => assert!(
                    matches!(&error, ExecutorError::KernelArgumentMismatch(_)),
                    "{error}"
                ),
                _ => assert!(
                    matches!(&error, ExecutorError::Manifest(msg) if msg.contains(failure)),
                    "{error}"
                ),
            }
        }
    }

    #[test]
    fn legacy_optional_entries_are_ignored() {
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let legacy = TempDir::new("legacy-optional");
        write_mock_pack(&legacy.0);
        let backend = QsaPrefillCudaBackend::load(&ctx, &legacy.0).unwrap();
        assert_eq!(backend.specs.len(), KERNEL_NAMES.len());
        assert!(
            KERNEL_NAMES
                .iter()
                .all(|name| backend.functions.contains_key(*name))
        );
    }

    #[test]
    fn qsa_decode_and_select_splits_scale_across_70_to_126_sms() {
        for sms in [70, 74, 80] {
            assert_eq!(decode_splits_v2(1, sms, CUDA_MAX_SPLITS), 32);
            assert_eq!(decode_splits_v2(2, sms, CUDA_MAX_SPLITS), 16);
            assert_eq!(decode_splits_v2(4, sms, CUDA_MAX_SPLITS), 16);
            assert_eq!(super::super::qsa_cuda::split_count_for_sms(1, sms), 32);
            assert_eq!(super::super::qsa::stable_splits_for_sms(16, sms), 1);
        }
        for sms in [108, 122, 126] {
            assert_eq!(decode_splits_v2(1, sms, CUDA_MAX_SPLITS), 32);
            assert_eq!(decode_splits_v2(2, sms, CUDA_MAX_SPLITS), 32);
            assert_eq!(decode_splits_v2(4, sms, CUDA_MAX_SPLITS), 32);
            assert_eq!(decode_splits_v2(5, sms, CUDA_MAX_SPLITS), 16);
            assert_eq!(super::super::qsa_cuda::split_count_for_sms(1, sms), 64);
            assert_eq!(super::super::qsa_cuda::split_count_for_sms(2, sms), sms / 2);
            // At tokens=16 (32 programs < 108..126 SMs), stable_splits stays > 1 instead of 25% underfill.
            assert!(super::super::qsa::stable_splits_for_sms(16, sms) >= 7);
            assert!(super::super::qsa::default_splits_for_sms(16, 8192, sms) >= 7);
        }
    }
}
