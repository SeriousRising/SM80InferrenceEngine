//! Dense Marlin W8A16 backend (Unit ZZ): vLLM's gptq_marlin kernel
//! instantiated for BF16 activations and uint8b128 weights with
//! per-output-channel scales. The port pattern follows
//! Unit OO's Marlin MoE backend ([`super::marlin`]); the CUDA sources
//! live in `kernels/marlin_dense` and build with
//! `tools/build_kernels.py --set marlin_dense`.
//!
//! The executor's W8A16 weights are signed int8, row-major `[N, K]`,
//! symmetric per row (values in [-127, 127]) with one FP32 scale per
//! row. At load each covered tensor is repacked on the GPU into
//! Marlin's layout (byte + 128 bias, Marlin tile repack, BF16 scales
//! permuted by upstream's `scale_perm_single`) and stored under a
//! `.marlin` suffix. The originals stay resident for the W8A16 tuner,
//! so the backend costs one extra copy of each repacked weight (see
//! [`repacked_bytes`]).
//!
//! The executor launches one call per [`split_m`] row block with offset
//! input/output pointers. [`MarlinDenseTiles::Narrow`] (the default,
//! Unit EEE) keeps every call at M <= 16, the m8/m16 tiles Unit ZZ
//! validated on device, so each 16 rows re-read the whole weight.
//! [`MarlinDenseTiles::Wide`] (Unit SSS) is upstream `marlin_mm`'s own
//! split: whole 64-row slots go into one call that the kernel's
//! `parallel` M-tiling runs as 64-row tiles (thread_m_blocks 4), and a
//! remainder below 64 rows is one call on the m32/m48/m64 tile
//! (thread_m_blocks 2..4) with upstream's large-batch thread configs.

use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};

use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, TensorBuffer};

/// Largest M of one narrow-tile (m8/m16) call.
pub(crate) const MAX_M: u32 = 16;
/// Rows of the widest tile (thread_m_blocks 4), and of one `parallel`
/// slot of a wide call above it.
pub(crate) const WIDE_M: u32 = 64;

/// Which M tiles serve the dense Marlin GEMM (`--marlin-dense-tiles`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MarlinDenseTiles {
    /// Calls of at most 16 rows (Unit EEE): M = 80 is five calls.
    #[default]
    Narrow,
    /// Upstream `marlin_mm`'s split onto 32/48/64-row tiles (Unit SSS):
    /// M = 40 is one call, M = 80 is 64 + 16.
    Wide,
}

impl MarlinDenseTiles {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "narrow" => Ok(Self::Narrow),
            "wide" => Ok(Self::Wide),
            _ => Err("--marlin-dense-tiles must be narrow or wide".to_owned()),
        }
    }
}

/// Calls covering `prob_m` rows in order: `(row_offset, rows)` pairs.
/// Narrow: blocks of at most [`MAX_M`] (27 -> 16 + 11). Wide: upstream
/// `marlin_mm` — `rest / 64` whole slots (capped at its `max_par`) as one
/// call, else the whole remainder below 64 (80 -> 64 + 16, 128 -> 128).
pub(crate) fn split_m(prob_m: u32, prob_n: u32, tiles: MarlinDenseTiles) -> Vec<(u32, u32)> {
    split_m_with_tile(prob_m, prob_n, tiles, WIDE_M)
}

fn split_m_with_tile(
    prob_m: u32,
    prob_n: u32,
    tiles: MarlinDenseTiles,
    wide_tile: u32,
) -> Vec<(u32, u32)> {
    let max_par = if prob_n <= 4096 { 16 * 8 } else { 16 };
    let mut blocks = Vec::new();
    let mut offset = 0;
    while offset < prob_m {
        let rest = prob_m - offset;
        let rows = match tiles {
            MarlinDenseTiles::Narrow => MAX_M.min(rest),
            MarlinDenseTiles::Wide => match (rest / wide_tile).min(max_par) {
                0 => rest,
                slots => slots * wide_tile,
            },
        };
        blocks.push((offset, rows));
        offset += rows;
    }
    blocks
}
/// Suffix of the repacked tensor names; the bare package names keep
/// the Triton-layout originals.
pub(crate) const REPACKED_SUFFIX: &str = ".marlin";
const STAGES: u32 = 4;
const FAST_DECODE_STAGES: u32 = 3;
/// Dynamic shared memory of the repack kernel: `repack_stages` stages
/// of a 16x64 tile of packed words (8 * 4 * 16 int4).
const REPACK_SHARED_BYTES: u32 = 8192;

/// Upstream's priority order within each tile: small-batch thread
/// configs at thread_m_blocks 1, large-batch configs above.
pub(crate) const GEMM_NAMES: [&str; 15] = [
    "marlin_dense_u8_m8_k128_n128_t256",
    "marlin_dense_u8_m8_k64_n128_t128",
    "marlin_dense_u8_m8_k128_n64_t128",
    "marlin_dense_u8_m16_k128_n128_t256",
    "marlin_dense_u8_m16_k64_n128_t128",
    "marlin_dense_u8_m16_k128_n64_t128",
    "marlin_dense_u8_m32_k64_n256_t256",
    "marlin_dense_u8_m32_k64_n128_t128",
    "marlin_dense_u8_m32_k128_n64_t128",
    "marlin_dense_u8_m48_k64_n256_t256",
    "marlin_dense_u8_m48_k64_n128_t128",
    "marlin_dense_u8_m48_k128_n64_t128",
    "marlin_dense_u8_m64_k64_n256_t256",
    "marlin_dense_u8_m64_k64_n128_t128",
    "marlin_dense_u8_m64_k128_n64_t128",
];
/// Wave Q18: 3-stage SM80 `m8` high-occupancy decode tiles (multi-CTA/SM).
pub(crate) const FAST_DECODE_GEMM_NAMES: [&str; 4] = [
    "marlin_dense_u8_m8_k64_n128_t128_s3",
    "marlin_dense_u8_m8_k64_n64_t128_s3",
    "marlin_dense_u8_m8_k64_n256_t128_s3",
    "marlin_dense_u8_m8_k128_n64_t128_s3",
];
/// Wave D5: 3-stage SM80 zero-lock `N=32` narrow-N decode/absorb tiles (80 tiles for N=2560).
pub(crate) const N32_DECODE_GEMM_NAMES: [&str; 3] = [
    "marlin_dense_u8_m8_k128_n32_t128_s3",
    "marlin_dense_u8_m16_k128_n32_t128_s3",
    "marlin_dense_u8_m32_k128_n32_t128_s3",
];
/// Wave D8: 3-stage SM80 coalesced `N=64` parallel self-cleaning `Split-K=4` `m8` decode tile
/// (`(N / 64) * 4 = 160` CTAs for `N=2560`, zero spin-waiting, bit-exact fixed reduction order).
pub(crate) const SK4_DECODE_GEMM_NAME: &str = "marlin_dense_u8_m8_k128_n64_t128_s3_sk4";
const SK4_SPLIT_K: u32 = 4;
/// Wave P1b: 3-stage SM80 `M=9..64` multi-CTA `k64_n128_t128_s3` batch-decode tiles
/// (2-4 CTAs/SM, zero-lock `grid = N / 128` for `qsa_qkv_idx` 109 and `in_proj_qkvz` 128).
#[cfg(test)]
pub(crate) const BATCH_DECODE_S3_GEMM_NAMES: [&str; 4] = [
    "marlin_dense_u8_m16_k64_n128_t128_s3",
    "marlin_dense_u8_m32_k64_n128_t128_s3",
    "marlin_dense_u8_m48_k64_n128_t128_s3",
    "marlin_dense_u8_m64_k64_n128_t128_s3",
];
/// Wave P1b: 3-stage SM80 `M=9..64` coalesced `N=64` parallel self-cleaning `Split-K=4`
/// batch-decode tiles (`(N / 64) * 4 = 160` CTAs for `N=2560`, `<= 74,112 B` smem -> 2-4 CTAs/SM).
pub(crate) const BATCH_DECODE_SK4_GEMM_NAMES: [&str; 4] = [
    "marlin_dense_u8_m16_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m32_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m48_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m64_k128_n64_t128_s3_sk4",
];
/// The six P1 kernels precede the optional V4B m64 pair.
pub(crate) const BATCH_DECODE_GEMM_NAMES: [&str; 8] = [
    "marlin_dense_u8_m16_k64_n128_t128_s3",
    "marlin_dense_u8_m32_k64_n128_t128_s3",
    "marlin_dense_u8_m48_k64_n128_t128_s3",
    "marlin_dense_u8_m16_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m32_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m48_k128_n64_t128_s3_sk4",
    "marlin_dense_u8_m64_k64_n128_t128_s3",
    "marlin_dense_u8_m64_k128_n64_t128_s3_sk4",
];
/// Wave P1a: Minimum `M` for `--marlin-dense-dequant-cublas` (prefill dequant + cuBLASLt).
pub(crate) const DEQUANT_CUBLAS_MIN_M: u32 = 512;
/// Wave P1a: Maximum reusable BF16 scratch elements (`16384 * 2560 = 41,943,040` elems = `80 MiB`),
/// covering `in_proj_qkvz`, `qsa_qkv_idx`, `gdn_out`, `qsa_out`, `ple`, `shared`, and `mtp.fc_*`
/// and a bounded column panel for a replaced W4A16 target head.
pub(crate) const DEQUANT_CUBLAS_MAX_ELEMS: usize = 16_384 * 2_560;
/// Wave V4A (`--prefill-w8a8-int8-tc`): Minimum `M` for opt-in lossy W8A8 INT8 Tensor Core prefill.
pub(crate) const PREFILL_W8A8_MIN_M: u32 = 512;
/// Wave V4A: Minimum `N` for W8A8 INT8 TC prefill. Live CMP 170HX profiling proved `N = 12288`
/// (`in_proj_qkvz`, `-5.6%..-11.8%`) and `N = 10240` (`qsa_qkv_idx`, `-5.2%..-11.3%`) win cleanly,
/// whereas `N = 3072` (`gdn_out`/`qsa_out`) is `+20.7%` slower than BF16 dequant+cuBLASLt.
pub(crate) const PREFILL_W8A8_MIN_N: u32 = 8_192;
/// Wave V4A: M-tile height for W8A8 INT8 TC prefill (`M = 3072` -> 6 clean `512 x N x K` tiles).
pub(crate) const PREFILL_W8A8_M_TILE: usize = 512;
/// Wave V4A: Max `K` covered by a full 512-row `Xq` tile (`512 * 6144 = 3 MiB`).
pub(crate) const PREFILL_W8A8_MAX_K: usize = 6_144;
/// Wave V4A: Max `N` covered by `acc_i32` (`512 * 16384 * 4 = 32 MiB`) and `sw` (`16384 * 4 = 64 KiB`).
pub(crate) const PREFILL_W8A8_MAX_N: usize = 16_384;
/// Wave V4A: Max weight elements unpacked into `wq_s8` (`16384 * 2560 = 40 MiB`), excluding
/// `lm_head` and `draft_head`.
pub(crate) const PREFILL_W8A8_MAX_WEIGHT_ELEMS: usize = 16_384 * 2_560;
/// Dedicated secondary FP32 reduce buffer (`96 * 1024` floats = `384 KiB`) allocated ONLY when
/// `--mtp-fc-overlap` is active on the MTP drafter so concurrent `mtp.fc_embedding` (`self.stream`)
/// and `mtp.fc_hidden` (`aux.stream`) never race on `c_tmp`/`locks`.
const AUX_C_TMP_ELEMENTS: usize = 96 * 1024;
/// All `m8` kernel names selectable via `--marlin-dense-decode-config`.
pub(crate) const DECODE_CONFIG_NAMES: [&str; 9] = [
    "marlin_dense_u8_m8_k64_n128_t128_s3",
    "marlin_dense_u8_m8_k64_n64_t128_s3",
    "marlin_dense_u8_m8_k64_n256_t128_s3",
    "marlin_dense_u8_m8_k128_n64_t128_s3",
    "marlin_dense_u8_m8_k128_n32_t128_s3",
    SK4_DECODE_GEMM_NAME,
    "marlin_dense_u8_m8_k128_n128_t256",
    "marlin_dense_u8_m8_k64_n128_t128",
    "marlin_dense_u8_m8_k128_n64_t128",
];
pub(super) const QUANTIZE_U4: &str = "marlin_dense_quantize_pack_bf16_u4_g128";
pub(super) const GATHER_U4: &str = "marlin_dense_quantize_pack_gather_bf16_u4_g128";
pub(super) const REPACK_U4: &str = "marlin_dense_repack_u4";
pub(super) const DEQUANT_U4: &str = "marlin_dense_dequant_u4_g128_bf16_cuda";
const U4_PREPROCESS: [&str; 4] = [QUANTIZE_U4, GATHER_U4, REPACK_U4, DEQUANT_U4];

// (entry, M tile, K tile, N tile, threads, stages)
pub(super) const U4_GEMMS: [(&str, u32, u32, u32, u32, u32); 6] = [
    (
        "marlin_dense_u4_g128_m8_k64_n128_t128_s3",
        8,
        64,
        128,
        128,
        3,
    ),
    (
        "marlin_dense_u4_g128_m8_k128_n64_t128_s3",
        8,
        128,
        64,
        128,
        3,
    ),
    (
        "marlin_dense_u4_g128_m8_k128_n128_t256",
        8,
        128,
        128,
        256,
        4,
    ),
    (
        "marlin_dense_u4_g128_m16_k64_n128_t128_s3",
        16,
        64,
        128,
        128,
        3,
    ),
    (
        "marlin_dense_u4_g128_m32_k64_n128_t128_s3",
        32,
        64,
        128,
        128,
        3,
    ),
    (
        "marlin_dense_u4_g128_m64_k64_n256_t256",
        64,
        64,
        256,
        256,
        4,
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DenseFormat {
    W8a16,
    W4a16,
}

impl DenseFormat {
    pub(super) fn packed_bytes(self, n: usize, k: usize) -> usize {
        match self {
            Self::W8a16 => padded_n(n) * k,
            Self::W4a16 => padded_n(n) * (k / 2),
        }
    }

    fn scales_per_column(self, k: usize) -> usize {
        match self {
            Self::W8a16 => 1,
            Self::W4a16 => k / 128,
        }
    }

    pub(super) fn resident_bytes(self, n: usize, k: usize) -> usize {
        self.packed_bytes(n, k) + padded_n(n) * self.scales_per_column(k) * 2
    }

    pub(super) fn dequant_kernel(self) -> &'static str {
        match self {
            Self::W8a16 => DEQUANT_BF16,
            Self::W4a16 => DEQUANT_U4,
        }
    }
}

const PREPROCESS_NAMES: [&str; 4] = [
    "marlin_dense_pack_u8",
    "marlin_dense_repack_u8",
    "marlin_dense_permute_scales",
    "marlin_zero_i32",
];
pub(super) const QUANTIZE_BF16_ROWS: &str = "marlin_dense_quantize_bf16_rows";
pub(super) const DEQUANT_BF16: &str = "marlin_dense_dequant_bf16_cuda";
pub(super) const UNPACK_S8: &str = "marlin_dense_unpack_s8_cuda";
pub(super) const RESCALE_S32_TO_BF16: &str = "marlin_dense_rescale_s32_to_bf16_cuda";

/// Validates `--marlin-dense-decode-config <auto|NAME>`.
pub fn validate_decode_config(text: &str) -> Result<(), String> {
    if text == "auto" || DECODE_CONFIG_NAMES.contains(&text) {
        Ok(())
    } else {
        Err(format!(
            "unknown --marlin-dense-decode-config {text}; expected auto or one of {}",
            DECODE_CONFIG_NAMES.join(", ")
        ))
    }
}

fn is_gemm_name(name: &str) -> bool {
    GEMM_NAMES.contains(&name)
        || U4_GEMMS.iter().any(|cfg| cfg.0 == name)
        || FAST_DECODE_GEMM_NAMES.contains(&name)
        || N32_DECODE_GEMM_NAMES.contains(&name)
        || name == SK4_DECODE_GEMM_NAME
        || BATCH_DECODE_GEMM_NAMES.contains(&name)
}

fn fast_decode_expected_shape(name: &str) -> Option<(u32, u32, u32)> {
    match name {
        "marlin_dense_u8_m8_k64_n128_t128_s3" => Some((64, 128, 128)),
        "marlin_dense_u8_m8_k64_n64_t128_s3" => Some((64, 64, 128)),
        "marlin_dense_u8_m8_k64_n256_t128_s3" => Some((64, 256, 128)),
        "marlin_dense_u8_m8_k128_n64_t128_s3" => Some((128, 64, 128)),
        _ => None,
    }
}

fn n32_decode_expected_shape(name: &str) -> Option<(u32, u32, u32, u32, u32)> {
    match name {
        "marlin_dense_u8_m8_k128_n32_t128_s3" => Some((128, 32, 128, 1, 1)),
        "marlin_dense_u8_m16_k128_n32_t128_s3" => Some((128, 32, 128, 0, 1)),
        "marlin_dense_u8_m32_k128_n32_t128_s3" => Some((128, 32, 128, 0, 2)),
        _ => None,
    }
}

fn sk4_decode_expected_shape(name: &str) -> Option<(u32, u32, u32, u32, u32)> {
    if name == SK4_DECODE_GEMM_NAME {
        Some((128, 64, 128, 1, 1))
    } else {
        None
    }
}

fn batch_decode_expected_shape(name: &str) -> Option<(u32, u32, u32, u32, u32)> {
    match name {
        "marlin_dense_u8_m16_k64_n128_t128_s3" => Some((64, 128, 128, 0, 1)),
        "marlin_dense_u8_m32_k64_n128_t128_s3" => Some((64, 128, 128, 0, 2)),
        "marlin_dense_u8_m48_k64_n128_t128_s3" => Some((64, 128, 128, 0, 3)),
        "marlin_dense_u8_m64_k64_n128_t128_s3" => Some((64, 128, 128, 0, 4)),
        "marlin_dense_u8_m16_k128_n64_t128_s3_sk4" => Some((128, 64, 128, 0, 1)),
        "marlin_dense_u8_m32_k128_n64_t128_s3_sk4" => Some((128, 64, 128, 0, 2)),
        "marlin_dense_u8_m48_k128_n64_t128_s3_sk4" => Some((128, 64, 128, 0, 3)),
        "marlin_dense_u8_m64_k128_n64_t128_s3_sk4" => Some((128, 64, 128, 0, 4)),
        _ => None,
    }
}

struct DenseGemmConfig {
    spec: KernelSpec,
    registers: i32,
}

/// N padded to the largest thread_n tile, so every emitted config can
/// serve the repacked tensor.
pub(crate) fn padded_n(size_n: usize) -> usize {
    size_n.next_multiple_of(128)
}

/// Resident bytes of one repacked tensor pair: `padded_n * K` weight
/// bytes (identical in size to the original int8 weight when N needs
/// no padding) plus one BF16 scale per padded row. The transient
/// packed buffer (`padded_n * K` bytes again) exists only during the
/// load-time repack of one tensor.
pub(crate) fn repacked_bytes(size_n: usize, size_k: usize) -> usize {
    DenseFormat::W8a16.resident_bytes(size_n, size_k)
}

/// Wave V4A (`--prefill-w8a8-int8-tc`): reusable M-tiled scratch buffers
/// (`M_tile = 512`: `xq` 3 MiB, `sx` 2 KiB, `acc_i32` 32 MiB, `wq_s8` 40 MiB, `sw` 64 KiB
/// = `78,710,784` bytes / `~75.1 MiB` total). Allocated ONLY when `prefill_w8a8_int8_tc == true`
/// (`0 B` when OFF; shareable across sequential Rank 1 + GPU-1 MTP drafter).
pub(crate) struct PrefillW8a8Scratch<'ctx> {
    pub xq: DeviceBuffer<'ctx, i8>,
    pub sx: DeviceBuffer<'ctx, f32>,
    pub acc_i32: DeviceBuffer<'ctx, i32>,
    pub wq_s8: DeviceBuffer<'ctx, i8>,
    pub sw: DeviceBuffer<'ctx, f32>,
}

impl<'ctx> PrefillW8a8Scratch<'ctx> {
    pub const fn device_bytes() -> usize {
        PREFILL_W8A8_M_TILE * PREFILL_W8A8_MAX_K * std::mem::size_of::<i8>()
            + PREFILL_W8A8_M_TILE * std::mem::size_of::<f32>()
            + PREFILL_W8A8_M_TILE * PREFILL_W8A8_MAX_N * std::mem::size_of::<i32>()
            + PREFILL_W8A8_MAX_WEIGHT_ELEMS * std::mem::size_of::<i8>()
            + PREFILL_W8A8_MAX_N * std::mem::size_of::<f32>()
    }

    pub fn allocate(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        Ok(Self {
            xq: ctx.allocate::<i8>(PREFILL_W8A8_M_TILE * PREFILL_W8A8_MAX_K)?,
            sx: ctx.allocate::<f32>(PREFILL_W8A8_M_TILE)?,
            acc_i32: ctx.allocate::<i32>(PREFILL_W8A8_M_TILE * PREFILL_W8A8_MAX_N)?,
            wq_s8: ctx.allocate::<i8>(PREFILL_W8A8_MAX_WEIGHT_ELEMS)?,
            sw: ctx.allocate::<f32>(PREFILL_W8A8_MAX_N)?,
        })
    }

    pub fn share(&self) -> Self {
        Self {
            xq: self.xq.share(),
            sx: self.sx.share(),
            acc_i32: self.acc_i32.share(),
            wq_s8: self.wq_s8.share(),
            sw: self.sw.share(),
        }
    }
}

pub(crate) struct MarlinDenseBackend<'ctx> {
    context: &'ctx Context,
    gemms: Vec<KernelSpec>,
    u4_gemms: Vec<KernelSpec>,
    fast_decode_gemms: Vec<DenseGemmConfig>,
    n32_decode_gemms: Vec<KernelSpec>,
    sk4_decode_gemm: Option<KernelSpec>,
    batch_decode_gemms: Vec<DenseGemmConfig>,
    preprocess_specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    tiles: MarlinDenseTiles,
    fast_decode: bool,
    n32_decode: bool,
    sk4_decode: bool,
    batch_decode: bool,
    dequant_cublas: bool,
    forced_decode_config: Option<String>,
    locks: DeviceBuffer<'ctx, i32>,
    c_tmp: DeviceBuffer<'ctx, f32>,
    aux_locks: Option<DeviceBuffer<'ctx, i32>>,
    aux_c_tmp: Option<DeviceBuffer<'ctx, f32>>,
    dequant_bf16: Option<DeviceBuffer<'ctx, u16>>,
    prefill_w8a8: Option<PrefillW8a8Scratch<'ctx>>,
}

pub(crate) struct MarlinDenseLaunch<'a, 'ctx> {
    pub spec: &'a KernelSpec,
    pub function: &'a Function<'ctx>,
    pub grid: u32,
    pub shared_memory: u32,
}

impl<'ctx> MarlinDenseBackend<'ctx> {
    /// Locks hold `sms * 4` i32 entries (all zeroed; Unit OO's lock bug
    /// was zeroing fewer) plus the FP32 reduce buffer upstream sizes
    /// as `sms * min(round_up_16(M), 64) * max_thread_n`: M = 16 for
    /// narrow tiles, 64 for wide.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn device_bytes(sms: i32, tiles: MarlinDenseTiles) -> usize {
        Self::device_bytes_for(sms, tiles, false)
    }

    /// Same as [`Self::device_bytes`], accounting for multi-CTA `m8` fast-decode
    /// (`sms * 4 * 16 * 256` floats) when `fast_decode` is enabled. Zero delta
    /// when `fast_decode` is false or when `tiles == MarlinDenseTiles::Wide`.
    pub fn device_bytes_for(sms: i32, tiles: MarlinDenseTiles, fast_decode: bool) -> usize {
        sms as usize * 4 * 4 + c_tmp_elements(sms, tiles, fast_decode) * 4
    }

    /// Secondary workspace bytes (`aux_locks` + `aux_c_tmp`) allocated only when
    /// `--mtp-fc-overlap` is active on the MTP drafter (~385 KiB on 74-SM GPUs).
    pub fn aux_workspace_bytes(sms: i32) -> usize {
        aux_locks_elements(sms) * 4 + AUX_C_TMP_ELEMENTS * 4
    }

    /// Total device scratch bytes including optional secondary `--mtp-fc-overlap` workspace.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn device_bytes_with_aux(
        sms: i32,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        aux_workspace: bool,
    ) -> usize {
        Self::device_bytes_with_p1(sms, tiles, fast_decode, aux_workspace, false, 0)
    }

    /// Wave P1a reusable BF16 dequant scratch bytes (`0 B` when `dequant_cublas` is false).
    pub fn dequant_bf16_bytes(dequant_cublas: bool, dequant_scratch_elems: usize) -> usize {
        if dequant_cublas {
            dequant_scratch_elems.saturating_mul(std::mem::size_of::<u16>())
        } else {
            0
        }
    }

    /// Wave V4A reusable M-tiled W8A8 INT8 TC scratch bytes (`0 B` when `prefill_w8a8_int8_tc` is false).
    pub fn prefill_w8a8_bytes(prefill_w8a8_int8_tc: bool) -> usize {
        if prefill_w8a8_int8_tc {
            PrefillW8a8Scratch::device_bytes()
        } else {
            0
        }
    }

    /// Total device scratch bytes including optional `--mtp-fc-overlap` aux workspace and
    /// Wave P1a `--marlin-dense-dequant-cublas` BF16 scratch (`0 B` when off or shared).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn device_bytes_with_p1(
        sms: i32,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        aux_workspace: bool,
        dequant_cublas: bool,
        dequant_scratch_elems: usize,
    ) -> usize {
        Self::device_bytes_with_v4a(
            sms,
            tiles,
            fast_decode,
            aux_workspace,
            dequant_cublas,
            dequant_scratch_elems,
            false,
        )
    }

    /// Total device scratch bytes including optional `--mtp-fc-overlap` aux workspace, Wave P1a
    /// BF16 dequant scratch, and Wave V4A `--prefill-w8a8-int8-tc` scratch (`0 B` when off or shared).
    pub fn device_bytes_with_v4a(
        sms: i32,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        aux_workspace: bool,
        dequant_cublas: bool,
        dequant_scratch_elems: usize,
        allocate_prefill_w8a8: bool,
    ) -> usize {
        Self::device_bytes_for(sms, tiles, fast_decode)
            + if aux_workspace {
                Self::aux_workspace_bytes(sms)
            } else {
                0
            }
            + Self::dequant_bf16_bytes(dequant_cublas, dequant_scratch_elems)
            + Self::prefill_w8a8_bytes(allocate_prefill_w8a8)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_fast_decode(ctx, stream, directory, tiles, false, None)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_with_fast_decode(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        decode_config: Option<&str>,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_options(
            ctx,
            stream,
            directory,
            tiles,
            fast_decode,
            decode_config,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_with_options(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        decode_config: Option<&str>,
        n32_decode: bool,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_d8_options(
            ctx,
            stream,
            directory,
            tiles,
            fast_decode,
            decode_config,
            n32_decode,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_with_d8_options(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        decode_config: Option<&str>,
        n32_decode: bool,
        sk4_decode: bool,
        allocate_aux_workspace: bool,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_p1_options(
            ctx,
            stream,
            directory,
            tiles,
            fast_decode,
            decode_config,
            n32_decode,
            sk4_decode,
            allocate_aux_workspace,
            false,
            false,
            0,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_with_p1_options(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        decode_config: Option<&str>,
        n32_decode: bool,
        sk4_decode: bool,
        allocate_aux_workspace: bool,
        batch_decode: bool,
        dequant_cublas: bool,
        dequant_scratch_elems: usize,
        shared_dequant_bf16: Option<DeviceBuffer<'ctx, u16>>,
        w4a16: bool,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_v4a_options(
            ctx,
            stream,
            directory,
            tiles,
            fast_decode,
            decode_config,
            n32_decode,
            sk4_decode,
            allocate_aux_workspace,
            batch_decode,
            dequant_cublas,
            dequant_scratch_elems,
            shared_dequant_bf16,
            w4a16,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_v4a_options(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        tiles: MarlinDenseTiles,
        fast_decode: bool,
        decode_config: Option<&str>,
        n32_decode: bool,
        sk4_decode: bool,
        allocate_aux_workspace: bool,
        batch_decode: bool,
        dequant_cublas: bool,
        dequant_scratch_elems: usize,
        shared_dequant_bf16: Option<DeviceBuffer<'ctx, u16>>,
        w4a16: bool,
        prefill_w8a8_int8_tc: bool,
        shared_prefill_w8a8: Option<PrefillW8a8Scratch<'ctx>>,
    ) -> Result<Self, ExecutorError> {
        if !fast_decode && decode_config.is_some() {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-decode-config requires --marlin-dense-fast-decode".to_owned(),
            ));
        }
        let forced_decode_config = match decode_config {
            None | Some("auto") => None,
            Some(name) => {
                validate_decode_config(name).map_err(ExecutorError::Manifest)?;
                Some(name.to_owned())
            }
        };

        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "Marlin dense kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        for name in GEMM_NAMES.iter().chain(&PREPROCESS_NAMES) {
            if !specs.contains_key(*name) {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin dense kernel set is missing {name}"
                )));
            }
        }
        let fast_present = FAST_DECODE_GEMM_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if fast_present > 0 && fast_present != FAST_DECODE_GEMM_NAMES.len() {
            let missing = FAST_DECODE_GEMM_NAMES
                .iter()
                .find(|name| !specs.contains_key(**name))
                .expect("missing fast-decode entry");
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {missing}; rebuild marlin_dense"
            )));
        }
        if fast_decode && fast_present != FAST_DECODE_GEMM_NAMES.len() {
            let missing = FAST_DECODE_GEMM_NAMES[0];
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {missing}; rebuild marlin_dense for --marlin-dense-fast-decode"
            )));
        }
        let n32_present = N32_DECODE_GEMM_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if n32_present > 0 && n32_present != N32_DECODE_GEMM_NAMES.len() {
            let missing = N32_DECODE_GEMM_NAMES
                .iter()
                .find(|name| !specs.contains_key(**name))
                .expect("missing n32-decode entry");
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {missing}; rebuild marlin_dense"
            )));
        }
        let forced_needs_n32 = forced_decode_config
            .as_deref()
            .is_some_and(|name| N32_DECODE_GEMM_NAMES.contains(&name));
        if (n32_decode || forced_needs_n32) && n32_present != N32_DECODE_GEMM_NAMES.len() {
            let missing = N32_DECODE_GEMM_NAMES[0];
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {missing}; rebuild marlin_dense for --marlin-dense-n32-decode"
            )));
        }
        let sk4_present = usize::from(specs.contains_key(SK4_DECODE_GEMM_NAME));
        let forced_needs_sk4 = forced_decode_config.as_deref() == Some(SK4_DECODE_GEMM_NAME);
        if (sk4_decode || forced_needs_sk4) && sk4_present == 0 {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {SK4_DECODE_GEMM_NAME}; rebuild marlin_dense for --marlin-dense-sk4-decode"
            )));
        }
        // The first six batch entries shipped together. The two m64 entries
        // extend that pack and old packs retain their four-stage fallback.
        let mut batch_present = 0;
        for names in [&BATCH_DECODE_GEMM_NAMES[..6], &BATCH_DECODE_GEMM_NAMES[6..]] {
            let present = names.iter().filter(|n| specs.contains_key(**n)).count();
            if present != names.len() && (present != 0 || (batch_decode && names.len() == 6)) {
                let missing = names.iter().find(|n| !specs.contains_key(**n)).unwrap();
                return Err(ExecutorError::Manifest(format!(
                    "Marlin dense kernel set is missing {missing}; rebuild for --marlin-dense-batch-decode"
                )));
            }
            batch_present += present;
        }
        let mut u4_present = 0;
        for name in U4_GEMMS.iter().map(|cfg| cfg.0).chain(U4_PREPROCESS) {
            if specs.contains_key(name) {
                u4_present += 1;
            } else if w4a16 {
                return Err(ExecutorError::Manifest(format!(
                    "W4A16 requires {name}; rebuild marlin_dense"
                )));
            }
        }
        let optional = usize::from(specs.contains_key(QUANTIZE_BF16_ROWS));
        let dequant_present = usize::from(specs.contains_key(DEQUANT_BF16));
        let unpack_s8_present = usize::from(specs.contains_key(UNPACK_S8));
        let rescale_s32_present = usize::from(specs.contains_key(RESCALE_S32_TO_BF16));
        if dequant_cublas && dequant_present == 0 {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {DEQUANT_BF16}; rebuild marlin_dense for --marlin-dense-dequant-cublas"
            )));
        }
        if prefill_w8a8_int8_tc {
            if optional == 0 {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin dense kernel set is missing {QUANTIZE_BF16_ROWS}; rebuild marlin_dense for --prefill-w8a8-int8-tc"
                )));
            }
            if unpack_s8_present == 0 {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin dense kernel set is missing {UNPACK_S8}; rebuild marlin_dense for --prefill-w8a8-int8-tc"
                )));
            }
            if rescale_s32_present == 0 {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin dense kernel set is missing {RESCALE_S32_TO_BF16}; rebuild marlin_dense for --prefill-w8a8-int8-tc"
                )));
            }
        }
        if specs.len()
            != GEMM_NAMES.len()
                + PREPROCESS_NAMES.len()
                + optional
                + dequant_present
                + unpack_s8_present
                + rescale_s32_present
                + fast_present
                + n32_present
                + sk4_present
                + batch_present
                + u4_present
        {
            return Err(ExecutorError::Manifest(
                "Marlin dense kernel set has unexpected entries".to_owned(),
            ));
        }

        let sms = ctx.multi_processor_count()?;
        let max_shared = ctx.max_shared_memory_per_block_optin()?;
        if sms <= 0 || max_shared <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM/shared-memory device attributes".to_owned(),
            ));
        }
        let mut functions = HashMap::new();
        let active_specs: Vec<_> = specs
            .values()
            .filter(|spec| {
                !((!w4a16
                    && (U4_GEMMS.iter().any(|cfg| cfg.0 == spec.name)
                        || U4_PREPROCESS.contains(&spec.name.as_str())))
                    || (!batch_decode
                        && BATCH_DECODE_GEMM_NAMES[6..].contains(&spec.name.as_str())))
            })
            .collect();
        let images = super::manifest::verify_cubins(directory, active_specs.iter().copied())?;
        let mut modules = HashMap::new();
        for spec in active_specs {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            if GEMM_NAMES.contains(&spec.name.as_str()) {
                function.set_max_dynamic_shared_memory(max_shared as u32)?;
            } else if (FAST_DECODE_GEMM_NAMES.contains(&spec.name.as_str())
                || N32_DECODE_GEMM_NAMES.contains(&spec.name.as_str())
                || spec.name == SK4_DECODE_GEMM_NAME
                || U4_GEMMS.iter().any(|cfg| cfg.0 == spec.name)
                || BATCH_DECODE_GEMM_NAMES.contains(&spec.name.as_str()))
                && spec.shared_memory_bytes > 48 * 1024
            {
                function.set_max_dynamic_shared_memory(spec.shared_memory_bytes)?;
            }
            functions.insert(spec.name.clone(), function);
        }

        let mut u4_gemms = Vec::new();
        if w4a16 {
            for (name, m, k, n, threads, stages) in U4_GEMMS {
                let spec = &specs[name];
                let mb = m.div_ceil(16);
                let expected = [
                    ("M_BLOCK_8", u32::from(m == 8)),
                    ("M_BLOCKS", mb),
                    ("THREAD_K", k),
                    ("THREAD_N", n),
                    ("THREADS", threads),
                    ("STAGES", stages),
                    ("PER_CHANNEL", 0),
                    ("GROUP_BLOCKS", 8),
                ];
                if expected
                    .iter()
                    .any(|(key, val)| spec.constexprs.get(*key) != Some(val))
                    || spec.entry_symbol != name
                    || spec.num_warps * 32 != threads
                    || spec.shared_memory_bytes != cache_bytes(k, n, mb, stages, 4)
                    || spec.shared_memory_bytes as i32 > max_shared - 512
                {
                    return Err(ExecutorError::Manifest(format!(
                        "invalid grouped W4A16 config for {name}"
                    )));
                }
                u4_gemms.push(spec.clone());
            }
        }
        let mut gemms = Vec::new();
        for name in GEMM_NAMES {
            let spec = specs[name].clone();
            validate_gemm_config(&spec, max_shared - 512)?;
            gemms.push(spec);
        }
        let mut fast_decode_gemms = Vec::new();
        if fast_present == FAST_DECODE_GEMM_NAMES.len() {
            for name in FAST_DECODE_GEMM_NAMES {
                let spec = specs[name].clone();
                validate_gemm_config(&spec, max_shared - 512)?;
                if fast_decode {
                    let registers = functions[name].num_registers()?;
                    fast_decode_gemms.push(DenseGemmConfig { spec, registers });
                }
            }
        }
        let mut n32_decode_gemms = Vec::new();
        if n32_present == N32_DECODE_GEMM_NAMES.len() {
            for name in N32_DECODE_GEMM_NAMES {
                let spec = specs[name].clone();
                validate_gemm_config(&spec, max_shared - 512)?;
                if fast_decode && name == "marlin_dense_u8_m8_k128_n32_t128_s3" {
                    let registers = functions[name].num_registers()?;
                    fast_decode_gemms.push(DenseGemmConfig {
                        spec: spec.clone(),
                        registers,
                    });
                }
                n32_decode_gemms.push(spec);
            }
        }
        let sk4_decode_gemm = if sk4_present == 1 {
            let spec = specs[SK4_DECODE_GEMM_NAME].clone();
            validate_gemm_config(&spec, max_shared - 512)?;
            if fast_decode {
                let registers = functions[SK4_DECODE_GEMM_NAME].num_registers()?;
                fast_decode_gemms.push(DenseGemmConfig {
                    spec: spec.clone(),
                    registers,
                });
            }
            Some(spec)
        } else {
            None
        };
        let mut batch_decode_gemms = Vec::new();
        if batch_present > 0 {
            for name in BATCH_DECODE_GEMM_NAMES {
                let Some(spec) = specs.get(name).cloned() else {
                    continue;
                };
                validate_gemm_config(&spec, max_shared - 512)?;
                if batch_decode {
                    let registers = functions[name].num_registers()?;
                    batch_decode_gemms.push(DenseGemmConfig { spec, registers });
                }
            }
        }
        if batch_decode {
            for name in GEMM_NAMES
                .iter()
                .filter(|name| !name.starts_with("marlin_dense_u8_m8_"))
            {
                let spec = specs[*name].clone();
                let registers = functions[*name].num_registers()?;
                batch_decode_gemms.push(DenseGemmConfig { spec, registers });
            }
        }
        if fast_decode {
            for name in DECODE_CONFIG_NAMES.iter().filter(|name| {
                !FAST_DECODE_GEMM_NAMES.contains(name)
                    && !N32_DECODE_GEMM_NAMES.contains(name)
                    && **name != SK4_DECODE_GEMM_NAME
            }) {
                let spec = specs[*name].clone();
                let registers = functions[*name].num_registers()?;
                fast_decode_gemms.push(DenseGemmConfig { spec, registers });
            }
        }
        let preprocess_specs = specs
            .into_iter()
            .filter(|(name, _)| {
                PREPROCESS_NAMES.contains(&name.as_str())
                    || (w4a16 && U4_PREPROCESS.contains(&name.as_str()))
                    || name == QUANTIZE_BF16_ROWS
                    || name == DEQUANT_BF16
                    || name == UNPACK_S8
                    || name == RESCALE_S32_TO_BF16
            })
            .collect();
        let (aux_locks, aux_c_tmp) = if allocate_aux_workspace {
            (
                Some(ctx.allocate(aux_locks_elements(sms))?),
                Some(ctx.allocate(AUX_C_TMP_ELEMENTS)?),
            )
        } else {
            (None, None)
        };
        let dequant_bf16 = if dequant_cublas && dequant_scratch_elems > 0 {
            match shared_dequant_bf16 {
                Some(buf) if buf.len() >= dequant_scratch_elems => Some(buf),
                _ => Some(ctx.allocate::<u16>(dequant_scratch_elems)?),
            }
        } else {
            None
        };
        let prefill_w8a8 = if prefill_w8a8_int8_tc {
            match shared_prefill_w8a8 {
                Some(shared) => Some(shared),
                None => Some(PrefillW8a8Scratch::allocate(ctx)?),
            }
        } else {
            None
        };
        let backend = Self {
            context: ctx,
            gemms,
            u4_gemms,
            fast_decode_gemms,
            n32_decode_gemms,
            sk4_decode_gemm,
            batch_decode_gemms,
            preprocess_specs,
            functions,
            sms,
            max_shared,
            tiles,
            fast_decode,
            n32_decode,
            sk4_decode,
            batch_decode,
            dequant_cublas,
            forced_decode_config,
            locks: ctx.allocate(sms as usize * 4)?,
            c_tmp: ctx.allocate(c_tmp_elements(sms, tiles, fast_decode))?,
            aux_locks,
            aux_c_tmp,
            dequant_bf16,
            prefill_w8a8,
        };
        backend.launch_zero(stream, &backend.locks)?;
        if let Some(aux_locks) = &backend.aux_locks {
            backend.launch_zero(stream, aux_locks)?;
        }
        stream.synchronize()?;
        Ok(backend)
    }

    pub fn fast_decode_enabled(&self) -> bool {
        self.fast_decode
    }

    pub fn n32_decode_enabled(&self) -> bool {
        self.n32_decode
    }

    pub fn sk4_decode_enabled(&self) -> bool {
        self.sk4_decode
    }

    pub fn batch_decode_enabled(&self) -> bool {
        self.batch_decode
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn dequant_cublas_enabled(&self) -> bool {
        self.dequant_cublas
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn prefill_w8a8_int8_tc_enabled(&self) -> bool {
        self.prefill_w8a8.is_some()
    }

    #[cfg(test)]
    pub fn has_dequant_bf16(&self) -> bool {
        self.preprocess_specs.contains_key(DEQUANT_BF16)
    }

    pub fn has_unpack_s8(&self) -> bool {
        self.preprocess_specs.contains_key(UNPACK_S8)
    }

    pub fn has_rescale_s32_to_bf16(&self) -> bool {
        self.preprocess_specs.contains_key(RESCALE_S32_TO_BF16)
    }

    pub fn dequant_bf16_buffer(&self) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.dequant_bf16.as_ref()
    }

    pub fn prefill_w8a8_scratch(&self) -> Option<&PrefillW8a8Scratch<'ctx>> {
        self.prefill_w8a8.as_ref()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn has_aux_workspace(&self) -> bool {
        self.aux_locks.is_some() && self.aux_c_tmp.is_some()
    }

    /// The calls of one `prob_m`-row GEMM under this backend's tiles.
    pub fn split(&self, prob_m: u32, prob_n: u32) -> Vec<(u32, u32)> {
        split_m(prob_m, prob_n, self.tiles)
    }

    pub fn split_u4(&self, m: u32, n: u32) -> Vec<(u32, u32)> {
        let wide_tile = if n.is_multiple_of(256) { 64 } else { 32 };
        split_m_with_tile(m, n, self.tiles, wide_tile)
    }

    pub fn select_u4(
        &self,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<MarlinDenseLaunch<'_, 'ctx>, ExecutorError> {
        let index = match m {
            1..=8 if n / 64 < self.sms as u32 => 1,
            1..=8 if n >= 65_536 => 2,
            1..=8 => 0,
            9..=16 => 3,
            17..=32 => 4,
            _ if n.is_multiple_of(256) => 5,
            _ => 4,
        };
        let (name, tile_m, _, tile_n, _, _) = U4_GEMMS[index];
        if m == 0
            || n == 0
            || !n.is_multiple_of(tile_n)
            || k == 0
            || !k.is_multiple_of(128)
            || (m > tile_m && !m.is_multiple_of(tile_m))
        {
            return Err(ExecutorError::Manifest(format!(
                "invalid {name} shape M={m} N={n} K={k}"
            )));
        }
        let spec = self.u4_gemms.get(index).ok_or_else(|| {
            ExecutorError::Manifest("W4A16 Marlin kernels were not loaded".to_owned())
        })?;
        Ok(MarlinDenseLaunch {
            spec,
            function: &self.functions[name],
            grid: (n / tile_n) * m.div_ceil(tile_m),
            shared_memory: spec.shared_memory_bytes,
        })
    }

    /// Upstream's selection (`determine_exec_config` plus the
    /// small-work override in `marlin_mm`) for one [`Self::split`] call:
    /// the first valid config of its tile in priority order, downgraded
    /// to the narrow-N config when the whole problem cannot fill the
    /// SMs. When `--marlin-dense-fast-decode` is enabled and `prob_m <= 8`,
    /// selects a high-occupancy multi-CTA `m8` decode launch with exact
    /// shared memory instead of `1 CTA/SM` with `max_shared`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn select(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
    ) -> Result<MarlinDenseLaunch<'_, 'ctx>, ExecutorError> {
        self.select_for_workspace(prob_m, prob_n, prob_k, false)
    }

    /// Like [`Self::select`], checking `c_tmp`/`locks` bounds against either the primary
    /// workspace (`use_aux = false`) or the dedicated `--mtp-fc-overlap` secondary workspace
    /// (`use_aux = true`).
    pub fn select_for_workspace(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        use_aux: bool,
    ) -> Result<MarlinDenseLaunch<'_, 'ctx>, ExecutorError> {
        let (c_tmp_buf, locks_buf) = self.workspace_buffers(use_aux)?;
        let c_tmp_len = c_tmp_buf.len();
        let locks_len = locks_buf.len();
        if self.fast_decode && (1..=8).contains(&prob_m) && self.forced_decode_config.is_some() {
            return select_fast_decode(
                &self.fast_decode_gemms,
                &self.functions,
                self.sms,
                self.max_shared,
                c_tmp_len,
                locks_len,
                self.forced_decode_config.as_deref(),
                prob_m,
                prob_n,
                prob_k,
            );
        }
        // Wave D8 (`--marlin-dense-sk4-decode`): coalesced N=64 parallel self-cleaning
        // Split-K=4 3-stage m8 decode tile (`(N / 64) * 4 = 160` CTAs for N=2560).
        let sk4_n_tiles = (prob_n / 64) as usize;
        let sk4_c_tmp_needed = sk4_n_tiles * SK4_SPLIT_K as usize * 8 * 64;
        if self.sk4_decode
            && (1..=8).contains(&prob_m)
            && prob_n >= 1024
            && prob_n / 64 < self.sms as u32
            && prob_n.is_multiple_of(64)
            && prob_k >= 512
            && prob_k.is_multiple_of(128)
            && c_tmp_len >= sk4_c_tmp_needed
            && locks_len >= sk4_n_tiles
            && let Some(launch) = select_sk4_decode(
                self.sk4_decode_gemm.as_ref(),
                &self.functions,
                self.max_shared,
                prob_n,
            )
        {
            return Ok(launch);
        }
        // Wave P1b (`--marlin-dense-batch-decode`): M = 9..=64 multi-CTA occupancy + SK4
        // zero-lock batch decode with exact per-kernel shared memory (0 B extra VRAM).
        // Never alters M <= 8 or M > 64.
        if self.batch_decode && (9..=WIDE_M).contains(&prob_m) {
            return select_batch_decode(
                &self.batch_decode_gemms,
                &self.functions,
                self.sms,
                self.max_shared,
                c_tmp_len,
                locks_len,
                prob_m,
                prob_n,
                prob_k,
            );
        }
        // Wave D5 (`--marlin-dense-n32-decode`): zero-lock 3-stage N=32 narrow-N decode/absorb
        // tiles (`N >= 1024` and `N / 64 < sms`, e.g. `N=2560` -> 80 zero-lock CTAs on 74 SMs,
        // `N=1280` -> 40 zero-lock CTAs; covers `M=1..32`, including `mtp.fc_hidden` absorb).
        if self.n32_decode
            && (1..=32).contains(&prob_m)
            && prob_n >= 1024
            && prob_n / 64 < self.sms as u32
            && prob_n.is_multiple_of(64)
            && prob_k.is_multiple_of(128)
            && let Some(launch) = select_n32_decode(
                &self.n32_decode_gemms,
                &self.functions,
                self.max_shared,
                prob_m,
                prob_n,
            )
        {
            return Ok(launch);
        }
        if self.fast_decode && (1..=8).contains(&prob_m) {
            return select_fast_decode(
                &self.fast_decode_gemms,
                &self.functions,
                self.sms,
                self.max_shared,
                c_tmp_len,
                locks_len,
                None,
                prob_m,
                prob_n,
                prob_k,
            );
        }
        let spec = select_config(
            &self.gemms,
            self.sms,
            self.max_shared,
            prob_m,
            prob_n,
            prob_k,
        )?;
        let grid = self.sms as u32;
        let (need_c_tmp, need_locks) = stream_k_workspace_needed(spec, grid, prob_m, prob_n);
        if c_tmp_len < need_c_tmp || locks_len < need_locks {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense workspace too small for {} (M={prob_m} N={prob_n} K={prob_k} grid={grid}): need c_tmp={need_c_tmp} locks={need_locks}, have c_tmp={c_tmp_len} locks={locks_len}",
                spec.name
            )));
        }
        Ok(MarlinDenseLaunch {
            spec,
            function: &self.functions[&spec.name],
            grid,
            shared_memory: self.max_shared as u32,
        })
    }

    pub fn workspace_buffers(
        &self,
        use_aux: bool,
    ) -> Result<(&DeviceBuffer<'ctx, f32>, &DeviceBuffer<'ctx, i32>), ExecutorError> {
        if use_aux {
            match (&self.aux_c_tmp, &self.aux_locks) {
                (Some(c_tmp), Some(locks)) => Ok((c_tmp, locks)),
                _ => Err(ExecutorError::Manifest(
                    "Marlin dense secondary aux workspace is not allocated".to_owned(),
                )),
            }
        } else {
            Ok((&self.c_tmp, &self.locks))
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn c_tmp_buffer(&self) -> &DeviceBuffer<'ctx, f32> {
        &self.c_tmp
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn locks_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.locks
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn aux_c_tmp_buffer(&self) -> Option<&DeviceBuffer<'ctx, f32>> {
        self.aux_c_tmp.as_ref()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn aux_locks_buffer(&self) -> Option<&DeviceBuffer<'ctx, i32>> {
        self.aux_locks.as_ref()
    }

    pub fn has_quantize_bf16_rows(&self) -> bool {
        self.preprocess_specs.contains_key(QUANTIZE_BF16_ROWS)
    }

    /// Wave P1a: Dequantizes a `.marlin`-repacked W8A16 weight + permuted BF16 scales
    /// into row-major `[size_n, size_k]` BF16 for prefill `cuBLASLt` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dequant_bf16(
        &self,
        stream: &Stream<'ctx>,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        size_n: u32,
        size_k: u32,
        size_n_padded: u32,
        format: DenseFormat,
        first_n: u32,
    ) -> Result<(), ExecutorError> {
        let kernel = format.dequant_kernel();
        if !self.preprocess_specs.contains_key(kernel) {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {kernel}; rebuild marlin_dense"
            )));
        }
        if size_n == 0
            || size_k == 0
            || !size_k.is_multiple_of(16)
            || first_n % 64 != 0
            || first_n
                .checked_add(size_n)
                .is_none_or(|end| end > size_n_padded)
            || (format == DenseFormat::W4a16 && !size_k.is_multiple_of(128))
            || (format == DenseFormat::W8a16 && first_n != 0)
            || !size_n_padded.is_multiple_of(64)
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense BF16 dequantization shape [{size_n}, {size_k}] (padded {size_n_padded})"
            )));
        }
        let needed_out = (size_n as usize)
            .checked_mul(size_k as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(
                    "Marlin dense dequant output size overflow".to_owned(),
                )
            })?;
        let needed_weight = (size_n_padded as usize)
            .checked_mul(size_k as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(
                    "Marlin dense dequant weight size overflow".to_owned(),
                )
            })?;
        if output.len() < needed_out {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense dequant BF16 scratch too small: need {needed_out} elems, have {}",
                output.len()
            )));
        }
        let needed_weight = if format == DenseFormat::W4a16 {
            needed_weight / 2
        } else {
            needed_weight
        };
        let weight_arg = match weight {
            TensorBuffer::U8(buf) if buf.len() >= needed_weight => {
                buf.as_arg_at(first_n as usize * 8)?
            }
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "Marlin dense dequant expects U8 weight of at least {needed_weight} bytes"
                )));
            }
        };
        let needed_scales = size_n_padded as usize * format.scales_per_column(size_k as usize);
        let scales_arg = match scales {
            TensorBuffer::Bf16(buf) if buf.len() >= needed_scales => {
                buf.as_arg_at(first_n as usize)?
            }
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "Marlin dense dequant expects BF16 scales of at least {needed_scales} elements"
                )));
            }
        };
        let n_tiles = size_n.div_ceil(64);
        let k_chunks = size_k.div_ceil(64);
        self.launch_preprocess(
            stream,
            kernel,
            LaunchConfig::new([n_tiles, k_chunks, 1], [128, 1, 1], 0),
            &[
                weight_arg,
                scales_arg,
                output.as_arg(),
                (size_n as i32).into(),
                (size_k as i32).into(),
                (size_n_padded as i32).into(),
            ],
        )
    }

    /// Quantize directly into packed GPTQ words, optionally gathering draft vocabulary rows.
    pub fn quantize_u4(
        &self,
        stream: &Stream<'ctx>,
        weight: &DeviceBuffer<'ctx, u16>,
        ids: Option<&DeviceBuffer<'ctx, i32>>,
        rows: usize,
        cols: usize,
    ) -> Result<(DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, u16>), ExecutorError> {
        if self.u4_gemms.is_empty()
            || rows == 0
            || rows > i32::MAX as usize
            || cols == 0
            || !cols.is_multiple_of(128)
            || cols / 128 > 65_535
            || padded_n(rows).saturating_mul(cols) > i32::MAX as usize
            || !weight.len().is_multiple_of(cols)
            || ids.map_or(weight.len() != rows * cols, |map| {
                map.len() != rows || weight.len() / cols < rows
            })
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid W4A16 weight [{rows}, {cols}]"
            )));
        }
        let bytes = DenseFormat::W4a16.packed_bytes(rows, cols);
        let packed = self.context.allocate::<u32>(bytes / 4)?;
        let out = self.context.allocate::<u8>(bytes)?;
        let scales = self
            .context
            .allocate::<u16>(padded_n(rows) * (cols / 128))?;
        let mut args = vec![weight.as_arg(), packed.as_arg(), scales.as_arg()];
        if let Some(map) = ids {
            args.push(map.as_arg());
        }
        args.extend([(rows as i32).into(), (cols as i32).into()]);
        self.launch_preprocess(
            stream,
            if ids.is_some() {
                GATHER_U4
            } else {
                QUANTIZE_U4
            },
            LaunchConfig::new(
                [(padded_n(rows) / 4) as u32, (cols / 128) as u32, 1],
                [128, 1, 1],
                0,
            ),
            &args,
        )?;
        self.launch_preprocess(
            stream,
            REPACK_U4,
            LaunchConfig::new(
                [self.sms as u32, 1, 1],
                [256, 1, 1],
                REPACK_SHARED_BYTES / 2,
            ),
            &[
                packed.as_arg(),
                out.as_arg(),
                (cols as i32).into(),
                (padded_n(rows) as i32).into(),
            ],
        )?;
        stream.synchronize()?;
        Ok((out, scales))
    }

    /// Wave V4A: Quantizes `[size_m, size_k]` BF16 activation rows starting at `input_offset`
    /// into persistent reusable `output_q` (`[size_m, size_k]` `i8`) and `output_scales`
    /// (`[size_m]` `f32`), zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_quantize_bf16_rows_into(
        &self,
        stream: &Stream<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        output_q: &DeviceBuffer<'ctx, i8>,
        output_scales: &DeviceBuffer<'ctx, f32>,
        size_m: u32,
        size_k: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_quantize_bf16_rows() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {QUANTIZE_BF16_ROWS}; rebuild marlin_dense"
            )));
        }
        if size_m == 0 || size_k == 0 {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense BF16 quantization shape [{size_m}, {size_k}]"
            )));
        }
        let needed = (size_m as usize)
            .checked_mul(size_k as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("Marlin dense quantization size overflow".to_owned())
            })?;
        let input_end = input_offset.checked_add(needed).ok_or_else(|| {
            ExecutorError::InvalidPackage(
                "Marlin dense quantization input offset overflow".to_owned(),
            )
        })?;
        if input_end > input.len() {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense quantization input too small: need {input_end} elems, have {}",
                input.len()
            )));
        }
        if output_q.len() < needed {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense quantization output_q scratch too small: need {needed}, have {}",
                output_q.len()
            )));
        }
        if output_scales.len() < size_m as usize {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense quantization output_scales scratch too small: need {size_m}, have {}",
                output_scales.len()
            )));
        }
        self.launch_preprocess(
            stream,
            QUANTIZE_BF16_ROWS,
            LaunchConfig::one_dimensional(size_m, 128),
            &[
                input.as_arg_at(input_offset)?,
                output_q.as_arg(),
                output_scales.as_arg(),
                (size_m as i32).into(),
                (size_k as i32).into(),
            ],
        )
    }

    /// Wave V4A: Unpacks a `.marlin`-repacked W8A16 weight + permuted BF16 scales into row-major
    /// signed `[size_n, size_k]` `i8` + `[size_n]` `f32` (`f32(bf16_scale)`) in reusable scratch.
    /// Writes only logical rows `0..size_n` (never padded tail `size_n..size_n_padded`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_unpack_s8(
        &self,
        stream: &Stream<'ctx>,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output_q: &DeviceBuffer<'ctx, i8>,
        output_scales: &DeviceBuffer<'ctx, f32>,
        size_n: u32,
        size_k: u32,
        size_n_padded: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_unpack_s8() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {UNPACK_S8}; rebuild marlin_dense"
            )));
        }
        if size_n == 0
            || size_k == 0
            || !size_k.is_multiple_of(16)
            || size_n_padded < size_n
            || !size_n_padded.is_multiple_of(64)
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense s8 unpack shape [{size_n}, {size_k}] (padded {size_n_padded})"
            )));
        }
        let needed_out = (size_n as usize)
            .checked_mul(size_k as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("Marlin dense unpack_s8 output overflow".to_owned())
            })?;
        let needed_weight = (size_n_padded as usize)
            .checked_mul(size_k as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("Marlin dense unpack_s8 weight overflow".to_owned())
            })?;
        if output_q.len() < needed_out {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense unpack_s8 output_q scratch too small: need {needed_out}, have {}",
                output_q.len()
            )));
        }
        if output_scales.len() < size_n as usize {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense unpack_s8 output_scales scratch too small: need {size_n}, have {}",
                output_scales.len()
            )));
        }
        match weight {
            TensorBuffer::U8(buf) if buf.len() >= needed_weight => {}
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "Marlin dense unpack_s8 expects U8 weight of at least {needed_weight} bytes"
                )));
            }
        }
        match scales {
            TensorBuffer::Bf16(buf) if buf.len() >= size_n_padded as usize => {}
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "Marlin dense unpack_s8 expects BF16 scales of at least {size_n_padded} elements"
                )));
            }
        }
        let n_tiles = size_n_padded / 64;
        let k_chunks = size_k.div_ceil(128);
        self.launch_preprocess(
            stream,
            UNPACK_S8,
            LaunchConfig::new([n_tiles, k_chunks, 1], [128, 1, 1], 0),
            &[
                weight.as_arg(),
                scales.as_arg(),
                output_q.as_arg(),
                output_scales.as_arg(),
                (size_n as i32).into(),
                (size_k as i32).into(),
                (size_n_padded as i32).into(),
            ],
        )
    }

    /// Wave V4A: Vectorized coalesced SM80 INT32 -> BF16 epilogue computing
    /// `output[output_offset + m*size_n + n] = BF16_RN((float(acc[m,n]) * sx[m]) * sw[n])`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rescale_s32_to_bf16(
        &self,
        stream: &Stream<'ctx>,
        acc: &DeviceBuffer<'ctx, i32>,
        sx: &DeviceBuffer<'ctx, f32>,
        sw: &DeviceBuffer<'ctx, f32>,
        output: &DeviceBuffer<'ctx, u16>,
        output_offset: usize,
        size_m: u32,
        size_n: u32,
    ) -> Result<(), ExecutorError> {
        if !self.has_rescale_s32_to_bf16() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {RESCALE_S32_TO_BF16}; rebuild marlin_dense"
            )));
        }
        if size_m == 0 || size_n == 0 {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense s32 rescale shape [{size_m}, {size_n}]"
            )));
        }
        let elems = (size_m as usize)
            .checked_mul(size_n as usize)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("Marlin dense rescale size overflow".to_owned())
            })?;
        let out_end = output_offset.checked_add(elems).ok_or_else(|| {
            ExecutorError::InvalidPackage("Marlin dense rescale output offset overflow".to_owned())
        })?;
        if acc.len() < elems {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense rescale acc scratch too small: need {elems}, have {}",
                acc.len()
            )));
        }
        if sx.len() < size_m as usize {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense rescale sx scratch too small: need {size_m}, have {}",
                sx.len()
            )));
        }
        if sw.len() < size_n as usize {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense rescale sw scratch too small: need {size_n}, have {}",
                sw.len()
            )));
        }
        if out_end > output.len() {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense rescale output too small: need {out_end}, have {}",
                output.len()
            )));
        }
        let grid_x = size_n.div_ceil(1024);
        self.launch_preprocess(
            stream,
            RESCALE_S32_TO_BF16,
            LaunchConfig::new([grid_x, size_m, 1], [256, 1, 1], 0),
            &[
                acc.as_arg(),
                sx.as_arg(),
                sw.as_arg(),
                output.as_arg_at(output_offset)?,
                (size_m as i32).into(),
                (size_n as i32).into(),
            ],
        )
    }

    /// Quantizes a device-resident BF16 `[size_n, size_k]` weight into row-major
    /// signed int8 `[size_n, size_k]` and per-row FP32 scales `[size_n]` on the GPU
    /// (zero host round-trip, zero Marlin repacking).
    pub fn quantize_bf16_rows_to_i8(
        &self,
        stream: &Stream<'ctx>,
        weight: &DeviceBuffer<'ctx, u16>,
        size_n: usize,
        size_k: usize,
    ) -> Result<(DeviceBuffer<'ctx, i8>, DeviceBuffer<'ctx, f32>), ExecutorError> {
        if !self.has_quantize_bf16_rows() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {QUANTIZE_BF16_ROWS}; rebuild marlin_dense"
            )));
        }
        if size_n == 0
            || size_k == 0
            || !size_k.is_multiple_of(16)
            || size_n > i32::MAX as usize
            || size_k > i32::MAX as usize
            || size_n.checked_mul(size_k) != Some(weight.len())
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense BF16 quantization inputs [{size_n}, {size_k}] for buffer of {} elements",
                weight.len()
            )));
        }
        let quantized = self.context.allocate::<i8>(weight.len())?;
        let scales = self.context.allocate::<f32>(size_n)?;
        self.launch_preprocess(
            stream,
            QUANTIZE_BF16_ROWS,
            LaunchConfig::one_dimensional(size_n as u32, 128),
            &[
                weight.as_arg(),
                quantized.as_arg(),
                scales.as_arg(),
                (size_n as i32).into(),
                (size_k as i32).into(),
            ],
        )?;
        Ok((quantized, scales))
    }

    /// Quantizes a device-resident BF16 [N, K] weight and installs its
    /// Marlin weight and scales under the suffixed names used by repack_tensor.
    pub fn quantize_and_repack_bf16_tensor(
        &self,
        stream: &Stream<'ctx>,
        tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
        weight: &DeviceBuffer<'ctx, u16>,
        weight_name: &str,
        scale_name: &str,
        size_n: usize,
        size_k: usize,
    ) -> Result<(), ExecutorError> {
        if !self.has_quantize_bf16_rows() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin dense kernel set is missing {QUANTIZE_BF16_ROWS}; rebuild marlin_dense"
            )));
        }
        if size_n == 0
            || size_k == 0
            || !size_k.is_multiple_of(16)
            || size_n > i32::MAX as usize
            || padded_n(size_n).saturating_mul(size_k) > i32::MAX as usize
            || weight.len() != size_n * size_k
            || weight_name == scale_name
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid Marlin dense BF16 quantization inputs for {weight_name} [{size_n}, {size_k}]"
            )));
        }
        let (quantized, scales) = self.quantize_bf16_rows_to_i8(stream, weight, size_n, size_k)?;

        let mut staging = HashMap::from([
            (weight_name.to_owned(), TensorBuffer::I8(quantized)),
            (scale_name.to_owned(), TensorBuffer::F32(scales)),
        ]);
        self.repack_tensor(
            stream,
            &mut staging,
            weight_name,
            scale_name,
            size_n,
            size_k,
        )?;
        for name in [weight_name, scale_name] {
            let key = format!("{name}{REPACKED_SUFFIX}");
            let repacked = staging.remove(&key).unwrap();
            tensors.insert(key, repacked);
        }
        Ok(())
    }

    /// Repacks one `[size_n, size_k]` int8 weight and its FP32
    /// per-row scales into Marlin's layout under [`REPACKED_SUFFIX`]
    /// names. The originals are untouched. `size_k` must be a multiple
    /// of 16 (Marlin's K tile); N is padded to 128 by the pack and
    /// scale-permute kernels.
    pub fn repack_tensor(
        &self,
        stream: &Stream<'ctx>,
        tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
        weight_name: &str,
        scale_name: &str,
        size_n: usize,
        size_k: usize,
    ) -> Result<(), ExecutorError> {
        if !size_k.is_multiple_of(16) || size_k == 0 || size_n == 0 {
            return Err(ExecutorError::InvalidPackage(format!(
                "Marlin dense repack needs K a nonzero multiple of 16, got [{size_n}, {size_k}]"
            )));
        }
        let weight = share_i8(tensors, weight_name)?;
        let scales = share_f32(tensors, scale_name)?;
        let padded = padded_n(size_n);
        let packed_words = size_k / 4 * padded;
        let packed = self.context.allocate::<u32>(packed_words)?;
        let weight_out = self.context.allocate::<u8>(padded * size_k)?;
        let scales_out = self.context.allocate::<u16>(padded)?;

        self.launch_preprocess(
            stream,
            "marlin_dense_pack_u8",
            LaunchConfig::one_dimensional(packed_words.div_ceil(256) as u32, 256),
            &[
                weight.as_arg(),
                packed.as_arg(),
                (size_n as i32).into(),
                (size_k as i32).into(),
                (padded as i32).into(),
            ],
        )?;
        self.launch_preprocess(
            stream,
            "marlin_dense_repack_u8",
            LaunchConfig::new([self.sms as u32, 1, 1], [256, 1, 1], REPACK_SHARED_BYTES),
            &[
                packed.as_arg(),
                weight_out.as_arg(),
                (size_k as i32).into(),
                (padded as i32).into(),
            ],
        )?;
        self.launch_preprocess(
            stream,
            "marlin_dense_permute_scales",
            LaunchConfig::one_dimensional(padded.div_ceil(256) as u32, 256),
            &[
                scales.as_arg(),
                scales_out.as_arg(),
                (size_n as i32).into(),
                (padded as i32).into(),
            ],
        )?;
        stream.synchronize()?;
        drop(packed);
        tensors.insert(
            format!("{weight_name}{REPACKED_SUFFIX}"),
            TensorBuffer::U8(weight_out),
        );
        tensors.insert(
            format!("{scale_name}{REPACKED_SUFFIX}"),
            TensorBuffer::Bf16(scales_out),
        );
        Ok(())
    }

    fn launch_zero<T: crate::cuda::Element>(
        &self,
        stream: &Stream<'ctx>,
        buffer: &DeviceBuffer<'ctx, T>,
    ) -> Result<(), ExecutorError> {
        self.launch_preprocess(
            stream,
            "marlin_zero_i32",
            LaunchConfig::one_dimensional(buffer.len().div_ceil(256) as u32, 256),
            &[buffer.as_arg(), (buffer.len() as i32).into()],
        )
    }

    fn launch_preprocess(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        config: LaunchConfig,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.preprocess_specs[name];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        stream.launch(&self.functions[name], config, arguments)?;
        Ok(())
    }
}

fn aux_locks_elements(sms: i32) -> usize {
    (sms as usize * 4).max(64)
}

fn c_tmp_elements(sms: i32, tiles: MarlinDenseTiles, fast_decode: bool) -> usize {
    let rows = match tiles {
        MarlinDenseTiles::Narrow => MAX_M,
        MarlinDenseTiles::Wide => WIDE_M,
    };
    let base = sms as usize * rows as usize * 256;
    if fast_decode {
        // Multi-CTA fast-decode launches up to sms * 4 CTAs at m8 (tb_m = 16, tb_n <= 256).
        base.max(sms as usize * 4 * MAX_M as usize * 256)
    } else {
        base
    }
}

fn fast_decode_ctas_per_sm(
    spec: &KernelSpec,
    registers: i32,
    sms: i32,
    max_shared: i32,
    prob_n: u32,
    prob_k: u32,
) -> Option<u32> {
    let thread_k = spec.constexprs["THREAD_K"];
    let thread_n = spec.constexprs["THREAD_N"];
    let threads = spec.constexprs["THREADS"];
    if !prob_k.is_multiple_of(thread_k) || !prob_n.is_multiple_of(thread_n) {
        return None;
    }
    let cache = spec.shared_memory_bytes;
    if cache as i32 > max_shared - 512 {
        return None;
    }
    // SM80 allocates registers in units of 256 per warp (8 per thread) out of 65,536 per SM
    // and dynamic shared memory in 1024-byte blocks out of max_shared (166,912 B on SM80).
    let regs_per_thread = (registers.max(1) as u32).next_multiple_of(8);
    let reg_limit = 65_536 / (regs_per_thread * threads);
    let smem_granule = cache.next_multiple_of(1024).max(1024);
    let smem_limit = (max_shared as u32) / smem_granule;
    // Cap at 4 CTAs/SM so grid = sms * allow <= sms * 4, matching locks and c_tmp bounds.
    let mut allow = reg_limit.min(smem_limit).clamp(1, 4);
    // Keep at least 4 (N, K) tiles per CTA on average so Stream-K barrier overhead stays low.
    let total_tiles = (prob_n / thread_n).saturating_mul(prob_k / thread_k);
    let work_allow = (total_tiles / (4 * sms as u32)).max(1);
    allow = allow.min(work_allow).max(1);
    Some(allow)
}

fn select_sk4_decode<'a, 'ctx>(
    sk4_gemm: Option<&'a KernelSpec>,
    functions: &'a HashMap<String, Function<'ctx>>,
    max_shared: i32,
    prob_n: u32,
) -> Option<MarlinDenseLaunch<'a, 'ctx>> {
    let spec = sk4_gemm?;
    if spec.shared_memory_bytes as i32 > max_shared - 512 {
        return None;
    }
    Some(MarlinDenseLaunch {
        spec,
        function: &functions[&spec.name],
        grid: (prob_n / 64) * SK4_SPLIT_K,
        shared_memory: spec.shared_memory_bytes,
    })
}

fn select_n32_decode<'a, 'ctx>(
    n32_gemms: &'a [KernelSpec],
    functions: &'a HashMap<String, Function<'ctx>>,
    max_shared: i32,
    prob_m: u32,
    prob_n: u32,
) -> Option<MarlinDenseLaunch<'a, 'ctx>> {
    let target = if prob_m <= 8 {
        "marlin_dense_u8_m8_k128_n32_t128_s3"
    } else if prob_m <= 16 {
        "marlin_dense_u8_m16_k128_n32_t128_s3"
    } else if prob_m <= 32 {
        "marlin_dense_u8_m32_k128_n32_t128_s3"
    } else {
        return None;
    };
    let spec = n32_gemms.iter().find(|spec| spec.name == target)?;
    if spec.shared_memory_bytes as i32 > max_shared - 512 {
        return None;
    }
    Some(MarlinDenseLaunch {
        spec,
        function: &functions[&spec.name],
        grid: prob_n / 32,
        shared_memory: spec.shared_memory_bytes,
    })
}

fn fast_decode_grid(
    spec: &KernelSpec,
    registers: i32,
    sms: i32,
    max_shared: i32,
    prob_n: u32,
    prob_k: u32,
) -> Option<u32> {
    let thread_n = spec.constexprs["THREAD_N"];
    if thread_n == 32 && !prob_n.is_multiple_of(64) {
        return None;
    }
    if spec.name == SK4_DECODE_GEMM_NAME {
        if !prob_n.is_multiple_of(64)
            || prob_k < 512
            || !prob_k.is_multiple_of(128)
            || spec.shared_memory_bytes as i32 > max_shared - 512
        {
            return None;
        }
        return Some((prob_n / 64) * SK4_SPLIT_K);
    }
    let allow = fast_decode_ctas_per_sm(spec, registers, sms, max_shared, prob_n, prob_k)?;
    let n_tiles = prob_n / thread_n;
    let sms_u32 = sms as u32;
    let max_grid = sms_u32 * allow;
    if thread_n == 32 {
        // Zero-lock N=32 kernel assigns whole 32-column slices without Stream-K split-K.
        return Some(n_tiles.min(max_grid).max(1));
    }
    // Empirical SM80 CMP 170HX CUDA-graph ring sizing:
    // - Narrow N (n_tiles < sms, e.g. gdn_out/qsa_out N=2560 -> 40 N64 tiles): cap at 1 CTA/SM
    //   so Stream-K does not explode into 7-15x serial spin-lock reductions.
    // - Mid-wide N (sms <= n_tiles <= max_grid, e.g. qkvz N=16384 -> 256, qsa_qkv N=13952 -> 218):
    //   launch exact n_tiles CTAs so every CTA owns one full N-tile across K with zero split-K locks.
    // - Huge N (n_tiles > max_grid, e.g. draft_head/lm_head): launch full max_grid = sms * allow.
    let grid = if n_tiles < sms_u32 {
        sms_u32
    } else if n_tiles <= max_grid {
        n_tiles
    } else {
        max_grid
    };
    Some(grid)
}

/// Upper bound on `(c_tmp_f32_elements, locks_i32_elements)` touched by a Stream-K
/// `Marlin` kernel (`kernels/marlin_dense/marlin_template.h`) for a launch of `grid` CTAs.
///
/// Each active Stream-K conflict slot uses one `locks[locks_off]` entry and `tb_m * tb_n`
/// FP32 elements (`tb_m = 16 * M_BLOCKS`, `tb_n = THREAD_N`) in `C_tmp`, with `locks_off`
/// strictly bounded by `min(parallel * (prob_n / tb_n), grid)`.
fn stream_k_workspace_needed(
    spec: &KernelSpec,
    grid: u32,
    prob_m: u32,
    prob_n: u32,
) -> (usize, usize) {
    let m_blocks = spec.constexprs["M_BLOCKS"];
    let m_block_8 = spec.constexprs["M_BLOCK_8"];
    let tb_m = 16 * m_blocks;
    let tb_n = spec.constexprs["THREAD_N"];
    let m_block_size = if m_block_8 != 0 { 8 } else { tb_m };
    let parallel = if prob_m > m_block_size {
        prob_m / m_block_size
    } else {
        1
    };
    let n_tiles = prob_n / tb_n;
    let global_mn_tiles = (parallel as usize).saturating_mul(n_tiles as usize);
    let slots = global_mn_tiles.min(grid as usize);
    let c_tmp_elems = slots
        .saturating_mul(tb_m as usize)
        .saturating_mul(tb_n as usize);
    (c_tmp_elems, slots)
}

#[allow(clippy::too_many_arguments)]
fn select_fast_decode<'a, 'ctx>(
    configs: &'a [DenseGemmConfig],
    functions: &'a HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    c_tmp_len: usize,
    locks_len: usize,
    forced: Option<&str>,
    prob_m: u32,
    prob_n: u32,
    prob_k: u32,
) -> Result<MarlinDenseLaunch<'a, 'ctx>, ExecutorError> {
    let try_name = |name: &str| -> Option<MarlinDenseLaunch<'a, 'ctx>> {
        let cfg = configs.iter().find(|cfg| cfg.spec.name == name)?;
        let grid = fast_decode_grid(&cfg.spec, cfg.registers, sms, max_shared, prob_n, prob_k)?;
        if name == SK4_DECODE_GEMM_NAME {
            let n_tiles = (prob_n / 64) as usize;
            if c_tmp_len < n_tiles * SK4_SPLIT_K as usize * 8 * 64 || locks_len < n_tiles {
                return None;
            }
        } else if !N32_DECODE_GEMM_NAMES.contains(&name) {
            let (need_c_tmp, need_locks) =
                stream_k_workspace_needed(&cfg.spec, grid, prob_m, prob_n);
            if c_tmp_len < need_c_tmp || locks_len < need_locks {
                return None;
            }
        }
        Some(MarlinDenseLaunch {
            spec: &cfg.spec,
            function: &functions[&cfg.spec.name],
            grid,
            shared_memory: cfg.spec.shared_memory_bytes,
        })
    };
    if let Some(name) = forced
        && let Some(launch) = try_name(name)
    {
        return Ok(launch);
    }
    // Empirical SM80 CMP 170HX CUDA-graph winners by output width:
    // - lm_head (N >= 131072): k128_n128_t256 at 2 CTAs/SM with exact 82,944 B smem (93.3% HBM).
    // - draft_head (32768 <= N < 131072): k64_n128_t128 at 3 CTAs/SM with exact 41,984 B smem.
    // - qkvz / qsa_qkv (N/64 >= sms): k128_n64_t128_s3 at exact zero-lock grid = N/64 (256 / 218).
    // - gdn_out / qsa_out (N/64 < sms): k128_n64_t128 at 1 CTA/SM (74 CTAs, exact smem).
    let order: &[&str] = if prob_n >= 131_072 {
        &[
            "marlin_dense_u8_m8_k128_n128_t256",
            "marlin_dense_u8_m8_k128_n64_t128_s3",
            "marlin_dense_u8_m8_k64_n128_t128_s3",
            "marlin_dense_u8_m8_k64_n128_t128",
            "marlin_dense_u8_m8_k64_n256_t128_s3",
            "marlin_dense_u8_m8_k64_n64_t128_s3",
            "marlin_dense_u8_m8_k128_n64_t128",
        ]
    } else if prob_n >= 32_768 {
        &[
            "marlin_dense_u8_m8_k64_n128_t128",
            "marlin_dense_u8_m8_k64_n128_t128_s3",
            "marlin_dense_u8_m8_k128_n64_t128_s3",
            "marlin_dense_u8_m8_k128_n128_t256",
            "marlin_dense_u8_m8_k64_n256_t128_s3",
            "marlin_dense_u8_m8_k64_n64_t128_s3",
            "marlin_dense_u8_m8_k128_n64_t128",
        ]
    } else if prob_n / 64 >= sms as u32 {
        &[
            "marlin_dense_u8_m8_k128_n64_t128_s3",
            "marlin_dense_u8_m8_k128_n64_t128",
            "marlin_dense_u8_m8_k64_n128_t128_s3",
            "marlin_dense_u8_m8_k64_n128_t128",
            "marlin_dense_u8_m8_k64_n256_t128_s3",
            "marlin_dense_u8_m8_k64_n64_t128_s3",
            "marlin_dense_u8_m8_k128_n128_t256",
        ]
    } else {
        &[
            "marlin_dense_u8_m8_k128_n64_t128",
            "marlin_dense_u8_m8_k128_n128_t256",
            "marlin_dense_u8_m8_k128_n64_t128_s3",
            "marlin_dense_u8_m8_k64_n128_t128",
            "marlin_dense_u8_m8_k64_n64_t128_s3",
            "marlin_dense_u8_m8_k64_n128_t128_s3",
            "marlin_dense_u8_m8_k64_n256_t128_s3",
        ]
    };
    for &name in order {
        if let Some(launch) = try_name(name) {
            return Ok(launch);
        }
    }
    Err(ExecutorError::Manifest(format!(
        "no Marlin dense fast-decode config supports M={prob_m} N={prob_n} K={prob_k}"
    )))
}

#[allow(clippy::too_many_arguments)]
fn batch_decode_grid(
    spec: &KernelSpec,
    registers: i32,
    sms: i32,
    max_shared: i32,
    c_tmp_len: usize,
    locks_len: usize,
    prob_m: u32,
    prob_n: u32,
    prob_k: u32,
) -> Option<(u32, u32)> {
    let allow = fast_decode_ctas_per_sm(spec, registers, sms, max_shared, prob_n, prob_k)?;
    let thread_n = spec.constexprs["THREAD_N"];
    let tb_m = 16 * spec.constexprs["M_BLOCKS"];
    let n_tiles = prob_n / thread_n;
    let sms_u32 = sms as u32;
    let slot_elems = (tb_m as usize).saturating_mul(thread_n as usize);
    let max_slots = (c_tmp_len / slot_elems.max(1)).min(locks_len);
    let max_allow = (max_slots / (sms as usize).max(1)) as u32;
    let effective_allow = allow.min(max_allow).max(1);
    let max_grid = sms_u32 * effective_allow;
    let grid = if n_tiles < sms_u32 {
        sms_u32
    } else if n_tiles <= max_grid {
        n_tiles
    } else {
        max_grid
    };
    let (need_c_tmp, need_locks) = stream_k_workspace_needed(spec, grid, prob_m, prob_n);
    if c_tmp_len < need_c_tmp || locks_len < need_locks {
        return None;
    }
    Some((grid, effective_allow))
}

#[allow(clippy::too_many_arguments)]
fn select_batch_decode<'a, 'ctx>(
    configs: &'a [DenseGemmConfig],
    functions: &'a HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    c_tmp_len: usize,
    locks_len: usize,
    prob_m: u32,
    prob_n: u32,
    prob_k: u32,
) -> Result<MarlinDenseLaunch<'a, 'ctx>, ExecutorError> {
    let m_blocks = prob_m.div_ceil(16);
    // 1. Narrow-N (gdn_out/qsa_out/mtp.fc: N=2560 -> 40 tiles < 74 SMs):
    //    coalesced Split-K=4 3-stage m16/m32/m48 tiles (160 CTAs, <= 62 KiB smem, 0 B extra VRAM).
    //    Empirical CMP 170HX prune (2026-11-30): m64_s3_sk4 regressed 1.667x at M=64
    //    (59.7 us vs 35.8 us legacy m64_k128_n64_t128), so keep SK4 strictly for m16..=m48.
    if (1..=3).contains(&m_blocks)
        && prob_n >= 1024
        && prob_n / 64 < sms as u32
        && prob_n.is_multiple_of(64)
        && prob_k >= 512
        && prob_k.is_multiple_of(128)
    {
        let sk4_name = BATCH_DECODE_SK4_GEMM_NAMES[(m_blocks - 1) as usize];
        let sk4_n_tiles = (prob_n / 64) as usize;
        let sk4_c_tmp_needed = sk4_n_tiles * SK4_SPLIT_K as usize * (16 * m_blocks as usize) * 64;
        if c_tmp_len >= sk4_c_tmp_needed
            && locks_len >= sk4_n_tiles
            && let Some(cfg) = configs.iter().find(|cfg| cfg.spec.name == sk4_name)
            && cfg.spec.shared_memory_bytes as i32 <= max_shared - 512
        {
            return Ok(MarlinDenseLaunch {
                spec: &cfg.spec,
                function: &functions[&cfg.spec.name],
                grid: (prob_n / 64) * SK4_SPLIT_K,
                shared_memory: cfg.spec.shared_memory_bytes,
            });
        }
    }

    let try_name = |name: &str, min_allow: u32| -> Option<MarlinDenseLaunch<'a, 'ctx>> {
        let cfg = configs.iter().find(|cfg| cfg.spec.name == name)?;
        let (grid, allow) = batch_decode_grid(
            &cfg.spec,
            cfg.registers,
            sms,
            max_shared,
            c_tmp_len,
            locks_len,
            prob_m,
            prob_n,
            prob_k,
        )?;
        if allow < min_allow {
            return None;
        }
        Some(MarlinDenseLaunch {
            spec: &cfg.spec,
            function: &functions[&cfg.spec.name],
            grid,
            shared_memory: cfg.spec.shared_memory_bytes,
        })
    };

    // 2. Huge N (lm_head N >= 131072): prefer 256-thread wide tile ONLY if smem+regs fit >=2 CTAs/SM
    //    (e.g. m16_k128_n128_t256 at 82,944 B -> 148 CTAs), otherwise 3-stage k64_n128_t128_s3 (or m64 k64_n128).
    if prob_n >= 131_072 {
        let wide_t256 = match m_blocks {
            1 => "marlin_dense_u8_m16_k128_n128_t256",
            2 => "marlin_dense_u8_m32_k64_n256_t256",
            3 => "marlin_dense_u8_m48_k64_n256_t256",
            _ => "marlin_dense_u8_m64_k64_n256_t256",
        };
        if let Some(launch) = try_name(wide_t256, 2) {
            return Ok(launch);
        }
    }

    // 3. Multi-CTA exact-smem priority order by M-tile and output width:
    //    - Mid-wide (qsa_qkv_idx N=13952 -> grid=109, in_proj_qkvz N=16384 -> grid=128) & huge N:
    //      3-stage k64_n128_t128_s3 (m16/m32/m48) or k64_n128_t128 (m64) -> zero-lock 2-4 CTAs/SM.
    //    - Remaining narrow-N fallback (m64, small K, or tight aux_c_tmp): k128_n64 / k64_n128_s3.
    let narrow_n = prob_n / 128 < sms as u32;
    let order: &[&str] = match (m_blocks, narrow_n) {
        (1, false) => &[
            "marlin_dense_u8_m16_k64_n128_t128_s3",
            "marlin_dense_u8_m16_k64_n128_t128",
            "marlin_dense_u8_m16_k128_n128_t256",
            "marlin_dense_u8_m16_k128_n64_t128",
        ],
        (1, true) => &[
            "marlin_dense_u8_m16_k64_n128_t128_s3",
            "marlin_dense_u8_m16_k128_n64_t128",
            "marlin_dense_u8_m16_k64_n128_t128",
            "marlin_dense_u8_m16_k128_n128_t256",
        ],
        (2, false) => &[
            "marlin_dense_u8_m32_k64_n128_t128_s3",
            "marlin_dense_u8_m32_k64_n128_t128",
            "marlin_dense_u8_m32_k64_n256_t256",
            "marlin_dense_u8_m32_k128_n64_t128",
        ],
        (2, true) => &[
            "marlin_dense_u8_m32_k64_n128_t128_s3",
            "marlin_dense_u8_m32_k128_n64_t128",
            "marlin_dense_u8_m32_k64_n128_t128",
            "marlin_dense_u8_m32_k64_n256_t256",
        ],
        (3, false) => &[
            "marlin_dense_u8_m48_k64_n128_t128_s3",
            "marlin_dense_u8_m48_k64_n128_t128",
            "marlin_dense_u8_m48_k64_n256_t256",
            "marlin_dense_u8_m48_k128_n64_t128",
        ],
        (3, true) => &[
            "marlin_dense_u8_m48_k64_n128_t128_s3",
            "marlin_dense_u8_m48_k128_n64_t128",
            "marlin_dense_u8_m48_k64_n128_t128",
            "marlin_dense_u8_m48_k64_n256_t256",
        ],
        // Empirical A100 SM80 prune (2026-11-30): marlin_dense_u8_m64_k64_n128_t128_s3
        // processes two sequential N64 panels over the full K loop (125.5 us vs 50.5 us
        // legacy m64 on in_proj_qkvz, 125.2 us vs 45.8 us on qsa_qkv_idx; 2.48x-2.73x slower).
        // Prefer the legacy m64 wide tiles first and keep m64_s3 only as last fallback.
        (_, false) => &[
            "marlin_dense_u8_m64_k64_n128_t128",
            "marlin_dense_u8_m64_k64_n256_t256",
            "marlin_dense_u8_m64_k128_n64_t128",
            "marlin_dense_u8_m64_k64_n128_t128_s3",
        ],
        (_, true) => &[
            "marlin_dense_u8_m64_k128_n64_t128",
            "marlin_dense_u8_m64_k64_n128_t128",
            "marlin_dense_u8_m64_k64_n256_t256",
            "marlin_dense_u8_m64_k64_n128_t128_s3",
        ],
    };
    for &name in order {
        if let Some(launch) = try_name(name, 1) {
            return Ok(launch);
        }
    }
    Err(ExecutorError::Manifest(format!(
        "no Marlin dense batch-decode config supports M={prob_m} N={prob_n} K={prob_k}"
    )))
}

/// Upstream `thread_m_blocks` for one call: `min(ceil(M / 16), 4)`.
/// A call above 64 rows runs `M / 64` parallel 64-row slots, which
/// drops rows unless M is a whole number of slots, so it gets `None`.
fn thread_m_blocks(prob_m: u32) -> Option<u32> {
    match prob_m {
        0 => None,
        1..=WIDE_M => Some(prob_m.div_ceil(16)),
        _ if prob_m.is_multiple_of(WIDE_M) => Some(WIDE_M / 16),
        _ => None,
    }
}

fn select_config(
    gemms: &[KernelSpec],
    sms: i32,
    max_shared: i32,
    prob_m: u32,
    prob_n: u32,
    prob_k: u32,
) -> Result<&KernelSpec, ExecutorError> {
    let Some(m_blocks) = thread_m_blocks(prob_m) else {
        return Err(ExecutorError::Manifest(format!(
            "Marlin dense covers M=1..={WIDE_M} or multiples of {WIDE_M} per call, got M={prob_m}"
        )));
    };
    let m8 = u32::from(prob_m <= 8);
    let valid = |spec: &KernelSpec| {
        spec.constexprs["M_BLOCK_8"] == m8
            && spec.constexprs["M_BLOCKS"] == m_blocks
            && prob_k.is_multiple_of(spec.constexprs["THREAD_K"])
            && prob_n.is_multiple_of(spec.constexprs["THREAD_N"])
            && spec.shared_memory_bytes as i32 <= max_shared - 512
    };
    let mut selected = gemms.iter().find(|spec| valid(spec));
    if let Some(spec) = selected {
        let work = prob_n / spec.constexprs["THREAD_N"] * prob_m.div_ceil(16 * m_blocks) * 4;
        if work <= sms as u32
            && let Some(narrow) = gemms
                .iter()
                .find(|spec| valid(spec) && spec.constexprs["THREAD_N"] == 64)
        {
            selected = Some(narrow);
        }
    }
    selected.ok_or_else(|| {
        ExecutorError::Manifest(format!(
            "no Marlin dense config supports M={prob_m} N={prob_n} K={prob_k}"
        ))
    })
}

fn share_i8<'ctx>(
    tensors: &HashMap<String, TensorBuffer<'ctx>>,
    name: &str,
) -> Result<DeviceBuffer<'ctx, i8>, ExecutorError> {
    match tensors.get(name) {
        Some(TensorBuffer::I8(buffer)) => Ok(buffer.share()),
        _ => Err(ExecutorError::MissingTensor(name.to_owned())),
    }
}

fn share_f32<'ctx>(
    tensors: &HashMap<String, TensorBuffer<'ctx>>,
    name: &str,
) -> Result<DeviceBuffer<'ctx, f32>, ExecutorError> {
    match tensors.get(name) {
        Some(TensorBuffer::F32(buffer)) => Ok(buffer.share()),
        _ => Err(ExecutorError::MissingTensor(name.to_owned())),
    }
}

fn validate_gemm_config(spec: &KernelSpec, max_shared: i32) -> Result<(), ExecutorError> {
    let thread_k = spec.constexprs["THREAD_K"];
    let thread_n = spec.constexprs["THREAD_N"];
    let threads = spec.constexprs["THREADS"];
    let m_blocks = spec.constexprs.get("M_BLOCKS").copied().unwrap_or(0);
    let is_n32 = N32_DECODE_GEMM_NAMES.contains(&spec.name.as_str());
    let is_sk4 = spec.name == SK4_DECODE_GEMM_NAME;
    let is_batch = BATCH_DECODE_GEMM_NAMES.contains(&spec.name.as_str());
    let expected_stages =
        if FAST_DECODE_GEMM_NAMES.contains(&spec.name.as_str()) || is_n32 || is_sk4 || is_batch {
            FAST_DECODE_STAGES
        } else {
            STAGES
        };
    let fast_shape_ok = match fast_decode_expected_shape(&spec.name) {
        Some((exp_k, exp_n, exp_t)) => {
            thread_k == exp_k
                && thread_n == exp_n
                && threads == exp_t
                && spec.constexprs["M_BLOCK_8"] == 1
                && m_blocks == 1
        }
        None => true,
    };
    let n32_shape_ok = match n32_decode_expected_shape(&spec.name) {
        Some((exp_k, exp_n, exp_t, exp_m8, exp_mb)) => {
            thread_k == exp_k
                && thread_n == exp_n
                && threads == exp_t
                && spec.constexprs["M_BLOCK_8"] == exp_m8
                && m_blocks == exp_mb
        }
        None => true,
    };
    let sk4_shape_ok = match sk4_decode_expected_shape(&spec.name) {
        Some((exp_k, exp_n, exp_t, exp_m8, exp_mb)) => {
            thread_k == exp_k
                && thread_n == exp_n
                && threads == exp_t
                && spec.constexprs["M_BLOCK_8"] == exp_m8
                && m_blocks == exp_mb
        }
        None => true,
    };
    let batch_shape_ok = match batch_decode_expected_shape(&spec.name) {
        Some((exp_k, exp_n, exp_t, exp_m8, exp_mb)) => {
            thread_k == exp_k
                && thread_n == exp_n
                && threads == exp_t
                && spec.constexprs["M_BLOCK_8"] == exp_m8
                && m_blocks == exp_mb
        }
        None => true,
    };
    let valid_thread_n = if is_n32 {
        thread_n == 32
    } else {
        (64..=256).contains(&thread_n)
    };
    if spec.constexprs["PER_CHANNEL"] != 1
        || spec.constexprs["STAGES"] != expected_stages
        || spec.constexprs["M_BLOCK_8"] > 1
        || !(1..=4).contains(&m_blocks)
        || (m_blocks > 1 && spec.constexprs["M_BLOCK_8"] != 0)
        || spec.num_warps * 32 != threads
        || thread_k < 64
        || !valid_thread_n
        || threads < 128
        || !fast_shape_ok
        || !n32_shape_ok
        || !sk4_shape_ok
        || !batch_shape_ok
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid Marlin dense config for {}",
            spec.name
        )));
    }
    let cache = kernel_cache_size_stages(thread_k, thread_n, m_blocks, expected_stages);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong Marlin dense shared-memory size for {}",
            spec.name
        )));
    }
    Ok(())
}

/// Upstream `get_kernel_cache_size` for BF16 activations, 8-bit
/// weights (pack factor 4), group_size -1, `m_blocks` 16-row M tiles.
#[cfg_attr(not(test), allow(dead_code))]
fn kernel_cache_size(thread_k: u32, thread_n: u32, m_blocks: u32) -> u32 {
    kernel_cache_size_stages(thread_k, thread_n, m_blocks, STAGES)
}

fn kernel_cache_size_stages(thread_k: u32, thread_n: u32, m_blocks: u32, stages: u32) -> u32 {
    cache_bytes(thread_k, thread_n, m_blocks, stages, 8)
}

fn cache_bytes(thread_k: u32, thread_n: u32, m_blocks: u32, stages: u32, bits: u32) -> u32 {
    let tb_m = 16 * m_blocks;
    let sh_b = stages * thread_k * thread_n * bits / 8;
    let sh_a = stages * tb_m * thread_k * 2;
    let sh_red = tb_m * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    let sh_s = thread_n * 2 * stages;
    tmp + sh_a + sh_s
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if U4_PREPROCESS.contains(&spec.name.as_str()) {
        let (warps, shared) = if spec.name == REPACK_U4 {
            (8, REPACK_SHARED_BYTES / 2)
        } else {
            (4, 0)
        };
        if spec.entry_symbol != spec.name
            || spec.num_warps != warps
            || spec.shared_memory_bytes != shared
            || spec.grid != Grid::parse("(1, 1, 1)")?
        {
            return Err(ExecutorError::Manifest(format!(
                "invalid launch config for {}",
                spec.name
            )));
        }
    }
    let expected: &[(&str, &str)] = if is_gemm_name(&spec.name) {
        &[
            ("A", "*bf16"),
            ("B", "*u8"),
            ("C", "*bf16"),
            ("C_tmp", "*fp32"),
            ("b_bias", "*bf16"),
            ("a_scales", "*fp32"),
            ("scales", "*bf16"),
            ("global_scale", "*fp32"),
            ("zp", "*u8"),
            ("prob_m", "i32"),
            ("prob_n", "i32"),
            ("prob_k", "i32"),
            ("lda", "i32"),
            ("locks", "*i32"),
            ("has_bias", "i32"),
            ("use_atomic_add", "i32"),
            ("use_fp32_reduce", "i32"),
            ("max_shared_mem", "i32"),
        ]
    } else {
        match spec.name.as_str() {
            "marlin_dense_pack_u8" => &[
                ("input", "*i8"),
                ("output", "*u32"),
                ("size_n", "i32"),
                ("size_k", "i32"),
                ("size_n_padded", "i32"),
            ],
            QUANTIZE_U4 => &[
                ("x", "*bf16"),
                ("q_packed", "*u32"),
                ("scales_bf16", "*bf16"),
                ("rows", "i32"),
                ("cols", "i32"),
            ],
            GATHER_U4 => &[
                ("x", "*bf16"),
                ("q_packed", "*u32"),
                ("scales_bf16", "*bf16"),
                ("ids", "*i32"),
                ("rows", "i32"),
                ("cols", "i32"),
            ],
            "marlin_dense_repack_u8" | REPACK_U4 => &[
                ("input", "*u32"),
                ("output", "*u32"),
                ("size_k", "i32"),
                ("size_n", "i32"),
            ],
            "marlin_dense_permute_scales" => &[
                ("input", "*fp32"),
                ("output", "*bf16"),
                ("size_n", "i32"),
                ("size_n_padded", "i32"),
            ],
            "marlin_zero_i32" => &[("values", "*i32"), ("count", "i32")],
            QUANTIZE_BF16_ROWS => {
                if spec.entry_symbol != spec.name
                    || spec.num_warps != 4
                    || spec.shared_memory_bytes != 0
                    || spec.grid != Grid::parse("(N, 1, 1)")?
                {
                    return Err(ExecutorError::Manifest(format!(
                        "invalid launch config for {QUANTIZE_BF16_ROWS}"
                    )));
                }
                &[
                    ("input", "*bf16"),
                    ("output_q", "*i8"),
                    ("output_scales", "*fp32"),
                    ("size_n", "i32"),
                    ("size_k", "i32"),
                ]
            }
            DEQUANT_BF16 | DEQUANT_U4 => {
                if spec.entry_symbol != spec.name
                    || spec.num_warps != 4
                    || spec.shared_memory_bytes != 0
                    || spec.grid != Grid::parse("(1, 1, 1)")?
                {
                    return Err(ExecutorError::Manifest(format!(
                        "invalid launch config for {DEQUANT_BF16}"
                    )));
                }
                &[
                    ("b_q_weight", "*u8"),
                    ("scales", "*bf16"),
                    ("output", "*bf16"),
                    ("size_n", "i32"),
                    ("size_k", "i32"),
                    ("size_n_padded", "i32"),
                ]
            }
            UNPACK_S8 => {
                if spec.entry_symbol != spec.name
                    || spec.num_warps != 4
                    || spec.shared_memory_bytes != 0
                    || spec.grid != Grid::parse("(1, 1, 1)")?
                {
                    return Err(ExecutorError::Manifest(format!(
                        "invalid launch config for {UNPACK_S8}"
                    )));
                }
                &[
                    ("b_q_weight", "*u8"),
                    ("scales", "*bf16"),
                    ("output_q", "*i8"),
                    ("output_scales", "*fp32"),
                    ("size_n", "i32"),
                    ("size_k", "i32"),
                    ("size_n_padded", "i32"),
                ]
            }
            RESCALE_S32_TO_BF16 => {
                if spec.entry_symbol != spec.name
                    || spec.num_warps != 8
                    || spec.shared_memory_bytes != 0
                    || spec.grid != Grid::parse("(1, 1, 1)")?
                {
                    return Err(ExecutorError::Manifest(format!(
                        "invalid launch config for {RESCALE_S32_TO_BF16}"
                    )));
                }
                &[
                    ("acc", "*i32"),
                    ("sx", "*fp32"),
                    ("sw", "*fp32"),
                    ("output", "*bf16"),
                    ("size_m", "i32"),
                    ("size_n", "i32"),
                ]
            }
            _ => {
                return Err(ExecutorError::Manifest(format!(
                    "unknown Marlin dense kernel {}",
                    spec.name
                )));
            }
        }
    };
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()))
        .collect();
    if actual != expected {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock::{self, Operation};
    use serde_json::json;

    #[test]
    fn bf16_quantization_is_optional_and_repacks_on_device() {
        let directory = super::super::tests::marlin_dense_kernels();
        let manifest_path = directory.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["kernels"].as_array().unwrap().len(), 19);
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let weight = ctx.allocate::<u16>(3 * 16).unwrap();
        let mut tensors = HashMap::from([("q".to_owned(), TensorBuffer::Bf16(weight.share()))]);

        let legacy =
            MarlinDenseBackend::load(&ctx, &stream, &directory.0, MarlinDenseTiles::Narrow)
                .unwrap();
        assert!(!legacy.has_quantize_bf16_rows());
        mock::clear_launches();
        assert!(matches!(
            legacy.quantize_and_repack_bf16_tensor(&stream, &mut tensors, &weight, "q", "s", 3, 16),
            Err(ExecutorError::Manifest(message)) if message.contains(QUANTIZE_BF16_ROWS)
        ));
        assert!(mock::launches().is_empty());

        let entries = manifest["kernels"].as_array_mut().unwrap();
        let digest = entries
            .iter()
            .find(|entry| entry["cubin"] == "repack.cubin")
            .unwrap()["sha256"]
            .clone();
        entries.push(json!({
            "name": QUANTIZE_BF16_ROWS,
            "entry_symbol": "marlin_dense_pack_u8",
            "arguments": [
                {"name": "input", "type": "*bf16"},
                {"name": "output_q", "type": "*i8"},
                {"name": "output_scales", "type": "*fp32"},
                {"name": "size_n", "type": "i32"},
                {"name": "size_k", "type": "i32"}
            ],
            "hidden_arguments": [], "constexprs": {},
            "num_warps": 4, "num_stages": 4, "shared_memory_bytes": 0,
            "grid": "(N, 1, 1)", "cubin": "repack.cubin", "sha256": digest
        }));
        assert_eq!(entries.len(), 20);
        std::fs::write(&manifest_path, manifest.to_string()).unwrap();
        assert!(matches!(
            MarlinDenseBackend::load(&ctx, &stream, &directory.0, MarlinDenseTiles::Narrow),
            Err(ExecutorError::Manifest(message)) if message.contains(QUANTIZE_BF16_ROWS)
        ));

        manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .last_mut()
            .unwrap()["entry_symbol"] = json!(QUANTIZE_BF16_ROWS);
        std::fs::write(&manifest_path, manifest.to_string()).unwrap();
        let backend =
            MarlinDenseBackend::load(&ctx, &stream, &directory.0, MarlinDenseTiles::Narrow)
                .unwrap();
        assert!(backend.has_quantize_bf16_rows());
        mock::clear_launches();
        mock::clear_calls();
        assert!(matches!(
            backend.quantize_and_repack_bf16_tensor(
                &stream,
                &mut tensors,
                &weight,
                "q",
                "s",
                4,
                16
            ),
            Err(ExecutorError::InvalidPackage(_))
        ));
        assert!(mock::calls().is_empty());
        backend
            .quantize_and_repack_bf16_tensor(&stream, &mut tensors, &weight, "q", "s", 3, 16)
            .unwrap();

        let launches = mock::launches();
        assert_eq!(
            launches
                .iter()
                .map(|launch| launch.name.as_str())
                .collect::<Vec<_>>(),
            [
                QUANTIZE_BF16_ROWS,
                "marlin_dense_pack_u8",
                "marlin_dense_repack_u8",
                "marlin_dense_permute_scales",
            ]
        );
        let quantize = &launches[0];
        assert_eq!(quantize.grid, [3, 1, 1]);
        assert_eq!(quantize.block, [128, 1, 1]);
        assert_eq!(quantize.shared_memory_bytes, 0);
        assert_eq!(quantize.arguments[0], weight.address());
        assert_eq!(&quantize.arguments[3..], &[3, 16]);
        assert_eq!(quantize.arguments[1], launches[1].arguments[0]);
        assert_eq!(quantize.arguments[2], launches[3].arguments[0]);
        assert_eq!(&launches[1].arguments[2..], &[3, 16, 128]);
        assert_eq!(&launches[2].arguments[2..], &[16, 128]);
        assert_eq!(&launches[3].arguments[2..], &[3, 128]);
        assert!(
            matches!(&tensors["q"], TensorBuffer::Bf16(buf) if buf.address() == weight.address())
        );
        assert!(matches!(&tensors["q.marlin"], TensorBuffer::U8(buf) if buf.len() == 128 * 16));
        assert!(matches!(&tensors["s.marlin"], TensorBuffer::Bf16(buf) if buf.len() == 128));
        assert_eq!(tensors.len(), 3);
        let calls = mock::calls();
        assert!(!calls.contains(&Operation::CopyDeviceToHost));
        assert!(!calls.contains(&Operation::CopyHostToDevice));
        assert_eq!(
            calls
                .iter()
                .filter(|&&op| op == Operation::MemoryFree)
                .count(),
            3
        );

        // Row-major quantize_bf16_rows_to_i8 launches only QUANTIZE_BF16_ROWS with zero
        // Marlin repacking and zero host copies.
        mock::clear_launches();
        mock::clear_calls();
        let (q_rows, s_rows) = backend
            .quantize_bf16_rows_to_i8(&stream, &weight, 3, 16)
            .unwrap();
        assert_eq!(q_rows.len(), 3 * 16);
        assert_eq!(s_rows.len(), 3);
        let row_launches = mock::launches();
        assert_eq!(row_launches.len(), 1);
        assert_eq!(row_launches[0].name, QUANTIZE_BF16_ROWS);
        assert_eq!(row_launches[0].grid, [3, 1, 1]);
        assert_eq!(row_launches[0].block, [128, 1, 1]);
        assert_eq!(
            row_launches[0].arguments,
            vec![weight.address(), q_rows.address(), s_rows.address(), 3, 16]
        );
        let row_calls = mock::calls();
        assert!(!row_calls.contains(&Operation::CopyDeviceToHost));
        assert!(!row_calls.contains(&Operation::CopyHostToDevice));
    }

    #[test]
    fn cache_sizes_match_vllm_formula() {
        assert_eq!(kernel_cache_size(128, 128, 1), 82_944);
        assert_eq!(kernel_cache_size(64, 128, 1), 41_984);
        assert_eq!(kernel_cache_size(128, 64, 1), 49_664);
        // sh_a and sh_red scale with tb_m = 16 * thread_m_blocks.
        assert_eq!(kernel_cache_size(64, 128, 2), 50_176);
        assert_eq!(kernel_cache_size(64, 256, 4), 100_352);
    }

    #[test]
    fn workspace_and_repack_bytes_are_the_upstream_bounds() {
        // sms=74 (the mock device): locks 74*4 i32 fully counted.
        assert_eq!(
            MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Narrow),
            74 * 16 + 74 * 16 * 256 * 4
        );
        assert_eq!(c_tmp_elements(74, MarlinDenseTiles::Narrow, false), 303_104);
        // Wide tiles reduce up to 64 rows x thread_n 256 per lock slot.
        assert_eq!(
            MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Wide),
            74 * 16 + 74 * 64 * 256 * 4
        );
        // Wave Q18 fast-decode: zero delta when OFF; covers sms*4*16*256 floats when ON
        // (zero extra over Wide).
        assert_eq!(
            MarlinDenseBackend::device_bytes_for(74, MarlinDenseTiles::Narrow, false),
            MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Narrow)
        );
        assert_eq!(
            MarlinDenseBackend::device_bytes_for(74, MarlinDenseTiles::Narrow, true),
            74 * 16 + 74 * 4 * 16 * 256 * 4
        );
        assert_eq!(
            MarlinDenseBackend::device_bytes_for(74, MarlinDenseTiles::Wide, true),
            MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Wide)
        );
        // qkvz: [16384, 2560] needs no padding.
        assert_eq!(repacked_bytes(16_384, 2_560), 16_384 * 2_562);
        assert_eq!(padded_n(16_384), 16_384);
        assert_eq!(padded_n(65_536), 65_536);
        assert_eq!(padded_n(100), 128);
    }

    fn spec(
        name: &str,
        m8: u32,
        m_blocks: u32,
        thread_k: u32,
        thread_n: u32,
        threads: u32,
    ) -> KernelSpec {
        KernelSpec {
            name: name.to_owned(),
            entry_symbol: name.to_owned(),
            arguments: Vec::new(),
            grid: super::super::grid::Grid::parse("(1, 1, 1)").unwrap(),
            cubin: "marlin_dense.cubin".to_owned(),
            sha256: [0; 32],
            num_warps: threads / 32,
            shared_memory_bytes: kernel_cache_size(thread_k, thread_n, m_blocks),
            variants: Vec::new(),
            constexprs: [
                ("M_BLOCK_8".to_owned(), m8),
                ("M_BLOCKS".to_owned(), m_blocks),
                ("THREAD_K".to_owned(), thread_k),
                ("THREAD_N".to_owned(), thread_n),
                ("THREADS".to_owned(), threads),
                ("STAGES".to_owned(), STAGES),
                ("PER_CHANNEL".to_owned(), 1),
            ]
            .into_iter()
            .collect(),
        }
    }

    /// The manifest entries `tools/marlin_dense.py` emits, from the names.
    fn gemms() -> Vec<KernelSpec> {
        GEMM_NAMES
            .iter()
            .map(|name| {
                let (thread_k, thread_n, threads) = if name.contains("k128_n128") {
                    (128, 128, 256)
                } else if name.contains("k64_n256") {
                    (64, 256, 256)
                } else if name.contains("k64_n128") {
                    (64, 128, 128)
                } else {
                    (128, 64, 128)
                };
                let tile: u32 = name["marlin_dense_u8_m".len()..]
                    .split('_')
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                let m_blocks = tile.div_ceil(16);
                let gemm = spec(
                    name,
                    u32::from(tile == 8),
                    m_blocks,
                    thread_k,
                    thread_n,
                    threads,
                );
                validate_gemm_config(&gemm, 163_900 - 512).unwrap();
                gemm
            })
            .collect()
    }

    const QKVZ: (u32, u32) = (16_384, 2_560);

    static GEMMS: std::sync::LazyLock<Vec<KernelSpec>> = std::sync::LazyLock::new(gemms);

    /// `(offset, rows, kernel)` of every call of one GEMM.
    fn name(m: u32, n: u32, tiles: MarlinDenseTiles) -> Vec<(u32, u32, &'static str)> {
        split_m(m, n, tiles)
            .into_iter()
            .map(|(offset, rows)| {
                let spec = select_config(&GEMMS, 74, 163_900, rows, n, QKVZ.1).unwrap();
                (offset, rows, spec.name.as_str())
            })
            .collect()
    }

    #[test]
    fn narrow_split_covers_every_row_once_in_blocks_of_at_most_16() {
        let split = |m| split_m(m, QKVZ.0, MarlinDenseTiles::Narrow);
        assert_eq!(split(0), Vec::new());
        assert_eq!(split(1), [(0, 1)]);
        assert_eq!(split(16), [(0, 16)]);
        assert_eq!(split(17), [(0, 16), (16, 1)]);
        assert_eq!(split(27), [(0, 16), (16, 11)]);
        assert_eq!(split(40), [(0, 16), (16, 16), (32, 8)]);
        assert_eq!(split(80), [(0, 16), (16, 16), (32, 16), (48, 16), (64, 16)]);
        assert_eq!(MarlinDenseTiles::default(), MarlinDenseTiles::Narrow);
    }

    #[test]
    fn wide_split_is_upstream_marlin_mm() {
        let split = |m| split_m(m, QKVZ.0, MarlinDenseTiles::Wide);
        assert_eq!(split(0), Vec::new());
        assert_eq!(split(5), [(0, 5)]);
        assert_eq!(split(16), [(0, 16)]);
        assert_eq!(split(17), [(0, 17)]);
        assert_eq!(split(40), [(0, 40)]);
        assert_eq!(split(64), [(0, 64)]);
        assert_eq!(split(65), [(0, 64), (64, 1)]);
        assert_eq!(split(80), [(0, 64), (64, 16)]);
        // Whole 64-row slots share one call (the kernel's `parallel`).
        assert_eq!(split(128), [(0, 128)]);
        assert_eq!(split(200), [(0, 192), (192, 8)]);
        // max_par: 16 slots per call above N = 4096, 128 at or below.
        assert_eq!(split(64 * 20), [(0, 1024), (1024, 256)]);
        assert_eq!(split_m(64 * 20, 4096, MarlinDenseTiles::Wide), [(0, 1280)]);
        assert_eq!(MarlinDenseTiles::parse("wide"), Ok(MarlinDenseTiles::Wide));
        assert_eq!(
            MarlinDenseTiles::parse("narrow"),
            Ok(MarlinDenseTiles::Narrow)
        );
        assert!(MarlinDenseTiles::parse("m64").is_err());
    }

    #[test]
    fn every_split_call_is_contiguous_and_selectable() {
        let gemms = gemms();
        for tiles in [MarlinDenseTiles::Narrow, MarlinDenseTiles::Wide] {
            for n in [QKVZ.0, 65_664, 1_024] {
                for m in 1..=600 {
                    let mut next = 0;
                    for (offset, rows) in split_m(m, n, tiles) {
                        assert_eq!(offset, next, "{tiles:?} M={m}");
                        let spec = select_config(&gemms, 74, 163_900, rows, n, QKVZ.1)
                            .unwrap_or_else(|error| panic!("{tiles:?} M={m}: {error}"));
                        let tile = 16 * spec.constexprs["M_BLOCKS"];
                        // The tile covers the call: within one tile, or whole slots of it.
                        assert!(rows <= tile || rows.is_multiple_of(tile), "M={m}");
                        if tiles == MarlinDenseTiles::Narrow {
                            assert!(rows <= MAX_M && tile == 16, "M={m}");
                        }
                        next += rows;
                    }
                    assert_eq!(next, m, "{tiles:?} M={m}");
                }
            }
        }
    }

    #[test]
    fn selection_covers_each_tile_and_rejects_partial_slots() {
        let gemms = gemms();
        let select = |m| select_config(&gemms, 74, 163_900, m, QKVZ.0, QKVZ.1);
        for (range, expected) in [
            (1..=8, "marlin_dense_u8_m8_k128_n128_t256"),
            (9..=16, "marlin_dense_u8_m16_k128_n128_t256"),
            (17..=32, "marlin_dense_u8_m32_k64_n256_t256"),
            (33..=48, "marlin_dense_u8_m48_k64_n256_t256"),
            (49..=64, "marlin_dense_u8_m64_k64_n256_t256"),
        ] {
            for m in range {
                assert_eq!(select(m).unwrap().name, expected, "M={m}");
            }
        }
        assert_eq!(
            select(128).unwrap().name,
            "marlin_dense_u8_m64_k64_n256_t256"
        );
        // A single call above 64 rows must be whole 64-row slots.
        for m in [0, 65, 80, 127, 129] {
            assert!(select(m).is_err(), "M={m}");
        }
        // N not divisible by any thread_n, and K not divisible by 64.
        assert!(select_config(&gemms, 74, 163_900, 5, 100, 2_560).is_err());
        assert!(select_config(&gemms, 74, 163_900, 40, 16_384, 2_500).is_err());
    }

    #[test]
    fn calls_per_gemm_family_shape() {
        use MarlinDenseTiles::{Narrow, Wide};
        // 8 requests x 5 verify rows: three narrow calls, one m48 call.
        assert_eq!(
            name(40, QKVZ.0, Narrow),
            [
                (0, 16, "marlin_dense_u8_m16_k128_n128_t256"),
                (16, 16, "marlin_dense_u8_m16_k128_n128_t256"),
                (32, 8, "marlin_dense_u8_m8_k128_n128_t256"),
            ]
        );
        assert_eq!(
            name(40, QKVZ.0, Wide),
            [(0, 40, "marlin_dense_u8_m48_k64_n256_t256")]
        );
        // An 80-row prefill chunk: five narrow calls, 64 + 16 wide.
        assert_eq!(name(80, QKVZ.0, Narrow).len(), 5);
        assert_eq!(
            name(80, QKVZ.0, Wide),
            [
                (0, 64, "marlin_dense_u8_m64_k64_n256_t256"),
                (64, 16, "marlin_dense_u8_m16_k128_n128_t256"),
            ]
        );
        // 16 requests x 5 rows is the same 80-row shape.
        assert_eq!(name(16 * 5, QKVZ.0, Wide).len(), 2);
    }

    #[test]
    fn selection_downgrades_for_small_work_and_tight_shared_memory() {
        let gemms = gemms();
        // N=128 at M=1: 128/128 * 1 * 4 = 4 <= 74 SMs, upstream picks
        // the narrow-N config to spread work.
        let spec = select_config(&gemms, 74, 100_000, 1, 128, 2_560).unwrap();
        assert_eq!(spec.name, "marlin_dense_u8_m8_k128_n64_t128");
        // Wide: N=256 at M=40: 256/256 * ceil(40/48) * 4 = 4 <= 74.
        let spec = select_config(&gemms, 74, 100_000, 40, 256, 2_560).unwrap();
        assert_eq!(spec.name, "marlin_dense_u8_m48_k128_n64_t128");
        // 50 KiB of shared memory excludes the 82_944-byte config.
        let spec = select_config(&gemms, 74, 50_000 + 512, 5, 16_384, 2_560).unwrap();
        assert_eq!(spec.name, "marlin_dense_u8_m8_k64_n128_t128");
        // 100_352 + 512 bytes fit the m64 n256 config exactly; one byte less does not.
        let spec = select_config(&gemms, 74, 100_352 + 512, 64, 16_384, 2_560).unwrap();
        assert_eq!(spec.name, "marlin_dense_u8_m64_k64_n256_t256");
        let spec = select_config(&gemms, 74, 100_352 + 511, 64, 16_384, 2_560).unwrap();
        assert_eq!(spec.name, "marlin_dense_u8_m64_k64_n128_t128");
    }

    #[test]
    fn manifest_validation_rejects_wrong_m_tiles() {
        let mut wide = gemms().remove(6);
        assert_eq!(wide.name, "marlin_dense_u8_m32_k64_n256_t256");
        wide.constexprs.insert("M_BLOCK_8".to_owned(), 1);
        assert!(validate_gemm_config(&wide, 163_900).is_err());
        let mut missing = gemms().remove(0);
        missing.constexprs.remove("M_BLOCKS");
        assert!(validate_gemm_config(&missing, 163_900).is_err());
        let mut too_wide = gemms().remove(12);
        too_wide.constexprs.insert("M_BLOCKS".to_owned(), 5);
        assert!(validate_gemm_config(&too_wide, 163_900).is_err());
    }

    #[test]
    fn fast_decode_s3_cache_sizes_and_config_validation() {
        assert_eq!(kernel_cache_size_stages(64, 128, 1, 3), 31_488);
        assert_eq!(kernel_cache_size_stages(64, 64, 1, 3), 18_816);
        assert_eq!(kernel_cache_size_stages(64, 256, 1, 3), 56_832);
        assert_eq!(kernel_cache_size_stages(128, 64, 1, 3), 37_248);
        assert!(validate_decode_config("auto").is_ok());
        for name in DECODE_CONFIG_NAMES {
            assert!(validate_decode_config(name).is_ok(), "{name}");
        }
        assert!(validate_decode_config("marlin_dense_u8_m16_k128_n128_t256").is_err());
        assert!(validate_decode_config("bogus").is_err());
    }

    #[test]
    fn fast_decode_backward_compat_and_multi_cta_selection() {
        // Legacy 19-entry pack loads cleanly with fast_decode=false, fails cleanly when true.
        let legacy_dir = super::super::tests::marlin_dense_kernels();
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        assert!(
            MarlinDenseBackend::load_with_fast_decode(
                &ctx,
                &stream,
                &legacy_dir.0,
                MarlinDenseTiles::Narrow,
                false,
                None,
            )
            .is_ok()
        );
        assert!(matches!(
            MarlinDenseBackend::load_with_fast_decode(
                &ctx,
                &stream,
                &legacy_dir.0,
                MarlinDenseTiles::Narrow,
                true,
                None,
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-fast-decode")
        ));
        assert!(matches!(
            MarlinDenseBackend::load_with_fast_decode(
                &ctx,
                &stream,
                &legacy_dir.0,
                MarlinDenseTiles::Narrow,
                false,
                Some("auto"),
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-decode-config")
        ));

        // 24-entry pack: fast_decode=false preserves exact legacy 1 CTA/SM + max_shared.
        let full_dir = super::super::tests::marlin_dense_kernels_with_fast_decode();
        let off = MarlinDenseBackend::load_with_fast_decode(
            &ctx,
            &stream,
            &full_dir.0,
            MarlinDenseTiles::Narrow,
            false,
            None,
        )
        .unwrap();
        assert!(!off.fast_decode_enabled());
        assert_eq!(off.c_tmp_buffer().len(), 74 * 16 * 256);
        let off_sel = off.select(5, 12_288, 2_560).unwrap();
        assert_eq!(off_sel.spec.name, "marlin_dense_u8_m8_k128_n128_t256");
        assert_eq!(off_sel.grid, 74);
        assert_eq!(off_sel.shared_memory, 163_900);

        // fast_decode=true under Narrow sizes c_tmp for sms * 4 * 16 * 256 floats.
        let on = MarlinDenseBackend::load_with_fast_decode(
            &ctx,
            &stream,
            &full_dir.0,
            MarlinDenseTiles::Narrow,
            true,
            Some("auto"),
        )
        .unwrap();
        assert!(on.fast_decode_enabled());
        assert_eq!(on.c_tmp_buffer().len(), 74 * 4 * 16 * 256);

        // Mid-wide Qwen shapes (qkvz [16384,2560], qsa_qkv_index [13952,2560]):
        // k128_n64_t128_s3 at exact zero-lock grid = N / 64 (256, 218) with 37,248 B smem.
        for (n, k, expected_grid) in [(16_384, 2_560, 256), (13_952, 2_560, 218)] {
            let launch = on.select(5, n, k).unwrap();
            assert_eq!(launch.spec.name, "marlin_dense_u8_m8_k128_n64_t128_s3");
            assert_eq!(launch.grid, expected_grid);
            assert_eq!(launch.shared_memory, 37_248);
        }
        // draft_head [65664, 2560]: k64_n128_t128 at 3 CTAs/SM with 41,984 B smem.
        let draft_head = on.select(1, 65_664, 2_560).unwrap();
        assert_eq!(draft_head.spec.name, "marlin_dense_u8_m8_k64_n128_t128");
        assert_eq!(draft_head.grid, 74 * 3);
        assert_eq!(draft_head.shared_memory, 41_984);
        // lm_head [248320, 2560]: k128_n128_t256 with exact 82,944 B smem
        // (1 CTA/SM under mock 163,900 B; 2 CTAs/SM = 148 under real SM80 166,912 B).
        let lm_head = on.select(5, 248_320, 2_560).unwrap();
        assert_eq!(lm_head.spec.name, "marlin_dense_u8_m8_k128_n128_t256");
        assert_eq!(lm_head.grid, 74);
        assert_eq!(lm_head.shared_memory, 82_944);
        assert_eq!(
            fast_decode_grid(lm_head.spec, 96, 74, 166_912, 248_320, 2_560),
            Some(74 * 2)
        );
        // Narrow-N / high-K shapes (gdn_out / qsa_o [2560, 6144]): k128_n64_t128 at 1 CTA/SM.
        let gdn_out = on.select(5, 2_560, 6_144).unwrap();
        assert_eq!(gdn_out.spec.name, "marlin_dense_u8_m8_k128_n64_t128");
        assert_eq!(gdn_out.grid, 74);
        assert_eq!(gdn_out.shared_memory, 49_664);

        // M > 8 keeps exact legacy single-CTA selection.
        let m16 = on.select(16, 12_288, 2_560).unwrap();
        assert_eq!(m16.spec.name, "marlin_dense_u8_m16_k128_n128_t256");
        assert_eq!(m16.grid, 74);
        assert_eq!(m16.shared_memory, 163_900);

        // Diagnostic override: n256 runs on N%256==0 (n_tiles=48 < 74 -> grid=74, 56_832 B)
        // and falls back on 13952/65664.
        let n256 = MarlinDenseBackend::load_with_fast_decode(
            &ctx,
            &stream,
            &full_dir.0,
            MarlinDenseTiles::Wide,
            true,
            Some("marlin_dense_u8_m8_k64_n256_t128_s3"),
        )
        .unwrap();
        let qkvz_n256 = n256.select(5, 12_288, 2_560).unwrap();
        assert_eq!(qkvz_n256.spec.name, "marlin_dense_u8_m8_k64_n256_t128_s3");
        assert_eq!(qkvz_n256.grid, 74);
        assert_eq!(qkvz_n256.shared_memory, 56_832);
        let lm_n256 = n256.select(5, 248_320, 2_560).unwrap();
        assert_eq!(lm_n256.spec.name, "marlin_dense_u8_m8_k64_n256_t128_s3");
        assert_eq!(lm_n256.grid, 74 * 2);
        let qsa_fallback = n256.select(5, 13_952, 2_560).unwrap();
        assert_eq!(
            qsa_fallback.spec.name,
            "marlin_dense_u8_m8_k128_n64_t128_s3"
        );
        let draft_fallback = n256.select(1, 65_664, 2_560).unwrap();
        assert_eq!(draft_fallback.spec.name, "marlin_dense_u8_m8_k64_n128_t128");

        // Diagnostic override: k128_n64_t128_s3 on narrow N=2560 caps grid at 74 (1 CTA/SM).
        let k128_n64 = MarlinDenseBackend::load_with_fast_decode(
            &ctx,
            &stream,
            &full_dir.0,
            MarlinDenseTiles::Wide,
            true,
            Some("marlin_dense_u8_m8_k128_n64_t128_s3"),
        )
        .unwrap();
        let launch = k128_n64.select(5, 2_560, 6_144).unwrap();
        assert_eq!(launch.spec.name, "marlin_dense_u8_m8_k128_n64_t128_s3");
        assert_eq!(launch.grid, 74);
        assert_eq!(launch.shared_memory, 37_248);

        // Legacy m8 diagnostic override under fast_decode uses exact zero-lock grid = N/128 = 96.
        let legacy_s4 = MarlinDenseBackend::load_with_fast_decode(
            &ctx,
            &stream,
            &full_dir.0,
            MarlinDenseTiles::Wide,
            true,
            Some("marlin_dense_u8_m8_k64_n128_t128"),
        )
        .unwrap();
        let s4_launch = legacy_s4.select(5, 12_288, 2_560).unwrap();
        assert_eq!(s4_launch.spec.name, "marlin_dense_u8_m8_k64_n128_t128");
        assert_eq!(s4_launch.grid, 96);
        assert_eq!(s4_launch.shared_memory, 41_984);

        // High register count clamps allow down cleanly.
        assert_eq!(
            fast_decode_ctas_per_sm(&gdn_out.spec, 168, 74, 163_840, 2_560, 6_144),
            Some(3)
        );
        // Tiny work clamps allow to 1 CTA/SM.
        assert_eq!(
            fast_decode_ctas_per_sm(&gdn_out.spec, 128, 74, 163_840, 128, 2_560),
            Some(1)
        );
    }

    #[test]
    fn n32_decode_is_optional_and_selects_zero_lock_tiles_for_narrow_n() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // Legacy 24-entry Wave Q18 pack loads cleanly with n32_decode=false, fails when true.
        let q18_dir = super::super::tests::marlin_dense_kernels_with_fast_decode();
        assert!(
            MarlinDenseBackend::load_with_options(
                &ctx,
                &stream,
                &q18_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                false,
            )
            .is_ok()
        );
        assert!(matches!(
            MarlinDenseBackend::load_with_options(
                &ctx,
                &stream,
                &q18_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                true,
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-n32-decode")
        ));

        // 27-entry Wave D5 pack: n32_decode=false preserves exact Wave Q18 selection.
        let d5_dir = super::super::tests::marlin_dense_kernels_with_n32_decode();
        let off = MarlinDenseBackend::load_with_options(
            &ctx,
            &stream,
            &d5_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
        )
        .unwrap();
        assert!(!off.n32_decode_enabled());
        let off_gdn = off.select(5, 2_560, 6_144).unwrap();
        assert_eq!(off_gdn.spec.name, "marlin_dense_u8_m8_k128_n64_t128");
        assert_eq!(off_gdn.grid, 74);

        // n32_decode=true: zero-lock N=32 tiles for narrow-N shapes at M=1..32,
        // while wide shapes (N/64 >= 74) keep Wave Q18 fast-decode selection.
        let on = MarlinDenseBackend::load_with_options(
            &ctx,
            &stream,
            &d5_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            true,
        )
        .unwrap();
        assert!(on.n32_decode_enabled());
        for (m, expected_name, expected_smem) in [
            (1, "marlin_dense_u8_m8_k128_n32_t128_s3", 24_768),
            (7, "marlin_dense_u8_m8_k128_n32_t128_s3", 24_768),
            (8, "marlin_dense_u8_m8_k128_n32_t128_s3", 24_768),
            (12, "marlin_dense_u8_m16_k128_n32_t128_s3", 24_768),
            (16, "marlin_dense_u8_m16_k128_n32_t128_s3", 24_768),
            (28, "marlin_dense_u8_m32_k128_n32_t128_s3", 37_056),
            (32, "marlin_dense_u8_m32_k128_n32_t128_s3", 37_056),
        ] {
            for (n, k, expected_grid) in [
                (2_560, 6_144, 80), // gdn_out / qsa_out
                (2_560, 2_560, 80), // mtp.fc_{embedding,hidden}
                (2_560, 640, 80),   // shared_expert.down_proj
                (1_280, 2_560, 40), // shared_expert.gate_up_proj
            ] {
                let launch = on.select(m, n, k).unwrap();
                assert_eq!(launch.spec.name, expected_name, "M={m} N={n} K={k}");
                assert_eq!(launch.grid, expected_grid, "M={m} N={n} K={k}");
                assert_eq!(launch.shared_memory, expected_smem, "M={m} N={n} K={k}");
            }
        }
        // Wide shapes (qkvz, qsa_qkv, ple.kv_proj, draft_head, lm_head) stay on Wave Q18 / legacy.
        for (n, k, expected_name, expected_grid) in [
            (16_384, 2_560, "marlin_dense_u8_m8_k128_n64_t128_s3", 256),
            (13_952, 2_560, "marlin_dense_u8_m8_k128_n64_t128_s3", 218),
            (12_800, 2_560, "marlin_dense_u8_m8_k128_n64_t128_s3", 200),
            (65_664, 2_560, "marlin_dense_u8_m8_k64_n128_t128", 74 * 3),
        ] {
            let launch = on.select(5, n, k).unwrap();
            assert_eq!(launch.spec.name, expected_name, "N={n} K={k}");
            assert_eq!(launch.grid, expected_grid, "N={n} K={k}");
        }
        // M > 32 falls through to wide legacy tiles.
        let m48 = on.select(48, 2_560, 6_144).unwrap();
        assert_eq!(m48.spec.name, "marlin_dense_u8_m48_k128_n64_t128");
        assert_eq!(m48.grid, 74);

        // Standalone n32_decode without fast_decode also works for narrow N.
        let standalone = MarlinDenseBackend::load_with_options(
            &ctx,
            &stream,
            &d5_dir.0,
            MarlinDenseTiles::Wide,
            false,
            None,
            true,
        )
        .unwrap();
        let gdn = standalone.select(7, 2_560, 6_144).unwrap();
        assert_eq!(gdn.spec.name, "marlin_dense_u8_m8_k128_n32_t128_s3");
        assert_eq!(gdn.grid, 80);
    }

    #[test]
    fn sk4_decode_is_optional_and_selects_160_cta_splitk4_with_bounds_and_aux_workspace() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // Legacy 27-entry Wave D5 pack loads cleanly with sk4_decode=false, fails when true.
        let d5_dir = super::super::tests::marlin_dense_kernels_with_n32_decode();
        assert!(
            MarlinDenseBackend::load_with_d8_options(
                &ctx,
                &stream,
                &d5_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                false,
                false,
                false,
            )
            .is_ok()
        );
        assert!(matches!(
            MarlinDenseBackend::load_with_d8_options(
                &ctx,
                &stream,
                &d5_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                false,
                true,
                false,
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-sk4-decode")
        ));

        // 28-entry Wave D8 pack: sk4_decode=false preserves exact Wave Q18 selection (0 B delta).
        let d8_dir = super::super::tests::marlin_dense_kernels_with_sk4_decode();
        let off = MarlinDenseBackend::load_with_d8_options(
            &ctx,
            &stream,
            &d8_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            false,
            false,
        )
        .unwrap();
        assert!(!off.sk4_decode_enabled());
        assert!(!off.has_aux_workspace());
        let off_gdn = off.select(5, 2_560, 6_144).unwrap();
        assert_eq!(off_gdn.spec.name, "marlin_dense_u8_m8_k128_n64_t128");
        assert_eq!(off_gdn.grid, 74);

        // sk4_decode=true: coalesced N=64 parallel Split-K=4 for narrow-N M<=8 shapes.
        assert_eq!(
            MarlinDenseBackend::device_bytes_with_aux(74, MarlinDenseTiles::Wide, true, false),
            MarlinDenseBackend::device_bytes_for(74, MarlinDenseTiles::Wide, true)
        );
        assert!(MarlinDenseBackend::aux_workspace_bytes(74) < 400 * 1024);

        mock::clear_launches();
        let on = MarlinDenseBackend::load_with_d8_options(
            &ctx,
            &stream,
            &d8_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            true,
            true,
        )
        .unwrap();
        assert!(on.sk4_decode_enabled());
        assert!(on.has_aux_workspace());
        // Both primary `locks` and secondary `aux_locks` are zeroed at load.
        let zero_launches: Vec<_> = mock::launches()
            .into_iter()
            .filter(|l| l.name == "marlin_zero_i32")
            .collect();
        assert_eq!(zero_launches.len(), 2);
        assert_ne!(
            on.c_tmp_buffer().address(),
            on.aux_c_tmp_buffer().unwrap().address()
        );
        assert_ne!(
            on.locks_buffer().address(),
            on.aux_locks_buffer().unwrap().address()
        );

        for m in [1u32, 5, 7, 8] {
            for (n, k, expected_grid) in [
                (2_560, 6_144, 160), // gdn_out
                (2_560, 4_096, 160), // qsa_out
                (2_560, 2_560, 160), // mtp.fc_{embedding,hidden}
                (2_560, 640, 160),   // shared_down (k_tiles=5)
                (2_560, 512, 160),   // edge (k_tiles=4)
                (1_280, 2_560, 80),  // shared_gate_up
            ] {
                let launch = on.select(m, n, k).unwrap();
                assert_eq!(launch.spec.name, SK4_DECODE_GEMM_NAME, "M={m} N={n} K={k}");
                assert_eq!(launch.grid, expected_grid, "M={m} N={n} K={k}");
                assert_eq!(launch.shared_memory, 37_248, "M={m} N={n} K={k}");
            }
        }
        // Secondary aux workspace also fits N=2560 sk4 (81,920 <= 98,304 f32, 40 <= 296 locks)
        // as well as Stream-K m16 (20 * 16 * 128 = 40,960 f32) and m32 (40 * 32 * 64 = 81,920 f32).
        let aux_fc = on.select_for_workspace(4, 2_560, 2_560, true).unwrap();
        assert_eq!(aux_fc.spec.name, SK4_DECODE_GEMM_NAME);
        assert_eq!(aux_fc.grid, 160);
        let aux_m16 = on.select_for_workspace(16, 2_560, 2_560, true).unwrap();
        assert_eq!(aux_m16.spec.name, "marlin_dense_u8_m16_k128_n128_t256");
        assert_eq!(aux_m16.grid, 74);
        let aux_m32 = on.select_for_workspace(32, 2_560, 2_560, true).unwrap();
        assert_eq!(aux_m32.spec.name, "marlin_dense_u8_m32_k128_n64_t128");
        assert_eq!(aux_m32.grid, 74);
        let aux_m8_stream_k = on.select_for_workspace(5, 2_560, 384, true).unwrap();
        assert_eq!(
            aux_m8_stream_k.spec.name,
            "marlin_dense_u8_m8_k128_n64_t128"
        );
        // Oversized Stream-K shapes exceed aux_c_tmp (98,304 f32) and must be rejected cleanly.
        assert!(matches!(
            on.select_for_workspace(48, 2_560, 2_560, true),
            Err(ExecutorError::Manifest(msg)) if msg.contains("workspace too small")
        ));
        assert!(matches!(
            on.select_for_workspace(16, 16_384, 2_560, true),
            Err(ExecutorError::Manifest(msg)) if msg.contains("workspace too small")
        ));
        assert!(matches!(
            on.select_for_workspace(5, 16_384, 2_560, true),
            Err(ExecutorError::Manifest(_))
        ));
        // Primary workspace still accepts those exact shapes cleanly.
        assert!(on.select_for_workspace(48, 2_560, 2_560, false).is_ok());
        assert!(on.select_for_workspace(16, 16_384, 2_560, false).is_ok());
        assert!(on.select_for_workspace(5, 16_384, 2_560, false).is_ok());
        // K < 512 (k_tiles < 4) must not dispatch sk4.
        let small_k = on.select(5, 2_560, 384).unwrap();
        assert_ne!(small_k.spec.name, SK4_DECODE_GEMM_NAME);
        // Wide shapes stay on Wave Q18 / legacy.
        for (n, k, expected_name, expected_grid) in [
            (16_384, 2_560, "marlin_dense_u8_m8_k128_n64_t128_s3", 256),
            (13_952, 2_560, "marlin_dense_u8_m8_k128_n64_t128_s3", 218),
            (65_664, 2_560, "marlin_dense_u8_m8_k64_n128_t128", 74 * 3),
        ] {
            let launch = on.select(5, n, k).unwrap();
            assert_eq!(launch.spec.name, expected_name, "N={n} K={k}");
            assert_eq!(launch.grid, expected_grid, "N={n} K={k}");
        }
        // M > 8 falls through to m16 / wide tiles cleanly.
        let m16 = on.select(16, 2_560, 6_144).unwrap();
        assert_eq!(m16.spec.name, "marlin_dense_u8_m16_k128_n128_t256");
        assert_eq!(m16.grid, 74);
    }

    #[test]
    fn wave_p1_dequant_and_batch_decode_backward_compat_and_dispatch() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // 1. Backward compatibility: legacy 28-entry Wave D8 pack (`marlin_dense_q48`) loads
        //    cleanly when P1 flags are false, and reports clear errors when P1 flags are true.
        let d8_dir = super::super::tests::marlin_dense_kernels_with_sk4_decode();
        let legacy = MarlinDenseBackend::load_with_p1_options(
            &ctx,
            &stream,
            &d8_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            true,
            false,
            false,
            false,
            0,
            None,
            false,
        )
        .unwrap();
        assert!(!legacy.has_dequant_bf16());
        assert!(!legacy.batch_decode_enabled());
        assert!(!legacy.dequant_cublas_enabled());
        assert!(legacy.dequant_bf16_buffer().is_none());

        assert!(matches!(
            MarlinDenseBackend::load_with_p1_options(
                &ctx,
                &stream,
                &d8_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                false,
                true,
                false,
                true,
                false,
                0,
                None,
            false,
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-batch-decode")
        ));
        assert!(matches!(
            MarlinDenseBackend::load_with_p1_options(
                &ctx,
                &stream,
                &d8_dir.0,
                MarlinDenseTiles::Wide,
                true,
                None,
                false,
                true,
                false,
                false,
                true,
                DEQUANT_CUBLAS_MAX_ELEMS,
                None,
            false,
            ),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-dequant-cublas")
        ));

        // 2. VRAM accounting: 0 B when OFF; exact 80 MiB (16384 * 2560 * 2 B) when dequant ON.
        assert_eq!(
            MarlinDenseBackend::dequant_bf16_bytes(false, DEQUANT_CUBLAS_MAX_ELEMS),
            0
        );
        assert_eq!(
            MarlinDenseBackend::dequant_bf16_bytes(true, DEQUANT_CUBLAS_MAX_ELEMS),
            80 * 1024 * 1024
        );
        assert_eq!(
            MarlinDenseBackend::device_bytes_with_p1(
                74,
                MarlinDenseTiles::Wide,
                true,
                false,
                false,
                DEQUANT_CUBLAS_MAX_ELEMS,
            ),
            MarlinDenseBackend::device_bytes_with_aux(74, MarlinDenseTiles::Wide, true, false)
        );
        assert_eq!(
            MarlinDenseBackend::device_bytes_with_p1(
                74,
                MarlinDenseTiles::Wide,
                true,
                false,
                true,
                DEQUANT_CUBLAS_MAX_ELEMS,
            ) - MarlinDenseBackend::device_bytes_with_aux(74, MarlinDenseTiles::Wide, true, false),
            80 * 1024 * 1024
        );

        // 3. 35-entry Wave P1 pack with P1 flags OFF preserves exact Wave D8/Q18 behavior.
        let p1_dir = super::super::tests::marlin_dense_kernels_with_p1();
        let off = MarlinDenseBackend::load_with_p1_options(
            &ctx,
            &stream,
            &p1_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            true,
            true,
            false,
            false,
            0,
            None,
            false,
        )
        .unwrap();
        assert!(off.has_dequant_bf16());
        assert!(!off.batch_decode_enabled());
        assert!(!off.dequant_cublas_enabled());
        assert!(off.dequant_bf16_buffer().is_none());
        let off_m16 = off.select(15, 2_560, 6_144).unwrap();
        assert_eq!(off_m16.spec.name, "marlin_dense_u8_m16_k128_n128_t256");
        assert_eq!(off_m16.grid, 74);
        assert_eq!(off_m16.shared_memory, 163_900);

        // 4. Wave P1 ON: verify dequant scratch + kernel launch + invalid-shape guards.
        let scratch_elems = 1_024 * 64;
        let on = MarlinDenseBackend::load_with_p1_options(
            &ctx,
            &stream,
            &p1_dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            true,
            true,
            true,
            true,
            scratch_elems,
            None,
            false,
        )
        .unwrap();
        assert!(on.batch_decode_enabled());
        assert!(on.dequant_cublas_enabled());
        assert_eq!(on.dequant_bf16_buffer().unwrap().len(), scratch_elems);

        let w_u8 = TensorBuffer::U8(ctx.allocate::<u8>(1_024 * 64).unwrap());
        let s_bf16 = TensorBuffer::Bf16(ctx.allocate::<u16>(1_024).unwrap());
        let out_bf16 = on.dequant_bf16_buffer().unwrap();
        mock::clear_launches();
        on.launch_dequant_bf16(
            &stream,
            &w_u8,
            &s_bf16,
            out_bf16,
            1_000,
            64,
            1_024,
            DenseFormat::W8a16,
            0,
        )
        .unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].name, DEQUANT_BF16);
        assert_eq!(launches[0].grid, [1_024 / 64, 1, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(&launches[0].arguments[3..], &[1_000, 64, 1_024]);
        // Invalid shapes rejected cleanly without launching.
        mock::clear_launches();
        assert!(
            on.launch_dequant_bf16(
                &stream,
                &w_u8,
                &s_bf16,
                out_bf16,
                0,
                64,
                1_024,
                DenseFormat::W8a16,
                0
            )
            .is_err()
        );
        assert!(
            on.launch_dequant_bf16(
                &stream,
                &w_u8,
                &s_bf16,
                out_bf16,
                1_000,
                24,
                1_024,
                DenseFormat::W8a16,
                0
            )
            .is_err()
        );
        assert!(
            on.launch_dequant_bf16(
                &stream,
                &w_u8,
                &s_bf16,
                out_bf16,
                1_025,
                64,
                1_024,
                DenseFormat::W8a16,
                0
            )
            .is_err()
        );
        assert!(mock::launches().is_empty());

        // 5. Wave P1b dispatch invariants:
        //    (a) M <= 8 is 100% bit-exact UNTOUCHED vs Wave D8/Q18 (`off`).
        for m in 1..=8 {
            for (n, k) in [
                (2_560, 6_144),
                (2_560, 4_096),
                (2_560, 2_560),
                (16_384, 2_560),
                (13_952, 2_560),
                (65_664, 2_560),
                (248_320, 2_560),
            ] {
                let a = off.select(m, n, k).unwrap();
                let b = on.select(m, n, k).unwrap();
                assert_eq!(
                    (a.spec.name.as_str(), a.grid, a.shared_memory),
                    (b.spec.name.as_str(), b.grid, b.shared_memory),
                    "M={m} N={n} K={k} must remain bit-exact untouched"
                );
            }
        }

        //    (b) M = 9..=48 narrow-N (gdn_out, qsa_out, mtp.fc) -> coalesced SK4 (160 CTAs, exact smem).
        for (m, expected_name, expected_smem) in [
            (9, BATCH_DECODE_SK4_GEMM_NAMES[0], 37_248),
            (15, BATCH_DECODE_SK4_GEMM_NAMES[0], 37_248),
            (16, BATCH_DECODE_SK4_GEMM_NAMES[0], 37_248),
            (20, BATCH_DECODE_SK4_GEMM_NAMES[1], 49_536),
            (25, BATCH_DECODE_SK4_GEMM_NAMES[1], 49_536),
            (32, BATCH_DECODE_SK4_GEMM_NAMES[1], 49_536),
            (40, BATCH_DECODE_SK4_GEMM_NAMES[2], 61_824),
            (48, BATCH_DECODE_SK4_GEMM_NAMES[2], 61_824),
        ] {
            for (n, k, expected_grid) in [
                (2_560, 6_144, 160),
                (2_560, 4_096, 160),
                (2_560, 2_560, 160),
                (1_280, 2_560, 80),
            ] {
                let launch = on.select(m, n, k).unwrap();
                assert_eq!(launch.spec.name, expected_name, "M={m} N={n} K={k}");
                assert_eq!(launch.grid, expected_grid, "M={m} N={n} K={k}");
                assert_eq!(launch.shared_memory, expected_smem, "M={m} N={n} K={k}");
            }
        }

        //    (c) M = 9..=48 mid-wide (qsa_qkv_idx grid=109, in_proj_qkvz grid=128) -> zero-lock s3 + exact smem.
        for (m, expected_name, expected_smem) in [
            (9, BATCH_DECODE_S3_GEMM_NAMES[0], 31_488),
            (15, BATCH_DECODE_S3_GEMM_NAMES[0], 31_488),
            (16, BATCH_DECODE_S3_GEMM_NAMES[0], 31_488),
            (20, BATCH_DECODE_S3_GEMM_NAMES[1], 37_632),
            (32, BATCH_DECODE_S3_GEMM_NAMES[1], 37_632),
            (40, BATCH_DECODE_S3_GEMM_NAMES[2], 43_776),
            (48, BATCH_DECODE_S3_GEMM_NAMES[2], 43_776),
        ] {
            for (n, expected_grid) in [(13_952, 109), (16_384, 128)] {
                let launch = on.select(m, n, 2_560).unwrap();
                assert_eq!(launch.spec.name, expected_name, "M={m} N={n}");
                assert_eq!(launch.grid, expected_grid, "M={m} N={n}");
                assert_eq!(launch.shared_memory, expected_smem, "M={m} N={n}");
            }
        }

        //    (d) M = 49..=64 -> exact smem multi-CTA (zero-lock 109/128 on qsa_qkv_idx/qkvz, 148 on lm_head).
        let qsa_m64 = on.select(64, 13_952, 2_560).unwrap();
        assert_eq!(qsa_m64.spec.name, "marlin_dense_u8_m64_k64_n128_t128");
        assert_eq!(qsa_m64.grid, 109);
        assert_eq!(qsa_m64.shared_memory, 66_560);
        let qkvz_m64 = on.select(64, 16_384, 2_560).unwrap();
        assert_eq!(qkvz_m64.spec.name, "marlin_dense_u8_m64_k64_n128_t128");
        assert_eq!(qkvz_m64.grid, 128);
        assert_eq!(qkvz_m64.shared_memory, 66_560);
        let lm_m64 = on.select(64, 248_320, 2_560).unwrap();
        assert_eq!(lm_m64.spec.name, "marlin_dense_u8_m64_k64_n128_t128");
        assert_eq!(lm_m64.grid, 74 * 2);
        assert_eq!(lm_m64.shared_memory, 66_560);
        let gdn_m64 = on.select(64, 2_560, 6_144).unwrap();
        assert_eq!(gdn_m64.spec.name, "marlin_dense_u8_m64_k128_n64_t128");
        assert_eq!(gdn_m64.grid, 74);
        assert_eq!(gdn_m64.shared_memory, 98_816);

        //    (e) lm_head M=16/32/48: multi-CTA exact smem bounded cleanly by Wide c_tmp & locks.
        let lm_m32 = on.select(20, 248_320, 2_560).unwrap();
        assert_eq!(lm_m32.spec.name, BATCH_DECODE_S3_GEMM_NAMES[1]);
        assert!(lm_m32.grid >= 74 * 2);
        assert_eq!(lm_m32.shared_memory, 37_632);
        let lm_m48 = on.select(40, 248_320, 2_560).unwrap();
        assert_eq!(lm_m48.spec.name, BATCH_DECODE_S3_GEMM_NAMES[2]);
        assert_eq!(lm_m48.grid, 74 * 2); // clamped from 3 -> 2 by Wide c_tmp (148*48*128 <= 1,212,416)
        assert_eq!(lm_m48.shared_memory, 43_776);
        // Under real SM80 166,912 B smem, m16_k128_n128_t256 fits 2 CTAs/SM = 148 CTAs.
        let m16_t256_spec = on
            .gemms
            .iter()
            .find(|s| s.name == "marlin_dense_u8_m16_k128_n128_t256")
            .unwrap();
        assert_eq!(
            batch_decode_grid(
                m16_t256_spec,
                96,
                74,
                166_912,
                on.c_tmp_buffer().len(),
                on.locks_buffer().len(),
                16,
                248_320,
                2_560,
            ),
            Some((148, 2))
        );

        //    (f) Tight secondary aux workspace skips oversized m16/m32 sk4 cleanly and falls back.
        let aux_m16 = on.select_for_workspace(16, 2_560, 2_560, true).unwrap();
        assert_eq!(aux_m16.spec.name, BATCH_DECODE_S3_GEMM_NAMES[0]);
        assert_eq!(aux_m16.shared_memory, 31_488);
        let aux_m32 = on.select_for_workspace(32, 2_560, 2_560, true).unwrap();
        assert_eq!(aux_m32.spec.name, BATCH_DECODE_S3_GEMM_NAMES[1]);
        assert_eq!(aux_m32.shared_memory, 37_632);

        //    (g) M > 64 (e.g. 128) is 100% UNCHANGED vs `off`.
        let off_m128 = off.select(128, 16_384, 2_560).unwrap();
        let on_m128 = on.select(128, 16_384, 2_560).unwrap();
        assert_eq!(
            (
                off_m128.spec.name.as_str(),
                off_m128.grid,
                off_m128.shared_memory
            ),
            (
                on_m128.spec.name.as_str(),
                on_m128.grid,
                on_m128.shared_memory
            )
        );
    }
}
