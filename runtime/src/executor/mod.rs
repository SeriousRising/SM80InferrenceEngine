mod abi;
pub mod capture;
pub mod compare;
mod dflash2_taps;
pub mod dspark;
pub mod dump;
pub mod e1;
pub(crate) mod gdn_chunk_cuda;
mod gdn_cuda;
pub mod generate;
mod grid;
pub(crate) mod hc_cuda;
pub use hc_cuda::{HC_CUDA_DEFAULT_MAX_M, HC_CUDA_MAX_M, QwenHcCudaMode};
pub mod inkling2;
mod manifest;
mod marlin;
mod marlin_dense;
mod marlin_fast;
pub use marlin_dense::{
    MarlinDenseTiles, validate_decode_config as validate_marlin_dense_decode_config,
};
pub mod mtp;
pub mod npz;
pub mod perf;
pub mod qsa;
mod qsa_cuda;
mod qsa_prefill_cuda;
pub use qsa_prefill_cuda::QsaDecodeCudaSplits;
mod qsa_scores_cuda;
pub mod replay;
mod router_cuda;
pub mod sample;
mod skinny_gemm;
pub use skinny_gemm::SkinnyBf16Mode;
pub(crate) mod small_gemm_cuda;
mod topk_cuda;
pub mod tree_spec;
pub use tree_spec::{MtpTreeConfig, MtpTreeTopology, TreeProposals, TreeSpec, TreeVerifyOutcome};
mod tuning;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::cuda::{
    Blas, CaptureMode, Context, CublasLtTuning, CudaError, DeviceBuffer, Event, Function,
    GraphExec, KernelArg, LaunchConfig, PinnedBuffer, Stream, SyncEvent,
};
use crate::execution_package::{
    DType, DeviceTensorDescriptor, ExecutionPackage, ExecutionShape, Layout, Manifest,
    PackageError, Sha256, StateBuffer, Tolerance, ValidatedPackage, sha256,
};
use crate::host_tensors::{
    DeviceRangeSource, HostTensorRef, HostTensors, VerifiedHostCache, drop_device_range_page_cache,
};
use crate::ple::{EmbedHostRef, PleGatherPool, PleHost, PlePrefetcher, PrefetchRequest};
use crate::sha256_mb::sha256_equal_batch;

use abi::{
    CHUNK_GDN_KERNEL_NAMES, CUDA_WARP_GDN_KERNEL_NAMES, FUSED_GDN_KERNEL_NAMES,
    FUSED_HC_KERNEL_NAMES, HEAD_KERNEL_NAMES, K8_GDN_KERNEL_NAMES, K8_PLE_KERNEL_NAMES,
    K8_QSA_RING_KERNEL_NAMES, KERNEL_NAMES, PLE_KERNEL_NAMES, SMALL_GEMM_KERNEL_NAMES,
    expected_arguments,
};
use grid::{Grid, GridVariables};
use manifest::{DEFAULT_VARIANT, KernelManifest, KernelSpec};
use qsa::{
    ATTENTION_WIDTH, BLOCK_TOPK, COMPRESS_RATIO, INDEX_DIM, KV_HEADS, PAGE, QKV_INDEX_ROWS,
    QSA_KERNEL_NAMES, QsaStep, RING, SELECTION_STRIDE, qsa_expected_arguments,
};
pub use tuning::{
    MOE_TUNING_FORMAT, MoeTuning, MoeTuningEntry, MoeTuningMeasurement, TUNING_FORMAT, TuningEntry,
    TuningMeasurement, W8a16Tuning,
};

pub const MAX_REQUESTS: usize = 16;
/// Decode/MTP rollback positions per request and per step (default, 0 B extra VRAM).
pub const MAX_TOKENS: usize = 5;
/// Default decode/MTP rollback capacity per request (alias of [`MAX_TOKENS`]).
pub const DEFAULT_MAX_DECODE_TOKENS: usize = MAX_TOKENS;
/// Wave Q27 extended decode/MTP rollback capacity per request (`k8` kernels, up to 7 drafts).
pub const MAX_EXTENDED_TOKENS: usize = 8;
/// Wave Q27 maximum extended MTP drafts per round (`MAX_EXTENDED_TOKENS - 1`).
pub const MAX_EXTENDED_DRAFTS: usize = MAX_EXTENDED_TOKENS - 1;
/// Largest default prefill chunk and flattened multi-request prefill step; decode uses [`MAX_TOKENS`].
pub const MAX_STEP_TOKENS: usize = 80;
/// Largest opt-in prefill chunk / flat step row capacity (`--prefill-chunk` / `--max-step-tokens`).
/// Default remains [`MAX_STEP_TOKENS`] = 80 with zero extra VRAM; values in `81..=4096` scale
/// step/QSA/Marlin scratch proportionally (values above 256 require rebuilt `router_cuda` fast
/// align kernels; values above 2048 require `MAX_TOKENS=4096` fast align kernels).
pub const MAX_LARGE_STEP_TOKENS: usize = 4096;
/// Existing flat-row scratch capacity (16 decode requests x 5 rows).
pub const MAX_FLAT_ROWS: usize = MAX_REQUESTS * MAX_TOKENS;
pub const HC_STREAMS: usize = 4;
pub const HIDDEN_SIZE: usize = 2560;
/// Checkpoint vocab size (docs/rank1.md); the lm_head tensor shape is checked against it.
pub const VOCAB_SIZE: usize = 248320;
/// Last decoder layer of the 48-layer checkpoint; the final head only follows it.
pub const LAST_LAYER: u32 = 47;
pub const DEFAULT_PP_SPLIT: u32 = 24;
/// Layer 1 carries PLE and must remain on rank 0.
pub const MIN_PP_SPLIT: u32 = 2;
pub type PpLayerRanges = ((u32, u32), (u32, u32));

pub fn pp_layer_ranges(split: u32) -> Result<PpLayerRanges, ExecutorError> {
    if !(MIN_PP_SPLIT..=LAST_LAYER).contains(&split) {
        return Err(ExecutorError::InvalidPackage(format!(
            "PP split must be in {MIN_PP_SPLIT}..={LAST_LAYER} so PLE stays on rank 0 and both ranks are nonempty"
        )));
    }
    Ok(((0, split - 1), (split, LAST_LAYER)))
}

pub(crate) fn validate_pp_layers(rank0: &[u32], rank1: &[u32]) -> Result<(), ExecutorError> {
    let split = rank0.last().map_or(0, |last| last.saturating_add(1));
    let (expected0, expected1) = pp_layer_ranges(split)?;
    let expected0: Vec<_> = (expected0.0..=expected0.1).collect();
    let expected1: Vec<_> = (expected1.0..=expected1.1).collect();
    if rank0 != expected0 || rank1 != expected1 {
        return Err(ExecutorError::InvalidPackage(format!(
            "two-rank generation needs complementary contiguous ranges 0..S-1 and S..47 with PLE on rank 0; got {rank0:?} and {rank1:?}"
        )));
    }
    Ok(())
}

/// Package index of the MTP draft layer (docs/mtp.md); its package is `hybrid_decode 48`.
pub const MTP_LAYER: u32 = LAST_LAYER + 1;
pub const CONV_DIM: usize = 10240;
pub const RECURRENT_STATE_ELEMENTS: usize = 48 * 128 * 128;
const HC_WIDTH: usize = HC_STREAMS * HIDDEN_SIZE;
pub const CONV_HISTORY_ELEMENTS: usize = CONV_DIM * 3;
const QKVZ_WIDTH: usize = 16384;
const RMS_EPS: f32 = 1e-6;
const Q_SCALE: f32 = 0.088_388_35;
const CUBLAS_WORKSPACE_BYTES: usize = 32 << 20;
/// Pinned staging allowed in flight while uploading weights.
const MAX_STAGED_BYTES: usize = 1 << 30;
/// Host tensor holding the BF16 token embedding `[vocab, 2560]` (PP rank 0 only).
pub const EMBEDDING: &str = "embed_tokens.weight";
/// The one glue norm weight that is also uploaded: the drafter norms hidden
/// rows on device (`mtp_hidden_norm`, docs/mtp.md).
const MTP_NORM_HIDDEN: &str = "mtp.pre_fc_norm_hidden.weight";
// `mtp_hidden_norm` reads each request's first source row from one byte on the
// single-launch fast path (`first_row <= u8::MAX`); larger row offsets coalesce
// into contiguous pointer-offset launches without changing kernel ABI.
const _: () = assert!(MAX_FLAT_ROWS <= 256 && MAX_LARGE_STEP_TOKENS <= 4096);
/// PLE short-convolution window: (kernel 4 - 1) * dilation 3 (the n-gram size).
pub const PLE_STATE_LEN: usize = 9;
const PLE_STATE_ELEMENTS: usize = HC_WIDTH * PLE_STATE_LEN;
const PLE_EMBED: usize = 2560;
const PLE_KV_WIDTH: usize = HC_WIDTH + HIDDEN_SIZE;
/// Default per-request QSA context capacity in positions (`--max-context`).
pub const DEFAULT_MAX_CONTEXT: usize = 4096;
const QSA_ROW: usize = KV_HEADS * qsa::HEAD_DIM;
/// M values `--tune` measures; each becomes the upper bound of a tuning-table bucket.
pub const W8A16_TUNE_M: [u32; 10] = [1, 2, 4, 5, 8, 16, 32, 48, 64, 80];
/// M values `--tune-moe` measures on both real NVFP4 expert projections.
pub const MOE_TUNE_M: [u32; 10] = [1, 2, 3, 4, 5, 8, 16, 20, 48, 80];
/// Decode & prefill M values tuned once at startup by `--cublaslt-autotune-startup` (Unit P23).
pub const CUBLASLT_STARTUP_M: [u32; 19] = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 16, 20, 25, 30, 35, 40, 48, 64, 80,
];
/// Focused M values tuned for the 1.27 GiB `lm_head` weight (`[VOCAB_SIZE, HIDDEN_SIZE]`) so
/// startup tuning stays fast while covering single-req, batched decode/MTP, and prefill chunks.
pub const CUBLASLT_STARTUP_LM_HEAD_M: [u32; 10] = [1, 2, 4, 5, 8, 10, 16, 20, 40, 80];
const GEMV_MAX_M: u32 = 5;
/// Shared-expert projections (docs/kernels-moe.md, Unit WW): gate_up is
/// [1280, 2560], down is [2560, 640]. The opt-in int8 copy costs one byte
/// per weight plus an FP32 scale per output row, per layer.
const SHARED_GATE_UP_N: usize = 1280;
const SHARED_DOWN_K: usize = 640;
pub const SHARED_INT8_LAYER_BYTES: usize = SHARED_GATE_UP_N * HIDDEN_SIZE
    + SHARED_GATE_UP_N * 4
    + HIDDEN_SIZE * SHARED_DOWN_K
    + HIDDEN_SIZE * 4;
const SHARED_GATE_UP_Q: &str = "shared_expert.gate_up_proj.sm80_w8a16_q";
const SHARED_GATE_UP_SCALE: &str = "shared_expert.gate_up_proj.sm80_w8a16_scale";
const SHARED_DOWN_Q: &str = "shared_expert.down_proj.sm80_w8a16_q";
const SHARED_DOWN_SCALE: &str = "shared_expert.down_proj.sm80_w8a16_scale";
const W8A16_GEMV_VARIANT: &str = "gemv_n32_k128_w4";
const W8A16_GEMV_SILU_VARIANT: &str = "gemv_silu_n32_k128_w4";
/// K slices of the `splitk*` MoE builds; the FP32 partials scratch is sized for it and
/// kernel builds are checked against it at load (`MOE_SPLITS` in `KERNEL_CONSTANTS`).
pub(crate) const MOE_SPLITS: usize = 5;
/// Captured step buckets kept per executor. QSA score launches have a fixed
/// context-sized grid, so long decode only adds buckets when its batch shape
/// or attention split factor changes. New buckets stay eager at the cap.
const MAX_GRAPH_BUCKETS: usize = 256;
/// Separate cap for uneven-row-count batched MTP drafter graph buckets so
/// `(batch, total_tokens) x qsa_splits` combinations cannot exhaust
/// `MAX_GRAPH_BUCKETS` and starve uniform (e.g. `head_topk`) captures.
const MAX_UNEVEN_MTP_GRAPH_BUCKETS: usize = 64;
/// Extended cap when `--mtp-batch-fast` enables `batch = 5..=8` uneven absorb graph capture.
const MAX_UNEVEN_MTP_GRAPH_BUCKETS_BATCH_FAST: usize = 128;
/// Do not instantiate another graph when the device has less than this much free memory.
const GRAPH_CAPTURE_FREE_FLOOR: usize = 1 << 30;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum GemmBackend {
    #[default]
    Triton,
    /// cuBLASLt from `library`, or found through LD_LIBRARY_PATH when None.
    Cublas { library: Option<PathBuf> },
    #[cfg(test)]
    MockCublas,
}

/// One BF16 GEMM call-site family for per-op backend selection
/// (`ExecutorOptions::gemm_triton_families`, `--gemm-triton-ops`). The
/// family of a `gemm` call is the launch section the executor stamped for
/// perf reporting, so the names line up with `--perf-step` families: the
/// `Moe` section's only BF16 GEMMs are the shared expert and its gate,
/// hence `SharedExpert`. One refinement over the raw section: hc low-rank
/// projections are recognized by their `hyper_connection` weight names,
/// because QSA layers run their mixes inside the QSA plan (perf family
/// `qsa_attention`) and the final mixer inside the head section — `hc`
/// means those projections in every layer kind. MTP glue GEMMs (`mtp.*`
/// weights) belong to no family and always follow `--gemm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmFamily {
    /// Hyper-connection low-rank projections (`hc`).
    Hc,
    /// Router projection to 512 expert logits (`router`).
    Router,
    /// Shared-expert gate/up, down and gate projections (`shared`).
    SharedExpert,
    /// QSA qkv/indexer and output projections (`qsa`).
    Qsa,
    /// GDN qkvz (BF16 mode), ba and out projections (`gdn`).
    Gdn,
    /// PLE kv projection (`ple`).
    Ple,
    /// The lm_head GEMM (`final`); the final mixer's projections are `Hc`.
    FinalHead,
}

impl GemmFamily {
    pub const ALL: [Self; 7] = [
        Self::Hc,
        Self::Router,
        Self::SharedExpert,
        Self::Qsa,
        Self::Gdn,
        Self::Ple,
        Self::FinalHead,
    ];

    /// Parses a comma-separated `--gemm-triton-ops` list (`hc`, `router`,
    /// `shared`, `qsa`, `gdn`, `ple`, `final`, or `all`); duplicates are
    /// dropped, an empty or unknown name is an error.
    pub fn parse_list(text: &str) -> Result<Vec<Self>, String> {
        let mut families: Vec<Self> = Vec::new();
        for name in text.split(',') {
            let parsed: &[Self] = match name.trim() {
                "hc" => &[Self::Hc],
                "router" => &[Self::Router],
                "shared" => &[Self::SharedExpert],
                "qsa" => &[Self::Qsa],
                "gdn" => &[Self::Gdn],
                "ple" => &[Self::Ple],
                "final" => &[Self::FinalHead],
                "all" => &Self::ALL,
                other => {
                    return Err(format!(
                        "unknown GEMM family {other:?} (use hc, router, shared, qsa, gdn, ple, final or all)"
                    ));
                }
            };
            for family in parsed {
                if !families.contains(family) {
                    families.push(*family);
                }
            }
        }
        if families.is_empty() {
            return Err("the GEMM family list is empty".to_owned());
        }
        Ok(families)
    }

    fn from_section(section: perf::TimingSection) -> Option<Self> {
        Some(match section {
            perf::TimingSection::Hc => Self::Hc,
            perf::TimingSection::Router => Self::Router,
            perf::TimingSection::Moe => Self::SharedExpert,
            perf::TimingSection::QsaAttention => Self::Qsa,
            perf::TimingSection::GdnProjection => Self::Gdn,
            perf::TimingSection::Ple => Self::Ple,
            perf::TimingSection::FinalHead => Self::FinalHead,
            perf::TimingSection::Other | perf::TimingSection::GdnConvRecurrent => return None,
        })
    }
}

/// The selection family of one `gemm` call (see [`GemmFamily`]).
fn gemm_family(weight: &str, section: perf::TimingSection) -> Option<GemmFamily> {
    if weight.starts_with("mtp.") {
        None
    } else if weight.contains("hyper_connection") {
        Some(GemmFamily::Hc)
    } else {
        GemmFamily::from_section(section)
    }
}

/// Whether one BF16 GEMM runs on the Triton `bf16_gemm` kernel: always
/// when no cuBLAS handle is loaded (`--gemm triton`), otherwise only for
/// families named in `--gemm-triton-ops`. Family-less GEMMs (MTP glue,
/// tuners' sections) follow the global choice.
fn gemm_use_triton(
    has_blas: bool,
    family: Option<GemmFamily>,
    triton_families: &[GemmFamily],
) -> bool {
    !has_blas || family.is_some_and(|family| triton_families.contains(&family))
}

/// Whether the fused MLP-input GEMM can ever run for this executor:
/// fused mode with cuBLASLt loaded and neither fused family routed
/// to Triton per-op. This one executor-static predicate gates the
/// footprint charge, the load-time weight build, the fused scratch
/// allocation and (with the per-M int8 guard in `fused_mlp_active`)
/// the step, so weights are never built for a route no step can take.
fn fused_mlp_enabled(
    mode: SmallGemm,
    has_blas: bool,
    triton_families: &[GemmFamily],
    qwen_shared_mlp_overlap: bool,
) -> bool {
    mode == SmallGemm::Fused
        && has_blas
        && !qwen_shared_mlp_overlap
        && !triton_families.contains(&GemmFamily::Router)
        && !triton_families.contains(&GemmFamily::SharedExpert)
}

/// Exact deduplicated non-vocab `(N, K)` BF16 GEMM shapes executed on cuBLASLt for a loaded rank
/// (Unit P23 startup-only autotuning). `lm_head` (`[VOCAB_SIZE, HIDDEN_SIZE]`) is handled
/// separately using the already-resident weight and head scratch buffers.
#[allow(clippy::too_many_arguments)]
fn startup_cublaslt_non_vocab_shapes(
    has_layers: bool,
    has_gdn: bool,
    has_qsa: bool,
    has_ple: bool,
    qkvz_bf16: bool,
    fused_mlp: bool,
    shared_int8: bool,
    head: bool,
    mtp_head: bool,
    triton_families: &[GemmFamily],
) -> Vec<(u32, u32)> {
    let mut shapes: Vec<(u32, u32)> = Vec::new();
    let mut push_unique = |n: usize, k: usize| {
        let pair = (n as u32, k as u32);
        if !shapes.contains(&pair) {
            shapes.push(pair);
        }
    };
    let on_cublas = |family: GemmFamily| !triton_families.contains(&family);

    if has_layers && on_cublas(GemmFamily::Hc) {
        push_unique(336, HC_WIDTH);
        push_unique(HC_WIDTH, 320);
    }
    if head && on_cublas(GemmFamily::Hc) {
        push_unique(320, HC_WIDTH);
        push_unique(HC_WIDTH, 320);
    }
    if has_gdn && on_cublas(GemmFamily::Gdn) {
        push_unique(96, HIDDEN_SIZE);
        push_unique(HIDDEN_SIZE, 6144);
        if qkvz_bf16 {
            push_unique(QKVZ_WIDTH, HIDDEN_SIZE);
        }
    }
    if has_qsa && on_cublas(GemmFamily::Qsa) {
        push_unique(qsa::QKV_INDEX_ROWS, HIDDEN_SIZE);
        push_unique(HIDDEN_SIZE, qsa::ATTENTION_WIDTH);
    }
    if has_ple && on_cublas(GemmFamily::Ple) {
        push_unique(PLE_KV_WIDTH, PLE_EMBED);
    }
    if has_layers {
        if fused_mlp {
            push_unique(FUSED_MLP_N, HIDDEN_SIZE);
            push_unique(HIDDEN_SIZE, SHARED_DOWN_K);
            if shared_int8 {
                // At M <= GEMV_MAX_M with shared_int8, fused_mlp_active is false so router + gate
                // still run unfused on cuBLASLt.
                push_unique(512, HIDDEN_SIZE);
                push_unique(1, HIDDEN_SIZE);
            }
        } else {
            if on_cublas(GemmFamily::Router) {
                push_unique(512, HIDDEN_SIZE);
            }
            if on_cublas(GemmFamily::SharedExpert) {
                push_unique(1, HIDDEN_SIZE);
                push_unique(SHARED_GATE_UP_N, HIDDEN_SIZE);
                push_unique(HIDDEN_SIZE, SHARED_DOWN_K);
            }
        }
    }
    if mtp_head {
        // MTP input fusion GEMMs (`mtp.fc_embedding.weight`, `mtp.fc_hidden.weight`).
        push_unique(HIDDEN_SIZE, HIDDEN_SIZE);
    }
    shapes
}

/// Whether `(m, n, k)` can actually dispatch to cuBLASLt during serving under the given
/// executor options. Skips shapes routed to `SmallGemm::Triton`, W8A16 `shared_int8` GEMVs (and
/// the mutually exclusive fused/unfused MLP-input split at `GEMV_MAX_M`), and `M > 64` (`M = 80`)
/// on the MTP drafter (whose max batch is `MAX_REQUESTS * HC_STREAMS = 64`).
fn startup_cublaslt_shape_active(
    m: u32,
    n: u32,
    k: u32,
    small_gemm: SmallGemm,
    fused_mlp: bool,
    shared_int8: bool,
    mtp_head: bool,
) -> bool {
    if mtp_head && m > (MAX_REQUESTS * HC_STREAMS) as u32 {
        return false;
    }
    if small_gemm == SmallGemm::Triton
        && small_gemm_triton_eligible(m, n, k)
        && small_gemm_partials_fit(m, n)
    {
        return false;
    }
    if shared_int8 {
        if m <= GEMV_MAX_M
            && ((n == SHARED_GATE_UP_N as u32 && k == HIDDEN_SIZE as u32)
                || (n == HIDDEN_SIZE as u32 && k == SHARED_DOWN_K as u32)
                || (fused_mlp && n == FUSED_MLP_N as u32 && k == HIDDEN_SIZE as u32))
        {
            return false;
        }
        if fused_mlp
            && m > GEMV_MAX_M
            && ((n == 512 && k == HIDDEN_SIZE as u32) || (n == 1 && k == HIDDEN_SIZE as u32))
        {
            return false;
        }
    }
    true
}

/// How the small per-layer BF16 GEMMs run at decode sizes (Unit RRR,
/// `docs/small-gemm.md`). Applies only to GEMMs that would otherwise go
/// to cuBLASLt (`--gemm cublas` without the family named in
/// `--gemm-triton-ops`); every other route is unchanged in all modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SmallGemm {
    /// Today's path: every BF16 GEMM on cuBLASLt, one launch per weight.
    #[default]
    Cublas,
    /// The three MLP-input projections (router, shared gate_up, shared
    /// gate) run as one cuBLASLt GEMM over load-time-concatenated
    /// weights, then split into the existing output buffers.
    Fused,
    /// Latency-bound shapes at M <= 16 run on the deterministic
    /// split-K tensor-core `bf16_small_gemm` Triton kernel.
    Triton,
}

impl SmallGemm {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "cublas" => Ok(Self::Cublas),
            "fused" => Ok(Self::Fused),
            "triton" => Ok(Self::Triton),
            _ => Err("--small-gemm must be cublas, fused, or triton".to_owned()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cublas => "cublas",
            Self::Fused => "fused",
            Self::Triton => "triton",
        }
    }
}

/// Row ceiling of the `bf16_small_gemm` build (`BLOCK_M = 16`).
const SMALL_GEMM_MAX_M: u32 = 16;
/// Weight-size ceiling for the Triton small-GEMM route. Every shape the
/// cuBLASLt tuning table measured as latency-bound (~15-17 us at
/// 180-610 GB/s) is at most 13.1 MiB (2560x2560); the next shape up,
/// 2560x6144 at 30 MiB, already reaches 768 GB/s and stays on cuBLASLt.
const SMALL_GEMM_MAX_WEIGHT_BYTES: u64 = 16 << 20;
/// Split-K factor of the `bf16_small_gemm` build; the reducer is the
/// `bf16_gemv_reduce/splitk8` build with the same factor.
const SMALL_GEMM_SPLIT_K: u32 = 8;

/// Whether [`SmallGemm::Triton`] takes this GEMM: decode-sized M and a
/// weight in the latency-bound band (see `docs/small-gemm.md`).
fn small_gemm_triton_eligible(m: u32, n: u32, k: u32) -> bool {
    (1..=SMALL_GEMM_MAX_M).contains(&m)
        && u64::from(n) * u64::from(k) * 2 <= SMALL_GEMM_MAX_WEIGHT_BYTES
}

/// Whether the FP32 split-K partials (`SMALL_GEMM_SPLIT_K * M * N`) fit
/// the shared `moe_splitk_partials` allocation the kernel borrows.
fn small_gemm_partials_fit(m: u32, n: u32) -> bool {
    (SMALL_GEMM_SPLIT_K as usize) * (m as usize) * (n as usize)
        <= MOE_SPLITS * MAX_FLAT_ROWS * 10 * HIDDEN_SIZE
}

/// Real output rows of the fused MLP-input GEMM: router (512) ||
/// shared gate_up (1280) || shared gate (1), all K = 2560 over
/// `mlp_input`.
const FUSED_MLP_ROWS: usize = 512 + SHARED_GATE_UP_N + 1;
/// Zero rows appended after the real rows so the fused GEMM's output
/// stride is 1800 instead of the odd 1793, which can push cuBLASLt
/// onto low-alignment kernels. The pad rows produce zero outputs in
/// scratch columns no slice copies, so the real rows are unchanged.
const FUSED_MLP_PAD_ROWS: usize = 7;
/// Padded output rows (the GEMM's N and the fused output stride).
const FUSED_MLP_N: usize = FUSED_MLP_ROWS + FUSED_MLP_PAD_ROWS;

/// One output slice of the fused MLP-input GEMM, in weight-row order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FusedMlpSlice {
    offset: usize,
    rows: usize,
}

/// The fused output slices: router, shared gate_up, shared gate. The
/// load-time weight concatenation and the per-step split copies both
/// follow this single table.
fn fused_mlp_slices() -> [FusedMlpSlice; 3] {
    [
        FusedMlpSlice {
            offset: 0,
            rows: 512,
        },
        FusedMlpSlice {
            offset: 512,
            rows: SHARED_GATE_UP_N,
        },
        FusedMlpSlice {
            offset: 512 + SHARED_GATE_UP_N,
            rows: 1,
        },
    ]
}

/// Device bytes of one layer's concatenated fused MLP weight.
const FUSED_MLP_LAYER_BYTES: usize = FUSED_MLP_N * HIDDEN_SIZE * 2;

fn fused_mlp_weight_name(layer: u32) -> String {
    format!("layers.{layer}.mlp.small_gemm_fused.weight")
}

/// Concatenates the router, shared gate_up and shared gate BF16 weight
/// rows (each `[rows, HIDDEN_SIZE]` bits) into the fused weight rows in
/// [`fused_mlp_slices`] order, followed by [`FUSED_MLP_PAD_ROWS`] zero
/// rows (the row width is read off the inputs, which tile the real
/// rows exactly).
fn concat_fused_mlp_bits(router: &[u16], gate_up: &[u16], gate: &[u16]) -> Vec<u16> {
    let mut fused = Vec::with_capacity(FUSED_MLP_N * HIDDEN_SIZE);
    fused.extend_from_slice(router);
    fused.extend_from_slice(gate_up);
    fused.extend_from_slice(gate);
    let width = fused.len() / FUSED_MLP_ROWS;
    fused.resize(fused.len() + FUSED_MLP_PAD_ROWS * width, 0);
    fused
}

const HC_RMS_SPLITS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HcKernels {
    #[default]
    Legacy,
    FusedElementwise,
    FusedExact,
}

impl HcKernels {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "legacy" => Ok(Self::Legacy),
            "fused-elementwise" => Ok(Self::FusedElementwise),
            "fused-exact" => Ok(Self::FusedExact),
            _ => Err("--hc-kernels must be legacy, fused-elementwise, or fused-exact".to_owned()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdnKernels {
    #[default]
    Legacy,
    FusedExact,
    /// Exact decode recurrence with smaller independent value tiles (Unit UUU).
    FusedBatch,
    /// Chunked WY prefill (Unit EEE): decode/MTP steps keep the
    /// legacy sequence; generation prefill chunks above
    /// [`MAX_TOKENS`] use the token-parallel conv and the chunked
    /// delta-rule recurrence (final state only, tolerance-level
    /// numerics vs the sequential kernel).
    ChunkPrefill,
    /// Raw SM80 CUDA sub-warp-private-row recurrence (Unit P1): decode/MTP
    /// uses `gdn_conv_prepare` + `gdn_recurrent_warp`; prefill uses
    /// `gdn_conv_prefill` + `gdn_conv_final_state` + `gdn_prefill_prepare`
    /// + `gdn_prefill_warp` (zero smem, zero barriers, exact sequential recurrence).
    CudaWarp,
    /// Hybrid GDN recurrence (Wave Q7b-1): generation prefill chunks use
    /// token-parallel conv + WY Tensor-Core `gdn_chunk_prefill` (same as
    /// `ChunkPrefill`), while decode/MTP steps use `gdn_conv_prepare` +
    /// SM80 CUDA `gdn_recurrent_warp` (same as `CudaWarp`).
    CudaHybrid,
    /// Raw SM80 CUDA Tensor-Core Chunk-64 WY GDN prefill + warp decode (Wave Q8a):
    /// generation prefill chunks `>= 64` tokens run `gdn_conv_prefill` +
    /// `gdn_conv_final_state` + `gdn_prefill_prepare` + `gdn_chunk64_wy_prep_cuda` +
    /// `gdn_chunk64_state_scan_cuda` (falling back to `gdn_prefill_warp` for `< 64`),
    /// while decode/MTP steps use `gdn_conv_prepare` + `gdn_recurrent_warp`.
    CudaChunk,
}

impl GdnKernels {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "legacy" => Ok(Self::Legacy),
            "fused-exact" => Ok(Self::FusedExact),
            "fused-batch" => Ok(Self::FusedBatch),
            "chunk-prefill" => Ok(Self::ChunkPrefill),
            "cuda-warp" => Ok(Self::CudaWarp),
            "cuda-hybrid" => Ok(Self::CudaHybrid),
            "cuda-chunk" => Ok(Self::CudaChunk),
            _ => Err(
                "--gdn-kernels must be legacy, fused-exact, fused-batch, chunk-prefill, cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            ),
        }
    }

    pub const fn uses_gdn_cuda(self) -> bool {
        matches!(self, Self::CudaWarp | Self::CudaHybrid | Self::CudaChunk)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum W8a16Backend {
    #[default]
    Triton,
    /// Dense Marlin (uint8b128, per-channel scales) for the W8A16
    /// qkvz projection and the W8A16 draft head; repacked
    /// copies stay next to the Triton-layout originals, which still
    /// serve the W8A16 tuner (Unit ZZ, docs in
    /// kernels/marlin_dense and `marlin_dense::repacked_bytes`).
    /// Calls are at most 16 rows; larger M (prefill chunks) splits
    /// into 16-row calls (Unit EEE, `marlin_dense::split_m`), or onto
    /// 32/48/64-row tiles under `MarlinDenseTiles::Wide` (Unit SSS).
    Marlin,
}

impl W8a16Backend {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "triton" => Ok(Self::Triton),
            "marlin" => Ok(Self::Marlin),
            _ => Err("--w8a16-backend must be triton or marlin".to_owned()),
        }
    }

    /// launch_marlin_dense_gemm splits every M into calls (marlin_dense::split_m), for
    /// prefill chunks and batched decode alike.
    fn use_marlin_for(self, tokens: u32) -> bool {
        matches!(self, Self::Marlin) && tokens > 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeAlign {
    #[default]
    Legacy,
    Warp,
}

impl MoeAlign {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "legacy" => Ok(Self::Legacy),
            "warp" => Ok(Self::Warp),
            _ => Err("--moe-align must be legacy or warp".to_owned()),
        }
    }

    fn kernel(self) -> &'static str {
        match self {
            Self::Legacy => "marlin_moe_align8",
            Self::Warp => "marlin_moe_align8_warp",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeBackend {
    #[default]
    Triton,
    Marlin,
    /// Marlin for M >= 2, the Triton kernels (with `--moe-tuning`) for
    /// M == 1. Both expert weight layouts stay resident, so the footprint
    /// grows by one full expert copy per layer
    /// (`marlin::HYBRID_LAYER_EXTRA_BYTES`); see docs/kernels-moe.md.
    MarlinHybrid,
}

impl MoeBackend {
    pub fn uses_marlin(self) -> bool {
        matches!(self, Self::Marlin | Self::MarlinHybrid)
    }

    /// The routed-expert backend for a step of `tokens` total tokens (M).
    /// Marlin measured ~0.5 ms/rank slower than the tuned Triton LUT16
    /// path at M == 1 and much faster from M == 2 up, hence the hybrid
    /// split; greedy decode and the MTP drafter run M == 1.
    fn use_marlin_for(self, tokens: u32) -> bool {
        match self {
            Self::Triton => false,
            Self::Marlin => true,
            Self::MarlinHybrid => tokens >= 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftHead {
    #[default]
    Bf16,
    W8a16,
}

impl DraftHead {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::W8a16 => "w8a16",
        }
    }
}

/// Row block of the W8A16 GEMV build (`gemv_n32_k128_w4`, BLOCK_N=32).
/// Its weight loads are unmasked, so a GEMV's N must be a multiple of it.
/// Pruned draft-head row alignment: a multiple of the GEMV's 32-row block and of dense Marlin's
/// 128-row N tile.
const DRAFT_VOCAB_ROW_ALIGN: usize = 128;

/// A pruned draft vocabulary (docs/mtp.md, Unit XX): the token ids the
/// MTP drafter's W8A16 head keeps, one per head row. The file's ids
/// (`tools/draft_vocab.py`) take the first rows in order; the rows up to
/// the next multiple of [`DRAFT_VOCAB_ROW_ALIGN`] hold the lowest token
/// ids the file lacks, so every head row is a distinct token id. The
/// drafter maps its winning row back through these ids, so every token it
/// emits, embeds for the next draft step, or hands to verification is a
/// full-vocabulary id; only drafts and acceptance can change, never an
/// emitted token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVocab {
    ids: Vec<i32>,
    file_len: usize,
}

impl DraftVocab {
    pub fn new(mut ids: Vec<i32>) -> Result<Self, ExecutorError> {
        if ids.is_empty() || ids.len() > VOCAB_SIZE {
            return Err(ExecutorError::InvalidPackage(format!(
                "a draft vocabulary holds 1..={VOCAB_SIZE} token ids, got {}",
                ids.len()
            )));
        }
        let mut seen = std::collections::HashSet::with_capacity(ids.len());
        for &id in &ids {
            if !(0..VOCAB_SIZE as i32).contains(&id) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "draft vocabulary id {id} is outside 0..{VOCAB_SIZE}"
                )));
            }
            if !seen.insert(id) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "draft vocabulary repeats token id {id}"
                )));
            }
        }
        let file_len = ids.len();
        // VOCAB_SIZE is a multiple of the alignment, so the fill always exists.
        let rows = file_len.next_multiple_of(DRAFT_VOCAB_ROW_ALIGN);
        ids.extend(
            (0..VOCAB_SIZE as i32)
                .filter(|id| !seen.contains(id))
                .take(rows - file_len),
        );
        Ok(Self { ids, file_len })
    }

    /// Every head row's token id: the file's ids, then the filled ones.
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    /// Head rows: a multiple of 128 (the GEMV's 32-row block and dense
    /// Marlin's N tile), so either backend serves it.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Ids that came from the file; the rest of [`Self::ids`] are fills.
    pub fn file_len(&self) -> usize {
        self.file_len
    }

    /// Device bytes of the pruned W8A16 head: int8 rows, one FP32 scale
    /// and one i32 mapped id per row.
    pub fn device_bytes(&self) -> usize {
        self.len() * (HIDDEN_SIZE + std::mem::size_of::<f32>() + std::mem::size_of::<i32>())
    }
}

/// Opt-in Marlin NVFP4 MoE block-size policy for Qwen 3.8 Flash Next (`--qwen-moe-block-size`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QwenMoeBlockSize {
    /// Always use `m8` tiles (default, bit-identical to All-21).
    #[default]
    M8,
    /// Use `m16` tiles for large prefill steps (`batch >= 256`), `m8` otherwise.
    M16,
    /// Use `m32` tiles for large prefill steps (`batch >= 256`), `m8` otherwise.
    M32,
    /// Use `m64` tiles for large prefill steps (`batch >= 256`), `m8` otherwise.
    M64,
    /// Adaptive: `m8` (`< 256`), `m16` (`256..512`), `m32` (`>= 512`).
    Auto,
    /// Adaptive up to M64 (Wave Q7b-2): `m8` (`< 256`), `m16` (`256..512`),
    /// `m32` (`512..1536`), `m64` (`>= 1536`).
    Auto64,
}

impl QwenMoeBlockSize {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "8" | "m8" => Ok(Self::M8),
            "16" | "m16" => Ok(Self::M16),
            "32" | "m32" => Ok(Self::M32),
            "64" | "m64" => Ok(Self::M64),
            "auto" => Ok(Self::Auto),
            "auto64" => Ok(Self::Auto64),
            _ => Err("--qwen-moe-block-size must be 8, 16, 32, 64, auto or auto64".to_owned()),
        }
    }

    pub const fn max_block_size(self) -> u32 {
        match self {
            Self::M8 => 8,
            Self::M16 => 16,
            Self::M32 | Self::Auto => 32,
            Self::M64 | Self::Auto64 => 64,
        }
    }

    pub const fn select_for_batch(self, batch: u32) -> u32 {
        match self {
            Self::M8 => 8,
            Self::M16 => {
                if batch >= 256 {
                    16
                } else {
                    8
                }
            }
            Self::M32 => {
                if batch >= 256 {
                    32
                } else {
                    8
                }
            }
            Self::M64 => {
                if batch >= 256 {
                    64
                } else {
                    8
                }
            }
            Self::Auto => {
                if batch >= 512 {
                    32
                } else if batch >= 256 {
                    16
                } else {
                    8
                }
            }
            Self::Auto64 => {
                if batch >= 1536 {
                    64
                } else if batch >= 512 {
                    32
                } else if batch >= 256 {
                    16
                } else {
                    8
                }
            }
        }
    }
}

/// Checks whether the loaded `router_cuda` pack supports fast alignment for the
/// requested `marlin_max_block` and `max_flat_rows`.
fn router_cuda_supports_fast_align(
    rc: &router_cuda::RouterCudaBackend<'_>,
    marlin_max_block: u32,
    flat: usize,
) -> bool {
    if !rc.has_marlin_align_fast() {
        return false;
    }
    let required_blocks: &[u32] = match marlin_max_block {
        64 => &[8, 16, 32, 64],
        _ => &[8, 16, 32],
    };
    required_blocks.iter().all(|&block_size| {
        rc.has_fast_align_block(block_size)
            && rc
                .fast_align_max_tokens(block_size)
                .is_some_and(|max_tokens| flat <= max_tokens as usize)
    })
}

/// Opt-in W8A16 dense projection family (`--int8-projections`, Wave Q3 / Wave Q6a / Wave D5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Int8ProjectionFamily {
    /// GDN `out_proj` [2560, 6144] (`gdn_out`). `in_proj_ba` [96, 2560] stays BF16:
    /// it is only 0.48 MB/layer, feeds GDN `exp()` decay, and pads to 128 (< SM count tiles).
    GdnOut,
    /// Shared-expert `gate_up_proj` [1280, 2560] and `down_proj` [2560, 640] (`shared`).
    Shared,
    /// QSA `qkv_index_proj` [13952, 2560] and `o_proj` [2560, 6144] (`qsa`).
    Qsa,
    /// Hyper-connection low-rank down [336, 10240] (final [320, 10240]) and up [10240, 320] (`hc`).
    Hc,
    /// PLE `kv_proj` [12800, 2560] (`ple`, exact multiple of 128).
    Ple,
    /// Final vocabulary head `lm_head.weight` [248320, 2560] (`lm_head`, exact multiple of 128).
    LmHead,
}

impl Int8ProjectionFamily {
    pub const ALL: [Self; 6] = [
        Self::GdnOut,
        Self::Shared,
        Self::Qsa,
        Self::Hc,
        Self::Ple,
        Self::LmHead,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GdnOut => "gdn_out",
            Self::Shared => "shared",
            Self::Qsa => "qsa",
            Self::Hc => "hc",
            Self::Ple => "ple",
            Self::LmHead => "lm_head",
        }
    }

    const fn gemm_family(self) -> GemmFamily {
        match self {
            Self::GdnOut => GemmFamily::Gdn,
            Self::Shared => GemmFamily::SharedExpert,
            Self::Qsa => GemmFamily::Qsa,
            Self::Hc => GemmFamily::Hc,
            Self::Ple => GemmFamily::Ple,
            Self::LmHead => GemmFamily::FinalHead,
        }
    }

    pub fn parse_list(text: &str) -> Result<Vec<Self>, String> {
        let mut families: Vec<Self> = Vec::new();
        for name in text.split(',') {
            let parsed: &[Self] = match name.trim() {
                "gdn_out" => &[Self::GdnOut],
                "shared" => &[Self::Shared],
                "qsa" => &[Self::Qsa],
                "hc" => &[Self::Hc],
                "ple" => &[Self::Ple],
                "lm_head" => &[Self::LmHead],
                "all" => &Self::ALL,
                other => {
                    return Err(format!(
                        "unknown int8 projection family {other:?} (use gdn_out, shared, qsa, hc, ple, lm_head or all)"
                    ));
                }
            };
            for family in parsed {
                if !families.contains(family) {
                    families.push(*family);
                }
            }
        }
        if families.is_empty() {
            return Err("the int8 projection family list is empty".to_owned());
        }
        Ok(families)
    }
}

fn int8_projection_shape(weight: &str) -> Option<(Int8ProjectionFamily, usize, usize)> {
    use Int8ProjectionFamily::{GdnOut, Hc, LmHead, Ple, Qsa, Shared};
    Some(if weight.ends_with(".linear_attn.out_proj.weight") {
        (GdnOut, HIDDEN_SIZE, ATTENTION_WIDTH)
    } else if weight.ends_with(".mlp.shared_expert.gate_up_proj.weight") {
        (Shared, SHARED_GATE_UP_N, HIDDEN_SIZE)
    } else if weight.ends_with(".mlp.shared_expert.down_proj.weight") {
        (Shared, HIDDEN_SIZE, SHARED_DOWN_K)
    } else if weight.ends_with(".self_attn.qkv_index_proj.weight") {
        (Qsa, QKV_INDEX_ROWS, HIDDEN_SIZE)
    } else if weight.ends_with(".self_attn.o_proj.weight") {
        (Qsa, HIDDEN_SIZE, ATTENTION_WIDTH)
    } else if weight.ends_with(".ple.kv_proj.weight") {
        (Ple, PLE_KV_WIDTH, PLE_EMBED)
    } else if weight.contains("hyper_connection")
        && weight.ends_with("input_mix_weight_down_block_inject.weight")
    {
        (Hc, 336, HC_WIDTH)
    } else if weight == "hyper_connection_mixer.input_mix_weight_down.weight" {
        (Hc, 320, HC_WIDTH)
    } else if weight.contains("hyper_connection") && weight.ends_with("input_mix_weight_up.weight")
    {
        (Hc, HC_WIDTH, 320)
    } else if weight == "lm_head.weight" {
        (LmHead, VOCAB_SIZE, HIDDEN_SIZE)
    } else {
        return None;
    })
}

const INT8_PADDED_N: usize = 384;

fn w8a16_copy_names(weight: &str) -> (String, String) {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    (
        format!("{stem}.sm80_w8a16_q"),
        format!("{stem}.sm80_w8a16_scale"),
    )
}

fn hc_w8a16_copy_names(weight: &str) -> (String, String) {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    (
        format!("{stem}.hc_w8a16_q"),
        format!("{stem}.hc_w8a16_scale"),
    )
}

fn hc_w8a16_resident_bytes(plan: &[(String, usize, usize)]) -> usize {
    plan.iter().map(|(_, n, k)| n * (k + 4)).sum()
}

fn int8_projection_plan(
    layers: &[u32],
    head: bool,
    families: &[Int8ProjectionFamily],
    present: impl Fn(&str) -> bool,
) -> Vec<(String, usize, usize)> {
    if families.is_empty() {
        return Vec::new();
    }
    let mut candidates: Vec<String> = Vec::new();
    for &layer in layers {
        for suffix in [
            "linear_attn.out_proj.weight",
            "mlp.shared_expert.gate_up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "self_attn.qkv_index_proj.weight",
            "self_attn.o_proj.weight",
            "ple.kv_proj.weight",
            "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
            "attn_hyper_connection.input_mix_weight_up.weight",
            "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight",
        ] {
            candidates.push(format!("layers.{layer}.{suffix}"));
        }
    }
    if head {
        candidates.push("hyper_connection_mixer.input_mix_weight_down.weight".to_owned());
        candidates.push("hyper_connection_mixer.input_mix_weight_up.weight".to_owned());
        candidates.push("lm_head.weight".to_owned());
    }
    candidates
        .into_iter()
        .filter_map(|name| {
            let (family, n, k) = int8_projection_shape(&name)?;
            (families.contains(&family) && present(&name)).then_some((name, n, k))
        })
        .collect()
}

fn int8_projection_resident_bytes(plan: &[(String, usize, usize)]) -> usize {
    plan.iter()
        .map(|(_, n, k)| marlin_dense::repacked_bytes(*n, *k))
        .sum()
}

fn int8_projection_replaced_bf16_bytes(plan: &[(String, usize, usize)]) -> usize {
    plan.iter().map(|(_, n, k)| n * k * 2).sum()
}

fn int8_projection_transient_bytes(plan: &[(String, usize, usize)]) -> usize {
    plan.iter()
        .map(|(_, n, k)| n * k + n * 4 + marlin_dense::padded_n(*n) * k)
        .max()
        .unwrap_or(0)
}

fn int8_projection_replace_peak_overhead(
    plan: &[(String, usize, usize)],
    defer_lm_head: bool,
) -> usize {
    // While replacing tensor i, all originals >= i are still resident alongside
    // already-repacked tensors < i (each <= 0.5x of its dropped BF16 original) plus
    // tensor i's repacked output and transient quantization/pack scratch.
    let mut running_delta: isize = 0;
    let mut max_overhead: usize = 0;
    for (name, n, k) in plan {
        let bf16 = n * k * 2;
        let repacked = marlin_dense::repacked_bytes(*n, *k);
        let transient = n * k + n * 4 + marlin_dense::padded_n(*n) * k;
        let step_peak = running_delta + (repacked + transient) as isize;
        if step_peak > 0 {
            max_overhead = max_overhead.max(step_peak as usize);
        }
        running_delta += repacked as isize;
        if !(defer_lm_head && name == "lm_head.weight") {
            running_delta -= bf16 as isize;
        }
    }
    max_overhead
}

#[derive(Clone, Debug)]
struct PrefillLastRows {
    rows: [u32; MAX_REQUESTS],
    len: usize,
}

impl Default for PrefillLastRows {
    fn default() -> Self {
        Self {
            rows: [0; MAX_REQUESTS],
            len: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExecutorOptions {
    pub gemm: GemmBackend,
    /// Unit P23 (`--cublaslt-autotune-startup`): run cuBLASLt BF16 GEMM autotuning
    /// ONCE at executor startup over the rank's fixed model shapes (zero mid-request
    /// tuning, zero steady-state VRAM overhead). Requires `--gemm cublas`. Default off.
    pub cublaslt_autotune_startup: bool,
    /// Unit P23 (`--cublaslt-tuning PATH`): load and `cublasLtMatmulAlgoCheck`-validate
    /// pre-tuned cuBLASLt BF16 GEMM algorithms from a static JSON table at startup.
    /// Requires `--gemm cublas`. Default None.
    pub cublaslt_tuning: Option<PathBuf>,
    /// In-memory cuBLASLt tuning seed loaded and validated before startup autotuning (Unit P23).
    /// Used by `load_engine` so rank 1 inherits rank 0's tuned plans and the MTP drafter inherits
    /// the merged table (including `lm_head` plans) without repeating startup tuning. Default None.
    pub cublaslt_seed_tuning: Option<CublasLtTuning>,
    /// Unit P23 (`--save-cublaslt-tuning PATH`): write tuned cuBLASLt BF16 GEMM
    /// algorithms to a static JSON table after startup autotuning. Requires
    /// `--cublaslt-autotune-startup`. Default None.
    pub save_cublaslt_tuning: Option<PathBuf>,
    /// BF16 GEMM families routed to the Triton `bf16_gemm` kernel even
    /// under `--gemm cublas` (`--gemm-triton-ops`); empty by default, so
    /// the global backend choice is unchanged until a GPU A/B says a
    /// family is faster on Triton at decode shapes (docs/perf-step.md).
    pub gemm_triton_families: Vec<GemmFamily>,
    /// Small decode-size BF16 GEMM routing (Unit RRR, `--small-gemm`);
    /// the default keeps every GEMM on its current backend. `Fused`
    /// builds one concatenated MLP-input weight per executed layer at
    /// load ([`FUSED_MLP_LAYER_BYTES`] each, originals stay resident);
    /// `Triton` needs the `bf16_small_gemm` kernel build.
    pub small_gemm: SmallGemm,
    /// Elementwise-only HC fusion. `FusedElementwise` applies up to
    /// [`MAX_TOKENS`] flattened rows; the bit-exact `FusedExact` subset
    /// applies at every step shape including 80-row prefill chunks.
    /// The default preserves the legacy sequence and both projection backends.
    pub hc_kernels: HcKernels,
    /// GDN conv/recurrent kernel selection: exact fusion for every decode
    /// step, <= [`MAX_TOKENS`] rows per request (`FusedExact`), or the chunked
    /// WY recurrence for long prefill chunks (`ChunkPrefill`, decode
    /// unchanged). The default preserves all five legacy launches.
    pub gdn_kernels: GdnKernels,
    /// Wave Q21 (`--gdn-decode-fast`): opt-in raw SM80 CUDA GDN decode fusion replacing
    /// `split_ba_bf16` + Triton `gdn_conv_prepare` with `gdn_conv_prepare_ba_cuda` on
    /// decode/MTP steps, and Triton `gdn_gated_rms_norm` with `gdn_gated_rms_norm_cuda`.
    /// Requires `--gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk`; 0 B extra VRAM; default off.
    pub gdn_decode_fast: bool,
    /// Wave D10c / Q50 (`--gdn-fused-norm`): fuse decode/MTP `gdn_gated_rms_norm` into the
    /// final arriving CTA of `gdn_recurrent_warp_k8_fused_norm` (keeps full 16 V_TILES/head,
    /// ~24 KB scratch at c1, requires `--gdn-decode-fast`; default off).
    pub gdn_fused_norm: bool,
    /// Wave v16 (Neon A1): opt-in GDN Rank-1 Delta Replay + ping-pong state + 16 KiB smem tree
    /// branch points (`default = false`; `0 B` VRAM delta when OFF). Cuts GDN recurrent pool to
    /// 2 rows/slot (freeing ~1.0–2.8 GiB VRAM) and replaces per-token 3 MiB FP32 state writes
    /// during decode/MTP verify with compact 33 KiB rank-1 deltas (`0 ULP` bit-exact).
    pub gdn_delta_replay: bool,
    /// Wave P5a (`--gdn-prefill-conv-fused`): opt-in fused SM80 CUDA prefill causal conv1d +
    /// SiLU + final conv_state update + L2-normalized q/k + v + direct in_proj_ba decay/beta
    /// (`gdn_conv_prepare_ba_prefill_cuda` in `gdn_chunk_cuda`), eliminating `split_ba_bf16`,
    /// Triton `gdn_conv_prefill` + `gdn_conv_final_state`, `gdn_prefill_prepare`, and the
    /// `63 MB/layer` `conv_output` HBM round-trip. Requires `--gdn-kernels cuda-chunk`;
    /// 0 B extra VRAM; zero decode changes; default off.
    pub gdn_prefill_conv_fused: bool,
    /// Wave P5c (`--gdn-prefill-norm-cuda`): opt-in dispatch of existing SM80 CUDA
    /// `gdn_gated_rms_norm_cuda` (from `gdn_cuda`) during prefill steps (`M = 1..=4096`)
    /// even when `--gdn-decode-fast` is off. Requires `--gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk`;
    /// 0 B extra VRAM; zero decode changes; default off.
    pub gdn_prefill_norm_cuda: bool,
    /// `tools/build_kernels.py --set gdn_cuda` output. Defaults to the sibling of `--kernels`.
    pub gdn_cuda_kernels: Option<PathBuf>,
    /// `tools/gdn_chunk_cuda.py` / `tools/build_kernels.py --set gdn_chunk_cuda` output
    /// (Wave Q8a, `--gdn-chunk-cuda-kernels`). Defaults to the sibling `gdn_chunk_cuda` of `--kernels`.
    pub gdn_chunk_cuda_kernels: Option<PathBuf>,
    /// Routed NVFP4 expert implementation; the default remains the existing Triton kernels.
    pub moe_backend: MoeBackend,
    /// Stable warp-histogram alignment for Marlin only. Default keeps Unit RR.
    pub moe_align: MoeAlign,
    /// `tools/build_kernels.py --set marlin_moe` output. Defaults to the sibling of `--kernels`.
    pub marlin_kernels: Option<PathBuf>,
    /// Unit P11 (`--marlin-moe-fast`): opt-in SM80 Marlin NVFP4 MoE fast kernel
    /// set (contiguous expert-grouped part1, `par_id == block_id` skip, 3-stage
    /// and N=256 tiles). Shares `MarlinBackend`'s repacked tensors and scratch
    /// with zero extra VRAM. Default off.
    pub marlin_moe_fast: bool,
    /// `tools/build_kernels.py --set marlin_moe_fast` output (`--marlin-moe-fast-kernels`).
    /// Defaults to the sibling `marlin_moe_fast` directory of `--kernels`.
    pub marlin_moe_fast_kernels: Option<PathBuf>,
    /// Optional variant override for `--marlin-moe-fast` (`--marlin-moe-fast-config`),
    /// either `auto` or a specific kernel symbol name for VM131 A/B benchmarking.
    pub marlin_moe_fast_config: Option<String>,
    /// W8A16 dense GEMM implementation; the default remains the Triton kernels.
    pub w8a16_backend: W8a16Backend,
    /// `tools/build_kernels.py --set marlin_dense` output. Defaults to the sibling of `--kernels`.
    pub marlin_dense_kernels: Option<PathBuf>,
    /// Opt-in fast draft/sampling path (`--fast-draft-sampling`):
    /// coalesced single-sync async D2H, graphed uneven batched drafter absorb,
    /// and Split-V CUDA `lm_topk` + fused `lm_argmax` (when `topk_cuda` is present).
    pub fast_draft_sampling: bool,
    /// Wave D10b / Q50 (`--fast-argmax-cuda`): replace 1-CTA Triton `lm_argmax` on greedy
    /// `M <= 16` steps with multi-CTA Split-V `lm_argmax_{split,merge}_cuda` (0 B extra VRAM)
    /// and fuse `mtp_hidden_norm` into `mtp_chain_step_link_v4_cuda` inside `--mtp-single-graph`.
    /// Requires `--fast-draft-sampling`; 100% bit-exact; default off.
    pub fast_argmax_cuda: bool,
    /// Wave D12 (`--fast-presence-topk20`): opt-in GPU presence-penalty bitmask inside
    /// `lm_topk20_penalized_{split,merge}_cuda` for solo Rank-1 target requests with
    /// `top_k <= 20`, `presence_penalty != 0`, `frequency_penalty == 0`, and
    /// `repetition_penalty == 1.0` (e.g. `--model-card-sampling`). Requires
    /// `--fast-draft-sampling`; ~31 KiB device + pinned staging on Rank 1 when active,
    /// 0 B when off; default off.
    pub fast_presence_topk20: bool,
    /// Wave P4b (`--fast-batch-topk`): opt-in `topk_cuda_v8` fast batch argmax (`M = 17..=64`)
    /// and multi-slot GPU presence-penalized top-20 (`M = 1..=64`, `batch >= 2` or `M > 8`)
    /// on Rank 1, keeping `c1` (`batch == 1`, `M <= 8`) untouched. Requires
    /// `--fast-draft-sampling`; ~498 KiB Rank-1 VRAM when sampled, 0 B when off; default off.
    pub fast_batch_topk: bool,
    /// `tools/build_kernels.py --set topk_cuda` output for `--fast-draft-sampling`.
    /// Defaults to the sibling `topk_cuda` directory next to `--kernels` if present.
    pub topk_cuda_kernels: Option<PathBuf>,
    /// Dense Marlin M tiles above 16 rows (`--marlin-dense-tiles`); the default keeps
    /// Unit EEE's <=16-row calls.
    pub marlin_dense_tiles: MarlinDenseTiles,
    /// Wave Q18 (`--marlin-dense-fast-decode`): opt-in multi-CTA high-occupancy SM80
    /// `M <= 8` decode tiles with exact per-kernel shared memory (default off).
    pub marlin_dense_fast_decode: bool,
    /// Wave D5 (`--marlin-dense-n32-decode`): opt-in zero-lock 3-stage SM80 `N=32`
    /// narrow-N (`N / 64 < sms`) decode/absorb tiles for `M <= 32` (default off; 0 B extra VRAM).
    pub marlin_dense_n32_decode: bool,
    /// Wave D8 (`--marlin-dense-sk4-decode`): opt-in coalesced `N=64` parallel self-cleaning
    /// `Split-K=4` 3-stage SM80 `m8` decode tile (`(N / 64) * 4 = 160` CTAs for `N=2560`;
    /// bit-exact fixed reduction order; default off; 0 B extra VRAM).
    pub marlin_dense_sk4_decode: bool,
    /// Wave P1a (`--marlin-dense-dequant-cublas`): opt-in prefill (`M >= 512`) lossless
    /// `.marlin` -> BF16 dequantization (`marlin_dense_dequant_bf16_cuda`) + `cuBLASLt`
    /// Tensor-Core BF16 GEMM using one reusable scratch buffer capped at `16384 * 2560 * 2 B`
    /// (`80 MiB`/GPU when on, `0 B` when off; never dequants `lm_head` / `draft_head`; default off).
    pub marlin_dense_dequant_cublas: bool,
    /// Wave P1b (`--marlin-dense-batch-decode`): opt-in multi-CTA occupancy + coalesced
    /// `Split-K=4` 3-stage SM80 batch-decode dispatch for `9 <= M <= 64` with exact per-kernel
    /// shared memory (leaves `M <= 8` and `M > 64` untouched; `0 B` extra VRAM; default off).
    pub marlin_dense_batch_decode: bool,
    /// Optional diagnostic override for `--marlin-dense-fast-decode`
    /// (`--marlin-dense-decode-config auto|NAME`).
    pub marlin_dense_decode_config: Option<String>,
    /// Tuning table written by `layer0-run --tune`; without one the default W8A16 build runs.
    pub w8a16_tuning: Option<PathBuf>,
    /// Tuning table written by `layer0-run --tune-moe`; without one the default MoE builds run.
    pub moe_tuning: Option<PathBuf>,
    /// Build int8 per-row copies of the shared-expert gate_up/down weights
    /// at load and run them through the W8A16 GEMV builds at M <= 5
    /// (Unit WW, docs/kernels-moe.md). Off by default: this changes
    /// numerics versus the BF16 shared expert like the int8 qkvz copy
    /// does, and costs [`SHARED_INT8_LAYER_BYTES`] per executed layer.
    pub shared_int8: bool,
    /// Unit P2: parallelize PLE gather+dequant, eliminate redundant zero-fills
    /// and H2D metadata uploads, overlap rank-0 host staging with peer copy wait,
    /// run rank-0 commit concurrently while GPU 1 drafts, and keep a persistent
    /// device-1 worker thread. Opt-in (default false); bit-exact numerics.
    pub fast_pipeline_stage: bool,
    /// Unit P26v2 (`--fast-ple-stage`): opt-in bit-exact parallel PLE+embedding host
    /// staging pool with a lightweight 2-thread background speculative prefetcher
    /// (streaming bonus + draft tokens ahead of rank-0 decode staging), parallel
    /// per-chunk `madvise(MADV_WILLNEED)` on unprefetched prefill chunks, and x86_64
    /// L1 software prefetching. Default off (zero spawned threads, zero extra memory).
    pub fast_ple_stage: bool,
    /// Unit P6b (`--moe-zero-copy-overlap`): eliminate per-layer strided D2D
    /// split copies, use the 1-warp SM80 CUDA router + strided MoE kernels
    /// when `router_cuda` is loaded, and overlap the shared expert on a
    /// persistent secondary CUDA stream inside CUDA graph capture. Off by default.
    pub moe_zero_copy_overlap: bool,
    /// Wave D5 (`--qwen-shared-mlp-overlap`): unfuse `shared_expert.gate_up_proj` from
    /// `router` (keeping `router` strictly BF16) and fork `moe_aux` before `router` so
    /// the entire shared expert overlaps with `router` + `router_top10` + `moe_align` +
    /// routed MoE (requires `--moe-zero-copy-overlap`; 0 B extra VRAM; default off).
    pub qwen_shared_mlp_overlap: bool,
    /// `tools/build_kernels.py --set router_cuda` output (`--router-cuda-kernels`).
    /// Defaults to the sibling `router_cuda` directory of `--kernels` when present.
    pub router_cuda_kernels: Option<PathBuf>,
    /// Inclusive sub-range of the package's layers to execute; None runs all of them.
    pub layers: Option<(u32, u32)>,
    /// Directory holding checkpoint files for PLE and by-reference device weights.
    pub host_dir: Option<PathBuf>,
    /// The package's validated host tensors; required for PLE and by-reference weights. Runners
    /// fill this from `host_dir` with [`open_host_tensors`].
    pub host_tensors: Option<Arc<HostTensors>>,
    /// `tools/build_kernels.py --set qsa` output; required when the range has a QSA layer.
    pub qsa_kernels: Option<PathBuf>,
    /// Per-request QSA cache capacity in positions (a multiple of 64); None means
    /// [`DEFAULT_MAX_CONTEXT`].
    pub max_context: Option<usize>,
    /// Request slots, 1..=[`MAX_REQUESTS`]; None means [`MAX_REQUESTS`]. The per-slot device
    /// pools are allocated for this many requests, so fewer slots leave room for a larger
    /// `max_context` (`--slots`, docs/slots.md).
    pub slots: Option<usize>,
    /// Allocate per-layer input buffers so a request may carry [`DecodeRequest::layer_inputs`]
    /// (isolated capture runs feed every layer vLLM's own inputs).
    pub layer_inputs: bool,
    /// Timed steps record an event pair around every kernel for a per-kernel breakdown. Off,
    /// they record only the step's start and end, so host enqueue is not inflated by the events.
    pub kernel_timing: bool,
    /// Capture each fixed-shape step bucket into a CUDA graph on first use and replay it
    /// with one `cuGraphLaunch` per step after the usual input uploads. Off by default;
    /// the eager path is unchanged when off. See `launch_step_graphed`.
    pub cuda_graph: bool,
    /// Project in_proj_qkvz from the BF16 weight instead of the W8A16 copy (diagnostic:
    /// separates kernel errors from int8 rounding). None reads the `SM80_QKVZ_BF16`
    /// environment variable once, at executor load.
    pub qkvz_bf16: Option<bool>,
    /// Run the final HC mixer + lm_head + device argmax after the last layer
    /// (docs/rank1.md). Requires the package's head tensors and the lm_argmax kernel.
    pub final_head: bool,
    /// Run the same mixer + lm_head + argmax tail for the MTP draft layer
    /// (package layer [`MTP_LAYER`], docs/mtp.md). Mutually exclusive with
    /// `final_head` and `pipeline_payload`.
    pub mtp_head: bool,
    /// Weight format for the MTP draft head only. The target verify head always stays BF16.
    pub draft_head: DraftHead,
    /// Pruned draft vocabulary for the MTP W8A16 draft head (Unit XX):
    /// the drafter builds its int8 head from only these lm_head rows and
    /// maps argmax rows back to full ids on device. None keeps the full
    /// vocabulary. Only an `mtp_head` executor with
    /// `draft_head == W8a16` consumes it; other ranks ignore it like
    /// `draft_head` itself.
    pub draft_vocab: Option<Arc<DraftVocab>>,
    /// Also download the head's per-token pre-mixer multi-stream rows
    /// (`multi_hidden`, docs/mtp.md) and every token's argmax in generation
    /// outputs. Implied by `mtp_head`; on rank 1 it feeds the drafter.
    pub head_multi: bool,
    /// The package carries no `lm_head.weight`; another executor's buffer is
    /// installed after load with `install_shared_lm_head` (vLLM shares the
    /// target head with the drafter, docs/mtp.md). Requires a head mode.
    pub external_lm_head: bool,
    /// Also download the head logits in generation steps and record each
    /// row's top-2 margin (near-tie analysis, docs/mtp.md). Diagnostic:
    /// the download + host scan perturbs step timing. Requires a head mode.
    pub head_margins: bool,
    /// On sampled steps also download each sampled row's logits and fail the
    /// step when the host's own top candidates differ from `lm_topk`'s
    /// (docs/sampling.md). Diagnostic and slow. Requires `final_head`.
    pub head_topk_check: bool,
    /// Materialize the last layer's delayed tuple as the [T, 10240] PP boundary payload.
    pub pipeline_payload: bool,
    /// Diagnostic worst-element dump directory (`layer0-run --dump-worst DIR`): capture
    /// and replay runs write `worst.json` there (see [`dump`]). Also makes every step
    /// download the native router logits and MoE inputs the dump explains router
    /// mismatches with; without it those histories are dummy buffers and step outputs
    /// carry empty rows.
    pub dump_worst: Option<PathBuf>,
    /// Worst elements kept per (mode, layer, output) in the dump; 0 means
    /// [`dump::DEFAULT_TOP`].
    pub dump_worst_top: usize,
    /// Unit P4a opt-in QSA decode fast path (`--qsa-decode-fast`): contiguous
    /// direct-page split/direct attention, packed-5 compressed-key scorer,
    /// and bucketed decode score grid (preserves `default_splits` for bit-exactness).
    pub qsa_decode_fast: bool,
    /// Wave Q23b (`--qsa-prep-overlap`): overlap decode `qsa_qk_norm_rope_cache` (on
    /// main stream) with `qsa_index_prep` (on `moe_aux` stream) inside CUDA graphs.
    /// Zero extra VRAM; default off.
    pub qsa_prep_overlap: bool,
    /// Wave P3 (`--qsa-prep-overlap-prefill`): overlap prefill `qsa_qk_norm_rope_cache` (on
    /// main stream) with `qsa_index_prep` (`WRITE_RING = False` prefill spec on `moe_aux`
    /// stream) before joining prior to `qsa_index_ring_write`. Zero extra VRAM; default off.
    pub qsa_prep_overlap_prefill: bool,
    /// Unit P4b opt-in raw SM80 CUDA 12-bit smem-histogram QSA selector
    /// (`--qsa-cuda-select`), replacing both prefill `qsa_select` and decode
    /// `parallel_selector` with a single bit-exact kernel launch.
    pub qsa_cuda_select: bool,
    /// Wave Q31 opt-in 4-kernel multi-CTA split-block QSA histogram selector
    /// (`--qsa-cuda-select-split`, requires `--qsa-cuda-select`): activates on
    /// decode when `M <= 16 && scores_tokens >= 20480` (~0.72 MiB scratch when
    /// enabled, 0 B when off).
    pub qsa_cuda_select_split: bool,
    /// `tools/build_kernels.py --set qsa_cuda` output. Defaults to the sibling
    /// `qsa_cuda` directory next to `--kernels`.
    pub qsa_cuda_kernels: Option<PathBuf>,
    /// Unit P14 opt-in raw SM80 CUDA QSA prefill attention kernel
    /// (`--qsa-prefill-fast`), replacing `qsa_attention` /
    /// `qsa_attention_direct_pages` on prefill chunks with Tensor-Core
    /// `cp.async` FlashAttention-2 and wave-balanced split-K.
    pub qsa_prefill_fast: bool,
    /// Unit P19 opt-in raw SM80 CUDA QSA decode attention (`--qsa-decode-cuda`),
    /// extending the `qsa_prefill_cuda` SM80 FlashAttention-2 cubin to decode
    /// steps (`!step.prefill`) with static CUDA-graph-safe split-K.
    pub qsa_decode_cuda: bool,
    /// Optional split-K override for `--qsa-decode-cuda`
    /// (`--qsa-decode-cuda-splits auto|1|2|4|8|16|32`). `None` uses `Auto`.
    pub qsa_decode_cuda_splits: Option<QsaDecodeCudaSplits>,
    /// Wave D3 opt-in balanced deep-context decode split-K heuristic (`--qsa-decode-splits-v2`,
    /// requires `--qsa-decode-cuda`, 0 B extra VRAM, default off): `M == 1 -> 32` splits,
    /// `2 <= M <= 8 -> 16` splits, `M > 8` identical to v1; clamped to pack `MAX_SPLITS`
    /// and `partial_slots / M`.
    pub qsa_decode_splits_v2: bool,
    /// Wave D3 opt-in 2-tier coarse CUDA graph score buckets (`--qsa-coarse-graph-buckets`,
    /// 0 B extra VRAM, default off): buckets decode `visible_blocks` into `<= 20,480`
    /// (`80k` tokens, single-CTA select) and `> 20,480` (`max_context / 4`, split select).
    pub qsa_coarse_graph_buckets: bool,
    /// `tools/build_kernels.py --set qsa_prefill_cuda` output. Defaults to the
    /// sibling `qsa_prefill_cuda` directory next to `--kernels`.
    pub qsa_prefill_cuda_kernels: Option<PathBuf>,
    /// Unit P25 opt-in raw SM80 CUDA BF16 Tensor-Core tiled QSA index scorer
    /// (`--qsa-scores-cuda`), replacing `qsa_index_scores` /
    /// `qsa_index_scores_full80` / `qsa_index_scores_direct` on prefill chunks
    /// with zero extra VRAM while leaving decode scoring invariant.
    pub qsa_scores_cuda: bool,
    /// Wave Q31 opt-in raw SM80 CUDA BF16 Tensor-Core tiled QSA decode scorer
    /// (`--qsa-scores-cuda-decode`, requires `--qsa-scores-cuda`): dispatches
    /// decode `qsa_index_scores` (`M <= 8` via `m8`, `M > 8` via `m16`) with
    /// bucketed CUDA-graph-safe grid visibility and 0 B extra VRAM.
    pub qsa_scores_cuda_decode: bool,
    /// Wave P3 opt-in prefill `BLOCK_M = 32` QSA index scorer (`--qsa-scores-prefill-m32`,
    /// requires `--qsa-scores-cuda`): dispatches `qsa_index_scores_m32_cuda` on prefill
    /// chunks with `tokens >= 32` when present in `qsa_scores_cuda`, halving `K_idx` HBM reads
    /// with 0 B extra VRAM; default off.
    pub qsa_scores_prefill_m32: bool,
    /// `tools/build_kernels.py --set qsa_scores_cuda` output. Defaults to the
    /// sibling `qsa_scores_cuda` directory next to `--kernels`.
    pub qsa_scores_cuda_kernels: Option<PathBuf>,
    /// Opt-in maximum flattened rows per step (`80..=4096`, `--max-step-tokens` in `layer0-run`
    /// or derived from `--prefill-chunk` > 80 in `sm80-serve`). `None` keeps the default
    /// [`MAX_STEP_TOKENS`] = 80 with zero extra VRAM.
    pub max_step_tokens: Option<usize>,
    /// Wave Q27 opt-in maximum decode/MTP tokens per request (`5..=8`, default `None` -> `5`
    /// with 0 B extra VRAM). Values `6..=8` use the `k8` rollback/GDN/PLE/QSA-ring kernels
    /// and require `--gdn-decode-fast` + `gdn_cuda` `k8` + `layer0` `k8` kernels.
    pub max_decode_tokens: Option<usize>,
    /// Wave Q27 VRAM optimization: share the extra `max_decode_tokens - 5` GDN recurrent
    /// rows across slots instead of allocating stride-8 recurrent rows per slot. Requires
    /// `max_decode_tokens > 5`, and restricts `> 5`-token decode steps to `batch == 1`.
    pub c1_shared_recurrent_k8: bool,
    /// Wave Q1b / Q7b (`--qwen-moe-block-size`): Marlin NVFP4 MoE tile block-size policy (`8`,
    /// `16`, `32`, `64`, `auto`, or `auto64`). Default `M8` keeps exact All-21 behavior.
    pub qwen_moe_block_size: QwenMoeBlockSize,
    /// Wave Q1b / Q7b (`--qwen-moe-m32-n256`): prefer `N=256` tiles for `m32`/`m64` Marlin MoE launches.
    pub qwen_moe_m32_n256: bool,
    /// Wave Q13 (`--qwen-moe-fused-swiglu`): fuse uncapped SiLU-and-mul directly into Marlin NVFP4
    /// W13 epilogue via load-time half-interleaved W13 repack, reclaiming `marlin.gate_up` VRAM.
    pub qwen_moe_fused_swiglu: bool,
    /// Wave Q23a (`--qwen-moe-m8-grid4`): launch M8 single-K-warp Marlin NVFP4 W13 (`prob_k >= 2560`)
    /// at 4 CTAs/SM (`grid = sms * 4`) on decode while keeping W2 (`prob_k < 2560`) at 3 CTAs/SM.
    /// Requires `--marlin-moe-fast`; zero extra VRAM; default off.
    pub qwen_moe_m8_grid4: bool,
    /// Wave v16 (`--qwen-moe-m32-grid3`): launch M32 single-K-warp Marlin NVFP4 large prefill
    /// (`pairs >= 512`, `prob_k >= 2304`) at up to 3 CTAs/SM (`grid = sms * 3`) instead of 2.
    /// Requires `--marlin-moe-fast`; zero extra VRAM; default off.
    pub qwen_moe_m32_grid3: bool,
    /// Wave D1 / Q41 (`--qwen-moe-m8-dp`): use persistent zero-lock data-parallel M8 Marlin NVFP4
    /// Tensor-Core tiles at `M <= 8` (`t32_n64` at `M == 1`, `t64_n128` at `2 <= M <= 8`), leaving
    /// `M > 8` and `m16`/`m32`/`m64` untouched. Requires `--marlin-moe-fast`; zero extra VRAM; default off.
    pub qwen_moe_m8_dp: bool,
    /// Wave D10a / Q50 (`--qwen-moe-w2-dp`): dispatch `t32_n64[_swiglu]` zero-lock DP ONLY on
    /// W2 (`prob_k <= 640`, `pairs <= 80`) and `M == 1` Layer 48 (`pairs <= 10`), leaving
    /// target `M = 2..=8` W13 (`prob_k >= 2560`) untouched on `n256_t128_s3[_swiglu]`.
    /// Requires `--marlin-moe-fast`; zero extra VRAM; default off.
    pub qwen_moe_w2_dp: bool,
    /// Wave P3 (`--qwen-moe-w2-dp-batch`): lift the `pairs <= 80` cap on `--qwen-moe-w2-dp`
    /// up to `pairs <= 640` (`M <= 64`, W2 `m8_k64_n64_t32_s3` zero-lock DP with fixed
    /// graph-safe `grid = sms * 12`). Requires `--qwen-moe-w2-dp`; 0 B extra VRAM; default off.
    pub qwen_moe_w2_dp_batch: bool,
    /// Wave Q1b (`--qwen-fast-moe-align`): use `router_cuda`'s 1024-thread fast alignment even
    /// for `81..=256` chunks (auto-used above 256 or for `m16`/`m32`).
    pub qwen_fast_moe_align: bool,
    /// Wave P3 (`--qwen-fast-moe-align-decode`): allow `marlin_moe_align8_fast_e512_k10` for
    /// `9 <= batch <= MAX_STEP_TOKENS` (80) on `block_size == 8` decode/batched steps instead
    /// of only `batch > 80`. Requires Marlin MoE; 0 B extra VRAM; default off.
    pub qwen_fast_moe_align_decode: bool,
    /// Wave Q7a (`--qwen-fused-router-align`): fuse `router_top10_cuda` + `marlin_moe_align8`
    /// into one `router_top10_align8_fused_e512_k10` launch for decode (`M <= 16`, `block_size == 8`).
    pub qwen_fused_router_align: bool,
    /// Wave D9 / Q49 (`--qwen-router-align-v2`): fuse no-512-exp/div top-10 router + `M <= 8`
    /// bitonic align8 (`router_top10_align8_m8_v2_e512_k10`) and vectorized `uint4`
    /// `moe_reduce_shared_gate_strided_bf16_v2` for `1 <= M <= 8` (`E == 512, top_k == 10,
    /// block_size == 8`), leaving `M > 8` untouched. Requires `--moe-zero-copy-overlap` and
    /// `--moe-backend marlin`; `0 B` extra VRAM; default off.
    pub qwen_router_align_v2: bool,
    /// Wave P3 (`--qwen-moe-reduce-v2-all-m`): lift the `tokens <= 8` restriction on
    /// vectorized `uint4` `moe_reduce_shared_gate_strided_bf16_v2` across all `M = 1..=4096`.
    /// Requires `--moe-zero-copy-overlap`; 0 B extra VRAM; bit-exact; default off.
    pub qwen_moe_reduce_v2_all_m: bool,
    /// Wave v16 (Neon A12): 128-thread (4 warps/CTA) uint4 MoE reduce + shared-expert gate
    /// (`moe_reduce_shared_gate_strided_bf16_v3`, requires `--moe-zero-copy-overlap`; `0 B` VRAM; default off).
    pub qwen_moe_reduce_v3: bool,
    /// Wave v16 (Neon A3): upload 1x BF16 embed + raw FP8 PLE over PCIe (`78.64 -> 23.59 MB` at M=3072)
    /// and expand on GPU via `embed_broadcast_ple_fp8_lut_cuda` (`0 ULP` bit-exact; requires
    /// `--moe-zero-copy-overlap` + `--fast-ple-stage`; default off).
    pub fast_gpu_embed_ple_upload: bool,
    /// Wave v16 (Astra A2): collapse `qsa_select*` + `qsa_tree_remap_selection` into a single
    /// zero-smem `qsa_tree_short_selection_cuda` launch when `visible_blocks <= 512` (`scores_tokens == 0`).
    /// Requires `--mtp-tree-spec` + `--qsa-cuda-select`; `0 B` extra VRAM; default off.
    pub mtp_tree_implicit_short_selection: bool,
    /// Wave v16 (Astra A8): dispatch 1-head-per-CTA (`Grid: (M, 24, 1)`, 1 warp/CTA)
    /// `qsa_prefill_attn_merge_one_head_cuda` for split-K QSA merge at `M <= 8`.
    /// Requires `--qsa-decode-cuda` or `--qsa-prefill-fast`; `0 B` extra VRAM; default off.
    pub qsa_merge_one_head_cta: bool,
    /// Wave v16 (Neon A7 / Astra A5): emit BF16 `q` directly in fused GDN prefill conv+prepare
    /// (`gdn_conv_prepare_ba_prefill_v4_cuda`) and read BF16 `q` + emit coalesced `uint4` `o`
    /// stores in `gdn_chunk64_state_scan_v4_cuda` (`0 ULP` bit-exact; requires
    /// `--gdn-kernels cuda-chunk` + `--gdn-prefill-conv-fused`; `0 B` extra VRAM; default off).
    pub gdn_prefill_chunk_v4: bool,
    /// Wave v16 (Neon A4 / Astra A14): fuse BF16 `hc_up` GEMM + `hc_gated_mix_chunks` into
    /// `hc_up_gated_mix_bf16_large_m_cuda` for `M > qwen_hc_cuda_max_m`, eliminating
    /// `scratch.gates` HBM traffic (`-12.08 GB/chunk` at `M=3072`). Requires `--qwen-hc-cuda`;
    /// `0 B` extra VRAM; default off.
    pub qwen_hc_up_bf16_fused_large_m: bool,
    /// Wave v16 (Neon A9): dispatch 2-K-warp zero-lock DP `marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp_swiglu`
    /// for `2 <= M <= 8` (`11 <= pairs <= 80`) MoE W13 projections. Requires `--marlin-moe-fast` +
    /// `--qwen-moe-fused-swiglu`; `0 B` extra VRAM; default off.
    pub qwen_moe_dp_v2: bool,
    /// Wave Q5d (`--qwen-hc-cuda`): opt-in SM80 CUDA Hyper-Connections backend (`off`, `bf16`, `w8a16`).
    pub qwen_hc_cuda: QwenHcCudaMode,
    /// `tools/build_kernels.py --set hc_cuda` output for `--qwen-hc-cuda`.
    /// Defaults to the sibling `hc_cuda` directory next to `--kernels`.
    pub qwen_hc_cuda_kernels: Option<PathBuf>,
    /// Maximum flattened token count `M` (`1..=64`, default `16`) that uses fused `hc_down_*_fused_cuda`
    /// + `hc_up_gated_mix_*_cuda` (`17..=64` uses Wave P3 `hc_cuda_v6` repacked `m64` kernels and
    /// requires `--qwen-hc-cuda w8a16 --qwen-hc-cuda-v5`); larger `M` keep `hc_combine_norm_cuda`
    /// and fall back to cuBLASLt.
    pub qwen_hc_cuda_max_m: usize,
    /// Wave Q26-up (`--qwen-hc-up-repacked`): opt-in load-time MMA repack of W8A16
    /// `input_mix_weight_up` int8 weights (`0 B` extra steady-state VRAM; requires
    /// `--qwen-hc-cuda w8a16` and a 7-entry `hc_cuda` pack).
    pub qwen_hc_up_repacked: bool,
    /// Wave D6 (Q46) / Wave D11a (`--qwen-hc-cuda-v5`): opt-in stream-fused `combine_norm + hc_down`
    /// (`M <= 5`) + load-time in-place MMA repack of W8A16 `W_down_q` (`M = 6..=16` via
    /// `hc_down_w8a16_repacked_fused_cuda`) + vectorized `hc_up_v2` (`M <= 8`; `M = 9..=16` uses
    /// `hc_up_gated_mix_w8a16_repacked_cuda`; `0 B` extra steady-state VRAM; requires
    /// `--qwen-hc-cuda w8a16` and an 11-entry `hc_cuda` pack).
    pub qwen_hc_cuda_v5: bool,
    /// Wave P5b (`--qwen-hc-gated-mix-cuda`): opt-in vectorized `uint4` SM80 CUDA
    /// `hc_gated_mix_chunks_cuda` replacing Triton `hc_gated_mix_chunks` on the prefill
    /// path (`M > qwen_hc_cuda_max_m`, arbitrary `M = 1..=4096`). Requires `--qwen-hc-cuda bf16|w8a16`
    /// and a 14-entry `hc_cuda` v7 pack; 0 B extra VRAM; zero decode changes; default off.
    pub qwen_hc_gated_mix_cuda: bool,
    /// Wave Q1b (`--qwen-prefill-last-logits`): during generation prefill, run `lm_head` +
    /// argmax/topk only on each request's last token (and skip completely on non-final chunks).
    pub qwen_prefill_last_logits: bool,
    /// Wave P3 (`--qwen-skip-prefill-final-hc`): when `--qwen-prefill-last-logits` is active,
    /// skip the wasted FinalHC mixer on non-final prefill chunks (materializing `streams_a` via
    /// `hc_combine` on Rank 1 for bit-exact MTP `target_multi`, skipping all of FinalHC on MTP
    /// absorb) and slice FinalHC mixer to each request's last row on final prefill chunks.
    /// Requires `--qwen-prefill-last-logits`; 0 B extra VRAM; default off.
    pub qwen_skip_prefill_final_hc: bool,
    /// Wave Q1b (`--qwen-slim-scratch`): generation-only slim scratch sharing per-layer QSA
    /// `scores`/`selection`/`gated` buffers and omitting capture/isolated buffers so `chunk=512/1024`
    /// fits comfortably below All-21's `chunk=256` VRAM.
    pub qwen_slim_scratch: bool,
    /// Wave Q2a (`--qwen-skinny-bf16`): opt-in lossless skinny-M BF16 GEMM routing
    /// (`off`, `scalar`, `tc-reg`, `auto`) using `inkling_ops_cuda`.
    pub qwen_skinny_bf16: SkinnyBf16Mode,
    /// `tools/build_kernels.py --set inkling_ops_cuda` output for `--qwen-skinny-bf16`.
    /// Defaults to the sibling `inkling_ops_cuda` directory next to `--kernels`.
    pub qwen_skinny_bf16_kernels: Option<PathBuf>,
    /// Wave D7 / Q47 (`--qwen-fused-mlp-tc`): opt-in zero-global-split-K SM80
    /// Tensor-Core BF16 GEMM (`bf16_gemm_tc_m8`) for `fused_mlp` (`[1800, 2560]`
    /// at `1 <= M <= 8`; leaves `M > 8` and all other GEMMs on cuBLASLt).
    /// Requires `--small-gemm fused`; `0 B` extra VRAM; 100% BF16 lossless; default off.
    pub qwen_fused_mlp_tc: bool,
    /// `tools/build_kernels.py --set small_gemm_cuda` output for `--qwen-fused-mlp-tc`.
    /// Defaults to the sibling `small_gemm_cuda` directory next to `--kernels`.
    pub small_gemm_cuda_kernels: Option<PathBuf>,
    /// Wave Q3b / Q6a (`--int8-projections`): opt-in W8A16 dense projection families on Marlin dense
    /// (`gdn_out`, `shared`, `qsa`, `hc`, `lm_head`, or `all`). Empty by default.
    pub int8_projections: Vec<Int8ProjectionFamily>,
    /// Wave Q3b / Q6a (`--int8-projections-replace`): route ALL `M` (decode + prefill via wide Marlin
    /// tiles) through the repacked W8A16 copies and drop the BF16 originals to free ~2+ GiB VRAM.
    pub int8_projections_replace: bool,
    /// Wave Q6a: when `int8_projections_replace` covers `Int8ProjectionFamily::LmHead`, keep
    /// `lm_head.weight` BF16 resident until the caller invokes
    /// [`Layer0Executor::drop_replaced_bf16_lm_head`] (used by `sm80-serve` so the MTP drafter
    /// can share or quantize from rank 1's BF16 head before it is freed).
    pub defer_replaced_lm_head_drop: bool,
    /// Wave Q14 (`--pp-peer-double-buffer`): allocate a dedicated `peer_staging` buffer
    /// (`max_flat_rows * HC_WIDTH * 2` bytes) on rank 0 (`pipeline_payload` only) so
    /// overlapped prefill copies `streams_a -> peer_staging` at the end of rank 0's step
    /// after waiting on the previous chunk's peer-copy completion event. Default off
    /// (0 B VRAM delta when off or on rank 1 / drafter).
    pub pp_peer_double_buffer: bool,
    /// Wave P2 (`--pp-prefill-async-dma`): allocate a dedicated GPU-1 async P2P DMA
    /// stream + second receive staging slot (`max_flat_rows * HC_WIDTH * 2` bytes on
    /// `final_head && !mtp_head` rank 1) and a dedicated MTP embed H2D stream +
    /// device/pinned staging buffer (`max_flat_rows * HIDDEN_SIZE * 2` bytes on
    /// `mtp_head` drafter) to overlap Rank 0->1 P2P copies and MTP embed H2D uploads
    /// behind GPU-1 compute during overlapped prefill. Default off (0 B VRAM delta
    /// when off or on rank 0).
    pub pp_prefill_async_dma: bool,
    /// Wave Q24 (`--mtp-fc-w8a16`): quantize `mtp.fc_embedding.weight` and
    /// `mtp.fc_hidden.weight` to Marlin dense W8A16 at drafter load and drop their BF16
    /// originals (~13 MiB VRAM saved). Applied only when `mtp_head` is true; default off.
    pub mtp_fc_w8a16: bool,
    /// Wave D8 (`--mtp-fc-overlap`): overlap Layer 48 `mtp.fc_embedding` (`self.stream`)
    /// and `mtp.fc_hidden` (`moe_aux.stream`, with dedicated secondary Marlin `aux_locks` +
    /// `aux_c_tmp` workspace so concurrent GEMMs never race). Requires `--mtp-fc-w8a16` and
    /// `--moe-zero-copy-overlap`; applied only when `mtp_head` is true; default off.
    pub mtp_fc_overlap: bool,
    /// Wave Q24 (`--mtp-single-graph`): pre-upload `pre_normed_embed` (`[vocab_len, 2560]`
    /// BF16) + `vocab_to_local_lut` on GPU 1 and execute the full `batch == 1` MTP chain
    /// in a single CUDA graph with on-device sampling/linking (`mtp_chain_step_link_cuda`),
    /// eliminating mid-chain host syncs. Applied only when `mtp_head` is true; default off
    /// (0 B extra VRAM when off).
    pub mtp_single_graph: bool,
    /// Wave P4a (`--mtp-batch-fast`): multi-request MTP fast path (`batch = 2..=8`) enabling
    /// batch `head_last_row_only` gather (`mtp_gather_last_rows_cuda`), uneven absorb CUDA
    /// graph capture up to `batch <= 8`, and multi-request chained MTP CUDA graphs
    /// (`mtp_chain_step_link_batch_cuda` reusing GPU 1's `pre_normed_embed`, ~33 KiB extra
    /// VRAM when `--mtp-single-graph` is also on, 0 B when off). Default off.
    pub mtp_batch_fast: bool,
    /// Wave D3 (`--mtp-reuse-qsa-selection`): when `--mtp-single-graph` runs at deep context
    /// (`visible_blocks > 512`), copy `absorb`'s final-row `qsa.selection` into row 0 once
    /// and skip `qsa_index_scores` + `qsa_select` on Layer 48's chained `M=1` draft steps.
    /// 100% target-lossless, 0 B extra VRAM, default off.
    pub mtp_reuse_qsa_selection: bool,
    /// Wave v16 (`--mtp-prefill-cache-only`): on non-final Layer-48 MTP prefill chunks
    /// (`skip_prefill_lm_head` set, no diagnostics/logits), stop immediately after
    /// `qsa_index_ring_write` (the final persistent KV/compressed/ring cache write) and skip
    /// QSA scores/select/attention, o_proj, MLP HC, 512-expert MoE, FinalHC, and lm_head.
    /// 100% byte-identical Layer-48 cache state, 0 B extra VRAM, default off.
    pub mtp_prefill_cache_only: bool,
    /// Wave v16 (`--batch-topk-splits N`): optional explicit Split-V override (`1..=64`)
    /// for `--fast-batch-topk` (`lm_topk20_penalized_batch_split_cuda` and batch `lm_argmax`).
    /// 0 B extra VRAM, default None (adaptive table).
    pub batch_topk_splits_override: Option<u32>,
    /// Wave D4 (Q44, `--fast-commit`): opt-in bit-exact commit and QSA-overlap fast path:
    /// single-launch batched multi-layer commit restore (`gdn_batch_commit_restore_cuda`
    /// when present in `gdn_cuda`), zero-copy `c1_shared_recurrent` index retention across
    /// solo `accepted >= 5` rounds, async rank-0 commit overlap behind GPU-1 drafting, and
    /// `--qsa-prep-overlap` enabled on `qsa_extended_ring` (`M > 5`) verify steps. Default off.
    pub fast_commit: bool,
    /// Opt-in 100% lossless MTP tree speculation (`--mtp-tree`, M <= 8, DFS preorder,
    /// < 1 MiB VRAM overhead, 0 B delta when off; default off).
    pub mtp_tree: MtpTreeConfig,
}

impl Default for ExecutorOptions {
    fn default() -> Self {
        Self {
            gemm: GemmBackend::default(),
            cublaslt_autotune_startup: false,
            cublaslt_tuning: None,
            cublaslt_seed_tuning: None,
            save_cublaslt_tuning: None,
            gemm_triton_families: Vec::new(),
            small_gemm: SmallGemm::default(),
            hc_kernels: HcKernels::default(),
            gdn_kernels: GdnKernels::default(),
            gdn_decode_fast: false,
            gdn_fused_norm: false,
            gdn_delta_replay: false,
            gdn_prefill_conv_fused: false,
            gdn_prefill_norm_cuda: false,
            gdn_cuda_kernels: None,
            gdn_chunk_cuda_kernels: None,
            moe_backend: MoeBackend::default(),
            moe_align: MoeAlign::default(),
            marlin_kernels: None,
            marlin_moe_fast: false,
            marlin_moe_fast_kernels: None,
            marlin_moe_fast_config: None,
            w8a16_backend: W8a16Backend::default(),
            marlin_dense_kernels: None,
            fast_draft_sampling: false,
            fast_argmax_cuda: false,
            fast_presence_topk20: false,
            fast_batch_topk: false,
            topk_cuda_kernels: None,
            marlin_dense_tiles: MarlinDenseTiles::default(),
            marlin_dense_fast_decode: false,
            marlin_dense_n32_decode: false,
            marlin_dense_sk4_decode: false,
            marlin_dense_dequant_cublas: false,
            marlin_dense_batch_decode: false,
            marlin_dense_decode_config: None,
            w8a16_tuning: None,
            moe_tuning: None,
            shared_int8: false,
            fast_pipeline_stage: false,
            fast_ple_stage: false,
            moe_zero_copy_overlap: false,
            qwen_shared_mlp_overlap: false,
            router_cuda_kernels: None,
            layers: None,
            host_dir: None,
            host_tensors: None,
            qsa_kernels: None,
            max_context: None,
            slots: None,
            layer_inputs: false,
            kernel_timing: false,
            cuda_graph: false,
            qkvz_bf16: None,
            final_head: false,
            mtp_head: false,
            draft_head: DraftHead::default(),
            draft_vocab: None,
            head_multi: false,
            external_lm_head: false,
            head_margins: false,
            head_topk_check: false,
            pipeline_payload: false,
            dump_worst: None,
            dump_worst_top: 0,
            qsa_decode_fast: false,
            qsa_prep_overlap: false,
            qsa_prep_overlap_prefill: false,
            qsa_cuda_select: false,
            qsa_cuda_select_split: false,
            qsa_cuda_kernels: None,
            qsa_prefill_fast: false,
            qsa_decode_cuda: false,
            qsa_decode_cuda_splits: None,
            qsa_decode_splits_v2: false,
            qsa_coarse_graph_buckets: false,
            qsa_prefill_cuda_kernels: None,
            qsa_scores_cuda: false,
            qsa_scores_cuda_decode: false,
            qsa_scores_prefill_m32: false,
            qsa_scores_cuda_kernels: None,
            max_step_tokens: None,
            max_decode_tokens: None,
            c1_shared_recurrent_k8: false,
            qwen_moe_block_size: QwenMoeBlockSize::default(),
            qwen_moe_m32_n256: false,
            qwen_moe_fused_swiglu: false,
            qwen_moe_m8_grid4: false,
            qwen_moe_m32_grid3: false,
            qwen_moe_m8_dp: false,
            qwen_moe_w2_dp: false,
            qwen_moe_w2_dp_batch: false,
            qwen_fast_moe_align: false,
            qwen_fast_moe_align_decode: false,
            qwen_fused_router_align: false,
            qwen_router_align_v2: false,
            qwen_moe_reduce_v2_all_m: false,
            qwen_moe_reduce_v3: false,
            fast_gpu_embed_ple_upload: false,
            mtp_tree_implicit_short_selection: false,
            qsa_merge_one_head_cta: false,
            gdn_prefill_chunk_v4: false,
            qwen_hc_up_bf16_fused_large_m: false,
            qwen_moe_dp_v2: false,
            qwen_hc_cuda: QwenHcCudaMode::default(),
            qwen_hc_cuda_kernels: None,
            qwen_hc_cuda_max_m: HC_CUDA_DEFAULT_MAX_M,
            qwen_hc_up_repacked: false,
            qwen_hc_cuda_v5: false,
            qwen_hc_gated_mix_cuda: false,
            qwen_prefill_last_logits: false,
            qwen_skip_prefill_final_hc: false,
            qwen_slim_scratch: false,
            qwen_skinny_bf16: SkinnyBf16Mode::default(),
            qwen_skinny_bf16_kernels: None,
            qwen_fused_mlp_tc: false,
            small_gemm_cuda_kernels: None,
            int8_projections: Vec::new(),
            int8_projections_replace: false,
            defer_replaced_lm_head_drop: false,
            pp_peer_double_buffer: false,
            pp_prefill_async_dma: false,
            mtp_fc_w8a16: false,
            mtp_fc_overlap: false,
            mtp_single_graph: false,
            mtp_batch_fast: false,
            mtp_reuse_qsa_selection: false,
            mtp_prefill_cache_only: false,
            batch_topk_splits_override: None,
            fast_commit: false,
            mtp_tree: MtpTreeConfig::default(),
        }
    }
}

impl ExecutorOptions {
    /// Effective decode/MTP token capacity per request (`5..=8`), defaulting to [`MAX_TOKENS`] = 5.
    pub fn effective_max_decode_tokens(&self) -> Result<usize, ExecutorError> {
        let limit = self.max_decode_tokens.unwrap_or(MAX_TOKENS);
        if !(MAX_TOKENS..=MAX_EXTENDED_TOKENS).contains(&limit) {
            return Err(ExecutorError::InvalidPackage(format!(
                "max_decode_tokens must be in {MAX_TOKENS}..={MAX_EXTENDED_TOKENS}, got {limit}"
            )));
        }
        Ok(limit)
    }

    /// Compiled rollback/state stride per request slot: `5` when `max_decode_tokens == 5`,
    /// `8` (`k8` kernels) when `max_decode_tokens` is in `6..=8`.
    pub(crate) fn decode_slot_stride(&self) -> Result<usize, ExecutorError> {
        let limit = self.effective_max_decode_tokens()?;
        Ok(if limit > MAX_TOKENS {
            MAX_EXTENDED_TOKENS
        } else {
            MAX_TOKENS
        })
    }

    /// Effective flat-row step capacity (`80..=4096`), defaulting to at least
    /// `max(MAX_STEP_TOKENS, slots * effective_max_decode_tokens)`.
    pub fn effective_max_step_tokens(&self) -> Result<usize, ExecutorError> {
        let decode_tokens = self.effective_max_decode_tokens()?;
        let slots = self.slots.unwrap_or(MAX_REQUESTS);
        let min_flat = MAX_STEP_TOKENS.max(slots.saturating_mul(decode_tokens));
        let limit = match self.max_step_tokens {
            Some(explicit) => {
                if !(MAX_STEP_TOKENS..=MAX_LARGE_STEP_TOKENS).contains(&explicit) {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "max_step_tokens must be in {MAX_STEP_TOKENS}..={MAX_LARGE_STEP_TOKENS}, got {explicit}"
                    )));
                }
                explicit.max(min_flat)
            }
            None => min_flat,
        };
        Ok(limit)
    }
}

/// One head row's top-2 margin: the largest and second-largest logits
/// (distinct indices) as raw BF16 bits, the second's token id, and their
/// gap counted in representable BF16 steps. Near-ties at small gaps are
/// where batch-shape-dependent numerics may flip an argmax. A NaN in the
/// row is never a near-tie: `gap_steps` is `u32::MAX` so every
/// gap-threshold check rejects it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenMargin {
    pub top1_bf16: u16,
    pub top2_bf16: u16,
    /// Vocabulary index of the runner-up logit.
    pub top2_id: u32,
    pub gap_steps: u32,
}

/// Total order key for BF16 bit patterns (monotonic in value, NaNs aside).
fn bf16_ordered_key(bits: u16) -> u32 {
    if bits & 0x8000 != 0 {
        u32::from(!bits)
    } else {
        u32::from(bits | 0x8000)
    }
}

/// Top-2 margin of one logits row, host-side over the downloaded BF16
/// values. A NaN anywhere mirrors the argmax kernel's winner (first NaN)
/// for top1, but reports `gap_steps = u32::MAX`: a NaN row is a defect,
/// never a near-tie the comparer may accept.
pub fn top2_margin(logits_bf16: &[u16]) -> TokenMargin {
    let mut best = (f32::NEG_INFINITY, 0u16, 0u32);
    let mut second = (f32::NEG_INFINITY, 0u16, 0u32);
    for (index, &bits) in logits_bf16.iter().enumerate() {
        let value = e1::bf16_to_f32(bits);
        if value.is_nan() {
            return TokenMargin {
                top1_bf16: bits,
                top2_bf16: best.1,
                top2_id: best.2,
                gap_steps: u32::MAX,
            };
        }
        if value > best.0 {
            second = best;
            best = (value, bits, index as u32);
        } else if value > second.0 {
            second = (value, bits, index as u32);
        }
    }
    TokenMargin {
        top1_bf16: best.1,
        top2_bf16: second.1,
        top2_id: second.2,
        gap_steps: bf16_ordered_key(best.1).saturating_sub(bf16_ordered_key(second.1)),
    }
}

/// A shareable handle to an executor's uploaded BF16 `lm_head.weight`
/// (reference-counted allocation; docs/mtp.md). vLLM replaces the drafter's
/// head with the target's, so rank 1 loads it once and the drafter shares it.
pub struct SharedLmHead<'ctx> {
    buffer: DeviceBuffer<'ctx, u16>,
}

/// A shareable handle to an executor's `--qwen-slim-scratch` QSA step-scratch
/// buffers (`gated`, `selection`, `scores`; reference-counted via
/// [`DeviceBuffer::share`]). Under `--qwen-slim-scratch`, rank 1 exports this
/// handle and the co-resident GPU-1 MTP drafter (layer 48) reuses it instead of
/// allocating a duplicate `QsaCaches::step_scratch_bytes(max_context, flat)`
/// block. Safe because rank 1 and the drafter share one CUDA context and execute
/// strictly sequentially (each step synchronizes its stream before returning).
pub struct SharedQsaStepScratch<'ctx> {
    gated: DeviceBuffer<'ctx, u16>,
    selection: DeviceBuffer<'ctx, i32>,
    scores: DeviceBuffer<'ctx, f32>,
    context_raw: usize,
    max_context: usize,
    max_flat_rows: usize,
}

/// Shareable handle to rank 1's Wave P1a `--marlin-dense-dequant-cublas` BF16
/// scratch buffer, reused by the co-resident sequential GPU-1 MTP drafter so
/// GPU 1 pays only ONE `80 MiB` buffer across rank 1 + drafter.
pub(crate) struct SharedMarlinDequantScratch<'ctx> {
    buffer: DeviceBuffer<'ctx, u16>,
    context_raw: usize,
}

impl<'ctx> SharedQsaStepScratch<'ctx> {
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn max_flat_rows(&self) -> usize {
        self.max_flat_rows
    }

    pub fn byte_len(&self) -> usize {
        self.gated.byte_len() + self.selection.byte_len() + self.scores.byte_len()
    }

    fn step_buffers(
        &self,
    ) -> (
        &DeviceBuffer<'ctx, u16>,
        &DeviceBuffer<'ctx, i32>,
        &DeviceBuffer<'ctx, f32>,
    ) {
        (&self.gated, &self.selection, &self.scores)
    }
}

/// Draft-only W8A16 lm_head: row-major int8 weights and one FP32 scale per output row.
/// A pruned head (Unit XX) additionally carries the device id map from
/// pruned rows back to full-vocabulary token ids; `rows` is then the
/// pruned row count the GEMV runs at.
pub struct QuantizedLmHead<'ctx> {
    quantized: DeviceBuffer<'ctx, i8>,
    scales: DeviceBuffer<'ctx, f32>,
    id_map: Option<DeviceBuffer<'ctx, i32>>,
    rows: usize,
}

impl<'ctx> QuantizedLmHead<'ctx> {
    fn from_bf16(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        source: &DeviceBuffer<'ctx, u16>,
        columns: usize,
    ) -> Result<Self, ExecutorError> {
        if columns == 0 || !source.len().is_multiple_of(columns) {
            return Err(ExecutorError::InvalidPackage(
                "BF16 lm_head does not fill whole rows".to_owned(),
            ));
        }
        let rows = source.len() / columns;
        let host = stream.allocate_pinned::<u16>(source.len())?;
        stream.copy_to_host_range(source, 0, &host)?;
        let mut quantized = stream.allocate_pinned::<i8>(source.len())?;
        let mut scales = stream.allocate_pinned::<f32>(rows)?;
        quantize_w8a16_rows(
            host.as_slice()?,
            columns,
            quantized.as_mut_slice()?,
            scales.as_mut_slice()?,
        )?;
        let device_quantized = ctx.allocate::<i8>(source.len())?;
        let device_scales = ctx.allocate::<f32>(rows)?;
        stream.copy_from_host_async(&quantized, &device_quantized)?;
        stream.copy_from_host_async(&scales, &device_scales)?;
        stream.record_event()?.synchronize()?;
        Ok(Self {
            quantized: device_quantized,
            scales: device_scales,
            id_map: None,
            rows,
        })
    }

    /// The pruned draft head: gathers only `vocab`'s rows from the
    /// BF16 head, quantizes them with the same per-row W8A16 quantizer
    /// as the full head, and uploads the id map alongside. The
    /// BF16 source is downloaded whole once, like the full copy; only
    /// the gathered rows are quantized and uploaded.
    fn from_bf16_pruned(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        source: &DeviceBuffer<'ctx, u16>,
        columns: usize,
        vocab: &DraftVocab,
    ) -> Result<Self, ExecutorError> {
        if columns == 0 || !source.len().is_multiple_of(columns) {
            return Err(ExecutorError::InvalidPackage(
                "BF16 lm_head does not fill whole rows".to_owned(),
            ));
        }
        let rows = vocab.len();
        let host = stream.allocate_pinned::<u16>(source.len())?;
        stream.copy_to_host_range(source, 0, &host)?;
        let mut quantized = stream.allocate_pinned::<i8>(rows * columns)?;
        let mut scales = stream.allocate_pinned::<f32>(rows)?;
        quantize_gathered_w8a16_rows(
            host.as_slice()?,
            columns,
            vocab.ids(),
            quantized.as_mut_slice()?,
            scales.as_mut_slice()?,
        )?;
        let mut id_map = stream.allocate_pinned::<i32>(rows)?;
        id_map.as_mut_slice()?.copy_from_slice(vocab.ids());
        let device_quantized = ctx.allocate::<i8>(rows * columns)?;
        let device_scales = ctx.allocate::<f32>(rows)?;
        let device_id_map = ctx.allocate::<i32>(rows)?;
        stream.copy_from_host_async(&quantized, &device_quantized)?;
        stream.copy_from_host_async(&scales, &device_scales)?;
        stream.copy_from_host_async(&id_map, &device_id_map)?;
        stream.record_event()?.synchronize()?;
        Ok(Self {
            quantized: device_quantized,
            scales: device_scales,
            id_map: Some(device_id_map),
            rows,
        })
    }

    /// Output rows the head GEMV runs at.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn is_pruned(&self) -> bool {
        self.id_map.is_some()
    }
}

pub const W8A16_LM_HEAD_BYTES: usize =
    VOCAB_SIZE * HIDDEN_SIZE + VOCAB_SIZE * std::mem::size_of::<f32>();

/// Device memory left unbudgeted for the CUDA context, modules, cuBLASLt and fragmentation.
pub const DEVICE_RESERVE_BYTES: usize = 1 << 30;

/// The executor's device allocations by component, computed before anything is allocated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceFootprint {
    pub weights: usize,
    /// GDN conv/recurrent pools, snapshots and zero sources, all GDN layers.
    pub gdn_state: usize,
    /// QSA K/V, compressed-key and ring caches plus per-layer gated/selection, all QSA layers.
    pub qsa_cache: usize,
    /// Shared QSA step scratch (projections, scores, split partials, select scratch, RoPE table, metadata).
    pub qsa_scratch: usize,
    pub ple_state: usize,
    /// Step scratch, metadata and per-layer step-output snapshots.
    pub step_scratch: usize,
    /// Per-layer input buffers for isolated runs.
    pub layer_inputs: usize,
    pub cublas_workspace: usize,
    pub reserve: usize,
}

impl DeviceFootprint {
    /// Bytes the executor allocates itself (everything but the reserve).
    pub fn allocated(&self) -> usize {
        self.weights
            + self.gdn_state
            + self.qsa_cache
            + self.qsa_scratch
            + self.ple_state
            + self.step_scratch
            + self.layer_inputs
            + self.cublas_workspace
    }

    pub fn total(&self) -> usize {
        self.allocated() + self.reserve
    }

    /// `(component, bytes)` in report order.
    pub fn components(&self) -> [(&'static str, usize); 9] {
        [
            ("weights", self.weights),
            ("gdn_state", self.gdn_state),
            ("qsa_cache", self.qsa_cache),
            ("qsa_scratch", self.qsa_scratch),
            ("ple_state", self.ple_state),
            ("step_scratch", self.step_scratch),
            ("layer_inputs", self.layer_inputs),
            ("cublas_workspace", self.cublas_workspace),
            ("reserve", self.reserve),
        ]
    }
}

impl fmt::Display for DeviceFootprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const GIB: f64 = (1u64 << 30) as f64;
        for (name, bytes) in self.components() {
            write!(formatter, "{name}={:.3}GiB ", bytes as f64 / GIB)?;
        }
        write!(formatter, "total={:.3}GiB", self.total() as f64 / GIB)
    }
}

/// Real router selections used by `--tune-moe`: layer-0 decode rows for small M and a
/// round-robin sample of all four layers' prefill rows for larger M.
#[derive(Clone, Debug)]
pub struct MoeTuningRouting {
    decode: Vec<i32>,
    prefill: [Vec<i32>; 4],
}

impl MoeTuningRouting {
    pub fn from_capture(directory: &Path, step: &str) -> Result<Self, ExecutorError> {
        let decode = npz::NpzFile::read(directory.join(format!("{step}.npz")))?;
        let decode = decode.get("router_indices")?.i32()?;
        let prefill = npz::NpzFile::read(directory.join("prefill_000000.npz"))?;
        let prefixes = ["", "layer01_", "layer02_", "layer03_"];
        let prefill = prefixes.map(|prefix| {
            prefill
                .get(&format!("{prefix}router_indices"))
                .and_then(|array| array.i32())
        });
        let [zero, one, two, three] = prefill;
        let routing = Self {
            decode,
            prefill: [zero?, one?, two?, three?],
        };
        if routing.decode.len() < 50
            || !routing.decode.len().is_multiple_of(10)
            || routing
                .prefill
                .iter()
                .any(|ids| ids.is_empty() || !ids.len().is_multiple_of(10))
            || routing
                .decode
                .iter()
                .chain(routing.prefill.iter().flatten())
                .any(|id| !(0..512).contains(id))
        {
            return Err(ExecutorError::Npz(
                "MoE tuning capture needs valid top-10 router indices for four layers".to_owned(),
            ));
        }
        Ok(routing)
    }

    fn ids_for_m(&self, m: u32) -> Vec<i32> {
        let tokens = m as usize;
        if tokens <= 5 {
            return self.decode[..tokens * 10].to_vec();
        }
        let mut ids = Vec::with_capacity(tokens * 10);
        for token in 0..tokens {
            let layer = token % 4;
            let source = &self.prefill[layer];
            let row = (token / 4) % (source.len() / 10);
            ids.extend_from_slice(&source[row * 10..(row + 1) * 10]);
        }
        ids
    }
}

/// Maps and hash-checks the package's host tensors from `options.host_dir` once, so the
/// executor and the CPU reference can share them. Returns the options and seconds spent.
pub fn open_host_tensors(
    package_bytes: &[u8],
    options: &ExecutorOptions,
) -> Result<(ExecutorOptions, f64), ExecutorError> {
    open_host_tensors_with_cache(package_bytes, options, None)
}

/// Same as [`open_host_tensors`], reusing SHA-256 digests already verified for identical
/// checkpoint file ranges in `cache` (e.g. across `rank0` -> `rank1` -> `drafter` startup).
pub fn open_host_tensors_cached(
    package_bytes: &[u8],
    options: &ExecutorOptions,
    cache: &mut VerifiedHostCache,
) -> Result<(ExecutorOptions, f64), ExecutorError> {
    open_host_tensors_with_cache(package_bytes, options, Some(cache))
}

/// Same as [`open_host_tensors_cached`], taking an already-parsed [`Manifest`] so callers that
/// pre-validated the package do not re-parse its header.
pub fn open_host_tensors_from_manifest_cached(
    manifest: &Manifest,
    options: &ExecutorOptions,
    cache: &mut VerifiedHostCache,
) -> Result<(ExecutorOptions, f64), ExecutorError> {
    open_host_tensors_from_manifest_with_cache(manifest, options, Some(cache))
}

fn open_host_tensors_with_cache(
    package_bytes: &[u8],
    options: &ExecutorOptions,
    cache: Option<&mut VerifiedHostCache>,
) -> Result<(ExecutorOptions, f64), ExecutorError> {
    let package = ExecutionPackage::parse(package_bytes)?;
    open_host_tensors_from_manifest_with_cache(package.manifest(), options, cache)
}

fn open_host_tensors_from_manifest_with_cache(
    manifest: &Manifest,
    options: &ExecutorOptions,
    cache: Option<&mut VerifiedHostCache>,
) -> Result<(ExecutorOptions, f64), ExecutorError> {
    let mut options = options.clone();
    let descriptors = &manifest.host_tensors;
    let device_descriptors = &manifest.device_tensors;
    if (descriptors.is_empty() && device_descriptors.is_empty()) || options.host_tensors.is_some() {
        return Ok((options, 0.0));
    }
    let directory = options.host_dir.clone().ok_or_else(|| {
        ExecutorError::Ple("the package has checkpoint references; pass their directory".to_owned())
    })?;
    let started = Instant::now();
    let host =
        HostTensors::open_with_device_cached(descriptors, device_descriptors, &directory, cache)
            .map_err(|error| ExecutorError::Ple(error.to_string()))?;
    options.host_tensors = Some(Arc::new(host));
    Ok((options, started.elapsed().as_secs_f64()))
}

fn is_device_host_tensor(name: &str) -> bool {
    name.starts_with("layers.") && !name.contains(".ple_embedding.ngram_embedding.shard_")
}

#[derive(Debug)]
pub enum ExecutorError {
    Package(PackageError),
    Cuda(CudaError),
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Manifest(String),
    GridSyntax(String),
    GridOverflow,
    KernelHashMismatch(String),
    KernelArgumentMismatch(String),
    MissingTensor(String),
    InvalidPackage(String),
    InvalidBatch(String),
    SlotExhausted,
    DoubleRelease,
    InvalidRequest,
    DSparkPoisoned,
    StepPending,
    NoStep,
    InvalidAcceptance {
        maximum: usize,
    },
    Npz(String),
    Tuning(String),
    Ple(String),
    DeviceMemory {
        footprint: DeviceFootprint,
        free: usize,
        total: usize,
    },
}

impl fmt::Display for ExecutorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Package(error) => write!(formatter, "invalid execution package: {error}"),
            Self::Cuda(error) => write!(formatter, "CUDA executor failure: {error}"),
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Manifest(message) => write!(formatter, "invalid kernel manifest: {message}"),
            Self::GridSyntax(expression) => {
                write!(formatter, "invalid grid expression: {expression}")
            }
            Self::GridOverflow => write!(formatter, "grid evaluation failed or overflowed"),
            Self::KernelHashMismatch(kernel) => {
                write!(formatter, "cubin SHA-256 mismatch: {kernel}")
            }
            Self::KernelArgumentMismatch(kernel) => {
                write!(
                    formatter,
                    "kernel argument list mismatch: {kernel} (this kernel set was built for another executor version; rebuild it with tools/build_kernels.py)"
                )
            }
            Self::MissingTensor(tensor) => write!(formatter, "missing prepared tensor: {tensor}"),
            Self::InvalidPackage(message) => {
                write!(formatter, "unsupported layer package: {message}")
            }
            Self::InvalidBatch(message) => write!(formatter, "invalid decode batch: {message}"),
            Self::SlotExhausted => write!(formatter, "all request slots are in use"),
            Self::DoubleRelease => write!(formatter, "request slot was already released"),
            Self::InvalidRequest => write!(
                formatter,
                "request handle is stale or belongs to another executor"
            ),
            Self::DSparkPoisoned => {
                write!(
                    formatter,
                    "DSpark drafter is poisoned after CUDA stream cleanup failed"
                )
            }
            Self::StepPending => write!(formatter, "request has an uncommitted step"),
            Self::NoStep => write!(formatter, "request has no step to commit"),
            Self::InvalidAcceptance { maximum } => {
                write!(formatter, "accepted speculative count exceeds {maximum}")
            }
            Self::Npz(message) => write!(formatter, "invalid NPZ input: {message}"),
            Self::Tuning(message) => write!(formatter, "invalid W8A16 tuning table: {message}"),
            Self::Ple(message) => write!(formatter, "PLE: {message}"),
            Self::DeviceMemory {
                footprint,
                free,
                total,
            } => {
                const GIB: f64 = (1u64 << 30) as f64;
                write!(
                    formatter,
                    "the range needs {:.3} GiB of device memory but only {:.3} GiB of {:.3} GiB is free \
                     (stop other GPU work, run fewer layers, or lower --max-context or --slots): {footprint}",
                    footprint.total() as f64 / GIB,
                    *free as f64 / GIB,
                    *total as f64 / GIB,
                )
            }
        }
    }
}

impl Error for ExecutorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Package(error) => Some(error),
            Self::Cuda(error) => Some(error),
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<PackageError> for ExecutorError {
    fn from(error: PackageError) -> Self {
        Self::Package(error)
    }
}

impl From<CudaError> for ExecutorError {
    fn from(error: CudaError) -> Self {
        Self::Cuda(error)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Request {
    slot: u8,
    generation: u64,
}

impl Request {
    pub fn slot_index(self) -> usize {
        usize::from(self.slot)
    }
}

/// Pending HC block/injection entering the range's first layer. Either one
/// token row (`[2560]` / `[4]`, broadcast to every token of the request, the
/// capture-replay form) or one row per token (the MTP drafter's per-token
/// embedding branch, docs/mtp.md).
#[derive(Clone, Debug)]
pub struct PendingInput {
    pub block_bf16: Vec<u16>,
    pub injection_bf16: Vec<u16>,
}

impl PendingInput {
    /// Token rows this pending carries, or None when the shapes disagree.
    fn rows(&self) -> Option<usize> {
        let block = self.block_bf16.len().checked_div(HIDDEN_SIZE)?;
        (self.block_bf16.len() == block * HIDDEN_SIZE
            && self.injection_bf16.len() == block * HC_STREAMS
            && block > 0)
            .then_some(block)
    }
}

/// vLLM's own input of one layer for every token of a request, `[tokens, ...]` BF16.
#[derive(Clone, Debug)]
pub struct LayerInput {
    pub streams_bf16: Vec<u16>,
    pub block_bf16: Vec<u16>,
    pub injection_bf16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct DecodeRequest {
    pub request: Request,
    /// HC streams entering the first layer of the range, `[tokens, 4, 2560]`. Empty means the
    /// executor embeds `token_ids` (range starting at layer 0 with `embed_tokens.weight`).
    pub tokens_bf16: Vec<u16>,
    /// Token ids, one per token; required when a layer has PLE or the streams are empty.
    pub token_ids: Vec<i64>,
    pub entry_pending: Option<PendingInput>,
    /// Empty for a chained run. Otherwise one entry per executed layer after the first: that
    /// layer takes these streams and per-token pending block/injection instead of the previous
    /// layer's outputs (needs [`ExecutorOptions::layer_inputs`]).
    pub layer_inputs: Vec<LayerInput>,
    /// MTP drafter step inputs; mutually exclusive with `tokens_bf16` and
    /// `entry_pending`, valid only on an `mtp_head` executor.
    pub mtp_glue: Option<MtpGlueInput>,
    /// Input streams are already in the executor's `scratch.inputs` rows
    /// (device-source staging: a `cuMemcpyPeerAsync` of the PP payload,
    /// `copy_peer_payload_into_inputs`). `tokens_bf16` must be empty and
    /// `token_ids` give the token count; staging skips the inputs upload
    /// and every other staged byte is identical to the host path. All
    /// requests in a batch must agree.
    pub device_inputs: bool,
}

/// Device-glue inputs for one MTP drafter step (docs/mtp.md): host-normed
/// embedding rows and the multi-stream hidden rows. The executor runs the two
/// FC GEMMs on device into the usual pending-block / input-stream buffers.
#[derive(Clone, Debug)]
pub struct MtpGlueInput {
    /// `pre_fc_norm_embedding` output `[tokens, 2560]`.
    pub normed_embed_bf16: Vec<u16>,
    pub hidden: MtpHidden,
}

/// The multi-stream hidden rows of one drafter step, one per token. A batch
/// takes all of its rows from the host or all from one device buffer.
#[derive(Clone, Debug)]
pub enum MtpHidden {
    /// `pre_fc_norm_hidden` output `[tokens, 10240]`, normed on the host.
    HostNormed(Vec<u16>),
    /// Un-normed rows a generation step left on device; `mtp_hidden_norm`
    /// norms them there, so they never visit the host.
    Device(DeviceMultiRows),
}

/// One request's pre-mixer multi rows from its executor's latest generation
/// step, still in that executor's `scratch.streams_a`
/// ([`Layer0Executor::device_multi_rows`]). The step has completed on the
/// device (every generation step waits on its end event before it returns),
/// and the rows stay valid until that executor steps again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMultiRows {
    buffer: u64,
    context: usize,
    first_row: usize,
    rows: usize,
}

impl DeviceMultiRows {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) const fn first_row(&self) -> usize {
        self.first_row
    }

    /// The first `rows` rows, or None when the step produced fewer.
    pub fn prefix(self, rows: usize) -> Option<Self> {
        (1..=self.rows)
            .contains(&rows)
            .then_some(Self { rows, ..self })
    }

    /// The last row alone.
    pub fn last(self) -> Self {
        Self {
            first_row: self.first_row + self.rows - 1,
            rows: 1,
            ..self
        }
    }
}

impl MtpGlueInput {
    fn rows(&self) -> Option<usize> {
        let rows = self.normed_embed_bf16.len().checked_div(HIDDEN_SIZE)?;
        let hidden_rows = match &self.hidden {
            MtpHidden::HostNormed(normed) => normed.len() == rows * HC_WIDTH,
            MtpHidden::Device(device) => device.rows == rows,
        };
        (rows > 0 && self.normed_embed_bf16.len() == rows * HIDDEN_SIZE && hidden_rows)
            .then_some(rows)
    }

    /// Row count derived from `hidden` alone, used when `DecodeRequest::device_inputs`
    /// indicates pre-uploaded device `normed_embed` rows (Wave P2).
    fn hidden_rows(&self) -> Option<usize> {
        match &self.hidden {
            MtpHidden::HostNormed(normed) => {
                let rows = normed.len().checked_div(HC_WIDTH)?;
                (rows > 0 && normed.len() == rows * HC_WIDTH).then_some(rows)
            }
            MtpHidden::Device(device) => (device.rows > 0).then_some(device.rows),
        }
    }

    fn device_hidden(&self) -> Option<DeviceMultiRows> {
        match &self.hidden {
            MtpHidden::HostNormed(_) => None,
            MtpHidden::Device(device) => Some(*device),
        }
    }
}

impl DecodeRequest {
    pub fn token_count(&self) -> usize {
        if let Some(glue) = &self.mtp_glue {
            if self.device_inputs {
                return glue.hidden_rows().unwrap_or(0);
            }
            return glue.rows().unwrap_or(0);
        }
        if self.tokens_bf16.is_empty() {
            self.token_ids.len()
        } else {
            self.tokens_bf16.len() / HC_WIDTH
        }
    }
}

/// Capture-only inputs of one layer after the first, replacing the previous layer's
/// outputs so each layer's error is its own (`step_isolated_timed`). One entry per
/// request of the batch, in batch order; pending is per token, as between layers.
#[derive(Clone, Debug)]
pub struct LayerInjection {
    /// HC streams entering the layer, `[tokens, 4, 2560]` per request.
    pub streams_bf16: Vec<Vec<u16>>,
    /// Pending MoE block `[tokens, 2560]` per request; both pending fields together.
    pub pending_block_bf16: Option<Vec<Vec<u16>>>,
    /// Pending injection `[tokens, 4]` per request.
    pub pending_injection_bf16: Option<Vec<Vec<u16>>>,
}

/// Injection buffers flattened layer-major: slot `position - 1` holds the batch's
/// compact tokens from offset 0, zero-padded to the scratch slot size.
pub(crate) struct FlattenedInjections {
    pub streams: Vec<u16>,
    pub block: Vec<u16>,
    pub injection: Vec<u16>,
    pub has_pending: Vec<i32>,
}

/// Validates `injections` (one per layer after the first) against the batch's token
/// counts and flattens them for upload. Pure: no driver calls.
#[cfg(test)]
pub(crate) fn flatten_injections(
    token_counts: &[usize],
    layers: usize,
    injections: &[LayerInjection],
) -> Result<FlattenedInjections, ExecutorError> {
    flatten_injections_with_flat(token_counts, layers, injections, MAX_FLAT_ROWS)
}

pub(crate) fn flatten_injections_with_flat(
    token_counts: &[usize],
    layers: usize,
    injections: &[LayerInjection],
    flat: usize,
) -> Result<FlattenedInjections, ExecutorError> {
    let slots = layers.saturating_sub(1);
    if injections.len() != slots {
        return Err(ExecutorError::InvalidBatch(format!(
            "isolated step needs {slots} layer injections, got {}",
            injections.len()
        )));
    }
    let mut result = FlattenedInjections {
        streams: vec![0; slots * flat * HC_WIDTH],
        block: vec![0; slots * flat * HIDDEN_SIZE],
        injection: vec![0; slots * flat * HC_STREAMS],
        has_pending: vec![0; slots * flat],
    };
    let invalid = |what: String| ExecutorError::InvalidBatch(what);
    for (slot, injection) in injections.iter().enumerate() {
        if injection.streams_bf16.len() != token_counts.len()
            || injection
                .pending_block_bf16
                .as_ref()
                .is_some_and(|rows| rows.len() != token_counts.len())
            || injection
                .pending_injection_bf16
                .as_ref()
                .is_some_and(|rows| rows.len() != token_counts.len())
        {
            return Err(invalid(format!(
                "injection {slot} needs one row per request"
            )));
        }
        if injection.pending_block_bf16.is_some() != injection.pending_injection_bf16.is_some() {
            return Err(invalid(format!(
                "injection {slot} pending block and injection must come together"
            )));
        }
        let mut compact = 0;
        for (request, &tokens) in token_counts.iter().enumerate() {
            let streams = &injection.streams_bf16[request];
            if streams.len() != tokens * HC_WIDTH {
                return Err(invalid(format!(
                    "injection {slot} request {request} streams must hold {tokens} HC tokens"
                )));
            }
            let dst = (slot * flat + compact) * HC_WIDTH;
            result.streams[dst..dst + streams.len()].copy_from_slice(streams);
            if let (Some(blocks), Some(injections)) = (
                &injection.pending_block_bf16,
                &injection.pending_injection_bf16,
            ) {
                let (block, pending) = (&blocks[request], &injections[request]);
                if block.len() != tokens * HIDDEN_SIZE || pending.len() != tokens * HC_STREAMS {
                    return Err(invalid(format!(
                        "injection {slot} request {request} pending must hold {tokens} tokens"
                    )));
                }
                let dst = (slot * flat + compact) * HIDDEN_SIZE;
                result.block[dst..dst + block.len()].copy_from_slice(block);
                let dst = (slot * flat + compact) * HC_STREAMS;
                result.injection[dst..dst + pending.len()].copy_from_slice(pending);
                result.has_pending[slot * flat + compact..slot * flat + compact + tokens].fill(1);
            }
            compact += tokens;
        }
    }
    Ok(result)
}

#[derive(Clone, Debug, Default)]
pub struct LayerState {
    /// GDN layers only (empty for QSA layers).
    pub conv_history_bf16: Vec<u16>,
    pub recurrent_f32: Vec<f32>,
    /// QSA layers only: cache contents before the step; None is an empty cache.
    pub qsa: Option<QsaHistory>,
}

/// One request's QSA caches for positions `0..=position` (`InitialState::position`), BF16.
#[derive(Clone, Debug, Default)]
pub struct QsaHistory {
    /// `[position + 1, 2, 256]` main-cache rows.
    pub key_bf16: Vec<u16>,
    pub value_bf16: Vec<u16>,
    /// `[8, 128]` raw indexer keys at row `p % 8`; may be empty when no group is open.
    pub ring_bf16: Vec<u16>,
    /// `[(position + 1) / 4, 128]` compressed indexer keys.
    pub compressed_bf16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct InitialState {
    /// One entry per executed layer, in range order.
    pub layers: Vec<LayerState>,
    /// Position of the last committed token (-1 for a fresh request); the step's token `t`
    /// sits at `position + 1 + t`.
    pub position: i64,
    /// PLE only: the two tokens before this step (EOS before the sequence start).
    pub ngram_context: Vec<i64>,
    /// PLE only: committed short-convolution history `[10240, 9]`; empty means zeros.
    pub ple_conv_bf16: Vec<u16>,
}

#[derive(Clone, Debug, Default)]
pub struct StateSnapshot {
    pub streams_bf16: Vec<u16>,
    pub pending_block_bf16: Vec<u16>,
    pub pending_injection_bf16: Vec<u16>,
    pub conv_history_bf16: Vec<u16>,
    pub recurrent_f32: Vec<f32>,
    pub position: i64,
    /// PLE layer only: short-convolution history after this token, `[10240, 9]`.
    pub ple_conv_history_bf16: Vec<u16>,
    /// QSA layer only: gated attention before o_proj `[24 * 256]`, packed selection `[2052]`
    /// and the key/value cache rows this token wrote `[2 * 256]`.
    pub qsa_gated_bf16: Vec<u16>,
    pub qsa_selection: Vec<i32>,
    pub qsa_key_bf16: Vec<u16>,
    pub qsa_value_bf16: Vec<u16>,
    /// QSA layer, tokens with more than `BLOCK_TOPK` visible blocks: the indexer score of each
    /// visible block (what the top-k chose from); empty otherwise.
    pub qsa_scores: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct RequestOutput {
    pub request: Request,
    pub snapshots: Vec<StateSnapshot>,
    pub router_indices: Vec<i32>,
    pub router_weights: Vec<f32>,
    /// Native router logits `[tokens, 512]` widened from BF16; empty unless the
    /// executor loaded with [`ExecutorOptions::dump_worst`].
    pub router_logits: Vec<f32>,
    /// Native MoE input rows (streams after hc) `[tokens, HIDDEN_SIZE]`; empty
    /// unless the executor loaded with [`ExecutorOptions::dump_worst`].
    pub moe_input_bf16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct LayerStepOutput {
    pub layer: u32,
    pub requests: Vec<RequestOutput>,
}

/// Per-request final-head outputs (docs/rank1.md), tokens in request order.
#[derive(Clone, Debug)]
pub struct RequestHeadOutput {
    pub request: Request,
    /// Final single-stream sample `[tokens, 2560]`.
    pub sample_bf16: Vec<u16>,
    /// Vocabulary logits `[tokens, 248320]`.
    pub logits_bf16: Vec<u16>,
    /// Greedy next-token id per token (device argmax, first index on ties).
    pub argmax: Vec<i32>,
    /// Pre-mixer multi-stream rows `[tokens, 10240]` (docs/mtp.md); empty
    /// unless the executor ran with `head_multi` or `mtp_head`.
    pub multi_bf16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct StepOutput {
    /// One entry per executed layer, in range order.
    pub layers: Vec<LayerStepOutput>,
    /// Empty unless the executor ran with `final_head`.
    pub head: Vec<RequestHeadOutput>,
}

#[derive(Clone, Debug)]
pub struct GenerationRequestOutput {
    pub request: Request,
    /// Materialized PP boundary `[tokens, 10240]`, present on rank 0.
    pub payload_bf16: Vec<u16>,
    /// Greedy token after this request's last input token, present on rank 1.
    pub next_token: Option<i32>,
    /// Greedy token after every input token; empty unless the executor ran
    /// with `head_multi` or `mtp_head` (MTP verification, docs/mtp.md).
    pub argmax: Vec<i32>,
    /// Pre-mixer multi-stream rows `[tokens, 10240]`; empty like `argmax`.
    pub multi_bf16: Vec<u16>,
    /// Top-2 logit margin per input token; empty unless `head_margins`.
    pub margins: Vec<TokenMargin>,
    /// On a sampled drafter slot, what the last row's token was drawn from
    /// (`--draft-sampling`); that token replaces the row's argmax id.
    pub proposal: Option<sample::Proposal>,
    /// On a drafter slot with `--adaptive-mtp` (or `--draft-sampling`), the
    /// draft probability of the last row's proposed token (`q(token)` when
    /// sampled, top-1 softmax probability over `lm_topk` when greedy).
    pub draft_confidence: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct GenerationStepOutput {
    pub requests: Vec<GenerationRequestOutput>,
}

/// CUDA events bracketing one peer payload copy, recorded only when the
/// caller asked for phase timing. Reading them after the destination
/// rank's step (which already synchronizes its end event) costs no extra
/// synchronization.
pub struct PeerCopyEvents<'ctx> {
    start: Event<'ctx>,
    end: Event<'ctx>,
}

impl PeerCopyEvents<'_> {
    pub fn gpu_seconds(&self) -> Result<f64, ExecutorError> {
        Ok(f64::from(self.start.elapsed_time(&self.end)?) / 1000.0)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PeerPayloadHandle {
    pub source: u64,
    pub source_context: usize,
}

pub(crate) struct OverlapPeerCopy<'ctx> {
    start: Option<Event<'ctx>>,
    end: Event<'ctx>,
}

impl OverlapPeerCopy<'_> {
    pub fn raw_completion(&self) -> usize {
        self.end.raw_handle()
    }

    pub fn gpu_seconds(&self) -> Result<Option<f64>, ExecutorError> {
        self.start
            .as_ref()
            .map(|start| Ok(f64::from(start.elapsed_time(&self.end)?) / 1000.0))
            .transpose()
    }

    /// Synchronizes on the completion event so the recording stream reclaims
    /// its in-flight resource retention entries promptly (no-op stall when the
    /// compute stream already waited on `end` and completed).
    pub fn synchronize_completion(&self) -> Result<(), ExecutorError> {
        self.end.synchronize()?;
        Ok(())
    }
}

/// Bit-for-bit comparison of two step outputs (floats by bit pattern). Returns the
/// first differing field as `layer/request/token/field[index]`, or None when equal.
/// Used by `--compare-eager`, where graph replay must reproduce the eager step exactly.
pub fn outputs_first_bit_difference(left: &StepOutput, right: &StepOutput) -> Option<String> {
    trait Bits: Copy {
        fn bits(self) -> u64;
    }
    impl Bits for u16 {
        fn bits(self) -> u64 {
            u64::from(self)
        }
    }
    impl Bits for i32 {
        fn bits(self) -> u64 {
            u64::from(self as u32)
        }
    }
    impl Bits for f32 {
        fn bits(self) -> u64 {
            u64::from(self.to_bits())
        }
    }
    fn field<T: Bits>(where_: &str, name: &str, left: &[T], right: &[T]) -> Option<String> {
        if left.len() != right.len() {
            return Some(format!(
                "{where_}/{name} length {} != {}",
                left.len(),
                right.len()
            ));
        }
        left.iter()
            .zip(right)
            .position(|(a, b)| a.bits() != b.bits())
            .map(|index| format!("{where_}/{name}[{index}]"))
    }
    if left.layers.len() != right.layers.len() {
        return Some(format!(
            "layers length {} != {}",
            left.layers.len(),
            right.layers.len()
        ));
    }
    for (left_layer, right_layer) in left.layers.iter().zip(&right.layers) {
        if left_layer.layer != right_layer.layer
            || left_layer.requests.len() != right_layer.requests.len()
        {
            return Some(format!("layer {} shape", left_layer.layer));
        }
        for (request, (left_request, right_request)) in left_layer
            .requests
            .iter()
            .zip(&right_layer.requests)
            .enumerate()
        {
            let at = format!("layer{}/request{request}", left_layer.layer);
            if let Some(found) = field(
                &at,
                "router_indices",
                &left_request.router_indices,
                &right_request.router_indices,
            )
            .or_else(|| {
                field(
                    &at,
                    "router_weights",
                    &left_request.router_weights,
                    &right_request.router_weights,
                )
            })
            .or_else(|| {
                field(
                    &at,
                    "router_logits",
                    &left_request.router_logits,
                    &right_request.router_logits,
                )
            })
            .or_else(|| {
                field(
                    &at,
                    "moe_input",
                    &left_request.moe_input_bf16,
                    &right_request.moe_input_bf16,
                )
            }) {
                return Some(found);
            }
            if left_request.snapshots.len() != right_request.snapshots.len() {
                return Some(format!("{at}/snapshots length"));
            }
            for (token, (left_snapshot, right_snapshot)) in left_request
                .snapshots
                .iter()
                .zip(&right_request.snapshots)
                .enumerate()
            {
                let at = format!("{at}/token{token}");
                if left_snapshot.position != right_snapshot.position {
                    return Some(format!("{at}/position"));
                }
                let found = field(
                    &at,
                    "streams",
                    &left_snapshot.streams_bf16,
                    &right_snapshot.streams_bf16,
                )
                .or_else(|| {
                    field(
                        &at,
                        "pending_block",
                        &left_snapshot.pending_block_bf16,
                        &right_snapshot.pending_block_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "pending_injection",
                        &left_snapshot.pending_injection_bf16,
                        &right_snapshot.pending_injection_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "conv_history",
                        &left_snapshot.conv_history_bf16,
                        &right_snapshot.conv_history_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "recurrent",
                        &left_snapshot.recurrent_f32,
                        &right_snapshot.recurrent_f32,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "ple_conv_history",
                        &left_snapshot.ple_conv_history_bf16,
                        &right_snapshot.ple_conv_history_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "qsa_gated",
                        &left_snapshot.qsa_gated_bf16,
                        &right_snapshot.qsa_gated_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "qsa_selection",
                        &left_snapshot.qsa_selection,
                        &right_snapshot.qsa_selection,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "qsa_key",
                        &left_snapshot.qsa_key_bf16,
                        &right_snapshot.qsa_key_bf16,
                    )
                })
                .or_else(|| {
                    field(
                        &at,
                        "qsa_value",
                        &left_snapshot.qsa_value_bf16,
                        &right_snapshot.qsa_value_bf16,
                    )
                });
                if found.is_some() {
                    return found;
                }
            }
        }
    }
    None
}

#[derive(Clone, Debug, Default)]
pub struct LoadTiming {
    pub package_validation_seconds: f64,
    pub weight_upload_seconds: f64,
    pub pinned_staging_seconds: f64,
    pub device_range_hash_seconds: f64,
    pub h2d_upload_seconds: f64,
    pub kernel_load_seconds: f64,
}

#[derive(Clone, Debug)]
pub struct KernelTiming {
    pub name: String,
    pub gpu_seconds: f64,
    /// Report family (`perf::TimingSection::family`, or the name fallback
    /// `perf::classify_kernel` outside a marked section).
    pub family: &'static str,
    /// Decoder layer the launch belongs to; the final head uses the last layer.
    pub layer: Option<u32>,
    /// `gdn`, `qsa`, `head`, or `-` outside a layer.
    pub layer_kind: &'static str,
}

/// Section stamp `timed` copies onto each timed kernel (docs/perf-step.md).
#[derive(Clone, Copy, Debug)]
struct TimingStamp {
    section: perf::TimingSection,
    layer: Option<u32>,
    layer_kind: &'static str,
}

impl Default for TimingStamp {
    fn default() -> Self {
        Self {
            section: perf::TimingSection::Other,
            layer: None,
            layer_kind: "-",
        }
    }
}

/// Host time of the PLE lookup within one step's enqueue.
#[derive(Clone, Copy, Debug, Default)]
pub struct PleTiming {
    pub ids_seconds: f64,
    pub gather_seconds: f64,
    pub dequant_seconds: f64,
    /// Enqueue of the embedding H2D copy (the copy itself runs on the stream).
    pub upload_seconds: f64,
}

/// CUDA-graph state of one step (`--cuda-graph` only; defaults on the eager path).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphStepInfo {
    /// Set on the bucket's first step: `cuGraphInstantiateWithFlags` wall time.
    pub instantiate_seconds: Option<f64>,
    /// Nodes in the bucket's captured graph.
    pub nodes: Option<usize>,
    /// The step ran as one `cuGraphLaunch` instead of eager launches.
    pub replay: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GraphStepCounts {
    pub replayed: u64,
    pub eager: u64,
}

/// Named parts of `stage_inputs_seconds` beyond the PLE four in
/// [`PleTiming`]. Collected with host `Instant`s only — never an extra
/// synchronization — so the fields are valid with or without phase
/// timing. `embed + ple_prefetch + ple(ids+gather+dequant+upload) + qsa
/// + uploads + fence + other == stage_inputs_seconds` up to timer
/// resolution (`other` is the residual: zeroing, metadata fills, gaps).
#[derive(Clone, Copy, Debug, Default)]
pub struct StageTiming {
    /// Host token-embedding gather into staging (rank 0's embed path).
    pub embed_seconds: f64,
    /// Issuing the PLE + embedding `MADV_WILLNEED` prefetches (non-blocking).
    pub ple_prefetch_seconds: f64,
    /// QSA positions / request-slot / page-table staging and uploads.
    pub qsa_seconds: f64,
    /// Enqueue of the layer-input and metadata/input H2D copies.
    pub uploads_seconds: f64,
    /// Wait for the staging uploads to complete on the stream. Zero: the
    /// uploads are ordered before the kernels on the same stream and the
    /// pinned staging buffers are released by the step-end event sync,
    /// so staging no longer blocks on a metadata fence (Unit PP).
    pub fence_seconds: f64,
    /// Residual staging time not named above.
    pub other_seconds: f64,
}

impl StageTiming {
    /// Sum of the named parts (without the PLE four, without `other`).
    pub fn named_seconds(&self) -> f64 {
        self.embed_seconds
            + self.ple_prefetch_seconds
            + self.qsa_seconds
            + self.uploads_seconds
            + self.fence_seconds
    }
}

#[derive(Clone, Debug, Default)]
pub struct StepTiming {
    pub host_enqueue_seconds: f64,
    /// Input staging and uploads including PLE; the rest of
    /// `host_enqueue_seconds` is launch and per-token snapshot-copy enqueue.
    pub stage_inputs_seconds: f64,
    pub ple: PleTiming,
    /// Breakdown of `stage_inputs_seconds` (Unit PP).
    pub stage: StageTiming,
    /// GPU time between the step's start and end events. The start event is recorded
    /// after input staging, so this is launch work only.
    pub gpu_seconds: f64,
    /// Host wall time waiting for the step's end event.
    pub wait_seconds: f64,
    pub output_download_seconds: f64,
    pub argmax_download_seconds: f64,
    pub payload_download_seconds: f64,
    pub multi_download_seconds: f64,
    pub kernels: Vec<KernelTiming>,
    pub graph: GraphStepInfo,
}

/// Everything host-side that shapes a step's launches. Per-step values (metadata,
/// positions, slot and page indices, accepted counts, token inputs) are read by the
/// kernels from fixed device buffers and so do not belong here. QSA split-K, score
/// grid and selector bucket depend on the largest staged position. Batch and
/// tokens per request also fix total M, hence each MoE variant and whether alignment launches.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct GraphKey {
    batch: u32,
    tokens_per_request: u32,
    /// True for uneven-row-count batched MTP drafter absorbs bucketed by total tokens.
    uneven_mtp: bool,
    /// Small-GEMM routing is fixed per executor, but the launch list it
    /// produces differs per mode, so it is part of the bucket identity.
    small_gemm: SmallGemm,
    first_layer: u32,
    last_layer: u32,
    layer_inputs_used: bool,
    mtp_glue: bool,
    /// Generation steps skip `save_snapshots`, so their launch list differs.
    generation_step: bool,
    /// A step with a sampled request launches `lm_topk` after `lm_argmax`.
    head_topk: bool,
    /// Wave D2: sampled step uses `lm_topk20_{split,merge}_cuda` (`top_k <= 20`, no active penalties).
    head_topk_fast20: bool,
    /// Wave D12: solo Rank-1 sampled step uses `lm_topk20_penalized_{split,merge}_cuda`
    /// (`top_k <= 20`, presence penalty only).
    head_topk_presence20: bool,
    /// Wave P4b: multi-slot Rank-1 sampled step uses `lm_topk20_penalized_batch_split_cuda`
    /// + `lm_topk20_penalized_merge_cuda` (`M = 1..=64`, `batch >= 2` or `M > 8`).
    head_topk_batch_presence20: bool,
    /// Wave P4b: greedy Rank-1 step (`M = 17..=64`) uses Split-V CUDA `lm_argmax`.
    fast_batch_argmax: bool,
    /// Wave D2 + P4a: single-request or batch (`--mtp-batch-fast`) MTP absorb compacts
    /// `launch_final_head` to each request's last row only.
    head_last_row_only: bool,
    qsa_splits: u32,
    /// Grid size of `qsa_index_scores`, or 0 when that kernel is not launched.
    qsa_scores_tokens: u32,
    qsa_selector: qsa::Selector,
    /// Whether decode dispatches `--qsa-decode-cuda` (`max_position >= DECODE_CUDA_MIN_POS`).
    /// Separates `< 4096` (Triton) and `>= 4096` (CUDA) graphs even when score buckets,
    /// selector shapes, and split-K factors coincide across `4095 -> 4096`.
    qsa_decode_cuda: bool,
    /// Proof-carrying `--qsa-decode-fast` / `--qsa-decode-cuda` flags: an unproven
    /// `StagedStep` can never replay a graph captured with direct-page or packed-5 kernels.
    qsa_contiguous_pages: bool,
    qsa_uniform_five: bool,
    /// Wave Q27: step has a request with `> 5` tokens, using deferred QSA ring snapshot.
    qsa_extended_ring: bool,
    /// Wave Q27 (B1): skip `caches.ring` writes in `qsa_index_prep` (`WRITE_RING = False`)
    /// without running `qsa_ring_snapshot_k8` or `qsa_index_ring_write` (used on the 7th
    /// chained MTP draft step so `base + 6` never clobbers committed `base - 2` in the
    /// 8-entry ring before `rewind(slot, base)`).
    qsa_skip_ring_write: bool,
    /// Wave Q18 (`--marlin-dense-fast-decode`): multi-CTA high-occupancy m8 decode mode.
    marlin_dense_fast_decode: bool,
    /// Wave D5 (`--marlin-dense-n32-decode`): zero-lock N=32 narrow-N decode/absorb mode.
    marlin_dense_n32_decode: bool,
    /// Wave D8 (`--marlin-dense-sk4-decode`): coalesced N=64 Split-K=4 m8 decode mode.
    marlin_dense_sk4_decode: bool,
    /// Opt-in `--mtp-tree`: step uses tree-spec GDN/PLE/QSA/presence-topk kernels.
    tree_mode: bool,
    /// Wave P1b (`--marlin-dense-batch-decode`): M=9..64 multi-CTA + SK4 batch decode mode.
    marlin_dense_batch_decode: bool,
}

/// Wave Q24 + Q29 (`--mtp-single-graph`): bucket key for a captured single-request chained
/// MTP drafter graph. `absorb_last_row` is `None` when `mtp_chain_step_link_v2_cuda` is
/// loaded (collapsing all absorb lengths into 1 graph per QSA bucket via device-side
/// `absorb_last_row` + `streams_a` row-0 copy) and `Some(row)` for legacy `v1` packs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct MtpChainGraphKey {
    batch: u32,
    absorb_last_row: Option<u32>,
    draft_count: u32,
    is_greedy: bool,
    head_topk_fast20: bool,
    qsa_splits: u32,
    qsa_scores_tokens: u32,
    qsa_selector: qsa::Selector,
    qsa_decode_cuda: bool,
    qsa_contiguous_pages: bool,
    qsa_reuse_selection: bool,
    marlin_dense_fast_decode: bool,
    marlin_dense_n32_decode: bool,
    marlin_dense_sk4_decode: bool,
    marlin_dense_batch_decode: bool,
}

/// Maximum chained draft steps supported by `--mtp-single-graph` I/O buffers.
const MTP_SINGLE_GRAPH_MAX_STEPS: usize = 8;
/// Maximum batch size supported by `--mtp-batch-fast` multi-request chain graphs (`batch = 2..=8`).
const MAX_MTP_BATCH_CHAIN: usize = 8;
/// Cap on distinct captured single-graph MTP chain buckets (covers absorb_rows 1..=8 across
/// greedy/sampled and all QSA split/length buckets so steady-state splits=16 is never starved).
const MAX_MTP_CHAIN_GRAPH_BUCKETS: usize = 384;

/// Wave P4a (`--mtp-batch-fast` + `--mtp-single-graph`): per-request batch chain I/O buffers
/// (~33 KiB GPU 1 VRAM; 0 B when `--mtp-batch-fast` is off), reusing `MtpSingleGraphState`'s
/// already-resident `pre_normed_embed` and `vocab_to_local_lut`.
struct MtpBatchChainBuffers<'ctx> {
    init_positions: DeviceBuffer<'ctx, i32>,
    staged_init_positions: PinnedBuffer<'ctx, i32>,
    uniform_u: DeviceBuffer<'ctx, f64>,
    staged_uniform_u: PinnedBuffer<'ctx, f64>,
    sampling_params: DeviceBuffer<'ctx, f32>,
    staged_sampling_params: PinnedBuffer<'ctx, f32>,
    chain_tokens_out: DeviceBuffer<'ctx, i32>,
    host_tokens_out: PinnedBuffer<'ctx, i32>,
    chain_argmax_out: DeviceBuffer<'ctx, i32>,
    chain_topk_vals_out: DeviceBuffer<'ctx, f32>,
    host_topk_vals_out: PinnedBuffer<'ctx, f32>,
    chain_topk_ids_out: DeviceBuffer<'ctx, i32>,
    host_topk_ids_out: PinnedBuffer<'ctx, i32>,
}

impl<'ctx> MtpBatchChainBuffers<'ctx> {
    #[cfg(test)]
    fn device_bytes() -> usize {
        let slots = MTP_SINGLE_GRAPH_MAX_STEPS * MAX_MTP_BATCH_CHAIN;
        MAX_MTP_BATCH_CHAIN * size_of::<i32>()
            + slots * size_of::<f64>()
            + MAX_MTP_BATCH_CHAIN * 4 * size_of::<f32>()
            + 2 * slots * size_of::<i32>()
            + slots * sample::TOP_K_MAX * (size_of::<f32>() + size_of::<i32>())
    }

    fn allocate(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        let slots = MTP_SINGLE_GRAPH_MAX_STEPS * MAX_MTP_BATCH_CHAIN;
        let k_elems = slots * sample::TOP_K_MAX;
        Ok(Self {
            init_positions: ctx.allocate(MAX_MTP_BATCH_CHAIN)?,
            staged_init_positions: ctx.allocate_pinned(MAX_MTP_BATCH_CHAIN)?,
            uniform_u: ctx.allocate(slots)?,
            staged_uniform_u: ctx.allocate_pinned(slots)?,
            sampling_params: ctx.allocate(MAX_MTP_BATCH_CHAIN * 4)?,
            staged_sampling_params: ctx.allocate_pinned(MAX_MTP_BATCH_CHAIN * 4)?,
            chain_tokens_out: ctx.allocate(slots)?,
            host_tokens_out: ctx.allocate_pinned(slots)?,
            chain_argmax_out: ctx.allocate(slots)?,
            chain_topk_vals_out: ctx.allocate(k_elems)?,
            host_topk_vals_out: ctx.allocate_pinned(k_elems)?,
            chain_topk_ids_out: ctx.allocate(k_elems)?,
            host_topk_ids_out: ctx.allocate_pinned(k_elems)?,
        })
    }
}

/// Persistent GPU 1 tables and I/O buffers for `--mtp-single-graph` (Wave Q24 + Q29 + P4a).
/// Allocated ONLY when `options.mtp_head && options.mtp_single_graph` (0 B when off).
struct MtpSingleGraphState<'ctx> {
    vocab_len: usize,
    pre_normed_embed: DeviceBuffer<'ctx, u16>,
    vocab_to_local_lut: DeviceBuffer<'ctx, i32>,
    absorb_last_row: DeviceBuffer<'ctx, i32>,
    staged_absorb_last_row: PinnedBuffer<'ctx, i32>,
    uniform_u: DeviceBuffer<'ctx, f64>,
    staged_uniform_u: PinnedBuffer<'ctx, f64>,
    sampling_params: DeviceBuffer<'ctx, f32>,
    staged_sampling_params: PinnedBuffer<'ctx, f32>,
    chain_tokens_out: DeviceBuffer<'ctx, i32>,
    host_tokens_out: PinnedBuffer<'ctx, i32>,
    chain_argmax_out: DeviceBuffer<'ctx, i32>,
    chain_topk_vals_out: DeviceBuffer<'ctx, f32>,
    host_topk_vals_out: PinnedBuffer<'ctx, f32>,
    chain_topk_ids_out: DeviceBuffer<'ctx, i32>,
    host_topk_ids_out: PinnedBuffer<'ctx, i32>,
    batch_chain: Option<MtpBatchChainBuffers<'ctx>>,
}

impl<'ctx> MtpSingleGraphState<'ctx> {
    fn device_bytes(vocab_len: usize) -> usize {
        vocab_len * HIDDEN_SIZE * size_of::<u16>()
            + VOCAB_SIZE * size_of::<i32>()
            + size_of::<i32>()
            + MTP_SINGLE_GRAPH_MAX_STEPS * size_of::<f64>()
            + 4 * size_of::<f32>()
            + 2 * MTP_SINGLE_GRAPH_MAX_STEPS * size_of::<i32>()
            + MTP_SINGLE_GRAPH_MAX_STEPS * sample::TOP_K_MAX * (size_of::<f32>() + size_of::<i32>())
    }

    fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        host: Arc<HostTensors>,
        vocab: &DraftVocab,
        enable_batch_chain: bool,
    ) -> Result<Self, ExecutorError> {
        let glue = mtp::MtpGlue::from_host(host)?;
        let vocab_len = vocab.len();
        let ids_i64: Vec<i64> = vocab.ids().iter().map(|&id| i64::from(id)).collect();
        let pre_normed_embed = ctx.allocate::<u16>(vocab_len * HIDDEN_SIZE)?;
        // Upload in chunks (4096 rows = 20 MiB) to keep transient pinned host RAM small.
        const CHUNK_ROWS: usize = 4096;
        let chunk_rows = vocab_len.min(CHUNK_ROWS);
        let mut staged = ctx.allocate_pinned::<u16>(chunk_rows * HIDDEN_SIZE)?;
        for (chunk_idx, id_chunk) in ids_i64.chunks(CHUNK_ROWS).enumerate() {
            let normed = glue.normed_embed(id_chunk)?;
            let row_offset = chunk_idx * CHUNK_ROWS;
            if id_chunk.len() == chunk_rows {
                staged.as_mut_slice()?.copy_from_slice(&normed);
                stream.copy_from_host_range(
                    &staged,
                    &pre_normed_embed,
                    row_offset * HIDDEN_SIZE,
                )?;
            } else {
                let mut tail = ctx.allocate_pinned::<u16>(normed.len())?;
                tail.as_mut_slice()?.copy_from_slice(&normed);
                stream.copy_from_host_range(&tail, &pre_normed_embed, row_offset * HIDDEN_SIZE)?;
            }
        }
        let mut lut_host = ctx.allocate_pinned::<i32>(VOCAB_SIZE)?;
        let lut_slice = lut_host.as_mut_slice()?;
        lut_slice.fill(-1);
        for (local_idx, &global_id) in vocab.ids().iter().enumerate() {
            lut_slice[global_id as usize] = local_idx as i32;
        }
        let vocab_to_local_lut = ctx.allocate::<i32>(VOCAB_SIZE)?;
        stream.copy_from_host(&lut_host, &vocab_to_local_lut)?;

        let k_elems = MTP_SINGLE_GRAPH_MAX_STEPS * sample::TOP_K_MAX;
        let batch_chain = if enable_batch_chain {
            Some(MtpBatchChainBuffers::allocate(ctx)?)
        } else {
            None
        };
        Ok(Self {
            vocab_len,
            pre_normed_embed,
            vocab_to_local_lut,
            absorb_last_row: ctx.allocate(1)?,
            staged_absorb_last_row: ctx.allocate_pinned(1)?,
            uniform_u: ctx.allocate(MTP_SINGLE_GRAPH_MAX_STEPS)?,
            staged_uniform_u: ctx.allocate_pinned(MTP_SINGLE_GRAPH_MAX_STEPS)?,
            sampling_params: ctx.allocate(4)?,
            staged_sampling_params: ctx.allocate_pinned(4)?,
            chain_tokens_out: ctx.allocate(MTP_SINGLE_GRAPH_MAX_STEPS)?,
            host_tokens_out: ctx.allocate_pinned(MTP_SINGLE_GRAPH_MAX_STEPS)?,
            chain_argmax_out: ctx.allocate(MTP_SINGLE_GRAPH_MAX_STEPS)?,
            chain_topk_vals_out: ctx.allocate(k_elems)?,
            host_topk_vals_out: ctx.allocate_pinned(k_elems)?,
            chain_topk_ids_out: ctx.allocate(k_elems)?,
            host_topk_ids_out: ctx.allocate_pinned(k_elems)?,
            batch_chain,
        })
    }
}

/// Output of one fused `--mtp-single-graph` absorb + chained draft round.
pub(crate) struct MtpSingleGraphRound {
    pub drafts: Vec<i32>,
    pub proposals: Vec<sample::Proposal>,
    pub confidences: Vec<f32>,
    pub is_sampled: bool,
    /// Optional mapped root (`s = 0`) Top-K `(logits, global_ids)` for single-graph `Fork5`.
    pub root_topk: Option<(Vec<f32>, Vec<i32>)>,
    pub phases: mtp::DraftPhaseTiming,
}

/// Output of one fused `--mtp-batch-fast` + `--mtp-single-graph` multi-request draft round.
pub(crate) struct MtpBatchGraphRound {
    pub drafts: Vec<Vec<i32>>,
    pub proposals: Vec<Vec<sample::Proposal>>,
    pub confidences: Vec<Vec<f32>>,
    pub has_sampled: bool,
    pub phases: mtp::DraftPhaseTiming,
}

/// `lm_topk`'s outputs, `[MAX_FLAT_ROWS, TOP_K_MAX]` each, and the pinned
/// buffers a sampled step downloads them into.
struct TopkBuffers<'ctx> {
    logits: DeviceBuffer<'ctx, f32>,
    ids: DeviceBuffer<'ctx, i32>,
    host_logits: PinnedBuffer<'ctx, f32>,
    host_ids: PinnedBuffer<'ctx, i32>,
}

/// Wave D12 (`--fast-presence-topk20`): fixed Rank-1 device + pinned host
/// staging buffers for the active solo slot's presence bitmask (`31,040 B`),
/// step input tokens (`32 B`), and presence penalty scalar (`4 B`). Fixed
/// device addresses make `lm_topk20_penalized_split_cuda` 100% CUDA-graph safe
/// across any presence penalty value.
struct PresenceTopkBuffers<'ctx> {
    mask_dev: DeviceBuffer<'ctx, u32>,
    step_tokens_dev: DeviceBuffer<'ctx, i32>,
    penalty_dev: DeviceBuffer<'ctx, f32>,
    mask_host: PinnedBuffer<'ctx, u32>,
    step_tokens_host: PinnedBuffer<'ctx, i32>,
    penalty_host: PinnedBuffer<'ctx, f32>,
}

/// Wave P4b (`--fast-batch-topk`): fixed Rank-1 multi-slot presence-penalty bitmask
/// (`16 * 31,040 B = 496,640 B < 0.5 MiB`) + per-row slot/offset/penalty/step-token
/// staging buffers. Allocated lazily on first eligible sampled slot (0 B when off).
struct BatchPresenceTopkBuffers<'ctx> {
    masks_dev: DeviceBuffer<'ctx, u32>,
    masks_host: Box<[PinnedBuffer<'ctx, u32>]>,
    row_to_slot_dev: DeviceBuffer<'ctx, i32>,
    row_to_step_offset_dev: DeviceBuffer<'ctx, i32>,
    step_tokens_dev: DeviceBuffer<'ctx, i32>,
    penalty_dev: DeviceBuffer<'ctx, f32>,
    row_to_slot_host: PinnedBuffer<'ctx, i32>,
    row_to_step_offset_host: PinnedBuffer<'ctx, i32>,
    step_tokens_host: PinnedBuffer<'ctx, i32>,
    penalty_host: PinnedBuffer<'ctx, f32>,
    uploaded_mask_version: [u64; MAX_REQUESTS],
    uploaded_slot_generation: [u64; MAX_REQUESTS],
}

impl<'ctx> BatchPresenceTopkBuffers<'ctx> {
    #[cfg(test)]
    fn device_bytes() -> usize {
        MAX_REQUESTS * topk_cuda::PRESENCE_MASK_WORDS * size_of::<u32>()
            + 2 * topk_cuda::MAX_BATCH_TOPK_ROWS * size_of::<i32>()
            + MAX_REQUESTS * topk_cuda::MAX_PRESENCE_STEP_TOKENS * size_of::<i32>()
            + topk_cuda::MAX_BATCH_TOPK_ROWS * size_of::<f32>()
    }

    fn allocate(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        let mut masks_host = Vec::with_capacity(MAX_REQUESTS);
        for _ in 0..MAX_REQUESTS {
            masks_host.push(ctx.allocate_pinned(topk_cuda::PRESENCE_MASK_WORDS)?);
        }
        Ok(Self {
            masks_dev: ctx.allocate(MAX_REQUESTS * topk_cuda::PRESENCE_MASK_WORDS)?,
            masks_host: masks_host.into_boxed_slice(),
            row_to_slot_dev: ctx.allocate(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            row_to_step_offset_dev: ctx.allocate(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            step_tokens_dev: ctx.allocate(MAX_REQUESTS * topk_cuda::MAX_PRESENCE_STEP_TOKENS)?,
            penalty_dev: ctx.allocate(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            row_to_slot_host: ctx.allocate_pinned(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            row_to_step_offset_host: ctx.allocate_pinned(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            step_tokens_host: ctx
                .allocate_pinned(MAX_REQUESTS * topk_cuda::MAX_PRESENCE_STEP_TOKENS)?,
            penalty_host: ctx.allocate_pinned(topk_cuda::MAX_BATCH_TOPK_ROWS)?,
            uploaded_mask_version: [0; MAX_REQUESTS],
            uploaded_slot_generation: [0; MAX_REQUESTS],
        })
    }
}

struct TimedKernel<'ctx> {
    name: String,
    family: &'static str,
    layer: Option<u32>,
    layer_kind: &'static str,
    start: Event<'ctx>,
    end: Event<'ctx>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StepKind {
    Reference,
    GenerationDecode,
    GenerationPrompt,
    GenerationPrefill,
}

impl StepKind {
    fn is_generation(self) -> bool {
        self != Self::Reference
    }

    fn is_prefill(self) -> bool {
        match self {
            Self::GenerationPrefill => true,
            Self::Reference | Self::GenerationDecode | Self::GenerationPrompt => false,
        }
    }
}

#[derive(Clone, Copy)]
struct StagedStep {
    tokens: u32,
    qsa_contiguous_full80: bool,
    qsa_contiguous_pages: bool,
    qsa_uniform_five: bool,
    qsa_extended_ring: bool,
    qsa_skip_ring_write: bool,
    qsa_reuse_selection: bool,
    tree_mode: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PendingStageMode {
    Legacy,
    AllZero,
    AllMtp,
    Mixed,
}

pub(crate) struct PreparedHostStaging {
    prepare_other_seconds: f64,
    stage: StageTiming,
    lengths: StagingLengths,
    total: usize,
    compact: usize,
    hidden_first_rows: [u64; 2],
    device_hidden: Option<DeviceMultiRows>,
    device_hidden_overflow: bool,
    mtp: bool,
    pending_mode: PendingStageMode,
    qsa_page_table_dirty: bool,
    qsa_contiguous_full80: bool,
    ple_ids_seconds: f64,
    ple_gather_seconds: f64,
    ple_dequant_seconds: f64,
    fast_gpu_embed_ple: bool,
}

/// Pure-CPU pre-gathered embedding + PLE rows for the next single-request
/// prefill chunk, built on host heap buffers while GPU 0 executes the current
/// chunk (Wave Q16, 0 B GPU VRAM, zero pinned-buffer mutation while H2D is in
/// flight). Consumed on the next chunk only when `(request, expected_position,
/// expected_ngram_context, token_ids)` match 100% identically.
pub(crate) struct PreparedPleAndEmbed {
    request: Request,
    expected_position: i64,
    expected_ngram_context: [i64; 2],
    token_ids: Vec<i64>,
    /// Pre-gathered 1x embedding rows `[tokens, HIDDEN_SIZE]`.
    embed_bf16: Vec<u16>,
    /// Pre-gathered + dequantized PLE rows `[tokens, PLE_EMBED]`, when PLE is present.
    ple_bf16: Option<Vec<u16>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SlotState {
    Free,
    Ready,
    StepPending(StepKind),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GdnDeltaPending {
    base_row: usize,
    dst_row: usize,
    read_bank: u8,
    accepted_len: u8,
    path_packed: u32,
}

#[derive(Clone, Debug)]
struct Slot {
    state: SlotState,
    recurrent_index: usize,
    position: i64,
    ngram_context: [i64; 2],
    step_tokens: Box<[i64]>,
    /// True when the pending decode step deferred QSA ring writes into `ring_snapshots` (Wave Q27).
    used_qsa_ring_snapshot: bool,
    /// True while the pending step owns the shared `c1_shared_recurrent_base` GDN rows (`T > 5`).
    uses_c1_shared_recurrent: bool,
    /// Highest position written to `caches.ring` since initialization or last `rewind` (Wave Q27 B1).
    qsa_ring_max_written: i64,
    /// Active tree descriptor for a pending tree verify step (`None` for linear chain / prefill).
    active_tree: Option<TreeSpec>,
    /// Wave v16 GDN Rank-1 Delta Replay: next decode round writes into this bank (0 or 1).
    delta_write_bank: u8,
    /// Wave v16 GDN Rank-1 Delta Replay: accepted deltas from the previous decode round awaiting replay/flush.
    delta_pending: Option<GdnDeltaPending>,
    /// Physical recurrent row holding pre-step committed state for the currently pending decode step.
    delta_step_base_row: usize,
    /// Delta bank (0 or 1) written by the currently pending decode step.
    delta_step_write_bank: u8,
}

impl Slot {
    fn free(flat: usize) -> Self {
        Self {
            state: SlotState::Free,
            recurrent_index: 0,
            position: 0,
            ngram_context: [0; 2],
            step_tokens: vec![0; flat].into_boxed_slice(),
            used_qsa_ring_snapshot: false,
            uses_c1_shared_recurrent: false,
            qsa_ring_max_written: -1,
            active_tree: None,
            delta_write_bank: 0,
            delta_pending: None,
            delta_step_base_row: 0,
            delta_step_write_bank: 0,
        }
    }

    fn is_free(&self) -> bool {
        self.state == SlotState::Free
    }

    fn is_pending(&self) -> bool {
        matches!(self.state, SlotState::StepPending(_))
    }

    fn pending_kind(&self) -> Result<StepKind, ExecutorError> {
        match self.state {
            SlotState::StepPending(kind) => Ok(kind),
            SlotState::Free => Err(ExecutorError::DoubleRelease),
            SlotState::Ready => Err(ExecutorError::NoStep),
        }
    }

    fn begin_step(&mut self, kind: StepKind) -> Result<(), ExecutorError> {
        match self.state {
            SlotState::Ready => {
                self.state = SlotState::StepPending(kind);
                Ok(())
            }
            SlotState::Free => Err(ExecutorError::DoubleRelease),
            SlotState::StepPending(_) => Err(ExecutorError::StepPending),
        }
    }

    fn finish_step(&mut self) -> Result<(), ExecutorError> {
        match self.state {
            SlotState::StepPending(_) => {
                self.state = SlotState::Ready;
                self.used_qsa_ring_snapshot = false;
                self.uses_c1_shared_recurrent = false;
                self.active_tree = None;
                Ok(())
            }
            SlotState::Free => Err(ExecutorError::DoubleRelease),
            SlotState::Ready => Err(ExecutorError::NoStep),
        }
    }

    fn abort_step(&mut self) -> Result<(), ExecutorError> {
        self.finish_step()
    }
}

/// The PLE layer's host lookup and executor-owned device state.
struct PleState<'ctx> {
    /// Index of the PLE layer within the executed range.
    position: usize,
    host: Arc<PleHost>,
    /// Committed history per slot + 1 (row 0 unused, matching the GDN pools).
    state: DeviceBuffer<'ctx, u16>,
    /// Post-token history per (slot, token); commit copies the accepted one back.
    snapshots: DeviceBuffer<'ctx, u16>,
    zero: DeviceBuffer<'ctx, u16>,
    /// Gathered FP8 rows of the step, dequantized into `staged`.
    fp8: Vec<u8>,
    ids_scratch: Vec<i64>,
    staged: PinnedBuffer<'ctx, u16>,
    embeddings: DeviceBuffer<'ctx, u16>,
    /// Optional 256-entry exact FP8->BF16 LUT on device (512 B) when `--fast-gpu-embed-ple-upload` is on.
    fp8_lut_dev: Option<DeviceBuffer<'ctx, u16>>,
    timing: PleTiming,
    kv: DeviceBuffer<'ctx, u16>,
    gated: DeviceBuffer<'ctx, u16>,
    normed: DeviceBuffer<'ctx, u16>,
}

impl<'ctx> PleState<'ctx> {
    /// Bytes of `state` and `snapshots`, the pools with one region per slot.
    fn slot_bytes(slots: usize, slot_stride: usize) -> usize {
        2 * ((slots + 1) * PLE_STATE_ELEMENTS + slots * slot_stride * PLE_STATE_ELEMENTS)
    }

    fn device_bytes(slots: usize, slot_stride: usize, flat: usize) -> usize {
        Self::slot_bytes(slots, slot_stride)
            + 2 * (PLE_STATE_ELEMENTS + flat * (PLE_EMBED + PLE_KV_WIDTH + 2 * HC_WIDTH))
    }

    fn new(
        ctx: &'ctx Context,
        slots: usize,
        slot_stride: usize,
        position: usize,
        host: Arc<PleHost>,
        flat: usize,
    ) -> Result<Self, ExecutorError> {
        if host.hash.context_len() != 2 || host.hash.heads() * host.row_bytes() != PLE_EMBED {
            return Err(ExecutorError::InvalidPackage(
                "PLE must hash 2 context tokens into 2560 embedding values".to_owned(),
            ));
        }
        let heads = host.hash.heads();
        Ok(Self {
            position,
            host,
            state: ctx.allocate((slots + 1) * PLE_STATE_ELEMENTS)?,
            snapshots: ctx.allocate(slots * slot_stride * PLE_STATE_ELEMENTS)?,
            zero: ctx.allocate(PLE_STATE_ELEMENTS)?,
            fp8: vec![0; flat * PLE_EMBED],
            ids_scratch: Vec::with_capacity(flat * heads),
            staged: ctx.allocate_pinned(flat * PLE_EMBED)?,
            embeddings: ctx.allocate(flat * PLE_EMBED)?,
            fp8_lut_dev: None,
            timing: PleTiming::default(),
            kv: ctx.allocate(flat * PLE_KV_WIDTH)?,
            gated: ctx.allocate(flat * HC_WIDTH)?,
            normed: ctx.allocate(flat * HC_WIDTH)?,
        })
    }
}

/// Persistent secondary stream and fork/join events for overlapping the shared expert
/// with routed MoE under `--moe-zero-copy-overlap`.
/// Field order ensures `stream` synchronizes and destroys before the events drop.
/// Its dedicated cuBLASLt workspace lives on `Layer0Executor::moe_aux_blas_workspace`
/// after `graphs` so graph execs destroy before any device buffer frees.
struct MoeAuxStream<'ctx> {
    stream: Stream<'ctx>,
    fork_event: SyncEvent<'ctx>,
    join_event: SyncEvent<'ctx>,
}

/// One pre-enqueued Rank 0 -> Rank 1 peer payload copy on GPU 1's dedicated DMA stream
/// (`--pp-prefill-async-dma`, Wave P2).
struct PreloadedPeerCopy<'ctx> {
    /// Receive slot index: `0` = `scratch.inputs`, `1` = `scratch.peer_recv_staging`.
    slot: usize,
    copy: OverlapPeerCopy<'ctx>,
    /// Exact `(source_addr, source_context, tokens)` tuples copied, verified on consumption.
    rows: Vec<(u64, usize, usize)>,
}

/// Dedicated GPU-1 P2P DMA stream + preloaded-chunk state (`--pp-prefill-async-dma`, Wave P2).
/// Declared on `Layer0Executor` right after `moe_aux` (before `graphs`/`scratch`) so `stream`
/// synchronizes and destroys before any device receive buffer frees.
struct PeerAsyncDma<'ctx> {
    stream: Stream<'ctx>,
    preloaded: RefCell<Option<PreloadedPeerCopy<'ctx>>>,
}

/// Dedicated GPU-1 MTP embed H2D stream + pinned host staging buffers (`--pp-prefill-async-dma`,
/// Wave P2). Declared on `Layer0Executor` right after `peer_dma` (before `graphs`/`scratch`)
/// so `stream` synchronizes and destroys before `mtp_embed_device` frees.
struct MtpEmbedAsyncDma<'ctx> {
    stream: Stream<'ctx>,
    /// Full-chunk pinned host buffer `[flat, HIDDEN_SIZE]` written on CPU during Rank 1
    /// `post_launch` and uploaded asynchronously onto `stream` into `scratch.mtp_embed_device`.
    pinned: RefCell<PinnedBuffer<'ctx, u16>>,
    /// Small pinned host buffer `[MAX_REQUESTS, HIDDEN_SIZE]` (`<= 80 KiB` host RAM, 0 B VRAM)
    /// for uploading final-chunk last rows (`next_token`) on `self.stream` after Rank 1 returns.
    tail_pinned: RefCell<PinnedBuffer<'ctx, u16>>,
    /// Completion event recorded on `stream` after the async H2D upload of known rows.
    pending_event: RefCell<Option<Event<'ctx>>>,
}

/// Static device pointer tables uploaded once at load for Wave D4 single-launch
/// `gdn_batch_commit_restore_cuda` (< 512 B total VRAM; allocated only when
/// `--fast-commit` is enabled and `gdn_cuda` provides the kernel).
struct BatchCommitTables<'ctx> {
    gdn_snap_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    gdn_conv_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    num_gdn_layers: usize,
    qsa_snap_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    qsa_ring_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    num_qsa_layers: usize,
}

impl<'ctx> BatchCommitTables<'ctx> {
    fn upload(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        states: &[LayerPools<'ctx>],
    ) -> Result<Self, ExecutorError> {
        let mut gdn_snaps = Vec::new();
        let mut gdn_convs = Vec::new();
        let mut qsa_snaps = Vec::new();
        let mut qsa_rings = Vec::new();
        for pool in states {
            match pool {
                LayerPools::Gdn(gdn) => {
                    gdn_snaps.push(gdn.conv_snapshots.raw_address());
                    gdn_convs.push(gdn.conv.raw_address());
                }
                LayerPools::Qsa(qsa) => {
                    if let Some(snapshots) = qsa.ring_snapshots.as_ref() {
                        qsa_snaps.push(snapshots.raw_address());
                        qsa_rings.push(qsa.ring.raw_address());
                    }
                }
            }
        }
        let upload_vec = |vals: &[u64]| -> Result<Option<DeviceBuffer<'ctx, u64>>, ExecutorError> {
            if vals.is_empty() {
                return Ok(None);
            }
            let mut host = ctx.allocate_pinned::<u64>(vals.len())?;
            host.as_mut_slice()?.copy_from_slice(vals);
            let dev = ctx.allocate::<u64>(vals.len())?;
            stream.copy_from_host(&host, &dev)?;
            Ok(Some(dev))
        };
        Ok(Self {
            gdn_snap_ptrs: upload_vec(&gdn_snaps)?,
            gdn_conv_ptrs: upload_vec(&gdn_convs)?,
            num_gdn_layers: gdn_snaps.len(),
            qsa_snap_ptrs: upload_vec(&qsa_snaps)?,
            qsa_ring_ptrs: upload_vec(&qsa_rings)?,
            num_qsa_layers: qsa_snaps.len(),
        })
    }
}

/// Fixed-address host/device metadata scratch for opt-in `--mtp-tree` (`M <= 8`).
/// Allocated ONLY when `options.mtp_tree.enabled` (0 B when off; 960 B when on).
/// All 10 arrays are packed at 32-byte aligned offsets into ONE pinned + ONE device
/// buffer so every tree step uploads all metadata in a single `cuMemcpyHtoDAsync`.
/// Fixed device addresses keep one captured `M = 8` CUDA graph reusable across all tree topologies.
struct TreeScratch<'ctx> {
    host: PinnedBuffer<'ctx, i32>,
    dev: DeviceBuffer<'ctx, i32>,
}

impl<'ctx> TreeScratch<'ctx> {
    const OFF_PARENT: usize = 0; // 8 i32 (32 B)
    const OFF_CONV_ANC: usize = 8; // 24 i32 (96 B)
    const OFF_PLE_ANC: usize = 32; // 80 i32 (320 B)
    const OFF_CACHE_POS: usize = 112; // 8 i32 (32 B)
    const OFF_PREFIX_POS: usize = 120; // 8 i32 (32 B)
    const OFF_PATH_SLOTS: usize = 128; // 64 i32 (256 B)
    const OFF_CLOSED_NODES: usize = 192; // 16 i32 (64 B)
    const OFF_CLOSED_BLOCKS: usize = 208; // 16 i32 (64 B)
    const OFF_BASE_LEN: usize = 224; // 1 i32 padded to 8 i32 (32 B)
    const OFF_PRESENCE_ANC: usize = 232; // 8 u32 stored as i32 bits (32 B)
    const TOTAL_I32: usize = 240; // 960 B total

    fn new(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        use tree_spec::{MAX_TREE_CLOSED_BLOCKS, MAX_TREE_DEPTH, MAX_TREE_NODES};
        debug_assert_eq!(MAX_TREE_NODES, 8);
        debug_assert_eq!(MAX_TREE_DEPTH, 8);
        debug_assert_eq!(MAX_TREE_CLOSED_BLOCKS, 2);
        Ok(Self {
            host: ctx.allocate_pinned(Self::TOTAL_I32)?,
            dev: ctx.allocate(Self::TOTAL_I32)?,
        })
    }

    fn parent_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_PARENT)?)
    }

    fn conv_anc_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_CONV_ANC)?)
    }

    fn ple_anc_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_PLE_ANC)?)
    }

    fn cache_pos_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_CACHE_POS)?)
    }

    fn prefix_pos_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_PREFIX_POS)?)
    }

    fn path_slots_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_PATH_SLOTS)?)
    }

    fn closed_nodes_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_CLOSED_NODES)?)
    }

    fn closed_blocks_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_CLOSED_BLOCKS)?)
    }

    fn base_len_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_BASE_LEN)?)
    }

    fn presence_anc_arg(&self) -> Result<KernelArg<'ctx, '_>, ExecutorError> {
        Ok(self.dev.as_arg_at(Self::OFF_PRESENCE_ANC)?)
    }

    #[cfg(test)]
    fn closed_nodes_slice(&self) -> Result<&[i32], ExecutorError> {
        Ok(&self.host.as_slice()?[Self::OFF_CLOSED_NODES..Self::OFF_CLOSED_BLOCKS])
    }

    #[cfg(test)]
    fn closed_blocks_slice(&self) -> Result<&[i32], ExecutorError> {
        Ok(&self.host.as_slice()?[Self::OFF_CLOSED_BLOCKS..Self::OFF_BASE_LEN])
    }

    fn upload_for_tree(
        &mut self,
        stream: &Stream<'ctx>,
        tree: &TreeSpec,
        base_len: i32,
    ) -> Result<(), ExecutorError> {
        let (_rope, cache) = tree.qsa_positions(base_len);
        let committed_blocks = base_len / (COMPRESS_RATIO as i32);
        let prefix_pos = if committed_blocks > 0 {
            committed_blocks * (COMPRESS_RATIO as i32) - 1
        } else {
            -1
        };
        let (closed_nodes, closed_blocks) = tree.qsa_closed_blocks(base_len);
        let presence_anc = tree.presence_anc_masks();
        {
            let buf = self.host.as_mut_slice()?;
            buf[Self::OFF_PARENT..Self::OFF_CONV_ANC].copy_from_slice(&tree.parents_i32());
            buf[Self::OFF_CONV_ANC..Self::OFF_PLE_ANC].copy_from_slice(&tree.gdn_conv_ancestors());
            buf[Self::OFF_PLE_ANC..Self::OFF_CACHE_POS].copy_from_slice(&tree.ple_ancestors());
            buf[Self::OFF_CACHE_POS..Self::OFF_PREFIX_POS].copy_from_slice(&cache);
            buf[Self::OFF_PREFIX_POS..Self::OFF_PATH_SLOTS].fill(prefix_pos);
            buf[Self::OFF_PATH_SLOTS..Self::OFF_CLOSED_NODES]
                .copy_from_slice(&tree.qsa_path_slots(base_len));
            buf[Self::OFF_CLOSED_NODES..Self::OFF_CLOSED_BLOCKS].copy_from_slice(&closed_nodes);
            buf[Self::OFF_CLOSED_BLOCKS..Self::OFF_BASE_LEN].copy_from_slice(&closed_blocks);
            buf[Self::OFF_BASE_LEN..Self::OFF_PRESENCE_ANC].fill(0);
            buf[Self::OFF_BASE_LEN] = base_len;
            for (dst, &mask) in buf[Self::OFF_PRESENCE_ANC..Self::TOTAL_I32]
                .iter_mut()
                .zip(&presence_anc)
            {
                *dst = mask as i32;
            }
        }
        stream.copy_from_host_async(&self.host, &self.dev)?;
        Ok(())
    }

    /// Uploads QSA frontier metadata for a single level of Layer-48 parallel tree drafting.
    /// `frontier_nodes` are 1-based tree node IDs at depth `d >= 1`; each node `u` is written
    /// at `cache_pos = base_len + (u - 1)` and attends to committed prefix `0..base_len` plus
    /// its tree ancestors `[base_len + (anc - 1) ...]` without mutating `ring` or `compressed`.
    fn upload_for_drafter_frontier(
        &mut self,
        stream: &Stream<'ctx>,
        tree: &TreeSpec,
        frontier_nodes: &[usize],
        base_len: i32,
    ) -> Result<(), ExecutorError> {
        use tree_spec::MAX_TREE_DEPTH;
        let committed_blocks = base_len / (COMPRESS_RATIO as i32);
        let prefix_pos = if committed_blocks > 0 {
            committed_blocks * (COMPRESS_RATIO as i32) - 1
        } else {
            -1
        };
        {
            let buf = self.host.as_mut_slice()?;
            buf[Self::OFF_PARENT..Self::OFF_CONV_ANC].fill(-1);
            // All negative conv_anc so qsa_index_prep_tree reads committed ring safely (never OOB on qkv).
            let conv = &mut buf[Self::OFF_CONV_ANC..Self::OFF_PLE_ANC];
            for row in 0..frontier_nodes.len() {
                conv[row * 3] = -3;
                conv[row * 3 + 1] = -2;
                conv[row * 3 + 2] = -1;
            }
            buf[Self::OFF_CACHE_POS..Self::OFF_PREFIX_POS].fill(base_len);
            buf[Self::OFF_PATH_SLOTS..Self::OFF_CLOSED_NODES].fill(base_len);
            for (row, &node) in frontier_nodes.iter().enumerate() {
                debug_assert!(node >= 1 && node < tree.len);
                buf[Self::OFF_CACHE_POS + row] = base_len + (node as i32 - 1);
                // Path excluding root 0: nodes at depth 1..=depth[node] map to offset 0..depth[node]-1.
                let full_path = tree.path_to(node);
                for (d_off, &anc) in full_path.iter().skip(1).enumerate() {
                    if d_off < MAX_TREE_DEPTH {
                        buf[Self::OFF_PATH_SLOTS + row * MAX_TREE_DEPTH + d_off] =
                            base_len + (anc as i32 - 1);
                    }
                }
            }
            buf[Self::OFF_PREFIX_POS..Self::OFF_PATH_SLOTS].fill(prefix_pos);
            // Mark any straddling ancestor block in `committed_blocks..visible_blocks` with sentinel
            // `closed_node = -2` so `qsa_tree_block_scores_cuda` writes a deterministic finite score
            // (`1.0e4f`) and `qsa_select*` never reads uninitialized `scores` slots at `base_len >= 2048`.
            buf[Self::OFF_CLOSED_NODES..Self::OFF_CLOSED_BLOCKS].fill(-1);
            buf[Self::OFF_CLOSED_BLOCKS..Self::OFF_BASE_LEN].fill(-1);
            for (row, &node) in frontier_nodes.iter().enumerate() {
                let d_off = i32::from(tree.depth[node].saturating_sub(1));
                let rope_pos = base_len + d_off;
                let visible_blocks = (rope_pos + 1) / (COMPRESS_RATIO as i32);
                for slot_i in 0..tree_spec::MAX_TREE_CLOSED_BLOCKS {
                    let blk = committed_blocks + slot_i as i32;
                    if blk < visible_blocks {
                        let idx = row * tree_spec::MAX_TREE_CLOSED_BLOCKS + slot_i;
                        buf[Self::OFF_CLOSED_NODES + idx] = -2;
                        buf[Self::OFF_CLOSED_BLOCKS + idx] = blk;
                    }
                }
            }
            buf[Self::OFF_BASE_LEN..Self::OFF_PRESENCE_ANC].fill(0);
            buf[Self::OFF_BASE_LEN] = base_len;
            buf[Self::OFF_PRESENCE_ANC..Self::TOTAL_I32].fill(0);
        }
        stream.copy_from_host_async(&self.host, &self.dev)?;
        Ok(())
    }
}

/// Static device pointer tables uploaded once at load for single-launch
/// `qsa_tree_commit_compact_cuda` (< 512 B VRAM; allocated ONLY when `options.mtp_tree.enabled`).
struct TreeCommitTables<'ctx> {
    k_cache_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    v_cache_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    comp_cache_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    tree_comp_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    ring_snap_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    ring_cache_ptrs: Option<DeviceBuffer<'ctx, u64>>,
    num_qsa_layers: usize,
}

impl<'ctx> TreeCommitTables<'ctx> {
    fn upload(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        states: &[LayerPools<'ctx>],
    ) -> Result<Self, ExecutorError> {
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut comps = Vec::new();
        let mut tcomps = Vec::new();
        let mut rsnaps = Vec::new();
        let mut rings = Vec::new();
        for pool in states {
            if let LayerPools::Qsa(qsa) = pool
                && let (Some(tcomp), Some(rsnap)) =
                    (qsa.tree_compressed.as_ref(), qsa.ring_snapshots.as_ref())
            {
                ks.push(qsa.key.raw_address());
                vs.push(qsa.value.raw_address());
                comps.push(qsa.compressed.raw_address());
                tcomps.push(tcomp.raw_address());
                rsnaps.push(rsnap.raw_address());
                rings.push(qsa.ring.raw_address());
            }
        }
        let upload_vec = |vals: &[u64]| -> Result<Option<DeviceBuffer<'ctx, u64>>, ExecutorError> {
            if vals.is_empty() {
                return Ok(None);
            }
            let mut host = ctx.allocate_pinned::<u64>(vals.len())?;
            host.as_mut_slice()?.copy_from_slice(vals);
            let dev = ctx.allocate::<u64>(vals.len())?;
            stream.copy_from_host(&host, &dev)?;
            Ok(Some(dev))
        };
        Ok(Self {
            k_cache_ptrs: upload_vec(&ks)?,
            v_cache_ptrs: upload_vec(&vs)?,
            comp_cache_ptrs: upload_vec(&comps)?,
            tree_comp_ptrs: upload_vec(&tcomps)?,
            ring_snap_ptrs: upload_vec(&rsnaps)?,
            ring_cache_ptrs: upload_vec(&rings)?,
            num_qsa_layers: ks.len(),
        })
    }
}

/// Executes a contiguous range of GDN decoder layers (layer 0 alone, or e.g. 0..=2 with PLE).
pub struct Layer0Executor<'ctx> {
    context: &'ctx Context,
    stream: Stream<'ctx>,
    /// Secondary stream for shared-expert overlap (Unit P6b), declared right after
    /// `stream` so both streams synchronize and destroy before graphs/buffers drop.
    moe_aux: Option<MoeAuxStream<'ctx>>,
    /// Dedicated GPU-1 P2P DMA stream for `--pp-prefill-async-dma` (Wave P2, Rank 1 only).
    /// Declared before `graphs` and `scratch` so it synchronizes before buffers drop.
    peer_dma: Option<PeerAsyncDma<'ctx>>,
    /// Dedicated GPU-1 MTP embed H2D stream + pinned staging for `--pp-prefill-async-dma`
    /// (Wave P2, Drafter only). Declared before `graphs` and `scratch`.
    mtp_embed_dma: Option<MtpEmbedAsyncDma<'ctx>>,
    /// Instantiated step graphs by bucket. Declared before every buffer owner so the
    /// execs are destroyed (after the stream's drop-time sync) before any buffer frees.
    graphs: HashMap<GraphKey, GraphExec<'ctx>>,
    graph_nodes: HashMap<GraphKey, usize>,
    eager_only: HashSet<GraphKey>,
    /// Wave Q24 (`--mtp-single-graph`): captured single-request chained MTP graphs.
    /// Declared right after `graphs` (before all device buffers) so execs destroy before buffers free.
    mtp_chain_graphs: HashMap<MtpChainGraphKey, GraphExec<'ctx>>,
    mtp_chain_eager_only: HashSet<MtpChainGraphKey>,
    dflash2_taps: Option<dflash2_taps::Taps<'ctx>>,
    graph_steps: BTreeMap<u32, GraphStepCounts>,
    cuda_graph: bool,
    hc_kernels: HcKernels,
    gdn_kernels: GdnKernels,
    gdn_decode_fast: bool,
    gdn_fused_norm: bool,
    gdn_prefill_conv_fused: bool,
    gdn_prefill_norm_cuda: bool,
    gdn_fused_norm_scratch: Option<GdnFusedNormScratch<'ctx>>,
    gdn_delta_replay: bool,
    gdn_delta_replay_scratch: Option<GdnDeltaReplayScratch<'ctx>>,
    fast_pipeline_stage: bool,
    fast_ple_stage: bool,
    fast_commit: bool,
    batch_commit: Option<BatchCommitTables<'ctx>>,
    mtp_tree: MtpTreeConfig,
    tree_scratch: Option<TreeScratch<'ctx>>,
    tree_commit: Option<TreeCommitTables<'ctx>>,
    tree_streams_compact_event: Option<SyncEvent<'ctx>>,
    tree_streams_compact_pending: Cell<bool>,
    active_tree_step: Cell<Option<TreeSpec>>,
    active_frontier_override: RefCell<Option<(TreeSpec, Vec<usize>, i32)>>,
    ple_pool: Option<Arc<PleGatherPool>>,
    has_gdn: bool,
    qsa_decode_fast: bool,
    qsa_prep_overlap: bool,
    qsa_prep_overlap_prefill: bool,
    qsa_cuda_select_split: bool,
    qsa_prefill_fast: bool,
    qsa_decode_cuda: bool,
    qsa_decode_cuda_splits: QsaDecodeCudaSplits,
    qsa_decode_splits_v2: bool,
    qsa_coarse_graph_buckets: bool,
    qsa_scores_cuda_decode: bool,
    qsa_scores_prefill_m32: bool,
    mtp_reuse_qsa_selection: bool,
    mtp_prefill_cache_only: bool,
    gdn_cuda: Option<gdn_cuda::GdnCudaBackend<'ctx>>,
    gdn_chunk_cuda: Option<gdn_chunk_cuda::GdnChunkCudaBackend<'ctx>>,
    qkvz_bf16: bool,
    last_graph: RefCell<GraphStepInfo>,
    blas: Option<(Blas<'ctx>, DeviceBuffer<'ctx, u8>)>,
    /// Dedicated cuBLASLt workspace for `moe_aux`, declared after `graphs` right next
    /// to `blas` so drop order is: streams sync/destroy -> `graphs` destroy -> workspaces free.
    moe_aux_blas_workspace: Option<DeviceBuffer<'ctx, u8>>,
    gemm_triton_families: Vec<GemmFamily>,
    small_gemm: SmallGemm,
    w8a16_tuning: Option<W8a16Tuning>,
    moe_tuning: Option<MoeTuning>,
    shared_int8: bool,
    int8_projections: Vec<Int8ProjectionFamily>,
    int8_projections_replace: bool,
    deferred_replaced_lm_head_bytes: Option<usize>,
    skinny_gemm: Option<skinny_gemm::SkinnyGemmBackend<'ctx>>,
    small_gemm_cuda: Option<small_gemm_cuda::SmallGemmCudaBackend<'ctx>>,
    hc_cuda: Option<hc_cuda::HcCudaBackend<'ctx>>,
    qwen_hc_cuda_max_m: usize,
    qwen_hc_up_repacked: bool,
    qwen_hc_cuda_v5: bool,
    qwen_hc_gated_mix_cuda: bool,
    qwen_moe_block_size: QwenMoeBlockSize,
    qwen_moe_fused_swiglu: bool,
    qwen_fast_moe_align: bool,
    qwen_fast_moe_align_decode: bool,
    qwen_fused_router_align: bool,
    qwen_router_align_v2: bool,
    qwen_moe_reduce_v2_all_m: bool,
    qwen_moe_reduce_v3: bool,
    fast_gpu_embed_ple_upload: bool,
    mtp_tree_implicit_short_selection: bool,
    qsa_merge_one_head_cta: bool,
    gdn_prefill_chunk_v4: bool,
    qwen_hc_up_bf16_fused_large_m: bool,
    qwen_prefill_last_logits: bool,
    qwen_skip_prefill_final_hc: bool,
    qwen_slim_scratch: bool,
    moe_zero_copy_overlap: bool,
    qwen_shared_mlp_overlap: bool,
    router_cuda: Option<router_cuda::RouterCudaBackend<'ctx>>,
    moe_align: MoeAlign,
    perf_routing_probe: bool,
    perf_router_logits: Vec<DeviceBuffer<'ctx, u16>>,
    moe_backend: MoeBackend,
    marlin: Option<marlin::MarlinBackend<'ctx>>,
    marlin_fast: Option<marlin_fast::MarlinFastBackend<'ctx>>,
    w8a16_backend: W8a16Backend,
    marlin_dense: Option<marlin_dense::MarlinDenseBackend<'ctx>>,
    fast_draft_sampling: bool,
    fast_argmax_cuda: bool,
    fast_presence_topk20: bool,
    fast_batch_topk: bool,
    batch_topk_splits_override: Option<u32>,
    topk_cuda: Option<topk_cuda::TopkCudaBackend<'ctx>>,
    mtp_fc_w8a16: bool,
    mtp_fc_overlap: bool,
    mtp_batch_fast: bool,
    mtp_single_graph: Option<MtpSingleGraphState<'ctx>>,
    tensors: HashMap<String, TensorBuffer<'ctx>>,
    /// Entry functions resolved at load, keyed by cubin (one entry symbol per cubin).
    functions: HashMap<String, Function<'ctx>>,
    kernels: HashMap<String, KernelSpec>,
    layers: Vec<u32>,
    /// One pool per executed layer, in range order.
    states: Vec<LayerPools<'ctx>>,
    ple: Option<PleState<'ctx>>,
    /// Present when the range has a QSA layer.
    qsa: Option<QsaScratch<'ctx>>,
    /// Present when `--qsa-cuda-select` is enabled and the range has a QSA layer.
    qsa_cuda: Option<qsa_cuda::QsaCudaBackend<'ctx>>,
    /// Present when `--qsa-prefill-fast` is enabled and the range has a QSA layer.
    qsa_prefill_cuda: Option<qsa_prefill_cuda::QsaPrefillCudaBackend<'ctx>>,
    /// Present when `--qsa-scores-cuda` is enabled and the range has a QSA layer.
    qsa_scores_cuda: Option<qsa_scores_cuda::QsaScoresCudaBackend<'ctx>>,
    /// Present when the range starts at layer 0 and the package has `embed_tokens.weight`.
    embedding: Option<Arc<HostTensors>>,
    embed_ref: Option<HostTensorRef>,
    /// Present with [`ExecutorOptions::layer_inputs`].
    layer_inputs: Option<LayerInputs<'ctx>>,
    footprint: DeviceFootprint,
    max_flat_rows: usize,
    max_decode_tokens: usize,
    decode_slot_stride: usize,
    recurrent_slot_stride: usize,
    c1_shared_recurrent_base: Option<usize>,
    scratch: Scratch<'ctx>,
    staging: Staging<'ctx>,
    generation_payload: Option<PinnedBuffer<'ctx, u16>>,
    generation_argmax: Option<PinnedBuffer<'ctx, i32>>,
    generation_multi: Option<PinnedBuffer<'ctx, u16>>,
    generation_logits: Option<PinnedBuffer<'ctx, u16>>,
    /// `lm_topk` outputs and their host copies, present once a request sampled.
    topk: Option<TopkBuffers<'ctx>>,
    /// Wave D12 (`--fast-presence-topk20`): fixed Rank-1 presence bitmask + step tokens +
    /// penalty staging buffers, allocated lazily on first eligible presence-penalized slot.
    presence_topk: Option<PresenceTopkBuffers<'ctx>>,
    /// Wave P4b (`--fast-batch-topk`): fixed Rank-1 multi-slot presence bitmask + per-row
    /// staging buffers, allocated lazily on first eligible sampled slot (0 B when off).
    batch_presence_topk: Option<BatchPresenceTopkBuffers<'ctx>>,
    /// One row of logits for `head_topk_check`.
    topk_check_logits: Option<PinnedBuffer<'ctx, u16>>,
    /// Sampled requests by slot (`set_sampling`); None decodes greedily.
    samplers: Box<[Option<sample::SlotSampler>]>,
    /// `--adaptive-mtp` on an `mtp_head` executor: always launch `lm_topk` on
    /// generation steps so greedy slots can compute top-1 softmax confidence
    /// without altering `lm_argmax` tokens.
    draft_confidence: bool,
    /// One entry per request slot (`ExecutorOptions::slots`). Every request handle names
    /// an entry of this table, and every per-slot device pool has exactly `slots.len()`
    /// regions, so a validated handle always indexes inside the pools.
    slots: Box<[Slot]>,
    /// Device bytes of the pools that hold one region per slot.
    slot_pool_bytes: usize,
    #[cfg(test)]
    prefetch_calls: RefCell<Vec<(Request, Vec<i64>)>>,
    generations: [u64; MAX_REQUESTS],
    tolerances: HashMap<String, Tolerance>,
    initialize_states: bool,
    kernel_timing: bool,
    final_head: bool,
    mtp_head: bool,
    draft_head: DraftHead,
    draft_vocab: Option<Arc<DraftVocab>>,
    head_multi: bool,
    pipeline_payload: bool,
    dump_worst: Option<PathBuf>,
    dump_worst_top: usize,
    record_kernel_timing: Cell<bool>,
    /// The in-flight step carries MTP device-glue inputs (set per step like
    /// `record_kernel_timing`); `launch_step` runs the FC GEMMs first.
    mtp_step: Cell<bool>,
    /// Wave P2 (`--pp-prefill-async-dma`): the in-flight MTP step reads pre-uploaded
    /// `normed_embed` rows directly from `scratch.mtp_embed_device` instead of `attn_input`.
    mtp_device_embed: Cell<bool>,
    /// Wave P2 (`--pp-prefill-async-dma`): active receive buffer slot for Rank-1 layer 0
    /// (`0` = `scratch.inputs`, `1` = `scratch.peer_recv_staging`). Always reset to `0` after
    /// each step and on error; non-zero disables CUDA graph replay.
    active_device_input_slot: Cell<usize>,
    /// The in-flight step has a sampled request, so its head also launches
    /// `lm_topk` (set per step like `mtp_step`, read until the next step).
    head_topk: Cell<bool>,
    /// Wave D2: the in-flight sampled step dispatches `lm_topk20_{split,merge}_cuda`.
    head_topk_fast20: Cell<bool>,
    /// Wave D12: the in-flight solo Rank-1 sampled step dispatches
    /// `lm_topk20_penalized_{split,merge}_cuda` (read until consumed by host sampling).
    head_topk_presence20: Cell<bool>,
    /// Whether the most recently completed generation step applied `presence_penalty` on GPU
    /// (retained past `head_topk_presence20.replace(false)` so `step_generation_tree_verify_keep_multi`
    /// never double-subtracts `presence_penalty` on CPU).
    last_step_presence_applied: Cell<bool>,
    /// Wave P4b: the in-flight multi-slot Rank-1 sampled step dispatches
    /// `lm_topk20_penalized_batch_split_cuda` + `lm_topk20_penalized_merge_cuda`.
    head_topk_batch_presence20: Cell<bool>,
    /// Wave D2: single-request MTP absorb slices `launch_final_head` to row `tokens - 1`.
    head_last_row_only: Cell<bool>,
    /// Launch and commit semantics of the in-flight step.
    step_kind: Cell<StepKind>,
    /// When true under `--qwen-prefill-last-logits`, non-final prefill chunks skip `lm_head`.
    skip_prefill_lm_head: Cell<bool>,
    /// When true for a non-prefill step, `qsa_index_prep` dispatches its `WRITE_RING = False`
    /// variant without `qsa_ring_snapshot_k8` or `qsa_index_ring_write` (Wave Q27 B1).
    qsa_skip_ring_write: Cell<bool>,
    /// Last compact row index of each request during `GenerationPrefill` (`--qwen-prefill-last-logits`).
    prefill_last_rows: RefCell<PrefillLastRows>,
    timed_kernels: RefCell<Vec<TimedKernel<'ctx>>>,
    timing_stamp: Cell<TimingStamp>,
    /// Latest `stage_inputs` breakdown, copied into each `StepTiming`.
    stage_timing: StageTiming,
}

impl<'ctx> Layer0Executor<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        package: ExecutionPackage<'_>,
        kernels_dir: impl AsRef<Path>,
    ) -> Result<Self, ExecutorError> {
        Self::load_timed(ctx, package, kernels_dir).map(|(executor, _)| executor)
    }

    pub fn load_timed(
        ctx: &'ctx Context,
        package: ExecutionPackage<'_>,
        kernels_dir: impl AsRef<Path>,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        Self::load_with_options(ctx, package, kernels_dir, &ExecutorOptions::default())
    }

    pub fn load_with_options(
        ctx: &'ctx Context,
        package: ExecutionPackage<'_>,
        kernels_dir: impl AsRef<Path>,
        options: &ExecutorOptions,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        Self::load_timed_impl(ctx, package, kernels_dir.as_ref(), true, options)
    }

    pub fn load_validated_with_options(
        ctx: &'ctx Context,
        package: ValidatedPackage<'_>,
        kernels_dir: impl AsRef<Path>,
        options: &ExecutorOptions,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        Self::load_validated_with_shared_qsa_step(ctx, package, kernels_dir, options, None)
    }

    pub fn load_validated_with_shared_qsa_step(
        ctx: &'ctx Context,
        package: ValidatedPackage<'_>,
        kernels_dir: impl AsRef<Path>,
        options: &ExecutorOptions,
        shared_qsa_step: Option<SharedQsaStepScratch<'ctx>>,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        Self::load_validated_with_shared_scratch(
            ctx,
            package,
            kernels_dir,
            options,
            shared_qsa_step,
            None,
        )
    }

    pub(crate) fn load_validated_with_shared_scratch(
        ctx: &'ctx Context,
        package: ValidatedPackage<'_>,
        kernels_dir: impl AsRef<Path>,
        options: &ExecutorOptions,
        shared_qsa_step: Option<SharedQsaStepScratch<'ctx>>,
        shared_marlin_dequant: Option<SharedMarlinDequantScratch<'ctx>>,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        Self::load_validated_impl(
            ctx,
            package,
            kernels_dir.as_ref(),
            true,
            options,
            0.0,
            shared_qsa_step,
            shared_marlin_dequant,
        )
    }

    #[cfg(test)]
    fn load_impl(
        ctx: &'ctx Context,
        package: ExecutionPackage<'_>,
        kernels_dir: &Path,
        strict_shapes: bool,
    ) -> Result<Self, ExecutorError> {
        Self::load_timed_impl(
            ctx,
            package,
            kernels_dir,
            strict_shapes,
            &ExecutorOptions::default(),
        )
        .map(|(executor, _)| executor)
    }

    fn load_timed_impl(
        ctx: &'ctx Context,
        package: ExecutionPackage<'_>,
        kernels_dir: &Path,
        strict_shapes: bool,
        options: &ExecutorOptions,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        ctx.make_current()?;
        let started = Instant::now();
        let package = package.validate()?;
        let package_validation_seconds = started.elapsed().as_secs_f64();
        Self::load_validated_impl(
            ctx,
            package,
            kernels_dir,
            strict_shapes,
            options,
            package_validation_seconds,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_validated_impl(
        ctx: &'ctx Context,
        package: ValidatedPackage<'_>,
        kernels_dir: &Path,
        strict_shapes: bool,
        options: &ExecutorOptions,
        package_validation_seconds: f64,
        shared_qsa_step: Option<SharedQsaStepScratch<'ctx>>,
        shared_marlin_dequant: Option<SharedMarlinDequantScratch<'ctx>>,
    ) -> Result<(Self, LoadTiming), ExecutorError> {
        ctx.make_current()?;
        if let Some(shared) = shared_marlin_dequant.as_ref()
            && shared.context_raw != ctx.raw_handle()
        {
            return Err(ExecutorError::InvalidBatch(
                "shared Marlin dequant scratch belongs to a different CUDA context".to_owned(),
            ));
        }
        if let Some(shared) = shared_qsa_step.as_ref() {
            if !options.qwen_slim_scratch {
                return Err(ExecutorError::InvalidBatch(
                    "shared QSA step scratch requires --qwen-slim-scratch".to_owned(),
                ));
            }
            if shared.context_raw != ctx.raw_handle() {
                return Err(ExecutorError::InvalidBatch(
                    "shared QSA step scratch belongs to a different CUDA context".to_owned(),
                ));
            }
            let expected_max_context = options.max_context.unwrap_or(DEFAULT_MAX_CONTEXT);
            if shared.max_context != expected_max_context {
                return Err(ExecutorError::InvalidBatch(format!(
                    "shared QSA step scratch max_context {} does not match executor max_context {expected_max_context}",
                    shared.max_context
                )));
            }
            let expected_flat = options.effective_max_step_tokens()?;
            if shared.max_flat_rows != expected_flat {
                return Err(ExecutorError::InvalidBatch(format!(
                    "shared QSA step scratch max_flat_rows {} does not match executor max_step_tokens {expected_flat}",
                    shared.max_flat_rows
                )));
            }
            if shared.gated.len() != expected_flat * qsa::ATTENTION_WIDTH
                || shared.selection.len() != expected_flat * SELECTION_STRIDE
                || shared.scores.len() != expected_flat * expected_max_context / COMPRESS_RATIO
            {
                return Err(ExecutorError::InvalidBatch(
                    "shared QSA step scratch buffer sizes do not match executor dimensions"
                        .to_owned(),
                ));
            }
        }
        let mut timing = LoadTiming {
            package_validation_seconds,
            ..LoadTiming::default()
        };
        let shape = package.manifest().shape.layer_range().ok_or_else(|| {
            ExecutorError::InvalidPackage(
                "the executor runs gdn_decode or hybrid_decode packages".to_owned(),
            )
        })?;
        let package_layers: Vec<u32> = shape.layers().collect();
        let layers: Vec<u32> = match options.layers {
            Some((first, last))
                if shape.layers().contains(&first) && shape.layers().contains(&last) =>
            {
                (first..=last).collect()
            }
            Some((first, last)) => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "layers {first}..={last} are outside the package's {}..={}",
                    shape.first_layer, shape.last_layer
                )));
            }
            None => package_layers.clone(),
        };
        if options.final_head && layers.last() != Some(&LAST_LAYER) {
            return Err(ExecutorError::InvalidPackage(
                "the final head requires the executed range to end at the last model layer (47)"
                    .to_owned(),
            ));
        }
        if options.final_head && options.pipeline_payload {
            return Err(ExecutorError::InvalidPackage(
                "final_head and pipeline_payload are separate rank modes".to_owned(),
            ));
        }
        if options.mtp_head && (options.final_head || options.pipeline_payload) {
            return Err(ExecutorError::InvalidPackage(
                "mtp_head is its own rank mode, separate from final_head and pipeline_payload"
                    .to_owned(),
            ));
        }
        if options.mtp_head && layers != [MTP_LAYER] {
            return Err(ExecutorError::InvalidPackage(
                "mtp_head requires the single MTP layer package (layer 48, docs/mtp.md)".to_owned(),
            ));
        }
        if options.head_multi && !options.final_head && !options.mtp_head {
            return Err(ExecutorError::InvalidPackage(
                "head_multi needs a head (final_head or mtp_head)".to_owned(),
            ));
        }
        let head = options.final_head || options.mtp_head;
        if options.head_margins && !head {
            return Err(ExecutorError::InvalidPackage(
                "head_margins needs a head (final_head or mtp_head)".to_owned(),
            ));
        }
        // Margins download full-vocabulary logits rows; a pruned draft
        // head's rows are pruned-width, so the two cannot combine. (The
        // verify head is a different executor and keeps its margins.)
        if options.head_topk_check && !options.final_head {
            return Err(ExecutorError::InvalidPackage(
                "head_topk_check needs final_head".to_owned(),
            ));
        }
        if options.mtp_head && options.head_margins && options.draft_vocab.is_some() {
            return Err(ExecutorError::InvalidPackage(
                "head_margins cannot combine with a pruned draft vocabulary".to_owned(),
            ));
        }
        if options.external_lm_head && !head {
            return Err(ExecutorError::InvalidPackage(
                "external_lm_head needs a head (final_head or mtp_head)".to_owned(),
            ));
        }
        let ple_layers: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| {
                package
                    .tensor_metadata_with_host(
                        &format!("layers.{layer}.ple.kv_proj.weight"),
                        options.host_tensors.as_deref(),
                    )
                    .is_some()
            })
            .map(|(position, _)| position)
            .collect();
        if ple_layers.len() > 1 {
            return Err(ExecutorError::InvalidPackage(
                "at most one PLE layer per range is supported".to_owned(),
            ));
        }
        let is_qsa = |layer: u32| {
            package
                .tensor_metadata_with_host(
                    &format!("layers.{layer}.{QSA_MARKER}"),
                    options.host_tensors.as_deref(),
                )
                .is_some()
        };
        if matches!(package.manifest().shape, ExecutionShape::GdnDecode(_))
            && package_layers.iter().any(|&layer| is_qsa(layer))
        {
            return Err(ExecutorError::InvalidPackage(
                "a gdn_decode package cannot hold QSA layers".to_owned(),
            ));
        }
        if strict_shapes {
            let ple_layer = package_layers.iter().copied().find(|layer| {
                package
                    .tensor_metadata_with_host(
                        &format!("layers.{layer}.ple.kv_proj.weight"),
                        options.host_tensors.as_deref(),
                    )
                    .is_some()
            });
            let qsa_layers: Vec<u32> = package_layers
                .iter()
                .copied()
                .filter(|&layer| is_qsa(layer))
                .collect();
            validate_package(
                &package,
                &package_layers,
                ple_layer,
                &qsa_layers,
                options.host_tensors.as_deref(),
            )?;
        }
        let max_context = options.max_context.unwrap_or(DEFAULT_MAX_CONTEXT);
        if max_context == 0 || !max_context.is_multiple_of(PAGE) {
            return Err(ExecutorError::InvalidPackage(
                "max_context must be a positive multiple of 64".to_owned(),
            ));
        }
        let slots = options.slots.unwrap_or(MAX_REQUESTS);
        if !(1..=MAX_REQUESTS).contains(&slots) {
            return Err(ExecutorError::InvalidPackage(format!(
                "slots must be in 1..={MAX_REQUESTS}"
            )));
        }
        let max_decode_tokens = options.effective_max_decode_tokens()?;
        let decode_slot_stride = options.decode_slot_stride()?;
        let extended_decode = max_decode_tokens > MAX_TOKENS;
        let has_gdn_layers = layers.iter().any(|&layer| !is_qsa(layer));
        let gdn_delta_replay = options.gdn_delta_replay && has_gdn_layers;
        if gdn_delta_replay && options.dump_worst.is_some() {
            return Err(ExecutorError::InvalidPackage(
                "--gdn-delta-replay is not supported with --dump-worst diagnostics".to_owned(),
            ));
        }
        if gdn_delta_replay && max_decode_tokens > 8 {
            return Err(ExecutorError::InvalidPackage(format!(
                "--gdn-delta-replay supports max_decode_tokens <= 8, got {max_decode_tokens}"
            )));
        }
        if options.c1_shared_recurrent_k8 && !extended_decode && !gdn_delta_replay {
            return Err(ExecutorError::InvalidPackage(format!(
                "c1_shared_recurrent_k8 requires max_decode_tokens > {MAX_TOKENS}, got {max_decode_tokens}"
            )));
        }
        let (recurrent_slot_stride, c1_shared_recurrent_base, recurrent_extra_shared) =
            if gdn_delta_replay {
                (2, None, 0)
            } else if options.c1_shared_recurrent_k8 {
                (
                    MAX_TOKENS,
                    Some(1 + slots * MAX_TOKENS),
                    max_decode_tokens - MAX_TOKENS,
                )
            } else {
                (decode_slot_stride, None, 0)
            };
        let flat = options.effective_max_step_tokens()?;
        let selected = |name: &str| {
            layers
                .iter()
                .any(|layer| name.starts_with(&format!("layers.{layer}.")))
                || (head
                    && (name.starts_with("hyper_connection_mixer.") || name == "lm_head.weight"))
                || (options.mtp_head
                    && matches!(name, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight"))
        };
        let uploaded_host_tensor = |name: &str| {
            (is_device_host_tensor(name) && selected(name))
                || (options.mtp_head
                    && name == MTP_NORM_HIDDEN
                    && options
                        .host_tensors
                        .as_deref()
                        .is_some_and(|host| host.get(name).is_some()))
        };
        if head {
            for name in [
                "hyper_connection_mixer.hc_norm.weight",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "hyper_connection_mixer.input_mix_weight_up.weight",
            ] {
                package
                    .tensor_metadata_with_host(name, options.host_tensors.as_deref())
                    .ok_or_else(|| ExecutorError::MissingTensor(name.to_owned()))?;
            }
            let packaged_lm_head = package
                .tensor_metadata_with_host("lm_head.weight", options.host_tensors.as_deref());
            if options.external_lm_head && packaged_lm_head.is_some() {
                return Err(ExecutorError::InvalidPackage(
                    "external_lm_head with a packaged lm_head.weight would upload it twice"
                        .to_owned(),
                ));
            }
            if !options.external_lm_head && packaged_lm_head.is_none() {
                return Err(ExecutorError::MissingTensor("lm_head.weight".to_owned()));
            }
            if options.mtp_head {
                for name in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"] {
                    package
                        .tensor_metadata_with_host(name, options.host_tensors.as_deref())
                        .ok_or_else(|| ExecutorError::MissingTensor(name.to_owned()))?;
                }
            }
        }
        let embedding = match options.host_tensors.as_ref() {
            Some(host) if layers[0] == 0 => match host.get(EMBEDDING) {
                Some((descriptor, _)) => {
                    let shape = dimensions(&descriptor.shape);
                    if descriptor.dtype != DType::Bf16
                        || shape.len() != 2
                        || shape[1] != HIDDEN_SIZE as u64
                    {
                        return Err(ExecutorError::InvalidPackage(format!(
                            "{EMBEDDING} must be BF16 [vocab, {HIDDEN_SIZE}]"
                        )));
                    }
                    Some(host.clone())
                }
                None => None,
            },
            _ => None,
        };
        let qsa_count = layers.iter().filter(|&&layer| is_qsa(layer)).count();
        let has_gdn = qsa_count < layers.len();
        // A valid opt-in manifest adds selector scratch. Keep a manifest error until
        // after the memory check so footprint-only callers can omit the kernel files.
        let qsa_manifest = (qsa_count > 0).then(|| -> Result<_, ExecutorError> {
            let directory = options.qsa_kernels.as_deref().ok_or_else(|| {
                ExecutorError::Manifest(
                    "the range has a QSA layer; pass the QSA kernel directory".to_owned(),
                )
            })?;
            let (manifest, parallel) = read_qsa_manifest(directory)?;
            Ok((directory, manifest, parallel))
        });
        let parallel = matches!(qsa_manifest, Some(Ok((_, _, true))));
        let parallel_elements = qsa::Selector::for_visible(
            parallel && max_context <= qsa::SELECT_MAX_CONTEXT,
            (max_context / COMPRESS_RATIO) as u32,
        )
        .scratch_elements(slots * decode_slot_stride);
        let marlin_sms = if options.moe_backend.uses_marlin() {
            Some(ctx.multi_processor_count()?)
        } else {
            None
        };
        // Pure Marlin reserves the transient one-projection repack bound;
        // the hybrid keeps a second full expert copy per layer resident,
        // so its final (and peak) footprint grows by that copy per layer.
        let marlin_max_block = options.qwen_moe_block_size.max_block_size();
        if marlin_max_block > 8 && !options.marlin_moe_fast {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-block-size 16/32/64/auto/auto64 requires --marlin-moe-fast".to_owned(),
            ));
        }
        if options.qwen_moe_m8_grid4 && !options.marlin_moe_fast {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-m8-grid4 requires --marlin-moe-fast".to_owned(),
            ));
        }
        if options.qwen_moe_m32_grid3 && !options.marlin_moe_fast {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-m32-grid3 requires --marlin-moe-fast".to_owned(),
            ));
        }
        if let Some(splits) = options.batch_topk_splits_override
            && !(1..=topk_cuda::MAX_SPLITS as u32).contains(&splits)
        {
            return Err(ExecutorError::Manifest(format!(
                "--batch-topk-splits must be in 1..={}, got {splits}",
                topk_cuda::MAX_SPLITS
            )));
        }
        if options.qwen_moe_m8_dp {
            if !options.marlin_moe_fast {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-m8-dp requires --marlin-moe-fast".to_owned(),
                ));
            }
            if options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-m8-dp requires --marlin-moe-fast-config auto".to_owned(),
                ));
            }
        }
        if options.qwen_moe_w2_dp {
            if !options.marlin_moe_fast {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-w2-dp requires --marlin-moe-fast".to_owned(),
                ));
            }
            if options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-w2-dp requires --marlin-moe-fast-config auto".to_owned(),
                ));
            }
        }
        if options.qwen_moe_w2_dp_batch && !options.qwen_moe_w2_dp {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-w2-dp-batch requires --qwen-moe-w2-dp".to_owned(),
            ));
        }
        if options.qwen_moe_m32_n256 && marlin_max_block < 32 {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-m32-n256 requires --qwen-moe-block-size 32, 64, auto or auto64"
                    .to_owned(),
            ));
        }
        if options.qwen_moe_fused_swiglu {
            if !matches!(options.moe_backend, MoeBackend::Marlin) {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-fused-swiglu requires --moe-backend marlin".to_owned(),
                ));
            }
            if !options.marlin_moe_fast {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-fused-swiglu requires --marlin-moe-fast".to_owned(),
                ));
            }
            if options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-fused-swiglu requires --marlin-moe-fast-config auto".to_owned(),
                ));
            }
        }
        if options.qwen_fast_moe_align && !options.moe_backend.uses_marlin() {
            return Err(ExecutorError::Manifest(
                "--qwen-fast-moe-align requires --moe-backend marlin or marlin-hybrid".to_owned(),
            ));
        }
        if options.qwen_fast_moe_align_decode && !options.moe_backend.uses_marlin() {
            return Err(ExecutorError::Manifest(
                "--qwen-fast-moe-align-decode requires --moe-backend marlin or marlin-hybrid"
                    .to_owned(),
            ));
        }
        if options.qwen_fused_router_align {
            if !options.moe_zero_copy_overlap {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-router-align requires --moe-zero-copy-overlap".to_owned(),
                ));
            }
            if !matches!(options.moe_backend, MoeBackend::Marlin) {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-router-align requires --moe-backend marlin".to_owned(),
                ));
            }
        }
        if options.qwen_router_align_v2 {
            if !options.moe_zero_copy_overlap {
                return Err(ExecutorError::Manifest(
                    "--qwen-router-align-v2 requires --moe-zero-copy-overlap".to_owned(),
                ));
            }
            if !matches!(options.moe_backend, MoeBackend::Marlin) {
                return Err(ExecutorError::Manifest(
                    "--qwen-router-align-v2 requires --moe-backend marlin".to_owned(),
                ));
            }
        }
        if options.qwen_moe_reduce_v2_all_m && !options.moe_zero_copy_overlap {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-reduce-v2-all-m requires --moe-zero-copy-overlap".to_owned(),
            ));
        }
        if options.qwen_moe_reduce_v3 && !options.moe_zero_copy_overlap {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-reduce-v3 requires --moe-zero-copy-overlap".to_owned(),
            ));
        }
        if options.fast_gpu_embed_ple_upload
            && (!options.moe_zero_copy_overlap || !options.fast_ple_stage)
        {
            return Err(ExecutorError::Manifest(
                "--fast-gpu-embed-ple-upload requires --moe-zero-copy-overlap and --fast-ple-stage"
                    .to_owned(),
            ));
        }
        if options.mtp_tree_implicit_short_selection
            && (!options.mtp_tree.enabled || !options.qsa_cuda_select)
        {
            return Err(ExecutorError::Manifest(
                "--mtp-tree-implicit-short-selection requires --mtp-tree and --qsa-cuda-select"
                    .to_owned(),
            ));
        }
        if options.qsa_merge_one_head_cta && !(options.qsa_decode_cuda || options.qsa_prefill_fast)
        {
            return Err(ExecutorError::Manifest(
                "--qsa-merge-one-head-cta requires --qsa-decode-cuda or --qsa-prefill-fast"
                    .to_owned(),
            ));
        }
        if options.gdn_prefill_chunk_v4
            && (options.gdn_kernels != GdnKernels::CudaChunk || !options.gdn_prefill_conv_fused)
        {
            return Err(ExecutorError::Manifest(
                "--gdn-prefill-chunk-v4 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                    .to_owned(),
            ));
        }
        if options.qwen_hc_up_bf16_fused_large_m && !options.qwen_hc_cuda.is_enabled() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-up-bf16-fused-large-m requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            ));
        }
        if options.qwen_moe_dp_v2 && (!options.marlin_moe_fast || !options.qwen_moe_fused_swiglu) {
            return Err(ExecutorError::Manifest(
                "--qwen-moe-dp-v2 requires --marlin-moe-fast and --qwen-moe-fused-swiglu"
                    .to_owned(),
            ));
        }
        if options.qwen_skip_prefill_final_hc && !options.qwen_prefill_last_logits {
            return Err(ExecutorError::Manifest(
                "--qwen-skip-prefill-final-hc requires --qwen-prefill-last-logits".to_owned(),
            ));
        }
        if options.qwen_shared_mlp_overlap {
            if !options.moe_zero_copy_overlap {
                return Err(ExecutorError::Manifest(
                    "--qwen-shared-mlp-overlap requires --moe-zero-copy-overlap".to_owned(),
                ));
            }
            if options.small_gemm == SmallGemm::Triton {
                return Err(ExecutorError::Manifest(
                    "--qwen-shared-mlp-overlap conflicts with --small-gemm triton".to_owned(),
                ));
            }
        }
        if !(1..=HC_CUDA_MAX_M as usize).contains(&options.qwen_hc_cuda_max_m) {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-hc-cuda-max-m must be in 1..={HC_CUDA_MAX_M}, got {}",
                options.qwen_hc_cuda_max_m
            )));
        }
        if options.qwen_hc_cuda_max_m > HC_CUDA_DEFAULT_MAX_M
            && (!options.qwen_hc_cuda.uses_w8a16() || !options.qwen_hc_cuda_v5)
        {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-hc-cuda-max-m > {HC_CUDA_DEFAULT_MAX_M} requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5"
            )));
        }
        if !options.qwen_hc_cuda.is_enabled() && options.qwen_hc_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-cuda-kernels requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            ));
        }
        if options.qwen_hc_up_repacked && !options.qwen_hc_cuda.uses_w8a16() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-up-repacked requires --qwen-hc-cuda w8a16".to_owned(),
            ));
        }
        if options.qwen_hc_cuda_v5 && !options.qwen_hc_cuda.uses_w8a16() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-cuda-v5 requires --qwen-hc-cuda w8a16".to_owned(),
            ));
        }
        if options.qwen_hc_gated_mix_cuda && !options.qwen_hc_cuda.is_enabled() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-gated-mix-cuda requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            ));
        }
        if options.qwen_hc_cuda.is_enabled() {
            if options.hc_kernels != HcKernels::FusedExact {
                return Err(ExecutorError::Manifest(
                    "--qwen-hc-cuda requires --hc-kernels fused-exact".to_owned(),
                ));
            }
            if options.int8_projections.contains(&Int8ProjectionFamily::Hc) {
                return Err(ExecutorError::Manifest(
                    "--qwen-hc-cuda conflicts with --int8-projections hc".to_owned(),
                ));
            }
        }
        if !options.qwen_skinny_bf16.is_enabled() && options.qwen_skinny_bf16_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--qwen-skinny-bf16-kernels requires --qwen-skinny-bf16 scalar|tc-reg|auto"
                    .to_owned(),
            ));
        }
        if options.qwen_skinny_bf16.is_enabled() && matches!(options.gemm, GemmBackend::Triton) {
            return Err(ExecutorError::Manifest(
                "--qwen-skinny-bf16 requires --gemm cublas".to_owned(),
            ));
        }
        if !options.qwen_fused_mlp_tc && options.small_gemm_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--small-gemm-cuda-kernels requires --qwen-fused-mlp-tc".to_owned(),
            ));
        }
        if options.qwen_fused_mlp_tc {
            if options.small_gemm != SmallGemm::Fused {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-mlp-tc requires --small-gemm fused".to_owned(),
                ));
            }
            if matches!(options.gemm, GemmBackend::Triton) {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-mlp-tc requires --gemm cublas".to_owned(),
                ));
            }
            if options.qwen_shared_mlp_overlap {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-mlp-tc conflicts with --qwen-shared-mlp-overlap".to_owned(),
                ));
            }
            if options.gemm_triton_families.contains(&GemmFamily::Router)
                || options
                    .gemm_triton_families
                    .contains(&GemmFamily::SharedExpert)
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-fused-mlp-tc conflicts with --gemm-triton-ops router/shared".to_owned(),
                ));
            }
        }
        if !options.int8_projections.is_empty() {
            if !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
                return Err(ExecutorError::Manifest(
                    "--int8-projections requires --w8a16-backend marlin".to_owned(),
                ));
            }
            if options.shared_int8
                && options
                    .int8_projections
                    .contains(&Int8ProjectionFamily::Shared)
            {
                return Err(ExecutorError::Manifest(
                    "--int8-projections shared conflicts with --shared-int8".to_owned(),
                ));
            }
            for &family in &options.int8_projections {
                if options.gemm_triton_families.contains(&family.gemm_family()) {
                    return Err(ExecutorError::Manifest(format!(
                        "--int8-projections {} conflicts with --gemm-triton-ops on the same family",
                        family.as_str()
                    )));
                }
            }
        }
        if options.marlin_dense_fast_decode
            && !matches!(options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-fast-decode requires --w8a16-backend marlin".to_owned(),
            ));
        }
        if options.marlin_dense_n32_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-n32-decode requires --w8a16-backend marlin".to_owned(),
            ));
        }
        if options.marlin_dense_sk4_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-sk4-decode requires --w8a16-backend marlin".to_owned(),
            ));
        }
        if options.marlin_dense_batch_decode
            && !matches!(options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-batch-decode requires --w8a16-backend marlin".to_owned(),
            ));
        }
        if options.marlin_dense_dequant_cublas {
            if !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
                return Err(ExecutorError::Manifest(
                    "--marlin-dense-dequant-cublas requires --w8a16-backend marlin".to_owned(),
                ));
            }
            if matches!(options.gemm, GemmBackend::Triton) {
                return Err(ExecutorError::Manifest(
                    "--marlin-dense-dequant-cublas requires --gemm cublas".to_owned(),
                ));
            }
        }
        if !options.marlin_dense_fast_decode && options.marlin_dense_decode_config.is_some() {
            return Err(ExecutorError::Manifest(
                "--marlin-dense-decode-config requires --marlin-dense-fast-decode".to_owned(),
            ));
        }
        if let Some(config) = options.marlin_dense_decode_config.as_deref() {
            marlin_dense::validate_decode_config(config).map_err(ExecutorError::Manifest)?;
        }
        if options.int8_projections_replace {
            if options.int8_projections.is_empty() {
                return Err(ExecutorError::Manifest(
                    "--int8-projections-replace requires --int8-projections".to_owned(),
                ));
            }
            if options.marlin_dense_tiles != MarlinDenseTiles::Wide {
                return Err(ExecutorError::Manifest(
                    "--int8-projections-replace requires --marlin-dense-tiles wide".to_owned(),
                ));
            }
        }
        let mtp_fc_w8a16 = options.mtp_head && options.mtp_fc_w8a16;
        if mtp_fc_w8a16 && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
            return Err(ExecutorError::Manifest(
                "--mtp-fc-w8a16 requires --w8a16-backend marlin".to_owned(),
            ));
        }
        let mtp_fc_overlap = options.mtp_head && options.mtp_fc_overlap;
        if mtp_fc_overlap {
            if !mtp_fc_w8a16 {
                return Err(ExecutorError::Manifest(
                    "--mtp-fc-overlap requires --mtp-fc-w8a16".to_owned(),
                ));
            }
            if !options.moe_zero_copy_overlap {
                return Err(ExecutorError::Manifest(
                    "--mtp-fc-overlap requires --moe-zero-copy-overlap".to_owned(),
                ));
            }
        }
        let mtp_single_graph_enabled = options.mtp_head && options.mtp_single_graph;
        if mtp_single_graph_enabled {
            if !options.cuda_graph {
                return Err(ExecutorError::Manifest(
                    "--mtp-single-graph requires --cuda-graph".to_owned(),
                ));
            }
            if !options.fast_draft_sampling {
                return Err(ExecutorError::Manifest(
                    "--mtp-single-graph requires --fast-draft-sampling".to_owned(),
                ));
            }
            if options.draft_head != DraftHead::W8a16 || options.draft_vocab.is_none() {
                return Err(ExecutorError::Manifest(
                    "--mtp-single-graph requires --draft-head w8a16 and --draft-vocab".to_owned(),
                ));
            }
            if options.host_tensors.is_none() {
                return Err(ExecutorError::Manifest(
                    "--mtp-single-graph requires host tensors (embed_tokens.weight and mtp.pre_fc_norm_embedding.weight)"
                        .to_owned(),
                ));
            }
        }
        let mtp_fc_plan: Vec<(String, usize, usize)> = if mtp_fc_w8a16 {
            ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"]
                .into_iter()
                .filter(|name| {
                    package
                        .tensor_metadata_with_host(name, options.host_tensors.as_deref())
                        .is_some()
                })
                .map(|name| (name.to_owned(), HIDDEN_SIZE, HIDDEN_SIZE))
                .collect()
        } else {
            Vec::new()
        };
        let int8_plan = int8_projection_plan(&layers, head, &options.int8_projections, |name| {
            !(options.mtp_head && name == "lm_head.weight")
                && package
                    .tensor_metadata_with_host(name, options.host_tensors.as_deref())
                    .is_some()
        });
        let hc_w8a16_plan = if options.qwen_hc_cuda.uses_w8a16() {
            int8_projection_plan(&layers, head, &[Int8ProjectionFamily::Hc], |name| {
                package
                    .tensor_metadata_with_host(name, options.host_tensors.as_deref())
                    .is_some()
            })
        } else {
            Vec::new()
        };
        let hc_w8a16_bytes = hc_w8a16_resident_bytes(&hc_w8a16_plan);
        let hc_cuda_scratch = if options.qwen_hc_cuda.is_enabled() {
            hc_cuda::HcCudaBackend::device_bytes_for_max_m(options.qwen_hc_cuda_max_m)
        } else {
            0
        };
        let defer_lm_head = options.int8_projections_replace
            && options.defer_replaced_lm_head_drop
            && int8_plan
                .iter()
                .any(|(name, _, _)| name == "lm_head.weight");
        let deferred_replaced_lm_head_bytes = defer_lm_head.then_some(VOCAB_SIZE * HIDDEN_SIZE * 2);
        let int8_needs_pad = int8_plan
            .iter()
            .any(|(_, n, _)| marlin_dense::padded_n(*n) != *n);
        let int8_padded_rows = if int8_needs_pad {
            if options.int8_projections_replace {
                flat
            } else {
                flat.min(marlin_dense::MAX_M as usize)
            }
        } else {
            0
        };
        let marlin_dir = options.marlin_kernels.clone().unwrap_or_else(|| {
            kernels_dir
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("marlin_moe")
        });
        let marlin_dual_global_scale = options.moe_backend.uses_marlin()
            && marlin::MarlinBackend::peek_dual_w13_global_scale(&marlin_dir);
        let marlin_repack = match options.moe_backend {
            MoeBackend::Marlin => {
                marlin::REPACK_PEAK_BYTES
                    + if marlin_dual_global_scale {
                        layers.len() * marlin::EXPERTS * 4
                    } else {
                        0
                    }
            }
            MoeBackend::MarlinHybrid => {
                layers.len() * marlin::hybrid_layer_extra_bytes(marlin_dual_global_scale)
            }
            MoeBackend::Triton => 0,
        };
        let marlin_scratch = marlin_sms
            .map(|sms| {
                marlin::MarlinBackend::device_bytes_for(
                    sms,
                    flat,
                    marlin_max_block,
                    options.qwen_moe_fused_swiglu,
                )
            })
            .unwrap_or(0);
        // Dense Marlin keeps a repacked copy of every GDN layer's qkvz
        // weight (and of the W8A16 draft head when its rows need no
        // padding) next to the Triton-layout originals.
        let marlin_dense_sms = if matches!(options.w8a16_backend, W8a16Backend::Marlin) {
            Some(ctx.multi_processor_count()?)
        } else {
            None
        };
        let marlin_dense_repack = if marlin_dense_sms.is_some() {
            let gdn_layers = layers.iter().filter(|&&layer| !is_qsa(layer)).count();
            let mut bytes = gdn_layers * marlin_dense::repacked_bytes(QKVZ_WIDTH, HIDDEN_SIZE);
            if options.mtp_head && options.draft_head == DraftHead::W8a16 {
                let rows = match &options.draft_vocab {
                    Some(vocab) => vocab.len(),
                    None => VOCAB_SIZE,
                };
                if rows == marlin_dense::padded_n(rows) {
                    bytes += marlin_dense::repacked_bytes(rows, HIDDEN_SIZE);
                }
            }
            bytes
        } else {
            0
        };
        let int8_projections_repack = if int8_plan.is_empty() {
            0
        } else if options.int8_projections_replace {
            // Peak during load occurs while all BF16 originals are uploaded and the largest
            // single tensor is quantized + repacked before its BF16 original is removed.
            int8_projection_replace_peak_overhead(&int8_plan, defer_lm_head)
        } else {
            int8_projection_resident_bytes(&int8_plan) + int8_projection_transient_bytes(&int8_plan)
        };
        let int8_replaced_bf16_immediate = if options.int8_projections_replace {
            int8_projection_replaced_bf16_bytes(&int8_plan)
                .saturating_sub(deferred_replaced_lm_head_bytes.unwrap_or(0))
        } else {
            0
        };
        let marlin_dense_dequant_elems =
            if options.marlin_dense_dequant_cublas && marlin_dense_sms.is_some() {
                let mut max_elems = 0usize;
                let gdn_layers = layers.iter().filter(|&&layer| !is_qsa(layer)).count();
                if gdn_layers > 0 {
                    let elems = marlin_dense::padded_n(QKVZ_WIDTH).saturating_mul(HIDDEN_SIZE);
                    if elems <= marlin_dense::DEQUANT_CUBLAS_MAX_ELEMS {
                        max_elems = max_elems.max(elems);
                    }
                }
                for (_, n, k) in &int8_plan {
                    let elems = marlin_dense::padded_n(*n).saturating_mul(*k);
                    if elems <= marlin_dense::DEQUANT_CUBLAS_MAX_ELEMS {
                        max_elems = max_elems.max(elems);
                    }
                }
                for (_, n, k) in &mtp_fc_plan {
                    let elems = marlin_dense::padded_n(*n).saturating_mul(*k);
                    if elems <= marlin_dense::DEQUANT_CUBLAS_MAX_ELEMS {
                        max_elems = max_elems.max(elems);
                    }
                }
                if options.mtp_head && options.draft_head == DraftHead::W8a16 {
                    let rows = match &options.draft_vocab {
                        Some(vocab) => vocab.len(),
                        None => VOCAB_SIZE,
                    };
                    if rows == marlin_dense::padded_n(rows) {
                        let elems = rows.saturating_mul(HIDDEN_SIZE);
                        if elems <= marlin_dense::DEQUANT_CUBLAS_MAX_ELEMS {
                            max_elems = max_elems.max(elems);
                        }
                    }
                }
                max_elems
            } else {
                0
            };
        let marlin_dense_dequant_alloc_elems = if shared_marlin_dequant
            .as_ref()
            .is_some_and(|shared| shared.buffer.len() >= marlin_dense_dequant_elems)
        {
            0
        } else {
            marlin_dense_dequant_elems
        };
        let marlin_dense_scratch = marlin_dense_sms
            .map(|sms| {
                marlin_dense::MarlinDenseBackend::device_bytes_with_p1(
                    sms,
                    options.marlin_dense_tiles,
                    options.marlin_dense_fast_decode,
                    mtp_fc_overlap,
                    options.marlin_dense_dequant_cublas,
                    marlin_dense_dequant_alloc_elems,
                )
            })
            .unwrap_or(0);
        let small_gemm_fused = fused_mlp_enabled(
            options.small_gemm,
            !matches!(options.gemm, GemmBackend::Triton),
            &options.gemm_triton_families,
            options.qwen_shared_mlp_overlap,
        );
        if small_gemm_fused
            && options
                .int8_projections
                .contains(&Int8ProjectionFamily::Shared)
        {
            return Err(ExecutorError::InvalidPackage(
                "--int8-projections shared conflicts with --small-gemm fused (shared gate_up_proj is concatenated into the fused MLP weight)"
                    .to_owned(),
            ));
        }
        let splitk_partials_elems =
            if !options.qwen_slim_scratch || !options.moe_backend.uses_marlin() {
                MOE_SPLITS * flat * 10 * HIDDEN_SIZE
            } else {
                // Under slim scratch + Marlin MoE, size `moe_splitk_partials` for every remaining
                // consumer: HC fused-exact norm partials (`flat * HC_STREAMS * 16`), SmallGemm::Triton
                // split-K partials, and `--gemm-triton-ops gdn` / Triton split-K GDN GEMV.
                let mut elems = 1usize;
                if matches!(options.moe_backend, MoeBackend::MarlinHybrid) {
                    // MarlinHybrid dispatches M=1 through Triton MoE, where a split-K build
                    // writes `MOE_SPLITS * 1 * 10 * HIDDEN_SIZE` (128,000) FP32 elements.
                    elems = elems.max(MOE_SPLITS * 10 * HIDDEN_SIZE);
                }
                if matches!(
                    options.hc_kernels,
                    HcKernels::FusedExact | HcKernels::FusedElementwise
                ) {
                    elems = elems.max(flat * HC_STREAMS * 16);
                }
                if options.small_gemm == SmallGemm::Triton {
                    elems = elems.max(MOE_SPLITS * MAX_FLAT_ROWS * 10 * HIDDEN_SIZE);
                }
                if matches!(options.gemm, GemmBackend::Triton)
                    || options.gemm_triton_families.contains(&GemmFamily::Gdn)
                {
                    elems = elems.max(32 * GEMV_MAX_M as usize * HIDDEN_SIZE);
                }
                elems
            };
        let head_vocab_rows = if options.mtp_head
            && options.draft_head == DraftHead::W8a16
            && let Some(vocab) = &options.draft_vocab
        {
            vocab.len()
        } else {
            VOCAB_SIZE
        };
        let scratch_cfg = ScratchConfig {
            layers: layers.len(),
            final_head: head,
            head_vocab_rows,
            diagnostics: options.dump_worst.is_some(),
            fused_gdn: has_gdn
                && matches!(
                    options.gdn_kernels,
                    GdnKernels::FusedExact
                        | GdnKernels::FusedBatch
                        | GdnKernels::CudaWarp
                        | GdnKernels::CudaHybrid
                        | GdnKernels::CudaChunk
                ),
            gdn_chunk_cuda: has_gdn && options.gdn_kernels == GdnKernels::CudaChunk,
            gdn_fused_norm: has_gdn && options.gdn_fused_norm,
            small_gemm_fused,
            flat,
            decode_slot_stride,
            max_decode_flat: slots * max_decode_tokens,
            slim: options.qwen_slim_scratch,
            splitk_partials_elems,
            prefill_last_logits_compact: options.qwen_prefill_last_logits
                && !options.head_margins
                && !options.head_topk_check,
            int8_padded_rows,
            peer_staging: options.pp_peer_double_buffer && options.pipeline_payload,
            peer_recv_staging: options.pp_prefill_async_dma
                && options.final_head
                && !options.mtp_head,
            mtp_embed_staging: options.pp_prefill_async_dma && options.mtp_head,
        };
        let tree_enabled = options.mtp_tree.enabled;
        if tree_enabled {
            options
                .mtp_tree
                .validate()
                .map_err(ExecutorError::Manifest)?;
        }
        let qsa_cache_bytes = if qsa_count == 0 {
            0
        } else if options.qwen_slim_scratch {
            qsa_count
                * QsaCaches::slot_bytes_with_tree(
                    slots,
                    max_context,
                    decode_slot_stride,
                    tree_enabled,
                )
                + if shared_qsa_step.is_some() {
                    0
                } else {
                    QsaCaches::step_scratch_bytes(max_context, flat)
                }
        } else {
            qsa_count
                * QsaCaches::device_bytes_with_tree(
                    slots,
                    max_context,
                    decode_slot_stride,
                    flat,
                    tree_enabled,
                )
        };
        let raw_weights_bytes = package
            .manifest()
            .tensors
            .iter()
            .filter(|descriptor| selected(&descriptor.name))
            .map(|descriptor| descriptor.byte_length as usize)
            .sum::<usize>()
            + package
                .manifest()
                .host_tensors
                .iter()
                .filter(|descriptor| uploaded_host_tensor(&descriptor.name))
                .map(|descriptor| descriptor.byte_length as usize)
                .sum::<usize>()
            + package
                .manifest()
                .device_tensors
                .iter()
                .filter(|descriptor| selected(&descriptor.name))
                .map(|descriptor| {
                    descriptor.zero_tail_bytes as usize
                        + descriptor
                            .ranges
                            .iter()
                            .map(|range| range.byte_length as usize)
                            .sum::<usize>()
                })
                .sum::<usize>()
            + marlin_repack
            + marlin_dense_repack
            + hc_w8a16_bytes
            + if options.shared_int8 {
                layers.len() * SHARED_INT8_LAYER_BYTES
            } else {
                0
            }
            + if scratch_cfg.small_gemm_fused {
                layers.len() * FUSED_MLP_LAYER_BYTES
            } else {
                0
            }
            + if options.mtp_head && options.draft_head == DraftHead::W8a16 {
                match &options.draft_vocab {
                    Some(vocab) => vocab.device_bytes(),
                    None => W8A16_LM_HEAD_BYTES,
                }
            } else {
                0
            }
            + if mtp_single_graph_enabled {
                MtpSingleGraphState::device_bytes(
                    options
                        .draft_vocab
                        .as_ref()
                        .expect("validated draft_vocab")
                        .len(),
                )
            } else {
                0
            };
        let repack_hc_up = options.qwen_hc_up_repacked || options.qwen_hc_cuda_v5;
        let hc_up_repack_transient = if repack_hc_up
            && hc_w8a16_plan
                .iter()
                .any(|(name, _, _)| name.ends_with("input_mix_weight_up.weight"))
        {
            hc_cuda::HC_CUDA_UP_REPACK_ELEMENTS
        } else {
            0
        };
        let mtp_fc_repack = if mtp_fc_plan.is_empty() {
            0
        } else {
            int8_projection_replace_peak_overhead(&mtp_fc_plan, false)
        };
        let mtp_fc_resident = int8_projection_resident_bytes(&mtp_fc_plan);
        let mtp_fc_replaced_bf16 = int8_projection_replaced_bf16_bytes(&mtp_fc_plan);
        let peak_weights_bytes =
            raw_weights_bytes + int8_projections_repack + hc_up_repack_transient + mtp_fc_repack;
        let resident_weights_bytes = if options.int8_projections_replace {
            (raw_weights_bytes + int8_projection_resident_bytes(&int8_plan) + mtp_fc_resident)
                .saturating_sub(int8_replaced_bf16_immediate + mtp_fc_replaced_bf16)
        } else {
            (raw_weights_bytes + int8_projection_resident_bytes(&int8_plan) + mtp_fc_resident)
                .saturating_sub(mtp_fc_replaced_bf16)
        };
        if options.qsa_cuda_select_split && !options.qsa_cuda_select {
            return Err(ExecutorError::Manifest(
                "--qsa-cuda-select-split requires --qsa-cuda-select".to_owned(),
            ));
        }
        if options.qsa_scores_cuda_decode && !options.qsa_scores_cuda {
            return Err(ExecutorError::Manifest(
                "--qsa-scores-cuda-decode requires --qsa-scores-cuda".to_owned(),
            ));
        }
        if options.qsa_scores_prefill_m32 && !options.qsa_scores_cuda {
            return Err(ExecutorError::Manifest(
                "--qsa-scores-prefill-m32 requires --qsa-scores-cuda".to_owned(),
            ));
        }
        if options.qsa_decode_splits_v2 && !options.qsa_decode_cuda {
            return Err(ExecutorError::Manifest(
                "--qsa-decode-splits-v2 requires --qsa-decode-cuda".to_owned(),
            ));
        }
        if options.mtp_reuse_qsa_selection && !options.mtp_single_graph {
            return Err(ExecutorError::Manifest(
                "--mtp-reuse-qsa-selection requires --mtp-single-graph".to_owned(),
            ));
        }
        let footprint = DeviceFootprint {
            weights: resident_weights_bytes,
            gdn_state: (layers.len() - qsa_count)
                * StatePools::device_bytes(
                    slots,
                    decode_slot_stride,
                    recurrent_slot_stride,
                    recurrent_extra_shared,
                    gdn_delta_replay,
                ),
            qsa_cache: qsa_cache_bytes,
            qsa_scratch: if qsa_count > 0 {
                QsaScratch::device_bytes(
                    max_context,
                    parallel_elements,
                    flat,
                    options.qwen_slim_scratch,
                    options.qsa_cuda_select,
                    options.qsa_cuda_select_split,
                )
            } else {
                0
            },
            ple_state: if ple_layers.is_empty() {
                0
            } else {
                PleState::device_bytes(slots, decode_slot_stride, flat)
            },
            step_scratch: Scratch::device_bytes(scratch_cfg)
                + marlin_scratch
                + marlin_dense_scratch
                + hc_cuda_scratch,
            layer_inputs: if options.layer_inputs {
                LayerInputs::device_bytes(layers.len(), flat)
            } else {
                0
            },
            cublas_workspace: if matches!(options.gemm, GemmBackend::Triton) {
                0
            } else if options.moe_zero_copy_overlap {
                2 * CUBLAS_WORKSPACE_BYTES
            } else {
                CUBLAS_WORKSPACE_BYTES
            },
            reserve: DEVICE_RESERVE_BYTES,
        };
        let slot_pool_bytes = (layers.len() - qsa_count)
            * StatePools::slot_bytes(
                slots,
                decode_slot_stride,
                recurrent_slot_stride,
                recurrent_extra_shared,
                gdn_delta_replay,
            )
            + qsa_count
                * QsaCaches::slot_bytes_with_tree(
                    slots,
                    max_context,
                    decode_slot_stride,
                    tree_enabled,
                )
            + if ple_layers.is_empty() {
                0
            } else {
                PleState::slot_bytes(slots, decode_slot_stride)
            };
        // Printed before anything allocates, so the cost of a slots/context choice is visible
        // even when the load then fails the memory check.
        eprintln!(
            "layers {}-{}: {slots} slots, context {max_context}: per-slot pools {slot_pool_bytes} bytes ({:.3} GiB)",
            layers[0],
            layers[layers.len() - 1],
            slot_pool_bytes as f64 / (1u64 << 30) as f64
        );
        let (free, total) = ctx.memory_info()?;
        let mut peak_footprint = footprint.clone();
        peak_footprint.weights = peak_weights_bytes;
        if peak_footprint.total() > free {
            return Err(ExecutorError::DeviceMemory {
                footprint: peak_footprint,
                free,
                total,
            });
        }
        let qsa_manifest = qsa_manifest.transpose()?;
        let stream = ctx.stream()?;
        let mut states: Vec<LayerPools<'ctx>> = Vec::with_capacity(layers.len());
        let mut first_qsa_index: Option<usize> = None;
        for &layer in &layers {
            if is_qsa(layer) {
                let shared = if options.qwen_slim_scratch {
                    shared_qsa_step
                        .as_ref()
                        .map(SharedQsaStepScratch::step_buffers)
                        .or_else(|| {
                            first_qsa_index
                                .and_then(|idx| states[idx].qsa().map(QsaCaches::step_buffers))
                        })
                } else {
                    None
                };
                let caches = QsaCaches::new(
                    ctx,
                    slots,
                    max_context,
                    decode_slot_stride,
                    flat,
                    tree_enabled,
                    shared,
                )?;
                if first_qsa_index.is_none() {
                    first_qsa_index = Some(states.len());
                }
                states.push(LayerPools::Qsa(caches));
            } else {
                states.push(LayerPools::Gdn(StatePools::new(
                    ctx,
                    slots,
                    decode_slot_stride,
                    recurrent_slot_stride,
                    recurrent_extra_shared,
                    gdn_delta_replay,
                )?));
            }
        }
        let qsa = if states.iter().any(|pool| pool.qsa().is_some()) {
            Some(QsaScratch::new(
                ctx,
                &stream,
                max_context,
                parallel_elements,
                flat,
                options.qwen_slim_scratch,
                options.qsa_cuda_select,
                options.qsa_cuda_select_split,
            )?)
        } else {
            None
        };
        let ple = match ple_layers.first() {
            Some(&position) => {
                let host = options.host_tensors.clone().ok_or_else(|| {
                    ExecutorError::Ple("the package has PLE but no host table was given".to_owned())
                })?;
                let host = PleHost::from_package(&package, host, layers[position])
                    .map_err(ExecutorError::Ple)?
                    .expect("the PLE layer has its embedding tensors");
                Some(PleState::new(
                    ctx,
                    slots,
                    decode_slot_stride,
                    position,
                    Arc::new(host),
                    flat,
                )?)
            }
            None => None,
        };
        let upload_started = Instant::now();
        let selected_tensors: Vec<_> = package
            .manifest()
            .tensors
            .iter()
            .filter(|descriptor| selected(&descriptor.name))
            .map(|descriptor| {
                (
                    descriptor.name.clone(),
                    descriptor.dtype,
                    descriptor.byte_length,
                )
            })
            .chain(
                package
                    .manifest()
                    .host_tensors
                    .iter()
                    .filter(|descriptor| uploaded_host_tensor(&descriptor.name))
                    .map(|descriptor| {
                        (
                            descriptor.name.clone(),
                            descriptor.dtype,
                            descriptor.byte_length,
                        )
                    }),
            )
            .chain(
                package
                    .manifest()
                    .device_tensors
                    .iter()
                    .filter(|descriptor| selected(&descriptor.name))
                    .map(|descriptor| {
                        (
                            descriptor.name.clone(),
                            descriptor.dtype,
                            descriptor.zero_tail_bytes
                                + descriptor
                                    .ranges
                                    .iter()
                                    .map(|range| range.byte_length)
                                    .sum::<u64>(),
                        )
                    }),
            )
            .collect();
        let (device_total, device_largest) = package
            .manifest()
            .device_tensors
            .iter()
            .filter(|descriptor| selected(&descriptor.name))
            .fold((0_u64, 0_u64), |(total, largest), descriptor| {
                let bytes = descriptor.zero_tail_bytes
                    + descriptor
                        .ranges
                        .iter()
                        .map(|range| range.byte_length)
                        .sum::<u64>();
                (total + bytes, largest.max(bytes))
            });
        let mut device_uploader =
            DeviceGroupUploader::new(ctx, device_total, device_largest, MAX_STAGED_BYTES)?;
        let mut tensors = HashMap::new();
        let upload_result: Result<(), ExecutorError> = (|| {
            let mut staged_bytes = 0usize;
            let mut pending_bytes = 0usize;
            let mut pending = Vec::new();
            for (name, dtype, byte_length) in selected_tensors {
                if let Some((descriptor, ranges)) = options
                    .host_tensors
                    .as_deref()
                    .and_then(|host| host.device(&name))
                {
                    if !pending.is_empty()
                        && pending_bytes + byte_length as usize > device_uploader.staging_capacity()
                    {
                        let (staged, hashed, uploaded) = device_uploader.enqueue_group(
                            ctx,
                            &stream,
                            std::mem::take(&mut pending),
                            &mut tensors,
                        )?;
                        timing.pinned_staging_seconds += staged.as_secs_f64();
                        timing.device_range_hash_seconds += hashed.as_secs_f64();
                        timing.h2d_upload_seconds += uploaded.as_secs_f64();
                        pending_bytes = 0;
                    }
                    pending.push((descriptor.clone(), ranges));
                    pending_bytes += byte_length as usize;
                    continue;
                }
                let (_, _, _, bytes) = package
                    .tensor_with_host(&name, options.host_tensors.as_deref())
                    .ok_or_else(|| ExecutorError::MissingTensor(name.clone()))?;
                let (staged, uploaded) =
                    upload_tensor(ctx, &stream, &name, dtype, &bytes, &mut tensors)?;
                timing.pinned_staging_seconds += staged.as_secs_f64();
                timing.h2d_upload_seconds += uploaded.as_secs_f64();
                staged_bytes += byte_length as usize;
                if staged_bytes >= MAX_STAGED_BYTES {
                    let started = Instant::now();
                    stream.record_event()?.synchronize()?;
                    staged_bytes = 0;
                    timing.h2d_upload_seconds += started.elapsed().as_secs_f64();
                }
            }
            if !pending.is_empty() {
                let (staged, hashed, uploaded) =
                    device_uploader.enqueue_group(ctx, &stream, pending, &mut tensors)?;
                timing.pinned_staging_seconds += staged.as_secs_f64();
                timing.device_range_hash_seconds += hashed.as_secs_f64();
                timing.h2d_upload_seconds += uploaded.as_secs_f64();
            }
            let drain_wait = device_uploader.finish(&stream)?;
            timing.h2d_upload_seconds += drain_wait.as_secs_f64();
            Ok(())
        })();
        if let Err(error) = upload_result {
            device_uploader.abort(&stream);
            return Err(error);
        }
        drop(device_uploader);
        timing.weight_upload_seconds = upload_started.elapsed().as_secs_f64();
        if strict_shapes {
            for pool in states.iter().filter_map(LayerPools::gdn) {
                let (staged, uploaded) = pool.queue_zero_initialization(ctx, &stream)?;
                timing.pinned_staging_seconds += staged.as_secs_f64();
                timing.h2d_upload_seconds += uploaded.as_secs_f64();
            }
            if let Some(ple) = &ple {
                let mut host = ctx.allocate_pinned::<u16>(PLE_STATE_ELEMENTS)?;
                host.as_mut_slice()?.fill(0);
                stream.copy_from_host_async(&host, &ple.zero)?;
            }
        }
        let started = Instant::now();
        stream.record_event()?.synchronize()?;
        timing.h2d_upload_seconds += started.elapsed().as_secs_f64();

        let kernel_started = Instant::now();
        let manifest_path = kernels_dir.join("manifest.json");
        let manifest_text =
            std::fs::read_to_string(&manifest_path).map_err(|source| ExecutorError::Io {
                path: manifest_path.clone(),
                source,
            })?;
        let manifest = KernelManifest::parse(&manifest_text)?;
        let triton_dual_w13_global_scale = manifest.triton_gate_up_dual_w13_global_scale()?;
        let mut functions = HashMap::new();
        let mut kernels = HashMap::new();
        for spec in manifest.kernels {
            let expected = expected_arguments(&spec.name)
                .ok_or_else(|| ExecutorError::Manifest(format!("unknown kernel {}", spec.name)))?;
            let actual: Vec<_> = spec
                .arguments
                .iter()
                .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()))
                .collect();
            if actual != expected {
                return Err(ExecutorError::KernelArgumentMismatch(spec.name));
            }
            let builds = std::iter::once((spec.name.clone(), &spec)).chain(
                spec.variants
                    .iter()
                    .map(|variant| (format!("{}/{}", spec.name, variant.name), variant)),
            );
            for (label, build) in builds {
                check_constexprs(build)?;
                let path = kernels_dir.join(&build.cubin);
                let image = std::fs::read(&path).map_err(|source| ExecutorError::Io {
                    path: path.clone(),
                    source,
                })?;
                if sha256(&image).as_bytes() != &build.sha256 {
                    return Err(ExecutorError::KernelHashMismatch(label));
                }
                if !functions.contains_key(&build.cubin) {
                    let function = ctx.load_module(&image)?.get_function(&build.entry_symbol)?;
                    functions.insert(build.cubin.clone(), function);
                }
            }
            kernels.insert(spec.name.clone(), spec);
        }
        let ple_kernels: &[&str] = if ple.is_some() {
            &PLE_KERNEL_NAMES
        } else {
            &[]
        };
        let head_kernels: &[&str] = if head { &HEAD_KERNEL_NAMES } else { &[] };
        let fused_hc_kernels: &[&str] = match options.hc_kernels {
            HcKernels::FusedElementwise => &FUSED_HC_KERNEL_NAMES[..4],
            HcKernels::FusedExact => &FUSED_HC_KERNEL_NAMES[2..],
            HcKernels::Legacy => &[],
        };
        const CUDA_HYBRID_GDN_KERNEL_NAMES: [&str; 4] = [
            "gdn_conv_prepare",
            "gdn_conv_prefill",
            "gdn_conv_final_state",
            "gdn_chunk_prefill",
        ];
        let fused_gdn_kernels: &[&str] = match options.gdn_kernels {
            GdnKernels::FusedExact | GdnKernels::FusedBatch => &FUSED_GDN_KERNEL_NAMES,
            GdnKernels::ChunkPrefill => &CHUNK_GDN_KERNEL_NAMES,
            GdnKernels::CudaWarp | GdnKernels::CudaChunk => &CUDA_WARP_GDN_KERNEL_NAMES,
            GdnKernels::CudaHybrid => &CUDA_HYBRID_GDN_KERNEL_NAMES,
            GdnKernels::Legacy => &[],
        };
        let small_gemm_kernels: &[&str] = if options.small_gemm == SmallGemm::Triton {
            &SMALL_GEMM_KERNEL_NAMES
        } else {
            &[]
        };
        if KERNEL_NAMES
            .iter()
            .chain(ple_kernels)
            .chain(head_kernels)
            .chain(fused_hc_kernels)
            .chain(fused_gdn_kernels)
            .chain(small_gemm_kernels)
            .any(|name| !kernels.contains_key(*name))
        {
            return Err(ExecutorError::Manifest(
                "kernel set does not match the executor ABI".to_owned(),
            ));
        }
        if !kernels.contains_key("gdn_restore_conv") {
            return Err(ExecutorError::Manifest(
                "the kernel set has no gdn_restore_conv (commit restore); rebuild the layer-0 \
                 kernel set"
                    .to_owned(),
            ));
        }
        if extended_decode {
            if has_gdn && (!options.gdn_decode_fast || !options.gdn_kernels.uses_gdn_cuda()) {
                return Err(ExecutorError::Manifest(
                    "max_decode_tokens > 5 requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk \
                     and --gdn-decode-fast (legacy Triton GDN decode kernels support at most 5 tokens)"
                        .to_owned(),
                ));
            }
            if has_gdn {
                for name in K8_GDN_KERNEL_NAMES {
                    if !kernels.contains_key(name) {
                        return Err(ExecutorError::Manifest(format!(
                            "max_decode_tokens > 5 requires {name} in the layer-0 kernel set \
                             (rebuild with tools/build_kernels.py --set layer0)"
                        )));
                    }
                }
            }
            if ple.is_some() {
                for name in K8_PLE_KERNEL_NAMES {
                    if !kernels.contains_key(name) {
                        return Err(ExecutorError::Manifest(format!(
                            "max_decode_tokens > 5 requires {name} in the layer-0 kernel set \
                             (rebuild with tools/build_kernels.py --set layer0)"
                        )));
                    }
                }
            }
            if qsa_count > 0 {
                for name in K8_QSA_RING_KERNEL_NAMES {
                    if !kernels.contains_key(name) {
                        return Err(ExecutorError::Manifest(format!(
                            "max_decode_tokens > 5 with QSA layers requires {name} in the layer-0 \
                             kernel set (rebuild with tools/build_kernels.py --set layer0)"
                        )));
                    }
                }
            }
        }
        if options.final_head && !kernels.contains_key("lm_topk") {
            return Err(ExecutorError::Manifest(
                "the kernel set has no lm_topk (sampling candidates); rebuild the layer-0 kernel \
                 set"
                .to_owned(),
            ));
        }
        if options.mtp_head && !kernels.contains_key("mtp_hidden_norm") {
            return Err(ExecutorError::Manifest(
                "the kernel set has no mtp_hidden_norm (drafter hidden norm); rebuild the layer-0 \
                 kernel set"
                    .to_owned(),
            ));
        }
        if options.gdn_kernels == GdnKernels::FusedBatch
            && !kernels["gdn_recurrent_prepared"]
                .variants
                .iter()
                .any(|build| build.name == "batch")
        {
            return Err(ExecutorError::Manifest(
                "gdn_recurrent_prepared has no batch build; rebuild the layer-0 kernel set"
                    .to_owned(),
            ));
        }
        for name in ["nvfp4_gate_up", "nvfp4_down"] {
            let spec = &kernels[name];
            for variant in &spec.variants {
                if variant.name.starts_with("splitk") && !variant.name.ends_with("_fin") {
                    let finalize = format!("{}_fin", variant.name);
                    if !spec.variants.iter().any(|build| build.name == finalize) {
                        return Err(ExecutorError::Manifest(format!(
                            "{name} variant {} has no {finalize} build",
                            variant.name
                        )));
                    }
                }
            }
        }
        if let Some((directory, manifest, parallel)) = qsa_manifest {
            load_qsa_kernels(ctx, directory, &manifest, &mut functions, &mut kernels)?;
            if options.qsa_decode_fast {
                for required in qsa::DECODE_FAST_KERNEL_NAMES
                    .into_iter()
                    .chain([qsa::FULL80_ATTENTION])
                {
                    if !kernels.contains_key(required) {
                        return Err(ExecutorError::Manifest(format!(
                            "--qsa-decode-fast requires {required} in --qsa-kernels \
                             (build with tools/build_kernels.py --qsa-base ... --decode-fast)"
                        )));
                    }
                }
            }
            if std::env::var_os("SM80_QSA_FULL80_DIAGNOSTIC").is_some() {
                let scratch = qsa.as_ref().expect("QSA scratch");
                scratch
                    .report_full80_score
                    .set(kernels.contains_key(qsa::FULL80_SCORES));
                scratch
                    .report_full80_attention
                    .set(kernels.contains_key(qsa::FULL80_ATTENTION));
            }
            if parallel && std::env::var_os("SM80_QSA_PARALLEL_DIAGNOSTIC").is_some() {
                let role = if options.mtp_head {
                    "drafter"
                } else {
                    "target"
                };
                let scratch = qsa.as_ref().expect("QSA scratch");
                let enabled = !scratch.select_runs.is_empty();
                eprintln!(
                    "qsa-parallel: {role} layers {}-{} loaded, enabled={enabled}, context={max_context}, workspace_bytes={}, max_decode_rows={}",
                    layers[0],
                    layers[layers.len() - 1],
                    parallel_elements.iter().sum::<usize>() * size_of::<i64>(),
                    slots * decode_slot_stride,
                );
                scratch.report_parallel.set(enabled);
            }
        }
        let qsa_cuda = if options.qsa_cuda_select && qsa.is_some() {
            let directory = options.qsa_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("qsa_cuda")
            });
            let loaded = qsa_cuda::QsaCudaBackend::load(ctx, &directory)?;
            if options.mtp_tree_implicit_short_selection && !loaded.has_tree_short_selection() {
                return Err(ExecutorError::Manifest(format!(
                    "--mtp-tree-implicit-short-selection requires `{}` in qsa_cuda (rebuild qsa_cuda)",
                    qsa_cuda::TREE_SHORT_SELECTION_KERNEL
                )));
            }
            Some(loaded)
        } else {
            None
        };
        if !(options.qsa_prefill_fast || options.qsa_decode_cuda)
            && options.qsa_prefill_cuda_kernels.is_some()
        {
            return Err(ExecutorError::Manifest(
                "--qsa-prefill-cuda-kernels requires --qsa-prefill-fast or --qsa-decode-cuda"
                    .to_owned(),
            ));
        }
        if !options.qsa_decode_cuda && options.qsa_decode_cuda_splits.is_some() {
            return Err(ExecutorError::Manifest(
                "--qsa-decode-cuda-splits requires --qsa-decode-cuda".to_owned(),
            ));
        }
        if let Some(mode) = options.qsa_decode_cuda_splits {
            mode.validate()?;
        }
        let qsa_prefill_cuda = if (options.qsa_prefill_fast || options.qsa_decode_cuda)
            && qsa.is_some()
        {
            let directory = options.qsa_prefill_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("qsa_prefill_cuda")
            });
            let loaded = qsa_prefill_cuda::QsaPrefillCudaBackend::load(ctx, &directory)?;
            if options.qsa_merge_one_head_cta && !loaded.has_merge_one_head() {
                return Err(ExecutorError::Manifest(format!(
                    "--qsa-merge-one-head-cta requires `{}` in qsa_prefill_cuda (rebuild qsa_prefill_cuda)",
                    qsa_prefill_cuda::MERGE_ONE_HEAD_KERNEL
                )));
            }
            Some(loaded)
        } else {
            None
        };
        if !options.qsa_scores_cuda && options.qsa_scores_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--qsa-scores-cuda-kernels requires --qsa-scores-cuda".to_owned(),
            ));
        }
        let qsa_scores_cuda = if options.qsa_scores_cuda && qsa.is_some() {
            let directory = options.qsa_scores_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("qsa_scores_cuda")
            });
            Some(qsa_scores_cuda::QsaScoresCudaBackend::load(
                ctx, &directory,
            )?)
        } else {
            None
        };
        let w8a16_tuning = options
            .w8a16_tuning
            .as_deref()
            .map(|path| load_tuning(path, &kernels["w8a16_gemm"]))
            .transpose()?;
        let moe_tuning = options
            .moe_tuning
            .as_deref()
            .map(|path| load_moe_tuning(path, &kernels["nvfp4_gate_up"], &kernels["nvfp4_down"]))
            .transpose()?;
        if options.save_cublaslt_tuning.is_some() && !options.cublaslt_autotune_startup {
            return Err(ExecutorError::Manifest(
                "--save-cublaslt-tuning requires --cublaslt-autotune-startup".to_owned(),
            ));
        }
        if options.cublaslt_autotune_startup && matches!(options.gemm, GemmBackend::Triton) {
            return Err(ExecutorError::Manifest(
                "--cublaslt-autotune-startup requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            ));
        }
        if (options.cublaslt_tuning.is_some() || options.cublaslt_seed_tuning.is_some())
            && matches!(options.gemm, GemmBackend::Triton)
        {
            return Err(ExecutorError::Manifest(
                "--cublaslt-tuning requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            ));
        }
        let blas = match &options.gemm {
            GemmBackend::Triton => None,
            GemmBackend::Cublas { library } => Some(Blas::new(ctx, library.as_deref())?),
            #[cfg(test)]
            GemmBackend::MockCublas => Some(Blas::with_library(
                ctx,
                crate::cuda::cublaslt::mock::library(),
            )?),
        };
        let mut blas = blas
            .map(|blas| Ok::<_, CudaError>((blas, ctx.allocate(CUBLAS_WORKSPACE_BYTES)?)))
            .transpose()?;
        if options.moe_align == MoeAlign::Warp && !options.moe_backend.uses_marlin() {
            return Err(ExecutorError::Manifest(
                "--moe-align warp requires a Marlin MoE backend".to_owned(),
            ));
        }
        if !options.gdn_kernels.uses_gdn_cuda() && options.gdn_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--gdn-cuda-kernels requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            ));
        }
        if options.gdn_decode_fast && !options.gdn_kernels.uses_gdn_cuda() {
            return Err(ExecutorError::Manifest(
                "--gdn-decode-fast requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            ));
        }
        if options.gdn_fused_norm && !options.gdn_decode_fast {
            return Err(ExecutorError::Manifest(
                "--gdn-fused-norm requires --gdn-decode-fast".to_owned(),
            ));
        }
        if options.gdn_prefill_conv_fused && options.gdn_kernels != GdnKernels::CudaChunk {
            return Err(ExecutorError::Manifest(
                "--gdn-prefill-conv-fused requires --gdn-kernels cuda-chunk".to_owned(),
            ));
        }
        if options.gdn_prefill_norm_cuda && !options.gdn_kernels.uses_gdn_cuda() {
            return Err(ExecutorError::Manifest(
                "--gdn-prefill-norm-cuda requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            ));
        }
        if options.gdn_kernels != GdnKernels::CudaChunk && options.gdn_chunk_cuda_kernels.is_some()
        {
            return Err(ExecutorError::Manifest(
                "--gdn-chunk-cuda-kernels requires --gdn-kernels cuda-chunk".to_owned(),
            ));
        }
        let gdn_cuda = if has_gdn && options.gdn_kernels.uses_gdn_cuda() {
            let directory = options.gdn_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("gdn_cuda")
            });
            Some(gdn_cuda::GdnCudaBackend::load(
                ctx,
                &directory,
                options.gdn_decode_fast,
                options.gdn_prefill_norm_cuda,
                extended_decode,
            )?)
        } else {
            None
        };
        let gdn_chunk_cuda = if has_gdn && options.gdn_kernels == GdnKernels::CudaChunk {
            let directory = options.gdn_chunk_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("gdn_chunk_cuda")
            });
            let loaded = gdn_chunk_cuda::GdnChunkCudaBackend::load(
                ctx,
                &directory,
                options.gdn_prefill_conv_fused,
            )?;
            if options.gdn_prefill_chunk_v4 && !loaded.has_v4() {
                return Err(ExecutorError::Manifest(format!(
                    "--gdn-prefill-chunk-v4 requires `{}` and `{}` in gdn_chunk_cuda (rebuild gdn_chunk_cuda)",
                    gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V4_KERNEL,
                    gdn_chunk_cuda::STATE_SCAN_V4_KERNEL
                )));
            }
            Some(loaded)
        } else {
            None
        };
        if !options.marlin_moe_fast && options.marlin_moe_fast_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--marlin-moe-fast-kernels requires --marlin-moe-fast".to_owned(),
            ));
        }
        if !options.marlin_moe_fast && options.marlin_moe_fast_config.is_some() {
            return Err(ExecutorError::Manifest(
                "--marlin-moe-fast-config requires --marlin-moe-fast".to_owned(),
            ));
        }
        if options.marlin_moe_fast && !options.moe_backend.uses_marlin() {
            return Err(ExecutorError::Manifest(
                "--marlin-moe-fast requires --moe-backend marlin or marlin-hybrid".to_owned(),
            ));
        }
        if matches!(options.moe_backend, MoeBackend::Marlin) && options.moe_tuning.is_some() {
            return Err(ExecutorError::Tuning(
                "--moe-tuning applies only to the Triton and marlin-hybrid MoE backends".to_owned(),
            ));
        }
        let marlin_fast = if options.marlin_moe_fast {
            let directory = options.marlin_moe_fast_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("marlin_moe_fast")
            });
            let mut backend = marlin_fast::MarlinFastBackend::load(
                ctx,
                &directory,
                options.marlin_moe_fast_config.as_deref(),
            )?;
            if options.qwen_moe_block_size != QwenMoeBlockSize::M8
                && options
                    .marlin_moe_fast_config
                    .as_deref()
                    .is_some_and(|cfg| cfg != "auto")
            {
                return Err(ExecutorError::Manifest(
                    "--marlin-moe-fast-config cannot pin a single kernel when --qwen-moe-block-size switches block sizes (use auto or omit)"
                        .to_owned(),
                ));
            }
            if options.qwen_moe_fused_swiglu && !backend.has_qwen_fused_swiglu() {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-fused-swiglu requires interleaved repack and _swiglu GEMM kernels in marlin_moe_fast; rebuild marlin_moe_fast"
                        .to_owned(),
                ));
            }
            if options.qwen_moe_m32_n256 {
                if matches!(
                    options.qwen_moe_block_size,
                    QwenMoeBlockSize::M32 | QwenMoeBlockSize::Auto | QwenMoeBlockSize::Auto64
                ) && !backend.has_m32_n256_kernels(options.qwen_moe_fused_swiglu)
                {
                    return Err(ExecutorError::Manifest(
                        "--qwen-moe-m32-n256 requires m32_n256 kernels in marlin_moe_fast"
                            .to_owned(),
                    ));
                }
                if matches!(
                    options.qwen_moe_block_size,
                    QwenMoeBlockSize::M64 | QwenMoeBlockSize::Auto64
                ) && !backend.has_m64_n256_kernels(options.qwen_moe_fused_swiglu)
                {
                    return Err(ExecutorError::Manifest(
                        "--qwen-moe-m32-n256 with --qwen-moe-block-size 64/auto64 requires m64_n256 kernels in marlin_moe_fast"
                            .to_owned(),
                    ));
                }
                backend.prefer_m32_n256 = true;
            }
            if options.qwen_moe_m8_grid4 {
                backend.m8_grid4 = true;
            }
            if options.qwen_moe_m32_grid3 {
                backend.m32_grid3 = true;
            }
            if options.qwen_moe_m8_dp {
                if !backend.has_m8_dp_kernels() {
                    return Err(ExecutorError::Manifest(
                        "--qwen-moe-m8-dp requires m8 zero-lock DP kernels in marlin_moe_fast; rebuild marlin_moe_fast"
                            .to_owned(),
                    ));
                }
                backend.m8_dp = true;
            }
            if options.qwen_moe_w2_dp {
                if !backend.has_m8_dp_kernels() {
                    return Err(ExecutorError::Manifest(
                        "--qwen-moe-w2-dp requires m8 zero-lock DP kernels in marlin_moe_fast; rebuild marlin_moe_fast"
                            .to_owned(),
                    ));
                }
                backend.w2_dp = true;
                backend.w2_dp_batch = options.qwen_moe_w2_dp_batch;
            }
            if options.qwen_moe_dp_v2 {
                if !backend.has_dp_v2() {
                    return Err(ExecutorError::Manifest(format!(
                        "--qwen-moe-dp-v2 requires `{}` in marlin_moe_fast (rebuild marlin_moe_fast)",
                        marlin_fast::M8_DP_V2_KERNEL_NAME
                    )));
                }
                backend.dp_v2 = true;
            }
            if matches!(
                options.qwen_moe_block_size,
                QwenMoeBlockSize::M16 | QwenMoeBlockSize::Auto | QwenMoeBlockSize::Auto64
            ) && !backend.has_m16_kernels()
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-block-size 16/auto/auto64 requires m16 kernels in marlin_moe_fast"
                        .to_owned(),
                ));
            }
            if matches!(
                options.qwen_moe_block_size,
                QwenMoeBlockSize::M32 | QwenMoeBlockSize::Auto | QwenMoeBlockSize::Auto64
            ) && !backend.has_m32_kernels()
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-block-size 32/auto/auto64 requires m32 kernels in marlin_moe_fast"
                        .to_owned(),
                ));
            }
            if matches!(
                options.qwen_moe_block_size,
                QwenMoeBlockSize::M64 | QwenMoeBlockSize::Auto64
            ) && !backend.has_m64_kernels()
            {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-block-size 64/auto64 requires m64 kernels in marlin_moe_fast"
                        .to_owned(),
                ));
            }
            Some(backend)
        } else {
            None
        };
        if matches!(
            options.moe_backend,
            MoeBackend::Triton | MoeBackend::MarlinHybrid
        ) && !triton_dual_w13_global_scale
        {
            for &layer in &layers {
                let name = format!("layers.{layer}.mlp.experts.w13_weight_scale_2");
                let (_, shape, _, bytes) = package
                    .tensor_with_host(&name, options.host_tensors.as_deref())
                    .ok_or_else(|| ExecutorError::MissingTensor(name.clone()))?;
                if has_unequal_w13_global_scales(shape, &bytes) {
                    return Err(ExecutorError::Manifest(format!(
                        "layer {layer} has unequal gate/up w13_weight_scale_2 values, which \
                         requires a dual-scale layer0 Triton kernel pack \
                         (dual_w13_global_scale=1 on nvfp4_gate_up); rebuild the layer0 Triton \
                         kernel pack with tools/build_kernels.py --set layer0"
                    )));
                }
            }
        }
        let marlin = if options.moe_backend.uses_marlin() {
            let directory = options.marlin_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("marlin_moe")
            });
            let backend = marlin::MarlinBackend::load(
                ctx,
                &stream,
                &directory,
                options.moe_align,
                flat,
                marlin_max_block,
                options.qwen_moe_fused_swiglu,
            )?;
            if let Some(fast) = &marlin_fast
                && fast.has_dual_w13_global_scale() != backend.has_dual_w13_global_scale()
            {
                return Err(ExecutorError::Manifest(format!(
                    "marlin_moe (dual_w13_global_scale={}) and marlin_moe_fast (dual_w13_global_scale={}) \
                     disagree on the NVFP4 global-scale layout; rebuild both packs together",
                    backend.has_dual_w13_global_scale(),
                    fast.has_dual_w13_global_scale(),
                )));
            }
            if !backend.has_dual_w13_global_scale() {
                for &layer in &layers {
                    let name = format!("layers.{layer}.mlp.experts.w13_weight_scale_2");
                    let (_, shape, _, bytes) = package
                        .tensor_with_host(&name, options.host_tensors.as_deref())
                        .ok_or_else(|| ExecutorError::MissingTensor(name.clone()))?;
                    if has_unequal_w13_global_scales(shape, &bytes) {
                        return Err(ExecutorError::Manifest(format!(
                            "layer {layer} has unequal gate/up w13_weight_scale_2 values, which \
                             requires a dual-scale marlin_moe kernel pack (dual_w13_global_scale=1); \
                             rebuild marlin_moe and marlin_moe_fast or re-export the package"
                        )));
                    }
                }
            }
            let keep_original = matches!(options.moe_backend, MoeBackend::MarlinHybrid);
            let interleaved_w13 = if options.qwen_moe_fused_swiglu {
                marlin_fast.as_ref()
            } else {
                None
            };
            for &layer in &layers {
                backend.preprocess_layer(
                    &stream,
                    &mut tensors,
                    layer,
                    keep_original,
                    interleaved_w13,
                )?;
            }
            Some(backend)
        } else {
            None
        };
        let marlin_dense = if matches!(options.w8a16_backend, W8a16Backend::Marlin) {
            let directory = options.marlin_dense_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("marlin_dense")
            });
            let backend = marlin_dense::MarlinDenseBackend::load_with_p1_options(
                ctx,
                &stream,
                &directory,
                options.marlin_dense_tiles,
                options.marlin_dense_fast_decode,
                options.marlin_dense_decode_config.as_deref(),
                options.marlin_dense_n32_decode,
                options.marlin_dense_sk4_decode,
                mtp_fc_overlap,
                options.marlin_dense_batch_decode,
                options.marlin_dense_dequant_cublas,
                marlin_dense_dequant_elems,
                shared_marlin_dequant.map(|shared| shared.buffer),
            )?;
            for &layer in &layers {
                if is_qsa(layer) {
                    continue;
                }
                let weight_name = format!("layers.{layer}.linear_attn.in_proj_qkvz.sm80_w8a16_q");
                if !tensors.contains_key(&weight_name) {
                    continue;
                }
                backend.repack_tensor(
                    &stream,
                    &mut tensors,
                    &weight_name,
                    &format!("layers.{layer}.linear_attn.in_proj_qkvz.sm80_w8a16_scale"),
                    QKVZ_WIDTH,
                    HIDDEN_SIZE,
                )?;
            }
            // Wave Q3b: quantize and repack selected BF16 dense projections onto Marlin W8A16.
            // Uses GPU quantizer (<3 ms, zero host round-trip) when the 20-entry marlin_dense
            // pack is loaded, falling back to CPU quantize_w8a16_rows on legacy 19-entry packs.
            for (name, n, k) in &int8_plan {
                let (q_name, scale_name) = w8a16_copy_names(name);
                if backend.has_quantize_bf16_rows() {
                    let weight_buf = match tensors.get(name) {
                        Some(TensorBuffer::Bf16(buf)) => buf.share(),
                        _ => return Err(ExecutorError::MissingTensor(name.clone())),
                    };
                    backend.quantize_and_repack_bf16_tensor(
                        &stream,
                        &mut tensors,
                        &weight_buf,
                        &q_name,
                        &scale_name,
                        *n,
                        *k,
                    )?;
                } else {
                    quantize_bf16_tensor(
                        ctx,
                        &stream,
                        &mut tensors,
                        name,
                        &q_name,
                        &scale_name,
                        *n,
                        *k,
                    )?;
                    backend.repack_tensor(&stream, &mut tensors, &q_name, &scale_name, *n, *k)?;
                    tensors.remove(&q_name);
                    tensors.remove(&scale_name);
                }
                if options.int8_projections_replace && !(defer_lm_head && name == "lm_head.weight")
                {
                    tensors.remove(name);
                }
            }
            // Wave Q24 (`--mtp-fc-w8a16`): quantize and repack `mtp.fc_embedding.weight`
            // and `mtp.fc_hidden.weight` to Marlin dense W8A16 and drop their BF16 originals.
            for (name, n, k) in &mtp_fc_plan {
                let (q_name, scale_name) = w8a16_copy_names(name);
                if backend.has_quantize_bf16_rows() {
                    let weight_buf = match tensors.get(name) {
                        Some(TensorBuffer::Bf16(buf)) => buf.share(),
                        _ => return Err(ExecutorError::MissingTensor(name.clone())),
                    };
                    backend.quantize_and_repack_bf16_tensor(
                        &stream,
                        &mut tensors,
                        &weight_buf,
                        &q_name,
                        &scale_name,
                        *n,
                        *k,
                    )?;
                } else {
                    quantize_bf16_tensor(
                        ctx,
                        &stream,
                        &mut tensors,
                        name,
                        &q_name,
                        &scale_name,
                        *n,
                        *k,
                    )?;
                    backend.repack_tensor(&stream, &mut tensors, &q_name, &scale_name, *n, *k)?;
                    tensors.remove(&q_name);
                    tensors.remove(&scale_name);
                }
                tensors.remove(name);
            }
            Some(backend)
        } else {
            None
        };
        let skinny_gemm = if options.qwen_skinny_bf16.is_enabled() {
            let directory = options.qwen_skinny_bf16_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("inkling_ops_cuda")
            });
            Some(skinny_gemm::SkinnyGemmBackend::load(
                ctx,
                &directory,
                options.qwen_skinny_bf16,
            )?)
        } else {
            None
        };
        let small_gemm_cuda = if options.qwen_fused_mlp_tc {
            let directory = options.small_gemm_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("small_gemm_cuda")
            });
            Some(small_gemm_cuda::SmallGemmCudaBackend::load(
                ctx, &directory,
            )?)
        } else {
            None
        };
        let hc_cuda = if options.qwen_hc_cuda.is_enabled() {
            let directory = options.qwen_hc_cuda_kernels.clone().unwrap_or_else(|| {
                kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("hc_cuda")
            });
            let loaded = hc_cuda::HcCudaBackend::load(
                ctx,
                &stream,
                &directory,
                options.qwen_hc_cuda,
                repack_hc_up,
                options.qwen_hc_cuda_v5,
                options.qwen_hc_gated_mix_cuda,
                options.qwen_hc_cuda_max_m,
            )?;
            if options.qwen_hc_up_bf16_fused_large_m && !loaded.has_up_bf16_large_m() {
                return Err(ExecutorError::Manifest(format!(
                    "--qwen-hc-up-bf16-fused-large-m requires `{}` in hc_cuda (rebuild hc_cuda)",
                    hc_cuda::UP_GATED_MIX_BF16_LARGE_M_KERNEL
                )));
            }
            Some(loaded)
        } else {
            None
        };
        if options.qwen_hc_cuda.uses_w8a16() {
            let gpu_quantizer = marlin_dense
                .as_ref()
                .filter(|backend| backend.has_quantize_bf16_rows());
            let mut up_repack_scratch = if repack_hc_up
                && hc_w8a16_plan
                    .iter()
                    .any(|(name, _, _)| name.ends_with("input_mix_weight_up.weight"))
            {
                Some(ctx.allocate::<i8>(hc_cuda::HC_CUDA_UP_REPACK_ELEMENTS)?)
            } else {
                None
            };
            let mut needs_sync = false;
            for (name, n, k) in &hc_w8a16_plan {
                let (q_name, scale_name) = hc_w8a16_copy_names(name);
                let weight_buf = match tensors.get(name) {
                    Some(TensorBuffer::Bf16(buf)) => buf.share(),
                    _ => return Err(ExecutorError::MissingTensor(name.clone())),
                };
                if let Some(backend) = gpu_quantizer
                    && weight_buf.len() == n * k
                {
                    let (quantized, scales) =
                        backend.quantize_bf16_rows_to_i8(&stream, &weight_buf, *n, *k)?;
                    tensors.insert(q_name.clone(), TensorBuffer::I8(quantized));
                    tensors.insert(scale_name, TensorBuffer::F32(scales));
                    needs_sync = true;
                } else {
                    quantize_bf16_tensor(
                        ctx,
                        &stream,
                        &mut tensors,
                        name,
                        &q_name,
                        &scale_name,
                        *n,
                        *k,
                    )?;
                }
                if repack_hc_up && name.ends_with("input_mix_weight_up.weight") {
                    let hc = hc_cuda
                        .as_ref()
                        .expect("hc_cuda backend is loaded when qwen_hc_cuda is W8a16");
                    let Some(TensorBuffer::I8(raw_q)) = tensors.remove(&q_name) else {
                        return Err(ExecutorError::MissingTensor(q_name));
                    };
                    let scratch = up_repack_scratch
                        .take()
                        .expect("repack scratch allocated when hc_up tensors exist");
                    hc.launch_up_repack_w8a16(&stream, &raw_q, &scratch)?;
                    // Swap the repacked scratch into `tensors` and recycle `raw_q` as the
                    // next tensor's scratch (FIFO stream ordering guarantees `raw_q` finishes
                    // reading before the next repack writes to it). Dropping `up_repack_scratch`
                    // after `stream.synchronize()` leaves 0 B extra steady-state VRAM.
                    tensors.insert(q_name, TensorBuffer::I8(scratch));
                    up_repack_scratch = Some(raw_q);
                    needs_sync = true;
                } else if options.qwen_hc_cuda_v5
                    && (name.ends_with("input_mix_weight_down_block_inject.weight")
                        || name == "hyper_connection_mixer.input_mix_weight_down.weight")
                {
                    let hc = hc_cuda
                        .as_ref()
                        .expect("hc_cuda backend is loaded when qwen_hc_cuda is W8a16");
                    let Some(TensorBuffer::I8(down_q)) = tensors.get(&q_name) else {
                        return Err(ExecutorError::MissingTensor(q_name));
                    };
                    // True in-place warp-bijection repack: 0 B transient and 0 B steady-state VRAM.
                    hc.launch_repack_down_w8a16(&stream, down_q, *n as u32, *k as u32)?;
                    needs_sync = true;
                }
            }
            if needs_sync {
                stream.synchronize()?;
            }
            drop(up_repack_scratch);
        }
        if options.shared_int8 {
            for variant in [W8A16_GEMV_VARIANT, W8A16_GEMV_SILU_VARIANT] {
                if !kernels["w8a16_gemm"]
                    .variants
                    .iter()
                    .any(|build| build.name == variant)
                {
                    return Err(ExecutorError::Manifest(format!(
                        "--shared-int8 needs the w8a16_gemm/{variant} build"
                    )));
                }
            }
            for &layer in &layers {
                quantize_shared_expert(ctx, &stream, &mut tensors, layer)?;
            }
        }
        if options.small_gemm == SmallGemm::Triton {
            check_small_gemm_builds(&kernels)?;
        }
        // Build the fused weights only when a step can take the fused
        // route (`fused_mlp_enabled`); otherwise steps keep the three
        // per-family GEMMs and nothing is charged or built.
        if fused_mlp_enabled(
            options.small_gemm,
            !matches!(options.gemm, GemmBackend::Triton),
            &options.gemm_triton_families,
            options.qwen_shared_mlp_overlap,
        ) {
            for &layer in &layers {
                concat_fused_mlp_weight(ctx, &stream, &mut tensors, layer)?;
            }
        }
        let need_fast_align = options.moe_backend.uses_marlin()
            && (flat > 256
                || marlin_max_block > 8
                || options.qwen_fast_moe_align
                || options.qwen_fast_moe_align_decode);
        let allow_router_cuda = options.moe_zero_copy_overlap
            || (flat > MAX_STEP_TOKENS && options.moe_backend.uses_marlin())
            || need_fast_align;
        if !allow_router_cuda && options.router_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--router-cuda-kernels requires --moe-zero-copy-overlap or large/fast Marlin MoE alignment"
                    .to_owned(),
            ));
        }
        let need_router_cuda_for_align = need_fast_align
            || (flat > MAX_STEP_TOKENS
                && marlin
                    .as_ref()
                    .is_some_and(|backend| !backend.has_align_chunk256()));
        let router_cuda = if options.moe_zero_copy_overlap || need_router_cuda_for_align {
            if let Some(directory) = &options.router_cuda_kernels {
                Some(router_cuda::RouterCudaBackend::load(ctx, directory)?)
            } else {
                let sibling = kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("router_cuda");
                if sibling.exists() {
                    Some(router_cuda::RouterCudaBackend::load(ctx, &sibling)?)
                } else {
                    None
                }
            }
        } else {
            None
        };
        if need_fast_align {
            let has_fast = router_cuda
                .as_ref()
                .is_some_and(|rc| router_cuda_supports_fast_align(rc, marlin_max_block, flat));
            if !has_fast {
                let required_pack = if flat > 2048 {
                    "11-kernel router_cuda pack (MAX_TOKENS=4096)"
                } else if marlin_max_block >= 64 || flat > 1024 {
                    "11-kernel router_cuda pack (align64 / MAX_TOKENS=2048)"
                } else {
                    "9-kernel router_cuda pack"
                };
                return Err(ExecutorError::Manifest(format!(
                    "max_step_tokens={flat} / qwen_moe_block_size={:?} / qwen_fast_moe_align={} \
                     with Marlin MoE requires the {required_pack} (rebuild router_cuda)",
                    options.qwen_moe_block_size, options.qwen_fast_moe_align
                )));
            }
        } else if flat > MAX_STEP_TOKENS && options.moe_backend.uses_marlin() {
            let has_chunk256 = marlin
                .as_ref()
                .is_some_and(marlin::MarlinBackend::has_align_chunk256)
                || router_cuda
                    .as_ref()
                    .is_some_and(router_cuda::RouterCudaBackend::has_marlin_align_chunk256);
            if !has_chunk256 {
                return Err(ExecutorError::Manifest(format!(
                    "max_step_tokens={flat} (> {MAX_STEP_TOKENS}) with Marlin MoE requires `{}` \
                     in either the marlin_moe or router_cuda kernel set (rebuild router_cuda or marlin_moe)",
                    marlin::ALIGN_CHUNK256_KERNEL
                )));
            }
        }
        if options.qwen_fused_router_align
            && !router_cuda
                .as_ref()
                .is_some_and(router_cuda::RouterCudaBackend::has_fused_router_align8)
        {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-fused-router-align requires `{}` in router_cuda (rebuild router_cuda)",
                router_cuda::FUSED_ROUTER_ALIGN8_KERNEL
            )));
        }
        if options.qwen_router_align_v2
            && !router_cuda
                .as_ref()
                .is_some_and(router_cuda::RouterCudaBackend::has_fused_router_align8_m8_v2)
        {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-router-align-v2 requires `{}` in router_cuda (rebuild router_cuda)",
                router_cuda::FUSED_ROUTER_ALIGN8_M8_V2_KERNEL
            )));
        }
        if options.qwen_moe_reduce_v2_all_m
            && !router_cuda
                .as_ref()
                .is_some_and(router_cuda::RouterCudaBackend::has_moe_reduce_shared_gate_v2)
        {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-moe-reduce-v2-all-m requires `{}` in router_cuda (rebuild router_cuda)",
                router_cuda::MOE_REDUCE_SHARED_GATE_V2_KERNEL
            )));
        }
        if options.qwen_moe_reduce_v3
            && !router_cuda
                .as_ref()
                .is_some_and(router_cuda::RouterCudaBackend::has_moe_reduce_shared_gate_v3)
        {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-moe-reduce-v3 requires `{}` in router_cuda (rebuild router_cuda)",
                router_cuda::MOE_REDUCE_SHARED_GATE_V3_KERNEL
            )));
        }
        if options.fast_gpu_embed_ple_upload
            && !router_cuda
                .as_ref()
                .is_some_and(router_cuda::RouterCudaBackend::has_embed_broadcast_ple_fp8_lut)
        {
            return Err(ExecutorError::Manifest(format!(
                "--fast-gpu-embed-ple-upload requires `{}` in router_cuda (rebuild router_cuda)",
                router_cuda::EMBED_BROADCAST_PLE_FP8_LUT_KERNEL
            )));
        }
        let mut ple = ple;
        if options.fast_gpu_embed_ple_upload
            && let Some(ple_state) = &mut ple
        {
            let mut lut_host = ctx.allocate_pinned::<u16>(256)?;
            lut_host
                .as_mut_slice()?
                .copy_from_slice(ple_state.host.bf16_lut());
            let lut_dev = ctx.allocate::<u16>(256)?;
            stream.copy_from_host_async(&lut_host, &lut_dev)?;
            stream.synchronize()?;
            ple_state.fp8_lut_dev = Some(lut_dev);
        }
        let (moe_aux, moe_aux_blas_workspace) = if options.moe_zero_copy_overlap
            || options.qsa_prep_overlap
            || options.qsa_prep_overlap_prefill
        {
            let aux_stream = ctx.stream()?;
            let fork_event = ctx.sync_event()?;
            let join_event = ctx.sync_event()?;
            let blas_workspace = if options.moe_zero_copy_overlap && blas.is_some() {
                Some(ctx.allocate(CUBLAS_WORKSPACE_BYTES)?)
            } else {
                None
            };
            (
                Some(MoeAuxStream {
                    stream: aux_stream,
                    fork_event,
                    join_event,
                }),
                blas_workspace,
            )
        } else {
            (None, None)
        };
        if !options.fast_draft_sampling && options.topk_cuda_kernels.is_some() {
            return Err(ExecutorError::Manifest(
                "--topk-cuda-kernels requires --fast-draft-sampling".to_owned(),
            ));
        }
        if options.fast_argmax_cuda && !options.fast_draft_sampling {
            return Err(ExecutorError::Manifest(
                "--fast-argmax-cuda requires --fast-draft-sampling".to_owned(),
            ));
        }
        if options.fast_presence_topk20 && !options.fast_draft_sampling {
            return Err(ExecutorError::Manifest(
                "--fast-presence-topk20 requires --fast-draft-sampling".to_owned(),
            ));
        }
        if options.fast_batch_topk && !options.fast_draft_sampling {
            return Err(ExecutorError::Manifest(
                "--fast-batch-topk requires --fast-draft-sampling".to_owned(),
            ));
        }
        if options.mtp_batch_fast && !options.fast_draft_sampling {
            return Err(ExecutorError::Manifest(
                "--mtp-batch-fast requires --fast-draft-sampling".to_owned(),
            ));
        }
        if options.mtp_batch_fast && !options.mtp_single_graph {
            return Err(ExecutorError::Manifest(
                "--mtp-batch-fast requires --mtp-single-graph".to_owned(),
            ));
        }
        let topk_cuda = if options.fast_draft_sampling && head {
            if let Some(directory) = &options.topk_cuda_kernels {
                Some(topk_cuda::TopkCudaBackend::load(ctx, directory)?)
            } else {
                let sibling = kernels_dir
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("topk_cuda");
                if sibling.join("manifest.json").exists() {
                    Some(topk_cuda::TopkCudaBackend::load(ctx, &sibling)?)
                } else {
                    None
                }
            }
        } else {
            None
        };
        if options.fast_presence_topk20 && head && !options.mtp_head {
            if !topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_penalized_topk20)
            {
                return Err(ExecutorError::Manifest(format!(
                    "--fast-presence-topk20 requires `{}` and `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::SPLIT20_PENALIZED_KERNEL,
                    topk_cuda::MERGE20_PENALIZED_KERNEL,
                )));
            }
        }
        if options.fast_batch_topk && head && !options.mtp_head {
            if !topk_cuda
                .as_ref()
                .is_some_and(|topk| topk.has_argmax() && topk.has_penalized_batch_topk20())
            {
                return Err(ExecutorError::Manifest(format!(
                    "--fast-batch-topk requires `{}`, `{}`, `{}`, and `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::ARGMAX_SPLIT_KERNEL,
                    topk_cuda::ARGMAX_MERGE_KERNEL,
                    topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL,
                    topk_cuda::MERGE20_PENALIZED_KERNEL,
                )));
            }
        }
        if options.mtp_batch_fast && options.mtp_head {
            if !topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_gather_last_rows)
            {
                return Err(ExecutorError::Manifest(format!(
                    "--mtp-batch-fast requires `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::GATHER_LAST_ROWS_KERNEL,
                )));
            }
            if mtp_single_graph_enabled
                && !topk_cuda
                    .as_ref()
                    .is_some_and(topk_cuda::TopkCudaBackend::has_chain_link_batch)
            {
                return Err(ExecutorError::Manifest(format!(
                    "--mtp-batch-fast with --mtp-single-graph requires `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::CHAIN_LINK_BATCH_KERNEL,
                )));
            }
        }
        if options.fast_argmax_cuda && head {
            if !topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_argmax)
            {
                return Err(ExecutorError::Manifest(format!(
                    "--fast-argmax-cuda requires `{}` and `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::ARGMAX_SPLIT_KERNEL,
                    topk_cuda::ARGMAX_MERGE_KERNEL,
                )));
            }
            if mtp_single_graph_enabled
                && !topk_cuda
                    .as_ref()
                    .is_some_and(topk_cuda::TopkCudaBackend::has_chain_link_v4)
            {
                return Err(ExecutorError::Manifest(format!(
                    "--fast-argmax-cuda with --mtp-single-graph requires `{}` in topk_cuda (rebuild topk_cuda)",
                    topk_cuda::CHAIN_LINK_V4_KERNEL,
                )));
            }
        }
        let mtp_single_graph = if mtp_single_graph_enabled {
            if !topk_cuda.as_ref().is_some_and(|topk| {
                (options.fast_argmax_cuda && topk.has_chain_link_v4())
                    || topk.has_device_indirected_chain_link()
                    || topk.has_chain_link()
            }) {
                return Err(ExecutorError::Manifest(format!(
                    "--mtp-single-graph requires `{}` in the topk_cuda kernel pack (rebuild topk_cuda)",
                    topk_cuda::CHAIN_LINK_KERNEL
                )));
            }
            let host = options
                .host_tensors
                .clone()
                .expect("validated host_tensors for --mtp-single-graph");
            let vocab = options
                .draft_vocab
                .as_deref()
                .expect("validated draft_vocab for --mtp-single-graph");
            Some(MtpSingleGraphState::load(
                ctx,
                &stream,
                host,
                vocab,
                options.mtp_batch_fast,
            )?)
        } else {
            None
        };
        timing.kernel_load_seconds = kernel_started.elapsed().as_secs_f64();
        let tolerances = package.manifest().tolerances.iter().cloned().collect();
        let layers_len = layers.len();
        debug_assert_eq!(has_gdn, states.iter().any(|pool| pool.gdn().is_some()));
        let embed_ref = embedding
            .as_ref()
            .and_then(|host| host.tensor_ref(EMBEDDING));
        let ple_pool = if options.fast_ple_stage && (ple.is_some() || embed_ref.is_some()) {
            let ple_host = ple.as_ref().map(|state| Arc::clone(&state.host));
            let embed_host = embedding
                .as_ref()
                .zip(embed_ref)
                .map(|(host, tensor)| EmbedHostRef::new(Arc::clone(host), tensor, HIDDEN_SIZE * 2));
            Some(Arc::new(PleGatherPool::new(ple_host, embed_host)))
        } else {
            None
        };
        let mut scratch = Scratch::new(ctx, scratch_cfg)?;
        let mut staging = Staging::new(ctx, flat, decode_slot_stride)?;
        if options.fast_pipeline_stage {
            // Initialize constant `ones` and default all-zero `has_pending` once on device.
            staging.ones.as_mut_slice()?.fill(1);
            staging.has_pending.as_mut_slice()?.fill(0);
            stream.copy_from_host_async(&staging.ones, &scratch.ones)?;
            stream.copy_from_host_async(&staging.has_pending, &scratch.has_pending)?;
            stream.synchronize()?;
            scratch.device_has_pending = DeviceHasPending::AllZero;
        }
        let qkvz_bf16 = options
            .qkvz_bf16
            .unwrap_or_else(|| std::env::var_os("SM80_QKVZ_BF16").is_some());
        if let Some((blas_handle, blas_workspace)) = blas.as_mut() {
            if let Some(path) = options.cublaslt_tuning.as_deref() {
                let text = std::fs::read_to_string(path).map_err(|source| ExecutorError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                let table = CublasLtTuning::parse(&text).map_err(ExecutorError::Tuning)?;
                let report = blas_handle.load_tuning(&table, blas_workspace.byte_len())?;
                eprintln!(
                    "cublaslt tuning loaded from {}: {} loaded, {} skipped (metadata), {} skipped (algo_check)",
                    path.display(),
                    report.loaded,
                    report.skipped_metadata,
                    report.skipped_check
                );
            }
            if let Some(seed) = options.cublaslt_seed_tuning.as_ref() {
                let report = blas_handle.load_tuning(seed, blas_workspace.byte_len())?;
                if report.loaded > 0 || report.skipped_metadata > 0 || report.skipped_check > 0 {
                    eprintln!(
                        "cublaslt tuning seeded in-memory: {} loaded, {} skipped (metadata), {} skipped (algo_check)",
                        report.loaded, report.skipped_metadata, report.skipped_check
                    );
                }
            }
            if options.cublaslt_autotune_startup {
                let started = Instant::now();
                let fused_mlp = fused_mlp_enabled(
                    options.small_gemm,
                    true,
                    &options.gemm_triton_families,
                    options.qwen_shared_mlp_overlap,
                );
                let non_vocab_nk = startup_cublaslt_non_vocab_shapes(
                    !layers.is_empty(),
                    has_gdn,
                    qsa.is_some(),
                    ple.is_some(),
                    qkvz_bf16,
                    fused_mlp,
                    options.shared_int8,
                    head,
                    options.mtp_head,
                    &options.gemm_triton_families,
                );
                let mut startup_m: Vec<u32> = CUBLASLT_STARTUP_M.to_vec();
                if flat > MAX_STEP_TOKENS {
                    startup_m.push(flat as u32);
                }
                let mut non_vocab_todo: Vec<(u32, u32, u32)> = Vec::new();
                for &(n, k) in &non_vocab_nk {
                    for &m in &startup_m {
                        if startup_cublaslt_shape_active(
                            m,
                            n,
                            k,
                            options.small_gemm,
                            fused_mlp,
                            options.shared_int8,
                            options.mtp_head,
                        ) && !blas_handle.has_plan(m, n, k)
                        {
                            non_vocab_todo.push((m, n, k));
                        }
                    }
                }
                let mut tuned_count = 0usize;
                let mut speedup_sum = 0.0_f64;
                if !non_vocab_todo.is_empty() {
                    let max_x = non_vocab_todo
                        .iter()
                        .map(|&(m, _, k)| (m as usize) * (k as usize))
                        .max()
                        .unwrap_or(1);
                    let max_w = non_vocab_todo
                        .iter()
                        .map(|&(_, n, k)| (n as usize) * (k as usize))
                        .max()
                        .unwrap_or(1);
                    let max_y = non_vocab_todo
                        .iter()
                        .map(|&(m, n, _)| (m as usize) * (n as usize))
                        .max()
                        .unwrap_or(1);
                    let tmp_x = ctx.allocate::<u16>(max_x)?;
                    let tmp_w = ctx.allocate::<u16>(max_w)?;
                    let tmp_y = ctx.allocate::<u16>(max_y)?;
                    let tune_result = (|| -> Result<(), ExecutorError> {
                        for &(m, n, k) in &non_vocab_todo {
                            let record = blas_handle.autotune_shape(
                                &stream,
                                blas_workspace,
                                &tmp_x,
                                &tmp_w,
                                &tmp_y,
                                m,
                                n,
                                k,
                            )?;
                            tuned_count += 1;
                            speedup_sum += record.speedup;
                        }
                        Ok(())
                    })();
                    let sync = stream.synchronize();
                    drop((tmp_x, tmp_w, tmp_y));
                    tune_result?;
                    sync?;
                }
                if options.final_head
                    && !options
                        .gemm_triton_families
                        .contains(&GemmFamily::FinalHead)
                    && !(options.int8_projections_replace
                        && options
                            .int8_projections
                            .contains(&Int8ProjectionFamily::LmHead)
                        && options.draft_head != DraftHead::Bf16)
                    && let Some(TensorBuffer::Bf16(lm_head_weight)) = tensors.get("lm_head.weight")
                    && lm_head_weight.len() >= VOCAB_SIZE * HIDDEN_SIZE
                {
                    let mut attempted_vocab = false;
                    let vocab_result = (|| -> Result<(), ExecutorError> {
                        let (n, k) = (VOCAB_SIZE as u32, HIDDEN_SIZE as u32);
                        for &m in &CUBLASLT_STARTUP_LM_HEAD_M {
                            if blas_handle.has_plan(m, n, k) {
                                continue;
                            }
                            if scratch.head_sample.len() < (m as usize) * HIDDEN_SIZE
                                || scratch.head_logits.len() < (m as usize) * VOCAB_SIZE
                            {
                                continue;
                            }
                            attempted_vocab = true;
                            let record = blas_handle.autotune_shape(
                                &stream,
                                blas_workspace,
                                &scratch.head_sample,
                                lm_head_weight,
                                &scratch.head_logits,
                                m,
                                n,
                                k,
                            )?;
                            tuned_count += 1;
                            speedup_sum += record.speedup;
                        }
                        Ok(())
                    })();
                    let sync = if attempted_vocab {
                        Some(stream.synchronize())
                    } else {
                        None
                    };
                    vocab_result?;
                    if let Some(sync) = sync {
                        sync?;
                    }
                }
                let elapsed_ms = started.elapsed().as_millis();
                let mean_speedup = if tuned_count > 0 {
                    speedup_sum / (tuned_count as f64)
                } else {
                    1.0
                };
                eprintln!(
                    "cublaslt startup autotune: {tuned_count} shapes tuned in {elapsed_ms} ms, mean speedup {mean_speedup:.2}x"
                );
            }
            if let Some(save_path) = options.save_cublaslt_tuning.as_deref() {
                let table = blas_handle.export_tuning();
                table
                    .write_atomic(save_path)
                    .map_err(|source| ExecutorError::Io {
                        path: save_path.to_path_buf(),
                        source,
                    })?;
            }
        }
        let gdn_fused_norm_scratch = if has_gdn && options.gdn_fused_norm {
            let v_tiles = gdn_cuda
                .as_ref()
                .and_then(gdn_cuda::GdnCudaBackend::recurrent_k8_fused_norm_v_tiles)
                .ok_or_else(|| {
                    ExecutorError::Manifest(format!(
                        "--gdn-fused-norm requires `{}` in gdn_cuda (rebuild with tools/build_kernels.py --set gdn_cuda)",
                        gdn_cuda::RECURRENT_K8_FUSED_NORM_KERNEL
                    ))
                })?;
            Some(GdnFusedNormScratch::new(
                ctx,
                &stream,
                slots * max_decode_tokens,
                v_tiles,
            )?)
        } else {
            None
        };
        let gdn_delta_replay_scratch = if gdn_delta_replay {
            if !gdn_cuda
                .as_ref()
                .is_some_and(gdn_cuda::GdnCudaBackend::has_delta_replay)
            {
                return Err(ExecutorError::Manifest(
                    "--gdn-delta-replay requires delta-replay kernels in gdn_cuda \
                     (rebuild with tools/build_kernels.py --set gdn_cuda)"
                        .to_owned(),
                ));
            }
            Some(GdnDeltaReplayScratch::new(ctx)?)
        } else {
            None
        };
        let batch_commit = if options.fast_commit
            && gdn_cuda
                .as_ref()
                .is_some_and(gdn_cuda::GdnCudaBackend::has_batch_commit_restore)
        {
            Some(BatchCommitTables::upload(ctx, &stream, &states)?)
        } else {
            None
        };
        let (tree_scratch, tree_commit) = if tree_enabled {
            if decode_slot_stride != tree_spec::MAX_TREE_NODES {
                return Err(ExecutorError::Manifest(format!(
                    "--mtp-tree requires max_decode_tokens == {} (got {decode_slot_stride})",
                    tree_spec::MAX_TREE_NODES
                )));
            }
            if has_gdn
                && !gdn_cuda
                    .as_ref()
                    .is_some_and(gdn_cuda::GdnCudaBackend::has_tree)
            {
                return Err(ExecutorError::Manifest(
                    "--mtp-tree requires tree kernels in gdn_cuda \
                     (rebuild with tools/build_kernels.py --set gdn_cuda)"
                        .to_owned(),
                ));
            }
            if qsa.is_some()
                && !qsa_cuda
                    .as_ref()
                    .is_some_and(qsa_cuda::QsaCudaBackend::has_tree)
            {
                return Err(ExecutorError::Manifest(
                    "--mtp-tree requires --qsa-cuda-select with tree kernels in qsa_cuda \
                     (rebuild with tools/build_kernels.py --set qsa_cuda)"
                        .to_owned(),
                ));
            }
            (
                Some(TreeScratch::new(ctx)?),
                Some(TreeCommitTables::upload(ctx, &stream, &states)?),
            )
        } else {
            (None, None)
        };
        let peer_dma = if scratch_cfg.peer_recv_staging {
            Some(PeerAsyncDma {
                stream: ctx.stream()?,
                preloaded: RefCell::new(None),
            })
        } else {
            None
        };
        let mtp_embed_dma = if scratch_cfg.mtp_embed_staging {
            Some(MtpEmbedAsyncDma {
                stream: ctx.stream()?,
                pinned: RefCell::new(ctx.allocate_pinned(flat * HIDDEN_SIZE)?),
                tail_pinned: RefCell::new(ctx.allocate_pinned(MAX_REQUESTS * HIDDEN_SIZE)?),
                pending_event: RefCell::new(None),
            })
        } else {
            None
        };
        Ok((
            Self {
                context: ctx,
                stream,
                moe_aux,
                peer_dma,
                mtp_embed_dma,
                graphs: HashMap::new(),
                graph_nodes: HashMap::new(),
                eager_only: HashSet::new(),
                mtp_chain_graphs: HashMap::new(),
                mtp_chain_eager_only: HashSet::new(),
                dflash2_taps: None,
                graph_steps: BTreeMap::new(),
                cuda_graph: options.cuda_graph,
                hc_kernels: options.hc_kernels,
                gdn_kernels: options.gdn_kernels,
                gdn_decode_fast: options.gdn_decode_fast,
                gdn_fused_norm: options.gdn_fused_norm,
                gdn_prefill_conv_fused: options.gdn_prefill_conv_fused,
                gdn_prefill_norm_cuda: options.gdn_prefill_norm_cuda,
                gdn_fused_norm_scratch,
                gdn_delta_replay,
                gdn_delta_replay_scratch,
                fast_pipeline_stage: options.fast_pipeline_stage,
                fast_ple_stage: options.fast_ple_stage,
                fast_commit: options.fast_commit,
                batch_commit,
                mtp_tree: options.mtp_tree,
                tree_scratch,
                tree_commit,
                tree_streams_compact_event: if tree_enabled
                    && options.final_head
                    && !options.mtp_head
                {
                    Some(ctx.sync_event()?)
                } else {
                    None
                },
                tree_streams_compact_pending: Cell::new(false),
                active_tree_step: Cell::new(None),
                active_frontier_override: RefCell::new(None),
                ple_pool,
                has_gdn,
                qsa_decode_fast: options.qsa_decode_fast,
                qsa_prep_overlap: options.qsa_prep_overlap,
                qsa_prep_overlap_prefill: options.qsa_prep_overlap_prefill,
                qsa_cuda_select_split: options.qsa_cuda_select_split,
                qsa_prefill_fast: options.qsa_prefill_fast,
                qsa_decode_cuda: options.qsa_decode_cuda,
                qsa_decode_cuda_splits: options.qsa_decode_cuda_splits.unwrap_or_default(),
                qsa_decode_splits_v2: options.qsa_decode_splits_v2,
                qsa_coarse_graph_buckets: options.qsa_coarse_graph_buckets,
                qsa_scores_cuda_decode: options.qsa_scores_cuda_decode,
                qsa_scores_prefill_m32: options.qsa_scores_prefill_m32,
                mtp_reuse_qsa_selection: options.mtp_head && options.mtp_reuse_qsa_selection,
                mtp_prefill_cache_only: options.mtp_head && options.mtp_prefill_cache_only,
                gdn_cuda,
                gdn_chunk_cuda,
                qkvz_bf16,
                last_graph: RefCell::new(GraphStepInfo::default()),
                blas,
                moe_aux_blas_workspace,
                gemm_triton_families: options.gemm_triton_families.clone(),
                small_gemm: options.small_gemm,
                w8a16_tuning,
                moe_tuning,
                shared_int8: options.shared_int8,
                int8_projections: options.int8_projections.clone(),
                int8_projections_replace: options.int8_projections_replace,
                deferred_replaced_lm_head_bytes,
                skinny_gemm,
                small_gemm_cuda,
                hc_cuda,
                qwen_hc_cuda_max_m: options.qwen_hc_cuda_max_m,
                qwen_hc_up_repacked: options.qwen_hc_up_repacked,
                qwen_hc_cuda_v5: options.qwen_hc_cuda_v5,
                qwen_hc_gated_mix_cuda: options.qwen_hc_gated_mix_cuda,
                qwen_moe_block_size: options.qwen_moe_block_size,
                qwen_moe_fused_swiglu: options.qwen_moe_fused_swiglu,
                qwen_fast_moe_align: options.qwen_fast_moe_align,
                qwen_fast_moe_align_decode: options.qwen_fast_moe_align_decode,
                qwen_fused_router_align: options.qwen_fused_router_align,
                qwen_router_align_v2: options.qwen_router_align_v2,
                qwen_moe_reduce_v2_all_m: options.qwen_moe_reduce_v2_all_m,
                qwen_moe_reduce_v3: options.qwen_moe_reduce_v3,
                fast_gpu_embed_ple_upload: options.fast_gpu_embed_ple_upload,
                mtp_tree_implicit_short_selection: options.mtp_tree_implicit_short_selection,
                qsa_merge_one_head_cta: options.qsa_merge_one_head_cta,
                gdn_prefill_chunk_v4: options.gdn_prefill_chunk_v4,
                qwen_hc_up_bf16_fused_large_m: options.qwen_hc_up_bf16_fused_large_m,
                qwen_prefill_last_logits: options.qwen_prefill_last_logits,
                qwen_skip_prefill_final_hc: options.qwen_skip_prefill_final_hc,
                qwen_slim_scratch: options.qwen_slim_scratch,
                moe_zero_copy_overlap: options.moe_zero_copy_overlap,
                qwen_shared_mlp_overlap: options.qwen_shared_mlp_overlap,
                router_cuda,
                moe_align: options.moe_align,
                perf_routing_probe: false,
                perf_router_logits: Vec::new(),
                moe_backend: options.moe_backend,
                marlin,
                marlin_fast,
                w8a16_backend: options.w8a16_backend,
                marlin_dense,
                fast_draft_sampling: options.fast_draft_sampling,
                fast_argmax_cuda: options.fast_argmax_cuda,
                fast_presence_topk20: options.fast_presence_topk20,
                fast_batch_topk: options.fast_batch_topk,
                batch_topk_splits_override: options.batch_topk_splits_override,
                topk_cuda,
                mtp_fc_w8a16,
                mtp_fc_overlap,
                mtp_batch_fast: options.mtp_batch_fast,
                mtp_single_graph,
                tensors,
                functions,
                kernels,
                scratch,
                layers,
                states,
                ple,
                qsa,
                qsa_cuda,
                qsa_prefill_cuda,
                qsa_scores_cuda,
                embedding,
                embed_ref,
                layer_inputs: if options.layer_inputs {
                    Some(LayerInputs::new(ctx, layers_len, flat)?)
                } else {
                    None
                },
                footprint,
                max_flat_rows: flat,
                max_decode_tokens,
                decode_slot_stride,
                recurrent_slot_stride,
                c1_shared_recurrent_base,
                staging,
                generation_payload: if options.pipeline_payload {
                    Some(ctx.allocate_pinned(flat * HC_WIDTH)?)
                } else {
                    None
                },
                generation_argmax: if head {
                    Some(ctx.allocate_pinned(flat)?)
                } else {
                    None
                },
                generation_multi: if head && (options.head_multi || options.mtp_head) {
                    Some(ctx.allocate_pinned(flat * HC_WIDTH)?)
                } else {
                    None
                },
                generation_logits: if head && options.head_margins {
                    Some(ctx.allocate_pinned(flat * VOCAB_SIZE)?)
                } else {
                    None
                },
                topk: None,
                presence_topk: None,
                batch_presence_topk: None,
                topk_check_logits: if options.head_topk_check {
                    Some(ctx.allocate_pinned(VOCAB_SIZE)?)
                } else {
                    None
                },
                samplers: vec![None; slots].into_boxed_slice(),
                draft_confidence: false,
                slots: (0..slots)
                    .map(|_| Slot::free(flat))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                slot_pool_bytes,
                #[cfg(test)]
                prefetch_calls: RefCell::new(Vec::new()),
                generations: [1; MAX_REQUESTS],
                tolerances,
                initialize_states: strict_shapes,
                kernel_timing: options.kernel_timing,
                final_head: options.final_head,
                mtp_head: options.mtp_head,
                draft_head: options.draft_head,
                draft_vocab: options.draft_vocab.clone(),
                head_multi: options.head_multi,
                pipeline_payload: options.pipeline_payload,
                dump_worst: options.dump_worst.clone(),
                dump_worst_top: options.dump_worst_top,
                record_kernel_timing: Cell::new(false),
                mtp_step: Cell::new(false),
                mtp_device_embed: Cell::new(false),
                active_device_input_slot: Cell::new(0),
                head_topk: Cell::new(false),
                head_topk_fast20: Cell::new(false),
                head_topk_presence20: Cell::new(false),
                last_step_presence_applied: Cell::new(false),
                head_topk_batch_presence20: Cell::new(false),
                head_last_row_only: Cell::new(false),
                step_kind: Cell::new(StepKind::Reference),
                skip_prefill_lm_head: Cell::new(false),
                qsa_skip_ring_write: Cell::new(false),
                prefill_last_rows: RefCell::new(PrefillLastRows::default()),
                timed_kernels: RefCell::new(Vec::new()),
                timing_stamp: Cell::new(TimingStamp::default()),
                stage_timing: StageTiming::default(),
            },
            timing,
        ))
    }

    /// Executed layer indices, in order.
    pub fn layers(&self) -> &[u32] {
        &self.layers
    }

    /// Per executed layer, in range order: whether it is a QSA layer.
    pub fn layer_kinds(&self) -> impl Iterator<Item = bool> + '_ {
        self.states.iter().map(|pool| pool.qsa().is_some())
    }

    /// Device bytes by component, as checked against free memory at load.
    pub fn footprint(&self) -> &DeviceFootprint {
        &self.footprint
    }

    /// Requests this executor can hold at once (`ExecutorOptions::slots`).
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Device bytes of the pools that hold one region per slot; part of [`Self::footprint`].
    pub fn slot_pool_bytes(&self) -> usize {
        self.slot_pool_bytes
    }

    pub fn has_final_head(&self) -> bool {
        self.final_head
    }

    pub fn has_mtp_head(&self) -> bool {
        self.mtp_head
    }

    /// Exports this executor's cached cuBLASLt BF16 GEMM plans as a static JSON table.
    pub fn export_cublaslt_tuning(&self) -> Option<CublasLtTuning> {
        self.blas.as_ref().map(|(blas, _)| blas.export_tuning())
    }

    /// A shared handle to this executor's uploaded `lm_head.weight`, for an
    /// executor on the same context loaded with `external_lm_head` (the MTP
    /// drafter sharing rank 1's head, docs/mtp.md). None without one.
    pub fn shared_lm_head(&self) -> Option<SharedLmHead<'ctx>> {
        match self.tensors.get("lm_head.weight") {
            Some(TensorBuffer::Bf16(buffer)) => Some(SharedLmHead {
                buffer: buffer.share(),
            }),
            _ => None,
        }
    }

    /// A shared handle to this executor's `--qwen-slim-scratch` QSA step-scratch
    /// buffers (`gated`, `selection`, `scores`), for a co-resident sequential
    /// executor on the same CUDA context (e.g., the GPU-1 MTP drafter sharing
    /// rank 1's QSA step scratch). Returns `None` unless `--qwen-slim-scratch`
    /// is enabled and this range contains at least one QSA layer.
    pub fn shared_qsa_step_scratch(&self) -> Option<SharedQsaStepScratch<'ctx>> {
        if !self.qwen_slim_scratch {
            return None;
        }
        let qsa = self.qsa.as_ref()?;
        let caches = self.states.iter().find_map(LayerPools::qsa)?;
        Some(SharedQsaStepScratch {
            gated: caches.gated.share(),
            selection: caches.selection.share(),
            scores: caches.scores.share(),
            context_raw: self.context.raw_handle(),
            max_context: qsa.max_context,
            max_flat_rows: self.max_flat_rows,
        })
    }

    /// Exports rank 1's Wave P1a `--marlin-dense-dequant-cublas` reusable BF16 scratch
    /// buffer for the co-resident sequential GPU-1 MTP drafter (`0 B` duplicate VRAM).
    pub(crate) fn shared_marlin_dense_dequant_scratch(
        &self,
    ) -> Option<SharedMarlinDequantScratch<'ctx>> {
        let dense = self.marlin_dense.as_ref()?;
        let buf = dense.dequant_bf16_buffer()?;
        Some(SharedMarlinDequantScratch {
            buffer: buf.share(),
            context_raw: self.context.raw_handle(),
        })
    }

    /// Drops the BF16 `lm_head.weight` tensor that was temporarily retained via
    /// [`ExecutorOptions::defer_replaced_lm_head_drop`] so an MTP drafter could
    /// share or quantize from it during startup. Returns `true` if dropped.
    pub fn drop_replaced_bf16_lm_head(&mut self) -> bool {
        if !self.int8_projections_replace
            || !self
                .int8_projections
                .contains(&Int8ProjectionFamily::LmHead)
            || !self.tensors.contains_key("lm_head.sm80_w8a16_q.marlin")
        {
            return false;
        }
        if let Some(removed) = self.tensors.remove("lm_head.weight") {
            let actually_freed = matches!(&removed, TensorBuffer::Bf16(buf) if buf.is_unique());
            drop(removed);
            if actually_freed && let Some(bytes) = self.deferred_replaced_lm_head_bytes.take() {
                self.footprint.weights = self.footprint.weights.saturating_sub(bytes);
            }
            true
        } else {
            false
        }
    }

    /// Quantizes this executor's uploaded BF16 head for a drafter on the same context.
    pub fn quantized_lm_head(&self) -> Result<QuantizedLmHead<'ctx>, ExecutorError> {
        let Some(TensorBuffer::Bf16(buffer)) = self.tensors.get("lm_head.weight") else {
            return Err(ExecutorError::MissingTensor("lm_head.weight".to_owned()));
        };
        if self.initialize_states && buffer.len() != VOCAB_SIZE * HIDDEN_SIZE {
            return Err(ExecutorError::InvalidPackage(
                "lm_head has the wrong element count".to_owned(),
            ));
        }
        let columns = if self.initialize_states || buffer.len() == VOCAB_SIZE * HIDDEN_SIZE {
            HIDDEN_SIZE
        } else {
            buffer.len()
        };
        QuantizedLmHead::from_bf16(self.context, &self.stream, buffer, columns)
    }

    /// The pruned variant of [`Self::quantized_lm_head`]: gathers and
    /// quantizes only `vocab`'s rows of this executor's BF16 head.
    pub fn quantized_lm_head_pruned(
        &self,
        vocab: &DraftVocab,
    ) -> Result<QuantizedLmHead<'ctx>, ExecutorError> {
        let Some(TensorBuffer::Bf16(buffer)) = self.tensors.get("lm_head.weight") else {
            return Err(ExecutorError::MissingTensor("lm_head.weight".to_owned()));
        };
        if self.initialize_states && buffer.len() != VOCAB_SIZE * HIDDEN_SIZE {
            return Err(ExecutorError::InvalidPackage(
                "lm_head has the wrong element count".to_owned(),
            ));
        }
        let columns = if self.initialize_states || buffer.len() == VOCAB_SIZE * HIDDEN_SIZE {
            HIDDEN_SIZE
        } else {
            buffer.len()
        };
        QuantizedLmHead::from_bf16_pruned(self.context, &self.stream, buffer, columns, vocab)
    }

    /// Logit rows this executor's head produces: the pruned row
    /// count for a pruned W8A16 drafter, else the full vocabulary. The
    /// verify head (`final_head`) always takes the full width.
    fn head_vocab_rows(&self) -> usize {
        if self.mtp_head
            && self.draft_head == DraftHead::W8a16
            && let Some(vocab) = &self.draft_vocab
        {
            return vocab.len();
        }
        VOCAB_SIZE
    }

    /// Installs a shared `lm_head.weight` from another executor on this
    /// context. Only for a head executor whose package carried none
    /// (`external_lm_head`); steps before installation fail with
    /// `MissingTensor`, never a wrong buffer.
    pub fn install_shared_lm_head(
        &mut self,
        shared: SharedLmHead<'ctx>,
    ) -> Result<(), ExecutorError> {
        if !self.head_active() {
            return Err(ExecutorError::InvalidPackage(
                "only a head executor takes a shared lm_head".to_owned(),
            ));
        }
        if self.mtp_head && self.draft_head != DraftHead::Bf16 {
            return Err(ExecutorError::InvalidPackage(
                "this drafter requires a quantized lm_head".to_owned(),
            ));
        }
        // Strict loads (production) enforce the real head size; non-strict
        // mock loads carry dummy 1-element tensors throughout.
        if self.initialize_states && shared.buffer.len() != VOCAB_SIZE * HIDDEN_SIZE {
            return Err(ExecutorError::InvalidPackage(
                "shared lm_head has the wrong element count".to_owned(),
            ));
        }
        if self.tensors.contains_key("lm_head.weight") {
            return Err(ExecutorError::InvalidPackage(
                "this executor already has an lm_head.weight".to_owned(),
            ));
        }
        self.tensors.insert(
            "lm_head.weight".to_owned(),
            TensorBuffer::Bf16(shared.buffer),
        );
        Ok(())
    }

    pub fn install_quantized_lm_head(
        &mut self,
        head: QuantizedLmHead<'ctx>,
    ) -> Result<(), ExecutorError> {
        if !self.mtp_head || self.draft_head != DraftHead::W8a16 {
            return Err(ExecutorError::InvalidPackage(
                "only a W8A16 MTP drafter takes a quantized lm_head".to_owned(),
            ));
        }
        // A pruned head and a pruned-vocabulary drafter must agree: a
        // mismatch would either read a missing id map or silently run
        // the full head the footprint never budgeted.
        if self.draft_vocab.is_some() != head.id_map.is_some() {
            return Err(ExecutorError::InvalidPackage(
                "quantized lm_head pruning does not match the drafter's draft vocabulary"
                    .to_owned(),
            ));
        }
        let rows = self.head_vocab_rows();
        if self.initialize_states
            && (head.quantized.len() != rows * HIDDEN_SIZE
                || head.scales.len() != rows
                || head.rows != rows
                || head.id_map.as_ref().is_some_and(|map| map.len() != rows))
        {
            return Err(ExecutorError::InvalidPackage(
                "quantized lm_head has the wrong shape".to_owned(),
            ));
        }
        if self.tensors.contains_key("lm_head.weight")
            || self.tensors.contains_key("lm_head.sm80_w8a16_q")
            || self.tensors.contains_key("lm_head.sm80_w8a16_id_map")
        {
            return Err(ExecutorError::InvalidPackage(
                "this executor already has an lm_head".to_owned(),
            ));
        }
        self.tensors.insert(
            "lm_head.sm80_w8a16_q".to_owned(),
            TensorBuffer::I8(head.quantized),
        );
        self.tensors.insert(
            "lm_head.sm80_w8a16_scale".to_owned(),
            TensorBuffer::F32(head.scales),
        );
        if let Some(id_map) = head.id_map {
            self.tensors.insert(
                "lm_head.sm80_w8a16_id_map".to_owned(),
                TensorBuffer::I32(id_map),
            );
        }
        // Dense Marlin serves the draft head only when its rows are
        // already a multiple of Marlin's largest N tile (full vocab
        // and the 65536-row pruned head both are): the repacked copy
        // then has exactly `rows` rows, so the argmax's logit stride
        // and id map stay valid. Padded shapes keep the Triton GEMV.
        let marlin_head = self.marlin_dense.is_some() && rows == marlin_dense::padded_n(rows);
        if self.marlin_dense.is_some() {
            eprintln!(
                "draft head: {rows} rows served by {}",
                if marlin_head {
                    "dense Marlin"
                } else {
                    "the Triton GEMV (rows not a multiple of 128)"
                }
            );
        }
        if let Some(dense) = &self.marlin_dense
            && marlin_head
        {
            dense.repack_tensor(
                &self.stream,
                &mut self.tensors,
                "lm_head.sm80_w8a16_q",
                "lm_head.sm80_w8a16_scale",
                rows,
                HIDDEN_SIZE,
            )?;
        }
        Ok(())
    }

    /// The slot's PLE n-gram context (the two tokens before its next step).
    pub fn ngram_context(&self, request: Request) -> Result<[i64; 2], ExecutorError> {
        Ok(self.slots[self.validate_request(request)?].ngram_context)
    }

    /// Pure-host preview of `request`'s PLE n-gram context after committing `accepted`
    /// tokens from its pending step, without touching CUDA context or mutating state.
    pub(crate) fn peek_post_commit_ngram_context(
        &self,
        request: Request,
        accepted: usize,
    ) -> Result<[i64; 2], ExecutorError> {
        let index = self.validate_commit(request, accepted)?;
        let slot = &self.slots[index];
        if let Some(ple) = &self.ple {
            let mut next = [0i64; 2];
            let context = ple
                .host
                .hash
                .advance(&slot.ngram_context, &slot.step_tokens[..=accepted]);
            next.copy_from_slice(&context);
            Ok(next)
        } else {
            Ok(slot.ngram_context)
        }
    }

    /// Pure-host preview of `request`'s PLE n-gram context after committing a pending
    /// `--mtp-tree` step along `accepted_path` (`[0, ..., accepted_node]`), without
    /// touching CUDA context or mutating state.
    pub(crate) fn peek_post_commit_tree_ngram_context(
        &self,
        request: Request,
        accepted_path: &[usize],
    ) -> Result<[i64; 2], ExecutorError> {
        if accepted_path.is_empty() || accepted_path[0] != 0 {
            return Err(ExecutorError::InvalidBatch(
                "peek_post_commit_tree_ngram_context requires non-empty path starting at 0"
                    .to_owned(),
            ));
        }
        let index = self.validate_request(request)?;
        let slot = &self.slots[index];
        if !slot.is_pending() {
            return Err(ExecutorError::NoStep);
        }
        if let Some(ple) = &self.ple {
            let mut path_tokens = Vec::with_capacity(accepted_path.len());
            for &node in accepted_path {
                let &tok = slot.step_tokens.get(node).ok_or_else(|| {
                    ExecutorError::InvalidBatch(format!(
                        "tree accepted_path node {node} out of range (step_tokens={})",
                        slot.step_tokens.len()
                    ))
                })?;
                path_tokens.push(tok);
            }
            let mut next = [0i64; 2];
            let context = ple.host.hash.advance(&slot.ngram_context, &path_tokens);
            next.copy_from_slice(&context);
            Ok(next)
        } else {
            Ok(slot.ngram_context)
        }
    }

    pub fn fast_commit(&self) -> bool {
        self.fast_commit
    }

    /// Starts paging in the host rows a step of `token_ids` for `request`
    /// would gather — its PLE n-gram rows (hashed against the slot's
    /// committed context) and its embedding rows — without touching any
    /// executor state, stream or staging buffer. Callers run it early
    /// (MTP: while the drafter produces the verify tokens on the other
    /// rank) so `stage_inputs` finds the pages resident. Ids for a
    /// prefix of the step's tokens are the same ids the full step
    /// computes, so a partial list (drafts known so far) is exact, not
    /// speculative. `stage_inputs` issues the same hints again; repeats
    /// are harmless.
    /// Maximum flattened rows / prefill chunk tokens this executor was allocated for (`80..=4096`).
    pub fn max_step_tokens(&self) -> usize {
        self.max_flat_rows
    }

    /// Maximum decode/MTP tokens per request this executor was allocated for (`5..=8`).
    pub fn max_decode_tokens(&self) -> usize {
        self.max_decode_tokens
    }

    pub fn prefetch_token_inputs(
        &self,
        request: Request,
        token_ids: &[i64],
    ) -> Result<(), ExecutorError> {
        let index = self.validate_request(request)?;
        if token_ids.is_empty() || token_ids.len() > self.max_flat_rows {
            return Err(ExecutorError::InvalidBatch(format!(
                "prefetch takes 1..={} token ids",
                self.max_flat_rows
            )));
        }
        #[cfg(test)]
        self.prefetch_calls
            .borrow_mut()
            .push((request, token_ids.to_vec()));
        if let Some(pool) = &self.ple_pool {
            pool.prefetch_async(vec![PrefetchRequest {
                context: self.slots[index].ngram_context.to_vec(),
                tokens: token_ids.to_vec(),
            }]);
            return Ok(());
        }
        if self.fast_ple_stage {
            return Ok(());
        }
        if let Some(ple) = &self.ple {
            let ids = ple
                .host
                .hash
                .ids(token_ids, &self.slots[index].ngram_context);
            ple.host.prefetch(&ids);
        }
        if let Some((_, table)) = self.embedding.as_ref().and_then(|host| host.get(EMBEDDING)) {
            for &id in token_ids {
                prefetch_embedding_row(table, id);
            }
        }
        Ok(())
    }

    /// Whether steps run the mixer + lm_head + argmax tail (rank 1 or the MTP drafter).
    fn head_active(&self) -> bool {
        self.final_head || self.mtp_head
    }

    /// Whether head outputs include per-token multi rows and all argmax ids.
    fn wants_multi(&self) -> bool {
        self.head_multi || self.mtp_head
    }

    pub fn has_pipeline_payload(&self) -> bool {
        self.pipeline_payload
    }

    /// The `--dump-worst` directory and per-output keep count, when diagnostics run.
    pub fn dump_worst(&self) -> Option<(&Path, usize)> {
        self.dump_worst
            .as_deref()
            .map(|directory| (directory, self.dump_worst_top))
    }

    /// Native router rows for expert-set mismatches only. Each layer's GEMM already owns a
    /// persistent buffer, so matching tokens cause no copies, synchronizations or timing changes.
    pub(super) fn router_logits_for_mismatches(
        &self,
        layer: u32,
        actual: &RequestOutput,
        expected: &[i32],
        top_k: usize,
    ) -> Result<Vec<f32>, ExecutorError> {
        let tokens = actual.snapshots.len();
        if actual.router_logits.len() == tokens * 512 {
            return Ok(actual.router_logits.clone());
        }
        let mut rows = vec![0.0; tokens * 512];
        if actual.router_indices.len() != expected.len()
            || actual.router_indices.len() != tokens * top_k
        {
            return Ok(rows);
        }
        let position = self
            .layers
            .iter()
            .position(|&candidate| candidate == layer)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(format!("layer {layer} is not executed"))
            })?;
        let slot = actual.request.slot_index();
        for token in 0..tokens {
            let native = &actual.router_indices[token * top_k..(token + 1) * top_k];
            let captured = &expected[token * top_k..(token + 1) * top_k];
            if native.iter().all(|expert| captured.contains(expert))
                && captured.iter().all(|expert| native.contains(expert))
            {
                continue;
            }
            let compact = self.scratch.output_compact[slot][token];
            let row = read_range(
                &self.stream,
                &self.scratch.router_logits[position],
                compact * 512,
                512,
            )?;
            for (target, value) in rows[token * 512..(token + 1) * 512].iter_mut().zip(row) {
                *target = e1::bf16_to_f32(value);
            }
        }
        Ok(rows)
    }

    /// Whether requests may omit streams and pass token ids for the executor to embed.
    pub fn has_embedding(&self) -> bool {
        self.embedding.is_some()
    }

    /// The HC streams `[tokens, 4, 2560]` the executor stages for `ids`, when it can embed.
    pub fn embed(&self, ids: &[i64]) -> Option<Vec<u16>> {
        let (descriptor, table) = self.embedding.as_ref()?.get(EMBEDDING)?;
        let vocab = descriptor.shape[0].get() as i64;
        if ids.iter().any(|id| !(0..vocab).contains(id)) {
            return None;
        }
        let mut streams = vec![0; ids.len() * HC_WIDTH];
        for (&id, target) in ids.iter().zip(streams.as_chunks_mut::<HC_WIDTH>().0) {
            embed_token(table, id, target);
        }
        Some(streams)
    }

    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// The PLE layer's index and host lookup, when the range has one.
    pub fn ple_host(&self) -> Option<(u32, &PleHost)> {
        self.ple
            .as_ref()
            .map(|ple| (self.layers[ple.position], ple.host.as_ref()))
    }

    /// Lightweight cloneable handle to submit asynchronous speculative PLE/embedding
    /// prefetches from GPU 1's verify/draft thread when `--fast-ple-stage` is active.
    pub fn ple_prefetcher(&self) -> Option<PlePrefetcher> {
        self.ple_pool
            .as_ref()
            .map(|pool| PlePrefetcher::from_pool(Arc::clone(pool)))
    }

    #[cfg(test)]
    pub(crate) fn ple_pool(&self) -> Option<&Arc<PleGatherPool>> {
        self.ple_pool.as_ref()
    }

    pub fn tolerance(&self, name: &str) -> Option<Tolerance> {
        self.tolerances.get(name).copied()
    }

    pub fn acquire(&mut self) -> Result<Request, ExecutorError> {
        self.context.make_current()?;
        let index = self
            .slots
            .iter()
            .position(|slot| slot.is_free())
            .ok_or(ExecutorError::SlotExhausted)?;
        if self.initialize_states {
            let mut queued_reset = false;
            for pool in self.states.iter().filter_map(LayerPools::gdn) {
                pool.zero_slot(&self.stream, index)?;
                queued_reset = true;
            }
            if let Some(ple) = &self.ple {
                self.stream.copy_device_range(
                    &ple.zero,
                    0,
                    &ple.state,
                    (index + 1) * PLE_STATE_ELEMENTS,
                    PLE_STATE_ELEMENTS,
                )?;
                queued_reset = true;
            }
            if queued_reset {
                self.stream.record_event()?.synchronize()?;
            }
        }
        // A reused slot's QSA ring still holds the previous request's indexer keys.
        if self.qsa.is_some() {
            let mut zeros = self.stream.allocate_pinned::<u16>(RING * INDEX_DIM)?;
            zeros.as_mut_slice()?.fill(0);
            // One pinned source feeds one copy in flight at a time.
            for caches in self.states.iter().filter_map(LayerPools::qsa) {
                self.stream
                    .copy_from_host_range(&zeros, &caches.ring, index * RING * INDEX_DIM)?;
                self.stream.record_event()?.synchronize()?;
            }
        }
        // A fresh request has no tokens before position 0 (model_state.py:95-121).
        let eos = self.ple.as_ref().map_or(0, |ple| ple.host.hash.eos());
        let slot = &mut self.slots[index];
        slot.state = SlotState::Ready;
        slot.recurrent_index = 0;
        slot.position = 0;
        slot.ngram_context = [eos; 2];
        slot.step_tokens.fill(0);
        slot.used_qsa_ring_snapshot = false;
        slot.uses_c1_shared_recurrent = false;
        slot.qsa_ring_max_written = -1;
        slot.delta_write_bank = 0;
        slot.delta_pending = None;
        slot.delta_step_base_row = 0;
        slot.delta_step_write_bank = 0;
        self.scratch.output_tokens[index] = 0;
        self.scratch.latest_step[index] = false;
        if let Some(bp) = &mut self.batch_presence_topk {
            bp.uploaded_mask_version[index] = 0;
            bp.uploaded_slot_generation[index] = 0;
        }
        let generation = self.generations[index];
        Ok(Request {
            slot: index as u8,
            generation,
        })
    }

    /// Acquires a free slot holding a copy of `source`'s committed state
    /// (docs/tensorfold-port.md). `source` must be ready. Rows a later step
    /// writes before reading (other recurrent rows, QSA rows past the
    /// position, step snapshots) are not copied. The copies are ordered on
    /// the stream ahead of the next step of either slot. On failure the
    /// slot stays free.
    pub fn fork(&mut self, source: Request) -> Result<Request, ExecutorError> {
        self.context.make_current()?;
        let from = self.validate_request(source)?;
        if self.slots[from].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        if self.gdn_delta_replay {
            self.flush_gdn_delta_replay_slot(from)?;
        }
        let (from_recurrent_index, from_position, from_ngram_context, from_qsa_ring_max_written) = {
            let slot = &self.slots[from];
            (
                slot.recurrent_index,
                slot.position,
                slot.ngram_context,
                slot.qsa_ring_max_written,
            )
        };
        let index = self
            .slots
            .iter()
            .position(|slot| slot.is_free())
            .ok_or(ExecutorError::SlotExhausted)?;
        let stream = &self.stream;
        for pool in &self.states {
            match pool {
                LayerPools::Gdn(pool) => {
                    let len = CONV_DIM * 7;
                    stream.copy_device_range(
                        &pool.conv,
                        (from + 1) * len,
                        &pool.conv,
                        (index + 1) * len,
                        len,
                    )?;
                    let src_row = self.physical_recurrent_row(from, from_recurrent_index)
                        * RECURRENT_STATE_ELEMENTS;
                    let dst_recurrent_index = if from_recurrent_index >= MAX_TOKENS {
                        0
                    } else {
                        from_recurrent_index
                    };
                    let dst_row = (1 + index * self.recurrent_slot_stride + dst_recurrent_index)
                        * RECURRENT_STATE_ELEMENTS;
                    stream.copy_device_range(
                        &pool.recurrent,
                        src_row,
                        &pool.recurrent,
                        dst_row,
                        RECURRENT_STATE_ELEMENTS,
                    )?;
                }
                LayerPools::Qsa(caches) => {
                    let max_context = self.qsa.as_ref().expect("QSA scratch").max_context;
                    let rows = (from_position + 1) as usize;
                    let blocks = max_context / COMPRESS_RATIO;
                    for (buffer, stride, len) in [
                        (&caches.key, max_context * QSA_ROW, rows * QSA_ROW),
                        (&caches.value, max_context * QSA_ROW, rows * QSA_ROW),
                        (
                            &caches.compressed,
                            blocks * INDEX_DIM,
                            rows / COMPRESS_RATIO * INDEX_DIM,
                        ),
                        (&caches.ring, RING * INDEX_DIM, RING * INDEX_DIM),
                    ] {
                        if len > 0 {
                            stream.copy_device_range(
                                buffer,
                                from * stride,
                                buffer,
                                index * stride,
                                len,
                            )?;
                        }
                    }
                }
            }
        }
        if let Some(ple) = &self.ple {
            stream.copy_device_range(
                &ple.state,
                (from + 1) * PLE_STATE_ELEMENTS,
                &ple.state,
                (index + 1) * PLE_STATE_ELEMENTS,
                PLE_STATE_ELEMENTS,
            )?;
        }
        let dst = &mut self.slots[index];
        dst.state = SlotState::Ready;
        dst.recurrent_index = if from_recurrent_index >= MAX_TOKENS {
            0
        } else {
            from_recurrent_index
        };
        dst.position = from_position;
        dst.ngram_context = from_ngram_context;
        dst.step_tokens.fill(0);
        dst.used_qsa_ring_snapshot = false;
        dst.uses_c1_shared_recurrent = false;
        dst.qsa_ring_max_written = from_qsa_ring_max_written;
        dst.delta_write_bank = 0;
        dst.delta_pending = None;
        dst.delta_step_base_row = 0;
        dst.delta_step_write_bank = 0;
        self.scratch.output_tokens[index] = 0;
        self.scratch.latest_step[index] = false;
        if let Some(bp) = &mut self.batch_presence_topk {
            bp.uploaded_mask_version[index] = 0;
            bp.uploaded_slot_generation[index] = 0;
        }
        Ok(Request {
            slot: index as u8,
            generation: self.generations[index],
        })
    }

    /// Starts a newly acquired, zeroed request at position -1 without uploading reference state.
    pub fn initialize_fresh(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.initialize_fresh_at(request, -1)
    }

    fn initialize_fresh_at(
        &mut self,
        request: Request,
        initial_position: i64,
    ) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        let index = self.validate_request(request)?;
        if self.slots[index].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        if initial_position < -1
            || self
                .qsa
                .as_ref()
                .is_some_and(|qsa| initial_position >= qsa.max_context as i64)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "initial position {initial_position} is outside the request context"
            )));
        }
        self.slots[index].position = initial_position;
        self.slots[index].qsa_ring_max_written = initial_position;
        Ok(())
    }

    pub fn initialize(
        &mut self,
        request: Request,
        initial: &InitialState,
    ) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        let index = self.validate_request(request)?;
        if self.slots[index].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        if initial.layers.len() != self.layers.len()
            || self
                .states
                .iter()
                .zip(&initial.layers)
                .any(|(pool, layer)| {
                    pool.gdn().is_some()
                        && (layer.conv_history_bf16.len() != CONV_HISTORY_ELEMENTS
                            || layer.recurrent_f32.len() != RECURRENT_STATE_ELEMENTS)
                })
        {
            return Err(ExecutorError::InvalidBatch(
                "initial state needs one GDN conv/recurrent state per layer".to_owned(),
            ));
        }
        if let Some(qsa) = &self.qsa {
            let before = initial.position + 1;
            if before < 0 || before as usize >= qsa.max_context {
                return Err(ExecutorError::InvalidBatch(format!(
                    "position {} is outside the QSA context of {}",
                    initial.position, qsa.max_context
                )));
            }
            let before = before as usize;
            for (pool, layer) in self.states.iter().zip(&initial.layers) {
                let Some(caches) = pool.qsa() else {
                    continue;
                };
                let empty = QsaHistory::default();
                let history = layer.qsa.as_ref().unwrap_or(&empty);
                // An open compression group (before % 4 != 0) is read back from the ring when it
                // closes, so its rows must be supplied; a slot reused from another request
                // still holds that request's ring otherwise.
                let open_group = !before.is_multiple_of(COMPRESS_RATIO);
                if layer.qsa.is_none() && before > 0
                    || history.key_bf16.len() != before * QSA_ROW
                    || history.value_bf16.len() != before * QSA_ROW
                    || !(history.ring_bf16.is_empty() && !open_group
                        || history.ring_bf16.len() == RING * INDEX_DIM)
                    || history.compressed_bf16.len() != before / COMPRESS_RATIO * INDEX_DIM
                {
                    return Err(ExecutorError::InvalidBatch(
                        "QSA history must cover positions 0..=position, with the ring rows of \
                         an open compression group"
                            .to_owned(),
                    ));
                }
                let zero_ring = vec![0; RING * INDEX_DIM];
                let ring = if history.ring_bf16.is_empty() {
                    &zero_ring
                } else {
                    &history.ring_bf16
                };
                for (values, target, offset) in [
                    (
                        &history.key_bf16,
                        &caches.key,
                        index * qsa.max_context * QSA_ROW,
                    ),
                    (
                        &history.value_bf16,
                        &caches.value,
                        index * qsa.max_context * QSA_ROW,
                    ),
                    (ring, &caches.ring, index * RING * INDEX_DIM),
                    (
                        &history.compressed_bf16,
                        &caches.compressed,
                        index * qsa.max_context / COMPRESS_RATIO * INDEX_DIM,
                    ),
                ] {
                    if values.is_empty() {
                        continue;
                    }
                    let mut host = self.stream.allocate_pinned::<u16>(values.len())?;
                    host.as_mut_slice()?.copy_from_slice(values);
                    self.stream.copy_from_host_range(&host, target, offset)?;
                }
            }
        }
        let mut ngram_context = self.slots[index].ngram_context;
        if let Some(ple) = &self.ple {
            if initial.ngram_context.len() != 2
                || !(initial.ple_conv_bf16.is_empty()
                    || initial.ple_conv_bf16.len() == PLE_STATE_ELEMENTS)
            {
                return Err(ExecutorError::InvalidBatch(
                    "initial PLE state needs 2 context tokens and a [10240,9] history".to_owned(),
                ));
            }
            ngram_context.copy_from_slice(&initial.ngram_context);
            let mut history = self.stream.allocate_pinned::<u16>(PLE_STATE_ELEMENTS)?;
            history.as_mut_slice()?.fill(0);
            if !initial.ple_conv_bf16.is_empty() {
                history
                    .as_mut_slice()?
                    .copy_from_slice(&initial.ple_conv_bf16);
            }
            self.stream.copy_from_host_range(
                &history,
                &ple.state,
                (index + 1) * PLE_STATE_ELEMENTS,
            )?;
        }
        for (pool, layer) in self.states.iter().zip(&initial.layers) {
            let Some(pool) = pool.gdn() else {
                continue;
            };
            let mut conv = self.stream.allocate_pinned::<u16>(CONV_DIM * 7)?;
            conv.as_mut_slice()?.fill(0);
            for channel in 0..CONV_DIM {
                conv.as_mut_slice()?[channel * 7..channel * 7 + 3]
                    .copy_from_slice(&layer.conv_history_bf16[channel * 3..(channel + 1) * 3]);
            }
            let mut recurrent = self
                .stream
                .allocate_pinned::<f32>(RECURRENT_STATE_ELEMENTS)?;
            recurrent
                .as_mut_slice()?
                .copy_from_slice(&layer.recurrent_f32);
            self.stream
                .copy_from_host_range(&conv, &pool.conv, (index + 1) * CONV_DIM * 7)?;
            self.stream.copy_from_host_range(
                &recurrent,
                &pool.recurrent,
                (1 + index * self.recurrent_slot_stride) * RECURRENT_STATE_ELEMENTS,
            )?;
        }
        self.slots[index].recurrent_index = 0;
        self.slots[index].position = initial.position;
        self.slots[index].ngram_context = ngram_context;
        self.slots[index].qsa_ring_max_written = initial.position;
        self.slots[index].delta_write_bank = 0;
        self.slots[index].delta_pending = None;
        self.slots[index].delta_step_base_row = 0;
        self.slots[index].delta_step_write_bank = 0;
        Ok(())
    }

    /// Materializes any pending accepted GDN deltas for `slot_index` into its active
    /// ping/pong recurrent row on `self.stream` before `fork()` or prefill continuation.
    /// Keeps `delta_pending` intact on error and synchronizes the shared pinned scratch
    /// before returning so consecutive flushes or subsequent decode staging never hit
    /// `HostInFlight`.
    fn flush_gdn_delta_replay_slot(&mut self, slot_index: usize) -> Result<(), ExecutorError> {
        let Some(pending) = self.slots[slot_index].delta_pending else {
            return Ok(());
        };
        let Some(gdn_cuda) = &self.gdn_cuda else {
            return Ok(());
        };
        let Some(dr_scratch) = &mut self.gdn_delta_replay_scratch else {
            return Ok(());
        };
        let meta = u64::from(pending.accepted_len)
            | (u64::from(pending.read_bank) << 4)
            | (u64::from(pending.path_packed) << 32);
        dr_scratch.host_slot_ids.as_mut_slice()?[0] = slot_index as i32;
        dr_scratch.host_base_rows.as_mut_slice()?[0] = pending.base_row as i32;
        dr_scratch.host_dst_rows.as_mut_slice()?[0] = pending.dst_row as i32;
        dr_scratch.host_meta_packed.as_mut_slice()?[0] = meta;
        self.stream.copy_from_host_prefix_async(
            &dr_scratch.host_slot_ids,
            &dr_scratch.dev_slot_ids,
            1,
        )?;
        self.stream.copy_from_host_prefix_async(
            &dr_scratch.host_base_rows,
            &dr_scratch.dev_base_rows,
            1,
        )?;
        self.stream.copy_from_host_prefix_async(
            &dr_scratch.host_dst_rows,
            &dr_scratch.dev_dst_rows,
            1,
        )?;
        self.stream.copy_from_host_prefix_async(
            &dr_scratch.host_meta_packed,
            &dr_scratch.dev_meta_packed,
            1,
        )?;
        for pool in self.states.iter().filter_map(LayerPools::gdn) {
            let dr_pool = pool
                .delta_replay
                .as_ref()
                .expect("validated delta_replay pool");
            let flush_args = [
                pool.recurrent.as_arg(),
                pool.recurrent.as_arg(),
                1_i64.into(),
                dr_pool.delta_decay.as_arg(),
                dr_pool.delta_k.as_arg(),
                dr_pool.delta_dv.as_arg(),
                dr_scratch.dev_slot_ids.as_arg(),
                dr_scratch.dev_base_rows.as_arg(),
                dr_scratch.dev_dst_rows.as_arg(),
                dr_scratch.dev_meta_packed.as_arg(),
            ];
            gdn_cuda.launch_flush_delta_replay(&self.stream, 1, &flush_args)?;
        }
        // Fence and synchronize so the shared pinned `dr_scratch` host buffers are released
        // before another flush or decode step writes to them.
        self.stream.record_event()?.synchronize()?;
        let local_row = pending
            .dst_row
            .saturating_sub(1 + slot_index * self.recurrent_slot_stride);
        self.slots[slot_index].recurrent_index = local_row;
        self.slots[slot_index].delta_pending = None;
        Ok(())
    }

    pub fn release(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        let index = request.slot_index();
        if self.slots.get(index).is_some_and(|slot| slot.is_free())
            && self.generations[index] == request.generation.wrapping_add(1)
        {
            return Err(ExecutorError::DoubleRelease);
        }
        let index = self.validate_request(request)?;
        if self.slots[index].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        self.slots[index].state = SlotState::Free;
        self.slots[index].recurrent_index = 0;
        self.slots[index].used_qsa_ring_snapshot = false;
        self.slots[index].uses_c1_shared_recurrent = false;
        self.slots[index].qsa_ring_max_written = -1;
        self.slots[index].delta_write_bank = 0;
        self.slots[index].delta_pending = None;
        self.slots[index].delta_step_base_row = 0;
        self.slots[index].delta_step_write_bank = 0;
        self.scratch.output_tokens[index] = 0;
        self.scratch.latest_step[index] = false;
        if let Some(bp) = &mut self.batch_presence_topk {
            bp.uploaded_mask_version[index] = 0;
            bp.uploaded_slot_generation[index] = 0;
        }
        self.samplers[index] = None;
        self.generations[index] = self.generations[index]
            .checked_add(1)
            .ok_or(ExecutorError::InvalidRequest)?;
        Ok(())
    }

    /// Samples `request`'s tokens from now until its release
    /// (docs/sampling.md): every generation step that includes it also
    /// launches `lm_topk`, and its output tokens are drawn on the host. A
    /// greedy `sampling` changes nothing. A fork does not inherit it.
    ///
    /// On the MTP drafter (`--draft-sampling`) the token drawn is the last
    /// row's draft, from the drafter's own candidates without penalties,
    /// and the step reports the [`sample::Proposal`] behind it.
    pub fn set_sampling(
        &mut self,
        request: Request,
        sampling: sample::Sampling,
        reply_start: usize,
    ) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        let index = self.validate_request(request)?;
        if !self.head_active() || !self.kernels.contains_key("lm_topk") {
            return Err(ExecutorError::InvalidBatch(
                "sampling needs a final_head or mtp_head executor and a kernel set with lm_topk"
                    .to_owned(),
            ));
        }
        if sampling.is_greedy() {
            self.samplers[index] = None;
            return Ok(());
        }
        self.ensure_topk_buffers()?;
        let mut sampler = sample::SlotSampler::new(sampling, reply_start as u64);
        if self.fast_presence_topk20
            && self.final_head
            && !self.mtp_head
            && sampling.fits_presence_topk_fast(topk_cuda::TOPK_FAST as u32)
        {
            if self.presence_topk.is_none() {
                self.presence_topk = Some(PresenceTopkBuffers {
                    mask_dev: self.context.allocate(topk_cuda::PRESENCE_MASK_WORDS)?,
                    step_tokens_dev: self.context.allocate(topk_cuda::MAX_PRESENCE_STEP_TOKENS)?,
                    penalty_dev: self.context.allocate(1)?,
                    mask_host: self
                        .context
                        .allocate_pinned(topk_cuda::PRESENCE_MASK_WORDS)?,
                    step_tokens_host: self
                        .context
                        .allocate_pinned(topk_cuda::MAX_PRESENCE_STEP_TOKENS)?,
                    penalty_host: self.context.allocate_pinned(1)?,
                });
            }
            sampler.enable_presence_mask(VOCAB_SIZE);
        }
        if self.fast_batch_topk
            && self.final_head
            && !self.mtp_head
            && sampling.fits_batch_presence_topk_fast(topk_cuda::TOPK_FAST as u32)
        {
            if self.batch_presence_topk.is_none() {
                self.batch_presence_topk = Some(BatchPresenceTopkBuffers::allocate(self.context)?);
            }
            if sampling.presence_penalty != 0.0 && sampler.presence_mask().is_none() {
                sampler.enable_presence_mask(VOCAB_SIZE);
            }
            if let Some(bp) = &mut self.batch_presence_topk {
                bp.uploaded_mask_version[index] = 0;
                bp.uploaded_slot_generation[index] = 0;
            }
        }
        self.samplers[index] = Some(sampler);
        Ok(())
    }

    /// Enables or disables per-step draft confidence on an `mtp_head` executor
    fn ensure_topk_buffers(&mut self) -> Result<(), ExecutorError> {
        // Allocated on first use and then kept (graph nodes name the device pair), so a
        // server that never samples or uses tree top-k makes the driver calls it made
        // before sampling existed.
        if self.topk.is_none() {
            let rows = self.max_flat_rows * sample::TOP_K_MAX;
            self.topk = Some(TopkBuffers {
                logits: self.context.allocate(rows)?,
                ids: self.context.allocate(rows)?,
                host_logits: self.context.allocate_pinned(rows)?,
                host_ids: self.context.allocate_pinned(rows)?,
            });
        }
        Ok(())
    }

    /// Enables reporting `draft_confidence` (`proposal.drawn_prob()`) from
    /// sampled MTP draft steps (`--adaptive-mtp`, Unit P13). Greedy slots
    /// (`sampler == None`) keep `draft_confidence = None` and never launch
    /// `lm_topk` or early-exit unless `--mtp-tree` is also enabled, guaranteeing
    /// zero greedy overhead and bit-exact greedy outputs when `--mtp-tree` is off.
    pub fn set_draft_confidence(&mut self, enabled: bool) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        if !enabled {
            self.draft_confidence = false;
            return Ok(());
        }
        if !self.mtp_head || !self.kernels.contains_key("lm_topk") {
            return Err(ExecutorError::InvalidBatch(
                "adaptive MTP draft confidence needs an mtp_head executor and a kernel set with \
                 lm_topk"
                    .to_owned(),
            ));
        }
        if self.mtp_tree.enabled {
            self.ensure_topk_buffers()?;
        }
        self.draft_confidence = true;
        Ok(())
    }

    /// Hands a sampled `request` the proposals its next verify step's
    /// drafts were drawn from (`SlotSampler::rows`). A greedy request
    /// keeps none.
    pub fn set_draft_proposals(
        &mut self,
        request: Request,
        proposals: Vec<sample::Proposal>,
    ) -> Result<(), ExecutorError> {
        let index = self.validate_request(request)?;
        if let Some(sampler) = &mut self.samplers[index] {
            sampler.set_proposals(proposals);
        }
        Ok(())
    }

    /// One drafter head row's `lm_topk` candidates as token ids: a pruned
    /// head's rows map through the draft vocabulary.
    fn draft_candidates(&self, logits: &[f32], rows: &[i32]) -> (Vec<f32>, Vec<i32>) {
        let vocab = self
            .draft_vocab
            .as_ref()
            .filter(|_| self.draft_head == DraftHead::W8a16);
        let ids = rows
            .iter()
            .map(|row| vocab.map_or(*row, |vocab| vocab.ids()[*row as usize]))
            .collect();
        (logits.to_vec(), ids)
    }

    pub fn committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        Ok(self.slots[self.validate_request(request)?].position)
    }

    pub(crate) fn resolve_failed_generation_step(
        &mut self,
        request: Request,
    ) -> Result<(), ExecutorError> {
        let index = self.validate_request(request)?;
        if !self.slots[index].is_pending() {
            return Ok(());
        }
        if self.slots[index].active_tree.is_some() {
            return self.commit_tree(request, &[0], false);
        }
        let accepted = self.scratch.output_tokens[index]
            .checked_sub(1)
            .ok_or(ExecutorError::NoStep)?;
        self.commit(request, accepted)
    }

    /// Moves a slot's committed position back to `position` (docs/mtp.md).
    /// Only for executors whose state is position-indexed — no GDN pools, no
    /// PLE (the MTP drafter): speculative QSA rows past the new position are
    /// overwritten by later steps and never read, exactly vLLM's seq_len
    /// truncation after rejection. Requires no step in flight.
    pub fn rewind(&mut self, request: Request, position: i64) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        if self.states.iter().any(|pool| pool.gdn().is_some()) || self.ple.is_some() {
            return Err(ExecutorError::InvalidPackage(
                "rewind needs position-indexed state only (no GDN pools, no PLE)".to_owned(),
            ));
        }
        let index = self.validate_request(request)?;
        if self.slots[index].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        if position < -1 || position > self.slots[index].position {
            return Err(ExecutorError::InvalidBatch(format!(
                "rewind to {position} from committed position {}",
                self.slots[index].position
            )));
        }
        if self.qsa.is_some() && position >= 0 {
            let ratio = qsa::COMPRESS_RATIO as i64;
            if (position + 1) % ratio != 0 {
                let open_start = position - (position % ratio);
                let max_written = self.slots[index].qsa_ring_max_written;
                if max_written >= open_start + qsa::RING as i64 {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "QSA ring clobber on rewind to {position}: open compression group starts \
                         at {open_start}, ring size {} was overwritten by position {max_written}",
                        qsa::RING
                    )));
                }
            }
        }
        self.slots[index].position = position;
        self.slots[index].qsa_ring_max_written = position;
        Ok(())
    }

    fn validate_request(&self, request: Request) -> Result<usize, ExecutorError> {
        let index = request.slot_index();
        let slot = self.slots.get(index).ok_or(ExecutorError::InvalidRequest)?;
        if self.generations[index] != request.generation {
            return Err(ExecutorError::InvalidRequest);
        }
        if slot.is_free() {
            return Err(ExecutorError::DoubleRelease);
        }
        Ok(index)
    }

    pub fn step(&mut self, batch: &[DecodeRequest]) -> Result<StepOutput, ExecutorError> {
        self.invalidate_dflash2_taps();
        self.context.make_current()?;
        self.validate_batch(batch)?;
        self.materialize_other_c1_shared_recurrent_owners(batch)?;
        let has_c1_shared = self.c1_shared_recurrent_base.is_some();
        for decode in batch {
            let index = decode.request.slot_index();
            self.slots[index].begin_step(StepKind::Reference)?;
            self.slots[index].uses_c1_shared_recurrent =
                has_c1_shared && decode.token_count() > MAX_TOKENS;
        }
        if let Err(error) = self.step_inner(batch).and_then(|()| {
            self.stream.synchronize()?;
            Ok(())
        }) {
            for decode in batch {
                // Keep the original error; every batch slot was begun, so this cannot fail.
                let _ = self.slots[decode.request.slot_index()].abort_step();
            }
            return Err(error);
        }
        let output = self.collect_outputs(batch)?;
        self.finish_dflash2_taps(batch);
        Ok(output)
    }

    pub fn step_timed(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(StepOutput, StepTiming), ExecutorError> {
        let mut timing = self.run_timed(batch)?;
        let started = Instant::now();
        let output = self.collect_outputs(batch)?;
        timing.output_download_seconds = started.elapsed().as_secs_f64();
        Ok((output, timing))
    }

    pub fn step_generation_timed(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner(batch, true, true, StepKind::GenerationDecode)
    }

    /// A generation step (final-state-only with `prefill`) that leaves the
    /// pre-mixer multi rows on device: outputs carry every row's argmax and
    /// an empty `multi_bf16`, and [`Self::device_multi_rows`] names the rows
    /// for a drafter step in the same CUDA context.
    pub fn step_generation_keep_multi(
        &mut self,
        batch: &[DecodeRequest],
        prefill: bool,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        let kind = if prefill {
            StepKind::GenerationPrefill
        } else {
            StepKind::GenerationDecode
        };
        self.step_generation_inner(batch, true, false, kind)
    }

    /// [`Self::step_generation_keep_multi`] running a pure-CPU `post_launch`
    /// hook while the GPU executes the step (`sync_after_post_launch = false`,
    /// so `post_launch` must enqueue zero CUDA work and `gpu_seconds` remains
    /// pure step device time).
    pub(crate) fn step_generation_keep_multi_with_post_launch<F>(
        &mut self,
        batch: &[DecodeRequest],
        prefill: bool,
        mut post_launch: F,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError>
    where
        F: FnMut(&Self) -> Result<(), ExecutorError>,
    {
        let kind = if prefill {
            StepKind::GenerationPrefill
        } else {
            StepKind::GenerationDecode
        };
        self.step_generation_inner_with_post_launch(
            batch,
            true,
            false,
            kind,
            None,
            false,
            Some(&mut post_launch),
        )
    }

    /// `request`'s multi rows from this executor's latest generation step.
    /// A request that was not in that step is rejected: its rows have been
    /// overwritten. A handle is only good until this executor steps again;
    /// callers take it after a step and consume it before the next one.
    pub fn device_multi_rows(&self, request: Request) -> Result<DeviceMultiRows, ExecutorError> {
        let slot = self.validate_request(request)?;
        let rows = self.scratch.output_tokens[slot];
        if !self.wants_multi()
            || rows == 0
            || !self.scratch.latest_step[slot]
            || self.scratch.output_generation[slot] != request.generation
        {
            return Err(ExecutorError::InvalidBatch(
                "no multi rows on device for this request (needs a head_multi or mtp_head \
                 executor whose latest step included it)"
                    .to_owned(),
            ));
        }
        if self.scratch.last_step_head_compacted {
            return Ok(DeviceMultiRows {
                buffer: self.scratch.streams_a.raw_address(),
                context: self.context.raw_handle(),
                first_row: self.scratch.output_compacted_row[slot],
                rows: 1,
            });
        }
        Ok(DeviceMultiRows {
            buffer: self.scratch.streams_a.raw_address(),
            context: self.context.raw_handle(),
            first_row: self.scratch.output_compact[slot][0],
            rows,
        })
    }

    pub(crate) fn context_raw_handle(&self) -> usize {
        self.context.raw_handle()
    }

    /// Reads one pre-mixer multi row (`HC_WIDTH` BF16 values) from `scratch.streams_a`
    /// when a large-chunk final prefill leaves `first_row > u8::MAX` (outside
    /// `mtp_hidden_norm`'s 1-byte row offset encoding).
    pub(crate) fn read_device_multi_row(
        &self,
        rows: DeviceMultiRows,
    ) -> Result<Vec<u16>, ExecutorError> {
        if rows.context != self.context.raw_handle()
            || rows.buffer != self.scratch.streams_a.raw_address()
            || rows.rows != 1
            || rows.first_row >= self.max_flat_rows
        {
            return Err(ExecutorError::InvalidBatch(
                "invalid device multi row handle for host fallback".to_owned(),
            ));
        }
        read_range(
            &self.stream,
            &self.scratch.streams_a,
            rows.first_row * HC_WIDTH,
            HC_WIDTH,
        )
    }

    /// Like [`Self::step_generation_timed`] but leaves the PP payload on
    /// device (in `scratch.streams_a`) instead of downloading it: the peer
    /// payload path copies it straight into the next rank's inputs
    /// (`copy_peer_payload_into_inputs`). Outputs carry empty payloads.
    pub fn step_generation_timed_keep_payload(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner(batch, false, true, StepKind::GenerationDecode)
    }

    /// Explicit final-state-only prefill, including a multi-request batch
    /// whose individual chunks are no longer than five rows.
    pub fn step_generation_prefill_timed(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner(batch, true, true, StepKind::GenerationPrefill)
    }

    /// [`Self::step_generation_prefill_timed`] with the payload left on device.
    pub fn step_generation_prefill_timed_keep_payload(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner(batch, false, true, StepKind::GenerationPrefill)
    }

    /// Prompt chunks that retain the legacy decode-shaped launches when short.
    fn step_generation_prompt(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner(
            batch,
            download_payload,
            download_multi,
            StepKind::GenerationPrompt,
        )
    }

    pub fn fast_pipeline_stage(&self) -> bool {
        self.fast_pipeline_stage
    }

    pub fn fast_ple_stage(&self) -> bool {
        self.fast_ple_stage
    }

    /// Prepares pure-host staging buffers (PLE n-gram ids, embed/PLE gather,
    /// QSA positions/page-tables, metadata) without issuing any CUDA calls or
    /// touching device buffers, so callers can overlap host staging with a peer
    /// payload copy wait before launching the step.
    pub(crate) fn prepare_generation_staging(
        &mut self,
        batch: &[DecodeRequest],
        kind: StepKind,
    ) -> Result<PreparedHostStaging, ExecutorError> {
        self.prepare_generation_staging_with_lookahead(batch, kind, None)
            .map(|(prepared, _)| prepared)
    }

    fn resolve_generation_step_kind(&self, batch: &[DecodeRequest], kind: StepKind) -> StepKind {
        if batch.len() == 1
            && (batch[0].token_count() > self.max_decode_tokens
                || (self.has_gdn
                    && self.c1_shared_recurrent_base.is_some()
                    && kind == StepKind::GenerationPrompt
                    && batch[0].token_count() > MAX_TOKENS))
        {
            StepKind::GenerationPrefill
        } else {
            kind
        }
    }

    fn has_other_pending_c1_shared_recurrent_owner(&self, batch: &[DecodeRequest]) -> bool {
        self.slots.iter().enumerate().any(|(slot_index, slot)| {
            slot.is_pending()
                && (slot.uses_c1_shared_recurrent || slot.recurrent_index >= MAX_TOKENS)
                && !batch
                    .iter()
                    .any(|decode| decode.request.slot_index() == slot_index)
        })
    }

    /// Physical row index in `pool.recurrent` for `(slot_index, recurrent_index)`.
    fn physical_recurrent_row(&self, slot_index: usize, recurrent_index: usize) -> usize {
        if let Some(shared_base) = self.c1_shared_recurrent_base
            && recurrent_index >= MAX_TOKENS
        {
            shared_base + (recurrent_index - MAX_TOKENS)
        } else {
            1 + slot_index * self.recurrent_slot_stride + recurrent_index
        }
    }

    /// Lazily copies `slot_index`'s active committed recurrent row from `c1_shared_recurrent_base`
    /// back to its private row 0 (`1 + slot_index * MAX_TOKENS`) and resets `recurrent_index = 0`.
    fn materialize_c1_shared_recurrent_slot(
        &mut self,
        slot_index: usize,
    ) -> Result<(), ExecutorError> {
        let Some(shared_base) = self.c1_shared_recurrent_base else {
            return Ok(());
        };
        let recurrent_index = self.slots[slot_index].recurrent_index;
        if recurrent_index < MAX_TOKENS {
            return Ok(());
        }
        let src = (shared_base + (recurrent_index - MAX_TOKENS)) * RECURRENT_STATE_ELEMENTS;
        let dst = (1 + slot_index * MAX_TOKENS) * RECURRENT_STATE_ELEMENTS;
        for pool in self.states.iter().filter_map(LayerPools::gdn) {
            self.stream.copy_device_range(
                &pool.recurrent,
                src,
                &pool.recurrent,
                dst,
                RECURRENT_STATE_ELEMENTS,
            )?;
        }
        self.slots[slot_index].recurrent_index = 0;
        Ok(())
    }

    /// Before a `> MAX_TOKENS` decode step writes `c1_shared_recurrent_base`, lazily copy any
    /// other ready slot's retained shared recurrent row back to its private row 0 so zero-copy
    /// solo ownership transfers cleanly across requests.
    fn materialize_other_c1_shared_recurrent_owners(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(), ExecutorError> {
        if self.step_kind.get().is_prefill()
            || self.c1_shared_recurrent_base.is_none()
            || !batch.iter().any(|decode| decode.token_count() > MAX_TOKENS)
        {
            return Ok(());
        }
        for slot_index in 0..self.slots.len() {
            if self.slots[slot_index].recurrent_index >= MAX_TOKENS
                && !self.slots[slot_index].is_pending()
                && !batch
                    .iter()
                    .any(|decode| decode.request.slot_index() == slot_index)
            {
                self.materialize_c1_shared_recurrent_slot(slot_index)?;
            }
        }
        Ok(())
    }

    /// [`Self::prepare_generation_staging`], consuming a pure-CPU
    /// [`PreparedPleAndEmbed`] lookahead when `(request, position,
    /// ngram_context, token_ids)` match 100% identically. Returns
    /// `(prepared, lookahead_hit)`.
    pub(crate) fn prepare_generation_staging_with_lookahead(
        &mut self,
        batch: &[DecodeRequest],
        kind: StepKind,
        lookahead: Option<PreparedPleAndEmbed>,
    ) -> Result<(PreparedHostStaging, bool), ExecutorError> {
        let resolved = self.resolve_generation_step_kind(batch, kind);
        let previous = self.step_kind.replace(resolved);
        let result = self
            .validate_batch(batch)
            .and_then(|()| self.prepare_host_staging_with(batch, lookahead));
        self.step_kind.set(previous);
        result
    }

    /// Pure-CPU lookahead gather of embedding + PLE rows for the next
    /// single-request prefill chunk, touching zero CUDA state and zero pinned
    /// staging buffers so it can run inside `post_launch` while GPU 0 executes
    /// the current chunk (Wave Q16). Returns `Ok(None)` when the hint is not
    /// eligible (e.g. no host embedding table or out-of-range token id), so a
    /// speculative hint never fails the in-flight chunk.
    pub(crate) fn prepare_ple_and_embed_lookahead(
        &self,
        request: Request,
        token_ids: &[i64],
        position_delta: usize,
        ple_context_override: Option<[i64; 2]>,
        kind: StepKind,
    ) -> Result<Option<PreparedPleAndEmbed>, ExecutorError> {
        let slot_index = self.validate_request(request)?;
        if token_ids.is_empty() || token_ids.len() > self.max_flat_rows {
            return Ok(None);
        }
        let Some(table) = self
            .embedding
            .as_ref()
            .zip(self.embed_ref)
            .map(|(host, r)| host.bytes_at(r))
        else {
            return Ok(None);
        };
        let vocab = (table.len() / (HIDDEN_SIZE * 2)) as i64;
        if token_ids.iter().any(|&id| !(0..vocab).contains(&id)) {
            return Ok(None);
        }
        let slot = &self.slots[slot_index];
        let expected_position = slot.position + position_delta as i64;
        let expected_ngram_context = if self.ple.is_some() {
            ple_context_override.unwrap_or(slot.ngram_context)
        } else {
            slot.ngram_context
        };
        let fast_ple = self.fast_ple_stage;
        let prefill_madvise = kind.is_prefill()
            || token_ids.len() > self.max_decode_tokens
            || (self.has_gdn
                && self.c1_shared_recurrent_base.is_some()
                && kind == StepKind::GenerationPrompt
                && token_ids.len() > MAX_TOKENS);
        let mut ple_ids = Vec::new();
        if let Some(ple) = &self.ple {
            ple_ids.reserve(token_ids.len() * ple.host.hash.heads());
            ple.host
                .hash
                .ids_into(token_ids, &expected_ngram_context, &mut ple_ids);
            if !fast_ple {
                ple.host.prefetch(&ple_ids);
            }
        }
        if !fast_ple {
            for &id in token_ids {
                prefetch_embedding_row(table, id);
            }
        }
        let mut embed_bf16 = vec![0u16; token_ids.len() * HIDDEN_SIZE];
        let mut ple_bf16 = self
            .ple
            .as_ref()
            .map(|_| vec![0u16; token_ids.len() * PLE_EMBED]);
        if fast_ple && let Some(pool) = self.ple_pool.as_ref() {
            let ple_arg = self
                .ple
                .as_ref()
                .zip(ple_bf16.as_deref_mut())
                .map(|(ple, ple_out)| (ple.host.as_ref(), ple_ids.as_slice(), ple_out));
            pool.stage_embed_and_ple_parallel(
                token_ids,
                table,
                HIDDEN_SIZE,
                1,
                &mut embed_bf16,
                ple_arg,
                prefill_madvise,
            )
            .map_err(ExecutorError::Ple)?;
        } else {
            for (&id, dst) in token_ids
                .iter()
                .zip(embed_bf16.chunks_exact_mut(HIDDEN_SIZE))
            {
                crate::ple::embed_token_row(table, id, HIDDEN_SIZE, dst);
            }
            if let (Some(ple), Some(ple_out)) = (&self.ple, ple_bf16.as_deref_mut()) {
                if let Some(pool) = self.ple_pool.as_ref() {
                    pool.gather_dequant_parallel_with(
                        ple.host.as_ref(),
                        &ple_ids,
                        ple_out,
                        prefill_madvise,
                    )
                    .map_err(ExecutorError::Ple)?;
                } else {
                    ple.host
                        .gather_dequant_into(&ple_ids, ple_out)
                        .map_err(ExecutorError::Ple)?;
                }
            }
        }
        Ok(Some(PreparedPleAndEmbed {
            request,
            expected_position,
            expected_ngram_context,
            token_ids: token_ids.to_vec(),
            embed_bf16,
            ple_bf16,
        }))
    }

    pub(crate) fn step_generation_prepared_keep_payload(
        &mut self,
        batch: &[DecodeRequest],
        prepared: PreparedHostStaging,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with(
            batch,
            false,
            true,
            StepKind::GenerationDecode,
            Some(prepared),
        )
    }

    pub(crate) fn step_generation_prefill_prepared(
        &mut self,
        batch: &[DecodeRequest],
        prepared: PreparedHostStaging,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with(
            batch,
            true,
            true,
            StepKind::GenerationPrefill,
            Some(prepared),
        )
    }

    pub(crate) fn step_generation_prefill_prepared_keep_payload(
        &mut self,
        batch: &[DecodeRequest],
        prepared: PreparedHostStaging,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with(
            batch,
            false,
            true,
            StepKind::GenerationPrefill,
            Some(prepared),
        )
    }

    /// Generation prefill step running a pure-CPU `post_launch` hook while the
    /// GPU executes (`sync_after_post_launch = false`).
    pub(crate) fn step_generation_prefill_with_post_launch<F>(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        prepared: Option<PreparedHostStaging>,
        mut post_launch: F,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError>
    where
        F: FnMut(&Self) -> Result<(), ExecutorError>,
    {
        self.step_generation_inner_with_post_launch(
            batch,
            download_payload,
            true,
            StepKind::GenerationPrefill,
            prepared,
            false,
            Some(&mut post_launch),
        )
    }

    pub(crate) fn step_generation_prompt_prepared(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
        prepared: PreparedHostStaging,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with(
            batch,
            download_payload,
            download_multi,
            StepKind::GenerationPrompt,
            Some(prepared),
        )
    }

    /// [`Self::step_generation_prompt`] running a pure-CPU `post_launch` hook
    /// while the GPU executes (`sync_after_post_launch = false`).
    pub(crate) fn step_generation_prompt_with_post_launch<F>(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
        prepared: Option<PreparedHostStaging>,
        mut post_launch: F,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError>
    where
        F: FnMut(&Self) -> Result<(), ExecutorError>,
    {
        self.step_generation_inner_with_post_launch(
            batch,
            download_payload,
            download_multi,
            StepKind::GenerationPrompt,
            prepared,
            false,
            Some(&mut post_launch),
        )
    }

    /// Enqueues `wait_prev_copy` + `copy_streams_a_to_peer_staging` on `self.stream`,
    /// then runs `after_copy` BEFORE `synchronize()`, so GPU 0's peer-staging copy stays
    /// queued right behind layer 25 while CPU pre-stages the next chunk (Wave Q14 + Q16 + P2).
    pub(crate) fn step_generation_with_peer_staging_and_post_launch<F, G>(
        &mut self,
        batch: &[DecodeRequest],
        kind: StepKind,
        prepared: Option<PreparedHostStaging>,
        rows: &[(Request, usize)],
        mut wait_prev_copy: F,
        mut after_copy: G,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError>
    where
        F: FnMut(&Self) -> Result<(), ExecutorError>,
        G: FnMut(&Self) -> Result<(), ExecutorError>,
    {
        if !self.has_peer_staging() {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            return Err(ExecutorError::InvalidBatch(
                "peer_staging buffer is not allocated".into(),
            ));
        }
        let mut hook = |exec: &Self| {
            wait_prev_copy(exec)?;
            exec.copy_streams_a_to_peer_staging(rows)?;
            after_copy(exec)
        };
        self.step_generation_inner_with_post_launch(
            batch,
            false,
            true,
            kind,
            prepared,
            true,
            Some(&mut hook),
        )
    }

    fn step_generation_inner(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
        kind: StepKind,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with(batch, download_payload, download_multi, kind, None)
    }

    fn step_generation_inner_with(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
        kind: StepKind,
        prepared: Option<PreparedHostStaging>,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.step_generation_inner_with_post_launch(
            batch,
            download_payload,
            download_multi,
            kind,
            prepared,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_generation_inner_with_post_launch(
        &mut self,
        batch: &[DecodeRequest],
        download_payload: bool,
        download_multi: bool,
        kind: StepKind,
        prepared: Option<PreparedHostStaging>,
        sync_after_post_launch: bool,
        mut extra_post_launch: Option<&mut dyn FnMut(&Self) -> Result<(), ExecutorError>>,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        if !self.pipeline_payload && !self.head_active() {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(ExecutorError::InvalidBatch(
                "generation steps need pipeline_payload or a head".to_owned(),
            ));
        }
        let kind = self.resolve_generation_step_kind(batch, kind);
        let skip_drafter_head = self.mtp_head
            && (self.qwen_prefill_last_logits || self.mtp_prefill_cache_only)
            && kind == StepKind::GenerationPrefill
            && self.skip_prefill_lm_head.get()
            && self.generation_logits.is_none()
            && self.topk_check_logits.is_none();
        self.step_kind.set(kind);
        if download_multi && batch.len() > 1 {
            self.head_last_row_only.set(false);
        }
        let fast_d2h = self.fast_draft_sampling;
        let has_extra_post_launch = extra_post_launch.is_some();
        let batched = batch.len() > 1;
        let all_argmax_rows = self.generation_multi.is_some() || batched;
        let total_rows = batch.iter().map(DecodeRequest::token_count).sum::<usize>();
        let batch_head_compacted =
            batched && self.head_last_row_only_active(batch.len() as u32, total_rows as u32);
        let argmax_len = if batch_head_compacted {
            batch.len()
        } else if all_argmax_rows {
            total_rows
        } else {
            1
        };
        let mut argmax_first = 0usize;
        let timed = if fast_d2h || has_extra_post_launch {
            self.run_timed_with_post_launch(batch, None, prepared, sync_after_post_launch, |exec| {
                if fast_d2h {
                    argmax_first = if batch_head_compacted {
                        0
                    } else if all_argmax_rows {
                        exec.scratch.output_compact[batch[0].request.slot_index()][0]
                    } else {
                        let decode = &batch[0];
                        exec.scratch.output_compact[decode.request.slot_index()]
                            [decode.token_count() - 1]
                    };
                    if let Some(host) = &exec.generation_argmax {
                        exec.stream.copy_to_host_range_len_async(
                            &exec.scratch.head_argmax,
                            argmax_first,
                            host,
                            argmax_len,
                        )?;
                        if exec.head_topk.get()
                            && let Some(topk) = &exec.topk
                        {
                            let any_sampled = batch
                                .iter()
                                .any(|decode| exec.samplers[decode.request.slot_index()].is_some());
                            let (first, len) = (
                                argmax_first * sample::TOP_K_MAX,
                                argmax_len * sample::TOP_K_MAX,
                            );
                            exec.stream.copy_to_host_range_len_async(
                                &topk.logits,
                                first,
                                &topk.host_logits,
                                len,
                            )?;
                            if any_sampled || (exec.mtp_head && exec.mtp_tree.enabled) {
                                exec.stream.copy_to_host_range_len_async(
                                    &topk.ids,
                                    first,
                                    &topk.host_ids,
                                    len,
                                )?;
                            }
                        }
                    }
                    if download_payload && let Some(host) = &exec.generation_payload {
                        let first = exec.scratch.output_compact[batch[0].request.slot_index()][0];
                        exec.stream.copy_to_host_range_len_async(
                            &exec.scratch.streams_a,
                            first * HC_WIDTH,
                            host,
                            total_rows * HC_WIDTH,
                        )?;
                    }
                    if download_multi && let Some(multi) = &exec.generation_multi {
                        let first = exec.scratch.output_compact[batch[0].request.slot_index()][0];
                        exec.stream.copy_to_host_range_len_async(
                            &exec.scratch.streams_a,
                            first * HC_WIDTH,
                            multi,
                            total_rows * HC_WIDTH,
                        )?;
                    }
                }
                if let Some(hook) = extra_post_launch.as_deref_mut() {
                    hook(exec)?;
                }
                Ok(())
            })
        } else {
            self.run_timed_inner_with(batch, None, prepared)
        };
        self.step_kind.set(StepKind::Reference);
        self.skip_prefill_lm_head.set(false);
        self.qsa_skip_ring_write.set(false);
        self.head_last_row_only.set(false);
        self.active_device_input_slot.set(0);
        self.mtp_device_embed.set(false);
        let presence_already_applied = self.head_topk_presence20.replace(false)
            || self.head_topk_batch_presence20.replace(false);
        self.last_step_presence_applied
            .set(presence_already_applied);
        let mut timing = timed?;
        let started = Instant::now();
        if !fast_d2h {
            argmax_first = if batch_head_compacted {
                0
            } else if all_argmax_rows {
                self.scratch.output_compact[batch[0].request.slot_index()][0]
            } else {
                let decode = &batch[0];
                self.scratch.output_compact[decode.request.slot_index()][decode.token_count() - 1]
            };
        }
        let mut argmax_download_seconds = 0.0;
        if !fast_d2h && let Some(host) = &self.generation_argmax {
            let download_started = Instant::now();
            self.stream.copy_to_host_range_len(
                &self.scratch.head_argmax,
                argmax_first,
                host,
                argmax_len,
            )?;
            // A sampled step's candidates cover the same rows as its argmax ids.
            // Greedy --adaptive-mtp steps only need topk.logits for top-1 softmax
            // confidence, avoiding an extra blocking D2H sync for unused topk.ids.
            if self.head_topk.get()
                && let Some(topk) = &self.topk
            {
                let any_sampled = batch
                    .iter()
                    .any(|decode| self.samplers[decode.request.slot_index()].is_some());
                let (first, len) = (
                    argmax_first * sample::TOP_K_MAX,
                    argmax_len * sample::TOP_K_MAX,
                );
                self.stream
                    .copy_to_host_range_len(&topk.logits, first, &topk.host_logits, len)?;
                if any_sampled || (self.mtp_head && self.mtp_tree.enabled) {
                    self.stream
                        .copy_to_host_range_len(&topk.ids, first, &topk.host_ids, len)?;
                }
            }
            argmax_download_seconds = download_started.elapsed().as_secs_f64();
        }
        // Multi-request rows are compact and contiguous. Download each payload
        // kind once, then split the pinned host slice per request below; one
        // request keeps its original copy sequence.
        let mut payload_download_seconds = 0.0;
        // The folded copies land device rows [first(batch[0])..] at host[0..] and
        // each request reads host[first*HC..]: correct only because stage_inputs
        // numbers compact rows from 0.
        debug_assert!(
            !batched || self.scratch.output_compact[batch[0].request.slot_index()][0] == 0,
            "folded downloads assume compact rows start at 0"
        );
        if !fast_d2h
            && batched
            && download_payload
            && let Some(host) = &self.generation_payload
        {
            let download_started = Instant::now();
            let first = self.scratch.output_compact[batch[0].request.slot_index()][0];
            self.stream.copy_to_host_range_len(
                &self.scratch.streams_a,
                first * HC_WIDTH,
                host,
                total_rows * HC_WIDTH,
            )?;
            payload_download_seconds = download_started.elapsed().as_secs_f64();
        }
        let mut multi_download_seconds = 0.0;
        if !fast_d2h
            && batched
            && download_multi
            && let Some(multi) = &self.generation_multi
        {
            let download_started = Instant::now();
            let first = self.scratch.output_compact[batch[0].request.slot_index()][0];
            self.stream.copy_to_host_range_len(
                &self.scratch.streams_a,
                first * HC_WIDTH,
                multi,
                total_rows * HC_WIDTH,
            )?;
            multi_download_seconds = download_started.elapsed().as_secs_f64();
        }
        let mut requests = Vec::with_capacity(batch.len());
        if batch_head_compacted {
            self.scratch.last_step_head_compacted = true;
        }
        for (req_idx, decode) in batch.iter().enumerate() {
            let slot = decode.request.slot_index();
            if batch_head_compacted {
                self.scratch.output_compacted_row[slot] = req_idx;
            }
            let token_count = decode.token_count();
            let mut payload_bf16 = Vec::new();
            if download_payload && let Some(host) = &self.generation_payload {
                let first = self.scratch.output_compact[slot][0];
                let len = token_count * HC_WIDTH;
                if !fast_d2h && !batched {
                    let download_started = Instant::now();
                    self.stream.copy_to_host_range_len(
                        &self.scratch.streams_a,
                        first * HC_WIDTH,
                        host,
                        len,
                    )?;
                    payload_download_seconds += download_started.elapsed().as_secs_f64();
                }
                payload_bf16
                    .extend_from_slice(&host.as_slice()?[first * HC_WIDTH..first * HC_WIDTH + len]);
            }
            // MTP (docs/mtp.md): every row's argmax verifies drafts, and the
            // pre-mixer multi rows in streams_a feed the drafter.
            let mut argmax = Vec::new();
            let mut multi_bf16 = Vec::new();
            if let (Some(ids), Some(multi)) = (&self.generation_argmax, &self.generation_multi) {
                if batch_head_compacted {
                    argmax.resize(token_count, 0);
                    argmax[token_count - 1] = ids.as_slice()?[req_idx];
                } else {
                    let first = self.scratch.output_compact[slot][0];
                    argmax.extend_from_slice(
                        &ids.as_slice()?[first - argmax_first..first - argmax_first + token_count],
                    );
                    let len = token_count * HC_WIDTH;
                    if !fast_d2h && download_multi && !batched {
                        let download_started = Instant::now();
                        self.stream.copy_to_host_range_len(
                            &self.scratch.streams_a,
                            first * HC_WIDTH,
                            multi,
                            len,
                        )?;
                        multi_download_seconds += download_started.elapsed().as_secs_f64();
                    }
                    if download_multi {
                        multi_bf16.extend_from_slice(
                            &multi.as_slice()?[first * HC_WIDTH..first * HC_WIDTH + len],
                        );
                    }
                }
            }
            // Near-tie margins (docs/mtp.md): full-logits download + host
            // top-2 scan, only with head_margins (diagnostic mode).
            let mut margins = Vec::new();
            if let Some(logits) = &self.generation_logits {
                // Prefill emits only its last row, so only that row's logits
                // come down (80 full rows cost ~70 ms per chunk).
                let rows = if self.slots[slot].pending_kind()?.is_prefill() {
                    1
                } else {
                    token_count
                };
                let first = self.scratch.output_compact[slot][token_count - rows];
                let len = rows * VOCAB_SIZE;
                self.stream.copy_to_host_range_len(
                    &self.scratch.head_logits,
                    first * VOCAB_SIZE,
                    logits,
                    len,
                )?;
                margins = logits.as_slice()?[..len]
                    .as_chunks::<VOCAB_SIZE>()
                    .0
                    .iter()
                    .map(|row| top2_margin(row))
                    .collect();
            }
            let mut next_token = if let Some(last) = argmax.last() {
                Some(*last)
            } else if let Some(host) = &self.generation_argmax {
                if batch_head_compacted {
                    Some(host.as_slice()?[req_idx])
                } else {
                    let compact = self.scratch.output_compact[slot][token_count - 1];
                    Some(host.as_slice()?[compact - argmax_first])
                }
            } else {
                None
            };
            // A sampled request's tokens replace its argmax ids here, the one
            // place every token source reads them from (docs/sampling.md).
            let mut proposal = None;
            let mut draft_confidence = None;
            if !skip_drafter_head
                && let (Some(sampler), Some(greedy), Some(topk)) =
                    (&self.samplers[slot], &self.generation_argmax, &self.topk)
            {
                let prefill = self.slots[slot].pending_kind()?.is_prefill();
                // Prefill emits only its last row; so does a step without multi rows,
                // and only a drafter step's last row is ever a draft.
                let rows = if self.active_tree_step.get().is_some() {
                    token_count
                } else if prefill || argmax.is_empty() || self.mtp_head {
                    1
                } else {
                    token_count
                };
                let first = token_count - rows;
                let row = if batch_head_compacted {
                    req_idx
                } else {
                    self.scratch.output_compact[slot][first] - argmax_first
                };
                let candidates = row * sample::TOP_K_MAX..(row + rows) * sample::TOP_K_MAX;
                let (logits, ids) = (
                    &topk.host_logits.as_slice()?[candidates.clone()],
                    &topk.host_ids.as_slice()?[candidates],
                );
                if self.topk_check_logits.is_some() {
                    self.check_topk(slot, first, rows, logits, ids)?;
                }
                let sampled = if self.active_tree_step.get().is_some() {
                    // Tree verify (`verify_tree_sampled`) and frontier tree drafting read
                    // raw argmax + topk candidates directly from `topk.host_{logits,ids}`.
                    greedy.as_slice()?[row..row + rows].to_vec()
                } else if self.mtp_head {
                    // A drafter row at position p holds the target's hidden row of p and
                    // the token at p + 1, so it drafts the token at p + 2: the index the
                    // target's verify row draws that token at.
                    let (logits, ids) = self.draft_candidates(logits, ids);
                    proposal = sample::draft(
                        &logits,
                        &ids,
                        sampler.sampling(),
                        (self.slots[slot].position + token_count as i64 + 2) as u64,
                    );
                    if self.draft_confidence {
                        draft_confidence =
                            Some(proposal.as_ref().map_or(0.0, sample::Proposal::drawn_prob));
                    }
                    vec![
                        proposal
                            .as_ref()
                            .map_or(greedy.as_slice()?[row], |p| p.token),
                    ]
                } else {
                    // Row r's input sits at absolute index position + 1 + r; it yields the
                    // next one.
                    sampler.rows_with_presence_applied(
                        logits,
                        ids,
                        &greedy.as_slice()?[row..row + rows],
                        &self.slots[slot].step_tokens[..token_count],
                        (self.slots[slot].position + 1) as u64,
                        first,
                        presence_already_applied,
                    )
                };
                next_token = sampled.last().copied();
                if !argmax.is_empty() {
                    argmax[first..].copy_from_slice(&sampled);
                }
            }
            requests.push(GenerationRequestOutput {
                request: decode.request,
                payload_bf16,
                next_token,
                argmax,
                multi_bf16,
                margins,
                proposal,
                draft_confidence,
            });
        }
        timing.output_download_seconds = started.elapsed().as_secs_f64();
        timing.argmax_download_seconds = argmax_download_seconds;
        timing.payload_download_seconds = payload_download_seconds;
        timing.multi_download_seconds = multi_download_seconds;
        Ok((GenerationStepOutput { requests }, timing))
    }

    /// `head_topk_check`: `lm_topk`'s candidates for `rows` head rows of
    /// `slot`, starting at its step row `first`, against a host sort of
    /// the same logits rows.
    fn check_topk(
        &self,
        slot: usize,
        first: usize,
        rows: usize,
        logits: &[f32],
        ids: &[i32],
    ) -> Result<(), ExecutorError> {
        let host = self
            .topk_check_logits
            .as_ref()
            .expect("checked by the caller");
        for row in 0..rows {
            let compact = self.scratch.output_compact[slot][first + row];
            self.stream.copy_to_host_range_len(
                &self.scratch.head_logits,
                compact * VOCAB_SIZE,
                host,
                VOCAB_SIZE,
            )?;
            let values: Vec<f32> = host.as_slice()?[..VOCAB_SIZE]
                .iter()
                .map(|bits| e1::bf16_to_f32(*bits))
                .collect();
            let got = row * sample::TOP_K_MAX..(row + 1) * sample::TOP_K_MAX;
            let (got_logits, got_ids) = (&logits[got.clone()], &ids[got]);
            let matches = sample::candidates_match(&values, got_logits, got_ids);
            if !matches {
                return Err(ExecutorError::InvalidBatch(format!(
                    "lm_topk disagrees with a host sort of its logits row (slot {slot}, step row \
                     {}): kernel ids {got_ids:?}, logits {got_logits:?}",
                    first + row
                )));
            }
        }
        Ok(())
    }

    /// Device-to-device PP payload staging (docs/perf-step.md): copies
    /// `source`'s materialized payload rows for `source_request` (left in
    /// its `scratch.streams_a` by `step_generation_timed_keep_payload`)
    /// into this executor's `scratch.inputs` with `cuMemcpyPeerAsync` on
    /// this stream. The destination rows start at compact row 0, so the
    /// next step here must stage this payload's request first (the
    /// two-rank generator always steps a single request). Stage that step
    /// with `DecodeRequest::device_inputs`; its other uploads and the
    /// staging uploads stay on this stream after the copy, so no extra
    /// cross-stream wait is needed once the source step has completed
    /// (generation steps synchronize before returning). Peer access must
    /// already be enabled between the contexts.
    pub fn copy_peer_payload_into_inputs<'src>(
        &self,
        source: &Layer0Executor<'src>,
        source_request: Request,
        tokens: usize,
        timed: bool,
    ) -> Result<Option<PeerCopyEvents<'ctx>>, ExecutorError> {
        let limit = self.max_flat_rows.min(source.max_flat_rows);
        if !source.pipeline_payload || !(1..=limit).contains(&tokens) {
            return Err(ExecutorError::InvalidBatch(format!(
                "peer payload staging needs a pipeline_payload source and 1..={limit} tokens"
            )));
        }
        let slot = source_request.slot_index();
        let first = source.scratch.output_compact[slot][0];
        let start = timed.then(|| self.stream.record_event()).transpose()?;
        self.stream.copy_peer_range(
            &source.scratch.streams_a,
            source.context,
            first * HC_WIDTH,
            &self.scratch.inputs,
            0,
            tokens * HC_WIDTH,
        )?;
        let events = match start {
            Some(start) => Some(PeerCopyEvents {
                start,
                end: self.stream.record_event()?,
            }),
            None => None,
        };
        Ok(events)
    }

    /// Multi-request form of [`Self::copy_peer_payload_into_inputs`] for
    /// batched decode (Unit GGG): `rows` lists `(source request, tokens)`
    /// in the destination batch's order. Each request's payload rows are
    /// copied from the source's `scratch.streams_a` (at the compact rows
    /// its last generation step wrote) to this executor's `scratch.inputs`
    /// at the cumulative compact offset the destination batch's staging
    /// assigns the same position. The destination step must present its
    /// requests in this same order with the same token counts, all with
    /// `DecodeRequest::device_inputs`.
    pub fn copy_peer_payload_into_inputs_batch<'src>(
        &self,
        source: &Layer0Executor<'src>,
        rows: &[(Request, usize)],
        timed: bool,
    ) -> Result<Option<PeerCopyEvents<'ctx>>, ExecutorError> {
        let total: usize = rows.iter().map(|(_, tokens)| *tokens).sum();
        let limit = self.max_flat_rows.min(source.max_flat_rows);
        if !source.pipeline_payload
            || rows.is_empty()
            || total > limit
            || rows.iter().any(|(_, tokens)| *tokens == 0)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched peer payload staging needs a pipeline_payload source and \
                 1..={limit} flattened rows in nonempty requests"
            )));
        }
        if total * HC_WIDTH > self.scratch.inputs.len() {
            return Err(ExecutorError::InvalidBatch(
                "batched peer payload destination exceeds the inputs buffer".into(),
            ));
        }
        // Bounds-check every source range before enqueueing any copy, so a
        // rejected batch leaves the destination stream untouched.
        for (source_request, tokens) in rows {
            let first = source.scratch.output_compact[source_request.slot_index()][0];
            if (first + tokens) * HC_WIDTH > source.scratch.streams_a.len() {
                return Err(ExecutorError::InvalidBatch(
                    "batched peer payload source range exceeds the payload buffer".into(),
                ));
            }
        }
        let start = timed.then(|| self.stream.record_event()).transpose()?;
        let mut destination = 0usize;
        for (source_request, tokens) in rows {
            let first = source.scratch.output_compact[source_request.slot_index()][0];
            self.stream.copy_peer_range(
                &source.scratch.streams_a,
                source.context,
                first * HC_WIDTH,
                &self.scratch.inputs,
                destination * HC_WIDTH,
                tokens * HC_WIDTH,
            )?;
            destination += tokens;
        }
        let events = match start {
            Some(start) => Some(PeerCopyEvents {
                start,
                end: self.stream.record_event()?,
            }),
            None => None,
        };
        Ok(events)
    }

    pub(crate) fn peer_payload_handle(
        &self,
        source_request: Request,
        tokens: usize,
    ) -> Result<PeerPayloadHandle, ExecutorError> {
        let limit = self.max_flat_rows;
        if !self.pipeline_payload || !(1..=limit).contains(&tokens) {
            return Err(ExecutorError::InvalidBatch(format!(
                "peer payload staging needs a pipeline_payload source and 1..={limit} tokens"
            )));
        }
        let first = self.scratch.output_compact[source_request.slot_index()][0];
        if (first + tokens) * HC_WIDTH > self.scratch.streams_a.len() {
            return Err(ExecutorError::InvalidBatch(
                "peer payload source range exceeds the payload buffer".into(),
            ));
        }
        let byte_offset = first
            .checked_mul(HC_WIDTH * 2)
            .ok_or_else(|| ExecutorError::InvalidBatch("peer payload offset overflow".into()))?;
        let source = self
            .scratch
            .streams_a
            .raw_address()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| ExecutorError::InvalidBatch("peer payload address overflow".into()))?;
        Ok(PeerPayloadHandle {
            source,
            source_context: self.context.raw_handle(),
        })
    }

    pub(crate) fn has_peer_staging(&self) -> bool {
        self.scratch.peer_staging.is_some()
    }

    #[cfg(test)]
    pub(crate) fn peer_staging_raw_address(&self) -> Option<u64> {
        self.scratch
            .peer_staging
            .as_ref()
            .map(DeviceBuffer::raw_address)
    }

    #[cfg(test)]
    pub(crate) fn streams_a_raw_address(&self) -> u64 {
        self.scratch.streams_a.raw_address()
    }

    pub(crate) fn copy_streams_a_to_peer_staging(
        &self,
        rows: &[(Request, usize)],
    ) -> Result<(), ExecutorError> {
        let Some(peer_staging) = &self.scratch.peer_staging else {
            return Err(ExecutorError::InvalidBatch(
                "peer_staging buffer is not allocated".into(),
            ));
        };
        let limit = self.max_flat_rows;
        if !self.pipeline_payload || rows.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "peer_staging copy needs a pipeline_payload source and nonempty rows".into(),
            ));
        }
        let mut total_rows = 0usize;
        let mut ranges = Vec::with_capacity(rows.len());
        for &(request, tokens) in rows {
            let slot = self.validate_request(request)?;
            if !(1..=limit).contains(&tokens) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "peer_staging copy needs 1..={limit} tokens per request"
                )));
            }
            let first = self.scratch.output_compact[slot][0];
            let src_end = first
                .checked_add(tokens)
                .and_then(|end| end.checked_mul(HC_WIDTH))
                .ok_or_else(|| {
                    ExecutorError::InvalidBatch("peer_staging source overflow".into())
                })?;
            if src_end > self.scratch.streams_a.len() {
                return Err(ExecutorError::InvalidBatch(
                    "peer_staging source range exceeds the payload buffer".into(),
                ));
            }
            let dst_row = total_rows;
            total_rows = total_rows
                .checked_add(tokens)
                .ok_or_else(|| ExecutorError::InvalidBatch("peer_staging row overflow".into()))?;
            ranges.push((first, dst_row, tokens));
        }
        let dst_elems = total_rows
            .checked_mul(HC_WIDTH)
            .ok_or_else(|| ExecutorError::InvalidBatch("peer_staging size overflow".into()))?;
        if total_rows > limit || dst_elems > peer_staging.len() {
            return Err(ExecutorError::InvalidBatch(
                "peer_staging destination range exceeds the staging buffer".into(),
            ));
        }
        for (src_row, dst_row, tokens) in ranges {
            self.stream.copy_device_range(
                &self.scratch.streams_a,
                src_row * HC_WIDTH,
                peer_staging,
                dst_row * HC_WIDTH,
                tokens * HC_WIDTH,
            )?;
        }
        Ok(())
    }

    pub(crate) fn peer_staging_handle(
        &self,
        row_offset: usize,
        tokens: usize,
    ) -> Result<PeerPayloadHandle, ExecutorError> {
        let Some(peer_staging) = &self.scratch.peer_staging else {
            return Err(ExecutorError::InvalidBatch(
                "peer_staging buffer is not allocated".into(),
            ));
        };
        let limit = self.max_flat_rows;
        if !self.pipeline_payload || !(1..=limit).contains(&tokens) {
            return Err(ExecutorError::InvalidBatch(format!(
                "peer_staging handle needs a pipeline_payload source and 1..={limit} tokens"
            )));
        }
        let end_elems = row_offset
            .checked_add(tokens)
            .and_then(|end| end.checked_mul(HC_WIDTH))
            .ok_or_else(|| ExecutorError::InvalidBatch("peer_staging range overflow".into()))?;
        if end_elems > peer_staging.len() {
            return Err(ExecutorError::InvalidBatch(
                "peer_staging range exceeds the staging buffer".into(),
            ));
        }
        let byte_offset = row_offset
            .checked_mul(HC_WIDTH * 2)
            .ok_or_else(|| ExecutorError::InvalidBatch("peer_staging offset overflow".into()))?;
        let source = peer_staging
            .raw_address()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| ExecutorError::InvalidBatch("peer_staging address overflow".into()))?;
        Ok(PeerPayloadHandle {
            source,
            source_context: self.context.raw_handle(),
        })
    }

    pub(crate) fn wait_for_peer_payload(&self, event: usize) -> Result<(), ExecutorError> {
        self.stream.wait_event_raw(event)?;
        Ok(())
    }

    pub(crate) fn copy_peer_payload_handle_into_inputs(
        &self,
        payload: PeerPayloadHandle,
        tokens: usize,
        timed: bool,
    ) -> Result<OverlapPeerCopy<'ctx>, ExecutorError> {
        let start = timed.then(|| self.stream.record_event()).transpose()?;
        self.stream.copy_peer_raw(
            payload.source,
            payload.source_context,
            &self.scratch.inputs,
            0,
            tokens * HC_WIDTH,
        )?;
        Ok(OverlapPeerCopy {
            start,
            end: self.stream.record_event()?,
        })
    }

    /// [`Self::copy_peer_payload_into_inputs_batch`] from raw handles a
    /// worker thread may hold: the same copies, each request's rows at the
    /// cumulative compact offset, then one completion event.
    pub(crate) fn copy_peer_payload_handles_into_inputs(
        &self,
        rows: &[(PeerPayloadHandle, usize)],
        timed: bool,
    ) -> Result<OverlapPeerCopy<'ctx>, ExecutorError> {
        let total: usize = rows.iter().map(|(_, tokens)| *tokens).sum();
        if rows.is_empty() || total * HC_WIDTH > self.scratch.inputs.len() {
            return Err(ExecutorError::InvalidBatch(
                "batched peer payload destination exceeds the inputs buffer".into(),
            ));
        }
        let start = timed.then(|| self.stream.record_event()).transpose()?;
        let mut destination = 0usize;
        for (payload, tokens) in rows {
            self.stream.copy_peer_raw(
                payload.source,
                payload.source_context,
                &self.scratch.inputs,
                destination * HC_WIDTH,
                tokens * HC_WIDTH,
            )?;
            destination += tokens;
        }
        Ok(OverlapPeerCopy {
            start,
            end: self.stream.record_event()?,
        })
    }

    pub(crate) fn has_peer_async_dma(&self) -> bool {
        self.peer_dma.is_some() && self.scratch.peer_recv_staging.is_some()
    }

    pub(crate) fn has_mtp_embed_async_dma(&self) -> bool {
        self.mtp_embed_dma.is_some() && self.scratch.mtp_embed_device.is_some()
    }

    pub(crate) fn record_stream_event(&self) -> Result<Event<'ctx>, ExecutorError> {
        Ok(self.stream.record_event()?)
    }

    pub(crate) fn set_active_device_input_slot(&self, slot: usize) {
        self.active_device_input_slot.set(slot);
    }

    fn device_input_streams_arg(&self) -> KernelArg<'ctx, '_> {
        if self.active_device_input_slot.get() == 1 {
            self.scratch
                .peer_recv_staging
                .as_ref()
                .expect("validated peer_recv_staging for slot 1")
                .as_arg()
        } else {
            self.scratch.inputs.as_arg()
        }
    }

    /// Wave P2: enqueues `cuMemcpyPeerAsync` on GPU 1's dedicated `peer_dma.stream`
    /// into receive slot `0` (`scratch.inputs`) or `1` (`scratch.peer_recv_staging`),
    /// optionally waiting on a Rank-0 completion event (`wait_event`) first.
    pub(crate) fn copy_peer_payload_handles_into_slot_async(
        &self,
        wait_event: Option<usize>,
        slot: usize,
        rows: &[(PeerPayloadHandle, usize)],
        timed: bool,
    ) -> Result<OverlapPeerCopy<'ctx>, ExecutorError> {
        let Some(dma) = &self.peer_dma else {
            return Err(ExecutorError::InvalidBatch(
                "peer async DMA stream is not allocated".into(),
            ));
        };
        let destination_buf = match slot {
            0 => &self.scratch.inputs,
            1 => self.scratch.peer_recv_staging.as_ref().ok_or_else(|| {
                ExecutorError::InvalidBatch("peer_recv_staging buffer is not allocated".into())
            })?,
            _ => {
                return Err(ExecutorError::InvalidBatch(format!(
                    "peer receive slot must be 0 or 1, got {slot}"
                )));
            }
        };
        let total: usize = rows.iter().map(|(_, tokens)| *tokens).sum();
        if rows.is_empty() || total * HC_WIDTH > destination_buf.len() {
            return Err(ExecutorError::InvalidBatch(
                "batched peer payload destination exceeds the receive slot buffer".into(),
            ));
        }
        if let Some(event) = wait_event {
            dma.stream.wait_event_raw(event)?;
        }
        let start = timed.then(|| dma.stream.record_event()).transpose()?;
        let mut destination = 0usize;
        for (payload, tokens) in rows {
            dma.stream.copy_peer_raw(
                payload.source,
                payload.source_context,
                destination_buf,
                destination * HC_WIDTH,
                tokens * HC_WIDTH,
            )?;
            destination += tokens;
        }
        Ok(OverlapPeerCopy {
            start,
            end: dma.stream.record_event()?,
        })
    }

    /// Wave P2: pre-enqueues the next chunk's P2P DMA copy onto `peer_dma.stream`
    /// into receive `slot` (`0` or `1`) and stores its completion handle until
    /// consumed by [`Self::take_preloaded_peer_payload`].
    pub(crate) fn preload_peer_payload_async(
        &self,
        wait_event: Option<usize>,
        slot: usize,
        rows: &[(PeerPayloadHandle, usize)],
        timed: bool,
    ) -> Result<(), ExecutorError> {
        let Some(dma) = &self.peer_dma else {
            return Err(ExecutorError::InvalidBatch(
                "peer async DMA stream is not allocated".into(),
            ));
        };
        if dma.preloaded.borrow().is_some() {
            return Err(ExecutorError::InvalidBatch(
                "peer async DMA already has a preloaded chunk pending".into(),
            ));
        }
        let copy = self.copy_peer_payload_handles_into_slot_async(wait_event, slot, rows, timed)?;
        let expected_rows = rows
            .iter()
            .map(|(h, tokens)| (h.source, h.source_context, *tokens))
            .collect();
        *dma.preloaded.borrow_mut() = Some(PreloadedPeerCopy {
            slot,
            copy,
            rows: expected_rows,
        });
        Ok(())
    }

    /// Wave P2: takes a previously preloaded P2P DMA copy if present, verifying
    /// exact handle/length match against `rows`.
    pub(crate) fn take_preloaded_peer_payload(
        &self,
        rows: &[(PeerPayloadHandle, usize)],
    ) -> Result<Option<(usize, OverlapPeerCopy<'ctx>)>, ExecutorError> {
        let Some(dma) = &self.peer_dma else {
            return Ok(None);
        };
        let Some(preloaded) = dma.preloaded.borrow_mut().take() else {
            return Ok(None);
        };
        let expected: Vec<(u64, usize, usize)> = rows
            .iter()
            .map(|(h, tokens)| (h.source, h.source_context, *tokens))
            .collect();
        if preloaded.rows != expected {
            let _ = dma.stream.synchronize();
            return Err(ExecutorError::InvalidBatch(
                "preloaded peer payload does not match scheduled rank-1 job".into(),
            ));
        }
        Ok(Some((preloaded.slot, preloaded.copy)))
    }

    /// Orders GPU 1's main compute stream after an async P2P copy's completion event.
    pub(crate) fn wait_peer_copy_on_compute_stream(
        &self,
        copy: &OverlapPeerCopy<'ctx>,
    ) -> Result<(), ExecutorError> {
        self.stream.wait_event(&copy.end)?;
        Ok(())
    }

    /// Synchronizes `peer_dma.stream` and drops any unconsumed preloaded copy
    /// (called on errors, cancellation, and reset so no dangling reads remain).
    pub(crate) fn drain_peer_async_dma(&self) -> Result<(), ExecutorError> {
        if let Some(dma) = &self.peer_dma {
            let _ = dma.preloaded.borrow_mut().take();
            dma.stream.synchronize()?;
        }
        Ok(())
    }

    /// Wave P2: populates `mtp_embed_dma.pinned` via `write_fn` (returning the
    /// number of contiguous rows to upload) and immediately enqueues an async H2D
    /// copy onto `mtp_embed_dma.stream` into `scratch.mtp_embed_device`.
    pub(crate) fn stage_mtp_embed_pinned_async<F>(&self, write_fn: F) -> Result<(), ExecutorError>
    where
        F: FnOnce(&mut [u16]) -> Result<usize, ExecutorError>,
    {
        let (Some(dma), Some(device)) = (&self.mtp_embed_dma, &self.scratch.mtp_embed_device)
        else {
            return Err(ExecutorError::InvalidBatch(
                "MTP embed async DMA is not allocated".into(),
            ));
        };
        if let Some(prev) = dma.pending_event.borrow_mut().take() {
            prev.synchronize()?;
        }
        let upload_rows = {
            let mut pinned = dma.pinned.borrow_mut();
            let slice = pinned.as_mut_slice()?;
            write_fn(slice)?
        };
        if upload_rows > self.max_flat_rows {
            return Err(ExecutorError::InvalidBatch(format!(
                "MTP embed async upload rows {upload_rows} exceeds max_flat_rows {}",
                self.max_flat_rows
            )));
        }
        if upload_rows > 0 {
            let pinned = dma.pinned.borrow();
            dma.stream
                .copy_from_host_prefix_async(&pinned, device, upload_rows * HIDDEN_SIZE)?;
            *dma.pending_event.borrow_mut() = Some(dma.stream.record_event()?);
        }
        Ok(())
    }

    /// Wave P2: orders the drafter compute stream after any in-flight async MTP
    /// embed prefix H2D, writes any missing final-chunk rows into `tail_pinned` via
    /// `write_tails` (which returns each row's destination index in `mtp_embed_device`),
    /// and uploads only those tail rows on `self.stream`.
    pub(crate) fn finalize_mtp_embed_device_async<F>(
        &self,
        write_tails: F,
    ) -> Result<(), ExecutorError>
    where
        F: FnOnce(&mut [u16]) -> Result<Vec<usize>, ExecutorError>,
    {
        let (Some(dma), Some(device)) = (&self.mtp_embed_dma, &self.scratch.mtp_embed_device)
        else {
            return Err(ExecutorError::InvalidBatch(
                "MTP embed async DMA is not allocated".into(),
            ));
        };
        let dst_rows = {
            let mut tail_buf = dma.tail_pinned.borrow_mut();
            let tail = tail_buf.as_mut_slice()?;
            write_tails(tail)?
        };
        if dst_rows.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "MTP embed final-row upload count {} exceeds MAX_REQUESTS ({MAX_REQUESTS})",
                dst_rows.len()
            )));
        }
        for &dst_row in &dst_rows {
            if dst_row >= self.max_flat_rows {
                return Err(ExecutorError::InvalidBatch(format!(
                    "MTP embed destination row {dst_row} exceeds max_flat_rows {}",
                    self.max_flat_rows
                )));
            }
        }
        if let Some(ev) = dma.pending_event.borrow().as_ref() {
            self.stream.wait_event(ev)?;
        }
        if !dst_rows.is_empty() {
            let tail_buf = dma.tail_pinned.borrow();
            for (tail_idx, &dst_row) in dst_rows.iter().enumerate() {
                self.stream.copy_from_host_subrange_async(
                    &tail_buf,
                    tail_idx * HIDDEN_SIZE,
                    device,
                    dst_row * HIDDEN_SIZE,
                    HIDDEN_SIZE,
                )?;
            }
        }
        Ok(())
    }

    /// Reclaims the completed MTP embed async H2D event and pinned host buffer
    /// once the drafter step has synchronized past it.
    pub(crate) fn reclaim_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        if let Some(dma) = &self.mtp_embed_dma
            && let Some(ev) = dma.pending_event.borrow_mut().take()
        {
            ev.synchronize()?;
        }
        Ok(())
    }

    /// Synchronizes both `mtp_embed_dma.stream` and `self.stream`, drops any
    /// pending event, and clears `mtp_device_embed` (for error/reset cleanup so
    /// neither `pinned` nor `tail_pinned` remains `HostInFlight`).
    pub(crate) fn drain_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        self.mtp_device_embed.set(false);
        if let Some(dma) = &self.mtp_embed_dma {
            let _ = dma.pending_event.borrow_mut().take();
            let dma_res = dma.stream.synchronize();
            let main_res = self.stream.synchronize();
            dma_res?;
            main_res?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn peer_recv_staging_raw_address(&self) -> Option<u64> {
        self.scratch
            .peer_recv_staging
            .as_ref()
            .map(DeviceBuffer::raw_address)
    }

    #[cfg(test)]
    pub(crate) fn peer_dma_stream_raw_handle(&self) -> Option<usize> {
        self.peer_dma.as_ref().map(|dma| dma.stream.raw_handle())
    }

    #[cfg(test)]
    pub(crate) fn mtp_embed_device_raw_address(&self) -> Option<u64> {
        self.scratch
            .mtp_embed_device
            .as_ref()
            .map(DeviceBuffer::raw_address)
    }

    #[cfg(test)]
    pub(crate) fn mtp_embed_dma_stream_raw_handle(&self) -> Option<usize> {
        self.mtp_embed_dma
            .as_ref()
            .map(|dma| dma.stream.raw_handle())
    }

    #[cfg(test)]
    pub(crate) fn has_preloaded_peer_payload(&self) -> bool {
        self.peer_dma
            .as_ref()
            .is_some_and(|dma| dma.preloaded.borrow().is_some())
    }

    pub fn bench_step(&mut self, batch: &[DecodeRequest]) -> Result<StepTiming, ExecutorError> {
        self.run_timed(batch)
    }

    /// Timing-only generation decode step, without output downloads or
    /// reference-only snapshot copies. The caller commits the accepted rows.
    pub fn bench_step_generation(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<StepTiming, ExecutorError> {
        self.step_kind.set(StepKind::GenerationDecode);
        let result = self.run_timed(batch);
        self.step_kind.set(StepKind::Reference);
        result
    }

    /// Timing-only generation prefill step: one request of
    /// `MAX_TOKENS + 1..=MAX_STEP_TOKENS` rows through the same
    /// `StepKind::GenerationPrefill` path `sm80-generate` uses (eager, final-state-only
    /// GDN/PLE writes, deferred QSA ring write, no snapshot copies), but
    /// without the payload/argmax downloads of
    /// [`Self::step_generation_timed`]. The caller commits the whole
    /// chunk (`commit(request, tokens - 1)`), as generation prefill does.
    pub fn bench_step_prefill(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<StepTiming, ExecutorError> {
        if batch.len() != 1 || batch[0].token_count() <= self.max_decode_tokens {
            return Err(ExecutorError::InvalidBatch(format!(
                "prefill bench steps need one request of {}..={} rows",
                self.max_decode_tokens + 1,
                self.max_flat_rows
            )));
        }
        self.step_kind.set(StepKind::GenerationPrefill);
        let result = self.run_timed(batch);
        self.step_kind.set(StepKind::Reference);
        result
    }

    /// Capture-only step where every layer after the first takes `injections`
    /// (streams and per-token pending) instead of the previous layer's outputs.
    /// Always eager: never captured into or replayed from a CUDA graph, so the
    /// normal step and its graph buckets are unchanged.
    pub fn step_isolated_timed(
        &mut self,
        batch: &[DecodeRequest],
        injections: &[LayerInjection],
    ) -> Result<(StepOutput, StepTiming), ExecutorError> {
        let mut timing = self.run_timed_inner(batch, Some(injections))?;
        let started = Instant::now();
        let output = self.collect_outputs(batch)?;
        timing.output_download_seconds = started.elapsed().as_secs_f64();
        Ok((output, timing))
    }

    fn run_timed(&mut self, batch: &[DecodeRequest]) -> Result<StepTiming, ExecutorError> {
        self.run_timed_inner(batch, None)
    }

    fn run_timed_inner(
        &mut self,
        batch: &[DecodeRequest],
        injections: Option<&[LayerInjection]>,
    ) -> Result<StepTiming, ExecutorError> {
        self.run_timed_inner_with(batch, injections, None)
    }

    fn run_timed_inner_with(
        &mut self,
        batch: &[DecodeRequest],
        injections: Option<&[LayerInjection]>,
        prepared: Option<PreparedHostStaging>,
    ) -> Result<StepTiming, ExecutorError> {
        self.run_timed_with_post_launch(batch, injections, prepared, false, |_| Ok(()))
    }

    /// Hint from the serving engine that the next generation prefill chunk is non-final
    /// so `--qwen-prefill-last-logits` can skip `lm_head` + `lm_argmax`/`lm_topk` entirely.
    /// Automatically cleared after each step.
    pub fn set_skip_prefill_lm_head(&self, skip: bool) {
        self.skip_prefill_lm_head.set(skip);
    }

    /// Hint from the MTP drafter that the next non-prefill step must skip writing
    /// `caches.ring` (`qsa_index_prep` `WRITE_RING = False`, with no `qsa_ring_snapshot_k8`
    /// or `qsa_index_ring_write`). Automatically cleared after each step.
    pub(crate) fn set_qsa_skip_ring_write(&self, skip: bool) {
        self.qsa_skip_ring_write.set(skip);
    }

    /// Hint from the MTP drafter that the next single-request non-prefill absorb only
    /// consumes the last row's head outputs (`streams_a`, `head_argmax`, `topk`), so
    /// `launch_final_head` can slice `top_hc_mixer` + `draft_head` + `lm_argmax`/`lm_topk`
    /// to row `tokens - 1` (Wave D2). Automatically cleared after each step.
    pub(crate) fn set_head_last_row_only(&self, last_row_only: bool) {
        self.head_last_row_only.set(last_row_only);
    }

    fn head_last_row_only_active(&self, batch: u32, tokens: u32) -> bool {
        if !self.head_last_row_only.get()
            || !self.mtp_head
            || !self.fast_draft_sampling
            || self.skip_prefill_lm_head.get()
            || self.generation_logits.is_some()
            || self.topk_check_logits.is_some()
        {
            return false;
        }
        if batch <= 1 {
            tokens > 1
        } else {
            self.mtp_batch_fast
                && tokens > batch
                && self
                    .topk_cuda
                    .as_ref()
                    .is_some_and(topk_cuda::TopkCudaBackend::has_gather_last_rows)
        }
    }

    fn use_topk20_for_batch(&self, batch: &[DecodeRequest]) -> bool {
        if !self.head_topk.get()
            || !self.fast_draft_sampling
            || self.topk_check_logits.is_some()
            || !self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_topk20)
        {
            return false;
        }
        let tokens: u32 = batch.iter().map(|decode| decode.token_count() as u32).sum();
        let batch_len = batch.len() as u32;
        let head_tokens = if self.head_last_row_only_active(batch_len, tokens) {
            batch_len
        } else {
            tokens
        };
        if topk_cuda::TopkCudaBackend::splits_for_step(head_tokens, self.head_vocab_rows())
            .is_none()
        {
            return false;
        }
        let mut any_sampled = false;
        for decode in batch {
            if let Some(sampler) = &self.samplers[decode.request.slot_index()] {
                any_sampled = true;
                if !sampler
                    .sampling()
                    .fits_topk_fast(topk_cuda::TOPK_FAST as u32, self.mtp_head)
                {
                    return false;
                }
            }
        }
        any_sampled
    }

    fn use_presence_topk20_for_batch(&self, batch: &[DecodeRequest]) -> bool {
        if !self.fast_presence_topk20
            || !self.fast_draft_sampling
            || !self.head_topk.get()
            || self.mtp_head
            || !self.final_head
            || self.step_kind.get().is_prefill()
            || self.topk_check_logits.is_some()
            || self.presence_topk.is_none()
            || self.head_vocab_rows() != VOCAB_SIZE
            || batch.len() != 1
            || !self.topk_cuda.as_ref().is_some_and(|topk| {
                if self.active_tree_step.get().is_some() {
                    topk.has_penalized_tree_topk20()
                } else {
                    topk.has_penalized_topk20()
                }
            })
        {
            return false;
        }
        let decode = &batch[0];
        let tokens = decode.token_count();
        if tokens == 0
            || tokens > topk_cuda::MAX_PRESENCE_STEP_TOKENS
            || decode.token_ids.len() != tokens
        {
            return false;
        }
        if topk_cuda::TopkCudaBackend::splits_for_step(tokens as u32, self.head_vocab_rows())
            .is_none()
        {
            return false;
        }
        let Some(sampler) = &self.samplers[decode.request.slot_index()] else {
            return false;
        };
        sampler.presence_mask().is_some()
            && sampler
                .sampling()
                .fits_presence_topk_fast(topk_cuda::TOPK_FAST as u32)
    }

    fn stage_presence_topk(&mut self, batch: &[DecodeRequest]) -> Result<(), ExecutorError> {
        let decode = &batch[0];
        let slot_index = decode.request.slot_index();
        let at = (self.slots[slot_index].position + 1) as u64;
        let sampler = self.samplers[slot_index]
            .as_ref()
            .expect("presence topk20 requires sampled slot");
        let reply_start = sampler.reply_start();
        let mask = sampler
            .presence_mask()
            .expect("presence topk20 requires slot presence mask");
        let penalty = sampler.sampling().presence_penalty;
        let presence = self
            .presence_topk
            .as_mut()
            .expect("presence topk20 buffers");
        presence.mask_host.as_mut_slice()?.copy_from_slice(mask);
        let st_host = presence.step_tokens_host.as_mut_slice()?;
        st_host.fill(-1);
        let active_tree = self.active_tree_step.get();
        for (k, &tok) in decode.token_ids.iter().enumerate() {
            let depth_offset = active_tree.map_or(k as u64, |t| u64::from(t.depth[k]));
            if at + depth_offset >= reply_start {
                st_host[k] = tok as i32;
            }
        }
        presence.penalty_host.as_mut_slice()?[0] = penalty;
        self.stream
            .copy_from_host_async(&presence.mask_host, &presence.mask_dev)?;
        self.stream
            .copy_from_host_async(&presence.step_tokens_host, &presence.step_tokens_dev)?;
        self.stream
            .copy_from_host_async(&presence.penalty_host, &presence.penalty_dev)?;
        Ok(())
    }

    /// Wave P4b (`--fast-batch-topk`): returns true when a Rank-1 target batch
    /// (`batch >= 2` or `tokens > 8`, keeping `c1` `batch == 1 && M <= 8` on the
    /// untouched `v13` path) can dispatch multi-slot GPU top-20 via
    /// `lm_topk20_penalized_batch_split_cuda` + `lm_topk20_penalized_merge_cuda`.
    fn use_batch_presence_topk20_for_batch(&self, batch: &[DecodeRequest]) -> bool {
        if !self.fast_batch_topk
            || !self.fast_draft_sampling
            || !self.head_topk.get()
            || self.head_topk_presence20.get()
            || self.mtp_head
            || !self.final_head
            || self.step_kind.get().is_prefill()
            || self.topk_check_logits.is_some()
            || self.batch_presence_topk.is_none()
            || self.head_vocab_rows() != VOCAB_SIZE
            || !self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_penalized_batch_topk20)
        {
            return false;
        }
        let total_tokens: usize = batch.iter().map(DecodeRequest::token_count).sum();
        // Keep `v13`'s `c1` (`batch == 1, M <= 8`) path 100% untouched.
        if batch.len() == 1 && total_tokens <= topk_cuda::MAX_PRESENCE_STEP_TOKENS {
            return false;
        }
        if topk_cuda::TopkCudaBackend::batch_splits_for_step_with_override(
            total_tokens as u32,
            self.head_vocab_rows(),
            self.batch_topk_splits_override,
        )
        .is_none()
        {
            return false;
        }
        let mut any_sampled = false;
        for decode in batch {
            if let Some(sampler) = &self.samplers[decode.request.slot_index()] {
                any_sampled = true;
                if !sampler
                    .sampling()
                    .fits_batch_presence_topk_fast(topk_cuda::TOPK_FAST as u32)
                {
                    return false;
                }
                if sampler.sampling().presence_penalty != 0.0
                    && (sampler.presence_mask().is_none()
                        || decode.token_count() > topk_cuda::MAX_PRESENCE_STEP_TOKENS
                        || decode.token_ids.len() != decode.token_count())
                {
                    return false;
                }
            }
        }
        any_sampled
    }

    fn stage_batch_presence_topk(&mut self, batch: &[DecodeRequest]) -> Result<(), ExecutorError> {
        let total_tokens: usize = batch.iter().map(DecodeRequest::token_count).sum();
        let bp = self
            .batch_presence_topk
            .as_mut()
            .expect("batch presence topk20 buffers");
        let mut dirty_slots = Vec::new();
        {
            let r2s = bp.row_to_slot_host.as_mut_slice()?;
            let r2o = bp.row_to_step_offset_host.as_mut_slice()?;
            let st_host = bp.step_tokens_host.as_mut_slice()?;
            let pen_host = bp.penalty_host.as_mut_slice()?;
            let mut compact = 0usize;
            for decode in batch {
                let slot = decode.request.slot_index();
                let count = decode.token_count();
                if let Some(sampler) = &self.samplers[slot]
                    && sampler.sampling().presence_penalty != 0.0
                {
                    let mask = sampler
                        .presence_mask()
                        .expect("batch presence topk20 requires slot presence mask");
                    let version = sampler.presence_mask_version();
                    if bp.uploaded_slot_generation[slot] != decode.request.generation
                        || bp.uploaded_mask_version[slot] != version
                    {
                        bp.masks_host[slot].as_mut_slice()?.copy_from_slice(mask);
                        dirty_slots.push((slot, decode.request.generation, version));
                    }
                    let at = (self.slots[slot].position + 1) as u64;
                    let reply_start = sampler.reply_start();
                    let st_base = slot * topk_cuda::MAX_PRESENCE_STEP_TOKENS;
                    st_host[st_base..st_base + topk_cuda::MAX_PRESENCE_STEP_TOKENS].fill(-1);
                    for (k, &tok) in decode.token_ids.iter().enumerate() {
                        if at + k as u64 >= reply_start {
                            st_host[st_base + k] = tok as i32;
                        }
                    }
                    let penalty = sampler.sampling().presence_penalty;
                    for k in 0..count {
                        r2s[compact] = slot as i32;
                        r2o[compact] = k as i32;
                        pen_host[compact] = penalty;
                        compact += 1;
                    }
                } else {
                    for _ in 0..count {
                        r2s[compact] = -1;
                        r2o[compact] = 0;
                        pen_host[compact] = 0.0;
                        compact += 1;
                    }
                }
            }
            debug_assert_eq!(compact, total_tokens);
        }
        for (slot, generation, version) in dirty_slots {
            self.stream.copy_from_host_range_async(
                &bp.masks_host[slot],
                &bp.masks_dev,
                slot * topk_cuda::PRESENCE_MASK_WORDS,
            )?;
            bp.uploaded_slot_generation[slot] = generation;
            bp.uploaded_mask_version[slot] = version;
        }
        self.stream.copy_from_host_prefix_async(
            &bp.row_to_slot_host,
            &bp.row_to_slot_dev,
            total_tokens,
        )?;
        self.stream.copy_from_host_prefix_async(
            &bp.row_to_step_offset_host,
            &bp.row_to_step_offset_dev,
            total_tokens,
        )?;
        self.stream
            .copy_from_host_async(&bp.step_tokens_host, &bp.step_tokens_dev)?;
        self.stream
            .copy_from_host_prefix_async(&bp.penalty_host, &bp.penalty_dev, total_tokens)?;
        Ok(())
    }

    fn record_qsa_ring_step_writes(&mut self, batch: &[DecodeRequest], staged: StagedStep) {
        if self.qsa.is_none() {
            return;
        }
        let prefill = self.step_kind.get().is_prefill();
        let writes_ring_in_step =
            prefill || (!staged.qsa_extended_ring && !staged.qsa_skip_ring_write);
        if !writes_ring_in_step {
            return;
        }
        for decode in batch {
            let slot = &mut self.slots[decode.request.slot_index()];
            let last_pos = slot.position + decode.token_count() as i64;
            slot.qsa_ring_max_written = slot.qsa_ring_max_written.max(last_pos);
        }
    }

    fn run_timed_with_post_launch<F>(
        &mut self,
        batch: &[DecodeRequest],
        injections: Option<&[LayerInjection]>,
        prepared: Option<PreparedHostStaging>,
        sync_after_post_launch: bool,
        mut post_launch: F,
    ) -> Result<StepTiming, ExecutorError>
    where
        F: FnMut(&Self) -> Result<(), ExecutorError>,
    {
        self.invalidate_dflash2_taps();
        if self.qwen_slim_scratch && (!self.step_kind.get().is_generation() || injections.is_some())
        {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(ExecutorError::InvalidBatch(
                "capture/reference/isolated steps require --qwen-slim-scratch off".to_owned(),
            ));
        }
        if self.gdn_delta_replay && (!self.step_kind.get().is_generation() || injections.is_some())
        {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(ExecutorError::InvalidBatch(
                "capture/reference/isolated steps require --gdn-delta-replay off".to_owned(),
            ));
        }
        if let Err(error) = self.context.make_current() {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(error.into());
        }
        if let Err(error) = self.validate_batch(batch) {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(error);
        }
        if let Err(error) = self.materialize_other_c1_shared_recurrent_owners(batch) {
            self.skip_prefill_lm_head.set(false);
            self.qsa_skip_ring_write.set(false);
            self.head_last_row_only.set(false);
            self.active_device_input_slot.set(0);
            self.mtp_device_embed.set(false);
            return Err(error);
        }
        let has_c1_shared =
            !self.step_kind.get().is_prefill() && self.c1_shared_recurrent_base.is_some();
        for (begun, decode) in batch.iter().enumerate() {
            let index = decode.request.slot_index();
            if let Err(error) = self.slots[index].begin_step(self.step_kind.get()) {
                for prev in &batch[..begun] {
                    let _ = self.slots[prev.request.slot_index()].abort_step();
                }
                self.skip_prefill_lm_head.set(false);
                self.qsa_skip_ring_write.set(false);
                self.head_last_row_only.set(false);
                self.active_device_input_slot.set(0);
                self.mtp_device_embed.set(false);
                return Err(error);
            }
            self.slots[index].uses_c1_shared_recurrent =
                has_c1_shared && decode.token_count() > MAX_TOKENS;
        }
        self.timed_kernels.borrow_mut().clear();
        self.timing_stamp.set(TimingStamp::default());
        self.record_kernel_timing.set(self.kernel_timing);
        let mtp_batch = batch.iter().any(|decode| decode.mtp_glue.is_some());
        self.mtp_step.set(mtp_batch);
        self.mtp_device_embed
            .set(mtp_batch && batch[0].device_inputs);
        let skip_drafter_head = self.mtp_head
            && (self.qwen_prefill_last_logits || self.mtp_prefill_cache_only)
            && self.step_kind.get() == StepKind::GenerationPrefill
            && self.skip_prefill_lm_head.get()
            && self.generation_logits.is_none()
            && self.topk_check_logits.is_none();
        self.head_topk.set(
            !skip_drafter_head
                && self.step_kind.get().is_generation()
                && (batch
                    .iter()
                    .any(|decode| self.samplers[decode.request.slot_index()].is_some())
                    || (self.mtp_head && self.mtp_tree.enabled && self.draft_confidence)),
        );
        self.head_topk_fast20.set(self.use_topk20_for_batch(batch));
        self.head_topk_presence20
            .set(self.use_presence_topk20_for_batch(batch));
        self.head_topk_batch_presence20
            .set(self.use_batch_presence_topk20_for_batch(batch));
        let result = (|| {
            let host_started = Instant::now();
            let staged = match prepared {
                Some(prepared) => self.upload_prepared_staging(prepared, batch)?,
                None => self.stage_inputs(batch)?,
            };
            if self.qwen_prefill_last_logits && self.step_kind.get() == StepKind::GenerationPrefill
            {
                let mut last_rows = self.prefill_last_rows.borrow_mut();
                last_rows.len = batch.len();
                for (i, decode) in batch.iter().enumerate() {
                    let slot = decode.request.slot_index();
                    last_rows.rows[i] =
                        self.scratch.output_compact[slot][decode.token_count() - 1] as u32;
                }
            }
            if let Some(injections) = injections {
                self.stage_injections(batch, injections)?;
            }
            if self.head_topk_presence20.get() {
                self.stage_presence_topk(batch)?;
            } else if self.head_topk_batch_presence20.get() {
                self.stage_batch_presence_topk(batch)?;
            }
            let stage_inputs_seconds = host_started.elapsed().as_secs_f64();
            // Recorded after staging, so gpu_seconds is launch work only and
            // never the host PLE gather/dequant or the metadata sync inside staging.
            let start = self.stream.record_event()?;
            if injections.is_some() {
                *self.last_graph.borrow_mut() = GraphStepInfo::default();
                self.launch_step(staged, batch.len() as u32, true)?;
            } else {
                self.launch_step_graphed(batch, staged)?;
            }
            self.record_qsa_ring_step_writes(batch, staged);
            let end = self.stream.record_event()?;
            post_launch(self)?;
            self.context.make_current()?;
            let host_enqueue_seconds = host_started.elapsed().as_secs_f64();
            let wait_started = Instant::now();
            if sync_after_post_launch || self.fast_draft_sampling {
                self.stream.record_event()?.synchronize()?;
            } else {
                end.synchronize()?;
            }
            if self.record_kernel_timing.get()
                && let Some(aux) = &self.moe_aux
            {
                aux.stream.synchronize()?;
            }
            let wait_seconds = wait_started.elapsed().as_secs_f64();
            let timed_kernels = std::mem::take(&mut *self.timed_kernels.borrow_mut());
            let kernels = timed_kernels
                .iter()
                .map(|kernel| {
                    Ok(KernelTiming {
                        name: kernel.name.clone(),
                        gpu_seconds: f64::from(kernel.start.elapsed_time(&kernel.end)?) / 1000.0,
                        family: kernel.family,
                        layer: kernel.layer,
                        layer_kind: kernel.layer_kind,
                    })
                })
                .collect::<Result<Vec<_>, CudaError>>()?;
            Ok(StepTiming {
                host_enqueue_seconds,
                stage_inputs_seconds,
                ple: self
                    .ple
                    .as_ref()
                    .map_or_else(PleTiming::default, |ple| ple.timing),
                stage: self.stage_timing,
                gpu_seconds: f64::from(start.elapsed_time(&end)?) / 1000.0,
                wait_seconds,
                output_download_seconds: 0.0,
                argmax_download_seconds: 0.0,
                payload_download_seconds: 0.0,
                multi_download_seconds: 0.0,
                kernels,
                graph: *self.last_graph.borrow(),
            })
        })();
        self.record_kernel_timing.set(false);
        self.mtp_step.set(false);
        self.mtp_device_embed.set(false);
        self.active_device_input_slot.set(0);
        self.skip_prefill_lm_head.set(false);
        self.qsa_skip_ring_write.set(false);
        self.head_topk_fast20.set(false);
        self.head_last_row_only.set(false);
        if let Err(error) = result {
            self.head_topk_presence20.set(false);
            self.head_topk_batch_presence20.set(false);
            if let Some(bp) = &mut self.batch_presence_topk {
                for decode in batch {
                    let slot = decode.request.slot_index();
                    bp.uploaded_mask_version[slot] = 0;
                    bp.uploaded_slot_generation[slot] = 0;
                }
            }
            let _ = self.context.make_current();
            // Drain any async H2D/D2H transfers already enqueued before the error
            // so executor-owned pinned buffers do not remain permanently HostInFlight.
            let _ = self.stream.synchronize();
            self.timed_kernels.borrow_mut().clear();
            for decode in batch {
                // Keep the original error; every batch slot was begun, so this cannot fail.
                let _ = self.slots[decode.request.slot_index()].abort_step();
            }
            return Err(error);
        }
        self.finish_dflash2_taps(batch);
        result
    }

    fn validate_batch(&self, batch: &[DecodeRequest]) -> Result<(), ExecutorError> {
        if self.gdn_delta_replay && !self.step_kind.get().is_generation() {
            return Err(ExecutorError::InvalidBatch(
                "capture/reference/isolated steps require --gdn-delta-replay off".to_owned(),
            ));
        }
        if batch.is_empty() || batch.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(
                "batch must contain 1..=16 requests".to_owned(),
            ));
        }
        let total: usize = batch.iter().map(DecodeRequest::token_count).sum();
        if total > self.max_flat_rows {
            return Err(ExecutorError::InvalidBatch(format!(
                "a step needs at most {} flattened rows, got {total}",
                self.max_flat_rows
            )));
        }
        if !self.step_kind.get().is_prefill()
            && self.c1_shared_recurrent_base.is_some()
            && batch.iter().any(|decode| decode.token_count() > MAX_TOKENS)
            && (batch.len() > 1 || self.has_other_pending_c1_shared_recurrent_owner(batch))
        {
            return Err(ExecutorError::InvalidBatch(
                "c1_shared_recurrent_k8 allows >5 decode tokens only for batch == 1 with no other \
                 pending >5-token decode step"
                    .to_owned(),
            ));
        }
        let mut requests = HashSet::new();
        for decode in batch {
            let index = self.validate_request(decode.request)?;
            if self.slots[index].is_pending() {
                return Err(ExecutorError::StepPending);
            }
            if !requests.insert(index) {
                return Err(ExecutorError::InvalidBatch(
                    "a request appears more than once".to_owned(),
                ));
            }
            let token_count = decode.token_count();
            let limit = if self.step_kind.get().is_prefill() {
                self.max_flat_rows
            } else {
                self.max_decode_tokens
            };
            if token_count == 0
                || token_count > limit
                || !decode.tokens_bf16.is_empty()
                    && decode.tokens_bf16.len() != token_count * HC_WIDTH
            {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {index} has {token_count} rows; decode needs 1..={}, \
                     generation prefill needs 1..={}",
                    self.max_decode_tokens, self.max_flat_rows
                )));
            }
            if let Some(glue) = &decode.mtp_glue {
                // Device-glue steps are all-or-none per batch (one upload
                // target pair and one pair of GEMMs in launch_step).
                let valid_glue_rows = if decode.device_inputs {
                    self.has_mtp_embed_async_dma()
                        && glue.normed_embed_bf16.is_empty()
                        && glue.hidden_rows() == Some(token_count)
                } else {
                    glue.rows() == Some(token_count)
                };
                if !self.mtp_head
                    || !valid_glue_rows
                    || !decode.tokens_bf16.is_empty()
                    || decode.entry_pending.is_some()
                    || batch.iter().any(|other| other.mtp_glue.is_none())
                    || glue.device_hidden().is_some_and(|rows| {
                        rows.first_row
                            .checked_add(rows.rows)
                            .and_then(|end| end.checked_mul(HC_WIDTH * size_of::<u16>()))
                            .is_none()
                    })
                {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "request {index} has invalid MTP glue inputs (needs an mtp_head \
                         executor, well-formed rows, no streams/pending, whole batch glued)"
                    )));
                }
                // One norm launch reads one source buffer by address, so device
                // hidden rows are all-or-none per batch and must be mapped in
                // this executor's context.
                let source = |glue: &MtpGlueInput| {
                    glue.device_hidden().map(|rows| (rows.buffer, rows.context))
                };
                if batch[0].mtp_glue.as_ref().map(source) != Some(source(glue))
                    || source(glue).is_some_and(|(_, context)| context != self.context.raw_handle())
                {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "request {index} has MTP hidden rows from another source than the \
                         rest of its batch, or from another CUDA context"
                    )));
                }
            }
            if decode.device_inputs
                && (!decode.tokens_bf16.is_empty()
                    || batch.iter().any(|other| !other.device_inputs))
            {
                // The peer copy writes each request's rows at its compact
                // offset (`copy_peer_payload_into_inputs_batch`), and the
                // inputs upload is skipped for the whole batch, so device
                // inputs are all-or-none per batch.
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {index} has invalid device inputs (needs empty streams \
                     and a whole-batch device-input step)"
                )));
            }
            if decode.mtp_glue.is_none() && decode.tokens_bf16.is_empty() && !decode.device_inputs {
                let Some(host) = &self.embedding else {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "request {index} has no streams and the range cannot embed token ids"
                    )));
                };
                let vocab = host.get(EMBEDDING).expect("checked at load").0.shape[0].get();
                if decode
                    .token_ids
                    .iter()
                    .any(|&id| !(0..vocab as i64).contains(&id))
                {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "request {index} has a token id outside the {vocab}-entry vocabulary"
                    )));
                }
            }
            if !decode.layer_inputs.is_empty()
                && (self.layer_inputs.is_none()
                    || decode.layer_inputs.len() + 1 != self.layers.len()
                    || decode.layer_inputs.iter().any(|input| {
                        input.streams_bf16.len() != token_count * HC_WIDTH
                            || input.block_bf16.len() != token_count * HIDDEN_SIZE
                            || input.injection_bf16.len() != token_count * HC_STREAMS
                    }))
            {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {index} needs per-token inputs for every layer after the first \
                     (and an executor loaded with layer_inputs)"
                )));
            }
            if let Some(qsa) = &self.qsa {
                let last = self.slots[index].position + token_count as i64;
                if last >= qsa.max_context as i64 {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "request {index} reaches position {last}, beyond the QSA context of {}",
                        qsa.max_context
                    )));
                }
            }
            // Token ids are staged per row whenever present, not only for PLE.
            if (self.ple.is_some() || !decode.token_ids.is_empty())
                && decode.token_ids.len() != token_count
            {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {index} needs one token id per token (or none without PLE)"
                )));
            }
            if decode.entry_pending.as_ref().is_some_and(|pending| {
                pending.rows() != Some(1) && pending.rows() != Some(token_count)
            }) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {index} has an invalid entry pending block/injection"
                )));
            }
        }
        if self.active_device_input_slot.get() != 0
            && (self.active_device_input_slot.get() != 1
                || self.scratch.peer_recv_staging.is_none()
                || !batch
                    .iter()
                    .all(|decode| decode.device_inputs && decode.mtp_glue.is_none()))
        {
            return Err(ExecutorError::InvalidBatch(
                "peer receive staging slot 1 requires allocated peer_recv_staging and \
                 whole-batch non-MTP device_inputs"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn step_inner(&mut self, batch: &[DecodeRequest]) -> Result<(), ExecutorError> {
        let mtp_batch = batch.iter().any(|decode| decode.mtp_glue.is_some());
        self.mtp_step.set(mtp_batch);
        self.mtp_device_embed
            .set(mtp_batch && batch[0].device_inputs);
        // Reference steps never sample; do not inherit the last generation step's flag.
        self.head_topk.set(false);
        self.head_topk_fast20.set(false);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(false);
        let result = (|| {
            let staged = self.stage_inputs(batch)?;
            self.launch_step_graphed(batch, staged)?;
            self.record_qsa_ring_step_writes(batch, staged);
            Ok(())
        })();
        self.mtp_step.set(false);
        self.mtp_device_embed.set(false);
        self.active_device_input_slot.set(0);
        self.qsa_skip_ring_write.set(false);
        self.head_topk_fast20.set(false);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(false);
        result
    }

    /// Number of captured step buckets (0 unless steps ran with `cuda_graph`).
    pub fn graph_bucket_count(&self) -> usize {
        self.graphs.len()
    }

    pub fn graph_step_counts(&self) -> &BTreeMap<u32, GraphStepCounts> {
        &self.graph_steps
    }

    fn use_qsa_decode_cuda(&self, max_position: u32) -> bool {
        self.qsa_prefill_cuda.is_some()
            && qsa_prefill_cuda::decode_cuda_active(self.qsa_decode_cuda, max_position)
    }

    fn decode_cuda_splits(
        &self,
        prefill_cuda: &qsa_prefill_cuda::QsaPrefillCudaBackend<'ctx>,
        tokens: u32,
        partial_slots: usize,
    ) -> u32 {
        qsa_prefill_cuda::capped_decode_cuda_splits(
            prefill_cuda.decode_splits_with_v2(
                tokens,
                self.qsa_decode_cuda_splits,
                self.qsa_decode_splits_v2,
            ),
            tokens,
            partial_slots,
            prefill_cuda.max_splits(),
        )
    }

    /// The bucket `batch` launches under, or None when graphs are off or the requests do
    /// not all carry the same token count (those steps stay eager). `stage_inputs` has
    /// already run, so the QSA host scalars match what `launch_step` recomputes.
    fn graph_key(&self, batch: &[DecodeRequest], staged: StagedStep) -> Option<GraphKey> {
        if !self.cuda_graph
            || self.step_kind.get().is_prefill()
            || self.active_device_input_slot.get() != 0
            || self.mtp_device_embed.get()
        {
            return None;
        }
        let tokens = staged.tokens;
        let first_count = batch[0].token_count();
        let uniform = batch
            .iter()
            .all(|decode| decode.token_count() == first_count);
        let uneven_max_batch = if self.mtp_batch_fast {
            MAX_MTP_BATCH_CHAIN
        } else {
            4
        };
        let (tokens_per_request, uneven_mtp) = if uniform {
            (first_count as u32, false)
        } else if self.fast_draft_sampling
            && self.mtp_head
            && batch.len() <= uneven_max_batch
            && !self.layer_inputs.as_ref().is_some_and(|inputs| inputs.used)
        {
            // Every drafter kernel grid/scalar inside `launch_step` (MTP glue,
            // PLE, QSA, HC, MoE, head) depends only on `(batch, total_tokens)`
            // plus the existing QSA graph-key fields; per-request boundaries
            // live in staged `query_starts` / `token_request` / `positions`.
            // Capped at `batch <= 4` by default, or `batch <= 8` under `--mtp-batch-fast`.
            (tokens, true)
        } else {
            return None;
        };
        let (qsa_splits, qsa_scores_tokens, qsa_selector, qsa_decode_cuda) = match &self.qsa {
            Some(qsa) => {
                let max_visible = qsa::visible_blocks(qsa.max_position);
                let use_decode_cuda = self.use_qsa_decode_cuda(qsa.max_position);
                let splits = if use_decode_cuda && let Some(prefill_cuda) = &self.qsa_prefill_cuda {
                    self.decode_cuda_splits(prefill_cuda, tokens, qsa.partial_slots)
                } else {
                    qsa::default_splits(tokens, qsa.max_position)
                };
                let scores_tokens =
                    self.qsa_decode_scores_tokens(max_visible, qsa.max_context as u32, true);
                let selector = if self.qsa_cuda.is_some() {
                    qsa::Selector::Single
                } else {
                    qsa.selector(self.step_kind.get())
                };
                (splits, scores_tokens, selector, use_decode_cuda)
            }
            None => (0, 0, qsa::Selector::Single, false),
        };
        Some(GraphKey {
            batch: batch.len() as u32,
            tokens_per_request,
            uneven_mtp,
            small_gemm: self.small_gemm,
            first_layer: self.layers[0],
            last_layer: *self.layers.last().expect("a nonempty range"),
            layer_inputs_used: self.layer_inputs.as_ref().is_some_and(|inputs| inputs.used),
            mtp_glue: batch.iter().any(|decode| decode.mtp_glue.is_some()),
            generation_step: self.step_kind.get().is_generation(),
            head_topk: self.head_topk.get(),
            head_topk_fast20: self.head_topk_fast20.get(),
            head_topk_presence20: self.head_topk_presence20.get(),
            head_topk_batch_presence20: self.head_topk_batch_presence20.get(),
            fast_batch_argmax: self.fast_batch_topk
                && !self.head_topk.get()
                && tokens > 16
                && topk_cuda::TopkCudaBackend::batch_splits_for_step_with_override(
                    tokens,
                    self.head_vocab_rows(),
                    self.batch_topk_splits_override,
                )
                .is_some()
                && self
                    .topk_cuda
                    .as_ref()
                    .is_some_and(topk_cuda::TopkCudaBackend::has_argmax),
            head_last_row_only: self.head_last_row_only_active(batch.len() as u32, tokens),
            qsa_splits,
            qsa_scores_tokens,
            qsa_selector,
            qsa_decode_cuda,
            qsa_contiguous_pages: (self.qsa_decode_fast
                || qsa_decode_cuda
                || self.qsa_scores_cuda_decode)
                && staged.qsa_contiguous_pages,
            qsa_uniform_five: self.qsa_decode_fast && staged.qsa_uniform_five,
            qsa_extended_ring: staged.qsa_extended_ring,
            qsa_skip_ring_write: staged.qsa_skip_ring_write,
            marlin_dense_fast_decode: self
                .marlin_dense
                .as_ref()
                .is_some_and(|dense| dense.fast_decode_enabled()),
            marlin_dense_n32_decode: self
                .marlin_dense
                .as_ref()
                .is_some_and(|dense| dense.n32_decode_enabled()),
            marlin_dense_sk4_decode: self
                .marlin_dense
                .as_ref()
                .is_some_and(|dense| dense.sk4_decode_enabled()),
            tree_mode: staged.tree_mode,
            marlin_dense_batch_decode: self
                .marlin_dense
                .as_ref()
                .is_some_and(|dense| dense.batch_decode_enabled()),
        })
    }

    /// `launch_step`, through a CUDA graph when `--cuda-graph` captured this bucket.
    ///
    /// First use of a bucket executes eagerly, which also warms everything capture
    /// forbids (cuBLASLt heuristic plans and any lazy library state), then re-enqueues
    /// the identical step under stream capture; captured work does not execute, so the
    /// step still runs exactly once. Later steps upload their per-step data in
    /// `stage_inputs` as usual and replay with one `cuGraphLaunch`.
    ///
    /// Capture-safe by construction: every buffer `launch_step` touches is a fixed
    /// allocation owned by the executor, per-step values arrive through those buffers,
    /// the cuBLASLt workspace is the executor's fixed allocation with plans cached by
    /// the eager warmup, and nothing in `launch_step` allocates, synchronizes, downloads
    /// or records events (per-kernel timing events are suppressed for the capture
    /// enqueue; step boundary events stay outside). Not capture-safe, and kept outside:
    /// `stage_inputs` (host PLE gather, uploads), `initialize`,
    /// `commit` and output downloads.
    fn launch_step_graphed(
        &mut self,
        batch: &[DecodeRequest],
        staged: StagedStep,
    ) -> Result<(), ExecutorError> {
        let result = self.launch_step_graphed_inner(batch, staged);
        if result.is_ok() && self.graph_key(batch, staged).is_some() {
            let counts = self.graph_steps.entry(batch.len() as u32).or_default();
            if self.last_graph.borrow().replay {
                counts.replayed += 1;
            } else {
                counts.eager += 1;
            }
        }
        result
    }

    fn launch_step_graphed_inner(
        &mut self,
        batch: &[DecodeRequest],
        staged: StagedStep,
    ) -> Result<(), ExecutorError> {
        *self.last_graph.borrow_mut() = GraphStepInfo::default();
        let Some(key) = self.graph_key(batch, staged) else {
            return self.launch_step(staged, batch.len() as u32, false);
        };
        let staged = StagedStep {
            qsa_contiguous_full80: false,
            qsa_contiguous_pages: key.qsa_contiguous_pages,
            qsa_uniform_five: key.qsa_uniform_five,
            qsa_extended_ring: key.qsa_extended_ring,
            qsa_skip_ring_write: key.qsa_skip_ring_write,
            ..staged
        };
        if let Some(exec) = self.graphs.get(&key) {
            self.stream.launch_graph(exec)?;
            *self.last_graph.borrow_mut() = GraphStepInfo {
                instantiate_seconds: None,
                nodes: self.graph_nodes.get(&key).copied(),
                replay: true,
            };
            return Ok(());
        }
        let uneven_cap = if self.mtp_batch_fast {
            MAX_UNEVEN_MTP_GRAPH_BUCKETS_BATCH_FAST
        } else {
            MAX_UNEVEN_MTP_GRAPH_BUCKETS
        };
        if self.graphs.len() >= MAX_GRAPH_BUCKETS
            || (key.uneven_mtp && self.graphs.keys().filter(|k| k.uneven_mtp).count() >= uneven_cap)
            || self.eager_only.contains(&key)
        {
            return self.launch_step(staged, batch.len() as u32, false);
        }
        let (free, _) = self.context.memory_info()?;
        if free < GRAPH_CAPTURE_FREE_FLOOR {
            self.eager_only.insert(key);
            return self.launch_step(staged, batch.len() as u32, false);
        }
        self.launch_step(staged, batch.len() as u32, false)?;
        self.stream.synchronize()?;
        let timing_was_on = self.record_kernel_timing.get();
        self.record_kernel_timing.set(false);
        let captured = self
            .stream
            .begin_capture(CaptureMode::ThreadLocal)
            .map_err(ExecutorError::from)
            .and_then(|()| {
                let enqueued = self.launch_step(staged, batch.len() as u32, false);
                // Always end the capture so the stream is usable again, then report
                // the first failure.
                let graph = self.stream.end_capture().map_err(ExecutorError::from);
                enqueued.and(graph)
            });
        self.record_kernel_timing.set(timing_was_on);
        let started = Instant::now();
        // The eager step already ran and changed device state, so a capture failure must not fail
        // (and invite a retry of) this step: the bucket just stays eager.
        let (exec, nodes) = match captured.and_then(|graph| {
            let nodes = graph.node_count().unwrap_or(0);
            Ok((graph.instantiate()?, nodes))
        }) {
            Ok(built) => built,
            Err(error) => {
                eprintln!(
                    "layer0-run: CUDA graph capture failed for {key:?}, running it eagerly: {error}"
                );
                self.eager_only.insert(key);
                return Ok(());
            }
        };
        let instantiate_seconds = started.elapsed().as_secs_f64();
        self.graphs.insert(key, exec);
        self.graph_nodes.insert(key, nodes);
        *self.last_graph.borrow_mut() = GraphStepInfo {
            instantiate_seconds: Some(instantiate_seconds),
            nodes: Some(nodes),
            replay: false,
        };
        Ok(())
    }

    /// True when `--mtp-single-graph` is initialized on this `mtp_head` executor.
    pub(crate) fn mtp_single_graph_active(&self) -> bool {
        self.mtp_head
            && self.cuda_graph
            && self.fast_draft_sampling
            && self.mtp_single_graph.is_some()
            && self.topk_cuda.as_ref().is_some_and(|topk| {
                (self.fast_argmax_cuda && topk.has_chain_link_v4())
                    || topk.has_device_indirected_chain_link()
                    || topk.has_chain_link()
            })
    }

    /// True when `--mtp-batch-fast` is enabled with `mtp_gather_last_rows_cuda` on this `mtp_head` executor.
    pub(crate) fn mtp_batch_fast_active(&self) -> bool {
        self.mtp_batch_fast
            && self.mtp_head
            && self.fast_draft_sampling
            && self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_gather_last_rows)
    }

    /// True when `--mtp-batch-fast` + `--mtp-single-graph` multi-request chain graphs are active.
    pub(crate) fn mtp_batch_fast_chain_active(&self) -> bool {
        self.mtp_batch_fast_active()
            && self.cuda_graph
            && self
                .mtp_single_graph
                .as_ref()
                .is_some_and(|sg| sg.batch_chain.is_some())
            && self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_chain_link_batch)
    }

    /// Graph-bucketed (or eager) decode score-block visibility (`scores_tokens`),
    /// shared identically across `GraphKey`, `MtpChainGraphKey`, `qsa_index_scores`
    /// decode CUDA launch grid, and `--qsa-cuda-select-split` dispatch threshold.
    fn qsa_decode_scores_tokens(
        &self,
        max_visible: u32,
        max_context: u32,
        cuda_graph: bool,
    ) -> u32 {
        if max_visible as usize > BLOCK_TOPK {
            if self.qsa_coarse_graph_buckets {
                qsa::score_rows_coarse(max_visible, max_context, cuda_graph, false)
            } else if self.qsa_decode_fast || self.qsa_scores_cuda_decode {
                qsa::score_rows_fast(max_visible, max_context, cuda_graph, false)
            } else if cuda_graph {
                max_context / COMPRESS_RATIO as u32
            } else {
                max_visible
            }
        } else {
            0
        }
    }

    /// QSA decode graph-bucket tuple `(splits, scores_tokens, selector, decode_cuda)`
    /// for `(tokens, max_position)` under `StepKind::GenerationDecode`.
    fn qsa_decode_bucket_for_pos(
        &self,
        tokens: u32,
        max_position: u32,
    ) -> (u32, u32, qsa::Selector, bool) {
        match &self.qsa {
            Some(qsa) => {
                let max_visible = qsa::visible_blocks(max_position);
                let use_decode_cuda = self.use_qsa_decode_cuda(max_position);
                let splits = if use_decode_cuda && let Some(prefill_cuda) = &self.qsa_prefill_cuda {
                    self.decode_cuda_splits(prefill_cuda, tokens, qsa.partial_slots)
                } else {
                    qsa::default_splits(tokens, max_position)
                };
                let scores_tokens =
                    self.qsa_decode_scores_tokens(max_visible, qsa.max_context as u32, true);
                let selector = if self.qsa_cuda.is_some() {
                    qsa::Selector::Single
                } else {
                    qsa::Selector::for_visible(!qsa.select_runs.is_empty(), max_visible)
                };
                (splits, scores_tokens, selector, use_decode_cuda)
            }
            None => (0, 0, qsa::Selector::Single, false),
        }
    }

    /// Enqueues the entire chained MTP loop (`draft_count` `mtp_chain_step_link[_v2]_cuda`
    /// calls interleaved with `draft_count - 1` `mtp_hidden_norm` + `launch_step(1)`
    /// calls) on `self.stream`. Capture-safe: no allocations, syncs, or host reads.
    fn launch_mtp_chain_steps(&self, key: MtpChainGraphKey) -> Result<(), ExecutorError> {
        if key.batch > 1 {
            return self.launch_mtp_chain_steps_batch(key);
        }
        let sg = self
            .mtp_single_graph
            .as_ref()
            .expect("mtp_single_graph state");
        let topk_cuda = self.topk_cuda.as_ref().expect("topk_cuda backend");
        let qsa = self.qsa.as_ref().expect("QSA scratch");
        let id_map = self.tensor("lm_head.sm80_w8a16_id_map")?.as_arg();
        let (topk_vals_arg, topk_ids_arg) = match &self.topk {
            Some(topk) => (topk.logits.as_arg(), topk.ids.as_arg()),
            None => (
                sg.chain_topk_vals_out.as_arg(),
                sg.chain_topk_ids_out.as_arg(),
            ),
        };
        let is_greedy_i32 = i32::from(key.is_greedy);
        let mapped_i32 = 1_i32;
        let vocab_size_i32 = VOCAB_SIZE as i32;
        let vocab_len_i32 = sg.vocab_len as i32;
        let draft_count = key.draft_count;
        for step_idx in 0..draft_count {
            let advance_step = i32::from(step_idx + 1 < draft_count);
            let mut fused_hidden_norm = false;
            match key.absorb_last_row {
                None => {
                    let src_row: i32 = if step_idx == 0 { -1 } else { 0 };
                    if self.fast_argmax_cuda && topk_cuda.has_chain_link_v4() {
                        let link_fn = topk_cuda
                            .chain_link_v4_function()
                            .expect("mtp_chain_step_link_v4_cuda");
                        let link_cfg = topk_cuda
                            .chain_link_v4_config()
                            .expect("mtp_chain_step_link_v4_cuda config");
                        let link_args = [
                            topk_vals_arg.clone(),
                            topk_ids_arg.clone(),
                            self.scratch.head_argmax.as_arg(),
                            id_map.clone(),
                            sg.uniform_u.as_arg(),
                            sg.sampling_params.as_arg(),
                            sg.vocab_to_local_lut.as_arg(),
                            sg.pre_normed_embed.as_arg(),
                            self.scratch.attn_input.as_arg(),
                            self.scratch.pending_injection.as_arg(),
                            qsa.positions.as_arg(),
                            sg.chain_tokens_out.as_arg(),
                            sg.chain_topk_vals_out.as_arg(),
                            sg.chain_topk_ids_out.as_arg(),
                            sg.chain_argmax_out.as_arg(),
                            (step_idx as i32).into(),
                            src_row.into(),
                            is_greedy_i32.into(),
                            mapped_i32.into(),
                            vocab_size_i32.into(),
                            vocab_len_i32.into(),
                            advance_step.into(),
                            sg.absorb_last_row.as_arg(),
                            self.scratch.streams_a.as_arg(),
                            self.tensor(MTP_NORM_HIDDEN)?.as_arg(),
                            self.scratch.normed.as_arg(),
                            RMS_EPS.into(),
                        ];
                        self.timed(
                            || topk_cuda::CHAIN_LINK_V4_KERNEL.to_owned(),
                            || Ok(self.stream.launch(link_fn, link_cfg, &link_args)?),
                        )?;
                        fused_hidden_norm = true;
                    } else {
                        let (link_name, link_fn, link_cfg) = topk_cuda
                            .best_device_indirected_chain_link()
                            .expect("mtp_chain_step_link_v{2,3}_cuda");
                        let link_args = [
                            topk_vals_arg.clone(),
                            topk_ids_arg.clone(),
                            self.scratch.head_argmax.as_arg(),
                            id_map.clone(),
                            sg.uniform_u.as_arg(),
                            sg.sampling_params.as_arg(),
                            sg.vocab_to_local_lut.as_arg(),
                            sg.pre_normed_embed.as_arg(),
                            self.scratch.attn_input.as_arg(),
                            self.scratch.pending_injection.as_arg(),
                            qsa.positions.as_arg(),
                            sg.chain_tokens_out.as_arg(),
                            sg.chain_topk_vals_out.as_arg(),
                            sg.chain_topk_ids_out.as_arg(),
                            sg.chain_argmax_out.as_arg(),
                            (step_idx as i32).into(),
                            src_row.into(),
                            is_greedy_i32.into(),
                            mapped_i32.into(),
                            vocab_size_i32.into(),
                            vocab_len_i32.into(),
                            advance_step.into(),
                            sg.absorb_last_row.as_arg(),
                            self.scratch.streams_a.as_arg(),
                        ];
                        self.timed(
                            || link_name.to_owned(),
                            || Ok(self.stream.launch(link_fn, link_cfg, &link_args)?),
                        )?;
                    }
                }
                Some(absorb_last_row) => {
                    let link_fn = topk_cuda
                        .chain_link_function()
                        .expect("mtp_chain_step_link_cuda");
                    let link_cfg = topk_cuda
                        .chain_link_config()
                        .expect("mtp_chain_step_link_cuda config");
                    let src_row = if step_idx == 0 {
                        absorb_last_row as i32
                    } else {
                        0
                    };
                    let link_args = [
                        topk_vals_arg.clone(),
                        topk_ids_arg.clone(),
                        self.scratch.head_argmax.as_arg(),
                        id_map.clone(),
                        sg.uniform_u.as_arg(),
                        sg.sampling_params.as_arg(),
                        sg.vocab_to_local_lut.as_arg(),
                        sg.pre_normed_embed.as_arg(),
                        self.scratch.attn_input.as_arg(),
                        self.scratch.pending_injection.as_arg(),
                        qsa.positions.as_arg(),
                        sg.chain_tokens_out.as_arg(),
                        sg.chain_topk_vals_out.as_arg(),
                        sg.chain_topk_ids_out.as_arg(),
                        sg.chain_argmax_out.as_arg(),
                        (step_idx as i32).into(),
                        src_row.into(),
                        is_greedy_i32.into(),
                        mapped_i32.into(),
                        vocab_size_i32.into(),
                        vocab_len_i32.into(),
                        advance_step.into(),
                    ];
                    self.timed(
                        || topk_cuda::CHAIN_LINK_KERNEL.to_owned(),
                        || Ok(self.stream.launch(link_fn, link_cfg, &link_args)?),
                    )?;
                }
            }
            if step_idx + 1 < draft_count {
                if !fused_hidden_norm {
                    let first_row = match key.absorb_last_row {
                        None => 0u64,
                        Some(row) => {
                            if step_idx == 0 {
                                row as u64
                            } else {
                                0u64
                            }
                        }
                    };
                    self.launch(
                        "mtp_hidden_norm",
                        1,
                        1,
                        1,
                        &[
                            self.scratch.streams_a.as_arg(),
                            self.scratch.token_request.as_arg(),
                            self.scratch.query_starts.as_arg(),
                            self.tensor(MTP_NORM_HIDDEN)?.as_arg(),
                            self.scratch.normed.as_arg(),
                            first_row.into(),
                            0u64.into(),
                            RMS_EPS.into(),
                        ],
                    )?;
                }
                let staged_one = StagedStep {
                    tokens: 1,
                    qsa_contiguous_full80: false,
                    qsa_contiguous_pages: key.qsa_contiguous_pages,
                    qsa_uniform_five: false,
                    qsa_extended_ring: false,
                    // Wave Q27 B1: chained step 6 (7th draft) skips ring write so
                    // base + 6 never clobbers committed base - 2 in the 8-entry ring.
                    qsa_skip_ring_write: step_idx + 1 >= 6,
                    // Wave D3: reuse absorb's final-row QSA selection on Layer 48's chained steps.
                    qsa_reuse_selection: key.qsa_reuse_selection,
                    tree_mode: false,
                };
                self.launch_step(staged_one, 1, false)?;
            }
        }
        Ok(())
    }

    /// Wave P4a (`--mtp-batch-fast` + `--mtp-single-graph`): enqueues the multi-request
    /// chained MTP loop (`batch = 2..=8`, uniform `batch`-row steps `1..draft_count-1`)
    /// on `self.stream` using `mtp_chain_step_link_batch_cuda` (`grid = (batch, 1, 1)`).
    /// Capture-safe: zero allocations, syncs, or host reads.
    fn launch_mtp_chain_steps_batch(&self, key: MtpChainGraphKey) -> Result<(), ExecutorError> {
        let sg = self
            .mtp_single_graph
            .as_ref()
            .expect("mtp_single_graph state");
        let bc = sg
            .batch_chain
            .as_ref()
            .expect("mtp_batch_fast chain buffers");
        let topk_cuda = self.topk_cuda.as_ref().expect("topk_cuda backend");
        let qsa = self.qsa.as_ref().expect("QSA scratch");
        let id_map = self.tensor("lm_head.sm80_w8a16_id_map")?.as_arg();
        let (topk_vals_arg, topk_ids_arg) = match &self.topk {
            Some(topk) => (topk.logits.as_arg(), topk.ids.as_arg()),
            None => (
                bc.chain_topk_vals_out.as_arg(),
                bc.chain_topk_ids_out.as_arg(),
            ),
        };
        let link_fn = topk_cuda
            .chain_link_batch_function()
            .expect("mtp_chain_step_link_batch_cuda");
        let link_cfg = topk_cuda
            .chain_link_batch_config(key.batch)
            .expect("mtp_chain_step_link_batch_cuda config");
        let is_greedy_i32 = i32::from(key.is_greedy);
        let mapped_i32 = 1_i32;
        let vocab_size_i32 = VOCAB_SIZE as i32;
        let vocab_len_i32 = sg.vocab_len as i32;
        let batch_i32 = key.batch as i32;
        let draft_count = key.draft_count;
        for step_idx in 0..draft_count {
            let advance_step = i32::from(step_idx + 1 < draft_count);
            let link_args = [
                topk_vals_arg.clone(),
                topk_ids_arg.clone(),
                self.scratch.head_argmax.as_arg(),
                id_map.clone(),
                bc.uniform_u.as_arg(),
                bc.sampling_params.as_arg(),
                sg.vocab_to_local_lut.as_arg(),
                sg.pre_normed_embed.as_arg(),
                self.scratch.attn_input.as_arg(),
                self.scratch.pending_injection.as_arg(),
                qsa.positions.as_arg(),
                bc.init_positions.as_arg(),
                self.scratch.token_request.as_arg(),
                self.scratch.query_starts.as_arg(),
                bc.chain_tokens_out.as_arg(),
                bc.chain_topk_vals_out.as_arg(),
                bc.chain_topk_ids_out.as_arg(),
                bc.chain_argmax_out.as_arg(),
                (step_idx as i32).into(),
                batch_i32.into(),
                is_greedy_i32.into(),
                mapped_i32.into(),
                vocab_size_i32.into(),
                vocab_len_i32.into(),
                advance_step.into(),
                self.scratch.streams_a.as_arg(),
                self.tensor(MTP_NORM_HIDDEN)?.as_arg(),
                self.scratch.normed.as_arg(),
                RMS_EPS.into(),
            ];
            self.timed(
                || topk_cuda::CHAIN_LINK_BATCH_KERNEL.to_owned(),
                || Ok(self.stream.launch(link_fn, link_cfg, &link_args)?),
            )?;
            if step_idx + 1 < draft_count {
                let staged_b = StagedStep {
                    tokens: key.batch,
                    qsa_contiguous_full80: false,
                    qsa_contiguous_pages: key.qsa_contiguous_pages,
                    qsa_uniform_five: false,
                    qsa_extended_ring: false,
                    qsa_skip_ring_write: step_idx + 1 >= 6,
                    qsa_reuse_selection: key.qsa_reuse_selection,
                    tree_mode: false,
                };
                self.launch_step(staged_b, key.batch, false)?;
            }
        }
        Ok(())
    }

    fn launch_mtp_chain_graphed(&mut self, key: MtpChainGraphKey) -> Result<(), ExecutorError> {
        if let Some(exec) = self.mtp_chain_graphs.get(&key) {
            self.stream.launch_graph(exec)?;
            return Ok(());
        }
        if self.mtp_chain_graphs.len() >= MAX_MTP_CHAIN_GRAPH_BUCKETS
            || self.mtp_chain_eager_only.contains(&key)
        {
            return self.launch_mtp_chain_steps(key);
        }
        let (free, _) = self.context.memory_info()?;
        if free < GRAPH_CAPTURE_FREE_FLOOR {
            self.mtp_chain_eager_only.insert(key);
            return self.launch_mtp_chain_steps(key);
        }
        self.launch_mtp_chain_steps(key)?;
        self.stream.synchronize()?;
        let timing_was_on = self.record_kernel_timing.get();
        self.record_kernel_timing.set(false);
        let captured = self
            .stream
            .begin_capture(CaptureMode::ThreadLocal)
            .map_err(ExecutorError::from)
            .and_then(|()| {
                let enqueued = self.launch_mtp_chain_steps(key);
                let graph = self.stream.end_capture().map_err(ExecutorError::from);
                enqueued.and(graph)
            });
        self.record_kernel_timing.set(timing_was_on);
        match captured.and_then(|graph| Ok(graph.instantiate()?)) {
            Ok(exec) => {
                self.mtp_chain_graphs.insert(key, exec);
            }
            Err(error) => {
                eprintln!(
                    "layer0-run: CUDA graph capture failed for MTP chain {key:?}, running it eagerly: {error}"
                );
                self.mtp_chain_eager_only.insert(key);
            }
        }
        Ok(())
    }

    /// Wave Q24 + D4 (`--mtp-single-graph`): executes a single-request (`batch == 1`) MTP
    /// absorb + full `draft_count`-step chain on GPU 1 with a SINGLE host synchronize at the
    /// end, running `post_launch` right after GPU 1's absorb + chain graph and async D2H
    /// copies are enqueued and before synchronizing GPU 1's stream (for Wave D4 rank-0 commit
    /// overlap). Returns `Ok(None)` when dynamic preconditions (e.g. QSA bucket boundary
    /// crossing across chained positions or context cap) require falling back to step-by-step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_mtp_absorb_and_chain_single_graph_with_post_launch(
        &mut self,
        request: Request,
        absorb_rows: usize,
        normed_embed_bf16: Vec<u16>,
        hidden: MtpHidden,
        draft_count: usize,
        glue_seconds: f64,
        post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<MtpSingleGraphRound>, ExecutorError> {
        self.step_mtp_absorb_and_chain_single_graph_inner(
            request,
            absorb_rows,
            normed_embed_bf16,
            hidden,
            draft_count,
            glue_seconds,
            false,
            post_launch,
        )
    }

    /// Wave v16 (`--mtp-tree-single-graph`): same as
    /// [`Self::step_mtp_absorb_and_chain_single_graph_with_post_launch`], also returning
    /// mapped root (`s = 0`) Top-K `(logits, global_ids)` so `Fork5` can draw its second
    /// root sibling on the host without launching separate eager frontier steps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_mtp_absorb_and_chain_single_graph_with_root_topk(
        &mut self,
        request: Request,
        absorb_rows: usize,
        normed_embed_bf16: Vec<u16>,
        hidden: MtpHidden,
        draft_count: usize,
        glue_seconds: f64,
        post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<MtpSingleGraphRound>, ExecutorError> {
        self.step_mtp_absorb_and_chain_single_graph_inner(
            request,
            absorb_rows,
            normed_embed_bf16,
            hidden,
            draft_count,
            glue_seconds,
            true,
            post_launch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_mtp_absorb_and_chain_single_graph_inner(
        &mut self,
        request: Request,
        absorb_rows: usize,
        normed_embed_bf16: Vec<u16>,
        hidden: MtpHidden,
        draft_count: usize,
        glue_seconds: f64,
        want_root_topk: bool,
        post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<MtpSingleGraphRound>, ExecutorError> {
        if !self.mtp_single_graph_active()
            || draft_count < 2
            || draft_count > self.max_decode_tokens() - 1
            || draft_count > MTP_SINGLE_GRAPH_MAX_STEPS
            || absorb_rows == 0
            || absorb_rows > self.max_decode_tokens()
            || self.kernel_timing
            || self.generation_logits.is_some()
            || self.topk_check_logits.is_some()
            || self.layer_inputs.is_some()
            || !self.tensors.contains_key("lm_head.sm80_w8a16_id_map")
        {
            return Ok(None);
        }
        self.context.make_current()?;
        let slot_index = self.validate_request(request)?;
        if self.slots[slot_index].is_pending() {
            return Err(ExecutorError::StepPending);
        }
        let old_base_pos = self.slots[slot_index].position;
        let new_base_pos = old_base_pos + absorb_rows as i64;
        if new_base_pos < 0 {
            return Ok(None);
        }
        let first_chain_pos = (new_base_pos + 1) as u32;
        let last_chain_pos = (new_base_pos + draft_count as i64 - 1) as u32;
        let Some(qsa_scratch) = &self.qsa else {
            return Ok(None);
        };
        if (last_chain_pos as usize) >= qsa_scratch.max_context {
            return Ok(None);
        }
        let reuse_qsa_selection = self.mtp_reuse_qsa_selection
            && qsa::visible_blocks(new_base_pos as u32) as usize > BLOCK_TOPK;
        let first_bucket = self.qsa_decode_bucket_for_pos(1, first_chain_pos);
        let last_bucket = self.qsa_decode_bucket_for_pos(1, last_chain_pos);
        let buckets_match = if reuse_qsa_selection {
            first_bucket.0 == last_bucket.0 && first_bucket.3 == last_bucket.3
        } else {
            first_bucket == last_bucket
        };
        if !buckets_match {
            return Ok(None);
        }
        let sampling_opt = self.samplers[slot_index].as_ref().map(|s| *s.sampling());
        let is_greedy = sampling_opt.is_none();
        if (!is_greedy || want_root_topk) && self.topk.is_none() {
            return Ok(None);
        }

        let absorb_decode = [DecodeRequest {
            request,
            tokens_bf16: Vec::new(),
            token_ids: Vec::new(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: Some(MtpGlueInput {
                normed_embed_bf16,
                hidden,
            }),
            device_inputs: false,
        }];
        self.validate_batch(&absorb_decode)?;
        self.slots[slot_index].begin_step(StepKind::GenerationDecode)?;
        self.slots[slot_index].uses_c1_shared_recurrent =
            self.c1_shared_recurrent_base.is_some() && absorb_rows > MAX_TOKENS;
        self.step_kind.set(StepKind::GenerationDecode);
        self.mtp_step.set(true);
        self.qsa_skip_ring_write.set(false);
        let greedy_absorb_root_topk = is_greedy && want_root_topk;
        self.head_topk.set(!is_greedy || greedy_absorb_root_topk);
        let use_topk20 = sampling_opt
            .is_some_and(|s| s.fits_topk_fast(topk_cuda::TOPK_FAST as u32, true))
            && self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_topk20);
        let absorb_topk20 = use_topk20
            || (greedy_absorb_root_topk
                && self
                    .topk_cuda
                    .as_ref()
                    .is_some_and(topk_cuda::TopkCudaBackend::has_topk20));
        self.head_topk_fast20.set(absorb_topk20);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(absorb_rows > 1);
        self.record_kernel_timing.set(false);

        let use_device_indirected_link = self.topk_cuda.as_ref().is_some_and(|topk_cuda| {
            (self.fast_argmax_cuda && topk_cuda.has_chain_link_v4())
                || topk_cuda.has_device_indirected_chain_link()
        });
        let run_result = (|| -> Result<MtpSingleGraphRound, ExecutorError> {
            let stage_started = Instant::now();
            let staged_absorb = self.stage_inputs(&absorb_decode)?;
            if use_device_indirected_link {
                let sg = self
                    .mtp_single_graph
                    .as_mut()
                    .expect("mtp_single_graph state");
                sg.staged_absorb_last_row.as_mut_slice()?[0] = (absorb_rows - 1) as i32;
                self.stream
                    .copy_from_host_async(&sg.staged_absorb_last_row, &sg.absorb_last_row)?;
            }
            if let Some(sampling) = sampling_opt {
                let sg = self
                    .mtp_single_graph
                    .as_mut()
                    .expect("mtp_single_graph state");
                {
                    let u_slice = sg.staged_uniform_u.as_mut_slice()?;
                    for (s, dst) in u_slice.iter_mut().take(draft_count).enumerate() {
                        let pos = (new_base_pos + 2 + s as i64) as u64;
                        *dst = sample::uniform(sampling.seed, pos, sample::Stream::Draft);
                    }
                }
                {
                    let p_slice = sg.staged_sampling_params.as_mut_slice()?;
                    p_slice[0] = sampling.temperature;
                    p_slice[1] = sampling.top_p;
                    p_slice[2] = (sampling.top_k as usize).clamp(1, sample::TOP_K_MAX) as f32;
                    p_slice[3] = 0.0;
                }
                self.stream.copy_from_host_prefix_async(
                    &sg.staged_uniform_u,
                    &sg.uniform_u,
                    draft_count,
                )?;
                self.stream
                    .copy_from_host_async(&sg.staged_sampling_params, &sg.sampling_params)?;
            }
            let stage_seconds = stage_started.elapsed().as_secs_f64();

            let enqueue_started = Instant::now();
            self.launch_step_graphed(&absorb_decode, staged_absorb)?;
            self.head_last_row_only.set(false);
            if greedy_absorb_root_topk {
                if let Some(topk) = &self.topk {
                    let row_offset = (absorb_rows - 1) * sample::TOP_K_MAX;
                    self.stream.copy_to_host_range_len_async(
                        &topk.logits,
                        row_offset,
                        &topk.host_logits,
                        sample::TOP_K_MAX,
                    )?;
                    self.stream.copy_to_host_range_len_async(
                        &topk.ids,
                        row_offset,
                        &topk.host_ids,
                        sample::TOP_K_MAX,
                    )?;
                }
                self.head_topk.set(false);
                self.head_topk_fast20.set(false);
            }
            // Wave Q24 + Q27: when absorb had > 5 rows (`qsa_extended_ring = true`),
            // `absorb` deferred QSA ring writes into `ring_snapshots`; copy the
            // committed open-group rows into `caches.ring` asynchronously on the
            // same stream before `chain_graph` reads them.
            if staged_absorb.qsa_extended_ring {
                let first_pos = (old_base_pos + 1) as usize;
                let accepted = absorb_rows - 1;
                let last_pos = first_pos + accepted;
                let rem = (last_pos + 1) % COMPRESS_RATIO;
                if rem > 0 {
                    let start_k = (accepted + 1).saturating_sub(rem);
                    for caches in self.states.iter().filter_map(LayerPools::qsa) {
                        let snapshots = caches
                            .ring_snapshots
                            .as_ref()
                            .expect("k8 QSA ring snapshots allocated");
                        for k in start_k..=accepted {
                            let pos = first_pos + k;
                            let src = (slot_index * self.decode_slot_stride + k) * INDEX_DIM;
                            let dst = (slot_index * RING + (pos % RING)) * INDEX_DIM;
                            self.stream.copy_device_range(
                                snapshots,
                                src,
                                &caches.ring,
                                dst,
                                INDEX_DIM,
                            )?;
                        }
                    }
                }
            }
            if reuse_qsa_selection && absorb_rows > 1 {
                // Wave D3 (`--mtp-reuse-qsa-selection`): copy absorb's final row
                // (`absorb_rows - 1`, stride `SELECTION_STRIDE = 2052` i32s) into row 0
                // asynchronously on `self.stream` so Layer 48's chained M=1 steps reuse
                // it directly. Non-overlapping because `absorb_rows > 1` => src >= SELECTION_STRIDE,
                // and strictly causal because every selected token is `<= new_base_pos < chain_pos`.
                let src = (absorb_rows - 1) * SELECTION_STRIDE;
                for caches in self.states.iter().filter_map(LayerPools::qsa) {
                    self.stream.copy_device_range(
                        &caches.selection,
                        src,
                        &caches.selection,
                        0,
                        SELECTION_STRIDE,
                    )?;
                }
            }
            if let Some(qsa) = &mut self.qsa {
                qsa.max_position = last_chain_pos;
            }
            let (qsa_splits, qsa_scores_tokens, qsa_selector, qsa_decode_cuda) =
                if reuse_qsa_selection {
                    (last_bucket.0, 0, qsa::Selector::Single, last_bucket.3)
                } else {
                    last_bucket
                };
            let chain_key = MtpChainGraphKey {
                batch: 1,
                absorb_last_row: if use_device_indirected_link {
                    None
                } else {
                    Some((absorb_rows - 1) as u32)
                },
                draft_count: draft_count as u32,
                is_greedy,
                head_topk_fast20: use_topk20,
                qsa_splits,
                qsa_scores_tokens,
                qsa_selector,
                qsa_decode_cuda,
                qsa_contiguous_pages: (self.qsa_decode_fast
                    || qsa_decode_cuda
                    || self.qsa_scores_cuda_decode)
                    && staged_absorb.qsa_contiguous_pages,
                qsa_reuse_selection: reuse_qsa_selection,
                marlin_dense_fast_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.fast_decode_enabled()),
                marlin_dense_n32_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.n32_decode_enabled()),
                marlin_dense_sk4_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.sk4_decode_enabled()),
                marlin_dense_batch_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.batch_decode_enabled()),
            };
            self.launch_mtp_chain_graphed(chain_key)?;

            let sg = self
                .mtp_single_graph
                .as_ref()
                .expect("mtp_single_graph state");
            self.stream.copy_to_host_range_len_async(
                &sg.chain_tokens_out,
                0,
                &sg.host_tokens_out,
                draft_count,
            )?;
            if !is_greedy {
                let k_len = draft_count * sample::TOP_K_MAX;
                self.stream.copy_to_host_range_len_async(
                    &sg.chain_topk_vals_out,
                    0,
                    &sg.host_topk_vals_out,
                    k_len,
                )?;
                self.stream.copy_to_host_range_len_async(
                    &sg.chain_topk_ids_out,
                    0,
                    &sg.host_topk_ids_out,
                    k_len,
                )?;
            }
            let enqueue_seconds = enqueue_started.elapsed().as_secs_f64();

            post_launch()?;
            self.context.make_current()?;

            let wait_started = Instant::now();
            self.stream.record_event()?.synchronize()?;
            let wait_seconds = wait_started.elapsed().as_secs_f64();

            let dl_started = Instant::now();
            let sg = self
                .mtp_single_graph
                .as_ref()
                .expect("mtp_single_graph state");
            let drafts: Vec<i32> = sg.host_tokens_out.as_slice()?[..draft_count].to_vec();
            let mut proposals = Vec::new();
            let mut confidences = Vec::new();
            let mut root_topk = None;
            if let Some(sampling) = sampling_opt {
                let vals = &sg.host_topk_vals_out.as_slice()?[..draft_count * sample::TOP_K_MAX];
                let ids = &sg.host_topk_ids_out.as_slice()?[..draft_count * sample::TOP_K_MAX];
                if want_root_topk {
                    root_topk = Some((
                        vals[..sample::TOP_K_MAX].to_vec(),
                        ids[..sample::TOP_K_MAX].to_vec(),
                    ));
                }
                for s in 0..draft_count {
                    let row_vals = &vals[s * sample::TOP_K_MAX..(s + 1) * sample::TOP_K_MAX];
                    let row_ids = &ids[s * sample::TOP_K_MAX..(s + 1) * sample::TOP_K_MAX];
                    let pos = (new_base_pos + 2 + s as i64) as u64;
                    if let Some(mut prop) = sample::draft(row_vals, row_ids, &sampling, pos) {
                        if prop.token != drafts[s] && prop.q.iter().any(|(id, _)| *id == drafts[s])
                        {
                            prop.token = drafts[s];
                        }
                        if prop.token == drafts[s] {
                            confidences.push(prop.drawn_prob());
                            proposals.push(prop);
                        } else {
                            confidences.push(0.0);
                        }
                    } else {
                        confidences.push(0.0);
                    }
                }
            } else if greedy_absorb_root_topk && let Some(topk) = &self.topk {
                let vals = &topk.host_logits.as_slice()?[..sample::TOP_K_MAX];
                let ids = &topk.host_ids.as_slice()?[..sample::TOP_K_MAX];
                root_topk = Some(self.draft_candidates(vals, ids));
            }
            let download_seconds = dl_started.elapsed().as_secs_f64();

            let commit_started = Instant::now();
            self.slots[slot_index].position = new_base_pos + (draft_count as i64 - 1);
            // Steps 1..=min(draft_count-1, 5) write `caches.ring`; step 6 skips ring write (B1).
            let max_ring_pos = new_base_pos + ((draft_count - 1).min(5) as i64);
            self.slots[slot_index].qsa_ring_max_written = self.slots[slot_index]
                .qsa_ring_max_written
                .max(max_ring_pos);
            self.slots[slot_index].recurrent_index = 0;
            self.slots[slot_index].finish_step()?;
            self.scratch.output_tokens[slot_index] = 1;
            self.scratch.output_compact[slot_index][0] = 0;
            self.scratch.output_generation[slot_index] = request.generation;
            self.scratch.latest_step = [false; MAX_REQUESTS];
            self.scratch.last_step_head_compacted = false;
            self.scratch.latest_step[slot_index] = true;
            let commit_seconds = commit_started.elapsed().as_secs_f64();

            Ok(MtpSingleGraphRound {
                drafts,
                proposals,
                confidences,
                is_sampled: !is_greedy,
                root_topk,
                phases: mtp::DraftPhaseTiming {
                    glue_seconds,
                    stage_seconds,
                    enqueue_seconds,
                    wait_seconds,
                    download_seconds,
                    commit_seconds,
                },
            })
        })();

        self.step_kind.set(StepKind::Reference);
        self.mtp_step.set(false);
        self.head_topk.set(false);
        self.head_topk_fast20.set(false);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(false);
        self.qsa_skip_ring_write.set(false);
        self.record_kernel_timing.set(false);
        match run_result {
            Ok(round) => Ok(Some(round)),
            Err(error) => {
                let _ = self.context.make_current();
                // Drain any async H2D/D2H transfers already enqueued before the error
                // so executor-owned pinned buffers (shared staging, QSA staging, and
                // single-graph host buffers) do not remain permanently HostInFlight.
                let _ = self.stream.synchronize();
                if let Some(aux) = &self.moe_aux {
                    let _ = aux.stream.synchronize();
                }
                self.timed_kernels.borrow_mut().clear();
                // Invalidate partially updated scratch and page-table cache state.
                self.scratch.latest_step = [false; MAX_REQUESTS];
                self.scratch.last_step_head_compacted = false;
                self.scratch.output_tokens[slot_index] = 0;
                self.scratch.device_has_pending = DeviceHasPending::Unknown;
                if let Some(qsa) = &mut self.qsa {
                    qsa.last_page_table_slots.clear();
                }
                if self.slots[slot_index].is_pending() {
                    let _ = self.slots[slot_index].abort_step();
                }
                Err(error)
            }
        }
    }

    /// Wave P4a (`--mtp-batch-fast` + `--mtp-single-graph`): executes a multi-request
    /// (`batch = 2..=8`) MTP absorb (with batch `head_last_row_only` gather + uneven graph
    /// capture) plus the full `draft_count`-step uniform chain in one GPU chain graph and
    /// a SINGLE host synchronize at the end, running `post_launch` right after GPU 1's
    /// absorb + chain + async D2H are enqueued. Returns `Ok(None)` cleanly to fall back
    /// to step-by-step when dynamic preconditions (e.g. QSA bucket boundary crossing) do
    /// not hold.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_mtp_absorb_and_chain_batch_graph_with_post_launch(
        &mut self,
        requests: &[Request],
        absorb_counts: &[usize],
        normed_embeds_bf16: Vec<Vec<u16>>,
        hiddens: Vec<MtpHidden>,
        draft_count: usize,
        glue_seconds: f64,
        post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<MtpBatchGraphRound>, ExecutorError> {
        let batch_len = requests.len();
        if !self.mtp_batch_fast_chain_active()
            || batch_len < 2
            || batch_len > MAX_MTP_BATCH_CHAIN
            || absorb_counts.len() != batch_len
            || normed_embeds_bf16.len() != batch_len
            || hiddens.len() != batch_len
            || draft_count < 2
            || draft_count > self.max_decode_tokens() - 1
            || draft_count > MTP_SINGLE_GRAPH_MAX_STEPS
            || self.kernel_timing
            || self.generation_logits.is_some()
            || self.topk_check_logits.is_some()
            || self.layer_inputs.is_some()
            || !self.tensors.contains_key("lm_head.sm80_w8a16_id_map")
        {
            return Ok(None);
        }
        let total_absorb_rows: usize = absorb_counts.iter().sum();
        if total_absorb_rows > self.max_flat_rows
            || absorb_counts
                .iter()
                .any(|&c| c == 0 || c > self.max_decode_tokens())
        {
            return Ok(None);
        }
        self.context.make_current()?;
        let mut slot_indices = Vec::with_capacity(batch_len);
        let mut old_base_pos = Vec::with_capacity(batch_len);
        let mut new_base_pos = Vec::with_capacity(batch_len);
        let mut first_chain_max_pos = 0u32;
        let mut last_chain_max_pos = 0u32;
        let Some(qsa_scratch) = &self.qsa else {
            return Ok(None);
        };
        let qsa_max_context = qsa_scratch.max_context;
        for (b, &request) in requests.iter().enumerate() {
            let slot_index = self.validate_request(request)?;
            if self.slots[slot_index].is_pending() {
                return Err(ExecutorError::StepPending);
            }
            let old_pos = self.slots[slot_index].position;
            let new_pos = old_pos + absorb_counts[b] as i64;
            if new_pos < 0 {
                return Ok(None);
            }
            let first_pos = (new_pos + 1) as u32;
            let last_pos = (new_pos + draft_count as i64 - 1) as u32;
            if (last_pos as usize) >= qsa_max_context {
                return Ok(None);
            }
            first_chain_max_pos = first_chain_max_pos.max(first_pos);
            last_chain_max_pos = last_chain_max_pos.max(last_pos);
            slot_indices.push(slot_index);
            old_base_pos.push(old_pos);
            new_base_pos.push(new_pos);
        }
        let reuse_qsa_selection = self.mtp_reuse_qsa_selection
            && new_base_pos
                .iter()
                .all(|&pos| qsa::visible_blocks(pos as u32) as usize > BLOCK_TOPK);
        let first_bucket = self.qsa_decode_bucket_for_pos(batch_len as u32, first_chain_max_pos);
        let last_bucket = self.qsa_decode_bucket_for_pos(batch_len as u32, last_chain_max_pos);
        let buckets_match = if reuse_qsa_selection {
            first_bucket.0 == last_bucket.0 && first_bucket.3 == last_bucket.3
        } else {
            first_bucket == last_bucket
        };
        if !buckets_match {
            return Ok(None);
        }
        let samplings: Vec<Option<sample::Sampling>> = slot_indices
            .iter()
            .map(|&slot| self.samplers[slot].as_ref().map(|s| *s.sampling()))
            .collect();
        let is_greedy = samplings.iter().all(Option::is_none);
        if !is_greedy && self.topk.is_none() {
            return Ok(None);
        }

        let absorb_decode: Vec<DecodeRequest> = requests
            .iter()
            .zip(normed_embeds_bf16)
            .zip(hiddens)
            .map(|((&request, normed_embed_bf16), hidden)| DecodeRequest {
                request,
                tokens_bf16: Vec::new(),
                token_ids: Vec::new(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: Some(MtpGlueInput {
                    normed_embed_bf16,
                    hidden,
                }),
                device_inputs: false,
            })
            .collect();
        self.validate_batch(&absorb_decode)?;
        for (begun, &slot_index) in slot_indices.iter().enumerate() {
            if let Err(error) = self.slots[slot_index].begin_step(StepKind::GenerationDecode) {
                for &prev in &slot_indices[..begun] {
                    let _ = self.slots[prev].abort_step();
                }
                return Err(error);
            }
            self.slots[slot_index].uses_c1_shared_recurrent = false;
        }
        self.step_kind.set(StepKind::GenerationDecode);
        self.mtp_step.set(true);
        self.qsa_skip_ring_write.set(false);
        self.head_topk.set(!is_greedy);
        let use_topk20 = !is_greedy
            && self
                .topk_cuda
                .as_ref()
                .is_some_and(topk_cuda::TopkCudaBackend::has_topk20)
            && topk_cuda::TopkCudaBackend::splits_for_step(
                batch_len as u32,
                self.head_vocab_rows(),
            )
            .is_some()
            && samplings
                .iter()
                .flatten()
                .all(|s| s.fits_topk_fast(topk_cuda::TOPK_FAST as u32, true));
        self.head_topk_fast20.set(use_topk20);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(total_absorb_rows > batch_len);
        self.record_kernel_timing.set(false);

        let run_result = (|| -> Result<MtpBatchGraphRound, ExecutorError> {
            let stage_started = Instant::now();
            let staged_absorb = self.stage_inputs(&absorb_decode)?;
            {
                let sg = self
                    .mtp_single_graph
                    .as_mut()
                    .expect("mtp_single_graph state");
                let bc = sg
                    .batch_chain
                    .as_mut()
                    .expect("mtp_batch_fast chain buffers");
                {
                    let init_pos = bc.staged_init_positions.as_mut_slice()?;
                    for (b, &pos) in new_base_pos.iter().enumerate() {
                        init_pos[b] = (pos + 1) as i32;
                    }
                }
                self.stream.copy_from_host_prefix_async(
                    &bc.staged_init_positions,
                    &bc.init_positions,
                    batch_len,
                )?;
                {
                    let params = bc.staged_sampling_params.as_mut_slice()?;
                    for (b, sampling_opt) in samplings.iter().enumerate() {
                        let base = b * 4;
                        if let Some(sampling) = sampling_opt {
                            params[base] = sampling.temperature;
                            params[base + 1] = sampling.top_p;
                            params[base + 2] =
                                (sampling.top_k as usize).clamp(1, sample::TOP_K_MAX) as f32;
                            params[base + 3] = 0.0;
                        } else {
                            params[base] = 0.0;
                            params[base + 1] = 0.0;
                            params[base + 2] = 0.0;
                            params[base + 3] = 1.0;
                        }
                    }
                }
                self.stream.copy_from_host_prefix_async(
                    &bc.staged_sampling_params,
                    &bc.sampling_params,
                    batch_len * 4,
                )?;
                if !is_greedy {
                    let u_slice = bc.staged_uniform_u.as_mut_slice()?;
                    for s in 0..draft_count {
                        for (b, sampling_opt) in samplings.iter().enumerate() {
                            let idx = s * batch_len + b;
                            u_slice[idx] = match sampling_opt {
                                Some(sampling) => {
                                    let pos = (new_base_pos[b] + 2 + s as i64) as u64;
                                    sample::uniform(sampling.seed, pos, sample::Stream::Draft)
                                }
                                None => 0.0,
                            };
                        }
                    }
                    self.stream.copy_from_host_prefix_async(
                        &bc.staged_uniform_u,
                        &bc.uniform_u,
                        draft_count * batch_len,
                    )?;
                }
            }
            let stage_seconds = stage_started.elapsed().as_secs_f64();

            let enqueue_started = Instant::now();
            self.launch_step_graphed(&absorb_decode, staged_absorb)?;
            self.head_last_row_only.set(false);
            if staged_absorb.qsa_extended_ring {
                for (b, &slot_index) in slot_indices.iter().enumerate() {
                    let first_pos = (old_base_pos[b] + 1) as usize;
                    let accepted = absorb_counts[b] - 1;
                    let last_pos = first_pos + accepted;
                    let rem = (last_pos + 1) % COMPRESS_RATIO;
                    if rem > 0 {
                        let start_k = (accepted + 1).saturating_sub(rem);
                        for caches in self.states.iter().filter_map(LayerPools::qsa) {
                            let snapshots = caches
                                .ring_snapshots
                                .as_ref()
                                .expect("k8 QSA ring snapshots allocated");
                            for k in start_k..=accepted {
                                let pos = first_pos + k;
                                let src = (slot_index * self.decode_slot_stride + k) * INDEX_DIM;
                                let dst = (slot_index * RING + (pos % RING)) * INDEX_DIM;
                                self.stream.copy_device_range(
                                    snapshots,
                                    src,
                                    &caches.ring,
                                    dst,
                                    INDEX_DIM,
                                )?;
                            }
                        }
                    }
                }
            }
            if reuse_qsa_selection && total_absorb_rows > batch_len {
                // Wave v16: extend `--mtp-reuse-qsa-selection` to batched MTP chains.
                // Each request `b`'s last absorb row `src_row >= b`, so ascending copies
                // `src_row -> b` are strictly non-overlapping and preserve causality.
                for caches in self.states.iter().filter_map(LayerPools::qsa) {
                    for b in 0..batch_len {
                        let src_row =
                            self.scratch.output_compact[slot_indices[b]][absorb_counts[b] - 1];
                        debug_assert!(src_row >= b);
                        if src_row != b {
                            self.stream.copy_device_range(
                                &caches.selection,
                                src_row * SELECTION_STRIDE,
                                &caches.selection,
                                b * SELECTION_STRIDE,
                                SELECTION_STRIDE,
                            )?;
                        }
                    }
                }
            }
            if let Some(qsa) = &mut self.qsa {
                qsa.max_position = last_chain_max_pos;
            }
            let (qsa_splits, qsa_scores_tokens, qsa_selector, qsa_decode_cuda) =
                if reuse_qsa_selection {
                    (last_bucket.0, 0, qsa::Selector::Single, last_bucket.3)
                } else {
                    last_bucket
                };
            let chain_key = MtpChainGraphKey {
                batch: batch_len as u32,
                absorb_last_row: None,
                draft_count: draft_count as u32,
                is_greedy,
                head_topk_fast20: use_topk20,
                qsa_splits,
                qsa_scores_tokens,
                qsa_selector,
                qsa_decode_cuda,
                qsa_contiguous_pages: (self.qsa_decode_fast
                    || qsa_decode_cuda
                    || self.qsa_scores_cuda_decode)
                    && staged_absorb.qsa_contiguous_pages,
                qsa_reuse_selection: reuse_qsa_selection,
                marlin_dense_fast_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.fast_decode_enabled()),
                marlin_dense_n32_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.n32_decode_enabled()),
                marlin_dense_sk4_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.sk4_decode_enabled()),
                marlin_dense_batch_decode: self
                    .marlin_dense
                    .as_ref()
                    .is_some_and(|dense| dense.batch_decode_enabled()),
            };
            self.launch_mtp_chain_graphed(chain_key)?;

            let sg = self
                .mtp_single_graph
                .as_ref()
                .expect("mtp_single_graph state");
            let bc = sg
                .batch_chain
                .as_ref()
                .expect("mtp_batch_fast chain buffers");
            let total_chain_slots = draft_count * batch_len;
            self.stream.copy_to_host_range_len_async(
                &bc.chain_tokens_out,
                0,
                &bc.host_tokens_out,
                total_chain_slots,
            )?;
            if !is_greedy {
                let k_len = total_chain_slots * sample::TOP_K_MAX;
                self.stream.copy_to_host_range_len_async(
                    &bc.chain_topk_vals_out,
                    0,
                    &bc.host_topk_vals_out,
                    k_len,
                )?;
                self.stream.copy_to_host_range_len_async(
                    &bc.chain_topk_ids_out,
                    0,
                    &bc.host_topk_ids_out,
                    k_len,
                )?;
            }
            let enqueue_seconds = enqueue_started.elapsed().as_secs_f64();

            post_launch()?;
            self.context.make_current()?;

            let wait_started = Instant::now();
            self.stream.record_event()?.synchronize()?;
            let wait_seconds = wait_started.elapsed().as_secs_f64();

            let dl_started = Instant::now();
            let sg = self
                .mtp_single_graph
                .as_ref()
                .expect("mtp_single_graph state");
            let bc = sg
                .batch_chain
                .as_ref()
                .expect("mtp_batch_fast chain buffers");
            let raw_tokens = &bc.host_tokens_out.as_slice()?[..total_chain_slots];
            let mut drafts: Vec<Vec<i32>> = (0..batch_len)
                .map(|_| Vec::with_capacity(draft_count))
                .collect();
            let mut proposals: Vec<Vec<sample::Proposal>> =
                (0..batch_len).map(|_| Vec::new()).collect();
            let mut confidences: Vec<Vec<f32>> =
                (0..draft_count).map(|_| vec![1.0_f32; batch_len]).collect();
            for s in 0..draft_count {
                for b in 0..batch_len {
                    drafts[b].push(raw_tokens[s * batch_len + b]);
                }
            }
            if !is_greedy {
                let vals =
                    &bc.host_topk_vals_out.as_slice()?[..total_chain_slots * sample::TOP_K_MAX];
                let ids =
                    &bc.host_topk_ids_out.as_slice()?[..total_chain_slots * sample::TOP_K_MAX];
                for s in 0..draft_count {
                    for (b, sampling_opt) in samplings.iter().enumerate() {
                        let Some(sampling) = sampling_opt else {
                            continue;
                        };
                        let slot_flat = s * batch_len + b;
                        let row_vals = &vals
                            [slot_flat * sample::TOP_K_MAX..(slot_flat + 1) * sample::TOP_K_MAX];
                        let row_ids = &ids
                            [slot_flat * sample::TOP_K_MAX..(slot_flat + 1) * sample::TOP_K_MAX];
                        let pos = (new_base_pos[b] + 2 + s as i64) as u64;
                        let picked = drafts[b][s];
                        if let Some(mut prop) = sample::draft(row_vals, row_ids, sampling, pos) {
                            if prop.token != picked && prop.q.iter().any(|(id, _)| *id == picked) {
                                prop.token = picked;
                            }
                            if prop.token == picked {
                                confidences[s][b] = prop.drawn_prob();
                                proposals[b].push(prop);
                            } else {
                                confidences[s][b] = 0.0;
                            }
                        } else {
                            confidences[s][b] = 0.0;
                        }
                    }
                }
            }
            let download_seconds = dl_started.elapsed().as_secs_f64();

            let commit_started = Instant::now();
            self.scratch.latest_step = [false; MAX_REQUESTS];
            self.scratch.last_step_head_compacted = false;
            for (b, (&request, &slot_index)) in requests.iter().zip(&slot_indices).enumerate() {
                self.slots[slot_index].position = new_base_pos[b] + (draft_count as i64 - 1);
                let max_ring_pos = new_base_pos[b] + ((draft_count - 1).min(5) as i64);
                self.slots[slot_index].qsa_ring_max_written = self.slots[slot_index]
                    .qsa_ring_max_written
                    .max(max_ring_pos);
                self.slots[slot_index].recurrent_index = 0;
                self.slots[slot_index].finish_step()?;
                self.scratch.output_tokens[slot_index] = 1;
                self.scratch.output_compact[slot_index][0] = b;
                self.scratch.output_generation[slot_index] = request.generation;
                self.scratch.latest_step[slot_index] = true;
            }
            let commit_seconds = commit_started.elapsed().as_secs_f64();

            Ok(MtpBatchGraphRound {
                drafts,
                proposals,
                confidences,
                has_sampled: !is_greedy,
                phases: mtp::DraftPhaseTiming {
                    glue_seconds,
                    stage_seconds,
                    enqueue_seconds,
                    wait_seconds,
                    download_seconds,
                    commit_seconds,
                },
            })
        })();

        self.step_kind.set(StepKind::Reference);
        self.mtp_step.set(false);
        self.head_topk.set(false);
        self.head_topk_fast20.set(false);
        self.head_topk_presence20.set(false);
        self.head_topk_batch_presence20.set(false);
        self.head_last_row_only.set(false);
        self.qsa_skip_ring_write.set(false);
        self.record_kernel_timing.set(false);
        match run_result {
            Ok(round) => Ok(Some(round)),
            Err(error) => {
                let _ = self.context.make_current();
                let _ = self.stream.synchronize();
                if let Some(aux) = &self.moe_aux {
                    let _ = aux.stream.synchronize();
                }
                self.timed_kernels.borrow_mut().clear();
                self.scratch.latest_step = [false; MAX_REQUESTS];
                self.scratch.last_step_head_compacted = false;
                for &slot_index in &slot_indices {
                    self.scratch.output_tokens[slot_index] = 0;
                    if self.slots[slot_index].is_pending() {
                        let _ = self.slots[slot_index].abort_step();
                    }
                }
                self.scratch.device_has_pending = DeviceHasPending::Unknown;
                if let Some(qsa) = &mut self.qsa {
                    qsa.last_page_table_slots.clear();
                }
                Err(error)
            }
        }
    }

    fn stage_inputs(&mut self, batch: &[DecodeRequest]) -> Result<StagedStep, ExecutorError> {
        let prepared = self.prepare_host_staging(batch)?;
        self.upload_prepared_staging(prepared, batch)
    }

    fn prepare_host_staging(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<PreparedHostStaging, ExecutorError> {
        self.prepare_host_staging_with(batch, None)
            .map(|(prepared, _)| prepared)
    }

    fn prepare_host_staging_with(
        &mut self,
        batch: &[DecodeRequest],
        lookahead: Option<PreparedPleAndEmbed>,
    ) -> Result<(PreparedHostStaging, bool), ExecutorError> {
        // Only the compact prefix is ever read on device (grids are sized by
        // token/request counts), so zero and upload just that prefix; the
        // uploaded bytes for every read region are unchanged.
        let stage_started = Instant::now();
        let mut stage = StageTiming::default();
        let fast = self.fast_pipeline_stage;
        let fast_ple = self.fast_ple_stage;
        let prefill_madvise = self.step_kind.get().is_prefill();
        let total: usize = batch.iter().map(DecodeRequest::token_count).sum();
        let stride = self.decode_slot_stride;
        if !prefill_madvise
            && self.c1_shared_recurrent_base.is_some()
            && batch.iter().any(|decode| decode.token_count() > MAX_TOKENS)
            && (batch.len() > 1 || self.has_other_pending_c1_shared_recurrent_owner(batch))
        {
            return Err(ExecutorError::InvalidBatch(
                "c1_shared_recurrent_k8 allows >5 decode tokens only for batch == 1 with no other \
                 pending >5-token decode step"
                    .to_owned(),
            ));
        }
        let lengths = staging_lengths_with_stride(batch.len(), total, stride);
        let active_tree = self.active_tree_step.get();
        let tree_mode = active_tree.is_some();
        let qsa_skip_ring_write =
            self.qsa.is_some() && !prefill_madvise && self.qsa_skip_ring_write.get();
        let qsa_extended_ring = self.qsa.is_some()
            && !prefill_madvise
            && !qsa_skip_ring_write
            && (tree_mode
                || (stride > MAX_TOKENS
                    && batch.iter().any(|decode| decode.token_count() > MAX_TOKENS)));
        for decode in batch {
            let slot = &mut self.slots[decode.request.slot_index()];
            slot.step_tokens[..decode.token_ids.len()].copy_from_slice(&decode.token_ids);
            slot.used_qsa_ring_snapshot = qsa_extended_ring;
            slot.active_tree = active_tree;
        }
        let matched_lookahead = lookahead.filter(|cached| {
            batch.len() == 1
                && batch[0].mtp_glue.is_none()
                && !batch[0].device_inputs
                && batch[0].tokens_bf16.is_empty()
                && batch[0].request == cached.request
                && {
                    let slot = &self.slots[batch[0].request.slot_index()];
                    slot.position == cached.expected_position
                        && slot.ngram_context == cached.expected_ngram_context
                }
                && batch[0].token_ids == cached.token_ids
                && cached.embed_bf16.len() == batch[0].token_ids.len() * HIDDEN_SIZE
                && cached.ple_bf16.as_ref().map(Vec::len)
                    == self
                        .ple
                        .as_ref()
                        .map(|_| batch[0].token_ids.len() * PLE_EMBED)
        });
        let lookahead_hit = matched_lookahead.is_some();
        // PLE n-gram ids first (they need only token ids and the committed
        // context), then non-blocking prefetches of the PLE rows and the
        // embedding rows this step will gather: the kernel pages them in
        // while the rest of staging runs, instead of the gather faulting
        // on each scattered row of the ~51 GB mapped table serially. Under
        // `--fast-ple-stage` (Unit P26v2) we skip the serial top-of-staging
        // `madvise` loops: decode/verify rows are already paged in ahead of
        // time by the 2-thread async `PlePrefetcher`, while unprefetched
        // prefill chunks issue per-chunk parallel `madvise(MADV_WILLNEED)`
        // inside `PleGatherPool` right before gathering each chunk.
        let mut ple_ids_seconds = 0.0f64;
        if !lookahead_hit && let Some(ple) = &mut self.ple {
            let ids_started = Instant::now();
            ple.ids_scratch.clear();
            ple.ids_scratch.reserve(total * ple.host.hash.heads());
            for decode in batch {
                let slot = &self.slots[decode.request.slot_index()];
                if let Some(tree) = active_tree {
                    ple.host.hash.ids_into_tree(
                        &decode.token_ids,
                        tree.parents_slice(),
                        &slot.ngram_context,
                        &mut ple.ids_scratch,
                    );
                } else {
                    ple.host.hash.ids_into(
                        &decode.token_ids,
                        &slot.ngram_context,
                        &mut ple.ids_scratch,
                    );
                }
            }
            ple_ids_seconds = ids_started.elapsed().as_secs_f64();
            if !fast_ple {
                let prefetch_started = Instant::now();
                ple.host.prefetch(&ple.ids_scratch);
                stage.ple_prefetch_seconds = prefetch_started.elapsed().as_secs_f64();
            }
        }
        let embed_table = self
            .embedding
            .as_ref()
            .zip(self.embed_ref)
            .map(|(host, r)| host.bytes_at(r));
        if !lookahead_hit
            && !fast_ple
            && let Some(table) = embed_table
        {
            let prefetch_started = Instant::now();
            for decode in batch {
                if decode.mtp_glue.is_some()
                    || decode.device_inputs
                    || !decode.tokens_bf16.is_empty()
                {
                    continue;
                }
                for &id in &decode.token_ids {
                    prefetch_embedding_row(table, id);
                }
            }
            stage.ple_prefetch_seconds += prefetch_started.elapsed().as_secs_f64();
        }
        let fused_token_stage = !lookahead_hit
            && fast_ple
            && self.ple_pool.is_some()
            && embed_table.is_some()
            && batch
                .iter()
                .all(|d| d.mtp_glue.is_none() && !d.device_inputs && d.tokens_bf16.is_empty());
        let mut fused_token_ids = Vec::with_capacity(if fused_token_stage { total } else { 0 });
        // Device hidden rows (MTP) never pass through the inputs staging.
        let device_hidden = batch[0]
            .mtp_glue
            .as_ref()
            .and_then(MtpGlueInput::device_hidden);
        let mtp = batch.iter().any(|decode| decode.mtp_glue.is_some());
        let all_mtp = batch.iter().all(|decode| decode.mtp_glue.is_some());
        let has_entry_pending = batch.iter().any(|decode| decode.entry_pending.is_some());
        let pending_mode = if !fast {
            PendingStageMode::Legacy
        } else if !mtp && !has_entry_pending {
            PendingStageMode::AllZero
        } else if all_mtp {
            PendingStageMode::AllMtp
        } else {
            PendingStageMode::Mixed
        };
        let mut hidden_first_rows = [0u64; 2];
        let mut device_hidden_overflow = false;
        if !fast && !lookahead_hit && !fused_token_stage && device_hidden.is_none() {
            self.staging.inputs.as_mut_slice()?[..lengths.inputs].fill(0);
        }
        match pending_mode {
            PendingStageMode::Legacy | PendingStageMode::Mixed => {
                self.staging.pending_block.as_mut_slice()?[..lengths.pending_block].fill(0);
                self.staging.pending_injection.as_mut_slice()?[..lengths.pending_injection].fill(0);
                self.staging.has_pending.as_mut_slice()?[..lengths.has_pending].fill(0);
            }
            PendingStageMode::AllZero => {
                if self.scratch.device_has_pending != DeviceHasPending::AllZero {
                    self.staging.has_pending.as_mut_slice()?.fill(0);
                }
            }
            PendingStageMode::AllMtp => {
                // Layer 48's `hc_down_epilogue` overwrites `scratch.pending_injection`
                // on every drafter step, so always re-zero it before an MTP step.
                self.staging.pending_injection.as_mut_slice()?[..lengths.pending_injection].fill(0);
                if self.scratch.device_has_pending != DeviceHasPending::AllOne {
                    self.staging.has_pending.as_mut_slice()?.fill(1);
                }
            }
        }
        let mut compact = 0;
        self.scratch.latest_step = [false; MAX_REQUESTS];
        self.scratch.last_step_head_compacted = false;
        {
            let staging = &mut self.staging;
            let token_request_slice = staging.token_request.as_mut_slice()?;
            let query_starts_slice = staging.query_starts.as_mut_slice()?;
            for (request_index, decode) in batch.iter().enumerate() {
                let slot_index = decode.request.slot_index();
                let recurrent_index = self.slots[slot_index].recurrent_index;
                let token_count = decode.token_count();
                query_starts_slice[request_index] = compact as i32;
                self.scratch.output_tokens[slot_index] = token_count;
                self.scratch.output_generation[slot_index] = decode.request.generation;
                self.scratch.latest_step[slot_index] = true;
                if !fast || self.has_gdn || self.ple.is_some() {
                    staging.conv_indices.as_mut_slice()?[request_index] = slot_index as i32 + 1;
                }
                if !fast || self.has_gdn {
                    if prefill_madvise && (stride > MAX_TOKENS || self.gdn_delta_replay) {
                        // Prefill GDN kernels (`gdn_conv_prefill`, `gdn_conv_final_state`,
                        // `gdn_prefill_warp`, `gdn_chunk64_*`) use stride 5. Map each slot's
                        // final state (logical 0) to offset 0 and, if `recurrent_index > 0`,
                        // its initial state to offset 1 (`init_tok = 1 < 5`).
                        staging.causal_conv_indices.as_mut_slice()?[request_index * MAX_TOKENS] =
                            slot_index as i32 + 1;
                        staging.conv_accepted.as_mut_slice()?[request_index] = 1;
                        let recurrent_slice = staging.recurrent_indices.as_mut_slice()?;
                        recurrent_slice[request_index * MAX_TOKENS] =
                            (1 + slot_index * self.recurrent_slot_stride) as i32;
                        if recurrent_index == 0 {
                            staging.recurrent_accepted.as_mut_slice()?[request_index] = 1;
                        } else {
                            let init_row = if let Some(shared_base) = self.c1_shared_recurrent_base
                                && recurrent_index >= MAX_TOKENS
                            {
                                shared_base + (recurrent_index - MAX_TOKENS)
                            } else {
                                1 + slot_index * self.recurrent_slot_stride + recurrent_index
                            };
                            recurrent_slice[request_index * MAX_TOKENS + 1] = init_row as i32;
                            staging.recurrent_accepted.as_mut_slice()?[request_index] = 2;
                        }
                    } else if self.gdn_delta_replay {
                        staging.causal_conv_indices.as_mut_slice()?[request_index * stride] =
                            slot_index as i32 + 1;
                        staging.conv_accepted.as_mut_slice()?[request_index] = 1;
                        if let Some(dr_scratch) = &mut self.gdn_delta_replay_scratch {
                            let slot = &mut self.slots[slot_index];
                            let write_bank = slot.delta_write_bank;
                            let (base_row, dst_row, prev_acc, read_bank, path_packed) =
                                if let Some(pending) = slot.delta_pending {
                                    (
                                        pending.base_row,
                                        pending.dst_row,
                                        pending.accepted_len,
                                        pending.read_bank,
                                        pending.path_packed,
                                    )
                                } else {
                                    let cur_row = 1
                                        + slot_index * self.recurrent_slot_stride
                                        + slot.recurrent_index;
                                    (cur_row, cur_row, 0, 0, 0)
                                };
                            let meta = u64::from(prev_acc)
                                | (u64::from(read_bank) << 4)
                                | (u64::from(write_bank) << 5)
                                | (u64::from(path_packed) << 32);
                            dr_scratch.host_slot_ids.as_mut_slice()?[request_index] =
                                slot_index as i32;
                            dr_scratch.host_base_rows.as_mut_slice()?[request_index] =
                                base_row as i32;
                            dr_scratch.host_dst_rows.as_mut_slice()?[request_index] =
                                dst_row as i32;
                            dr_scratch.host_meta_packed.as_mut_slice()?[request_index] = meta;
                            slot.delta_step_base_row = dst_row;
                            slot.delta_step_write_bank = write_bank;
                        }
                    } else {
                        staging.causal_conv_indices.as_mut_slice()?[request_index * stride] =
                            slot_index as i32 + 1;
                        staging.conv_accepted.as_mut_slice()?[request_index] = 1;
                        staging.recurrent_accepted.as_mut_slice()?[request_index] =
                            recurrent_index as i32 + 1;
                        let recurrent_slice = staging.recurrent_indices.as_mut_slice()?;
                        if let Some(shared_base) = self.c1_shared_recurrent_base {
                            let use_shared_write = batch.len() == 1 && token_count > MAX_TOKENS;
                            for logical in 0..stride {
                                recurrent_slice[request_index * stride + logical] = if logical
                                    < MAX_TOKENS
                                {
                                    (1 + slot_index * self.recurrent_slot_stride + logical) as i32
                                } else if (use_shared_write || logical == recurrent_index)
                                    && logical < self.max_decode_tokens
                                {
                                    (shared_base + (logical - MAX_TOKENS)) as i32
                                } else {
                                    0
                                };
                            }
                        } else {
                            for logical in 0..stride {
                                recurrent_slice[request_index * stride + logical] =
                                    (1 + slot_index * stride + logical) as i32;
                            }
                        }
                    }
                }
                if let Some(rows) = decode
                    .mtp_glue
                    .as_ref()
                    .and_then(MtpGlueInput::device_hidden)
                {
                    if rows.first_row <= u8::MAX as usize {
                        hidden_first_rows[request_index / 8] |=
                            (rows.first_row as u64) << (8 * (request_index % 8));
                    } else {
                        device_hidden_overflow = true;
                    }
                }
                let start_compact = compact;
                if lookahead_hit {
                    // Embed + PLE rows are copied from the pre-gathered lookahead buffers below.
                } else if fused_token_stage {
                    fused_token_ids.extend_from_slice(&decode.token_ids);
                } else if let Some(glue) = &decode.mtp_glue {
                    // Host-normed hidden rides the inputs staging (uploaded
                    // to scratch.normed for the fc_hidden GEMM); device
                    // hidden is normed into scratch.normed below. Normed
                    // embed rides pending_block staging (uploaded to
                    // attn_input for fc_embedding). Injection stays zero =
                    // unit weight.
                    if let MtpHidden::HostNormed(normed) = &glue.hidden {
                        staging.inputs.as_mut_slice()?
                            [start_compact * HC_WIDTH..(start_compact + token_count) * HC_WIDTH]
                            .copy_from_slice(&normed[..token_count * HC_WIDTH]);
                    }
                    if !decode.device_inputs {
                        staging.pending_block.as_mut_slice()?[start_compact * HIDDEN_SIZE
                            ..(start_compact + token_count) * HIDDEN_SIZE]
                            .copy_from_slice(&glue.normed_embed_bf16[..token_count * HIDDEN_SIZE]);
                    }
                    if !matches!(pending_mode, PendingStageMode::AllMtp) {
                        staging.has_pending.as_mut_slice()?
                            [start_compact..start_compact + token_count]
                            .fill(1);
                    }
                } else if decode.device_inputs {
                    // The stream rows already sit in scratch.inputs (peer
                    // copy, compact order); the inputs upload below is the
                    // one staging copy this path skips.
                } else if decode.tokens_bf16.is_empty() {
                    let table = embed_table.expect("validated batch");
                    let inputs_slice = staging.inputs.as_mut_slice()?;
                    let embed_started = Instant::now();
                    for (token, &id) in decode.token_ids.iter().enumerate() {
                        let c = start_compact + token;
                        embed_token(
                            table,
                            id,
                            &mut inputs_slice[c * HC_WIDTH..(c + 1) * HC_WIDTH],
                        );
                    }
                    stage.embed_seconds += embed_started.elapsed().as_secs_f64();
                } else {
                    staging.inputs.as_mut_slice()?
                        [start_compact * HC_WIDTH..(start_compact + token_count) * HC_WIDTH]
                        .copy_from_slice(&decode.tokens_bf16[..token_count * HC_WIDTH]);
                }
                token_request_slice[start_compact..start_compact + token_count]
                    .fill(request_index as i32);
                let out_compact = &mut self.scratch.output_compact[slot_index];
                for token in 0..token_count {
                    out_compact[token] = start_compact + token;
                }
                if let Some(pending) = &decode.entry_pending {
                    let pending_block = staging.pending_block.as_mut_slice()?;
                    let pending_injection = staging.pending_injection.as_mut_slice()?;
                    let has_pending = staging.has_pending.as_mut_slice()?;
                    let per_token = pending.rows() == Some(token_count);
                    for token in 0..token_count {
                        // One pending row broadcasts; per-token rows index by token.
                        let row = if per_token { token } else { 0 };
                        let c = start_compact + token;
                        pending_block[c * HIDDEN_SIZE..(c + 1) * HIDDEN_SIZE].copy_from_slice(
                            &pending.block_bf16[row * HIDDEN_SIZE..(row + 1) * HIDDEN_SIZE],
                        );
                        pending_injection[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(
                            &pending.injection_bf16[row * HC_STREAMS..(row + 1) * HC_STREAMS],
                        );
                        has_pending[c] = 1;
                    }
                }
                compact += token_count;
            }
            query_starts_slice[batch.len()] = compact as i32;
        }
        if !fast {
            self.staging.ones.as_mut_slice()?[..lengths.ones].fill(1);
        }
        let qsa_started = Instant::now();
        let mut qsa_contiguous_full80 = false;
        let mut qsa_page_table_dirty = false;
        if let Some(qsa) = &mut self.qsa {
            let pages = qsa.max_context / PAGE;
            let mut token = 0;
            qsa.max_position = 0;
            let slots_unchanged = fast
                && qsa.last_page_table_slots.len() == batch.len()
                && qsa
                    .last_page_table_slots
                    .iter()
                    .zip(batch)
                    .all(|(&slot, decode)| slot == decode.request.slot_index());
            qsa_page_table_dirty = !slots_unchanged;
            let staged_positions = qsa.staged_positions.as_mut_slice()?;
            let staged_request_slot = qsa.staged_request_slot.as_mut_slice()?;
            let mut staged_page_table = if qsa_page_table_dirty {
                Some(qsa.staged_page_table.as_mut_slice()?)
            } else {
                None
            };
            for (request_index, decode) in batch.iter().enumerate() {
                let slot_index = decode.request.slot_index();
                let first = self.slots[slot_index].position + 1;
                let count = decode.token_count();
                if let Some((ref f_tree, ref f_nodes, f_base_len)) =
                    *self.active_frontier_override.borrow()
                {
                    let mut max_rope = f_base_len as u32;
                    for &node in f_nodes.iter().take(count) {
                        let d_off = i64::from(f_tree.depth[node].saturating_sub(1));
                        let position = (i64::from(f_base_len) + d_off) as u32;
                        staged_positions[token] = position as i32;
                        max_rope = max_rope.max(position);
                        token += 1;
                    }
                    if count > 0 {
                        qsa.max_position = qsa.max_position.max(max_rope);
                    }
                } else if let Some(tree) = active_tree {
                    let mut max_rope = first as u32;
                    for offset in 0..count {
                        let position = (first + i64::from(tree.depth[offset])) as u32;
                        staged_positions[token] = position as i32;
                        max_rope = max_rope.max(position);
                        token += 1;
                    }
                    if count > 0 {
                        qsa.max_position = qsa.max_position.max(max_rope);
                    }
                } else {
                    for offset in 0..count {
                        let position = (first + offset as i64) as u32;
                        staged_positions[token] = position as i32;
                        token += 1;
                    }
                    if count > 0 {
                        let last_position = (first + (count - 1) as i64) as u32;
                        qsa.max_position = qsa.max_position.max(last_position);
                    }
                }
                staged_request_slot[request_index] = slot_index as i32;
                if let Some(page_table) = staged_page_table.as_deref_mut() {
                    let base = slot_index * pages;
                    for (page, target) in page_table
                        [request_index * pages..(request_index + 1) * pages]
                        .iter_mut()
                        .enumerate()
                    {
                        *target = (base + page) as i32;
                    }
                }
            }
            qsa_contiguous_full80 = self.step_kind.get().is_prefill()
                && batch.len() == 1
                && token >= qsa::FULL80_ROWS as usize;
        }
        stage.qsa_seconds = qsa_started.elapsed().as_secs_f64();
        let mut ple_gather_seconds = 0.0f64;
        let mut ple_dequant_seconds = 0.0f64;
        let mut fast_gpu_embed_ple = false;
        if let Some(cached) = matched_lookahead {
            let inputs_out = &mut self.staging.inputs.as_mut_slice()?[..compact * HC_WIDTH];
            let copy_started = Instant::now();
            if let Some(pool) = self.ple_pool.as_ref() {
                let ple_copy = self
                    .ple
                    .as_mut()
                    .zip(cached.ple_bf16.as_deref())
                    .map(|(ple, ple_in)| {
                        let ple_out = &mut ple.staged.as_mut_slice()?[..compact * PLE_EMBED];
                        Ok::<_, ExecutorError>((ple_in, ple_out, PLE_EMBED))
                    })
                    .transpose()?;
                pool.copy_prestaged_embed_and_ple_parallel(
                    &cached.embed_bf16,
                    HIDDEN_SIZE,
                    HC_STREAMS,
                    inputs_out,
                    ple_copy,
                )
                .map_err(ExecutorError::Ple)?;
                if self.ple.is_some() {
                    ple_gather_seconds = copy_started.elapsed().as_secs_f64();
                } else {
                    stage.embed_seconds = copy_started.elapsed().as_secs_f64();
                }
            } else {
                for (row, target) in cached
                    .embed_bf16
                    .chunks_exact(HIDDEN_SIZE)
                    .zip(inputs_out.chunks_exact_mut(HC_WIDTH))
                {
                    for stream in target.chunks_exact_mut(HIDDEN_SIZE) {
                        stream.copy_from_slice(row);
                    }
                }
                stage.embed_seconds = copy_started.elapsed().as_secs_f64();
                if let (Some(ple), Some(ple_in)) = (&mut self.ple, cached.ple_bf16.as_deref()) {
                    let ple_started = Instant::now();
                    ple.staged.as_mut_slice()?[..compact * PLE_EMBED].copy_from_slice(ple_in);
                    ple_gather_seconds = ple_started.elapsed().as_secs_f64();
                }
            }
        } else if fused_token_stage {
            let pool = self
                .ple_pool
                .as_ref()
                .expect("fused_token_stage requires ple_pool");
            let table = embed_table.expect("fused_token_stage requires embed_table");
            let use_gpu_embed_ple = self.fast_gpu_embed_ple_upload
                && !mtp
                && compact > 0
                && self
                    .router_cuda
                    .as_ref()
                    .is_some_and(router_cuda::RouterCudaBackend::has_embed_broadcast_ple_fp8_lut)
                && self.ple.as_ref().is_none_or(|p| p.fp8_lut_dev.is_some());
            let gather_started = Instant::now();
            if use_gpu_embed_ple {
                fast_gpu_embed_ple = true;
                let embed_len = compact * HIDDEN_SIZE;
                let ple_u16_len = if self.ple.is_some() {
                    compact * (PLE_EMBED / 2)
                } else {
                    0
                };
                let staging_slice =
                    &mut self.staging.inputs.as_mut_slice()?[..embed_len + ple_u16_len];
                let (embed_1x_out, ple_u16_out) = staging_slice.split_at_mut(embed_len);
                if let Some(ple) = &mut self.ple {
                    // SAFETY: `ple_u16_out` is a contiguous initialized mutable slice of
                    // `compact * (PLE_EMBED / 2)` `u16`s (`compact * PLE_EMBED` bytes).
                    let ple_fp8_out = unsafe {
                        std::slice::from_raw_parts_mut(
                            ple_u16_out.as_mut_ptr() as *mut u8,
                            compact * PLE_EMBED,
                        )
                    };
                    pool.stage_embed_1x_and_ple_raw_fp8_parallel(
                        &fused_token_ids[..compact],
                        table,
                        HIDDEN_SIZE,
                        embed_1x_out,
                        Some((ple.host.as_ref(), &ple.ids_scratch, ple_fp8_out)),
                        prefill_madvise,
                    )
                    .map_err(ExecutorError::Ple)?;
                    ple_gather_seconds = gather_started.elapsed().as_secs_f64();
                } else {
                    pool.stage_embed_1x_and_ple_raw_fp8_parallel(
                        &fused_token_ids[..compact],
                        table,
                        HIDDEN_SIZE,
                        embed_1x_out,
                        None,
                        prefill_madvise,
                    )
                    .map_err(ExecutorError::Ple)?;
                    stage.embed_seconds = gather_started.elapsed().as_secs_f64();
                }
            } else {
                let inputs_out = &mut self.staging.inputs.as_mut_slice()?[..compact * HC_WIDTH];
                if let Some(ple) = &mut self.ple {
                    let ple_out = &mut ple.staged.as_mut_slice()?[..compact * PLE_EMBED];
                    pool.stage_embed_and_ple_parallel(
                        &fused_token_ids[..compact],
                        table,
                        HIDDEN_SIZE,
                        HC_STREAMS,
                        inputs_out,
                        Some((ple.host.as_ref(), &ple.ids_scratch, ple_out)),
                        prefill_madvise,
                    )
                    .map_err(ExecutorError::Ple)?;
                    ple_gather_seconds = gather_started.elapsed().as_secs_f64();
                } else {
                    pool.stage_embed_and_ple_parallel(
                        &fused_token_ids[..compact],
                        table,
                        HIDDEN_SIZE,
                        HC_STREAMS,
                        inputs_out,
                        None,
                        prefill_madvise,
                    )
                    .map_err(ExecutorError::Ple)?;
                    stage.embed_seconds = gather_started.elapsed().as_secs_f64();
                }
            }
        } else if let Some(ple) = &mut self.ple {
            // Ids were hashed (and their rows prefetched when !fast_ple) at the top of
            // staging; gather/dequant/upload keep their own timings.
            let gather_started = Instant::now();
            if let Some(pool) = self.ple_pool.as_ref() {
                let target = &mut ple.staged.as_mut_slice()?[..compact * PLE_EMBED];
                pool.gather_dequant_parallel_with(
                    ple.host.as_ref(),
                    &ple.ids_scratch,
                    target,
                    prefill_madvise,
                )
                .map_err(ExecutorError::Ple)?;
                ple_gather_seconds = gather_started.elapsed().as_secs_f64();
            } else if fast {
                let target = &mut ple.staged.as_mut_slice()?[..compact * PLE_EMBED];
                ple.host
                    .gather_dequant_into(&ple.ids_scratch, target)
                    .map_err(ExecutorError::Ple)?;
                ple_gather_seconds = gather_started.elapsed().as_secs_f64();
            } else {
                let fp8 = &mut ple.fp8[..compact * PLE_EMBED];
                ple.host
                    .gather(&ple.ids_scratch, fp8)
                    .map_err(ExecutorError::Ple)?;
                let dequant_started = Instant::now();
                ple.host
                    .dequantize(fp8, &mut ple.staged.as_mut_slice()?[..compact * PLE_EMBED]);
                ple_gather_seconds = (dequant_started - gather_started).as_secs_f64();
                ple_dequant_seconds = dequant_started.elapsed().as_secs_f64();
            }
        }
        if let Some(inputs) = &mut self.layer_inputs {
            inputs.used = batch.iter().any(|decode| !decode.layer_inputs.is_empty());
            if inputs.used {
                inputs.stage(batch, &self.scratch.output_compact)?;
            }
        }
        let ple_prepare_seconds = ple_ids_seconds + ple_gather_seconds + ple_dequant_seconds;
        let prepare_other_seconds =
            (stage_started.elapsed().as_secs_f64() - stage.named_seconds() - ple_prepare_seconds)
                .max(0.0);
        Ok((
            PreparedHostStaging {
                prepare_other_seconds,
                stage,
                lengths,
                total,
                compact,
                hidden_first_rows,
                device_hidden,
                device_hidden_overflow,
                mtp,
                pending_mode,
                qsa_page_table_dirty,
                qsa_contiguous_full80,
                ple_ids_seconds,
                ple_gather_seconds,
                ple_dequant_seconds,
                fast_gpu_embed_ple,
            },
            lookahead_hit,
        ))
    }

    fn upload_prepared_staging(
        &mut self,
        prepared: PreparedHostStaging,
        batch: &[DecodeRequest],
    ) -> Result<StagedStep, ExecutorError> {
        let upload_phase_started = Instant::now();
        // Materialize any pending rank-1 GDN deltas on `self.stream` before prefill
        // runs, keeping `prepare_host_staging_with` strictly pure-host (zero CUDA calls).
        if self.gdn_delta_replay && self.step_kind.get().is_prefill() {
            for decode in batch {
                self.flush_gdn_delta_replay_slot(decode.request.slot_index())?;
            }
        }
        let PreparedHostStaging {
            prepare_other_seconds,
            mut stage,
            lengths,
            total,
            compact,
            hidden_first_rows,
            device_hidden,
            device_hidden_overflow,
            mtp,
            pending_mode,
            qsa_page_table_dirty,
            qsa_contiguous_full80,
            ple_ids_seconds,
            ple_gather_seconds,
            ple_dequant_seconds,
            fast_gpu_embed_ple,
        } = prepared;
        let qsa_before = stage.qsa_seconds;
        let fast = self.fast_pipeline_stage;
        let mut qsa_contiguous_pages = false;
        let mut qsa_uniform_five = false;
        let mut qsa_extended_ring = false;
        let mut qsa_skip_ring_write = false;
        if let Some(qsa) = &mut self.qsa {
            let qsa_upload_started = Instant::now();
            let pages = qsa.max_context / PAGE;
            self.stream.copy_from_host_prefix_async(
                &qsa.staged_positions,
                &qsa.positions,
                total,
            )?;
            self.stream.copy_from_host_prefix_async(
                &qsa.staged_request_slot,
                &qsa.request_slot,
                batch.len(),
            )?;
            if qsa_page_table_dirty {
                if let Err(error) = self.stream.copy_from_host_prefix_async(
                    &qsa.staged_page_table,
                    &qsa.page_table,
                    batch.len() * pages,
                ) {
                    qsa.last_page_table_slots.clear();
                    return Err(error.into());
                }
                qsa.last_page_table_slots.clear();
                qsa.last_page_table_slots
                    .extend(batch.iter().map(|decode| decode.request.slot_index()));
            }
            stage.qsa_seconds += qsa_upload_started.elapsed().as_secs_f64();
            // Every compact request row maps logical page i to slot * pages + i
            // (either uploaded above or verified unchanged from the previous step).
            qsa_contiguous_pages = true;
            qsa_uniform_five = batch.iter().all(|decode| decode.token_count() == 5);
            qsa_skip_ring_write =
                !self.step_kind.get().is_prefill() && self.qsa_skip_ring_write.get();
            qsa_extended_ring = !self.step_kind.get().is_prefill()
                && !qsa_skip_ring_write
                && self.decode_slot_stride > MAX_TOKENS
                && batch.iter().any(|decode| decode.token_count() > MAX_TOKENS);
        }
        if !fast_gpu_embed_ple && let Some(ple) = &mut self.ple {
            let upload_started = Instant::now();
            self.stream.copy_from_host_prefix_async(
                &ple.staged,
                &ple.embeddings,
                compact * PLE_EMBED,
            )?;
            ple.timing = PleTiming {
                ids_seconds: ple_ids_seconds,
                gather_seconds: ple_gather_seconds,
                dequant_seconds: ple_dequant_seconds,
                upload_seconds: upload_started.elapsed().as_secs_f64(),
            };
        }
        let uploads_started = Instant::now();
        if self.gdn_delta_replay
            && !self.step_kind.get().is_prefill()
            && let Some(dr_scratch) = &self.gdn_delta_replay_scratch
        {
            self.stream.copy_from_host_prefix_async(
                &dr_scratch.host_slot_ids,
                &dr_scratch.dev_slot_ids,
                batch.len(),
            )?;
            self.stream.copy_from_host_prefix_async(
                &dr_scratch.host_base_rows,
                &dr_scratch.dev_base_rows,
                batch.len(),
            )?;
            self.stream.copy_from_host_prefix_async(
                &dr_scratch.host_dst_rows,
                &dr_scratch.dev_dst_rows,
                batch.len(),
            )?;
            self.stream.copy_from_host_prefix_async(
                &dr_scratch.host_meta_packed,
                &dr_scratch.dev_meta_packed,
                batch.len(),
            )?;
        }
        if let Some(inputs) = &self.layer_inputs
            && inputs.used
        {
            for (staged, device) in [
                (&inputs.staged_streams, &inputs.streams),
                (&inputs.staged_block, &inputs.block),
                (&inputs.staged_injection, &inputs.injection),
            ] {
                self.stream.copy_from_host_async(staged, device)?;
            }
        }
        let staging = &self.staging;
        let scratch = &mut self.scratch;
        // MTP device-glue steps stage the normed glue rows instead: hidden
        // into scratch.normed (fc_hidden source), embed into attn_input
        // (fc_embedding source); launch_step's GEMMs fill inputs/pending.
        let (inputs_target, pending_target) = if mtp {
            (&scratch.normed, &scratch.attn_input)
        } else {
            (&scratch.inputs, &scratch.pending_block)
        };
        let mtp_device_embed = mtp && batch[0].device_inputs;
        let stream = &self.stream;
        if fast_gpu_embed_ple {
            let upload_started = Instant::now();
            let embed_len = compact * HIDDEN_SIZE;
            let has_ple = self.ple.is_some();
            let upload_u16_len = embed_len
                + if has_ple {
                    compact * (PLE_EMBED / 2)
                } else {
                    0
                };
            stream.copy_from_host_prefix_async(&staging.inputs, &scratch.normed, upload_u16_len)?;
            let rc = self
                .router_cuda
                .as_ref()
                .expect("fast_gpu_embed_ple requires router_cuda");
            let (ple_fp8_arg, ple_lut_arg, ple_out_arg) = if let Some(ple) = &self.ple {
                (
                    scratch.normed.as_arg_at(embed_len)?,
                    ple.fp8_lut_dev
                        .as_ref()
                        .expect("fast_gpu_embed_ple requires fp8_lut_dev")
                        .as_arg(),
                    ple.embeddings.as_arg(),
                )
            } else {
                (0_u64.into(), 0_u64.into(), 0_u64.into())
            };
            rc.launch_embed_broadcast_ple_fp8_lut(
                stream,
                scratch.normed.as_arg(),
                &scratch.inputs,
                ple_fp8_arg,
                ple_lut_arg,
                ple_out_arg,
                compact as u32,
            )?;
            if let Some(ple) = &mut self.ple {
                ple.timing = PleTiming {
                    ids_seconds: ple_ids_seconds,
                    gather_seconds: ple_gather_seconds,
                    dequant_seconds: ple_dequant_seconds,
                    upload_seconds: upload_started.elapsed().as_secs_f64(),
                };
            }
        } else if device_hidden.is_none()
            && (mtp || !batch.iter().any(|decode| decode.device_inputs))
        {
            stream.copy_from_host_prefix_async(&staging.inputs, inputs_target, lengths.inputs)?;
        }
        match pending_mode {
            PendingStageMode::Legacy | PendingStageMode::Mixed | PendingStageMode::AllMtp => {
                if !mtp_device_embed {
                    stream.copy_from_host_prefix_async(
                        &staging.pending_block,
                        pending_target,
                        lengths.pending_block,
                    )?;
                }
                stream.copy_from_host_prefix_async(
                    &staging.pending_injection,
                    &scratch.pending_injection,
                    lengths.pending_injection,
                )?;
            }
            PendingStageMode::AllZero => {}
        }
        if !fast || self.has_gdn || self.ple.is_some() {
            stream.copy_from_host_prefix_async(
                &staging.conv_indices,
                &scratch.conv_indices,
                lengths.per_request,
            )?;
        }
        if !fast || self.has_gdn {
            stream.copy_from_host_prefix_async(
                &staging.causal_conv_indices,
                &scratch.causal_conv_indices,
                lengths.per_request_tokens,
            )?;
            stream.copy_from_host_prefix_async(
                &staging.recurrent_indices,
                &scratch.recurrent_indices,
                lengths.per_request_tokens,
            )?;
        }
        stream.copy_from_host_prefix_async(
            &staging.token_request,
            &scratch.token_request,
            lengths.has_pending,
        )?;
        stream.copy_from_host_prefix_async(
            &staging.query_starts,
            &scratch.query_starts,
            lengths.query_starts,
        )?;
        if !fast || self.has_gdn {
            stream.copy_from_host_prefix_async(
                &staging.conv_accepted,
                &scratch.conv_accepted,
                lengths.per_request,
            )?;
            stream.copy_from_host_prefix_async(
                &staging.recurrent_accepted,
                &scratch.recurrent_accepted,
                lengths.per_request,
            )?;
        }
        match pending_mode {
            PendingStageMode::Legacy | PendingStageMode::Mixed => {
                if fast {
                    scratch.device_has_pending = DeviceHasPending::Unknown;
                }
                stream.copy_from_host_prefix_async(
                    &staging.has_pending,
                    &scratch.has_pending,
                    lengths.has_pending,
                )?;
                if fast {
                    scratch.device_has_pending = DeviceHasPending::Mixed;
                }
            }
            PendingStageMode::AllZero => {
                if scratch.device_has_pending != DeviceHasPending::AllZero {
                    scratch.device_has_pending = DeviceHasPending::Unknown;
                    stream.copy_from_host_async(&staging.has_pending, &scratch.has_pending)?;
                    scratch.device_has_pending = DeviceHasPending::AllZero;
                }
            }
            PendingStageMode::AllMtp => {
                if scratch.device_has_pending != DeviceHasPending::AllOne {
                    scratch.device_has_pending = DeviceHasPending::Unknown;
                    stream.copy_from_host_async(&staging.has_pending, &scratch.has_pending)?;
                    scratch.device_has_pending = DeviceHasPending::AllOne;
                }
            }
        }
        if !fast {
            stream.copy_from_host_prefix_async(&staging.ones, &scratch.ones, lengths.ones)?;
        }
        if let Some(source) = device_hidden {
            // Outside launch_step, so one captured graph serves both sources
            // (rank 1's rows for an absorb, this executor's own for a chained
            // step); after the uploads, because it reads the token and
            // request maps staged above. The source step has completed (see
            // `DeviceMultiRows`), and this stream orders the norm ahead of
            // the fc_hidden GEMM and of every later write to streams_a.
            let query_starts = self.scratch.query_starts.as_arg();
            let weight = self.tensor(MTP_NORM_HIDDEN)?.as_arg();
            if !device_hidden_overflow {
                let token_request = self.scratch.token_request.as_arg();
                let normed = self.scratch.normed.as_arg();
                self.launch(
                    "mtp_hidden_norm",
                    compact as u32,
                    batch.len() as u32,
                    1,
                    &[
                        source.buffer.into(),
                        token_request,
                        query_starts,
                        weight,
                        normed,
                        hidden_first_rows[0].into(),
                        hidden_first_rows[1].into(),
                        RMS_EPS.into(),
                    ],
                )?;
            } else {
                // Zero-ABI-break overflow path: when any request has `first_row > u8::MAX`,
                // coalesce contiguous source runs and launch `mtp_hidden_norm` with `x_ptr`
                // and `out_ptr` offset to each run's start and `first_rows = 0`.
                // `scratch.pending_injection` holds `compact * HC_STREAMS` (`2 * compact` i32)
                // freshly uploaded zeros (for `AllMtp`/`Legacy` with `entry_pending == None`),
                // so every program reads `request = 0` and `query_starts[0] = 0`, indexing
                // `(0 + token - 0) * HC_WIDTH` directly from the offset `x_ptr` in bounds.
                debug_assert!(matches!(
                    pending_mode,
                    PendingStageMode::AllMtp | PendingStageMode::Legacy
                ));
                let zero_requests = self.scratch.pending_injection.as_arg();
                let mut run_source_first: Option<usize> = None;
                let mut run_compact_start = 0usize;
                let mut run_tokens = 0usize;
                let mut current_compact = 0usize;
                let launch_run = |source_first: usize,
                                  compact_start: usize,
                                  tokens: usize|
                 -> Result<(), ExecutorError> {
                    let src_bytes = source_first
                        .checked_mul(HC_WIDTH)
                        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
                        .ok_or_else(|| {
                            ExecutorError::InvalidBatch(
                                "device multi row byte offset overflow".to_owned(),
                            )
                        })?;
                    let x_ptr = source.buffer.checked_add(src_bytes as u64).ok_or_else(|| {
                        ExecutorError::InvalidBatch("device multi row pointer overflow".to_owned())
                    })?;
                    let out_ptr = self.scratch.normed.as_arg_at(compact_start * HC_WIDTH)?;
                    self.launch(
                        "mtp_hidden_norm",
                        tokens as u32,
                        1,
                        1,
                        &[
                            x_ptr.into(),
                            zero_requests.clone(),
                            query_starts.clone(),
                            weight.clone(),
                            out_ptr,
                            0u64.into(),
                            0u64.into(),
                            RMS_EPS.into(),
                        ],
                    )
                };
                for decode in batch {
                    let rows = decode
                        .mtp_glue
                        .as_ref()
                        .and_then(MtpGlueInput::device_hidden)
                        .expect("validated device hidden batch");
                    let count = decode.token_count();
                    match run_source_first {
                        Some(base) if base + run_tokens == rows.first_row => {
                            run_tokens += count;
                        }
                        Some(base) => {
                            launch_run(base, run_compact_start, run_tokens)?;
                            run_source_first = Some(rows.first_row);
                            run_compact_start = current_compact;
                            run_tokens = count;
                        }
                        None => {
                            run_source_first = Some(rows.first_row);
                            run_compact_start = current_compact;
                            run_tokens = count;
                        }
                    }
                    current_compact += count;
                }
                if let Some(base) = run_source_first {
                    launch_run(base, run_compact_start, run_tokens)?;
                }
            }
        }
        stage.uploads_seconds = uploads_started.elapsed().as_secs_f64();
        let ple_upload_seconds = self
            .ple
            .as_ref()
            .map_or(0.0, |ple| ple.timing.upload_seconds);
        let qsa_upload_seconds = stage.qsa_seconds - qsa_before;
        let upload_other_seconds = (upload_phase_started.elapsed().as_secs_f64()
            - stage.uploads_seconds
            - ple_upload_seconds
            - qsa_upload_seconds)
            .max(0.0);
        let active_tree = self.active_tree_step.get();
        if let Some(tree_scratch) = self.tree_scratch.as_mut() {
            if let Some((ref f_tree, ref f_nodes, f_base_len)) =
                *self.active_frontier_override.borrow()
            {
                tree_scratch.upload_for_drafter_frontier(
                    &self.stream,
                    f_tree,
                    f_nodes,
                    f_base_len,
                )?;
            } else if let Some(tree) = active_tree {
                let slot_index = batch[0].request.slot_index();
                let base_len = (self.slots[slot_index].position + 1) as i32;
                tree_scratch.upload_for_tree(&self.stream, &tree, base_len)?;
            }
        }
        stage.other_seconds = prepare_other_seconds + upload_other_seconds;
        self.stage_timing = stage;
        Ok(StagedStep {
            tokens: compact as u32,
            qsa_contiguous_full80,
            qsa_contiguous_pages,
            qsa_uniform_five,
            qsa_extended_ring,
            qsa_skip_ring_write,
            qsa_reuse_selection: false,
            tree_mode: active_tree.is_some(),
        })
    }

    /// Uploads flattened injections into the scratch slots `launch_step` reads.
    fn stage_injections(
        &mut self,
        batch: &[DecodeRequest],
        injections: &[LayerInjection],
    ) -> Result<(), ExecutorError> {
        let counts: Vec<usize> = batch.iter().map(DecodeRequest::token_count).collect();
        let flat = flatten_injections_with_flat(
            &counts,
            self.layers.len(),
            injections,
            self.max_flat_rows,
        )?;
        macro_rules! upload {
            ($values:expr, $target:expr, $type:ty) => {
                if !$values.is_empty() {
                    let mut host = self.stream.allocate_pinned::<$type>($values.len())?;
                    host.as_mut_slice()?.copy_from_slice($values);
                    self.stream.copy_from_host_range(&host, $target, 0)?;
                }
            };
        }
        upload!(&flat.streams, &self.scratch.inject_streams, u16);
        upload!(&flat.block, &self.scratch.inject_block, u16);
        upload!(&flat.injection, &self.scratch.inject_injection, u16);
        upload!(&flat.has_pending, &self.scratch.inject_has_pending, i32);
        self.stream.record_event()?.synchronize()?;
        Ok(())
    }

    /// With `isolated`, layers after the first take the staged injections instead of
    /// the previous layer's streams/pending. The graph path only ever passes `false`.
    fn launch_step(
        &self,
        staged: StagedStep,
        batch: u32,
        isolated: bool,
    ) -> Result<(), ExecutorError> {
        let tokens = staged.tokens;
        if self.mtp_step.get() {
            // MTP input fusion on device (mtp.py:366-380): the normed
            // embedding through fc_embedding becomes the entry pending
            // block; the normed multi-stream hidden through the shared
            // fc_hidden (streams as rows) becomes the input streams.
            // Inside launch_step, so CUDA graphs capture both GEMMs.
            let fc_hidden_m = tokens * HC_STREAMS as u32;
            let embed_input = if self.mtp_device_embed.get() {
                self.scratch
                    .mtp_embed_device
                    .as_ref()
                    .expect("validated mtp_embed_device")
            } else {
                &self.scratch.attn_input
            };
            if self.mtp_fc_overlap
                && fc_hidden_m <= 32
                && let Some(aux) = self.moe_aux.as_ref()
            {
                // Wave D8 (`--mtp-fc-overlap`): `fc_embedding` (`self.stream`, primary
                // Marlin locks/c_tmp) and `fc_hidden` (`aux.stream`, dedicated secondary
                // Marlin aux_locks/aux_c_tmp) have 100% disjoint inputs, weights, outputs,
                // and reduction workspaces.
                self.stream.record_sync_event(&aux.fork_event)?;
                aux.stream.wait_sync_event(&aux.fork_event)?;
                let embed_result = self.gemm_on_workspace(
                    &self.stream,
                    self.blas.as_ref().map(|(_, workspace)| workspace),
                    embed_input,
                    "mtp.fc_embedding.weight",
                    &self.scratch.pending_block,
                    tokens,
                    HIDDEN_SIZE as u32,
                    HIDDEN_SIZE as u32,
                    false,
                );
                let hidden_result = if embed_result.is_ok() {
                    self.gemm_on_workspace(
                        &aux.stream,
                        self.moe_aux_blas_workspace.as_ref(),
                        &self.scratch.normed,
                        "mtp.fc_hidden.weight",
                        &self.scratch.inputs,
                        fc_hidden_m,
                        HIDDEN_SIZE as u32,
                        HIDDEN_SIZE as u32,
                        true,
                    )
                } else {
                    Ok(())
                };
                // Always join `aux.stream` back onto `self.stream` even on error so CUDA
                // stream capture never leaves a dangling forked stream.
                let join_result = self.stream.join_stream(&aux.stream, &aux.join_event);
                embed_result?;
                hidden_result?;
                join_result?;
            } else {
                self.gemm(
                    embed_input,
                    "mtp.fc_embedding.weight",
                    &self.scratch.pending_block,
                    tokens,
                    HIDDEN_SIZE as u32,
                    HIDDEN_SIZE as u32,
                )?;
                self.gemm(
                    &self.scratch.normed,
                    "mtp.fc_hidden.weight",
                    &self.scratch.inputs,
                    fc_hidden_m,
                    HIDDEN_SIZE as u32,
                    HIDDEN_SIZE as u32,
                )?;
            }
        }
        for (position, &layer) in self.layers.iter().enumerate() {
            self.set_timing_layer(
                layer,
                if self.states[position].qsa().is_some() {
                    "qsa"
                } else {
                    "gdn"
                },
            );
            // The first layer takes the staged inputs and entry pending; later layers take the
            // previous layer's streams and same-token pending block/injection (model.py:535-543),
            // or the capture-mode injections staged for this layer.
            let slot = position.saturating_sub(1) * self.max_flat_rows;
            let (streams, block, injection, has_pending) = if position == 0 {
                (
                    self.device_input_streams_arg(),
                    self.scratch.pending_block.as_arg(),
                    self.scratch.pending_injection.as_arg(),
                    self.scratch.has_pending.as_arg(),
                )
            } else if isolated {
                (
                    self.scratch.inject_streams.as_arg_at(slot * HC_WIDTH)?,
                    self.scratch.inject_block.as_arg_at(slot * HIDDEN_SIZE)?,
                    self.scratch.inject_injection.as_arg_at(slot * HC_STREAMS)?,
                    self.scratch.inject_has_pending.as_arg_at(slot)?,
                )
            } else {
                (
                    self.scratch.streams_b.as_arg(),
                    self.scratch.pending_block.as_arg(),
                    self.scratch.pending_injection.as_arg(),
                    self.scratch.ones.as_arg(),
                )
            };
            if position > 0
                && let Some(inputs) = self.layer_inputs.as_ref().filter(|inputs| inputs.used)
            {
                inputs.apply(&self.stream, &self.scratch, position)?;
            }
            let fused = self.hc_elementwise_active(tokens);
            let ple_here = self
                .ple
                .as_ref()
                .is_some_and(|ple| ple.position == position);
            if !fused || ple_here {
                self.launch(
                    "hc_combine",
                    tokens,
                    batch,
                    1,
                    &[
                        streams.clone(),
                        block.clone(),
                        injection.clone(),
                        has_pending.clone(),
                        self.scratch.streams_a.as_arg(),
                    ],
                )?;
            }
            if let Some(ple) = self.ple.as_ref().filter(|ple| ple.position == position) {
                self.launch_ple(ple, layer, tokens, batch)?;
            }
            if fused {
                self.set_timing_section(perf::TimingSection::Hc);
                let prefix = format!("layers.{layer}.attn_hyper_connection.");
                let source = if ple_here {
                    self.scratch.streams_a.as_arg()
                } else {
                    streams
                };
                self.launch_mix_fused(
                    &(prefix.clone() + "hc_norm.weight"),
                    &(prefix.clone() + "input_mix_weight_down_block_inject.weight"),
                    &(prefix + "input_mix_weight_up.weight"),
                    tokens,
                    source,
                    block,
                    injection,
                    has_pending,
                    self.scratch.streams_a.as_arg(),
                    !ple_here,
                    336,
                    &self.scratch.attn_input,
                )?;
            } else {
                self.launch_mix(
                    layer,
                    "attn",
                    tokens,
                    &self.scratch.streams_a,
                    &self.scratch.attn_input,
                )?;
            }
            let mtp_cache_only = self.mtp_head
                && self.mtp_prefill_cache_only
                && self.skip_prefill_lm_head.get()
                && self.step_kind.get() == StepKind::GenerationPrefill
                && !isolated
                && !self.pipeline_payload
                && self.generation_logits.is_none()
                && self.topk_check_logits.is_none()
                && self.layer_inputs.is_none()
                && position + 1 == self.layers.len();
            if self.states[position].qsa().is_some() {
                self.launch_qsa_with_cache_only(position, layer, staged, batch, mtp_cache_only)?;
                if mtp_cache_only {
                    self.skip_prefill_lm_head.set(false);
                    return Ok(());
                }
            } else {
                self.launch_gdn(position, layer, tokens, batch, &self.scratch.attn_input)?;
            }
            self.set_timing_section(perf::TimingSection::Hc);
            if fused {
                let prefix = format!("layers.{layer}.mlp_hyper_connection.");
                self.launch_mix_fused(
                    &(prefix.clone() + "hc_norm.weight"),
                    &(prefix.clone() + "input_mix_weight_down_block_inject.weight"),
                    &(prefix + "input_mix_weight_up.weight"),
                    tokens,
                    self.scratch.streams_a.as_arg(),
                    self.scratch.gdn_output.as_arg(),
                    self.scratch.pending_injection.as_arg(),
                    self.scratch.ones.as_arg(),
                    self.scratch.streams_b.as_arg(),
                    true,
                    336,
                    &self.scratch.mlp_input,
                )?;
            } else {
                self.launch(
                    "hc_combine",
                    tokens,
                    batch,
                    1,
                    &[
                        self.scratch.streams_a.as_arg(),
                        self.scratch.gdn_output.as_arg(),
                        self.scratch.pending_injection.as_arg(),
                        self.scratch.ones.as_arg(),
                        self.scratch.streams_b.as_arg(),
                    ],
                )?;
                self.launch_mix(
                    layer,
                    "mlp",
                    tokens,
                    &self.scratch.streams_b,
                    &self.scratch.mlp_input,
                )?;
            }
            self.launch_moe(position, layer, tokens, &self.scratch.mlp_input)?;
            if let Some(taps) = &self.dflash2_taps {
                self.capture_dflash2_layer(taps, layer, tokens, batch)?;
            }
            // Generation steps never read the per-layer step outputs
            // (payload/head come straight from scratch), so the five
            // snapshot copies per layer are pure overhead there. Full
            // steps (E1/capture/replay, `collect_outputs`) keep them.
            if !self.step_kind.get().is_generation() {
                self.scratch
                    .save_snapshots(&self.stream, position, tokens as usize)?;
            }
        }
        if self.pipeline_payload && !isolated {
            self.set_timing_section(perf::TimingSection::Hc);
            self.launch(
                "hc_combine",
                tokens,
                batch,
                1,
                &[
                    self.scratch.streams_b.as_arg(),
                    self.scratch.pending_block.as_arg(),
                    self.scratch.pending_injection.as_arg(),
                    self.scratch.ones.as_arg(),
                    self.scratch.streams_a.as_arg(),
                ],
            )?;
        }
        if self.head_active() && !isolated {
            self.launch_final_head(tokens, batch)?;
        }
        Ok(())
    }

    /// Final HC mixer + lm_head + argmax (docs/rank1.md). Consumes the last layer's
    /// delayed tuple: streams in `streams_b`, pending block/injection from its MLP mix.
    fn launch_final_head(&self, tokens: u32, batch: u32) -> Result<(), ExecutorError> {
        self.timing_stamp.set(TimingStamp {
            section: perf::TimingSection::FinalHead,
            layer: self.layers.last().copied(),
            layer_kind: "head",
        });
        let prefill_last_logits_active = self.qwen_prefill_last_logits
            && self.step_kind.get() == StepKind::GenerationPrefill
            && self.generation_logits.is_none()
            && self.topk_check_logits.is_none();
        if self.qwen_skip_prefill_final_hc && prefill_last_logits_active {
            let skip_lm_head = self.skip_prefill_lm_head.replace(false);
            if skip_lm_head {
                if !self.mtp_head {
                    // Rank 1 non-final prefill chunk: MTP's `target_multi` reads
                    // `streams_a[0..tokens]`, so materialize `streams_a` via `hc_combine`
                    // (1 elementwise kernel) and skip the wasted FinalHC mixer + lm_head.
                    self.launch(
                        "hc_combine",
                        tokens,
                        tokens,
                        1,
                        &[
                            self.scratch.streams_b.as_arg(),
                            self.scratch.pending_block.as_arg(),
                            self.scratch.pending_injection.as_arg(),
                            self.scratch.ones.as_arg(),
                            self.scratch.streams_a.as_arg(),
                        ],
                    )?;
                }
                // MTP drafter non-final prefill absorb (`self.mtp_head`) consumes neither
                // `streams_a` nor `head_sample` nor logits, so skip FinalHC + lm_head.
                return Ok(());
            }
            let last_rows = self.prefill_last_rows.borrow().clone();
            let count = if last_rows.len > 0 { last_rows.len } else { 1 };
            if (tokens as usize) > count {
                // Final prefill chunk with `--qwen-prefill-last-logits`: materialize
                // `streams_a[0..tokens]` via `hc_combine` so Rank 1 `target_multi` and
                // drafter `device_multi_rows` stay 100% bit-exact, then run FinalHC mixer
                // + `lm_head` only on each request's last row (`count <= 16`).
                self.launch(
                    "hc_combine",
                    tokens,
                    tokens,
                    1,
                    &[
                        self.scratch.streams_b.as_arg(),
                        self.scratch.pending_block.as_arg(),
                        self.scratch.pending_injection.as_arg(),
                        self.scratch.ones.as_arg(),
                        self.scratch.streams_a.as_arg(),
                    ],
                )?;
                let head_rows = self.head_vocab_rows();
                for i in 0..count {
                    let row = if last_rows.len > 0 {
                        last_rows.rows[i] as usize
                    } else {
                        tokens.saturating_sub(1) as usize
                    };
                    let row_streams = self.scratch.streams_a.as_arg_at(row * HC_WIDTH)?;
                    self.launch_final_hc_mixer_only_row(row_streams, tokens)?;
                    self.launch_lm_head_gemm(0, 1, head_rows)?;
                    self.launch_lm_head_post_at(1, head_rows, row)?;
                }
                return Ok(());
            }
        }
        let last_row_only = self.head_last_row_only_active(batch, tokens);
        let batch_gather = last_row_only && batch > 1;
        let (head_tokens, row_offset) = if batch_gather {
            let topk_cuda = self.topk_cuda.as_ref().expect("topk_cuda backend");
            let gather_fn = topk_cuda
                .gather_last_rows_function()
                .expect("mtp_gather_last_rows_cuda");
            let gather_cfg = topk_cuda
                .gather_last_rows_config(batch)
                .expect("mtp_gather_last_rows_cuda config");
            let gather_args = [
                self.scratch.streams_b.as_arg(),
                self.scratch.pending_block.as_arg(),
                self.scratch.pending_injection.as_arg(),
                self.scratch.query_starts.as_arg(),
                self.scratch.inputs.as_arg(),
                self.scratch.mlp_input.as_arg(),
                self.scratch.attn_input.as_arg(),
            ];
            self.timed(
                || topk_cuda::GATHER_LAST_ROWS_KERNEL.to_owned(),
                || Ok(self.stream.launch(gather_fn, gather_cfg, &gather_args)?),
            )?;
            (batch, 0usize)
        } else if last_row_only {
            (1u32, (tokens - 1) as usize)
        } else {
            (tokens, 0usize)
        };
        let streams_arg = if batch_gather {
            self.scratch.inputs.as_arg()
        } else if last_row_only {
            self.scratch.streams_b.as_arg_at(row_offset * HC_WIDTH)?
        } else {
            self.scratch.streams_b.as_arg()
        };
        let block_arg = if batch_gather {
            self.scratch.mlp_input.as_arg()
        } else if last_row_only {
            self.scratch
                .pending_block
                .as_arg_at(row_offset * HIDDEN_SIZE)?
        } else {
            self.scratch.pending_block.as_arg()
        };
        let injection_arg = if batch_gather {
            self.scratch.attn_input.as_arg()
        } else if last_row_only {
            self.scratch
                .pending_injection
                .as_arg_at(row_offset * HC_STREAMS)?
        } else {
            self.scratch.pending_injection.as_arg()
        };
        let combined_arg = if !batch_gather && last_row_only {
            self.scratch.streams_a.as_arg_at(row_offset * HC_WIDTH)?
        } else {
            self.scratch.streams_a.as_arg()
        };
        if self.hc_elementwise_active(head_tokens) {
            self.launch_mix_fused(
                "hyper_connection_mixer.hc_norm.weight",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "hyper_connection_mixer.input_mix_weight_up.weight",
                head_tokens,
                streams_arg,
                block_arg,
                injection_arg,
                self.scratch.ones.as_arg(),
                combined_arg,
                true,
                320,
                &self.scratch.head_sample,
            )?;
            return if batch_gather {
                let head_rows = self.head_vocab_rows();
                self.launch_lm_head_gemm(0, batch, head_rows)?;
                self.launch_lm_head_post_at(batch, head_rows, 0)
            } else if last_row_only {
                let head_rows = self.head_vocab_rows();
                self.launch_lm_head_gemm(0, 1, head_rows)?;
                self.launch_lm_head_post_at(1, head_rows, row_offset)
            } else {
                self.launch_lm_head(tokens)
            };
        }
        self.launch(
            "hc_combine",
            head_tokens,
            head_tokens,
            1,
            &[
                streams_arg,
                block_arg,
                injection_arg,
                self.scratch.ones.as_arg(),
                combined_arg.clone(),
            ],
        )?;
        self.launch(
            "hc_gemma_rms_norm",
            head_tokens,
            head_tokens,
            1,
            &[
                combined_arg,
                self.tensor("hyper_connection_mixer.hc_norm.weight")?
                    .as_arg(),
                self.scratch.normed.as_arg(),
                RMS_EPS.into(),
            ],
        )?;
        self.gemm(
            &self.scratch.normed,
            "hyper_connection_mixer.input_mix_weight_down.weight",
            &self.scratch.lowrank,
            head_tokens,
            320,
            10240,
        )?;
        self.launch(
            "hc_lowrank_silu",
            head_tokens,
            head_tokens,
            1,
            &[self.scratch.lowrank.as_arg(), self.scratch.lowrank.as_arg()],
        )?;
        self.gemm(
            &self.scratch.lowrank,
            "hyper_connection_mixer.input_mix_weight_up.weight",
            &self.scratch.gates,
            head_tokens,
            10240,
            320,
        )?;
        self.launch(
            "hc_gated_mix",
            head_tokens,
            head_tokens,
            1,
            &[
                self.scratch.normed.as_arg(),
                self.scratch.gates.as_arg(),
                self.scratch.head_sample.as_arg(),
            ],
        )?;
        if batch_gather {
            let head_rows = self.head_vocab_rows();
            self.launch_lm_head_gemm(0, batch, head_rows)?;
            self.launch_lm_head_post_at(batch, head_rows, 0)
        } else if last_row_only {
            let head_rows = self.head_vocab_rows();
            self.launch_lm_head_gemm(0, 1, head_rows)?;
            self.launch_lm_head_post_at(1, head_rows, row_offset)
        } else {
            self.launch_lm_head(tokens)
        }
    }

    /// Runs the FinalHC mixer (`hc_norm` + `down` + `silu` + `up` + `gated_mix`) on a single
    /// already-combined row from `streams_a`, writing into `head_sample[0]`. Preserves the exact
    /// BF16 weight path when `original_tokens > qwen_hc_cuda_max_m` so sliced prefill FinalHC
    /// remains 100% lossless vs running on all `original_tokens` rows.
    fn launch_final_hc_mixer_only_row(
        &self,
        row_streams: KernelArg<'ctx, '_>,
        original_tokens: u32,
    ) -> Result<(), ExecutorError> {
        const NORM_W: &str = "hyper_connection_mixer.hc_norm.weight";
        const DOWN_W: &str = "hyper_connection_mixer.input_mix_weight_down.weight";
        const UP_W: &str = "hyper_connection_mixer.input_mix_weight_up.weight";
        if self.hc_elementwise_active(1) {
            if let Some(hc) = &self.hc_cuda
                && hc.mode().uses_w8a16()
                && (original_tokens as usize) > self.qwen_hc_cuda_max_m
            {
                let norm_arg = self.tensor(NORM_W)?.as_arg();
                self.timed(
                    || hc_cuda::COMBINE_NORM_KERNEL.to_owned(),
                    || {
                        hc.launch_combine_norm(
                            &self.stream,
                            row_streams.clone(),
                            row_streams.clone(),
                            self.scratch.pending_injection.as_arg(),
                            self.scratch.ones.as_arg(),
                            norm_arg.clone(),
                            row_streams.clone(),
                            self.scratch.normed.as_arg(),
                            false,
                            RMS_EPS,
                            1,
                        )
                    },
                )?;
                self.gemm(
                    &self.scratch.normed,
                    DOWN_W,
                    &self.scratch.down_projection,
                    1,
                    320,
                    10240,
                )?;
                self.launch(
                    "hc_down_epilogue",
                    1,
                    1,
                    1,
                    &[
                        self.scratch.down_projection.as_arg(),
                        self.scratch.lowrank.as_arg(),
                        self.scratch.pending_injection.as_arg(),
                        320i32.into(),
                    ],
                )?;
                if self.qwen_hc_up_bf16_fused_large_m && hc.has_up_bf16_large_m() {
                    let up_arg = self.tensor(UP_W)?.as_arg();
                    return self.timed(
                        || hc_cuda::UP_GATED_MIX_BF16_LARGE_M_KERNEL.to_owned(),
                        || {
                            hc.launch_up_gated_mix_bf16_large_m(
                                &self.stream,
                                &self.scratch.lowrank,
                                up_arg,
                                &self.scratch.normed,
                                &self.scratch.head_sample,
                                1,
                            )
                        },
                    );
                }
                self.gemm(
                    &self.scratch.lowrank,
                    UP_W,
                    &self.scratch.gates,
                    1,
                    10240,
                    320,
                )?;
                if self.qwen_hc_gated_mix_cuda && hc.has_gated_mix_chunks() {
                    return self.timed(
                        || hc_cuda::GATED_MIX_CHUNKS_KERNEL.to_owned(),
                        || {
                            hc.launch_gated_mix_chunks(
                                &self.stream,
                                &self.scratch.normed,
                                &self.scratch.gates,
                                &self.scratch.head_sample,
                                1,
                            )
                        },
                    );
                }
                return self.launch(
                    "hc_gated_mix_chunks",
                    1,
                    1,
                    1,
                    &[
                        self.scratch.normed.as_arg(),
                        self.scratch.gates.as_arg(),
                        self.scratch.head_sample.as_arg(),
                    ],
                );
            }
            return self.launch_mix_fused(
                NORM_W,
                DOWN_W,
                UP_W,
                1,
                row_streams.clone(),
                row_streams.clone(),
                self.scratch.pending_injection.as_arg(),
                self.scratch.ones.as_arg(),
                row_streams,
                false,
                320,
                &self.scratch.head_sample,
            );
        }
        self.launch(
            "hc_gemma_rms_norm",
            1,
            1,
            1,
            &[
                row_streams,
                self.tensor(NORM_W)?.as_arg(),
                self.scratch.normed.as_arg(),
                RMS_EPS.into(),
            ],
        )?;
        self.gemm(
            &self.scratch.normed,
            DOWN_W,
            &self.scratch.lowrank,
            1,
            320,
            10240,
        )?;
        self.launch(
            "hc_lowrank_silu",
            1,
            1,
            1,
            &[self.scratch.lowrank.as_arg(), self.scratch.lowrank.as_arg()],
        )?;
        self.gemm(
            &self.scratch.lowrank,
            UP_W,
            &self.scratch.gates,
            1,
            10240,
            320,
        )?;
        self.launch(
            "hc_gated_mix",
            1,
            1,
            1,
            &[
                self.scratch.normed.as_arg(),
                self.scratch.gates.as_arg(),
                self.scratch.head_sample.as_arg(),
            ],
        )
    }

    fn launch_lm_head(&self, tokens: u32) -> Result<(), ExecutorError> {
        let skip_lm_head = self.skip_prefill_lm_head.replace(false);
        // Logit row width of this head: full vocabulary, or the
        // pruned rows for a pruned W8A16 drafter (Unit XX). Pruned
        // drafter logits scratch is sized to `head_rows` per row.
        let head_rows = self.head_vocab_rows();
        // Wave Q1b / Q11 (`--qwen-prefill-last-logits`): during generation prefill (both
        // target Rank 1 and the layer-48 MTP drafter), non-final chunks discard next-token
        // logits completely, and final chunks only consume each request's last row.
        // `streams_a` is already materialized above for MTP drafter absorb / draft chaining.
        if self.qwen_prefill_last_logits
            && self.step_kind.get() == StepKind::GenerationPrefill
            && self.generation_logits.is_none()
            && self.topk_check_logits.is_none()
        {
            if skip_lm_head {
                return Ok(());
            }
            let last_rows = self.prefill_last_rows.borrow().clone();
            let count = if last_rows.len > 0 { last_rows.len } else { 1 };
            for i in 0..count {
                let row = if last_rows.len > 0 {
                    last_rows.rows[i] as usize
                } else {
                    tokens.saturating_sub(1) as usize
                };
                self.launch_lm_head_gemm(row * HIDDEN_SIZE, 1, head_rows)?;
                self.launch_lm_head_post_at(1, head_rows, row)?;
            }
            return Ok(());
        }
        self.launch_lm_head_gemm(0, tokens, head_rows)?;
        self.launch_lm_head_post_at(tokens, head_rows, 0)
    }

    fn launch_lm_head_gemm(
        &self,
        input_offset: usize,
        tokens: u32,
        head_rows: usize,
    ) -> Result<(), ExecutorError> {
        let needed_logits = (tokens as usize)
            .checked_mul(head_rows)
            .ok_or(CudaError::SizeOverflow("lm_head logits"))?;
        if needed_logits > self.scratch.head_logits.len() {
            return Err(ExecutorError::InvalidBatch(format!(
                "lm_head requires {needed_logits} elements ({tokens} x {head_rows}), \
                 but head_logits scratch only holds {} elements",
                self.scratch.head_logits.len()
            )));
        }
        if self.mtp_head
            && self.draft_head == DraftHead::W8a16
            && self.w8a16_backend.use_marlin_for(tokens)
            && self.tensors.contains_key("lm_head.sm80_w8a16_q.marlin")
        {
            // Present only when the head rows needed no Marlin padding
            // (see install_quantized_lm_head), so the logits keep the
            // head_rows stride the argmax below scans.
            let dense = self
                .marlin_dense
                .as_ref()
                .expect("Marlin dense backend loaded");
            self.launch_marlin_dense_gemm_on_offset(
                &self.stream,
                dense,
                &self.scratch.head_sample,
                input_offset,
                self.tensor("lm_head.sm80_w8a16_q.marlin")?,
                self.tensor("lm_head.sm80_w8a16_scale.marlin")?,
                &self.scratch.head_logits,
                tokens,
                head_rows as u32,
                HIDDEN_SIZE as u32,
            )?;
        } else if self.mtp_head && self.draft_head == DraftHead::W8a16 {
            // The draft head runs at M=1: UU's GEMV build beats the tiled default there.
            let spec = &self.kernels["w8a16_gemm"];
            let build = if tokens <= GEMV_MAX_M {
                spec.variants
                    .iter()
                    .find(|variant| variant.name == "gemv_n32_k128_w4")
                    .unwrap_or(spec)
            } else {
                spec
            };
            self.launch_spec(
                "w8a16_gemm",
                build,
                tokens,
                tokens,
                head_rows as u32,
                &[
                    self.scratch.head_sample.as_arg_at(input_offset)?,
                    self.tensor("lm_head.sm80_w8a16_q")?.as_arg(),
                    self.tensor("lm_head.sm80_w8a16_scale")?.as_arg(),
                    self.scratch.head_logits.as_arg(),
                    (tokens as i32).into(),
                    (head_rows as i32).into(),
                    (HIDDEN_SIZE as i32).into(),
                ],
            )?;
        } else if input_offset == 0 {
            self.gemm(
                &self.scratch.head_sample,
                "lm_head.weight",
                &self.scratch.head_logits,
                tokens,
                VOCAB_SIZE as u32,
                HIDDEN_SIZE as u32,
            )?;
        } else {
            self.gemm_input_offset(
                &self.scratch.head_sample,
                input_offset,
                "lm_head.weight",
                &self.scratch.head_logits,
                tokens,
                VOCAB_SIZE as u32,
                HIDDEN_SIZE as u32,
            )?;
        }
        Ok(())
    }

    fn launch_lm_head_post_at(
        &self,
        tokens: u32,
        head_rows: usize,
        out_row_offset: usize,
    ) -> Result<(), ExecutorError> {
        // A pruned drafter's argmax scans the pruned rows and
        // returns the mapped full-vocabulary id, so every downstream
        // consumer (next draft step's embedding, verification) sees
        // full ids. Unmapped heads pass the argmax buffer itself as a
        // never-loaded dummy map.
        let pruned =
            self.mtp_head && self.draft_head == DraftHead::W8a16 && self.draft_vocab.is_some();
        let (id_map, mapped) = if pruned {
            (self.tensor("lm_head.sm80_w8a16_id_map")?.as_arg(), 1_i32)
        } else {
            (self.scratch.head_argmax.as_arg(), 0_i32)
        };
        if self.fast_draft_sampling
            && self.head_topk.get()
            && self.head_topk_batch_presence20.get()
            && let (Some(topk), Some(topk_cuda), Some(bp), Some(splits)) = (
                &self.topk,
                &self.topk_cuda,
                &self.batch_presence_topk,
                topk_cuda::TopkCudaBackend::batch_splits_for_step_with_override(
                    tokens,
                    head_rows,
                    self.batch_topk_splits_override,
                ),
            )
            && let (Some(split_fn), Some(split_cfg), Some(merge_fn), Some(merge_cfg)) = (
                topk_cuda.split20_penalized_batch_function(),
                topk_cuda.split20_penalized_batch_config(tokens, splits),
                topk_cuda.merge20_penalized_function(),
                topk_cuda.merge20_penalized_config(tokens),
            )
        {
            let vocab_words = head_rows.div_ceil(32) as i32;
            let split_args = [
                self.scratch.head_logits.as_arg(),
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                bp.masks_dev.as_arg(),
                bp.row_to_slot_dev.as_arg(),
                bp.row_to_step_offset_dev.as_arg(),
                bp.step_tokens_dev.as_arg(),
                bp.penalty_dev.as_arg(),
                vocab_words.into(),
                1_i32.into(),
                (head_rows as i32).into(),
            ];
            self.timed(
                || topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL.to_owned(),
                || Ok(self.stream.launch(split_fn, split_cfg, &split_args)?),
            )?;
            let merge_args = [
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                topk.logits.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                topk.ids.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                self.scratch.head_argmax.as_arg_at(out_row_offset)?,
                id_map,
                (splits as i32).into(),
                (head_rows as i32).into(),
                mapped.into(),
            ];
            self.timed(
                || topk_cuda::MERGE20_PENALIZED_KERNEL.to_owned(),
                || Ok(self.stream.launch(merge_fn, merge_cfg, &merge_args)?),
            )?;
            return Ok(());
        }
        if self.fast_draft_sampling
            && self.head_topk.get()
            && let (Some(topk), Some(topk_cuda), Some(splits)) = (
                &self.topk,
                &self.topk_cuda,
                topk_cuda::TopkCudaBackend::splits_for_step(tokens, head_rows),
            )
        {
            if self.head_topk_presence20.get()
                && let (Some(presence), Some(merge_fn), Some(merge_cfg)) = (
                    &self.presence_topk,
                    topk_cuda.merge20_penalized_function(),
                    topk_cuda.merge20_penalized_config(tokens),
                )
            {
                if self.active_tree_step.get().is_some()
                    && let (Some(tree_scratch), Some(split_fn), Some(split_cfg)) = (
                        self.tree_scratch.as_ref(),
                        topk_cuda.split20_penalized_tree_function(),
                        topk_cuda.split20_penalized_tree_config(tokens, splits),
                    )
                {
                    let split_args = [
                        self.scratch.head_logits.as_arg(),
                        topk_cuda.part_keys_buffer().as_arg(),
                        topk_cuda.part_nan_buffer().as_arg(),
                        presence.mask_dev.as_arg(),
                        presence.step_tokens_dev.as_arg(),
                        presence.penalty_dev.as_arg(),
                        1_i32.into(),
                        (head_rows as i32).into(),
                        tree_scratch.presence_anc_arg()?,
                    ];
                    self.timed(
                        || topk_cuda::SPLIT20_PENALIZED_TREE_KERNEL.to_owned(),
                        || Ok(self.stream.launch(split_fn, split_cfg, &split_args)?),
                    )?;
                } else if let (Some(split_fn), Some(split_cfg)) = (
                    topk_cuda.split20_penalized_function(),
                    topk_cuda.split20_penalized_config(tokens, splits),
                ) {
                    let split_args = [
                        self.scratch.head_logits.as_arg(),
                        topk_cuda.part_keys_buffer().as_arg(),
                        topk_cuda.part_nan_buffer().as_arg(),
                        presence.mask_dev.as_arg(),
                        presence.step_tokens_dev.as_arg(),
                        presence.penalty_dev.as_arg(),
                        1_i32.into(),
                        (head_rows as i32).into(),
                    ];
                    self.timed(
                        || topk_cuda::SPLIT20_PENALIZED_KERNEL.to_owned(),
                        || Ok(self.stream.launch(split_fn, split_cfg, &split_args)?),
                    )?;
                } else {
                    return Err(ExecutorError::Manifest(
                        "presence topk20 split kernel missing".to_owned(),
                    ));
                }
                let merge_args = [
                    topk_cuda.part_keys_buffer().as_arg(),
                    topk_cuda.part_nan_buffer().as_arg(),
                    topk.logits.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                    topk.ids.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                    self.scratch.head_argmax.as_arg_at(out_row_offset)?,
                    id_map,
                    (splits as i32).into(),
                    (head_rows as i32).into(),
                    mapped.into(),
                ];
                self.timed(
                    || topk_cuda::MERGE20_PENALIZED_KERNEL.to_owned(),
                    || Ok(self.stream.launch(merge_fn, merge_cfg, &merge_args)?),
                )?;
                return Ok(());
            }
            let use_topk20 = self.head_topk_fast20.get() && topk_cuda.has_topk20();
            let (split_name, split_fn, split_cfg, merge_name, merge_fn, merge_cfg) = if use_topk20 {
                (
                    topk_cuda::SPLIT20_KERNEL,
                    topk_cuda.split20_function().expect("topk20 split"),
                    topk_cuda
                        .split20_config(tokens, splits)
                        .expect("topk20 split config"),
                    topk_cuda::MERGE20_KERNEL,
                    topk_cuda.merge20_function().expect("topk20 merge"),
                    topk_cuda
                        .merge20_config(tokens)
                        .expect("topk20 merge config"),
                )
            } else {
                (
                    topk_cuda::SPLIT_KERNEL,
                    topk_cuda.split_function(),
                    topk_cuda.split_config(tokens, splits),
                    topk_cuda::MERGE_KERNEL,
                    topk_cuda.merge_function(),
                    topk_cuda.merge_config(tokens),
                )
            };
            let split_args = [
                self.scratch.head_logits.as_arg(),
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                (head_rows as i32).into(),
            ];
            self.timed(
                || split_name.to_owned(),
                || Ok(self.stream.launch(split_fn, split_cfg, &split_args)?),
            )?;
            let merge_args = [
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                topk.logits.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                topk.ids.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                self.scratch.head_argmax.as_arg_at(out_row_offset)?,
                id_map,
                (splits as i32).into(),
                (head_rows as i32).into(),
                mapped.into(),
            ];
            self.timed(
                || merge_name.to_owned(),
                || Ok(self.stream.launch(merge_fn, merge_cfg, &merge_args)?),
            )?;
            return Ok(());
        }
        let argmax_splits = if !self.head_topk.get() {
            if self.fast_argmax_cuda {
                topk_cuda::TopkCudaBackend::splits_for_step(tokens, head_rows).or_else(|| {
                    self.fast_batch_topk
                        .then(|| {
                            topk_cuda::TopkCudaBackend::batch_splits_for_step_with_override(
                                tokens,
                                head_rows,
                                self.batch_topk_splits_override,
                            )
                        })
                        .flatten()
                })
            } else if self.fast_batch_topk && tokens > 16 {
                topk_cuda::TopkCudaBackend::batch_splits_for_step_with_override(
                    tokens,
                    head_rows,
                    self.batch_topk_splits_override,
                )
            } else {
                None
            }
        } else {
            None
        };
        if let (Some(topk_cuda), Some(splits)) = (&self.topk_cuda, argmax_splits)
            && topk_cuda.has_argmax()
        {
            let split_fn = topk_cuda
                .argmax_split_function()
                .expect("lm_argmax_split_cuda");
            let split_cfg = topk_cuda
                .argmax_split_config(tokens, splits)
                .expect("lm_argmax_split_cuda config");
            let merge_fn = topk_cuda
                .argmax_merge_function()
                .expect("lm_argmax_merge_cuda");
            let merge_cfg = topk_cuda
                .argmax_merge_config(tokens)
                .expect("lm_argmax_merge_cuda config");
            let split_args = [
                self.scratch.head_logits.as_arg(),
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                (head_rows as i32).into(),
            ];
            self.timed(
                || topk_cuda::ARGMAX_SPLIT_KERNEL.to_owned(),
                || Ok(self.stream.launch(split_fn, split_cfg, &split_args)?),
            )?;
            let merge_args = [
                topk_cuda.part_keys_buffer().as_arg(),
                topk_cuda.part_nan_buffer().as_arg(),
                self.scratch.head_argmax.as_arg_at(out_row_offset)?,
                id_map,
                (splits as i32).into(),
                (head_rows as i32).into(),
                mapped.into(),
            ];
            self.timed(
                || topk_cuda::ARGMAX_MERGE_KERNEL.to_owned(),
                || Ok(self.stream.launch(merge_fn, merge_cfg, &merge_args)?),
            )?;
            return Ok(());
        }
        self.launch(
            "lm_argmax",
            tokens,
            tokens,
            1,
            &[
                self.scratch.head_logits.as_arg(),
                self.scratch.head_argmax.as_arg_at(out_row_offset)?,
                id_map,
                (head_rows as i32).into(),
                mapped.into(),
            ],
        )?;
        // The candidates of a sampled step: the target's over the full vocabulary, a
        // drafter's (`--draft-sampling`) over its own head rows.
        if self.head_topk.get()
            && let Some(topk) = &self.topk
        {
            self.launch(
                "lm_topk",
                tokens,
                tokens,
                1,
                &[
                    self.scratch.head_logits.as_arg(),
                    topk.logits.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                    topk.ids.as_arg_at(out_row_offset * sample::TOP_K_MAX)?,
                    (head_rows as i32).into(),
                ],
            )?;
        }
        Ok(())
    }

    /// PLE on the materialized streams in `streams_a`, in place: kv_proj, gate, then the
    /// dilated short convolution plus outer residual (ple_layer.py:408-429, model.py:313-331).
    fn launch_ple(
        &self,
        ple: &PleState<'ctx>,
        layer: u32,
        tokens: u32,
        batch: u32,
    ) -> Result<(), ExecutorError> {
        self.set_timing_section(perf::TimingSection::Ple);
        let prefix = format!("layers.{layer}.ple.");
        self.gemm(
            &ple.embeddings,
            &(prefix.clone() + "kv_proj.weight"),
            &ple.kv,
            tokens,
            PLE_KV_WIDTH as u32,
            PLE_EMBED as u32,
        )?;
        self.launch(
            "ple_gate",
            tokens,
            batch,
            1,
            &[
                ple.kv.as_arg(),
                ple.kv.as_arg_at(HC_WIDTH)?,
                self.scratch.streams_a.as_arg(),
                self.tensor(&(prefix.clone() + "norm_key.weight"))?.as_arg(),
                self.tensor(&(prefix.clone() + "norm_query.weight"))?
                    .as_arg(),
                self.tensor(&(prefix.clone() + "norm_conv.weight"))?
                    .as_arg(),
                ple.gated.as_arg(),
                ple.normed.as_arg(),
                (PLE_KV_WIDTH as i32).into(),
                (PLE_KV_WIDTH as i32).into(),
                RMS_EPS.into(),
            ],
        )?;
        let is_k8 = self.decode_slot_stride > MAX_TOKENS;
        if self.active_tree_step.get().is_some()
            && !self.step_kind.get().is_prefill()
            && let (Some(gdn_cuda), Some(tree_scratch)) =
                (self.gdn_cuda.as_ref(), self.tree_scratch.as_ref())
        {
            let tree_args = [
                ple.normed.as_arg(),
                ple.state.as_arg(),
                self.tensor(&(prefix + "conv1d.weight"))?.as_arg(),
                ple.gated.as_arg(),
                self.scratch.streams_a.as_arg(),
                self.scratch.streams_a.as_arg(),
                ple.snapshots.as_arg(),
                self.scratch.conv_indices.as_arg(),
                self.scratch.token_request.as_arg(),
                self.scratch.query_starts.as_arg(),
                tree_scratch.ple_anc_arg()?,
                (tokens as i32).into(),
            ];
            self.timed(
                || gdn_cuda::PLE_SHORT_CONV_TREE_K8_KERNEL.to_owned(),
                || gdn_cuda.launch_ple_short_conv_tree_k8(&self.stream, tokens, &tree_args),
            )?;
            return Ok(());
        }
        let (ple_conv_name, build) = if self.step_kind.get().is_prefill() {
            ("ple_short_conv", self.prefill_spec("ple_short_conv")?)
        } else if is_k8 {
            ("ple_short_conv_k8", &self.kernels["ple_short_conv_k8"])
        } else {
            ("ple_short_conv", &self.kernels["ple_short_conv"])
        };
        self.launch_spec(
            ple_conv_name,
            build,
            tokens,
            batch,
            1,
            &[
                ple.normed.as_arg(),
                ple.state.as_arg(),
                self.tensor(&(prefix + "conv1d.weight"))?.as_arg(),
                ple.gated.as_arg(),
                self.scratch.streams_a.as_arg(),
                self.scratch.streams_a.as_arg(),
                ple.snapshots.as_arg(),
                self.scratch.conv_indices.as_arg(),
                self.scratch.token_request.as_arg(),
                self.scratch.query_starts.as_arg(),
            ],
        )?;
        if self.step_kind.get().is_prefill() {
            let final_history = if is_k8 {
                "ple_final_history_k8"
            } else {
                "ple_final_history"
            };
            self.launch(
                final_history,
                batch,
                batch,
                1,
                &[
                    ple.normed.as_arg(),
                    ple.state.as_arg(),
                    ple.snapshots.as_arg(),
                    self.scratch.conv_indices.as_arg(),
                    self.scratch.query_starts.as_arg(),
                ],
            )?;
        }
        Ok(())
    }

    fn hc_elementwise_active(&self, tokens: u32) -> bool {
        match self.hc_kernels {
            HcKernels::Legacy => false,
            // The RMS-reordering variant stays validated-shape only.
            HcKernels::FusedElementwise => tokens as usize <= MAX_TOKENS,
            // FusedExact preserves legacy combine/RMS arithmetic and
            // per-element epilogue/mix math (bit-identity argument in
            // docs/hc-elementwise.md); its kernels are row-parallel
            // with flat-sized scratch, so prefill chunks to 80 rows
            // take it too instead of the (M,1) legacy mix (Unit EEE).
            HcKernels::FusedExact => tokens as usize <= self.max_flat_rows,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mix_fused(
        &self,
        norm_weight: &str,
        down_weight: &str,
        up_weight: &str,
        tokens: u32,
        streams: KernelArg<'ctx, '_>,
        block: KernelArg<'ctx, '_>,
        injection: KernelArg<'ctx, '_>,
        has_pending: KernelArg<'ctx, '_>,
        combined: KernelArg<'ctx, '_>,
        combine: bool,
        down_n: u32,
        output: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        if let Some(hc) = &self.hc_cuda {
            let norm_arg = self.tensor(norm_weight)?.as_arg();
            if self.qwen_hc_cuda_v5
                && tokens as usize <= self.qwen_hc_cuda_max_m
                && tokens <= hc_cuda::HC_V5_STREAM_FUSED_MAX_M
            {
                let (down_q_name, down_scale_name) = hc_w8a16_copy_names(down_weight);
                let (up_q_name, up_scale_name) = hc_w8a16_copy_names(up_weight);
                let down_q = match self.tensor(&down_q_name)? {
                    TensorBuffer::I8(buf) => buf,
                    _ => return Err(ExecutorError::MissingTensor(down_q_name)),
                };
                let down_scales = match self.tensor(&down_scale_name)? {
                    TensorBuffer::F32(buf) => buf,
                    _ => return Err(ExecutorError::MissingTensor(down_scale_name)),
                };
                let up_q = match self.tensor(&up_q_name)? {
                    TensorBuffer::I8(buf) => buf,
                    _ => return Err(ExecutorError::MissingTensor(up_q_name)),
                };
                let up_scales = match self.tensor(&up_scale_name)? {
                    TensorBuffer::F32(buf) => buf,
                    _ => return Err(ExecutorError::MissingTensor(up_scale_name)),
                };
                let write_injection = down_n > 320;
                self.timed(
                    || hc_cuda::COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL.to_owned(),
                    || {
                        hc.launch_combine_norm_down_w8a16_repacked_m8(
                            &self.stream,
                            streams.clone(),
                            block.clone(),
                            injection.clone(),
                            has_pending.clone(),
                            norm_arg.clone(),
                            combined.clone(),
                            &self.scratch.normed,
                            down_q,
                            down_scales,
                            &self.scratch.lowrank,
                            write_injection,
                            combine,
                            RMS_EPS,
                            tokens,
                            down_n,
                        )
                    },
                )?;
                self.timed(
                    || hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL.to_owned(),
                    || {
                        hc.launch_up_gated_mix_w8a16_repacked_m8(
                            &self.stream,
                            &self.scratch.lowrank,
                            up_q,
                            up_scales,
                            &self.scratch.normed,
                            output,
                            write_injection.then_some(&self.scratch.pending_injection),
                            tokens,
                        )
                    },
                )?;
                return Ok(());
            }
            self.timed(
                || hc_cuda::COMBINE_NORM_KERNEL.to_owned(),
                || {
                    hc.launch_combine_norm(
                        &self.stream,
                        streams.clone(),
                        block.clone(),
                        injection.clone(),
                        has_pending.clone(),
                        norm_arg.clone(),
                        combined.clone(),
                        self.scratch.normed.as_arg(),
                        combine,
                        RMS_EPS,
                        tokens,
                    )
                },
            )?;
            if tokens as usize <= self.qwen_hc_cuda_max_m {
                match hc.mode() {
                    QwenHcCudaMode::Bf16 => {
                        let down_buf = match self.tensor(down_weight)? {
                            TensorBuffer::Bf16(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(down_weight.to_owned())),
                        };
                        let up_buf = match self.tensor(up_weight)? {
                            TensorBuffer::Bf16(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(up_weight.to_owned())),
                        };
                        self.timed(
                            || hc_cuda::DOWN_BF16_FUSED_KERNEL.to_owned(),
                            || {
                                hc.launch_down_bf16_fused(
                                    &self.stream,
                                    &self.scratch.normed,
                                    down_buf,
                                    &self.scratch.lowrank,
                                    &self.scratch.pending_injection,
                                    tokens,
                                    down_n,
                                    HC_WIDTH as u32,
                                )
                            },
                        )?;
                        self.timed(
                            || hc_cuda::UP_GATED_MIX_BF16_KERNEL.to_owned(),
                            || {
                                hc.launch_up_gated_mix_bf16(
                                    &self.stream,
                                    &self.scratch.lowrank,
                                    up_buf,
                                    &self.scratch.normed,
                                    output,
                                    tokens,
                                )
                            },
                        )?;
                    }
                    QwenHcCudaMode::W8a16 => {
                        let (down_q_name, down_scale_name) = hc_w8a16_copy_names(down_weight);
                        let (up_q_name, up_scale_name) = hc_w8a16_copy_names(up_weight);
                        let down_q = match self.tensor(&down_q_name)? {
                            TensorBuffer::I8(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(down_q_name)),
                        };
                        let down_scales = match self.tensor(&down_scale_name)? {
                            TensorBuffer::F32(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(down_scale_name)),
                        };
                        let up_q = match self.tensor(&up_q_name)? {
                            TensorBuffer::I8(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(up_q_name)),
                        };
                        let up_scales = match self.tensor(&up_scale_name)? {
                            TensorBuffer::F32(buf) => buf,
                            _ => return Err(ExecutorError::MissingTensor(up_scale_name)),
                        };
                        if self.qwen_hc_cuda_v5 {
                            if tokens > hc_cuda::HC_CUDA_M16_MAX_M {
                                // Wave P3 (hc_cuda_v6): 17 <= M <= qwen_hc_cuda_max_m <= 64.
                                // Reuses pre-repacked W_down_q and W_up_q loaded ONCE per CTA
                                // across up to four 16-row m_tiles; leaves M <= 16 untouched.
                                self.timed(
                                    || hc_cuda::DOWN_W8A16_REPACKED_FUSED_M64_KERNEL.to_owned(),
                                    || {
                                        hc.launch_down_w8a16_repacked_fused_m64(
                                            &self.stream,
                                            &self.scratch.normed,
                                            down_q,
                                            down_scales,
                                            &self.scratch.lowrank,
                                            &self.scratch.pending_injection,
                                            tokens,
                                            down_n,
                                            HC_WIDTH as u32,
                                        )
                                    },
                                )?;
                                self.timed(
                                    || hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL.to_owned(),
                                    || {
                                        hc.launch_up_gated_mix_w8a16_repacked_m64(
                                            &self.stream,
                                            &self.scratch.lowrank,
                                            up_q,
                                            up_scales,
                                            &self.scratch.normed,
                                            output,
                                            tokens,
                                        )
                                    },
                                )?;
                            } else {
                                // 6 <= M <= 16: W_down_q and W_up_q are pre-repacked;
                                // hc_down_w8a16_repacked_fused_cuda writes pending_injection directly.
                                self.timed(
                                    || hc_cuda::DOWN_W8A16_REPACKED_FUSED_KERNEL.to_owned(),
                                    || {
                                        hc.launch_down_w8a16_repacked_fused(
                                            &self.stream,
                                            &self.scratch.normed,
                                            down_q,
                                            down_scales,
                                            &self.scratch.lowrank,
                                            &self.scratch.pending_injection,
                                            tokens,
                                            down_n,
                                            HC_WIDTH as u32,
                                        )
                                    },
                                )?;
                                if tokens <= hc_cuda::HC_CUDA_V5_MAX_M {
                                    // 6 <= M <= 8: hc_up_v2 beats hc_up_repacked at every M <= 8.
                                    // Pass injection_out = None because hc_down_w8a16_repacked_fused
                                    // already wrote pending_injection directly (nothing staged).
                                    self.timed(
                                        || {
                                            hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL
                                                .to_owned()
                                        },
                                        || {
                                            hc.launch_up_gated_mix_w8a16_repacked_m8(
                                                &self.stream,
                                                &self.scratch.lowrank,
                                                up_q,
                                                up_scales,
                                                &self.scratch.normed,
                                                output,
                                                None,
                                                tokens,
                                            )
                                        },
                                    )?;
                                } else {
                                    self.timed(
                                        || hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL.to_owned(),
                                        || {
                                            hc.launch_up_gated_mix_w8a16_repacked(
                                                &self.stream,
                                                &self.scratch.lowrank,
                                                up_q,
                                                up_scales,
                                                &self.scratch.normed,
                                                output,
                                                tokens,
                                            )
                                        },
                                    )?;
                                }
                            }
                        } else {
                            self.timed(
                                || hc_cuda::DOWN_W8A16_FUSED_KERNEL.to_owned(),
                                || {
                                    hc.launch_down_w8a16_fused(
                                        &self.stream,
                                        &self.scratch.normed,
                                        down_q,
                                        down_scales,
                                        &self.scratch.lowrank,
                                        &self.scratch.pending_injection,
                                        tokens,
                                        down_n,
                                        HC_WIDTH as u32,
                                    )
                                },
                            )?;
                            if self.qwen_hc_up_repacked {
                                self.timed(
                                    || hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL.to_owned(),
                                    || {
                                        hc.launch_up_gated_mix_w8a16_repacked(
                                            &self.stream,
                                            &self.scratch.lowrank,
                                            up_q,
                                            up_scales,
                                            &self.scratch.normed,
                                            output,
                                            tokens,
                                        )
                                    },
                                )?;
                            } else {
                                self.timed(
                                    || hc_cuda::UP_GATED_MIX_W8A16_KERNEL.to_owned(),
                                    || {
                                        hc.launch_up_gated_mix_w8a16(
                                            &self.stream,
                                            &self.scratch.lowrank,
                                            up_q,
                                            up_scales,
                                            &self.scratch.normed,
                                            output,
                                            tokens,
                                        )
                                    },
                                )?;
                            }
                        }
                    }
                    QwenHcCudaMode::Off => unreachable!("hc_cuda is only loaded when enabled"),
                }
                return Ok(());
            }
        } else if self.hc_kernels == HcKernels::FusedExact {
            self.launch(
                "hc_combine_norm",
                tokens,
                tokens,
                1,
                &[
                    streams,
                    block,
                    injection,
                    has_pending,
                    self.tensor(norm_weight)?.as_arg(),
                    combined,
                    self.scratch.normed.as_arg(),
                    i32::from(combine).into(),
                    RMS_EPS.into(),
                ],
            )?;
        } else {
            let combined_out = if combine {
                combined.clone()
            } else {
                self.scratch.normed.as_arg()
            };
            // Both RMS launches borrow MoE's split-K allocation as FP32 scratch. Stream order
            // makes finish consume the partials before a later MoE/GDN launch reuses the allocation.
            self.launch(
                "hc_combine_norm_partial",
                tokens,
                tokens,
                1,
                &[
                    streams,
                    block,
                    injection,
                    has_pending,
                    combined_out,
                    self.scratch.moe_splitk_partials.as_arg(),
                    i32::from(combine).into(),
                ],
            )?;
            self.launch(
                "hc_combine_norm_finish",
                tokens,
                tokens,
                1,
                &[
                    combined,
                    self.tensor(norm_weight)?.as_arg(),
                    self.scratch.moe_splitk_partials.as_arg(),
                    self.scratch.normed.as_arg(),
                    RMS_EPS.into(),
                ],
            )?;
        }
        self.gemm(
            &self.scratch.normed,
            down_weight,
            &self.scratch.down_projection,
            tokens,
            down_n,
            10240,
        )?;
        self.launch(
            "hc_down_epilogue",
            tokens,
            tokens,
            1,
            &[
                self.scratch.down_projection.as_arg(),
                self.scratch.lowrank.as_arg(),
                self.scratch.pending_injection.as_arg(),
                (down_n as i32).into(),
            ],
        )?;
        if self.qwen_hc_up_bf16_fused_large_m
            && let Some(hc) = &self.hc_cuda
            && hc.has_up_bf16_large_m()
        {
            let up_arg = self.tensor(up_weight)?.as_arg();
            return self.timed(
                || hc_cuda::UP_GATED_MIX_BF16_LARGE_M_KERNEL.to_owned(),
                || {
                    hc.launch_up_gated_mix_bf16_large_m(
                        &self.stream,
                        &self.scratch.lowrank,
                        up_arg,
                        &self.scratch.normed,
                        output,
                        tokens,
                    )
                },
            );
        }
        self.gemm(
            &self.scratch.lowrank,
            up_weight,
            &self.scratch.gates,
            tokens,
            10240,
            320,
        )?;
        if self.qwen_hc_gated_mix_cuda
            && let Some(hc) = &self.hc_cuda
            && hc.has_gated_mix_chunks()
        {
            self.timed(
                || hc_cuda::GATED_MIX_CHUNKS_KERNEL.to_owned(),
                || {
                    hc.launch_gated_mix_chunks(
                        &self.stream,
                        &self.scratch.normed,
                        &self.scratch.gates,
                        output,
                        tokens,
                    )
                },
            )
        } else {
            self.launch(
                "hc_gated_mix_chunks",
                tokens,
                tokens,
                1,
                &[
                    self.scratch.normed.as_arg(),
                    self.scratch.gates.as_arg(),
                    output.as_arg(),
                ],
            )
        }
    }

    fn launch_mix(
        &self,
        layer: u32,
        role: &str,
        batch: u32,
        streams: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        self.set_timing_section(perf::TimingSection::Hc);
        let prefix = format!("layers.{layer}.{role}_hyper_connection.");
        self.launch(
            "hc_gemma_rms_norm",
            batch,
            batch,
            1,
            &[
                streams.as_arg(),
                self.tensor(&(prefix.clone() + "hc_norm.weight"))?.as_arg(),
                self.scratch.normed.as_arg(),
                RMS_EPS.into(),
            ],
        )?;
        self.gemm(
            &self.scratch.normed,
            &(prefix.clone() + "input_mix_weight_down_block_inject.weight"),
            &self.scratch.down_projection,
            batch,
            336,
            10240,
        )?;
        // Split each token's 336 columns into the 320 low-rank and 4 injection values.
        if self.moe_zero_copy_overlap
            && let Some(rc) = &self.router_cuda
        {
            self.timed(
                || "split_hc_down_bf16".to_owned(),
                || {
                    rc.launch_split_hc_down(
                        &self.stream,
                        &self.scratch.down_projection,
                        &self.scratch.lowrank,
                        &self.scratch.pending_injection,
                        batch,
                    )
                },
            )?;
        } else {
            let rows = batch as usize;
            self.stream.copy_device_strided(
                &self.scratch.down_projection,
                0,
                336,
                &self.scratch.lowrank,
                0,
                320,
                320,
                rows,
            )?;
            self.stream.copy_device_strided(
                &self.scratch.down_projection,
                320,
                336,
                &self.scratch.pending_injection,
                0,
                HC_STREAMS,
                HC_STREAMS,
                rows,
            )?;
        }
        self.launch(
            "hc_lowrank_silu",
            batch,
            batch,
            1,
            &[self.scratch.lowrank.as_arg(), self.scratch.lowrank.as_arg()],
        )?;
        self.gemm(
            &self.scratch.lowrank,
            &(prefix + "input_mix_weight_up.weight"),
            &self.scratch.gates,
            batch,
            10240,
            320,
        )?;
        self.launch(
            "hc_gated_mix",
            batch,
            batch,
            1,
            &[
                self.scratch.normed.as_arg(),
                self.scratch.gates.as_arg(),
                output.as_arg(),
            ],
        )?;
        Ok(())
    }

    fn launch_gdn(
        &self,
        position: usize,
        layer: u32,
        tokens: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        self.set_timing_section(perf::TimingSection::GdnProjection);
        let name = |suffix: &str| format!("layers.{layer}.linear_attn.{suffix}");
        let states = self.states[position].gdn().expect("a GDN layer");
        // Wave Q21-v3: when `--gdn-decode-fast` is enabled with `--moe-zero-copy-overlap`,
        // overlap the tiny BF16 `in_proj_ba` GEMM (`[M, 96, 2560]`) on `moe_aux` against
        // Marlin W8A16 `in_proj_qkvz` (`[M, 16384, 2560]`) on `self.stream`. They read the
        // same `input` and write disjoint buffers (`scratch.ba` + `moe_aux_blas_workspace`
        // vs `scratch.qkvz` + `marlin_dense.{locks,c_tmp}`), hiding ~6.7 us/layer (-0.24 ms
        // across 36 GDN layers) with 0 B extra VRAM and bit-exact outputs.
        let overlap_ba_aux = if self.gdn_decode_fast
            && !self.qkvz_bf16
            && self.w8a16_backend.use_marlin_for(tokens)
            && self.small_gemm != SmallGemm::Triton
            && self.blas.is_some()
            && self.moe_aux_blas_workspace.is_some()
            && !self.gemm_triton_families.contains(&GemmFamily::Gdn)
        {
            self.moe_aux.as_ref()
        } else {
            None
        };
        if let Some(aux) = overlap_ba_aux {
            let dense = self
                .marlin_dense
                .as_ref()
                .expect("Marlin dense backend loaded");
            // Resolve both Marlin tensors BEFORE forking `aux.stream` so no early `?`
            // can bypass `join_stream` during CUDA-graph capture.
            let qkvz_q = self.tensor(&name("in_proj_qkvz.sm80_w8a16_q.marlin"))?;
            let qkvz_scale = self.tensor(&name("in_proj_qkvz.sm80_w8a16_scale.marlin"))?;
            self.stream.record_sync_event(&aux.fork_event)?;
            aux.stream.wait_sync_event(&aux.fork_event)?;
            let ba_result = self.gemm_on(
                &aux.stream,
                self.moe_aux_blas_workspace.as_ref(),
                input,
                &name("in_proj_ba.weight"),
                &self.scratch.ba,
                tokens,
                96,
                2560,
            );
            let qkvz_result = if ba_result.is_ok() {
                self.launch_marlin_dense_gemm(
                    dense,
                    input,
                    qkvz_q,
                    qkvz_scale,
                    &self.scratch.qkvz,
                    tokens,
                    QKVZ_WIDTH as u32,
                    2560,
                )
            } else {
                Ok(())
            };
            // Always join `aux.stream` back onto `self.stream` even on error so CUDA
            // stream capture never leaves a dangling forked stream.
            let join_result = self.stream.join_stream(&aux.stream, &aux.join_event);
            ba_result?;
            qkvz_result?;
            join_result?;
        } else {
            // Diagnostic (ExecutorOptions::qkvz_bf16, defaulting to SM80_QKVZ_BF16 at load):
            // the BF16 weight separates kernel errors from int8 rounding.
            if self.qkvz_bf16 {
                self.gemm(
                    input,
                    &name("in_proj_qkvz.weight"),
                    &self.scratch.qkvz,
                    tokens,
                    QKVZ_WIDTH as u32,
                    2560,
                )?;
            } else if self.w8a16_backend.use_marlin_for(tokens) {
                let dense = self
                    .marlin_dense
                    .as_ref()
                    .expect("Marlin dense backend loaded");
                self.launch_marlin_dense_gemm(
                    dense,
                    input,
                    self.tensor(&name("in_proj_qkvz.sm80_w8a16_q.marlin"))?,
                    self.tensor(&name("in_proj_qkvz.sm80_w8a16_scale.marlin"))?,
                    &self.scratch.qkvz,
                    tokens,
                    QKVZ_WIDTH as u32,
                    2560,
                )?;
            } else {
                self.launch_spec(
                    "w8a16_gemm",
                    self.w8a16_build(tokens),
                    tokens,
                    batch,
                    QKVZ_WIDTH as u32,
                    &[
                        input.as_arg(),
                        self.tensor(&name("in_proj_qkvz.sm80_w8a16_q"))?.as_arg(),
                        self.tensor(&name("in_proj_qkvz.sm80_w8a16_scale"))?
                            .as_arg(),
                        self.scratch.qkvz.as_arg(),
                        (tokens as i32).into(),
                        (QKVZ_WIDTH as i32).into(),
                        2560_i32.into(),
                    ],
                )?;
            }
            self.gemm(
                input,
                &name("in_proj_ba.weight"),
                &self.scratch.ba,
                tokens,
                96,
                2560,
            )?;
        }
        let is_prefill = self.step_kind.get().is_prefill();
        let use_gdn_decode_fast = self.gdn_decode_fast && self.gdn_cuda.is_some();
        let use_gdn_prefill_conv_fused = is_prefill
            && self.gdn_prefill_conv_fused
            && self.gdn_kernels == GdnKernels::CudaChunk
            && self
                .gdn_chunk_cuda
                .as_ref()
                .is_some_and(|chunk_cuda| chunk_cuda.has_conv_prepare_ba_prefill());
        if !((use_gdn_decode_fast && !is_prefill) || use_gdn_prefill_conv_fused) {
            if self.moe_zero_copy_overlap
                && let Some(rc) = &self.router_cuda
            {
                self.timed(
                    || "split_ba_bf16".to_owned(),
                    || {
                        rc.launch_split_ba(
                            &self.stream,
                            &self.scratch.ba,
                            &self.scratch.a,
                            &self.scratch.b,
                            tokens,
                        )
                    },
                )?;
            } else {
                for (offset, target) in [(48, &self.scratch.a), (0, &self.scratch.b)] {
                    self.stream.copy_device_strided(
                        &self.scratch.ba,
                        offset,
                        96,
                        target,
                        0,
                        48,
                        48,
                        tokens as usize,
                    )?;
                }
            }
        }
        self.set_timing_section(perf::TimingSection::GdnConvRecurrent);
        // Decode requests carry <= MAX_TOKENS rows each and the fused kernels
        // index every sequence by query_starts, so any decode batch qualifies;
        // prefill steps (any size since batched prefill) need the final-state-only builds.
        let mut fused_norm_ran = false;
        if matches!(
            self.gdn_kernels,
            GdnKernels::FusedExact
                | GdnKernels::FusedBatch
                | GdnKernels::CudaWarp
                | GdnKernels::CudaHybrid
                | GdnKernels::CudaChunk
        ) && !is_prefill
        {
            if self.active_tree_step.get().is_some()
                && let (Some(gdn_cuda), Some(tree_scratch)) =
                    (self.gdn_cuda.as_ref(), self.tree_scratch.as_ref())
            {
                let conv_out_arg = if self.scratch.diagnostics {
                    self.scratch.conv_output.as_arg()
                } else {
                    0_u64.into()
                };
                let conv_ba_tree_args = [
                    self.scratch.qkvz.as_arg(),
                    self.tensor(&name("conv1d.weight"))?.as_arg(),
                    states.conv.as_arg(),
                    self.scratch.causal_conv_indices.as_arg(),
                    self.scratch.conv_accepted.as_arg(),
                    self.scratch.query_starts.as_arg(),
                    states.conv_snapshots.as_arg(),
                    conv_out_arg,
                    self.scratch.prepared_q.as_arg(),
                    self.scratch.prepared_k.as_arg(),
                    self.scratch.v.as_arg(),
                    self.tensor(&name("A_log"))?.as_arg(),
                    self.scratch.ba.as_arg(),
                    self.tensor(&name("dt_bias"))?.as_arg(),
                    self.scratch.decay.as_arg(),
                    self.scratch.beta.as_arg(),
                    Q_SCALE.into(),
                    1.0_f32.into(),
                    20.0_f32.into(),
                    (batch as i32).into(),
                    ((self.slots.len() + 1) as i32).into(),
                    (QKVZ_WIDTH as i64).into(),
                    (CONV_DIM as i64).into(),
                    tree_scratch.conv_anc_arg()?,
                ];
                self.timed(
                    || gdn_cuda::CONV_PREPARE_BA_TREE_K8_KERNEL.to_owned(),
                    || {
                        gdn_cuda.launch_conv_prepare_ba_tree_k8(
                            &self.stream,
                            batch,
                            &conv_ba_tree_args,
                        )
                    },
                )?;
                if self.gdn_delta_replay
                    && let Some(dr_pool) = &states.delta_replay
                    && let Some(dr_scratch) = &self.gdn_delta_replay_scratch
                {
                    let tree_dr_args = [
                        self.scratch.decay.as_arg(),
                        self.scratch.beta.as_arg(),
                        self.scratch.prepared_q.as_arg(),
                        self.scratch.prepared_k.as_arg(),
                        self.scratch.v.as_arg(),
                        self.scratch.core.as_arg(),
                        states.recurrent.as_arg(),
                        states.recurrent.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        (batch as i64).into(),
                        (tokens as i64).into(),
                        dr_pool.delta_decay.as_arg(),
                        dr_pool.delta_k.as_arg(),
                        dr_pool.delta_dv.as_arg(),
                        dr_scratch.dev_slot_ids.as_arg(),
                        dr_scratch.dev_base_rows.as_arg(),
                        dr_scratch.dev_dst_rows.as_arg(),
                        dr_scratch.dev_meta_packed.as_arg(),
                        tree_scratch.parent_arg()?,
                    ];
                    self.timed(
                        || gdn_cuda::DELTA_REPLAY_TREE_K8_KERNEL.to_owned(),
                        || gdn_cuda.launch_delta_replay_tree_k8(&self.stream, batch, &tree_dr_args),
                    )?;
                } else {
                    let tree_rec_args = [
                        self.scratch.decay.as_arg(),
                        self.scratch.beta.as_arg(),
                        self.scratch.prepared_q.as_arg(),
                        self.scratch.prepared_k.as_arg(),
                        self.scratch.v.as_arg(),
                        self.scratch.core.as_arg(),
                        states.recurrent.as_arg(),
                        states.recurrent.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        self.scratch.recurrent_indices.as_arg(),
                        self.scratch.recurrent_accepted.as_arg(),
                        (batch as i64).into(),
                        (tokens as i64).into(),
                        tree_scratch.parent_arg()?,
                    ];
                    let config = gdn_cuda.recurrent_tree_k8_config(batch);
                    let function = gdn_cuda.recurrent_tree_k8_function();
                    self.timed(
                        || gdn_cuda::RECURRENT_TREE_K8_KERNEL.to_owned(),
                        || Ok(self.stream.launch(function, config, &tree_rec_args)?),
                    )?;
                }
            } else {
                if let Some(gdn_cuda) = self.gdn_cuda.as_ref().filter(|_| self.gdn_decode_fast) {
                    let conv_out_arg = if self.scratch.diagnostics {
                        self.scratch.conv_output.as_arg()
                    } else {
                        0_u64.into()
                    };
                    let conv_ba_args = [
                        self.scratch.qkvz.as_arg(),
                        self.tensor(&name("conv1d.weight"))?.as_arg(),
                        states.conv.as_arg(),
                        self.scratch.causal_conv_indices.as_arg(),
                        self.scratch.conv_accepted.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        states.conv_snapshots.as_arg(),
                        conv_out_arg,
                        self.scratch.prepared_q.as_arg(),
                        self.scratch.prepared_k.as_arg(),
                        self.scratch.v.as_arg(),
                        self.tensor(&name("A_log"))?.as_arg(),
                        self.scratch.ba.as_arg(),
                        self.tensor(&name("dt_bias"))?.as_arg(),
                        self.scratch.decay.as_arg(),
                        self.scratch.beta.as_arg(),
                        Q_SCALE.into(),
                        1.0_f32.into(),
                        20.0_f32.into(),
                        (batch as i32).into(),
                        ((self.slots.len() + 1) as i32).into(),
                        (QKVZ_WIDTH as i64).into(),
                        (CONV_DIM as i64).into(),
                    ];
                    if self.decode_slot_stride > MAX_TOKENS {
                        self.timed(
                            || gdn_cuda::CONV_PREPARE_BA_K8_KERNEL.to_owned(),
                            || {
                                gdn_cuda.launch_conv_prepare_ba_k8(
                                    &self.stream,
                                    batch,
                                    &conv_ba_args,
                                )
                            },
                        )?;
                    } else {
                        self.timed(
                            || gdn_cuda::CONV_PREPARE_BA_KERNEL.to_owned(),
                            || gdn_cuda.launch_conv_prepare_ba(&self.stream, batch, &conv_ba_args),
                        )?;
                    }
                } else {
                    self.launch(
                        "gdn_conv_prepare",
                        tokens,
                        batch,
                        1,
                        &[
                            self.scratch.qkvz.as_arg(),
                            self.tensor(&name("conv1d.weight"))?.as_arg(),
                            states.conv.as_arg(),
                            self.scratch.causal_conv_indices.as_arg(),
                            self.scratch.conv_accepted.as_arg(),
                            self.scratch.query_starts.as_arg(),
                            states.conv_snapshots.as_arg(),
                            self.scratch.conv_output.as_arg(),
                            self.scratch.prepared_q.as_arg(),
                            self.scratch.prepared_k.as_arg(),
                            self.scratch.v.as_arg(),
                            self.tensor(&name("A_log"))?.as_arg(),
                            self.scratch.a.as_arg(),
                            self.scratch.b.as_arg(),
                            self.tensor(&name("dt_bias"))?.as_arg(),
                            self.scratch.decay.as_arg(),
                            self.scratch.beta.as_arg(),
                            Q_SCALE.into(),
                            1.0_f32.into(),
                            20.0_f32.into(),
                            (batch as i32).into(),
                            ((self.slots.len() + 1) as i32).into(),
                            (QKVZ_WIDTH as i64).into(),
                            (CONV_DIM as i64).into(),
                        ],
                    )?;
                }
                let prepared_args = [
                    self.scratch.decay.as_arg(),
                    self.scratch.beta.as_arg(),
                    self.scratch.prepared_q.as_arg(),
                    self.scratch.prepared_k.as_arg(),
                    self.scratch.v.as_arg(),
                    self.scratch.core.as_arg(),
                    states.recurrent.as_arg(),
                    states.recurrent.as_arg(),
                    self.scratch.query_starts.as_arg(),
                    self.scratch.recurrent_indices.as_arg(),
                    self.scratch.recurrent_accepted.as_arg(),
                    (batch as i64).into(),
                    (tokens as i64).into(),
                ];
                if let Some(gdn_cuda) = &self.gdn_cuda {
                    if self.gdn_delta_replay
                        && let Some(dr_pool) = &states.delta_replay
                        && let Some(dr_scratch) = &self.gdn_delta_replay_scratch
                    {
                        if self.gdn_fused_norm
                            && let Some(fn_scratch) = &self.gdn_fused_norm_scratch
                            && (tokens as usize) <= fn_scratch.max_tokens
                        {
                            let dr_fused_args = [
                                self.scratch.decay.as_arg(),
                                self.scratch.beta.as_arg(),
                                self.scratch.prepared_q.as_arg(),
                                self.scratch.prepared_k.as_arg(),
                                self.scratch.v.as_arg(),
                                self.scratch.core.as_arg(),
                                states.recurrent.as_arg(),
                                states.recurrent.as_arg(),
                                self.scratch.query_starts.as_arg(),
                                (batch as i64).into(),
                                (tokens as i64).into(),
                                dr_pool.delta_decay.as_arg(),
                                dr_pool.delta_k.as_arg(),
                                dr_pool.delta_dv.as_arg(),
                                dr_scratch.dev_slot_ids.as_arg(),
                                dr_scratch.dev_base_rows.as_arg(),
                                dr_scratch.dev_dst_rows.as_arg(),
                                dr_scratch.dev_meta_packed.as_arg(),
                                self.scratch.qkvz.as_arg_at(CONV_DIM)?,
                                self.tensor(&name("norm.weight"))?.as_arg(),
                                self.scratch.gated.as_arg(),
                                fn_scratch.cta_sq.as_arg(),
                                fn_scratch.cta_done.as_arg(),
                                RMS_EPS.into(),
                                (QKVZ_WIDTH as i32).into(),
                            ];
                            self.timed(
                                || gdn_cuda::DELTA_REPLAY_K8_FUSED_NORM_KERNEL.to_owned(),
                                || {
                                    gdn_cuda.launch_delta_replay_k8_fused_norm(
                                        &self.stream,
                                        batch,
                                        &dr_fused_args,
                                    )
                                },
                            )?;
                            fused_norm_ran = true;
                        } else {
                            let dr_args = [
                                self.scratch.decay.as_arg(),
                                self.scratch.beta.as_arg(),
                                self.scratch.prepared_q.as_arg(),
                                self.scratch.prepared_k.as_arg(),
                                self.scratch.v.as_arg(),
                                self.scratch.core.as_arg(),
                                states.recurrent.as_arg(),
                                states.recurrent.as_arg(),
                                self.scratch.query_starts.as_arg(),
                                (batch as i64).into(),
                                (tokens as i64).into(),
                                dr_pool.delta_decay.as_arg(),
                                dr_pool.delta_k.as_arg(),
                                dr_pool.delta_dv.as_arg(),
                                dr_scratch.dev_slot_ids.as_arg(),
                                dr_scratch.dev_base_rows.as_arg(),
                                dr_scratch.dev_dst_rows.as_arg(),
                                dr_scratch.dev_meta_packed.as_arg(),
                            ];
                            self.timed(
                                || gdn_cuda::DELTA_REPLAY_K8_KERNEL.to_owned(),
                                || gdn_cuda.launch_delta_replay_k8(&self.stream, batch, &dr_args),
                            )?;
                        }
                    } else if self.gdn_fused_norm
                        && gdn_cuda.has_recurrent_k8_fused_norm()
                        && let Some(fn_scratch) = &self.gdn_fused_norm_scratch
                        && (tokens as usize) <= fn_scratch.max_tokens
                    {
                        let fused_args = [
                            self.scratch.decay.as_arg(),
                            self.scratch.beta.as_arg(),
                            self.scratch.prepared_q.as_arg(),
                            self.scratch.prepared_k.as_arg(),
                            self.scratch.v.as_arg(),
                            self.scratch.core.as_arg(),
                            states.recurrent.as_arg(),
                            states.recurrent.as_arg(),
                            self.scratch.query_starts.as_arg(),
                            self.scratch.recurrent_indices.as_arg(),
                            self.scratch.recurrent_accepted.as_arg(),
                            (batch as i64).into(),
                            (tokens as i64).into(),
                            self.scratch.qkvz.as_arg_at(CONV_DIM)?,
                            self.tensor(&name("norm.weight"))?.as_arg(),
                            self.scratch.gated.as_arg(),
                            fn_scratch.cta_sq.as_arg(),
                            fn_scratch.cta_done.as_arg(),
                            RMS_EPS.into(),
                            (QKVZ_WIDTH as i32).into(),
                            (self.decode_slot_stride as i32).into(),
                        ];
                        self.timed(
                            || gdn_cuda::RECURRENT_K8_FUSED_NORM_KERNEL.to_owned(),
                            || {
                                gdn_cuda.launch_recurrent_k8_fused_norm(
                                    &self.stream,
                                    batch,
                                    &fused_args,
                                )
                            },
                        )?;
                        fused_norm_ran = true;
                    } else {
                        let (name, config, function) = if self.decode_slot_stride > MAX_TOKENS {
                            (
                                gdn_cuda::RECURRENT_K8_KERNEL,
                                gdn_cuda.recurrent_k8_config(batch),
                                gdn_cuda.recurrent_k8_function(),
                            )
                        } else {
                            (
                                gdn_cuda::RECURRENT_KERNEL,
                                gdn_cuda.recurrent_config(batch),
                                gdn_cuda.recurrent_function(),
                            )
                        };
                        self.timed(
                            || name.to_owned(),
                            || Ok(self.stream.launch(function, config, &prepared_args)?),
                        )?;
                    }
                } else {
                    let recurrent = &self.kernels["gdn_recurrent_prepared"];
                    let recurrent = if self.gdn_kernels == GdnKernels::FusedBatch {
                        recurrent
                            .variants
                            .iter()
                            .find(|build| build.name == "batch")
                            .expect("validated batch build")
                    } else {
                        recurrent
                    };
                    self.launch_spec(
                        "gdn_recurrent_prepared",
                        recurrent,
                        tokens,
                        batch,
                        1,
                        &prepared_args,
                    )?;
                }
            }
        } else {
            let prefill = self.step_kind.get().is_prefill();
            if !prefill {
                let history_kernel = if self.decode_slot_stride > MAX_TOKENS {
                    "gdn_conv_history_k8"
                } else {
                    "gdn_conv_history"
                };
                self.launch(
                    history_kernel,
                    tokens,
                    batch,
                    1,
                    &[
                        self.scratch.qkvz.as_arg(),
                        states.conv.as_arg(),
                        self.scratch.conv_indices.as_arg(),
                        self.scratch.token_request.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        states.conv_snapshots.as_arg(),
                    ],
                )?;
            }
            let chunk_prefill = prefill
                && matches!(
                    self.gdn_kernels,
                    GdnKernels::ChunkPrefill | GdnKernels::CudaHybrid
                );
            let cuda_prefill = prefill
                && matches!(
                    self.gdn_kernels,
                    GdnKernels::CudaWarp | GdnKernels::CudaChunk
                );
            let use_gdn_chunk_v4 = use_gdn_prefill_conv_fused
                && self.gdn_prefill_chunk_v4
                && self.gdn_kernels == GdnKernels::CudaChunk
                && tokens >= gdn_chunk_cuda::GDN_CHUNK_SIZE
                && self
                    .gdn_chunk_cuda
                    .as_ref()
                    .is_some_and(gdn_chunk_cuda::GdnChunkCudaBackend::has_v4);
            if use_gdn_prefill_conv_fused {
                let chunk_cuda = self
                    .gdn_chunk_cuda
                    .as_ref()
                    .expect("validated gdn_chunk_cuda backend");
                let conv_out_arg = if self.scratch.diagnostics {
                    self.scratch.conv_output.as_arg()
                } else {
                    0_u64.into()
                };
                let fused_conv_args = [
                    self.scratch.qkvz.as_arg(),
                    self.tensor(&name("conv1d.weight"))?.as_arg(),
                    states.conv.as_arg(),
                    self.scratch.causal_conv_indices.as_arg(),
                    self.scratch.conv_accepted.as_arg(),
                    self.scratch.query_starts.as_arg(),
                    conv_out_arg,
                    self.scratch.prepared_q.as_arg(),
                    self.scratch.prepared_k.as_arg(),
                    self.scratch.v.as_arg(),
                    self.tensor(&name("A_log"))?.as_arg(),
                    self.scratch.ba.as_arg(),
                    self.tensor(&name("dt_bias"))?.as_arg(),
                    self.scratch.decay.as_arg(),
                    self.scratch.beta.as_arg(),
                    Q_SCALE.into(),
                    1.0_f32.into(),
                    20.0_f32.into(),
                    (batch as i32).into(),
                    ((self.slots.len() + 1) as i32).into(),
                    (QKVZ_WIDTH as i64).into(),
                    (CONV_DIM as i64).into(),
                ];
                if use_gdn_chunk_v4 {
                    self.timed(
                        || gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V4_KERNEL.to_owned(),
                        || {
                            chunk_cuda.launch_conv_prepare_ba_prefill_v4(
                                &self.stream,
                                batch,
                                tokens,
                                &fused_conv_args,
                            )
                        },
                    )?;
                } else {
                    self.timed(
                        || gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_KERNEL.to_owned(),
                        || {
                            chunk_cuda.launch_conv_prepare_ba_prefill(
                                &self.stream,
                                batch,
                                tokens,
                                &fused_conv_args,
                            )
                        },
                    )?;
                }
            } else {
                let conv_args = [
                    self.scratch.qkvz.as_arg(),
                    self.tensor(&name("conv1d.weight"))?.as_arg(),
                    self.tensor(&name("conv1d.weight"))?.as_arg(),
                    states.conv.as_arg(),
                    self.scratch.causal_conv_indices.as_arg(),
                    self.scratch.conv_accepted.as_arg(),
                    self.scratch.query_starts.as_arg(),
                    self.scratch.token_request.as_arg(),
                    self.scratch.token_request.as_arg(),
                    self.scratch.conv_output.as_arg(),
                    (batch as i32).into(),
                    ((self.slots.len() + 1) as i32).into(),
                    (QKVZ_WIDTH as i64).into(),
                    (CONV_DIM as i64).into(),
                ];
                if chunk_prefill || cuda_prefill {
                    // Token-parallel conv (same ABI) + final-window
                    // gather; the sequential conv's in-kernel state store
                    // would race the early tokens' state reads here.
                    self.launch("gdn_conv_prefill", tokens, batch, 1, &conv_args)?;
                    self.launch(
                        "gdn_conv_final_state",
                        tokens,
                        batch,
                        1,
                        &[
                            self.scratch.qkvz.as_arg(),
                            states.conv.as_arg(),
                            self.scratch.causal_conv_indices.as_arg(),
                            self.scratch.conv_accepted.as_arg(),
                            self.scratch.query_starts.as_arg(),
                            (QKVZ_WIDTH as i64).into(),
                        ],
                    )?;
                } else {
                    let conv_build = if prefill {
                        self.prefill_spec("causal_conv1d_update")?
                    } else {
                        &self.kernels["causal_conv1d_update"]
                    };
                    self.launch_spec(
                        "causal_conv1d_update",
                        conv_build,
                        tokens,
                        batch,
                        1,
                        &conv_args,
                    )?;
                }
            }
            if cuda_prefill {
                let gdn_cuda = self.gdn_cuda.as_ref().expect("validated gdn_cuda backend");
                if !use_gdn_prefill_conv_fused {
                    let prepare_args = [
                        self.scratch.conv_output.as_arg(),
                        self.scratch.a.as_arg(),
                        self.scratch.b.as_arg(),
                        self.tensor(&name("A_log"))?.as_arg(),
                        self.tensor(&name("dt_bias"))?.as_arg(),
                        self.scratch.prepared_q.as_arg(),
                        self.scratch.prepared_k.as_arg(),
                        self.scratch.v.as_arg(),
                        self.scratch.decay.as_arg(),
                        self.scratch.beta.as_arg(),
                        Q_SCALE.into(),
                        1.0_f32.into(),
                        20.0_f32.into(),
                    ];
                    let prep_config = gdn_cuda.prefill_prepare_config(tokens);
                    let prep_fn = gdn_cuda.prefill_prepare_function();
                    self.timed(
                        || gdn_cuda::PREFILL_PREPARE_KERNEL.to_owned(),
                        || Ok(self.stream.launch(prep_fn, prep_config, &prepare_args)?),
                    )?;
                }
                if self.gdn_kernels == GdnKernels::CudaChunk
                    && tokens >= gdn_chunk_cuda::GDN_CHUNK_SIZE
                {
                    let chunk_cuda = self
                        .gdn_chunk_cuda
                        .as_ref()
                        .expect("validated gdn_chunk_cuda backend");
                    let w_buf = self
                        .scratch
                        .gdn_chunk_w
                        .as_ref()
                        .expect("gdn_chunk_w allocated");
                    let u_buf = self
                        .scratch
                        .gdn_chunk_u
                        .as_ref()
                        .expect("gdn_chunk_u allocated");
                    let g_cum_buf = self
                        .scratch
                        .gdn_chunk_g_cum
                        .as_ref()
                        .expect("gdn_chunk_g_cum allocated");
                    self.timed(
                        || gdn_chunk_cuda::WY_PREP_KERNEL.to_owned(),
                        || {
                            chunk_cuda.launch_wy_prep(
                                &self.stream,
                                self.scratch.decay.as_arg(),
                                self.scratch.beta.as_arg(),
                                self.scratch.prepared_k.as_arg(),
                                self.scratch.v.as_arg(),
                                w_buf.as_arg(),
                                u_buf.as_arg(),
                                g_cum_buf.as_arg(),
                                self.scratch.query_starts.as_arg(),
                                self.scratch.recurrent_indices.as_arg(),
                                self.scratch.recurrent_accepted.as_arg(),
                                batch,
                                tokens,
                            )
                        },
                    )?;
                    if use_gdn_chunk_v4 {
                        self.timed(
                            || gdn_chunk_cuda::STATE_SCAN_V4_KERNEL.to_owned(),
                            || {
                                chunk_cuda.launch_state_scan_v4(
                                    &self.stream,
                                    self.scratch.prepared_q.as_arg(),
                                    self.scratch.prepared_k.as_arg(),
                                    w_buf.as_arg(),
                                    u_buf.as_arg(),
                                    g_cum_buf.as_arg(),
                                    self.scratch.core.as_arg(),
                                    states.recurrent.as_arg(),
                                    states.recurrent.as_arg(),
                                    self.scratch.query_starts.as_arg(),
                                    self.scratch.recurrent_indices.as_arg(),
                                    self.scratch.recurrent_accepted.as_arg(),
                                    batch,
                                    tokens,
                                )
                            },
                        )?;
                    } else {
                        self.timed(
                            || gdn_chunk_cuda::STATE_SCAN_KERNEL.to_owned(),
                            || {
                                chunk_cuda.launch_state_scan(
                                    &self.stream,
                                    self.scratch.prepared_q.as_arg(),
                                    self.scratch.prepared_k.as_arg(),
                                    w_buf.as_arg(),
                                    u_buf.as_arg(),
                                    g_cum_buf.as_arg(),
                                    self.scratch.core.as_arg(),
                                    states.recurrent.as_arg(),
                                    states.recurrent.as_arg(),
                                    self.scratch.query_starts.as_arg(),
                                    self.scratch.recurrent_indices.as_arg(),
                                    self.scratch.recurrent_accepted.as_arg(),
                                    batch,
                                    tokens,
                                )
                            },
                        )?;
                    }
                } else {
                    let prefill_args = [
                        self.scratch.decay.as_arg(),
                        self.scratch.beta.as_arg(),
                        self.scratch.prepared_q.as_arg(),
                        self.scratch.prepared_k.as_arg(),
                        self.scratch.v.as_arg(),
                        self.scratch.core.as_arg(),
                        states.recurrent.as_arg(),
                        states.recurrent.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        self.scratch.recurrent_indices.as_arg(),
                        self.scratch.recurrent_accepted.as_arg(),
                        (batch as i64).into(),
                        (tokens as i64).into(),
                    ];
                    let rec_config = gdn_cuda.prefill_config(batch);
                    let rec_fn = gdn_cuda.prefill_function();
                    self.timed(
                        || gdn_cuda::PREFILL_KERNEL.to_owned(),
                        || Ok(self.stream.launch(rec_fn, rec_config, &prefill_args)?),
                    )?;
                }
            } else {
                self.launch(
                    "gdn_unpack_qkv",
                    tokens,
                    batch,
                    1,
                    &[
                        self.scratch.conv_output.as_arg(),
                        self.scratch.q.as_arg(),
                        self.scratch.k.as_arg(),
                        self.scratch.v.as_arg(),
                    ],
                )?;
                let recurrent_args = [
                    self.tensor(&name("A_log"))?.as_arg(),
                    self.scratch.a.as_arg(),
                    self.scratch.b.as_arg(),
                    self.tensor(&name("dt_bias"))?.as_arg(),
                    1.0_f32.into(),
                    20.0_f32.into(),
                    self.scratch.q.as_arg(),
                    self.scratch.k.as_arg(),
                    self.scratch.v.as_arg(),
                    self.scratch.core.as_arg(),
                    states.recurrent.as_arg(),
                    states.recurrent.as_arg(),
                    self.scratch.query_starts.as_arg(),
                    self.scratch.recurrent_indices.as_arg(),
                    self.scratch.recurrent_accepted.as_arg(),
                    Q_SCALE.into(),
                    (batch as i64).into(),
                    (tokens as i64).into(),
                ];
                if chunk_prefill {
                    self.launch("gdn_chunk_prefill", tokens, batch, 1, &recurrent_args)?;
                } else {
                    let recurrent_build = if prefill {
                        self.prefill_spec("fused_sigmoid_gating_delta_rule_update")?
                    } else {
                        &self.kernels["fused_sigmoid_gating_delta_rule_update"]
                    };
                    self.launch_spec(
                        "fused_sigmoid_gating_delta_rule_update",
                        recurrent_build,
                        tokens,
                        batch,
                        1,
                        &recurrent_args,
                    )?;
                }
            }
        }
        if !fused_norm_ran {
            let use_cuda_norm = self.gdn_decode_fast || (is_prefill && self.gdn_prefill_norm_cuda);
            if let Some(gdn_cuda) = self
                .gdn_cuda
                .as_ref()
                .filter(|g| use_cuda_norm && g.has_gated_rms_norm())
            {
                let norm_args = [
                    self.scratch.core.as_arg(),
                    self.scratch.qkvz.as_arg_at(CONV_DIM)?,
                    self.tensor(&name("norm.weight"))?.as_arg(),
                    self.scratch.gated.as_arg(),
                    RMS_EPS.into(),
                    (tokens as i32).into(),
                    (QKVZ_WIDTH as i32).into(),
                ];
                if tokens >= 32 && gdn_cuda.has_gated_rms_norm_v2() {
                    self.timed(
                        || gdn_cuda::GATED_RMS_NORM_V2_KERNEL.to_owned(),
                        || gdn_cuda.launch_gated_rms_norm_v2(&self.stream, tokens, &norm_args),
                    )?;
                } else {
                    self.timed(
                        || gdn_cuda::GATED_RMS_NORM_KERNEL.to_owned(),
                        || gdn_cuda.launch_gated_rms_norm(&self.stream, tokens, &norm_args),
                    )?;
                }
            } else {
                self.launch(
                    "gdn_gated_rms_norm",
                    tokens,
                    batch,
                    1,
                    &[
                        self.scratch.core.as_arg(),
                        self.scratch.qkvz.as_arg_at(CONV_DIM)?,
                        self.tensor(&name("norm.weight"))?.as_arg(),
                        self.scratch.gated.as_arg(),
                        RMS_EPS.into(),
                    ],
                )?;
            }
        }
        self.set_timing_section(perf::TimingSection::GdnProjection);
        self.gemm(
            &self.scratch.gated,
            &name("out_proj.weight"),
            &self.scratch.gdn_output,
            tokens,
            2560,
            6144,
        )?;
        Ok(())
    }

    /// The QSA attention section (docs/kernels-qsa.md): `attn_input` in, o_proj output in
    /// `gdn_output` (the token-mixer output buffer every layer kind shares).
    #[cfg(test)]
    fn launch_qsa(
        &self,
        position: usize,
        layer: u32,
        staged: StagedStep,
        batch: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_qsa_with_cache_only(position, layer, staged, batch, false)
    }

    fn launch_qsa_with_cache_only(
        &self,
        position: usize,
        layer: u32,
        staged: StagedStep,
        batch: u32,
        cache_only: bool,
    ) -> Result<(), ExecutorError> {
        let tokens = staged.tokens;
        self.set_timing_section(perf::TimingSection::QsaAttention);
        let scratch = self.qsa.as_ref().expect("QSA scratch");
        let step = QsaStep {
            tokens,
            requests: batch,
            max_position: scratch.max_position,
            max_context: scratch.max_context as u32,
            splits: qsa::default_splits(tokens, scratch.max_position),
            prefill: self.step_kind.get().is_prefill(),
            cuda_graph: self.cuda_graph,
        };
        let selector = if self.qsa_cuda.is_some() {
            qsa::Selector::Single
        } else {
            scratch.selector(self.step_kind.get())
        };
        let mut ops = qsa::attention_ops_with_bucketing(
            &step,
            self.qsa_decode_fast || self.qsa_scores_cuda_decode,
            self.qsa_coarse_graph_buckets,
            self.max_flat_rows,
        )?
        .into_iter()
        .peekable();
        while let Some(op) = ops.next() {
            let qsa::Op::Launch {
                kernel,
                m,
                b,
                n,
                args,
            } = op
            else {
                unreachable!("the attention section has no copies");
            };
            let tree_mode = staged.tree_mode && !step.prefill;
            if tree_mode
                && let (Some(qsa_cuda), Some(tree_scratch)) =
                    (self.qsa_cuda.as_ref(), self.tree_scratch.as_ref())
            {
                let caches = self.states[position].qsa().expect("a QSA layer");
                let page_stride = (scratch.max_context / PAGE) as i32;
                let scores_stride = (scratch.max_context / COMPRESS_RATIO) as i32;
                if kernel == "qsa_qk_norm_rope_cache" {
                    let q_norm = self.tensor(&format!("layers.{layer}.self_attn.q_norm.weight"))?;
                    let k_norm = self.tensor(&format!("layers.{layer}.self_attn.k_norm.weight"))?;
                    let tree_args = [
                        scratch.qkv.as_arg(),
                        q_norm.as_arg(),
                        k_norm.as_arg(),
                        scratch.cos_sin.as_arg(),
                        scratch.positions.as_arg(),
                        tree_scratch.cache_pos_arg()?,
                        self.scratch.token_request.as_arg(),
                        scratch.page_table.as_arg(),
                        page_stride.into(),
                        scratch.query.as_arg(),
                        caches.key.as_arg(),
                        caches.value.as_arg(),
                        RMS_EPS.into(),
                    ];
                    self.timed(
                        || qsa_cuda::TREE_QK_NORM_ROPE_CACHE_KERNEL.to_owned(),
                        || qsa_cuda.launch_tree_qk_norm_rope_cache(&self.stream, m, &tree_args),
                    )?;
                    continue;
                }
                if kernel == "qsa_index_prep" {
                    let q_norm = self.tensor(&format!(
                        "layers.{layer}.self_attn.indexer.q_layernorm.weight"
                    ))?;
                    let k_norm = self.tensor(&format!(
                        "layers.{layer}.self_attn.indexer.k_layernorm.weight"
                    ))?;
                    let ring_snapshots = caches
                        .ring_snapshots
                        .as_ref()
                        .expect("tree mode allocates ring_snapshots");
                    let tree_compressed = caches
                        .tree_compressed
                        .as_ref()
                        .expect("tree mode allocates tree_compressed");
                    let tree_args = [
                        scratch.qkv.as_arg(),
                        q_norm.as_arg(),
                        k_norm.as_arg(),
                        scratch.cos_sin.as_arg(),
                        scratch.positions.as_arg(),
                        self.scratch.token_request.as_arg(),
                        self.scratch.query_starts.as_arg(),
                        scratch.request_slot.as_arg(),
                        tree_scratch.conv_anc_arg()?,
                        scratch.index_query.as_arg(),
                        caches.ring.as_arg(),
                        ring_snapshots.as_arg(),
                        tree_compressed.as_arg(),
                        RMS_EPS.into(),
                        (self.decode_slot_stride as i32).into(),
                    ];
                    self.timed(
                        || qsa_cuda::TREE_INDEX_PREP_KERNEL.to_owned(),
                        || qsa_cuda.launch_tree_index_prep(&self.stream, m, &tree_args),
                    )?;
                    continue;
                }
                if kernel == "qsa_index_scores" && !staged.qsa_reuse_selection {
                    if self.qsa_scores_cuda_decode
                        && let Some(scores_cuda) = &self.qsa_scores_cuda
                    {
                        let direct_pages = i32::from(staged.qsa_contiguous_pages);
                        let cuda_args = [
                            scratch.index_query.as_arg(),
                            caches.compressed.as_arg(),
                            scratch.page_table.as_arg(),
                            page_stride.into(),
                            tree_scratch.prefix_pos_arg()?,
                            self.scratch.token_request.as_arg(),
                            caches.scores.as_arg(),
                            scores_stride.into(),
                            (m as i32).into(),
                            direct_pages.into(),
                        ];
                        let kernel_name = scores_cuda.decode_kernel_name(m);
                        self.timed(
                            || kernel_name.to_owned(),
                            || scores_cuda.launch_scores_decode(&self.stream, m, n, &cuda_args),
                        )?;
                    } else {
                        let mut values = self.resolve_qsa_operands(position, layer, &args)?;
                        for (idx, operand) in args.iter().enumerate() {
                            if matches!(operand, qsa::Operand::Buffer(qsa::Buffer::Positions)) {
                                values[idx] = tree_scratch.prefix_pos_arg()?;
                            }
                        }
                        self.launch(kernel, m, b, n, &values)?;
                    }
                    let tree_compressed = caches
                        .tree_compressed
                        .as_ref()
                        .expect("tree mode allocates tree_compressed");
                    let block_score_args = [
                        scratch.index_query.as_arg(),
                        tree_compressed.as_arg(),
                        self.scratch.token_request.as_arg(),
                        scratch.request_slot.as_arg(),
                        tree_scratch.closed_nodes_arg()?,
                        tree_scratch.closed_blocks_arg()?,
                        caches.scores.as_arg(),
                        scores_stride.into(),
                        (self.decode_slot_stride as i32).into(),
                    ];
                    self.timed(
                        || qsa_cuda::TREE_BLOCK_SCORES_KERNEL.to_owned(),
                        || qsa_cuda.launch_tree_block_scores(&self.stream, m, &block_score_args),
                    )?;
                    continue;
                }
            }
            // Wave Q23b + D4 (`--qsa-prep-overlap`, extended under `--fast-commit`) +
            // Wave P3 (`--qsa-prep-overlap-prefill`): without per-kernel timing, overlap
            // `qsa_qk_norm_rope_cache` (writes Query/KeyCache/ValueCache) on `self.stream`
            // with `qsa_index_prep` (using `WRITE_RING = False` prefill spec during prefill
            // before `qsa_index_ring_write` runs after join, and `qsa_ring_snapshot_k8` on
            // decode when `qsa_extended_ring` is active) on `aux.stream`. All kernels write
            // pairwise disjoint buffers and read only read-only shared inputs.
            let qsa_prep_overlap_active = if step.prefill {
                self.qsa_prep_overlap_prefill
            } else {
                self.qsa_prep_overlap
            };
            if kernel == "qsa_qk_norm_rope_cache"
                && qsa_prep_overlap_active
                && (!staged.qsa_extended_ring || self.fast_commit)
                && !staged.qsa_skip_ring_write
                && !self.kernel_timing
                && !self.record_kernel_timing.get()
                && let Some(aux) = self.moe_aux.as_ref()
                && matches!(
                    ops.peek(),
                    Some(qsa::Op::Launch {
                        kernel: "qsa_index_prep",
                        ..
                    })
                )
            {
                let Some(qsa::Op::Launch {
                    kernel: prep_kernel,
                    m: prep_m,
                    b: prep_b,
                    n: prep_n,
                    args: prep_args,
                }) = ops.next()
                else {
                    unreachable!("peeked qsa_index_prep");
                };
                self.launch_qsa_prep_overlap_for(
                    position,
                    layer,
                    aux,
                    (kernel, m, b, n, &args),
                    (prep_kernel, prep_m, prep_b, prep_n, &prep_args),
                    staged.qsa_extended_ring,
                    step.prefill,
                )?;
                continue;
            }
            if !step.prefill
                && staged.qsa_reuse_selection
                && matches!(kernel, "qsa_index_scores" | "qsa_select")
            {
                continue;
            }
            if kernel == "qsa_select"
                && let Some(qsa_cuda) = &self.qsa_cuda
            {
                let caches = self.states[position].qsa().expect("a QSA layer");
                let visible_blocks = qsa::visible_blocks(step.max_position);
                if tree_mode
                    && self.mtp_tree_implicit_short_selection
                    && qsa_cuda.has_tree_short_selection()
                    && (visible_blocks as usize) <= BLOCK_TOPK
                    && let Some(tree_scratch) = self.tree_scratch.as_ref()
                {
                    let short_args = [
                        scratch.positions.as_arg(),
                        tree_scratch.path_slots_arg()?,
                        tree_scratch.base_len_arg()?,
                        caches.selection.as_arg(),
                    ];
                    self.timed(
                        || qsa_cuda::TREE_SHORT_SELECTION_KERNEL.to_owned(),
                        || qsa_cuda.launch_tree_short_selection(&self.stream, m, &short_args),
                    )?;
                    continue;
                }
                let score_stride = (scratch.max_context / COMPRESS_RATIO) as i32;
                let decode_scores_tokens = self.qsa_decode_scores_tokens(
                    visible_blocks,
                    step.max_context,
                    step.cuda_graph,
                );
                let split_select_active = if self.qsa_coarse_graph_buckets {
                    decode_scores_tokens > qsa_cuda::SPLIT_MIN_SCORES_TOKENS
                } else {
                    decode_scores_tokens >= qsa_cuda::SPLIT_MIN_SCORES_TOKENS
                };
                if !step.prefill
                    && self.qsa_cuda_select_split
                    && qsa_cuda.has_split()
                    && m <= qsa_cuda::MAX_SPLIT_ROWS as u32
                    && split_select_active
                {
                    let split_scratch = scratch
                        .select_split
                        .as_ref()
                        .expect("QsaCudaSplitScratch allocated when qsa_cuda_select_split is on");
                    let splits = qsa_cuda::split_count(m);
                    let hist_args = [
                        caches.scores.as_arg(),
                        score_stride.into(),
                        scratch.positions.as_arg(),
                        split_scratch.global_hist.as_arg(),
                    ];
                    let thresh_args = [
                        scratch.positions.as_arg(),
                        split_scratch.global_hist.as_arg(),
                        split_scratch.meta.as_arg(),
                    ];
                    let compact_args = [
                        caches.scores.as_arg(),
                        score_stride.into(),
                        scratch.positions.as_arg(),
                        split_scratch.meta.as_arg(),
                        split_scratch.cand_keys.as_arg(),
                        split_scratch.cand_idx.as_arg(),
                    ];
                    let finalize_args = [
                        caches.scores.as_arg(),
                        score_stride.into(),
                        scratch.positions.as_arg(),
                        split_scratch.meta.as_arg(),
                        split_scratch.cand_keys.as_arg(),
                        split_scratch.cand_idx.as_arg(),
                        caches.selection.as_arg(),
                    ];
                    self.timed(
                        || qsa_cuda::SELECT_SPLIT_HIST_KERNEL.to_owned(),
                        || qsa_cuda.launch_split_hist(&self.stream, m, splits, &hist_args),
                    )?;
                    self.timed(
                        || qsa_cuda::SELECT_SPLIT_THRESH_KERNEL.to_owned(),
                        || qsa_cuda.launch_split_thresh(&self.stream, m, &thresh_args),
                    )?;
                    self.timed(
                        || qsa_cuda::SELECT_SPLIT_COMPACT_KERNEL.to_owned(),
                        || qsa_cuda.launch_split_compact(&self.stream, m, splits, &compact_args),
                    )?;
                    self.timed(
                        || qsa_cuda::SELECT_SPLIT_FINALIZE_KERNEL.to_owned(),
                        || qsa_cuda.launch_split_finalize(&self.stream, m, &finalize_args),
                    )?;
                } else {
                    let cuda_args = [
                        caches.scores.as_arg(),
                        score_stride.into(),
                        scratch.positions.as_arg(),
                        caches.selection.as_arg(),
                    ];
                    self.timed(
                        || qsa_cuda::SELECT_KERNEL.to_owned(),
                        || {
                            self.stream
                                .launch(qsa_cuda.function(), qsa_cuda.config(m), &cuda_args)
                                .map_err(ExecutorError::from)
                        },
                    )?;
                }
                if tree_mode && let Some(tree_scratch) = self.tree_scratch.as_ref() {
                    let remap_args = [
                        caches.selection.as_arg(),
                        tree_scratch.path_slots_arg()?,
                        tree_scratch.base_len_arg()?,
                    ];
                    self.timed(
                        || qsa_cuda::TREE_REMAP_SELECTION_KERNEL.to_owned(),
                        || qsa_cuda.launch_tree_remap_selection(&self.stream, m, &remap_args),
                    )?;
                }
                continue;
            }
            if kernel == "qsa_select"
                && let qsa::Selector::Parallel { leaves } = selector
            {
                let caches = self.states[position].qsa().expect("a QSA layer");
                self.launch_parallel_qsa_selector(scratch, caches, &step, leaves)?;
                continue;
            }
            if (step.prefill || self.qsa_scores_cuda_decode)
                && kernel == "qsa_index_scores"
                && let Some(scores_cuda) = &self.qsa_scores_cuda
            {
                let caches = self.states[position].qsa().expect("a QSA layer");
                let page_stride = (scratch.max_context / PAGE) as i32;
                let scores_stride = (scratch.max_context / COMPRESS_RATIO) as i32;
                let direct_pages = i32::from(staged.qsa_contiguous_pages);
                let cuda_args = [
                    scratch.index_query.as_arg(),
                    caches.compressed.as_arg(),
                    scratch.page_table.as_arg(),
                    page_stride.into(),
                    scratch.positions.as_arg(),
                    self.scratch.token_request.as_arg(),
                    caches.scores.as_arg(),
                    scores_stride.into(),
                    (m as i32).into(),
                    direct_pages.into(),
                ];
                if step.prefill {
                    let max_visible = qsa::visible_blocks(step.max_position);
                    let kernel_name =
                        scores_cuda.prefill_kernel_name(m, self.qsa_scores_prefill_m32);
                    self.timed(
                        || kernel_name.to_owned(),
                        || {
                            scores_cuda.launch_scores_prefill(
                                &self.stream,
                                m,
                                max_visible,
                                self.qsa_scores_prefill_m32,
                                &cuda_args,
                            )
                        },
                    )?;
                } else {
                    let kernel_name = scores_cuda.decode_kernel_name(m);
                    self.timed(
                        || kernel_name.to_owned(),
                        || scores_cuda.launch_scores_decode(&self.stream, m, n, &cuda_args),
                    )?;
                }
                continue;
            }
            let use_decode_cuda = !step.prefill && self.use_qsa_decode_cuda(step.max_position);
            let use_cuda_attn = (step.prefill && self.qsa_prefill_fast) || use_decode_cuda;
            if use_cuda_attn && let Some(prefill_cuda) = &self.qsa_prefill_cuda {
                if matches!(kernel, "qsa_attention" | "qsa_attention_split") {
                    let caches = self.states[position].qsa().expect("a QSA layer");
                    let splits = if step.prefill {
                        let cap = (scratch.partial_slots / (m.max(1) as usize))
                            .clamp(1, qsa::MAX_SPLITS as usize)
                            as u32;
                        prefill_cuda.prefill_splits(m, step.max_position).min(cap)
                    } else {
                        self.decode_cuda_splits(prefill_cuda, m, scratch.partial_slots)
                    };
                    let page_stride = (scratch.max_context / PAGE) as i32;
                    let scale = (qsa::HEAD_DIM as f32).sqrt().recip();
                    let direct_pages = i32::from(staged.qsa_contiguous_pages);
                    let cuda_args = [
                        scratch.query.as_arg(),
                        scratch.qkv.as_arg(),
                        caches.key.as_arg(),
                        caches.value.as_arg(),
                        caches.selection.as_arg(),
                        scratch.page_table.as_arg(),
                        page_stride.into(),
                        self.scratch.token_request.as_arg(),
                        caches.gated.as_arg(),
                        scratch.partial_out.as_arg(),
                        scratch.partial_lse.as_arg(),
                        (splits as i32).into(),
                        scale.into(),
                        direct_pages.into(),
                    ];
                    if splits == 1 {
                        self.timed(
                            || qsa_prefill_cuda::DIRECT_KERNEL.to_owned(),
                            || prefill_cuda.launch_direct(&self.stream, m, &cuda_args),
                        )?;
                    } else {
                        self.timed(
                            || qsa_prefill_cuda::SPLIT_KERNEL.to_owned(),
                            || prefill_cuda.launch_split(&self.stream, m, splits, &cuda_args),
                        )?;
                        if self.qsa_merge_one_head_cta
                            && m <= 8
                            && prefill_cuda.has_merge_one_head()
                        {
                            self.timed(
                                || qsa_prefill_cuda::MERGE_ONE_HEAD_KERNEL.to_owned(),
                                || {
                                    prefill_cuda.launch_merge_one_head(
                                        &self.stream,
                                        m,
                                        &scratch.partial_out,
                                        &scratch.partial_lse,
                                        &scratch.qkv,
                                        &caches.gated,
                                        splits,
                                    )
                                },
                            )?;
                        } else {
                            self.timed(
                                || qsa_prefill_cuda::MERGE_KERNEL.to_owned(),
                                || {
                                    prefill_cuda.launch_merge(
                                        &self.stream,
                                        m,
                                        &scratch.partial_out,
                                        &scratch.partial_lse,
                                        &scratch.qkv,
                                        &caches.gated,
                                        splits,
                                    )
                                },
                            )?;
                        }
                    }
                    continue;
                }
                if kernel == "qsa_attention_merge" {
                    continue;
                }
            }
            if kernel == "bf16_gemm" {
                let [
                    qsa::Operand::Buffer(input),
                    qsa::Operand::Weight(weight),
                    qsa::Operand::Buffer(output),
                    qsa::Operand::I32(_),
                    qsa::Operand::I32(n),
                    qsa::Operand::I32(k),
                ] = args.as_slice()
                else {
                    unreachable!("bf16_gemm operands");
                };
                let (QsaOperand::Bf16(input), QsaOperand::Bf16(output)) = (
                    self.qsa_operand(position, *input)?,
                    self.qsa_operand(position, *output)?,
                ) else {
                    unreachable!("BF16 GEMM buffers");
                };
                self.gemm(
                    input,
                    &format!("layers.{layer}.{weight}"),
                    output,
                    m,
                    *n as u32,
                    *k as u32,
                )?;
                continue;
            }
            let values = self.resolve_qsa_operands(position, layer, &args)?;
            let trial = match kernel {
                "qsa_index_scores"
                    if step.prefill && m >= qsa::FULL80_ROWS && m.is_multiple_of(4) && b == 1 =>
                {
                    Some((qsa::FULL80_SCORES, &scratch.report_full80_score))
                }
                "qsa_index_scores"
                    if self.qsa_decode_fast
                        && !step.prefill
                        && staged.qsa_contiguous_pages
                        && staged.qsa_uniform_five =>
                {
                    Some((qsa::DECODE_FAST_SCORES5, &scratch.report_full80_score))
                }
                "qsa_index_scores" if self.qsa_decode_fast && staged.qsa_contiguous_pages => {
                    Some((qsa::DECODE_FAST_SCORES, &scratch.report_full80_score))
                }
                // The planner emits qsa_attention only for the direct, one-split layout.
                "qsa_attention"
                    if staged.qsa_contiguous_full80
                        || (self.qsa_decode_fast && staged.qsa_contiguous_pages) =>
                {
                    Some((qsa::FULL80_ATTENTION, &scratch.report_full80_attention))
                }
                "qsa_attention_split" if self.qsa_decode_fast && staged.qsa_contiguous_pages => {
                    Some((
                        qsa::DECODE_FAST_ATTENTION_SPLIT,
                        &scratch.report_full80_attention,
                    ))
                }
                _ => None,
            };
            if let Some((name, report)) = trial
                && let Some(build) = self.kernels.get(name)
            {
                self.launch_spec(name, build, m, b, n, &values)?;
                if report.replace(false) {
                    let role = if self.mtp_head { "drafter" } else { "target" };
                    eprintln!(
                        "qsa-full80: {role} device={} layer={layer} enqueued kernel={name} cubin={} rows={m} requests={b} visible_blocks={}",
                        self.context.device_info().ordinal,
                        build.cubin,
                        qsa::visible_blocks(step.max_position),
                    );
                }
            } else if kernel == "qsa_index_prep"
                && (step.prefill || staged.qsa_extended_ring || staged.qsa_skip_ring_write)
            {
                self.launch_spec(kernel, self.prefill_spec(kernel)?, m, b, n, &values)?;
                if !step.prefill && staged.qsa_extended_ring && !staged.qsa_skip_ring_write {
                    let caches = self.states[position].qsa().expect("a QSA layer");
                    let ring_snapshots = caches
                        .ring_snapshots
                        .as_ref()
                        .expect("k8 QSA ring snapshots allocated");
                    self.launch(
                        "qsa_ring_snapshot_k8",
                        m,
                        b,
                        1,
                        &[
                            scratch.qkv.as_arg(),
                            self.scratch.token_request.as_arg(),
                            self.scratch.query_starts.as_arg(),
                            scratch.request_slot.as_arg(),
                            ring_snapshots.as_arg(),
                        ],
                    )?;
                }
            } else {
                self.launch(kernel, m, b, n, &values)?;
            }
            if cache_only && kernel == "qsa_index_ring_write" {
                break;
            }
        }
        if let qsa::Selector::Parallel { leaves } = selector
            && scratch.report_parallel.replace(false)
        {
            let role = if self.mtp_head { "drafter" } else { "target" };
            eprintln!(
                "qsa-parallel: {role} layer {layer} dispatched rows={tokens}, visible_blocks={}, leaves={leaves}, selector_launches_per_layer={}",
                qsa::visible_blocks(scratch.max_position),
                leaves.ilog2() + 1,
            );
        }
        Ok(())
    }

    fn launch_parallel_qsa_selector(
        &self,
        scratch: &QsaScratch<'ctx>,
        caches: &QsaCaches<'ctx>,
        step: &QsaStep,
        leaves: u32,
    ) -> Result<(), ExecutorError> {
        let (m, b) = (step.tokens, step.requests);
        let score_stride = (scratch.max_context / COMPRESS_RATIO) as i32;
        let strides = qsa::parallel_strides(leaves).map(|stride| stride as i32);
        let runs = &scratch.select_runs;
        self.launch(
            qsa::SELECT_TILES,
            m,
            b,
            leaves,
            &[
                caches.scores.as_arg(),
                score_stride.into(),
                scratch.positions.as_arg(),
                runs[0].as_arg(),
                strides[0].into(),
            ],
        )?;
        let mut source = 0;
        let mut span = qsa::SELECT_TILE as i32;
        let mut tiles = leaves;
        while tiles > 2 {
            let target = 1 - source;
            tiles /= 2;
            self.launch(
                qsa::SELECT_JOIN,
                m,
                b,
                tiles,
                &[
                    scratch.positions.as_arg(),
                    runs[source].as_arg(),
                    strides[source].into(),
                    runs[target].as_arg(),
                    strides[target].into(),
                    span.into(),
                ],
            )?;
            source = target;
            span *= 2;
        }
        self.launch(
            qsa::SELECT_PACK,
            m,
            b,
            1,
            &[
                scratch.positions.as_arg(),
                runs[source].as_arg(),
                strides[source].into(),
                caches.selection.as_arg(),
                span.into(),
            ],
        )
    }

    fn qsa_operand(
        &self,
        position: usize,
        buffer: qsa::Buffer,
    ) -> Result<QsaOperand<'_, 'ctx>, ExecutorError> {
        use QsaOperand::{Bf16, F32, I32};
        use qsa::Buffer as B;
        let scratch = self.qsa.as_ref().expect("QSA scratch");
        let caches = self.states[position].qsa().expect("a QSA layer");
        Ok(match buffer {
            B::AttnInput => Bf16(&self.scratch.attn_input),
            B::AttnOutput => Bf16(&self.scratch.gdn_output),
            B::Qkv => Bf16(&scratch.qkv),
            B::Query => Bf16(&scratch.query),
            B::IndexQuery => Bf16(&scratch.index_query),
            B::Gated => Bf16(&caches.gated),
            B::CosSin => Bf16(&scratch.cos_sin),
            B::KeyCache => Bf16(&caches.key),
            B::ValueCache => Bf16(&caches.value),
            B::Ring => Bf16(&caches.ring),
            B::Compressed => Bf16(&caches.compressed),
            B::Scores => F32(&caches.scores),
            B::PartialOut => F32(&scratch.partial_out),
            B::PartialLse => F32(&scratch.partial_lse),
            B::Selection => I32(&caches.selection),
            B::SelectScratch => F32(&scratch.select_scratch),
            B::Positions => I32(&scratch.positions),
            B::RequestSlot => I32(&scratch.request_slot),
            B::PageTable => I32(&scratch.page_table),
            B::TokenRequest => I32(&self.scratch.token_request),
            B::QueryStart => I32(&self.scratch.query_starts),
            other @ (B::Inputs
            | B::EntryBlock
            | B::EntryInjection
            | B::HasEntry
            | B::Ones
            | B::StreamsA
            | B::StreamsB
            | B::Normed
            | B::DownProjection
            | B::Lowrank
            | B::Gates
            | B::MlpInput
            | B::AttnInjection
            | B::MlpInjection
            | B::RouterLogits
            | B::RouterIds
            | B::RouterWeights
            | B::ExpertAct
            | B::ExpertPartial
            | B::SharedGateUp
            | B::SharedHidden
            | B::SharedOutput
            | B::SharedGate
            | B::PendingBlock) => {
                return Err(ExecutorError::InvalidBatch(format!(
                    "QSA attention does not use {other:?}"
                )));
            }
        })
    }

    fn launch_moe(
        &self,
        position: usize,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        if self.moe_zero_copy_overlap {
            return self.launch_moe_zero_copy_overlap(position, layer, batch, input);
        }
        self.set_timing_section(perf::TimingSection::Router);
        let router_logits = &self.scratch.router_logits[position];
        let name = |suffix: &str| format!("layers.{layer}.mlp.{suffix}");
        // Unit RRR: one fused GEMM computes the router, shared gate_up
        // and shared gate rows together (all read `input`); the split
        // copies land in the same buffers the three GEMMs wrote.
        let fused_mlp = self.fused_mlp_active(batch);
        if fused_mlp {
            self.launch_fused_mlp(position, layer, batch, input)?;
        } else {
            self.gemm(input, &name("gate.weight"), router_logits, batch, 512, 2560)?;
        }
        self.launch(
            "router_top10",
            batch,
            batch,
            1,
            &[
                self.perf_router_logits
                    .get(position)
                    .unwrap_or(router_logits)
                    .as_arg(),
                self.scratch.router_ids.as_arg(),
                self.scratch.router_weights.as_arg(),
            ],
        )?;
        if self.perf_routing_probe {
            self.stream.copy_device_range(
                &self.scratch.router_ids,
                0,
                &self.scratch.router_ids_history,
                position * self.max_flat_rows * 10,
                batch as usize * 10,
            )?;
        }
        self.set_timing_section(perf::TimingSection::Moe);
        self.launch_routed_experts(layer, batch, input, false)?;
        self.launch_shared_expert(layer, batch, input, fused_mlp)?;
        if !fused_mlp {
            self.gemm(
                input,
                &name("shared_expert_gate.weight"),
                &self.scratch.shared_gate,
                batch,
                1,
                2560,
            )?;
        }
        self.launch(
            "moe_reduce_shared_gate",
            batch,
            batch,
            1,
            &[
                self.scratch.expert_partial.as_arg(),
                self.scratch.shared_output.as_arg(),
                self.scratch.shared_gate.as_arg(),
                self.scratch.pending_block.as_arg(),
            ],
        )?;
        Ok(())
    }

    /// Unit P6b (`--moe-zero-copy-overlap`):
    /// - Eliminates the 3 `cuMemcpy2DAsync` split copies after `small_gemm_fused` by
    ///   reading directly from `small_gemm_fused` with stride `FUSED_MLP_N` in
    ///   `router_top10_cuda`, `silu_and_mul_strided_bf16`, and
    ///   `moe_reduce_shared_gate_strided_bf16`.
    /// - Uses the 1-warp SM80 CUDA `router_top10_cuda` kernel when `router_cuda` is loaded.
    /// - Forks the persistent `moe_aux` stream (with its own cuBLASLt workspace and zero
    ///   scratch-buffer aliasing) so the shared expert runs concurrently with routed MoE
    ///   (including inside CUDA graph capture), always joining before `moe_reduce_shared_gate`
    ///   and even on error.
    fn launch_moe_zero_copy_overlap(
        &self,
        position: usize,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let fused_mlp = self.fused_mlp_active(batch);
        let use_router_cuda = self.router_cuda.is_some();
        if fused_mlp {
            self.set_timing_section(perf::TimingSection::Router);
            if use_router_cuda {
                self.launch_fused_mlp_gemm(layer, batch, input)?;
                if self.scratch.diagnostics || !self.step_kind.get().is_generation() {
                    self.stream.copy_device_strided(
                        &self.scratch.small_gemm_fused,
                        0,
                        FUSED_MLP_N,
                        &self.scratch.router_logits[position],
                        0,
                        512,
                        512,
                        batch as usize,
                    )?;
                }
            } else {
                self.launch_fused_mlp(position, layer, batch, input)?;
            }
        }

        // SmallGemm::Triton borrows `moe_splitk_partials` inside `gemm`, so skip the
        // concurrent stream fork in that mode to guarantee zero scratch aliasing.
        let overlap_aux = self
            .moe_aux
            .as_ref()
            .filter(|_| self.small_gemm != SmallGemm::Triton);

        if let Some(aux) = overlap_aux {
            self.stream.record_sync_event(&aux.fork_event)?;
            aux.stream.wait_sync_event(&aux.fork_event)?;
            self.set_timing_section(perf::TimingSection::Moe);
            let shared_result = self.launch_shared_and_gate_on(
                &aux.stream,
                self.moe_aux_blas_workspace.as_ref(),
                layer,
                batch,
                input,
                fused_mlp,
            );
            let routed_result = if shared_result.is_ok() {
                self.launch_routed_moe_p6b(position, layer, batch, input, fused_mlp)
            } else {
                Ok(())
            };
            // Always join `aux.stream` back onto `self.stream` even on error so CUDA
            // stream capture never leaves a dangling forked stream.
            let join_result = self.stream.join_stream(&aux.stream, &aux.join_event);
            shared_result?;
            routed_result?;
            join_result?;
        } else {
            self.launch_routed_moe_p6b(position, layer, batch, input, fused_mlp)?;
            self.set_timing_section(perf::TimingSection::Moe);
            self.launch_shared_and_gate_on(
                &self.stream,
                self.blas.as_ref().map(|(_, workspace)| workspace),
                layer,
                batch,
                input,
                fused_mlp,
            )?;
        }

        self.set_timing_section(perf::TimingSection::Moe);
        if let Some(rc) = &self.router_cuda {
            let slices = fused_mlp_slices();
            let (shared_gate_arg, shared_gate_stride) = if fused_mlp {
                (
                    self.scratch.small_gemm_fused.as_arg_at(slices[2].offset)?,
                    FUSED_MLP_N as u32,
                )
            } else {
                (self.scratch.shared_gate.as_arg(), 1)
            };
            if self.qwen_moe_reduce_v3 && rc.has_moe_reduce_shared_gate_v3() {
                self.timed(
                    || router_cuda::MOE_REDUCE_SHARED_GATE_V3_KERNEL.to_owned(),
                    || {
                        rc.launch_moe_reduce_shared_gate_strided_v3(
                            &self.stream,
                            &self.scratch.expert_partial,
                            &self.scratch.shared_output,
                            shared_gate_arg,
                            &self.scratch.pending_block,
                            shared_gate_stride,
                            batch,
                        )
                    },
                )?;
            } else if (self.qwen_moe_reduce_v2_all_m
                || (self.qwen_router_align_v2
                    && (1..=router_cuda::FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS).contains(&batch)))
                && rc.has_moe_reduce_shared_gate_v2()
            {
                self.timed(
                    || router_cuda::MOE_REDUCE_SHARED_GATE_V2_KERNEL.to_owned(),
                    || {
                        rc.launch_moe_reduce_shared_gate_strided_v2(
                            &self.stream,
                            &self.scratch.expert_partial,
                            &self.scratch.shared_output,
                            shared_gate_arg,
                            &self.scratch.pending_block,
                            shared_gate_stride,
                            batch,
                        )
                    },
                )?;
            } else {
                self.timed(
                    || "moe_reduce_shared_gate_strided_bf16".to_owned(),
                    || {
                        rc.launch_moe_reduce_shared_gate_strided(
                            &self.stream,
                            &self.scratch.expert_partial,
                            &self.scratch.shared_output,
                            shared_gate_arg,
                            &self.scratch.pending_block,
                            shared_gate_stride,
                            batch,
                        )
                    },
                )?;
            }
        } else {
            self.launch(
                "moe_reduce_shared_gate",
                batch,
                batch,
                1,
                &[
                    self.scratch.expert_partial.as_arg(),
                    self.scratch.shared_output.as_arg(),
                    self.scratch.shared_gate.as_arg(),
                    self.scratch.pending_block.as_arg(),
                ],
            )?;
        }
        Ok(())
    }

    fn launch_routed_moe_p6b(
        &self,
        position: usize,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        fused_mlp: bool,
    ) -> Result<(), ExecutorError> {
        self.set_timing_section(perf::TimingSection::Router);
        let router_logits = &self.scratch.router_logits[position];
        let name = |suffix: &str| format!("layers.{layer}.mlp.{suffix}");
        if !fused_mlp {
            self.gemm(input, &name("gate.weight"), router_logits, batch, 512, 2560)?;
        }
        let block_size = self.qwen_moe_block_size.select_for_batch(batch);
        let mut already_aligned = false;
        if let Some(rc) = &self.router_cuda {
            let (logits_arg, logits_stride) =
                if let Some(override_logits) = self.perf_router_logits.get(position) {
                    (override_logits.as_arg(), 512)
                } else if fused_mlp {
                    (self.scratch.small_gemm_fused.as_arg(), FUSED_MLP_N as u32)
                } else {
                    (router_logits.as_arg(), 512)
                };
            if self.qwen_router_align_v2
                && (1..=router_cuda::FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS).contains(&batch)
                && block_size == 8
                && !self.scratch.diagnostics
                && self.moe_backend.use_marlin_for(batch)
                && rc.has_fused_router_align8_m8_v2()
            {
                self.timed(
                    || router_cuda::FUSED_ROUTER_ALIGN8_M8_V2_KERNEL.to_owned(),
                    || {
                        rc.launch_fused_router_align8_m8_v2(
                            &self.stream,
                            logits_arg,
                            logits_stride,
                            &self.scratch.router_ids,
                            &self.scratch.router_weights,
                            &self.scratch.sorted_expert_pairs,
                            &self.scratch.expert_block_ids,
                            &self.scratch.expert_block_count,
                            batch,
                            marlin::MAX_TOKENS_PADDED as u32,
                            marlin::MAX_M_BLOCKS as u32,
                        )
                    },
                )?;
                already_aligned = true;
            } else if self.qwen_fused_router_align
                && batch <= router_cuda::FUSED_ROUTER_ALIGN8_MAX_TOKENS
                && block_size == 8
                && !self.scratch.diagnostics
                && self.moe_backend.use_marlin_for(batch)
                && rc.has_fused_router_align8()
            {
                self.timed(
                    || router_cuda::FUSED_ROUTER_ALIGN8_KERNEL.to_owned(),
                    || {
                        rc.launch_fused_router_align8(
                            &self.stream,
                            logits_arg,
                            logits_stride,
                            &self.scratch.router_ids,
                            &self.scratch.router_weights,
                            &self.scratch.sorted_expert_pairs,
                            &self.scratch.expert_block_ids,
                            &self.scratch.expert_block_count,
                            batch,
                            marlin::MAX_TOKENS_PADDED as u32,
                            marlin::MAX_M_BLOCKS as u32,
                        )
                    },
                )?;
                already_aligned = true;
            } else {
                self.timed(
                    || "router_top10_cuda".to_owned(),
                    || {
                        rc.launch_router_top10(
                            &self.stream,
                            logits_arg,
                            logits_stride,
                            &self.scratch.router_ids,
                            &self.scratch.router_weights,
                            batch,
                        )
                    },
                )?;
            }
        } else {
            self.launch(
                "router_top10",
                batch,
                batch,
                1,
                &[
                    self.perf_router_logits
                        .get(position)
                        .unwrap_or(router_logits)
                        .as_arg(),
                    self.scratch.router_ids.as_arg(),
                    self.scratch.router_weights.as_arg(),
                ],
            )?;
        }
        if self.perf_routing_probe {
            self.stream.copy_device_range(
                &self.scratch.router_ids,
                0,
                &self.scratch.router_ids_history,
                position * self.max_flat_rows * 10,
                batch as usize * 10,
            )?;
        }
        self.set_timing_section(perf::TimingSection::Moe);
        self.launch_routed_experts(layer, batch, input, already_aligned)
    }

    fn launch_routed_experts(
        &self,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        already_aligned: bool,
    ) -> Result<(), ExecutorError> {
        let name = |suffix: &str| format!("layers.{layer}.mlp.{suffix}");
        // `batch` is the step's total token count M. The hybrid backend
        // picks per M here; CUDA-graph buckets already key on the token
        // count, so each captured bucket freezes the right branch.
        if self.moe_backend.use_marlin_for(batch) {
            let marlin = self.marlin.as_ref().expect("Marlin backend loaded");
            self.launch_marlin_experts(marlin, layer, batch, input, already_aligned)?;
        } else {
            let gate_up_build = self.moe_build("nvfp4_gate_up", batch);
            let down_build = self.moe_build("nvfp4_down", batch);
            if gate_up_build.name.starts_with("grouped_") || down_build.name.starts_with("grouped_")
            {
                let block_pairs = self.kernels["moe_align_block_size"]
                    .constexprs
                    .get("BLOCK_PAIRS")
                    .copied()
                    .unwrap_or(1024) as usize;
                if batch as usize * 10 > block_pairs {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "Triton grouped MoE align supports at most {} tokens (BLOCK_PAIRS={block_pairs}), got {batch}",
                        block_pairs / 10
                    )));
                }
                self.launch(
                    "moe_align_block_size",
                    batch,
                    batch,
                    1,
                    &[
                        self.scratch.router_ids.as_arg(),
                        self.scratch.sorted_expert_pairs.as_arg(),
                        self.scratch.expert_block_ids.as_arg(),
                        self.scratch.expert_block_count.as_arg(),
                        (batch as i32).into(),
                    ],
                )?;
            }
            let gate_meta = if gate_up_build.name.starts_with("splitk") {
                self.scratch.moe_splitk_partials.as_arg()
            } else {
                self.scratch.sorted_expert_pairs.as_arg()
            };
            self.launch_moe_projection(
                "nvfp4_gate_up",
                gate_up_build,
                batch,
                batch,
                1,
                &[
                    input.as_arg(),
                    self.tensor(&name("experts.w13_weight"))?.as_arg(),
                    self.tensor(&name("experts.w13_weight_scale"))?.as_arg(),
                    self.tensor(&name("experts.w13_weight_scale_2"))?.as_arg(),
                    self.scratch.router_ids.as_arg(),
                    self.scratch.expert_act.as_arg(),
                    gate_meta,
                    self.scratch.expert_block_ids.as_arg(),
                    self.scratch.expert_block_count.as_arg(),
                    (batch as i32).into(),
                ],
            )?;
            let down_meta = if down_build.name.starts_with("splitk") {
                self.scratch.moe_splitk_partials.as_arg()
            } else {
                self.scratch.sorted_expert_pairs.as_arg()
            };
            self.launch_moe_projection(
                "nvfp4_down",
                down_build,
                batch,
                batch,
                1,
                &[
                    self.scratch.expert_act.as_arg(),
                    self.tensor(&name("experts.w2_weight"))?.as_arg(),
                    self.tensor(&name("experts.w2_weight_scale"))?.as_arg(),
                    self.tensor(&name("experts.w2_weight_scale_2"))?.as_arg(),
                    self.scratch.router_weights.as_arg(),
                    self.scratch.router_ids.as_arg(),
                    self.scratch.expert_partial.as_arg(),
                    down_meta,
                    self.scratch.expert_block_ids.as_arg(),
                    self.scratch.expert_block_count.as_arg(),
                    (batch as i32).into(),
                ],
            )?;
        }
        Ok(())
    }

    /// Shared expert: gate_up -> SiLU*mul -> down into `shared_output`.
    /// With `shared_int8` at M <= 5 both projections run as W8A16 GEMVs
    /// over the load-time int8 copies and the down build fuses the
    /// silu_and_mul launch away (a tuning-table entry for (2560, 640)
    /// naming a plain build restores the separate silu launch for A/B).
    /// Everything else keeps the BF16 GEMM path. The N=1 shared-gate
    /// projection stays on `gemm` in the caller: a GEMV tile would
    /// serialize its K=2560 dot into one program.
    /// Whether the fused MLP-input GEMM takes this step: fused mode
    /// with cuBLASLt loaded, the BF16 gate_up path (not the int8 GEMV),
    /// and neither fused family routed to Triton per-op. Static per
    /// (executor, M), and M is fixed per graph bucket.
    fn fused_mlp_active(&self, batch: u32) -> bool {
        fused_mlp_enabled(
            self.small_gemm,
            self.blas.is_some(),
            &self.gemm_triton_families,
            self.qwen_shared_mlp_overlap,
        ) && !(self.shared_int8 && batch <= GEMV_MAX_M)
    }

    /// Executes the fused MLP-input GEMM (`[batch, FUSED_MLP_N]`), dispatching
    /// Wave D7's zero-global-split-K SM80 Tensor-Core `bf16_gemm_tc_m8` kernel
    /// when `--qwen-fused-mlp-tc` is enabled and `1 <= batch <= 8` (`K % 64 == 0`),
    /// leaving `batch > 8` (prefill / `c8`/`c16`) and all other GEMMs on cuBLASLt.
    fn launch_fused_mlp_gemm(
        &self,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let weight_name = fused_mlp_weight_name(layer);
        if let Some(small_gemm_cuda) = &self.small_gemm_cuda
            && let Some(tile) =
                small_gemm_cuda.select(batch, FUSED_MLP_N as u32, HIDDEN_SIZE as u32)
        {
            let TensorBuffer::Bf16(weight) = self.tensor(&weight_name)? else {
                return Err(ExecutorError::InvalidPackage(format!(
                    "{weight_name} is not a BF16 tensor"
                )));
            };
            let kname = tile.kernel_name().to_owned();
            return self.timed(
                || kname,
                || {
                    small_gemm_cuda.launch(
                        &self.stream,
                        tile,
                        input,
                        weight,
                        &self.scratch.small_gemm_fused,
                        batch,
                        FUSED_MLP_N as u32,
                        HIDDEN_SIZE as u32,
                        FUSED_MLP_N as u32,
                    )
                },
            );
        }
        self.gemm(
            input,
            &weight_name,
            &self.scratch.small_gemm_fused,
            batch,
            FUSED_MLP_N as u32,
            HIDDEN_SIZE as u32,
        )
    }

    /// One GEMM over the concatenated router||gate_up||gate weight,
    /// then one strided copy per output slice into the buffers the
    /// unfused GEMMs wrote (`fused_mlp_slices` order for both).
    fn launch_fused_mlp(
        &self,
        position: usize,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        self.launch_fused_mlp_gemm(layer, batch, input)?;
        let slices = fused_mlp_slices();
        let destinations: [&DeviceBuffer<'ctx, u16>; 3] = [
            &self.scratch.router_logits[position],
            &self.scratch.shared_gate_up,
            &self.scratch.shared_gate,
        ];
        for (slice, destination) in slices.iter().zip(destinations) {
            self.stream.copy_device_strided(
                &self.scratch.small_gemm_fused,
                slice.offset,
                FUSED_MLP_N,
                destination,
                0,
                slice.rows,
                slice.rows,
                batch as usize,
            )?;
        }
        Ok(())
    }

    fn launch_shared_and_gate_on(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        fused_mlp: bool,
    ) -> Result<(), ExecutorError> {
        self.launch_shared_expert_on(stream, blas_workspace, layer, batch, input, fused_mlp)?;
        if !fused_mlp {
            let name = format!("layers.{layer}.mlp.shared_expert_gate.weight");
            self.gemm_on(
                stream,
                blas_workspace,
                input,
                &name,
                &self.scratch.shared_gate,
                batch,
                1,
                2560,
            )?;
        }
        Ok(())
    }

    fn launch_shared_expert(
        &self,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        gate_up_done: bool,
    ) -> Result<(), ExecutorError> {
        self.launch_shared_expert_on(
            &self.stream,
            self.blas.as_ref().map(|(_, workspace)| workspace),
            layer,
            batch,
            input,
            gate_up_done,
        )
    }

    fn launch_shared_expert_on(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        gate_up_done: bool,
    ) -> Result<(), ExecutorError> {
        let name = |suffix: &str| format!("layers.{layer}.mlp.{suffix}");
        if !self.shared_int8 || batch > GEMV_MAX_M {
            // `gate_up_done` (the fused MLP GEMM already filled
            // `shared_gate_up` or `small_gemm_fused`) only occurs on this BF16 branch;
            // `fused_mlp_active` excludes the int8 GEMV shapes.
            if !gate_up_done {
                self.gemm_on(
                    stream,
                    blas_workspace,
                    input,
                    &name("shared_expert.gate_up_proj.weight"),
                    &self.scratch.shared_gate_up,
                    batch,
                    SHARED_GATE_UP_N as u32,
                    HIDDEN_SIZE as u32,
                )?;
            }
            if self.moe_zero_copy_overlap
                && let Some(rc) = &self.router_cuda
            {
                let slices = fused_mlp_slices();
                let (x_arg, row_stride) = if gate_up_done {
                    (
                        self.scratch.small_gemm_fused.as_arg_at(slices[1].offset)?,
                        FUSED_MLP_N as u32,
                    )
                } else {
                    (
                        self.scratch.shared_gate_up.as_arg(),
                        SHARED_GATE_UP_N as u32,
                    )
                };
                self.timed_on(
                    stream,
                    || "silu_and_mul_strided_bf16".to_owned(),
                    || {
                        rc.launch_silu_and_mul_strided(
                            stream,
                            x_arg,
                            &self.scratch.shared_hidden,
                            row_stride,
                            batch,
                        )
                    },
                )?;
            } else {
                self.launch_spec_on(
                    stream,
                    "silu_and_mul",
                    &self.kernels["silu_and_mul"],
                    batch,
                    batch,
                    1,
                    &[
                        self.scratch.shared_gate_up.as_arg(),
                        self.scratch.shared_hidden.as_arg(),
                    ],
                )?;
            }
            return self.gemm_on(
                stream,
                blas_workspace,
                &self.scratch.shared_hidden,
                &name("shared_expert.down_proj.weight"),
                &self.scratch.shared_output,
                batch,
                HIDDEN_SIZE as u32,
                SHARED_DOWN_K as u32,
            );
        }
        let gate_up_build =
            match self.w8a16_build_for(SHARED_GATE_UP_N as u32, HIDDEN_SIZE as u32, batch) {
                Some(build) => build,
                None => self.kernel_variant("w8a16_gemm", W8A16_GEMV_VARIANT)?,
            };
        self.launch_spec_on(
            stream,
            "w8a16_gemm",
            gate_up_build,
            batch,
            batch,
            SHARED_GATE_UP_N as u32,
            &[
                input.as_arg(),
                self.tensor(&name(SHARED_GATE_UP_Q))?.as_arg(),
                self.tensor(&name(SHARED_GATE_UP_SCALE))?.as_arg(),
                self.scratch.shared_gate_up.as_arg(),
                (batch as i32).into(),
                (SHARED_GATE_UP_N as i32).into(),
                (HIDDEN_SIZE as i32).into(),
            ],
        )?;
        let (down_build, fused_silu) =
            match self.w8a16_build_for(HIDDEN_SIZE as u32, SHARED_DOWN_K as u32, batch) {
                Some(build) => {
                    let fused = build.name == W8A16_GEMV_SILU_VARIANT;
                    (build, fused)
                }
                None => (
                    self.kernel_variant("w8a16_gemm", W8A16_GEMV_SILU_VARIANT)?,
                    true,
                ),
            };
        let down_input = if fused_silu {
            &self.scratch.shared_gate_up
        } else {
            self.launch_spec_on(
                stream,
                "silu_and_mul",
                &self.kernels["silu_and_mul"],
                batch,
                batch,
                1,
                &[
                    self.scratch.shared_gate_up.as_arg(),
                    self.scratch.shared_hidden.as_arg(),
                ],
            )?;
            &self.scratch.shared_hidden
        };
        self.launch_spec_on(
            stream,
            "w8a16_gemm",
            down_build,
            batch,
            batch,
            HIDDEN_SIZE as u32,
            &[
                down_input.as_arg(),
                self.tensor(&name(SHARED_DOWN_Q))?.as_arg(),
                self.tensor(&name(SHARED_DOWN_SCALE))?.as_arg(),
                self.scratch.shared_output.as_arg(),
                (batch as i32).into(),
                (HIDDEN_SIZE as i32).into(),
                (SHARED_DOWN_K as i32).into(),
            ],
        )
    }

    fn launch_marlin_experts(
        &self,
        marlin: &marlin::MarlinBackend<'ctx>,
        layer: u32,
        batch: u32,
        input: &DeviceBuffer<'ctx, u16>,
        already_aligned: bool,
    ) -> Result<(), ExecutorError> {
        // Pure Marlin replaced the package tensors in place; the hybrid
        // keeps the ModelOpt originals for its Triton M == 1 path and
        // stores the repacked copies under a `.marlin` suffix.
        let suffix = if matches!(self.moe_backend, MoeBackend::MarlinHybrid) {
            marlin::HYBRID_SUFFIX
        } else {
            ""
        };
        let name = |tensor: &str| format!("layers.{layer}.mlp.experts.{tensor}{suffix}");
        let block_size = self.qwen_moe_block_size.select_for_batch(batch);
        let use_fast_align = batch as usize > 256
            || block_size > 8
            || (self.qwen_fast_moe_align && batch as usize > MAX_STEP_TOKENS)
            || (self.qwen_fast_moe_align_decode
                && batch > router_cuda::FUSED_ROUTER_ALIGN8_M8_V2_MAX_TOKENS
                && batch as usize <= MAX_STEP_TOKENS);
        if !already_aligned {
            if use_fast_align {
                let max_padded =
                    marlin::max_tokens_padded_for_block(self.max_flat_rows, block_size as usize)
                        .min(self.scratch.sorted_expert_pairs.len());
                let max_blocks =
                    marlin::max_m_blocks_for_block(self.max_flat_rows, block_size as usize)
                        .min(self.scratch.expert_block_ids.len());
                let kname = router_cuda::RouterCudaBackend::fast_align_kernel_name(block_size)?;
                self.timed(
                    || kname.to_owned(),
                    || {
                        if let Some(rc) = &self.router_cuda {
                            rc.launch_fast_align(
                                &self.stream,
                                block_size,
                                &self.scratch.router_ids,
                                &self.scratch.sorted_expert_pairs,
                                &self.scratch.expert_block_ids,
                                &self.scratch.expert_block_count,
                                batch,
                                max_padded as u32,
                                max_blocks as u32,
                            )
                        } else {
                            Err(ExecutorError::Manifest(format!(
                                "batch={batch} block_size={block_size} requires `{kname}` in router_cuda"
                            )))
                        }
                    },
                )?;
            } else if batch as usize > MAX_STEP_TOKENS {
                let align_args = [
                    self.scratch.router_ids.as_arg(),
                    self.scratch.sorted_expert_pairs.as_arg(),
                    self.scratch.expert_block_ids.as_arg(),
                    self.scratch.expert_block_count.as_arg(),
                    (batch as i32).into(),
                    (marlin.max_tokens_padded() as i32).into(),
                    (marlin.max_m_blocks() as i32).into(),
                ];
                self.timed(
                    || marlin::ALIGN_CHUNK256_KERNEL.to_owned(),
                    || {
                        if marlin.has_align_chunk256() {
                            marlin.launch_align_chunk256(&self.stream, &align_args)
                        } else if let Some(rc) = &self.router_cuda {
                            rc.launch_marlin_align_chunk256(&self.stream, &align_args)
                        } else {
                            Err(ExecutorError::Manifest(format!(
                                "batch={batch} (> {MAX_STEP_TOKENS}) requires `{}` in marlin_moe or router_cuda",
                                marlin::ALIGN_CHUNK256_KERNEL
                            )))
                        }
                    },
                )?;
            } else {
                self.timed(
                    || self.moe_align.kernel().to_owned(),
                    || {
                        marlin.launch_align(
                            &self.stream,
                            self.moe_align,
                            &[
                                self.scratch.router_ids.as_arg(),
                                self.scratch.sorted_expert_pairs.as_arg(),
                                self.scratch.expert_block_ids.as_arg(),
                                self.scratch.expert_block_count.as_arg(),
                                (batch as i32).into(),
                                (marlin::MAX_TOKENS_PADDED as i32).into(),
                                (marlin::MAX_M_BLOCKS as i32).into(),
                            ],
                        )
                    },
                )?;
            }
        }
        if self.qwen_moe_fused_swiglu {
            self.launch_marlin_gemm(
                marlin,
                input,
                self.tensor(&name("w13_weight"))?,
                &self.scratch.expert_act,
                self.tensor(&name("w13_weight_scale"))?,
                self.tensor(&name("w13_weight_scale_2"))?,
                &self.scratch.router_weights,
                10,
                0,
                batch,
                1280,
                2560,
                block_size,
                true,
            )?;
        } else {
            let gate_up = marlin.gate_up_buffer().ok_or_else(|| {
                ExecutorError::Manifest(
                    "Marlin gate_up buffer missing when --qwen-moe-fused-swiglu is off".to_owned(),
                )
            })?;
            self.launch_marlin_gemm(
                marlin,
                input,
                self.tensor(&name("w13_weight"))?,
                gate_up,
                self.tensor(&name("w13_weight_scale"))?,
                self.tensor(&name("w13_weight_scale_2"))?,
                &self.scratch.router_weights,
                10,
                0,
                batch,
                1280,
                2560,
                block_size,
                false,
            )?;
            self.launch(
                "silu_and_mul",
                batch * 10,
                batch * 10,
                1,
                &[gate_up.as_arg(), self.scratch.expert_act.as_arg()],
            )?;
        }
        self.launch_marlin_gemm(
            marlin,
            &self.scratch.expert_act,
            self.tensor(&name("w2_weight"))?,
            &self.scratch.expert_partial,
            self.tensor(&name("w2_weight_scale"))?,
            self.tensor(&name("w2_weight_scale_2"))?,
            &self.scratch.router_weights,
            1,
            1,
            batch * 10,
            2560,
            640,
            block_size,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_gemm(
        &self,
        marlin: &marlin::MarlinBackend<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        scales: &TensorBuffer<'ctx>,
        global_scale: &TensorBuffer<'ctx>,
        topk_weights: &DeviceBuffer<'ctx, f32>,
        top_k: u32,
        mul_topk_weights: i32,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        moe_block_size: u32,
        fuse_swiglu: bool,
    ) -> Result<(), ExecutorError> {
        let selected = if let Some(fast) = &self.marlin_fast {
            if moe_block_size > 8 {
                fast.select_for_experts_with_swiglu(
                    prob_m,
                    prob_n,
                    prob_k,
                    top_k,
                    marlin::EXPERTS as u32,
                    moe_block_size,
                    fuse_swiglu,
                )?
            } else {
                fast.select_with_swiglu(prob_m, prob_n, prob_k, top_k, fuse_swiglu)?
            }
        } else {
            if fuse_swiglu {
                return Err(ExecutorError::Manifest(
                    "--qwen-moe-fused-swiglu requires --marlin-moe-fast".to_owned(),
                ));
            }
            marlin.select(prob_m, prob_n, prob_k, top_k)?
        };
        let a_scales_arg: KernelArg<'ctx, '_> = if fuse_swiglu {
            0u64.into()
        } else {
            global_scale.as_arg()
        };
        let arguments = [
            input.as_arg(),
            weight.as_arg(),
            output.as_arg(),
            marlin.c_tmp_buffer().as_arg(),
            weight.as_arg(),
            a_scales_arg,
            scales.as_arg(),
            global_scale.as_arg(),
            weight.as_arg(),
            self.scratch.sorted_expert_pairs.as_arg(),
            self.scratch.expert_block_ids.as_arg(),
            self.scratch.expert_block_count.as_arg(),
            topk_weights.as_arg(),
            (top_k as i32).into(),
            mul_topk_weights.into(),
            (prob_m as i32).into(),
            (prob_n as i32).into(),
            (prob_k as i32).into(),
            marlin.locks_buffer().as_arg(),
            0i32.into(),
            0i32.into(),
            1i32.into(),
        ];
        let config = LaunchConfig::new(
            [selected.grid, 1, 1],
            [selected.spec.num_warps * 32, 1, 1],
            selected.shared_memory,
        );
        let name = selected.spec.name.clone();
        self.timed(
            || name,
            || Ok(self.stream.launch(selected.function, config, &arguments)?),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm(
        &self,
        dense: &marlin_dense::MarlinDenseBackend<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_marlin_dense_gemm_on(
            &self.stream,
            dense,
            input,
            weight,
            scales,
            output,
            prob_m,
            prob_n,
            prob_k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm_on(
        &self,
        stream: &Stream<'ctx>,
        dense: &marlin_dense::MarlinDenseBackend<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_marlin_dense_gemm_on_offset(
            stream, dense, input, 0, weight, scales, output, prob_m, prob_n, prob_k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm_on_offset(
        &self,
        stream: &Stream<'ctx>,
        dense: &marlin_dense::MarlinDenseBackend<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_marlin_dense_gemm_on_offset_workspace(
            stream,
            self.blas.as_ref().map(|(_, workspace)| workspace),
            dense,
            input,
            input_offset,
            weight,
            scales,
            output,
            prob_m,
            prob_n,
            prob_k,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm_on_offset_workspace(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        dense: &marlin_dense::MarlinDenseBackend<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &TensorBuffer<'ctx>,
        scales: &TensorBuffer<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        use_aux_workspace: bool,
    ) -> Result<(), ExecutorError> {
        // Wave P1a (`--marlin-dense-dequant-cublas`): on eager prefill (`M >= 512`)
        // when the projection fits the reusable BF16 scratch (`<= 80 MiB`, excluding
        // `lm_head` / `draft_head`) and cuBLASLt is available, dequantize `.marlin`
        // weights to BF16 (`0 ULP` exact) and run cuBLASLt BF16 Tensor-Core GEMM.
        // Never runs on concurrent `use_aux_workspace` (`--mtp-fc-overlap`) or inside
        // CUDA graphs (decode/verify max flat rows <= 128 < 512).
        if !use_aux_workspace
            && prob_m >= marlin_dense::DEQUANT_CUBLAS_MIN_M
            && let Some(dequant_buf) = dense.dequant_bf16_buffer()
            && (prob_n as usize)
                .checked_mul(prob_k as usize)
                .is_some_and(|elems| elems <= dequant_buf.len())
            && let Some((blas, default_workspace)) = self.blas.as_ref()
        {
            let workspace = blas_workspace.unwrap_or(default_workspace);
            self.timed_on(
                stream,
                || "marlin_dense_dequant_bf16_cuda".to_owned(),
                || {
                    dense.launch_dequant_bf16(
                        stream,
                        weight,
                        scales,
                        dequant_buf,
                        prob_n,
                        prob_k,
                        marlin_dense::padded_n(prob_n as usize) as u32,
                    )
                },
            )?;
            return self.timed_on(
                stream,
                || "cublas_bf16_gemm".to_owned(),
                || {
                    Ok(blas.gemm_bf16_with_offsets(
                        stream,
                        workspace,
                        input,
                        dequant_buf,
                        output,
                        [input_offset, 0],
                        prob_m,
                        prob_n,
                        prob_k,
                    )?)
                },
            );
        }
        // One call per split block (marlin_dense::split_m: <=16 rows
        // narrow, upstream marlin_mm's 64-row slots wide); at
        // prob_m <= 16 this is exactly the single Unit ZZ launch.
        // Input rows stride by prob_k (the lda argument) and output
        // rows by prob_n, so block b offsets both pointers by its
        // first row. The blocks share c_tmp/locks on one stream, as
        // consecutive per-layer Marlin launches already do. When
        // `use_aux_workspace` is true (`--mtp-fc-overlap` on `aux.stream`),
        // dedicated `aux_c_tmp`/`aux_locks` prevent any race with `self.stream`.
        let (c_tmp_buf, locks_buf) = dense.workspace_buffers(use_aux_workspace)?;
        for (row_offset, rows) in dense.split(prob_m, prob_n) {
            let row_offset = row_offset as usize;
            let selected = dense.select_for_workspace(rows, prob_n, prob_k, use_aux_workspace)?;
            // No bias, activation scales, global scale or zero-points: the
            // unused pointers repeat live buffers and are never loaded
            // (has_bias = 0, BF16 activations, uint8b128 weights).
            let arguments = [
                input.as_arg_at(input_offset + row_offset * prob_k as usize)?,
                weight.as_arg(),
                output.as_arg_at(row_offset * prob_n as usize)?,
                c_tmp_buf.as_arg(),
                weight.as_arg(),
                c_tmp_buf.as_arg(),
                scales.as_arg(),
                c_tmp_buf.as_arg(),
                weight.as_arg(),
                (rows as i32).into(),
                (prob_n as i32).into(),
                (prob_k as i32).into(),
                (prob_k as i32).into(),
                locks_buf.as_arg(),
                0i32.into(),
                0i32.into(),
                1i32.into(),
                (selected.shared_memory as i32).into(),
            ];
            let config = LaunchConfig::new(
                [selected.grid, 1, 1],
                [selected.spec.num_warps * 32, 1, 1],
                selected.shared_memory,
            );
            let name = selected.spec.name.clone();
            self.timed_on(
                stream,
                || name,
                || Ok(stream.launch(selected.function, config, &arguments)?),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_launch_int8_projection_on(
        &self,
        stream: &Stream<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<bool, ExecutorError> {
        self.try_launch_int8_projection_on_workspace(
            stream,
            self.blas.as_ref().map(|(_, workspace)| workspace),
            input,
            input_offset,
            weight,
            output,
            m,
            n,
            k,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_launch_int8_projection_on_workspace(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        use_aux_workspace: bool,
    ) -> Result<bool, ExecutorError> {
        // Wave Q24 (`--mtp-fc-w8a16`): route `mtp.fc_embedding.weight` and
        // `mtp.fc_hidden.weight` (both [2560, 2560], exact multiple of 128) through
        // Marlin dense W8A16 across all M (single launch at M <= 16, split_m for prefill).
        if self.mtp_fc_w8a16
            && self.mtp_head
            && matches!(weight, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight")
            && (n, k) == (HIDDEN_SIZE as u32, HIDDEN_SIZE as u32)
        {
            let (q_name, scale_name) = w8a16_copy_names(weight);
            let repacked_q = format!("{q_name}{}", marlin_dense::REPACKED_SUFFIX);
            if self.tensors.contains_key(&repacked_q) {
                let dense = self
                    .marlin_dense
                    .as_ref()
                    .expect("mtp_fc_w8a16 loads the Marlin dense backend");
                let repacked_scale = format!("{scale_name}{}", marlin_dense::REPACKED_SUFFIX);
                self.launch_marlin_dense_gemm_on_offset_workspace(
                    stream,
                    blas_workspace,
                    dense,
                    input,
                    input_offset,
                    self.tensor(&repacked_q)?,
                    self.tensor(&repacked_scale)?,
                    output,
                    m,
                    n,
                    k,
                    use_aux_workspace,
                )?;
                return Ok(true);
            }
        }
        // Wave Q3b / Q6a (`--int8-projections`): selected BF16 families run on dense Marlin
        // at M <= 16, or at all M when `--int8-projections-replace` is enabled (with wide tiles).
        if (self.int8_projections_replace || m <= marlin_dense::MAX_M)
            && !self.int8_projections.is_empty()
            && let Some((family, shape_n, shape_k)) = int8_projection_shape(weight)
            && self.int8_projections.contains(&family)
            && (n, k) == (shape_n as u32, shape_k as u32)
        {
            let (q_name, scale_name) = w8a16_copy_names(weight);
            let repacked_q = format!("{q_name}{}", marlin_dense::REPACKED_SUFFIX);
            if self.tensors.contains_key(&repacked_q) {
                let dense = self
                    .marlin_dense
                    .as_ref()
                    .expect("int8 projections load the Marlin dense backend");
                let repacked_scale = format!("{scale_name}{}", marlin_dense::REPACKED_SUFFIX);
                let padded = marlin_dense::padded_n(n as usize);
                if padded == n as usize {
                    self.launch_marlin_dense_gemm_on_offset_workspace(
                        stream,
                        blas_workspace,
                        dense,
                        input,
                        input_offset,
                        self.tensor(&repacked_q)?,
                        self.tensor(&repacked_scale)?,
                        output,
                        m,
                        n,
                        k,
                        false,
                    )?;
                    return Ok(true);
                }
                let padded_buf = self
                    .scratch
                    .int8_padded_output
                    .as_ref()
                    .expect("int8 padded output scratch allocated");
                self.launch_marlin_dense_gemm_on_offset_workspace(
                    stream,
                    blas_workspace,
                    dense,
                    input,
                    input_offset,
                    self.tensor(&repacked_q)?,
                    self.tensor(&repacked_scale)?,
                    padded_buf,
                    m,
                    padded as u32,
                    k,
                    false,
                )?;
                stream.copy_device_strided(
                    padded_buf, 0, padded, output, 0, n as usize, n as usize, m as usize,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn gemm(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        self.gemm_on(
            &self.stream,
            self.blas.as_ref().map(|(_, workspace)| workspace),
            input,
            weight,
            output,
            m,
            n,
            k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_input_offset(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if self.try_launch_int8_projection_on(
            &self.stream,
            input,
            input_offset,
            weight,
            output,
            m,
            n,
            k,
        )? {
            return Ok(());
        }
        let family = gemm_family(weight, self.timing_stamp.get().section);
        if gemm_use_triton(self.blas.is_some(), family, &self.gemm_triton_families) {
            return self.launch_spec_on(
                &self.stream,
                "bf16_gemm",
                &self.kernels["bf16_gemm"],
                m,
                m,
                n,
                &[
                    input.as_arg_at(input_offset)?,
                    self.tensor(weight)?.as_arg(),
                    output.as_arg(),
                    (m as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            );
        }
        let TensorBuffer::Bf16(weight_buffer) = self.tensor(weight)? else {
            return Err(ExecutorError::InvalidPackage(format!(
                "{weight} is not a BF16 tensor"
            )));
        };
        if let Some(skinny) = &self.skinny_gemm
            && let Some(choice) = skinny.select(m, n, k)
        {
            let kname = choice.kernel_name().to_owned();
            return self.timed_on(
                &self.stream,
                || kname,
                || {
                    skinny.launch(
                        &self.stream,
                        choice,
                        input,
                        input_offset,
                        weight_buffer,
                        output,
                        m,
                        n,
                        k,
                    )
                },
            );
        }
        let (blas, workspace) = self.blas.as_ref().expect("cuBLAS loaded");
        self.timed_on(
            &self.stream,
            || "cublas_bf16_gemm".to_owned(),
            || {
                Ok(blas.gemm_bf16_with_offsets(
                    &self.stream,
                    workspace,
                    input,
                    weight_buffer,
                    output,
                    [input_offset, 0],
                    m,
                    n,
                    k,
                )?)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_on(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        self.gemm_on_workspace(
            stream,
            blas_workspace,
            input,
            weight,
            output,
            m,
            n,
            k,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_on_workspace(
        &self,
        stream: &Stream<'ctx>,
        blas_workspace: Option<&DeviceBuffer<'ctx, u8>>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        use_marlin_aux: bool,
    ) -> Result<(), ExecutorError> {
        if self.try_launch_int8_projection_on_workspace(
            stream,
            blas_workspace,
            input,
            0,
            weight,
            output,
            m,
            n,
            k,
            use_marlin_aux,
        )? {
            return Ok(());
        }
        // Per-family override (`--gemm-triton-ops`, see `gemm_family`).
        // Static per executor, so CUDA-graph buckets capture the same
        // choice as eager steps.
        let family = gemm_family(weight, self.timing_stamp.get().section);
        if gemm_use_triton(self.blas.is_some(), family, &self.gemm_triton_families) {
            let gdn_gemv =
                self.blas.is_some() && family == Some(GemmFamily::Gdn) && m <= GEMV_MAX_M;
            if gdn_gemv && (n, k) == (QKVZ_WIDTH as u32, HIDDEN_SIZE as u32) {
                let build = self.kernel_variant("bf16_gemm", "gemv_n32_k128_w4")?;
                return self.launch_spec_on(
                    stream,
                    "bf16_gemm",
                    build,
                    m,
                    m,
                    n,
                    &[
                        input.as_arg(),
                        self.tensor(weight)?.as_arg(),
                        output.as_arg(),
                        (m as i32).into(),
                        (n as i32).into(),
                        (k as i32).into(),
                    ],
                );
            }
            if gdn_gemv && (n, k) == (96, HIDDEN_SIZE as u32) {
                return self.launch_gdn_bf16_splitk(input, weight, output, m, n, k, true);
            }
            if gdn_gemv && (n, k) == (HIDDEN_SIZE as u32, 6144) {
                return self.launch_gdn_bf16_splitk(input, weight, output, m, n, k, false);
            }
            return self.launch_spec_on(
                stream,
                "bf16_gemm",
                &self.kernels["bf16_gemm"],
                m,
                m,
                n,
                &[
                    input.as_arg(),
                    self.tensor(weight)?.as_arg(),
                    output.as_arg(),
                    (m as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            );
        }
        // Validate exactly as `Blas::gemm_bf16` does, before any
        // rerouting: the Triton route below must not launch on a
        // non-BF16 or undersized buffer the cuBLAS path would reject.
        let TensorBuffer::Bf16(weight_buffer) = self.tensor(weight)? else {
            return Err(ExecutorError::InvalidPackage(format!(
                "{weight} is not a BF16 tensor"
            )));
        };
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch("GEMM dimensions must be nonzero").into());
        }
        for (what, actual, rows, cols) in [
            ("GEMM input", input.len(), m, k),
            ("GEMM weight", weight_buffer.len(), n, k),
            ("GEMM output", output.len(), m, n),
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
        // Wave Q2a (`--qwen-skinny-bf16`): zero-smem, zero-splitKreduce lossless BF16 GEMM
        // (`bf16_gemm_skinny_bf16_cuda` / `bf16_gemm_tc_reg_bf16_cuda`) for skinny decode M.
        if let Some(skinny) = &self.skinny_gemm
            && let Some(choice) = skinny.select(m, n, k)
        {
            let kname = choice.kernel_name().to_owned();
            return self.timed_on(
                stream,
                || kname,
                || skinny.launch(stream, choice, input, 0, weight_buffer, output, m, n, k),
            );
        }
        // Unit RRR Triton route: only GEMMs bound for cuBLASLt, only
        // the latency-bound shapes at decode M (docs/small-gemm.md).
        // Static per (executor, shape), and M is fixed per graph
        // bucket, so captured graphs freeze the same choice.
        if self.small_gemm == SmallGemm::Triton
            && small_gemm_triton_eligible(m, n, k)
            && small_gemm_partials_fit(m, n)
        {
            return self.launch_small_gemm_splitk(input, weight, output, m, n, k);
        }
        let (blas, default_workspace) = self.blas.as_ref().expect("cuBLAS loaded");
        let workspace = blas_workspace.unwrap_or(default_workspace);
        let weight = weight_buffer;
        self.timed_on(
            stream,
            || "cublas_bf16_gemm".to_owned(),
            || Ok(blas.gemm_bf16(stream, workspace, input, weight, output, m, n, k)?),
        )
    }

    fn kernel_variant(&self, kernel: &str, label: &str) -> Result<&KernelSpec, ExecutorError> {
        self.kernels[kernel]
            .variants
            .iter()
            .find(|variant| variant.name == label)
            .ok_or_else(|| ExecutorError::Manifest(format!("missing {kernel}/{label}")))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gdn_bf16_splitk(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        narrow: bool,
    ) -> Result<(), ExecutorError> {
        let partial = &self.kernels["bf16_gemv_splitk"];
        let reduce = &self.kernels["bf16_gemv_reduce"];
        let (partial, reduce) = if narrow {
            (
                self.kernel_variant("bf16_gemv_splitk", "splitk8_n16_k128_w4")?,
                self.kernel_variant("bf16_gemv_reduce", "splitk8")?,
            )
        } else {
            (partial, reduce)
        };
        self.launch_spec(
            "bf16_gemv_splitk",
            partial,
            m,
            1,
            n,
            &[
                input.as_arg(),
                self.tensor(weight)?.as_arg(),
                self.scratch.moe_splitk_partials.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        self.launch_spec(
            "bf16_gemv_reduce",
            reduce,
            m,
            1,
            n,
            &[
                self.scratch.moe_splitk_partials.as_arg(),
                output.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
            ],
        )
    }

    /// The Unit RRR small-M route: `bf16_small_gemm` writes FP32
    /// split-K partials (borrowing the MoE partials allocation, sized
    /// by [`small_gemm_partials_fit`]), then the `splitk8` reducer sums
    /// them in fixed split order, so the result is deterministic.
    fn launch_small_gemm_splitk(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &str,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        let reduce = self.kernel_variant("bf16_gemv_reduce", "splitk8")?;
        self.launch_spec(
            "bf16_small_gemm",
            &self.kernels["bf16_small_gemm"],
            m,
            1,
            n,
            &[
                input.as_arg(),
                self.tensor(weight)?.as_arg(),
                self.scratch.moe_splitk_partials.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        self.launch_spec(
            "bf16_gemv_reduce",
            reduce,
            m,
            1,
            n,
            &[
                self.scratch.moe_splitk_partials.as_arg(),
                output.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
            ],
        )
    }

    /// The W8A16 build the tuning table picks for this M, or the manifest default.
    fn w8a16_build(&self, m: u32) -> &KernelSpec {
        self.w8a16_build_for(QKVZ_WIDTH as u32, HIDDEN_SIZE as u32, m)
            .unwrap_or(&self.kernels["w8a16_gemm"])
    }

    /// The W8A16 build the tuning table picks for shape (n, k) at this M:
    /// the named variant, the manifest default for a `default` entry, or
    /// None when the table has no bucket for the shape.
    fn w8a16_build_for(&self, n: u32, k: u32, m: u32) -> Option<&KernelSpec> {
        let spec = &self.kernels["w8a16_gemm"];
        let lookup_m = m.min(*W8A16_TUNE_M.last().unwrap());
        let name = self.w8a16_tuning.as_ref()?.select(n, k, lookup_m)?;
        if name == DEFAULT_VARIANT {
            return Some(spec);
        }
        spec.variants.iter().find(|variant| variant.name == name)
    }

    fn moe_build(&self, name: &str, m: u32) -> &KernelSpec {
        let spec = &self.kernels[name];
        self.moe_tuning
            .as_ref()
            .and_then(|tuning| tuning.select(name, m))
            .and_then(|variant| spec.variants.iter().find(|build| build.name == variant))
            .unwrap_or(spec)
    }

    /// The finalize build paired with a `splitk*` partial build, if `build` is one.
    /// Load rejects a partial build without its `{label}_fin` partner.
    fn moe_finalize_build(&self, name: &str, build: &KernelSpec) -> Option<&KernelSpec> {
        if !build.name.starts_with("splitk") || build.name.ends_with("_fin") {
            return None;
        }
        let finalize = format!("{}_fin", build.name);
        self.kernels[name]
            .variants
            .iter()
            .find(|variant| variant.name == finalize)
    }

    /// Launches one expert projection. Split-K builds take their FP32 partials in the
    /// sorted-pairs argument slot (the caller picks that argument) and are followed by
    /// their finalize build with the same arguments.
    fn launch_moe_projection(
        &self,
        name: &str,
        build: &KernelSpec,
        m: u32,
        b: u32,
        n: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_spec(name, build, m, b, n, arguments)?;
        if let Some(finalize) = self.moe_finalize_build(name, build) {
            self.launch_spec(name, finalize, m, b, n, arguments)?;
        }
        Ok(())
    }

    /// Times every W8A16 build at each M on the real in_proj_qkvz shape and picks the fastest
    /// per M. Inputs are whatever the scratch buffers hold; only timing is measured.
    pub fn tune_w8a16(
        &self,
        m_values: &[u32],
        repetitions: usize,
    ) -> Result<W8a16Tuning, ExecutorError> {
        self.context.make_current()?;
        let max_m = self.max_flat_rows as u32;
        if repetitions == 0 || m_values.iter().any(|m| !(1..=max_m).contains(m)) {
            return Err(ExecutorError::InvalidBatch(format!(
                "tuning needs repetitions and M values in 1..={max_m}"
            )));
        }
        let mut tuning = W8a16Tuning::default();
        self.tune_w8a16_shape(
            &mut tuning,
            m_values,
            repetitions,
            QKVZ_WIDTH as u32,
            HIDDEN_SIZE as u32,
            &format!(
                "layers.{}.linear_attn.in_proj_qkvz.sm80_w8a16_q",
                self.layers[0]
            ),
            &format!(
                "layers.{}.linear_attn.in_proj_qkvz.sm80_w8a16_scale",
                self.layers[0]
            ),
            &self.scratch.attn_input,
            None,
            &self.scratch.qkvz,
        )?;
        if self.shared_int8 {
            // Only M <= GEMV_MAX_M ever dispatches to these shapes.
            let small: Vec<u32> = m_values
                .iter()
                .copied()
                .filter(|m| *m <= GEMV_MAX_M)
                .collect();
            let layer = self.layers[0];
            self.tune_w8a16_shape(
                &mut tuning,
                &small,
                repetitions,
                SHARED_GATE_UP_N as u32,
                HIDDEN_SIZE as u32,
                &format!("layers.{layer}.mlp.{SHARED_GATE_UP_Q}"),
                &format!("layers.{layer}.mlp.{SHARED_GATE_UP_SCALE}"),
                &self.scratch.attn_input,
                None,
                &self.scratch.shared_gate_up,
            )?;
            self.tune_w8a16_shape(
                &mut tuning,
                &small,
                repetitions,
                HIDDEN_SIZE as u32,
                SHARED_DOWN_K as u32,
                &format!("layers.{layer}.mlp.{SHARED_DOWN_Q}"),
                &format!("layers.{layer}.mlp.{SHARED_DOWN_SCALE}"),
                &self.scratch.shared_hidden,
                Some(&self.scratch.shared_gate_up),
                &self.scratch.shared_output,
            )?;
        }
        Ok(tuning)
    }

    /// One shape of `tune_w8a16`. The silu-fused build is only a candidate
    /// when `silu_input` is given (the shared-expert down shape, whose
    /// plain-build measurements exclude the silu_and_mul launch the
    /// executor adds for them; see docs/kernels-moe.md Unit WW).
    #[allow(clippy::too_many_arguments)]
    fn tune_w8a16_shape(
        &self,
        tuning: &mut W8a16Tuning,
        m_values: &[u32],
        repetitions: usize,
        n: u32,
        k: u32,
        q_name: &str,
        scale_name: &str,
        input: &DeviceBuffer<'ctx, u16>,
        silu_input: Option<&DeviceBuffer<'ctx, u16>>,
        output: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let spec = &self.kernels["w8a16_gemm"];
        for &m in m_values {
            let mut best: Option<(f64, &str)> = None;
            for build in std::iter::once(spec).chain(&spec.variants) {
                if m > GEMV_MAX_M && build.name.starts_with("gemv_") {
                    continue;
                }
                let fused_silu = build.name == W8A16_GEMV_SILU_VARIANT;
                if fused_silu && silu_input.is_none() {
                    continue;
                }
                let build_input = if fused_silu {
                    silu_input.expect("checked above")
                } else {
                    input
                };
                let launch = || {
                    self.launch_spec(
                        "w8a16_gemm",
                        build,
                        m,
                        1,
                        n,
                        &[
                            build_input.as_arg(),
                            self.tensor(q_name)?.as_arg(),
                            self.tensor(scale_name)?.as_arg(),
                            output.as_arg(),
                            (m as i32).into(),
                            (n as i32).into(),
                            (k as i32).into(),
                        ],
                    )
                };
                for _ in 0..3 {
                    launch()?;
                }
                self.timed_kernels.borrow_mut().clear();
                self.record_kernel_timing.set(true);
                let launched = (0..repetitions).try_for_each(|_| launch());
                self.record_kernel_timing.set(false);
                let timed = std::mem::take(&mut *self.timed_kernels.borrow_mut());
                launched?;
                self.stream.synchronize()?;
                let mut samples = timed
                    .iter()
                    .map(|kernel| Ok(f64::from(kernel.start.elapsed_time(&kernel.end)?) / 1000.0))
                    .collect::<Result<Vec<_>, CudaError>>()?;
                samples.sort_by(f64::total_cmp);
                let median = samples[samples.len() / 2];
                let variant = if std::ptr::eq(build, spec) {
                    DEFAULT_VARIANT
                } else {
                    build.name.as_str()
                };
                tuning.measurements.push(TuningMeasurement {
                    n,
                    k,
                    m,
                    variant: variant.to_owned(),
                    median_seconds: median,
                });
                if best.is_none_or(|(fastest, _)| median < fastest) {
                    best = Some((median, variant));
                }
            }
            let (_, variant) = best.expect("the default build is always measured");
            tuning.entries.push(TuningEntry {
                n,
                k,
                m_max: m,
                variant: variant.to_owned(),
            });
        }
        Ok(())
    }

    /// Times both expert projections with capture-derived routing on the first layer's real
    /// weights. Only kernel time is measured; correctness is checked by the E1 and capture gates.
    pub fn tune_moe(
        &self,
        m_values: &[u32],
        repetitions: usize,
        routing: &MoeTuningRouting,
    ) -> Result<MoeTuning, ExecutorError> {
        self.context.make_current()?;
        if self.marlin.is_some() {
            return Err(ExecutorError::Tuning(
                "MoE variant tuning is available only for the Triton backend".to_owned(),
            ));
        }
        if repetitions == 0 || m_values.iter().any(|m| !(1..=80).contains(m)) {
            return Err(ExecutorError::InvalidBatch(
                "MoE tuning needs repetitions and M values in 1..=80".to_owned(),
            ));
        }
        let mut tuning = MoeTuning::default();
        for &m in m_values {
            let pairs = m as usize * 10;
            let sampled = routing.ids_for_m(m);
            let mut ids = self.stream.allocate_pinned::<i32>(pairs)?;
            let mut weights = self.stream.allocate_pinned::<f32>(pairs)?;
            ids.as_mut_slice()?.copy_from_slice(&sampled);
            weights.as_mut_slice()?.fill(0.1);
            self.stream
                .copy_from_host_range(&ids, &self.scratch.router_ids, 0)?;
            self.stream
                .copy_from_host_range(&weights, &self.scratch.router_weights, 0)?;
            self.stream.record_event()?.synchronize()?;
            for name in ["nvfp4_gate_up", "nvfp4_down"] {
                let spec = &self.kernels[name];
                let mut best: Option<(f64, &str)> = None;
                for build in std::iter::once(spec).chain(&spec.variants) {
                    if build.name.ends_with("_fin") {
                        continue;
                    }
                    let grouped = build.name.starts_with("grouped_");
                    let splitk = build.name.starts_with("splitk");
                    let launch = || {
                        let prefix = format!("layers.{}.mlp.experts.", self.layers[0]);
                        if grouped {
                            self.launch(
                                "moe_align_block_size",
                                m,
                                1,
                                1,
                                &[
                                    self.scratch.router_ids.as_arg(),
                                    self.scratch.sorted_expert_pairs.as_arg(),
                                    self.scratch.expert_block_ids.as_arg(),
                                    self.scratch.expert_block_count.as_arg(),
                                    (m as i32).into(),
                                ],
                            )?;
                        }
                        let meta = if splitk {
                            self.scratch.moe_splitk_partials.as_arg()
                        } else {
                            self.scratch.sorted_expert_pairs.as_arg()
                        };
                        if name == "nvfp4_gate_up" {
                            self.launch_moe_projection(
                                name,
                                build,
                                m,
                                1,
                                1,
                                &[
                                    self.scratch.mlp_input.as_arg(),
                                    self.tensor(&(prefix.clone() + "w13_weight"))?.as_arg(),
                                    self.tensor(&(prefix.clone() + "w13_weight_scale"))?
                                        .as_arg(),
                                    self.tensor(&(prefix.clone() + "w13_weight_scale_2"))?
                                        .as_arg(),
                                    self.scratch.router_ids.as_arg(),
                                    self.scratch.expert_act.as_arg(),
                                    meta,
                                    self.scratch.expert_block_ids.as_arg(),
                                    self.scratch.expert_block_count.as_arg(),
                                    (m as i32).into(),
                                ],
                            )
                        } else {
                            self.launch_moe_projection(
                                name,
                                build,
                                m,
                                1,
                                1,
                                &[
                                    self.scratch.expert_act.as_arg(),
                                    self.tensor(&(prefix.clone() + "w2_weight"))?.as_arg(),
                                    self.tensor(&(prefix.clone() + "w2_weight_scale"))?.as_arg(),
                                    self.tensor(&(prefix.clone() + "w2_weight_scale_2"))?
                                        .as_arg(),
                                    self.scratch.router_weights.as_arg(),
                                    self.scratch.router_ids.as_arg(),
                                    self.scratch.expert_partial.as_arg(),
                                    meta,
                                    self.scratch.expert_block_ids.as_arg(),
                                    self.scratch.expert_block_count.as_arg(),
                                    (m as i32).into(),
                                ],
                            )
                        }
                    };
                    for _ in 0..3 {
                        launch()?;
                    }
                    self.timed_kernels.borrow_mut().clear();
                    self.record_kernel_timing.set(true);
                    let launched = (0..repetitions).try_for_each(|_| launch());
                    self.record_kernel_timing.set(false);
                    let timed = std::mem::take(&mut *self.timed_kernels.borrow_mut());
                    launched?;
                    self.stream.synchronize()?;
                    let launches_per_repetition = if grouped || splitk { 2 } else { 1 };
                    let mut samples = timed
                        .chunks(launches_per_repetition)
                        .map(|launches| {
                            launches.iter().try_fold(0.0, |seconds, kernel| {
                                Ok::<_, CudaError>(
                                    seconds
                                        + f64::from(kernel.start.elapsed_time(&kernel.end)?)
                                            / 1000.0,
                                )
                            })
                        })
                        .collect::<Result<Vec<_>, CudaError>>()?;
                    samples.sort_by(f64::total_cmp);
                    let median = samples[samples.len() / 2];
                    let variant = if std::ptr::eq(build, spec) {
                        DEFAULT_VARIANT
                    } else {
                        build.name.as_str()
                    };
                    tuning.measurements.push(MoeTuningMeasurement {
                        kernel: name.to_owned(),
                        m,
                        variant: variant.to_owned(),
                        median_seconds: median,
                    });
                    if best.is_none_or(|(fastest, _)| median < fastest) {
                        best = Some((median, variant));
                    }
                }
                let (_, variant) = best.expect("the default build is always measured");
                tuning.entries.push(MoeTuningEntry {
                    kernel: name.to_owned(),
                    m_max: m,
                    variant: variant.to_owned(),
                });
            }
        }
        Ok(tuning)
    }

    fn launch(
        &self,
        name: &str,
        m: u32,
        b: u32,
        n: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_spec(name, &self.kernels[name], m, b, n, arguments)
    }

    fn prefill_spec(&self, name: &str) -> Result<&KernelSpec, ExecutorError> {
        self.kernels[name]
            .variants
            .iter()
            .find(|variant| variant.name == "prefill")
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "{name} has no prefill build; rebuild the layer-0 and QSA kernel sets"
                ))
            })
    }

    fn launch_spec(
        &self,
        name: &str,
        spec: &KernelSpec,
        m: u32,
        b: u32,
        n: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_spec_on(&self.stream, name, spec, m, b, n, arguments)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_prep_overlap(
        &self,
        position: usize,
        layer: u32,
        aux: &MoeAuxStream<'ctx>,
        qk_op: (&str, u32, u32, u32, &[qsa::Operand]),
        prep_op: (&str, u32, u32, u32, &[qsa::Operand]),
    ) -> Result<(), ExecutorError> {
        self.launch_qsa_prep_overlap_with(position, layer, aux, qk_op, prep_op, false)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_prep_overlap_with(
        &self,
        position: usize,
        layer: u32,
        aux: &MoeAuxStream<'ctx>,
        qk_op: (&str, u32, u32, u32, &[qsa::Operand]),
        prep_op: (&str, u32, u32, u32, &[qsa::Operand]),
        extended_ring: bool,
    ) -> Result<(), ExecutorError> {
        self.launch_qsa_prep_overlap_for(position, layer, aux, qk_op, prep_op, extended_ring, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_prep_overlap_for(
        &self,
        position: usize,
        layer: u32,
        aux: &MoeAuxStream<'ctx>,
        qk_op: (&str, u32, u32, u32, &[qsa::Operand]),
        prep_op: (&str, u32, u32, u32, &[qsa::Operand]),
        extended_ring: bool,
        prefill: bool,
    ) -> Result<(), ExecutorError> {
        let (kernel, m, b, n, args) = qk_op;
        let (prep_kernel, prep_m, prep_b, prep_n, prep_args) = prep_op;
        // Resolve ALL tensors, QSA operands, kernel functions, and launch configs
        // for ALL kernels BEFORE forking `aux.stream` so no early `?` can bypass
        // `join_stream` during CUDA-graph capture.
        let qk_values = self.resolve_qsa_operands(position, layer, args)?;
        let prep_values = self.resolve_qsa_operands(position, layer, prep_args)?;
        let (qk_fn, qk_cfg, qk_full_args) =
            self.prepare_launch_spec(kernel, &self.kernels[kernel], m, b, n, &qk_values)?;
        let prep_spec = if prefill || extended_ring {
            self.prefill_spec(prep_kernel)?
        } else {
            &self.kernels[prep_kernel]
        };
        let (prep_fn, prep_cfg, prep_full_args) =
            self.prepare_launch_spec(prep_kernel, prep_spec, prep_m, prep_b, prep_n, &prep_values)?;
        let snap_prepared = if !prefill && extended_ring {
            let scratch = self.qsa.as_ref().expect("QSA scratch");
            let caches = self.states[position].qsa().expect("a QSA layer");
            let ring_snapshots = caches
                .ring_snapshots
                .as_ref()
                .expect("k8 QSA ring snapshots allocated");
            let snap_args = [
                scratch.qkv.as_arg(),
                self.scratch.token_request.as_arg(),
                self.scratch.query_starts.as_arg(),
                scratch.request_slot.as_arg(),
                ring_snapshots.as_arg(),
            ];
            Some(self.prepare_launch_spec(
                "qsa_ring_snapshot_k8",
                &self.kernels["qsa_ring_snapshot_k8"],
                prep_m,
                prep_b,
                1,
                &snap_args,
            )?)
        } else {
            None
        };
        self.stream.record_sync_event(&aux.fork_event)?;
        aux.stream.wait_sync_event(&aux.fork_event)?;
        let prep_result = aux
            .stream
            .launch(prep_fn, prep_cfg, &prep_full_args)
            .map_err(ExecutorError::from);
        let snap_result = match (&prep_result, &snap_prepared) {
            (Ok(()), Some((snap_fn, snap_cfg, snap_full_args))) => aux
                .stream
                .launch(snap_fn, *snap_cfg, snap_full_args)
                .map_err(ExecutorError::from),
            _ => Ok(()),
        };
        let qk_result = if prep_result.is_ok() && snap_result.is_ok() {
            self.stream
                .launch(qk_fn, qk_cfg, &qk_full_args)
                .map_err(ExecutorError::from)
        } else {
            Ok(())
        };
        // Always join `aux.stream` back onto `self.stream` even on error so CUDA
        // stream capture never leaves a dangling forked stream.
        let join_result = self.stream.join_stream(&aux.stream, &aux.join_event);
        prep_result?;
        snap_result?;
        qk_result?;
        join_result?;
        Ok(())
    }

    fn resolve_qsa_operands(
        &self,
        position: usize,
        layer: u32,
        args: &[qsa::Operand],
    ) -> Result<Vec<KernelArg<'ctx, '_>>, ExecutorError> {
        let mut values = Vec::with_capacity(args.len());
        for operand in args {
            values.push(match operand {
                qsa::Operand::Buffer(buffer) => self.qsa_operand(position, *buffer)?.arg(),
                qsa::Operand::Weight(suffix) => {
                    self.tensor(&format!("layers.{layer}.{suffix}"))?.as_arg()
                }
                qsa::Operand::I32(value) => (*value).into(),
                qsa::Operand::F32(value) => (*value).into(),
            });
        }
        Ok(values)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_launch_spec<'a, 'b>(
        &'a self,
        name: &str,
        spec: &KernelSpec,
        m: u32,
        b: u32,
        n: u32,
        arguments: &[KernelArg<'ctx, 'b>],
    ) -> Result<(&'a Function<'ctx>, LaunchConfig, Vec<KernelArg<'ctx, 'b>>), ExecutorError> {
        let expected = expected_arguments(name)
            .or_else(|| qsa_expected_arguments(name))
            .expect("validated kernel");
        if arguments.len() != expected.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        let grid = spec.grid.evaluate(GridVariables { m, b, n })?;
        let function = &self.functions[&spec.cubin];
        // Triton's trailing global/profile scratch pointers; the manifest guarantees both are unused.
        let mut with_hidden = Vec::with_capacity(arguments.len() + 2);
        with_hidden.extend(arguments.iter().cloned());
        with_hidden.extend([KernelArg::from(0u64), KernelArg::from(0u64)]);
        Ok((
            function,
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            with_hidden,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_spec_on(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        spec: &KernelSpec,
        m: u32,
        b: u32,
        n: u32,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let (function, config, with_hidden) =
            self.prepare_launch_spec(name, spec, m, b, n, arguments)?;
        let label = || {
            if spec.name == name {
                name.to_owned()
            } else {
                format!("{name}/{}", spec.name)
            }
        };
        self.timed_on(stream, label, || {
            Ok(stream.launch(function, config, &with_hidden)?)
        })
    }

    fn set_timing_layer(&self, layer: u32, layer_kind: &'static str) {
        self.timing_stamp.set(TimingStamp {
            section: perf::TimingSection::Hc,
            layer: Some(layer),
            layer_kind,
        });
    }

    fn set_timing_section(&self, section: perf::TimingSection) {
        let mut stamp = self.timing_stamp.get();
        stamp.section = section;
        self.timing_stamp.set(stamp);
    }

    fn timed(
        &self,
        name: impl FnOnce() -> String,
        enqueue: impl FnOnce() -> Result<(), ExecutorError>,
    ) -> Result<(), ExecutorError> {
        self.timed_on(&self.stream, name, enqueue)
    }

    fn timed_on(
        &self,
        stream: &Stream<'ctx>,
        name: impl FnOnce() -> String,
        enqueue: impl FnOnce() -> Result<(), ExecutorError>,
    ) -> Result<(), ExecutorError> {
        if !self.record_kernel_timing.get() {
            return enqueue();
        }
        let start = stream.record_event()?;
        enqueue()?;
        let end = stream.record_event()?;
        let name = name();
        let stamp = self.timing_stamp.get();
        let family = if stamp.section == perf::TimingSection::Other {
            perf::classify_kernel(&name)
        } else {
            stamp.section.family()
        };
        self.timed_kernels.borrow_mut().push(TimedKernel {
            name,
            family,
            layer: stamp.layer,
            layer_kind: stamp.layer_kind,
            start,
            end,
        });
        Ok(())
    }

    fn tensor(&self, name: &str) -> Result<&TensorBuffer<'ctx>, ExecutorError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ExecutorError::MissingTensor(name.to_owned()))
    }

    fn collect_outputs(&self, batch: &[DecodeRequest]) -> Result<StepOutput, ExecutorError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for (position, &layer) in self.layers.iter().enumerate() {
            let pool = &self.states[position];
            let ple = self.ple.as_ref().filter(|ple| ple.position == position);
            let mut requests = Vec::with_capacity(batch.len());
            for decode in batch {
                let slot_index = decode.request.slot_index();
                let slot_position = self.slots[slot_index].position;
                let token_count = decode.token_count();
                let mut snapshots = Vec::with_capacity(token_count);
                for token in 0..token_count {
                    let compact = self.scratch.output_compact[slot_index][token];
                    let output = position * self.max_flat_rows + compact;
                    let mut snapshot = StateSnapshot {
                        streams_bf16: read_range(
                            &self.stream,
                            &self.scratch.output_streams,
                            output * HC_WIDTH,
                            HC_WIDTH,
                        )?,
                        pending_block_bf16: read_range(
                            &self.stream,
                            &self.scratch.output_pending_block,
                            output * HIDDEN_SIZE,
                            HIDDEN_SIZE,
                        )?,
                        pending_injection_bf16: read_range(
                            &self.stream,
                            &self.scratch.output_pending_injection,
                            output * HC_STREAMS,
                            HC_STREAMS,
                        )?,
                        conv_history_bf16: Vec::new(),
                        recurrent_f32: Vec::new(),
                        position: slot_position + token as i64 + 1,
                        ple_conv_history_bf16: match ple {
                            Some(ple) => read_range(
                                &self.stream,
                                &ple.snapshots,
                                (slot_index * self.decode_slot_stride + token) * PLE_STATE_ELEMENTS,
                                PLE_STATE_ELEMENTS,
                            )?,
                            None => Vec::new(),
                        },
                        ..StateSnapshot::default()
                    };
                    match pool {
                        LayerPools::Gdn(pool) => {
                            snapshot.conv_history_bf16 = read_range(
                                &self.stream,
                                &pool.conv_snapshots,
                                (slot_index * self.decode_slot_stride + token)
                                    * CONV_HISTORY_ELEMENTS,
                                CONV_HISTORY_ELEMENTS,
                            )?;
                            let recurrent_row = if let Some(shared_base) =
                                self.c1_shared_recurrent_base
                                && token >= MAX_TOKENS
                            {
                                shared_base + (token - MAX_TOKENS)
                            } else {
                                1 + slot_index * self.recurrent_slot_stride + token
                            };
                            snapshot.recurrent_f32 = read_range(
                                &self.stream,
                                &pool.recurrent,
                                recurrent_row * RECURRENT_STATE_ELEMENTS,
                                RECURRENT_STATE_ELEMENTS,
                            )?;
                        }
                        LayerPools::Qsa(caches) => {
                            let scratch = self.qsa.as_ref().expect("QSA scratch");
                            let row = slot_index * scratch.max_context
                                + (slot_position + 1) as usize
                                + token;
                            snapshot.qsa_gated_bf16 = read_range(
                                &self.stream,
                                &caches.gated,
                                compact * qsa::ATTENTION_WIDTH,
                                qsa::ATTENTION_WIDTH,
                            )?;
                            snapshot.qsa_selection = read_range(
                                &self.stream,
                                &caches.selection,
                                compact * SELECTION_STRIDE,
                                SELECTION_STRIDE,
                            )?;
                            let visible = (row % scratch.max_context + 1) / COMPRESS_RATIO;
                            if visible > qsa::BLOCK_TOPK {
                                snapshot.qsa_scores = read_range(
                                    &self.stream,
                                    &caches.scores,
                                    compact * (scratch.max_context / COMPRESS_RATIO),
                                    visible,
                                )?;
                            }
                            snapshot.qsa_key_bf16 =
                                read_range(&self.stream, &caches.key, row * QSA_ROW, QSA_ROW)?;
                            snapshot.qsa_value_bf16 =
                                read_range(&self.stream, &caches.value, row * QSA_ROW, QSA_ROW)?;
                        }
                    }
                    snapshots.push(snapshot);
                }
                let mut router_indices = Vec::with_capacity(token_count * 10);
                let mut router_weights = Vec::with_capacity(token_count * 10);
                let mut router_logits = Vec::new();
                let mut moe_input_bf16 = Vec::new();
                for token in 0..token_count {
                    let history = position * self.max_flat_rows
                        + self.scratch.output_compact[slot_index][token];
                    router_indices.extend(read_range(
                        &self.stream,
                        &self.scratch.router_ids_history,
                        history * 10,
                        10,
                    )?);
                    router_weights.extend(read_range(
                        &self.stream,
                        &self.scratch.router_weights_history,
                        history * 10,
                        10,
                    )?);
                    if self.scratch.diagnostics {
                        router_logits.extend(
                            read_range(
                                &self.stream,
                                &self.scratch.router_logits[position],
                                self.scratch.output_compact[slot_index][token] * 512,
                                512,
                            )?
                            .into_iter()
                            .map(e1::bf16_to_f32),
                        );
                        moe_input_bf16.extend(read_range(
                            &self.stream,
                            &self.scratch.moe_input_history,
                            history * HIDDEN_SIZE,
                            HIDDEN_SIZE,
                        )?);
                    }
                }
                requests.push(RequestOutput {
                    request: decode.request,
                    snapshots,
                    router_indices,
                    router_weights,
                    router_logits,
                    moe_input_bf16,
                });
            }
            layers.push(LayerStepOutput { layer, requests });
        }
        let mut head = Vec::new();
        if self.head_active() {
            // A pruned drafter's logits rows are pruned-width (Unit XX).
            let head_rows = self.head_vocab_rows();
            for decode in batch {
                let slot_index = decode.request.slot_index();
                let token_count = decode.token_count();
                let mut sample_bf16 = Vec::with_capacity(token_count * HIDDEN_SIZE);
                let mut logits_bf16 = Vec::with_capacity(token_count * head_rows);
                let mut argmax = Vec::with_capacity(token_count);
                let mut multi_bf16 = Vec::new();
                for token in 0..token_count {
                    let compact = self.scratch.output_compact[slot_index][token];
                    sample_bf16.extend(read_range(
                        &self.stream,
                        &self.scratch.head_sample,
                        compact * HIDDEN_SIZE,
                        HIDDEN_SIZE,
                    )?);
                    logits_bf16.extend(read_range(
                        &self.stream,
                        &self.scratch.head_logits,
                        compact * head_rows,
                        head_rows,
                    )?);
                    argmax.extend(read_range(
                        &self.stream,
                        &self.scratch.head_argmax,
                        compact,
                        1,
                    )?);
                    if self.wants_multi() {
                        multi_bf16.extend(read_range(
                            &self.stream,
                            &self.scratch.streams_a,
                            compact * HC_WIDTH,
                            HC_WIDTH,
                        )?);
                    }
                }
                head.push(RequestHeadOutput {
                    request: decode.request,
                    sample_bf16,
                    logits_bf16,
                    argmax,
                    multi_bf16,
                });
            }
        }
        Ok(StepOutput { layers, head })
    }

    pub fn commit(&mut self, request: Request, accepted: usize) -> Result<(), ExecutorError> {
        self.commit_many(&[(request, accepted)])
    }

    /// Commits independent pending steps. Every entry is validated before
    /// any state changes. One `gdn_restore_conv` launch per GDN pool restores
    /// the convolution history of all decode entries. Nothing here waits for
    /// the device, because the stream orders the restores ahead of the next
    /// step that reads the state.
    pub fn commit_many(&mut self, commits: &[(Request, usize)]) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        // Nibble i of the two launch scalars holds restore i's slot and accepted row.
        const _: () = assert!(MAX_REQUESTS <= 16 && MAX_EXTENDED_TOKENS <= 16);
        let (mut restores, mut slots, mut accepted_rows) = (0u32, 0u64, 0u64);
        let (mut qsa_restores, mut qsa_packs) = (0u32, [0u64; 4]);
        for (index, &(request, accepted)) in commits.iter().enumerate() {
            if commits[..index]
                .iter()
                .any(|(earlier, _)| *earlier == request)
            {
                return Err(ExecutorError::InvalidBatch(
                    "commit_many cannot contain a request twice".to_owned(),
                ));
            }
            let slot = self.validate_commit(request, accepted)?;
            // QSA caches are position-indexed and need no restore (see QsaCaches),
            // except extended-ring (>5 decode tokens) snapshots below.
            // Prefill's causal-convolution build already wrote the final committed state.
            if !self.slots[slot].pending_kind()?.is_prefill() {
                slots |= (slot as u64) << (4 * restores);
                accepted_rows |= (accepted as u64) << (4 * restores);
                restores += 1;
                if self.slots[slot].used_qsa_ring_snapshot {
                    let first_pos = (self.slots[slot].position + 1) as usize;
                    let last_pos = first_pos + accepted;
                    let rem = (last_pos + 1) % COMPRESS_RATIO;
                    if rem > 0 {
                        let start_k = (accepted + 1).saturating_sub(rem);
                        let count = (accepted + 1) - start_k;
                        let start_ring = (first_pos + start_k) % RING;
                        let lane = (slot as u64)
                            | ((start_k as u64) << 4)
                            | ((count as u64) << 8)
                            | ((start_ring as u64) << 11);
                        let q_idx = qsa_restores as usize;
                        qsa_packs[q_idx >> 2] |= lane << (16 * (q_idx & 3));
                        qsa_restores += 1;
                    }
                }
            }
        }
        let mut qsa_ring_batched = false;
        if let (Some(gdn_cuda), Some(tables)) = (self.gdn_cuda.as_ref(), self.batch_commit.as_ref())
        {
            let active_gdn_layers = if restores > 0 {
                tables.num_gdn_layers as u32
            } else {
                0
            };
            let active_qsa_layers = if qsa_restores > 0 {
                tables.num_qsa_layers as u32
            } else {
                0
            };
            if (active_gdn_layers > 0 && restores > 0)
                || (active_qsa_layers > 0 && qsa_restores > 0)
            {
                let gdn_snap_arg = tables
                    .gdn_snap_ptrs
                    .as_ref()
                    .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
                let gdn_conv_arg = tables
                    .gdn_conv_ptrs
                    .as_ref()
                    .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
                let qsa_snap_arg = tables
                    .qsa_snap_ptrs
                    .as_ref()
                    .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
                let qsa_ring_arg = tables
                    .qsa_ring_ptrs
                    .as_ref()
                    .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
                let args = [
                    gdn_snap_arg,
                    gdn_conv_arg,
                    qsa_snap_arg,
                    qsa_ring_arg,
                    slots.into(),
                    accepted_rows.into(),
                    qsa_packs[0].into(),
                    qsa_packs[1].into(),
                    qsa_packs[2].into(),
                    qsa_packs[3].into(),
                    (active_gdn_layers as i32).into(),
                    (restores as i32).into(),
                    (active_qsa_layers as i32).into(),
                    (qsa_restores as i32).into(),
                    (self.decode_slot_stride as i32).into(),
                ];
                gdn_cuda.launch_batch_commit_restore(
                    &self.stream,
                    active_gdn_layers,
                    restores,
                    active_qsa_layers,
                    qsa_restores,
                    &args,
                )?;
                qsa_ring_batched = active_qsa_layers > 0 && qsa_restores > 0;
            }
        } else if restores > 0 {
            let restore_kernel = if self.decode_slot_stride > MAX_TOKENS {
                "gdn_restore_conv_k8"
            } else {
                "gdn_restore_conv"
            };
            for pool in self.states.iter().filter_map(LayerPools::gdn) {
                self.launch(
                    restore_kernel,
                    1,
                    restores,
                    1,
                    &[
                        pool.conv_snapshots.as_arg(),
                        pool.conv.as_arg(),
                        slots.into(),
                        accepted_rows.into(),
                    ],
                )?;
            }
        }
        for &(request, accepted) in commits {
            self.commit_state_inner(request, accepted, qsa_ring_batched)?;
        }
        Ok(())
    }

    fn validate_commit(&self, request: Request, accepted: usize) -> Result<usize, ExecutorError> {
        let index = self.validate_request(request)?;
        if !self.slots[index].is_pending() {
            return Err(ExecutorError::NoStep);
        }
        let token_count = self.scratch.output_tokens[index];
        if accepted >= token_count {
            return Err(ExecutorError::InvalidAcceptance {
                maximum: token_count - 1,
            });
        }
        // Prefill writes only the final state, so it can only commit the whole chunk.
        if self.slots[index].pending_kind()?.is_prefill() && accepted != token_count - 1 {
            return Err(ExecutorError::InvalidAcceptance {
                maximum: token_count - 1,
            });
        }
        Ok(index)
    }

    fn commit_state_inner(
        &mut self,
        request: Request,
        accepted: usize,
        qsa_ring_already_restored: bool,
    ) -> Result<(), ExecutorError> {
        let index = self.validate_commit(request, accepted)?;
        let prefill = self.slots[index].pending_kind()?.is_prefill();
        if let Some(ple) = &self.ple {
            let snapshot = if prefill { 0 } else { accepted };
            self.stream.copy_device_range(
                &ple.snapshots,
                (index * self.decode_slot_stride + snapshot) * PLE_STATE_ELEMENTS,
                &ple.state,
                (index + 1) * PLE_STATE_ELEMENTS,
                PLE_STATE_ELEMENTS,
            )?;
            let slot = &mut self.slots[index];
            let context = ple
                .host
                .hash
                .advance(&slot.ngram_context, &slot.step_tokens[..=accepted]);
            slot.ngram_context.copy_from_slice(&context);
        }
        if !prefill && self.slots[index].used_qsa_ring_snapshot {
            let first_pos = (self.slots[index].position + 1) as usize;
            let last_pos = first_pos + accepted;
            let rem = (last_pos + 1) % COMPRESS_RATIO;
            if rem > 0 {
                if !qsa_ring_already_restored {
                    let start_k = (accepted + 1).saturating_sub(rem);
                    for caches in self.states.iter().filter_map(LayerPools::qsa) {
                        let snapshots = caches
                            .ring_snapshots
                            .as_ref()
                            .expect("k8 QSA ring snapshots allocated");
                        for k in start_k..=accepted {
                            let pos = first_pos + k;
                            let src = (index * self.decode_slot_stride + k) * INDEX_DIM;
                            let dst = (index * RING + (pos % RING)) * INDEX_DIM;
                            self.stream.copy_device_range(
                                snapshots,
                                src,
                                &caches.ring,
                                dst,
                                INDEX_DIM,
                            )?;
                        }
                    }
                }
                self.slots[index].qsa_ring_max_written =
                    self.slots[index].qsa_ring_max_written.max(last_pos as i64);
            }
        }
        let zero_copy_shared = self.fast_commit
            && self.c1_shared_recurrent_base.is_some()
            && !prefill
            && accepted >= MAX_TOKENS;
        if let Some(shared_base) = self.c1_shared_recurrent_base
            && !prefill
            && accepted >= MAX_TOKENS
            && !zero_copy_shared
        {
            let src = (shared_base + (accepted - MAX_TOKENS)) * RECURRENT_STATE_ELEMENTS;
            let dst = (1 + index * MAX_TOKENS) * RECURRENT_STATE_ELEMENTS;
            for pool in self.states.iter().filter_map(LayerPools::gdn) {
                self.stream.copy_device_range(
                    &pool.recurrent,
                    src,
                    &pool.recurrent,
                    dst,
                    RECURRENT_STATE_ELEMENTS,
                )?;
            }
        }
        let slot = &mut self.slots[index];
        slot.used_qsa_ring_snapshot = false;
        slot.uses_c1_shared_recurrent = false;
        // The sampler counts the reply tokens among them; a prefill chunk has none.
        if let Some(sampler) = &mut self.samplers[index] {
            sampler.commit(&slot.step_tokens[..=accepted], (slot.position + 1) as u64);
        }
        if self.gdn_delta_replay && !prefill {
            let base_row = slot.delta_step_base_row;
            let ping_row = 1 + index * self.recurrent_slot_stride;
            let next_dst_row = if base_row == ping_row {
                ping_row + 1
            } else {
                ping_row
            };
            let read_bank = slot.delta_step_write_bank;
            let accepted_len = (accepted + 1) as u8;
            let mut path_packed = 0u32;
            for j in 0..accepted_len {
                path_packed |= u32::from(j) << (4 * j);
            }
            slot.delta_pending = Some(GdnDeltaPending {
                base_row,
                dst_row: next_dst_row,
                read_bank,
                accepted_len,
                path_packed,
            });
            slot.delta_write_bank = read_bank ^ 1;
            slot.recurrent_index = next_dst_row - ping_row;
        } else {
            if self.gdn_delta_replay {
                slot.delta_pending = None;
            }
            slot.recurrent_index = if prefill
                || (self.c1_shared_recurrent_base.is_some()
                    && accepted >= MAX_TOKENS
                    && !zero_copy_shared)
            {
                0
            } else {
                accepted
            };
        }
        slot.position += accepted as i64 + 1;
        slot.finish_step()
    }

    /// Opt-in MTP tree speculation configuration (`default = disabled`).
    pub fn mtp_tree_config(&self) -> MtpTreeConfig {
        self.mtp_tree
    }

    /// Current sampling settings for `request` (or `None` when greedy).
    pub(crate) fn slot_sampling(&self, request: Request) -> Option<sample::Sampling> {
        let index = request.slot_index();
        self.samplers
            .get(index)
            .and_then(|s| s.as_ref().map(|slot| slot.sampling()))
            .copied()
    }

    pub(crate) fn draft_confidence_enabled(&self) -> bool {
        self.draft_confidence
    }

    /// Configured QSA `max_context` (or `None` if this rank has no QSA layers).
    pub fn max_context_limit(&self) -> Option<usize> {
        self.qsa.as_ref().map(|qsa| qsa.max_context)
    }

    /// Returns the last-step top-k candidate `(logits, token_ids)` for `row` after applying
    /// pruned-draft-vocab ID remapping (when `mtp_head` + `--draft-vocab` is active).
    pub(crate) fn last_topk_candidates(
        &self,
        row: usize,
    ) -> Result<(Vec<f32>, Vec<i32>), ExecutorError> {
        let topk = self.topk.as_ref().ok_or_else(|| {
            ExecutorError::InvalidBatch(
                "last_topk_candidates requires a prior lm_topk step".to_owned(),
            )
        })?;
        let start = row * sample::TOP_K_MAX;
        let end = start + sample::TOP_K_MAX;
        let logits = &topk.host_logits.as_slice()?[start..end];
        let ids = &topk.host_ids.as_slice()?[start..end];
        Ok(self.draft_candidates(logits, ids))
    }

    fn validate_tree_step(
        &self,
        request: &DecodeRequest,
        tree: &TreeSpec,
    ) -> Result<(), ExecutorError> {
        if !self.mtp_tree.enabled || self.tree_scratch.is_none() {
            return Err(ExecutorError::Manifest(
                "tree speculation step requires --mtp-tree enabled at executor load".to_owned(),
            ));
        }
        if request.token_count() != tree.len {
            return Err(ExecutorError::InvalidBatch(format!(
                "tree step token count {} does not match TreeSpec::len {}",
                request.token_count(),
                tree.len
            )));
        }
        let slot_index = self.validate_request(request.request)?;
        if let Some(qsa) = &self.qsa {
            let base_len = self.slots[slot_index].position + 1;
            if base_len + tree.len as i64 > qsa.max_context as i64 {
                return Err(ExecutorError::InvalidBatch(format!(
                    "tree step exceeds max_context {} at position {}",
                    qsa.max_context,
                    base_len + tree.len as i64 - 1
                )));
            }
        }
        Ok(())
    }

    /// Solo (`batch == 1`) Rank-0/full tree verify step returning host payload.
    pub fn step_generation_tree_timed(
        &mut self,
        request: DecodeRequest,
        tree: TreeSpec,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.validate_tree_step(&request, &tree)?;
        self.active_tree_step.set(Some(tree));
        let res = self.step_generation_inner(&[request], true, true, StepKind::GenerationDecode);
        self.active_tree_step.set(None);
        res
    }

    /// Solo (`batch == 1`) Rank-0 tree verify step keeping PP payload on device for peer copy.
    pub fn step_generation_tree_timed_keep_payload(
        &mut self,
        request: DecodeRequest,
        tree: TreeSpec,
    ) -> Result<(GenerationStepOutput, StepTiming), ExecutorError> {
        self.validate_tree_step(&request, &tree)?;
        self.active_tree_step.set(Some(tree));
        let res = self.step_generation_inner(&[request], false, true, StepKind::GenerationDecode);
        self.active_tree_step.set(None);
        res
    }

    /// Solo (`batch == 1`) Rank-1 tree verify step keeping pre-mixer `streams_a` on device and
    /// performing exact 100% lossless Greedy or Sampled (Without-Replacement) tree verification.
    pub fn step_generation_tree_verify_keep_multi(
        &mut self,
        request: DecodeRequest,
        tree: TreeSpec,
        proposals: Option<&TreeProposals>,
    ) -> Result<(TreeVerifyOutcome, StepTiming), ExecutorError> {
        self.validate_tree_step(&request, &tree)?;
        let slot_index = request.request.slot_index();
        let base_position = (self.slots[slot_index].position + 1) as u64;
        let step_tokens: Vec<i32> = request.token_ids.iter().map(|&id| id as i32).collect();

        self.active_tree_step.set(Some(tree));
        let step_res =
            self.step_generation_inner(&[request], true, false, StepKind::GenerationDecode);
        let presence_already_applied = self.last_step_presence_applied.get();
        self.active_tree_step.set(None);
        let (output, timing) = step_res?;
        let argmax = &output.requests[0].argmax;

        let outcome = if let Some(sampler) = self.samplers[slot_index].as_ref() {
            if sampler.sampling().is_greedy() {
                tree_spec::verify_tree_greedy(&tree, &step_tokens, argmax)
            } else {
                let topk = self.topk.as_ref().ok_or_else(|| {
                    ExecutorError::InvalidBatch(
                        "sampled tree verify requires lm_topk outputs".to_owned(),
                    )
                })?;
                let total = tree.len * sample::TOP_K_MAX;
                let logits = &topk.host_logits.as_slice()?[..total];
                let ids = &topk.host_ids.as_slice()?[..total];
                tree_spec::verify_tree_sampled(
                    &tree,
                    &step_tokens,
                    base_position,
                    logits,
                    ids,
                    argmax,
                    sample::TOP_K_MAX,
                    proposals,
                    sampler,
                    presence_already_applied,
                )
            }
        } else {
            tree_spec::verify_tree_greedy(&tree, &step_tokens, argmax)
        };
        Ok((outcome, timing))
    }

    /// Layer-48 (`mtp_head`) parallel-frontier step for one depth level of tree drafting.
    /// Places each frontier node `u` at physical cache slot `base_len + (u - 1)`, attends to
    /// committed prefix `0..base_len` plus its tree ancestors, downloads per-node `(argmax,
    /// topk_candidates, multi_bf16)`, and aborts the pending step so `slot.position` remains
    /// cleanly at `base_len - 1` (zero ring or compressed writes).
    pub(crate) fn step_mtp_tree_frontier(
        &mut self,
        request: DecodeRequest,
        tree: &TreeSpec,
        frontier_nodes: &[usize],
        base_len: i32,
    ) -> Result<(Vec<i32>, Vec<(Vec<f32>, Vec<i32>)>, Vec<u16>), ExecutorError> {
        if !self.mtp_head || !self.mtp_tree.enabled || self.tree_scratch.is_none() {
            return Err(ExecutorError::Manifest(
                "step_mtp_tree_frontier requires mtp_head with --mtp-tree enabled".to_owned(),
            ));
        }
        if frontier_nodes.is_empty() || request.token_count() != frontier_nodes.len() {
            return Err(ExecutorError::InvalidBatch(format!(
                "frontier token count {} does not match frontier_nodes {}",
                request.token_count(),
                frontier_nodes.len()
            )));
        }
        let req_handle = request.request;
        let slot_index = self.validate_request(req_handle)?;
        if let Some(qsa) = &self.qsa
            && base_len + tree.len as i32 > qsa.max_context as i32
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "frontier tree step exceeds max_context {} at position {}",
                qsa.max_context,
                base_len + tree.len as i32 - 1
            )));
        }
        let prev_conf = self.draft_confidence;
        self.set_draft_confidence(true)?;
        self.active_tree_step.set(Some(*tree));
        *self.active_frontier_override.borrow_mut() =
            Some((*tree, frontier_nodes.to_vec(), base_len));
        let step_res =
            self.step_generation_inner(&[request], true, true, StepKind::GenerationDecode);
        *self.active_frontier_override.borrow_mut() = None;
        self.active_tree_step.set(None);
        let _ = self.set_draft_confidence(prev_conf);

        // Always abort pending slot state so Layer 48 stays at `base_len - 1`.
        if self.slots[slot_index].is_pending() {
            let _ = self.slots[slot_index].abort_step();
        }
        let (output, _timing) = step_res?;
        let req_out = &output.requests[0];
        let mut cands = Vec::with_capacity(frontier_nodes.len());
        for row in 0..frontier_nodes.len() {
            cands.push(self.last_topk_candidates(row)?);
        }
        Ok((req_out.argmax.clone(), cands, req_out.multi_bf16.clone()))
    }

    /// Commits a pending solo tree verify step along `accepted_path = [0, n_1, ..., accepted_node]`.
    /// Restores GDN conv & PLE snapshots from `accepted_node`, compacts QSA KV + commits closed
    /// compressed blocks + open-group ring entries (and optionally compacts Rank-1 `streams_a`
    /// in-place when `compact_streams == true`), flips `slot.recurrent_index = accepted_node`,
    /// advances `ngram_context` & `SlotSampler` along `accepted_path` tokens, and advances
    /// `slot.position += accepted_path.len()`.
    pub fn commit_tree(
        &mut self,
        request: Request,
        accepted_path: &[usize],
        compact_streams: bool,
    ) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        if accepted_path.is_empty() || accepted_path[0] != 0 {
            return Err(ExecutorError::InvalidBatch(
                "commit_tree requires non-empty accepted_path starting at root node 0".to_owned(),
            ));
        }
        let accepted_node = *accepted_path.last().expect("non-empty path");
        let index = self.validate_commit(request, accepted_node)?;
        let tree = self.slots[index].active_tree.ok_or_else(|| {
            ExecutorError::InvalidBatch("commit_tree called on a non-tree pending step".to_owned())
        })?;
        let expected_path = tree.path_to(accepted_node);
        if accepted_path != expected_path.as_slice() {
            return Err(ExecutorError::InvalidBatch(format!(
                "commit_tree accepted_path {accepted_path:?} does not match tree path {expected_path:?}"
            )));
        }
        let accepted_len = accepted_path.len();
        let base_len = (self.slots[index].position + 1) as i32;
        let path_packed = TreeSpec::pack_path(accepted_path);

        // 1. GDN conv snapshot restore from `accepted_node` (qsa_restores = 0; QSA handled below).
        let gdn_slots = index as u64;
        let gdn_accepted = accepted_node as u64;
        if let (Some(gdn_cuda), Some(tables)) = (self.gdn_cuda.as_ref(), self.batch_commit.as_ref())
            && tables.num_gdn_layers > 0
        {
            let gdn_snap_arg = tables
                .gdn_snap_ptrs
                .as_ref()
                .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
            let gdn_conv_arg = tables
                .gdn_conv_ptrs
                .as_ref()
                .map_or_else(|| KernelArg::from(0u64), |buf| buf.as_arg());
            let args = [
                gdn_snap_arg,
                gdn_conv_arg,
                KernelArg::from(0u64),
                KernelArg::from(0u64),
                gdn_slots.into(),
                gdn_accepted.into(),
                0u64.into(),
                0u64.into(),
                0u64.into(),
                0u64.into(),
                (tables.num_gdn_layers as i32).into(),
                1_i32.into(),
                0_i32.into(),
                0_i32.into(),
                (self.decode_slot_stride as i32).into(),
            ];
            gdn_cuda.launch_batch_commit_restore(
                &self.stream,
                tables.num_gdn_layers as u32,
                1,
                0,
                0,
                &args,
            )?;
        } else {
            let restore_kernel = if self.decode_slot_stride > MAX_TOKENS {
                "gdn_restore_conv_k8"
            } else {
                "gdn_restore_conv"
            };
            for pool in self.states.iter().filter_map(LayerPools::gdn) {
                self.launch(
                    restore_kernel,
                    1,
                    1,
                    1,
                    &[
                        pool.conv_snapshots.as_arg(),
                        pool.conv.as_arg(),
                        gdn_slots.into(),
                        gdn_accepted.into(),
                    ],
                )?;
            }
        }

        // 2. QSA KV + compressed + ring commit compaction (+ optional Rank-1 streams_a compact).
        let need_streams_compact = compact_streams
            && accepted_path
                .iter()
                .enumerate()
                .any(|(step, &node)| node != step);
        if let (Some(qsa_cuda), Some(tables)) = (self.qsa_cuda.as_ref(), self.tree_commit.as_ref())
        {
            let num_qsa = tables.num_qsa_layers as u32;
            let do_streams = need_streams_compact;
            let blocks_y = num_qsa + u32::from(do_streams);
            if blocks_y > 0 {
                let page_stride = self
                    .qsa
                    .as_ref()
                    .map_or(0, |q| (q.max_context / PAGE) as i32);
                fn arg_or_null<'a, 'b>(
                    buf: Option<&'b DeviceBuffer<'a, u64>>,
                ) -> KernelArg<'a, 'b> {
                    buf.map_or_else(|| KernelArg::from(0u64), |b| b.as_arg())
                }
                let args = [
                    arg_or_null(tables.k_cache_ptrs.as_ref()),
                    arg_or_null(tables.v_cache_ptrs.as_ref()),
                    arg_or_null(tables.comp_cache_ptrs.as_ref()),
                    arg_or_null(tables.tree_comp_ptrs.as_ref()),
                    arg_or_null(tables.ring_snap_ptrs.as_ref()),
                    arg_or_null(tables.ring_cache_ptrs.as_ref()),
                    self.scratch.streams_a.as_arg(),
                    path_packed.into(),
                    (index as i32).into(),
                    base_len.into(),
                    (accepted_len as i32).into(),
                    (self.decode_slot_stride as i32).into(),
                    page_stride.into(),
                    (num_qsa as i32).into(),
                    i32::from(do_streams).into(),
                ];
                qsa_cuda.launch_tree_commit_compact(&self.stream, blocks_y, &args)?;
                if do_streams {
                    // Order the separate Layer-48 drafter stream after `streams_a` compaction
                    // on secondary-branch hits without stalling the host CPU when a reusable
                    // GPU-1 SyncEvent is available.
                    if let Some(ev) = &self.tree_streams_compact_event {
                        self.stream.record_sync_event(ev)?;
                        self.tree_streams_compact_pending.set(true);
                    } else {
                        self.stream.synchronize()?;
                    }
                }
            }
            let last_pos = base_len as i64 + accepted_len as i64 - 1;
            self.slots[index].qsa_ring_max_written =
                self.slots[index].qsa_ring_max_written.max(last_pos);
        }

        // 3. PLE snapshot restore from `accepted_node` + branch-ordered n-gram context advance.
        let path_tokens: Vec<i64> = accepted_path
            .iter()
            .map(|&n| self.slots[index].step_tokens[n])
            .collect();
        if let Some(ple) = &self.ple {
            self.stream.copy_device_range(
                &ple.snapshots,
                (index * self.decode_slot_stride + accepted_node) * PLE_STATE_ELEMENTS,
                &ple.state,
                (index + 1) * PLE_STATE_ELEMENTS,
                PLE_STATE_ELEMENTS,
            )?;
            let slot = &mut self.slots[index];
            let context = ple.host.hash.advance(&slot.ngram_context, &path_tokens);
            slot.ngram_context.copy_from_slice(&context);
        }

        // 4. GDN recurrent state O(1) index flip (or shared->private copy if !fast_commit).
        let zero_copy_shared = self.fast_commit
            && self.c1_shared_recurrent_base.is_some()
            && accepted_node >= MAX_TOKENS;
        if let Some(shared_base) = self.c1_shared_recurrent_base
            && accepted_node >= MAX_TOKENS
            && !zero_copy_shared
        {
            let src = (shared_base + (accepted_node - MAX_TOKENS)) * RECURRENT_STATE_ELEMENTS;
            let dst = (1 + index * MAX_TOKENS) * RECURRENT_STATE_ELEMENTS;
            for pool in self.states.iter().filter_map(LayerPools::gdn) {
                self.stream.copy_device_range(
                    &pool.recurrent,
                    src,
                    &pool.recurrent,
                    dst,
                    RECURRENT_STATE_ELEMENTS,
                )?;
            }
        }

        let slot = &mut self.slots[index];
        slot.used_qsa_ring_snapshot = false;
        slot.uses_c1_shared_recurrent = false;
        if let Some(sampler) = &mut self.samplers[index] {
            sampler.commit(&path_tokens, base_len as u64);
        }
        if self.gdn_delta_replay {
            let base_row = slot.delta_step_base_row;
            let ping_row = 1 + index * self.recurrent_slot_stride;
            let next_dst_row = if base_row == ping_row {
                ping_row + 1
            } else {
                ping_row
            };
            let read_bank = slot.delta_step_write_bank;
            let mut path_packed = 0u32;
            for (j, &node) in accepted_path.iter().enumerate() {
                path_packed |= (node as u32 & 0xf) << (4 * j);
            }
            slot.delta_pending = Some(GdnDeltaPending {
                base_row,
                dst_row: next_dst_row,
                read_bank,
                accepted_len: accepted_len as u8,
                path_packed,
            });
            slot.delta_write_bank = read_bank ^ 1;
            slot.recurrent_index = next_dst_row - ping_row;
        } else {
            slot.recurrent_index = if self.c1_shared_recurrent_base.is_some()
                && accepted_node >= MAX_TOKENS
                && !zero_copy_shared
            {
                0
            } else {
                accepted_node
            };
        }
        slot.position += accepted_len as i64;
        slot.finish_step()
    }

    /// Consumes and returns the raw `CUevent` handle recorded by `commit_tree` when
    /// `qsa_tree_commit_compact_cuda` compacted `streams_a` on a secondary-branch hit.
    /// The caller passes this handle to [`Self::wait_stream_event_raw`] on the GPU-1
    /// drafter stream so the drafter waits on the GPU without stalling the host CPU.
    pub(crate) fn take_tree_streams_compact_event(&self) -> Option<usize> {
        if self.tree_streams_compact_pending.replace(false) {
            self.tree_streams_compact_event
                .as_ref()
                .map(SyncEvent::raw_handle)
        } else {
            None
        }
    }

    /// Orders this executor's CUDA stream after a raw `CUevent` recorded on another stream
    /// (typically Rank 1's stream on the same GPU-1 context).
    pub(crate) fn wait_stream_event_raw(&self, event: usize) -> Result<(), ExecutorError> {
        self.context.make_current()?;
        self.stream.wait_event_raw(event)?;
        Ok(())
    }
}

impl Drop for Layer0Executor<'_> {
    fn drop(&mut self) {
        let _ = self.context.make_current();
    }
}

/// Compile-time constants a kernel may declare and the executor's value for each. A kernel built
/// with another value would index the executor's buffers with the wrong layout.
const KERNEL_CONSTANTS: &[(&str, usize)] = &[
    ("HC", HC_STREAMS),
    ("NSPLIT_H", HC_RMS_SPLITS),
    ("CONV_DIM", CONV_DIM),
    ("CONV_STATE_STRIDE", 7),
    ("QKVZ_STRIDE", QKVZ_WIDTH),
    ("SNAPSHOT_TOKENS", MAX_TOKENS),
    ("MAX_TOKENS", MAX_TOKENS),
    ("STATE_LEN", PLE_STATE_LEN),
    ("TOPK", 10),
    ("CANDIDATES", sample::TOP_K_MAX),
    ("MOE_SPLITS", MOE_SPLITS),
    ("PAGE", PAGE),
    ("RING", RING),
    ("RATIO", COMPRESS_RATIO),
    ("BLOCK_TOPK", qsa::BLOCK_TOPK),
    ("SEL_STRIDE", SELECTION_STRIDE),
    ("SELECT_GROUP", qsa::SELECT_GROUP),
    ("SELECT_CANDIDATES", qsa::SELECT_CANDIDATES),
    ("QKV_STRIDE", qsa::QKV_INDEX_ROWS),
    ("HEADS", qsa::NUM_HEADS),
    ("KV_HEADS", KV_HEADS),
    ("INDEX_HEADS", qsa::INDEX_HEADS),
];

fn check_constexprs(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let is_k8 = spec.name.ends_with("_k8");
    for (name, expected) in KERNEL_CONSTANTS {
        let expected = if is_k8 && matches!(*name, "SNAPSHOT_TOKENS" | "MAX_TOKENS") {
            MAX_EXTENDED_TOKENS
        } else {
            *expected
        };
        if let Some(&actual) = spec.constexprs.get(*name)
            && actual as usize != expected
        {
            return Err(ExecutorError::Manifest(format!(
                "{} was built with {name}={actual}, the executor uses {expected}",
                spec.name
            )));
        }
    }
    if is_k8 {
        match spec.name.as_str() {
            "gdn_conv_history_k8" | "gdn_restore_conv_k8" => {
                if spec.constexprs.get("SNAPSHOT_TOKENS").copied()
                    != Some(MAX_EXTENDED_TOKENS as u32)
                {
                    return Err(ExecutorError::Manifest(format!(
                        "{} must declare SNAPSHOT_TOKENS={MAX_EXTENDED_TOKENS}",
                        spec.name
                    )));
                }
            }
            "ple_short_conv_k8" | "ple_final_history_k8" | "qsa_ring_snapshot_k8" => {
                if spec.constexprs.get("MAX_TOKENS").copied() != Some(MAX_EXTENDED_TOKENS as u32) {
                    return Err(ExecutorError::Manifest(format!(
                        "{} must declare MAX_TOKENS={MAX_EXTENDED_TOKENS}",
                        spec.name
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The `--small-gemm triton` tile contract: the `bf16_small_gemm`
/// build must cover every routed row count (`BLOCK_M` >=
/// [`SMALL_GEMM_MAX_M`]) and both it and the `splitk8` reducer must
/// use the executor's split factor ([`SMALL_GEMM_SPLIT_K`]), read
/// from the manifest constants rather than assumed from the names.
fn check_small_gemm_builds(kernels: &HashMap<String, KernelSpec>) -> Result<(), ExecutorError> {
    let small = &kernels["bf16_small_gemm"];
    let constant = |spec: &KernelSpec, label: &str, name: &str| {
        spec.constexprs.get(name).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{label} build does not declare {name}"))
        })
    };
    let block_m = constant(small, "bf16_small_gemm", "BLOCK_M")?;
    if block_m < SMALL_GEMM_MAX_M {
        return Err(ExecutorError::Manifest(format!(
            "bf16_small_gemm was built with BLOCK_M={block_m}, the executor routes M up to {SMALL_GEMM_MAX_M}"
        )));
    }
    let split_k = constant(small, "bf16_small_gemm", "SPLIT_K")?;
    if split_k != SMALL_GEMM_SPLIT_K {
        return Err(ExecutorError::Manifest(format!(
            "bf16_small_gemm was built with SPLIT_K={split_k}, the executor uses {SMALL_GEMM_SPLIT_K}"
        )));
    }
    let reduce = kernels["bf16_gemv_reduce"]
        .variants
        .iter()
        .find(|build| build.name == "splitk8")
        .ok_or_else(|| {
            ExecutorError::Manifest(
                "--small-gemm triton needs the bf16_gemv_reduce/splitk8 build".to_owned(),
            )
        })?;
    let reduce_split_k = constant(reduce, "bf16_gemv_reduce/splitk8", "SPLIT_K")?;
    if reduce_split_k != SMALL_GEMM_SPLIT_K {
        return Err(ExecutorError::Manifest(format!(
            "bf16_gemv_reduce/splitk8 was built with SPLIT_K={reduce_split_k}, the executor uses {SMALL_GEMM_SPLIT_K}"
        )));
    }
    Ok(())
}

fn read_qsa_manifest(directory: &Path) -> Result<(KernelManifest, bool), ExecutorError> {
    let path = directory.join("manifest.json");
    let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
        path: path.clone(),
        source,
    })?;
    let strict = [
        qsa::SELECT_TILES,
        qsa::SELECT_JOIN,
        qsa::SELECT_PACK,
        qsa::FULL80_SCORES,
        qsa::FULL80_ATTENTION,
        qsa::DECODE_FAST_SCORES5,
        qsa::DECODE_FAST_SCORES,
        qsa::DECODE_FAST_ATTENTION_SPLIT,
    ];
    let manifest = KernelManifest::parse_with_strict_kernels(&text, &strict)?;
    for spec in &manifest.kernels {
        let Some(expected) = qsa_expected_arguments(&spec.name) else {
            continue;
        };
        let actual = spec
            .arguments
            .iter()
            .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()));
        if !actual.eq(expected.iter().copied()) {
            return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
        }
    }
    let parallel = manifest
        .kernels
        .iter()
        .filter(|spec| qsa::PARALLEL_KERNEL_NAMES.contains(&spec.name.as_str()))
        .count();
    if parallel != 0 && parallel != qsa::PARALLEL_KERNEL_NAMES.len() {
        return Err(ExecutorError::Manifest(
            "parallel QSA requires all three selector kernels".to_owned(),
        ));
    }
    for name in QSA_KERNEL_NAMES {
        if !manifest.kernels.iter().any(|spec| spec.name == name) {
            return Err(ExecutorError::Manifest(format!("missing kernel {name}")));
        }
    }
    if parallel != 0 && manifest.is_native_cuda() {
        return Err(ExecutorError::Manifest(
            "parallel QSA requires the Triton kernel ABI".to_owned(),
        ));
    }
    for spec in &manifest.kernels {
        if qsa::PARALLEL_KERNEL_NAMES.contains(&spec.name.as_str()) {
            check_parallel_qsa_spec(spec, &manifest)?;
        } else if spec.name == qsa::FULL80_SCORES {
            check_full80_qsa_spec(spec, &manifest)?;
        } else if spec.name == qsa::FULL80_ATTENTION {
            check_flat_qsa_spec(spec, &manifest)?;
        } else if qsa::DECODE_FAST_KERNEL_NAMES.contains(&spec.name.as_str()) {
            check_decode_fast_qsa_spec(spec, &manifest)?;
        }
        if qsa_expected_arguments(&spec.name).is_some() {
            for build in std::iter::once(spec).chain(&spec.variants) {
                check_constexprs(build)?;
            }
        }
    }
    Ok((manifest, parallel != 0))
}

fn check_parallel_qsa_spec(
    spec: &KernelSpec,
    manifest: &KernelManifest,
) -> Result<(), ExecutorError> {
    let (symbol, grid, warps, shared) = match spec.name.as_str() {
        qsa::SELECT_TILES => ("_tile_topk", "(M, N, 1)", 8, 16_384),
        qsa::SELECT_JOIN => ("_join_runs", "(M, N, 1)", 4, 4_096),
        qsa::SELECT_PACK => ("_pack_selection", "(M, 1, 1)", 4, 2_048),
        _ => unreachable!(),
    };
    let mut constants = BTreeMap::from([
        ("COMPRESS".to_owned(), COMPRESS_RATIO as u32),
        ("K".to_owned(), BLOCK_TOPK as u32),
    ]);
    if spec.name == qsa::SELECT_TILES {
        constants.insert("TILE_SIZE".to_owned(), qsa::SELECT_TILE);
    }
    if spec.entry_symbol != symbol
        || spec.grid != Grid::parse(grid)?
        || spec.num_warps != warps
        || spec.shared_memory_bytes != shared
        || spec.constexprs != constants
        || !spec.variants.is_empty()
        || !unique_qsa_cubin(spec, manifest)
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid parallel QSA launch ABI for {}",
            spec.name
        )));
    }
    Ok(())
}

fn check_full80_qsa_spec(
    spec: &KernelSpec,
    manifest: &KernelManifest,
) -> Result<(), ExecutorError> {
    let stock_columns = match spec.cubin.as_str() {
        "packed-adjacent.cubin" => 0,
        "shared-keys-stock-columns.cubin" => 1,
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown {} cubin",
                spec.name
            )));
        }
    };
    let constants = BTreeMap::from([
        ("INDEX_HEADS".to_owned(), qsa::INDEX_HEADS as u32),
        ("HEADS_PAD".to_owned(), 16),
        ("D".to_owned(), INDEX_DIM as u32),
        ("RATIO".to_owned(), COMPRESS_RATIO as u32),
        ("PAGE".to_owned(), PAGE as u32),
        ("BLOCK_N".to_owned(), 64),
        ("STOCK_COLUMNS".to_owned(), stock_columns),
    ]);
    if spec.entry_symbol != "qsa_prefill_scores4_round2_kernel"
        || spec.grid != Grid::parse("(cdiv(M, 4), cdiv(N, 64), 1)")?
        || spec.num_warps != 4
        || spec.shared_memory_bytes != 20_480
        || spec.constexprs != constants
        || !spec.variants.is_empty()
        || !unique_qsa_cubin(spec, manifest)
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid full80 QSA launch ABI for {}",
            spec.name
        )));
    }
    Ok(())
}

fn check_flat_qsa_spec(spec: &KernelSpec, manifest: &KernelManifest) -> Result<(), ExecutorError> {
    let constants = BTreeMap::from([
        ("BLOCK_M".to_owned(), 16),
        ("BLOCK_N".to_owned(), 32),
        ("D".to_owned(), qsa::HEAD_DIM as u32),
        ("DIRECT".to_owned(), 1),
        ("HEADS".to_owned(), qsa::NUM_HEADS as u32),
        ("KV_HEADS".to_owned(), qsa::KV_HEADS as u32),
        ("PAGE".to_owned(), PAGE as u32),
        ("QKV_STRIDE".to_owned(), qsa::QKV_INDEX_ROWS as u32),
        ("SEL_STRIDE".to_owned(), SELECTION_STRIDE as u32),
    ]);
    if spec.cubin != "qsa_attention_direct_pages.cubin"
        || spec.entry_symbol != "qsa_attention_direct_pages_kernel"
        || spec.grid != Grid::parse("(M, 2, 1)")?
        || spec.num_warps != 4
        || spec.shared_memory_bytes != 40_960
        || spec.constexprs != constants
        || !spec.variants.is_empty()
        || !unique_qsa_cubin(spec, manifest)
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid full80 QSA launch ABI for {}",
            spec.name
        )));
    }
    Ok(())
}

fn check_decode_fast_qsa_spec(
    spec: &KernelSpec,
    manifest: &KernelManifest,
) -> Result<(), ExecutorError> {
    let (cubin, symbol, grid, constants) = match spec.name.as_str() {
        qsa::DECODE_FAST_SCORES5 => (
            "qsa_decode_scores5_direct.cubin",
            "qsa_decode_scores5_direct_kernel",
            "(B, cdiv(N, 64), 1)",
            BTreeMap::from([
                ("INDEX_HEADS".to_owned(), qsa::INDEX_HEADS as u32),
                ("HEADS_PAD".to_owned(), 32),
                ("D".to_owned(), INDEX_DIM as u32),
                ("RATIO".to_owned(), COMPRESS_RATIO as u32),
                ("PAGE".to_owned(), PAGE as u32),
                ("BLOCK_N".to_owned(), 64),
            ]),
        ),
        qsa::DECODE_FAST_SCORES => (
            "qsa_index_scores_direct.cubin",
            "qsa_index_scores_direct_kernel",
            "(M, cdiv(N, 64), 1)",
            BTreeMap::from([
                ("INDEX_HEADS".to_owned(), qsa::INDEX_HEADS as u32),
                ("HEADS_PAD".to_owned(), 16),
                ("D".to_owned(), INDEX_DIM as u32),
                ("RATIO".to_owned(), COMPRESS_RATIO as u32),
                ("PAGE".to_owned(), PAGE as u32),
                ("BLOCK_N".to_owned(), 64),
            ]),
        ),
        qsa::DECODE_FAST_ATTENTION_SPLIT => (
            "qsa_attention_split_direct.cubin",
            "qsa_attention_split_direct_kernel",
            "(M, 2, N)",
            BTreeMap::from([
                ("BLOCK_M".to_owned(), 16),
                ("BLOCK_N".to_owned(), 32),
                ("D".to_owned(), qsa::HEAD_DIM as u32),
                ("DIRECT".to_owned(), 0),
                ("HEADS".to_owned(), qsa::NUM_HEADS as u32),
                ("KV_HEADS".to_owned(), qsa::KV_HEADS as u32),
                ("PAGE".to_owned(), PAGE as u32),
                ("QKV_STRIDE".to_owned(), qsa::QKV_INDEX_ROWS as u32),
                ("SEL_STRIDE".to_owned(), SELECTION_STRIDE as u32),
            ]),
        ),
        _ => unreachable!(),
    };
    if spec.cubin != cubin
        || spec.entry_symbol != symbol
        || spec.grid != Grid::parse(grid)?
        || spec.num_warps != 4
        || spec.shared_memory_bytes == 0
        || spec.shared_memory_bytes > 48 * 1024
        || spec.constexprs != constants
        || !spec.variants.is_empty()
        || !unique_qsa_cubin(spec, manifest)
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid decode-fast QSA launch ABI for {}",
            spec.name
        )));
    }
    Ok(())
}

fn unique_qsa_cubin(spec: &KernelSpec, manifest: &KernelManifest) -> bool {
    manifest
        .kernels
        .iter()
        .flat_map(|spec| std::iter::once(spec).chain(&spec.variants))
        .filter(|build| build.cubin == spec.cubin)
        .count()
        == 1
}

/// QSA cubins live in their own directory, so modules are keyed `qsa/<cubin>`.
fn load_qsa_kernels<'ctx>(
    ctx: &'ctx Context,
    directory: &Path,
    manifest: &KernelManifest,
    functions: &mut HashMap<String, Function<'ctx>>,
    kernels: &mut HashMap<String, KernelSpec>,
) -> Result<(), ExecutorError> {
    let names = QSA_KERNEL_NAMES
        .into_iter()
        .chain(qsa::PARALLEL_KERNEL_NAMES)
        .chain([qsa::FULL80_SCORES, qsa::FULL80_ATTENTION])
        .chain(qsa::DECODE_FAST_KERNEL_NAMES);
    let specs = names.filter_map(|name| manifest.kernels.iter().find(|spec| spec.name == name));
    for mut spec in specs.cloned() {
        let name = spec.name.as_str();
        for build in std::iter::once(&spec).chain(&spec.variants) {
            let cubin = directory.join(&build.cubin);
            let image = std::fs::read(&cubin).map_err(|source| ExecutorError::Io {
                path: cubin.clone(),
                source,
            })?;
            if image.is_empty()
                && (qsa::PARALLEL_KERNEL_NAMES.contains(&name)
                    || matches!(name, qsa::FULL80_SCORES | qsa::FULL80_ATTENTION)
                    || qsa::DECODE_FAST_KERNEL_NAMES.contains(&name))
            {
                return Err(ExecutorError::Manifest(format!("empty cubin for {name}")));
            }
            if sha256(&image).as_bytes() != &build.sha256 {
                let identity = if std::ptr::eq(build, &spec) {
                    name.to_owned()
                } else {
                    format!("{name}/{}", build.name)
                };
                return Err(ExecutorError::KernelHashMismatch(identity));
            }
            let key = format!("qsa/{}", build.cubin);
            if let std::collections::hash_map::Entry::Vacant(entry) = functions.entry(key) {
                let function = ctx.load_module(&image)?.get_function(&build.entry_symbol)?;
                entry.insert(function);
            }
        }
        spec.cubin = format!("qsa/{}", spec.cubin);
        for variant in &mut spec.variants {
            variant.cubin = format!("qsa/{}", variant.cubin);
        }
        kernels.insert(spec.name.clone(), spec);
    }
    Ok(())
}

fn load_tuning(path: &Path, spec: &KernelSpec) -> Result<W8a16Tuning, ExecutorError> {
    let text = std::fs::read_to_string(path).map_err(|source| ExecutorError::Io {
        path: path.to_owned(),
        source,
    })?;
    let tuning = W8a16Tuning::parse(&text)?;
    for entry in &tuning.entries {
        if entry.variant.starts_with("gemv_") && entry.m_max > GEMV_MAX_M {
            return Err(ExecutorError::Tuning(format!(
                "w8a16_gemm GEMV variant {} needs m_max <= {GEMV_MAX_M}",
                entry.variant
            )));
        }
        if entry.variant == W8A16_GEMV_SILU_VARIANT
            && (entry.n, entry.k) != (HIDDEN_SIZE as u32, SHARED_DOWN_K as u32)
        {
            return Err(ExecutorError::Tuning(format!(
                "w8a16_gemm variant {W8A16_GEMV_SILU_VARIANT} applies silu_and_mul to its \
                 input; only the shared-expert down shape ({}, {}) may select it",
                HIDDEN_SIZE, SHARED_DOWN_K
            )));
        }
        if entry.variant != DEFAULT_VARIANT
            && !spec
                .variants
                .iter()
                .any(|variant| variant.name == entry.variant)
        {
            return Err(ExecutorError::Tuning(format!(
                "unknown w8a16_gemm variant {}",
                entry.variant
            )));
        }
    }
    Ok(tuning)
}

fn load_moe_tuning(
    path: &Path,
    gate_up: &KernelSpec,
    down: &KernelSpec,
) -> Result<MoeTuning, ExecutorError> {
    let text = std::fs::read_to_string(path).map_err(|source| ExecutorError::Io {
        path: path.to_owned(),
        source,
    })?;
    let tuning = MoeTuning::parse(&text)?;
    for entry in &tuning.entries {
        let spec = match entry.kernel.as_str() {
            "nvfp4_gate_up" => gate_up,
            "nvfp4_down" => down,
            _ => {
                return Err(ExecutorError::Tuning(format!(
                    "unknown MoE kernel {}",
                    entry.kernel
                )));
            }
        };
        if entry.variant.ends_with("_fin") {
            return Err(ExecutorError::Tuning(format!(
                "{} variant {} is a split-K finalize build, not a tuning choice",
                entry.kernel, entry.variant
            )));
        }
        if entry.variant != DEFAULT_VARIANT
            && !spec
                .variants
                .iter()
                .any(|variant| variant.name == entry.variant)
        {
            return Err(ExecutorError::Tuning(format!(
                "unknown {} variant {}",
                entry.kernel, entry.variant
            )));
        }
    }
    Ok(tuning)
}

fn quantize_w8a16_rows(
    source: &[u16],
    columns: usize,
    quantized: &mut [i8],
    scales: &mut [f32],
) -> Result<(), ExecutorError> {
    if columns == 0
        || !source.len().is_multiple_of(columns)
        || quantized.len() != source.len()
        || scales.len() != source.len() / columns
    {
        return Err(ExecutorError::InvalidPackage(
            "invalid W8A16 quantization shapes".to_owned(),
        ));
    }
    for (row, scale) in scales.iter_mut().enumerate() {
        let start = row * columns;
        let row_source = &source[start..start + columns];
        let maximum = row_source.iter().fold(0.0f32, |maximum, bits| {
            maximum.max(e1::bf16_to_f32(*bits).abs())
        });
        *scale = maximum.max(1e-8) / 127.0;
        for (offset, bits) in row_source.iter().enumerate() {
            let value = e1::bf16_to_f32(*bits) / *scale;
            quantized[start + offset] = value.round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok(())
}

/// Quantizes only the source rows named by `row_ids` (in order, repeats
/// allowed for GEMV-block pads), with exactly [`quantize_w8a16_rows`]'s
/// per-row formula applied to the gathered rows.
fn quantize_gathered_w8a16_rows(
    source: &[u16],
    columns: usize,
    row_ids: &[i32],
    quantized: &mut [i8],
    scales: &mut [f32],
) -> Result<(), ExecutorError> {
    if columns == 0
        || !source.len().is_multiple_of(columns)
        || quantized.len() != row_ids.len() * columns
        || scales.len() != row_ids.len()
    {
        return Err(ExecutorError::InvalidPackage(
            "invalid gathered W8A16 quantization shapes".to_owned(),
        ));
    }
    let source_rows = source.len() / columns;
    let mut gathered = Vec::with_capacity(row_ids.len() * columns);
    for &id in row_ids {
        let row = usize::try_from(id).map_err(|_| {
            ExecutorError::InvalidPackage(format!("gathered lm_head row {id} is negative"))
        })?;
        if row >= source_rows {
            return Err(ExecutorError::InvalidPackage(format!(
                "gathered lm_head row {id} is outside 0..{source_rows}"
            )));
        }
        gathered.extend_from_slice(&source[row * columns..(row + 1) * columns]);
    }
    quantize_w8a16_rows(&gathered, columns, quantized, scales)
}

fn read_range<'ctx, T: crate::cuda::Element>(
    stream: &Stream<'ctx>,
    source: &DeviceBuffer<'ctx, T>,
    offset: usize,
    len: usize,
) -> Result<Vec<T>, ExecutorError> {
    let host = stream.allocate_pinned::<T>(len)?;
    stream.copy_to_host_range(source, offset, &host)?;
    Ok(host.as_slice()?.to_vec())
}

/// Builds the int8 shared-expert copies for one layer from its uploaded
/// BF16 weights (Unit WW). The BF16 tensors stay resident: steps above
/// the GEMV M bound and the default path keep using them.
fn quantize_shared_expert<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
    layer: u32,
) -> Result<(), ExecutorError> {
    for (weight, q_name, scale_name, rows, k) in [
        (
            "shared_expert.gate_up_proj.weight",
            SHARED_GATE_UP_Q,
            SHARED_GATE_UP_SCALE,
            SHARED_GATE_UP_N,
            HIDDEN_SIZE,
        ),
        (
            "shared_expert.down_proj.weight",
            SHARED_DOWN_Q,
            SHARED_DOWN_SCALE,
            HIDDEN_SIZE,
            SHARED_DOWN_K,
        ),
    ] {
        let name = format!("layers.{layer}.mlp.{weight}");
        let Some(TensorBuffer::Bf16(buffer)) = tensors.get(&name) else {
            return Err(ExecutorError::MissingTensor(name));
        };
        // shortcut: shorter tensors are zero-padded so the mock's 1-element placeholders load;
        // real packages are SHA-256 checked against their manifest shapes before this point.
        if buffer.len() > rows * k {
            return Err(ExecutorError::InvalidPackage(format!(
                "{name} has {} elements, expected {}",
                buffer.len(),
                rows * k
            )));
        }
        let mut bits = read_range(stream, buffer, 0, buffer.len())?;
        bits.resize(rows * k, 0);
        let mut quantized = vec![0_i8; rows * k];
        let mut scales = vec![0.0_f32; rows];
        quantize_w8a16_rows(&bits, k, &mut quantized, &mut scales)?;
        let q_bytes: Vec<u8> = quantized.iter().map(|value| *value as u8).collect();
        upload_tensor(
            ctx,
            stream,
            &format!("layers.{layer}.mlp.{q_name}"),
            DType::I8,
            &q_bytes,
            tensors,
        )?;
        let scale_bytes: Vec<u8> = scales
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        upload_tensor(
            ctx,
            stream,
            &format!("layers.{layer}.mlp.{scale_name}"),
            DType::F32,
            &scale_bytes,
            tensors,
        )?;
    }
    stream.record_event()?.synchronize()?;
    Ok(())
}

/// CPU fallback quantizer for `--int8-projections` when running against a legacy 19-entry
/// `marlin_dense` pack without `marlin_dense_quantize_bf16_rows`.
#[allow(clippy::too_many_arguments)]
fn quantize_bf16_tensor<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
    name: &str,
    q_name: &str,
    scale_name: &str,
    rows: usize,
    k: usize,
) -> Result<(), ExecutorError> {
    let Some(TensorBuffer::Bf16(buffer)) = tensors.get(name) else {
        return Err(ExecutorError::MissingTensor(name.to_owned()));
    };
    if buffer.len() > rows * k {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name} has {} elements, expected {}",
            buffer.len(),
            rows * k
        )));
    }
    let mut bits = read_range(stream, buffer, 0, buffer.len())?;
    bits.resize(rows * k, 0);
    let mut quantized = vec![0_i8; rows * k];
    let mut scales = vec![0.0_f32; rows];
    quantize_w8a16_rows(&bits, k, &mut quantized, &mut scales)?;
    let q_bytes: Vec<u8> = quantized.iter().map(|value| *value as u8).collect();
    upload_tensor(ctx, stream, q_name, DType::I8, &q_bytes, tensors)?;
    let scale_bytes: Vec<u8> = scales
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    upload_tensor(ctx, stream, scale_name, DType::F32, &scale_bytes, tensors)?;
    stream.record_event()?.synchronize()?;
    Ok(())
}

/// Builds one layer's concatenated MLP-input weight for
/// [`SmallGemm::Fused`] from its uploaded BF16 router, shared gate_up
/// and shared gate weights (Unit RRR). The originals stay resident:
/// steps the fusion does not take keep using them.
fn concat_fused_mlp_weight<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
    layer: u32,
) -> Result<(), ExecutorError> {
    let slices = fused_mlp_slices();
    let mut parts: Vec<Vec<u16>> = Vec::with_capacity(slices.len());
    for (weight, slice) in [
        "gate.weight",
        "shared_expert.gate_up_proj.weight",
        "shared_expert_gate.weight",
    ]
    .iter()
    .zip(&slices)
    {
        let name = format!("layers.{layer}.mlp.{weight}");
        let Some(TensorBuffer::Bf16(buffer)) = tensors.get(&name) else {
            return Err(ExecutorError::MissingTensor(name));
        };
        // As in `quantize_shared_expert`: shorter tensors are
        // zero-padded so the mock's 1-element placeholders load; real
        // packages are hash-checked against their manifest shapes.
        if buffer.len() > slice.rows * HIDDEN_SIZE {
            return Err(ExecutorError::InvalidPackage(format!(
                "{name} has {} elements, expected {}",
                buffer.len(),
                slice.rows * HIDDEN_SIZE
            )));
        }
        let mut bits = read_range(stream, buffer, 0, buffer.len())?;
        bits.resize(slice.rows * HIDDEN_SIZE, 0);
        parts.push(bits);
    }
    let fused = concat_fused_mlp_bits(&parts[0], &parts[1], &parts[2]);
    let bytes: Vec<u8> = fused.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    upload_tensor(
        ctx,
        stream,
        &fused_mlp_weight_name(layer),
        DType::Bf16,
        &bytes,
        tensors,
    )?;
    stream.record_event()?.synchronize()?;
    Ok(())
}

enum TensorBuffer<'ctx> {
    U8(DeviceBuffer<'ctx, u8>),
    I8(DeviceBuffer<'ctx, i8>),
    I32(DeviceBuffer<'ctx, i32>),
    I64(DeviceBuffer<'ctx, i64>),
    Bf16(DeviceBuffer<'ctx, u16>),
    F32(DeviceBuffer<'ctx, f32>),
}

impl<'ctx> TensorBuffer<'ctx> {
    fn as_arg(&self) -> KernelArg<'ctx, '_> {
        match self {
            Self::U8(buffer) => buffer.as_arg(),
            Self::I8(buffer) => buffer.as_arg(),
            Self::I32(buffer) => buffer.as_arg(),
            Self::I64(buffer) => buffer.as_arg(),
            Self::Bf16(buffer) => buffer.as_arg(),
            Self::F32(buffer) => buffer.as_arg(),
        }
    }
}

enum LayerPools<'ctx> {
    Gdn(StatePools<'ctx>),
    Qsa(QsaCaches<'ctx>),
}

impl<'ctx> LayerPools<'ctx> {
    fn gdn(&self) -> Option<&StatePools<'ctx>> {
        match self {
            Self::Gdn(pools) => Some(pools),
            Self::Qsa(_) => None,
        }
    }

    fn qsa(&self) -> Option<&QsaCaches<'ctx>> {
        match self {
            Self::Gdn(_) => None,
            Self::Qsa(caches) => Some(caches),
        }
    }
}

/// One QSA layer's caches. Slot `s` owns pages `s * P .. (s + 1) * P` (P = max_context / 64),
/// so its rows are contiguous: position `p` is main-cache row `s * max_context + p`, compressed
/// block `b` is row `s * max_context / 4 + b`, and ring row `r` is `s * 8 + r`. Rows are
/// addressed by position, so rejected speculative rows need no rollback: the next step rewrites
/// them before anything reads them, and a step of at most 5 tokens never aliases an open
/// group's ring rows (docs/kernels-qsa.md).
struct QsaCaches<'ctx> {
    key: DeviceBuffer<'ctx, u16>,
    value: DeviceBuffer<'ctx, u16>,
    compressed: DeviceBuffer<'ctx, u16>,
    ring: DeviceBuffer<'ctx, u16>,
    /// Wave Q27: Per-(slot, local_token) raw indexer-K snapshots `[slots, slot_stride, INDEX_DIM]`
    /// allocated ONLY when `slot_stride > MAX_TOKENS` (0 B extra VRAM when `max_decode_tokens == 5`).
    ring_snapshots: Option<DeviceBuffer<'ctx, u16>>,
    /// Opt-in `--mtp-tree`: Per-(slot, local_token) closed-block compressed keys `[slots, slot_stride, INDEX_DIM]`
    /// allocated ONLY when `mtp_tree.enabled` (0 B extra VRAM when off; 2 KiB/slot/layer when on).
    tree_compressed: Option<DeviceBuffer<'ctx, u16>>,
    /// This layer's step outputs, read back after the whole range ran (scores feed the
    /// selection tie rule).
    gated: DeviceBuffer<'ctx, u16>,
    selection: DeviceBuffer<'ctx, i32>,
    scores: DeviceBuffer<'ctx, f32>,
}

impl<'ctx> QsaCaches<'ctx> {
    /// Bytes of `key`, `value`, `compressed`, `ring`, optional k8 `ring_snapshots`, and optional `tree_compressed`.
    fn slot_bytes_with_tree(
        slots: usize,
        max_context: usize,
        slot_stride: usize,
        tree_enabled: bool,
    ) -> usize {
        let ring_snap = if slot_stride > MAX_TOKENS || tree_enabled {
            slot_stride * INDEX_DIM
        } else {
            0
        };
        let tree_comp = if tree_enabled {
            slot_stride * INDEX_DIM
        } else {
            0
        };
        2 * slots
            * (2 * max_context * QSA_ROW
                + max_context / COMPRESS_RATIO * INDEX_DIM
                + RING * INDEX_DIM
                + ring_snap
                + tree_comp)
    }

    fn step_scratch_bytes(max_context: usize, flat: usize) -> usize {
        2 * flat * qsa::ATTENTION_WIDTH
            + 4 * flat * (SELECTION_STRIDE + max_context / COMPRESS_RATIO)
    }

    fn device_bytes_with_tree(
        slots: usize,
        max_context: usize,
        slot_stride: usize,
        flat: usize,
        tree_enabled: bool,
    ) -> usize {
        Self::slot_bytes_with_tree(slots, max_context, slot_stride, tree_enabled)
            + Self::step_scratch_bytes(max_context, flat)
    }

    fn step_buffers(
        &self,
    ) -> (
        &DeviceBuffer<'ctx, u16>,
        &DeviceBuffer<'ctx, i32>,
        &DeviceBuffer<'ctx, f32>,
    ) {
        (&self.gated, &self.selection, &self.scores)
    }

    fn new(
        ctx: &'ctx Context,
        slots: usize,
        max_context: usize,
        slot_stride: usize,
        flat: usize,
        tree_enabled: bool,
        shared_step: Option<(
            &DeviceBuffer<'ctx, u16>,
            &DeviceBuffer<'ctx, i32>,
            &DeviceBuffer<'ctx, f32>,
        )>,
    ) -> Result<Self, ExecutorError> {
        let key = ctx.allocate(slots * max_context * QSA_ROW)?;
        let value = ctx.allocate(slots * max_context * QSA_ROW)?;
        let compressed = ctx.allocate(slots * max_context / COMPRESS_RATIO * INDEX_DIM)?;
        let ring = ctx.allocate(slots * RING * INDEX_DIM)?;
        let ring_snapshots = (slot_stride > MAX_TOKENS || tree_enabled)
            .then(|| ctx.allocate(slots * slot_stride * INDEX_DIM))
            .transpose()?;
        let tree_compressed = tree_enabled
            .then(|| ctx.allocate(slots * slot_stride * INDEX_DIM))
            .transpose()?;
        let (gated, selection, scores) = if let Some((gated, selection, scores)) = shared_step {
            (gated.share(), selection.share(), scores.share())
        } else {
            (
                ctx.allocate(flat * qsa::ATTENTION_WIDTH)?,
                ctx.allocate(flat * SELECTION_STRIDE)?,
                ctx.allocate(flat * max_context / COMPRESS_RATIO)?,
            )
        };
        Ok(Self {
            key,
            value,
            compressed,
            ring,
            ring_snapshots,
            tree_compressed,
            gated,
            selection,
            scores,
        })
    }
}

/// Scratch and per-step metadata shared by the range's QSA layers.
struct QsaScratch<'ctx> {
    max_context: usize,
    /// Largest position staged for the current step.
    max_position: u32,
    partial_slots: usize,
    qkv: DeviceBuffer<'ctx, u16>,
    query: DeviceBuffer<'ctx, u16>,
    index_query: DeviceBuffer<'ctx, u16>,
    cos_sin: DeviceBuffer<'ctx, u16>,
    partial_out: DeviceBuffer<'ctx, f32>,
    partial_lse: DeviceBuffer<'ctx, f32>,
    select_scratch: DeviceBuffer<'ctx, f32>,
    // Layers enqueue on one stream. The next layer reuses both run buffers.
    select_runs: Vec<DeviceBuffer<'ctx, i64>>,
    /// Wave Q31 `--qsa-cuda-select-split` scratch (~0.72 MiB when enabled, None/0 B when off).
    select_split: Option<qsa_cuda::QsaCudaSplitScratch<'ctx>>,
    report_parallel: Cell<bool>,
    report_full80_score: Cell<bool>,
    report_full80_attention: Cell<bool>,
    positions: DeviceBuffer<'ctx, i32>,
    request_slot: DeviceBuffer<'ctx, i32>,
    page_table: DeviceBuffer<'ctx, i32>,
    staged_positions: PinnedBuffer<'ctx, i32>,
    staged_request_slot: PinnedBuffer<'ctx, i32>,
    staged_page_table: PinnedBuffer<'ctx, i32>,
    last_page_table_slots: Vec<usize>,
}

impl<'ctx> QsaScratch<'ctx> {
    fn selector(&self, kind: StepKind) -> qsa::Selector {
        qsa::Selector::for_visible(
            !self.select_runs.is_empty() && kind == StepKind::GenerationDecode,
            qsa::visible_blocks(self.max_position),
        )
    }

    fn partial_slots_for(flat: usize, slim: bool) -> usize {
        let splits = qsa::MAX_SPLITS as usize;
        if slim && flat > MAX_STEP_TOKENS {
            (MAX_STEP_TOKENS * splits).max(flat * 2)
        } else {
            flat * splits
        }
    }

    fn select_scratch_elements(
        max_context: usize,
        flat: usize,
        slim: bool,
        qsa_cuda_select: bool,
    ) -> usize {
        if slim && qsa_cuda_select {
            1
        } else {
            flat * qsa::select_scratch_stride(max_context)
        }
    }

    fn device_bytes(
        max_context: usize,
        parallel_elements: [usize; 2],
        flat: usize,
        slim: bool,
        qsa_cuda_select: bool,
        qsa_cuda_select_split: bool,
    ) -> usize {
        let partial_slots = Self::partial_slots_for(flat, slim);
        let select_elems = Self::select_scratch_elements(max_context, flat, slim, qsa_cuda_select);
        let split_bytes = if qsa_cuda_select_split {
            qsa_cuda::QsaCudaSplitScratch::device_bytes()
        } else {
            0
        };
        2 * (flat * (qsa::QKV_INDEX_ROWS + qsa::ATTENTION_WIDTH + qsa::INDEX_HEADS * INDEX_DIM)
            + max_context * crate::reference::qsa::ROTARY_DIM)
            + 4 * (partial_slots * (qsa::ATTENTION_WIDTH + qsa::NUM_HEADS)
                + select_elems
                + flat
                + MAX_REQUESTS
                + MAX_REQUESTS * max_context / PAGE)
            + parallel_elements.iter().sum::<usize>() * size_of::<i64>()
            + split_bytes
    }

    fn new(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        max_context: usize,
        parallel_elements: [usize; 2],
        flat: usize,
        slim: bool,
        qsa_cuda_select: bool,
        qsa_cuda_select_split: bool,
    ) -> Result<Self, ExecutorError> {
        let rotary = crate::reference::qsa::ROTARY_DIM;
        let partial_slots = Self::partial_slots_for(flat, slim);
        let select_elems = Self::select_scratch_elements(max_context, flat, slim, qsa_cuda_select);
        let select_split = qsa_cuda_select_split
            .then(|| qsa_cuda::QsaCudaSplitScratch::new(ctx, stream))
            .transpose()?;
        let scratch = Self {
            max_context,
            max_position: 0,
            partial_slots,
            qkv: ctx.allocate(flat * qsa::QKV_INDEX_ROWS)?,
            query: ctx.allocate(flat * qsa::ATTENTION_WIDTH)?,
            index_query: ctx.allocate(flat * qsa::INDEX_HEADS * INDEX_DIM)?,
            cos_sin: ctx.allocate(max_context * rotary)?,
            partial_out: ctx.allocate(partial_slots * qsa::ATTENTION_WIDTH)?,
            partial_lse: ctx.allocate(partial_slots * qsa::NUM_HEADS)?,
            select_scratch: ctx.allocate(select_elems)?,
            select_runs: parallel_elements
                .into_iter()
                .filter(|&elements| elements != 0)
                .map(|elements| ctx.allocate(elements))
                .collect::<Result<_, _>>()?,
            select_split,
            report_parallel: Cell::new(false),
            report_full80_score: Cell::new(false),
            report_full80_attention: Cell::new(false),
            positions: ctx.allocate(flat)?,
            request_slot: ctx.allocate(MAX_REQUESTS)?,
            page_table: ctx.allocate(MAX_REQUESTS * max_context / PAGE)?,
            staged_positions: ctx.allocate_pinned(flat)?,
            staged_request_slot: ctx.allocate_pinned(MAX_REQUESTS)?,
            staged_page_table: ctx.allocate_pinned(MAX_REQUESTS * max_context / PAGE)?,
            last_page_table_slots: Vec::new(),
        };
        // The Rust reference's BF16 table, so native and reference RoPE use identical cos/sin.
        let mut table = ctx.allocate_pinned::<u16>(max_context * rotary)?;
        for (position, row) in table.as_mut_slice()?.chunks_exact_mut(rotary).enumerate() {
            let (cos, sin) = crate::reference::qsa::rope_cos_sin(
                position,
                rotary,
                crate::reference::qsa::ROPE_THETA,
            );
            for (target, value) in row.iter_mut().zip(cos.iter().chain(&sin)) {
                *target = (value.to_bits() >> 16) as u16;
            }
        }
        stream.copy_from_host_async(&table, &scratch.cos_sin)?;
        stream.record_event()?.synchronize()?;
        Ok(scratch)
    }
}

/// A QSA plan operand resolved to an executor buffer, typed so tests can check kernel signatures.
enum QsaOperand<'a, 'ctx> {
    Bf16(&'a DeviceBuffer<'ctx, u16>),
    I32(&'a DeviceBuffer<'ctx, i32>),
    F32(&'a DeviceBuffer<'ctx, f32>),
}

impl<'a, 'ctx> QsaOperand<'a, 'ctx> {
    fn arg(&self) -> KernelArg<'ctx, 'a> {
        match self {
            Self::Bf16(buffer) => buffer.as_arg(),
            Self::I32(buffer) => buffer.as_arg(),
            Self::F32(buffer) => buffer.as_arg(),
        }
    }

    #[cfg(test)]
    fn kind(&self) -> &'static str {
        match self {
            Self::Bf16(_) => "*bf16",
            Self::I32(_) => "*i32",
            Self::F32(_) => "*fp32",
        }
    }
}

const GDN_DELTA_BANKS: usize = 2;
const GDN_DELTA_MAX_STEPS: usize = 8;
const GDN_DELTA_H: usize = 16;
const GDN_DELTA_HV: usize = 48;
const GDN_DELTA_K: usize = 128;
const GDN_DELTA_V: usize = 128;

struct GdnDeltaReplayPool<'ctx> {
    delta_decay: DeviceBuffer<'ctx, f32>,
    delta_k: DeviceBuffer<'ctx, f32>,
    delta_dv: DeviceBuffer<'ctx, f32>,
}

impl<'ctx> GdnDeltaReplayPool<'ctx> {
    fn device_bytes(slots: usize) -> usize {
        let entries = slots * GDN_DELTA_BANKS * GDN_DELTA_MAX_STEPS;
        4 * entries * (GDN_DELTA_HV + GDN_DELTA_H * GDN_DELTA_K + GDN_DELTA_HV * GDN_DELTA_V)
    }

    fn new(ctx: &'ctx Context, slots: usize) -> Result<Self, ExecutorError> {
        let entries = slots * GDN_DELTA_BANKS * GDN_DELTA_MAX_STEPS;
        Ok(Self {
            delta_decay: ctx.allocate(entries * GDN_DELTA_HV)?,
            delta_k: ctx.allocate(entries * GDN_DELTA_H * GDN_DELTA_K)?,
            delta_dv: ctx.allocate(entries * GDN_DELTA_HV * GDN_DELTA_V)?,
        })
    }
}

struct GdnDeltaReplayScratch<'ctx> {
    host_slot_ids: PinnedBuffer<'ctx, i32>,
    host_base_rows: PinnedBuffer<'ctx, i32>,
    host_dst_rows: PinnedBuffer<'ctx, i32>,
    host_meta_packed: PinnedBuffer<'ctx, u64>,
    dev_slot_ids: DeviceBuffer<'ctx, i32>,
    dev_base_rows: DeviceBuffer<'ctx, i32>,
    dev_dst_rows: DeviceBuffer<'ctx, i32>,
    dev_meta_packed: DeviceBuffer<'ctx, u64>,
}

impl<'ctx> GdnDeltaReplayScratch<'ctx> {
    fn new(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        Ok(Self {
            host_slot_ids: ctx.allocate_pinned(MAX_REQUESTS)?,
            host_base_rows: ctx.allocate_pinned(MAX_REQUESTS)?,
            host_dst_rows: ctx.allocate_pinned(MAX_REQUESTS)?,
            host_meta_packed: ctx.allocate_pinned(MAX_REQUESTS)?,
            dev_slot_ids: ctx.allocate(MAX_REQUESTS)?,
            dev_base_rows: ctx.allocate(MAX_REQUESTS)?,
            dev_dst_rows: ctx.allocate(MAX_REQUESTS)?,
            dev_meta_packed: ctx.allocate(MAX_REQUESTS)?,
        })
    }
}

struct StatePools<'ctx> {
    recurrent_slot_stride: usize,
    conv: DeviceBuffer<'ctx, u16>,
    recurrent: DeviceBuffer<'ctx, f32>,
    conv_snapshots: DeviceBuffer<'ctx, u16>,
    zero_conv: DeviceBuffer<'ctx, u16>,
    zero_recurrent: DeviceBuffer<'ctx, f32>,
    delta_replay: Option<GdnDeltaReplayPool<'ctx>>,
}

impl<'ctx> StatePools<'ctx> {
    fn recurrent_rows(slots: usize, recurrent_slot_stride: usize, extra_shared: usize) -> usize {
        1 + slots * recurrent_slot_stride + extra_shared
    }

    /// Bytes of `conv`, `recurrent` and `conv_snapshots`, the pools with one region per slot.
    fn slot_bytes(
        slots: usize,
        conv_slot_stride: usize,
        recurrent_slot_stride: usize,
        extra_shared: usize,
        delta_replay: bool,
    ) -> usize {
        2 * ((slots + 1) * CONV_DIM * 7 + slots * conv_slot_stride * CONV_HISTORY_ELEMENTS)
            + 4 * Self::recurrent_rows(slots, recurrent_slot_stride, extra_shared)
                * RECURRENT_STATE_ELEMENTS
            + if delta_replay {
                GdnDeltaReplayPool::device_bytes(slots)
            } else {
                0
            }
    }

    fn device_bytes(
        slots: usize,
        conv_slot_stride: usize,
        recurrent_slot_stride: usize,
        extra_shared: usize,
        delta_replay: bool,
    ) -> usize {
        Self::slot_bytes(
            slots,
            conv_slot_stride,
            recurrent_slot_stride,
            extra_shared,
            delta_replay,
        ) + 2 * CONV_DIM * 7
            + 4 * recurrent_slot_stride * RECURRENT_STATE_ELEMENTS
    }

    fn new(
        ctx: &'ctx Context,
        slots: usize,
        conv_slot_stride: usize,
        recurrent_slot_stride: usize,
        extra_shared: usize,
        delta_replay: bool,
    ) -> Result<Self, ExecutorError> {
        let delta_replay = if delta_replay {
            Some(GdnDeltaReplayPool::new(ctx, slots)?)
        } else {
            None
        };
        Ok(Self {
            recurrent_slot_stride,
            conv: ctx.allocate((slots + 1) * CONV_DIM * 7)?,
            recurrent: ctx.allocate(
                Self::recurrent_rows(slots, recurrent_slot_stride, extra_shared)
                    * RECURRENT_STATE_ELEMENTS,
            )?,
            conv_snapshots: ctx.allocate(slots * conv_slot_stride * CONV_HISTORY_ELEMENTS)?,
            zero_conv: ctx.allocate(CONV_DIM * 7)?,
            zero_recurrent: ctx.allocate(recurrent_slot_stride * RECURRENT_STATE_ELEMENTS)?,
            delta_replay,
        })
    }

    fn queue_zero_initialization(
        &self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
    ) -> Result<(Duration, Duration), ExecutorError> {
        let mut staged = Duration::ZERO;
        let mut uploaded = Duration::ZERO;
        macro_rules! zero {
            ($type:ty, $target:ident, $len:expr) => {{
                let started = Instant::now();
                let mut host = ctx.allocate_pinned::<$type>($len)?;
                host.as_mut_slice()?.fill(0 as $type);
                staged += started.elapsed();
                let started = Instant::now();
                stream.copy_from_host_async(&host, &self.$target)?;
                uploaded += started.elapsed();
            }};
        }
        zero!(u16, zero_conv, CONV_DIM * 7);
        zero!(
            f32,
            zero_recurrent,
            self.recurrent_slot_stride * RECURRENT_STATE_ELEMENTS
        );
        Ok((staged, uploaded))
    }

    fn zero_slot(&self, stream: &Stream<'ctx>, slot: usize) -> Result<(), ExecutorError> {
        stream.copy_device_range(
            &self.zero_conv,
            0,
            &self.conv,
            (slot + 1) * CONV_DIM * 7,
            CONV_DIM * 7,
        )?;
        // Only the committed row (logical row 0) is read on a fresh slot's first step;
        // every GDN kernel writes snapshot rows before any subsequent commit or step reads them.
        stream.copy_device_range(
            &self.zero_recurrent,
            0,
            &self.recurrent,
            (1 + slot * self.recurrent_slot_stride) * RECURRENT_STATE_ELEMENTS,
            RECURRENT_STATE_ELEMENTS,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceHasPending {
    Unknown,
    AllZero,
    AllOne,
    Mixed,
}

struct Scratch<'ctx> {
    inputs: DeviceBuffer<'ctx, u16>,
    streams_a: DeviceBuffer<'ctx, u16>,
    streams_b: DeviceBuffer<'ctx, u16>,
    /// Dedicated PP peer staging buffer (`[flat, HC_WIDTH]`), allocated only when
    /// `options.pp_peer_double_buffer && pipeline_payload` (Wave Q14; 0 B otherwise).
    peer_staging: Option<DeviceBuffer<'ctx, u16>>,
    /// Dedicated GPU-1 second peer receive slot (`[flat, HC_WIDTH]`), allocated only when
    /// `options.pp_prefill_async_dma && final_head && !mtp_head` (Wave P2; 0 B otherwise).
    peer_recv_staging: Option<DeviceBuffer<'ctx, u16>>,
    /// Dedicated GPU-1 pre-uploaded MTP normed-embed buffer (`[flat, HIDDEN_SIZE]`), allocated
    /// only when `options.pp_prefill_async_dma && mtp_head` (Wave P2; 0 B otherwise).
    mtp_embed_device: Option<DeviceBuffer<'ctx, u16>>,
    normed: DeviceBuffer<'ctx, u16>,
    down_projection: DeviceBuffer<'ctx, u16>,
    lowrank: DeviceBuffer<'ctx, u16>,
    gates: DeviceBuffer<'ctx, u16>,
    pending_block: DeviceBuffer<'ctx, u16>,
    pending_injection: DeviceBuffer<'ctx, u16>,
    attn_input: DeviceBuffer<'ctx, u16>,
    mlp_input: DeviceBuffer<'ctx, u16>,
    qkvz: DeviceBuffer<'ctx, u16>,
    ba: DeviceBuffer<'ctx, u16>,
    a: DeviceBuffer<'ctx, u16>,
    b: DeviceBuffer<'ctx, u16>,
    conv_output: DeviceBuffer<'ctx, u16>,
    q: DeviceBuffer<'ctx, u16>,
    k: DeviceBuffer<'ctx, u16>,
    v: DeviceBuffer<'ctx, u16>,
    prepared_q: DeviceBuffer<'ctx, f32>,
    prepared_k: DeviceBuffer<'ctx, f32>,
    decay: DeviceBuffer<'ctx, f32>,
    beta: DeviceBuffer<'ctx, f32>,
    /// Reusable Wave Q8b `gdn_chunk_cuda` WY prefill workspace (BF16 `w`/`u`, FP32 `g_cum`;
    /// allocated only when `has_gdn && gdn_kernels == GdnKernels::CudaChunk`; 0 B otherwise).
    gdn_chunk_w: Option<DeviceBuffer<'ctx, u16>>,
    gdn_chunk_u: Option<DeviceBuffer<'ctx, u16>>,
    gdn_chunk_g_cum: Option<DeviceBuffer<'ctx, f32>>,
    core: DeviceBuffer<'ctx, u16>,
    gated: DeviceBuffer<'ctx, u16>,
    gdn_output: DeviceBuffer<'ctx, u16>,
    /// One persistent BF16 row buffer per layer: no device copy is needed to inspect a
    /// mismatching token after the range step.
    router_logits: Vec<DeviceBuffer<'ctx, u16>>,
    router_ids: DeviceBuffer<'ctx, i32>,
    router_weights: DeviceBuffer<'ctx, f32>,
    sorted_expert_pairs: DeviceBuffer<'ctx, i32>,
    /// FP32 partials of split-K MoE/GDN GEMV builds and fused-elementwise HC RMS.
    /// Stream-ordered producers and consumers share this allocation, sized for the wider
    /// MoE down projection; fused-exact does not borrow it.
    moe_splitk_partials: DeviceBuffer<'ctx, f32>,
    expert_block_ids: DeviceBuffer<'ctx, i32>,
    expert_block_count: DeviceBuffer<'ctx, i32>,
    expert_act: DeviceBuffer<'ctx, u16>,
    expert_partial: DeviceBuffer<'ctx, u16>,
    /// Fused MLP-input GEMM output `[flat, FUSED_MLP_N]` for
    /// [`SmallGemm::Fused`]; split into the router/shared buffers below.
    small_gemm_fused: DeviceBuffer<'ctx, u16>,
    shared_gate_up: DeviceBuffer<'ctx, u16>,
    shared_hidden: DeviceBuffer<'ctx, u16>,
    shared_output: DeviceBuffer<'ctx, u16>,
    shared_gate: DeviceBuffer<'ctx, u16>,
    conv_indices: DeviceBuffer<'ctx, i32>,
    causal_conv_indices: DeviceBuffer<'ctx, i32>,
    recurrent_indices: DeviceBuffer<'ctx, i32>,
    token_request: DeviceBuffer<'ctx, i32>,
    query_starts: DeviceBuffer<'ctx, i32>,
    conv_accepted: DeviceBuffer<'ctx, i32>,
    recurrent_accepted: DeviceBuffer<'ctx, i32>,
    has_pending: DeviceBuffer<'ctx, i32>,
    ones: DeviceBuffer<'ctx, i32>,
    device_has_pending: DeviceHasPending,
    /// Capture-only isolated-step inputs, one slot per layer after the first.
    inject_streams: DeviceBuffer<'ctx, u16>,
    inject_block: DeviceBuffer<'ctx, u16>,
    inject_injection: DeviceBuffer<'ctx, u16>,
    inject_has_pending: DeviceBuffer<'ctx, i32>,
    head_sample: DeviceBuffer<'ctx, u16>,
    head_logits: DeviceBuffer<'ctx, u16>,
    head_argmax: DeviceBuffer<'ctx, i32>,
    /// Padded output scratch for `--int8-projections` shapes whose N pads to a multiple of 128.
    int8_padded_output: Option<DeviceBuffer<'ctx, u16>>,
    router_ids_history: DeviceBuffer<'ctx, i32>,
    router_weights_history: DeviceBuffer<'ctx, f32>,
    /// `--dump-worst` only (one dummy element otherwise): native MoE inputs.
    moe_input_history: DeviceBuffer<'ctx, u16>,
    diagnostics: bool,
    output_streams: DeviceBuffer<'ctx, u16>,
    output_pending_block: DeviceBuffer<'ctx, u16>,
    output_pending_injection: DeviceBuffer<'ctx, u16>,
    flat: usize,
    output_compact: Box<[Box<[usize]>]>,
    output_tokens: [usize; MAX_REQUESTS],
    output_generation: [u64; MAX_REQUESTS],
    /// Slots staged by the latest step: only their rows are in `streams_a`.
    latest_step: [bool; MAX_REQUESTS],
    /// Wave P4a: true when the latest batched MTP absorb compacted each request's
    /// last row into `streams_a[0..batch]` via `mtp_gather_last_rows_cuda`.
    last_step_head_compacted: bool,
    output_compacted_row: [usize; MAX_REQUESTS],
}

struct GdnFusedNormScratch<'ctx> {
    max_tokens: usize,
    cta_sq: DeviceBuffer<'ctx, f32>,
    cta_done: DeviceBuffer<'ctx, u32>,
}

impl<'ctx> GdnFusedNormScratch<'ctx> {
    fn new(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        max_tokens: usize,
        v_tiles: usize,
    ) -> Result<Self, ExecutorError> {
        let rows = max_tokens.max(1);
        let cta_sq = ctx.allocate::<f32>(rows * 48 * v_tiles)?;
        let done_len = rows * 48;
        let cta_done = ctx.allocate::<u32>(done_len)?;
        let mut zeros = ctx.allocate_pinned::<u32>(done_len)?;
        zeros.as_mut_slice()?.fill(0);
        stream.copy_from_host(&zeros, &cta_done)?;
        Ok(Self {
            max_tokens: rows,
            cta_sq,
            cta_done,
        })
    }
}

#[derive(Clone, Copy)]
struct ScratchConfig {
    layers: usize,
    final_head: bool,
    head_vocab_rows: usize,
    diagnostics: bool,
    fused_gdn: bool,
    gdn_chunk_cuda: bool,
    gdn_fused_norm: bool,
    small_gemm_fused: bool,
    flat: usize,
    decode_slot_stride: usize,
    max_decode_flat: usize,
    slim: bool,
    splitk_partials_elems: usize,
    prefill_last_logits_compact: bool,
    int8_padded_rows: usize,
    peer_staging: bool,
    peer_recv_staging: bool,
    mtp_embed_staging: bool,
}

impl ScratchConfig {
    fn outputs_rows(self) -> usize {
        if self.slim && !self.diagnostics {
            0
        } else {
            self.flat * self.layers
        }
    }

    fn inject_rows(self) -> usize {
        if self.slim {
            1
        } else {
            (self.layers.saturating_sub(1) * self.flat).max(1)
        }
    }

    fn router_logits_layers(self) -> usize {
        if self.slim && !self.diagnostics {
            usize::from(self.layers > 0)
        } else {
            self.layers
        }
    }

    fn splitk_partials_elems(self) -> usize {
        self.splitk_partials_elems
    }

    fn head_logits_rows(self) -> usize {
        if !self.final_head {
            0
        } else if self.prefill_last_logits_compact {
            self.flat.min(MAX_STEP_TOKENS.max(self.max_decode_flat))
        } else {
            self.flat
        }
    }
}

impl<'ctx> Scratch<'ctx> {
    fn device_bytes(cfg: ScratchConfig) -> usize {
        let flat = cfg.flat;
        let outputs = cfg.outputs_rows();
        let head_flat = if cfg.final_head { flat } else { 0 };
        let head_logits_rows = cfg.head_logits_rows();
        let diagnostics_rows = if cfg.diagnostics { outputs } else { 0 };
        let inject = cfg.inject_rows();
        let router_logits_elems = cfg.router_logits_layers() * flat * 512;
        let fused_bf16 = if cfg.small_gemm_fused {
            flat * FUSED_MLP_N
        } else {
            1
        };
        let int8_padded = cfg.int8_padded_rows * INT8_PADDED_N;
        let peer_staging = if cfg.peer_staging { flat * HC_WIDTH } else { 0 };
        let peer_recv_staging = if cfg.peer_recv_staging {
            flat * HC_WIDTH
        } else {
            0
        };
        let mtp_embed_staging = if cfg.mtp_embed_staging {
            flat * HIDDEN_SIZE
        } else {
            0
        };
        let bf16 = flat
            * (5 * HC_WIDTH
                + 336
                + 320
                + 5 * HIDDEN_SIZE
                + HC_STREAMS
                + QKVZ_WIDTH
                + 96
                + 2 * 48
                + CONV_DIM
                + 2 * 2048
                + 3 * 6144
                + 10 * 640
                + 10 * HIDDEN_SIZE
                + 1280
                + 640
                + 1)
            + fused_bf16
            + router_logits_elems
            + (head_flat * HIDDEN_SIZE).max(1)
            + (head_logits_rows * cfg.head_vocab_rows).max(1)
            + (diagnostics_rows * HIDDEN_SIZE).max(1)
            + (outputs * HC_WIDTH).max(1)
            + (outputs * HIDDEN_SIZE).max(1)
            + (outputs * HC_STREAMS).max(1)
            + inject * (HC_WIDTH + HIDDEN_SIZE + HC_STREAMS)
            + int8_padded
            + peer_staging
            + peer_recv_staging
            + mtp_embed_staging;
        let prepared = if cfg.fused_gdn {
            flat * (2 * 2048 + 2 * 48)
        } else {
            4
        };
        let gdn_chunk_bytes = if cfg.gdn_chunk_cuda {
            gdn_chunk_cuda::GdnChunkCudaBackend::workspace_bytes(flat)
        } else {
            0
        };
        let gdn_fused_norm_bytes = if cfg.gdn_fused_norm {
            cfg.max_decode_flat.max(1) * 48 * (16 + 1) * size_of::<u32>()
        } else {
            0
        };
        let four_byte = flat * (10 + 10 + 3 + 10 * 16 + 10)
            + cfg.splitk_partials_elems()
            + MAX_REQUESTS * (1 + 2 * cfg.decode_slot_stride + 1 + 2)
            + 1
            + 1
            + inject
            + head_flat.max(1)
            + (outputs * 10).max(1)
            + (outputs * 10).max(1)
            + prepared;
        2 * bf16 + 4 * four_byte + gdn_chunk_bytes + gdn_fused_norm_bytes
    }

    /// Step-output snapshots are kept for every executed layer (or omitted as 1-element
    /// placeholders under `--qwen-slim-scratch`).
    fn new(ctx: &'ctx Context, cfg: ScratchConfig) -> Result<Self, ExecutorError> {
        let flat = cfg.flat;
        let outputs = cfg.outputs_rows();
        let head_flat = if cfg.final_head { flat } else { 0 };
        let head_logits_rows = cfg.head_logits_rows();
        let diagnostics_rows = if cfg.diagnostics { outputs } else { 0 };
        let inject = cfg.inject_rows();
        Ok(Self {
            inputs: ctx.allocate(flat * HC_WIDTH)?,
            streams_a: ctx.allocate(flat * HC_WIDTH)?,
            streams_b: ctx.allocate(flat * HC_WIDTH)?,
            peer_staging: cfg
                .peer_staging
                .then(|| ctx.allocate(flat * HC_WIDTH))
                .transpose()?,
            peer_recv_staging: cfg
                .peer_recv_staging
                .then(|| ctx.allocate(flat * HC_WIDTH))
                .transpose()?,
            mtp_embed_device: cfg
                .mtp_embed_staging
                .then(|| ctx.allocate(flat * HIDDEN_SIZE))
                .transpose()?,
            normed: ctx.allocate(flat * HC_WIDTH)?,
            down_projection: ctx.allocate(flat * 336)?,
            lowrank: ctx.allocate(flat * 320)?,
            gates: ctx.allocate(flat * HC_WIDTH)?,
            pending_block: ctx.allocate(flat * HIDDEN_SIZE)?,
            pending_injection: ctx.allocate(flat * HC_STREAMS)?,
            attn_input: ctx.allocate(flat * HIDDEN_SIZE)?,
            mlp_input: ctx.allocate(flat * HIDDEN_SIZE)?,
            qkvz: ctx.allocate(flat * QKVZ_WIDTH)?,
            ba: ctx.allocate(flat * 96)?,
            a: ctx.allocate(flat * 48)?,
            b: ctx.allocate(flat * 48)?,
            conv_output: ctx.allocate(flat * CONV_DIM)?,
            q: ctx.allocate(flat * 2048)?,
            k: ctx.allocate(flat * 2048)?,
            v: ctx.allocate(flat * 6144)?,
            prepared_q: ctx.allocate(if cfg.fused_gdn { flat * 2048 } else { 1 })?,
            prepared_k: ctx.allocate(if cfg.fused_gdn { flat * 2048 } else { 1 })?,
            decay: ctx.allocate(if cfg.fused_gdn { flat * 48 } else { 1 })?,
            beta: ctx.allocate(if cfg.fused_gdn { flat * 48 } else { 1 })?,
            gdn_chunk_w: cfg
                .gdn_chunk_cuda
                .then(|| ctx.allocate(flat * 48 * 128))
                .transpose()?,
            gdn_chunk_u: cfg
                .gdn_chunk_cuda
                .then(|| ctx.allocate(flat * 48 * 128))
                .transpose()?,
            gdn_chunk_g_cum: cfg
                .gdn_chunk_cuda
                .then(|| ctx.allocate(flat * 48))
                .transpose()?,
            core: ctx.allocate(flat * 6144)?,
            gated: ctx.allocate(flat * 6144)?,
            gdn_output: ctx.allocate(flat * HIDDEN_SIZE)?,
            router_logits: if cfg.slim && !cfg.diagnostics && cfg.layers > 0 {
                let shared = ctx.allocate(flat * 512)?;
                (0..cfg.layers).map(|_| shared.share()).collect()
            } else {
                (0..cfg.layers)
                    .map(|_| ctx.allocate(flat * 512))
                    .collect::<Result<_, _>>()?
            },
            router_ids: ctx.allocate(flat * 10)?,
            router_weights: ctx.allocate(flat * 10)?,
            sorted_expert_pairs: ctx.allocate(flat * 10 * 16)?,
            moe_splitk_partials: ctx.allocate(cfg.splitk_partials_elems())?,
            expert_block_ids: ctx.allocate(flat * 10)?,
            expert_block_count: ctx.allocate(1)?,
            expert_act: ctx.allocate(flat * 10 * 640)?,
            expert_partial: ctx.allocate(flat * 10 * HIDDEN_SIZE)?,
            small_gemm_fused: ctx.allocate(if cfg.small_gemm_fused {
                flat * FUSED_MLP_N
            } else {
                1
            })?,
            shared_gate_up: ctx.allocate(flat * 1280)?,
            shared_hidden: ctx.allocate(flat * 640)?,
            shared_output: ctx.allocate(flat * HIDDEN_SIZE)?,
            shared_gate: ctx.allocate(flat)?,
            conv_indices: ctx.allocate(MAX_REQUESTS)?,
            causal_conv_indices: ctx.allocate(MAX_REQUESTS * cfg.decode_slot_stride)?,
            recurrent_indices: ctx.allocate(MAX_REQUESTS * cfg.decode_slot_stride)?,
            token_request: ctx.allocate(flat)?,
            query_starts: ctx.allocate(MAX_REQUESTS + 1)?,
            conv_accepted: ctx.allocate(MAX_REQUESTS)?,
            recurrent_accepted: ctx.allocate(MAX_REQUESTS)?,
            has_pending: ctx.allocate(flat)?,
            ones: ctx.allocate(flat)?,
            device_has_pending: DeviceHasPending::Unknown,
            inject_streams: ctx.allocate(inject * HC_WIDTH)?,
            inject_block: ctx.allocate(inject * HIDDEN_SIZE)?,
            inject_injection: ctx.allocate(inject * HC_STREAMS)?,
            inject_has_pending: ctx.allocate(inject)?,
            // Zero-length buffers are rejected; one dummy element stands in when unused.
            head_sample: ctx.allocate((head_flat * HIDDEN_SIZE).max(1))?,
            head_logits: ctx.allocate((head_logits_rows * cfg.head_vocab_rows).max(1))?,
            head_argmax: ctx.allocate(head_flat.max(1))?,
            int8_padded_output: (cfg.int8_padded_rows > 0)
                .then(|| ctx.allocate(cfg.int8_padded_rows * INT8_PADDED_N))
                .transpose()?,
            router_ids_history: ctx.allocate((outputs * 10).max(1))?,
            router_weights_history: ctx.allocate((outputs * 10).max(1))?,
            moe_input_history: ctx.allocate((diagnostics_rows * HIDDEN_SIZE).max(1))?,
            diagnostics: cfg.diagnostics,
            output_streams: ctx.allocate((outputs * HC_WIDTH).max(1))?,
            output_pending_block: ctx.allocate((outputs * HIDDEN_SIZE).max(1))?,
            output_pending_injection: ctx.allocate((outputs * HC_STREAMS).max(1))?,
            flat,
            output_compact: (0..MAX_REQUESTS)
                .map(|_| vec![0; flat].into_boxed_slice())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            output_tokens: [0; MAX_REQUESTS],
            output_generation: [0; MAX_REQUESTS],
            latest_step: [false; MAX_REQUESTS],
            last_step_head_compacted: false,
            output_compacted_row: [0; MAX_REQUESTS],
        })
    }

    /// Copies the layer's step outputs into its rows of the output arrays. Rows are in compact
    /// token order, so each array is one copy per layer whatever the batch shape.
    fn save_snapshots(
        &self,
        stream: &Stream<'ctx>,
        position: usize,
        tokens: usize,
    ) -> Result<(), ExecutorError> {
        let first = position * self.flat;
        for (source, target, width) in [
            (&self.streams_b, &self.output_streams, HC_WIDTH),
            (&self.pending_block, &self.output_pending_block, HIDDEN_SIZE),
            (
                &self.pending_injection,
                &self.output_pending_injection,
                HC_STREAMS,
            ),
        ] {
            stream.copy_device_range(source, 0, target, first * width, tokens * width)?;
        }
        stream.copy_device_range(
            &self.router_ids,
            0,
            &self.router_ids_history,
            first * 10,
            tokens * 10,
        )?;
        stream.copy_device_range(
            &self.router_weights,
            0,
            &self.router_weights_history,
            first * 10,
            tokens * 10,
        )?;
        if self.diagnostics {
            // save_snapshots runs right after launch_moe, while mlp_input holds this layer's rows.
            stream.copy_device_range(
                &self.mlp_input,
                0,
                &self.moe_input_history,
                first * HIDDEN_SIZE,
                tokens * HIDDEN_SIZE,
            )?;
        }
        Ok(())
    }
}

/// Per-layer inputs of isolated requests: `[layer - 1, compact token, ...]`, staged with the
/// step's inputs and copied over the previous layer's outputs before each layer's entry combine.
struct LayerInputs<'ctx> {
    flat: usize,
    /// Whether the current step has any isolated request.
    used: bool,
    /// (first compact row, tokens) of each isolated request in the current step.
    rows: Vec<(usize, usize)>,
    staged_streams: PinnedBuffer<'ctx, u16>,
    staged_block: PinnedBuffer<'ctx, u16>,
    staged_injection: PinnedBuffer<'ctx, u16>,
    streams: DeviceBuffer<'ctx, u16>,
    block: DeviceBuffer<'ctx, u16>,
    injection: DeviceBuffer<'ctx, u16>,
}

impl<'ctx> LayerInputs<'ctx> {
    const TOKEN_ELEMENTS: usize = HC_WIDTH + HIDDEN_SIZE + HC_STREAMS;

    fn device_bytes(layers: usize, flat: usize) -> usize {
        2 * layers.saturating_sub(1).max(1) * flat * Self::TOKEN_ELEMENTS
    }

    fn new(ctx: &'ctx Context, layers: usize, flat: usize) -> Result<Self, ExecutorError> {
        let rows = layers.saturating_sub(1).max(1) * flat;
        Ok(Self {
            flat,
            used: false,
            rows: Vec::new(),
            staged_streams: ctx.allocate_pinned(rows * HC_WIDTH)?,
            staged_block: ctx.allocate_pinned(rows * HIDDEN_SIZE)?,
            staged_injection: ctx.allocate_pinned(rows * HC_STREAMS)?,
            streams: ctx.allocate(rows * HC_WIDTH)?,
            block: ctx.allocate(rows * HIDDEN_SIZE)?,
            injection: ctx.allocate(rows * HC_STREAMS)?,
        })
    }

    fn stage(
        &mut self,
        batch: &[DecodeRequest],
        compact: &[Box<[usize]>],
    ) -> Result<(), ExecutorError> {
        let flat = self.flat;
        self.rows.clear();
        for decode in batch
            .iter()
            .filter(|decode| !decode.layer_inputs.is_empty())
        {
            let slot = decode.request.slot_index();
            // A request's tokens are contiguous in compact order (stage_inputs).
            self.rows.push((compact[slot][0], decode.token_count()));
            for (layer, input) in decode.layer_inputs.iter().enumerate() {
                for token in 0..decode.token_count() {
                    let row = layer * flat + compact[slot][token];
                    for (source, target, width) in [
                        (&input.streams_bf16, &mut self.staged_streams, HC_WIDTH),
                        (&input.block_bf16, &mut self.staged_block, HIDDEN_SIZE),
                        (
                            &input.injection_bf16,
                            &mut self.staged_injection,
                            HC_STREAMS,
                        ),
                    ] {
                        target.as_mut_slice()?[row * width..(row + 1) * width]
                            .copy_from_slice(&source[token * width..(token + 1) * width]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Overwrites the isolated requests' rows of the layer at `position`'s entry buffers.
    fn apply(
        &self,
        stream: &Stream<'ctx>,
        scratch: &Scratch<'ctx>,
        position: usize,
    ) -> Result<(), ExecutorError> {
        let flat = self.flat;
        for &(first, tokens) in &self.rows {
            let row = (position - 1) * flat + first;
            for (source, target, width) in [
                (&self.streams, &scratch.streams_b, HC_WIDTH),
                (&self.block, &scratch.pending_block, HIDDEN_SIZE),
                (&self.injection, &scratch.pending_injection, HC_STREAMS),
            ] {
                stream.copy_device_range(
                    source,
                    row * width,
                    target,
                    first * width,
                    tokens * width,
                )?;
            }
        }
        Ok(())
    }
}

struct Staging<'ctx> {
    inputs: PinnedBuffer<'ctx, u16>,
    pending_block: PinnedBuffer<'ctx, u16>,
    pending_injection: PinnedBuffer<'ctx, u16>,
    conv_indices: PinnedBuffer<'ctx, i32>,
    causal_conv_indices: PinnedBuffer<'ctx, i32>,
    recurrent_indices: PinnedBuffer<'ctx, i32>,
    token_request: PinnedBuffer<'ctx, i32>,
    query_starts: PinnedBuffer<'ctx, i32>,
    conv_accepted: PinnedBuffer<'ctx, i32>,
    recurrent_accepted: PinnedBuffer<'ctx, i32>,
    has_pending: PinnedBuffer<'ctx, i32>,
    ones: PinnedBuffer<'ctx, i32>,
}

/// Element counts of the staging prefix one step reads on device. Per-request
/// index buffers keep their `request * MAX_TOKENS` row layout, so their
/// prefix is `batch * MAX_TOKENS`, not the compact token count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StagingLengths {
    pub inputs: usize,
    pub pending_block: usize,
    pub pending_injection: usize,
    pub per_request: usize,
    pub per_request_tokens: usize,
    pub query_starts: usize,
    pub has_pending: usize,
    pub ones: usize,
}

#[cfg(test)]
pub(crate) fn staging_lengths(batch: usize, total_tokens: usize) -> StagingLengths {
    staging_lengths_with_stride(batch, total_tokens, MAX_TOKENS)
}

pub(crate) fn staging_lengths_with_stride(
    batch: usize,
    total_tokens: usize,
    slot_stride: usize,
) -> StagingLengths {
    StagingLengths {
        inputs: total_tokens * HC_WIDTH,
        pending_block: total_tokens * HIDDEN_SIZE,
        pending_injection: total_tokens * HC_STREAMS,
        per_request: batch,
        per_request_tokens: batch * slot_stride,
        query_starts: batch + 1,
        has_pending: total_tokens,
        ones: total_tokens,
    }
}

impl<'ctx> Staging<'ctx> {
    fn new(ctx: &'ctx Context, flat: usize, slot_stride: usize) -> Result<Self, ExecutorError> {
        Ok(Self {
            inputs: ctx.allocate_pinned(flat * HC_WIDTH)?,
            pending_block: ctx.allocate_pinned(flat * HIDDEN_SIZE)?,
            pending_injection: ctx.allocate_pinned(flat * HC_STREAMS)?,
            conv_indices: ctx.allocate_pinned(MAX_REQUESTS)?,
            causal_conv_indices: ctx.allocate_pinned(MAX_REQUESTS * slot_stride)?,
            recurrent_indices: ctx.allocate_pinned(MAX_REQUESTS * slot_stride)?,
            token_request: ctx.allocate_pinned(flat)?,
            query_starts: ctx.allocate_pinned(MAX_REQUESTS + 1)?,
            conv_accepted: ctx.allocate_pinned(MAX_REQUESTS)?,
            recurrent_accepted: ctx.allocate_pinned(MAX_REQUESTS)?,
            has_pending: ctx.allocate_pinned(flat)?,
            ones: ctx.allocate_pinned(flat)?,
        })
    }
}

/// One token's HC streams from the BF16 embedding table: vLLM repeats the row once per stream
/// (model.py:539-540). `id` is in range (checked by the caller).
/// Starts paging in token `id`'s embedding row (bounds-checked hint; an
/// out-of-range id is skipped here and still rejected by batch validation).
fn prefetch_embedding_row(table: &[u8], id: i64) {
    let Ok(id) = usize::try_from(id) else { return };
    let row = id * HIDDEN_SIZE * 2;
    if let Some(bytes) = table.get(row..row + HIDDEN_SIZE * 2) {
        crate::host_tensors::prefetch_mapped(bytes);
    }
}

fn embed_token(table: &[u8], id: i64, target: &mut [u16]) {
    crate::ple::embed_token_row(table, id, HIDDEN_SIZE, target);
}

fn has_unequal_w13_global_scales(shape: &[std::num::NonZeroU64], bytes: &[u8]) -> bool {
    if shape.len() != 2 || shape[1].get() != 2 {
        return false;
    }
    if bytes.len() != (shape[0].get() as usize) * 8 {
        return true;
    }
    bytes.chunks_exact(8).any(|pair| {
        let gate = f32::from_bits(u32::from_le_bytes(pair[0..4].try_into().unwrap()));
        let up = f32::from_bits(u32::from_le_bytes(pair[4..8].try_into().unwrap()));
        gate != up
    })
}

fn upload_tensor<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    name: &str,
    dtype: DType,
    bytes: &[u8],
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
) -> Result<(Duration, Duration), ExecutorError> {
    let elements = bytes.len() / dtype.byte_width() as usize;
    let mut staged = Duration::ZERO;
    let mut uploaded = Duration::ZERO;
    macro_rules! upload {
        ($type:ty, $variant:ident, $convert:expr) => {{
            let started = Instant::now();
            let mut host = ctx.allocate_pinned::<$type>(elements)?;
            for (target, source) in host
                .as_mut_slice()?
                .iter_mut()
                .zip(bytes.chunks_exact(std::mem::size_of::<$type>()))
            {
                *target = $convert(source);
            }
            staged += started.elapsed();
            let started = Instant::now();
            let device = ctx.allocate::<$type>(elements)?;
            stream.copy_from_host_async(&host, &device)?;
            tensors.insert(name.to_owned(), TensorBuffer::$variant(device));
            uploaded += started.elapsed();
        }};
    }
    match dtype {
        DType::U8 | DType::Fp8E4m3 => upload!(u8, U8, |source: &[u8]| source[0]),
        DType::I8 => upload!(i8, I8, |source: &[u8]| source[0] as i8),
        DType::I32 => upload!(i32, I32, |source: &[u8]| i32::from_le_bytes(
            source.try_into().unwrap()
        )),
        DType::I64 => upload!(i64, I64, |source: &[u8]| i64::from_le_bytes(
            source.try_into().unwrap()
        )),
        DType::Bf16 | DType::F16 => upload!(u16, Bf16, |source: &[u8]| u16::from_le_bytes(
            source.try_into().unwrap()
        )),
        DType::F32 => upload!(f32, F32, |source: &[u8]| f32::from_bits(
            u32::from_le_bytes(source.try_into().unwrap())
        )),
    }
    Ok((staged, uploaded))
}

fn split_parallel_load_wall(
    load_wall: Duration,
    read_ns: u128,
    hash_ns: u128,
    had_ranges: bool,
) -> (Duration, Duration) {
    if !had_ranges {
        return (Duration::ZERO, Duration::ZERO);
    }
    let wall_ns = load_wall.as_nanos();
    if wall_ns == 0 {
        return (Duration::ZERO, Duration::ZERO);
    }
    let total_work_ns = read_ns.saturating_add(hash_ns);
    let hashed_ns = if total_work_ns > 0 {
        let proportional = wall_ns
            .checked_mul(hash_ns)
            .map(|product| product / total_work_ns)
            .unwrap_or_else(|| {
                ((wall_ns as f64) * (hash_ns as f64) / (total_work_ns as f64)) as u128
            });
        proportional.clamp(1, wall_ns)
    } else {
        (wall_ns / 2).max(1)
    };
    let hashed = Duration::new(
        (hashed_ns / 1_000_000_000) as u64,
        (hashed_ns % 1_000_000_000) as u32,
    );
    let staged = load_wall.saturating_sub(hashed);
    (staged, hashed)
}

/// Ping-pong double-buffered uploader for checkpoint-backed device tensor groups.
///
/// Allocates two pinned staging buffers when `device_total > staging_bytes` (falling
/// back cleanly to one buffer if the second allocation fails), so parallel `pread + sha256`
/// into slot `s` overlaps with asynchronous H2D DMA from slot `1 - s`.
struct DeviceGroupUploader<'ctx> {
    staging_buffers: Vec<PinnedBuffer<'ctx, u8>>,
    slot_events: Vec<Option<Event<'ctx>>>,
    slot_index: usize,
    staging_bytes: usize,
}

impl<'ctx> DeviceGroupUploader<'ctx> {
    fn new(
        ctx: &'ctx Context,
        device_total: u64,
        device_largest: u64,
        max_staged_bytes: usize,
    ) -> Result<Self, ExecutorError> {
        if device_total == 0 {
            return Ok(Self {
                staging_buffers: Vec::new(),
                slot_events: Vec::new(),
                slot_index: 0,
                staging_bytes: 0,
            });
        }
        let staging_bytes = device_total
            .min(max_staged_bytes as u64)
            .max(device_largest) as usize;
        let mut staging_buffers = Vec::with_capacity(2);
        staging_buffers.push(ctx.allocate_pinned::<u8>(staging_bytes)?);
        if device_total > staging_bytes as u64
            && let Ok(second) = ctx.allocate_pinned::<u8>(staging_bytes)
        {
            staging_buffers.push(second);
        }
        let slot_events = (0..staging_buffers.len()).map(|_| None).collect();
        Ok(Self {
            staging_buffers,
            slot_events,
            slot_index: 0,
            staging_bytes,
        })
    }

    fn staging_capacity(&self) -> usize {
        self.staging_bytes
    }

    #[cfg(test)]
    fn slot_count(&self) -> usize {
        self.staging_buffers.len()
    }

    fn enqueue_group(
        &mut self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        group: Vec<(DeviceTensorDescriptor, Vec<DeviceRangeSource>)>,
        tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
    ) -> Result<(Duration, Duration, Duration), ExecutorError> {
        if group.is_empty() {
            return Ok((Duration::ZERO, Duration::ZERO, Duration::ZERO));
        }
        let slot = self.slot_index;
        let mut uploaded = Duration::ZERO;
        if let Some(prev) = self.slot_events[slot].take() {
            let wait_started = Instant::now();
            if let Err(error) = prev.synchronize() {
                self.abort(stream);
                return Err(error.into());
            }
            uploaded += wait_started.elapsed();
        }
        let (staged, hashed, enqueued) = match enqueue_device_group(
            ctx,
            stream,
            &mut self.staging_buffers[slot],
            group,
            tensors,
        ) {
            Ok(timings) => timings,
            Err(error) => {
                self.abort(stream);
                return Err(error);
            }
        };
        uploaded += enqueued;
        let event = match stream.record_event() {
            Ok(event) => event,
            Err(error) => {
                self.abort(stream);
                return Err(error.into());
            }
        };
        self.slot_events[slot] = Some(event);
        self.slot_index = (slot + 1) % self.staging_buffers.len();
        Ok((staged, hashed, uploaded))
    }

    /// Waits for every remaining in-flight ping-pong slot to complete so all pinned
    /// staging buffers are cleanly idle before drop and `weight_upload_seconds`
    /// honestly includes final H2D completion.
    fn finish(&mut self, stream: &Stream<'ctx>) -> Result<Duration, ExecutorError> {
        let count = self.slot_events.len();
        let mut waited = Duration::ZERO;
        for offset in 0..count {
            let idx = (self.slot_index + offset) % count;
            if let Some(event) = self.slot_events[idx].take() {
                let wait_started = Instant::now();
                if let Err(error) = event.synchronize() {
                    self.abort(stream);
                    return Err(error.into());
                }
                waited += wait_started.elapsed();
            }
        }
        Ok(waited)
    }

    /// Drains all in-flight and pending work on `stream` before returning an error
    /// so no pinned staging buffer is ever dropped while `HostInFlight`.
    fn abort(&mut self, stream: &Stream<'ctx>) {
        let _ = stream.synchronize();
        for event in &mut self.slot_events {
            *event = None;
        }
    }
}

fn enqueue_device_group<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    staging: &mut PinnedBuffer<'ctx, u8>,
    group: Vec<(DeviceTensorDescriptor, Vec<DeviceRangeSource>)>,
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
) -> Result<(Duration, Duration, Duration), ExecutorError> {
    if group.is_empty() {
        return Ok((Duration::ZERO, Duration::ZERO, Duration::ZERO));
    }

    struct RangeTask<'a> {
        tensor_idx: usize,
        range_idx: usize,
        target: &'a mut [u8],
        source: DeviceRangeSource<'a>,
        expected_sha256: Sha256,
    }

    let prep_started = Instant::now();
    let mut prepared = Vec::with_capacity(group.len());
    let mut tasks = Vec::new();
    let mut zero_tails = Vec::new();
    let mut remaining = staging.as_mut_bytes()?;
    let mut staging_start = 0usize;
    for (tensor_idx, (descriptor, sources)) in group.into_iter().enumerate() {
        if sources.len() != descriptor.ranges.len() {
            return Err(ExecutorError::InvalidPackage(format!(
                "device range count mismatch for {}",
                descriptor.name
            )));
        }
        let mut range_bytes = 0usize;
        for (source, range) in sources.iter().zip(&descriptor.ranges) {
            let expected_length = usize::try_from(range.byte_length).map_err(|_| {
                ExecutorError::InvalidPackage(format!(
                    "device range byte length overflow for {}",
                    descriptor.name
                ))
            })?;
            if source.byte_length != expected_length {
                return Err(ExecutorError::InvalidPackage(format!(
                    "device range length mismatch for {}",
                    descriptor.name
                )));
            }
            range_bytes = range_bytes.checked_add(source.byte_length).ok_or_else(|| {
                ExecutorError::InvalidPackage(format!(
                    "device range byte length overflow for {}",
                    descriptor.name
                ))
            })?;
        }
        let zero_tail = usize::try_from(descriptor.zero_tail_bytes).map_err(|_| {
            ExecutorError::InvalidPackage(format!(
                "device zero tail byte length overflow for {}",
                descriptor.name
            ))
        })?;
        let byte_length = range_bytes.checked_add(zero_tail).ok_or_else(|| {
            ExecutorError::InvalidPackage(format!(
                "device tensor byte length overflow for {}",
                descriptor.name
            ))
        })?;
        if byte_length > remaining.len() {
            return Err(ExecutorError::InvalidPackage(
                "device range group exceeds its pinned staging buffer".to_owned(),
            ));
        }
        let rest = std::mem::take(&mut remaining);
        let (mut tensor_slice, rest) = rest.split_at_mut(byte_length);
        remaining = rest;
        for (range_idx, (source, range)) in sources.into_iter().zip(&descriptor.ranges).enumerate()
        {
            let (target, tail) = tensor_slice.split_at_mut(source.byte_length);
            tensor_slice = tail;
            tasks.push(RangeTask {
                tensor_idx,
                range_idx,
                target,
                source,
                expected_sha256: range.sha256,
            });
        }
        if !tensor_slice.is_empty() {
            zero_tails.push(tensor_slice);
        }
        prepared.push((descriptor, staging_start, byte_length));
        staging_start += byte_length;
    }
    let prep_elapsed = prep_started.elapsed();

    let had_ranges = !tasks.is_empty();
    let (load_staged, hashed) = if had_ranges {
        let load_started = Instant::now();
        // Pre-group consecutive equal-length ranges into batches of up to 8 while
        // preserving strictly ascending `(tensor_idx, range_idx)` order within and
        // across batches so AVX2 multi-buffer SHA-256 runs at full width.
        let mut batches: Vec<Vec<RangeTask<'_>>> = Vec::new();
        for task in tasks {
            let fits_last = batches
                .last()
                .is_some_and(|batch| batch.len() < 8 && batch[0].target.len() == task.target.len());
            if fits_last {
                batches.last_mut().unwrap().push(task);
            } else {
                let mut batch = Vec::with_capacity(8);
                batch.push(task);
                batches.push(batch);
            }
        }
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(batches.len().max(1));
        let queue = Mutex::new(batches.into_iter().enumerate());
        let earliest_failed_batch = AtomicUsize::new(usize::MAX);
        let prepared_ref = &prepared;
        let (total_read_ns, total_hash_ns, first_error) = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let queue = &queue;
                    let earliest_failed_batch = &earliest_failed_batch;
                    scope.spawn(move || {
                        let mut read_ns: u128 = 0;
                        let mut hash_ns: u128 = 0;
                        let mut error: Option<(usize, usize, ExecutorError)> = None;
                        loop {
                            if earliest_failed_batch.load(Ordering::Acquire) != usize::MAX {
                                break;
                            }
                            let next_batch = {
                                let mut guard = queue.lock().expect("device range queue poisoned");
                                if earliest_failed_batch.load(Ordering::Acquire) != usize::MAX {
                                    break;
                                }
                                guard.next()
                            };
                            let Some((batch_idx, mut batch)) = next_batch else {
                                break;
                            };

                            let read_started = Instant::now();
                            let mut read_err: Option<(usize, (usize, usize, ExecutorError))> = None;
                            let mut cancelled_before_read = false;
                            for (pos, task) in batch.iter_mut().enumerate() {
                                if batch_idx >= earliest_failed_batch.load(Ordering::Acquire) {
                                    cancelled_before_read = true;
                                    break;
                                }
                                if let Err(source_error) = task
                                    .source
                                    .file
                                    .read_exact_at(task.target, task.source.offset)
                                {
                                    read_err = Some((
                                        pos,
                                        (
                                            task.tensor_idx,
                                            task.range_idx,
                                            ExecutorError::Io {
                                                path: task.source.path.to_owned(),
                                                source: source_error,
                                            },
                                        ),
                                    ));
                                    break;
                                }
                            }
                            read_ns += read_started.elapsed().as_nanos();
                            if cancelled_before_read {
                                break;
                            }
                            if let Some((err_pos, io_err)) = read_err {
                                earliest_failed_batch.fetch_min(batch_idx, Ordering::AcqRel);
                                // Check whether any earlier task in this batch already had a
                                // HashMismatch so `(tensor_idx, range_idx)` error precedence
                                // remains exact even when I/O error and corruption share a batch.
                                let mut earlier_hash_err = None;
                                if err_pos > 0 {
                                    let mut slices: [&[u8]; 8] = [&[]; 8];
                                    for (slot, task) in slices.iter_mut().zip(&batch[..err_pos]) {
                                        *slot = task.target;
                                    }
                                    let hash_started = Instant::now();
                                    let digests = sha256_equal_batch(&slices[..err_pos]);
                                    hash_ns += hash_started.elapsed().as_nanos();
                                    for (task, actual) in batch[..err_pos].iter().zip(digests) {
                                        if actual != task.expected_sha256 {
                                            earlier_hash_err = Some((
                                                task.tensor_idx,
                                                task.range_idx,
                                                PackageError::HashMismatch(
                                                    prepared_ref[task.tensor_idx].0.name.clone(),
                                                )
                                                .into(),
                                            ));
                                            break;
                                        }
                                    }
                                }
                                error = Some(earlier_hash_err.unwrap_or(io_err));
                                break;
                            }

                            if batch_idx >= earliest_failed_batch.load(Ordering::Acquire) {
                                break;
                            }

                            let mut slices: [&[u8]; 8] = [&[]; 8];
                            for (slot, task) in slices.iter_mut().zip(&batch) {
                                *slot = task.target;
                            }
                            let hash_started = Instant::now();
                            let digests = sha256_equal_batch(&slices[..batch.len()]);
                            hash_ns += hash_started.elapsed().as_nanos();

                            let mut hash_err = None;
                            for (task, actual) in batch.iter().zip(digests) {
                                if actual != task.expected_sha256 {
                                    hash_err = Some((
                                        task.tensor_idx,
                                        task.range_idx,
                                        PackageError::HashMismatch(
                                            prepared_ref[task.tensor_idx].0.name.clone(),
                                        )
                                        .into(),
                                    ));
                                    break;
                                }
                            }
                            if let Some(mismatch) = hash_err {
                                earliest_failed_batch.fetch_min(batch_idx, Ordering::AcqRel);
                                error = Some(mismatch);
                                break;
                            }
                            for task in &batch {
                                drop_device_range_page_cache(&task.source);
                            }
                        }
                        (read_ns, hash_ns, error)
                    })
                })
                .collect();
            let mut total_read_ns: u128 = 0;
            let mut total_hash_ns: u128 = 0;
            let mut first_error: Option<(usize, usize, ExecutorError)> = None;
            for handle in handles {
                let (read_ns, hash_ns, worker_error) =
                    handle.join().expect("device range worker panicked");
                total_read_ns += read_ns;
                total_hash_ns += hash_ns;
                if let Some(candidate) = worker_error {
                    let earlier = match &first_error {
                        None => true,
                        Some((tensor_idx, range_idx, _)) => {
                            (candidate.0, candidate.1) < (*tensor_idx, *range_idx)
                        }
                    };
                    if earlier {
                        first_error = Some(candidate);
                    }
                }
            }
            (total_read_ns, total_hash_ns, first_error)
        });
        if let Some((_, _, error)) = first_error {
            return Err(error);
        }
        let load_wall = load_started.elapsed();
        split_parallel_load_wall(load_wall, total_read_ns, total_hash_ns, true)
    } else {
        (Duration::ZERO, Duration::ZERO)
    };

    let zero_started = Instant::now();
    for tail in zero_tails {
        tail.fill(0);
    }
    let staged = prep_elapsed + load_staged + zero_started.elapsed();

    let mut uploaded = Duration::ZERO;
    for (descriptor, start, len) in prepared {
        let name = &descriptor.name;
        macro_rules! upload {
            ($type:ty, $variant:ident) => {{
                let device = ctx.allocate::<$type>(len / std::mem::size_of::<$type>())?;
                let started = Instant::now();
                stream.copy_from_host_bytes_async(staging, start, &device)?;
                uploaded += started.elapsed();
                tensors.insert(name.clone(), TensorBuffer::$variant(device));
            }};
        }
        match descriptor.dtype {
            DType::U8 | DType::Fp8E4m3 => upload!(u8, U8),
            DType::I8 => upload!(i8, I8),
            DType::I32 => upload!(i32, I32),
            DType::I64 => upload!(i64, I64),
            DType::Bf16 | DType::F16 => upload!(u16, Bf16),
            DType::F32 => upload!(f32, F32),
        }
    }
    Ok((staged, hashed, uploaded))
}

#[cfg(test)]
fn upload_device_group<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    staging: &mut PinnedBuffer<'ctx, u8>,
    group: Vec<(DeviceTensorDescriptor, Vec<DeviceRangeSource>)>,
    tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
) -> Result<(Duration, Duration, Duration), ExecutorError> {
    if group.is_empty() {
        return Ok((Duration::ZERO, Duration::ZERO, Duration::ZERO));
    }
    let (staged, hashed, mut uploaded) =
        match enqueue_device_group(ctx, stream, staging, group, tensors) {
            Ok(timings) => timings,
            Err(error) => {
                let _ = stream.synchronize();
                return Err(error);
            }
        };
    let started = Instant::now();
    stream.record_event()?.synchronize()?;
    uploaded += started.elapsed();
    Ok((staged, hashed, uploaded))
}

fn validate_package(
    package: &ValidatedPackage<'_>,
    layers: &[u32],
    ple_layer: Option<u32>,
    qsa_layers: &[u32],
    host: Option<&HostTensors>,
) -> Result<(), ExecutorError> {
    match package.manifest().shape {
        ExecutionShape::GdnDecode(shape) | ExecutionShape::HybridDecode(shape)
            if shape.batch.min() == 1
                && shape.batch.max() == 16
                && shape.max_speculative_tokens == 4 => {}
        _ => {
            return Err(ExecutorError::InvalidPackage(
                "shape must be batch 1..=16, S<=4".to_owned(),
            ));
        }
    }
    let mut expected = 0;
    for &layer in layers {
        let qsa = qsa_layers.contains(&layer);
        // QSA layers share the HC and MoE tensors and replace `linear_attn.*` with `self_attn.*`.
        let mixer: &[TensorSpec] = if qsa { QSA_TENSOR_SPECS } else { &[] };
        let specs = TENSOR_SPECS
            .iter()
            .filter(|spec| !(qsa && spec.name.starts_with("linear_attn.")))
            .chain(mixer)
            .map(|spec| ("", spec))
            .chain(
                PLE_TENSOR_SPECS
                    .iter()
                    .filter(|_| ple_layer == Some(layer))
                    .map(|spec| ("ple.", spec)),
            );
        for (group, spec) in specs {
            let name = format!("layers.{layer}.{group}{}", spec.name);
            let (dtype, shape, layout) = package
                .tensor_metadata_with_host(&name, host)
                .ok_or_else(|| ExecutorError::MissingTensor(name.clone()))?;
            if dtype != spec.dtype || dimensions(shape) != spec.shape || layout != spec.layout {
                return Err(ExecutorError::InvalidPackage(format!(
                    "wrong dtype/shape/layout for {name}"
                )));
            }
            expected += 1;
        }
    }
    // The final head is an extra section (docs/rank1.md), embedded or
    // by-reference; MTP tensors (`mtp.*`) are carried unexecuted and only counted.
    // The mixer is all-or-none; `lm_head.weight` may be absent when the load
    // installs a shared one instead (the MTP package, docs/mtp.md).
    if HEAD_TENSOR_SPECS
        .iter()
        .any(|spec| package.tensor_metadata_with_host(spec.name, host).is_some())
    {
        for spec in HEAD_TENSOR_SPECS {
            let Some((dtype, shape, layout)) = package.tensor_metadata_with_host(spec.name, host)
            else {
                if spec.name == "lm_head.weight" {
                    continue;
                }
                return Err(ExecutorError::MissingTensor(spec.name.to_owned()));
            };
            if dtype != spec.dtype || dimensions(shape) != spec.shape || layout != spec.layout {
                return Err(ExecutorError::InvalidPackage(format!(
                    "wrong dtype/shape/layout for {}",
                    spec.name
                )));
            }
            expected += 1;
        }
    }
    expected += package
        .manifest()
        .tensors
        .iter()
        .filter(|tensor| tensor.name.starts_with("mtp."))
        .count()
        + package
            .manifest()
            .device_tensors
            .iter()
            .filter(|tensor| tensor.name.starts_with("mtp."))
            .count();
    let actual = package.manifest().tensors.len()
        + package
            .manifest()
            .host_tensors
            .iter()
            .filter(|tensor| is_device_host_tensor(&tensor.name))
            .count()
        + package.manifest().device_tensors.len();
    if actual != expected {
        return Err(ExecutorError::InvalidPackage(
            "unexpected extra tensors".to_owned(),
        ));
    }
    let ple_states: &[StateSpec] = if ple_layer.is_some() {
        PLE_STATE_SPECS
    } else {
        &[]
    };
    let qsa_states: &[StateSpec] = if qsa_layers.is_empty() {
        &[]
    } else {
        QSA_STATE_SPECS
    };
    for spec in STATE_SPECS.iter().chain(ple_states).chain(qsa_states) {
        let state = package
            .manifest()
            .states
            .iter()
            .find(|state| state.name == spec.name)
            .ok_or_else(|| ExecutorError::InvalidPackage(format!("missing state {}", spec.name)))?;
        validate_state(state, spec)?;
    }
    Ok(())
}

fn validate_state(state: &StateBuffer, spec: &StateSpec) -> Result<(), ExecutorError> {
    if state.dtype != spec.dtype
        || dimensions(&state.shape) != spec.shape
        || state.layout != spec.layout
    {
        return Err(ExecutorError::InvalidPackage(format!(
            "wrong dtype/shape/layout for state {}",
            state.name
        )));
    }
    Ok(())
}

fn dimensions(shape: &[std::num::NonZeroU64]) -> Vec<u64> {
    shape.iter().map(|dimension| dimension.get()).collect()
}

struct TensorSpec {
    /// Name below `layers.<L>.`.
    name: &'static str,
    dtype: DType,
    shape: &'static [u64],
    layout: Layout,
}

struct StateSpec {
    name: &'static str,
    dtype: DType,
    shape: &'static [u64],
    layout: Layout,
}

/// Final-head tensors (docs/rank1.md); present all-or-none in rank-1 packages.
const HEAD_TENSOR_SPECS: &[TensorSpec] = &[
    TensorSpec {
        name: "hyper_connection_mixer.hc_norm.weight",
        dtype: DType::Bf16,
        shape: &[10240],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "hyper_connection_mixer.input_mix_weight_down.weight",
        dtype: DType::Bf16,
        shape: &[320, 10240],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "hyper_connection_mixer.input_mix_weight_up.weight",
        dtype: DType::Bf16,
        shape: &[10240, 320],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "lm_head.weight",
        dtype: DType::Bf16,
        shape: &[248320, 2560],
        layout: Layout::RowMajor,
    },
];

const TENSOR_SPECS: &[TensorSpec] = &[
    TensorSpec {
        name: "attn_hyper_connection.hc_norm.weight",
        dtype: DType::Bf16,
        shape: &[10240],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
        dtype: DType::Bf16,
        shape: &[336, 10240],
        layout: Layout::HcDownInjectV1,
    },
    TensorSpec {
        name: "attn_hyper_connection.input_mix_weight_up.weight",
        dtype: DType::Bf16,
        shape: &[10240, 320],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp_hyper_connection.hc_norm.weight",
        dtype: DType::Bf16,
        shape: &[10240],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
        dtype: DType::Bf16,
        shape: &[336, 10240],
        layout: Layout::HcDownInjectV1,
    },
    TensorSpec {
        name: "mlp_hyper_connection.input_mix_weight_up.weight",
        dtype: DType::Bf16,
        shape: &[10240, 320],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.in_proj_qkvz.weight",
        dtype: DType::Bf16,
        shape: &[16384, 2560],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.in_proj_qkvz.sm80_w8a16_q",
        dtype: DType::I8,
        shape: &[16384, 2560],
        layout: Layout::W8a16Sm80V1,
    },
    TensorSpec {
        name: "linear_attn.in_proj_qkvz.sm80_w8a16_scale",
        dtype: DType::F32,
        shape: &[16384],
        layout: Layout::W8a16Sm80ScaleV1,
    },
    TensorSpec {
        name: "linear_attn.in_proj_ba.weight",
        dtype: DType::Bf16,
        shape: &[96, 2560],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.conv1d.weight",
        dtype: DType::Bf16,
        shape: &[10240, 4],
        layout: Layout::GdnConvV1,
    },
    TensorSpec {
        name: "linear_attn.dt_bias",
        dtype: DType::Bf16,
        shape: &[48],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.A_log",
        dtype: DType::F32,
        shape: &[48],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.norm.weight",
        dtype: DType::Bf16,
        shape: &[128],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "linear_attn.out_proj.weight",
        dtype: DType::Bf16,
        shape: &[2560, 6144],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp.gate.weight",
        dtype: DType::Bf16,
        shape: &[512, 2560],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp.shared_expert_gate.weight",
        dtype: DType::Bf16,
        shape: &[1, 2560],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp.shared_expert.gate_up_proj.weight",
        dtype: DType::Bf16,
        shape: &[1280, 2560],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp.shared_expert.down_proj.weight",
        dtype: DType::Bf16,
        shape: &[2560, 640],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "mlp.experts.w13_weight",
        dtype: DType::U8,
        shape: &[512, 1280, 1280],
        layout: Layout::ModeloptNvfp4WeightV1,
    },
    TensorSpec {
        name: "mlp.experts.w13_weight_scale",
        dtype: DType::Fp8E4m3,
        shape: &[512, 1280, 160],
        layout: Layout::ModeloptNvfp4BlockScaleV1,
    },
    TensorSpec {
        name: "mlp.experts.w13_weight_scale_2",
        dtype: DType::F32,
        shape: &[512, 2],
        layout: Layout::ModeloptNvfp4GlobalScaleV1,
    },
    TensorSpec {
        name: "mlp.experts.w2_weight",
        dtype: DType::U8,
        shape: &[512, 2560, 320],
        layout: Layout::ModeloptNvfp4WeightV1,
    },
    TensorSpec {
        name: "mlp.experts.w2_weight_scale",
        dtype: DType::Fp8E4m3,
        shape: &[512, 2560, 40],
        layout: Layout::ModeloptNvfp4BlockScaleV1,
    },
    TensorSpec {
        name: "mlp.experts.w2_weight_scale_2",
        dtype: DType::F32,
        shape: &[512],
        layout: Layout::ModeloptNvfp4GlobalScaleV1,
    },
];

/// Names below `layers.<L>.ple.`; the FP8 table shards are host tensors, checked by PleHost.
const PLE_TENSOR_SPECS: &[TensorSpec] = &[
    TensorSpec {
        name: "kv_proj.weight",
        dtype: DType::Bf16,
        shape: &[PLE_KV_WIDTH as u64, PLE_EMBED as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "norm_key.weight",
        dtype: DType::Bf16,
        shape: &[HC_WIDTH as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "norm_query.weight",
        dtype: DType::Bf16,
        shape: &[HC_WIDTH as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "norm_conv.weight",
        dtype: DType::Bf16,
        shape: &[HC_WIDTH as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "conv1d.weight",
        dtype: DType::Bf16,
        shape: &[HC_WIDTH as u64, 4],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "ple_embedding.layer_multipliers",
        dtype: DType::I64,
        shape: &[3],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "ple_embedding.ngram_heads_vocab_sizes",
        dtype: DType::I64,
        shape: &[16],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "ple_embedding.ngram_heads_offsets",
        dtype: DType::I64,
        shape: &[16],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "ple_embedding.eos_token_id",
        dtype: DType::I64,
        shape: &[1],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "ple_embedding.ngram_embedding.weight_scale",
        dtype: DType::Bf16,
        shape: &[1],
        layout: Layout::RowMajor,
    },
];

const PLE_STATE_SPECS: &[StateSpec] = &[
    StateSpec {
        name: "ple_conv",
        dtype: DType::Bf16,
        shape: &[HC_WIDTH as u64, PLE_STATE_LEN as u64],
        layout: Layout::DimMajor,
    },
    StateSpec {
        name: "ngram_context",
        dtype: DType::I64,
        shape: &[2],
        layout: Layout::RowMajor,
    },
];

/// A QSA layer's package carries this tensor below `layers.<L>.`.
const QSA_MARKER: &str = "self_attn.qkv_index_proj.weight";

/// Names below `layers.<L>.` of a QSA layer's attention (docs/kernels-qsa.md).
const QSA_TENSOR_SPECS: &[TensorSpec] = &[
    TensorSpec {
        name: QSA_MARKER,
        dtype: DType::Bf16,
        shape: &[qsa::QKV_INDEX_ROWS as u64, HIDDEN_SIZE as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "self_attn.q_norm.weight",
        dtype: DType::Bf16,
        shape: &[qsa::HEAD_DIM as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "self_attn.k_norm.weight",
        dtype: DType::Bf16,
        shape: &[qsa::HEAD_DIM as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "self_attn.indexer.q_layernorm.weight",
        dtype: DType::Bf16,
        shape: &[INDEX_DIM as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "self_attn.indexer.k_layernorm.weight",
        dtype: DType::Bf16,
        shape: &[INDEX_DIM as u64],
        layout: Layout::RowMajor,
    },
    TensorSpec {
        name: "self_attn.o_proj.weight",
        dtype: DType::Bf16,
        shape: &[HIDDEN_SIZE as u64, qsa::ATTENTION_WIDTH as u64],
        layout: Layout::RowMajor,
    },
];

/// Package-wide maxima at the native context limit; the executor allocates `--max-context`.
const QSA_STATE_SPECS: &[StateSpec] = &[
    StateSpec {
        name: "qsa_key",
        dtype: DType::Bf16,
        shape: &[262144, KV_HEADS as u64, qsa::HEAD_DIM as u64],
        layout: Layout::QsaPagedV1,
    },
    StateSpec {
        name: "qsa_value",
        dtype: DType::Bf16,
        shape: &[262144, KV_HEADS as u64, qsa::HEAD_DIM as u64],
        layout: Layout::QsaPagedV1,
    },
    StateSpec {
        name: "qsa_index_ring",
        dtype: DType::Bf16,
        shape: &[RING as u64, INDEX_DIM as u64],
        layout: Layout::RowMajor,
    },
    StateSpec {
        name: "qsa_index_compressed",
        dtype: DType::Bf16,
        shape: &[65536, INDEX_DIM as u64],
        layout: Layout::QsaPagedV1,
    },
];

const STATE_SPECS: &[StateSpec] = &[
    StateSpec {
        name: "gdn_conv",
        dtype: DType::Bf16,
        shape: &[10240, 7],
        layout: Layout::DimMajor,
    },
    StateSpec {
        name: "gdn_recurrent",
        dtype: DType::F32,
        shape: &[5, 48, 128, 128],
        layout: Layout::HeadValueKey,
    },
    StateSpec {
        name: "hc_streams",
        dtype: DType::Bf16,
        shape: &[5, 4, 2560],
        layout: Layout::RowMajor,
    },
    StateSpec {
        name: "position",
        dtype: DType::I64,
        shape: &[1],
        layout: Layout::RowMajor,
    },
];

#[cfg(test)]
mod tests;
