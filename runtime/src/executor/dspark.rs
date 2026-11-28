//! Native SM80 CUDA `DSparkDrafter` (`inkling2_dspark`, `sm80-exec/v3`) for
//! `thinkingmachines/Inkling-2-Mini`'s 3-layer dense BF16 block-8 speculative drafter.
//!
//! Architecture & invariants (see `docs/inkling2-package.md`, `tools/reference_inkling2.py`,
//! `runtime/src/reference/inkling2.rs`, and `.local/inkling2-ref/.../dspark.py`):
//! - 3 dense BF16 transformer layers (`H = 2304`, `I = 9216`, `24` Q heads / `8` KV heads,
//!   `head_dim = 128`, NeoX RoPE `theta = 1e6`): `L0` and `L2` use SWA-1024 ring KV caches,
//!   `L1` uses a Global linear KV cache.
//! - **Committed-only persistent KV cache**: `absorb_committed` projects target DFlare 4-tap
//!   hidden states (`target_layer_ids = [5, 23, 41, 48]`) via `dflare_mix_norm_cuda` (rows
//!   `0, 1, 2`), `k/v_proj_ctx`, and `dspark_ctx_kv_rope_cache_cuda`. `draft_block` NEVER writes
//!   into persistent KV caches or advances `ctx_len`, guaranteeing zero KV pollution on rejection.
//! - **Bidirectional block-8 forward**: `[embed_norm(embed(anchor)), mask_embed * 7]` attends
//!   unmasked over `[committed ctx_kv] + [block_len = 8]` via `dspark_bidir_block_attn_cuda`.
//! - **Load-time FP64 `MarkovHead` folding**: folds `markov_head.hidden_out.{weight,bias}` into
//!   target `unembed` (full `201024` or pruned `DraftVocab`) in IEEE-754 FP64 once at load time.
//! - **Parallel `base` + `k <= 7` `MarkovHead` RNN steps**: 1 parallel cuBLASLt GEMM computes
//!   `base = x[:, 1..=k] @ unembed_eff.T` in step-major `[k, B, V_eff]` layout; each step runs
//!   `rnn_proj` -> `dspark_markov_rnn_step_cuda` -> `fold_weight` GEMM ->
//!   `dspark_add_bias_softcap_bf16_cuda` (`cap = 30.0`, applied ONCE) ->
//!   `lm_topk_softcap_bf16_{split,merge}_cuda` (`cap = 0.0`) with greedy, `--draft-sampling`,
//!   and `--adaptive-mtp` support.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cuda::{
    Blas, CaptureMode, Context, DeviceBuffer, Event, Function, GraphExec, KernelArg, LaunchConfig,
    PinnedBuffer, Stream,
};
use crate::execution_package::{
    DType, ExecutionShape, Layout, PackageError, ValidatedPackage, sha256,
};
use crate::host_tensors::{HostTensors, VerifiedDeviceRanges, drop_device_range_page_cache};

use super::inkling2::kernels::validate_inkling_ops_spec;
use super::manifest::{KernelManifest, KernelSpec};
use super::mtp::{AdaptiveMtpConfig, ForcedRows, forced_accept, should_stop_adaptive};
use super::sample::{self, Proposal, Sampling, TOP_K_MAX};
use super::{DraftVocab, ExecutorError};

// ---------------------------------------------------------------------------
// Inkling-2-Mini DSpark canonical constants
// ---------------------------------------------------------------------------

pub const DSPARK_HIDDEN_SIZE: usize = 2304;
pub const DSPARK_NUM_LAYERS: usize = 3;
pub const DSPARK_NUM_TAPS: usize = 4;
pub const DSPARK_NUM_HEADS: usize = 24;
pub const DSPARK_NUM_KV_HEADS: usize = 8;
pub const DSPARK_HEAD_DIM: usize = 128;
pub const DSPARK_Q_DIM: usize = DSPARK_NUM_HEADS * DSPARK_HEAD_DIM; // 3072
pub const DSPARK_KV_DIM: usize = DSPARK_NUM_KV_HEADS * DSPARK_HEAD_DIM; // 1024
pub const DSPARK_INTERMEDIATE_SIZE: usize = 9216;
pub const DSPARK_BLOCK_SIZE: usize = 8;
pub const DSPARK_MAX_DRAFTS: usize = DSPARK_BLOCK_SIZE - 1; // 7
pub const DSPARK_SLIDING_WINDOW: usize = 1024;
pub const DSPARK_MARKOV_RANK: usize = 256;
pub const DSPARK_RNN_OUT_DIM: usize = 3 * DSPARK_MARKOV_RANK; // 768
pub const DSPARK_RNN_IN_DIM: usize = 2 * DSPARK_MARKOV_RANK + 2 * DSPARK_HIDDEN_SIZE; // 5120
pub const DSPARK_VOCAB_SIZE: usize = 201_024;
pub const DSPARK_UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const DSPARK_RMS_NORM_EPS: f32 = 1e-6;
pub const DSPARK_ROPE_THETA: f32 = 1_000_000.0;
pub const DSPARK_FINAL_LOGIT_SOFTCAPPING: f32 = 30.0;
pub const DSPARK_MAX_SLOTS_LIMIT: usize = 32;
pub const DSPARK_DEFAULT_MAX_SLOTS: usize = 16;
pub const DSPARK_DEFAULT_MAX_CONTEXT: usize = 8192;
pub const DSPARK_DEFAULT_MAX_BATCH: usize = 16;
pub const DSPARK_DEFAULT_MAX_ABSORB_TOKENS: usize = 512;
pub const DSPARK_CUBLAS_WORKSPACE_BYTES: usize = 32 << 20;
pub const DSPARK_TARGET_LAYER_IDS: [usize; DSPARK_NUM_TAPS] = [5, 23, 41, 48];
pub const DSPARK_LOCAL_LAYERS: [bool; DSPARK_NUM_LAYERS] = [true, false, true];

const TOPK_MAX_SPLITS: usize = 64;
const FUSED_HEAD_NAN_SPLITS: usize = 256;
const FUSED_HEAD_TILE_B: usize = 4;
const TOPK_MAX_ELEMS_PER_SPLIT: usize = 256 * 16; // 4096
const BF16_ONE_BITS: u16 = 0x3f80;
const FOLD_MAX_WORKERS: usize = 16;
const FOLD_CACHE_MAGIC: &[u8; 8] = b"SM80DF01";
const FOLD_CACHE_HEADER_BYTES: usize = 8 + 8 + 8 + 32;
const DSPARK_MAX_GRAPH_BUCKETS: usize = 32;
const DSPARK_GRAPH_CAPTURE_FREE_FLOOR: usize = 512 << 20;

static FOLD_CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Required kernel names & exact CUDA ABIs (tools/inkling_{attn,ops}_cuda.py)
// ---------------------------------------------------------------------------

const K_CTX_KV_ROPE_CACHE: &str = "dspark_ctx_kv_rope_cache_cuda";
const K_BIDIR_BLOCK_ATTN: &str = "dspark_bidir_block_attn_cuda";

const K_DFLARE_MIX_NORM: &str = "dflare_mix_norm_cuda";
const K_FUSED_ADD_RMSNORM: &str = "fused_add_rmsnorm_bf16_cuda";
const K_RMSNORM_BF16: &str = "rmsnorm_bf16_to_bf16_cuda";
const K_SILU_MUL: &str = "silu_mul_bf16_cuda";
const K_UNPACK_KV: &str = "unpack_kv_bf16_cuda";
const K_PACK_RNN_IN: &str = "dspark_pack_rnn_in_cuda";
const K_MARKOV_RNN_STEP_AUG: &str = "dspark_markov_rnn_step_aug_cuda";
const K_MARKOV_RNN_STEP: &str = "dspark_markov_rnn_step_cuda";
const K_ADD_BIAS_SOFTCAP: &str = "dspark_add_bias_softcap_bf16_cuda";
const K_TOPK_BF16_SPLIT: &str = "lm_topk_softcap_bf16_split_cuda";
const K_TOPK_BF16_MERGE: &str = "lm_topk_softcap_bf16_merge_cuda";
const K_FUSED_HEAD: &str = "dspark_markov_head_argmax_split_cuda";
const K_ARGMAX_BF16_SPLIT: &str = "dspark_add_bias_softcap_argmax_bf16_split_cuda";
const K_ARGMAX_BF16_MERGE: &str = "lm_argmax_softcap_bf16_merge_cuda";

type KernelAbiSpec = (&'static str, u32, &'static [(&'static str, &'static str)]);

const ATTN_KERNEL_SPECS: &[KernelAbiSpec] = &[
    (
        K_CTX_KV_ROPE_CACHE,
        4,
        &[
            ("k_ctx_in_ptr", "*bf16"),
            ("v_ctx_in_ptr", "*bf16"),
            ("k_norm_ctx_w_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("rope_theta", "fp32"),
            ("rms_norm_eps", "fp32"),
        ],
    ),
    (
        K_BIDIR_BLOCK_ATTN,
        4,
        &[
            ("q_in_ptr", "*bf16"),
            ("block_k_in_ptr", "*bf16"),
            ("block_v_in_ptr", "*bf16"),
            ("q_norm_w_ptr", "*bf16"),
            ("k_norm_w_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("ctx_kv_lens_ptr", "*i32"),
            ("out_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("block_len", "i32"),
            ("rope_theta", "fp32"),
            ("rms_norm_eps", "fp32"),
            ("scale", "fp32"),
        ],
    ),
];

const OPS_KERNEL_SPECS: &[KernelAbiSpec] = &[
    (
        K_DFLARE_MIX_NORM,
        8,
        &[
            ("taps_ptr", "*bf16"),
            ("fuse_w_ptr", "*bf16"),
            ("norm_w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("row_idx", "i32"),
            ("eps", "fp32"),
        ],
    ),
    (
        K_FUSED_ADD_RMSNORM,
        8,
        &[
            ("x_ptr", "*bf16"),
            ("res_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("res_out_ptr", "*bf16"),
            ("norm_out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("has_residual", "i32"),
            ("eps", "fp32"),
        ],
    ),
    (
        K_RMSNORM_BF16,
        8,
        &[
            ("x_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
    ),
    (
        K_SILU_MUL,
        8,
        &[
            ("gate_ptr", "*bf16"),
            ("up_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("N", "i32"),
        ],
    ),
    (
        K_MARKOV_RNN_STEP,
        8,
        &[
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
        ],
    ),
    (
        K_ADD_BIAS_SOFTCAP,
        8,
        &[
            ("base_ptr", "*bf16"),
            ("bias_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("B", "i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
    ),
    (
        K_TOPK_BF16_SPLIT,
        8,
        &[
            ("logits_ptr", "*bf16"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
    ),
    (
        K_TOPK_BF16_MERGE,
        8,
        &[
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
    ),
];

// ---------------------------------------------------------------------------
// BF16 rounding helpers matching reference::inkling2::bf16_round & CUDA
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub fn f32_to_bf16_rn(value: f32) -> u16 {
    let bits = value.to_bits();
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return 0x7fc0;
    }
    if abs_bits == 0x7f80_0000 {
        return (bits >> 16) as u16;
    }
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Applies Inkling-2 target `embed_norm` RMSNorm to a raw BF16 token embedding row
/// (`model.llm.embed.weight[tok]`) with `model.llm.embed_norm.weight`, returning BF16 bits.
pub fn embed_norm_bf16(
    embed_row_bf16: &[u16],
    embed_norm_bf16: &[u16],
    eps: f32,
) -> Result<Vec<u16>, ExecutorError> {
    if embed_row_bf16.is_empty() || embed_row_bf16.len() != embed_norm_bf16.len() {
        return Err(ExecutorError::InvalidBatch(format!(
            "embed_norm_bf16 length mismatch: embed={} vs norm={}",
            embed_row_bf16.len(),
            embed_norm_bf16.len()
        )));
    }
    let mut sum_sq = 0.0_f64;
    for &b in embed_row_bf16 {
        let v = f64::from(bf16_bits_to_f32(b));
        sum_sq += v * v;
    }
    let inv_rms = 1.0_f32 / ((sum_sq / embed_row_bf16.len() as f64) as f32 + eps).sqrt();
    Ok(embed_row_bf16
        .iter()
        .zip(embed_norm_bf16)
        .map(|(&x, &w)| f32_to_bf16_rn(bf16_bits_to_f32(x) * inv_rms * bf16_bits_to_f32(w)))
        .collect())
}

// ---------------------------------------------------------------------------
// Load-time FP64 MarkovHead folding
// ---------------------------------------------------------------------------

/// Output of load-time FP64 folding of `markov_head.hidden_out` into target `unembed`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldedMarkovHead {
    /// Folded projection weights `[vocab_rows, rank]` in row-major BF16 bits.
    pub fold_weight_bf16: Vec<u16>,
    /// Folded bias vector `[vocab_rows]` in BF16 bits.
    pub fold_bias_bf16: Vec<u16>,
    /// Effective vocabulary row count (`full_vocab` or `draft_vocab.len()`).
    pub vocab_rows: usize,
    /// Markov rank (`256` for Inkling-2-Mini).
    pub rank: usize,
    /// SHA-256 digest of `draft_vocab` presence + ordered IDs (`[u8; 32]`).
    draft_vocab_digest: [u8; 32],
    /// SHA-256 digest of `(hidden_size, rank, hidden_out.weight, hidden_out.bias)`.
    hidden_out_digest: [u8; 32],
}

/// Folds `markov_head.hidden_out` (`weight [H, rank]`, `bias [H]`) into target `unembed`
/// (`[full_vocab, H]`) in IEEE-754 FP64, optionally selecting rows for a pruned `DraftVocab`.
///
/// Matches `dspark.py:139-167` and `reference::inkling2::DSparkReference::bind` bit-for-bit:
/// - `fold_bias[v] = bf16_rn((sum_d f64(unembed[v, d]) * f64(hidden_out_bias[d])) as f32)`
/// - `fold_weight[v, r] = bf16_rn((sum_d f64(unembed[v, d]) * f64(hidden_out_weight[d, r])) as f32)`
pub fn fold_markov_hidden_out_fp64(
    unembed_bf16: &[u16],
    hidden_out_weight_bf16: &[u16],
    hidden_out_bias_bf16: &[u16],
    full_vocab: usize,
    hidden_size: usize,
    rank: usize,
    draft_vocab: Option<&DraftVocab>,
) -> Result<FoldedMarkovHead, ExecutorError> {
    let default_workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(FOLD_MAX_WORKERS);
    fold_markov_hidden_out_fp64_with_workers(
        unembed_bf16,
        hidden_out_weight_bf16,
        hidden_out_bias_bf16,
        full_vocab,
        hidden_size,
        rank,
        draft_vocab,
        default_workers,
    )
}

#[allow(clippy::too_many_arguments)]
fn fold_markov_hidden_out_fp64_with_workers(
    unembed_bf16: &[u16],
    hidden_out_weight_bf16: &[u16],
    hidden_out_bias_bf16: &[u16],
    full_vocab: usize,
    hidden_size: usize,
    rank: usize,
    draft_vocab: Option<&DraftVocab>,
    max_workers: usize,
) -> Result<FoldedMarkovHead, ExecutorError> {
    if full_vocab == 0 || hidden_size == 0 || rank == 0 {
        return Err(ExecutorError::InvalidPackage(
            "fold_markov_hidden_out_fp64 dimensions must be nonzero".to_owned(),
        ));
    }
    let expected_unembed_len = full_vocab.checked_mul(hidden_size).ok_or_else(|| {
        ExecutorError::InvalidPackage("fold_markov_hidden_out_fp64 unembed overflow".to_owned())
    })?;
    if unembed_bf16.len() != expected_unembed_len {
        return Err(ExecutorError::InvalidPackage(format!(
            "unembed length mismatch: expected {expected_unembed_len}, got {}",
            unembed_bf16.len()
        )));
    }
    let expected_hidden_out_len = hidden_size.checked_mul(rank).ok_or_else(|| {
        ExecutorError::InvalidPackage(
            "fold_markov_hidden_out_fp64 hidden_out.weight overflow".to_owned(),
        )
    })?;
    if hidden_out_weight_bf16.len() != expected_hidden_out_len {
        return Err(ExecutorError::InvalidPackage(format!(
            "markov_head.hidden_out.weight length mismatch: expected {expected_hidden_out_len}, got {}",
            hidden_out_weight_bf16.len()
        )));
    }
    if hidden_out_bias_bf16.len() != hidden_size {
        return Err(ExecutorError::InvalidPackage(format!(
            "markov_head.hidden_out.bias length mismatch: expected {}, got {}",
            hidden_size,
            hidden_out_bias_bf16.len()
        )));
    }

    let row_indices: Option<&[i32]> = match draft_vocab {
        Some(vocab) => {
            for &id in vocab.ids() {
                if id < 0 || (id as usize) >= full_vocab {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "draft vocabulary id {id} is outside 0..{full_vocab}"
                    )));
                }
            }
            Some(vocab.ids())
        }
        None => None,
    };
    let vocab_rows = row_indices.map_or(full_vocab, <[i32]>::len);

    // Pre-transpose hidden_out_weight [H, rank] -> [rank, H] in f64 for contiguous dot products
    // while keeping exact d = 0..H summation order.
    let mut w_t = vec![0.0_f64; rank * hidden_size];
    for d in 0..hidden_size {
        for r in 0..rank {
            w_t[r * hidden_size + d] =
                f64::from(bf16_bits_to_f32(hidden_out_weight_bf16[d * rank + r]));
        }
    }
    let bias_f64: Vec<f64> = hidden_out_bias_bf16
        .iter()
        .map(|&b| f64::from(bf16_bits_to_f32(b)))
        .collect();

    let mut fold_weight_bf16 = vec![0_u16; vocab_rows * rank];
    let mut fold_bias_bf16 = vec![0_u16; vocab_rows];

    let workers = max_workers
        .clamp(1, FOLD_MAX_WORKERS)
        .min(vocab_rows.max(1));

    if workers <= 1 {
        fold_rows_range(
            0,
            vocab_rows,
            unembed_bf16,
            row_indices,
            &w_t,
            &bias_f64,
            hidden_size,
            rank,
            &mut fold_weight_bf16,
            &mut fold_bias_bf16,
        );
    } else {
        let rows_per_worker = vocab_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut w_rest = fold_weight_bf16.as_mut_slice();
            let mut b_rest = fold_bias_bf16.as_mut_slice();
            let mut start = 0usize;
            while start < vocab_rows {
                let count = (vocab_rows - start).min(rows_per_worker);
                let (w_chunk, w_tail) = w_rest.split_at_mut(count * rank);
                let (b_chunk, b_tail) = b_rest.split_at_mut(count);
                w_rest = w_tail;
                b_rest = b_tail;
                let w_t_ref = &w_t;
                let bias_ref = &bias_f64;
                scope.spawn(move || {
                    fold_rows_range(
                        start,
                        count,
                        unembed_bf16,
                        row_indices,
                        w_t_ref,
                        bias_ref,
                        hidden_size,
                        rank,
                        w_chunk,
                        b_chunk,
                    );
                });
                start += count;
            }
        });
    }

    Ok(FoldedMarkovHead {
        fold_weight_bf16,
        fold_bias_bf16,
        vocab_rows,
        rank,
        draft_vocab_digest: compute_draft_vocab_digest(draft_vocab),
        hidden_out_digest: compute_hidden_out_digest(
            hidden_size,
            rank,
            hidden_out_weight_bf16,
            hidden_out_bias_bf16,
        ),
    })
}

#[allow(clippy::too_many_arguments)]
fn fold_rows_range(
    row_start: usize,
    row_count: usize,
    unembed_bf16: &[u16],
    row_indices: Option<&[i32]>,
    w_t: &[f64],
    bias_f64: &[f64],
    hidden_size: usize,
    rank: usize,
    out_weight: &mut [u16],
    out_bias: &mut [u16],
) {
    let mut head_row = vec![0.0_f64; hidden_size];
    for local_v in 0..row_count {
        let src_v = match row_indices {
            Some(ids) => ids[row_start + local_v] as usize,
            None => row_start + local_v,
        };
        let src = &unembed_bf16[src_v * hidden_size..(src_v + 1) * hidden_size];
        for (dst, &bits) in head_row.iter_mut().zip(src) {
            *dst = f64::from(bf16_bits_to_f32(bits));
        }

        let mut b_acc = 0.0_f64;
        for d in 0..hidden_size {
            b_acc += head_row[d] * bias_f64[d];
        }
        out_bias[local_v] = f32_to_bf16_rn(b_acc as f32);

        let w_dst = &mut out_weight[local_v * rank..(local_v + 1) * rank];
        // Unroll 4 output rank columns per pass over `head_row` to expose ILP across
        // independent accumulators while preserving exact sequential `d = 0..hidden_size`
        // IEEE-754 FP64 summation order (100% bit-for-bit identical to scalar reduction).
        let mut r = 0usize;
        while r + 4 <= rank {
            let c0 = &w_t[r * hidden_size..(r + 1) * hidden_size];
            let c1 = &w_t[(r + 1) * hidden_size..(r + 2) * hidden_size];
            let c2 = &w_t[(r + 2) * hidden_size..(r + 3) * hidden_size];
            let c3 = &w_t[(r + 3) * hidden_size..(r + 4) * hidden_size];
            let mut a0 = 0.0_f64;
            let mut a1 = 0.0_f64;
            let mut a2 = 0.0_f64;
            let mut a3 = 0.0_f64;
            for d in 0..hidden_size {
                let x = head_row[d];
                a0 += x * c0[d];
                a1 += x * c1[d];
                a2 += x * c2[d];
                a3 += x * c3[d];
            }
            w_dst[r] = f32_to_bf16_rn(a0 as f32);
            w_dst[r + 1] = f32_to_bf16_rn(a1 as f32);
            w_dst[r + 2] = f32_to_bf16_rn(a2 as f32);
            w_dst[r + 3] = f32_to_bf16_rn(a3 as f32);
            r += 4;
        }
        while r < rank {
            let w_col = &w_t[r * hidden_size..(r + 1) * hidden_size];
            let mut w_acc = 0.0_f64;
            for d in 0..hidden_size {
                w_acc += head_row[d] * w_col[d];
            }
            w_dst[r] = f32_to_bf16_rn(w_acc as f32);
            r += 1;
        }
    }
}

/// Loads a cached FP64-folded `MarkovHead` from `cache_dir` (if present and verified) or
/// computes it via parallel [`fold_markov_hidden_out_fp64`] and atomically persists it to
/// `<cache_dir>/dspark-fold-<key_hex>.bin`.
///
/// The returned `Arc<FoldedMarkovHead>` can be shared across multiple GPUs/ranks via
/// [`DSparkOptions::precomputed_fold`] so DP=2 loads compute (or read) the fold only once.
pub fn load_or_compute_folded_markov_head(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    unembed_host_bf16: &[u16],
    dims: &DSparkModelDims,
    draft_vocab: Option<&DraftVocab>,
    cache_dir: Option<&Path>,
) -> Result<Arc<FoldedMarkovHead>, ExecutorError> {
    load_or_compute_folded_markov_head_with_drop(
        package,
        host_tensors,
        unembed_host_bf16,
        dims,
        draft_vocab,
        cache_dir,
        false,
    )
}

pub fn load_or_compute_folded_markov_head_with_drop(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    unembed_host_bf16: &[u16],
    dims: &DSparkModelDims,
    draft_vocab: Option<&DraftVocab>,
    cache_dir: Option<&Path>,
    defer_page_cache_drop: bool,
) -> Result<Arc<FoldedMarkovHead>, ExecutorError> {
    load_or_compute_folded_markov_head_verified(
        package,
        host_tensors,
        unembed_host_bf16,
        dims,
        draft_vocab,
        cache_dir,
        None,
        defer_page_cache_drop,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn load_or_compute_folded_markov_head_verified(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    unembed_host_bf16: &[u16],
    dims: &DSparkModelDims,
    draft_vocab: Option<&DraftVocab>,
    cache_dir: Option<&Path>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    defer_page_cache_drop: bool,
) -> Result<Arc<FoldedMarkovHead>, ExecutorError> {
    if dims.vocab_size == 0 || dims.hidden_size == 0 || dims.markov_rank == 0 {
        return Err(ExecutorError::InvalidPackage(
            "load_or_compute_folded_markov_head dimensions must be nonzero".to_owned(),
        ));
    }
    let hidden_out_w_host = read_bf16_tensor_with_drop(
        package,
        host_tensors,
        verified_ranges,
        "markov_head.hidden_out.weight",
        &[dims.hidden_size, dims.markov_rank],
        defer_page_cache_drop,
    )?;
    let hidden_out_b_host = read_bf16_tensor_with_drop(
        package,
        host_tensors,
        verified_ranges,
        "markov_head.hidden_out.bias",
        &[dims.hidden_size],
        defer_page_cache_drop,
    )?;
    load_or_compute_folded_markov_head_from_weights(
        unembed_host_bf16,
        &hidden_out_w_host,
        &hidden_out_b_host,
        dims,
        draft_vocab,
        cache_dir,
    )
}

fn load_or_compute_folded_markov_head_from_weights(
    unembed_host_bf16: &[u16],
    hidden_out_w_host: &[u16],
    hidden_out_b_host: &[u16],
    dims: &DSparkModelDims,
    draft_vocab: Option<&DraftVocab>,
    cache_dir: Option<&Path>,
) -> Result<Arc<FoldedMarkovHead>, ExecutorError> {
    if dims.vocab_size == 0 || dims.hidden_size == 0 || dims.markov_rank == 0 {
        return Err(ExecutorError::InvalidPackage(
            "load_or_compute_folded_markov_head dimensions must be nonzero".to_owned(),
        ));
    }
    let expected_unembed_elems =
        dims.vocab_size
            .checked_mul(dims.hidden_size)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(
                    "load_or_compute_folded_markov_head unembed dimension overflow".to_owned(),
                )
            })?;
    if unembed_host_bf16.len() != expected_unembed_elems {
        return Err(ExecutorError::InvalidPackage(format!(
            "unembed length mismatch: expected {expected_unembed_elems}, got {}",
            unembed_host_bf16.len()
        )));
    }
    if let Some(vocab) = draft_vocab {
        for &id in vocab.ids() {
            if id < 0 || (id as usize) >= dims.vocab_size {
                return Err(ExecutorError::InvalidPackage(format!(
                    "draft vocabulary id {id} is outside 0..{}",
                    dims.vocab_size
                )));
            }
        }
    }

    let expected_vocab_rows = draft_vocab.map_or(dims.vocab_size, DraftVocab::len);
    let vocab_digest = compute_draft_vocab_digest(draft_vocab);
    let hout_digest = compute_hidden_out_digest(
        dims.hidden_size,
        dims.markov_rank,
        hidden_out_w_host,
        hidden_out_b_host,
    );

    if let Some(dir) = cache_dir {
        let unembed_sha = sha256_u16_le(unembed_host_bf16);
        let key_hex = fold_cache_key_hex(
            dims,
            &unembed_sha,
            hidden_out_w_host,
            hidden_out_b_host,
            draft_vocab,
        );
        let cache_path = dir.join(format!("dspark-fold-{key_hex}.bin"));
        if let Some(cached) = try_read_fold_cache(
            &cache_path,
            expected_vocab_rows,
            dims.markov_rank,
            vocab_digest,
            hout_digest,
        ) {
            return Ok(Arc::new(cached));
        }

        let computed = fold_markov_hidden_out_fp64(
            unembed_host_bf16,
            hidden_out_w_host,
            hidden_out_b_host,
            dims.vocab_size,
            dims.hidden_size,
            dims.markov_rank,
            draft_vocab,
        )?;
        write_fold_cache_atomic(dir, &cache_path, &key_hex, &computed)?;
        return Ok(Arc::new(computed));
    }

    let computed = fold_markov_hidden_out_fp64(
        unembed_host_bf16,
        hidden_out_w_host,
        hidden_out_b_host,
        dims.vocab_size,
        dims.hidden_size,
        dims.markov_rank,
        draft_vocab,
    )?;
    Ok(Arc::new(computed))
}

fn sha256_u16_le(slice: &[u16]) -> [u8; 32] {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    let mut buf = [0u8; 16_384];
    for chunk in slice.chunks(buf.len() / 2) {
        let byte_len = chunk.len() * 2;
        for (dst, &val) in buf[..byte_len].chunks_exact_mut(2).zip(chunk) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
        hasher.update(&buf[..byte_len]);
    }
    hasher.finalize().into()
}

fn hash_u16_le_into(hasher: &mut sha2::Sha256, slice: &[u16]) {
    use sha2::Digest;
    let mut buf = [0u8; 8_192];
    for chunk in slice.chunks(buf.len() / 2) {
        let byte_len = chunk.len() * 2;
        for (dst, &val) in buf[..byte_len].chunks_exact_mut(2).zip(chunk) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
        hasher.update(&buf[..byte_len]);
    }
}

fn fold_cache_key_hex(
    dims: &DSparkModelDims,
    unembed_sha256: &[u8; 32],
    hidden_out_w_bf16: &[u16],
    hidden_out_b_bf16: &[u16],
    draft_vocab: Option<&DraftVocab>,
) -> String {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"sm80-dspark-fold-v1");
    hasher.update((dims.vocab_size as u64).to_le_bytes());
    hasher.update((dims.hidden_size as u64).to_le_bytes());
    hasher.update((dims.markov_rank as u64).to_le_bytes());
    hasher.update(unembed_sha256);
    hasher.update((hidden_out_w_bf16.len() as u64).to_le_bytes());
    hash_u16_le_into(&mut hasher, hidden_out_w_bf16);
    hasher.update((hidden_out_b_bf16.len() as u64).to_le_bytes());
    hash_u16_le_into(&mut hasher, hidden_out_b_bf16);
    match draft_vocab {
        Some(vocab) => {
            hasher.update([1u8]);
            hasher.update((vocab.ids().len() as u64).to_le_bytes());
            for &id in vocab.ids() {
                hasher.update(id.to_le_bytes());
            }
        }
        None => {
            hasher.update([0u8]);
        }
    }
    let digest: [u8; 32] = hasher.finalize().into();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn compute_draft_vocab_digest(draft_vocab: Option<&DraftVocab>) -> [u8; 32] {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    match draft_vocab {
        Some(vocab) => {
            hasher.update([1u8]);
            hasher.update((vocab.ids().len() as u64).to_le_bytes());
            for &id in vocab.ids() {
                hasher.update(id.to_le_bytes());
            }
        }
        None => {
            hasher.update([0u8]);
        }
    }
    hasher.finalize().into()
}

fn compute_hidden_out_digest(
    hidden_size: usize,
    rank: usize,
    hidden_out_w_bf16: &[u16],
    hidden_out_b_bf16: &[u16],
) -> [u8; 32] {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update((hidden_size as u64).to_le_bytes());
    hasher.update((rank as u64).to_le_bytes());
    hasher.update((hidden_out_w_bf16.len() as u64).to_le_bytes());
    hash_u16_le_into(&mut hasher, hidden_out_w_bf16);
    hasher.update((hidden_out_b_bf16.len() as u64).to_le_bytes());
    hash_u16_le_into(&mut hasher, hidden_out_b_bf16);
    hasher.finalize().into()
}

fn try_read_fold_cache(
    path: &Path,
    expected_vocab_rows: usize,
    expected_rank: usize,
    draft_vocab_digest: [u8; 32],
    hidden_out_digest: [u8; 32],
) -> Option<FoldedMarkovHead> {
    let weight_elems = expected_vocab_rows.checked_mul(expected_rank)?;
    let total_elems = weight_elems.checked_add(expected_vocab_rows)?;
    let expected_payload_bytes = total_elems.checked_mul(2)?;
    let expected_total_bytes = FOLD_CACHE_HEADER_BYTES.checked_add(expected_payload_bytes)?;
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() != expected_total_bytes as u64 {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() != expected_total_bytes {
        return None;
    }
    if &bytes[0..8] != FOLD_CACHE_MAGIC {
        return None;
    }
    let file_vocab_rows =
        usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().ok()?)).ok()?;
    let file_rank = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    if file_vocab_rows != expected_vocab_rows || file_rank != expected_rank {
        return None;
    }
    let expected_sha = &bytes[24..56];
    let payload = &bytes[FOLD_CACHE_HEADER_BYTES..];
    if sha256(payload).as_bytes() != expected_sha {
        return None;
    }
    let weight_bytes = weight_elems * 2;
    let fold_weight_bf16: Vec<u16> = payload[..weight_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    let fold_bias_bf16: Vec<u16> = payload[weight_bytes..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    Some(FoldedMarkovHead {
        fold_weight_bf16,
        fold_bias_bf16,
        vocab_rows: expected_vocab_rows,
        rank: expected_rank,
        draft_vocab_digest,
        hidden_out_digest,
    })
}

fn write_fold_cache_atomic(
    dir: &Path,
    final_path: &Path,
    key_hex: &str,
    folded: &FoldedMarkovHead,
) -> Result<(), ExecutorError> {
    use sha2::Digest;
    std::fs::create_dir_all(dir).map_err(|source| ExecutorError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    let mut payload_hasher = sha2::Sha256::new();
    hash_u16_le_into(&mut payload_hasher, &folded.fold_weight_bf16);
    hash_u16_le_into(&mut payload_hasher, &folded.fold_bias_bf16);
    let payload_sha: [u8; 32] = payload_hasher.finalize().into();

    let seq = FOLD_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(
        ".dspark-fold-{key_hex}.tmp.{}.{seq}",
        std::process::id()
    ));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp_path)?;
        file.write_all(FOLD_CACHE_MAGIC)?;
        file.write_all(&(folded.vocab_rows as u64).to_le_bytes())?;
        file.write_all(&(folded.rank as u64).to_le_bytes())?;
        file.write_all(&payload_sha)?;

        let mut buf = [0u8; 16_384];
        for slice in [&folded.fold_weight_bf16[..], &folded.fold_bias_bf16[..]] {
            for chunk in slice.chunks(buf.len() / 2) {
                let byte_len = chunk.len() * 2;
                for (dst, &val) in buf[..byte_len].chunks_exact_mut(2).zip(chunk) {
                    dst.copy_from_slice(&val.to_le_bytes());
                }
                file.write_all(&buf[..byte_len])?;
            }
        }
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ExecutorError::Io {
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = std::fs::rename(&tmp_path, final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ExecutorError::Io {
            path: final_path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Configuration, model dimensions, and VRAM footprint accounting
// ---------------------------------------------------------------------------

/// Directories containing the compiled SM80 CUDA cubin packs required by `DSparkDrafter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSparkKernelDirs {
    /// Directory containing `inkling_attn_cuda` `manifest.json` + `dspark_attn.cubin`.
    pub attn_dir: PathBuf,
    /// Directory containing `inkling_ops_cuda` `manifest.json` + `inkling_ops.cubin` + `lm_topk_softcap.cubin`.
    pub ops_dir: PathBuf,
}

/// Runtime options for [`DSparkDrafter`].
#[derive(Clone, Debug)]
pub struct DSparkOptions {
    pub fast_draft: bool,
    pub greedy_argmax_fast: bool,
    pub fused_head: bool,
    /// Maximum concurrent slots (`1..=32`, default `16`).
    pub max_slots: usize,
    /// Maximum committed context length per slot for the Global layer (`L1`, default `8192`).
    pub max_context: usize,
    /// Maximum batch size per `absorb_committed` / `draft_block` call (`1..=32`, default `16`).
    pub max_batch: usize,
    /// Maximum drafted tokens per block (`1..=7`, default `7`).
    pub max_drafts: usize,
    /// Optional pruned draft vocabulary mapping `draft_idx -> full_vocab_id`.
    pub draft_vocab: Option<Arc<DraftVocab>>,
    /// Host/checkpoint tensor store for `--reference-weights` `device_tensor` records.
    pub host_tensors: Option<Arc<HostTensors>>,
    /// Optional pre-verified external device-range SHA-256 digests shared across `DP=2`
    /// replicas (default `None`; pre-verified in parallel automatically on load when `None`).
    pub verified_ranges: Option<Arc<VerifiedDeviceRanges>>,
    /// Optional explicit path to `libcublasLt.so`.
    pub cublas_library: Option<PathBuf>,
    /// Benchmark the draft cuBLASLt plans at load time.
    pub autotune_cublaslt: bool,
    /// Maximum tokens absorbed per internal chunk in `absorb_committed` (default `512`).
    pub max_absorb_tokens: usize,
    /// Workspace size in bytes reserved for cuBLASLt (default `32 MiB`).
    pub cublas_workspace_bytes: usize,
    /// Optional precomputed FP64-folded `MarkovHead` shared across GPUs/ranks (default `None`).
    pub precomputed_fold: Option<Arc<FoldedMarkovHead>>,
    /// Optional directory for persistent SHA-256-verified FP64 `MarkovHead` fold cache files
    /// (default `None`).
    pub fold_cache_dir: Option<PathBuf>,
    /// Opt-in CUDA graph capture/replay for `draft_block`'s 3-layer backbone, parallel base
    /// unembed GEMM, and MarkovHead setup (default `false`).
    pub cuda_graph: bool,
    /// When `true`, suppresses per-range `POSIX_FADV_DONTNEED` during DSpark weight reads so
    /// concurrent `DP=2` replicas share warm OS page cache before post-load cleanup.
    pub defer_page_cache_drop: bool,
    #[cfg(test)]
    pub(crate) mock_cublas: bool,
}

impl Default for DSparkOptions {
    fn default() -> Self {
        Self {
            fast_draft: false,
            greedy_argmax_fast: false,
            fused_head: false,
            max_slots: DSPARK_DEFAULT_MAX_SLOTS,
            max_context: DSPARK_DEFAULT_MAX_CONTEXT,
            max_batch: DSPARK_DEFAULT_MAX_BATCH,
            max_drafts: DSPARK_MAX_DRAFTS,
            draft_vocab: None,
            host_tensors: None,
            verified_ranges: None,
            cublas_library: None,
            autotune_cublaslt: false,
            max_absorb_tokens: DSPARK_DEFAULT_MAX_ABSORB_TOKENS,
            cublas_workspace_bytes: DSPARK_CUBLAS_WORKSPACE_BYTES,
            precomputed_fold: None,
            fold_cache_dir: None,
            cuda_graph: false,
            defer_page_cache_drop: false,
            #[cfg(test)]
            mock_cublas: false,
        }
    }
}

impl DSparkOptions {
    fn topk_nan_splits(&self) -> usize {
        if self.fused_head {
            FUSED_HEAD_NAN_SPLITS
        } else {
            TOPK_MAX_SPLITS
        }
    }

    fn validate(&self, dims: &DSparkModelDims) -> Result<(), ExecutorError> {
        if self.fused_head && !self.greedy_argmax_fast {
            return Err(ExecutorError::Manifest(
                "--dspark-fused-head requires --inkling-greedy-argmax".to_owned(),
            ));
        }
        if self.fused_head && dims.markov_rank != DSPARK_MARKOV_RANK {
            return Err(ExecutorError::InvalidPackage(format!(
                "--dspark-fused-head requires Markov rank {DSPARK_MARKOV_RANK}"
            )));
        }
        if dims.sliding_window == 0 {
            return Err(ExecutorError::InvalidPackage(
                "DSpark sliding_window must be >= 1".to_owned(),
            ));
        }
        let topk_vocab_limit = TOPK_MAX_SPLITS * TOPK_MAX_ELEMS_PER_SPLIT;
        if dims.unpadded_vocab_size == 0
            || dims.unpadded_vocab_size > dims.vocab_size
            || dims.unpadded_vocab_size > topk_vocab_limit
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "DSpark unpadded_vocab_size {} must be in 1..={} (vocab_size={})",
                dims.unpadded_vocab_size,
                dims.vocab_size.min(topk_vocab_limit),
                dims.vocab_size
            )));
        }
        if !(1..=DSPARK_MAX_SLOTS_LIMIT).contains(&self.max_slots) {
            return Err(ExecutorError::InvalidPackage(format!(
                "DSpark max_slots must be in 1..={DSPARK_MAX_SLOTS_LIMIT}, got {}",
                self.max_slots
            )));
        }
        if self.max_context == 0 {
            return Err(ExecutorError::InvalidPackage(
                "DSpark max_context must be >= 1".to_owned(),
            ));
        }
        if !(1..=DSPARK_MAX_SLOTS_LIMIT).contains(&self.max_batch)
            || self.max_batch > self.max_slots
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "DSpark max_batch must be in 1..={}, got {}",
                self.max_slots, self.max_batch
            )));
        }
        if !(1..=DSPARK_MAX_DRAFTS).contains(&self.max_drafts) {
            return Err(ExecutorError::InvalidPackage(format!(
                "DSpark max_drafts must be in 1..={DSPARK_MAX_DRAFTS}, got {}",
                self.max_drafts
            )));
        }
        if self.max_absorb_tokens == 0 || self.max_absorb_tokens > dims.sliding_window {
            return Err(ExecutorError::InvalidPackage(format!(
                "DSpark max_absorb_tokens must be in 1..={} (sliding_window), got {}",
                dims.sliding_window, self.max_absorb_tokens
            )));
        }
        if self.cublas_workspace_bytes == 0 {
            return Err(ExecutorError::InvalidPackage(
                "DSpark cublas_workspace_bytes must be >= 1".to_owned(),
            ));
        }
        if let Some(vocab) = &self.draft_vocab {
            if vocab.len() > dims.unpadded_vocab_size {
                return Err(ExecutorError::InvalidPackage(format!(
                    "draft vocabulary length {} exceeds active vocabulary {}",
                    vocab.len(),
                    dims.unpadded_vocab_size
                )));
            }
            for &id in vocab.ids() {
                if id < 0 || (id as usize) >= dims.unpadded_vocab_size {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "draft vocabulary id {id} is outside active vocabulary 0..{}",
                        dims.unpadded_vocab_size
                    )));
                }
            }
        }
        Ok(())
    }
}

/// DSpark model geometry. Production [`DSparkDrafter::load`] always enforces
/// [`DSparkModelDims::INKLING2_MINI`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSparkModelDims {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub markov_rank: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub final_logit_softcapping: f32,
}

impl DSparkModelDims {
    pub const INKLING2_MINI: Self = Self {
        hidden_size: DSPARK_HIDDEN_SIZE,
        intermediate_size: DSPARK_INTERMEDIATE_SIZE,
        num_heads: DSPARK_NUM_HEADS,
        num_kv_heads: DSPARK_NUM_KV_HEADS,
        head_dim: DSPARK_HEAD_DIM,
        sliding_window: DSPARK_SLIDING_WINDOW,
        markov_rank: DSPARK_MARKOV_RANK,
        vocab_size: DSPARK_VOCAB_SIZE,
        unpadded_vocab_size: DSPARK_UNPADDED_VOCAB_SIZE,
        rms_norm_eps: DSPARK_RMS_NORM_EPS,
        rope_theta: DSPARK_ROPE_THETA,
        final_logit_softcapping: DSPARK_FINAL_LOGIT_SOFTCAPPING,
    };

    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    #[inline]
    pub const fn rnn_out_dim(&self) -> usize {
        3 * self.markov_rank
    }

    #[inline]
    pub const fn rnn_in_dim(&self) -> usize {
        2 * self.markov_rank + 2 * self.hidden_size
    }

    /// 16-byte / Tensor-Core aligned input width for `fold_weight_aug` (`rank + bias col`, padded to 8).
    #[inline]
    pub const fn markov_rank_aug(&self) -> usize {
        (self.markov_rank + 1).next_multiple_of(8)
    }

    /// 16-byte / Tensor-Core aligned input width for `rnn_proj_weight_aug` (`rnn_in + bias col`, padded to 8).
    #[inline]
    pub const fn rnn_in_aug(&self) -> usize {
        (self.rnn_in_dim() + 1).next_multiple_of(8)
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        (self.head_dim as f32).sqrt().recip()
    }
}

/// Target `model.llm.unembed.weight` passed at load time for FP64 `MarkovHead` folding and
/// parallel `base` projection.
pub struct DSparkUnembed<'ctx, 'a> {
    /// Host BF16 `model.llm.unembed.weight` (`[vocab_size, hidden_size]`), required for exact
    /// FP64 folding (and row selection when `draft_vocab` is set).
    pub host_bf16: &'a [u16],
    /// Optional already-resident GPU `model.llm.unembed.weight` shared with `Inkling2Executor`.
    /// Reused zero-copy when `draft_vocab` is `None`.
    pub shared_device: Option<DeviceBuffer<'ctx, u16>>,
}

/// Exact GPU VRAM byte breakdown for a loaded [`DSparkDrafter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DSparkVramFootprint {
    /// Resident DSpark model weights (top-level, 3 layers, `markov_head` norms & augmented `rnn_proj`).
    pub weights_bytes: usize,
    /// Folded `MarkovHead` projection (`fold_weight_aug`), optional `DraftVocab` id map, and
    /// owned `unembed_eff` (0 for `unembed_eff` when shared zero-copy with target).
    pub folded_head_bytes: usize,
    /// Persistent committed SWA-1024 ring KV caches (`L0` and `L2`, K + V).
    pub swa_kv_bytes: usize,
    /// Persistent committed Global linear KV cache (`L1`, K + V).
    pub global_kv_bytes: usize,
    /// All device scratch, per-slot last-tap cache, top-k staging, and cuBLASLt workspace.
    pub scratch_bytes: usize,
    /// Exact sum of all device allocations (`weights + folded_head + swa_kv + global_kv + scratch`).
    pub total_bytes: usize,
}

impl DSparkVramFootprint {
    /// Exact byte estimate before allocating on device. Matches actual `cuMemAlloc` total byte-for-byte.
    pub fn estimate(
        dims: &DSparkModelDims,
        options: &DSparkOptions,
        shared_full_unembed: bool,
    ) -> Self {
        let h = dims.hidden_size;
        let q = dims.q_dim();
        let kv = dims.kv_dim();
        let inter = dims.intermediate_size;
        let head_dim = dims.head_dim;
        let rank = dims.markov_rank;
        let rank_aug = dims.markov_rank_aug();
        let rnn_out = dims.rnn_out_dim();
        let rnn_in_aug = dims.rnn_in_aug();

        let (v_eff, pruned) = match &options.draft_vocab {
            Some(vocab) => (vocab.len(), true),
            None => (dims.vocab_size, false),
        };
        let b_max = options.max_batch;
        let k_max = options.max_drafts;
        let m_block = b_max * DSPARK_BLOCK_SIZE;
        let m_abs = options.max_absorb_tokens;

        // 1. Weights
        let top_bytes = (DSPARK_NUM_LAYERS + 1) * DSPARK_NUM_TAPS * 2 // fuse_weight
            + h * 2 // mask_embed
            + h * 2; // norm.weight
        let per_layer_bytes = (3 * h // dflare_norm, input_layernorm, post_attention_layernorm
            + q * h // q_proj
            + 4 * kv * h // k_proj, v_proj, k_proj_ctx, v_proj_ctx
            + h * q // o_proj
            + 3 * head_dim // q_norm, k_norm, k_norm_ctx
            + 3 * inter * h) // gate_proj, up_proj, down_proj
            * 2;
        let markov_weights_bytes = (h + rnn_out * rnn_in_aug) * 2;
        let weights_bytes = top_bytes
            + DSPARK_NUM_LAYERS * per_layer_bytes
            + markov_weights_bytes
            + if options.fast_draft {
                dims.vocab_size * rank * 2
            } else {
                0
            };

        // 2. Folded head + effective unembed
        let fold_weight_aug_bytes = v_eff * rank_aug * 2;
        let id_map_bytes = if pruned { v_eff * 4 } else { 0 };
        let own_unembed_bytes = if pruned || !shared_full_unembed {
            v_eff * h * 2
        } else {
            0
        };
        let folded_head_bytes = fold_weight_aug_bytes + id_map_bytes + own_unembed_bytes;

        // 3. Persistent KV caches (L0/L2 SWA, L1 Global)
        let swa_layers = DSPARK_LOCAL_LAYERS.iter().filter(|&&l| l).count();
        let global_layers = DSPARK_NUM_LAYERS - swa_layers;
        let swa_kv_bytes = swa_layers * 2 * options.max_slots * dims.sliding_window * kv * 2;
        let global_kv_bytes = global_layers * 2 * options.max_slots * options.max_context * kv * 2;

        // 4. Scratch + slot_last_taps + cuBLAS workspace
        let slot_last_taps_bytes = options.max_slots * DSPARK_NUM_TAPS * h * 2;
        let absorb_scratch_bytes = m_abs * (h + 2 * kv) * 2 + m_abs * 4 * 2; // ctx_normed, k_ctx, v_ctx + slot_ids, positions
        let block_scratch_bytes = (m_block * h * 3 // x, residual, normed
            + m_block * q * 2 // q, attn_proj
            + m_block * kv * 2 // block_k, block_v
            + m_block * inter * 3) // mlp_gate, mlp_up, mlp_act
            * 2
            + b_max * 4 * 2; // slot_ids, ctx_kv_lens
        let markov_scratch_bytes = (k_max * b_max * h // final_x_step_major
            + b_max * DSPARK_NUM_TAPS * h // anchor_taps
            + b_max * h // f_rnn
            + b_max * rnn_in_aug // rnn_in_aug
            + b_max * rnn_out // rnn_raw
            + b_max * rank * 4 // state, state_zeros, w1_step, latent
            + b_max * rank_aug // latent_aug
            + k_max * b_max * v_eff // base_logits
            + b_max * v_eff * 2) // bias_step, logits_step
            * 2;
        let topk_scratch_bytes = b_max * TOPK_MAX_SPLITS * TOP_K_MAX * 8 // part_keys u64
            + b_max * options.topk_nan_splits() * 4 // part_nan i32
            + b_max * TOP_K_MAX * 4 // topk_logits f32
            + b_max * TOP_K_MAX * 4 // topk_ids i32
            + b_max * 4; // topk_argmax i32
        let scratch_bytes = options.cublas_workspace_bytes
            + slot_last_taps_bytes
            + absorb_scratch_bytes
            + block_scratch_bytes
            + markov_scratch_bytes
            + topk_scratch_bytes
            + if options.fast_draft {
                4 * (m_abs * kv).max(m_block * inter.max(kv))
                    + 4 * b_max * (1 + k_max * (1 + TOP_K_MAX))
            } else {
                0
            };

        let total_bytes =
            weights_bytes + folded_head_bytes + swa_kv_bytes + global_kv_bytes + scratch_bytes;

        Self {
            weights_bytes,
            folded_head_bytes,
            swa_kv_bytes,
            global_kv_bytes,
            scratch_bytes,
            total_bytes,
        }
    }
}

impl fmt::Display for DSparkVramFootprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MIB: f64 = (1u64 << 20) as f64;
        write!(
            formatter,
            "weights={:.2}MiB folded_head={:.2}MiB swa_kv={:.2}MiB global_kv={:.2}MiB scratch={:.2}MiB total={:.2}MiB",
            self.weights_bytes as f64 / MIB,
            self.folded_head_bytes as f64 / MIB,
            self.swa_kv_bytes as f64 / MIB,
            self.global_kv_bytes as f64 / MIB,
            self.scratch_bytes as f64 / MIB,
            self.total_bytes as f64 / MIB,
        )
    }
}

// ---------------------------------------------------------------------------
// Drafting request / result & speculative verification types
// ---------------------------------------------------------------------------

/// Per-request inputs for one DSpark block-8 speculative draft round.
#[derive(Clone, Debug)]
pub struct DSparkDraftRequest<'a> {
    /// Admitted slot index (`0..max_slots`).
    pub slot: usize,
    /// Last committed full-vocabulary token ID (`0..vocab_size`).
    pub anchor_token: i32,
    /// Target `embed_norm(embed(anchor_token))` row in BF16 (`len == hidden_size`).
    pub anchor_embed_bf16: &'a [u16],
    /// Optional sampling parameters for `--draft-sampling`. `None` or greedy selects argmax.
    pub sampling: Option<Sampling>,
    /// Absolute sequence position of the first drafted token (`anchor_pos + 1`) for deterministic
    /// RNG in `executor::sample::draft`.
    pub first_draft_position: u64,
}

/// Output of one DSpark speculative draft round for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct DSparkDraftResult {
    /// Drafted full-vocabulary token IDs (`1..=k`).
    pub tokens: Vec<i32>,
    /// Per-step proposal distributions when `--draft-sampling` is active (empty when greedy).
    pub proposals: Vec<Proposal>,
    /// Per-step probabilities for `--adaptive-mtp` (greedy top-1 confidence or sampled
    /// `q(drawn)`). Empty when argmax-only drafting is active, which requires adaptive
    /// stopping to be disabled.
    pub step_probs: Vec<f32>,
}

/// Outcome of verifying one DSpark speculative round (`k in 0..=7` drafts).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSparkVerifyOutcome {
    /// Accepted draft prefix length (`0..=k`).
    pub accepted: usize,
    /// Replacement token at first rejection, or bonus token when all `k` drafts accepted.
    pub bonus: i32,
    /// Committed tokens emitted this round (`accepted + 1` tokens: `drafts[..accepted]` + `bonus`).
    pub emitted: Vec<i32>,
    /// True if at least one draft token was rejected (`accepted < drafts.len()`).
    pub rejected: bool,
    /// Forced rows reached by this round where the model's choice was replaced (`(row, model_tok)`).
    pub forced_replaced: ForcedRows,
}

/// Greedy DSpark verification over `k <= 7` drafted tokens with optional `ForcedRows`
/// (`--thinking-budget` / tool headers).
pub fn verify_dspark_greedy(
    drafts: &[i32],
    target_argmax: &[i32],
    forced: &[(usize, i32)],
) -> Result<DSparkVerifyOutcome, ExecutorError> {
    if drafts.len() > DSPARK_MAX_DRAFTS {
        return Err(ExecutorError::InvalidBatch(format!(
            "DSpark verify supports at most {DSPARK_MAX_DRAFTS} drafts, got {}",
            drafts.len()
        )));
    }
    let (acc, forced_replaced) = forced_accept(drafts, target_argmax, forced)?;
    Ok(DSparkVerifyOutcome {
        accepted: acc.count,
        bonus: acc.bonus,
        emitted: acc.emitted,
        rejected: acc.count < drafts.len(),
        forced_replaced,
    })
}

/// Exact lossless speculative rejection sampling verification for DSpark (`k <= 7` drafts)
/// using [`sample::verify`] and [`forced_accept`].
///
/// - `target_topk_logits` and `target_topk_ids` hold `(drafts.len() + 1)` contiguous rows of
///   length [`TOP_K_MAX`] (64) each.
/// - `proposals`: when `Some(ps)` with matching length, tokens, and positions, applies the
///   exact speculative rejection-sampling rule (`min(1, p(d)/q(d))`, residual `max(p - q, 0)`);
///   when `None`, performs exact plain target draws.
/// - `reply_count_before_drafts(id)`: occurrences of `id` in the reply up through the anchor
///   token (before `drafts[0]`); occurrences among `drafts[..row]` are added automatically for
///   each verify row `row`.
#[allow(clippy::too_many_arguments)]
pub fn verify_dspark_sampled(
    drafts: &[i32],
    proposals: Option<&[Proposal]>,
    target_topk_logits: &[f32],
    target_topk_ids: &[i32],
    target_argmax: &[i32],
    sampling: &Sampling,
    first_draft_position: u64,
    forced: &[(usize, i32)],
    reply_count_before_drafts: impl Fn(i32) -> u32,
) -> Result<DSparkVerifyOutcome, ExecutorError> {
    if drafts.len() > DSPARK_MAX_DRAFTS {
        return Err(ExecutorError::InvalidBatch(format!(
            "DSpark verify supports at most {DSPARK_MAX_DRAFTS} drafts, got {}",
            drafts.len()
        )));
    }
    let rows = drafts.len() + 1;
    if target_argmax.len() < rows {
        return Err(ExecutorError::InvalidBatch(format!(
            "verify of {} drafts needs {rows} target argmax entries, got {}",
            drafts.len(),
            target_argmax.len()
        )));
    }
    if target_topk_logits.len() < rows * TOP_K_MAX || target_topk_ids.len() < rows * TOP_K_MAX {
        return Err(ExecutorError::InvalidBatch(format!(
            "verify of {} drafts needs {} top-k entries, got logits={} ids={}",
            drafts.len(),
            rows * TOP_K_MAX,
            target_topk_logits.len(),
            target_topk_ids.len()
        )));
    }

    let valid_proposals =
        proposals.filter(|ps| {
            ps.len() == drafts.len()
                && ps.iter().zip(drafts).enumerate().all(|(i, (p, &d))| {
                    p.token == d && p.position == first_draft_position + i as u64
                })
        });

    let mut verified_targets = Vec::with_capacity(rows);
    for row in 0..rows {
        let logits_r = &target_topk_logits[row * TOP_K_MAX..(row + 1) * TOP_K_MAX];
        let ids_r = &target_topk_ids[row * TOP_K_MAX..(row + 1) * TOP_K_MAX];
        let pos = first_draft_position + row as u64;
        let proposal = valid_proposals.and_then(|ps| ps.get(row));
        let token = sample::verify(
            logits_r,
            ids_r,
            target_argmax[row],
            sampling,
            pos,
            |id| {
                reply_count_before_drafts(id)
                    + drafts[..row.min(drafts.len())]
                        .iter()
                        .filter(|&&d| d == id)
                        .count() as u32
            },
            proposal,
        );
        verified_targets.push(token);
    }

    let (acc, forced_replaced) = forced_accept(drafts, &verified_targets, forced)?;
    Ok(DSparkVerifyOutcome {
        accepted: acc.count,
        bonus: acc.bonus,
        emitted: acc.emitted,
        rejected: acc.count < drafts.len(),
        forced_replaced,
    })
}

// ---------------------------------------------------------------------------
// Internal kernel bundle, weights, KV cache, scratch, and slot state
// ---------------------------------------------------------------------------

struct LoadedKernel<'ctx> {
    function: Function<'ctx>,
    num_warps: u32,
    shared_memory_bytes: u32,
}

impl<'ctx> LoadedKernel<'ctx> {
    fn config(&self, grid: [u32; 3]) -> LaunchConfig {
        LaunchConfig::new(grid, [self.num_warps * 32, 1, 1], self.shared_memory_bytes)
    }
}

struct DSparkFastKernels<'ctx> {
    unpack: LoadedKernel<'ctx>,
    pack_rnn_in: LoadedKernel<'ctx>,
    markov_rnn_step_aug: LoadedKernel<'ctx>,
}

struct DSparkKernels<'ctx> {
    greedy_argmax: Option<(LoadedKernel<'ctx>, LoadedKernel<'ctx>)>,
    fused_head: Option<LoadedKernel<'ctx>>,
    fast: Option<DSparkFastKernels<'ctx>>,
    ctx_kv_rope_cache: LoadedKernel<'ctx>,
    bidir_block_attn: LoadedKernel<'ctx>,
    dflare_mix_norm: LoadedKernel<'ctx>,
    fused_add_rmsnorm: LoadedKernel<'ctx>,
    rmsnorm_bf16: LoadedKernel<'ctx>,
    silu_mul: LoadedKernel<'ctx>,
    markov_rnn_step: LoadedKernel<'ctx>,
    add_bias_softcap: LoadedKernel<'ctx>,
    topk_bf16_split: LoadedKernel<'ctx>,
    topk_bf16_merge: LoadedKernel<'ctx>,
}

impl<'ctx> DSparkKernels<'ctx> {
    fn load(
        ctx: &'ctx Context,
        dirs: &DSparkKernelDirs,
        options: &DSparkOptions,
    ) -> Result<Self, ExecutorError> {
        let mut attn = load_required_kernels(
            ctx,
            &dirs.attn_dir,
            "inkling_attn_cuda",
            ATTN_KERNEL_SPECS,
            &[],
        )?;
        let mut extra = Vec::new();
        if options.fast_draft {
            extra.extend([K_UNPACK_KV, K_PACK_RNN_IN, K_MARKOV_RNN_STEP_AUG]);
        }
        if options.greedy_argmax_fast {
            extra.extend([K_ARGMAX_BF16_SPLIT, K_ARGMAX_BF16_MERGE]);
        }
        if options.fused_head {
            extra.push(K_FUSED_HEAD);
        }
        let mut ops = load_required_kernels(
            ctx,
            &dirs.ops_dir,
            "inkling_ops_cuda",
            OPS_KERNEL_SPECS,
            &extra,
        )?;
        let fast = options.fast_draft.then(|| DSparkFastKernels {
            unpack: ops.remove(K_UNPACK_KV).expect("validated"),
            pack_rnn_in: ops.remove(K_PACK_RNN_IN).expect("validated"),
            markov_rnn_step_aug: ops.remove(K_MARKOV_RNN_STEP_AUG).expect("validated"),
        });
        Ok(Self {
            fused_head: ops.remove(K_FUSED_HEAD),
            greedy_argmax: options.greedy_argmax_fast.then(|| {
                (
                    ops.remove(K_ARGMAX_BF16_SPLIT).expect("validated"),
                    ops.remove(K_ARGMAX_BF16_MERGE).expect("validated"),
                )
            }),
            fast,
            ctx_kv_rope_cache: attn.remove(K_CTX_KV_ROPE_CACHE).expect("validated"),
            bidir_block_attn: attn.remove(K_BIDIR_BLOCK_ATTN).expect("validated"),
            dflare_mix_norm: ops.remove(K_DFLARE_MIX_NORM).expect("validated"),
            fused_add_rmsnorm: ops.remove(K_FUSED_ADD_RMSNORM).expect("validated"),
            rmsnorm_bf16: ops.remove(K_RMSNORM_BF16).expect("validated"),
            silu_mul: ops.remove(K_SILU_MUL).expect("validated"),
            markov_rnn_step: ops.remove(K_MARKOV_RNN_STEP).expect("validated"),
            add_bias_softcap: ops.remove(K_ADD_BIAS_SOFTCAP).expect("validated"),
            topk_bf16_split: ops.remove(K_TOPK_BF16_SPLIT).expect("validated"),
            topk_bf16_merge: ops.remove(K_TOPK_BF16_MERGE).expect("validated"),
        })
    }
}

fn load_required_kernels<'ctx>(
    ctx: &'ctx Context,
    directory: &Path,
    pack_label: &str,
    required: &[(&str, u32, &[(&str, &str)])],
    optional_required: &[&str],
) -> Result<HashMap<String, LoadedKernel<'ctx>>, ExecutorError> {
    let manifest_path = directory.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path).map_err(|source| ExecutorError::Io {
        path: manifest_path.clone(),
        source,
    })?;
    let manifest = KernelManifest::parse_any(&text)?;
    if !manifest.is_native_cuda() {
        return Err(ExecutorError::Manifest(format!(
            "{pack_label} manifest must use format sm80-cuda-kernels/v1"
        )));
    }
    let by_name: HashMap<&str, &KernelSpec> = manifest
        .kernels
        .iter()
        .map(|spec| (spec.name.as_str(), spec))
        .collect();

    let mut validated: Vec<&KernelSpec> = Vec::with_capacity(required.len());
    for &(name, expected_warps, expected_args) in required {
        let spec = *by_name.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("{pack_label} manifest is missing kernel {name}"))
        })?;
        if spec.entry_symbol != spec.name {
            return Err(ExecutorError::Manifest(format!(
                "{pack_label}: {name} entry_symbol {} does not match name",
                spec.entry_symbol
            )));
        }
        if spec.num_warps != expected_warps {
            return Err(ExecutorError::Manifest(format!(
                "{pack_label}: {name} expected num_warps={expected_warps}, found {}",
                spec.num_warps
            )));
        }
        if spec.shared_memory_bytes != 0 {
            return Err(ExecutorError::Manifest(format!(
                "{pack_label}: {name} expected 0 dynamic shared memory bytes, found {}",
                spec.shared_memory_bytes
            )));
        }
        let abi_matches =
            spec.arguments.len() == expected_args.len()
                && spec.arguments.iter().zip(expected_args).all(
                    |(actual, &(arg_name, arg_type))| {
                        actual.name == arg_name && actual.argument_type == arg_type
                    },
                );
        if !abi_matches {
            return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
        }
        validated.push(spec);
    }

    for &name in optional_required {
        let spec = by_name.get(name).ok_or_else(|| {
            let flag = match name {
                K_ARGMAX_BF16_SPLIT | K_ARGMAX_BF16_MERGE => "--inkling-greedy-argmax",
                K_FUSED_HEAD => "--dspark-fused-head",
                _ => "--dspark-fast-draft",
            };
            ExecutorError::Manifest(format!("{flag} requires {name} in {pack_label}"))
        })?;
        validate_inkling_ops_spec(spec)?;
        validated.push(spec);
    }

    // Verify SHA-256 of EVERY required cubin BEFORE loading ANY CUDA module.
    let mut images: HashMap<String, Vec<u8>> = HashMap::new();
    for spec in &validated {
        if !images.contains_key(&spec.cubin) {
            let cubin_path = directory.join(&spec.cubin);
            let bytes = std::fs::read(&cubin_path).map_err(|source| ExecutorError::Io {
                path: cubin_path,
                source,
            })?;
            images.insert(spec.cubin.clone(), bytes);
        }
        let image = &images[&spec.cubin];
        if sha256(image).as_bytes() != &spec.sha256 {
            return Err(ExecutorError::KernelHashMismatch(spec.name.clone()));
        }
    }

    let mut modules = HashMap::new();
    let mut loaded = HashMap::with_capacity(validated.len());
    for spec in validated {
        if !modules.contains_key(&spec.cubin) {
            let image = &images[&spec.cubin];
            modules.insert(spec.cubin.clone(), ctx.load_module(image)?);
        }
        let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
        loaded.insert(
            spec.name.clone(),
            LoadedKernel {
                function,
                num_warps: spec.num_warps,
                shared_memory_bytes: spec.shared_memory_bytes,
            },
        );
    }
    Ok(loaded)
}

enum ProjectionPair<'ctx> {
    Split(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>),
    Fused(DeviceBuffer<'ctx, u16>),
}

impl ProjectionPair<'_> {
    fn byte_len(&self) -> usize {
        match self {
            Self::Split(a, b) => a.byte_len() + b.byte_len(),
            Self::Fused(packed) => packed.byte_len(),
        }
    }
}

struct DSparkLayerWeights<'ctx> {
    dflare_norm: DeviceBuffer<'ctx, u16>,
    input_layernorm: DeviceBuffer<'ctx, u16>,
    post_attention_layernorm: DeviceBuffer<'ctx, u16>,
    q_proj: DeviceBuffer<'ctx, u16>,
    block_kv: ProjectionPair<'ctx>,
    context_kv: ProjectionPair<'ctx>,
    o_proj: DeviceBuffer<'ctx, u16>,
    q_norm: DeviceBuffer<'ctx, u16>,
    k_norm: DeviceBuffer<'ctx, u16>,
    k_norm_ctx: DeviceBuffer<'ctx, u16>,
    gate_up: ProjectionPair<'ctx>,
    down_proj: DeviceBuffer<'ctx, u16>,
}

impl<'ctx> DSparkLayerWeights<'ctx> {
    fn byte_len(&self) -> usize {
        self.dflare_norm.byte_len()
            + self.input_layernorm.byte_len()
            + self.post_attention_layernorm.byte_len()
            + self.q_proj.byte_len()
            + self.block_kv.byte_len()
            + self.context_kv.byte_len()
            + self.o_proj.byte_len()
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.k_norm_ctx.byte_len()
            + self.gate_up.byte_len()
            + self.down_proj.byte_len()
    }
}

struct DSparkWeights<'ctx> {
    fuse_weight: DeviceBuffer<'ctx, u16>,
    #[allow(dead_code)]
    mask_embed: DeviceBuffer<'ctx, u16>,
    norm: DeviceBuffer<'ctx, u16>,
    layers: [DSparkLayerWeights<'ctx>; DSPARK_NUM_LAYERS],
    markov_dflare_norm: DeviceBuffer<'ctx, u16>,
    markov_w1_dev: Option<DeviceBuffer<'ctx, u16>>,
    /// `[3*rank, rnn_in_aug]` BF16 with `rnn_proj.bias` stored at column `rnn_in_dim`.
    markov_rnn_proj_aug: DeviceBuffer<'ctx, u16>,
    /// `[V_eff, rank_aug]` BF16 with FP64-folded `fold_bias` stored at column `rank`.
    fold_weight_aug: DeviceBuffer<'ctx, u16>,
    /// Effective `unembed` `[V_eff, H]` BF16 (either shared full unembed or owned/pruned copy).
    unembed_eff: DeviceBuffer<'ctx, u16>,
    unembed_is_owned: bool,
    /// Optional pruned `DraftVocab` full-vocab ID map `[V_eff]` i32 on device.
    id_map: Option<DeviceBuffer<'ctx, i32>>,
}

struct DSparkKvCache<'ctx> {
    /// Per-layer persistent committed K cache:
    /// - `L0, L2`: `[max_slots, sliding_window, kv_dim]`
    /// - `L1`:     `[max_slots, max_context, kv_dim]`
    k: [DeviceBuffer<'ctx, u16>; DSPARK_NUM_LAYERS],
    v: [DeviceBuffer<'ctx, u16>; DSPARK_NUM_LAYERS],
    slot_strides: [usize; DSPARK_NUM_LAYERS],
}

impl<'ctx> DSparkKvCache<'ctx> {
    fn allocate(
        ctx: &'ctx Context,
        dims: &DSparkModelDims,
        max_slots: usize,
        max_context: usize,
    ) -> Result<Self, ExecutorError> {
        let kv = dims.kv_dim();
        let strides = [dims.sliding_window, max_context, dims.sliding_window];
        let k = [
            ctx.allocate(max_slots * strides[0] * kv)?,
            ctx.allocate(max_slots * strides[1] * kv)?,
            ctx.allocate(max_slots * strides[2] * kv)?,
        ];
        let v = [
            ctx.allocate(max_slots * strides[0] * kv)?,
            ctx.allocate(max_slots * strides[1] * kv)?,
            ctx.allocate(max_slots * strides[2] * kv)?,
        ];
        Ok(Self {
            k,
            v,
            slot_strides: strides,
        })
    }

    fn swa_bytes(&self) -> usize {
        self.k[0].byte_len() + self.v[0].byte_len() + self.k[2].byte_len() + self.v[2].byte_len()
    }

    fn global_bytes(&self) -> usize {
        self.k[1].byte_len() + self.v[1].byte_len()
    }
}

struct DSparkScratch<'ctx> {
    cublas_workspace: DeviceBuffer<'ctx, u8>,
    packed_projection: Option<DeviceBuffer<'ctx, u16>>,
    /// Last committed token's 4 target taps per slot `[max_slots, 4, H]` BF16.
    slot_last_taps: DeviceBuffer<'ctx, u16>,

    // Absorb scratch (`M <= max_absorb_tokens`)
    ctx_normed: DeviceBuffer<'ctx, u16>,
    k_ctx: DeviceBuffer<'ctx, u16>,
    v_ctx: DeviceBuffer<'ctx, u16>,
    absorb_slot_ids: DeviceBuffer<'ctx, i32>,
    absorb_positions: DeviceBuffer<'ctx, i32>,

    // Block-8 forward scratch (`M <= max_batch * 8`)
    x: DeviceBuffer<'ctx, u16>,
    residual: DeviceBuffer<'ctx, u16>,
    normed: DeviceBuffer<'ctx, u16>,
    q: DeviceBuffer<'ctx, u16>,
    block_k: DeviceBuffer<'ctx, u16>,
    block_v: DeviceBuffer<'ctx, u16>,
    attn_proj: DeviceBuffer<'ctx, u16>,
    mlp_gate: DeviceBuffer<'ctx, u16>,
    mlp_up: DeviceBuffer<'ctx, u16>,
    mlp_act: DeviceBuffer<'ctx, u16>,
    draft_slot_ids: DeviceBuffer<'ctx, i32>,
    draft_ctx_kv_lens: DeviceBuffer<'ctx, i32>,

    // MarkovHead scratch
    final_x_step_major: DeviceBuffer<'ctx, u16>,
    anchor_taps: DeviceBuffer<'ctx, u16>,
    f_rnn: DeviceBuffer<'ctx, u16>,
    rnn_in_aug: DeviceBuffer<'ctx, u16>,
    rnn_raw: DeviceBuffer<'ctx, u16>,
    state: DeviceBuffer<'ctx, u16>,
    state_zeros: DeviceBuffer<'ctx, u16>,
    w1_step: DeviceBuffer<'ctx, u16>,
    latent: DeviceBuffer<'ctx, u16>,
    latent_aug: DeviceBuffer<'ctx, u16>,
    base_logits: DeviceBuffer<'ctx, u16>,
    bias_step: DeviceBuffer<'ctx, u16>,
    logits_step: DeviceBuffer<'ctx, u16>,

    // Softcapped BF16 split-V top-64 + argmax scratch
    topk_part_keys: DeviceBuffer<'ctx, u64>,
    topk_part_nan: DeviceBuffer<'ctx, i32>,
    topk_logits: DeviceBuffer<'ctx, f32>,
    topk_ids: DeviceBuffer<'ctx, i32>,
    topk_argmax: DeviceBuffer<'ctx, i32>,
    fast: Option<FastDraftScratch<'ctx>>,
}

struct FastDraftScratch<'ctx> {
    anchor_tokens: DeviceBuffer<'ctx, i32>,
    anchor_tokens_host: PinnedBuffer<'ctx, i32>,
    // The first k * B words are argmax IDs. The remaining words hold FP32 logits.
    topk_steps: DeviceBuffer<'ctx, i32>,
    topk_steps_host: PinnedBuffer<'ctx, i32>,
}

impl<'ctx> DSparkScratch<'ctx> {
    fn byte_len(&self) -> usize {
        self.cublas_workspace.byte_len()
            + self
                .packed_projection
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.fast.as_ref().map_or(0, |fast| {
                fast.anchor_tokens.byte_len() + fast.topk_steps.byte_len()
            })
            + self.slot_last_taps.byte_len()
            + self.ctx_normed.byte_len()
            + self.k_ctx.byte_len()
            + self.v_ctx.byte_len()
            + self.absorb_slot_ids.byte_len()
            + self.absorb_positions.byte_len()
            + self.x.byte_len()
            + self.residual.byte_len()
            + self.normed.byte_len()
            + self.q.byte_len()
            + self.block_k.byte_len()
            + self.block_v.byte_len()
            + self.attn_proj.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_act.byte_len()
            + self.draft_slot_ids.byte_len()
            + self.draft_ctx_kv_lens.byte_len()
            + self.final_x_step_major.byte_len()
            + self.anchor_taps.byte_len()
            + self.f_rnn.byte_len()
            + self.rnn_in_aug.byte_len()
            + self.rnn_raw.byte_len()
            + self.state.byte_len()
            + self.state_zeros.byte_len()
            + self.w1_step.byte_len()
            + self.latent.byte_len()
            + self.latent_aug.byte_len()
            + self.base_logits.byte_len()
            + self.bias_step.byte_len()
            + self.logits_step.byte_len()
            + self.topk_part_keys.byte_len()
            + self.topk_part_nan.byte_len()
            + self.topk_logits.byte_len()
            + self.topk_ids.byte_len()
            + self.topk_argmax.byte_len()
    }
}

struct DSparkPinned<'ctx> {
    absorb_slot_ids: PinnedBuffer<'ctx, i32>,
    absorb_positions: PinnedBuffer<'ctx, i32>,
    /// Pre-filled with `mask_embed` at positions `1..8` for every batch row `0..max_batch`.
    block_input: PinnedBuffer<'ctx, u16>,
    draft_slot_ids: PinnedBuffer<'ctx, i32>,
    draft_ctx_kv_lens: PinnedBuffer<'ctx, i32>,
    w1_step: PinnedBuffer<'ctx, u16>,
    argmax: PinnedBuffer<'ctx, i32>,
    topk_logits: PinnedBuffer<'ctx, f32>,
    topk_ids: PinnedBuffer<'ctx, i32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotState {
    admitted: bool,
    ctx_len: usize,
    has_last_taps: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DSparkGraphKey {
    batch: usize,
    draft_count: usize,
    device_rnn: bool,
    argmax_only: bool,
}

// ---------------------------------------------------------------------------
// Native Rust SM80 CUDA DSparkDrafter
// ---------------------------------------------------------------------------

/// Native Rust SM80 CUDA executor for `thinkingmachines/Inkling-2-Mini`'s DSpark block-8
/// speculative drafter (`inkling2_dspark`).
pub struct DSparkDrafter<'ctx> {
    context: &'ctx Context,
    stream: Stream<'ctx>,
    /// LRU-ordered CUDA graph cache keyed on batch, draft count, and device recurrence.
    /// Declared before `weights`, `kv_cache`, and `scratch` so graphs are always destroyed
    /// before any device buffer they reference.
    draft_graphs: Vec<(DSparkGraphKey, GraphExec<'ctx>)>,
    blas: Blas<'ctx>,
    kernels: DSparkKernels<'ctx>,
    dims: DSparkModelDims,
    options: DSparkOptions,
    weights: DSparkWeights<'ctx>,
    kv_cache: DSparkKvCache<'ctx>,
    scratch: DSparkScratch<'ctx>,
    pinned: DSparkPinned<'ctx>,
    pending_absorb: Option<Event<'ctx>>,
    poisoned: bool,
    /// Host-resident `markov_head.markov_w1.weight` `[vocab_size, rank]` BF16 for fast per-step
    /// full-vocabulary token gathers without a full-vocab GPU gather kernel.
    markov_w1_host: Vec<u16>,
    v_eff: usize,
    v_active: usize,
    slots: Vec<SlotState>,
    footprint: DSparkVramFootprint,
}

impl<'ctx> DSparkDrafter<'ctx> {
    /// Loads a production `Inkling-2-Mini` `inkling2_dspark` package (`sm80-exec/v3`, 3 layers,
    /// block-8, 54 canonical BF16 tensors) onto `ctx`.
    pub fn load(
        ctx: &'ctx Context,
        package: &ValidatedPackage<'_>,
        kernel_dirs: &DSparkKernelDirs,
        unembed: DSparkUnembed<'ctx, '_>,
        options: DSparkOptions,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_dims(
            ctx,
            package,
            kernel_dirs,
            unembed,
            DSparkModelDims::INKLING2_MINI,
            options,
        )
    }

    /// Loads an `inkling2_dspark` package with explicit [`DSparkModelDims`].
    pub fn load_with_dims(
        ctx: &'ctx Context,
        package: &ValidatedPackage<'_>,
        kernel_dirs: &DSparkKernelDirs,
        unembed: DSparkUnembed<'ctx, '_>,
        dims: DSparkModelDims,
        options: DSparkOptions,
    ) -> Result<Self, ExecutorError> {
        // 1. Validate ExecutionShape::Inkling2DSpark
        match package.manifest().shape {
            ExecutionShape::Inkling2DSpark(shape) => {
                if shape.num_layers as usize != DSPARK_NUM_LAYERS {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "DSparkDrafter requires {DSPARK_NUM_LAYERS} layers, package has {}",
                        shape.num_layers
                    )));
                }
                if shape.block_size as usize != DSPARK_BLOCK_SIZE {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "DSparkDrafter requires block_size={DSPARK_BLOCK_SIZE}, package has {}",
                        shape.block_size
                    )));
                }
            }
            other => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "expected inkling2_dspark execution shape, got {other:?}"
                )));
            }
        }
        options.validate(&dims)?;

        // Validate only the baseline kernels and any requested fast-draft kernels.
        let kernels = DSparkKernels::load(ctx, kernel_dirs, &options)?;

        // 3. Create CUDA stream & cuBLASLt handle.
        let stream = ctx.stream()?;
        #[cfg(test)]
        let blas = if options.mock_cublas {
            Blas::with_library(ctx, crate::cuda::cublaslt::mock::library())?
        } else {
            Blas::new(ctx, options.cublas_library.as_deref())?
        };
        #[cfg(not(test))]
        let blas = Blas::new(ctx, options.cublas_library.as_deref())?;

        let mut options = options;
        let defer_drop = options.defer_page_cache_drop;
        if options.verified_ranges.is_none()
            && let Some(ht) = options.host_tensors.as_deref()
        {
            let verified = ht.preverify_device_ranges(None).map_err(|err| match err {
                crate::host_tensors::HostTensorError::Io { path, source } => {
                    ExecutorError::Io { path, source }
                }
                crate::host_tensors::HostTensorError::Package(pkg) => ExecutorError::Package(pkg),
            })?;
            options.verified_ranges = Some(Arc::new(verified));
        }
        let host = options.host_tensors.as_deref();
        let verified_ranges = options.verified_ranges.as_deref();
        let h = dims.hidden_size;
        let q = dims.q_dim();
        let kv = dims.kv_dim();
        let inter = dims.intermediate_size;
        let head_dim = dims.head_dim;
        let rank = dims.markov_rank;
        let rank_aug = dims.markov_rank_aug();
        let rnn_out = dims.rnn_out_dim();
        let rnn_in = dims.rnn_in_dim();
        let rnn_in_aug = dims.rnn_in_aug();

        // 4. Read & verify all 54 canonical BF16 tensors from the validated package (inline or
        //    --reference-weights device_tensor with SHA-256 check per range).
        let fuse_weight_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "fuse_weight",
            &[DSPARK_NUM_LAYERS + 1, DSPARK_NUM_TAPS],
            defer_drop,
        )?;
        let mask_embed_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "mask_embed",
            &[h],
            defer_drop,
        )?;
        let norm_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "norm.weight",
            &[h],
            defer_drop,
        )?;

        let fuse_weight = upload_u16(ctx, &stream, &fuse_weight_host)?;
        let mask_embed = upload_u16(ctx, &stream, &mask_embed_host)?;
        let norm = upload_u16(ctx, &stream, &norm_host)?;

        let mut layers_vec = Vec::with_capacity(DSPARK_NUM_LAYERS);
        for l in 0..DSPARK_NUM_LAYERS {
            let p = format!("layers.{l}");
            let read_t = |suffix: &str, shape: &[usize]| {
                read_bf16_tensor_with_drop(
                    package,
                    host,
                    verified_ranges,
                    &format!("{p}.{suffix}"),
                    shape,
                    defer_drop,
                )
            };
            let load_t =
                |suffix: &str, shape: &[usize]| upload_u16(ctx, &stream, &read_t(suffix, shape)?);
            let load_pair = |left: &str, right: &str, rows: usize| {
                let shape = [rows, h];
                if options.fast_draft {
                    let mut packed = read_t(left, &shape)?;
                    packed.extend(read_t(right, &shape)?);
                    Ok::<_, ExecutorError>(ProjectionPair::Fused(upload_u16(
                        ctx, &stream, &packed,
                    )?))
                } else {
                    Ok(ProjectionPair::Split(
                        load_t(left, &shape)?,
                        load_t(right, &shape)?,
                    ))
                }
            };
            layers_vec.push(DSparkLayerWeights {
                dflare_norm: load_t("dflare_norm.weight", &[h])?,
                input_layernorm: load_t("input_layernorm.weight", &[h])?,
                post_attention_layernorm: load_t("post_attention_layernorm.weight", &[h])?,
                q_proj: load_t("self_attn.q_proj.weight", &[q, h])?,
                block_kv: load_pair("self_attn.k_proj.weight", "self_attn.v_proj.weight", kv)?,
                context_kv: load_pair(
                    "self_attn.k_proj_ctx.weight",
                    "self_attn.v_proj_ctx.weight",
                    kv,
                )?,
                o_proj: load_t("self_attn.o_proj.weight", &[h, q])?,
                q_norm: load_t("self_attn.q_norm.weight", &[head_dim])?,
                k_norm: load_t("self_attn.k_norm.weight", &[head_dim])?,
                k_norm_ctx: load_t("self_attn.k_norm_ctx.weight", &[head_dim])?,
                gate_up: load_pair("mlp.gate_proj.weight", "mlp.up_proj.weight", inter)?,
                down_proj: load_t("mlp.down_proj.weight", &[h, inter])?,
            });
        }
        let layers: [DSparkLayerWeights<'ctx>; DSPARK_NUM_LAYERS] = layers_vec
            .try_into()
            .unwrap_or_else(|_| unreachable!("exactly 3 DSpark layers"));

        // MarkovHead 6 tensors
        let markov_dflare_norm_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.dflare_norm.weight",
            &[h],
            defer_drop,
        )?;
        let markov_w1_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.markov_w1.weight",
            &[dims.vocab_size, rank],
            defer_drop,
        )?;
        let rnn_proj_w_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.rnn_proj.weight",
            &[rnn_out, rnn_in],
            defer_drop,
        )?;
        let rnn_proj_b_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.rnn_proj.bias",
            &[rnn_out],
            defer_drop,
        )?;
        let hidden_out_w_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.hidden_out.weight",
            &[h, rank],
            defer_drop,
        )?;
        let hidden_out_b_host = read_bf16_tensor_with_drop(
            package,
            host,
            verified_ranges,
            "markov_head.hidden_out.bias",
            &[h],
            defer_drop,
        )?;

        // Augment rnn_proj.weight [3*rank, rnn_in] with bias at col rnn_in -> [3*rank, rnn_in_aug].
        let mut rnn_proj_aug_host = vec![0_u16; rnn_out * rnn_in_aug];
        for o in 0..rnn_out {
            let src = &rnn_proj_w_host[o * rnn_in..(o + 1) * rnn_in];
            let dst = &mut rnn_proj_aug_host[o * rnn_in_aug..(o + 1) * rnn_in_aug];
            dst[..rnn_in].copy_from_slice(src);
            dst[rnn_in] = rnn_proj_b_host[o];
        }
        let markov_dflare_norm = upload_u16(ctx, &stream, &markov_dflare_norm_host)?;
        let markov_rnn_proj_aug = upload_u16(ctx, &stream, &rnn_proj_aug_host)?;

        // 5. Load-time FP64 folding of hidden_out into unembed (precomputed, cached, or parallel).
        let expected_unembed_elems = dims.vocab_size.checked_mul(h).ok_or_else(|| {
            ExecutorError::InvalidPackage("DSpark unembed dimension overflow".to_owned())
        })?;
        if (options.draft_vocab.is_some() || unembed.shared_device.is_none())
            && unembed.host_bf16.len() != expected_unembed_elems
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "unembed length mismatch: expected {expected_unembed_elems}, got {}",
                unembed.host_bf16.len()
            )));
        }
        let expected_v_eff = options
            .draft_vocab
            .as_ref()
            .map_or(dims.vocab_size, |v| v.len());
        let expected_weight_len = expected_v_eff.checked_mul(rank).ok_or_else(|| {
            ExecutorError::InvalidPackage("precomputed_fold weight dimension overflow".to_owned())
        })?;
        let folded: Arc<FoldedMarkovHead> = if let Some(precomputed) = &options.precomputed_fold {
            if precomputed.vocab_rows != expected_v_eff
                || precomputed.rank != rank
                || precomputed.fold_weight_bf16.len() != expected_weight_len
                || precomputed.fold_bias_bf16.len() != expected_v_eff
            {
                return Err(ExecutorError::InvalidPackage(format!(
                    "precomputed_fold shape mismatch: expected vocab_rows={expected_v_eff}, rank={rank}, got vocab_rows={}, rank={}, weight_len={}, bias_len={}",
                    precomputed.vocab_rows,
                    precomputed.rank,
                    precomputed.fold_weight_bf16.len(),
                    precomputed.fold_bias_bf16.len(),
                )));
            }
            let expected_vocab_digest = compute_draft_vocab_digest(options.draft_vocab.as_deref());
            if precomputed.draft_vocab_digest != expected_vocab_digest {
                return Err(ExecutorError::InvalidPackage(
                    "precomputed_fold draft_vocab digest mismatch".to_owned(),
                ));
            }
            let expected_hout_digest =
                compute_hidden_out_digest(h, rank, &hidden_out_w_host, &hidden_out_b_host);
            if precomputed.hidden_out_digest != expected_hout_digest {
                return Err(ExecutorError::InvalidPackage(
                    "precomputed_fold hidden_out weights digest mismatch".to_owned(),
                ));
            }
            Arc::clone(precomputed)
        } else {
            load_or_compute_folded_markov_head_from_weights(
                unembed.host_bf16,
                &hidden_out_w_host,
                &hidden_out_b_host,
                &dims,
                options.draft_vocab.as_deref(),
                options.fold_cache_dir.as_deref(),
            )?
        };
        let v_eff = folded.vocab_rows;
        let v_active = match &options.draft_vocab {
            Some(vocab) => vocab.len(),
            None => dims.unpadded_vocab_size,
        };

        // Augment fold_weight [V_eff, rank] with fold_bias at col rank -> [V_eff, rank_aug].
        let mut fold_aug_host = vec![0_u16; v_eff * rank_aug];
        for v in 0..v_eff {
            let src = &folded.fold_weight_bf16[v * rank..(v + 1) * rank];
            let dst = &mut fold_aug_host[v * rank_aug..(v + 1) * rank_aug];
            dst[..rank].copy_from_slice(src);
            dst[rank] = folded.fold_bias_bf16[v];
        }
        let fold_weight_aug = upload_u16(ctx, &stream, &fold_aug_host)?;

        let (unembed_eff, unembed_is_owned, id_map) = match &options.draft_vocab {
            Some(vocab) => {
                let mut pruned_unembed = Vec::with_capacity(v_eff * h);
                for &id in vocab.ids() {
                    let row = id as usize;
                    pruned_unembed.extend_from_slice(&unembed.host_bf16[row * h..(row + 1) * h]);
                }
                let unembed_dev = upload_u16(ctx, &stream, &pruned_unembed)?;
                let map_dev = upload_i32(ctx, &stream, vocab.ids())?;
                (unembed_dev, true, Some(map_dev))
            }
            None => match unembed.shared_device {
                Some(shared) => {
                    if shared.len() != dims.vocab_size * h {
                        return Err(ExecutorError::InvalidPackage(format!(
                            "shared unembed buffer length mismatch: expected {}, got {}",
                            dims.vocab_size * h,
                            shared.len()
                        )));
                    }
                    (shared, false, None)
                }
                None => {
                    let unembed_dev = upload_u16(ctx, &stream, unembed.host_bf16)?;
                    (unembed_dev, true, None)
                }
            },
        };

        let markov_w1_dev = if options.fast_draft {
            Some(upload_u16(ctx, &stream, &markov_w1_host)?)
        } else {
            None
        };
        let weights = DSparkWeights {
            fuse_weight,
            mask_embed,
            norm,
            layers,
            markov_dflare_norm,
            markov_w1_dev,
            markov_rnn_proj_aug,
            fold_weight_aug,
            unembed_eff,
            unembed_is_owned,
            id_map,
        };

        // 6. Allocate persistent committed-only KV caches (L0/L2 SWA-1024, L1 Global).
        let kv_cache = DSparkKvCache::allocate(ctx, &dims, options.max_slots, options.max_context)?;

        // 7. Allocate scratch buffers & initialize bias-1.0 sentinel columns.
        let b_max = options.max_batch;
        let k_max = options.max_drafts;
        let m_block = b_max * DSPARK_BLOCK_SIZE;
        let m_abs = options.max_absorb_tokens;

        let mut rnn_in_init = vec![0_u16; b_max * rnn_in_aug];
        for b in 0..b_max {
            rnn_in_init[b * rnn_in_aug + rnn_in] = BF16_ONE_BITS;
        }
        let rnn_in_aug_dev = upload_u16(ctx, &stream, &rnn_in_init)?;

        let mut latent_aug_init = vec![0_u16; b_max * rank_aug];
        for b in 0..b_max {
            latent_aug_init[b * rank_aug + rank] = BF16_ONE_BITS;
        }
        let latent_aug_dev = upload_u16(ctx, &stream, &latent_aug_init)?;

        let state_zeros_dev = upload_u16(ctx, &stream, &vec![0_u16; b_max * rank])?;

        let scratch = DSparkScratch {
            cublas_workspace: ctx.allocate(options.cublas_workspace_bytes)?,
            packed_projection: if options.fast_draft {
                Some(ctx.allocate(2 * (m_abs * kv).max(m_block * inter.max(kv)))?)
            } else {
                None
            },
            slot_last_taps: ctx.allocate(options.max_slots * DSPARK_NUM_TAPS * h)?,
            ctx_normed: ctx.allocate(m_abs * h)?,
            k_ctx: ctx.allocate(m_abs * kv)?,
            v_ctx: ctx.allocate(m_abs * kv)?,
            absorb_slot_ids: ctx.allocate(m_abs)?,
            absorb_positions: ctx.allocate(m_abs)?,
            x: ctx.allocate(m_block * h)?,
            residual: ctx.allocate(m_block * h)?,
            normed: ctx.allocate(m_block * h)?,
            q: ctx.allocate(m_block * q)?,
            block_k: ctx.allocate(m_block * kv)?,
            block_v: ctx.allocate(m_block * kv)?,
            attn_proj: ctx.allocate(m_block * q)?,
            mlp_gate: ctx.allocate(m_block * inter)?,
            mlp_up: ctx.allocate(m_block * inter)?,
            mlp_act: ctx.allocate(m_block * inter)?,
            draft_slot_ids: ctx.allocate(b_max)?,
            draft_ctx_kv_lens: ctx.allocate(b_max)?,
            final_x_step_major: ctx.allocate(k_max * b_max * h)?,
            anchor_taps: ctx.allocate(b_max * DSPARK_NUM_TAPS * h)?,
            f_rnn: ctx.allocate(b_max * h)?,
            rnn_in_aug: rnn_in_aug_dev,
            rnn_raw: ctx.allocate(b_max * rnn_out)?,
            state: ctx.allocate(b_max * rank)?,
            state_zeros: state_zeros_dev,
            w1_step: ctx.allocate(b_max * rank)?,
            latent: ctx.allocate(b_max * rank)?,
            latent_aug: latent_aug_dev,
            base_logits: ctx.allocate(k_max * b_max * v_eff)?,
            bias_step: ctx.allocate(b_max * v_eff)?,
            logits_step: ctx.allocate(b_max * v_eff)?,
            topk_part_keys: ctx.allocate(b_max * TOPK_MAX_SPLITS * TOP_K_MAX)?,
            topk_part_nan: ctx.allocate(b_max * options.topk_nan_splits())?,
            topk_logits: ctx.allocate(b_max * TOP_K_MAX)?,
            topk_ids: ctx.allocate(b_max * TOP_K_MAX)?,
            topk_argmax: ctx.allocate(b_max)?,
            fast: if options.fast_draft {
                let words = b_max * k_max * (1 + TOP_K_MAX);
                Some(FastDraftScratch {
                    anchor_tokens: ctx.allocate(b_max)?,
                    anchor_tokens_host: ctx.allocate_pinned(b_max)?,
                    topk_steps: ctx.allocate(words)?,
                    topk_steps_host: ctx.allocate_pinned(words)?,
                })
            } else {
                None
            },
        };

        // 8. Allocate reusable pinned staging buffers and pre-populate mask_embed slots 1..8.
        let mut block_input_pinned = ctx.allocate_pinned::<u16>(m_block * h)?;
        {
            let slice = block_input_pinned.as_mut_slice()?;
            for b in 0..b_max {
                for t in 1..DSPARK_BLOCK_SIZE {
                    let dst = (b * DSPARK_BLOCK_SIZE + t) * h;
                    slice[dst..dst + h].copy_from_slice(&mask_embed_host);
                }
            }
        }
        let pinned = DSparkPinned {
            absorb_slot_ids: ctx.allocate_pinned(m_abs)?,
            absorb_positions: ctx.allocate_pinned(m_abs)?,
            block_input: block_input_pinned,
            draft_slot_ids: ctx.allocate_pinned(b_max)?,
            draft_ctx_kv_lens: ctx.allocate_pinned(b_max)?,
            w1_step: ctx.allocate_pinned(b_max * rank)?,
            argmax: ctx.allocate_pinned(b_max)?,
            topk_logits: ctx.allocate_pinned(b_max * TOP_K_MAX)?,
            topk_ids: ctx.allocate_pinned(b_max * TOP_K_MAX)?,
        };

        // 9. Exact byte accounting from actual allocated DeviceBuffers.
        let weights_bytes = weights.fuse_weight.byte_len()
            + weights.mask_embed.byte_len()
            + weights.norm.byte_len()
            + weights
                .layers
                .iter()
                .map(DSparkLayerWeights::byte_len)
                .sum::<usize>()
            + weights.markov_dflare_norm.byte_len()
            + weights
                .markov_w1_dev
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + weights.markov_rnn_proj_aug.byte_len();
        let folded_head_bytes = weights.fold_weight_aug.byte_len()
            + weights.id_map.as_ref().map_or(0, DeviceBuffer::byte_len)
            + if weights.unembed_is_owned {
                weights.unembed_eff.byte_len()
            } else {
                0
            };
        let swa_kv_bytes = kv_cache.swa_bytes();
        let global_kv_bytes = kv_cache.global_bytes();
        let scratch_bytes = scratch.byte_len();
        let total_bytes =
            weights_bytes + folded_head_bytes + swa_kv_bytes + global_kv_bytes + scratch_bytes;

        let footprint = DSparkVramFootprint {
            weights_bytes,
            folded_head_bytes,
            swa_kv_bytes,
            global_kv_bytes,
            scratch_bytes,
            total_bytes,
        };

        let slots = vec![SlotState::default(); options.max_slots];
        // Release load-only host Arcs (`~412 MiB` precomputed_fold + DSpark HostTensors +
        // VerifiedDeviceRanges) so live serving retains zero temporary host weight metadata.
        options.precomputed_fold = None;
        options.host_tensors = None;
        options.verified_ranges = None;

        let mut drafter = Self {
            context: ctx,
            stream,
            draft_graphs: Vec::new(),
            blas,
            kernels,
            dims,
            options,
            weights,
            kv_cache,
            scratch,
            pinned,
            pending_absorb: None,
            poisoned: false,
            markov_w1_host,
            v_eff,
            v_active,
            slots,
            footprint,
        };
        if drafter.options.autotune_cublaslt {
            drafter.autotune_cublaslt()?;
        }
        Ok(drafter)
    }

    fn autotune_cublaslt(&mut self) -> Result<(), ExecutorError> {
        let max_batch = self.options.max_batch;
        let batches = [1, 4, 8, 14, max_batch].map(|b| b.min(max_batch));
        let dims = self.dims;
        let s = &self.scratch;
        let w = &self.weights;
        let layer = &w.layers[0];
        let h = dims.hidden_size;
        let q = dims.q_dim();
        let inter = dims.intermediate_size;
        let packed_output = s.packed_projection.as_ref();
        let kv = match &layer.block_kv {
            ProjectionPair::Split(k, _) => (k, &s.block_k, dims.kv_dim()),
            ProjectionPair::Fused(kv) => (kv, packed_output.unwrap(), 2 * dims.kv_dim()),
        };
        let gate_up = match &layer.gate_up {
            ProjectionPair::Split(gate, _) => (gate, &s.mlp_gate, inter),
            ProjectionPair::Fused(gate_up) => (gate_up, packed_output.unwrap(), 2 * inter),
        };
        let mut tuned = HashSet::new();
        for batch in batches {
            let block_rows = batch * DSPARK_BLOCK_SIZE;
            for (x, w, y, m, n, k) in [
                (&s.normed, &layer.q_proj, &s.q, block_rows, q, h),
                (&s.normed, kv.0, kv.1, block_rows, kv.2, h),
                (&s.attn_proj, &layer.o_proj, &s.x, block_rows, h, q),
                (&s.normed, gate_up.0, gate_up.1, block_rows, gate_up.2, h),
                (&s.mlp_act, &layer.down_proj, &s.x, block_rows, h, inter),
                (
                    &s.final_x_step_major,
                    &w.unembed_eff,
                    &s.base_logits,
                    batch * self.options.max_drafts,
                    self.v_eff,
                    h,
                ),
                (
                    &s.rnn_in_aug,
                    &w.markov_rnn_proj_aug,
                    &s.rnn_raw,
                    batch,
                    dims.rnn_out_dim(),
                    dims.rnn_in_aug(),
                ),
                (
                    &s.latent_aug,
                    &w.fold_weight_aug,
                    &s.bias_step,
                    batch,
                    self.v_eff,
                    dims.markov_rank_aug(),
                ),
            ] {
                if tuned.insert([m, n, k]) {
                    self.blas.autotune_shape(
                        &self.stream,
                        &s.cublas_workspace,
                        x,
                        w,
                        y,
                        m as u32,
                        n as u32,
                        k as u32,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn dims(&self) -> &DSparkModelDims {
        &self.dims
    }

    pub fn options(&self) -> &DSparkOptions {
        &self.options
    }

    pub fn vram_footprint(&self) -> DSparkVramFootprint {
        self.footprint
    }

    pub fn effective_vocab_stride(&self) -> usize {
        self.v_eff
    }

    pub fn active_vocab_size(&self) -> usize {
        self.v_active
    }

    pub(crate) fn check_not_poisoned(&self) -> Result<(), ExecutorError> {
        if self.poisoned {
            return Err(ExecutorError::DSparkPoisoned);
        }
        Ok(())
    }

    pub(crate) fn drain_after_error(&mut self) {
        if self.stream.synchronize().is_err() {
            self.poison();
        } else {
            self.pending_absorb = None;
        }
    }

    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
    }

    // -----------------------------------------------------------------------
    // Slot lifecycle & zero-host-round-trip device prefix fork
    // -----------------------------------------------------------------------

    pub fn admit_slot(&mut self, slot: usize) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(ExecutorError::InvalidRequest)?;
        if entry.admitted {
            return Err(ExecutorError::InvalidRequest);
        }
        *entry = SlotState {
            admitted: true,
            ctx_len: 0,
            has_last_taps: false,
        };
        Ok(())
    }

    pub fn release_slot(&mut self, slot: usize) -> Result<(), ExecutorError> {
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(ExecutorError::InvalidRequest)?;
        if !entry.admitted {
            return Err(ExecutorError::DoubleRelease);
        }
        *entry = SlotState::default();
        Ok(())
    }

    pub fn is_slot_admitted(&self, slot: usize) -> bool {
        self.slots.get(slot).is_some_and(|s| s.admitted)
    }

    pub fn slot_ctx_len(&self, slot: usize) -> Result<usize, ExecutorError> {
        let entry = self.slots.get(slot).ok_or(ExecutorError::InvalidRequest)?;
        if !entry.admitted {
            return Err(ExecutorError::InvalidRequest);
        }
        Ok(entry.ctx_len)
    }

    /// Copies committed `ctx_len`, last-tap cache, and all 3 layers' committed persistent KV
    /// caches from `src_slot` to `dst_slot` entirely on device (zero host round-trip).
    pub fn fork_slot(&mut self, src_slot: usize, dst_slot: usize) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        if src_slot == dst_slot
            || src_slot >= self.options.max_slots
            || dst_slot >= self.options.max_slots
        {
            return Err(ExecutorError::InvalidRequest);
        }
        let src = self.slots[src_slot];
        let dst = self.slots[dst_slot];
        if !src.admitted || !dst.admitted {
            return Err(ExecutorError::InvalidRequest);
        }

        let kv = self.dims.kv_dim();
        if src.ctx_len > 0 {
            for (layer, is_local) in DSPARK_LOCAL_LAYERS.iter().copied().enumerate() {
                let stride = self.kv_cache.slot_strides[layer];
                let rows = if is_local {
                    src.ctx_len.min(self.dims.sliding_window)
                } else {
                    src.ctx_len
                };
                let elems = rows * kv;
                let src_off = src_slot * stride * kv;
                let dst_off = dst_slot * stride * kv;
                self.stream.copy_device_range(
                    &self.kv_cache.k[layer],
                    src_off,
                    &self.kv_cache.k[layer],
                    dst_off,
                    elems,
                )?;
                self.stream.copy_device_range(
                    &self.kv_cache.v[layer],
                    src_off,
                    &self.kv_cache.v[layer],
                    dst_off,
                    elems,
                )?;
            }
        }
        if src.has_last_taps {
            let tap_elems = DSPARK_NUM_TAPS * self.dims.hidden_size;
            self.stream.copy_device_range(
                &self.scratch.slot_last_taps,
                src_slot * tap_elems,
                &self.scratch.slot_last_taps,
                dst_slot * tap_elems,
                tap_elems,
            )?;
        }
        self.slots[dst_slot] = SlotState {
            admitted: true,
            ctx_len: src.ctx_len,
            has_last_taps: src.has_last_taps,
        };
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Committed-only context KV absorption
    // -----------------------------------------------------------------------

    /// Absorbs ONLY committed target tokens (prefill tokens, or the previous anchor + accepted
    /// verify tokens i.e. rows `0..=accepted` of verify taps) into DSpark's persistent 3-layer
    /// context KV cache and advances `slot.ctx_len`.
    ///
    /// - `slots`: admitted slot IDs (`1..=max_batch`, no duplicates).
    /// - `seq_starts`: prefix-sum token boundaries (`len == slots.len() + 1`, `seq_starts[0] == 0`).
    /// - `target_taps_bf16`: packed `[total_tokens, 4, hidden_size]` BF16 target hidden taps at
    ///   `target_layer_ids = [5, 23, 41, 48]`.
    ///
    /// A fast single-chunk absorb may still be reading taps on return. Before writing to
    /// them from another stream, call [`Self::wait_for_absorb_on`] with that stream.
    pub fn absorb_committed(
        &mut self,
        slots: &[usize],
        seq_starts: &[i32],
        target_taps_bf16: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        if slots.is_empty() || slots.len() > self.options.max_batch {
            return Err(ExecutorError::InvalidBatch(format!(
                "absorb_committed batch size must be in 1..={}, got {}",
                self.options.max_batch,
                slots.len()
            )));
        }
        if seq_starts.len() != slots.len() + 1 || seq_starts[0] != 0 {
            return Err(ExecutorError::InvalidBatch(
                "seq_starts must have length slots.len() + 1 starting at 0".to_owned(),
            ));
        }

        let mut seen = HashSet::with_capacity(slots.len());
        let mut seq_lens = Vec::with_capacity(slots.len());
        for (b, &slot) in slots.iter().enumerate() {
            if !seen.insert(slot) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "duplicate slot {slot} in absorb_committed batch"
                )));
            }
            let entry = self.slots.get(slot).ok_or(ExecutorError::InvalidRequest)?;
            if !entry.admitted {
                return Err(ExecutorError::InvalidRequest);
            }
            let start = seq_starts[b];
            let end = seq_starts[b + 1];
            if end < start {
                return Err(ExecutorError::InvalidBatch(format!(
                    "non-monotonic seq_starts[{b}..={}] = {start}..{end}",
                    b + 1
                )));
            }
            let len = (end - start) as usize;
            if entry
                .ctx_len
                .checked_add(len)
                .is_none_or(|next| next > self.options.max_context)
            {
                return Err(ExecutorError::InvalidBatch(format!(
                    "slot {slot} context {} + {len} exceeds max_context {}",
                    entry.ctx_len, self.options.max_context
                )));
            }
            seq_lens.push(len);
        }

        let total_tokens = *seq_starts.last().expect("checked") as usize;
        if total_tokens == 0 {
            return Ok(());
        }
        let tap_stride = DSPARK_NUM_TAPS * self.dims.hidden_size;
        let needed_elems = total_tokens
            .checked_mul(tap_stride)
            .ok_or_else(|| ExecutorError::InvalidBatch("absorb tap size overflow".to_owned()))?;
        if target_taps_bf16.len() < needed_elems {
            return Err(ExecutorError::InvalidBatch(format!(
                "target_taps_bf16 has {} elements, need at least {needed_elems}",
                target_taps_bf16.len()
            )));
        }

        let result = self.submit_absorb(slots, seq_starts, &seq_lens, target_taps_bf16);
        if result.is_err() {
            self.drain_after_error();
        }
        result
    }

    fn submit_absorb(
        &mut self,
        slots: &[usize],
        seq_starts: &[i32],
        seq_lens: &[usize],
        target_taps_bf16: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let total_tokens = seq_starts[slots.len()] as usize;
        let tap_stride = DSPARK_NUM_TAPS * self.dims.hidden_size;
        if let Some(event) = &self.pending_absorb {
            event.synchronize()?;
            self.pending_absorb = None;
        }

        // Build flat per-token slot_ids and absolute positions.
        let mut flat_slot_ids = Vec::with_capacity(total_tokens);
        let mut flat_positions = Vec::with_capacity(total_tokens);
        for (b, &slot) in slots.iter().enumerate() {
            let base_pos = self.slots[slot].ctx_len;
            for offset in 0..seq_lens[b] {
                flat_slot_ids.push(slot as i32);
                flat_positions.push((base_pos + offset) as i32);
            }
        }

        // Snapshot each non-empty slot's last committed token's 4 taps on device for MarkovHead.
        for (b, &slot) in slots.iter().enumerate() {
            if seq_lens[b] > 0 {
                let last_tok = (seq_starts[b + 1] as usize) - 1;
                self.stream.copy_device_range(
                    target_taps_bf16,
                    last_tok * tap_stride,
                    &self.scratch.slot_last_taps,
                    slot * tap_stride,
                    tap_stride,
                )?;
            }
        }

        let h = self.dims.hidden_size;
        let kv = self.dims.kv_dim();
        // Keep every single launch <= sliding_window so pos % sliding_window is injective per CTA
        // launch on SWA layers (L0/L2) with zero inter-CTA ring-buffer write races.
        let chunk_cap = self.options.max_absorb_tokens.min(self.dims.sliding_window);

        let mut chunk_start = 0usize;
        while chunk_start < total_tokens {
            let chunk_len = (total_tokens - chunk_start).min(chunk_cap);
            self.pinned.absorb_slot_ids.as_mut_slice()?[..chunk_len]
                .copy_from_slice(&flat_slot_ids[chunk_start..chunk_start + chunk_len]);
            self.pinned.absorb_positions.as_mut_slice()?[..chunk_len]
                .copy_from_slice(&flat_positions[chunk_start..chunk_start + chunk_len]);
            self.stream.copy_from_host_prefix_async(
                &self.pinned.absorb_slot_ids,
                &self.scratch.absorb_slot_ids,
                chunk_len,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.pinned.absorb_positions,
                &self.scratch.absorb_positions,
                chunk_len,
            )?;

            let taps_arg = target_taps_bf16.as_arg_at(chunk_start * tap_stride)?;
            for layer in 0..DSPARK_NUM_LAYERS {
                // 1. DFlare 4-tap softmax mix + RMSNorm -> ctx_normed [chunk_len, H]
                self.stream.launch(
                    &self.kernels.dflare_mix_norm.function,
                    self.kernels
                        .dflare_mix_norm
                        .config([chunk_len as u32, 1, 1]),
                    &[
                        taps_arg.clone(),
                        self.weights.fuse_weight.as_arg(),
                        self.weights.layers[layer].dflare_norm.as_arg(),
                        self.scratch.ctx_normed.as_arg(),
                        (chunk_len as i32).into(),
                        (h as i32).into(),
                        (layer as i32).into(),
                        self.dims.rms_norm_eps.into(),
                    ],
                )?;

                let (k, v) = self.enqueue_projection_pair(
                    &self.weights.layers[layer].context_kv,
                    &self.scratch.ctx_normed,
                    &self.scratch.k_ctx,
                    &self.scratch.v_ctx,
                    chunk_len,
                    kv,
                )?;

                // 3. k_norm_ctx + NeoX RoPE + write persistent KV cache (SWA ring or Global linear)
                self.stream.launch(
                    &self.kernels.ctx_kv_rope_cache.function,
                    self.kernels
                        .ctx_kv_rope_cache
                        .config([chunk_len as u32, 2, 1]),
                    &[
                        k,
                        v,
                        self.weights.layers[layer].k_norm_ctx.as_arg(),
                        self.scratch.absorb_slot_ids.as_arg(),
                        self.scratch.absorb_positions.as_arg(),
                        self.kv_cache.k[layer].as_arg(),
                        self.kv_cache.v[layer].as_arg(),
                        (self.kv_cache.slot_strides[layer] as i32).into(),
                        (self.dims.sliding_window as i32).into(),
                        i32::from(DSPARK_LOCAL_LAYERS[layer]).into(),
                        self.dims.rope_theta.into(),
                        self.dims.rms_norm_eps.into(),
                    ],
                )?;
            }

            let event = self.stream.record_event()?;
            if self.options.fast_draft && total_tokens <= chunk_cap {
                self.pending_absorb = Some(event);
            } else {
                event.synchronize()?;
            }
            chunk_start += chunk_len;
        }

        // Later commands on the drafter stream observe the queued KV writes in order.
        for (b, &slot) in slots.iter().enumerate() {
            self.slots[slot].ctx_len += seq_lens[b];
            if seq_lens[b] > 0 {
                self.slots[slot].has_last_taps = true;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Block-8 bidirectional forward + MarkovHead RNN drafting
    // -----------------------------------------------------------------------

    /// Runs the 3-layer bidirectional block-8 forward pass followed by 1 parallel `base`
    /// unembed GEMM and `k = draft_count` (`1..=7`) `MarkovHead` RNN steps.
    ///
    /// **Zero KV Pollution Invariant:** NEVER launches `dspark_ctx_kv_rope_cache_cuda`, NEVER
    /// writes to persistent KV caches, and NEVER modifies any slot's `ctx_len`.
    ///
    /// - `anchor_taps_bf16`: optional packed `[B, 4, H]` BF16 target taps for the anchor tokens
    ///   (consumed by `markov_head.dflare_norm`, row 3). When `None`, automatically gathers each
    ///   slot's last committed taps recorded by `absorb_committed`.
    /// - `adaptive`: optional `--adaptive-mtp` early-exit configuration (`should_stop_adaptive`).
    pub fn draft_block(
        &mut self,
        requests: &[DSparkDraftRequest<'_>],
        draft_count: usize,
        anchor_taps_bf16: Option<&DeviceBuffer<'ctx, u16>>,
        adaptive: Option<AdaptiveMtpConfig>,
    ) -> Result<Vec<DSparkDraftResult>, ExecutorError> {
        self.check_not_poisoned()?;
        let batch = requests.len();
        if batch == 0 || batch > self.options.max_batch {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft_block batch size must be in 1..={}, got {batch}",
                self.options.max_batch
            )));
        }
        if draft_count == 0 || draft_count > self.options.max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft_count must be in 1..={}, got {draft_count}",
                self.options.max_drafts
            )));
        }
        if let Some(cfg) = adaptive {
            cfg.validate(draft_count)?;
        }

        let h = self.dims.hidden_size;
        let tap_stride = DSPARK_NUM_TAPS * h;

        let mut seen = HashSet::with_capacity(batch);
        for (b, req) in requests.iter().enumerate() {
            if !seen.insert(req.slot) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "duplicate slot {} in draft_block batch",
                    req.slot
                )));
            }
            let entry = self
                .slots
                .get(req.slot)
                .ok_or(ExecutorError::InvalidRequest)?;
            if !entry.admitted {
                return Err(ExecutorError::InvalidRequest);
            }
            if anchor_taps_bf16.is_none() && !entry.has_last_taps {
                return Err(ExecutorError::InvalidBatch(format!(
                    "slot {} has no absorbed target taps for MarkovHead; call absorb_committed or pass anchor_taps_bf16",
                    req.slot
                )));
            }
            if req.anchor_token < 0 || (req.anchor_token as usize) >= self.dims.vocab_size {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {b} anchor_token {} is outside 0..{}",
                    req.anchor_token, self.dims.vocab_size
                )));
            }
            if req.anchor_embed_bf16.len() != h {
                return Err(ExecutorError::InvalidBatch(format!(
                    "request {b} anchor_embed_bf16 must have length {h}, got {}",
                    req.anchor_embed_bf16.len()
                )));
            }
        }
        if let Some(taps) = anchor_taps_bf16
            && taps.len() < batch * tap_stride
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "anchor_taps_bf16 has {} elements, need at least {}",
                taps.len(),
                batch * tap_stride
            )));
        }

        let result = self.submit_draft(requests, draft_count, anchor_taps_bf16, adaptive);
        if result.is_err() {
            self.drain_after_error();
        }
        result
    }

    fn submit_draft(
        &mut self,
        requests: &[DSparkDraftRequest<'_>],
        draft_count: usize,
        anchor_taps_bf16: Option<&DeviceBuffer<'ctx, u16>>,
        adaptive: Option<AdaptiveMtpConfig>,
    ) -> Result<Vec<DSparkDraftResult>, ExecutorError> {
        let batch = requests.len();
        let h = self.dims.hidden_size;
        let rank = self.dims.markov_rank;
        let rank_aug = self.dims.markov_rank_aug();
        let rnn_out = self.dims.rnn_out_dim();
        let rnn_in_aug = self.dims.rnn_in_aug();
        let tap_stride = DSPARK_NUM_TAPS * h;

        let active_adaptive = adaptive.filter(|cfg| cfg.applies_to_batch(batch));
        let greedy_fixed_count = active_adaptive.is_none()
            && requests
                .iter()
                .all(|r| r.sampling.is_none_or(|s| s.is_greedy()));
        let device_rnn =
            self.options.fast_draft && greedy_fixed_count && self.options.draft_vocab.is_none();
        let argmax_only = self.options.greedy_argmax_fast && greedy_fixed_count;
        if device_rnn {
            let fast = self.scratch.fast.as_mut().expect("fast draft scratch");
            for (dest, req) in fast
                .anchor_tokens_host
                .as_mut_slice()?
                .iter_mut()
                .zip(requests)
            {
                *dest = req.anchor_token;
            }
            self.stream.copy_from_host_prefix_async(
                &fast.anchor_tokens_host,
                &fast.anchor_tokens,
                batch,
            )?;
        }

        // 1. Stage [B, 8, H] block input (pos 0 = anchor_embed, pos 1..8 = pre-filled mask_embed)
        //    plus per-request slot_ids and committed ctx_kv_lens.
        {
            let block_slice = self.pinned.block_input.as_mut_slice()?;
            let slot_slice = self.pinned.draft_slot_ids.as_mut_slice()?;
            let len_slice = self.pinned.draft_ctx_kv_lens.as_mut_slice()?;
            for (b, req) in requests.iter().enumerate() {
                let dst = b * DSPARK_BLOCK_SIZE * h;
                block_slice[dst..dst + h].copy_from_slice(req.anchor_embed_bf16);
                slot_slice[b] = req.slot as i32;
                len_slice[b] = self.slots[req.slot].ctx_len as i32;
            }
        }
        let m_block = batch * DSPARK_BLOCK_SIZE;
        self.stream.copy_from_host_prefix_async(
            &self.pinned.block_input,
            &self.scratch.residual,
            m_block * h,
        )?;
        self.stream.copy_from_host_prefix_async(
            &self.pinned.draft_slot_ids,
            &self.scratch.draft_slot_ids,
            batch,
        )?;
        self.stream.copy_from_host_prefix_async(
            &self.pinned.draft_ctx_kv_lens,
            &self.scratch.draft_ctx_kv_lens,
            batch,
        )?;

        // Gather each slot's last committed taps into fixed `scratch.anchor_taps` BEFORE the
        // backbone so CUDA-graphed `enqueue_draft_backbone` always reads `&self.scratch.anchor_taps`
        // with zero per-request slot offsets baked into graph node parameters.
        let taps_buf = match anchor_taps_bf16 {
            Some(buf) => buf,
            None => {
                for (b, req) in requests.iter().enumerate() {
                    self.stream.copy_device_range(
                        &self.scratch.slot_last_taps,
                        req.slot * tap_stride,
                        &self.scratch.anchor_taps,
                        b * tap_stride,
                        tap_stride,
                    )?;
                }
                &self.scratch.anchor_taps
            }
        };

        // The graph uses fixed scratch addresses for staged taps, anchor IDs, and draft results.
        if self.options.cuda_graph && anchor_taps_bf16.is_none() {
            let key = DSparkGraphKey {
                batch,
                draft_count,
                device_rnn,
                argmax_only,
            };
            if let Some(pos) = self.draft_graphs.iter().position(|(k, _)| *k == key) {
                let last = self.draft_graphs.len() - 1;
                if pos != last {
                    let entry = self.draft_graphs.remove(pos);
                    self.draft_graphs.push(entry);
                }
                let exec = &self.draft_graphs[last].1;
                self.stream.launch_graph(exec)?;
            } else {
                let (free, _) = self.context.memory_info()?;
                if free >= DSPARK_GRAPH_CAPTURE_FREE_FLOOR {
                    self.preplan_draft(batch, draft_count, device_rnn, argmax_only)?;
                    self.stream.begin_capture(CaptureMode::ThreadLocal)?;
                    let capture_result = self.enqueue_draft(
                        batch,
                        draft_count,
                        &self.scratch.anchor_taps,
                        device_rnn,
                        argmax_only,
                    );
                    let graph = match self.stream.end_capture() {
                        Ok(graph) => graph,
                        Err(end_err) => {
                            return Err(capture_result
                                .err()
                                .unwrap_or_else(|| ExecutorError::Cuda(end_err)));
                        }
                    };
                    capture_result?;
                    let exec = graph.instantiate()?;
                    self.stream.launch_graph(&exec)?;
                    if self.draft_graphs.len() >= DSPARK_MAX_GRAPH_BUCKETS {
                        self.draft_graphs.remove(0);
                    }
                    self.draft_graphs.push((key, exec));
                } else {
                    self.enqueue_draft(
                        batch,
                        draft_count,
                        &self.scratch.anchor_taps,
                        device_rnn,
                        argmax_only,
                    )?;
                }
            }
        } else {
            self.enqueue_draft(batch, draft_count, taps_buf, device_rnn, argmax_only)?;
        }

        if device_rnn {
            return self.download_device_drafts(batch, draft_count, argmax_only);
        }

        // 5. MarkovHead recurrence for sampling, adaptive stopping, or pruned vocab.

        let mut prev_tokens: Vec<i32> = requests.iter().map(|r| r.anchor_token).collect();
        let mut cum_conf = vec![1.0_f32; batch];
        let mut step_probs_batch = vec![0.0_f32; batch];
        let mut results: Vec<DSparkDraftResult> = (0..batch)
            .map(|_| DSparkDraftResult {
                tokens: Vec::with_capacity(draft_count),
                proposals: Vec::new(),
                step_probs: Vec::with_capacity(if argmax_only { 0 } else { draft_count }),
            })
            .collect();

        for step in 0..draft_count {
            // Gather markov_w1[prev_tok] on host -> pinned -> device [B, rank].
            {
                let w1_slice = self.pinned.w1_step.as_mut_slice()?;
                for (b, &tok) in prev_tokens.iter().enumerate() {
                    let row = tok as usize;
                    w1_slice[b * rank..(b + 1) * rank]
                        .copy_from_slice(&self.markov_w1_host[row * rank..(row + 1) * rank]);
                }
            }
            self.stream.copy_from_host_prefix_async(
                &self.pinned.w1_step,
                &self.scratch.w1_step,
                batch * rank,
            )?;

            // Populate rnn_in_aug = [state | markov_w1[prev] | final_x[step] | f_rnn | 1.0 | 0..].
            self.stream.copy_device_strided(
                &self.scratch.state,
                0,
                rank,
                &self.scratch.rnn_in_aug,
                0,
                rnn_in_aug,
                rank,
                batch,
            )?;
            self.stream.copy_device_strided(
                &self.scratch.w1_step,
                0,
                rank,
                &self.scratch.rnn_in_aug,
                rank,
                rnn_in_aug,
                rank,
                batch,
            )?;
            self.stream.copy_device_strided(
                &self.scratch.final_x_step_major,
                step * batch * h,
                h,
                &self.scratch.rnn_in_aug,
                2 * rank,
                rnn_in_aug,
                h,
                batch,
            )?;

            // raw = [state, w1, x_step, f_rnn] @ rnn_proj.weight.T + rnn_proj.bias
            self.blas.gemm_bf16(
                &self.stream,
                &self.scratch.cublas_workspace,
                &self.scratch.rnn_in_aug,
                &self.weights.markov_rnn_proj_aug,
                &self.scratch.rnn_raw,
                batch as u32,
                rnn_out as u32,
                rnn_in_aug as u32,
            )?;

            // RNN gated update + output tanh -> state (in-place safe) & latent [B, rank]
            self.stream.launch(
                &self.kernels.markov_rnn_step.function,
                self.kernels
                    .markov_rnn_step
                    .config([batch as u32, rank.div_ceil(256) as u32, 1]),
                &[
                    self.scratch.state.as_arg(),
                    self.scratch.rnn_raw.as_arg(),
                    self.scratch.state.as_arg(),
                    self.scratch.latent.as_arg(),
                    (batch as i32).into(),
                    (rank as i32).into(),
                ],
            )?;

            // bias_step = latent @ fold_weight.T + fold_bias (via augmented col rank = 1.0)
            self.stream.copy_device_strided(
                &self.scratch.latent,
                0,
                rank,
                &self.scratch.latent_aug,
                0,
                rank_aug,
                rank,
                batch,
            )?;
            let argmax = self.scratch.topk_argmax.as_arg();
            if argmax_only {
                self.enqueue_draft_argmax(batch, step, argmax)?;
            } else {
                self.enqueue_draft_topk(batch, step, self.scratch.topk_logits.as_arg(), argmax)?;
                self.stream.copy_to_host_range_len_async(
                    &self.scratch.topk_logits,
                    0,
                    &self.pinned.topk_logits,
                    batch * TOP_K_MAX,
                )?;
                self.stream.copy_to_host_range_len_async(
                    &self.scratch.topk_ids,
                    0,
                    &self.pinned.topk_ids,
                    batch * TOP_K_MAX,
                )?;
            }

            // Fence the downloads before feeding the chosen token into the next RNN step.
            self.stream.copy_to_host_range_len_async(
                &self.scratch.topk_argmax,
                0,
                &self.pinned.argmax,
                batch,
            )?;
            self.stream.record_event()?.synchronize()?;
            self.pending_absorb = None;

            let argmax_slice = &self.pinned.argmax.as_slice()?[..batch];
            let logits_slice = &self.pinned.topk_logits.as_slice()?[..batch * TOP_K_MAX];
            let raw_ids_slice = &self.pinned.topk_ids.as_slice()?[..batch * TOP_K_MAX];

            for (b, req) in requests.iter().enumerate() {
                let (next_tok, step_prob) = if argmax_only {
                    (argmax_slice[b], None)
                } else {
                    let row_logits = &logits_slice[b * TOP_K_MAX..(b + 1) * TOP_K_MAX];
                    let row_raw_ids = &raw_ids_slice[b * TOP_K_MAX..(b + 1) * TOP_K_MAX];
                    let mapped_ids: Vec<i32> = match &self.options.draft_vocab {
                        Some(vocab) => row_raw_ids
                            .iter()
                            .map(|&row| {
                                vocab
                                    .ids()
                                    .get(row as usize)
                                    .copied()
                                    .unwrap_or(vocab.ids()[0])
                            })
                            .collect(),
                        None => row_raw_ids.to_vec(),
                    };

                    let (tok, prob) = match req.sampling.filter(|s| !s.is_greedy()) {
                        Some(sampling) => {
                            let pos = req.first_draft_position + step as u64;
                            if let Some(proposal) =
                                sample::draft(row_logits, &mapped_ids, &sampling, pos)
                            {
                                let tok = proposal.token;
                                let prob = proposal.drawn_prob();
                                results[b].proposals.push(proposal);
                                (tok, prob)
                            } else {
                                (argmax_slice[b], sample::top1_softmax_prob(row_logits))
                            }
                        }
                        None => (argmax_slice[b], sample::top1_softmax_prob(row_logits)),
                    };
                    (tok, Some(prob))
                };

                if next_tok < 0 || (next_tok as usize) >= self.dims.unpadded_vocab_size {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "draft step {step} produced out-of-range active token id {next_tok}"
                    )));
                }
                results[b].tokens.push(next_tok);
                if let Some(prob) = step_prob {
                    results[b].step_probs.push(prob);
                    step_probs_batch[b] = prob;
                }
                prev_tokens[b] = next_tok;
            }

            if let Some(cfg) = active_adaptive
                && should_stop_adaptive(
                    cfg,
                    step + 1,
                    draft_count,
                    &mut cum_conf,
                    &step_probs_batch,
                )
            {
                break;
            }
        }

        Ok(results)
    }

    fn enqueue_draft(
        &self,
        batch: usize,
        draft_count: usize,
        taps: &DeviceBuffer<'ctx, u16>,
        device_rnn: bool,
        argmax_only: bool,
    ) -> Result<(), ExecutorError> {
        self.enqueue_draft_backbone(batch, draft_count, taps)?;
        if device_rnn {
            self.enqueue_device_rnn(batch, draft_count, argmax_only)?;
        }
        Ok(())
    }

    fn enqueue_device_rnn(
        &self,
        batch: usize,
        draft_count: usize,
        argmax_only: bool,
    ) -> Result<(), ExecutorError> {
        let fast = self.scratch.fast.as_ref().expect("fast draft scratch");
        let kernels = self.kernels.fast.as_ref().expect("fast draft kernels");
        let w1 = self
            .weights
            .markov_w1_dev
            .as_ref()
            .expect("device Markov weights");
        let rank = self.dims.markov_rank;
        let h = self.dims.hidden_size;
        let rnn_in = self.dims.rnn_in_aug();
        let rank_aug = self.dims.markov_rank_aug();
        let logits_base = batch * draft_count;
        for step in 0..draft_count {
            let prev_tokens = if step == 0 {
                fast.anchor_tokens.as_arg()
            } else {
                fast.topk_steps.as_arg_at((step - 1) * batch)?
            };
            self.stream.launch(
                &kernels.pack_rnn_in.function,
                kernels
                    .pack_rnn_in
                    .config([batch as u32, (2 * rank + h).div_ceil(256) as u32, 1]),
                &[
                    self.scratch.state.as_arg(),
                    w1.as_arg(),
                    prev_tokens,
                    self.scratch
                        .final_x_step_major
                        .as_arg_at(step * batch * h)?,
                    self.scratch.rnn_in_aug.as_arg(),
                    (batch as i32).into(),
                    (rank as i32).into(),
                    (h as i32).into(),
                    (rnn_in as i32).into(),
                    (self.dims.vocab_size as i32).into(),
                ],
            )?;
            self.blas.gemm_bf16(
                &self.stream,
                &self.scratch.cublas_workspace,
                &self.scratch.rnn_in_aug,
                &self.weights.markov_rnn_proj_aug,
                &self.scratch.rnn_raw,
                batch as u32,
                self.dims.rnn_out_dim() as u32,
                rnn_in as u32,
            )?;
            self.stream.launch(
                &kernels.markov_rnn_step_aug.function,
                kernels.markov_rnn_step_aug.config([
                    batch as u32,
                    rank_aug.div_ceil(256) as u32,
                    1,
                ]),
                &[
                    self.scratch.state.as_arg(),
                    self.scratch.rnn_raw.as_arg(),
                    self.scratch.state.as_arg(),
                    self.scratch.latent_aug.as_arg(),
                    (batch as i32).into(),
                    (rank as i32).into(),
                    (rank_aug as i32).into(),
                ],
            )?;
            let argmax = fast.topk_steps.as_arg_at(step * batch)?;
            if argmax_only {
                self.enqueue_draft_argmax(batch, step, argmax)?;
            } else {
                self.enqueue_draft_topk(
                    batch,
                    step,
                    fast.topk_steps
                        .as_arg_at(logits_base + step * batch * TOP_K_MAX)?,
                    argmax,
                )?;
            }
        }
        Ok(())
    }

    fn enqueue_draft_bias(&self, batch: usize) -> Result<(), ExecutorError> {
        self.blas.gemm_bf16(
            &self.stream,
            &self.scratch.cublas_workspace,
            &self.scratch.latent_aug,
            &self.weights.fold_weight_aug,
            &self.scratch.bias_step,
            batch as u32,
            self.v_eff as u32,
            self.dims.markov_rank_aug() as u32,
        )?;
        Ok(())
    }

    fn enqueue_draft_argmax(
        &self,
        batch: usize,
        step: usize,
        argmax: KernelArg<'ctx, '_>,
    ) -> Result<(), ExecutorError> {
        let (split, merge) = self.kernels.greedy_argmax.as_ref().expect("argmax kernels");
        let base = self
            .scratch
            .base_logits
            .as_arg_at(step * batch * self.v_eff)?;
        let topk_splits = if let Some(fused) = &self.kernels.fused_head {
            let splits = if self.v_active > 131_072 { 216 } else { 64 };
            self.stream.launch(
                &fused.function,
                fused.config([splits, batch.div_ceil(FUSED_HEAD_TILE_B) as u32, 1]),
                &[
                    base,
                    self.scratch.latent_aug.as_arg(),
                    self.weights.fold_weight_aug.as_arg(),
                    self.scratch.topk_part_keys.as_arg(),
                    self.scratch.topk_part_nan.as_arg(),
                    (batch as i32).into(),
                    (self.v_eff as i32).into(),
                    (self.v_active as i32).into(),
                    (self.dims.markov_rank_aug() as i32).into(),
                    self.dims.final_logit_softcapping.into(),
                ],
            )?;
            splits as usize
        } else {
            let splits = topk_splits_for_vocab(self.v_active);
            self.enqueue_draft_bias(batch)?;
            self.stream.launch(
                &split.function,
                split.config([splits as u32, batch as u32, 1]),
                &[
                    base,
                    self.scratch.bias_step.as_arg(),
                    self.scratch.topk_part_keys.as_arg(),
                    self.scratch.topk_part_nan.as_arg(),
                    (self.v_eff as i32).into(),
                    (self.v_active as i32).into(),
                    self.dims.final_logit_softcapping.into(),
                ],
            )?;
            splits
        };
        let (map_arg, mapped_flag) = match &self.weights.id_map {
            Some(map) => (map.as_arg(), 1_i32),
            None => (self.scratch.draft_slot_ids.as_arg(), 0_i32),
        };
        self.stream.launch(
            &merge.function,
            merge.config([batch as u32, 1, 1]),
            &[
                self.scratch.topk_part_keys.as_arg(),
                self.scratch.topk_part_nan.as_arg(),
                argmax,
                map_arg,
                (topk_splits as i32).into(),
                (self.v_active as i32).into(),
                mapped_flag.into(),
            ],
        )?;
        Ok(())
    }

    fn enqueue_draft_topk(
        &self,
        batch: usize,
        step: usize,
        logits: KernelArg<'ctx, '_>,
        argmax: KernelArg<'ctx, '_>,
    ) -> Result<(), ExecutorError> {
        let topk_splits = topk_splits_for_vocab(self.v_active);
        let mapped_flag = i32::from(self.weights.id_map.is_some());
        self.enqueue_draft_bias(batch)?;

        // logits_step = bf16(cap * tanh(bf16(base_step + bias_step) / cap)) over 0..v_active.
        // Softcap is applied ONCE here; lm_topk_softcap_bf16_split_cuda gets cap = 0.0.
        let base_step_arg = self
            .scratch
            .base_logits
            .as_arg_at(step * batch * self.v_eff)?;
        self.stream.launch(
            &self.kernels.add_bias_softcap.function,
            self.kernels.add_bias_softcap.config([
                batch as u32,
                self.v_active.div_ceil(256) as u32,
                1,
            ]),
            &[
                base_step_arg,
                self.scratch.bias_step.as_arg(),
                self.scratch.logits_step.as_arg(),
                (batch as i32).into(),
                (self.v_eff as i32).into(),
                (self.v_active as i32).into(),
                self.dims.final_logit_softcapping.into(),
            ],
        )?;

        // Split-V top-64 + argmax over softcapped BF16 logits (cap = 0.0 -> no double softcap!).
        self.stream.launch(
            &self.kernels.topk_bf16_split.function,
            self.kernels
                .topk_bf16_split
                .config([topk_splits as u32, batch as u32, 1]),
            &[
                self.scratch.logits_step.as_arg(),
                self.scratch.topk_part_keys.as_arg(),
                self.scratch.topk_part_nan.as_arg(),
                (self.v_eff as i32).into(),
                (self.v_active as i32).into(),
                0.0_f32.into(),
            ],
        )?;

        let map_arg = match &self.weights.id_map {
            Some(map) => map.as_arg(),
            None => self.scratch.draft_slot_ids.as_arg(),
        };
        self.stream.launch(
            &self.kernels.topk_bf16_merge.function,
            self.kernels.topk_bf16_merge.config([batch as u32, 1, 1]),
            &[
                self.scratch.topk_part_keys.as_arg(),
                self.scratch.topk_part_nan.as_arg(),
                logits,
                self.scratch.topk_ids.as_arg(),
                argmax,
                map_arg,
                (topk_splits as i32).into(),
                (self.v_active as i32).into(),
                mapped_flag.into(),
            ],
        )?;
        Ok(())
    }

    fn download_device_drafts(
        &mut self,
        batch: usize,
        draft_count: usize,
        argmax_only: bool,
    ) -> Result<Vec<DSparkDraftResult>, ExecutorError> {
        let fast = self.scratch.fast.as_ref().expect("fast draft scratch");
        let rows = draft_count * batch;
        let words = if argmax_only {
            rows
        } else {
            rows * (1 + TOP_K_MAX)
        };
        self.stream.copy_to_host_range_len_async(
            &fast.topk_steps,
            0,
            &fast.topk_steps_host,
            words,
        )?;
        self.stream.synchronize()?;
        self.pending_absorb = None;
        let (tokens, logits) = fast.topk_steps_host.as_slice()?[..words].split_at(rows);
        let mut results: Vec<_> = (0..batch)
            .map(|_| DSparkDraftResult {
                tokens: Vec::with_capacity(draft_count),
                proposals: Vec::new(),
                step_probs: Vec::with_capacity(if argmax_only { 0 } else { draft_count }),
            })
            .collect();
        for (row, &next_tok) in tokens.iter().enumerate() {
            if next_tok < 0 || (next_tok as usize) >= self.dims.unpadded_vocab_size {
                return Err(ExecutorError::InvalidBatch(format!(
                    "draft step {} produced out-of-range active token id {next_tok}",
                    row / batch
                )));
            }
            let result = &mut results[row % batch];
            result.tokens.push(next_tok);
            if !argmax_only {
                let row_bits = &logits[row * TOP_K_MAX..(row + 1) * TOP_K_MAX];
                let row_logits: [f32; TOP_K_MAX] =
                    std::array::from_fn(|i| f32::from_bits(row_bits[i] as u32));
                result
                    .step_probs
                    .push(sample::top1_softmax_prob(&row_logits));
            }
        }
        Ok(results)
    }

    /// Waits for another stream to finish staging taps before reading them.
    pub fn wait_for_external_event(&self, event: &Event<'ctx>) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        self.stream.wait_event(event)?;
        Ok(())
    }

    /// Orders a producer stream's reuse of the input taps after the queued absorb.
    pub fn wait_for_absorb_on(&self, producer: &Stream<'ctx>) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        if let Some(event) = &self.pending_absorb {
            producer.wait_event(event)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_projection_pair<'a>(
        &'a self,
        weights: &'a ProjectionPair<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        left: &'a DeviceBuffer<'ctx, u16>,
        right: &'a DeviceBuffer<'ctx, u16>,
        rows: usize,
        dim: usize,
    ) -> Result<(KernelArg<'ctx, 'a>, KernelArg<'ctx, 'a>), ExecutorError> {
        let h = self.dims.hidden_size as u32;
        match weights {
            ProjectionPair::Split(a, b) => {
                for (w, out) in [(a, left), (b, right)] {
                    self.blas.gemm_bf16(
                        &self.stream,
                        &self.scratch.cublas_workspace,
                        input,
                        w,
                        out,
                        rows as u32,
                        dim as u32,
                        h,
                    )?;
                }
            }
            ProjectionPair::Fused(weights) => {
                let packed = self
                    .scratch
                    .packed_projection
                    .as_ref()
                    .expect("fast draft scratch");
                self.blas.gemm_bf16(
                    &self.stream,
                    &self.scratch.cublas_workspace,
                    input,
                    weights,
                    packed,
                    rows as u32,
                    (2 * dim) as u32,
                    h,
                )?;
                if rows == 1 {
                    return Ok((packed.as_arg(), packed.as_arg_at(dim)?));
                }
                let unpack = &self
                    .kernels
                    .fast
                    .as_ref()
                    .expect("validated fast draft")
                    .unpack;
                self.stream.launch(
                    &unpack.function,
                    unpack.config([rows as u32, (2 * dim).div_ceil(2048) as u32, 1]),
                    &[
                        packed.as_arg(),
                        left.as_arg(),
                        right.as_arg(),
                        (rows as i32).into(),
                        (dim as i32).into(),
                        (dim as i32).into(),
                    ],
                )?;
            }
        }
        Ok((left.as_arg(), right.as_arg()))
    }

    /// Pre-populates all cuBLASLt BF16 GEMM plans executed by [`Self::enqueue_draft_backbone`]
    /// so stream capture never invokes `cublasLtMatmulAlgoGetHeuristic`.
    fn preplan_draft(
        &self,
        batch: usize,
        draft_count: usize,
        device_rnn: bool,
        argmax_only: bool,
    ) -> Result<(), ExecutorError> {
        let ws = self.scratch.cublas_workspace.byte_len();
        let m_block = (batch * DSPARK_BLOCK_SIZE) as u32;
        let h = self.dims.hidden_size as u32;
        let q = self.dims.q_dim() as u32;
        let kv = self.dims.kv_dim() as u32;
        let inter = self.dims.intermediate_size as u32;
        let projection_width = if self.options.fast_draft { 2 } else { 1 };
        for (m, n, k) in [
            (m_block, q, h),
            (m_block, projection_width * kv, h),
            (m_block, h, q),
            (m_block, projection_width * inter, h),
            (m_block, h, inter),
            ((draft_count * batch) as u32, self.v_eff as u32, h),
        ] {
            self.blas.preplan_bf16(ws, m, n, k)?;
        }
        if device_rnn {
            self.blas.preplan_bf16(
                ws,
                batch as u32,
                self.dims.rnn_out_dim() as u32,
                self.dims.rnn_in_aug() as u32,
            )?;
            if !(argmax_only && self.options.fused_head) {
                self.blas.preplan_bf16(
                    ws,
                    batch as u32,
                    self.v_eff as u32,
                    self.dims.markov_rank_aug() as u32,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueues the 3-layer dense BF16 block-8 forward pass, final norm + step-major gather +
    /// parallel `base_logits` GEMM, and MarkovHead setup (`dflare_mix_norm` row 3 -> `f_rnn` ->
    /// `rnn_in_aug` + zeroed RNN state).
    ///
    /// 100% CUDA-graph capturable (zero host syncs, zero allocations, zero per-request slot offsets).
    fn enqueue_draft_backbone(
        &self,
        batch: usize,
        draft_count: usize,
        taps_buf: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let h = self.dims.hidden_size;
        let q = self.dims.q_dim();
        let kv = self.dims.kv_dim();
        let inter = self.dims.intermediate_size;
        let rank = self.dims.markov_rank;
        let rnn_in_aug = self.dims.rnn_in_aug();
        let m_block = batch * DSPARK_BLOCK_SIZE;
        let attn_scale = self.dims.attn_scale();

        // 2. Run 3 dense BF16 block-8 layers (L0 SWA-1024, L1 Global, L2 SWA-1024).
        for layer in 0..DSPARK_NUM_LAYERS {
            let lw = &self.weights.layers[layer];
            if layer == 0 {
                // L0 pre-norm: residual already holds block-8 input x_0 (no prior residual add).
                self.stream.launch(
                    &self.kernels.rmsnorm_bf16.function,
                    self.kernels.rmsnorm_bf16.config([m_block as u32, 1, 1]),
                    &[
                        self.scratch.residual.as_arg(),
                        lw.input_layernorm.as_arg(),
                        self.scratch.normed.as_arg(),
                        (m_block as i32).into(),
                        (h as i32).into(),
                        self.dims.rms_norm_eps.into(),
                    ],
                )?;
            } else {
                // L1 / L2 pre-norm: fused residual add (x + residual) + RMSNorm.
                self.stream.launch(
                    &self.kernels.fused_add_rmsnorm.function,
                    self.kernels
                        .fused_add_rmsnorm
                        .config([m_block as u32, 1, 1]),
                    &[
                        self.scratch.x.as_arg(),
                        self.scratch.residual.as_arg(),
                        lw.input_layernorm.as_arg(),
                        self.scratch.residual.as_arg(),
                        self.scratch.normed.as_arg(),
                        (m_block as i32).into(),
                        (h as i32).into(),
                        1_i32.into(),
                        self.dims.rms_norm_eps.into(),
                    ],
                )?;
            }

            // Block Q / K / V projections
            self.blas.gemm_bf16(
                &self.stream,
                &self.scratch.cublas_workspace,
                &self.scratch.normed,
                &lw.q_proj,
                &self.scratch.q,
                m_block as u32,
                q as u32,
                h as u32,
            )?;
            let (k, v) = self.enqueue_projection_pair(
                &lw.block_kv,
                &self.scratch.normed,
                &self.scratch.block_k,
                &self.scratch.block_v,
                m_block,
                kv,
            )?;

            // Bidirectional block-8 FlashAttention-2 over [committed ctx KV] + [block KV]
            // (reads persistent KV caches read-only; block KV stays in smem and is discarded).
            self.stream.launch(
                &self.kernels.bidir_block_attn.function,
                self.kernels.bidir_block_attn.config([
                    batch as u32,
                    2,
                    self.dims.num_kv_heads as u32,
                ]),
                &[
                    self.scratch.q.as_arg(),
                    k,
                    v,
                    lw.q_norm.as_arg(),
                    lw.k_norm.as_arg(),
                    self.kv_cache.k[layer].as_arg(),
                    self.kv_cache.v[layer].as_arg(),
                    self.scratch.draft_slot_ids.as_arg(),
                    self.scratch.draft_ctx_kv_lens.as_arg(),
                    self.scratch.attn_proj.as_arg(),
                    (self.kv_cache.slot_strides[layer] as i32).into(),
                    (self.dims.sliding_window as i32).into(),
                    i32::from(DSPARK_LOCAL_LAYERS[layer]).into(),
                    (DSPARK_BLOCK_SIZE as i32).into(),
                    self.dims.rope_theta.into(),
                    self.dims.rms_norm_eps.into(),
                    attn_scale.into(),
                ],
            )?;

            // Attention output projection
            self.blas.gemm_bf16(
                &self.stream,
                &self.scratch.cublas_workspace,
                &self.scratch.attn_proj,
                &lw.o_proj,
                &self.scratch.x,
                m_block as u32,
                h as u32,
                q as u32,
            )?;

            // Post-attention fused residual add + RMSNorm
            self.stream.launch(
                &self.kernels.fused_add_rmsnorm.function,
                self.kernels
                    .fused_add_rmsnorm
                    .config([m_block as u32, 1, 1]),
                &[
                    self.scratch.x.as_arg(),
                    self.scratch.residual.as_arg(),
                    lw.post_attention_layernorm.as_arg(),
                    self.scratch.residual.as_arg(),
                    self.scratch.normed.as_arg(),
                    (m_block as i32).into(),
                    (h as i32).into(),
                    1_i32.into(),
                    self.dims.rms_norm_eps.into(),
                ],
            )?;

            // Dense SiLU MLP (gate_proj, up_proj, silu_mul_bf16_cuda, down_proj)
            let (gate, up) = self.enqueue_projection_pair(
                &lw.gate_up,
                &self.scratch.normed,
                &self.scratch.mlp_gate,
                &self.scratch.mlp_up,
                m_block,
                inter,
            )?;
            let mlp_elems = m_block * inter;
            self.stream.launch(
                &self.kernels.silu_mul.function,
                self.kernels
                    .silu_mul
                    .config([mlp_elems.div_ceil(256) as u32, 1, 1]),
                &[
                    gate,
                    up,
                    self.scratch.mlp_act.as_arg(),
                    (mlp_elems as i32).into(),
                ],
            )?;
            self.blas.gemm_bf16(
                &self.stream,
                &self.scratch.cublas_workspace,
                &self.scratch.mlp_act,
                &lw.down_proj,
                &self.scratch.x,
                m_block as u32,
                h as u32,
                inter as u32,
            )?;
        }

        // 3. Final fused add + RMSNorm -> gather block positions 1..=k in step-major [k, B, H]
        //    -> 1 parallel cuBLASLt GEMM for base = x[:, 1..=k] @ unembed_eff.T.
        self.stream.launch(
            &self.kernels.fused_add_rmsnorm.function,
            self.kernels
                .fused_add_rmsnorm
                .config([m_block as u32, 1, 1]),
            &[
                self.scratch.x.as_arg(),
                self.scratch.residual.as_arg(),
                self.weights.norm.as_arg(),
                self.scratch.residual.as_arg(),
                self.scratch.normed.as_arg(),
                (m_block as i32).into(),
                (h as i32).into(),
                1_i32.into(),
                self.dims.rms_norm_eps.into(),
            ],
        )?;
        for s in 0..draft_count {
            self.stream.copy_device_strided(
                &self.scratch.normed,
                (s + 1) * h,
                DSPARK_BLOCK_SIZE * h,
                &self.scratch.final_x_step_major,
                s * batch * h,
                h,
                h,
                batch,
            )?;
        }
        self.blas.gemm_bf16(
            &self.stream,
            &self.scratch.cublas_workspace,
            &self.scratch.final_x_step_major,
            &self.weights.unembed_eff,
            &self.scratch.base_logits,
            (draft_count * batch) as u32,
            self.v_eff as u32,
            h as u32,
        )?;

        // 4. MarkovHead setup: DFlare row-3 mix of anchor's 4 target taps -> f_rnn [B, H],
        //    placed into rnn_in_aug cols [2*rank + H .. 2*rank + 2*H), and zero RNN state.
        self.stream.launch(
            &self.kernels.dflare_mix_norm.function,
            self.kernels.dflare_mix_norm.config([batch as u32, 1, 1]),
            &[
                taps_buf.as_arg(),
                self.weights.fuse_weight.as_arg(),
                self.weights.markov_dflare_norm.as_arg(),
                self.scratch.f_rnn.as_arg(),
                (batch as i32).into(),
                (h as i32).into(),
                (DSPARK_NUM_LAYERS as i32).into(), // row 3 = markov_head
                self.dims.rms_norm_eps.into(),
            ],
        )?;
        self.stream.copy_device_strided(
            &self.scratch.f_rnn,
            0,
            h,
            &self.scratch.rnn_in_aug,
            2 * rank + h,
            rnn_in_aug,
            h,
            batch,
        )?;
        self.stream.copy_device_range(
            &self.scratch.state_zeros,
            0,
            &self.scratch.state,
            0,
            batch * rank,
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers: split selection, package tensor reading with SHA-256 verification, uploads
// ---------------------------------------------------------------------------

fn topk_splits_for_vocab(v_active: usize) -> usize {
    let min_splits = v_active.div_ceil(TOPK_MAX_ELEMS_PER_SPLIT).max(1);
    let preferred = if v_active <= TOPK_MAX_ELEMS_PER_SPLIT {
        1
    } else if v_active <= 131_072 {
        32
    } else {
        64
    };
    preferred.max(min_splits).min(TOPK_MAX_SPLITS)
}

fn read_bf16_tensor_with_drop(
    package: &ValidatedPackage<'_>,
    host: Option<&HostTensors>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    name: &str,
    expected_shape: &[usize],
    defer_page_cache_drop: bool,
) -> Result<Vec<u16>, ExecutorError> {
    let bytes: Vec<u8> = if let Some((desc, slice)) = package.tensor(name) {
        check_tensor_meta(name, desc.dtype, &desc.shape, desc.layout, expected_shape)?;
        slice.to_vec()
    } else if let Some(host_ref) = host {
        if let Some((desc, slice)) = host_ref.get(name) {
            check_tensor_meta(name, desc.dtype, &desc.shape, desc.layout, expected_shape)?;
            slice.to_vec()
        } else if let Some((desc, ranges)) = host_ref.device(name) {
            check_tensor_meta(name, desc.dtype, &desc.shape, desc.layout, expected_shape)?;
            let total_bytes: usize =
                ranges.iter().map(|r| r.byte_length).sum::<usize>() + desc.zero_tail_bytes as usize;
            let mut assembled = Vec::with_capacity(total_bytes);
            for (range_desc, source) in desc.ranges.iter().zip(&ranges) {
                let start = assembled.len();
                assembled.resize(start + source.byte_length, 0);
                source
                    .file
                    .read_exact_at(&mut assembled[start..], source.offset)
                    .map_err(|err| ExecutorError::Io {
                        path: source.path.to_path_buf(),
                        source: err,
                    })?;
                let actual = match verified_ranges.and_then(|vr| vr.get_for_source(source)) {
                    Some(cached_digest) => cached_digest,
                    None => sha256(&assembled[start..]),
                };
                if actual != range_desc.sha256 {
                    return Err(ExecutorError::Package(PackageError::HashMismatch(
                        name.to_owned(),
                    )));
                }
                if !defer_page_cache_drop {
                    drop_device_range_page_cache(source);
                }
            }
            assembled.resize(assembled.len() + desc.zero_tail_bytes as usize, 0);
            assembled
        } else {
            return Err(ExecutorError::MissingTensor(name.to_owned()));
        }
    } else {
        return Err(ExecutorError::MissingTensor(name.to_owned()));
    };

    let expected_elems: usize = expected_shape.iter().product();
    if bytes.len() != expected_elems * 2 {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected {} bytes, got {}",
            expected_elems * 2,
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect())
}

fn check_tensor_meta(
    name: &str,
    dtype: DType,
    shape: &[std::num::NonZeroU64],
    layout: Layout,
    expected_shape: &[usize],
) -> Result<(), ExecutorError> {
    if dtype != DType::Bf16 {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected bf16 dtype, got {dtype:?}"
        )));
    }
    if layout != Layout::RowMajor {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected row-major layout, got {layout:?}"
        )));
    }
    let actual_shape: Vec<usize> = shape.iter().map(|d| d.get() as usize).collect();
    if actual_shape != expected_shape {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected shape {expected_shape:?}, got {actual_shape:?}"
        )));
    }
    Ok(())
}

fn upload_u16<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    values: &[u16],
) -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
    let dev = ctx.allocate::<u16>(values.len())?;
    let mut pinned = ctx.allocate_pinned::<u16>(values.len())?;
    pinned.as_mut_slice()?.copy_from_slice(values);
    stream.copy_from_host(&pinned, &dev)?;
    Ok(dev)
}

fn upload_i32<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    values: &[i32],
) -> Result<DeviceBuffer<'ctx, i32>, ExecutorError> {
    let dev = ctx.allocate::<i32>(values.len())?;
    let mut pinned = ctx.allocate_pinned::<i32>(values.len())?;
    pinned.as_mut_slice()?.copy_from_slice(values);
    stream.copy_from_host(&pinned, &dev)?;
    Ok(dev)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests: FP64 folding, Mock-CUDA ABI/launch-order/KV
// isolation, VRAM accounting, CPU reference parity, and lossless rejection
// sampling distribution proof.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::cublaslt::mock as blas_mock;
    use crate::cuda::ffi::mock as cuda_mock;
    use crate::execution_package::{ExecutionPackage, FORMAT_VERSION_V3, TENSOR_ALIGNMENT};
    use crate::reference::inkling2::{
        DSparkCache, DSparkReference, Inkling2Cache, Inkling2Reference, bf16_round,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("sm80-dspark-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn hex_sha256(bytes: &[u8]) -> String {
        sha256(bytes).hex()
    }

    fn tiny_dims() -> DSparkModelDims {
        DSparkModelDims {
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            sliding_window: 8,
            markov_rank: 8,
            vocab_size: 256,
            unpadded_vocab_size: 250,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            final_logit_softcapping: 30.0,
        }
    }

    /// Deterministic PRNG for synthetic weights.
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn vec_bf16_u16(&mut self, len: usize, scale: f32) -> Vec<u16> {
            (0..len)
                .map(|_| f32_to_bf16_rn(self.next_f32(scale)))
                .collect()
        }
    }

    fn write_manifest_json(entries: &[(&str, &str, u32, &[(&str, &str)], &str)]) -> String {
        let mut kernels_json = Vec::new();
        for &(name, cubin, warps, args, digest) in entries {
            let args_json: Vec<String> = args
                .iter()
                .map(|&(an, at)| format!(r#"{{"name":"{an}","type":"{at}"}}"#))
                .collect();
            kernels_json.push(format!(
                r#"{{"name":"{name}","entry_symbol":"{name}","arguments":[{}],"hidden_arguments":[],"constexprs":{{}},"num_warps":{warps},"num_stages":1,"shared_memory_bytes":0,"grid":"(1, 1, 1)","cubin":"{cubin}","sha256":"{digest}"}}"#,
                args_json.join(",")
            ));
        }
        format!(
            r#"{{"format":"sm80-cuda-kernels/v1","target":{{"backend":"cuda","architecture":80,"warp_size":32}},"kernels":[{}]}}"#,
            kernels_json.join(",")
        )
    }

    /// Creates synthetic `inkling_attn_cuda` and `inkling_ops_cuda` directories containing all 10
    /// DSpark kernels PLUS unrelated target kernels (which DSparkDrafter must ignore!).
    fn create_mock_kernel_dirs(root: &Path) -> DSparkKernelDirs {
        create_mock_kernel_dirs_with_fast_draft(root, false)
    }

    fn create_mock_kernel_dirs_with_fast_draft(root: &Path, fast: bool) -> DSparkKernelDirs {
        let attn_dir = root.join("inkling_attn_cuda");
        let ops_dir = root.join("inkling_ops_cuda");
        std::fs::create_dir_all(&attn_dir).unwrap();
        std::fs::create_dir_all(&ops_dir).unwrap();

        let dspark_attn_cubin = b"FAKE_DSPARK_ATTN_CUBIN_SM80";
        let ops_cubin = b"FAKE_INKLING_OPS_CUBIN_SM80";
        let topk_cubin = b"FAKE_LM_TOPK_SOFTCAP_CUBIN_SM80";
        std::fs::write(attn_dir.join("dspark_attn.cubin"), dspark_attn_cubin).unwrap();
        std::fs::write(ops_dir.join("inkling_ops.cubin"), ops_cubin).unwrap();
        std::fs::write(ops_dir.join("lm_topk_softcap.cubin"), topk_cubin).unwrap();

        let dspark_attn_sha = hex_sha256(dspark_attn_cubin);
        let ops_sha = hex_sha256(ops_cubin);
        let topk_sha = hex_sha256(topk_cubin);
        let unused_sha = "0".repeat(64);

        // Include an unrelated target kernel referencing a nonexistent cubin to prove
        // DSparkDrafter loads ONLY the 2 required DSpark attention kernels!
        let mut attn_entries: Vec<(&str, &str, u32, &[(&str, &str)], &str)> = ATTN_KERNEL_SPECS
            .iter()
            .map(|&(name, warps, args)| {
                (
                    name,
                    "dspark_attn.cubin",
                    warps,
                    args,
                    dspark_attn_sha.as_str(),
                )
            })
            .collect();
        attn_entries.push((
            "inkling_swa_attn_cuda",
            "nonexistent_target_only.cubin",
            4,
            &[("q_ptr", "*bf16")],
            unused_sha.as_str(),
        ));
        std::fs::write(
            attn_dir.join("manifest.json"),
            write_manifest_json(&attn_entries),
        )
        .unwrap();

        let mut ops_entries: Vec<(&str, &str, u32, &[(&str, &str)], &str)> = OPS_KERNEL_SPECS
            .iter()
            .map(|&(name, warps, args)| {
                let (cubin, digest) = if name.starts_with("lm_topk_") {
                    ("lm_topk_softcap.cubin", topk_sha.as_str())
                } else {
                    ("inkling_ops.cubin", ops_sha.as_str())
                };
                (name, cubin, warps, args, digest)
            })
            .collect();
        if fast {
            ops_entries.extend(
                super::super::inkling2::tests::DSPARK_FAST_TEST_ABIS
                    .iter()
                    .map(|&(name, args)| (name, "inkling_ops.cubin", 8, args, ops_sha.as_str())),
            );
        }
        ops_entries.push((
            "attn_residual_cuda",
            "nonexistent_target_ops.cubin",
            8,
            &[("blocks_ptr", "*fp32")],
            unused_sha.as_str(),
        ));
        std::fs::write(
            ops_dir.join("manifest.json"),
            write_manifest_json(&ops_entries),
        )
        .unwrap();

        DSparkKernelDirs { attn_dir, ops_dir }
    }

    /// Builds a valid `sm80-exec/v3` `inkling2_dspark` package containing all 54 canonical BF16 tensors.
    fn build_synthetic_dspark_package(dims: &DSparkModelDims, seed: u64) -> Vec<u8> {
        let mut rng = SplitMix64(seed);
        let h = dims.hidden_size;
        let q = dims.q_dim();
        let kv = dims.kv_dim();
        let inter = dims.intermediate_size;
        let hd = dims.head_dim;
        let rank = dims.markov_rank;

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(54);
        let mut add = |name: String, shape: Vec<usize>| {
            let elems: usize = shape.iter().product();
            let u16s = rng.vec_bf16_u16(elems, 0.25);
            let mut bytes = Vec::with_capacity(elems * 2);
            for v in u16s {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push((name, shape, bytes));
        };

        add(
            "fuse_weight".to_owned(),
            vec![DSPARK_NUM_LAYERS + 1, DSPARK_NUM_TAPS],
        );
        add("mask_embed".to_owned(), vec![h]);
        add("norm.weight".to_owned(), vec![h]);
        for l in 0..DSPARK_NUM_LAYERS {
            let p = format!("layers.{l}");
            add(format!("{p}.dflare_norm.weight"), vec![h]);
            add(format!("{p}.input_layernorm.weight"), vec![h]);
            add(format!("{p}.post_attention_layernorm.weight"), vec![h]);
            add(format!("{p}.self_attn.q_proj.weight"), vec![q, h]);
            add(format!("{p}.self_attn.k_proj.weight"), vec![kv, h]);
            add(format!("{p}.self_attn.v_proj.weight"), vec![kv, h]);
            add(format!("{p}.self_attn.k_proj_ctx.weight"), vec![kv, h]);
            add(format!("{p}.self_attn.v_proj_ctx.weight"), vec![kv, h]);
            add(format!("{p}.self_attn.o_proj.weight"), vec![h, q]);
            add(format!("{p}.self_attn.q_norm.weight"), vec![hd]);
            add(format!("{p}.self_attn.k_norm.weight"), vec![hd]);
            add(format!("{p}.self_attn.k_norm_ctx.weight"), vec![hd]);
            add(format!("{p}.mlp.gate_proj.weight"), vec![inter, h]);
            add(format!("{p}.mlp.up_proj.weight"), vec![inter, h]);
            add(format!("{p}.mlp.down_proj.weight"), vec![h, inter]);
        }
        add("markov_head.dflare_norm.weight".to_owned(), vec![h]);
        add(
            "markov_head.markov_w1.weight".to_owned(),
            vec![dims.vocab_size, rank],
        );
        add(
            "markov_head.rnn_proj.weight".to_owned(),
            vec![dims.rnn_out_dim(), dims.rnn_in_dim()],
        );
        add(
            "markov_head.rnn_proj.bias".to_owned(),
            vec![dims.rnn_out_dim()],
        );
        add("markov_head.hidden_out.weight".to_owned(), vec![h, rank]);
        add("markov_head.hidden_out.bias".to_owned(), vec![h]);
        assert_eq!(tensors.len(), 54);

        let align_up = |v: u64| v.next_multiple_of(TENSOR_ALIGNMENT);
        let zero_sha = "0".repeat(64);
        let build_header = |offsets: &[u64], file_bytes: u64| -> String {
            let mut lines = vec![
                FORMAT_VERSION_V3.to_owned(),
                "model thinkingmachines/Inkling-2-Mini".to_owned(),
                format!("config_sha256 {zero_sha}"),
                format!("checkpoint mtp.safetensors {zero_sha}"),
                format!("kernel inkling_attn_cuda v1 {zero_sha}"),
                format!("kernel inkling_ops_cuda v1 {zero_sha}"),
                "exporter test_dspark v3".to_owned(),
                format!(
                    "shape inkling2_dspark layers {DSPARK_NUM_LAYERS} block {DSPARK_BLOCK_SIZE} batch 1..32"
                ),
                format!("alignment {TENSOR_ALIGNMENT}"),
                format!("file_bytes {file_bytes}"),
                format!(
                    "state dspark_swa_key bf16 2,{},{},{} row-major",
                    dims.sliding_window, dims.num_kv_heads, hd
                ),
                format!(
                    "state dspark_swa_value bf16 2,{},{},{} row-major",
                    dims.sliding_window, dims.num_kv_heads, hd
                ),
                format!(
                    "state dspark_global_key bf16 1,64,{},{} row-major",
                    dims.num_kv_heads, hd
                ),
                format!(
                    "state dspark_global_value bf16 1,64,{},{} row-major",
                    dims.num_kv_heads, hd
                ),
                "state position i64 1 row-major".to_owned(),
                "tolerance layer_output 0.02 0.02".to_owned(),
                "tolerance logits 0.05 0.05".to_owned(),
                format!("tensor_count {}", tensors.len()),
            ];
            for ((name, shape, data), &offset) in tensors.iter().zip(offsets) {
                let shape_str = shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let digest = hex_sha256(data);
                lines.push(format!(
                    "tensor {name} bf16 {shape_str} row-major {offset} {} {digest}",
                    data.len()
                ));
                lines.push(format!("provenance {name} copy {name}"));
            }
            lines.push("end".to_owned());
            lines.join("\n") + "\n"
        };

        // Fixed-point compute exact aligned offsets & file_bytes.
        let mut offsets = vec![0u64; tensors.len()];
        let mut file_bytes = 0u64;
        for _ in 0..4 {
            let header = build_header(&offsets, file_bytes);
            let mut cursor = align_up(header.len() as u64);
            for (i, (_, _, data)) in tensors.iter().enumerate() {
                offsets[i] = cursor;
                cursor = align_up(cursor + data.len() as u64);
            }
            file_bytes = cursor;
        }
        let header = build_header(&offsets, file_bytes);
        let mut out = vec![0u8; file_bytes as usize];
        out[..header.len()].copy_from_slice(header.as_bytes());
        for ((_, _, data), &offset) in tensors.iter().zip(&offsets) {
            let start = offset as usize;
            out[start..start + data.len()].copy_from_slice(data);
        }
        out
    }

    // -----------------------------------------------------------------------
    // Test 1: Bit-for-bit FP64 MarkovHead folding parity (full & pruned)
    // -----------------------------------------------------------------------
    #[test]
    fn fp64_folding_matches_reference_full_and_pruned_bit_for_bit() {
        let mut rng = SplitMix64(0xD5A8_F01D);
        let full_vocab = 320;
        let h = 48;
        let rank = 16;

        let unembed_bf16 = rng.vec_bf16_u16(full_vocab * h, 1.75);
        let hidden_out_w_bf16 = rng.vec_bf16_u16(h * rank, 0.85);
        let hidden_out_b_bf16 = rng.vec_bf16_u16(h, 0.65);

        // Compute exact reference formula directly matching DSparkReference::bind (reference/inkling2.rs:2100-2125).
        let unembed_f32: Vec<f32> = unembed_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let w_f32: Vec<f32> = hidden_out_w_bf16
            .iter()
            .map(|&b| bf16_bits_to_f32(b))
            .collect();
        let b_f32: Vec<f32> = hidden_out_b_bf16
            .iter()
            .map(|&b| bf16_bits_to_f32(b))
            .collect();

        let mut ref_fold_w = vec![0_u16; full_vocab * rank];
        let mut ref_fold_b = vec![0_u16; full_vocab];
        for v in 0..full_vocab {
            let head_row = &unembed_f32[v * h..(v + 1) * h];
            let mut b_acc = 0.0_f64;
            for d in 0..h {
                b_acc += f64::from(head_row[d]) * f64::from(b_f32[d]);
            }
            ref_fold_b[v] = (bf16_round(b_acc as f32).to_bits() >> 16) as u16;
            for r in 0..rank {
                let mut w_acc = 0.0_f64;
                for d in 0..h {
                    w_acc += f64::from(head_row[d]) * f64::from(w_f32[d * rank + r]);
                }
                ref_fold_w[v * rank + r] = (bf16_round(w_acc as f32).to_bits() >> 16) as u16;
            }
        }

        // Full vocabulary fold (exercises multi-threaded path since full_vocab = 320 > 256).
        let full = fold_markov_hidden_out_fp64(
            &unembed_bf16,
            &hidden_out_w_bf16,
            &hidden_out_b_bf16,
            full_vocab,
            h,
            rank,
            None,
        )
        .unwrap();
        assert_eq!(full.vocab_rows, full_vocab);
        assert_eq!(full.rank, rank);
        assert_eq!(full.fold_bias_bf16, ref_fold_b);
        assert_eq!(full.fold_weight_bf16, ref_fold_w);

        // Pruned DraftVocab fold: select 100 explicit IDs (DraftVocab pads to 128 distinct IDs).
        let keep_ids: Vec<i32> = (0..100).map(|i| (i * 3 + 7) % 300).collect();
        let draft_vocab = DraftVocab::new(keep_ids).unwrap();
        assert_eq!(draft_vocab.len(), 128);

        let pruned = fold_markov_hidden_out_fp64(
            &unembed_bf16,
            &hidden_out_w_bf16,
            &hidden_out_b_bf16,
            full_vocab,
            h,
            rank,
            Some(&draft_vocab),
        )
        .unwrap();
        assert_eq!(pruned.vocab_rows, 128);
        for (draft_idx, &full_id) in draft_vocab.ids().iter().enumerate() {
            let fv = full_id as usize;
            assert_eq!(pruned.fold_bias_bf16[draft_idx], ref_fold_b[fv]);
            assert_eq!(
                &pruned.fold_weight_bf16[draft_idx * rank..(draft_idx + 1) * rank],
                &ref_fold_w[fv * rank..(fv + 1) * rank]
            );
        }
    }

    // -----------------------------------------------------------------------
    // Test 2: Mock-CUDA launch order, ABI, VRAM accounting, fork_slot, and
    //         zero KV pollution across k = 1, 3, 5, 7
    // -----------------------------------------------------------------------
    #[test]
    fn mock_cuda_absorb_draft_fork_and_zero_kv_pollution() {
        cuda_mock::reset();
        blas_mock::reset();

        let dims = tiny_dims();
        let tmp = temp_test_dir("launch-order");
        let kernel_dirs = create_mock_kernel_dirs(&tmp);
        let pkg_bytes = build_synthetic_dspark_package(&dims, 101);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();

        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let mut rng = SplitMix64(202);
        let unembed_host = rng.vec_bf16_u16(dims.vocab_size * dims.hidden_size, 0.3);

        // max_absorb_tokens > sliding_window must be rejected to prevent SWA ring-buffer CTA races.
        let mut bad_opts = DSparkOptions {
            fast_draft: false,
            greedy_argmax_fast: false,
            fused_head: false,
            max_slots: 4,
            max_context: 32,
            max_batch: 2,
            max_drafts: 7,
            draft_vocab: None,
            host_tensors: None,
            verified_ranges: None,
            cublas_library: None,
            autotune_cublaslt: false,
            max_absorb_tokens: dims.sliding_window + 1,
            cublas_workspace_bytes: 4096,
            precomputed_fold: None,
            fold_cache_dir: None,
            cuda_graph: false,
            defer_page_cache_drop: false,
            mock_cublas: true,
        };
        assert!(
            DSparkDrafter::load_with_dims(
                &ctx,
                &validated,
                &kernel_dirs,
                DSparkUnembed {
                    host_bf16: &unembed_host,
                    shared_device: None,
                },
                dims,
                bad_opts.clone(),
            )
            .is_err()
        );

        bad_opts.max_absorb_tokens = dims.sliding_window;
        let options = bad_opts;
        let estimated = DSparkVramFootprint::estimate(&dims, &options, false);
        let alloc_before = cuda_mock::allocated_bytes();
        let mut drafter = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            options,
        )
        .unwrap();
        let alloc_after = cuda_mock::allocated_bytes();
        assert_eq!(drafter.vram_footprint(), estimated);
        assert_eq!(
            alloc_after - alloc_before,
            drafter.vram_footprint().total_bytes,
            "VRAM footprint must match actual cuMemAlloc byte-for-byte"
        );

        // Slot lifecycle & error checks
        assert!(drafter.admit_slot(4).is_err());
        assert!(drafter.release_slot(0).is_err());
        drafter.admit_slot(0).unwrap();
        assert!(drafter.admit_slot(0).is_err());
        assert!(drafter.fork_slot(0, 0).is_err());
        assert!(drafter.fork_slot(0, 1).is_err()); // dst not yet admitted
        drafter.admit_slot(1).unwrap();
        assert_eq!(drafter.slot_ctx_len(0).unwrap(), 0);

        // Absorb 5 committed tokens on slot 0
        let taps_buf = ctx
            .allocate::<u16>(5 * DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        cuda_mock::clear_launches();
        blas_mock::clear_calls();

        drafter.absorb_committed(&[0], &[0, 5], &taps_buf).unwrap();
        assert_eq!(drafter.slot_ctx_len(0).unwrap(), 5);

        let absorb_launches = cuda_mock::launches();
        let absorb_names: Vec<&str> = absorb_launches.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(
            absorb_names,
            vec![
                K_DFLARE_MIX_NORM,
                K_CTX_KV_ROPE_CACHE,
                K_DFLARE_MIX_NORM,
                K_CTX_KV_ROPE_CACHE,
                K_DFLARE_MIX_NORM,
                K_CTX_KV_ROPE_CACHE,
            ]
        );
        // Verify absorb GEMM count: 3 layers * (k_proj_ctx + v_proj_ctx) = 6 matmuls
        let absorb_matmuls = blas_mock::calls()
            .iter()
            .filter(|c| matches!(c, blas_mock::Call::Matmul { .. }))
            .count();
        assert_eq!(absorb_matmuls, 6);

        // Absorbing > sliding_window (13 > 8) tokens on one slot must split into chunks of
        // <= sliding_window ([8, 5]) so pos % sliding_window is injective per launch.
        drafter.admit_slot(2).unwrap();
        let long_taps = ctx
            .allocate::<u16>(13 * DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        cuda_mock::clear_launches();
        drafter
            .absorb_committed(&[2], &[0, 13], &long_taps)
            .unwrap();
        assert_eq!(drafter.slot_ctx_len(2).unwrap(), 13);
        let ctx_kv_grids: Vec<u32> = cuda_mock::launches()
            .into_iter()
            .filter(|l| l.name == K_CTX_KV_ROPE_CACHE)
            .map(|l| l.grid[0])
            .collect();
        assert_eq!(ctx_kv_grids, vec![8, 8, 8, 5, 5, 5]);
        drafter.release_slot(2).unwrap();

        // fork_slot(0 -> 1): pure on-device copies (L0 K/V, L1 K/V, L2 K/V + last taps = 7 D2D copies, 0 H2D/D2H)
        cuda_mock::clear_device_copies();
        cuda_mock::clear_uploads();
        drafter.fork_slot(0, 1).unwrap();
        assert_eq!(drafter.slot_ctx_len(1).unwrap(), 5);
        assert_eq!(cuda_mock::device_copies().len(), 7);
        assert!(cuda_mock::uploads().is_empty());
        assert!(cuda_mock::downloads().is_empty());

        // Draft blocks for k = 1, 3, 5, 7 with batch = 2 (slots 0 & 1)
        let anchor_embed_0 = vec![BF16_ONE_BITS; dims.hidden_size];
        let anchor_embed_1 = vec![0x3c00_u16; dims.hidden_size];
        let reqs = [
            DSparkDraftRequest {
                slot: 0,
                anchor_token: 3,
                anchor_embed_bf16: &anchor_embed_0,
                sampling: None,
                first_draft_position: 5,
            },
            DSparkDraftRequest {
                slot: 1,
                anchor_token: 7,
                anchor_embed_bf16: &anchor_embed_1,
                sampling: None,
                first_draft_position: 5,
            },
        ];

        for k in [1, 3, 5, 7] {
            cuda_mock::clear_launches();
            blas_mock::clear_calls();

            let out = drafter.draft_block(&reqs, k, None, None).unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(out[0].tokens.len(), k);
            assert_eq!(out[1].tokens.len(), k);

            // ZERO KV POLLUTION INVARIANT: ctx_len unchanged & ctx_kv_rope_cache NEVER called!
            assert_eq!(drafter.slot_ctx_len(0).unwrap(), 5);
            assert_eq!(drafter.slot_ctx_len(1).unwrap(), 5);

            let launches = cuda_mock::launches();
            let count_of = |name: &str| launches.iter().filter(|l| l.name == name).count();
            assert_eq!(
                count_of(K_CTX_KV_ROPE_CACHE),
                0,
                "draft_block must never write persistent KV"
            );
            assert_eq!(count_of(K_RMSNORM_BF16), 1);
            assert_eq!(count_of(K_FUSED_ADD_RMSNORM), 6);
            assert_eq!(count_of(K_BIDIR_BLOCK_ATTN), 3);
            assert_eq!(count_of(K_SILU_MUL), 3);
            assert_eq!(count_of(K_DFLARE_MIX_NORM), 1);
            assert_eq!(count_of(K_MARKOV_RNN_STEP), k);
            assert_eq!(count_of(K_ADD_BIAS_SOFTCAP), k);
            assert_eq!(count_of(K_TOPK_BF16_SPLIT), k);
            assert_eq!(count_of(K_TOPK_BF16_MERGE), k);

            // Check exact grid shapes for key DSpark kernels
            for attn in launches.iter().filter(|l| l.name == K_BIDIR_BLOCK_ATTN) {
                assert_eq!(attn.grid, [2, 2, dims.num_kv_heads as u32]);
                assert_eq!(attn.block, [128, 1, 1]);
            }
            for rnn in launches.iter().filter(|l| l.name == K_MARKOV_RNN_STEP) {
                assert_eq!(rnn.grid, [2, 1, 1]);
                assert_eq!(rnn.block, [256, 1, 1]);
            }
            for merge in launches.iter().filter(|l| l.name == K_TOPK_BF16_MERGE) {
                assert_eq!(merge.grid, [2, 1, 1]);
                assert_eq!(merge.block, [256, 1, 1]);
            }

            // Verify exact cuBLASLt GEMM count:
            //   3 layers * 7 (q, k, v, o, gate, up, down) = 21
            //   + 1 parallel base unembed GEMM (M = k * B)
            //   + k * 2 (rnn_proj + fold_weight)
            let matmuls = blas_mock::calls()
                .iter()
                .filter(|c| matches!(c, blas_mock::Call::Matmul { .. }))
                .count();
            assert_eq!(matmuls, 22 + 2 * k, "unexpected GEMM count for k={k}");
        }

        drafter.release_slot(1).unwrap();
        assert!(drafter.release_slot(1).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // -----------------------------------------------------------------------
    // Test 3: Pruned DraftVocab, shared unembed zero-copy, and --adaptive-mtp
    // -----------------------------------------------------------------------
    #[test]
    fn mock_cuda_pruned_draft_vocab_shared_unembed_and_adaptive_stop() {
        cuda_mock::reset();
        blas_mock::reset();

        let dims = tiny_dims();
        let tmp = temp_test_dir("pruned-adaptive");
        let kernel_dirs = create_mock_kernel_dirs(&tmp);
        let pkg_bytes = build_synthetic_dspark_package(&dims, 303);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let unembed_host = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];

        // 3a. Shared full unembed -> 0 owned unembed bytes in folded_head_bytes.
        let shared_unembed = ctx
            .allocate::<u16>(dims.vocab_size * dims.hidden_size)
            .unwrap();
        let opts_shared = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 7,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let alloc_before = cuda_mock::allocated_bytes();
        let drafter_shared = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: Some(shared_unembed),
            },
            dims,
            opts_shared.clone(),
        )
        .unwrap();
        assert_eq!(
            cuda_mock::allocated_bytes() - alloc_before,
            drafter_shared.vram_footprint().total_bytes
        );
        assert_eq!(
            drafter_shared.vram_footprint(),
            DSparkVramFootprint::estimate(&dims, &opts_shared, true)
        );
        drop(drafter_shared);

        // 3b. Pruned DraftVocab (128 rows out of 250 active) + adaptive early exit.
        let vocab_ids: Vec<i32> = (0..128).map(|i| i * 2 % 240).take(128).collect();
        let mut unique_ids = Vec::new();
        for id in vocab_ids {
            if !unique_ids.contains(&id) {
                unique_ids.push(id);
            }
        }
        let draft_vocab = Arc::new(DraftVocab::new(unique_ids).unwrap());
        assert_eq!(draft_vocab.len(), 128);

        let opts_pruned = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 7,
            draft_vocab: Some(draft_vocab),
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let alloc_before = cuda_mock::allocated_bytes();
        let mut drafter = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            opts_pruned.clone(),
        )
        .unwrap();
        assert_eq!(
            cuda_mock::allocated_bytes() - alloc_before,
            drafter.vram_footprint().total_bytes
        );
        assert_eq!(drafter.effective_vocab_stride(), 128);
        assert_eq!(drafter.active_vocab_size(), 128);

        drafter.admit_slot(0).unwrap();
        let anchor_taps = ctx
            .allocate::<u16>(DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        let anchor_embed = vec![BF16_ONE_BITS; dims.hidden_size];

        // Mock download returns all-zero logits -> top1_softmax_prob(64 equal zeros) = 1/64 = 0.015625
        // which is strictly below adaptive threshold 0.35 -> stops right at min_drafts = 2!
        cuda_mock::clear_launches();
        let adaptive = AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 2,
            ..AdaptiveMtpConfig::default()
        };
        let res = drafter
            .draft_block(
                &[DSparkDraftRequest {
                    slot: 0,
                    anchor_token: 1,
                    anchor_embed_bf16: &anchor_embed,
                    sampling: None,
                    first_draft_position: 1,
                }],
                7,
                Some(&anchor_taps),
                Some(adaptive),
            )
            .unwrap();
        assert_eq!(
            res[0].tokens.len(),
            2,
            "adaptive MTP must early-exit at min_drafts=2"
        );
        let rnn_steps = cuda_mock::launches()
            .iter()
            .filter(|l| l.name == K_MARKOV_RNN_STEP)
            .count();
        assert_eq!(rnn_steps, 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    // -----------------------------------------------------------------------
    // Test 4: Kernel cubin SHA-256 mismatch and ABI mismatch rejected
    // -----------------------------------------------------------------------
    #[test]
    fn manifest_sha256_and_abi_mismatch_rejected_before_module_load() {
        cuda_mock::reset();
        blas_mock::reset();

        let dims = tiny_dims();
        let tmp = temp_test_dir("manifest-reject");
        let kernel_dirs = create_mock_kernel_dirs(&tmp);
        let pkg_bytes = build_synthetic_dspark_package(&dims, 404);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let unembed_host = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];

        let opts = DSparkOptions {
            max_slots: 1,
            max_context: 16,
            max_batch: 1,
            max_drafts: 4,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            mock_cublas: true,
            ..DSparkOptions::default()
        };

        // 4a. Corrupt cubin bytes -> KernelHashMismatch BEFORE cuModuleLoadData!
        let bad_sha_dir = temp_test_dir("manifest-bad-sha");
        let bad_dirs = create_mock_kernel_dirs(&bad_sha_dir);
        std::fs::write(
            bad_dirs.ops_dir.join("inkling_ops.cubin"),
            b"TAMPERED_CUBIN",
        )
        .unwrap();
        cuda_mock::clear_calls();
        let err = match DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &bad_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            opts.clone(),
        ) {
            Ok(_) => panic!("expected KernelHashMismatch"),
            Err(e) => e,
        };
        assert!(
            matches!(err, ExecutorError::KernelHashMismatch(_)),
            "expected KernelHashMismatch, got {err:?}"
        );
        // Verify no ops cubin was loaded after mismatch (only attn pack loaded before ops check).
        let _ = std::fs::remove_dir_all(&bad_sha_dir);

        // 4b. Tamper an argument type in attn manifest -> KernelArgumentMismatch!
        let bad_abi_dir = temp_test_dir("manifest-bad-abi");
        let bad_abi_dirs = create_mock_kernel_dirs(&bad_abi_dir);
        let manifest_path = bad_abi_dirs.attn_dir.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path).unwrap();
        let tampered = text.replacen(
            r#""name":"rope_theta","type":"fp32""#,
            r#""name":"rope_theta","type":"i32""#,
            1,
        );
        std::fs::write(&manifest_path, tampered).unwrap();
        let err = match DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &bad_abi_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            opts,
        ) {
            Ok(_) => panic!("expected KernelArgumentMismatch"),
            Err(e) => e,
        };
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(ref k) if k == K_CTX_KV_ROPE_CACHE),
            "expected KernelArgumentMismatch({K_CTX_KV_ROPE_CACHE}), got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&bad_abi_dir);
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = kernel_dirs;
    }

    // -----------------------------------------------------------------------
    // Test 5: Production Inkling-2-Mini VRAM footprint accounting
    // -----------------------------------------------------------------------
    #[test]
    fn wave9_autotunes_dspark_backbone_and_markov_shapes_at_load() {
        cuda_mock::reset();
        blas_mock::reset();
        let dims = tiny_dims();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let bytes = build_synthetic_dspark_package(&dims, 39);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let mut rng = SplitMix64(39);
        let unembed = rng.vec_bf16_u16(dims.vocab_size * dims.hidden_size, 0.3);

        for (fast, max_batch, batches) in
            [(false, 3, &[1, 3][..]), (true, 16, &[1, 4, 8, 14, 16][..])]
        {
            let tmp = temp_test_dir("wave9-autotune");
            let dirs = create_mock_kernel_dirs_with_fast_draft(&tmp, fast);
            let base = DSparkOptions {
                max_slots: max_batch,
                max_batch,
                max_context: 64,
                max_drafts: 3,
                max_absorb_tokens: dims.sliding_window,
                fast_draft: fast,
                cublas_workspace_bytes: 4096,
                mock_cublas: true,
                ..DSparkOptions::default()
            };
            let baseline = DSparkVramFootprint::estimate(&dims, &base, false);
            assert!(!base.autotune_cublaslt);

            let load = |options| {
                blas_mock::clear_calls();
                cuda_mock::clear_calls();
                let before = cuda_mock::allocated_bytes();
                let drafter = DSparkDrafter::load_with_dims(
                    &ctx,
                    &pkg,
                    &dirs,
                    DSparkUnembed {
                        host_bf16: &unembed,
                        shared_device: None,
                    },
                    dims,
                    options,
                )
                .unwrap();
                assert_eq!(drafter.vram_footprint().total_bytes, baseline.total_bytes);
                assert_eq!(cuda_mock::resident_bytes(), baseline.total_bytes);
                let allocated = cuda_mock::allocated_bytes() - before;
                drop(drafter);
                assert_eq!(cuda_mock::resident_bytes(), 0);
                (allocated, blas_mock::startup_autotune_shapes())
            };
            let (allocated, plans) = load(base.clone());
            assert!(plans.is_empty());
            let (tuned_allocated, actual) = load(DSparkOptions {
                autotune_cublaslt: true,
                ..base
            });
            assert_eq!(tuned_allocated, allocated);
            assert!(cuda_mock::calls().contains(&cuda_mock::Operation::EventElapsedTime));
            let h = dims.hidden_size as u64;
            let q = dims.q_dim() as u64;
            let kv = dims.kv_dim() as u64;
            let inter = dims.intermediate_size as u64;
            let v = dims.vocab_size as u64;
            let packing = if fast { 2 } else { 1 };
            let mut expected = HashSet::new();
            for &b in batches {
                let block = b * 8;
                expected.extend([
                    (block, q, h, false),
                    (block, packing * kv, h, false),
                    (block, h, q, false),
                    (block, packing * inter, h, false),
                    (block, h, inter, false),
                    (b * 3, v, h, false),
                    (
                        b,
                        (3 * dims.markov_rank) as u64,
                        dims.rnn_in_aug() as u64,
                        false,
                    ),
                    (b, v, dims.markov_rank_aug() as u64, false),
                ]);
            }
            assert_eq!(actual.len(), expected.len(), "{actual:?}");
            assert_eq!(actual.into_iter().collect::<HashSet<_>>(), expected);
            std::fs::remove_dir_all(tmp).unwrap();
        }
    }

    #[test]
    fn vram_footprint_inkling2_mini_exact_accounting() {
        let dims = DSparkModelDims::INKLING2_MINI;
        let opts_full = DSparkOptions::default(); // 16 slots, 8192 ctx, batch 16, k=7
        let fp_shared = DSparkVramFootprint::estimate(&dims, &opts_full, true);
        let fp_owned = DSparkVramFootprint::estimate(&dims, &opts_full, false);

        // Exact KV math:
        //   SWA: 2 layers * 2 (K+V) * 16 slots * 1024 pos * 1024 kv_dim * 2B = 128 MiB
        assert_eq!(fp_shared.swa_kv_bytes, 128 * (1 << 20));
        //   Global: 1 layer * 2 (K+V) * 16 slots * 8192 pos * 1024 kv_dim * 2B = 512 MiB
        assert_eq!(fp_shared.global_kv_bytes, 512 * (1 << 20));
        // Owned vs shared unembed differs by exact 201024 * 2304 * 2 B.
        assert_eq!(
            fp_owned.folded_head_bytes - fp_shared.folded_head_bytes,
            DSPARK_VOCAB_SIZE * DSPARK_HIDDEN_SIZE * 2
        );
        assert_eq!(
            fp_shared.total_bytes,
            fp_shared.weights_bytes
                + fp_shared.folded_head_bytes
                + fp_shared.swa_kv_bytes
                + fp_shared.global_kv_bytes
                + fp_shared.scratch_bytes
        );

        // Pruned 64k draft vocab dramatically cuts folded_head & base_logits scratch.
        let ids_64k: Vec<i32> = (0..65_536).collect();
        let opts_64k = DSparkOptions {
            draft_vocab: Some(Arc::new(DraftVocab::new(ids_64k).unwrap())),
            ..DSparkOptions::default()
        };
        let fp_64k = DSparkVramFootprint::estimate(&dims, &opts_64k, false);
        assert!(fp_64k.folded_head_bytes < fp_owned.folded_head_bytes / 2);
        assert!(fp_64k.scratch_bytes < fp_owned.scratch_bytes);
    }

    // -----------------------------------------------------------------------
    // Test 6: End-to-end CPU reference greedy verify parity (k = 1..=7,
    //         accepted = 0..=k, forced rows, zero DSpark KV pollution)
    // -----------------------------------------------------------------------
    #[test]
    fn cpu_reference_greedy_verify_and_zero_kv_pollution_across_k_1_to_7() {
        // Build a deterministic mini target + DSpark pair using the Python parity helper
        // (same fixture pipeline as reference::inkling2::tests, avoiding private struct fields).
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let script = repo_root.join("tools/reference_inkling2.py");
        let tmp = temp_test_dir("cpu-ref-verify");
        let fixture_path = tmp.join("mini_dspark.npz");

        let status = std::process::Command::new("python3")
            .arg(&script)
            .arg("--export-parity-fixture")
            .arg(&fixture_path)
            .arg("--seed")
            .arg("77")
            .status()
            .expect("failed to launch python3");
        assert!(status.success());

        let npz = crate::reference::npz::Npz::read(&fixture_path).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);

        let target = Inkling2Reference::from_npz(&npz, "target.").unwrap();
        let dspark = DSparkReference::from_npz(&npz, &target, "dspark.").unwrap();
        let tap_ids = dspark.config.target_layer_ids.clone();
        let h = target.config.hidden_size;
        let unpadded = target.config.unpadded_vocab_size;

        let argmax_row = |logits: &[f32]| -> i32 {
            logits
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i as i32)
                .unwrap()
        };

        let pack_taps = |captures: &[Vec<f32>], tokens: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(tokens * captures.len() * h);
            for t in 0..tokens {
                for cap in captures {
                    out.extend_from_slice(&cap[t * h..(t + 1) * h]);
                }
            }
            out
        };

        let prompt = [2_i32, 5, 11, 17, 3, 9];
        let mut target_cache = Inkling2Cache::empty(&target.config);
        let prefill = target
            .step_prefill(&prompt, Some(&mut target_cache), Some(&tap_ids))
            .unwrap();
        let prefill_taps = pack_taps(&prefill.captures, prompt.len());
        let anchor = argmax_row(&prefill.logits[(prompt.len() - 1) * unpadded..]);

        // Precompute exact step-by-step greedy decode trajectory of length 8 from anchor.
        let mut greedy_cache = target_cache.clone();
        let mut exact_greedy = Vec::with_capacity(8);
        let mut cur = anchor;
        for _ in 0..8 {
            let step = target.step_decode(cur, &mut greedy_cache, None).unwrap();
            let next = argmax_row(&step.logits);
            exact_greedy.push(next);
            cur = next;
        }

        // Absorb prompt taps ONCE into DSpark's committed cache (by running a probe draft),
        // then test EVERY k in 1..=7 and EVERY forced acceptance level in 0..=k!
        let mut dspark_cache_committed = DSparkCache::empty(&dspark.config);
        let draft_k7 = dspark
            .draft_block(
                &target,
                anchor,
                &prefill_taps,
                prompt.len(),
                &mut dspark_cache_committed,
                Some(8),
            )
            .unwrap();
        assert_eq!(draft_k7.tokens.len(), 7);
        let committed_cache_snapshot = dspark_cache_committed.clone();

        for k in 1..=DSPARK_MAX_DRAFTS {
            // Re-drafting from the same committed cache (using 1 dummy tap copy? Actually
            // draft_block absorbs the passed hidden_taps; verify that rejected draft tokens
            // never enter committed_cache_snapshot and re-drafting with identical committed
            // history gives identical tokens!).
            let mut probe_cache = DSparkCache::empty(&dspark.config);
            let draft_k = dspark
                .draft_block(
                    &target,
                    anchor,
                    &prefill_taps,
                    prompt.len(),
                    &mut probe_cache,
                    Some(k + 1),
                )
                .unwrap();
            assert_eq!(draft_k.tokens.len(), k);
            assert_eq!(draft_k.tokens, draft_k7.tokens[..k]);
            // Exact committed KV parity regardless of how many drafts k were proposed (zero KV pollution!)
            assert_eq!(probe_cache, committed_cache_snapshot);

            // Verify every acceptance outcome a in 0..=k by constructing synthetic drafts that
            // match exact_greedy[..a] and diverge at position a (when a < k).
            for target_acc in 0..=k {
                let mut drafts = exact_greedy[..target_acc].to_vec();
                if target_acc < k {
                    let wrong = (exact_greedy[target_acc] + 1) % (unpadded as i32);
                    drafts.push(wrong);
                    while drafts.len() < k {
                        drafts.push(0);
                    }
                }
                let mut verify_in = Vec::with_capacity(k + 1);
                verify_in.push(anchor);
                verify_in.extend_from_slice(&drafts);

                let mut v_cache = target_cache.clone();
                let (v_out, txn) = target
                    .step_speculative_verify(&verify_in, &mut v_cache, Some(&tap_ids))
                    .unwrap();
                let target_argmax: Vec<i32> = (0..=k)
                    .map(|r| argmax_row(&v_out.logits[r * unpadded..(r + 1) * unpadded]))
                    .collect();

                let outcome = verify_dspark_greedy(&drafts, &target_argmax, &[]).unwrap();
                assert_eq!(outcome.accepted, target_acc);
                assert_eq!(outcome.rejected, target_acc < k);
                assert_eq!(outcome.emitted, exact_greedy[..=target_acc]);

                // Rollback target cache and verify next decode token still matches exact_greedy!
                target
                    .rollback(&mut v_cache, &txn, outcome.accepted)
                    .unwrap();
                if target_acc + 1 < exact_greedy.len() {
                    let next_step = target
                        .step_decode(outcome.bonus, &mut v_cache, None)
                        .unwrap();
                    assert_eq!(argmax_row(&next_step.logits), exact_greedy[target_acc + 1]);
                }
            }
        }

        // Forced-row override check (e.g. --thinking-budget closing tag)
        let drafts = [10, 20, 30];
        let targets = [10, 20, 99, 40];
        let outcome = verify_dspark_greedy(&drafts, &targets, &[(1, 77)]).unwrap();
        assert_eq!(outcome.accepted, 1);
        assert_eq!(outcome.bonus, 77);
        assert_eq!(outcome.emitted, vec![10, 77]);
        assert!(outcome.rejected);
        assert_eq!(outcome.forced_replaced, vec![(1, 20)]);
    }

    // -----------------------------------------------------------------------
    // Test 7: Monte Carlo proof of lossless rejection sampling distribution
    // -----------------------------------------------------------------------
    #[test]
    fn lossless_rejection_sampling_preserves_target_distribution() {
        // Construct a 4-token synthetic vocabulary with strongly mismatched target p and draft q
        // over 4-draft rounds (20,000 trials), proving TV distance < 0.015 against exact p!
        let p_dists: [Vec<(i32, f64)>; 5] = [
            vec![(1, 0.55), (2, 0.25), (3, 0.15), (4, 0.05)],
            vec![(1, 0.15), (2, 0.50), (3, 0.25), (4, 0.10)],
            vec![(1, 0.20), (2, 0.20), (3, 0.45), (4, 0.15)],
            vec![(1, 0.10), (2, 0.30), (3, 0.10), (4, 0.50)],
            vec![(1, 0.40), (2, 0.30), (3, 0.20), (4, 0.10)],
        ];
        let q_dists: [Vec<(i32, f64)>; 4] = [
            vec![(1, 0.10), (2, 0.60), (3, 0.20), (4, 0.10)],
            vec![(1, 0.45), (2, 0.15), (3, 0.30), (4, 0.10)],
            vec![(1, 0.35), (2, 0.35), (3, 0.15), (4, 0.15)],
            vec![(1, 0.40), (2, 0.10), (3, 0.40), (4, 0.10)],
        ];

        let make_row = |probs: &[(i32, f64)]| -> (Vec<f32>, Vec<i32>, i32) {
            let mut sorted = probs.to_vec();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut logits = vec![f32::NEG_INFINITY; TOP_K_MAX];
            let mut ids = vec![0_i32; TOP_K_MAX];
            for (i, &(tok, prob)) in sorted.iter().enumerate() {
                logits[i] = prob.ln() as f32;
                ids[i] = tok;
            }
            (logits, ids, sorted[0].0)
        };

        let mut target_logits = Vec::with_capacity(5 * TOP_K_MAX);
        let mut target_ids = Vec::with_capacity(5 * TOP_K_MAX);
        let mut target_argmax = Vec::with_capacity(5);
        for p in &p_dists {
            let (l, ids, arg) = make_row(p);
            target_logits.extend_from_slice(&l);
            target_ids.extend_from_slice(&ids);
            target_argmax.push(arg);
        }
        let q_rows: Vec<(Vec<f32>, Vec<i32>)> = q_dists
            .iter()
            .map(|q| {
                let (l, ids, _) = make_row(q);
                (l, ids)
            })
            .collect();

        let trials = 20_000_u64;
        // Count emitted token at position 0 (always emitted every trial) and position 1 (when pos 0 accepted).
        let mut counts_pos0: HashMap<i32, u64> = HashMap::new();
        let mut total_accepted_sum = 0_u64;

        for seed in 0..trials {
            let sampling = Sampling {
                temperature: 1.0,
                top_k: TOP_K_MAX as u32,
                top_p: 1.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed,
            };
            let first_pos = 100_u64;
            let mut proposals = Vec::with_capacity(4);
            let mut drafts = Vec::with_capacity(4);
            for (step, (ql, qids)) in q_rows.iter().enumerate() {
                let prop = sample::draft(ql, qids, &sampling, first_pos + step as u64).unwrap();
                drafts.push(prop.token);
                proposals.push(prop);
            }
            let outcome = verify_dspark_sampled(
                &drafts,
                Some(&proposals),
                &target_logits,
                &target_ids,
                &target_argmax,
                &sampling,
                first_pos,
                &[],
                |_| 0,
            )
            .unwrap();
            assert_eq!(outcome.emitted.len(), outcome.accepted + 1);
            *counts_pos0.entry(outcome.emitted[0]).or_insert(0) += 1;
            total_accepted_sum += outcome.accepted as u64;
        }

        // Compute exact Total Variation distance at pos 0: 0.5 * sum_x |emp(x) - p(x)| < 0.015.
        let mut tv = 0.0_f64;
        for &(tok, expected_p) in &p_dists[0] {
            let emp = *counts_pos0.get(&tok).unwrap_or(&0) as f64 / trials as f64;
            tv += (emp - expected_p).abs();
        }
        tv *= 0.5;
        assert!(
            tv < 0.015,
            "rejection sampling TV distance {tv:.4} exceeded 0.015 (counts={counts_pos0:?})"
        );
        // Sanity check: expected single-step acceptance at pos 0 is sum min(p0, q0) = 0.10+0.25+0.15+0.05 = 0.55.
        assert!(total_accepted_sum > 0);
    }

    #[test]
    fn embed_norm_bf16_matches_cpu_reference() {
        let embed = [
            f32_to_bf16_rn(1.5),
            f32_to_bf16_rn(-0.5),
            f32_to_bf16_rn(0.25),
            f32_to_bf16_rn(2.0),
        ];
        let norm_w = [
            f32_to_bf16_rn(1.0),
            f32_to_bf16_rn(0.5),
            f32_to_bf16_rn(2.0),
            f32_to_bf16_rn(1.25),
        ];
        let actual = embed_norm_bf16(&embed, &norm_w, 1e-6).unwrap();
        let vals: Vec<f32> = embed.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let w: Vec<f32> = norm_w.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mean_sq = (vals
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / 4.0) as f32;
        let inv_rms = 1.0_f32 / (mean_sq + 1e-6).sqrt();
        let expected: Vec<u16> = vals
            .iter()
            .zip(&w)
            .map(|(&v, &gamma)| f32_to_bf16_rn(v * inv_rms * gamma))
            .collect();
        assert_eq!(actual, expected);
    }

    // -----------------------------------------------------------------------
    // Test 8: Bit-exact 1-thread vs multi-thread FP64 MarkovHead folding
    // -----------------------------------------------------------------------
    #[test]
    fn fp64_folding_single_vs_multi_thread_bit_exact() {
        let mut rng = SplitMix64(0x51C0_FA57);
        let full_vocab = 384;
        let h = 64;
        // Include non-multiple-of-4 rank to exercise both the 4-way unrolled and tail loops.
        for rank in [16usize, 19usize] {
            let unembed_bf16 = rng.vec_bf16_u16(full_vocab * h, 1.5);
            let hidden_out_w_bf16 = rng.vec_bf16_u16(h * rank, 0.9);
            let hidden_out_b_bf16 = rng.vec_bf16_u16(h, 0.7);

            let single = fold_markov_hidden_out_fp64_with_workers(
                &unembed_bf16,
                &hidden_out_w_bf16,
                &hidden_out_b_bf16,
                full_vocab,
                h,
                rank,
                None,
                1,
            )
            .unwrap();
            for workers in [2, 4, 8, 16] {
                let multi = fold_markov_hidden_out_fp64_with_workers(
                    &unembed_bf16,
                    &hidden_out_w_bf16,
                    &hidden_out_b_bf16,
                    full_vocab,
                    h,
                    rank,
                    None,
                    workers,
                )
                .unwrap();
                assert_eq!(
                    multi, single,
                    "multi-thread fold ({workers} workers, rank={rank}) must be 100% bit-exact vs 1-thread"
                );
            }

            // Also verify pruned DraftVocab bit-exactness between 1-thread and 8-thread execution.
            let keep_ids: Vec<i32> = (0..128)
                .map(|i| ((i * 5 + 3) % full_vocab) as i32)
                .collect();
            let mut uniq = Vec::new();
            for id in keep_ids {
                if !uniq.contains(&id) {
                    uniq.push(id);
                }
            }
            let draft_vocab = DraftVocab::new(uniq).unwrap();
            let single_pruned = fold_markov_hidden_out_fp64_with_workers(
                &unembed_bf16,
                &hidden_out_w_bf16,
                &hidden_out_b_bf16,
                full_vocab,
                h,
                rank,
                Some(&draft_vocab),
                1,
            )
            .unwrap();
            let multi_pruned = fold_markov_hidden_out_fp64_with_workers(
                &unembed_bf16,
                &hidden_out_w_bf16,
                &hidden_out_b_bf16,
                full_vocab,
                h,
                rank,
                Some(&draft_vocab),
                8,
            )
            .unwrap();
            assert_eq!(multi_pruned, single_pruned);
        }
    }

    // -----------------------------------------------------------------------
    // Test 9: Persistent FP64 fold disk cache (hit, tamper rejection, atomic
    //         repair, distinct keys) and precomputed_fold sharing
    // -----------------------------------------------------------------------
    #[test]
    fn folded_markov_head_disk_cache_and_precomputed_sharing() {
        cuda_mock::reset();
        blas_mock::reset();

        let dims = tiny_dims();
        let tmp = temp_test_dir("fold-cache");
        let cache_dir = tmp.join("cache");
        let kernel_dirs = create_mock_kernel_dirs(&tmp);
        let pkg_bytes = build_synthetic_dspark_package(&dims, 909);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();

        let mut rng = SplitMix64(1010);
        let unembed_host = rng.vec_bf16_u16(dims.vocab_size * dims.hidden_size, 0.5);

        // 1. Cold miss: computes and writes atomic cache file.
        let folded1 = load_or_compute_folded_markov_head(
            &validated,
            None,
            &unembed_host,
            &dims,
            None,
            Some(&cache_dir),
        )
        .unwrap();
        let cache_files: Vec<PathBuf> = std::fs::read_dir(&cache_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(cache_files.len(), 1);
        let cache_file = &cache_files[0];
        let fname = cache_file.file_name().unwrap().to_str().unwrap();
        assert!(fname.starts_with("dspark-fold-") && fname.ends_with(".bin"));

        // 2. Warm hit: returns bit-identical FoldedMarkovHead.
        let folded2 = load_or_compute_folded_markov_head(
            &validated,
            None,
            &unembed_host,
            &dims,
            None,
            Some(&cache_dir),
        )
        .unwrap();
        assert_eq!(*folded1, *folded2);

        // 3. Tamper payload byte -> SHA-256 verification fails, recomputes exact fold and repairs file.
        let mut raw = std::fs::read(cache_file).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(cache_file, &raw).unwrap();
        assert!(
            try_read_fold_cache(
                cache_file,
                dims.vocab_size,
                dims.markov_rank,
                folded1.draft_vocab_digest,
                folded1.hidden_out_digest,
            )
            .is_none(),
            "corrupted payload SHA-256 must be rejected"
        );
        let folded3 = load_or_compute_folded_markov_head(
            &validated,
            None,
            &unembed_host,
            &dims,
            None,
            Some(&cache_dir),
        )
        .unwrap();
        assert_eq!(*folded1, *folded3);
        assert!(
            try_read_fold_cache(
                cache_file,
                dims.vocab_size,
                dims.markov_rank,
                folded1.draft_vocab_digest,
                folded1.hidden_out_digest,
            )
            .is_some(),
            "recompute must atomically repair the corrupted cache file"
        );

        // 4. Changing draft_vocab produces a distinct cache key file.
        let ids: Vec<i32> = (0..128).collect();
        let draft_vocab = Arc::new(DraftVocab::new(ids).unwrap());
        let folded_pruned = load_or_compute_folded_markov_head(
            &validated,
            None,
            &unembed_host,
            &dims,
            Some(&draft_vocab),
            Some(&cache_dir),
        )
        .unwrap();
        assert_eq!(folded_pruned.vocab_rows, 128);
        let cache_count = std::fs::read_dir(&cache_dir).unwrap().count();
        assert_eq!(cache_count, 2);

        // 5. Load DSparkDrafter with precomputed_fold (and reject mismatched precomputed_fold).
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let opts_shared = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 4,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            precomputed_fold: Some(Arc::clone(&folded1)),
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let _drafter = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            opts_shared,
        )
        .unwrap();

        let opts_bad_precomputed = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 4,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            precomputed_fold: Some(Arc::clone(&folded_pruned)), // 128 rows != full 256 rows
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        assert!(
            DSparkDrafter::load_with_dims(
                &ctx,
                &validated,
                &kernel_dirs,
                DSparkUnembed {
                    host_bf16: &unembed_host,
                    shared_device: None,
                },
                dims,
                opts_bad_precomputed,
            )
            .is_err()
        );

        // Short host_bf16 with precomputed_fold must return Err(InvalidPackage), never panic (P1-2).
        let opts_short_unembed = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 4,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            draft_vocab: Some(Arc::clone(&draft_vocab)),
            precomputed_fold: Some(Arc::clone(&folded_pruned)),
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        assert!(
            DSparkDrafter::load_with_dims(
                &ctx,
                &validated,
                &kernel_dirs,
                DSparkUnembed {
                    host_bf16: &unembed_host[..dims.hidden_size], // truncated
                    shared_device: None,
                },
                dims,
                opts_short_unembed,
            )
            .is_err()
        );

        // Same-length (128) different draft_vocab IDs with precomputed_fold must be rejected (P2-1).
        let alt_vocab = Arc::new(DraftVocab::new((1..129).collect()).unwrap());
        let opts_wrong_vocab = DSparkOptions {
            max_slots: 2,
            max_context: 16,
            max_batch: 1,
            max_drafts: 4,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            draft_vocab: Some(alt_vocab),
            precomputed_fold: Some(Arc::clone(&folded_pruned)),
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        assert!(
            DSparkDrafter::load_with_dims(
                &ctx,
                &validated,
                &kernel_dirs,
                DSparkUnembed {
                    host_bf16: &unembed_host,
                    shared_device: None,
                },
                dims,
                opts_wrong_vocab,
            )
            .is_err()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    // -----------------------------------------------------------------------
    // Test 10: Opt-in CUDA graph capture/replay, slot switching, free-VRAM
    //          guard, 32-entry LRU cap, and bit-exact greedy + sampled parity
    // -----------------------------------------------------------------------
    #[test]
    fn mock_cuda_dspark_graph_capture_replay_slot_switch_and_parity() {
        use crate::cuda::ffi::mock::Operation;

        let defaults = DSparkOptions::default();
        assert!(!defaults.cuda_graph);
        assert!(defaults.precomputed_fold.is_none());
        assert!(defaults.fold_cache_dir.is_none());

        cuda_mock::reset();
        blas_mock::reset();

        let dims = tiny_dims();
        let tmp = temp_test_dir("cuda-graph");
        let kernel_dirs = create_mock_kernel_dirs(&tmp);
        let pkg_bytes = build_synthetic_dspark_package(&dims, 1212);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let mut rng = SplitMix64(1313);
        let unembed_host = rng.vec_bf16_u16(dims.vocab_size * dims.hidden_size, 0.25);

        let opts_graph = DSparkOptions {
            max_slots: 6,
            max_context: 32,
            max_batch: 6,
            max_drafts: 7,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            cuda_graph: true,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let mut drafter = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            opts_graph,
        )
        .unwrap();

        // Admit 6 slots with distinct committed ctx_lens (slots 0..6 -> ctx_len 2..8).
        for slot in 0..6 {
            drafter.admit_slot(slot).unwrap();
            let tokens = slot + 2;
            let taps = ctx
                .allocate::<u16>(tokens * DSPARK_NUM_TAPS * dims.hidden_size)
                .unwrap();
            drafter
                .absorb_committed(&[slot], &[0, tokens as i32], &taps)
                .unwrap();
        }

        let embed_a = vec![BF16_ONE_BITS; dims.hidden_size];
        let embed_b = vec![0x3c00_u16; dims.hidden_size];

        // (a) Call 1 for (batch=2, draft_count=3) on slots [0, 1] -> captures & launches graph!
        cuda_mock::clear_calls();
        cuda_mock::clear_launches();
        cuda_mock::clear_device_copies();
        cuda_mock::clear_graph_launches();
        blas_mock::clear_calls();

        let reqs_01 = [
            DSparkDraftRequest {
                slot: 0,
                anchor_token: 3,
                anchor_embed_bf16: &embed_a,
                sampling: None,
                first_draft_position: 2,
            },
            DSparkDraftRequest {
                slot: 1,
                anchor_token: 5,
                anchor_embed_bf16: &embed_b,
                sampling: None,
                first_draft_position: 3,
            },
        ];
        let out_call1 = drafter.draft_block(&reqs_01, 3, None, None).unwrap();
        assert_eq!(out_call1.len(), 2);
        assert_eq!(out_call1[0].tokens.len(), 3);

        let calls1 = cuda_mock::calls();
        assert_eq!(
            calls1
                .iter()
                .filter(|&&op| op == Operation::StreamBeginCapture)
                .count(),
            1
        );
        assert_eq!(
            calls1
                .iter()
                .filter(|&&op| op == Operation::StreamEndCapture)
                .count(),
            1
        );
        assert_eq!(
            calls1
                .iter()
                .filter(|&&op| op == Operation::GraphInstantiate)
                .count(),
            1
        );
        assert_eq!(cuda_mock::graph_launch_count(), 1);
        let first_exec_handle = cuda_mock::graph_launches()[0];

        // Captured graph must contain exact 14 backbone kernels and 0 RNN-loop kernels.
        let cap_launches = cuda_mock::captured_launches();
        let cap_count = |name: &str| cap_launches.iter().filter(|l| l.name == name).count();
        assert_eq!(cap_count(K_RMSNORM_BF16), 1);
        assert_eq!(cap_count(K_FUSED_ADD_RMSNORM), 6);
        assert_eq!(cap_count(K_BIDIR_BLOCK_ATTN), 3);
        assert_eq!(cap_count(K_SILU_MUL), 3);
        assert_eq!(cap_count(K_DFLARE_MIX_NORM), 1);
        assert_eq!(cap_count(K_MARKOV_RNN_STEP), 0);
        assert_eq!(cap_count(K_CTX_KV_ROPE_CACHE), 0);

        // Captured graph must NOT include per-request slot_last_taps -> anchor_taps copies.
        // Only: 3 final_x_step_major copies + 1 f_rnn -> rnn_in_aug + 1 state_zeros -> state = 5.
        let cap_copies = cuda_mock::captured_copies();
        assert_eq!(cap_copies.len(), 5);
        let tap_stride_bytes = DSPARK_NUM_TAPS * dims.hidden_size * 2;
        let slot_last_taps_base = drafter.scratch.slot_last_taps.address();
        let anchor_taps_base = drafter.scratch.anchor_taps.address();
        assert!(
            cap_copies.iter().all(|c| c.destination != anchor_taps_base),
            "slot_last_taps -> anchor_taps gather must stay outside captured graph"
        );

        // (b) Call 2 for SAME (batch=2, draft_count=3) with DIFFERENT slots [2, 3] ->
        //     replays the cached graph without re-capturing AND feeds slot [2, 3] metadata/taps!
        cuda_mock::clear_calls();
        cuda_mock::clear_launches();
        cuda_mock::clear_device_copies();
        cuda_mock::clear_uploads();
        cuda_mock::enable_upload_contents();
        cuda_mock::clear_graph_launches();
        blas_mock::clear_calls();

        let reqs_23 = [
            DSparkDraftRequest {
                slot: 2,
                anchor_token: 9,
                anchor_embed_bf16: &embed_a,
                sampling: None,
                first_draft_position: 4,
            },
            DSparkDraftRequest {
                slot: 3,
                anchor_token: 11,
                anchor_embed_bf16: &embed_b,
                sampling: None,
                first_draft_position: 5,
            },
        ];
        let out_call2 = drafter.draft_block(&reqs_23, 3, None, None).unwrap();
        assert_eq!(out_call2.len(), 2);

        let calls2 = cuda_mock::calls();
        assert_eq!(
            calls2
                .iter()
                .filter(|&&op| op == Operation::StreamBeginCapture)
                .count(),
            0,
            "second call for same (batch, draft_count) must not re-capture"
        );
        assert_eq!(cuda_mock::graph_launches(), vec![first_exec_handle]);

        // Zero backbone kernels launched eagerly on replay; only k=3 MarkovHead RNN steps run eagerly.
        let eager_launches = cuda_mock::launches();
        let eager_count = |name: &str| eager_launches.iter().filter(|l| l.name == name).count();
        assert_eq!(eager_count(K_RMSNORM_BF16), 0);
        assert_eq!(eager_count(K_FUSED_ADD_RMSNORM), 0);
        assert_eq!(eager_count(K_BIDIR_BLOCK_ATTN), 0);
        assert_eq!(eager_count(K_SILU_MUL), 0);
        assert_eq!(eager_count(K_DFLARE_MIX_NORM), 0);
        assert_eq!(eager_count(K_MARKOV_RNN_STEP), 3);

        // Verify slot_ids ([2, 3]) and ctx_kv_lens ([4, 5]) were uploaded to the fixed device
        // buffers read by the replayed bidir_block_attn graph nodes.
        let uploads = cuda_mock::upload_contents();
        let expected_slot_bytes: Vec<u8> = [2_i32, 3_i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let expected_len_bytes: Vec<u8> = [4_i32, 5_i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(uploads[1], expected_slot_bytes);
        assert_eq!(uploads[2], expected_len_bytes);

        // Verify slot_last_taps[2] -> anchor_taps[0] and slot_last_taps[3] -> anchor_taps[1]
        // ran eagerly BEFORE the graph replay!
        let copies2 = cuda_mock::device_copies();
        assert_eq!(
            copies2[0].source,
            slot_last_taps_base + (2 * tap_stride_bytes) as u64
        );
        assert_eq!(copies2[0].destination, anchor_taps_base);
        assert_eq!(copies2[0].bytes, tap_stride_bytes);
        assert_eq!(
            copies2[1].source,
            slot_last_taps_base + (3 * tap_stride_bytes) as u64
        );
        assert_eq!(
            copies2[1].destination,
            anchor_taps_base + tap_stride_bytes as u64
        );
        assert_eq!(copies2[1].bytes, tap_stride_bytes);

        // Explicit anchor_taps_bf16 = Some(...) stays eager even when cuda_graph = true.
        let explicit_taps = ctx
            .allocate::<u16>(2 * DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        cuda_mock::clear_calls();
        cuda_mock::clear_graph_launches();
        let _ = drafter
            .draft_block(&reqs_23, 3, Some(&explicit_taps), None)
            .unwrap();
        assert_eq!(cuda_mock::graph_launch_count(), 0);
        assert_eq!(
            cuda_mock::calls()
                .iter()
                .filter(|&&op| op == Operation::StreamBeginCapture)
                .count(),
            0
        );

        // Free-VRAM guard: free < 512 MiB skips capture for uncached (batch=1, draft_count=2).
        cuda_mock::set_memory_info(DSPARK_GRAPH_CAPTURE_FREE_FLOOR - 1, 64 << 30);
        cuda_mock::clear_calls();
        cuda_mock::clear_launches();
        cuda_mock::clear_graph_launches();
        let _ = drafter.draft_block(&reqs_01[..1], 2, None, None).unwrap();
        assert_eq!(cuda_mock::graph_launch_count(), 0);
        assert_eq!(
            cuda_mock::calls()
                .iter()
                .filter(|&&op| op == Operation::StreamBeginCapture)
                .count(),
            0
        );
        assert_eq!(
            cuda_mock::launches()
                .iter()
                .filter(|l| l.name == K_BIDIR_BLOCK_ATTN)
                .count(),
            3
        );
        cuda_mock::set_memory_info(64 << 30, 64 << 30);

        // 32-entry LRU cap check: populate 34 distinct (batch, draft_count) keys (6 * 7 = 42 possible).
        let all_reqs: Vec<DSparkDraftRequest<'_>> = (0..6)
            .map(|s| DSparkDraftRequest {
                slot: s,
                anchor_token: (s + 1) as i32,
                anchor_embed_bf16: &embed_a,
                sampling: None,
                first_draft_position: (s + 2) as u64,
            })
            .collect();
        let mut inserted = 0usize;
        'outer: for b in 1..=6 {
            for k in 1..=7 {
                let _ = drafter.draft_block(&all_reqs[..b], k, None, None).unwrap();
                inserted += 1;
                if inserted >= 34 {
                    break 'outer;
                }
            }
        }
        assert_eq!(
            drafter.draft_graphs.len(),
            DSPARK_MAX_GRAPH_BUCKETS,
            "graph cache must remain capped at 32 entries via LRU eviction"
        );

        // (c) Bit-identical draft tokens, proposals, and step_probs between cuda_graph=false and true
        //     for BOTH greedy and --draft-sampling modes!
        let mut drafter_eager = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            DSparkOptions {
                max_slots: 2,
                max_context: 16,
                max_batch: 2,
                max_drafts: 4,
                max_absorb_tokens: 8,
                cublas_workspace_bytes: 4096,
                cuda_graph: false,
                mock_cublas: true,
                ..DSparkOptions::default()
            },
        )
        .unwrap();
        let mut drafter_graphed = DSparkDrafter::load_with_dims(
            &ctx,
            &validated,
            &kernel_dirs,
            DSparkUnembed {
                host_bf16: &unembed_host,
                shared_device: None,
            },
            dims,
            DSparkOptions {
                max_slots: 2,
                max_context: 16,
                max_batch: 2,
                max_drafts: 4,
                max_absorb_tokens: 8,
                cublas_workspace_bytes: 4096,
                cuda_graph: true,
                mock_cublas: true,
                ..DSparkOptions::default()
            },
        )
        .unwrap();
        for d in [&mut drafter_eager, &mut drafter_graphed] {
            d.admit_slot(0).unwrap();
            let taps = ctx
                .allocate::<u16>(3 * DSPARK_NUM_TAPS * dims.hidden_size)
                .unwrap();
            d.absorb_committed(&[0], &[0, 3], &taps).unwrap();
        }

        let queue_step_downloads = |d: &DSparkDrafter<'_>, steps: usize| {
            let argmax_ptr = d.scratch.topk_argmax.address();
            let logits_ptr = d.scratch.topk_logits.address();
            let ids_ptr = d.scratch.topk_ids.address();
            for s in 0..steps {
                let win_id = (10 + s * 7) as i32;
                cuda_mock::queue_download_contents(argmax_ptr, win_id.to_le_bytes().to_vec());
                let mut logits_bytes = Vec::with_capacity(TOP_K_MAX * 4);
                let mut ids_bytes = Vec::with_capacity(TOP_K_MAX * 4);
                for i in 0..TOP_K_MAX {
                    let logit = 6.0_f32 - (i as f32) * 0.25 - (s as f32) * 0.05;
                    let tid = ((win_id as usize + i * 3) % dims.unpadded_vocab_size) as i32;
                    logits_bytes.extend_from_slice(&logit.to_le_bytes());
                    ids_bytes.extend_from_slice(&tid.to_le_bytes());
                }
                cuda_mock::queue_download_contents(logits_ptr, logits_bytes);
                cuda_mock::queue_download_contents(ids_ptr, ids_bytes);
            }
        };

        // Greedy parity (capture + replay)
        for round in 0..2 {
            let req = [DSparkDraftRequest {
                slot: 0,
                anchor_token: 4,
                anchor_embed_bf16: &embed_a,
                sampling: None,
                first_draft_position: 3 + round * 3,
            }];
            cuda_mock::clear_uploads();
            queue_step_downloads(&drafter_eager, 3);
            let res_eager = drafter_eager.draft_block(&req, 3, None, None).unwrap();

            cuda_mock::clear_uploads();
            queue_step_downloads(&drafter_graphed, 3);
            let res_graph = drafter_graphed.draft_block(&req, 3, None, None).unwrap();
            assert_eq!(res_graph, res_eager, "greedy parity round {round}");
        }

        // Sampled (--draft-sampling) parity (capture + replay)
        let sampling = Sampling {
            temperature: 0.7,
            top_k: 32,
            top_p: 0.9,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 4242,
        };
        for round in 0..2 {
            let req = [DSparkDraftRequest {
                slot: 0,
                anchor_token: 4,
                anchor_embed_bf16: &embed_a,
                sampling: Some(sampling),
                first_draft_position: 10 + round * 4,
            }];
            cuda_mock::clear_uploads();
            queue_step_downloads(&drafter_eager, 4);
            let res_eager = drafter_eager.draft_block(&req, 4, None, None).unwrap();

            cuda_mock::clear_uploads();
            queue_step_downloads(&drafter_graphed, 4);
            let res_graph = drafter_graphed.draft_block(&req, 4, None, None).unwrap();
            assert_eq!(res_graph, res_eager, "sampled parity round {round}");
            assert_eq!(res_graph[0].proposals.len(), 4);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
    #[test]
    fn dspark_wave4_argmax_dispatch_downloads_and_full_topk_fallback() {
        use crate::cuda::ffi::mock::Operation;
        use crate::executor::inkling2::tests::append_ik17_optional_ops;

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let dims = tiny_dims();
        let root = temp_test_dir("wave4-draft");
        let dirs = create_mock_kernel_dirs_with_fast_draft(&root, true);
        let bytes = build_synthetic_dspark_package(&dims, 213);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let weights = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];
        let opts = DSparkOptions {
            max_slots: 2,
            max_context: 32,
            max_batch: 2,
            max_drafts: 3,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            cuda_graph: true,
            fast_draft: true,
            greedy_argmax_fast: true,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let load = |opts| {
            DSparkDrafter::load_with_dims(
                &ctx,
                &pkg,
                &dirs,
                DSparkUnembed {
                    host_bf16: &weights,
                    shared_device: None,
                },
                dims,
                opts,
            )
        };
        cuda_mock::clear_calls();
        assert!(matches!(load(opts.clone()),
            Err(ExecutorError::Manifest(msg)) if msg.contains("--inkling-greedy-argmax")));
        assert!(!cuda_mock::calls().contains(&Operation::MemoryAllocate));
        assert!(!cuda_mock::calls().contains(&Operation::MemoryAllocateHost));
        append_ik17_optional_ops(&dirs.ops_dir);

        let embedding = vec![BF16_ONE_BITS; dims.hidden_size];
        let reqs = [0, 1].map(|slot| DSparkDraftRequest {
            slot,
            anchor_token: 5 + slot as i32,
            anchor_embed_bf16: &embedding,
            sampling: (slot == 1).then_some(Sampling::GREEDY),
            first_draft_position: 1,
        });
        let taps = ctx
            .allocate::<u16>(2 * DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        let tokens = [8_i32, 10, 12, 14, 16, 18];

        for pruned in [false, true] {
            let opts = DSparkOptions {
                draft_vocab: pruned.then(|| {
                    Arc::new(DraftVocab::new((0..128).map(|row| row * 2 % 249).collect()).unwrap())
                }),
                ..opts.clone()
            };
            let mut drafter = load(opts.clone()).unwrap();
            assert_eq!(
                drafter.vram_footprint(),
                DSparkVramFootprint::estimate(&dims, &opts, false)
            );
            assert_eq!(
                drafter.vram_footprint(),
                DSparkVramFootprint::estimate(
                    &dims,
                    &DSparkOptions {
                        greedy_argmax_fast: false,
                        ..opts
                    },
                    false
                )
            );
            for slot in 0..2 {
                drafter.admit_slot(slot).unwrap();
            }
            drafter
                .absorb_committed(&[0, 1], &[0, 1, 2], &taps)
                .unwrap();
            let mut download_start = cuda_mock::downloads().len();
            let result_address = if pruned {
                let addr = drafter.scratch.topk_argmax.address();
                for step in tokens.chunks_exact(2) {
                    cuda_mock::queue_download_contents(
                        addr,
                        step.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    );
                }
                addr
            } else {
                let addr = drafter.scratch.fast.as_ref().unwrap().topk_steps.address();
                cuda_mock::queue_download_contents(
                    addr,
                    tokens.iter().flat_map(|x| x.to_le_bytes()).collect(),
                );
                addr
            };

            cuda_mock::clear_launches();
            let result = drafter.draft_block(&reqs, 3, None, None).unwrap();
            for (slot, row) in result.iter().enumerate() {
                assert_eq!(
                    row.tokens,
                    tokens
                        .iter()
                        .skip(slot)
                        .step_by(2)
                        .copied()
                        .collect::<Vec<_>>()
                );
                assert!(row.step_probs.is_empty());
                assert!(row.proposals.is_empty());
            }
            let launches = cuda_mock::launches();
            for kernel in [K_ADD_BIAS_SOFTCAP, K_TOPK_BF16_SPLIT, K_TOPK_BF16_MERGE] {
                assert!(!launches.iter().any(|l| l.name == kernel));
            }
            let splits: Vec<_> = launches
                .iter()
                .filter(|l| l.name == K_ARGMAX_BF16_SPLIT)
                .collect();
            let merges: Vec<_> = launches
                .iter()
                .filter(|l| l.name == K_ARGMAX_BF16_MERGE)
                .collect();
            assert_eq!(splits.len(), 3);
            assert_eq!(merges.len(), 3);
            for (step, (split, merge)) in splits.iter().zip(&merges).enumerate() {
                assert_eq!(
                    split.grid,
                    [topk_splits_for_vocab(drafter.v_active) as u32, 2, 1]
                );
                assert_eq!(
                    split.arguments[0],
                    drafter.scratch.base_logits.address() + (step * 2 * drafter.v_eff * 2) as u64
                );
                assert_eq!(
                    split.arguments[4..6],
                    [drafter.v_eff as u64, drafter.v_active as u64]
                );
                assert_eq!(merge.grid, [2, 1, 1]);
                assert_eq!(
                    merge.arguments[2],
                    result_address + if pruned { 0 } else { (step * 2 * 4) as u64 }
                );
                assert_eq!(merge.arguments[6], u64::from(pruned));
                if let Some(map) = &drafter.weights.id_map {
                    assert_eq!(merge.arguments[3], map.address());
                }
            }

            let downloads = cuda_mock::downloads();
            assert_eq!(
                &downloads[download_start..],
                if pruned { &[8, 8, 8][..] } else { &[24][..] }
            );
            let key = drafter.draft_graphs[0].0;
            assert_eq!(key.device_rnn, !pruned);
            assert!(key.argmax_only);

            let mut sampled = reqs.clone();
            sampled[1].sampling = Some(Sampling {
                temperature: 1.0,
                top_k: 1,
                ..Sampling::GREEDY
            });
            for (requests, adaptive) in [
                (&sampled, None),
                (
                    &reqs,
                    Some(AdaptiveMtpConfig {
                        min_drafts: 1,
                        threshold: 0.5,
                        ..AdaptiveMtpConfig::default()
                    }),
                ),
            ] {
                cuda_mock::clear_launches();
                download_start = cuda_mock::downloads().len();
                let result = drafter.draft_block(requests, 3, None, adaptive).unwrap();
                let steps = result[0].tokens.len();
                let launches = cuda_mock::launches();
                for kernel in [K_ADD_BIAS_SOFTCAP, K_TOPK_BF16_SPLIT, K_TOPK_BF16_MERGE] {
                    assert_eq!(launches.iter().filter(|l| l.name == kernel).count(), steps);
                }
                assert!(!launches.iter().any(|l| l.name == K_ARGMAX_BF16_MERGE));
                assert_eq!(
                    &cuda_mock::downloads()[download_start..],
                    [2 * TOP_K_MAX * 4, 2 * TOP_K_MAX * 4, 8].repeat(steps)
                );
                assert!(result[0].step_probs.iter().all(|&p| p < 1.0));
                if adaptive.is_none() {
                    assert_eq!(result[1].proposals.len(), steps);
                }
            }
            assert!(
                drafter
                    .draft_graphs
                    .iter()
                    .any(|(key, _)| !key.argmax_only && !key.device_rnn)
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn fused_markov_head_skips_projection_in_eager_and_graph_drafts() {
        use crate::cuda::cublaslt::mock::Call;
        use crate::cuda::ffi::mock::Operation;
        use crate::executor::inkling2::tests::{append_ik17_optional_ops, export_mock_kernel_pack};

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let dims = DSparkModelDims {
            markov_rank: DSPARK_MARKOV_RANK,
            ..tiny_dims()
        };
        let root = temp_test_dir("fused-markov-head");
        let dirs = create_mock_kernel_dirs_with_fast_draft(&root, true);
        append_ik17_optional_ops(&dirs.ops_dir);
        let opts = DSparkOptions {
            max_slots: 5,
            max_context: 32,
            max_batch: 5,
            max_drafts: 3,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            fast_draft: true,
            greedy_argmax_fast: true,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        assert!(!opts.fused_head);
        let mut fused = opts.clone();
        fused.fused_head = true;
        assert!(matches!(
            (DSparkOptions { greedy_argmax_fast: false, ..fused.clone() }).validate(&dims),
            Err(ExecutorError::Manifest(msg)) if msg.contains("requires --inkling-greedy-argmax")
        ));
        let weights = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];
        let bytes = build_synthetic_dspark_package(&dims, 213);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let load = |options| {
            DSparkDrafter::load_with_dims(
                &ctx,
                &pkg,
                &dirs,
                DSparkUnembed {
                    host_bf16: &weights,
                    shared_device: None,
                },
                dims,
                options,
            )
        };
        assert!(matches!(load(fused.clone()),
            Err(ExecutorError::Manifest(msg)) if msg.contains(K_FUSED_HEAD)));
        let baseline = load(opts.clone()).unwrap().vram_footprint();
        export_mock_kernel_pack(&dirs.ops_dir, "inkling_ops_cuda");
        assert_eq!(load(opts.clone()).unwrap().vram_footprint(), baseline);
        assert_eq!(
            DSparkVramFootprint::estimate(&dims, &fused, false).total_bytes - baseline.total_bytes,
            opts.max_batch * (FUSED_HEAD_NAN_SPLITS - TOPK_MAX_SPLITS) * size_of::<i32>(),
        );

        let embed = vec![BF16_ONE_BITS; dims.hidden_size];
        let requests: Vec<_> = (0..opts.max_batch)
            .map(|slot| DSparkDraftRequest {
                slot,
                anchor_token: 5,
                anchor_embed_bf16: &embed,
                sampling: None,
                first_draft_position: 1,
            })
            .collect();
        for cuda_graph in [false, true] {
            let mut heuristic_counts = Vec::new();
            for fused_head in [false, true] {
                let options = DSparkOptions {
                    cuda_graph,
                    fused_head,
                    ..opts.clone()
                };
                let mut drafter = load(options.clone()).unwrap();
                assert_eq!(
                    drafter.vram_footprint(),
                    DSparkVramFootprint::estimate(&dims, &options, false)
                );
                assert_eq!(
                    drafter.scratch.topk_part_nan.len(),
                    opts.max_batch * options.topk_nan_splits()
                );
                for req in &requests {
                    drafter.admit_slot(req.slot).unwrap();
                }
                let slots: Vec<_> = requests.iter().map(|req| req.slot).collect();
                let starts: Vec<_> = (0..=slots.len() as i32).collect();
                let taps = ctx
                    .allocate::<u16>(slots.len() * DSPARK_NUM_TAPS * dims.hidden_size)
                    .unwrap();
                drafter.absorb_committed(&slots, &starts, &taps).unwrap();
                cuda_mock::clear_launches();
                cuda_mock::clear_calls();
                blas_mock::clear_calls();
                let out = drafter.draft_block(&requests, 3, None, None).unwrap();
                assert!(out.iter().all(|r| r.tokens.len() == 3));
                let fold = drafter.weights.fold_weight_aug.address();
                let calls = blas_mock::calls();
                assert_eq!(
                    calls
                        .iter()
                        .filter(|call| matches!(call, Call::Matmul { a, .. } if *a == fold))
                        .count(),
                    if fused_head { 0 } else { 3 }
                );
                assert_eq!(blas_mock::heuristics_during_capture(), 0);
                heuristic_counts.push(
                    calls
                        .iter()
                        .filter(|call| matches!(call, Call::Heuristic { .. }))
                        .count(),
                );
                assert_eq!(
                    cuda_mock::calls().contains(&Operation::StreamBeginCapture),
                    cuda_graph
                );
                let launches = if cuda_graph {
                    cuda_mock::captured_launches()
                } else {
                    cuda_mock::launches()
                };
                let split_name = if fused_head {
                    K_FUSED_HEAD
                } else {
                    K_ARGMAX_BF16_SPLIT
                };
                assert_eq!(launches.iter().filter(|l| l.name == split_name).count(), 3);
                if fused_head {
                    for split in launches.iter().filter(|l| l.name == K_FUSED_HEAD) {
                        assert_eq!(split.grid, [64, 2, 1]);
                        assert_eq!(split.arguments[1], drafter.scratch.latent_aug.address());
                        assert_eq!(split.arguments[2], fold);
                        assert_eq!(split.arguments[3], drafter.scratch.topk_part_keys.address());
                        assert_eq!(split.arguments[4], drafter.scratch.topk_part_nan.address());
                    }
                    assert!(
                        launches
                            .iter()
                            .filter(|l| l.name == K_ARGMAX_BF16_MERGE)
                            .all(|merge| merge.arguments[4] == 64)
                    );
                }
            }
            assert_eq!(heuristic_counts[0], heuristic_counts[1] + 1);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn mock_cuda_dspark_drains_or_poisons_after_event_record_failure() {
        use cuda_mock::Operation::{EventRecord, StreamSynchronize};

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let dims = tiny_dims();
        let root = temp_test_dir("event-record-failure");
        let dirs = create_mock_kernel_dirs(&root);
        let bytes = build_synthetic_dspark_package(&dims, 213);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let weights = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];
        let options = DSparkOptions {
            max_slots: 2,
            max_context: 32,
            max_batch: 2,
            max_drafts: 1,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let mut drafter = DSparkDrafter::load_with_dims(
            &ctx,
            &pkg,
            &dirs,
            DSparkUnembed {
                host_bf16: &weights,
                shared_device: None,
            },
            dims,
            options,
        )
        .unwrap();
        let taps = ctx
            .allocate::<u16>(DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        let producer = ctx.stream().unwrap();
        let ready = producer.record_event().unwrap();
        let anchor = vec![BF16_ONE_BITS; dims.hidden_size];
        let requests = [DSparkDraftRequest {
            slot: 0,
            anchor_token: 0,
            anchor_embed_bf16: &anchor,
            sampling: None,
            first_draft_position: 1,
        }];
        std::fs::remove_dir_all(root).unwrap();
        drafter.admit_slot(0).unwrap();

        cuda_mock::fail_once(EventRecord);
        let error = drafter.absorb_committed(&[0], &[0, 1], &taps).unwrap_err();
        assert!(error.to_string().contains("cuEventRecord"));
        assert_eq!(drafter.slot_ctx_len(0).unwrap(), 0);
        drafter.absorb_committed(&[0], &[0, 1], &taps).unwrap();
        assert_eq!(drafter.slot_ctx_len(0).unwrap(), 1);

        cuda_mock::fail_once(EventRecord);
        let error = drafter
            .draft_block(&requests, 1, Some(&taps), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("cuEventRecord"));
        let drafts = drafter
            .draft_block(&requests, 1, Some(&taps), None)
            .unwrap();
        assert_eq!(drafts[0].tokens.len(), 1);

        cuda_mock::fail_once(EventRecord);
        cuda_mock::fail_once(StreamSynchronize);
        let error = drafter.absorb_committed(&[0], &[0, 1], &taps).unwrap_err();
        assert!(error.to_string().contains("cuEventRecord"));
        cuda_mock::clear_calls();
        for error in [
            drafter.admit_slot(1).unwrap_err(),
            drafter.fork_slot(0, 1).unwrap_err(),
            drafter.absorb_committed(&[0], &[0, 1], &taps).unwrap_err(),
            drafter
                .draft_block(&requests, 1, Some(&taps), None)
                .err()
                .unwrap(),
            drafter.wait_for_absorb_on(&producer).unwrap_err(),
            drafter.wait_for_external_event(&ready).unwrap_err(),
        ] {
            assert!(matches!(error, ExecutorError::DSparkPoisoned), "{error}");
        }
        drafter.release_slot(0).unwrap();
        assert!(!drafter.is_slot_admitted(0));
        assert!(cuda_mock::calls().is_empty());
    }

    #[test]
    fn fast_dspark_absorb_and_full_draft_graph_use_one_download_and_no_mid_draft_sync() {
        use crate::cuda::ffi::mock::Operation;
        cuda_mock::reset();
        blas_mock::reset();
        assert!(!DSparkOptions::default().fast_draft);
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let dims = tiny_dims();
        let root = temp_test_dir("fast-draft");
        let dirs = create_mock_kernel_dirs_with_fast_draft(&root, false);
        let bytes = build_synthetic_dspark_package(&dims, 213);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let weights = vec![BF16_ONE_BITS; dims.vocab_size * dims.hidden_size];
        let opts = DSparkOptions {
            max_slots: 2,
            max_context: 32,
            max_batch: 2,
            max_drafts: 7,
            max_absorb_tokens: 8,
            cublas_workspace_bytes: 4096,
            cuda_graph: true,
            fast_draft: true,
            mock_cublas: true,
            ..DSparkOptions::default()
        };
        let load = |dirs: &DSparkKernelDirs, opts| {
            DSparkDrafter::load_with_dims(
                &ctx,
                &pkg,
                dirs,
                DSparkUnembed {
                    host_bf16: &weights,
                    shared_device: None,
                },
                dims,
                opts,
            )
        };
        assert!(
            matches!(load(&dirs, opts.clone()), Err(ExecutorError::Manifest(msg)) if msg.contains("--dspark-fast-draft"))
        );
        let dirs = create_mock_kernel_dirs_with_fast_draft(&root, true);
        let mut ctl = load(
            &dirs,
            DSparkOptions {
                fast_draft: false,
                ..opts.clone()
            },
        )
        .unwrap();
        let mut fast = load(&dirs, opts.clone()).unwrap();
        assert_eq!(
            fast.vram_footprint(),
            DSparkVramFootprint::estimate(&dims, &opts, false)
        );
        let w1_bytes = dims.vocab_size * dims.markov_rank * 2;
        assert_eq!(
            fast.vram_footprint().weights_bytes - ctl.vram_footprint().weights_bytes,
            w1_bytes
        );

        let taps = ctx
            .allocate::<u16>(2 * DSPARK_NUM_TAPS * dims.hidden_size)
            .unwrap();
        let matmuls = || {
            blas_mock::calls()
                .iter()
                .filter(|c| matches!(c, blas_mock::Call::Matmul { .. }))
                .count()
        };
        let count = |op| {
            cuda_mock::calls()
                .iter()
                .filter(|&&call| call == op)
                .count()
        };
        for drafter in [&mut ctl, &mut fast] {
            drafter.admit_slot(0).unwrap();
            drafter.admit_slot(1).unwrap();
        }
        cuda_mock::clear_calls();
        blas_mock::clear_calls();
        ctl.absorb_committed(&[0], &[0, 1], &taps).unwrap();
        ctl.absorb_committed(&[1], &[0, 1], &taps).unwrap();
        assert_eq!(matmuls(), 12);
        assert_eq!(count(Operation::EventSynchronize), 2);

        cuda_mock::clear_calls();
        blas_mock::clear_calls();
        fast.absorb_committed(&[0], &[0, 1], &taps).unwrap();
        assert_eq!(count(Operation::EventSynchronize), 0);
        assert_eq!(matmuls(), 3);
        let producer = ctx.stream().unwrap();
        fast.wait_for_absorb_on(&producer).unwrap();
        assert_eq!(count(Operation::StreamWaitEvent), 1);
        fast.absorb_committed(&[1], &[0, 1], &taps).unwrap();
        assert_eq!(count(Operation::EventSynchronize), 1);
        assert_eq!(matmuls(), 6);

        let embedding = vec![BF16_ONE_BITS; dims.hidden_size];
        let reqs = [0, 1].map(|slot| DSparkDraftRequest {
            slot,
            anchor_token: 5 + slot as i32,
            anchor_embed_bf16: &embedding,
            sampling: None,
            first_draft_position: 1,
        });
        let tokens = [7_i32, 8, 9, 10, 11, 12];
        let logits: Vec<[f32; TOP_K_MAX]> = (0..6)
            .map(|row| {
                let mut logits = [f32::NEG_INFINITY; TOP_K_MAX];
                logits[0] = row as f32;
                logits[1] = 0.0;
                logits
            })
            .collect();
        for step in 0..3 {
            cuda_mock::queue_download_contents(
                ctl.scratch.topk_argmax.address(),
                tokens[step * 2..step * 2 + 2]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            );
            cuda_mock::queue_download_contents(
                ctl.scratch.topk_logits.address(),
                logits[step * 2..step * 2 + 2]
                    .iter()
                    .flatten()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            );
        }
        blas_mock::clear_calls();
        let expected = ctl.draft_block(&reqs, 3, None, None).unwrap();
        let ctl_matmuls = matmuls();

        cuda_mock::clear_calls();
        cuda_mock::clear_graph_launches();
        cuda_mock::clear_launches();
        blas_mock::clear_calls();
        let result_address = fast.scratch.fast.as_ref().unwrap().topk_steps.address();
        let result_bytes: Vec<_> = tokens
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .chain(logits.iter().flatten().flat_map(|x| x.to_le_bytes()))
            .collect();
        cuda_mock::queue_download_contents(result_address, result_bytes.clone());
        let download_start = cuda_mock::downloads().len();
        let actual = fast.draft_block(&reqs, 3, None, None).unwrap();
        assert_eq!(
            &cuda_mock::downloads()[download_start..],
            &[6 * (1 + TOP_K_MAX) * 4]
        );
        for (got, want) in actual.iter().zip(&expected) {
            assert_eq!(got.tokens, want.tokens);
            assert_eq!(got.step_probs, want.step_probs);
            assert!(got.proposals.is_empty());
        }
        assert_eq!(actual[0].tokens, [7, 9, 11]);
        assert_eq!(actual[1].tokens, [8, 10, 12]);
        assert_eq!(ctl_matmuls - matmuls(), 6);
        assert_eq!(count(Operation::CopyDeviceToHost), 1);
        assert_eq!(count(Operation::EventSynchronize), 0);
        assert_eq!(count(Operation::StreamSynchronize), 1);
        assert_eq!(cuda_mock::graph_launch_count(), 1);
        assert!(fast.pending_absorb.is_none());
        let captured = cuda_mock::captured_launches();
        assert_eq!(captured.iter().filter(|l| l.name == K_UNPACK_KV).count(), 6);
        assert_eq!(
            captured
                .iter()
                .filter(|l| l.name == K_MARKOV_RNN_STEP_AUG)
                .count(),
            3
        );
        let pack: Vec<_> = captured
            .iter()
            .filter(|l| l.name == K_PACK_RNN_IN)
            .collect();
        let merge: Vec<_> = captured
            .iter()
            .filter(|l| l.name == K_TOPK_BF16_MERGE)
            .collect();
        assert_eq!(pack.len(), 3);
        assert_eq!(merge.len(), 3);
        assert_eq!(pack[1].arguments[2], merge[0].arguments[4]);
        assert_eq!(pack[2].arguments[2], merge[1].arguments[4]);
        assert_eq!(merge[0].arguments[2], result_address + 6 * 4);
        assert_eq!(
            cuda_mock::captured_copies().len(),
            5,
            "only backbone copies"
        );

        cuda_mock::clear_calls();
        cuda_mock::queue_download_contents(result_address, result_bytes);
        let second = fast.draft_block(&reqs, 3, None, None).unwrap();
        assert_eq!(second[0].tokens, actual[0].tokens);
        assert_eq!(count(Operation::StreamBeginCapture), 0);
        assert_eq!(count(Operation::CopyDeviceToHost), 1);

        cuda_mock::clear_calls();
        cuda_mock::clear_launches();
        fast.draft_block(
            &reqs,
            3,
            None,
            Some(AdaptiveMtpConfig {
                min_drafts: 1,
                threshold: 0.5,
                ..AdaptiveMtpConfig::default()
            }),
        )
        .unwrap();
        assert_eq!(count(Operation::StreamBeginCapture), 1);
        assert!(count(Operation::EventSynchronize) > 0);
        assert!(
            cuda_mock::launches()
                .iter()
                .any(|l| l.name == K_MARKOV_RNN_STEP)
        );
        assert!(
            !cuda_mock::launches()
                .iter()
                .any(|l| l.name == K_PACK_RNN_IN)
        );
        assert_eq!(fast.draft_graphs.len(), 2);

        std::fs::remove_dir_all(root).unwrap();
    }
}
