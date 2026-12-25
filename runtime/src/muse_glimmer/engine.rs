//! Native single-card SM80 execution engine for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
//! (+ optional `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter
//!  and 50L ViT-G/14 Perception Encoder).
//!
//! Architecture highlights:
//! - 52L Dense Transformer (`H=6656`, `I=19968`, `Hq=32`, `Hkv=2`, `D=128`, `V=202048`)
//!   - 39 SWA-2048 layers (NEOX RoPE `theta=500000`, ring KV cache `78 MiB` total)
//!   - 13 Global NoPE layers (linear KV cache `13 KiB/tok`)
//!   - Weightless RMSNorm on embeddings & QK-norm, Gemma `+1` per-layer sandwich norms
//!     (`eps=1e-5` pre / `1e-8` post), plain final RMSNorm (`eps=1e-5`), `3.87/sqrt(128)`
//!     attention scale, sigmoid output gate, `output_multiplier=0.196116...`, `softcap=20.0`.
//! - Decode (`M=1` & DFlash-2 `M=16`): 100% lossless SM80 Marlin NVFP4 (`marlin_moe_fast`) with
//!   fused `QKVG` (`N=8704`), fused SwiGLU `GateUp` (`N=19968`), padded Marlin `lm_head` (`N=202240`),
//!   super-fused sandwich norms, and static CUDA Graphs.
//! - Prefill (`M > 64`, `chunk=2048`): 2-stream overlapped NVFP4 dequant + `cuBLASLt` BF16 TC
//!   + SM80 BF16 Tensor-Core FlashAttention-2 (`Br=32, Bc=32`).
//! - DFlash-2 (`block_size=16`, `5L`): grouped dynamic 2-tap depthwise conv (`attention_conv`,
//!   `mlp_conv`), bidirectional SWA-2048 attention over committed target taps `[1,13,25,37,49]`,
//!   shared `lm_head` Top-16 + `output_multiplier`/`softcap`, rank-256 bilinear Markov
//!   `CandidateSelector` lattice walk.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use crate::cuda::{
    Blas, CaptureMode, Context, CublasLtTuning, DeviceBuffer, GraphExec, KernelArg, LaunchConfig,
    PinnedBuffer, Stream, SyncEvent,
};
use crate::executor::marlin::MarlinNvfp4Repacker;
use crate::executor::marlin_fast::MarlinFastBackend;

use super::config::{
    DFLASH2_BLOCK_SIZE, DFLASH2_NUM_TAPS, MuseDFlash2Config, MuseGlimmerConfig, MuseLayerKind,
    ShardedSafetensors, is_puli_ternary_dir,
};
use super::kernels::MuseKernels;
use super::vision::{MuseVisionEncoder, PreprocessedMuseImage};

const DEFAULT_PREFILL_CHUNK: usize = 2048;
const DEFAULT_PREFILL_CHUNK_80G: usize = 4608;
const DFLASH_COMMIT_CAP: usize = 2048;
const BLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const BLAS_WORKSPACE_BYTES_80G: usize = 64 * 1024 * 1024;
const MAX_GQA_SPLITS: u32 = 64;
const LM_HEAD_MARLIN_N: usize = 202_240; // ceil(202048 / 256) * 256 = 790 * 256
const TOP64_K: usize = 64;
const TOP64_SPLITS: u32 = 16;
const PREFILL_GEMM_M_BUCKETS: &[u32] = &[
    128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120,
];

/// Selects the padded `M` passed to `cuBLASLt` BF16 prefill GEMMs so non-exact chunk sizes
/// (e.g. `1910`, `501`, `1915`) hit explicitly tuned `cuBLASLt` plans (`1.2–1.33×` faster than heuristic)
/// strictly within `<= 25%` row padding and `<= max_prefill_chunk`.
pub(crate) fn select_prefill_gemm_m(
    m: usize,
    max_prefill_chunk: usize,
    has_tuned_plan: impl Fn(u32) -> bool,
) -> u32 {
    let m_u32 = m as u32;
    if m <= 64 || has_tuned_plan(m_u32) {
        return m_u32;
    }
    let max_pad = ((m as u64 * 5) / 4) as u32;
    for &b in PREFILL_GEMM_M_BUCKETS {
        if b >= m_u32 && (b as usize) <= max_prefill_chunk && b <= max_pad && has_tuned_plan(b) {
            return b;
        }
    }
    m_u32
}

/// Persistent 128-thread argmax/GEMV grid (`8` CTAs/SM): `592` on 74 SMs, `976` on 122 SMs, `1008` on 126 SMs.
pub(crate) fn muse_argmax_parts(sm_count: u32) -> u32 {
    sm_count.max(1).saturating_mul(8)
}

/// Persistent 256-thread dequant/elementwise grid (`16` CTAs/SM = 2 full SM80 waves): `1184` on 74 SMs, `1952` on 122 SMs, `2016` on 126 SMs.
pub(crate) fn muse_persistent_grid_16(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(16))
        .max(1)
}

/// Persistent 128-thread GEMV grid (`8` CTAs/SM).
pub(crate) fn muse_persistent_grid_8(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(8))
        .max(1)
}

/// Dynamic Split-KV count for `mg_gqa_gated_decode_tc` (grid `[hkv, splits, ceil(M/2)]`).
/// Preserves exact CMP 170HX (`<= 80` SMs) splits (`8` at M=1, `4` at M=16) and scales
/// cleanly to full wave utilization on 108/122/126-SM A100 GPUs without fractional tail waves.
pub(crate) fn muse_gqa_decode_splits(
    sm_count: u32,
    hkv: u32,
    m: usize,
    is_local_swa: bool,
) -> u32 {
    let sms = sm_count.max(1);
    let hkv = hkv.max(1);
    if m <= 1 {
        if sms <= 80 {
            8
        } else if is_local_swa {
            // SWA-2048 has 64 BC=32 tiles; 16 splits = 4 tiles/split (32 CTAs).
            16
        } else {
            // Full-attention long context: 1 exact full wave (`hkv * splits == sms` or `sms-1`).
            (sms / hkv).clamp(8, MAX_GQA_SPLITS)
        }
    } else if sms <= 80 {
        4
    } else {
        let base = hkv.saturating_mul(m.div_ceil(2) as u32).max(1);
        if is_local_swa {
            // Keep >= 4 tiles/split for SWA-2048 while avoiding wave-2 tail (`7 * 16 = 112` on 122/126 SMs).
            (sms / base).clamp(4, 16).min(MAX_GQA_SPLITS)
        } else {
            // Full-attention M=16 verify: target 2 waves (`15 * 16 = 240` on 122/126 SMs, zero wave-3 tail).
            ((sms.saturating_mul(2)) / base).clamp(4, MAX_GQA_SPLITS)
        }
    }
}

/// Gate for zero-lock `mg_dense_nvfp4_n64_m{8,16}_sk1` (`grid = N/64`).
/// Keeps zero-lock wins on 70/74 SMs (`96/104/136` >= 74 with balanced waves) while
/// routing narrow-N shapes that underfill or tail-stall 122/126 SMs (`96/104 < 122`,
/// `136 % 126 = 10`) onto full-wave dynamic Stream-K `marlin_moe_fast`.
pub(crate) fn muse_use_dense_n64_sk1(n: u32, k: u32, sm_count: u32) -> bool {
    if !(4_096..=9_216).contains(&n)
        || k >= 16_384
        || !n.is_multiple_of(64)
        || !k.is_multiple_of(128)
    {
        return false;
    }
    let sms = sm_count.max(1);
    let tiles = n / 64;
    if tiles < sms {
        return false;
    }
    let rem = tiles % sms;
    rem == 0 || rem >= sms / 4 || tiles >= sms.saturating_mul(2)
}

#[derive(Clone, Debug)]
pub struct MuseEngineConfig {
    pub model_dir: PathBuf,
    pub vision_dir: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub kernels_dir: PathBuf,
    pub marlin_moe_dir: PathBuf,
    pub marlin_moe_fast_dir: PathBuf,
    pub cublaslt: Option<PathBuf>,
    pub cublaslt_tuning: Option<PathBuf>,
    pub save_cublaslt_tuning: Option<PathBuf>,
    pub max_prefill_chunk: Option<usize>,
    pub device: i32,
    pub max_context: usize,
    pub load_vision: bool,
    pub use_cuda_graphs: bool,
}

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<i32>,
    /// Preprocessed images matching `<|patch|>` expansions in `prompt_ids`.
    pub images: Vec<PreprocessedMuseImage>,
    /// Exact sequence positions of every `<|patch|>` token in `prompt_ids`.
    pub patch_positions: Vec<i32>,
    pub eos_ids: Vec<i32>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub use_dflash2: bool,
    pub use_cuda_graphs: bool,
}

#[derive(Clone, Debug)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub prefix_cache_hit_tokens: usize,
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub generated_tokens: usize,
    pub decode_tok_s: f64,
    pub dflash2_rounds: usize,
    pub dflash2_accepted: usize,
    pub dflash2_proposed: usize,
    pub finish_reason: String,
}

/// Exact single-sequence KV prefix cache state for multi-turn reuse across both Target
/// (`39` SWA-2048 ring + `13` Global NoPE) and DFlash-2 (`5` SWA-2048 ring) layers.
#[derive(Clone, Debug, Default)]
pub(crate) struct PrefixState {
    pub tokens: Vec<i32>,
    /// Sorted `(token_pos, image_content_hash)` for every `<|patch|>` token cached in `tokens`.
    pub image_sigs: Vec<(usize, [u8; 32])>,
    /// Exact number of prefix positions `[0..target_valid_len)` logically present in Target KV.
    pub target_valid_len: usize,
    /// Maximum position written to Target KV since last cold reset (includes speculative verify writes).
    pub target_max_written: usize,
    /// Contiguous committed interval `[dflash_valid_start..dflash_valid_end)` in DFlash-2 KV.
    pub dflash_valid_start: usize,
    pub dflash_valid_end: usize,
    /// Maximum position written to DFlash-2 KV ring since last cold reset.
    pub dflash_max_written: usize,
}

impl PrefixState {
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.image_sigs.clear();
        self.target_valid_len = 0;
        self.target_max_written = 0;
        self.dflash_valid_start = 0;
        self.dflash_valid_end = 0;
        self.dflash_max_written = 0;
    }

    /// Computes the exact safe reusable prefix length `[0..reuse_len)` that preserves bit-exact
    /// Target SWA/Global KV and DFlash-2 SWA-2048 KV semantics with zero stale-ring risk.
    pub fn compute_reuse_len(
        &self,
        prompt_ids: &[i32],
        new_image_sigs: &[(usize, [u8; 32])],
        image_ranges: &[(usize, usize)],
        max_prefill_chunk: usize,
        use_dflash: bool,
        dflash_win: usize,
    ) -> usize {
        let prompt_len = prompt_ids.len();
        if prompt_len <= 1 || self.target_valid_len == 0 {
            return 0;
        }
        let max_lcp = self
            .tokens
            .len()
            .min(self.target_valid_len)
            .min(prompt_len - 1);
        let mut lcp = 0usize;
        while lcp < max_lcp && self.tokens[lcp] == prompt_ids[lcp] {
            lcp += 1;
        }
        if lcp == 0 {
            return 0;
        }
        // Verify visual patch hashes match identically across `[0..lcp)`.
        let mut oi = 0usize;
        let mut ni = 0usize;
        while oi < self.image_sigs.len() && self.image_sigs[oi].0 < lcp {
            if ni >= new_image_sigs.len() || new_image_sigs[ni] != self.image_sigs[oi] {
                let mismatch_pos = if ni < new_image_sigs.len() {
                    self.image_sigs[oi].0.min(new_image_sigs[ni].0)
                } else {
                    self.image_sigs[oi].0
                };
                lcp = lcp.min(mismatch_pos);
                break;
            }
            oi += 1;
            ni += 1;
        }
        if ni < new_image_sigs.len() && new_image_sigs[ni].0 < lcp {
            lcp = lcp.min(new_image_sigs[ni].0);
        }

        let mut reuse = lcp;
        if reuse == 0 {
            return 0;
        }
        // DFlash-2 SWA ring (`2048 + max_prefill_chunk`) and contiguous committed interval safety:
        // When the new suffix is shorter than `dflash_win`, DFlash will read cached rows in
        // `[prompt_len - dflash_win .. reuse)`, which MUST lie inside `[dflash_valid_start .. dflash_valid_end)`.
        let need_cached_dflash = use_dflash && dflash_win > 0 && prompt_len - reuse < dflash_win;
        if need_cached_dflash {
            let needed_start = prompt_len.saturating_sub(dflash_win);
            if needed_start < self.dflash_valid_start {
                reuse = reuse.min(needed_start);
            } else {
                reuse = reuse.min(self.dflash_valid_end);
            }
            if reuse == 0 {
                return 0;
            }
        }
        // Apply image-boundary rewind AFTER all reuse clamps so reuse NEVER lands inside an image!
        for &(img_start, img_end) in image_ranges {
            if img_start < reuse && reuse < img_end {
                reuse = img_start;
                break;
            }
        }
        if reuse == 0 {
            return 0;
        }
        // Re-verify BOTH ring bounds after final rewind.
        if self.target_max_written.saturating_sub(reuse) > max_prefill_chunk {
            return 0;
        }
        if use_dflash && dflash_win > 0 && prompt_len - reuse < dflash_win {
            if reuse > self.dflash_valid_end {
                return 0;
            }
            let needed_start = prompt_len.saturating_sub(dflash_win);
            if needed_start < self.dflash_valid_start {
                return 0;
            }
            if self.dflash_max_written.saturating_sub(reuse) > max_prefill_chunk {
                return 0;
            }
        }
        reuse
    }
}

fn build_image_sigs_and_ranges(
    images: &[PreprocessedMuseImage],
    patch_positions: &[i32],
) -> (Vec<(usize, [u8; 32])>, Vec<(usize, usize)>) {
    let mut sigs = Vec::with_capacity(patch_positions.len());
    let mut ranges = Vec::with_capacity(images.len());
    let mut cursor = 0usize;
    for img in images {
        let start_idx = cursor;
        let end_idx = (cursor + img.num_tokens).min(patch_positions.len());
        if start_idx < end_idx {
            let p0 = patch_positions[start_idx] as usize;
            let p1 = patch_positions[end_idx - 1] as usize + 1;
            ranges.push((p0, p1));
            for &pp in &patch_positions[start_idx..end_idx] {
                sigs.push((pp as usize, img.content_hash));
            }
        }
        cursor = end_idx;
    }
    (sigs, ranges)
}

struct Nvfp4Matrix<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scale: DeviceBuffer<'ctx, u8>,
    global_scale: f32,
    out_dim: usize,
    in_dim: usize,
}

struct MarlinMatrix<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scales: DeviceBuffer<'ctx, u8>,
    global_scale: DeviceBuffer<'ctx, f32>,
    out_dim: usize,
    in_dim: usize,
}

struct PuliEmbed3Bit<'ctx> {
    q: DeviceBuffer<'ctx, u8>,  // [V, H*3/8]
    s: DeviceBuffer<'ctx, u16>, // [V, H/64] F16
    d: DeviceBuffer<'ctx, u16>, // [H] F16
}

struct PuliTernaryMatrix<'ctx> {
    q2: DeviceBuffer<'ctx, u32>,    // [N, K/16]
    g: DeviceBuffer<'ctx, u8>,      // [N, K/64]
    sc128: DeviceBuffer<'ctx, f32>, // [N, K/128]
    d: DeviceBuffer<'ctx, u16>,     // [K] F16
    out_dim: usize,
    in_dim: usize,
}

struct PuliQuadMatrix<'ctx> {
    q: DeviceBuffer<'ctx, u8>,  // [N, K/2]
    s: DeviceBuffer<'ctx, u16>, // [N, K/64] F16
    d: DeviceBuffer<'ctx, u16>, // [K] F16
    out_dim: usize,
    in_dim: usize,
}

enum EmbedWeights<'ctx> {
    Nvfp4(Nvfp4Matrix<'ctx>),
    Puli3Bit(PuliEmbed3Bit<'ctx>),
}

enum LmHeadWeights<'ctx> {
    Marlin(MarlinMatrix<'ctx>),
    Puli4Bit(PuliQuadMatrix<'ctx>),
}

enum TargetDecodeWeights<'ctx> {
    Marlin {
        qkvg: MarlinMatrix<'ctx>,
        o_proj: MarlinMatrix<'ctx>,
        mlp_gate_up: MarlinMatrix<'ctx>, // Fused SwiGLU interleaved
        mlp_down: MarlinMatrix<'ctx>,
    },
    Puli {
        q_proj: PuliTernaryMatrix<'ctx>,
        k_proj: PuliQuadMatrix<'ctx>,
        v_proj: PuliQuadMatrix<'ctx>,
        gate_proj: PuliTernaryMatrix<'ctx>,
        o_proj: PuliTernaryMatrix<'ctx>,
        mlp_gate: PuliTernaryMatrix<'ctx>,
        mlp_up: PuliTernaryMatrix<'ctx>,
        mlp_down: PuliTernaryMatrix<'ctx>,
    },
}

struct MarlinRouting<'ctx> {
    sorted_by_m: Vec<DeviceBuffer<'ctx, i32>>, // index m-1 for m in 1..=16
    expert_ids: DeviceBuffer<'ctx, i32>,
    num_padded_m8: DeviceBuffer<'ctx, i32>,
    num_padded_m16: DeviceBuffer<'ctx, i32>,
    topk_weights: DeviceBuffer<'ctx, f32>,
    locks: DeviceBuffer<'ctx, i32>,
    c_tmp: DeviceBuffer<'ctx, f32>,
}

enum PrefillWeight<'ctx> {
    Raw(Nvfp4Matrix<'ctx>),
    ResidentBf16(DeviceBuffer<'ctx, u16>),
}

struct TargetLayer<'ctx> {
    kind: MuseLayerKind,
    rope_theta: f32,
    kv_ring_len: usize,
    qkvg_out_dim: usize,
    input_ln: DeviceBuffer<'ctx, u16>,
    post_attn_ln: DeviceBuffer<'ctx, u16>,
    pre_ffn_ln: DeviceBuffer<'ctx, u16>,
    post_ffn_ln: DeviceBuffer<'ctx, u16>,
    qkvg_pre: PrefillWeight<'ctx>,
    o_proj_pre: PrefillWeight<'ctx>,
    mlp_gate_pre: PrefillWeight<'ctx>,
    mlp_up_pre: PrefillWeight<'ctx>,
    mlp_down_pre: PrefillWeight<'ctx>,
    decode: TargetDecodeWeights<'ctx>,
    k_cache: DeviceBuffer<'ctx, u16>,
    v_cache: DeviceBuffer<'ctx, u16>,
}

struct DFlashConvWeights<'ctx> {
    base_kernel: DeviceBuffer<'ctx, u16>,       // [2, 2, H]
    kernel_projection: DeviceBuffer<'ctx, u16>, // [1664, H]
}

struct DFlashLayer<'ctx> {
    input_ln: DeviceBuffer<'ctx, u16>,
    post_attn_ln: DeviceBuffer<'ctx, u16>,
    q_norm: DeviceBuffer<'ctx, u16>,
    k_norm: DeviceBuffer<'ctx, u16>,
    attn_conv: DFlashConvWeights<'ctx>,
    mlp_conv: DFlashConvWeights<'ctx>,
    qkv_marlin: MarlinMatrix<'ctx>,    // fused [q, k, v] [6144, 6656]
    kv_ctx_raw: Nvfp4Matrix<'ctx>,     // fused [k, v] [2048, 6656]
    kv_ctx_marlin: MarlinMatrix<'ctx>, // fused [k, v] [2048, 6656]
    o_proj: MarlinMatrix<'ctx>,
    mlp_gate_up: MarlinMatrix<'ctx>, // fused SwiGLU
    mlp_down: MarlinMatrix<'ctx>,
    k_cache: DeviceBuffer<'ctx, u16>, // [2048, 8, 128]
    v_cache: DeviceBuffer<'ctx, u16>, // [2048, 8, 128]
}

struct DFlashModel<'ctx> {
    cfg: MuseDFlash2Config,
    kv_ring_len: usize,
    fc_raw: Nvfp4Matrix<'ctx>,
    fc_marlin: MarlinMatrix<'ctx>,
    hidden_norm: DeviceBuffer<'ctx, u16>,
    layers: Vec<DFlashLayer<'ctx>>,
    final_norm: DeviceBuffer<'ctx, u16>,
    cand_hidden_proj: DeviceBuffer<'ctx, u16>, // [256, 6656]
    cand_pred_cb: DeviceBuffer<'ctx, u16>,     // [202048, 256]
    cand_succ_cb: DeviceBuffer<'ctx, u16>,     // [202048, 256]
    // Reusable scratch for draft & context commit
    tap_bufs: Vec<DeviceBuffer<'ctx, u16>>, // 5 × [MAX_PREFILL_CHUNK, H]
    concat_buf: DeviceBuffer<'ctx, u16>,    // [MAX_PREFILL_CHUNK, 5*H]
    ctx_hidden: DeviceBuffer<'ctx, u16>,    // [MAX_PREFILL_CHUNK, H]
    ctx_kv: DeviceBuffer<'ctx, u16>,        // [MAX_PREFILL_CHUNK, 2048]
    d_x: DeviceBuffer<'ctx, u16>,           // [16, H]
    d_norm: DeviceBuffer<'ctx, u16>,        // [16, H]
    d_conv_in: DeviceBuffer<'ctx, u16>,     // [16, H]
    d_conv_delta: DeviceBuffer<'ctx, u16>,  // [16, 1664]
    d_qkv: DeviceBuffer<'ctx, u16>,         // [16, 6144]
    d_q: DeviceBuffer<'ctx, u16>,           // [16, 4096]
    d_k_blk: DeviceBuffer<'ctx, u16>,       // [16, 1024]
    d_v_blk: DeviceBuffer<'ctx, u16>,       // [16, 1024]
    d_attn: DeviceBuffer<'ctx, u16>,        // [16, 4096]
    d_sub: DeviceBuffer<'ctx, u16>,         // [16, H]
    d_mlp_act: DeviceBuffer<'ctx, u16>,     // [16, 19968]
    d_cand_u: DeviceBuffer<'ctx, u16>,      // [15, 256]
    d_top_part_ids: DeviceBuffer<'ctx, i32>, // [15 * 16 * 16]
    d_top_part_vals: DeviceBuffer<'ctx, f32>, // [15 * 16 * 16]
    d_top_ids: DeviceBuffer<'ctx, i32>,     // [15, 16]
    d_top_vals: DeviceBuffer<'ctx, f32>,    // [15, 16]
    d_cand_scores: DeviceBuffer<'ctx, f32>, // [15, 16, 16]
    d_prefix_len: DeviceBuffer<'ctx, i32>,  // [1]
    d_commit_m: DeviceBuffer<'ctx, i32>,    // [1]
    d_anchor_id: DeviceBuffer<'ctx, i32>,   // [1]
    d_block_ids: DeviceBuffer<'ctx, i32>,   // [16]
    d_rand_u: DeviceBuffer<'ctx, f32>,      // [15]
    d_realized_probs: DeviceBuffer<'ctx, f32>, // [15, 16]
}

struct Scratch<'ctx> {
    blas_ws: DeviceBuffer<'ctx, u8>,
    dequant_a: DeviceBuffer<'ctx, u16>, // [19968 * 6656]
    dequant_b: DeviceBuffer<'ctx, u16>, // [19968 * 6656]
    residual: DeviceBuffer<'ctx, u16>,  // [MAX_PREFILL_CHUNK * H]
    norm_buf: DeviceBuffer<'ctx, u16>,  // [MAX_PREFILL_CHUNK * H]
    qkvg: DeviceBuffer<'ctx, u16>,      // [MAX_PREFILL_CHUNK * 8704]
    q_buf: DeviceBuffer<'ctx, u16>,     // [MAX_PREFILL_CHUNK * 4096]
    gate_buf: DeviceBuffer<'ctx, u16>,  // [MAX_PREFILL_CHUNK * 4096]
    attn_out: DeviceBuffer<'ctx, u16>,  // [MAX_PREFILL_CHUNK * 4096]
    sub_out: DeviceBuffer<'ctx, u16>,   // [MAX_PREFILL_CHUNK * H]
    mlp_gate: DeviceBuffer<'ctx, u16>,  // [MAX_PREFILL_CHUNK * 19968]
    mlp_up: DeviceBuffer<'ctx, u16>,    // [MAX_PREFILL_CHUNK * 19968]
    z_rot: DeviceBuffer<'ctx, u16>,     // [19968] Puli 512-WHT rotated M=1 activation buffer
    rope_tbl: DeviceBuffer<'ctx, f32>,  // [MAX_PREFILL_CHUNK * head_dim] (= float2[M, D/2])
    partial_o: DeviceBuffer<'ctx, f32>, // [16 * MAX_GQA_SPLITS * 32 * 128]
    partial_m: DeviceBuffer<'ctx, f32>, // [16 * MAX_GQA_SPLITS * 32]
    partial_l: DeviceBuffer<'ctx, f32>, // [16 * MAX_GQA_SPLITS * 32]
    lm_bf16: DeviceBuffer<'ctx, u16>,   // [16 * LM_HEAD_MARLIN_N]
    logits_f32: DeviceBuffer<'ctx, f32>, // [16 * V]
    top64_part_ids: DeviceBuffer<'ctx, i32>,  // [16 * TOP64_SPLITS * TOP64_K]
    top64_part_vals: DeviceBuffer<'ctx, f32>, // [16 * TOP64_SPLITS * TOP64_K]
    d_top64_ids: DeviceBuffer<'ctx, i32>,     // [16 * TOP64_K]
    d_top64_vals: DeviceBuffer<'ctx, f32>,    // [16 * TOP64_K]
    part_val: DeviceBuffer<'ctx, f32>,  // [max(sm_count * 8, 16 * 32)]
    part_idx: DeviceBuffer<'ctx, i32>,  // [max(sm_count * 8, 16 * 32)]
    d_down_acc: DeviceBuffer<'ctx, f32>, // [H] dedicated zero-initialized Stream-K Down M=1 accumulator
    d_ids: DeviceBuffer<'ctx, i32>,     // [max_prefill_chunk]
    d_vis_rel: DeviceBuffer<'ctx, i32>, // [max_prefill_chunk]
    d_pos: DeviceBuffer<'ctx, i32>,     // [1]
    d_argmax: DeviceBuffer<'ctx, i32>,  // [16]
    h_argmax: PinnedBuffer<'ctx, i32>,  // [16]
    h_block: PinnedBuffer<'ctx, i32>,   // [16]
    h_logits: PinnedBuffer<'ctx, f32>,  // [V]
    h_top64_ids: PinnedBuffer<'ctx, i32>,     // [16 * TOP64_K]
    h_top64_vals: PinnedBuffer<'ctx, f32>,    // [16 * TOP64_K]
    h_df_top_ids: PinnedBuffer<'ctx, i32>,    // [15 * 16]
    h_df_realized_probs: PinnedBuffer<'ctx, f32>, // [15 * 16]
}

pub struct MuseEngine<'ctx> {
    ctx: &'ctx Context,
    pub cfg: MuseGlimmerConfig,
    pub max_context: usize,
    pub max_prefill_chunk: usize,
    pub is_puli: bool,
    sm_count: u32,
    stream: Stream<'ctx>,
    deq_stream: Stream<'ctx>,
    ev_deq_done: SyncEvent<'ctx>,
    ev_gemm_done: SyncEvent<'ctx>,
    kernels: MuseKernels<'ctx>,
    blas: Blas<'ctx>,
    tuned_shapes: HashSet<(u32, u32, u32)>,
    marlin_fast: Option<MarlinFastBackend<'ctx>>,
    routing: MarlinRouting<'ctx>,
    embed_tokens: EmbedWeights<'ctx>,
    layers: Vec<TargetLayer<'ctx>>,
    final_norm: DeviceBuffer<'ctx, u16>,
    lm_head: LmHeadWeights<'ctx>,
    vision: Option<MuseVisionEncoder<'ctx>>,
    dflash: Option<DFlashModel<'ctx>>,
    scratch: Scratch<'ctx>,
    prefix: PrefixState,
    use_cuda_graphs: bool,
    graph_m1_greedy: Option<GraphExec<'ctx>>,
    graph_m1_top64: Option<GraphExec<'ctx>>,
    graph_m16_verify_greedy: Option<GraphExec<'ctx>>,
    graph_m16_verify_top64: Option<GraphExec<'ctx>>,
    graph_m16_draft_greedy: Option<GraphExec<'ctx>>,
    graph_dflash_commit_m8: Option<GraphExec<'ctx>>,
    graph_dflash_commit_m16: Option<GraphExec<'ctx>>,
    pub load_time_s: f64,
    pub measured_vram_gib: f64,
}

fn load_bf16<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    name: &str,
) -> Result<DeviceBuffer<'ctx, u16>, String> {
    let (_, words) = reader.read_bf16_u16(name)?;
    let buf = ctx.allocate::<u16>(words.len()).map_err(|e| format!("alloc {name}: {e}"))?;
    stream
        .copy_from_host_slice_at_async(&words, &buf, 0)
        .map_err(|e| format!("upload {name}: {e}"))?;
    Ok(buf)
}

fn read_f32_scalar(reader: &ShardedSafetensors, name: &str) -> Result<f32, String> {
    reader.read_f32_scalar(name)
}

fn load_nvfp4_raw<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    base: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Matrix<'ctx>, String> {
    let (_, w_bytes) = reader.read_u8_or_fp8(&format!("{base}.weight"))?;
    let (_, s_bytes) = reader.read_u8_or_fp8(&format!("{base}.weight_scale"))?;
    let gs = read_f32_scalar(reader, &format!("{base}.weight_scale_2"))?;
    if w_bytes.len() != out_dim * (in_dim / 2) {
        return Err(format!(
            "{base}.weight len {} != {}*{}",
            w_bytes.len(),
            out_dim,
            in_dim / 2
        ));
    }
    if s_bytes.len() != out_dim * (in_dim / 16) {
        return Err(format!(
            "{base}.weight_scale len {} != {}*{}",
            s_bytes.len(),
            out_dim,
            in_dim / 16
        ));
    }
    let weight = ctx.allocate::<u8>(w_bytes.len()).map_err(|e| e.to_string())?;
    let scale = ctx.allocate::<u8>(s_bytes.len()).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&w_bytes, &weight, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&s_bytes, &scale, 0).map_err(|e| e.to_string())?;
    Ok(Nvfp4Matrix {
        weight,
        scale,
        global_scale: gs,
        out_dim,
        in_dim,
    })
}

fn load_concat_nvfp4_raw<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    bases: &[String],
    out_dims: &[usize],
    in_dim: usize,
) -> Result<Nvfp4Matrix<'ctx>, String> {
    let total_out: usize = out_dims.iter().sum();
    let mut w_all = Vec::with_capacity(total_out * (in_dim / 2));
    let mut s_all = Vec::with_capacity(total_out * (in_dim / 16));
    let mut gs0: Option<f32> = None;
    for (base, &od) in bases.iter().zip(out_dims.iter()) {
        let (_, w) = reader.read_u8_or_fp8(&format!("{base}.weight"))?;
        let (_, s) = reader.read_u8_or_fp8(&format!("{base}.weight_scale"))?;
        let gs = read_f32_scalar(reader, &format!("{base}.weight_scale_2"))?;
        if w.len() != od * (in_dim / 2) || s.len() != od * (in_dim / 16) {
            return Err(format!("shape mismatch on concat member {base}"));
        }
        if let Some(prev) = gs0 {
            if (prev - gs).abs() > 1e-12 {
                return Err(format!(
                    "weight_scale_2 mismatch across fused group on {base}: {prev} vs {gs}"
                ));
            }
        } else {
            gs0 = Some(gs);
        }
        w_all.extend_from_slice(&w);
        s_all.extend_from_slice(&s);
    }
    let weight = ctx.allocate::<u8>(w_all.len()).map_err(|e| e.to_string())?;
    let scale = ctx.allocate::<u8>(s_all.len()).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&w_all, &weight, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&s_all, &scale, 0).map_err(|e| e.to_string())?;
    Ok(Nvfp4Matrix {
        weight,
        scale,
        global_scale: gs0.unwrap_or(1.0),
        out_dim: total_out,
        in_dim,
    })
}

fn repack_nvfp4<'ctx>(
    stream: &Stream<'ctx>,
    repacker: &MarlinNvfp4Repacker<'ctx>,
    raw: &Nvfp4Matrix<'ctx>,
) -> Result<MarlinMatrix<'ctx>, String> {
    let (weight, scales, global_scale) = repacker
        .repack_single(
            stream,
            &raw.weight,
            &raw.scale,
            raw.global_scale,
            raw.out_dim,
            raw.in_dim,
        )
        .map_err(|e| format!("marlin repack [{}, {}]: {e}", raw.out_dim, raw.in_dim))?;
    Ok(MarlinMatrix {
        weight,
        scales,
        global_scale,
        out_dim: raw.out_dim,
        in_dim: raw.in_dim,
    })
}

fn build_marlin_routing<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
) -> Result<MarlinRouting<'ctx>, String> {
    let mut sorted_by_m = Vec::with_capacity(DFLASH2_BLOCK_SIZE);
    for m in 1..=DFLASH2_BLOCK_SIZE {
        let pad = if m <= 8 { 8 } else { 16 };
        let mut host = vec![m as i32; pad];
        for (i, slot) in host.iter_mut().enumerate().take(m) {
            *slot = i as i32;
        }
        let buf = ctx.allocate::<i32>(pad).map_err(|e| e.to_string())?;
        stream
            .copy_from_host_slice_at_async(&host, &buf, 0)
            .map_err(|e| e.to_string())?;
        sorted_by_m.push(buf);
    }
    let expert_ids_host = [0i32];
    let padded_m8_host = [8i32];
    let padded_m16_host = [16i32];
    let topk_host = vec![1.0f32; 16];

    let expert_ids = ctx.allocate::<i32>(1).map_err(|e| e.to_string())?;
    let num_padded_m8 = ctx.allocate::<i32>(1).map_err(|e| e.to_string())?;
    let num_padded_m16 = ctx.allocate::<i32>(1).map_err(|e| e.to_string())?;
    let topk_weights = ctx.allocate::<f32>(16).map_err(|e| e.to_string())?;

    let locks_host = vec![0i32; 4096];
    let locks = ctx.allocate::<i32>(locks_host.len()).map_err(|e| e.to_string())?;
    let c_tmp = ctx
        .allocate::<f32>(DFLASH2_BLOCK_SIZE * LM_HEAD_MARLIN_N)
        .map_err(|e| e.to_string())?;

    stream.copy_from_host_slice_at_async(&expert_ids_host, &expert_ids, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&padded_m8_host, &num_padded_m8, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&padded_m16_host, &num_padded_m16, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&topk_host, &topk_weights, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&locks_host, &locks, 0).map_err(|e| e.to_string())?;

    Ok(MarlinRouting {
        sorted_by_m,
        expert_ids,
        num_padded_m8,
        num_padded_m16,
        topk_weights,
        locks,
        c_tmp,
    })
}

impl<'ctx> MuseEngine<'ctx> {
    pub fn load(ctx: &'ctx Context, config: MuseEngineConfig) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerConfig::from_dir(&config.model_dir)?;
        if cfg.head_dim != 128 {
            return Err(format!("unsupported head_dim {} (expected 128)", cfg.head_dim));
        }
        if cfg.num_key_value_heads == 0 || cfg.num_attention_heads != cfg.num_key_value_heads * 16 {
            return Err(format!(
                "unsupported GQA ratio Hq={} Hkv={} (expected 16:1)",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        let is_puli = is_puli_ternary_dir(&config.model_dir);
        let stream = ctx.stream().map_err(|e| e.to_string())?;
        let deq_stream = ctx.stream().map_err(|e| e.to_string())?;
        let ev_deq_done = ctx.sync_event().map_err(|e| e.to_string())?;
        let ev_gemm_done = ctx.sync_event().map_err(|e| e.to_string())?;

        let kernels = MuseKernels::load(ctx, &config.kernels_dir)?;
        let mut blas = Blas::new(ctx, config.cublaslt.as_deref()).map_err(|e| format!("cuBLASLt: {e}"))?;
        let mut tuned_shapes: HashSet<(u32, u32, u32)> = HashSet::new();
        let (_, total_vram_b) = ctx.memory_info().map_err(|e| e.to_string())?;
        let is_80g = total_vram_b >= 72usize * 1024 * 1024 * 1024;
        let blas_ws_bytes = if is_80g {
            BLAS_WORKSPACE_BYTES_80G
        } else {
            BLAS_WORKSPACE_BYTES
        };
        let max_prefill_chunk = config
            .max_prefill_chunk
            .or_else(|| std::env::var("MUSE_MAX_CHUNK").ok().and_then(|v| v.parse().ok()))
            .unwrap_or(if is_80g {
                DEFAULT_PREFILL_CHUNK_80G
            } else {
                DEFAULT_PREFILL_CHUNK
            })
            .clamp(512, 8192);
        if let Some(ref tuning_path) = config.cublaslt_tuning {
            if !tuning_path.is_file() {
                if config.save_cublaslt_tuning.as_ref() != Some(tuning_path) {
                    return Err(format!(
                        "explicit --cublaslt-tuning file not found: {}",
                        tuning_path.display()
                    ));
                }
            } else {
                let text = std::fs::read_to_string(tuning_path)
                    .map_err(|e| format!("read {}: {e}", tuning_path.display()))?;
                let tuning = CublasLtTuning::parse(&text)
                    .map_err(|e| format!("parse {}: {e}", tuning_path.display()))?;
                let rep = blas
                    .load_tuning(&tuning, blas_ws_bytes)
                    .map_err(|e| format!("load_tuning: {e}"))?;
                for e in &tuning.entries {
                    if blas.has_plan(e.m, e.n, e.k) {
                        tuned_shapes.insert((e.m, e.n, e.k));
                    }
                }
                eprintln!(
                    "[CUBLASLT] loaded {} tuned plans from {} (skipped_meta={}, skipped_check={})",
                    rep.loaded,
                    tuning_path.display(),
                    rep.skipped_metadata,
                    rep.skipped_check
                );
            }
        }
        let routing = build_marlin_routing(ctx, &stream)?;

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim; // 4096
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 256
        let v_size = cfg.vocab_size; // 202048

        let (marlin_fast, embed_tokens, final_norm, lm_head, layers, resident_bf16_all, vision, dflash) = if is_puli {
            if config.dflash2_dir.is_some() {
                return Err("DFlash-2 assistant is not supported on Puli glimmer-ternary-v1 checkpoints".to_owned());
            }
            let (embed_tokens, final_norm, lm_head, layers) = Self::load_puli_weights(
                ctx,
                &stream,
                &kernels,
                &config.model_dir,
                &cfg,
                config.max_context,
                max_prefill_chunk,
            )?;
            let vision = if config.load_vision {
                if let Some(ref vdir) = config.vision_dir {
                    let vreader = ShardedSafetensors::open(vdir)?;
                    Some(MuseVisionEncoder::load(
                        ctx,
                        &stream,
                        &kernels,
                        &vreader,
                        cfg.vision.clone(),
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            (None, embed_tokens, final_norm, lm_head, layers, true, vision, None)
        } else {
        let reader = ShardedSafetensors::open(&config.model_dir)?;
        let repacker = MarlinNvfp4Repacker::load(ctx, &stream, &config.marlin_moe_dir)
            .map_err(|e| format!("marlin_moe repacker: {e}"))?;
        let mut marlin_fast = MarlinFastBackend::load(ctx, &config.marlin_moe_fast_dir, None)
            .map_err(|e| format!("marlin_moe_fast: {e}"))?;
        marlin_fast.m8_grid4 = true;
        marlin_fast.dp_v2 = true;

        let embed_tokens = EmbedWeights::Nvfp4(load_nvfp4_raw(
            ctx,
            &stream,
            &reader,
            "model.language_model.embed_tokens",
            v_size,
            h,
        )?);
        let final_norm = load_bf16(ctx, &stream, &reader, "model.language_model.norm.weight")?;

        // Read & upload lm_head ONCE (padded to 202240 for Marlin NVFP4; saves 0.705 GiB VRAM & ~0.6s startup!).
        let lm_head_marlin = {
            let (_, mut w_pad) = reader.read_u8_or_fp8("lm_head.weight")?;
            let (_, mut s_pad) = reader.read_u8_or_fp8("lm_head.weight_scale")?;
            let gs = read_f32_scalar(&reader, "lm_head.weight_scale_2")?;
            if w_pad.len() != v_size * (h / 2) || s_pad.len() != v_size * (h / 16) {
                return Err(format!(
                    "lm_head shape mismatch: w={} s={}",
                    w_pad.len(),
                    s_pad.len()
                ));
            }
            w_pad.resize(LM_HEAD_MARLIN_N * (h / 2), 0u8);
            s_pad.resize(LM_HEAD_MARLIN_N * (h / 16), 0u8);
            let d_w = ctx.allocate::<u8>(w_pad.len()).map_err(|e| e.to_string())?;
            let d_s = ctx.allocate::<u8>(s_pad.len()).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(&w_pad, &d_w, 0).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(&s_pad, &d_s, 0).map_err(|e| e.to_string())?;
            let tmp = Nvfp4Matrix {
                weight: d_w,
                scale: d_s,
                global_scale: gs,
                out_dim: LM_HEAD_MARLIN_N,
                in_dim: h,
            };
            let repacked = repack_nvfp4(&stream, &repacker, &tmp)?;
            stream.synchronize().map_err(|e| e.to_string())?;
            repacked
        };

        // Load 52 target layers using 4 parallel `pread` reader threads feeding GPU upload + Marlin repack.
        struct RawTargetLayerHost {
            idx: usize,
            qkvg_w: Vec<u8>,
            qkvg_s: Vec<u8>,
            qkvg_gs: f32,
            o_w: Vec<u8>,
            o_s: Vec<u8>,
            o_gs: f32,
            gate_w: Vec<u8>,
            gate_s: Vec<u8>,
            gate_gs: f32,
            up_w: Vec<u8>,
            up_s: Vec<u8>,
            up_gs: f32,
            down_w: Vec<u8>,
            down_s: Vec<u8>,
            down_gs: f32,
            input_ln: Vec<u16>,
            post_attn_ln: Vec<u16>,
            pre_ffn_ln: Vec<u16>,
            post_ffn_ln: Vec<u16>,
        }

        let read_raw_layer = |i: usize| -> Result<RawTargetLayerHost, String> {
            let p = format!("model.language_model.layers.{i}");
            let qkvg_bases = [
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
                format!("{p}.self_attn.gate_proj"),
            ];
            let qkvg_dims = [q_dim, kv_dim, kv_dim, q_dim];
            let total_qkvg: usize = qkvg_dims.iter().sum();
            let mut qkvg_w = Vec::with_capacity(total_qkvg * (h / 2));
            let mut qkvg_s = Vec::with_capacity(total_qkvg * (h / 16));
            let mut qkvg_gs: Option<f32> = None;
            for (base, &od) in qkvg_bases.iter().zip(qkvg_dims.iter()) {
                let (_, w) = reader.read_u8_or_fp8(&format!("{base}.weight"))?;
                let (_, s) = reader.read_u8_or_fp8(&format!("{base}.weight_scale"))?;
                let gs = read_f32_scalar(&reader, &format!("{base}.weight_scale_2"))?;
                if w.len() != od * (h / 2) || s.len() != od * (h / 16) {
                    return Err(format!("shape mismatch on concat member {base}"));
                }
                if let Some(prev) = qkvg_gs {
                    if (prev - gs).abs() > 1e-12 {
                        return Err(format!("weight_scale_2 mismatch on {base}: {prev} vs {gs}"));
                    }
                } else {
                    qkvg_gs = Some(gs);
                }
                qkvg_w.extend_from_slice(&w);
                qkvg_s.extend_from_slice(&s);
            }
            let (_, o_w) = reader.read_u8_or_fp8(&format!("{p}.self_attn.o_proj.weight"))?;
            let (_, o_s) = reader.read_u8_or_fp8(&format!("{p}.self_attn.o_proj.weight_scale"))?;
            let o_gs = read_f32_scalar(&reader, &format!("{p}.self_attn.o_proj.weight_scale_2"))?;
            let (_, gate_w) = reader.read_u8_or_fp8(&format!("{p}.mlp.gate_proj.weight"))?;
            let (_, gate_s) = reader.read_u8_or_fp8(&format!("{p}.mlp.gate_proj.weight_scale"))?;
            let gate_gs = read_f32_scalar(&reader, &format!("{p}.mlp.gate_proj.weight_scale_2"))?;
            let (_, up_w) = reader.read_u8_or_fp8(&format!("{p}.mlp.up_proj.weight"))?;
            let (_, up_s) = reader.read_u8_or_fp8(&format!("{p}.mlp.up_proj.weight_scale"))?;
            let up_gs = read_f32_scalar(&reader, &format!("{p}.mlp.up_proj.weight_scale_2"))?;
            let (_, down_w) = reader.read_u8_or_fp8(&format!("{p}.mlp.down_proj.weight"))?;
            let (_, down_s) = reader.read_u8_or_fp8(&format!("{p}.mlp.down_proj.weight_scale"))?;
            let down_gs = read_f32_scalar(&reader, &format!("{p}.mlp.down_proj.weight_scale_2"))?;
            let (_, input_ln) = reader.read_bf16_u16(&format!("{p}.input_layernorm.weight"))?;
            let (_, post_attn_ln) = reader.read_bf16_u16(&format!("{p}.post_attention_layernorm.weight"))?;
            let (_, pre_ffn_ln) = reader.read_bf16_u16(&format!("{p}.pre_feedforward_layernorm.weight"))?;
            let (_, post_ffn_ln) = reader.read_bf16_u16(&format!("{p}.post_feedforward_layernorm.weight"))?;
            Ok(RawTargetLayerHost {
                idx: i,
                qkvg_w,
                qkvg_s,
                qkvg_gs: qkvg_gs.unwrap_or(1.0),
                o_w,
                o_s,
                o_gs,
                gate_w,
                gate_s,
                gate_gs,
                up_w,
                up_s,
                up_gs,
                down_w,
                down_s,
                down_gs,
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
            })
        };

        let upload_nvfp4 = |w: &[u8], s: &[u8], gs: f32, out_dim: usize, in_dim: usize| -> Result<Nvfp4Matrix<'ctx>, String> {
            let weight = ctx.allocate::<u8>(w.len()).map_err(|e| e.to_string())?;
            let scale = ctx.allocate::<u8>(s.len()).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(w, &weight, 0).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(s, &scale, 0).map_err(|e| e.to_string())?;
            Ok(Nvfp4Matrix {
                weight,
                scale,
                global_scale: gs,
                out_dim,
                in_dim,
            })
        };
        let upload_bf16 = |words: &[u16]| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let buf = ctx.allocate::<u16>(words.len()).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(words, &buf, 0).map_err(|e| e.to_string())?;
            Ok(buf)
        };

        let sm_count_load = ctx.sm_count();
        let resident_bf16_gateup = match std::env::var("MUSE_RESIDENT_BF16_GATEUP").ok().as_deref() {
            Some("0") | Some("false") => false,
            Some("1") | Some("true") => true,
            _ => is_80g,
        };
        let resident_bf16_all = match std::env::var("MUSE_RESIDENT_BF16_ALL").ok().as_deref() {
            Some("0") | Some("false") => false,
            Some("1") | Some("true") => true,
            _ => is_80g && resident_bf16_gateup,
        };
        let dequant_to_bf16 = |raw: &Nvfp4Matrix<'ctx>| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let out = ctx
                .allocate::<u16>(raw.out_dim * raw.in_dim)
                .map_err(|e| e.to_string())?;
            let g8 = (raw.out_dim * raw.in_dim) / 8;
            let grid = muse_persistent_grid_16(g8.div_ceil(256), sm_count_load);
            stream
                .launch(
                    &kernels.nvfp4_dequant_bf16_2d,
                    LaunchConfig::one_dimensional(grid, 256),
                    &[
                        raw.weight.as_arg(),
                        raw.scale.as_arg(),
                        KernelArg::from(raw.global_scale),
                        out.as_arg(),
                        KernelArg::from(raw.out_dim as i32),
                        KernelArg::from(raw.in_dim as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            Ok(out)
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let num_layers = cfg.num_hidden_layers;
        let next_read = AtomicUsize::new(0);
        let read_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(4);
        let mut pending_raw_drop: Vec<Nvfp4Matrix<'ctx>> = Vec::new();
        // Strict credit-bounded pipeline: max 4 in-flight layers across readers + reorder map!
        let (credit_tx, credit_rx) = mpsc::sync_channel::<()>(4);
        for _ in 0..4 {
            let _ = credit_tx.send(());
        }
        let credit_rx = Mutex::new(credit_rx);
        std::thread::scope(|scope| -> Result<(), String> {
            let (tx, rx) = mpsc::sync_channel::<Result<RawTargetLayerHost, String>>(4);
            for _ in 0..read_threads {
                let tx_t = tx.clone();
                let next_ref = &next_read;
                let credit_ref = &credit_rx;
                let read_fn = &read_raw_layer;
                scope.spawn(move || loop {
                    if credit_ref.lock().unwrap().recv().is_err() {
                        break;
                    }
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= num_layers {
                        break;
                    }
                    let res = read_fn(i);
                    if tx_t.send(res).is_err() {
                        break;
                    }
                });
            }
            drop(tx);

            let mut ready: BTreeMap<usize, RawTargetLayerHost> = BTreeMap::new();
            for expected in 0..num_layers {
                let raw_layer = loop {
                    if let Some(rl) = ready.remove(&expected) {
                        break rl;
                    }
                    let item = rx
                        .recv()
                        .map_err(|_| format!("parallel layer loader exited before layer {expected}"))??;
                    if item.idx == expected {
                        break item;
                    }
                    ready.insert(item.idx, item);
                };
                let _ = credit_tx.send(());

                let i = raw_layer.idx;
                let kind = cfg.layer_types[i];
                let rope_theta = cfg.layer_rope_theta[i];
                let kv_ring_len = match kind {
                    MuseLayerKind::SlidingAttention => cfg.sliding_window + max_prefill_chunk,
                    MuseLayerKind::FullAttention => 0,
                };
                let kv_slots = if kv_ring_len > 0 {
                    kv_ring_len
                } else {
                    config.max_context
                };

                let qkvg_raw = upload_nvfp4(
                    &raw_layer.qkvg_w,
                    &raw_layer.qkvg_s,
                    raw_layer.qkvg_gs,
                    2 * q_dim + 2 * kv_dim,
                    h,
                )?;
                let qkvg_marlin = repack_nvfp4(&stream, &repacker, &qkvg_raw)?;
                let qkvg_pre = if resident_bf16_all {
                    let b = dequant_to_bf16(&qkvg_raw)?;
                    pending_raw_drop.push(qkvg_raw);
                    PrefillWeight::ResidentBf16(b)
                } else {
                    PrefillWeight::Raw(qkvg_raw)
                };

                let o_raw = upload_nvfp4(&raw_layer.o_w, &raw_layer.o_s, raw_layer.o_gs, h, q_dim)?;
                let o_marlin = repack_nvfp4(&stream, &repacker, &o_raw)?;
                let o_proj_pre = if resident_bf16_all {
                    let b = dequant_to_bf16(&o_raw)?;
                    pending_raw_drop.push(o_raw);
                    PrefillWeight::ResidentBf16(b)
                } else {
                    PrefillWeight::Raw(o_raw)
                };

                let gate_raw = upload_nvfp4(&raw_layer.gate_w, &raw_layer.gate_s, raw_layer.gate_gs, inter, h)?;
                let up_raw = upload_nvfp4(&raw_layer.up_w, &raw_layer.up_s, raw_layer.up_gs, inter, h)?;
                let (gu_w, gu_s, gu_gs) = repacker
                    .repack_gate_up_interleaved(
                        &stream,
                        &marlin_fast,
                        &gate_raw.weight,
                        &gate_raw.scale,
                        gate_raw.global_scale,
                        &up_raw.weight,
                        &up_raw.scale,
                        up_raw.global_scale,
                        inter,
                        h,
                    )
                    .map_err(|e| format!("marlin repack w13 L{i}: {e}"))?;
                let mlp_gate_up_marlin = MarlinMatrix {
                    weight: gu_w,
                    scales: gu_s,
                    global_scale: gu_gs,
                    out_dim: inter * 2,
                    in_dim: h,
                };

                let (mlp_gate_pre, mlp_up_pre) = if resident_bf16_all || resident_bf16_gateup {
                    let g_bf16 = dequant_to_bf16(&gate_raw)?;
                    let u_bf16 = dequant_to_bf16(&up_raw)?;
                    pending_raw_drop.push(gate_raw);
                    pending_raw_drop.push(up_raw);
                    (
                        PrefillWeight::ResidentBf16(g_bf16),
                        PrefillWeight::ResidentBf16(u_bf16),
                    )
                } else {
                    (PrefillWeight::Raw(gate_raw), PrefillWeight::Raw(up_raw))
                };

                let down_raw = upload_nvfp4(&raw_layer.down_w, &raw_layer.down_s, raw_layer.down_gs, h, inter)?;
                let down_marlin = repack_nvfp4(&stream, &repacker, &down_raw)?;
                let mlp_down_pre = if resident_bf16_all {
                    let b = dequant_to_bf16(&down_raw)?;
                    pending_raw_drop.push(down_raw);
                    PrefillWeight::ResidentBf16(b)
                } else {
                    PrefillWeight::Raw(down_raw)
                };

                if pending_raw_drop.len() >= 10 {
                    stream.synchronize().map_err(|e| e.to_string())?;
                    pending_raw_drop.clear();
                }

                let k_cache = ctx.allocate::<u16>(kv_slots * kv_dim).map_err(|e| e.to_string())?;
                let v_cache = ctx.allocate::<u16>(kv_slots * kv_dim).map_err(|e| e.to_string())?;

                layers.push(TargetLayer {
                    kind,
                    rope_theta,
                    kv_ring_len,
                    qkvg_out_dim: qkvg_marlin.out_dim,
                    input_ln: upload_bf16(&raw_layer.input_ln)?,
                    post_attn_ln: upload_bf16(&raw_layer.post_attn_ln)?,
                    pre_ffn_ln: upload_bf16(&raw_layer.pre_ffn_ln)?,
                    post_ffn_ln: upload_bf16(&raw_layer.post_ffn_ln)?,
                    qkvg_pre,
                    o_proj_pre,
                    mlp_gate_pre,
                    mlp_up_pre,
                    mlp_down_pre,
                    decode: TargetDecodeWeights::Marlin {
                        qkvg: qkvg_marlin,
                        o_proj: o_marlin,
                        mlp_gate_up: mlp_gate_up_marlin,
                        mlp_down: down_marlin,
                    },
                    k_cache,
                    v_cache,
                });
            }
            drop(credit_tx);
            Ok(())
        })?;
        if !pending_raw_drop.is_empty() {
            stream.synchronize().map_err(|e| e.to_string())?;
            pending_raw_drop.clear();
        }

        let vision = if config.load_vision {
            if let Some(ref vdir) = config.vision_dir {
                let vreader = ShardedSafetensors::open(vdir)?;
                Some(MuseVisionEncoder::load(
                    ctx,
                    &stream,
                    &kernels,
                    &vreader,
                    cfg.vision.clone(),
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                )?)
            } else {
                Some(MuseVisionEncoder::load(
                    ctx,
                    &stream,
                    &kernels,
                    &reader,
                    cfg.vision.clone(),
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                )?)
            }
        } else {
            None
        };

        let dflash = if let Some(ref d_dir) = config.dflash2_dir {
            Some(Self::load_dflash(
                ctx,
                &stream,
                &repacker,
                &marlin_fast,
                d_dir,
                max_prefill_chunk,
            )?)
        } else {
            None
        };
        (
            Some(marlin_fast),
            embed_tokens,
            final_norm,
            LmHeadWeights::Marlin(lm_head_marlin),
            layers,
            resident_bf16_all,
            vision,
            dflash,
        )
        };

        let sm_count = ctx.sm_count();
        let num_argmax_parts = muse_argmax_parts(sm_count);

        let d_down_acc = ctx.allocate::<f32>(h).map_err(|e| e.to_string())?;
        let zero_down = vec![0.0f32; h];
        stream
            .copy_from_host_slice_at_async(&zero_down, &d_down_acc, 0)
            .map_err(|e| e.to_string())?;

        let scratch = Scratch {
            blas_ws: ctx.allocate::<u8>(blas_ws_bytes).map_err(|e| e.to_string())?,
            dequant_a: ctx
                .allocate::<u16>((inter * h).max(DFLASH2_NUM_TAPS * h * h))
                .map_err(|e| e.to_string())?,
            dequant_b: ctx
                .allocate::<u16>(if resident_bf16_all { 1 } else { inter * h })
                .map_err(|e| e.to_string())?,
            residual: ctx.allocate::<u16>(max_prefill_chunk * h).map_err(|e| e.to_string())?,
            norm_buf: ctx.allocate::<u16>(max_prefill_chunk * h).map_err(|e| e.to_string())?,
            qkvg: ctx.allocate::<u16>(max_prefill_chunk * (2 * q_dim + 2 * kv_dim)).map_err(|e| e.to_string())?,
            q_buf: ctx.allocate::<u16>(max_prefill_chunk * q_dim).map_err(|e| e.to_string())?,
            gate_buf: ctx.allocate::<u16>(max_prefill_chunk * q_dim).map_err(|e| e.to_string())?,
            attn_out: ctx.allocate::<u16>(max_prefill_chunk * q_dim).map_err(|e| e.to_string())?,
            sub_out: ctx.allocate::<u16>(max_prefill_chunk * h).map_err(|e| e.to_string())?,
            mlp_gate: ctx.allocate::<u16>(max_prefill_chunk * inter).map_err(|e| e.to_string())?,
            mlp_up: ctx.allocate::<u16>(max_prefill_chunk * inter).map_err(|e| e.to_string())?,
            z_rot: ctx.allocate::<u16>(inter.max(h)).map_err(|e| e.to_string())?,
            rope_tbl: ctx.allocate::<f32>(max_prefill_chunk * cfg.head_dim).map_err(|e| e.to_string())?,
            partial_o: ctx.allocate::<f32>(DFLASH2_BLOCK_SIZE * MAX_GQA_SPLITS as usize * q_dim).map_err(|e| e.to_string())?,
            partial_m: ctx.allocate::<f32>(DFLASH2_BLOCK_SIZE * MAX_GQA_SPLITS as usize * cfg.num_attention_heads).map_err(|e| e.to_string())?,
            partial_l: ctx.allocate::<f32>(DFLASH2_BLOCK_SIZE * MAX_GQA_SPLITS as usize * cfg.num_attention_heads).map_err(|e| e.to_string())?,
            lm_bf16: ctx.allocate::<u16>(DFLASH2_BLOCK_SIZE * LM_HEAD_MARLIN_N).map_err(|e| e.to_string())?,
            logits_f32: ctx.allocate::<f32>(DFLASH2_BLOCK_SIZE * v_size).map_err(|e| e.to_string())?,
            top64_part_ids: ctx
                .allocate::<i32>(DFLASH2_BLOCK_SIZE * TOP64_SPLITS as usize * TOP64_K)
                .map_err(|e| e.to_string())?,
            top64_part_vals: ctx
                .allocate::<f32>(DFLASH2_BLOCK_SIZE * TOP64_SPLITS as usize * TOP64_K)
                .map_err(|e| e.to_string())?,
            d_top64_ids: ctx.allocate::<i32>(DFLASH2_BLOCK_SIZE * TOP64_K).map_err(|e| e.to_string())?,
            d_top64_vals: ctx.allocate::<f32>(DFLASH2_BLOCK_SIZE * TOP64_K).map_err(|e| e.to_string())?,
            part_val: ctx.allocate::<f32>((num_argmax_parts as usize).max(DFLASH2_BLOCK_SIZE * 32)).map_err(|e| e.to_string())?,
            part_idx: ctx.allocate::<i32>((num_argmax_parts as usize).max(DFLASH2_BLOCK_SIZE * 32)).map_err(|e| e.to_string())?,
            d_down_acc,
            d_ids: ctx.allocate::<i32>(max_prefill_chunk).map_err(|e| e.to_string())?,
            d_vis_rel: ctx.allocate::<i32>(max_prefill_chunk).map_err(|e| e.to_string())?,
            d_pos: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            d_argmax: ctx.allocate::<i32>(DFLASH2_BLOCK_SIZE).map_err(|e| e.to_string())?,
            h_argmax: ctx.allocate_pinned::<i32>(DFLASH2_BLOCK_SIZE).map_err(|e| e.to_string())?,
            h_block: ctx.allocate_pinned::<i32>(DFLASH2_BLOCK_SIZE).map_err(|e| e.to_string())?,
            h_logits: ctx.allocate_pinned::<f32>(v_size).map_err(|e| e.to_string())?,
            h_top64_ids: ctx
                .allocate_pinned::<i32>(DFLASH2_BLOCK_SIZE * TOP64_K)
                .map_err(|e| e.to_string())?,
            h_top64_vals: ctx
                .allocate_pinned::<f32>(DFLASH2_BLOCK_SIZE * TOP64_K)
                .map_err(|e| e.to_string())?,
            h_df_top_ids: ctx
                .allocate_pinned::<i32>((DFLASH2_BLOCK_SIZE - 1) * 16)
                .map_err(|e| e.to_string())?,
            h_df_realized_probs: ctx
                .allocate_pinned::<f32>((DFLASH2_BLOCK_SIZE - 1) * 16)
                .map_err(|e| e.to_string())?,
        };

        // Optional startup cuBLASLt autotuning across all Muse Glimmer prefill, DFlash, and ViT shapes.
        if config.save_cublaslt_tuning.is_some() || std::env::var("MUSE_AUTOTUNE_CUBLASLT").is_ok() {
            let mut shapes: Vec<(u32, u32, u32)> = Vec::new();
            let mut ms: Vec<u32> = PREFILL_GEMM_M_BUCKETS.to_vec();
            ms.push(max_prefill_chunk as u32);
            ms.sort_unstable();
            ms.dedup();
            for m in ms {
                if m <= max_prefill_chunk as u32 {
                    shapes.push((m, (2 * q_dim + 2 * kv_dim) as u32, h as u32)); // QKVG 8704x6656
                    shapes.push((m, h as u32, q_dim as u32));                    // O 6656x4096
                    shapes.push((m, inter as u32, h as u32));                    // Gate/Up 19968x6656
                    shapes.push((m, h as u32, inter as u32));                    // Down 6656x19968
                }
            }
            if dflash.is_some() {
                shapes.push((16, 1664, h as u32));
                shapes.push((15, 256, h as u32));
                shapes.push((2048, h as u32, (DFLASH2_NUM_TAPS * h) as u32));
                shapes.push((2048, 2048, h as u32));
            }
            if vision.is_some() {
                // Include exact 1160x1500 PDF patch count (8692) and merged count (2173) per Astra/Opus!
                for m in [256u32, 1024, 8692, 9072] {
                    shapes.push((m, 4608, 1536));
                    shapes.push((m, 1536, 1536));
                    shapes.push((m, 8960, 1536));
                    shapes.push((m, 1536, 8960));
                }
                shapes.push((2173, 4096, 6144));
                shapes.push((2173, 4096, 4096));
                shapes.push((2173, h as u32, 4096));
            }
            for (m, n, k) in shapes {
                if blas.has_plan(m, n, k) {
                    tuned_shapes.insert((m, n, k));
                    continue;
                }
                let x_len = (m as usize) * (k as usize);
                let w_len = (n as usize) * (k as usize);
                let y_len = (m as usize) * (n as usize);
                if x_len <= scratch.mlp_gate.len()
                    && w_len <= scratch.dequant_a.len()
                    && y_len <= scratch.mlp_up.len()
                {
                    if let Ok(rec) = blas.autotune_shape(
                        &stream,
                        &scratch.blas_ws,
                        &scratch.mlp_gate,
                        &scratch.dequant_a,
                        &scratch.mlp_up,
                        m,
                        n,
                        k,
                    ) {
                        tuned_shapes.insert((m, n, k));
                        eprintln!(
                            "[CUBLASLT] tuned [{m},{n},{k}]: heur={:.1}us best={:.1}us ({:.2}x, idx={}/{})",
                            rec.heuristic_us, rec.best_us, rec.speedup, rec.best_index, rec.tested_candidates
                        );
                    }
                }
            }
            if let Some(ref save_path) = config.save_cublaslt_tuning {
                let exported = blas.export_tuning();
                exported
                    .write_atomic(save_path)
                    .map_err(|e| format!("save {}: {e}", save_path.display()))?;
                eprintln!(
                    "[CUBLASLT] saved {} tuned plans to {}",
                    exported.entries.len(),
                    save_path.display()
                );
            }
        }

        stream.synchronize().map_err(|e| e.to_string())?;
        let (free_b, total_b) = ctx.memory_info().map_err(|e| e.to_string())?;
        let measured_vram_gib = (total_b.saturating_sub(free_b)) as f64 / (1024.0 * 1024.0 * 1024.0);
        let load_time_s = t0.elapsed().as_secs_f64();

        let eng = Self {
            ctx,
            cfg,
            max_context: config.max_context,
            max_prefill_chunk,
            is_puli,
            sm_count,
            stream,
            deq_stream,
            ev_deq_done,
            ev_gemm_done,
            kernels,
            blas,
            tuned_shapes,
            marlin_fast,
            routing,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            vision,
            dflash,
            scratch,
            prefix: PrefixState::default(),
            use_cuda_graphs: config.use_cuda_graphs,
            graph_m1_greedy: None,
            graph_m1_top64: None,
            graph_m16_verify_greedy: None,
            graph_m16_verify_top64: None,
            graph_m16_draft_greedy: None,
            graph_dflash_commit_m8: None,
            graph_dflash_commit_m16: None,
            load_time_s,
            measured_vram_gib,
        };
        if std::env::var("MUSE_BENCH_OPS").is_ok() {
            eng.run_op_profiler()?;
        }
        Ok(eng)
    }

    #[allow(clippy::type_complexity)]
    fn load_puli_weights(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        kernels: &MuseKernels<'ctx>,
        model_dir: &std::path::Path,
        cfg: &MuseGlimmerConfig,
        max_context: usize,
        max_prefill_chunk: usize,
    ) -> Result<
        (
            EmbedWeights<'ctx>,
            DeviceBuffer<'ctx, u16>,
            LmHeadWeights<'ctx>,
            Vec<TargetLayer<'ctx>>,
        ),
        String,
    > {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim; // 4096
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 256
        let v_size = cfg.vocab_size; // 202048
        let qkvg_dim = 2 * q_dim + 2 * kv_dim; // 8704

        let upload_u8 = |data: &[u8]| -> Result<DeviceBuffer<'ctx, u8>, String> {
            let buf = ctx.allocate::<u8>(data.len()).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(data, &buf, 0).map_err(|e| e.to_string())?;
            Ok(buf)
        };
        let upload_u16 = |data: &[u16]| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let buf = ctx.allocate::<u16>(data.len()).map_err(|e| e.to_string())?;
            stream.copy_from_host_slice_at_async(data, &buf, 0).map_err(|e| e.to_string())?;
            Ok(buf)
        };

        // 1. Embedding (3-bit packed, stays packed in 0.55 GB VRAM!)
        let embed_reader = ShardedSafetensors::open_file(&model_dir.join("embedding.st"))?;
        let (_, emb_q) = embed_reader.read_u8_or_fp8("model.language_model.embed_tokens.weight.q")?;
        let (_, emb_s) = embed_reader.read_f16_u16("model.language_model.embed_tokens.weight.s")?;
        let (_, emb_d) = embed_reader.read_f16_u16("model.language_model.embed_tokens.weight.d")?;
        if emb_q.len() != v_size * (h * 3 / 8) || emb_s.len() != v_size * (h / 64) || emb_d.len() != h {
            return Err(format!(
                "Puli embed_tokens shape mismatch: q={} s={} d={}",
                emb_q.len(),
                emb_s.len(),
                emb_d.len()
            ));
        }
        let embed_tokens = EmbedWeights::Puli3Bit(PuliEmbed3Bit {
            q: upload_u8(&emb_q)?,
            s: upload_u16(&emb_s)?,
            d: upload_u16(&emb_d)?,
        });

        // 2. Final norm + 4-bit lm_head (stays packed in 0.71 GB VRAM!)
        let head_reader = ShardedSafetensors::open_file(&model_dir.join("head.st"))?;
        let (_, norm_w) = head_reader.read_bf16_u16("model.language_model.norm.weight")?;
        let final_norm = upload_u16(&norm_w)?;
        let (_, lm_q) = head_reader.read_u8_or_fp8("lm_head.weight.q")?;
        let (_, lm_s) = head_reader.read_f16_u16("lm_head.weight.s")?;
        let (_, lm_d) = head_reader.read_f16_u16("lm_head.weight.d")?;
        if lm_q.len() != v_size * (h / 2) || lm_s.len() != v_size * (h / 64) || lm_d.len() != h {
            return Err(format!(
                "Puli lm_head shape mismatch: q={} s={} d={}",
                lm_q.len(),
                lm_s.len(),
                lm_d.len()
            ));
        }
        let lm_head = LmHeadWeights::Puli4Bit(PuliQuadMatrix {
            q: upload_u8(&lm_q)?,
            s: upload_u16(&lm_s)?,
            d: upload_u16(&lm_d)?,
            out_dim: v_size,
            in_dim: h,
        });

        // 3. Parallel layer reader for 52 layer-XX.st + scales.st
        let scales_reader = ShardedSafetensors::open_file(&model_dir.join("scales.st"))?;

        struct RawTernaryHost {
            q: Vec<u8>,
            s: Vec<u8>,
            g: Vec<u8>,
            r: Vec<u16>,
            d: Vec<u16>,
        }
        struct RawQuadHost {
            q: Vec<u8>,
            s: Vec<u16>,
            d: Vec<u16>,
        }
        struct RawPuliLayerHost {
            idx: usize,
            q_proj: RawTernaryHost,
            k_proj: RawQuadHost,
            v_proj: RawQuadHost,
            gate_proj: RawTernaryHost,
            o_proj: RawTernaryHost,
            mlp_gate: RawTernaryHost,
            mlp_up: RawTernaryHost,
            mlp_down: RawTernaryHost,
            input_ln: Vec<u16>,
            post_attn_ln: Vec<u16>,
            pre_ffn_ln: Vec<u16>,
            post_ffn_ln: Vec<u16>,
        }

        let read_puli_layer = |i: usize| -> Result<RawPuliLayerHost, String> {
            let lr = ShardedSafetensors::open_file(&model_dir.join(format!("layer-{i:02}.st")))?;
            let read_tern = |sub: &str| -> Result<RawTernaryHost, String> {
                let (_, q) = lr.read_u8_or_fp8(&format!("{sub}.weight.q"))?;
                let (_, g) = lr.read_u8_or_fp8(&format!("{sub}.weight.g"))?;
                let (_, r) = lr.read_f16_u16(&format!("{sub}.weight.r"))?;
                let (_, s) = scales_reader.read_u8_or_fp8(&format!("{i}.{sub}.weight.s"))?;
                let (_, d) = scales_reader.read_f16_u16(&format!("{i}.{sub}.weight.d"))?;
                Ok(RawTernaryHost { q, s, g, r, d })
            };
            let read_quad = |sub: &str| -> Result<RawQuadHost, String> {
                let (_, q) = lr.read_u8_or_fp8(&format!("{sub}.weight.q"))?;
                let (_, s) = scales_reader.read_f16_u16(&format!("{i}.{sub}.weight.s"))?;
                let (_, d) = scales_reader.read_f16_u16(&format!("{i}.{sub}.weight.d"))?;
                Ok(RawQuadHost { q, s, d })
            };
            let (_, input_ln) = scales_reader.read_bf16_u16(&format!("{i}.input_layernorm.weight"))?;
            let (_, post_attn_ln) = scales_reader.read_bf16_u16(&format!("{i}.post_attention_layernorm.weight"))?;
            let (_, pre_ffn_ln) = scales_reader.read_bf16_u16(&format!("{i}.pre_feedforward_layernorm.weight"))?;
            let (_, post_ffn_ln) = scales_reader.read_bf16_u16(&format!("{i}.post_feedforward_layernorm.weight"))?;
            Ok(RawPuliLayerHost {
                idx: i,
                q_proj: read_tern("self_attn.q_proj")?,
                k_proj: read_quad("self_attn.k_proj")?,
                v_proj: read_quad("self_attn.v_proj")?,
                gate_proj: read_tern("self_attn.gate_proj")?,
                o_proj: read_tern("self_attn.o_proj")?,
                mlp_gate: read_tern("mlp.gate_proj")?,
                mlp_up: read_tern("mlp.up_proj")?,
                mlp_down: read_tern("mlp.down_proj")?,
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
            })
        };

        let num_layers = cfg.num_hidden_layers;
        let mut layers = Vec::with_capacity(num_layers);
        let next_read = AtomicUsize::new(0);
        let read_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(4);
        let (credit_tx, credit_rx) = mpsc::sync_channel::<()>(4);
        for _ in 0..4 {
            let _ = credit_tx.send(());
        }
        let credit_rx = Mutex::new(credit_rx);

        // Keep temporary GPU upload buffers alive until synced!
        let mut tmp_u8: Vec<DeviceBuffer<'ctx, u8>> = Vec::new();
        let mut tmp_u16: Vec<DeviceBuffer<'ctx, u16>> = Vec::new();

        std::thread::scope(|scope| -> Result<(), String> {
            let (tx, rx) = mpsc::sync_channel::<Result<RawPuliLayerHost, String>>(4);
            for _ in 0..read_threads {
                let tx_t = tx.clone();
                let next_ref = &next_read;
                let credit_ref = &credit_rx;
                let read_fn = &read_puli_layer;
                scope.spawn(move || loop {
                    if credit_ref.lock().unwrap().recv().is_err() {
                        break;
                    }
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= num_layers {
                        break;
                    }
                    let res = read_fn(i);
                    if tx_t.send(res).is_err() {
                        break;
                    }
                });
            }
            drop(tx);

            let mut ready: BTreeMap<usize, RawPuliLayerHost> = BTreeMap::new();
            for expected in 0..num_layers {
                let rl = loop {
                    if let Some(item) = ready.remove(&expected) {
                        break item;
                    }
                    let item = rx
                        .recv()
                        .map_err(|_| format!("Puli parallel layer loader exited before layer {expected}"))??;
                    if item.idx == expected {
                        break item;
                    }
                    ready.insert(item.idx, item);
                };
                let _ = credit_tx.send(());

                let i = rl.idx;
                let kind = cfg.layer_types[i];
                let rope_theta = cfg.layer_rope_theta[i];
                let kv_ring_len = match kind {
                    MuseLayerKind::SlidingAttention => cfg.sliding_window + max_prefill_chunk,
                    MuseLayerKind::FullAttention => 0,
                };
                let kv_slots = if kv_ring_len > 0 { kv_ring_len } else { max_context };

                let mut repack_tern = |raw: &RawTernaryHost,
                                       m_out: usize,
                                       k_in: usize,
                                       dst_bf16: &DeviceBuffer<'ctx, u16>,
                                       dst_row_off: usize|
                 -> Result<PuliTernaryMatrix<'ctx>, String> {
                    let q_raw = upload_u8(&raw.q)?;
                    let s_raw = upload_u8(&raw.s)?;
                    let g_dev = upload_u8(&raw.g)?;
                    let r_raw = upload_u16(&raw.r)?;
                    let d_dev = upload_u16(&raw.d)?;
                    let q2 = ctx.allocate::<u32>(m_out * (k_in / 16)).map_err(|e| e.to_string())?;
                    let sc128 = ctx.allocate::<f32>(m_out * (k_in / 128)).map_err(|e| e.to_string())?;
                    let grid = (m_out * (k_in / 512)) as u32;
                    stream
                        .launch(
                            &kernels.puli_repack_ternary_and_dequant_bf16,
                            LaunchConfig::one_dimensional(grid, 256),
                            &[
                                q_raw.as_arg(),
                                s_raw.as_arg(),
                                g_dev.as_arg(),
                                r_raw.as_arg(),
                                d_dev.as_arg(),
                                q2.as_arg(),
                                sc128.as_arg(),
                                dst_bf16.as_arg(),
                                KernelArg::from(m_out as i32),
                                KernelArg::from(k_in as i32),
                                KernelArg::from(dst_row_off as i32),
                            ],
                        )
                        .map_err(|e| format!("puli repack [{m_out},{k_in}]: {e}"))?;
                    tmp_u8.push(q_raw);
                    tmp_u8.push(s_raw);
                    tmp_u16.push(r_raw);
                    Ok(PuliTernaryMatrix {
                        q2,
                        g: g_dev,
                        sc128,
                        d: d_dev,
                        out_dim: m_out,
                        in_dim: k_in,
                    })
                };

                let upload_and_dequant_quad = |raw: &RawQuadHost,
                                               m_out: usize,
                                               k_in: usize,
                                               dst_bf16: &DeviceBuffer<'ctx, u16>,
                                               dst_row_off: usize|
                 -> Result<PuliQuadMatrix<'ctx>, String> {
                    let q_dev = upload_u8(&raw.q)?;
                    let s_dev = upload_u16(&raw.s)?;
                    let d_dev = upload_u16(&raw.d)?;
                    let grid = (m_out * (k_in / 512)) as u32;
                    stream
                        .launch(
                            &kernels.puli_dequant_quad_bf16,
                            LaunchConfig::one_dimensional(grid, 256),
                            &[
                                q_dev.as_arg(),
                                s_dev.as_arg(),
                                d_dev.as_arg(),
                                dst_bf16.as_arg(),
                                KernelArg::from(m_out as i32),
                                KernelArg::from(k_in as i32),
                                KernelArg::from(dst_row_off as i32),
                            ],
                        )
                        .map_err(|e| format!("puli quad dequant [{m_out},{k_in}]: {e}"))?;
                    Ok(PuliQuadMatrix {
                        q: q_dev,
                        s: s_dev,
                        d: d_dev,
                        out_dim: m_out,
                        in_dim: k_in,
                    })
                };

                let qkvg_bf16 = ctx.allocate::<u16>(qkvg_dim * h).map_err(|e| e.to_string())?;
                let q_proj = repack_tern(&rl.q_proj, q_dim, h, &qkvg_bf16, 0)?;
                let k_proj = upload_and_dequant_quad(&rl.k_proj, kv_dim, h, &qkvg_bf16, q_dim)?;
                let v_proj = upload_and_dequant_quad(&rl.v_proj, kv_dim, h, &qkvg_bf16, q_dim + kv_dim)?;
                let gate_proj = repack_tern(&rl.gate_proj, q_dim, h, &qkvg_bf16, q_dim + 2 * kv_dim)?;

                let o_bf16 = ctx.allocate::<u16>(h * q_dim).map_err(|e| e.to_string())?;
                let o_proj = repack_tern(&rl.o_proj, h, q_dim, &o_bf16, 0)?;

                let mlp_gate_bf16 = ctx.allocate::<u16>(inter * h).map_err(|e| e.to_string())?;
                let mlp_gate = repack_tern(&rl.mlp_gate, inter, h, &mlp_gate_bf16, 0)?;

                let mlp_up_bf16 = ctx.allocate::<u16>(inter * h).map_err(|e| e.to_string())?;
                let mlp_up = repack_tern(&rl.mlp_up, inter, h, &mlp_up_bf16, 0)?;

                let mlp_down_bf16 = ctx.allocate::<u16>(h * inter).map_err(|e| e.to_string())?;
                let mlp_down = repack_tern(&rl.mlp_down, h, inter, &mlp_down_bf16, 0)?;

                if i % 4 == 3 || i + 1 == num_layers {
                    stream.synchronize().map_err(|e| e.to_string())?;
                    tmp_u8.clear();
                    tmp_u16.clear();
                }

                let k_cache = ctx.allocate::<u16>(kv_slots * kv_dim).map_err(|e| e.to_string())?;
                let v_cache = ctx.allocate::<u16>(kv_slots * kv_dim).map_err(|e| e.to_string())?;

                layers.push(TargetLayer {
                    kind,
                    rope_theta,
                    kv_ring_len,
                    qkvg_out_dim: qkvg_dim,
                    input_ln: upload_u16(&rl.input_ln)?,
                    post_attn_ln: upload_u16(&rl.post_attn_ln)?,
                    pre_ffn_ln: upload_u16(&rl.pre_ffn_ln)?,
                    post_ffn_ln: upload_u16(&rl.post_ffn_ln)?,
                    qkvg_pre: PrefillWeight::ResidentBf16(qkvg_bf16),
                    o_proj_pre: PrefillWeight::ResidentBf16(o_bf16),
                    mlp_gate_pre: PrefillWeight::ResidentBf16(mlp_gate_bf16),
                    mlp_up_pre: PrefillWeight::ResidentBf16(mlp_up_bf16),
                    mlp_down_pre: PrefillWeight::ResidentBf16(mlp_down_bf16),
                    decode: TargetDecodeWeights::Puli {
                        q_proj,
                        k_proj,
                        v_proj,
                        gate_proj,
                        o_proj,
                        mlp_gate,
                        mlp_up,
                        mlp_down,
                    },
                    k_cache,
                    v_cache,
                });
            }
            drop(credit_tx);
            Ok(())
        })?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok((embed_tokens, final_norm, lm_head, layers))
    }

    fn launch_embed_lookup(
        &self,
        ids_buf: &DeviceBuffer<'ctx, i32>,
        out_buf: &DeviceBuffer<'ctx, u16>,
        m: usize,
        apply_rms_norm: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let apply = i32::from(apply_rms_norm);
        match &self.embed_tokens {
            EmbedWeights::Nvfp4(emb) => self
                .stream
                .launch(
                    &self.kernels.nvfp4_embed_lookup,
                    LaunchConfig::one_dimensional(m as u32, 256),
                    &[
                        ids_buf.as_arg(),
                        emb.weight.as_arg(),
                        emb.scale.as_arg(),
                        KernelArg::from(emb.global_scale),
                        out_buf.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(apply),
                        KernelArg::from(self.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string()),
            EmbedWeights::Puli3Bit(emb) => self
                .stream
                .launch(
                    &self.kernels.puli_embed_lookup_bf16,
                    LaunchConfig::one_dimensional(m as u32, 256),
                    &[
                        ids_buf.as_arg(),
                        emb.q.as_arg(),
                        emb.s.as_arg(),
                        emb.d.as_arg(),
                        out_buf.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(apply),
                        KernelArg::from(self.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string()),
        }
    }

    fn launch_puli_ternary_m1(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &PuliTernaryMatrix<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        y_offset: usize,
    ) -> Result<(), String> {
        let nb = (mat.in_dim / 512) as u32;
        self.stream
            .launch(
                &self.kernels.puli_hadamard512_mul_d_bf16,
                LaunchConfig::one_dimensional(nb, 256),
                &[
                    x.as_arg(),
                    mat.d.as_arg(),
                    self.scratch.z_rot.as_arg(),
                    KernelArg::from(1i32),
                    KernelArg::from(mat.in_dim as i32),
                ],
            )
            .map_err(|e| format!("puli hadamard [{},{}]: {e}", mat.out_dim, mat.in_dim))?;
        let grid = mat.out_dim.div_ceil(4) as u32;
        self.stream
            .launch(
                &self.kernels.puli_ternary_gemv_bf16,
                LaunchConfig::one_dimensional(grid, 128),
                &[
                    self.scratch.z_rot.as_arg(),
                    mat.q2.as_arg(),
                    mat.g.as_arg(),
                    mat.sc128.as_arg(),
                    y.as_arg(),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    KernelArg::from(y_offset as i32),
                ],
            )
            .map_err(|e| format!("puli ternary gemv [{},{}]: {e}", mat.out_dim, mat.in_dim))
    }

    fn launch_puli_quad_m1(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &PuliQuadMatrix<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        y_offset: usize,
    ) -> Result<(), String> {
        let nb = (mat.in_dim / 512) as u32;
        self.stream
            .launch(
                &self.kernels.puli_hadamard512_mul_d_bf16,
                LaunchConfig::one_dimensional(nb, 256),
                &[
                    x.as_arg(),
                    mat.d.as_arg(),
                    self.scratch.z_rot.as_arg(),
                    KernelArg::from(1i32),
                    KernelArg::from(mat.in_dim as i32),
                ],
            )
            .map_err(|e| format!("puli quad hadamard [{},{}]: {e}", mat.out_dim, mat.in_dim))?;
        let (block, warps) = if mat.out_dim < 1024 { (32u32, 1usize) } else { (128u32, 4usize) };
        let grid = mat.out_dim.div_ceil(warps) as u32;
        self.stream
            .launch(
                &self.kernels.puli_quad_gemv_bf16,
                LaunchConfig::one_dimensional(grid, block),
                &[
                    self.scratch.z_rot.as_arg(),
                    mat.q.as_arg(),
                    mat.s.as_arg(),
                    y.as_arg(),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    KernelArg::from(y_offset as i32),
                ],
            )
            .map_err(|e| format!("puli quad gemv [{},{}]: {e}", mat.out_dim, mat.in_dim))
    }

    fn launch_lm_head(&self, hidden_row: &DeviceBuffer<'ctx, u16>, m: usize) -> Result<(), String> {
        match &self.lm_head {
            LmHeadWeights::Marlin(mat) => {
                self.launch_marlin(hidden_row, mat, &self.scratch.lm_bf16, m, false)
            }
            LmHeadWeights::Puli4Bit(mat) => {
                if m != 1 {
                    return Err(format!("Puli 4-bit lm_head only supports M=1, got M={m}"));
                }
                self.launch_puli_quad_m1(hidden_row, mat, &self.scratch.lm_bf16, 0)
            }
        }
    }

    fn run_op_profiler(&self) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let d = self.cfg.head_dim;
        let attn_scale = self.cfg.qk_scale_factor / (d as f32).sqrt();
        let l0 = &self.layers[0];
        let iters = 30usize;
        let time_op = |label: &str, bytes: usize, f: &mut dyn FnMut() -> Result<(), String>| -> Result<f64, String> {
            for _ in 0..5 {
                f()?;
            }
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbs = if bytes > 0 { (bytes as f64 / 1e9) / (us / 1e6) } else { 0.0 };
            eprintln!("[OP_PROF] {label:34}: {us:7.1} us  ({gbs:6.1} GB/s)  x52={:6.2} ms", us * 52.0 / 1000.0);
            Ok(us)
        };

        self.stream.copy_from_host_slice_at_async(&[512i32], &self.scratch.d_pos, 0).map_err(|e| e.to_string())?;
        if let TargetDecodeWeights::Puli {
            ref q_proj,
            ref k_proj,
            ref v_proj,
            ref gate_proj,
            ref o_proj,
            ref mlp_gate,
            ref mlp_up,
            ref mlp_down,
        } = l0.decode
        {
            eprintln!("=== PULI OP PROFILE M=1 (pos=512) ===");
            let tern_bytes = |n: usize, k: usize| n * k / 4 + n * k / 64 + n * k / 128 * 4;
            let quad_bytes = |n: usize, k: usize| n * k / 2 + n * k / 64 * 2;
            time_op("puli Q (4096x6656)", tern_bytes(4096, h), &mut || {
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, q_proj, &self.scratch.qkvg, 0)
            })?;
            time_op("puli K+V (2x256x6656)", 2 * quad_bytes(256, h), &mut || {
                self.launch_puli_quad_m1(&self.scratch.norm_buf, k_proj, &self.scratch.qkvg, 4096)?;
                self.launch_puli_quad_m1(&self.scratch.norm_buf, v_proj, &self.scratch.qkvg, 4352)
            })?;
            time_op("puli Gate (4096x6656)", tern_bytes(4096, h), &mut || {
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, gate_proj, &self.scratch.qkvg, 4608)
            })?;
            time_op("puli O (6656x4096)", tern_bytes(h, 4096), &mut || {
                self.launch_puli_ternary_m1(&self.scratch.attn_out, o_proj, &self.scratch.sub_out, 0)
            })?;
            time_op("puli Gate+Up (2x19968x6656)", 2 * tern_bytes(19968, h), &mut || {
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, mlp_gate, &self.scratch.mlp_gate, 0)?;
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, mlp_up, &self.scratch.mlp_up, 0)
            })?;
            time_op("puli Down (6656x19968)", tern_bytes(h, 19968), &mut || {
                self.launch_puli_ternary_m1(&self.scratch.mlp_gate, mlp_down, &self.scratch.sub_out, 0)
            })?;
            time_op("puli lm_head (202048x6656)", quad_bytes(self.cfg.vocab_size, h), &mut || {
                self.launch_lm_head(&self.scratch.norm_buf, 1)
            })?;
            return Ok(());
        }
        let TargetDecodeWeights::Marlin {
            qkvg: ref l0_qkvg,
            o_proj: ref l0_o,
            mlp_gate_up: ref l0_gu,
            mlp_down: ref l0_dn,
        } = l0.decode
        else {
            return Ok(());
        };
        for &m in &[1usize, 16usize] {
            eprintln!("=== OP PROFILE M={m} (pos=512) ===");
            let qkvg_b = 8704 * h * 9 / 16;
            let o_b = h * 4096 * 9 / 16;
            let gu_b = 39936 * h * 9 / 16;
            let dn_b = h * 19968 * 9 / 16;
            let lm_b = self.cfg.vocab_size * h * 9 / 16;

            time_op("marlin QKVG (8704x6656)", qkvg_b, &mut || {
                self.launch_marlin(&self.scratch.norm_buf, l0_qkvg, &self.scratch.qkvg, m, false)
            })?;
            if let PrefillWeight::Raw(ref raw) = l0.qkvg_pre {
                time_op("gemv   QKVG (8704x6656)", qkvg_b, &mut || {
                    let grid = muse_persistent_grid_8(8704usize.div_ceil(4), self.sm_count);
                    self.stream.launch(&self.kernels.nvfp4_gemv_bf16, LaunchConfig::one_dimensional(grid, 128), &[
                        self.scratch.norm_buf.as_arg(), raw.weight.as_arg(), raw.scale.as_arg(),
                        KernelArg::from(raw.global_scale), self.scratch.qkvg.as_arg(),
                        KernelArg::from(m as i32), KernelArg::from(8704i32), KernelArg::from(h as i32),
                    ]).map_err(|e| e.to_string())
                })?;
            }
            time_op("qk_norm_rope_kv_write", 0, &mut || {
                self.stream.launch(&self.kernels.qk_norm_rope_kv_write, LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0), &[
                    self.scratch.qkvg.as_arg(), self.scratch.q_buf.as_arg(), self.scratch.gate_buf.as_arg(),
                    l0.k_cache.as_arg(), l0.v_cache.as_arg(), self.scratch.d_pos.as_arg(),
                    KernelArg::from(m as i32), KernelArg::from(hq as i32), KernelArg::from(hkv as i32),
                    KernelArg::from(d as i32), KernelArg::from(1i32), KernelArg::from(500_000.0f32),
                    KernelArg::from(2048i32), KernelArg::from(1e-5f32),
                ]).map_err(|e| e.to_string())
            })?;
            time_op("gqa_decode_split + merge", 0, &mut || {
                let prof_splits = muse_gqa_decode_splits(self.sm_count, hkv as u32, m, true);
                self.stream.launch(&self.kernels.gqa_gated_decode_split, LaunchConfig::new([hkv as u32, prof_splits, m as u32], [256, 1, 1], 0), &[
                    self.scratch.q_buf.as_arg(), l0.k_cache.as_arg(), l0.v_cache.as_arg(),
                    self.scratch.partial_o.as_arg(), self.scratch.partial_m.as_arg(), self.scratch.partial_l.as_arg(),
                    self.scratch.d_pos.as_arg(), KernelArg::from(m as i32), KernelArg::from(hq as i32),
                    KernelArg::from(hkv as i32), KernelArg::from(d as i32), KernelArg::from(prof_splits as i32),
                    KernelArg::from(attn_scale), KernelArg::from(2048i32), KernelArg::from(2048i32),
                ]).map_err(|e| e.to_string())?;
                self.stream.launch(&self.kernels.gqa_gated_decode_merge, LaunchConfig::new([hq as u32, m as u32, 1], [128, 1, 1], 0), &[
                    self.scratch.partial_o.as_arg(), self.scratch.partial_m.as_arg(), self.scratch.partial_l.as_arg(),
                    self.scratch.gate_buf.as_arg(), self.scratch.attn_out.as_arg(),
                    KernelArg::from(m as i32), KernelArg::from(hq as i32), KernelArg::from(d as i32), KernelArg::from(prof_splits as i32),
                ]).map_err(|e| e.to_string())
            })?;
            time_op("marlin O (6656x4096)", o_b, &mut || {
                self.launch_marlin(&self.scratch.attn_out, l0_o, &self.scratch.sub_out, m, false)
            })?;
            if let PrefillWeight::Raw(ref raw) = l0.o_proj_pre {
                time_op("gemv   O (6656x4096)", o_b, &mut || {
                    let grid = muse_persistent_grid_8(h.div_ceil(4), self.sm_count);
                    self.stream.launch(&self.kernels.nvfp4_gemv_bf16, LaunchConfig::one_dimensional(grid, 128), &[
                        self.scratch.attn_out.as_arg(), raw.weight.as_arg(), raw.scale.as_arg(),
                        KernelArg::from(raw.global_scale), self.scratch.sub_out.as_arg(),
                        KernelArg::from(m as i32), KernelArg::from(h as i32), KernelArg::from(4096i32),
                    ]).map_err(|e| e.to_string())
                })?;
            }
            time_op("sandwich_norm", 0, &mut || {
                self.stream.launch(&self.kernels.post_norm_res_pre_norm, LaunchConfig::one_dimensional(m as u32, 256), &[
                    self.scratch.sub_out.as_arg(), l0.post_attn_ln.as_arg(), self.scratch.residual.as_arg(),
                    l0.pre_ffn_ln.as_arg(), self.scratch.norm_buf.as_arg(),
                    KernelArg::from(m as i32), KernelArg::from(h as i32), KernelArg::from(1e-8f32), KernelArg::from(1e-5f32), KernelArg::from(1i32),
                ]).map_err(|e| e.to_string())
            })?;
            time_op("marlin GateUp SwiGLU (39936x6656)", gu_b, &mut || {
                self.launch_marlin(&self.scratch.norm_buf, l0_gu, &self.scratch.mlp_gate, m, true)
            })?;
            time_op("marlin Down (6656x19968)", dn_b, &mut || {
                self.launch_marlin(&self.scratch.mlp_gate, l0_dn, &self.scratch.sub_out, m, false)
            })?;
            if let PrefillWeight::Raw(ref raw) = l0.mlp_down_pre {
                time_op("gemv   Down (6656x19968)", dn_b, &mut || {
                    let grid = muse_persistent_grid_8(h.div_ceil(4), self.sm_count);
                    self.stream.launch(&self.kernels.nvfp4_gemv_bf16, LaunchConfig::one_dimensional(grid, 128), &[
                        self.scratch.mlp_gate.as_arg(), raw.weight.as_arg(), raw.scale.as_arg(),
                        KernelArg::from(raw.global_scale), self.scratch.sub_out.as_arg(),
                        KernelArg::from(m as i32), KernelArg::from(h as i32), KernelArg::from(19968i32),
                    ]).map_err(|e| e.to_string())
                })?;
            }
            time_op("marlin lm_head (202240x6656)", lm_b, &mut || {
                self.launch_lm_head(&self.scratch.norm_buf, m)
            })?;
        }
        Ok(())
    }

    fn load_dflash(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        repacker: &MarlinNvfp4Repacker<'ctx>,
        marlin_fast: &MarlinFastBackend<'ctx>,
        dir: &std::path::Path,
        max_prefill_chunk: usize,
    ) -> Result<DFlashModel<'ctx>, String> {
        let cfg = MuseDFlash2Config::from_dir(dir)?;
        if cfg.selector_top_k != 16 {
            return Err(format!(
                "unsupported DFlash-2 selector_top_k {} (expected 16)",
                cfg.selector_top_k
            ));
        }
        if cfg.block_size != DFLASH2_BLOCK_SIZE {
            return Err(format!(
                "unsupported DFlash-2 block_size {} (expected {DFLASH2_BLOCK_SIZE})",
                cfg.block_size
            ));
        }
        let kv_ring_len = cfg.sliding_window + max_prefill_chunk;
        let reader = ShardedSafetensors::open(dir)?;
        let h = cfg.hidden_size; // 6656
        let inter = cfg.intermediate_size; // 19968
        let dq = cfg.num_attention_heads * cfg.head_dim; // 4096
        let dkv = cfg.num_key_value_heads * cfg.head_dim; // 1024

        let fc_raw = load_nvfp4_raw(ctx, stream, &reader, "fc", h, DFLASH2_NUM_TAPS * h)?;
        let fc_marlin = repack_nvfp4(stream, repacker, &fc_raw)?;
        let hidden_norm = load_bf16(ctx, stream, &reader, "hidden_norm.weight")?;
        let final_norm = load_bf16(ctx, stream, &reader, "norm.weight")?;
        let cand_hidden_proj = load_bf16(ctx, stream, &reader, "candidate_selector.hidden_projection.weight")?;
        let cand_pred_cb = load_bf16(ctx, stream, &reader, "candidate_selector.predecessor_codebook")?;
        let cand_succ_cb = load_bf16(ctx, stream, &reader, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let qkv_raw = load_concat_nvfp4_raw(
                ctx,
                stream,
                &reader,
                &[
                    format!("{p}.self_attn.q_proj"),
                    format!("{p}.self_attn.k_proj"),
                    format!("{p}.self_attn.v_proj"),
                ],
                &[dq, dkv, dkv],
                h,
            )?;
            let qkv_marlin = repack_nvfp4(stream, repacker, &qkv_raw)?;
            let kv_ctx_raw = load_concat_nvfp4_raw(
                ctx,
                stream,
                &reader,
                &[
                    format!("{p}.self_attn.k_proj"),
                    format!("{p}.self_attn.v_proj"),
                ],
                &[dkv, dkv],
                h,
            )?;
            let kv_ctx_marlin = repack_nvfp4(stream, repacker, &kv_ctx_raw)?;

            let o_raw = load_nvfp4_raw(ctx, stream, &reader, &format!("{p}.self_attn.o_proj"), h, dq)?;
            let o_proj = repack_nvfp4(stream, repacker, &o_raw)?;

            let gate_raw = load_nvfp4_raw(ctx, stream, &reader, &format!("{p}.mlp.gate_proj"), inter, h)?;
            let up_raw = load_nvfp4_raw(ctx, stream, &reader, &format!("{p}.mlp.up_proj"), inter, h)?;
            let (gu_w, gu_s, gu_gs) = repacker
                .repack_gate_up_interleaved(
                    stream,
                    marlin_fast,
                    &gate_raw.weight,
                    &gate_raw.scale,
                    gate_raw.global_scale,
                    &up_raw.weight,
                    &up_raw.scale,
                    up_raw.global_scale,
                    inter,
                    h,
                )
                .map_err(|e| format!("dflash marlin w13 L{i}: {e}"))?;
            let mlp_gate_up = MarlinMatrix {
                weight: gu_w,
                scales: gu_s,
                global_scale: gu_gs,
                out_dim: inter * 2,
                in_dim: h,
            };

            let down_raw = load_nvfp4_raw(ctx, stream, &reader, &format!("{p}.mlp.down_proj"), h, inter)?;
            let mlp_down = repack_nvfp4(stream, repacker, &down_raw)?;

            let attn_conv = DFlashConvWeights {
                base_kernel: load_bf16(ctx, stream, &reader, &format!("{p}.attention_conv.base_kernel"))?,
                kernel_projection: load_bf16(ctx, stream, &reader, &format!("{p}.attention_conv.kernel_projection.weight"))?,
            };
            let mlp_conv = DFlashConvWeights {
                base_kernel: load_bf16(ctx, stream, &reader, &format!("{p}.mlp_conv.base_kernel"))?,
                kernel_projection: load_bf16(ctx, stream, &reader, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
            };

            let k_cache = ctx.allocate::<u16>(kv_ring_len * dkv).map_err(|e| e.to_string())?;
            let v_cache = ctx.allocate::<u16>(kv_ring_len * dkv).map_err(|e| e.to_string())?;

            layers.push(DFlashLayer {
                input_ln: load_bf16(ctx, stream, &reader, &format!("{p}.input_layernorm.weight"))?,
                post_attn_ln: load_bf16(ctx, stream, &reader, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: load_bf16(ctx, stream, &reader, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16(ctx, stream, &reader, &format!("{p}.self_attn.k_norm.weight"))?,
                attn_conv,
                mlp_conv,
                qkv_marlin,
                kv_ctx_raw,
                kv_ctx_marlin,
                o_proj,
                mlp_gate_up,
                mlp_down,
                k_cache,
                v_cache,
            });
            stream.synchronize().map_err(|e| e.to_string())?;
        }

        let mut tap_bufs = Vec::with_capacity(DFLASH2_NUM_TAPS);
        for _ in 0..DFLASH2_NUM_TAPS {
            tap_bufs.push(ctx.allocate::<u16>(DFLASH_COMMIT_CAP * h).map_err(|e| e.to_string())?);
        }

        let concat_buf = ctx
            .allocate::<u16>(DFLASH_COMMIT_CAP * DFLASH2_NUM_TAPS * h)
            .map_err(|e| e.to_string())?;
        // Zero first 16 rows so padded CUDA-graph commit rows (`n_commit..M_pad`) are always finite.
        let zeros_16 = vec![0u16; DFLASH2_BLOCK_SIZE * DFLASH2_NUM_TAPS * h];
        stream
            .copy_from_host_slice_at_async(&zeros_16, &concat_buf, 0)
            .map_err(|e| e.to_string())?;

        let conv_groups = h / cfg.conv_group_size;
        let b = DFLASH2_BLOCK_SIZE;
        let l = b - 1;
        Ok(DFlashModel {
            cfg: cfg.clone(),
            kv_ring_len,
            fc_raw,
            fc_marlin,
            hidden_norm,
            layers,
            final_norm,
            cand_hidden_proj,
            cand_pred_cb,
            cand_succ_cb,
            tap_bufs,
            concat_buf,
            ctx_hidden: ctx.allocate::<u16>(DFLASH_COMMIT_CAP * h).map_err(|e| e.to_string())?,
            ctx_kv: ctx.allocate::<u16>(DFLASH_COMMIT_CAP * 2 * dkv).map_err(|e| e.to_string())?,
            d_x: ctx.allocate::<u16>(b * h).map_err(|e| e.to_string())?,
            d_norm: ctx.allocate::<u16>(b * h).map_err(|e| e.to_string())?,
            d_conv_in: ctx.allocate::<u16>(b * h).map_err(|e| e.to_string())?,
            d_conv_delta: ctx.allocate::<u16>(b * 4 * conv_groups).map_err(|e| e.to_string())?,
            d_qkv: ctx.allocate::<u16>(b * (dq + 2 * dkv)).map_err(|e| e.to_string())?,
            d_q: ctx.allocate::<u16>(b * dq).map_err(|e| e.to_string())?,
            d_k_blk: ctx.allocate::<u16>(b * dkv).map_err(|e| e.to_string())?,
            d_v_blk: ctx.allocate::<u16>(b * dkv).map_err(|e| e.to_string())?,
            d_attn: ctx.allocate::<u16>(b * dq).map_err(|e| e.to_string())?,
            d_sub: ctx.allocate::<u16>(b * h).map_err(|e| e.to_string())?,
            d_mlp_act: ctx.allocate::<u16>(b * inter).map_err(|e| e.to_string())?,
            d_cand_u: ctx.allocate::<u16>(l * cfg.selector_rank).map_err(|e| e.to_string())?,
            d_top_part_ids: ctx.allocate::<i32>(l * 16 * 16).map_err(|e| e.to_string())?,
            d_top_part_vals: ctx.allocate::<f32>(l * 16 * 16).map_err(|e| e.to_string())?,
            d_top_ids: ctx.allocate::<i32>(l * cfg.selector_top_k).map_err(|e| e.to_string())?,
            d_top_vals: ctx.allocate::<f32>(l * cfg.selector_top_k).map_err(|e| e.to_string())?,
            d_cand_scores: ctx.allocate::<f32>(l * cfg.selector_top_k * cfg.selector_top_k).map_err(|e| e.to_string())?,
            d_prefix_len: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            d_commit_m: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            d_anchor_id: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            d_block_ids: ctx.allocate::<i32>(b).map_err(|e| e.to_string())?,
            d_rand_u: ctx.allocate::<f32>(l).map_err(|e| e.to_string())?,
            d_realized_probs: ctx.allocate::<f32>(l * cfg.selector_top_k).map_err(|e| e.to_string())?,
        })
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    fn launch_marlin(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &MarlinMatrix<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        fuse_swiglu: bool,
    ) -> Result<(), String> {
        let marlin_fast = self
            .marlin_fast
            .as_ref()
            .ok_or_else(|| "MarlinFastBackend not loaded".to_owned())?;
        let sms = marlin_fast.sms();
        let n = mat.out_dim as u32;
        let k = mat.in_dim as u32;

        // Wave 1 (108/122/126-SM A100): Zero-Lock & Lock-Free 2-Stage L2 Split-K Dense NVFP4 Marlin!
        if sms > 80 && m <= 16 {
            if fuse_swiglu && n.is_multiple_of(64) && k.is_multiple_of(128) {
                let (func, name, smem) = if m == 1 {
                    (
                        &self.kernels.dense_nvfp4_n64_k128_m1_s5_sk1_swiglu,
                        "mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu",
                        24_320u32,
                    )
                } else if m <= 8 {
                    (
                        &self.kernels.dense_nvfp4_n64_k128_m8_sk1_swiglu,
                        "mg_dense_nvfp4_n64_k128_m8_sk1_swiglu",
                        19_968u32,
                    )
                } else {
                    (
                        &self.kernels.dense_nvfp4_n64_k128_m16_sk1_swiglu,
                        "mg_dense_nvfp4_n64_k128_m16_sk1_swiglu",
                        26_112u32,
                    )
                };
                let args = [
                    x.as_arg(),
                    mat.weight.as_arg(),
                    y.as_arg(),
                    self.routing.c_tmp.as_arg(),
                    mat.scales.as_arg(),
                    mat.global_scale.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    self.routing.locks.as_arg(),
                ];
                return self
                    .stream
                    .launch(func, LaunchConfig::new([n / 64, 1, 1], [128, 1, 1], smem), &args)
                    .map_err(|e| format!("dense marlin launch {name}: {e}"));
            } else if !fuse_swiglu && n >= 100_000 && n.is_multiple_of(256) && k.is_multiple_of(64) {
                let (func, name, grid, block, smem) = if m <= 8 {
                    (
                        &self.kernels.dense_nvfp4_n64_t32_m8_sk1,
                        "mg_dense_nvfp4_n64_t32_m8_sk1",
                        n / 64,
                        32u32,
                        9_984u32,
                    )
                } else {
                    (
                        &self.kernels.dense_nvfp4_n256_m16_sk1,
                        "mg_dense_nvfp4_n256_m16_sk1",
                        n / 256,
                        128u32,
                        33_808u32,
                    )
                };
                let args = [
                    x.as_arg(),
                    mat.weight.as_arg(),
                    y.as_arg(),
                    self.routing.c_tmp.as_arg(),
                    mat.scales.as_arg(),
                    mat.global_scale.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    self.routing.locks.as_arg(),
                ];
                return self
                    .stream
                    .launch(func, LaunchConfig::new([grid, 1, 1], [block, 1, 1], smem), &args)
                    .map_err(|e| format!("dense marlin launch {name}: {e}"));
            } else if !fuse_swiglu && n == 6_656 && k == 4_096 {
                // O_proj (6656x4096): zero-lock n64_sk1 beats Stream-K (14.3 / 15.2 us vs 16.9 / 24.7 us)
                let (func, name, smem) = if m <= 8 {
                    (&self.kernels.dense_nvfp4_n64_m8_sk1, "mg_dense_nvfp4_n64_m8_sk1", 19_968u32)
                } else {
                    (&self.kernels.dense_nvfp4_n64_m16_sk1, "mg_dense_nvfp4_n64_m16_sk1", 26_112u32)
                };
                let args = [
                    x.as_arg(),
                    mat.weight.as_arg(),
                    y.as_arg(),
                    self.routing.c_tmp.as_arg(),
                    mat.scales.as_arg(),
                    mat.global_scale.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    self.routing.locks.as_arg(),
                ];
                return self
                    .stream
                    .launch(func, LaunchConfig::new([n / 64, 1, 1], [128, 1, 1], smem), &args)
                    .map_err(|e| format!("dense marlin launch {name}: {e}"));
            } else if !fuse_swiglu && n <= 16_384 && n.is_multiple_of(64) && k.is_multiple_of(128) {
                // Lock-free 2-stage L2 Split-K (`QKVG`, `Down`, `DFlash QKV/fc/kv_ctx`):
                let n_tiles = n / 64;
                let (func, name, sk, block, smem) = if m <= 8 {
                    if k >= 16_384 {
                        let sk = if k >= 32_768 { 5u32 } else { 3u32 };
                        (&self.kernels.dense_nvfp4_n64_k128_m8_part, "mg_dense_nvfp4_n64_k128_m8_part", sk, 128u32, 19_968u32)
                    } else {
                        let sk = if n <= 2_048 { 12u32 } else { 6u32 };
                        (&self.kernels.dense_nvfp4_n64_t32_m8_part, "mg_dense_nvfp4_n64_t32_m8_part", sk, 32u32, 9_984u32)
                    }
                } else {
                    let sk = if n <= 2_048 {
                        6u32
                    } else if k >= 32_768 {
                        5u32
                    } else {
                        3u32
                    };
                    (&self.kernels.dense_nvfp4_n64_k128_m16_part, "mg_dense_nvfp4_n64_k128_m16_part", sk, 128u32, 26_112u32)
                };
                self.stream
                    .launch(
                        func,
                        LaunchConfig::new([n_tiles * sk, 1, 1], [block, 1, 1], smem),
                        &[
                            x.as_arg(),
                            mat.weight.as_arg(),
                            self.routing.c_tmp.as_arg(),
                            mat.scales.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(mat.out_dim as i32),
                            KernelArg::from(mat.in_dim as i32),
                            KernelArg::from(sk as i32),
                        ],
                    )
                    .map_err(|e| format!("dense splitk part launch {name}: {e}"))?;
                let total = m * mat.out_dim;
                let red_grid = (total / 4).div_ceil(256) as u32;
                return self
                    .stream
                    .launch(
                        &self.kernels.dense_reduce_splitk_bf16,
                        LaunchConfig::one_dimensional(red_grid, 256),
                        &[
                            self.routing.c_tmp.as_arg(),
                            y.as_arg(),
                            mat.global_scale.as_arg(),
                            KernelArg::from(total as i32),
                            KernelArg::from(sk as i32),
                        ],
                    )
                    .map_err(|e| format!("dense splitk reduce launch: {e}"));
            }
        }

        // Wave 2 Dense Zero-Lock NVFP4 Marlin fast path (verified <= 1 BF16 ULP parity on CMP 170HX):
        //   - lm_head (N=202240, K=6656): n256_sk1 beats marlin_moe_fast by -27.6 us (M=1) / -129.0 us (M=16)
        //   - QKVG (8704x6656), O (6656x4096), DFlash QKV (6144x6656): n64_sk1 beats by -3.1 to -6.1 us/proj
        if !fuse_swiglu && m <= 16 {
            let dense_choice: Option<(&crate::cuda::Function<'ctx>, &str, u32, u32)> =
                if n >= 100_000 && n.is_multiple_of(256) && k.is_multiple_of(64) {
                    if m <= 8 {
                        Some((&self.kernels.dense_nvfp4_n256_m8_sk1, "mg_dense_nvfp4_n256_m8_sk1", n / 256, 30_736))
                    } else {
                        Some((&self.kernels.dense_nvfp4_n256_m16_sk1, "mg_dense_nvfp4_n256_m16_sk1", n / 256, 33_808))
                    }
                } else if muse_use_dense_n64_sk1(n, k, sms) {
                    if m <= 8 {
                        Some((&self.kernels.dense_nvfp4_n64_m8_sk1, "mg_dense_nvfp4_n64_m8_sk1", n / 64, 19_968))
                    } else {
                        Some((&self.kernels.dense_nvfp4_n64_m16_sk1, "mg_dense_nvfp4_n64_m16_sk1", n / 64, 26_112))
                    }
                } else {
                    None
                };
            if let Some((func, name, grid, smem)) = dense_choice {
                let args = [
                    x.as_arg(),
                    mat.weight.as_arg(),
                    y.as_arg(),
                    self.routing.c_tmp.as_arg(),
                    mat.scales.as_arg(),
                    mat.global_scale.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                    self.routing.locks.as_arg(),
                ];
                return self
                    .stream
                    .launch(func, LaunchConfig::new([grid, 1, 1], [128, 1, 1], smem), &args)
                    .map_err(|e| format!("dense marlin launch {name}: {e}"));
            }
        }

        // Silicon-calibrated exact dense dispatch for CMP 170HX (SM80, 74 SMs):
        let exact_choice: Option<(&str, u32)> = if m <= 8 {
            if fuse_swiglu && n.is_multiple_of(256) && k.is_multiple_of(64) {
                // GateUp (N=39936, K=6656): 132.7 us (1,126 GB/s) vs dp_v2 160.8 us!
                Some(("marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu", sms * 4))
            } else if !fuse_swiglu && n >= 100_000 && n.is_multiple_of(64) && k.is_multiple_of(64) {
                // lm_head (N=202240, K=6656): ZERO_LOCK_DP t32_n64 -> 586.8 us (1,290.5 GB/s)!
                Some(("marlin_nvfp4_fast_m8_k64_n64_t32_s3", (sms * 12).min(n / 64)))
            } else if !fuse_swiglu && k >= 16_384 && n.is_multiple_of(128) && k.is_multiple_of(128) {
                // Down (N=6656, K=19968) & DFlash fc (N=6656, K=33280): 78.8 us (948 GB/s)!
                Some(("marlin_nvfp4_fast_m8_k128_n128_t256_s3", sms * 2))
            } else if !fuse_swiglu && n <= 9_216 && n.is_multiple_of(64) && k.is_multiple_of(128) {
                // QKVG (N=8704, K=6656 -> 44.0 us) & O (N=6656, K=4096 -> 28.7 us)!
                let mult = if k >= 6_144 { 3 } else { 2 };
                Some(("marlin_nvfp4_fast_m8_k128_n64_t128_s3", sms * mult))
            } else {
                None
            }
        } else if m <= 16 {
            if fuse_swiglu && n.is_multiple_of(256) && k.is_multiple_of(64) {
                // GateUp M=16 (N=39936, K=6656): 144.4 us (1,035.6 GB/s)!
                Some(("marlin_nvfp4_fast_m16_k64_n256_t128_s3_swiglu", sms * 4))
            } else if !fuse_swiglu && n >= 100_000 && n.is_multiple_of(256) && k.is_multiple_of(64) {
                // lm_head M=16 (N=202240, K=6656): 703.5 us (1,076.3 GB/s)!
                Some(("marlin_nvfp4_fast_m16_k64_n256_t128_s3", sms * 2))
            } else if !fuse_swiglu && n <= 16_384 && n.is_multiple_of(128) && k.is_multiple_of(64) {
                // QKVG (56.3 us), O (33.8 us), Down (89.1 us) — kills 9x Stream-K lock contention!
                Some(("marlin_nvfp4_fast_m16_k64_n128_t128_s3", sms * 2))
            } else {
                None
            }
        } else {
            None
        };

        let selected = match exact_choice {
            Some((name, grid)) => marlin_fast
                .select_exact_dense(name, grid)
                .or_else(|_| marlin_fast.select_for_dense(m as u32, n, k, fuse_swiglu)),
            None => marlin_fast.select_for_dense(m as u32, n, k, fuse_swiglu),
        }
        .map_err(|e| format!("marlin_fast select M={m} N={} K={}: {e}", mat.out_dim, mat.in_dim))?;
        if std::env::var("MUSE_LOG_MARLIN").is_ok() {
            static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                eprintln!(
                    "[MARLIN] M={m} N={} K={} swiglu={fuse_swiglu} -> {} grid={} smem={}",
                    mat.out_dim, mat.in_dim, selected.spec.name, selected.grid, selected.shared_memory
                );
            }
        }
        let a_scales_arg = if fuse_swiglu {
            KernelArg::from(0u64)
        } else {
            mat.global_scale.as_arg()
        };
        let sorted_arg = self.routing.sorted_by_m[m - 1].as_arg();
        let padded_arg = if m <= 8 {
            self.routing.num_padded_m8.as_arg()
        } else {
            self.routing.num_padded_m16.as_arg()
        };
        let args = [
            x.as_arg(),
            mat.weight.as_arg(),
            y.as_arg(),
            self.routing.c_tmp.as_arg(),
            mat.weight.as_arg(),
            a_scales_arg,
            mat.scales.as_arg(),
            mat.global_scale.as_arg(),
            mat.weight.as_arg(),
            sorted_arg,
            self.routing.expert_ids.as_arg(),
            padded_arg,
            self.routing.topk_weights.as_arg(),
            KernelArg::from(1i32),
            KernelArg::from(0i32),
            KernelArg::from(m as i32),
            KernelArg::from(mat.out_dim as i32),
            KernelArg::from(mat.in_dim as i32),
            self.routing.locks.as_arg(),
            KernelArg::from(0i32),
            KernelArg::from(0i32),
            KernelArg::from(1i32),
        ];
        let cfg = LaunchConfig::new(
            [selected.grid, 1, 1],
            [selected.spec.num_warps * 32, 1, 1],
            selected.shared_memory,
        );
        self.stream
            .launch(selected.function, cfg, &args)
            .map_err(|e| format!("marlin launch {}: {e}", selected.spec.name))
    }

    /// Fused `Down` NVFP4 Marlin + L2 Split-K reduce + Gemma post-norm + residual add
    /// + optional DFlash tap capture + next layer pre-norm (2 launches total on >80-SM A100!).
    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_down_fused_norm(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &MarlinMatrix<'ctx>,
        w_post: &DeviceBuffer<'ctx, u16>,
        w_pre: &DeviceBuffer<'ctx, u16>,
        tap_out: Option<&DeviceBuffer<'ctx, u16>>,
        m: usize,
        pre_is_gemma: i32,
    ) -> Result<(), String> {
        let sms = self.marlin_fast.as_ref().map_or(self.sm_count, |mf| mf.sms());
        let h = self.cfg.hidden_size;
        let n = mat.out_dim as u32;
        let k = mat.in_dim as u32;

        if sms > 80 && m == 1 && mat.out_dim == h && n.is_multiple_of(64) && k.is_multiple_of(128) && h <= 8192 {
            // Wave 7: Exact-wave Stream-K (3 * sms = 378 CTAs on 126 SMs) + self-resetting t1024 fused norm!
            self.stream
                .launch(
                    &self.kernels.dense_nvfp4_n64_k128_m1_streamk,
                    LaunchConfig::new([sms * 3, 1, 1], [128, 1, 1], 19_968),
                    &[
                        x.as_arg(),
                        mat.weight.as_arg(),
                        self.scratch.d_down_acc.as_arg(),
                        mat.scales.as_arg(),
                        KernelArg::from(1i32),
                        KernelArg::from(mat.out_dim as i32),
                        KernelArg::from(mat.in_dim as i32),
                    ],
                )
                .map_err(|e| format!("down streamk m1 launch: {e}"))?;
            let tap_arg = match tap_out {
                Some(buf) => buf.as_arg(),
                None => KernelArg::from(0u64),
            };
            return self
                .stream
                .launch(
                    &self.kernels.dense_reduce_sk1_post_norm_res_pre_norm_t1024,
                    LaunchConfig::one_dimensional(1, 1024),
                    &[
                        self.scratch.d_down_acc.as_arg(),
                        mat.global_scale.as_arg(),
                        w_post.as_arg(),
                        self.scratch.residual.as_arg(),
                        w_pre.as_arg(),
                        self.scratch.norm_buf.as_arg(),
                        tap_arg,
                        KernelArg::from(1i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(self.cfg.post_norm_eps),
                        KernelArg::from(self.cfg.rms_norm_eps),
                        KernelArg::from(pre_is_gemma),
                    ],
                )
                .map_err(|e| format!("down fused sk1 t1024 norm launch: {e}"));
        }

        if sms > 80 && m <= 16 && mat.out_dim == h && n.is_multiple_of(64) && k.is_multiple_of(128) {
            let sk = 3u32;
            let (func, name, smem) = if m <= 8 {
                (&self.kernels.dense_nvfp4_n64_k128_m8_part, "mg_dense_nvfp4_n64_k128_m8_part", 19_968u32)
            } else {
                (&self.kernels.dense_nvfp4_n64_k128_m16_part, "mg_dense_nvfp4_n64_k128_m16_part", 26_112u32)
            };
            self.stream
                .launch(
                    func,
                    LaunchConfig::new([(n / 64) * sk, 1, 1], [128, 1, 1], smem),
                    &[
                        x.as_arg(),
                        mat.weight.as_arg(),
                        self.routing.c_tmp.as_arg(),
                        mat.scales.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(mat.out_dim as i32),
                        KernelArg::from(mat.in_dim as i32),
                        KernelArg::from(sk as i32),
                    ],
                )
                .map_err(|e| format!("down splitk part launch {name}: {e}"))?;
            let tap_arg = match tap_out {
                Some(buf) => buf.as_arg(),
                None => KernelArg::from(0u64),
            };
            let (norm_fn, norm_blk) = if h <= 8192 {
                (&self.kernels.dense_reduce_splitk_post_norm_res_pre_norm_t1024, 1024u32)
            } else {
                (&self.kernels.dense_reduce_splitk_post_norm_res_pre_norm, 512u32)
            };
            return self
                .stream
                .launch(
                    norm_fn,
                    LaunchConfig::one_dimensional(m as u32, norm_blk),
                    &[
                        self.routing.c_tmp.as_arg(),
                        mat.global_scale.as_arg(),
                        w_post.as_arg(),
                        self.scratch.residual.as_arg(),
                        w_pre.as_arg(),
                        self.scratch.norm_buf.as_arg(),
                        tap_arg,
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(sk as i32),
                        KernelArg::from(self.cfg.post_norm_eps),
                        KernelArg::from(self.cfg.rms_norm_eps),
                        KernelArg::from(pre_is_gemma),
                    ],
                )
                .map_err(|e| format!("down fused reduce+norm launch: {e}"));
        }

        // Fallback for <=80-SM GPUs (CMP 170HX): standard Down Marlin + sandwich norm.
        self.launch_marlin(x, mat, &self.scratch.sub_out, m, false)?;
        if let Some(t_buf) = tap_out {
            self.stream
                .launch(
                    &self.kernels.post_norm_residual_add,
                    LaunchConfig::one_dimensional(m as u32, 256),
                    &[
                        self.scratch.sub_out.as_arg(),
                        w_post.as_arg(),
                        self.scratch.residual.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(self.cfg.post_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .copy_device_range(&self.scratch.residual, 0, t_buf, 0, m * h)
                .map_err(|e| e.to_string())?;
            let pre_fn = if pre_is_gemma != 0 {
                &self.kernels.gemma_rmsnorm
            } else {
                &self.kernels.plain_rmsnorm
            };
            self.stream
                .launch(
                    pre_fn,
                    LaunchConfig::one_dimensional(m as u32, 256),
                    &[
                        self.scratch.residual.as_arg(),
                        w_pre.as_arg(),
                        self.scratch.norm_buf.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(self.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())
        } else {
            self.stream
                .launch(
                    &self.kernels.post_norm_res_pre_norm,
                    LaunchConfig::one_dimensional(m as u32, 512),
                    &[
                        self.scratch.sub_out.as_arg(),
                        w_post.as_arg(),
                        self.scratch.residual.as_arg(),
                        w_pre.as_arg(),
                        self.scratch.norm_buf.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(self.cfg.post_norm_eps),
                        KernelArg::from(self.cfg.rms_norm_eps),
                        KernelArg::from(pre_is_gemma),
                    ],
                )
                .map_err(|e| e.to_string())
        }
    }

    fn launch_dequant_on(
        &self,
        stream: &Stream<'ctx>,
        mat: &Nvfp4Matrix<'ctx>,
        dst: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), String> {
        let g8 = (mat.out_dim * mat.in_dim) / 8;
        let grid = muse_persistent_grid_16(g8.div_ceil(256), self.sm_count);
        stream
            .launch(
                &self.kernels.nvfp4_dequant_bf16_2d,
                LaunchConfig::one_dimensional(grid, 256),
                &[
                    mat.weight.as_arg(),
                    mat.scale.as_arg(),
                    KernelArg::from(mat.global_scale),
                    dst.as_arg(),
                    KernelArg::from(mat.out_dim as i32),
                    KernelArg::from(mat.in_dim as i32),
                ],
            )
            .map_err(|e| e.to_string())
    }

    fn dequant_gemm_prefill(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &Nvfp4Matrix<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
    ) -> Result<(), String> {
        self.launch_dequant_on(&self.stream, mat, &self.scratch.dequant_a)?;
        self.blas
            .gemm_bf16(
                &self.stream,
                &self.scratch.blas_ws,
                x,
                &self.scratch.dequant_a,
                y,
                m as u32,
                mat.out_dim as u32,
                mat.in_dim as u32,
            )
            .map_err(|e| e.to_string())
    }

    /// Runs target 52 layers for decode (`M=1` or `M=16`) using Marlin NVFP4 + super-fused norms.
    /// Reads token IDs from `ids_buf` and position from `self.scratch.d_pos` (CUDA Graph safe!).
    fn enqueue_target_decode_backbone(
        &self,
        ids_buf: &DeviceBuffer<'ctx, i32>,
        m: usize,
        capture_taps: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let d = self.cfg.head_dim;
        let attn_scale = self.cfg.qk_scale_factor / (d as f32).sqrt();

        // 1. Token embedding lookup + weightless RMSNorm (eps=1e-5)
        self.launch_embed_lookup(ids_buf, &self.scratch.residual, m, true)?;

        // Layer 0 input_layernorm (Gemma +1)
        self.stream
            .launch(
                &self.kernels.gemma_rmsnorm,
                LaunchConfig::one_dimensional(m as u32, 256),
                &[
                    self.scratch.residual.as_arg(),
                    self.layers[0].input_ln.as_arg(),
                    self.scratch.norm_buf.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(self.cfg.rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let tap_ids: &[usize] = self
            .dflash
            .as_ref()
            .map_or(&[], |df| df.cfg.target_layer_ids.as_slice());
        let base_rope_theta = self.layers[0].rope_theta;
        self.stream
            .launch(
                &self.kernels.precompute_rope_cos_sin,
                LaunchConfig::new([m as u32, 1, 1], [(d / 2) as u32, 1, 1], 0),
                &[
                    self.scratch.rope_tbl.as_arg(),
                    self.scratch.d_pos.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(base_rope_theta),
                ],
            )
            .map_err(|e| format!("precompute_rope_cos_sin launch: {e}"))?;

        let kv_dim = hkv * d;
        let inter = self.cfg.intermediate_size;
        for (i, layer) in self.layers.iter().enumerate() {
            let is_local = i32::from(layer.kind == MuseLayerKind::SlidingAttention);
            let use_rope_tbl = is_local != 0 && (layer.rope_theta - base_rope_theta).abs() < 1e-3;
            let sms = self.marlin_fast.as_ref().map_or(self.sm_count, |mf| mf.sms());

            if let TargetDecodeWeights::Puli {
                ref q_proj,
                ref k_proj,
                ref v_proj,
                ref gate_proj,
                ref o_proj,
                ref mlp_gate,
                ref mlp_up,
                ref mlp_down,
            } = layer.decode
            {
                if m != 1 {
                    return Err(format!("Puli native decode backbone requires M=1, got M={m}"));
                }
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, q_proj, &self.scratch.qkvg, 0)?;
                self.launch_puli_quad_m1(&self.scratch.norm_buf, k_proj, &self.scratch.qkvg, q_dim)?;
                self.launch_puli_quad_m1(&self.scratch.norm_buf, v_proj, &self.scratch.qkvg, q_dim + kv_dim)?;
                self.launch_puli_ternary_m1(
                    &self.scratch.norm_buf,
                    gate_proj,
                    &self.scratch.qkvg,
                    q_dim + 2 * kv_dim,
                )?;

                if use_rope_tbl {
                    self.stream
                        .launch(
                            &self.kernels.qk_norm_rope_kv_write_tbl,
                            LaunchConfig::new([1, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.scratch.qkvg.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                self.scratch.rope_tbl.as_arg(),
                                KernelArg::from(1i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                } else {
                    self.stream
                        .launch(
                            &self.kernels.qk_norm_rope_kv_write,
                            LaunchConfig::new([1, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.scratch.qkvg.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                KernelArg::from(1i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.rope_theta),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }

                let sw = if is_local != 0 {
                    self.cfg.sliding_window as i32
                } else {
                    0i32
                };
                let gqa_splits: u32 = {
                    let def = if sms > 80 {
                        if is_local != 0 { 32 } else { (sms / hkv as u32).clamp(8, MAX_GQA_SPLITS) }
                    } else {
                        muse_gqa_decode_splits(self.sm_count, hkv as u32, 1, is_local != 0)
                    };
                    std::env::var("MUSE_GQA_SPLITS_M1")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(def)
                        .clamp(1, MAX_GQA_SPLITS)
                };
                self.stream
                    .launch(
                        &self.kernels.gqa_gated_decode_tc_v3_m1,
                        LaunchConfig::new([hkv as u32, gqa_splits, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.q_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            self.scratch.attn_out.as_arg(),
                            self.scratch.partial_o.as_arg(),
                            self.scratch.partial_m.as_arg(),
                            self.scratch.partial_l.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(gqa_splits as i32),
                            KernelArg::from(attn_scale),
                            KernelArg::from(sw),
                            KernelArg::from(layer.kv_ring_len as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                if gqa_splits > 1 {
                    self.stream
                        .launch(
                            &self.kernels.gqa_gated_decode_merge_v3,
                            LaunchConfig::new([hq as u32, 1, 1], [128, 1, 1], 0),
                            &[
                                self.scratch.partial_o.as_arg(),
                                self.scratch.partial_m.as_arg(),
                                self.scratch.partial_l.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                self.scratch.attn_out.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                KernelArg::from(1i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(gqa_splits as i32),
                                KernelArg::from(sw),
                                KernelArg::from(layer.kv_ring_len as i32),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }

                self.launch_puli_ternary_m1(&self.scratch.attn_out, o_proj, &self.scratch.sub_out, 0)?;
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(1, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_attn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            layer.pre_ffn_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(1i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(1i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;

                self.launch_puli_ternary_m1(&self.scratch.norm_buf, mlp_gate, &self.scratch.mlp_gate, 0)?;
                self.launch_puli_ternary_m1(&self.scratch.norm_buf, mlp_up, &self.scratch.mlp_up, 0)?;
                let sw_grid = muse_persistent_grid_16(inter.div_ceil(256), self.sm_count);
                self.stream
                    .launch(
                        &self.kernels.swiglu_bf16,
                        LaunchConfig::one_dimensional(sw_grid, 256),
                        &[
                            self.scratch.mlp_gate.as_arg(),
                            self.scratch.mlp_up.as_arg(),
                            self.scratch.mlp_gate.as_arg(),
                            KernelArg::from(inter as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;

                self.launch_puli_ternary_m1(&self.scratch.mlp_gate, mlp_down, &self.scratch.sub_out, 0)?;
                let (next_pre_ln, pre_is_gemma) = if i + 1 < self.layers.len() {
                    (&self.layers[i + 1].input_ln, 1i32)
                } else {
                    (&self.final_norm, 0i32)
                };
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(1, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_ffn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            next_pre_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(1i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(pre_is_gemma),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                continue;
            }

            let TargetDecodeWeights::Marlin {
                qkvg: ref qkvg_marlin,
                o_proj: ref o_proj_marlin,
                mlp_gate_up: ref mlp_gate_up_marlin,
                mlp_down: ref mlp_down_marlin,
            } = layer.decode
            else {
                unreachable!();
            };

            // Fused QKVG Marlin NVFP4 + QK-Norm + NEOX RoPE + KV cache write
            if sms > 80 && m <= 16 && qkvg_marlin.out_dim.is_multiple_of(64) && h.is_multiple_of(128) {
                let n = qkvg_marlin.out_dim as u32;
                let (func, sk, block, smem) = if m <= 8 {
                    (&self.kernels.dense_nvfp4_n64_t32_m8_part, 6u32, 32u32, 9_984u32)
                } else {
                    (&self.kernels.dense_nvfp4_n64_k128_m16_part, 4u32, 128u32, 26_112u32)
                };
                self.stream
                    .launch(
                        func,
                        LaunchConfig::new([(n / 64) * sk, 1, 1], [block, 1, 1], smem),
                        &[
                            self.scratch.norm_buf.as_arg(),
                            qkvg_marlin.weight.as_arg(),
                            self.routing.c_tmp.as_arg(),
                            qkvg_marlin.scales.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(qkvg_marlin.out_dim as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(sk as i32),
                        ],
                    )
                    .map_err(|e| format!("qkvg part launch: {e}"))?;
                if use_rope_tbl {
                    self.stream
                        .launch(
                            &self.kernels.dense_reduce_splitk_qk_norm_rope_kv_write_tbl,
                            LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.routing.c_tmp.as_arg(),
                                qkvg_marlin.global_scale.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                self.scratch.rope_tbl.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(sk as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| format!("qkvg fused reduce+qk tbl launch: {e}"))?;
                } else {
                    self.stream
                        .launch(
                            &self.kernels.dense_reduce_splitk_qk_norm_rope_kv_write,
                            LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.routing.c_tmp.as_arg(),
                                qkvg_marlin.global_scale.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(sk as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.rope_theta),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| format!("qkvg fused reduce+qk launch: {e}"))?;
                }
            } else {
                self.launch_marlin(&self.scratch.norm_buf, qkvg_marlin, &self.scratch.qkvg, m, false)?;
                if use_rope_tbl {
                    self.stream
                        .launch(
                            &self.kernels.qk_norm_rope_kv_write_tbl,
                            LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.scratch.qkvg.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                self.scratch.rope_tbl.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                } else {
                    self.stream
                        .launch(
                            &self.kernels.qk_norm_rope_kv_write,
                            LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                            &[
                                self.scratch.qkvg.as_arg(),
                                self.scratch.q_buf.as_arg(),
                                self.scratch.gate_buf.as_arg(),
                                layer.k_cache.as_arg(),
                                layer.v_cache.as_arg(),
                                self.scratch.d_pos.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(hq as i32),
                                KernelArg::from(hkv as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(is_local),
                                KernelArg::from(layer.rope_theta),
                                KernelArg::from(layer.kv_ring_len as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }
            }

            // SM80 FA2-v3 BF16 Tensor-Core Split-KV GQA decode (cp.async.cg, zero sh_s/sh_p, 64 keys/split)
            let sw = if is_local != 0 {
                self.cfg.sliding_window as i32
            } else {
                0i32
            };
            let gqa_splits: u32 = if m == 1 {
                let def = if sms > 80 {
                    if is_local != 0 { 32 } else { (sms / hkv as u32).clamp(8, MAX_GQA_SPLITS) }
                } else {
                    muse_gqa_decode_splits(self.sm_count, hkv as u32, 1, is_local != 0)
                };
                std::env::var("MUSE_GQA_SPLITS_M1")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(def)
                    .clamp(1, MAX_GQA_SPLITS)
            } else {
                // V3 M16 packs 4 tokens/CTA (2 * 4 = 8 base CTAs): 15 splits = 120 CTAs (SWA), 31 = 248 (Full)
                let def = if sms > 80 {
                    if is_local != 0 { 15 } else { 31 }
                } else {
                    muse_gqa_decode_splits(self.sm_count, hkv as u32, m, is_local != 0)
                };
                std::env::var("MUSE_GQA_SPLITS_M16")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(def)
                    .clamp(1, MAX_GQA_SPLITS)
            };

            if m == 1 {
                self.stream
                    .launch(
                        &self.kernels.gqa_gated_decode_tc_v3_m1,
                        LaunchConfig::new([hkv as u32, gqa_splits, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.q_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            self.scratch.attn_out.as_arg(),
                            self.scratch.partial_o.as_arg(),
                            self.scratch.partial_m.as_arg(),
                            self.scratch.partial_l.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(gqa_splits as i32),
                            KernelArg::from(attn_scale),
                            KernelArg::from(sw),
                            KernelArg::from(layer.kv_ring_len as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                let m_tiles = m.div_ceil(4) as u32;
                self.stream
                    .launch(
                        &self.kernels.gqa_gated_decode_tc_v3_m16,
                        LaunchConfig::new([hkv as u32, gqa_splits, m_tiles], [128, 1, 1], 0),
                        &[
                            self.scratch.q_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            self.scratch.attn_out.as_arg(),
                            self.scratch.partial_o.as_arg(),
                            self.scratch.partial_m.as_arg(),
                            self.scratch.partial_l.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(gqa_splits as i32),
                            KernelArg::from(attn_scale),
                            KernelArg::from(sw),
                            KernelArg::from(layer.kv_ring_len as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            if gqa_splits > 1 {
                self.stream
                    .launch(
                        &self.kernels.gqa_gated_decode_merge_v3,
                        LaunchConfig::new([hq as u32, m as u32, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.partial_o.as_arg(),
                            self.scratch.partial_m.as_arg(),
                            self.scratch.partial_l.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            self.scratch.attn_out.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(hq as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(gqa_splits as i32),
                            KernelArg::from(sw),
                            KernelArg::from(layer.kv_ring_len as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            // o_proj Marlin NVFP4 + super-fused post_attention_layernorm + residual + pre_feedforward_layernorm
            let _ = q_dim;
            let use_o_m16_t32 = std::env::var("MUSE_O_M16_T32").ok().as_deref() != Some("0");
            if sms > 80
                && (m <= 8 || (m <= 16 && use_o_m16_t32))
                && o_proj_marlin.out_dim == h
                && h.is_multiple_of(64)
            {
                let sk = 4u32;
                let (o_fn, o_smem) = if m <= 8 {
                    (&self.kernels.dense_nvfp4_n64_t32_m8_part, 9_984u32)
                } else {
                    (&self.kernels.dense_nvfp4_n64_t32_m16_part, 13_056u32)
                };
                self.stream
                    .launch(
                        o_fn,
                        LaunchConfig::new([(h as u32 / 64) * sk, 1, 1], [32, 1, 1], o_smem),
                        &[
                            self.scratch.attn_out.as_arg(),
                            o_proj_marlin.weight.as_arg(),
                            self.routing.c_tmp.as_arg(),
                            o_proj_marlin.scales.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(o_proj_marlin.in_dim as i32),
                            KernelArg::from(sk as i32),
                        ],
                    )
                    .map_err(|e| format!("o_proj part launch: {e}"))?;
                self.stream
                    .launch(
                        &self.kernels.dense_reduce_splitk_post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(m as u32, 512),
                        &[
                            self.routing.c_tmp.as_arg(),
                            o_proj_marlin.global_scale.as_arg(),
                            layer.post_attn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            layer.pre_ffn_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(0u64),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(sk as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(1i32),
                        ],
                    )
                    .map_err(|e| format!("o_proj fused reduce+norm launch: {e}"))?;
            } else {
                self.launch_marlin(&self.scratch.attn_out, o_proj_marlin, &self.scratch.sub_out, m, false)?;
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(m as u32, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_attn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            layer.pre_ffn_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(1i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            // Fused SwiGLU GateUp Marlin NVFP4 (`[M, 19968]`)
            self.launch_marlin(
                &self.scratch.norm_buf,
                mlp_gate_up_marlin,
                &self.scratch.mlp_gate,
                m,
                true,
            )?;

            // Down Marlin NVFP4 + fused L2 split-K reduce + post-FFN norm + residual + tap capture + next pre-norm
            let tap_shift: usize = std::env::var("MUSE_TAP_SHIFT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let tap_buf = if capture_taps {
                tap_ids
                    .iter()
                    .position(|&id| id.saturating_sub(tap_shift) == i)
                    .and_then(|t_idx| self.dflash.as_ref().map(|df| &df.tap_bufs[t_idx]))
            } else {
                None
            };
            let (next_pre_ln, pre_is_gemma) = if i + 1 < self.layers.len() {
                (&self.layers[i + 1].input_ln, 1i32)
            } else {
                (&self.final_norm, 0i32)
            };
            self.launch_marlin_down_fused_norm(
                &self.scratch.mlp_gate,
                mlp_down_marlin,
                &layer.post_ffn_ln,
                next_pre_ln,
                tap_buf,
                m,
                pre_is_gemma,
            )?;
        }
        Ok(())
    }

    /// Graph-safe DFlash-2 context commit body (`m_pad` = 8 or 16; reads runtime count from `df.d_commit_m`).
    fn enqueue_dflash_commit_fixed(&self, m_pad: usize) -> Result<(), String> {
        let Some(ref df) = self.dflash else {
            return Ok(());
        };
        let h = self.cfg.hidden_size;
        let dkv_heads = df.cfg.num_key_value_heads;
        let d = df.cfg.head_dim;

        // 1. Dynamic-M concat 5 taps `[m_pad, 5*H]` (skips rows >= *d_commit_m)
        self.stream
            .launch(
                &self.kernels.concat_5_taps_dyn,
                LaunchConfig::new([m_pad as u32, DFLASH2_NUM_TAPS as u32, 1], [256, 1, 1], 0),
                &[
                    df.tap_bufs[0].as_arg(),
                    df.tap_bufs[1].as_arg(),
                    df.tap_bufs[2].as_arg(),
                    df.tap_bufs[3].as_arg(),
                    df.tap_bufs[4].as_arg(),
                    df.concat_buf.as_arg(),
                    df.d_commit_m.as_arg(),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 2. `fc`: `[m_pad, 33280] -> [m_pad, 6656]`
        self.launch_marlin(&df.concat_buf, &df.fc_marlin, &df.ctx_hidden, m_pad, false)?;

        // 3. `hidden_norm` (plain RMSNorm)
        self.stream
            .launch(
                &self.kernels.plain_rmsnorm,
                LaunchConfig::one_dimensional(m_pad as u32, 256),
                &[
                    df.ctx_hidden.as_arg(),
                    df.hidden_norm.as_arg(),
                    self.scratch.norm_buf.as_arg(),
                    KernelArg::from(m_pad as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(df.cfg.rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 4. Fused `[k_ctx, v_ctx]` `[2048, 6656]` + dynamic-M RoPE/KV cache write
        for layer in &df.layers {
            self.launch_marlin(&self.scratch.norm_buf, &layer.kv_ctx_marlin, &df.ctx_kv, m_pad, false)?;
            self.stream
                .launch(
                    &self.kernels.dflash_kv_ctx_fused_dyn,
                    LaunchConfig::new([m_pad as u32, dkv_heads as u32, 1], [128, 1, 1], 0),
                    &[
                        df.ctx_kv.as_arg(),
                        layer.k_norm.as_arg(),
                        layer.k_cache.as_arg(),
                        layer.v_cache.as_arg(),
                        self.scratch.d_pos.as_arg(),
                        df.d_commit_m.as_arg(),
                        KernelArg::from(dkv_heads as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(df.cfg.rope_theta),
                        KernelArg::from(df.kv_ring_len as i32),
                        KernelArg::from(df.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Commits `m` rows (1..=2048) of captured target tap hidden states into DFlash-2's SWA-2048 KV cache
    /// at starting position `pos_base`. Uses static CUDA Graphs during decode (`m <= 16`).
    fn commit_dflash_ctx(&self, pos_base: usize, m: usize, use_graphs: bool) -> Result<(), String> {
        let Some(ref df) = self.dflash else {
            return Ok(());
        };
        if m == 0 {
            return Ok(());
        }
        self.stream
            .copy_from_host_slice_at_async(&[pos_base as i32], &self.scratch.d_pos, 0)
            .map_err(|e| e.to_string())?;
        self.stream
            .copy_from_host_slice_at_async(&[m as i32], &df.d_commit_m, 0)
            .map_err(|e| e.to_string())?;

        if m <= DFLASH2_BLOCK_SIZE {
            if use_graphs {
                if m <= 8 {
                    if let Some(ref g) = self.graph_dflash_commit_m8 {
                        return self.stream.launch_graph(g).map_err(|e| e.to_string());
                    }
                } else if let Some(ref g) = self.graph_dflash_commit_m16 {
                    return self.stream.launch_graph(g).map_err(|e| e.to_string());
                }
            }
            return self.enqueue_dflash_commit_fixed(if m <= 8 { 8 } else { 16 });
        }

        let h = self.cfg.hidden_size;
        let dkv_heads = df.cfg.num_key_value_heads;
        let d = df.cfg.head_dim;

        self.stream
            .launch(
                &self.kernels.concat_5_taps,
                LaunchConfig::new([m as u32, DFLASH2_NUM_TAPS as u32, 1], [256, 1, 1], 0),
                &[
                    df.tap_bufs[0].as_arg(),
                    df.tap_bufs[1].as_arg(),
                    df.tap_bufs[2].as_arg(),
                    df.tap_bufs[3].as_arg(),
                    df.tap_bufs[4].as_arg(),
                    df.concat_buf.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.dequant_gemm_prefill(&df.concat_buf, &df.fc_raw, &df.ctx_hidden, m)?;
        self.stream
            .launch(
                &self.kernels.plain_rmsnorm,
                LaunchConfig::one_dimensional(m as u32, 256),
                &[
                    df.ctx_hidden.as_arg(),
                    df.hidden_norm.as_arg(),
                    self.scratch.norm_buf.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(df.cfg.rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        for layer in &df.layers {
            self.dequant_gemm_prefill(&self.scratch.norm_buf, &layer.kv_ctx_raw, &df.ctx_kv, m)?;
            self.stream
                .launch(
                    &self.kernels.dflash_kv_ctx_fused_dyn,
                    LaunchConfig::new([m as u32, dkv_heads as u32, 1], [128, 1, 1], 0),
                    &[
                        df.ctx_kv.as_arg(),
                        layer.k_norm.as_arg(),
                        layer.k_cache.as_arg(),
                        layer.v_cache.as_arg(),
                        self.scratch.d_pos.as_arg(),
                        df.d_commit_m.as_arg(),
                        KernelArg::from(dkv_heads as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(df.cfg.rope_theta),
                        KernelArg::from(df.kv_ring_len as i32),
                        KernelArg::from(df.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Enqueues one complete DFlash-2 greedy draft round (`M=16`, CUDA Graph safe!).
    /// Reads `df.d_block_ids` (`[anchor, mask, ..., mask]`), `df.d_prefix_len`, `df.d_anchor_id`,
    /// `self.scratch.d_pos` (= `prefix_len`), and overwrites `df.d_block_ids[0..16]` with
    /// `[anchor, draft_1, ..., draft_15]`.
    fn enqueue_dflash_draft_greedy(&self) -> Result<(), String> {
        let df = self
            .dflash
            .as_ref()
            .ok_or_else(|| "DFlash-2 not loaded".to_owned())?;
        let b = DFLASH2_BLOCK_SIZE; // 16
        let l = b - 1; // 15
        let h = df.cfg.hidden_size;
        let hq = df.cfg.num_attention_heads;
        let hkv = df.cfg.num_key_value_heads;
        let d = df.cfg.head_dim;
        let conv_out_dim = 4 * (h / df.cfg.conv_group_size); // 1664
        let attn_scale = 1.0f32 / (d as f32).sqrt();

        // 1. Noise embedding: target `embed_tokens` WITHOUT weightless RMSNorm (`apply_rms_norm=0`)!
        self.launch_embed_lookup(&df.d_block_ids, &df.d_x, b, false)?;

        // Layer 0 input_layernorm (plain RMSNorm); subsequent norms are fused into conv_finish!
        self.stream
            .launch(
                &self.kernels.plain_rmsnorm,
                LaunchConfig::one_dimensional(b as u32, 256),
                &[
                    df.d_x.as_arg(),
                    df.layers[0].input_ln.as_arg(),
                    df.d_norm.as_arg(),
                    KernelArg::from(b as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(df.cfg.rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let df_splits: u32 = if self.sm_count > 80 { 8 } else { 4 };

        // 2. 5 DFlash decoder layers
        for (i, layer) in df.layers.iter().enumerate() {
            // attention_conv.prepare: delta = norm @ kproj^T, conv(side=0)
            self.blas
                .gemm_bf16(
                    &self.stream,
                    &self.scratch.blas_ws,
                    &df.d_norm,
                    &layer.attn_conv.kernel_projection,
                    &df.d_conv_delta,
                    b as u32,
                    conv_out_dim as u32,
                    h as u32,
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.dflash_grouped_conv,
                    LaunchConfig::new([b as u32, h.div_ceil(256) as u32, 1], [256, 1, 1], 0),
                    &[
                        df.d_norm.as_arg(),
                        layer.attn_conv.base_kernel.as_arg(),
                        df.d_conv_delta.as_arg(),
                        df.d_conv_in.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(0i32),
                        KernelArg::from(df.cfg.conv_group_size as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // Fused QKV Marlin NVFP4 (`[16, 6144]`)
            self.launch_marlin(&df.d_conv_in, &layer.qkv_marlin, &df.d_qkv, b, false)?;

            // q_norm + k_norm + NEOX RoPE
            self.stream
                .launch(
                    &self.kernels.dflash_qk_norm_rope_blk,
                    LaunchConfig::new([b as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                    &[
                        df.d_qkv.as_arg(),
                        layer.q_norm.as_arg(),
                        layer.k_norm.as_arg(),
                        df.d_q.as_arg(),
                        df.d_k_blk.as_arg(),
                        df.d_v_blk.as_arg(),
                        self.scratch.d_pos.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(hq as i32),
                        KernelArg::from(hkv as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(df.cfg.rope_theta),
                        KernelArg::from(df.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // SM80 BF16 Tensor-Core dynamic Split-KV bidirectional attention (128 CTAs on 126 SMs!)
            self.stream
                .launch(
                    &self.kernels.dflash_bidir_attn_tc_split,
                    LaunchConfig::new([hkv as u32, b.div_ceil(8) as u32, df_splits], [256, 1, 1], 0),
                    &[
                        df.d_q.as_arg(),
                        layer.k_cache.as_arg(),
                        layer.v_cache.as_arg(),
                        df.d_k_blk.as_arg(),
                        df.d_v_blk.as_arg(),
                        df.d_attn.as_arg(),
                        self.scratch.partial_o.as_arg(),
                        self.scratch.partial_m.as_arg(),
                        self.scratch.partial_l.as_arg(),
                        df.d_prefix_len.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(hq as i32),
                        KernelArg::from(hkv as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(df_splits as i32),
                        KernelArg::from(attn_scale),
                        KernelArg::from(df.cfg.sliding_window as i32),
                        KernelArg::from(df.kv_ring_len as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.dflash_bidir_attn_merge,
                    LaunchConfig::new([hq as u32, b as u32, 1], [128, 1, 1], 0),
                    &[
                        self.scratch.partial_o.as_arg(),
                        self.scratch.partial_m.as_arg(),
                        self.scratch.partial_l.as_arg(),
                        df.d_attn.as_arg(),
                        df.d_prefix_len.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(hq as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(df_splits as i32),
                        KernelArg::from(df.cfg.sliding_window as i32),
                        KernelArg::from(df.kv_ring_len as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // o_proj Marlin NVFP4 (`[16, 6656]`)
            self.launch_marlin(&df.d_attn, &layer.o_proj, &df.d_sub, b, false)?;

            // Super-fused attention_conv.finish (side=1) + residual add + post_attention_layernorm!
            self.stream
                .launch(
                    &self.kernels.dflash_conv_finish_res_rmsnorm,
                    LaunchConfig::one_dimensional(b as u32, 512),
                    &[
                        df.d_sub.as_arg(),
                        layer.attn_conv.base_kernel.as_arg(),
                        df.d_conv_delta.as_arg(),
                        df.d_x.as_arg(),
                        layer.post_attn_ln.as_arg(),
                        df.d_norm.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(df.cfg.conv_group_size as i32),
                        KernelArg::from(df.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // mlp_conv.prepare
            self.blas
                .gemm_bf16(
                    &self.stream,
                    &self.scratch.blas_ws,
                    &df.d_norm,
                    &layer.mlp_conv.kernel_projection,
                    &df.d_conv_delta,
                    b as u32,
                    conv_out_dim as u32,
                    h as u32,
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.dflash_grouped_conv,
                    LaunchConfig::new([b as u32, h.div_ceil(256) as u32, 1], [256, 1, 1], 0),
                    &[
                        df.d_norm.as_arg(),
                        layer.mlp_conv.base_kernel.as_arg(),
                        df.d_conv_delta.as_arg(),
                        df.d_conv_in.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(0i32),
                        KernelArg::from(df.cfg.conv_group_size as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // Fused SwiGLU GateUp + Down Marlin NVFP4
            self.launch_marlin(&df.d_conv_in, &layer.mlp_gate_up, &df.d_mlp_act, b, true)?;
            self.launch_marlin(&df.d_mlp_act, &layer.mlp_down, &df.d_sub, b, false)?;

            // Super-fused mlp_conv.finish (side=1) + residual add + next input_ln (or final_norm)!
            let next_ln = if i + 1 < df.layers.len() {
                &df.layers[i + 1].input_ln
            } else {
                &df.final_norm
            };
            self.stream
                .launch(
                    &self.kernels.dflash_conv_finish_res_rmsnorm,
                    LaunchConfig::one_dimensional(b as u32, 512),
                    &[
                        df.d_sub.as_arg(),
                        layer.mlp_conv.base_kernel.as_arg(),
                        df.d_conv_delta.as_arg(),
                        df.d_x.as_arg(),
                        next_ln.as_arg(),
                        df.d_norm.as_arg(),
                        KernelArg::from(b as i32),
                        KernelArg::from(h as i32),
                        KernelArg::from(df.cfg.conv_group_size as i32),
                        KernelArg::from(df.cfg.rms_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }

        // 4. Shared target `lm_head` `[16, 202240]` (`df.d_norm` already has final_norm!)
        self.launch_lm_head(&df.d_norm, b)?;

        // 5. Fast 2-stage split-V Top-16 on rows `1..16` (`L=15`) with raw BF16 warp-skip + softcap on winners
        let top16_splits: u32 = 16;
        self.stream
            .launch(
                &self.kernels.bf16_logits_softcap_top16_s1,
                LaunchConfig::new([l as u32, top16_splits, 1], [256, 1, 1], 0),
                &[
                    self.scratch.lm_bf16.as_arg(),
                    df.d_top_part_ids.as_arg(),
                    df.d_top_part_vals.as_arg(),
                    KernelArg::from(1i32),
                    KernelArg::from(l as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(LM_HEAD_MARLIN_N as i32),
                    KernelArg::from(top16_splits as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        let df_raw_logits = std::env::var("MUSE_DFLASH_RAW_LOGITS").ok().as_deref() != Some("0");
        let (df_mult, df_cap) = if df_raw_logits {
            (1.0f32, 0.0f32)
        } else {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        };
        self.stream
            .launch(
                &self.kernels.bf16_logits_softcap_top16_s2,
                LaunchConfig::one_dimensional(l as u32, 32),
                &[
                    df.d_top_part_ids.as_arg(),
                    df.d_top_part_vals.as_arg(),
                    df.d_top_ids.as_arg(),
                    df.d_top_vals.as_arg(),
                    KernelArg::from(l as i32),
                    KernelArg::from(top16_splits as i32),
                    KernelArg::from(df_mult),
                    KernelArg::from(df_cap),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 6. CandidateSelector: `u = h_pred[1..16] @ hidden_projection^T` (`[15, 256]`)
        //    Note: offset pointer `df.d_norm` by `h` elements (row 1..16) -> copy rows 1..16 to `df.d_conv_in` (0.2 MB, 1 µs)
        self.stream
            .copy_device_range(&df.d_norm, h, &df.d_conv_in, 0, l * h)
            .map_err(|e| e.to_string())?;
        self.blas
            .gemm_bf16(
                &self.stream,
                &self.scratch.blas_ws,
                &df.d_conv_in,
                &df.cand_hidden_proj,
                &df.d_cand_u,
                l as u32,
                df.cfg.selector_rank as u32,
                h as u32,
            )
            .map_err(|e| e.to_string())?;

        // 7. Compute `[15, 16, 16]` bilinear transition lattice scores & walk greedy path into `df.d_block_ids`
        self.stream
            .launch(
                &self.kernels.dflash_cand_scores,
                LaunchConfig::new([l as u32, df.cfg.selector_top_k as u32, 1], [256, 1, 1], 0),
                &[
                    df.d_cand_u.as_arg(),
                    df.cand_pred_cb.as_arg(),
                    df.cand_succ_cb.as_arg(),
                    df.d_top_ids.as_arg(),
                    df.d_top_vals.as_arg(),
                    df.d_anchor_id.as_arg(),
                    df.d_cand_scores.as_arg(),
                    KernelArg::from(l as i32),
                    KernelArg::from(df.cfg.selector_top_k as i32),
                    KernelArg::from(df.cfg.selector_rank as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        self.stream
            .launch(
                &self.kernels.dflash_cand_walk_greedy,
                LaunchConfig::one_dimensional(1, 32),
                &[
                    df.d_cand_scores.as_arg(),
                    df.d_top_ids.as_arg(),
                    df.d_anchor_id.as_arg(),
                    df.d_block_ids.as_arg(),
                    KernelArg::from(l as i32),
                    KernelArg::from(df.cfg.selector_top_k as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        Ok(())
    }

    fn enqueue_top64(&self, m: usize) -> Result<(), String> {
        self.stream
            .launch(
                &self.kernels.bf16_logits_softcap_top64_s1,
                LaunchConfig::new([m as u32, TOP64_SPLITS, 1], [256, 1, 1], 0),
                &[
                    self.scratch.lm_bf16.as_arg(),
                    self.scratch.top64_part_ids.as_arg(),
                    self.scratch.top64_part_vals.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(LM_HEAD_MARLIN_N as i32),
                    KernelArg::from(TOP64_SPLITS as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.bf16_logits_softcap_top64_s2,
                LaunchConfig::one_dimensional(m as u32, 32),
                &[
                    self.scratch.top64_part_ids.as_arg(),
                    self.scratch.top64_part_vals.as_arg(),
                    self.scratch.d_top64_ids.as_arg(),
                    self.scratch.d_top64_vals.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(TOP64_SPLITS as i32),
                    KernelArg::from(self.cfg.output_multiplier),
                    KernelArg::from(self.cfg.final_logit_softcapping),
                ],
            )
            .map_err(|e| e.to_string())
    }

    fn enqueue_greedy_argmax(&self, m: usize) -> Result<(), String> {
        let splits: u32 = if m == 1 {
            self.sm_count.min(126).max(1)
        } else {
            16u32
        };
        self.stream
            .launch(
                &self.kernels.bf16_logits_argmax_s1,
                LaunchConfig::new([m as u32, splits, 1], [128, 1, 1], 0),
                &[
                    self.scratch.lm_bf16.as_arg(),
                    self.scratch.part_val.as_arg(),
                    self.scratch.part_idx.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(LM_HEAD_MARLIN_N as i32),
                    KernelArg::from(splits as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.bf16_logits_argmax_s2,
                LaunchConfig::one_dimensional(m as u32, 128),
                &[
                    self.scratch.part_val.as_arg(),
                    self.scratch.part_idx.as_arg(),
                    self.scratch.d_argmax.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(splits as i32),
                ],
            )
            .map_err(|e| e.to_string())
    }

    fn ensure_m1_greedy_graph(&mut self) -> Result<(), String> {
        if self.graph_m1_greedy.is_some() {
            return Ok(());
        }
        self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
        let res = (|| -> Result<(), String> {
            self.enqueue_target_decode_backbone(&self.scratch.d_ids, 1, false)?;
            // Use ZERO_LOCK_DP Marlin `lm_head` + 2-stage split-V BF16 argmax (126 CTAs -> ~6 us):
            // guarantees 100% bit-exact greedy parity `k=0 == k=15`!
            self.launch_lm_head(&self.scratch.norm_buf, 1)?;
            self.enqueue_greedy_argmax(1)?;
            Ok(())
        })();
        let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
        res?;
        let exec = graph.instantiate().map_err(|e| e.to_string())?;
        self.graph_m1_greedy = Some(exec);
        Ok(())
    }

    fn ensure_m1_top64_graph(&mut self) -> Result<(), String> {
        if self.graph_m1_top64.is_some() {
            return Ok(());
        }
        self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
        let res = (|| -> Result<(), String> {
            self.enqueue_target_decode_backbone(&self.scratch.d_ids, 1, false)?;
            self.launch_lm_head(&self.scratch.norm_buf, 1)?;
            self.enqueue_top64(1)?;
            Ok(())
        })();
        let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
        res?;
        self.graph_m1_top64 = Some(graph.instantiate().map_err(|e| e.to_string())?);
        Ok(())
    }

    fn ensure_m16_dflash_top64_graphs(&mut self) -> Result<(), String> {
        self.ensure_m16_dflash_graphs()?;
        if self.graph_m16_verify_top64.is_none() {
            self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let res = (|| -> Result<(), String> {
                let b = DFLASH2_BLOCK_SIZE;
                let df = self.dflash.as_ref().unwrap();
                self.enqueue_target_decode_backbone(&df.d_block_ids, b, true)?;
                self.launch_lm_head(&self.scratch.norm_buf, b)?;
                self.enqueue_top64(b)?;
                Ok(())
            })();
            let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
            res?;
            self.graph_m16_verify_top64 = Some(graph.instantiate().map_err(|e| e.to_string())?);
        }
        Ok(())
    }

    fn ensure_m16_dflash_graphs(&mut self) -> Result<(), String> {
        if self.graph_m16_verify_greedy.is_none() {
            if self.dflash.is_none() {
                return Err("DFlash-2 not loaded".to_owned());
            }
            self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let res = (|| -> Result<(), String> {
                let b = DFLASH2_BLOCK_SIZE;
                let df = self.dflash.as_ref().unwrap();
                self.enqueue_target_decode_backbone(&df.d_block_ids, b, true)?;
                self.launch_lm_head(&self.scratch.norm_buf, b)?;
                self.enqueue_greedy_argmax(b)?;
                Ok(())
            })();
            let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
            res?;
            self.graph_m16_verify_greedy = Some(graph.instantiate().map_err(|e| e.to_string())?);
        }

        if self.graph_m16_draft_greedy.is_none() {
            // Prewarm cuBLASLt plans used inside DFlash-2 draft graph ONCE right before capture!
            if let Some(ref df) = self.dflash {
                let b = DFLASH2_BLOCK_SIZE;
                let l = b - 1;
                let h = df.cfg.hidden_size;
                let conv_out_dim = 4 * (h / df.cfg.conv_group_size);
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &df.d_norm,
                        &df.layers[0].attn_conv.kernel_projection,
                        &df.d_conv_delta,
                        b as u32,
                        conv_out_dim as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &df.d_conv_in,
                        &df.cand_hidden_proj,
                        &df.d_cand_u,
                        l as u32,
                        df.cfg.selector_rank as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
            }
            self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let res = self.enqueue_dflash_draft_greedy();
            let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
            res?;
            self.graph_m16_draft_greedy = Some(graph.instantiate().map_err(|e| e.to_string())?);
        }

        if self.graph_dflash_commit_m8.is_none() {
            self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let res = self.enqueue_dflash_commit_fixed(8);
            let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
            res?;
            self.graph_dflash_commit_m8 = Some(graph.instantiate().map_err(|e| e.to_string())?);
        }

        if self.graph_dflash_commit_m16.is_none() {
            self.stream.begin_capture(CaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let res = self.enqueue_dflash_commit_fixed(16);
            let graph = self.stream.end_capture().map_err(|e| e.to_string())?;
            res?;
            self.graph_dflash_commit_m16 = Some(graph.instantiate().map_err(|e| e.to_string())?);
        }
        Ok(())
    }

    fn prefill_gemm_m(&self, m: usize, n: u32, k: u32) -> u32 {
        select_prefill_gemm_m(m, self.max_prefill_chunk, |cand_m| {
            self.tuned_shapes.contains(&(cand_m, n, k))
        })
    }

    /// Prefills one chunk `[pos_base .. pos_base + m]` (1..=max_prefill_chunk) with either:
    /// - Direct Marlin NVFP4 fast path (`m <= 16`, no vision scatter, full-chunk or no DFlash commit)
    ///   cutting short-prompt & multi-turn prefix-cache TTFT by ~3.5× (zero BF16 weight dequant!); or
    /// - 2-stream overlapped NVFP4 dequant (or 80 GiB resident BF16 Gate/Up!) + `cuBLASLt` BF16 TC
    ///   + SM80 FA2-v2 + precomputed RoPE + final-layer intermediate-chunk pruning.
    /// Returns the logits-ready final-norm hidden vector in `scratch.sub_out[0]` when `is_last_chunk`.
    fn prefill_chunk(
        &self,
        ids: &[i32],
        pos_base: usize,
        vis_chunk_embeds: Option<(&DeviceBuffer<'ctx, u16>, &[i32])>,
        commit_dflash_tail: Option<usize>,
        is_last_chunk: bool,
    ) -> Result<(), String> {
        let m = ids.len();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let d = self.cfg.head_dim;
        let q_dim = hq * d;
        let attn_scale = self.cfg.qk_scale_factor / (d as f32).sqrt();

        self.stream.copy_from_host_slice_at_async(ids, &self.scratch.d_ids, 0).map_err(|e| e.to_string())?;
        self.stream.copy_from_host_slice_at_async(&[pos_base as i32], &self.scratch.d_pos, 0).map_err(|e| e.to_string())?;

        // Marlin short-prefill fast path for tiny prompts & multi-turn prefix-cache tails (`m <= 16`).
        if !self.is_puli
            && m <= DFLASH2_BLOCK_SIZE
            && vis_chunk_embeds.is_none()
            && commit_dflash_tail.is_none_or(|t| t == m)
        {
            let capture_taps = commit_dflash_tail.is_some() && self.dflash.is_some();
            self.enqueue_target_decode_backbone(&self.scratch.d_ids, m, capture_taps)?;
            self.stream
                .copy_device_range(&self.scratch.norm_buf, (m - 1) * h, &self.scratch.sub_out, 0, h)
                .map_err(|e| e.to_string())?;
            if let Some(tail) = commit_dflash_tail
                && tail > 0
            {
                self.commit_dflash_ctx(pos_base, tail, false)?;
            }
            return Ok(());
        }

        let m_qkvg = self.prefill_gemm_m(m, (2 * q_dim + 2 * hkv * d) as u32, h as u32);
        let m_o = self.prefill_gemm_m(m, h as u32, q_dim as u32);
        let m_gu = self.prefill_gemm_m(m, inter as u32, h as u32);
        let m_dn = self.prefill_gemm_m(m, h as u32, inter as u32);

        // 1. Text embedding lookup + weightless RMSNorm
        self.launch_embed_lookup(&self.scratch.d_ids, &self.scratch.residual, m, true)?;

        // 2. Scatter vision embeddings if any `<|patch|>` tokens fall inside this chunk
        if let Some((vis_buf, rel_positions)) = vis_chunk_embeds
            && !rel_positions.is_empty()
        {
            self.stream
                .copy_from_host_slice_at_async(rel_positions, &self.scratch.d_vis_rel, 0)
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.scatter_vision,
                    LaunchConfig::one_dimensional(rel_positions.len() as u32, 256),
                    &[
                        vis_buf.as_arg(),
                        self.scratch.d_vis_rel.as_arg(),
                        self.scratch.residual.as_arg(),
                        KernelArg::from(rel_positions.len() as i32),
                        KernelArg::from(h as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }

        // Layer 0 pre-norm
        self.stream
            .launch(
                &self.kernels.gemma_rmsnorm,
                LaunchConfig::one_dimensional(m as u32, 256),
                &[
                    self.scratch.residual.as_arg(),
                    self.layers[0].input_ln.as_arg(),
                    self.scratch.norm_buf.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(self.cfg.rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let capture_taps = commit_dflash_tail.is_some() && self.dflash.is_some();
        let tap_ids: &[usize] = self
            .dflash
            .as_ref()
            .map_or(&[], |df| df.cfg.target_layer_ids.as_slice());
        let base_rope_theta = self.layers[0].rope_theta;
        self.stream
            .launch(
                &self.kernels.precompute_rope_cos_sin,
                LaunchConfig::new([m as u32, 1, 1], [(d / 2) as u32, 1, 1], 0),
                &[
                    self.scratch.rope_tbl.as_arg(),
                    self.scratch.d_pos.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(base_rope_theta),
                ],
            )
            .map_err(|e| format!("prefill precompute_rope_cos_sin: {e}"))?;

        let all_resident = matches!(self.layers[0].qkvg_pre, PrefillWeight::ResidentBf16(_))
            && matches!(self.layers[0].o_proj_pre, PrefillWeight::ResidentBf16(_))
            && matches!(self.layers[0].mlp_gate_pre, PrefillWeight::ResidentBf16(_))
            && matches!(self.layers[0].mlp_up_pre, PrefillWeight::ResidentBf16(_))
            && matches!(self.layers[0].mlp_down_pre, PrefillWeight::ResidentBf16(_));

        // Start overlapped dequant of L0.qkvg only when not 100% resident BF16.
        if !all_resident {
            let PrefillWeight::Raw(ref q0_raw) = self.layers[0].qkvg_pre else {
                return Err("inconsistent PrefillWeight mode on L0.qkvg".to_owned());
            };
            self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
            self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
            self.launch_dequant_on(&self.deq_stream, q0_raw, &self.scratch.dequant_a)?;
            self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
        }

        // Double-buffer helper: alternate dequant_a / dequant_b only when dequantizing on the fly.
        let mut cur_is_a = true;

        for (i, layer) in self.layers.iter().enumerate() {
            let skip_tail_after_kv = i + 1 == self.layers.len() && !is_last_chunk && !capture_taps;
            if all_resident {
                let PrefillWeight::ResidentBf16(ref qkvg_w) = layer.qkvg_pre else {
                    return Err("expected resident BF16 qkvg".to_owned());
                };
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.norm_buf,
                        qkvg_w,
                        &self.scratch.qkvg,
                        m_qkvg,
                        layer.qkvg_out_dim as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                // Wait for current QKVG dequant; wait for prior layer's mlp_down GEMM to release `o_w`!
                self.stream.wait_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                let (qkvg_w, o_w) = if cur_is_a {
                    (&self.scratch.dequant_a, &self.scratch.dequant_b)
                } else {
                    (&self.scratch.dequant_b, &self.scratch.dequant_a)
                };
                if !skip_tail_after_kv {
                    let PrefillWeight::Raw(ref o_raw) = layer.o_proj_pre else {
                        return Err("inconsistent PrefillWeight mode on o_proj".to_owned());
                    };
                    self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                    self.launch_dequant_on(&self.deq_stream, o_raw, o_w)?;
                    self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                }

                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.norm_buf,
                        qkvg_w,
                        &self.scratch.qkvg,
                        m_qkvg,
                        layer.qkvg_out_dim as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                cur_is_a = !cur_is_a;
            }

            // QK-Norm + RoPE (vectorized half-warp uint4 v2 for both SWA and Full layers when D==128!) + KV write
            let is_local = i32::from(layer.kind == MuseLayerKind::SlidingAttention);
            let use_rope_tbl = is_local == 0 || (layer.rope_theta - base_rope_theta).abs() < 1e-3;
            if use_rope_tbl && d == 128 {
                self.stream
                    .launch(
                        &self.kernels.qk_norm_rope_kv_write_tbl_v2,
                        LaunchConfig::new([m as u32, (hq + hkv).div_ceil(8) as u32, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.qkvg.as_arg(),
                            self.scratch.q_buf.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            self.scratch.rope_tbl.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(is_local),
                            KernelArg::from(layer.kv_ring_len as i32),
                            KernelArg::from(self.cfg.rms_norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else if use_rope_tbl {
                self.stream
                    .launch(
                        &self.kernels.qk_norm_rope_kv_write_tbl,
                        LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.qkvg.as_arg(),
                            self.scratch.q_buf.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            self.scratch.rope_tbl.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(is_local),
                            KernelArg::from(layer.kv_ring_len as i32),
                            KernelArg::from(self.cfg.rms_norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                self.stream
                    .launch(
                        &self.kernels.qk_norm_rope_kv_write,
                        LaunchConfig::new([m as u32, (hq + hkv) as u32, 1], [128, 1, 1], 0),
                        &[
                            self.scratch.qkvg.as_arg(),
                            self.scratch.q_buf.as_arg(),
                            self.scratch.gate_buf.as_arg(),
                            layer.k_cache.as_arg(),
                            layer.v_cache.as_arg(),
                            self.scratch.d_pos.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(hq as i32),
                            KernelArg::from(hkv as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(is_local),
                            KernelArg::from(layer.rope_theta),
                            KernelArg::from(layer.kv_ring_len as i32),
                            KernelArg::from(self.cfg.rms_norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            if skip_tail_after_kv {
                break;
            }

            // FlashAttention-2 v2 (64x64 cp.async.cg, ex2.approx+FMA, reversed causal head-grouped grid)
            let sw = if is_local != 0 {
                self.cfg.sliding_window as i32
            } else {
                0i32
            };
            self.stream
                .launch(
                    &self.kernels.gqa_gated_prefill_v2,
                    LaunchConfig::new([hq as u32, m.div_ceil(64) as u32, 1], [128, 1, 1], 0),
                    &[
                        self.scratch.q_buf.as_arg(),
                        layer.k_cache.as_arg(),
                        layer.v_cache.as_arg(),
                        self.scratch.gate_buf.as_arg(),
                        self.scratch.attn_out.as_arg(),
                        KernelArg::from(pos_base as i32),
                        KernelArg::from(m as i32),
                        KernelArg::from(hq as i32),
                        KernelArg::from(hkv as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(attn_scale),
                        KernelArg::from(sw),
                        KernelArg::from(layer.kv_ring_len as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            if all_resident {
                let (
                    PrefillWeight::ResidentBf16(o_bf16),
                    PrefillWeight::ResidentBf16(gate_bf16),
                    PrefillWeight::ResidentBf16(up_bf16),
                    PrefillWeight::ResidentBf16(down_bf16),
                ) = (
                    &layer.o_proj_pre,
                    &layer.mlp_gate_pre,
                    &layer.mlp_up_pre,
                    &layer.mlp_down_pre,
                )
                else {
                    return Err("expected resident BF16 weights".to_owned());
                };
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.attn_out,
                        o_bf16,
                        &self.scratch.sub_out,
                        m_o,
                        h as u32,
                        q_dim as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(m as u32, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_attn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            layer.pre_ffn_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(1i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.norm_buf,
                        gate_bf16,
                        &self.scratch.mlp_gate,
                        m_gu,
                        inter as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.norm_buf,
                        up_bf16,
                        &self.scratch.mlp_up,
                        m_gu,
                        inter as u32,
                        h as u32,
                    )
                    .map_err(|e| e.to_string())?;
                let sw_grid = muse_persistent_grid_16((m * inter).div_ceil(256), self.sm_count);
                self.stream
                    .launch(
                        &self.kernels.swiglu_bf16,
                        LaunchConfig::one_dimensional(sw_grid, 256),
                        &[
                            self.scratch.mlp_gate.as_arg(),
                            self.scratch.mlp_up.as_arg(),
                            self.scratch.mlp_gate.as_arg(),
                            KernelArg::from((m * inter) as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.mlp_gate,
                        down_bf16,
                        &self.scratch.sub_out,
                        m_dn,
                        h as u32,
                        inter as u32,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                // Wait for O dequant; if Gate/Up are resident BF16, directly pre-dequant Down during O/Gate/Up!
                let PrefillWeight::Raw(ref down_raw) = layer.mlp_down_pre else {
                    return Err("inconsistent PrefillWeight mode on mlp_down".to_owned());
                };
                self.stream.wait_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                let (o_cur, next_deq_buf) = if cur_is_a {
                    (&self.scratch.dequant_a, &self.scratch.dequant_b)
                } else {
                    (&self.scratch.dequant_b, &self.scratch.dequant_a)
                };
                match (&layer.mlp_gate_pre, &layer.mlp_up_pre) {
                    (PrefillWeight::ResidentBf16(gate_bf16), PrefillWeight::ResidentBf16(up_bf16)) => {
                        self.launch_dequant_on(&self.deq_stream, down_raw, next_deq_buf)?;
                        self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;

                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.attn_out,
                                o_cur,
                                &self.scratch.sub_out,
                                m_o,
                                h as u32,
                                q_dim as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        cur_is_a = !cur_is_a;

                        self.stream
                            .launch(
                                &self.kernels.post_norm_res_pre_norm,
                                LaunchConfig::one_dimensional(m as u32, 512),
                                &[
                                    self.scratch.sub_out.as_arg(),
                                    layer.post_attn_ln.as_arg(),
                                    self.scratch.residual.as_arg(),
                                    layer.pre_ffn_ln.as_arg(),
                                    self.scratch.norm_buf.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(h as i32),
                                    KernelArg::from(self.cfg.post_norm_eps),
                                    KernelArg::from(self.cfg.rms_norm_eps),
                                    KernelArg::from(1i32),
                                ],
                            )
                            .map_err(|e| e.to_string())?;

                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.norm_buf,
                                gate_bf16,
                                &self.scratch.mlp_gate,
                                m_gu,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.norm_buf,
                                up_bf16,
                                &self.scratch.mlp_up,
                                m_gu,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    (PrefillWeight::Raw(gate_raw), PrefillWeight::Raw(up_raw)) => {
                        self.launch_dequant_on(&self.deq_stream, gate_raw, next_deq_buf)?;
                        self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;

                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.attn_out,
                                o_cur,
                                &self.scratch.sub_out,
                                m_o,
                                h as u32,
                                q_dim as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        cur_is_a = !cur_is_a;

                        self.stream
                            .launch(
                                &self.kernels.post_norm_res_pre_norm,
                                LaunchConfig::one_dimensional(m as u32, 512),
                                &[
                                    self.scratch.sub_out.as_arg(),
                                    layer.post_attn_ln.as_arg(),
                                    self.scratch.residual.as_arg(),
                                    layer.pre_ffn_ln.as_arg(),
                                    self.scratch.norm_buf.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(h as i32),
                                    KernelArg::from(self.cfg.post_norm_eps),
                                    KernelArg::from(self.cfg.rms_norm_eps),
                                    KernelArg::from(1i32),
                                ],
                            )
                            .map_err(|e| e.to_string())?;

                        self.stream.wait_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                        self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        let (gate_cur, up_next) = if cur_is_a {
                            (&self.scratch.dequant_a, &self.scratch.dequant_b)
                        } else {
                            (&self.scratch.dequant_b, &self.scratch.dequant_a)
                        };
                        self.launch_dequant_on(&self.deq_stream, up_raw, up_next)?;
                        self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;

                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.norm_buf,
                                gate_cur,
                                &self.scratch.mlp_gate,
                                m_gu,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        cur_is_a = !cur_is_a;

                        self.stream.wait_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                        self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        let (up_cur, down_next) = if cur_is_a {
                            (&self.scratch.dequant_a, &self.scratch.dequant_b)
                        } else {
                            (&self.scratch.dequant_b, &self.scratch.dequant_a)
                        };
                        self.launch_dequant_on(&self.deq_stream, down_raw, down_next)?;
                        self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;

                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.norm_buf,
                                up_cur,
                                &self.scratch.mlp_up,
                                m_gu,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                        cur_is_a = !cur_is_a;
                    }
                    _ => return Err("inconsistent PrefillWeight mode on gate/up".to_owned()),
                }

                // SwiGLU
                let sw_grid = muse_persistent_grid_16((m * inter).div_ceil(256), self.sm_count);
                self.stream
                    .launch(
                        &self.kernels.swiglu_bf16,
                        LaunchConfig::one_dimensional(sw_grid, 256),
                        &[
                            self.scratch.mlp_gate.as_arg(),
                            self.scratch.mlp_up.as_arg(),
                            self.scratch.mlp_gate.as_arg(),
                            KernelArg::from((m * inter) as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;

                // MLP down_proj GEMM while dequantizing next layer's QKVG (if i+1 < 52)
                self.stream.wait_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                self.deq_stream.wait_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                let (down_cur, next_qkvg) = if cur_is_a {
                    (&self.scratch.dequant_a, &self.scratch.dequant_b)
                } else {
                    (&self.scratch.dequant_b, &self.scratch.dequant_a)
                };
                if i + 1 < self.layers.len() {
                    let PrefillWeight::Raw(ref next_q_raw) = self.layers[i + 1].qkvg_pre else {
                        return Err("inconsistent PrefillWeight mode on next qkvg".to_owned());
                    };
                    self.launch_dequant_on(&self.deq_stream, next_q_raw, next_qkvg)?;
                    self.deq_stream.record_sync_event(&self.ev_deq_done).map_err(|e| e.to_string())?;
                }
                self.blas
                    .gemm_bf16(
                        &self.stream,
                        &self.scratch.blas_ws,
                        &self.scratch.mlp_gate,
                        down_cur,
                        &self.scratch.sub_out,
                        m_dn,
                        h as u32,
                        inter as u32,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream.record_sync_event(&self.ev_gemm_done).map_err(|e| e.to_string())?;
                cur_is_a = !cur_is_a;
            }

            // Post-FFN norm + residual add + tap capture + next pre-norm
            let tap_shift: usize = std::env::var("MUSE_TAP_SHIFT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let tap_pos = if capture_taps {
                tap_ids.iter().position(|&id| id.saturating_sub(tap_shift) == i)
            } else {
                None
            };
            if let Some(t_idx) = tap_pos {
                self.stream
                    .launch(
                        &self.kernels.post_norm_residual_add,
                        LaunchConfig::one_dimensional(m as u32, 256),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_ffn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                if let Some(ref df) = self.dflash {
                    let tail = commit_dflash_tail.unwrap_or(m);
                    let start_row = m - tail;
                    self.stream
                        .copy_device_range(
                            &self.scratch.residual,
                            start_row * h,
                            &df.tap_bufs[t_idx],
                            0,
                            tail * h,
                        )
                        .map_err(|e| e.to_string())?;
                }
                if i + 1 < self.layers.len() {
                    self.stream
                        .launch(
                            &self.kernels.gemma_rmsnorm,
                            LaunchConfig::one_dimensional(m as u32, 256),
                            &[
                                self.scratch.residual.as_arg(),
                                self.layers[i + 1].input_ln.as_arg(),
                                self.scratch.norm_buf.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(h as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                } else {
                    self.stream
                        .launch(
                            &self.kernels.plain_rmsnorm,
                            LaunchConfig::one_dimensional(m as u32, 256),
                            &[
                                self.scratch.residual.as_arg(),
                                self.final_norm.as_arg(),
                                self.scratch.norm_buf.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(h as i32),
                                KernelArg::from(self.cfg.rms_norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }
            } else if i + 1 < self.layers.len() {
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(m as u32, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_ffn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            self.layers[i + 1].input_ln.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(1i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                self.stream
                    .launch(
                        &self.kernels.post_norm_res_pre_norm,
                        LaunchConfig::one_dimensional(m as u32, 512),
                        &[
                            self.scratch.sub_out.as_arg(),
                            layer.post_ffn_ln.as_arg(),
                            self.scratch.residual.as_arg(),
                            self.final_norm.as_arg(),
                            self.scratch.norm_buf.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(self.cfg.post_norm_eps),
                            KernelArg::from(self.cfg.rms_norm_eps),
                            KernelArg::from(0i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
        }

        if is_last_chunk {
            // Copy last token's final-normed hidden state to row 0 of `scratch.sub_out` for lm_head
            self.stream
                .copy_device_range(&self.scratch.norm_buf, (m - 1) * h, &self.scratch.sub_out, 0, h)
                .map_err(|e| e.to_string())?;
        }

        // If committing DFlash-2 context for this chunk, do it now!
        if let Some(tail) = commit_dflash_tail
            && tail > 0
        {
            self.commit_dflash_ctx(pos_base + (m - tail), tail, false)?;
        }
        Ok(())
    }

    /// Computes exact next token from row 0 of `hidden_row` `[1, H]` (`greedy` or `sampled`).
    fn sample_from_hidden_row(
        &self,
        hidden_row: &DeviceBuffer<'ctx, u16>,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<i32, String> {
        if temperature <= 0.0 {
            self.launch_lm_head(hidden_row, 1)?;
            self.enqueue_greedy_argmax(1)?;
            self.stream
                .copy_to_host_range_len_async(&self.scratch.d_argmax, 0, &self.scratch.h_argmax, 1)
                .map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            return Ok(self.scratch.h_argmax.as_slice().map_err(|e| e.to_string())?[0]);
        }

        // Fast GPU top-64 path (`512 B` D2H instead of `808 KB` full-vocab FP32 logits)
        if top_k > 0 && top_k <= TOP64_K {
            self.launch_lm_head(hidden_row, 1)?;
            self.enqueue_top64(1)?;
            self.stream
                .copy_to_host_range_len_async(&self.scratch.d_top64_ids, 0, &self.scratch.h_top64_ids, TOP64_K)
                .map_err(|e| e.to_string())?;
            self.stream
                .copy_to_host_range_len_async(&self.scratch.d_top64_vals, 0, &self.scratch.h_top64_vals, TOP64_K)
                .map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let ids = self.scratch.h_top64_ids.as_slice().map_err(|e| e.to_string())?;
            let vals = self.scratch.h_top64_vals.as_slice().map_err(|e| e.to_string())?;
            let probs = build_top64_probs(&ids[..TOP64_K], &vals[..TOP64_K], temperature, top_p, top_k);
            return Ok(sample_from_probs(&probs, rng_state));
        }

        // Full-vocab sampled path (`top_k == 0` or `top_k > 64`): softcap FP32 logits -> host sample
        self.launch_lm_head(hidden_row, 1)?;
        self.stream
            .launch(
                &self.kernels.bf16_logits_softcap_and_argmax,
                LaunchConfig::one_dimensional(1, 512),
                &[
                    self.scratch.lm_bf16.as_arg(),
                    self.scratch.logits_f32.as_arg(),
                    self.scratch.d_argmax.as_arg(),
                    KernelArg::from(1i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(LM_HEAD_MARLIN_N as i32),
                    KernelArg::from(self.cfg.output_multiplier),
                    KernelArg::from(self.cfg.final_logit_softcapping),
                    KernelArg::from(1i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .copy_to_host_range_len_async(&self.scratch.logits_f32, 0, &self.scratch.h_logits, self.cfg.vocab_size)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(sample_topk_topp(
            self.scratch.h_logits.as_slice().map_err(|e| e.to_string())?,
            temperature,
            top_p,
            top_k,
            rng_state,
        ))
    }

    pub fn generate(&mut self, req: &GenerateRequest) -> Result<(Vec<i32>, GenerateStats), String> {
        self.generate_streaming(req, None, |_| true)
    }

    pub fn generate_streaming<F>(
        &mut self,
        req: &GenerateRequest,
        cancel: Option<&AtomicBool>,
        mut on_tokens: F,
    ) -> Result<(Vec<i32>, GenerateStats), String>
    where
        F: FnMut(&[i32]) -> bool,
    {
        let res = self.generate_streaming_inner(req, cancel, &mut on_tokens);
        if res.is_err() {
            self.prefix.clear();
        }
        res
    }

    fn generate_streaming_inner<F>(
        &mut self,
        req: &GenerateRequest,
        cancel: Option<&AtomicBool>,
        on_tokens: &mut F,
    ) -> Result<(Vec<i32>, GenerateStats), String>
    where
        F: FnMut(&[i32]) -> bool,
    {
        let prompt_len = req.prompt_ids.len();
        if prompt_len == 0 {
            return Err("empty prompt".to_owned());
        }
        if req.max_tokens == 0 {
            return Err("max_tokens must be >= 1".to_owned());
        }
        if prompt_len + req.max_tokens > self.max_context {
            return Err(format!(
                "prompt ({prompt_len}) + max_tokens ({}) exceeds max_context ({})",
                req.max_tokens, self.max_context
            ));
        }
        let vocab_i32 = self.cfg.vocab_size as i32;
        if let Some((idx, &tok)) = req
            .prompt_ids
            .iter()
            .enumerate()
            .find(|&(_, &t)| t < 0 || t >= vocab_i32)
        {
            return Err(format!(
                "prompt token {tok} at position {idx} out of vocab bounds [0, {vocab_i32})"
            ));
        }

        let is_greedy = req.temperature <= 0.0;
        let use_top64_sampling = !is_greedy && req.top_k > 0 && req.top_k <= TOP64_K;
        let use_dflash =
            req.use_dflash2 && self.dflash.is_some() && (is_greedy || use_top64_sampling);
        let dflash_win = self.dflash.as_ref().map_or(0, |d| d.cfg.sliding_window);
        let (new_image_sigs, image_ranges) =
            build_image_sigs_and_ranges(&req.images, &req.patch_positions);

        let reuse_len = if std::env::var("MUSE_DISABLE_PREFIX_CACHE").is_ok() {
            0
        } else {
            self.prefix.compute_reuse_len(
                &req.prompt_ids,
                &new_image_sigs,
                &image_ranges,
                self.max_prefill_chunk,
                use_dflash,
                dflash_win,
            )
        };

        // 1. Encode only images whose patches lie at or after `reuse_len` (0 ms on cached prefix images!)
        let t_vis = Instant::now();
        let mut active_vis_embeds: Vec<(usize, usize, DeviceBuffer<'ctx, u16>)> = Vec::new();
        if !req.images.is_empty() {
            let vis_enc = self
                .vision
                .as_ref()
                .ok_or_else(|| "request includes images but vision encoder was not loaded".to_owned())?;
            let total_vis_toks: usize = req.images.iter().map(|im| im.num_tokens).sum();
            if total_vis_toks != req.patch_positions.len() {
                return Err(format!(
                    "vision token count mismatch: {} vs {} patch_positions",
                    total_vis_toks,
                    req.patch_positions.len()
                ));
            }
            let mut cursor = 0usize;
            for img in &req.images {
                let start_idx = cursor;
                let end_idx = cursor + img.num_tokens;
                cursor = end_idx;
                let first_pos = req.patch_positions[start_idx] as usize;
                let last_pos = req.patch_positions[end_idx - 1] as usize;
                if last_pos < reuse_len {
                    continue;
                }
                let _ = first_pos;
                let emb = vis_enc.encode_image(
                    self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.blas,
                    &self.scratch.blas_ws,
                    img,
                )?;
                active_vis_embeds.push((start_idx, end_idx, emb));
            }
            if !active_vis_embeds.is_empty() {
                self.stream.synchronize().map_err(|e| e.to_string())?;
            }
        }
        let vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

        // Build contiguous combined device buffer for active (non-cached) vision tokens if needed.
        let (all_vis_embeds, active_patch_positions): (Option<DeviceBuffer<'ctx, u16>>, Vec<i32>) =
            if !active_vis_embeds.is_empty() {
                let h = self.cfg.hidden_size;
                let total_active: usize = active_vis_embeds.iter().map(|(s, e, _)| e - s).sum();
                let combined = self.ctx.allocate::<u16>(total_active * h).map_err(|e| e.to_string())?;
                let mut rel_patches = Vec::with_capacity(total_active);
                let mut offset = 0usize;
                for (s, e, emb) in &active_vis_embeds {
                    let cnt = e - s;
                    self.stream
                        .copy_device_range(emb, 0, &combined, offset, cnt * h)
                        .map_err(|e| e.to_string())?;
                    rel_patches.extend_from_slice(&req.patch_positions[*s..*e]);
                    offset += cnt * h;
                }
                (Some(combined), rel_patches)
            } else {
                (None, Vec::new())
            };

        // 2. Chunked prefill over `[reuse_len .. prompt_len)`
        let t_pre = Instant::now();
        let dflash_commit_start = prompt_len.saturating_sub(dflash_win);

        if reuse_len == 0 {
            self.prefix.clear();
        } else {
            self.prefix.tokens.truncate(reuse_len);
            self.prefix.image_sigs.retain(|&(p, _)| p < reuse_len);
            self.prefix.target_valid_len = reuse_len;
            // Always truncate DFlash-2 valid end on branch divergence (even on k=0 runs)!
            self.prefix.dflash_valid_end = self.prefix.dflash_valid_end.min(reuse_len);
            if self.prefix.dflash_valid_start > self.prefix.dflash_valid_end {
                self.prefix.dflash_valid_start = self.prefix.dflash_valid_end;
            }
        }

        // Chunked 16-token Marlin short-prefill fast path when uncached tail <= 80 text tokens!
        let short_marlin_tail = prompt_len - reuse_len <= 80 && active_patch_positions.is_empty();
        let mut pos = reuse_len;
        let mut vis_cursor = 0usize;
        let mut _keep_vis_bufs: Vec<DeviceBuffer<'ctx, u16>> = Vec::new();
        while pos < prompt_len {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                let _ = self.deq_stream.synchronize();
                self.prefix.clear();
                return Ok((
                    Vec::new(),
                    GenerateStats {
                        prompt_tokens: prompt_len,
                        prefix_cache_hit_tokens: reuse_len,
                        vision_ms,
                        prefill_ms: t_pre.elapsed().as_secs_f64() * 1000.0,
                        decode_ms: 0.0,
                        generated_tokens: 0,
                        decode_tok_s: 0.0,
                        dflash2_rounds: 0,
                        dflash2_accepted: 0,
                        dflash2_proposed: 0,
                        finish_reason: "cancelled".to_owned(),
                    },
                ));
            }
            let step = if short_marlin_tail {
                DFLASH2_BLOCK_SIZE
            } else {
                self.max_prefill_chunk
            };
            let mut end = (pos + step).min(prompt_len);
            if short_marlin_tail && use_dflash && pos < dflash_commit_start && end > dflash_commit_start {
                end = dflash_commit_start;
            }
            let is_last_chunk = end == prompt_len;
            let chunk = &req.prompt_ids[pos..end];
            let mut rel_pos = Vec::new();
            let vis_start = vis_cursor;
            while vis_cursor < active_patch_positions.len()
                && (active_patch_positions[vis_cursor] as usize) < end
            {
                let gp = active_patch_positions[vis_cursor] as usize;
                if gp >= pos {
                    rel_pos.push((gp - pos) as i32);
                }
                vis_cursor += 1;
            }
            if !rel_pos.is_empty() {
                let full = all_vis_embeds.as_ref().unwrap();
                let h = self.cfg.hidden_size;
                let sub = self.ctx.allocate::<u16>(rel_pos.len() * h).map_err(|e| e.to_string())?;
                self.stream
                    .copy_device_range(full, vis_start * h, &sub, 0, rel_pos.len() * h)
                    .map_err(|e| e.to_string())?;
                _keep_vis_bufs.push(sub);
            }
            let vis_arg = if !rel_pos.is_empty() {
                _keep_vis_bufs.last().map(|b| (b, rel_pos.as_slice()))
            } else {
                None
            };
            let df_tail = if use_dflash && end > dflash_commit_start {
                let overlap_start = pos.max(dflash_commit_start);
                Some(end - overlap_start)
            } else {
                None
            };
            self.prefill_chunk(chunk, pos, vis_arg, df_tail, is_last_chunk)?;
            self.prefix.tokens.extend_from_slice(chunk);
            self.prefix.target_valid_len = end;
            self.prefix.target_max_written = self.prefix.target_max_written.max(end);
            if let Some(tail) = df_tail {
                let c_start = end - tail;
                if self.prefix.dflash_valid_end == c_start {
                    self.prefix.dflash_valid_end = end;
                } else {
                    self.prefix.dflash_valid_start = c_start;
                    self.prefix.dflash_valid_end = end;
                }
                self.prefix.dflash_max_written = self.prefix.dflash_max_written.max(end);
            }
            pos = end;
        }
        self.prefix.image_sigs = new_image_sigs;

        let mut rng_state = if req.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { req.seed };
        let first_tok = self.sample_from_hidden_row(
            &self.scratch.sub_out,
            req.temperature,
            req.top_p,
            req.top_k,
            &mut rng_state,
        )?;
        // Drain `deq_stream` pending resource refs (0 us stall: `stream` already synced after all waits).
        self.deq_stream.synchronize().map_err(|e| e.to_string())?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(req.max_tokens);
        generated.push(first_tok);
        let keep_going = on_tokens(&[first_tok]);
        let mut finish_reason = "length".to_owned();
        if !keep_going || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            finish_reason = "cancelled".to_owned();
            return Ok((
                generated,
                GenerateStats {
                    prompt_tokens: prompt_len,
                    prefix_cache_hit_tokens: reuse_len,
                    vision_ms,
                    prefill_ms,
                    decode_ms: 0.0,
                    generated_tokens: 1,
                    decode_tok_s: 0.0,
                    dflash2_rounds: 0,
                    dflash2_accepted: 0,
                    dflash2_proposed: 0,
                    finish_reason,
                },
            ));
        }
        if req.eos_ids.contains(&first_tok) || req.max_tokens <= 1 {
            if req.eos_ids.contains(&first_tok) {
                finish_reason = "stop".to_owned();
            }
            return Ok((
                generated,
                GenerateStats {
                    prompt_tokens: prompt_len,
                    prefix_cache_hit_tokens: reuse_len,
                    vision_ms,
                    prefill_ms,
                    decode_ms: 0.0,
                    generated_tokens: 1,
                    decode_tok_s: 0.0,
                    dflash2_rounds: 0,
                    dflash2_accepted: 0,
                    dflash2_proposed: 0,
                    finish_reason,
                },
            ));
        }

        // 3. Decode loop
        let t_dec = Instant::now();
        let mut cur_pos = prompt_len;
        let mut last_tok = first_tok;
        let mut dflash_rounds = 0usize;
        let mut dflash_accepted = 0usize;
        let mut dflash_proposed = 0usize;
        let use_graphs = self.use_cuda_graphs && req.use_cuda_graphs;
        let mut stopped = false;

        if use_dflash && is_greedy {
            let mask_id = self.dflash.as_ref().unwrap().cfg.mask_token_id;
            if use_graphs {
                self.ensure_m16_dflash_graphs()?;
            }
            while generated.len() < req.max_tokens && cur_pos + DFLASH2_BLOCK_SIZE <= self.max_context {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    finish_reason = "cancelled".to_owned();
                    stopped = true;
                    break;
                }
                dflash_rounds += 1;
                let mut init_blk = [mask_id; DFLASH2_BLOCK_SIZE];
                init_blk[0] = last_tok;
                {
                    let df = self.dflash.as_ref().unwrap();
                    self.stream.copy_from_host_slice_at_async(&init_blk, &df.d_block_ids, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[cur_pos as i32], &df.d_prefix_len, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[last_tok], &df.d_anchor_id, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[cur_pos as i32], &self.scratch.d_pos, 0).map_err(|e| e.to_string())?;
                }
                let t_r0 = Instant::now();
                if use_graphs {
                    self.stream
                        .launch_graph(self.graph_m16_draft_greedy.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                } else {
                    self.enqueue_dflash_draft_greedy()?;
                }
                let t_draft = if std::env::var("MUSE_PROFILE").is_ok() {
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    t_r0.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };
                let t_r1 = Instant::now();
                if use_graphs {
                    self.stream
                        .launch_graph(self.graph_m16_verify_greedy.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                } else {
                    let b = DFLASH2_BLOCK_SIZE;
                    let df = self.dflash.as_ref().unwrap();
                    self.enqueue_target_decode_backbone(&df.d_block_ids, b, true)?;
                    self.launch_lm_head(&self.scratch.norm_buf, b)?;
                    self.enqueue_greedy_argmax(b)?;
                }
                {
                    let df = self.dflash.as_ref().unwrap();
                    self.stream
                        .copy_to_host_range_len_async(&df.d_block_ids, 0, &self.scratch.h_block, DFLASH2_BLOCK_SIZE)
                        .map_err(|e| e.to_string())?;
                }
                self.stream
                    .copy_to_host_range_len_async(&self.scratch.d_argmax, 0, &self.scratch.h_argmax, DFLASH2_BLOCK_SIZE)
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                let t_verify = if std::env::var("MUSE_PROFILE").is_ok() {
                    t_r1.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };

                let proposed = self.scratch.h_block.as_slice().map_err(|e| e.to_string())?;
                let verified = self.scratch.h_argmax.as_slice().map_err(|e| e.to_string())?;
                dflash_proposed += DFLASH2_BLOCK_SIZE - 1;

                let mut n_match = 0usize;
                while n_match < DFLASH2_BLOCK_SIZE - 1 && proposed[n_match + 1] == verified[n_match] {
                    n_match += 1;
                }
                dflash_accepted += n_match;

                let n_commit = n_match + 1;
                self.prefix.target_max_written =
                    self.prefix.target_max_written.max(cur_pos + DFLASH2_BLOCK_SIZE);
                self.prefix.tokens.extend_from_slice(&proposed[..n_commit]);
                self.prefix.target_valid_len = cur_pos + n_commit;

                let mut round_emitted = Vec::with_capacity(n_commit);
                for &tok in &verified[..n_commit] {
                    if generated.len() >= req.max_tokens {
                        break;
                    }
                    generated.push(tok);
                    round_emitted.push(tok);
                    last_tok = tok;
                    if req.eos_ids.contains(&tok) {
                        finish_reason = "stop".to_owned();
                        stopped = true;
                        break;
                    }
                }
                if !round_emitted.is_empty() && !on_tokens(&round_emitted) {
                    finish_reason = "cancelled".to_owned();
                    stopped = true;
                }
                if stopped || generated.len() >= req.max_tokens {
                    break;
                }

                let t_r2 = Instant::now();
                self.commit_dflash_ctx(cur_pos, n_commit, use_graphs)?;
                self.prefix.dflash_valid_end = cur_pos + n_commit;
                self.prefix.dflash_max_written = self.prefix.dflash_max_written.max(cur_pos + n_commit);
                if std::env::var("MUSE_PROFILE").is_ok() && dflash_rounds <= 6 {
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    let t_commit = t_r2.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[DF_PROF] rnd={dflash_rounds} n_acc={n_match} draft={t_draft:.2}ms verify={t_verify:.2}ms commit={t_commit:.2}ms"
                    );
                }
                cur_pos += n_commit;
            }
        } else if use_dflash && use_top64_sampling {
            // Wave 6: 100% lossless Leviathan-et-al. coupled rejection sampling over DFlash-2
            // with GPU Markov sampled walk (`dflash_cand_walk_sampled`) -> ZERO mid-round CPU sync!
            let mask_id = self.dflash.as_ref().unwrap().cfg.mask_token_id;
            if use_graphs {
                self.ensure_m16_dflash_top64_graphs()?;
            }
            let inv_temp = 1.0f32 / req.temperature.max(1e-5);
            let eff_top_p = req.top_p.clamp(0.01, 1.0);
            let eff_top_k = req.top_k as i32;
            while generated.len() < req.max_tokens && cur_pos + DFLASH2_BLOCK_SIZE <= self.max_context {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    finish_reason = "cancelled".to_owned();
                    stopped = true;
                    break;
                }
                dflash_rounds += 1;
                let mut init_blk = [mask_id; DFLASH2_BLOCK_SIZE];
                init_blk[0] = last_tok;
                let mut rand_u = [0.0f32; DFLASH2_BLOCK_SIZE - 1];
                for u in &mut rand_u {
                    *u = xorshift64star(&mut rng_state) as f32;
                }
                {
                    let df = self.dflash.as_ref().unwrap();
                    self.stream.copy_from_host_slice_at_async(&init_blk, &df.d_block_ids, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[cur_pos as i32], &df.d_prefix_len, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[last_tok], &df.d_anchor_id, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&[cur_pos as i32], &self.scratch.d_pos, 0).map_err(|e| e.to_string())?;
                    self.stream.copy_from_host_slice_at_async(&rand_u, &df.d_rand_u, 0).map_err(|e| e.to_string())?;
                }
                if use_graphs {
                    self.stream
                        .launch_graph(self.graph_m16_draft_greedy.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                } else {
                    self.enqueue_dflash_draft_greedy()?;
                }
                {
                    let df = self.dflash.as_ref().unwrap();
                    let l = DFLASH2_BLOCK_SIZE - 1;
                    self.stream
                        .launch(
                            &self.kernels.dflash_cand_walk_sampled,
                            LaunchConfig::one_dimensional(1, 32),
                            &[
                                df.d_cand_scores.as_arg(),
                                df.d_top_ids.as_arg(),
                                df.d_anchor_id.as_arg(),
                                df.d_rand_u.as_arg(),
                                df.d_block_ids.as_arg(),
                                df.d_realized_probs.as_arg(),
                                KernelArg::from(l as i32),
                                KernelArg::from(df.cfg.selector_top_k as i32),
                                KernelArg::from(inv_temp),
                                KernelArg::from(eff_top_p),
                                KernelArg::from(eff_top_k),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }
                if use_graphs {
                    self.stream
                        .launch_graph(self.graph_m16_verify_top64.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                } else {
                    let b = DFLASH2_BLOCK_SIZE;
                    let df = self.dflash.as_ref().unwrap();
                    self.enqueue_target_decode_backbone(&df.d_block_ids, b, true)?;
                    self.launch_lm_head(&self.scratch.norm_buf, b)?;
                    self.enqueue_top64(b)?;
                }
                {
                    let df = self.dflash.as_ref().unwrap();
                    let l = DFLASH2_BLOCK_SIZE - 1;
                    self.stream
                        .copy_to_host_range_len_async(&df.d_block_ids, 0, &self.scratch.h_block, DFLASH2_BLOCK_SIZE)
                        .map_err(|e| e.to_string())?;
                    self.stream
                        .copy_to_host_range_len_async(&df.d_top_ids, 0, &self.scratch.h_df_top_ids, l * 16)
                        .map_err(|e| e.to_string())?;
                    self.stream
                        .copy_to_host_range_len_async(&df.d_realized_probs, 0, &self.scratch.h_df_realized_probs, l * 16)
                        .map_err(|e| e.to_string())?;
                }
                self.stream
                    .copy_to_host_range_len_async(
                        &self.scratch.d_top64_ids,
                        0,
                        &self.scratch.h_top64_ids,
                        DFLASH2_BLOCK_SIZE * TOP64_K,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream
                    .copy_to_host_range_len_async(
                        &self.scratch.d_top64_vals,
                        0,
                        &self.scratch.h_top64_vals,
                        DFLASH2_BLOCK_SIZE * TOP64_K,
                    )
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;

                let proposed_slice = self.scratch.h_block.as_slice().map_err(|e| e.to_string())?;
                let mut proposed = [0i32; DFLASH2_BLOCK_SIZE];
                proposed.copy_from_slice(&proposed_slice[..DFLASH2_BLOCK_SIZE]);
                let df_top_ids = self.scratch.h_df_top_ids.as_slice().map_err(|e| e.to_string())?;
                let df_rprobs = self.scratch.h_df_realized_probs.as_slice().map_err(|e| e.to_string())?;
                let mut draft_probs = [[(0i32, 0.0f32); 16]; DFLASH2_BLOCK_SIZE - 1];
                for e in 0..(DFLASH2_BLOCK_SIZE - 1) {
                    for c in 0..16 {
                        draft_probs[e][c] = (df_top_ids[e * 16 + c], df_rprobs[e * 16 + c]);
                    }
                }
                let t64_ids = self.scratch.h_top64_ids.as_slice().map_err(|e| e.to_string())?;
                let t64_vals = self.scratch.h_top64_vals.as_slice().map_err(|e| e.to_string())?;
                let (emitted, n_match) = dflash_coupled_verify_round(
                    &proposed,
                    &draft_probs,
                    t64_ids,
                    t64_vals,
                    req.temperature,
                    req.top_p,
                    req.top_k,
                    &mut rng_state,
                );
                dflash_proposed += DFLASH2_BLOCK_SIZE - 1;
                dflash_accepted += n_match;

                let n_commit = n_match + 1;
                self.prefix.target_max_written =
                    self.prefix.target_max_written.max(cur_pos + DFLASH2_BLOCK_SIZE);
                self.prefix.tokens.extend_from_slice(&proposed[..n_commit]);
                self.prefix.target_valid_len = cur_pos + n_commit;

                let mut round_emitted = Vec::with_capacity(n_commit);
                for &tok in &emitted {
                    if generated.len() >= req.max_tokens {
                        break;
                    }
                    generated.push(tok);
                    round_emitted.push(tok);
                    last_tok = tok;
                    if req.eos_ids.contains(&tok) {
                        finish_reason = "stop".to_owned();
                        stopped = true;
                        break;
                    }
                }
                if !round_emitted.is_empty() && !on_tokens(&round_emitted) {
                    finish_reason = "cancelled".to_owned();
                    stopped = true;
                }
                if stopped || generated.len() >= req.max_tokens {
                    break;
                }

                self.commit_dflash_ctx(cur_pos, n_commit, use_graphs)?;
                self.prefix.dflash_valid_end = cur_pos + n_commit;
                self.prefix.dflash_max_written = self.prefix.dflash_max_written.max(cur_pos + n_commit);
                cur_pos += n_commit;
            }
        }

        // Standard M=1 decode loop (also serves as exact context-boundary fallback tail when
        // <16 slots remain in `max_context` after a DFlash-2 speculative loop!)
        if !stopped && generated.len() < req.max_tokens && cur_pos < self.max_context {
            if is_greedy && use_graphs {
                self.ensure_m1_greedy_graph()?;
            } else if use_top64_sampling && use_graphs {
                self.ensure_m1_top64_graph()?;
            }
            while generated.len() < req.max_tokens && cur_pos < self.max_context {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    finish_reason = "cancelled".to_owned();
                    break;
                }
                self.stream.copy_from_host_slice_at_async(&[last_tok], &self.scratch.d_ids, 0).map_err(|e| e.to_string())?;
                self.stream.copy_from_host_slice_at_async(&[cur_pos as i32], &self.scratch.d_pos, 0).map_err(|e| e.to_string())?;
                let next_tok = if is_greedy && use_graphs {
                    self.stream
                        .launch_graph(self.graph_m1_greedy.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                    self.stream
                        .copy_to_host_range_len_async(&self.scratch.d_argmax, 0, &self.scratch.h_argmax, 1)
                        .map_err(|e| e.to_string())?;
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    self.scratch.h_argmax.as_slice().map_err(|e| e.to_string())?[0]
                } else if use_top64_sampling && use_graphs {
                    self.stream
                        .launch_graph(self.graph_m1_top64.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                    self.stream
                        .copy_to_host_range_len_async(&self.scratch.d_top64_ids, 0, &self.scratch.h_top64_ids, TOP64_K)
                        .map_err(|e| e.to_string())?;
                    self.stream
                        .copy_to_host_range_len_async(&self.scratch.d_top64_vals, 0, &self.scratch.h_top64_vals, TOP64_K)
                        .map_err(|e| e.to_string())?;
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    let ids = self.scratch.h_top64_ids.as_slice().map_err(|e| e.to_string())?;
                    let vals = self.scratch.h_top64_vals.as_slice().map_err(|e| e.to_string())?;
                    let probs = build_top64_probs(&ids[..TOP64_K], &vals[..TOP64_K], req.temperature, req.top_p, req.top_k);
                    sample_from_probs(&probs, &mut rng_state)
                } else {
                    self.enqueue_target_decode_backbone(&self.scratch.d_ids, 1, false)?;
                    self.sample_from_hidden_row(
                        &self.scratch.norm_buf,
                        req.temperature,
                        req.top_p,
                        req.top_k,
                        &mut rng_state,
                    )?
                };
                self.prefix.tokens.push(last_tok);
                self.prefix.target_valid_len = cur_pos + 1;
                self.prefix.target_max_written = self.prefix.target_max_written.max(cur_pos + 1);
                generated.push(next_tok);
                last_tok = next_tok;
                cur_pos += 1;
                if !on_tokens(&[next_tok]) {
                    finish_reason = "cancelled".to_owned();
                    break;
                }
                if req.eos_ids.contains(&next_tok) {
                    finish_reason = "stop".to_owned();
                    break;
                }
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let dec_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && dec_toks > 0 {
            (dec_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok((
            generated,
            GenerateStats {
                prompt_tokens: prompt_len,
                prefix_cache_hit_tokens: reuse_len,
                vision_ms,
                prefill_ms,
                decode_ms,
                generated_tokens: dec_toks + 1,
                decode_tok_s,
                dflash2_rounds: dflash_rounds,
                dflash2_accepted: dflash_accepted,
                dflash2_proposed: dflash_proposed,
                finish_reason,
            },
        ))
    }
}

/// Builds normalized `(token_id, prob)` target distribution from descending-sorted top-64 logits.
pub(crate) fn build_top64_probs(
    ids: &[i32],
    vals: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
) -> Vec<(i32, f32)> {
    let k = if top_k == 0 { ids.len() } else { top_k.min(ids.len()) };
    let mut items: Vec<(i32, f32)> = ids[..k]
        .iter()
        .copied()
        .zip(vals[..k].iter().copied())
        .filter(|&(_, v)| v.is_finite())
        .collect();
    if items.is_empty() {
        return vec![(ids.first().copied().unwrap_or(0), 1.0)];
    }
    let max_l = items[0].1;
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let mut sum = 0.0f32;
    for (_, v) in &mut items {
        *v = ((*v - max_l) * inv_t).exp();
        sum += *v;
    }
    if sum <= 0.0 {
        return vec![(items[0].0, 1.0)];
    }
    for (_, v) in &mut items {
        *v /= sum;
    }
    let tp = top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (i, &(_, p)) in items.iter().enumerate() {
        cum += p;
        keep = i + 1;
        if cum >= tp {
            break;
        }
    }
    items.truncate(keep.max(1));
    let renorm: f32 = items.iter().map(|x| x.1).sum();
    if renorm > 0.0 {
        for (_, p) in &mut items {
            *p /= renorm;
        }
    }
    items
}

pub(crate) fn sample_from_probs(probs: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    let u = xorshift64star(rng_state) as f32;
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    probs.last().map_or(0, |x| x.0)
}

/// Samples a 15-token draft chain from DFlash-2's `[15, 16, 16]` Markov lattice `cand_scores`
/// at `temperature`, returning `(proposed[16], draft_probs[15][16])` (CPU reference used in tests;
/// production uses GPU `mg_dflash_cand_walk_sampled`).
#[cfg(test)]
pub(crate) fn sample_dflash_draft_chain(
    top_ids: &[i32],
    cand_scores: &[f32],
    anchor_id: i32,
    temperature: f32,
    rng_state: &mut u64,
) -> ([i32; DFLASH2_BLOCK_SIZE], [[(i32, f32); 16]; DFLASH2_BLOCK_SIZE - 1]) {
    let mut proposed = [0i32; DFLASH2_BLOCK_SIZE];
    proposed[0] = anchor_id;
    let mut draft_probs = [[(0i32, 0.0f32); 16]; DFLASH2_BLOCK_SIZE - 1];
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let mut prev_c = 0usize;
    for e in 0..(DFLASH2_BLOCK_SIZE - 1) {
        let p = if e == 0 { 0 } else { prev_c };
        let row = &cand_scores[(e * 16 + p) * 16..(e * 16 + p + 1) * 16];
        let ids_e = &top_ids[e * 16..(e + 1) * 16];
        let max_s = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = [0.0f32; 16];
        let mut sum = 0.0f32;
        for c in 0..16 {
            let w = if row[c].is_finite() {
                ((row[c] - max_s) * inv_t).exp()
            } else {
                0.0
            };
            weights[c] = w;
            sum += w;
        }
        if sum <= 0.0 {
            weights[0] = 1.0;
            sum = 1.0;
        }
        for c in 0..16 {
            let pr = weights[c] / sum;
            draft_probs[e][c] = (ids_e[c], pr);
        }
        let u = xorshift64star(rng_state) as f32;
        let mut acc = 0.0f32;
        let mut chosen = 15usize;
        for (c, &(_, pr)) in draft_probs[e].iter().enumerate() {
            acc += pr;
            if acc >= u {
                chosen = c;
                break;
            }
        }
        proposed[e + 1] = ids_e[chosen];
        prev_c = chosen;
    }
    (proposed, draft_probs)
}

/// 100% lossless Leviathan-et-al. rejection sampling verification for one DFlash-2 M=16 block.
/// Returns `(emitted_tokens, n_match)` where `emitted_tokens.len() == n_match + 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dflash_coupled_verify_round(
    proposed: &[i32; DFLASH2_BLOCK_SIZE],
    draft_probs: &[[(i32, f32); 16]; DFLASH2_BLOCK_SIZE - 1],
    top64_ids: &[i32],
    top64_vals: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> (Vec<i32>, usize) {
    let l = DFLASH2_BLOCK_SIZE - 1;
    let mut emitted = Vec::with_capacity(DFLASH2_BLOCK_SIZE);
    let mut n_match = 0usize;
    for e in 0..l {
        let p_e = build_top64_probs(
            &top64_ids[e * TOP64_K..(e + 1) * TOP64_K],
            &top64_vals[e * TOP64_K..(e + 1) * TOP64_K],
            temperature,
            top_p,
            top_k,
        );
        let x = proposed[e + 1];
        let p_x = p_e.iter().find(|&&(id, _)| id == x).map_or(0.0f32, |&(_, p)| p);
        let q_x: f32 = draft_probs[e]
            .iter()
            .filter(|&&(id, _)| id == x)
            .map(|&(_, q)| q)
            .sum();
        let u = xorshift64star(rng_state) as f32;
        if p_x > 0.0 && q_x > 0.0 && u * q_x < p_x {
            emitted.push(x);
            n_match += 1;
        } else {
            // Sample bonus token from normalized residual `max(0, p(t) - q(t))`.
            let mut residual: Vec<(i32, f32)> = Vec::with_capacity(p_e.len());
            let mut r_sum = 0.0f32;
            for &(tid, p_t) in &p_e {
                let q_t: f32 = draft_probs[e]
                    .iter()
                    .filter(|&&(id, _)| id == tid)
                    .map(|&(_, q)| q)
                    .sum();
                let diff = (p_t - q_t).max(0.0);
                if diff > 0.0 {
                    residual.push((tid, diff));
                    r_sum += diff;
                }
            }
            let bonus = if r_sum > 0.0 {
                for (_, r) in &mut residual {
                    *r /= r_sum;
                }
                sample_from_probs(&residual, rng_state)
            } else {
                sample_from_probs(&p_e, rng_state)
            };
            emitted.push(bonus);
            return (emitted, n_match);
        }
    }
    // All 15 draft tokens accepted: sample 16th bonus token directly from target row 15.
    let p_last = build_top64_probs(
        &top64_ids[l * TOP64_K..(l + 1) * TOP64_K],
        &top64_vals[l * TOP64_K..(l + 1) * TOP64_K],
        temperature,
        top_p,
        top_k,
    );
    emitted.push(sample_from_probs(&p_last, rng_state));
    (emitted, n_match)
}

fn xorshift64star(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub fn sample_topk_topp(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    let k = if top_k == 0 || top_k > logits.len() {
        logits.len().min(256)
    } else {
        top_k
    };
    let mut best: Vec<(f32, i32)> = Vec::with_capacity(k + 1);
    let mut min_v = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if best.len() < k || v > min_v {
            best.push((v, idx as i32));
            if best.len() > k {
                best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                best.truncate(k);
                min_v = best.last().map_or(f32::NEG_INFINITY, |x| x.0);
            }
        }
    }
    best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if best.is_empty() {
        return 0;
    }
    let max_l = best[0].0;
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let mut probs: Vec<(f32, i32)> = best
        .into_iter()
        .map(|(v, id)| (((v - max_l) * inv_t).exp(), id))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.0).sum();
    if sum <= 0.0 {
        return probs[0].1;
    }
    for p in &mut probs {
        p.0 /= sum;
    }
    let tp = top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (i, &(p, _)) in probs.iter().enumerate() {
        cum += p;
        keep = i + 1;
        if cum >= tp {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|x| x.0).sum();
    let u = xorshift64star(rng_state) as f32 * renorm;
    let mut acc = 0.0f32;
    for &(p, id) in &probs {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    probs.last().map_or(0, |x| x.1)
}

#[cfg(test)]
mod sm_scaling_tests {
    use super::*;

    #[test]
    fn muse_persistent_and_gqa_scaling_across_sm_counts() {
        for (sms, exp_p8, exp_p16) in [
            (70, 560, 1120),
            (74, 592, 1184),
            (80, 640, 1280),
            (108, 864, 1728),
            (122, 976, 1952),
            (126, 1008, 2016),
        ] {
            assert_eq!(muse_argmax_parts(sms), exp_p8);
            assert_eq!(muse_persistent_grid_8(100_000, sms), exp_p8);
            assert_eq!(muse_persistent_grid_16(100_000, sms), exp_p16);
        }

        // GQA splits: exact 74-SM preservation and balanced 122/126-SM wave fill.
        assert_eq!(muse_gqa_decode_splits(74, 2, 1, false), 8);
        assert_eq!(muse_gqa_decode_splits(74, 2, 16, false), 4);
        assert_eq!(muse_gqa_decode_splits(122, 2, 1, false), 61);
        assert_eq!(muse_gqa_decode_splits(126, 2, 1, false), 63);
        assert_eq!(muse_gqa_decode_splits(122, 2, 1, true), 16);
        assert_eq!(muse_gqa_decode_splits(126, 2, 16, false), 15);
        assert_eq!(muse_gqa_decode_splits(126, 2, 16, true), 7);

        // Dense n64_sk1 gate: kept on 70/74 SMs, bypassed on 122/126 SMs where 96/104 underfill and 136 tail-stalls.
        for n in [6_144, 6_656, 8_704] {
            assert!(muse_use_dense_n64_sk1(n, 6_656, 70));
            assert!(muse_use_dense_n64_sk1(n, 6_656, 74));
            assert!(!muse_use_dense_n64_sk1(n, 6_656, 122));
            assert!(!muse_use_dense_n64_sk1(n, 6_656, 126));
        }
    }

    #[test]
    fn prefill_gemm_m_bucketing_hits_tuned_plans_within_budget() {
        let tuned = |m: u32| matches!(m, 128 | 256 | 512 | 1024 | 1536 | 2048 | 3072 | 4096);
        assert_eq!(select_prefill_gemm_m(32, 4096, tuned), 32);
        // 65 -> 128 would pad by +97% (>25% budget), so keep exact 65!
        assert_eq!(select_prefill_gemm_m(65, 4096, tuned), 65);
        assert_eq!(select_prefill_gemm_m(104, 4096, tuned), 128);
        assert_eq!(select_prefill_gemm_m(501, 4096, tuned), 512);
        assert_eq!(select_prefill_gemm_m(1910, 4096, tuned), 2048);
        assert_eq!(select_prefill_gemm_m(1915, 4096, tuned), 2048);
        assert_eq!(select_prefill_gemm_m(2048, 4096, tuned), 2048);
        // 2100 -> 3072 exceeds 25% padding budget when 2560 isn't tuned, so keep exact 2100.
        assert_eq!(select_prefill_gemm_m(2100, 4096, tuned), 2100);
        // Respect max_prefill_chunk cap.
        assert_eq!(select_prefill_gemm_m(1910, 2048, tuned), 2048);
        assert_eq!(select_prefill_gemm_m(3800, 2048, tuned), 3800);
    }

    #[test]
    fn prefix_state_enforces_target_and_dflash_swa_ring_bounds() {
        let mut st = PrefixState {
            tokens: (0..2200).collect(),
            image_sigs: vec![(10, [1u8; 32]), (11, [1u8; 32])],
            target_valid_len: 2200,
            target_max_written: 2216,
            dflash_valid_start: 142,
            dflash_valid_end: 2190,
            dflash_max_written: 2500,
        };
        // Exact multi-turn extension (`prompt_len = 2250`): reuses up to dflash_valid_end=2190 even
        // when Turn 1 wrote 310 reasoning tokens beyond 2190 (`2500 - 2190 <= 4096`).
        let mut turn2: Vec<i32> = (0..2200).collect();
        turn2.extend(9000..9050);
        let sigs = vec![(10, [1u8; 32]), (11, [1u8; 32])];
        let ranges = vec![(10, 12)];
        assert_eq!(st.compute_reuse_len(&turn2, &sigs, &ranges, 4096, true, 2048), 2190);
        // Shorter follow-up prompt (after template strips Turn 1 reasoning) needs DFlash window
        // starting at `2150 - 2048 = 102`, which is < `dflash_valid_start = 142`, so reuse safely
        // rewinds to `102` (forcing DFlash commit of `[102..2150)`!) instead of reading stale KV!
        let short_branch: Vec<i32> = (0..2150).collect();
        assert_eq!(st.compute_reuse_len(&short_branch, &sigs, &ranges, 4096, true, 2048), 102);
        // When dflash_valid_start <= 102, short_branch hits 2149!
        st.dflash_valid_start = 100;
        assert_eq!(st.compute_reuse_len(&short_branch, &sigs, &ranges, 4096, true, 2048), 2149);
        // Image straddling dflash_valid_end must rewind BEFORE image start!
        let mut st_img = st.clone();
        st_img.dflash_valid_end = 11; // right inside image range (10, 12)
        st_img.dflash_valid_start = 0;
        assert_eq!(st_img.compute_reuse_len(&turn2, &sigs, &ranges, 4096, true, 2048), 10);
        // Without DFlash, reuses full target_valid_len=2200.
        assert_eq!(st.compute_reuse_len(&turn2, &sigs, &ranges, 4096, false, 2048), 2200);
        // Image hash mismatch at pos 10 clamps reuse to 10.
        let bad_sigs = vec![(10, [2u8; 32]), (11, [2u8; 32])];
        assert_eq!(st.compute_reuse_len(&turn2, &bad_sigs, &ranges, 4096, false, 2048), 10);
        // If Target SWA ring wrapped (`target_max_written - reuse > max_prefill_chunk`), returns 0.
        st.target_max_written = 7000;
        assert_eq!(st.compute_reuse_len(&turn2, &sigs, &ranges, 4096, false, 2048), 0);
        // If DFlash SWA ring wrapped (`dflash_max_written - reuse > max_prefill_chunk`), returns 0.
        st.target_max_written = 2216;
        st.dflash_max_written = 7000;
        assert_eq!(st.compute_reuse_len(&short_branch, &sigs, &ranges, 4096, true, 2048), 0);
    }

    #[test]
    fn coupled_dflash_rejection_sampling_preserves_exact_target_marginal() {
        // Verify that for an arbitrary 4-token distribution `p` and mismatched draft `q`,
        // Monte Carlo draws from `dflash_coupled_verify_round` match `p` within statistical error!
        let mut top64_ids = vec![0i32; DFLASH2_BLOCK_SIZE * TOP64_K];
        let mut top64_vals = vec![f32::NEG_INFINITY; DFLASH2_BLOCK_SIZE * TOP64_K];
        let target_logits = [2.0f32, 1.3, 0.5, -0.2];
        for r in 0..DFLASH2_BLOCK_SIZE {
            for c in 0..4 {
                top64_ids[r * TOP64_K + c] = 100 + c as i32;
                top64_vals[r * TOP64_K + c] = target_logits[c];
            }
        }
        let expected_p = build_top64_probs(&top64_ids[..TOP64_K], &top64_vals[..TOP64_K], 0.8, 1.0, 64);

        // Intentionally skewed draft distribution `q` (heavily biased toward token 102 and off-support 999).
        let mut df_top_ids = vec![999i32; (DFLASH2_BLOCK_SIZE - 1) * 16];
        let mut df_scores = vec![f32::NEG_INFINITY; (DFLASH2_BLOCK_SIZE - 1) * 16 * 16];
        let draft_logits = [0.2f32, 0.5, 2.2, 0.9, 0.6]; // ids: 100, 101, 102, 103, 999
        for e in 0..(DFLASH2_BLOCK_SIZE - 1) {
            for c in 0..4 {
                df_top_ids[e * 16 + c] = 100 + c as i32;
            }
            df_top_ids[e * 16 + 4] = 999;
            for p in 0..16 {
                for (c, &sc) in draft_logits.iter().enumerate() {
                    df_scores[(e * 16 + p) * 16 + c] = sc;
                }
            }
        }

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut counts = [0usize; 4];
        let n_trials = 60_000usize;
        for _ in 0..n_trials {
            let (proposed, draft_probs) =
                sample_dflash_draft_chain(&df_top_ids, &df_scores, 100, 0.8, &mut rng);
            let (emitted, _n_match) = dflash_coupled_verify_round(
                &proposed,
                &draft_probs,
                &top64_ids,
                &top64_vals,
                0.8,
                1.0,
                64,
                &mut rng,
            );
            let tok0 = emitted[0];
            let idx = (tok0 - 100) as usize;
            assert!(idx < 4, "emitted off-support token {tok0}");
            counts[idx] += 1;
        }
        for (i, &(_, p_true)) in expected_p.iter().enumerate() {
            let emp = counts[i] as f64 / n_trials as f64;
            assert!(
                (emp - p_true as f64).abs() < 0.008,
                "token {}: empirical={emp:.4} vs true={p_true:.4}",
                100 + i
            );
        }
    }
}
