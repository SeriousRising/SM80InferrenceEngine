//! Single-GPU native SM80 CUDA executor for `thinkingmachines/Inkling-2-Mini`
//! (`inkling2_loop`, `sm80-exec/v3`).
//!
//! Architecture summary:
//! - 24 physical decoder layers executed on a 48-visit looped schedule
//!   (`[0..6] + [6..18]*3 + [18..24]`), with `pre_loop` snapshot/reset entering
//!   layer 6, block-6 `AttentionResidual` (`[num_queries, M, H]`), and pass 1–2
//!   `MessageAttentionResidual` + rank-64 `MessageGate` (`message_gate_fused_cuda`
//!   for `M <= 8`, cuBLASLt + `message_gate_apply_cuda` for `M > 8`).
//! - 40 SWA-1024 visits + 8 Global visits (`layers 5, 11, 17, 23`) with static
//!   and dynamic `K=4` short convolutions, NoPE banded-relative + dynamic sink
//!   attention, and per-visit isolated KV & `sconv4` state pools.
//! - Mixed routed MoE (`E=128`, `top_k=8`, `inter=1152`, interleaved `w13`):
//!   NVFP4 Marlin (`layers 0..20`) and MXFP8 Marlin (`layers 20..24`),
//!   `softcapped_swiglu_interleaved_cuda`, and `moe_reduce_top8_bf16_cuda`.
//! - Final `AttentionResidual` + `norm` + FP32-output `unembed` GEMM +
//!   `lm_topk_softcap_f32_{split,merge}_cuda`, plus DSpark taps `[5, 23, 41, 48]`.

mod autotune;
pub(super) mod kernels;
#[cfg(test)]
pub(crate) mod tests;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda::{
    Blas, CaptureMode, Context, CublasLtTuning, CudaError, DeviceBuffer, Element, Event, GraphExec,
    KernelArg, LaunchConfig, PinnedBuffer, Stream,
};
use crate::execution_package::{
    DType, ExecutionShape, Layout, Manifest, PackageError, StateBuffer, ValidatedPackage, sha256,
};
use crate::host_tensors::{
    DeviceRangeSource, HostTensors, VerifiedDeviceRanges, drop_device_range_page_cache,
};

use super::{DEVICE_RESERVE_BYTES, DeviceFootprint, ExecutorError};

use kernels::{
    ATTN_RESIDUAL_NORM_SMALLM, ATTN_RESIDUAL_NORM_V3, ATTN_RESIDUAL_NORM_VEC4,
    ATTN_RESIDUAL_SMALLM, ATTN_RESIDUAL_V3, ATTN_RESIDUAL_VEC4, BATCHED_DUAL_RMSNORM_VEC4,
    DUAL_RMSNORM_VEC4, FAST_ATTN_MERGE, FAST_MOE_ALIGN, FAST_SCONV_V3, FUSED_ROUTER_M8,
    FUSED_ROUTER_M8_M64, FUSED_ROUTER_M8_M64_FAST, FUSED_ROUTER_M16, FUSED_ROUTER_M16_M64,
    FUSED_ROUTER_M16_M64_FAST, FUSED_ROUTER_M64_MAX_TOKENS, FUSED_ROUTER_MAX_TOKENS,
    GLOBAL_BM20_FAST, GLOBAL_BM20_WEIGHTED, GLOBAL_BM80, Inkling2Kernels, KV_SCONV_ADVANCE_STRIDED,
    KV_SCONV_STRIDED_PAR, LOOP_CD_APPLY, LOOP_CD_STATS, MGATE_RMSNORM_VEC4, MOE_REDUCE_VEC8,
    MOE_SCONV_ADVANCE, MOE_SCONV_ADVANCE_VEC8, MOE_SCONV_PAR8, MOE_SCONV_TILE_TOKENS,
    MOE_SCONV_TILED, MOE_SCONV_VEC8, MOE_SCONV_W16, PACKED_QKV_PREP, REPACK_MXFP8_SHARED_BYTES,
    REPACK_NVFP4_SHARED_BYTES, ROUTER_GEMM, SCONV_EPILOGUE_PAR_VEC4, SKINNY_BATCHED_K64,
    SKINNY_BATCHED_SMALLN, SKINNY_BF16, SKINNY_F32, SKINNY_TC_REG_BF16, SKINNY_TC_REG_F32,
    SKINNY_TC_REG_TILE_N, SWA_BM5_SPLIT, SWA_BM20_SPLIT, SWA_BM20_SPLIT_FAST, SWA_BM20_TC,
    SWA_BM20_TC_SPLIT, SWA_SPLIT, fast_moe_align_kernel, global_bm20_multiwave_splits,
    moe_align_kernel, swa_bm20_multiwave_splits,
};
pub use kernels::{
    Inkling2KernelDirs, global_attn_splits, swa_attn_splits, swa_bm20_attn_splits,
    swa_fast_attn_splits,
};
#[cfg(test)]
use kernels::{KV_SCONV_STRIDED_VEC8, SCONV_EPILOGUE_VEC8};

// ---------------------------------------------------------------------------
// Fixed Inkling-2-Mini architecture geometry
// ---------------------------------------------------------------------------

pub const HIDDEN_SIZE: usize = 2304;
pub const NUM_LAYERS: usize = 24;
pub const NUM_VISITS: usize = 48;
pub const NUM_SWA_VISITS: usize = 40;
pub const NUM_GLOBAL_VISITS: usize = 8;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const CORE_LEN: usize = CORE_END - CORE_START; // 12
const CODA_START: usize = CORE_START + NUM_PASSES * CORE_LEN;
const LOOP_CD_CONTROL_WORDS: usize = UNPADDED_VOCAB_SIZE.div_ceil(32);
pub const NUM_PASSES: usize = 3;
pub const GATE_RANK: usize = 64;
pub const ATTN_RES_BLOCK_SIZE: usize = 6;
pub const MAX_ATTN_RES_BLOCKS: usize = 4;
pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = HEADS * HEAD_DIM; // 3072
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 1024
pub const D_REL: usize = 16;
pub const R_DIM: usize = HEADS * D_REL; // 384
pub const QRSG_DIM: usize = Q_DIM + R_DIM + HEADS + Q_DIM; // 6552
pub const KV_PACKED_DIM: usize = 2 * KV_DIM; // 2048
pub const REL_EXTENT: usize = 1024;
pub const SLIDING_WINDOW: usize = 1024;
pub const LOG_SCALING_N_FLOOR: i32 = 8192;
pub const LOG_SCALING_ALPHA: f32 = 0.1;
pub const QK_L2_CLIP_THRESHOLD: f32 = 22.627_417;
pub const REL_L2_CLIP_THRESHOLD: f32 = 8.0;
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const SCONV_K: usize = 4;
const DYNAMIC_SCONV_DIM: usize = KV_HEADS * SCONV_K;
const GLOBAL_KV_PACKED_DIM: usize = KV_DIM + DYNAMIC_SCONV_DIM;
pub const SCONV_STATE_LEN: usize = SCONV_K - 1; // 3
pub const MAX_SPEC_TOKENS: usize = 7;
pub const MAX_VERIFY_LEN: usize = MAX_SPEC_TOKENS + 1; // 8
pub const SCONV_WINDOW_STRIDE: usize = SCONV_STATE_LEN + MAX_VERIFY_LEN; // 11
pub const INTERMEDIATE_SIZE: usize = 1152;
pub const W13_OUT: usize = 2 * INTERMEDIATE_SIZE; // 2304
pub const NUM_EXPERTS: usize = 128;
pub const TOP_K: usize = 8;
pub const ROUTE_SCALE: f32 = 8.0;
pub const MLP_GATE_SOFTCAP: f32 = 4.0;
pub const MLP_UP_SOFTCAP: f32 = 25.0;
pub const FINAL_LOGIT_SOFTCAP: f32 = 30.0;
pub const VOCAB_SIZE: usize = 201_024;
pub const UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const TOPK_CANDIDATES: usize = 64;
pub const TOPK_SPLITS: usize = 64;
pub const GLOBAL_ATTN_MAX_SPLITS: usize = kernels::GLOBAL_ATTN_MAX_SPLITS;
pub const NVFP4_LAYER_COUNT: usize = 20;
pub const DSPARK_TAP_VISITS: [usize; 4] = [5, 23, 41, 48];

pub const DEFAULT_MAX_SLOTS: usize = 16;
pub const MAX_SLOTS_LIMIT: usize = 32;
pub const DEFAULT_MAX_CONTEXT: usize = 8192;
pub const MAX_CONTEXT_LIMIT: usize = 1_048_576;
pub const DEFAULT_MAX_STEP_TOKENS: usize = 80;
pub const MAX_STEP_TOKENS_LIMIT: usize = 1024;
/// Split cuBLASLt MessageGate (`dual_rmsnorm_concat_bf16_cuda` + 3 cuBLASLt GEMMs +
/// `message_gate_apply_cuda`) beats the 1-CTA/token `message_gate_fused_cuda` (`304 us`
/// at M=1..8 x 96 calls/step = ~29 ms) across all M >= 1 on SM80.
pub const MESSAGE_GATE_FUSED_MAX_M: usize = 0;
const MESSAGE_GATE_TC_MAX_M: usize = 32;

const CUBLAS_WORKSPACE_BYTES: usize = 32 << 20;
#[cfg(test)]
const UPLOAD_CHUNK_BYTES: usize = 4 << 20;
#[cfg(not(test))]
const UPLOAD_CHUNK_BYTES: usize = 32 << 20;
const MAX_GRAPH_BUCKETS: usize = 64;
const GRAPH_CAPTURE_FREE_FLOOR: usize = 1 << 30;
const GRAPH_M_BUCKETS: [usize; 3] = [1, 4, 8];
const FULL_GRAPH_MAX_M: usize = 64;
const SERVE_GRAPH_WARMUP_MS: [usize; 11] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 56, 64];
const M32_MIN_TOKENS: usize = 384;
const M64_MIN_TOKENS: usize = 768;
const PREFILL_BM5_GROUP_SIZE: usize = 5;
const STARTUP_AUTOTUNE_MS: [u32; 7] = [1, 4, 8, 16, 32, 64, 80];
const STARTUP_AUTOTUNE_MS_FULL: [u32; 11] = [1, 2, 4, 6, 8, 16, 32, 56, 64, 80, 256];

/// Exact 48-visit looped execution schedule: `[0..6] + [6..18]*3 + [18..24]`.
pub const LAYER_SCHEDULE: [usize; NUM_VISITS] = [
    0, 1, 2, 3, 4, 5, // prefix
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, // pass 0
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, // pass 1
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, // pass 2
    18, 19, 20, 21, 22, 23, // suffix
];

/// Returns `true` for the 4 physical global-attention layers (`5, 11, 17, 23`).
pub const fn is_global_layer(layer: usize) -> bool {
    (layer + 1).is_multiple_of(ATTN_RES_BLOCK_SIZE)
}

/// Returns `true` for the 12 looped core layers (`6..18`).
pub const fn is_core_layer(layer: usize) -> bool {
    layer >= CORE_START && layer < CORE_END
}

pub const fn max_tokens_padded_for(max_step_tokens: usize) -> usize {
    max_step_tokens * TOP_K + NUM_EXPERTS * 7
}

pub const fn max_m_blocks_for(max_step_tokens: usize) -> usize {
    max_tokens_padded_for(max_step_tokens) / 8
}

fn moe_block_size_for_m(
    forced_block: Option<u32>,
    options: &Inkling2ExecutorOptions,
    m: usize,
) -> u32 {
    if options.moe_m64 && m >= M64_MIN_TOKENS {
        return 64;
    }
    forced_block.unwrap_or(if options.marlin_m32_moe && m >= M32_MIN_TOKENS {
        32
    } else if options.marlin_m16_moe && m >= 32 {
        16
    } else {
        8
    })
}

fn fused_router_kernel(moe_block_size: u32) -> &'static str {
    if moe_block_size == 16 {
        FUSED_ROUTER_M16
    } else {
        FUSED_ROUTER_M8
    }
}

fn align_tokens_capacity(m: usize, max_block: u32) -> usize {
    if max_block == 64 {
        (m * TOP_K + NUM_EXPERTS * 63).next_multiple_of(64)
    } else if max_block >= 16 {
        m * TOP_K + NUM_EXPERTS * max_block as usize
    } else {
        max_tokens_padded_for(m)
    }
}

fn align_blocks_capacity(m: usize, max_block: u32) -> usize {
    if max_block == 64 {
        // M8 can still use more expert entries than M64 below the crossover.
        (align_tokens_capacity(m, max_block) / 64).max(max_m_blocks_for(M64_MIN_TOKENS - 1))
    } else {
        align_tokens_capacity(m, max_block) / 8 + if max_block >= 16 { 16 } else { 0 }
    }
}

fn prefill_groups_enabled(options: &Inkling2ExecutorOptions) -> bool {
    options.prefill_bm20_attn
        || options.prefill_bm80_attn
        || options.verify_bm5_attn
        || options.prefill_bm5_attn
}

fn swa_ring_stride(max_step_tokens: usize, slot_stride_supported: bool) -> usize {
    if slot_stride_supported && max_step_tokens > 1 {
        // QKV scatters the entire step before the earliest query reads its window.
        SLIDING_WINDOW + max_step_tokens
    } else {
        SLIDING_WINDOW
    }
}

fn marlin_c_tmp_elements(sms: i32, max_step_tokens: usize, max_block: u32) -> usize {
    let lock_slots = sms.max(1) as usize * 4;
    if max_block >= 32 {
        return lock_slots * max_block as usize * 256;
    }
    let max_padded = max_tokens_padded_for(max_step_tokens);
    (2 * HIDDEN_SIZE * max_padded).min(lock_slots * 16 * 256)
}

fn max_logit_rows(options: &Inkling2ExecutorOptions, max_verify_len: usize) -> usize {
    let m = options.max_step_tokens;
    if options.prefill_last_row_logits && m > 256 {
        options.max_slots.saturating_mul(max_verify_len).min(m)
    } else {
        m
    }
}

fn startup_logit_rows(
    options: &Inkling2ExecutorOptions,
    max_verify_len: usize,
    serve_graph_only: bool,
) -> impl DoubleEndedIterator<Item = usize> + Clone {
    let mut max_rows = max_logit_rows(options, max_verify_len);
    if serve_graph_only {
        max_rows = max_rows.min(FULL_GRAPH_MAX_M);
    }
    let max_verify_rows = options
        .startup_max_verify_rows
        .unwrap_or(max_verify_len)
        .min(max_verify_len);
    let min_verify_rows = options
        .startup_min_verify_rows
        .or(options.startup_max_verify_rows)
        .unwrap_or(2)
        .max(2);
    let slots = options.max_slots;
    (1..=max_rows).filter(move |&m| {
        if (!serve_graph_only && !options.prefill_last_row_logits) || m <= slots {
            return true;
        }
        // Standalone verify accepts mixed lengths. Serve graphs capture uniform batches only.
        if !serve_graph_only && options.startup_max_verify_rows.is_none() {
            return m <= slots.saturating_mul(max_verify_rows);
        }
        (min_verify_rows..=max_verify_rows).any(|len| m.is_multiple_of(len) && m / len <= slots)
    })
}

fn startup_autotune_logit_rows<'a>(
    options: &'a Inkling2ExecutorOptions,
    max_verify_len: usize,
    buckets: &'a [u32],
) -> impl Iterator<Item = u32> + 'a {
    let rows = startup_logit_rows(options, max_verify_len, false);
    let max_rows = rows.clone().next_back();
    rows.filter_map(move |m| {
        ((Some(m) == max_rows || buckets.contains(&(m as u32)))
            && options
                .skinny_gemm_kernel([m, VOCAB_SIZE, HIDDEN_SIZE], GemmOutput::F32)
                .is_none())
        .then_some(m as u32)
    })
}

fn logits_f32_elements(options: &Inkling2ExecutorOptions, max_verify_len: usize) -> usize {
    // The batched MessageGate also uses this buffer for three [M, 2H] results.
    (max_logit_rows(options, max_verify_len) * VOCAB_SIZE)
        .max(6 * options.max_step_tokens * HIDDEN_SIZE)
}

// ---------------------------------------------------------------------------
// Options, VRAM footprint, and request/output types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Inkling2ExecutorOptions {
    pub max_slots: usize,
    pub max_context: usize,
    pub max_step_tokens: usize,
    pub cuda_graph: bool,
    pub full_graph_buckets: bool,
    pub serve_graph_buckets: bool,
    pub nvfp4_exact_smem: bool,
    pub fused_projections: bool,
    pub prefill_last_row_logits: bool,
    /// Fixed verify rows per slot, or the upper bound for adaptive drafting.
    /// Set to one when drafting is disabled. `None` allows standalone mixed-length verify.
    pub startup_max_verify_rows: Option<usize>,
    /// Lower bound for adaptive verify rows per slot, including the anchor.
    pub startup_min_verify_rows: Option<usize>,
    pub loop_cd_logits: bool,
    pub loop_cd_omega: f32,
    pub loop_cd_adaptive: bool,
    pub loop_cd_non_thinking_only: bool,
    pub loop_cd_preserve_control_tokens: bool,
    pub loop_cd_control_token_ids: Vec<i32>,
    pub greedy_argmax_fast: bool,
    pub fast_message_gate: bool,
    pub prefill_bm5_attn: bool,
    pub fast_ops: bool,
    pub fast_ops_v2: bool,
    pub fast_moe_align: bool,
    pub moe_m64: bool,
    pub attnres_vec4: bool,
    pub skinny_bf16_gemm: bool,
    pub skinny_bf16_m4: bool,
    pub skinny_bf16_tc_reg: bool,
    pub skinny_bf16_tc_reg_m4: bool,
    pub attnres_smallm: bool,
    pub moe_sconv_par8: bool,
    pub packed_qkv_prep: bool,
    pub fast_sconv_v3: bool,
    pub attnres_v3: bool,
    pub batched_message_gate: bool,
    pub prefill_bm20_attn: bool,
    pub bm20_multiwave_attn: bool,
    pub bm20_weighted_attn: bool,
    pub global_bm20_fast: bool,
    pub swa_bm20_tc: bool,
    pub swa_bm20_split_fast: bool,
    pub fast_attn_merge: bool,
    pub mgate_vec4: bool,
    pub autotune_cublaslt: bool,
    pub prefill_bm80_attn: bool,
    pub verify_bm5_attn: bool,
    pub marlin_e128_select: bool,
    pub marlin_m16_moe: bool,
    pub marlin_m32_moe: bool,
    pub marlin_m32_n256_moe: bool,
    pub mxfp8_s3_moe: bool,
    pub moe_fused_swiglu: bool,
    pub moe_fused_router: bool,
    pub fast_router_m64: bool,
    pub fast_router_gemm: bool,
    pub fused_moe_sconv: bool,
    pub fused_moe_sconv_v2: bool,
    pub swa_splitk_attn: bool,
    pub swa_splitk_fast: bool,
    pub cublaslt_autotune_startup: bool,
    pub cublaslt_tuning: Option<CublasLtTuning>,
    pub capture_dspark_taps: bool,
    pub cublaslt_library: Option<PathBuf>,
    pub host_dir: Option<PathBuf>,
    pub host_tensors: Option<Arc<HostTensors>>,
    /// Optional pre-verified external device-range SHA-256 digests shared across `DP=2`
    /// replicas (default `None`; when `None` and external checkpoint ranges are used,
    /// [`Inkling2Executor::load`] pre-verifies `HostTensors` in parallel automatically).
    pub verified_ranges: Option<Arc<VerifiedDeviceRanges>>,
    /// When `true` (e.g. concurrent `DP=2` startup), suppresses per-range `POSIX_FADV_DONTNEED`
    /// during weight loading so Replica 0 does not evict shared checkpoint pages before
    /// Replica 1 reads them; the caller drops device-only page cache once all replicas finish.
    pub defer_page_cache_drop: bool,
    #[cfg(test)]
    pub use_mock_blas: bool,
}

impl Default for Inkling2ExecutorOptions {
    fn default() -> Self {
        Self {
            max_slots: DEFAULT_MAX_SLOTS,
            max_context: DEFAULT_MAX_CONTEXT,
            max_step_tokens: DEFAULT_MAX_STEP_TOKENS,
            cuda_graph: false,
            full_graph_buckets: false,
            serve_graph_buckets: false,
            nvfp4_exact_smem: false,
            fused_projections: false,
            prefill_last_row_logits: false,
            startup_max_verify_rows: None,
            startup_min_verify_rows: None,
            loop_cd_logits: false,
            loop_cd_omega: 0.0,
            loop_cd_adaptive: true,
            loop_cd_non_thinking_only: true,
            loop_cd_preserve_control_tokens: true,
            loop_cd_control_token_ids: Vec::new(),
            greedy_argmax_fast: false,
            fast_message_gate: false,
            prefill_bm5_attn: false,
            fast_ops: false,
            fast_ops_v2: false,
            fast_moe_align: false,
            moe_m64: false,
            attnres_vec4: false,
            skinny_bf16_gemm: false,
            skinny_bf16_m4: false,
            skinny_bf16_tc_reg: false,
            skinny_bf16_tc_reg_m4: false,
            attnres_smallm: false,
            moe_sconv_par8: false,
            packed_qkv_prep: false,
            fast_sconv_v3: false,
            attnres_v3: false,
            batched_message_gate: false,
            prefill_bm20_attn: false,
            bm20_multiwave_attn: false,
            bm20_weighted_attn: false,
            global_bm20_fast: false,
            swa_bm20_tc: false,
            swa_bm20_split_fast: false,
            fast_attn_merge: false,
            mgate_vec4: false,
            autotune_cublaslt: false,
            prefill_bm80_attn: false,
            verify_bm5_attn: false,
            marlin_e128_select: false,
            marlin_m16_moe: false,
            marlin_m32_moe: false,
            marlin_m32_n256_moe: false,
            mxfp8_s3_moe: false,
            moe_fused_swiglu: false,
            moe_fused_router: false,
            fast_router_m64: false,
            fast_router_gemm: false,
            fused_moe_sconv: false,
            fused_moe_sconv_v2: false,
            swa_splitk_attn: false,
            swa_splitk_fast: false,
            cublaslt_autotune_startup: false,
            cublaslt_tuning: None,
            capture_dspark_taps: true,
            cublaslt_library: None,
            host_dir: None,
            host_tensors: None,
            verified_ranges: None,
            defer_page_cache_drop: false,
            #[cfg(test)]
            use_mock_blas: false,
        }
    }
}

#[derive(Clone, Copy)]
enum GemmOutput {
    Bf16,
    F32,
}

impl Inkling2ExecutorOptions {
    fn skinny_gemm_kernel(
        &self,
        [m, n, k]: [usize; 3],
        output: GemmOutput,
    ) -> Option<&'static str> {
        let scalar_max_rows = if !self.skinny_bf16_gemm {
            0
        } else if self.skinny_bf16_tc_reg_m4 {
            3
        } else if self.skinny_bf16_m4 || self.skinny_bf16_tc_reg {
            4
        } else {
            8
        };
        let scalar = (1..=scalar_max_rows).contains(&m);
        match (output, n, k) {
            (GemmOutput::F32, _, GATE_RANK) => scalar.then_some(SKINNY_BATCHED_K64),
            (GemmOutput::Bf16, 1..=255, 256..) => scalar.then_some(SKINNY_BATCHED_SMALLN),
            (output, 256.., 256..) => {
                if scalar {
                    Some(match output {
                        GemmOutput::Bf16 => SKINNY_BF16,
                        GemmOutput::F32 => SKINNY_F32,
                    })
                } else if self.skinny_bf16_tc_reg && (1..=16).contains(&m) {
                    Some(match output {
                        GemmOutput::Bf16 => SKINNY_TC_REG_BF16,
                        GemmOutput::F32 => SKINNY_TC_REG_F32,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn use_fast_router_gemm(&self, m: usize) -> bool {
        self.fast_router_gemm && m <= 16
    }

    fn max_moe_align_block(&self) -> u32 {
        if self.moe_m64 && self.max_step_tokens >= M64_MIN_TOKENS {
            64
        } else if self.marlin_m32_moe {
            32
        } else if self.marlin_m16_moe {
            16
        } else {
            8
        }
    }

    fn validate(&self) -> Result<(), ExecutorError> {
        if !(0.0..=2.0).contains(&self.loop_cd_omega) {
            return Err(ExecutorError::Manifest(
                "LoopCD omega must be finite and in 0.0..=2.0".to_owned(),
            ));
        }
        if !self.loop_cd_logits && self.loop_cd_omega != 0.0 {
            return Err(ExecutorError::Manifest(
                "LoopCD omega requires --inkling-loop-cd-logits".to_owned(),
            ));
        }
        validate_loop_cd_control_ids(&self.loop_cd_control_token_ids)?;

        for (requested, requirement_met, message) in [
            (
                self.skinny_bf16_m4,
                self.skinny_bf16_gemm,
                "--inkling-skinny-bf16-m4 requires --inkling-skinny-bf16-gemm",
            ),
            (
                self.skinny_bf16_tc_reg_m4,
                self.skinny_bf16_gemm && self.skinny_bf16_tc_reg,
                "--inkling-skinny-bf16-tc-reg-m4 requires --inkling-skinny-bf16-gemm and --inkling-skinny-bf16-tc-reg",
            ),
            (
                self.swa_bm20_split_fast,
                self.prefill_bm20_attn && self.swa_splitk_fast && self.bm20_multiwave_attn,
                "--inkling-swa-bm20-split-fast requires --inkling-prefill-bm20, --inkling-swa-splitk-fast, and --inkling-bm20-multiwave",
            ),
            (
                self.global_bm20_fast,
                !self.prefill_bm80_attn,
                "--inkling-global-bm20-fast conflicts with --inkling-prefill-bm80",
            ),
            (
                self.global_bm20_fast,
                self.prefill_bm20_attn && self.bm20_weighted_attn,
                "--inkling-global-bm20-fast requires --inkling-prefill-bm20 and --inkling-bm20-weighted",
            ),
            (
                self.fast_router_m64,
                self.moe_fused_router && self.fast_moe_align,
                "--inkling-fast-router-m64 requires --inkling-moe-fused-router and --inkling-fast-moe-align",
            ),
            (
                self.swa_bm20_split_fast,
                !self.swa_bm20_tc,
                "--inkling-swa-bm20-split-fast conflicts with --inkling-swa-bm20-tc",
            ),
            (
                self.serve_graph_buckets,
                self.cuda_graph,
                "--inkling-serve-graphs requires --cuda-graph",
            ),
            (
                self.serve_graph_buckets,
                !self.full_graph_buckets,
                "--inkling-serve-graphs and --inkling-full-graphs are mutually exclusive",
            ),
            (
                self.moe_sconv_par8,
                self.fused_projections,
                "--inkling-moe-sconv-par8 requires --inkling-fused-proj",
            ),
            (
                self.moe_sconv_par8,
                self.fast_ops,
                "--inkling-moe-sconv-par8 requires --inkling-fast-ops",
            ),
            (
                self.fast_ops_v2,
                self.fast_ops,
                "--inkling-fast-ops-v2 requires --inkling-fast-ops",
            ),
            (
                self.packed_qkv_prep,
                self.fused_projections,
                "--inkling-packed-qkv-prep requires --inkling-fused-proj",
            ),
            (
                self.fast_sconv_v3,
                self.fast_ops_v2 && self.fused_projections,
                "--inkling-fast-sconv-v3 requires --inkling-fast-ops-v2 and --inkling-fused-proj",
            ),
            (
                self.attnres_v3,
                self.fast_ops,
                "--inkling-attnres-v3 requires --inkling-fast-ops",
            ),
            (
                self.swa_splitk_fast,
                self.swa_splitk_attn || self.swa_bm20_split_fast,
                "--inkling-swa-splitk-fast requires --inkling-swa-splitk",
            ),
            (
                self.batched_message_gate,
                self.fast_ops_v2 && self.fused_projections,
                "--inkling-batched-mgate requires --inkling-fast-ops-v2 and --inkling-fused-proj",
            ),
            (
                self.prefill_bm80_attn,
                !self.prefill_bm5_attn,
                "--inkling-prefill-bm5 and --inkling-prefill-bm80 are mutually exclusive",
            ),
            (
                self.marlin_m32_n256_moe,
                self.marlin_m32_moe,
                "--inkling-moe-m32-n256 requires --inkling-moe-m32",
            ),
            (
                self.bm20_multiwave_attn,
                self.prefill_bm20_attn,
                "--inkling-bm20-multiwave requires --inkling-prefill-bm20",
            ),
            (
                self.bm20_weighted_attn,
                self.prefill_bm20_attn,
                "--inkling-bm20-weighted requires --inkling-prefill-bm20",
            ),
            (
                self.swa_bm20_tc,
                self.prefill_bm20_attn,
                "--inkling-swa-bm20-tc requires --inkling-prefill-bm20",
            ),
            (
                self.mgate_vec4,
                self.fast_ops,
                "--inkling-mgate-vec4 requires --inkling-fast-ops",
            ),
        ] {
            if requested && !requirement_met {
                return Err(ExecutorError::Manifest(message.to_owned()));
            }
        }
        if self.prefill_bm5_attn && self.prefill_bm20_attn {
            return Err(ExecutorError::Manifest(
                "--inkling-prefill-bm5 and --inkling-prefill-bm20 are mutually exclusive"
                    .to_owned(),
            ));
        }
        if (self.prefill_bm5_attn || self.prefill_bm20_attn || self.prefill_bm80_attn)
            && self.max_step_tokens <= 1
        {
            return Err(ExecutorError::Manifest(
                "grouped prefill attention requires max_step_tokens > 1".to_owned(),
            ));
        }
        if !(1..=MAX_SLOTS_LIMIT).contains(&self.max_slots) {
            return Err(ExecutorError::InvalidPackage(format!(
                "max_slots must be in 1..={MAX_SLOTS_LIMIT}, got {}",
                self.max_slots
            )));
        }
        if !(1..=MAX_CONTEXT_LIMIT).contains(&self.max_context) {
            return Err(ExecutorError::InvalidPackage(format!(
                "max_context must be in 1..={MAX_CONTEXT_LIMIT}, got {}",
                self.max_context
            )));
        }
        if !(1..=MAX_STEP_TOKENS_LIMIT).contains(&self.max_step_tokens) {
            return Err(ExecutorError::InvalidPackage(format!(
                "max_step_tokens must be in 1..={MAX_STEP_TOKENS_LIMIT}, got {}",
                self.max_step_tokens
            )));
        }
        Ok(())
    }
}

/// Deterministic device memory accounting for `Inkling2Executor`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Inkling2VramFootprint {
    pub weights_bytes: usize,
    pub swa_kv_bytes: usize,
    pub global_kv_bytes: usize,
    pub sconv_state_bytes: usize,
    pub sconv_window_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

impl Inkling2VramFootprint {
    /// Exact resident GPU weight bytes for all 781 device-resident Inkling-2-Mini tensors
    /// (`model.llm.embed.weight` is kept host-backed for zero-VRAM O(1) row staging).
    pub const fn model_weights_bytes() -> usize {
        Self::model_weights_bytes_for(true)
    }

    pub const fn model_weights_bytes_for(dual_w13_global_scale: bool) -> usize {
        // Top-level GPU tensors (53 tensors; embed.weight is host-backed):
        // embed_norm, norm, unembed, output_query, 19 SWA attn_queries, 4 Global attn_queries,
        // 24 mlp_queries, packed message_queries [12, 4, H].
        let top_bf16 = (HIDDEN_SIZE + HIDDEN_SIZE + VOCAB_SIZE * HIDDEN_SIZE) * 2;
        let top_f32 = (HIDDEN_SIZE
            + 19 * HIDDEN_SIZE
            + 4 * 3 * HIDDEN_SIZE
            + NUM_LAYERS * HIDDEN_SIZE
            + CORE_LEN * 4 * HIDDEN_SIZE)
            * 4;

        // Per-layer common across all 24 layers:
        let per_layer_common_bf16 = (Q_DIM * HIDDEN_SIZE
            + KV_DIM * HIDDEN_SIZE
            + KV_DIM * HIDDEN_SIZE
            + R_DIM * HIDDEN_SIZE
            + HIDDEN_SIZE * Q_DIM
            + Q_DIM * HIDDEN_SIZE
            + HEADS * HIDDEN_SIZE
            + HEADS * HEAD_DIM
            + HEADS * D_REL
            + D_REL * REL_EXTENT
            + HIDDEN_SIZE * SCONV_K
            + HIDDEN_SIZE
            + HIDDEN_SIZE * SCONV_K
            + NUM_EXPERTS * HIDDEN_SIZE)
            * 2;
        let per_layer_common_f32 = NUM_EXPERTS * 4;
        let all_common = NUM_LAYERS * (per_layer_common_bf16 + per_layer_common_f32);

        // SWA-only (20 layers): attn_norm, k_sconv.weight, v_sconv.weight
        let swa_only = 20 * (HIDDEN_SIZE + 2 * KV_DIM * SCONV_K) * 2;

        // Global-only (4 layers): q/k/v_input_norm, k/v static_w, k/v weight_proj
        let global_only =
            4 * (3 * HIDDEN_SIZE + 2 * SCONV_K * KV_DIM + 2 * KV_HEADS * SCONV_K * HIDDEN_SIZE) * 2;

        // Looped core controllers (12 layers x 4 branches): down [64, 4608], forget/gain [2304, 64]
        let controllers =
            CORE_LEN * 4 * (GATE_RANK * 2 * HIDDEN_SIZE + 2 * HIDDEN_SIZE * GATE_RANK) * 2;

        // NVFP4 experts (20 layers, repacked sizes equal raw + [128] or [128, 2] f32 globals each)
        let nvfp4_global_bytes = if dual_w13_global_scale {
            2 * NUM_EXPERTS * 4
        } else {
            NUM_EXPERTS * 4
        };
        let nvfp4_per_layer = NUM_EXPERTS * W13_OUT * (HIDDEN_SIZE / 2)
            + NUM_EXPERTS * W13_OUT * (HIDDEN_SIZE / 16)
            + nvfp4_global_bytes
            + NUM_EXPERTS * HIDDEN_SIZE * (INTERMEDIATE_SIZE / 2)
            + NUM_EXPERTS * HIDDEN_SIZE * (INTERMEDIATE_SIZE / 16)
            + nvfp4_global_bytes;
        let nvfp4 = NVFP4_LAYER_COUNT * nvfp4_per_layer;

        // MXFP8 experts (4 layers, repacked sizes equal raw)
        let mxfp8_per_layer = NUM_EXPERTS * W13_OUT * HIDDEN_SIZE
            + NUM_EXPERTS * W13_OUT * (HIDDEN_SIZE / 32)
            + NUM_EXPERTS * HIDDEN_SIZE * INTERMEDIATE_SIZE
            + NUM_EXPERTS * HIDDEN_SIZE * (INTERMEDIATE_SIZE / 32);
        let mxfp8 = (NUM_LAYERS - NVFP4_LAYER_COUNT) * mxfp8_per_layer;

        top_bf16 + top_f32 + all_common + swa_only + global_only + controllers + nvfp4 + mxfp8
    }

    /// Computes deterministic baseline device byte totals assuming legacy 1024-row SWA rings,
    /// m8 MoE scratch, and full M-row FP32 logits. Use [Self::estimate_for_options] for
    /// exact option- and pack-aware totals.
    pub fn estimate(
        max_slots: usize,
        max_context: usize,
        max_step_tokens: usize,
        sms: i32,
        capture_dspark_taps: bool,
    ) -> Result<Self, ExecutorError> {
        Self::estimate_with_layout(
            &Inkling2ExecutorOptions {
                max_slots,
                max_context,
                max_step_tokens,
                capture_dspark_taps,
                ..Inkling2ExecutorOptions::default()
            },
            sms,
            SLIDING_WINDOW,
            1,
            true,
        )
    }

    /// Computes exact resident device bytes for the executor's weights, state, and scratch.
    /// Pass pack-resolved options, including the MoE capacity of any forced Marlin tile
    /// and whether optional BM5 prefill is available, plus the package's verify length.
    pub fn estimate_for_options(
        options: &Inkling2ExecutorOptions,
        sms: i32,
        swa_slot_stride_supported: bool,
        max_verify_len: usize,
    ) -> Result<Self, ExecutorError> {
        options.validate()?;
        Self::estimate_with_layout(
            options,
            sms,
            swa_ring_stride(options.max_step_tokens, swa_slot_stride_supported),
            max_verify_len,
            true,
        )
    }

    fn estimate_with_layout(
        options: &Inkling2ExecutorOptions,
        sms: i32,
        swa_ring_stride: usize,
        max_verify_len: usize,
        dual_w13_global_scale: bool,
    ) -> Result<Self, ExecutorError> {
        let mul = |a: usize, b: usize| -> Result<usize, ExecutorError> {
            a.checked_mul(b).ok_or_else(|| {
                ExecutorError::InvalidPackage("Inkling2 VRAM footprint overflow".to_owned())
            })
        };
        let add = |a: usize, b: usize| -> Result<usize, ExecutorError> {
            a.checked_add(b).ok_or_else(|| {
                ExecutorError::InvalidPackage("Inkling2 VRAM footprint overflow".to_owned())
            })
        };

        let max_slots = options.max_slots;
        // Fused projections and batched MessageGate pack existing weights at their original size.
        // Fast ops additionally retain a packed copy of the three norms in each Global layer.
        let packed_norm_bytes = if options.fast_ops {
            (NUM_LAYERS / ATTN_RES_BLOCK_SIZE) * 3 * HIDDEN_SIZE * size_of::<u16>()
        } else {
            0
        };
        let weights_bytes =
            Self::model_weights_bytes_for(dual_w13_global_scale) + packed_norm_bytes;
        // 40 SWA visits x 2 (K, V) x [max_slots, swa_ring_stride, 8, 128] BF16
        let swa_kv_bytes = mul(
            NUM_SWA_VISITS * 2,
            mul(max_slots, swa_ring_stride * KV_DIM * 2)?,
        )?;
        // 8 Global visits x 2 (K, V) x [max_slots, max_context, 8, 128] BF16
        let global_kv_bytes = mul(
            NUM_GLOBAL_VISITS * 2,
            mul(max_slots, mul(options.max_context, KV_DIM * 2)?)?,
        )?;
        // 48 visits x [max_slots, 3, 2*1024 + 2*2304] FP32
        let sconv_channels_per_visit = 2 * KV_DIM + 2 * HIDDEN_SIZE;
        let sconv_state_bytes = mul(
            NUM_VISITS,
            mul(max_slots, SCONV_STATE_LEN * sconv_channels_per_visit * 4)?,
        )?;
        // 48 visits x [max_slots, 3 + 8, 2*1024 + 2*2304] FP32
        let sconv_window_bytes = mul(
            NUM_VISITS,
            mul(
                max_slots,
                SCONV_WINDOW_STRIDE * sconv_channels_per_visit * 4,
            )?,
        )?;

        let m = options.max_step_tokens;
        let max_block = options.max_moe_align_block();
        let marlin_locks_bytes = sms.max(1) as usize * 4 * 4;
        let marlin_scale_max_bytes = 4;
        let swa_rollback_bytes = mul(
            NUM_SWA_VISITS * 2,
            mul(max_slots, MAX_SPEC_TOKENS * KV_DIM * 2)?,
        )?;
        let sconv_zero_src_bytes = SCONV_STATE_LEN * HIDDEN_SIZE * 4;
        let dspark_taps_per_token = if options.capture_dspark_taps {
            DSPARK_TAP_VISITS.len() * HIDDEN_SIZE * size_of::<u16>()
        } else {
            0
        };
        let packed_norm_per_token = if options.fast_ops {
            3 * HIDDEN_SIZE * size_of::<u16>()
        } else {
            0
        };
        let group_bytes_per_token = if prefill_groups_enabled(options) {
            2 * size_of::<i32>()
        } else {
            0
        };
        let step_scratch_per_token =
            // input_embed, x_bf16, norm_q/k/v, o_proj, attn_sconv, mlp_in, moe_reduced,
            // mlp_sconv, final_normed (11 x [M, H] bf16)
            11 * HIDDEN_SIZE * 2
            // x_f32, residual_f32, pre_loop_x, prev_blocks, prev_partial, mg_forget, mg_gain,
            // attn_sconv_f32, mlp_hidden, mlp_gated, mlp_sconv_f32, final_pre_norm,
            // const_zeros, const_twenty (14 x [M, H] f32)
            + 14 * HIDDEN_SIZE * 4
            // blocks_f32 (4), attn_res_out (3), msg_out (4), mg_parts (3) = 14 x [M, H] f32
            + (MAX_ATTN_RES_BLOCKS + 3 + 4 + 3) * HIDDEN_SIZE * 4
            // mg_cat [M, 2*H] bf16 + mg_gate [M, 64] bf16
            + (2 * HIDDEN_SIZE + GATE_RANK) * 2
            // q_proj, q_ready, gate_attn, attn_out (4 x [M, Q_DIM] bf16)
            + 4 * Q_DIM * 2
            // k_proj, k_sconv, v_proj, v_sconv (4 x [M, KV_DIM] bf16)
            + 4 * KV_DIM * 2
            // k_dyn, v_dyn (2 x [M, 32] bf16)
            + 2 * KV_HEADS * SCONV_K * 2
            // r_proj, r_ready (2 x [M, R_DIM] bf16)
            + 2 * R_DIM * 2
            // sink [M, 24] bf16
            + HEADS * 2
            // global split partials O, m, l
            + GLOBAL_ATTN_MAX_SPLITS * HEADS * (HEAD_DIM + 2) * 4
            // router_logits [M, 128] bf16 + topk_ids/weights [M, 8] (i32+f32)
            + NUM_EXPERTS * 2
            + 2 * TOP_K * 4
            // MoE intermediates: gate_up [M*8, 2304], act [M*8, 1152], partial [M*8, 2304] bf16
            + TOP_K * (W13_OUT + INTERMEDIATE_SIZE + HIDDEN_SIZE) * 2
            // Softcapped top-64 split/merge scratch + outputs
            + TOPK_SPLITS * TOPK_CANDIDATES * 8
            + TOPK_SPLITS * 4
            + 2 * TOPK_CANDIDATES * 4
            + 4
            // Staged token slot IDs and positions
            + 2 * size_of::<i32>()
            + dspark_taps_per_token + packed_norm_per_token + group_bytes_per_token;
        let step_scratch_bytes = mul(m, step_scratch_per_token)?;
        let logits_bytes = mul(
            logits_f32_elements(options, max_verify_len),
            size_of::<f32>(),
        )?;
        let marlin_c_tmp_bytes = marlin_c_tmp_elements(sms, m, max_block) * size_of::<f32>();
        let align_bytes =
            (align_tokens_capacity(m, max_block) + align_blocks_capacity(m, max_block) + 1)
                * size_of::<i32>();
        let commit_table_bytes = if options.fast_ops {
            NUM_VISITS * 4 * (2 * size_of::<u64>() + size_of::<i32>())
        } else {
            0
        };
        let swiglu_caps_bytes = if options.moe_fused_swiglu {
            2 * size_of::<f32>()
        } else {
            0
        };

        let loop_cd_bytes = if options.loop_cd_logits {
            let residual_bytes = mul(m, 4 * HIDDEN_SIZE * size_of::<f32>())?;
            let coda_state_bytes = mul(
                max_slots,
                (NUM_VISITS - CODA_START)
                    * SCONV_STATE_LEN
                    * (2 * KV_DIM + 2 * HIDDEN_SIZE)
                    * size_of::<f32>(),
            )?;
            let stats_bytes = mul(
                max_logit_rows(options, max_verify_len),
                TOPK_SPLITS * 4 * size_of::<f32>(),
            )?;
            [
                residual_bytes,
                coda_state_bytes,
                logits_bytes,
                stats_bytes,
                m,
                LOOP_CD_CONTROL_WORDS * size_of::<u32>(),
            ]
            .into_iter()
            .try_fold(0, add)?
        } else {
            0
        };

        let mut scratch_bytes = CUBLAS_WORKSPACE_BYTES;
        for part in [
            marlin_c_tmp_bytes,
            marlin_locks_bytes,
            marlin_scale_max_bytes,
            swa_rollback_bytes,
            sconv_zero_src_bytes,
            step_scratch_bytes,
            logits_bytes,
            align_bytes,
            commit_table_bytes,
            swiglu_caps_bytes,
            loop_cd_bytes,
            // Request/commit metadata and dummy non-null buffers.
            (4 * max_slots + 1) * 4,
            1 + 2 + 4 + 4,
        ] {
            scratch_bytes = add(scratch_bytes, part)?;
        }

        let mut total_bytes = weights_bytes;
        for part in [
            swa_kv_bytes,
            global_kv_bytes,
            sconv_state_bytes,
            sconv_window_bytes,
            scratch_bytes,
        ] {
            total_bytes = add(total_bytes, part)?;
        }

        Ok(Self {
            weights_bytes,
            swa_kv_bytes,
            global_kv_bytes,
            sconv_state_bytes,
            sconv_window_bytes,
            scratch_bytes,
            total_bytes,
        })
    }

    fn to_device_footprint(self) -> DeviceFootprint {
        DeviceFootprint {
            weights: self.weights_bytes,
            gdn_state: self.sconv_state_bytes + self.sconv_window_bytes,
            qsa_cache: self.swa_kv_bytes + self.global_kv_bytes,
            qsa_scratch: 0,
            ple_state: 0,
            step_scratch: self.scratch_bytes.saturating_sub(CUBLAS_WORKSPACE_BYTES),
            layer_inputs: 0,
            cublas_workspace: CUBLAS_WORKSPACE_BYTES,
            reserve: DEVICE_RESERVE_BYTES,
        }
    }
}

impl fmt::Display for Inkling2VramFootprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const GIB: f64 = (1_u64 << 30) as f64;
        write!(
            f,
            "weights={:.3}GiB swa_kv={:.3}GiB global_kv={:.3}GiB sconv_state={:.3}GiB sconv_window={:.3}GiB scratch={:.3}GiB total={:.3}GiB",
            self.weights_bytes as f64 / GIB,
            self.swa_kv_bytes as f64 / GIB,
            self.global_kv_bytes as f64 / GIB,
            self.sconv_state_bytes as f64 / GIB,
            self.sconv_window_bytes as f64 / GIB,
            self.scratch_bytes as f64 / GIB,
            self.total_bytes as f64 / GIB,
        )
    }
}

/// Handle to one admitted Inkling-2 request slot.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Inkling2Request {
    slot: u8,
    generation: u64,
}

impl Inkling2Request {
    pub fn slot_index(self) -> usize {
        usize::from(self.slot)
    }
}

/// Per-request token input for a single prefill, decode, or speculative verify step.
#[derive(Clone, Debug)]
pub struct Inkling2StepRequest {
    pub request: Inkling2Request,
    pub token_ids: Vec<i32>,
}

/// Output of one batched forward step (`step` or `step_verify`).
#[derive(Clone, Debug)]
pub struct Inkling2StepOutput {
    pub tokens: usize,
    /// Softcapped top-64 FP32 logits per token (`[tokens, 64]`). Empty in argmax-only mode.
    pub topk_logits: Vec<f32>,
    /// Vocabulary indices matching `topk_logits` (`[tokens, 64]`). Empty in argmax-only mode.
    pub topk_ids: Vec<i32>,
    /// Greedy argmax vocabulary index per token (`[tokens]`). Unemitted prefill rows are zero.
    pub argmax: Vec<i32>,
    /// Whether `dspark_taps_device()` was populated with `[tokens, 4, 2304]` BF16 taps `[5, 23, 41, 48]`.
    pub dspark_taps_captured: bool,
}

// ---------------------------------------------------------------------------
// Internal weight, state, and scratch structures
// ---------------------------------------------------------------------------

enum EmbedSource {
    Inline(Vec<u16>),
    DeviceRanges {
        sources: Vec<EmbedRange>,
        zero_tail_bytes: u64,
    },
}

struct EmbedRange {
    file: Arc<File>,
    path: PathBuf,
    offset: u64,
    byte_length: usize,
}

impl EmbedSource {
    fn token_index(token_id: i32) -> Result<usize, ExecutorError> {
        let idx = usize::try_from(token_id)
            .map_err(|_| ExecutorError::InvalidBatch(format!("negative token id {token_id}")))?;
        if idx >= VOCAB_SIZE {
            return Err(ExecutorError::InvalidBatch(format!(
                "token id {token_id} out of range 0..{VOCAB_SIZE}"
            )));
        }
        Ok(idx)
    }

    fn read_row(&self, token_id: i32, dst: &mut [u16]) -> Result<(), ExecutorError> {
        if dst.len() != HIDDEN_SIZE {
            return Err(ExecutorError::InvalidBatch(format!(
                "embed row destination must have {HIDDEN_SIZE} elements, got {}",
                dst.len()
            )));
        }
        let idx = Self::token_index(token_id)?;
        match self {
            Self::Inline(data) => {
                let start = idx * HIDDEN_SIZE;
                dst.copy_from_slice(&data[start..start + HIDDEN_SIZE]);
                Ok(())
            }
            Self::DeviceRanges {
                sources,
                zero_tail_bytes,
            } => {
                let row_bytes = HIDDEN_SIZE * 2;
                let mut row_buf = [0_u8; HIDDEN_SIZE * 2];
                read_device_tensor_slice(
                    sources,
                    *zero_tail_bytes,
                    (idx as u64) * (row_bytes as u64),
                    &mut row_buf,
                )?;
                for (out, chunk) in dst.iter_mut().zip(row_buf.as_chunks::<2>().0) {
                    *out = u16::from_le_bytes(*chunk);
                }
                Ok(())
            }
        }
    }
}

enum MessageGateUpWeights<'ctx> {
    Split {
        forget: DeviceBuffer<'ctx, u16>, // [2304, 64]
        gain: DeviceBuffer<'ctx, u16>,   // [2304, 64]
    },
    Fused {
        forget_gain: DeviceBuffer<'ctx, u16>, // [4608, 64]
    },
}

struct MessageGateDeviceWeights<'ctx> {
    down: DeviceBuffer<'ctx, u16>, // [64, 4608]
    up: MessageGateUpWeights<'ctx>,
}

struct BatchedMessageGateWeights<'ctx> {
    attn_kv_down: DeviceBuffer<'ctx, u16>,
    attn_kv_fg: DeviceBuffer<'ctx, u16>,
    mlp: MessageGateDeviceWeights<'ctx>,
}

enum MessageGateControllers<'ctx> {
    Separate([MessageGateDeviceWeights<'ctx>; 4]),
    Batched(BatchedMessageGateWeights<'ctx>),
}

impl<'ctx> MessageGateControllers<'ctx> {
    fn mlp(&self) -> &MessageGateDeviceWeights<'ctx> {
        match self {
            Self::Separate(branches) => &branches[3],
            Self::Batched(weights) => &weights.mlp,
        }
    }
}

enum LayerQrsgWeights<'ctx> {
    Split {
        wq_du: DeviceBuffer<'ctx, u16>,     // [3072, 2304]
        wr_du: DeviceBuffer<'ctx, u16>,     // [384, 2304]
        sink_proj: DeviceBuffer<'ctx, u16>, // [24, 2304]
        gate_attn: DeviceBuffer<'ctx, u16>, // [3072, 2304]
    },
    Fused {
        wqrsg: DeviceBuffer<'ctx, u16>, // [6552, 2304]
    },
}

enum LayerKvWeights<'ctx> {
    Split {
        wk_dv: DeviceBuffer<'ctx, u16>, // [1024, 2304]
        wv_dv: DeviceBuffer<'ctx, u16>, // [1024, 2304]
    },
    Fused {
        wkv: DeviceBuffer<'ctx, u16>, // [2048, 2304] (non-core SWA layers only)
    },
    GlobalFused {
        wk: DeviceBuffer<'ctx, u16>,
        wv: DeviceBuffer<'ctx, u16>,
    },
}

enum LayerNormAndSconv<'ctx> {
    Swa {
        attn_norm: DeviceBuffer<'ctx, u16>, // [2304]
        k_sconv: DeviceBuffer<'ctx, u16>,   // [1024, 1, 4]
        v_sconv: DeviceBuffer<'ctx, u16>,   // [1024, 1, 4]
    },
    Global {
        packed_norm: Option<DeviceBuffer<'ctx, u16>>,
        q_norm: DeviceBuffer<'ctx, u16>,     // [2304]
        k_norm: DeviceBuffer<'ctx, u16>,     // [2304]
        v_norm: DeviceBuffer<'ctx, u16>,     // [2304]
        k_static_w: DeviceBuffer<'ctx, u16>, // [4, 1024]
        k_weight_proj: Option<DeviceBuffer<'ctx, u16>>,
        v_static_w: DeviceBuffer<'ctx, u16>, // [4, 1024]
        v_weight_proj: Option<DeviceBuffer<'ctx, u16>>,
    },
}

enum LayerExperts<'ctx> {
    Nvfp4 {
        w13_weight: DeviceBuffer<'ctx, u8>,
        w13_scale: DeviceBuffer<'ctx, u8>,
        w13_global: DeviceBuffer<'ctx, f32>,
        w2_weight: DeviceBuffer<'ctx, u8>,
        w2_scale: DeviceBuffer<'ctx, u8>,
        w2_global: DeviceBuffer<'ctx, f32>,
    },
    Mxfp8 {
        w13_weight: DeviceBuffer<'ctx, u8>,
        w13_scale: DeviceBuffer<'ctx, u8>,
        w2_weight: DeviceBuffer<'ctx, u8>,
        w2_scale: DeviceBuffer<'ctx, u8>,
    },
}

struct LayerWeights<'ctx> {
    attn_query: Option<DeviceBuffer<'ctx, f32>>, // None on layer 0; [H] (SWA) or [3, H] (Global)
    mlp_query: DeviceBuffer<'ctx, f32>,          // [H]
    norm_and_sconv: LayerNormAndSconv<'ctx>,
    qrsg: LayerQrsgWeights<'ctx>,
    kv: LayerKvWeights<'ctx>,
    wo_ud: DeviceBuffer<'ctx, u16>,                    // [2304, 3072]
    q_scale: DeviceBuffer<'ctx, u16>,                  // [24, 128]
    rel_scale: DeviceBuffer<'ctx, u16>,                // [24, 16]
    rel_proj: DeviceBuffer<'ctx, u16>,                 // [16, 1024]
    attn_sconv: DeviceBuffer<'ctx, u16>,               // [2304, 1, 4]
    mlp_norm: DeviceBuffer<'ctx, u16>,                 // [2304]
    mlp_sconv: DeviceBuffer<'ctx, u16>,                // [2304, 1, 4]
    gate_weight: DeviceBuffer<'ctx, u16>,              // [128, 2304]
    gate_bias: DeviceBuffer<'ctx, f32>,                // [128]
    controllers: Option<MessageGateControllers<'ctx>>, // Layers 6..18
    experts: LayerExperts<'ctx>,
}

struct ModelWeights<'ctx> {
    embed: EmbedSource,
    embed_norm: DeviceBuffer<'ctx, u16>,      // [2304]
    embed_norm_host: Vec<u16>,                // [2304] host copy for DSpark anchor embed_norm
    norm: DeviceBuffer<'ctx, u16>,            // [2304]
    unembed: DeviceBuffer<'ctx, u16>,         // [201024, 2304]
    output_query: DeviceBuffer<'ctx, f32>,    // [2304]
    message_queries: DeviceBuffer<'ctx, f32>, // [12, 4, 2304] packed [attn, k, v, mlp]
    layers: Vec<LayerWeights<'ctx>>,          // 24 physical layers
}

struct KvPair<'ctx> {
    k: DeviceBuffer<'ctx, u16>,
    v: DeviceBuffer<'ctx, u16>,
}

struct VisitSconvPools<'ctx> {
    k_state: DeviceBuffer<'ctx, f32>,     // [max_slots, 3, 1024]
    v_state: DeviceBuffer<'ctx, f32>,     // [max_slots, 3, 1024]
    attn_state: DeviceBuffer<'ctx, f32>,  // [max_slots, 3, 2304]
    mlp_state: DeviceBuffer<'ctx, f32>,   // [max_slots, 3, 2304]
    k_window: DeviceBuffer<'ctx, f32>,    // [max_slots, 11, 1024]
    v_window: DeviceBuffer<'ctx, f32>,    // [max_slots, 11, 1024]
    attn_window: DeviceBuffer<'ctx, f32>, // [max_slots, 11, 2304]
    mlp_window: DeviceBuffer<'ctx, f32>,  // [max_slots, 11, 2304]
}

#[derive(Clone, Copy, Debug)]
enum VisitKvKind {
    Swa(usize),
    Global(usize),
}

#[derive(Clone, Copy)]
struct SconvShape {
    m: usize,
    b: usize,
    record_window: bool,
    parallel: bool,
}

enum SconvOutput<'ctx, 'a> {
    Bf16(KernelArg<'ctx, 'a>),
    Epilogue {
        residual_in: KernelArg<'ctx, 'a>,
        residual_out: KernelArg<'ctx, 'a>,
        bf16_out: KernelArg<'ctx, 'a>,
        mode: i32,
    },
}

struct SconvCommitTable<'ctx> {
    ptrs: DeviceBuffer<'ctx, u8>,
    channels: DeviceBuffer<'ctx, i32>,
}

struct StatePools<'ctx> {
    swa_kv: Vec<KvPair<'ctx>>,          // 40 SWA KV pools
    swa_rollback_kv: Vec<KvPair<'ctx>>, // 40 x [max_slots, 7, 1024] BF16 ring-wrap backup
    global_kv: Vec<KvPair<'ctx>>,       // 8 Global KV pools
    visit_kv_map: [VisitKvKind; NUM_VISITS],
    sconv: Vec<VisitSconvPools<'ctx>>, // 48 visits x 4 states + 4 windows
    sconv_commit: Option<SconvCommitTable<'ctx>>,
    sconv_zero_src: DeviceBuffer<'ctx, f32>, // [3, 2304] zeroed once at load
}

struct CodaSconvBackup<'ctx> {
    k_state: DeviceBuffer<'ctx, f32>,
    v_state: DeviceBuffer<'ctx, f32>,
    attn_state: DeviceBuffer<'ctx, f32>,
    mlp_state: DeviceBuffer<'ctx, f32>,
}

struct LoopCdScratch<'ctx> {
    pass0_block2_f32: DeviceBuffer<'ctx, f32>,
    pass0_x_f32: DeviceBuffer<'ctx, f32>,
    pass2_block2_f32: DeviceBuffer<'ctx, f32>,
    pass2_x_f32: DeviceBuffer<'ctx, f32>,
    coda_sconv_backup: Vec<CodaSconvBackup<'ctx>>,
    logits_ref_f32: DeviceBuffer<'ctx, f32>,
    part_stats_f32: DeviceBuffer<'ctx, f32>,
    row_active_mask_dev: DeviceBuffer<'ctx, u8>,
    row_active_mask_host: PinnedBuffer<'ctx, u8>,
    control_mask_bits_dev: DeviceBuffer<'ctx, u32>,
}

fn validate_loop_cd_control_ids(ids: &[i32]) -> Result<(), ExecutorError> {
    if let Some(&id) = ids
        .iter()
        .find(|&&id| !(0..VOCAB_SIZE as i32).contains(&id))
    {
        return Err(ExecutorError::Manifest(format!(
            "LoopCD control token ID {id} is outside the vocabulary"
        )));
    }
    Ok(())
}

fn upload_loop_cd_control_mask<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    mask: &DeviceBuffer<'ctx, u32>,
    ids: &[i32],
) -> Result<(), ExecutorError> {
    let mut host = ctx.allocate_pinned::<u32>(LOOP_CD_CONTROL_WORDS)?;
    let words = host.as_mut_slice()?;
    for &id in ids {
        let id = id as usize;
        if id < UNPADDED_VOCAB_SIZE {
            words[id / 32] |= 1 << (id % 32);
        }
    }
    stream.copy_from_host(&host, mask)?;
    Ok(())
}

struct StepScratch<'ctx> {
    loop_cd: Option<LoopCdScratch<'ctx>>,
    cublas_workspace: DeviceBuffer<'ctx, u8>,
    marlin_locks: DeviceBuffer<'ctx, i32>,
    marlin_c_tmp: DeviceBuffer<'ctx, f32>,
    marlin_scale_max: DeviceBuffer<'ctx, u32>,

    const_zeros_f32: DeviceBuffer<'ctx, f32>, // [max_step_tokens, H] = 0.0
    const_twenty_f32: DeviceBuffer<'ctx, f32>, // [max_step_tokens, H] = 20.0 (tanh(20) == 1.0f exact)
    dspark_taps_bf16: Option<DeviceBuffer<'ctx, u16>>, // [max_step_tokens, 4, H]

    input_embed_bf16: DeviceBuffer<'ctx, u16>,
    x_bf16: DeviceBuffer<'ctx, u16>,
    x_f32: DeviceBuffer<'ctx, f32>,
    residual_f32: DeviceBuffer<'ctx, f32>,
    blocks_f32: DeviceBuffer<'ctx, f32>, // [4, max_step_tokens, H]
    pre_loop_x_f32: DeviceBuffer<'ctx, f32>,
    prev_blocks_f32: DeviceBuffer<'ctx, f32>, // [1, max_step_tokens, H]
    prev_partial_f32: DeviceBuffer<'ctx, f32>,
    attn_res_out_f32: DeviceBuffer<'ctx, f32>, // [3, max_step_tokens, H]
    msg_out_f32: DeviceBuffer<'ctx, f32>,      // [4, max_step_tokens, H]
    mg_parts_f32: DeviceBuffer<'ctx, f32>,     // [3, max_step_tokens, H]
    mg_cat_bf16: DeviceBuffer<'ctx, u16>,      // [max_step_tokens, 2*H]
    mg_gate_bf16: DeviceBuffer<'ctx, u16>,     // [max_step_tokens, 64]
    mg_forget_f32: DeviceBuffer<'ctx, f32>,    // [max_step_tokens, H]
    mg_gain_f32: DeviceBuffer<'ctx, f32>,      // [max_step_tokens, H]

    norm_qkv_bf16: Option<DeviceBuffer<'ctx, u16>>,
    norm_q_bf16: DeviceBuffer<'ctx, u16>,
    norm_k_bf16: DeviceBuffer<'ctx, u16>,
    norm_v_bf16: DeviceBuffer<'ctx, u16>,
    q_proj_bf16: DeviceBuffer<'ctx, u16>,
    q_ready_bf16: DeviceBuffer<'ctx, u16>,
    k_proj_bf16: DeviceBuffer<'ctx, u16>,
    k_sconv_bf16: DeviceBuffer<'ctx, u16>,
    v_proj_bf16: DeviceBuffer<'ctx, u16>,
    v_sconv_bf16: DeviceBuffer<'ctx, u16>,
    k_dyn_bf16: DeviceBuffer<'ctx, u16>,
    v_dyn_bf16: DeviceBuffer<'ctx, u16>,
    r_proj_bf16: DeviceBuffer<'ctx, u16>,
    r_ready_bf16: DeviceBuffer<'ctx, u16>,
    sink_bf16: DeviceBuffer<'ctx, u16>,
    gate_attn_bf16: DeviceBuffer<'ctx, u16>,
    attn_out_bf16: DeviceBuffer<'ctx, u16>,
    global_partial_o: DeviceBuffer<'ctx, f32>,
    global_partial_m: DeviceBuffer<'ctx, f32>,
    global_partial_l: DeviceBuffer<'ctx, f32>,
    o_proj_bf16: DeviceBuffer<'ctx, u16>,
    attn_sconv_bf16: DeviceBuffer<'ctx, u16>,
    attn_sconv_f32: DeviceBuffer<'ctx, f32>,

    mlp_hidden_f32: DeviceBuffer<'ctx, f32>,
    mlp_gated_f32: DeviceBuffer<'ctx, f32>,
    mlp_in_bf16: DeviceBuffer<'ctx, u16>,
    router_logits_bf16: DeviceBuffer<'ctx, u16>,
    topk_ids: DeviceBuffer<'ctx, i32>,
    topk_weights: DeviceBuffer<'ctx, f32>,
    sorted_token_ids: DeviceBuffer<'ctx, i32>,
    expert_ids: DeviceBuffer<'ctx, i32>,
    total_tokens_post_pad: DeviceBuffer<'ctx, i32>,
    moe_gate_up_bf16: DeviceBuffer<'ctx, u16>,
    moe_swiglu_caps_f32: Option<DeviceBuffer<'ctx, f32>>,
    moe_act_bf16: DeviceBuffer<'ctx, u16>,
    moe_partial_bf16: DeviceBuffer<'ctx, u16>,
    moe_reduced_bf16: DeviceBuffer<'ctx, u16>,
    mlp_sconv_bf16: DeviceBuffer<'ctx, u16>,
    mlp_sconv_f32: DeviceBuffer<'ctx, f32>,

    final_pre_norm_f32: DeviceBuffer<'ctx, f32>,
    final_normed_bf16: DeviceBuffer<'ctx, u16>,
    logits_f32: DeviceBuffer<'ctx, f32>,
    topk_part_keys: DeviceBuffer<'ctx, u64>,
    topk_part_nan: DeviceBuffer<'ctx, i32>,
    topk_out_logits: DeviceBuffer<'ctx, f32>,
    topk_out_ids: DeviceBuffer<'ctx, i32>,
    argmax_out: DeviceBuffer<'ctx, i32>,

    // Fixed metadata staging buffers (host -> device before graph replay or eager launch).
    slot_ids_dev: DeviceBuffer<'ctx, i32>,
    positions_dev: DeviceBuffer<'ctx, i32>,
    req_slot_ids_dev: DeviceBuffer<'ctx, i32>,
    seq_starts_dev: DeviceBuffer<'ctx, i32>,
    commit_slot_ids_dev: DeviceBuffer<'ctx, i32>,
    commit_accepted_dev: DeviceBuffer<'ctx, i32>,
    group_starts_dev: Option<DeviceBuffer<'ctx, i32>>,
    group_lens_dev: Option<DeviceBuffer<'ctx, i32>>,

    // Reusable pinned host staging buffers.
    input_embed_host: PinnedBuffer<'ctx, u16>,
    slot_ids_host: PinnedBuffer<'ctx, i32>,
    positions_host: PinnedBuffer<'ctx, i32>,
    req_slot_ids_host: PinnedBuffer<'ctx, i32>,
    seq_starts_host: PinnedBuffer<'ctx, i32>,
    commit_slot_ids_host: PinnedBuffer<'ctx, i32>,
    commit_accepted_host: PinnedBuffer<'ctx, i32>,
    group_starts_host: Option<PinnedBuffer<'ctx, i32>>,
    group_lens_host: Option<PinnedBuffer<'ctx, i32>>,
    topk_logits_host: PinnedBuffer<'ctx, f32>,
    topk_ids_host: PinnedBuffer<'ctx, i32>,
    argmax_host: PinnedBuffer<'ctx, i32>,

    // Valid non-null dummy pointers for unused optional Marlin / topk parameters.
    dummy_u8: DeviceBuffer<'ctx, u8>,
    dummy_bf16: DeviceBuffer<'ctx, u16>,
    dummy_f32: DeviceBuffer<'ctx, f32>,
    dummy_i32: DeviceBuffer<'ctx, i32>,
}

#[derive(Clone, Copy, Debug)]
struct PendingVerify {
    pre_verify_pos: i64,
    verify_len: usize,
    swa_wrapped_saved: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotState {
    in_use: bool,
    generation: u64,
    committed_pos: i64,
    pending_verify: Option<PendingVerify>,
}

struct ValidatedStep {
    sequences: Vec<(usize, usize, usize)>, // (slot index, start position, token count)
    total_tokens: usize,
    max_pos: usize,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct GraphBucketKey {
    m: usize,
    batch_seqs: usize,
    record_window: bool,
    moe_sconv_tiles: u32,
    global_splits: u32,
    swa_splits: u32,
    last_row_only: bool,
    argmax_only: bool,
    skip_logits: bool,
    loop_cd_active: bool,
    group_width: u8,
    num_groups: usize,
    global_group_width: u8,
    global_num_groups: usize,
    global_group_offset: usize,
}

// ---------------------------------------------------------------------------
// Inkling2Executor
// ---------------------------------------------------------------------------

pub struct Inkling2Executor<'ctx> {
    context: &'ctx Context,
    stream: Stream<'ctx>,
    blas: Blas<'ctx>,
    kernels: Inkling2Kernels<'ctx>,
    weights: ModelWeights<'ctx>,
    pools: StatePools<'ctx>,
    scratch: StepScratch<'ctx>,
    slots: Vec<SlotState>,
    options: Inkling2ExecutorOptions,
    fused_projections_active: bool,
    prefill_bm5_active: bool,
    swa_ring_stride: usize,
    max_verify_len: usize,
    footprint: Inkling2VramFootprint,
    graphs: HashMap<GraphBucketKey, GraphExec<'ctx>>,
    graph_order: VecDeque<GraphBucketKey>,
    poisoned_reason: Option<String>,
}

impl<'ctx> Inkling2Executor<'ctx> {
    /// Loads and validates an `sm80-exec/v3` `inkling2_loop` execution package,
    /// verifies all CUDA kernel pack manifests and cubin SHA-256 digests, uploads
    /// and preprocesses all 20 NVFP4 + 4 MXFP8 MoE layers, allocates the 48-visit
    /// per-slot state pools, and optionally runs P23 startup-only cuBLASLt tuning.
    pub fn load(
        ctx: &'ctx Context,
        package: &ValidatedPackage<'_>,
        kernel_dirs: &Inkling2KernelDirs,
        options: Inkling2ExecutorOptions,
    ) -> Result<Self, ExecutorError> {
        options.validate()?;
        let max_verify_len = validate_package_shape(package, &options)?;
        if let Some(dir) = options.host_dir.as_deref() {
            validate_checkpoint_config_dir(dir, options.capture_dspark_taps)?;
        }

        if options.moe_m64 && kernel_dirs.marlin_moe_fast.is_none() {
            return Err(ExecutorError::Manifest(
                "--inkling-moe-m64 requires --marlin-moe-fast".to_owned(),
            ));
        }
        if options.moe_fused_swiglu {
            if kernel_dirs.marlin_moe_fast.is_none() {
                return Err(ExecutorError::Manifest(
                    "--inkling-moe-fused-swiglu requires --marlin-moe-fast".to_owned(),
                ));
            }
            if kernel_dirs
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|name| name != "auto")
            {
                return Err(ExecutorError::Manifest(
                    "--inkling-moe-fused-swiglu requires --marlin-moe-fast-config auto".to_owned(),
                ));
            }
        }
        let mut kernels = Inkling2Kernels::load(ctx, kernel_dirs, &options)?;
        for (enabled, flag, pack, names) in [
            (
                options.fast_moe_align,
                "--inkling-fast-moe-align",
                "inkling_moe_cuda",
                &FAST_MOE_ALIGN[..],
            ),
            (
                options.fast_moe_align && options.moe_fused_router,
                "--inkling-fast-moe-align with --inkling-moe-fused-router",
                "inkling_moe_cuda",
                &[FUSED_ROUTER_M8_M64, FUSED_ROUTER_M16_M64][..],
            ),
            (
                options.packed_qkv_prep,
                "--inkling-packed-qkv-prep",
                "inkling_attn_cuda",
                &[PACKED_QKV_PREP][..],
            ),
            (
                options.fast_sconv_v3,
                "--inkling-fast-sconv-v3",
                "inkling_ops_cuda",
                &FAST_SCONV_V3[..],
            ),
        ] {
            if enabled && let Some(name) = names.iter().find(|name| !kernels.has_function(name)) {
                return Err(ExecutorError::Manifest(format!(
                    "{flag} requires {name}; rebuild {pack}"
                )));
            }
        }
        if options.packed_qkv_prep && !kernels.supports_swa_slot_stride(PACKED_QKV_PREP) {
            return Err(ExecutorError::Manifest(format!(
                "{PACKED_QKV_PREP} requires SWA ring stride support"
            )));
        }
        let fused_projections_active =
            options.fused_projections && kernels.has_fused_projection_ops();
        let forced_moe_block_size = kernels.forced_moe_block_size();
        if options.marlin_m16_moe && forced_moe_block_size == Some(8) {
            return Err(ExecutorError::Manifest(
                "--inkling-moe-m16 conflicts with --marlin-moe-fast-config that forces M8"
                    .to_owned(),
            ));
        }
        if options.marlin_m32_moe && matches!(forced_moe_block_size, Some(8 | 16)) {
            return Err(ExecutorError::Manifest(
                "--inkling-moe-m32 conflicts with an M8/M16 --marlin-moe-fast-config".to_owned(),
            ));
        }
        let m16_capacity = options.marlin_m16_moe || forced_moe_block_size == Some(16);
        let m32_capacity = options.marlin_m32_moe || forced_moe_block_size == Some(32);
        let fast_ops_available = kernels.has_fast_ops();
        for (requested, available, flag, requirement) in [
            (
                options.greedy_argmax_fast,
                kernels.has_greedy_argmax_ops(),
                "--inkling-greedy-argmax",
                "both Wave 4 FP32 argmax kernels in inkling_ops_cuda",
            ),
            (
                options.fast_message_gate,
                fused_projections_active && kernels.has_function("message_gate_up_apply_tc_cuda"),
                "--inkling-fast-mgate",
                "--inkling-fused-proj and the Wave 4 MessageGate kernel in inkling_ops_cuda",
            ),
            (
                options.fast_ops,
                fast_ops_available,
                "--inkling-fast-ops",
                "Wave 2 inkling_ops_cuda kernels",
            ),
            (
                options.fast_ops_v2,
                kernels.has_fast_ops_v2(),
                "--inkling-fast-ops-v2",
                "Wave 5 inkling_ops_cuda kernels",
            ),
            (
                options.batched_message_gate,
                fused_projections_active,
                "--inkling-batched-mgate",
                "active --inkling-fused-proj",
            ),
            (
                options.packed_qkv_prep,
                fused_projections_active,
                "--inkling-packed-qkv-prep",
                "active --inkling-fused-proj with the fused projection kernels in inkling_ops_cuda",
            ),
            (
                options.fast_sconv_v3,
                fused_projections_active,
                "--inkling-fast-sconv-v3",
                "active --inkling-fused-proj with the fused projection kernels in inkling_ops_cuda",
            ),
            (
                options.prefill_bm80_attn,
                kernels.has_prefill_bm20_attn() && kernels.has_function(GLOBAL_BM80),
                "--inkling-prefill-bm80",
                "BM20 and Global BM80 attention kernels",
            ),
            (
                options.swa_splitk_fast,
                kernels.has_function(SWA_BM20_SPLIT)
                    && kernels.supports_swa_slot_stride(SWA_BM20_SPLIT),
                "--inkling-swa-splitk-fast",
                "BM20 Split-K SWA attention with SWA ring stride support",
            ),
            (
                options.prefill_bm20_attn,
                kernels.has_prefill_bm20_attn(),
                "--inkling-prefill-bm20",
                "both BM20 attention kernels",
            ),
            (
                options.verify_bm5_attn,
                kernels.has_prefill_bm5_attn(),
                "--inkling-verify-bm5",
                "both BM5 attention kernels",
            ),
            (
                options.marlin_e128_select,
                kernels.has_marlin_moe_fast(),
                "--inkling-moe-e128",
                "--marlin-moe-fast",
            ),
            (
                m16_capacity,
                kernels.has_marlin_moe_fast() && kernels.has_m16_moe(),
                "--inkling-moe-m16 or a forced M16 Marlin tile",
                "--marlin-moe-fast and Wave 2 align16, NVFP4 and MXFP8 kernels",
            ),
            (
                m32_capacity,
                kernels.has_m32_moe()
                    && (!options.moe_fused_swiglu || kernels.has_m32_moe_swiglu()),
                "--inkling-moe-m32 or a forced M32 Marlin tile",
                "--marlin-moe-fast and Wave 6 align32, NVFP4 and MXFP8 kernels for the enabled epilogues",
            ),
            (
                options.mxfp8_s3_moe,
                kernels.has_mxfp8_s3(options.moe_fused_swiglu),
                "--inkling-mxfp8-s3",
                "Wave 6 M8 N128 3-stage MXFP8 kernels for the enabled epilogues",
            ),
            (
                options.marlin_m32_n256_moe,
                kernels.has_m32_n256_moe(options.moe_fused_swiglu),
                "--inkling-moe-m32-n256",
                "Wave 7 M32 N256 NVFP4 and MXFP8 kernels for the enabled epilogues",
            ),
            (
                options.fast_router_gemm,
                kernels.has_function(ROUTER_GEMM),
                "--inkling-fast-router-gemm",
                ROUTER_GEMM,
            ),
            (
                options.fused_moe_sconv,
                kernels.has_function(MOE_SCONV_W16) && kernels.has_function(MOE_REDUCE_VEC8),
                "--inkling-fused-moe-sconv",
                "static_sconv4_moe_epilogue_w16_cuda and moe_reduce_top8_vec8_bf16_cuda",
            ),
            (
                options.swa_bm20_tc,
                [SWA_BM20_TC, SWA_BM20_TC_SPLIT]
                    .into_iter()
                    .all(|name| kernels.supports_swa_slot_stride(name)),
                "--inkling-swa-bm20-tc",
                "both Tensor Core SWA BM20 kernels with ring stride support (rebuild inkling_attn_cuda)",
            ),
            (
                options.fast_attn_merge,
                kernels.has_function(FAST_ATTN_MERGE),
                "--inkling-fast-attn-merge",
                FAST_ATTN_MERGE,
            ),
            (
                options.mgate_vec4,
                [
                    DUAL_RMSNORM_VEC4,
                    BATCHED_DUAL_RMSNORM_VEC4,
                    MGATE_RMSNORM_VEC4,
                ]
                .into_iter()
                .all(|name| kernels.has_function(name)),
                "--inkling-mgate-vec4",
                "all three vec4 MessageGate kernels (rebuild inkling_ops_cuda)",
            ),
            (
                options.bm20_weighted_attn,
                kernels.has_function(GLOBAL_BM20_WEIGHTED),
                "--inkling-bm20-weighted",
                GLOBAL_BM20_WEIGHTED,
            ),
            (
                options.fused_moe_sconv_v2,
                [MOE_SCONV_VEC8, MOE_SCONV_TILED, MOE_SCONV_ADVANCE]
                    .into_iter()
                    .all(|name| kernels.has_function(name)),
                "--inkling-fused-moe-sconv-v2",
                "the Wave 8 MoE sconv epilogue and state advance kernels (rebuild inkling_ops_cuda)",
            ),
            (
                options.fused_moe_sconv_v2 && !fused_projections_active,
                kernels.has_function(MOE_REDUCE_VEC8),
                "--inkling-fused-moe-sconv-v2",
                "moe_reduce_top8_vec8_bf16_cuda when fused projections are inactive",
            ),
            (
                options.attnres_v3,
                kernels.has_function(ATTN_RESIDUAL_V3)
                    && kernels.has_function(ATTN_RESIDUAL_NORM_V3),
                "--inkling-attnres-v3",
                "both Wave 8 AttnRes v3 kernels (rebuild inkling_ops_cuda)",
            ),
            (
                options.moe_fused_swiglu,
                kernels.has_moe_fused_swiglu(m16_capacity),
                "--inkling-moe-fused-swiglu",
                "Wave 3 marlin_moe_fast and inkling_moe_cuda SwiGLU kernels",
            ),
            (
                options.moe_fused_router,
                (1..=options.max_step_tokens.min(FUSED_ROUTER_MAX_TOKENS)).all(|m| {
                    let block = moe_block_size_for_m(forced_moe_block_size, &options, m);
                    block == 32 || kernels.has_function(fused_router_kernel(block))
                }),
                "--inkling-moe-fused-router",
                "Wave 3 inkling_moe_cuda fused router kernels for the enabled tile sizes",
            ),
            (
                options.swa_splitk_attn,
                kernels.has_swa_splitk_attn(),
                "--inkling-swa-splitk",
                "both Wave 3 split SWA kernels and SWA ring stride support",
            ),
        ] {
            if requested && !available {
                return Err(ExecutorError::Manifest(format!(
                    "{flag} requires {requirement}"
                )));
            }
        }
        if options.marlin_m32_n256_moe {
            kernels.enable_m32_n256_moe();
        }
        let prefill_bm5_active = options.prefill_bm5_attn && kernels.has_prefill_bm5_attn();
        let allocation_options = Inkling2ExecutorOptions {
            prefill_bm5_attn: prefill_bm5_active,
            marlin_m16_moe: m16_capacity,
            marlin_m32_moe: m32_capacity,
            ..options.clone()
        };
        let grouped_attn = prefill_groups_enabled(&allocation_options);
        let base_swa_stride_ok = kernels.supports_swa_slot_stride("inkling_qkv_prep_cuda")
            && kernels.supports_swa_slot_stride("inkling_swa_attn_cuda");
        if grouped_attn {
            for name in [
                Some("inkling_qkv_prep_cuda"),
                Some("inkling_swa_attn_cuda"),
                (prefill_bm5_active || options.verify_bm5_attn)
                    .then_some("inkling_swa_prefill_bm5_cuda"),
                (options.prefill_bm20_attn || options.prefill_bm80_attn)
                    .then_some("inkling_swa_prefill_bm20_cuda"),
            ]
            .into_iter()
            .flatten()
            {
                if !kernels.supports_swa_slot_stride(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "rebuild inkling_attn_cuda for grouped SWA: {name} must support a separate SWA ring stride"
                    )));
                }
            }
        }
        let swa_ring_stride = swa_ring_stride(options.max_step_tokens, base_swa_stride_ok);
        if options.loop_cd_logits && swa_ring_stride < SLIDING_WINDOW + options.max_step_tokens {
            let remedy = if base_swa_stride_ok {
                "set max_step_tokens above 1"
            } else {
                "rebuild inkling_attn_cuda with padded SWA ring support"
            };
            return Err(ExecutorError::Manifest(format!(
                "--inkling-loop-cd-logits requires an SWA ring stride of at least SLIDING_WINDOW + max_step_tokens; {remedy}"
            )));
        }
        let sms = kernels.sms();
        let footprint = Inkling2VramFootprint::estimate_with_layout(
            &allocation_options,
            sms,
            swa_ring_stride,
            max_verify_len,
            kernels.has_dual_w13_global_scale(),
        )?;
        let (free, total) = ctx.memory_info()?;
        if footprint.total_bytes.saturating_add(DEVICE_RESERVE_BYTES) > free {
            return Err(ExecutorError::DeviceMemory {
                footprint: footprint.to_device_footprint(),
                free,
                total,
            });
        }

        let stream = ctx.stream()?;
        let mut blas = {
            #[cfg(test)]
            {
                if options.use_mock_blas {
                    Blas::with_library(ctx, crate::cuda::cublaslt::mock::library())?
                } else {
                    Blas::new(ctx, options.cublaslt_library.as_deref())?
                }
            }
            #[cfg(not(test))]
            {
                Blas::new(ctx, options.cublaslt_library.as_deref())?
            }
        };

        if options.batched_message_gate && !blas.supports_strided_batch() {
            return Err(ExecutorError::Manifest(
                "--inkling-batched-mgate requires cublasLtMatrixLayoutSetAttribute".to_owned(),
            ));
        }

        let mut options = options;
        let host_tensors = resolve_host_tensors(package, &options)?;
        let verified_ranges = match (&options.verified_ranges, &host_tensors) {
            (Some(shared), _) => Some(Arc::clone(shared)),
            (None, Some(ht)) => {
                let verified = ht
                    .preverify_device_ranges(None)
                    .map_err(map_host_tensor_error)?;
                Some(Arc::new(verified))
            }
            (None, None) => None,
        };
        let scratch =
            allocate_scratch(ctx, &stream, &kernels, &allocation_options, max_verify_len)?;
        let weights = load_and_preprocess_weights(
            ctx,
            &stream,
            &kernels,
            &scratch.marlin_scale_max,
            package,
            host_tensors.as_ref(),
            verified_ranges.as_deref(),
            fused_projections_active,
            options.fast_ops,
            options.batched_message_gate,
            options.defer_page_cache_drop,
        )?;
        // Drop load-only range digest metadata so steady-state serving retains zero overhead.
        options.verified_ranges = None;
        options.host_tensors = None;
        let pools = allocate_state_pools(ctx, &stream, &options, swa_ring_stride)?;

        // Optional P23 static tuning load + startup-only cuBLASLt autotuning.
        if let Some(tuning) = &options.cublaslt_tuning {
            blas.load_tuning(tuning, CUBLAS_WORKSPACE_BYTES)?;
        }
        if options.cublaslt_autotune_startup && !options.autotune_cublaslt {
            run_startup_cublaslt_autotune(
                &mut blas,
                &stream,
                &weights,
                &scratch,
                &options,
                fused_projections_active,
                max_verify_len,
            )?;
        }

        let slots = vec![
            SlotState {
                in_use: false,
                generation: 0,
                committed_pos: -1,
                pending_verify: None,
            };
            options.max_slots
        ];

        let mut executor = Self {
            context: ctx,
            stream,
            blas,
            kernels,
            weights,
            pools,
            scratch,
            slots,
            options,
            fused_projections_active,
            prefill_bm5_active,
            swa_ring_stride,
            max_verify_len,
            footprint,
            graphs: HashMap::new(),
            graph_order: VecDeque::new(),
            poisoned_reason: None,
        };
        if executor.options.autotune_cublaslt {
            executor.autotune_cublaslt()?;
        }
        if executor.options.serve_graph_buckets {
            let graph_logits: HashSet<_> =
                startup_logit_rows(&executor.options, max_verify_len, true).collect();
            for m in SERVE_GRAPH_WARMUP_MS {
                if m <= executor.options.max_step_tokens {
                    let logit_rows = if graph_logits.contains(&m) { m } else { 0 };
                    executor.preplan_blas_for_step(m, logit_rows)?;
                }
            }
        }
        Ok(executor)
    }

    pub fn vram_footprint(&self) -> Inkling2VramFootprint {
        self.footprint
    }

    pub fn options(&self) -> &Inkling2ExecutorOptions {
        &self.options
    }

    pub fn max_verify_len(&self) -> usize {
        self.max_verify_len
    }

    pub fn max_speculative_tokens(&self) -> usize {
        self.max_verify_len.saturating_sub(1)
    }

    /// Returns `true` while the executor stream is healthy and ready to serve requests.
    /// Becomes `false` if CUDA stream cleanup/drain fails after an error.
    pub fn is_healthy(&self) -> bool {
        self.poisoned_reason.is_none()
    }

    pub(crate) fn check_not_poisoned(&self) -> Result<(), ExecutorError> {
        if let Some(reason) = &self.poisoned_reason {
            return Err(ExecutorError::Cuda(CudaError::Driver {
                operation: "inkling2_executor",
                code: 0,
                name: "EXECUTOR_UNHEALTHY".to_owned(),
                description: format!(
                    "Inkling-2 target executor is unhealthy / out of service after CUDA stream cleanup failed: {reason}"
                ),
            }));
        }
        Ok(())
    }

    pub(crate) fn poison(&mut self, reason: impl Into<String>) {
        if self.poisoned_reason.is_none() {
            self.poisoned_reason = Some(reason.into());
        }
    }

    fn drain_after_error(&mut self) {
        if let Err(err) = self.stream.synchronize() {
            self.poison(err.to_string());
        }
    }

    fn swa_ring_is_padded(&self) -> bool {
        self.swa_ring_stride >= SLIDING_WINDOW + self.options.max_step_tokens
    }

    /// Returns `true` when the 4 IK3 fused projection/epilogue kernels are active.
    pub fn fused_projections_active(&self) -> bool {
        self.fused_projections_active
    }

    /// Returns `true` when the 2 IK2 `BM_Q=5` prefill attention kernels are active.
    pub fn prefill_bm5_active(&self) -> bool {
        self.prefill_bm5_active
    }

    /// Returns `true` when the `marlin_moe_fast` NVFP4 pack is active.
    pub fn marlin_moe_fast_active(&self) -> bool {
        self.kernels.has_marlin_moe_fast()
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|slot| slot.in_use).count()
    }

    pub fn graph_bucket_count(&self) -> usize {
        self.graphs.len()
    }

    pub fn export_cublaslt_tuning(&self) -> CublasLtTuning {
        self.blas.export_tuning()
    }

    /// Device buffer `[M, 4, 2304]` BF16 holding captured DSpark taps `[5, 23, 41, 48]`
    /// from the most recent completed step, when `options.capture_dspark_taps` is enabled.
    pub fn dspark_taps_device(&self) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.scratch.dspark_taps_bf16.as_ref()
    }

    /// CUDA context that owns this executor's device buffers and stream.
    pub fn context(&self) -> &'ctx Context {
        self.context
    }

    /// Protects target tap buffers from reuse while DSpark's absorb stream reads them.
    pub fn order_after_dspark_absorb(
        &self,
        drafter: &super::dspark::DSparkDrafter<'ctx>,
    ) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        drafter.wait_for_absorb_on(&self.stream)
    }

    pub(crate) fn synchronize_stream(&self) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        Ok(self.stream.synchronize()?)
    }

    /// Resident target `model.llm.unembed.weight` (`[201024, 2304]` BF16) on device,
    /// shareable zero-copy with `DSparkDrafter` via `.share()` (`883 MiB` VRAM savings).
    pub fn unembed_device(&self) -> &DeviceBuffer<'ctx, u16> {
        &self.weights.unembed
    }

    /// Host BF16 copy of `model.llm.embed_norm.weight` (`[2304]`).
    pub fn embed_norm_host_bf16(&self) -> &[u16] {
        &self.weights.embed_norm_host
    }

    /// Reads one BF16 token embedding row (`[2304]`) on the host (shared with `DSparkDrafter`).
    pub fn embed_host_row(&self, token_id: i32, dst: &mut [u16]) -> Result<(), ExecutorError> {
        self.weights.embed.read_row(token_id, dst)
    }

    /// Reads `model.llm.embed.weight[token_id]` on the host and applies target `embed_norm`
    /// RMSNorm (`eps = 1e-6`) in BF16, matching `dspark.py` 100% for `DSparkDraftRequest::anchor_embed_bf16`.
    pub fn embed_normed_host_row(
        &self,
        token_id: i32,
        dst: &mut [u16],
    ) -> Result<(), ExecutorError> {
        if dst.len() != HIDDEN_SIZE {
            return Err(ExecutorError::InvalidBatch(format!(
                "embed_normed_host_row destination must have {HIDDEN_SIZE} elements, got {}",
                dst.len()
            )));
        }
        let mut raw = [0_u16; HIDDEN_SIZE];
        self.weights.embed.read_row(token_id, &mut raw)?;
        let normed =
            super::dspark::embed_norm_bf16(&raw, &self.weights.embed_norm_host, RMS_NORM_EPS)?;
        dst.copy_from_slice(&normed);
        Ok(())
    }

    /// Packs selected `(row_start, row_count)` slices from `dspark_taps_device()` contiguously
    /// into `dst` on device and synchronizes the stream so `DSparkDrafter::absorb_committed`
    /// can safely consume `dst` on its own stream. Returns the total number of rows copied.
    pub fn copy_dspark_taps_rows(
        &self,
        ranges: &[(usize, usize)],
        dst: &DeviceBuffer<'ctx, u16>,
    ) -> Result<usize, ExecutorError> {
        let (rows, ready) = self.copy_dspark_taps_rows_async(ranges, dst)?;
        if let Some(event) = ready {
            event.synchronize()?;
        }
        Ok(rows)
    }

    /// Packs tap rows on the executor stream. A consumer on another stream must wait on the event.
    pub fn copy_dspark_taps_rows_async(
        &self,
        ranges: &[(usize, usize)],
        dst: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(usize, Option<Event<'ctx>>), ExecutorError> {
        self.check_not_poisoned()?;
        let taps = self.scratch.dspark_taps_bf16.as_ref().ok_or_else(|| {
            ExecutorError::InvalidBatch("capture_dspark_taps is disabled".to_owned())
        })?;
        let tap_stride = 4 * HIDDEN_SIZE;
        let mut dst_row = 0_usize;
        for &(src_row, count) in ranges {
            if count == 0 {
                continue;
            }
            let src_end = src_row.checked_add(count).ok_or_else(|| {
                ExecutorError::InvalidBatch("dspark taps source range overflow".to_owned())
            })?;
            if src_end > self.options.max_step_tokens {
                return Err(ExecutorError::InvalidBatch(format!(
                    "dspark taps range {src_row}..{src_end} exceeds max_step_tokens={}",
                    self.options.max_step_tokens
                )));
            }
            let dst_end = dst_row.checked_add(count).ok_or_else(|| {
                ExecutorError::InvalidBatch("dspark taps destination range overflow".to_owned())
            })?;
            if dst_end * tap_stride > dst.len() {
                return Err(ExecutorError::InvalidBatch(format!(
                    "dspark taps destination has {} elements, need {}",
                    dst.len(),
                    dst_end * tap_stride
                )));
            }
            self.stream.copy_device_range(
                taps,
                src_row * tap_stride,
                dst,
                dst_row * tap_stride,
                count * tap_stride,
            )?;
            dst_row = dst_end;
        }
        let ready = (dst_row > 0)
            .then(|| self.stream.record_event())
            .transpose()?;
        Ok((dst_row, ready))
    }

    pub fn committed_position(&self, request: Inkling2Request) -> Result<i64, ExecutorError> {
        let slot = self.validate_live_request(request)?;
        Ok(self.slots[slot].committed_pos)
    }

    /// Admits a fresh request slot and zeroes all `48 x 4` `sconv4` states on device.
    pub fn admit(&mut self) -> Result<Inkling2Request, ExecutorError> {
        self.check_not_poisoned()?;
        let Some(slot_idx) = self.slots.iter().position(|slot| !slot.in_use) else {
            return Err(ExecutorError::SlotExhausted);
        };
        if let Err(err) = self.zero_slot_sconv_states(slot_idx) {
            self.drain_after_error();
            return Err(err);
        }
        let slot = &mut self.slots[slot_idx];
        slot.generation = slot.generation.checked_add(1).unwrap_or(1);
        slot.in_use = true;
        slot.committed_pos = -1;
        slot.pending_verify = None;
        Ok(Inkling2Request {
            slot: slot_idx as u8,
            generation: slot.generation,
        })
    }

    /// Releases an admitted request slot.
    pub fn release(&mut self, request: Inkling2Request) -> Result<(), ExecutorError> {
        let slot_idx = usize::from(request.slot);
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return Err(ExecutorError::InvalidRequest);
        };
        if request.generation == 0 || request.generation > slot.generation {
            return Err(ExecutorError::InvalidRequest);
        }
        if !slot.in_use {
            return if request.generation == slot.generation {
                Err(ExecutorError::DoubleRelease)
            } else {
                Err(ExecutorError::InvalidRequest)
            };
        }
        if request.generation != slot.generation {
            return Err(ExecutorError::InvalidRequest);
        }
        slot.in_use = false;
        slot.committed_pos = -1;
        slot.pending_verify = None;
        Ok(())
    }

    /// Forks a committed request slot into a new slot entirely on device (zero host round-trip).
    /// Copies committed `pos`, all 40 SWA KV caches, all 8 Global KV caches up to `pos`, and
    /// all `48 x 4` `sconv4` states. Rejects slots with an uncommitted speculative verify.
    pub fn fork(&mut self, source: Inkling2Request) -> Result<Inkling2Request, ExecutorError> {
        self.check_not_poisoned()?;
        let src_idx = self.validate_live_request(source)?;
        if self.slots[src_idx].pending_verify.is_some() {
            return Err(ExecutorError::StepPending);
        }
        let Some(dst_idx) = self.slots.iter().position(|slot| !slot.in_use) else {
            return Err(ExecutorError::SlotExhausted);
        };
        let committed_pos = self.slots[src_idx].committed_pos;
        let copy_result: Result<(), ExecutorError> = (|| {
            if committed_pos >= 0 {
                let committed_len = (committed_pos + 1) as usize;
                let swa_rows = committed_len.min(self.swa_ring_stride);
                let swa_elems = swa_rows * KV_DIM;
                let swa_stride = self.swa_ring_stride * KV_DIM;
                for kv in &self.pools.swa_kv {
                    self.stream.copy_device_range(
                        &kv.k,
                        src_idx * swa_stride,
                        &kv.k,
                        dst_idx * swa_stride,
                        swa_elems,
                    )?;
                    self.stream.copy_device_range(
                        &kv.v,
                        src_idx * swa_stride,
                        &kv.v,
                        dst_idx * swa_stride,
                        swa_elems,
                    )?;
                }
                let global_elems = committed_len * KV_DIM;
                let global_stride = self.options.max_context * KV_DIM;
                for kv in &self.pools.global_kv {
                    self.stream.copy_device_range(
                        &kv.k,
                        src_idx * global_stride,
                        &kv.k,
                        dst_idx * global_stride,
                        global_elems,
                    )?;
                    self.stream.copy_device_range(
                        &kv.v,
                        src_idx * global_stride,
                        &kv.v,
                        dst_idx * global_stride,
                        global_elems,
                    )?;
                }
            }
            for visit_sconv in &self.pools.sconv {
                let kv_elems = SCONV_STATE_LEN * KV_DIM;
                let h_elems = SCONV_STATE_LEN * HIDDEN_SIZE;
                self.stream.copy_device_range(
                    &visit_sconv.k_state,
                    src_idx * kv_elems,
                    &visit_sconv.k_state,
                    dst_idx * kv_elems,
                    kv_elems,
                )?;
                self.stream.copy_device_range(
                    &visit_sconv.v_state,
                    src_idx * kv_elems,
                    &visit_sconv.v_state,
                    dst_idx * kv_elems,
                    kv_elems,
                )?;
                self.stream.copy_device_range(
                    &visit_sconv.attn_state,
                    src_idx * h_elems,
                    &visit_sconv.attn_state,
                    dst_idx * h_elems,
                    h_elems,
                )?;
                self.stream.copy_device_range(
                    &visit_sconv.mlp_state,
                    src_idx * h_elems,
                    &visit_sconv.mlp_state,
                    dst_idx * h_elems,
                    h_elems,
                )?;
            }
            Ok(())
        })();
        if let Err(err) = copy_result {
            self.drain_after_error();
            return Err(err);
        }

        let dst = &mut self.slots[dst_idx];
        dst.generation = dst.generation.checked_add(1).unwrap_or(1);
        dst.in_use = true;
        dst.committed_pos = committed_pos;
        dst.pending_verify = None;
        Ok(Inkling2Request {
            slot: dst_idx as u8,
            generation: dst.generation,
        })
    }

    #[cfg(test)]
    pub(crate) fn scratch_argmax_address_for_tests(&self) -> u64 {
        self.scratch.argmax_out.address()
    }

    /// Runs a normal prefill or decode step, advancing each request's committed position.
    /// Legacy wrap-split prefill with `prefill_last_row_logits` returns one logit row and one
    /// captured tap row per request, in request order.
    pub fn step(
        &mut self,
        requests: &[Inkling2StepRequest],
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_with_loop_cd_mask(requests, None, false)
    }

    /// Runs a normal step, returning only argmax when the fast path is enabled.
    pub fn step_greedy(
        &mut self,
        requests: &[Inkling2StepRequest],
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_with_loop_cd_mask(requests, None, true)
    }

    /// Applies LoopCD to selected decode rows when enabled. The mask follows flattened token order.
    pub fn step_with_loop_cd_mask(
        &mut self,
        requests: &[Inkling2StepRequest],
        row_active: Option<&[bool]>,
        greedy_only: bool,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_normal(requests, None, row_active, greedy_only)
    }

    pub fn set_loop_cd_control_token_ids(&mut self, ids: &[i32]) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        validate_loop_cd_control_ids(ids)?;
        if let Some(lc) = &self.scratch.loop_cd
            && let Err(err) = upload_loop_cd_control_mask(
                self.context,
                &self.stream,
                &lc.control_mask_bits_dev,
                ids,
            )
        {
            self.drain_after_error();
            return Err(err);
        }
        self.options.loop_cd_control_token_ids = ids.to_vec();
        Ok(())
    }

    /// Runs prefill with one output row per input token, preserving all taps for DSpark absorb.
    /// With `prefill_last_row_logits`, only sequence-final logit rows are populated.
    pub fn step_prefill(
        &mut self,
        requests: &[Inkling2StepRequest],
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_prefill_with_emit(requests, &vec![true; requests.len()], false)
    }

    /// Preserves one output/tap row per token. With last-row logits enabled, only
    /// requests marked for emission populate their final logit row.
    pub fn step_prefill_with_emit(
        &mut self,
        requests: &[Inkling2StepRequest],
        emit_last: &[bool],
        greedy_only: bool,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        if emit_last.len() != requests.len() {
            return Err(ExecutorError::InvalidBatch(
                "prefill emit mask must contain one entry per request".to_owned(),
            ));
        }
        self.step_normal(requests, Some(emit_last), None, greedy_only)
    }

    /// Runs a speculative verification step (up to 8 tokens per request: 1 bonus/seed + up to 7
    /// draft tokens), recording `sconv4` rollback windows and SWA ring backups for [`Self::commit`].
    pub fn step_verify(
        &mut self,
        requests: &[Inkling2StepRequest],
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_verify_with_loop_cd_mask(requests, None, false)
    }

    /// Runs a speculative verification step with the optional argmax-only path.
    pub fn step_verify_greedy(
        &mut self,
        requests: &[Inkling2StepRequest],
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        self.step_verify_with_loop_cd_mask(requests, None, true)
    }

    /// Verifies a speculative block with a mask over flattened anchor and draft inputs.
    pub fn step_verify_with_loop_cd_mask(
        &mut self,
        requests: &[Inkling2StepRequest],
        row_active: Option<&[bool]>,
        greedy_only: bool,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        let batch = self.validate_step(requests, true)?;
        if self.requires_legacy_swa_split(&batch) {
            return Err(ExecutorError::Manifest(
                "rebuild inkling_attn_cuda: legacy 1024-row SWA ring cannot run multi-token step_verify past position 1024".to_owned(),
            ));
        }
        self.run_step_impl(
            requests,
            batch,
            true,
            None,
            greedy_only && self.options.greedy_argmax_fast,
            row_active,
        )
    }

    /// Commits `accepted` speculative draft tokens (`0..=verify_len - 1`) per request:
    /// updates `committed_pos = pre_verify_pos + accepted + 1`, commits all `48 x 4`
    /// `sconv4` pools, and restores any wrapped SWA ring rows overwritten by
    /// rejected draft tokens.
    pub fn commit(&mut self, commits: &[(Inkling2Request, usize)]) -> Result<(), ExecutorError> {
        self.check_not_poisoned()?;
        if commits.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "commit list must not be empty".to_owned(),
            ));
        }
        let mut seen = HashSet::with_capacity(commits.len());
        let mut validated = Vec::with_capacity(commits.len());
        for &(req, accepted) in commits {
            let slot_idx = self.validate_live_request(req)?;
            if !seen.insert(slot_idx) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "duplicate slot {slot_idx} in commit batch"
                )));
            }
            let Some(pending) = self.slots[slot_idx].pending_verify else {
                return Err(ExecutorError::NoStep);
            };
            let max_accepted = pending.verify_len - 1;
            if accepted > max_accepted {
                return Err(ExecutorError::InvalidAcceptance {
                    maximum: max_accepted,
                });
            }
            validated.push((slot_idx, accepted, pending));
        }

        let b = validated.len();
        {
            let slots_host = self.scratch.commit_slot_ids_host.as_mut_slice()?;
            let acc_host = self.scratch.commit_accepted_host.as_mut_slice()?;
            for (i, &(slot_idx, accepted, _)) in validated.iter().enumerate() {
                slots_host[i] = slot_idx as i32;
                acc_host[i] = accepted as i32;
            }
        }
        let gpu_result: Result<(), ExecutorError> = (|| {
            self.stream.copy_from_host_prefix_async(
                &self.scratch.commit_slot_ids_host,
                &self.scratch.commit_slot_ids_dev,
                b,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.scratch.commit_accepted_host,
                &self.scratch.commit_accepted_dev,
                b,
            )?;

            if let Some(table) = &self.pools.sconv_commit {
                let kernel = "sconv4_commit_batched_cuda";
                self.stream.launch(
                    self.kernels.function(kernel),
                    self.kernels.config(
                        kernel,
                        [
                            b as u32,
                            (HIDDEN_SIZE as u32).div_ceil(256),
                            (NUM_VISITS * 4) as u32,
                        ],
                        0,
                    ),
                    &[
                        table.ptrs.as_arg(),
                        table.channels.as_arg(),
                        self.scratch.commit_slot_ids_dev.as_arg(),
                        self.scratch.commit_accepted_dev.as_arg(),
                        (b as i32).into(),
                        ((NUM_VISITS * 4) as i32).into(),
                        (SCONV_WINDOW_STRIDE as i32).into(),
                    ],
                )?;
            } else {
                let commit_fn = self.kernels.function("sconv4_commit_cuda");
                let b_i32 = b as i32;
                let win_stride_i32 = SCONV_WINDOW_STRIDE as i32;
                let kv_cfg = self.kernels.config(
                    "sconv4_commit_cuda",
                    [b as u32, (KV_DIM as u32).div_ceil(256), 1],
                    0,
                );
                let h_cfg = self.kernels.config(
                    "sconv4_commit_cuda",
                    [b as u32, (HIDDEN_SIZE as u32).div_ceil(256), 1],
                    0,
                );
                for visit_sconv in &self.pools.sconv {
                    for (window, state, cfg, c_i32) in [
                        (
                            &visit_sconv.k_window,
                            &visit_sconv.k_state,
                            kv_cfg,
                            KV_DIM as i32,
                        ),
                        (
                            &visit_sconv.v_window,
                            &visit_sconv.v_state,
                            kv_cfg,
                            KV_DIM as i32,
                        ),
                        (
                            &visit_sconv.attn_window,
                            &visit_sconv.attn_state,
                            h_cfg,
                            HIDDEN_SIZE as i32,
                        ),
                        (
                            &visit_sconv.mlp_window,
                            &visit_sconv.mlp_state,
                            h_cfg,
                            HIDDEN_SIZE as i32,
                        ),
                    ] {
                        self.stream.launch(
                            commit_fn,
                            cfg,
                            &[
                                window.as_arg(),
                                state.as_arg(),
                                self.scratch.commit_slot_ids_dev.as_arg(),
                                self.scratch.commit_accepted_dev.as_arg(),
                                b_i32.into(),
                                c_i32.into(),
                                win_stride_i32.into(),
                            ],
                        )?;
                    }
                }
            }

            // Restore any SWA ring rows overwritten by rejected speculative draft tokens.
            for &(slot_idx, accepted, pending) in &validated {
                let keep = accepted + 1;
                if pending.swa_wrapped_saved && keep < pending.verify_len {
                    self.restore_swa_rejected_rows(
                        slot_idx,
                        pending.pre_verify_pos,
                        keep,
                        pending.verify_len,
                    )?;
                }
            }

            self.stream.record_event()?.synchronize()?;
            Ok(())
        })();
        if let Err(err) = gpu_result {
            self.drain_after_error();
            return Err(err);
        }

        for (slot_idx, accepted, pending) in validated {
            let slot = &mut self.slots[slot_idx];
            slot.committed_pos = pending.pre_verify_pos + (accepted as i64) + 1;
            slot.pending_verify = None;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal step orchestration, forward schedule, and CUDA graphs
    // -----------------------------------------------------------------------

    fn validate_step(
        &self,
        requests: &[Inkling2StepRequest],
        verify: bool,
    ) -> Result<ValidatedStep, ExecutorError> {
        self.check_not_poisoned()?;
        if requests.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "step batch must not be empty".to_owned(),
            ));
        }
        let mut seen = HashSet::with_capacity(requests.len());
        let mut total_tokens = 0_usize;
        let mut max_pos = 0_usize;
        let mut sequences = Vec::with_capacity(requests.len());

        for req in requests {
            let slot_idx = self.validate_live_request(req.request)?;
            if !seen.insert(slot_idx) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "duplicate slot {slot_idx} in step batch"
                )));
            }
            if self.slots[slot_idx].pending_verify.is_some() {
                return Err(ExecutorError::StepPending);
            }
            let len = req.token_ids.len();
            if len == 0 {
                return Err(ExecutorError::InvalidBatch(
                    "every step request must supply at least one token".to_owned(),
                ));
            }
            if verify && len > self.max_verify_len {
                return Err(ExecutorError::InvalidBatch(format!(
                    "speculative verify supports at most {} tokens per request for this package, got {len}",
                    self.max_verify_len
                )));
            }
            total_tokens = total_tokens.checked_add(len).ok_or_else(|| {
                ExecutorError::InvalidBatch("step token count overflow".to_owned())
            })?;
            if total_tokens > self.options.max_step_tokens {
                return Err(ExecutorError::InvalidBatch(format!(
                    "step has {total_tokens} tokens, exceeding max_step_tokens={}",
                    self.options.max_step_tokens
                )));
            }
            let start_pos = self.slots[slot_idx].committed_pos + 1;
            let end_pos = start_pos + (len as i64);
            if end_pos > self.options.max_context as i64 {
                return Err(ExecutorError::InvalidBatch(format!(
                    "slot {slot_idx} would reach position {end_pos}, exceeding max_context={}",
                    self.options.max_context
                )));
            }
            max_pos = max_pos.max((end_pos - 1) as usize);
            sequences.push((slot_idx, start_pos as usize, len));
        }
        Ok(ValidatedStep {
            sequences,
            total_tokens,
            max_pos,
        })
    }

    fn requires_legacy_swa_split(&self, batch: &ValidatedStep) -> bool {
        self.swa_ring_stride == SLIDING_WINDOW
            && batch
                .sequences
                .iter()
                .any(|&(_, start_pos, len)| len > 1 && start_pos + len > SLIDING_WINDOW)
    }

    fn step_normal(
        &mut self,
        requests: &[Inkling2StepRequest],
        emit_req_mask: Option<&[bool]>,
        row_active: Option<&[bool]>,
        greedy_only: bool,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        let batch = self.validate_step(requests, false)?;
        let argmax_only = greedy_only && self.options.greedy_argmax_fast;
        if self.requires_legacy_swa_split(&batch) {
            Self::validate_loop_cd_row_mask(row_active, batch.total_tokens)?;
            self.step_legacy_swa(requests, &batch, emit_req_mask, argmax_only)
        } else {
            self.run_step_impl(
                requests,
                batch,
                false,
                emit_req_mask,
                argmax_only,
                row_active,
            )
        }
    }

    fn step_legacy_swa(
        &mut self,
        requests: &[Inkling2StepRequest],
        batch: &ValidatedStep,
        emit_req_mask: Option<&[bool]>,
        argmax_only: bool,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        for req in requests {
            for &token in &req.token_ids {
                EmbedSource::token_index(token)?;
            }
        }

        let b = requests.len();
        let last_row_only = self.options.prefill_last_row_logits && batch.total_tokens > b;
        let compact = last_row_only && emit_req_mask.is_none();
        let tokens = if compact { b } else { batch.total_tokens };
        let capture_taps = self.scratch.dspark_taps_bf16.is_some();
        let mut output = Inkling2StepOutput {
            tokens,
            topk_logits: if argmax_only {
                Vec::new()
            } else {
                vec![0.0; tokens * TOPK_CANDIDATES]
            },
            topk_ids: if argmax_only {
                Vec::new()
            } else {
                vec![0; tokens * TOPK_CANDIDATES]
            },
            argmax: vec![0; tokens],
            dspark_taps_captured: capture_taps,
        };
        let tap_stride = 4 * HIDDEN_SIZE;
        // Each launch overwrites the graph's fixed tap scratch, so accumulate rows separately.
        let staged_taps = capture_taps
            .then(|| self.context.allocate(tokens * tap_stride))
            .transpose()?;

        let mut processed = vec![0; b];
        let mut processed_tokens = 0;
        while processed_tokens < batch.total_tokens {
            let mut sub_reqs = Vec::with_capacity(b);
            let mut destinations = Vec::with_capacity(b);
            let mut request_row = 0;
            for (i, req) in requests.iter().enumerate() {
                let (_, start_pos, len) = batch.sequences[i];
                let offset = processed[i];
                if offset < len {
                    let pos = start_pos + offset;
                    let remaining = len - offset;
                    let count = if pos < SLIDING_WINDOW {
                        (SLIDING_WINDOW - pos).min(remaining)
                    } else {
                        1
                    };
                    sub_reqs.push(Inkling2StepRequest {
                        request: req.request,
                        token_ids: req.token_ids[offset..offset + count].to_vec(),
                    });
                    destinations.push((i, request_row + offset, count, count == remaining));
                    processed[i] += count;
                    processed_tokens += count;
                }
                request_row += len;
            }

            let sub_batch = self.validate_step(&sub_reqs, false)?;
            let sub_emit_mask: Option<Vec<_>> = emit_req_mask.map(|mask| {
                destinations
                    .iter()
                    .map(|&(i, _, _, final_chunk)| final_chunk && mask[i])
                    .collect()
            });
            let sub_output = self.run_step_impl(
                &sub_reqs,
                sub_batch,
                false,
                sub_emit_mask.as_deref(),
                argmax_only,
                None,
            )?;
            let mut source_row = 0;
            for (i, dest_row, count, final_chunk) in destinations {
                let all_rows = (source_row, dest_row, count);
                let logit_rows = if last_row_only {
                    let dst_last = if compact { i } else { dest_row + count - 1 };
                    (final_chunk && emit_req_mask.is_none_or(|mask| mask[i])).then_some((
                        source_row + count - 1,
                        dst_last,
                        1,
                    ))
                } else {
                    Some(all_rows)
                };
                if let Some((src, dst, rows)) = logit_rows {
                    if !argmax_only {
                        let src_topk = src * TOPK_CANDIDATES..(src + rows) * TOPK_CANDIDATES;
                        let dst_topk = dst * TOPK_CANDIDATES..(dst + rows) * TOPK_CANDIDATES;
                        output.topk_logits[dst_topk.clone()]
                            .copy_from_slice(&sub_output.topk_logits[src_topk.clone()]);
                        output.topk_ids[dst_topk].copy_from_slice(&sub_output.topk_ids[src_topk]);
                    }
                    output.argmax[dst..dst + rows]
                        .copy_from_slice(&sub_output.argmax[src..src + rows]);
                }
                let tap_rows = if compact { logit_rows } else { Some(all_rows) };
                if let Some((src, dst, rows)) = tap_rows
                    && let Some((taps, staged)) = self
                        .scratch
                        .dspark_taps_bf16
                        .as_ref()
                        .zip(staged_taps.as_ref())
                {
                    self.stream.copy_device_range(
                        taps,
                        src * tap_stride,
                        staged,
                        dst * tap_stride,
                        rows * tap_stride,
                    )?;
                }
                source_row += count;
            }
        }
        if let Some((taps, staged)) = self
            .scratch
            .dspark_taps_bf16
            .as_ref()
            .zip(staged_taps.as_ref())
        {
            let copy_sync: Result<(), ExecutorError> = (|| {
                self.stream
                    .copy_device_range(staged, 0, taps, 0, tokens * tap_stride)?;
                self.stream.record_event()?.synchronize()?;
                Ok(())
            })();
            if let Err(err) = copy_sync {
                self.drain_after_error();
                return Err(err);
            }
        }
        Ok(output)
    }

    fn sconv_shape(&self, m: usize, b: usize, record_window: bool) -> SconvShape {
        SconvShape {
            m,
            b,
            record_window,
            parallel: self.options.fast_ops && !record_window && m > b,
        }
    }

    fn validate_loop_cd_row_mask(
        row_active: Option<&[bool]>,
        total_tokens: usize,
    ) -> Result<(), ExecutorError> {
        if let Some(mask) = row_active
            && mask.len() != total_tokens
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "LoopCD row mask has {} entries for {total_tokens} input tokens",
                mask.len()
            )));
        }
        Ok(())
    }

    fn run_step_impl(
        &mut self,
        requests: &[Inkling2StepRequest],
        batch: ValidatedStep,
        verify: bool,
        emit_req_mask: Option<&[bool]>,
        argmax_only: bool,
        row_active: Option<&[bool]>,
    ) -> Result<Inkling2StepOutput, ExecutorError> {
        let ValidatedStep {
            sequences: validated,
            total_tokens,
            max_pos,
        } = batch;
        Self::validate_loop_cd_row_mask(row_active, total_tokens)?;

        // Gather token embeddings + metadata into pinned host staging.
        let b = validated.len();
        let prefill_last_row = self.options.prefill_last_row_logits
            && !verify
            && (total_tokens > b || emit_req_mask.is_some_and(|mask| mask.contains(&false)));
        let group_width = match (total_tokens > b, verify) {
            (true, false) if self.options.prefill_bm20_attn || self.options.prefill_bm80_attn => 20,
            (true, false) if self.prefill_bm5_active => PREFILL_BM5_GROUP_SIZE as u8,
            (true, true) if self.options.verify_bm5_attn => PREFILL_BM5_GROUP_SIZE as u8,
            _ => 0,
        };
        let use_grouped_attn = group_width != 0;
        let mut last_rows = Vec::with_capacity(b);
        let mut num_groups = 0;
        let mut global_group_width = group_width;
        let mut global_num_groups = 0;
        let mut global_group_offset = 0;
        {
            let embed_host = self.scratch.input_embed_host.as_mut_slice()?;
            let tok_slots = self.scratch.slot_ids_host.as_mut_slice()?;
            let tok_pos = self.scratch.positions_host.as_mut_slice()?;
            let req_slots = self.scratch.req_slot_ids_host.as_mut_slice()?;
            let seq_starts = self.scratch.seq_starts_host.as_mut_slice()?;

            let mut cursor = 0_usize;
            seq_starts[0] = 0;
            for (req_i, (req, &(slot_idx, start_pos, _len))) in
                requests.iter().zip(&validated).enumerate()
            {
                req_slots[req_i] = slot_idx as i32;
                for (t, &tok_id) in req.token_ids.iter().enumerate() {
                    let row_dst = &mut embed_host[cursor * HIDDEN_SIZE..(cursor + 1) * HIDDEN_SIZE];
                    self.weights.embed.read_row(tok_id, row_dst)?;
                    tok_slots[cursor] = slot_idx as i32;
                    tok_pos[cursor] = (start_pos + t) as i32;
                    cursor += 1;
                }
                seq_starts[req_i + 1] = cursor as i32;
                if prefill_last_row && emit_req_mask.is_none_or(|mask| mask[req_i]) {
                    last_rows.push(cursor - 1);
                }
            }

            if use_grouped_attn {
                let gs_host = self
                    .scratch
                    .group_starts_host
                    .as_mut()
                    .expect("group_starts_host allocated for grouped attention")
                    .as_mut_slice()?;
                let gl_host = self
                    .scratch
                    .group_lens_host
                    .as_mut()
                    .expect("group_lens_host allocated for grouped attention")
                    .as_mut_slice()?;
                let mut stage_groups = |width: usize, mut index: usize| {
                    for seq in seq_starts[..=b].windows(2) {
                        let mut pos = seq[0] as usize;
                        let end = seq[1] as usize;
                        while pos < end {
                            let len = (end - pos).min(width);
                            gs_host[index] = pos as i32;
                            gl_host[index] = len as i32;
                            index += 1;
                            pos += len;
                        }
                    }
                    index
                };
                num_groups = stage_groups(usize::from(group_width), 0);
                global_num_groups = num_groups;
                if self.options.prefill_bm80_attn && group_width == 20 {
                    let count = validated
                        .iter()
                        .map(|&(_, _, len)| len.div_ceil(80))
                        .sum::<usize>();
                    if num_groups + count <= self.options.max_step_tokens {
                        global_group_width = 80;
                        global_group_offset = num_groups;
                        global_num_groups = stage_groups(80, num_groups) - num_groups;
                    }
                }
            }
        }

        let attn_rows = if use_grouped_attn {
            num_groups
        } else {
            total_tokens
        };
        let global_rows = if use_grouped_attn {
            global_num_groups
        } else {
            total_tokens
        };
        let sms = self.kernels.sms();
        let global_splits = if self.options.bm20_multiwave_attn && global_group_width == 20 {
            global_bm20_multiwave_splits(global_rows, max_pos, sms)
        } else {
            global_attn_splits(global_rows, max_pos, sms)
        };
        // Live SM80 A100 profiling: BM20 Split-K cuts 32K prefill by -538 ms (+7.0%), while
        // keeping Wave-3 tiles > 6 threshold on BM1/BM5 preserves short-window speculative
        // acceptance (1.570 / 3.125) without adding merge-kernel overhead at <= 6 tiles.
        let swa_splits = if self.options.bm20_multiwave_attn
            && self.options.swa_splitk_fast
            && group_width == 20
        {
            swa_bm20_multiwave_splits(num_groups, max_pos, SLIDING_WINDOW, sms)
        } else if self.options.swa_splitk_fast && group_width == 20 {
            swa_bm20_attn_splits(num_groups, max_pos, SLIDING_WINDOW, sms)
        } else if self.options.swa_splitk_attn && group_width != 20 {
            swa_attn_splits(attn_rows, max_pos, SLIDING_WINDOW, sms)
        } else {
            1
        };
        let prefill_last_rows = prefill_last_row.then_some(last_rows.as_slice());
        let logit_rows = prefill_last_rows.map_or(total_tokens, <[usize]>::len);
        let loop_cd_active = self.options.loop_cd_logits
            && self.options.loop_cd_omega > 0.0
            && emit_req_mask.is_none()
            && !prefill_last_row
            && logit_rows > 0
            && row_active.is_none_or(|mask| mask.contains(&true));
        // Equal token and batch counts can still yield different tiled launch grids.
        let moe_sconv_tiles = if self.options.fused_moe_sconv_v2
            && self.fused_projections_active
            && total_tokens <= FULL_GRAPH_MAX_M
            && self.sconv_shape(total_tokens, b, verify).parallel
        {
            validated
                .iter()
                .map(|&(_, _, len)| len.div_ceil(MOE_SCONV_TILE_TOKENS) as u32)
                .sum::<u32>()
                .max(1)
        } else {
            0
        };

        let bucket_key = GraphBucketKey {
            m: total_tokens,
            batch_seqs: b,
            record_window: verify,
            moe_sconv_tiles,
            global_splits,
            swa_splits,
            last_row_only: prefill_last_row,
            argmax_only,
            skip_logits: logit_rows == 0,
            loop_cd_active,
            group_width,
            num_groups,
            global_group_width,
            global_num_groups,
            global_group_offset,
        };
        let evict_graphs = self.options.full_graph_buckets || self.options.serve_graph_buckets;
        let m_graphable = if self.options.serve_graph_buckets {
            total_tokens <= FULL_GRAPH_MAX_M
                && emit_req_mask.is_none()
                && !prefill_last_row
                && (total_tokens == b
                    || (verify
                        && total_tokens.is_multiple_of(b)
                        && validated.iter().all(|&(_, _, len)| len == total_tokens / b)))
        } else if self.options.full_graph_buckets {
            total_tokens <= FULL_GRAPH_MAX_M
        } else {
            GRAPH_M_BUCKETS.contains(&total_tokens)
        };
        // Multi-sequence `prefill_last_row_logits` gathers variable per-request `last_row` offsets
        // via D2D copies, so run eager when `prefill_last_row && b > 1`.
        let use_graph = self.options.cuda_graph && m_graphable && !(prefill_last_row && b > 1);
        let swa_padded = self.swa_ring_is_padded();
        let mut swa_saved_flags = vec![false; b];
        let gpu_result: Result<(), ExecutorError> = (|| {
            if use_graph && !self.graphs.contains_key(&bucket_key) && self.can_capture_graph()? {
                self.preplan_blas_for_step(total_tokens, logit_rows)?;
                // Evict before capture to keep peak memory within the graph cache limit.
                if evict_graphs && self.graphs.len() >= MAX_GRAPH_BUCKETS {
                    let oldest = self.graph_order.pop_front().expect("graph cache order");
                    self.graphs.remove(&oldest);
                }
                self.stream.begin_capture(CaptureMode::ThreadLocal)?;
                let capture_result =
                    self.enqueue_forward_48_visits(bucket_key, prefill_last_rows, true);
                let graph = match self.stream.end_capture() {
                    Ok(graph) => graph,
                    Err(end_err) => {
                        return Err(capture_result
                            .err()
                            .unwrap_or_else(|| ExecutorError::Cuda(end_err)));
                    }
                };
                capture_result?;
                self.graphs.insert(bucket_key, graph.instantiate()?);
                self.graph_order.push_back(bucket_key);
            }

            // On padded rings (`swa_ring_stride >= SLIDING_WINDOW + max_step_tokens`), any
            // historical row overwritten by speculative drafts is already outside the live
            // 1,024-token window of both the verify batch and every future query
            // (`k_start = pos + 1 - SLIDING_WINDOW`). Only non-padded rings need SWA KV
            // backup/restore; `sconv4` windows still roll back unconditionally on commit.
            if verify && !swa_padded {
                for (i, &(slot_idx, start_pos, len)) in validated.iter().enumerate() {
                    if len > 1 && start_pos + len > self.swa_ring_stride {
                        self.backup_swa_draft_rows(slot_idx, start_pos, len)?;
                        swa_saved_flags[i] = true;
                    }
                }
            }

            // Upload staged inputs to fixed device buffers.
            self.stream.copy_from_host_prefix_async(
                &self.scratch.input_embed_host,
                &self.scratch.input_embed_bf16,
                total_tokens * HIDDEN_SIZE,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.scratch.slot_ids_host,
                &self.scratch.slot_ids_dev,
                total_tokens,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.scratch.positions_host,
                &self.scratch.positions_dev,
                total_tokens,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.scratch.req_slot_ids_host,
                &self.scratch.req_slot_ids_dev,
                b,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.scratch.seq_starts_host,
                &self.scratch.seq_starts_dev,
                b + 1,
            )?;

            if use_grouped_attn {
                let staged_groups = global_group_offset + global_num_groups;
                self.stream.copy_from_host_prefix_async(
                    self.scratch
                        .group_starts_host
                        .as_ref()
                        .expect("group_starts_host"),
                    self.scratch
                        .group_starts_dev
                        .as_ref()
                        .expect("group_starts_dev"),
                    staged_groups,
                )?;
                self.stream.copy_from_host_prefix_async(
                    self.scratch
                        .group_lens_host
                        .as_ref()
                        .expect("group_lens_host"),
                    self.scratch
                        .group_lens_dev
                        .as_ref()
                        .expect("group_lens_dev"),
                    staged_groups,
                )?;
            }

            if loop_cd_active {
                let lc = self
                    .scratch
                    .loop_cd
                    .as_mut()
                    .expect("LoopCD scratch allocated");
                let host = &mut lc.row_active_mask_host.as_mut_slice()?[..total_tokens];
                if let Some(mask) = row_active {
                    for (dst, &active) in host.iter_mut().zip(mask) {
                        *dst = u8::from(active);
                    }
                } else {
                    host.fill(1);
                }
                self.stream.copy_from_host_prefix_async(
                    &lc.row_active_mask_host,
                    &lc.row_active_mask_dev,
                    total_tokens,
                )?;
            }
            if let Some(exec) = use_graph.then(|| self.graphs.get(&bucket_key)).flatten() {
                if evict_graphs {
                    self.graph_order.retain(|key| *key != bucket_key);
                    self.graph_order.push_back(bucket_key);
                }
                self.stream.launch_graph(exec)?;
            } else {
                self.enqueue_forward_48_visits(bucket_key, prefill_last_rows, false)?;
            }

            // Fence even without logits so tap reads and pinned staging reuse stay ordered.
            if logit_rows != 0 {
                if !argmax_only {
                    self.stream.copy_to_host_range_len_async(
                        &self.scratch.topk_out_logits,
                        0,
                        &self.scratch.topk_logits_host,
                        logit_rows * TOPK_CANDIDATES,
                    )?;
                    self.stream.copy_to_host_range_len_async(
                        &self.scratch.topk_out_ids,
                        0,
                        &self.scratch.topk_ids_host,
                        logit_rows * TOPK_CANDIDATES,
                    )?;
                }
                self.stream.copy_to_host_range_len_async(
                    &self.scratch.argmax_out,
                    0,
                    &self.scratch.argmax_host,
                    logit_rows,
                )?;
            }
            self.stream.record_event()?.synchronize()?;
            Ok(())
        })();
        if let Err(err) = gpu_result {
            // Drain outstanding stream work so shared pinned host staging buffers do not stay
            // permanently HostInFlight; if cleanup itself fails, poison the executor.
            self.drain_after_error();
            return Err(err);
        }

        let src_argmax = &self.scratch.argmax_host.as_slice()?[..logit_rows];
        let candidate_count = if argmax_only { 0 } else { TOPK_CANDIDATES };
        let src_logits = &self.scratch.topk_logits_host.as_slice()?[..logit_rows * candidate_count];
        let src_ids = &self.scratch.topk_ids_host.as_slice()?[..logit_rows * candidate_count];
        let (topk_logits, topk_ids, argmax) = if let Some(rows) = prefill_last_rows {
            let mut out_logits = vec![0.0; total_tokens * candidate_count];
            let mut out_ids = vec![0; total_tokens * candidate_count];
            let mut out_argmax = vec![0; total_tokens];
            for (src, &dst) in rows.iter().enumerate() {
                let src_topk = src * candidate_count..(src + 1) * candidate_count;
                let dst_topk = dst * candidate_count..(dst + 1) * candidate_count;
                out_logits[dst_topk.clone()].copy_from_slice(&src_logits[src_topk.clone()]);
                out_ids[dst_topk].copy_from_slice(&src_ids[src_topk]);
                out_argmax[dst] = src_argmax[src];
            }
            (out_logits, out_ids, out_argmax)
        } else {
            (src_logits.to_vec(), src_ids.to_vec(), src_argmax.to_vec())
        };

        // Update slot positions / pending verify state after successful completion.
        for (i, &(slot_idx, _, len)) in validated.iter().enumerate() {
            let slot = &mut self.slots[slot_idx];
            if verify {
                slot.pending_verify = Some(PendingVerify {
                    pre_verify_pos: slot.committed_pos,
                    verify_len: len,
                    swa_wrapped_saved: swa_saved_flags[i],
                });
            } else {
                slot.committed_pos += len as i64;
            }
        }

        Ok(Inkling2StepOutput {
            tokens: total_tokens,
            topk_logits,
            topk_ids,
            argmax,
            dspark_taps_captured: self.options.capture_dspark_taps,
        })
    }

    fn can_capture_graph(&self) -> Result<bool, ExecutorError> {
        if !(self.options.full_graph_buckets || self.options.serve_graph_buckets)
            && self.graphs.len() >= MAX_GRAPH_BUCKETS
        {
            return Ok(false);
        }
        let (free, _) = self.context.memory_info()?;
        Ok(free >= GRAPH_CAPTURE_FREE_FLOOR)
    }

    /// Pre-populates all cuBLASLt plans used by a forward pass of `m` tokens so stream
    /// capture never calls `cublasLtMatmulAlgoGetHeuristic`.
    fn preplan_blas_for_step(&self, m: usize, unembed_m: usize) -> Result<(), ExecutorError> {
        let plan_f32 = |rows, n, k| -> Result<(), ExecutorError> {
            if rows != 0
                && self
                    .options
                    .skinny_gemm_kernel([rows, n, k], GemmOutput::F32)
                    .is_none()
            {
                self.blas.preplan_bf16_to_f32(
                    CUBLAS_WORKSPACE_BYTES,
                    rows as u32,
                    n as u32,
                    k as u32,
                )?;
            }
            Ok(())
        };
        let plan_bf16 = |n, k| -> Result<(), ExecutorError> {
            if self
                .options
                .skinny_gemm_kernel([m, n, k], GemmOutput::Bf16)
                .is_none()
            {
                self.blas
                    .preplan_bf16(CUBLAS_WORKSPACE_BYTES, m as u32, n as u32, k as u32)?;
            }
            Ok(())
        };
        plan_f32(unembed_m, VOCAB_SIZE, HIDDEN_SIZE)?;
        if !self.options.use_fast_router_gemm(m) {
            plan_bf16(NUM_EXPERTS, HIDDEN_SIZE)?;
        }
        let input_cols: &[usize] = if self.fused_projections_active {
            &[
                QRSG_DIM,
                KV_PACKED_DIM,
                KV_DIM,
                if self.options.fast_ops {
                    GLOBAL_KV_PACKED_DIM
                } else {
                    DYNAMIC_SCONV_DIM
                },
            ]
        } else {
            &[Q_DIM, KV_DIM, R_DIM, HEADS, DYNAMIC_SCONV_DIM]
        };
        for &n in input_cols {
            plan_bf16(n, HIDDEN_SIZE)?;
        }
        plan_bf16(HIDDEN_SIZE, Q_DIM)?;
        if m > MESSAGE_GATE_FUSED_MAX_M {
            plan_bf16(GATE_RANK, 2 * HIDDEN_SIZE)?;
            if !self.options.fast_message_gate || m > MESSAGE_GATE_TC_MAX_M {
                let n = if self.fused_projections_active {
                    2 * HIDDEN_SIZE
                } else {
                    HIDDEN_SIZE
                };
                plan_f32(m, n, GATE_RANK)?;
            }
        }
        preplan_batched_message_gate(&self.blas, &self.options, m)
    }

    /// Enqueues the complete 48-visit Inkling-2-Mini forward pass, final AttentionResidual +
    /// RMSNorm + FP32 unembed + softcapped top-64 + argmax, and optional DSpark tap capture.
    /// 100% CUDA-graph capturable (no host sync, no dynamic allocations).
    fn enqueue_forward_48_visits(
        &self,
        bucket: GraphBucketKey,
        prefill_last_rows: Option<&[usize]>,
        capturing_graph: bool,
    ) -> Result<(), ExecutorError> {
        let GraphBucketKey {
            m,
            batch_seqs: b,
            record_window,
            moe_sconv_tiles,
            global_splits,
            swa_splits,
            group_width,
            num_groups,
            global_group_width,
            global_num_groups,
            global_group_offset,
            ..
        } = bucket;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let h_i32 = HIDDEN_SIZE as i32;
        let mh = m * HIDDEN_SIZE;
        let mh_i32 = mh as i32;
        let sconv_shape = self.sconv_shape(m, b, record_window);
        let attn_residual_kernel = if self.options.attnres_smallm && m <= FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_SMALLM
        } else if self.options.attnres_vec4 && m > FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_VEC4
        } else if self.options.attnres_v3 && m <= FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_V3
        } else if self.options.fast_ops_v2 {
            "attn_residual_fast_v2_cuda"
        } else if self.options.fast_ops {
            "attn_residual_fast_cuda"
        } else {
            "attn_residual_cuda"
        };
        let moe_block_size =
            moe_block_size_for_m(self.kernels.forced_moe_block_size(), &self.options, m);
        let align_kernel = if moe_block_size == 64 || self.options.fast_moe_align {
            fast_moe_align_kernel(moe_block_size)
        } else {
            moe_align_kernel(moe_block_size)
        };
        let fused_router = if self.options.moe_fused_router && moe_block_size < 32 {
            if m <= FUSED_ROUTER_MAX_TOKENS {
                Some(fused_router_kernel(moe_block_size))
            } else if self.options.fast_moe_align && m <= FUSED_ROUTER_M64_MAX_TOKENS {
                Some(match (moe_block_size, self.options.fast_router_m64) {
                    (16, true) => FUSED_ROUTER_M16_M64_FAST,
                    (16, false) => FUSED_ROUTER_M16_M64,
                    (_, true) => FUSED_ROUTER_M8_M64_FAST,
                    (_, false) => FUSED_ROUTER_M8_M64,
                })
            } else {
                None
            }
        } else {
            None
        };

        // 0. Embed RMSNorm (BF16 -> BF16 -> FP32 into `x_f32`).
        self.stream.launch(
            self.kernels.function("rmsnorm_bf16_to_bf16_cuda"),
            self.kernels
                .config("rmsnorm_bf16_to_bf16_cuda", [m_u32, 1, 1], 0),
            &[
                self.scratch.input_embed_bf16.as_arg(),
                self.weights.embed_norm.as_arg(),
                self.scratch.x_bf16.as_arg(),
                m_i32.into(),
                h_i32.into(),
                RMS_NORM_EPS.into(),
            ],
        )?;
        self.stream.launch(
            self.kernels.function("bf16_to_f32_cuda"),
            self.kernels
                .config("bf16_to_f32_cuda", [(mh as u32).div_ceil(256), 1, 1], 0),
            &[
                self.scratch.x_bf16.as_arg(),
                self.scratch.x_f32.as_arg(),
                mh_i32.into(),
            ],
        )?;

        let enqueue_visit = |visit_idx: usize,
                             mut num_blocks: usize,
                             has_messages: bool,
                             sconv_shape: SconvShape|
         -> Result<usize, ExecutorError> {
            let layer_idx = LAYER_SCHEDULE[visit_idx];
            let layer = &self.weights.layers[layer_idx];
            let is_global = is_global_layer(layer_idx);
            let is_block_boundary = layer_idx.is_multiple_of(ATTN_RES_BLOCK_SIZE);
            let record_window = sconv_shape.record_window;
            let fused_mlp_par8 = self.options.moe_sconv_par8
                && self.fused_projections_active
                && sconv_shape.parallel
                && !capturing_graph;

            // 1. Attention input AttentionResidual (layers 1..23; layer 0 uses `x_f32` directly).
            let attn_num_q = if is_global { 3_i32 } else { 1_i32 };
            let fused_attn_norm =
                self.options.fast_ops && !has_messages && layer.attn_query.is_some();
            if let Some(attn_q) = &layer.attn_query
                && !fused_attn_norm
            {
                self.stream.launch(
                    self.kernels.function(attn_residual_kernel),
                    self.kernels.config(attn_residual_kernel, [m_u32, 1, 1], 0),
                    &[
                        self.scratch.blocks_f32.as_arg(),
                        self.scratch.x_f32.as_arg(),
                        attn_q.as_arg(),
                        self.scratch.attn_res_out_f32.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        (num_blocks as i32).into(),
                        attn_num_q.into(),
                        1_i32.into(),
                    ],
                )?;
            }

            // 2. Optional MessageGate (q, k, v branches) + input RMSNorm(s).
            let shared_swa_input = !is_global && !has_messages;
            let controllers = if has_messages {
                layer.controllers.as_ref()
            } else {
                None
            };
            let mut packed_norm_out = None;
            if let Some(MessageGateControllers::Batched(weights)) = controllers {
                let out = self.scratch.norm_qkv_bf16.as_ref().unwrap();
                let (norm, norm_stride) = match &layer.norm_and_sconv {
                    LayerNormAndSconv::Swa { attn_norm, .. } => (attn_norm, 0),
                    LayerNormAndSconv::Global { packed_norm, .. } => {
                        (packed_norm.as_ref().unwrap(), h_i32)
                    }
                };
                self.enqueue_batched_message_gate(m, is_global, weights, norm, norm_stride, out)?;
                packed_norm_out = Some(out);
            } else if fused_attn_norm {
                let (norm, dest) = match &layer.norm_and_sconv {
                    LayerNormAndSconv::Swa { attn_norm, .. } => {
                        (attn_norm, &self.scratch.norm_q_bf16)
                    }
                    LayerNormAndSconv::Global { packed_norm, .. } => {
                        let out = self.scratch.norm_qkv_bf16.as_ref().unwrap();
                        packed_norm_out = Some(out);
                        (packed_norm.as_ref().unwrap(), out)
                    }
                };
                self.enqueue_residual_norm(
                    m,
                    num_blocks,
                    attn_num_q,
                    &self.scratch.x_f32,
                    layer.attn_query.as_ref().unwrap(),
                    norm,
                    dest,
                )?;
            } else if shared_swa_input {
                let LayerNormAndSconv::Swa { attn_norm, .. } = &layer.norm_and_sconv else {
                    unreachable!("SWA layer must hold SWA norms");
                };
                let src_arg = if layer.attn_query.is_some() {
                    self.scratch.attn_res_out_f32.as_arg()
                } else {
                    self.scratch.x_f32.as_arg()
                };
                self.stream.launch(
                    self.kernels.function("rmsnorm_f32_to_bf16_cuda"),
                    self.kernels
                        .config("rmsnorm_f32_to_bf16_cuda", [m_u32, 1, 1], 0),
                    &[
                        src_arg,
                        attn_norm.as_arg(),
                        self.scratch.norm_q_bf16.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        RMS_NORM_EPS.into(),
                    ],
                )?;
            } else {
                // Separate Q/K/V branches (either Global layer, or SWA layer with MessageGate).
                let norm_weights: [&DeviceBuffer<'ctx, u16>; 3] = match &layer.norm_and_sconv {
                    LayerNormAndSconv::Swa { attn_norm, .. } => [attn_norm, attn_norm, attn_norm],
                    LayerNormAndSconv::Global {
                        q_norm,
                        k_norm,
                        v_norm,
                        ..
                    } => [q_norm, k_norm, v_norm],
                };
                let norm_outs = [
                    &self.scratch.norm_q_bf16,
                    &self.scratch.norm_k_bf16,
                    &self.scratch.norm_v_bf16,
                ];
                for branch in 0..3 {
                    let q_slot = if is_global { branch } else { 0 };
                    let h_arg = if layer.attn_query.is_some() {
                        self.scratch.attn_res_out_f32.as_arg_at(q_slot * mh)?
                    } else {
                        self.scratch.x_f32.as_arg()
                    };
                    if let Some(MessageGateControllers::Separate(branches)) = controllers {
                        self.enqueue_message_gate_rmsnorm(
                            m,
                            h_arg,
                            self.scratch.msg_out_f32.as_arg_at(branch * mh)?,
                            &branches[branch],
                            self.scratch.mg_parts_f32.as_arg_at(branch * mh)?,
                            norm_weights[branch],
                            norm_outs[branch],
                        )?;
                    } else {
                        self.enqueue_norm_f32(m, h_arg, norm_weights[branch], norm_outs[branch])?;
                    }
                }
            }

            let x_q = packed_norm_out.unwrap_or(&self.scratch.norm_q_bf16);
            let (x_k, x_k_offset, x_v, x_v_offset) = if packed_norm_out.is_some() {
                (x_q, mh, x_q, 2 * mh)
            } else if shared_swa_input {
                (x_q, 0, x_q, 0)
            } else {
                (&self.scratch.norm_k_bf16, 0, &self.scratch.norm_v_bf16, 0)
            };

            // QRSG and fused SWA KV reuse MoE scratch until step 8.
            let (qr_args, sink_arg, gate_arg) = match &layer.qrsg {
                LayerQrsgWeights::Split {
                    wq_du,
                    wr_du,
                    sink_proj,
                    gate_attn,
                } => {
                    self.gemm_bf16(x_q, wq_du, &self.scratch.q_proj_bf16, m, Q_DIM, HIDDEN_SIZE)?;
                    self.gemm_bf16(x_q, wr_du, &self.scratch.r_proj_bf16, m, R_DIM, HIDDEN_SIZE)?;
                    self.gemm_bf16(
                        x_q,
                        sink_proj,
                        &self.scratch.sink_bf16,
                        m,
                        HEADS,
                        HIDDEN_SIZE,
                    )?;
                    self.gemm_bf16(
                        x_q,
                        gate_attn,
                        &self.scratch.gate_attn_bf16,
                        m,
                        Q_DIM,
                        HIDDEN_SIZE,
                    )?;
                    (
                        Some((
                            self.scratch.q_proj_bf16.as_arg(),
                            self.scratch.r_proj_bf16.as_arg(),
                        )),
                        self.scratch.sink_bf16.as_arg(),
                        self.scratch.gate_attn_bf16.as_arg(),
                    )
                }
                LayerQrsgWeights::Fused { wqrsg } => {
                    self.gemm_bf16(
                        x_q,
                        wqrsg,
                        &self.scratch.moe_gate_up_bf16,
                        m,
                        QRSG_DIM,
                        HIDDEN_SIZE,
                    )?;
                    if m == 1 {
                        (
                            Some((
                                self.scratch.moe_gate_up_bf16.as_arg(),
                                self.scratch.moe_gate_up_bf16.as_arg_at(Q_DIM)?,
                            )),
                            self.scratch.moe_gate_up_bf16.as_arg_at(Q_DIM + R_DIM)?,
                            self.scratch
                                .moe_gate_up_bf16
                                .as_arg_at(Q_DIM + R_DIM + HEADS)?,
                        )
                    } else if self.options.packed_qkv_prep && self.fused_projections_active {
                        (
                            None,
                            self.scratch.sink_bf16.as_arg(),
                            self.scratch.gate_attn_bf16.as_arg(),
                        )
                    } else {
                        self.stream.launch(
                            self.kernels.function("unpack_qrsg_bf16_cuda"),
                            self.kernels.config(
                                "unpack_qrsg_bf16_cuda",
                                [m_u32, (QRSG_DIM as u32).div_ceil(2048), 1],
                                0,
                            ),
                            &[
                                self.scratch.moe_gate_up_bf16.as_arg(),
                                self.scratch.q_proj_bf16.as_arg(),
                                self.scratch.r_proj_bf16.as_arg(),
                                self.scratch.sink_bf16.as_arg(),
                                self.scratch.gate_attn_bf16.as_arg(),
                                m_i32.into(),
                                (Q_DIM as i32).into(),
                                (R_DIM as i32).into(),
                                (HEADS as i32).into(),
                                (Q_DIM as i32).into(),
                            ],
                        )?;
                        (
                            Some((
                                self.scratch.q_proj_bf16.as_arg(),
                                self.scratch.r_proj_bf16.as_arg(),
                            )),
                            self.scratch.sink_bf16.as_arg(),
                            self.scratch.gate_attn_bf16.as_arg(),
                        )
                    }
                }
            };

            let (k_arg, v_arg, packed_dynamic, kv_in_stride) = match &layer.kv {
                LayerKvWeights::Split { wk_dv, wv_dv } => {
                    self.gemm_bf16_with_input_offset(
                        x_k,
                        x_k_offset,
                        wk_dv,
                        &self.scratch.k_proj_bf16,
                        m,
                        KV_DIM,
                        HIDDEN_SIZE,
                    )?;
                    self.gemm_bf16_with_input_offset(
                        x_v,
                        x_v_offset,
                        wv_dv,
                        &self.scratch.v_proj_bf16,
                        m,
                        KV_DIM,
                        HIDDEN_SIZE,
                    )?;
                    (
                        self.scratch.k_proj_bf16.as_arg(),
                        self.scratch.v_proj_bf16.as_arg(),
                        None,
                        KV_DIM as i32,
                    )
                }
                LayerKvWeights::Fused { wkv } => {
                    debug_assert!(shared_swa_input);
                    self.gemm_bf16(
                        x_k,
                        wkv,
                        &self.scratch.moe_partial_bf16,
                        m,
                        KV_PACKED_DIM,
                        HIDDEN_SIZE,
                    )?;
                    if m == 1 || (self.options.fast_sconv_v3 && sconv_shape.parallel) {
                        (
                            self.scratch.moe_partial_bf16.as_arg_at(0)?,
                            self.scratch.moe_partial_bf16.as_arg_at(KV_DIM)?,
                            None,
                            KV_PACKED_DIM as i32,
                        )
                    } else {
                        self.stream.launch(
                            self.kernels.function("unpack_kv_bf16_cuda"),
                            self.kernels.config(
                                "unpack_kv_bf16_cuda",
                                [m_u32, (KV_PACKED_DIM as u32).div_ceil(2048), 1],
                                0,
                            ),
                            &[
                                self.scratch.moe_partial_bf16.as_arg(),
                                self.scratch.k_proj_bf16.as_arg(),
                                self.scratch.v_proj_bf16.as_arg(),
                                m_i32.into(),
                                (KV_DIM as i32).into(),
                                (KV_DIM as i32).into(),
                            ],
                        )?;
                        (
                            self.scratch.k_proj_bf16.as_arg(),
                            self.scratch.v_proj_bf16.as_arg(),
                            None,
                            KV_DIM as i32,
                        )
                    }
                }
                LayerKvWeights::GlobalFused { wk, wv } => {
                    let (k, kd) = self.enqueue_global_projection(
                        m,
                        x_k,
                        x_k_offset,
                        wk,
                        &self.scratch.moe_partial_bf16,
                        &self.scratch.k_proj_bf16,
                        &self.scratch.k_dyn_bf16,
                    )?;
                    let (v, vd) = self.enqueue_global_projection(
                        m,
                        x_v,
                        x_v_offset,
                        wv,
                        &self.scratch.moe_act_bf16,
                        &self.scratch.v_proj_bf16,
                        &self.scratch.v_dyn_bf16,
                    )?;
                    (k, v, Some((kd, vd)), KV_DIM as i32)
                }
            };

            // 4. K & V short convolutions (static on SWA visits, dynamic on Global visits).
            let visit_sconv = &self.pools.sconv[visit_idx];
            let (kw, vw, kd, vd) = match &layer.norm_and_sconv {
                LayerNormAndSconv::Swa {
                    k_sconv, v_sconv, ..
                } => (k_sconv, v_sconv, None, None),
                LayerNormAndSconv::Global {
                    k_static_w,
                    k_weight_proj,
                    v_static_w,
                    v_weight_proj,
                    ..
                } => {
                    let (kd_arg, vd_arg) = if let Some(args) = packed_dynamic {
                        args
                    } else {
                        self.gemm_bf16_with_input_offset(
                            x_k,
                            x_k_offset,
                            k_weight_proj.as_ref().unwrap(),
                            &self.scratch.k_dyn_bf16,
                            m,
                            DYNAMIC_SCONV_DIM,
                            HIDDEN_SIZE,
                        )?;
                        self.gemm_bf16_with_input_offset(
                            x_v,
                            x_v_offset,
                            v_weight_proj.as_ref().unwrap(),
                            &self.scratch.v_dyn_bf16,
                            m,
                            DYNAMIC_SCONV_DIM,
                            HIDDEN_SIZE,
                        )?;
                        (
                            self.scratch.k_dyn_bf16.as_arg(),
                            self.scratch.v_dyn_bf16.as_arg(),
                        )
                    };
                    (k_static_w, v_static_w, Some(kd_arg), Some(vd_arg))
                }
            };
            if self.options.fast_ops_v2 && kd.is_none() {
                self.enqueue_static_kv_sconv(
                    sconv_shape,
                    k_arg,
                    v_arg,
                    kw,
                    vw,
                    visit_sconv,
                    kv_in_stride,
                )?;
            } else {
                for (input, weight, dynamic, state, window, output) in [
                    (
                        k_arg,
                        kw,
                        kd,
                        &visit_sconv.k_state,
                        &visit_sconv.k_window,
                        &self.scratch.k_sconv_bf16,
                    ),
                    (
                        v_arg,
                        vw,
                        vd,
                        &visit_sconv.v_state,
                        &visit_sconv.v_window,
                        &self.scratch.v_sconv_bf16,
                    ),
                ] {
                    self.enqueue_sconv(
                        sconv_shape,
                        KV_DIM,
                        input,
                        weight,
                        dynamic,
                        state,
                        window,
                        SconvOutput::Bf16(output.as_arg()),
                    )?;
                }
            }

            // 5. QKV prep + KV cache scatter + Attention (40 SWA vs 8 Global visits).
            let visit_kv = self.pools.visit_kv_map[visit_idx];
            let (k_cache, v_cache, cache_stride, sliding_window, is_sliding, log_floor) =
                match visit_kv {
                    VisitKvKind::Swa(idx) => {
                        let kv = &self.pools.swa_kv[idx];
                        (
                            &kv.k,
                            &kv.v,
                            self.swa_ring_stride as i32,
                            SLIDING_WINDOW as i32,
                            1_i32,
                            0_i32,
                        )
                    }
                    VisitKvKind::Global(idx) => {
                        let kv = &self.pools.global_kv[idx];
                        (
                            &kv.k,
                            &kv.v,
                            self.options.max_context as i32,
                            0_i32,
                            0_i32,
                            LOG_SCALING_N_FLOOR,
                        )
                    }
                };
            if let Some((q_arg, r_arg)) = qr_args {
                self.stream.launch(
                    self.kernels.function("inkling_qkv_prep_cuda"),
                    self.kernels
                        .config("inkling_qkv_prep_cuda", [m_u32, 10, 1], 0),
                    &[
                        q_arg,
                        r_arg,
                        self.scratch.k_sconv_bf16.as_arg(),
                        self.scratch.v_sconv_bf16.as_arg(),
                        layer.q_scale.as_arg(),
                        layer.rel_scale.as_arg(),
                        self.scratch.slot_ids_dev.as_arg(),
                        self.scratch.positions_dev.as_arg(),
                        self.scratch.q_ready_bf16.as_arg(),
                        self.scratch.r_ready_bf16.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        cache_stride.into(),
                        sliding_window.into(),
                        is_sliding.into(),
                        log_floor.into(),
                        LOG_SCALING_ALPHA.into(),
                        QK_L2_CLIP_THRESHOLD.into(),
                        REL_L2_CLIP_THRESHOLD.into(),
                        RMS_NORM_EPS.into(),
                        1_i32.into(),
                    ],
                )?;
            } else {
                self.stream.launch(
                    self.kernels.function(PACKED_QKV_PREP),
                    self.kernels.config(PACKED_QKV_PREP, [m_u32, 13, 1], 0),
                    &[
                        self.scratch.moe_gate_up_bf16.as_arg(),
                        self.scratch.k_sconv_bf16.as_arg(),
                        self.scratch.v_sconv_bf16.as_arg(),
                        layer.q_scale.as_arg(),
                        layer.rel_scale.as_arg(),
                        self.scratch.slot_ids_dev.as_arg(),
                        self.scratch.positions_dev.as_arg(),
                        self.scratch.q_ready_bf16.as_arg(),
                        self.scratch.r_ready_bf16.as_arg(),
                        sink_arg.clone(),
                        gate_arg.clone(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        m_i32.into(),
                        cache_stride.into(),
                        sliding_window.into(),
                        is_sliding.into(),
                        log_floor.into(),
                        LOG_SCALING_ALPHA.into(),
                        QK_L2_CLIP_THRESHOLD.into(),
                        REL_L2_CLIP_THRESHOLD.into(),
                        RMS_NORM_EPS.into(),
                        1_i32.into(),
                    ],
                )?;
            }
            let attn_scale = (HEAD_DIM as f32).sqrt().recip();
            match visit_kv {
                VisitKvKind::Swa(swa_idx) => {
                    let kv = &self.pools.swa_kv[swa_idx];
                    if swa_splits > 1 {
                        if num_groups > 0 {
                            let split_kernel = match group_width {
                                20 if self.options.swa_bm20_tc => SWA_BM20_TC_SPLIT,
                                20 if self.options.swa_bm20_split_fast => SWA_BM20_SPLIT_FAST,
                                20 => SWA_BM20_SPLIT,
                                _ => SWA_BM5_SPLIT,
                            };
                            self.stream.launch(
                                self.kernels.function(split_kernel),
                                self.kernels.config(
                                    split_kernel,
                                    [num_groups as u32, swa_splits, 8],
                                    0,
                                ),
                                &[
                                    self.scratch.q_ready_bf16.as_arg(),
                                    self.scratch.r_ready_bf16.as_arg(),
                                    layer.rel_proj.as_arg(),
                                    sink_arg,
                                    kv.k.as_arg(),
                                    kv.v.as_arg(),
                                    self.scratch.slot_ids_dev.as_arg(),
                                    self.scratch.positions_dev.as_arg(),
                                    self.scratch
                                        .group_starts_dev
                                        .as_ref()
                                        .expect("group_starts_dev")
                                        .as_arg(),
                                    self.scratch
                                        .group_lens_dev
                                        .as_ref()
                                        .expect("group_lens_dev")
                                        .as_arg(),
                                    self.scratch.global_partial_o.as_arg(),
                                    self.scratch.global_partial_m.as_arg(),
                                    self.scratch.global_partial_l.as_arg(),
                                    (self.swa_ring_stride as i32).into(),
                                    (SLIDING_WINDOW as i32).into(),
                                    (REL_EXTENT as i32).into(),
                                    (swa_splits as i32).into(),
                                    attn_scale.into(),
                                ],
                            )?;
                        } else {
                            self.stream.launch(
                                self.kernels.function(SWA_SPLIT),
                                self.kernels.config(SWA_SPLIT, [m_u32, swa_splits, 8], 0),
                                &[
                                    self.scratch.q_ready_bf16.as_arg(),
                                    self.scratch.r_ready_bf16.as_arg(),
                                    layer.rel_proj.as_arg(),
                                    sink_arg,
                                    kv.k.as_arg(),
                                    kv.v.as_arg(),
                                    self.scratch.slot_ids_dev.as_arg(),
                                    self.scratch.positions_dev.as_arg(),
                                    self.scratch.global_partial_o.as_arg(),
                                    self.scratch.global_partial_m.as_arg(),
                                    self.scratch.global_partial_l.as_arg(),
                                    (self.swa_ring_stride as i32).into(),
                                    (SLIDING_WINDOW as i32).into(),
                                    (REL_EXTENT as i32).into(),
                                    (swa_splits as i32).into(),
                                    attn_scale.into(),
                                ],
                            )?;
                        }
                        self.merge_attn_partials(m_u32, swa_splits, gate_arg)?;
                    } else if num_groups > 0 {
                        let kernel = match group_width {
                            20 if self.options.swa_bm20_tc => SWA_BM20_TC,
                            20 => "inkling_swa_prefill_bm20_cuda",
                            _ => "inkling_swa_prefill_bm5_cuda",
                        };
                        self.stream.launch(
                            self.kernels.function(kernel),
                            self.kernels.config(kernel, [num_groups as u32, 8, 1], 0),
                            &[
                                self.scratch.q_ready_bf16.as_arg(),
                                self.scratch.r_ready_bf16.as_arg(),
                                layer.rel_proj.as_arg(),
                                sink_arg,
                                gate_arg,
                                kv.k.as_arg(),
                                kv.v.as_arg(),
                                self.scratch.slot_ids_dev.as_arg(),
                                self.scratch.positions_dev.as_arg(),
                                self.scratch
                                    .group_starts_dev
                                    .as_ref()
                                    .expect("group_starts_dev")
                                    .as_arg(),
                                self.scratch
                                    .group_lens_dev
                                    .as_ref()
                                    .expect("group_lens_dev")
                                    .as_arg(),
                                self.scratch.attn_out_bf16.as_arg(),
                                (self.swa_ring_stride as i32).into(),
                                (SLIDING_WINDOW as i32).into(),
                                (REL_EXTENT as i32).into(),
                                attn_scale.into(),
                            ],
                        )?;
                    } else {
                        self.stream.launch(
                            self.kernels.function("inkling_swa_attn_cuda"),
                            self.kernels
                                .config("inkling_swa_attn_cuda", [m_u32, 8, 1], 0),
                            &[
                                self.scratch.q_ready_bf16.as_arg(),
                                self.scratch.r_ready_bf16.as_arg(),
                                layer.rel_proj.as_arg(),
                                sink_arg,
                                gate_arg,
                                kv.k.as_arg(),
                                kv.v.as_arg(),
                                self.scratch.slot_ids_dev.as_arg(),
                                self.scratch.positions_dev.as_arg(),
                                self.scratch.attn_out_bf16.as_arg(),
                                (self.swa_ring_stride as i32).into(),
                                (SLIDING_WINDOW as i32).into(),
                                (REL_EXTENT as i32).into(),
                                attn_scale.into(),
                            ],
                        )?;
                    }
                }
                VisitKvKind::Global(global_idx) => {
                    let kv = &self.pools.global_kv[global_idx];
                    let ctx_stride = cache_stride;
                    if global_num_groups > 0 {
                        let kernel = match global_group_width {
                            80 => GLOBAL_BM80,
                            20 if self.options.global_bm20_fast => GLOBAL_BM20_FAST,
                            20 if self.options.bm20_weighted_attn => GLOBAL_BM20_WEIGHTED,
                            20 => "inkling_global_prefill_bm20_cuda",
                            _ => "inkling_global_prefill_bm5_cuda",
                        };
                        self.stream.launch(
                            self.kernels.function(kernel),
                            self.kernels.config(
                                kernel,
                                [global_num_groups as u32, global_splits, KV_HEADS as u32],
                                self.kernels.shared_memory_bytes(kernel),
                            ),
                            &[
                                self.scratch.q_ready_bf16.as_arg(),
                                self.scratch.r_ready_bf16.as_arg(),
                                layer.rel_proj.as_arg(),
                                sink_arg,
                                kv.k.as_arg(),
                                kv.v.as_arg(),
                                self.scratch.slot_ids_dev.as_arg(),
                                self.scratch.positions_dev.as_arg(),
                                self.scratch
                                    .group_starts_dev
                                    .as_ref()
                                    .expect("group_starts_dev")
                                    .as_arg_at(global_group_offset)?,
                                self.scratch
                                    .group_lens_dev
                                    .as_ref()
                                    .expect("group_lens_dev")
                                    .as_arg_at(global_group_offset)?,
                                self.scratch.global_partial_o.as_arg(),
                                self.scratch.global_partial_m.as_arg(),
                                self.scratch.global_partial_l.as_arg(),
                                ctx_stride.into(),
                                (REL_EXTENT as i32).into(),
                                (global_splits as i32).into(),
                                attn_scale.into(),
                            ],
                        )?;
                    } else {
                        self.stream.launch(
                            self.kernels.function("inkling_global_attn_split_cuda"),
                            self.kernels.config(
                                "inkling_global_attn_split_cuda",
                                [m_u32, global_splits, 8],
                                0,
                            ),
                            &[
                                self.scratch.q_ready_bf16.as_arg(),
                                self.scratch.r_ready_bf16.as_arg(),
                                layer.rel_proj.as_arg(),
                                sink_arg,
                                kv.k.as_arg(),
                                kv.v.as_arg(),
                                self.scratch.slot_ids_dev.as_arg(),
                                self.scratch.positions_dev.as_arg(),
                                self.scratch.global_partial_o.as_arg(),
                                self.scratch.global_partial_m.as_arg(),
                                self.scratch.global_partial_l.as_arg(),
                                ctx_stride.into(),
                                (REL_EXTENT as i32).into(),
                                (global_splits as i32).into(),
                                attn_scale.into(),
                            ],
                        )?;
                    }
                    self.merge_attn_partials(m_u32, global_splits, gate_arg)?;
                }
            }

            // 6. Output projection (`wo_ud`) + `attn_sconv` + residual update.
            self.gemm_bf16(
                &self.scratch.attn_out_bf16,
                &layer.wo_ud,
                &self.scratch.o_proj_bf16,
                m,
                HIDDEN_SIZE,
                Q_DIM,
            )?;
            if self.fused_projections_active {
                if is_block_boundary {
                    self.stream.copy_device_range(
                        &self.scratch.x_f32,
                        0,
                        &self.scratch.blocks_f32,
                        num_blocks * mh,
                        mh,
                    )?;
                    num_blocks += 1;
                    self.enqueue_sconv(
                        sconv_shape,
                        HIDDEN_SIZE,
                        self.scratch.o_proj_bf16.as_arg(),
                        &layer.attn_sconv,
                        None,
                        &visit_sconv.attn_state,
                        &visit_sconv.attn_window,
                        SconvOutput::Epilogue {
                            residual_in: self.scratch.dummy_f32.as_arg(),
                            residual_out: self.scratch.residual_f32.as_arg(),
                            bf16_out: self.scratch.dummy_bf16.as_arg(),
                            mode: 1,
                        },
                    )?;
                } else {
                    self.enqueue_sconv(
                        sconv_shape,
                        HIDDEN_SIZE,
                        self.scratch.o_proj_bf16.as_arg(),
                        &layer.attn_sconv,
                        None,
                        &visit_sconv.attn_state,
                        &visit_sconv.attn_window,
                        SconvOutput::Epilogue {
                            residual_in: self.scratch.x_f32.as_arg(),
                            residual_out: self.scratch.residual_f32.as_arg(),
                            bf16_out: self.scratch.dummy_bf16.as_arg(),
                            mode: 2,
                        },
                    )?;
                }
            } else {
                self.enqueue_sconv(
                    sconv_shape,
                    HIDDEN_SIZE,
                    self.scratch.o_proj_bf16.as_arg(),
                    &layer.attn_sconv,
                    None,
                    &visit_sconv.attn_state,
                    &visit_sconv.attn_window,
                    SconvOutput::Bf16(self.scratch.attn_sconv_bf16.as_arg()),
                )?;

                if is_block_boundary {
                    self.stream.copy_device_range(
                        &self.scratch.x_f32,
                        0,
                        &self.scratch.blocks_f32,
                        num_blocks * mh,
                        mh,
                    )?;
                    num_blocks += 1;
                    self.stream.launch(
                        self.kernels.function("bf16_to_f32_cuda"),
                        self.kernels.config(
                            "bf16_to_f32_cuda",
                            [(mh as u32).div_ceil(256), 1, 1],
                            0,
                        ),
                        &[
                            self.scratch.attn_sconv_bf16.as_arg(),
                            self.scratch.residual_f32.as_arg(),
                            mh_i32.into(),
                        ],
                    )?;
                } else {
                    self.stream.launch(
                        self.kernels.function("bf16_to_f32_cuda"),
                        self.kernels.config(
                            "bf16_to_f32_cuda",
                            [(mh as u32).div_ceil(256), 1, 1],
                            0,
                        ),
                        &[
                            self.scratch.attn_sconv_bf16.as_arg(),
                            self.scratch.attn_sconv_f32.as_arg(),
                            mh_i32.into(),
                        ],
                    )?;
                    // Exact FP32 `residual_f32 = x_f32 + attn_sconv_f32` via
                    // `(1 - tanh(0)) * x_f32 + tanh(20) * attn_sconv_f32`.
                    self.stream.launch(
                        self.kernels.function("message_gate_apply_cuda"),
                        self.kernels.config(
                            "message_gate_apply_cuda",
                            [m_u32, (HIDDEN_SIZE as u32).div_ceil(256), 1],
                            0,
                        ),
                        &[
                            self.scratch.x_f32.as_arg(),
                            self.scratch.attn_sconv_f32.as_arg(),
                            self.scratch.const_zeros_f32.as_arg(),
                            self.scratch.const_twenty_f32.as_arg(),
                            self.scratch.residual_f32.as_arg(),
                            m_i32.into(),
                            h_i32.into(),
                        ],
                    )?;
                }
            }

            // 7. MLP AttentionResidual + optional MLP MessageGate + `mlp_norm`.
            if self.options.fast_ops && !has_messages {
                self.enqueue_residual_norm(
                    m,
                    num_blocks,
                    1,
                    &self.scratch.residual_f32,
                    &layer.mlp_query,
                    &layer.mlp_norm,
                    &self.scratch.mlp_in_bf16,
                )?;
            } else {
                self.stream.launch(
                    self.kernels.function(attn_residual_kernel),
                    self.kernels.config(attn_residual_kernel, [m_u32, 1, 1], 0),
                    &[
                        self.scratch.blocks_f32.as_arg(),
                        self.scratch.residual_f32.as_arg(),
                        layer.mlp_query.as_arg(),
                        self.scratch.mlp_hidden_f32.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        (num_blocks as i32).into(),
                        1_i32.into(),
                        1_i32.into(),
                    ],
                )?;
                if let Some(controllers) = controllers {
                    self.enqueue_message_gate_rmsnorm(
                        m,
                        self.scratch.mlp_hidden_f32.as_arg(),
                        self.scratch.msg_out_f32.as_arg_at(3 * mh)?,
                        controllers.mlp(),
                        self.scratch.mlp_gated_f32.as_arg(),
                        &layer.mlp_norm,
                        &self.scratch.mlp_in_bf16,
                    )?;
                } else {
                    self.enqueue_norm_f32(
                        m,
                        self.scratch.mlp_hidden_f32.as_arg(),
                        &layer.mlp_norm,
                        &self.scratch.mlp_in_bf16,
                    )?;
                }
            }

            // 8. Sigmoid top-8 router + E=128/K=8 align + NVFP4/MXFP8 Marlin MoE + SwiGLU + reduce.
            if self.options.use_fast_router_gemm(m) {
                self.stream.launch(
                    self.kernels.function(ROUTER_GEMM),
                    self.kernels
                        .config(ROUTER_GEMM, [NUM_EXPERTS as u32, 1, 1], 0),
                    &[
                        self.scratch.mlp_in_bf16.as_arg(),
                        layer.gate_weight.as_arg(),
                        self.scratch.router_logits_bf16.as_arg(),
                        m_i32.into(),
                        (NUM_EXPERTS as i32).into(),
                        h_i32.into(),
                    ],
                )?;
            } else {
                self.gemm_bf16(
                    &self.scratch.mlp_in_bf16,
                    &layer.gate_weight,
                    &self.scratch.router_logits_bf16,
                    m,
                    NUM_EXPERTS,
                    HIDDEN_SIZE,
                )?;
            }
            if let Some(fused_router) = fused_router {
                self.stream.launch(
                    self.kernels.function(fused_router),
                    self.kernels.config(fused_router, [1, 1, 1], 0),
                    &[
                        self.scratch.router_logits_bf16.as_arg(),
                        layer.gate_bias.as_arg(),
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.topk_weights.as_arg(),
                        self.scratch.sorted_token_ids.as_arg(),
                        self.scratch.expert_ids.as_arg(),
                        self.scratch.total_tokens_post_pad.as_arg(),
                        ROUTE_SCALE.into(),
                        (NUM_EXPERTS as i32).into(),
                        m_i32.into(),
                        (self.scratch.sorted_token_ids.len() as i32).into(),
                        (self.scratch.expert_ids.len() as i32).into(),
                    ],
                )?;
            } else {
                self.stream.launch(
                    self.kernels.function("router_sigmoid_top8_bf16_cuda"),
                    self.kernels.config(
                        "router_sigmoid_top8_bf16_cuda",
                        [m_u32.div_ceil(4), 1, 1],
                        0,
                    ),
                    &[
                        self.scratch.router_logits_bf16.as_arg(),
                        layer.gate_bias.as_arg(),
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.topk_weights.as_arg(),
                        ROUTE_SCALE.into(),
                        (NUM_EXPERTS as i32).into(),
                        m_i32.into(),
                    ],
                )?;
                self.stream.launch(
                    self.kernels.function(align_kernel),
                    self.kernels.config(align_kernel, [1, 1, 1], 0),
                    &[
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.sorted_token_ids.as_arg(),
                        self.scratch.expert_ids.as_arg(),
                        self.scratch.total_tokens_post_pad.as_arg(),
                        m_i32.into(),
                        (self.scratch.sorted_token_ids.len() as i32).into(),
                        (self.scratch.expert_ids.len() as i32).into(),
                    ],
                )?;
            }

            // Marlin Stage 1 (`w13`: [M, 2304] -> [M * 8, 2304] interleaved [g0, u0, ...]).
            let fuse_swiglu = self.options.moe_fused_swiglu;
            self.launch_marlin_moe(
                &layer.experts,
                true,
                fuse_swiglu,
                &self.scratch.mlp_in_bf16,
                if fuse_swiglu {
                    &self.scratch.moe_act_bf16
                } else {
                    &self.scratch.moe_gate_up_bf16
                },
                m_u32,
                W13_OUT as u32,
                HIDDEN_SIZE as u32,
                TOP_K as u32,
                0,
                moe_block_size,
            )?;

            let pairs_u32 = (m * TOP_K) as u32;
            if !fuse_swiglu {
                self.stream.launch(
                    self.kernels.function("softcapped_swiglu_interleaved_cuda"),
                    self.kernels.config(
                        "softcapped_swiglu_interleaved_cuda",
                        [pairs_u32, (INTERMEDIATE_SIZE as u32).div_ceil(256), 1],
                        0,
                    ),
                    &[
                        self.scratch.moe_gate_up_bf16.as_arg(),
                        self.scratch.moe_act_bf16.as_arg(),
                        (pairs_u32 as i32).into(),
                        (INTERMEDIATE_SIZE as i32).into(),
                        MLP_GATE_SOFTCAP.into(),
                        MLP_UP_SOFTCAP.into(),
                    ],
                )?;
            }

            // Marlin Stage 2 (`w2`: [M * 8, 1152] -> [M * 8, 2304], unweighted so NVFP4 keeps full
            // FP32 global_scale rescaling before BF16 conversion and `moe_reduce_top8_bf16_cuda`
            // applies FP32 `topk_weights` once during rank-0..7 reduction).
            self.launch_marlin_moe(
                &layer.experts,
                false,
                false,
                &self.scratch.moe_act_bf16,
                &self.scratch.moe_partial_bf16,
                pairs_u32,
                HIDDEN_SIZE as u32,
                INTERMEDIATE_SIZE as u32,
                1,
                0,
                moe_block_size,
            )?;

            // The legacy 64-thread `[b, 36, 1]` MLP sconv epilogue only fuses MoE reduction on
            // 1-token-per-slot batches (`m == b`) that saturate all SMs (`b * 36 >= sms`); at
            // `m > b` (speculative verify) or small `b`, `[m, 9, 1]` 256-thread reduce + sconv
            // avoids per-CTA token serialization and SM underfill (-123..991 us/step on A100).
            let single_token_sconv =
                self.fused_projections_active && !sconv_shape.parallel && m == b;
            // Live SM80 A100 screening (`IK36`): `MOE_SCONV_VEC8` improves `m > b` verify, while
            // above `FULL_GRAPH_MAX_M` (`M = 256..1024` prefill) `MOE_REDUCE_VEC8` + parallel
            // `sconv4` avoids two-launch `MOE_SCONV_TILED` halo re-reads (`+2.35%` at `32K`).
            let fused_mlp_v2 = self.options.fused_moe_sconv_v2
                && self.fused_projections_active
                && (!sconv_shape.parallel || m <= FULL_GRAPH_MAX_M);
            let wide_mlp_epilogue = self.options.fused_moe_sconv && single_token_sconv;
            let fused_mlp_epilogue = fused_mlp_par8
                || fused_mlp_v2
                || wide_mlp_epilogue
                || (self.options.fast_ops_v2
                    && single_token_sconv
                    && b * HIDDEN_SIZE.div_ceil(64) >= self.kernels.sms().max(1) as usize);
            if !fused_mlp_epilogue {
                // Deterministic rank-0..7 FP32-weighted reduction -> BF16 [M, 2304].
                let (kernel, cols_per_block) =
                    if self.options.fused_moe_sconv || self.options.fused_moe_sconv_v2 {
                        (MOE_REDUCE_VEC8, 1024)
                    } else {
                        ("moe_reduce_top8_bf16_cuda", 256)
                    };
                self.stream.launch(
                    self.kernels.function(kernel),
                    self.kernels.config(
                        kernel,
                        [m_u32, (HIDDEN_SIZE as u32).div_ceil(cols_per_block), 1],
                        0,
                    ),
                    &[
                        self.scratch.moe_partial_bf16.as_arg(),
                        self.scratch.topk_weights.as_arg(),
                        self.scratch.moe_reduced_bf16.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        1_i32.into(),
                    ],
                )?;
            }

            // 9. MLP short convolution and rounded residual update.
            if fused_mlp_par8 {
                let channel_tiles = (HIDDEN_SIZE as u32).div_ceil(64);
                self.stream.launch(
                    self.kernels.function(MOE_SCONV_PAR8),
                    self.kernels
                        .config(MOE_SCONV_PAR8, [m_u32.div_ceil(8), channel_tiles, 1], 0),
                    &[
                        self.scratch.moe_partial_bf16.as_arg(),
                        self.scratch.topk_weights.as_arg(),
                        layer.mlp_sconv.as_arg(),
                        visit_sconv.mlp_state.as_arg(),
                        self.scratch.residual_f32.as_arg(),
                        self.scratch.x_f32.as_arg(),
                        self.scratch.x_bf16.as_arg(),
                        self.scratch.req_slot_ids_dev.as_arg(),
                        self.scratch.seq_starts_dev.as_arg(),
                        (b as i32).into(),
                        h_i32.into(),
                        1_i32.into(),
                        3_i32.into(),
                    ],
                )?;
            } else if fused_mlp_epilogue {
                let (kernel, grid_x, cols_per_block) = if fused_mlp_v2 && sconv_shape.parallel {
                    (MOE_SCONV_TILED, moe_sconv_tiles, 16)
                } else if fused_mlp_v2 {
                    (MOE_SCONV_VEC8, b as u32, 16)
                } else if wide_mlp_epilogue {
                    (MOE_SCONV_W16, b as u32, 16)
                } else {
                    ("static_sconv4_moe_epilogue_cuda", b as u32, 64)
                };
                let args = [
                    self.scratch.moe_partial_bf16.as_arg(),
                    self.scratch.topk_weights.as_arg(),
                    layer.mlp_sconv.as_arg(),
                    visit_sconv.mlp_state.as_arg(),
                    visit_sconv.mlp_window.as_arg(),
                    self.scratch.residual_f32.as_arg(),
                    self.scratch.x_f32.as_arg(),
                    self.scratch.x_bf16.as_arg(),
                    self.scratch.req_slot_ids_dev.as_arg(),
                    self.scratch.seq_starts_dev.as_arg(),
                    (b as i32).into(),
                    h_i32.into(),
                    (SCONV_WINDOW_STRIDE as i32).into(),
                    i32::from(record_window).into(),
                    1_i32.into(),
                    3_i32.into(),
                ];
                let channel_tiles = (HIDDEN_SIZE as u32).div_ceil(cols_per_block);
                self.stream.launch(
                    self.kernels.function(kernel),
                    self.kernels.config(kernel, [grid_x, channel_tiles, 1], 0),
                    if fused_mlp_v2 || wide_mlp_epilogue {
                        &args
                    } else {
                        &args[..14]
                    },
                )?;
            } else if self.fused_projections_active {
                self.enqueue_sconv(
                    sconv_shape,
                    HIDDEN_SIZE,
                    self.scratch.moe_reduced_bf16.as_arg(),
                    &layer.mlp_sconv,
                    None,
                    &visit_sconv.mlp_state,
                    &visit_sconv.mlp_window,
                    SconvOutput::Epilogue {
                        residual_in: self.scratch.residual_f32.as_arg(),
                        residual_out: self.scratch.x_f32.as_arg(),
                        bf16_out: self.scratch.x_bf16.as_arg(),
                        mode: 3,
                    },
                )?;
            } else {
                self.enqueue_sconv(
                    sconv_shape,
                    HIDDEN_SIZE,
                    self.scratch.moe_reduced_bf16.as_arg(),
                    &layer.mlp_sconv,
                    None,
                    &visit_sconv.mlp_state,
                    &visit_sconv.mlp_window,
                    SconvOutput::Bf16(self.scratch.mlp_sconv_bf16.as_arg()),
                )?;
                self.stream.launch(
                    self.kernels.function("bf16_to_f32_cuda"),
                    self.kernels
                        .config("bf16_to_f32_cuda", [(mh as u32).div_ceil(256), 1, 1], 0),
                    &[
                        self.scratch.mlp_sconv_bf16.as_arg(),
                        self.scratch.mlp_sconv_f32.as_arg(),
                        mh_i32.into(),
                    ],
                )?;
                self.stream.launch(
                    self.kernels.function("residual_add_f32_to_bf16_cuda"),
                    self.kernels.config(
                        "residual_add_f32_to_bf16_cuda",
                        [(mh as u32).div_ceil(256), 1, 1],
                        0,
                    ),
                    &[
                        self.scratch.residual_f32.as_arg(),
                        self.scratch.mlp_sconv_f32.as_arg(),
                        self.scratch.x_bf16.as_arg(),
                        mh_i32.into(),
                    ],
                )?;
                self.stream.launch(
                    self.kernels.function("bf16_to_f32_cuda"),
                    self.kernels
                        .config("bf16_to_f32_cuda", [(mh as u32).div_ceil(256), 1, 1], 0),
                    &[
                        self.scratch.x_bf16.as_arg(),
                        self.scratch.x_f32.as_arg(),
                        mh_i32.into(),
                    ],
                )?;
            }
            if let Some((kernel, cols_per_block)) = if fused_mlp_par8 {
                Some((MOE_SCONV_ADVANCE_VEC8, 64))
            } else if fused_mlp_v2 && sconv_shape.parallel {
                Some((MOE_SCONV_ADVANCE, 16))
            } else {
                None
            } {
                self.stream.launch(
                    self.kernels.function(kernel),
                    self.kernels.config(
                        kernel,
                        [b as u32, (HIDDEN_SIZE as u32).div_ceil(cols_per_block), 1],
                        0,
                    ),
                    &[
                        self.scratch.moe_partial_bf16.as_arg(),
                        self.scratch.topk_weights.as_arg(),
                        visit_sconv.mlp_state.as_arg(),
                        self.scratch.req_slot_ids_dev.as_arg(),
                        self.scratch.seq_starts_dev.as_arg(),
                        (b as i32).into(),
                        h_i32.into(),
                        1_i32.into(),
                    ],
                )?;
            }
            Ok(num_blocks)
        };

        let lc = bucket.loop_cd_active.then(|| {
            self.scratch
                .loop_cd
                .as_ref()
                .expect("LoopCD scratch allocated")
        });
        let mut num_blocks: usize = 0;
        let mut pre_loop_blocks_len: Option<usize> = None;
        let mut prev_blocks_count: Option<usize> = None;

        for (visit_idx, &layer_idx) in LAYER_SCHEDULE.iter().enumerate() {
            // Handle `pre_loop` snapshot (pass 0, layer 6) & reset (passes 1..2, layer 6).
            if layer_idx == CORE_START {
                if let Some(pl_len) = pre_loop_blocks_len {
                    if let Some(lc) = lc.filter(|_| prev_blocks_count.is_none()) {
                        debug_assert_eq!(num_blocks, 3);
                        self.stream.copy_device_range(
                            &self.scratch.blocks_f32,
                            2 * mh,
                            &lc.pass0_block2_f32,
                            0,
                            mh,
                        )?;
                        self.stream.copy_device_range(
                            &self.scratch.x_f32,
                            0,
                            &lc.pass0_x_f32,
                            0,
                            mh,
                        )?;
                    }
                    // `previous = (blocks[pl_len + 1 .. num_blocks], x)`
                    let prev_count = num_blocks - (pl_len + 1);
                    debug_assert_eq!(prev_count, 1);
                    self.stream.copy_device_range(
                        &self.scratch.blocks_f32,
                        (pl_len + 1) * mh,
                        &self.scratch.prev_blocks_f32,
                        0,
                        prev_count * mh,
                    )?;
                    self.stream.copy_device_range(
                        &self.scratch.x_f32,
                        0,
                        &self.scratch.prev_partial_f32,
                        0,
                        mh,
                    )?;
                    prev_blocks_count = Some(prev_count);
                    // Reset `(x, blocks)` to `(pre_loop_x, pre_loop_blocks)` (`blocks[0..pl_len]`
                    // is untouched at the start of `blocks_f32`).
                    self.stream.copy_device_range(
                        &self.scratch.pre_loop_x_f32,
                        0,
                        &self.scratch.x_f32,
                        0,
                        mh,
                    )?;
                    num_blocks = pl_len;
                } else {
                    self.stream.copy_device_range(
                        &self.scratch.x_f32,
                        0,
                        &self.scratch.pre_loop_x_f32,
                        0,
                        mh,
                    )?;
                    pre_loop_blocks_len = Some(num_blocks);
                }
            }

            // Cross-pass MessageAttentionResidual on passes 1 & 2 for core layers (`6..18`).
            let has_messages = prev_blocks_count.is_some() && is_core_layer(layer_idx);
            if let Some(prev_count) = prev_blocks_count
                && is_core_layer(layer_idx)
            {
                let rel_l = layer_idx - CORE_START;
                self.stream.launch(
                    self.kernels.function(attn_residual_kernel),
                    self.kernels.config(attn_residual_kernel, [m_u32, 1, 1], 0),
                    &[
                        self.scratch.prev_blocks_f32.as_arg(),
                        self.scratch.prev_partial_f32.as_arg(),
                        self.weights
                            .message_queries
                            .as_arg_at(rel_l * 4 * HIDDEN_SIZE)?,
                        self.scratch.msg_out_f32.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        (prev_count as i32).into(),
                        4_i32.into(),
                        1_i32.into(),
                    ],
                )?;
            }

            // Capture DSpark taps entering visits 5, 23, 41 (none of these is layer 6, so
            // `x_bf16` holds the exact BF16-rounded hidden entering the visit).
            if let Some(taps_buf) = &self.scratch.dspark_taps_bf16
                && let Some(tap_slot) = DSPARK_TAP_VISITS[..3].iter().position(|&v| v == visit_idx)
            {
                self.stream.copy_device_strided(
                    &self.scratch.x_bf16,
                    0,
                    HIDDEN_SIZE,
                    taps_buf,
                    tap_slot * HIDDEN_SIZE,
                    4 * HIDDEN_SIZE,
                    HIDDEN_SIZE,
                    m,
                )?;
            }

            if let Some(lc) = lc.filter(|_| visit_idx == CODA_START) {
                debug_assert_eq!(num_blocks, 3);
                debug_assert!(!bucket.last_row_only && prefill_last_rows.is_none());
                self.stream.copy_device_range(
                    &self.scratch.blocks_f32,
                    2 * mh,
                    &lc.pass2_block2_f32,
                    0,
                    mh,
                )?;
                self.stream
                    .copy_device_range(&self.scratch.x_f32, 0, &lc.pass2_x_f32, 0, mh)?;
                self.copy_coda_sconv(lc, false)?;
                self.stream.copy_device_range(
                    &lc.pass0_block2_f32,
                    0,
                    &self.scratch.blocks_f32,
                    2 * mh,
                    mh,
                )?;
                self.stream
                    .copy_device_range(&lc.pass0_x_f32, 0, &self.scratch.x_f32, 0, mh)?;

                // Keep the real coda's kernels and positions. The padded SWA ring keeps its
                // live history disjoint from the new rows, which the real coda overwrites.
                let reference_shape = SconvShape {
                    record_window: false,
                    ..sconv_shape
                };
                let mut reference_blocks = num_blocks;
                for coda_visit in CODA_START..NUM_VISITS {
                    reference_blocks =
                        enqueue_visit(coda_visit, reference_blocks, false, reference_shape)?;
                }
                self.enqueue_final_norm(m, reference_blocks, attn_residual_kernel)?;
                self.gemm_bf16_to_f32(
                    &self.scratch.final_normed_bf16,
                    &self.weights.unembed,
                    &lc.logits_ref_f32,
                    [m, VOCAB_SIZE, HIDDEN_SIZE],
                )?;

                self.copy_coda_sconv(lc, true)?;
                self.stream.copy_device_range(
                    &lc.pass2_block2_f32,
                    0,
                    &self.scratch.blocks_f32,
                    2 * mh,
                    mh,
                )?;
                self.stream
                    .copy_device_range(&lc.pass2_x_f32, 0, &self.scratch.x_f32, 0, mh)?;
            }
            num_blocks = enqueue_visit(visit_idx, num_blocks, has_messages, sconv_shape)?;
        }

        // 10. Final AttentionResidual(output_query) + RMSNorm(norm.weight) + DSpark tap 48.
        debug_assert_eq!(num_blocks, MAX_ATTN_RES_BLOCKS);
        if bucket.skip_logits && self.scratch.dspark_taps_bf16.is_none() {
            return Ok(());
        }
        self.enqueue_final_norm(m, num_blocks, attn_residual_kernel)?;
        if let Some(taps_buf) = &self.scratch.dspark_taps_bf16 {
            self.stream.copy_device_strided(
                &self.scratch.final_normed_bf16,
                0,
                HIDDEN_SIZE,
                taps_buf,
                3 * HIDDEN_SIZE,
                4 * HIDDEN_SIZE,
                HIDDEN_SIZE,
                m,
            )?;
        }

        if bucket.skip_logits {
            return Ok(());
        }

        // 11. Gather emitting prefill rows into the now-unused projection scratch before the
        // vocabulary GEMM and softcapped selection.
        let (unembed_in, unembed_m_u32) = if let Some(last_rows) = prefill_last_rows {
            for (req_i, &last_row) in last_rows.iter().enumerate() {
                self.stream.copy_device_range(
                    &self.scratch.final_normed_bf16,
                    last_row * HIDDEN_SIZE,
                    &self.scratch.o_proj_bf16,
                    req_i * HIDDEN_SIZE,
                    HIDDEN_SIZE,
                )?;
            }
            (&self.scratch.o_proj_bf16, last_rows.len() as u32)
        } else {
            (&self.scratch.final_normed_bf16, m_u32)
        };
        self.gemm_bf16_to_f32(
            unembed_in,
            &self.weights.unembed,
            &self.scratch.logits_f32,
            [unembed_m_u32 as usize, VOCAB_SIZE, HIDDEN_SIZE],
        )?;
        let topk_cap = if let Some(lc) = lc {
            self.enqueue_loop_cd_logits(lc, unembed_m_u32)?;
            0.0
        } else {
            FINAL_LOGIT_SOFTCAP
        };
        let split = if bucket.argmax_only {
            "lm_argmax_softcap_f32_split_cuda"
        } else {
            "lm_topk_softcap_f32_split_cuda"
        };
        self.stream.launch(
            self.kernels.function(split),
            self.kernels
                .config(split, [TOPK_SPLITS as u32, unembed_m_u32, 1], 0),
            &[
                self.scratch.logits_f32.as_arg(),
                self.scratch.topk_part_keys.as_arg(),
                self.scratch.topk_part_nan.as_arg(),
                (VOCAB_SIZE as i32).into(),
                (UNPADDED_VOCAB_SIZE as i32).into(),
                topk_cap.into(),
            ],
        )?;
        if bucket.argmax_only {
            let merge = "lm_argmax_softcap_f32_merge_cuda";
            self.stream.launch(
                self.kernels.function(merge),
                self.kernels.config(merge, [unembed_m_u32, 1, 1], 0),
                &[
                    self.scratch.topk_part_keys.as_arg(),
                    self.scratch.topk_part_nan.as_arg(),
                    self.scratch.argmax_out.as_arg(),
                    self.scratch.dummy_i32.as_arg(),
                    (TOPK_SPLITS as i32).into(),
                    (UNPADDED_VOCAB_SIZE as i32).into(),
                    0_i32.into(),
                ],
            )?;
            return Ok(());
        }
        self.stream.launch(
            self.kernels.function("lm_topk_softcap_f32_merge_cuda"),
            self.kernels
                .config("lm_topk_softcap_f32_merge_cuda", [unembed_m_u32, 1, 1], 0),
            &[
                self.scratch.topk_part_keys.as_arg(),
                self.scratch.topk_part_nan.as_arg(),
                self.scratch.topk_out_logits.as_arg(),
                self.scratch.topk_out_ids.as_arg(),
                self.scratch.argmax_out.as_arg(),
                self.scratch.dummy_i32.as_arg(),
                (TOPK_SPLITS as i32).into(),
                (UNPADDED_VOCAB_SIZE as i32).into(),
                0_i32.into(),
            ],
        )?;
        Ok(())
    }

    fn copy_coda_sconv(
        &self,
        lc: &LoopCdScratch<'ctx>,
        restore: bool,
    ) -> Result<(), ExecutorError> {
        for (pools, backup) in self.pools.sconv[CODA_START..]
            .iter()
            .zip(&lc.coda_sconv_backup)
        {
            for (state, saved) in [
                (&pools.k_state, &backup.k_state),
                (&pools.v_state, &backup.v_state),
                (&pools.attn_state, &backup.attn_state),
                (&pools.mlp_state, &backup.mlp_state),
            ] {
                let (src, dst) = if restore {
                    (saved, state)
                } else {
                    (state, saved)
                };
                self.stream.copy_device_range(src, 0, dst, 0, src.len())?;
            }
        }
        Ok(())
    }

    fn enqueue_final_norm(
        &self,
        m: usize,
        num_blocks: usize,
        attn_residual_kernel: &str,
    ) -> Result<(), ExecutorError> {
        debug_assert_eq!(num_blocks, MAX_ATTN_RES_BLOCKS);
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let h_i32 = HIDDEN_SIZE as i32;
        if self.options.fast_ops {
            self.enqueue_residual_norm(
                m,
                num_blocks,
                1,
                &self.scratch.x_f32,
                &self.weights.output_query,
                &self.weights.norm,
                &self.scratch.final_normed_bf16,
            )?;
        } else {
            self.stream.launch(
                self.kernels.function(attn_residual_kernel),
                self.kernels.config(attn_residual_kernel, [m_u32, 1, 1], 0),
                &[
                    self.scratch.blocks_f32.as_arg(),
                    self.scratch.x_f32.as_arg(),
                    self.weights.output_query.as_arg(),
                    self.scratch.final_pre_norm_f32.as_arg(),
                    m_i32.into(),
                    h_i32.into(),
                    (num_blocks as i32).into(),
                    1_i32.into(),
                    1_i32.into(),
                ],
            )?;
            self.stream.launch(
                self.kernels.function("rmsnorm_f32_to_bf16_cuda"),
                self.kernels
                    .config("rmsnorm_f32_to_bf16_cuda", [m_u32, 1, 1], 0),
                &[
                    self.scratch.final_pre_norm_f32.as_arg(),
                    self.weights.norm.as_arg(),
                    self.scratch.final_normed_bf16.as_arg(),
                    m_i32.into(),
                    h_i32.into(),
                    RMS_NORM_EPS.into(),
                ],
            )?;
        }
        Ok(())
    }

    fn enqueue_loop_cd_logits(
        &self,
        lc: &LoopCdScratch<'ctx>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        let grid = [TOPK_SPLITS as u32, m, 1];
        let splits = TOPK_SPLITS as i32;
        let rows = m as i32;
        let stride = VOCAB_SIZE as i32;
        let active = UNPADDED_VOCAB_SIZE as i32;
        let stats = if self.options.loop_cd_adaptive {
            self.stream.launch(
                self.kernels.function(LOOP_CD_STATS),
                self.kernels.config(LOOP_CD_STATS, grid, 0),
                &[
                    self.scratch.logits_f32.as_arg(),
                    lc.row_active_mask_dev.as_arg(),
                    lc.part_stats_f32.as_arg(),
                    splits.into(),
                    rows.into(),
                    stride.into(),
                    active.into(),
                    FINAL_LOGIT_SOFTCAP.into(),
                ],
            )?;
            lc.part_stats_f32.as_arg()
        } else {
            0_u64.into()
        };
        let control_bits = if self.options.loop_cd_preserve_control_tokens {
            lc.control_mask_bits_dev.as_arg()
        } else {
            0_u64.into()
        };
        self.stream.launch(
            self.kernels.function(LOOP_CD_APPLY),
            self.kernels.config(LOOP_CD_APPLY, grid, 0),
            &[
                self.scratch.logits_f32.as_arg(),
                lc.logits_ref_f32.as_arg(),
                control_bits,
                lc.row_active_mask_dev.as_arg(),
                stats,
                self.options.loop_cd_omega.into(),
                i32::from(self.options.loop_cd_adaptive).into(),
                FINAL_LOGIT_SOFTCAP.into(),
                splits.into(),
                rows.into(),
                stride.into(),
                active.into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_static_kv_sconv(
        &self,
        shape: SconvShape,
        k: KernelArg<'ctx, '_>,
        v: KernelArg<'ctx, '_>,
        kw: &DeviceBuffer<'ctx, u16>,
        vw: &DeviceBuffer<'ctx, u16>,
        pools: &VisitSconvPools<'ctx>,
        kv_in_stride: i32,
    ) -> Result<(), ExecutorError> {
        let SconvShape {
            m,
            b,
            record_window,
            parallel,
        } = shape;
        let slots = self.scratch.req_slot_ids_dev.as_arg();
        let starts = self.scratch.seq_starts_dev.as_arg();
        let k_state = pools.k_state.as_arg();
        let v_state = pools.v_state.as_arg();
        let k_out = self.scratch.k_sconv_bf16.as_arg();
        let v_out = self.scratch.v_sconv_bf16.as_arg();
        let batch = KernelArg::from(b as i32);
        let channels = KernelArg::from(KV_DIM as i32);
        // Keep 0-smem static_kv_sconv4_cuda on serial decode/verify (!parallel), where
        // 512 B smem + CTA barrier staging in vec8 added +150..930 us/step on A100 screen;
        // 0-smem strided token-parallel prefill saved -40.5 ms at 32K.
        let strided = self.options.fast_sconv_v3 && parallel;
        let tiles64 = 2 * (KV_DIM as u32).div_ceil(64);
        let launch = |kernel, grid, args: &[KernelArg<'ctx, '_>]| {
            self.stream.launch(
                self.kernels.function(kernel),
                self.kernels.config(kernel, grid, 0),
                &args[..args.len() - usize::from(!strided)],
            )
        };
        if parallel {
            let (kernel, tile_width) = if strided {
                (KV_SCONV_STRIDED_PAR, 1024)
            } else {
                ("static_kv_sconv4_par_cuda", 256)
            };
            launch(
                kernel,
                [m as u32, 2 * (KV_DIM as u32).div_ceil(tile_width), 1],
                &[
                    k.clone(),
                    v.clone(),
                    kw.as_arg(),
                    vw.as_arg(),
                    k_state.clone(),
                    v_state.clone(),
                    k_out,
                    v_out,
                    slots.clone(),
                    starts.clone(),
                    batch.clone(),
                    channels.clone(),
                    kv_in_stride.into(),
                ],
            )?;
            let kernel = if strided {
                KV_SCONV_ADVANCE_STRIDED
            } else {
                "sconv4_advance_state_dual_cuda"
            };
            launch(
                kernel,
                [b as u32, tiles64, 1],
                &[
                    k,
                    k_state,
                    v,
                    v_state,
                    slots,
                    starts,
                    batch,
                    channels,
                    kv_in_stride.into(),
                ],
            )?;
        } else {
            launch(
                "static_kv_sconv4_cuda",
                [b as u32, tiles64, 1],
                &[
                    k,
                    v,
                    kw.as_arg(),
                    vw.as_arg(),
                    k_state,
                    v_state,
                    pools.k_window.as_arg(),
                    pools.v_window.as_arg(),
                    k_out,
                    v_out,
                    slots,
                    starts,
                    batch,
                    channels,
                    (SCONV_WINDOW_STRIDE as i32).into(),
                    i32::from(record_window).into(),
                    kv_in_stride.into(),
                ],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_sconv<'a>(
        &'a self,
        shape: SconvShape,
        channels: usize,
        input: KernelArg<'ctx, 'a>,
        weight: &'a DeviceBuffer<'ctx, u16>,
        dynamic: Option<KernelArg<'ctx, 'a>>,
        state: &'a DeviceBuffer<'ctx, f32>,
        window: &'a DeviceBuffer<'ctx, f32>,
        output: SconvOutput<'ctx, 'a>,
    ) -> Result<(), ExecutorError> {
        let SconvShape {
            m,
            b,
            record_window,
            parallel,
        } = shape;
        let vector_epilogue = self.options.fast_sconv_v3
            && parallel
            && matches!(&output, SconvOutput::Epilogue { .. });
        let tile_width = if vector_epilogue { 1024 } else { 256 };
        let channel_tiles = (channels as u32).div_ceil(tile_width);
        let grid = [if parallel { m } else { b } as u32, channel_tiles, 1];
        let slot_ids = self.scratch.req_slot_ids_dev.as_arg();
        let starts = self.scratch.seq_starts_dev.as_arg();
        let batch = KernelArg::from(b as i32);
        let c = KernelArg::from(channels as i32);
        let stride = (SCONV_WINDOW_STRIDE as i32).into();
        let record = i32::from(record_window).into();
        let w = weight.as_arg();
        let st = state.as_arg();
        let prev = window.as_arg();
        let launch = |name, args: &[KernelArg<'ctx, '_>]| {
            self.stream.launch(
                self.kernels.function(name),
                self.kernels.config(name, grid, 0),
                args,
            )
        };
        match (output, dynamic, parallel) {
            (SconvOutput::Bf16(out), None, false) => launch(
                "static_sconv4_cuda",
                &[
                    input.clone(),
                    w,
                    st.clone(),
                    prev,
                    out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                    stride,
                    record,
                ],
            )?,
            (SconvOutput::Bf16(out), None, true) => launch(
                "static_sconv4_par_cuda",
                &[
                    input.clone(),
                    w,
                    st.clone(),
                    out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                ],
            )?,
            (SconvOutput::Bf16(out), Some(dynamic), false) => launch(
                "dynamic_sconv4_cuda",
                &[
                    input.clone(),
                    w,
                    dynamic,
                    st.clone(),
                    prev,
                    out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                    (HEAD_DIM as i32).into(),
                    stride,
                    record,
                ],
            )?,
            (SconvOutput::Bf16(out), Some(dynamic), true) => launch(
                "dynamic_sconv4_par_cuda",
                &[
                    input.clone(),
                    w,
                    dynamic,
                    st.clone(),
                    out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                    (HEAD_DIM as i32).into(),
                ],
            )?,
            (
                SconvOutput::Epilogue {
                    residual_in,
                    residual_out,
                    bf16_out,
                    mode,
                },
                None,
                false,
            ) => launch(
                "static_sconv4_epilogue_cuda",
                &[
                    input.clone(),
                    w,
                    st.clone(),
                    prev,
                    residual_in,
                    residual_out,
                    bf16_out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                    stride,
                    record,
                    mode.into(),
                ],
            )?,
            (
                SconvOutput::Epilogue {
                    residual_in,
                    residual_out,
                    bf16_out,
                    mode,
                },
                None,
                true,
            ) => launch(
                if vector_epilogue {
                    SCONV_EPILOGUE_PAR_VEC4
                } else {
                    "static_sconv4_epilogue_par_cuda"
                },
                &[
                    input.clone(),
                    w,
                    st.clone(),
                    residual_in,
                    residual_out,
                    bf16_out,
                    slot_ids.clone(),
                    starts.clone(),
                    batch.clone(),
                    c.clone(),
                    mode.into(),
                ],
            )?,
            (SconvOutput::Epilogue { .. }, Some(_), _) => {
                unreachable!("dynamic convolution has no epilogue")
            }
        }
        if parallel {
            let name = "sconv4_advance_state_cuda";
            self.stream.launch(
                self.kernels.function(name),
                self.kernels
                    .config(name, [b as u32, (channels as u32).div_ceil(256), 1], 0),
                &[input, st, slot_ids, starts, batch, c],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_residual_norm(
        &self,
        m: usize,
        blocks: usize,
        queries: i32,
        partial: &DeviceBuffer<'ctx, f32>,
        query: &DeviceBuffer<'ctx, f32>,
        norm: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        // Keep 48-reg, 5-CTA/SM `attn_residual_rmsnorm_bf16_cuda` (14.61 us avg on A100 vs
        // 16.71 us for 64-reg, 47 KB smem `v2` across the RMSNorm reduction barrier).
        let kernel = if self.options.attnres_smallm && m <= FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_NORM_SMALLM
        } else if self.options.attnres_vec4 && m > FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_NORM_VEC4
        } else if self.options.attnres_v3 && m <= FULL_GRAPH_MAX_M {
            ATTN_RESIDUAL_NORM_V3
        } else {
            "attn_residual_rmsnorm_bf16_cuda"
        };
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(kernel, [m as u32, 1, 1], 0),
            &[
                self.scratch.blocks_f32.as_arg(),
                partial.as_arg(),
                query.as_arg(),
                norm.as_arg(),
                out.as_arg(),
                (m as i32).into(),
                (HIDDEN_SIZE as i32).into(),
                (blocks as i32).into(),
                queries.into(),
                1_i32.into(),
                RMS_NORM_EPS.into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_global_projection<'a>(
        &self,
        m: usize,
        x: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        weights: &DeviceBuffer<'ctx, u16>,
        packed: &'a DeviceBuffer<'ctx, u16>,
        kv: &'a DeviceBuffer<'ctx, u16>,
        dynamic: &'a DeviceBuffer<'ctx, u16>,
    ) -> Result<(KernelArg<'ctx, 'a>, KernelArg<'ctx, 'a>), ExecutorError> {
        self.gemm_bf16_with_input_offset(
            x,
            x_offset,
            weights,
            packed,
            m,
            GLOBAL_KV_PACKED_DIM,
            HIDDEN_SIZE,
        )?;
        if m == 1 {
            return Ok((packed.as_arg(), packed.as_arg_at(KV_DIM)?));
        }
        let kernel = "unpack_kv_bf16_cuda";
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(
                kernel,
                [m as u32, (GLOBAL_KV_PACKED_DIM as u32).div_ceil(2048), 1],
                0,
            ),
            &[
                packed.as_arg(),
                kv.as_arg(),
                dynamic.as_arg(),
                (m as i32).into(),
                (KV_DIM as i32).into(),
                (DYNAMIC_SCONV_DIM as i32).into(),
            ],
        )?;
        Ok((kv.as_arg(), dynamic.as_arg()))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_message_gate_rmsnorm(
        &self,
        m: usize,
        hidden_arg: KernelArg<'ctx, '_>,
        message_arg: KernelArg<'ctx, '_>,
        weights: &MessageGateDeviceWeights<'ctx>,
        out_arg: KernelArg<'ctx, '_>,
        norm: &DeviceBuffer<'ctx, u16>,
        norm_out: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let m_u32 = m as u32;
        let m_i32 = m as i32;
        let h_i32 = HIDDEN_SIZE as i32;
        let concat_kernel = if self.options.mgate_vec4 {
            DUAL_RMSNORM_VEC4
        } else {
            "dual_rmsnorm_concat_bf16_cuda"
        };
        match &weights.up {
            MessageGateUpWeights::Split { forget, gain } => {
                if m <= MESSAGE_GATE_FUSED_MAX_M {
                    self.stream.launch(
                        self.kernels.function("message_gate_fused_cuda"),
                        self.kernels
                            .config("message_gate_fused_cuda", [m_u32, 1, 1], 0),
                        &[
                            hidden_arg,
                            message_arg,
                            weights.down.as_arg(),
                            forget.as_arg(),
                            gain.as_arg(),
                            out_arg.clone(),
                            m_i32.into(),
                            h_i32.into(),
                            (GATE_RANK as i32).into(),
                            RMS_NORM_EPS.into(),
                        ],
                    )?;
                } else {
                    self.stream.launch(
                        self.kernels.function(concat_kernel),
                        self.kernels.config(concat_kernel, [m_u32, 1, 1], 0),
                        &[
                            hidden_arg.clone(),
                            message_arg.clone(),
                            self.scratch.mg_cat_bf16.as_arg(),
                            m_i32.into(),
                            h_i32.into(),
                            RMS_NORM_EPS.into(),
                        ],
                    )?;
                    self.gemm_bf16(
                        &self.scratch.mg_cat_bf16,
                        &weights.down,
                        &self.scratch.mg_gate_bf16,
                        m,
                        GATE_RANK,
                        2 * HIDDEN_SIZE,
                    )?;
                    self.gemm_bf16_to_f32(
                        &self.scratch.mg_gate_bf16,
                        forget,
                        &self.scratch.mg_forget_f32,
                        [m, HIDDEN_SIZE, GATE_RANK],
                    )?;
                    self.gemm_bf16_to_f32(
                        &self.scratch.mg_gate_bf16,
                        gain,
                        &self.scratch.mg_gain_f32,
                        [m, HIDDEN_SIZE, GATE_RANK],
                    )?;
                    self.stream.launch(
                        self.kernels.function("message_gate_apply_cuda"),
                        self.kernels.config(
                            "message_gate_apply_cuda",
                            [m_u32, (HIDDEN_SIZE as u32).div_ceil(256), 1],
                            0,
                        ),
                        &[
                            hidden_arg,
                            message_arg,
                            self.scratch.mg_forget_f32.as_arg(),
                            self.scratch.mg_gain_f32.as_arg(),
                            out_arg.clone(),
                            m_i32.into(),
                            h_i32.into(),
                        ],
                    )?;
                }
            }
            MessageGateUpWeights::Fused { forget_gain } => {
                self.stream.launch(
                    self.kernels.function(concat_kernel),
                    self.kernels.config(concat_kernel, [m_u32, 1, 1], 0),
                    &[
                        hidden_arg.clone(),
                        message_arg.clone(),
                        self.scratch.mg_cat_bf16.as_arg(),
                        m_i32.into(),
                        h_i32.into(),
                        RMS_NORM_EPS.into(),
                    ],
                )?;
                self.gemm_bf16(
                    &self.scratch.mg_cat_bf16,
                    &weights.down,
                    &self.scratch.mg_gate_bf16,
                    m,
                    GATE_RANK,
                    2 * HIDDEN_SIZE,
                )?;
                if self.options.fast_message_gate && m <= MESSAGE_GATE_TC_MAX_M {
                    let kernel = "message_gate_up_apply_tc_cuda";
                    self.stream.launch(
                        self.kernels.function(kernel),
                        self.kernels.config(
                            kernel,
                            [(HIDDEN_SIZE as u32).div_ceil(32), m_u32.div_ceil(16), 1],
                            0,
                        ),
                        &[
                            hidden_arg,
                            message_arg,
                            self.scratch.mg_gate_bf16.as_arg(),
                            forget_gain.as_arg(),
                            out_arg.clone(),
                            m_i32.into(),
                            h_i32.into(),
                            (GATE_RANK as i32).into(),
                        ],
                    )?;
                    return self.enqueue_norm_f32(m, out_arg, norm, norm_out);
                }
                // Reuse `logits_f32` (`[M, 201024]` FP32, dead until step 11, 0 B extra VRAM)
                // as the packed `[M, 2*H]` FP32 `[forget, gain]` pre-activation buffer.
                self.gemm_bf16_to_f32(
                    &self.scratch.mg_gate_bf16,
                    forget_gain,
                    &self.scratch.logits_f32,
                    [m, 2 * HIDDEN_SIZE, GATE_RANK],
                )?;
                if self.options.fast_ops_v2 {
                    return self.apply_message_gate_rmsnorm(
                        m,
                        hidden_arg,
                        message_arg,
                        norm,
                        norm_out,
                        1,
                        0,
                        0,
                    );
                }
                self.stream.launch(
                    self.kernels.function("message_gate_apply_fg_cuda"),
                    self.kernels.config(
                        "message_gate_apply_fg_cuda",
                        [m_u32, (HIDDEN_SIZE as u32).div_ceil(256), 1],
                        0,
                    ),
                    &[
                        hidden_arg,
                        message_arg,
                        self.scratch.logits_f32.as_arg(),
                        out_arg.clone(),
                        m_i32.into(),
                        h_i32.into(),
                    ],
                )?;
            }
        }
        self.enqueue_norm_f32(m, out_arg, norm, norm_out)
    }

    fn enqueue_norm_f32(
        &self,
        m: usize,
        input: KernelArg<'ctx, '_>,
        norm: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let kernel = "rmsnorm_f32_to_bf16_cuda";
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(kernel, [m as u32, 1, 1], 0),
            &[
                input,
                norm.as_arg(),
                out.as_arg(),
                (m as i32).into(),
                (HIDDEN_SIZE as i32).into(),
                RMS_NORM_EPS.into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_message_gate_rmsnorm(
        &self,
        m: usize,
        hidden: KernelArg<'ctx, '_>,
        message: KernelArg<'ctx, '_>,
        norm: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        branches: i32,
        hidden_stride: i32,
        norm_stride: i32,
    ) -> Result<(), ExecutorError> {
        let kernel = if self.options.mgate_vec4 {
            MGATE_RMSNORM_VEC4
        } else {
            "message_gate_apply_fg_rmsnorm_bf16_cuda"
        };
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels
                .config(kernel, [m as u32, branches as u32, 1], 0),
            &[
                hidden,
                message,
                self.scratch.logits_f32.as_arg(),
                norm.as_arg(),
                out.as_arg(),
                (m as i32).into(),
                (HIDDEN_SIZE as i32).into(),
                branches.into(),
                hidden_stride.into(),
                norm_stride.into(),
                RMS_NORM_EPS.into(),
            ],
        )?;
        Ok(())
    }

    fn enqueue_batched_message_gate(
        &self,
        m: usize,
        is_global: bool,
        weights: &BatchedMessageGateWeights<'ctx>,
        norm: &DeviceBuffer<'ctx, u16>,
        norm_stride: i32,
        out: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), ExecutorError> {
        let h_branch_stride = if is_global { m as i32 } else { 0 };
        let hidden = self.scratch.attn_res_out_f32.as_arg();
        let message = self.scratch.msg_out_f32.as_arg();
        let kernel = if self.options.mgate_vec4 {
            BATCHED_DUAL_RMSNORM_VEC4
        } else {
            "batched_dual_rmsnorm_concat_bf16_cuda"
        };
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(kernel, [m as u32, 3, 1], 0),
            &[
                hidden.clone(),
                message.clone(),
                self.scratch.moe_gate_up_bf16.as_arg(),
                (m as i32).into(),
                (HIDDEN_SIZE as i32).into(),
                3_i32.into(),
                h_branch_stride.into(),
                RMS_NORM_EPS.into(),
            ],
        )?;
        let scratch = &self.scratch;
        if let (Some(down), Some(up)) = (
            self.options
                .skinny_gemm_kernel([m, GATE_RANK, 2 * HIDDEN_SIZE], GemmOutput::Bf16),
            self.options
                .skinny_gemm_kernel([m, 2 * HIDDEN_SIZE, GATE_RANK], GemmOutput::F32),
        ) {
            self.launch_skinny_gemm(
                down,
                &scratch.moe_gate_up_bf16,
                0,
                &weights.attn_kv_down,
                &scratch.moe_act_bf16,
                [m, GATE_RANK, 2 * HIDDEN_SIZE],
                3,
            )?;
            self.launch_skinny_gemm(
                up,
                &scratch.moe_act_bf16,
                0,
                &weights.attn_kv_fg,
                &scratch.logits_f32,
                [m, 2 * HIDDEN_SIZE, GATE_RANK],
                3,
            )?;
            return self.apply_message_gate_rmsnorm(
                m,
                hidden,
                message,
                norm,
                out,
                3,
                h_branch_stride,
                norm_stride,
            );
        }
        // At small `m <= MAX_VERIFY_LEN` (single-stream decode and speculative verify), keep
        // `batch_count = 1` on `down` (`K = 4608` -> BF16) so cuBLASLt's Split-K BF16 reduction
        // preserves exact Wave-4 speculative acceptance (`1.570` / `3.125`); at `m > 8`
        // (concurrent serving and prefill chunks), batch all 3 `down` branches in 1 launch.
        if m <= MAX_VERIFY_LEN {
            for branch in 0..3 {
                self.blas.gemm_bf16_strided_batched(
                    &self.stream,
                    &scratch.cublas_workspace,
                    &scratch.moe_gate_up_bf16,
                    &weights.attn_kv_down,
                    &scratch.moe_act_bf16,
                    branch * m * 2 * HIDDEN_SIZE,
                    branch * GATE_RANK * 2 * HIDDEN_SIZE,
                    branch * m * GATE_RANK,
                    m as u32,
                    GATE_RANK as u32,
                    (2 * HIDDEN_SIZE) as u32,
                    1,
                    0,
                    0,
                    0,
                )?;
            }
        } else {
            self.blas.gemm_bf16_strided_batched(
                &self.stream,
                &scratch.cublas_workspace,
                &scratch.moe_gate_up_bf16,
                &weights.attn_kv_down,
                &scratch.moe_act_bf16,
                0,
                0,
                0,
                m as u32,
                GATE_RANK as u32,
                (2 * HIDDEN_SIZE) as u32,
                3,
                (GATE_RANK * 2 * HIDDEN_SIZE) as i64,
                (m * 2 * HIDDEN_SIZE) as i64,
                (m * GATE_RANK) as i64,
            )?;
        }
        self.blas.gemm_bf16_to_f32_strided_batched(
            &self.stream,
            &scratch.cublas_workspace,
            &scratch.moe_act_bf16,
            &weights.attn_kv_fg,
            &scratch.logits_f32,
            0,
            0,
            0,
            m as u32,
            (2 * HIDDEN_SIZE) as u32,
            GATE_RANK as u32,
            3,
            (2 * HIDDEN_SIZE * GATE_RANK) as i64,
            (m * GATE_RANK) as i64,
            (m * 2 * HIDDEN_SIZE) as i64,
        )?;
        self.apply_message_gate_rmsnorm(
            m,
            hidden,
            message,
            norm,
            out,
            3,
            h_branch_stride,
            norm_stride,
        )
    }

    fn merge_attn_partials(
        &self,
        rows: u32,
        splits: u32,
        gate_arg: KernelArg<'ctx, '_>,
    ) -> Result<(), ExecutorError> {
        let kernel = if self.options.fast_attn_merge {
            FAST_ATTN_MERGE
        } else {
            "inkling_global_attn_merge_cuda"
        };
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(kernel, [rows, 6, 1], 0),
            &[
                self.scratch.global_partial_o.as_arg(),
                self.scratch.global_partial_m.as_arg(),
                self.scratch.global_partial_l.as_arg(),
                gate_arg,
                self.scratch.attn_out_bf16.as_arg(),
                (splits as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_moe(
        &self,
        experts: &LayerExperts<'ctx>,
        is_w13: bool,
        fuse_swiglu: bool,
        input: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        mul_topk_weights: i32,
        moe_block_size: u32,
    ) -> Result<(), ExecutorError> {
        let e128_select = self.options.marlin_e128_select || moe_block_size == 16;
        let (selected, weight_arg, scales_arg, global_arg) = match experts {
            LayerExperts::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_global,
                w2_weight,
                w2_scale,
                w2_global,
            } => {
                let launch = self.kernels.select_nvfp4(
                    prob_m,
                    prob_n,
                    prob_k,
                    top_k,
                    self.options.nvfp4_exact_smem,
                    e128_select,
                    moe_block_size,
                    fuse_swiglu,
                )?;
                if is_w13 {
                    (
                        launch,
                        w13_weight.as_arg(),
                        w13_scale.as_arg(),
                        w13_global.as_arg(),
                    )
                } else {
                    (
                        launch,
                        w2_weight.as_arg(),
                        w2_scale.as_arg(),
                        w2_global.as_arg(),
                    )
                }
            }
            LayerExperts::Mxfp8 {
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
            } => {
                let launch = self.kernels.select_mxfp8(
                    prob_m,
                    prob_n,
                    prob_k,
                    top_k,
                    e128_select,
                    moe_block_size,
                    fuse_swiglu,
                    self.options.mxfp8_s3_moe,
                )?;
                if is_w13 {
                    (
                        launch,
                        w13_weight.as_arg(),
                        w13_scale.as_arg(),
                        self.scratch.dummy_f32.as_arg(),
                    )
                } else {
                    (
                        launch,
                        w2_weight.as_arg(),
                        w2_scale.as_arg(),
                        self.scratch.dummy_f32.as_arg(),
                    )
                }
            }
        };

        let config = LaunchConfig::new(
            [selected.grid, 1, 1],
            [selected.spec.num_warps * 32, 1, 1],
            selected.shared_memory,
        );
        self.stream.launch(
            selected.function,
            config,
            &[
                input.as_arg(),
                weight_arg,
                output.as_arg(),
                self.scratch.marlin_c_tmp.as_arg(),
                self.scratch.dummy_bf16.as_arg(),
                if fuse_swiglu {
                    self.scratch
                        .moe_swiglu_caps_f32
                        .as_ref()
                        .expect("SwiGLU caps")
                        .as_arg()
                } else {
                    self.scratch.dummy_f32.as_arg()
                },
                scales_arg,
                global_arg,
                self.scratch.dummy_u8.as_arg(),
                self.scratch.sorted_token_ids.as_arg(),
                self.scratch.expert_ids.as_arg(),
                self.scratch.total_tokens_post_pad.as_arg(),
                self.scratch.topk_weights.as_arg(),
                (top_k as i32).into(),
                mul_topk_weights.into(),
                (prob_m as i32).into(),
                (prob_n as i32).into(),
                (prob_k as i32).into(),
                self.scratch.marlin_locks.as_arg(),
                0_i32.into(),
                0_i32.into(),
                1_i32.into(),
            ],
        )?;
        Ok(())
    }

    fn gemm_bf16(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), ExecutorError> {
        self.gemm_bf16_with_input_offset(x, 0, w, y, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_with_input_offset(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), ExecutorError> {
        if let Some(kernel) = self.options.skinny_gemm_kernel([m, n, k], GemmOutput::Bf16) {
            return self.launch_skinny_gemm(kernel, x, x_offset, w, y, [m, n, k], 1);
        }
        self.blas.gemm_bf16_with_offsets(
            &self.stream,
            &self.scratch.cublas_workspace,
            x,
            w,
            y,
            [x_offset, 0],
            m as u32,
            n as u32,
            k as u32,
        )?;
        Ok(())
    }

    fn gemm_bf16_to_f32(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, f32>,
        [m, n, k]: [usize; 3],
    ) -> Result<(), ExecutorError> {
        if let Some(kernel) = self.options.skinny_gemm_kernel([m, n, k], GemmOutput::F32) {
            return self.launch_skinny_gemm(kernel, x, 0, w, y, [m, n, k], 1);
        }
        self.blas.gemm_bf16_to_f32(
            &self.stream,
            &self.scratch.cublas_workspace,
            x,
            w,
            y,
            m as u32,
            n as u32,
            k as u32,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_skinny_gemm<T: Element>(
        &self,
        kernel: &str,
        x: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, T>,
        [m, n, k]: [usize; 3],
        batches: u32,
    ) -> Result<(), ExecutorError> {
        let dim = |value| {
            i32::try_from(value).map_err(|_| CudaError::SizeOverflow("skinny GEMM dimension"))
        };
        let (m_i32, n_i32, k_i32) = (dim(m)?, dim(n)?, dim(k)?);
        let stride = |rows: usize, cols, offset, actual, what| {
            let stride = rows
                .checked_mul(cols)
                .ok_or(CudaError::SizeOverflow(what))?;
            let expected = stride
                .checked_mul(batches as usize)
                .and_then(|len| len.checked_add(offset))
                .ok_or(CudaError::SizeOverflow(what))?;
            if expected > actual {
                return Err(CudaError::InvalidLength {
                    what,
                    expected,
                    actual,
                });
            }
            Ok(if batches == 1 { 0 } else { stride as i64 })
        };
        let x_stride = stride(m, k, x_offset, x.len(), "skinny GEMM input range")?;
        let w_stride = stride(n, k, 0, w.len(), "skinny GEMM weight range")?;
        let out_stride = stride(m, n, 0, y.len(), "skinny GEMM output range")?;
        let (cols_per_cta, arg_count) = match kernel {
            SKINNY_BATCHED_SMALLN => (1, 10),
            SKINNY_BATCHED_K64 => (16, 10),
            SKINNY_TC_REG_BF16 | SKINNY_TC_REG_F32 => (SKINNY_TC_REG_TILE_N, 6),
            _ => (4, 6),
        };
        let args = [
            x.as_arg_at(x_offset)?,
            w.as_arg(),
            y.as_arg(),
            m_i32.into(),
            n_i32.into(),
            k_i32.into(),
            (batches as i32).into(),
            x_stride.into(),
            w_stride.into(),
            out_stride.into(),
        ];
        self.stream.launch(
            self.kernels.function(kernel),
            self.kernels.config(
                kernel,
                [(n_i32 as u32).div_ceil(cols_per_cta), batches, 1],
                0,
            ),
            &args[..arg_count],
        )?;
        Ok(())
    }

    fn validate_live_request(&self, request: Inkling2Request) -> Result<usize, ExecutorError> {
        let idx = usize::from(request.slot);
        let Some(slot) = self.slots.get(idx) else {
            return Err(ExecutorError::InvalidRequest);
        };
        if !slot.in_use || request.generation == 0 || slot.generation != request.generation {
            return Err(ExecutorError::InvalidRequest);
        }
        Ok(idx)
    }

    fn zero_slot_sconv_states(&self, slot_idx: usize) -> Result<(), ExecutorError> {
        let kv_elems = SCONV_STATE_LEN * KV_DIM;
        let h_elems = SCONV_STATE_LEN * HIDDEN_SIZE;
        for visit_sconv in &self.pools.sconv {
            self.stream.copy_device_range(
                &self.pools.sconv_zero_src,
                0,
                &visit_sconv.k_state,
                slot_idx * kv_elems,
                kv_elems,
            )?;
            self.stream.copy_device_range(
                &self.pools.sconv_zero_src,
                0,
                &visit_sconv.v_state,
                slot_idx * kv_elems,
                kv_elems,
            )?;
            self.stream.copy_device_range(
                &self.pools.sconv_zero_src,
                0,
                &visit_sconv.attn_state,
                slot_idx * h_elems,
                h_elems,
            )?;
            self.stream.copy_device_range(
                &self.pools.sconv_zero_src,
                0,
                &visit_sconv.mlp_state,
                slot_idx * h_elems,
                h_elems,
            )?;
        }
        Ok(())
    }

    /// Saves the `len - 1` SWA ring rows that speculative draft tokens `1..len` will
    /// overwrite, so `commit(accepted)` can restore rejected ring entries in O(1).
    fn backup_swa_draft_rows(
        &self,
        slot_idx: usize,
        start_pos: usize,
        len: usize,
    ) -> Result<(), ExecutorError> {
        let draft_count = len - 1;
        let first_ring = (start_pos + 1) % self.swa_ring_stride;
        let first_chunk = draft_count.min(self.swa_ring_stride - first_ring);
        let second_chunk = draft_count - first_chunk;
        let swa_slot_base = slot_idx * self.swa_ring_stride * KV_DIM;
        let bak_slot_base = slot_idx * MAX_SPEC_TOKENS * KV_DIM;

        for (kv, bak) in self.pools.swa_kv.iter().zip(&self.pools.swa_rollback_kv) {
            self.stream.copy_device_range(
                &kv.k,
                swa_slot_base + first_ring * KV_DIM,
                &bak.k,
                bak_slot_base,
                first_chunk * KV_DIM,
            )?;
            self.stream.copy_device_range(
                &kv.v,
                swa_slot_base + first_ring * KV_DIM,
                &bak.v,
                bak_slot_base,
                first_chunk * KV_DIM,
            )?;
            if second_chunk > 0 {
                self.stream.copy_device_range(
                    &kv.k,
                    swa_slot_base,
                    &bak.k,
                    bak_slot_base + first_chunk * KV_DIM,
                    second_chunk * KV_DIM,
                )?;
                self.stream.copy_device_range(
                    &kv.v,
                    swa_slot_base,
                    &bak.v,
                    bak_slot_base + first_chunk * KV_DIM,
                    second_chunk * KV_DIM,
                )?;
            }
        }
        Ok(())
    }

    /// Restores the rejected SWA ring rows `t in keep..verify_len` from backup.
    fn restore_swa_rejected_rows(
        &self,
        slot_idx: usize,
        pre_verify_pos: i64,
        keep: usize,
        verify_len: usize,
    ) -> Result<(), ExecutorError> {
        let start_pos = (pre_verify_pos + 1) as usize;
        let rejected = verify_len - keep;
        let bak_row_offset = keep - 1;
        let first_ring = (start_pos + keep) % self.swa_ring_stride;
        let first_chunk = rejected.min(self.swa_ring_stride - first_ring);
        let second_chunk = rejected - first_chunk;
        let swa_slot_base = slot_idx * self.swa_ring_stride * KV_DIM;
        let bak_slot_base = slot_idx * MAX_SPEC_TOKENS * KV_DIM;

        for (kv, bak) in self.pools.swa_kv.iter().zip(&self.pools.swa_rollback_kv) {
            self.stream.copy_device_range(
                &bak.k,
                bak_slot_base + bak_row_offset * KV_DIM,
                &kv.k,
                swa_slot_base + first_ring * KV_DIM,
                first_chunk * KV_DIM,
            )?;
            self.stream.copy_device_range(
                &bak.v,
                bak_slot_base + bak_row_offset * KV_DIM,
                &kv.v,
                swa_slot_base + first_ring * KV_DIM,
                first_chunk * KV_DIM,
            )?;
            if second_chunk > 0 {
                self.stream.copy_device_range(
                    &bak.k,
                    bak_slot_base + (bak_row_offset + first_chunk) * KV_DIM,
                    &kv.k,
                    swa_slot_base,
                    second_chunk * KV_DIM,
                )?;
                self.stream.copy_device_range(
                    &bak.v,
                    bak_slot_base + (bak_row_offset + first_chunk) * KV_DIM,
                    &kv.v,
                    swa_slot_base,
                    second_chunk * KV_DIM,
                )?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Package validation, weight loading, and NVFP4 / MXFP8 startup preprocessing
// ---------------------------------------------------------------------------

fn state_dims(state: &StateBuffer) -> Vec<u64> {
    state.shape.iter().map(|d| d.get()).collect()
}

fn require_state<'a>(manifest: &'a Manifest, name: &str) -> Result<&'a StateBuffer, ExecutorError> {
    manifest
        .states
        .iter()
        .find(|state| state.name == name)
        .ok_or_else(|| ExecutorError::InvalidPackage(format!("missing required state {name}")))
}

fn check_exact_state(
    manifest: &Manifest,
    name: &str,
    expected_dtype: DType,
    expected_shape: &[u64],
    expected_layout: Layout,
) -> Result<(), ExecutorError> {
    let state = require_state(manifest, name)?;
    let actual_shape = state_dims(state);
    if state.dtype != expected_dtype
        || actual_shape.as_slice() != expected_shape
        || state.layout != expected_layout
    {
        return Err(ExecutorError::InvalidPackage(format!(
            "state {name}: expected ({expected_dtype:?}, {expected_shape:?}, {expected_layout:?}), got ({:?}, {actual_shape:?}, {:?})",
            state.dtype, state.layout
        )));
    }
    Ok(())
}

pub(crate) fn validate_target_manifest_states(
    manifest: &Manifest,
    max_context: usize,
) -> Result<(), ExecutorError> {
    for swa_name in ["swa_key", "swa_value"] {
        let state = require_state(manifest, swa_name)?;
        let dims = state_dims(state);
        let expected = [
            NUM_SWA_VISITS as u64,
            SLIDING_WINDOW as u64,
            KV_HEADS as u64,
            HEAD_DIM as u64,
        ];
        if dims.len() == 4 && dims[1] != SLIDING_WINDOW as u64 {
            return Err(ExecutorError::InvalidPackage(format!(
                "state {swa_name} declares unsupported sliding window {}; Inkling2Executor requires {SLIDING_WINDOW}",
                dims[1]
            )));
        }
        if state.dtype != DType::Bf16
            || dims.as_slice() != expected
            || state.layout != Layout::RowMajor
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "state {swa_name}: expected (Bf16, {expected:?}, RowMajor), got ({:?}, {dims:?}, {:?})",
                state.dtype, state.layout
            )));
        }
    }
    for global_name in ["global_key", "global_value"] {
        let state = require_state(manifest, global_name)?;
        let dims = state_dims(state);
        if state.dtype != DType::Bf16
            || state.layout != Layout::RowMajor
            || dims.len() != 4
            || dims[0] != NUM_GLOBAL_VISITS as u64
            || dims[2] != KV_HEADS as u64
            || dims[3] != HEAD_DIM as u64
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "state {global_name}: expected (Bf16, [{NUM_GLOBAL_VISITS}, <max_ctx>, {KV_HEADS}, {HEAD_DIM}], RowMajor), got ({:?}, {dims:?}, {:?})",
                state.dtype, state.layout
            )));
        }
        if dims[1] < max_context as u64 {
            return Err(ExecutorError::InvalidPackage(format!(
                "Inkling2Executor max_context={max_context} exceeds package {global_name} context limit {}",
                dims[1]
            )));
        }
    }
    for name in ["sconv_k", "sconv_v"] {
        check_exact_state(
            manifest,
            name,
            DType::F32,
            &[NUM_VISITS as u64, KV_DIM as u64, SCONV_K as u64],
            Layout::DimMajor,
        )?;
    }
    for name in ["sconv_attn", "sconv_mlp"] {
        check_exact_state(
            manifest,
            name,
            DType::F32,
            &[NUM_VISITS as u64, HIDDEN_SIZE as u64, SCONV_K as u64],
            Layout::DimMajor,
        )?;
    }
    check_exact_state(manifest, "position", DType::I64, &[1], Layout::RowMajor)?;
    Ok(())
}

/// Validates fixed Inkling-2-Mini checkpoint settings when `config.json` is present alongside
/// the checkpoint directory so unsupported window sizes or DSpark tap visits are rejected at
/// load instead of being silently ignored.
pub(crate) fn validate_checkpoint_config_dir(
    dir: &Path,
    require_dspark_taps: bool,
) -> Result<(), ExecutorError> {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return Ok(());
    }
    let bytes = std::fs::read(&config_path).map_err(|source| ExecutorError::Io {
        path: config_path.clone(),
        source,
    })?;
    let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|err| {
        ExecutorError::InvalidPackage(format!(
            "invalid checkpoint config {}: {err}",
            config_path.display()
        ))
    })?;
    if let Some(text) = json
        .get("text_config")
        .and_then(serde_json::Value::as_object)
    {
        if let Some(window) = text.get("sliding_window_size") {
            let Some(window) = window.as_u64() else {
                return Err(ExecutorError::InvalidPackage(format!(
                    "{}: text_config.sliding_window_size must be a positive integer",
                    config_path.display()
                )));
            };
            if window != SLIDING_WINDOW as u64 {
                return Err(ExecutorError::InvalidPackage(format!(
                    "{}: unsupported Inkling-2-Mini text_config.sliding_window_size {window}; executor requires {SLIDING_WINDOW}",
                    config_path.display()
                )));
            }
        }
    }
    if let Some(mtp) = json
        .get("mtp_config")
        .and_then(serde_json::Value::as_object)
    {
        if let Some(taps_val) = mtp.get("target_layer_ids") {
            let Some(taps_arr) = taps_val.as_array() else {
                return Err(ExecutorError::InvalidPackage(format!(
                    "{}: mtp_config.target_layer_ids must be an array of integers",
                    config_path.display()
                )));
            };
            let mut taps = Vec::with_capacity(taps_arr.len());
            for entry in taps_arr {
                let Some(v) = entry.as_u64() else {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "{}: mtp_config.target_layer_ids entries must be non-negative integers",
                        config_path.display()
                    )));
                };
                taps.push(v as usize);
            }
            if taps.as_slice() != DSPARK_TAP_VISITS {
                return Err(ExecutorError::InvalidPackage(format!(
                    "{}: unsupported Inkling-2-Mini mtp_config.target_layer_ids {taps:?}; executor requires {DSPARK_TAP_VISITS:?}",
                    config_path.display()
                )));
            }
        } else if require_dspark_taps {
            return Err(ExecutorError::InvalidPackage(format!(
                "{}: mtp_config is missing target_layer_ids; executor requires {DSPARK_TAP_VISITS:?}",
                config_path.display()
            )));
        }
        if require_dspark_taps {
            if let Some(window) = mtp.get("sliding_window_size") {
                let Some(window) = window.as_u64() else {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "{}: mtp_config.sliding_window_size must be a positive integer",
                        config_path.display()
                    )));
                };
                if window != SLIDING_WINDOW as u64 {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "{}: unsupported Inkling-2-Mini mtp_config.sliding_window_size {window}; executor requires {SLIDING_WINDOW}",
                        config_path.display()
                    )));
                }
            }
            if let Some(local_val) = mtp.get("local_layer_ids") {
                let Some(local_arr) = local_val.as_array() else {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "{}: mtp_config.local_layer_ids must be an array of integers",
                        config_path.display()
                    )));
                };
                let mut local = Vec::with_capacity(local_arr.len());
                for entry in local_arr {
                    let Some(v) = entry.as_u64() else {
                        return Err(ExecutorError::InvalidPackage(format!(
                            "{}: mtp_config.local_layer_ids entries must be non-negative integers",
                            config_path.display()
                        )));
                    };
                    local.push(v as usize);
                }
                if local.as_slice() != [0, 2] {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "{}: unsupported Inkling-2-Mini mtp_config.local_layer_ids {local:?}; executor requires [0, 2]",
                        config_path.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_package_shape(
    package: &ValidatedPackage<'_>,
    options: &Inkling2ExecutorOptions,
) -> Result<usize, ExecutorError> {
    let manifest = package.manifest();
    match manifest.shape {
        ExecutionShape::Inkling2Loop(shape)
            if shape.first_layer == 0
                && shape.last_layer == (NUM_LAYERS - 1) as u32
                && shape.num_visits == NUM_VISITS as u32 =>
        {
            validate_target_manifest_states(manifest, options.max_context)?;
            let pkg_max_batch = usize::from(shape.batch.max());
            if options.max_slots > pkg_max_batch {
                return Err(ExecutorError::InvalidPackage(format!(
                    "Inkling2Executor max_slots={} exceeds package batch.max={pkg_max_batch}",
                    options.max_slots
                )));
            }
            let max_verify_len =
                (usize::from(shape.max_speculative_tokens) + 1).min(MAX_VERIFY_LEN);
            if options.verify_bm5_attn && max_verify_len <= 1 {
                return Err(ExecutorError::Manifest(
                    "--inkling-verify-bm5 requires package max_speculative_tokens > 0".to_owned(),
                ));
            }
            Ok(max_verify_len)
        }
        other => Err(ExecutorError::InvalidPackage(format!(
            "Inkling2Executor requires shape inkling2_loop 0..23 visits 48, got {other:?}"
        ))),
    }
}

fn resolve_host_tensors(
    package: &ValidatedPackage<'_>,
    options: &Inkling2ExecutorOptions,
) -> Result<Option<Arc<HostTensors>>, ExecutorError> {
    if let Some(host) = &options.host_tensors {
        return Ok(Some(Arc::clone(host)));
    }
    let manifest = package.manifest();
    if manifest.host_tensors.is_empty() && manifest.device_tensors.is_empty() {
        return Ok(None);
    }
    let directory = options.host_dir.as_ref().ok_or_else(|| {
        ExecutorError::InvalidPackage(
            "package references external checkpoint weights; set Inkling2ExecutorOptions::host_dir or host_tensors".to_owned(),
        )
    })?;
    let host =
        HostTensors::open_with_device(&manifest.host_tensors, &manifest.device_tensors, directory)
            .map_err(|err| ExecutorError::InvalidPackage(err.to_string()))?;
    Ok(Some(Arc::new(host)))
}

struct ChunkUploader<'ctx> {
    stage_u8: PinnedBuffer<'ctx, u8>,
    stage_u16: PinnedBuffer<'ctx, u16>,
    stage_f32: PinnedBuffer<'ctx, f32>,
    zero_u8_4m: PinnedBuffer<'ctx, u8>,
    zero_u16_4m: PinnedBuffer<'ctx, u16>,
    zero_f32_4m: PinnedBuffer<'ctx, f32>,
    zero_u8_64k: PinnedBuffer<'ctx, u8>,
    zero_u16_64k: PinnedBuffer<'ctx, u16>,
    zero_f32_64k: PinnedBuffer<'ctx, f32>,
    zero_u8_256: PinnedBuffer<'ctx, u8>,
    zero_u16_256: PinnedBuffer<'ctx, u16>,
    zero_f32_256: PinnedBuffer<'ctx, f32>,
}

trait UploadElement: crate::cuda::Element + Sized {
    fn stage_buf<'a, 'ctx>(
        uploader: &'a mut ChunkUploader<'ctx>,
    ) -> &'a mut PinnedBuffer<'ctx, Self>;
    fn zero_4m<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, Self>;
    fn zero_64k<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, Self>;
    fn zero_256<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, Self>;
}

impl UploadElement for u8 {
    fn stage_buf<'a, 'ctx>(
        uploader: &'a mut ChunkUploader<'ctx>,
    ) -> &'a mut PinnedBuffer<'ctx, u8> {
        &mut uploader.stage_u8
    }
    fn zero_4m<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u8> {
        &uploader.zero_u8_4m
    }
    fn zero_64k<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u8> {
        &uploader.zero_u8_64k
    }
    fn zero_256<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u8> {
        &uploader.zero_u8_256
    }
}

impl UploadElement for u16 {
    fn stage_buf<'a, 'ctx>(
        uploader: &'a mut ChunkUploader<'ctx>,
    ) -> &'a mut PinnedBuffer<'ctx, u16> {
        &mut uploader.stage_u16
    }
    fn zero_4m<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u16> {
        &uploader.zero_u16_4m
    }
    fn zero_64k<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u16> {
        &uploader.zero_u16_64k
    }
    fn zero_256<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, u16> {
        &uploader.zero_u16_256
    }
}

impl UploadElement for f32 {
    fn stage_buf<'a, 'ctx>(
        uploader: &'a mut ChunkUploader<'ctx>,
    ) -> &'a mut PinnedBuffer<'ctx, f32> {
        &mut uploader.stage_f32
    }
    fn zero_4m<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, f32> {
        &uploader.zero_f32_4m
    }
    fn zero_64k<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, f32> {
        &uploader.zero_f32_64k
    }
    fn zero_256<'a, 'ctx>(uploader: &'a ChunkUploader<'ctx>) -> &'a PinnedBuffer<'ctx, f32> {
        &uploader.zero_f32_256
    }
}

impl<'ctx> ChunkUploader<'ctx> {
    fn new(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        const CHUNK_64K: usize = 64 << 10;
        const CHUNK_256: usize = 256;
        Ok(Self {
            stage_u8: ctx.allocate_pinned::<u8>(UPLOAD_CHUNK_BYTES)?,
            stage_u16: ctx.allocate_pinned::<u16>(UPLOAD_CHUNK_BYTES / 2)?,
            stage_f32: ctx.allocate_pinned::<f32>(UPLOAD_CHUNK_BYTES / 4)?,
            zero_u8_4m: ctx.allocate_pinned::<u8>(UPLOAD_CHUNK_BYTES)?,
            zero_u16_4m: ctx.allocate_pinned::<u16>(UPLOAD_CHUNK_BYTES / 2)?,
            zero_f32_4m: ctx.allocate_pinned::<f32>(UPLOAD_CHUNK_BYTES / 4)?,
            zero_u8_64k: ctx.allocate_pinned::<u8>(CHUNK_64K)?,
            zero_u16_64k: ctx.allocate_pinned::<u16>(CHUNK_64K / 2)?,
            zero_f32_64k: ctx.allocate_pinned::<f32>(CHUNK_64K / 4)?,
            zero_u8_256: ctx.allocate_pinned::<u8>(CHUNK_256)?,
            zero_u16_256: ctx.allocate_pinned::<u16>(CHUNK_256 / 2)?,
            zero_f32_256: ctx.allocate_pinned::<f32>(CHUNK_256 / 4)?,
        })
    }

    fn upload_bytes_into<T: UploadElement>(
        &mut self,
        stream: &Stream<'ctx>,
        bytes: &[u8],
        dst: &DeviceBuffer<'ctx, T>,
        dst_elem_offset: usize,
    ) -> Result<(), ExecutorError> {
        let width = std::mem::size_of::<T>();
        debug_assert!(bytes.len().is_multiple_of(width));
        if dst_elem_offset == 0
            && bytes.len() == dst.byte_len()
            && bytes.len() <= UPLOAD_CHUNK_BYTES
        {
            self.stage_u8.as_mut_slice()?[..bytes.len()].copy_from_slice(bytes);
            stream.copy_from_host_bytes_async(&self.stage_u8, 0, dst)?;
            stream.record_event()?.synchronize()?;
            return Ok(());
        }
        let mut byte_pos = 0_usize;
        let mut elem_pos = dst_elem_offset;
        let chunk_max = (UPLOAD_CHUNK_BYTES / width) * width;
        while byte_pos < bytes.len() {
            let take = (bytes.len() - byte_pos).min(chunk_max);
            let slice = &bytes[byte_pos..byte_pos + take];
            if take == chunk_max {
                // Full-chunk fast path: zero extra pinned allocation.
                let stage = T::stage_buf(self);
                stage.as_mut_bytes()?.copy_from_slice(slice);
                stream.copy_from_host_range_async(stage, dst, elem_pos)?;
            } else {
                let elems = take / width;
                let mut typed = stream.allocate_pinned::<T>(elems)?;
                typed.as_mut_bytes()?.copy_from_slice(slice);
                stream.copy_from_host_range_async(&typed, dst, elem_pos)?;
            }
            stream.record_event()?.synchronize()?;
            byte_pos += take;
            elem_pos += take / width;
        }
        Ok(())
    }

    fn upload_zeros_into<T: UploadElement>(
        &mut self,
        stream: &Stream<'ctx>,
        zero_bytes: usize,
        dst: &DeviceBuffer<'ctx, T>,
        dst_elem_offset: usize,
    ) -> Result<(), ExecutorError> {
        let width = std::mem::size_of::<T>();
        debug_assert!(zero_bytes.is_multiple_of(width));
        let mut rem = zero_bytes;
        let mut elem_pos = dst_elem_offset;
        while rem > 0 {
            let step_bytes = if rem >= UPLOAD_CHUNK_BYTES {
                stream.copy_from_host_range_async(T::zero_4m(self), dst, elem_pos)?;
                UPLOAD_CHUNK_BYTES
            } else if rem >= (64 << 10) {
                stream.copy_from_host_range_async(T::zero_64k(self), dst, elem_pos)?;
                64 << 10
            } else if rem >= 256 {
                stream.copy_from_host_range_async(T::zero_256(self), dst, elem_pos)?;
                256
            } else {
                let elems = rem / width;
                let typed = stream.allocate_pinned::<T>(elems)?;
                stream.copy_from_host_range_async(&typed, dst, elem_pos)?;
                rem
            };
            stream.record_event()?.synchronize()?;
            rem -= step_bytes;
            elem_pos += step_bytes / width;
        }
        Ok(())
    }
}

fn check_tensor_meta(
    name: &str,
    actual_dtype: DType,
    actual_shape: &[std::num::NonZeroU64],
    actual_layout: Layout,
    expected_dtype: DType,
    expected_shape: &[u64],
    expected_layout: Layout,
) -> Result<(), ExecutorError> {
    let shape_matches = actual_shape.len() == expected_shape.len()
        && actual_shape
            .iter()
            .zip(expected_shape)
            .all(|(a, &b)| a.get() == b);
    if actual_dtype != expected_dtype || !shape_matches || actual_layout != expected_layout {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected ({expected_dtype:?}, {expected_shape:?}, {expected_layout:?}), got ({actual_dtype:?}, {:?}, {actual_layout:?})",
            actual_shape.iter().map(|d| d.get()).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

fn map_host_tensor_error(err: crate::host_tensors::HostTensorError) -> ExecutorError {
    match err {
        crate::host_tensors::HostTensorError::Io { path, source } => {
            ExecutorError::Io { path, source }
        }
        crate::host_tensors::HostTensorError::Package(pkg) => ExecutorError::Package(pkg),
    }
}

fn verify_and_read_range(
    tensor_name: &str,
    range: &crate::execution_package::DeviceRangeDescriptor,
    source: &DeviceRangeSource<'_>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    defer_page_cache_drop: bool,
) -> Result<Vec<u8>, ExecutorError> {
    let mut buf = vec![0_u8; source.byte_length];
    source
        .file
        .read_exact_at(&mut buf, source.offset)
        .map_err(|err| ExecutorError::Io {
            path: source.path.to_path_buf(),
            source: err,
        })?;
    let actual = match verified_ranges.and_then(|vr| vr.get_for_source(source)) {
        Some(cached_digest) => cached_digest,
        None => sha256(&buf),
    };
    if actual != range.sha256 {
        return Err(ExecutorError::Package(PackageError::HashMismatch(
            tensor_name.to_owned(),
        )));
    }
    if !defer_page_cache_drop {
        drop_device_range_page_cache(source);
    }
    Ok(buf)
}

fn read_device_tensor_slice(
    sources: &[EmbedRange],
    zero_tail_bytes: u64,
    mut byte_offset: u64,
    dst: &mut [u8],
) -> Result<(), ExecutorError> {
    let mut dst_pos = 0_usize;
    let mut cursor = 0_u64;
    for src in sources {
        let len = src.byte_length as u64;
        let end = cursor + len;
        if byte_offset < end {
            let local_off = byte_offset - cursor;
            let avail = (end - byte_offset) as usize;
            let take = (dst.len() - dst_pos).min(avail);
            src.file
                .read_exact_at(&mut dst[dst_pos..dst_pos + take], src.offset + local_off)
                .map_err(|err| ExecutorError::Io {
                    path: src.path.to_path_buf(),
                    source: err,
                })?;
            dst_pos += take;
            byte_offset += take as u64;
            if dst_pos == dst.len() {
                return Ok(());
            }
        }
        cursor = end;
    }
    if dst_pos < dst.len() {
        let remaining = dst.len() - dst_pos;
        let zero_end = cursor + zero_tail_bytes;
        if byte_offset + (remaining as u64) > zero_end {
            return Err(ExecutorError::InvalidPackage(
                "model.llm.embed.weight: out-of-bounds host slice read".to_owned(),
            ));
        }
        dst[dst_pos..].fill(0);
    }
    Ok(())
}

struct TensorLoader<'a, 'ctx> {
    ctx: &'ctx Context,
    stream: &'a Stream<'ctx>,
    package: &'a ValidatedPackage<'a>,
    host_tensors: Option<&'a Arc<HostTensors>>,
    verified_ranges: Option<&'a VerifiedDeviceRanges>,
    defer_page_cache_drop: bool,
    uploader: ChunkUploader<'ctx>,
}

impl<'a, 'ctx> TensorLoader<'a, 'ctx> {
    fn load_device<T: UploadElement>(
        &mut self,
        name: &str,
        expected_dtype: DType,
        expected_shape: &[u64],
        expected_layout: Layout,
    ) -> Result<DeviceBuffer<'ctx, T>, ExecutorError> {
        let expected_elems: usize = expected_shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| ExecutorError::InvalidPackage(format!("{name}: shape overflow")))?;
        let device = self.ctx.allocate::<T>(expected_elems)?;
        self.load_device_into(
            name,
            expected_dtype,
            expected_shape,
            expected_layout,
            &device,
            0,
        )?;
        Ok(device)
    }

    fn load_device_into<T: UploadElement>(
        &mut self,
        name: &str,
        expected_dtype: DType,
        expected_shape: &[u64],
        expected_layout: Layout,
        dst: &DeviceBuffer<'ctx, T>,
        dst_elem_offset: usize,
    ) -> Result<(), ExecutorError> {
        let expected_elems: usize = expected_shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| ExecutorError::InvalidPackage(format!("{name}: shape overflow")))?;
        let end_elem = dst_elem_offset
            .checked_add(expected_elems)
            .ok_or_else(|| ExecutorError::InvalidPackage(format!("{name}: offset overflow")))?;
        if end_elem > dst.len() {
            return Err(ExecutorError::InvalidPackage(format!(
                "{name}: slice {dst_elem_offset}..{end_elem} exceeds buffer len {}",
                dst.len()
            )));
        }
        debug_assert_eq!(
            std::mem::size_of::<T>(),
            expected_dtype.byte_width() as usize
        );

        if let Some((desc, bytes)) = self.package.tensor(name) {
            check_tensor_meta(
                name,
                desc.dtype,
                &desc.shape,
                desc.layout,
                expected_dtype,
                expected_shape,
                expected_layout,
            )?;
            self.uploader
                .upload_bytes_into(self.stream, bytes, dst, dst_elem_offset)?;
            return Ok(());
        }

        if let Some(host) = self.host_tensors
            && let Some((desc, sources)) = host.device(name)
        {
            check_tensor_meta(
                name,
                desc.dtype,
                &desc.shape,
                desc.layout,
                expected_dtype,
                expected_shape,
                expected_layout,
            )?;
            let width = std::mem::size_of::<T>();
            let mut elem_cursor = dst_elem_offset;
            for (range, source) in desc.ranges.iter().zip(&sources) {
                let bytes = verify_and_read_range(
                    name,
                    range,
                    source,
                    self.verified_ranges,
                    self.defer_page_cache_drop,
                )?;
                self.uploader
                    .upload_bytes_into(self.stream, &bytes, dst, elem_cursor)?;
                elem_cursor += bytes.len() / width;
            }
            if desc.zero_tail_bytes > 0 {
                self.uploader.upload_zeros_into(
                    self.stream,
                    desc.zero_tail_bytes as usize,
                    dst,
                    elem_cursor,
                )?;
            }
            return Ok(());
        }

        Err(ExecutorError::MissingTensor(name.to_owned()))
    }

    fn load_host_u16(&self, name: &str, expected_shape: &[u64]) -> Result<Vec<u16>, ExecutorError> {
        read_host_bf16_tensor(
            self.package,
            self.host_tensors.map(Arc::as_ref),
            self.verified_ranges,
            name,
            expected_shape,
            self.defer_page_cache_drop,
        )
    }

    fn load_host_f32(&self, name: &str, expected_shape: &[u64]) -> Result<Vec<f32>, ExecutorError> {
        let expected_elems: usize = expected_shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| ExecutorError::InvalidPackage(format!("{name}: shape overflow")))?;

        let raw_bytes: Vec<u8> = if let Some((desc, bytes)) = self.package.tensor(name) {
            check_tensor_meta(
                name,
                desc.dtype,
                &desc.shape,
                desc.layout,
                DType::F32,
                expected_shape,
                Layout::RowMajor,
            )?;
            bytes.to_vec()
        } else if let Some(host) = self.host_tensors
            && let Some((desc, sources)) = host.device(name)
        {
            check_tensor_meta(
                name,
                desc.dtype,
                &desc.shape,
                desc.layout,
                DType::F32,
                expected_shape,
                Layout::RowMajor,
            )?;
            let mut out = Vec::with_capacity(expected_elems * 4);
            for (range, source) in desc.ranges.iter().zip(&sources) {
                out.extend_from_slice(&verify_and_read_range(
                    name,
                    range,
                    source,
                    self.verified_ranges,
                    self.defer_page_cache_drop,
                )?);
            }
            out.resize(out.len() + desc.zero_tail_bytes as usize, 0);
            out
        } else {
            return Err(ExecutorError::MissingTensor(name.to_owned()));
        };

        let mut floats = Vec::with_capacity(expected_elems);
        for chunk in raw_bytes.chunks_exact(4) {
            floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(floats)
    }

    fn load_embed_source(&self) -> Result<EmbedSource, ExecutorError> {
        const NAME: &str = "model.llm.embed.weight";
        const SHAPE: [u64; 2] = [VOCAB_SIZE as u64, HIDDEN_SIZE as u64];
        if let Some((desc, bytes)) = self.package.tensor(NAME) {
            check_tensor_meta(
                NAME,
                desc.dtype,
                &desc.shape,
                desc.layout,
                DType::Bf16,
                &SHAPE,
                Layout::RowMajor,
            )?;
            let mut data = Vec::with_capacity(VOCAB_SIZE * HIDDEN_SIZE);
            for chunk in bytes.chunks_exact(2) {
                data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            return Ok(EmbedSource::Inline(data));
        }
        if let Some(host) = self.host_tensors
            && let Some((desc, sources)) = host.device(NAME)
        {
            check_tensor_meta(
                NAME,
                desc.dtype,
                &desc.shape,
                desc.layout,
                DType::Bf16,
                &SHAPE,
                Layout::RowMajor,
            )?;
            // Hash-verify every backing checkpoint range before trusting `embed.weight`.
            // When `verified_ranges` already hashed this open-FD range, check the cached
            // digest directly without allocating and reading 926 MB into a throwaway Vec<u8>.
            for (range, source) in desc.ranges.iter().zip(&sources) {
                if let Some(cached_digest) = self
                    .verified_ranges
                    .and_then(|vr| vr.get_for_source(source))
                {
                    if cached_digest != range.sha256 {
                        return Err(ExecutorError::Package(PackageError::HashMismatch(
                            NAME.to_owned(),
                        )));
                    }
                    if !self.defer_page_cache_drop {
                        drop_device_range_page_cache(source);
                    }
                } else {
                    let _ = verify_and_read_range(
                        NAME,
                        range,
                        source,
                        None,
                        self.defer_page_cache_drop,
                    )?;
                }
            }
            let sources = sources
                .into_iter()
                .map(|source| {
                    let file = source.file.try_clone().map_err(|err| ExecutorError::Io {
                        path: source.path.to_path_buf(),
                        source: err,
                    })?;
                    Ok(EmbedRange {
                        file: Arc::new(file),
                        path: source.path.to_path_buf(),
                        offset: source.offset,
                        byte_length: source.byte_length,
                    })
                })
                .collect::<Result<_, ExecutorError>>()?;
            return Ok(EmbedSource::DeviceRanges {
                sources,
                zero_tail_bytes: desc.zero_tail_bytes,
            });
        }
        Err(ExecutorError::MissingTensor(NAME.to_owned()))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_and_preprocess_weights<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    kernels: &Inkling2Kernels<'ctx>,
    scale_max: &DeviceBuffer<'ctx, u32>,
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&Arc<HostTensors>>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    fused_projections: bool,
    fast_ops: bool,
    batched_message_gate: bool,
    defer_page_cache_drop: bool,
) -> Result<ModelWeights<'ctx>, ExecutorError> {
    let mut loader = TensorLoader {
        ctx,
        stream,
        package,
        host_tensors,
        verified_ranges,
        defer_page_cache_drop,
        uploader: ChunkUploader::new(ctx)?,
    };

    let embed = loader.load_embed_source()?;
    let embed_norm_host =
        loader.load_host_u16("model.llm.embed_norm.weight", &[HIDDEN_SIZE as u64])?;
    let embed_norm = ctx.allocate::<u16>(HIDDEN_SIZE)?;
    let mut embed_norm_bytes = Vec::with_capacity(HIDDEN_SIZE * 2);
    for &bits in &embed_norm_host {
        embed_norm_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    loader
        .uploader
        .upload_bytes_into(stream, &embed_norm_bytes, &embed_norm, 0)?;
    let norm = loader.load_device::<u16>(
        "model.llm.norm.weight",
        DType::Bf16,
        &[HIDDEN_SIZE as u64],
        Layout::RowMajor,
    )?;
    let unembed = loader.load_device::<u16>(
        "model.llm.unembed.weight",
        DType::Bf16,
        &[VOCAB_SIZE as u64, HIDDEN_SIZE as u64],
        Layout::RowMajor,
    )?;
    let output_query = loader.load_device::<f32>(
        "model.llm.attn_res.output_query",
        DType::F32,
        &[HIDDEN_SIZE as u64],
        Layout::RowMajor,
    )?;

    // Pack cross-pass queries into `[CORE_LEN, 4, HIDDEN_SIZE]` = `[attn, k, v, mlp]`,
    // matching `tools/reference_inkling2.py:1690-1692`.
    let q_cp = loader.load_host_f32(
        "model.llm.middle_cycle_cross_pass_queries",
        &[(2 * CORE_LEN) as u64, HIDDEN_SIZE as u64],
    )?;
    let kv_cp = loader.load_host_f32(
        "model.llm.middle_cycle_cross_pass_kv_queries",
        &[(2 * CORE_LEN) as u64, HIDDEN_SIZE as u64],
    )?;
    let mut packed_mq = Vec::with_capacity(CORE_LEN * 4 * HIDDEN_SIZE);
    for rel_l in 0..CORE_LEN {
        let q_row = &q_cp[(2 * rel_l) * HIDDEN_SIZE..(2 * rel_l + 1) * HIDDEN_SIZE];
        let mlp_row = &q_cp[(2 * rel_l + 1) * HIDDEN_SIZE..(2 * rel_l + 2) * HIDDEN_SIZE];
        let k_row = &kv_cp[(2 * rel_l) * HIDDEN_SIZE..(2 * rel_l + 1) * HIDDEN_SIZE];
        let v_row = &kv_cp[(2 * rel_l + 1) * HIDDEN_SIZE..(2 * rel_l + 2) * HIDDEN_SIZE];
        packed_mq.extend_from_slice(q_row);
        packed_mq.extend_from_slice(k_row);
        packed_mq.extend_from_slice(v_row);
        packed_mq.extend_from_slice(mlp_row);
    }
    let message_queries = ctx.allocate::<f32>(packed_mq.len())?;
    let mut mq_bytes = Vec::with_capacity(packed_mq.len() * 4);
    for v in &packed_mq {
        mq_bytes.extend_from_slice(&v.to_le_bytes());
    }
    loader
        .uploader
        .upload_bytes_into(stream, &mq_bytes, &message_queries, 0)?;

    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for layer_idx in 0..NUM_LAYERS {
        let p = format!("model.llm.layers.{layer_idx}");
        let is_global = is_global_layer(layer_idx);

        let attn_query = if layer_idx > 0 {
            let q_name = format!("model.llm.attn_res.attn_queries.{}", layer_idx - 1);
            let q_shape: &[u64] = if is_global {
                &[3, HIDDEN_SIZE as u64]
            } else {
                &[HIDDEN_SIZE as u64]
            };
            Some(loader.load_device::<f32>(&q_name, DType::F32, q_shape, Layout::RowMajor)?)
        } else {
            None
        };
        let mlp_query = loader.load_device::<f32>(
            &format!("model.llm.attn_res.mlp_queries.{layer_idx}"),
            DType::F32,
            &[HIDDEN_SIZE as u64],
            Layout::RowMajor,
        )?;

        let fuse_global_projections = is_global && fused_projections && fast_ops;
        let norm_and_sconv = if is_global {
            let packed_norm = if fast_ops {
                let packed = ctx.allocate::<u16>(3 * HIDDEN_SIZE)?;
                for (branch, name) in ["q", "k", "v"].into_iter().enumerate() {
                    loader.load_device_into(
                        &format!("{p}.{name}_input_norm.weight"),
                        DType::Bf16,
                        &[HIDDEN_SIZE as u64],
                        Layout::RowMajor,
                        &packed,
                        branch * HIDDEN_SIZE,
                    )?;
                }
                Some(packed)
            } else {
                None
            };
            let mut load_dynamic_proj = |branch| {
                if fuse_global_projections {
                    Ok(None)
                } else {
                    loader
                        .load_device(
                            &format!("{p}.attn.{branch}_sconv.weight_proj"),
                            DType::Bf16,
                            &[DYNAMIC_SCONV_DIM as u64, HIDDEN_SIZE as u64],
                            Layout::RowMajor,
                        )
                        .map(Some)
                }
            };
            let k_weight_proj = load_dynamic_proj("k")?;
            let v_weight_proj = load_dynamic_proj("v")?;
            LayerNormAndSconv::Global {
                packed_norm,
                q_norm: loader.load_device(
                    &format!("{p}.q_input_norm.weight"),
                    DType::Bf16,
                    &[HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                k_norm: loader.load_device(
                    &format!("{p}.k_input_norm.weight"),
                    DType::Bf16,
                    &[HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                v_norm: loader.load_device(
                    &format!("{p}.v_input_norm.weight"),
                    DType::Bf16,
                    &[HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                k_static_w: loader.load_device(
                    &format!("{p}.attn.k_sconv.static_w"),
                    DType::Bf16,
                    &[SCONV_K as u64, KV_DIM as u64],
                    Layout::RowMajor,
                )?,
                k_weight_proj,
                v_static_w: loader.load_device(
                    &format!("{p}.attn.v_sconv.static_w"),
                    DType::Bf16,
                    &[SCONV_K as u64, KV_DIM as u64],
                    Layout::RowMajor,
                )?,
                v_weight_proj,
            }
        } else {
            LayerNormAndSconv::Swa {
                attn_norm: loader.load_device(
                    &format!("{p}.attn_norm.weight"),
                    DType::Bf16,
                    &[HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                k_sconv: loader.load_device(
                    &format!("{p}.attn.k_sconv.weight"),
                    DType::Bf16,
                    &[KV_DIM as u64, 1, SCONV_K as u64],
                    Layout::RowMajor,
                )?,
                v_sconv: loader.load_device(
                    &format!("{p}.attn.v_sconv.weight"),
                    DType::Bf16,
                    &[KV_DIM as u64, 1, SCONV_K as u64],
                    Layout::RowMajor,
                )?,
            }
        };

        let qrsg = if fused_projections {
            let wqrsg = ctx.allocate::<u16>(QRSG_DIM * HIDDEN_SIZE)?;
            loader.load_device_into(
                &format!("{p}.attn.wq_du.weight"),
                DType::Bf16,
                &[Q_DIM as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wqrsg,
                0,
            )?;
            loader.load_device_into(
                &format!("{p}.attn.wr_du.weight"),
                DType::Bf16,
                &[R_DIM as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wqrsg,
                Q_DIM * HIDDEN_SIZE,
            )?;
            loader.load_device_into(
                &format!("{p}.attn.attn_sink_proj.weight"),
                DType::Bf16,
                &[HEADS as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wqrsg,
                (Q_DIM + R_DIM) * HIDDEN_SIZE,
            )?;
            loader.load_device_into(
                &format!("{p}.attn.gate_attn.weight"),
                DType::Bf16,
                &[Q_DIM as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wqrsg,
                (Q_DIM + R_DIM + HEADS) * HIDDEN_SIZE,
            )?;
            LayerQrsgWeights::Fused { wqrsg }
        } else {
            LayerQrsgWeights::Split {
                wq_du: loader.load_device(
                    &format!("{p}.attn.wq_du.weight"),
                    DType::Bf16,
                    &[Q_DIM as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                wr_du: loader.load_device(
                    &format!("{p}.attn.wr_du.weight"),
                    DType::Bf16,
                    &[R_DIM as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                sink_proj: loader.load_device(
                    &format!("{p}.attn.attn_sink_proj.weight"),
                    DType::Bf16,
                    &[HEADS as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                gate_attn: loader.load_device(
                    &format!("{p}.attn.gate_attn.weight"),
                    DType::Bf16,
                    &[Q_DIM as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
            }
        };
        // Global K and V each share an input with their dynamic convolution projection.
        // Non-core SWA instead shares one input across K and V.
        let kv = if fuse_global_projections {
            let mut load_packed = |branch| {
                let packed = ctx.allocate::<u16>(GLOBAL_KV_PACKED_DIM * HIDDEN_SIZE)?;
                for (name, rows, offset) in [
                    (format!("{p}.attn.w{branch}_dv.weight"), KV_DIM, 0),
                    (
                        format!("{p}.attn.{branch}_sconv.weight_proj"),
                        DYNAMIC_SCONV_DIM,
                        KV_DIM,
                    ),
                ] {
                    loader.load_device_into(
                        &name,
                        DType::Bf16,
                        &[rows as u64, HIDDEN_SIZE as u64],
                        Layout::RowMajor,
                        &packed,
                        offset * HIDDEN_SIZE,
                    )?;
                }
                Ok::<_, ExecutorError>(packed)
            };
            LayerKvWeights::GlobalFused {
                wk: load_packed("k")?,
                wv: load_packed("v")?,
            }
        } else if fused_projections && !is_global && !is_core_layer(layer_idx) {
            let wkv = ctx.allocate::<u16>(KV_PACKED_DIM * HIDDEN_SIZE)?;
            loader.load_device_into(
                &format!("{p}.attn.wk_dv.weight"),
                DType::Bf16,
                &[KV_DIM as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wkv,
                0,
            )?;
            loader.load_device_into(
                &format!("{p}.attn.wv_dv.weight"),
                DType::Bf16,
                &[KV_DIM as u64, HIDDEN_SIZE as u64],
                Layout::RowMajor,
                &wkv,
                KV_DIM * HIDDEN_SIZE,
            )?;
            LayerKvWeights::Fused { wkv }
        } else {
            LayerKvWeights::Split {
                wk_dv: loader.load_device(
                    &format!("{p}.attn.wk_dv.weight"),
                    DType::Bf16,
                    &[KV_DIM as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
                wv_dv: loader.load_device(
                    &format!("{p}.attn.wv_dv.weight"),
                    DType::Bf16,
                    &[KV_DIM as u64, HIDDEN_SIZE as u64],
                    Layout::RowMajor,
                )?,
            }
        };
        let wo_ud = loader.load_device(
            &format!("{p}.attn.wo_ud.weight"),
            DType::Bf16,
            &[HIDDEN_SIZE as u64, Q_DIM as u64],
            Layout::RowMajor,
        )?;
        let q_scale = loader.load_device(
            &format!("{p}.attn.q_l2_clip.scale"),
            DType::Bf16,
            &[HEADS as u64, HEAD_DIM as u64],
            Layout::RowMajor,
        )?;
        let rel_scale = loader.load_device(
            &format!("{p}.attn.rel_l2_clip.scale"),
            DType::Bf16,
            &[HEADS as u64, D_REL as u64],
            Layout::RowMajor,
        )?;
        let rel_proj = loader.load_device(
            &format!("{p}.attn.rel_logits_proj.proj"),
            DType::Bf16,
            &[D_REL as u64, REL_EXTENT as u64],
            Layout::RowMajor,
        )?;
        let attn_sconv = loader.load_device(
            &format!("{p}.attn_sconv.weight"),
            DType::Bf16,
            &[HIDDEN_SIZE as u64, 1, SCONV_K as u64],
            Layout::RowMajor,
        )?;
        let mlp_norm = loader.load_device(
            &format!("{p}.mlp_norm.weight"),
            DType::Bf16,
            &[HIDDEN_SIZE as u64],
            Layout::RowMajor,
        )?;
        let mlp_sconv = loader.load_device(
            &format!("{p}.mlp_sconv.weight"),
            DType::Bf16,
            &[HIDDEN_SIZE as u64, 1, SCONV_K as u64],
            Layout::RowMajor,
        )?;
        let gate_weight = loader.load_device(
            &format!("{p}.mlp.gate.weight"),
            DType::Bf16,
            &[NUM_EXPERTS as u64, HIDDEN_SIZE as u64],
            Layout::RowMajor,
        )?;
        let gate_bias = loader.load_device(
            &format!("{p}.mlp.gate.bias"),
            DType::F32,
            &[NUM_EXPERTS as u64],
            Layout::RowMajor,
        )?;

        let controllers = if is_core_layer(layer_idx) {
            let load_fg = |loader: &mut TensorLoader<'_, 'ctx>,
                           branch: &str,
                           target: &DeviceBuffer<'ctx, u16>,
                           offset| {
                for (i, name) in ["forget", "gain"].into_iter().enumerate() {
                    loader.load_device_into(
                        &format!("{p}.controllers.{branch}.{name}_weight"),
                        DType::Bf16,
                        &[HIDDEN_SIZE as u64, GATE_RANK as u64],
                        Layout::RowMajor,
                        target,
                        offset + i * HIDDEN_SIZE * GATE_RANK,
                    )?;
                }
                Ok::<_, ExecutorError>(())
            };
            let load_single = |loader: &mut TensorLoader<'_, 'ctx>, branch: &str| {
                let down = loader.load_device(
                    &format!("{p}.controllers.{branch}.down_weight"),
                    DType::Bf16,
                    &[GATE_RANK as u64, (2 * HIDDEN_SIZE) as u64],
                    Layout::RowMajor,
                )?;
                let up = if fused_projections {
                    let forget_gain = ctx.allocate::<u16>(2 * HIDDEN_SIZE * GATE_RANK)?;
                    load_fg(loader, branch, &forget_gain, 0)?;
                    MessageGateUpWeights::Fused { forget_gain }
                } else {
                    MessageGateUpWeights::Split {
                        forget: loader.load_device(
                            &format!("{p}.controllers.{branch}.forget_weight"),
                            DType::Bf16,
                            &[HIDDEN_SIZE as u64, GATE_RANK as u64],
                            Layout::RowMajor,
                        )?,
                        gain: loader.load_device(
                            &format!("{p}.controllers.{branch}.gain_weight"),
                            DType::Bf16,
                            &[HIDDEN_SIZE as u64, GATE_RANK as u64],
                            Layout::RowMajor,
                        )?,
                    }
                };
                Ok::<_, ExecutorError>(MessageGateDeviceWeights { down, up })
            };
            Some(if batched_message_gate {
                const BRANCH_WEIGHTS: usize = GATE_RANK * 2 * HIDDEN_SIZE;
                let attn_kv_down = ctx.allocate::<u16>(3 * BRANCH_WEIGHTS)?;
                let attn_kv_fg = ctx.allocate::<u16>(3 * BRANCH_WEIGHTS)?;
                for (i, branch) in ["attn", "k", "v"].into_iter().enumerate() {
                    let offset = i * BRANCH_WEIGHTS;
                    loader.load_device_into(
                        &format!("{p}.controllers.{branch}.down_weight"),
                        DType::Bf16,
                        &[GATE_RANK as u64, (2 * HIDDEN_SIZE) as u64],
                        Layout::RowMajor,
                        &attn_kv_down,
                        offset,
                    )?;
                    load_fg(&mut loader, branch, &attn_kv_fg, offset)?;
                }
                MessageGateControllers::Batched(BatchedMessageGateWeights {
                    attn_kv_down,
                    attn_kv_fg,
                    mlp: load_single(&mut loader, "mlp")?,
                })
            } else {
                MessageGateControllers::Separate([
                    load_single(&mut loader, "attn")?,
                    load_single(&mut loader, "k")?,
                    load_single(&mut loader, "v")?,
                    load_single(&mut loader, "mlp")?,
                ])
            })
        } else {
            None
        };

        let experts = if layer_idx < NVFP4_LAYER_COUNT {
            let (w13_weight, w13_scale, w13_global) = preprocess_nvfp4_projection(
                ctx,
                stream,
                kernels,
                scale_max,
                &mut loader,
                &format!("{p}.mlp.experts.w13"),
                W13_OUT,
                HIDDEN_SIZE,
            )?;
            let (w2_weight, w2_scale, w2_global) = preprocess_nvfp4_projection(
                ctx,
                stream,
                kernels,
                scale_max,
                &mut loader,
                &format!("{p}.mlp.experts.w2"),
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
            )?;
            LayerExperts::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_global,
                w2_weight,
                w2_scale,
                w2_global,
            }
        } else {
            let (w13_weight, w13_scale) = preprocess_mxfp8_projection(
                ctx,
                stream,
                kernels,
                &mut loader,
                &format!("{p}.mlp.experts.w13"),
                W13_OUT,
                HIDDEN_SIZE,
            )?;
            let (w2_weight, w2_scale) = preprocess_mxfp8_projection(
                ctx,
                stream,
                kernels,
                &mut loader,
                &format!("{p}.mlp.experts.w2"),
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
            )?;
            LayerExperts::Mxfp8 {
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
            }
        };

        layers.push(LayerWeights {
            attn_query,
            mlp_query,
            norm_and_sconv,
            qrsg,
            kv,
            wo_ud,
            q_scale,
            rel_scale,
            rel_proj,
            attn_sconv,
            mlp_norm,
            mlp_sconv,
            gate_weight,
            gate_bias,
            controllers,
            experts,
        });
    }

    Ok(ModelWeights {
        embed,
        embed_norm,
        embed_norm_host,
        norm,
        unembed,
        output_query,
        message_queries,
        layers,
    })
}

/// Reads and SHA-256 verifies a row-major BF16 tensor on the host from either inline package
/// bytes or `--reference-weights` `HostTensors` device ranges.
fn read_host_bf16_tensor(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    name: &str,
    expected_shape: &[u64],
    defer_page_cache_drop: bool,
) -> Result<Vec<u16>, ExecutorError> {
    let expected_elems: usize = expected_shape
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| ExecutorError::InvalidPackage(format!("{name}: shape overflow")))?;

    let raw_bytes: Vec<u8> = if let Some((desc, bytes)) = package.tensor(name) {
        check_tensor_meta(
            name,
            desc.dtype,
            &desc.shape,
            desc.layout,
            DType::Bf16,
            expected_shape,
            Layout::RowMajor,
        )?;
        bytes.to_vec()
    } else if let Some(host) = host_tensors
        && let Some((desc, sources)) = host.device(name)
    {
        check_tensor_meta(
            name,
            desc.dtype,
            &desc.shape,
            desc.layout,
            DType::Bf16,
            expected_shape,
            Layout::RowMajor,
        )?;
        let mut out = Vec::with_capacity(expected_elems * 2);
        for (range, source) in desc.ranges.iter().zip(&sources) {
            out.extend_from_slice(&verify_and_read_range(
                name,
                range,
                source,
                verified_ranges,
                defer_page_cache_drop,
            )?);
        }
        out.resize(out.len() + desc.zero_tail_bytes as usize, 0);
        out
    } else {
        return Err(ExecutorError::MissingTensor(name.to_owned()));
    };

    if raw_bytes.len() != expected_elems * 2 {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name}: expected {} bytes, got {}",
            expected_elems * 2,
            raw_bytes.len()
        )));
    }
    Ok(raw_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect())
}

/// Reads target `model.llm.unembed.weight` (`[201024, 2304]` BF16) on the host for load-time
/// FP64 `MarkovHead` folding in `DSparkDrafter::load` (drop immediately after folding!).
pub fn read_unembed_host_bf16(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
) -> Result<Vec<u16>, ExecutorError> {
    read_unembed_host_bf16_with_drop(package, host_tensors, false)
}

/// Same as [`read_unembed_host_bf16`], optionally keeping `unembed.weight` in OS page cache
/// while concurrent `DP=2` GPU loaders upload it to device.
pub fn read_unembed_host_bf16_with_drop(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    defer_page_cache_drop: bool,
) -> Result<Vec<u16>, ExecutorError> {
    read_unembed_host_bf16_verified(package, host_tensors, None, defer_page_cache_drop)
}

/// Same as [`read_unembed_host_bf16_with_drop`], reusing pre-verified external checkpoint
/// range digests from `verified_ranges` when present.
pub fn read_unembed_host_bf16_verified(
    package: &ValidatedPackage<'_>,
    host_tensors: Option<&HostTensors>,
    verified_ranges: Option<&VerifiedDeviceRanges>,
    defer_page_cache_drop: bool,
) -> Result<Vec<u16>, ExecutorError> {
    read_host_bf16_tensor(
        package,
        host_tensors,
        verified_ranges,
        "model.llm.unembed.weight",
        &[VOCAB_SIZE as u64, HIDDEN_SIZE as u64],
        defer_page_cache_drop,
    )
}

#[allow(clippy::too_many_arguments)]
fn preprocess_nvfp4_projection<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    kernels: &Inkling2Kernels<'ctx>,
    scale_max: &DeviceBuffer<'ctx, u32>,
    loader: &mut TensorLoader<'_, 'ctx>,
    prefix: &str,
    size_n: usize,
    size_k: usize,
) -> Result<
    (
        DeviceBuffer<'ctx, u8>,
        DeviceBuffer<'ctx, u8>,
        DeviceBuffer<'ctx, f32>,
    ),
    ExecutorError,
> {
    let groups = size_k / 16;
    let raw_weight = loader.load_device::<u8>(
        &format!("{prefix}_weight"),
        DType::U8,
        &[NUM_EXPERTS as u64, size_n as u64, (size_k / 2) as u64],
        Layout::ModeloptNvfp4WeightV1,
    )?;
    let raw_scales = loader.load_device::<u8>(
        &format!("{prefix}_weight_scale"),
        DType::Fp8E4m3,
        &[NUM_EXPERTS as u64, size_n as u64, groups as u64],
        Layout::ModeloptNvfp4BlockScaleV1,
    )?;
    let raw_globals = loader.load_device::<f32>(
        &format!("{prefix}_weight_scale_2"),
        DType::F32,
        &[NUM_EXPERTS as u64],
        Layout::ModeloptNvfp4GlobalScaleV1,
    )?;

    let weight_out = ctx.allocate::<u8>(raw_weight.len())?;
    let scales_out = ctx.allocate::<u8>(raw_scales.len())?;
    let global_elements = if kernels.has_dual_w13_global_scale() {
        2 * NUM_EXPERTS
    } else {
        NUM_EXPERTS
    };
    let globals_out = ctx.allocate::<f32>(global_elements)?;
    let weight_words = size_n * size_k / 8;

    stream.launch(
        kernels.function("marlin_repack_nvfp4"),
        LaunchConfig::new(
            [kernels.sms() as u32, NUM_EXPERTS as u32, 1],
            [256, 1, 1],
            REPACK_NVFP4_SHARED_BYTES,
        ),
        &[
            raw_weight.as_arg(),
            weight_out.as_arg(),
            (size_k as i32).into(),
            (size_n as i32).into(),
            (weight_words as i32).into(),
            (weight_words as i32).into(),
        ],
    )?;
    stream.launch(
        kernels.function("marlin_zero_i32"),
        LaunchConfig::one_dimensional(1, 256),
        &[scale_max.as_arg(), 1_i32.into()],
    )?;
    stream.launch(
        kernels.function("marlin_nvfp4_scale_reduce"),
        LaunchConfig::one_dimensional(raw_scales.len().div_ceil(256) as u32, 256),
        &[
            raw_scales.as_arg(),
            scale_max.as_arg(),
            (raw_scales.len() as i32).into(),
        ],
    )?;
    stream.launch(
        kernels.function("marlin_nvfp4_process_scales"),
        LaunchConfig::new(
            [
                (groups * size_n).div_ceil(256) as u32,
                NUM_EXPERTS as u32,
                1,
            ],
            [256, 1, 1],
            0,
        ),
        &[
            raw_scales.as_arg(),
            scales_out.as_arg(),
            scale_max.as_arg(),
            (groups as i32).into(),
            (size_n as i32).into(),
        ],
    )?;
    // Inkling-2-Mini has `global_stride = 1` for BOTH `w13` and `w2` (`shape = [128]`).
    stream.launch(
        kernels.function("marlin_nvfp4_process_global_scales"),
        LaunchConfig::one_dimensional(1, 256),
        &[
            raw_globals.as_arg(),
            globals_out.as_arg(),
            scale_max.as_arg(),
            (NUM_EXPERTS as i32).into(),
            1_i32.into(),
        ],
    )?;
    // Synchronize before dropping raw buffers so peak VRAM only adds one projection at a time.
    stream.synchronize()?;
    drop(raw_weight);
    drop(raw_scales);
    drop(raw_globals);
    Ok((weight_out, scales_out, globals_out))
}

#[allow(clippy::too_many_arguments)]
fn preprocess_mxfp8_projection<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    kernels: &Inkling2Kernels<'ctx>,
    loader: &mut TensorLoader<'_, 'ctx>,
    prefix: &str,
    size_n: usize,
    size_k: usize,
) -> Result<(DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, u8>), ExecutorError> {
    let groups = size_k / 32;
    let raw_weight = loader.load_device::<u8>(
        &format!("{prefix}_weight"),
        DType::Fp8E4m3,
        &[NUM_EXPERTS as u64, size_n as u64, size_k as u64],
        Layout::Mxfp8E4m3WeightV1,
    )?;
    let raw_scales = loader.load_device::<u8>(
        &format!("{prefix}_weight_scale"),
        DType::U8,
        &[NUM_EXPERTS as u64, size_n as u64, groups as u64],
        Layout::Mxfp8Ue8m0ScaleV1,
    )?;

    let weight_out = ctx.allocate::<u8>(raw_weight.len())?;
    let scales_out = ctx.allocate::<u8>(raw_scales.len())?;
    let weight_words = size_n * size_k / 4;

    stream.launch(
        kernels.function("marlin_repack_mxfp8"),
        LaunchConfig::new(
            [kernels.sms() as u32, NUM_EXPERTS as u32, 1],
            [256, 1, 1],
            REPACK_MXFP8_SHARED_BYTES,
        ),
        &[
            raw_weight.as_arg(),
            weight_out.as_arg(),
            (size_k as i32).into(),
            (size_n as i32).into(),
            (weight_words as i32).into(),
            (weight_words as i32).into(),
        ],
    )?;
    stream.launch(
        kernels.function("marlin_mxfp8_process_scales"),
        LaunchConfig::new(
            [
                (groups * size_n).div_ceil(256) as u32,
                NUM_EXPERTS as u32,
                1,
            ],
            [256, 1, 1],
            0,
        ),
        &[
            raw_scales.as_arg(),
            scales_out.as_arg(),
            (groups as i32).into(),
            (size_n as i32).into(),
        ],
    )?;
    stream.synchronize()?;
    drop(raw_weight);
    drop(raw_scales);
    Ok((weight_out, scales_out))
}

fn allocate_state_pools<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    options: &Inkling2ExecutorOptions,
    swa_ring_stride: usize,
) -> Result<StatePools<'ctx>, ExecutorError> {
    let max_slots = options.max_slots;
    let swa_elems = max_slots * swa_ring_stride * KV_DIM;
    let swa_rollback_elems = max_slots * MAX_SPEC_TOKENS * KV_DIM;
    let global_elems = max_slots * options.max_context * KV_DIM;

    let mut swa_kv = Vec::with_capacity(NUM_SWA_VISITS);
    let mut swa_rollback_kv = Vec::with_capacity(NUM_SWA_VISITS);
    let mut global_kv = Vec::with_capacity(NUM_GLOBAL_VISITS);
    let mut visit_kv_map = [VisitKvKind::Swa(0); NUM_VISITS];

    for (visit_idx, &layer_idx) in LAYER_SCHEDULE.iter().enumerate() {
        if is_global_layer(layer_idx) {
            let idx = global_kv.len();
            global_kv.push(KvPair {
                k: ctx.allocate(global_elems)?,
                v: ctx.allocate(global_elems)?,
            });
            visit_kv_map[visit_idx] = VisitKvKind::Global(idx);
        } else {
            let idx = swa_kv.len();
            swa_kv.push(KvPair {
                k: ctx.allocate(swa_elems)?,
                v: ctx.allocate(swa_elems)?,
            });
            swa_rollback_kv.push(KvPair {
                k: ctx.allocate(swa_rollback_elems)?,
                v: ctx.allocate(swa_rollback_elems)?,
            });
            visit_kv_map[visit_idx] = VisitKvKind::Swa(idx);
        }
    }
    debug_assert_eq!(swa_kv.len(), NUM_SWA_VISITS);
    debug_assert_eq!(global_kv.len(), NUM_GLOBAL_VISITS);

    let mut sconv = Vec::with_capacity(NUM_VISITS);
    for _ in 0..NUM_VISITS {
        sconv.push(VisitSconvPools {
            k_state: ctx.allocate(max_slots * SCONV_STATE_LEN * KV_DIM)?,
            v_state: ctx.allocate(max_slots * SCONV_STATE_LEN * KV_DIM)?,
            attn_state: ctx.allocate(max_slots * SCONV_STATE_LEN * HIDDEN_SIZE)?,
            mlp_state: ctx.allocate(max_slots * SCONV_STATE_LEN * HIDDEN_SIZE)?,
            k_window: ctx.allocate(max_slots * SCONV_WINDOW_STRIDE * KV_DIM)?,
            v_window: ctx.allocate(max_slots * SCONV_WINDOW_STRIDE * KV_DIM)?,
            attn_window: ctx.allocate(max_slots * SCONV_WINDOW_STRIDE * HIDDEN_SIZE)?,
            mlp_window: ctx.allocate(max_slots * SCONV_WINDOW_STRIDE * HIDDEN_SIZE)?,
        });
    }

    let sconv_zero_host = ctx.allocate_pinned::<f32>(SCONV_STATE_LEN * HIDDEN_SIZE)?;
    let sconv_zero_src = ctx.allocate::<f32>(SCONV_STATE_LEN * HIDDEN_SIZE)?;
    stream.copy_from_host(&sconv_zero_host, &sconv_zero_src)?;

    let sconv_commit = if options.fast_ops {
        let count = NUM_VISITS * 4;
        let ptrs = ctx.allocate::<u8>(count * 2 * size_of::<u64>())?;
        let channels = ctx.allocate::<i32>(count)?;
        let mut ptrs_host = ctx.allocate_pinned::<u8>(ptrs.len())?;
        let mut channels_host = ctx.allocate_pinned::<i32>(channels.len())?;
        let addr = ptrs_host.as_mut_slice()?;
        let widths = channels_host.as_mut_slice()?;
        for (visit, pool) in sconv.iter().enumerate() {
            for (branch, (window, state, c)) in [
                (&pool.k_window, &pool.k_state, KV_DIM),
                (&pool.v_window, &pool.v_state, KV_DIM),
                (&pool.attn_window, &pool.attn_state, HIDDEN_SIZE),
                (&pool.mlp_window, &pool.mlp_state, HIDDEN_SIZE),
            ]
            .into_iter()
            .enumerate()
            {
                let idx = visit * 4 + branch;
                let offset = idx * 2 * size_of::<u64>();
                addr[offset..offset + 8].copy_from_slice(&window.raw_address().to_le_bytes());
                addr[offset + 8..offset + 16].copy_from_slice(&state.raw_address().to_le_bytes());
                widths[idx] = c as i32;
            }
        }
        stream.copy_from_host_async(&ptrs_host, &ptrs)?;
        stream.copy_from_host_async(&channels_host, &channels)?;
        stream.synchronize()?;
        Some(SconvCommitTable { ptrs, channels })
    } else {
        None
    };

    Ok(StatePools {
        swa_kv,
        swa_rollback_kv,
        global_kv,
        visit_kv_map,
        sconv,
        sconv_commit,
        sconv_zero_src,
    })
}

fn allocate_scratch<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    kernels: &Inkling2Kernels<'ctx>,
    options: &Inkling2ExecutorOptions,
    max_verify_len: usize,
) -> Result<StepScratch<'ctx>, ExecutorError> {
    let m = options.max_step_tokens;
    let max_slots = options.max_slots;
    let sms = kernels.sms();
    let grouped_attn = prefill_groups_enabled(options);
    let max_align_block = options.max_moe_align_block();

    let marlin_locks = ctx.allocate::<i32>(sms as usize * 4)?;
    let marlin_scale_max = ctx.allocate::<u32>(1)?;
    stream.launch(
        kernels.function("marlin_zero_i32"),
        LaunchConfig::one_dimensional(marlin_locks.len().div_ceil(256) as u32, 256),
        &[marlin_locks.as_arg(), (marlin_locks.len() as i32).into()],
    )?;
    stream.launch(
        kernels.function("marlin_zero_i32"),
        LaunchConfig::one_dimensional(1, 256),
        &[marlin_scale_max.as_arg(), 1_i32.into()],
    )?;

    let const_zeros_host = ctx.allocate_pinned::<f32>(m * HIDDEN_SIZE)?;
    let mut const_twenty_host = ctx.allocate_pinned::<f32>(m * HIDDEN_SIZE)?;
    const_twenty_host.as_mut_slice()?.fill(20.0_f32);
    let const_zeros_f32 = ctx.allocate::<f32>(m * HIDDEN_SIZE)?;
    let const_twenty_f32 = ctx.allocate::<f32>(m * HIDDEN_SIZE)?;
    stream.copy_from_host_async(&const_zeros_host, &const_zeros_f32)?;
    stream.copy_from_host_async(&const_twenty_host, &const_twenty_f32)?;
    stream.synchronize()?;

    let moe_swiglu_caps_f32 = if options.moe_fused_swiglu {
        let mut caps_host = ctx.allocate_pinned::<f32>(2)?;
        caps_host
            .as_mut_slice()?
            .copy_from_slice(&[MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP]);
        let caps = ctx.allocate(2)?;
        stream.copy_from_host(&caps_host, &caps)?;
        Some(caps)
    } else {
        None
    };
    let dspark_taps_bf16 = if options.capture_dspark_taps {
        Some(ctx.allocate::<u16>(m * 4 * HIDDEN_SIZE)?)
    } else {
        None
    };

    let loop_cd = if options.loop_cd_logits {
        let coda_sconv_backup = (CODA_START..NUM_VISITS)
            .map(|_| {
                let slots = options.max_slots * SCONV_STATE_LEN;
                Ok::<_, CudaError>(CodaSconvBackup {
                    k_state: ctx.allocate(slots * KV_DIM)?,
                    v_state: ctx.allocate(slots * KV_DIM)?,
                    attn_state: ctx.allocate(slots * HIDDEN_SIZE)?,
                    mlp_state: ctx.allocate(slots * HIDDEN_SIZE)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let control_mask_bits_dev = ctx.allocate(LOOP_CD_CONTROL_WORDS)?;
        upload_loop_cd_control_mask(
            ctx,
            stream,
            &control_mask_bits_dev,
            &options.loop_cd_control_token_ids,
        )?;
        Some(LoopCdScratch {
            pass0_block2_f32: ctx.allocate(m * HIDDEN_SIZE)?,
            pass0_x_f32: ctx.allocate(m * HIDDEN_SIZE)?,
            pass2_block2_f32: ctx.allocate(m * HIDDEN_SIZE)?,
            pass2_x_f32: ctx.allocate(m * HIDDEN_SIZE)?,
            coda_sconv_backup,
            logits_ref_f32: ctx.allocate(logits_f32_elements(options, max_verify_len))?,
            part_stats_f32: ctx
                .allocate(max_logit_rows(options, max_verify_len) * TOPK_SPLITS * 4)?,
            row_active_mask_dev: ctx.allocate(m)?,
            row_active_mask_host: ctx.allocate_pinned(m)?,
            control_mask_bits_dev,
        })
    } else {
        None
    };

    Ok(StepScratch {
        loop_cd,
        cublas_workspace: ctx.allocate(CUBLAS_WORKSPACE_BYTES)?,
        marlin_locks,
        marlin_c_tmp: ctx.allocate(marlin_c_tmp_elements(sms, m, max_align_block))?,
        marlin_scale_max,

        const_zeros_f32,
        const_twenty_f32,
        dspark_taps_bf16,

        input_embed_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        x_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        x_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        residual_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        blocks_f32: ctx.allocate(MAX_ATTN_RES_BLOCKS * m * HIDDEN_SIZE)?,
        pre_loop_x_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        prev_blocks_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        prev_partial_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        attn_res_out_f32: ctx.allocate(3 * m * HIDDEN_SIZE)?,
        msg_out_f32: ctx.allocate(4 * m * HIDDEN_SIZE)?,
        mg_parts_f32: ctx.allocate(3 * m * HIDDEN_SIZE)?,
        mg_cat_bf16: ctx.allocate(m * 2 * HIDDEN_SIZE)?,
        mg_gate_bf16: ctx.allocate(m * GATE_RANK)?,
        mg_forget_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        mg_gain_f32: ctx.allocate(m * HIDDEN_SIZE)?,

        norm_qkv_bf16: if options.fast_ops {
            Some(ctx.allocate(3 * m * HIDDEN_SIZE)?)
        } else {
            None
        },
        norm_q_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        norm_k_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        norm_v_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        q_proj_bf16: ctx.allocate(m * Q_DIM)?,
        q_ready_bf16: ctx.allocate(m * Q_DIM)?,
        k_proj_bf16: ctx.allocate(m * KV_DIM)?,
        k_sconv_bf16: ctx.allocate(m * KV_DIM)?,
        v_proj_bf16: ctx.allocate(m * KV_DIM)?,
        v_sconv_bf16: ctx.allocate(m * KV_DIM)?,
        k_dyn_bf16: ctx.allocate(m * KV_HEADS * SCONV_K)?,
        v_dyn_bf16: ctx.allocate(m * KV_HEADS * SCONV_K)?,
        r_proj_bf16: ctx.allocate(m * R_DIM)?,
        r_ready_bf16: ctx.allocate(m * R_DIM)?,
        sink_bf16: ctx.allocate(m * HEADS)?,
        gate_attn_bf16: ctx.allocate(m * Q_DIM)?,
        attn_out_bf16: ctx.allocate(m * Q_DIM)?,
        global_partial_o: ctx.allocate(m * GLOBAL_ATTN_MAX_SPLITS * HEADS * HEAD_DIM)?,
        global_partial_m: ctx.allocate(m * GLOBAL_ATTN_MAX_SPLITS * HEADS)?,
        global_partial_l: ctx.allocate(m * GLOBAL_ATTN_MAX_SPLITS * HEADS)?,
        o_proj_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        attn_sconv_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        attn_sconv_f32: ctx.allocate(m * HIDDEN_SIZE)?,

        mlp_hidden_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        mlp_gated_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        mlp_in_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        router_logits_bf16: ctx.allocate(m * NUM_EXPERTS)?,
        topk_ids: ctx.allocate(m * TOP_K)?,
        topk_weights: ctx.allocate(m * TOP_K)?,
        sorted_token_ids: ctx.allocate(align_tokens_capacity(m, max_align_block))?,
        expert_ids: ctx.allocate(align_blocks_capacity(m, max_align_block))?,
        total_tokens_post_pad: ctx.allocate(1)?,
        moe_gate_up_bf16: ctx.allocate(m * TOP_K * W13_OUT)?,
        moe_swiglu_caps_f32,
        moe_act_bf16: ctx.allocate(m * TOP_K * INTERMEDIATE_SIZE)?,
        moe_partial_bf16: ctx.allocate(m * TOP_K * HIDDEN_SIZE)?,
        moe_reduced_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        mlp_sconv_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        mlp_sconv_f32: ctx.allocate(m * HIDDEN_SIZE)?,

        final_pre_norm_f32: ctx.allocate(m * HIDDEN_SIZE)?,
        final_normed_bf16: ctx.allocate(m * HIDDEN_SIZE)?,
        logits_f32: ctx.allocate(logits_f32_elements(options, max_verify_len))?,
        topk_part_keys: ctx.allocate(m * TOPK_SPLITS * TOPK_CANDIDATES)?,
        topk_part_nan: ctx.allocate(m * TOPK_SPLITS)?,
        topk_out_logits: ctx.allocate(m * TOPK_CANDIDATES)?,
        topk_out_ids: ctx.allocate(m * TOPK_CANDIDATES)?,
        argmax_out: ctx.allocate(m)?,

        slot_ids_dev: ctx.allocate(m)?,
        positions_dev: ctx.allocate(m)?,
        req_slot_ids_dev: ctx.allocate(max_slots)?,
        seq_starts_dev: ctx.allocate(max_slots + 1)?,
        commit_slot_ids_dev: ctx.allocate(max_slots)?,
        commit_accepted_dev: ctx.allocate(max_slots)?,
        group_starts_dev: if grouped_attn {
            Some(ctx.allocate(m)?)
        } else {
            None
        },
        group_lens_dev: if grouped_attn {
            Some(ctx.allocate(m)?)
        } else {
            None
        },

        input_embed_host: ctx.allocate_pinned(m * HIDDEN_SIZE)?,
        slot_ids_host: ctx.allocate_pinned(m)?,
        positions_host: ctx.allocate_pinned(m)?,
        req_slot_ids_host: ctx.allocate_pinned(max_slots)?,
        seq_starts_host: ctx.allocate_pinned(max_slots + 1)?,
        commit_slot_ids_host: ctx.allocate_pinned(max_slots)?,
        commit_accepted_host: ctx.allocate_pinned(max_slots)?,
        group_starts_host: if grouped_attn {
            Some(ctx.allocate_pinned(m)?)
        } else {
            None
        },
        group_lens_host: if grouped_attn {
            Some(ctx.allocate_pinned(m)?)
        } else {
            None
        },
        topk_logits_host: ctx.allocate_pinned(m * TOPK_CANDIDATES)?,
        topk_ids_host: ctx.allocate_pinned(m * TOPK_CANDIDATES)?,
        argmax_host: ctx.allocate_pinned(m)?,

        dummy_u8: ctx.allocate(1)?,
        dummy_bf16: ctx.allocate(1)?,
        dummy_f32: ctx.allocate(1)?,
        dummy_i32: ctx.allocate(1)?,
    })
}

fn preplan_batched_message_gate(
    blas: &Blas<'_>,
    options: &Inkling2ExecutorOptions,
    m: usize,
) -> Result<(), ExecutorError> {
    if !options.batched_message_gate
        || options
            .skinny_gemm_kernel([m, GATE_RANK, 2 * HIDDEN_SIZE], GemmOutput::Bf16)
            .is_some()
    {
        return Ok(());
    }
    let m = m as u32;
    if (m as usize) <= MAX_VERIFY_LEN {
        blas.preplan_bf16_strided_batched(
            CUBLAS_WORKSPACE_BYTES,
            m,
            GATE_RANK as u32,
            (2 * HIDDEN_SIZE) as u32,
            1,
            0,
            0,
            0,
        )?;
    } else {
        blas.preplan_bf16_strided_batched(
            CUBLAS_WORKSPACE_BYTES,
            m,
            GATE_RANK as u32,
            (2 * HIDDEN_SIZE) as u32,
            3,
            (GATE_RANK * 2 * HIDDEN_SIZE) as i64,
            (m as usize * 2 * HIDDEN_SIZE) as i64,
            (m as usize * GATE_RANK) as i64,
        )?;
    }
    blas.preplan_bf16_to_f32_strided_batched(
        CUBLAS_WORKSPACE_BYTES,
        m,
        (2 * HIDDEN_SIZE) as u32,
        GATE_RANK as u32,
        3,
        (2 * HIDDEN_SIZE * GATE_RANK) as i64,
        (m as usize * GATE_RANK) as i64,
        (m as usize * 2 * HIDDEN_SIZE) as i64,
    )?;
    Ok(())
}

/// P23 startup-only cuBLASLt autotuning across all fixed Inkling-2-Mini dense shapes.
fn run_startup_cublaslt_autotune<'ctx>(
    blas: &mut Blas<'ctx>,
    stream: &Stream<'ctx>,
    weights: &ModelWeights<'ctx>,
    scratch: &StepScratch<'ctx>,
    options: &Inkling2ExecutorOptions,
    fused_projections: bool,
    max_verify_len: usize,
) -> Result<(), ExecutorError> {
    let base_ms: &[u32] = if options.full_graph_buckets || options.fused_projections {
        &STARTUP_AUTOTUNE_MS_FULL
    } else {
        &STARTUP_AUTOTUNE_MS
    };
    let mut ms: Vec<u32> = base_ms
        .iter()
        .copied()
        .filter(|&m| (m as usize) <= options.max_step_tokens)
        .collect();
    let max_m = options.max_step_tokens as u32;
    if !ms.contains(&max_m) {
        ms.push(max_m);
    }

    let l0 = &weights.layers[0];
    let global_layer = &weights.layers[5];
    let LayerNormAndSconv::Global { k_weight_proj, .. } = &global_layer.norm_and_sconv else {
        unreachable!("layer 5 is global");
    };
    let core_ctrl = match weights.layers[CORE_START]
        .controllers
        .as_ref()
        .expect("core layer 6 has controllers")
    {
        MessageGateControllers::Separate(branches) => &branches[0],
        MessageGateControllers::Batched(weights) => &weights.mlp,
    };

    for &m in &ms {
        preplan_batched_message_gate(blas, options, m as usize)?;
        // BF16 -> BF16 dense shapes
        if fused_projections {
            let LayerQrsgWeights::Fused { wqrsg } = &l0.qrsg else {
                unreachable!("fused_projections always fuses layer 0 qrsg");
            };
            let LayerKvWeights::Fused { wkv } = &l0.kv else {
                unreachable!("fused_projections always fuses non-core SWA layer 0 kv");
            };
            let (kv_w, kv_out, kv_n) = match &global_layer.kv {
                // Without fast ops, the Global layer uses separate KV and dynamic projections.
                LayerKvWeights::Split { wk_dv, .. } => (wk_dv, &scratch.k_proj_bf16, KV_DIM as u32),
                LayerKvWeights::GlobalFused { wk, .. } => {
                    (&*wk, &scratch.moe_partial_bf16, GLOBAL_KV_PACKED_DIM as u32)
                }
                _ => unreachable!("global projection layout"),
            };
            let split_dynamic = k_weight_proj.as_ref().map(|w| {
                (
                    &scratch.norm_q_bf16,
                    w,
                    &scratch.k_dyn_bf16,
                    DYNAMIC_SCONV_DIM as u32,
                    HIDDEN_SIZE as u32,
                )
            });
            let split_core_kv = match &weights.layers[CORE_START].kv {
                LayerKvWeights::Split { wk_dv, .. } if k_weight_proj.is_none() => Some((
                    &scratch.norm_q_bf16,
                    wk_dv,
                    &scratch.k_proj_bf16,
                    KV_DIM as u32,
                    HIDDEN_SIZE as u32,
                )),
                _ => None,
            };
            let bf16_cases = [
                Some((
                    &scratch.norm_q_bf16,
                    wqrsg,
                    &scratch.moe_gate_up_bf16,
                    QRSG_DIM as u32,
                    HIDDEN_SIZE as u32,
                )),
                Some((
                    &scratch.norm_q_bf16,
                    wkv,
                    &scratch.moe_partial_bf16,
                    KV_PACKED_DIM as u32,
                    HIDDEN_SIZE as u32,
                )),
                Some((&scratch.norm_q_bf16, kv_w, kv_out, kv_n, HIDDEN_SIZE as u32)),
                split_dynamic,
                split_core_kv,
                (!options.use_fast_router_gemm(m as usize)).then_some((
                    &scratch.mlp_in_bf16,
                    &l0.gate_weight,
                    &scratch.router_logits_bf16,
                    NUM_EXPERTS as u32,
                    HIDDEN_SIZE as u32,
                )),
                Some((
                    &scratch.attn_out_bf16,
                    &l0.wo_ud,
                    &scratch.o_proj_bf16,
                    HIDDEN_SIZE as u32,
                    Q_DIM as u32,
                )),
            ];
            for (x, w, y, n, k) in bf16_cases.into_iter().flatten() {
                if options
                    .skinny_gemm_kernel([m as usize, n as usize, k as usize], GemmOutput::Bf16)
                    .is_none()
                    && !blas.has_plan(m, n, k)
                {
                    blas.autotune_shape(stream, &scratch.cublas_workspace, x, w, y, m, n, k)?;
                }
            }
        } else {
            let LayerQrsgWeights::Split {
                wq_du,
                wr_du,
                sink_proj,
                ..
            } = &l0.qrsg
            else {
                unreachable!("unfused layer 0 holds split qrsg");
            };
            let LayerKvWeights::Split { wk_dv, .. } = &l0.kv else {
                unreachable!("unfused layer 0 holds split kv");
            };
            let bf16_cases: [(
                &DeviceBuffer<'ctx, u16>,
                &DeviceBuffer<'ctx, u16>,
                &DeviceBuffer<'ctx, u16>,
                u32,
                u32,
            ); 7] = [
                (
                    &scratch.norm_q_bf16,
                    wq_du,
                    &scratch.q_proj_bf16,
                    Q_DIM as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.norm_q_bf16,
                    wk_dv,
                    &scratch.k_proj_bf16,
                    KV_DIM as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.norm_q_bf16,
                    wr_du,
                    &scratch.r_proj_bf16,
                    R_DIM as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.norm_q_bf16,
                    sink_proj,
                    &scratch.sink_bf16,
                    HEADS as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.norm_q_bf16,
                    k_weight_proj.as_ref().unwrap(),
                    &scratch.k_dyn_bf16,
                    (KV_HEADS * SCONV_K) as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.mlp_in_bf16,
                    &l0.gate_weight,
                    &scratch.router_logits_bf16,
                    NUM_EXPERTS as u32,
                    HIDDEN_SIZE as u32,
                ),
                (
                    &scratch.attn_out_bf16,
                    &l0.wo_ud,
                    &scratch.o_proj_bf16,
                    HIDDEN_SIZE as u32,
                    Q_DIM as u32,
                ),
            ];
            for (x, w, y, n, k) in bf16_cases {
                if n as usize == NUM_EXPERTS && options.use_fast_router_gemm(m as usize) {
                    continue;
                }
                if options
                    .skinny_gemm_kernel([m as usize, n as usize, k as usize], GemmOutput::Bf16)
                    .is_none()
                    && !blas.has_plan(m, n, k)
                {
                    blas.autotune_shape(stream, &scratch.cublas_workspace, x, w, y, m, n, k)?;
                }
            }
        }
        if (m as usize) > MESSAGE_GATE_FUSED_MAX_M {
            if options
                .skinny_gemm_kernel([m as usize, GATE_RANK, 2 * HIDDEN_SIZE], GemmOutput::Bf16)
                .is_none()
                && !blas.has_plan(m, GATE_RANK as u32, (2 * HIDDEN_SIZE) as u32)
            {
                blas.autotune_shape(
                    stream,
                    &scratch.cublas_workspace,
                    &scratch.mg_cat_bf16,
                    &core_ctrl.down,
                    &scratch.mg_gate_bf16,
                    m,
                    GATE_RANK as u32,
                    (2 * HIDDEN_SIZE) as u32,
                )?;
            }
            match &core_ctrl.up {
                MessageGateUpWeights::Split { forget, .. }
                    if options
                        .skinny_gemm_kernel([m as usize, HIDDEN_SIZE, GATE_RANK], GemmOutput::F32)
                        .is_none() =>
                {
                    blas.autotune_shape_f32(
                        stream,
                        &scratch.cublas_workspace,
                        &scratch.mg_gate_bf16,
                        forget,
                        &scratch.mg_forget_f32,
                        m,
                        HIDDEN_SIZE as u32,
                        GATE_RANK as u32,
                    )?;
                }
                MessageGateUpWeights::Fused { forget_gain }
                    if (!options.fast_message_gate || m as usize > MESSAGE_GATE_TC_MAX_M)
                        && options
                            .skinny_gemm_kernel(
                                [m as usize, 2 * HIDDEN_SIZE, GATE_RANK],
                                GemmOutput::F32,
                            )
                            .is_none() =>
                {
                    blas.autotune_shape_f32(
                        stream,
                        &scratch.cublas_workspace,
                        &scratch.mg_gate_bf16,
                        forget_gain,
                        &scratch.logits_f32,
                        m,
                        (2 * HIDDEN_SIZE) as u32,
                        GATE_RANK as u32,
                    )?;
                }
                _ => {}
            }
        }
    }

    for m in startup_autotune_logit_rows(options, max_verify_len, base_ms) {
        blas.autotune_shape_f32(
            stream,
            &scratch.cublas_workspace,
            &scratch.final_normed_bf16,
            &weights.unembed,
            &scratch.logits_f32,
            m,
            VOCAB_SIZE as u32,
            HIDDEN_SIZE as u32,
        )?;
    }
    Ok(())
}
