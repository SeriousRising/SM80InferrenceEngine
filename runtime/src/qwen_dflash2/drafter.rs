//! Pure native Rust + SM80 CUDA `Qwen4-35B-A3B-Dflash2` drafter.
//!
//! Runs 100% on GPU 0 alongside the target `Layer0Executor`:
//! - Consumes target hidden taps `[max_flat_rows, 5, 2048]` directly on GPU 0.
//! - Maintains per-slot sliding-window ring KV caches `[slots, 5, 2048, 2, 128]`.
//! - Uses `SmallGemmCudaBackend` (`bf16_gemm_tc_m8`) for `M <= 8` (`B = 1`) dense
//!   projections when available, falling back to `Blas` (cuBLASLt) for larger `M`
//!   and `lm_head`.
//! - Captures `draft_block` into a per-`(batch, splits)` CUDA Graph cache so both
//!   `B = 1` and batched decode replay in a single graph launch.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::cuda::{
    Blas, CaptureMode, Context, DeviceBuffer, GraphExec, LaunchConfig, PinnedBuffer, Stream,
};
use crate::executor::marlin_dense::{self, MarlinDenseBackend};
use crate::executor::sample::TOP_K_MAX;
use crate::executor::small_gemm_cuda::{
    SmallGemmCudaBackend, TC_M8_MAX_M, TC_M8_SMALL_N_MAX_N_TILES, TC_M8_SMALL_N_PARTIALS_FLOATS,
};
use crate::executor::topk_cuda::{self, TopkCudaBackend};
use crate::executor::{DenseFormat, ExecutorError, SharedLmHead, TensorBuffer};
use crate::host_tensors::HostTensors;

use super::kernels::{
    DFLASH2_MAX_SPLITS, DFlash2KernelPack, GreedyMaskAbi, K_ADD_RMSNORM, K_ATTN_CAUSAL_SWA_MERGE,
    K_ATTN_CAUSAL_SWA_SPLIT, K_EMBED_BLOCK, K_GCONV_FINISH_ADD_GEMMA_RMSNORM,
    K_GCONV_FINISH_ADD_RMSNORM, K_GCONV_PREPARE, K_K_NORM_ROPE_RING_WRITE, K_MTP_FUSION_APPLY,
    K_MTP_FUSION_PREP, K_QK_NORM_ROPE_BLOCK, K_QSA_Q_NORM_ROPE_BLOCK,
    K_QSA_SPARSE_ATTN_MERGE_GATE, K_QSA_SPARSE_ATTN_SPLIT, K_RMSNORM, K_SELECTOR_WALK, K_SILU_MUL,
    UniformsAbi,
};
use super::package::{
    DFLASH2_BLOCK_SIZE, DFLASH2_HEAD_DIM, DFLASH2_HIDDEN_SIZE, DFLASH2_INTERMEDIATE_SIZE,
    DFLASH2_NUM_KV_HEADS, DFLASH2_NUM_LAYERS, DFLASH2_NUM_Q_HEADS,
    DFLASH2_QSA_SIDECAR_HEAD_DIM, DFLASH2_QSA_SIDECAR_Q_DIM, DFLASH2_SELECTOR_RANK,
    DFLASH2_SELECTOR_TOP_K, DFLASH2_SLIDING_WINDOW, DFLASH2_STEPS, DFLASH2_VOCAB_SIZE,
    DFlash2Weights,
};
use crate::executor::qsa::SELECTION_STRIDE as QSA_SELECTION_STRIDE;

/// cuBLASLt workspace size on GPU 0 for DFlash2 GEMMs (32 MiB).
pub const DFLASH2_BLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum `lm_head` + `topk_cuda` rows processed per chunk (<= `MAX_FLAT_ROWS = 80`).
/// `56 = 8 * 7`, so batches up to `B = 8` run in a single chunk while capping logits
/// scratch to `56 * 248320 * 2 B = 26.5 MiB`.
const MAX_TOPK_CHUNK_ROWS: usize = 8 * DFLASH2_STEPS;

fn draft_topk_splits(vocab_size: usize, rows: usize, sm_count: u32) -> u32 {
    if sm_count <= 80 {
        return (vocab_size.div_ceil(4096) as u32).clamp(1, topk_cuda::MAX_SPLITS as u32);
    }
    let max_useful = (vocab_size.div_ceil(2048) as u32).clamp(1, topk_cuda::MAX_SPLITS as u32);
    let target = sm_count
        .saturating_mul(2)
        .div_ceil(rows.clamp(1, MAX_TOPK_CHUNK_ROWS) as u32)
        .clamp(1, max_useful)
        .next_power_of_two();
    topk_cuda::fixed_topk_splits(vocab_size, target)
}

/// Upper bound on `N` for routing `M <= 8` BF16 GEMMs to `SmallGemmCudaBackend`
/// (keeps giant `lm_head` N=248320 on cuBLASLt).
const SMALL_GEMM_MAX_N: u32 = 16_384;

const QKV_DIM: usize = (DFLASH2_NUM_Q_HEADS + 2 * DFLASH2_NUM_KV_HEADS) * DFLASH2_HEAD_DIM;
const KV_DIM: usize = 2 * DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
const CONV_COEF_DIM: usize = 2 * 2 * (DFLASH2_HIDDEN_SIZE / 16);
const TAPS_WIDTH: usize = DFLASH2_NUM_LAYERS * DFLASH2_HIDDEN_SIZE;
const RING_LAYER_ELEMS: usize = DFLASH2_SLIDING_WINDOW * DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
const RING_SLOT_ELEMS: usize = DFLASH2_NUM_LAYERS * RING_LAYER_ELEMS;

/// Complete host-returned output of one `draft_block_with_candidates` call.
#[derive(Clone, Debug)]
pub struct DFlash2DraftOutput {
    /// Drafted token IDs per batch item: `[batch][7]`.
    pub draft_tokens: Vec<[u32; DFLASH2_STEPS]>,
    /// Selector proposal distributions over the top-16 candidates per step: `[batch][7][16]`.
    pub q_rows: Vec<[[f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS]>,
    /// Top-16 candidate vocabulary IDs matching `q_rows`: `[batch][7][16]`.
    pub cand_ids: Vec<[[u32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS]>,
}

enum GreedyMaskStaging<'ctx> {
    U8 {
        dev: DeviceBuffer<'ctx, u8>,
        host: PinnedBuffer<'ctx, u8>,
    },
    U32 {
        dev: DeviceBuffer<'ctx, u32>,
        host: PinnedBuffer<'ctx, u32>,
    },
}

enum UniformsStaging<'ctx> {
    F32 {
        dev: DeviceBuffer<'ctx, f32>,
        host: PinnedBuffer<'ctx, f32>,
    },
    F64 {
        dev: DeviceBuffer<'ctx, f64>,
        host: PinnedBuffer<'ctx, f64>,
    },
}

/// Vocabulary head executed by `Qwen4DFlash2Drafter` inside each draft block.
pub(crate) enum DFlash2LmHead<'ctx> {
    /// Shared BF16 target `lm_head.weight` executed via cuBLASLt.
    Bf16(SharedLmHead<'ctx>),
    /// Marlin-repacked W8A16 or W4A16 `lm_head` (uses `Qwen4DFlash2Drafter::marlin_dense`).
    Marlin {
        weight: DeviceBuffer<'ctx, u8>,
        scales: DeviceBuffer<'ctx, u16>,
        format: DenseFormat,
        vocab_size: usize,
        owned_weight_bytes: usize,
    },
}

struct DFlash2W8a16Matrix<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scales: DeviceBuffer<'ctx, u16>,
}

struct DFlash2W8a16Layer<'ctx> {
    qkv_proj: DFlash2W8a16Matrix<'ctx>,
    o_proj: DFlash2W8a16Matrix<'ctx>,
    gate_up_proj: DFlash2W8a16Matrix<'ctx>,
    down_proj: DFlash2W8a16Matrix<'ctx>,
}

struct DFlash2W8a16QsaSidecarLayer<'ctx> {
    q_proj: DFlash2W8a16Matrix<'ctx>,
    o_proj: DFlash2W8a16Matrix<'ctx>,
}

struct DFlash2W8a16QsaSidecar<'ctx> {
    mtp_eh_proj: DFlash2W8a16Matrix<'ctx>,
    layers: Vec<DFlash2W8a16QsaSidecarLayer<'ctx>>,
}

struct DFlash2W8a16Backbone<'ctx> {
    fc: DFlash2W8a16Matrix<'ctx>,
    layers: Vec<DFlash2W8a16Layer<'ctx>>,
    qsa_sidecar: Option<DFlash2W8a16QsaSidecar<'ctx>>,
    device_bytes: usize,
}

impl<'ctx> DFlash2W8a16Backbone<'ctx> {
    fn quantize_one(
        dense: &MarlinDenseBackend<'ctx>,
        stream: &Stream<'ctx>,
        src: &DeviceBuffer<'ctx, u16>,
        tag: &str,
        n: usize,
        k: usize,
        total_bytes: &mut usize,
    ) -> Result<DFlash2W8a16Matrix<'ctx>, ExecutorError> {
        let mut staging = HashMap::new();
        let q_name = format!("{tag}.q");
        let s_name = format!("{tag}.s");
        dense.quantize_and_repack_bf16_tensor(stream, &mut staging, src, &q_name, &s_name, n, k)?;
        let weight = match staging.remove(&format!("{q_name}{}", marlin_dense::REPACKED_SUFFIX)) {
            Some(TensorBuffer::U8(buf)) => buf,
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "failed to quantize DFlash2 W8A16 weight {tag}"
                )));
            }
        };
        let scales = match staging.remove(&format!("{s_name}{}", marlin_dense::REPACKED_SUFFIX)) {
            Some(TensorBuffer::Bf16(buf)) => buf,
            _ => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "failed to quantize DFlash2 W8A16 scales {tag}"
                )));
            }
        };
        *total_bytes += weight.byte_len() + scales.byte_len();
        Ok(DFlash2W8a16Matrix { weight, scales })
    }

    fn build(
        dense: &MarlinDenseBackend<'ctx>,
        stream: &Stream<'ctx>,
        weights: &DFlash2Weights<'ctx>,
    ) -> Result<Self, ExecutorError> {
        let mut device_bytes = 0usize;
        let h = DFLASH2_HIDDEN_SIZE;
        let inter = DFLASH2_INTERMEDIATE_SIZE;
        let fc = Self::quantize_one(
            dense,
            stream,
            &weights.fc,
            "dflash2.fc",
            h,
            TAPS_WIDTH,
            &mut device_bytes,
        )?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for (l, layer) in weights.layers.iter().enumerate() {
            layers.push(DFlash2W8a16Layer {
                qkv_proj: Self::quantize_one(
                    dense,
                    stream,
                    &layer.qkv_proj,
                    &format!("dflash2.l{l}.qkv"),
                    QKV_DIM,
                    h,
                    &mut device_bytes,
                )?,
                o_proj: Self::quantize_one(
                    dense,
                    stream,
                    &layer.o_proj,
                    &format!("dflash2.l{l}.o"),
                    h,
                    h,
                    &mut device_bytes,
                )?,
                gate_up_proj: Self::quantize_one(
                    dense,
                    stream,
                    &layer.gate_up_proj,
                    &format!("dflash2.l{l}.gate_up"),
                    2 * inter,
                    h,
                    &mut device_bytes,
                )?,
                down_proj: Self::quantize_one(
                    dense,
                    stream,
                    &layer.down_proj,
                    &format!("dflash2.l{l}.down"),
                    h,
                    inter,
                    &mut device_bytes,
                )?,
            });
        }
        let qsa_sidecar = if let Some(sc) = &weights.qsa_sidecar {
            let q_dim = DFLASH2_QSA_SIDECAR_Q_DIM;
            let mtp_eh_proj = Self::quantize_one(
                dense,
                stream,
                &sc.mtp_eh_proj,
                "dflash2.mtp_fusion.eh",
                h,
                2 * h,
                &mut device_bytes,
            )?;
            let mut sc_layers = Vec::with_capacity(sc.layers.len());
            for (l, sl) in sc.layers.iter().enumerate() {
                sc_layers.push(DFlash2W8a16QsaSidecarLayer {
                    q_proj: Self::quantize_one(
                        dense,
                        stream,
                        &sl.q_proj,
                        &format!("dflash2.qsa_sc{l}.q"),
                        2 * q_dim,
                        h,
                        &mut device_bytes,
                    )?,
                    o_proj: Self::quantize_one(
                        dense,
                        stream,
                        &sl.o_proj,
                        &format!("dflash2.qsa_sc{l}.o"),
                        h,
                        q_dim,
                        &mut device_bytes,
                    )?,
                });
            }
            Some(DFlash2W8a16QsaSidecar {
                mtp_eh_proj,
                layers: sc_layers,
            })
        } else {
            None
        };
        stream.synchronize()?;
        Ok(Self {
            fc,
            layers,
            qsa_sidecar,
            device_bytes,
        })
    }
}

struct DFlash2HostEmbed<'ctx> {
    host_tensors: Arc<HostTensors>,
    mask_embed_dev: DeviceBuffer<'ctx, u16>,
    anchor_embed_host: PinnedBuffer<'ctx, u16>,
    anchor_embed_dev: DeviceBuffer<'ctx, u16>,
    device_bytes: usize,
}

impl<'ctx> DFlash2HostEmbed<'ctx> {
    fn new(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        host_tensors: Arc<HostTensors>,
        mask_token_id: u32,
        max_batch: usize,
    ) -> Result<Self, ExecutorError> {
        let (_, embed_bytes) = host_tensors
            .get(crate::executor::EMBEDDING)
            .ok_or_else(|| ExecutorError::MissingTensor(crate::executor::EMBEDDING.to_owned()))?;
        let row_bytes = DFLASH2_HIDDEN_SIZE * 2;
        let mask_start = (mask_token_id as usize)
            .checked_mul(row_bytes)
            .ok_or_else(|| ExecutorError::InvalidPackage("mask_token_id offset overflow".into()))?;
        let mask_slice = embed_bytes
            .get(mask_start..mask_start + row_bytes)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(format!(
                    "mask_token_id {mask_token_id} out of range for host embed_tokens"
                ))
            })?;
        let mut mask_host = ctx.allocate_pinned::<u16>(DFLASH2_HIDDEN_SIZE)?;
        mask_host.as_mut_bytes()?[..row_bytes].copy_from_slice(mask_slice);
        let mask_embed_dev = ctx.allocate::<u16>(DFLASH2_HIDDEN_SIZE)?;
        stream.copy_from_host(&mask_host, &mask_embed_dev)?;
        let anchor_embed_host = ctx.allocate_pinned::<u16>(max_batch * DFLASH2_HIDDEN_SIZE)?;
        let anchor_embed_dev = ctx.allocate::<u16>(max_batch * DFLASH2_HIDDEN_SIZE)?;
        let device_bytes = mask_embed_dev.byte_len() + anchor_embed_dev.byte_len();
        Ok(Self {
            host_tensors,
            mask_embed_dev,
            anchor_embed_host,
            anchor_embed_dev,
            device_bytes,
        })
    }

    fn stage_anchors(
        &mut self,
        stream: &Stream<'ctx>,
        anchors: &[u32],
    ) -> Result<(), ExecutorError> {
        let (_, embed_bytes) = self
            .host_tensors
            .get(crate::executor::EMBEDDING)
            .ok_or_else(|| ExecutorError::MissingTensor(crate::executor::EMBEDDING.to_owned()))?;
        let row_bytes = DFLASH2_HIDDEN_SIZE * 2;
        let dst_bytes = self.anchor_embed_host.as_mut_bytes()?;
        for (b, &tok) in anchors.iter().enumerate() {
            let start = (tok as usize) * row_bytes;
            let src = embed_bytes
                .get(start..start + row_bytes)
                .ok_or_else(|| {
                    ExecutorError::InvalidBatch(format!(
                        "DFlash2 host embed anchor {tok} out of bounds"
                    ))
                })?;
            dst_bytes[b * row_bytes..(b + 1) * row_bytes].copy_from_slice(src);
        }
        stream.copy_from_host_prefix_async(
            &self.anchor_embed_host,
            &self.anchor_embed_dev,
            anchors.len() * DFLASH2_HIDDEN_SIZE,
        )?;
        Ok(())
    }
}

impl<'ctx> DFlash2LmHead<'ctx> {
    fn vocab_size(&self) -> Result<usize, ExecutorError> {
        match self {
            Self::Bf16(head) => {
                let buf = head.buffer();
                if !buf.len().is_multiple_of(DFLASH2_HIDDEN_SIZE) {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "shared lm_head length {} is not divisible by hidden_size {DFLASH2_HIDDEN_SIZE}",
                        buf.len()
                    )));
                }
                let vocab_size = buf.len() / DFLASH2_HIDDEN_SIZE;
                if vocab_size == 0 || vocab_size > DFLASH2_VOCAB_SIZE {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "invalid shared lm_head vocab_size {vocab_size}"
                    )));
                }
                Ok(vocab_size)
            }
            Self::Marlin { vocab_size, .. } => {
                let v = *vocab_size;
                if v == 0 || v > DFLASH2_VOCAB_SIZE || v != marlin_dense::padded_n(v) {
                    return Err(ExecutorError::InvalidPackage(format!(
                        "invalid Marlin DFlash2 lm_head vocab_size {v} (must be nonzero multiple of 128 <= {DFLASH2_VOCAB_SIZE})"
                    )));
                }
                Ok(v)
            }
        }
    }

    fn extra_device_bytes(&self) -> usize {
        match self {
            Self::Bf16(_) => 0,
            Self::Marlin {
                owned_weight_bytes, ..
            } => *owned_weight_bytes,
        }
    }
}

struct DFlash2PrepackedLayerWeights<'ctx> {
    qkv_proj: DeviceBuffer<'ctx, u16>,
    o_proj: DeviceBuffer<'ctx, u16>,
    gate_up_proj: DeviceBuffer<'ctx, u16>,
    down_proj: DeviceBuffer<'ctx, u16>,
}

struct DFlash2PrepackedWeights<'ctx> {
    fc: DeviceBuffer<'ctx, u16>,
    layers: Vec<DFlash2PrepackedLayerWeights<'ctx>>,
    device_bytes: usize,
}

impl<'ctx> DFlash2PrepackedWeights<'ctx> {
    fn build(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        sg: &SmallGemmCudaBackend<'ctx>,
        weights: &DFlash2Weights<'ctx>,
    ) -> Result<Self, ExecutorError> {
        let mut device_bytes = 0usize;
        let mut repack = |src: &DeviceBuffer<'ctx, u16>,
                          n: u32,
                          k: u32|
         -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
            let dst = ctx.allocate::<u16>(src.len())?;
            sg.launch_repack_b(stream, src, &dst, n, k)?;
            device_bytes += dst.byte_len();
            Ok(dst)
        };
        let h = DFLASH2_HIDDEN_SIZE as u32;
        let inter = DFLASH2_INTERMEDIATE_SIZE as u32;
        let fc = repack(&weights.fc, h, TAPS_WIDTH as u32)?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(DFlash2PrepackedLayerWeights {
                qkv_proj: repack(&layer.qkv_proj, QKV_DIM as u32, h)?,
                o_proj: repack(&layer.o_proj, h, h)?,
                gate_up_proj: repack(&layer.gate_up_proj, 2 * inter, h)?,
                down_proj: repack(&layer.down_proj, h, inter)?,
            });
        }
        stream.synchronize()?;
        Ok(Self {
            fc,
            layers,
            device_bytes,
        })
    }
}

/// Runtime state & scratch for the optional DFly2 QSA-Sparse + MTPFusion sidecar.
struct DFlash2QsaSidecarRuntime<'ctx> {
    /// Zero-copy shared handles to target QSA `[slots * max_context, 2, 256]` BF16 K/V caches
    /// for target layers `[19, 23, 27, 31, 35]`.
    target_kv: [(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>); DFLASH2_NUM_LAYERS],
    target_max_context: u32,
    min_ctx: u32,
    /// Per-slot retained top-2052 QSA selection indices: `[slots, 5, 2052]` i32.
    slot_sel: DeviceBuffer<'ctx, i32>,
    /// Per-slot retained target final hidden state (`head_sample`): `[slots, 2048]` BF16.
    slot_hidden: DeviceBuffer<'ctx, u16>,
    /// Scratch `[max_batch, 4096]` BF16 for `concat(RMSNorm(e), RMSNorm(h))`.
    mtp_prep_buf: DeviceBuffer<'ctx, u16>,
    /// Scratch `[max_batch, 2048]` BF16 for `eh_proj @ mtp_prep_buf^T`.
    mtp_fused_buf: DeviceBuffer<'ctx, u16>,
    /// Scratch `[max_blk_rows, 8192]` BF16 for `q_proj` (`16 * 2 * 256`).
    qg_buf: DeviceBuffer<'ctx, u16>,
    /// Scratch `[max_blk_rows, 4096]` BF16 for gated sparse attention output (`16 * 256`).
    attn_out_buf: DeviceBuffer<'ctx, u16>,
    /// Scratch `[max_blk_rows, 16, MAX_SPLITS, 256]` FP32 for split-K sparse attention.
    partial_out_buf: DeviceBuffer<'ctx, f32>,
    device_bytes: usize,
}

impl<'ctx> DFlash2QsaSidecarRuntime<'ctx> {
    fn new(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        target_kv: [(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>); DFLASH2_NUM_LAYERS],
        target_max_context: usize,
        min_ctx: usize,
        slots: usize,
        max_batch: usize,
    ) -> Result<Self, ExecutorError> {
        let max_blk_rows = max_batch * DFLASH2_BLOCK_SIZE;
        let slot_sel = ctx.allocate::<i32>(slots * DFLASH2_NUM_LAYERS * QSA_SELECTION_STRIDE)?;
        let slot_hidden = ctx.allocate::<u16>(slots * DFLASH2_HIDDEN_SIZE)?;
        stream.memset_zero(&slot_sel)?;
        stream.memset_zero(&slot_hidden)?;
        stream.synchronize()?;
        let mtp_prep_buf = ctx.allocate::<u16>(max_batch * (2 * DFLASH2_HIDDEN_SIZE))?;
        let mtp_fused_buf = ctx.allocate::<u16>(max_batch * DFLASH2_HIDDEN_SIZE)?;
        let qg_buf = ctx.allocate::<u16>(max_blk_rows * (2 * DFLASH2_QSA_SIDECAR_Q_DIM))?;
        let attn_out_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_QSA_SIDECAR_Q_DIM)?;
        let partial_out_buf = ctx.allocate::<f32>(
            max_blk_rows
                * DFLASH2_NUM_Q_HEADS
                * (DFLASH2_MAX_SPLITS as usize)
                * DFLASH2_QSA_SIDECAR_HEAD_DIM,
        )?;
        let device_bytes = slot_sel.byte_len()
            + slot_hidden.byte_len()
            + mtp_prep_buf.byte_len()
            + mtp_fused_buf.byte_len()
            + qg_buf.byte_len()
            + attn_out_buf.byte_len()
            + partial_out_buf.byte_len();
        Ok(Self {
            target_kv,
            target_max_context: target_max_context as u32,
            min_ctx: min_ctx.min(u32::MAX as usize) as u32,
            slot_sel,
            slot_hidden,
            mtp_prep_buf,
            mtp_fused_buf,
            qg_buf,
            attn_out_buf,
            partial_out_buf,
            device_bytes,
        })
    }
}

/// Pure native Rust + SM80 CUDA `Qwen4-35B-A3B-Dflash2` drafter residing on GPU 0.
pub struct Qwen4DFlash2Drafter<'ctx> {
    // Field declaration order enforces CUDA drop safety:
    // stream -> graph execs -> blas/workspaces -> kernels/weights/buffers.
    stream: Stream<'ctx>,
    draft_graphs: HashMap<(usize, u32, bool), GraphExec<'ctx>>,
    draft_eager_only: HashSet<(usize, u32, bool)>,
    project_graphs: HashMap<usize, GraphExec<'ctx>>,
    project_eager_only: HashSet<usize>,
    project_taps_addr: Option<u64>,
    blas: Blas<'ctx>,
    blas_workspace: DeviceBuffer<'ctx, u8>,
    small_gemm: Option<SmallGemmCudaBackend<'ctx>>,
    small_n_partials: Option<DeviceBuffer<'ctx, f32>>,
    small_n_locks: Option<DeviceBuffer<'ctx, u32>>,
    prepacked: Option<DFlash2PrepackedWeights<'ctx>>,
    marlin_dense: Option<MarlinDenseBackend<'ctx>>,
    w8a16_backbone: Option<DFlash2W8a16Backbone<'ctx>>,
    host_embed: Option<DFlash2HostEmbed<'ctx>>,
    qsa_sidecar: Option<DFlash2QsaSidecarRuntime<'ctx>>,
    topk: TopkCudaBackend<'ctx>,
    kernels: DFlash2KernelPack<'ctx>,
    weights: DFlash2Weights<'ctx>,
    lm_head: DFlash2LmHead<'ctx>,

    // Per-slot sliding-window ring KV cache: [slots, 5, 2048, 2, 128] BF16.
    k_ring: DeviceBuffer<'ctx, u16>,
    v_ring: DeviceBuffer<'ctx, u16>,
    slot_ctx_lens: Vec<usize>,
    slots: usize,
    max_batch: usize,
    max_project_rows: usize,
    vocab_size: usize,
    cuda_graph: bool,

    // Context-projection scratch buffers (sized to `max_project_rows`).
    proj_features_scratch: DeviceBuffer<'ctx, u16>,
    proj_hidden: DeviceBuffer<'ctx, u16>,
    proj_normed: DeviceBuffer<'ctx, u16>,
    proj_kv: DeviceBuffer<'ctx, u16>,
    proj_slots_dev: DeviceBuffer<'ctx, u32>,
    proj_positions_dev: DeviceBuffer<'ctx, u32>,
    proj_slots_host: PinnedBuffer<'ctx, u32>,
    proj_positions_host: PinnedBuffer<'ctx, u32>,

    // Fixed-address draft-block scratch buffers (graph-capturable).
    res_buf: DeviceBuffer<'ctx, u16>,
    x_buf: DeviceBuffer<'ctx, u16>,
    x_conv_buf: DeviceBuffer<'ctx, u16>,
    conv_coef_buf: DeviceBuffer<'ctx, u16>,
    qkv_buf: DeviceBuffer<'ctx, u16>,
    partial_out_buf: DeviceBuffer<'ctx, f32>,
    partial_lse_buf: DeviceBuffer<'ctx, f32>,
    attn_out_buf: DeviceBuffer<'ctx, u16>,
    proj_out_buf: DeviceBuffer<'ctx, u16>,
    gate_up_buf: DeviceBuffer<'ctx, u16>,
    mlp_act_buf: DeviceBuffer<'ctx, u16>,
    hid_steps_buf: DeviceBuffer<'ctx, u16>,
    hp_buf: DeviceBuffer<'ctx, u16>,
    logits_buf: DeviceBuffer<'ctx, u16>,
    raw_topk_vals: DeviceBuffer<'ctx, f32>,
    raw_topk_ids: DeviceBuffer<'ctx, i32>,
    raw_topk_argmax: DeviceBuffer<'ctx, i32>,
    cand_ids_dev: DeviceBuffer<'ctx, i32>,
    unary_vals_dev: DeviceBuffer<'ctx, f32>,

    // Fixed-address per-round draft-block metadata & outputs (graph inputs/outputs).
    slots_dev: DeviceBuffer<'ctx, u32>,
    anchors_dev: DeviceBuffer<'ctx, u32>,
    anchor_positions_dev: DeviceBuffer<'ctx, u32>,
    ctx_lens_dev: DeviceBuffer<'ctx, u32>,
    block_positions_dev: DeviceBuffer<'ctx, u32>,
    temperatures_dev: DeviceBuffer<'ctx, f32>,
    greedy_mask_staging: GreedyMaskStaging<'ctx>,
    uniforms_staging: UniformsStaging<'ctx>,
    draft_tokens_out_dev: DeviceBuffer<'ctx, u32>,
    q_rows_out_dev: DeviceBuffer<'ctx, f32>,

    // Pinned host staging for graph inputs & <1 KiB D2H outputs.
    slots_host: PinnedBuffer<'ctx, u32>,
    anchors_host: PinnedBuffer<'ctx, u32>,
    anchor_positions_host: PinnedBuffer<'ctx, u32>,
    ctx_lens_host: PinnedBuffer<'ctx, u32>,
    block_positions_host: PinnedBuffer<'ctx, u32>,
    temperatures_host: PinnedBuffer<'ctx, f32>,
    draft_tokens_host: PinnedBuffer<'ctx, u32>,
    q_rows_host: PinnedBuffer<'ctx, f32>,
    cand_ids_host: PinnedBuffer<'ctx, i32>,

    // Counters for diagnostics and tests.
    graph_replays: u64,
    eager_drafts: u64,
    small_gemm_launches: Cell<u64>,
    blas_gemm_launches: Cell<u64>,
    device_bytes: usize,
    sm_count: u32,
}

impl<'ctx> Qwen4DFlash2Drafter<'ctx> {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &'ctx Context,
        stream: Stream<'ctx>,
        blas: Blas<'ctx>,
        kernels: DFlash2KernelPack<'ctx>,
        weights: DFlash2Weights<'ctx>,
        lm_head: SharedLmHead<'ctx>,
        topk: TopkCudaBackend<'ctx>,
        small_gemm: Option<SmallGemmCudaBackend<'ctx>>,
        slots: usize,
        max_batch: usize,
        max_project_rows: usize,
        cuda_graph: bool,
    ) -> Result<Self, ExecutorError> {
        Self::new_with_options(
            ctx,
            stream,
            blas,
            kernels,
            weights,
            DFlash2LmHead::Bf16(lm_head),
            None,
            topk,
            small_gemm,
            None,
            slots,
            max_batch,
            max_project_rows,
            cuda_graph,
            false,
            false,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_options(
        ctx: &'ctx Context,
        stream: Stream<'ctx>,
        blas: Blas<'ctx>,
        kernels: DFlash2KernelPack<'ctx>,
        weights: DFlash2Weights<'ctx>,
        lm_head: DFlash2LmHead<'ctx>,
        marlin_dense: Option<MarlinDenseBackend<'ctx>>,
        topk: TopkCudaBackend<'ctx>,
        small_gemm: Option<SmallGemmCudaBackend<'ctx>>,
        host_embed_tensors: Option<Arc<HostTensors>>,
        slots: usize,
        max_batch: usize,
        max_project_rows: usize,
        cuda_graph: bool,
        prepack_b: bool,
        w8a16_backbone_enabled: bool,
    ) -> Result<Self, ExecutorError> {
        Self::new_with_qsa_sidecar(
            ctx,
            stream,
            blas,
            kernels,
            weights,
            lm_head,
            marlin_dense,
            topk,
            small_gemm,
            host_embed_tensors,
            None,
            super::package::DFLASH2_QSA_DEFAULT_MIN_CTX,
            slots,
            max_batch,
            max_project_rows,
            cuda_graph,
            prepack_b,
            w8a16_backbone_enabled,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn new_with_qsa_sidecar(
        ctx: &'ctx Context,
        stream: Stream<'ctx>,
        blas: Blas<'ctx>,
        kernels: DFlash2KernelPack<'ctx>,
        mut weights: DFlash2Weights<'ctx>,
        lm_head: DFlash2LmHead<'ctx>,
        marlin_dense: Option<MarlinDenseBackend<'ctx>>,
        topk: TopkCudaBackend<'ctx>,
        small_gemm: Option<SmallGemmCudaBackend<'ctx>>,
        host_embed_tensors: Option<Arc<HostTensors>>,
        qsa_target_kv: Option<(
            [(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>); DFLASH2_NUM_LAYERS],
            usize,
        )>,
        qsa_min_ctx: usize,
        slots: usize,
        max_batch: usize,
        max_project_rows: usize,
        cuda_graph: bool,
        prepack_b: bool,
        w8a16_backbone_enabled: bool,
    ) -> Result<Self, ExecutorError> {
        if slots == 0 {
            return Err(ExecutorError::InvalidPackage(
                "DFlash2 drafter requires slots >= 1".to_owned(),
            ));
        }
        let max_batch = max_batch.clamp(1, slots);
        let max_project_rows = max_project_rows.max(DFLASH2_BLOCK_SIZE);
        let vocab_size = lm_head.vocab_size()?;
        if matches!(lm_head, DFlash2LmHead::Marlin { .. }) && marlin_dense.is_none() {
            return Err(ExecutorError::InvalidPackage(
                "DFlash2 Marlin lm_head requires a MarlinDenseBackend".to_owned(),
            ));
        }
        if w8a16_backbone_enabled && marlin_dense.is_none() {
            return Err(ExecutorError::InvalidPackage(
                "--dflash2-w8a16 requires a MarlinDenseBackend".to_owned(),
            ));
        }

        let w8a16_backbone = if w8a16_backbone_enabled {
            let dense = marlin_dense.as_ref().expect("validated above");
            let built = DFlash2W8a16Backbone::build(dense, &stream, &weights)?;
            let _ = weights.drop_quantized_bf16(ctx, &stream)?;
            Some(built)
        } else {
            None
        };

        let host_embed = match host_embed_tensors {
            Some(ht) => Some(DFlash2HostEmbed::new(
                ctx,
                &stream,
                ht,
                weights.config.mask_token_id,
                max_batch,
            )?),
            None => {
                if weights.embed_tokens.is_none() {
                    return Err(ExecutorError::InvalidPackage(
                        "DFlash2 requires GPU embed_tokens or host_embed_tensors".to_owned(),
                    ));
                }
                None
            }
        };

        let qsa_sidecar = if weights.qsa_sidecar.is_some() {
            if !kernels.has_qsa_sidecar_kernels() {
                return Err(ExecutorError::Manifest(
                    "DFlash2 QSA-Sparse checkpoint requires qwen4_dflash2.cubin built with all 19 kernels (rebuild with tools/qwen4_dflash2_cuda.py --execute)".to_owned(),
                ));
            }
            let (target_kv, target_max_context) = qsa_target_kv.ok_or_else(|| {
                ExecutorError::InvalidPackage(
                    "DFlash2 QSA-Sparse checkpoint requires target QSA K/V cache buffers".to_owned(),
                )
            })?;
            Some(DFlash2QsaSidecarRuntime::new(
                ctx,
                &stream,
                target_kv,
                target_max_context,
                qsa_min_ctx,
                slots,
                max_batch,
            )?)
        } else {
            None
        };

        let mut device_bytes = weights.device_bytes
            + lm_head.extra_device_bytes()
            + w8a16_backbone.as_ref().map_or(0, |b| b.device_bytes)
            + host_embed.as_ref().map_or(0, |e| e.device_bytes)
            + qsa_sidecar.as_ref().map_or(0, |s| s.device_bytes);
        let blas_workspace = ctx.allocate::<u8>(DFLASH2_BLAS_WORKSPACE_BYTES)?;
        device_bytes += blas_workspace.byte_len();

        let (small_n_partials, small_n_locks) = if small_gemm
            .as_ref()
            .is_some_and(SmallGemmCudaBackend::has_small_n_sk)
        {
            let partials = ctx.allocate::<f32>(TC_M8_SMALL_N_PARTIALS_FLOATS)?;
            let locks = ctx.allocate::<u32>(TC_M8_SMALL_N_MAX_N_TILES)?;
            let mut zero_locks = ctx.allocate_pinned::<u32>(TC_M8_SMALL_N_MAX_N_TILES)?;
            zero_locks.as_mut_slice()?.fill(0);
            stream.copy_from_host(&zero_locks, &locks)?;
            device_bytes += partials.byte_len() + locks.byte_len();
            (Some(partials), Some(locks))
        } else {
            (None, None)
        };

        let prepacked = if prepack_b
            && w8a16_backbone.is_none()
            && let Some(sg) = small_gemm.as_ref()
            && sg.has_prepack_b()
        {
            let p = DFlash2PrepackedWeights::build(ctx, &stream, sg, &weights)?;
            device_bytes += p.device_bytes;
            Some(p)
        } else {
            None
        };

        let ring_total_elems = slots.checked_mul(RING_SLOT_ELEMS).ok_or_else(|| {
            ExecutorError::InvalidPackage("DFlash2 ring KV cache size overflow".to_owned())
        })?;
        let k_ring = ctx.allocate::<u16>(ring_total_elems)?;
        let v_ring = ctx.allocate::<u16>(ring_total_elems)?;
        device_bytes += k_ring.byte_len() + v_ring.byte_len();

        // Projection scratch buffers.
        let proj_features_scratch = ctx.allocate::<u16>(max_project_rows * TAPS_WIDTH)?;
        let proj_hidden = ctx.allocate::<u16>(max_project_rows * DFLASH2_HIDDEN_SIZE)?;
        let proj_normed = ctx.allocate::<u16>(max_project_rows * DFLASH2_HIDDEN_SIZE)?;
        let proj_kv = ctx.allocate::<u16>(max_project_rows * KV_DIM)?;
        let proj_slots_dev = ctx.allocate::<u32>(max_project_rows)?;
        let proj_positions_dev = ctx.allocate::<u32>(max_project_rows)?;
        let proj_slots_host = ctx.allocate_pinned::<u32>(max_project_rows)?;
        let proj_positions_host = ctx.allocate_pinned::<u32>(max_project_rows)?;
        device_bytes += proj_features_scratch.byte_len()
            + proj_hidden.byte_len()
            + proj_normed.byte_len()
            + proj_kv.byte_len()
            + proj_slots_dev.byte_len()
            + proj_positions_dev.byte_len();

        // Draft-block scratch buffers.
        let max_blk_rows = max_batch * DFLASH2_BLOCK_SIZE;
        let max_step_rows = max_batch * DFLASH2_STEPS;
        let topk_chunk_rows = max_step_rows.min(MAX_TOPK_CHUNK_ROWS);

        let res_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_HIDDEN_SIZE)?;
        let x_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_HIDDEN_SIZE)?;
        let x_conv_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_HIDDEN_SIZE)?;
        let conv_coef_buf = ctx.allocate::<u16>(max_blk_rows * CONV_COEF_DIM)?;
        let qkv_buf = ctx.allocate::<u16>(max_blk_rows * QKV_DIM)?;
        let partial_elems = max_blk_rows
            * DFLASH2_NUM_Q_HEADS
            * (DFLASH2_MAX_SPLITS as usize)
            * DFLASH2_HEAD_DIM;
        let partial_lse_elems = max_blk_rows * DFLASH2_NUM_Q_HEADS * (DFLASH2_MAX_SPLITS as usize);
        let partial_out_buf = ctx.allocate::<f32>(partial_elems)?;
        let partial_lse_buf = ctx.allocate::<f32>(partial_lse_elems)?;
        let attn_out_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_HIDDEN_SIZE)?;
        let proj_out_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_HIDDEN_SIZE)?;
        let gate_up_buf = ctx.allocate::<u16>(max_blk_rows * (2 * DFLASH2_INTERMEDIATE_SIZE))?;
        let mlp_act_buf = ctx.allocate::<u16>(max_blk_rows * DFLASH2_INTERMEDIATE_SIZE)?;
        let hid_steps_buf = ctx.allocate::<u16>(max_step_rows * DFLASH2_HIDDEN_SIZE)?;
        let hp_buf = ctx.allocate::<u16>(max_step_rows * DFLASH2_SELECTOR_RANK)?;
        let logits_buf = ctx.allocate::<u16>(topk_chunk_rows * vocab_size)?;
        let raw_topk_vals = ctx.allocate::<f32>(topk_chunk_rows * TOP_K_MAX)?;
        let raw_topk_ids = ctx.allocate::<i32>(topk_chunk_rows * TOP_K_MAX)?;
        let raw_topk_argmax = ctx.allocate::<i32>(topk_chunk_rows)?;
        let cand_ids_dev = ctx.allocate::<i32>(max_step_rows * DFLASH2_SELECTOR_TOP_K)?;
        let unary_vals_dev = ctx.allocate::<f32>(max_step_rows * DFLASH2_SELECTOR_TOP_K)?;

        device_bytes += res_buf.byte_len()
            + x_buf.byte_len()
            + x_conv_buf.byte_len()
            + conv_coef_buf.byte_len()
            + qkv_buf.byte_len()
            + partial_out_buf.byte_len()
            + partial_lse_buf.byte_len()
            + attn_out_buf.byte_len()
            + proj_out_buf.byte_len()
            + gate_up_buf.byte_len()
            + mlp_act_buf.byte_len()
            + hid_steps_buf.byte_len()
            + hp_buf.byte_len()
            + logits_buf.byte_len()
            + raw_topk_vals.byte_len()
            + raw_topk_ids.byte_len()
            + raw_topk_argmax.byte_len()
            + cand_ids_dev.byte_len()
            + unary_vals_dev.byte_len();

        let slots_dev = ctx.allocate::<u32>(max_batch)?;
        let anchors_dev = ctx.allocate::<u32>(max_batch)?;
        let anchor_positions_dev = ctx.allocate::<u32>(max_batch)?;
        let ctx_lens_dev = ctx.allocate::<u32>(max_batch)?;
        let block_positions_dev = ctx.allocate::<u32>(max_blk_rows)?;
        let temperatures_dev = ctx.allocate::<f32>(max_batch)?;
        let greedy_mask_staging = match kernels.greedy_mask_abi() {
            GreedyMaskAbi::U8 => GreedyMaskStaging::U8 {
                dev: ctx.allocate::<u8>(max_batch)?,
                host: ctx.allocate_pinned::<u8>(max_batch)?,
            },
            GreedyMaskAbi::U32 => GreedyMaskStaging::U32 {
                dev: ctx.allocate::<u32>(max_batch)?,
                host: ctx.allocate_pinned::<u32>(max_batch)?,
            },
        };
        let uniforms_staging = match kernels.uniforms_abi() {
            UniformsAbi::F32 => UniformsStaging::F32 {
                dev: ctx.allocate::<f32>(max_step_rows)?,
                host: ctx.allocate_pinned::<f32>(max_step_rows)?,
            },
            UniformsAbi::F64 => UniformsStaging::F64 {
                dev: ctx.allocate::<f64>(max_step_rows)?,
                host: ctx.allocate_pinned::<f64>(max_step_rows)?,
            },
        };
        let draft_tokens_out_dev = ctx.allocate::<u32>(max_step_rows)?;
        let q_rows_out_dev = ctx.allocate::<f32>(max_step_rows * DFLASH2_SELECTOR_TOP_K)?;

        device_bytes += slots_dev.byte_len()
            + anchors_dev.byte_len()
            + anchor_positions_dev.byte_len()
            + ctx_lens_dev.byte_len()
            + block_positions_dev.byte_len()
            + temperatures_dev.byte_len()
            + draft_tokens_out_dev.byte_len()
            + q_rows_out_dev.byte_len();

        let slots_host = ctx.allocate_pinned::<u32>(max_batch)?;
        let anchors_host = ctx.allocate_pinned::<u32>(max_batch)?;
        let anchor_positions_host = ctx.allocate_pinned::<u32>(max_batch)?;
        let ctx_lens_host = ctx.allocate_pinned::<u32>(max_batch)?;
        let block_positions_host = ctx.allocate_pinned::<u32>(max_blk_rows)?;
        let temperatures_host = ctx.allocate_pinned::<f32>(max_batch)?;
        let draft_tokens_host = ctx.allocate_pinned::<u32>(max_step_rows)?;
        let q_rows_host = ctx.allocate_pinned::<f32>(max_step_rows * DFLASH2_SELECTOR_TOP_K)?;
        let cand_ids_host = ctx.allocate_pinned::<i32>(max_step_rows * DFLASH2_SELECTOR_TOP_K)?;

        Ok(Self {
            stream,
            draft_graphs: HashMap::new(),
            draft_eager_only: HashSet::new(),
            project_graphs: HashMap::new(),
            project_eager_only: HashSet::new(),
            project_taps_addr: None,
            blas,
            blas_workspace,
            small_gemm,
            small_n_partials,
            small_n_locks,
            prepacked,
            marlin_dense,
            w8a16_backbone,
            host_embed,
            qsa_sidecar,
            topk,
            kernels,
            weights,
            lm_head,
            k_ring,
            v_ring,
            slot_ctx_lens: vec![0; slots],
            slots,
            max_batch,
            max_project_rows,
            vocab_size,
            cuda_graph,
            proj_features_scratch,
            proj_hidden,
            proj_normed,
            proj_kv,
            proj_slots_dev,
            proj_positions_dev,
            proj_slots_host,
            proj_positions_host,
            res_buf,
            x_buf,
            x_conv_buf,
            conv_coef_buf,
            qkv_buf,
            partial_out_buf,
            partial_lse_buf,
            attn_out_buf,
            proj_out_buf,
            gate_up_buf,
            mlp_act_buf,
            hid_steps_buf,
            hp_buf,
            logits_buf,
            raw_topk_vals,
            raw_topk_ids,
            raw_topk_argmax,
            cand_ids_dev,
            unary_vals_dev,
            slots_dev,
            anchors_dev,
            anchor_positions_dev,
            ctx_lens_dev,
            block_positions_dev,
            temperatures_dev,
            greedy_mask_staging,
            uniforms_staging,
            draft_tokens_out_dev,
            q_rows_out_dev,
            slots_host,
            anchors_host,
            anchor_positions_host,
            ctx_lens_host,
            block_positions_host,
            temperatures_host,
            draft_tokens_host,
            q_rows_host,
            cand_ids_host,
            graph_replays: 0,
            eager_drafts: 0,
            small_gemm_launches: Cell::new(0),
            blas_gemm_launches: Cell::new(0),
            device_bytes,
            sm_count: ctx.sm_count(),
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slots
    }

    pub fn slot_ctx_len(&self, slot: usize) -> Result<usize, ExecutorError> {
        self.slot_ctx_lens
            .get(slot)
            .copied()
            .ok_or_else(|| ExecutorError::InvalidBatch(format!("DFlash2 slot {slot} out of range")))
    }

    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    pub fn graph_bucket_count(&self) -> usize {
        self.draft_graphs.len()
    }

    /// Synchronizes the drafter's CUDA stream (used on error recovery after async projection).
    pub fn sync_stream(&self) -> Result<(), ExecutorError> {
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn graph_replays(&self) -> u64 {
        self.graph_replays
    }

    pub fn eager_drafts(&self) -> u64 {
        self.eager_drafts
    }

    pub fn small_gemm_launches(&self) -> u64 {
        self.small_gemm_launches.get()
    }

    pub fn blas_gemm_launches(&self) -> u64 {
        self.blas_gemm_launches.get()
    }

    pub fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph
    }

    pub fn mask_token_id(&self) -> u32 {
        self.weights.config.mask_token_id
    }

    pub fn has_qsa_sidecar(&self) -> bool {
        self.qsa_sidecar.is_some()
    }

    pub fn qsa_sidecar_min_ctx(&self) -> Option<usize> {
        self.qsa_sidecar.as_ref().map(|s| s.min_ctx as usize)
    }

    /// Updates each slot's retained target QSA selection (`[5, 2052]` i32) and final hidden
    /// state (`[2048]` BF16) on the drafter stream directly from the target executor's GPU-0
    /// capture buffers (zero host sync, zero PCIe).
    pub fn update_qsa_slot_state_async(
        &mut self,
        sel_buf: &DeviceBuffer<'ctx, i32>,
        final_hidden_buf: &DeviceBuffer<'ctx, u16>,
        sel_row_cap: usize,
        slots: &[u32],
        src_rows: &[usize],
    ) -> Result<(), ExecutorError> {
        let Some(sc) = &self.qsa_sidecar else {
            return Ok(());
        };
        if slots.len() != src_rows.len() {
            return Err(ExecutorError::InvalidBatch(format!(
                "update_qsa_slot_state_async slots len {} != src_rows len {}",
                slots.len(),
                src_rows.len()
            )));
        }
        for (&slot, &src_row) in slots.iter().zip(src_rows.iter()) {
            let s = slot as usize;
            if s >= self.slots {
                return Err(ExecutorError::InvalidBatch(format!(
                    "update_qsa_slot_state_async slot {s} out of range 0..{}",
                    self.slots
                )));
            }
            if src_row >= sel_row_cap {
                return Err(ExecutorError::InvalidBatch(format!(
                    "update_qsa_slot_state_async src_row {src_row} >= cap {sel_row_cap}"
                )));
            }
            if self.slot_ctx_lens[s].saturating_add(16) < sc.min_ctx as usize {
                continue;
            }
            for tap_idx in 0..DFLASH2_NUM_LAYERS {
                let src_off = (tap_idx * sel_row_cap + src_row) * QSA_SELECTION_STRIDE;
                let dst_off = (s * DFLASH2_NUM_LAYERS + tap_idx) * QSA_SELECTION_STRIDE;
                self.stream.copy_device_range(
                    sel_buf,
                    src_off,
                    &sc.slot_sel,
                    dst_off,
                    QSA_SELECTION_STRIDE,
                )?;
            }
            self.stream.copy_device_range(
                final_hidden_buf,
                src_row * DFLASH2_HIDDEN_SIZE,
                &sc.slot_hidden,
                s * DFLASH2_HIDDEN_SIZE,
                DFLASH2_HIDDEN_SIZE,
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn draft_output_addresses(&self) -> (u64, u64, u64) {
        (
            self.draft_tokens_out_dev.address(),
            self.q_rows_out_dev.address(),
            self.cand_ids_dev.address(),
        )
    }

    /// Selects the split-K count in `1..=16` for `dflash2_attn_causal_swa_split_cuda`.
    pub fn select_attn_splits(batch: usize, max_ctx_len: usize) -> u32 {
        Self::select_attn_splits_for_sms(batch, max_ctx_len, 74)
    }

    /// Dynamic SM-aware split-K selector for `dflash2_attn_causal_swa_split_cuda`
    /// (`grid = [batch * 2 * splits, 8, 1]` = `batch * 16 * splits` CTAs).
    /// Preserves exact 74-SM splits on `<= 80` SMs and doubles split-K at short/medium
    /// context on `108/122/126`-SM A100s so all SMs stay saturated without 2-CTA wave-2 tails.
    pub fn select_attn_splits_for_sms(batch: usize, max_ctx_len: usize, sm_count: u32) -> u32 {
        let eff_ctx = max_ctx_len.min(DFLASH2_SLIDING_WINDOW);
        if sm_count <= 80 {
            if eff_ctx <= 128 {
                1
            } else if eff_ctx <= 512 {
                if batch <= 1 { 4 } else { 2 }
            } else if eff_ctx <= 1024 {
                if batch <= 1 {
                    8
                } else if batch <= 4 {
                    4
                } else {
                    2
                }
            } else if batch <= 1 {
                DFLASH2_MAX_SPLITS
            } else if batch <= 4 {
                8
            } else if batch <= 8 {
                4
            } else {
                2
            }
        } else if eff_ctx <= 128 {
            1
        } else {
            let max_by_ctx = ((eff_ctx / 64) as u32).clamp(1, DFLASH2_MAX_SPLITS);
            let base_ctas = (batch.max(1) as u32).saturating_mul(16);
            let needed = sm_count
                .saturating_mul(2)
                .div_ceil(base_ctas)
                .clamp(1, max_by_ctx);
            // Round to power-of-2 within max_by_ctx.
            let mut p = 1u32;
            while p.saturating_mul(2) <= max_by_ctx && p < needed {
                p *= 2;
            }
            p.clamp(1, DFLASH2_MAX_SPLITS)
        }
    }

    /// Copies the sliding-window ring KV prefix from `src` to `dst` on GPU 0 (D2D, zero PCIe).
    pub fn fork_slot(
        &mut self,
        src: usize,
        dst: usize,
        prefix_len: usize,
    ) -> Result<(), ExecutorError> {
        if src >= self.slots || dst >= self.slots {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 fork_slot({src} -> {dst}) out of range 0..{}",
                self.slots
            )));
        }
        if prefix_len > self.slot_ctx_lens[src] {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 fork_slot prefix_len {prefix_len} exceeds src ctx_len {}",
                self.slot_ctx_lens[src]
            )));
        }
        if src != dst && prefix_len > 0 {
            let src_base = src * RING_SLOT_ELEMS;
            let dst_base = dst * RING_SLOT_ELEMS;
            if prefix_len >= DFLASH2_SLIDING_WINDOW {
                self.stream.copy_device_range(
                    &self.k_ring,
                    src_base,
                    &self.k_ring,
                    dst_base,
                    RING_SLOT_ELEMS,
                )?;
                self.stream.copy_device_range(
                    &self.v_ring,
                    src_base,
                    &self.v_ring,
                    dst_base,
                    RING_SLOT_ELEMS,
                )?;
            } else {
                let row_elems = prefix_len * DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
                self.stream.copy_device_strided(
                    &self.k_ring,
                    src_base,
                    RING_LAYER_ELEMS,
                    &self.k_ring,
                    dst_base,
                    RING_LAYER_ELEMS,
                    row_elems,
                    DFLASH2_NUM_LAYERS,
                )?;
                self.stream.copy_device_strided(
                    &self.v_ring,
                    src_base,
                    RING_LAYER_ELEMS,
                    &self.v_ring,
                    dst_base,
                    RING_LAYER_ELEMS,
                    row_elems,
                    DFLASH2_NUM_LAYERS,
                )?;
            }
            if let Some(sc) = &self.qsa_sidecar {
                let sel_elems = DFLASH2_NUM_LAYERS * QSA_SELECTION_STRIDE;
                self.stream.copy_device_range(
                    &sc.slot_sel,
                    src * sel_elems,
                    &sc.slot_sel,
                    dst * sel_elems,
                    sel_elems,
                )?;
                self.stream.copy_device_range(
                    &sc.slot_hidden,
                    src * DFLASH2_HIDDEN_SIZE,
                    &sc.slot_hidden,
                    dst * DFLASH2_HIDDEN_SIZE,
                    DFLASH2_HIDDEN_SIZE,
                )?;
            }
            self.stream.synchronize()?;
        }
        self.slot_ctx_lens[dst] = prefix_len;
        Ok(())
    }

    /// Releases a slot and resets its ring context length to 0.
    pub fn release_slot(&mut self, slot: usize) -> Result<(), ExecutorError> {
        if slot >= self.slots {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 release_slot({slot}) out of range 0..{}",
                self.slots
            )));
        }
        self.slot_ctx_lens[slot] = 0;
        if let Some(qsa) = self.qsa_sidecar.as_ref() {
            // Clear sel_row[2051] (count=0) for all 5 layers and zero slot_hidden so a reused
            // slot can never read stale QSA indices or stale previous hidden state.
            let zero_count = [0i32];
            for layer in 0..DFLASH2_NUM_LAYERS {
                let count_off = (slot * DFLASH2_NUM_LAYERS + layer) * QSA_SELECTION_STRIDE
                    + (QSA_SELECTION_STRIDE - 1);
                self.stream.copy_from_host_slice_at_async(
                    &zero_count,
                    &qsa.slot_sel,
                    count_off,
                )?;
            }
            let zero_hidden = [0u16; DFLASH2_HIDDEN_SIZE];
            self.stream.copy_from_host_slice_at_async(
                &zero_hidden,
                &qsa.slot_hidden,
                slot * DFLASH2_HIDDEN_SIZE,
            )?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// Advances a slot's logical ring context length without GPU projection (used when a
    /// long prefill chunk lies entirely beyond the 2048-token sliding window before the next read).
    pub fn advance_slot_ctx_len(&mut self, slot: usize, next_len: usize) -> Result<(), ExecutorError> {
        if slot >= self.slots {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 advance_slot_ctx_len({slot}) out of range 0..{}",
                self.slots
            )));
        }
        if next_len > self.slot_ctx_lens[slot] {
            self.slot_ctx_lens[slot] = next_len;
        }
        Ok(())
    }

    /// Rewinds a slot's logical ring context length to `new_len <= current_len`.
    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), ExecutorError> {
        if slot >= self.slots {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 rewind_slot({slot}) out of range 0..{}",
                self.slots
            )));
        }
        if new_len > self.slot_ctx_lens[slot] {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 rewind_slot new_len {new_len} exceeds current ctx_len {}",
                self.slot_ctx_lens[slot]
            )));
        }
        self.slot_ctx_lens[slot] = new_len;
        Ok(())
    }

    /// Projects `N` committed target hidden tap rows (`[N, 5*2048]`) on GPU 0 into
    /// DFlash2's per-slot sliding-window ring KV caches, updating `slot_ctx_lens`.
    ///
    /// `row_ranges` lists `(first_tap_row, count)` segments inside `taps_buf` whose
    /// total row count equals `slots.len() == positions.len()`. When `row_ranges`
    /// is a single contiguous segment (all `B = 1` steps and all batched prefill steps),
    /// projection reads `taps_buf` zero-copy with no intermediate D2D gather.
    pub fn project_committed_rows(
        &mut self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        row_ranges: &[(usize, usize)],
        slots: &[u32],
        positions: &[u32],
    ) -> Result<(), ExecutorError> {
        self.project_committed_rows_inner(taps_buf, row_ranges, slots, positions, true)
    }

    /// Same as [`Self::project_committed_rows`], omitting the trailing stream
    /// synchronize so an immediately following [`Self::draft_block_with_candidates`]
    /// on the same drafter stream runs back-to-back with zero host-GPU bubble.
    ///
    /// Callers MUST invoke `draft_block_with_candidates` (which synchronizes the
    /// drafter stream) before the target executor reuses `taps_buf` or before
    /// calling `project_committed_rows*` again.
    pub fn project_committed_rows_async(
        &mut self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        row_ranges: &[(usize, usize)],
        slots: &[u32],
        positions: &[u32],
    ) -> Result<(), ExecutorError> {
        self.project_committed_rows_inner(taps_buf, row_ranges, slots, positions, false)
    }

    fn launch_project_contiguous_zero_body(
        &self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        chunk_u32: u32,
    ) -> Result<(), ExecutorError> {
        self.run_dense_gemm_opt(
            taps_buf,
            0,
            &self.weights.fc,
            self.prepacked.as_ref().map(|p| &p.fc),
            self.w8a16_backbone.as_ref().map(|w| &w.fc),
            &self.proj_hidden,
            chunk_u32,
            DFLASH2_HIDDEN_SIZE as u32,
            TAPS_WIDTH as u32,
        )?;
        self.stream.launch(
            self.kernels.function(K_RMSNORM),
            self.kernels.launch_config(K_RMSNORM, [chunk_u32, 1, 1]),
            &[
                self.proj_hidden.as_arg(),
                self.weights.hidden_norm.as_arg(),
                self.proj_normed.as_arg(),
                chunk_u32.into(),
            ],
        )?;
        for layer_idx in 0..DFLASH2_NUM_LAYERS {
            self.run_dense_gemm_opt(
                &self.proj_normed,
                0,
                &self.weights.layers[layer_idx].kv_proj,
                None,
                None,
                &self.proj_kv,
                chunk_u32,
                KV_DIM as u32,
                DFLASH2_HIDDEN_SIZE as u32,
            )?;
            self.stream.launch(
                self.kernels.function(K_K_NORM_ROPE_RING_WRITE),
                self.kernels
                    .launch_config(K_K_NORM_ROPE_RING_WRITE, [chunk_u32, 1, 1]),
                &[
                    self.proj_kv.as_arg(),
                    self.weights.layers[layer_idx].k_norm.as_arg(),
                    self.proj_slots_dev.as_arg(),
                    self.proj_positions_dev.as_arg(),
                    self.k_ring.as_arg(),
                    self.v_ring.as_arg(),
                    (layer_idx as u32).into(),
                    (DFLASH2_NUM_LAYERS as u32).into(),
                    chunk_u32.into(),
                ],
            )?;
        }
        Ok(())
    }

    fn capture_project_contiguous_zero(
        &self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        chunk_u32: u32,
    ) -> Result<GraphExec<'ctx>, ExecutorError> {
        self.stream.begin_capture(CaptureMode::ThreadLocal)?;
        let body_res = self.launch_project_contiguous_zero_body(taps_buf, chunk_u32);
        let graph_res = self.stream.end_capture();
        body_res?;
        let graph = graph_res?;
        Ok(graph.instantiate()?)
    }

    fn project_committed_rows_inner(
        &mut self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        row_ranges: &[(usize, usize)],
        slots: &[u32],
        positions: &[u32],
        sync_after: bool,
    ) -> Result<(), ExecutorError> {
        let total_rows = slots.len();
        if total_rows != positions.len() {
            return Err(ExecutorError::InvalidBatch(format!(
                "project_committed_rows slots len {} != positions len {}",
                slots.len(),
                positions.len()
            )));
        }
        let range_total: usize = row_ranges.iter().map(|&(_, count)| count).sum();
        if range_total != total_rows {
            return Err(ExecutorError::InvalidBatch(format!(
                "project_committed_rows row_ranges sum {range_total} != slots len {total_rows}"
            )));
        }
        if total_rows == 0 {
            return Ok(());
        }
        for &slot in slots {
            if (slot as usize) >= self.slots {
                return Err(ExecutorError::InvalidBatch(format!(
                    "project_committed_rows slot {slot} out of range 0..{}",
                    self.slots
                )));
            }
        }
        let taps_max_rows = taps_buf.len() / TAPS_WIDTH;
        for &(first, count) in row_ranges {
            if first.checked_add(count).is_none_or(|end| end > taps_max_rows) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "project_committed_rows tap range {first}..{} exceeds taps_buf rows {taps_max_rows}",
                    first.saturating_add(count)
                )));
            }
        }

        // Flatten ranges into per-row source indices only if we have multiple non-contiguous ranges.
        let single_contiguous = row_ranges.len() == 1;
        let single_first_row = if single_contiguous {
            row_ranges[0].0
        } else {
            0
        };
        let mut flat_src_rows = Vec::new();
        if !single_contiguous {
            flat_src_rows.reserve(total_rows);
            for &(first, count) in row_ranges {
                for r in 0..count {
                    flat_src_rows.push(first + r);
                }
            }
        }

        let mut offset = 0usize;
        while offset < total_rows {
            let chunk = (total_rows - offset).min(self.max_project_rows);
            let chunk_u32 = chunk as u32;

            // Stage slot & position arrays for this chunk.
            self.proj_slots_host.as_mut_slice()?[..chunk]
                .copy_from_slice(&slots[offset..offset + chunk]);
            self.proj_positions_host.as_mut_slice()?[..chunk]
                .copy_from_slice(&positions[offset..offset + chunk]);
            self.stream.copy_from_host_prefix_async(
                &self.proj_slots_host,
                &self.proj_slots_dev,
                chunk,
            )?;
            self.stream.copy_from_host_prefix_async(
                &self.proj_positions_host,
                &self.proj_positions_dev,
                chunk,
            )?;

            // Fast graphed path for B=1 decode/verify (contiguous from tap row 0, 1..=8 rows).
            let can_graph_project = single_contiguous
                && single_first_row == 0
                && offset == 0
                && chunk == total_rows
                && self.cuda_graph
                && (1..=DFLASH2_BLOCK_SIZE).contains(&chunk);
            if can_graph_project {
                let taps_addr = taps_buf.raw_address();
                if self.project_taps_addr != Some(taps_addr) {
                    self.project_graphs.clear();
                    self.project_eager_only.clear();
                    self.project_taps_addr = Some(taps_addr);
                }
                if let Some(exec) = self.project_graphs.get(&chunk) {
                    self.stream.launch_graph(exec)?;
                } else if !self.project_eager_only.contains(&chunk) {
                    self.launch_project_contiguous_zero_body(taps_buf, chunk_u32)?;
                    self.stream.synchronize()?;
                    match self.capture_project_contiguous_zero(taps_buf, chunk_u32) {
                        Ok(exec) => {
                            self.project_graphs.insert(chunk, exec);
                        }
                        Err(err) => {
                            eprintln!(
                                "warning: DFlash2 project CUDA graph capture failed for rows={chunk}: {err}; using eager execution"
                            );
                            self.project_eager_only.insert(chunk);
                        }
                    }
                } else {
                    self.launch_project_contiguous_zero_body(taps_buf, chunk_u32)?;
                }
            } else {
                // Run fc: [chunk, 10240] @ fc [2048, 10240]^T -> proj_hidden [chunk, 2048].
                if single_contiguous {
                    let src_row_start = single_first_row + offset;
                    let src_elem_offset = src_row_start * TAPS_WIDTH;
                    self.run_dense_gemm_opt(
                        taps_buf,
                        src_elem_offset,
                        &self.weights.fc,
                        self.prepacked.as_ref().map(|p| &p.fc),
                        self.w8a16_backbone.as_ref().map(|w| &w.fc),
                        &self.proj_hidden,
                        chunk_u32,
                        DFLASH2_HIDDEN_SIZE as u32,
                        TAPS_WIDTH as u32,
                    )?;
                } else {
                    // Coalesce contiguous runs from `flat_src_rows[offset..offset+chunk]` via D2D copy.
                    let slice = &flat_src_rows[offset..offset + chunk];
                    let mut i = 0usize;
                    while i < slice.len() {
                        let run_start_src = slice[i];
                        let mut run_len = 1usize;
                        while i + run_len < slice.len()
                            && slice[i + run_len] == run_start_src + run_len
                        {
                            run_len += 1;
                        }
                        self.stream.copy_device_range(
                            taps_buf,
                            run_start_src * TAPS_WIDTH,
                            &self.proj_features_scratch,
                            i * TAPS_WIDTH,
                            run_len * TAPS_WIDTH,
                        )?;
                        i += run_len;
                    }
                    self.run_dense_gemm_opt(
                        &self.proj_features_scratch,
                        0,
                        &self.weights.fc,
                        self.prepacked.as_ref().map(|p| &p.fc),
                        self.w8a16_backbone.as_ref().map(|w| &w.fc),
                        &self.proj_hidden,
                        chunk_u32,
                        DFLASH2_HIDDEN_SIZE as u32,
                        TAPS_WIDTH as u32,
                    )?;
                }

                // RMSNorm after fc.
                self.stream.launch(
                    self.kernels.function(K_RMSNORM),
                    self.kernels.launch_config(K_RMSNORM, [chunk_u32, 1, 1]),
                    &[
                        self.proj_hidden.as_arg(),
                        self.weights.hidden_norm.as_arg(),
                        self.proj_normed.as_arg(),
                        chunk_u32.into(),
                    ],
                )?;

                // 5 layers × (kv_proj GEMM + k_norm_rope_ring_write).
                for layer_idx in 0..DFLASH2_NUM_LAYERS {
                    self.run_dense_gemm_opt(
                        &self.proj_normed,
                        0,
                        &self.weights.layers[layer_idx].kv_proj,
                        None,
                        None,
                        &self.proj_kv,
                        chunk_u32,
                        KV_DIM as u32,
                        DFLASH2_HIDDEN_SIZE as u32,
                    )?;
                    self.stream.launch(
                        self.kernels.function(K_K_NORM_ROPE_RING_WRITE),
                        self.kernels
                            .launch_config(K_K_NORM_ROPE_RING_WRITE, [chunk_u32, 1, 1]),
                        &[
                            self.proj_kv.as_arg(),
                            self.weights.layers[layer_idx].k_norm.as_arg(),
                            self.proj_slots_dev.as_arg(),
                            self.proj_positions_dev.as_arg(),
                            self.k_ring.as_arg(),
                            self.v_ring.as_arg(),
                            (layer_idx as u32).into(),
                            (DFLASH2_NUM_LAYERS as u32).into(),
                            chunk_u32.into(),
                        ],
                    )?;
                }
            }

            if sync_after || offset + chunk < total_rows {
                self.stream.synchronize()?;
            }
            offset += chunk;
        }

        for (&slot, &pos) in slots.iter().zip(positions.iter()) {
            let s = slot as usize;
            let next_len = (pos as usize).saturating_add(1);
            if next_len > self.slot_ctx_lens[s] {
                self.slot_ctx_lens[s] = next_len;
            }
        }
        Ok(())
    }

    /// Convenience wrapper for projecting a single contiguous slice of committed tap rows.
    pub fn project_contiguous_rows(
        &mut self,
        taps_buf: &DeviceBuffer<'ctx, u16>,
        first_tap_row: usize,
        slots: &[u32],
        positions: &[u32],
    ) -> Result<(), ExecutorError> {
        self.project_committed_rows(taps_buf, &[(first_tap_row, slots.len())], slots, positions)
    }

    /// Runs the 5-layer causal sliding-window DFlash2 draft block + shared `lm_head`
    /// top-16 + `dflash2_selector_walk_cuda` on GPU 0 (with per-`(batch, splits)` CUDA
    /// Graph replay), returning `(draft_tokens, q_rows)`.
    #[allow(clippy::type_complexity)]
    pub fn draft_block(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        anchor_positions: &[u32],
        greedy_mask: &[bool],
        temperatures: &[f32],
        uniforms: &[[f64; DFLASH2_STEPS]],
    ) -> Result<
        (
            Vec<[u32; DFLASH2_STEPS]>,
            Vec<[[f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS]>,
        ),
        ExecutorError,
    > {
        let out = self.draft_block_with_candidates(
            slots,
            anchors,
            anchor_positions,
            greedy_mask,
            temperatures,
            uniforms,
        )?;
        Ok((out.draft_tokens, out.q_rows))
    }

    /// Same as [`Self::draft_block`], additionally returning the top-16 `cand_ids` per
    /// step so callers can build exact lossless `sample::Proposal` distributions.
    pub fn draft_block_with_candidates(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        anchor_positions: &[u32],
        greedy_mask: &[bool],
        temperatures: &[f32],
        uniforms: &[[f64; DFLASH2_STEPS]],
    ) -> Result<DFlash2DraftOutput, ExecutorError> {
        self.draft_block_inner(
            slots,
            anchors,
            anchor_positions,
            greedy_mask,
            temperatures,
            uniforms,
            true,
        )
    }

    /// Fast-path variant that skips `q_rows` and `cand_ids` D2H copies when all batch
    /// items are greedy (returns zeroed `q_rows`/`cand_ids` for greedy-only batches).
    pub fn draft_block_for_serving(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        anchor_positions: &[u32],
        greedy_mask: &[bool],
        temperatures: &[f32],
        uniforms: &[[f64; DFLASH2_STEPS]],
    ) -> Result<DFlash2DraftOutput, ExecutorError> {
        let need_candidates = greedy_mask.iter().any(|&g| !g);
        self.draft_block_inner(
            slots,
            anchors,
            anchor_positions,
            greedy_mask,
            temperatures,
            uniforms,
            need_candidates,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_inner(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        anchor_positions: &[u32],
        greedy_mask: &[bool],
        temperatures: &[f32],
        uniforms: &[[f64; DFLASH2_STEPS]],
        need_candidates: bool,
    ) -> Result<DFlash2DraftOutput, ExecutorError> {
        let batch = slots.len();
        if batch == 0 || batch > self.max_batch {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 draft_block batch {batch} outside 1..={}",
                self.max_batch
            )));
        }
        if anchors.len() != batch
            || anchor_positions.len() != batch
            || greedy_mask.len() != batch
            || temperatures.len() != batch
            || uniforms.len() != batch
        {
            return Err(ExecutorError::InvalidBatch(
                "DFlash2 draft_block input slice lengths must all equal batch".to_owned(),
            ));
        }

        let mut max_ctx_len = 0usize;
        {
            let slots_h = self.slots_host.as_mut_slice()?;
            let anchors_h = self.anchors_host.as_mut_slice()?;
            let anchor_pos_h = self.anchor_positions_host.as_mut_slice()?;
            let ctx_lens_h = self.ctx_lens_host.as_mut_slice()?;
            let blk_pos_h = self.block_positions_host.as_mut_slice()?;
            let temps_h = self.temperatures_host.as_mut_slice()?;
            for b in 0..batch {
                let slot = slots[b] as usize;
                if slot >= self.slots {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "DFlash2 draft_block slot {slot} out of range 0..{}",
                        self.slots
                    )));
                }
                if (anchors[b] as usize) >= self.vocab_size {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "DFlash2 draft_block anchor {} out of range 0..{}",
                        anchors[b], self.vocab_size
                    )));
                }
                let ctx_len = self.slot_ctx_lens[slot];
                max_ctx_len = max_ctx_len.max(ctx_len);
                slots_h[b] = slots[b];
                anchors_h[b] = anchors[b];
                anchor_pos_h[b] = anchor_positions[b];
                ctx_lens_h[b] = ctx_len as u32;
                temps_h[b] = temperatures[b];
                for s in 0..DFLASH2_BLOCK_SIZE {
                    blk_pos_h[b * DFLASH2_BLOCK_SIZE + s] =
                        anchor_positions[b].saturating_add(s as u32);
                }
            }
        }
        match &mut self.greedy_mask_staging {
            GreedyMaskStaging::U8 { host, .. } => {
                let h = host.as_mut_slice()?;
                for b in 0..batch {
                    h[b] = u8::from(greedy_mask[b]);
                }
            }
            GreedyMaskStaging::U32 { host, .. } => {
                let h = host.as_mut_slice()?;
                for b in 0..batch {
                    h[b] = u32::from(greedy_mask[b]);
                }
            }
        }
        match &mut self.uniforms_staging {
            UniformsStaging::F32 { host, .. } => {
                let h = host.as_mut_slice()?;
                for b in 0..batch {
                    for s in 0..DFLASH2_STEPS {
                        h[b * DFLASH2_STEPS + s] = uniforms[b][s] as f32;
                    }
                }
            }
            UniformsStaging::F64 { host, .. } => {
                let h = host.as_mut_slice()?;
                for b in 0..batch {
                    for s in 0..DFLASH2_STEPS {
                        h[b * DFLASH2_STEPS + s] = uniforms[b][s];
                    }
                }
            }
        }

        let blk_rows = batch * DFLASH2_BLOCK_SIZE;
        let step_rows = batch * DFLASH2_STEPS;

        // Async H2D into fixed-address device buffers (safe before graph replay).
        self.stream
            .copy_from_host_prefix_async(&self.slots_host, &self.slots_dev, batch)?;
        self.stream
            .copy_from_host_prefix_async(&self.anchors_host, &self.anchors_dev, batch)?;
        self.stream.copy_from_host_prefix_async(
            &self.anchor_positions_host,
            &self.anchor_positions_dev,
            batch,
        )?;
        self.stream
            .copy_from_host_prefix_async(&self.ctx_lens_host, &self.ctx_lens_dev, batch)?;
        self.stream.copy_from_host_prefix_async(
            &self.block_positions_host,
            &self.block_positions_dev,
            blk_rows,
        )?;
        self.stream.copy_from_host_prefix_async(
            &self.temperatures_host,
            &self.temperatures_dev,
            batch,
        )?;
        match &self.greedy_mask_staging {
            GreedyMaskStaging::U8 { dev, host } => {
                self.stream.copy_from_host_prefix_async(host, dev, batch)?;
            }
            GreedyMaskStaging::U32 { dev, host } => {
                self.stream.copy_from_host_prefix_async(host, dev, batch)?;
            }
        }
        match &self.uniforms_staging {
            UniformsStaging::F32 { dev, host } => {
                self.stream
                    .copy_from_host_prefix_async(host, dev, step_rows)?;
            }
            UniformsStaging::F64 { dev, host } => {
                self.stream
                    .copy_from_host_prefix_async(host, dev, step_rows)?;
            }
        }

        if let Some(host_embed) = &mut self.host_embed {
            host_embed.stage_anchors(&self.stream, anchors)?;
        }

        let splits = Self::select_attn_splits_for_sms(batch, max_ctx_len, self.sm_count);
        let qsa_active = self
            .qsa_sidecar
            .as_ref()
            .is_some_and(|sc| max_ctx_len >= sc.min_ctx as usize);
        let key = (batch, splits, qsa_active);
        if self.cuda_graph && !self.draft_eager_only.contains(&key) {
            if let Some(exec) = self.draft_graphs.get(&key) {
                self.stream.launch_graph(exec)?;
                self.graph_replays += 1;
            } else {
                // Warm up cuBLASLt kernels and driver state eagerly before stream
                // capture (cuBLASLt lazily loads cubins on first execution, which
                // fails under cuStreamBeginCapture). This eager run also produces
                // the current step's exact outputs so we do not execute twice.
                self.preplan_draft_block(batch, qsa_active)?;
                self.launch_draft_block_body(batch, splits, qsa_active)?;
                self.stream.synchronize()?;
                self.eager_drafts += 1;
                match self.capture_draft_block(batch, splits, qsa_active) {
                    Ok(exec) => {
                        self.draft_graphs.insert(key, exec);
                    }
                    Err(err) => {
                        eprintln!(
                            "warning: DFlash2 CUDA graph capture failed for batch={batch} splits={splits} qsa={qsa_active}: {err}; using eager execution"
                        );
                        self.draft_eager_only.insert(key);
                    }
                }
            }
        } else {
            self.launch_draft_block_body(batch, splits, qsa_active)?;
            self.eager_drafts += 1;
        }

        // Single coalesced D2H readback of draft tokens (plus q_rows & cand_ids only when sampled).
        self.stream.copy_to_host_range_len_async(
            &self.draft_tokens_out_dev,
            0,
            &self.draft_tokens_host,
            step_rows,
        )?;
        if need_candidates {
            self.stream.copy_to_host_range_len_async(
                &self.q_rows_out_dev,
                0,
                &self.q_rows_host,
                step_rows * DFLASH2_SELECTOR_TOP_K,
            )?;
            self.stream.copy_to_host_range_len_async(
                &self.cand_ids_dev,
                0,
                &self.cand_ids_host,
                step_rows * DFLASH2_SELECTOR_TOP_K,
            )?;
        }
        self.stream.synchronize()?;

        let tokens_slice = self.draft_tokens_host.as_slice()?;
        let mut draft_tokens = Vec::with_capacity(batch);
        let mut q_rows = Vec::with_capacity(batch);
        let mut cand_ids = Vec::with_capacity(batch);
        if need_candidates {
            let q_slice = self.q_rows_host.as_slice()?;
            let cand_slice = self.cand_ids_host.as_slice()?;
            for b in 0..batch {
                let mut toks = [0u32; DFLASH2_STEPS];
                let mut qs = [[0.0f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS];
                let mut cands = [[0u32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS];
                for s in 0..DFLASH2_STEPS {
                    let step_idx = b * DFLASH2_STEPS + s;
                    toks[s] = tokens_slice[step_idx];
                    let base = step_idx * DFLASH2_SELECTOR_TOP_K;
                    qs[s].copy_from_slice(&q_slice[base..base + DFLASH2_SELECTOR_TOP_K]);
                    for k in 0..DFLASH2_SELECTOR_TOP_K {
                        cands[s][k] = cand_slice[base + k] as u32;
                    }
                }
                draft_tokens.push(toks);
                q_rows.push(qs);
                cand_ids.push(cands);
            }
        } else {
            for b in 0..batch {
                let mut toks = [0u32; DFLASH2_STEPS];
                for s in 0..DFLASH2_STEPS {
                    toks[s] = tokens_slice[b * DFLASH2_STEPS + s];
                }
                draft_tokens.push(toks);
                q_rows.push([[0.0f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS]);
                cand_ids.push([[0u32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS]);
            }
        }

        Ok(DFlash2DraftOutput {
            draft_tokens,
            q_rows,
            cand_ids,
        })
    }

    fn preplan_draft_block(&self, batch: usize, qsa_active: bool) -> Result<(), ExecutorError> {
        let ws = self.blas_workspace.byte_len();
        let b = batch as u32;
        let m_blk = (batch * DFLASH2_BLOCK_SIZE) as u32;
        let m_steps = (batch * DFLASH2_STEPS) as u32;
        let h = DFLASH2_HIDDEN_SIZE as u32;
        let inter = DFLASH2_INTERMEDIATE_SIZE as u32;
        let qsa_q_dim = DFLASH2_QSA_SIDECAR_Q_DIM as u32;

        // Preplan every BF16 cuBLASLt shape that may execute during capture.
        let use_small = self.small_gemm.is_some();
        let maybe_preplan = |m: u32, n: u32, k: u32| -> Result<(), ExecutorError> {
            let handled_by_small = use_small
                && m <= TC_M8_MAX_M
                && n <= SMALL_GEMM_MAX_N
                && self
                    .small_gemm
                    .as_ref()
                    .is_some_and(|sg| sg.select(m, n, k).is_some());
            if !handled_by_small {
                self.blas.preplan_bf16(ws, m, n, k)?;
            }
            Ok(())
        };

        maybe_preplan(m_blk, CONV_COEF_DIM as u32, h)?;
        if self.w8a16_backbone.is_none() {
            maybe_preplan(m_blk, QKV_DIM as u32, h)?;
            maybe_preplan(m_blk, h, h)?;
            maybe_preplan(m_blk, 2 * inter, h)?;
            maybe_preplan(m_blk, h, inter)?;
            if qsa_active {
                maybe_preplan(b, h, 2 * h)?;
                maybe_preplan(m_blk, 2 * qsa_q_dim, h)?;
                maybe_preplan(m_blk, h, qsa_q_dim)?;
            }
        }
        maybe_preplan(m_steps, DFLASH2_SELECTOR_RANK as u32, h)?;

        // Preplan BF16 lm_head on cuBLASLt only when running in BF16 mode.
        if matches!(self.lm_head, DFlash2LmHead::Bf16(_)) {
            let mut remaining = m_steps as usize;
            while remaining > 0 {
                let chunk = remaining.min(MAX_TOPK_CHUNK_ROWS);
                self.blas
                    .preplan_bf16(ws, chunk as u32, self.vocab_size as u32, h)?;
                remaining -= chunk;
            }
        }
        Ok(())
    }

    fn capture_draft_block(
        &self,
        batch: usize,
        splits: u32,
        qsa_active: bool,
    ) -> Result<GraphExec<'ctx>, ExecutorError> {
        self.stream.begin_capture(CaptureMode::ThreadLocal)?;
        let body_res = self.launch_draft_block_body(batch, splits, qsa_active);
        let graph_res = self.stream.end_capture();
        body_res?;
        let graph = graph_res?;
        Ok(graph.instantiate()?)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &DeviceBuffer<'ctx, u8>,
        scales: &DeviceBuffer<'ctx, u16>,
        format: DenseFormat,
        output: &DeviceBuffer<'ctx, u16>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
    ) -> Result<(), ExecutorError> {
        let backend = self.marlin_dense.as_ref().ok_or_else(|| {
            ExecutorError::InvalidPackage("DFlash2 Marlin dense GEMM missing backend".to_owned())
        })?;
        let (c_tmp_buf, locks_buf) = backend.workspace_buffers(false)?;
        let blocks = match format {
            DenseFormat::W8a16 => backend.split(prob_m, prob_n),
            DenseFormat::W4a16 => backend.split_u4(prob_m, prob_n),
        };
        for (row_offset, rows) in blocks {
            let row_offset = row_offset as usize;
            let selected = match format {
                DenseFormat::W8a16 => backend.select_for_workspace(rows, prob_n, prob_k, false)?,
                DenseFormat::W4a16 => backend.select_u4(rows, prob_n, prob_k)?,
            };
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
            self.stream.launch(selected.function, config, &arguments)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dense_gemm_opt(
        &self,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &DeviceBuffer<'ctx, u16>,
        prepacked: Option<&DeviceBuffer<'ctx, u16>>,
        w8a16: Option<&DFlash2W8a16Matrix<'ctx>>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if let Some(w8) = w8a16 {
            return self.launch_marlin_dense_gemm(
                input,
                input_offset,
                &w8.weight,
                &w8.scales,
                DenseFormat::W8a16,
                output,
                m,
                n,
                k,
            );
        }
        if input_offset == 0
            && m <= TC_M8_MAX_M
            && n <= SMALL_GEMM_MAX_N
            && let Some(sg) = &self.small_gemm
        {
            if let (Some(sk), Some(partials), Some(locks)) = (
                sg.select_small_n_split_k(m, n, k),
                self.small_n_partials.as_ref(),
                self.small_n_locks.as_ref(),
            ) {
                sg.launch_small_n_sk(
                    &self.stream,
                    input,
                    weight,
                    output,
                    partials,
                    locks,
                    m,
                    n,
                    k,
                    n,
                    sk,
                )?;
                self.small_gemm_launches
                    .set(self.small_gemm_launches.get() + 1);
                return Ok(());
            }
            if let Some(tile) = sg.select(m, n, k) {
                if let Some(pre) = prepacked {
                    sg.launch_prepacked(&self.stream, input, pre, output, m, n, k, n)?;
                } else {
                    sg.launch(&self.stream, tile, input, weight, output, m, n, k, n)?;
                }
                self.small_gemm_launches
                    .set(self.small_gemm_launches.get() + 1);
                return Ok(());
            }
        }
        if input_offset == 0 {
            self.blas
                .gemm_bf16(&self.stream, &self.blas_workspace, input, weight, output, m, n, k)?;
        } else {
            self.blas.gemm_bf16_with_offsets(
                &self.stream,
                &self.blas_workspace,
                input,
                weight,
                output,
                [input_offset, 0],
                m,
                n,
                k,
            )?;
        }
        self.blas_gemm_launches
            .set(self.blas_gemm_launches.get() + 1);
        Ok(())
    }

    fn launch_lm_head_chunk(
        &self,
        hid_steps: &DeviceBuffer<'ctx, u16>,
        row_start: usize,
        chunk_u32: u32,
        h: u32,
    ) -> Result<(), ExecutorError> {
        match &self.lm_head {
            DFlash2LmHead::Bf16(head) => {
                self.blas.gemm_bf16_with_offsets(
                    &self.stream,
                    &self.blas_workspace,
                    hid_steps,
                    head.buffer(),
                    &self.logits_buf,
                    [row_start * DFLASH2_HIDDEN_SIZE, 0],
                    chunk_u32,
                    self.vocab_size as u32,
                    h,
                )?;
                self.blas_gemm_launches
                    .set(self.blas_gemm_launches.get() + 1);
            }
            DFlash2LmHead::Marlin {
                weight,
                scales,
                format,
                vocab_size,
                ..
            } => {
                self.launch_marlin_dense_gemm(
                    hid_steps,
                    row_start * DFLASH2_HIDDEN_SIZE,
                    weight,
                    scales,
                    *format,
                    &self.logits_buf,
                    chunk_u32,
                    *vocab_size as u32,
                    h,
                )?;
            }
        }
        Ok(())
    }

    fn launch_draft_block_body(
        &self,
        batch: usize,
        splits: u32,
        qsa_active: bool,
    ) -> Result<(), ExecutorError> {
        let b = batch as u32;
        let m_blk = (batch * DFLASH2_BLOCK_SIZE) as u32;
        let m_steps = (batch * DFLASH2_STEPS) as u32;
        let h = DFLASH2_HIDDEN_SIZE as u32;
        let inter = DFLASH2_INTERMEDIATE_SIZE as u32;
        let qsa_q_dim = DFLASH2_QSA_SIDECAR_Q_DIM as u32;
        let qsa_pair = if qsa_active {
            match (self.qsa_sidecar.as_ref(), self.weights.qsa_sidecar.as_ref()) {
                (Some(rt), Some(w)) => Some((rt, w)),
                _ => None,
            }
        } else {
            None
        };

        // 1. Embed [anchor, MASK x 7] on GPU 0 (or copy staged host rows for --dflash2-host-embed).
        if let Some(host_embed) = &self.host_embed {
            for bi in 0..batch {
                let dst_base = bi * DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN_SIZE;
                self.stream.copy_device_range(
                    &host_embed.anchor_embed_dev,
                    bi * DFLASH2_HIDDEN_SIZE,
                    &self.res_buf,
                    dst_base,
                    DFLASH2_HIDDEN_SIZE,
                )?;
                for s in 1..DFLASH2_BLOCK_SIZE {
                    self.stream.copy_device_range(
                        &host_embed.mask_embed_dev,
                        0,
                        &self.res_buf,
                        dst_base + s * DFLASH2_HIDDEN_SIZE,
                        DFLASH2_HIDDEN_SIZE,
                    )?;
                }
            }
        } else {
            let embed_dev = self
                .weights
                .embed_tokens
                .as_ref()
                .expect("validated GPU embed_tokens");
            self.stream.launch(
                self.kernels.function(K_EMBED_BLOCK),
                self.kernels.launch_config(K_EMBED_BLOCK, [b, 8, 1]),
                &[
                    embed_dev.as_arg(),
                    self.anchors_dev.as_arg(),
                    self.res_buf.as_arg(),
                    self.weights.config.mask_token_id.into(),
                    b.into(),
                ],
            )?;
        }

        // 1b. Optional DFly2 slot-0 MTPFusion: res[:, 0] += gate * eh_proj([enorm(e), hnorm(prev_h)]).
        if let Some((sc_rt, sc_w)) = qsa_pair {
            let w8_eh = self
                .w8a16_backbone
                .as_ref()
                .and_then(|bb| bb.qsa_sidecar.as_ref())
                .map(|sc| &sc.mtp_eh_proj);
            self.stream.launch(
                self.kernels.function(K_MTP_FUSION_PREP),
                self.kernels.launch_config(K_MTP_FUSION_PREP, [b, 1, 1]),
                &[
                    self.res_buf.as_arg(),
                    sc_rt.slot_hidden.as_arg(),
                    self.slots_dev.as_arg(),
                    sc_w.mtp_enorm.as_arg(),
                    sc_w.mtp_hnorm.as_arg(),
                    sc_rt.mtp_prep_buf.as_arg(),
                    b.into(),
                ],
            )?;
            self.run_dense_gemm_opt(
                &sc_rt.mtp_prep_buf,
                0,
                &sc_w.mtp_eh_proj,
                None,
                w8_eh,
                &sc_rt.mtp_fused_buf,
                b,
                h,
                2 * h,
            )?;
            self.stream.launch(
                self.kernels.function(K_MTP_FUSION_APPLY),
                self.kernels.launch_config(K_MTP_FUSION_APPLY, [b, 1, 1]),
                &[
                    sc_rt.mtp_fused_buf.as_arg(),
                    sc_w.mtp_gate.as_arg(),
                    self.ctx_lens_dev.as_arg(),
                    sc_rt.min_ctx.into(),
                    self.res_buf.as_arg(),
                    b.into(),
                ],
            )?;
        }

        // 2. Layer 0 input_layernorm (initial h = 0).
        self.stream.launch(
            self.kernels.function(K_RMSNORM),
            self.kernels.launch_config(K_RMSNORM, [m_blk, 1, 1]),
            &[
                self.res_buf.as_arg(),
                self.weights.layers[0].input_layernorm.as_arg(),
                self.x_buf.as_arg(),
                m_blk.into(),
            ],
        )?;

        // 3. Five causal sliding-window GQA + grouped-conv + SwiGLU MLP layers.
        for l in 0..DFLASH2_NUM_LAYERS {
            let pre_l = self.prepacked.as_ref().map(|p| &p.layers[l]);
            let w8_l = self.w8a16_backbone.as_ref().map(|w| &w.layers[l]);
            // Attention grouped-conv coefficient projection + prepare.
            self.run_dense_gemm_opt(
                &self.x_buf,
                0,
                &self.weights.layers[l].attn_conv_proj,
                None,
                None,
                &self.conv_coef_buf,
                m_blk,
                CONV_COEF_DIM as u32,
                h,
            )?;
            self.stream.launch(
                self.kernels.function(K_GCONV_PREPARE),
                self.kernels.launch_config(K_GCONV_PREPARE, [b, 8, 1]),
                &[
                    self.x_buf.as_arg(),
                    self.conv_coef_buf.as_arg(),
                    self.weights.layers[l].attn_conv_base_side0.as_arg(),
                    self.x_conv_buf.as_arg(),
                    b.into(),
                ],
            )?;

            // Fused QKV projection + in-place QK RMSNorm & NeoX RoPE.
            self.run_dense_gemm_opt(
                &self.x_conv_buf,
                0,
                &self.weights.layers[l].qkv_proj,
                pre_l.map(|p| &p.qkv_proj),
                w8_l.map(|w| &w.qkv_proj),
                &self.qkv_buf,
                m_blk,
                QKV_DIM as u32,
                h,
            )?;
            self.stream.launch(
                self.kernels.function(K_QK_NORM_ROPE_BLOCK),
                self.kernels
                    .launch_config(K_QK_NORM_ROPE_BLOCK, [m_blk, 18, 1]),
                &[
                    self.qkv_buf.as_arg(),
                    self.weights.layers[l].q_norm.as_arg(),
                    self.weights.layers[l].k_norm.as_arg(),
                    self.block_positions_dev.as_arg(),
                    m_blk.into(),
                ],
            )?;

            // Causal sliding-window GQA split-K + merge.
            self.stream.launch(
                self.kernels.function(K_ATTN_CAUSAL_SWA_SPLIT),
                self.kernels
                    .launch_config(K_ATTN_CAUSAL_SWA_SPLIT, [b * 2 * splits, 8, 1]),
                &[
                    self.qkv_buf.as_arg(),
                    self.k_ring.as_arg(),
                    self.v_ring.as_arg(),
                    self.slots_dev.as_arg(),
                    self.anchor_positions_dev.as_arg(),
                    self.ctx_lens_dev.as_arg(),
                    (l as u32).into(),
                    (DFLASH2_NUM_LAYERS as u32).into(),
                    splits.into(),
                    self.partial_out_buf.as_arg(),
                    self.partial_lse_buf.as_arg(),
                    b.into(),
                ],
            )?;
            self.stream.launch(
                self.kernels.function(K_ATTN_CAUSAL_SWA_MERGE),
                self.kernels
                    .launch_config(K_ATTN_CAUSAL_SWA_MERGE, [b * 8, 16, 1]),
                &[
                    self.partial_out_buf.as_arg(),
                    self.partial_lse_buf.as_arg(),
                    self.attn_out_buf.as_arg(),
                    splits.into(),
                    b.into(),
                ],
            )?;

            // O projection + fused attention gconv finish + residual add + post_attention_layernorm.
            self.run_dense_gemm_opt(
                &self.attn_out_buf,
                0,
                &self.weights.layers[l].o_proj,
                pre_l.map(|p| &p.o_proj),
                w8_l.map(|w| &w.o_proj),
                &self.proj_out_buf,
                m_blk,
                h,
                h,
            )?;
            self.stream.launch(
                self.kernels.function(K_GCONV_FINISH_ADD_RMSNORM),
                self.kernels
                    .launch_config(K_GCONV_FINISH_ADD_RMSNORM, [b, 8, 1]),
                &[
                    self.proj_out_buf.as_arg(),
                    self.conv_coef_buf.as_arg(),
                    self.weights.layers[l].attn_conv_base_side1.as_arg(),
                    self.res_buf.as_arg(),
                    self.weights.layers[l].post_attention_layernorm.as_arg(),
                    self.x_buf.as_arg(),
                    b.into(),
                ],
            )?;

            // MLP grouped-conv coefficient projection + prepare.
            self.run_dense_gemm_opt(
                &self.x_buf,
                0,
                &self.weights.layers[l].mlp_conv_proj,
                None,
                None,
                &self.conv_coef_buf,
                m_blk,
                CONV_COEF_DIM as u32,
                h,
            )?;
            self.stream.launch(
                self.kernels.function(K_GCONV_PREPARE),
                self.kernels.launch_config(K_GCONV_PREPARE, [b, 8, 1]),
                &[
                    self.x_buf.as_arg(),
                    self.conv_coef_buf.as_arg(),
                    self.weights.layers[l].mlp_conv_base_side0.as_arg(),
                    self.x_conv_buf.as_arg(),
                    b.into(),
                ],
            )?;

            // Fused Gate+Up projection + SiLU*mul + Down projection.
            self.run_dense_gemm_opt(
                &self.x_conv_buf,
                0,
                &self.weights.layers[l].gate_up_proj,
                pre_l.map(|p| &p.gate_up_proj),
                w8_l.map(|w| &w.gate_up_proj),
                &self.gate_up_buf,
                m_blk,
                2 * inter,
                h,
            )?;
            self.stream.launch(
                self.kernels.function(K_SILU_MUL),
                self.kernels.launch_config(K_SILU_MUL, [m_blk, 3, 1]),
                &[
                    self.gate_up_buf.as_arg(),
                    self.mlp_act_buf.as_arg(),
                    m_blk.into(),
                ],
            )?;
            self.run_dense_gemm_opt(
                &self.mlp_act_buf,
                0,
                &self.weights.layers[l].down_proj,
                pre_l.map(|p| &p.down_proj),
                w8_l.map(|w| &w.down_proj),
                &self.proj_out_buf,
                m_blk,
                h,
                inter,
            )?;

            // Fused MLP gconv finish + residual add + optional DFly2 QSA-Sparse sidecar + next norm.
            let next_norm_arg = if l + 1 < DFLASH2_NUM_LAYERS {
                self.weights.layers[l + 1].input_layernorm.as_arg()
            } else {
                self.weights.norm.as_arg()
            };
            if let Some((sc_rt, sc_w)) = qsa_pair {
                let sc_w_l = &sc_w.layers[l];
                let w8_sc_l = self
                    .w8a16_backbone
                    .as_ref()
                    .and_then(|bb| bb.qsa_sidecar.as_ref())
                    .map(|sc| &sc.layers[l]);
                self.stream.launch(
                    self.kernels.function(K_GCONV_FINISH_ADD_GEMMA_RMSNORM),
                    self.kernels
                        .launch_config(K_GCONV_FINISH_ADD_GEMMA_RMSNORM, [b, 8, 1]),
                    &[
                        self.proj_out_buf.as_arg(),
                        self.conv_coef_buf.as_arg(),
                        self.weights.layers[l].mlp_conv_base_side1.as_arg(),
                        self.res_buf.as_arg(),
                        sc_w_l.input_layernorm.as_arg(),
                        self.x_buf.as_arg(),
                        b.into(),
                    ],
                )?;
                self.run_dense_gemm_opt(
                    &self.x_buf,
                    0,
                    &sc_w_l.q_proj,
                    None,
                    w8_sc_l.map(|w| &w.q_proj),
                    &sc_rt.qg_buf,
                    m_blk,
                    2 * qsa_q_dim,
                    h,
                )?;
                self.stream.launch(
                    self.kernels.function(K_QSA_Q_NORM_ROPE_BLOCK),
                    self.kernels
                        .launch_config(K_QSA_Q_NORM_ROPE_BLOCK, [m_blk, 16, 1]),
                    &[
                        sc_rt.qg_buf.as_arg(),
                        sc_w_l.q_norm.as_arg(),
                        self.block_positions_dev.as_arg(),
                        m_blk.into(),
                    ],
                )?;
                self.stream.launch(
                    self.kernels.function(K_QSA_SPARSE_ATTN_SPLIT),
                    self.kernels
                        .launch_config(K_QSA_SPARSE_ATTN_SPLIT, [b * 2 * splits, 8, 1]),
                    &[
                        sc_rt.qg_buf.as_arg(),
                        sc_rt.target_kv[l].0.as_arg(),
                        sc_rt.target_kv[l].1.as_arg(),
                        sc_rt.slot_sel.as_arg(),
                        self.slots_dev.as_arg(),
                        self.anchor_positions_dev.as_arg(),
                        self.ctx_lens_dev.as_arg(),
                        (l as u32).into(),
                        (DFLASH2_NUM_LAYERS as u32).into(),
                        sc_rt.target_max_context.into(),
                        sc_rt.min_ctx.into(),
                        splits.into(),
                        sc_rt.partial_out_buf.as_arg(),
                        self.partial_lse_buf.as_arg(),
                        b.into(),
                    ],
                )?;
                self.stream.launch(
                    self.kernels.function(K_QSA_SPARSE_ATTN_MERGE_GATE),
                    self.kernels
                        .launch_config(K_QSA_SPARSE_ATTN_MERGE_GATE, [b * 8, 16, 1]),
                    &[
                        sc_rt.partial_out_buf.as_arg(),
                        self.partial_lse_buf.as_arg(),
                        sc_rt.qg_buf.as_arg(),
                        sc_rt.attn_out_buf.as_arg(),
                        splits.into(),
                        b.into(),
                    ],
                )?;
                self.run_dense_gemm_opt(
                    &sc_rt.attn_out_buf,
                    0,
                    &sc_w_l.o_proj,
                    None,
                    w8_sc_l.map(|w| &w.o_proj),
                    &self.proj_out_buf,
                    m_blk,
                    h,
                    qsa_q_dim,
                )?;
                self.stream.launch(
                    self.kernels.function(K_ADD_RMSNORM),
                    self.kernels.launch_config(K_ADD_RMSNORM, [m_blk, 1, 1]),
                    &[
                        self.proj_out_buf.as_arg(),
                        self.res_buf.as_arg(),
                        next_norm_arg,
                        self.x_buf.as_arg(),
                        m_blk.into(),
                    ],
                )?;
            } else {
                self.stream.launch(
                    self.kernels.function(K_GCONV_FINISH_ADD_RMSNORM),
                    self.kernels
                        .launch_config(K_GCONV_FINISH_ADD_RMSNORM, [b, 8, 1]),
                    &[
                        self.proj_out_buf.as_arg(),
                        self.conv_coef_buf.as_arg(),
                        self.weights.layers[l].mlp_conv_base_side1.as_arg(),
                        self.res_buf.as_arg(),
                        next_norm_arg,
                        self.x_buf.as_arg(),
                        b.into(),
                    ],
                )?;
            }
        }

        // 4. Mask-token hidden rows `x_buf[:, 1..8, :]`: zero-copy view for B=1, strided D2D for B>1.
        let zero_copy_steps = if batch == 1 {
            Some(
                self.x_buf
                    .view(DFLASH2_HIDDEN_SIZE, DFLASH2_STEPS * DFLASH2_HIDDEN_SIZE)?,
            )
        } else {
            self.stream.copy_device_strided(
                &self.x_buf,
                DFLASH2_HIDDEN_SIZE,
                DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN_SIZE,
                &self.hid_steps_buf,
                0,
                DFLASH2_STEPS * DFLASH2_HIDDEN_SIZE,
                DFLASH2_STEPS * DFLASH2_HIDDEN_SIZE,
                batch,
            )?;
            None
        };
        let hid_steps = zero_copy_steps.as_ref().unwrap_or(&self.hid_steps_buf);

        // 5. Selector hidden projection: [B*7, 2048] @ sel_proj [256, 2048]^T -> hp_buf [B*7, 256].
        self.run_dense_gemm_opt(
            hid_steps,
            0,
            &self.weights.sel_proj,
            None,
            None,
            &self.hp_buf,
            m_steps,
            DFLASH2_SELECTOR_RANK as u32,
            h,
        )?;

        // 6. Shared lm_head + Split-V TopkCudaBackend -> top-16 cand_ids & unary_vals.
        let topk_splits = draft_topk_splits(self.vocab_size, m_steps as usize, self.sm_count);
        let use_topk20 = self.topk.has_topk20();
        let mut row_start = 0usize;
        while row_start < m_steps as usize {
            let chunk = (m_steps as usize - row_start).min(MAX_TOPK_CHUNK_ROWS);
            let chunk_u32 = chunk as u32;
            self.launch_lm_head_chunk(hid_steps, row_start, chunk_u32, h)?;

            let (split_fn, split_cfg, merge_fn, merge_cfg) = if use_topk20 {
                (
                    self.topk.split20_function().expect("topk20 split"),
                    self.topk
                        .split20_config(chunk_u32, topk_splits)
                        .expect("topk20 split config"),
                    self.topk.merge20_function().expect("topk20 merge"),
                    self.topk
                        .merge20_config(chunk_u32)
                        .expect("topk20 merge config"),
                )
            } else {
                (
                    self.topk.split_function(),
                    self.topk.split_config(chunk_u32, topk_splits),
                    self.topk.merge_function(),
                    self.topk.merge_config(chunk_u32),
                )
            };

            self.stream.launch(
                split_fn,
                split_cfg,
                &[
                    self.logits_buf.as_arg(),
                    self.topk.part_keys_buffer().as_arg(),
                    self.topk.part_nan_buffer().as_arg(),
                    (self.vocab_size as i32).into(),
                ],
            )?;
            self.stream.launch(
                merge_fn,
                merge_cfg,
                &[
                    self.topk.part_keys_buffer().as_arg(),
                    self.topk.part_nan_buffer().as_arg(),
                    self.raw_topk_vals.as_arg(),
                    self.raw_topk_ids.as_arg(),
                    self.raw_topk_argmax.as_arg(),
                    self.raw_topk_argmax.as_arg(), // unused dummy map when mapped == 0
                    (topk_splits as i32).into(),
                    (self.vocab_size as i32).into(),
                    0_i32.into(),
                ],
            )?;

            // Compact top-16 from TopkCudaBackend's stride-64 output rows into contiguous [B*7, 16].
            self.stream.copy_device_strided(
                &self.raw_topk_ids,
                0,
                TOP_K_MAX,
                &self.cand_ids_dev,
                row_start * DFLASH2_SELECTOR_TOP_K,
                DFLASH2_SELECTOR_TOP_K,
                DFLASH2_SELECTOR_TOP_K,
                chunk,
            )?;
            self.stream.copy_device_strided(
                &self.raw_topk_vals,
                0,
                TOP_K_MAX,
                &self.unary_vals_dev,
                row_start * DFLASH2_SELECTOR_TOP_K,
                DFLASH2_SELECTOR_TOP_K,
                DFLASH2_SELECTOR_TOP_K,
                chunk,
            )?;

            row_start += chunk;
        }

        // 7. On-GPU transition-selector walk (greedy argmax or sampled walk + exact q_rows).
        let uniforms_arg = match &self.uniforms_staging {
            UniformsStaging::F32 { dev, .. } => dev.as_arg(),
            UniformsStaging::F64 { dev, .. } => dev.as_arg(),
        };
        let greedy_arg = match &self.greedy_mask_staging {
            GreedyMaskStaging::U8 { dev, .. } => dev.as_arg(),
            GreedyMaskStaging::U32 { dev, .. } => dev.as_arg(),
        };
        self.stream.launch(
            self.kernels.function(K_SELECTOR_WALK),
            self.kernels.launch_config(K_SELECTOR_WALK, [b, 1, 1]),
            &[
                self.weights.pred_cb.as_arg(),
                self.weights.succ_cb.as_arg(),
                self.hp_buf.as_arg(),
                self.anchors_dev.as_arg(),
                self.cand_ids_dev.as_arg(),
                self.unary_vals_dev.as_arg(),
                uniforms_arg,
                self.temperatures_dev.as_arg(),
                greedy_arg,
                self.draft_tokens_out_dev.as_arg(),
                self.q_rows_out_dev.as_arg(),
                b.into(),
            ],
        )?;

        Ok(())
    }
}

#[cfg(test)]
mod sm_scaling_tests {
    use super::*;

    #[test]
    fn draft_candidates_cover_the_full_vocabulary_at_every_batch_size() {
        for sms in [70, 74, 80, 108, 122, 126] {
            for batch in [1, 2, 3, 4, 8, 9] {
                let splits = draft_topk_splits(248_320, batch * DFLASH2_STEPS, sms);
                assert_eq!(splits, if sms <= 80 { 61 } else { 64 });
                assert!(splits * 4096 >= 248_320);
            }
        }
    }

    #[test]
    fn dflash2_attn_splits_scale_across_70_to_126_sms() {
        for sms in [70, 74, 80] {
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 128, sms), 1);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 512, sms), 4);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 1024, sms), 8);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 2048, sms), 16);
        }
        for sms in [108, 122, 126] {
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 128, sms), 1);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 512, sms), 8);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(1, 1024, sms), 16);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(2, 512, sms), 8);
            assert_eq!(Qwen4DFlash2Drafter::select_attn_splits_for_sms(4, 512, sms), 4);
        }
    }
}
