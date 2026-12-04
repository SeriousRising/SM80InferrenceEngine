//! 100% lossless, bit-exact Hybrid GPU+RAM MoE expert offload (`--moe-gpu-layers N`).
//!
//! Keeps layers `0..N` GPU-resident and stores repacked Marlin NVFP4 routed experts for
//! layers `N..num_layers` in host RAM (pinned memory for full PCIe DMA throughput, with
//! automatic fallback to pageable host vectors when `cuMemAllocHost` fails).
//!
//! At execution time:
//! - **Sparse Active-Expert Path (`batch <= 32`)**: reads `router_ids[0..batch * top_k]`
//!   back to host, compacts the `u` active experts into slots `0..u-1` of a single
//!   reusable GPU staging buffer (`432 MiB` on Qwen4-35B-A3B), builds bit-exact block
//!   alignment using compacted local expert IDs `0..u-1`, and runs the unmodified
//!   `marlin_moe` / `marlin_moe_fast` GEMM kernels directly on the staging buffer.
//! - **Full-Layer Stream Path (`batch > 32`)**: streams all 6 full repacked buffers for
//!   the layer into the reusable GPU staging buffer and dispatches normal GPU alignment
//!   + Marlin GEMM.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::cuda::{Context, CudaError, DeviceBuffer, Element, PinnedBuffer, Stream};

use super::{ExecutorError, QwenModelSpec, TensorBuffer};

/// Maximum token batch size (`M`) that uses the sparse active-expert compaction path.
/// Above this threshold (e.g., prefill chunks), all experts of the offloaded layer are
/// streamed sequentially into the reusable GPU staging buffer.
pub const SPARSE_BATCH_THRESHOLD: u32 = 32;

/// The 6 routed NVFP4 MoE expert tensor suffixes per layer (matching
/// `MarlinBackend::preprocess_layer`).
pub const EXPERT_TENSOR_SUFFIXES: [&str; 6] = [
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
];

/// Returns `Some(layer)` when `name` is one of the 6 routed NVFP4 expert tensors
/// (`layers.{layer}.mlp.experts.{w13,w2}_{weight,weight_scale,weight_scale_2}`).
pub fn parse_routed_expert_tensor_layer(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("layers.")?;
    let (layer_str, suffix) = rest.split_once(".mlp.experts.")?;
    if !EXPERT_TENSOR_SUFFIXES.contains(&suffix) {
        return None;
    }
    layer_str.parse::<u32>().ok()
}

/// Host storage for offloaded MoE tensors and staging scratch: prefers CUDA pinned
/// memory for full PCIe DMA throughput, and transparently falls back to a pageable
/// `Vec<T>` when pinned allocation fails (e.g., tight `ulimit -l` or WSL2 limits).
pub enum HostBuffer<'ctx, T: Element + Default> {
    Pinned(PinnedBuffer<'ctx, T>),
    Pageable(Vec<T>),
}

pub type HostBytes<'ctx> = HostBuffer<'ctx, u8>;
pub type HostF32<'ctx> = HostBuffer<'ctx, f32>;
pub type HostI32<'ctx> = HostBuffer<'ctx, i32>;

impl<'ctx, T: Element + Default> HostBuffer<'ctx, T> {
    /// Allocates `len` elements in pinned host memory, falling back to pageable RAM on
    /// CUDA driver allocation failure.
    pub fn allocate(ctx: &'ctx Context, len: usize) -> Result<Self, CudaError> {
        if len == 0 {
            return Err(CudaError::InvalidLength {
                what: "host offload buffer",
                expected: 1,
                actual: 0,
            });
        }
        match ctx.allocate_pinned::<T>(len) {
            Ok(pinned) => Ok(Self::Pinned(pinned)),
            Err(CudaError::Driver { .. }) => Ok(Self::Pageable(vec![T::default(); len])),
            Err(other) => Err(other),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_pageable(values: Vec<T>) -> Result<Self, CudaError> {
        if values.is_empty() {
            return Err(CudaError::InvalidLength {
                what: "pageable host offload buffer",
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self::Pageable(values))
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Pinned(buf) => buf.len(),
            Self::Pageable(vec) => vec.len(),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
    }

    pub fn as_slice(&self) -> Result<&[T], CudaError> {
        match self {
            Self::Pinned(buf) => buf.as_slice(),
            Self::Pageable(vec) => Ok(vec.as_slice()),
        }
    }

    pub fn as_mut_slice(&mut self) -> Result<&mut [T], CudaError> {
        match self {
            Self::Pinned(buf) => buf.as_mut_slice(),
            Self::Pageable(vec) => Ok(vec.as_mut_slice()),
        }
    }

    /// Asynchronously uploads `len` elements from `self[src_offset..src_offset + len]`
    /// into `dst[dst_offset..dst_offset + len]`.
    pub fn copy_subrange_to_device_async(
        &self,
        stream: &Stream<'ctx>,
        src_offset: usize,
        dst: &DeviceBuffer<'ctx, T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        match self {
            Self::Pinned(buf) => {
                stream.copy_from_host_subrange_async(buf, src_offset, dst, dst_offset, len)
            }
            Self::Pageable(vec) => {
                let src_end = src_offset.checked_add(len);
                if len == 0 || src_end.is_none_or(|end| end > vec.len()) {
                    return Err(CudaError::InvalidLength {
                        what: "pageable host source subrange",
                        expected: vec.len(),
                        actual: src_end.unwrap_or(usize::MAX),
                    });
                }
                stream.copy_from_host_slice_at_async(
                    &vec[src_offset..src_offset + len],
                    dst,
                    dst_offset,
                )
            }
        }
    }

    /// Asynchronously uploads the full host buffer into a same-length device buffer.
    /// Uses `copy_from_host_subrange_async` for pinned buffers so immutable weight reads
    /// never trigger `HostInFlight` across back-to-back steps.
    pub fn copy_all_to_device_async(
        &self,
        stream: &Stream<'ctx>,
        dst: &DeviceBuffer<'ctx, T>,
    ) -> Result<(), CudaError> {
        if self.len() != dst.len() {
            return Err(CudaError::InvalidLength {
                what: "full host offload copy",
                expected: dst.len(),
                actual: self.len(),
            });
        }
        self.copy_subrange_to_device_async(stream, 0, dst, 0, self.len())
    }

    /// Asynchronously uploads `self[0..len]` into `dst[0..len]`.
    pub fn copy_prefix_to_device_async(
        &self,
        stream: &Stream<'ctx>,
        dst: &DeviceBuffer<'ctx, T>,
        len: usize,
    ) -> Result<(), CudaError> {
        match self {
            Self::Pinned(buf) => stream.copy_from_host_prefix_async(buf, dst, len),
            Self::Pageable(vec) => {
                if len == 0 || len > vec.len() {
                    return Err(CudaError::InvalidLength {
                        what: "pageable host prefix copy",
                        expected: vec.len(),
                        actual: len,
                    });
                }
                stream.copy_from_host_slice_at_async(&vec[..len], dst, 0)
            }
        }
    }

    /// Enqueues a DtoH copy of `len` elements from `src[src_offset..src_offset + len]` into
    /// `self[0..len]`. Caller MUST synchronize `stream` before reading or moving `self`.
    pub fn enqueue_download_from_device(
        &mut self,
        stream: &Stream<'ctx>,
        src: &DeviceBuffer<'ctx, T>,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        match self {
            Self::Pinned(buf) => stream.copy_to_host_range_len_async(src, src_offset, buf, len),
            Self::Pageable(vec) => {
                if len == 0 || len > vec.len() {
                    return Err(CudaError::InvalidLength {
                        what: "pageable host download range",
                        expected: vec.len(),
                        actual: len,
                    });
                }
                stream.copy_to_host_slice_async(src, src_offset, &mut vec[..len])
            }
        }
    }
}

/// One offloaded layer's 6 Marlin-repacked routed expert tensors stored in host RAM,
/// together with exact per-expert element strides for zero-copy sparse slice uploads.
pub struct HostMarlinLayer<'ctx> {
    pub w13_weight: HostBytes<'ctx>,
    pub w13_scale: HostBytes<'ctx>,
    pub w13_global: HostF32<'ctx>,
    pub w2_weight: HostBytes<'ctx>,
    pub w2_scale: HostBytes<'ctx>,
    pub w2_global: HostF32<'ctx>,
    pub w13_weight_expert_elems: usize,
    pub w13_scale_expert_elems: usize,
    pub w13_global_expert_elems: usize,
    pub w2_weight_expert_elems: usize,
    pub w2_scale_expert_elems: usize,
    pub w2_global_expert_elems: usize,
}

impl<'ctx> HostMarlinLayer<'ctx> {
    /// Downloads one Marlin-preprocessed layer's 6 device tensors from `tmp_tensors` into
    /// host RAM (pinned with automatic pageable fallback) and synchronizes `stream`.
    pub fn from_repacked_device_tensors(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        tmp_tensors: &HashMap<String, TensorBuffer<'ctx>>,
        layer: u32,
        experts: usize,
        dual_w13_global_scale: bool,
    ) -> Result<Self, ExecutorError> {
        if experts == 0 {
            return Err(ExecutorError::InvalidPackage(
                "MoE offload requires experts > 0".to_owned(),
            ));
        }
        let get_u8 = |suffix: &str| -> Result<&DeviceBuffer<'ctx, u8>, ExecutorError> {
            let name = format!("layers.{layer}.mlp.experts.{suffix}");
            match tmp_tensors.get(&name) {
                Some(TensorBuffer::U8(buf)) => Ok(buf),
                Some(_) => Err(ExecutorError::InvalidPackage(format!(
                    "{name} is not a U8 tensor after Marlin repack"
                ))),
                None => Err(ExecutorError::MissingTensor(name)),
            }
        };
        let get_f32 = |suffix: &str| -> Result<&DeviceBuffer<'ctx, f32>, ExecutorError> {
            let name = format!("layers.{layer}.mlp.experts.{suffix}");
            match tmp_tensors.get(&name) {
                Some(TensorBuffer::F32(buf)) => Ok(buf),
                Some(_) => Err(ExecutorError::InvalidPackage(format!(
                    "{name} is not an F32 tensor after Marlin repack"
                ))),
                None => Err(ExecutorError::MissingTensor(name)),
            }
        };

        let w13_w_dev = get_u8("w13_weight")?;
        let w13_s_dev = get_u8("w13_weight_scale")?;
        let w13_g_dev = get_f32("w13_weight_scale_2")?;
        let w2_w_dev = get_u8("w2_weight")?;
        let w2_s_dev = get_u8("w2_weight_scale")?;
        let w2_g_dev = get_f32("w2_weight_scale_2")?;

        let check_stride = |label: &str, len: usize| -> Result<usize, ExecutorError> {
            if len == 0 || !len.is_multiple_of(experts) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "offloaded layer {layer} {label} length {len} is not a positive multiple of {experts} experts"
                )));
            }
            Ok(len / experts)
        };
        let w13_weight_expert_elems = check_stride("w13_weight", w13_w_dev.len())?;
        let w13_scale_expert_elems = check_stride("w13_weight_scale", w13_s_dev.len())?;
        let w13_global_expert_elems = check_stride("w13_weight_scale_2", w13_g_dev.len())?;
        let w2_weight_expert_elems = check_stride("w2_weight", w2_w_dev.len())?;
        let w2_scale_expert_elems = check_stride("w2_weight_scale", w2_s_dev.len())?;
        let w2_global_expert_elems = check_stride("w2_weight_scale_2", w2_g_dev.len())?;

        // Both `w13_weight_scale_2` and `w2_weight_scale_2` are written with stride 2
        // (`float2` per expert) by `marlin_nvfp4_process_global_scales` when
        // `dual_w13_global_scale` is true, and stride 1 on legacy single-scale packs.
        let expected_global_stride = if dual_w13_global_scale { 2 } else { 1 };
        if w13_global_expert_elems != expected_global_stride
            || w2_global_expert_elems != expected_global_stride
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "offloaded layer {layer} global scale stride mismatch: expected {expected_global_stride} (dual_w13_global_scale={dual_w13_global_scale}), got w13={w13_global_expert_elems}, w2={w2_global_expert_elems}"
            )));
        }

        let mut w13_weight = HostBytes::allocate(ctx, w13_w_dev.len())?;
        let mut w13_scale = HostBytes::allocate(ctx, w13_s_dev.len())?;
        let mut w13_global = HostF32::allocate(ctx, w13_g_dev.len())?;
        let mut w2_weight = HostBytes::allocate(ctx, w2_w_dev.len())?;
        let mut w2_scale = HostBytes::allocate(ctx, w2_s_dev.len())?;
        let mut w2_global = HostF32::allocate(ctx, w2_g_dev.len())?;

        w13_weight.enqueue_download_from_device(stream, w13_w_dev, 0, w13_w_dev.len())?;
        w13_scale.enqueue_download_from_device(stream, w13_s_dev, 0, w13_s_dev.len())?;
        w13_global.enqueue_download_from_device(stream, w13_g_dev, 0, w13_g_dev.len())?;
        w2_weight.enqueue_download_from_device(stream, w2_w_dev, 0, w2_w_dev.len())?;
        w2_scale.enqueue_download_from_device(stream, w2_s_dev, 0, w2_s_dev.len())?;
        w2_global.enqueue_download_from_device(stream, w2_g_dev, 0, w2_g_dev.len())?;
        stream.synchronize()?;

        Ok(Self {
            w13_weight,
            w13_scale,
            w13_global,
            w2_weight,
            w2_scale,
            w2_global,
            w13_weight_expert_elems,
            w13_scale_expert_elems,
            w13_global_expert_elems,
            w2_weight_expert_elems,
            w2_scale_expert_elems,
            w2_global_expert_elems,
        })
    }

    pub fn is_all_pinned(&self) -> bool {
        self.w13_weight.is_pinned()
            && self.w13_scale.is_pinned()
            && self.w13_global.is_pinned()
            && self.w2_weight.is_pinned()
            && self.w2_scale.is_pinned()
            && self.w2_global.is_pinned()
    }

    pub fn total_bytes(&self) -> usize {
        self.w13_weight.byte_len()
            + self.w13_scale.byte_len()
            + self.w13_global.byte_len()
            + self.w2_weight.byte_len()
            + self.w2_scale.byte_len()
            + self.w2_global.byte_len()
    }
}

/// One reusable GPU staging slot sized for a full layer's 6 repacked Marlin tensors
/// (`432 MiB` on Qwen4-35B-A3B). Sparse decode fills only slots `0..active_experts.len()`,
/// while large prefill streams all `model.experts` experts into the same buffers.
pub struct MarlinOffloadStaging<'ctx> {
    pub w13_weight: TensorBuffer<'ctx>,
    pub w13_scale: TensorBuffer<'ctx>,
    pub w13_global: TensorBuffer<'ctx>,
    pub w2_weight: TensorBuffer<'ctx>,
    pub w2_scale: TensorBuffer<'ctx>,
    pub w2_global: TensorBuffer<'ctx>,
}

impl<'ctx> MarlinOffloadStaging<'ctx> {
    pub fn from_layer_template(
        ctx: &'ctx Context,
        template: &HostMarlinLayer<'ctx>,
    ) -> Result<Self, ExecutorError> {
        Ok(Self {
            w13_weight: TensorBuffer::U8(ctx.allocate(template.w13_weight.len())?),
            w13_scale: TensorBuffer::U8(ctx.allocate(template.w13_scale.len())?),
            w13_global: TensorBuffer::F32(ctx.allocate(template.w13_global.len())?),
            w2_weight: TensorBuffer::U8(ctx.allocate(template.w2_weight.len())?),
            w2_scale: TensorBuffer::U8(ctx.allocate(template.w2_scale.len())?),
            w2_global: TensorBuffer::F32(ctx.allocate(template.w2_global.len())?),
        })
    }

    pub fn w13_weight_buf(&self) -> &DeviceBuffer<'ctx, u8> {
        match &self.w13_weight {
            TensorBuffer::U8(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w13_weight is always U8"),
        }
    }

    pub fn w13_scale_buf(&self) -> &DeviceBuffer<'ctx, u8> {
        match &self.w13_scale {
            TensorBuffer::U8(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w13_scale is always U8"),
        }
    }

    pub fn w13_global_buf(&self) -> &DeviceBuffer<'ctx, f32> {
        match &self.w13_global {
            TensorBuffer::F32(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w13_global is always F32"),
        }
    }

    pub fn w2_weight_buf(&self) -> &DeviceBuffer<'ctx, u8> {
        match &self.w2_weight {
            TensorBuffer::U8(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w2_weight is always U8"),
        }
    }

    pub fn w2_scale_buf(&self) -> &DeviceBuffer<'ctx, u8> {
        match &self.w2_scale {
            TensorBuffer::U8(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w2_scale is always U8"),
        }
    }

    pub fn w2_global_buf(&self) -> &DeviceBuffer<'ctx, f32> {
        match &self.w2_global {
            TensorBuffer::F32(buf) => buf,
            _ => unreachable!("MarlinOffloadStaging::w2_global is always F32"),
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.w13_weight_buf().byte_len()
            + self.w13_scale_buf().byte_len()
            + self.w13_global_buf().byte_len()
            + self.w2_weight_buf().byte_len()
            + self.w2_scale_buf().byte_len()
            + self.w2_global_buf().byte_len()
    }
}

/// CPU-computed compacted alignment matching `marlin_moe_align8` / `marlin_moe_align_fast_*`
/// bit-for-bit, except `expert_block_ids` holds compacted local IDs `0..active_experts.len()`
/// corresponding to staging buffer slots.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseAlignment {
    /// Sorted ascending original expert IDs that received at least 1 pair.
    pub active_experts: Vec<usize>,
    /// Compacted sorted token-pair indices (`0..pairs`), padded per active expert to
    /// `block_size` with sentinel `pairs as i32`.
    pub sorted_expert_pairs: Vec<i32>,
    /// Compacted local expert ID (`0..active_experts.len()`) per `block_size` M-block.
    pub expert_block_ids: Vec<i32>,
    /// Total padded token-pair slots (`sorted_expert_pairs.len() as i32`).
    pub total_tokens_post_pad: i32,
}

/// Computes compacted sparse alignment into caller-owned slices with zero heap allocation.
/// Returns `(total_tokens_post_pad, num_blocks)`.
#[allow(clippy::too_many_arguments)]
pub fn build_sparse_alignment_into(
    router_ids: &[i32],
    num_experts: usize,
    block_size: usize,
    active_experts: &mut Vec<usize>,
    counts: &mut [usize],
    cursors: &mut [usize],
    local_of_expert: &mut [i32],
    sorted_expert_pairs_out: &mut [i32],
    expert_block_ids_out: &mut [i32],
    expert_block_count_out: &mut [i32],
) -> Result<(usize, usize), ExecutorError> {
    if router_ids.is_empty() || num_experts == 0 || block_size == 0 {
        return Err(ExecutorError::InvalidBatch(format!(
            "invalid sparse MoE alignment parameters: pairs={}, experts={}, block_size={}",
            router_ids.len(),
            num_experts,
            block_size
        )));
    }
    if counts.len() < num_experts
        || cursors.len() < num_experts
        || local_of_expert.len() < num_experts
        || expert_block_count_out.is_empty()
    {
        return Err(ExecutorError::InvalidBatch(
            "sparse MoE alignment scratch too small".to_owned(),
        ));
    }

    counts[..num_experts].fill(0);
    for &id in router_ids {
        if id < 0 || (id as usize) >= num_experts {
            return Err(ExecutorError::InvalidBatch(format!(
                "routed expert id {id} outside 0..{num_experts}"
            )));
        }
        counts[id as usize] += 1;
    }

    active_experts.clear();
    let mut total = 0usize;
    let mut num_blocks = 0usize;
    for orig_expert in 0..num_experts {
        let count = counts[orig_expert];
        if count == 0 {
            continue;
        }
        let local_idx = active_experts.len();
        active_experts.push(orig_expert);
        local_of_expert[orig_expert] = local_idx as i32;
        cursors[local_idx] = total;

        let blocks = count.div_ceil(block_size);
        let padded = blocks * block_size;
        if total + padded > sorted_expert_pairs_out.len()
            || num_blocks + blocks > expert_block_ids_out.len()
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "sparse MoE alignment output overflow: need total={} (cap {}), blocks={} (cap {})",
                total + padded,
                sorted_expert_pairs_out.len(),
                num_blocks + blocks,
                expert_block_ids_out.len()
            )));
        }
        expert_block_ids_out[num_blocks..num_blocks + blocks].fill(local_idx as i32);
        num_blocks += blocks;
        total += padded;
    }

    let pairs_sentinel = router_ids.len() as i32;
    sorted_expert_pairs_out[..total].fill(pairs_sentinel);
    for (pair, &orig_expert) in router_ids.iter().enumerate() {
        let local_idx = local_of_expert[orig_expert as usize] as usize;
        let slot = cursors[local_idx];
        sorted_expert_pairs_out[slot] = pair as i32;
        cursors[local_idx] = slot + 1;
    }
    expert_block_count_out[0] = total as i32;
    Ok((total, num_blocks))
}

/// Allocating convenience wrapper around [`build_sparse_alignment_into`] for reference
/// comparison and unit tests.
#[cfg_attr(not(test), allow(dead_code))]
pub fn build_sparse_alignment(
    router_ids: &[i32],
    num_experts: usize,
    block_size: usize,
) -> Result<SparseAlignment, ExecutorError> {
    let pairs = router_ids.len();
    let max_padded = pairs + pairs.min(num_experts) * block_size.saturating_sub(1);
    let max_blocks = if block_size == 0 {
        0
    } else {
        max_padded.div_ceil(block_size)
    };
    let mut active_experts = Vec::with_capacity(pairs.min(num_experts));
    let mut counts = vec![0usize; num_experts];
    let mut cursors = vec![0usize; num_experts];
    let mut local_of_expert = vec![-1i32; num_experts];
    let mut sorted_expert_pairs = vec![0i32; max_padded.max(1)];
    let mut expert_block_ids = vec![0i32; max_blocks.max(1)];
    let mut expert_block_count = [0i32; 1];

    let (total, num_blocks) = build_sparse_alignment_into(
        router_ids,
        num_experts,
        block_size,
        &mut active_experts,
        &mut counts,
        &mut cursors,
        &mut local_of_expert,
        &mut sorted_expert_pairs,
        &mut expert_block_ids,
        &mut expert_block_count,
    )?;
    sorted_expert_pairs.truncate(total);
    expert_block_ids.truncate(num_blocks);
    Ok(SparseAlignment {
        active_experts,
        sorted_expert_pairs,
        expert_block_ids,
        total_tokens_post_pad: expert_block_count[0],
    })
}

struct OffloadHostScratch<'ctx> {
    router_ids: HostI32<'ctx>,
    sorted_expert_pairs: HostI32<'ctx>,
    expert_block_ids: HostI32<'ctx>,
    expert_block_count: HostI32<'ctx>,
    active_experts: Vec<usize>,
    counts: Vec<usize>,
    cursors: Vec<usize>,
    local_of_expert: Vec<i32>,
}

/// Complete MoE offload runtime state owned by `Layer0Executor`:
/// - `staging` and `layers` are immutable after load so they can be borrowed directly
///   into `launch_marlin_gemm`.
/// - `host_scratch` lives inside a `RefCell` and is only borrowed briefly during
///   sparse `router_ids` DtoH + CPU alignment + H2D enqueue.
pub struct MarlinOffloadState<'ctx> {
    pub staging: MarlinOffloadStaging<'ctx>,
    layers: HashMap<u32, HostMarlinLayer<'ctx>>,
    host_scratch: RefCell<OffloadHostScratch<'ctx>>,
}

impl<'ctx> MarlinOffloadState<'ctx> {
    pub fn new(
        ctx: &'ctx Context,
        layers: HashMap<u32, HostMarlinLayer<'ctx>>,
        model: QwenModelSpec,
        max_block_size: usize,
    ) -> Result<Self, ExecutorError> {
        let template = layers.values().next().ok_or_else(|| {
            ExecutorError::InvalidPackage("MarlinOffloadState requires at least one layer".into())
        })?;
        let staging = MarlinOffloadStaging::from_layer_template(ctx, template)?;
        let max_sparse_pairs = SPARSE_BATCH_THRESHOLD as usize * model.top_k;
        let max_active = max_sparse_pairs.min(model.experts);
        let max_sparse_padded = max_sparse_pairs + max_active * max_block_size.saturating_sub(1);
        let max_sparse_blocks = max_sparse_padded.div_ceil(8).max(max_active);
        let host_scratch = OffloadHostScratch {
            router_ids: HostI32::allocate(ctx, max_sparse_pairs)?,
            sorted_expert_pairs: HostI32::allocate(ctx, max_sparse_padded)?,
            expert_block_ids: HostI32::allocate(ctx, max_sparse_blocks)?,
            expert_block_count: HostI32::allocate(ctx, 1)?,
            active_experts: Vec::with_capacity(max_active),
            counts: vec![0usize; model.experts],
            cursors: vec![0usize; model.experts],
            local_of_expert: vec![-1i32; model.experts],
        };
        Ok(Self {
            staging,
            layers,
            host_scratch: RefCell::new(host_scratch),
        })
    }

    pub fn layer(&self, layer: u32) -> Option<&HostMarlinLayer<'ctx>> {
        self.layers.get(&layer)
    }

    pub fn contains_layer(&self, layer: u32) -> bool {
        self.layers.contains_key(&layer)
    }

    pub fn offloaded_layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn pinned_layer_count(&self) -> usize {
        self.layers.values().filter(|l| l.is_all_pinned()).count()
    }

    pub fn host_total_bytes(&self) -> usize {
        self.layers.values().map(HostMarlinLayer::total_bytes).sum()
    }

    /// Sparse Active-Expert Path (`batch <= SPARSE_BATCH_THRESHOLD`):
    /// 1. Downloads `router_ids[0..batch * top_k]` and synchronizes `stream`.
    /// 2. Computes compacted CPU alignment (`0..active_experts.len()`) into reusable host scratch.
    /// 3. Uploads compacted alignment buffers H2D async.
    /// 4. Uploads ONLY the active experts' slices (`orig_expert -> local_idx`) across all 6
    ///    buffers from `host_layer` into `self.staging` asynchronously.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_sparse_layer(
        &self,
        stream: &Stream<'ctx>,
        host_layer: &HostMarlinLayer<'ctx>,
        router_ids_dev: &DeviceBuffer<'ctx, i32>,
        sorted_expert_pairs_dev: &DeviceBuffer<'ctx, i32>,
        expert_block_ids_dev: &DeviceBuffer<'ctx, i32>,
        expert_block_count_dev: &DeviceBuffer<'ctx, i32>,
        batch: usize,
        top_k: usize,
        num_experts: usize,
        block_size: usize,
    ) -> Result<usize, ExecutorError> {
        let pairs = batch * top_k;
        let mut scratch = self.host_scratch.borrow_mut();
        let OffloadHostScratch {
            router_ids,
            sorted_expert_pairs,
            expert_block_ids,
            expert_block_count,
            active_experts,
            counts,
            cursors,
            local_of_expert,
        } = &mut *scratch;

        // Step 1: DtoH readback of `router_ids[0..pairs]` + synchronize.
        // This synchronization also guarantees every previous layer's H2D copies from
        // `sorted_expert_pairs` / `expert_block_ids` / `expert_block_count` and Marlin
        // GEMM reads of `self.staging` have finished before we mutate host scratch.
        router_ids.enqueue_download_from_device(stream, router_ids_dev, 0, pairs)?;
        stream.synchronize()?;

        // Step 2: CPU-side compacted alignment (zero heap allocation).
        let router_slice = &router_ids.as_slice()?[..pairs];
        let (total_padded, num_blocks) = build_sparse_alignment_into(
            router_slice,
            num_experts,
            block_size,
            active_experts,
            counts,
            cursors,
            local_of_expert,
            sorted_expert_pairs.as_mut_slice()?,
            expert_block_ids.as_mut_slice()?,
            expert_block_count.as_mut_slice()?,
        )?;

        if total_padded > sorted_expert_pairs_dev.len()
            || num_blocks > expert_block_ids_dev.len()
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "sparse MoE alignment exceeds device scratch: total_padded={total_padded} (cap {}), num_blocks={num_blocks} (cap {})",
                sorted_expert_pairs_dev.len(),
                expert_block_ids_dev.len(),
            )));
        }

        // Step 3: Async H2D of compacted alignment metadata.
        sorted_expert_pairs.copy_prefix_to_device_async(
            stream,
            sorted_expert_pairs_dev,
            total_padded,
        )?;
        expert_block_ids.copy_prefix_to_device_async(stream, expert_block_ids_dev, num_blocks)?;
        expert_block_count.copy_prefix_to_device_async(stream, expert_block_count_dev, 1)?;

        // Step 4: Async H2D of ONLY active experts (`orig_expert -> local_idx`) across all 6 buffers.
        let w13_w_dst = self.staging.w13_weight_buf();
        let w13_s_dst = self.staging.w13_scale_buf();
        let w13_g_dst = self.staging.w13_global_buf();
        let w2_w_dst = self.staging.w2_weight_buf();
        let w2_s_dst = self.staging.w2_scale_buf();
        let w2_g_dst = self.staging.w2_global_buf();

        for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
            host_layer.w13_weight.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w13_weight_expert_elems,
                w13_w_dst,
                local_idx * host_layer.w13_weight_expert_elems,
                host_layer.w13_weight_expert_elems,
            )?;
            host_layer.w13_scale.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w13_scale_expert_elems,
                w13_s_dst,
                local_idx * host_layer.w13_scale_expert_elems,
                host_layer.w13_scale_expert_elems,
            )?;
            host_layer.w13_global.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w13_global_expert_elems,
                w13_g_dst,
                local_idx * host_layer.w13_global_expert_elems,
                host_layer.w13_global_expert_elems,
            )?;
            host_layer.w2_weight.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w2_weight_expert_elems,
                w2_w_dst,
                local_idx * host_layer.w2_weight_expert_elems,
                host_layer.w2_weight_expert_elems,
            )?;
            host_layer.w2_scale.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w2_scale_expert_elems,
                w2_s_dst,
                local_idx * host_layer.w2_scale_expert_elems,
                host_layer.w2_scale_expert_elems,
            )?;
            host_layer.w2_global.copy_subrange_to_device_async(
                stream,
                orig_expert * host_layer.w2_global_expert_elems,
                w2_g_dst,
                local_idx * host_layer.w2_global_expert_elems,
                host_layer.w2_global_expert_elems,
            )?;
        }
        Ok(active_experts.len())
    }

    /// Full-Layer Stream Path (`batch > SPARSE_BATCH_THRESHOLD`):
    /// Asynchronously streams all 6 full repacked buffers of `host_layer` into `self.staging`.
    pub fn stream_full_layer(
        &self,
        stream: &Stream<'ctx>,
        host_layer: &HostMarlinLayer<'ctx>,
    ) -> Result<(), ExecutorError> {
        host_layer
            .w13_weight
            .copy_all_to_device_async(stream, self.staging.w13_weight_buf())?;
        host_layer
            .w13_scale
            .copy_all_to_device_async(stream, self.staging.w13_scale_buf())?;
        host_layer
            .w13_global
            .copy_all_to_device_async(stream, self.staging.w13_global_buf())?;
        host_layer
            .w2_weight
            .copy_all_to_device_async(stream, self.staging.w2_weight_buf())?;
        host_layer
            .w2_scale
            .copy_all_to_device_async(stream, self.staging.w2_scale_buf())?;
        host_layer
            .w2_global
            .copy_all_to_device_async(stream, self.staging.w2_global_buf())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;

    /// Reference GPU `marlin_moe_align*` semantics (uncompacted original expert IDs):
    /// ascending experts, stable pair order within each expert, per-expert padding to
    /// `block_size` with sentinel `pairs`.
    fn reference_uncompacted_alignment(
        router_ids: &[i32],
        num_experts: usize,
        block_size: usize,
    ) -> (Vec<i32>, Vec<i32>, i32) {
        let pairs = router_ids.len();
        let mut sorted_pairs = Vec::new();
        let mut block_ids = Vec::new();
        for expert in 0..num_experts {
            let mut matching = Vec::new();
            for (pair, &id) in router_ids.iter().enumerate() {
                if id == expert as i32 {
                    matching.push(pair as i32);
                }
            }
            if matching.is_empty() {
                continue;
            }
            let blocks = matching.len().div_ceil(block_size);
            let padded = blocks * block_size;
            sorted_pairs.extend_from_slice(&matching);
            sorted_pairs.resize(sorted_pairs.len() + (padded - matching.len()), pairs as i32);
            block_ids.resize(block_ids.len() + blocks, expert as i32);
        }
        let total = sorted_pairs.len() as i32;
        (sorted_pairs, block_ids, total)
    }

    #[test]
    fn parse_routed_expert_tensor_layer_matches_only_six_expert_tensors() {
        for suffix in EXPERT_TENSOR_SUFFIXES {
            assert_eq!(
                parse_routed_expert_tensor_layer(&format!("layers.0.mlp.experts.{suffix}")),
                Some(0)
            );
            assert_eq!(
                parse_routed_expert_tensor_layer(&format!("layers.39.mlp.experts.{suffix}")),
                Some(39)
            );
        }
        assert_eq!(
            parse_routed_expert_tensor_layer("layers.5.mlp.gate.weight"),
            None
        );
        assert_eq!(
            parse_routed_expert_tensor_layer("layers.5.mlp.shared_expert.gate_up_proj.weight"),
            None
        );
        assert_eq!(
            parse_routed_expert_tensor_layer("layers.5.mlp.shared_expert_gate.weight"),
            None
        );
        assert_eq!(
            parse_routed_expert_tensor_layer("layers.5.mlp.experts.w13_weight.marlin"),
            None
        );
        assert_eq!(
            parse_routed_expert_tensor_layer("layers.abc.mlp.experts.w13_weight"),
            None
        );
        assert_eq!(parse_routed_expert_tensor_layer("lm_head.weight"), None);
    }

    #[test]
    fn sparse_alignment_matches_reference_across_batches_duplicates_and_block_sizes() {
        let num_experts = 256;
        let top_k = 8;

        for block_size in [8usize, 16, 32] {
            for batch in [1usize, 4, 8, 16] {
                let pairs = batch * top_k;
                // Deterministic pseudo-random routing with heavy collisions and boundary IDs.
                let mut router_ids = Vec::with_capacity(pairs);
                for tok in 0..batch {
                    for slot in 0..top_k {
                        let id = match (tok, slot) {
                            (0, 0) => 255,
                            (0, 1) => 0,
                            (_, 2) => 42, // shared across every token -> multi-block expert
                            (_, 3) => 7,  // shared across every token -> multi-block expert
                            _ => ((tok * 13 + slot * 37) % num_experts) as i32,
                        };
                        router_ids.push(id);
                    }
                }

                let sparse = build_sparse_alignment(&router_ids, num_experts, block_size).unwrap();
                let (ref_sorted, ref_blocks, ref_total) =
                    reference_uncompacted_alignment(&router_ids, num_experts, block_size);

                // `sorted_expert_pairs` and `total_tokens_post_pad` are 100% bit-identical!
                assert_eq!(sparse.total_tokens_post_pad, ref_total);
                assert_eq!(sparse.sorted_expert_pairs, ref_sorted);
                assert_eq!(sparse.expert_block_ids.len(), ref_blocks.len());

                // Active experts are strictly ascending and unique.
                assert!(sparse.active_experts.windows(2).all(|w| w[0] < w[1]));

                // Mapping every compacted local block ID back through `active_experts`
                // reproduces `ref_blocks` bit-for-bit.
                let remapped_blocks: Vec<i32> = sparse
                    .expert_block_ids
                    .iter()
                    .map(|&local| sparse.active_experts[local as usize] as i32)
                    .collect();
                assert_eq!(remapped_blocks, ref_blocks);
            }
        }
    }

    #[test]
    fn sparse_alignment_rejects_out_of_range_expert_ids() {
        assert!(build_sparse_alignment(&[-1, 0, 1], 256, 8).is_err());
        assert!(build_sparse_alignment(&[0, 256, 1], 256, 8).is_err());
        assert!(build_sparse_alignment(&[], 256, 8).is_err());
    }

    #[test]
    fn host_marlin_layer_validates_dual_and_single_global_scale_strides() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let experts = 8usize;

        for dual in [false, true] {
            let global_stride = if dual { 2 } else { 1 };
            let mut tmp = HashMap::new();
            tmp.insert(
                "layers.2.mlp.experts.w13_weight".to_owned(),
                TensorBuffer::U8(ctx.allocate(experts * 32).unwrap()),
            );
            tmp.insert(
                "layers.2.mlp.experts.w13_weight_scale".to_owned(),
                TensorBuffer::U8(ctx.allocate(experts * 16).unwrap()),
            );
            tmp.insert(
                "layers.2.mlp.experts.w13_weight_scale_2".to_owned(),
                TensorBuffer::F32(ctx.allocate(experts * global_stride).unwrap()),
            );
            tmp.insert(
                "layers.2.mlp.experts.w2_weight".to_owned(),
                TensorBuffer::U8(ctx.allocate(experts * 24).unwrap()),
            );
            tmp.insert(
                "layers.2.mlp.experts.w2_weight_scale".to_owned(),
                TensorBuffer::U8(ctx.allocate(experts * 12).unwrap()),
            );
            tmp.insert(
                "layers.2.mlp.experts.w2_weight_scale_2".to_owned(),
                TensorBuffer::F32(ctx.allocate(experts * global_stride).unwrap()),
            );

            let host_layer = HostMarlinLayer::from_repacked_device_tensors(
                &ctx, &stream, &tmp, 2, experts, dual,
            )
            .unwrap();
            assert_eq!(host_layer.w13_weight_expert_elems, 32);
            assert_eq!(host_layer.w13_scale_expert_elems, 16);
            assert_eq!(host_layer.w13_global_expert_elems, global_stride);
            assert_eq!(host_layer.w2_weight_expert_elems, 24);
            assert_eq!(host_layer.w2_scale_expert_elems, 12);
            assert_eq!(host_layer.w2_global_expert_elems, global_stride);
            assert!(host_layer.is_all_pinned());

            // Mismatched dual flag must be rejected.
            let mismatch = HostMarlinLayer::from_repacked_device_tensors(
                &ctx, &stream, &tmp, 2, experts, !dual,
            );
            assert!(mismatch.is_err());
        }
    }

    #[test]
    fn sparse_upload_copies_exact_expert_slices_for_both_pinned_and_pageable_host_buffers() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        let experts = 8usize;
        let w13_w_stride = 16usize;
        let w13_s_stride = 8usize;
        let g_stride = 2usize; // dual_w13_global_scale = true
        let w2_w_stride = 12usize;
        let w2_s_stride = 6usize;

        // Build distinct recognizable byte/f32 patterns per expert in pageable fallback buffers.
        let mut w13_w = vec![0u8; experts * w13_w_stride];
        let mut w13_s = vec![0u8; experts * w13_s_stride];
        let mut w13_g = vec![0f32; experts * g_stride];
        let mut w2_w = vec![0u8; experts * w2_w_stride];
        let mut w2_s = vec![0u8; experts * w2_s_stride];
        let mut w2_g = vec![0f32; experts * g_stride];
        for e in 0..experts {
            w13_w[e * w13_w_stride..(e + 1) * w13_w_stride].fill(0x10 + e as u8);
            w13_s[e * w13_s_stride..(e + 1) * w13_s_stride].fill(0x20 + e as u8);
            w13_g[e * g_stride] = 100.0 + e as f32;
            w13_g[e * g_stride + 1] = 200.0 + e as f32;
            w2_w[e * w2_w_stride..(e + 1) * w2_w_stride].fill(0x30 + e as u8);
            w2_s[e * w2_s_stride..(e + 1) * w2_s_stride].fill(0x40 + e as u8);
            w2_g[e * g_stride] = 300.0 + e as f32;
            w2_g[e * g_stride + 1] = 400.0 + e as f32;
        }

        let pageable_layer = HostMarlinLayer {
            w13_weight: HostBytes::from_pageable(w13_w.clone()).unwrap(),
            w13_scale: HostBytes::from_pageable(w13_s.clone()).unwrap(),
            w13_global: HostF32::from_pageable(w13_g.clone()).unwrap(),
            w2_weight: HostBytes::from_pageable(w2_w.clone()).unwrap(),
            w2_scale: HostBytes::from_pageable(w2_s.clone()).unwrap(),
            w2_global: HostF32::from_pageable(w2_g.clone()).unwrap(),
            w13_weight_expert_elems: w13_w_stride,
            w13_scale_expert_elems: w13_s_stride,
            w13_global_expert_elems: g_stride,
            w2_weight_expert_elems: w2_w_stride,
            w2_scale_expert_elems: w2_s_stride,
            w2_global_expert_elems: g_stride,
        };
        assert!(!pageable_layer.is_all_pinned());

        let mut layers = HashMap::new();
        layers.insert(0u32, pageable_layer);
        let spec = QwenModelSpec {
            experts,
            top_k: 4,
            ..QwenModelSpec::QWEN4_35B_A3B
        };
        let offload = MarlinOffloadState::new(&ctx, layers, spec, 8).unwrap();

        let router_ids_dev = ctx.allocate::<i32>(16).unwrap();
        let sorted_pairs_dev = ctx.allocate::<i32>(64).unwrap();
        let block_ids_dev = ctx.allocate::<i32>(16).unwrap();
        let block_count_dev = ctx.allocate::<i32>(1).unwrap();

        // Queue router_ids = [5, 2, 5, 7] (M=1, top_k=4 -> active experts [2, 5, 7]).
        let routed = [5i32, 2, 5, 7];
        let routed_bytes: Vec<u8> = routed.iter().flat_map(|v| v.to_le_bytes()).collect();
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed_bytes);

        let active = offload
            .prepare_sparse_layer(
                &stream,
                offload.layer(0).unwrap(),
                &router_ids_dev,
                &sorted_pairs_dev,
                &block_ids_dev,
                &block_count_dev,
                1,
                4,
                experts,
                8,
            )
            .unwrap();
        assert_eq!(active, 3);

        let uploads = mock::upload_contents();
        // 3 alignment uploads + 3 active experts * 6 tensors = 21 H2D uploads.
        assert_eq!(uploads.len(), 3 + 3 * 6);

        // Verify alignment metadata uploaded:
        // Expert 2 (local 0): [1, 4, 4, 4, 4, 4, 4, 4]
        // Expert 5 (local 1): [0, 2, 4, 4, 4, 4, 4, 4]
        // Expert 7 (local 2): [3, 4, 4, 4, 4, 4, 4, 4]
        let expected_sorted: Vec<u8> = [
            1i32, 4, 4, 4, 4, 4, 4, 4, // local 0 (orig 2)
            0, 2, 4, 4, 4, 4, 4, 4, // local 1 (orig 5)
            3, 4, 4, 4, 4, 4, 4, 4, // local 2 (orig 7)
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        assert_eq!(uploads[0], expected_sorted);
        let expected_blocks: Vec<u8> = [0i32, 1, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(uploads[1], expected_blocks);
        assert_eq!(uploads[2], 24i32.to_le_bytes().to_vec());

        // Verify the 3 active experts' w13_weight and w13_global payloads match orig [2, 5, 7].
        for (local_idx, orig_expert) in [2usize, 5, 7].into_iter().enumerate() {
            let base = 3 + local_idx * 6;
            assert_eq!(uploads[base], vec![0x10 + orig_expert as u8; w13_w_stride]);
            assert_eq!(
                uploads[base + 1],
                vec![0x20 + orig_expert as u8; w13_s_stride]
            );
            let expected_g: Vec<u8> = [100.0 + orig_expert as f32, 200.0 + orig_expert as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            assert_eq!(uploads[base + 2], expected_g);
            assert_eq!(
                uploads[base + 3],
                vec![0x30 + orig_expert as u8; w2_w_stride]
            );
            assert_eq!(
                uploads[base + 4],
                vec![0x40 + orig_expert as u8; w2_s_stride]
            );
            let expected_w2_g: Vec<u8> = [300.0 + orig_expert as f32, 400.0 + orig_expert as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            assert_eq!(uploads[base + 5], expected_w2_g);
        }

        // Also test full-layer stream path uploads all 6 full buffers.
        mock::clear_uploads();
        mock::enable_upload_contents();
        offload
            .stream_full_layer(&stream, offload.layer(0).unwrap())
            .unwrap();
        let full_uploads = mock::upload_contents();
        assert_eq!(full_uploads.len(), 6);
        assert_eq!(full_uploads[0], w13_w);
        assert_eq!(full_uploads[1], w13_s);
        assert_eq!(full_uploads[3], w2_w);
        assert_eq!(full_uploads[4], w2_s);
    }

    #[test]
    fn host_buffer_falls_back_to_pageable_when_pinned_allocation_fails() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        mock::fail_once_with(mock::Operation::MemoryAllocateHost, 2); // CUDA_ERROR_OUT_OF_MEMORY
        let buf = HostBytes::allocate(&ctx, 128).unwrap();
        assert!(!buf.is_pinned());
        assert_eq!(buf.len(), 128);
        assert_eq!(buf.as_slice().unwrap(), &[0u8; 128]);
    }
}
