//! 100% lossless, bit-exact Hybrid GPU+RAM MoE expert offload (`--moe-gpu-layers N`) with
//! optional dynamic per-layer hot-expert LRU caching (`--moe-expert-cache-slots C`).
//!
//! Keeps layers `0..N` GPU-resident and stores repacked Marlin NVFP4 routed experts for
//! layers `N..num_layers` in host RAM (pinned memory for full PCIe DMA throughput, with
//! automatic fallback to pageable host vectors when `cuMemAllocHost` fails).
//!
//! At execution time:
//! - **Cached Sparse Path (`batch <= 32`, `--moe-expert-cache-slots C`, `active <= C`)**:
//!   reads `router_ids[0..batch * top_k]` back to host, resolves hits/misses in the
//!   layer's `C`-slot GPU LRU cache (pinning all active hits before evicting any slot),
//!   uploads ONLY miss experts into their assigned cache slots, builds bit-exact block
//!   alignment with `expert_block_ids` carrying each expert's cache slot `0..C`, and runs
//!   unmodified `marlin_moe` / `marlin_moe_fast` GEMM kernels directly on the cache buffer.
//! - **Hybrid Overflow Path (`batch <= 32`, `--moe-expert-cache-slots C`, `active > C`)**:
//!   reads `router_ids[0..batch * top_k]` back to host, pins resident hits in the layer's
//!   LRU cache and copies them D2D (`layer_cache -> staging`), uploads ONLY miss experts H2D
//!   over PCIe into `staging`, then D2D-promotes up to `C - hits` misses (`staging -> cache`)
//!   into disjoint unpinned LRU victim slots, keeping the cache warm across overflow steps.
//! - **Uncached Sparse Active-Expert Path (`batch <= 32`, cache disabled)**:
//!   reads `router_ids[0..batch * top_k]` back to host, compacts the `u` active experts into
//!   slots `0..u-1` of a single reusable GPU staging buffer (`432 MiB` on Qwen4-35B-A3B),
//!   builds bit-exact block alignment using compacted local expert IDs `0..u-1`, and runs the
//!   unmodified `marlin_moe` / `marlin_moe_fast` GEMM kernels directly on the staging buffer.
//! - **Full-Layer Stream Path (`batch > 32`)**: streams all 6 full repacked buffers for
//!   the layer into the reusable GPU staging buffer (leaving any LRU cache undisturbed) and
//!   dispatches normal GPU alignment + Marlin GEMM.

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

/// Reusable GPU buffer set sized for `num_slots` Marlin-repacked routed NVFP4 experts.
/// Full-layer staging uses `num_slots = model.experts` (`432 MiB` on Qwen4-35B-A3B);
/// per-layer LRU caches use `num_slots = capacity` (`54 MiB` at `C = 32`).
pub struct MarlinOffloadStaging<'ctx> {
    pub w13_weight: TensorBuffer<'ctx>,
    pub w13_scale: TensorBuffer<'ctx>,
    pub w13_global: TensorBuffer<'ctx>,
    pub w2_weight: TensorBuffer<'ctx>,
    pub w2_scale: TensorBuffer<'ctx>,
    pub w2_global: TensorBuffer<'ctx>,
}

impl<'ctx> MarlinOffloadStaging<'ctx> {
    /// Exact GPU byte footprint for `num_slots` Marlin-repacked routed NVFP4 experts.
    pub const fn bytes_for_slots(
        model: QwenModelSpec,
        dual_w13_global_scale: bool,
        num_slots: usize,
    ) -> usize {
        let w13_w = num_slots * model.moe_gate_up_n() * (model.hidden_size / 2);
        let w13_s = num_slots * model.moe_gate_up_n() * (model.hidden_size / 16);
        let w2_w = num_slots * model.hidden_size * (model.moe_intermediate / 2);
        let w2_s = num_slots * model.hidden_size * (model.moe_intermediate / 16);
        let global_per_expert = if dual_w13_global_scale { 2 } else { 1 };
        let globals = 2 * num_slots * global_per_expert * std::mem::size_of::<f32>();
        w13_w + w13_s + w2_w + w2_s + globals
    }

    /// Allocates GPU buffers sized for `num_slots` Marlin-repacked routed NVFP4 experts
    /// directly from `model` dimensions (full staging uses `model.experts`; each per-layer
    /// LRU cache uses `capacity`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn allocate_slots(
        ctx: &'ctx Context,
        model: QwenModelSpec,
        dual_w13_global_scale: bool,
        num_slots: usize,
    ) -> Result<Self, ExecutorError> {
        if num_slots == 0 {
            return Err(ExecutorError::InvalidPackage(
                "MarlinOffloadStaging requires num_slots > 0".to_owned(),
            ));
        }
        let w13_w_elems = num_slots * model.moe_gate_up_n() * (model.hidden_size / 2);
        let w13_s_elems = num_slots * model.moe_gate_up_n() * (model.hidden_size / 16);
        let w2_w_elems = num_slots * model.hidden_size * (model.moe_intermediate / 2);
        let w2_s_elems = num_slots * model.hidden_size * (model.moe_intermediate / 16);
        let global_elems = num_slots * if dual_w13_global_scale { 2 } else { 1 };
        Ok(Self {
            w13_weight: TensorBuffer::U8(ctx.allocate(w13_w_elems)?),
            w13_scale: TensorBuffer::U8(ctx.allocate(w13_s_elems)?),
            w13_global: TensorBuffer::F32(ctx.allocate(global_elems)?),
            w2_weight: TensorBuffer::U8(ctx.allocate(w2_w_elems)?),
            w2_scale: TensorBuffer::U8(ctx.allocate(w2_s_elems)?),
            w2_global: TensorBuffer::F32(ctx.allocate(global_elems)?),
        })
    }

    /// Allocates GPU buffers sized for `num_slots` experts using the exact per-expert
    /// element strides of a repacked `HostMarlinLayer` template. Matches `allocate_slots`
    /// byte-for-byte on real models while also honoring compact synthetic test strides.
    pub fn from_layer_template_slots(
        ctx: &'ctx Context,
        template: &HostMarlinLayer<'ctx>,
        num_slots: usize,
    ) -> Result<Self, ExecutorError> {
        if num_slots == 0 {
            return Err(ExecutorError::InvalidPackage(
                "MarlinOffloadStaging requires num_slots > 0".to_owned(),
            ));
        }
        Ok(Self {
            w13_weight: TensorBuffer::U8(
                ctx.allocate(num_slots * template.w13_weight_expert_elems)?,
            ),
            w13_scale: TensorBuffer::U8(
                ctx.allocate(num_slots * template.w13_scale_expert_elems)?,
            ),
            w13_global: TensorBuffer::F32(
                ctx.allocate(num_slots * template.w13_global_expert_elems)?,
            ),
            w2_weight: TensorBuffer::U8(
                ctx.allocate(num_slots * template.w2_weight_expert_elems)?,
            ),
            w2_scale: TensorBuffer::U8(
                ctx.allocate(num_slots * template.w2_scale_expert_elems)?,
            ),
            w2_global: TensorBuffer::F32(
                ctx.allocate(num_slots * template.w2_global_expert_elems)?,
            ),
        })
    }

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

/// Per-layer GPU LRU cache holding `capacity` (`--moe-expert-cache-slots C`) hot
/// Marlin-repacked routed NVFP4 expert slots.
pub struct ExpertCacheLayer<'ctx> {
    pub buffers: MarlinOffloadStaging<'ctx>,
    pub capacity: usize,
}

/// Pure-CPU per-layer LRU replacement state for the dynamic hot-expert GPU cache.
#[derive(Clone, Debug)]
pub struct LayerLruState {
    expert_to_slot: Vec<Option<u16>>,
    slot_to_expert: Vec<Option<u16>>,
    slot_last_used: Vec<u64>,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl LayerLruState {
    pub fn new(num_experts: usize, capacity: usize) -> Result<Self, ExecutorError> {
        if num_experts == 0 || capacity == 0 || capacity >= num_experts {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid expert LRU cache dimensions: capacity={capacity}, num_experts={num_experts}"
            )));
        }
        if num_experts > u16::MAX as usize || capacity >= u16::MAX as usize {
            return Err(ExecutorError::InvalidPackage(format!(
                "expert LRU cache dimensions exceed u16 indexing: capacity={capacity}, num_experts={num_experts}"
            )));
        }
        Ok(Self {
            expert_to_slot: vec![None; num_experts],
            slot_to_expert: vec![None; capacity],
            slot_last_used: vec![0u64; capacity],
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn capacity(&self) -> usize {
        self.slot_to_expert.len()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Resolves one step's active experts into `(slot, orig_expert, is_miss)` tuples in
    /// caller-owned `out` with zero heap allocation on steady-state decode.
    ///
    /// Pass 1 pins every cache hit to the new `clock` BEFORE Pass 2 selects any eviction
    /// victim, guaranteeing no active expert of the current step can ever be evicted by
    /// another active expert of the same step.
    pub fn resolve_step_into(
        &mut self,
        active_experts: &[i32],
        out: &mut Vec<(u16, i32, bool)>,
    ) -> Result<(), ExecutorError> {
        out.clear();
        if active_experts.is_empty() {
            return Ok(());
        }
        let capacity = self.slot_to_expert.len();
        let num_experts = self.expert_to_slot.len();
        if active_experts.len() > capacity {
            return Err(ExecutorError::InvalidBatch(format!(
                "active_experts ({}) exceeds expert cache capacity ({capacity})",
                active_experts.len()
            )));
        }
        for &orig in active_experts {
            if orig < 0 || (orig as usize) >= num_experts {
                return Err(ExecutorError::InvalidBatch(format!(
                    "routed expert id {orig} outside 0..{num_experts}"
                )));
            }
        }

        self.clock += 1;

        // Pass 1 (hits first): pin all currently resident active experts to `self.clock`
        // so Pass 2 can never evict an expert needed by the current step.
        for &orig in active_experts {
            let orig_usize = orig as usize;
            if let Some(slot) = self.expert_to_slot[orig_usize] {
                let slot_usize = slot as usize;
                if self.slot_last_used[slot_usize] < self.clock {
                    self.slot_last_used[slot_usize] = self.clock;
                    self.hits += 1;
                    out.push((slot, orig, false));
                }
            } else {
                out.push((u16::MAX, orig, true));
            }
        }

        // Pass 2 (misses): fill the first empty slot, or evict the LRU slot whose
        // `slot_last_used < self.clock`.
        let mut saw_duplicate_miss = false;
        for entry in out.iter_mut() {
            if !entry.2 {
                continue;
            }
            let orig_usize = entry.1 as usize;
            if self.expert_to_slot[orig_usize].is_some() {
                saw_duplicate_miss = true;
                continue;
            }
            let victim_slot = if let Some(empty) =
                self.slot_to_expert.iter().position(Option::is_none)
            {
                empty
            } else {
                let mut best_slot: Option<usize> = None;
                let mut best_tick = u64::MAX;
                for (s, &last_used) in self.slot_last_used.iter().enumerate() {
                    if last_used < self.clock && last_used < best_tick {
                        best_tick = last_used;
                        best_slot = Some(s);
                    }
                }
                best_slot.ok_or_else(|| {
                    ExecutorError::InvalidBatch(format!(
                        "expert cache has no evictable slot for active_experts={} (capacity={capacity})",
                        active_experts.len()
                    ))
                })?
            };
            if let Some(old_expert) = self.slot_to_expert[victim_slot] {
                self.expert_to_slot[old_expert as usize] = None;
            }
            let slot_u16 = victim_slot as u16;
            self.expert_to_slot[orig_usize] = Some(slot_u16);
            self.slot_to_expert[victim_slot] = Some(orig_usize as u16);
            self.slot_last_used[victim_slot] = self.clock;
            self.misses += 1;
            entry.0 = slot_u16;
        }
        if saw_duplicate_miss {
            out.retain(|entry| entry.0 != u16::MAX);
        }
        Ok(())
    }

    /// Overflow resolution when `active_experts.len() > self.capacity()`:
    /// - Pins every currently resident active expert to `self.clock` (`self.hits += 1`) and
    ///   emits `(Some(cache_slot), orig_expert, None)` so the caller can copy it D2D from
    ///   `layer_cache` into `staging` (avoiding PCIe H2D).
    /// - Records each miss (`self.misses += 1`) as `(None, orig_expert, promote_slot)`.
    ///   Up to `capacity - num_hits` misses are assigned LRU victim slots whose
    ///   `slot_last_used < self.clock` so the caller can D2D-promote them from `staging`
    ///   into `layer_cache` after all hit D2D reads and miss H2D writes complete in FIFO
    ///   stream order.
    /// - Preserves exact `active_experts` order (`local_idx` = position in `out`).
    pub fn resolve_overflow_into(
        &mut self,
        active_experts: &[i32],
        out: &mut Vec<(Option<u16>, i32, Option<u16>)>,
    ) -> Result<(), ExecutorError> {
        out.clear();
        if active_experts.is_empty() {
            return Ok(());
        }
        let num_experts = self.expert_to_slot.len();
        for &orig in active_experts {
            if orig < 0 || (orig as usize) >= num_experts {
                return Err(ExecutorError::InvalidBatch(format!(
                    "routed expert id {orig} outside 0..{num_experts}"
                )));
            }
        }

        self.clock += 1;

        // Pass 1 (hits first): pin all currently resident active experts to `self.clock`
        // so Pass 2 can never select an active hit slot as a promotion victim.
        for &orig in active_experts {
            let orig_usize = orig as usize;
            if let Some(slot) = self.expert_to_slot[orig_usize] {
                let slot_usize = slot as usize;
                if self.slot_last_used[slot_usize] < self.clock {
                    self.slot_last_used[slot_usize] = self.clock;
                    self.hits += 1;
                }
                out.push((Some(slot), orig, None));
            } else {
                if !out.iter().any(|e| e.0.is_none() && e.1 == orig) {
                    self.misses += 1;
                }
                out.push((None, orig, None));
            }
        }

        // Pass 2 (optional promotion of misses into unpinned LRU victim slots):
        for entry in out.iter_mut() {
            if entry.0.is_some() {
                continue;
            }
            let orig_usize = entry.1 as usize;
            if self.expert_to_slot[orig_usize].is_some() {
                continue;
            }
            let victim_slot = if let Some(empty) =
                self.slot_to_expert.iter().position(Option::is_none)
            {
                Some(empty)
            } else {
                let mut best_slot: Option<usize> = None;
                let mut best_tick = u64::MAX;
                for (s, &last_used) in self.slot_last_used.iter().enumerate() {
                    if last_used < self.clock && last_used < best_tick {
                        best_tick = last_used;
                        best_slot = Some(s);
                    }
                }
                best_slot
            };
            let Some(victim_slot) = victim_slot else {
                break;
            };
            if let Some(old_expert) = self.slot_to_expert[victim_slot] {
                self.expert_to_slot[old_expert as usize] = None;
            }
            let slot_u16 = victim_slot as u16;
            self.expert_to_slot[orig_usize] = Some(slot_u16);
            self.slot_to_expert[victim_slot] = Some(orig_usize as u16);
            self.slot_last_used[victim_slot] = self.clock;
            entry.2 = Some(slot_u16);
        }
        Ok(())
    }

    /// Allocating convenience wrapper around [`Self::resolve_step_into`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn resolve_step(
        &mut self,
        active_experts: &[i32],
    ) -> Result<Vec<(u16, i32, bool)>, ExecutorError> {
        let mut out = Vec::with_capacity(active_experts.len());
        self.resolve_step_into(active_experts, &mut out)?;
        Ok(out)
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

/// Counts routed pairs per expert and collects strictly ascending unique active expert IDs
/// into `active_experts` with zero heap allocation after warmup.
fn collect_active_experts(
    router_ids: &[i32],
    num_experts: usize,
    counts: &mut [usize],
    active_experts: &mut Vec<i32>,
) -> Result<(), ExecutorError> {
    if router_ids.is_empty() || num_experts == 0 {
        return Err(ExecutorError::InvalidBatch(format!(
            "invalid sparse MoE alignment parameters: pairs={}, experts={num_experts}",
            router_ids.len()
        )));
    }
    if counts.len() < num_experts {
        return Err(ExecutorError::InvalidBatch(
            "sparse MoE alignment counts scratch too small".to_owned(),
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
    for (orig_expert, &count) in counts[..num_experts].iter().enumerate() {
        if count > 0 {
            active_experts.push(orig_expert as i32);
        }
    }
    Ok(())
}

/// Computes Marlin block alignment into caller-owned slices with zero heap allocation,
/// writing `slot_of_expert[orig_expert]` into `expert_block_ids_out` while preserving
/// deterministic ascending-`orig_expert` block order and stable pair order within each
/// expert (bit-identical to `marlin_moe_align8` / `marlin_moe_align_fast_*` and
/// [`build_sparse_alignment_into`]).
///
/// Used by both uncached sparse offload (`orig_expert -> local_idx 0..u-1`) and cached
/// LRU offload (`orig_expert -> cache_slot 0..C-1`).
/// Returns `(total_tokens_post_pad, num_blocks)`.
#[allow(clippy::too_many_arguments)]
pub fn build_mapped_alignment_into(
    router_ids: &[i32],
    num_experts: usize,
    block_size: usize,
    counts: &[usize],
    active_experts: &[i32],
    slot_of_expert: &[i32],
    cursors: &mut [usize],
    sorted_expert_pairs_out: &mut [i32],
    expert_block_ids_out: &mut [i32],
    expert_block_count_out: &mut [i32],
) -> Result<(usize, usize), ExecutorError> {
    if router_ids.is_empty() || num_experts == 0 || block_size == 0 {
        return Err(ExecutorError::InvalidBatch(format!(
            "invalid mapped MoE alignment parameters: pairs={}, experts={}, block_size={}",
            router_ids.len(),
            num_experts,
            block_size
        )));
    }
    if counts.len() < num_experts
        || slot_of_expert.len() < num_experts
        || cursors.len() < num_experts
        || expert_block_count_out.is_empty()
    {
        return Err(ExecutorError::InvalidBatch(
            "mapped MoE alignment scratch too small".to_owned(),
        ));
    }

    let mut total = 0usize;
    let mut num_blocks = 0usize;
    for &orig_i32 in active_experts {
        if orig_i32 < 0 || (orig_i32 as usize) >= num_experts {
            return Err(ExecutorError::InvalidBatch(format!(
                "active expert id {orig_i32} outside 0..{num_experts}"
            )));
        }
        let orig_expert = orig_i32 as usize;
        let count = counts[orig_expert];
        if count == 0 {
            continue;
        }
        let mapped_slot = slot_of_expert[orig_expert];
        if mapped_slot < 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "missing mapped slot for active expert {orig_expert}"
            )));
        }
        cursors[orig_expert] = total;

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
        expert_block_ids_out[num_blocks..num_blocks + blocks].fill(mapped_slot);
        num_blocks += blocks;
        total += padded;
    }

    let pairs_sentinel = router_ids.len() as i32;
    sorted_expert_pairs_out[..total].fill(pairs_sentinel);
    for (pair, &orig_expert) in router_ids.iter().enumerate() {
        let orig = orig_expert as usize;
        let pos = cursors[orig];
        sorted_expert_pairs_out[pos] = pair as i32;
        cursors[orig] = pos + 1;
    }
    expert_block_count_out[0] = total as i32;
    Ok((total, num_blocks))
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

    let mut active_i32 = Vec::with_capacity(router_ids.len().min(num_experts));
    collect_active_experts(router_ids, num_experts, counts, &mut active_i32)?;
    active_experts.clear();
    for (local_idx, &orig_i32) in active_i32.iter().enumerate() {
        let orig_expert = orig_i32 as usize;
        active_experts.push(orig_expert);
        local_of_expert[orig_expert] = local_idx as i32;
    }

    build_mapped_alignment_into(
        router_ids,
        num_experts,
        block_size,
        counts,
        &active_i32,
        local_of_expert,
        cursors,
        sorted_expert_pairs_out,
        expert_block_ids_out,
        expert_block_count_out,
    )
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

fn upload_expert_to_slot<'ctx>(
    stream: &Stream<'ctx>,
    host_layer: &HostMarlinLayer<'ctx>,
    dst: &MarlinOffloadStaging<'ctx>,
    orig_expert: usize,
    dst_slot: usize,
) -> Result<(), CudaError> {
    host_layer.w13_weight.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w13_weight_expert_elems,
        dst.w13_weight_buf(),
        dst_slot * host_layer.w13_weight_expert_elems,
        host_layer.w13_weight_expert_elems,
    )?;
    host_layer.w13_scale.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w13_scale_expert_elems,
        dst.w13_scale_buf(),
        dst_slot * host_layer.w13_scale_expert_elems,
        host_layer.w13_scale_expert_elems,
    )?;
    host_layer.w13_global.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w13_global_expert_elems,
        dst.w13_global_buf(),
        dst_slot * host_layer.w13_global_expert_elems,
        host_layer.w13_global_expert_elems,
    )?;
    host_layer.w2_weight.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w2_weight_expert_elems,
        dst.w2_weight_buf(),
        dst_slot * host_layer.w2_weight_expert_elems,
        host_layer.w2_weight_expert_elems,
    )?;
    host_layer.w2_scale.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w2_scale_expert_elems,
        dst.w2_scale_buf(),
        dst_slot * host_layer.w2_scale_expert_elems,
        host_layer.w2_scale_expert_elems,
    )?;
    host_layer.w2_global.copy_subrange_to_device_async(
        stream,
        orig_expert * host_layer.w2_global_expert_elems,
        dst.w2_global_buf(),
        dst_slot * host_layer.w2_global_expert_elems,
        host_layer.w2_global_expert_elems,
    )?;
    Ok(())
}

fn copy_expert_slot_d2d<'ctx>(
    stream: &Stream<'ctx>,
    host_layer: &HostMarlinLayer<'ctx>,
    src: &MarlinOffloadStaging<'ctx>,
    src_slot: usize,
    dst: &MarlinOffloadStaging<'ctx>,
    dst_slot: usize,
) -> Result<(), CudaError> {
    stream.copy_device_range(
        src.w13_weight_buf(),
        src_slot * host_layer.w13_weight_expert_elems,
        dst.w13_weight_buf(),
        dst_slot * host_layer.w13_weight_expert_elems,
        host_layer.w13_weight_expert_elems,
    )?;
    stream.copy_device_range(
        src.w13_scale_buf(),
        src_slot * host_layer.w13_scale_expert_elems,
        dst.w13_scale_buf(),
        dst_slot * host_layer.w13_scale_expert_elems,
        host_layer.w13_scale_expert_elems,
    )?;
    stream.copy_device_range(
        src.w13_global_buf(),
        src_slot * host_layer.w13_global_expert_elems,
        dst.w13_global_buf(),
        dst_slot * host_layer.w13_global_expert_elems,
        host_layer.w13_global_expert_elems,
    )?;
    stream.copy_device_range(
        src.w2_weight_buf(),
        src_slot * host_layer.w2_weight_expert_elems,
        dst.w2_weight_buf(),
        dst_slot * host_layer.w2_weight_expert_elems,
        host_layer.w2_weight_expert_elems,
    )?;
    stream.copy_device_range(
        src.w2_scale_buf(),
        src_slot * host_layer.w2_scale_expert_elems,
        dst.w2_scale_buf(),
        dst_slot * host_layer.w2_scale_expert_elems,
        host_layer.w2_scale_expert_elems,
    )?;
    stream.copy_device_range(
        src.w2_global_buf(),
        src_slot * host_layer.w2_global_expert_elems,
        dst.w2_global_buf(),
        dst_slot * host_layer.w2_global_expert_elems,
        host_layer.w2_global_expert_elems,
    )?;
    Ok(())
}

/// Output of [`MarlinOffloadState::prepare_layer_for_step`] telling `launch_marlin_experts`
/// which GPU weight buffers to read and whether alignment was already uploaded from CPU.
pub struct PreparedOffloadLayer<'a, 'ctx> {
    pub weights: &'a MarlinOffloadStaging<'ctx>,
    pub cpu_aligned: bool,
}

struct OffloadHostScratch<'ctx> {
    router_ids: HostI32<'ctx>,
    sorted_expert_pairs: HostI32<'ctx>,
    expert_block_ids: HostI32<'ctx>,
    expert_block_count: HostI32<'ctx>,
    active_experts: Vec<i32>,
    counts: Vec<usize>,
    cursors: Vec<usize>,
    slot_of_expert: Vec<i32>,
    resolved_slots: Vec<(u16, i32, bool)>,
    overflow_slots: Vec<(Option<u16>, i32, Option<u16>)>,
    layer_lrus: HashMap<u32, LayerLruState>,
}

/// Complete MoE offload runtime state owned by `Layer0Executor`:
/// - `staging`, `expert_caches`, and `layers` are immutable after load so weight buffers
///   can be borrowed directly into `launch_marlin_gemms_with_weights`.
/// - `host_scratch` (including per-layer CPU LRU metadata) lives inside a `RefCell` and is
///   only borrowed briefly during sparse `router_ids` DtoH + CPU alignment/LRU + H2D enqueue.
pub struct MarlinOffloadState<'ctx> {
    pub staging: MarlinOffloadStaging<'ctx>,
    layers: HashMap<u32, HostMarlinLayer<'ctx>>,
    expert_caches: HashMap<u32, ExpertCacheLayer<'ctx>>,
    expert_cache_slots: Option<usize>,
    host_scratch: RefCell<OffloadHostScratch<'ctx>>,
}

impl<'ctx> MarlinOffloadState<'ctx> {
    pub fn new(
        ctx: &'ctx Context,
        layers: HashMap<u32, HostMarlinLayer<'ctx>>,
        model: QwenModelSpec,
        max_block_size: usize,
        expert_cache_slots: Option<usize>,
    ) -> Result<Self, ExecutorError> {
        let template = layers.values().next().ok_or_else(|| {
            ExecutorError::InvalidPackage("MarlinOffloadState requires at least one layer".into())
        })?;
        if let Some(c) = expert_cache_slots {
            if c < model.top_k {
                return Err(ExecutorError::Manifest(format!(
                    "--moe-expert-cache-slots {c} must be at least model.top_k ({})",
                    model.top_k
                )));
            }
            if c >= model.experts {
                return Err(ExecutorError::Manifest(format!(
                    "--moe-expert-cache-slots {c} must be less than model.experts ({}) \
                     (use --moe-gpu-layers for fully GPU-resident layers)",
                    model.experts
                )));
            }
        }
        let staging = MarlinOffloadStaging::from_layer_template(ctx, template)?;
        let mut expert_caches = HashMap::new();
        let mut layer_lrus = HashMap::new();
        if let Some(capacity) = expert_cache_slots {
            let mut layer_ids: Vec<u32> = layers.keys().copied().collect();
            layer_ids.sort_unstable();
            expert_caches.reserve(layer_ids.len());
            layer_lrus.reserve(layer_ids.len());
            for layer_id in layer_ids {
                let host_layer = &layers[&layer_id];
                let buffers =
                    MarlinOffloadStaging::from_layer_template_slots(ctx, host_layer, capacity)?;
                expert_caches.insert(layer_id, ExpertCacheLayer { buffers, capacity });
                layer_lrus.insert(layer_id, LayerLruState::new(model.experts, capacity)?);
            }
        }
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
            slot_of_expert: vec![-1i32; model.experts],
            resolved_slots: Vec::with_capacity(expert_cache_slots.unwrap_or(0)),
            overflow_slots: Vec::with_capacity(max_active),
            layer_lrus,
        };
        Ok(Self {
            staging,
            layers,
            expert_caches,
            expert_cache_slots,
            host_scratch: RefCell::new(host_scratch),
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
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

    pub fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache_slots
    }

    pub fn expert_cache_total_bytes(&self) -> usize {
        self.expert_caches
            .values()
            .map(|cache| cache.buffers.total_bytes())
            .sum()
    }

    /// Total `(hits, misses)` accumulated across all cached offloaded layers.
    pub fn cache_stats(&self) -> (u64, u64) {
        let scratch = self.host_scratch.borrow();
        scratch
            .layer_lrus
            .values()
            .fold((0u64, 0u64), |(hits, misses), lru| {
                (hits + lru.hits(), misses + lru.misses())
            })
    }

    /// Prepares one offloaded layer for Marlin MoE GEMM execution and returns which GPU
    /// weight buffer set (`&layer_cache.buffers` or `&self.staging`) to pass directly into
    /// `launch_marlin_gemms_with_weights`:
    /// - `batch <= SPARSE_BATCH_THRESHOLD`, cache enabled, and `active_experts.len() <= C`:
    ///   resolves hits/misses in the layer's GPU LRU cache, uploads ONLY miss experts into
    ///   `&layer_cache.buffers`, uploads mapped alignment arrays, and returns `&layer_cache.buffers`.
    /// - `batch <= SPARSE_BATCH_THRESHOLD`, cache enabled, and `active_experts.len() > C`:
    ///   copies resident cache hits D2D into `&self.staging`, uploads ONLY miss experts H2D
    ///   over PCIe into `&self.staging`, D2D-promotes up to `C - hits` misses into unpinned
    ///   LRU victim slots of `&layer_cache.buffers`, and returns `&self.staging`.
    /// - `batch <= SPARSE_BATCH_THRESHOLD` and cache disabled:
    ///   compacts active experts into `0..u-1` of `&self.staging` and returns `&self.staging`.
    /// - `batch > SPARSE_BATCH_THRESHOLD` (prefill):
    ///   streams the full layer into `&self.staging` (leaving the LRU cache undisturbed) and
    ///   returns `&self.staging` with `cpu_aligned = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_layer_for_step<'a>(
        &'a self,
        layer: u32,
        stream: &Stream<'ctx>,
        router_ids_dev: &DeviceBuffer<'ctx, i32>,
        sorted_expert_pairs_dev: &DeviceBuffer<'ctx, i32>,
        expert_block_ids_dev: &DeviceBuffer<'ctx, i32>,
        expert_block_count_dev: &DeviceBuffer<'ctx, i32>,
        batch: u32,
        top_k: usize,
        num_experts: usize,
        block_size: usize,
    ) -> Result<PreparedOffloadLayer<'a, 'ctx>, ExecutorError> {
        let host_layer = self.layers.get(&layer).ok_or_else(|| {
            ExecutorError::InvalidBatch(format!("layer {layer} is not MoE-offloaded"))
        })?;
        if batch > SPARSE_BATCH_THRESHOLD {
            self.stream_full_layer(stream, host_layer)?;
            return Ok(PreparedOffloadLayer {
                weights: &self.staging,
                cpu_aligned: false,
            });
        }

        let pairs = batch as usize * top_k;
        let mut scratch = self.host_scratch.borrow_mut();
        let OffloadHostScratch {
            router_ids,
            sorted_expert_pairs,
            expert_block_ids,
            expert_block_count,
            active_experts,
            counts,
            cursors,
            slot_of_expert,
            resolved_slots,
            overflow_slots,
            layer_lrus,
        } = &mut *scratch;

        // Step 1: DtoH readback of `router_ids[0..pairs]` + synchronize.
        // This synchronization also guarantees every previous layer's H2D copies from
        // `sorted_expert_pairs` / `expert_block_ids` / `expert_block_count` and Marlin
        // GEMM reads of `self.staging` / `layer_cache.buffers` have finished before we
        // mutate host scratch or overwrite evicted GPU cache slots.
        router_ids.enqueue_download_from_device(stream, router_ids_dev, 0, pairs)?;
        stream.synchronize()?;

        // Step 2: Count per-expert pairs and collect sorted ascending unique active experts.
        let router_slice = &router_ids.as_slice()?[..pairs];
        collect_active_experts(router_slice, num_experts, counts, active_experts)?;

        // Step 3: Choose:
        // (a) Direct zero-D2D cached LRU path when `active_experts.len() <= cache.capacity`.
        // (b) Hybrid D2D-hit + H2D-miss + D2D-promote overflow staging when a cache is present
        //     but `active_experts.len() > cache.capacity` (serves all cache hits at GDDR6X
        //     D2D speed instead of re-streaming them over PCIe).
        // (c) Uncached sparse compaction on `self.staging` when no cache is configured.
        let layer_cache = self.expert_caches.get(&layer);
        let direct_cache = layer_cache.filter(|cache| active_experts.len() <= cache.capacity);
        let overflow_cache = layer_cache.filter(|cache| active_experts.len() > cache.capacity);

        let target_weights: &'a MarlinOffloadStaging<'ctx> = if let Some(cache) = direct_cache {
            let lru = layer_lrus.get_mut(&layer).ok_or_else(|| {
                ExecutorError::InvalidBatch(format!("missing LRU state for layer {layer}"))
            })?;
            lru.resolve_step_into(active_experts, resolved_slots)?;
            for &(slot, orig_expert, _) in resolved_slots.iter() {
                slot_of_expert[orig_expert as usize] = i32::from(slot);
            }
            &cache.buffers
        } else if overflow_cache.is_some() {
            let lru = layer_lrus.get_mut(&layer).ok_or_else(|| {
                ExecutorError::InvalidBatch(format!("missing LRU state for layer {layer}"))
            })?;
            lru.resolve_overflow_into(active_experts, overflow_slots)?;
            for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
                slot_of_expert[orig_expert as usize] = local_idx as i32;
            }
            &self.staging
        } else {
            for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
                slot_of_expert[orig_expert as usize] = local_idx as i32;
            }
            &self.staging
        };

        let (total_padded, num_blocks) = build_mapped_alignment_into(
            router_slice,
            num_experts,
            block_size,
            counts,
            active_experts,
            slot_of_expert,
            cursors,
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

        // Step 4: Async H2D of alignment metadata.
        sorted_expert_pairs.copy_prefix_to_device_async(
            stream,
            sorted_expert_pairs_dev,
            total_padded,
        )?;
        expert_block_ids.copy_prefix_to_device_async(stream, expert_block_ids_dev, num_blocks)?;
        expert_block_count.copy_prefix_to_device_async(stream, expert_block_count_dev, 1)?;

        // Step 5: Async weight staging:
        // - Direct cached path: ONLY miss experts H2D into their assigned cache slots.
        // - Overflow cached path:
        //   Pass A: D2D hits (`layer_cache -> staging`, full VRAM bandwidth).
        //   Pass B: H2D misses (`host_layer -> staging`, PCIe only for real misses).
        //   Pass C: D2D promote up to `capacity - hits` misses (`staging -> layer_cache`)
        //           into LRU victim slots disjoint from Pass A's pinned hit slots.
        // - Uncached path: all active experts H2D into `0..u-1` of `self.staging`.
        if direct_cache.is_some() {
            for &(slot, orig_expert, is_miss) in resolved_slots.iter() {
                if is_miss {
                    upload_expert_to_slot(
                        stream,
                        host_layer,
                        target_weights,
                        orig_expert as usize,
                        usize::from(slot),
                    )?;
                }
            }
        } else if let Some(cache) = overflow_cache {
            for (local_idx, &(hit_slot, _, _)) in overflow_slots.iter().enumerate() {
                if let Some(cache_slot) = hit_slot {
                    copy_expert_slot_d2d(
                        stream,
                        host_layer,
                        &cache.buffers,
                        usize::from(cache_slot),
                        &self.staging,
                        local_idx,
                    )?;
                }
            }
            for (local_idx, &(hit_slot, orig_expert, _)) in overflow_slots.iter().enumerate() {
                if hit_slot.is_none() {
                    upload_expert_to_slot(
                        stream,
                        host_layer,
                        &self.staging,
                        orig_expert as usize,
                        local_idx,
                    )?;
                }
            }
            for (local_idx, &(hit_slot, _, promote_slot)) in overflow_slots.iter().enumerate() {
                if hit_slot.is_none()
                    && let Some(dst_slot) = promote_slot
                {
                    copy_expert_slot_d2d(
                        stream,
                        host_layer,
                        &self.staging,
                        local_idx,
                        &cache.buffers,
                        usize::from(dst_slot),
                    )?;
                }
            }
        } else {
            for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
                upload_expert_to_slot(
                    stream,
                    host_layer,
                    target_weights,
                    orig_expert as usize,
                    local_idx,
                )?;
            }
        }

        Ok(PreparedOffloadLayer {
            weights: target_weights,
            cpu_aligned: true,
        })
    }

    /// Uncached Sparse Active-Expert Path (`batch <= SPARSE_BATCH_THRESHOLD`):
    /// 1. Downloads `router_ids[0..batch * top_k]` and synchronizes `stream`.
    /// 2. Computes compacted CPU alignment (`0..active_experts.len()`) into reusable host scratch.
    /// 3. Uploads compacted alignment buffers H2D async.
    /// 4. Uploads ONLY the active experts' slices (`orig_expert -> local_idx`) across all 6
    ///    buffers from `host_layer` into `self.staging` asynchronously.
    #[cfg_attr(not(test), allow(dead_code))]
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
            slot_of_expert,
            ..
        } = &mut *scratch;

        router_ids.enqueue_download_from_device(stream, router_ids_dev, 0, pairs)?;
        stream.synchronize()?;

        let router_slice = &router_ids.as_slice()?[..pairs];
        collect_active_experts(router_slice, num_experts, counts, active_experts)?;
        for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
            slot_of_expert[orig_expert as usize] = local_idx as i32;
        }
        let (total_padded, num_blocks) = build_mapped_alignment_into(
            router_slice,
            num_experts,
            block_size,
            counts,
            active_experts,
            slot_of_expert,
            cursors,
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

        sorted_expert_pairs.copy_prefix_to_device_async(
            stream,
            sorted_expert_pairs_dev,
            total_padded,
        )?;
        expert_block_ids.copy_prefix_to_device_async(stream, expert_block_ids_dev, num_blocks)?;
        expert_block_count.copy_prefix_to_device_async(stream, expert_block_count_dev, 1)?;

        for (local_idx, &orig_expert) in active_experts.iter().enumerate() {
            upload_expert_to_slot(
                stream,
                host_layer,
                &self.staging,
                orig_expert as usize,
                local_idx,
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
        let offload = MarlinOffloadState::new(&ctx, layers, spec, 8, None).unwrap();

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

    #[test]
    fn layer_lru_state_resolve_step_cold_hits_eviction_pinning_and_overflow() {
        // Invalid dimensions rejected.
        assert!(LayerLruState::new(0, 4).is_err());
        assert!(LayerLruState::new(16, 0).is_err());
        assert!(LayerLruState::new(16, 16).is_err());

        let mut lru = LayerLruState::new(16, 4).unwrap();
        assert_eq!(lru.capacity(), 4);
        assert_eq!((lru.hits(), lru.misses()), (0, 0));

        // 1. Cold misses fill slots 0, 1, 2 in order.
        let r1 = lru.resolve_step(&[2, 5, 7]).unwrap();
        assert_eq!(r1, vec![(0, 2, true), (1, 5, true), (2, 7, true)]);
        assert_eq!((lru.hits(), lru.misses()), (0, 3));

        // 2. Repeat exact same active set -> 100% hits, same slots!
        let r2 = lru.resolve_step(&[2, 5, 7]).unwrap();
        assert_eq!(r2, vec![(0, 2, false), (1, 5, false), (2, 7, false)]);
        assert_eq!((lru.hits(), lru.misses()), (3, 3));

        // 3. Touch only expert 2 + add expert 9 into empty slot 3.
        //    After this step: slot 0 (exp 2, t=3), slot 1 (exp 5, t=2),
        //    slot 2 (exp 7, t=2), slot 3 (exp 9, t=3).
        let r3 = lru.resolve_step(&[2, 9]).unwrap();
        assert_eq!(r3, vec![(0, 2, false), (3, 9, true)]);
        assert_eq!((lru.hits(), lru.misses()), (4, 4));

        // 4. Touch expert 5 (now t=4) so expert 7 (slot 2, t=2) is strictly LRU.
        //    Then introduce expert 11 -> must evict expert 7 (slot 2), NOT 2, 5, or 9.
        let r4 = lru.resolve_step(&[5, 11]).unwrap();
        assert_eq!(r4, vec![(1, 5, false), (2, 11, true)]);
        assert_eq!((lru.hits(), lru.misses()), (5, 5));

        // 5. Critical pinning invariant: active_experts.len() == capacity (4) where a
        //    NEW miss appears BEFORE an OLD hit in `active_experts`!
        //    Resident now: slot 0 (exp 2, t=3), slot 1 (exp 5, t=4),
        //    slot 2 (exp 11, t=4), slot 3 (exp 9, t=3).
        //    Ask for [1, 2, 9, 14]: misses 1 and 14 MUST evict 5 and 11 (or LRU among
        //    non-active), and MUST NEVER evict 2 or 9 even though 1 appears before 2 and 9!
        let r5 = lru.resolve_step(&[1, 2, 9, 14]).unwrap();
        // Hits 2 (slot 0) and 9 (slot 3) stay pinned in slots 0 and 3!
        // Misses 1 and 14 evict slots 1 and 2 (both t=4, oldest non-active).
        assert_eq!(
            r5,
            vec![(1, 1, true), (0, 2, false), (3, 9, false), (2, 14, true)]
        );
        // All 4 returned slots are distinct and cover 0..4.
        let mut slots: Vec<u16> = r5.iter().map(|&(s, _, _)| s).collect();
        slots.sort_unstable();
        assert_eq!(slots, vec![0, 1, 2, 3]);
        assert_eq!((lru.hits(), lru.misses()), (7, 7));

        // 6. Overflow (`active_experts.len() > capacity`) returns Err without mutating state.
        let before = (lru.hits(), lru.misses());
        assert!(lru.resolve_step(&[0, 1, 2, 3, 4]).is_err());
        assert_eq!((lru.hits(), lru.misses()), before);
        // Out-of-range expert id returns Err without mutating state.
        assert!(lru.resolve_step(&[-1, 2]).is_err());
        assert!(lru.resolve_step(&[2, 16]).is_err());
        assert_eq!((lru.hits(), lru.misses()), before);
        // Previous resident set [1, 2, 9, 14] still hits 100%!
        let r6 = lru.resolve_step(&[1, 2, 9, 14]).unwrap();
        assert!(r6.iter().all(|&(_, _, is_miss)| !is_miss));
        assert_eq!((lru.hits(), lru.misses()), (11, 7));
    }

    #[test]
    fn marlin_offload_staging_allocate_slots_matches_qwen4_35b_byte_budget() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let spec = QwenModelSpec::QWEN4_35B_A3B;

        // Full 256-expert staging equals `marlin_hybrid_layer_extra_bytes`.
        for dual in [false, true] {
            assert_eq!(
                MarlinOffloadStaging::bytes_for_slots(spec, dual, spec.experts),
                spec.marlin_hybrid_layer_extra_bytes(dual)
            );
        }

        // Exact 32-slot cache size on Qwen4-35B-A3B:
        // 32 * (1.6875 MiB weights+scales + 16 B dual global scales) = 54.0 MiB + 512 B.
        let cache32 = MarlinOffloadStaging::allocate_slots(&ctx, spec, true, 32).unwrap();
        let expected_32 = 32 * (1_769_472 + 16);
        assert_eq!(
            MarlinOffloadStaging::bytes_for_slots(spec, true, 32),
            expected_32
        );
        assert_eq!(cache32.total_bytes(), expected_32);
        // 40 offloaded layers * 32 slots = 2,160.02 MiB (~2.11 GiB).
        assert_eq!(40 * expected_32, 2_264_944_640);
    }

    #[test]
    fn cached_prepare_layer_uploads_only_misses_falls_back_on_overflow_and_preserves_cache_on_prefill()
    {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        let experts = 8usize;
        let w13_w_stride = 16usize;
        let w13_s_stride = 8usize;
        let g_stride = 2usize;
        let w2_w_stride = 12usize;
        let w2_s_stride = 6usize;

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

        let host_layer = HostMarlinLayer {
            w13_weight: HostBytes::from_pageable(w13_w).unwrap(),
            w13_scale: HostBytes::from_pageable(w13_s).unwrap(),
            w13_global: HostF32::from_pageable(w13_g).unwrap(),
            w2_weight: HostBytes::from_pageable(w2_w).unwrap(),
            w2_scale: HostBytes::from_pageable(w2_s).unwrap(),
            w2_global: HostF32::from_pageable(w2_g).unwrap(),
            w13_weight_expert_elems: w13_w_stride,
            w13_scale_expert_elems: w13_s_stride,
            w13_global_expert_elems: g_stride,
            w2_weight_expert_elems: w2_w_stride,
            w2_scale_expert_elems: w2_s_stride,
            w2_global_expert_elems: g_stride,
        };
        let mut layers = HashMap::new();
        layers.insert(0u32, host_layer);
        let spec = QwenModelSpec {
            experts,
            top_k: 4,
            ..QwenModelSpec::QWEN4_35B_A3B
        };
        // Cache capacity C = 4 (== top_k, < experts = 8).
        let offload = MarlinOffloadState::new(&ctx, layers, spec, 8, Some(4)).unwrap();
        assert_eq!(offload.expert_cache_slots(), Some(4));
        assert_eq!(offload.cache_stats(), (0, 0));

        let router_ids_dev = ctx.allocate::<i32>(32).unwrap();
        let sorted_pairs_dev = ctx.allocate::<i32>(128).unwrap();
        let block_ids_dev = ctx.allocate::<i32>(32).unwrap();
        let block_count_dev = ctx.allocate::<i32>(1).unwrap();
        let staging_w13_addr = offload.staging.w13_weight_buf().address();

        // Step 1 (cold): router_ids = [5, 2, 5, 7] -> active [2, 5, 7], all 3 miss -> slots 0, 1, 2.
        let routed1: Vec<u8> = [5i32, 2, 5, 7]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed1.clone());
        let prep1 = offload
            .prepare_layer_for_step(
                0,
                &stream,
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
        assert!(prep1.cpu_aligned);
        assert_ne!(
            prep1.weights.w13_weight_buf().address(),
            staging_w13_addr,
            "cached path must return layer cache buffers, not full staging"
        );
        assert_eq!(offload.cache_stats(), (0, 3));
        // 3 alignment arrays + 3 misses * 6 tensors = 21 H2D uploads.
        assert_eq!(mock::upload_contents().len(), 3 + 3 * 6);

        // Step 2 (100% hit): exact same experts [5, 2, 5, 7] -> 0 weight H2D uploads!
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed1);
        let prep2 = offload
            .prepare_layer_for_step(
                0,
                &stream,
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
        assert!(prep2.cpu_aligned);
        assert_eq!(
            prep2.weights.w13_weight_buf().address(),
            prep1.weights.w13_weight_buf().address()
        );
        assert_eq!(offload.cache_stats(), (3, 3));
        // ONLY the 3 alignment arrays uploaded; ZERO weight H2Ds!
        let uploads2 = mock::upload_contents();
        assert_eq!(uploads2.len(), 3);
        let expected_blocks: Vec<u8> = [0i32, 1, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(uploads2[1], expected_blocks);

        // Step 3 (partial hit: [6, 2, 6, 7]): 2 (slot 0) and 7 (slot 2) hit; 6 misses -> slot 3!
        // Sorted active experts are [2, 6, 7], so mapped block IDs MUST be [0, 3, 2]!
        let routed3: Vec<u8> = [6i32, 2, 6, 7]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed3);
        let prep3 = offload
            .prepare_layer_for_step(
                0,
                &stream,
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
        assert!(prep3.cpu_aligned);
        assert_eq!(offload.cache_stats(), (5, 4));
        let uploads3 = mock::upload_contents();
        // 3 alignment arrays + 1 miss * 6 tensors = 9 H2D uploads.
        assert_eq!(uploads3.len(), 3 + 6);
        let expected_blocks3: Vec<u8> = [0i32, 3, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(uploads3[1], expected_blocks3);
        // Miss payload must be expert 6 (`0x16`).
        assert_eq!(uploads3[3], vec![0x16u8; w13_w_stride]);

        // Step 4 (hybrid overflow: batch=2, 6 unique experts [0,1,2,3,4,5] > C=4):
        // Cache holds {2: slot 0, 5: slot 1, 7: slot 2, 6: slot 3}; experts {2, 5} are
        // served via D2D from layer_cache, ONLY the 4 misses {0, 1, 3, 4} are uploaded H2D
        // over PCIe into `&self.staging`, and misses `0` and `1` are promoted D2D into the
        // 2 unpinned LRU victim slots (formerly holding `7` and `6`).
        let routed_overflow: Vec<u8> = [0i32, 1, 2, 3, 4, 5, 0, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed_overflow);
        let prep_ov = offload
            .prepare_layer_for_step(
                0,
                &stream,
                &router_ids_dev,
                &sorted_pairs_dev,
                &block_ids_dev,
                &block_count_dev,
                2,
                4,
                experts,
                8,
            )
            .unwrap();
        assert!(prep_ov.cpu_aligned);
        assert_eq!(
            prep_ov.weights.w13_weight_buf().address(),
            staging_w13_addr,
            "hybrid overflow must stage active experts into full staging buffer"
        );
        assert_eq!(offload.cache_stats(), (7, 8));
        // 3 alignment arrays + ONLY 4 miss experts * 6 tensors = 27 H2D uploads (down from 39!).
        let uploads_ov = mock::upload_contents();
        assert_eq!(uploads_ov.len(), 3 + 4 * 6);
        assert_eq!(uploads_ov[3], vec![0x10u8; w13_w_stride]);
        assert_eq!(uploads_ov[9], vec![0x11u8; w13_w_stride]);
        assert_eq!(uploads_ov[15], vec![0x13u8; w13_w_stride]);
        assert_eq!(uploads_ov[21], vec![0x14u8; w13_w_stride]);

        // Step 4b: Verify promoted experts `0` and `1` (plus kept hits `2` and `5`) are now
        // 100% zero-H2D hits on a subsequent cached step!
        let routed_promoted: Vec<u8> = [0i32, 1, 2, 5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mock::clear_uploads();
        mock::enable_upload_contents();
        mock::queue_download_contents(router_ids_dev.address(), routed_promoted);
        let prep_prom = offload
            .prepare_layer_for_step(
                0,
                &stream,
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
        assert!(prep_prom.cpu_aligned);
        assert_ne!(prep_prom.weights.w13_weight_buf().address(), staging_w13_addr);
        assert_eq!(offload.cache_stats(), (11, 8));
        // 3 alignment arrays + 0 expert H2D uploads!
        assert_eq!(mock::upload_contents().len(), 3);

        // Step 5 (prefill batch > SPARSE_BATCH_THRESHOLD):
        // Streams full layer into staging, sets cpu_aligned=false, and leaves LRU untouched!
        mock::clear_uploads();
        mock::enable_upload_contents();
        let prep_pf = offload
            .prepare_layer_for_step(
                0,
                &stream,
                &router_ids_dev,
                &sorted_pairs_dev,
                &block_ids_dev,
                &block_count_dev,
                SPARSE_BATCH_THRESHOLD + 1,
                4,
                experts,
                8,
            )
            .unwrap();
        assert!(!prep_pf.cpu_aligned);
        assert_eq!(prep_pf.weights.w13_weight_buf().address(), staging_w13_addr);
        assert_eq!(offload.cache_stats(), (11, 8));
        assert_eq!(mock::upload_contents().len(), 6);
    }
}
