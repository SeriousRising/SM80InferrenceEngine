//! SM80 proposal against committed rank-1 KV. Embeddings, all five heads,
//! conditional draws and predecessor IDs stay on device through the block.
use super::super::capture::Array;
use super::backbone::Trace;
use super::proposal_head::{Projection, ProposalHeadSource};
use super::{
    BLOCK, DflyKernelPack, DflyModel, DraftBlock, HIDDEN, HeadCandidates, KV_RANK, MASK_TOKEN,
    MAX_POSITIONS, MAX_SELECTED, ROPE, SLOTS, TARGET_LAYERS, VOCAB,
};
use crate::cuda::{
    Blas, CaptureMode, CaptureStatus, Context, DeviceBuffer, Element, Function, GraphExec,
    GraphUpdateResult, KernelArg, LaunchConfig, Stream, profile::coarse,
};
use crate::execution_package::DType;
use crate::executor::e1::f32_to_bf16;
use crate::executor::hy4::Backend;
use crate::executor::hy4_resident::ResidentTarget;
use crate::executor::sample::{Sampling, TOP_K_MAX};
use crate::hy4_cache::{Committed, PAGE, Span};
use crate::reference::decode_bf16;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;

const HEADS: usize = 32;
const QK: usize = 256;
const EXPANDED: usize = 448;
const INNER: usize = 9216;
const UPLOAD_CHUNK_BYTES: usize = 4 << 20;
const ARGMAX_TILES: usize = 64;
pub(crate) const CORRECTION_GRAPH_NODES: usize = 11;
pub(super) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

enum Parameter<'c> {
    Bf16(DeviceBuffer<'c, u16>),
    Codes(DeviceBuffer<'c, u8>),
    Scales(DeviceBuffer<'c, f32>),
    Global(f32),
}

/// Reusable double-buffered `2 x 4 MiB` pinned host staging uploader.
/// Overlaps CPU memcpy into buffer `1 - slot` with async PCIe H2D from buffer `slot`
/// without allocating a new pinned buffer per tensor or full-draining after every chunk.
struct StagingUploader<'c> {
    ctx: &'c Context,
    bufs: [crate::cuda::PinnedBuffer<'c, u8>; 2],
    events: [Option<crate::cuda::Event<'c>>; 2],
    next: usize,
}

impl<'c> StagingUploader<'c> {
    fn new(ctx: &'c Context) -> Result<Self, String> {
        Self::with_chunk_bytes(ctx, UPLOAD_CHUNK_BYTES)
    }

    fn with_chunk_bytes(ctx: &'c Context, chunk_bytes: usize) -> Result<Self, String> {
        let cap = chunk_bytes.clamp(16, UPLOAD_CHUNK_BYTES);
        Ok(Self {
            ctx,
            bufs: [
                ctx.allocate_pinned::<u8>(cap).map_err(err)?,
                ctx.allocate_pinned::<u8>(cap).map_err(err)?,
            ],
            events: [None, None],
            next: 0,
        })
    }

    fn upload<T: Element>(
        &mut self,
        stream: &Stream<'c>,
        raw: &[u8],
    ) -> Result<DeviceBuffer<'c, T>, String> {
        let width = size_of::<T>();
        if raw.is_empty() || !raw.len().is_multiple_of(width) {
            return Err("invalid DFly upload extent".into());
        }
        let n = raw.len() / width;
        let buf = self.ctx.allocate::<T>(n).map_err(err)?;
        let cap_bytes = self.bufs[0].len();
        let chunk_elems = (cap_bytes / width).max(1);
        let chunk_bytes = chunk_elems * width;
        for (i, chunk) in raw.chunks(chunk_bytes).enumerate() {
            let slot = self.next;
            if let Some(ev) = self.events[slot].take() {
                crate::hy4_startup::timed("h2d_staging_wait", || ev.synchronize()).map_err(err)?;
            }
            self.bufs[slot].as_mut_slice().map_err(err)?[..chunk.len()].copy_from_slice(chunk);
            let target = buf.view(i * chunk_elems, chunk.len() / width).map_err(err)?;
            crate::hy4_startup::h2d("h2d_enqueue", chunk.len(), || {
                stream.copy_from_host_bytes_async(&self.bufs[slot], 0, &target)
            })
            .map_err(err)?;
            self.events[slot] = Some(stream.record_event().map_err(err)?);
            self.next = 1 - slot;
        }
        Ok(buf)
    }

    fn finish(mut self) -> Result<(), String> {
        for ev in &mut self.events {
            if let Some(ev) = ev.take() {
                crate::hy4_startup::timed("h2d_staging_wait", || ev.synchronize()).map_err(err)?;
            }
        }
        Ok(())
    }
}

fn upload<'c, T: Element>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    raw: &[u8],
) -> Result<DeviceBuffer<'c, T>, String> {
    let width = size_of::<T>();
    if raw.is_empty() || !raw.len().is_multiple_of(width) {
        return Err("invalid DFly upload extent".into());
    }
    let mut uploader = StagingUploader::with_chunk_bytes(ctx, raw.len().min(UPLOAD_CHUNK_BYTES))?;
    let buf = uploader.upload(stream, raw)?;
    uploader.finish()?;
    Ok(buf)
}

const KV_ROWS: usize = MAX_SELECTED + BLOCK;
// Narrow records retain the physically qualified (count, [id,q_bits] * 64)
// format. Wide records contain five draws, five argmax IDs, five cumulative
// support sizes, then only the actual (id,q_bits) pairs in proposal order.
const DIST_WORDS: usize = 1 + 2 * TOP_K_MAX;
const NARROW_WORDS: usize = SLOTS * (2 + DIST_WORDS);
const WIDE_HEADER: usize = 3 * SLOTS;
const PROPOSAL_WORDS: usize = WIDE_HEADER + 2 * SLOTS * VOCAB;
pub const EMBEDDING_BYTES: u64 = (VOCAB * HIDDEN * size_of::<u16>()) as u64;

macro_rules! scratch_buffers {
    ($($field:ident : $ty:ty = $count:expr),+ $(,)?) => {
        struct Scratch<'c> {
            $( $field: DeviceBuffer<'c, $ty>, )+
            shortlist: [DeviceBuffer<'c,u64>; 2],
            pages_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, u32>>,
            record_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, u64>>,
            wide_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, u64>>,
        }
        impl<'c> Scratch<'c> {
            const BYTES: u64 = (2 * VOCAB * size_of::<u64>() $( + $count * size_of::<$ty>() )+) as u64;
            fn new(ctx: &'c Context) -> Result<Self,String> {
                Ok(Self {
                    $( $field: ctx.allocate::<$ty>($count).map_err(err)?, )+
                    shortlist: [ctx.allocate(VOCAB).map_err(err)?,ctx.allocate(VOCAB).map_err(err)?],
                    pages_host: std::cell::RefCell::new(ctx.allocate_pinned::<u32>(MAX_POSITIONS / PAGE).map_err(err)?),
                    record_host: std::cell::RefCell::new(ctx.allocate_pinned::<u64>(NARROW_WORDS).map_err(err)?),
                    wide_host: std::cell::RefCell::new(ctx.allocate_pinned::<u64>(2 * SLOTS * VOCAB).map_err(err)?),
                })
            }
        }
    };
}

scratch_buffers! {
    hidden:u16=BLOCK*HIDDEN, norm:u16=BLOCK*HIDDEN, delta:u16=BLOCK*HIDDEN,
    features:u16=2*HIDDEN, token:u16=HIDDEN, qa:u16=BLOCK*1024,
    q:u16=BLOCK*HEADS*QK, raw:u16=BLOCK*(KV_RANK+ROPE), block_kv:u16=BLOCK*(KV_RANK+ROPE),
    latent:u16=KV_ROWS*KV_RANK, rotary:u16=KV_ROWS*ROPE, expanded:u16=KV_ROWS*HEADS*EXPANDED,
    gate:u16=BLOCK*INNER, up:u16=BLOCK*INNER, dequant:u16=INNER*HIDDEN,
    cosine:f32=BLOCK*ROPE/2, sine:f32=BLOCK*ROPE/2, pages:u32=MAX_POSITIONS/PAGE,
    selected:i32=MAX_SELECTED, selected_count:i32=1, confidence:f32=SLOTS,
    head_input:f32=HIDDEN, logits:f32=VOCAB, proposal:u64=PROPOSAL_WORDS, weights:f64=VOCAB+1,
}

/// Exact rank-1 DFly allocations at load, excluding the target-owned head/cache,
/// CUDA driver and cuBLAS overhead. Scalar checkpoint parameters are launch arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflyMemoryPlan {
    pub native_weights_bytes: u64,
    pub embedding_bytes: u64,
    pub workspace_bytes: u64,
    pub device_bytes: u64,
}

impl DflyModel {
    pub fn memory_plan(
        package: &crate::execution_package::ValidatedPackage<'_>,
    ) -> Result<DflyMemoryPlan, String> {
        use crate::execution_package::{ExecutionShape, hy4::Part};
        let m = package.manifest();
        if !matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == Part::Dfly2) {
            return Err("expected validated DFly2 package".into());
        }
        let mut native = 0u64;
        for tensor in &m.device_tensors {
            if tensor.dtype == DType::F32 && tensor.shape.is_empty() {
                continue;
            }
            let [r] = tensor.ranges.as_slice() else {
                return Err("split DFly tensor".into());
            };
            native = native
                .checked_add(r.byte_length)
                .ok_or("DFly memory extent overflow")?;
        }
        DflyMemoryPlan::for_embeddings(native, None)
    }

    fn resident_memory(&self, compact_rows: Option<usize>) -> Result<DflyMemoryPlan, String> {
        let native = self
            .weights
            .tensors()
            .filter(|(_, ty, shape, _)| *ty != DType::F32 || !shape.is_empty())
            .try_fold(0u64, |n, (_, _, _, b)| {
                n.checked_add(b.len() as u64)
                    .ok_or("DFly weight extent overflow")
            })?;
        DflyMemoryPlan::for_embeddings(native, compact_rows)
    }
}

impl DflyMemoryPlan {
    fn for_embeddings(native: u64, compact_rows: Option<usize>) -> Result<Self, String> {
        let embedding_bytes = match compact_rows {
            Some(n) if (1..=VOCAB).contains(&n) => {
                ((n * HIDDEN * size_of::<u16>()) + VOCAB * size_of::<i32>()) as u64
            }
            Some(_) => return Err("invalid compact DFly embedding count".into()),
            None => EMBEDDING_BYTES,
        };
        let workspace = Scratch::BYTES + (ROPE / 2 * size_of::<f32>()) as u64;
        let device_bytes = native
            .checked_add(embedding_bytes)
            .and_then(|n| n.checked_add(workspace))
            .ok_or("DFly device allocation extent overflow")?;
        Ok(DflyMemoryPlan {
            native_weights_bytes: native,
            embedding_bytes,
            workspace_bytes: workspace,
            device_bytes,
        })
    }

    fn require_available(self, free: u64, additional: u64) -> Result<(), String> {
        let required = self
            .device_bytes
            .checked_add(additional)
            .ok_or("DFly allocation extent overflow")?;
        if required > free {
            return Err(format!(
                "resident DFly GPU1 requires {required} free bytes, found {free}"
            ));
        }
        Ok(())
    }
}

struct Embeddings<'c> {
    weights: DeviceBuffer<'c, u16>,
    // Only compact diagnostic fixtures use a vocabulary-to-captured-row map.
    lookup: Option<DeviceBuffer<'c, i32>>,
    mask_row: usize,
}

struct Kernels<'c> {
    dfly_eager_norm: (Function<'c>, usize),
    dfly_expand_fp8: (Function<'c>, usize),
    dfly_ordered_matmul: (Function<'c>, usize),
    hy4_apply_rope: (Function<'c>, usize),
    dfly_prepare_kv: (Function<'c>, usize),
    dfly_mla_norm: (Function<'c>, usize),
    hy4_text_frequencies: (Function<'c>, usize),
    hy4_fp8_gemm: (Function<'c>, usize),
    dfly_nvfp4: (Function<'c>, usize),
    dfly_residual: (Function<'c>, usize),
    dfly_swiglu: (Function<'c>, usize),
    dfly_widen: (Function<'c>, usize),
    dfly_confidence: (Function<'c>, usize),
    dfly_choose: (Function<'c>, usize),
    dfly_embedding: (Function<'c>, usize),
    dfly_selection: (Function<'c>, usize),
    dfly_gather: (Function<'c>, usize),
    dfly_attention: (Function<'c>, usize),
    dfly_top_first: (Function<'c>, usize),
    dfly_top_merge: (Function<'c>, usize),
    dfly_sort_tiles: (Function<'c>, usize),
    dfly_merge_runs: (Function<'c>, usize),
    dfly_wide_weights: (Function<'c>, usize),
    dfly_wide_choose: (Function<'c>, usize),
    dfly_wide_pack: (Function<'c>, usize),
}

impl<'c> Kernels<'c> {
    fn bind(pack: &DflyKernelPack, ctx: &'c Context) -> Result<Self, String> {
        Self::bind_entries(ctx, &pack.image, pack.entries())
    }

    #[cfg(test)]
    fn bind_mock(ctx: &'c Context) -> Result<Self, String> {
        let entries = include_str!("abi.txt").lines().map(|line| {
            let (name, fields) = line.split_once(' ').unwrap();
            (name, fields.split_ascii_whitespace().count())
        });
        Self::bind_entries(ctx, b"mock-dfly-cubin", entries)
    }

    fn bind_entries(
        ctx: &'c Context,
        image: &[u8],
        entries: impl IntoIterator<Item = (&'static str, usize)>,
    ) -> Result<Self, String> {
        let module = ctx.load_module(image).map_err(err)?;
        let mut counts = BTreeMap::new();
        for (name, argc) in entries {
            counts.insert(name, argc);
        }
        let get = |name: &'static str| -> Result<(Function<'c>, usize), String> {
            let argc = *counts
                .get(name)
                .ok_or_else(|| format!("undeclared DFly kernel {name}"))?;
            Ok((module.get_function(name).map_err(err)?, argc))
        };
        Ok(Self {
            dfly_eager_norm: get("dfly_eager_norm")?,
            dfly_expand_fp8: get("dfly_expand_fp8")?,
            dfly_ordered_matmul: get("dfly_ordered_matmul")?,
            hy4_apply_rope: get("hy4_apply_rope")?,
            dfly_prepare_kv: get("dfly_prepare_kv")?,
            dfly_mla_norm: get("dfly_mla_norm")?,
            hy4_text_frequencies: get("hy4_text_frequencies")?,
            hy4_fp8_gemm: get("hy4_fp8_gemm")?,
            dfly_nvfp4: get("dfly_nvfp4")?,
            dfly_residual: get("dfly_residual")?,
            dfly_swiglu: get("dfly_swiglu")?,
            dfly_widen: get("dfly_widen")?,
            dfly_confidence: get("dfly_confidence")?,
            dfly_choose: get("dfly_choose")?,
            dfly_embedding: get("dfly_embedding")?,
            dfly_selection: get("dfly_selection")?,
            dfly_gather: get("dfly_gather")?,
            dfly_attention: get("dfly_attention")?,
            dfly_top_first: get("dfly_top_first")?,
            dfly_top_merge: get("dfly_top_merge")?,
            dfly_sort_tiles: get("dfly_sort_tiles")?,
            dfly_merge_runs: get("dfly_merge_runs")?,
            dfly_wide_weights: get("dfly_wide_weights")?,
            dfly_wide_choose: get("dfly_wide_choose")?,
            dfly_wide_pack: get("dfly_wide_pack")?,
        })
    }

    fn resolve(&self, name: &str) -> Result<(&Function<'c>, usize), String> {
        let entry = match name {
            "dfly_eager_norm" => &self.dfly_eager_norm,
            "dfly_expand_fp8" => &self.dfly_expand_fp8,
            "dfly_ordered_matmul" => &self.dfly_ordered_matmul,
            "hy4_apply_rope" => &self.hy4_apply_rope,
            "dfly_prepare_kv" => &self.dfly_prepare_kv,
            "dfly_mla_norm" => &self.dfly_mla_norm,
            "hy4_text_frequencies" => &self.hy4_text_frequencies,
            "hy4_fp8_gemm" => &self.hy4_fp8_gemm,
            "dfly_nvfp4" => &self.dfly_nvfp4,
            "dfly_residual" => &self.dfly_residual,
            "dfly_swiglu" => &self.dfly_swiglu,
            "dfly_widen" => &self.dfly_widen,
            "dfly_confidence" => &self.dfly_confidence,
            "dfly_choose" => &self.dfly_choose,
            "dfly_embedding" => &self.dfly_embedding,
            "dfly_selection" => &self.dfly_selection,
            "dfly_gather" => &self.dfly_gather,
            "dfly_attention" => &self.dfly_attention,
            "dfly_top_first" => &self.dfly_top_first,
            "dfly_top_merge" => &self.dfly_top_merge,
            "dfly_sort_tiles" => &self.dfly_sort_tiles,
            "dfly_merge_runs" => &self.dfly_merge_runs,
            "dfly_wide_weights" => &self.dfly_wide_weights,
            "dfly_wide_choose" => &self.dfly_wide_choose,
            "dfly_wide_pack" => &self.dfly_wide_pack,
            _ => return Err(format!("undeclared DFly kernel {name}")),
        };
        Ok((&entry.0, entry.1))
    }

    fn launch(
        &self,
        stream: &Stream<'c>,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        let (function, count) = self.resolve(name)?;
        if args.len() != count {
            return Err(format!(
                "{name} expects {count} arguments, got {}",
                args.len()
            ));
        }
        stream
            .launch(function, LaunchConfig::new(grid, [128, 1, 1], 0), args)
            .map_err(|e| format!("{name}: {e}"))
    }
}

struct DeviceSampler<'a, 'c> {
    stream: &'a Stream<'c>,
    kernels: &'a Kernels<'c>,
    logits: &'a DeviceBuffer<'c, f32>,
    shortlist: &'a [DeviceBuffer<'c, u64>; 2],
    proposal: &'a DeviceBuffer<'c, u64>,
    weights: &'a DeviceBuffer<'c, f64>,
}

impl<'c> DeviceSampler<'_, 'c> {
    fn shortlist(&self, vocab: usize) -> Result<&DeviceBuffer<'c, u64>, String> {
        let mut tiles = vocab.div_ceil(512);
        self.kernels.launch(
            self.stream,
            "dfly_top_first",
            [tiles as u32, 1, 1],
            &[
                self.logits.as_arg(),
                self.shortlist[0].as_arg(),
                (vocab as i32).into(),
            ],
        )?;
        let mut index = 0;
        while tiles > 1 {
            let count = tiles * TOP_K_MAX;
            tiles = count.div_ceil(512);
            self.kernels.launch(
                self.stream,
                "dfly_top_merge",
                [tiles as u32, 1, 1],
                &[
                    self.shortlist[index].as_arg(),
                    self.shortlist[1 - index].as_arg(),
                    (count as i32).into(),
                ],
            )?;
            index = 1 - index;
        }
        Ok(&self.shortlist[index])
    }

    fn choose_wide(
        &self,
        slot: usize,
        position: u64,
        sampling: &Sampling,
        fast_wide_choose: Option<&Function<'c>>,
        vocab: usize,
    ) -> Result<(), String> {
        let n = vocab as i32;
        let k = (sampling.top_k as usize).min(vocab) as i32;
        let launch = |name, blocks: usize, args: &[KernelArg<'c, '_>]| {
            self.kernels
                .launch(self.stream, name, [blocks as u32, 1, 1], args)
        };
        launch(
            "dfly_sort_tiles",
            vocab.div_ceil(512),
            &[self.logits.as_arg(), self.shortlist[0].as_arg(), n.into()],
        )?;
        let mut source = 0;
        let mut run = 512;
        while run < vocab {
            launch(
                "dfly_merge_runs",
                vocab.div_ceil(128),
                &[
                    self.shortlist[source].as_arg(),
                    self.shortlist[1 - source].as_arg(),
                    (run as i32).into(),
                    n.into(),
                ],
            )?;
            source = 1 - source;
            run *= 2;
        }
        let sorted = &self.shortlist[source];
        let blocks = (k as usize).div_ceil(128);
        launch(
            "dfly_wide_weights",
            blocks,
            &[
                sorted.as_arg(),
                self.logits.as_arg(),
                self.weights.as_arg(),
                sampling.temperature.into(),
                k.into(),
            ],
        )?;
        if let Some(fast_choose) = fast_wide_choose {
            self.stream
                .launch(
                    fast_choose,
                    LaunchConfig::new([1, 1, 1], [512, 1, 1], 0),
                    &[
                        sorted.as_arg(),
                        self.logits.as_arg(),
                        self.weights.as_arg(),
                        self.proposal.as_arg(),
                        (slot as i32).into(),
                        n.into(),
                        k.into(),
                        sampling.top_p.into(),
                        sampling.seed.into(),
                        position.into(),
                    ],
                )
                .map_err(|e| format!("hy4_dfly_wide_choose_fast: {e}"))?;
        } else {
            launch(
                "dfly_wide_choose",
                1,
                &[
                    sorted.as_arg(),
                    self.logits.as_arg(),
                    self.weights.as_arg(),
                    self.proposal.as_arg(),
                    (slot as i32).into(),
                    n.into(),
                    k.into(),
                    sampling.top_p.into(),
                    sampling.seed.into(),
                    position.into(),
                ],
            )?;
        }
        launch(
            "dfly_wide_pack",
            blocks,
            &[
                sorted.as_arg(),
                self.weights.as_arg(),
                self.proposal.as_arg(),
                (slot as i32).into(),
                n.into(),
            ],
        )
    }

    #[cfg(test)]
    fn choose(&self, i: usize, position: u64, sampling: &Sampling) -> Result<(), String> {
        self.choose_with_fast(i, position, sampling, None, VOCAB)
    }

    fn choose_with_fast(
        &self,
        i: usize,
        position: u64,
        sampling: &Sampling,
        fast_wide_choose: Option<&Function<'c>>,
        vocab: usize,
    ) -> Result<(), String> {
        if !sampling.is_greedy() && sampling.top_k as usize > TOP_K_MAX {
            return self.choose_wide(i, position, sampling, fast_wide_choose, vocab);
        }
        let top = self.shortlist(vocab)?;
        let top_k = (sampling.top_k as usize).min(vocab) as i32;
        self.kernels.launch(
            self.stream,
            "dfly_choose",
            [1, 1, 1],
            &[
                top.as_arg(),
                self.logits.as_arg(),
                self.proposal.as_arg(),
                (i as i32).into(),
                sampling.temperature.into(),
                top_k.into(),
                sampling.top_p.into(),
                sampling.seed.into(),
                position.into(),
            ],
        )
    }
}

/// Validates a pruned draft vocabulary ID list: non-empty, 128-aligned, `<= VOCAB`,
/// every ID in `0..VOCAB`, and unique. Returns `Ok(true)` iff `ids == 0..ids.len()`.
fn validate_draft_vocab_ids(ids: &[i32]) -> Result<bool, String> {
    if ids.is_empty() || ids.len() > VOCAB || !ids.len().is_multiple_of(128) {
        return Err(format!(
            "draft vocab size {} must be a 128-aligned value in 128..={VOCAB}",
            ids.len()
        ));
    }
    let mut seen = vec![false; VOCAB];
    let mut is_identity = true;
    for (idx, &id) in ids.iter().enumerate() {
        let token = usize::try_from(id)
            .ok()
            .filter(|&t| t < VOCAB)
            .ok_or_else(|| format!("draft vocab id {id} out of range 0..{VOCAB}"))?;
        if std::mem::replace(&mut seen[token], true) {
            return Err(format!("duplicate draft vocab id {id}"));
        }
        if token != idx {
            is_identity = false;
        }
    }
    Ok(is_identity)
}

struct FastDflyHead<'c> {
    q: DeviceBuffer<'c, u8>,
    scale: DeviceBuffer<'c, f32>,
    gemv: Function<'c>,
    vocab_size: usize,
    id_map: Option<DeviceBuffer<'c, i32>>,
    non_identity_map: Option<Vec<i32>>,
}

impl<'c> FastDflyHead<'c> {
    fn non_identity_map(&self) -> Option<&[i32]> {
        self.non_identity_map.as_deref()
    }
}

struct FastDflyArgmax<'c> {
    stage1: Function<'c>,
    stage2: Function<'c>,
    partial_val: DeviceBuffer<'c, f32>,
    partial_idx: DeviceBuffer<'c, i32>,
    partial_fin: DeviceBuffer<'c, i32>,
    out_id: DeviceBuffer<'c, i32>,
    out_fin: DeviceBuffer<'c, i32>,
    zero_proposal: crate::cuda::PinnedBuffer<'c, u64>,
    fin_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, i32>>,
    id_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, i32>>,
}

impl<'c> FastDflyArgmax<'c> {
    fn launch(
        &self,
        stream: &Stream<'c>,
        logits: &DeviceBuffer<'c, f32>,
        out_id: KernelArg<'c, '_>,
        out_fin: KernelArg<'c, '_>,
        vocab: usize,
    ) -> Result<(), String> {
        stream
            .launch(
                &self.stage1,
                LaunchConfig::new([ARGMAX_TILES as u32, 1, 1], [256, 1, 1], 0),
                &[
                    logits.as_arg(),
                    self.partial_val.as_arg(),
                    self.partial_idx.as_arg(),
                    self.partial_fin.as_arg(),
                    1i32.into(),
                    (vocab as i32).into(),
                    (ARGMAX_TILES as i32).into(),
                ],
            )
            .map_err(|e| format!("hy4_argmax_f32_stage1: {e}"))?;
        stream
            .launch(
                &self.stage2,
                LaunchConfig::new([1, 1, 1], [256, 1, 1], 0),
                &[
                    self.partial_val.as_arg(),
                    self.partial_idx.as_arg(),
                    self.partial_fin.as_arg(),
                    out_id,
                    out_fin,
                    1i32.into(),
                    (ARGMAX_TILES as i32).into(),
                ],
            )
            .map_err(|e| format!("hy4_argmax_f32_stage2: {e}"))
    }
}

struct FastDfly<'c> {
    absorb_q: Function<'c>,
    absorbed_split: Function<'c>,
    absorbed_split_meta: Option<Function<'c>>,
    frequencies_meta: Option<Function<'c>>,
    selection_meta: Option<Function<'c>>,
    gather_meta: Option<Function<'c>>,
    split_merge: Function<'c>,
    project_v_gated: Function<'c>,
    wide_choose: Option<Function<'c>>,
    nvfp4_gemv: Option<Function<'c>>,
    nvfp4_gate_up_swiglu: Option<Function<'c>>,
    selection_fast: Option<Function<'c>>,
    rmsnorm_fast: Option<Function<'c>>,
    fp8_gemv_m1: Option<Function<'c>>,
    fp8_gemv_m1_v2: Option<Function<'c>>,
    fp8_gemm_m8_tc: Option<Function<'c>>,
    fp8_gemm_m8_tc_sk4: Option<Function<'c>>,
    argmax: Option<FastDflyArgmax<'c>>,
    absorbed: DeviceBuffer<'c, f32>,
    partial_out: DeviceBuffer<'c, f32>,
    partial_max: DeviceBuffer<'c, f32>,
    partial_den: DeviceBuffer<'c, f32>,
    context: DeviceBuffer<'c, f32>,
    // Per-layer selection buffers used only when zero-recapture runs with
    // `absorbed_split_meta` + `frequencies_meta` but without `selection_meta`.
    pre_selection: Option<([DeviceBuffer<'c, i32>; SLOTS], [DeviceBuffer<'c, i32>; SLOTS])>,
    w8_head: Option<FastDflyHead<'c>>,
}

impl<'c> FastDfly<'c> {
    const MAX_SPLITS: usize = 8;

    fn supports_zero_recapture(&self) -> bool {
        self.absorbed_split_meta.is_some() && self.frequencies_meta.is_some()
    }

    fn load(
        ctx: &'c Context,
        stream: &Stream<'c>,
        packs: &Path,
        w8_head_bytes: Option<(&[u8], &[u8])>,
        draft_vocab_ids: Option<&[i32]>,
    ) -> Result<Option<Self>, String> {
        let dir = packs.join("fast_dfly");
        if !dir.join("manifest.json").is_file() {
            return Ok(None);
        }
        use crate::executor::manifest::{KernelManifest, verify_cubins};
        let manifest = KernelManifest::read_native(&dir, "fast_dfly").map_err(err)?;
        let required = [
            "hy4_dfly_absorb_q_fast",
            "hy4_dfly_mla_absorbed_split",
            "hy4_dfly_mla_split_merge",
            "hy4_dfly_project_v_gated_fast",
        ];
        let specs: Vec<_> = required
            .iter()
            .map(|&name| {
                manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == name)
                    .ok_or_else(|| format!("missing fast_dfly kernel {name}"))
            })
            .collect::<Result<_, _>>()?;
        let images = verify_cubins(&dir, specs.iter().copied()).map_err(err)?;
        let module = ctx.load_module(&images[&specs[0].cubin].0).map_err(err)?;
        let absorb_q = module.get_function(required[0]).map_err(err)?;
        let absorbed_split = module.get_function(required[1]).map_err(err)?;
        let split_merge = module.get_function(required[2]).map_err(err)?;
        let project_v_gated = module.get_function(required[3]).map_err(err)?;
        let wide_choose = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_wide_choose_fast")
            .then(|| module.get_function("hy4_dfly_wide_choose_fast").map_err(err))
            .transpose()?;
        let nvfp4_gemv = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_nvfp4_gemv_fast")
            .then(|| module.get_function("hy4_dfly_nvfp4_gemv_fast").map_err(err))
            .transpose()?;
        let nvfp4_gate_up_swiglu = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_nvfp4_gate_up_swiglu_fast")
            .then(|| {
                module
                    .get_function("hy4_dfly_nvfp4_gate_up_swiglu_fast")
                    .map_err(err)
            })
            .transpose()?;
        let selection_fast = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_selection_fast")
            .then(|| module.get_function("hy4_dfly_selection_fast").map_err(err))
            .transpose()?;
        let rmsnorm_fast = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_rmsnorm_fast")
            .then(|| module.get_function("hy4_dfly_rmsnorm_fast").map_err(err))
            .transpose()?;
        let absorbed_split_meta = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_mla_absorbed_split_meta_fast")
            .then(|| {
                module
                    .get_function("hy4_dfly_mla_absorbed_split_meta_fast")
                    .map_err(err)
            })
            .transpose()?;
        let selection_meta = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_selection_meta_fast")
            .then(|| {
                module
                    .get_function("hy4_dfly_selection_meta_fast")
                    .map_err(err)
            })
            .transpose()?;
        let gather_meta = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_gather_meta_fast")
            .then(|| {
                module
                    .get_function("hy4_dfly_gather_meta_fast")
                    .map_err(err)
            })
            .transpose()?;
        let frequencies_meta = if manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_frequencies_meta_fast")
        {
            Some(
                module
                    .get_function("hy4_dfly_frequencies_meta_fast")
                    .map_err(err)?,
            )
        } else if packs.join("fast_mla").join("manifest.json").is_file() {
            let mla_dir = packs.join("fast_mla");
            let mla_manifest = KernelManifest::read_native(&mla_dir, "fast_mla").map_err(err)?;
            if let Some(spec) = mla_manifest
                .kernels
                .iter()
                .find(|k| k.name == "hy4_text_frequencies_meta_fast")
            {
                let mla_images = verify_cubins(&mla_dir, [spec]).map_err(err)?;
                Some(
                    ctx.load_module(&mla_images[&spec.cubin].0)
                        .map_err(err)?
                        .get_function("hy4_text_frequencies_meta_fast")
                        .map_err(err)?,
                )
            } else {
                None
            }
        } else {
            None
        };
        let pre_selection = if absorbed_split_meta.is_some()
            && frequencies_meta.is_some()
            && selection_meta.is_none()
        {
            let mut sel = Vec::with_capacity(SLOTS);
            let mut cnt = Vec::with_capacity(SLOTS);
            for _ in 0..SLOTS {
                sel.push(ctx.allocate::<i32>(MAX_SELECTED).map_err(err)?);
                cnt.push(ctx.allocate::<i32>(1).map_err(err)?);
            }
            Some((
                sel.try_into().map_err(|_| "dfly pre_selection alloc")?,
                cnt.try_into()
                    .map_err(|_| "dfly pre_selection count alloc")?,
            ))
        } else {
            None
        };

        let w8_head = if let Some((q_bytes, scale_bytes)) = w8_head_bytes
            && q_bytes.len() == VOCAB * HIDDEN
            && scale_bytes.len() == VOCAB * size_of::<f32>()
            && packs.join("fast_moe").join("manifest.json").is_file()
        {
            let moe_dir = packs.join("fast_moe");
            let moe_manifest = KernelManifest::read_native(&moe_dir, "fast_moe").map_err(err)?;
            let head_spec = moe_manifest
                .kernels
                .iter()
                .find(|k| k.name == "hy4_w8a16_head_gemv_f32")
                .ok_or("missing hy4_w8a16_head_gemv_f32 in fast_moe")?;
            let moe_images = verify_cubins(&moe_dir, [head_spec]).map_err(err)?;
            let head_mod = ctx.load_module(&moe_images[&head_spec.cubin].0).map_err(err)?;
            let gemv = head_mod
                .get_function("hy4_w8a16_head_gemv_f32")
                .map_err(err)?;
            let mut uploader = StagingUploader::new(ctx)?;
            let (q, scale, vocab_size, id_map, non_identity_map) = if let Some(ids) =
                draft_vocab_ids
            {
                let is_identity = validate_draft_vocab_ids(ids)?;
                let n = ids.len();
                let (q, scale) = if is_identity {
                    (
                        uploader.upload::<u8>(stream, &q_bytes[..n * HIDDEN])?,
                        uploader.upload::<f32>(stream, &scale_bytes[..n * size_of::<f32>()])?,
                    )
                } else {
                    let mut pruned_q = Vec::with_capacity(n * HIDDEN);
                    let mut pruned_scale = Vec::with_capacity(n * size_of::<f32>());
                    for &id in ids {
                        let row = id as usize;
                        pruned_q.extend_from_slice(&q_bytes[row * HIDDEN..(row + 1) * HIDDEN]);
                        pruned_scale.extend_from_slice(
                            &scale_bytes[row * size_of::<f32>()..(row + 1) * size_of::<f32>()],
                        );
                    }
                    (
                        uploader.upload::<u8>(stream, &pruned_q)?,
                        uploader.upload::<f32>(stream, &pruned_scale)?,
                    )
                };
                let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                let id_map_dev = uploader.upload::<i32>(stream, &id_bytes)?;
                (
                    q,
                    scale,
                    n,
                    Some(id_map_dev),
                    (!is_identity).then(|| ids.to_vec()),
                )
            } else {
                (
                    uploader.upload::<u8>(stream, q_bytes)?,
                    uploader.upload::<f32>(stream, scale_bytes)?,
                    VOCAB,
                    None,
                    None,
                )
            };
            uploader.finish()?;
            Some(FastDflyHead {
                q,
                scale,
                gemv,
                vocab_size,
                id_map,
                non_identity_map,
            })
        } else {
            if draft_vocab_ids.is_some() {
                return Err(
                    "--hy4-draft-vocab-limit requires rank-1 lm_head.sm80_w8a16_q/scale and fast_moe pack"
                        .into(),
                );
            }
            None
        };

        let argmax = if packs.join("fast_gemv").join("manifest.json").is_file() {
            let gemv_dir = packs.join("fast_gemv");
            let gemv_manifest =
                KernelManifest::read_native(&gemv_dir, "fast_gemv").map_err(err)?;
            let s1_spec = gemv_manifest
                .kernels
                .iter()
                .find(|k| k.name == "hy4_argmax_f32_stage1");
            let s2_spec = gemv_manifest
                .kernels
                .iter()
                .find(|k| k.name == "hy4_argmax_f32_stage2");
            if let (Some(s1), Some(s2)) = (s1_spec, s2_spec) {
                let gemv_images = verify_cubins(&gemv_dir, [s1, s2]).map_err(err)?;
                let m1 = ctx.load_module(&gemv_images[&s1.cubin].0).map_err(err)?;
                let stage1 = m1.get_function("hy4_argmax_f32_stage1").map_err(err)?;
                let stage2 = if s2.cubin == s1.cubin {
                    m1.get_function("hy4_argmax_f32_stage2").map_err(err)?
                } else {
                    ctx.load_module(&gemv_images[&s2.cubin].0)
                        .map_err(err)?
                        .get_function("hy4_argmax_f32_stage2")
                        .map_err(err)?
                };
                let mut zero_proposal = ctx.allocate_pinned::<u64>(SLOTS).map_err(err)?;
                zero_proposal.as_mut_slice().map_err(err)?.fill(0);
                Some(FastDflyArgmax {
                    stage1,
                    stage2,
                    partial_val: ctx.allocate(ARGMAX_TILES).map_err(err)?,
                    partial_idx: ctx.allocate(ARGMAX_TILES).map_err(err)?,
                    partial_fin: ctx.allocate(ARGMAX_TILES).map_err(err)?,
                    out_id: ctx.allocate(1).map_err(err)?,
                    out_fin: ctx.allocate(SLOTS).map_err(err)?,
                    zero_proposal,
                    fin_host: std::cell::RefCell::new(
                        ctx.allocate_pinned::<i32>(SLOTS).map_err(err)?,
                    ),
                    id_host: std::cell::RefCell::new(
                        ctx.allocate_pinned::<i32>(2).map_err(err)?,
                    ),
                })
            } else {
                None
            }
        } else {
            None
        };

        let (fp8_gemv_m1, fp8_gemv_m1_v2, fp8_gemm_m8_tc, fp8_gemm_m8_tc_sk4) =
            if packs.join("fast_fp8_ihc").join("manifest.json").is_file() {
                let fp8_dir = packs.join("fast_fp8_ihc");
                let fp8_manifest =
                    KernelManifest::read_native(&fp8_dir, "fast_fp8_ihc").map_err(err)?;
                let m1_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemv_m1_fast");
                let m1_v2_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemv_m1_v2_fast");
                let tc_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemm_m8_tc_fast");
                let sk4_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemm_m8_tc_sk4_fast");
                let mut specs_to_verify = Vec::new();
                if let Some(s) = m1_spec {
                    specs_to_verify.push(s);
                }
                if let Some(s) = m1_v2_spec {
                    specs_to_verify.push(s);
                }
                if let Some(s) = tc_spec {
                    specs_to_verify.push(s);
                }
                if let Some(s) = sk4_spec {
                    specs_to_verify.push(s);
                }
                if !specs_to_verify.is_empty() {
                    let fp8_images = verify_cubins(&fp8_dir, specs_to_verify).map_err(err)?;
                    let m1 = m1_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemv_m1_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    let m1_v2 = m1_v2_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemv_m1_v2_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    let tc = tc_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemm_m8_tc_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    let sk4 = sk4_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemm_m8_tc_sk4_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    (m1, m1_v2, tc, sk4)
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        Ok(Some(Self {
            absorb_q,
            absorbed_split,
            absorbed_split_meta,
            frequencies_meta,
            selection_meta,
            gather_meta,
            split_merge,
            project_v_gated,
            wide_choose,
            nvfp4_gemv,
            nvfp4_gate_up_swiglu,
            selection_fast,
            rmsnorm_fast,
            fp8_gemv_m1,
            fp8_gemv_m1_v2,
            fp8_gemm_m8_tc,
            fp8_gemm_m8_tc_sk4,
            argmax,
            absorbed: ctx.allocate(BLOCK * HEADS * KV_RANK).map_err(err)?,
            partial_out: ctx
                .allocate(BLOCK * HEADS * Self::MAX_SPLITS * KV_RANK)
                .map_err(err)?,
            partial_max: ctx.allocate(BLOCK * HEADS * Self::MAX_SPLITS).map_err(err)?,
            partial_den: ctx.allocate(BLOCK * HEADS * Self::MAX_SPLITS).map_err(err)?,
            context: ctx.allocate(BLOCK * HEADS * KV_RANK).map_err(err)?,
            pre_selection,
            w8_head,
        }))
    }
}

enum ResolvedLinear<'c> {
    Bf16(DeviceBuffer<'c, u16>),
    Fp8 {
        codes: DeviceBuffer<'c, u8>,
        scales: DeviceBuffer<'c, f32>,
    },
    Nvfp4 {
        codes: DeviceBuffer<'c, u8>,
        scales: DeviceBuffer<'c, u8>,
        global: f32,
    },
}

impl<'c> ResolvedLinear<'c> {
    fn resolve(params: &BTreeMap<String, Parameter<'c>>, key: &str) -> Result<Self, String> {
        let name = format!("{key}.weight");
        match params.get(&name) {
            Some(Parameter::Bf16(w)) => Ok(Self::Bf16(w.share())),
            Some(Parameter::Codes(codes)) => {
                if let Some(Parameter::Scales(scales)) =
                    params.get(&format!("{name}_scale_inv"))
                {
                    Ok(Self::Fp8 {
                        codes: codes.share(),
                        scales: scales.share(),
                    })
                } else if let (Some(Parameter::Codes(scales)), Some(Parameter::Global(global))) = (
                    params.get(&format!("{name}_scale")),
                    params.get(&format!("{name}_scale_2")),
                ) {
                    Ok(Self::Nvfp4 {
                        codes: codes.share(),
                        scales: scales.share(),
                        global: *global,
                    })
                } else {
                    Err(format!("missing NVFP4 scales for {key}"))
                }
            }
            _ => Err(format!("missing resident draft matrix {name}")),
        }
    }

    fn is_bf16(&self) -> bool {
        matches!(self, Self::Bf16(_))
    }

    fn bf16(&self, name: &str) -> Result<&DeviceBuffer<'c, u16>, String> {
        match self {
            Self::Bf16(w) => Ok(w),
            _ => Err(format!("missing BF16 DFly parameter {name}")),
        }
    }
}

struct ResolvedMlp<'c> {
    gate: ResolvedLinear<'c>,
    up: ResolvedLinear<'c>,
    down: ResolvedLinear<'c>,
}

impl<'c> ResolvedMlp<'c> {
    fn resolve(params: &BTreeMap<String, Parameter<'c>>, key: &str) -> Result<Self, String> {
        Ok(Self {
            gate: ResolvedLinear::resolve(params, &format!("{key}.gate_proj"))?,
            up: ResolvedLinear::resolve(params, &format!("{key}.up_proj"))?,
            down: ResolvedLinear::resolve(params, &format!("{key}.down_proj"))?,
        })
    }
}

struct ResolvedLayer<'c> {
    input_layernorm: DeviceBuffer<'c, u16>,
    q_a_proj: ResolvedLinear<'c>,
    q_a_layernorm: DeviceBuffer<'c, u16>,
    q_b_proj: ResolvedLinear<'c>,
    kv_a_proj_with_mqa: ResolvedLinear<'c>,
    kv_a_layernorm: DeviceBuffer<'c, u16>,
    kv_b_proj: ResolvedLinear<'c>,
    linear_gate: ResolvedLinear<'c>,
    learnable_sink_param: DeviceBuffer<'c, u16>,
    o_proj: ResolvedLinear<'c>,
    post_proj_norm: DeviceBuffer<'c, u16>,
    post_attention_layernorm: DeviceBuffer<'c, u16>,
    mlp: ResolvedMlp<'c>,
}

struct ResolvedParams<'c> {
    mtp_enorm: DeviceBuffer<'c, u16>,
    mtp_hnorm: DeviceBuffer<'c, u16>,
    mtp_eh_proj: ResolvedLinear<'c>,
    mtp_gate: DeviceBuffer<'c, u16>,
    layers: [ResolvedLayer<'c>; SLOTS],
    final_norm: DeviceBuffer<'c, u16>,
    hc_hidden_norm: DeviceBuffer<'c, u16>,
    hc_embed_norm: DeviceBuffer<'c, u16>,
    hc_mlp: ResolvedMlp<'c>,
    confidence_weight: Option<DeviceBuffer<'c, u16>>,
    confidence_bias: Option<DeviceBuffer<'c, u16>>,
}

impl<'c> ResolvedParams<'c> {
    fn bf(params: &BTreeMap<String, Parameter<'c>>, key: &str) -> Result<DeviceBuffer<'c, u16>, String> {
        match params.get(key) {
            Some(Parameter::Bf16(b)) => Ok(b.share()),
            _ => Err(format!("missing BF16 DFly parameter {key}")),
        }
    }

    fn resolve(params: &BTreeMap<String, Parameter<'c>>) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(SLOTS);
        for layer in 0..SLOTS {
            let attn = format!("{layer}.self_attn");
            layers.push(ResolvedLayer {
                input_layernorm: Self::bf(params, &format!("{layer}.input_layernorm.weight"))?,
                q_a_proj: ResolvedLinear::resolve(params, &format!("{attn}.q_a_proj"))?,
                q_a_layernorm: Self::bf(params, &format!("{attn}.q_a_layernorm.weight"))?,
                q_b_proj: ResolvedLinear::resolve(params, &format!("{attn}.q_b_proj"))?,
                kv_a_proj_with_mqa: ResolvedLinear::resolve(
                    params,
                    &format!("{attn}.kv_a_proj_with_mqa"),
                )?,
                kv_a_layernorm: Self::bf(params, &format!("{attn}.kv_a_layernorm.weight"))?,
                kv_b_proj: ResolvedLinear::resolve(params, &format!("{attn}.kv_b_proj"))?,
                linear_gate: ResolvedLinear::resolve(params, &format!("{attn}.linear_gate"))?,
                learnable_sink_param: Self::bf(
                    params,
                    &format!("{attn}.learnable_sink_param"),
                )?,
                o_proj: ResolvedLinear::resolve(params, &format!("{attn}.o_proj"))?,
                post_proj_norm: Self::bf(params, &format!("{attn}.post_proj_norm.weight"))?,
                post_attention_layernorm: Self::bf(
                    params,
                    &format!("{layer}.post_attention_layernorm.weight"),
                )?,
                mlp: ResolvedMlp::resolve(params, &format!("{layer}.mlp"))?,
            });
        }
        Ok(Self {
            mtp_enorm: Self::bf(params, "mtp_fusion.enorm.weight")?,
            mtp_hnorm: Self::bf(params, "mtp_fusion.hnorm.weight")?,
            mtp_eh_proj: ResolvedLinear::resolve(params, "mtp_fusion.eh_proj")?,
            mtp_gate: Self::bf(params, "mtp_fusion.gate")?,
            layers: layers
                .try_into()
                .map_err(|_| "missing DFly layer parameters")?,
            final_norm: Self::bf(params, "final_norm.weight")?,
            hc_hidden_norm: Self::bf(params, "hidden_correction.hidden_norm.weight")?,
            hc_embed_norm: Self::bf(params, "hidden_correction.embed_norm.weight")?,
            hc_mlp: ResolvedMlp::resolve(params, "hidden_correction")?,
            confidence_weight: Self::bf(params, "confidence_head.proj.weight").ok(),
            confidence_bias: Self::bf(params, "confidence_head.proj.bias").ok(),
        })
    }
}

// Contiguous 16-byte little-endian layout for zero-recapture DFly2 CUDA Graph steps:
//   [0..4)   : past: i32   (input.prefix.len, for hy4_dfly_selection_meta_fast)
//   [4..8)   : pos: i32    (input.prefix.position, for hy4_dfly_frequencies_meta_fast)
//   [8..12)  : upper: i32  (bucketed upper <= MAX_SELECTED, for hy4_dfly_mla_absorbed_split_meta_fast)
//   [12..16) : reserved padding (0)
const DFLY_META_PAST_OFFSET: usize = 0;
const DFLY_META_POS_OFFSET: usize = 4;
const DFLY_META_UPPER_OFFSET: usize = 8;
const DFLY_META_BYTES: usize = 16;
const PROPOSAL_GRAPH_CACHE_CAPACITY: usize = 16;

fn dfly_past_bucket(prefix_len: usize) -> usize {
    let clamped = prefix_len.min(MAX_SELECTED);
    if clamped <= 64 {
        64
    } else if clamped <= 256 {
        256
    } else if clamped <= 512 {
        512
    } else if clamped <= 1024 {
        1024
    } else {
        MAX_SELECTED
    }
}

struct DflyStepMeta<'ctx> {
    host: RefCell<crate::cuda::PinnedBuffer<'ctx, u8>>,
    device: DeviceBuffer<'ctx, u8>,
    anchor_host: RefCell<crate::cuda::PinnedBuffer<'ctx, u64>>,
    event: RefCell<Option<crate::cuda::Event<'ctx>>>,
}

impl<'ctx> DflyStepMeta<'ctx> {
    fn new(ctx: &'ctx Context) -> Result<Self, String> {
        let mut host = ctx.allocate_pinned::<u8>(DFLY_META_BYTES).map_err(err)?;
        host.as_mut_slice().map_err(err)?.fill(0);
        let mut anchor_host = ctx.allocate_pinned::<u64>(SLOTS).map_err(err)?;
        anchor_host.as_mut_slice().map_err(err)?.fill(0);
        Ok(Self {
            host: RefCell::new(host),
            device: ctx.allocate::<u8>(DFLY_META_BYTES).map_err(err)?,
            anchor_host: RefCell::new(anchor_host),
            event: RefCell::new(None),
        })
    }

    fn wait_host_ready(&self) -> Result<(), String> {
        if let Some(ev) = self.event.borrow_mut().take() {
            ev.synchronize().map_err(err)?;
        }
        Ok(())
    }

    fn stage_and_upload_async(
        &self,
        stream: &Stream<'ctx>,
        past: i32,
        pos: i32,
        upper: i32,
        anchor: Option<i32>,
        proposal: &DeviceBuffer<'ctx, u64>,
    ) -> Result<(), String> {
        self.wait_host_ready()?;
        {
            let mut host = self.host.borrow_mut();
            let buf = host.as_mut_slice().map_err(err)?;
            buf[DFLY_META_PAST_OFFSET..DFLY_META_PAST_OFFSET + 4]
                .copy_from_slice(&past.to_le_bytes());
            buf[DFLY_META_POS_OFFSET..DFLY_META_POS_OFFSET + 4]
                .copy_from_slice(&pos.to_le_bytes());
            buf[DFLY_META_UPPER_OFFSET..DFLY_META_UPPER_OFFSET + 4]
                .copy_from_slice(&upper.to_le_bytes());
            buf[12..16].fill(0);
        }
        {
            let host = self.host.borrow();
            stream
                .copy_from_host_async(&host, &self.device)
                .map_err(err)?;
        }
        if let Some(anchor_id) = anchor {
            {
                let mut anchor_buf = self.anchor_host.borrow_mut();
                let slice = anchor_buf.as_mut_slice().map_err(err)?;
                slice.fill(0);
                slice[0] = anchor_id as u64;
            }
            let anchor_buf = self.anchor_host.borrow();
            stream
                .copy_from_host_prefix_async(&anchor_buf, proposal, SLOTS)
                .map_err(err)?;
        }
        *self.event.borrow_mut() = Some(stream.record_event().map_err(err)?);
        Ok(())
    }

    fn past_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(DFLY_META_PAST_OFFSET).map_err(err)
    }

    fn pos_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(DFLY_META_POS_OFFSET).map_err(err)
    }

    fn upper_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(DFLY_META_UPPER_OFFSET).map_err(err)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProposalGraphKey {
    sampling_mode: u8,
    greedy: bool,
    active_vocab: usize,
    uses_w8_head: bool,
    uses_fast_dfly: bool,
    zero_recapture: bool,
    past_bucket: usize,
    splits: usize,
    cache_addr: u64,
    head_addr: u64,
    hidden_offset: u64,
    selection_offsets: [u64; SLOTS],
    explicit_tokens_mask: u8,
}

struct ProposalGraphEntry<'ctx> {
    key: ProposalGraphKey,
    exec: GraphExec<'ctx>,
}

struct ProposalGraphState<'ctx> {
    enabled: bool,
    entries: Vec<ProposalGraphEntry<'ctx>>,
    captures: u64,
    updates: u64,
    reinstantiations: u64,
    replays: u64,
    launches: u64,
}

impl<'ctx> ProposalGraphState<'ctx> {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: Vec::with_capacity(PROPOSAL_GRAPH_CACHE_CAPACITY),
            captures: 0,
            updates: 0,
            reinstantiations: 0,
            replays: 0,
            launches: 0,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn touch(&mut self, index: usize) {
        let last = self.entries.len() - 1;
        if index != last {
            let entry = self.entries.remove(index);
            self.entries.push(entry);
        }
    }

    fn find_mru(&mut self, key: &ProposalGraphKey) -> Option<&mut ProposalGraphEntry<'ctx>> {
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        self.touch(pos);
        self.entries.last_mut()
    }

    fn insert_mru(&mut self, key: ProposalGraphKey, exec: GraphExec<'ctx>) -> &GraphExec<'ctx> {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.entries[pos].exec = exec;
            self.touch(pos);
        } else {
            if self.entries.len() >= PROPOSAL_GRAPH_CACHE_CAPACITY {
                self.entries.remove(0);
            }
            self.entries.push(ProposalGraphEntry { key, exec });
        }
        &self.entries.last().expect("inserted proposal graph").exec
    }
}

pub struct ResidentDfly<'ctx> {
    // The graph only references allocations and kernels owned by this model.
    correction_graph: Option<GraphExec<'ctx>>,
    proposal_graph: RefCell<ProposalGraphState<'ctx>>,
    step_meta: DflyStepMeta<'ctx>,
    ctx: &'ctx Context,
    resolved: ResolvedParams<'ctx>,
    kernels: Kernels<'ctx>,
    ordered_head: Projection<'ctx>,
    backend: Backend,
    scratch: Scratch<'ctx>,
    embeddings: Embeddings<'ctx>,
    inverse: DeviceBuffer<'ctx, f32>,
    kv_projection: Option<kv_projection::Candidate<'ctx>>,
    fast_dfly: Option<FastDfly<'ctx>>,
}

impl<'c> ResidentDfly<'c> {
    /// Upload checkpoint-native codes/scales to GPU1 once. The target owns
    /// the BF16 vocabulary head. This model owns its own authenticated GPU1 embedding.
    pub fn load(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
    ) -> Result<Self, String> {
        Self::load_with_backend(model, ctx, stream, pack, Backend::CudaOrdered)
    }

    /// CudaOrdered matches the pinned reduction order. Cuda selects the tensor-core candidate.
    pub fn load_with_backend(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
    ) -> Result<Self, String> {
        Self::load_with_projections(model, ctx, stream, pack, backend, None, None)
    }

    pub(crate) fn load_with_projections(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
        head: Option<&ProposalHeadSource>,
        kv_projection: Option<&KvProjectionSource>,
    ) -> Result<Self, String> {
        if kv_projection.is_some() && backend != Backend::CudaOrdered {
            return Err("DFly KV projection requires ordered projections".into());
        }
        let candidate = kv_projection.map(|source| source.bind(ctx)).transpose()?;
        let mut resident = Self::load_embeddings(
            model, ctx, stream, pack, backend, None, 0, head.map(ProposalHeadSource::image),
        )?;
        resident.kv_projection = candidate;
        Ok(resident)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_embeddings(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
        rows: Option<&[(i32, &[u8])]>,
        additional_device_bytes: u64,
        head: Option<&crate::executor::hy4_resident::OrderedHeadSingletonSource>,
    ) -> Result<Self, String> {
        if !backend.uses_cuda() {
            return Err("resident DFly requires a CUDA projection backend".into());
        }
        let device = ctx.device_info();
        if (
            device.compute_capability_major,
            device.compute_capability_minor,
        ) != (8, 0)
        {
            return Err("resident DFly requires SM80".into());
        }
        let footprint = model.resident_memory(rows.map(|r| r.len()))?;
        let kernels = Kernels::bind(pack, ctx)?;
        let ordered_head = Projection::load(ctx, head)?;
        // Modules are loaded first so the actual free byte count reflects their driver allocations.
        // A standalone capture also owns a target head, compact KV arena and optional BLAS workspace.
        let (free, _) = ctx.memory_info().map_err(err)?;
        footprint.require_available(free as u64, additional_device_bytes)?;
        let mut uploader = StagingUploader::new(ctx)?;
        let mut params = BTreeMap::new();
        for (key, dtype, shape, data) in model.weights.tensors() {
            let parameter = match dtype {
                DType::Bf16 => Parameter::Bf16(uploader.upload(stream, data)?),
                DType::Fp8E4m3 | DType::U8 => Parameter::Codes(uploader.upload(stream, data)?),
                DType::F32 if shape.is_empty() => {
                    Parameter::Global(f32::from_le_bytes(data.try_into().unwrap()))
                }
                DType::F32 => Parameter::Scales(uploader.upload(stream, data)?),
                other => return Err(format!("invalid resident DFly dtype {other:?} for {key}")),
            };
            params.insert(key.to_owned(), parameter);
        }
        let embeddings = if let Some(rows) = rows {
            let mut lookup = vec![-1i32; VOCAB];
            let mut bytes = Vec::with_capacity(rows.len() * HIDDEN * 2);
            for (i, &(id, row)) in rows.iter().enumerate() {
                if model.weights.embedding_row(id)? != row || lookup[id as usize] != -1 {
                    return Err("unmatched or duplicate captured DFly embedding row".into());
                }
                lookup[id as usize] = i as i32;
                bytes.extend_from_slice(row);
            }
            let mask_row = usize::try_from(lookup[MASK_TOKEN as usize])
                .map_err(|_| "missing captured DFly mask embedding")?;
            let offsets = lookup
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            Embeddings {
                weights: uploader.upload(stream, &bytes)?,
                lookup: Some(uploader.upload(stream, &offsets)?),
                mask_row,
            }
        } else {
            Embeddings {
                weights: uploader.upload(stream, model.weights.embedding_bytes())?,
                lookup: None,
                mask_row: MASK_TOKEN as usize,
            }
        };
        let inverse_bytes = crate::executor::hy4_resident::indexed_inverse_frequencies()
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect::<Vec<_>>();
        let inverse = uploader.upload(stream, &inverse_bytes)?;
        uploader.finish()?;
        let resolved = ResolvedParams::resolve(&params)?;
        Ok(Self {
            correction_graph: None,
            proposal_graph: RefCell::new(ProposalGraphState::new(backend == Backend::Cuda)),
            step_meta: DflyStepMeta::new(ctx)?,
            ctx,
            resolved,
            kernels,
            ordered_head,
            backend,
            scratch: Scratch::new(ctx)?,
            embeddings,
            inverse,
            kv_projection: None,
            fast_dfly: None,
        })
    }

    /// Opt-in fast absorbed MLA + lossless W8A16 draft head (with optional pruned vocab)
    /// for `Backend::Cuda` (`--hy4-fast-decode`).
    pub(crate) fn install_fast_dfly(
        &mut self,
        stream: &Stream<'c>,
        packs: &Path,
        w8_head_bytes: Option<(&[u8], &[u8])>,
        draft_vocab_ids: Option<&[i32]>,
    ) -> Result<bool, String> {
        if self.backend != Backend::Cuda {
            return Ok(false);
        }
        self.fast_dfly = FastDfly::load(self.ctx, stream, packs, w8_head_bytes, draft_vocab_ids)?;
        if self.fast_dfly.is_some() {
            let mut state = self.proposal_graph.borrow_mut();
            state.clear();
            state.enabled = true;
        }
        Ok(self.fast_dfly.is_some())
    }

    #[allow(dead_code)]
    pub(crate) fn set_proposal_graph_enabled(&self, enabled: bool) {
        let mut state = self.proposal_graph.borrow_mut();
        state.enabled = enabled;
        if !enabled {
            state.clear();
        }
    }

    #[allow(dead_code)]
    pub(crate) fn proposal_graph_active(&self) -> bool {
        !self.proposal_graph.borrow().entries.is_empty()
    }

    #[allow(dead_code)]
    pub(crate) fn proposal_graph_stats(&self) -> (u64, u64, u64, u64) {
        let state = self.proposal_graph.borrow();
        (
            state.captures,
            state.updates,
            state.reinstantiations,
            state.launches,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn proposal_graph_replays(&self) -> u64 {
        self.proposal_graph.borrow().replays
    }

    pub(crate) fn draft_vocab_size(&self) -> usize {
        self.fast_dfly
            .as_ref()
            .and_then(|f| f.w8_head.as_ref())
            .map_or(VOCAB, |h| h.id_map.as_ref().map_or(h.vocab_size, DeviceBuffer::len))
    }

    pub(crate) fn prepare_correction_graph(&mut self, stream: &Stream<'c>) -> Result<bool, String> {
        if self.correction_graph.is_some() {
            return Ok(true);
        }
        if self.backend != Backend::CudaOrdered {
            return Err("DFly correction graph requires ordered projections".into());
        }
        let run = DeviceRun {
            model: self,
            stream,
            blas: None,
        };
        let captured = (|| {
            stream.begin_capture(CaptureMode::ThreadLocal).map_err(err)?;
            let submitted = run.correct_eager();
            let graph = stream.end_capture().map_err(err);
            let graph = submitted.and(graph)?;
            if graph.node_count().map_err(err)? != CORRECTION_GRAPH_NODES {
                return Err("unexpected DFly correction graph node count".into());
            }
            graph.instantiate().map_err(err)
        })();
        match captured {
            Ok(exec) => {
                self.correction_graph = Some(exec);
                Ok(true)
            }
            Err(error) if matches!(stream.capture_status(), Ok(CaptureStatus::None)) => {
                eprintln!("DFly correction graph unavailable; using eager correction: {error}");
                Ok(false)
            }
            Err(error) => Err(format!(
                "DFly correction capture left rank 1 stream unusable: {error}"
            )),
        }
    }

    pub(crate) fn correction_graph_active(&self) -> bool {
        self.correction_graph.is_some()
    }

    pub(crate) fn kv_projection_active(&self) -> bool {
        self.kv_projection.is_some()
    }

    /// `past` is the immutable view leased by CacheStore::begin_draft. Drain
    /// errors must retire the worker before its cache allocation is reused.
    pub fn propose(
        &self,
        target: &ResidentTarget<'c>,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String> {
        super::verify::check_sampling(&sampling)?;
        target.check_draft(past)?;
        if past.pending_anchor().is_some_and(|a| a != anchor as u32) {
            return Err("invalid committed DFly prefix or pending anchor".into());
        }
        let (ctx, stream, blas, workspace, cache) = target.rank1_device();
        if !std::ptr::eq(self.ctx, ctx) {
            return Err("DFly rank-1 CUDA context does not match the target".into());
        }
        let device = DeviceRun {
            model: self,
            stream,
            blas: Some((blas, workspace)),
        };
        let (prefix, n_pages) = {
            let mut pages_host = self.scratch.pages_host.borrow_mut();
            let slice = pages_host.as_mut_slice().map_err(err)?;
            DevicePrefix::committed_into(past, slice)?
        };
        let inputs = Inputs {
            cache,
            prefix: &prefix,
            head: target.rank1_head(),
        };
        let result = device.propose_with_pages(&inputs, Some(n_pages), anchor, sampling, None, None);
        match result {
            // `DeviceRun::propose` already synchronized the stream when reading the proposal record.
            Ok(block) => Ok(block),
            Err(error) => {
                let _fence = coarse::host("dfly_drain");
                match stream
                    .synchronize()
                    .map_err(|e| format!("failed to drain DFly rank-1 stream: {e}"))
                {
                    Ok(()) => Err(error),
                    Err(drain) => Err(format!("{error}; {drain}")),
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn mock_proposal_ids(&self, tokens: [u64; SLOTS]) {
        crate::cuda::ffi::mock::queue_download_contents(
            self.scratch.proposal.raw_address(),
            tokens.into_iter().flat_map(u64::to_le_bytes).collect(),
        );
    }

    #[cfg(test)]
    fn bf(&self, key: &str) -> Result<&DeviceBuffer<'c, u16>, String> {
        if let Some((layer_str, suffix)) = key.split_once('.')
            && let Ok(layer) = layer_str.parse::<usize>()
            && layer < SLOTS
        {
            let lw = &self.resolved.layers[layer];
            return match suffix {
                "self_attn.kv_b_proj.weight" => lw.kv_b_proj.bf16(key),
                "self_attn.kv_a_layernorm.weight" => Ok(&lw.kv_a_layernorm),
                "self_attn.q_a_layernorm.weight" => Ok(&lw.q_a_layernorm),
                "self_attn.learnable_sink_param" => Ok(&lw.learnable_sink_param),
                "self_attn.post_proj_norm.weight" => Ok(&lw.post_proj_norm),
                "input_layernorm.weight" => Ok(&lw.input_layernorm),
                "post_attention_layernorm.weight" => Ok(&lw.post_attention_layernorm),
                _ => Err(format!("missing BF16 DFly parameter {key}")),
            };
        }
        match key {
            "mtp_fusion.enorm.weight" => Ok(&self.resolved.mtp_enorm),
            "mtp_fusion.hnorm.weight" => Ok(&self.resolved.mtp_hnorm),
            "mtp_fusion.gate" => Ok(&self.resolved.mtp_gate),
            "final_norm.weight" => Ok(&self.resolved.final_norm),
            "hidden_correction.hidden_norm.weight" => Ok(&self.resolved.hc_hidden_norm),
            "hidden_correction.embed_norm.weight" => Ok(&self.resolved.hc_embed_norm),
            "confidence_head.proj.weight" => self
                .resolved
                .confidence_weight
                .as_ref()
                .ok_or_else(|| format!("missing BF16 DFly parameter {key}")),
            "confidence_head.proj.bias" => self
                .resolved
                .confidence_bias
                .as_ref()
                .ok_or_else(|| format!("missing BF16 DFly parameter {key}")),
            _ => Err(format!("missing BF16 DFly parameter {key}")),
        }
    }
}

#[derive(Clone, Copy)]
struct PairedLayer {
    selection: Span,
    // A capture can contain explicit individual positions. The resident store
    // always supplies signed, padded groups; both forms address the same KV.
    explicit_tokens: Option<usize>,
    kv: Span,
    page_stride: u64,
}

struct DevicePrefix {
    len: usize,
    position: usize,
    hidden: Span,
    layers: [PairedLayer; SLOTS],
    pages: Vec<u32>,
}

impl DevicePrefix {
    fn committed_into(past: &Committed<'_>, pages_dst: &mut [u32]) -> Result<(Self, usize), String> {
        let position = (past.origin() as usize)
            .checked_add(past.len())
            .ok_or("committed DFly position overflow")?;
        let n_pages = past.len().div_ceil(PAGE);
        if n_pages > pages_dst.len() {
            return Err("DFly prefix page table exceeds pinned scratch".into());
        }
        past.page_ids(0, &mut pages_dst[..n_pages]).map_err(err)?;
        let empty = PairedLayer {
            selection: Span {
                rank: 1,
                offset: 0,
                bytes: 0,
            },
            explicit_tokens: None,
            kv: Span {
                rank: 1,
                offset: 0,
                bytes: 0,
            },
            page_stride: 0,
        };
        let mut layers = [empty; SLOTS];
        for (i, &target_layer) in TARGET_LAYERS.iter().enumerate() {
            let indices = past
                .draft_selection(i)
                .ok_or("missing committed DFly indices")?;
            let layout = past
                .layout()
                .indexed_pages(target_layer)
                .ok_or("missing paired DFly KV")?;
            layers[i] = PairedLayer {
                selection: indices,
                explicit_tokens: None,
                kv: layout.kv,
                page_stride: layout.kv_stride,
            };
        }
        Ok((
            Self {
                len: past.len(),
                position,
                hidden: past.hidden().ok_or("missing committed target hidden")?,
                layers,
                pages: Vec::new(),
            },
            n_pages,
        ))
    }
}

#[cfg_attr(test, derive(Clone, Copy))]
struct Inputs<'a, 'c> {
    prefix: &'a DevicePrefix,
    cache: &'a DeviceBuffer<'c, u8>,
    head: &'a DeviceBuffer<'c, u16>,
}

struct DeviceRun<'a, 'c> {
    model: &'a ResidentDfly<'c>,
    stream: &'a Stream<'c>,
    blas: Option<(&'a Blas<'c>, &'a DeviceBuffer<'c, u8>)>,
}

impl<'c> DeviceRun<'_, 'c> {
    fn launch(&self, name: &str, grid: [u32; 3], args: &[KernelArg<'c, '_>]) -> Result<(), String> {
        self.model.kernels.launch(self.stream, name, grid, args)
    }

    fn norm_buf(
        &self,
        kernel: &str,
        gain: &DeviceBuffer<'c, u16>,
        x: KernelArg<'c, '_>,
        out: KernelArg<'c, '_>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        if self.model.backend == Backend::Cuda
            && let Some(fast_norm) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.rmsnorm_fast.as_ref())
        {
            let affine_fp32: i32 = i32::from(kernel == "dfly_mla_norm");
            return self
                .stream
                .launch(
                    fast_norm,
                    LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], 0),
                    &[x, gain.as_arg(), out, (width as i32).into(), affine_fp32.into()],
                )
                .map_err(|e| format!("hy4_dfly_rmsnorm_fast: {e}"));
        }
        self.launch(
            kernel,
            [rows as u32, 1, 1],
            &[x, gain.as_arg(), out, (width as i32).into()],
        )
    }

    fn mul_linear(
        &self,
        linear: &ResolvedLinear<'c>,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let w = match linear {
            ResolvedLinear::Bf16(w) => w,
            ResolvedLinear::Fp8 { codes, scales } => {
                let dst = &self.model.scratch.dequant;
                if dst.len() < n * k {
                    return Err("DFly dequant scratch too small".into());
                }
                if self.model.backend == Backend::Cuda {
                    if m == 1 && n % 128 == 0 && k % 128 == 0 {
                        if let Some(fp8_m1_v2) = self
                            .model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.fp8_gemv_m1_v2.as_ref())
                        {
                            return self
                                .stream
                                .launch(
                                    fp8_m1_v2,
                                    LaunchConfig::new([n.div_ceil(2) as u32, 1, 1], [128, 1, 1], 0),
                                    &[
                                        x.as_arg(),
                                        codes.as_arg(),
                                        scales.as_arg(),
                                        out.as_arg(),
                                        (n as i32).into(),
                                        (k as i32).into(),
                                    ],
                                )
                                .map_err(|e| format!("hy4_fp8_gemv_m1_v2_fast: {e}"));
                        }
                        if let Some(fp8_m1) = self
                            .model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.fp8_gemv_m1.as_ref())
                        {
                            return self
                                .stream
                                .launch(
                                    fp8_m1,
                                    LaunchConfig::new([n.div_ceil(4) as u32, 1, 1], [256, 1, 1], 0),
                                    &[
                                        x.as_arg(),
                                        codes.as_arg(),
                                        scales.as_arg(),
                                        out.as_arg(),
                                        (n as i32).into(),
                                        (k as i32).into(),
                                    ],
                                )
                                .map_err(|e| format!("hy4_fp8_gemv_m1_fast: {e}"));
                        }
                    }
                    if (2..=32).contains(&m)
                        && n % 128 == 0
                        && k % 128 == 0
                        && n < 8192
                        && k >= 2048
                        && let Some(fp8_sk4) = self
                            .model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.fp8_gemm_m8_tc_sk4.as_ref())
                    {
                        return self
                            .stream
                            .launch(
                                fp8_sk4,
                                LaunchConfig::new(
                                    [n.div_ceil(16) as u32, m.div_ceil(8) as u32, 1],
                                    [128, 1, 1],
                                    0,
                                ),
                                &[
                                    x.as_arg(),
                                    codes.as_arg(),
                                    scales.as_arg(),
                                    out.as_arg(),
                                    (m as i32).into(),
                                    (n as i32).into(),
                                    (k as i32).into(),
                                ],
                            )
                            .map_err(|e| format!("hy4_fp8_gemm_m8_tc_sk4_fast: {e}"));
                    }
                    if (2..=32).contains(&m)
                        && n % 128 == 0
                        && k % 128 == 0
                        && let Some(fp8_tc) = self
                            .model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.fp8_gemm_m8_tc.as_ref())
                    {
                        return self
                            .stream
                            .launch(
                                fp8_tc,
                                LaunchConfig::new(
                                    [n.div_ceil(64) as u32, m.div_ceil(8) as u32, 1],
                                    [128, 1, 1],
                                    0,
                                ),
                                &[
                                    x.as_arg(),
                                    codes.as_arg(),
                                    scales.as_arg(),
                                    out.as_arg(),
                                    (m as i32).into(),
                                    (n as i32).into(),
                                    (k as i32).into(),
                                ],
                            )
                            .map_err(|e| format!("hy4_fp8_gemm_m8_tc_fast: {e}"));
                    }
                    return self.launch(
                        "hy4_fp8_gemm",
                        [n.div_ceil(32) as u32, m.div_ceil(16) as u32, 1],
                        &[
                            x.as_arg(),
                            codes.as_arg(),
                            scales.as_arg(),
                            out.as_arg(),
                            (m as i32).into(),
                            (n as i32).into(),
                            (k as i32).into(),
                        ],
                    );
                }
                self.launch(
                    "dfly_expand_fp8",
                    [(n * k).div_ceil(128) as u32, 1, 1],
                    &[
                        codes.as_arg(),
                        scales.as_arg(),
                        dst.as_arg(),
                        (n as i32).into(),
                        (k as i32).into(),
                    ],
                )?;
                dst
            }
            ResolvedLinear::Nvfp4 {
                codes,
                scales,
                global,
            } => {
                let dst = &self.model.scratch.dequant;
                if dst.len() < n * k {
                    return Err("DFly dequant scratch too small".into());
                }
                if self.model.backend == Backend::Cuda
                    && k % 16 == 0
                    && let Some(nvfp4_gemv) = self
                        .model
                        .fast_dfly
                        .as_ref()
                        .and_then(|f| f.nvfp4_gemv.as_ref())
                {
                    return self
                        .stream
                        .launch(
                            nvfp4_gemv,
                            LaunchConfig::new(
                                [n.div_ceil(4) as u32, m.div_ceil(6) as u32, 1],
                                [128, 1, 1],
                                0,
                            ),
                            &[
                                x.as_arg(),
                                codes.as_arg(),
                                scales.as_arg(),
                                (*global).into(),
                                out.as_arg(),
                                (m as i32).into(),
                                (n as i32).into(),
                                (k as i32).into(),
                            ],
                        )
                        .map_err(|e| format!("hy4_dfly_nvfp4_gemv_fast: {e}"));
                }
                self.launch(
                    "dfly_nvfp4",
                    [((n * k / 2).div_ceil(128)) as u32, 1, 1],
                    &[
                        codes.as_arg(),
                        scales.as_arg(),
                        (*global).into(),
                        dst.as_arg(),
                        ((n * k) as i32).into(),
                    ],
                )?;
                dst
            }
        };
        if self.model.backend == Backend::CudaOrdered {
            let threads = if m == 1 { 16 * n } else { n };
            return self.launch(
                "dfly_ordered_matmul",
                [threads.div_ceil(128) as u32, m as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    out.as_arg(),
                    (m as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            );
        }
        let (blas, workspace) = self
            .blas
            .ok_or("missing cuBLAS for DFly tensor-core projections")?;
        blas.gemm_bf16(
            self.stream,
            workspace,
            x,
            w,
            out,
            m as u32,
            n as u32,
            k as u32,
        )
        .map_err(err)
    }

    fn add(
        &self,
        x: &DeviceBuffer<'c, u16>,
        delta: &DeviceBuffer<'c, u16>,
        scale: Option<&DeviceBuffer<'c, u16>>,
        n: usize,
    ) -> Result<(), String> {
        self.launch(
            "dfly_residual",
            [n.div_ceil(128) as u32, 1, 1],
            &[
                x.as_arg(),
                delta.as_arg(),
                scale.map_or_else(|| 0u64.into(), DeviceBuffer::as_arg),
                (n as i32).into(),
            ],
        )
    }

    fn mlp_resolved(
        &self,
        mlp: &ResolvedMlp<'c>,
        x: &DeviceBuffer<'c, u16>,
        m: usize,
        k: usize,
        inner: usize,
    ) -> Result<(), String> {
        let s = &self.model.scratch;
        if self.model.backend == Backend::Cuda
            && (1..=6).contains(&m)
            && inner % 4 == 0
            && k % 32 == 0
            && let Some(fused) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.nvfp4_gate_up_swiglu.as_ref())
            && let (
                ResolvedLinear::Nvfp4 {
                    codes: g_codes,
                    scales: g_scales,
                    global: g_global,
                },
                ResolvedLinear::Nvfp4 {
                    codes: u_codes,
                    scales: u_scales,
                    global: u_global,
                },
            ) = (&mlp.gate, &mlp.up)
        {
            self.stream
                .launch(
                    fused,
                    LaunchConfig::new(
                        [inner.div_ceil(4) as u32, m.div_ceil(6) as u32, 1],
                        [128, 1, 1],
                        0,
                    ),
                    &[
                        x.as_arg(),
                        g_codes.as_arg(),
                        g_scales.as_arg(),
                        (*g_global).into(),
                        u_codes.as_arg(),
                        u_scales.as_arg(),
                        (*u_global).into(),
                        s.gate.as_arg(),
                        (m as i32).into(),
                        (inner as i32).into(),
                        (k as i32).into(),
                    ],
                )
                .map_err(|e| format!("hy4_dfly_nvfp4_gate_up_swiglu_fast: {e}"))?;
            return self.mul_linear(&mlp.down, &s.gate, &s.delta, m, HIDDEN, inner);
        }
        self.mul_linear(&mlp.gate, x, &s.gate, m, inner, k)?;
        self.mul_linear(&mlp.up, x, &s.up, m, inner, k)?;
        self.launch(
            "dfly_swiglu",
            [(m * inner).div_ceil(128) as u32, 1, 1],
            &[s.gate.as_arg(), s.up.as_arg(), ((m * inner) as i32).into()],
        )?;
        self.mul_linear(&mlp.down, &s.gate, &s.delta, m, HIDDEN, inner)
    }

    fn embedding(
        &self,
        explicit: Option<i32>,
        proposal_slot: usize,
        sampling_slot: usize,
    ) -> Result<(), String> {
        let e = &self.model.embeddings;
        let s = &self.model.scratch;
        self.launch(
            "dfly_embedding",
            [(HIDDEN / 128) as u32, 1, 1],
            &[
                e.weights.as_arg(),
                e.lookup
                    .as_ref()
                    .map_or_else(|| 0u64.into(), DeviceBuffer::as_arg),
                s.proposal.as_arg(),
                s.token.as_arg(),
                explicit.unwrap_or(-1).into(),
                (proposal_slot as i32).into(),
                (sampling_slot as i32).into(),
            ],
        )
    }

    fn launch_selection(
        &self,
        layer: usize,
        input: &Inputs<'_, 'c>,
        selected_dst: &DeviceBuffer<'c, i32>,
        count_dst: &DeviceBuffer<'c, i32>,
        use_meta_past: bool,
    ) -> Result<(), String> {
        let pair = &input.prefix.layers[layer];
        let index_bytes = pair.explicit_tokens.map_or(512, |k| k.max(1)) * 4;
        if use_meta_past
            && self.model.backend == Backend::Cuda
            && let Some(sel_meta) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.selection_meta.as_ref())
        {
            return self
                .stream
                .launch(
                    sel_meta,
                    LaunchConfig::new([1, 1, 1], [128, 1, 1], 0),
                    &[
                        cache_arg(input.cache, pair.selection, index_bytes)?,
                        selected_dst.as_arg(),
                        count_dst.as_arg(),
                        self.model.step_meta.past_arg()?,
                        pair.explicit_tokens.map_or(-1, |n| n as i32).into(),
                    ],
                )
                .map_err(|e| format!("hy4_dfly_selection_meta_fast: {e}"));
        }
        let sel_args = [
            cache_arg(input.cache, pair.selection, index_bytes)?,
            selected_dst.as_arg(),
            count_dst.as_arg(),
            (input.prefix.len as i32).into(),
            pair.explicit_tokens.map_or(-1, |n| n as i32).into(),
        ];
        if self.model.backend == Backend::Cuda
            && let Some(sel_fast) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.selection_fast.as_ref())
        {
            self.stream
                .launch(sel_fast, LaunchConfig::new([1, 1, 1], [128, 1, 1], 0), &sel_args)
                .map_err(|e| format!("hy4_dfly_selection_fast: {e}"))
        } else {
            self.launch("dfly_selection", [1, 1, 1], &sel_args)
        }
    }

    fn attention(
        &self,
        layer: usize,
        input: &Inputs<'_, 'c>,
        sampling: Sampling,
        mut trace: Option<&mut Trace>,
        zero_recapture_upper: Option<usize>,
    ) -> Result<bool, String> {
        let s = &self.model.scratch;
        let lw = &self.model.resolved.layers[layer];
        self.norm_buf(
            "dfly_eager_norm",
            &lw.input_layernorm,
            s.hidden.as_arg(),
            s.norm.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        self.mul_linear(&lw.q_a_proj, &s.norm, &s.qa, BLOCK, 1024, HIDDEN)?;
        self.norm_buf(
            "dfly_mla_norm",
            &lw.q_a_layernorm,
            s.qa.as_arg(),
            s.qa.as_arg(),
            BLOCK,
            1024,
        )?;
        self.mul_linear(&lw.q_b_proj, &s.qa, &s.q, BLOCK, HEADS * QK, 1024)?;
        if let Some(tr) = trace.as_deref_mut() {
            self.trace_projection(tr, layer, "q_b_proj", (&s.qa, 1024), (&s.q, HEADS * QK))?;
        }
        self.launch(
            "hy4_apply_rope",
            [BLOCK as u32, HEADS as u32, 1],
            &[
                s.q.as_arg(),
                s.cosine.as_arg(),
                s.sine.as_arg(),
                s.q.as_arg(),
                (QK as i32).into(),
            ],
        )?;
        self.mul_linear(
            &lw.kv_a_proj_with_mqa,
            &s.norm,
            &s.raw,
            BLOCK,
            KV_RANK + ROPE,
            HIDDEN,
        )?;
        self.launch(
            "dfly_prepare_kv",
            [BLOCK as u32, 1, 1],
            &[
                s.raw.as_arg(),
                lw.kv_a_layernorm.as_arg(),
                s.cosine.as_arg(),
                s.sine.as_arg(),
                s.block_kv.as_arg(),
            ],
        )?;
        let pair = &input.prefix.layers[layer];
        let (selected_buf, selected_count_buf) = if zero_recapture_upper.is_some()
            && let Some(fast) = self.model.fast_dfly.as_ref()
            && fast.selection_meta.is_none()
            && let Some((layer_sel, layer_cnt)) = fast.pre_selection.as_ref()
        {
            (&layer_sel[layer], &layer_cnt[layer])
        } else {
            self.launch_selection(
                layer,
                input,
                &s.selected,
                &s.selected_count,
                zero_recapture_upper.is_some(),
            )?;
            (&s.selected, &s.selected_count)
        };
        let upper = zero_recapture_upper.unwrap_or_else(|| input.prefix.len.min(MAX_SELECTED));
        let rows = upper + BLOCK;
        if zero_recapture_upper.is_some()
            && self.model.backend == Backend::Cuda
            && let Some(gather_meta) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.gather_meta.as_ref())
        {
            self.stream
                .launch(
                    gather_meta,
                    LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], 0),
                    &[
                        cache_arg(input.cache, pair.kv, PAGE * (KV_RANK + ROPE) * 2)?,
                        s.pages.as_arg(),
                        selected_buf.as_arg(),
                        selected_count_buf.as_arg(),
                        s.block_kv.as_arg(),
                        s.latent.as_arg(),
                        s.rotary.as_arg(),
                        pair.page_stride.into(),
                        self.model.step_meta.upper_arg()?,
                    ],
                )
                .map_err(|e| format!("hy4_dfly_gather_meta_fast: {e}"))?;
        } else {
            self.launch(
                "dfly_gather",
                [rows as u32, 1, 1],
                &[
                    cache_arg(input.cache, pair.kv, PAGE * (KV_RANK + ROPE) * 2)?,
                    s.pages.as_arg(),
                    selected_buf.as_arg(),
                    selected_count_buf.as_arg(),
                    s.block_kv.as_arg(),
                    s.latent.as_arg(),
                    s.rotary.as_arg(),
                    pair.page_stride.into(),
                    (upper as i32).into(),
                ],
            )?;
        }
        if self.model.backend == Backend::Cuda
            && trace.is_none()
            && let Some(fast) = &self.model.fast_dfly
        {
            self.mul_linear(
                &lw.linear_gate,
                &s.norm,
                &s.gate,
                BLOCK,
                HEADS * QK,
                HIDDEN,
            )?;
            let kv_b = lw.kv_b_proj.bf16("kv_b_proj.weight")?;
            self.stream
                .launch(
                    &fast.absorb_q,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 8], [128, 1, 1], 0),
                    &[s.q.as_arg(), kv_b.as_arg(), fast.absorbed.as_arg()],
                )
                .map_err(err)?;
            let splits = (upper + BLOCK).div_ceil(256).clamp(1, FastDfly::MAX_SPLITS);
            if zero_recapture_upper.is_some()
                && let Some(split_meta) = fast.absorbed_split_meta.as_ref()
            {
                self.stream
                    .launch(
                        split_meta,
                        LaunchConfig::new(
                            [BLOCK as u32, HEADS as u32, splits as u32],
                            [128, 1, 1],
                            0,
                        ),
                        &[
                            s.q.as_arg(),
                            fast.absorbed.as_arg(),
                            s.latent.as_arg(),
                            s.rotary.as_arg(),
                            selected_count_buf.as_arg(),
                            fast.partial_out.as_arg(),
                            fast.partial_max.as_arg(),
                            fast.partial_den.as_arg(),
                            self.model.step_meta.upper_arg()?,
                        ],
                    )
                    .map_err(|e| format!("hy4_dfly_mla_absorbed_split_meta_fast: {e}"))?;
            } else {
                self.stream
                    .launch(
                        &fast.absorbed_split,
                        LaunchConfig::new(
                            [BLOCK as u32, HEADS as u32, splits as u32],
                            [128, 1, 1],
                            0,
                        ),
                        &[
                            s.q.as_arg(),
                            fast.absorbed.as_arg(),
                            s.latent.as_arg(),
                            s.rotary.as_arg(),
                            selected_count_buf.as_arg(),
                            fast.partial_out.as_arg(),
                            fast.partial_max.as_arg(),
                            fast.partial_den.as_arg(),
                            (upper as i32).into(),
                        ],
                    )
                    .map_err(err)?;
            }
            self.stream
                .launch(
                    &fast.split_merge,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 1], [128, 1, 1], 0),
                    &[
                        fast.partial_out.as_arg(),
                        fast.partial_max.as_arg(),
                        fast.partial_den.as_arg(),
                        lw.learnable_sink_param.as_arg(),
                        fast.context.as_arg(),
                        (splits as i32).into(),
                    ],
                )
                .map_err(err)?;
            self.stream
                .launch(
                    &fast.project_v_gated,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 8], [128, 1, 1], 0),
                    &[
                        fast.context.as_arg(),
                        kv_b.as_arg(),
                        s.gate.as_arg(),
                        s.up.as_arg(),
                    ],
                )
                .map_err(err)?;
            self.mul_linear(&lw.o_proj, &s.up, &s.delta, BLOCK, HIDDEN, HEADS * QK)?;
            self.norm_buf(
                "dfly_mla_norm",
                &lw.post_proj_norm,
                s.delta.as_arg(),
                s.delta.as_arg(),
                BLOCK,
                HIDDEN,
            )?;
            self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
            return Ok(false);
        }
        let projected = if let Some(candidate) = &self.model.kv_projection
            && self.model.backend == Backend::CudaOrdered
            && input.prefix.position == input.prefix.len
            && kv_projection::eligible([rows, HEADS * EXPANDED, KV_RANK])
            && kv_projection::qualified_sampler(sampling)
        {
            candidate.project(
                self,
                #[cfg(test)]
                layer,
                &s.latent,
                lw.kv_b_proj.bf16("kv_b_proj.weight")?,
                &s.expanded,
                rows,
            )?;
            true
        } else {
            self.mul_linear(
                &lw.kv_b_proj,
                &s.latent,
                &s.expanded,
                rows,
                HEADS * EXPANDED,
                KV_RANK,
            )?;
            false
        };
        self.mul_linear(
            &lw.linear_gate,
            &s.norm,
            &s.gate,
            BLOCK,
            HEADS * QK,
            HIDDEN,
        )?;
        if let Some(tr) = trace.as_deref_mut() {
            self.trace_projection(
                tr,
                layer,
                "linear_gate",
                (&s.norm, HIDDEN),
                (&s.gate, HEADS * QK),
            )?;
        }
        self.launch(
            "dfly_attention",
            [BLOCK as u32, HEADS as u32, 1],
            &[
                s.q.as_arg(),
                s.expanded.as_arg(),
                s.rotary.as_arg(),
                lw.learnable_sink_param.as_arg(),
                s.gate.as_arg(),
                s.selected_count.as_arg(),
                s.up.as_arg(),
                (upper as i32).into(),
                i32::from(self.model.backend == Backend::CudaOrdered).into(),
            ],
        )?;
        self.mul_linear(&lw.o_proj, &s.up, &s.delta, BLOCK, HIDDEN, HEADS * QK)?;
        if let Some(tr) = trace {
            self.trace_projection(tr, layer, "o_proj", (&s.up, HEADS * QK), (&s.delta, HIDDEN))?;
        }
        self.norm_buf(
            "dfly_mla_norm",
            &lw.post_proj_norm,
            s.delta.as_arg(),
            s.delta.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
        Ok(projected)
    }

    fn trace_projection(
        &self,
        trace: &mut Trace,
        layer: usize,
        name: &str,
        input: (&DeviceBuffer<'c, u16>, usize),
        output: (&DeviceBuffer<'c, u16>, usize),
    ) -> Result<(), String> {
        for (kind, (buf, w)) in [("input", input), ("output", output)] {
            trace.insert(
                format!("dfly.layer.{layer}.{name}.last_{kind}"),
                self.activation(buf, (BLOCK - 1) * w, 1, w)?,
            );
        }
        Ok(())
    }

    fn activation(
        &self,
        x: &DeviceBuffer<'c, u16>,
        offset: usize,
        rows: usize,
        width: usize,
    ) -> Result<Array, String> {
        let h = self
            .model
            .ctx
            .allocate_pinned::<u16>(rows * width)
            .map_err(err)?;
        self.stream.copy_to_host_range(x, offset, &h).map_err(err)?;
        let values = h
            .as_slice()
            .map_err(err)?
            .iter()
            .copied()
            .map(decode_bf16)
            .collect();
        Ok(Array::F32(vec![1, rows, width], values))
    }

    fn correct_eager(&self) -> Result<(), String> {
        let s = &self.model.scratch;
        let r = &self.model.resolved;
        self.norm_buf(
            "dfly_eager_norm",
            &r.hc_hidden_norm,
            s.norm.as_arg(),
            s.features.as_arg(),
            1,
            HIDDEN,
        )?;
        self.norm_buf(
            "dfly_eager_norm",
            &r.hc_embed_norm,
            s.token.as_arg(),
            s.features.as_arg_at(HIDDEN).map_err(err)?,
            1,
            HIDDEN,
        )?;
        self.mlp_resolved(&r.hc_mlp, &s.features, 1, 2 * HIDDEN, HIDDEN)?;
        self.add(&s.norm, &s.delta, None, HIDDEN)?;
        // `s.head_input` (FP32) is only consumed by `ordered_head`. Both W8A16 and
        // cuBLAS BF16 heads read `s.norm` directly, so skip the dead widen launch.
        let uses_bf16_head = self.model.backend == Backend::Cuda
            && (self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.w8_head.as_ref())
                .is_some()
                || self.blas.is_some());
        if uses_bf16_head {
            return Ok(());
        }
        self.launch(
            "dfly_widen",
            [(HIDDEN / 128) as u32, 1, 1],
            &[s.norm.as_arg(), s.head_input.as_arg(), (HIDDEN as i32).into()],
        )
    }

    fn correct(&self, row: usize) -> Result<(), String> {
        let s = &self.model.scratch;
        self.stream
            .copy_device_range(&s.hidden, row * HIDDEN, &s.norm, 0, HIDDEN)
            .map_err(err)?;
        // Current hidden and predecessor rows have been written on this stream.
        self.dispatch_correction()
    }

    fn dispatch_correction(&self) -> Result<(), String> {
        match &self.model.correction_graph {
            Some(exec) => self.stream.launch_graph(exec).map_err(err),
            None => self.correct_eager(),
        }
    }

    fn preplan_blas_for_capture(&self, upper: usize, uses_w8_head: bool) -> Result<(), String> {
        let Some((blas, workspace)) = self.blas else {
            return Ok(());
        };
        let ws = workspace.byte_len();
        let r = &self.model.resolved;
        let has_nvfp4_fast = self
            .model
            .fast_dfly
            .as_ref()
            .and_then(|f| f.nvfp4_gemv.as_ref())
            .is_some();
        let needs_blas = |lin: &ResolvedLinear<'c>| -> bool {
            lin.is_bf16() || (matches!(lin, ResolvedLinear::Nvfp4 { .. }) && !has_nvfp4_fast)
        };
        let preplan = |lin: &ResolvedLinear<'c>, m: usize, n: usize, k: usize| -> Result<(), String> {
            if needs_blas(lin) {
                blas.preplan_bf16(ws, m as u32, n as u32, k as u32)
                    .map_err(err)?;
            }
            Ok(())
        };
        preplan(&r.mtp_eh_proj, 1, HIDDEN, 2 * HIDDEN)?;
        for lw in &r.layers {
            preplan(&lw.q_a_proj, BLOCK, 1024, HIDDEN)?;
            preplan(&lw.q_b_proj, BLOCK, HEADS * QK, 1024)?;
            preplan(&lw.kv_a_proj_with_mqa, BLOCK, KV_RANK + ROPE, HIDDEN)?;
            if self.model.fast_dfly.is_none() {
                preplan(&lw.kv_b_proj, upper + BLOCK, HEADS * EXPANDED, KV_RANK)?;
            }
            preplan(&lw.linear_gate, BLOCK, HEADS * QK, HIDDEN)?;
            preplan(&lw.o_proj, BLOCK, HIDDEN, HEADS * QK)?;
            preplan(&lw.mlp.gate, BLOCK, INNER, HIDDEN)?;
            preplan(&lw.mlp.up, BLOCK, INNER, HIDDEN)?;
            preplan(&lw.mlp.down, BLOCK, HIDDEN, INNER)?;
        }
        preplan(&r.hc_mlp.gate, 1, HIDDEN, 2 * HIDDEN)?;
        preplan(&r.hc_mlp.up, 1, HIDDEN, 2 * HIDDEN)?;
        preplan(&r.hc_mlp.down, 1, HIDDEN, HIDDEN)?;
        if !uses_w8_head {
            blas.preplan_bf16_to_f32(ws, 1, VOCAB as u32, HIDDEN as u32)
                .map_err(err)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_proposal_compute(
        &self,
        input: &Inputs<'_, 'c>,
        anchor: i32,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        w8_head: Option<&FastDflyHead<'c>>,
        active_vocab: usize,
        fast_argmax: Option<&FastDflyArgmax<'c>>,
        emit_coarse: bool,
        zero_recapture_upper: Option<usize>,
    ) -> Result<usize, String> {
        let s = &self.model.scratch;
        let r = &self.model.resolved;
        let at = input.prefix.position;
        let backbone = emit_coarse
            .then(|| coarse::device(self.stream, "dfly_backbone", None))
            .flatten();
        if zero_recapture_upper.is_some() {
            // Anchor token ID was staged into s.proposal[0] before graph replay.
            self.embedding(None, 0, 0)?;
        } else {
            self.embedding(Some(anchor), 0, 0)?;
        }
        self.stream
            .copy_device_range(&s.token, 0, &s.hidden, 0, HIDDEN)
            .map_err(err)?;
        for i in 1..BLOCK {
            self.stream
                .copy_device_range(
                    &self.model.embeddings.weights,
                    self.model.embeddings.mask_row * HIDDEN,
                    &s.hidden,
                    i * HIDDEN,
                    HIDDEN,
                )
                .map_err(err)?;
        }
        self.norm_buf(
            "dfly_eager_norm",
            &r.mtp_enorm,
            s.token.as_arg(),
            s.features.as_arg(),
            1,
            HIDDEN,
        )?;
        self.norm_buf(
            "dfly_eager_norm",
            &r.mtp_hnorm,
            cache_arg(input.cache, input.prefix.hidden, HIDDEN * 2)?,
            s.features.as_arg_at(HIDDEN).map_err(err)?,
            1,
            HIDDEN,
        )?;
        self.mul_linear(&r.mtp_eh_proj, &s.features, &s.delta, 1, HIDDEN, 2 * HIDDEN)?;
        self.add(&s.hidden, &s.delta, Some(&r.mtp_gate), HIDDEN)?;
        if zero_recapture_upper.is_some()
            && let Some(freq_meta) = self
                .model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.frequencies_meta.as_ref())
        {
            self.stream
                .launch(
                    freq_meta,
                    LaunchConfig::new([BLOCK as u32, 1, 1], [128, 1, 1], 0),
                    &[
                        self.model.inverse.as_arg(),
                        s.cosine.as_arg(),
                        s.sine.as_arg(),
                        self.model.step_meta.pos_arg()?,
                        1i32.into(),
                    ],
                )
                .map_err(|e| format!("hy4_dfly_frequencies_meta_fast: {e}"))?;
        } else {
            self.launch(
                "hy4_text_frequencies",
                [BLOCK as u32, 1, 1],
                &[
                    self.model.inverse.as_arg(),
                    s.cosine.as_arg(),
                    s.sine.as_arg(),
                    (at as i32).into(),
                    1i32.into(),
                ],
            )?;
        }
        let mut kv_launches = 0;
        for layer in 0..SLOTS {
            kv_launches += usize::from(self.attention(
                layer,
                input,
                sampling,
                None,
                zero_recapture_upper,
            )?);
            let lw = &r.layers[layer];
            self.norm_buf(
                "dfly_eager_norm",
                &lw.post_attention_layernorm,
                s.hidden.as_arg(),
                s.norm.as_arg(),
                BLOCK,
                HIDDEN,
            )?;
            self.mlp_resolved(&lw.mlp, &s.norm, BLOCK, HIDDEN, INNER)?;
            self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
        }
        self.norm_buf(
            "dfly_eager_norm",
            &r.final_norm,
            s.hidden.as_arg(),
            s.hidden.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        drop(backbone);

        for i in 0..SLOTS {
            let correction = emit_coarse
                .then(|| coarse::device(self.stream, "dfly_correction", Some(i)))
                .flatten();
            if i != 0 {
                let explicit = teacher.map(|tokens| tokens[i - 1]);
                self.embedding(explicit, i - 1, i)?;
            }
            self.correct(i + 1)?;
            drop(correction);
            {
                let _head = emit_coarse
                    .then(|| coarse::device(self.stream, "dfly_head", Some(i)))
                    .flatten();
                if let Some(w8) = w8_head {
                    self.stream
                        .launch(
                            &w8.gemv,
                            LaunchConfig::new([(w8.vocab_size / 4) as u32, 1, 1], [128, 1, 1], 0),
                            &[
                                s.norm.as_arg(),
                                w8.q.as_arg(),
                                w8.scale.as_arg(),
                                s.logits.as_arg(),
                                1i32.into(),
                                (w8.vocab_size as i32).into(),
                                (HIDDEN as i32).into(),
                            ],
                        )
                        .map_err(err)?;
                } else if self.model.backend == Backend::Cuda
                    && let Some((blas, workspace)) = self.blas
                {
                    blas.gemm_bf16_to_f32(
                        self.stream,
                        workspace,
                        &s.norm,
                        input.head,
                        &s.logits,
                        1,
                        VOCAB as u32,
                        HIDDEN as u32,
                    )
                    .map_err(err)?;
                } else {
                    self.model
                        .ordered_head
                        .launch(self.stream, &s.head_input, input.head, &s.logits)?;
                }
            }
            let draw = emit_coarse
                .then(|| coarse::device(self.stream, "dfly_draw", Some(i)))
                .flatten();
            if let Some(argmax) = fast_argmax {
                argmax.launch(
                    self.stream,
                    &s.logits,
                    s.proposal.as_arg_at(i).map_err(err)?,
                    argmax.out_fin.as_arg_at(i).map_err(err)?,
                    active_vocab,
                )?;
            } else {
                let draw_pos = if zero_recapture_upper.is_some() && sampling.is_greedy() {
                    0u64
                } else {
                    (at + i + 1) as u64
                };
                DeviceSampler {
                    stream: self.stream,
                    kernels: &self.model.kernels,
                    logits: &s.logits,
                    shortlist: &s.shortlist,
                    proposal: &s.proposal,
                    weights: &s.weights,
                }
                .choose_with_fast(
                    i,
                    draw_pos,
                    &sampling,
                    self.model
                        .fast_dfly
                        .as_ref()
                        .and_then(|f| f.wide_choose.as_ref()),
                    active_vocab,
                )?;
            }
            drop(draw);
        }
        Ok(kv_launches)
    }

    fn can_zero_recapture_proposal(&self, input: &Inputs<'_, 'c>, sampling: Sampling) -> bool {
        sampling.is_greedy()
            && input
                .prefix
                .layers
                .iter()
                .all(|l| l.explicit_tokens.is_none())
            && self
                .model
                .fast_dfly
                .as_ref()
                .is_some_and(FastDfly::supports_zero_recapture)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_proposal_graphed(
        &self,
        input: &Inputs<'_, 'c>,
        anchor: i32,
        sampling: Sampling,
        w8_head: Option<&FastDflyHead<'c>>,
        active_vocab: usize,
        fast_argmax: Option<&FastDflyArgmax<'c>>,
    ) -> Result<usize, String> {
        if crate::cuda::profile::is_active() {
            return self.enqueue_proposal_compute(
                input,
                anchor,
                sampling,
                None,
                w8_head,
                active_vocab,
                fast_argmax,
                false,
                None,
            );
        }
        let zero_recapture = self.can_zero_recapture_proposal(input, sampling);
        let upper_bucket = if zero_recapture {
            dfly_past_bucket(input.prefix.len)
        } else {
            input.prefix.len.min(MAX_SELECTED)
        };
        let splits = if zero_recapture {
            (upper_bucket + BLOCK)
                .div_ceil(256)
                .clamp(1, FastDfly::MAX_SPLITS)
        } else {
            0
        };
        let sampling_mode = if fast_argmax.is_some() {
            0
        } else if !sampling.is_greedy() && sampling.top_k as usize > TOP_K_MAX {
            2
        } else {
            1
        };
        let mut explicit_tokens_mask = 0u8;
        let mut selection_offsets = [0u64; SLOTS];
        for (i, layer) in input.prefix.layers.iter().enumerate() {
            if layer.explicit_tokens.is_some() {
                explicit_tokens_mask |= 1u8 << i;
            }
            selection_offsets[i] = layer.selection.offset;
        }
        let key = ProposalGraphKey {
            sampling_mode,
            greedy: sampling.is_greedy(),
            active_vocab,
            uses_w8_head: w8_head.is_some(),
            uses_fast_dfly: self.model.fast_dfly.is_some(),
            zero_recapture,
            past_bucket: if zero_recapture { upper_bucket } else { 0 },
            splits,
            cache_addr: input.cache.raw_address(),
            head_addr: input.head.raw_address(),
            hidden_offset: input.prefix.hidden.offset,
            selection_offsets,
            explicit_tokens_mask,
        };

        if zero_recapture {
            // Upload 16-byte DflyStepMeta (+ anchor into s.proposal[0]) with event sync,
            // then replay cached GraphExec directly with zero recapture and zero cuGraphExecUpdate_v2.
            self.model.step_meta.stage_and_upload_async(
                self.stream,
                input.prefix.len as i32,
                input.prefix.position as i32,
                upper_bucket as i32,
                Some(anchor),
                &self.model.scratch.proposal,
            )?;
            if let Some(fast) = self.model.fast_dfly.as_ref()
                && fast.selection_meta.is_none()
                && let Some((layer_sel, layer_cnt)) = fast.pre_selection.as_ref()
            {
                for layer in 0..SLOTS {
                    self.launch_selection(layer, input, &layer_sel[layer], &layer_cnt[layer], false)?;
                }
            }
            let mut state = self.model.proposal_graph.borrow_mut();
            if let Some(entry) = state.find_mru(&key) {
                self.stream.launch_graph(&entry.exec).map_err(err)?;
                state.replays += 1;
                state.launches += 1;
                return Ok(0);
            }
            drop(state);
        }

        self.preplan_blas_for_capture(upper_bucket, w8_head.is_some())?;

        let mut fallback_reason: Option<String> = None;
        if let Err(begin_err) = self.stream.begin_capture(CaptureMode::ThreadLocal) {
            if matches!(self.stream.capture_status(), Ok(CaptureStatus::None)) {
                fallback_reason = Some(format!("begin_capture: {begin_err}"));
            } else {
                return Err(format!("DFly proposal capture failed to start: {begin_err}"));
            }
        }

        if let Some(reason) = fallback_reason {
            let mut state = self.model.proposal_graph.borrow_mut();
            state.enabled = false;
            state.clear();
            drop(state);
            eprintln!("DFly proposal graph unavailable; using eager proposal: {reason}");
            return self.enqueue_proposal_compute(
                input,
                anchor,
                sampling,
                None,
                w8_head,
                active_vocab,
                fast_argmax,
                false,
                None,
            );
        }

        let submitted = self.enqueue_proposal_compute(
            input,
            anchor,
            sampling,
            None,
            w8_head,
            active_vocab,
            fast_argmax,
            false,
            zero_recapture.then_some(upper_bucket),
        );
        let captured = self.stream.end_capture();
        let (kv_launches, graph) = match (submitted, captured) {
            (Ok(kv), Ok(graph)) => (kv, graph),
            (Err(body_err), Ok(_)) => return Err(body_err),
            (_, Err(end_err)) => {
                if matches!(self.stream.capture_status(), Ok(CaptureStatus::None)) {
                    let mut state = self.model.proposal_graph.borrow_mut();
                    state.enabled = false;
                    state.clear();
                    drop(state);
                    eprintln!(
                        "DFly proposal graph capture failed; falling back to eager proposal: {end_err}"
                    );
                    return self.enqueue_proposal_compute(
                        input,
                        anchor,
                        sampling,
                        None,
                        w8_head,
                        active_vocab,
                        fast_argmax,
                        false,
                        None,
                    );
                }
                return Err(format!(
                    "DFly proposal capture left rank 1 stream unusable: {end_err}"
                ));
            }
        };

        let mut state = self.model.proposal_graph.borrow_mut();
        if zero_recapture {
            match graph.instantiate() {
                Ok(exec) => {
                    let exec = state.insert_mru(key, exec);
                    self.stream.launch_graph(exec).map_err(err)?;
                    state.captures += 1;
                    state.launches += 1;
                    return Ok(kv_launches);
                }
                Err(inst_err) => {
                    if matches!(self.stream.capture_status(), Ok(CaptureStatus::None)) {
                        state.enabled = false;
                        state.clear();
                        drop(state);
                        eprintln!(
                            "DFly proposal graph instantiate failed; falling back to eager proposal: {inst_err}"
                        );
                        return self.enqueue_proposal_compute(
                            input,
                            anchor,
                            sampling,
                            None,
                            w8_head,
                            active_vocab,
                            fast_argmax,
                            false,
                            None,
                        );
                    }
                    return Err(format!("DFly proposal graph instantiate failed: {inst_err}"));
                }
            }
        }

        let matched = state.find_mru(&key).is_some();
        let need_instantiate = if matched {
            let entry = state.entries.last_mut().expect("matched proposal graph");
            match entry.exec.update(&graph) {
                Ok(GraphUpdateResult::Success) => {
                    state.updates += 1;
                    false
                }
                _ => true,
            }
        } else {
            true
        };
        if need_instantiate {
            match graph.instantiate() {
                Ok(exec) => {
                    state.insert_mru(key, exec);
                    if matched {
                        state.reinstantiations += 1;
                    } else {
                        state.captures += 1;
                    }
                }
                Err(inst_err) => {
                    if matches!(self.stream.capture_status(), Ok(CaptureStatus::None)) {
                        state.enabled = false;
                        state.clear();
                        drop(state);
                        eprintln!(
                            "DFly proposal graph instantiate failed; falling back to eager proposal: {inst_err}"
                        );
                        return self.enqueue_proposal_compute(
                            input,
                            anchor,
                            sampling,
                            None,
                            w8_head,
                            active_vocab,
                            fast_argmax,
                            false,
                            None,
                        );
                    }
                    return Err(format!("DFly proposal graph instantiate failed: {inst_err}"));
                }
            }
        }
        let exec = &state.entries.last().expect("cached proposal graph").exec;
        self.stream.launch_graph(exec).map_err(err)?;
        state.launches += 1;
        Ok(kv_launches)
    }

    fn propose(
        &self,
        input: &Inputs<'_, 'c>,
        anchor: i32,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        trace: Option<&mut Trace>,
    ) -> Result<DraftBlock, String> {
        self.propose_with_pages(input, None, anchor, sampling, teacher, trace)
    }

    fn propose_with_pages(
        &self,
        input: &Inputs<'_, 'c>,
        staged_pages: Option<usize>,
        anchor: i32,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        mut trace: Option<&mut Trace>,
    ) -> Result<DraftBlock, String> {
        let s = &self.model.scratch;
        let r = &self.model.resolved;
        let at = input.prefix.position;
        if input.prefix.len == 0
            || at < input.prefix.len
            || at > MAX_POSITIONS - BLOCK
            || !(0..VOCAB as i32).contains(&anchor)
        {
            return Err("invalid committed DFly prefix or pending anchor".into());
        }
        let n_pages = match staged_pages {
            Some(n) => n,
            None => {
                let n = input.prefix.pages.len();
                let mut pages = s.pages_host.borrow_mut();
                if n > pages.len() {
                    return Err("DFly prefix page table exceeds pinned scratch".into());
                }
                pages
                    .as_mut_slice()
                    .map_err(err)?[..n]
                    .copy_from_slice(&input.prefix.pages);
                n
            }
        };
        let block = coarse::device(self.stream, "dfly_block", None);
        {
            let pages = s.pages_host.borrow();
            self.stream
                .copy_from_host_prefix_async(&pages, &s.pages, n_pages)
                .map_err(err)?;
        }

        let w8_head = if self.model.backend == Backend::Cuda {
            self.model
                .fast_dfly
                .as_ref()
                .and_then(|f| f.w8_head.as_ref())
                .filter(|w8| trace.is_none() || w8.vocab_size == VOCAB)
        } else {
            None
        };
        let active_vocab = w8_head.map_or(VOCAB, |w8| w8.vocab_size);
        let remap_ids = w8_head.and_then(FastDflyHead::non_identity_map);
        let fast_argmax = if sampling.is_greedy()
            && self.model.backend == Backend::Cuda
            && trace.is_none()
        {
            self.model.fast_dfly.as_ref().and_then(|f| f.argmax.as_ref())
        } else {
            None
        };
        let use_proposal_graph = self.model.backend == Backend::Cuda
            && trace.is_none()
            && teacher.is_none()
            && remap_ids.is_none()
            && !coarse::enabled()
            && !crate::cuda::profile::is_active()
            && self.model.proposal_graph.borrow().enabled;
        let zero_recapture_graph =
            use_proposal_graph && self.can_zero_recapture_proposal(input, sampling);

        if let Some(argmax) = fast_argmax
            && remap_ids.is_none()
            && !zero_recapture_graph
        {
            // Zero the upper 32 bits of s.proposal[0..SLOTS] once so stage-2 i32 writes
            // produce exact u64 token IDs directly readable by dfly_embedding on device.
            // (On the zero-recapture graph path, DflyStepMeta::stage_and_upload_async writes
            // [anchor, 0, 0, 0, 0] directly into s.proposal[0..SLOTS].)
            self.stream
                .copy_from_host_prefix_async(&argmax.zero_proposal, &s.proposal, SLOTS)
                .map_err(err)?;
        }

        let mut corrected = Vec::new();
        let mut logits = Vec::new();
        let mut remapped_greedy = [0u64; SLOTS];
        let kv_launches = if use_proposal_graph {
            self.run_proposal_graphed(input, anchor, sampling, w8_head, active_vocab, fast_argmax)?
        } else if trace.is_none() && remap_ids.is_none() {
            self.enqueue_proposal_compute(
                input,
                anchor,
                sampling,
                teacher,
                w8_head,
                active_vocab,
                fast_argmax,
                true,
                None,
            )?
        } else {
            let backbone = coarse::device(self.stream, "dfly_backbone", None);
            self.embedding(Some(anchor), 0, 0)?;
            self.stream
                .copy_device_range(&s.token, 0, &s.hidden, 0, HIDDEN)
                .map_err(err)?;
            for i in 1..BLOCK {
                self.stream
                    .copy_device_range(
                        &self.model.embeddings.weights,
                        self.model.embeddings.mask_row * HIDDEN,
                        &s.hidden,
                        i * HIDDEN,
                        HIDDEN,
                    )
                    .map_err(err)?;
            }
            self.norm_buf(
                "dfly_eager_norm",
                &r.mtp_enorm,
                s.token.as_arg(),
                s.features.as_arg(),
                1,
                HIDDEN,
            )?;
            self.norm_buf(
                "dfly_eager_norm",
                &r.mtp_hnorm,
                cache_arg(input.cache, input.prefix.hidden, HIDDEN * 2)?,
                s.features.as_arg_at(HIDDEN).map_err(err)?,
                1,
                HIDDEN,
            )?;
            self.mul_linear(&r.mtp_eh_proj, &s.features, &s.delta, 1, HIDDEN, 2 * HIDDEN)?;
            self.add(&s.hidden, &s.delta, Some(&r.mtp_gate), HIDDEN)?;
            self.launch(
                "hy4_text_frequencies",
                [BLOCK as u32, 1, 1],
                &[
                    self.model.inverse.as_arg(),
                    s.cosine.as_arg(),
                    s.sine.as_arg(),
                    (at as i32).into(),
                    1i32.into(),
                ],
            )?;
            let mut kv_launches = 0;
            for layer in 0..SLOTS {
                kv_launches += usize::from(self.attention(
                    layer,
                    input,
                    sampling,
                    trace.as_deref_mut(),
                    None,
                )?);
                let lw = &r.layers[layer];
                self.norm_buf(
                    "dfly_eager_norm",
                    &lw.post_attention_layernorm,
                    s.hidden.as_arg(),
                    s.norm.as_arg(),
                    BLOCK,
                    HIDDEN,
                )?;
                self.mlp_resolved(&lw.mlp, &s.norm, BLOCK, HIDDEN, INNER)?;
                self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
                if let Some(tr) = trace.as_deref_mut() {
                    tr.insert(
                        format!("dfly.layer.{layer}.hidden"),
                        self.activation(&s.hidden, 0, BLOCK, HIDDEN)?,
                    );
                }
            }
            self.norm_buf(
                "dfly_eager_norm",
                &r.final_norm,
                s.hidden.as_arg(),
                s.hidden.as_arg(),
                BLOCK,
                HIDDEN,
            )?;
            if let Some(tr) = trace.as_deref_mut() {
                tr.insert(
                    "dfly.hidden".into(),
                    self.activation(&s.hidden, 0, BLOCK, HIDDEN)?,
                );
            }
            drop(backbone);

            let mut prev_remapped: Option<i32> = None;
            for i in 0..SLOTS {
                let correction = coarse::device(self.stream, "dfly_correction", Some(i));
                if i != 0 {
                    let explicit = teacher.map(|tokens| tokens[i - 1]).or(prev_remapped);
                    self.embedding(explicit, i - 1, i)?;
                }
                self.correct(i + 1)?;
                drop(correction);
                {
                    let _head = coarse::device(self.stream, "dfly_head", Some(i));
                    if let Some(w8) = w8_head {
                        self.stream
                            .launch(
                                &w8.gemv,
                                LaunchConfig::new(
                                    [(w8.vocab_size / 4) as u32, 1, 1],
                                    [128, 1, 1],
                                    0,
                                ),
                                &[
                                    s.norm.as_arg(),
                                    w8.q.as_arg(),
                                    w8.scale.as_arg(),
                                    s.logits.as_arg(),
                                    1i32.into(),
                                    (w8.vocab_size as i32).into(),
                                    (HIDDEN as i32).into(),
                                ],
                            )
                            .map_err(err)?;
                    } else if self.model.backend == Backend::Cuda
                        && let Some((blas, workspace)) = self.blas
                    {
                        blas.gemm_bf16_to_f32(
                            self.stream,
                            workspace,
                            &s.norm,
                            input.head,
                            &s.logits,
                            1,
                            VOCAB as u32,
                            HIDDEN as u32,
                        )
                        .map_err(err)?;
                    } else {
                        self.model
                            .ordered_head
                            .launch(self.stream, &s.head_input, input.head, &s.logits)?;
                    }
                }
                let draw = coarse::device(self.stream, "dfly_draw", Some(i));
                if let Some(argmax) = fast_argmax {
                    if let Some(ids) = remap_ids {
                        argmax.launch(
                            self.stream,
                            &s.logits,
                            argmax.out_id.as_arg(),
                            argmax.out_fin.as_arg_at(i).map_err(err)?,
                            active_vocab,
                        )?;
                        let id_host = argmax.id_host.borrow();
                        let fin_host = argmax.fin_host.borrow();
                        self.stream
                            .copy_to_host_range_len_async(&argmax.out_id, 0, &id_host, 1)
                            .map_err(err)?;
                        self.stream
                            .copy_to_host_range_len_async(&argmax.out_fin, i, &fin_host, 1)
                            .map_err(err)?;
                        self.stream
                            .record_event()
                            .map_err(err)?
                            .synchronize()
                            .map_err(err)?;
                        if fin_host.as_slice().map_err(err)?[0] == 0 {
                            return Err("non-finite DFly logits".into());
                        }
                        let local = usize::try_from(id_host.as_slice().map_err(err)?[0])
                            .ok()
                            .filter(|&id| id < ids.len())
                            .ok_or("invalid pruned DFly argmax token id")?;
                        let full_id = ids[local];
                        remapped_greedy[i] = full_id as u64;
                        prev_remapped = Some(full_id);
                    } else {
                        argmax.launch(
                            self.stream,
                            &s.logits,
                            s.proposal.as_arg_at(i).map_err(err)?,
                            argmax.out_fin.as_arg_at(i).map_err(err)?,
                            active_vocab,
                        )?;
                    }
                } else {
                    DeviceSampler {
                        stream: self.stream,
                        kernels: &self.model.kernels,
                        logits: &s.logits,
                        shortlist: &s.shortlist,
                        proposal: &s.proposal,
                        weights: &s.weights,
                    }
                    .choose_with_fast(
                        i,
                        (at + i + 1) as u64,
                        &sampling,
                        self.model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.wide_choose.as_ref()),
                        active_vocab,
                    )?;
                    if let Some(ids) = remap_ids
                        && i + 1 < SLOTS
                        && teacher.is_none()
                    {
                        let rec = s.record_host.borrow();
                        self.stream
                            .copy_to_host_range_len(&s.proposal, i, &rec, 1)
                            .map_err(err)?;
                        let local = usize::try_from(rec.as_slice().map_err(err)?[0])
                            .ok()
                            .filter(|&id| id < ids.len())
                            .ok_or("invalid pruned DFly proposal token id")?;
                        prev_remapped = Some(ids[local]);
                    }
                }
                drop(draw);
                if trace.is_some() {
                    let conf_w = r
                        .confidence_weight
                        .as_ref()
                        .ok_or("missing BF16 DFly parameter confidence_head.proj.weight")?;
                    let conf_b = r
                        .confidence_bias
                        .as_ref()
                        .ok_or("missing BF16 DFly parameter confidence_head.proj.bias")?;
                    self.launch(
                        "dfly_confidence",
                        [1, 1, 1],
                        &[
                            s.norm.as_arg(),
                            conf_w.as_arg(),
                            conf_b.as_arg(),
                            s.confidence.as_arg(),
                            (i as i32).into(),
                        ],
                    )?;
                    let h = self.model.ctx.allocate_pinned::<u16>(HIDDEN).map_err(err)?;
                    self.stream
                        .copy_to_host_range(&s.norm, 0, &h)
                        .map_err(err)?;
                    corrected.extend(h.as_slice().map_err(err)?.iter().copied().map(decode_bf16));
                    let l = self.model.ctx.allocate_pinned::<f32>(VOCAB).map_err(err)?;
                    self.stream.copy_to_host(&s.logits, &l).map_err(err)?;
                    logits.extend_from_slice(l.as_slice().map_err(err)?);
                }
            }
            kv_launches
        };

        let (proposals, packed_for_trace) = if let Some(argmax) = fast_argmax {
            if remap_ids.is_some() {
                drop(block);
                (unpack(&remapped_greedy, at, &sampling)?, None)
            } else {
                let record_host = s.record_host.borrow();
                let fin_host = argmax.fin_host.borrow();
                {
                    let _timing = coarse::device(self.stream, "dfly_record_d2h", Some(0));
                    self.stream
                        .copy_to_host_range_len_async(&s.proposal, 0, &record_host, SLOTS)
                        .map_err(err)?;
                    self.stream
                        .copy_to_host_range_len_async(&argmax.out_fin, 0, &fin_host, SLOTS)
                        .map_err(err)?;
                }
                drop(block);
                {
                    let _fence = coarse::host("dfly_record_fence");
                    self.stream
                        .record_event()
                        .map_err(err)?
                        .synchronize()
                        .map_err(err)?;
                }
                if fin_host
                    .as_slice()
                    .map_err(err)?[..SLOTS]
                    .iter()
                    .any(|&f| f == 0)
                {
                    return Err("non-finite DFly logits".into());
                }
                let slice = &record_host.as_slice().map_err(err)?[..SLOTS];
                (unpack(slice, at, &sampling)?, None)
            }
        } else {
            let mut words = read_record_with_wide(
                self.model.ctx,
                self.stream,
                &s.proposal,
                &s.record_host.borrow(),
                Some(&s.wide_host.borrow()),
                &sampling,
                || drop(block),
            )?;
            if let Some(ids) = remap_ids {
                remap_packed_record(&mut words, &sampling, ids)?;
            }
            let props = unpack(&words, at, &sampling)?;
            (props, trace.is_some().then_some(words))
        };
        if let Some(tr) = trace {
            let greedy_ids = (0..SLOTS)
                .map(|i| {
                    if sampling.is_greedy() {
                        proposals[i].token as i64
                    } else {
                        packed_for_trace.as_ref().expect("sampled trace words")[SLOTS + i] as i64
                    }
                })
                .collect();
            let previous_ids = std::iter::once(i64::from(anchor))
                .chain(
                    (0..SLOTS - 1).map(|i| i64::from(teacher.map_or(proposals[i].token, |v| v[i]))),
                )
                .collect();
            let mut ids = vec![i64::from(MASK_TOKEN); BLOCK];
            ids[0] = i64::from(anchor);
            tr.insert("dfly.block_ids".into(), Array::I64(vec![1, BLOCK], ids));
            tr.insert(
                "dfly.previous_ids".into(),
                Array::I64(vec![1, SLOTS], previous_ids),
            );
            tr.insert(
                "dfly.greedy_ids".into(),
                Array::I64(vec![1, SLOTS], greedy_ids),
            );
            tr.insert(
                "dfly.corrected".into(),
                Array::F32(vec![1, SLOTS, HIDDEN], corrected),
            );
            tr.insert(
                "dfly.logits".into(),
                Array::F32(vec![1, SLOTS, VOCAB], logits),
            );
            let conf = self.model.ctx.allocate_pinned::<f32>(SLOTS).map_err(err)?;
            self.stream
                .copy_to_host(&s.confidence, &conf)
                .map_err(err)?;
            tr.insert(
                "dfly.confidence_logits".into(),
                Array::F32(vec![1, SLOTS], conf.as_slice().map_err(err)?.to_vec()),
            );
        }
        Ok(DraftBlock {
            anchor,
            anchor_position: at,
            sampling,
            proposals,
            kv_projection_launches: self.model.kv_projection.as_ref().map(|_| {
                [input.prefix.len.min(MAX_SELECTED) + BLOCK, kv_launches]
            }),
        })
    }
}

#[path = "kv_projection.rs"]
mod kv_projection;
pub(crate) use kv_projection::KvProjectionSource;

fn wide_ends(header: &[u64], k: usize) -> Result<[usize; SLOTS], String> {
    let mut ends = [0usize; SLOTS];
    let mut prev = 0;
    for (i, end) in ends.iter_mut().enumerate() {
        *end = header
            .get(2 * SLOTS + i)
            .and_then(|v| usize::try_from(*v).ok())
            .ok_or("invalid DFly support offset")?;
        if end.checked_sub(prev).is_none_or(|n| n == 0 || n > k) {
            return Err("invalid DFly proposal support extent".into());
        }
        prev = *end;
    }
    Ok(ends)
}

#[cfg(test)]
fn read_record<'c>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    source: &DeviceBuffer<'c, u64>,
    header: &crate::cuda::PinnedBuffer<'c, u64>,
    s: &Sampling,
    before_fence: impl FnOnce(),
) -> Result<Vec<u64>, String> {
    read_record_with_wide(ctx, stream, source, header, None, s, before_fence)
}

fn read_record_with_wide<'c>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    source: &DeviceBuffer<'c, u64>,
    header: &crate::cuda::PinnedBuffer<'c, u64>,
    wide_host: Option<&crate::cuda::PinnedBuffer<'c, u64>>,
    s: &Sampling,
    before_fence: impl FnOnce(),
) -> Result<Vec<u64>, String> {
    let wide = !s.is_greedy() && s.top_k as usize > TOP_K_MAX;
    let n = if s.is_greedy() {
        SLOTS
    } else if wide {
        WIDE_HEADER
    } else {
        NARROW_WORDS
    };
    {
        let _timing = coarse::device(stream, "dfly_record_d2h", Some(0));
        stream.copy_to_host_range_len_async(source, 0, header, n).map_err(err)?;
    }
    before_fence();
    {
        let _fence = coarse::host("dfly_record_fence");
        stream.record_event().map_err(err)?.synchronize().map_err(err)?;
    }
    let mut words = header.as_slice().map_err(err)?[..n].to_vec();
    if wide {
        let ends = wide_ends(&words, s.top_k as usize)?;
        let needed = 2 * ends[SLOTS - 1];
        if let Some(payload) = wide_host.filter(|buf| buf.len() >= needed) {
            stream
                .copy_to_host_range_len(source, WIDE_HEADER, payload, needed)
                .map_err(err)?;
            words.extend_from_slice(&payload.as_slice().map_err(err)?[..needed]);
        } else {
            let payload = ctx.allocate_pinned::<u64>(needed).map_err(err)?;
            stream
                .copy_to_host_range(source, WIDE_HEADER, &payload)
                .map_err(err)?;
            words.extend_from_slice(payload.as_slice().map_err(err)?);
        }
    }
    Ok(words)
}

fn remap_packed_record(words: &mut [u64], s: &Sampling, ids: &[i32]) -> Result<(), String> {
    let remap = |word: &mut u64| -> Result<(), String> {
        let local = usize::try_from(*word)
            .ok()
            .filter(|&id| id < ids.len())
            .ok_or("invalid pruned DFly proposal token id")?;
        *word = ids[local] as u64;
        Ok(())
    };
    if s.is_greedy() {
        if words.len() != SLOTS {
            return Err("invalid pruned DFly greedy record length".into());
        }
        for w in words.iter_mut() {
            remap(w)?;
        }
        return Ok(());
    }
    let wide = s.top_k as usize > TOP_K_MAX;
    if wide {
        let ends = wide_ends(words, s.top_k as usize)?;
        if words.len() != WIDE_HEADER + 2 * ends[SLOTS - 1] {
            return Err("invalid pruned DFly wide record length".into());
        }
        for w in &mut words[..2 * SLOTS] {
            remap(w)?;
        }
        for j in 0..ends[SLOTS - 1] {
            remap(&mut words[WIDE_HEADER + 2 * j])?;
        }
    } else {
        if words.len() != NARROW_WORDS {
            return Err("invalid pruned DFly narrow record length".into());
        }
        for w in &mut words[..2 * SLOTS] {
            remap(w)?;
        }
        let max_k = TOP_K_MAX.min(s.top_k as usize);
        for i in 0..SLOTS {
            let row = &mut words[2 * SLOTS + i * DIST_WORDS..][..DIST_WORDS];
            let n = usize::try_from(row[0])
                .ok()
                .filter(|n| (1..=max_k).contains(n))
                .ok_or("invalid pruned DFly nucleus size")?;
            for j in 0..n {
                remap(&mut row[1 + 2 * j])?;
            }
        }
    }
    Ok(())
}

fn unpack(
    words: &[u64],
    at: usize,
    s: &Sampling,
) -> Result<[crate::executor::sample::Proposal; SLOTS], String> {
    use crate::executor::sample::Proposal;
    let id = |word: u64| {
        i32::try_from(word)
            .ok()
            .filter(|&id| id < VOCAB as i32)
            .ok_or("invalid device DFly draw or missing captured embedding")
    };
    let wide = !s.is_greedy() && s.top_k as usize > TOP_K_MAX;
    let ends = if wide {
        wide_ends(words, s.top_k as usize)?
    } else {
        [0; SLOTS]
    };
    let expected = if s.is_greedy() {
        SLOTS
    } else if wide {
        WIDE_HEADER + 2 * ends[SLOTS - 1]
    } else {
        NARROW_WORDS
    };
    if words.len() != expected {
        return Err("invalid device DFly proposal record length".into());
    }
    let mut proposals: [Option<Proposal>; SLOTS] = [const { None }; SLOTS];
    let mut seen = if s.is_greedy() {
        Vec::new()
    } else {
        vec![0u8; VOCAB]
    };
    for (i, slot) in proposals.iter_mut().enumerate() {
        let token = id(words[i])?;
        let q = if s.is_greedy() {
            vec![(token, 1.)]
        } else {
            id(words[SLOTS + i])?;
            let pairs = if wide {
                let start = if i == 0 { 0 } else { ends[i - 1] };
                &words[WIDE_HEADER + 2 * start..WIDE_HEADER + 2 * ends[i]]
            } else {
                let row = &words[2 * SLOTS + i * DIST_WORDS..][..DIST_WORDS];
                let n = usize::try_from(row[0])
                    .ok()
                    .filter(|n| (1..=TOP_K_MAX.min(s.top_k as usize)).contains(n))
                    .ok_or("invalid device DFly nucleus size")?;
                &row[1..1 + 2 * n]
            };
            let mut result = Vec::with_capacity(pairs.len() / 2);
            for pair in pairs.as_chunks::<2>().0 {
                let t = id(pair[0])?;
                let p = f64::from_bits(pair[1]);
                if !(0.0..=1.0).contains(&p) || seen[t as usize] == i as u8 + 1 {
                    return Err("invalid device DFly probability".into());
                }
                seen[t as usize] = i as u8 + 1;
                result.push((t, p));
            }
            if !result.iter().any(|&(t, p)| t == token && p > 0.)
                || (result.iter().map(|&(_, p)| p).sum::<f64>() - 1.).abs()
                    > (2. * result.len() as f64 * f64::EPSILON).max(1e-12)
            {
                return Err("device DFly draw outside reported distribution".into());
            }
            result
        };
        *slot = Some(Proposal {
            position: (at + i + 1) as u64,
            token,
            q,
        });
    }
    Ok(proposals.map(|slot| slot.expect("every DFly slot initialized")))
}

fn cache_arg<'c, 'a>(
    cache: &'a DeviceBuffer<'c, u8>,
    span: Span,
    bytes: usize,
) -> Result<KernelArg<'c, 'a>, String> {
    if span.rank != 1
        || span.bytes != bytes as u64
        || span
            .offset
            .checked_add(span.bytes)
            .is_none_or(|end| end > cache.byte_len() as u64)
    {
        return Err("invalid rank-1 committed DFly cache span".into());
    }
    cache.as_arg_at(span.offset as usize).map_err(err)
}

#[path = "resident_capture.rs"]
mod capture;
pub use capture::ResidentCapture;

#[cfg(test)]
#[path = "sampler_device_test.rs"]
mod sampler_test;

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn preflight_sizes_full_replica_compact_rows_and_fixture_allocations() {
        let full = DflyMemoryPlan::for_embeddings(719_545_666, None).unwrap();
        assert_eq!(full.embedding_bytes, 742_391_808);
        assert_eq!(full.workspace_bytes, 131_493_912);
        assert_eq!(full.device_bytes, 1_593_431_386);
        let compact = DflyMemoryPlan::for_embeddings(full.native_weights_bytes, Some(3)).unwrap();
        assert_eq!(compact.embedding_bytes, (3 * HIDDEN * 2 + VOCAB * 4) as u64);
        let extra = EMBEDDING_BYTES + 1_000_000;
        let required = compact.device_bytes + extra;
        compact.require_available(required, extra).unwrap();
        assert!(compact.require_available(required - 1, extra).is_err());
        assert!(full.require_available(u64::MAX, u64::MAX).is_err());
        assert!(DflyMemoryPlan::for_embeddings(0, Some(VOCAB + 1)).is_err());
    }

    #[test]
    fn draft_vocab_validation_and_record_remapping() {
        let identity: Vec<i32> = (0..128).collect();
        assert_eq!(validate_draft_vocab_ids(&identity).unwrap(), true);
        let mut custom: Vec<i32> = (0..128).map(|i| 1000 + i * 3).collect();
        assert_eq!(validate_draft_vocab_ids(&custom).unwrap(), false);
        assert!(validate_draft_vocab_ids(&[]).is_err());
        assert!(validate_draft_vocab_ids(&identity[..127]).is_err());
        custom[5] = custom[0];
        assert!(validate_draft_vocab_ids(&custom).is_err());
        custom[5] = VOCAB as i32;
        assert!(validate_draft_vocab_ids(&custom).is_err());

        let map: Vec<i32> = (0..128).map(|i| 500 + i * 7).collect();
        // Greedy remapping
        let mut greedy = vec![0u64, 1, 2, 3, 4];
        remap_packed_record(&mut greedy, &Sampling::GREEDY, &map).unwrap();
        let props = unpack(&greedy, 10, &Sampling::GREEDY).unwrap();
        assert_eq!(props.each_ref().map(|p| p.token), [500, 507, 514, 521, 528]);

        // Narrow sampled remapping
        let narrow_s = Sampling {
            temperature: 0.7,
            top_k: 16,
            top_p: 0.9,
            ..Sampling::GREEDY
        };
        let mut narrow = vec![0u64; NARROW_WORDS];
        for i in 0..SLOTS {
            narrow[i] = i as u64;
            narrow[SLOTS + i] = i as u64;
            let row = &mut narrow[2 * SLOTS + i * DIST_WORDS..][..DIST_WORDS];
            row[0] = 2;
            row[1] = i as u64;
            row[2] = 0.75f64.to_bits();
            row[3] = (i + 10) as u64;
            row[4] = 0.25f64.to_bits();
        }
        remap_packed_record(&mut narrow, &narrow_s, &map).unwrap();
        let props = unpack(&narrow, 10, &narrow_s).unwrap();
        for (i, p) in props.iter().enumerate() {
            assert_eq!(p.token, map[i]);
            assert_eq!(p.q, vec![(map[i], 0.75), (map[i + 10], 0.25)]);
        }

        // Wide sampled remapping
        let wide_s = Sampling {
            temperature: 0.9,
            top_k: 128,
            top_p: 1.0,
            ..Sampling::GREEDY
        };
        let mut wide = vec![0u64; WIDE_HEADER + 2 * SLOTS * 2];
        for i in 0..SLOTS {
            wide[i] = (i + 1) as u64;
            wide[SLOTS + i] = (i + 1) as u64;
            wide[2 * SLOTS + i] = ((i + 1) * 2) as u64;
            let base = WIDE_HEADER + 2 * (i * 2);
            wide[base] = (i + 1) as u64;
            wide[base + 1] = 0.6f64.to_bits();
            wide[base + 2] = (i + 20) as u64;
            wide[base + 3] = 0.4f64.to_bits();
        }
        remap_packed_record(&mut wide, &wide_s, &map).unwrap();
        let props = unpack(&wide, 10, &wide_s).unwrap();
        for (i, p) in props.iter().enumerate() {
            assert_eq!(p.token, map[i + 1]);
            assert_eq!(p.q, vec![(map[i + 1], 0.6), (map[i + 20], 0.4)]);
        }
    }

    #[test]
    fn proposal_graph_captures_updates_reinstantiates_and_falls_back_cleanly() {
        use crate::cuda::cublaslt::mock as blas_mock;
        use crate::cuda::ffi::mock::{self, Operation};

        mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(mock::driver(), 1).unwrap();
        let stream = ctx.stream().unwrap();
        let blas = Blas::with_library(&ctx, blas_mock::library()).unwrap();
        let ws = ctx.allocate::<u8>(8 << 20).unwrap();

        let kernels = Kernels::bind_mock(&ctx).unwrap();
        let ordered_head = Projection::load(&ctx, None).unwrap();

        let bf_small = ctx.allocate::<u16>(HIDDEN).unwrap();
        let bf_1024 = ctx.allocate::<u16>(1024).unwrap();
        let bf_kv_b = ctx.allocate::<u16>(HEADS * EXPANDED * KV_RANK).unwrap();
        let fp8_qa_q = ctx.allocate::<u8>(1024 * HIDDEN).unwrap();
        let fp8_qa_s = ctx.allocate::<f32>(8 * 24).unwrap();
        let fp8_qb_q = ctx.allocate::<u8>(HEADS * QK * 1024).unwrap();
        let fp8_qb_s = ctx.allocate::<f32>(64 * 8).unwrap();
        let bf_kva = ctx.allocate::<u16>((KV_RANK + ROPE) * HIDDEN).unwrap();
        let fp8_gate_q = ctx.allocate::<u8>(HEADS * QK * HIDDEN).unwrap();
        let fp8_gate_s = ctx.allocate::<f32>(64 * 24).unwrap();
        let fp8_o_q = ctx.allocate::<u8>(HIDDEN * HEADS * QK).unwrap();
        let fp8_o_s = ctx.allocate::<f32>(24 * 64).unwrap();
        let fp8_eh_q = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN).unwrap();
        let fp8_eh_s = ctx.allocate::<f32>(24 * 48).unwrap();
        let nv_mlp_q = ctx.allocate::<u8>(INNER * HIDDEN / 2).unwrap();
        let nv_mlp_s = ctx.allocate::<u8>(INNER * HIDDEN / 16).unwrap();
        let nv_hc_q = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN / 2).unwrap();
        let nv_hc_s = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN / 16).unwrap();
        let nv_hc_down_q = ctx.allocate::<u8>(HIDDEN * HIDDEN / 2).unwrap();
        let nv_hc_down_s = ctx.allocate::<u8>(HIDDEN * HIDDEN / 16).unwrap();

        let make_layer = || ResolvedLayer {
            input_layernorm: bf_small.share(),
            q_a_proj: ResolvedLinear::Fp8 {
                codes: fp8_qa_q.share(),
                scales: fp8_qa_s.share(),
            },
            q_a_layernorm: bf_1024.share(),
            q_b_proj: ResolvedLinear::Fp8 {
                codes: fp8_qb_q.share(),
                scales: fp8_qb_s.share(),
            },
            kv_a_proj_with_mqa: ResolvedLinear::Bf16(bf_kva.share()),
            kv_a_layernorm: bf_small.share(),
            kv_b_proj: ResolvedLinear::Bf16(bf_kv_b.share()),
            linear_gate: ResolvedLinear::Fp8 {
                codes: fp8_gate_q.share(),
                scales: fp8_gate_s.share(),
            },
            learnable_sink_param: bf_small.share(),
            o_proj: ResolvedLinear::Fp8 {
                codes: fp8_o_q.share(),
                scales: fp8_o_s.share(),
            },
            post_proj_norm: bf_small.share(),
            post_attention_layernorm: bf_small.share(),
            mlp: ResolvedMlp {
                gate: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
                up: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
                down: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
            },
        };
        let resolved = ResolvedParams {
            mtp_enorm: bf_small.share(),
            mtp_hnorm: bf_small.share(),
            mtp_eh_proj: ResolvedLinear::Fp8 {
                codes: fp8_eh_q.share(),
                scales: fp8_eh_s.share(),
            },
            mtp_gate: bf_small.share(),
            layers: std::array::from_fn(|_| make_layer()),
            final_norm: bf_small.share(),
            hc_hidden_norm: bf_small.share(),
            hc_embed_norm: bf_small.share(),
            hc_mlp: ResolvedMlp {
                gate: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_q.share(),
                    scales: nv_hc_s.share(),
                    global: 1.0,
                },
                up: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_q.share(),
                    scales: nv_hc_s.share(),
                    global: 1.0,
                },
                down: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_down_q.share(),
                    scales: nv_hc_down_s.share(),
                    global: 1.0,
                },
            },
            confidence_weight: None,
            confidence_bias: None,
        };
        let draft = ResidentDfly {
            correction_graph: None,
            proposal_graph: RefCell::new(ProposalGraphState::new(true)),
            step_meta: DflyStepMeta::new(&ctx).unwrap(),
            ctx: &ctx,
            resolved,
            kernels,
            ordered_head,
            backend: Backend::Cuda,
            scratch: Scratch::new(&ctx).unwrap(),
            embeddings: Embeddings {
                weights: ctx.allocate::<u16>(2 * HIDDEN).unwrap(),
                lookup: None,
                mask_row: 1,
            },
            inverse: ctx.allocate::<f32>(ROPE / 2).unwrap(),
            kv_projection: None,
            fast_dfly: None,
        };

        let page_bytes = PAGE * (KV_RANK + ROPE) * 2;
        let sel_bytes = 512 * 4;
        let cache = ctx
            .allocate::<u8>(page_bytes + sel_bytes + HIDDEN * 2)
            .unwrap();
        let head = ctx.allocate::<u16>(VOCAB * HIDDEN).unwrap();
        let mut prefix = DevicePrefix {
            len: 4,
            position: 4,
            hidden: Span {
                rank: 1,
                offset: (page_bytes + sel_bytes) as u64,
                bytes: (HIDDEN * 2) as u64,
            },
            layers: std::array::from_fn(|_| PairedLayer {
                selection: Span {
                    rank: 1,
                    offset: page_bytes as u64,
                    bytes: sel_bytes as u64,
                },
                explicit_tokens: None,
                kv: Span {
                    rank: 1,
                    offset: 0,
                    bytes: page_bytes as u64,
                },
                page_stride: page_bytes as u64,
            }),
            pages: vec![0],
        };
        let run = DeviceRun {
            model: &draft,
            stream: &stream,
            blas: Some((&blas, &ws)),
        };

        // Round 1: captures and instantiates full DFly2 proposal graph.
        mock::clear_calls();
        mock::clear_graph_launches();
        draft.mock_proposal_ids([10, 11, 12, 13, 14]);
        let input = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        let b1 = run
            .propose(&input, 7, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b1.proposals().each_ref().map(|p| p.token), [10, 11, 12, 13, 14]);
        assert!(draft.proposal_graph_active());
        assert_eq!(draft.proposal_graph_stats(), (1, 0, 0, 1));
        assert_eq!(mock::graph_launch_count(), 1);
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        assert!(mock::calls().contains(&Operation::GraphInstantiate));

        // Round 2: scalar anchor & position change -> in-place cuGraphExecUpdate_v2, zero re-instantiate.
        prefix.len = 9;
        prefix.position = 9;
        let input2 = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        mock::clear_calls();
        draft.mock_proposal_ids([20, 21, 22, 23, 24]);
        let b2 = run
            .propose(&input2, 14, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b2.proposals().each_ref().map(|p| p.token), [20, 21, 22, 23, 24]);
        assert_eq!(draft.proposal_graph_stats(), (1, 1, 0, 2));
        assert!(mock::calls().contains(&Operation::GraphExecUpdate));
        assert!(!mock::calls().contains(&Operation::GraphInstantiate));

        // Round 3: update fails -> re-instantiates cleanly and still launches graph.
        mock::clear_calls();
        mock::fail_once(Operation::GraphExecUpdate);
        draft.mock_proposal_ids([30, 31, 32, 33, 34]);
        let b3 = run
            .propose(&input2, 24, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b3.proposals().each_ref().map(|p| p.token), [30, 31, 32, 33, 34]);
        assert_eq!(draft.proposal_graph_stats(), (1, 1, 1, 3));
        assert!(mock::calls().contains(&Operation::GraphInstantiate));

        // Round 4: capture invalidated (901) -> gracefully disables graph and falls back to eager.
        mock::clear_calls();
        mock::clear_graph_launches();
        mock::fail_once_with(Operation::StreamEndCapture, 901);
        draft.mock_proposal_ids([40, 41, 42, 43, 44]);
        let b4 = run
            .propose(&input2, 34, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b4.proposals().each_ref().map(|p| p.token), [40, 41, 42, 43, 44]);
        assert!(!draft.proposal_graph_active());
        assert_eq!(mock::graph_launch_count(), 0);
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    }

    #[test]
    fn proposal_graph_zero_recapture_replays_directly_with_step_meta() {
        use crate::cuda::cublaslt::mock as blas_mock;
        use crate::cuda::ffi::mock::{self, Operation};

        mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(mock::driver(), 1).unwrap();
        let stream = ctx.stream().unwrap();
        let blas = Blas::with_library(&ctx, blas_mock::library()).unwrap();
        let ws = ctx.allocate::<u8>(8 << 20).unwrap();

        let kernels = Kernels::bind_mock(&ctx).unwrap();
        let ordered_head = Projection::load(&ctx, None).unwrap();

        let bf_small = ctx.allocate::<u16>(HIDDEN).unwrap();
        let bf_1024 = ctx.allocate::<u16>(1024).unwrap();
        let bf_kv_b = ctx.allocate::<u16>(HEADS * EXPANDED * KV_RANK).unwrap();
        let fp8_qa_q = ctx.allocate::<u8>(1024 * HIDDEN).unwrap();
        let fp8_qa_s = ctx.allocate::<f32>(8 * 24).unwrap();
        let fp8_qb_q = ctx.allocate::<u8>(HEADS * QK * 1024).unwrap();
        let fp8_qb_s = ctx.allocate::<f32>(64 * 8).unwrap();
        let bf_kva = ctx.allocate::<u16>((KV_RANK + ROPE) * HIDDEN).unwrap();
        let fp8_gate_q = ctx.allocate::<u8>(HEADS * QK * HIDDEN).unwrap();
        let fp8_gate_s = ctx.allocate::<f32>(64 * 24).unwrap();
        let fp8_o_q = ctx.allocate::<u8>(HIDDEN * HEADS * QK).unwrap();
        let fp8_o_s = ctx.allocate::<f32>(24 * 64).unwrap();
        let fp8_eh_q = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN).unwrap();
        let fp8_eh_s = ctx.allocate::<f32>(24 * 48).unwrap();
        let nv_mlp_q = ctx.allocate::<u8>(INNER * HIDDEN / 2).unwrap();
        let nv_mlp_s = ctx.allocate::<u8>(INNER * HIDDEN / 16).unwrap();
        let nv_hc_q = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN / 2).unwrap();
        let nv_hc_s = ctx.allocate::<u8>(HIDDEN * 2 * HIDDEN / 16).unwrap();
        let nv_hc_down_q = ctx.allocate::<u8>(HIDDEN * HIDDEN / 2).unwrap();
        let nv_hc_down_s = ctx.allocate::<u8>(HIDDEN * HIDDEN / 16).unwrap();

        let make_layer = || ResolvedLayer {
            input_layernorm: bf_small.share(),
            q_a_proj: ResolvedLinear::Fp8 {
                codes: fp8_qa_q.share(),
                scales: fp8_qa_s.share(),
            },
            q_a_layernorm: bf_1024.share(),
            q_b_proj: ResolvedLinear::Fp8 {
                codes: fp8_qb_q.share(),
                scales: fp8_qb_s.share(),
            },
            kv_a_proj_with_mqa: ResolvedLinear::Bf16(bf_kva.share()),
            kv_a_layernorm: bf_small.share(),
            kv_b_proj: ResolvedLinear::Bf16(bf_kv_b.share()),
            linear_gate: ResolvedLinear::Fp8 {
                codes: fp8_gate_q.share(),
                scales: fp8_gate_s.share(),
            },
            learnable_sink_param: bf_small.share(),
            o_proj: ResolvedLinear::Fp8 {
                codes: fp8_o_q.share(),
                scales: fp8_o_s.share(),
            },
            post_proj_norm: bf_small.share(),
            post_attention_layernorm: bf_small.share(),
            mlp: ResolvedMlp {
                gate: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
                up: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
                down: ResolvedLinear::Nvfp4 {
                    codes: nv_mlp_q.share(),
                    scales: nv_mlp_s.share(),
                    global: 1.0,
                },
            },
        };
        let resolved = ResolvedParams {
            mtp_enorm: bf_small.share(),
            mtp_hnorm: bf_small.share(),
            mtp_eh_proj: ResolvedLinear::Fp8 {
                codes: fp8_eh_q.share(),
                scales: fp8_eh_s.share(),
            },
            mtp_gate: bf_small.share(),
            layers: std::array::from_fn(|_| make_layer()),
            final_norm: bf_small.share(),
            hc_hidden_norm: bf_small.share(),
            hc_embed_norm: bf_small.share(),
            hc_mlp: ResolvedMlp {
                gate: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_q.share(),
                    scales: nv_hc_s.share(),
                    global: 1.0,
                },
                up: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_q.share(),
                    scales: nv_hc_s.share(),
                    global: 1.0,
                },
                down: ResolvedLinear::Nvfp4 {
                    codes: nv_hc_down_q.share(),
                    scales: nv_hc_down_s.share(),
                    global: 1.0,
                },
            },
            confidence_weight: None,
            confidence_bias: None,
        };

        let fast_mod = ctx.load_module(b"mock-fast-dfly-cubin").unwrap();
        let fast_dfly = FastDfly {
            absorb_q: fast_mod.get_function("hy4_dfly_absorb_q_fast").unwrap(),
            absorbed_split: fast_mod
                .get_function("hy4_dfly_mla_absorbed_split")
                .unwrap(),
            absorbed_split_meta: Some(
                fast_mod
                    .get_function("hy4_dfly_mla_absorbed_split_meta_fast")
                    .unwrap(),
            ),
            frequencies_meta: Some(
                fast_mod
                    .get_function("hy4_dfly_frequencies_meta_fast")
                    .unwrap(),
            ),
            selection_meta: Some(
                fast_mod
                    .get_function("hy4_dfly_selection_meta_fast")
                    .unwrap(),
            ),
            gather_meta: Some(
                fast_mod
                    .get_function("hy4_dfly_gather_meta_fast")
                    .unwrap(),
            ),
            split_merge: fast_mod.get_function("hy4_dfly_mla_split_merge").unwrap(),
            project_v_gated: fast_mod
                .get_function("hy4_dfly_project_v_gated_fast")
                .unwrap(),
            wide_choose: None,
            nvfp4_gemv: None,
            nvfp4_gate_up_swiglu: None,
            selection_fast: None,
            rmsnorm_fast: None,
            fp8_gemv_m1: None,
            fp8_gemv_m1_v2: None,
            fp8_gemm_m8_tc: None,
            fp8_gemm_m8_tc_sk4: None,
            argmax: None,
            absorbed: ctx.allocate(BLOCK * HEADS * KV_RANK).unwrap(),
            partial_out: ctx
                .allocate(BLOCK * HEADS * FastDfly::MAX_SPLITS * KV_RANK)
                .unwrap(),
            partial_max: ctx.allocate(BLOCK * HEADS * FastDfly::MAX_SPLITS).unwrap(),
            partial_den: ctx.allocate(BLOCK * HEADS * FastDfly::MAX_SPLITS).unwrap(),
            context: ctx.allocate(BLOCK * HEADS * KV_RANK).unwrap(),
            pre_selection: None,
            w8_head: None,
        };

        let draft = ResidentDfly {
            correction_graph: None,
            proposal_graph: RefCell::new(ProposalGraphState::new(true)),
            step_meta: DflyStepMeta::new(&ctx).unwrap(),
            ctx: &ctx,
            resolved,
            kernels,
            ordered_head,
            backend: Backend::Cuda,
            scratch: Scratch::new(&ctx).unwrap(),
            embeddings: Embeddings {
                weights: ctx.allocate::<u16>(2 * HIDDEN).unwrap(),
                lookup: None,
                mask_row: 1,
            },
            inverse: ctx.allocate::<f32>(ROPE / 2).unwrap(),
            kv_projection: None,
            fast_dfly: Some(fast_dfly),
        };

        let page_bytes = PAGE * (KV_RANK + ROPE) * 2;
        let sel_bytes = 512 * 4;
        let cache = ctx
            .allocate::<u8>(page_bytes + sel_bytes + HIDDEN * 2)
            .unwrap();
        let head = ctx.allocate::<u16>(VOCAB * HIDDEN).unwrap();
        let mut prefix = DevicePrefix {
            len: 4,
            position: 4,
            hidden: Span {
                rank: 1,
                offset: (page_bytes + sel_bytes) as u64,
                bytes: (HIDDEN * 2) as u64,
            },
            layers: std::array::from_fn(|_| PairedLayer {
                selection: Span {
                    rank: 1,
                    offset: page_bytes as u64,
                    bytes: sel_bytes as u64,
                },
                explicit_tokens: None,
                kv: Span {
                    rank: 1,
                    offset: 0,
                    bytes: page_bytes as u64,
                },
                page_stride: page_bytes as u64,
            }),
            pages: vec![0],
        };
        let run = DeviceRun {
            model: &draft,
            stream: &stream,
            blas: Some((&blas, &ws)),
        };

        mock::enable_upload_contents();

        // Round 1 (past_bucket=64, splits=1): captures & instantiates once using meta kernels.
        mock::clear_calls();
        mock::clear_uploads();
        mock::clear_launches();
        mock::clear_graph_launches();
        draft.mock_proposal_ids([10, 11, 12, 13, 14]);
        let input1 = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        let b1 = run
            .propose(&input1, 7, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b1.proposals().each_ref().map(|p| p.token), [10, 11, 12, 13, 14]);
        assert_eq!(draft.proposal_graph_stats(), (1, 0, 0, 1));
        assert_eq!(draft.proposal_graph_replays(), 0);
        assert_eq!(mock::graph_launch_count(), 1);
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        assert!(mock::calls().contains(&Operation::GraphInstantiate));
        let launches = mock::launches();
        let launch_names: Vec<String> = launches.iter().map(|l| l.name.clone()).collect();
        assert!(launch_names.iter().any(|n| n == "hy4_dfly_frequencies_meta_fast"));
        assert!(launch_names
            .iter()
            .any(|n| n == "hy4_dfly_mla_absorbed_split_meta_fast"));
        assert!(launch_names.iter().any(|n| n == "hy4_dfly_selection_meta_fast"));
        let gather_meta_launches: Vec<_> = launches
            .iter()
            .filter(|l| l.name == "hy4_dfly_gather_meta_fast")
            .collect();
        assert_eq!(gather_meta_launches.len(), SLOTS);
        assert!(gather_meta_launches
            .iter()
            .all(|l| l.grid == [(64 + BLOCK) as u32, 1, 1] && l.block == [128, 1, 1]));
        assert!(!launch_names.iter().any(|n| n == "dfly_gather"));

        // Round 2 (same past_bucket=64): TRUE ZERO-RECAPTURE replay!
        // Uploads 16-byte DflyStepMeta + 40-byte anchor and calls launch_graph directly:
        // ZERO StreamBeginCapture, ZERO GraphExecUpdate, ZERO kernel launches!
        prefix.len = 15;
        prefix.position = 15;
        let input2 = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        mock::clear_calls();
        mock::clear_uploads();
        mock::clear_launches();
        mock::clear_graph_launches();
        draft.mock_proposal_ids([20, 21, 22, 23, 24]);
        let b2 = run
            .propose(&input2, 14, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b2.proposals().each_ref().map(|p| p.token), [20, 21, 22, 23, 24]);
        assert_eq!(draft.proposal_graph_stats(), (1, 0, 0, 2));
        assert_eq!(draft.proposal_graph_replays(), 1);
        assert_eq!(mock::graph_launch_count(), 1);
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        assert!(!mock::calls().contains(&Operation::GraphExecUpdate));
        assert!(!mock::calls().contains(&Operation::GraphInstantiate));
        assert!(mock::launches().is_empty());
        // Verify 16-byte DflyStepMeta upload payload: past=15, pos=15, upper=64, pad=0.
        let meta_upload = mock::upload_contents()
            .into_iter()
            .find(|buf| buf.len() == DFLY_META_BYTES)
            .expect("16-byte DflyStepMeta upload");
        assert_eq!(i32::from_le_bytes(meta_upload[0..4].try_into().unwrap()), 15);
        assert_eq!(i32::from_le_bytes(meta_upload[4..8].try_into().unwrap()), 15);
        assert_eq!(i32::from_le_bytes(meta_upload[8..12].try_into().unwrap()), 64);
        assert_eq!(i32::from_le_bytes(meta_upload[12..16].try_into().unwrap()), 0);

        // Round 3 (new past_bucket=256, splits=2): captures once for the new bucket.
        prefix.len = 120;
        prefix.position = 120;
        prefix.pages = vec![0, 0];
        let input3 = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        mock::clear_calls();
        draft.mock_proposal_ids([30, 31, 32, 33, 34]);
        let b3 = run
            .propose(&input3, 24, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b3.proposals().each_ref().map(|p| p.token), [30, 31, 32, 33, 34]);
        assert_eq!(draft.proposal_graph_stats(), (2, 0, 0, 3));
        assert_eq!(draft.proposal_graph_replays(), 1);
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        assert!(mock::calls().contains(&Operation::GraphInstantiate));

        // Round 4 (same past_bucket=256): direct zero-recapture replay again!
        prefix.len = 125;
        prefix.position = 125;
        let input4 = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        mock::clear_calls();
        mock::clear_launches();
        draft.mock_proposal_ids([40, 41, 42, 43, 44]);
        let b4 = run
            .propose(&input4, 34, Sampling::GREEDY, None, None)
            .unwrap();
        assert_eq!(b4.proposals().each_ref().map(|p| p.token), [40, 41, 42, 43, 44]);
        assert_eq!(draft.proposal_graph_stats(), (2, 0, 0, 4));
        assert_eq!(draft.proposal_graph_replays(), 2);
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        assert!(!mock::calls().contains(&Operation::GraphExecUpdate));
        assert!(mock::launches().is_empty());
    }
}
