//! Checkpoint-native PP2 Hy4 target. Each launch advances one store-issued
//! causal block. The caller commits accepted inputs only after the launch drains.
mod attention;
mod cuda_graph;
mod dequant_cache;
mod direct_q1;
mod device;
mod fast_decode;
mod independent_q1;
mod index_scores;
mod kernels;
mod layer;
mod moe;
mod ordered_expert_prefill;
pub(crate) mod ordered_ihc;
mod ordered_projection_prefill;
pub(crate) mod ordered_head_singleton;
mod prefill;
mod pp_prefill;
mod q1_expand;
mod reuse_prefill;
mod startup_packages;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[path = "../../hy4_startup/resident_tests.rs"]
mod startup_probe;

use super::hy4::{HIDDEN, LAYERS, ResidentSplit, RopePhaseCache, RopePhaseSource, STREAMS, VOCAB};
use crate::cuda::{Blas, Context, DeviceBuffer, PinnedBuffer, Stream, SyncEvent, profile::{self, coarse}};
use crate::execution_package::{
    ExecutionPackage, ExecutionShape, Manifest,
    hy4::{ReferencePackage, RoutedUpload},
};
#[cfg(test)]
use crate::execution_package::hy4::Part;
use crate::host_tensors::{HostTensorRef, HostTensors, MappedFile, OpenedFileIdentity};
use crate::hy4_cache::{CacheIo, CacheLayout, Committed, CopyOp, TargetPlan, Ticket};
use crate::hy4_startup as startup;
use attention::Attention;
use device::{RankDevice, Weights, alloc, err};
use kernels::Kernels;
use layer::{Graph, LayerScratch};
use moe::{MoeKernels, MoeLayer, MoeWorkspace};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Native BF16 execution with checkpoint FP32 IndexPool normalization gains.
pub const MATH_VERSION: &str = "hy4-serving-v1";
pub use direct_q1::{DIRECT_Q1_CUBIN_SHA256, DIRECT_Q1_MANIFEST_SHA256};
pub(crate) use index_scores::{IndexScoresSource, ScoreDispatches};
pub(crate) use kernels::validate_index_score_controls;
pub(crate) use ordered_expert_prefill::{OrderedExpertPrefillSource, OrderedExpertWidths, Pack32ExpertSource};
pub(crate) use ordered_projection_prefill::{ProjectionPrefillSource, ProjectionQ1Source};
pub(crate) use ordered_head_singleton::OrderedHeadSingletonSource;
pub(crate) use q1_expand::Q1ExpandSource;
pub(crate) use reuse_prefill::{Cyclic32Source, PackedConsumerSource, ReuseDispatches};
pub(crate) use pp_prefill::{Handoff as PrefillHandoff, PpPrefillSource};
use pp_prefill::{Allocation as PpAllocation, PrefillCodec};
pub use prefill::{ORDERED_PREFILL_CUBIN_SHA256, ORDERED_PREFILL_MANIFEST_SHA256};
pub use reuse_prefill::{REUSE_PREFILL_CUBIN_SHA256, REUSE_PREFILL_MANIFEST_SHA256};
pub use kernels::validate_reuse_prefill_packs;
pub(crate) use fast_decode::validate_packs as validate_fast_decode_packs;
pub(crate) use startup_packages::RANK_HOST_OVERLAP_STACK_BYTES;

#[cfg(test)]
fn probe_rope_phase_source() -> Result<Option<RopePhaseSource>, String> {
    match (
        std::env::var_os("HY4_RESIDENT_ROPE_CACHE"),
        std::env::var("HY4_RESIDENT_ROPE_CACHE_SHA256").ok(),
    ) {
        (Some(file), Some(digest)) => RopePhaseSource::new(file.into(), digest).map(Some),
        (None, None) => Ok(None),
        _ => Err("a resident RoPE phase cache requires both file and digest".into()),
    }
}

/// FP32 bit patterns for the 32 indexed text RoPE frequencies shared with DFly.
pub(crate) fn indexed_inverse_frequencies() -> &'static [u32] {
    inverse_frequencies(true)
}

/// Checkpoint text RoPE frequencies shared by the resident and diagnostic backends.
pub(crate) fn inverse_frequencies(indexed: bool) -> &'static [u32] {
    if indexed {
        &attention::INV_BITS[..32]
    } else {
        &attention::INV_BITS[32..]
    }
}

pub struct RankSource {
    pub package: PathBuf,
    pub manifest_sha256: String,
}

pub struct ResidentConfig {
    pub ranks: [RankSource; 2],
    pub split: ResidentSplit,
    pub checkpoint: PathBuf,
    /// Native SM80 packs live under fp8, engram_ihc, mla and moe. The tiled mode
    /// also loads prefill. Ordered mode loads engram_fidelity and mla_fidelity
    /// and checks the additional ordered entries in moe.
    pub packs: PathBuf,
    pub cublaslt: Option<PathBuf>,
    /// Verify routed planes from the exact bounded batches sent to CUDA.
    pub parallel_routed_upload: bool,
    pub offset_routed_readers: bool,
    pub overlap_rank_host_verify: bool,
    /// Explicitly enable the optional tiled attention and IndexPool prefill pack.
    pub experimental_prefill: bool,
    /// Use the W8-pinned scorer and attention for multirow blocks with the ordered backbone.
    pub experimental_ordered_prefill: bool,
    /// Select the strict single-query scorer and attention for true Q1 calls.
    pub strict_q1: bool,
    /// Project each visible key/head once per bounded multirow query tile.
    pub reuse_kv_prefill: bool,
    /// Per-rank MiB budget for immutable BF16 copies of multirow prefill projections.
    pub prefill_dequant_cache_mib: u64,
    /// Exact target text phases from a pinned full-domain cache.
    pub rope_phase_cache: Option<RopePhaseSource>,
    /// Select ordered CUDA arithmetic for comparison against the pinned production reference.
    pub fidelity: bool,
    /// Opt-in fast SM80 native decode/verify kernels (fused FP8 GEMV/GEMM, absorbed split-KV MLA, multi-CTA iHC).
    pub fast_decode: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum MathMode {
    Native,
    Tiled,
    Fidelity,
    OrderedPrefill,
    StrictQ1,
    OrderedPrefillStrictQ1,
    ReuseKvPrefill,
    ReuseKvPrefillStrictQ1,
}

impl MathMode {
    fn select(tiled: bool, fidelity: bool, ordered_prefill: bool, strict_q1: bool, reuse: bool) -> Result<Self, String> {
        if reuse {
            if tiled { return Err("KV reuse conflicts with original tiled prefill".into()); }
            return Ok(if strict_q1 { Self::ReuseKvPrefillStrictQ1 } else { Self::ReuseKvPrefill });
        }
        if strict_q1 {
            if tiled { return Err("strict Q1 conflicts with original tiled prefill".into()); }
            return Ok(if ordered_prefill { Self::OrderedPrefillStrictQ1 } else { Self::StrictQ1 });
        }
        match (tiled, fidelity, ordered_prefill) {
            (true, _, true) => {
                Err("the two experimental prefill packs are mutually exclusive".into())
            }
            (false, _, true) => Ok(Self::OrderedPrefill),
            (false, false, false) => Ok(Self::Native),
            (true, false, false) => Ok(Self::Tiled),
            (false, true, false) => Ok(Self::Fidelity),
            (true, true, false) => {
                Err("tiled prefill and ordered fidelity cannot be selected together".into())
            }
        }
    }

    fn ordered(self) -> bool {
        matches!(self, Self::Fidelity | Self::OrderedPrefill | Self::StrictQ1 | Self::OrderedPrefillStrictQ1) || self.reuse_kv_prefill()
    }

    fn strict_q1(self) -> bool { matches!(self, Self::StrictQ1 | Self::OrderedPrefillStrictQ1 | Self::ReuseKvPrefillStrictQ1) }

    fn reuse_kv_prefill(self) -> bool { matches!(self, Self::ReuseKvPrefill | Self::ReuseKvPrefillStrictQ1) }

    fn tiled_rows(self, rows: usize) -> bool {
        rows > 1 && (matches!(self, Self::Tiled | Self::OrderedPrefill | Self::OrderedPrefillStrictQ1) || self.reuse_kv_prefill())
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum HeadRows {
    None,
    Last,
    All,
}

pub enum BatchHeadOut {
    Argmax(Vec<Vec<i32>>),
    Logits(Vec<Vec<f32>>),
}

pub(crate) struct PairedForward {
    pub logits: [Vec<f32>; 2],
    pub ordered_expert_dispatches: [[usize; 2]; 2],
    pub pack32_expert_dispatches: [[usize; 2]; 2],
    pub score_dispatches: [[ScoreDispatches; 2]; 2],
    pub reuse_dispatches: [[ReuseDispatches; 2]; 2],
    pub handoffs: [Option<PrefillHandoff>; 2],
}

#[cfg(test)]
pub(crate) use tests::submission_scopes::{mock_head_scores, mock_rank_pair};

fn weights_for_rank(manifest: &Manifest, rank: usize, split: ResidentSplit) -> Result<u64, String> {
    let span = split.span(rank);
    if !matches!(manifest.shape, ExecutionShape::Hy4Flash(s)
        if s.matches_target_rank(rank, span.clone()))
    {
        return Err(format!("expected Hy4 rank {rank} for layers {span:?}"));
    }
    manifest
        .device_tensors
        .iter()
        .flat_map(|d| &d.ranges)
        .try_fold(0u64, |total, range| {
            total
                .checked_add(range.byte_length)
                .ok_or_else(|| "Hy4 resident weight bytes overflow".into())
        })
}

impl ResidentConfig {
    fn math_mode(&self) -> Result<MathMode, String> {
        let mode = MathMode::select(
            self.experimental_prefill,
            self.fidelity,
            self.experimental_ordered_prefill,
            self.strict_q1,
            self.reuse_kv_prefill,
        )?;
        if self.rope_phase_cache.is_some() && !mode.ordered() {
            return Err("the Hy4 RoPE phase cache requires ordered target arithmetic".into());
        }
        Ok(mode)
    }

    /// Authenticates exported package manifests and validates the pinned shape and placement.
    /// Returns native device-weight bytes per rank. No CUDA, pack or checkpoint I/O occurs.
    pub fn inspect(&self) -> Result<[u64; 2], String> {
        self.math_mode()?;
        let mut bytes = [0; 2];
        for (rank, source) in self.ranks.iter().enumerate() {
            let mapped = MappedFile::open(&source.package).map_err(err)?;
            let package = ExecutionPackage::parse_with_manifest_sha256(
                mapped.bytes(),
                &source.manifest_sha256,
            )
            .and_then(ExecutionPackage::validate)
            .map_err(err)?;
            bytes[rank] = weights_for_rank(package.manifest(), rank, self.split)?;
        }
        Ok(bytes)
    }
}

const HEAD_TILE: usize = 16;
const ARGMAX_TILES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankMemory {
    pub weights: u64,
    pub host_weights: u64,
    pub host_pinned: u64,
    pub cache: u64,
    pub workspaces: u64,
    /// Included in workspaces and retained for the worker lifetime.
    pub prefill_dequant_cache_bytes: u64,
    pub prefill_dequant_cache_matrices: usize,
    /// Maximum of prepacking and steady-state allocations explicitly owned by this executor.
    /// Driver modules and cuBLASLt internal allocations are excluded.
    pub peak: u64,
}

impl RankMemory {
    /// Steady allocation and startup peak when a draft is loaded after target prepacking.
    pub fn with_draft(self, draft_bytes: u64) -> Result<(u64, u64), String> {
        let steady = self
            .weights
            .checked_add(self.cache)
            .and_then(|n| n.checked_add(self.workspaces))
            .and_then(|n| n.checked_add(draft_bytes))
            .ok_or("Hy4 target and draft footprint overflow")?;
        Ok((steady, self.peak.max(steady)))
    }

    fn check_free(self, ctx: &Context, rank: usize, draft_bytes: u64) -> Result<(), String> {
        let (_, required) = self.with_draft(draft_bytes)?;
        let free = ctx.memory_info().map_err(err)?.0 as u64;
        if free < required {
            return Err(format!(
                "Hy4 rank {rank} needs at least {required} device bytes, {free} available (target {self:?}, draft {draft_bytes} bytes)"
            ));
        }
        Ok(())
    }
}

fn memory(
    manifest: &Manifest,
    rank: usize,
    layout: &CacheLayout,
    sms: usize,
    mode: MathMode,
    rope_bytes: u64,
    prefill_dequant_cache_mib: u64,
    fast_decode: bool,
) -> Result<RankMemory, String> {
    weights_for_rank(manifest, rank, layout.split())?;
    let rows = layout.max_stage_rows();
    if sms == 0 || sms > i32::MAX as usize || rows > i32::MAX as usize / 13824 {
        return Err("Hy4 launch geometry exceeds the SM80 kernel index range".into());
    }
    let native = manifest
        .device_tensors
        .iter()
        .filter(|d| !device::routed_parameter(&d.name))
        .flat_map(|d| &d.ranges)
        .map(|r| r.byte_length)
        .sum::<u64>();
    let span = layout.split().span(rank);
    let dequant = dequant_cache::Plan::select(manifest, span.clone(), prefill_dequant_cache_mib)?;
    let routed = span.clone().filter(|i| *i != 0).count();
    let weights = native + (routed * MoeLayer::DEVICE_BYTES) as u64;
    let cache = layout.device_bytes()[rank];
    let head = if rank == 1 {
        rows.min(HEAD_TILE) * (HIDDEN * 2 + VOCAB * 4 + if mode.ordered() { HIDDEN * 4 } else { 0 })
    } else {
        0
    };
    let workspaces = (Attention::workspace_bytes_for(rows, fast_decode)?
        + MoeWorkspace::device_bytes_for(rows, sms, fast_decode)
        + LayerScratch::bytes(rank, rows)
        + Graph::joined_engram_bytes(span.clone())
        + device::BLAS_BYTES
        + 2 * device::DEQUANT_ELEMENTS
        + head) as u64 + rope_bytes;
    let workspaces = workspaces
        .checked_add(dequant.bytes)
        .ok_or("Hy4 workspace footprint overflow")?;
    let peak = weights
        .checked_add(
            cache
                .checked_add(workspaces)
                .ok_or("Hy4 footprint overflow")?
                .max(MoeLayer::PREPACK_EXTRA_DEVICE_BYTES as u64),
        )
        .ok_or("Hy4 footprint overflow")?;
    Ok(RankMemory {
        weights,
        host_weights: manifest.host_tensors.iter().map(|t| t.byte_length).sum(),
        host_pinned: (Graph::engram_staging_bytes(span, rows)
            + rows * STREAMS * HIDDEN * 2
            + if rank == 0 { rows * HIDDEN * 2 } else { rows.min(HEAD_TILE) * VOCAB * 4 }) as u64,
        cache,
        workspaces,
        prefill_dequant_cache_bytes: dequant.bytes,
        prefill_dequant_cache_matrices: dequant.entries.len(),
        peak,
    })
}

impl ResidentConfig {
    /// Dry-run allocation counts for the chosen profile and SM counts.
    pub fn memory_plan(
        &self,
        layout: &CacheLayout,
        sms: [usize; 2],
    ) -> Result<[RankMemory; 2], String> {
        self.memory_plan_with_ihc(layout, sms, false)
    }

    pub(crate) fn memory_plan_with_ihc(
        &self,
        layout: &CacheLayout,
        sms: [usize; 2],
        ordered_ihc: bool,
    ) -> Result<[RankMemory; 2], String> {
        self.memory_plan_with_prefill_transport(layout, sms, ordered_ihc, false)
    }

    pub(crate) fn memory_plan_with_prefill_transport(
        &self,
        layout: &CacheLayout,
        sms: [usize; 2],
        ordered_ihc: bool,
        pp_prefill: bool,
    ) -> Result<[RankMemory; 2], String> {
        let allocation = pp_prefill
            .then(|| PpAllocation::for_capacity(layout.max_stage_rows()))
            .flatten();
        if self.split != layout.split() {
            return Err("Hy4 cache layout and rank packages require the same pipeline split".into());
        }
        let mode = self.math_mode()?;
        let rope_bytes = self.rope_phase_cache.as_ref()
            .map_or(0, |_| RopePhaseSource::device_bytes(layout.context()));
        let plan = |rank: usize| -> Result<RankMemory, String> {
            let _scope = startup::scope(["rank0", "rank1"][rank]);
            let source = &self.ranks[rank];
            let mapped = MappedFile::open(&source.package).map_err(err)?;
            let package =
                ReferencePackage::validate_manifest_only(mapped.bytes(), &source.manifest_sha256)
                    .map_err(err)?;
            let mut plan = memory(
                package.manifest(), rank, layout, sms[rank], mode, rope_bytes,
                self.prefill_dequant_cache_mib, self.fast_decode,
            )?;
            let device_bytes = allocation.map_or(0, |a| a.device_bytes()[rank]);
            let pinned_bytes = allocation.map_or(0, |a| a.host_bytes()[rank]);
            let ihc_bytes = if ordered_ihc { ordered_ihc::SCRATCH_BYTES } else { 0 };
            let fast_bytes = if self.fast_decode {
                fast_decode::FastDecode::workspace_bytes(layout.max_stage_rows()) as u64
            } else {
                0
            };
            plan.workspaces = plan.workspaces.checked_add(device_bytes + ihc_bytes + fast_bytes)
                .ok_or("Hy4 workspace footprint overflow")?;
            plan.host_pinned = plan.host_pinned.checked_add(pinned_bytes)
                .ok_or("Hy4 pinned footprint overflow")?;
            plan.peak = plan.with_draft(0)?.1;
            Ok(plan)
        };
        Ok([plan(0)?, plan(1)?])
    }
}

struct Rank<'c> {
    dev: RankDevice<'c>,
    graph: Graph<'c>,
    decode_graphs: cuda_graph::RankDecodeGraphCache<'c>,
    batch_graphs: cuda_graph::RankBatchGraphCache<'c>,
    inflight_event: Option<crate::cuda::Event<'c>>,
    decode_meta: cuda_graph::DeviceStepMeta<'c>,
    commit_meta: [cuda_graph::DeviceStepMeta<'c>; 4],
    commit_events: [Option<crate::cuda::Event<'c>>; 4],
    commit_ring: usize,
    preplanned_rows: std::collections::HashSet<usize>,
}

pub(crate) const PARALLEL_ROUTED_EXTRA_HOST_BYTES: usize = MoeLayer::PARALLEL_ROUTED_EXTRA_HOST_BYTES;
pub(crate) const OFFSET_ROUTED_EXTRA_STACK_BYTES: usize = MoeLayer::OFFSET_ROUTED_EXTRA_STACK_BYTES;

impl<'c> Rank<'c> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &'c Context,
        config: &ResidentConfig,
        rank: usize,
        layout: &CacheLayout,
        plan: RankMemory,
        draft_bytes: u64,
        phase_cache: Option<&RopePhaseCache>,
        package: &ReferencePackage<'_>,
    ) -> Result<(Self, Arc<HostTensors>), String> {
        weights_for_rank(package.manifest(), rank, config.split)?;
        let mode = config.math_mode()?;
        plan.check_free(ctx, rank, draft_bytes)?;
        let mut result = Self::from_source_with_fast(
            ctx,
            rank,
            layout,
            config.split.span(rank),
            package,
            &config.packs,
            mode,
            Blas::new(ctx, config.cublaslt.as_deref()).map_err(err)?,
            config.fast_decode,
        )?;
        if config.fast_decode {
            if mode.ordered() {
                return Err("--hy4-fast-decode requires native (non-fidelity) target arithmetic".into());
            }
            result.dev.fast_decode = Some(startup::timed("fast_decode_load", || {
                fast_decode::FastDecode::load(ctx, &config.packs, layout.max_stage_rows())
            })?);
        }
        if let Some(cache) = phase_cache {
            result.graph.attention.install_phase_cache(&result.dev, cache)?;
        }
        if config.prefill_dequant_cache_mib != 0 {
            // Routed prepacking has already released its temporary device buffers.
            let selected = dequant_cache::Plan::select(
                package.manifest(), config.split.span(rank), config.prefill_dequant_cache_mib,
            )?;
            let actual = startup::timed("prefill_dequant_cache_fill", || {
                result.dev.install_prefill_dequant_cache(&selected)
            })?;
            if actual != plan.prefill_dequant_cache_bytes
                || selected.entries.len() != plan.prefill_dequant_cache_matrices
            {
                return Err("Hy4 prefill dequant cache allocation differed from preflight".into());
            }
            println!("{}", serde_json::json!({
                "event": "hy4_prefill_dequant_cache_loaded", "rank": rank,
                "capacity_mib": config.prefill_dequant_cache_mib, "device_bytes": actual,
                "matrices": selected.entries.len(),
            }));
        }
        // Reclaim page cache from one-shot GPU-only checkpoint shards so host-resident
        // Engram tables (~66.7 GiB) stay hot in host RAM without runtime NVMe page faults.
        package.host_tensors().drop_all_device_only_page_cache();
        Ok((result, package.host_tensors().clone()))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn from_source(
        ctx: &'c Context,
        rank: usize,
        layout: &CacheLayout,
        span: Range<usize>,
        source: &ReferencePackage<'_>,
        packs: &Path,
        mode: MathMode,
        blas: Blas<'c>,
    ) -> Result<Self, String> {
        Self::from_source_with_fast(ctx, rank, layout, span, source, packs, mode, blas, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_source_with_fast(
        ctx: &'c Context,
        rank: usize,
        layout: &CacheLayout,
        span: Range<usize>,
        source: &ReferencePackage<'_>,
        packs: &Path,
        mode: MathMode,
        blas: Blas<'c>,
        fast_decode: bool,
    ) -> Result<Self, String> {
        let assigned = layout.split().span(rank);
        if span.is_empty() || span.start < assigned.start || span.end > assigned.end {
            return Err(format!("Hy4 rank {rank} graph span {span:?} is outside {assigned:?}"));
        }
        if source.routed_upload().parallel()
            && !matches!(source.manifest().shape, ExecutionShape::Hy4Flash(s)
                if s.first_layer as usize == span.start && s.last_layer as usize + 1 == span.end)
        {
            return Err("parallel routed upload must consume the full authenticated rank span".into());
        }
        let stream = ctx.stream().map_err(err)?;
        let modules = startup::span("target_modules_load");
        let kernels = Kernels::load(ctx, packs, mode)?;
        let moe = if mode.ordered() {
            MoeKernels::load_for_math(ctx, &packs.join("moe"), true)?
        } else {
            MoeKernels::load(ctx, &packs.join("moe"))?
        };
        drop(modules);
        let uploads = startup::span("target_weights_load");
        let weights = Weights::load(ctx, &stream, source, &span)?;
        let mut routed = std::collections::BTreeMap::new();
        {
            let mut moe_loader = moe::MoeLoader::new(ctx, &stream, &moe)?;
            let layers: Vec<usize> = span.clone().filter(|i| *i != 0).collect();
            if fast_decode && source.routed_upload().parallel() {
                for (layer, loaded) in moe_loader.load_layers_pipelined(source, &layers)? {
                    routed.insert(layer, loaded);
                }
            } else {
                for layer in layers {
                    routed.insert(layer, moe_loader.load_layer(source, layer)?);
                }
            }
            moe_loader.finish()?;
        }
        drop(uploads);
        let _setup = startup::span("rank_graph_workspace_setup");
        let dev = RankDevice::new(ctx, stream, rank, layout, weights, kernels, blas)?;
        let graph = Graph::new(
            &dev,
            span,
            routed,
            moe,
            source.host_tensors().clone(),
            layout.max_stage_rows(),
            fast_decode,
        )?;
        source.host_tensors().verify_startup_identities().map_err(err)?;
        let decode_meta = cuda_graph::DeviceStepMeta::new(ctx)?;
        let commit_meta = [
            cuda_graph::DeviceStepMeta::new(ctx)?,
            cuda_graph::DeviceStepMeta::new(ctx)?,
            cuda_graph::DeviceStepMeta::new(ctx)?,
            cuda_graph::DeviceStepMeta::new(ctx)?,
        ];
        Ok(Self {
            dev,
            graph,
            decode_graphs: cuda_graph::RankDecodeGraphCache::new(),
            batch_graphs: cuda_graph::RankBatchGraphCache::new(),
            inflight_event: None,
            decode_meta,
            commit_meta,
            commit_events: [None, None, None, None],
            commit_ring: 0,
            preplanned_rows: std::collections::HashSet::new(),
        })
    }
}

struct Input<'c> {
    tensors: Arc<HostTensors>,
    table: HostTensorRef,
    upload: PinnedBuffer<'c, u16>,
}

impl<'c> Input<'c> {
    fn new(ctx: &'c Context, tensors: Arc<HostTensors>, rows: usize) -> Result<Self, String> {
        let table = tensors
            .tensor_ref("model.embed_tokens.weight")
            .ok_or("rank 0 lacks verified native embedding")?;
        if tensors.bytes_at(table).len() != VOCAB * HIDDEN * 2 {
            return Err("invalid Hy4 embedding extent".into());
        }
        Ok(Self {
            tensors,
            table,
            upload: ctx.allocate_pinned(rows * HIDDEN).map_err(err)?,
        })
    }
    fn stage_tokens(&mut self, plan: &TargetPlan<'_>) -> Result<usize, String> {
        let table = self.tensors.bytes_at(self.table);
        let rows = plan.rows();
        let dst = self.upload.as_mut_bytes().map_err(err)?;
        for (row, out) in rows.iter().zip(dst.chunks_exact_mut(HIDDEN * 2)) {
            let off = row.token as usize * HIDDEN * 2;
            out.copy_from_slice(&table[off..off + HIDDEN * 2]);
        }
        Ok(rows.len())
    }
    fn upload_staged_streams(
        &self,
        dev: &RankDevice<'c>,
        state: &LayerScratch<'c>,
        rows: usize,
    ) -> Result<(), String> {
        dev.stream
            .copy_from_host_prefix_async(&self.upload, &state.hidden, rows * HIDDEN)
            .map_err(err)?;
        for h in 0..STREAMS {
            dev.stream
                .copy_device_strided(
                    &state.hidden,
                    0,
                    HIDDEN,
                    &state.streams,
                    h * HIDDEN,
                    STREAMS * HIDDEN,
                    HIDDEN,
                    rows,
                )
                .map_err(err)?;
        }
        Ok(())
    }
    fn embed(
        &mut self,
        dev: &RankDevice<'c>,
        state: &LayerScratch<'c>,
        plan: &TargetPlan<'_>,
    ) -> Result<(), String> {
        let rows = self.stage_tokens(plan)?;
        self.upload_staged_streams(dev, state, rows)
    }

    fn stage_batch_tokens(&mut self, plans: &[&TargetPlan<'_>]) -> Result<usize, String> {
        let table = self.tensors.bytes_at(self.table);
        let total_rows: usize = plans.iter().map(|p| p.rows().len()).sum();
        let dst = self.upload.as_mut_bytes().map_err(err)?;
        for (row, out) in plans
            .iter()
            .flat_map(|p| p.rows().iter())
            .zip(dst.chunks_exact_mut(HIDDEN * 2))
        {
            let off = row.token as usize * HIDDEN * 2;
            out.copy_from_slice(&table[off..off + HIDDEN * 2]);
        }
        Ok(total_rows)
    }

    fn embed_batch(
        &mut self,
        dev: &RankDevice<'c>,
        state: &LayerScratch<'c>,
        plans: &[&TargetPlan<'_>],
    ) -> Result<(), String> {
        let total_rows = self.stage_batch_tokens(plans)?;
        self.upload_staged_streams(dev, state, total_rows)
    }

    fn row(&self, id: u32) -> Result<&[u8], String> {
        let start = (id as usize)
            .checked_mul(HIDDEN * 2)
            .ok_or("embedding offset overflow")?;
        self.tensors
            .bytes_at(self.table)
            .get(start..start + HIDDEN * 2)
            .ok_or_else(|| format!("invalid Hy4 token {id}"))
    }
}

enum HeadInput<'a, 'c> {
    /// Contiguous BF16 hidden matrix starting at `first_row` (row index, not byte offset).
    Bf16(&'a DeviceBuffer<'c, u16>, usize),
    /// Byte-addressed cache span (exact prefix cache hit).
    Cache(&'a DeviceBuffer<'c, u8>, usize),
}

struct Head<'c> {
    singleton: Option<ordered_head_singleton::OrderedHeadSingleton<'c>>,
    wide: Option<DeviceBuffer<'c, f32>>,
    weight: DeviceBuffer<'c, u16>,
    input: DeviceBuffer<'c, u16>,
    logits: DeviceBuffer<'c, f32>,
    download: PinnedBuffer<'c, f32>,
    argmax_val: Option<DeviceBuffer<'c, f32>>,
    argmax_idx: Option<DeviceBuffer<'c, i32>>,
    argmax_fin: Option<DeviceBuffer<'c, i32>>,
    argmax_out: Option<DeviceBuffer<'c, i32>>,
    argmax_host: Option<PinnedBuffer<'c, i32>>,
    tile: usize,
}

impl<'c> Head<'c> {
    fn new(rank: &Rank<'c>, rows: usize) -> Result<Self, String> {
        let ctx = rank.dev.ctx;
        let tile = HEAD_TILE.min(rows);
        let has_argmax = rank
            .dev
            .fast_decode
            .as_ref()
            .is_some_and(|f| !rank.dev.fidelity() && f.has_fast_gemv());
        Ok(Self {
            singleton: None,
            wide: if rank.dev.fidelity() {
                Some(alloc(ctx, tile, HIDDEN)?)
            } else {
                None
            },
            weight: rank.dev.bf16("lm_head.weight", &[VOCAB, HIDDEN])?.share(),
            input: alloc(ctx, tile, HIDDEN)?,
            logits: alloc(ctx, tile, VOCAB)?,
            download: ctx.allocate_pinned(tile * VOCAB).map_err(err)?,
            argmax_val: has_argmax
                .then(|| alloc(ctx, tile, ARGMAX_TILES))
                .transpose()?,
            argmax_idx: has_argmax
                .then(|| alloc(ctx, tile, ARGMAX_TILES))
                .transpose()?,
            argmax_fin: has_argmax
                .then(|| alloc(ctx, tile, ARGMAX_TILES))
                .transpose()?,
            argmax_out: has_argmax.then(|| alloc(ctx, 2, tile)).transpose()?,
            argmax_host: has_argmax
                .then(|| ctx.allocate_pinned(2 * tile).map_err(err))
                .transpose()?,
            tile,
        })
    }

    #[cfg(test)]
    fn read<const CHECK_FINITE: bool, T: crate::cuda::Element>(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, T>,
        offset: usize,
        rows: usize,
        projection_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let copy_into = |first: usize, m: usize| -> Result<(), String> {
            dev.stream
                .copy_device_bytes(
                    source,
                    offset + first * HIDDEN * 2,
                    &self.input,
                    0,
                    m * HIDDEN * 2,
                )
                .map_err(err)
        };
        if projection_rows < rows {
            return Err("Hy4 head selection exceeds its logical projection rows".into());
        }
        let elements = rows.checked_mul(VOCAB).ok_or("head output size overflow")?;
        let mut logits = Vec::new();
        logits.try_reserve_exact(elements).map_err(err)?;
        for first in (0..rows).step_by(self.tile) {
            let head = coarse::device(&dev.stream, "target_head", Some(first));
            let m = (rows - first).min(self.tile);
            copy_into(first, m)?;
            self.project_tile(dev, &self.input, m, projection_rows)?;
            drop(head);
            self.download_tile::<CHECK_FINITE>(dev, first, m, &mut logits)?;
        }
        Ok(logits)
    }

    fn read_input<const CHECK_FINITE: bool>(
        &self,
        dev: &RankDevice<'c>,
        source: HeadInput<'_, 'c>,
        rows: usize,
        projection_rows: usize,
    ) -> Result<Vec<f32>, String> {
        if projection_rows < rows {
            return Err("Hy4 head selection exceeds its logical projection rows".into());
        }
        let elements = rows.checked_mul(VOCAB).ok_or("head output size overflow")?;
        let mut logits = Vec::new();
        logits.try_reserve_exact(elements).map_err(err)?;
        for first in (0..rows).step_by(self.tile) {
            let head = coarse::device(&dev.stream, "target_head", Some(first));
            let m = (rows - first).min(self.tile);
            let direct_view = match source {
                HeadInput::Bf16(buf, first_row) if dev.ordered.is_none() => {
                    Some(buf.view((first_row + first) * HIDDEN, m * HIDDEN).map_err(err)?)
                }
                HeadInput::Bf16(buf, first_row) => {
                    dev.stream
                        .copy_device_bytes(
                            buf,
                            (first_row + first) * HIDDEN * 2,
                            &self.input,
                            0,
                            m * HIDDEN * 2,
                        )
                        .map_err(err)?;
                    None
                }
                HeadInput::Cache(cache, byte_offset) => {
                    dev.stream
                        .copy_device_bytes(
                            cache,
                            byte_offset + first * HIDDEN * 2,
                            &self.input,
                            0,
                            m * HIDDEN * 2,
                        )
                        .map_err(err)?;
                    None
                }
            };
            let input_buf = direct_view.as_ref().unwrap_or(&self.input);
            self.project_tile(dev, input_buf, m, projection_rows)?;
            drop(head);
            self.download_tile::<CHECK_FINITE>(dev, first, m, &mut logits)?;
        }
        Ok(logits)
    }

    fn project_tile(
        &self,
        dev: &RankDevice<'c>,
        input_buf: &DeviceBuffer<'c, u16>,
        m: usize,
        projection_rows: usize,
    ) -> Result<(), String> {
        if let Some(ordered) = &dev.ordered {
            let wide = self.wide.as_ref().ok_or("missing ordered head input")?;
            ordered.widen(&dev.stream, input_buf, wide, m * HIDDEN)?;
            if dev.independent_q1() && m > 1 {
                for row in 0..m {
                    ordered.head_rows(
                        &dev.stream,
                        &wide.view(row * HIDDEN, HIDDEN).map_err(err)?,
                        &self.weight,
                        &self.logits.view(row * VOCAB, VOCAB).map_err(err)?,
                        1,
                        VOCAB,
                        HIDDEN,
                        1,
                    )?;
                }
            } else {
                let logical = if dev.independent_q1() { 1 } else { projection_rows };
                if logical == 1 && !dev.independent_q1() && let Some(kernel) = &self.singleton {
                    kernel.launch(&dev.stream, wide, &self.weight, &self.logits)?;
                } else {
                    ordered.head_rows(
                        &dev.stream,
                        wide,
                        &self.weight,
                        &self.logits,
                        m,
                        VOCAB,
                        HIDDEN,
                        logical,
                    )?;
                }
            }
        } else if let Some(fast) = &dev.fast_decode
            && let Some(res) = fast.try_bf16_gemv_f32(
                &dev.stream,
                input_buf,
                &self.weight,
                &self.logits,
                m,
                VOCAB,
                HIDDEN,
            )
        {
            res?;
        } else {
            dev.blas
                .gemm_bf16_to_f32(
                    &dev.stream,
                    &dev.workspace,
                    input_buf,
                    &self.weight,
                    &self.logits,
                    m as u32,
                    VOCAB as u32,
                    HIDDEN as u32,
                )
                .map_err(err)?;
        }
        Ok(())
    }

    fn download_tile<const CHECK_FINITE: bool>(
        &self,
        dev: &RankDevice<'c>,
        first: usize,
        m: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        {
            let _timing = coarse::device(&dev.stream, "target_logits_d2h", Some(first));
            dev.stream
                .copy_to_host_range_len_async(&self.logits, 0, &self.download, m * VOCAB)
                .map_err(err)?;
        }
        {
            let _timing = coarse::host("target_logits_fence");
            dev.stream.record_event().map_err(err)?.synchronize().map_err(err)?;
        }
        let block = &self.download.as_slice().map_err(err)?[..m * VOCAB];
        if CHECK_FINITE && !block.iter().all(|v| v.is_finite()) {
            return Err("non-finite native BF16-head logits".into());
        }
        logits.extend_from_slice(block);
        Ok(())
    }

    fn read_argmax(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, u16>,
        first_row: usize,
        rows: usize,
    ) -> Result<Option<Vec<i32>>, String> {
        let (
            Some(fast),
            Some(pval),
            Some(pidx),
            Some(pfin),
            Some(out),
            Some(host),
        ) = (
            dev.fast_decode.as_ref().filter(|f| !dev.fidelity() && f.has_fast_gemv()),
            self.argmax_val.as_ref(),
            self.argmax_idx.as_ref(),
            self.argmax_fin.as_ref(),
            self.argmax_out.as_ref(),
            self.argmax_host.as_ref(),
        )
        else {
            return Ok(None);
        };
        let mut ids = Vec::with_capacity(rows);
        for first in (0..rows).step_by(self.tile) {
            let head = coarse::device(&dev.stream, "target_head", Some(first));
            let m = (rows - first).min(self.tile);
            let input_buf = source
                .view((first_row + first) * HIDDEN, m * HIDDEN)
                .map_err(err)?;
            if let Some(res) = fast.try_bf16_gemv_f32(
                &dev.stream,
                &input_buf,
                &self.weight,
                &self.logits,
                m,
                VOCAB,
                HIDDEN,
            ) {
                res?;
            } else {
                dev.blas
                    .gemm_bf16_to_f32(
                        &dev.stream,
                        &dev.workspace,
                        &input_buf,
                        &self.weight,
                        &self.logits,
                        m as u32,
                        VOCAB as u32,
                        HIDDEN as u32,
                    )
                    .map_err(err)?;
            }
            let out_ids = out.view(0, self.tile).map_err(err)?;
            let out_fin = out.view(self.tile, self.tile).map_err(err)?;
            fast.argmax_f32(
                &dev.stream,
                &self.logits,
                pval,
                pidx,
                pfin,
                &out_ids,
                &out_fin,
                m,
                VOCAB,
                ARGMAX_TILES,
            )?;
            drop(head);
            {
                let _timing = coarse::device(&dev.stream, "target_logits_d2h", Some(first));
                dev.stream
                    .copy_to_host_range_len_async(out, 0, host, 2 * self.tile)
                    .map_err(err)?;
            }
            {
                let _timing = coarse::host("target_logits_fence");
                dev.stream.record_event().map_err(err)?.synchronize().map_err(err)?;
            }
            let slice = host.as_slice().map_err(err)?;
            for row in 0..m {
                if slice[self.tile + row] == 0 {
                    return Err("non-finite native BF16-head logits".into());
                }
                let id = slice[row];
                if !(0..VOCAB as i32).contains(&id) {
                    return Err(format!("invalid GPU argmax token id {id}"));
                }
                ids.push(id);
            }
        }
        Ok(Some(ids))
    }

    fn read_selected_rows_argmax(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, u16>,
        row_indices: &[usize],
    ) -> Result<Option<Vec<i32>>, String> {
        let (
            Some(fast),
            Some(pval),
            Some(pidx),
            Some(pfin),
            Some(out),
            Some(host),
        ) = (
            dev.fast_decode.as_ref().filter(|f| !dev.fidelity() && f.has_fast_gemv()),
            self.argmax_val.as_ref(),
            self.argmax_idx.as_ref(),
            self.argmax_fin.as_ref(),
            self.argmax_out.as_ref(),
            self.argmax_host.as_ref(),
        )
        else {
            return Ok(None);
        };
        let mut ids = Vec::with_capacity(row_indices.len());
        for (tile_idx, chunk) in row_indices.chunks(self.tile).enumerate() {
            let head = coarse::device(&dev.stream, "target_head", Some(tile_idx * self.tile));
            let m = chunk.len();
            for (dst_row, &src_row) in chunk.iter().enumerate() {
                dev.stream
                    .copy_device_bytes(
                        source,
                        src_row * HIDDEN * 2,
                        &self.input,
                        dst_row * HIDDEN * 2,
                        HIDDEN * 2,
                    )
                    .map_err(err)?;
            }
            if let Some(res) = fast.try_bf16_gemv_f32(
                &dev.stream,
                &self.input,
                &self.weight,
                &self.logits,
                m,
                VOCAB,
                HIDDEN,
            ) {
                res?;
            } else {
                dev.blas
                    .gemm_bf16_to_f32(
                        &dev.stream,
                        &dev.workspace,
                        &self.input,
                        &self.weight,
                        &self.logits,
                        m as u32,
                        VOCAB as u32,
                        HIDDEN as u32,
                    )
                    .map_err(err)?;
            }
            let out_ids = out.view(0, self.tile).map_err(err)?;
            let out_fin = out.view(self.tile, self.tile).map_err(err)?;
            fast.argmax_f32(
                &dev.stream,
                &self.logits,
                pval,
                pidx,
                pfin,
                &out_ids,
                &out_fin,
                m,
                VOCAB,
                ARGMAX_TILES,
            )?;
            drop(head);
            {
                let _timing =
                    coarse::device(&dev.stream, "target_logits_d2h", Some(tile_idx * self.tile));
                dev.stream
                    .copy_to_host_range_len_async(out, 0, host, 2 * self.tile)
                    .map_err(err)?;
            }
            {
                let _timing = coarse::host("target_logits_fence");
                dev.stream
                    .record_event()
                    .map_err(err)?
                    .synchronize()
                    .map_err(err)?;
            }
            let slice = host.as_slice().map_err(err)?;
            for row in 0..m {
                if slice[self.tile + row] == 0 {
                    return Err("non-finite native BF16-head logits".into());
                }
                let id = slice[row];
                if !(0..VOCAB as i32).contains(&id) {
                    return Err(format!("invalid GPU argmax token id {id}"));
                }
                ids.push(id);
            }
        }
        Ok(Some(ids))
    }

    fn read_selected_rows_logits<const CHECK_FINITE: bool>(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, u16>,
        row_indices: &[usize],
    ) -> Result<Vec<f32>, String> {
        let elements = row_indices
            .len()
            .checked_mul(VOCAB)
            .ok_or("head output size overflow")?;
        let mut logits = Vec::new();
        logits.try_reserve_exact(elements).map_err(err)?;
        for (tile_idx, chunk) in row_indices.chunks(self.tile).enumerate() {
            let first = tile_idx * self.tile;
            let head = coarse::device(&dev.stream, "target_head", Some(first));
            let m = chunk.len();
            for (dst_row, &src_row) in chunk.iter().enumerate() {
                dev.stream
                    .copy_device_bytes(
                        source,
                        src_row * HIDDEN * 2,
                        &self.input,
                        dst_row * HIDDEN * 2,
                        HIDDEN * 2,
                    )
                    .map_err(err)?;
            }
            self.project_tile(dev, &self.input, m, row_indices.len())?;
            drop(head);
            self.download_tile::<CHECK_FINITE>(dev, first, m, &mut logits)?;
        }
        Ok(logits)
    }

    fn enqueue_argmax_single_tile(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, u16>,
        first_row: usize,
        rows: usize,
    ) -> Result<bool, String> {
        if rows == 0 || rows > self.tile {
            return Ok(false);
        }
        let (
            Some(fast),
            Some(pval),
            Some(pidx),
            Some(pfin),
            Some(out),
            Some(host),
        ) = (
            dev.fast_decode.as_ref().filter(|f| !dev.fidelity() && f.has_fast_gemv()),
            self.argmax_val.as_ref(),
            self.argmax_idx.as_ref(),
            self.argmax_fin.as_ref(),
            self.argmax_out.as_ref(),
            self.argmax_host.as_ref(),
        )
        else {
            return Ok(false);
        };
        let input_buf = source
            .view(first_row * HIDDEN, rows * HIDDEN)
            .map_err(err)?;
        if let Some(res) = fast.try_bf16_gemv_f32(
            &dev.stream,
            &input_buf,
            &self.weight,
            &self.logits,
            rows,
            VOCAB,
            HIDDEN,
        ) {
            res?;
        } else {
            dev.blas
                .gemm_bf16_to_f32(
                    &dev.stream,
                    &dev.workspace,
                    &input_buf,
                    &self.weight,
                    &self.logits,
                    rows as u32,
                    VOCAB as u32,
                    HIDDEN as u32,
                )
                .map_err(err)?;
        }
        let out_ids = out.view(0, self.tile).map_err(err)?;
        let out_fin = out.view(self.tile, self.tile).map_err(err)?;
        fast.argmax_f32(
            &dev.stream,
            &self.logits,
            pval,
            pidx,
            pfin,
            &out_ids,
            &out_fin,
            rows,
            VOCAB,
            ARGMAX_TILES,
        )?;
        dev.stream
            .copy_to_host_range_len_async(out, 0, host, 2 * self.tile)
            .map_err(err)?;
        Ok(true)
    }

    fn finish_argmax_single_tile(
        &self,
        dev: &RankDevice<'c>,
        rows: usize,
    ) -> Result<Vec<i32>, String> {
        let host = self
            .argmax_host
            .as_ref()
            .ok_or("missing argmax host buffer")?;
        dev.stream
            .record_event()
            .map_err(err)?
            .synchronize()
            .map_err(err)?;
        let slice = host.as_slice().map_err(err)?;
        let mut ids = Vec::with_capacity(rows);
        for row in 0..rows {
            if slice[self.tile + row] == 0 {
                return Err("non-finite native BF16-head logits".into());
            }
            let id = slice[row];
            if !(0..VOCAB as i32).contains(&id) {
                return Err(format!("invalid GPU argmax token id {id}"));
            }
            ids.push(id);
        }
        Ok(ids)
    }
}

enum Transfer<'c> {
    Peer,
    Host {
        from: PinnedBuffer<'c, u16>,
        to: PinnedBuffer<'c, u16>,
    },
}

fn handoff_elements(
    source: &DeviceBuffer<'_, u16>, dest: &DeviceBuffer<'_, u16>, rows: usize,
) -> Result<usize, String> {
    let elements = rows.checked_mul(HIDDEN * STREAMS).ok_or("rank handoff length overflow")?;
    if elements == 0 || elements > source.len() || elements > dest.len() {
        return Err("invalid Hy4 rank handoff extent".into());
    }
    Ok(elements)
}

impl<'c> Transfer<'c> {
    /// Deliver the live rows from all four residual streams. Rank zero may reuse its
    /// activation only after the destination-stream fence has completed.
    fn deliver(
        &mut self,
        source_ctx: &'c Context,
        source_stream: &Stream<'c>,
        source: &DeviceBuffer<'c, u16>,
        dest_stream: &Stream<'c>,
        dest: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        let elements = handoff_elements(source, dest, rows)?;
        self.copy_payload(source_ctx, source_stream, source, dest_stream, dest, elements, false)?;
        let _fence = coarse::host("handoff_destination_fence");
        dest_stream.synchronize().map_err(err)
    }

    fn copy_payload(
        &mut self,
        source_ctx: &'c Context,
        source_stream: &Stream<'c>,
        source: &DeviceBuffer<'c, u16>,
        dest_stream: &Stream<'c>,
        dest: &DeviceBuffer<'c, u16>,
        elements: usize,
        source_fenced: bool,
    ) -> Result<(), String> {
        let scope = coarse::scope();
        match self {
            Self::Peer => {
                if !source_fenced {
                    let _fence = coarse::host_for(scope.clone(), "handoff_source_fence");
                    source_stream.synchronize().map_err(err)?;
                }
                let _timing = coarse::device_for(dest_stream, scope.clone(), "handoff_peer", None);
                dest_stream
                    .copy_peer_range(source, source_ctx, 0, dest, 0, elements)
                    .map_err(err)?;
            }
            Self::Host { from, to } => {
                if elements > from.len() || elements > to.len() {
                    return Err("Hy4 host handoff exceeds pinned staging".into());
                }
                {
                    let _timing = coarse::device_for(source_stream, scope.clone(), "handoff_d2h", None);
                    source_stream.copy_to_host_range_len_async(source, 0, from, elements).map_err(err)?;
                }
                {
                    let _fence = coarse::host_for(scope.clone(), "handoff_source_fence");
                    source_stream.record_event().map_err(err)?.synchronize().map_err(err)?;
                }
                {
                    let _copy = coarse::host_for(scope.clone(), "handoff_host_copy");
                    to.as_mut_slice().map_err(err)?[..elements]
                        .copy_from_slice(&from.as_slice().map_err(err)?[..elements]);
                }
                let _timing = coarse::device_for(dest_stream, scope.clone(), "handoff_h2d", None);
                dest_stream
                    .copy_from_host_prefix_async(to, dest, elements)
                    .map_err(err)?;
            }
        }
        Ok(())
    }
}

/// The two CUDA ranks and their physical cache arenas are paired with exactly one CacheStore.
/// Keep execution on the thread owning the CUDA contexts. Commit or discard each ticket after
/// forward completes; use a draft loan for rank-one KV and last-hidden reads.
pub struct ResidentTarget<'ctx> {
    ranks: [Rank<'ctx>; 2],
    input: Input<'ctx>,
    head: Head<'ctx>,
    transfer: Transfer<'ctx>,
    peer_event: SyncEvent<'ctx>,
    peer_event_r1: SyncEvent<'ctx>,
    prefill_codec: PrefillCodec<'ctx>,
    pending: Option<Ticket>,
    trace_enabled: bool,
    routing: HashMap<Ticket, Vec<Vec<u16>>>,
    retired: Option<String>,
    startup_sources: Option<StartupSources>,
}

struct StartupSources {
    checkpoint: [Arc<HostTensors>; 2],
    rank1_package: Option<OpenedFileIdentity>,
}

impl<'c> ResidentTarget<'c> {
    pub fn load(
        ctx: [&'c Context; 2],
        config: &ResidentConfig,
        layout: &CacheLayout,
    ) -> Result<Self, String> {
        Self::load_with_draft(ctx, config, layout, 0)
    }

    pub(crate) fn load_with_experiments(
        ctx: [&'c Context; 2],
        config: &ResidentConfig,
        layout: &CacheLayout,
        rank1_draft_bytes: u64,
        projection: Option<&ProjectionPrefillSource>,
        projection_q1: Option<&ProjectionQ1Source>,
        q1_expand: Option<&Q1ExpandSource>,
        ordered_expert: Option<&OrderedExpertPrefillSource>,
        ordered_head: Option<&OrderedHeadSingletonSource>,
        ordered_ihc: Option<&ordered_ihc::OrderedIhcSource>,
        index_scores: Option<&IndexScoresSource>,
        pp_prefill: Option<&PpPrefillSource>,
        pack32_expert: Option<&Pack32ExpertSource>,
        cyclic32: Option<&Cyclic32Source>,
        packed_consumer: Option<&PackedConsumerSource>,
    ) -> Result<Self, String> {
        if projection.is_none()
            && projection_q1.is_none()
            && q1_expand.is_none()
            && ordered_expert.is_none()
            && ordered_head.is_none()
            && ordered_ihc.is_none()
            && index_scores.is_none()
            && pp_prefill.is_none()
            && pack32_expert.is_none()
            && cyclic32.is_none()
            && packed_consumer.is_none()
        {
            return Self::load_with_draft(ctx, config, layout, rank1_draft_bytes);
        }
        let mode = config.math_mode()?;
        if (projection.is_some() || projection_q1.is_some()) && !mode.ordered() {
            return Err("W18 ordered projection requires ordered target arithmetic".into());
        }
        if q1_expand.is_some() && !mode.strict_q1() {
            return Err("Hy4 Q1 expansion requires strict Q1".into());
        }
        if cyclic32.is_some() && !mode.reuse_kv_prefill() {
            return Err("Hy4 cyclic32 requires ordered KV-reuse prefill".into());
        }
        if packed_consumer.is_some() && !mode.reuse_kv_prefill() {
            return Err("Hy4 packed consumer requires ordered KV-reuse prefill".into());
        }
        if ordered_expert.is_some() && !mode.ordered() {
            return Err("Hy4 ordered expert prefill requires ordered target arithmetic".into());
        }
        if pack32_expert.is_some() && !mode.ordered() {
            return Err("Hy4 ordered Pack32 singleton expert requires ordered target arithmetic".into());
        }
        if ordered_head.is_some() && !mode.ordered() {
            return Err("Hy4 ordered singleton head requires ordered target arithmetic".into());
        }
        if ordered_ihc.is_some() && !mode.ordered() {
            return Err("Hy4 ordered iHC requires ordered target arithmetic".into());
        }
        if index_scores.is_some() && !(mode.ordered() && mode.tiled_rows(64)) {
            return Err("Hy4 tiled index scores requires the W8 ordered prefill scorer".into());
        }
        let singleton_head = ordered_head.map(|source| {
            startup::timed("ordered_head_singleton_load", || source.load(ctx[1]))
        }).transpose()?;
        let experts = ordered_expert.map(|source| {
            startup::timed("ordered_expert_prefill_load", || -> Result<_, String> {
                Ok([source.load(ctx[0])?, source.load(ctx[1])?])
            })
        }).transpose()?;
        let pack32 = pack32_expert.map(|source| {
            startup::timed("pack32_expert_load", || -> Result<_, String> {
                Ok([source.load(ctx[0])?, source.load(ctx[1])?])
            })
        }).transpose()?;
        let projections = projection.map(|source| {
            startup::timed("ordered_projection_prefill_load", || -> Result<_, String> {
                Ok([source.load(ctx[0])?, source.load(ctx[1])?])
            })
        }).transpose()?;
        let singleton_projections = projection_q1.map(|source| {
            startup::timed("ordered_projection_q1_load", || -> Result<_, String> {
                Ok([source.load(ctx[0])?, source.load(ctx[1])?])
            })
        }).transpose()?;
        let expansions = q1_expand.map(|source| {
            startup::timed("q1_expand_kv_load", || -> Result<_, String> {
                Ok([source.load(ctx[0])?, source.load(ctx[1])?])
            })
        }).transpose()?;
        let cyclic32 = cyclic32.map(|source| {
            let load = |rank: usize, scope| {
                let _scope = startup::scope(scope);
                startup::timed("cyclic32_load", || source.load(ctx[rank]))
            };
            Ok::<_, String>([load(0, "rank0")?, load(1, "rank1")?])
        }).transpose()?;
        let mut target = Self::load_resident(ctx, config, layout, rank1_draft_bytes, ordered_ihc.is_some(), pp_prefill)?;
        if let Some(source) = ordered_ihc {
            startup::timed("ordered_ihc_load", || -> Result<(), String> {
                for rank in &mut target.ranks {
                    rank.dev.ordered_ihc = Some(source.load(rank.dev.ctx)?);
                }
                Ok(())
            })?;
        }
        if let Some(source) = index_scores {
            startup::timed("index_scores_load", || -> Result<(), String> {
                for rank in &mut target.ranks {
                    rank.dev.install_index_scores(source)?;
                }
                Ok(())
            })?;
        }
        target.head.singleton = singleton_head;
        if let Some(kernels) = projections {
            for (rank, kernels) in target.ranks.iter_mut().zip(kernels) {
                rank.dev.projection_prefill = Some(kernels);
            }
        }
        if let Some(kernels) = singleton_projections {
            for (rank, kernel) in target.ranks.iter_mut().zip(kernels) {
                rank.dev.projection_q1 = Some(kernel);
            }
        }
        if let Some(kernels) = expansions {
            for (rank, kernel) in target.ranks.iter_mut().zip(kernels) {
                rank.dev.q1_expand = Some(kernel);
            }
        }
        if let Some(kernels) = cyclic32 {
            for (rank, kernel) in target.ranks.iter_mut().zip(kernels) {
                rank.dev.cyclic32 = Some(kernel);
            }
        }
        if let Some(source) = packed_consumer {
            for (rank, scope) in target.ranks.iter_mut().zip(["rank0", "rank1"]) {
                let _scope = startup::scope(scope);
                rank.dev.packed_consumer = Some(startup::timed("packed_consumer_load", || source.load(rank.dev.ctx))?);
            }
        }
        if let Some(kernels) = experts {
            for (rank, kernel) in target.ranks.iter_mut().zip(kernels) {
                rank.graph.ordered_expert_prefill = Some(kernel);
            }
        }
        if let Some(kernels) = pack32 {
            for (rank, kernel) in target.ranks.iter_mut().zip(kernels) {
                if !rank.graph.moe.pack32_compatible {
                    return Err("Hy4 ordered Pack32 singleton expert requires the qualified W9 fidelity cubin".into());
                }
                rank.graph.pack32_expert = Some(kernel);
            }
        }
        Ok(target)
    }

    pub(crate) fn last_score_dispatches(&self) -> [ScoreDispatches; 2] {
        self.ranks.each_ref().map(|rank| rank.dev.score_dispatches.get())
    }

    pub(crate) fn last_reuse_dispatches(&self) -> [ReuseDispatches; 2] {
        self.ranks.each_ref().map(|rank| rank.dev.reuse_dispatches.get())
    }

    pub(crate) fn last_ordered_expert_dispatches(&self) -> [usize; 2] {
        self.ranks.each_ref().map(|rank| rank.graph.ordered_expert_dispatches)
    }

    pub(crate) fn last_pack32_expert_dispatches(&self) -> [usize; 2] {
        self.ranks.each_ref().map(|rank| rank.graph.pack32_expert_dispatches)
    }

    /// Loads both ranks concurrently (Rank 1 PCIe x4 prioritized from t=0 alongside Rank 0)
    /// into caller-owned context slots using the audited `EmptyContextSlot` pattern.
    pub fn load_resident_parallel(
        rank0_slot: &'c mut Option<Context>,
        rank1_slot: &'c mut Option<Context>,
        devices: [i32; 2],
        config: &ResidentConfig,
        layout: &CacheLayout,
        rank1_draft_bytes: u64,
    ) -> Result<([&'c Context; 2], Self), String> {
        if devices[0] == devices[1] {
            return Err(format!(
                "Hy4 PP2 requires two distinct SM80 devices, got {devices:?}"
            ));
        }
        let phase_cache = config
            .rope_phase_cache
            .as_ref()
            .map(|source| {
                startup::timed("rope_phase_cache_authenticate", || {
                    RopePhaseCache::open(source, &config.checkpoint)
                })
            })
            .transpose()?;
        let rows = layout.max_stage_rows();
        let routed_upload = match (config.parallel_routed_upload, config.offset_routed_readers) {
            (true, true) if cfg!(target_os = "linux") => RoutedUpload::OffsetReaders,
            (true, false) => RoutedUpload::Parallel,
            (false, false) => RoutedUpload::Serial,
            (_, true) => {
                return Err(
                    "offset routed readers require Linux and parallel routed upload".into(),
                );
            }
        };
        let load_one = |ctx: &'c Context,
                        rank: usize,
                        source: &ReferencePackage<'_>|
         -> Result<(Rank<'c>, Arc<HostTensors>), String> {
            let info = ctx.device_info();
            if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
                return Err(format!("Hy4 PP2 requires SM80 device, got {info:?}"));
            }
            let sms = usize::try_from(ctx.multi_processor_count().map_err(err)?).map_err(err)?;
            let plans = config.memory_plan_with_prefill_transport(
                layout,
                [sms, sms],
                false,
                false,
            )?;
            let draft_b = [0, rank1_draft_bytes][rank];
            plans[rank].check_free(ctx, rank, draft_b)?;
            Rank::load(
                ctx,
                config,
                rank,
                layout,
                plans[rank],
                draft_b,
                phase_cache.as_ref(),
                source,
            )
        };
        let (ctx, [(first, host), (second, host1)], startup_rank1_package) =
            startup_packages::load_pair_parallel(
                rank0_slot,
                rank1_slot,
                devices,
                &config.ranks,
                &config.checkpoint,
                routed_upload,
                config.overlap_rank_host_verify,
                true,
                Context::new,
                |ctx0, pkg0| load_one(ctx0, 0, pkg0),
                |(rank0, _host)| rank0.dev.stream.synchronize().map_err(err),
                |ctx1, pkg1| load_one(ctx1, 1, pkg1),
            )?;
        let a = ctx[0].device_info();
        let startup_sources = (config.parallel_routed_upload || config.overlap_rank_host_verify)
            .then(|| StartupSources {
                checkpoint: [Arc::clone(&host), host1],
                rank1_package: startup_rank1_package,
            });
        let input = Input::new(ctx[0], host, rows)?;
        let head = Head::new(&second, rows)?;
        let transfer = if ctx[1].can_access_peer(a.ordinal).map_err(err)? {
            ctx[1].enable_peer_access(ctx[0]).map_err(err)?;
            Transfer::Peer
        } else {
            Transfer::Host {
                from: ctx[0]
                    .allocate_pinned(rows * HIDDEN * STREAMS)
                    .map_err(err)?,
                to: ctx[1]
                    .allocate_pinned(rows * HIDDEN * STREAMS)
                    .map_err(err)?,
            }
        };
        let target = Self {
            ranks: [first, second],
            input,
            head,
            transfer,
            peer_event: ctx[0].sync_event().map_err(err)?,
            peer_event_r1: ctx[1].sync_event().map_err(err)?,
            prefill_codec: PrefillCodec::Off,
            pending: None,
            trace_enabled: false,
            routing: HashMap::new(),
            retired: None,
            startup_sources,
        };
        target.verify_startup_sources()?;
        Ok((ctx, target))
    }

    /// Checks both devices before uploading either rank. The draft's authenticated
    /// allocation plan includes its GPU1 embedding, weights and workspace.
    pub fn load_with_draft(
        ctx: [&'c Context; 2],
        config: &ResidentConfig,
        layout: &CacheLayout,
        rank1_draft_bytes: u64,
    ) -> Result<Self, String> {
        Self::load_resident(ctx, config, layout, rank1_draft_bytes, false, None)
    }

    fn load_resident(
        ctx: [&'c Context; 2],
        config: &ResidentConfig,
        layout: &CacheLayout,
        rank1_draft_bytes: u64,
        ordered_ihc: bool,
        pp_prefill: Option<&PpPrefillSource>,
    ) -> Result<Self, String> {
        let [a, b] = ctx.map(Context::device_info);
        if a.ordinal == b.ordinal
            || [a, b]
                .iter()
                .any(|d| (d.compute_capability_major, d.compute_capability_minor) != (8, 0))
        {
            return Err(format!(
                "Hy4 PP2 requires two distinct SM80 devices, got {a:?} and {b:?}"
            ));
        }
        let sms =
            |ctx: &Context| usize::try_from(ctx.multi_processor_count().map_err(err)?).map_err(err);
        let active_prefill = pp_prefill.filter(|source| source.eligible(ctx));
        let plans = config.memory_plan_with_prefill_transport(
            layout, [sms(ctx[0])?, sms(ctx[1])?], ordered_ihc, active_prefill.is_some(),
        )?;
        plans[0].check_free(ctx[0], 0, 0)?;
        plans[1].check_free(ctx[1], 1, rank1_draft_bytes)?;
        let phase_cache = config.rope_phase_cache.as_ref().map(|source| {
            startup::timed("rope_phase_cache_authenticate", || RopePhaseCache::open(source, &config.checkpoint))
        }).transpose()?;
        let rows = layout.max_stage_rows();
        let routed_upload = match (config.parallel_routed_upload, config.offset_routed_readers) {
            (true, true) if cfg!(target_os = "linux") => RoutedUpload::OffsetReaders,
            (true, false) => RoutedUpload::Parallel,
            (false, false) => RoutedUpload::Serial,
            (_, true) => return Err("offset routed readers require Linux and parallel routed upload".into()),
        };
        let ([(first, host), (second, host1)], startup_rank1_package) = startup_packages::load_pair(
            &config.ranks,
            &config.checkpoint,
            routed_upload,
            config.overlap_rank_host_verify,
            |rank, source| {
                Rank::load(
                    ctx[rank], config, rank, layout, plans[rank], [0, rank1_draft_bytes][rank],
                    phase_cache.as_ref(), source,
                )
            },
        )?;
        let startup_sources = (config.parallel_routed_upload || config.overlap_rank_host_verify)
            .then(|| StartupSources {
                checkpoint: [Arc::clone(&host), host1],
                rank1_package: startup_rank1_package,
            });
        let input = Input::new(ctx[0], host, rows)?;
        let head = Head::new(&second, rows)?;
        let transfer = if ctx[1].can_access_peer(a.ordinal).map_err(err)? {
            ctx[1].enable_peer_access(ctx[0]).map_err(err)?;
            Transfer::Peer
        } else {
            Transfer::Host {
                from: ctx[0]
                    .allocate_pinned(rows * HIDDEN * STREAMS)
                    .map_err(err)?,
                to: ctx[1]
                    .allocate_pinned(rows * HIDDEN * STREAMS)
                    .map_err(err)?,
            }
        };
        let prefill_codec = match (pp_prefill, active_prefill, PpAllocation::for_capacity(rows)) {
            (None, _, _) => PrefillCodec::Off,
            (_, None, _) => PrefillCodec::Unsupported,
            (_, Some(source), Some(allocation)) => {
                PrefillCodec::Ready(startup::timed("pp_prefill_codec_load", || source.load(ctx, allocation))?)
            }
            (_, Some(_), None) => PrefillCodec::NoQualifiedWidth,
        };
        let target = Self {
            ranks: [first, second],
            input,
            head,
            transfer,
            peer_event: ctx[0].sync_event().map_err(err)?,
            peer_event_r1: ctx[1].sync_event().map_err(err)?,
            prefill_codec,
            pending: None,
            trace_enabled: false,
            routing: HashMap::new(),
            retired: None,
            startup_sources,
        };
        target.verify_startup_sources()?;
        Ok(target)
    }

    #[cfg(test)]
    pub(crate) fn install_mock_prefill_codec(&mut self, source: &PpPrefillSource, rows: usize) -> Result<(), String> {
        let ctx = self.ranks.each_ref().map(|rank| rank.dev.ctx);
        let allocation = PpAllocation::for_capacity(rows).ok_or("mock PP prefill width")?;
        if !source.eligible(ctx) {
            return Err("mock rank order does not match PP prefill".into());
        }
        self.prefill_codec = PrefillCodec::Ready(source.load(ctx, allocation)?);
        Ok(())
    }

    /// Loads and validates a static cuBLASLt BF16 GEMM tuning JSON table into both ranks.
    pub fn load_cublaslt_tuning(
        &mut self,
        path: &Path,
    ) -> Result<crate::cuda::CublasLtLoadReport, String> {
        self.usable()?;
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading --cublaslt-tuning {}: {e}", path.display()))?;
        let table = crate::cuda::CublasLtTuning::parse(&text)
            .map_err(|e| format!("parsing --cublaslt-tuning {}: {e}", path.display()))?;
        let report0 = self.ranks[0].dev.load_cublaslt_tuning(&table)?;
        let report1 = self.ranks[1].dev.load_cublaslt_tuning(&table)?;
        eprintln!(
            "Hy4 cuBLASLt tuning loaded from {}: rank0={} rank1={} loaded (skipped metadata={}/{}, algo_check={}/{})",
            path.display(),
            report0.loaded,
            report1.loaded,
            report0.skipped_metadata,
            report1.skipped_metadata,
            report0.skipped_check,
            report1.skipped_check,
        );
        Ok(report0)
    }

    /// Runs standalone startup cuBLASLt autotuning on Rank 0 for the exact Hy4 BF16 GEMM
    /// shapes (`M in [6, 8, 1024, 2048]`), seeds Rank 1 in-memory with the resulting table,
    /// and writes the validated JSON atomically to `path`.
    pub fn autotune_and_save_cublaslt_tuning(&mut self, path: &Path) -> Result<usize, String> {
        self.usable()?;
        let started = std::time::Instant::now();
        let (tuned, mean_speedup) = self.ranks[0].dev.autotune_hy4_cublaslt_shapes()?;
        let table = self.ranks[0].dev.blas.export_tuning();
        let report1 = self.ranks[1].dev.load_cublaslt_tuning(&table)?;
        table
            .write_atomic(path)
            .map_err(|e| format!("writing --save-cublaslt-tuning {}: {e}", path.display()))?;
        eprintln!(
            "Hy4 cuBLASLt startup autotune: {tuned} shapes tuned in {} ms (mean speedup {mean_speedup:.2}x, rank1 seeded={}), saved {} entries to {}",
            started.elapsed().as_millis(),
            report1.loaded,
            table.entries.len(),
            path.display(),
        );
        Ok(tuned)
    }

    /// Recheck both ranks at the normal worker's readiness boundary.
    pub(crate) fn verify_startup_sources(&self) -> Result<(), String> {
        if let Some(sources) = &self.startup_sources {
            if let Some(package) = &sources.rank1_package {
                package.verify().map_err(err)?;
            }
            for source in &sources.checkpoint {
                source.verify_startup_identities().map_err(err)?;
            }
        }
        Ok(())
    }

    pub fn cache_bytes(&self) -> [u64; 2] {
        self.ranks.each_ref().map(|r| r.dev.cache.byte_len() as u64)
    }

    pub fn rank1_device(
        &self,
    ) -> (
        &'c Context,
        &Stream<'c>,
        &Blas<'c>,
        &DeviceBuffer<'c, u8>,
        &DeviceBuffer<'c, u8>,
    ) {
        let dev = &self.ranks[1].dev;
        (dev.ctx, &dev.stream, &dev.blas, &dev.workspace, &dev.cache)
    }

    pub fn rank1_head(&self) -> &DeviceBuffer<'c, u16> {
        &self.head.weight
    }

    pub fn embedding_row(&self, token: u32) -> Result<&[u8], String> {
        self.input.row(token)
    }

    /// Copy actual expert IDs back after each routed layer. This adds a synchronization
    /// per microchunk and must be included when reporting elapsed time for a traced run.
    pub fn set_routing_trace(&mut self, enabled: bool) {
        self.trace_enabled = enabled;
        self.routing.clear();
    }

    /// The last successful single or paired submission. Element zero is global layer 1.
    pub fn take_routing_trace(&mut self, ticket: Ticket) -> Option<Vec<Vec<u16>>> {
        if self.routing.get(&ticket)?.len() != LAYERS - 1 {
            return None;
        }
        self.routing.remove(&ticket)
    }

    fn start_trace(&mut self, tickets: &[Ticket]) {
        self.routing.clear();
        if self.trace_enabled {
            self.routing
                .extend(tickets.iter().map(|&t| (t, Vec::with_capacity(LAYERS - 1))));
        }
    }

    pub fn check_draft(&self, past: &Committed<'_>) -> Result<(), String> {
        self.usable()?;
        if self.pending.is_some()
            || past.layout() != &self.ranks[1].dev.layout
            || past.hidden().is_none()
        {
            return Err("DFly needs a committed target hidden row on the idle rank 1 cache".into());
        }
        Ok(())
    }

    fn usable(&self) -> Result<(), String> {
        match &self.retired {
            Some(reason) => Err(format!("retired Hy4 CUDA executor: {reason}")),
            None => Ok(()),
        }
    }

    fn validate(&self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.usable()?;
        if plan.layout() != &self.ranks[0].dev.layout
            || plan.rows().is_empty()
            || plan.rows().len() > plan.layout().max_stage_rows()
        {
            return Err("invalid cache geometry or empty target block".into());
        }
        for (i, row) in plan.rows().iter().enumerate() {
            if row.position.relative != plan.past().len() + i
                || row.token >= VOCAB as u32
                || matches!(row.token, 120120 | 120124)
            {
                return Err(format!(
                    "invalid Hy4 text token or causal position in row {i}"
                ));
            }
            if !self.ranks[0].graph.attention.phase_cache_covers(row.position.absolute) {
                return Err(format!("Hy4 RoPE phase cache does not cover absolute row {i}"));
            }
        }
        Ok(())
    }

    /// Release all submitted CUDA resources on both ranks, even after partial submission.
    /// A failed CUDA fence permanently retires this executor and its physical cache arenas.
    pub fn drain(&mut self) -> Result<(), String> {
        for r in &mut self.ranks {
            r.graph.clear_prepared_engrams();
        }
        let faults: Vec<_> = self
            .ranks
            .iter()
            .filter_map(|r| {
                r.dev
                    .stream
                    .synchronize()
                    .err()
                    .map(|e| format!("rank {}: {e}", r.dev.rank))
            })
            .collect();
        for r in &mut self.ranks {
            r.inflight_event = None;
        }
        if !faults.is_empty() {
            self.retired = Some(faults.join(", "));
        }
        self.usable()
    }

    pub fn prepare_rank1_engrams_for_plan(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        let grams: Vec<_> = plan.rows().iter().map(|row| row.ngram).collect();
        self.ranks[1].graph.prepare_engrams(&grams)
    }

    fn prepare_rank1_engrams_for_batch(&mut self, plans: &[&TargetPlan<'_>]) -> Result<(), String> {
        let grams: Vec<_> = plans
            .iter()
            .flat_map(|p| p.rows().iter().map(|row| row.ngram))
            .collect();
        self.ranks[1].graph.prepare_engrams(&grams)
    }

    fn drained<T>(&mut self, result: Result<T, String>) -> Result<T, String> {
        let fence = self.drain();
        if result.is_err() || fence.is_err() {
            self.routing.clear();
        }
        match (result, fence) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(e), Ok(())) | (Ok(_), Err(e)) => Err(e),
            (Err(e), Err(f)) => Err(format!("{e}; {f}")),
        }
    }

    fn rank_layers(
        &mut self,
        rank: usize,
        plan: &TargetPlan<'_>,
        mut observe: impl FnMut(&RankDevice<'c>, usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<(), String> {
        let r = &mut self.ranks[rank];
        if rank == 0 {
            self.input.embed(&r.dev, &r.graph.scratch, plan)?;
        }
        r.graph.forward_observed(
            &r.dev,
            plan,
            self.routing.get_mut(&plan.ticket()),
            |layer, streams| observe(&r.dev, layer, streams),
        )
    }

    fn transfer(&mut self, plan: &TargetPlan<'_>) -> Result<Option<PrefillHandoff>, String> {
        let _wall = coarse::host("handoff_wall");
        let [left, right] = &self.ranks;
        let source_ctx = left.dev.ctx;
        let source_stream = &left.dev.stream;
        let source = &left.graph.scratch.streams;
        let dest_stream = &right.dev.stream;
        let dest = &right.graph.scratch.streams;
        let rows = plan.rows().len();
        if plan.is_verification() {
            self.transfer.deliver(source_ctx, source_stream, source, dest_stream, dest, rows)?;
            return Ok(None);
        }
        self.prefill_codec
            .deliver(&mut self.transfer, source_ctx, source_stream, source, dest_stream, dest, rows)
            .map(Some)
    }

    fn logits<const CHECK_FINITE: bool>(
        &self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
    ) -> Result<Vec<f32>, String> {
        let r = &self.ranks[1];
        let n = plan.rows().len();
        // Upstream slices logits_to_keep before calling the vocabulary projection.
        // Last therefore has one logical head row even for a multi-row prefill.
        let (first, count, projection_rows) = match which {
            HeadRows::None => return Ok(Vec::new()),
            HeadRows::Last => (n - 1, 1, 1),
            HeadRows::All => (0, n, n),
        };
        self.head.read_input::<CHECK_FINITE>(
            &r.dev,
            HeadInput::Bf16(&r.graph.scratch.hidden, first),
            count,
            projection_rows,
        )
    }

    /// Runs rank 0 and delivers its four BF16 streams into rank 1's activation buffer.
    pub fn run_rank0(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.rank0_scoped(plan, |_, _| (), |_, _, _| Ok(())).map(|_| ())
    }

    fn rank0_scoped<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        mut enter: impl FnMut(Ticket, usize) -> G,
        observe: impl FnMut(&RankDevice<'c>, usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<Option<PrefillHandoff>, String> {
        self.validate(plan)?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        self.start_trace(&[plan.ticket()]);
        let (layers, scope) = {
            let _scope = enter(plan.ticket(), 0);
            let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
            (self.rank_layers(0, plan, observe), coarse::scope())
        };
        let result = layers.and_then(|()| {
            let _handoff_scope = scope.as_ref().map(|s| profile::enter(s.clone()));
            self.transfer(plan)
        });
        let handoff = {
            let _fence = coarse::host_for(scope, "target_rank0_drain");
            self.drained(result)?
        };
        self.pending = Some(plan.ticket());
        Ok(handoff)
    }

    pub fn run_rank1(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
    ) -> Result<Vec<f32>, String> {
        self.rank1::<true, _>(plan, which, |_, _| (), |_, _, _| Ok(()))
    }

    fn rank1<const CHECK_FINITE: bool, G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        mut enter: impl FnMut(Ticket, usize) -> G,
        observe: impl FnMut(&RankDevice<'c>, usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<Vec<f32>, String> {
        self.validate(plan)?;
        if self.pending != Some(plan.ticket()) {
            return Err("rank 1 handoff does not belong to this target ticket".into());
        }
        self.pending = None;
        let (result, scope) = {
            let _scope = enter(plan.ticket(), 1);
            let layers = {
                let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                self.rank_layers(1, plan, observe)
            };
            (
                layers.and_then(|()| self.logits::<CHECK_FINITE>(plan, which)),
                coarse::scope(),
            )
        };
        let _fence = coarse::host_for(scope, "target_rank1_drain");
        self.drained(result)
    }

    /// Releases a delivered split handoff when the caller cancels before rank 1.
    pub fn discard_handoff(&mut self, ticket: Ticket) -> Result<(), String> {
        if self.pending != Some(ticket) {
            return Err("invalid Hy4 handoff ticket".into());
        }
        self.pending = None;
        self.routing.remove(&ticket);
        self.drain()
    }

    pub fn forward(&mut self, plan: &TargetPlan<'_>, which: HeadRows) -> Result<Vec<f32>, String> {
        self.forward_scoped(plan, which, |_, _| ())
    }

    /// Enter a caller-owned range while the current thread submits each ticket's rank work.
    pub fn forward_scoped<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String> {
        self.forward_observed_impl::<true, true, _>(plan, which, enter, |_, _, _| Ok(()))
    }

    /// Fast greedy verification/decode path: runs `lm_head` + 2-stage GPU argmax and copies
    /// only `2 * m * 4` bytes over PCIe instead of `m * 120,832 * 4` bytes. Returns `Ok(None)`
    /// when GPU argmax is unavailable (fidelity mode or non-fast-decode).
    pub fn forward_argmax_scoped<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        mut enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Option<Vec<i32>>, String> {
        if !(self.ranks[0].dev.fast_decode.is_some()
            && self.ranks[1]
                .dev
                .fast_decode
                .as_ref()
                .is_some_and(|f| !self.ranks[1].dev.fidelity() && f.has_fast_gemv())
            && matches!(self.transfer, Transfer::Peer)
            && plan.is_verification()
            && which != HeadRows::None)
        {
            return Ok(None);
        }
        self.validate(plan)?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        let n = plan.rows().len();
        let (first, count) = match which {
            HeadRows::None => return Ok(Some(Vec::new())),
            HeadRows::Last => (n - 1, 1),
            HeadRows::All => (0, n),
        };
        let past = plan.past().len();
        let do_score =
            past + n > crate::hy4_cache::SELECTED_GROUPS * crate::hy4_cache::GROUP;
        let can_graph = !self.trace_enabled
            && !profile::is_active()
            && n <= super::hy4_resident::fast_decode::ABSORB_MAX_ROWS
            && count <= self.head.tile
            && !self.ranks[0].dev.fidelity()
            && !self.ranks[1].dev.fidelity();
        let can_zero_recapture = can_graph
            && (!do_score || n <= 16)
            && rank_has_zero_recapture_kernels(&self.ranks[0], do_score)
            && rank_has_zero_recapture_kernels(&self.ranks[1], do_score);
        self.start_trace(&[plan.ticket()]);
        let result = (|| {
            {
                let _scope = enter(plan.ticket(), 0);
                let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
                if can_graph {
                    let r0 = &mut self.ranks[0];
                    if r0.preplanned_rows.insert(n) {
                        r0.dev.preplan_decode_gemms(n)?;
                    }
                    self.input.stage_tokens(plan)?;
                    let grams: Vec<_> = plan.rows().iter().map(|row| row.ngram).collect();
                    r0.graph.prepare_engrams(&grams)?;
                    let use_q1h32 = r0
                        .dev
                        .fast_decode
                        .as_ref()
                        .is_some_and(|f| f.has_w15_q1h32_split_meta());
                    let key0 = decode_graph_key(n, plan.slot_index(), past, 0, use_q1h32);
                    let input = &self.input;
                    if can_zero_recapture {
                        stage_rank_decode_meta(r0, plan, past)?;
                        let dev = &r0.dev;
                        let graph = &mut r0.graph;
                        let meta = &r0.decode_meta;
                        r0.decode_graphs.capture_or_replay(&dev.stream, key0, || {
                            graph.attention.clear_cached_phases();
                            input.upload_staged_streams(dev, &graph.scratch, n)?;
                            graph.forward_observed_meta(dev, plan, None, Some(meta), |_, _| Ok(()))
                        })?;
                    } else {
                        r0.graph.attention.sync_page_ids(&r0.dev, plan)?;
                        let dev = &r0.dev;
                        let graph = &mut r0.graph;
                        r0.decode_graphs
                            .capture_or_update_replay(&dev.stream, key0, || {
                                graph.attention.clear_cached_phases();
                                input.upload_staged_streams(dev, &graph.scratch, n)?;
                                graph.forward_observed(dev, plan, None, |_, _| Ok(()))
                            })?;
                    }
                } else {
                    self.rank_layers(0, plan, |_, _, _| Ok(()))?;
                }
            }
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    n,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                let _timing = coarse::device(&right.dev.stream, "handoff_peer", None);
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
            }
            self.prepare_rank1_engrams_for_plan(plan)?;
            if can_graph {
                let _scope = enter(plan.ticket(), 1);
                let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                let r1 = &mut self.ranks[1];
                if r1.preplanned_rows.insert(n) {
                    r1.dev.preplan_decode_gemms(n)?;
                }
                let head_mode = if matches!(which, HeadRows::All) { 2 } else { 1 };
                let use_q1h32 = r1
                    .dev
                    .fast_decode
                    .as_ref()
                    .is_some_and(|f| f.has_w15_q1h32_split_meta());
                let key1 = decode_graph_key(n, plan.slot_index(), past, head_mode, use_q1h32);
                let head = &self.head;
                if can_zero_recapture {
                    stage_rank_decode_meta(r1, plan, past)?;
                    let dev = &r1.dev;
                    let graph = &mut r1.graph;
                    let meta = &r1.decode_meta;
                    r1.decode_graphs.capture_or_replay(&dev.stream, key1, || {
                        graph.attention.clear_cached_phases();
                        graph.forward_observed_meta(dev, plan, None, Some(meta), |_, _| Ok(()))?;
                        let ok = head.enqueue_argmax_single_tile(
                            dev,
                            &graph.scratch.hidden,
                            first,
                            count,
                        )?;
                        if !ok {
                            return Err("single-tile argmax unavailable during graph capture".into());
                        }
                        Ok(())
                    })?;
                } else {
                    r1.graph.attention.sync_page_ids(&r1.dev, plan)?;
                    let dev = &r1.dev;
                    let graph = &mut r1.graph;
                    r1.decode_graphs
                        .capture_or_update_replay(&dev.stream, key1, || {
                            graph.attention.clear_cached_phases();
                            graph.forward_observed(dev, plan, None, |_, _| Ok(()))?;
                            let ok = head.enqueue_argmax_single_tile(
                                dev,
                                &graph.scratch.hidden,
                                first,
                                count,
                            )?;
                            if !ok {
                                return Err("single-tile argmax unavailable during graph capture".into());
                            }
                            Ok(())
                        })?;
                }
                let ids = head.finish_argmax_single_tile(&r1.dev, count)?;
                Ok(Some(ids))
            } else {
                {
                    let _scope = enter(plan.ticket(), 1);
                    let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                    self.rank_layers(1, plan, |_, _, _| Ok(()))?;
                }
                let r = &self.ranks[1];
                self.head
                    .read_argmax(&r.dev, &r.graph.scratch.hidden, first, count)
            }
        })();
        match result {
            Ok(ids) => {
                // GPU 0 already completed before GPU 1 ran; clear Rank 0 pinned in-flight flags (0 wait).
                if let Err(e) = self.ranks[0].dev.stream.synchronize().map_err(err) {
                    return self.drained(Err(e));
                }
                Ok(ids)
            }
            Err(e) => self.drained(Err(e)),
        }
    }

    pub(crate) fn forward_prefill_scoped<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        mut enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<(Vec<f32>, Option<PrefillHandoff>), String> {
        if self.ranks[0].dev.fast_decode.is_some()
            && matches!(self.transfer, Transfer::Peer)
            && !matches!(self.prefill_codec, PrefillCodec::Ready(_))
        {
            self.validate(plan)?;
            if self.pending.is_some() {
                return Err("Hy4 rank 1 has an unconsumed handoff".into());
            }
            self.start_trace(&[plan.ticket()]);
            let result = (|| {
                {
                    let _scope = enter(plan.ticket(), 0);
                    let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
                    self.rank_layers(0, plan, |_, _, _| Ok(()))?;
                }
                {
                    let [left, right] = &self.ranks;
                    let elements = handoff_elements(
                        &left.graph.scratch.streams,
                        &right.graph.scratch.streams,
                        plan.rows().len(),
                    )?;
                    right
                        .dev
                        .stream
                        .join_stream(&left.dev.stream, &self.peer_event)
                        .map_err(err)?;
                    let _timing = coarse::device(&right.dev.stream, "handoff_peer", None);
                    right
                        .dev
                        .stream
                        .copy_peer_range(
                            &left.graph.scratch.streams,
                            left.dev.ctx,
                            0,
                            &right.graph.scratch.streams,
                            0,
                            elements,
                        )
                        .map_err(err)?;
                }
                self.prepare_rank1_engrams_for_plan(plan)?;
                {
                    let _scope = enter(plan.ticket(), 1);
                    let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                    self.rank_layers(1, plan, |_, _, _| Ok(()))?;
                }
                self.logits::<true>(plan, which)
            })();
            let logits = self.drained(result)?;
            return Ok((logits, None));
        }
        let handoff = self.rank0_scoped(plan, &mut enter, |_, _, _| Ok(()))?;
        let logits = self.rank1::<true, _>(plan, which, enter, |_, _, _| Ok(()))?;
        Ok((logits, handoff))
    }

    /// Non-blocking single-terminal prefill fast path (ideal for warm-prefix short tails):
    /// uses GPU-side `join_stream` + overlapped Rank 1 Engram prep (no host sync between
    /// Rank 0 and Rank 1) and 2-stage GPU `read_argmax` when `greedy` is true.
    pub fn forward_prefill_single_terminal(
        &mut self,
        plan: &TargetPlan<'_>,
        greedy: bool,
    ) -> Result<Result<i32, Vec<f32>>, String> {
        if !(self.supports_fast_batch() && !matches!(self.prefill_codec, PrefillCodec::Ready(_))) {
            let (logits, _) = self.forward_prefill_scoped(plan, HeadRows::Last, |_, _| ())?;
            return Ok(Err(logits));
        }
        self.validate(plan)?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        self.start_trace(&[plan.ticket()]);
        let n = plan.rows().len();
        let result = (|| {
            {
                let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
                self.rank_layers(0, plan, |_, _, _| Ok(()))?;
            }
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    n,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                let _timing = coarse::device(&right.dev.stream, "handoff_peer", None);
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
            }
            self.prepare_rank1_engrams_for_plan(plan)?;
            {
                let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                self.rank_layers(1, plan, |_, _, _| Ok(()))?;
            }
            if greedy {
                let r = &self.ranks[1];
                if let Some(ids) =
                    self.head
                        .read_argmax(&r.dev, &r.graph.scratch.hidden, n - 1, 1)?
                {
                    return Ok(Ok(ids[0]));
                }
            }
            self.logits::<true>(plan, HeadRows::Last).map(Err)
        })();
        match result {
            Ok(out) => {
                if let Err(e) = self.ranks[0].dev.stream.synchronize().map_err(err) {
                    return self.drained(Err(e));
                }
                self.ranks[0].inflight_event = None;
                self.ranks[1].inflight_event = None;
                Ok(out)
            }
            Err(e) => self.drained(Err(e)),
        }
    }

    pub fn supports_fast_batch(&self) -> bool {
        self.ranks[0].dev.fast_decode.is_some()
            && self.ranks[1].dev.fast_decode.is_some()
            && !self.ranks[0].dev.fidelity()
            && !self.ranks[1].dev.fidelity()
            && matches!(self.transfer, Transfer::Peer)
    }

    /// Enqueue Rank 0 layers for a single prefill chunk asynchronously on GPU 0.
    pub fn prefill_rank0_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.validate(plan)?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        self.start_trace(&[plan.ticket()]);
        self.rank_layers(0, plan, |_, _, _| Ok(()))
            .or_else(|e| self.drained(Err(e)))
    }

    /// Non-blocking P2P prefill handoff: waits for prior chunk completion so staging buffers are
    /// safe, enqueues P2P DMA GPU 0 -> GPU 1 asynchronously without draining GPU 1 on CPU, and
    /// joins GPU 0 on `peer_event` so the next Rank 0 chunk launches right behind P2P while CPU
    /// overlaps Rank 1 Engram prep, Rank 1 submission, and next-chunk staging.
    pub fn prefill_handoff_async(&mut self, rows: usize) -> Result<(), String> {
        let result = (|| {
            let [left, right] = &self.ranks;
            let elements =
                handoff_elements(&left.graph.scratch.streams, &right.graph.scratch.streams, rows)?;
            left.dev.stream.synchronize().map_err(err)?;
            right.dev.stream.synchronize().map_err(err)?;
            right
                .dev
                .stream
                .copy_peer_range(
                    &left.graph.scratch.streams,
                    left.dev.ctx,
                    0,
                    &right.graph.scratch.streams,
                    0,
                    elements,
                )
                .map_err(err)?;
            left.dev
                .stream
                .join_stream(&right.dev.stream, &self.peer_event_r1)
                .map_err(err)?;
            Ok(())
        })();
        match result {
            Ok(()) => Ok(()),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Synchronize both ranks (completing the previous chunk's Rank 1 + commit and this chunk's
    /// Rank 0) and P2P-copy this chunk's hidden streams GPU 0 -> GPU 1.
    pub fn prefill_handoff_finish(&mut self, rows: usize) -> Result<(), String> {
        let result = (|| {
            let [left, right] = &self.ranks;
            let elements =
                handoff_elements(&left.graph.scratch.streams, &right.graph.scratch.streams, rows)?;
            left.dev.stream.synchronize().map_err(err)?;
            right.dev.stream.synchronize().map_err(err)?;
            right
                .dev
                .stream
                .copy_peer_range(
                    &left.graph.scratch.streams,
                    left.dev.ctx,
                    0,
                    &right.graph.scratch.streams,
                    0,
                    elements,
                )
                .map_err(err)?;
            right.dev.stream.synchronize().map_err(err)?;
            Ok(())
        })();
        match result {
            Ok(()) => Ok(()),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Enqueue Rank 1 layers for the staged prefill chunk asynchronously on GPU 1 so the
    /// next chunk's Rank 0 can run concurrently on GPU 0.
    pub fn prefill_rank1_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.validate(plan)?;
        self.rank_layers(1, plan, |_, _, _| Ok(()))
            .or_else(|e| self.drained(Err(e)))
    }

    /// Run Rank 1 + optional head logits for the final staged prefill chunk and drain both GPUs.
    pub fn prefill_rank1_drain(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
    ) -> Result<Vec<f32>, String> {
        self.validate(plan)?;
        let result = self
            .rank_layers(1, plan, |_, _, _| Ok(()))
            .and_then(|()| self.logits::<true>(plan, which));
        self.drained(result)
    }

    /// Synchronize both rank streams (used on overlapped prefill error cleanup).
    pub fn drain_streams(&mut self) -> Result<(), String> {
        self.drained(Ok(()))
    }

    fn validate_batch_plans(&self, groups: &[&[&TargetPlan<'_>]]) -> Result<(), String> {
        let mut seen_slots = std::collections::HashSet::new();
        let max_rows = self.ranks[0].dev.layout.max_stage_rows();
        for group in groups {
            let mut total_rows = 0usize;
            for plan in *group {
                self.validate(plan)?;
                if !seen_slots.insert(plan.slot_index()) {
                    return Err("Hy4 fused batch requires distinct cache slots".into());
                }
                total_rows = total_rows.saturating_add(plan.rows().len());
            }
            if total_rows == 0 || total_rows > max_rows {
                return Err("Hy4 fused batch row count exceeds stage capacity".into());
            }
        }
        Ok(())
    }

    fn read_batch_head_by_lengths(
        &self,
        row_counts: &[usize],
        greedy_argmax: bool,
    ) -> Result<BatchHeadOut, String> {
        let r = &self.ranks[1];
        let total_rows: usize = row_counts.iter().sum();
        if greedy_argmax
            && let Some(ids) =
                self.head
                    .read_argmax(&r.dev, &r.graph.scratch.hidden, 0, total_rows)?
        {
            let mut out = Vec::with_capacity(row_counts.len());
            let mut off = 0usize;
            for &n in row_counts {
                out.push(ids[off..off + n].to_vec());
                off += n;
            }
            return Ok(BatchHeadOut::Argmax(out));
        }
        let flat = self.head.read_input::<true>(
            &r.dev,
            HeadInput::Bf16(&r.graph.scratch.hidden, 0),
            total_rows,
            total_rows,
        )?;
        let mut out = Vec::with_capacity(row_counts.len());
        let mut off = 0usize;
        for &n in row_counts {
            let elems = n * VOCAB;
            out.push(flat[off..off + elems].to_vec());
            off += elems;
        }
        Ok(BatchHeadOut::Logits(out))
    }

    fn read_batch_head(
        &self,
        plans: &[&TargetPlan<'_>],
        greedy_argmax: bool,
    ) -> Result<BatchHeadOut, String> {
        let counts: Vec<usize> = plans.iter().map(|p| p.rows().len()).collect();
        self.read_batch_head_by_lengths(&counts, greedy_argmax)
    }

    fn batch_graph_key_if_eligible(
        &self,
        plans: &[&TargetPlan<'_>],
    ) -> Option<cuda_graph::BatchGraphKey> {
        if self.trace_enabled
            || profile::is_active()
            || plans.len() < 2
            || plans.len() > attention::MAX_BATCH_MLA_SLOTS
            || self.ranks[0].dev.fidelity()
            || self.ranks[1].dev.fidelity()
            || self.ranks[0].dev.independent_q1()
            || self.ranks[1].dev.independent_q1()
            || !self.ranks[0]
                .dev
                .fast_decode
                .as_ref()
                .is_some_and(|f| f.has_fast_moe())
            || !self.ranks[1]
                .dev
                .fast_decode
                .as_ref()
                .is_some_and(|f| f.has_fast_moe())
            || !self.ranks[0].graph.attention.can_batch_graph(&self.ranks[0].dev)
            || !self.ranks[1].graph.attention.can_batch_graph(&self.ranks[1].dev)
        {
            return None;
        }
        let max_short_visible = crate::hy4_cache::SELECTED_GROUPS * crate::hy4_cache::GROUP;
        if plans.iter().any(|p| {
            let r = p.rows().len();
            !p.is_verification()
                || r == 0
                || r > fast_decode::ABSORB_MAX_ROWS
                || p.past().len() + r > max_short_visible
        }) {
            return None;
        }
        let key = cuda_graph::BatchGraphKey::from_plans(plans)?;
        if key.total_rows() > fast_decode::BATCH_ABSORB_MAX_ROWS {
            return None;
        }
        Some(key)
    }

    fn run_rank0_batch(&mut self, plans: &[&TargetPlan<'_>]) -> Result<(), String> {
        if let Some(key) = self.batch_graph_key_if_eligible(plans) {
            let total_rows = key.total_rows();
            let r0 = &mut self.ranks[0];
            if r0.preplanned_rows.insert(total_rows) {
                r0.dev.preplan_decode_gemms(total_rows)?;
            }
            self.input.stage_batch_tokens(plans)?;
            let grams: Vec<_> = plans
                .iter()
                .flat_map(|p| p.rows().iter().map(|row| row.ngram))
                .collect();
            r0.graph.prepare_engrams(&grams)?;
            if r0
                .graph
                .attention
                .prepare_batch_meta(&r0.dev, r0.graph.span(), plans)?
            {
                let input = &self.input;
                let dev = &r0.dev;
                let graph = &mut r0.graph;
                r0.batch_graphs.capture_or_replay(&dev.stream, key, || {
                    graph.attention.clear_cached_phases();
                    input.upload_staged_streams(dev, &graph.scratch, total_rows)?;
                    graph.forward_batch(dev, plans, true)
                })?;
                r0.graph.clear_prepared_engrams();
                return Ok(());
            }
        }
        let r0 = &mut self.ranks[0];
        self.input.embed_batch(&r0.dev, &r0.graph.scratch, plans)?;
        r0.graph.forward_batch(&r0.dev, plans, false)
    }

    fn run_rank1_batch(
        &mut self,
        plans: &[&TargetPlan<'_>],
        preuploaded_meta: bool,
    ) -> Result<(), String> {
        if let Some(key) = self.batch_graph_key_if_eligible(plans) {
            let total_rows = key.total_rows();
            let r1 = &mut self.ranks[1];
            if r1.preplanned_rows.insert(total_rows) {
                r1.dev.preplan_decode_gemms(total_rows)?;
            }
            let ready = if preuploaded_meta {
                true
            } else {
                r1.graph
                    .attention
                    .prepare_batch_meta(&r1.dev, r1.graph.span(), plans)?
            };
            if ready {
                let dev = &r1.dev;
                let graph = &mut r1.graph;
                r1.batch_graphs.capture_or_replay(&dev.stream, key, || {
                    graph.attention.clear_cached_phases();
                    graph.forward_batch(dev, plans, true)
                })?;
                r1.graph.clear_prepared_engrams();
                return Ok(());
            }
        }
        let r1 = &mut self.ranks[1];
        r1.graph.forward_batch(&r1.dev, plans, preuploaded_meta)
    }

    /// Fused multi-request forward pass across `plans` (single PP2 group).
    pub fn forward_batch_out(
        &mut self,
        plans: &[&TargetPlan<'_>],
        greedy_argmax: bool,
    ) -> Result<BatchHeadOut, String> {
        if !self.supports_fast_batch() || plans.is_empty() {
            return Err("Hy4 fused batch requires fast-decode peer access and non-empty plans".into());
        }
        self.validate_batch_plans(&[plans])?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        let total_rows: usize = plans.iter().map(|p| p.rows().len()).sum();
        let result = (|| {
            if let Some(ev) = self.ranks[0].inflight_event.take() {
                ev.synchronize().map_err(err)?;
            }
            self.run_rank0_batch(plans)?;
            self.prepare_rank1_engrams_for_batch(plans)?;
            let r1_meta = self.ranks[1].graph.attention.prepare_batch_meta(
                &self.ranks[1].dev,
                self.ranks[1].graph.span(),
                plans,
            )?;
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    total_rows,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
            }
            self.run_rank1_batch(plans, r1_meta)?;
            self.read_batch_head(plans, greedy_argmax)
        })();
        match result {
            Ok(out) => {
                if let Err(e) = self.ranks[0].dev.stream.synchronize().map_err(err) {
                    return self.drained(Err(e));
                }
                self.ranks[0].inflight_event = None;
                self.ranks[1].inflight_event = None;
                Ok(out)
            }
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Enqueue a fused decode batch on Rank 0 asynchronously (continuous cross-step A/B pipeline).
    pub fn forward_batch_rank0_async(&mut self, plans: &[&TargetPlan<'_>]) -> Result<(), String> {
        if !self.supports_fast_batch() || plans.is_empty() {
            return Err("Hy4 pipelined batch requires fast-decode peer access and non-empty group".into());
        }
        self.validate_batch_plans(&[plans])?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        let result = (|| {
            // Wait only for the prior Rank 0 forward event (recorded before peer_event_r1),
            // reclaiming Rank 0 pinned staging buffers as soon as GPU 0 finishes its prior
            // layers so CPU staging overlaps with GPU 1's P2P DMA and Rank 1 execution.
            if let Some(ev) = self.ranks[0].inflight_event.take() {
                ev.synchronize().map_err(err)?;
            }
            self.run_rank0_batch(plans)?;
            self.ranks[0].inflight_event =
                Some(self.ranks[0].dev.stream.record_event().map_err(err)?);
            Ok(())
        })();
        match result {
            Ok(()) => Ok(()),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Hand off the previously staged Rank 0 batch to GPU 1 and launch its Rank 1 layers
    /// asynchronously so the next batch's Rank 0 can run concurrently on GPU 0.
    pub fn forward_batch_handoff_and_rank1_async(
        &mut self,
        plans: &[&TargetPlan<'_>],
    ) -> Result<(), String> {
        if !self.supports_fast_batch() || plans.is_empty() {
            return Err("Hy4 pipelined batch handoff requires fast-decode peer access".into());
        }
        let total_rows: usize = plans.iter().map(|p| p.rows().len()).sum();
        let result = (|| {
            if let Some(ev) = self.ranks[1].inflight_event.take() {
                ev.synchronize().map_err(err)?;
            }
            // Prepare Rank 1 Engrams and upload Rank 1 BatchMlaMeta on idle GPU 1 while
            // GPU 0 finishes this batch's Rank 0 layers (zero host sync on GPU 0).
            self.prepare_rank1_engrams_for_batch(plans)?;
            let r1_meta = self.ranks[1].graph.attention.prepare_batch_meta(
                &self.ranks[1].dev,
                self.ranks[1].graph.span(),
                plans,
            )?;
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    total_rows,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
                left.dev
                    .stream
                    .join_stream(&right.dev.stream, &self.peer_event_r1)
                    .map_err(err)?;
            }
            self.run_rank1_batch(plans, r1_meta)?;
            self.ranks[1].inflight_event =
                Some(self.ranks[1].dev.stream.record_event().map_err(err)?);
            Ok(())
        })();
        match result {
            Ok(()) => Ok(()),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Read head outputs on GPU 1 (syncing GPU 1 only so concurrently running GPU 0 stays in flight).
    pub fn forward_batch_rank1_head(
        &mut self,
        row_counts: &[usize],
        greedy: bool,
    ) -> Result<BatchHeadOut, String> {
        let res = self.read_batch_head_by_lengths(row_counts, greedy);
        if res.is_ok() {
            self.ranks[1].inflight_event = None;
        }
        res.or_else(|e| self.drained(Err(e)))
    }

    /// Read ONLY the final prompt row (`off + r - 1`) for each slot with `want_head[i] == true`
    /// on GPU 1 (syncing GPU 1 only so concurrently running GPU 0 stays in flight).
    /// Used by batched short-prompt prefill to avoid running `lm_head` on non-terminal prompt rows.
    pub fn forward_batch_rank1_last_head(
        &mut self,
        row_counts: &[usize],
        want_head: &[bool],
        greedy: bool,
    ) -> Result<BatchHeadOut, String> {
        if row_counts.len() != want_head.len() {
            return self.drained(Err("mismatched batch row_counts and want_head lengths".into()));
        }
        let mut selected_rows = Vec::with_capacity(row_counts.len());
        let mut off = 0usize;
        for (&r, &want) in row_counts.iter().zip(want_head) {
            if r == 0 {
                return self.drained(Err("batch slot row count must be positive".into()));
            }
            if want {
                selected_rows.push(off + r - 1);
            }
            off += r;
        }
        let res = (|| {
            let r = &self.ranks[1];
            if selected_rows.is_empty() {
                r.dev.stream.synchronize().map_err(err)?;
                return Ok(BatchHeadOut::Logits(vec![Vec::new(); row_counts.len()]));
            }
            if greedy
                && let Some(ids) = self.head.read_selected_rows_argmax(
                    &r.dev,
                    &r.graph.scratch.hidden,
                    &selected_rows,
                )?
            {
                let mut out = Vec::with_capacity(row_counts.len());
                let mut k = 0usize;
                for &want in want_head {
                    if want {
                        out.push(vec![ids[k]]);
                        k += 1;
                    } else {
                        out.push(Vec::new());
                    }
                }
                return Ok(BatchHeadOut::Argmax(out));
            }
            let flat = self.head.read_selected_rows_logits::<true>(
                &r.dev,
                &r.graph.scratch.hidden,
                &selected_rows,
            )?;
            let mut out = Vec::with_capacity(row_counts.len());
            let mut k = 0usize;
            for &want in want_head {
                if want {
                    out.push(flat[k * VOCAB..(k + 1) * VOCAB].to_vec());
                    k += 1;
                } else {
                    out.push(Vec::new());
                }
            }
            Ok(BatchHeadOut::Logits(out))
        })();
        if res.is_ok() {
            self.ranks[1].inflight_event = None;
        }
        res.or_else(|e| self.drained(Err(e)))
    }

    /// Two-group A/B PP2 ping-pong fused batching: overlaps Group B's Rank 0 on GPU 0
    /// simultaneously with Group A's Rank 1 on GPU 1, and returns Group A's head output
    /// while Group B is already executing asynchronously on GPU 1 so the caller can commit
    /// Group A before finishing Group B via [`forward_batch_pair_finish`].
    pub fn forward_batch_pair_begin(
        &mut self,
        group_a: &[&TargetPlan<'_>],
        group_b: &[&TargetPlan<'_>],
        greedy_a: bool,
    ) -> Result<BatchHeadOut, String> {
        if !self.supports_fast_batch() || group_a.is_empty() || group_b.is_empty() {
            return Err("Hy4 fused batch pair requires fast-decode peer access and two non-empty groups".into());
        }
        self.validate_batch_plans(&[group_a, group_b])?;
        if self.pending.is_some() {
            return Err("Hy4 rank 1 has an unconsumed handoff".into());
        }
        let rows_a: usize = group_a.iter().map(|p| p.rows().len()).sum();
        let rows_b: usize = group_b.iter().map(|p| p.rows().len()).sum();
        let result = (|| {
            // 1. Group A on Rank 0.
            if let Some(ev) = self.ranks[0].inflight_event.take() {
                ev.synchronize().map_err(err)?;
            }
            self.run_rank0_batch(group_a)?;
            self.ranks[0].inflight_event =
                Some(self.ranks[0].dev.stream.record_event().map_err(err)?);
            // Overlap Group A's Rank 1 Engram host gather and BatchMlaMeta upload with Group A's Rank 0.
            self.prepare_rank1_engrams_for_batch(group_a)?;
            let r1_meta_a = self.ranks[1].graph.attention.prepare_batch_meta(
                &self.ranks[1].dev,
                self.ranks[1].graph.span(),
                group_a,
            )?;
            // 2. Deliver Group A streams GPU 0 -> GPU 1 via GPU-side events (no host sync on GPU 0).
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    rows_a,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
                left.dev
                    .stream
                    .join_stream(&right.dev.stream, &self.peer_event_r1)
                    .map_err(err)?;
            }
            // 3. Submit Group A on GPU 1 (async!) AND Group B on GPU 0 (concurrent!).
            self.run_rank1_batch(group_a, r1_meta_a)?;
            if let Some(ev) = self.ranks[0].inflight_event.take() {
                ev.synchronize().map_err(err)?;
            }
            self.run_rank0_batch(group_b)?;
            self.ranks[0].inflight_event =
                Some(self.ranks[0].dev.stream.record_event().map_err(err)?);
            // 4. Read Group A head on GPU 1 (drains Group A on GPU 1).
            let out_a = self.read_batch_head(group_a, greedy_a)?;
            // 5. Overlap Group B's Rank 1 Engram host gather + BatchMlaMeta upload while GPU 0 finishes Group B.
            self.prepare_rank1_engrams_for_batch(group_b)?;
            let r1_meta_b = self.ranks[1].graph.attention.prepare_batch_meta(
                &self.ranks[1].dev,
                self.ranks[1].graph.span(),
                group_b,
            )?;
            // Deliver Group B streams GPU 0 -> GPU 1 via peer_event (no extra host sync!).
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    rows_b,
                )?;
                right
                    .dev
                    .stream
                    .join_stream(&left.dev.stream, &self.peer_event)
                    .map_err(err)?;
                right
                    .dev
                    .stream
                    .copy_peer_range(
                        &left.graph.scratch.streams,
                        left.dev.ctx,
                        0,
                        &right.graph.scratch.streams,
                        0,
                        elements,
                    )
                    .map_err(err)?;
            }
            // 6. Launch Group B asynchronously on GPU 1 and return Group A immediately.
            self.run_rank1_batch(group_b, r1_meta_b)?;
            self.ranks[1].inflight_event =
                Some(self.ranks[1].dev.stream.record_event().map_err(err)?);
            Ok(out_a)
        })();
        match result {
            Ok(out_a) => Ok(out_a),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Reads Group B's head output after [`forward_batch_pair_begin`] launched Group B on GPU 1.
    pub fn forward_batch_pair_finish(
        &mut self,
        group_b_rows: &[usize],
        greedy_b: bool,
    ) -> Result<BatchHeadOut, String> {
        let result = self.read_batch_head_by_lengths(group_b_rows, greedy_b).and_then(|out_b| {
            // GPU 0 already completed Group B before GPU 1 ran Group B; synchronize Rank 0's
            // stream (0 wait) so `Input::upload` and Rank 0 Engram pinned buffers clear `in_flight`.
            self.ranks[0].dev.stream.synchronize().map_err(err)?;
            self.ranks[0].inflight_event = None;
            self.ranks[1].inflight_event = None;
            Ok(out_b)
        });
        match result {
            Ok(out_b) => Ok(out_b),
            Err(e) => self.drained(Err(e)),
        }
    }

    /// Two-group A/B PP2 ping-pong fused batching: overlaps Group B's Rank 0 on GPU 0
    /// simultaneously with Group A's Rank 1 on GPU 1.
    pub fn forward_batch_pair_out(
        &mut self,
        group_a: &[&TargetPlan<'_>],
        group_b: &[&TargetPlan<'_>],
        greedy_a: bool,
        greedy_b: bool,
    ) -> Result<[BatchHeadOut; 2], String> {
        let out_a = self.forward_batch_pair_begin(group_a, group_b, greedy_a)?;
        let counts_b: Vec<usize> = group_b.iter().map(|p| p.rows().len()).collect();
        let out_b = self.forward_batch_pair_finish(&counts_b, greedy_b)?;
        Ok([out_a, out_b])
    }

    #[cfg(test)]
    fn forward_observed<const CHECK_FINITE: bool, G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
        observe: impl FnMut(&RankDevice<'c>, usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<Vec<f32>, String> {
        self.forward_observed_impl::<CHECK_FINITE, false, _>(plan, which, enter, observe)
    }

    fn forward_observed_impl<const CHECK_FINITE: bool, const ALLOW_GRAPH: bool, G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        mut enter: impl FnMut(Ticket, usize) -> G,
        mut observe: impl FnMut(&RankDevice<'c>, usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<Vec<f32>, String> {
        if self.ranks[0].dev.fast_decode.is_some()
            && matches!(self.transfer, Transfer::Peer)
            && plan.is_verification()
            && which != HeadRows::None
        {
            self.validate(plan)?;
            if self.pending.is_some() {
                return Err("Hy4 rank 1 has an unconsumed handoff".into());
            }
            let n = plan.rows().len();
            let count = match which {
                HeadRows::None => 0,
                HeadRows::Last => 1,
                HeadRows::All => n,
            };
            let past = plan.past().len();
            let do_score =
                past + n > crate::hy4_cache::SELECTED_GROUPS * crate::hy4_cache::GROUP;
            let can_zero_recapture = ALLOW_GRAPH
                && !self.trace_enabled
                && !profile::is_active()
                && n <= fast_decode::ABSORB_MAX_ROWS
                && count <= self.head.tile
                && !self.ranks[0].dev.fidelity()
                && !self.ranks[1].dev.fidelity()
                && (!do_score || n <= 16)
                && rank_has_zero_recapture_kernels(&self.ranks[0], do_score)
                && rank_has_zero_recapture_kernels(&self.ranks[1], do_score);
            self.start_trace(&[plan.ticket()]);
            let result = (|| {
                {
                    let _scope = enter(plan.ticket(), 0);
                    let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
                    if can_zero_recapture {
                        let r0 = &mut self.ranks[0];
                        if r0.preplanned_rows.insert(n) {
                            r0.dev.preplan_decode_gemms(n)?;
                        }
                        self.input.stage_tokens(plan)?;
                        let grams: Vec<_> = plan.rows().iter().map(|row| row.ngram).collect();
                        r0.graph.prepare_engrams(&grams)?;
                        stage_rank_decode_meta(r0, plan, past)?;
                        let use_q1h32 = r0
                        .dev
                        .fast_decode
                        .as_ref()
                        .is_some_and(|f| f.has_w15_q1h32_split_meta());
                    let key0 = decode_graph_key(n, plan.slot_index(), past, 0, use_q1h32);
                        let input = &self.input;
                        let dev = &r0.dev;
                        let graph = &mut r0.graph;
                        let meta = &r0.decode_meta;
                        r0.decode_graphs.capture_or_replay(&dev.stream, key0, || {
                            graph.attention.clear_cached_phases();
                            input.upload_staged_streams(dev, &graph.scratch, n)?;
                            graph.forward_observed_meta(dev, plan, None, Some(meta), |_, _| Ok(()))
                        })?;
                    } else {
                        self.rank_layers(0, plan, &mut observe)?;
                    }
                }
                {
                    let [left, right] = &self.ranks;
                    let elements = handoff_elements(
                        &left.graph.scratch.streams,
                        &right.graph.scratch.streams,
                        n,
                    )?;
                    right
                        .dev
                        .stream
                        .join_stream(&left.dev.stream, &self.peer_event)
                        .map_err(err)?;
                    let _timing = coarse::device(&right.dev.stream, "handoff_peer", None);
                    right
                        .dev
                        .stream
                        .copy_peer_range(
                            &left.graph.scratch.streams,
                            left.dev.ctx,
                            0,
                            &right.graph.scratch.streams,
                            0,
                            elements,
                        )
                        .map_err(err)?;
                }
                self.prepare_rank1_engrams_for_plan(plan)?;
                {
                    let _scope = enter(plan.ticket(), 1);
                    let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                    if can_zero_recapture {
                        let r1 = &mut self.ranks[1];
                        if r1.preplanned_rows.insert(n) {
                            r1.dev.preplan_decode_gemms(n)?;
                        }
                        stage_rank_decode_meta(r1, plan, past)?;
                        let use_q1h32 = r1
                            .dev
                            .fast_decode
                            .as_ref()
                            .is_some_and(|f| f.has_w15_q1h32_split_meta());
                        let key1 = decode_graph_key(n, plan.slot_index(), past, 3, use_q1h32);
                        let dev = &r1.dev;
                        let graph = &mut r1.graph;
                        let meta = &r1.decode_meta;
                        r1.decode_graphs.capture_or_replay(&dev.stream, key1, || {
                            graph.attention.clear_cached_phases();
                            graph.forward_observed_meta(dev, plan, None, Some(meta), |_, _| Ok(()))
                        })?;
                    } else {
                        self.rank_layers(1, plan, &mut observe)?;
                    }
                }
                self.logits::<CHECK_FINITE>(plan, which)
            })();
            return match result {
                Ok(logits) => {
                    if can_zero_recapture {
                        if let Err(e) = self.ranks[0].dev.stream.synchronize().map_err(err) {
                            return self.drained(Err(e));
                        }
                    }
                    Ok(logits)
                }
                Err(e) => self.drained(Err(e)),
            };
        }
        self.rank0_scoped(plan, &mut enter, &mut observe)?;
        self.rank1::<CHECK_FINITE, _>(plan, which, enter, observe)
    }

    /// Run independent causal blocks A/B. While B's rank 0 computes, A's rank 1
    /// owns its delivered activation and all its cache writes target a separate slot.
    pub fn forward_pair(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        which: HeadRows,
    ) -> Result<[Vec<f32>; 2], String> {
        self.forward_pair_scoped(a, b, which, |_, _| ())
    }

    /// Label each lane's submissions independently, including A's head after B's first rank.
    pub fn forward_pair_scoped<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<[Vec<f32>; 2], String> {
        self.forward_pair_observed::<true, _>(a, b, which, enter, |_, _, _, _| Ok(()))
    }

    fn forward_pair_observed<const CHECK_FINITE: bool, G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
        observe: impl FnMut(
            &TargetPlan<'_>,
            &RankDevice<'c>,
            usize,
            &DeviceBuffer<'c, u16>,
        ) -> Result<(), String>,
    ) -> Result<[Vec<f32>; 2], String> {
        self.forward_pair_lanes::<CHECK_FINITE, _>(a, b, [which; 2], enter, observe)
            .map(|forward| forward.logits)
    }

    pub(crate) fn forward_prefill_pair_scoped<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<PairedForward, String> {
        self.forward_pair_lanes::<true, _>(a, b, heads, enter, |_, _, _, _| Ok(()))
    }

    pub(crate) fn forward_verify_pair_scoped<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<([Vec<f32>; 2], [[usize; 2]; 2]), String> {
        self.forward_pair_lanes::<true, _>(a, b, [head; 2], enter, |_, _, _, _| Ok(()))
            .map(|forward| (forward.logits, forward.pack32_expert_dispatches))
    }

    fn forward_pair_lanes<const CHECK_FINITE: bool, G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        mut enter: impl FnMut(Ticket, usize) -> G,
        mut observe: impl FnMut(
            &TargetPlan<'_>,
            &RankDevice<'c>,
            usize,
            &DeviceBuffer<'c, u16>,
        ) -> Result<(), String>,
    ) -> Result<PairedForward, String> {
        self.validate(a)?;
        self.validate(b)?;
        if self.pending.is_some()
            || !std::ptr::eq(a.layout(), b.layout())
            || a.slot_index() == b.slot_index()
        {
            return Err("Hy4 pipeline requires two distinct slots and a free handoff".into());
        }
        self.start_trace(&[a.ticket(), b.ticket()]);
        let result = (|| {
            {
                let _scope = enter(a.ticket(), 0);
                self.rank_layers(0, a, |d, i, v| observe(a, d, i, v))?;
            }
            let handoff_a = self.transfer(a)?;
            {
                let _scope = enter(a.ticket(), 1);
                self.rank_layers(1, a, |d, i, v| observe(a, d, i, v))?;
            }
            // Each rank resets this counter when it starts the next ticket.
            let counts_a = self.last_ordered_expert_dispatches();
            let pack32_a = self.last_pack32_expert_dispatches();
            let scores_a = self.last_score_dispatches();
            let reuse_a = self.last_reuse_dispatches();
            {
                let _scope = enter(b.ticket(), 0);
                self.rank_layers(0, b, |d, i, v| observe(b, d, i, v))?;
            }
            let out_a = if heads[0] == HeadRows::None {
                Vec::new()
            } else {
                let _scope = enter(a.ticket(), 1);
                self.logits::<CHECK_FINITE>(a, heads[0])?
            };
            let handoff_b = self.transfer(b)?;
            let _scope = enter(b.ticket(), 1);
            self.rank_layers(1, b, |d, i, v| observe(b, d, i, v))?;
            let out_b = self.logits::<CHECK_FINITE>(b, heads[1])?;
            Ok(PairedForward {
                logits: [out_a, out_b],
                ordered_expert_dispatches: [counts_a, self.last_ordered_expert_dispatches()],
                pack32_expert_dispatches: [pack32_a, self.last_pack32_expert_dispatches()],
                score_dispatches: [scores_a, self.last_score_dispatches()],
                reuse_dispatches: [reuse_a, self.last_reuse_dispatches()],
                handoffs: [handoff_a, handoff_b],
            })
        })();
        self.drained(result)
    }

    /// Produce native FP32 logits directly from the normalized hidden row retained on an exact prefix hit.
    pub fn head_from_committed(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String> {
        self.cached_head::<true>(past)
    }

    fn cached_head<const CHECK_FINITE: bool>(
        &mut self,
        past: &Committed<'_>,
    ) -> Result<Vec<f32>, String> {
        self.usable()?;
        let r = &self.ranks[1];
        if past.layout() != &r.dev.layout {
            return Err("incompatible Hy4 prefix cache layout".into());
        }
        let span = past.hidden().ok_or("a committed target row is required")?;
        let range = r.dev.cache_range(span)?;
        if range.len() != HIDDEN * 2 {
            return Err("invalid cached Hy4 hidden row".into());
        }
        let result = self.head.read_input::<CHECK_FINITE>(
            &r.dev,
            HeadInput::Cache(&r.dev.cache, range.start),
            1,
            1,
        );
        self.drained(result)
    }
    /// Group consecutive physical cache copies by their rank on the submitting thread.
    pub fn copy_scoped<G>(
        &mut self,
        ops: &[CopyOp],
        mut enter: impl FnMut(usize) -> G,
    ) -> Result<(), String> {
        self.usable()?;
        let result = (|| {
            for group in ops.chunk_by(|a, b| a.src.rank == b.src.rank) {
                let rank = group[0].src.rank;
                let r = self.ranks.get_mut(rank).ok_or("invalid Hy4 cache rank")?;
                let _scope = enter(rank);
                submit_rank_cache_copies(r, group)?;
            }
            Ok(())
        })();
        if result.is_ok() && self.ranks[0].dev.fast_decode.is_some() {
            return Ok(());
        }
        self.drained(result)
    }
}

fn decode_graph_key(
    n: usize,
    slot: usize,
    past: usize,
    head_mode: u8,
    use_q1h32: bool,
) -> cuda_graph::DecodeGraphKey {
    let total_pos = past + n;
    let do_score = total_pos > crate::hy4_cache::SELECTED_GROUPS * crate::hy4_cache::GROUP;
    let (swa_sp, swa_n) =
        fast_decode::FastDecode::absorbed_mla_splits_for(n, 64, false, past, use_q1h32);
    let (dsa_sp, dsa_n) =
        fast_decode::FastDecode::absorbed_mla_splits_for(n, 32, true, past, use_q1h32);
    let groups_bucket_log2 = if do_score {
        let bucket = fast_decode::index_groups_bucket(total_pos / crate::hy4_cache::GROUP);
        (bucket.trailing_zeros() - 9) as usize
    } else {
        0
    };
    // 6 bits each for swa_n and dsa_n (0..=63) so Wave N15-A splits=16 never overflows.
    let key_bits = (groups_bucket_log2 << 16)
        | ((past % 4) << 14)
        | (usize::from(swa_sp) << 13)
        | (swa_n << 7)
        | (usize::from(dsa_sp) << 6)
        | dsa_n;
    cuda_graph::DecodeGraphKey {
        rows: n,
        slot,
        long_ctx: do_score,
        kv_splits: key_bits,
        head_mode,
    }
}

fn rank_has_zero_recapture_kernels(r: &Rank<'_>, do_score: bool) -> bool {
    r.dev.fast_decode.as_ref().is_some_and(|f| {
        f.has_absorbed_short_meta()
            && f.has_absorbed_paged_split_meta()
            && f.has_index_pool_indirect()
            && f.has_text_frequencies_meta()
            && f.has_index_select_meta()
            && (!do_score || f.has_index_scores_paged_meta())
    })
}

fn stage_rank_decode_meta<'c>(
    r: &mut Rank<'c>,
    plan: &TargetPlan<'_>,
    past: usize,
) -> Result<(), String> {
    r.graph.attention.sync_page_ids(&r.dev, plan)?;
    let pos = i32::try_from(plan.rows()[0].position.absolute)
        .map_err(|_| "HY4 absolute RoPE position exceeds i32")?;
    let pool_start = i32::try_from(plan.pool_start().absolute)
        .map_err(|_| "HY4 pool_start exceeds i32")?;
    let mut pool_ptrs = [0u64; cuda_graph::MAX_POOL_LAYERS];
    let mut dsa_idx = 0usize;
    for i in r.graph.span() {
        if plan.layout().indexed_pages(i).is_some() {
            if dsa_idx >= cuda_graph::MAX_POOL_LAYERS {
                return Err("rank DSA layer count exceeds DeviceStepMeta capacity".into());
            }
            if let Some(span) = plan.pool_input(i) {
                pool_ptrs[dsa_idx] = r.dev.cache_addr(span)?;
            }
            dsa_idx += 1;
        }
    }
    r.decode_meta
        .stage_decode_step(past as i32, pos, pool_start, &pool_ptrs[..dsa_idx])?;
    r.decode_meta.upload_decode_step_async(&r.dev.stream)
}

fn ranges_overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Maximum per-op copy size (bytes) fused into `hy4_cache_commit_bf16_fast` (1 CTA/op).
/// Larger copies (e.g. 8.85 MiB `BankSwa` prefix-cache restores or large prefill commits)
/// run on the full GPU copy engine via `cuMemcpyDtoDAsync` instead of bottlenecking on 1 SM.
const MAX_FUSED_CACHE_COPY_BYTES: usize = 65_536;

fn submit_rank_cache_copies(rank: &mut Rank<'_>, group: &[CopyOp]) -> Result<(), String> {
    let can_fuse = group.len() >= 2
        && !rank.dev.fidelity()
        && rank
            .dev
            .fast_decode
            .as_ref()
            .is_some_and(|f| f.has_cache_commit_fast());
    if can_fuse {
        let mut ranges = Vec::with_capacity(group.len());
        let mut all_valid_and_disjoint = true;
        for op in group {
            let src = rank.dev.cache_range(op.src)?;
            let dst = rank.dev.cache_range(op.dst)?;
            if src.len() != dst.len() {
                return Err("cache copy extents differ".into());
            }
            if src.len() > i32::MAX as usize || ranges_overlap(&src, &dst) {
                all_valid_and_disjoint = false;
                break;
            }
            for (prev_src, prev_dst) in &ranges {
                if ranges_overlap(&dst, prev_src)
                    || ranges_overlap(&dst, prev_dst)
                    || ranges_overlap(&src, prev_dst)
                {
                    all_valid_and_disjoint = false;
                    break;
                }
            }
            if !all_valid_and_disjoint {
                break;
            }
            ranges.push((src, dst));
        }
        if all_valid_and_disjoint {
            let mut small = Vec::with_capacity(ranges.len());
            for (src, dst) in ranges {
                if src.len() > MAX_FUSED_CACHE_COPY_BYTES {
                    rank.dev
                        .stream
                        .copy_device_bytes(
                            &rank.dev.cache,
                            src.start,
                            &rank.dev.cache,
                            dst.start,
                            src.len(),
                        )
                        .map_err(err)?;
                } else {
                    small.push((src, dst));
                }
            }
            if small.len() < 2 {
                for (src, dst) in small {
                    rank.dev
                        .stream
                        .copy_device_bytes(
                            &rank.dev.cache,
                            src.start,
                            &rank.dev.cache,
                            dst.start,
                            src.len(),
                        )
                        .map_err(err)?;
                }
                return Ok(());
            }
            let base = rank.dev.cache.raw_address();
            let fast = rank.dev.fast_decode.as_ref().unwrap();
            for chunk in small.chunks(cuda_graph::MAX_COMMIT_OPS) {
                let mut src_ptrs = [0u64; cuda_graph::MAX_COMMIT_OPS];
                let mut dst_ptrs = [0u64; cuda_graph::MAX_COMMIT_OPS];
                let mut byte_lens = [0i32; cuda_graph::MAX_COMMIT_OPS];
                for (i, (src, dst)) in chunk.iter().enumerate() {
                    src_ptrs[i] = base + src.start as u64;
                    dst_ptrs[i] = base + dst.start as u64;
                    byte_lens[i] = src.len() as i32;
                }
                let n = chunk.len();
                let slot = rank.commit_ring;
                rank.commit_ring = (slot + 1) % rank.commit_meta.len();
                if let Some(ev) = rank.commit_events[slot].take() {
                    ev.synchronize().map_err(err)?;
                }
                let meta = &mut rank.commit_meta[slot];
                meta.stage(0, &src_ptrs[..n], &dst_ptrs[..n], &byte_lens[..n])?;
                meta.upload_async(&rank.dev.stream)?;
                rank.commit_events[slot] = Some(rank.dev.stream.record_event().map_err(err)?);
                fast.cache_commit_bf16(
                    &rank.dev.stream,
                    meta.src_ptrs_arg()?,
                    meta.dst_ptrs_arg()?,
                    meta.byte_lens_arg()?,
                    n,
                )?;
            }
            return Ok(());
        }
    }
    for op in group {
        submit_cache_copy(&rank.dev, op)?;
    }
    Ok(())
}

fn submit_cache_copy(dev: &RankDevice<'_>, op: &CopyOp) -> Result<(), String> {
    let src = dev.cache_range(op.src)?;
    let dst = dev.cache_range(op.dst)?;
    if src.len() != dst.len() {
        return Err("cache copy extents differ".into());
    }
    dev.stream
        .copy_device_bytes(&dev.cache, src.start, &dev.cache, dst.start, src.len())
        .map_err(err)
}

impl CacheIo for ResidentTarget<'_> {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        self.usable()?;
        let result = (|| {
            for group in ops.chunk_by(|a, b| a.src.rank == b.src.rank) {
                let rank = group[0].src.rank;
                let r = self.ranks.get_mut(rank).ok_or("invalid Hy4 cache rank")?;
                submit_rank_cache_copies(r, group)?;
            }
            Ok(())
        })();
        if result.is_ok() && self.ranks[0].dev.fast_decode.is_some() {
            return Ok(());
        }
        self.drained(result)
    }
}

#[cfg(test)]
mod decode_graph_key_tests {
    use super::decode_graph_key;
    use std::collections::HashSet;

    #[test]
    fn decode_graph_key_distinguishes_short_and_long_contexts_and_group_buckets() {
        for use_q1h32 in [false, true] {
            // Short context (past + n <= 2048) vs long context (past + n > 2048).
            let short_end = decode_graph_key(1, 0, 2047, 0, use_q1h32);
            let long_start = decode_graph_key(1, 0, 2048, 0, use_q1h32);
            assert!(!short_end.long_ctx);
            assert!(long_start.long_ctx);
            assert_ne!(short_end, long_start);

            // No collision between past=1024 (short_ctx) and past=2048 (long_ctx, bucket 512).
            let at_1024 = decode_graph_key(1, 0, 1024, 0, use_q1h32);
            assert!(!at_1024.long_ctx);
            assert_ne!(at_1024, long_start);

            // Within a single long-context bucket and same past % 4, keys match (zero recapture!).
            let k_14k_a = decode_graph_key(6, 0, 14_000, 2, use_q1h32);
            let k_14k_b = decode_graph_key(6, 0, 14_004, 2, use_q1h32);
            assert!(k_14k_a.long_ctx);
            assert_eq!(k_14k_a, k_14k_b);

            // Different past % 4 within the same bucket produce distinct keys.
            let mod_keys: HashSet<_> = (0..4)
                .map(|r| decode_graph_key(6, 0, 14_000 + r, 2, use_q1h32))
                .collect();
            assert_eq!(mod_keys.len(), 4);

            // Every power-of-2 group bucket from 512 to 262144 produces a distinct key.
            let bucket_pasts = [
                2048usize,  // 512 groups
                2052,       // 513 -> 1024 groups
                4100,       // 1025 -> 2048 groups
                8200,       // 2050 -> 4096 groups
                16_400,     // 4100 -> 8192 groups
                32_800,     // 8200 -> 16384 groups
                65_600,     // 16400 -> 32768 groups
                131_200,    // 32800 -> 65536 groups
                262_400,    // 65600 -> 131072 groups
                524_400,    // 131100 -> 262144 groups
            ];
            let bucket_keys: HashSet<_> = bucket_pasts
                .into_iter()
                .map(|p| decode_graph_key(1, 0, p, 1, use_q1h32))
                .collect();
            assert_eq!(bucket_keys.len(), bucket_pasts.len());

            // Distinct head modes (Rank0=0, ArgmaxLast=1, ArgmaxAll=2, SampledRank1=3) never collide.
            let head_keys: HashSet<_> = [0u8, 1, 2, 3]
                .into_iter()
                .map(|hm| decode_graph_key(6, 0, 50_000, hm, use_q1h32))
                .collect();
            assert_eq!(head_keys.len(), 4);
        }
        // Wave N15-A q1h32 splits=16 produces a distinct key from legacy splits=8 without overflow.
        assert_ne!(
            decode_graph_key(1, 0, 1024, 1, false),
            decode_graph_key(1, 0, 1024, 1, true)
        );
    }

    #[test]
    fn hy4_cublaslt_autotune_shape_catalog_is_complete_and_deduplicated() {
        use super::device::{HY4_CUBLASLT_AUTOTUNE_M, HY4_CUBLASLT_AUTOTUNE_NK};

        assert_eq!(HY4_CUBLASLT_AUTOTUNE_M, [6, 8, 1024, 2048]);
        assert_eq!(HY4_CUBLASLT_AUTOTUNE_NK.len(), 12);
        let unique_nk: HashSet<_> = HY4_CUBLASLT_AUTOTUNE_NK.into_iter().collect();
        assert_eq!(unique_nk.len(), HY4_CUBLASLT_AUTOTUNE_NK.len());
        for &(n, k) in &HY4_CUBLASLT_AUTOTUNE_NK {
            assert!(n > 0 && k > 0);
        }
    }
}
