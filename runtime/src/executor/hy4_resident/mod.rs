//! Checkpoint-native PP2 Hy4 target. Each launch advances one store-issued
//! causal block. The caller commits accepted inputs only after the launch drains.
mod attention;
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

const HEAD_TILE: usize = 6;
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
                ReferencePackage::validate_package(mapped.bytes(), &source.manifest_sha256)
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
        Ok(Self { dev, graph })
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
    fn embed(
        &mut self,
        dev: &RankDevice<'c>,
        state: &LayerScratch<'c>,
        plan: &TargetPlan<'_>,
    ) -> Result<(), String> {
        let table = self.tensors.bytes_at(self.table);
        let rows = plan.rows();
        let dst = self.upload.as_mut_bytes().map_err(err)?;
        for (row, out) in rows.iter().zip(dst.chunks_exact_mut(HIDDEN * 2)) {
            let off = row.token as usize * HIDDEN * 2;
            out.copy_from_slice(&table[off..off + HIDDEN * 2]);
        }
        dev.stream
            .copy_from_host_prefix_async(&self.upload, &state.hidden, rows.len() * HIDDEN)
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
                    rows.len(),
                )
                .map_err(err)?;
        }
        Ok(())
    }

    fn embed_batch(
        &mut self,
        dev: &RankDevice<'c>,
        state: &LayerScratch<'c>,
        plans: &[&TargetPlan<'_>],
    ) -> Result<(), String> {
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
        dev.stream
            .copy_from_host_prefix_async(&self.upload, &state.hidden, total_rows * HIDDEN)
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
                    total_rows,
                )
                .map_err(err)?;
        }
        Ok(())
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

    fn read<const CHECK_FINITE: bool, T: crate::cuda::Element>(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, T>,
        offset: usize,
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
            dev.stream
                .copy_device_bytes(
                    source,
                    offset + first * HIDDEN * 2,
                    &self.input,
                    0,
                    m * HIDDEN * 2,
                )
                .map_err(err)?;
            if let Some(ordered) = &dev.ordered {
                let wide = self.wide.as_ref().ok_or("missing ordered head input")?;
                ordered.widen(&dev.stream, &self.input, wide, m * HIDDEN)?;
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
                    &self.input,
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
                        &self.input,
                        &self.weight,
                        &self.logits,
                        m as u32,
                        VOCAB as u32,
                        HIDDEN as u32,
                    )
                    .map_err(err)?;
            }
            drop(head);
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
        }
        Ok(logits)
    }

    fn read_argmax<T: crate::cuda::Element>(
        &self,
        dev: &RankDevice<'c>,
        source: &DeviceBuffer<'c, T>,
        offset: usize,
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
            dev.stream
                .copy_device_bytes(
                    source,
                    offset + first * HIDDEN * 2,
                    &self.input,
                    0,
                    m * HIDDEN * 2,
                )
                .map_err(err)?;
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
        if !faults.is_empty() {
            self.retired = Some(faults.join(", "));
        }
        self.usable()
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
        self.head.read::<CHECK_FINITE, _>(
            &r.dev,
            &r.graph.scratch.hidden,
            first * HIDDEN * 2,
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
        self.forward_observed::<true, _>(plan, which, enter, |_, _, _| Ok(()))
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
            {
                let _scope = enter(plan.ticket(), 1);
                let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                self.rank_layers(1, plan, |_, _, _| Ok(()))?;
            }
            let r = &self.ranks[1];
            let n = plan.rows().len();
            let (first, count) = match which {
                HeadRows::None => return Ok(Some(Vec::new())),
                HeadRows::Last => (n - 1, 1),
                HeadRows::All => (0, n),
            };
            self.head
                .read_argmax(&r.dev, &r.graph.scratch.hidden, first * HIDDEN * 2, count)
        })();
        match result {
            Ok(ids) => Ok(ids),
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

    fn read_batch_head(
        &self,
        plans: &[&TargetPlan<'_>],
        greedy_argmax: bool,
    ) -> Result<BatchHeadOut, String> {
        let r = &self.ranks[1];
        let total_rows: usize = plans.iter().map(|p| p.rows().len()).sum();
        if greedy_argmax
            && let Some(ids) =
                self.head
                    .read_argmax(&r.dev, &r.graph.scratch.hidden, 0, total_rows)?
        {
            let mut out = Vec::with_capacity(plans.len());
            let mut off = 0usize;
            for plan in plans {
                let n = plan.rows().len();
                out.push(ids[off..off + n].to_vec());
                off += n;
            }
            return Ok(BatchHeadOut::Argmax(out));
        }
        let flat = self
            .head
            .read::<true, _>(&r.dev, &r.graph.scratch.hidden, 0, total_rows, total_rows)?;
        let mut out = Vec::with_capacity(plans.len());
        let mut off = 0usize;
        for plan in plans {
            let n = plan.rows().len() * VOCAB;
            out.push(flat[off..off + n].to_vec());
            off += n;
        }
        Ok(BatchHeadOut::Logits(out))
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
            {
                let r0 = &mut self.ranks[0];
                self.input.embed_batch(&r0.dev, &r0.graph.scratch, plans)?;
                r0.graph.forward_batch(&r0.dev, plans)?;
            }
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
            {
                let r1 = &mut self.ranks[1];
                r1.graph.forward_batch(&r1.dev, plans)?;
            }
            self.read_batch_head(plans, greedy_argmax)
        })();
        match result {
            Ok(out) => Ok(out),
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
            {
                let r0 = &mut self.ranks[0];
                self.input.embed_batch(&r0.dev, &r0.graph.scratch, group_a)?;
                r0.graph.forward_batch(&r0.dev, group_a)?;
            }
            // 2. Deliver Group A streams GPU 0 -> GPU 1, then sync GPU 0 only so Rank 0's
            //    pinned staging buffers can be reused immediately for Group B while GPU 1
            //    executes Group A's Rank 1 in parallel.
            {
                let [left, right] = &self.ranks;
                let elements = handoff_elements(
                    &left.graph.scratch.streams,
                    &right.graph.scratch.streams,
                    rows_a,
                )?;
                left.dev.stream.synchronize().map_err(err)?;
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
                // Drain the ~30 us P2P copy before Group B overwrites Rank 0's streams buffer.
                right.dev.stream.synchronize().map_err(err)?;
            }
            // 3. Submit Group A on GPU 1 (async!) AND Group B on GPU 0 (concurrent!).
            {
                let r1 = &mut self.ranks[1];
                r1.graph.forward_batch(&r1.dev, group_a)?;
            }
            {
                let r0 = &mut self.ranks[0];
                self.input.embed_batch(&r0.dev, &r0.graph.scratch, group_b)?;
                r0.graph.forward_batch(&r0.dev, group_b)?;
            }
            // 4. Read Group A head on GPU 1 (drains Group A on GPU 1).
            let out_a = self.read_batch_head(group_a, greedy_a)?;
            // 5. Deliver Group B streams GPU 0 -> GPU 1 via peer_event (no extra host sync!).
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
            // 6. Execute Group B on GPU 1 and read head.
            {
                let r1 = &mut self.ranks[1];
                r1.graph.forward_batch(&r1.dev, group_b)?;
            }
            let out_b = self.read_batch_head(group_b, greedy_b)?;
            Ok([out_a, out_b])
        })();
        match result {
            Ok(out) => Ok(out),
            Err(e) => self.drained(Err(e)),
        }
    }

    fn forward_observed<const CHECK_FINITE: bool, G>(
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
            self.start_trace(&[plan.ticket()]);
            let result = (|| {
                {
                    let _scope = enter(plan.ticket(), 0);
                    let _timing = coarse::device(&self.ranks[0].dev.stream, "target_rank0", None);
                    self.rank_layers(0, plan, &mut observe)?;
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
                {
                    let _scope = enter(plan.ticket(), 1);
                    let _timing = coarse::device(&self.ranks[1].dev.stream, "target_rank1", None);
                    self.rank_layers(1, plan, &mut observe)?;
                }
                self.logits::<CHECK_FINITE>(plan, which)
            })();
            return match result {
                Ok(logits) => Ok(logits),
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
        let result = self
            .head
            .read::<CHECK_FINITE, _>(&r.dev, &r.dev.cache, range.start, 1, 1);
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
                let r = self.ranks.get(rank).ok_or("invalid Hy4 cache rank")?;
                let _scope = enter(rank);
                for op in group {
                    submit_cache_copy(&r.dev, op)?;
                }
            }
            Ok(())
        })();
        if result.is_ok() && self.ranks[0].dev.fast_decode.is_some() {
            return Ok(());
        }
        self.drained(result)
    }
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
        let result = ops.iter().try_for_each(|op| {
            let r = self
                .ranks
                .get(op.src.rank)
                .ok_or("invalid Hy4 cache rank")?;
            submit_cache_copy(&r.dev, op)
        });
        if result.is_ok() && self.ranks[0].dev.fast_decode.is_some() {
            return Ok(());
        }
        self.drained(result)
    }
}
