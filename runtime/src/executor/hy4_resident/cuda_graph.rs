//! Target decode CUDA Graph cache and single-H2D device step metadata.
//!
//! Enables capturing a full Rank 0 or Rank 1 decode/verification step once per
//! `(rows, slot, long_ctx, kv_splits, head_mode)` topology and replaying it with
//! zero recaptures across all `past = 0..262144` by updating `d_past` and the
//! batched cache-commit descriptor arrays via a single async H2D copy.

#![allow(dead_code)]

use super::device::err;
use crate::cuda::{
    CaptureMode, CaptureStatus, Context, DeviceBuffer, GraphExec, GraphUpdateResult, KernelArg,
    PinnedBuffer, Stream,
};

/// Maximum number of batched BF16 cache-commit copies per step descriptor.
pub(super) const MAX_COMMIT_OPS: usize = 128;

/// Maximum number of per-rank DSA layers carrying indirect IndexPool key pointers
/// (Hy4 has at most 11 DSA layers per rank).
pub(super) const MAX_POOL_LAYERS: usize = 16;

/// Default bounded LRU capacity for [`RankDecodeGraphCache`] and [`RankBatchGraphCache`].
pub(super) const DEFAULT_GRAPH_CACHE_CAPACITY: usize = 32;

/// Maximum concurrent request slots encoded in one [`BatchGraphKey`].
pub(super) const MAX_BATCH_GRAPH_SLOTS: usize = 16;

// Contiguous little-endian layout inside `DeviceStepMeta`'s single pinned + device buffer:
//   [0..1024)    : src_ptrs:       [u64; 128] (8-byte aligned)
//   [1024..2048) : dst_ptrs:       [u64; 128] (8-byte aligned)
//   [2048..2560) : byte_lens:      [i32; 128] (4-byte aligned)
//   [2560..2564) : d_past:         i32        (4-byte aligned)  <-- DECODE_STEP_OFFSET
//   [2564..2568) : num_ops:        i32        (4-byte aligned)
//   [2568..2572) : d_pos:          i32        (4-byte aligned)
//   [2572..2576) : d_pool_start:   i32        (4-byte aligned)
//   [2576..2704) : pool_keys_ptrs: [u64; 16]  (16-byte aligned)
// Total: 2,704 bytes (<= 3 KiB, 16-byte aligned). Decode-step tail: 144 bytes.
const SRC_PTRS_OFFSET: usize = 0;
const SRC_PTRS_BYTES: usize = MAX_COMMIT_OPS * size_of::<u64>();
const DST_PTRS_OFFSET: usize = SRC_PTRS_OFFSET + SRC_PTRS_BYTES;
const DST_PTRS_BYTES: usize = MAX_COMMIT_OPS * size_of::<u64>();
const BYTE_LENS_OFFSET: usize = DST_PTRS_OFFSET + DST_PTRS_BYTES;
const BYTE_LENS_BYTES: usize = MAX_COMMIT_OPS * size_of::<i32>();
const PAST_OFFSET: usize = BYTE_LENS_OFFSET + BYTE_LENS_BYTES;
const NUM_OPS_OFFSET: usize = PAST_OFFSET + size_of::<i32>();
const POS_OFFSET: usize = NUM_OPS_OFFSET + size_of::<i32>();
const POOL_START_OFFSET: usize = POS_OFFSET + size_of::<i32>();
const POOL_KEYS_PTRS_OFFSET: usize = POOL_START_OFFSET + size_of::<i32>();
const POOL_KEYS_PTRS_BYTES: usize = MAX_POOL_LAYERS * size_of::<u64>();
const META_BYTES: usize = (POOL_KEYS_PTRS_OFFSET + POOL_KEYS_PTRS_BYTES).next_multiple_of(16);
const DECODE_STEP_OFFSET: usize = PAST_OFFSET;
const DECODE_STEP_BYTES: usize = META_BYTES - DECODE_STEP_OFFSET;

const _: () = assert!(META_BYTES <= 3072);
const _: () = assert!(POOL_KEYS_PTRS_OFFSET.is_multiple_of(8));
const _: () = assert!(DECODE_STEP_BYTES == 144);

/// Topology key identifying one captured Rank 0 or Rank 1 decode CUDA Graph.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct DecodeGraphKey {
    pub(super) rows: usize,
    pub(super) slot: usize,
    pub(super) long_ctx: bool,
    pub(super) kv_splits: usize,
    pub(super) head_mode: u8,
}

/// Topology key identifying one captured Rank 0 or Rank 1 fused multi-request batch CUDA Graph.
///
/// Every device pointer and scalar argument inside short-context `forward_batch` is invariant for
/// a given `(slots, rows, past_mod4)` tuple once `BatchMlaMeta` (containing step-varying `past`,
/// `pos`, `pool_start`, and cache pointers) is uploaded before `cuGraphLaunch`:
/// - `slots[i]` fixes `EngramRows`/`EngramMask` (via `slots[0]`), `StageKv`, `StageKeys`,
///   `StagePooled`, `StageSelection`, `StageHidden`, `BankSwa`, and `PageIds` base addresses;
/// - `rows[i]` fixes `total_rows`, `max_rows_per_slot`, row offsets, GEMM shapes, and pooling counts;
/// - `past_mod4[i]` fixes `write_keys(layer)` (`StageKeys[slot, l.kind, past % 4]`) and which slots
///   complete a 4-token DSA index group (`complete = (rows[i] + past_mod4[i]) / 4`).
/// Across steady-state `c16` decode (`rows = [1; 8]`), all 8 slots advance `past` by +1 per step,
/// producing at most 4 distinct keys per A/B group (8 total per rank) with zero recaptures after warmup.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct BatchGraphKey {
    pub(super) count: u8,
    pub(super) slots: [u16; MAX_BATCH_GRAPH_SLOTS],
    pub(super) rows: [u8; MAX_BATCH_GRAPH_SLOTS],
    pub(super) past_mod4: [u8; MAX_BATCH_GRAPH_SLOTS],
}

impl BatchGraphKey {
    pub(super) fn from_plans(plans: &[&crate::hy4_cache::TargetPlan<'_>]) -> Option<Self> {
        if plans.len() < 2 || plans.len() > MAX_BATCH_GRAPH_SLOTS {
            return None;
        }
        let mut slots = [0u16; MAX_BATCH_GRAPH_SLOTS];
        let mut rows = [0u8; MAX_BATCH_GRAPH_SLOTS];
        let mut past_mod4 = [0u8; MAX_BATCH_GRAPH_SLOTS];
        for (i, plan) in plans.iter().enumerate() {
            slots[i] = u16::try_from(plan.slot_index()).ok()?;
            rows[i] = u8::try_from(plan.rows().len()).ok().filter(|&r| r > 0)?;
            past_mod4[i] = (plan.past().len() % crate::hy4_cache::GROUP) as u8;
        }
        Some(Self {
            count: plans.len() as u8,
            slots,
            rows,
            past_mod4,
        })
    }

    pub(super) fn total_rows(&self) -> usize {
        self.rows[..self.count as usize]
            .iter()
            .map(|&r| r as usize)
            .sum()
    }

    pub(super) fn pool_mask(&self) -> u16 {
        let mut mask = 0u16;
        for i in 0..self.count as usize {
            if (self.rows[i] as usize + self.past_mod4[i] as usize) >= crate::hy4_cache::GROUP {
                mask |= 1u16 << i;
            }
        }
        mask
    }
}

/// Pre-allocated single-block pinned + device step metadata (`d_past`, `d_pos`,
/// `d_pool_start`, per-DSA-layer `pool_keys_ptrs`, and batched cache-commit copy descriptors).
///
/// Packing all fields into one contiguous 2,704-byte allocation lets the
/// orchestrator update all decode-step metadata via ONE 144-byte async H2D copy
/// (or full commit descriptors + metadata in ONE 2,704-byte async H2D copy)
/// before replaying a captured CUDA Graph with zero recaptures.
pub(super) struct DeviceStepMeta<'ctx> {
    host: PinnedBuffer<'ctx, u8>,
    device: DeviceBuffer<'ctx, u8>,
    staged_past: i32,
    staged_num_ops: i32,
    staged_pos: i32,
    staged_pool_start: i32,
    staged_pool_keys_ptrs: [u64; MAX_POOL_LAYERS],
}

impl<'ctx> DeviceStepMeta<'ctx> {
    pub(super) fn device_bytes() -> usize {
        META_BYTES
    }

    pub(super) fn decode_step_bytes() -> usize {
        DECODE_STEP_BYTES
    }

    pub(super) fn new(ctx: &'ctx Context) -> Result<Self, String> {
        let mut host = ctx.allocate_pinned::<u8>(META_BYTES).map_err(err)?;
        host.as_mut_slice().map_err(err)?.fill(0);
        Ok(Self {
            host,
            device: ctx.allocate::<u8>(META_BYTES).map_err(err)?,
            staged_past: 0,
            staged_num_ops: 0,
            staged_pos: 0,
            staged_pool_start: 0,
            staged_pool_keys_ptrs: [0; MAX_POOL_LAYERS],
        })
    }

    /// Stages `past` and up to [`MAX_COMMIT_OPS`] batched cache-commit operations
    /// into pinned host memory without touching the GPU.
    pub(super) fn stage(
        &mut self,
        past: i32,
        src_ptrs: &[u64],
        dst_ptrs: &[u64],
        byte_lens: &[i32],
    ) -> Result<(), String> {
        if past < 0 {
            return Err(format!("invalid negative step past {past}"));
        }
        let n = src_ptrs.len();
        if n != dst_ptrs.len() || n != byte_lens.len() {
            return Err(format!(
                "mismatched commit descriptor lengths: src={n}, dst={}, len={}",
                dst_ptrs.len(),
                byte_lens.len()
            ));
        }
        if n > MAX_COMMIT_OPS {
            return Err(format!(
                "commit descriptor count {n} exceeds capacity {MAX_COMMIT_OPS}"
            ));
        }
        let buf = self.host.as_mut_slice().map_err(err)?;
        for (i, &src) in src_ptrs.iter().enumerate() {
            let off = SRC_PTRS_OFFSET + i * size_of::<u64>();
            buf[off..off + 8].copy_from_slice(&src.to_le_bytes());
        }
        for (i, &dst) in dst_ptrs.iter().enumerate() {
            let off = DST_PTRS_OFFSET + i * size_of::<u64>();
            buf[off..off + 8].copy_from_slice(&dst.to_le_bytes());
        }
        for (i, &len) in byte_lens.iter().enumerate() {
            let off = BYTE_LENS_OFFSET + i * size_of::<i32>();
            buf[off..off + 4].copy_from_slice(&len.to_le_bytes());
        }
        buf[PAST_OFFSET..PAST_OFFSET + 4].copy_from_slice(&past.to_le_bytes());
        buf[NUM_OPS_OFFSET..NUM_OPS_OFFSET + 4].copy_from_slice(&(n as i32).to_le_bytes());
        self.staged_past = past;
        self.staged_num_ops = n as i32;
        Ok(())
    }

    /// Stages only `past` (with `num_ops = 0`) into pinned host memory.
    pub(super) fn stage_past(&mut self, past: i32) -> Result<(), String> {
        if past < 0 {
            return Err(format!("invalid negative step past {past}"));
        }
        let buf = self.host.as_mut_slice().map_err(err)?;
        buf[PAST_OFFSET..PAST_OFFSET + 4].copy_from_slice(&past.to_le_bytes());
        buf[NUM_OPS_OFFSET..NUM_OPS_OFFSET + 4].copy_from_slice(&0i32.to_le_bytes());
        self.staged_past = past;
        self.staged_num_ops = 0;
        Ok(())
    }

    /// Stages all zero-recapture decode-step metadata (`d_past`, `d_pos`, `d_pool_start`,
    /// and up to [`MAX_POOL_LAYERS`] per-DSA-layer `pool_keys_ptrs`) into the contiguous
    /// 144-byte tail of pinned host memory without touching the GPU.
    pub(super) fn stage_decode_step(
        &mut self,
        past: i32,
        pos: i32,
        pool_start: i32,
        pool_keys_ptrs: &[u64],
    ) -> Result<(), String> {
        if past < 0 {
            return Err(format!("invalid negative step past {past}"));
        }
        if pos < 0 {
            return Err(format!("invalid negative step pos {pos}"));
        }
        if pool_start < 0 {
            return Err(format!("invalid negative step pool_start {pool_start}"));
        }
        if pool_keys_ptrs.len() > MAX_POOL_LAYERS {
            return Err(format!(
                "pool_keys_ptrs count {} exceeds capacity {MAX_POOL_LAYERS}",
                pool_keys_ptrs.len()
            ));
        }
        let buf = self.host.as_mut_slice().map_err(err)?;
        buf[PAST_OFFSET..PAST_OFFSET + 4].copy_from_slice(&past.to_le_bytes());
        buf[NUM_OPS_OFFSET..NUM_OPS_OFFSET + 4]
            .copy_from_slice(&self.staged_num_ops.to_le_bytes());
        buf[POS_OFFSET..POS_OFFSET + 4].copy_from_slice(&pos.to_le_bytes());
        buf[POOL_START_OFFSET..POOL_START_OFFSET + 4].copy_from_slice(&pool_start.to_le_bytes());
        self.staged_pool_keys_ptrs.fill(0);
        for (i, &ptr) in pool_keys_ptrs.iter().enumerate() {
            self.staged_pool_keys_ptrs[i] = ptr;
        }
        for (i, &ptr) in self.staged_pool_keys_ptrs.iter().enumerate() {
            let off = POOL_KEYS_PTRS_OFFSET + i * size_of::<u64>();
            buf[off..off + 8].copy_from_slice(&ptr.to_le_bytes());
        }
        self.staged_past = past;
        self.staged_pos = pos;
        self.staged_pool_start = pool_start;
        Ok(())
    }

    /// Enqueues ONE async H2D copy uploading all commit descriptors and decode-step metadata.
    pub(super) fn upload_async(&self, stream: &Stream<'ctx>) -> Result<(), String> {
        stream
            .copy_from_host_async(&self.host, &self.device)
            .map_err(err)
    }

    /// Enqueues ONE 8-byte async H2D copy uploading only `d_past` and `num_ops`
    /// when no commit descriptor entries changed.
    pub(super) fn upload_past_async(&self, stream: &Stream<'ctx>) -> Result<(), String> {
        stream
            .copy_from_host_subrange_async(&self.host, PAST_OFFSET, &self.device, PAST_OFFSET, 8)
            .map_err(err)
    }

    /// Enqueues ONE 144-byte async H2D copy uploading the decode-step tail
    /// (`d_past`, `num_ops`, `d_pos`, `d_pool_start`, `pool_keys_ptrs[16]`).
    pub(super) fn upload_decode_step_async(&self, stream: &Stream<'ctx>) -> Result<(), String> {
        stream
            .copy_from_host_subrange_async(
                &self.host,
                DECODE_STEP_OFFSET,
                &self.device,
                DECODE_STEP_OFFSET,
                DECODE_STEP_BYTES,
            )
            .map_err(err)
    }

    /// Device pointer argument for `d_past` (`*const i32`).
    pub(super) fn past_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(PAST_OFFSET).map_err(err)
    }

    /// Device pointer argument for `d_pos` (`*const i32`).
    pub(super) fn pos_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(POS_OFFSET).map_err(err)
    }

    /// Device pointer argument for `d_pool_start` (`*const i32`).
    pub(super) fn pool_start_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(POOL_START_OFFSET).map_err(err)
    }

    /// Device pointer argument for `pool_keys_ptrs[dsa_idx]` (`*const u64`).
    pub(super) fn pool_keys_ptr_arg(&self, dsa_idx: usize) -> Result<KernelArg<'ctx, '_>, String> {
        if dsa_idx >= MAX_POOL_LAYERS {
            return Err(format!(
                "DSA pool layer index {dsa_idx} exceeds capacity {MAX_POOL_LAYERS}"
            ));
        }
        self.device
            .as_arg_at(POOL_KEYS_PTRS_OFFSET + dsa_idx * size_of::<u64>())
            .map_err(err)
    }

    /// Device pointer argument for `src_ptrs` (`*const u64`).
    pub(super) fn src_ptrs_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(SRC_PTRS_OFFSET).map_err(err)
    }

    /// Device pointer argument for `dst_ptrs` (`*const u64`).
    pub(super) fn dst_ptrs_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(DST_PTRS_OFFSET).map_err(err)
    }

    /// Device pointer argument for `byte_lens` (`*const i32`).
    pub(super) fn byte_lens_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(BYTE_LENS_OFFSET).map_err(err)
    }

    /// Device pointer argument for `num_ops` (`*const i32`).
    pub(super) fn num_ops_arg(&self) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(NUM_OPS_OFFSET).map_err(err)
    }

    pub(super) fn past(&self) -> i32 {
        self.staged_past
    }

    pub(super) fn num_ops(&self) -> i32 {
        self.staged_num_ops
    }

    pub(super) fn pos(&self) -> i32 {
        self.staged_pos
    }

    pub(super) fn pool_start(&self) -> i32 {
        self.staged_pool_start
    }

    pub(super) fn pool_keys_ptrs(&self) -> &[u64; MAX_POOL_LAYERS] {
        &self.staged_pool_keys_ptrs
    }
}

/// Outcome returned by [`RankDecodeGraphCache::capture_or_replay`] and
/// [`RankDecodeGraphCache::capture_or_update_replay`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GraphReplayOutcome {
    /// Existing instantiated graph was replayed directly (zero capture/update cost).
    Replayed,
    /// Graph was captured, instantiated, cached, and launched.
    CapturedAndLaunched,
    /// Existing graph exec was updated in-place via `cuGraphExecUpdate_v2` and launched.
    UpdatedAndLaunched,
    /// In-place update reported a structural change; graph was re-instantiated and launched.
    ReinstantiatedAndLaunched,
    /// Capture or instantiation was unavailable; executed eagerly on the stream.
    EagerFallback,
}

/// Telemetry counters for [`RankDecodeGraphCache`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct GraphCacheStats {
    pub(super) hits: u64,
    pub(super) captures: u64,
    pub(super) updates: u64,
    pub(super) reinstantiations: u64,
    pub(super) evictions: u64,
    pub(super) fallbacks: u64,
}

struct CachedGraph<'ctx, K> {
    key: K,
    exec: GraphExec<'ctx>,
}

/// Bounded LRU cache of instantiated CUDA Graphs for one target rank (Rank 0 or Rank 1).
pub(super) struct RankGraphCache<'ctx, K> {
    max_entries: usize,
    enabled: bool,
    // Ordered LRU (index 0) -> MRU (last index). Capacity is small (default 32),
    // so linear scan is cache-resident and avoids hashing overhead.
    entries: Vec<CachedGraph<'ctx, K>>,
    stats: GraphCacheStats,
}

pub(super) type RankDecodeGraphCache<'ctx> = RankGraphCache<'ctx, DecodeGraphKey>;
pub(super) type RankBatchGraphCache<'ctx> = RankGraphCache<'ctx, BatchGraphKey>;

impl<'ctx, K: Copy + Eq> RankGraphCache<'ctx, K> {
    pub(super) fn new() -> Self {
        Self::with_capacity(DEFAULT_GRAPH_CACHE_CAPACITY)
    }

    pub(super) fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            enabled: true,
            entries: Vec::with_capacity(cap),
            stats: GraphCacheStats::default(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn contains(&self, key: &K) -> bool {
        self.entries.iter().any(|e| &e.key == key)
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub(super) fn stats(&self) -> GraphCacheStats {
        self.stats
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    fn touch(&mut self, index: usize) {
        let last = self.entries.len() - 1;
        if index != last {
            let entry = self.entries.remove(index);
            self.entries.push(entry);
        }
    }

    fn insert_mru(&mut self, key: K, exec: GraphExec<'ctx>) {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.entries[pos].exec = exec;
            self.touch(pos);
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.entries.remove(0);
            self.stats.evictions += 1;
        }
        self.entries.push(CachedGraph { key, exec });
    }

    /// Replays a cached graph for `key` with zero recaptures, or captures,
    /// instantiates, caches, and launches it on first sight.
    ///
    /// Designed for device-metadata-driven kernels (`d_past`, `DeviceStepMeta`, `BatchMlaMeta`)
    /// where scalar kernel arguments never change across steps.
    /// If CUDA stream capture or graph instantiation fails cleanly (leaving the
    /// stream out of capture mode), falls back to eager execution of `capture_fn`.
    pub(super) fn capture_or_replay(
        &mut self,
        stream: &Stream<'ctx>,
        key: K,
        mut capture_fn: impl FnMut() -> Result<(), String>,
    ) -> Result<GraphReplayOutcome, String> {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.touch(pos);
            let exec = &self.entries.last().expect("touched entry exists").exec;
            stream.launch_graph(exec).map_err(err)?;
            self.stats.hits += 1;
            return Ok(GraphReplayOutcome::Replayed);
        }
        if !self.enabled {
            capture_fn()?;
            self.stats.fallbacks += 1;
            return Ok(GraphReplayOutcome::EagerFallback);
        }

        if let Err(begin_err) = stream.begin_capture(CaptureMode::ThreadLocal) {
            if matches!(stream.capture_status(), Ok(CaptureStatus::None)) {
                capture_fn()?;
                self.stats.fallbacks += 1;
                return Ok(GraphReplayOutcome::EagerFallback);
            }
            return Err(format!("begin_capture failed: {begin_err}"));
        }
        let body = capture_fn();
        let captured = stream.end_capture();
        match (body, captured) {
            (Ok(()), Ok(graph)) => match graph.instantiate() {
                Ok(exec) => {
                    self.insert_mru(key, exec);
                    self.stats.captures += 1;
                    let exec = &self.entries.last().expect("inserted entry exists").exec;
                    stream.launch_graph(exec).map_err(err)?;
                    Ok(GraphReplayOutcome::CapturedAndLaunched)
                }
                Err(_) if matches!(stream.capture_status(), Ok(CaptureStatus::None)) => {
                    capture_fn()?;
                    self.stats.fallbacks += 1;
                    Ok(GraphReplayOutcome::EagerFallback)
                }
                Err(error) => Err(format!("decode graph instantiate failed: {error}")),
            },
            (Err(body_err), Ok(_)) => Err(body_err),
            (_, Err(end_err)) => {
                if matches!(stream.capture_status(), Ok(CaptureStatus::None)) {
                    capture_fn()?;
                    self.stats.fallbacks += 1;
                    Ok(GraphReplayOutcome::EagerFallback)
                } else {
                    Err(format!("decode graph capture left stream unusable: {end_err}"))
                }
            }
        }
    }

    /// Captures the step into a temporary template graph, updates the cached
    /// [`GraphExec`] in place via `cuGraphExecUpdate_v2` if `key` is cached
    /// (falling back to re-instantiation if topology changed), and launches it.
    ///
    /// Useful as a secondary mode when any captured kernel still receives a
    /// step-varying scalar argument (such as scalar `past`) by value.
    pub(super) fn capture_or_update_replay(
        &mut self,
        stream: &Stream<'ctx>,
        key: K,
        mut capture_fn: impl FnMut() -> Result<(), String>,
    ) -> Result<GraphReplayOutcome, String> {
        if !self.enabled {
            capture_fn()?;
            self.stats.fallbacks += 1;
            return Ok(GraphReplayOutcome::EagerFallback);
        }

        if let Err(begin_err) = stream.begin_capture(CaptureMode::ThreadLocal) {
            if matches!(stream.capture_status(), Ok(CaptureStatus::None)) {
                capture_fn()?;
                self.stats.fallbacks += 1;
                return Ok(GraphReplayOutcome::EagerFallback);
            }
            return Err(format!("begin_capture failed: {begin_err}"));
        }
        let body = capture_fn();
        let captured = stream.end_capture();
        let graph = match (body, captured) {
            (Ok(()), Ok(graph)) => graph,
            (Err(body_err), Ok(_)) => return Err(body_err),
            (_, Err(end_err)) => {
                if matches!(stream.capture_status(), Ok(CaptureStatus::None)) {
                    capture_fn()?;
                    self.stats.fallbacks += 1;
                    return Ok(GraphReplayOutcome::EagerFallback);
                }
                return Err(format!(
                    "decode graph capture left stream unusable: {end_err}"
                ));
            }
        };

        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.touch(pos);
            let updated = self
                .entries
                .last()
                .expect("touched entry exists")
                .exec
                .update(&graph);
            if matches!(updated, Ok(GraphUpdateResult::Success)) {
                self.stats.updates += 1;
                let exec = &self.entries.last().expect("touched entry exists").exec;
                stream.launch_graph(exec).map_err(err)?;
                return Ok(GraphReplayOutcome::UpdatedAndLaunched);
            }
            match graph.instantiate() {
                Ok(exec) => {
                    self.entries.last_mut().expect("touched entry exists").exec = exec;
                    self.stats.reinstantiations += 1;
                    let exec = &self.entries.last().expect("touched entry exists").exec;
                    stream.launch_graph(exec).map_err(err)?;
                    return Ok(GraphReplayOutcome::ReinstantiatedAndLaunched);
                }
                Err(_) if matches!(stream.capture_status(), Ok(CaptureStatus::None)) => {
                    capture_fn()?;
                    self.stats.fallbacks += 1;
                    return Ok(GraphReplayOutcome::EagerFallback);
                }
                Err(error) => {
                    return Err(format!("decode graph re-instantiate failed: {error}"));
                }
            }
        }

        match graph.instantiate() {
            Ok(exec) => {
                self.insert_mru(key, exec);
                self.stats.captures += 1;
                let exec = &self.entries.last().expect("inserted entry exists").exec;
                stream.launch_graph(exec).map_err(err)?;
                Ok(GraphReplayOutcome::CapturedAndLaunched)
            }
            Err(_) if matches!(stream.capture_status(), Ok(CaptureStatus::None)) => {
                capture_fn()?;
                self.stats.fallbacks += 1;
                Ok(GraphReplayOutcome::EagerFallback)
            }
            Err(error) => Err(format!("decode graph instantiate failed: {error}")),
        }
    }
}

impl RankDecodeGraphCache<'_> {
    /// Evicts all cached graphs bound to `slot` (e.g. when a request slot is recycled
    /// with a new cache arena layout).
    pub(super) fn invalidate_slot(&mut self, slot: usize) {
        self.entries.retain(|e| e.key.slot != slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock::{self, Operation};
    use crate::cuda::LaunchConfig;

    fn key(slot: usize, rows: usize) -> DecodeGraphKey {
        DecodeGraphKey {
            rows,
            slot,
            long_ctx: false,
            kv_splits: 1,
            head_mode: 0,
        }
    }

    #[test]
    fn device_step_meta_stages_and_uploads_in_one_h2d_copy() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let mut meta = DeviceStepMeta::new(&ctx).unwrap();

        mock::enable_upload_contents();
        mock::clear_uploads();
        meta.stage(
            4096,
            &[0x1000, 0x2000, 0x3000],
            &[0x4000, 0x5000, 0x6000],
            &[1152, 2304, 576],
        )
        .unwrap();
        assert_eq!(meta.past(), 4096);
        assert_eq!(meta.num_ops(), 3);

        meta.upload_async(&stream).unwrap();
        let uploads = mock::uploads();
        assert_eq!(uploads.len(), 1);
        assert_eq!(uploads[0].bytes, DeviceStepMeta::device_bytes());
        let raw = &mock::upload_contents()[0];
        assert_eq!(
            u64::from_le_bytes(raw[SRC_PTRS_OFFSET..SRC_PTRS_OFFSET + 8].try_into().unwrap()),
            0x1000
        );
        assert_eq!(
            u64::from_le_bytes(
                raw[DST_PTRS_OFFSET + 16..DST_PTRS_OFFSET + 24]
                    .try_into()
                    .unwrap()
            ),
            0x6000
        );
        assert_eq!(
            i32::from_le_bytes(
                raw[BYTE_LENS_OFFSET + 4..BYTE_LENS_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            2304
        );
        assert_eq!(
            i32::from_le_bytes(raw[PAST_OFFSET..PAST_OFFSET + 4].try_into().unwrap()),
            4096
        );
        assert_eq!(
            i32::from_le_bytes(raw[NUM_OPS_OFFSET..NUM_OPS_OFFSET + 4].try_into().unwrap()),
            3
        );
        stream.synchronize().unwrap();

        // Past-only subrange upload is a single 8-byte H2D copy.
        mock::clear_uploads();
        meta.stage_past(262_143).unwrap();
        assert_eq!(meta.past(), 262_143);
        assert_eq!(meta.num_ops(), 0);
        meta.upload_past_async(&stream).unwrap();
        let uploads = mock::uploads();
        assert_eq!(uploads.len(), 1);
        assert_eq!(uploads[0].bytes, 8);
        assert_eq!(
            i32::from_le_bytes(mock::upload_contents()[0][0..4].try_into().unwrap()),
            262_143
        );
        assert_eq!(
            i32::from_le_bytes(mock::upload_contents()[0][4..8].try_into().unwrap()),
            0
        );
        stream.synchronize().unwrap();

        // Validation errors.
        assert!(meta.stage(-1, &[], &[], &[]).is_err());
        assert!(meta.stage(0, &[1], &[], &[4]).is_err());
        let too_many = vec![0u64; MAX_COMMIT_OPS + 1];
        let too_many_lens = vec![4i32; MAX_COMMIT_OPS + 1];
        assert!(meta.stage(0, &too_many, &too_many, &too_many_lens).is_err());

        // Decode-step tail staging and single 144-byte H2D copy.
        assert!(DeviceStepMeta::device_bytes() <= 3072);
        assert_eq!(DeviceStepMeta::decode_step_bytes(), 144);
        mock::clear_uploads();
        let pool_ptrs = [0x1111_0000u64, 0x2222_0000, 0x3333_0000];
        meta.stage_decode_step(12_345, 12_345, 12_340, &pool_ptrs)
            .unwrap();
        assert_eq!(meta.past(), 12_345);
        assert_eq!(meta.pos(), 12_345);
        assert_eq!(meta.pool_start(), 12_340);
        assert_eq!(meta.pool_keys_ptrs()[0], 0x1111_0000);
        assert_eq!(meta.pool_keys_ptrs()[2], 0x3333_0000);
        assert_eq!(meta.pool_keys_ptrs()[3], 0);
        meta.upload_decode_step_async(&stream).unwrap();
        let uploads = mock::uploads();
        assert_eq!(uploads.len(), 1);
        assert_eq!(uploads[0].bytes, 144);
        let tail = &mock::upload_contents()[0];
        assert_eq!(i32::from_le_bytes(tail[0..4].try_into().unwrap()), 12_345);
        assert_eq!(i32::from_le_bytes(tail[4..8].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(tail[8..12].try_into().unwrap()), 12_345);
        assert_eq!(i32::from_le_bytes(tail[12..16].try_into().unwrap()), 12_340);
        assert_eq!(
            u64::from_le_bytes(tail[16..24].try_into().unwrap()),
            0x1111_0000
        );
        assert_eq!(
            u64::from_le_bytes(tail[32..40].try_into().unwrap()),
            0x3333_0000
        );
        assert_eq!(u64::from_le_bytes(tail[40..48].try_into().unwrap()), 0);
        stream.synchronize().unwrap();

        // Arg helpers and bounds checks.
        let _ = meta.past_arg().unwrap();
        let _ = meta.pos_arg().unwrap();
        let _ = meta.pool_start_arg().unwrap();
        let _ = meta.pool_keys_ptr_arg(0).unwrap();
        let _ = meta.pool_keys_ptr_arg(MAX_POOL_LAYERS - 1).unwrap();
        assert!(meta.pool_keys_ptr_arg(MAX_POOL_LAYERS).is_err());
        assert!(meta.stage_decode_step(-1, 0, 0, &[]).is_err());
        assert!(meta.stage_decode_step(0, -1, 0, &[]).is_err());
        assert!(meta.stage_decode_step(0, 0, -1, &[]).is_err());
        assert!(meta
            .stage_decode_step(0, 0, 0, &[0u64; MAX_POOL_LAYERS + 1])
            .is_err());
    }

    #[test]
    fn capture_or_replay_reuses_graph_across_steps_and_evicts_lru() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let module = ctx.load_module(b"mock-cubin").unwrap();
        let func = module.get_function("mock_decode_step").unwrap();
        let mut cache = RankDecodeGraphCache::with_capacity(2);
        let mut eager_calls = 0usize;

        let k0 = key(0, 1);
        let k1 = key(1, 1);
        let k2 = key(2, 6);

        let out0 = cache
            .capture_or_replay(&stream, k0, || {
                eager_calls += 1;
                stream
                    .launch(&func, LaunchConfig::one_dimensional(1, 32), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(out0, GraphReplayOutcome::CapturedAndLaunched);
        assert_eq!(eager_calls, 1);
        assert_eq!(mock::graph_launch_count(), 1);

        // Second call for k0 replays without invoking capture_fn again.
        let out0_replay = cache
            .capture_or_replay(&stream, k0, || {
                eager_calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(out0_replay, GraphReplayOutcome::Replayed);
        assert_eq!(eager_calls, 1);
        assert_eq!(mock::graph_launch_count(), 2);

        // Insert k1 (cache full: [k0, k1]), then touch k0 -> LRU is now k1.
        cache
            .capture_or_replay(&stream, k1, || {
                stream
                    .launch(&func, LaunchConfig::one_dimensional(1, 32), &[])
                    .map_err(err)
            })
            .unwrap();
        cache.capture_or_replay(&stream, k0, || Ok(())).unwrap();

        // Insert k2 -> evicts k1, keeping k0 and k2.
        cache
            .capture_or_replay(&stream, k2, || {
                stream
                    .launch(&func, LaunchConfig::one_dimensional(1, 32), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.contains(&k0));
        assert!(!cache.contains(&k1));
        assert!(cache.contains(&k2));
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().captures, 3);

        // Invalidate slot 0 removes only k0.
        cache.invalidate_slot(0);
        assert_eq!(cache.len(), 1);
        assert!(!cache.contains(&k0));
        assert!(cache.contains(&k2));
    }

    #[test]
    fn capture_or_update_replay_updates_in_place_and_falls_back_cleanly() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let module = ctx.load_module(b"mock-cubin").unwrap();
        let func = module.get_function("mock_decode_step").unwrap();
        let mut cache = RankDecodeGraphCache::new();
        let k = key(0, 6);

        // First call captures & instantiates.
        let r1 = cache
            .capture_or_update_replay(&stream, k, || {
                stream
                    .launch(&func, LaunchConfig::one_dimensional(6, 128), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(r1, GraphReplayOutcome::CapturedAndLaunched);

        // Second call updates in-place via cuGraphExecUpdate_v2.
        mock::clear_calls();
        let r2 = cache
            .capture_or_update_replay(&stream, k, || {
                stream
                    .launch(&func, LaunchConfig::one_dimensional(6, 128), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(r2, GraphReplayOutcome::UpdatedAndLaunched);
        assert!(mock::calls().contains(&Operation::GraphExecUpdate));
        assert!(!mock::calls().contains(&Operation::GraphInstantiate));
        assert_eq!(cache.stats().updates, 1);

        // If cuGraphExecUpdate fails, it re-instantiates cleanly.
        mock::fail_once(Operation::GraphExecUpdate);
        let r3 = cache
            .capture_or_update_replay(&stream, k, || {
                stream
                    .launch(&func, LaunchConfig::one_dimensional(6, 128), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(r3, GraphReplayOutcome::ReinstantiatedAndLaunched);
        assert_eq!(cache.stats().reinstantiations, 1);

        // If stream capture is invalidated (901), cleanly falls back to eager.
        mock::fail_once_with(Operation::StreamEndCapture, 901);
        let mut ran_times = 0usize;
        let r4 = cache
            .capture_or_update_replay(&stream, key(3, 1), || {
                ran_times += 1;
                stream
                    .launch(&func, LaunchConfig::one_dimensional(1, 128), &[])
                    .map_err(err)
            })
            .unwrap();
        assert_eq!(r4, GraphReplayOutcome::EagerFallback);
        // Once during invalidated capture, once during eager fallback.
        assert_eq!(ran_times, 2);
        assert_eq!(cache.stats().fallbacks, 1);
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    }

    #[test]
    fn batch_graph_key_tracks_slot_row_and_mod4_invariance_over_c16_decode() {
        use crate::hy4_cache::{CacheIo, CacheLayout, CacheStore, CopyOp, Decision, DSA_LAYERS};

        struct NoopIo;
        impl CacheIo for NoopIo {
            fn copy(&mut self, _ops: &[CopyOp]) -> Result<(), String> {
                Ok(())
            }
        }

        let layout = CacheLayout::new(16_384, 16, 0, 64).unwrap();
        let bytes = layout.device_bytes();
        let mut store = CacheStore::new(layout, bytes).unwrap();
        let mut io = NoopIo;
        // Open 8 slots with varied prompt lengths (mirroring c16 Group A).
        let prompt_lens = [47usize, 64, 51, 56, 49, 62, 53, 58];
        let mut slots = Vec::with_capacity(8);
        for &len in &prompt_lens {
            let (slot, _) = store.open(&mut io, 0, &[]).unwrap();
            let tokens: Vec<u32> = (0..len).map(|i| 10 + (i as u32 % 100)).collect();
            let ticket = store.begin_prefill(&mut io, slot, &tokens).unwrap();
            store.finish(&mut io, ticket, Decision::Prefill).unwrap();
            slots.push(slot);
        }

        // Run 12 decode steps (3 full mod-4 cycles) and verify:
        // 1. Only 4 distinct BatchGraphKeys occur across all 12 steps (hit rate 8/12 -> 92/96 at 96 steps).
        // 2. For any two steps sharing the same BatchGraphKey, EVERY direct device pointer used by
        //    captured batch kernels (write_kv, write_keys, pool_input, write_pooled, write_hidden,
        //    write_selection_at, swa_ring) is 100% identical!
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let module = ctx.load_module(b"mock-cubin").unwrap();
        let func = module.get_function("mock_batch_step").unwrap();
        let mut cache = RankBatchGraphCache::new();
        let mut snapshots: std::collections::HashMap<BatchGraphKey, Vec<u64>> =
            std::collections::HashMap::new();

        for step in 0..12usize {
            let mut tickets = Vec::with_capacity(8);
            for &slot in &slots {
                let anchor = 100 + step as u32;
                tickets.push(store.begin_verify(&mut io, slot, anchor, &[]).unwrap());
            }
            let plans: Vec<_> = tickets.iter().map(|&t| store.target(t).unwrap()).collect();
            let refs: Vec<&_> = plans.iter().collect();
            let key = BatchGraphKey::from_plans(&refs).unwrap();
            assert_eq!(key.total_rows(), 8);

            // Snapshot every direct cache offset referenced inside forward_batch kernels.
            let mut offsets = Vec::new();
            for (i, plan) in refs.iter().enumerate() {
                offsets.push(plan.write_hidden().offset);
                for layer in 0..42usize {
                    offsets.push(plan.write_kv(layer).unwrap().offset);
                    if DSA_LAYERS.contains(&layer) {
                        offsets.push(plan.write_keys(layer).unwrap().offset);
                        offsets.push(plan.write_selection_at(layer, i).unwrap().offset);
                        if let Some(dest) = plan.write_pooled(layer) {
                            offsets.push(1);
                            offsets.push(dest.offset);
                            offsets.push(plan.pool_input(layer).unwrap().offset);
                        } else {
                            offsets.push(0);
                        }
                    } else {
                        offsets.push(plan.past().swa_ring(layer).unwrap().offset);
                    }
                }
            }
            if let Some(prev) = snapshots.get(&key) {
                assert_eq!(
                    prev, &offsets,
                    "step {step} pointer snapshot diverged for matching BatchGraphKey"
                );
            } else {
                snapshots.insert(key, offsets);
            }

            let out = cache
                .capture_or_replay(&stream, key, || {
                    stream
                        .launch(&func, LaunchConfig::one_dimensional(8, 128), &[])
                        .map_err(err)
                })
                .unwrap();
            if step < 4 {
                assert_eq!(out, GraphReplayOutcome::CapturedAndLaunched);
            } else {
                assert_eq!(out, GraphReplayOutcome::Replayed);
            }

            drop(plans);
            for &t in &tickets {
                store
                    .finish(
                        &mut io,
                        t,
                        Decision::Verify {
                            accepted_drafts: 0,
                            next_anchor: 100 + (step as u32) + 1,
                        },
                    )
                    .unwrap();
            }
        }
        assert_eq!(snapshots.len(), 4);
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.stats().captures, 4);
        assert_eq!(cache.stats().hits, 8);
    }
}
