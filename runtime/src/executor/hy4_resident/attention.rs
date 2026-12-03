//! Eager BF16 MLA over a ticket's immutable prefix and tentative rows. The cache
//! store alone commits its accepted prefix, including partially filled index groups.

use super::RankDevice;
#[cfg(test)]
mod q1_tests;
use crate::cuda::{CudaError, DeviceBuffer, KernelArg, PinnedBuffer};
use crate::executor::hy4::{PHASE_PAIRS, RopePhaseCache};
use crate::hy4_cache::{
    Buffer, GROUP, INDEX_BYTES, IndexedPages, KV_BYTES, PAGE, SELECTED_GROUPS, Slot, Span,
    TargetPlan, WINDOW,
};

const Q_RANK: usize = 1024;
const PACKED: usize = 576;
const WIDTH: usize = 256;
const EXPANDED: usize = 448;
const MAX_VISIBLE: usize = SELECTED_GROUPS * GROUP;
const MAX_HEAD_WIDTH: usize = 64 * WIDTH;
const FAST_PREFILL_MAX_ROWS: usize = 2048;

fn expanded_elements(max_rows: usize, fast: bool) -> usize {
    if fast {
        (MAX_VISIBLE * 32 * EXPANDED).max(2 * 64 * max_rows.min(FAST_PREFILL_MAX_ROWS) * 512)
    } else {
        MAX_VISIBLE * 32 * EXPANDED
    }
}

// The optional pack preserves the original raw ABI and can be qualified separately.
pub(super) const FIDELITY_ABI: &[(&str, &str)] = &[
    (
        "hy4_fidelity_frequencies",
        "thw:*i32 inv_freq:*fp32 cosine:*fp32 sine:*fp32 absolute:i32 step:i32",
    ),
    (
        "hy4_fidelity_prepare_kv",
        "raw:*bf16 norm:*bf16 cosine:*fp32 sine:*fp32 chunk:*bf16 eps:fp32",
    ),
    (
        "hy4_fidelity_index_norm",
        "projected:*bf16 norm:*bf16 keys:*bf16 eps:fp32",
    ),
    (
        "hy4_fidelity_index_pool",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 pooled:*bf16 eps:fp32",
    ),
    (
        "hy4_fidelity_index_scores",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_fidelity_expand_kv",
        "gathered:*bf16 kv_b:*bf16 expanded_kv:*bf16 projection_rows:i32",
    ),
    (
        "hy4_fidelity_eager",
        "query:*bf16 gathered:*bf16 expanded_kv:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 visible:i32 query_rows:i32 context_rows:i32",
    ),
];

// Exact fp32 inverse frequencies from pinned HYV4FlashRotaryEmbedding.
// The two values of theta are 1e7 (indexed) and 1e4 (sliding).
pub(super) const INV_BITS: [u32; 64] = [
    0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
    0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
    0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
    0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
    0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2,
    0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38, 0x3b1b690d, 0x3ae91528, 0x3aaec98e,
    0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60, 0x3978a815, 0x393a7753, 0x390bd472,
];

fn cuda(e: CudaError) -> String {
    e.to_string()
}

type PhaseRows<'ctx> = [DeviceBuffer<'ctx, f32>; 2];

pub(super) const MAX_BATCH_MLA_SLOTS: usize = 16;
const BATCH_MLA_RING_SLOTS: usize = 24;
const BATCH_KV_OFF: usize = 0;
const BATCH_PAGE_OFF: usize = BATCH_KV_OFF + MAX_BATCH_MLA_SLOTS * 8;
const BATCH_CHUNK_OFF: usize = BATCH_PAGE_OFF + MAX_BATCH_MLA_SLOTS * 8;
const BATCH_GROUP_OFF: usize = BATCH_CHUNK_OFF + MAX_BATCH_MLA_SLOTS * 8;
const BATCH_PAST_OFF: usize = BATCH_GROUP_OFF + MAX_BATCH_MLA_SLOTS * 8;
const BATCH_ROFF_OFF: usize = BATCH_PAST_OFF + MAX_BATCH_MLA_SLOTS * 4;
const BATCH_RCNT_OFF: usize = BATCH_ROFF_OFF + MAX_BATCH_MLA_SLOTS * 4;
const BATCH_POS_OFF: usize = BATCH_RCNT_OFF + MAX_BATCH_MLA_SLOTS * 4;
const BATCH_POOL_START_OFF: usize = BATCH_POS_OFF + MAX_BATCH_MLA_SLOTS * 4;
const BATCH_MLA_SLOT_BYTES: usize =
    (BATCH_POOL_START_OFF + MAX_BATCH_MLA_SLOTS * 4).next_multiple_of(16);
const BATCH_MLA_META_BYTES: usize = BATCH_MLA_SLOT_BYTES * BATCH_MLA_RING_SLOTS;

struct BatchMlaMeta<'ctx> {
    host: PinnedBuffer<'ctx, u8>,
    bulk_event: Option<crate::cuda::Event<'ctx>>,
    device: DeviceBuffer<'ctx, u8>,
}

impl<'ctx> BatchMlaMeta<'ctx> {
    fn new(dev: &RankDevice<'ctx>) -> Result<Self, String> {
        let mut host = dev
            .ctx
            .allocate_pinned::<u8>(BATCH_MLA_META_BYTES)
            .map_err(cuda)?;
        host.as_mut_slice().map_err(cuda)?.fill(0);
        Ok(Self {
            host,
            bulk_event: None,
            device: dev.ctx.allocate::<u8>(BATCH_MLA_META_BYTES).map_err(cuda)?,
        })
    }

    /// Stages batch MLA metadata for every layer in `span` into pinned host memory and
    /// uploads all layers in ONE contiguous async H2D copy so captured batch CUDA Graphs
    /// can read fixed device offsets with zero per-layer H2D copies or host syncs.
    fn prepare_all_layers(
        &mut self,
        dev: &RankDevice<'ctx>,
        span: std::ops::Range<usize>,
        plans: &[&TargetPlan<'_>],
        page_spans: &[Span],
    ) -> Result<(), String> {
        let b = plans.len();
        if b == 0 || b > MAX_BATCH_MLA_SLOTS {
            return Err("batch MLA slot count exceeds metadata capacity".into());
        }
        if span.is_empty() || span.len() > BATCH_MLA_RING_SLOTS {
            return Err("rank layer span exceeds batch MLA metadata capacity".into());
        }
        if page_spans.len() != b {
            return Err("mismatched batch page-ID spans".into());
        }
        if let Some(ev) = self.bulk_event.take() {
            ev.synchronize().map_err(cuda)?;
        }
        let cache_base = dev.cache.raw_address();
        let mut past_arr = [0i32; MAX_BATCH_MLA_SLOTS];
        let mut row_off_arr = [0i32; MAX_BATCH_MLA_SLOTS];
        let mut row_cnt_arr = [0i32; MAX_BATCH_MLA_SLOTS];
        let mut pos_arr = [0i32; MAX_BATCH_MLA_SLOTS];
        let mut pool_start_arr = [0i32; MAX_BATCH_MLA_SLOTS];
        let mut page_addrs = [0u64; MAX_BATCH_MLA_SLOTS];
        let mut off = 0usize;
        for (i, plan) in plans.iter().enumerate() {
            let r = plan.rows().len();
            past_arr[i] = plan.past().len() as i32;
            row_off_arr[i] = off as i32;
            row_cnt_arr[i] = r as i32;
            pos_arr[i] = i32::try_from(plan.rows()[0].position.absolute)
                .map_err(|_| "HY4 absolute RoPE position exceeds i32")?;
            pool_start_arr[i] = i32::try_from(plan.pool_start().absolute)
                .map_err(|_| "HY4 pool_start exceeds i32")?;
            page_addrs[i] = cache_base + dev.cache_range(page_spans[i])?.start as u64;
            off += r;
        }
        let put_u64 = |dst: &mut [u8], field_off: usize, vals: &[u64]| {
            for (i, &v) in vals.iter().enumerate() {
                dst[field_off + i * 8..field_off + (i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
        };
        let put_i32 = |dst: &mut [u8], field_off: usize, vals: &[i32]| {
            for (i, &v) in vals.iter().enumerate() {
                dst[field_off + i * 4..field_off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        let buf = self.host.as_mut_slice().map_err(cuda)?;
        let zeros_u64 = [0u64; MAX_BATCH_MLA_SLOTS];
        for (slot, layer) in span.clone().enumerate() {
            let mut kv_ptrs = [0u64; MAX_BATCH_MLA_SLOTS];
            let mut page_ptrs = zeros_u64;
            let mut chunk_ptrs = [0u64; MAX_BATCH_MLA_SLOTS];
            let mut group_ptrs = zeros_u64;
            let physical = plans[0].layout().indexed_pages(layer);
            let mut row_off = 0usize;
            for (i, plan) in plans.iter().enumerate() {
                let staged = plan.write_kv(layer).ok_or("invalid attention layer")?;
                chunk_ptrs[i] = cache_base + dev.cache_range(staged)?.start as u64;
                if let Some(phys) = physical {
                    kv_ptrs[i] = cache_base + dev.cache_range(phys.kv)?.start as u64;
                    page_ptrs[i] = page_addrs[i];
                    let sel = plan
                        .write_selection_at(layer, row_off)
                        .ok_or("missing staged selection")?;
                    group_ptrs[i] = cache_base + dev.cache_range(sel)?.start as u64;
                } else {
                    let ring = plan.past().swa_ring(layer).ok_or("missing SWA ring")?;
                    kv_ptrs[i] = cache_base + dev.cache_range(ring)?.start as u64;
                }
                row_off += plan.rows().len();
            }
            let base = slot * BATCH_MLA_SLOT_BYTES;
            let dst = &mut buf[base..base + BATCH_MLA_SLOT_BYTES];
            put_u64(dst, BATCH_KV_OFF, &kv_ptrs[..b]);
            put_u64(dst, BATCH_PAGE_OFF, &page_ptrs[..b]);
            put_u64(dst, BATCH_CHUNK_OFF, &chunk_ptrs[..b]);
            put_u64(dst, BATCH_GROUP_OFF, &group_ptrs[..b]);
            put_i32(dst, BATCH_PAST_OFF, &past_arr[..b]);
            put_i32(dst, BATCH_ROFF_OFF, &row_off_arr[..b]);
            put_i32(dst, BATCH_RCNT_OFF, &row_cnt_arr[..b]);
            put_i32(dst, BATCH_POS_OFF, &pos_arr[..b]);
            put_i32(dst, BATCH_POOL_START_OFF, &pool_start_arr[..b]);
        }
        let total_bytes = span.len() * BATCH_MLA_SLOT_BYTES;
        dev.stream
            .copy_from_host_subrange_async(&self.host, 0, &self.device, 0, total_bytes)
            .map_err(cuda)?;
        self.bulk_event = Some(dev.stream.record_event().map_err(cuda)?);
        Ok(())
    }

    fn kv_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_KV_OFF).map_err(cuda)
    }
    fn page_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_PAGE_OFF).map_err(cuda)
    }
    fn chunk_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_CHUNK_OFF).map_err(cuda)
    }
    fn group_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_GROUP_OFF).map_err(cuda)
    }
    fn past_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_PAST_OFF).map_err(cuda)
    }
    fn row_off_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_ROFF_OFF).map_err(cuda)
    }
    fn row_cnt_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_RCNT_OFF).map_err(cuda)
    }
    fn pos_arg(&self, base: usize) -> Result<KernelArg<'ctx, '_>, String> {
        self.device.as_arg_at(base + BATCH_POS_OFF).map_err(cuda)
    }
    fn pool_start_arg(&self, base: usize, slot_idx: usize) -> Result<KernelArg<'ctx, '_>, String> {
        if slot_idx >= MAX_BATCH_MLA_SLOTS {
            return Err("batch pool_start slot index exceeds capacity".into());
        }
        self.device
            .as_arg_at(base + BATCH_POOL_START_OFF + slot_idx * 4)
            .map_err(cuda)
    }
}

struct DevicePhases<'ctx> {
    data: DeviceBuffer<'ctx, f32>,
    positions: usize,
}

impl<'ctx> DevicePhases<'ctx> {
    fn upload(dev: &RankDevice<'ctx>, cache: &RopePhaseCache) -> Result<Self, String> {
        const CHUNK: usize = 8192;
        let positions = dev.layout.context();
        let data = dev.ctx.allocate::<f32>(4 * positions * PHASE_PAIRS).map_err(cuda)?;
        let row_bytes = PHASE_PAIRS * size_of::<f32>();
        let mut host = dev.ctx.allocate_pinned::<u8>(CHUNK.min(positions) * row_bytes).map_err(cuda)?;
        for indexed in [true, false] {
            for sine in [false, true] {
                let plane = 2 * usize::from(!indexed) + usize::from(sine);
                for base in (0..positions).step_by(CHUNK) {
                    let count = CHUNK.min(positions - base);
                    let raw = cache.rows(indexed, sine, base, count);
                    host.as_mut_slice().map_err(cuda)?[..raw.len()].copy_from_slice(raw);
                    let target = data.view((plane * positions + base) * PHASE_PAIRS, count * PHASE_PAIRS).map_err(cuda)?;
                    crate::hy4_startup::h2d("h2d_rope_phase_cache", raw.len(), || {
                        dev.stream.copy_from_host_bytes_async(&host, 0, &target)?;
                        dev.stream.record_event()?.synchronize()
                    }).map_err(cuda)?;
                }
            }
        }
        Ok(Self { data, positions })
    }

    fn view(&self, indexed: bool, start: usize, stride: usize, rows: usize) -> Result<PhaseRows<'ctx>, String> {
        let span = (rows - 1) * stride + 1;
        if start >= self.positions || span > self.positions - start {
            return Err("absolute text position exceeds the resident RoPE phase cache".into());
        }
        let first = if indexed { 0 } else { 2 };
        let plane = |p| self.data.view((p * self.positions + start) * PHASE_PAIRS, span * PHASE_PAIRS).map_err(cuda);
        Ok([plane(first)?, plane(first + 1)?])
    }
}

fn slice(span: Span, start: usize, bytes: usize) -> Result<Span, String> {
    let end = start.checked_add(bytes).ok_or("attention span overflow")?;
    if end as u64 > span.bytes || bytes == 0 {
        return Err("attention span outside cache region".into());
    }
    Ok(Span {
        rank: span.rank,
        offset: span.offset + start as u64,
        bytes: bytes as u64,
    })
}

pub(super) fn visible_tokens(indexed: bool, position: usize) -> usize {
    if indexed {
        (position / GROUP).min(SELECTED_GROUPS - 1) * GROUP + position % GROUP + 1
    } else {
        (position + 1).min(WINDOW)
    }
}

pub(super) struct Attention<'ctx> {
    max_rows: usize,
    page_table: Vec<Option<(Slot, usize)>>,
    page_ids_host: Vec<PinnedBuffer<'ctx, u8>>,
    q: DeviceBuffer<'ctx, u16>,
    scratch: DeviceBuffer<'ctx, u16>,
    residual: DeviceBuffer<'ctx, u16>,
    cosine: DeviceBuffer<'ctx, f32>,
    sine: DeviceBuffer<'ctx, f32>,
    cosine_dsa: Option<DeviceBuffer<'ctx, f32>>,
    sine_dsa: Option<DeviceBuffer<'ctx, f32>>,
    cached_phases: [std::cell::Cell<Option<(u32, i32, usize)>>; 2],
    batch_meta: Option<BatchMlaMeta<'ctx>>,
    phase_cache: Option<DevicePhases<'ctx>>,
    #[cfg(test)]
    reference_phases: Option<[Vec<f32>; 2]>,
    inv: DeviceBuffer<'ctx, f32>,
    gathered: DeviceBuffer<'ctx, u16>,
    expanded: DeviceBuffer<'ctx, u16>,
}

impl<'ctx> Attention<'ctx> {
    #[cfg(test)]
    pub(super) fn page_table_for_test(&mut self) -> &mut [Option<(Slot, usize)>] {
        &mut self.page_table
    }

    /// Scalar attention retains these operands for short fresh queries that skip DSA scoring.
    /// The expansion belongs to the final query, which can see the whole short input.
    #[cfg(test)]
    pub(super) fn last_compact_operands(&self) -> [&DeviceBuffer<'ctx, u16>; 4] {
        [&self.residual, &self.scratch, &self.expanded, &self.q]
    }

    #[cfg(test)]
    pub(super) fn rotate_probe_queries(
        &self,
        dev: &RankDevice<'ctx>,
        q: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        heads: usize,
        start: u32,
    ) -> Result<PhaseRows<'ctx>, String> {
        let phases = self.phases(dev, heads == 32, start, 1, rows)?;
        self.rotate(dev, q, rows, heads, WIDTH as i32, &phases)?;
        Ok(phases)
    }

    #[cfg(test)]
    pub(super) fn set_probe_phases(&mut self, phases: [Vec<f32>; 2]) {
        self.reference_phases = Some(phases);
    }

    pub(super) fn install_phase_cache(
        &mut self,
        dev: &RankDevice<'ctx>,
        cache: &RopePhaseCache,
    ) -> Result<(), String> {
        self.phase_cache = Some(DevicePhases::upload(dev, cache)?);
        Ok(())
    }

    pub(super) fn phase_cache_covers(&self, absolute: u32) -> bool {
        self.phase_cache.as_ref().is_none_or(|cache| (absolute as usize) < cache.positions)
    }

    #[cfg(test)]
    pub(super) fn workspace_bytes(max_rows: usize) -> Result<usize, String> {
        Self::workspace_bytes_for(max_rows, false)
    }

    pub(super) fn workspace_bytes_for(max_rows: usize, fast: bool) -> Result<usize, String> {
        if max_rows == 0 || max_rows > 1_048_576 {
            return Err("invalid attention chunk length".into());
        }
        let expanded_elems = expanded_elements(max_rows, fast);
        let phase_slots = if fast { 4 } else { 2 };
        let per_row = 2 * (2 * MAX_HEAD_WIDTH + Q_RANK) + phase_slots * 32 * 4;
        let fixed = (MAX_VISIBLE * PACKED + expanded_elems) * 2
            + 64 * 4
            + if fast { BATCH_MLA_META_BYTES } else { 0 };
        max_rows
            .checked_mul(per_row)
            .and_then(|n| n.checked_add(fixed))
            .ok_or_else(|| "attention workspace overflow".into())
    }

    #[cfg(test)]
    pub(super) fn new(dev: &RankDevice<'ctx>, max_rows: usize) -> Result<Self, String> {
        Self::new_for(dev, max_rows, false)
    }

    pub(super) fn new_for(
        dev: &RankDevice<'ctx>,
        max_rows: usize,
        fast: bool,
    ) -> Result<Self, String> {
        Self::workspace_bytes_for(max_rows, fast)?;
        let expanded_elems = expanded_elements(max_rows, fast);
        let inv = dev.ctx.allocate::<f32>(64).map_err(cuda)?;
        let mut host = dev.ctx.allocate_pinned::<f32>(64).map_err(cuda)?;
        host.as_mut_slice()
            .map_err(cuda)?
            .copy_from_slice(&INV_BITS.map(f32::from_bits));
        crate::hy4_startup::h2d("h2d_existing_sync", inv.byte_len(), || {
            dev.stream.copy_from_host(&host, &inv)
        })
        .map_err(cuda)?;
        let page_bytes = dev.layout.context().div_ceil(PAGE).max(1) * 4;
        let slots = dev.layout.slots();
        let page_ids_host = (0..slots)
            .map(|_| dev.ctx.allocate_pinned::<u8>(page_bytes).map_err(cuda))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            max_rows,
            page_table: vec![None; slots],
            page_ids_host,
            inv,
            q: dev.ctx.allocate(max_rows * MAX_HEAD_WIDTH).map_err(cuda)?,
            scratch: dev.ctx.allocate(max_rows * MAX_HEAD_WIDTH).map_err(cuda)?,
            residual: dev.ctx.allocate(max_rows * Q_RANK).map_err(cuda)?,
            cosine: dev.ctx.allocate(max_rows * 32).map_err(cuda)?,
            sine: dev.ctx.allocate(max_rows * 32).map_err(cuda)?,
            cosine_dsa: if fast {
                Some(dev.ctx.allocate(max_rows * 32).map_err(cuda)?)
            } else {
                None
            },
            sine_dsa: if fast {
                Some(dev.ctx.allocate(max_rows * 32).map_err(cuda)?)
            } else {
                None
            },
            cached_phases: [std::cell::Cell::new(None), std::cell::Cell::new(None)],
            batch_meta: if fast {
                Some(BatchMlaMeta::new(dev)?)
            } else {
                None
            },
            phase_cache: None,
            #[cfg(test)]
            reference_phases: None,
            gathered: dev.ctx.allocate(MAX_VISIBLE * PACKED).map_err(cuda)?,
            expanded: dev.ctx.allocate(expanded_elems).map_err(cuda)?,
        })
    }

    pub(super) fn clear_cached_phases(&self) {
        self.cached_phases[0].set(None);
        self.cached_phases[1].set(None);
    }

    pub(super) fn sync_page_ids(
        &mut self,
        dev: &RankDevice<'ctx>,
        plan: &TargetPlan<'_>,
    ) -> Result<(), String> {
        self.page_ids(dev, plan).map(|_| ())
    }

    /// True when this rank has every metadata-driven kernel required to capture and
    /// zero-recapture replay short-context `forward_batch` inside a CUDA Graph.
    pub(super) fn can_batch_graph(&self, dev: &RankDevice<'ctx>) -> bool {
        self.batch_meta.is_some()
            && self.phase_cache.is_none()
            && dev.fast_decode.as_ref().is_some_and(|f| {
                f.has_batch_rope_prepare_kv()
                    && (f.has_absorbed_short_batch() || f.has_w15_q1h32_batch_split_meta())
                    && f.has_text_frequencies_meta()
            })
    }

    /// Syncs page IDs for every slot in `plans` and uploads all per-layer batch MLA
    /// metadata in ONE contiguous async H2D copy before `forward_batch` or `cuGraphLaunch`.
    pub(super) fn prepare_batch_meta(
        &mut self,
        dev: &RankDevice<'ctx>,
        span: std::ops::Range<usize>,
        plans: &[&TargetPlan<'_>],
    ) -> Result<bool, String> {
        if plans.len() < 2
            || plans.len() > MAX_BATCH_MLA_SLOTS
            || self.batch_meta.is_none()
            || span.is_empty()
            || span.len() > BATCH_MLA_RING_SLOTS
            || dev.fast_decode.as_ref().is_none_or(|f| {
                !f.has_batch_rope_prepare_kv()
                    && !f.has_absorbed_short_batch()
                    && !f.has_w15_q1h32_batch_split_meta()
            })
        {
            return Ok(false);
        }
        let mut page_spans = Vec::with_capacity(plans.len());
        for plan in plans {
            page_spans.push(self.page_ids(dev, plan)?);
        }
        self.batch_meta
            .as_mut()
            .expect("checked batch_meta")
            .prepare_all_layers(dev, span, plans, &page_spans)?;
        Ok(true)
    }

    fn phases_meta_uncached(
        &self,
        dev: &RankDevice<'ctx>,
        indexed: bool,
        pos_ptr: KernelArg<'ctx, '_>,
        step: i32,
        rows: usize,
    ) -> Result<PhaseRows<'ctx>, String> {
        if rows == 0 || step <= 0 {
            return Err("invalid RoPE phase extent or stride".into());
        }
        let use_dsa_slot = indexed && self.cosine_dsa.is_some() && self.sine_dsa.is_some();
        let (cos_buf, sin_buf) = if use_dsa_slot {
            (
                self.cosine_dsa.as_ref().unwrap(),
                self.sine_dsa.as_ref().unwrap(),
            )
        } else {
            (&self.cosine, &self.sine)
        };
        let slot_idx = usize::from(use_dsa_slot);
        let inv = self
            .inv
            .as_arg_at(if indexed { 0 } else { 32 })
            .map_err(cuda)?;
        let fast = dev
            .fast_decode
            .as_ref()
            .ok_or("phases_meta_uncached requires fast_decode")?;
        self.cached_phases[slot_idx].set(None);
        fast.text_frequencies_meta(
            &dev.stream,
            inv,
            cos_buf.as_arg(),
            sin_buf.as_arg(),
            pos_ptr,
            rows,
            step,
        )?;
        Ok([
            cos_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
            sin_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
        ])
    }

    fn phases_meta(
        &self,
        dev: &RankDevice<'ctx>,
        indexed: bool,
        pos_ptr: KernelArg<'ctx, '_>,
        step: i32,
        rows: usize,
    ) -> Result<PhaseRows<'ctx>, String> {
        if rows == 0 || step <= 0 {
            return Err("invalid RoPE phase extent or stride".into());
        }
        let use_dsa_slot = indexed && self.cosine_dsa.is_some() && self.sine_dsa.is_some();
        let (cos_buf, sin_buf) = if use_dsa_slot {
            (
                self.cosine_dsa.as_ref().unwrap(),
                self.sine_dsa.as_ref().unwrap(),
            )
        } else {
            (&self.cosine, &self.sine)
        };
        let slot_idx = usize::from(use_dsa_slot);
        let scratch = || -> Result<PhaseRows<'ctx>, String> {
            Ok([
                cos_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
                sin_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
            ])
        };
        let key = (u32::MAX, step, rows);
        if self.cached_phases[slot_idx].get() == Some(key) {
            return scratch();
        }
        let inv = self
            .inv
            .as_arg_at(if indexed { 0 } else { 32 })
            .map_err(cuda)?;
        let fast = dev
            .fast_decode
            .as_ref()
            .ok_or("phases_meta requires fast_decode")?;
        fast.text_frequencies_meta(
            &dev.stream,
            inv,
            cos_buf.as_arg(),
            sin_buf.as_arg(),
            pos_ptr,
            rows,
            step,
        )?;
        self.cached_phases[slot_idx].set(Some(key));
        scratch()
    }

    fn phases(
        &self,
        dev: &RankDevice<'ctx>,
        indexed: bool,
        absolute: u32,
        step: i32,
        rows: usize,
    ) -> Result<PhaseRows<'ctx>, String> {
        if rows == 0 || step <= 0 {
            return Err("invalid RoPE phase extent or stride".into());
        }
        let use_dsa_slot = indexed && self.cosine_dsa.is_some() && self.sine_dsa.is_some();
        let (cos_buf, sin_buf) = if use_dsa_slot {
            (
                self.cosine_dsa.as_ref().unwrap(),
                self.sine_dsa.as_ref().unwrap(),
            )
        } else {
            (&self.cosine, &self.sine)
        };
        let slot_idx = usize::from(use_dsa_slot);
        let scratch = || -> Result<PhaseRows<'ctx>, String> {
            Ok([
                cos_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
                sin_buf.view(0, rows * PHASE_PAIRS).map_err(cuda)?,
            ])
        };
        #[cfg(test)]
        if let Some(phases) = &self.reference_phases {
            if indexed || step != 1 || phases.iter().any(|values| values.len() != rows * 32) {
                return Err("reference phases require an exact sliding-attention query".into());
            }
            self.cached_phases[slot_idx].set(None);
            let output = scratch()?;
            for (values, buffer) in phases.iter().zip(&output) {
                let mut host = dev.stream.allocate_pinned(values.len()).map_err(cuda)?;
                host.as_mut_slice().map_err(cuda)?.copy_from_slice(values);
                dev.stream.copy_from_host_range(&host, buffer, 0).map_err(cuda)?;
            }
            return Ok(output);
        }
        if let Some(cache) = &self.phase_cache {
            let values = cache.view(indexed, absolute as usize, step as usize, rows)?;
            if step == 1 || rows == 1 {
                return Ok(values);
            }
            self.cached_phases[slot_idx].set(None);
            let output = scratch()?;
            for (source, dest) in values.iter().zip(&output) {
                dev.stream.copy_device_strided(
                    source, 0, step as usize * PHASE_PAIRS,
                    dest, 0, PHASE_PAIRS, PHASE_PAIRS, rows,
                ).map_err(cuda)?;
            }
            return Ok(output);
        }
        let key = (absolute, step, rows);
        if !dev.fidelity() && self.cached_phases[slot_idx].get() == Some(key) {
            return scratch();
        }
        let start =
            i32::try_from(absolute).map_err(|_| "HY4 absolute RoPE position exceeds i32")?;
        let inv = self
            .inv
            .as_arg_at(if indexed { 0 } else { 32 })
            .map_err(cuda)?;
        if dev.fidelity() {
            self.cached_phases[slot_idx].set(None);
            dev.launch(
                "hy4_fidelity_frequencies",
                [rows as u32, 1, 1],
                &[
                    0u64.into(),
                    inv,
                    cos_buf.as_arg(),
                    sin_buf.as_arg(),
                    start.into(),
                    step.into(),
                ],
            )?;
        } else {
            dev.launch(
                "hy4_text_frequencies",
                [rows as u32, 1, 1],
                &[
                    inv,
                    cos_buf.as_arg(),
                    sin_buf.as_arg(),
                    start.into(),
                    step.into(),
                ],
            )?;
            self.cached_phases[slot_idx].set(Some(key));
        }
        scratch()
    }

    fn rotate(
        &self,
        dev: &RankDevice<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        heads: usize,
        dim: i32,
        phases: &PhaseRows<'ctx>,
    ) -> Result<(), String> {
        if !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
            && fast.has_apply_rope_fast()
        {
            return fast.apply_rope_fast(
                &dev.stream,
                x.as_arg(),
                phases[0].as_arg(),
                phases[1].as_arg(),
                x.as_arg(),
                rows,
                heads,
                dim as usize,
            );
        }
        dev.launch(
            "hy4_apply_rope",
            [rows as u32, heads as u32, 1],
            &[
                x.as_arg(),
                phases[0].as_arg(),
                phases[1].as_arg(),
                x.as_arg(),
                dim.into(),
            ],
        )
    }

    fn page_ids(&mut self, dev: &RankDevice<'ctx>, plan: &TargetPlan<'_>) -> Result<Span, String> {
        let pages = plan.past().len().div_ceil(PAGE);
        let slot = plan.ticket().slot();
        let first = match self.page_table[slot.index()] {
            Some((generation, count)) if generation == slot && count <= pages => count,
            _ => 0,
        };
        let count = pages - first;
        let span = dev
            .layout
            .span(
                dev.rank,
                Buffer::PageIds,
                plan.slot_index(),
                0,
                0,
                pages.max(1),
            )
            .ok_or("invalid attention page-ID range")?;
        if count != 0 {
            let mut ids = vec![0u32; count];
            plan.past()
                .page_ids(first, &mut ids)
                .map_err(|e| e.to_string())?;
            let byte_offset = first * 4;
            let byte_len = count * 4;
            let host_buf = &mut self.page_ids_host[slot.index()];
            let host_slice = host_buf.as_mut_slice().map_err(cuda)?;
            for (dst, id) in host_slice[byte_offset..byte_offset + byte_len]
                .chunks_exact_mut(4)
                .zip(ids)
            {
                dst.copy_from_slice(&id.to_le_bytes());
            }
            dev.stream
                .copy_from_host_subrange_async(
                    host_buf,
                    byte_offset,
                    &dev.cache,
                    span.offset as usize + byte_offset,
                    byte_len,
                )
                .map_err(cuda)?;
        }
        self.page_table[slot.index()] = Some((slot, pages));
        Ok(span)
    }

    #[allow(clippy::too_many_arguments)]
    fn index(
        &self,
        dev: &RankDevice<'ctx>,
        layer: usize,
        physical: IndexedPages,
        plan: &TargetPlan<'_>,
        x: &DeviceBuffer<'ctx, u16>,
        base: &str,
        pages: Span,
        tiled: bool,
        direct_q1: bool,
        query_phases: &PhaseRows<'ctx>,
        selection_row_offset: usize,
        decode_meta: Option<(&super::cuda_graph::DeviceStepMeta<'ctx>, usize)>,
    ) -> Result<Span, String> {
        let rows = plan.rows().len();
        let past = plan.past().len();
        let total_groups = (past + rows) / GROUP;
        let do_score = past + rows > MAX_VISIBLE;
        let index = |name: &str| format!("{base}.compressed_indexer.{name}");
        let grid = [rows as u32, 1, 1];
        dev.backbone_linear(
            plan,
            &index("token_key_projection"),
            x,
            &self.scratch,
            128,
            3072,
        )?;
        dev.launch(
            if dev.fidelity() {
                "hy4_fidelity_index_norm"
            } else {
                "hy4_index_norm_keys"
            },
            grid,
            &[
                self.scratch.as_arg(),
                dev.bf16(&index("token_key_norm.weight"), &[128])?.as_arg(),
                dev.cache_arg(plan.write_keys(layer).ok_or("missing staged index keys")?)?,
                1e-5f32.into(),
            ],
        )?;
        if do_score {
            dev.backbone_linear(
                plan,
                &index("query_projection"),
                &self.residual,
                &self.scratch,
                16 * 128,
                Q_RANK,
            )?;
            self.rotate(dev, &self.scratch, rows, 16, 128, query_phases)?;
            dev.backbone_linear(
                plan,
                &index("head_weight_projection"),
                x,
                &self.residual,
                16,
                3072,
            )?;
        }
        let new = plan.write_pooled(layer);
        if let Some(dest) = new {
            let complete = total_groups - past / GROUP;
            let phases = if let Some((meta, _)) = decode_meta {
                self.phases_meta(dev, true, meta.pool_start_arg()?, GROUP as i32, complete)?
            } else {
                self.phases(
                    dev,
                    true,
                    plan.pool_start().absolute,
                    GROUP as i32,
                    complete,
                )?
            };
            let w_val_arg = dev.f32(&index("key_value_projection.weight"), &[128, 128])?.as_arg();
            let w_gate_arg = dev.f32(&index("key_gate_projection.weight"), &[128, 128])?.as_arg();
            let ape_arg = dev.f32(&index("intra_group_ape"), &[4, 128])?.as_arg();
            let norm_arg = dev.f32(&index("key_norm.weight"), &[128])?.as_arg();
            let dest_arg = dev.cache_arg(dest)?;
            if let Some((meta, dsa_idx)) = decode_meta
                && !dev.fidelity()
                && let Some(fast) = &dev.fast_decode
                && fast.has_index_pool_indirect()
            {
                fast.index_pool_indirect_fast(
                    &dev.stream,
                    meta.pool_keys_ptr_arg(dsa_idx)?,
                    w_val_arg,
                    w_gate_arg,
                    ape_arg,
                    norm_arg,
                    phases[0].as_arg(),
                    phases[1].as_arg(),
                    dest_arg,
                    complete,
                    1e-5f32,
                )?;
            } else {
                let keys_arg = dev.cache_arg(
                    plan.pool_input(layer)
                        .ok_or("missing completed token keys")?,
                )?;
                if !dev.fidelity()
                    && let Some(fast) = &dev.fast_decode
                {
                    fast.index_pool_fast(
                        &dev.stream,
                        keys_arg,
                        w_val_arg,
                        w_gate_arg,
                        ape_arg,
                        norm_arg,
                        phases[0].as_arg(),
                        phases[1].as_arg(),
                        dest_arg,
                        complete,
                        1e-5f32,
                    )?;
                } else {
                    dev.launch(
                        if dev.fidelity() {
                            "hy4_fidelity_index_pool"
                        } else {
                            "hy4_index_pool"
                        },
                        [complete as u32, 1, 1],
                        &[
                            keys_arg,
                            w_val_arg,
                            w_gate_arg,
                            ape_arg,
                            norm_arg,
                            phases[0].as_arg(),
                            phases[1].as_arg(),
                            dest_arg,
                            1e-5f32.into(),
                        ],
                    )?;
                }
            }
        }
        let selected = plan
            .write_selection_at(layer, selection_row_offset)
            .ok_or("missing staged selection")?;
        let scores = if do_score {
            let span = plan
                .index_scores(layer)
                .ok_or("missing index score scratch")?;
            if let Some((meta, _)) = decode_meta
                && !dev.fidelity()
                && !direct_q1
                && rows <= 16
                && let Some(fast) = &dev.fast_decode
                && fast.has_index_scores_paged_meta()
            {
                let stride = i32::try_from(physical.pooled_stride / INDEX_BYTES as u64)
                    .map_err(|_| "invalid pooled page stride")?;
                let fresh = match new {
                    Some(s) => dev.cache_arg(s)?,
                    None => 0u64.into(),
                };
                fast.index_scores_paged_meta(
                    &dev.stream,
                    self.scratch.as_arg(),
                    self.residual.as_arg(),
                    dev.cache_arg(physical.pooled)?,
                    dev.cache_arg(pages)?,
                    fresh,
                    dev.cache_arg(span)?,
                    meta.past_arg()?,
                    rows,
                    stride,
                    0,
                    rows,
                    super::fast_decode::index_groups_bucket(total_groups),
                )?;
            } else if !dev.fidelity()
                && !direct_q1
                && rows >= 2
                && let Some(fast) = &dev.fast_decode
                && fast.has_fast_prefill()
            {
                let stride = i32::try_from(physical.pooled_stride / INDEX_BYTES as u64)
                    .map_err(|_| "invalid pooled page stride")?;
                let fresh = match new {
                    Some(s) => dev.cache_arg(s)?,
                    None => 0u64.into(),
                };
                fast.prefill_index_scores_tc(
                    &dev.stream,
                    self.scratch.as_arg(),
                    self.residual.as_arg(),
                    dev.cache_arg(physical.pooled)?,
                    dev.cache_arg(pages)?,
                    fresh,
                    dev.cache_arg(span)?,
                    past,
                    total_groups,
                    stride,
                    0,
                    rows,
                )?;
            } else if tiled {
                super::prefill::index_scores(
                    dev,
                    plan,
                    layer,
                    pages,
                    &self.scratch,
                    &self.residual,
                    span,
                )?;
            } else {
                let stride = i32::try_from(physical.pooled_stride / INDEX_BYTES as u64)
                    .map_err(|_| "invalid pooled page stride")?;
                // Direct Q1 scores one query at a time. Both scorers address committed
                // and freshly pooled groups relative to the original ticket's cut.
                let max_queries = if direct_q1 { 1 } else { 65535 };
                for start in (0..rows).step_by(max_queries) {
                    let count = (rows - start).min(max_queries);
                    let output = slice(span, start * total_groups * 4, count * total_groups * 4)?;
                    let operands = [
                        self.scratch.as_arg_at(start * 16 * 128).map_err(cuda)?,
                        self.residual.as_arg_at(start * 16).map_err(cuda)?,
                        dev.cache_arg(physical.pooled)?,
                        dev.cache_arg(pages)?,
                        match new {
                            Some(s) => dev.cache_arg(s)?,
                            None => 0u64.into(),
                        },
                        dev.cache_arg(output)?,
                    ];
                    if direct_q1 {
                        super::direct_q1::scores(
                            dev,
                            operands,
                            past,
                            past + start,
                            total_groups,
                            stride,
                        )?;
                        continue;
                    }
                    let [query, head_weights, pooled, page_ids, fresh, destination] = operands;
                    if !dev.fidelity()
                        && let Some(fast) = &dev.fast_decode
                    {
                        fast.index_scores_paged(
                            &dev.stream,
                            query,
                            head_weights,
                            pooled,
                            page_ids,
                            fresh,
                            destination,
                            past,
                            total_groups,
                            stride,
                            start,
                            count,
                        )?;
                    } else {
                        dev.launch(
                            if dev.fidelity() {
                                "hy4_fidelity_index_scores"
                            } else {
                                "hy4_index_scores_paged"
                            },
                            [total_groups.div_ceil(4) as u32, count as u32, 1],
                            &[
                                query,
                                head_weights,
                                pooled,
                                page_ids,
                                fresh,
                                destination,
                                (past as i32).into(),
                                (total_groups as i32).into(),
                                stride.into(),
                                (start as i32).into(),
                            ],
                        )?;
                    }
                }
            }
            dev.cache_arg(span)?
        } else {
            0u64.into()
        };
        if !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
        {
            if let Some((meta, _)) = decode_meta
                && fast.has_index_select_meta()
            {
                fast.index_select_meta(
                    &dev.stream,
                    scores,
                    dev.cache_arg(selected)?,
                    meta.past_arg()?,
                    rows,
                    SELECTED_GROUPS,
                )?;
            } else {
                fast.index_select(
                    &dev.stream,
                    scores,
                    dev.cache_arg(selected)?,
                    past,
                    total_groups,
                    SELECTED_GROUPS,
                    rows,
                )?;
            }
        } else {
            dev.launch(
                "hy4_index_select",
                grid,
                &[
                    scores,
                    dev.cache_arg(selected)?,
                    (past as i32).into(),
                    (total_groups as i32).into(),
                    (SELECTED_GROUPS as i32).into(),
                ],
            )?;
        }
        Ok(selected)
    }

    #[cfg(test)]
    pub(super) fn forward(
        &mut self,
        dev: &RankDevice<'ctx>,
        layer: usize,
        plan: &TargetPlan<'_>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
    ) -> Result<(), String> {
        self.forward_with_meta(dev, layer, plan, x, out, None)
    }

    pub(super) fn forward_with_meta(
        &mut self,
        dev: &RankDevice<'ctx>,
        layer: usize,
        plan: &TargetPlan<'_>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        decode_meta: Option<(&super::cuda_graph::DeviceStepMeta<'ctx>, usize)>,
    ) -> Result<(), String> {
        let rows = plan.rows().len();
        let past = plan.past().len();
        let staged = plan.write_kv(layer).ok_or("invalid attention layer")?;
        let layer_pages = plan.layout().indexed_pages(layer);
        let indexed = layer_pages.is_some();
        let heads = if indexed { 32 } else { 64 };
        let independent_q1 = dev.independent_q1();
        let tiled = !independent_q1 && dev.tiled_rows(rows);
        let direct_q1 = dev.strict_q1() && (rows == 1 || independent_q1);
        if staged.rank != dev.rank
            || rows == 0
            || rows > self.max_rows
            || x.len() < rows * 3072
            || out.len() < rows * 3072
            || plan.layout() != &dev.layout
        {
            return Err("attention tensor, ticket layout or chunk capacity mismatch".into());
        }
        let name = format!("model.layers.{layer}.self_attn");
        let grid = [rows as u32, 1, 1];
        let fused_qa_kva = if rows == 1
            && !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
            && let (Some(w_qa), Some(w_kva)) = (
                dev.try_bf16(&format!("{name}.q_a_proj.weight"), &[Q_RANK, 3072]),
                dev.try_bf16(&format!("{name}.kv_a_proj_with_mqa.weight"), &[PACKED, 3072]),
            )
        {
            let y_qa = self.scratch.view(0, Q_RANK).map_err(cuda)?;
            let y_kva = self.scratch.view(Q_RANK, PACKED).map_err(cuda)?;
            match fast.try_mla_qa_kva_gemv_m1(
                &dev.stream,
                x,
                w_qa,
                w_kva,
                &y_qa,
                &y_kva,
                Q_RANK,
                PACKED,
                3072,
            ) {
                Some(res) => {
                    res?;
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if !fused_qa_kva {
            dev.backbone_linear(
                plan,
                &format!("{name}.q_a_proj"),
                x,
                &self.scratch,
                Q_RANK,
                3072,
            )?;
        }
        dev.norm(
            &format!("{name}.q_a_layernorm.weight"),
            &self.scratch,
            &self.residual,
            rows,
            Q_RANK,
        )?;
        dev.backbone_linear(
            plan,
            &format!("{name}.q_b_proj"),
            &self.residual,
            &self.q,
            heads * WIDTH,
            Q_RANK,
        )?;
        let query_phases = if let Some((meta, _)) = decode_meta
            && !dev.fidelity()
            && dev
                .fast_decode
                .as_ref()
                .is_some_and(|f| f.has_text_frequencies_meta())
        {
            self.phases_meta(dev, indexed, meta.pos_arg()?, 1, rows)?
        } else {
            self.phases(dev, indexed, plan.rows()[0].position.absolute, 1, rows)?
        };
        self.rotate(dev, &self.q, rows, heads, WIDTH as i32, &query_phases)?;
        let raw_kv_arg = if fused_qa_kva {
            self.scratch.as_arg_at(Q_RANK).map_err(cuda)?
        } else {
            dev.backbone_linear(
                plan,
                &format!("{name}.kv_a_proj_with_mqa"),
                x,
                &self.scratch,
                PACKED,
                3072,
            )?;
            self.scratch.as_arg()
        };

        if !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
            && fast.has_mla_prepare_kv_fast()
        {
            fast.mla_prepare_kv_fast(
                &dev.stream,
                raw_kv_arg,
                dev.bf16(&format!("{name}.kv_a_layernorm.weight"), &[512])?
                    .as_arg(),
                query_phases[0].as_arg(),
                query_phases[1].as_arg(),
                dev.cache_arg(staged)?,
                rows,
                1e-5f32,
            )?;
        } else {
            dev.launch(
                if dev.fidelity() {
                    "hy4_fidelity_prepare_kv"
                } else {
                    "hy4_mla_prepare_kv"
                },
                grid,
                &[
                    raw_kv_arg,
                    dev.bf16(&format!("{name}.kv_a_layernorm.weight"), &[512])?
                        .as_arg(),
                    query_phases[0].as_arg(),
                    query_phases[1].as_arg(),
                    dev.cache_arg(staged)?,
                    1e-5f32.into(),
                ],
            )?;
        }
        let (history, stride, pages, selected) = if let Some(physical) = layer_pages {
            let ids = self.page_ids(dev, plan)?;
            let group_ids = self.index(
                dev,
                layer,
                physical,
                plan,
                x,
                &name,
                ids,
                tiled,
                direct_q1,
                &query_phases,
                0,
                decode_meta,
            )?;
            let stride = i32::try_from(physical.kv_stride / KV_BYTES as u64)
                .map_err(|_| "invalid KV page stride")?;
            (physical.kv, stride, Some(ids), Some(group_ids))
        } else {
            let ring = plan.past().swa_ring(layer).ok_or("missing SWA ring")?;
            (ring, 0, None, None)
        };
        dev.backbone_linear(
            plan,
            &format!("{name}.linear_gate"),
            x,
            &self.scratch,
            heads * WIDTH,
            3072,
        )?;
        let kv_b = dev.bf16(
            &format!("{name}.kv_b_proj.weight"),
            &[heads * EXPANDED, 512],
        )?;
        let sinks = dev.f32(&format!("{name}.learnable_sink_param"), &[heads])?;
        if !dev.fidelity()
            && rows <= super::fast_decode::ABSORB_MAX_ROWS
            && let Some(fast) = &dev.fast_decode
        {
            let pages_arg: KernelArg<'ctx, '_> = match pages {
                Some(p) => dev.cache_arg(p)?,
                None => 0u64.into(),
            };
            let groups_arg: KernelArg<'ctx, '_> = match selected {
                Some(s) => dev.cache_arg(s)?,
                None => 0u64.into(),
            };
            if let Some((meta, _)) = decode_meta
                && fast.has_absorbed_short_meta()
                && fast.has_absorbed_paged_split_meta()
            {
                fast.absorb_q(&dev.stream, &self.q, kv_b, rows, heads)?;
                fast.absorbed_mla_meta_core_at(
                    &dev.stream,
                    &self.q,
                    0,
                    dev.cache_arg(history)?,
                    pages_arg,
                    dev.cache_arg(staged)?,
                    groups_arg,
                    sinks,
                    rows,
                    heads,
                    past,
                    meta.past_arg()?,
                    if indexed { 0 } else { WINDOW },
                    if indexed { SELECTED_GROUPS } else { 0 },
                    stride,
                )?;
                fast.project_v_gated(&dev.stream, kv_b, &self.scratch, &self.q, rows, heads)?;
            } else {
                fast.absorbed_mla(
                    &dev.stream,
                    &self.q,
                    kv_b,
                    dev.cache_arg(history)?,
                    pages_arg,
                    dev.cache_arg(staged)?,
                    groups_arg,
                    sinks,
                    &self.scratch,
                    &self.q,
                    rows,
                    heads,
                    past,
                    if indexed { 0 } else { WINDOW },
                    if indexed { SELECTED_GROUPS } else { 0 },
                    stride,
                )?;
            }
        } else if !dev.fidelity()
            && !independent_q1
            && let Some(fast) = &dev.fast_decode
            && fast.has_fast_prefill()
            && 2 * heads * rows * 512 <= self.expanded.len()
        {
            let pages_arg: KernelArg<'ctx, '_> = match pages {
                Some(p) => dev.cache_arg(p)?,
                None => 0u64.into(),
            };
            let groups_arg: KernelArg<'ctx, '_> = match selected {
                Some(s) => dev.cache_arg(s)?,
                None => 0u64.into(),
            };
            fast.prefill_mla_tc(
                &dev.stream,
                &dev.blas,
                &dev.workspace,
                &self.expanded,
                &self.q,
                kv_b,
                dev.cache_arg(history)?,
                pages_arg,
                dev.cache_arg(staged)?,
                groups_arg,
                sinks,
                &self.scratch,
                &self.q,
                rows,
                heads,
                past,
                if indexed { 0 } else { WINDOW },
                if indexed { SELECTED_GROUPS } else { 0 },
                stride,
            )?;
        } else if tiled && dev.reuse_kv_prefill() && !plan.is_verification() {
            super::reuse_prefill::attention(
                dev, plan, layer, &self.q, &self.scratch, kv_b, sinks, pages.zip(selected),
                &self.gathered, &self.expanded,
            )?;
        } else if tiled {
            super::prefill::attention(
                dev,
                plan,
                layer,
                &self.q,
                &self.scratch,
                kv_b,
                sinks,
                pages.zip(selected),
            )?;
        } else {
            for q in 0..rows {
                let n = visible_tokens(indexed, past + q);
                let g: KernelArg<'ctx, '_> = match selected {
                    Some(s) => {
                        dev.cache_arg(slice(s, q * SELECTED_GROUPS * 4, SELECTED_GROUPS * 4)?)?
                    }
                    None => 0u64.into(),
                };
                dev.launch(
                    "hy4_mla_gather",
                    [n as u32, 1, 1],
                    &[
                        dev.cache_arg(history)?,
                        match pages {
                            Some(p) => dev.cache_arg(p)?,
                            None => 0u64.into(),
                        },
                        dev.cache_arg(staged)?,
                        g.clone(),
                        self.gathered.as_arg(),
                        (past as i32).into(),
                        (q as i32).into(),
                        (if indexed { 0i32 } else { WINDOW as i32 }).into(),
                        stride.into(),
                    ],
                )?;
                // The compact scratch is chronological and already includes just the causal own-group tail.
                let offset = q * heads * WIDTH;
                if dev.fidelity() {
                    // The ticket keeps its original cache cut. Only the logical matmul
                    // shapes change when each staged position represents a serial decode.
                    let (query_rows, context_rows) = if independent_q1 {
                        (1, past + q + 1)
                    } else {
                        (rows, past + rows)
                    };
                    let buffers = || [self.gathered.as_arg(), kv_b.as_arg(), self.expanded.as_arg()];
                    let replaced = if direct_q1 && let Some(pack) = &dev.q1_expand {
                        let ordinary_singleton = rows == 1 && plan.is_verification() && !independent_q1;
                        pack.try_launch(
                            &dev.stream, heads as u32, n, context_rows, ordinary_singleton, buffers,
                        )?
                    } else {
                        false
                    };
                    if !replaced {
                        let [gathered, weights, expanded] = buffers();
                        dev.launch(
                            "hy4_fidelity_expand_kv",
                            [n as u32, heads as u32, 1],
                            &[gathered, weights, expanded, (context_rows as i32).into()],
                        )?;
                    }
                    if direct_q1 {
                        let query = self.q.as_arg_at(offset).map_err(cuda)?;
                        super::direct_q1::attention(
                            dev,
                            [
                                query.clone(),
                                self.gathered.as_arg(),
                                self.expanded.as_arg(),
                                g,
                                sinks.as_arg(),
                                self.scratch.as_arg_at(offset).map_err(cuda)?,
                                query,
                            ],
                            heads,
                            n,
                            context_rows,
                        )?;
                        continue;
                    }
                    dev.launch(
                        "hy4_fidelity_eager",
                        [1, heads as u32, 1],
                        &[
                            self.q.as_arg_at(offset).map_err(cuda)?,
                            self.gathered.as_arg(),
                            self.expanded.as_arg(),
                            sinks.as_arg(),
                            self.scratch.as_arg_at(offset).map_err(cuda)?,
                            self.q.as_arg_at(offset).map_err(cuda)?,
                            (n as i32).into(),
                            (query_rows as i32).into(),
                            (context_rows as i32).into(),
                        ],
                    )?;
                    continue;
                }
                dev.launch(
                    "hy4_mla_expand_kv",
                    [n as u32, heads as u32, 1],
                    &[
                        0u64.into(),
                        self.gathered.as_arg(),
                        kv_b.as_arg(),
                        self.expanded.as_arg(),
                        0i32.into(),
                        (n as i32).into(),
                        0i32.into(),
                    ],
                )?;
                // The last compact row is the chunk and its predecessors the prefix. Q can hold the
                // output: each CTA owns one head and has finished reading Q before the output write.
                dev.launch(
                    "hy4_mla_eager_attention",
                    [1, heads as u32, 1],
                    &[
                        self.q.as_arg_at(offset).map_err(cuda)?,
                        self.gathered.as_arg(),
                        self.gathered.as_arg_at((n - 1) * PACKED).map_err(cuda)?,
                        self.expanded.as_arg(),
                        0u64.into(),
                        sinks.as_arg(),
                        self.scratch.as_arg_at(offset).map_err(cuda)?,
                        self.q.as_arg_at(offset).map_err(cuda)?,
                        ((n - 1) as i32).into(),
                        (n as i32).into(),
                        0i32.into(),
                        0i32.into(),
                        0i32.into(),
                    ],
                )?;
            }
        }
        dev.backbone_linear(
            plan,
            &format!("{name}.o_proj"),
            &self.q,
            out,
            3072,
            heads * WIDTH,
        )
    }

    /// Fused multi-request attention: shares `q_a_proj`, `q_b_proj`, `kv_a_proj`, `linear_gate`,
    /// and `o_proj` weight reads once across all `plans`, looping only the per-slot RoPE, KV
    /// staging, DSA indexer, and absorbed MLA attention core.
    pub(super) fn forward_batch(
        &mut self,
        dev: &RankDevice<'ctx>,
        layer: usize,
        plans: &[&TargetPlan<'_>],
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        preuploaded_span_start: Option<usize>,
    ) -> Result<(), String> {
        let fast = dev
            .fast_decode
            .as_ref()
            .filter(|_| !dev.fidelity() && !dev.independent_q1())
            .ok_or("batched Hy4 attention requires fast-decode mode")?;
        if plans.is_empty() {
            return Err("invalid batched Hy4 attention tensor or ticket capacity".into());
        }
        let total_rows: usize = plans.iter().map(|p| p.rows().len()).sum();
        let layer_pages = plans[0].layout().indexed_pages(layer);
        let indexed = layer_pages.is_some();
        let heads = if indexed { 32 } else { 64 };
        let slot_rows_ok = |r: usize| {
            r <= super::fast_decode::ABSORB_MAX_ROWS
                || (fast.has_fast_prefill() && 2 * heads * r * 512 <= self.expanded.len())
        };
        if total_rows == 0
            || total_rows > self.max_rows
            || x.len() < total_rows * 3072
            || out.len() < total_rows * 3072
            || plans.iter().any(|p| {
                p.rows().is_empty()
                    || !slot_rows_ok(p.rows().len())
                    || p.layout() != &dev.layout
            })
        {
            return Err("invalid batched Hy4 attention tensor or ticket capacity".into());
        }
        let name = format!("model.layers.{layer}.self_attn");
        // 1. Shared Q_a, Q_a norm, Q_b, and KV_a across all slots.
        dev.linear_rows(&format!("{name}.q_a_proj"), x, &self.scratch, total_rows, Q_RANK, 3072)?;
        dev.norm(
            &format!("{name}.q_a_layernorm.weight"),
            &self.scratch,
            &self.residual,
            total_rows,
            Q_RANK,
        )?;
        dev.linear_rows(
            &format!("{name}.q_b_proj"),
            &self.residual,
            &self.q,
            total_rows,
            heads * WIDTH,
            Q_RANK,
        )?;
        let any_do_score =
            indexed && plans.iter().any(|p| p.past().len() + p.rows().len() > MAX_VISIBLE);
        if any_do_score {
            // Preserve normalized q_a across per-slot DSA indexing (which reuses self.residual).
            dev.stream
                .copy_device_range(&self.residual, 0, &self.expanded, 0, total_rows * Q_RANK)
                .map_err(cuda)?;
        }
        dev.linear_rows(
            &format!("{name}.kv_a_proj_with_mqa"),
            x,
            &self.scratch,
            total_rows,
            PACKED,
            3072,
        )?;

        let preuploaded_base = match preuploaded_span_start {
            Some(span_start) if self.batch_meta.is_some() => {
                let slot = layer
                    .checked_sub(span_start)
                    .filter(|&s| s < BATCH_MLA_RING_SLOTS)
                    .ok_or("layer outside preuploaded batch MLA metadata span")?;
                Some(slot * BATCH_MLA_SLOT_BYTES)
            }
            _ => None,
        };
        let max_rows_per_slot = plans.iter().map(|p| p.rows().len()).max().unwrap_or(0);

        // 2. Batched RoPE + KV staging across all slots (1 launch when available).
        let kv_norm = dev.bf16(&format!("{name}.kv_a_layernorm.weight"), &[512])?;
        if let Some(base) = preuploaded_base
            && plans.len() >= 2
            && plans.len() <= MAX_BATCH_MLA_SLOTS
            && fast.has_batch_rope_prepare_kv()
            && self.phase_cache.is_none()
        {
            let b = plans.len();
            let meta = self.batch_meta.as_ref().unwrap();
            let inv = self
                .inv
                .as_arg_at(if indexed { 0 } else { 32 })
                .map_err(cuda)?;
            fast.batch_rope_prepare_kv(
                &dev.stream,
                &self.q,
                &self.scratch,
                kv_norm,
                inv,
                meta.chunk_arg(base)?,
                meta.pos_arg(base)?,
                meta.row_off_arg(base)?,
                meta.row_cnt_arg(base)?,
                max_rows_per_slot,
                heads,
                WIDTH,
                1e-5f32,
                b,
            )?;
        } else {
            let mut off = 0usize;
            for plan in plans {
                let r = plan.rows().len();
                let staged = plan.write_kv(layer).ok_or("invalid attention layer")?;
                let q_view = self
                    .q
                    .view(off * heads * WIDTH, r * heads * WIDTH)
                    .map_err(cuda)?;
                let query_phases =
                    self.phases(dev, indexed, plan.rows()[0].position.absolute, 1, r)?;
                self.rotate(dev, &q_view, r, heads, WIDTH as i32, &query_phases)?;
                if fast.has_mla_prepare_kv_fast() {
                    fast.mla_prepare_kv_fast(
                        &dev.stream,
                        self.scratch.as_arg_at(off * PACKED).map_err(cuda)?,
                        kv_norm.as_arg(),
                        query_phases[0].as_arg(),
                        query_phases[1].as_arg(),
                        dev.cache_arg(staged)?,
                        r,
                        1e-5f32,
                    )?;
                } else {
                    dev.launch(
                        "hy4_mla_prepare_kv",
                        [r as u32, 1, 1],
                        &[
                            self.scratch.as_arg_at(off * PACKED).map_err(cuda)?,
                            kv_norm.as_arg(),
                            query_phases[0].as_arg(),
                            query_phases[1].as_arg(),
                            dev.cache_arg(staged)?,
                            1e-5f32.into(),
                        ],
                    )?;
                }
                off += r;
            }
        }

        // 3. Per-slot DSA indexer (if indexed layer; restores q_a slice from self.expanded).
        let all_slots_absorb = plans
            .iter()
            .all(|p| p.rows().len() <= super::fast_decode::ABSORB_MAX_ROWS);
        let can_batch_short = preuploaded_base.is_some()
            && plans.len() >= 2
            && plans.len() <= MAX_BATCH_MLA_SLOTS
            && total_rows <= super::fast_decode::BATCH_ABSORB_MAX_ROWS
            && all_slots_absorb
            && (fast.has_absorbed_short_batch()
                || (fast.has_w15_q1h32_batch_split_meta() && heads.is_multiple_of(32)))
            && plans.iter().all(|p| {
                let total_pos = p.past().len() + p.rows().len();
                let vis = if indexed {
                    total_pos.min(SELECTED_GROUPS * GROUP)
                } else {
                    total_pos.min(WINDOW)
                };
                vis <= 2048
            });
        let can_hoist_absorb =
            total_rows <= super::fast_decode::BATCH_ABSORB_MAX_ROWS && all_slots_absorb;
        let is_dfly_layer = crate::hy4_cache::DFLY_LAYERS.contains(&layer);
        let mut slot_meta = Vec::with_capacity(if can_batch_short { 0 } else { plans.len() });
        let stride_common = if let Some(physical) = layer_pages {
            let stride = i32::try_from(physical.kv_stride / KV_BYTES as u64)
                .map_err(|_| "invalid KV page stride")?;
            if !any_do_score {
                // Short-context fast path (all slots <= 2048 tokens): batch token_key_projection
                // once across all slots, normalize keys per slot, and pool only completed groups.
                // Selection is unused by MLA when past + rows <= 2048, EXCEPT DFly target layers
                // must still populate per-slot StageSelection whenever DFly may consume it (non-k=0).
                let index = |field: &str| format!("{name}.compressed_indexer.{field}");
                dev.linear_rows(
                    &index("token_key_projection"),
                    x,
                    &self.scratch,
                    total_rows,
                    128,
                    3072,
                )?;
                let key_norm = dev.bf16(&index("token_key_norm.weight"), &[128])?;
                let mut off = 0usize;
                for (slot_idx, plan) in plans.iter().enumerate() {
                    let r = plan.rows().len();
                    let ids = if !can_batch_short {
                        Some(self.page_ids(dev, plan)?)
                    } else {
                        None
                    };
                    dev.launch(
                        "hy4_index_norm_keys",
                        [r as u32, 1, 1],
                        &[
                            self.scratch.as_arg_at(off * 128).map_err(cuda)?,
                            key_norm.as_arg(),
                            dev.cache_arg(
                                plan.write_keys(layer).ok_or("missing staged index keys")?,
                            )?,
                            1e-5f32.into(),
                        ],
                    )?;
                    if let Some(dest) = plan.write_pooled(layer) {
                        let past = plan.past().len();
                        let complete = (past + r) / GROUP - past / GROUP;
                        let phases = if let Some(base) = preuploaded_base
                            && fast.has_text_frequencies_meta()
                            && self.phase_cache.is_none()
                        {
                            let meta = self.batch_meta.as_ref().unwrap();
                            self.phases_meta_uncached(
                                dev,
                                true,
                                meta.pool_start_arg(base, slot_idx)?,
                                GROUP as i32,
                                complete,
                            )?
                        } else {
                            self.phases(
                                dev,
                                true,
                                plan.pool_start().absolute,
                                GROUP as i32,
                                complete,
                            )?
                        };
                        let keys_arg = dev.cache_arg(
                            plan.pool_input(layer)
                                .ok_or("missing completed token keys")?,
                        )?;
                        fast.index_pool_fast(
                            &dev.stream,
                            keys_arg,
                            dev.f32(&index("key_value_projection.weight"), &[128, 128])?
                                .as_arg(),
                            dev.f32(&index("key_gate_projection.weight"), &[128, 128])?
                                .as_arg(),
                            dev.f32(&index("intra_group_ape"), &[4, 128])?.as_arg(),
                            dev.f32(&index("key_norm.weight"), &[128])?.as_arg(),
                            phases[0].as_arg(),
                            phases[1].as_arg(),
                            dev.cache_arg(dest)?,
                            complete,
                            1e-5f32,
                        )?;
                    }
                    if is_dfly_layer && (!plan.is_verification() || r > 1) {
                        let sel = plan
                            .write_selection_at(layer, off)
                            .ok_or("missing staged selection")?;
                        let past = plan.past().len();
                        let total_groups = (past + r) / GROUP;
                        fast.index_select(
                            &dev.stream,
                            0u64.into(),
                            dev.cache_arg(sel)?,
                            past,
                            total_groups,
                            SELECTED_GROUPS,
                            r,
                        )?;
                    }
                    if let Some(ids) = ids {
                        let group_ids = plan
                            .write_selection_at(layer, off)
                            .ok_or("missing staged selection")?;
                        slot_meta.push((physical.kv, stride, Some(ids), Some(group_ids)));
                    }
                    off += r;
                }
            } else {
                let mut off = 0usize;
                for plan in plans {
                    let r = plan.rows().len();
                    let ids = self.page_ids(dev, plan)?;
                    let x_view = x.view(off * 3072, r * 3072).map_err(cuda)?;
                    let query_phases =
                        self.phases(dev, true, plan.rows()[0].position.absolute, 1, r)?;
                    dev.stream
                        .copy_device_range(
                            &self.expanded,
                            off * Q_RANK,
                            &self.residual,
                            0,
                            r * Q_RANK,
                        )
                        .map_err(cuda)?;
                    let group_ids = self.index(
                        dev,
                        layer,
                        physical,
                        plan,
                        &x_view,
                        &name,
                        ids,
                        false,
                        false,
                        &query_phases,
                        off,
                        None,
                    )?;
                    if !can_batch_short {
                        slot_meta.push((physical.kv, stride, Some(ids), Some(group_ids)));
                    }
                    off += r;
                }
            }
            stride
        } else {
            if !can_batch_short {
                for plan in plans {
                    let ring = plan.past().swa_ring(layer).ok_or("missing SWA ring")?;
                    slot_meta.push((ring, 0, None, None));
                }
            }
            0i32
        };

        // 4. Shared linear_gate across all slots into self.scratch.
        dev.linear_rows(
            &format!("{name}.linear_gate"),
            x,
            &self.scratch,
            total_rows,
            heads * WIDTH,
            3072,
        )?;

        // 5. Hoisted absorb_q + per-slot absorbed MLA core + hoisted project_v_gated.
        // Hoisting absorb_q and project_v_gated out of the per-slot loop reads W_UK and W_UV
        // once across all slots in L2 instead of B times from HBM.
        let kv_b = dev.bf16(&format!("{name}.kv_b_proj.weight"), &[heads * EXPANDED, 512])?;
        let sinks = dev.f32(&format!("{name}.learnable_sink_param"), &[heads])?;
        if can_hoist_absorb {
            let q_all = self.q.view(0, total_rows * heads * WIDTH).map_err(cuda)?;
            let gate_all = self
                .scratch
                .view(0, total_rows * heads * WIDTH)
                .map_err(cuda)?;
            fast.absorb_q(&dev.stream, &q_all, kv_b, total_rows, heads)?;
            if can_batch_short {
                let b = plans.len();
                let base = preuploaded_base.expect("checked preuploaded_base");
                let meta = self.batch_meta.as_ref().unwrap();
                if fast.has_w15_q1h32_batch_split_meta() && heads.is_multiple_of(32) {
                    fast.absorbed_mla_q1h32_batch_split_meta(
                        &dev.stream,
                        &q_all,
                        meta.kv_arg(base)?,
                        if indexed { meta.page_arg(base)? } else { 0u64.into() },
                        meta.chunk_arg(base)?,
                        if indexed { meta.group_arg(base)? } else { 0u64.into() },
                        sinks,
                        meta.past_arg(base)?,
                        meta.row_off_arg(base)?,
                        meta.row_cnt_arg(base)?,
                        total_rows,
                        heads,
                        if indexed { 0 } else { WINDOW },
                        if indexed { SELECTED_GROUPS } else { 0 },
                        stride_common,
                        b,
                    )?;
                } else {
                    fast.absorbed_mla_short_batch(
                        &dev.stream,
                        &q_all,
                        meta.kv_arg(base)?,
                        if indexed { meta.page_arg(base)? } else { 0u64.into() },
                        meta.chunk_arg(base)?,
                        if indexed { meta.group_arg(base)? } else { 0u64.into() },
                        sinks,
                        meta.past_arg(base)?,
                        meta.row_off_arg(base)?,
                        meta.row_cnt_arg(base)?,
                        max_rows_per_slot,
                        heads,
                        if indexed { 0 } else { WINDOW },
                        if indexed { SELECTED_GROUPS } else { 0 },
                        stride_common,
                        b,
                    )?;
                }
            } else {
                let mut off = 0usize;
                for (plan, (history, stride, pages, selected)) in plans.iter().zip(slot_meta) {
                    let r = plan.rows().len();
                    let past = plan.past().len();
                    let staged = plan.write_kv(layer).ok_or("invalid attention layer")?;
                    let q_view = self
                        .q
                        .view(off * heads * WIDTH, r * heads * WIDTH)
                        .map_err(cuda)?;
                    let pages_arg: KernelArg<'ctx, '_> = match pages {
                        Some(p) => dev.cache_arg(p)?,
                        None => 0u64.into(),
                    };
                    let groups_arg: KernelArg<'ctx, '_> = match selected {
                        Some(s) => dev.cache_arg(s)?,
                        None => 0u64.into(),
                    };
                    fast.absorbed_mla_core_at(
                        &dev.stream,
                        &q_view,
                        off,
                        dev.cache_arg(history)?,
                        pages_arg,
                        dev.cache_arg(staged)?,
                        groups_arg,
                        sinks,
                        r,
                        heads,
                        past,
                        if indexed { 0 } else { WINDOW },
                        if indexed { SELECTED_GROUPS } else { 0 },
                        stride,
                    )?;
                    off += r;
                }
            }
            fast.project_v_gated(&dev.stream, kv_b, &gate_all, &q_all, total_rows, heads)?;
        } else {
            let mut off = 0usize;
            for (plan, (history, stride, pages, selected)) in plans.iter().zip(slot_meta) {
                let r = plan.rows().len();
                let past = plan.past().len();
                let staged = plan.write_kv(layer).ok_or("invalid attention layer")?;
                let q_view = self
                    .q
                    .view(off * heads * WIDTH, r * heads * WIDTH)
                    .map_err(cuda)?;
                let gate_view = self
                    .scratch
                    .view(off * heads * WIDTH, r * heads * WIDTH)
                    .map_err(cuda)?;
                let pages_arg: KernelArg<'ctx, '_> = match pages {
                    Some(p) => dev.cache_arg(p)?,
                    None => 0u64.into(),
                };
                let groups_arg: KernelArg<'ctx, '_> = match selected {
                    Some(s) => dev.cache_arg(s)?,
                    None => 0u64.into(),
                };
                if r <= super::fast_decode::ABSORB_MAX_ROWS {
                    fast.absorbed_mla(
                        &dev.stream,
                        &q_view,
                        kv_b,
                        dev.cache_arg(history)?,
                        pages_arg,
                        dev.cache_arg(staged)?,
                        groups_arg,
                        sinks,
                        &gate_view,
                        &q_view,
                        r,
                        heads,
                        past,
                        if indexed { 0 } else { WINDOW },
                        if indexed { SELECTED_GROUPS } else { 0 },
                        stride,
                    )?;
                } else {
                    fast.prefill_mla_tc(
                        &dev.stream,
                        &dev.blas,
                        &dev.workspace,
                        &self.expanded,
                        &q_view,
                        kv_b,
                        dev.cache_arg(history)?,
                        pages_arg,
                        dev.cache_arg(staged)?,
                        groups_arg,
                        sinks,
                        &gate_view,
                        &q_view,
                        r,
                        heads,
                        past,
                        if indexed { 0 } else { WINDOW },
                        if indexed { SELECTED_GROUPS } else { 0 },
                        stride,
                    )?;
                }
                off += r;
            }
        }

        // 6. Shared o_proj across all slots.
        dev.linear_rows(
            &format!("{name}.o_proj"),
            &self.q,
            out,
            total_rows,
            3072,
            heads * WIDTH,
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn phase_cache_uses_absolute_bank_rows_without_crossing_plane_boundaries() {
        use super::{DevicePhases, PHASE_PAIRS};
        use crate::cuda::{Context, ffi::mock};

        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let positions = 1_048_576;
        let data = ctx.allocate::<f32>(4 * positions * PHASE_PAIRS).unwrap();
        let start = data.raw_address();
        let cache = DevicePhases { data, positions };
        for (indexed, plane) in [(true, 0), (false, 2)] {
            let [cosine, sine] = cache.view(indexed, positions - 3, 1, 3).unwrap();
            let address = |p| start + ((p * positions + positions - 3) * PHASE_PAIRS * 4) as u64;
            assert_eq!(cosine.raw_address(), address(plane));
            assert_eq!(sine.raw_address(), address(plane + 1));
            assert_eq!(cosine.len(), 3 * PHASE_PAIRS);
            assert!(cache.view(indexed, positions, 1, 1).is_err());
        }
        let [cosine, sine] = cache.view(true, positions - 9, 4, 3).unwrap();
        assert_eq!(cosine.len(), 9 * PHASE_PAIRS);
        assert_eq!(sine.len(), 9 * PHASE_PAIRS);
        assert!(cache.view(true, positions - 8, 4, 3).is_err());
    }

    use super::*;
    use crate::cuda::{Context, LaunchConfig, ffi::mock};
    use crate::executor::{
        grid::GridVariables,
        manifest::{KernelManifest, verify_cubins},
    };
    use std::path::Path;

    #[test]
    fn bounded_workspace_and_partial_groups() {
        assert_eq!(Attention::workspace_bytes(1).unwrap(), 61_079_808 + 67_840);
        assert!(Attention::workspace_bytes(0).is_err());
        assert!(Attention::workspace_bytes(usize::MAX).is_err());
        let counts: Vec<_> = (2046..2054).map(|p| visible_tokens(true, p)).collect();
        assert_eq!(counts, [2047, 2048, 2045, 2046, 2047, 2048, 2045, 2046]);
        assert_eq!(visible_tokens(false, 0), 1);
        assert_eq!(visible_tokens(false, 513), 512);
    }

    #[test]
    #[ignore = "set HY4_MLA_PACK to the offline-built MLA/IndexPool pack"]
    fn mock_driver_loads_and_launches_all_compiled_symbols() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let root = std::env::var_os("HY4_MLA_PACK").expect("expected HY4_MLA_PACK");
        let path = Path::new(&root);
        let pack = KernelManifest::read_native(path, "mla").unwrap();
        let images = verify_cubins(path, &pack.kernels).unwrap();
        assert_eq!(pack.kernels.len(), 16);
        let dummy = ctx.allocate::<u8>(512).unwrap();
        for entry in &pack.kernels {
            let module = ctx.load_module(&images[&entry.cubin].0).unwrap();
            let f = module.get_function(&entry.entry_symbol).unwrap();
            let args: Vec<_> = entry
                .arguments
                .iter()
                .map(|a| match a.argument_type.as_str() {
                    "i32" => 1i32.into(),
                    "fp32" => 1.0f32.into(),
                    s if s.starts_with('*') => dummy.as_arg(),
                    s => panic!("unsupported HY4 argument {s}"),
                })
                .collect();
            let grid = entry
                .grid
                .evaluate(GridVariables { m: 2, b: 3, n: 1 })
                .unwrap();
            assert_eq!(grid, [2, 3, 1]);
            assert_eq!((entry.num_warps, entry.shared_memory_bytes), (4, 0));
            stream
                .launch(&f, LaunchConfig::new(grid, [128, 1, 1], 0), &args)
                .unwrap();
            stream.synchronize().unwrap();
        }
        let calls = mock::launches();
        for (launch, entry) in calls.iter().zip(&pack.kernels) {
            assert_eq!(launch.name, entry.entry_symbol);
            assert_eq!(launch.grid, [2, 3, 1]);
            assert_eq!(launch.block, [128, 1, 1]);
        }
        assert_eq!(calls.len(), pack.kernels.len());
    }

    #[test]
    #[ignore = "set HY4_MLA_FIDELITY_PACK to the offline-built ordered pack"]
    fn ordered_manifest_matches_the_registered_driver_abi() {
        let root =
            std::env::var_os("HY4_MLA_FIDELITY_PACK").expect("expected HY4_MLA_FIDELITY_PACK");
        let path = Path::new(&root);
        let pack = KernelManifest::read_native(path, "mla_fidelity").unwrap();
        let images = verify_cubins(path, &pack.kernels).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(pack.kernels.len(), FIDELITY_ABI.len());
        for &(name, signature) in FIDELITY_ABI {
            let entry = pack
                .kernels
                .iter()
                .find(|k| k.entry_symbol == name)
                .unwrap();
            let actual = entry
                .arguments
                .iter()
                .map(|a| format!("{}:{}", a.name, a.argument_type))
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(actual, signature);
            assert_eq!((entry.num_warps, entry.shared_memory_bytes), (4, 0));
            assert_eq!(
                entry
                    .grid
                    .evaluate(GridVariables { m: 7, b: 3, n: 1 })
                    .unwrap(),
                [7, 3, 1]
            );
        }
    }

    #[test]
    fn fast_expanded_workspace_scales_to_2048_with_zero_extra_bytes_at_512() {
        assert_eq!(expanded_elements(512, true), 2 * 64 * 512 * 512);
        assert_eq!(expanded_elements(1024, true), 2 * 64 * 1024 * 512);
        assert_eq!(expanded_elements(2048, true), 2 * 64 * 2048 * 512);
        assert_eq!(expanded_elements(4096, true), 2 * 64 * 2048 * 512);
        assert_eq!(expanded_elements(2048, false), MAX_VISIBLE * 32 * EXPANDED);
        let b512 = Attention::workspace_bytes_for(512, true).unwrap();
        let b1024 = Attention::workspace_bytes_for(1024, true).unwrap();
        assert!(b1024 > b512);
    }
}
