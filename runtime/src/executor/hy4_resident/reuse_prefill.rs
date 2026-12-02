//! Bounded ordered multirow attention using the rank's normal MLA workspace.
use super::{RankDevice, prefill};
use crate::cuda::DeviceBuffer;
use crate::hy4_cache::{KV_BYTES, PAGE, Span, TargetPlan};

pub const REUSE_PREFILL_MANIFEST_SHA256: &str =
    "1ace654eaab63b93b853e44ec9e7e39cb1ac87e709f47fc3958e7b137f530ff6";
pub const REUSE_PREFILL_CUBIN_SHA256: &str =
    "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d";
pub(super) const PACK: &str = "prefill_reuse_kv";
pub(super) const ABI: &[(&str, &str)] = &[
    ("hy4_reuse_positions", "selected:*i32 map:*i32 past:i32 first_query:i32 count:i32 capacity:i32 row_stride:i32"),
    ("hy4_reuse_project", "old:*bf16 pages:*i32 staged:*bf16 weights:*bf16 map:*i32 expanded:*bf16 past:i32 context:i32 page_stride:i32 capacity:i32 head_start:i32"),
    ("hy4_reuse_consume", "query:*bf16 old:*bf16 pages:*i32 staged:*bf16 map:*i32 expanded:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 context:i32 page_stride:i32 capacity:i32 row_stride:i32 first_query:i32 head_start:i32 heads:i32"),
];

#[allow(clippy::too_many_arguments)]
pub(super) fn attention<'c>(
    dev: &RankDevice<'c>, plan: &TargetPlan<'_>, layer: usize,
    q: &DeviceBuffer<'c, u16>, gate: &DeviceBuffer<'c, u16>, weights: &DeviceBuffer<'c, u16>,
    sinks: &DeviceBuffer<'c, f32>, indexed: Option<(Span, Span)>,
    map: &DeviceBuffer<'c, u16>, expanded: &DeviceBuffer<'c, u16>,
) -> Result<(), String> {
    let (past, rows) = prefill::dimensions(dev, plan)?;
    let context = past + rows;
    let heads = if indexed.is_some() { 32 } else { 64 };
    if rows < 2 || plan.is_verification() || q.len() < rows * heads * 256 || gate.len() < rows * heads * 256
        || weights.len() != heads * 448 * 512 || sinks.len() != heads {
        return Err("invalid multirow Hy4 KV reuse query, gate, projection or sink geometry".into());
    }
    let (old, pages, selected, page_stride) = match (indexed, dev.layout.indexed_pages(layer)) {
        (Some((pages, ids)), Some(physical)) if plan.write_selection(layer) == Some(ids) => {
            prefill::check_pages(dev, plan, pages)?;
            (dev.cache_arg(physical.kv)?, dev.cache_arg(pages)?, dev.cache_arg(ids)?,
             prefill::stride(physical.kv_stride, KV_BYTES, PAGE)?)
        }
        (None, None) => (dev.cache_arg(plan.past().swa_ring(layer).ok_or("missing sliding ring")?)?,
                         0u64.into(), 0u64.into(), 0),
        _ => return Err("KV reuse needs the ticket's layer and per-query selection".into()),
    };
    let staged = dev.cache_arg(plan.write_kv(layer).ok_or("missing staged Hy4 MLA rows")?)?;
    for first in (0..rows).step_by(32) {
        let count = (rows - first).min(32);
        let end = past + first + count;
        let stride = end.min(if heads == 32 { 2048 } else { 512 });
        let capacity = end.min(if heads == 32 { count * 2048 } else { 511 + count });
        let head_batch = heads.min((2048 * 32) / capacity);
        // Two BF16 words per i32. Read and write only the active prefix of each buffer.
        if head_batch == 0 || map.len() < 2 * (1 + capacity + count * stride)
            || expanded.len() < capacity * head_batch * 448 {
            return Err("Hy4 reuse map or projected head stripe exceeds rank workspace".into());
        }
        dev.launch("hy4_reuse_positions", [1, 1, 1], &[
            selected.clone(), map.as_arg(), (past as i32).into(), (first as i32).into(),
            (count as i32).into(), (capacity as i32).into(), (stride as i32).into(),
        ])?;
        for h0 in (0..heads).step_by(head_batch) {
            let stripe = (heads - h0).min(head_batch) as u32;
            dev.launch("hy4_reuse_project", [capacity.div_ceil(16) as u32, stripe, 7], &[
                old.clone(), pages.clone(), staged.clone(), weights.as_arg(), map.as_arg(), expanded.as_arg(),
                (past as i32).into(), (context as i32).into(), page_stride.into(),
                (capacity as i32).into(), (h0 as i32).into(),
            ])?;
            dev.launch("hy4_reuse_consume", [count as u32, stripe, 1], &[
                q.as_arg(), old.clone(), pages.clone(), staged.clone(), map.as_arg(), expanded.as_arg(),
                sinks.as_arg(), gate.as_arg(), q.as_arg(), (past as i32).into(), (context as i32).into(),
                page_stride.into(), (capacity as i32).into(), (stride as i32).into(),
                (first as i32).into(), (h0 as i32).into(), (heads as i32).into(),
            ])?;
        }
    }
    Ok(())
}
