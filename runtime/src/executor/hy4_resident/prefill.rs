//! Optional multi-query SM80 path over the cache store's immutable ticket.
use super::{RankDevice, index_scores};
use crate::cuda::DeviceBuffer;
use crate::executor::manifest::KernelManifest;
use crate::hy4_cache::{Buffer, GROUP, INDEX_BYTES, KV_BYTES, PAGE, Span, TargetPlan};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const ORDERED_PREFILL_MANIFEST_SHA256: &str =
    "47afb7a6eaf8cb9b4c72a85e3042271fc1056ba32374b11860109ed5e2161771";
pub const ORDERED_PREFILL_CUBIN_SHA256: &str =
    "d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f";
pub(super) const ORDERED_PACK: &str = "prefill_faithful";

/// The original tiled and ordered releases export the same three ABIs.
/// Authenticate the bytes passed to the parser; its image digests are verified before load.
pub(super) fn pinned_manifest(dir: &Path, expected: &str) -> Result<KernelManifest, String> {
    let path = dir.join("manifest.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let hash: String = Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if hash != expected {
        return Err(format!(
            "{} SHA-256 {hash}, expected {expected}",
            path.display()
        ));
    }
    KernelManifest::parse_any(&text).map_err(super::device::err)
}

const SWA: &str = "hy4_prefill_swa";
const DSA: &str = "hy4_prefill_dsa";
pub(super) const ABI: &[(&str, &str)] = &[
    (
        index_scores::W8,
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 rows:i32 groups:i32 page_stride_groups:i32",
    ),
    (
        SWA,
        "query:*bf16 old:*bf16 staged:*bf16 kv_b:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 rows:i32",
    ),
    (
        DSA,
        "query:*bf16 old:*bf16 pages:*i32 staged:*bf16 selected:*i32 kv_b:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 rows:i32 page_stride_rows:i32",
    ),
];

pub(super) fn dimensions(dev: &RankDevice<'_>, plan: &TargetPlan<'_>) -> Result<(usize, usize), String> {
    let rows = plan.rows().len();
    let past = plan.past().len();
    if plan.layout() != &dev.layout
        || rows == 0
        || rows > dev.layout.max_stage_rows()
        || past
            .checked_add(rows)
            .is_none_or(|n| n > dev.layout.context() || n > 1_048_576)
    {
        return Err("invalid Hy4 prefill ticket or context length".into());
    }
    Ok((past, rows))
}

pub(super) fn check_pages(dev: &RankDevice<'_>, plan: &TargetPlan<'_>, pages: Span) -> Result<(), String> {
    let count = plan.past().len().div_ceil(PAGE).max(1);
    let expected = dev
        .layout
        .span(dev.rank, Buffer::PageIds, plan.slot_index(), 0, 0, count);
    if Some(pages) != expected {
        return Err("Hy4 prefill page table differs from the ticket's logical page range".into());
    }
    Ok(())
}

pub(super) fn stride(bytes: u64, row_bytes: usize, minimum: usize) -> Result<i32, String> {
    let rows = bytes / row_bytes as u64;
    if !bytes.is_multiple_of(row_bytes as u64) || rows < minimum as u64 {
        return Err("invalid Hy4 physical page stride".into());
    }
    i32::try_from(rows).map_err(|_| "Hy4 physical page stride exceeds i32".into())
}

pub(super) fn index_scores<'c>(
    dev: &RankDevice<'c>,
    plan: &TargetPlan<'_>,
    layer: usize,
    pages: Span,
    query: &DeviceBuffer<'c, u16>,
    head_weights: &DeviceBuffer<'c, u16>,
    output: Span,
) -> Result<(), String> {
    let (past, rows) = dimensions(dev, plan)?;
    let groups = (past + rows) / GROUP;
    let physical = dev
        .layout
        .indexed_pages(layer)
        .ok_or("prefill scores need an indexed layer")?;
    check_pages(dev, plan, pages)?;
    if groups == 0
        || query.len() < rows * 16 * 128
        || head_weights.len() < rows * 16
        || Some(output) != plan.index_scores(layer)
        || output.bytes < rows as u64 * groups as u64 * 4
    {
        return Err("invalid Hy4 prefill index score buffer or empty group range".into());
    }
    let fresh = plan.write_pooled(layer);
    let stride = stride(physical.pooled_stride, INDEX_BYTES, PAGE / GROUP)?;
    let args = [
        query.as_arg(),
        head_weights.as_arg(),
        dev.cache_arg(physical.pooled)?,
        dev.cache_arg(pages)?,
        match fresh {
            Some(span) => dev.cache_arg(span)?,
            None => 0u64.into(),
        },
        dev.cache_arg(output)?,
        (past as i32).into(),
        (rows as i32).into(),
        (groups as i32).into(),
        stride.into(),
    ];
    let prefill = !plan.is_verification() && !dev.independent_q1() && dev.fidelity();
    let candidate = dev.index_scores.as_ref().filter(|_| {
        prefill
            && index_scores::eligible(dev.rank, past, rows, groups, stride)
            && fresh.is_some_and(|s| s.bytes == ((groups - past / GROUP) * INDEX_BYTES) as u64)
    });
    if let Some(candidate) = candidate {
        candidate.launch(&dev.stream, rows, groups, &args)?;
    } else {
        dev.launch(index_scores::W8, [rows.div_ceil(4) as u32, groups.div_ceil(16) as u32, 1], &args)?;
    }
    if prefill {
        let mut counts = dev.score_dispatches.get();
        if candidate.is_some() {
            counts.candidate += 1;
        } else {
            counts.w8 += 1;
        }
        dev.score_dispatches.set(counts);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention<'c>(
    dev: &RankDevice<'c>,
    plan: &TargetPlan<'_>,
    layer: usize,
    q: &DeviceBuffer<'c, u16>,
    gate: &DeviceBuffer<'c, u16>,
    kv_b: &DeviceBuffer<'c, u16>,
    sinks: &DeviceBuffer<'c, f32>,
    indexed: Option<(Span, Span)>,
) -> Result<(), String> {
    let (past, rows) = dimensions(dev, plan)?;
    let staged = dev.cache_arg(plan.write_kv(layer).ok_or("missing staged Hy4 MLA rows")?)?;
    let heads = if indexed.is_some() { 32 } else { 64 };
    if q.len() < rows * heads * 256
        || gate.len() < rows * heads * 256
        || kv_b.len() != heads * 448 * 512
        || sinks.len() != heads
    {
        return Err("Hy4 prefill query, gate, sink or KV expansion shape mismatch".into());
    }
    let grid = [rows.div_ceil(16) as u32, heads as u32, 1];
    match (indexed, dev.layout.indexed_pages(layer)) {
        (Some((pages, selected)), Some(physical)) => {
            check_pages(dev, plan, pages)?;
            if plan.write_selection(layer) != Some(selected) {
                return Err("Hy4 prefill needs this layer's per-query selection".into());
            }
            dev.launch(
                DSA,
                grid,
                &[
                    q.as_arg(),
                    dev.cache_arg(physical.kv)?,
                    dev.cache_arg(pages)?,
                    staged,
                    dev.cache_arg(selected)?,
                    kv_b.as_arg(),
                    sinks.as_arg(),
                    gate.as_arg(),
                    q.as_arg(),
                    (past as i32).into(),
                    (rows as i32).into(),
                    stride(physical.kv_stride, KV_BYTES, PAGE)?.into(),
                ],
            )
        }
        (None, None) => {
            let ring = plan
                .past()
                .swa_ring(layer)
                .ok_or("missing Hy4 sliding ring")?;
            dev.launch(
                SWA,
                grid,
                &[
                    q.as_arg(),
                    dev.cache_arg(ring)?,
                    staged,
                    kv_b.as_arg(),
                    sinks.as_arg(),
                    gate.as_arg(),
                    q.as_arg(),
                    (past as i32).into(),
                    (rows as i32).into(),
                ],
            )
        }
        _ => Err("Hy4 prefill layer and selected-set mode disagree".into()),
    }
}
