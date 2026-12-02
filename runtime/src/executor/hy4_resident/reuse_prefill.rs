//! Bounded ordered multirow attention using the rank's normal MLA workspace.
use super::{RankDevice, prefill};
use super::device::read_pinned;
use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig};
use crate::hy4_cache::{KV_BYTES, PAGE, Span, TargetPlan};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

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

const CYCLIC32: &str = "hy4_reuse_project_cyclic32";
const CYCLIC32_MANIFEST: &str = "0e46577ff789982a68744eb426671bc99a6158e14b117d5e070f75c42b67f00e";
const CYCLIC32_CUBIN: &str = "593c9f64761717fd3e4c2b3c0bf03bb2f28b38dbc234cf9b9759a75078686945";
const CYCLIC32_COMPONENT_LOG: &str = "071e608e1b79fe153752d26f25c26c663370d65c7a8e0a457cdc91b62c8230bc";
const CYCLIC32_GEOMETRY: [(usize, usize, usize); 2] = [(13952, 48, 32), (13952, 64, 32)];

const PACKED: &str = "hy4_reuse_consume_packed";
const PACKED_MANIFEST: &str = "16e960b4c1e363599087a804a7e6d9be34721a643453b41c11117891349b087f";
const PACKED_CUBIN: &str = "c642a4f1add3e76af71ac5b907f2b2198abd0d1e1b00e5853ebd62c33be9572f";
const PACKED_COMPONENT_LOG: &str = "729e9277a54e3a455034e32b3e0d0ec5f3a32ad7c35eacb2a0cac0216d13ee10";
const PACKED_HANDBACK: &str = "b1a2b50747e7bc8abfc87f9f99c9d2ef148f07a27428fef9600909418d1d2f97";
const PACKED_TICKETS: [(usize, usize); 2] = [(8128, 64), (13952, 48)];
const PACKED_CARDS: [&str; 2] = ["a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8"];
const PACKED_QUALIFICATION: &str = "hy4-packed-consumer-14k-qualification/v1";

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PackedGeometry {
    past: usize,
    rows: usize,
    heads: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedQualification {
    schema: String,
    physical_component_passed: bool,
    card_uuids: [String; 2],
    control_cubin_sha256: String,
    candidate_cubin_sha256: String,
    archive_log_sha256s: Vec<String>,
    geometry: Vec<PackedGeometry>,
}

fn sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ReuseDispatches {
    pub cyclic32: usize,
    pub packed_consumer: usize,
}

pub(crate) struct PackedConsumerSource {
    image: Vec<u8>,
    geometry: Vec<PackedGeometry>,
    qualification: Option<String>,
}

pub(super) struct PackedConsumer<'c> {
    function: Function<'c>,
    geometry: Vec<PackedGeometry>,
}

impl PackedConsumerSource {
    pub(crate) fn open(dir: &Path, qualification: Option<&str>) -> Result<Self, String> {
        read_pinned(dir, "manifest.json", PACKED_MANIFEST, "Hy4 packed consumer")?;
        let image = read_pinned(dir, "packed.cubin", PACKED_CUBIN, "Hy4 packed consumer")?;
        let mut geometry: Vec<_> = PACKED_TICKETS.into_iter()
            .map(|(past, rows)| PackedGeometry { past, rows, heads: vec![32, 64] }).collect();
        if let Some(pin) = qualification {
            if !sha256_hex(pin) {
                return Err("Hy4 packed consumer qualification requires a lowercase SHA-256".into());
            }
            let bytes = read_pinned(dir, "qualification.json", pin, "Hy4 packed consumer")?;
            let receipt: PackedQualification = serde_json::from_slice(&bytes)
                .map_err(|e| format!("Hy4 packed consumer qualification: {e}"))?;
            if receipt.schema != PACKED_QUALIFICATION || !receipt.physical_component_passed
                || receipt.card_uuids != PACKED_CARDS || receipt.control_cubin_sha256 != REUSE_PREFILL_CUBIN_SHA256
                || receipt.candidate_cubin_sha256 != PACKED_CUBIN || receipt.archive_log_sha256s.is_empty()
                || !receipt.archive_log_sha256s.iter().all(|sha| sha256_hex(sha))
                || !receipt.archive_log_sha256s.windows(2).all(|p| p[0] < p[1])
                || receipt.geometry.is_empty()
                || !receipt.geometry.windows(2).all(|p| p[0].past < p[1].past)
                || !receipt.geometry.iter().all(|g| g.rows == 64 && g.past < 13952 && g.past % 64 == 0
                    && !PACKED_TICKETS.contains(&(g.past, g.rows))
                    && matches!(&g.heads[..], [32] | [64] | [32, 64]))
            {
                return Err("invalid Hy4 packed consumer two-card qualification".into());
            }
            geometry.extend(receipt.geometry);
            geometry.sort_unstable_by_key(|g| (g.past, g.rows));
        }
        Ok(Self { image, geometry, qualification: qualification.map(str::to_owned) })
    }

    pub(crate) fn identity(&self) -> Value {
        let mut identity = json!({
            "abi": "hy4-reuse-consume-packed/v1", "architecture": "sm_80", "entry": PACKED,
            "scope": "ordinary_w12_prefill",
            "manifest_sha256": PACKED_MANIFEST, "cubin_sha256": PACKED_CUBIN,
            "component_log_sha256": PACKED_COMPONENT_LOG, "handback_sha256": PACKED_HANDBACK,
            "control_manifest_sha256": REUSE_PREFILL_MANIFEST_SHA256,
            "control_cubin_sha256": REUSE_PREFILL_CUBIN_SHA256,
            "geometry": self.geometry,
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        });
        if let Some(pin) = &self.qualification {
            identity["qualification_sha256"] = json!(pin);
        }
        identity
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<PackedConsumer<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!("Hy4 packed consumer requires SM80 on device {}", info.ordinal));
        }
        let err = |e| format!("Hy4 packed consumer on device {}: {e}", info.ordinal);
        let function = ctx.load_module(&self.image).map_err(err)?.get_function(PACKED).map_err(err)?;
        let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
        if threads < 128 || (sm, shared, local, regs) != (80, 29784, 0, 30) {
            return Err(format!("Hy4 packed consumer attributes differ on device {}", info.ordinal));
        }
        Ok(PackedConsumer { function, geometry: self.geometry.clone() })
    }
}

pub(crate) struct Cyclic32Source(Vec<u8>);

impl Cyclic32Source {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        read_pinned(dir, "manifest.json", CYCLIC32_MANIFEST, "Hy4 cyclic32")?;
        Ok(Self(read_pinned(dir, "cyclic32-593c9f64761717fd.cubin", CYCLIC32_CUBIN, "Hy4 cyclic32")?))
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": "hy4-reuse-project-cyclic32/v1", "architecture": "sm_80",
            "entry": CYCLIC32, "scope": "ordinary_indexed_prefill",
            "manifest_sha256": CYCLIC32_MANIFEST, "cubin_sha256": CYCLIC32_CUBIN,
            "component_log_sha256": CYCLIC32_COMPONENT_LOG,
            "control_manifest_sha256": REUSE_PREFILL_MANIFEST_SHA256,
            "control_cubin_sha256": REUSE_PREFILL_CUBIN_SHA256,
            "geometry": CYCLIC32_GEOMETRY.map(|(past, rows, heads)| json!({"past":past, "rows":rows, "heads":heads})),
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<Function<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!("Hy4 cyclic32 requires SM80 on device {}", info.ordinal));
        }
        let err = |e| format!("Hy4 cyclic32 on device {}: {e}", info.ordinal);
        let function = ctx.load_module(&self.0).map_err(err)?.get_function(CYCLIC32).map_err(err)?;
        let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
        if threads < 128 || (sm, shared, local, regs) != (80, 12544, 0, 64) {
            return Err(format!("Hy4 cyclic32 attributes differ on device {}", info.ordinal));
        }
        Ok(function)
    }
}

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
    // The map's live union length is device-owned. Gate on the complete ticket geometry.
    let cyclic32 = dev.cyclic32.as_ref().filter(|_| CYCLIC32_GEOMETRY.contains(&(past, rows, heads)));
    let packed = dev.packed_consumer.as_ref().and_then(|candidate| {
        let i = candidate.geometry.binary_search_by_key(&(past, rows), |g| (g.past, g.rows)).ok()?;
        let observed_pitch = heads == 64 || page_stride == [7, 5][dev.rank] * PAGE as i32;
        (candidate.geometry[i].heads.contains(&heads)
            && (PACKED_TICKETS.contains(&(past, rows)) || (dev.layout.split().layer() == 22 && observed_pitch)))
            .then_some(&candidate.function)
    });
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
            let args = [
                old.clone(), pages.clone(), staged.clone(), weights.as_arg(), map.as_arg(), expanded.as_arg(),
                (past as i32).into(), (context as i32).into(), page_stride.into(),
                (capacity as i32).into(), (h0 as i32).into(),
            ];
            if let Some(function) = cyclic32 {
                let grid = [capacity.div_ceil(32).min(192) as u32, stripe, 7];
                dev.stream.launch(function, LaunchConfig::new(grid, [128, 1, 1], 0), &args)
                    .map_err(|e| format!("{CYCLIC32}: {e}"))?;
                let mut calls = dev.reuse_dispatches.get();
                calls.cyclic32 += 1;
                dev.reuse_dispatches.set(calls);
            } else {
                dev.launch("hy4_reuse_project", [capacity.div_ceil(16) as u32, stripe, 7], &args)?;
            }
            let grid = [count as u32, stripe, 1];
            let args = [
                q.as_arg(), old.clone(), pages.clone(), staged.clone(), map.as_arg(), expanded.as_arg(),
                sinks.as_arg(), gate.as_arg(), q.as_arg(), (past as i32).into(), (context as i32).into(),
                page_stride.into(), (capacity as i32).into(), (stride as i32).into(),
                (first as i32).into(), (h0 as i32).into(), (heads as i32).into(),
            ];
            if let Some(function) = packed {
                dev.stream.launch(function, LaunchConfig::new(grid, [128, 1, 1], 0), &args)
                    .map_err(|e| format!("{PACKED}: {e}"))?;
                let mut calls = dev.reuse_dispatches.get();
                calls.packed_consumer += 1;
                dev.reuse_dispatches.set(calls);
            } else {
                dev.launch("hy4_reuse_consume", grid, &args)?;
            }
        }
    }
    Ok(())
}
