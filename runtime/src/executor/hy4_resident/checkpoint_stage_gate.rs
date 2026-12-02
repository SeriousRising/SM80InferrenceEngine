//! Replay resident layer failures from exact, independently authenticated incoming streams.
//! HY4_RESIDENT_STAGE_CASE/SHA256 identify the frozen eager stages. ORACLE/SHA256 name
//! their audited original capture. SLICE/SHA256 may be the original full rank manifest.
use super::*;
use crate::cuda::{Blas, Element, Stream, cublaslt, ffi::mock};
use crate::execution_package::{hy4::ReferencePackage, sha256};
use crate::executor::hy4_resident::{
    Input, MappedFile, Rank, direct_q1, prefill, reuse_prefill, tests::stage_mode,
};
use crate::executor::{
    e1::{bf16_to_f32, f32_to_bf16},
    hy4::{CaptureTrust, CheckedCapture, ResidentSplit},
};
use crate::hy4_cache::{CacheIo, CacheLayout, CacheStore, CopyOp, DSA_LAYERS, Decision, WINDOW};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn setting(key: &str) -> Result<String, String> {
    let k = format!("HY4_RESIDENT_{key}");
    env::var(&k).map_err(|e| format!("{k}: {e}"))
}
fn hex(bytes: &[u8]) -> String {
    sha256(bytes)
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn read<'c, T: Element>(
    stream: &Stream<'c>,
    buf: &DeviceBuffer<'c, T>,
    len: usize,
) -> Result<Vec<T>, String> {
    let h = stream.allocate_pinned(len).map_err(err)?;
    stream
        .copy_to_host_range_len(buf, 0, &h, len)
        .map_err(err)?;
    Ok(h.as_slice().map_err(err)?.to_vec())
}
struct OracleHistory {
    has_prefix: bool,
}
impl CacheIo for OracleHistory {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        // Only the probed SWA ring is read. Its authenticated bytes are uploaded below.
        if self.has_prefix || ops.is_empty() {
            Ok(())
        } else {
            Err("unexpected cache copy at a fresh prefix".into())
        }
    }
}

struct Check {
    fields: Value,
    layer: usize,
    count: usize,
    failed: usize,
    first_bf16: Option<String>,
    first_over: Option<String>,
}
impl Check {
    fn data(&self, name: &str, dtype: &str) -> Result<Value, String> {
        let f = &self.fields[name];
        if f["dtype"] != dtype {
            return Err(format!("{name}: expected {dtype} frozen tensor"));
        }
        Ok(f["data"].clone())
    }
    fn words(&self, name: &str) -> Result<Vec<u16>, String> {
        serde_json::from_value(self.data(name, "BF16")?).map_err(err)
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        serde_json::from_value(self.data(name, "F32")?).map_err(err)
    }
    fn compare(
        &mut self,
        name: &str,
        dtype: &str,
        got: &[f32],
        want: &[f32],
        abs_limit: f32,
    ) -> Result<(), String> {
        if got.is_empty() || got.len() != want.len() {
            return Err(format!("{name}: shape differs"));
        }
        let (mut changed, mut over, mut invalid) = (0, 0, 0);
        let (mut max_ulp, mut max_abs) = (0, 0.0f32);
        let (mut first, mut first_over) = (None, None);
        let signed = |x: f32| {
            let w = f32_to_bf16(x);
            let m = i32::from(w & 0x7fff);
            if w >> 15 != 0 { -m } else { m }
        };
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            let difference = (a - b).abs();
            let ulp = signed(a).abs_diff(signed(b));
            if a.to_bits() != b.to_bits() {
                changed += 1;
                first.get_or_insert(i);
            }
            if ulp > 1 {
                over += 1;
                first_over.get_or_insert(i);
            }
            if !a.is_finite() || !b.is_finite() {
                invalid += 1;
            }
            max_ulp = max_ulp.max(ulp);
            max_abs = max_abs.max(difference);
        }
        let failed = invalid > 0
            || if dtype == "BF16" {
                over > 0
            } else if name.starts_with("router.") {
                changed > 0
            } else {
                max_abs > abs_limit
            };
        self.count += 1;
        self.failed += usize::from(failed);
        if dtype == "BF16" && changed > 0 {
            self.first_bf16.get_or_insert_with(|| name.to_owned());
        }
        if dtype == "BF16" && over > 0 {
            self.first_over.get_or_insert_with(|| name.to_owned());
        }
        println!(
            "{}",
            json!({"phase":"resident_layer_stages","layer":self.layer,"stage":name,"dtype":dtype,
            "elements":got.len(),"bit_differences":changed,"over_one_bf16_ulp":over,"nonfinite":invalid,"max_bf16_ulp":max_ulp,
            "max_abs":max_abs,"first_nonidentical":first,"first_over_one":first_over.map(|i|(i,got[i],want[i])),"passed":!failed})
        );
        Ok(())
    }
    fn bf<'c>(
        &mut self,
        name: &str,
        dev: &RankDevice<'c>,
        buf: &DeviceBuffer<'c, u16>,
        count: usize,
    ) -> Result<(), String> {
        let values = read(&dev.stream, buf, count)?;
        let want = self.words(name)?;
        self.compare(
            name,
            "BF16",
            &values.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
            &want.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
            0.0,
        )
    }
    fn fp<'c>(
        &mut self,
        name: &str,
        dev: &RankDevice<'c>,
        buf: &DeviceBuffer<'c, f32>,
        count: usize,
    ) -> Result<(), String> {
        let got = read(&dev.stream, buf, count)?;
        self.compare(name, "F32", &got, &self.floats(name)?, 0.00001)
    }
    fn routing(&mut self, ids: Vec<i32>, weights: Vec<f32>, rows: usize) -> Result<(), String> {
        let original =
            serde_json::from_value::<Vec<i32>>(self.data("router.ids", "I32")?).map_err(err)?;
        let original_weights = self.floats("router.weights")?;
        if original.len() != rows * 16 || original_weights.len() != rows * 16 {
            return Err("invalid top-16 oracle rows".into());
        }
        let mut sorted = Vec::new();
        let mut remapped = Vec::new();
        for (group, probs) in original
            .chunks_exact(16)
            .zip(original_weights.chunks_exact(16))
        {
            let mut pairs: Vec<_> = group.iter().copied().zip(probs.iter().copied()).collect();
            pairs.sort_by_key(|p| p.0);
            if pairs.windows(2).any(|p| p[0].0 == p[1].0)
                || pairs.iter().any(|p| !(0..512).contains(&p.0))
            {
                return Err("bad original trained route".into());
            }
            for (id, w) in pairs {
                sorted.push(id);
                remapped.push(w);
            }
        }
        let pass = ids == sorted;
        self.count += 1;
        self.failed += usize::from(!pass);
        println!(
            "{}",
            json!({"phase":"resident_layer_stages","layer":self.layer,"stage":"router.ids","upstream_topk_order":original,
            "upstream_accumulation_order":sorted,"resident_physical_order":ids,"membership_and_accumulation_order_match":pass})
        );
        self.compare("router.weights", "F32", &weights, &remapped, 0.000001)
    }
}

fn replay(mocked: bool) -> Result<(), String> {
    let raw = fs::read(setting("STAGE_CASE")?).map_err(err)?;
    let digest = setting("STAGE_CASE_SHA256")?;
    if hex(&raw) != digest {
        return Err("frozen per-stage digest differs".into());
    }
    let mut case: Value = serde_json::from_slice(&raw).map_err(err)?;
    let oracle_sha = setting("ORACLE_SHA256")?;
    let oracle = CheckedCapture::open(
        Path::new(&setting("ORACLE")?),
        &oracle_sha,
        CaptureTrust::Audited,
    )?;
    if case["schema"] != "hy4-resident-layer-stages-v1"
        || case["math_version"] != "hy4-serving-v1"
        || case["source_sha256"] != oracle_sha
        || case["weight_evidence_sha256"]
            != oracle.weight_evidence().1.ok_or("no release evidence")?
    {
        return Err("invalid stage fixture or independently authenticated source".into());
    }
    let i = case["layer"].as_u64().ok_or("missing layer")? as usize;
    let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).map_err(err)?;
    let past = case["past"].as_u64().unwrap_or(0) as usize;
    let rows = tokens
        .len()
        .checked_sub(past)
        .ok_or("invalid past extent")?;
    if i >= 42 || rows == 0 || tokens.len() > 128 {
        return Err("expected a trained layer and a short unpadded query".into());
    }
    if past != 0 {
        let meta = oracle.metadata()?;
        let calls: Value = serde_json::from_str(
            meta["schedule_calls"]
                .as_str()
                .ok_or("missing cached schedule")?,
        )
        .map_err(err)?;
        let calls = calls.as_array().ok_or("invalid cached schedule")?;
        let last = calls.last().ok_or("empty cached schedule")?;
        if DSA_LAYERS.contains(&i)
            || rows != 1
            || past >= WINDOW
            || last["past"].as_u64() != Some(past as u64)
            || last["query"] != json!(tokens[past..])
            || last["retained_query_rows"].as_u64() != Some(rows as u64)
            || case["parent_sha256"] != meta["cold32_parent_capture_sha256"]
        {
            return Err("cached stage probe requires the audited sliding singleton call".into());
        }
    }
    let original = oracle.restore()?;
    if !original
        .tokens()
        .iter()
        .copied()
        .eq(tokens.iter().copied().map(i64::from))
    {
        return Err("oracle tokens differ".into());
    }
    let mut check = Check {
        fields: case["fields"].take(),
        layer: i,
        count: 0,
        failed: 0,
        first_bf16: None,
        first_over: None,
    };
    for (name, next) in [("input", i), ("output", i + 1)] {
        if next == 0 {
            // The full capture starts at layer one. Compare the genuine rank's
            // authenticated embedding lookup to these independent HF rows below.
            continue;
        }
        let source = oracle
            .streams(next)?
            .ok_or("missing trained layer boundary")?;
        if !source[past * STREAM_WIDTH..]
            .iter()
            .copied()
            .map(f32_to_bf16)
            .eq(check.words(name)?)
        {
            return Err(format!("independent {name} differs from anchored capture"));
        }
    }
    let file = MappedFile::open(Path::new(&setting("SLICE")?)).map_err(err)?;
    let package_sha = setting("SLICE_SHA256")?;
    let checkpoint = PathBuf::from(setting("CHECKPOINT")?);
    let package = ReferencePackage::open_for_layers(file.bytes(), &package_sha, &checkpoint, &[i])
        .map_err(err)?;
    let packs = PathBuf::from(setting("PACKS")?);
    let mode = stage_mode()?;
    let phase_source = crate::executor::hy4_resident::probe_rope_phase_source()?;
    let reference_phases = env::var("HY4_RESIDENT_STAGE_REFERENCE_PHASES").as_deref() == Ok("1");
    if reference_phases && phase_source.is_some() {
        return Err("select either the test intervention or the production RoPE cache".into());
    }
    let phase_cache = phase_source
        .as_ref()
        .map(|source| crate::executor::hy4::RopePhaseCache::open(source, &checkpoint))
        .transpose()?;
    let mut manifests = BTreeMap::new();
    for name in [
        "fp8",
        "engram_ihc",
        "mla",
        "moe",
        "engram_fidelity",
        "mla_fidelity",
    ]
    .into_iter()
    .chain(mode.tiled_rows(2).then_some(prefill::ORDERED_PACK))
    .chain(mode.reuse_kv_prefill().then_some(reuse_prefill::PACK))
    .chain(mode.strict_q1().then_some(direct_q1::PACK))
    {
        manifests.insert(
            name,
            hex(&fs::read(packs.join(name).join("manifest.json")).map_err(err)?),
        );
    }
    let ctx = if mocked {
        mock::reset();
        cublaslt::mock::reset();
        Context::with_driver(mock::driver(), 0)
    } else {
        Context::new(setting("DEVICE")?.parse().map_err(err)?)
    }
    .map_err(err)?;
    let blas = if mocked {
        Blas::with_library(&ctx, cublaslt::mock::library())
    } else {
        Blas::new(
            &ctx,
            env::var("HY4_RESIDENT_CUBLASLT")
                .ok()
                .as_deref()
                .map(Path::new),
        )
    }
    .map_err(err)?;
    let rank_index = usize::from(i >= ResidentSplit::DEFAULT.layer());
    let layout = CacheLayout::new(16384, 16, 0, rows.max(past).max(6)).map_err(err)?;
    let mut rank = Rank::from_source(
        &ctx,
        rank_index,
        &layout,
        i..i + 1,
        &package,
        &packs,
        mode,
        blas,
    )?;
    let dev = &rank.dev;
    let g = &mut rank.graph;
    if let Some(cache) = &phase_cache {
        g.attention.install_phase_cache(dev, cache)?;
    }
    let s = &g.scratch;
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
    let mut history = OracleHistory {
        has_prefix: past != 0,
    };
    let slot = store.open(&mut history, 0, &[]).map_err(err)?.0;
    if past != 0 {
        let prefix = store
            .begin_prefill(&mut history, slot, &tokens[..past])
            .map_err(err)?;
        store
            .finish(&mut history, prefix, Decision::Prefill)
            .map_err(err)?;
        let packed = check.words("past.kv")?;
        if packed.len() != past * 576 {
            return Err("invalid independently reproduced sliding prefix KV".into());
        }
        let ring = store
            .committed(slot)
            .map_err(err)?
            .swa_ring(i)
            .ok_or("missing SWA ring")?;
        let offset = dev.cache_range(ring)?.start;
        let mut host = ctx.allocate_pinned(packed.len() * 2).map_err(err)?;
        for (dest, value) in host
            .as_mut_slice()
            .map_err(err)?
            .chunks_exact_mut(2)
            .zip(packed)
        {
            dest.copy_from_slice(&value.to_le_bytes());
        }
        dev.stream
            .copy_from_host_range(&host, &dev.cache, offset)
            .map_err(err)?;
    }
    let t = store
        .begin_prefill(&mut history, slot, &tokens[past..])
        .map_err(err)?;
    let plan = store.target(t).map_err(err)?;
    let key = format!("model.layers.{i}");
    let att = format!("{key}.self_attn");
    let h = rows * HIDDEN;
    if reference_phases {
        g.attention
            .set_probe_phases([check.floats("attn.cosine")?, check.floats("attn.sine")?]);
    }
    println!(
        "{}",
        json!({"phase":"resident_layer_stages","stage":"begin","layer":i,"pp_rank":rank_index,"tokens":tokens,"driver_mock":mocked,"oracle_sha256":oracle_sha,
        "stage_case_sha256":digest,"rank_package_sha256":package_sha,"math":"ordered","arithmetic":format!("{mode:?}"),
        "past_rows":past,"query_rows":rows,"reference_phases":reference_phases,
        "rope_cache_sha256":phase_source.as_ref().map(|s| &s.sha256),
        "kernel_manifest_sha256":manifests,"source_isa":case["cpu_provenance"]["aten_isa"]})
    );
    if i == 0 {
        let table = package
            .manifest()
            .host_tensors
            .iter()
            .find(|desc| desc.name == "model.embed_tokens.weight")
            .ok_or("missing authenticated embedding descriptor")?;
        let tables = HostTensors::open(std::slice::from_ref(table), &checkpoint).map_err(err)?;
        Input::new(&ctx, Arc::new(tables), rows)?.embed(dev, s, &plan)?;
        check.bf("input", dev, &s.streams, rows * STREAM_WIDTH)?;
    } else {
        let mut host = ctx
            .allocate_pinned::<u16>(rows * STREAM_WIDTH)
            .map_err(err)?;
        host.as_mut_slice()
            .map_err(err)?
            .copy_from_slice(&check.words("input")?);
        dev.stream
            .copy_from_host_range(&host, &s.streams, 0)
            .map_err(err)?;
    }
    if let Some(engram) = g.engrams.get_mut(&i) {
        let grams: Vec<_> = plan.rows().iter().map(|row| row.ngram).collect();
        engram.apply(
            dev,
            &s.engram,
            &format!("{key}.engram_layer"),
            &s.streams,
            &s.block,
            &grams,
            plan.slot_index(),
        )?;
        check.bf("engram.updated", dev, &s.streams, rows * STREAM_WIDTH)?;
    }
    s.collapse(dev, &key, "attn", rows, None)?;
    check.fp("attn.post", dev, &s.post, rows * STREAMS)?;
    check.bf("attn.collapsed", dev, &s.hidden, h)?;
    dev.norm(
        &format!("{key}.input_layernorm.weight"),
        &s.hidden,
        &s.hidden,
        rows,
        HIDDEN,
    )?;
    check.bf("attn.input", dev, &s.hidden, h)?;
    g.attention.forward(dev, i, &plan, &s.hidden, &s.block)?;
    let [qnorm, gate, expanded, gated] = g.attention.last_compact_operands();
    let heads = if plan.layout().indexed_pages(i).is_some() {
        32
    } else {
        64
    };
    let query_width = heads * 256;
    let temp = dev.ctx.allocate::<u16>(rows * query_width).map_err(err)?;
    dev.linear(
        &format!("{att}.q_a_proj"),
        &s.hidden,
        &temp,
        rows,
        1024,
        HIDDEN,
    )?;
    check.bf("attn.q_a", dev, &temp, rows * 1024)?;
    check.bf("attn.qnorm", dev, qnorm, rows * 1024)?;
    dev.linear(
        &format!("{att}.q_b_proj"),
        qnorm,
        &temp,
        rows,
        query_width,
        1024,
    )?;
    check.bf("attn.q_b", dev, &temp, rows * query_width)?;
    if check.fields.get("attn.rotated_q").is_some() {
        let [cosine, sine] =
            g.attention
                .rotate_probe_queries(dev, &temp, rows, heads, past as u32)?;
        if check.fields.get("attn.cosine").is_some() {
            check.fp("attn.cosine", dev, &cosine, rows * 32)?;
            check.fp("attn.sine", dev, &sine, rows * 32)?;
        }
        check.bf("attn.rotated_q", dev, &temp, rows * query_width)?;
    }
    dev.linear(
        &format!("{att}.kv_a_proj_with_mqa"),
        &s.hidden,
        &temp,
        rows,
        576,
        HIDDEN,
    )?;
    check.bf("attn.raw_kv", dev, &temp, rows * 576)?;
    let kv = dev.cache_range(plan.write_kv(i).ok_or("missing staged target KV")?)?;
    dev.stream
        .copy_device_bytes(&dev.cache, kv.start, &temp, 0, kv.len())
        .map_err(err)?;
    check.bf("attn.kv", dev, &temp, rows * 576)?;
    check.bf("attn.gate", dev, gate, rows * query_width)?;
    if dev.tiled_rows(rows) {
        println!(
            "{}",
            json!({"phase":"resident_layer_stages","layer":i,"stage":"attn.expanded",
            "measurement":"internal_to_fused_attention","materialized":false})
        );
    } else {
        check.bf("attn.expanded", dev, expanded, (past + rows) * heads * 448)?;
    }
    if heads == 32 {
        use crate::hy4_cache::{GROUP, SELECTED_GROUPS};
        let span = dev.cache_range(plan.write_selection(i).ok_or("missing staged groups")?)?;
        let ids = ctx.allocate::<i32>(rows * SELECTED_GROUPS).map_err(err)?;
        dev.stream
            .copy_device_bytes(&dev.cache, span.start, &ids, 0, span.len())
            .map_err(err)?;
        let mut visible = vec![0i32; rows * rows];
        let mut valid = true;
        for (q, groups) in read(&dev.stream, &ids, ids.len())?
            .chunks_exact(SELECTED_GROUPS)
            .enumerate()
        {
            let mut padded = false;
            for &id in groups {
                if id == -1 {
                    padded = true;
                    continue;
                }
                let Some(start) = usize::try_from(id)
                    .ok()
                    .and_then(|v| v.checked_mul(GROUP))
                    .filter(|&v| v <= q)
                else {
                    valid = false;
                    continue;
                };
                valid &= !padded && visible[q * rows + start] == 0;
                visible[q * rows + start..q * rows + (start + GROUP).min(q + 1)].fill(1);
            }
        }
        let expected: Vec<i32> =
            serde_json::from_value(check.data("attn.visible", "I32")?).map_err(err)?;
        if visible.len() != expected.len() {
            return Err("invalid independent HF mask extent".into());
        }
        let mismatch = visible
            .iter()
            .zip(expected)
            .filter(|(l, r)| **l != *r)
            .count();
        check.count += 1;
        check.failed += usize::from(!valid || mismatch != 0);
        println!(
            "{}",
            json!({"phase":"resident_layer_stages","stage":"attn.visible","layer":i,
            "elements":visible.len(),"different":mismatch,"valid_group_encoding":valid})
        );
    }
    check.bf("attn.gated", dev, gated, rows * query_width)?;
    check.bf("attn.projected", dev, &s.block, h)?;
    dev.norm(
        &format!("{att}.post_proj_norm.weight"),
        &s.block,
        &s.block,
        rows,
        HIDDEN,
    )?;
    check.bf("attn.normalized", dev, &s.block, h)?;
    s.inject(dev, rows)?;
    check.bf("attn.streams", dev, &s.streams, rows * STREAM_WIDTH)?;
    s.collapse(dev, &key, "mlp", rows, None)?;
    check.fp("ffn.post", dev, &s.post, rows * STREAMS)?;
    check.bf("ffn.collapsed", dev, &s.hidden, h)?;
    dev.norm(
        &format!("{key}.post_attention_layernorm.weight"),
        &s.hidden,
        &s.hidden,
        rows,
        HIDDEN,
    )?;
    check.bf("ffn.input", dev, &s.hidden, h)?;
    if i == 0 {
        let [gate, up] = s.dense.as_ref().ok_or("missing dense buffers")?;
        for (name, destination) in [("gate", gate), ("up", up)] {
            dev.linear(
                &format!("{key}.mlp.{name}_proj"),
                &s.hidden,
                destination,
                rows,
                DENSE_WIDTH,
                HIDDEN,
            )?;
            check.bf(
                &format!("dense.{name}"),
                dev,
                destination,
                rows * DENSE_WIDTH,
            )?;
        }
        g.moe
            .swiglu(&dev.stream, gate, up, gate, rows * DENSE_WIDTH, false)?;
        check.bf("dense.activation", dev, gate, rows * DENSE_WIDTH)?;
        dev.linear(
            &format!("{key}.mlp.down_proj"),
            gate,
            &s.block,
            rows,
            HIDDEN,
            DENSE_WIDTH,
        )?;
        check.bf("dense.down", dev, &s.block, h)?;
        dev.norm(
            &format!("{key}.mlp.post_fc2_norm.weight"),
            &s.block,
            &s.block,
            rows,
            HIDDEN,
        )?;
    } else {
        g.routed.get(&i).ok_or("missing routed layer")?.forward(
            &dev.stream,
            &g.moe,
            &mut g.moe_workspace,
            &s.hidden,
            &s.block,
            rows,
        )?;
        let (ids, weights, logits) = g.moe_workspace.last_routes();
        check.fp("router.logits", dev, logits, rows * 512)?;
        check.routing(
            read(&dev.stream, ids, rows * 16)?,
            read(&dev.stream, weights, rows * 16)?,
            rows,
        )?;
    }
    check.bf("ffn.output", dev, &s.block, h)?;
    s.inject(dev, rows)?;
    check.bf("output", dev, &s.streams, rows * STREAM_WIDTH)?;
    println!(
        "{}",
        json!({"phase":"resident_layer_stages","stage":"summary","layer":i,"stages":check.count,"failed_stages":check.failed,
        "first_nonidentical_bf16":check.first_bf16,"first_over_one_bf16":check.first_over,"driver_mock":mocked})
    );
    if mocked {
        if check.count < 20 || check.failed == 0 {
            return Err("unexercised diagnostic mock".into());
        }
    } else if check.failed != 0 {
        return Err(format!(
            "{} trained layer-{i} stages exceeded tolerance",
            check.failed
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires real CUDA and detached stage, source and package digests"]
fn trained_layer_stages_on_sm80() -> Result<(), String> {
    replay(false)
}
#[test]
#[ignore = "requires detached trained oracles/weights, uses driver mock for submission only"]
fn submits_trained_layer_stages_on_driver_mock() -> Result<(), String> {
    replay(true)
}
