//! Isolated replay through the resident rank's actual mmap gather, pinned copies,
//! cache-backed lookup, strided projections, gates and in-place residual update.
use super::*;
use crate::cuda::{Blas, Element, cublaslt, ffi::mock};
use crate::execution_package::{
    ExecutionShape,
    hy4::{Part, ReferencePackage},
    sha256,
};
use crate::executor::hy4_resident::{MATH_VERSION, MathMode, Rank, tests::with_slice};
use crate::executor::{
    e1::f32_to_bf16,
    hy4::{CaptureTrust, CheckedCapture},
};
use crate::host_tensors::MappedFile;
use crate::hy4_cache::{CacheIo, CacheLayout, CacheStore, CopyOp};
use crate::hy4_engram::TokenHistory;
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn setting(key: &str) -> Result<String, String> {
    env::var(key).map_err(|e| format!("{key}: {e}"))
}

fn signed_order(word: u16) -> i32 {
    let mag = i32::from(word & 0x7fff);
    if word & 0x8000 == 0 { mag } else { -mag }
}

fn compare_words(stage: &str, actual: &[u16], expected: &[u16]) -> Result<bool, String> {
    if actual.is_empty() || actual.len() != expected.len() {
        return Err(format!("{stage}: incompatible stage extents"));
    }
    let mut bit_differences = 0;
    let mut one = 0;
    let mut over = 0;
    let mut nonfinite = 0;
    let mut max_ulp = 0;
    let mut max_abs = 0f32;
    let mut first_mismatch = None;
    let mut first_failure = None;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let x = f32::from_bits(u32::from(a) << 16);
        let y = f32::from_bits(u32::from(b) << 16);
        let finite = x.is_finite() && y.is_finite();
        let ulp = signed_order(a).abs_diff(signed_order(b));
        nonfinite += usize::from(!finite);
        bit_differences += usize::from(a != b);
        if finite {
            one += usize::from(ulp == 1);
            over += usize::from(ulp > 1);
            max_abs = max_abs.max((x - y).abs());
            max_ulp = max_ulp.max(ulp);
        }
        let detail = || {
            json!({"index":i,"actual":x,"expected":y,"actual_bits":a,"expected_bits":b,
                               "ulp":finite.then_some(ulp),"abs":finite.then(|| (x-y).abs())})
        };
        if a != b || !finite {
            first_mismatch.get_or_insert_with(detail);
        }
        if !finite || ulp > 1 {
            first_failure.get_or_insert_with(detail);
        }
    }
    println!(
        "{}",
        json!({"stage":stage,"elements":actual.len(),"bit_differences":bit_differences,
                          "exact":actual.len()-nonfinite-one-over,"one_ulp":one,"over_one_ulp":over,
                          "nonfinite":nonfinite,"max_ulp":max_ulp,"max_abs":max_abs,
                          "first_mismatch":first_mismatch,"first_failure":first_failure})
    );
    Ok(over == 0 && nonfinite == 0)
}

#[test]
fn engram_fidelity_gate_rejects_nonfinite_and_cross_zero_distance() {
    assert!(compare_words("one", &[0x8000, 0x3f81], &[0, 0x3f80]).unwrap());
    assert!(!compare_words("two", &[0x8001], &[1]).unwrap());
    assert!(!compare_words("nan", &[0x7fc0], &[0x7fc0]).unwrap());
}

fn load_case() -> Result<Value, String> {
    if setting("HY4_RESIDENT_FIDELITY")? != "1" {
        return Err("expected HY4_RESIDENT_FIDELITY=1".into());
    }
    let data = fs::read(setting("HY4_ENGRAM_CASE")?).map_err(err)?;
    if sha256(&data).hex() != setting("HY4_ENGRAM_CASE_SHA256")? {
        return Err("frozen Engram case SHA-256 mismatch".into());
    }
    let case: Value = serde_json::from_slice(&data).map_err(err)?;
    if case["format"] != "hy4-engram-fidelity/v1"
        || case["math_contract"] != "production"
        || case["arithmetic"] != "bf16"
        || case["math_version"] != MATH_VERSION
        || case["checkpoint_revision"] != "f9eac06cf022cfd3dc2e8ed423922466b2adcd87"
        || case["transformers_revision"] != "0522432a32b2e89b0020fe28e8ffed350992b561"
    {
        return Err("invalid production Engram case provenance".into());
    }
    Ok(case)
}

fn words(obj: &Value, key: &str, n: usize) -> Result<Vec<u16>, String> {
    let data: Vec<u16> = serde_json::from_value(obj[key].clone()).map_err(err)?;
    if data.len() != n {
        return Err(format!("wrong extent for frozen {key}"));
    }
    Ok(data)
}

fn read<'c, T: Element>(
    dev: &RankDevice<'c>,
    buf: &DeviceBuffer<'c, T>,
    n: usize,
) -> Result<Vec<T>, String> {
    let host = dev.ctx.allocate_pinned(n).map_err(err)?;
    dev.stream
        .copy_to_host_range_len(buf, 0, &host, n)
        .map_err(err)?;
    Ok(host.as_slice().map_err(err)?.to_vec())
}

fn upload<'c>(
    dev: &RankDevice<'c>,
    buffer: &DeviceBuffer<'c, u16>,
    data: &[u16],
) -> Result<(), String> {
    let mut host = dev.ctx.allocate_pinned(data.len()).map_err(err)?;
    host.as_mut_slice().map_err(err)?.copy_from_slice(data);
    dev.stream
        .copy_from_host_range(&host, buffer, 0)
        .map_err(err)
}

fn per_row(stage: &str, width: usize, actual: &[u16], expected: &[u16]) -> Result<bool, String> {
    if actual.len() != expected.len() || !actual.len().is_multiple_of(width) {
        return Err(format!("{stage}: inconsistent row width"));
    }
    let mut passed = true;
    for (r, (a, b)) in actual
        .chunks_exact(width)
        .zip(expected.chunks_exact(width))
        .enumerate()
    {
        passed &= compare_words(&format!("{stage}.row.{r}"), a, b)?;
    }
    Ok(passed)
}

fn engram(
    rank: &mut Rank<'_>,
    layer: usize,
    slot: usize,
    grams: &[Ngram],
    case: &Value,
    mocked: bool,
) -> Result<bool, String> {
    let n = grams.len();
    let dev = &rank.dev;
    let s = &rank.graph.scratch;
    let memory = rank
        .graph
        .engrams
        .get_mut(&layer)
        .ok_or("missing rank Engram")?;
    let ids: Vec<i64> = grams
        .iter()
        .flat_map(|&g| {
            memory
                .host
                .row_ids(g)
                .map(|v| if g.active() { i64::from(v) } else { -1 })
        })
        .collect();
    if serde_json::to_value(&ids).map_err(err)? != case["row_ids"] {
        return Err(format!("layer {layer}: wrong physical Engram row IDs"));
    }
    upload(dev, &s.streams, &words(case, "input", n * STREAM_WIDTH)?)?;
    memory.apply(
        dev,
        &s.engram,
        &format!("model.layers.{layer}.engram_layer"),
        &s.streams,
        &s.block,
        grams,
        slot,
    )?;

    let label = format!("slot.{slot}.rank.{}.layer.{layer}", dev.rank);
    let span = dev
        .layout
        .span(dev.rank, Buffer::EngramRows, slot, 0, 0, n)
        .ok_or("invalid rank-local lookup extent")?;
    let d = &case["detail"];
    if !d.is_null() {
        let raw = &s.engram;
        let codes: Vec<u8> = serde_json::from_value(d["codes"].clone()).map_err(err)?;
        let scale: Vec<u32> = serde_json::from_value(d["scale_bits"].clone()).map_err(err)?;
        let active: Vec<u8> = grams.iter().map(|g| u8::from(g.active())).collect();
        let mut dq = vec![0; n * WIDTH];
        memory.host.gather_bf16_into(grams, &mut dq)?;
        dev.stream.synchronize().map_err(err)?;
        let pinned_scale: Vec<u32> = memory.scales.as_slice().map_err(err)?[..n * HEADS]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        if memory.codes.as_slice().map_err(err)?[..n * WIDTH] != codes
            || pinned_scale != scale
            || memory.mask.as_slice().map_err(err)?[..n] != active
            || dq != words(case, "dequant", n * WIDTH)?
        {
            return Err(format!("{label}: pinned FP8/scale/mask or dequant differs"));
        }
        if !mocked {
            let m = dev
                .layout
                .span(dev.rank, Buffer::EngramMask, slot, 0, 0, n)
                .ok_or("invalid mask span")?;
            let m = dev.cache_range(m)?;
            let mask = dev.cache.view(m.start, m.len()).map_err(err)?;
            if read(dev, &mask, n)? != active
                || read(dev, &raw.codes, n * WIDTH)? != codes
                || !read(dev, &raw.scales, n * HEADS)?
                    .into_iter()
                    .map(f32::to_bits)
                    .eq(scale)
            {
                return Err(format!(
                    "{label}: device staging differs from pinned inputs"
                ));
            }
        }
        println!(
            "{}",
            json!({"stage":"gather","rank":dev.rank,"slot":slot,"ngrams":grams.iter().map(|g|g.0).collect::<Vec<_>>(),
            "row_ids":ids,"lookup_cache_byte_offset":span.offset,"fp8_bytes":codes.len(),"scale_words":n*HEADS,
            "dequant_words":dq.len(),"mask":active,"device_staging_checked":!mocked})
        );
    }
    if mocked {
        return Ok(true);
    }
    let lookup = dev.ctx.allocate::<u16>(n * WIDTH).map_err(err)?;
    dev.stream
        .copy_device_bytes(
            &dev.cache,
            dev.cache_range(span)?.start,
            &lookup,
            0,
            lookup.byte_len(),
        )
        .map_err(err)?;
    let mut passed = true;
    for (name, buf, width) in [
        ("lookup", &lookup, WIDTH),
        ("keys", &s.engram.keys, STREAM_WIDTH),
        ("value", &s.block, HIDDEN),
        ("gates", &s.engram.gates, STREAMS),
        ("updated", &s.streams, STREAM_WIDTH),
    ] {
        let count = n * width;
        let data = read(dev, buf, count)?;
        let expected = words(case, name, count)?;
        if d.is_null() {
            passed &= compare_words(name, &data, &expected)?;
        } else {
            passed &= per_row(&format!("{label}.{name}"), width, &data, &expected)?;
        }
    }
    Ok(passed)
}

#[test]
#[ignore = "requires an authenticated rank-zero slice, frozen Engram case, fidelity packs and selected SM80 device"]
fn resident_engram_matches_frozen_production_stages() -> Result<(), String> {
    let case = load_case()?;
    let layer = usize::try_from(case["layer"].as_u64().ok_or("missing layer")?).map_err(err)?;
    let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).map_err(err)?;
    let rows = tokens.len();
    let physical = setting("HY4_RESIDENT_DEVICE")?.parse().map_err(err)?;
    with_slice(|source, packs, layers| {
        if !ENGRAM_LAYERS.contains(&layer) || layer >= layers || !(1..=16_384).contains(&rows) {
            return Err("Engram case exceeds provided rank slice or context".into());
        }
        let ctx = Context::new(physical).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, rows).map_err(err)?;
        let library = env::var_os("HY4_RESIDENT_CUBLASLT").map(PathBuf::from);
        let blas = Blas::new(&ctx, library.as_deref()).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx,
            0,
            &layout,
            0..layers,
            source,
            packs,
            MathMode::Fidelity,
            blas,
        )?;
        let mut history = TokenHistory::default();
        let grams: Vec<_> = tokens.iter().map(|&id| history.push(id, None)).collect();
        if !engram(&mut rank, layer, 0, &grams, &case, false)? {
            return Err(format!("layer {layer} resident Engram parity failed"));
        }
        Ok(())
    })
}

fn layer_field<'a>(case: &'a Value, name: &str, dtype: &str) -> Result<&'a Value, String> {
    let field = &case["fields"][name];
    if field["dtype"] != dtype {
        return Err(format!("expected {dtype} values for {name}"));
    }
    Ok(field)
}

// Inject the two real block results into the actual W9 branches. This keeps the
// observable effect of either iHC pass independent of attention and expert math.
fn conditional_hc<'ctx>(
    rank: &Rank<'ctx>,
    slot: usize,
    rows: usize,
    case: &Value,
    mocked: bool,
) -> Result<bool, String> {
    let dev = &rank.dev;
    let s = &rank.graph.scratch;
    let mut passed = true;
    for (group, name, norm, block, residual) in [
        (
            "attn",
            "attn",
            "input_layernorm",
            "attn.normalized",
            "attn.streams",
        ),
        (
            "mlp",
            "ffn",
            "post_attention_layernorm",
            "ffn.output",
            "output",
        ),
    ] {
        s.collapse(dev, "model.layers.31", group, rows, None)?;
        if !mocked {
            let fp = read(dev, &s.post, rows * STREAMS)?;
            let want: Vec<f32> = serde_json::from_value(
                layer_field(case, &format!("{name}.post"), "F32")?["data"].clone(),
            )
            .map_err(err)?;
            if want.len() != fp.len() {
                return Err("invalid iHC FP32 gate extent".into());
            }
            for (i, (a, b)) in fp
                .chunks_exact(STREAMS)
                .zip(want.chunks_exact(STREAMS))
                .enumerate()
            {
                let finite = a.iter().chain(b).all(|v| v.is_finite());
                let diffs = a
                    .iter()
                    .zip(b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                let abs = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                let first = a
                    .iter()
                    .zip(b)
                    .position(|(x, y)| x.to_bits() != y.to_bits());
                println!(
                    "{}",
                    json!({"stage":format!("{name}.post"),"slot":slot,"row":i,"f32_bit_differences":diffs,
                    "nonfinite":!finite,"max_abs":abs,"first_mismatch":first.map(|j|(j,a[j],b[j]))})
                );
                passed &= finite && abs <= 1e-5;
            }
        }
        let check =
            |suffix: &str, buf: &DeviceBuffer<'ctx, u16>, width: usize| -> Result<bool, String> {
                if mocked {
                    return Ok(true);
                }
                let n = rows * width;
                let reference = words(layer_field(case, suffix, "BF16")?, "data", n)?;
                per_row(
                    &format!("slot.{slot}.{suffix}"),
                    width,
                    &read(dev, buf, n)?,
                    &reference,
                )
            };
        passed &= check(&format!("{name}.collapsed"), &s.hidden, HIDDEN)?;
        dev.norm(
            &format!("model.layers.31.{norm}.weight"),
            &s.hidden,
            &s.hidden,
            rows,
            HIDDEN,
        )?;
        passed &= check(&format!("{name}.input"), &s.hidden, HIDDEN)?;
        upload(
            dev,
            &s.block,
            &words(layer_field(case, block, "BF16")?, "data", rows * HIDDEN)?,
        )?;
        s.inject(dev, rows)?;
        passed &= check(residual, &s.streams, STREAM_WIDTH)?;
    }
    Ok(passed)
}

struct EmptyPrefix;
impl CacheIo for EmptyPrefix {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        if ops.is_empty() {
            Ok(())
        } else {
            Err("unexpected cache copy in a fresh W9 prefill".into())
        }
    }
}

fn rank1_w9(mocked: bool) -> Result<(), String> {
    const LAYER: usize = 31;
    const IDS: [u32; 3] = [120000, 42, 42];
    const SCHEDULE: &str = "7b4f4d250cd040b06598aca214cbc8601adf00f51b3efa36315955c7a4d6e95c";
    const DESKTOP: &str = "3bac4d2c789a43e4a8c32ecd61bb061320ab8b21239e5f63c40281c101798118";
    let case = load_case()?;
    let detail = &case["detail"];
    let stages = fs::read(setting("HY4_RESIDENT_STAGE_CASE")?).map_err(err)?;
    if sha256(&stages).hex() != setting("HY4_RESIDENT_STAGE_CASE_SHA256")? {
        return Err("W9 full-layer stage digest mismatch".into());
    }
    let stages: Value = serde_json::from_slice(&stages).map_err(err)?;
    let oracle = CheckedCapture::open(
        Path::new(&setting("HY4_RESIDENT_ORACLE")?),
        &setting("HY4_RESIDENT_ORACLE_SHA256")?,
        CaptureTrust::Audited,
    )?;
    if case["layer"] != LAYER
        || case["tokens"] != json!(IDS)
        || case["source_capture_sha256"] != DESKTOP
        || stages["schema"] != "hy4-resident-layer-stages-v1"
        || stages["tokens"] != case["tokens"]
        || stages["layer"] != LAYER
        || stages["source_sha256"] != oracle.sha256()
        || oracle.sha256() != SCHEDULE
        || stages["math_version"] != MATH_VERSION
        || stages["weight_evidence_sha256"] != detail["weight_evidence_sha256"]
        || detail["weight_evidence_sha256"].as_str() != oracle.weight_evidence().1
    {
        return Err("W9 rank-one case/source provenance mismatch".into());
    }
    for (stage, values) in [
        ("input", &case["input"]),
        ("engram.updated", &case["updated"]),
        ("attn.collapsed", &detail["hc_collapsed"]),
        ("attn.input", &detail["attn_input"]),
    ] {
        if &layer_field(&stages, stage, "BF16")?["data"] != values {
            return Err(format!("separate original stage {stage} disagrees"));
        }
    }
    if layer_field(&stages, "attn.post", "F32")?["data"] != detail["hc_post"] {
        return Err("original iHC post gains disagree".into());
    }
    for (stage, next) in [("input", LAYER), ("output", LAYER + 1)] {
        let want = words(
            layer_field(&stages, stage, "BF16")?,
            "data",
            IDS.len() * STREAM_WIDTH,
        )?;
        if !oracle
            .streams(next)?
            .ok_or("missing W9 streams")?
            .into_iter()
            .map(f32_to_bf16)
            .eq(want)
        {
            return Err(format!("W9 full {stage} boundary differs"));
        }
    }
    if oracle.restore_at(LAYER)?.tokens() != [120000i64, 42, 42] {
        return Err("W9 token history differs".into());
    }
    // The two original captures have these same 48 little-endian I64s per field.
    // Restoring a Boundary only loads state required to resume the target.
    for (field, digest) in [
        (
            &case["row_ids"],
            "2fa5f0bbd1be2b3fb9db611aa49bccbb0f7eac3535e3f8dbb7215173fdcbe1a3",
        ),
        (
            &detail["hash_ids"],
            "6f0a8758ba95ce8b5d8dd67362651d091fe7fbf1707861e641fb81286fc7e209",
        ),
    ] {
        let ids: Vec<i64> = serde_json::from_value(field.clone()).map_err(err)?;
        let payload: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        if ids.len() != IDS.len() * HEADS || sha256(&payload).hex() != digest {
            return Err("W9 relative hash or physical row IDs differ".into());
        }
    }
    let file = MappedFile::open(Path::new(&setting("HY4_RESIDENT_SLICE")?)).map_err(err)?;
    let sha = setting("HY4_RESIDENT_SLICE_SHA256")?;
    if sha != "122ad3dc21071c7de45891e5cc9a2ca9f0b292f8703c40b2947f0b16617b056c" {
        return Err("use the original full rank1 W9 manifest".into());
    }
    let source = ReferencePackage::open_for_layers(
        file.bytes(),
        &sha,
        Path::new(&setting("HY4_RESIDENT_CHECKPOINT")?),
        &[LAYER],
    )
    .map_err(err)?;
    if !matches!(source.manifest().shape,ExecutionShape::Hy4Flash(shape) if shape.part==Part::Rank1 && shape.first_layer==22 && shape.last_layer==41)
    {
        return Err("expected W9 22..41 rank1 package".into());
    }
    let ctx = if mocked {
        mock::reset();
        cublaslt::mock::reset();
        Context::with_driver(mock::driver(), 0)
    } else {
        Context::new(setting("HY4_RESIDENT_DEVICE")?.parse().map_err(err)?)
    }
    .map_err(err)?;
    let library = env::var_os("HY4_RESIDENT_CUBLASLT").map(PathBuf::from);
    let blas = if mocked {
        Blas::with_library(&ctx, cublaslt::mock::library())
    } else {
        Blas::new(&ctx, library.as_deref())
    }
    .map_err(err)?;
    let layout = CacheLayout::new(262_144, 5, 1, 64).map_err(err)?;
    let mut rank = Rank::from_source(
        &ctx,
        1,
        &layout,
        LAYER..LAYER + 1,
        &source,
        Path::new(&setting("HY4_RESIDENT_PACKS")?),
        MathMode::Fidelity,
        blas,
    )?;
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
    let mut passed = true;
    for lane in 0..2 {
        let slot = store.open(&mut EmptyPrefix, 0, &[]).map_err(err)?.0;
        let ticket = store
            .begin_prefill(&mut EmptyPrefix, slot, &IDS)
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        let grams: Vec<_> = plan.rows().iter().map(|r| r.ngram).collect();
        if plan.slot_index() != lane
            || json!(grams.iter().map(|g| g.0).collect::<Vec<_>>()) != detail["ngrams"]
        {
            return Err("rank1 cache ticket history/slot differs".into());
        }
        let offset = if mocked { mock::launches().len() } else { 0 };
        passed &= engram(&mut rank, LAYER, lane, &grams, &case, mocked)?;
        passed &= conditional_hc(&rank, lane, IDS.len(), &stages, mocked)?;
        if mocked {
            let launches = mock::launches();
            let actual: Vec<_> = launches[offset..]
                .iter()
                .map(|l| (l.name.as_str(), l.grid))
                .collect();
            let mut expected = vec![("hy4_engram_lookup", [3, 16, 1])];
            expected.extend([("hy4_engram_project", [3, 48, 1]); 5]);
            expected.extend([
                ("hy4_engram_gates", [3, 4, 1]),
                ("hy4_engram_apply", [3, 1, 1]),
            ]);
            for _ in 0..2 {
                expected.extend([
                    ("hy4_ordered_hc", [3, 1, 1]),
                    ("hy4_ordered_norm", [3, 1, 1]),
                    ("hy4_ihc_post", [3, 4, 1]),
                ]);
            }
            if expected != actual {
                return Err(format!("unexpected W9 rank1 launch sequence: {actual:?}"));
            }
            println!(
                "{}",
                json!({"phase":"submission_only","slot":lane,"rank":1,"launches":actual})
            );
        }
    }
    if passed {
        Ok(())
    } else {
        Err("W9 L31 Engram/iHC parity failed".into())
    }
}

#[test]
#[ignore = "physical SM80 W9 full rank1 package and detached cases"]
fn rank1_engram_and_conditional_ihc_on_sm80() -> Result<(), String> {
    rank1_w9(false)
}

#[test]
#[ignore = "real full rank1 package, W9 cases and packs, CPU driver mock"]
fn rank1_engram_and_conditional_ihc_on_mock() -> Result<(), String> {
    rank1_w9(true)
}
