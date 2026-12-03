//! Full resident target gate against an independently captured, pinned production oracle.
//! A single-capture gate needs HY4_RESIDENT_{PACKAGES,RANK0_SHA256,RANK1_SHA256,CHECKPOINT,PACKS,ORACLE,ORACLE_SHA256,DEVICES}.
//! PACKAGES contains rank0.ref.qep and rank1.ref.qep. DEVICES selects two comma-separated
//! physical CUDA ordinals. The capture must contain BF16 target.hidden and FP32 target.logits.
//! Audited captures carry the verified release-shard evidence. A historical capture requires
//! HY4_RESIDENT_ORACLE_TRUST=legacy-diagnostic and its externally verified file digest.
use super::*;
use crate::executor::{
    e1::f32_to_bf16,
    hy4::{Arithmetic, CaptureTrust, CheckedCapture, DEFAULT_SPLIT},
};
use crate::hy4_cache::Span;
use serde_json::json;

#[path = "direct_q1_entry_gate.rs"]
mod direct_entry;

#[path = "qualification_suite.rs"]
mod suite;

fn trust(value: &str) -> Result<CaptureTrust, String> {
    match value {
        "audited" => Ok(CaptureTrust::Audited),
        "legacy-diagnostic" => Ok(CaptureTrust::LegacyDiagnostic),
        _ => Err("oracle trust must be audited or legacy-diagnostic".into()),
    }
}

fn env_oracle(path: &Path) -> Result<CheckedCapture, String> {
    let policy = env::var("HY4_RESIDENT_ORACLE_TRUST").unwrap_or_else(|_| "audited".into());
    let checked = CheckedCapture::open(path, &env_string("ORACLE_SHA256")?, trust(&policy)?)?;
    println!(
        "{}",
        json!({"oracle":path,"sha256":checked.sha256(),"trust":checked.trust().name()})
    );
    Ok(checked)
}

fn read_streams<'c>(
    dev: &RankDevice<'c>,
    streams: &DeviceBuffer<'c, u16>,
    count: usize,
) -> Result<Vec<f32>, String> {
    let n = count
        .checked_mul(HIDDEN * STREAMS)
        .ok_or("residual extent overflow")?;
    let host = dev.ctx.allocate_pinned::<u16>(n).map_err(err)?;
    dev.stream
        .copy_to_host_range_len(streams, 0, &host, n)
        .map_err(err)?;
    Ok(host
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect())
}

fn env_string(suffix: &str) -> Result<String, String> {
    let key = format!("HY4_RESIDENT_{suffix}");
    env::var(&key).map_err(|e| format!("{key}: {e}"))
}

fn flag(key: &str) -> Result<bool, String> {
    match env::var(key).as_deref() {
        Err(env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err(format!("{key} must be 0 or 1")),
    }
}

pub(super) fn tiled_prefill() -> Result<bool, String> {
    flag("HY4_RESIDENT_TILED_PREFILL")
}
pub(super) fn fidelity() -> Result<bool, String> {
    flag("HY4_RESIDENT_FIDELITY")
}
pub(super) fn mode() -> Result<MathMode, String> {
    MathMode::select(
        tiled_prefill()?,
        fidelity()?,
        flag("HY4_RESIDENT_ORDERED_PREFILL")?,
        flag("HY4_RESIDENT_STRICT_Q1")?,
        flag("HY4_RESIDENT_REUSE_KV_PREFILL")?,
    )
}

fn ordered(value: f32) -> i32 {
    let bits = f32_to_bf16(value);
    let magnitude = i32::from(bits & 0x7fff);
    if bits >> 15 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn greedy(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold(0, |best, (i, v)| if *v > row[best] { i } else { best })
}

fn compare(name: &str, got: &[f32], want: &[f32], width: usize, row: usize) -> Result<(), String> {
    if got.is_empty() || got.len() != want.len() || !got.len().is_multiple_of(width) {
        return Err(format!("invalid {name} comparison extents"));
    }
    let mut max_ulp = 0;
    let mut over = 0usize;
    let mut nonfinite = 0usize;
    let mut max_abs = 0.0_f32;
    let mut first = None;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
            first.get_or_insert_with(|| json!({
                "row":row+i/width,"column":i%width,"actual_bits":a.to_bits(),"expected_bits":b.to_bits()
            }));
            continue;
        }
        let ulp = ordered(a).abs_diff(ordered(b));
        max_ulp = max_ulp.max(ulp);
        max_abs = max_abs.max((a - b).abs());
        if ulp > 1 {
            over += 1;
            first.get_or_insert_with(
                || json!({"row":row+i/width,"column":i%width,"actual":a,"expected":b}),
            );
        }
    }
    let greedy_ids = |data: &[f32]| {
        (width == VOCAB).then(|| {
            data.chunks_exact(width)
                .map(|r| r.iter().all(|v| v.is_finite()).then(|| greedy(r)))
                .collect::<Vec<_>>()
        })
    };
    let actual_greedy = greedy_ids(got);
    let expected_greedy = greedy_ids(want);
    let greedy_errors = actual_greedy
        .iter()
        .flatten()
        .zip(expected_greedy.iter().flatten())
        .filter(|(a, b)| a != b)
        .count();
    let (phase, stage) = name.split_once("::").unwrap_or(("single_capture", name));
    println!(
        "{}",
        json!({"phase":phase,"stage":stage,"math_version":MATH_VERSION,"row":row,"elements":got.len(),
        "max_bf16_ulp":max_ulp,"over_one_bf16_ulp":over,"nonfinite":nonfinite,"max_abs":max_abs,"actual_greedy_ids":actual_greedy,"expected_greedy_ids":expected_greedy,"greedy_disagreements":greedy_errors,"first_failure":first})
    );
    if over != 0 || nonfinite != 0 || greedy_errors != 0 {
        return Err(format!(
            "{name}: {nonfinite} non-finite, {over} outside one BF16 ULP, {greedy_errors} greedy disagreements"
        ));
    }
    Ok(())
}

fn read_hidden(target: &ResidentTarget<'_>, span: Span) -> Result<Vec<f32>, String> {
    let dev = &target.ranks[1].dev;
    let range = dev.cache_range(span)?;
    if !range.len().is_multiple_of(2 * HIDDEN) {
        return Err("invalid hidden span".into());
    }
    let scratch = dev.ctx.allocate::<u16>(range.len() / 2).map_err(err)?;
    let host = dev.ctx.allocate_pinned(scratch.len()).map_err(err)?;
    dev.stream
        .copy_device_bytes(&dev.cache, range.start, &scratch, 0, range.len())
        .map_err(err)?;
    dev.stream.copy_to_host(&scratch, &host).map_err(err)?;
    Ok(host
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&v| f32::from_bits(u32::from(v) << 16))
        .collect())
}

#[test]
fn strict_report_keeps_nonfinite_hidden_and_mismatched_greedy_from_both_lanes() {
    let mut expected = Expected {
        ids: &[],
        split: None,
        final_streams: &[],
        hidden: &[],
        logits: &[],
        failures: vec![],
    };
    expected.record(compare("slot.0.hidden", &[f32::NAN], &[1.], 1, 0));
    let mut logits = vec![0.; VOCAB];
    logits[17] = 1.;
    expected.record(compare(
        "slot.1.logits",
        &logits,
        &vec![0.; VOCAB],
        VOCAB,
        0,
    ));
    let failures = expected.finish().unwrap_err();
    assert!(failures.contains("slot.0.hidden: 1 non-finite"));
    assert!(
        failures.contains(
            "slot.1.logits: 0 non-finite, 1 outside one BF16 ULP, 1 greedy disagreements"
        )
    );
}

struct Expected<'a> {
    ids: &'a [u32],
    split: Option<Vec<f32>>,
    final_streams: &'a [f32],
    hidden: &'a [f32],
    logits: &'a [f32],
    failures: Vec<String>,
}

impl Expected<'_> {
    fn record(&mut self, result: Result<(), String>) {
        if let Err(e) = result {
            self.failures.push(e);
        }
    }
    fn finish(self) -> Result<(), String> {
        if self.failures.is_empty() {
            Ok(())
        } else {
            Err(self.failures.join(", "))
        }
    }
    fn boundary<'c>(
        &mut self,
        plan: &TargetPlan<'_>,
        dev: &RankDevice<'c>,
        layer: usize,
        streams: &DeviceBuffer<'c, u16>,
    ) -> Result<(), String> {
        let index = dev.rank;
        if layer + 1 != plan.layout().split().span(index).end {
            return Ok(());
        }
        let truth = if index == 0 {
            let Some(v) = self.split.as_deref() else {
                return Ok(());
            };
            v
        } else {
            self.final_streams
        };
        let first = plan.past().len();
        let count = plan
            .rows()
            .iter()
            .zip(&self.ids[first..])
            .take_while(|(r, t)| r.token == **t)
            .count();
        if count == 0 {
            return Err("target plan does not match any oracle input rows".into());
        }
        let width = STREAMS * HIDDEN;
        let actual = read_streams(dev, streams, count)?;
        let stage = format!(
            "slot.{}.rank.{index}.layer.{}.streams",
            plan.slot_index(),
            plan.layout().split().span(index).end - 1
        );
        let result = compare(
            &stage,
            &actual,
            &truth[first * width..(first + count) * width],
            width,
            first,
        );
        self.record(result);
        Ok(())
    }
    fn single(
        &mut self,
        target: &mut ResidentTarget<'_>,
        plan: &TargetPlan<'_>,
        which: HeadRows,
    ) -> Result<Vec<f32>, String> {
        target.run_rank0(plan)?;
        let rank = &target.ranks[0];
        self.boundary(
            plan,
            &rank.dev,
            DEFAULT_SPLIT - 1,
            &rank.graph.scratch.streams,
        )?;
        let logits = target.rank1::<false, _>(plan, which, |_, _| (), |_, _, _| Ok(()))?;
        let rank = &target.ranks[1];
        self.boundary(plan, &rank.dev, LAYERS - 1, &rank.graph.scratch.streams)?;
        Ok(logits)
    }
    fn rows(
        &mut self,
        target: &ResidentTarget<'_>,
        plan: &TargetPlan<'_>,
        logits: &[f32],
        first: usize,
        count: usize,
    ) -> Result<(), String> {
        let hidden = read_hidden(target, plan.write_hidden())?;
        let end = first + count;
        let stage = format!("slot.{}.target", plan.slot_index());
        self.record(compare(
            &format!("{stage}.hidden"),
            &hidden[..count * HIDDEN],
            &self.hidden[first * HIDDEN..end * HIDDEN],
            HIDDEN,
            first,
        ));
        self.record(compare(
            &format!("{stage}.logits"),
            &logits[..count * VOCAB],
            &self.logits[first * VOCAB..end * VOCAB],
            VOCAB,
            first,
        ));
        Ok(())
    }
}

fn rank_config_and_devices() -> Result<(ResidentConfig, [Context; 2]), String> {
    let dir = PathBuf::from(env_string("PACKAGES")?);
    let rank = |i| -> Result<RankSource, String> {
        Ok(RankSource {
            package: dir.join(format!("rank{i}.ref.qep")),
            manifest_sha256: env_string(&format!("RANK{i}_SHA256"))?,
        })
    };
    let experimental_prefill = tiled_prefill()?;
    let rope_phase_cache = crate::executor::hy4_resident::probe_rope_phase_source()?;
    let config = ResidentConfig {
        parallel_routed_upload: false,
        offset_routed_readers: false,
        overlap_rank_host_verify: false,
        prefill_dequant_cache_mib: 0,
        ranks: [rank(0)?, rank(1)?],
        split: ResidentSplit::DEFAULT,
        checkpoint: env_string("CHECKPOINT")?.into(),
        packs: env_string("PACKS")?.into(),
        cublaslt: env::var_os("HY4_RESIDENT_CUBLASLT").map(Into::into),
        experimental_prefill,
        experimental_ordered_prefill: flag("HY4_RESIDENT_ORDERED_PREFILL")? || flag("HY4_RESIDENT_REUSE_KV_PREFILL")?,
        reuse_kv_prefill: flag("HY4_RESIDENT_REUSE_KV_PREFILL")?,
        rope_phase_cache,
        strict_q1: flag("HY4_RESIDENT_STRICT_Q1")?,
        fidelity: fidelity()?,
        fast_decode: false,
    };
    config.inspect()?;
    let selected = env_string("DEVICES")?;
    let (a, b) = selected
        .split_once(',')
        .ok_or("expected two CUDA device ordinals")?;
    let a = Context::new(a.trim().parse::<i32>().map_err(err)?).map_err(err)?;
    let b = Context::new(b.trim().parse::<i32>().map_err(err)?).map_err(err)?;
    println!(
        "{}",
        json!({"math_version":MATH_VERSION,"target_math":if config.math_mode()?.ordered(){"ordered-fidelity"}else{"native"},
        "experimental_ordered_prefill":config.experimental_ordered_prefill,"strict_q1":config.strict_q1,
        "reuse_kv_prefill":config.reuse_kv_prefill,"reuse_prefill_manifest_sha256":config.reuse_kv_prefill.then_some(REUSE_PREFILL_MANIFEST_SHA256),
        "reuse_prefill_cubin_sha256":config.reuse_kv_prefill.then_some(REUSE_PREFILL_CUBIN_SHA256),
        "direct_q1_manifest_sha256":config.strict_q1.then_some(DIRECT_Q1_MANIFEST_SHA256),"direct_q1_cubin_sha256":config.strict_q1.then_some(DIRECT_Q1_CUBIN_SHA256),
        "ordered_prefill_manifest_sha256":config.experimental_ordered_prefill.then_some(ORDERED_PREFILL_MANIFEST_SHA256),
        "ordered_prefill_cubin_sha256":config.experimental_ordered_prefill.then_some(ORDERED_PREFILL_CUBIN_SHA256),
        "experimental_tiled_prefill":config.experimental_prefill,"rank_manifest_sha256":config.ranks.each_ref().map(|r|&r.manifest_sha256)})
    );
    Ok((config, [a, b]))
}

#[test]
#[ignore = "requires independently authenticated target packs, a production BF16 oracle and two selected SM80 GPUs"]
fn resident_target_matches_production_capture() -> Result<(), String> {
    let oracle = PathBuf::from(env_string("ORACLE")?);
    let checked = env_oracle(&oracle)?;
    let capture = checked.restore()?;
    if capture.arithmetic() != Some(Arithmetic::Bf16)
        || capture.math_version().tag() != MATH_VERSION
        || capture.next_layer() != LAYERS
    {
        return Err(format!(
            "expected a pinned {MATH_VERSION} BF16 capture after all {LAYERS} layers"
        ));
    }
    let ids: Vec<u32> = capture
        .tokens()
        .iter()
        .map(|&i| u32::try_from(i).map_err(err))
        .collect::<Result<_, _>>()?;
    if !(1..=16_384).contains(&ids.len()) {
        return Err("the paired replay needs a capture of 1..=16384 target tokens".into());
    }
    let split = checked.streams(DEFAULT_SPLIT)?;
    println!(
        "{}",
        json!({"oracle":oracle,"math_version":MATH_VERSION,"token_ids":ids,"rank0_boundary_available":split.is_some(),"rank1_boundary_available":true})
    );
    let mut expected = Expected {
        ids: &ids,
        split,
        final_streams: capture.streams(),
        failures: Vec::new(),
        hidden: capture
            .output_f32("target.hidden")
            .ok_or("missing target.hidden")?
            .1,
        logits: capture
            .output_f32("target.logits")
            .ok_or("missing target.logits")?
            .1,
    };
    let (config, [a, b]) = rank_config_and_devices()?;
    let layout = CacheLayout::new(16_384, 16, 0, 64).map_err(err)?;
    let mut target = ResidentTarget::load([&a, &b], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    let (slot, _) = store.open(&mut target, 0, &[]).map_err(err)?;
    let (other, _) = store.open(&mut target, 0, &[]).map_err(err)?;
    if ids.len() == 1 {
        let left = store.begin_prefill(&mut target, slot, &ids).map_err(err)?;
        let right = store.begin_prefill(&mut target, other, &ids).map_err(err)?;
        let a = store.target(left).map_err(err)?;
        let b = store.target(right).map_err(err)?;
        let pair = target.forward_pair_observed::<false, _>(
            &a,
            &b,
            HeadRows::All,
            |_, _| (),
            |p, d, i, v| expected.boundary(p, d, i, v),
        )?;
        expected.rows(&target, &a, &pair[0], 0, 1)?;
        expected.rows(&target, &b, &pair[1], 0, 1)?;
        store
            .finish(&mut target, left, Decision::Prefill)
            .map_err(err)?;
        store
            .finish(&mut target, right, Decision::Prefill)
            .map_err(err)?;
        let past = store.committed(slot).map_err(err)?;
        expected.record(compare(
            "slot.0.committed.head",
            &target.cached_head::<false>(&past)?,
            expected.logits,
            VOCAB,
            0,
        ));
        let past = store.committed(other).map_err(err)?;
        expected.record(compare(
            "slot.1.committed.head",
            &target.cached_head::<false>(&past)?,
            expected.logits,
            VOCAB,
            0,
        ));
        target.drain()?;
        return expected.finish();
    }
    let end = ids.len().saturating_sub(3).max(1);
    for (batch, tokens) in ids[..end].chunks(64).enumerate() {
        let ticket = store
            .begin_prefill(&mut target, slot, tokens)
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        let logits = expected.single(&mut target, &plan, HeadRows::All)?;
        expected.rows(&target, &plan, &logits, batch * 64, tokens.len())?;
        store
            .finish(&mut target, ticket, Decision::Prefill)
            .map_err(err)?;
    }
    // Row zero is the old anchor. Include a deliberately wrong final draft, commit only
    // known input rows, then replay the actual correction as the next pending anchor.
    let known = (ids.len() - end).saturating_sub(1).max(1);
    let correction = ids
        .get(end + known)
        .copied()
        .unwrap_or_else(|| greedy(&expected.logits[(ids.len() - 1) * VOCAB..]) as u32);
    let mut drafts = ids[end + 1..end + known].to_vec();
    drafts.push(if correction == 17 { 18 } else { 17 });
    let step = store
        .begin_verify(&mut target, slot, ids[end], &drafts)
        .map_err(err)?;
    let other_rows = 3.min(ids.len());
    let independent = store
        .begin_prefill(&mut target, other, &ids[..other_rows])
        .map_err(err)?;
    target.set_routing_trace(true);
    let [out, peer] = {
        let left = store.target(step).map_err(err)?;
        let right = store.target(independent).map_err(err)?;
        let pair = target.forward_pair_observed::<false, _>(
            &left,
            &right,
            HeadRows::All,
            |_, _| (),
            |p, d, i, v| expected.boundary(p, d, i, v),
        )?;
        expected.rows(&target, &left, &pair[0], end, known)?;
        expected.rows(&target, &right, &pair[1], 0, other_rows)?;
        pair
    };
    assert_eq!(out.len(), (known + 1) * VOCAB);
    assert_eq!(peer.len(), other_rows * VOCAB);
    for (ticket, rows) in [(step, known + 1), (independent, other_rows)] {
        let layers = target
            .take_routing_trace(ticket)
            .ok_or("missing per-ticket physical expert IDs")?;
        assert_eq!(layers.len(), LAYERS - 1);
        for union in layers {
            assert!(
                (16..=16 * rows).contains(&union.len())
                    && union.iter().all(|&x| x < 512)
                    && union.windows(2).all(|p| p[0] < p[1])
            );
        }
    }
    target.set_routing_trace(false);
    let commit = store
        .finish(
            &mut target,
            step,
            Decision::Verify {
                accepted_drafts: known - 1,
                next_anchor: correction,
            },
        )
        .map_err(err)?;
    assert_eq!(
        (commit.end, commit.pending_anchor),
        (end + known, Some(correction))
    );
    store
        .finish(&mut target, independent, Decision::Prefill)
        .map_err(err)?;
    let past = store.committed(slot).map_err(err)?;
    let last = commit.end - 1;
    expected.record(compare(
        "slot.0.committed.head",
        &target.cached_head::<false>(&past)?,
        &expected.logits[last * VOCAB..(last + 1) * VOCAB],
        VOCAB,
        last,
    ));
    let peer_last = other_rows - 1;
    let past = store.committed(other).map_err(err)?;
    expected.record(compare(
        "slot.1.committed.head",
        &target.cached_head::<false>(&past)?,
        &expected.logits[peer_last * VOCAB..(peer_last + 1) * VOCAB],
        VOCAB,
        peer_last,
    ));
    if commit.end < ids.len() {
        let step = store
            .begin_verify(&mut target, slot, correction, &[])
            .map_err(err)?;
        let plan = store.target(step).map_err(err)?;
        let logits = expected.single(&mut target, &plan, HeadRows::Last)?;
        expected.rows(&target, &plan, &logits, commit.end, 1)?;
        store
            .finish(
                &mut target,
                step,
                Decision::Verify {
                    accepted_drafts: 0,
                    next_anchor: greedy(&logits) as u32,
                },
            )
            .map_err(err)?;
    }
    target.drain()?;
    expected.finish()
}

/// Compare each residual-lane output of an authenticated native rank-zero slice. The same
/// loader and graph run here and in serving. Limiting the diagnostic to a single block
/// keeps its input independent of any previous CUDA launch or cache publication.
#[test]
#[ignore = "requires a checked rank-zero slice, a production capture with layer streams, and one selected SM80 device"]
fn resident_rank_slice_matches_production_streams() -> Result<(), String> {
    let oracle = PathBuf::from(env_string("ORACLE")?);
    let physical = env_string("DEVICE")?.parse::<i32>().map_err(err)?;
    let mode = mode()?;
    let checked = env_oracle(&oracle)?;
    with_slice(|source, packs, layers| {
        let first = checked.restore_at(1)?;
        if first.arithmetic() != Some(Arithmetic::Bf16)
            || first.math_version().tag() != MATH_VERSION
        {
            return Err("resident layer replay requires a production BF16 capture".into());
        }
        let ids = first
            .tokens()
            .iter()
            .map(|&i| u32::try_from(i).map_err(err))
            .collect::<Result<Vec<_>, _>>()?;
        let ctx = Context::new(physical).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, ids.len()).map_err(err)?;
        let library = env::var_os("HY4_RESIDENT_CUBLASLT").map(PathBuf::from);
        let blas = Blas::new(&ctx, library.as_deref()).map_err(err)?;
        let mut rank = Rank::from_source(&ctx, 0, &layout, 0..layers, source, packs, mode, blas)?;
        let mut input = Input::new(&ctx, source.host_tensors().clone(), layout.max_stage_rows())?;
        let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
        let (slot, _) = store.open(&mut NoCopies, 0, &[]).map_err(err)?;
        let ticket = store
            .begin_prefill(&mut NoCopies, slot, &ids)
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        input.embed(&rank.dev, &rank.graph.scratch, &plan)?;
        let width = STREAMS * HIDDEN;
        let n = ids.len() * width;
        let host = ctx.allocate_pinned::<u16>(n).map_err(err)?;
        let mut failures = Vec::new();
        rank.graph
            .forward_observed(&rank.dev, &plan, None, |layer, streams| {
                rank.dev
                    .stream
                    .copy_to_host_range_len(streams, 0, &host, n)
                    .map_err(err)?;
                let actual = host
                    .as_slice()
                    .map_err(err)?
                    .iter()
                    .map(|&v| f32::from_bits(u32::from(v) << 16))
                    .collect::<Vec<_>>();
                if let Err(e) = compare(
                    &format!("layer.{layer}.streams"),
                    &actual,
                    &checked
                        .streams(layer + 1)?
                        .ok_or("capture lacks requested layer streams")?,
                    width,
                    0,
                ) {
                    failures.push(e);
                }
                Ok(())
            })?;
        rank.dev.stream.synchronize().map_err(err)?;
        store.discard(ticket).map_err(err)?;
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join(", "))
        }
    })
}

/// Exercise the resident cache after the short-prefix diagnostic's limit, starting from real embeddings.
/// Reuse a retained cut, reject different suffixes, then compare both slots at identical causal rows.
/// A length of 2048 exercises the transition into compressed index scoring on the next block.
#[test]
#[ignore = "requires complete authenticated target packages and two selected physical SM80 devices"]
fn resident_cache_replays_beyond_128_tokens() -> Result<(), String> {
    let prefix_rows = match env::var("HY4_RESIDENT_REPLAY_PREFIX_ROWS") {
        Ok(v) => v.parse::<usize>().map_err(err)?,
        Err(env::VarError::NotPresent) => 128,
        Err(e) => return Err(e.to_string()),
    };
    if !(128..=16_320).contains(&prefix_rows) || !prefix_rows.is_multiple_of(64) {
        return Err(
            "HY4_RESIDENT_REPLAY_PREFIX_ROWS must be a multiple of 64 in 128..=16320".into(),
        );
    }
    let (config, [a, b]) = rank_config_and_devices()?;
    let layout = CacheLayout::new(16_384, 16, 1, 64).map_err(err)?;
    let mut target = ResidentTarget::load([&a, &b], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    let failed = retained_replay(&mut target, &mut store, prefix_rows)?;
    if failed == 0 {
        Ok(())
    } else {
        Err(format!("{failed} retained-prefix comparisons failed"))
    }
}

fn retained_replay(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    prefix_rows: usize,
) -> Result<usize, String> {
    let mut failures = 0;
    let (slot, _) = store.open(target, 0, &[]).map_err(err)?;
    let ids: Vec<_> = (0..prefix_rows)
        .map(|i| {
            if i == 0 {
                120000
            } else {
                (1 + (i * 149) % 104729) as u32
            }
        })
        .collect();
    for chunk in ids.chunks(64) {
        let t = store.begin_prefill(target, slot, chunk).map_err(err)?;
        target.forward(&store.target(t).map_err(err)?, HeadRows::None)?;
        store.finish(target, t, Decision::Prefill).map_err(err)?;
    }
    store.retain(target, slot).map_err(err)?;
    let (other, hit) = store.open(target, 0, &ids).map_err(err)?;
    assert_eq!(hit, prefix_rows);
    // An identical complete query keeps every expert subbatch shape equal. This
    // directly checks the physical prefix restore before comparing alternative futures.
    let a = store
        .begin_verify(target, slot, 42, &[99, 17])
        .map_err(err)?;
    let b = store
        .begin_verify(target, other, 42, &[99, 17])
        .map_err(err)?;
    let [original, restored] = target.forward_pair(
        &store.target(a).map_err(err)?,
        &store.target(b).map_err(err)?,
        HeadRows::All,
    )?;
    let different = original
        .iter()
        .zip(&restored)
        .filter(|(l, r)| l.to_bits() != r.to_bits())
        .count();
    if original.len() != 3 * VOCAB || restored.len() != original.len() {
        return Err("bad retained exact-query head extent".into());
    }
    let matched_failures = usize::from(different != 0);
    println!(
        "{}",
        json!({"phase":format!("retained.{prefix_rows}"),"stage":"matched_query_after_prefix_restore",
        "compared_rows":3,"input_tokens":[42,99,17],"comparison":"bitwise_fp32","compared_logits":original.len(),"different_logits":different})
    );
    store.discard(a).map_err(err)?;
    store.discard(b).map_err(err)?;
    let left = store
        .begin_verify(target, slot, 42, &[99, 17])
        .map_err(err)?;
    let right = store
        .begin_verify(target, other, 42, &[99, 29])
        .map_err(err)?;
    let [la, lb] = target.forward_pair(
        &store.target(left).map_err(err)?,
        &store.target(right).map_err(err)?,
        HeadRows::All,
    )?;
    failures += usize::from(
        compare(
            &format!("retained.{prefix_rows}.changed_future_control::shared_rows_before_rejection"),
            &la[..2 * VOCAB],
            &lb[..2 * VOCAB],
            VOCAB,
            prefix_rows,
        )
        .is_err(),
    );
    let c = store
        .finish(
            target,
            left,
            Decision::Verify {
                accepted_drafts: 1,
                next_anchor: 80,
            },
        )
        .map_err(err)?;
    assert_eq!(c.end, prefix_rows + 2);
    let c = store
        .finish(
            target,
            right,
            Decision::Verify {
                accepted_drafts: 0,
                next_anchor: 99,
            },
        )
        .map_err(err)?;
    assert_eq!(c.end, prefix_rows + 1);
    // Same total query size, different operands and potentially different per-expert
    // subbatch sizes. Keep these historical shape controls distinct from exact restore.
    let replay = store
        .begin_verify(target, other, 99, &[73, 11])
        .map_err(err)?;
    let corrected = target.forward(&store.target(replay).map_err(err)?, HeadRows::All)?;
    failures += usize::from(
        compare(
            &format!("retained.{prefix_rows}.changed_future_control::correction_replay"),
            &corrected[..VOCAB],
            &la[VOCAB..2 * VOCAB],
            VOCAB,
            prefix_rows + 1,
        )
        .is_err(),
    );
    store
        .finish(
            target,
            replay,
            Decision::Verify {
                accepted_drafts: 0,
                next_anchor: 80,
            },
        )
        .map_err(err)?;
    let left = store.begin_verify(target, slot, 80, &[]).map_err(err)?;
    let right = store.begin_verify(target, other, 80, &[]).map_err(err)?;
    let [la, lb] = target.forward_pair(
        &store.target(left).map_err(err)?,
        &store.target(right).map_err(err)?,
        HeadRows::All,
    )?;
    failures += usize::from(
        compare(
            &format!("retained.{prefix_rows}.changed_future_control::post_rollback_logits"),
            &la,
            &lb,
            VOCAB,
            prefix_rows + 2,
        )
        .is_err(),
    );
    for t in [left, right] {
        let commit = store
            .finish(
                target,
                t,
                Decision::Verify {
                    accepted_drafts: 0,
                    next_anchor: greedy(&la) as u32,
                },
            )
            .map_err(err)?;
        assert_eq!(commit.end, prefix_rows + 3);
    }
    println!(
        "{}",
        json!({"gate":"long_prefix_cache_replay","restored_rows":hit,"committed_rows":prefix_rows+3,"matched_query_failures":matched_failures,"changed_future_control_failures":failures,"math_version":MATH_VERSION})
    );
    store.cancel(slot).map_err(err)?;
    store.cancel(other).map_err(err)?;
    target.drain()?;
    Ok(matched_failures + failures)
}
