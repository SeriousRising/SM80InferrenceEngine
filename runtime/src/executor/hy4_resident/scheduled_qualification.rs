//! Compare an actual discarded target submission with an untouched slot. Both slots then
//! run the same two-row continuation. Each also has an independent eager CPU reference.
use super::*;
use crate::hy4_cache::{Committed, DFLY_LAYERS, DSA_LAYERS, GROUP};

pub(super) struct NoSpec {
    pub(super) prefix: String,
    pub(super) reference: String,
    pub(super) terminal_reference: String,
}

fn exact(
    phase: &str,
    stage: &str,
    left: impl ExactSizeIterator<Item = u32>,
    right: impl ExactSizeIterator<Item = u32>,
) -> Result<usize, String> {
    let n = left.len();
    if right.len() != n || n == 0 {
        return Err(format!(
            "{phase}/{stage}: invalid bitwise comparison extents"
        ));
    }
    let mut differences = 0;
    let mut first = None;
    for (i, (a, b)) in left.zip(right).enumerate() {
        if a != b {
            differences += 1;
            first.get_or_insert((i, a, b));
        }
    }
    println!(
        "{}",
        json!({"phase":phase,"stage":stage,"comparison":"bitwise_spec_vs_clean",
        "elements":n,"different_coordinates":differences,"first_different_coordinate_and_words":first})
    );
    Ok(usize::from(differences != 0))
}

pub(super) struct Bitwise {
    pending: Option<BTreeMap<usize, Vec<u16>>>,
    failures: usize,
    checked_layers: usize,
}
impl Bitwise {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            pending: enabled.then(BTreeMap::new),
            failures: 0,
            checked_layers: 0,
        }
    }

    pub(super) fn layer(
        &mut self,
        phase: &str,
        lane: usize,
        layer: usize,
        got: &[f32],
    ) -> Result<(), String> {
        let Some(pending) = self.pending.as_mut() else {
            return Ok(());
        };
        // read_streams widens BF16 exactly. Keep only its original 16 bits per coordinate.
        let words = got.iter().map(|v| (v.to_bits() >> 16) as u16);
        if lane == 0 {
            if pending.insert(layer, words.collect()).is_some() {
                return Err(format!(
                    "duplicate observation of {phase} lane 0 layer {layer}"
                ));
            }
        } else {
            let left = pending
                .remove(&layer)
                .ok_or("second lane submitted before its paired layer")?;
            self.failures += exact(
                phase,
                &format!("layer.{layer}.streams.spec_vs_clean"),
                left.into_iter().map(u32::from),
                words.map(u32::from),
            )?;
            self.checked_layers += 1;
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        phase: &str,
        h0: &[f32],
        h1: &[f32],
        out: &[Vec<f32>; 2],
    ) -> Result<usize, String> {
        let Some(pending) = self.pending else {
            return Ok(0);
        };
        if !pending.is_empty() || self.checked_layers != LAYERS {
            return Err("incomplete bitwise layer comparison".into());
        }
        let mut failures = self.failures;
        for (stage, left, right) in [
            ("target.hidden.spec_vs_clean", h0, h1),
            (
                "target.logits.spec_vs_clean",
                out[0].as_slice(),
                out[1].as_slice(),
            ),
        ] {
            failures += exact(
                phase,
                stage,
                left.iter().map(|v| v.to_bits()),
                right.iter().map(|v| v.to_bits()),
            )?;
        }
        Ok(failures)
    }
}

pub(super) fn terminal(
    phase: &str,
    lane: usize,
    oracle: &Oracle,
    hidden: &[f32],
    logits: &[f32],
) -> Result<usize, String> {
    let last = oracle
        .ids
        .len()
        .checked_sub(1)
        .ok_or("empty terminal reference")?;
    let mut failures = 0;
    for (key, got, width) in [
        ("target.hidden", hidden, HIDDEN),
        ("target.logits", logits, VOCAB),
    ] {
        let want = oracle
            .boundary
            .output_f32(key)
            .ok_or("missing terminal tensor")?
            .1;
        failures += usize::from(
            compare(
                &format!("{phase}.terminal::lane.{lane}.{key}"),
                got,
                &want[last * width..],
                width,
                last,
            )
            .is_err(),
        );
    }
    Ok(failures)
}

/// Read each committed logical row and the exact five selections available to DFly.
/// Each reference contains the actual retained history of its own HF branch.
pub(super) fn published_history(
    target: &ResidentTarget<'_>,
    past: &Committed<'_>,
    oracle: &Oracle,
    phase: &str,
    lane: usize,
) -> Result<usize, String> {
    let mut errors = 0;
    for (draft, layer) in DFLY_LAYERS.into_iter().enumerate() {
        let mut latent = Vec::with_capacity(past.len() * 512);
        let mut rope = Vec::with_capacity(past.len() * 64);
        for row in 0..past.len() {
            let data = bytes(
                target,
                past.kv(layer, row).ok_or("missing committed target KV")?,
            )?;
            if data.len() != crate::hy4_cache::KV_BYTES {
                return Err("invalid committed KV size".into());
            }
            let mut bf = data
                .chunks_exact(2)
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16));
            latent.extend(bf.by_ref().take(512));
            rope.extend(bf);
        }
        for (part, got, width) in [("latent", &latent, 512), ("rope", &rope, 64)] {
            let key = format!("history.{layer}.{part}");
            let (_, want) = oracle
                .boundary
                .output_f32(&key)
                .ok_or_else(|| format!("missing independent {key}"))?;
            errors += usize::from(
                compare(
                    &format!("{phase}.published::lane.{lane}.{key}"),
                    got,
                    want,
                    width,
                    0,
                )
                .is_err(),
            );
        }
        let selected = bytes(
            target,
            past.draft_selection(draft)
                .ok_or("missing committed target selection")?,
        )?;
        if selected.len() != crate::hy4_cache::SELECTED_GROUPS * 4 {
            return Err("invalid selection size".into());
        }
        let groups = selected
            .chunks_exact(4)
            .map(|v| i32::from_le_bytes(v.try_into().unwrap()));
        let mut got = Vec::new();
        let (mut padding, mut valid) = (false, true);
        for group in groups {
            if group == -1 {
                padding = true;
                continue;
            }
            if let Some(tokens) = past.selected_tokens(group) {
                valid &= !padding;
                got.extend(tokens.map(|n| n as i64));
            } else {
                valid = false;
            }
        }
        let key = format!("history.{layer}.selected");
        let (_, want) = oracle
            .boundary
            .output_i64(&key)
            .ok_or_else(|| format!("missing independent {key}"))?;
        let pass = valid && got == want;
        errors += usize::from(!pass);
        println!(
            "{}",
            json!({"phase":format!("{phase}.published"),"stage":format!("lane.{lane}.{key}"),
            "comparison":"exact_logical_token_ids","expected":want,"actual":got,"valid_group_padding":valid,"passed":pass})
        );
    }
    Ok(errors)
}

fn bytes(target: &ResidentTarget<'_>, span: Span) -> Result<Vec<u8>, String> {
    let dev = &target.ranks.get(span.rank).ok_or("bad cache rank")?.dev;
    let range = dev.cache_range(span)?;
    if range.is_empty() {
        return Ok(Vec::new());
    }
    let host = dev.ctx.allocate_pinned::<u8>(range.len()).map_err(err)?;
    dev.stream
        .copy_to_host_range_len(&dev.cache, range.start, &host, range.len())
        .map_err(err)?;
    Ok(host.as_slice().map_err(err)?.to_vec())
}

pub(super) fn cache(
    target: &ResidentTarget<'_>,
    a: &Committed<'_>,
    b: &Committed<'_>,
    phase: &str,
) -> Result<usize, String> {
    let metadata = a.len() == b.len()
        && a.origin() == b.origin()
        && a.history() == b.history()
        && a.pending_anchor() == b.pending_anchor();
    let mut spans = 0;
    let mut compared = 0;
    let mut differences = 0;
    let mut first = None;
    let mut field = |name: String, left: Option<Span>, right: Option<Span>| -> Result<(), String> {
        let (a, b) = match (left, right) {
            (None, None) => {
                return Err(format!(
                    "{phase}/{name}: missing committed field on both slots"
                ));
            }
            (Some(a), Some(b)) if a.rank == b.rank && a.bytes == b.bytes => (a, b),
            other => {
                return Err(format!(
                    "{phase}/{name}: inconsistent physical span extents {other:?}"
                ));
            }
        };
        let x = bytes(target, a)?;
        let y = bytes(target, b)?;
        spans += 1;
        compared += x.len();
        for (i, (&p, &q)) in x.iter().zip(&y).enumerate() {
            if p != q {
                differences += 1;
                first.get_or_insert_with(|| json!({"field":name,"byte":i,"spec":p,"clean":q}));
            }
        }
        Ok(())
    };
    for layer in 0..LAYERS {
        for row in 0..a.len().min(b.len()) {
            field(
                format!("layer.{layer}.kv.{row}"),
                a.kv(layer, row),
                b.kv(layer, row),
            )?;
        }
    }
    for layer in DSA_LAYERS {
        for group in 0..a.len().min(b.len()) / GROUP {
            field(
                format!("layer.{layer}.pooled.{group}"),
                a.pooled(layer, group),
                b.pooled(layer, group),
            )?;
        }
        if !a.len().is_multiple_of(GROUP) || !b.len().is_multiple_of(GROUP) {
            field(
                format!("layer.{layer}.pending_keys"),
                a.pending_keys(layer),
                b.pending_keys(layer),
            )?;
        }
    }
    for (i, layer) in DFLY_LAYERS.iter().enumerate() {
        field(
            format!("layer.{layer}.draft_selection"),
            a.draft_selection(i),
            b.draft_selection(i),
        )?;
    }
    field("target.hidden".into(), a.hidden(), b.hidden())?;
    println!(
        "{}",
        json!({"phase":phase,"stage":"committed_cache.spec_vs_clean","comparison":"bitwise_spec_vs_clean",
        "metadata_equal":metadata,"left_length":a.len(),"right_length":b.len(),"checked_spans":spans,
        "checked_bytes":compared,"different_bytes":differences,"first_different":first})
    );
    Ok(usize::from(!metadata || differences != 0))
}

pub(super) fn clean(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    suite: &Suite,
    c: &NoSpec,
) -> Result<FailedStages, String> {
    let slots = fresh_two(target, store)?;
    let tag = format!("no_spec.{}.{}", c.prefix, c.reference);
    let run = |target: &mut ResidentTarget<'_>,
               store: &mut CacheStore,
               oracle: &Oracle,
               start: usize,
               name: &str|
     -> Result<FailedStages, String> {
        let tokens = &oracle.ids[start..];
        let tickets = [
            store.begin_prefill(target, slots[0], tokens).map_err(err)?,
            store.begin_prefill(target, slots[1], tokens).map_err(err)?,
        ];
        let n = pair(target, store, tickets, [oracle, oracle], name, true)?;
        for t in tickets {
            store.finish(target, t, Decision::Prefill).map_err(err)?;
        }
        Ok(n)
    };
    let prefix = suite.cases[&c.prefix].open()?;
    let start = prefix.ids.len();
    let mut failures = run(target, store, &prefix, 0, &format!("{tag}.prefix"))?;
    drop(prefix);
    let reference = suite.cases[&c.reference].open()?;
    let anchor = reference.ids[start];
    let discarded = store
        .begin_verify(target, slots[0], anchor, &[71, 89])
        .map_err(err)?;
    println!(
        "{}",
        json!({"phase":tag,"stage":"speculate_and_discard","slot":slots[0].index(),"clean_slot":slots[1].index(),
        "past_rows":start,"query_rows":3,"input_tokens":[anchor,71,89],"committed_rows":0})
    );
    // Execute the same full verification path, including its vocabulary head, then discard.
    target.forward(&store.target(discarded).map_err(err)?, HeadRows::All)?;
    store.discard(discarded).map_err(err)?;
    let inspect =
        |target: &ResidentTarget<'_>, store: &CacheStore, name: &str| -> Result<usize, String> {
            cache(
                target,
                &store.committed(slots[0]).map_err(err)?,
                &store.committed(slots[1]).map_err(err)?,
                name,
            )
        };
    failures.bitwise += inspect(target, store, &format!("{tag}.after_discard"))?;
    let continued = run(
        target,
        store,
        &reference,
        start,
        &format!("{tag}.ordinary_continuation"),
    )?;
    failures.reference += continued.reference;
    failures.bitwise += continued.bitwise;
    drop(reference);
    failures.bitwise += inspect(target, store, &format!("{tag}.after_commit"))?;
    let reference = suite.cases[&c.terminal_reference].open()?;
    let mut heads = Vec::with_capacity(2);
    for (lane, slot) in slots.into_iter().enumerate() {
        let past = store.committed(slot).map_err(err)?;
        let hidden = read_hidden(
            target,
            past.hidden()
                .ok_or("missing committed clean-control hidden")?,
        )?;
        let logits = target.cached_head::<false>(&past)?;
        failures.reference += published_history(target, &past, &reference, &tag, lane)?;
        failures.reference += terminal(&tag, lane, &reference, &hidden, &logits)?;
        heads.push(logits);
        store.cancel(slot).map_err(err)?;
    }
    failures.bitwise += exact(
        &tag,
        "terminal.target.logits.spec_vs_clean",
        heads[0].iter().map(|v| v.to_bits()),
        heads[1].iter().map(|v| v.to_bits()),
    )?;
    Ok(failures)
}

#[test]
fn bitwise_clean_control_detects_smaller_than_bf16_tolerance() {
    let bits = 1f32.to_bits();
    assert_eq!(
        exact("test", "logits", [bits].into_iter(), [bits + 1].into_iter()),
        Ok(1)
    );
    assert_eq!(
        exact("test", "same", [bits].into_iter(), [bits].into_iter()),
        Ok(0)
    );
    assert!(exact("test", "missing", [bits].into_iter(), [].into_iter()).is_err());
}

pub(super) fn cpu(meta: &Value) -> Result<Value, String> {
    match meta.get("cpu_provenance") {
        None => Ok(Value::Null),
        Some(v) => serde_json::from_str(string(v)?).map_err(err),
    }
}

fn call(past: usize, query: &[u32], retained: usize) -> Value {
    json!({"past":past,"query":query,"head_rows":query.len(),"retained_query_rows":retained})
}

pub(super) fn schedule(
    meta: &Value,
    expected: &[Value],
    terminal: bool,
    cpu_reference: &Value,
) -> Result<(), String> {
    if meta["schedule_schema"] != "hy4-hf-schedule-v1" {
        return Err("matched incremental qualification needs an authenticated HF schedule".into());
    }
    let name = string(&meta["schedule_case"])?;
    let head = if terminal {
        "q1-last-row"
    } else {
        "original-query"
    };
    if meta["schedule_terminal_head"] != head {
        return Err(format!("{name}: expected terminal head {head}"));
    }
    let calls: Vec<Value> = serde_json::from_str(string(&meta["schedule_calls"])?).map_err(err)?;
    if calls.len() != expected.len() {
        return Err(format!("{name}: wrong number of HF query calls"));
    }
    for (i, (actual, want)) in calls.iter().zip(expected).enumerate() {
        string(&actual["name"])?;
        for key in ["past", "query", "head_rows", "retained_query_rows"] {
            if actual[key] != want[key] {
                return Err(format!(
                    "{name}: HF call {i} {key} differs: {} versus {}",
                    actual[key], want[key]
                ));
            }
        }
    }
    let actual = cpu(meta)?;
    if actual["aten_isa"].as_str().is_none_or(str::is_empty)
        || actual["intraop_threads"].as_u64().is_none_or(|n| n == 0)
        || &actual != cpu_reference
    {
        return Err(format!(
            "{name}: mismatched or incomplete CPU arithmetic provenance in scheduled reference"
        ));
    }
    Ok(())
}

pub(super) fn whole(meta: &Value, ids: &[u32]) -> Result<(), String> {
    schedule(meta, &[call(0, ids, ids.len())], false, &cpu(meta)?)
}

pub(super) fn rollback_references(
    r: &Rollback,
    prefix: &[u32],
    full: &[u32],
    meta: &BTreeMap<String, Value>,
) -> Result<(), String> {
    let start = prefix.len();
    let bos = call(0, prefix, start);
    let cpu = cpu(&meta[&r.prefix])?;
    schedule(&meta[&r.prefix], std::slice::from_ref(&bos), false, &cpu)?;
    let verify_a = call(start, &padded(full, start, 71), full.len() - start);
    let verify_b = call(start, &padded(full, start, 89), full.len() - start);
    let b_anchor = call(start, &padded(full, start, 89), 1);
    let accepted = [bos.clone(), verify_a];
    let rejected = [bos.clone(), verify_b];
    let replay = [
        bos.clone(),
        b_anchor.clone(),
        call(
            start + 1,
            &padded(full, start + 1, 71),
            full.len() - start - 1,
        ),
    ];
    let fork = [
        bos,
        b_anchor,
        call(
            start + 1,
            &padded(full, start + 1, 89),
            full.len() - start - 1,
        ),
    ];
    let terminals = r
        .terminal_reference
        .as_ref()
        .ok_or("missing terminal references")?;
    for (name, calls, terminal) in [
        (&r.verify_reference[0], &accepted[..], false),
        (&r.verify_reference[1], &rejected[..], false),
        (&r.replay_reference[0], &replay[..], false),
        (&r.replay_reference[1], &fork[..], false),
        (&terminals[0], &accepted[..], true),
        (&terminals[1], &replay[..], true),
        (&terminals[2], &fork[..], true),
    ] {
        schedule(&meta[name], calls, terminal, &cpu)?;
    }
    Ok(())
}

pub(super) fn clean_references(
    c: &NoSpec,
    prefix: &[u32],
    full: &[u32],
    meta: &BTreeMap<String, Value>,
) -> Result<(), String> {
    let bos = call(0, prefix, prefix.len());
    let cpu = cpu(&meta[&c.prefix])?;
    schedule(&meta[&c.prefix], std::slice::from_ref(&bos), false, &cpu)?;
    let continued = [
        bos,
        call(
            prefix.len(),
            &full[prefix.len()..],
            full.len() - prefix.len(),
        ),
    ];
    schedule(&meta[&c.reference], &continued, false, &cpu)?;
    schedule(&meta[&c.terminal_reference], &continued, true, &cpu)
}

#[test]
fn schedules_bind_past_filler_retention_head_and_cpu_before_device_load() {
    let cpu = json!({"cpu_name":"fixture","aten_isa":"AVX512","intraop_threads":3});
    let crop = call(1, &[42, 42, 89], 1);
    let parent = call(0, &[120000], 1);
    let expected = [parent.clone(), crop.clone()];
    let mut calls = expected.clone();
    calls[0]["name"] = json!("bos");
    calls[1]["name"] = json!("verify_b");
    let mut meta = json!({"schedule_schema":"hy4-hf-schedule-v1","schedule_case":"fixture",
        "cpu_provenance":cpu.to_string(),"schedule_terminal_head":"original-query","schedule_calls":json!(calls).to_string()});
    assert!(schedule(&meta, &expected, false, &cpu).is_ok());
    for wrong in [
        call(2, &[42, 42, 89], 1),
        call(1, &[42, 42, 71], 1),
        call(1, &[42, 42, 89], 2),
    ] {
        assert!(schedule(&meta, &[parent.clone(), wrong], false, &cpu).is_err());
    }
    assert!(schedule(&meta, &[crop], false, &cpu).is_err());
    assert!(schedule(&meta, &expected, true, &cpu).is_err());
    let other = json!({"cpu_name":"fixture","aten_isa":"AVX2","intraop_threads":3});
    assert!(schedule(&meta, &expected, false, &other).is_err());
    meta["schedule_terminal_head"] = json!("q1-last-row");
    assert!(schedule(&meta, &expected, true, &cpu).is_ok());
}
