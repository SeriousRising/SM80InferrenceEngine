//! Single-load physical test of the actual six-row backend against independently submitted
//! one-row target tickets, the audited HF target, and its frozen dense sampling probability.
use super::*;
use crate::hy4_cache::{DFLY_LAYERS, DSA_LAYERS, GROUP, KV_BYTES, SELECTED_GROUPS};
use crate::hy4_engram::TokenHistory;
use serde_json::Value;

#[path = "q1_reference.rs"]
mod reference;

const STREAM_WIDTH: usize = STREAMS * HIDDEN;
#[derive(Default)]
struct LayerRows {
    streams: Vec<f32>,
    kv: Vec<u8>,
    selected: Vec<u8>,
}
struct Submission {
    layers: Vec<LayerRows>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    errors: usize,
}

fn cache_bytes(dev: &RankDevice<'_>, span: Span) -> Result<Vec<u8>, String> {
    let r = dev.cache_range(span)?;
    let h = dev.ctx.allocate_pinned::<u8>(r.len()).map_err(err)?;
    dev.stream
        .copy_to_host_range_len(&dev.cache, r.start, &h, r.len())
        .map_err(err)?;
    Ok(h.as_slice().map_err(err)?.to_vec())
}

fn selected(ids: &[u8], absolute: usize) -> Result<Vec<usize>, String> {
    if ids.len() != SELECTED_GROUPS * 4 {
        return Err("bad number of staged selected groups".into());
    }
    let mut keys = Vec::new();
    let mut pad = false;
    for raw in ids.chunks_exact(4) {
        let id = i32::from_le_bytes(raw.try_into().unwrap());
        if id == -1 {
            pad = true;
            continue;
        }
        let first = usize::try_from(id)
            .map_err(err)?
            .checked_mul(GROUP)
            .ok_or("group overflow")?;
        if pad || first > absolute {
            return Err("invalid selection padding or future group".into());
        }
        keys.extend(first..(first + GROUP).min(absolute + 1));
    }
    keys.sort_unstable();
    if keys.is_empty() || keys.windows(2).any(|p| p[0] == p[1]) {
        return Err("empty or duplicate selection".into());
    }
    Ok(keys)
}

fn submit<'c>(
    target: &mut ResidentTarget<'c>,
    store: &CacheStore,
    ticket: Ticket,
    independent: bool,
    reference: Option<(&Oracle, Option<&[u8]>)>,
    phase: &str,
) -> Result<Submission, String> {
    let plan = store.target(ticket).map_err(err)?;
    let past = plan.past().len();
    let n = plan.rows().len();
    let end = past + n;
    if let Some((reference, _)) = reference {
        let mut history = TokenHistory::default();
        if end > reference.ids.len()
            || plan.past().origin() != 0
            || plan
                .rows()
                .iter()
                .map(|r| r.token)
                .ne(reference.ids[past..end].iter().copied())
        {
            return Err(
                "submitted Q1 tokens disagree with the scheduled independent reference".into(),
            );
        }
        for (row, &token) in reference.ids[..past].iter().enumerate() {
            history.push(token, Some(row as u32));
        }
        if history != plan.past().history() {
            return Err("committed Q1 n-gram history differs from the reference".into());
        }
    }
    let mut layers = Vec::with_capacity(LAYERS);
    let mut errors = 0;
    let mut observe = |dev: &RankDevice<'c>, i: usize, buf: &DeviceBuffer<'c, u16>| {
        if i != layers.len() {
            return Err("incomplete or out-of-order target layer observations".into());
        }
        let streams = read_streams(dev, buf, n)?;
        if let Some((reference, _)) = reference {
            let expected = reference
                .checked
                .streams(i + 1)?
                .ok_or("missing reference streams")?;
            errors += usize::from(
                compare(
                    &format!("{phase}::layer.{i}.streams"),
                    &streams,
                    &expected[past * STREAM_WIDTH..end * STREAM_WIDTH],
                    STREAM_WIDTH,
                    past,
                )
                .is_err(),
            );
        }
        let kv = cache_bytes(dev, plan.write_kv(i).ok_or("missing staged KV")?)?;
        if kv.len() != n * KV_BYTES {
            return Err("staged KV does not contain every query row".into());
        }
        let mut selected_ids = Vec::new();
        if DSA_LAYERS.contains(&i) {
            selected_ids = cache_bytes(
                dev,
                plan.write_selection(i).ok_or("missing staged selections")?,
            )?;
            if selected_ids.len() != n * SELECTED_GROUPS * 4 {
                return Err("staged selection does not contain every query row".into());
            }
            for (row, group) in selected_ids.chunks_exact(SELECTED_GROUPS * 4).enumerate() {
                let abs = past + row;
                let positions = selected(group, abs)?;
                if let Some((reference, Some(mask))) = reference {
                    let total = reference.ids.len();
                    let off = (abs * LAYERS + i) * total;
                    let want: Vec<_> = mask
                        .get(off..off + total)
                        .ok_or("missing HF visibility row")?
                        .iter()
                        .enumerate()
                        .filter_map(|(k, &v)| (v != 0).then_some(k))
                        .collect();
                    if positions != want {
                        errors += 1;
                        println!(
                            "{}",
                            json!({"phase":phase,"stage":"visibility","layer":i,"row":abs,"actual":positions,"expected":want})
                        );
                    }
                }
                if let Some((reference, _)) = reference
                    && abs + 1 == reference.ids.len()
                {
                    let want = reference
                        .checked
                        .selected_tokens(i)?
                        .ok_or("missing final indexed selection")?;
                    errors += usize::from(
                        positions
                            .iter()
                            .copied()
                            .ne(want.into_iter().map(|v| v as usize)),
                    );
                }
            }
        }
        if let Some((reference, _)) = reference
            && DFLY_LAYERS.contains(&i)
        {
            for (key, offset, w) in [("latent", 0, 512), ("rope", 512, 64)] {
                let field = format!("history.{i}.{key}");
                let want = reference
                    .boundary
                    .output_f32(&field)
                    .ok_or("missing HF history")?
                    .1;
                let mut got = Vec::with_capacity(n * w);
                for row in kv.chunks_exact(KV_BYTES) {
                    got.extend(row[2 * offset..2 * (offset + w)].chunks_exact(2).map(|v| {
                        f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16)
                    }));
                }
                errors += usize::from(
                    compare(
                        &format!("{phase}::{field}"),
                        &got,
                        &want[past * w..end * w],
                        w,
                        past,
                    )
                    .is_err(),
                );
            }
        }
        layers.push(LayerRows {
            streams,
            kv,
            selected: selected_ids,
        });
        Ok(())
    };
    let mut run = |t: &mut ResidentTarget<'c>| {
        t.forward_observed::<false, _>(&plan, HeadRows::All, |_, _| (), &mut observe)
    };
    let logits = if independent {
        target.with_independent_q1(&[&plan], HeadRows::All, run)?
    } else {
        run(target)?
    };
    let hidden = read_hidden(target, plan.write_hidden())?;
    if layers.len() != LAYERS {
        return Err("missing physical target layers".into());
    }
    if let Some((reference, _)) = reference {
        for (key, got, w) in [
            ("target.hidden", &hidden, HIDDEN),
            ("target.logits", &logits, VOCAB),
        ] {
            let want = reference
                .boundary
                .output_f32(key)
                .ok_or("missing reference output")?
                .1;
            let want = &want[past * w..end * w];
            let differing = got
                .iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "{}",
                json!({"phase":phase,"stage":format!("{key}.exact_hf_words"),"past":past,
                "queries":n,"words":got.len(),"differing":differing})
            );
            errors += usize::from(compare(&format!("{phase}::{key}"), got, want, w, past).is_err());
        }
    }
    Ok(Submission {
        layers,
        hidden,
        logits,
        errors,
    })
}

fn bitwise_row(
    batch: &Submission,
    index: usize,
    single: &Submission,
    phase: &str,
) -> Result<usize, String> {
    let mut failed = 0;
    let mut words = 0;
    let mut bytes = 0;
    let mut first = None;
    let mut check = |name: String, diff: Option<usize>| {
        if let Some(column) = diff {
            failed += 1;
            first.get_or_insert_with(|| json!({"field":name,"column":column}));
        }
    };
    let fv = |full: &[f32], one: &[f32]| {
        let a = &full[index * one.len()..(index + 1) * one.len()];
        a.iter()
            .zip(one)
            .position(|(l, r)| l.to_bits() != r.to_bits())
    };
    let bv = |full: &[u8], one: &[u8]| {
        let a = &full[index * one.len()..(index + 1) * one.len()];
        a.iter().zip(one).position(|(l, r)| l != r)
    };
    if single.hidden.len() != HIDDEN
        || single.logits.len() != VOCAB
        || single.layers.len() != LAYERS
        || index >= batch.logits.len() / VOCAB
    {
        return Err("Q1 bitwise comparison extent differs".into());
    }
    for (i, (a, b)) in batch.layers.iter().zip(&single.layers).enumerate() {
        if b.streams.len() != STREAM_WIDTH
            || b.kv.len() != KV_BYTES
            || (DSA_LAYERS.contains(&i) && b.selected.len() != SELECTED_GROUPS * 4)
        {
            return Err("incomplete one-row physical observation".into());
        }
        check(format!("{i}.streams"), fv(&a.streams, &b.streams));
        words += b.streams.len();
        check(format!("{i}.kv"), bv(&a.kv, &b.kv));
        bytes += b.kv.len();
        check(format!("{i}.selected"), bv(&a.selected, &b.selected));
        bytes += b.selected.len();
    }
    check("hidden".into(), fv(&batch.hidden, &single.hidden));
    words += HIDDEN;
    check("logits".into(), fv(&batch.logits, &single.logits));
    words += VOCAB;
    println!(
        "{}",
        json!({"phase":phase,"row":index,"stage":"single_ticket_vs_true_q1","checked_float_words":words,
        "checked_kv_and_selected_bytes":bytes,"checked_logits":VOCAB,"failed_fields":failed,"first":first})
    );
    Ok(failed)
}

fn run_case(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    f: reference::Fixture,
    name: &str,
) -> Result<FailedStages, String> {
    let ids = &f.full.ids;
    let tag = |s: &str| format!("independent_q1.{name}.{s}");
    let (batch, _) = store.open(target, 0, &[]).map_err(err)?;
    let start = store.begin_prefill(target, batch, &ids[..1]).map_err(err)?;
    let mut failures = FailedStages::default();
    failures.reference += submit(
        target,
        store,
        start,
        false,
        Some((&f.full, Some(&f.visible))),
        &tag("bos"),
    )?
    .errors;
    store
        .finish(target, start, Decision::Prefill)
        .map_err(err)?;
    let serial = store.fork(target, batch).map_err(err)?;
    let bt = store
        .begin_verify(target, batch, ids[1], &ids[2..])
        .map_err(err)?;
    let got = submit(
        target,
        store,
        bt,
        true,
        Some((&f.full, Some(&f.visible))),
        &tag("one_ticket"),
    )?;
    failures.reference += got.errors;
    let evaluated = f.distribution(&tag("one_ticket"), &got.logits, false)?;
    failures.reference += evaluated.reference_failures;
    let next = evaluated.anchor;
    let accepted = evaluated.decision.emitted.len() - 1;
    let keep = accepted + 1;
    let mut clean = None;
    let mut true_logits = Vec::with_capacity(6 * VOCAB);
    for row in 0..6 {
        let token = ids[1 + row];
        // Fork immediately before the final accepted row so this clean branch can retain
        // the actual correction/bonus, while the teacher branch continues beyond a rejection.
        if row + 1 == keep {
            let s = store.fork(target, serial).map_err(err)?;
            let tt = store.begin_verify(target, s, token, &[]).map_err(err)?;
            let plan = store.target(tt).map_err(err)?;
            target.forward(&plan, HeadRows::All)?;
            store
                .finish(
                    target,
                    tt,
                    Decision::Verify {
                        accepted_drafts: 0,
                        next_anchor: next,
                    },
                )
                .map_err(err)?;
            clean = Some(s);
        }
        let st = store
            .begin_verify(target, serial, token, &[])
            .map_err(err)?;
        let one = submit(
            target,
            store,
            st,
            false,
            Some((&f.full, Some(&f.visible))),
            &tag("serial"),
        )?;
        failures.reference += one.errors;
        failures.bitwise += bitwise_row(&got, row, &one, &tag("teacher"))?;
        true_logits.extend_from_slice(&one.logits);
        store
            .finish(
                target,
                st,
                Decision::Verify {
                    accepted_drafts: 0,
                    next_anchor: ids.get(row + 2).copied().unwrap_or(next),
                },
            )
            .map_err(err)?;
    }
    let serial_eval = f.distribution(&tag("serial"), &true_logits, true)?;
    failures.reference += serial_eval.reference_failures;
    failures.bitwise += evaluated.compare_native(&serial_eval, &tag("teacher"));
    store
        .finish(
            target,
            bt,
            Decision::Verify {
                accepted_drafts: accepted,
                next_anchor: next,
            },
        )
        .map_err(err)?;
    let clean = clean.ok_or("no clean accepted boundary")?;
    let (a, b) = (
        store.committed(batch).map_err(err)?,
        store.committed(clean).map_err(err)?,
    );
    failures.bitwise += scheduled::cache(target, &a, &b, &tag("released"))?;
    let release_matches = a.len() == f.release.ids.len() && a.pending_anchor() == Some(f.anchor);
    failures.reference += usize::from(!release_matches);
    if release_matches {
        failures.reference +=
            scheduled::published_history(target, &a, &f.release, &tag("released"), 0)?;
        let h = read_hidden(target, a.hidden().ok_or("missing accepted hidden")?)?;
        let logits = target.head_from_committed(&a)?;
        failures.reference += scheduled::terminal(&tag("released"), 0, &f.release, &h, &logits)?;
    }
    let after = [
        store.begin_verify(target, batch, next, &[]).map_err(err)?,
        store.begin_verify(target, clean, next, &[]).map_err(err)?,
    ];
    let next_reference = release_matches.then_some((&f.next, None));
    let l = submit(
        target,
        store,
        after[0],
        false,
        next_reference,
        &tag("after_correction_or_bonus"),
    )?;
    let r = submit(
        target,
        store,
        after[1],
        false,
        next_reference,
        &tag("clean_next"),
    )?;
    failures.reference += l.errors + r.errors;
    failures.bitwise += bitwise_row(&l, 0, &r, &tag("next"))?;
    for t in after {
        store.discard(t).map_err(err)?;
    }
    for slot in [batch, serial, clean] {
        store.cancel(slot).map_err(err)?;
    }
    println!(
        "{}",
        json!({"phase":tag("summary"),"physical_ticket_rows":6,"serial_verify_tickets":6,
        "accepted":accepted,"pending_anchor":next,"hf_release_matches":release_matches,
        "native_failed_stages":failures.bitwise,"hf_failed_stages":failures.reference,
        "failed_stages":failures.bitwise+failures.reference})
    );
    Ok(failures)
}

fn report() -> Result<(PathBuf, Value), String> {
    let path = PathBuf::from(env_string("Q1_REFERENCES")?);
    let raw = reference::snapshot(&path, &env_string("Q1_REFERENCES_SHA256")?)?;
    let root = path
        .parent()
        .ok_or("missing Q1 fixture directory")?
        .to_path_buf();
    Ok((root, serde_json::from_slice(&raw).map_err(err)?))
}

fn forced_prefix(root: &Path, v: &Value) -> Result<(), String> {
    let a = reference::capture(root, &v["forced_branches"]["forced_71"])?;
    let b = reference::capture(root, &v["forced_branches"]["forced_89"])?;
    let prefix = reference::capture(root, &v["forced_common_prefix"])?;
    if prefix.ids != [120000, 42, 42]
        || a.ids != [120000, 42, 42, 71]
        || b.ids != [120000, 42, 42, 89]
    {
        return Err("unexpected altered-future Q1 case".into());
    }
    let check = |a: &[f32], b: &[f32], p: &[f32]| {
        a.iter()
            .take(p.len())
            .map(|v| v.to_bits())
            .eq(p.iter().map(|v| v.to_bits()))
            && b.iter()
                .take(p.len())
                .map(|v| v.to_bits())
                .eq(p.iter().map(|v| v.to_bits()))
    };
    for i in 1..=LAYERS {
        let get = |x: &Oracle| {
            x.checked
                .streams(i)?
                .ok_or_else(|| "missing forced Q1 streams".to_owned())
        };
        if !check(&get(&a)?, &get(&b)?, &get(&prefix)?) {
            return Err(format!(
                "independent Q1 forced future changed layer {}",
                i - 1
            ));
        }
    }
    for key in ["target.hidden", "target.logits"] {
        let get = |o: &Oracle| -> Result<Vec<f32>, String> {
            Ok(o.boundary
                .output_f32(key)
                .ok_or("missing forced Q1 output")?
                .1
                .to_vec())
        };
        if !check(&get(&a)?, &get(&b)?, &get(&prefix)?) {
            return Err(format!("independent Q1 forced future changed {key}"));
        }
    }
    println!(
        "{}",
        json!({"phase":"hf_cpu_control","stage":"unequal_future_q1","shared_rows":3,"layers":42,"checked_shared_logits":3*VOCAB,"bitwise":true})
    );
    Ok(())
}

#[test]
#[ignore = "requires pinned trained CPU Q1 evidence; no CUDA or model load"]
fn preflight_true_q1_verification_laws() -> Result<(), String> {
    let (root, v) = report()?;
    if let Some(cases) = v["verification_cases"].as_object() {
        forced_prefix(&root, &v)?;
        for case in cases.values() {
            reference::Fixture::open(&root, case)?;
        }
    } else {
        reference::Fixture::open(&root, &v)?;
    }
    Ok(())
}

fn paired_fillers(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    root: &Path,
    v: &Value,
) -> Result<FailedStages, String> {
    let a = reference::capture(root, &v["forced_branches"]["forced_71"])?;
    let b = reference::capture(root, &v["forced_branches"]["forced_89"])?;
    let common = reference::capture(root, &v["forced_common_prefix"])?;
    let (left, _) = store.open(target, 0, &[]).map_err(err)?;
    let bos = store
        .begin_prefill(target, left, &a.ids[..1])
        .map_err(err)?;
    target.forward(&store.target(bos).map_err(err)?, HeadRows::Last)?;
    store.finish(target, bos, Decision::Prefill).map_err(err)?;
    let right = store.fork(target, left).map_err(err)?;
    let ta = store
        .begin_verify(target, left, a.ids[1], &a.ids[2..])
        .map_err(err)?;
    let tb = store
        .begin_verify(target, right, b.ids[1], &b.ids[2..])
        .map_err(err)?;
    let logits = target.forward_independent_q1_pair_scoped(
        &store.target(ta).map_err(err)?,
        &store.target(tb).map_err(err)?,
        HeadRows::All,
        |_, _| (),
    )?;
    let mut failures = FailedStages::default();
    let shared = 2 * VOCAB;
    let changed = logits[0][..shared]
        .iter()
        .zip(&logits[1][..shared])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    failures.bitwise += usize::from(changed != 0);
    for ((case, observed), ticket) in [a, b].iter().zip(&logits).zip([ta, tb]) {
        let want = case
            .boundary
            .output_f32("target.logits")
            .ok_or("missing Q1 filler logits")?
            .1;
        failures.reference += usize::from(
            compare(
                "independent_q1.paired_filler::target.logits",
                observed,
                &want[VOCAB..],
                VOCAB,
                1,
            )
            .is_err(),
        );
        // Retain the same two real rows and discard the different physical fillers.
        store
            .finish(
                target,
                ticket,
                Decision::Verify {
                    accepted_drafts: 1,
                    next_anchor: 42,
                },
            )
            .map_err(err)?;
    }
    let left_cache = store.committed(left).map_err(err)?;
    let right_cache = store.committed(right).map_err(err)?;
    failures.bitwise += scheduled::cache(
        target,
        &left_cache,
        &right_cache,
        "independent_q1.paired_filler",
    )?;
    failures.reference += scheduled::published_history(
        target,
        &left_cache,
        &common,
        "independent_q1.paired_filler",
        0,
    )?;
    for slot in [left, right] {
        store.cancel(slot).map_err(err)?;
    }
    println!(
        "{}",
        json!({"phase":"independent_q1.paired_filler","shared_logit_words":shared,"shared_logit_differences":changed,
        "native_failed_stages":failures.bitwise,"hf_failed_stages":failures.reference,
        "failures":failures.bitwise+failures.reference})
    );
    Ok(failures)
}

pub(super) struct Qualification {
    root: PathBuf,
    manifest: Value,
}

impl Qualification {
    pub(super) fn open() -> Result<Self, String> {
        let (root, manifest) = report()?;
        if manifest["schema"] != "hy4-cached-q1-verification-v1" {
            return Err("full Q1 reference suite required".into());
        }
        forced_prefix(&root, &manifest)?;
        let cases = manifest["verification_cases"]
            .as_object()
            .ok_or("missing Q1 cases")?;
        for name in [
            "dfly_greedy",
            "dfly_seed713_t09",
            "dfly_seed713_t06",
            "dfly_seed6_t08",
            "forced_all_accept",
        ] {
            if !cases.contains_key(name) {
                return Err(format!("missing required Q1 case {name}"));
            }
        }
        for case in cases.values() {
            reference::Fixture::open(&root, case)?;
        }
        Ok(Self { root, manifest })
    }

    pub(super) fn run(
        &self,
        target: &mut ResidentTarget<'_>,
        store: &mut CacheStore,
    ) -> Result<usize, String> {
        self.run_selected(target, store, None)
    }

    fn run_selected(
        &self,
        target: &mut ResidentTarget<'_>,
        store: &mut CacheStore,
        selected: Option<&str>,
    ) -> Result<usize, String> {
        let cases = self.manifest["verification_cases"]
            .as_object()
            .ok_or("missing Q1 cases")?;
        let mut failures = FailedStages::default();
        if selected.is_none() || selected == Some("paired_filler") {
            failures = paired_fillers(target, store, &self.root, &self.manifest)?;
        }
        let mut ran = 0;
        for (name, spec) in cases {
            if selected.is_some_and(|s| s != name) {
                continue;
            }
            let case = run_case(
                target,
                store,
                reference::Fixture::open(&self.root, spec)?,
                name,
            )?;
            failures.reference += case.reference;
            failures.bitwise += case.bitwise;
            ran += 1;
        }
        target.drain()?;
        println!(
            "{}",
            json!({"phase":"independent_q1.summary","cases":ran,"selected_case":selected,
            "native_failed_stages":failures.bitwise,"hf_failed_stages":failures.reference,
            "failed_stages":failures.bitwise+failures.reference})
        );
        Ok(failures.bitwise + failures.reference)
    }
}

#[test]
#[ignore = "requires both SM80 ranks, complete checkpoint and detached full Q1 reference bundle"]
fn resident_one_ticket_q1_matches_serial_target_and_hf() -> Result<(), String> {
    let references = Qualification::open()?;
    let case = match env::var("HY4_RESIDENT_Q1_CASE") {
        Ok(case)
            if case == "paired_filler"
                || references.manifest["verification_cases"]
                    .get(&case)
                    .is_some() =>
        {
            Some(case)
        }
        Ok(case) => return Err(format!("unknown resident Q1 case {case}")),
        Err(env::VarError::NotPresent) => None,
        Err(error) => return Err(err(error)),
    };
    let (config, [a, b]) = rank_config_and_devices()?;
    if !config.math_mode()?.ordered() {
        return Err("physical Q1 gate requires ordered rank math".into());
    }
    let g = Geometry::from_env()?;
    let layout = CacheLayout::new(g.context, g.slots, 0, g.prefill_rows).map_err(err)?;
    let mut target = ResidentTarget::load([&a, &b], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    println!(
        "{}",
        json!({"phase":"independent_q1.loaded","profile":g.profile,"cache_bytes":target.cache_bytes(),
        "lib_test_sha256":digest(&env::current_exe().map_err(err)?)?,"rank_manifests":config.ranks.each_ref().map(|s|&s.manifest_sha256),
        "q1_references_sha256":env_string("Q1_REFERENCES_SHA256")?,"arithmetic":format!("{:?}",config.math_mode()?),"target_loads":1})
    );
    let failures = references.run_selected(&mut target, &mut store, case.as_deref())?;
    if failures == 0 {
        Ok(())
    } else {
        Err(format!("{failures} Q1 checks failed"))
    }
}
