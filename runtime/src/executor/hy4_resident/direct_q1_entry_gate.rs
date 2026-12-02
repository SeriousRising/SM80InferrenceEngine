//! Full resident forward timing on the last independently captured direct-Q1 call.
use super::*;
use std::time::Instant;

fn checked_ids(checked: &CheckedCapture) -> Result<Vec<u32>, String> {
    let boundary = checked.restore()?;
    if checked.trust() != CaptureTrust::Audited
        || boundary.arithmetic() != Some(Arithmetic::Bf16)
        || boundary.math_version().tag() != MATH_VERSION
        || boundary.next_layer() != LAYERS
    {
        return Err("expected the audited production BF16 full target".into());
    }
    let ids: Vec<u32> = boundary
        .tokens()
        .iter()
        .map(|&v| u32::try_from(v).map_err(err))
        .collect::<Result<_, _>>()?;
    if !(2..=16_384).contains(&ids.len()) {
        return Err("terminal entry needs a nonempty committed prefix".into());
    }
    let meta = checked.metadata()?;
    let calls: serde_json::Value = serde_json::from_str(
        meta["schedule_calls"]
            .as_str()
            .ok_or("missing direct query schedule")?,
    )
    .map_err(err)?;
    let expected: Vec<_> = ids.iter().enumerate().map(|(row,&token)| json!({
        "name":if row==0 {"prefill_q1"} else {"target_q1"}, "past":row, "query":[token], "head_rows":1, "retained_query_rows":1
    })).collect();
    if meta["schedule_schema"] != "hy4-hf-schedule-v1"
        || meta["schedule_terminal_head"] != "q1-last-row"
        || calls != json!(expected)
    {
        return Err("full-model entry needs actual single-row target and head calls for every reference row".into());
    }
    Ok(ids)
}

pub(super) struct Qualification {
    checked: CheckedCapture,
    ids: Vec<u32>,
}

impl Qualification {
    pub(super) fn open() -> Result<Self, String> {
        let checked = env_oracle(Path::new(&env_string("ORACLE")?))?;
        let ids = checked_ids(&checked)?;
        Ok(Self { checked, ids })
    }
    pub(super) fn sha256(&self) -> &str {
        self.checked.sha256()
    }
    pub(super) fn run(
        &self,
        target: &mut ResidentTarget<'_>,
        store: &mut CacheStore,
        config: &ResidentConfig,
    ) -> Result<usize, String> {
        let ids = &self.ids;
        let reference = self.checked.restore()?;
        let hidden = reference
            .output_f32("target.hidden")
            .ok_or("missing pinned hidden")?
            .1;
        let logits = reference
            .output_f32("target.logits")
            .ok_or("missing pinned logits")?
            .1;
        if hidden.len() != ids.len() * HIDDEN || logits.len() != ids.len() * VOCAB {
            return Err("invalid full-model reference extent".into());
        }
        let (slot, _) = store.open(target, 0, &[]).map_err(err)?;
        let last = ids.len() - 1;
        for token in &ids[..last] {
            let t = store.begin_prefill(target, slot, &[*token]).map_err(err)?;
            target.forward(&store.target(t).map_err(err)?, HeadRows::Last)?;
            store.finish(target, t, Decision::Prefill).map_err(err)?;
        }
        target.drain()?;
        let mut failures = 0;
        let mut compare_row = |key: &str, got: &[f32], truth: &[f32], width, row| {
            failures += usize::from(
                compare(key, got, &truth[row * width..(row + 1) * width], width, row).is_err(),
            );
        };
        let prefix = store.committed(slot).map_err(err)?;
        let prefix_hidden = read_hidden(target, prefix.hidden().ok_or("missing prefix hidden")?)?;
        compare_row(
            "entry.prefix::target.hidden",
            &prefix_hidden,
            hidden,
            HIDDEN,
            last - 1,
        );
        compare_row(
            "entry.prefix::target.logits",
            &target.head_from_committed(&prefix)?,
            logits,
            VOCAB,
            last - 1,
        );
        let mut samples = Vec::new();
        let mut previous: Option<(Vec<f32>, Vec<f32>)> = None;
        for sample in 0..4 {
            let t = store
                .begin_verify(target, slot, ids[last], &[])
                .map_err(err)?;
            let plan = store.target(t).map_err(err)?;
            target.drain()?;
            let clock = Instant::now();
            let output = target.forward(&plan, HeadRows::Last)?;
            target.drain()?;
            let ms = clock.elapsed().as_secs_f64() * 1000.0;
            if sample != 0 {
                samples.push(ms);
            }
            let h = read_hidden(target, plan.write_hidden())?;
            compare_row("entry.q1::target.hidden", &h, hidden, HIDDEN, last);
            compare_row("entry.q1::target.logits", &output, logits, VOCAB, last);
            if let Some((ref_h, ref_o)) = &previous {
                if !h.iter().zip(ref_h).all(|(a, b)| a.to_bits() == b.to_bits())
                    || !output
                        .iter()
                        .zip(ref_o)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    return Err(
                        "terminal Q1 changed across identical restored-prefix samples".into(),
                    );
                }
            }
            let next = greedy(&output) as u32;
            previous = Some((h, output));
            if sample < 3 {
                store.discard(t).map_err(err)?;
                let past = store.committed(slot).map_err(err)?;
                if past.len() != last
                    || read_hidden(target, past.hidden().ok_or("missing committed hidden")?)?
                        != prefix_hidden
                {
                    return Err("discard changed the measured committed prefix".into());
                }
            } else {
                store
                    .finish(
                        target,
                        t,
                        Decision::Verify {
                            accepted_drafts: 0,
                            next_anchor: next,
                        },
                    )
                    .map_err(err)?;
            }
        }
        let past = store.committed(slot).map_err(err)?;
        if past.len() != ids.len() {
            return Err("terminal commit length differs from its oracle".into());
        }
        compare_row(
            "entry.published::target.hidden",
            &read_hidden(target, past.hidden().ok_or("missing terminal hidden")?)?,
            hidden,
            HIDDEN,
            last,
        );
        compare_row(
            "entry.published::target.logits",
            &target.head_from_committed(&past)?,
            logits,
            VOCAB,
            last,
        );
        target.drain()?;
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"phase":"full_model_terminal_q1","scope":"synchronized ordinary two-rank forward with last head and host logits; allocation, prefix, cache commit and checks outside timer",
        "oracle_sha256":self.checked.sha256(),"past":last,"token":ids[last],"query_rows":1,"warmup":1,"repeat":3,
        "strict_q1":config.strict_q1,"ordered_prefill":config.experimental_ordered_prefill,"samples_ms":samples,
        "median_ms":sorted[1],"numerical_failures":failures,"passed":failures==0})
        );
        store.cancel(slot).map_err(err)?;
        Ok(failures)
    }
}

#[test]
#[ignore = "requires a detached true-Q1 capture and full resident weights on two reserved SM80 devices"]
fn times_terminal_q1_full_model_entry() -> Result<(), String> {
    let entry = Qualification::open()?;
    if flag("HY4_DIRECT_Q1_PREFLIGHT")? {
        return Ok(());
    }
    let (config, [left, right]) = rank_config_and_devices()?;
    if !config.math_mode()?.ordered() {
        return Err("the matched full-model control uses the ordered backbone".into());
    }
    let layout = CacheLayout::new(16_384, 16, 0, 64).map_err(err)?;
    let mut target = ResidentTarget::load([&left, &right], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    let failures = entry.run(&mut target, &mut store, &config)?;
    if failures > 0 {
        return Err(format!(
            "{failures} full model hidden/logit comparisons missed the existing gate"
        ));
    }
    Ok(())
}
