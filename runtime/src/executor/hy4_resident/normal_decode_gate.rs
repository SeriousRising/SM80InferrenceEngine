//! Exercise the service's last-only prefill head and its successive ordinary Q1 decoder calls.
//! The externally authenticated captures have one cumulative token history per call.
use super::*;

pub(super) struct Decode {
    prefill: String,
    steps: Vec<String>,
}

#[test]
fn normal_decode_binds_last_only_prefill_and_each_greedy_q1() {
    let (a, b) = ("prefill".to_owned(), "next".to_owned());
    let decode = Decode {
        prefill: a.clone(),
        steps: vec![b.clone()],
    };
    let ids = BTreeMap::from([(&a, vec![9, 10]), (&b, vec![9, 10, 11])]);
    let greedy = BTreeMap::from([(a.clone(), 11), (b.clone(), 12)]);
    let first =
        json!({"name":"prefill","past":0,"query":[9,10],"head_rows":1,"retained_query_rows":2});
    let second =
        json!({"name":"decode-1","past":2,"query":[11],"head_rows":1,"retained_query_rows":1});
    let meta = |name: &str, calls: Value| {
        json!({"schedule_schema":"hy4-hf-schedule-v1",
        "schedule_case":name,"schedule_calls":calls.to_string(),"schedule_terminal_head":"q1-last-row",
        "cpu_provenance":json!({"aten_isa":"AVX512","intraop_threads":3}).to_string()})
    };
    let mut records = BTreeMap::from([
        (a.clone(), meta(&a, json!([first]))),
        (b.clone(), meta(&b, json!([first, second]))),
    ]);
    decode.preflight(&ids, &records, &greedy).unwrap();
    let wrong_greedy = BTreeMap::from([(a.clone(), 31), (b.clone(), 12)]);
    assert!(decode.preflight(&ids, &records, &wrong_greedy).is_err());
    let mut all = first;
    all["head_rows"] = json!(2);
    records.insert(a.clone(), meta(&a, json!([all])));
    assert!(decode.preflight(&ids, &records, &greedy).is_err());
}

impl Decode {
    pub(super) fn parse(
        v: &Value,
        named: impl Fn(&Value) -> Result<String, String>,
    ) -> Result<Self, String> {
        let steps = v["steps"]
            .as_array()
            .filter(|v| !v.is_empty())
            .ok_or("normal_decode needs at least one ordinary Q1 continuation")?;
        Ok(Self {
            prefill: named(&v["prefill"])?,
            steps: steps.iter().map(named).collect::<Result<_, _>>()?,
        })
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.prefill).chain(&self.steps)
    }

    pub(super) fn preflight(
        &self,
        ids: &BTreeMap<&String, Vec<u32>>,
        metadata: &BTreeMap<String, Value>,
        greedy_ids: &BTreeMap<String, u32>,
    ) -> Result<(), String> {
        let cpu = scheduled::cpu(&metadata[&self.prefill])?;
        let mut calls = Vec::new();
        let mut previous: &[u32] = &[];
        let mut pending = None;
        for name in self.names() {
            let history = ids[name].as_slice();
            let delta = history
                .strip_prefix(previous)
                .ok_or("normal_decode changed retained token history")?;
            if delta.is_empty() || pending.is_some_and(|token| delta != [token]) {
                return Err(format!(
                    "{name}: next query must be exactly its predecessor's greedy token"
                ));
            }
            calls.push(json!({"past":previous.len(),"query":delta,"head_rows":1,"retained_query_rows":delta.len()}));
            scheduled::schedule(&metadata[name], &calls, true, &cpu)?;
            previous = history;
            pending = Some(greedy_ids[name]);
        }
        Ok(())
    }

    pub(super) fn run(
        &self,
        target: &mut ResidentTarget<'_>,
        store: &mut CacheStore,
        cases: &BTreeMap<String, Case>,
    ) -> Result<usize, String> {
        let slot = store.open(target, 0, &[]).map_err(err)?.0;
        let mut failures = 0;
        let mut first_greedy_difference = None;
        for (step, name) in self.names().enumerate() {
            let oracle = cases[name].open()?;
            let prefix = store.committed(slot).map_err(err)?.len();
            let tokens = &oracle.ids[prefix..];
            let ticket = if step == 0 {
                store.begin_prefill(target, slot, tokens)
            } else {
                store.begin_verify(target, slot, tokens[0], &[])
            }
            .map_err(err)?;
            let plan = store.target(ticket).map_err(err)?;
            let label = format!("normal_decode.{name}");
            let mut phase = Phase {
                name: label.clone(),
                oracle: &oracle,
                failures: 0,
                first_layer: None,
                first_nonidentical: None,
            };
            let logits = target.forward_observed::<false, _>(
                &plan,
                HeadRows::Last,
                |_, _| (),
                |dev, layer, streams| phase.layer(&plan, dev, layer, streams).map(drop),
            )?;
            let hidden = read_hidden(target, plan.write_hidden())?;
            let ref_hidden = oracle
                .boundary
                .output_f32("target.hidden")
                .ok_or("missing reference hidden")?
                .1;
            phase.failures += usize::from(
                compare(
                    &format!("{label}::target.hidden"),
                    &hidden,
                    &ref_hidden[prefix * HIDDEN..],
                    HIDDEN,
                    prefix,
                )
                .is_err(),
            );
            let last = oracle.ids.len() - 1;
            let want = &oracle
                .boundary
                .output_f32("target.logits")
                .ok_or("missing reference logits")?
                .1[last * VOCAB..];
            if logits.len() != VOCAB || want.len() != VOCAB {
                return Err(format!(
                    "{name}: terminal head must contain one complete vocabulary"
                ));
            }
            phase.failures += usize::from(
                compare(
                    &format!("{label}::target.logits"),
                    &logits,
                    want,
                    VOCAB,
                    last,
                )
                .is_err(),
            );
            let expected = greedy(want) as u32;
            let actual = greedy(&logits) as u32;
            let teacher_forced = first_greedy_difference.is_some();
            if actual != expected {
                first_greedy_difference.get_or_insert(step);
            }
            // Continue on the authenticated teacher prefix after any wrong output. All
            // subsequent rows are explicitly identified so they cannot masquerade as a replay.
            let decision = if step == 0 {
                Decision::Prefill
            } else {
                Decision::Verify {
                    accepted_drafts: 0,
                    next_anchor: expected,
                }
            };
            store.finish(target, ticket, decision).map_err(err)?;
            let past = store.committed(slot).map_err(err)?;
            if past.len() != oracle.ids.len()
                || (step != 0 && past.pending_anchor() != Some(expected))
            {
                return Err(format!("{name}: normal service history was not committed"));
            }
            phase.failures += scheduled::published_history(target, &past, &oracle, &label, 0)?;
            println!(
                "{}",
                json!({"phase":label,"stage":"decode_summary","output_index":step,"queries":tokens.len(),
                "head_rows":1,"teacher_forced_after_earlier_greedy_mismatch":teacher_forced,"expected_greedy":expected,"actual_greedy":actual,
                "first_nonidentical_layer":phase.first_nonidentical,"first_layer_over_tolerance":phase.first_layer,
                "failed_stage_count":phase.failures})
            );
            failures += phase.failures;
        }
        store.cancel(slot).map_err(err)?;
        Ok(failures)
    }
}
