//! A single target load serves every independent oracle, cache rollback and retention phase.
//! HY4_RESIDENT_SUITE is a JSON file. Relative capture paths resolve beside that file.
//! Each item in `captures` has a name, path, detached sha256 and optional trust
//! (audited by default). The `whole` list names equal-shape cases. Each optional
//! `rollback` item names a prefix and continuation case and may name separate
//! verify_reference and replay_reference captures with the matching full token history.
//! Optional `retained_prefix_rows` selects page-aligned replay lengths such as 128 and 512.
use super::*;
use crate::executor::hy4::Boundary;
use crate::hy4_cache::Slot;
use serde_json::Value;
use std::collections::BTreeMap;

struct Case {
    path: PathBuf,
    sha256: String,
    policy: CaptureTrust,
}

struct Oracle {
    checked: CheckedCapture,
    boundary: Boundary,
    ids: Vec<u32>,
}

impl Case {
    fn open(&self) -> Result<Oracle, String> {
        let checked = CheckedCapture::open(&self.path, &self.sha256, self.policy)?;
        let boundary = checked.restore()?;
        let n = boundary.tokens().len();
        if boundary.arithmetic() != Some(Arithmetic::Bf16)
            || boundary.math_version().tag() != MATH_VERSION
            || boundary.next_layer() != LAYERS
            || !(1..=64).contains(&n)
            || boundary.output_f32("target.hidden").is_none()
            || boundary.output_f32("target.logits").is_none()
        {
            return Err(format!(
                "{} requires a complete production BF16 reference with 1..=64 rows, hidden and logits",
                self.path.display()
            ));
        }
        let ids = boundary
            .tokens()
            .iter()
            .map(|&v| u32::try_from(v).map_err(err))
            .collect::<Result<_, _>>()?;
        Ok(Oracle {
            checked,
            boundary,
            ids,
        })
    }
}

struct Rollback {
    prefix: String,
    continuation: String,
    verify_reference: String,
    replay_reference: String,
}

struct Suite {
    cases: BTreeMap<String, Case>,
    whole: Vec<String>,
    rollback: Vec<Rollback>,
    retained: Vec<usize>,
}

fn string(value: &Value) -> Result<&str, String> {
    value
        .as_str()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "expected a nonempty suite string".into())
}

impl Suite {
    fn read(path: &Path) -> Result<Self, String> {
        let json: Value = serde_json::from_slice(&fs::read(path).map_err(err)?).map_err(err)?;
        let items = json["captures"]
            .as_array()
            .ok_or("suite requires captures")?;
        let root = path.parent().unwrap_or_else(|| Path::new("."));
        let mut cases = BTreeMap::new();
        for item in items {
            let name = string(&item["name"])?;
            let case = Case {
                path: root.join(string(&item["path"])?),
                sha256: string(&item["sha256"])?.into(),
                policy: trust(
                    item.get("trust")
                        .map(string)
                        .transpose()?
                        .unwrap_or("audited"),
                )?,
            };
            if cases.insert(name.to_owned(), case).is_some() {
                return Err(format!("duplicate suite capture {name}"));
            }
        }
        let named = |v: &Value| -> Result<String, String> {
            let name = string(v)?;
            if !cases.contains_key(name) {
                return Err(format!("unknown suite capture {name}"));
            }
            Ok(name.to_owned())
        };
        let whole = json["whole"]
            .as_array()
            .filter(|v| !v.is_empty())
            .ok_or("suite requires whole cases")?
            .iter()
            .map(named)
            .collect::<Result<_, _>>()?;
        let mut rollback = Vec::new();
        if let Some(items) = json.get("rollback") {
            for v in items.as_array().ok_or("rollback must be an array")? {
                rollback.push(Rollback {
                    prefix: named(&v["prefix"])?,
                    continuation: named(&v["continuation"])?,
                    verify_reference: named(
                        v.get("verify_reference").unwrap_or(&v["continuation"]),
                    )?,
                    replay_reference: named(
                        v.get("replay_reference").unwrap_or(&v["continuation"]),
                    )?,
                });
            }
        }
        let mut retained = Vec::new();
        if let Some(items) = json.get("retained_prefix_rows") {
            for v in items
                .as_array()
                .ok_or("retained_prefix_rows must be an array")?
            {
                let n = v
                    .as_u64()
                    .filter(|n| (128..=16320).contains(n) && n.is_multiple_of(64))
                    .ok_or("retained prefixes must be multiples of 64 within 128..=16320")?
                    as usize;
                retained.push(n);
            }
        }
        Ok(Self {
            cases,
            whole,
            rollback,
            retained,
        })
    }

    fn preflight(&self) -> Result<(), String> {
        let mut ids = BTreeMap::new();
        for (name, case) in &self.cases {
            let oracle = case.open()?;
            for next in 1..=LAYERS {
                if oracle.checked.streams(next)?.is_none() {
                    return Err(format!(
                        "suite capture {name} missing global layer {}",
                        next - 1
                    ));
                }
            }
            let (weight_provenance, evidence_sha256) = oracle.checked.weight_evidence();
            println!(
                "{}",
                json!({"phase":"capture_preflight","capture":name,"path":case.path,"sha256":oracle.checked.sha256(),
                "trust":oracle.checked.trust().name(),"weight_provenance":weight_provenance,"embedded_evidence_sha256":evidence_sha256,
                "source":"independent_reference","math_version":MATH_VERSION,"token_ids":oracle.ids,"layers":LAYERS})
            );
            ids.insert(name, oracle.ids);
        }
        for r in &self.rollback {
            let prefix = &ids[&r.prefix];
            let full = &ids[&r.continuation];
            if !full.starts_with(prefix)
                || full.len() < prefix.len() + 2
                || full.len() > crate::hy4_cache::VERIFY_ROWS
                || ids[&r.verify_reference] != *full
                || ids[&r.replay_reference] != *full
            {
                return Err("rollback requires matching token histories, at least two continuation tokens and at most six total rows".into());
            }
        }
        Ok(())
    }
}

struct Phase<'a> {
    name: String,
    oracle: &'a Oracle,
    failures: usize,
    first_layer: BTreeMap<usize, usize>,
    first_nonidentical: BTreeMap<usize, usize>,
}

impl Phase<'_> {
    fn count(&self, plan: &TargetPlan<'_>) -> Result<(usize, usize), String> {
        let first = plan.past().len();
        let want = self
            .oracle
            .ids
            .get(first..)
            .ok_or("query past exceeds oracle history")?;
        let n = plan.rows().len().min(want.len());
        if n == 0
            || !plan.rows()[..n]
                .iter()
                .map(|r| r.token)
                .eq(want[..n].iter().copied())
        {
            return Err(format!(
                "{}: query rows do not match oracle token history",
                self.name
            ));
        }
        Ok((first, n))
    }

    fn layer<'c>(
        &mut self,
        plan: &TargetPlan<'_>,
        dev: &RankDevice<'c>,
        layer: usize,
        streams: &DeviceBuffer<'c, u16>,
    ) -> Result<(), String> {
        let (first, n) = self.count(plan)?;
        let want = self
            .oracle
            .checked
            .streams(layer + 1)?
            .ok_or("missing reference layer")?;
        let got = read_streams(dev, streams, n)?;
        let w = HIDDEN * STREAMS;
        let reference = &want[first * w..(first + n) * w];
        if got
            .iter()
            .zip(reference)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            self.first_nonidentical
                .entry(plan.slot_index())
                .or_insert(layer);
        }
        let label = format!(
            "{}::slot.{}.rank.{}.layer.{layer}.streams",
            self.name,
            plan.slot_index(),
            dev.rank
        );
        if compare(&label, &got, reference, w, first).is_err() {
            self.failures += 1;
            self.first_layer.entry(plan.slot_index()).or_insert(layer);
        }
        Ok(())
    }

    fn outputs(
        &mut self,
        target: &ResidentTarget<'_>,
        plan: &TargetPlan<'_>,
        logits: &[f32],
    ) -> Result<(), String> {
        let (first, n) = self.count(plan)?;
        let hidden = read_hidden(target, plan.write_hidden())?;
        for (key, values, width) in [
            ("target.hidden", hidden.as_slice(), HIDDEN),
            ("target.logits", logits, VOCAB),
        ] {
            let want = self
                .oracle
                .boundary
                .output_f32(key)
                .ok_or("missing oracle output")?
                .1;
            let label = format!("{}::slot.{}.{key}", self.name, plan.slot_index());
            self.failures += usize::from(
                compare(
                    &label,
                    &values[..n * width],
                    &want[first * width..(first + n) * width],
                    width,
                    first,
                )
                .is_err(),
            );
        }
        Ok(())
    }
}

fn pair(
    target: &mut ResidentTarget<'_>,
    store: &CacheStore,
    tickets: [Ticket; 2],
    oracle: &Oracle,
    name: &str,
) -> Result<usize, String> {
    let [a, b] = tickets;
    let a = store.target(a).map_err(err)?;
    let b = store.target(b).map_err(err)?;
    let mut phase = Phase {
        name: name.into(),
        oracle,
        failures: 0,
        first_layer: BTreeMap::new(),
        first_nonidentical: BTreeMap::new(),
    };
    for plan in [&a, &b] {
        let (first, count) = phase.count(plan)?;
        println!(
            "{}",
            json!({"phase":name,"stage":"begin","slot":plan.slot_index(),"reference_sha256":oracle.checked.sha256(),
            "trust":oracle.checked.trust().name(),"reference_rows":oracle.ids.len(),"past_rows":first,"query_rows":plan.rows().len(),
            "compared_rows":count,"input_tokens":plan.rows().iter().map(|r|r.token).collect::<Vec<_>>()})
        );
    }
    let out = target.forward_pair_observed::<false, _>(
        &a,
        &b,
        HeadRows::All,
        |_, _| (),
        |p, d, i, v| phase.layer(p, d, i, v),
    )?;
    phase.outputs(target, &a, &out[0])?;
    phase.outputs(target, &b, &out[1])?;
    println!(
        "{}",
        json!({"phase":name,"stage":"summary","compared_layers_per_lane":LAYERS,
        "first_nonidentical_layer_by_slot":phase.first_nonidentical,
        "first_layer_over_tolerance_by_slot":phase.first_layer,"failed_stage_count":phase.failures})
    );
    Ok(phase.failures)
}

fn fresh_two(target: &mut ResidentTarget<'_>, store: &mut CacheStore) -> Result<[Slot; 2], String> {
    Ok([
        store.open(target, 0, &[]).map_err(err)?.0,
        store.open(target, 0, &[]).map_err(err)?.0,
    ])
}

fn prefills(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    slots: [Slot; 2],
    oracle: &Oracle,
    name: &str,
) -> Result<usize, String> {
    let tickets = [
        store
            .begin_prefill(target, slots[0], &oracle.ids)
            .map_err(err)?,
        store
            .begin_prefill(target, slots[1], &oracle.ids)
            .map_err(err)?,
    ];
    let failures = pair(target, store, tickets, oracle, name)?;
    for t in tickets {
        store.finish(target, t, Decision::Prefill).map_err(err)?;
    }
    Ok(failures)
}

// Pad discarded suffixes to the same logical projection and vocabulary-head M as the reference.
fn verification(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    slots: [Slot; 2],
    oracle: &Oracle,
    start: usize,
    name: &str,
) -> Result<([Ticket; 2], usize), String> {
    let suffix = &oracle.ids[start..];
    let begin =
        |target: &mut ResidentTarget<'_>, store: &mut CacheStore, slot: Slot, noise: u32| {
            let mut rows = suffix.to_vec();
            rows.resize(oracle.ids.len(), noise);
            store
                .begin_verify(target, slot, rows[0], &rows[1..])
                .map_err(err)
        };
    let tickets = [
        begin(target, store, slots[0], 71)?,
        begin(target, store, slots[1], 89)?,
    ];
    Ok((tickets, pair(target, store, tickets, oracle, name)?))
}

fn rollback(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    suite: &Suite,
    r: &Rollback,
) -> Result<usize, String> {
    let slots = fresh_two(target, store)?;
    let tag = format!("rollback.{}.{}", r.prefix, r.continuation);
    let prefix = suite.cases[&r.prefix].open()?;
    let start = prefix.ids.len();
    let mut failures = prefills(target, store, slots, &prefix, &format!("{tag}.prefill"))?;
    drop(prefix);
    let verify = suite.cases[&r.verify_reference].open()?;
    let full = verify.ids.len();
    let (tickets, errors) = verification(
        target,
        store,
        slots,
        &verify,
        start,
        &format!("{tag}.verify"),
    )?;
    failures += errors;
    store
        .finish(
            target,
            tickets[0],
            Decision::Verify {
                accepted_drafts: full - start - 1,
                next_anchor: 73,
            },
        )
        .map_err(err)?;
    store
        .finish(
            target,
            tickets[1],
            Decision::Verify {
                accepted_drafts: 0,
                next_anchor: verify.ids[start + 1],
            },
        )
        .map_err(err)?;
    drop(verify);
    // The original left slot is the fully accepted control. Replay the right slot and its
    // independently copied fork, then compare the retained hidden/head in all three slots.
    let fork = store.fork(target, slots[1]).map_err(err)?;
    let replay = suite.cases[&r.replay_reference].open()?;
    let (tickets, errors) = verification(
        target,
        store,
        [slots[1], fork],
        &replay,
        start + 1,
        &format!("{tag}.correction"),
    )?;
    failures += errors;
    for t in tickets {
        store
            .finish(
                target,
                t,
                Decision::Verify {
                    accepted_drafts: full - start - 2,
                    next_anchor: 73,
                },
            )
            .map_err(err)?;
    }
    let mut control: Option<(Vec<f32>, Vec<f32>)> = None;
    for (lane, slot) in [slots[0], slots[1], fork].into_iter().enumerate() {
        let past = store.committed(slot).map_err(err)?;
        if past.len() != full {
            return Err("rollback commit length differs from reference".into());
        }
        let hidden = read_hidden(
            target,
            past.hidden().ok_or("committed terminal hidden missing")?,
        )?;
        let logits = target.cached_head::<false>(&past)?;
        if let Some((h, l)) = &control {
            for (label, got, want, width) in [
                ("hidden", &hidden, h, HIDDEN),
                ("logits", &logits, l, VOCAB),
            ] {
                failures += usize::from(
                    compare(
                        &format!("{tag}.published::lane.{lane}.{label}"),
                        got,
                        want,
                        width,
                        full - 1,
                    )
                    .is_err(),
                );
            }
        } else {
            control = Some((hidden, logits));
        }
        store.cancel(slot).map_err(err)?;
    }
    Ok(failures)
}

#[test]
#[ignore = "requires suite JSON and externally pinned CPU captures; runs without CUDA"]
fn resident_suite_preflights_oracles() -> Result<(), String> {
    Suite::read(Path::new(&env_string("SUITE")?))?.preflight()
}

fn digest(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let file = MappedFile::open(path).map_err(err)?;
    Ok(Sha256::digest(file.bytes())
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect())
}

#[test]
#[ignore = "requires detached oracle digests, both true SM80 ranks and complete native weights"]
fn resident_target_qualification_suite() -> Result<(), String> {
    let path = PathBuf::from(env_string("SUITE")?);
    let suite = Suite::read(&path)?;
    suite.preflight()?;
    let (config, [a, b]) = rank_config_and_devices()?;
    let mut packs = BTreeMap::new();
    for pack in ["fp8", "engram_ihc", "mla", "moe"]
        .into_iter()
        .chain(config.fidelity.then_some("mla_fidelity"))
        .chain(config.fidelity.then_some("engram_fidelity"))
        .chain(config.experimental_prefill.then_some("prefill"))
    {
        packs.insert(
            pack,
            digest(&config.packs.join(pack).join("manifest.json"))?,
        );
    }
    println!(
        "{}",
        json!({"phase":"tested_artifacts","suite_sha256":digest(&path)?,
        "lib_test_sha256":digest(&env::current_exe().map_err(err)?)?,"kernel_manifest_sha256":packs,
        "rank_manifest_sha256":config.ranks.each_ref().map(|r|&r.manifest_sha256),"math_version":MATH_VERSION})
    );
    let layout =
        CacheLayout::new(16384, 16, usize::from(!suite.retained.is_empty()), 64).map_err(err)?;
    let mut target = ResidentTarget::load([&a, &b], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    println!(
        "{}",
        json!({"phase":"loaded","target_loads":1,"cache_bytes":target.cache_bytes()})
    );
    let mut failures = 0;
    for name in &suite.whole {
        let oracle = suite.cases[name].open()?;
        let slots = fresh_two(&mut target, &mut store)?;
        failures += prefills(
            &mut target,
            &mut store,
            slots,
            &oracle,
            &format!("whole.{name}"),
        )?;
        for s in slots {
            store.cancel(s).map_err(err)?;
        }
    }
    for r in &suite.rollback {
        failures += rollback(&mut target, &mut store, &suite, r)?;
    }
    for &n in &suite.retained {
        failures += retained_replay(&mut target, &mut store, n)?;
    }
    target.drain()?;
    println!(
        "{}",
        json!({"phase":"suite_summary","failed_stage_count":failures,"target_loads":1})
    );
    if failures > 0 {
        Err(format!(
            "{failures} resident stages failed strict comparison"
        ))
    } else {
        Ok(())
    }
}
