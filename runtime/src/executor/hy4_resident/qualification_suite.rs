//! A single target load serves every independent oracle, cache rollback and retention phase.
//! HY4_RESIDENT_SUITE is a JSON file. Relative capture paths resolve beside that file.
//! Each item in `captures` has a name, path, detached sha256 and optional trust
//! (audited by default). The `whole` list names equal-shape cases. Each optional
//! `rollback` item names a prefix and continuation case and may name separate
//! verify_reference and replay_reference captures with the matching full token history.
//! Entries in scheduled_rollback must provide authenticated per-lane HF call schedules
//! and one-row terminal references. Each no_spec case compares discarded work against
//! an untouched slot before and after identical ordinary prefill on both.
//! Optional `retained_prefix_rows` selects page-aligned replay lengths such as 128 and 512.
//! Each `normal_decode` names a prefill and subsequent single-token reference snapshots. It
//! compares only the vocabulary row that the normal last-only prefill and decode calls emit.
//! SUITE_Q1=1 and SUITE_TERMINAL_Q1=1 add the independent verifier and the timed ordinary
//! Q1 entry to this same target load. Their detached reference digests are checked up front.
use super::*;
use crate::executor::hy4::Boundary;
use crate::hy4_cache::Slot;
use serde_json::Value;
use std::collections::BTreeMap;

// Normal profile geometry. This paired qualification submits two requests at a time and uses
// one more slot for a fork. Max active requests and prefill query rows are independent.
#[derive(Debug, PartialEq, Eq)]
struct Geometry {
    profile: &'static str,
    context: usize,
    slots: usize,
    max_active: usize,
    prefill_rows: usize,
}
impl Geometry {
    fn select(profile: &str) -> Result<Self, String> {
        let (profile,context,slots,max_active)=match profile {
            "A"=>("A",262144,5,3), "B"=>("B",16384,16,16),
            _=>return Err("paired qualification supports normal profile A or B; use single-slot serving for 1M".into()),
        };
        Ok(Self {
            profile,
            context,
            slots,
            max_active,
            prefill_rows: 64,
        })
    }
    fn from_env() -> Result<Self, String> {
        match env::var("HY4_RESIDENT_SUITE_PROFILE") {
            Ok(v) => Self::select(&v),
            Err(env::VarError::NotPresent) => Self::select("B"),
            Err(e) => Err(e.to_string()),
        }
    }
}
#[test]
fn suite_uses_independent_profile_dispatch_and_prefill_limits() {
    let a = Geometry::select("A").unwrap();
    let b = Geometry::select("B").unwrap();
    assert_eq!(
        (a.context, a.slots, a.max_active, a.prefill_rows),
        (262144, 5, 3, 64)
    );
    assert_eq!(
        (b.context, b.slots, b.max_active, b.prefill_rows),
        (16384, 16, 16, 64)
    );
    assert!(Geometry::select("1M").is_err());
}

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

#[path = "normal_decode_gate.rs"]
mod normal_decode;
#[path = "q1_gate.rs"]
mod q1_gate;
#[path = "scheduled_qualification.rs"]
mod scheduled;

struct Rollback {
    prefix: String,
    continuation: String,
    verify_reference: [String; 2],
    replay_reference: [String; 2],
    terminal_reference: Option<[String; 3]>,
}

struct Suite {
    sha256: String,
    cases: BTreeMap<String, Case>,
    whole: Vec<String>,
    rollback: Vec<Rollback>,
    no_spec: Vec<scheduled::NoSpec>,
    decode: Vec<normal_decode::Decode>,
    retained: Vec<usize>,
    q1: Option<q1_gate::Qualification>,
    terminal_entry: Option<super::direct_entry::Qualification>,
}

fn string(value: &Value) -> Result<&str, String> {
    value
        .as_str()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "expected a nonempty suite string".into())
}

fn references<const N: usize>(
    value: &Value,
    named: &impl Fn(&Value) -> Result<String, String>,
) -> Result<[String; N], String> {
    if value.is_string() {
        let name = named(value)?;
        return Ok(std::array::from_fn(|_| name.clone()));
    }
    let names = value
        .as_array()
        .ok_or("expected a capture name or per-lane array")?
        .iter()
        .map(named)
        .collect::<Result<Vec<_>, _>>()?;
    names
        .try_into()
        .map_err(|_| format!("expected {N} ordered per-lane capture names"))
}

impl Suite {
    fn read(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(err)?;
        let sha256: String = crate::execution_package::sha256(&raw)
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if let Some(expected) = env::var_os("HY4_RESIDENT_SUITE_SHA256") {
            if expected.to_str() != Some(&sha256) {
                return Err("resident suite SHA-256 differs".into());
            }
        }
        let json: Value = serde_json::from_slice(&raw).map_err(err)?;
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
            .ok_or("suite requires a whole-case array")?
            .iter()
            .map(named)
            .collect::<Result<Vec<_>, _>>()?;
        let decode = match json.get("normal_decode") {
            Some(v) => v
                .as_array()
                .ok_or("normal_decode must be an array")?
                .iter()
                .map(|d| normal_decode::Decode::parse(d, named))
                .collect::<Result<Vec<_>, _>>()?,
            None => Vec::new(),
        };
        if whole.is_empty() && decode.is_empty() {
            return Err("suite requires a whole or normal decode case".into());
        }
        let mut rollback = Vec::new();
        for key in ["rollback", "scheduled_rollback"] {
            if let Some(items) = json.get(key) {
                for v in items.as_array().ok_or("rollback phases must be an array")? {
                    let scheduled = key == "scheduled_rollback";
                    let strand = |field: &str| -> Result<[String; 2], String> {
                        let value = if scheduled {
                            v.get(field)
                                .ok_or_else(|| format!("scheduled_rollback requires {field}"))?
                        } else {
                            v.get(field).unwrap_or(&v["continuation"])
                        };
                        references(value, &named)
                    };
                    rollback.push(Rollback {
                        prefix: named(&v["prefix"])?,
                        continuation: named(&v["continuation"])?,
                        verify_reference: strand("verify_reference")?,
                        replay_reference: strand("replay_reference")?,
                        terminal_reference: if scheduled {
                            Some(references(&v["terminal_reference"], &named)?)
                        } else {
                            None
                        },
                    });
                }
            }
        }
        let mut no_spec = Vec::new();
        if let Some(items) = json.get("no_spec") {
            for v in items.as_array().ok_or("no_spec must be an array")? {
                no_spec.push(scheduled::NoSpec {
                    prefix: named(&v["prefix"])?,
                    reference: named(&v["reference"])?,
                    terminal_reference: named(&v["terminal_reference"])?,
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
            sha256,
            cases,
            whole,
            rollback,
            no_spec,
            decode,
            retained,
            q1: flag("HY4_RESIDENT_SUITE_Q1")?
                .then(q1_gate::Qualification::open)
                .transpose()?,
            terminal_entry: flag("HY4_RESIDENT_SUITE_TERMINAL_Q1")?
                .then(super::direct_entry::Qualification::open)
                .transpose()?,
        })
    }

    fn paired(&self) -> bool {
        !self.whole.is_empty()
            || !self.rollback.is_empty()
            || !self.no_spec.is_empty()
            || !self.retained.is_empty()
    }

    fn geometry(&self) -> Result<Geometry, String> {
        if env::var("HY4_RESIDENT_SUITE_PROFILE").as_deref() == Ok("1M") {
            if self.paired() || self.q1.is_some() {
                return Err("single-slot 1M supports normal_decode and terminal_q1; paired controls need profile A or B".into());
            }
            return Ok(Geometry {
                profile: "1M",
                context: 1_048_576,
                slots: 1,
                max_active: 1,
                prefill_rows: 64,
            });
        }
        Geometry::from_env()
    }

    fn preflight(&self) -> Result<(), String> {
        let mut layers: std::collections::BTreeSet<&str> =
            self.whole.iter().map(String::as_str).collect();
        for r in &self.rollback {
            layers.insert(&r.prefix);
            layers.extend(
                r.verify_reference
                    .iter()
                    .chain(r.replay_reference.iter())
                    .map(String::as_str),
            );
        }
        for n in &self.no_spec {
            layers.insert(&n.prefix);
            layers.insert(&n.reference);
        }
        let decode: std::collections::BTreeSet<_> =
            self.decode.iter().flat_map(|d| d.names()).collect();
        layers.extend(decode.iter().map(|n| n.as_str()));
        let terminal: std::collections::BTreeSet<_> = self
            .rollback
            .iter()
            .filter_map(|r| r.terminal_reference.as_ref())
            .flatten()
            .chain(self.no_spec.iter().map(|c| &c.terminal_reference))
            .chain(decode.iter().copied())
            .collect();
        let mut ids = BTreeMap::new();
        let mut last_ids = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, case) in &self.cases {
            let oracle = case.open()?;
            if decode.contains(name) {
                if oracle.checked.trust() != CaptureTrust::Audited {
                    return Err(format!(
                        "normal decode {name} requires an audited reference"
                    ));
                }
                let logits = oracle
                    .boundary
                    .output_f32("target.logits")
                    .ok_or("missing normal decode logits")?
                    .1;
                let last = &logits[(oracle.ids.len() - 1) * VOCAB..];
                if last.len() != VOCAB || last.iter().any(|v| !v.is_finite()) {
                    return Err(format!("normal decode {name} lacks a finite terminal head"));
                }
                last_ids.insert(name.clone(), greedy(last) as u32);
            }
            if terminal.contains(name) {
                for layer in crate::hy4_cache::DFLY_LAYERS {
                    if ["latent", "rope"].iter().any(|part| {
                        oracle
                            .boundary
                            .output_f32(&format!("history.{layer}.{part}"))
                            .is_none()
                    }) || oracle
                        .boundary
                        .output_i64(&format!("history.{layer}.selected"))
                        .is_none()
                    {
                        return Err(format!(
                            "scheduled terminal {name} lacks its independently captured layer-{layer} history"
                        ));
                    }
                }
            }
            let layer_count = if layers.contains(name.as_str()) {
                LAYERS
            } else {
                0
            };
            for next in 1..=layer_count {
                if oracle.checked.streams(next)?.is_none() {
                    return Err(format!(
                        "suite capture {name} missing global layer {}",
                        next - 1
                    ));
                }
            }
            let (weight_provenance, evidence_sha256) = oracle.checked.weight_evidence();
            let meta = oracle.checked.metadata()?;
            let cpu = scheduled::cpu(&meta)?;
            if self.whole.contains(name) && meta.get("schedule_schema").is_some() {
                scheduled::whole(&meta, &oracle.ids)?;
            }
            println!(
                "{}",
                json!({"phase":"capture_preflight","capture":name,"path":case.path,"sha256":oracle.checked.sha256(),
                "trust":oracle.checked.trust().name(),"weight_provenance":weight_provenance,"embedded_evidence_sha256":evidence_sha256,
                "source":"independent_reference","math_version":MATH_VERSION,"token_ids":oracle.ids,"checked_layer_streams":layer_count,
                "cpu_name":cpu["cpu_name"],"aten_isa":cpu["aten_isa"],"intraop_threads":cpu["intraop_threads"],"torch_version":cpu["torch_version"],
                "schedule_schema":meta["schedule_schema"],"schedule_case":meta["schedule_case"],"schedule_terminal_head":meta["schedule_terminal_head"],
                "schedule_calls":meta.get("schedule_calls").and_then(Value::as_str).map(serde_json::from_str::<Value>).transpose().map_err(err)?})
            );
            ids.insert(name, oracle.ids);
            metadata.insert(name.clone(), meta);
        }
        for r in &self.rollback {
            let prefix = &ids[&r.prefix];
            let full = &ids[&r.continuation];
            if !full.starts_with(prefix)
                || full.len() < prefix.len() + 2
                || full.len() > crate::hy4_cache::VERIFY_ROWS
                || r.verify_reference
                    .iter()
                    .chain(&r.replay_reference)
                    .chain(r.terminal_reference.iter().flatten())
                    .any(|name| ids[name] != *full)
            {
                return Err("rollback requires matching captures, two continuation tokens and at most six total rows".into());
            }
            if r.terminal_reference.is_some() {
                scheduled::rollback_references(r, prefix, full, &metadata)?;
            }
        }
        for n in &self.no_spec {
            let prefix = &ids[&n.prefix];
            let full = &ids[&n.reference];
            if !full.starts_with(prefix)
                || full.len() != prefix.len() + 2
                || full.len() > crate::hy4_cache::VERIFY_ROWS
                || ids[&n.terminal_reference] != *full
            {
                return Err("no_spec requires two continuation tokens after its matching prefix and a matching terminal head".into());
            }
            scheduled::clean_references(n, prefix, full, &metadata)?;
        }
        for d in &self.decode {
            d.preflight(&ids, &metadata, &last_ids)?;
        }
        Ok(())
    }
}

struct Phase<'a> {
    name: String,
    oracle: &'a Oracle,
    failures: usize,
    first_layer: Option<usize>,
    first_nonidentical: Option<usize>,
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
    ) -> Result<Vec<f32>, String> {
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
            self.first_nonidentical.get_or_insert(layer);
        }
        let label = format!(
            "{}::slot.{}.rank.{}.layer.{layer}.streams",
            self.name,
            plan.slot_index(),
            dev.rank
        );
        if compare(&label, &got, reference, w, first).is_err() {
            self.failures += 1;
            self.first_layer.get_or_insert(layer);
        }
        Ok(got)
    }

    fn outputs(
        &mut self,
        target: &ResidentTarget<'_>,
        plan: &TargetPlan<'_>,
        logits: &[f32],
    ) -> Result<Vec<f32>, String> {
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
        Ok(hidden)
    }
}

#[derive(Default)]
struct FailedStages {
    reference: usize,
    bitwise: usize,
}

fn pair(
    target: &mut ResidentTarget<'_>,
    store: &CacheStore,
    tickets: [Ticket; 2],
    oracles: [&Oracle; 2],
    name: &str,
    bitwise: bool,
) -> Result<FailedStages, String> {
    let [a, b] = tickets;
    let plans = [store.target(a).map_err(err)?, store.target(b).map_err(err)?];
    let mut phases = oracles.map(|oracle| Phase {
        name: name.into(),
        oracle,
        failures: 0,
        first_layer: None,
        first_nonidentical: None,
    });
    for (p, phase) in plans.iter().zip(&phases) {
        let (first, count) = phase.count(p)?;
        println!(
            "{}",
            json!({"phase":name,"stage":"begin","slot":p.slot_index(),"reference_sha256":phase.oracle.checked.sha256(),
            "trust":phase.oracle.checked.trust().name(),"reference_rows":phase.oracle.ids.len(),"past_rows":first,"query_rows":p.rows().len(),
            "compared_rows":count,"input_tokens":p.rows().iter().map(|r|r.token).collect::<Vec<_>>()})
        );
    }
    let mut exact = scheduled::Bitwise::new(bitwise);
    let out = target.forward_pair_observed::<false, _>(
        &plans[0],
        &plans[1],
        HeadRows::All,
        |_, _| (),
        |p, d, i, v| {
            let lane = usize::from(p.ticket() != a);
            let got = phases[lane].layer(p, d, i, v)?;
            exact.layer(name, lane, i, &got)
        },
    )?;
    let h0 = phases[0].outputs(target, &plans[0], &out[0])?;
    let h1 = phases[1].outputs(target, &plans[1], &out[1])?;
    let mut failures = FailedStages {
        reference: 0,
        bitwise: exact.finish(name, &h0, &h1, &out)?,
    };
    for (p, phase) in plans.iter().zip(phases) {
        failures.reference += phase.failures;
        println!(
            "{}",
            json!({"phase":name,"stage":"lane_summary","slot":p.slot_index(),"compared_layers":LAYERS,
            "first_nonidentical_layer":phase.first_nonidentical,
            "first_layer_over_tolerance":phase.first_layer,"failed_stage_count":phase.failures})
        );
    }
    Ok(failures)
}

fn with_pair<T>(
    suite: &Suite,
    names: &[String; 2],
    run: impl FnOnce([&Oracle; 2]) -> Result<T, String>,
) -> Result<T, String> {
    let a = suite.cases[&names[0]].open()?;
    if names[0] == names[1] {
        run([&a, &a])
    } else {
        let b = suite.cases[&names[1]].open()?;
        run([&a, &b])
    }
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
    let failures = pair(target, store, tickets, [oracle, oracle], name, false)?.reference;
    for t in tickets {
        store.finish(target, t, Decision::Prefill).map_err(err)?;
    }
    Ok(failures)
}

// The W7 replay keeps its original logical query size even when only one input will commit.
fn padded(ids: &[u32], start: usize, noise: u32) -> Vec<u32> {
    let mut rows = ids[start..].to_vec();
    rows.resize(ids.len(), noise);
    rows
}

fn verification(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    slots: [Slot; 2],
    oracles: [&Oracle; 2],
    start: usize,
    name: &str,
) -> Result<([Ticket; 2], usize), String> {
    let oracle = oracles[0];
    let begin =
        |target: &mut ResidentTarget<'_>, store: &mut CacheStore, slot: Slot, noise: u32| {
            let rows = padded(&oracle.ids, start, noise);
            store
                .begin_verify(target, slot, rows[0], &rows[1..])
                .map_err(err)
        };
    let tickets = [
        begin(target, store, slots[0], 71)?,
        begin(target, store, slots[1], 89)?,
    ];
    Ok((
        tickets,
        pair(target, store, tickets, oracles, name, false)?.reference,
    ))
}

fn rollback(
    target: &mut ResidentTarget<'_>,
    store: &mut CacheStore,
    suite: &Suite,
    r: &Rollback,
) -> Result<usize, String> {
    let slots = fresh_two(target, store)?;
    let kind = if r.terminal_reference.is_some() {
        "scheduled_rollback"
    } else {
        "full_sequence_shape_control"
    };
    let tag = format!("{kind}.{}.{}", r.prefix, r.continuation);
    let prefix = suite.cases[&r.prefix].open()?;
    let start = prefix.ids.len();
    let mut failures = prefills(target, store, slots, &prefix, &format!("{tag}.prefill"))?;
    drop(prefix);
    let (tickets, errors, ids) = with_pair(suite, &r.verify_reference, |oracles| {
        let (tickets, errors) = verification(
            target,
            store,
            slots,
            oracles,
            start,
            &format!("{tag}.verify"),
        )?;
        Ok((tickets, errors, oracles[0].ids.clone()))
    })?;
    let full = ids.len();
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
                next_anchor: ids[start + 1],
            },
        )
        .map_err(err)?;
    // The original left slot is the fully accepted control. Replay the right slot and its
    // independently copied fork, then compare the retained hidden/head in all three slots.
    let fork = store.fork(target, slots[1]).map_err(err)?;
    let (tickets, errors) = with_pair(suite, &r.replay_reference, |oracles| {
        verification(
            target,
            store,
            [slots[1], fork],
            oracles,
            start + 1,
            &format!("{tag}.correction"),
        )
    })?;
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
        if let Some(reference) = &r.terminal_reference {
            let expected = suite.cases[&reference[lane]].open()?;
            failures += scheduled::published_history(target, &past, &expected, &tag, lane)?;
            failures += scheduled::terminal(&tag, lane, &expected, &hidden, &logits)?;
        } else if let Some((h, l)) = &control {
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
    let suite = Suite::read(Path::new(&env_string("SUITE")?))?;
    let geometry = suite.geometry()?;
    suite.preflight()?;
    println!(
        "{}",
        json!({"phase":"suite_preflight","profile":geometry.profile,"suite_sha256":suite.sha256,
        "independent_q1":suite.q1.is_some(),"terminal_q1_sha256":suite.terminal_entry.as_ref().map(|t|t.sha256())})
    );
    Ok(())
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
    let geometry = suite.geometry()?;
    let (config, [a, b]) = rank_config_and_devices()?;
    if (suite.q1.is_some() || suite.terminal_entry.is_some()) && !config.math_mode()?.ordered() {
        return Err("joint Q1 qualification requires ordered target arithmetic".into());
    }
    let mut packs = BTreeMap::new();
    for pack in ["fp8", "engram_ihc", "mla", "moe"]
        .into_iter()
        .chain(config.math_mode()?.ordered().then_some("mla_fidelity"))
        .chain(config.math_mode()?.ordered().then_some("engram_fidelity"))
        .chain(config.experimental_prefill.then_some("prefill"))
        .chain(config.strict_q1.then_some(direct_q1::PACK))
        .chain(config.reuse_kv_prefill.then_some(reuse_prefill::PACK))
        .chain(
            config
                .experimental_ordered_prefill
                .then_some(prefill::ORDERED_PACK),
        )
    {
        packs.insert(
            pack,
            digest(&config.packs.join(pack).join("manifest.json"))?,
        );
    }
    println!(
        "{}",
        json!({"phase":"tested_artifacts","suite_sha256":suite.sha256,
        "lib_test_sha256":digest(&env::current_exe().map_err(err)?)?,"kernel_manifest_sha256":packs,
        "rank_manifest_sha256":config.ranks.each_ref().map(|r|&r.manifest_sha256),"math_version":MATH_VERSION,
        "arithmetic":format!("{:?}",config.math_mode()?),"q1_references_sha256":suite.q1.as_ref().map(|_|env_string("Q1_REFERENCES_SHA256")).transpose()?,
        "terminal_q1_sha256":suite.terminal_entry.as_ref().map(|t|t.sha256())})
    );
    let prefixes = usize::from(!suite.retained.is_empty());
    let layout = CacheLayout::new(
        geometry.context,
        geometry.slots,
        prefixes,
        geometry.prefill_rows,
    )
    .map_err(err)?;
    let [before_a, before_b] = [&a, &b].map(Context::memory_info);
    let before = [before_a.map_err(err)?, before_b.map_err(err)?];
    println!(
        "{}",
        json!({"phase":"profile","profile":geometry.profile,"max_context":geometry.context,
        "physical_slots":geometry.slots,"normal_profile_max_active_requests":geometry.max_active,
        "prefill_chunk_rows":geometry.prefill_rows,"paired_forward_requests":if suite.paired() || suite.q1.is_some() {2} else {0},"prefix_banks":prefixes,
        "planned_cache_bytes":layout.device_bytes(),"before_load_free_total_bytes":before})
    );
    let mut target = ResidentTarget::load([&a, &b], &config, &layout)?;
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    println!(
        "{}",
        json!({"phase":"loaded","target_loads":1,"profile":geometry.profile,"cache_bytes":target.cache_bytes(),
            "after_load_free_total_bytes":[a.memory_info().map_err(err)?,b.memory_info().map_err(err)?]})
    );
    // Time first on this load, with the ordinary entry's own warm-up and no layer observer.
    let terminal_q1 = if let Some(entry) = &suite.terminal_entry {
        entry.run(&mut target, &mut store, &config)?
    } else {
        0
    };
    let mut whole_failures = 0;
    for name in &suite.whole {
        let oracle = suite.cases[name].open()?;
        let slots = fresh_two(&mut target, &mut store)?;
        whole_failures += prefills(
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
    let mut full_sequence_shape_control = 0;
    let mut scheduled_rollback = 0;
    for r in &suite.rollback {
        let n = rollback(&mut target, &mut store, &suite, r)?;
        if r.terminal_reference.is_some() {
            scheduled_rollback += n;
        } else {
            full_sequence_shape_control += n;
        }
    }
    let mut no_spec = FailedStages::default();
    for n in &suite.no_spec {
        let checked = scheduled::clean(&mut target, &mut store, &suite, n)?;
        no_spec.bitwise += checked.bitwise;
        no_spec.reference += checked.reference;
    }
    let mut retained = 0;
    for &n in &suite.retained {
        retained += retained_replay(&mut target, &mut store, n)?;
    }
    let mut decode = 0;
    for d in &suite.decode {
        decode += d.run(&mut target, &mut store, &suite.cases)?;
    }
    let independent_q1 = if let Some(qualification) = &suite.q1 {
        qualification.run(&mut target, &mut store)?
    } else {
        0
    };
    target.drain()?;
    let failures = whole_failures
        + full_sequence_shape_control
        + scheduled_rollback
        + no_spec.bitwise
        + no_spec.reference
        + decode
        + independent_q1
        + terminal_q1
        + retained;
    println!(
        "{}",
        json!({"phase":"suite_summary","failed_stage_count":failures,"target_loads":1,
        "whole_shape_failed_stages":whole_failures,"whole_shape_cases":suite.whole.len(),
        "normal_decode_cases":suite.decode.len(),"normal_decode_failed_stages":decode,
        "independent_q1_enabled":suite.q1.is_some(),"independent_q1_failed_stages":independent_q1,
        "terminal_q1_enabled":suite.terminal_entry.is_some(),"terminal_q1_failed_stages":terminal_q1,
        "full_sequence_shape_control_failed_stages":full_sequence_shape_control,
        "full_sequence_shape_control_cases":suite.rollback.iter().filter(|r| r.terminal_reference.is_none()).count(),
        "scheduled_rollback_failed_stages":scheduled_rollback,
        "scheduled_rollback_cases":suite.rollback.iter().filter(|r| r.terminal_reference.is_some()).count(),
        "no_spec_bitwise_failed_stages":no_spec.bitwise,"no_spec_independent_reference_failed_stages":no_spec.reference,
        "no_spec_cases":suite.no_spec.len(),"retained_prefix_failed_stages":retained,"retained_prefix_cases":suite.retained.len()})
    );
    if failures > 0 {
        Err(format!(
            "{failures} resident stages failed strict comparison"
        ))
    } else {
        Ok(())
    }
}
