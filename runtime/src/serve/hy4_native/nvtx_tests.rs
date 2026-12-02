use super::*;
use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int};

#[derive(Default)]
struct Capture {
    stack: Vec<String>,
    submissions: Vec<(&'static str, usize, Option<usize>, Option<String>)>,
    pushes: usize,
    pops: usize,
    max_depth: usize,
}

thread_local! { static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) }; }

unsafe extern "C" fn push(label: *const c_char) -> c_int {
    // SAFETY: the real writer passes its live NUL-terminated CString to this NVTX ABI mock.
    let label = unsafe { CStr::from_ptr(label) }
        .to_string_lossy()
        .into_owned();
    CAPTURE.with_borrow_mut(|state| {
        let state = state.as_mut().unwrap();
        state.stack.push(label);
        state.max_depth = state.max_depth.max(state.stack.len());
        state.pushes += 1;
    });
    0
}

unsafe extern "C" fn pop() -> c_int {
    CAPTURE.with_borrow_mut(|state| {
        let state = state.as_mut().unwrap();
        state.stack.pop();
        state.pops += 1;
    });
    0
}

pub(super) fn submission(kind: &'static str, rank: usize, slot: Option<usize>) {
    CAPTURE.with_borrow_mut(|state| {
        if let Some(rec) = state {
            rec.submissions
                .push((kind, rank, slot, rec.stack.last().cloned()));
        }
    });
}

fn capture<T>(f: impl FnOnce() -> T) -> (T, Capture) {
    CAPTURE.set(Some(Capture::default()));
    let output = f();
    let rec = CAPTURE.take().unwrap();
    assert_eq!(rec.pushes, rec.pops);
    assert!(rec.stack.is_empty());
    (output, rec)
}

fn ranges(instance: &str, slots: usize) -> nvtx::RequestRanges {
    nvtx::RequestRanges::new(
        nvtx::Nvtx::recording(push, pop),
        instance.to_owned(),
        [5, 3],
        slots,
        config::OrderedPrefill::Off,
    )
}

fn label(raw: &str) -> Value {
    assert!(raw.is_ascii());
    serde_json::from_str(raw.strip_prefix("hy4.work.v1 ").unwrap()).unwrap()
}

#[test]
fn reuse_kv_prefill_identifies_both_packs_on_request_and_prefill_ranges() {
    let opts = opts(&["--profile", "B", "--hy4-reuse-kv-prefill"]).unwrap();
    let instance = "cpu-mock-reuse-prefill";
    let path = trace_path(instance);
    let trace = trace::Trace::open(
        &path,
        instance.into(),
        false,
        opts.tiled_prefill,
        opts.ordered_prefill,
        opts.strict_q1,
        opts.arithmetic(),
        Some("ordered"),
        None,
        opts.split,
    )
    .unwrap();
    let ranges = nvtx::RequestRanges::new(
        nvtx::Nvtx::recording(push, pop),
        instance.into(),
        opts.devices,
        opts.profile.slots,
        opts.ordered_prefill,
    );
    let (mut scheduler, _) = profiled_scheduler("B", 0, true, Some(trace), ranges);
    let (events, rec) = capture(|| {
        scheduler.submit(17, vec![24; 32], 6).unwrap();
        finish(&mut scheduler)
    });
    let raw = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let row: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(row["output_ids"], json!(tokens(&events, 17)));
    assert_eq!(row["arithmetic"], "ordered-fidelity");
    assert_eq!(row["ordered_prefill"], true);
    assert_eq!(row["reuse_kv_prefill"], true);
    assert_eq!(row["ordered_prefill_pack"]["pack"], "prefill_faithful");
    assert_eq!(row["reuse_kv_prefill_pack"]["pack"], "prefill_reuse_kv");

    let mut prefill_ranks = [false; 2];
    let mut verify = false;
    let mut proposal = false;
    for (_, rank, _, raw) in &rec.submissions {
        let range = label(raw.as_ref().unwrap());
        let work = &range["work"][0];
        assert_eq!(work[0], row["response_id"]);
        assert_eq!(range["rank"], *rank);
        assert_eq!(range["device"], opts.devices[*rank]);
        if work[2] == "prefill" {
            prefill_ranks[*rank] = true;
            assert!(work[1].is_null());
            assert!(range.get("target_forward_index").is_none());
            for field in [
                "arithmetic",
                "ordered_prefill",
                "ordered_prefill_pack",
                "reuse_kv_prefill",
                "reuse_kv_prefill_pack",
            ] {
                assert_eq!(range[field], row[field]);
            }
        } else {
            assert!(range.get("reuse_kv_prefill").is_none());
            assert!(range.get("reuse_kv_prefill_pack").is_none());
            verify |= work[2] == "verify" && range["target_forward_rows"].is_number();
            proposal |= work[2] == "next_proposal";
        }
    }
    assert_eq!(prefill_ranks, [true, true]);
    assert!(verify && proposal);
    if let Some(dir) = std::env::var_os("HY4_TEST_REUSE_PREFILL_RECEIPTS") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join("cpu-mock-rounds.jsonl"), raw).unwrap();
        std::fs::write(
            dir.join("cpu-mock-nvtx.json"),
            json!(rec.submissions).to_string(),
        )
        .unwrap();
    }
}

#[test]
fn single_and_paired_ranges_join_the_issuing_slot_rank_phase_and_http_round() {
    let instance = "request-🧪-\"";
    for (lanes, draft) in [(1, false), (1, true), (2, false), (2, true)] {
        let (path, trace) = trace_file(instance, draft);
        let (mut scheduler, _) =
            profiled_scheduler("B", 0, draft, Some(trace), ranges(instance, 16));
        let members: Vec<_> = (0..lanes)
            .map(|i| GroupMember {
                id: 40 + i as u64,
                prompt_ids: vec![20 + i as i64],
                max_tokens: 8,
                sampling: Sampling::GREEDY,
                thinking: false,
            })
            .collect();
        scheduler.submit_group(members, &[]).unwrap();
        let (events, rec) = capture(|| finish(&mut scheduler));
        assert_eq!(rec.max_depth, 1);
        let jsonl = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let rows: Vec<Value> = jsonl
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), lanes);
        let mut layers = vec![];
        let mut initial = 0;
        let mut next = 0;
        let mut copies = 0;
        for (kind, rank, slot, raw) in &rec.submissions {
            let v = label(raw.as_ref().expect("submission is scoped"));
            assert!(v.get("reuse_kv_prefill").is_none());
            assert_eq!(v["instance_id"], instance);
            assert_eq!(v["rank"], *rank);
            assert_eq!(v["device"], [5, 3][*rank]);
            assert_eq!(v["work"].as_array().unwrap().len(), 1);
            let work = &v["work"][0];
            let row = rows.iter().find(|r| r["response_id"] == work[0]).unwrap();
            assert_eq!(row["nvtx_enabled"], true);
            assert_eq!(row["nvtx_clock"], "profiler_capture");
            let owner = row["residency"]["slot"].as_u64().unwrap() as usize;
            if let Some(actual) = slot {
                assert_eq!(owner, *actual);
            }
            if let Some(index) = work[1].as_u64() {
                let round = &row["rounds"][index as usize];
                assert_eq!(
                    round["round_id"],
                    format!("{}/{}", work[0].as_str().unwrap(), index)
                );
                assert_eq!(round["group_timing"]["group_id"], v["group_id"]);
                assert_eq!(v["group_id"].is_string(), lanes == 2);
                match *kind {
                    "proposal" => {
                        assert_eq!(work[2], "next_proposal");
                        assert_eq!(*rank, 1);
                        assert_eq!(round["next_proposal_count"], 5);
                        next += 1;
                    }
                    "cache" => {
                        assert_eq!(work[2], "verify");
                        copies += 1;
                    }
                    "layers" | "head" => {
                        assert_eq!(work[2], "verify");
                        if index == 0 {
                            layers.push((owner, *rank, *kind));
                        }
                    }
                    _ => panic!("unexpected {kind}"),
                }
            } else {
                assert!(v["group_id"].is_null());
                if *kind == "proposal" {
                    assert_eq!(work[2], "next_proposal");
                    assert_eq!(*rank, 1);
                    initial += 1;
                } else {
                    assert_eq!(work[2], "prefill");
                }
            }
        }
        if lanes == 2 {
            assert_eq!(
                layers,
                [
                    (0, 0, "layers"),
                    (0, 1, "layers"),
                    (1, 0, "layers"),
                    (0, 1, "head"),
                    (1, 1, "layers")
                ]
            );
        } else {
            assert_eq!(layers, [(0, 0, "layers"), (0, 1, "layers")]);
        }
        assert_eq!(initial, if draft { lanes } else { 0 });
        assert_eq!(next > 0, draft);
        assert!(copies > 0);
        for lane in 0..lanes {
            let id = 40 + lane as u64;
            let row = rows
                .iter()
                .find(|row| row["response_id"] == trace::response_id(instance, id))
                .unwrap();
            assert_eq!(row["output_ids"], json!(tokens(&events, id)));
        }
    }
}

#[test]
fn exact_prefix_hit_without_jsonl_labels_only_the_restored_rank1_head() {
    let (mut engine, _) = profiled_scheduler("B", 1, false, None, ranges("cache", 16));
    let prompt = vec![24; 64];
    let (_, cold) = capture(|| {
        engine.submit(1, prompt.clone(), 1).unwrap();
        finish(&mut engine)
    });
    assert!(cold.pushes > 0);
    let (events, warm) = capture(|| {
        assert_eq!(engine.submit(2, prompt, 1).unwrap(), 64);
        finish(&mut engine)
    });
    assert_eq!(tokens(&events, 2), [25]);
    assert_eq!(warm.submissions.len(), 1);
    let (kind, rank, slot, raw) = &warm.submissions[0];
    assert_eq!((*kind, *rank, *slot), ("restored_head", 1, Some(0)));
    assert_eq!(
        label(raw.as_ref().unwrap())["work"],
        json!([[trace::response_id("cache", 2), null, "prefill"]])
    );
}

#[test]
fn paired_serial_ranges_identify_each_actual_one_row_target_forward() {
    use config::VerificationPolicy::SerialQ1;
    use std::collections::{BTreeMap, BTreeSet};
    let instance = "serial-pair-ranges";
    let (path, trace) = trace_file(instance, true);
    let (mut engine, audit) =
        scheduler_with_policy("B", 0, SerialQ1, Some(trace), ranges(instance, 16));
    {
        let mut a = audit.lock().unwrap();
        a.draft_matches = Some([0, 5]);
        a.draft_filler = 71;
    }
    let members = [(41, 2), (89, 7)]
        .into_iter()
        .enumerate()
        .map(|(slot, (input, budget))| GroupMember {
            id: 40 + slot as u64,
            prompt_ids: vec![input],
            max_tokens: budget,
            sampling: Sampling::GREEDY,
            thinking: false,
        })
        .collect();
    engine.submit_group(members, &[]).unwrap();
    let (_, rec) = capture(|| finish(&mut engine));
    assert_eq!(rec.max_depth, 1);
    let records = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let traces: Vec<Value> = records
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let mut ranks = BTreeMap::<(usize, usize), BTreeSet<usize>>::new();
    for (kind, rank, slot, raw) in rec.submissions {
        let range = label(raw.as_ref().unwrap());
        let work = &range["work"][0];
        if work[2] != "verify" {
            assert!(range.get("target_forward_index").is_none());
            assert!(range.get("target_forward_rows").is_none());
            continue;
        }
        let record = traces.iter().find(|r| r["response_id"] == work[0]).unwrap();
        let round = &record["rounds"][work[1].as_u64().unwrap() as usize];
        assert_eq!(work[1], 0);
        assert_eq!(range["group_id"], round["group_timing"]["group_id"]);
        assert!(range["group_id"].is_string());
        let index = range["target_forward_index"].as_u64().unwrap() as usize;
        assert_eq!(range["target_forward_rows"], 1);
        assert_eq!(round["target_forward_rows"][index], 1);
        assert_eq!(range["rank"], rank);
        if matches!(kind, "layers" | "head") {
            let slot = slot.unwrap();
            assert_eq!(record["residency"]["slot"], slot);
            ranks.entry((slot, index)).or_default().insert(rank);
        }
    }
    let expected: BTreeMap<_, _> = [(0, 1), (1, 6)]
        .into_iter()
        .flat_map(|(slot, calls)| (0..calls).map(move |i| ((slot, i), BTreeSet::from([0, 1]))))
        .collect();
    assert_eq!(ranks, expected);
}

#[test]
fn disabled_dispatch_and_unrelated_threads_have_no_range_and_errors_pop() {
    let (mut baseline, _) = scheduler(0, true);
    let (_, off) = capture(|| {
        baseline.submit(1, vec![12], 4).unwrap();
        finish(&mut baseline)
    });
    assert_eq!(off.pushes, 0);
    assert!(off.submissions.iter().all(|s| s.3.is_none()));
    let (mut profiled, audit) = profiled_scheduler("B", 0, true, None, ranges("failure", 16));
    profiled.submit(2, vec![10], 4).unwrap();
    audit.lock().unwrap().fail_next = true;
    let (_, error) = capture(|| profiled.step(&mut vec![]).unwrap_err());
    assert!(error.pushes > 0);
    profiled.cancel(2).unwrap();
    let (_, parent) = capture(|| {
        use crate::serve::hy4_native::nvtx::{Phase, Profiling, RankRanges};
        let layout = CacheLayout::new(16_384, 16, 0, 8).unwrap();
        let bytes = layout.device_bytes();
        let mut store = CacheStore::new(layout, bytes).unwrap();
        let mut target = TestTarget {
            audit,
            words: HashMap::new(),
            draft: false,
            tracing: false,
            routes: vec![],
        };
        let (slot, _) = store.open(&mut target, 0, &[]).unwrap();
        let mut trace = ranges("threads", 16);
        trace.attach(slot, 70);
        let work = trace
            .work(
                slot,
                Phase::Verify {
                    forward_index: 0,
                    rows: 1,
                },
                None,
            )
            .unwrap();
        let _range = work.enter(0);
        let (_, foreign) = std::thread::spawn(|| capture(|| submission("unrelated", 0, None)))
            .join()
            .unwrap();
        assert!(foreign.submissions[0].3.is_none());
        submission("owner", 0, Some(slot.index()));
    });
    assert_eq!(parent.max_depth, 1);
    assert!(parent.submissions[0].3.is_some());
}

#[test]
fn native_profile_uses_attached_identity_actual_prefill_rows_and_verify_index() {
    use crate::cuda::{Context, LaunchConfig, ffi::mock, profile};
    use nvtx::{Phase, Profiling, RankRanges};
    mock::reset();
    let r0 = Context::with_driver(mock::driver(), 1).unwrap();
    let r1 = Context::with_driver(mock::driver(), 0).unwrap();
    let instance = "native-cuda-scope";
    let path = trace_path(instance);
    let head = json!({"abi":"hy4-fp32-head-singleton/v1","rank":1});
    let ihc: Value =
        serde_json::from_str(include_str!("../../package/hy4_ordered_ihc_v1.json")).unwrap();
    let selections = [("ordered_head_singleton", Some(&head)), ("ordered_ihc", Some(&ihc))];
    let session = profile::Session::prepare(
        &path, std::num::NonZeroU32::MIN, instance, [&r0, &r1], &selections,
    )
        .unwrap()
        .activate()
        .unwrap();
    let mut ranges = nvtx::RequestRanges::new(
        None,
        instance.into(),
        [1, 0],
        16,
        config::OrderedPrefill::Off,
    )
    .with_cuda(Some(session));
    assert!(!ranges.nvtx_enabled());
    let (rounds, trace) = trace_file_with_math(instance, false, "ordered-fidelity");
    let mut trace = trace.with_experiment_packs(None, None, None, None, Some(head.clone()), Some(ihc.clone()));
    let mut request = trace.begin(71, 0, &[24], Sampling::GREEDY);
    request.prefilled(65, trace.nanos());
    trace.finish(request, 0, config::VerificationPolicy::PlainQ1, ranges.nvtx_enabled()).unwrap();
    let row: Value = serde_json::from_slice(&std::fs::read(&rounds).unwrap()).unwrap();
    std::fs::remove_file(rounds).unwrap();
    assert_eq!(row["response_id"], trace::response_id(instance, 71));
    assert_eq!(row["nvtx_enabled"], false);
    assert_eq!(row["nvtx_clock"], Value::Null);
    let layout = CacheLayout::new(16_384, 16, 0, 8).unwrap();
    let bytes = layout.device_bytes();
    let mut store = CacheStore::new(layout, bytes).unwrap();
    let (_, audit) = scheduler(0, true);
    let mut target = TestTarget {
        audit,
        words: HashMap::new(),
        draft: false,
        tracing: false,
        routes: vec![],
    };
    let (a, _) = store.open(&mut target, 0, &[]).unwrap();
    let (b, _) = store.open(&mut target, 0, &[]).unwrap();
    ranges.attach(a, 71);
    ranges.attach(b, 72);
    ranges.advance(b);
    let prefill = ranges.work(a, Phase::Prefill, None).unwrap();
    let verify = ranges
        .work(
            b,
            Phase::Verify {
                forward_index: 5,
                rows: 1,
            },
            Some(7),
        )
        .unwrap();
    let stream = r0.stream().unwrap();
    let module = r0.load_module(b"module").unwrap();
    let body = module.get_function("body").unwrap();
    let launch = || {
        stream
            .launch(&body, LaunchConfig::one_dimensional(3, 32), &[])
            .unwrap()
    };
    {
        let _guard = prefill.enter_prefill(0, 3, 8);
        launch();
    }
    {
        let _guard = verify.enter(0);
        launch();
    }
    launch();
    stream.close().unwrap();
    drop(ranges);
    let data = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let rows: Vec<Value> = data
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["instance_id"], row["instance_id"]);
    for (field, expected) in selections {
        assert_eq!(rows[0][field], *expected.unwrap());
        assert_eq!(rows[0][field], row[field]);
    }
    let fence = rows.iter().find(|row| row["record"] == "fence").unwrap();
    let cells = fence["batches"][0]["observations"].as_array().unwrap();
    let scope = |request| {
        cells
            .iter()
            .find_map(|c| {
                (c["scope"]["response_id"] == trace::response_id(instance, request))
                    .then_some(&c["scope"])
            })
            .unwrap()
    };
    assert_eq!(fence["rank"], 0);
    assert_eq!(fence["device"], 1);
    assert_eq!(scope(71)["rows"], 3);
    assert_eq!(scope(71)["prefill_start"], 8);
    assert_eq!(scope(71)["phase"], "prefill");
    assert_eq!(scope(72)["forward_index"], 5);
    assert_eq!(scope(72)["rows"], 1);
    assert_eq!(scope(72)["round"], 1);
    assert_eq!(scope(72)["group_id"], trace::group_id(instance, 7));
    assert_eq!(scope(72)["slot"], b.index());
    assert_eq!(cells.iter().filter(|c| c["scope"].is_null()).count(), 1);
}
