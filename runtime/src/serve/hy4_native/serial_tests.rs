use super::config::VerificationPolicy::{self, Batch, IndependentQ1, PlainQ1, SerialQ1};
use super::*;
use crate::executor::sample::{Stream, uniform};

fn setup(
    policy: VerificationPolicy,
    matches: [usize; 2],
    filler: i32,
) -> (
    BatchedScheduler<Backend<TestTarget>>,
    Arc<Mutex<Audit>>,
    std::path::PathBuf,
) {
    let arithmetic = if policy == IndependentQ1 {
        "ordered-fidelity"
    } else {
        "native"
    };
    let (path, mut trace) = trace_file_with_math("q1-control", policy != PlainQ1, arithmetic);
    trace.experts = true;
    let (engine, audit) = scheduler_with_policy("B", 1, policy, Some(trace), ());
    {
        let mut a = audit.lock().unwrap();
        a.head = TestHead::FutureSensitive;
        a.draft_matches = Some(matches);
        a.draft_filler = filler;
    }
    (engine, audit, path)
}

fn records(path: std::path::PathBuf) -> Vec<Value> {
    let data = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    data.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn member(id: u64, prompt: i64, budget: usize) -> GroupMember {
    GroupMember {
        id,
        prompt_ids: vec![prompt],
        max_tokens: budget,
        sampling: Sampling::GREEDY,
        thinking: false,
    }
}

#[test]
fn selector_distinguishes_plain_batch_and_serial_verifiers() {
    assert_eq!(opts(&[]).unwrap().verification, PlainQ1);
    assert!(opts(&["--hy4-verify", "serial-q1"]).is_err());
    let sha = "a".repeat(64);
    let mut flags = vec![
        "--dfly2-package",
        "d.qep",
        "--dfly2-manifest-sha256",
        &sha,
        "--dfly2-cubin",
        "k.cubin",
        "--dfly2-cubin-sha256",
        &sha,
    ];
    assert_eq!(opts(&flags).unwrap().verification, Batch);
    flags.extend(["--hy4-verify", "serial-q1"]);
    assert_eq!(opts(&flags).unwrap().verification, SerialQ1);
    *flags.last_mut().unwrap() = "batch";
    assert_eq!(opts(&flags).unwrap().verification, Batch);
    *flags.last_mut().unwrap() = "unknown";
    assert!(opts(&flags).is_err());
    *flags.last_mut().unwrap() = "independent-q1";
    assert!(opts(&flags).is_err());
    flags.push("--hy4-fidelity");
    assert_eq!(opts(&flags).unwrap().verification, IndependentQ1);
}

#[test]
fn greedy_plain_and_serial_have_identical_ids_at_every_rejection_and_cap() {
    let expected: Vec<i32> = (42..49).collect();
    let digest = |ids: &[i32]| {
        crate::execution_package::sha256(
            &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
        .hex()
    };
    for matches in 0..=5 {
        let (mut serial, audit, path) = setup(SerialQ1, [matches; 2], 71);
        serial.submit(1, vec![41], 7).unwrap();
        let ids = tokens(&finish(&mut serial), 1);
        assert_eq!(ids, expected);
        assert_eq!(
            digest(&ids),
            "b8a935939584677764363b5a8208390a392724c91718b182ee4c7aec435b0bc1"
        );
        let rows = records(path);
        let first = &rows[0]["rounds"][0];
        assert_eq!(rows[0]["verification_policy"], "serial-q1");
        assert_eq!(first["accepted"], matches);
        assert_eq!(first["target_forward_rows"], json!(vec![1; matches + 1]));
        for round in rows[0]["rounds"].as_array().unwrap() {
            assert_eq!(
                round["target_forward_count"],
                round["emitted_ids"].as_array().unwrap().len()
            );
            assert_eq!(round["verify_rows"], round["target_forward_count"]);
            assert_eq!(
                round["target_forward_expert_ids_by_layer"]
                    .as_array()
                    .unwrap()
                    .len(),
                round["target_forward_count"].as_u64().unwrap() as usize
            );
        }
        let audit = audit.lock().unwrap();
        assert_eq!(audit.runs.len(), 7);
        for (i, (_, past, inputs)) in audit.runs.iter().enumerate() {
            assert_eq!((*past, inputs.as_slice()), (i, &[41 + i as u32][..]));
        }
    }
    for cap in 1..=6 {
        let (mut serial, _, path) = setup(SerialQ1, [5; 2], 89);
        serial.submit(1, vec![41], cap + 1).unwrap();
        assert_eq!(tokens(&finish(&mut serial), 1), expected[..=cap]);
        let rows = records(path);
        let first = &rows[0]["rounds"][0];
        assert_eq!(first["target_forward_rows"], json!(vec![1; cap]));
        assert_eq!(first["accepted"], cap.min(5));
        assert_eq!(first["next_proposal_count"], 0);
    }
    let (mut plain, _, path) = setup(PlainQ1, [0; 2], 71);
    plain.submit(1, vec![41], 7).unwrap();
    assert_eq!(tokens(&finish(&mut plain), 1), expected);
    assert!(
        records(path)[0]["rounds"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["verification_policy"] == "plain-q1"
                && r["target_forward_rows"] == json!([1]))
    );
}

#[test]
fn changing_unaccepted_future_tokens_cannot_change_the_serial_target_draw() {
    let seed = (0..100)
        .find(|s| (0.6..0.9).contains(&uniform(*s, 2, Stream::Accept)))
        .unwrap();
    let sampling = Sampling {
        seed,
        ..HY4_MODEL_CARD
    };
    let run = |policy, filler| {
        let (mut engine, _, path) = setup(policy, [2; 2], filler);
        engine.submit_sampled(1, vec![41], 7, sampling).unwrap();
        let output = tokens(&finish(&mut engine), 1);
        let rows = records(path);
        (output, rows[0]["rounds"][0]["target_forward_rows"].clone())
    };
    // Q1 puts about 54% on draft 43; one batched future puts over 96% on it.
    let (serial71, shape) = run(SerialQ1, 71);
    assert_eq!(&serial71[..2], [42, 44]);
    assert_eq!(shape, json!([1]));
    let (serial89, _) = run(SerialQ1, 89);
    assert_eq!(&serial89[..2], &serial71[..2]);
    let (batch71, shape) = run(Batch, 71);
    let (batch89, _) = run(Batch, 89);
    assert_eq!(shape, json!([6]));
    assert_eq!(&batch71[..2], [42, 43]);
    assert_eq!(&batch89[..2], [42, 44]);
}

#[test]
fn paired_serial_lanes_can_reject_or_finish_on_eos_at_different_depths() {
    let (mut engine, audit, path) = setup(SerialQ1, [0, 5], 71);
    engine
        .submit_group(vec![member(1, 41, 7), member(2, 697, 7)], &[])
        .unwrap();
    let events = finish(&mut engine);
    assert_eq!(tokens(&events, 1), (42..49).collect::<Vec<_>>());
    assert_eq!(tokens(&events, 2), [698, 699, 700, EOS as i32]);
    if let Some(destination) = std::env::var_os("HY4_TEST_SERIAL_PAIR_TRACE") {
        std::fs::copy(&path, destination).unwrap();
    }
    let rows = records(path);
    let by_id = |id| {
        &rows
            .iter()
            .find(|r| r["response_id"] == trace::response_id("q1-control", id))
            .unwrap()["rounds"][0]
    };
    let (left, right) = (by_id(1), by_id(2));
    assert_eq!(left["target_forward_rows"], json!([1]));
    assert_eq!(right["target_forward_rows"], json!([1, 1, 1]));
    assert_eq!(right["accepted"], 3);
    assert_eq!(right["next_proposal_count"], 0);
    assert_eq!(left["group_timing"], right["group_timing"]);
    assert_eq!(audit.lock().unwrap().pairs, [(0, 1)]);
    let expected: Vec<_> = (699..=716).map(|i| i % 512).collect();
    assert_eq!(right["expert_ids_by_layer"][0], json!(expected));
}

#[test]
fn failure_after_the_second_serial_commit_publishes_no_partial_round() {
    let (mut engine, audit, path) = setup(SerialQ1, [5; 2], 71);
    let group = || vec![member(1, 41, 7), member(2, 60, 7)];
    engine.submit_group(group(), &[]).unwrap();
    let mut events = vec![];
    while tokens(&events, 2).is_empty() {
        engine.step(&mut events).unwrap();
    }
    events.clear();
    {
        let mut a = audit.lock().unwrap();
        a.fail_second_commit_bank = Some(1);
        a.fail_on_pair_number = Some(2);
    }
    let error = engine.step(&mut events).unwrap_err();
    assert!(error.message.contains("restart sm80-serve"));
    assert!(events.is_empty());
    assert_eq!(engine.capacity(), 0);
    assert_eq!(audit.lock().unwrap().pairs, [(0, 1), (0, 1)]);
    assert!(records(path).is_empty());
    let (mut fresh, _, path) = setup(SerialQ1, [5; 2], 71);
    fresh.submit_group(group(), &[]).unwrap();
    let events = finish(&mut fresh);
    assert_eq!(tokens(&events, 1), (42..49).collect::<Vec<_>>());
    assert_eq!(tokens(&events, 2), (61..68).collect::<Vec<_>>());
    assert_eq!(records(path).len(), 2);
}

#[test]
fn experimental_independent_verification_submits_one_multirow_ticket_per_lane() {
    let seed = (0..100)
        .find(|s| (0.6..0.9).contains(&uniform(*s, 2, Stream::Accept)))
        .unwrap();
    let sampling = Sampling {
        seed,
        ..HY4_MODEL_CARD
    };
    for filler in [71, 89] {
        let (mut engine, audit, path) = setup(IndependentQ1, [2; 2], filler);
        let members = [(1, 7), (2, 3)]
            .into_iter()
            .map(|(id, budget)| GroupMember {
                sampling,
                ..member(id, 41, budget)
            })
            .collect();
        engine.submit_group(members, &[]).unwrap();
        let output = finish(&mut engine);
        for id in [1, 2] {
            assert_eq!(tokens(&output, id)[..2], [42, 44]);
        }
        if filler == 71
            && let Some(dest) = std::env::var_os("HY4_TEST_INDEPENDENT_PAIR_TRACE")
        {
            std::fs::copy(&path, dest).unwrap();
        }
        let rows = records(path);
        for (slot, budget) in [(0, 6), (1, 2)] {
            let row = rows
                .iter()
                .find(|r| r["residency"]["slot"] == slot)
                .unwrap();
            assert_eq!(row["verification_policy"], "independent-q1");
            let round = &row["rounds"][0];
            assert_eq!(round["verification_policy"], "independent-q1");
            assert_eq!(round["target_forward_rows"], json!([budget]));
            assert_eq!(round["target_forward_count"], 1);
            assert_eq!(round["emitted_ids"], json!([44]));
            assert!(audit.lock().unwrap().independent.contains(&(slot, budget)));
        }
        assert_eq!(audit.lock().unwrap().pairs[0], (0, 1));
    }
}
