use super::*;
use crate::hy4_cache::{HIDDEN_BYTES, Span};
use crate::serve::engine::{BatchEvent, BatchedEngine, GroupMember};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn opts(args: &[&str]) -> Result<Options, String> {
    Options::parse(args.iter().map(|s| s.to_string()).collect())
}

#[test]
fn profiles_select_checked_geometry_and_leave_cuda_closed_by_default() {
    for (name, ctx, slots, batch) in [
        ("A", 262144, 5, 3),
        ("1M", 1048576, 1, 1),
        ("B", 16384, 16, 16),
    ] {
        let o = opts(&["--profile", name]).unwrap();
        assert_eq!(
            (o.profile.context, o.profile.slots, o.serve.max_batch),
            (ctx, slots, batch)
        );
        assert!(!o.execute);
        assert!(!o.tiled_prefill);
        assert_eq!(o.arithmetic(), "native");
        assert!(o.serve.thinking);
        assert_eq!(
            o.serve.sampling_policy(),
            super::super::SamplingPolicy::flags(Sampling::GREEDY)
        );
        assert!(
            CacheLayout::new(ctx, slots, 0, o.prefill_chunk)
                .unwrap()
                .device_bytes()
                .into_iter()
                .all(|v| v > 0)
        );
    }
    assert_eq!(
        opts(&["--max-context", "16384", "--max-batch", "16"])
            .unwrap()
            .profile
            .name,
        "B"
    );
    assert!(opts(&["--hy4-tiled-prefill"]).unwrap().tiled_prefill);
    assert_eq!(
        opts(&["--hy4-fidelity"]).unwrap().arithmetic(),
        "ordered-fidelity"
    );
    let digest = "ab".repeat(32);
    let image_digest = "CD".repeat(32);
    let mut draft_flags = vec![
        "--dfly2-package",
        "draft.qep",
        "--dfly2-manifest-sha256",
        &digest,
        "--dfly2-cubin",
        "draft.cubin",
    ];
    assert!(
        opts(&draft_flags)
            .err()
            .unwrap()
            .contains("--dfly2-cubin-sha256")
    );
    draft_flags.extend(["--dfly2-cubin-sha256", "wrong"]);
    assert!(opts(&draft_flags).is_err());
    *draft_flags.last_mut().unwrap() = &image_digest;
    let draft = opts(&draft_flags).unwrap().draft.unwrap();
    assert_eq!(draft.cubin_sha256, image_digest.to_ascii_lowercase());
    assert_eq!(draft.arithmetic(), "ordered");
    for flags in [
        &["--profile", "A", "--slots", "16"][..],
        &["--max-context", "32768"],
        &["--pp-split", "21"],
        &["--device1", "0"],
        &["--device0", "-3"],
        &["--rank0-package", "one.qep"],
        &["--execute"],
        &["--prefill-chunk", "0"],
        &["--validate-request", "input.json"],
        &["--mtp", "5"],
        &["--dfly2-cubin", "kernel"],
        &["--dfly2-cubin-sha256", &digest],
        &["--execute", "--dry-run"],
        &["--unknown"],
        &["--hy4-fidelity", "--hy4-tiled-prefill"],
        &["--dfly2-arithmetic", "tensor-core"],
        &["--dfly2-arithmetic", "fp32"],
    ] {
        assert!(opts(flags).is_err(), "{flags:?}");
    }
}

#[derive(Default)]
struct Audit {
    runs: Vec<(usize, usize, Vec<u32>)>,
    restored: Vec<usize>,
    drafts: Vec<(usize, i32)>,
    pairs: Vec<(usize, usize)>,
    fail_next: bool,
    fail_second_commit_bank: Option<usize>,
    copies_until_failure: Option<usize>,
    completed_after_arm: usize,
    cancel_during_pair: Option<Arc<std::sync::atomic::AtomicBool>>,
}

// The test target stores one word in each simulated hidden row. Committed positions, prefix
// copies, verification, sampling and scheduling all use the production paths.
struct TestTarget {
    audit: Arc<Mutex<Audit>>,
    words: HashMap<(usize, u64), i32>,
    draft: bool,
}

impl CacheIo for TestTarget {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        let fail = self.audit.lock().unwrap().copies_until_failure == Some(0);
        for op in ops {
            let values: Vec<_> = self
                .words
                .iter()
                .filter_map(|(&(rank, addr), &v)| {
                    (rank == op.src.rank
                        && (op.src.offset..op.src.offset + op.src.bytes).contains(&addr))
                    .then(|| (addr - op.src.offset, v))
                })
                .collect();
            self.words.retain(|&(r, a), _| {
                r != op.dst.rank || !(op.dst.offset..op.dst.offset + op.dst.bytes).contains(&a)
            });
            for (offset, v) in values {
                self.words.insert((op.dst.rank, op.dst.offset + offset), v);
            }
            if fail {
                self.audit.lock().unwrap().copies_until_failure = None;
                return Err("injected second slot commit copy failure".into());
            }
        }
        let mut audit = self.audit.lock().unwrap();
        if let Some(remaining) = &mut audit.copies_until_failure {
            *remaining -= 1;
            audit.completed_after_arm += 1;
        }
        Ok(())
    }
}

fn logits(token: i32) -> Vec<f32> {
    let mut scores = vec![-100.; crate::executor::hy4::VOCAB];
    scores[token as usize] = 2.;
    scores[(token + 1) as usize] = 1.9;
    scores
}

impl Target for TestTarget {
    fn forward_pair(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
    ) -> Result<[Vec<f32>; 2], String> {
        assert_ne!(a.slot_index(), b.slot_index());
        let mut audit = self.audit.lock().unwrap();
        audit.pairs.push((a.slot_index(), b.slot_index()));
        if audit.fail_second_commit_bank == Some(b.slot_index()) {
            audit.fail_second_commit_bank = None;
            audit.copies_until_failure = Some(1);
        }
        if let Some(cancel) = audit.cancel_during_pair.take() {
            cancel.store(true, std::sync::atomic::Ordering::Release);
        }
        drop(audit);
        Ok([self.forward(a, head)?, self.forward(b, head)?])
    }
    fn forward(&mut self, plan: &TargetPlan<'_>, head: HeadRows) -> Result<Vec<f32>, String> {
        let ids: Vec<_> = plan.rows().iter().map(|r| r.token).collect();
        let mut audit = self.audit.lock().unwrap();
        audit
            .runs
            .push((plan.slot_index(), plan.past().len(), ids.clone()));
        if std::mem::take(&mut audit.fail_next) {
            return Err("test launch failed after drain".into());
        }
        let Span { rank, offset, .. } = plan.write_hidden();
        let mut out = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let token = if id == 700 { EOS as i32 } else { id as i32 + 1 };
            self.words
                .insert((rank, offset + (i * HIDDEN_BYTES) as u64), token);
            if matches!(head, HeadRows::All) || matches!(head, HeadRows::Last) && i + 1 == ids.len()
            {
                out.extend(logits(token));
            }
        }
        Ok(out)
    }
    fn restored_head(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String> {
        self.audit.lock().unwrap().restored.push(past.len());
        let span = past.hidden().ok_or("missing committed hidden")?;
        self.words
            .get(&(span.rank, span.offset))
            .copied()
            .map(logits)
            .ok_or("missing copied hidden".into())
    }
    fn set_routing_trace(&mut self, _: bool) {}
    fn take_routing_trace(&mut self, _: crate::hy4_cache::Ticket) -> Option<Vec<Vec<u16>>> {
        None
    }
    fn has_drafter(&self) -> bool {
        self.draft
    }
    fn propose(
        &mut self,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String> {
        self.audit.lock().unwrap().drafts.push((past.len(), anchor));
        Ok(DraftBlock::test_point_mass(
            past.len(),
            anchor,
            [anchor + 1, anchor + 2, 3, 4, 5],
            sampling,
        ))
    }
}

fn scheduler(
    prefixes: usize,
    dfly: bool,
) -> (BatchedScheduler<Backend<TestTarget>>, Arc<Mutex<Audit>>) {
    scheduler_with_trace(prefixes, dfly, None)
}

fn scheduler_with_trace(
    prefixes: usize,
    dfly: bool,
    trace: Option<trace::Trace>,
) -> (BatchedScheduler<Backend<TestTarget>>, Arc<Mutex<Audit>>) {
    profile_scheduler("B", prefixes, dfly, trace)
}

fn profile_scheduler(
    name: &str,
    prefixes: usize,
    dfly: bool,
    trace: Option<trace::Trace>,
) -> (BatchedScheduler<Backend<TestTarget>>, Arc<Mutex<Audit>>) {
    let profile = opts(&["--profile", name]).unwrap().profile;
    let layout = CacheLayout::new(profile.context, profile.slots, prefixes, 32).unwrap();
    let bytes = layout.device_bytes();
    let audit = Arc::new(Mutex::new(Audit::default()));
    let target = TestTarget {
        audit: audit.clone(),
        words: HashMap::new(),
        draft: dfly,
    };
    let backend = Backend::new(
        target,
        CacheStore::new(layout, bytes).unwrap(),
        prefixes,
        true,
        trace,
    );
    (
        BatchedScheduler::new(backend, profile.batch, 32, profile.context, vec![EOS])
            .with_resident_slots(profile.slots),
        audit,
    )
}

fn trace_file(label: &str, dfly: bool) -> (std::path::PathBuf, trace::Trace) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "sm80-hy4-{label}-{}-{nonce}.jsonl",
        std::process::id()
    ));
    let trace = trace::Trace::open(
        &path,
        label.to_owned(),
        false,
        false,
        "native",
        dfly.then_some("ordered"),
    )
    .unwrap();
    (path, trace)
}

#[test]
fn five_resident_prompts_advance_in_decode_batches_of_three() {
    for dfly in [false, true] {
        let (path, trace) = trace_file("profile-A", dfly);
        let (mut engine, _) = profile_scheduler("A", 0, dfly, Some(trace));
        assert_eq!(engine.capacity(), 5);
        for id in 1..=5 {
            engine.submit(id, vec![id as i64 * 10; 96], 8).unwrap();
        }
        assert_eq!(engine.capacity(), 0);
        let mut all = Vec::new();
        while !engine.is_idle() {
            let mut step = vec![];
            engine.step(&mut step).unwrap();
            let advanced: std::collections::HashSet<_> = step
                .iter()
                .filter_map(|event| {
                    if let BatchEvent::Token { id, .. } = event {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            assert!(advanced.len() <= 3);
            all.extend(step);
        }
        assert_eq!(engine.capacity(), 5);
        let records = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let slots: Vec<Value> = records
            .lines()
            .map(|line| {
                let value: Value = serde_json::from_str(line).unwrap();
                value["residency"].clone()
            })
            .collect();
        let distinct: std::collections::HashSet<_> =
            slots.iter().map(|s| s["slot"].as_u64().unwrap()).collect();
        assert_eq!(distinct.len(), 5);
        let last_full = slots
            .iter()
            .map(|s| s["start_ns"].as_u64().unwrap())
            .max()
            .unwrap();
        let first_free = slots
            .iter()
            .map(|s| s["end_ns"].as_u64().unwrap())
            .min()
            .unwrap();
        assert!(last_full < first_free);
        for id in 1..=5 {
            assert_eq!(
                tokens(&all, id),
                ((id as i32 * 10 + 1)..=(id as i32 * 10 + 8)).collect::<Vec<_>>()
            );
        }
    }
}

fn finish(s: &mut impl BatchedEngine) -> Vec<BatchEvent> {
    let mut events = vec![];
    for _ in 0..64 {
        if s.is_idle() {
            return events;
        }
        s.step(&mut events).unwrap();
    }
    panic!("scheduler did not finish its short prompts");
}

fn tokens(events: &[BatchEvent], id: u64) -> Vec<i32> {
    events
        .iter()
        .filter_map(|e| match *e {
            BatchEvent::Token { id: got, token } if got == id => Some(token),
            _ => None,
        })
        .collect()
}

#[test]
fn warm_exact_and_partial_hits_restore_their_own_sampling_state() {
    let (mut s, audit) = scheduler(2, false);
    let prompt = vec![40; 64];
    assert_eq!(s.submit(1, prompt.clone(), 2).unwrap(), 0);
    assert_eq!(tokens(&finish(&mut s), 1), [41, 42]);
    let settings = Sampling {
        temperature: 0.9,
        top_k: 2,
        seed: 184,
        presence_penalty: 1.5,
        ..Sampling::GREEDY
    };
    assert_eq!(
        s.submit_sampled(2, prompt.clone(), 3, settings).unwrap(),
        64
    );
    let warm = tokens(&finish(&mut s), 2);
    assert_eq!(audit.lock().unwrap().restored, [64]);
    let (mut cold, _) = scheduler(0, false);
    cold.submit_sampled(2, prompt.clone(), 3, settings).unwrap();
    assert_eq!(warm, tokens(&finish(&mut cold), 2));
    let mut suffix = prompt;
    suffix.extend([62, 70]);
    assert_eq!(s.submit(3, suffix, 1).unwrap(), 64);
    assert_eq!(tokens(&finish(&mut s), 3), [71]);
    assert_eq!(audit.lock().unwrap().runs.last().unwrap().2, [62, 70]);
}

#[test]
fn aligned_warm_prompts_reuse_the_retained_interior_page_after_the_suffix_changes() {
    let prompt = vec![10; 128];
    for entries in [1, 2] {
        let (mut engine, _) = scheduler(entries, false);
        assert_eq!(engine.submit(1, prompt.clone(), 1).unwrap(), 0);
        assert_eq!(tokens(&finish(&mut engine), 1), [11]);
        if entries == 2 {
            assert_eq!(engine.submit(2, prompt.clone(), 1).unwrap(), 128);
            assert_eq!(tokens(&finish(&mut engine), 2), [11]);
        }
        let mut other = prompt.clone();
        other[127] = 80;
        assert_eq!(engine.submit(3, other, 1).unwrap(), 64);
        assert_eq!(tokens(&finish(&mut engine), 3), [81]);
    }
}

#[test]
fn short_conversations_share_user_content_and_report_only_restored_rows() {
    let (mut engine, _) = scheduler(1, false);
    let short = |content: i64, tail: i64| {
        let mut prompt = vec![5; 14];
        prompt.extend([120000, 3717, 120001, content]);
        prompt.resize(32, tail);
        prompt
    };
    engine.submit(1, short(75, 12), 1).unwrap();
    assert_eq!(tokens(&finish(&mut engine), 1), [13]);
    assert_eq!(engine.submit(2, short(75, 19), 1).unwrap(), 18);
    assert_eq!(tokens(&finish(&mut engine), 2), [20]);
    assert_eq!(engine.submit(3, short(76, 22), 1).unwrap(), 0);
    assert_eq!(tokens(&finish(&mut engine), 3), [23]);
}

#[test]
fn consecutive_requests_rollback_rejected_drafts_and_clip_to_budget() {
    let (mut s, audit) = scheduler(0, true);
    s.submit(3, vec![10], 6).unwrap();
    s.submit(4, vec![30], 1).unwrap();
    let events = finish(&mut s);
    assert_eq!(tokens(&events, 3), [11, 12, 13, 14, 15, 16]);
    assert_eq!(tokens(&events, 4), [31]);
    let audit = audit.lock().unwrap();
    assert_eq!(audit.drafts, [(1, 11), (4, 14)]);
    assert!(
        audit
            .runs
            .iter()
            .any(|(_, at, ids)| *at == 1 && ids == &[11, 12, 13, 3, 4])
    );
    assert!(
        audit
            .runs
            .iter()
            .any(|(_, at, ids)| *at == 4 && ids == &[14, 15])
    );
    assert_eq!(s.capacity(), 16);
}

#[test]
fn cancellation_drops_one_request_while_group_forks_and_pending_anchors_stay_isolated() {
    let (mut s, audit) = scheduler(0, true);
    let shared = vec![10; 32];
    let group = |id: u64, last: i64| GroupMember {
        id,
        prompt_ids: [shared.as_slice(), &[70, last]].concat(),
        max_tokens: 3,
        sampling: Sampling::GREEDY,
        thinking: false,
    };
    s.submit_group(vec![group(1, 50), group(2, 80)], &[32])
        .unwrap();
    s.submit(3, vec![90; 96], 9).unwrap();
    let mut events = vec![];
    s.step(&mut events).unwrap();
    s.cancel(3).unwrap();
    events.extend(finish(&mut s));
    assert!(tokens(&events, 3).is_empty());
    assert_eq!(tokens(&events, 1), [51, 52, 53]);
    assert_eq!(tokens(&events, 2), [81, 82, 83]);
    assert!(!audit.lock().unwrap().pairs.is_empty());
    assert_eq!(s.capacity(), 16);
    s.submit(4, vec![700], 4).unwrap();
    let end = finish(&mut s);
    assert_eq!(
        end,
        [
            BatchEvent::Token {
                id: 4,
                token: EOS as i32
            },
            BatchEvent::Finished { id: 4, stop: true }
        ]
    );
}

#[test]
fn failed_pair_drains_both_tickets_before_reusing_either_bank() {
    let (mut s, audit) = scheduler(0, false);
    let member = |id| GroupMember {
        id,
        prompt_ids: vec![15],
        max_tokens: 4,
        sampling: Sampling::GREEDY,
        thinking: false,
    };
    s.submit_group(vec![member(1), member(2)], &[]).unwrap();
    let mut emitted = vec![];
    while tokens(&emitted, 2).is_empty() {
        s.step(&mut emitted).unwrap();
    }
    assert_eq!(tokens(&emitted, 1), [16]);
    assert_eq!(tokens(&emitted, 2), [16]);
    audit.lock().unwrap().fail_next = true;
    assert_eq!(s.step(&mut emitted).unwrap_err().status, 500);
    assert_eq!(audit.lock().unwrap().pairs, [(0, 1)]);
    s.cancel(1).unwrap();
    s.cancel(2).unwrap();
    s.submit_group(vec![member(3), member(4)], &[]).unwrap();
    let retried = finish(&mut s);
    assert_eq!(tokens(&retried, 3), [16, 17, 18, 19]);
    assert_eq!(tokens(&retried, 4), [16, 17, 18, 19]);
}

#[test]
fn second_commit_copy_failure_retires_the_whole_step_until_a_clean_restart() {
    for failing_bank in [1, 3] {
        let (mut s, audit) = scheduler(0, true);
        let member = |id| GroupMember {
            id,
            prompt_ids: vec![10 * id as i64],
            max_tokens: 4,
            sampling: Sampling::GREEDY,
            thinking: false,
        };
        s.submit_group((1..=4).map(member).collect(), &[]).unwrap();
        let mut events = vec![];
        while tokens(&events, 4).is_empty() {
            s.step(&mut events).unwrap();
        }
        for id in 1..=4 {
            assert_eq!(tokens(&events, id), [10 * id as i32 + 1]);
        }
        events.clear();
        audit.lock().unwrap().fail_second_commit_bank = Some(failing_bank);
        let error = s.step(&mut events).unwrap_err();
        assert_eq!(error.status, 500);
        assert!(
            error
                .message
                .contains("injected second slot commit copy failure")
        );
        assert!(error.message.contains("restart sm80-serve"));
        assert!(events.is_empty());
        assert_eq!(audit.lock().unwrap().completed_after_arm, 1);
        assert_eq!(audit.lock().unwrap().pairs.len(), failing_bank.div_ceil(2));
        assert_eq!(s.capacity(), 0);
        assert!(
            s.step(&mut events)
                .unwrap_err()
                .message
                .contains("worker retired")
        );
        for id in 1..=4 {
            s.cancel(id).unwrap();
        }
        assert!(s.is_idle());
        assert!(s.submit(5, vec![77], 2).is_err());
        drop(s);
        let (mut restarted, _) = scheduler(0, true);
        restarted.submit(5, vec![77], 2).unwrap();
        assert_eq!(tokens(&finish(&mut restarted), 5), [78, 79]);
    }
}

#[test]
fn failed_second_prefill_commit_retires_the_first_unpublished_slot() {
    let (mut s, audit) = scheduler(0, false);
    s.submit(1, vec![51], 2).unwrap();
    s.submit(2, vec![71], 2).unwrap();
    audit.lock().unwrap().copies_until_failure = Some(1);
    let mut events = vec![];
    let error = s.step(&mut events).unwrap_err();
    assert!(
        error
            .message
            .contains("injected second slot commit copy failure")
    );
    assert!(error.message.contains("restart sm80-serve"));
    assert!(events.is_empty());
    assert_eq!(audit.lock().unwrap().completed_after_arm, 1);
    assert_eq!(s.capacity(), 0);
    s.cancel(1).unwrap();
    s.cancel(2).unwrap();
    assert!(s.is_idle());
}

#[test]
fn invalid_prompts_and_failed_target_steps_do_not_poison_the_next_slot_owner() {
    let (mut s, audit) = scheduler(0, false);
    assert_eq!(s.submit(9, vec![120120], 2).unwrap_err().status, 400);
    assert_eq!(s.capacity(), 16);
    s.submit(8, vec![41], 2).unwrap();
    audit.lock().unwrap().fail_next = true;
    assert_eq!(s.step(&mut vec![]).unwrap_err().status, 500);
    s.cancel(8).unwrap();
    s.submit(9, vec![22], 1).unwrap();
    assert_eq!(tokens(&finish(&mut s), 9), [23]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnect_during_a_verify_pair_releases_only_that_request_after_drain() {
    use crate::serve::{DpRouter, MockTokenizer, ReplyFormat, http::Event, spawn_worker_batched};
    use std::sync::atomic::AtomicBool;
    use tokio::sync::mpsc;

    let disconnected = Arc::new(AtomicBool::new(false));
    let device_cancel = disconnected.clone();
    let worker = spawn_worker_batched(move || {
        let (engine, audit) = scheduler(0, true);
        audit.lock().unwrap().cancel_during_pair = Some(device_cancel);
        let encoder = MockTokenizer {
            encoded: Some(vec![64]),
            ..Default::default()
        };
        Ok((
            Box::new(engine),
            Box::new(encoder),
            Box::new(MockTokenizer::default()),
        ))
    })
    .unwrap();
    let router = DpRouter::single(&worker, 16, 0);
    let serve = opts(&["--profile", "B"]).unwrap().serve;
    let submit = |group: Option<usize>, cap, cancel| {
        let mut body = json!({"messages":[{"role":"user","content":"test"}],"max_tokens":cap,"return_token_ids":true});
        if let Some(index) = group {
            body["start_group"] = json!({"id":"disconnect","count":2,"index":index});
        }
        let request = parse_chat_request_with_format(
            body.to_string().as_bytes(),
            &serve.model,
            serve.default_max_tokens,
            serve.max_context,
            serve.sampling_policy(),
            false,
            ReplyFormat::Hy4,
        )
        .unwrap();
        let (tx, rx) = mpsc::unbounded_channel();
        router
            .dispatch(request, tx, cancel, false, ReplyFormat::Hy4)
            .unwrap();
        rx
    };
    async fn terminal(mut rx: mpsc::UnboundedReceiver<Event>) -> Option<Vec<i32>> {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while let Some(event) = rx.recv().await {
                match event {
                    Event::Finished { token_ids, .. } => return Some(token_ids),
                    Event::Aborted => return None,
                    Event::Failed(e) => panic!("{e}"),
                    _ => {}
                }
            }
            panic!("missing terminal event")
        })
        .await
        .unwrap()
    }
    let first = submit(Some(0), 11, disconnected);
    let other = submit(Some(1), 11, Arc::new(AtomicBool::new(false)));
    let (first, other) = tokio::join!(terminal(first), terminal(other));
    assert_eq!(first, None);
    assert_eq!(other.unwrap(), (65..=75).collect::<Vec<_>>());
    assert_eq!(
        terminal(submit(None, 2, Arc::new(AtomicBool::new(false))))
            .await
            .unwrap(),
        [65, 66]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_token_ids_and_paired_round_trace_join_for_stream_and_completion() {
    use crate::serve::{MockTokenizer, spawn_worker_batched};
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::Request;
    use hyper_util::{
        client::legacy::{Client, connect::HttpConnector},
        rt::TokioExecutor,
    };

    let instance = "test-instance";
    let (path, trace) = trace_file(instance, true);
    let worker = spawn_worker_batched(move || {
        let (engine, _) = scheduler_with_trace(0, true, Some(trace));
        let encoder = MockTokenizer {
            encoded: Some(vec![64]),
            ..Default::default()
        };
        Ok((
            Box::new(engine),
            Box::new(encoder),
            Box::new(MockTokenizer::default()),
        ))
    })
    .unwrap();
    let mut options = opts(&["--profile", "B", "--instance-id", instance]).unwrap();
    options.serve.thinking = false;
    let server = Server::start("127.0.0.1:0".parse().unwrap(), options.serve, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let chat = async |lane: usize, stream: bool, sampled: bool| {
        let budget = if sampled { 9 } else { 3 };
        let mut body = json!({
            "messages":[{"role":"user","content":"test"}], "stream":stream, "return_token_ids":true,
            "stream_options":{"include_usage":true}, "seed":401+lane, "max_tokens":budget,
            "start_group":{"id":"paired", "index":lane, "count":2}
        });
        if sampled {
            body["temperature"] = 0.8.into();
            body["top_k"] = 2.into();
            body["presence_penalty"] = 0.5.into();
            body["seed"] = 1047.into();
        }
        let wire = Request::post(format!("http://{}/v1/chat/completions", server.address))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body.to_string())))
            .unwrap();
        let response = client.request(wire).await.unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        if !stream {
            let completion: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(completion["usage"]["completion_tokens"], budget);
            if !sampled {
                assert_eq!(completion["choices"][0]["message"]["content"], "ABC");
            }
            return completion;
        }
        let events: Vec<Value> = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .take_while(|s| *s != "[DONE]")
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], budget);
        events
            .into_iter()
            .find(|e| e["choices"][0]["finish_reason"] == "length")
            .unwrap()
    };
    let (stream, completion) = tokio::join!(chat(0, true, false), chat(1, false, false));
    let (sampled_stream, sampled_completion) =
        tokio::join!(chat(0, true, true), chat(1, false, true));
    let contents = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let records: Vec<Value> = contents
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(records.len(), 4);
    assert_eq!(
        sampled_stream["choices"][0]["token_ids"],
        sampled_completion["choices"][0]["token_ids"]
    );
    for reply in [sampled_stream, sampled_completion] {
        let record = records
            .iter()
            .find(|r| r["response_id"] == reply["id"])
            .unwrap();
        assert_eq!(record["seed"], 1047);
        assert_eq!(record["output_ids"], reply["choices"][0]["token_ids"]);
        let rounds = record["rounds"].as_array().unwrap();
        assert!(rounds.len() > 1);
        assert_eq!(record["prefill_proposal_count"], 5);
        assert!(
            rounds[..rounds.len() - 1]
                .iter()
                .all(|r| r["next_proposal_count"] == 5)
        );
        assert_eq!(rounds.last().unwrap()["next_proposal_count"], 0);
        assert!(
            rounds
                .iter()
                .any(|r| r["emitted_ids"].as_array().unwrap().len()
                    > r["accepted"].as_u64().unwrap() as usize)
        );
    }
    let mut group = Value::Null;
    for (response, seed) in [(&stream, 401u64), (&completion, 402)] {
        let record = records
            .iter()
            .find(|r| r["response_id"] == response["id"])
            .unwrap();
        assert_eq!(response["choices"][0]["token_ids"], json!([65, 66, 67]));
        assert_eq!(record["output_ids"], response["choices"][0]["token_ids"]);
        assert_eq!(record["seed"], seed);
        assert_eq!(record["prefill_output_ids"], json!([65]));
        assert_eq!(record["rounds"].as_array().unwrap().len(), 1);
        let round = &record["rounds"][0];
        assert_eq!(round["verify_rows"], 2);
        assert_eq!(record["prefill_proposal_count"], 5);
        assert_eq!(round["next_proposal_count"], 0);
        assert_eq!(round["proposed_ids"], json!([66, 67, 3, 4, 5]));
        // The final matched proposal remains pending. Both verifications are reported.
        assert_eq!(round["accepted"], 2);
        assert_eq!(round["emitted_ids"], json!([66, 67]));
        assert!(round["elapsed_ms"].is_null());
        assert!(round.get("expert_ids_by_layer").is_none());
        assert_eq!(round["group_timing"]["expert_batch"], "separate");
        assert_eq!(
            round["group_timing"]["response_ids"],
            json!([stream["id"], completion["id"]])
        );
        assert!(round["group_timing"]["elapsed_ms"].as_f64().unwrap() > 0.);
        if group.is_null() {
            group = round["group_timing"].clone();
        }
        assert_eq!(round["group_timing"], group);
    }
}
