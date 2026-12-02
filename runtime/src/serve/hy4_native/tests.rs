use super::*;
use crate::hy4_cache::{HIDDEN_BYTES, Span};
use crate::serve::engine::{BatchEvent, BatchedEngine, GroupMember};
use crate::serve::openai::{HY4_MODEL_CARD, SamplingPolicy};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
#[path = "capacity_tests.rs"]
mod capacity_tests;
#[path = "nvtx_tests.rs"]
mod nvtx_tests;
#[path = "serial_oracle_tests.rs"]
mod serial_oracle_tests;
#[path = "serial_tests.rs"]
mod serial_tests;

fn opts(args: &[&str]) -> Result<Options, String> {
    Options::parse(args.iter().map(|s| s.to_string()).collect())
}

#[test]
fn large_prefill_round_trace_reports_full_tickets_and_the_terminal_tail() {
    let prompt: Vec<i64> = (0..14_000).map(|row| i64::from(12 + row % 97)).collect();
    for (profile, width) in [("A", 512), ("B", 1024), ("1M", 2048), ("1M", 3072)] {
        let (path, trace) = trace_file(&format!("prefill-{profile}-{width}"), false);
        let (mut scheduler, audit) = scheduler_with_chunk(
            profile, 0, config::VerificationPolicy::PlainQ1, Some(trace), (), width,
        );
        scheduler.submit(1, prompt.clone(), 1).unwrap();
        while !scheduler.is_idle() {
            scheduler.step(&mut Vec::new()).unwrap();
        }
        let record: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        let forwards = record["prefill_forwards"].as_array().unwrap();
        assert_eq!(
            record["prefill_timing_scope"],
            "wall from ticket preparation through successful commit"
        );
        let expected: Vec<_> = prompt.chunks(width).collect();
        assert_eq!(forwards.len(), expected.len());
        assert_eq!(
            record["prefill_step_rows"],
            json!(expected.iter().map(|chunk| chunk.len()).collect::<Vec<_>>())
        );
        let audit = audit.lock().unwrap();
        assert_eq!(audit.runs.len(), expected.len());
        for (i, chunk) in expected.into_iter().enumerate() {
            let (slot, past, ids) = &audit.runs[i];
            assert_eq!((*slot, *past), (0, i * width));
            assert!(ids.iter().map(|&id| i64::from(id)).eq(chunk.iter().copied()));
            assert_eq!(forwards[i]["past"], *past);
            assert_eq!(forwards[i]["rows"], chunk.len());
            assert!(forwards[i]["elapsed_ns"].as_u64().unwrap() > 0);
        }
    }
}

#[test]
fn q1_expansion_is_opt_in_and_requires_strict_math() {
    assert!(opts(&["--hy4-strict-q1"]).unwrap().q1_expand.is_none());
    assert_eq!(
        opts(&["--hy4-q1-expand-kv", "missing"]).err().unwrap(),
        "--hy4-q1-expand-kv requires --hy4-strict-q1",
    );
    assert!(
        opts(&["--hy4-strict-q1", "--hy4-q1-expand-kv", "missing"])
            .err()
            .unwrap()
            .contains("manifest.json")
    );
    assert!(
        opts(&["--hy4-q1-expand-kv", "one", "--hy4-q1-expand-kv", "two"])
            .err()
            .unwrap()
            .contains("at most once")
    );
}

#[test]
fn reuse_kv_prefill_selects_ordered_resident_dispatch_and_preserves_strict_q1() {
    let sha = "12".repeat(32);
    for flags in [
        &["--hy4-reuse-kv-prefill"][..],
        &["--hy4-ordered-prefill", "--hy4-reuse-kv-prefill"],
        &["--hy4-reuse-kv-prefill", "--hy4-ordered-prefill", "--hy4-strict-q1"],
    ] {
        let mut args = vec![
            "--packs", "packs", "--rank0-package", "r0", "--rank0-manifest-sha256", &sha,
            "--rank1-package", "r1", "--rank1-manifest-sha256", &sha,
        ];
        args.extend_from_slice(flags);
        let opts = opts(&args).unwrap();
        assert_eq!(opts.ordered_prefill, config::OrderedPrefill::ReuseKv);
        assert_eq!(opts.arithmetic(), "ordered-fidelity");
        let resident = opts.resident.unwrap();
        assert!(resident.reuse_kv_prefill && resident.experimental_ordered_prefill && resident.fidelity);
        assert!(!resident.experimental_prefill);
        assert_eq!(resident.strict_q1, flags.contains(&"--hy4-strict-q1"));
    }
    assert!(opts(&["--hy4-tiled-prefill", "--hy4-reuse-kv-prefill"]).is_err());
}

#[test]
fn reuse_trials_are_opt_in_and_require_the_normal_reuse_prefill_chunk() {
    assert!(opts(&["--hy4-reuse-kv-prefill"]).unwrap().cyclic32.is_none());
    assert!(opts(&["--hy4-reuse-kv-prefill"]).unwrap().packed_consumer.is_none());
    assert!(opts(&["--hy4-reuse-consume-packed-qualification-sha256", "bad"])
        .err().unwrap().contains("requires --hy4-reuse-consume-packed"));
    for flag in ["--hy4-reuse-project-cyclic32", "--hy4-reuse-consume-packed"] {
        for args in [
            vec![flag, "missing"],
            vec!["--hy4-reuse-kv-prefill", "--prefill-chunk", "48", flag, "missing"],
        ] {
            assert!(opts(&args).err().unwrap().contains("64-row prefill chunk"));
        }
        let err = opts(&["--hy4-reuse-kv-prefill", flag, "missing"]).err().unwrap();
        assert!(err.contains("missing/manifest.json"), "{err}");
    }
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
        assert!(!o.nvtx);
        assert!(!o.tiled_prefill);
        assert_eq!(o.ordered_prefill, config::OrderedPrefill::Off);
        assert!(!o.strict_q1);
        assert_eq!(o.arithmetic(), "native");
        assert!(o.serve.thinking);
        assert_eq!(
            o.serve.sampling_policy(),
            SamplingPolicy::flags(Sampling {
                temperature: 0.,
                ..HY4_MODEL_CARD
            })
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
    for flags in [
        &["--hy4-ordered-prefill"][..],
        &["--hy4-fidelity", "--hy4-ordered-prefill"],
    ] {
        let o = opts(flags).unwrap();
        assert_eq!(o.ordered_prefill, config::OrderedPrefill::Faithful);
        assert!(!o.tiled_prefill && !o.execute);
        assert_eq!(o.arithmetic(), "ordered-fidelity");
    }
    assert!(opts(&["--hy4-nvtx"]).unwrap().nvtx);
    assert_eq!(
        opts(&["--hy4-fidelity"]).unwrap().arithmetic(),
        "ordered-fidelity"
    );
    let strict = opts(&["--hy4-strict-q1", "--hy4-ordered-prefill"]).unwrap();
    assert_eq!(strict.ordered_prefill, config::OrderedPrefill::Faithful);
    assert!(strict.strict_q1 && !strict.tiled_prefill);
    assert_eq!(
        opts(&["--hy4-strict-q1"]).unwrap().arithmetic(),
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
        &["--pp-split", "20"],
        &["--pp-split", "24"],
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
        &["--hy4-ordered-prefill", "--hy4-tiled-prefill"],
        &["--hy4-strict-q1", "--hy4-tiled-prefill"],
        &["--dfly2-arithmetic", "tensor-core"],
        &["--dfly2-arithmetic", "fp32"],
    ] {
        assert!(opts(flags).is_err(), "{flags:?}");
    }
}

#[test]
fn cli_resolves_full_vocabulary_and_hy4_card_for_all_profiles() {
    for profile in ["A", "1M", "B"] {
        for thinking in ["high", "no_think"] {
            let config = opts(&[
                "--profile",
                profile,
                "--thinking",
                thinking,
                "--model-card-sampling",
            ])
            .unwrap()
            .serve;
            assert_eq!(
                config.sampling_policy(),
                SamplingPolicy::flags(HY4_MODEL_CARD)
            );
        }
    }
    for (raw, width) in [
        ("-1", 120832),
        ("0", 120832),
        ("1", 1),
        ("64", 64),
        ("65", 65),
        ("120832", 120832),
    ] {
        let config = opts(&["--temperature", "0.7", "--top-p", "0.8", "--top-k", raw])
            .unwrap()
            .serve;
        assert_eq!(
            config.sampling,
            Sampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: width,
                ..Sampling::GREEDY
            }
        );
    }
    for invalid in [
        &["--temperature", "nan"][..],
        &["--temperature", "-1"],
        &["--temperature", "1e-80"],
        &["--temperature", "1e-999"],
        &["--temperature", "100.01"],
        &["--top-p", "1e-60"],
        &["--top-p", "1.1"],
        &["--top-k", "-2"],
        &["--top-k", "120833"],
        &["--model-card-sampling", "--top-k", "64"],
        &["--temperature", "0", "--model-card-sampling"],
    ] {
        assert!(opts(invalid).is_err(), "{invalid:?}");
    }
    assert_eq!(
        opts(&["--temperature", "-0.0e-999"])
            .unwrap()
            .serve
            .sampling
            .temperature,
        0.
    );
}

#[derive(Clone, Copy, Default)]
enum TestHead {
    #[default]
    Consecutive,
    Wide,
    RewardSeen,
    FutureSensitive,
}

#[derive(Default)]
struct Audit {
    runs: Vec<(usize, usize, Vec<u32>)>,
    first_prefill_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    restored: Vec<usize>,
    drafts: Vec<(usize, i32)>,
    pairs: Vec<(usize, usize)>,
    independent: Vec<(usize, usize)>,
    fail_next: bool,
    fail_second_commit_bank: Option<usize>,
    fail_on_pair_number: Option<usize>,
    copies_until_failure: Option<usize>,
    completed_after_arm: usize,
    cancel_during_pair: Option<Arc<std::sync::atomic::AtomicBool>>,
    head: TestHead,
    draft_matches: Option<[usize; 2]>,
    draft_filler: i32,
    replay: Option<Arc<serial_oracle_tests::Replay>>,
}

// The test target stores one word in each simulated hidden row. Committed positions, prefix
// copies, verification, sampling and scheduling all use the production paths.
struct TestTarget {
    audit: Arc<Mutex<Audit>>,
    words: HashMap<(usize, u64), i32>,
    draft: bool,
    tracing: bool,
    routes: Vec<(Ticket, Vec<Vec<u16>>)>,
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

fn logits(head: TestHead, token: i32) -> Vec<f32> {
    let vocab = crate::executor::hy4::VOCAB;
    let mut scores = vec![f32::NEG_INFINITY; vocab];
    match head {
        TestHead::Consecutive => {
            scores.fill(-100.);
            scores[token as usize] = 2.;
            scores[(token + 1) as usize] = 1.9;
        }
        TestHead::Wide => {
            scores[..64].fill(0.);
            scores[vocab - 64..].fill(0.);
        }
        TestHead::RewardSeen if token == 42 => scores[5000] = 0.,
        TestHead::RewardSeen => {
            scores[..64].fill(1.);
            scores[5000] = 0.;
        }
        TestHead::FutureSensitive => {
            scores[token as usize] = 0.;
            if token != 42 {
                scores[(token + 1) as usize] = -0.15;
            }
        }
    }
    scores
}

impl Target for TestTarget {
    fn copy_scoped<G>(
        &mut self,
        ops: &[CopyOp],
        mut enter: impl FnMut(usize) -> G,
    ) -> Result<(), String> {
        for run in ops.chunk_by(|a, b| a.src.rank == b.src.rank) {
            let rank = run[0].src.rank;
            let _range = enter(rank);
            nvtx_tests::submission("cache", rank, None);
            self.copy(run)?;
        }
        Ok(())
    }
    fn forward_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<([Vec<f32>; 2], [[usize; 2]; 2]), String> {
        self.pair(a, b, [head; 2], independent_q1, enter)
            .map(|logits| (logits, [[0; 2]; 2]))
    }
    fn forward_prefill_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<PairedForward, String> {
        Ok(PairedForward {
            logits: self.pair(a, b, heads, false, enter)?,
            ordered_expert_dispatches: [[0; 2]; 2],
            pack32_expert_dispatches: [[0; 2]; 2],
            score_dispatches: Default::default(),
            reuse_dispatches: Default::default(),
            handoffs: [None; 2],
        })
    }
    fn forward<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        mut enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String> {
        {
            let _range = enter(plan.ticket(), 0);
            nvtx_tests::submission("layers", 0, Some(plan.slot_index()));
        }
        let _range = enter(plan.ticket(), 1);
        nvtx_tests::submission("layers", 1, Some(plan.slot_index()));
        self.rows(plan, head, independent_q1)
    }
    fn restored_head(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String> {
        nvtx_tests::submission("restored_head", 1, Some(past.slot_index()));
        let mut audit = self.audit.lock().unwrap();
        audit.restored.push(past.len());
        let span = past.hidden().ok_or("missing committed hidden")?;
        self.words
            .get(&(span.rank, span.offset))
            .copied()
            .map(|token| logits(audit.head, token))
            .ok_or("missing copied hidden".into())
    }
    fn set_routing_trace(&mut self, enabled: bool) {
        self.tracing = enabled;
        self.routes.clear();
    }
    fn take_routing_trace(&mut self, ticket: Ticket) -> Option<Vec<Vec<u16>>> {
        let index = self.routes.iter().position(|(t, _)| *t == ticket)?;
        Some(self.routes.swap_remove(index).1)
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
        nvtx_tests::submission("proposal", 1, Some(past.slot_index()));
        let mut audit = self.audit.lock().unwrap();
        audit.drafts.push((past.len(), anchor));
        if let Some(reference) = &audit.replay {
            return reference.block(past.len(), anchor, sampling);
        }
        let tokens = if let Some(counts) = audit.draft_matches {
            let mut previous = anchor;
            std::array::from_fn(|i| {
                previous = if i >= counts[past.slot_index() % 2] {
                    audit.draft_filler
                } else if previous == 700 {
                    EOS as i32
                } else {
                    previous + 1
                };
                previous
            })
        } else {
            [anchor + 1, anchor + 2, 3, 4, 5]
        };
        Ok(DraftBlock::test_point_mass(
            past.len(),
            anchor,
            tokens,
            sampling,
        ))
    }
}

impl TestTarget {
    fn pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        independent_q1: bool,
        mut enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<[Vec<f32>; 2], String> {
        assert_ne!(a.slot_index(), b.slot_index());
        let mut audit = self.audit.lock().unwrap();
        audit.pairs.push((a.slot_index(), b.slot_index()));
        if audit.fail_second_commit_bank == Some(b.slot_index())
            && audit
                .fail_on_pair_number
                .is_none_or(|n| n == audit.pairs.len())
        {
            audit.fail_second_commit_bank = None;
            audit.copies_until_failure = Some(1);
        }
        if let Some(cancel) = audit.cancel_during_pair.take() {
            cancel.store(true, std::sync::atomic::Ordering::Release);
        }
        drop(audit);
        for (plan, rank) in [(a, 0), (a, 1), (b, 0)] {
            let _range = enter(plan.ticket(), rank);
            nvtx_tests::submission("layers", rank, Some(plan.slot_index()));
        }
        let left = if heads[0] == HeadRows::None {
            self.rows(a, heads[0], independent_q1)?
        } else {
            let _range = enter(a.ticket(), 1);
            nvtx_tests::submission("head", 1, Some(a.slot_index()));
            self.rows(a, heads[0], independent_q1)?
        };
        let _range = enter(b.ticket(), 1);
        nvtx_tests::submission("layers", 1, Some(b.slot_index()));
        Ok([left, self.rows(b, heads[1], independent_q1)?])
    }
    fn rows(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
    ) -> Result<Vec<f32>, String> {
        let ids: Vec<_> = plan.rows().iter().map(|r| r.token).collect();
        let gate = self.audit.lock().unwrap().first_prefill_gate.take();
        if let Some((started, release)) = gate {
            let _ = started.send(());
            release.recv().map_err(|e| e.to_string())?;
        }
        let mut audit = self.audit.lock().unwrap();
        if independent_q1 {
            assert_eq!(head, HeadRows::All);
            audit.independent.push((plan.slot_index(), ids.len()));
        }
        audit
            .runs
            .push((plan.slot_index(), plan.past().len(), ids.clone()));
        if std::mem::take(&mut audit.fail_next) {
            return Err("test launch failed after drain".into());
        }
        let Span { rank, offset, .. } = plan.write_hidden();
        if let Some(reference) = &audit.replay {
            let past = plan.past();
            let committed = past
                .hidden()
                .map(|span| self.words[&(span.rank, span.offset)]);
            assert_eq!(committed, (past.len() > 0).then_some(past.len() as i32));
            let row = reference.row(past.len(), &ids)?;
            self.words.insert((rank, offset), (past.len() + 1) as i32);
            return Ok(if head == HeadRows::None {
                vec![]
            } else {
                row.to_vec()
            });
        }
        if self.tracing {
            let layers = (1..42)
                .map(|layer| {
                    let mut experts: Vec<_> = ids
                        .iter()
                        .flat_map(|&id| (0..16).map(move |i| ((id + layer + i) % 512) as u16))
                        .collect();
                    experts.sort_unstable();
                    experts.dedup();
                    experts
                })
                .collect();
            self.routes.push((plan.ticket(), layers));
        }
        let mut out = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let token = if id == 700 { EOS as i32 } else { id as i32 + 1 };
            self.words
                .insert((rank, offset + (i * HIDDEN_BYTES) as u64), token);
            if matches!(head, HeadRows::All) || matches!(head, HeadRows::Last) && i + 1 == ids.len()
            {
                let mut scores = logits(audit.head, token);
                if !independent_q1
                    && matches!(audit.head, TestHead::FutureSensitive)
                    && i + 1 < ids.len()
                {
                    // Two possible future fillers change p while retaining the same greedy token.
                    scores[(token + 1) as usize] = match ids.last() {
                        Some(71) => -3.,
                        Some(89) => -0.002,
                        _ => -0.15,
                    };
                }
                out.extend(scores);
            }
        }
        Ok(out)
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
    profiled_scheduler(name, prefixes, dfly, trace, ())
}

fn profiled_scheduler<P: nvtx::Profiling>(
    name: &str,
    prefixes: usize,
    dfly: bool,
    trace: Option<trace::Trace>,
    profiling: P,
) -> (BatchedScheduler<Backend<TestTarget, P>>, Arc<Mutex<Audit>>) {
    scheduler_with_policy(
        name,
        prefixes,
        if dfly {
            config::VerificationPolicy::Batch
        } else {
            config::VerificationPolicy::PlainQ1
        },
        trace,
        profiling,
    )
}

fn scheduler_with_policy<P: nvtx::Profiling>(
    name: &str,
    prefixes: usize,
    verification: config::VerificationPolicy,
    trace: Option<trace::Trace>,
    profiling: P,
) -> (BatchedScheduler<Backend<TestTarget, P>>, Arc<Mutex<Audit>>) {
    scheduler_with_chunk(name, prefixes, verification, trace, profiling, 32)
}

fn scheduler_with_chunk<P: nvtx::Profiling>(
    name: &str,
    prefixes: usize,
    verification: config::VerificationPolicy,
    trace: Option<trace::Trace>,
    profiling: P,
    chunk: usize,
) -> (BatchedScheduler<Backend<TestTarget, P>>, Arc<Mutex<Audit>>) {
    scheduler_with_prefill_dispatch(name, prefixes, verification, trace, profiling, chunk, false)
}

fn scheduler_with_prefill_dispatch<P: nvtx::Profiling>(
    name: &str,
    prefixes: usize,
    verification: config::VerificationPolicy,
    trace: Option<trace::Trace>,
    profiling: P,
    chunk: usize,
    overlap: bool,
) -> (BatchedScheduler<Backend<TestTarget, P>>, Arc<Mutex<Audit>>) {
    let dfly = verification != config::VerificationPolicy::PlainQ1;
    let profile = opts(&["--profile", name]).unwrap().profile;
    let layout = CacheLayout::new(profile.context, profile.slots, prefixes, chunk).unwrap();
    let bytes = layout.device_bytes();
    let audit = Arc::new(Mutex::new(Audit::default()));
    let target = TestTarget {
        audit: audit.clone(),
        words: HashMap::new(),
        draft: dfly,
        tracing: false,
        routes: vec![],
    };
    let backend = Backend::new(
        target,
        CacheStore::new(layout, bytes).unwrap(),
        prefixes,
        true,
        verification,
        trace,
        profiling,
    ).with_overlap_prefill(overlap);
    (
        BatchedScheduler::new(backend, profile.batch, chunk, profile.context, vec![EOS])
            .with_resident_slots(profile.slots),
        audit,
    )
}

#[test]
fn prefill_overlap_is_opt_in_and_independent_of_decode_pipeline() {
    assert!(!opts(&[]).unwrap().overlap_prefill);
    let on = opts(&["--pp-overlap-prefill", "--no-pp-pipeline"]).unwrap();
    assert!(on.overlap_prefill);
    assert!(!on.pipeline);
    let lone = opts(&["--profile", "1M", "--pp-overlap-prefill"]).unwrap();
    assert!(lone.overlap_prefill);
    assert_eq!(lone.profile.batch, 1);
}

#[test]
fn prefill_overlap_respects_interior_retention_and_preserves_draft_decisions() {
    let run = |overlap| {
        let (path, trace) = trace_file(if overlap { "prefill-cuts-on" } else { "prefill-cuts-off" }, true);
        let (mut scheduler, audit) = scheduler_with_prefill_dispatch(
            "B", 2, config::VerificationPolicy::SerialQ1, Some(trace), (), 32, overlap,
        );
        let requests = [vec![120000, 3717, 120001, 12, 31, 43], vec![77; 8], vec![94; 10]];
        for (i, ids) in requests.into_iter().enumerate() {
            scheduler.submit(i as u64, ids, 5).unwrap();
        }
        while !scheduler.is_idle() {
            scheduler.step(&mut Vec::new()).unwrap();
        }
        let mut rows: Vec<Value> = std::fs::read_to_string(&path).unwrap().lines()
            .map(|line| serde_json::from_str(line).unwrap()).collect();
        std::fs::remove_file(path).unwrap();
        rows.sort_by_key(|row| row["residency"]["slot"].as_u64());
        let draft_counts = audit.lock().unwrap().drafts.clone();
        (rows, draft_counts)
    };
    let (off, off_drafts) = run(false);
    let (on, on_drafts) = run(true);
    assert_eq!(off_drafts, on_drafts);
    assert!(!on_drafts.is_empty());
    assert_eq!(on[0]["prefill_step_rows"], json!([6]));
    for (idx, (a, b)) in off.iter().zip(&on).enumerate() {
        for key in ["prefill_output_ids", "prefill_proposal_count", "output_ids"] {
            assert_eq!(a[key], b[key]);
        }
        let bounds = |row: &Value| -> Vec<_> {
            row["prefill_forwards"].as_array().unwrap().iter()
                .map(|f| (f["past"].as_u64(), f["rows"].as_u64(), f["head"].as_str().unwrap().to_owned()))
                .collect()
        };
        assert_eq!(bounds(a), bounds(b));
        let pair = &b["prefill_forwards"][0]["pair"];
        if idx == 0 {
            assert_eq!(bounds(b), [(Some(0), Some(4), "none".into()), (Some(4), Some(2), "last".into())]);
            assert!(b["prefill_forwards"].as_array().unwrap().iter().all(|f| f.get("pair").is_none()));
        } else {
            assert_eq!(pair["lane"], idx - 1);
        }
        for (ar, br) in a["rounds"].as_array().unwrap().iter().zip(b["rounds"].as_array().unwrap()) {
            for key in ["proposed_ids", "emitted_ids", "accepted", "target_forward_rows", "next_proposal_count"] {
                assert_eq!(ar[key], br[key]);
            }
        }
    }
}

fn trace_file(label: &str, dfly: bool) -> (std::path::PathBuf, trace::Trace) {
    trace_file_with_math(label, dfly, "native")
}

fn trace_file_with_math(
    label: &str,
    dfly: bool,
    arithmetic: &'static str,
) -> (std::path::PathBuf, trace::Trace) {
    let path = trace_path(label);
    let trace = trace::Trace::open(
        &path,
        label.to_owned(),
        false,
        false,
        config::OrderedPrefill::Off,
        false,
        arithmetic,
        dfly.then_some("ordered"),
        None,
        crate::executor::hy4::ResidentSplit::DEFAULT,
    )
    .unwrap();
    (path, trace)
}

fn trace_path(label: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "sm80-hy4-{label}-{}-{nonce}.jsonl",
        std::process::id()
    ))
}

#[test]
fn normal_round_trace_identifies_the_admitted_rope_cache() {
    let digest = "a".repeat(64);
    for value in [None, Some(digest.clone())] {
        let path = trace_path("rope-phase-cache");
        let mut trace = trace::Trace::open(
            &path,
            "roi".into(),
            false,
            false,
            config::OrderedPrefill::Off,
            false,
            "ordered-fidelity",
            None,
            value.clone(),
            crate::executor::hy4::ResidentSplit::DEFAULT,
        )
        .unwrap();
        let mut request = trace.begin(1, 0, &[42], Sampling::GREEDY);
        request.prefilled(220, 0);
        trace.finish(request, 0, config::VerificationPolicy::PlainQ1, false).unwrap();
        let row: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(row["rope_phase_cache"], value.map_or(Value::Null, |sha256| {
            json!({"sha256":sha256,"version":"hy4-text-rope-cache/v1"})
        }));
        std::fs::remove_file(path).unwrap();
    }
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
fn full_width_draws_reach_the_last_vocabulary_block_on_prefill_hit_and_verify() {
    let sampling = Sampling {
        seed: 29,
        ..HY4_MODEL_CARD
    };
    let prompt = vec![41; 64];
    // With 128 equiprobable IDs, the fixed seed picks index 87 on prefill,
    // 91 on a plain target draw, and 102 after rejecting the point-mass draft.
    // Each index above 63 maps into the final 64 vocabulary entries.
    use config::VerificationPolicy::{Batch, PlainQ1, SerialQ1};
    for (mode, expected) in [
        (PlainQ1, [120791, 120795]),
        (Batch, [120791, 120806]),
        (SerialQ1, [120791, 120806]),
    ] {
        let dfly = mode != PlainQ1;
        let (path, trace) = trace_file("wide-head", dfly);
        let (mut engine, audit) = scheduler_with_policy("B", 2, mode, Some(trace), ());
        audit.lock().unwrap().head = TestHead::Wide;
        for (id, restored) in [(1, 0), (2, 64)] {
            assert_eq!(
                engine
                    .submit_sampled(id, prompt.clone(), 2, sampling)
                    .unwrap(),
                restored
            );
            assert_eq!(tokens(&finish(&mut engine), id), expected);
        }
        assert_eq!(audit.lock().unwrap().restored, [64]);
        // A one-token request skips the draft even on a k=5 worker.
        engine
            .submit_sampled(3, prompt.clone(), 1, sampling)
            .unwrap();
        assert_eq!(tokens(&finish(&mut engine), 3), expected[..1]);
        let records = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        for (index, line) in records.lines().enumerate() {
            let record: Value = serde_json::from_str(line).unwrap();
            let policy = &record["sampling"];
            assert_eq!(policy["top_k_resolved"], 120832);
            assert_eq!(policy["target_top_k_effective"], 120832);
            assert_eq!(
                policy["draft_top_k_effective"],
                if dfly && index < 2 {
                    json!(120832)
                } else {
                    Value::Null
                }
            );
            assert_eq!(policy["seed"], 29);
        }
    }
}

#[test]
fn reply_penalties_can_promote_raw_rank_65_in_plain_and_speculative_rounds() {
    use config::VerificationPolicy::{Batch, PlainQ1, SerialQ1};
    let prompt = vec![41; 64];
    for mode in [PlainQ1, Batch, SerialQ1] {
        for temperature in [0., 0.9] {
            let (mut engine, audit) = scheduler_with_policy("B", 2, mode, None, ());
            audit.lock().unwrap().head = TestHead::RewardSeen;
            // The first token is 5000. On the next row, 64 other tokens have
            // logit 1 and token 5000 has logit 0. Its reply count adds 2.
            let sampling = Sampling {
                temperature,
                top_k: 1,
                presence_penalty: -2.,
                seed: 29,
                ..Sampling::GREEDY
            };
            for (id, restored) in [(1, 0), (2, 64)] {
                assert_eq!(
                    engine
                        .submit_sampled(id, prompt.clone(), 3, sampling)
                        .unwrap(),
                    restored
                );
                assert_eq!(tokens(&finish(&mut engine), id), [5000, 5000, 5000]);
            }
            // The same cached prompt with a new request's neutral history.
            let neutral = Sampling {
                presence_penalty: 0.,
                ..sampling
            };
            assert_eq!(
                engine
                    .submit_sampled(3, prompt.clone(), 2, neutral)
                    .unwrap(),
                64
            );
            assert_eq!(tokens(&finish(&mut engine), 3), [5000, 0]);
        }
    }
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
    for overlap in [false, true] {
        let (mut s, audit) = scheduler_with_prefill_dispatch(
            "B", 0, config::VerificationPolicy::PlainQ1, None, (), 32, overlap,
        );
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
        let audit = audit.lock().unwrap();
        assert_eq!(audit.completed_after_arm, 1);
        assert_eq!(audit.pairs.len(), usize::from(overlap));
        assert_eq!(s.capacity(), 0);
        s.cancel(1).unwrap();
        s.cancel(2).unwrap();
        assert!(s.is_idle());
    }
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
    for policy in [
        config::VerificationPolicy::Batch,
        config::VerificationPolicy::SerialQ1,
    ] {
        disconnect_pair(policy).await;
    }
}

async fn disconnect_pair(policy: config::VerificationPolicy) {
    use crate::serve::{DpRouter, MockTokenizer, ReplyFormat, http::Event, spawn_worker_batched};
    use std::sync::atomic::AtomicBool;
    use tokio::sync::mpsc;

    let disconnected = Arc::new(AtomicBool::new(false));
    let device_cancel = disconnected.clone();
    let worker = spawn_worker_batched(move || {
        let (engine, audit) = scheduler_with_policy("B", 0, policy, None, ());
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
    let chat = async |lane: usize, stream: bool, temperature: Option<f64>| {
        let budget = if temperature.is_some() { 9 } else { 3 };
        let mut body = json!({
            "messages":[{"role":"user","content":"test"}], "stream":stream, "return_token_ids":true,
            "stream_options":{"include_usage":true}, "seed":401+lane, "max_tokens":budget,
            "start_group":{"id":"paired", "index":lane, "count":2}
        });
        if let Some(t) = temperature {
            body["temperature"] = t.into();
            body["top_k"] = (-1).into();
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
            if temperature.is_none() {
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
    let (stream, completion) = tokio::join!(chat(0, true, None), chat(1, false, None));
    let mut sampled = Vec::new();
    for temperature in [0.9, 0.6] {
        let (stream, completion) = tokio::join!(
            chat(0, true, Some(temperature)),
            chat(1, false, Some(temperature))
        );
        assert_eq!(
            stream["choices"][0]["token_ids"],
            completion["choices"][0]["token_ids"]
        );
        sampled.extend([(stream, temperature), (completion, temperature)]);
    }
    let contents = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let records: Vec<Value> = contents
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(records.len(), 6);
    for (reply, temperature) in sampled {
        let record = records
            .iter()
            .find(|r| r["response_id"] == reply["id"])
            .unwrap();
        assert_eq!(record["seed"], 1047);
        let policy = &record["sampling"];
        assert!((policy["temperature"].as_f64().unwrap() - temperature).abs() < 1e-6);
        assert_eq!(policy["seed"], 1047);
        assert_eq!(policy["top_k_resolved"], 120832);
        assert_eq!(policy["target_top_k_effective"], 120832);
        assert_eq!(policy["draft_top_k_effective"], 120832);
        assert_eq!(policy["presence_penalty"], 0.5);
        assert_eq!(policy["draft_uses_reply_penalties"], false);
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
        assert_eq!(record["sampling"]["seed"], seed);
        assert_eq!(record["sampling"]["top_k_resolved"], 120832);
        assert_eq!(record["sampling"]["target_top_k_effective"], 1);
        assert_eq!(record["sampling"]["draft_top_k_effective"], 1);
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
