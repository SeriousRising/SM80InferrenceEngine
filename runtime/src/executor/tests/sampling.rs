//! Sampled requests in the batched generator (docs/sampling.md, Unit NNNN).

use super::*;
use sample::{Sampling, TOP_K_MAX};

/// Queues the `lm_topk` downloads of one step: each row's leading
/// `(id, logit)` candidates; the rest of a row is id 0 at -inf, which the
/// sampler never draws.
fn queue_topk(generator: &generate::BatchedGenerator<'_, '_>, rows: &[&[(i32, f32)]]) {
    queue_topk_from(generator, 0, rows);
}

/// [`queue_topk`] for a download that starts at head row `first`.
fn queue_topk_from(
    generator: &generate::BatchedGenerator<'_, '_>,
    first: usize,
    rows: &[&[(i32, f32)]],
) {
    let topk = generator.rank1_executor().topk.as_ref().unwrap();
    let offset = (first * TOP_K_MAX * 4) as u64;
    let (mut logits, mut ids) = (Vec::new(), Vec::new());
    for row in rows {
        for index in 0..TOP_K_MAX {
            let (id, logit) = row.get(index).copied().unwrap_or((0, f32::NEG_INFINITY));
            logits.extend(logit.to_le_bytes());
            ids.extend(id.to_le_bytes());
        }
    }
    mock::queue_download_contents(topk.logits.address() + offset, logits);
    mock::queue_download_contents(topk.ids.address() + offset, ids);
}

fn head_launches() -> Vec<(String, [u32; 3])> {
    mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect()
}

/// A verify step with one sampled request launches `lm_topk` straight
/// after `lm_argmax` and nothing else new; an all-greedy step of the same
/// shape launches exactly what it did before any request sampled. The
/// sampled request's rows come from the candidates (not the argmax ids),
/// its neighbour's from the argmax ids, and later rows see the committed
/// reply and their own position.
#[test]
fn sampled_verify_step_adds_lm_topk_and_draws_from_its_candidates() {
    for cuda_graph in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, cuda_graph, true);
        let a = generator.admit().unwrap();
        let b = generator.admit().unwrap();
        for request in [a, b] {
            generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
        }
        // The test package's vocabulary is 0..=7 for every token a step is fed.
        let drafts = [1, 2, 3, 4];
        let other = [5, 6, 7, 0];
        let argmax = [1, 2, 3, 4, 6, 5, 6, 7, 0, 6];

        // Greedy first: the launch list of this shape before anything sampled.
        queue_verify_argmax(&generator, &argmax);
        mock::clear_launches();
        let outcomes = generator
            .verify_step(&[(a, 7, &drafts), (b, 7, &other)])
            .unwrap();
        assert!(outcomes.iter().all(|outcome| outcome.accepted.count == 4));
        let greedy = head_launches();
        assert!(greedy.iter().all(|(name, _)| name != "lm_topk_kernel"));
        assert!(generator.rank1_executor().topk.is_none(), "no buffers yet");
        assert_eq!(generator.committed_positions(a).unwrap(), (7, 7));

        // Request a samples from here on. A huge presence penalty makes a
        // token already in its reply impossible, which shows the counts.
        let sampling = Sampling {
            temperature: 1.0,
            presence_penalty: 100.0,
            seed: 11,
            ..Sampling::GREEDY
        };
        generator.set_sampling(a, sampling, 3).unwrap();
        // The argmax ids say a accepts everything; its candidates say rows
        // 0 and 1 match the drafts and row 2 draws 5, so a emits [1, 2, 5].
        queue_verify_argmax(&generator, &argmax);
        let only = |id: i32| vec![(id, 0.0_f32)];
        let (r0, r1, r2) = (only(1), only(2), only(5));
        queue_topk(
            &generator,
            &[&r0, &r1, &r2, &[], &[], &[], &[], &[], &[], &[]],
        );
        mock::clear_launches();
        let outcomes = generator
            .verify_step(&[(a, 6, &drafts), (b, 6, &other)])
            .unwrap();
        assert_eq!(
            outcomes[0].accepted.emitted,
            [1, 2, 5],
            "graph={cuda_graph}"
        );
        assert_eq!(
            outcomes[1].accepted.emitted,
            [5, 6, 7, 0, 6],
            "greedy neighbour"
        );
        assert_eq!(generator.committed_positions(a).unwrap(), (10, 10));
        let sampled = head_launches();
        let topk_at: Vec<usize> = sampled
            .iter()
            .enumerate()
            .filter(|(_, (name, _))| name == "lm_topk_kernel")
            .map(|(index, _)| index)
            .collect();
        // Eager once. With graphs the greedy bucket of this shape is already
        // captured, so a second enqueue shows the sampled step has its own.
        assert_eq!(topk_at.len(), if cuda_graph { 2 } else { 1 });
        for &at in &topk_at {
            assert_eq!(sampled[at].1, [10, 1, 1], "one program per head row");
            assert_eq!(sampled[at - 1].0, "lm_argmax_kernel");
        }
        let without: Vec<_> = sampled
            .iter()
            .filter(|(name, _)| name != "lm_topk_kernel")
            .cloned()
            .collect();
        if !cuda_graph {
            assert_eq!(without, greedy, "lm_topk is the only added launch");
        }
        let rank1 = generator.rank1_executor();
        let topk = rank1.topk.as_ref().unwrap();
        let launch = mock::launches()
            .into_iter()
            .find(|launch| launch.name == "lm_topk_kernel")
            .unwrap();
        assert_eq!(
            launch.arguments,
            [
                rank1.scratch.head_logits.address(),
                topk.logits.address(),
                topk.ids.address(),
                VOCAB_SIZE as u64
            ]
        );

        // Next round: the sampled round committed a's inputs 6, 1, 2. Row 0
        // offers 6 at a higher logit than 0: the penalty on the committed 6
        // leaves 0. Row 1 offers thirty unseen tokens at equal logits: the
        // draw is the sampler's for that row's position (row 0's input sits
        // at 11, so row 1 yields the token at 13).
        queue_verify_argmax(&generator, &argmax);
        let r0 = vec![(6, 1.0_f32), (0, 0.0)];
        let r1: Vec<(i32, f32)> = (100..130).map(|id| (id, 0.0)).collect();
        queue_topk(
            &generator,
            &[&r0, &r1, &[], &[], &[], &[], &[], &[], &[], &[]],
        );
        let next = [0, 4, 4, 4];
        let outcomes = generator
            .verify_step(&[(a, 5, &next), (b, 6, &other)])
            .unwrap();
        let (logits, ids): (Vec<f32>, Vec<i32>) = (
            r1.iter().map(|candidate| candidate.1).collect(),
            r1.iter().map(|candidate| candidate.0).collect(),
        );
        let expected = sample::sample(&logits, &ids, 0, &sampling, 13, |_| 0);
        assert_eq!(
            outcomes[0].accepted.emitted,
            [0, expected],
            "graph={cuda_graph}"
        );
        assert_ne!(
            expected,
            sample::sample(&logits, &ids, 0, &sampling, 12, |_| 0),
            "the test's seed separates the two positions"
        );

        // A greedy request beside none: back to the first launch list, and
        // the argmax ids again decide.
        generator.set_sampling(a, Sampling::GREEDY, 3).unwrap();
        queue_verify_argmax(&generator, &argmax);
        mock::clear_launches();
        let outcomes = generator
            .verify_step(&[(a, 3, &drafts), (b, 6, &other)])
            .unwrap();
        assert!(outcomes.iter().all(|outcome| outcome.accepted.count == 4));
        let launches = head_launches();
        assert!(launches.iter().all(|(name, _)| name != "lm_topk_kernel"));
        // With graphs the greedy bucket replays, which records no launches.
        if !cuda_graph {
            assert_eq!(launches, greedy);
        }
        generator.release(a).unwrap();
        generator.release(b).unwrap();
    }
}

/// The first token after prefill and a plain decode step sample too, a
/// released slot forgets its sampler, and a fork starts greedy.
#[test]
fn prefill_and_decode_tokens_sample_and_release_forgets_the_sampler() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, false, false);
    let a = generator.admit().unwrap();
    let sampling = Sampling {
        temperature: 0.7,
        seed: 5,
        ..Sampling::GREEDY
    };
    generator.set_sampling(a, sampling, 3).unwrap();
    // A lone prefill step downloads and draws its last row only.
    queue_topk_from(&generator, 2, &[&[(4, 0.0)]]);
    mock::clear_launches();
    assert_eq!(generator.prefill_chunk(a, &[1, 2, 3]).unwrap(), 4);
    assert!(
        mock::launches()
            .iter()
            .any(|launch| launch.name == "lm_topk_kernel" && launch.grid == [3, 1, 1])
    );
    // A fork of a sampled slot is greedy until it gets its own options.
    let fork = generator.fork(a).unwrap();
    queue_topk(&generator, &[&[(5, 0.0)], &[(6, 0.0)]]);
    assert_eq!(
        generator.decode_step(&[(a, 4), (fork, 4)]).unwrap(),
        [5, 0],
        "the fork takes the (zero) argmax id"
    );
    generator.release(a).unwrap();
    generator.release(fork).unwrap();
    // The slot's next request is greedy: no lm_topk, argmax ids.
    let reused = generator.admit().unwrap();
    mock::clear_launches();
    assert_eq!(generator.prefill_chunk(reused, &[1, 2, 3]).unwrap(), 0);
    assert!(
        mock::launches()
            .iter()
            .all(|launch| launch.name != "lm_topk_kernel")
    );
    generator.release(reused).unwrap();
}

/// A sampled request that is second in the batch reads its own candidate
/// rows, a draft the round rejected is not counted as part of the reply,
/// and the prompt tokens of a short last prefill chunk (which runs as a
/// decode step) are not counted either.
#[test]
fn sampled_rows_follow_the_request_and_count_only_its_committed_reply() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, false, true);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    let sampling = Sampling {
        temperature: 1.0,
        presence_penalty: 100.0,
        seed: 11,
        ..Sampling::GREEDY
    };
    generator.set_sampling(a, sampling, 3).unwrap();
    generator.prefill_chunk_mtp(b, &[1, 2, 3]).unwrap();
    // The prompt holds 1; the first reply token may still be 1.
    // A three-token chunk with drafts wanted runs as a decode step over all its rows.
    queue_topk(&generator, &[&[], &[], &[(1, 50.0), (4, 0.0)]]);
    let first = generator.prefill_chunk_mtp(a, &[1, 2, 3]).unwrap();
    assert_eq!(first.next_token, 1);

    // b first, a second: a's candidates are head rows 5..10. Rows 0 and 1
    // match the drafts and row 2 draws 5, so a emits [1, 2, 5] and the
    // drafts 3 and 4 are rejected.
    let (drafts, other) = ([1, 2, 3, 4], [5, 6, 7, 0]);
    let argmax = [5, 6, 7, 0, 6, 1, 2, 3, 4, 6];
    queue_verify_argmax(&generator, &argmax);
    let only = |id: i32| vec![(id, 0.0_f32)];
    let (r0, r1, r2) = (only(1), only(2), only(5));
    queue_topk(
        &generator,
        &[&[], &[], &[], &[], &[], &r0, &r1, &r2, &[], &[]],
    );
    let outcomes = generator
        .verify_step(&[(b, 6, &other), (a, 6, &drafts)])
        .unwrap();
    assert_eq!(outcomes[0].accepted.emitted, [5, 6, 7, 0, 6], "greedy b");
    assert_eq!(outcomes[1].accepted.emitted, [1, 2, 5]);

    // Next round: 3 was only a rejected draft, so it is still free to be
    // drawn; 2 is in the committed reply and is not.
    queue_verify_argmax(&generator, &argmax);
    let r0 = vec![(3, 50.0_f32), (0, 0.0)];
    let r1 = vec![(2, 50.0_f32), (7, 0.0)];
    queue_topk(
        &generator,
        &[&[], &[], &[], &[], &[], &r0, &r1, &[], &[], &[]],
    );
    let outcomes = generator
        .verify_step(&[(b, 6, &other), (a, 5, &[3, 4, 4, 4])])
        .unwrap();
    assert_eq!(outcomes[1].accepted.emitted, [3, 7]);
    generator.release(a).unwrap();
    generator.release(b).unwrap();
}

/// Queues one drafter step's `lm_topk` downloads: each head row's leading
/// `(row, logit)` candidates; the rest of a row is row 127 at -inf, never
/// drawn.
fn queue_drafter_topk(drafter: &mtp::BatchedMtpDrafter<'_>, rows: &[&[(i32, f32)]]) {
    let topk = drafter.executor().topk.as_ref().unwrap();
    let (mut logits, mut ids) = (Vec::new(), Vec::new());
    for row in rows {
        for index in 0..TOP_K_MAX {
            let (id, logit) = row.get(index).copied().unwrap_or((127, f32::NEG_INFINITY));
            logits.extend(logit.to_le_bytes());
            ids.extend(id.to_le_bytes());
        }
    }
    mock::queue_download_contents(topk.logits.address(), logits);
    mock::queue_download_contents(topk.ids.address(), ids);
}

fn queue_drafter_ids(drafter: &mtp::BatchedMtpDrafter<'_>, argmax: &[i32]) {
    mock::queue_download_contents(
        drafter.executor().scratch.head_argmax.address(),
        argmax.iter().flat_map(|id| id.to_le_bytes()).collect(),
    );
}

/// A batched drafter whose W8A16 head keeps five tokens, most frequent
/// first, in 128 rows: rows 5..128 are the filled tokens 2, 4, 6, 8, 9, ...
const DRAFT_TOKENS: [i32; 5] = [5, 3, 7, 1, 0];

fn pruned_test_drafter(ctx: &Context) -> mtp::BatchedMtpDrafter<'_> {
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let vocab = std::sync::Arc::new(DraftVocab::new(DRAFT_TOKENS.to_vec()).unwrap());
    assert_eq!(vocab.len(), 128);
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab),
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let mut executor = load_range(ctx, &package, &directory, &options).unwrap();
    executor
        .install_quantized_lm_head(pruned_quantized_lm_head(ctx, 128))
        .unwrap();
    mtp::MtpDrafter::new(executor, host)
        .unwrap()
        .into_batched()
        .unwrap()
}

/// With `--draft-sampling` a drafter step that has a sampled slot launches
/// `lm_topk` straight after `lm_argmax` over the pruned head's 128 rows
/// and nothing else new. The sampled slot's drafts are drawn from its
/// candidates mapped to token ids, the filled rows included, each at the absolute index of the token it stands for; its
/// greedy neighbour keeps the argmax ids, and a step without a sampled
/// slot launches what it did before.
#[test]
fn sampled_drafter_step_adds_lm_topk_over_its_head_rows_and_draws_mapped_candidates() {
    use mtp::{DraftBatchInput, TargetMulti};
    let ctx = context();
    let mut drafter = pruned_test_drafter(&ctx);
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let multi = vec![0u16; 2 * HC_WIDTH];
    // `first` absorbs two rows and `b` one, then both chain to four drafts.
    let round = |drafter: &mut mtp::BatchedMtpDrafter<'_>, first: Request| {
        drafter
            .draft_batched(
                &[
                    DraftBatchInput {
                        request: first,
                        next_token_ids: &[1, 2],
                        target_multi: TargetMulti::Host(&multi),
                    },
                    DraftBatchInput {
                        request: b,
                        next_token_ids: &[3],
                        target_multi: TargetMulti::Host(&multi[..HC_WIDTH]),
                    },
                ],
                4,
            )
            .unwrap()
    };
    mock::clear_launches();
    round(&mut drafter, a);
    let greedy = head_launches();
    assert!(greedy.iter().all(|(name, _)| name != "lm_topk_kernel"));
    assert!(drafter.executor().topk.is_none(), "no buffers yet");
    assert!(drafter.proposals(a).is_empty());

    let sampling = Sampling {
        temperature: 1.0,
        seed: 9,
        ..Sampling::GREEDY
    };
    drafter.set_sampling(a, sampling).unwrap();
    // The absorb step: a's rows 0 and 1, b's row 2. Only a's last row is a
    // draft. Its candidates name head rows: 1 and 0 are tokens 3 and 5, rows
    // 5 and 6 tie row 0 and are the filled tokens 2 and 4, row 4 is token 0.
    // Then three chained steps, a's row first: one candidate each.
    let queue_round = |drafter: &mtp::BatchedMtpDrafter<'_>| {
        queue_drafter_ids(drafter, &[2, 2, 4]);
        let absorbed = [(1, 1.0_f32), (0, 0.5), (5, 0.5), (6, 0.5), (4, 0.0)];
        queue_drafter_topk(drafter, &[&[], &absorbed, &[]]);
        let chained: [&[(i32, f32)]; 3] = [&[(2, 0.0)], &[(3, 0.0)], &[(0, 0.0)]];
        for (candidates, neighbour) in chained.iter().zip([5, 6, 7]) {
            queue_drafter_ids(drafter, &[2, neighbour]);
            queue_drafter_topk(drafter, &[candidates, &[]]);
        }
    };
    queue_round(&drafter);
    mock::clear_launches();
    let drafts = round(&mut drafter, a);
    // a's base is 1 from the first round; the two absorbed rows sit at 2 and
    // 3, so the first draft is the token at 5 and the chain follows.
    let first = sample::draft(&[1.0, 0.5, 0.5, 0.5, 0.0], &[3, 5, 2, 4, 0], &sampling, 5).unwrap();
    assert_eq!(first.q.len(), 5, "the candidates after row 0 stay in q");
    let one = |position: u64, token: i32| sample::Proposal {
        position,
        token,
        q: vec![(token, 1.0)],
    };
    let expected = [first.clone(), one(6, 7), one(7, 1), one(8, 5)];
    assert_eq!(drafter.proposals(a), expected);
    assert_eq!(drafts[0], [first.token, 7, 1, 5], "the drawn tokens");
    assert_eq!(drafts[1], [4, 5, 6, 7], "the greedy neighbour's argmax ids");
    assert!(drafter.proposals(b).is_empty());

    let sampled = mock::launches();
    let executor = drafter.executor();
    let topk = executor.topk.as_ref().unwrap();
    let topk_at: Vec<usize> = (0..sampled.len())
        .filter(|index| sampled[*index].name == "lm_topk_kernel")
        .collect();
    assert_eq!(topk_at.len(), 4, "one per draft step");
    for (&at, rows) in topk_at.iter().zip([3, 2, 2, 2]) {
        assert_eq!(sampled[at].grid, [rows, 1, 1], "one program per head row");
        assert_eq!(sampled[at - 1].name, "lm_argmax_kernel");
        assert_eq!(
            sampled[at].arguments,
            [
                executor.scratch.head_logits.address(),
                topk.logits.address(),
                topk.ids.address(),
                128
            ],
            "V is the head's row stride"
        );
    }
    let without: Vec<_> = head_launches()
        .into_iter()
        .filter(|(name, _)| name != "lm_topk_kernel")
        .collect();
    assert_eq!(without, greedy, "lm_topk is the only added launch");

    // The verify step takes the proposals once.
    assert_eq!(drafter.take_proposals(a), expected);
    assert!(drafter.take_proposals(a).is_empty());
    // An absorb rewinds the chain: its slot's proposals go with it.
    queue_round(&drafter);
    round(&mut drafter, a);
    assert_eq!(drafter.proposals(a).len(), 4);
    drafter.absorb(a, &[6], &multi[..HC_WIDTH]).unwrap();
    assert!(drafter.proposals(a).is_empty());
    // A released slot's next request is greedy and starts with none.
    queue_round(&drafter);
    round(&mut drafter, a);
    assert_eq!(drafter.proposals(a).len(), 4);
    drafter.release(a).unwrap();
    let reused = drafter.admit().unwrap();
    assert_eq!(reused.slot_index(), a.slot_index());
    assert!(drafter.proposals(reused).is_empty());
    mock::clear_launches();
    round(&mut drafter, reused);
    assert_eq!(head_launches(), greedy, "today's launch list");
    assert!(drafter.proposals(reused).is_empty());
    drafter.release(reused).unwrap();
    drafter.release(b).unwrap();
}

/// One MTP round for `input` alone, serial or pipelined (where the first
/// call only stages rank 0).
fn mtp_round_of(
    backend: &mut crate::serve::engine::BatchedMtpBackend,
    pipeline: bool,
    input: (crate::serve::engine::BatchedMtpSlot, i64, Vec<i32>),
) -> crate::serve::engine::MtpRoundOutcome {
    use crate::serve::engine::BatchBackend;
    let inputs = [input];
    if !pipeline {
        return backend.mtp_round(&inputs, &[]).unwrap().remove(0);
    }
    assert!(!backend.mtp_pipeline_pending());
    backend
        .mtp_round_pipelined(&inputs, &[])
        .unwrap()
        .remove(0)
        .1
}

/// The whole path with `--draft-sampling`, serial and pipelined: the
/// drafts the prefill hand-off and a round draw reach the verify step
/// that checks them, at the positions the target draws those tokens at,
/// and the rule decides (target and drafter agree here, so every draft is
/// accepted, which sample-then-compare would not do). Drafts that are not
/// the drawn ones fall back to sample-then-compare. With the flag off the
/// drafter launches no `lm_topk` and keeps no proposal.
#[test]
fn drawn_drafts_are_verified_with_their_proposals_and_other_drafts_fall_back() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    let sampling = Sampling {
        temperature: 1.0,
        seed: 2,
        ..Sampling::GREEDY
    };
    // Four equally likely tokens, for the drafter and for the target.
    let equal: Vec<(i32, f32)> = (4..8).map(|id| (id, 0.0)).collect();
    let (logits, ids) = ([0.0_f32; 4], [4, 5, 6, 7]);
    let plain = |position: u64| sample::sample(&logits, &ids, 0, &sampling, position, |_| 0);
    for (pipeline, draft_sampling) in [(false, true), (true, true), (false, false)] {
        let says = format!("pipeline={pipeline} draft_sampling={draft_sampling}");
        mock::reset();
        let ctx0: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
        let ctx1: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
        let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
        let drafter = batched_test_drafter(ctx1);
        let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
            .unwrap()
            .with_draft_sampling(draft_sampling);
        backend.set_pipeline_mtp(pipeline).unwrap();
        let a = backend.admit().unwrap();
        backend.set_sampling(a, sampling, 3).unwrap();
        let drafter_topk = |backend: &BatchedMtpBackend| {
            let logits = backend.drafter().executor().scratch.head_logits.address();
            mock::launches()
                .into_iter()
                .filter(|launch| launch.name == "lm_topk_kernel" && launch.arguments[0] == logits)
                .collect::<Vec<_>>()
        };

        // The prompt is 3 tokens: the first reply token sits at 3, the drafts at 4..=7.
        queue_topk(backend.generator(), &[&[], &[], &[(6, 0.0)]]);
        if draft_sampling {
            queue_drafter_topk(backend.drafter(), &[&[], &[], &equal]);
            for _ in 0..3 {
                queue_drafter_topk(backend.drafter(), &[&equal]);
            }
        }
        mock::clear_launches();
        let (current, drafts) = backend
            .prefill_chunk_mtp(a, &[1, 2, 3], None, true)
            .unwrap();
        assert_eq!(current, 6, "{says}");
        if !draft_sampling {
            assert!(drafter_topk(&backend).is_empty(), "{says}");
            assert!(backend.drafter().executor().topk.is_none(), "{says}");
            assert!(backend.drafter().proposals(a.drafter).is_empty());
            assert_eq!(drafts, [0; 4], "{says}: argmax drafts");
            backend.release(a).unwrap();
            continue;
        }
        let launches = drafter_topk(&backend);
        assert_eq!(
            launches.len(),
            4,
            "{says}: the absorb and three chained steps"
        );
        assert!(
            launches
                .iter()
                .all(|launch| launch.arguments[3] == VOCAB_SIZE as u64),
            "{says}: a full-vocabulary draft head"
        );
        let expected: Vec<sample::Proposal> = (4..8)
            .map(|position| sample::draft(&logits, &ids, &sampling, position).unwrap())
            .collect();
        assert_eq!(backend.drafter().proposals(a.drafter), expected, "{says}");
        let tokens: Vec<i32> = expected.iter().map(|proposal| proposal.token).collect();
        assert_eq!(drafts, tokens, "{says}");
        let compared: Vec<i32> = (4..8).map(plain).collect();
        assert_ne!(compared, drafts, "the seed separates the two rules");

        // Round 1: the target's rows equal the drafter's, so p(d) / q(d) is 1
        // and every draft stays; the bonus row draws plainly (one candidate).
        queue_verify_argmax(backend.generator(), &[0; 5]);
        queue_topk(
            backend.generator(),
            &[&equal, &equal, &equal, &equal, &[(2, 0.0)]],
        );
        queue_drafter_topk(backend.drafter(), &[&[], &[], &[], &[], &equal]);
        for _ in 0..3 {
            queue_drafter_topk(backend.drafter(), &[&equal]);
        }
        let outcome = mtp_round_of(&mut backend, pipeline, (a, 6, drafts.clone()));
        assert_eq!(outcome.accepted, 4, "{says}");
        assert_eq!(
            outcome.emitted,
            [tokens.as_slice(), &[2]].concat(),
            "{says}"
        );
        assert!(
            backend.drafter().proposals(a.drafter).len() == 4,
            "{says}: the next round's proposals wait in the drafter"
        );

        // Round 2: the reply continues at 8 with drafts for 9..=12. The first
        // draft presented is not the one drawn, so every row is a plain draw.
        let mut other = outcome.next_drafts.clone();
        other[0] = if other[0] == 4 { 5 } else { 4 };
        assert_ne!(plain(9), outcome.next_drafts[0], "the seed separates");
        queue_verify_argmax(backend.generator(), &[0; 5]);
        queue_topk(
            backend.generator(),
            &[&equal, &equal, &equal, &equal, &equal],
        );
        let outcome = mtp_round_of(&mut backend, pipeline, (a, 2, other.clone()));
        let compared: Vec<i32> = (9..14).map(plain).collect();
        let expected = mtp::greedy_accept(&other, &compared).unwrap();
        assert_eq!(outcome.emitted, expected.emitted, "{says}");
        assert_eq!(outcome.accepted, expected.count, "{says}");

        // The slot's next request starts with no proposal and no sampler.
        backend.release(a).unwrap();
        let reused = backend.admit().unwrap();
        assert_eq!(reused.drafter.slot_index(), a.drafter.slot_index());
        assert!(backend.drafter().proposals(reused.drafter).is_empty());
        mock::clear_launches();
        let (current, drafts) = backend
            .prefill_chunk_mtp(reused, &[1, 2, 3], None, true)
            .unwrap();
        mtp_round_of(&mut backend, pipeline, (reused, i64::from(current), drafts));
        assert!(
            mock::launches()
                .iter()
                .all(|launch| launch.name != "lm_topk_kernel"),
            "{says}"
        );
        backend.release(reused).unwrap();
    }
}

#[test]
fn sampling_needs_a_head_executor() {
    let ctx = context();
    let mut executor = load_with(
        &ctx,
        &tiny_package(),
        &kernels(),
        &ExecutorOptions::default(),
    )
    .unwrap();
    let request = executor.acquire().unwrap();
    let warm = Sampling {
        temperature: 1.0,
        ..Sampling::GREEDY
    };
    let error = executor.set_sampling(request, warm, 0).unwrap_err();
    assert!(
        error.to_string().contains("final_head or mtp_head"),
        "{error}"
    );
}

/// Forced rows on the real backends (`--tool-call-header-newline`): the
/// two-rank generator settles them before it accepts, so the commit on
/// both ranks, the drafter's absorb and the reported tokens all follow
/// the forced token, serial and pipelined. A decode step's only row is
/// settled the same way.
#[test]
fn forced_rows_settle_before_the_commit_and_the_drafter_round() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    for pipeline in [false, true] {
        mock::reset();
        let ctx0: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
        let ctx1: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
        let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
        let drafter = batched_test_drafter(ctx1);
        let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
        backend.set_pipeline_mtp(pipeline).unwrap();
        let a = backend.admit().unwrap();
        let b = backend.admit().unwrap();
        for slot in [a, b] {
            let (current, drafts) = backend
                .prefill_chunk_mtp(slot, &[1, 2, 3], None, true)
                .unwrap();
            assert_eq!((current, drafts), (0, vec![0; 4]), "the mock's zero ids");
        }
        let inputs = [(a, 0, vec![0; 4]), (b, 0, vec![0; 4])];
        // A forced list for one request of two is refused before any step.
        assert!(backend.mtp_round(&inputs, &[vec![(0, 7)]]).is_err());
        if pipeline {
            let short = backend.mtp_round_pipelined(&inputs, &[vec![(0, 7)]]);
            assert!(short.is_err());
            assert!(!backend.mtp_pipeline_pending());
        }
        // The model's rows. Unforced, each request would emit [0, 0, 5].
        let (rows_a, rows_b) = ([0, 0, 5, 0, 0], [0, 0, 5, 0, 6]);
        // a: row 1 is 7, so the draft 0 there is rejected though the model agreed with it.
        // b: row 2 is 0, so the draft the model rejected is accepted, and the bonus row is 3.
        // The test package's vocabulary is 0..=7.
        let forced = [vec![(1, 7)], vec![(2, 0), (4, 3)]];
        let outcomes = if pipeline {
            assert!(
                backend
                    .mtp_round_pipelined(&inputs, &forced)
                    .unwrap()
                    .is_empty()
            );
            queue_verify_argmax(backend.generator(), &rows_a);
            let mut first = backend.mtp_round_pipelined(&inputs, &forced).unwrap();
            assert_eq!(first.len(), 1, "a's group finishes while b's is staged");
            assert_eq!(first[0].0, a);
            queue_verify_argmax(backend.generator(), &rows_b);
            let mut second = backend.mtp_pipeline_drain().unwrap();
            assert_eq!(second[0].0, b);
            vec![first.remove(0).1, second.remove(0).1]
        } else {
            queue_verify_argmax(backend.generator(), &[rows_a, rows_b].concat());
            backend.mtp_round(&inputs, &forced).unwrap()
        };
        let says = format!("pipeline={pipeline}");
        assert_eq!(outcomes[0].emitted, [0, 7], "{says}");
        assert_eq!(outcomes[0].accepted, 1, "{says}");
        assert_eq!(outcomes[0].replaced, [(1, 0)], "{says}");
        assert_eq!(outcomes[1].emitted, [0, 0, 0, 0, 3], "{says}");
        assert_eq!(outcomes[1].accepted, 4, "{says}");
        assert_eq!(outcomes[1].replaced, [(2, 5), (4, 6)], "{says}");
        // Both ranks and the drafter committed each request's accepted rows.
        for (slot, position) in [(a, 4), (b, 7)] {
            assert_eq!(
                backend
                    .generator()
                    .committed_positions(slot.target)
                    .unwrap(),
                (position, position),
                "{says}"
            );
            assert_eq!(
                backend.drafter().base_position(slot.drafter),
                position,
                "{says}"
            );
        }
        // The drafter absorbs what the round emitted: a forced token outside
        // the test package's embedding table stops its round, by name, and
        // leaves every slot releasable.
        let next = [(a, 7, outcomes[0].next_drafts.clone())];
        let outside = [vec![(0, 9)]];
        let error = if pipeline {
            assert!(
                backend
                    .mtp_round_pipelined(&next, &outside)
                    .unwrap()
                    .is_empty()
            );
            backend.mtp_pipeline_drain().unwrap_err()
        } else {
            backend.mtp_round(&next, &outside).unwrap_err()
        };
        assert!(
            error.message.contains("draft token id 9"),
            "{says}: {error:?}"
        );
        backend.release(a).unwrap();
        backend.release(b).unwrap();
    }

    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let mut generator = batched_test_generator_opts(ctx0, ctx1, false, false, false);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk(request, &[1, 2, 3]).unwrap();
    }
    queue_verify_argmax(&generator, &[3, 4]);
    let forced = [vec![(0, 3)], vec![(0, 7)]];
    let next = BatchBackend::decode_step(&mut generator, &[(a, 0), (b, 0)], &forced).unwrap();
    assert_eq!(next, [(3, None), (7, Some(4))]);
    queue_verify_argmax(&generator, &[3, 4]);
    let next = BatchBackend::decode_step(&mut generator, &[(a, 3), (b, 7)], &[]).unwrap();
    assert_eq!(next, [(3, None), (4, None)]);
    generator.release(a).unwrap();
    generator.release(b).unwrap();

    // A sampled request: the forced row replaces the token the sampler
    // drew for it, and the rows around it keep their own draws.
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, false, true);
    let a = generator.admit().unwrap();
    let sampling = Sampling {
        temperature: 1.0,
        seed: 11,
        ..Sampling::GREEDY
    };
    generator.set_sampling(a, sampling, 3).unwrap();
    queue_topk(&generator, &[&[], &[], &[(1, 0.0)]]);
    assert_eq!(
        generator
            .prefill_chunk_mtp(a, &[1, 2, 3])
            .unwrap()
            .next_token,
        1
    );
    // The argmax ids say 0 everywhere; the candidates say 1, 5, 2.
    queue_verify_argmax(&generator, &[0; 5]);
    let only = |id: i32| vec![(id, 0.0_f32)];
    let (r0, r1, r2) = (only(1), only(5), only(2));
    queue_topk(&generator, &[&r0, &r1, &r2, &[], &[]]);
    let (outcomes, _) = generator
        .verify_step_timed(&[(a, 1, &[1, 2, 3, 4])], &[vec![(1, 2)]])
        .unwrap();
    assert_eq!(outcomes[0].accepted.emitted, [1, 2, 2]);
    assert_eq!(
        outcomes[0].replaced,
        [(1, 5)],
        "the drawn token, not the argmax id"
    );
    generator.release(a).unwrap();
}

/// Unit P13 (`--adaptive-mtp`) on the mock-CUDA drafter:
/// - Default OFF launches no `lm_topk_kernel` and allocates no `topk` buffer.
/// - With adaptive MTP enabled in greedy mode:
///   - High confidence drafts all 4 steps and keeps exact `lm_argmax` tokens.
///   - Low confidence stops early after step 1 (only 1 `lm_topk` launch, no chained steps).
///   - Medium confidence (`p = 0.5` per step, threshold `0.35`) stops uniformly at `k = 2`
///     across a 2-request group (2 `lm_topk` launches).
///   - `min_drafts = 2` prevents stopping at step 1 even when step-1 prob is 0.2, then stops at 2.
/// - Serial `MtpDrafter` obeys the same stopping rule.
#[test]
fn adaptive_mtp_drafter_early_exits_uniformly_on_low_confidence() {
    use mtp::{AdaptiveMtpConfig, DraftBatchInput, TargetMulti};

    let ctx = context();
    let mut drafter = pruned_test_drafter(&ctx);
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let multi = vec![0u16; 2 * HC_WIDTH];
    let run_batch = |drafter: &mut mtp::BatchedMtpDrafter<'_>| {
        drafter
            .draft_batched(
                &[
                    DraftBatchInput {
                        request: a,
                        next_token_ids: &[1, 2],
                        target_multi: TargetMulti::Host(&multi),
                    },
                    DraftBatchInput {
                        request: b,
                        next_token_ids: &[3],
                        target_multi: TargetMulti::Host(&multi[..HC_WIDTH]),
                    },
                ],
                4,
            )
            .unwrap()
    };

    // Default OFF: zero lm_topk launches, no topk allocation, always 4 drafts.
    mock::clear_launches();
    let off = run_batch(&mut drafter);
    assert_eq!(off[0].len(), 4);
    assert_eq!(off[1].len(), 4);
    assert!(drafter.executor().topk.is_none());
    assert!(
        head_launches()
            .iter()
            .all(|(name, _)| name != "lm_topk_kernel")
    );

    // Enable adaptive MTP (threshold 0.35, min_drafts 1).
    let cfg = AdaptiveMtpConfig {
        threshold: 0.35,
        min_drafts: 1,
        ..AdaptiveMtpConfig::default()
    };
    drafter.set_adaptive_mtp(Some(cfg)).unwrap();
    // Greedy slots stay untouched: zero topk buffer allocation, zero lm_topk launches,
    // and full k = 4 drafts even with --adaptive-mtp enabled.
    assert!(drafter.executor().topk.is_none());
    mock::clear_launches();
    let greedy_on = run_batch(&mut drafter);
    assert_eq!(greedy_on[0].len(), 4);
    assert_eq!(greedy_on[1].len(), 4);
    assert!(
        head_launches()
            .iter()
            .all(|(name, _)| name != "lm_topk_kernel"),
        "greedy adaptive-mtp must launch zero lm_topk_kernel"
    );

    // Enable sampling on both slots so Proposal::drawn_prob() drives adaptive early exit.
    let sampling = Sampling {
        temperature: 1.0,
        seed: 11,
        ..Sampling::GREEDY
    };
    drafter.set_sampling(a, sampling).unwrap();
    drafter.set_sampling(b, sampling).unwrap();
    assert!(drafter.executor().topk.is_some());

    // Helper: row logits producing exact drawn probability `p` under temp=1.0:
    // 1 finite candidate -> p=1.0; 2 equal -> p=0.5; 5 equal -> p=0.2.
    let high: &[(i32, f32)] = &[(5, 5.0)];
    let half: &[(i32, f32)] = &[(3, 0.0), (4, 0.0)];
    let low: &[(i32, f32)] = &[(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0)];

    // Case 1: High confidence -> all 4 drafts proposed.
    queue_drafter_topk(&drafter, &[&[], high, high]);
    for _ in 0..3 {
        queue_drafter_topk(&drafter, &[high, high]);
    }
    mock::clear_launches();
    let drafts = run_batch(&mut drafter);
    assert_eq!(drafts[0].len(), 4);
    assert_eq!(drafts[1].len(), 4);
    let topk_launches = mock::launches()
        .into_iter()
        .filter(|l| l.name == "lm_topk_kernel")
        .count();
    assert_eq!(topk_launches, 4, "absorb + 3 chained sampled draft steps");

    // Case 2: Low confidence on step 1 (p = 0.2 < 0.35) -> stops at k = 1 after absorb.
    queue_drafter_topk(&drafter, &[&[], low, low]);
    mock::clear_launches();
    let drafts = run_batch(&mut drafter);
    assert_eq!(drafts[0].len(), 1);
    assert_eq!(drafts[1].len(), 1);
    let topk_launches = mock::launches()
        .into_iter()
        .filter(|l| l.name == "lm_topk_kernel")
        .count();
    assert_eq!(topk_launches, 1, "no chained draft steps launched");

    // Case 3: Medium confidence (p = 0.5 per step) -> step 1 cum=0.5 >= 0.35,
    // step 2 cum=0.25 < 0.35 -> stops uniformly at k = 2.
    queue_drafter_topk(&drafter, &[&[], half, half]);
    queue_drafter_topk(&drafter, &[half, half]);
    mock::clear_launches();
    let drafts = run_batch(&mut drafter);
    assert_eq!(drafts[0].len(), 2);
    assert_eq!(drafts[1].len(), 2);
    let topk_launches = mock::launches()
        .into_iter()
        .filter(|l| l.name == "lm_topk_kernel")
        .count();
    assert_eq!(topk_launches, 2, "absorb + 1 chained step only");

    // Case 4: min_drafts = 2 -> even with p = 0.2 at step 1, still runs step 2 and stops at 2.
    drafter
        .set_adaptive_mtp(Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 2,
            ..AdaptiveMtpConfig::default()
        }))
        .unwrap();
    queue_drafter_topk(&drafter, &[&[], low, low]);
    queue_drafter_topk(&drafter, &[high, high]);
    mock::clear_launches();
    let drafts = run_batch(&mut drafter);
    assert_eq!(drafts[0].len(), 2);
    assert_eq!(drafts[1].len(), 2);
    let topk_launches = mock::launches()
        .into_iter()
        .filter(|l| l.name == "lm_topk_kernel")
        .count();
    assert_eq!(topk_launches, 2);

    drafter.release(a).unwrap();
    drafter.release(b).unwrap();

    // Serial MtpDrafter (greedy): stays full k = 4 with zero lm_topk launches.
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();
    let mut serial = mtp::MtpDrafter::new(executor, host).unwrap();
    serial.set_adaptive_mtp(Some(cfg)).unwrap();
    mock::clear_launches();
    let round = serial.draft_after_target(&[1, 2], &multi, 4).unwrap();
    assert_eq!(round.drafts.len(), 4);
    assert_eq!(round.steps.len(), 4);
    assert!(
        head_launches()
            .iter()
            .all(|(name, _)| name != "lm_topk_kernel"),
        "greedy serial drafter must skip lm_topk_kernel"
    );
    serial.release().unwrap();
}

/// Wave Q30 (`--adaptive-mtp --adaptive-mtp-min-batch 2`):
/// - `batch == 1` (both greedy and sampled step-by-step) proposes FULL `draft_count`
///   drafts despite low confidence (`p = 0.2 < 0.35`), and greedy `batch == 1`
///   launches ZERO `lm_topk_kernel` kernels.
/// - `draft_confidence` on the executor is reliably suppressed during `batch == 1`
///   and restored afterward so `batch == 2` early-exits identically to `min_batch = 1`.
/// - Serial `MtpDrafter` respects `min_batch = 2` (full drafts, zero `lm_topk_kernel`).
/// - `BatchedMtpBackend::with_c1_draft_count` + `with_adaptive_mtp` accepts `c1 < min_drafts`
///   when `min_batch > 1` (since adaptive does not apply at `c1`).
#[test]
fn adaptive_mtp_min_batch_gates_c1_vs_c2_and_skips_greedy_topk() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    use mtp::{AdaptiveMtpConfig, DraftBatchInput, TargetMulti};

    let ctx = context();
    let mut drafter = pruned_test_drafter(&ctx);
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let multi = vec![0u16; 2 * HC_WIDTH];

    let cfg_mb2 = AdaptiveMtpConfig {
        threshold: 0.35,
        min_drafts: 1,
        min_batch: 2,
    };
    drafter.set_adaptive_mtp(Some(cfg_mb2)).unwrap();
    assert!(drafter.executor().draft_confidence);

    // 1. Greedy batch == 1: full 4 drafts, ZERO lm_topk_kernel launches, draft_confidence restored.
    mock::clear_launches();
    let greedy_c1 = drafter
        .draft_batched(
            &[DraftBatchInput {
                request: a,
                next_token_ids: &[1, 2],
                target_multi: TargetMulti::Host(&multi),
            }],
            4,
        )
        .unwrap();
    assert_eq!(greedy_c1[0].len(), 4);
    assert!(
        head_launches()
            .iter()
            .all(|(name, _)| name != "lm_topk_kernel"),
        "greedy batch==1 with min_batch=2 must launch zero lm_topk_kernel"
    );
    assert!(
        drafter.executor().draft_confidence,
        "draft_confidence must be restored after batch==1"
    );

    // 2. Sampled batch == 1 with very low confidence (p = 0.2 < 0.35):
    //    must NOT early-exit; proposes all 4 drafts and keeps all 4 proposals.
    let sampling = Sampling {
        temperature: 1.0,
        seed: 19,
        ..Sampling::GREEDY
    };
    drafter.set_sampling(a, sampling).unwrap();
    drafter.set_sampling(b, sampling).unwrap();
    let low: &[(i32, f32)] = &[(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0)];
    let half: &[(i32, f32)] = &[(3, 0.0), (4, 0.0)];
    queue_drafter_topk(&drafter, &[&[], low]);
    for _ in 0..3 {
        queue_drafter_topk(&drafter, &[low]);
    }
    let sampled_c1 = drafter
        .draft_batched(
            &[DraftBatchInput {
                request: a,
                next_token_ids: &[1, 2],
                target_multi: TargetMulti::Host(&multi),
            }],
            4,
        )
        .unwrap();
    assert_eq!(
        sampled_c1[0].len(),
        4,
        "sampled batch==1 with min_batch=2 must propose full 4 drafts despite low confidence"
    );
    assert_eq!(drafter.take_proposals(a).len(), 4);
    assert!(
        drafter.executor().draft_confidence,
        "draft_confidence must be restored after sampled batch==1"
    );

    // 3. Sampled batch == 2 with low confidence (p = 0.2 < 0.35):
    //    early-exits immediately at k = 1 identically to min_batch = 1!
    queue_drafter_topk(&drafter, &[&[], low, low]);
    mock::clear_launches();
    let sampled_c2_low = drafter
        .draft_batched(
            &[
                DraftBatchInput {
                    request: a,
                    next_token_ids: &[1, 2],
                    target_multi: TargetMulti::Host(&multi),
                },
                DraftBatchInput {
                    request: b,
                    next_token_ids: &[3],
                    target_multi: TargetMulti::Host(&multi[..HC_WIDTH]),
                },
            ],
            4,
        )
        .unwrap();
    assert_eq!(sampled_c2_low[0].len(), 1);
    assert_eq!(sampled_c2_low[1].len(), 1);
    assert_eq!(
        mock::launches()
            .into_iter()
            .filter(|l| l.name == "lm_topk_kernel")
            .count(),
        1,
        "batch==2 early-exit at k=1 launches only 1 lm_topk_kernel"
    );

    // 4. Sampled batch == 2 with p = 0.5 per step -> stops uniformly at k = 2.
    queue_drafter_topk(&drafter, &[&[], half, half]);
    queue_drafter_topk(&drafter, &[half, half]);
    mock::clear_launches();
    let sampled_c2_half = drafter
        .draft_batched(
            &[
                DraftBatchInput {
                    request: a,
                    next_token_ids: &[1, 2],
                    target_multi: TargetMulti::Host(&multi),
                },
                DraftBatchInput {
                    request: b,
                    next_token_ids: &[3],
                    target_multi: TargetMulti::Host(&multi[..HC_WIDTH]),
                },
            ],
            4,
        )
        .unwrap();
    assert_eq!(sampled_c2_half[0].len(), 2);
    assert_eq!(sampled_c2_half[1].len(), 2);
    assert_eq!(
        mock::launches()
            .into_iter()
            .filter(|l| l.name == "lm_topk_kernel")
            .count(),
        2,
        "batch==2 early-exit at k=2 launches 2 lm_topk_kernels"
    );
    drafter.release(a).unwrap();
    drafter.release(b).unwrap();

    // 5. Serial MtpDrafter with min_batch = 2: full 4 drafts, zero lm_topk_kernel, restored.
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();
    let mut serial = mtp::MtpDrafter::new(executor, host).unwrap();
    serial.set_adaptive_mtp(Some(cfg_mb2)).unwrap();
    mock::clear_launches();
    let round = serial.draft_after_target(&[1, 2], &multi, 4).unwrap();
    assert_eq!(round.drafts.len(), 4);
    assert_eq!(round.steps.len(), 4);
    assert!(
        head_launches()
            .iter()
            .all(|(name, _)| name != "lm_topk_kernel"),
        "serial MtpDrafter with min_batch=2 must launch zero lm_topk_kernel"
    );
    serial.release().unwrap();

    // 6. BatchedMtpBackend with min_batch = 2 allows c1 < min_drafts (and c1 = 1)
    //    because adaptive early-exit does not apply at batch == 1.
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mb2_min2 = AdaptiveMtpConfig {
        threshold: 0.35,
        min_drafts: 2,
        min_batch: 2,
    };
    let backend = BatchedMtpBackend::new(generator, drafter, 4)
        .unwrap()
        .with_adaptive_mtp(Some(mb2_min2))
        .unwrap()
        .with_c1_draft_count(Some(1))
        .unwrap();
    assert!(backend.adaptive_mtp_enabled());
}

/// Unit P13 (`--adaptive-mtp`) end-to-end on real `BatchedMtpBackend` with
/// `--cuda-graph`:
/// - Both serial (`mtp_round`) and `--pp-pipeline-mtp` (`mtp_round_pipelined`)
///   with 1, 2, and 4 requests, where `k` varies round-to-round across 1..=4.
/// - Verifies uniform-batch CUDA graph capture/replay across `(B, k+1)` buckets,
///   exact `commit_many` / `base_position` accounting, mixed-length boundary
///   normalization when a newly-prefilled slot joins an early-exited slot,
///   and `MtpAcceptanceStats::drafted_tokens` tracking.
/// - Also verifies `--draft-sampling` + `--adaptive-mtp` early-exits using
///   `Proposal::drawn_prob()` and preserves exact speculative-sampling verification.
#[test]
fn adaptive_mtp_batched_backend_graphs_pipeline_and_sampling() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    use mtp::AdaptiveMtpConfig;

    let high: &[(i32, f32)] = &[(5, 5.0)];
    let half: &[(i32, f32)] = &[(3, 0.0), (4, 0.0)];
    let low: &[(i32, f32)] = &[(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0)];
    let one_tok = |id: i32| -> [(i32, f32); 1] { [(id, 5.0)] };

    // Part A: Serial + pipelined sampled with --cuda-graph and varying k in {1, 2, 4},
    // including a boundary join where slot B (k=4) joins slot A (k=1) in one verify batch,
    // plus a greedy slot asserting zero lm_topk launches and full k=4 drafts.
    let sampling = Sampling {
        temperature: 1.0,
        seed: 7,
        ..Sampling::GREEDY
    };
    for pipeline in [false, true] {
        mock::reset();
        let ctx0: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
        let ctx1: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
        let generator = batched_test_generator_opts(ctx0, ctx1, false, true, true);
        let drafter = batched_test_drafter(ctx1);
        let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
            .unwrap()
            .with_draft_sampling(true)
            .with_pipeline_mtp(pipeline)
            .with_adaptive_mtp(Some(AdaptiveMtpConfig {
                threshold: 0.35,
                min_drafts: 1,
                ..AdaptiveMtpConfig::default()
            }))
            .unwrap();
        assert!(backend.adaptive_mtp_enabled());

        // Greedy slot stays full k=4 and launches zero lm_topk_kernel.
        let greedy_slot = backend.admit().unwrap();
        mock::clear_launches();
        let (_, greedy_drafts) = backend
            .prefill_chunk_mtp(greedy_slot, &[1, 2, 3], None, true)
            .unwrap();
        assert_eq!(greedy_drafts.len(), 4, "greedy slot keeps full k=4");
        assert!(
            mock::launches().iter().all(|l| l.name != "lm_topk_kernel"),
            "greedy slot with --adaptive-mtp must not launch lm_topk_kernel"
        );
        backend.release(greedy_slot).unwrap();

        // Admit sampled slot A: prefill drafts k = 1 (low confidence at step 1).
        let a = backend.admit().unwrap();
        backend.set_sampling(a, sampling, 3).unwrap();
        let tok_a_cand = one_tok(6);
        queue_topk(backend.generator(), &[&[], &[], &tok_a_cand]);
        queue_drafter_topk(backend.drafter(), &[&[], &[], low]);
        let (tok_a, drafts_a) = backend
            .prefill_chunk_mtp(a, &[1, 2, 3], None, true)
            .unwrap();
        assert_eq!(drafts_a.len(), 1, "pipeline={pipeline}: early exit at k=1");

        // Mid-prompt prefill absorb (want_drafts=false) must skip lm_topk completely.
        let mid = backend.admit().unwrap();
        mock::clear_launches();
        let (_, mid_drafts) = backend
            .prefill_chunk_mtp(mid, &[1, 2, 3], Some(4), false)
            .unwrap();
        assert!(mid_drafts.is_empty());
        assert!(
            mock::launches().iter().all(|l| l.name != "lm_topk_kernel"),
            "mid-prompt absorb must not launch lm_topk_kernel"
        );
        backend.release(mid).unwrap();

        // Admit sampled slot B: prefill drafts k = 4 (high confidence at steps 1..4).
        let b = backend.admit().unwrap();
        backend.set_sampling(b, sampling, 3).unwrap();
        let tok_b_cand = one_tok(7);
        queue_topk(backend.generator(), &[&[], &[], &tok_b_cand]);
        queue_drafter_topk(backend.drafter(), &[&[], &[], high]);
        for _ in 0..3 {
            queue_drafter_topk(backend.drafter(), &[high]);
        }
        let (tok_b, drafts_b) = backend
            .prefill_chunk_mtp(b, &[4, 5, 6], None, true)
            .unwrap();
        assert_eq!(drafts_b.len(), 4, "pipeline={pipeline}: full k=4");

        // Serial join round with mixed draft lengths [1, 4]: must normalize uniformly to k = 1
        // so rank 0 & rank 1 run uniform (B=2, rows=2) and capture a CUDA graph bucket!
        if !pipeline {
            // Verify: 2 requests x 2 rows = 4 topk rows; A matches drafts_a[0] -> accepts 1, B rejects -> accepts 0.
            let a_d0 = one_tok(drafts_a[0]);
            let a_bonus = one_tok(6);
            let b_rej = one_tok(7);
            queue_verify_argmax(backend.generator(), &[0; 4]);
            queue_topk(backend.generator(), &[&a_d0, &a_bonus, &b_rej, &b_rej]);
            // Next drafter round: absorb 2+1=3 rows with half confidence -> step 1 cum=0.5,
            // step 2 (2 rows) with half -> cum=0.25 < 0.35 -> stops uniformly at k = 2!
            queue_drafter_topk(backend.drafter(), &[&[], half, half]);
            queue_drafter_topk(backend.drafter(), &[half, half]);
            let outcomes = backend
                .mtp_round(
                    &[
                        (a, i64::from(tok_a), drafts_a.clone()),
                        (b, i64::from(tok_b), drafts_b.clone()),
                    ],
                    &[],
                )
                .unwrap();
            assert_eq!(outcomes[0].accepted, 1);
            assert_eq!(outcomes[1].accepted, 0);
            assert_eq!(outcomes[0].next_drafts.len(), 2);
            assert_eq!(outcomes[1].next_drafts.len(), 2);
            assert_eq!(backend.stats().rounds, 2);
            assert_eq!(backend.stats().drafted_tokens, 2, "1 verified draft each");

            // Second round at uniform k = 2 (B=2, rows=3) -> captures second graph bucket!
            let a0 = one_tok(outcomes[0].next_drafts[0]);
            let a1 = one_tok(outcomes[0].next_drafts[1]);
            let b0 = one_tok(outcomes[1].next_drafts[0]);
            let bonus = one_tok(2);
            let rej = one_tok(1);
            queue_verify_argmax(backend.generator(), &[0; 6]);
            queue_topk(backend.generator(), &[&a0, &a1, &bonus, &b0, &rej, &rej]);
            // Next drafter round: low confidence -> k = 1.
            queue_drafter_topk(backend.drafter(), &[&[], &[], low, &[], low]);
            let outcomes2 = backend
                .mtp_round(
                    &[
                        (a, 6, outcomes[0].next_drafts.clone()),
                        (b, 7, outcomes[1].next_drafts.clone()),
                    ],
                    &[],
                )
                .unwrap();
            assert_eq!(outcomes2[0].accepted, 2);
            assert_eq!(outcomes2[1].accepted, 1);
            assert_eq!(outcomes2[0].next_drafts.len(), 1);
            assert_eq!(outcomes2[1].next_drafts.len(), 1);
            assert_eq!(backend.stats().rounds, 4);
            assert_eq!(backend.stats().drafted_tokens, 6, "2 + 4 drafted tokens");
            assert!(
                backend.generator().rank0_executor().graph_bucket_count() >= 2,
                "distinct (B=2, rows=2) and (B=2, rows=3) CUDA graph buckets captured"
            );
            assert!(
                backend.generator().rank1_executor().graph_bucket_count() >= 2,
                "rank 1 captured both uniform verify buckets"
            );
        } else {
            // Pipelined mode: A is in group 0 (k=1), B is in group 1 (k=4).
            let inputs = vec![
                (a, i64::from(tok_a), drafts_a.clone()),
                (b, i64::from(tok_b), drafts_b.clone()),
            ];
            // Step 1: fill stages group 0 (A, k=1 -> 2 rows).
            assert!(
                backend
                    .mtp_round_pipelined(&inputs, &[])
                    .unwrap()
                    .is_empty()
            );
            // Step 2: finishes group 0 (A, 2 rows) while staging group 1 (B, 5 rows).
            let a_d0 = one_tok(drafts_a[0]);
            let a_bonus = one_tok(6);
            queue_verify_argmax(backend.generator(), &[0; 2]);
            queue_topk(backend.generator(), &[&a_d0, &a_bonus]);
            queue_drafter_topk(backend.drafter(), &[&[], half]);
            queue_drafter_topk(backend.drafter(), &[half]);
            let out_a = backend.mtp_round_pipelined(&inputs, &[]).unwrap();
            assert_eq!(out_a.len(), 1);
            assert_eq!(out_a[0].0, a);
            assert_eq!(out_a[0].1.accepted, 1);
            assert_eq!(out_a[0].1.next_drafts.len(), 2);
            assert_eq!(backend.stats().drafted_tokens, 1);
            // Step 3: drain finishes group 1 (B, 5 rows) with k = 4 verified drafts.
            let b0 = one_tok(drafts_b[0]);
            let b1 = one_tok(drafts_b[1]);
            let rej = one_tok(7);
            queue_verify_argmax(backend.generator(), &[0; 5]);
            queue_topk(backend.generator(), &[&b0, &b1, &rej, &rej, &rej]);
            queue_drafter_topk(backend.drafter(), &[&[], &[], low]);
            let out_b = backend.mtp_pipeline_drain().unwrap();
            assert_eq!(out_b.len(), 1);
            assert_eq!(out_b[0].0, b);
            assert_eq!(out_b[0].1.accepted, 2);
            assert_eq!(out_b[0].1.next_drafts.len(), 1);
            assert_eq!(backend.stats().rounds, 2);
            assert_eq!(
                backend.stats().drafted_tokens,
                5,
                "1 (group 0) + 4 (group 1)"
            );
        }
        backend.release(a).unwrap();
        backend.release(b).unwrap();
    }

    // Part B: Sampled mode (--draft-sampling + --adaptive-mtp): uses Proposal::drawn_prob()
    // and keeps exact speculative-sampling acceptance over the truncated proposal prefix.
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
        .unwrap()
        .with_draft_sampling(true)
        .with_adaptive_mtp(Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            ..AdaptiveMtpConfig::default()
        }))
        .unwrap();
    let a = backend.admit().unwrap();
    let sampling = Sampling {
        temperature: 1.0,
        seed: 7,
        ..Sampling::GREEDY
    };
    backend.set_sampling(a, sampling, 3).unwrap();
    // 2 equal candidates -> q(drawn) = 0.5 per step -> step 1: 0.5 >= 0.35, step 2: 0.25 < 0.35 -> k = 2!
    let pair: &[(i32, f32)] = &[(4, 0.0), (5, 0.0)];
    queue_topk(backend.generator(), &[&[], &[], &[(6, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], &[], pair]);
    queue_drafter_topk(backend.drafter(), &[pair]);
    let (current, drafts) = backend
        .prefill_chunk_mtp(a, &[1, 2, 3], None, true)
        .unwrap();
    assert_eq!(current, 6);
    assert_eq!(drafts.len(), 2, "sampled adaptive early-exit at k = 2");
    assert_eq!(backend.drafter().proposals(a.drafter).len(), 2);
    // Verify with matching target distribution -> both drafts accepted, bonus = 2!
    queue_verify_argmax(backend.generator(), &[0; 3]);
    queue_topk(backend.generator(), &[pair, pair, &[(2, 0.0)]]);
    // Next draft: 4 equal candidates -> q(drawn) = 0.25 < 0.35 -> early-exit at k = 1!
    let quad: &[(i32, f32)] = &[(4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0)];
    queue_drafter_topk(backend.drafter(), &[&[], &[], quad]);
    let outcome = backend
        .mtp_round(&[(a, i64::from(current), drafts.clone())], &[])
        .unwrap()
        .remove(0);
    assert_eq!(outcome.accepted, 2);
    assert_eq!(outcome.emitted, [drafts[0], drafts[1], 2]);
    assert_eq!(outcome.next_drafts.len(), 1);
    assert_eq!(backend.drafter().proposals(a.drafter).len(), 1);
    backend.release(a).unwrap();
}

fn topk_cuda_kernels() -> Directory {
    let dir = Directory::new();
    let cubin = b"fake-topk-cuda-cubin";
    let hash: String = crate::execution_package::sha256(cubin)
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    std::fs::write(dir.0.join("lm_topk_splitv.cubin"), cubin).unwrap();
    let manifest = serde_json::json!({
        "format": "sm80-cuda-kernels/v1",
        "target": { "backend": "cuda", "architecture": 80, "warp_size": 32 },
        "kernels": [
            {
                "name": "lm_topk_split_cuda",
                "entry_symbol": "lm_topk_split_cuda",
                "cubin": "lm_topk_splitv.cubin",
                "sha256": hash,
                "num_warps": 8,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "grid": "(64, M, 1)",
                "constexprs": { "TOPK": 64, "MAX_SPLITS": 64 },
                "arguments": [
                    { "name": "logits_ptr", "type": "*bf16" },
                    { "name": "part_keys_ptr", "type": "*u64" },
                    { "name": "part_nan_ptr", "type": "*i32" },
                    { "name": "V", "type": "i32" }
                ]
            },
            {
                "name": "lm_topk_merge_cuda",
                "entry_symbol": "lm_topk_merge_cuda",
                "cubin": "lm_topk_splitv.cubin",
                "sha256": hash,
                "num_warps": 8,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "grid": "(M, 1, 1)",
                "constexprs": { "TOPK": 64, "MAX_SPLITS": 64 },
                "arguments": [
                    { "name": "part_keys_ptr", "type": "*u64" },
                    { "name": "part_nan_ptr", "type": "*i32" },
                    { "name": "out_logits_ptr", "type": "*fp32" },
                    { "name": "out_ids_ptr", "type": "*i32" },
                    { "name": "out_argmax_ptr", "type": "*i32" },
                    { "name": "map_ptr", "type": "*i32" },
                    { "name": "splits", "type": "i32" },
                    { "name": "V", "type": "i32" },
                    { "name": "mapped", "type": "i32" }
                ]
            }
        ]
    });
    std::fs::write(
        dir.0.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

#[test]
fn fast_draft_sampling_uses_splitv_topk_and_graphs_uneven_drafter() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_dir = topk_cuda_kernels();

    // Tampered cubin hash must be rejected on load.
    let bad_dir = topk_cuda_kernels();
    std::fs::write(bad_dir.0.join("lm_topk_splitv.cubin"), b"corrupted").unwrap();
    assert!(matches!(
        super::topk_cuda::TopkCudaBackend::load(&ctx1, &bad_dir.0),
        Err(ExecutorError::KernelHashMismatch(_))
    ));

    // Strict opt-in validation: --topk-cuda-kernels requires --fast-draft-sampling.
    assert!(!ExecutorOptions::default().fast_draft_sampling);
    assert!(matches!(
        load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                topk_cuda_kernels: Some(topk_dir.0.clone()),
                ..ExecutorOptions::default()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--fast-draft-sampling")
    ));

    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    assert!(executor0.topk_cuda.is_none(), "rank 0 has no head");
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            topk_cuda_kernels: Some(topk_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
    }
    let drafts = [1, 2, 3, 4];
    let other = [5, 6, 7, 0];
    let argmax = [1, 2, 3, 4, 6, 5, 6, 7, 0, 6];

    // Greedy step still uses plain lm_argmax_kernel (no Split-V topk).
    queue_verify_argmax(&generator, &argmax);
    mock::clear_launches();
    generator
        .verify_step(&[(a, 7, &drafts), (b, 7, &other)])
        .unwrap();
    let greedy = head_launches();
    assert!(greedy.iter().any(|(name, _)| name == "lm_argmax_kernel"));
    assert!(greedy.iter().all(|(name, _)| name != "lm_topk_split_cuda"));
    assert!(greedy.iter().all(|(name, _)| name != "lm_topk_merge_cuda"));

    // Sampled step launches Split-V CUDA topk + merge (replacing both lm_argmax and lm_topk)
    // and coalesces the D2H copies behind a single synchronize instead of 4 blocking waits.
    let sampling = Sampling {
        temperature: 1.0,
        seed: 11,
        ..Sampling::GREEDY
    };
    generator.set_sampling(a, sampling, 3).unwrap();
    let only = |id: i32| vec![(id, 0.0_f32)];
    let (r0, r1, r2) = (only(1), only(2), only(5));
    queue_verify_argmax(&generator, &argmax);
    queue_topk(
        &generator,
        &[&r0, &r1, &r2, &[], &[], &[], &[], &[], &[], &[]],
    );
    mock::clear_launches();
    mock::clear_calls();
    let outcomes = generator
        .verify_step(&[(a, 6, &drafts), (b, 6, &other)])
        .unwrap();
    assert_eq!(outcomes[0].accepted.emitted, [1, 2, 5]);
    let sampled = head_launches();
    assert!(sampled.iter().any(|(name, _)| name == "lm_topk_split_cuda"));
    assert!(sampled.iter().any(|(name, _)| name == "lm_topk_merge_cuda"));
    assert!(
        sampled.iter().all(|(name, _)| name != "lm_argmax_kernel"),
        "fused Split-V merge writes argmax directly"
    );
    assert!(sampled.iter().all(|(name, _)| name != "lm_topk_kernel"));
    let syncs = mock::calls()
        .iter()
        .filter(|op| **op == Operation::EventSynchronize)
        .count();
    let d2h_ops = mock::calls()
        .iter()
        .filter(|op| **op == Operation::CopyDeviceToHost)
        .count();
    // Rank 0 does 1 EventSynchronize + 1 D2H (non-peer payload); Rank 1 queues
    // 3 async D2H copies (argmax, topk logits, topk ids) behind 1 EventSynchronize
    // instead of 4 separate blocking syncs!
    assert_eq!(
        syncs, 2,
        "expected 1 EventSynchronize per rank, got {syncs}"
    );
    assert_eq!(
        d2h_ops, 4,
        "expected 1 payload + 3 head D2H copies, got {d2h_ops}"
    );

    // Uneven MTP drafter absorb batches (e.g. 2 tokens + 4 tokens) capture & replay a CUDA graph
    // when fast_draft_sampling is enabled.
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let package = mtp_package(&records);
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        ..ple_options(&package, &glue_dir)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx1, &directory);
    let mut drafter_exec = load_range(&ctx1, &package, &directory, &options).unwrap();
    drafter_exec.install_shared_lm_head(shared).unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(drafter_exec, host).unwrap();
    let s0 = drafter.admit().unwrap();
    let s1 = drafter.admit().unwrap();
    let multi2 = vec![0u16; 2 * HC_WIDTH];
    let multi4 = vec![0u16; 4 * HC_WIDTH];
    let uneven_inputs = [
        super::mtp::DraftBatchInput {
            request: s0,
            next_token_ids: &[1, 2],
            target_multi: super::mtp::TargetMulti::Host(&multi2),
        },
        super::mtp::DraftBatchInput {
            request: s1,
            next_token_ids: &[3, 4, 5, 6],
            target_multi: super::mtp::TargetMulti::Host(&multi4),
        },
    ];
    // First uneven absorb captures the graph; second uneven absorb replays it!
    drafter.absorb_batched(&uneven_inputs).unwrap();
    mock::clear_calls();
    drafter.absorb_batched(&uneven_inputs).unwrap();
    let ops = mock::calls();
    assert!(
        ops.contains(&Operation::GraphLaunch),
        "expected uneven MTP absorb to replay a captured CUDA graph: {ops:?}"
    );
    assert_eq!(
        super::topk_cuda::TopkCudaBackend::splits_for_step(1, 65_664),
        Some(32)
    );
    assert_eq!(
        super::topk_cuda::TopkCudaBackend::splits_for_step(16, 65_664),
        Some(32)
    );
    assert_eq!(
        super::topk_cuda::TopkCudaBackend::splits_for_step(5, 248_320),
        Some(64)
    );
    assert_eq!(
        super::topk_cuda::TopkCudaBackend::splits_for_step(40, 248_320),
        None
    );
    assert_eq!(
        super::topk_cuda::TopkCudaBackend::splits_for_step(80, 248_320),
        None
    );
}

/// Unit P5v4 (`--fast-draft-sampling`) + Unit P13 (`--adaptive-mtp`) + `--draft-sampling`
/// compose cleanly: Split-V CUDA `lm_topk_split_cuda`/`lm_topk_merge_cuda` and coalesced
/// async D2H preserve exact `Proposal::drawn_prob()` (`draft_confidence`), adaptive
/// early-exit stopping lengths, and speculative verification acceptance.
#[test]
fn fast_draft_sampling_composes_with_adaptive_mtp() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend, EngineConfig};
    use mtp::AdaptiveMtpConfig;

    // EngineConfig strict flag validation: --topk-cuda-kernels requires --fast-draft-sampling.
    let mut bad_cfg = EngineConfig::default();
    assert!(!bad_cfg.options.fast_draft_sampling);
    let mut bad_args = vec!["--topk-cuda-kernels".to_owned(), "/tmp/topk".to_owned()].into_iter();
    while let Some(arg) = bad_args.next() {
        assert!(bad_cfg.apply(&arg, &mut bad_args).unwrap());
    }
    let err = bad_cfg.finish().unwrap_err();
    assert!(err.contains("--fast-draft-sampling"), "{err}");

    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_dir = topk_cuda_kernels();

    let executor0 = load_range(
        ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            topk_cuda_kernels: Some(topk_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();

    let (glue_dir, records) = mtp_glue_directory_with(true);
    let mtp_pkg = mtp_package(&records);
    let drafter_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let host = drafter_opts.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(ctx1, &directory);
    let mut drafter_exec = load_range(ctx1, &mtp_pkg, &directory, &drafter_opts).unwrap();
    drafter_exec.install_shared_lm_head(shared).unwrap();
    let drafter = mtp::BatchedMtpDrafter::new(drafter_exec, host).unwrap();

    let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
        .unwrap()
        .with_draft_sampling(true)
        .with_adaptive_mtp(Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            ..AdaptiveMtpConfig::default()
        }))
        .unwrap();
    assert!(backend.adaptive_mtp_enabled());

    // Greedy slot stays full k=4 and launches lm_argmax_kernel (never Split-V topk).
    let greedy_slot = backend.admit().unwrap();
    mock::clear_launches();
    let (_, greedy_drafts) = backend
        .prefill_chunk_mtp(greedy_slot, &[1, 2, 3], None, true)
        .unwrap();
    assert_eq!(greedy_drafts.len(), 4);
    let greedy_launches = head_launches();
    assert!(
        greedy_launches
            .iter()
            .any(|(name, _)| name == "lm_argmax_kernel")
    );
    assert!(
        greedy_launches
            .iter()
            .all(|(name, _)| name != "lm_topk_split_cuda" && name != "lm_topk_merge_cuda")
    );
    backend.release(greedy_slot).unwrap();

    // Sampled slot with --draft-sampling + --fast-draft-sampling + --adaptive-mtp:
    // 2 equal candidates -> Proposal::drawn_prob() = 0.5 per step ->
    // step 1: cum = 0.5 >= 0.35, step 2: cum = 0.25 < 0.35 -> stops at exact k = 2!
    let a = backend.admit().unwrap();
    let sampling = Sampling {
        temperature: 1.0,
        seed: 7,
        ..Sampling::GREEDY
    };
    backend.set_sampling(a, sampling, 3).unwrap();
    let pair: &[(i32, f32)] = &[(4, 0.0), (5, 0.0)];
    queue_topk(backend.generator(), &[&[], &[], &[(6, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], &[], pair]);
    queue_drafter_topk(backend.drafter(), &[pair]);
    mock::clear_launches();
    let (current, drafts) = backend
        .prefill_chunk_mtp(a, &[1, 2, 3], None, true)
        .unwrap();
    assert_eq!(current, 6);
    assert_eq!(
        drafts.len(),
        2,
        "fast_draft_sampling + adaptive_mtp must early-exit at k=2"
    );
    let proposals = backend.drafter().proposals(a.drafter);
    assert_eq!(proposals.len(), 2);
    for proposal in proposals {
        assert!(
            (proposal.drawn_prob() - 0.5).abs() < 1e-6,
            "expected drawn_prob == 0.5, got {}",
            proposal.drawn_prob()
        );
    }
    let prefill_launches = head_launches();
    assert!(
        prefill_launches
            .iter()
            .any(|(name, _)| name == "lm_topk_split_cuda")
    );
    assert!(
        prefill_launches
            .iter()
            .any(|(name, _)| name == "lm_topk_merge_cuda")
    );
    assert!(
        prefill_launches
            .iter()
            .all(|(name, _)| name != "lm_argmax_kernel" && name != "lm_topk_kernel"),
        "sampled prefill + drafter steps must use fused Split-V CUDA topk"
    );

    // Verify round with matching target distribution accepts both drafts + bonus 2,
    // then next draft round with 4 equal candidates (drawn_prob = 0.25 < 0.35) exits at k = 1!
    // Both verify (3 rows) and drafter absorb (3 rows) replay the captured Split-V CUDA graphs.
    queue_verify_argmax(backend.generator(), &[0; 3]);
    queue_topk(backend.generator(), &[pair, pair, &[(2, 0.0)]]);
    let quad: &[(i32, f32)] = &[(4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0)];
    queue_drafter_topk(backend.drafter(), &[&[], &[], quad]);
    mock::clear_launches();
    mock::clear_calls();
    let outcome = backend
        .mtp_round(&[(a, i64::from(current), drafts.clone())], &[])
        .unwrap()
        .remove(0);
    assert_eq!(outcome.accepted, 2);
    assert_eq!(outcome.emitted, [drafts[0], drafts[1], 2]);
    assert_eq!(outcome.next_drafts.len(), 1);
    assert_eq!(backend.drafter().proposals(a.drafter).len(), 1);
    assert!(
        (backend.drafter().proposals(a.drafter)[0].drawn_prob() - 0.25).abs() < 1e-6,
        "expected drawn_prob == 0.25"
    );
    assert!(
        mock::calls().contains(&Operation::GraphLaunch),
        "3-row verify + drafter absorb should replay captured Split-V CUDA graphs"
    );

    // Next round verifies k = 1 (2 rows, a fresh shape) so rank 1 and drafter capture a new
    // bucket and visibly launch lm_topk_split_cuda + lm_topk_merge_cuda (no lm_argmax/lm_topk).
    queue_verify_argmax(backend.generator(), &[0; 2]);
    queue_topk(backend.generator(), &[quad, &[(3, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], quad]);
    mock::clear_launches();
    let outcome2 = backend
        .mtp_round(&[(a, 2, outcome.next_drafts.clone())], &[])
        .unwrap()
        .remove(0);
    assert_eq!(outcome2.accepted, 1);
    assert_eq!(outcome2.emitted, [outcome.next_drafts[0], 3]);
    assert_eq!(outcome2.next_drafts.len(), 1);
    let round_launches = head_launches();
    assert!(
        round_launches
            .iter()
            .any(|(name, _)| name == "lm_topk_split_cuda")
    );
    assert!(
        round_launches
            .iter()
            .any(|(name, _)| name == "lm_topk_merge_cuda")
    );
    assert!(
        round_launches
            .iter()
            .all(|(name, _)| name != "lm_argmax_kernel" && name != "lm_topk_kernel")
    );
    backend.release(a).unwrap();
}

#[test]
fn fast_ple_stage_async_prefetch_composes_with_adaptive_mtp_and_fast_draft_sampling() {
    use crate::ple::{MAX_PREFETCH_THREADS, PrefetchRequest};
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    use mtp::AdaptiveMtpConfig;

    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_dir = topk_cuda_kernels();

    let executor0 = load_range(
        ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            fast_ple_stage: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            topk_cuda_kernels: Some(topk_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        executor0
            .ple_pool()
            .expect("rank0 ple pool")
            .prefetch_threads(),
        MAX_PREFETCH_THREADS
    );
    let generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();

    let (glue_dir, records) = mtp_glue_directory_with(true);
    let mtp_pkg = mtp_package(&records);
    let drafter_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let host = drafter_opts.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(ctx1, &directory);
    let mut drafter_exec = load_range(ctx1, &mtp_pkg, &directory, &drafter_opts).unwrap();
    drafter_exec.install_shared_lm_head(shared).unwrap();
    let drafter = mtp::BatchedMtpDrafter::new(drafter_exec, host).unwrap();

    let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
        .unwrap()
        .with_draft_sampling(true)
        .with_adaptive_mtp(Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            ..AdaptiveMtpConfig::default()
        }))
        .unwrap();

    let a = backend.admit().unwrap();
    let sampling = Sampling {
        temperature: 1.0,
        seed: 7,
        ..Sampling::GREEDY
    };
    backend.set_sampling(a, sampling, 3).unwrap();
    let pair: &[(i32, f32)] = &[(4, 0.0), (5, 0.0)];
    queue_topk(backend.generator(), &[&[], &[], &[(6, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], &[], pair]);
    queue_drafter_topk(backend.drafter(), &[pair]);
    let (current, drafts) = backend
        .prefill_chunk_mtp(a, &[1, 2, 3], None, true)
        .unwrap();
    assert_eq!(current, 6);
    assert_eq!(drafts.len(), 2);

    // 1. BatchedMtpBackend::mtp_round with adaptive early-exit at k = 2 (pair -> 0.5 -> 0.25 < 0.35)
    //    must stream exact bonus + 2 sampled draft batches (3 total, NOT 5).
    backend
        .generator()
        .rank0_executor()
        .ple_pool()
        .unwrap()
        .take_prefetch_log();
    queue_verify_argmax(backend.generator(), &[0; 3]);
    queue_topk(backend.generator(), &[pair, pair, &[(2, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], &[], pair]);
    queue_drafter_topk(backend.drafter(), &[pair]);
    let outcome = backend
        .mtp_round(&[(a, i64::from(current), drafts.clone())], &[])
        .unwrap()
        .remove(0);
    assert_eq!(outcome.accepted, 2);
    assert_eq!(outcome.emitted, [drafts[0], drafts[1], 2]);
    assert_eq!(
        outcome.next_drafts.len(),
        2,
        "adaptive_mtp + fast_draft_sampling must still early-exit at k=2 with fast_ple_stage"
    );
    let post_ctx = backend.generator().rank0_ngram_context(a.target).unwrap();
    let log = backend
        .generator()
        .rank0_executor()
        .ple_pool()
        .unwrap()
        .take_prefetch_log();
    assert_eq!(
        log,
        vec![
            vec![PrefetchRequest {
                context: post_ctx.to_vec(),
                tokens: vec![2],
            }],
            vec![PrefetchRequest {
                context: generate::draft_token_context_2(post_ctx, 2, &outcome.next_drafts[..1])
                    .to_vec(),
                tokens: vec![i64::from(outcome.next_drafts[0])],
            }],
            vec![PrefetchRequest {
                context: generate::draft_token_context_2(post_ctx, 2, &outcome.next_drafts[..2])
                    .to_vec(),
                tokens: vec![i64::from(outcome.next_drafts[1])],
            }],
        ]
    );

    // 2. Round exiting at k = 1 (quad -> drawn_prob = 0.25 < 0.35) must stream exact 2 batches
    //    (bonus + 1 draft).
    let quad: &[(i32, f32)] = &[(4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0)];
    queue_verify_argmax(backend.generator(), &[0; 3]);
    queue_topk(backend.generator(), &[pair, pair, &[(3, 0.0)]]);
    queue_drafter_topk(backend.drafter(), &[&[], &[], quad]);
    let outcome2 = backend
        .mtp_round(&[(a, 2, outcome.next_drafts.clone())], &[])
        .unwrap()
        .remove(0);
    assert_eq!(outcome2.accepted, 2);
    assert_eq!(outcome2.next_drafts.len(), 1);
    let post_ctx2 = backend.generator().rank0_ngram_context(a.target).unwrap();
    let log2 = backend
        .generator()
        .rank0_executor()
        .ple_pool()
        .unwrap()
        .take_prefetch_log();
    assert_eq!(
        log2,
        vec![
            vec![PrefetchRequest {
                context: post_ctx2.to_vec(),
                tokens: vec![3],
            }],
            vec![PrefetchRequest {
                context: generate::draft_token_context_2(post_ctx2, 3, &outcome2.next_drafts[..1])
                    .to_vec(),
                tokens: vec![i64::from(outcome2.next_drafts[0])],
            }],
        ]
    );
    backend.release(a).unwrap();
}

fn topk_cuda_kernels_v3() -> Directory {
    let dir = Directory::new();
    let cubin = b"fake-topk-cuda-v3-cubin";
    let hash: String = crate::execution_package::sha256(cubin)
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    std::fs::write(dir.0.join("lm_topk_splitv.cubin"), cubin).unwrap();
    let manifest = serde_json::json!({
        "format": "sm80-cuda-kernels/v1",
        "target": { "backend": "cuda", "architecture": 80, "warp_size": 32 },
        "kernels": [
            {
                "name": "lm_topk_split_cuda",
                "entry_symbol": "lm_topk_split_cuda",
                "cubin": "lm_topk_splitv.cubin",
                "sha256": hash,
                "num_warps": 8,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "grid": "(64, M, 1)",
                "constexprs": { "TOPK": 64, "MAX_SPLITS": 64 },
                "arguments": [
                    { "name": "logits_ptr", "type": "*bf16" },
                    { "name": "part_keys_ptr", "type": "*u64" },
                    { "name": "part_nan_ptr", "type": "*i32" },
                    { "name": "V", "type": "i32" }
                ]
            },
            {
                "name": "lm_topk_merge_cuda",
                "entry_symbol": "lm_topk_merge_cuda",
                "cubin": "lm_topk_splitv.cubin",
                "sha256": hash,
                "num_warps": 8,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "grid": "(M, 1, 1)",
                "constexprs": { "TOPK": 64, "MAX_SPLITS": 64 },
                "arguments": [
                    { "name": "part_keys_ptr", "type": "*u64" },
                    { "name": "part_nan_ptr", "type": "*i32" },
                    { "name": "out_logits_ptr", "type": "*fp32" },
                    { "name": "out_ids_ptr", "type": "*i32" },
                    { "name": "out_argmax_ptr", "type": "*i32" },
                    { "name": "map_ptr", "type": "*i32" },
                    { "name": "splits", "type": "i32" },
                    { "name": "V", "type": "i32" },
                    { "name": "mapped", "type": "i32" }
                ]
            },
            {
                "name": "mtp_chain_step_link_cuda",
                "entry_symbol": "mtp_chain_step_link_cuda",
                "cubin": "lm_topk_splitv.cubin",
                "sha256": hash,
                "num_warps": 4,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "hidden_arguments": [],
                "grid": "(1, 1, 1)",
                "constexprs": { "TOPK": 64, "HIDDEN_SIZE": 2560, "HC_STREAMS": 4 },
                "arguments": [
                    { "name": "topk_vals_ptr", "type": "*fp32" },
                    { "name": "topk_ids_ptr", "type": "*i32" },
                    { "name": "argmax_id_ptr", "type": "*i32" },
                    { "name": "id_map_ptr", "type": "*i32" },
                    { "name": "uniform_u_ptr", "type": "*fp64" },
                    { "name": "sampling_params_ptr", "type": "*fp32" },
                    { "name": "vocab_to_local_ptr", "type": "*i32" },
                    { "name": "pre_normed_embed_ptr", "type": "*bf16" },
                    { "name": "attn_input_out_ptr", "type": "*bf16" },
                    { "name": "pending_injection_out_ptr", "type": "*bf16" },
                    { "name": "qsa_positions_ptr", "type": "*i32" },
                    { "name": "chain_tokens_out_ptr", "type": "*i32" },
                    { "name": "chain_topk_vals_out_ptr", "type": "*fp32" },
                    { "name": "chain_topk_ids_out_ptr", "type": "*i32" },
                    { "name": "chain_argmax_out_ptr", "type": "*i32" },
                    { "name": "step_idx", "type": "i32" },
                    { "name": "src_row", "type": "i32" },
                    { "name": "is_greedy", "type": "i32" },
                    { "name": "mapped", "type": "i32" },
                    { "name": "vocab_size", "type": "i32" },
                    { "name": "vocab_len", "type": "i32" },
                    { "name": "advance_step", "type": "i32" }
                ]
            }
        ]
    });
    std::fs::write(
        dir.0.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

/// Synthetic MTP glue directory with `vocab` rows (e.g. 128) so `DraftVocab::new(0..128)`
/// exercises the real `MtpGlue::normed_embed` pre-upload path on the mock.
fn mtp_glue_directory_vocab(vocab: usize) -> (Directory, Vec<String>) {
    let directory = Directory::new();
    let parts: [(&str, String, usize); 3] = [
        (
            EMBEDDING,
            format!("{vocab},{HIDDEN_SIZE}"),
            vocab * HIDDEN_SIZE * 2,
        ),
        (
            "mtp.pre_fc_norm_embedding.weight",
            format!("{HIDDEN_SIZE}"),
            HIDDEN_SIZE * 2,
        ),
        (
            "mtp.pre_fc_norm_hidden.weight",
            format!("{}", HC_STREAMS * HIDDEN_SIZE),
            HC_STREAMS * HIDDEN_SIZE * 2,
        ),
    ];
    let mut bytes = Vec::new();
    let mut extra = Vec::new();
    for (name, shape, len) in parts {
        let offset = bytes.len();
        bytes.resize(offset + len, 0);
        let one = 0x3F80u16.to_le_bytes();
        let part = &mut bytes[offset..];
        if name == EMBEDDING {
            for id in 0..vocab.min(HIDDEN_SIZE) {
                let at = (id * HIDDEN_SIZE + id) * 2;
                part[at..at + 2].copy_from_slice(&one);
            }
        } else {
            for value in part.as_chunks_mut::<2>().0 {
                value.copy_from_slice(&one);
            }
        }
        extra.push(format!(
            "host_tensor {name} bf16 {shape} row-major {MTP_GLUE_FILE} {offset} {len} {}",
            digest_hex(sha256(&bytes[offset..]).as_bytes())
        ));
        extra.push(format!("provenance {name} host-copy synthetic"));
    }
    std::fs::write(directory.0.join(MTP_GLUE_FILE), bytes).unwrap();
    (directory, extra)
}

/// Layer-48 MTP package with real `[2560, 2560]` BF16 FC weights so load-time
/// Marlin dense W8A16 quantization (`--mtp-fc-w8a16`) runs end-to-end on the mock.
fn mtp_package_with_fc_weights(glue_records: &[String]) -> Vec<u8> {
    let mut tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .filter(|spec| !spec.name.starts_with("linear_attn."))
        .chain(QSA_TENSOR_SPECS)
        .map(|spec| {
            (
                format!("layers.{MTP_LAYER}.{}", spec.name),
                spec.dtype,
                vec![1],
                vec![0; spec.dtype.byte_width() as usize],
            )
        })
        .collect();
    for spec in HEAD_TENSOR_SPECS
        .iter()
        .filter(|spec| spec.name != "lm_head.weight")
    {
        tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    for name in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"] {
        tensors.push((
            name.to_owned(),
            DType::Bf16,
            vec![HIDDEN_SIZE as u64, HIDDEN_SIZE as u64],
            vec![0; HIDDEN_SIZE * HIDDEN_SIZE * 2],
        ));
    }
    let mut extra = vec!["shape hybrid_decode 48 1 16 4".to_owned()];
    extra.extend(glue_records.iter().cloned());
    build_package(&tensors, &extra)
}

#[test]
fn wave_q24_mtp_fc_w8a16_validation_dispatch_and_vram_drop() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let package = mtp_package_with_fc_weights(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let dense_quant = marlin_dense_kernels_with_quantizer();
    let dense_legacy = marlin_dense_kernels();

    assert!(!ExecutorOptions::default().mtp_fc_w8a16);

    // 1. Validation: mtp_head + mtp_fc_w8a16 requires W8a16Backend::Marlin.
    let bad_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        mtp_fc_w8a16: true,
        ..ple_options(&package, &glue_dir)
    };
    assert!(matches!(
        load_range(&ctx, &package, &directory, &bad_opts),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--w8a16-backend marlin")
    ));

    // 2. Non-MTP rank ignores mtp_fc_w8a16 gracefully (0 B extra VRAM).
    let rank1_pkg = rank1_package();
    let base_r1 = load_range(
        &ctx,
        &rank1_pkg,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let ignored_r1 = load_range(
        &ctx,
        &rank1_pkg,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            mtp_fc_w8a16: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ignored_r1.footprint().weights, base_r1.footprint().weights);

    // 3. OFF vs ON on MTP drafter with Marlin dense: verify BF16 drop, VRAM savings, and dispatch.
    let base_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_quant.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        ..ple_options(&package, &glue_dir)
    };
    let host = base_opts.host_tensors.clone().expect("glue hosts");
    let mut off_exec = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    off_exec
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();
    assert!(off_exec.tensors.contains_key("mtp.fc_embedding.weight"));
    assert!(off_exec.tensors.contains_key("mtp.fc_hidden.weight"));
    assert!(
        !off_exec
            .tensors
            .contains_key("mtp.fc_embedding.sm80_w8a16_q.marlin")
    );

    mock::clear_launches();
    let mut on_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            mtp_fc_w8a16: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    let load_launches = mock::launches();
    assert!(
        load_launches
            .iter()
            .any(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS),
        "20-entry marlin_dense pack must run GPU quantizer on MTP FCs"
    );
    assert!(!on_exec.tensors.contains_key("mtp.fc_embedding.weight"));
    assert!(!on_exec.tensors.contains_key("mtp.fc_hidden.weight"));
    assert!(
        on_exec
            .tensors
            .contains_key("mtp.fc_embedding.sm80_w8a16_q.marlin")
    );
    assert!(
        on_exec
            .tensors
            .contains_key("mtp.fc_hidden.sm80_w8a16_q.marlin")
    );
    let expected_saved = 2
        * (HIDDEN_SIZE * HIDDEN_SIZE * 2 - marlin_dense::repacked_bytes(HIDDEN_SIZE, HIDDEN_SIZE));
    assert_eq!(
        off_exec.footprint().weights - on_exec.footprint().weights,
        expected_saved,
        "dropping BF16 fc_embedding/fc_hidden must save ~13 MiB"
    );

    on_exec
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();

    // Decode (M=1 -> fc_embedding M=1, fc_hidden M=4) AND prefill absorb (M=20 -> M=20 / M=80)
    // both dispatch through Marlin dense W8A16 without BF16 originals!
    let mut on_drafter = super::mtp::BatchedMtpDrafter::new(on_exec, host.clone()).unwrap();
    let req = on_drafter.admit().unwrap();
    let multi1 = vec![0u16; HC_WIDTH];
    mock::clear_launches();
    on_drafter.absorb(req, &[1], &multi1).unwrap();
    let decode_launches = mock::launches();
    let marlin_fc_decode: Vec<_> = decode_launches
        .iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert!(
        marlin_fc_decode.len() >= 2,
        "expected fc_embedding and fc_hidden to dispatch marlin_dense at M=1/4, got {marlin_fc_decode:?}"
    );

    let multi20 = vec![0u16; 20 * HC_WIDTH];
    let ids20: Vec<i64> = (0..20).map(|i| i % 8).collect();
    mock::clear_launches();
    on_drafter.absorb(req, &ids20, &multi20).unwrap();
    let prefill_launches = mock::launches();
    assert!(
        prefill_launches
            .iter()
            .any(|l| l.name.starts_with("marlin_dense_u8_m32_")
                || l.name.starts_with("marlin_dense_u8_m64_")),
        "expected larger-M prefill absorb fc_hidden (M=80) to dispatch wide Marlin tiles"
    );

    // 4. Legacy 19-entry marlin_dense pack (no GPU quantizer) falls back cleanly to host quantization.
    let legacy_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            mtp_fc_w8a16: true,
            marlin_dense_kernels: Some(dense_legacy.0.clone()),
            ..base_opts
        },
    )
    .unwrap();
    assert!(!legacy_exec.tensors.contains_key("mtp.fc_embedding.weight"));
    assert!(
        legacy_exec
            .tensors
            .contains_key("mtp.fc_hidden.sm80_w8a16_q.marlin")
    );
}

#[test]
fn wave_d8_mtp_fc_overlap_validation_disjoint_workspace_and_streams() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let package = mtp_package_with_fc_weights(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let dense_d8 = marlin_dense_kernels_with_sk4_decode();
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);

    assert!(!ExecutorOptions::default().marlin_dense_sk4_decode);
    assert!(!ExecutorOptions::default().mtp_fc_overlap);

    // 1. Validation: sk4 requires W8a16Backend::Marlin; mtp_fc_overlap requires mtp_fc_w8a16 + moe_zero_copy_overlap.
    let base_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_d8.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        router_cuda_kernels: Some(router_pack.0.clone()),
        ..ple_options(&package, &glue_dir)
    };
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                w8a16_backend: W8a16Backend::Triton,
                marlin_dense_sk4_decode: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-sk4-decode")
    ));
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                mtp_fc_overlap: true,
                moe_zero_copy_overlap: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--mtp-fc-w8a16")
    ));
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                mtp_fc_w8a16: true,
                mtp_fc_overlap: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--moe-zero-copy-overlap")
    ));

    // 2. VRAM accounting: sk4 adds 0 B; mtp_fc_overlap adds only aux_workspace_bytes (<400 KiB) on drafter.
    let serial_opts = ExecutorOptions {
        mtp_fc_w8a16: true,
        moe_zero_copy_overlap: true,
        marlin_dense_sk4_decode: false,
        mtp_fc_overlap: false,
        ..base_opts.clone()
    };
    let serial_exec = load_range(&ctx, &package, &directory, &serial_opts).unwrap();
    let sk4_only_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_sk4_decode: true,
            ..serial_opts.clone()
        },
    )
    .unwrap();
    assert_eq!(
        sk4_only_exec.footprint().step_scratch,
        serial_exec.footprint().step_scratch,
        "--marlin-dense-sk4-decode must add 0 B scratch VRAM"
    );

    let mut overlap_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_sk4_decode: true,
            mtp_fc_overlap: true,
            ..serial_opts
        },
    )
    .unwrap();
    assert_eq!(
        overlap_exec.footprint().step_scratch - sk4_only_exec.footprint().step_scratch,
        marlin_dense::MarlinDenseBackend::aux_workspace_bytes(74),
        "--mtp-fc-overlap must add only the dedicated secondary Marlin aux workspace"
    );
    let main_stream = overlap_exec.stream.raw_handle();
    let aux = overlap_exec.moe_aux.as_ref().expect("moe_aux present");
    let aux_stream = aux.stream.raw_handle();
    let fork_event = aux.fork_event.raw_handle();
    let join_event = aux.join_event.raw_handle();
    assert_ne!(main_stream, aux_stream);

    overlap_exec
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();

    // 3. Decode step (tokens=1 -> fc_embedding M=1 on main stream, fc_hidden M=4 on aux stream):
    // both dispatch sk4 (160 CTAs) on DISTINCT streams with DISJOINT c_tmp and locks pointers (zero race!).
    let host = base_opts.host_tensors.clone().expect("glue hosts");
    let mut drafter = super::mtp::BatchedMtpDrafter::new(overlap_exec, host).unwrap();
    let req = drafter.admit().unwrap();
    let multi1 = vec![0u16; HC_WIDTH];
    mock::clear_launches();
    mock::clear_stream_log();
    drafter.absorb(req, &[1], &multi1).unwrap();
    let decode_launches = mock::launches();
    let decode_streams = mock::launch_streams();
    let sk4_launches: Vec<_> = decode_launches
        .iter()
        .zip(decode_streams.iter())
        .filter(|(l, _)| l.name == marlin_dense::SK4_DECODE_GEMM_NAME)
        .collect();
    assert!(
        sk4_launches.len() >= 2,
        "expected fc_embedding and fc_hidden to dispatch sk4, got {sk4_launches:?}"
    );
    let (fc_embed, (_, fc_embed_stream)) = sk4_launches[0];
    let (fc_hidden, (_, fc_hidden_stream)) = sk4_launches[1];
    assert_eq!(fc_embed.grid, [160, 1, 1]);
    assert_eq!(fc_hidden.grid, [160, 1, 1]);
    assert_eq!(fc_embed.arguments[9], 1); // prob_m = 1
    assert_eq!(fc_hidden.arguments[9], 4); // prob_m = 4
    assert_eq!(
        *fc_embed_stream, main_stream,
        "fc_embedding must run on main_stream"
    );
    assert_eq!(
        *fc_hidden_stream, aux_stream,
        "fc_hidden must run concurrently on aux_stream"
    );
    assert_ne!(
        fc_embed.arguments[3], fc_hidden.arguments[3],
        "concurrent Marlin FC GEMMs must use disjoint C_tmp buffers (zero race)"
    );
    assert_ne!(
        fc_embed.arguments[13], fc_hidden.arguments[13],
        "concurrent Marlin FC GEMMs must use disjoint locks buffers (zero race)"
    );
    let log = mock::stream_log();
    let fork_record = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Record {
                stream: main_stream,
                event: fork_event,
            }
        })
        .expect("fork record on main_stream");
    let fork_wait = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Wait {
                stream: aux_stream,
                event: fork_event,
            }
        })
        .expect("fork wait on aux_stream");
    let join_record = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Record {
                stream: aux_stream,
                event: join_event,
            }
        })
        .expect("join record on aux_stream");
    let join_wait = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Wait {
                stream: main_stream,
                event: join_event,
            }
        })
        .expect("join wait on main_stream");
    assert!(fork_record < fork_wait);
    assert!(fork_wait < join_record);
    assert!(join_record < join_wait);

    // 4. Prefill absorb (tokens=20 -> fc_hidden M=80 > 32) falls back to serial main stream cleanly.
    let multi20 = vec![0u16; 20 * HC_WIDTH];
    let ids20: Vec<i64> = (0..20).map(|i| i % 8).collect();
    mock::clear_launches();
    drafter.absorb(req, &ids20, &multi20).unwrap();
    let prefill_streams: Vec<_> = mock::launch_streams()
        .into_iter()
        .filter(|(name, _)| name.starts_with("marlin_dense_u8_"))
        .collect();
    assert!(prefill_streams.len() >= 3);
    assert_eq!(
        prefill_streams[0].1, main_stream,
        "prefill absorb fc_embedding must stay on main_stream"
    );
    assert_eq!(
        prefill_streams[1].1, main_stream,
        "prefill absorb fc_hidden M > 32 must stay serial on main_stream"
    );
}

#[test]
fn wave_q24_mtp_single_graph_validation_and_legacy_pack_rejection() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v2 = topk_cuda_kernels();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    assert!(!ExecutorOptions::default().mtp_single_graph);

    let valid_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: true,
        ..ple_options(&package, &glue_dir)
    };

    // Missing prerequisites fail cleanly.
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                cuda_graph: false,
                ..valid_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--cuda-graph")
    ));
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                fast_draft_sampling: false,
                topk_cuda_kernels: None,
                ..valid_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--fast-draft-sampling")
    ));
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                draft_vocab: None,
                ..valid_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--draft-vocab")
    ));

    // Legacy 2-entry topk_cuda pack works when mtp_single_graph = false, rejected when true.
    let legacy_off = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            topk_cuda_kernels: Some(topk_v2.0.clone()),
            mtp_single_graph: false,
            ..valid_opts.clone()
        },
    )
    .unwrap();
    assert!(!legacy_off.mtp_single_graph_active());
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                topk_cuda_kernels: Some(topk_v2.0.clone()),
                mtp_single_graph: true,
                ..valid_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("mtp_chain_step_link_cuda")
    ));

    // 3-entry topk_cuda pack loads cleanly and budgets exact MtpSingleGraphState::device_bytes.
    let single_on = load_range(&ctx, &package, &directory, &valid_opts).unwrap();
    assert!(single_on.mtp_single_graph_active());
    assert_eq!(
        single_on.footprint().weights - legacy_off.footprint().weights,
        MtpSingleGraphState::device_bytes(vocab.len())
    );
}

#[test]
fn wave_q24_mtp_single_graph_chain_execution_and_rewind_parity() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: true,
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();
    assert!(drafter.single_graph_active());

    let slot = drafter.admit().unwrap();
    // Seed base_position = 10 via initial prompt absorb (11 tokens).
    let init_ids: Vec<i64> = (0..11).collect();
    let init_multi = vec![0u16; 11 * HC_WIDTH];
    drafter.absorb(slot, &init_ids, &init_multi).unwrap();
    assert_eq!(drafter.base_position(slot), 10);

    // 1. Greedy single-graph round 1 (captures absorb graph + chain graph).
    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };
    let accepted = super::mtp::Accepted {
        count: 1,
        bonus: 22,
        emitted: vec![11, 22],
    };
    let prev_drafts = [11, 12, 13, 14];
    queue_chain_tokens(&drafter, &[30, 31, 32, 33]);
    mock::clear_launches();
    let mut hooked: Vec<Vec<i32>> = Vec::new();
    let round1 = drafter
        .draft_next_round_with_hook(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
            &mut |_, ds| hooked.push(ds.to_vec()),
        )
        .unwrap();
    assert_eq!(round1, vec![vec![30, 31, 32, 33]]);
    assert_eq!(
        hooked,
        vec![
            vec![30],
            vec![30, 31],
            vec![30, 31, 32],
            vec![30, 31, 32, 33],
        ],
        "single-graph on_draft must emit every growing prefix for async PLE prefetch"
    );
    // base_position advanced by 2 (10 -> 12); committed_position = 12 + (4 - 1) = 15.
    assert_eq!(drafter.base_position(slot), 12);
    assert_eq!(drafter.committed_position(slot).unwrap(), 15);
    let link_launches: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name == topk_cuda::CHAIN_LINK_KERNEL)
        .collect();
    // 4 eager launches + 4 capture launches = 8 launches; inspect first 4 eager launches.
    assert!(
        link_launches.len() >= 4,
        "got {} link launches",
        link_launches.len()
    );
    for (s, (exp_src, exp_adv)) in [(1u64, 1u64), (0, 1), (0, 1), (0, 0)]
        .into_iter()
        .enumerate()
    {
        let args = &link_launches[s].arguments;
        assert_eq!(args[15], s as u64, "step_idx mismatch at step {s}");
        assert_eq!(args[16], exp_src, "src_row mismatch at step {s}");
        assert_eq!(args[17], 1, "is_greedy must be 1");
        assert_eq!(args[21], exp_adv, "advance_step mismatch at step {s}");
    }

    // 2. Greedy single-graph round 2 (same absorb_rows = 2): replays BOTH graphs with ONE sync!
    queue_chain_tokens(&drafter, &[40, 41, 42, 43]);
    mock::clear_calls();
    mock::clear_launches();
    let round2 = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(round2, vec![vec![40, 41, 42, 43]]);
    assert_eq!(drafter.base_position(slot), 14);
    assert_eq!(drafter.committed_position(slot).unwrap(), 17);
    let ops = mock::calls();
    let graph_launches = ops
        .iter()
        .filter(|op| **op == Operation::GraphLaunch)
        .count();
    let syncs = ops
        .iter()
        .filter(|op| **op == Operation::EventSynchronize)
        .count();
    let d2h = ops
        .iter()
        .filter(|op| **op == Operation::CopyDeviceToHost)
        .count();
    assert_eq!(
        graph_launches, 2,
        "expected absorb graph + chain graph replay"
    );
    assert_eq!(syncs, 1, "single-graph MTP round must do exactly ONE sync");
    assert_eq!(
        d2h, 1,
        "greedy single-graph round downloads only chain_tokens_out"
    );

    // 3. Sampled (--draft-sampling) + --adaptive-mtp truncation parity!
    let sampling = Sampling {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
        seed: 77,
        ..Sampling::GREEDY
    };
    drafter.set_sampling(slot, sampling).unwrap();
    drafter
        .set_adaptive_mtp(Some(super::mtp::AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            ..super::mtp::AdaptiveMtpConfig::default()
        }))
        .unwrap();

    let queue_chain_sampled =
        |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32], rows: &[&[(i32, f32)]]| {
            let sg = d.executor().mtp_single_graph.as_ref().unwrap();
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut vals_bytes = Vec::new();
            let mut ids_bytes = Vec::new();
            for row in rows {
                for idx in 0..TOP_K_MAX {
                    let (id, logit) = row.get(idx).copied().unwrap_or((0, f32::NEG_INFINITY));
                    vals_bytes.extend(logit.to_le_bytes());
                    ids_bytes.extend(id.to_le_bytes());
                }
            }
            mock::queue_download_contents(sg.chain_tokens_out.address(), tok_bytes);
            mock::queue_download_contents(sg.chain_topk_vals_out.address(), vals_bytes);
            mock::queue_download_contents(sg.chain_topk_ids_out.address(), ids_bytes);
        };

    // Row 0: p = 0.5 (cum = 0.5 >= 0.35 -> keep); Row 1: p = 0.5 (cum = 0.25 < 0.35 -> stop at 2!)
    let pair: &[(i32, f32)] = &[(50, 0.0), (51, 0.0)];
    let pair2: &[(i32, f32)] = &[(52, 0.0), (53, 0.0)];
    queue_chain_sampled(&drafter, &[50, 52, 50, 52], &[pair, pair2, pair, pair2]);
    let mut adaptive_hooked: Vec<Vec<i32>> = Vec::new();
    let sampled1 = drafter
        .draft_next_round_with_hook(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
            &mut |_, ds| adaptive_hooked.push(ds.to_vec()),
        )
        .unwrap();
    assert_eq!(
        sampled1,
        vec![vec![50, 52]],
        "adaptive MTP should truncate to 2 drafts"
    );
    assert_eq!(
        adaptive_hooked,
        vec![vec![50], vec![50, 52]],
        "adaptive truncated round must emit growing prefixes up to truncated length"
    );
    let props = drafter.take_proposals(slot);
    assert_eq!(props.len(), 2);
    // new_base_pos = 14 + 2 = 16 -> draft positions are 18 and 19!
    assert_eq!(props[0].position, 18);
    assert_eq!(props[0].token, 50);
    assert_eq!(props[1].position, 19);
    assert_eq!(props[1].token, 52);

    // Second sampled round replays with ONE sync, 3 D2H copies (no dead host_argmax_out),
    // and rewind works after truncated adaptive round!
    queue_chain_sampled(&drafter, &[51, 53, 51, 53], &[pair, pair2, pair, pair2]);
    mock::clear_calls();
    let sampled2 = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(sampled2, vec![vec![51, 53]]);
    let ops_s = mock::calls();
    assert_eq!(
        ops_s
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        1,
        "sampled single-graph replay must do exactly ONE sync"
    );
    assert_eq!(
        ops_s
            .iter()
            .filter(|op| **op == Operation::GraphLaunch)
            .count(),
        2,
        "sampled single-graph replay must launch absorb + chain graphs"
    );
    assert_eq!(
        ops_s
            .iter()
            .filter(|op| **op == Operation::CopyDeviceToHost)
            .count(),
        3,
        "sampled single-graph replay downloads only chain_tokens_out + topk vals/ids (no unused host_argmax_out)"
    );

    // 3b. Sampled single-graph with --adaptive-mtp-min-batch 2:
    //     batch == 1 does NOT apply adaptive truncation, returning ALL 4 drafts and 4 proposals!
    drafter
        .set_adaptive_mtp(Some(super::mtp::AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            min_batch: 2,
        }))
        .unwrap();
    queue_chain_sampled(&drafter, &[50, 52, 50, 52], &[pair, pair2, pair, pair2]);
    let mut mb2_hooked: Vec<Vec<i32>> = Vec::new();
    let sampled_mb2 = drafter
        .draft_next_round_with_hook(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
            &mut |_, ds| mb2_hooked.push(ds.to_vec()),
        )
        .unwrap();
    assert_eq!(
        sampled_mb2,
        vec![vec![50, 52, 50, 52]],
        "single-graph batch==1 with min_batch=2 must keep all 4 drafts despite low confidence"
    );
    assert_eq!(
        mb2_hooked,
        vec![
            vec![50],
            vec![50, 52],
            vec![50, 52, 50],
            vec![50, 52, 50, 52],
        ]
    );
    assert_eq!(drafter.take_proposals(slot).len(), 4);

    // 4. QSA bucket boundary fallback: position crossing visible_blocks == BLOCK_TOPK (2051)
    //    must cleanly fall back to step-by-step without failing.
    let slot_boundary = drafter.admit().unwrap();
    drafter.set_adaptive_mtp(None).unwrap();
    // Advance base_position directly to 2048 via prompt absorb in chunks (max_step_tokens=80).
    let chunk80_ids: Vec<i64> = vec![1; 80];
    let chunk80_multi = vec![0u16; 80 * HC_WIDTH];
    for _ in 0..25 {
        drafter
            .absorb(slot_boundary, &chunk80_ids, &chunk80_multi)
            .unwrap();
    }
    let rem = vec![1i64; 49];
    let rem_multi = vec![0u16; 49 * HC_WIDTH];
    drafter.absorb(slot_boundary, &rem, &rem_multi).unwrap();
    assert_eq!(drafter.base_position(slot_boundary), 2048);
    // Next round with absorb_rows = 2 -> new_base_pos = 2050, chain positions 2051..=2053:
    // visible_blocks(2051) = 513 > 512 while if base=2047 -> new_base=2049, chain 2050..=2052
    // straddles 2050 (visible=512, scores=0) vs 2051 (visible=513, scores>0)!
    let slot_straddle = drafter.admit().unwrap();
    for _ in 0..25 {
        drafter
            .absorb(slot_straddle, &chunk80_ids, &chunk80_multi)
            .unwrap();
    }
    drafter
        .absorb(slot_straddle, &vec![1i64; 48], &vec![0u16; 48 * HC_WIDTH])
        .unwrap();
    assert_eq!(drafter.base_position(slot_straddle), 2047);
    mock::clear_launches();
    let fallback_drafts = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_straddle,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(fallback_drafts[0].len(), 4);
    assert!(
        mock::launches()
            .iter()
            .all(|l| l.name != topk_cuda::CHAIN_LINK_KERNEL),
        "straddling QSA score-bucket boundary must cleanly fall back to step-by-step"
    );
    assert_eq!(drafter.base_position(slot_straddle), 2049);
    assert_eq!(drafter.committed_position(slot_straddle).unwrap(), 2052);
}

#[test]
fn wave_q24_mtp_single_graph_multi_request_sampled_replay_reuses_graph() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: true,
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();

    let req_a = drafter.admit().unwrap();
    let req_b = drafter.admit().unwrap();
    let init_ids: Vec<i64> = (0..11).collect();
    let init_multi = vec![0u16; 11 * HC_WIDTH];
    drafter.absorb(req_a, &init_ids, &init_multi).unwrap();
    drafter.absorb(req_b, &init_ids, &init_multi).unwrap();
    assert_eq!(drafter.base_position(req_a), 10);
    assert_eq!(drafter.base_position(req_b), 10);

    let sampling_a = Sampling {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
        seed: 77,
        ..Sampling::GREEDY
    };
    let sampling_b = Sampling {
        temperature: 1.25,
        top_p: 0.8,
        top_k: 45,
        seed: 999,
        ..Sampling::GREEDY
    };
    drafter.set_sampling(req_a, sampling_a).unwrap();
    drafter.set_sampling(req_b, sampling_b).unwrap();

    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let accepted = super::mtp::Accepted {
        count: 1,
        bonus: 22,
        emitted: vec![11, 22],
    };
    let prev_drafts = [11, 12, 13, 14];
    let queue_sampled =
        |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32], rows: &[&[(i32, f32)]]| {
            let sg = d.executor().mtp_single_graph.as_ref().unwrap();
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut vals_bytes = Vec::new();
            let mut ids_bytes = Vec::new();
            for row in rows {
                for idx in 0..TOP_K_MAX {
                    let (id, logit) = row.get(idx).copied().unwrap_or((0, f32::NEG_INFINITY));
                    vals_bytes.extend(logit.to_le_bytes());
                    ids_bytes.extend(id.to_le_bytes());
                }
            }
            mock::queue_download_contents(sg.chain_tokens_out.address(), tok_bytes);
            mock::queue_download_contents(sg.chain_topk_vals_out.address(), vals_bytes);
            mock::queue_download_contents(sg.chain_topk_ids_out.address(), ids_bytes);
        };

    let cand_a: &[(i32, f32)] = &[(50, 1.0), (51, 0.5)];
    let cand_b: &[(i32, f32)] = &[(60, 1.0), (61, 0.5)];

    // Request A captures the sampled MtpChainGraphKey (graph count becomes 1).
    queue_sampled(&drafter, &[50, 50, 51, 50], &[cand_a; 4]);
    let out_a = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: req_a,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(out_a, vec![vec![50, 50, 51, 50]]);
    assert_eq!(
        drafter.executor().mtp_chain_graphs.len(),
        1,
        "first sampled request captures exactly one MtpChainGraphKey"
    );
    {
        let sg = drafter.executor().mtp_single_graph.as_ref().unwrap();
        assert_eq!(
            &sg.staged_sampling_params.as_slice().unwrap()[..3],
            &[0.7_f32, 0.9_f32, 20.0_f32]
        );
        let expected_u_a: Vec<f64> = (0..4)
            .map(|s| sample::uniform(77, (12 + 2 + s) as u64, sample::Stream::Draft))
            .collect();
        assert_eq!(&sg.staged_uniform_u.as_slice().unwrap()[..4], &expected_u_a);
    }

    // Request B changes (temperature, top_p, top_k, seed): updates sampling_params / uniform_u
    // in place and replays the SAME captured MtpChainGraphKey with 0 recaptures!
    queue_sampled(&drafter, &[60, 61, 60, 61], &[cand_b; 4]);
    mock::clear_calls();
    mock::clear_launches();
    let out_b = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: req_b,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(out_b, vec![vec![60, 61, 60, 61]]);
    assert_eq!(
        drafter.executor().mtp_chain_graphs.len(),
        1,
        "changing sampling params between requests must reuse the captured chain graph (no recapture)"
    );
    let ops = mock::calls();
    assert_eq!(
        ops.iter()
            .filter(|op| **op == Operation::StreamBeginCapture)
            .count(),
        0,
        "second sampled request must not trigger graph capture"
    );
    assert_eq!(
        ops.iter()
            .filter(|op| **op == Operation::GraphLaunch)
            .count(),
        2,
        "second sampled request replays absorb + chain graphs"
    );
    assert_eq!(
        ops.iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        1
    );
    assert_eq!(
        ops.iter()
            .filter(|op| **op == Operation::CopyDeviceToHost)
            .count(),
        3
    );
    {
        let sg = drafter.executor().mtp_single_graph.as_ref().unwrap();
        assert_eq!(
            &sg.staged_sampling_params.as_slice().unwrap()[..3],
            &[1.25_f32, 0.8_f32, 45.0_f32],
            "sampling_params must update for request B"
        );
        let expected_u_b: Vec<f64> = (0..4)
            .map(|s| sample::uniform(999, (12 + 2 + s) as u64, sample::Stream::Draft))
            .collect();
        assert_eq!(
            &sg.staged_uniform_u.as_slice().unwrap()[..4],
            &expected_u_b,
            "uniform_u must update for request B's seed"
        );
    }
    let props_b = drafter.take_proposals(req_b);
    assert_eq!(props_b.len(), 4);
    assert_eq!(props_b[0].position, 14);
    assert_eq!(props_b[0].token, 60);
    assert_eq!(props_b[1].token, 61);
}

#[test]
fn wave_q24_non_batched_mtp_drafter_does_not_enable_single_graph_or_waste_vram() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let non_batched_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: false,
        ..ple_options(&package, &glue_dir)
    };
    let host = non_batched_opts.host_tensors.clone().expect("glue hosts");
    let non_batched_exec = load_range(&ctx, &package, &directory, &non_batched_opts).unwrap();
    let non_batched_weights = non_batched_exec.footprint().weights;
    assert!(non_batched_exec.mtp_single_graph.is_none());
    assert!(!non_batched_exec.mtp_single_graph_active());
    let non_batched_drafter = super::mtp::MtpDrafter::new(non_batched_exec, host.clone()).unwrap();
    assert!(!non_batched_drafter.single_graph_active());

    // Even before `.into_batched()`, MtpDrafter itself never runs single-graph replay
    // (`single_graph_active() == false`); only BatchedMtpDrafter activates it.
    let batched_opts = ExecutorOptions {
        mtp_single_graph: true,
        ..non_batched_opts
    };
    let batched_exec = load_range(&ctx, &package, &directory, &batched_opts).unwrap();
    assert_eq!(
        batched_exec.footprint().weights - non_batched_weights,
        MtpSingleGraphState::device_bytes(vocab.len()),
        "non-batched path must avoid allocating MtpSingleGraphState"
    );
    let pre_batched = super::mtp::MtpDrafter::new(batched_exec, host).unwrap();
    assert!(
        !pre_batched.single_graph_active(),
        "MtpDrafter never executes single-graph replay"
    );
    let batched = pre_batched.into_batched().unwrap();
    assert!(
        batched.single_graph_active(),
        "BatchedMtpDrafter exposes single-graph replay when loaded via batched path"
    );
}

#[test]
fn wave_q24_q27_mtp_single_graph_k8_absorb_ring_skip_and_qsa_prep_overlap() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let k8_layer0 = kernels_with_k8();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    // Build a QSA kernel directory where `qsa_index_prep`'s `prefill` (`WRITE_RING = False`)
    // variant has a distinct mock entry symbol so we directly observe which variant ran.
    let qsa = {
        let dir = Directory::new();
        let mut manifest: serde_json::Value = serde_json::from_str(QSA_MANIFEST).unwrap();
        let kernels = manifest["kernels"].as_array_mut().unwrap();
        for spec in kernels.iter_mut() {
            let name = spec["name"].as_str().unwrap().to_owned();
            let cubin = spec["cubin"].as_str().unwrap().to_owned();
            let image = format!("mock qsa cubin for {cubin}");
            spec["sha256"] = serde_json::json!(digest_hex(sha256(image.as_bytes()).as_bytes()));
            std::fs::write(dir.0.join(&cubin), &image).unwrap();
            if let Some(variants) = spec.get_mut("variants").and_then(|v| v.as_array_mut()) {
                for variant in variants.iter_mut() {
                    if name == "qsa_index_prep" && variant["name"].as_str() == Some("prefill") {
                        variant["entry_symbol"] =
                            serde_json::json!("qsa_index_prep_prefill_kernel");
                    }
                    let vcubin = variant["cubin"].as_str().unwrap().to_owned();
                    let vimage = format!("mock qsa cubin for {vcubin}");
                    variant["sha256"] =
                        serde_json::json!(digest_hex(sha256(vimage.as_bytes()).as_bytes()));
                    std::fs::write(dir.0.join(&vcubin), &vimage).unwrap();
                }
            }
        }
        std::fs::write(
            dir.0.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        dir
    };

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab),
        cuda_graph: true,
        qsa_prep_overlap: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: true,
        max_decode_tokens: Some(8),
        max_context: Some(256),
        slots: Some(2),
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &k8_layer0, &opts).unwrap();
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();
    assert!(drafter.single_graph_active());
    assert_eq!(drafter.max_decode_tokens(), 8);
    assert_eq!(drafter.max_drafts(), 7);

    let main_stream = drafter.executor().stream.raw_handle() as usize;
    let aux_stream = drafter
        .executor()
        .moe_aux
        .as_ref()
        .expect("qsa_prep_overlap must allocate moe_aux")
        .stream
        .raw_handle() as usize;
    assert_ne!(main_stream, aux_stream);

    let (ring_snap_base, ring_base, ring_bytes) = {
        let caches = drafter
            .executor()
            .states
            .iter()
            .find_map(LayerPools::qsa)
            .expect("MTP drafter has QSA layer 48");
        let snap = caches
            .ring_snapshots
            .as_ref()
            .expect("k8 QSA ring snapshots allocated");
        (
            snap.raw_address(),
            caches.ring.raw_address(),
            (drafter.executor().slots.len() * qsa::RING * qsa::INDEX_DIM * size_of::<u16>()) as u64,
        )
    };

    let slot = drafter.admit().unwrap();
    let slot_idx = slot.slot_index();
    let init_ids: Vec<i64> = (0..11).collect();
    let init_multi = vec![0u16; 11 * HC_WIDTH];
    drafter.absorb(slot, &init_ids, &init_multi).unwrap();
    assert_eq!(drafter.base_position(slot), 10);

    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 8,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };

    // Cover absorb_rows in {6, 7, 8} across all 4 `old_base_pos % 4` residues and
    // specifically test `new_base_pos % 4 == 2` rewind after a 7-draft chain!
    let cases = [
        (10i64, 8usize), // old%4==2, new=18 (new%4==2!)
        (11i64, 7usize), // old%4==3, new=18 (new%4==2!)
        (12i64, 6usize), // old%4==0, new=18 (new%4==2!)
        (13i64, 6usize), // old%4==1, new=19 (new%4==3)
        (14i64, 7usize), // old%4==2, new=21 (new%4==1)
        (15i64, 8usize), // old%4==3, new=23 (new%4==3)
    ];
    let elem_bytes = size_of::<u16>();
    let mut seen_absorb_rows = std::collections::HashSet::new();

    for (old_base_pos, absorb_rows) in cases {
        let new_base_pos = old_base_pos + absorb_rows as i64;
        // Position slot at `old_base_pos` with a clean ring state before the round.
        drafter.set_base_position_for_test(slot, old_base_pos);
        // Minor #1 defensive reset check: leave `qsa_skip_ring_write = true` before entry;
        // `step_mtp_absorb_and_chain_single_graph` MUST reset it to `false` for absorb!
        drafter.executor_mut().set_qsa_skip_ring_write(true);
        let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
        let accepted = super::mtp::Accepted {
            count: absorb_rows - 1,
            bonus: *emitted.last().unwrap(),
            emitted,
        };
        let prev_drafts = [10, 11, 12, 13, 14, 15, 16];
        let expected_drafts = [30, 31, 32, 33, 34, 35, 36];
        queue_chain_tokens(&drafter, &expected_drafts);
        mock::clear_launches();
        mock::clear_device_copies();
        mock::clear_calls();

        let first_capture = seen_absorb_rows.insert(absorb_rows);
        let drafts = drafter
            .draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                7,
            )
            .unwrap();
        assert_eq!(drafts, vec![expected_drafts.to_vec()]);
        assert_eq!(drafter.base_position(slot), new_base_pos);
        assert_eq!(drafter.committed_position(slot).unwrap(), new_base_pos + 6);
        assert_eq!(
            drafter.executor().slots[slot_idx].qsa_ring_max_written,
            new_base_pos + 5,
            "7-draft chain step 6 must not advance qsa_ring_max_written past new_base_pos + 5"
        );

        // Verify async `ring_snapshots -> ring` D2D copy offsets for the committed open group.
        let ring_copies: Vec<(u64, u64, usize)> = mock::device_copies()
            .into_iter()
            .filter(|c| c.destination >= ring_base && c.destination < ring_base + ring_bytes)
            .map(|c| {
                (
                    c.source - ring_snap_base,
                    c.destination - ring_base,
                    c.bytes,
                )
            })
            .collect();
        let first_pos = (old_base_pos + 1) as usize;
        let accepted_idx = absorb_rows - 1;
        let last_pos = first_pos + accepted_idx;
        let rem = (last_pos + 1) % qsa::COMPRESS_RATIO;
        let expected_copies: Vec<(u64, u64, usize)> = if rem > 0 {
            let start_k = (accepted_idx + 1).saturating_sub(rem);
            (start_k..=accepted_idx)
                .map(|k| {
                    let pos = first_pos + k;
                    let src_off = ((slot_idx * drafter.executor().decode_slot_stride + k)
                        * qsa::INDEX_DIM
                        * elem_bytes) as u64;
                    let dst_off = ((slot_idx * qsa::RING + (pos % qsa::RING))
                        * qsa::INDEX_DIM
                        * elem_bytes) as u64;
                    (src_off, dst_off, qsa::INDEX_DIM * elem_bytes)
                })
                .collect()
        } else {
            Vec::new()
        };
        assert_eq!(
            ring_copies,
            expected_copies,
            "single-graph k8 ring_snapshots -> ring D2D copy mismatch for old_base_pos={old_base_pos} (mod 4={}), absorb_rows={absorb_rows}",
            old_base_pos % 4
        );

        if first_capture {
            // Inspect eager + capture launches (2x per graph: 1 eager + 1 capture) to verify
            // Blocker #1 (`qsa_prep_overlap = true` must NOT bypass `qsa_extended_ring` or
            // `qsa_skip_ring_write`) AND Minor #1 (absorb ran `qsa_ring_snapshot_k8`).
            let launch_streams = mock::launch_streams();
            let first_link_pos = launch_streams
                .iter()
                .position(|(name, _)| name == topk_cuda::CHAIN_LINK_KERNEL)
                .expect("chain link kernel launched");
            let absorb_launches = &launch_streams[..first_link_pos];
            let chain_launches = &launch_streams[first_link_pos..];

            // Absorb (T = 6..=8): must launch `qsa_index_prep_prefill_kernel` on `main_stream`
            // (never overlapped on `aux_stream`) AND `qsa_ring_snapshot_kernel` on `main_stream`.
            let absorb_preps: Vec<_> = absorb_launches
                .iter()
                .filter(|(n, _)| {
                    n == "qsa_index_prep_kernel" || n == "qsa_index_prep_prefill_kernel"
                })
                .collect();
            assert!(
                !absorb_preps.is_empty(),
                "absorb must launch qsa_index_prep"
            );
            assert!(
                absorb_preps
                    .iter()
                    .all(|(n, s)| n == "qsa_index_prep_prefill_kernel" && *s == main_stream),
                "absorb T={absorb_rows} with qsa_prep_overlap=true must NOT overlap or write ring: {absorb_preps:?}"
            );
            assert!(
                absorb_launches
                    .iter()
                    .any(|(n, s)| n == "qsa_ring_snapshot_kernel" && *s == main_stream),
                "absorb T={absorb_rows} must launch qsa_ring_snapshot_kernel on main_stream"
            );

            // Chain (draft_count = 7 -> 6 chained forward steps per pass, 2 passes = eager + capture):
            // Steps 1..=5 use `qsa_index_prep_kernel` on `aux_stream` (overlapped);
            // Step 6 (index 5 of each 6-step pass) MUST use `qsa_index_prep_prefill_kernel` on `main_stream`!
            let chain_preps: Vec<_> = chain_launches
                .iter()
                .filter(|(n, _)| {
                    n == "qsa_index_prep_kernel" || n == "qsa_index_prep_prefill_kernel"
                })
                .collect();
            assert_eq!(
                chain_preps.len(),
                12,
                "expected 6 chained forward steps x 2 passes (eager+capture), got {chain_preps:?}"
            );
            for pass in 0..2 {
                for step in 0..5 {
                    assert_eq!(
                        chain_preps[pass * 6 + step],
                        &("qsa_index_prep_kernel".to_owned(), aux_stream),
                        "chained step {} (pass {pass}) must overlap normal qsa_index_prep on aux_stream",
                        step + 1
                    );
                }
                assert_eq!(
                    chain_preps[pass * 6 + 5],
                    &("qsa_index_prep_prefill_kernel".to_owned(), main_stream),
                    "chained step 6 (7th draft, pass {pass}) with qsa_prep_overlap=true must run qsa_index_prep/prefill on main_stream"
                );
            }
            assert!(
                !chain_launches
                    .iter()
                    .any(|(n, _)| n == "qsa_ring_snapshot_kernel"),
                "chained steps must never launch qsa_ring_snapshot_kernel"
            );
        } else {
            // Repeated absorb_rows replays both captured graphs with a single sync.
            let ops = mock::calls();
            let graph_launches = ops
                .iter()
                .filter(|op| **op == Operation::GraphLaunch)
                .count();
            let syncs = ops
                .iter()
                .filter(|op| **op == Operation::EventSynchronize)
                .count();
            assert_eq!(
                graph_launches, 2,
                "replay must launch absorb + chain graphs"
            );
            assert_eq!(syncs, 1, "replay must synchronize once");
        }

        // Subsequent rewind to `new_base_pos` MUST succeed (including at `new_base_pos % 4 == 2`!).
        drafter.executor_mut().rewind(slot, new_base_pos).unwrap();
        assert_eq!(drafter.committed_position(slot).unwrap(), new_base_pos);
    }

    drafter.release(slot).unwrap();
}

fn topk_cuda_kernels_v4() -> Directory {
    let dir = Directory::new();
    super::topk_cuda::write_mock_pack(&dir.0);
    dir
}

#[test]
fn wave_q29_mtp_single_graph_v2_collapses_absorb_rows_to_one_graph_greedy_and_sampled() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let k8_layer0 = kernels_with_k8();
    let qsa = qsa_kernels();
    let topk_v4 = topk_cuda_kernels_v4();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let base_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v4.0.clone()),
        mtp_single_graph: false,
        max_decode_tokens: Some(8),
        max_context: Some(1024),
        slots: Some(2),
        ..ple_options(&package, &glue_dir)
    };
    let host = base_opts.host_tensors.clone().expect("glue hosts");

    // 0 B VRAM delta when --mtp-single-graph is off; exact MtpSingleGraphState::device_bytes
    // (including +4 B for device-side absorb_last_row) when on.
    let off_exec = load_range(&ctx, &package, &k8_layer0, &base_opts).unwrap();
    assert!(!off_exec.mtp_single_graph_active());
    let on_opts = ExecutorOptions {
        mtp_single_graph: true,
        ..base_opts
    };

    let build_drafter = || {
        let mut exec = load_range(&ctx, &package, &k8_layer0, &on_opts).unwrap();
        assert!(exec.mtp_single_graph_active());
        assert!(
            exec.topk_cuda
                .as_ref()
                .expect("topk_cuda")
                .has_chain_link_v2()
        );
        assert_eq!(
            exec.footprint().weights - off_exec.footprint().weights,
            MtpSingleGraphState::device_bytes(vocab.len())
        );
        exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
            .unwrap();
        super::mtp::BatchedMtpDrafter::new(exec, host.clone()).unwrap()
    };

    let seed_to_559 = |drafter: &mut super::mtp::BatchedMtpDrafter<'_>, slot: Request| {
        // 7 * 80 = 560 tokens -> base_position = 559, saturating QSA splits at 16
        // while staying below BLOCK_TOPK (2048) so QSA bucket stays constant across all rounds.
        let chunk_ids = vec![1i64; 80];
        let chunk_multi = vec![0u16; 80 * HC_WIDTH];
        for _ in 0..7 {
            drafter.absorb(slot, &chunk_ids, &chunk_multi).unwrap();
        }
        assert_eq!(drafter.base_position(slot), 559);
    };

    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };

    let queue_chain_sampled =
        |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32], rows: &[&[(i32, f32)]]| {
            let sg = d.executor().mtp_single_graph.as_ref().unwrap();
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut vals_bytes = Vec::new();
            let mut ids_bytes = Vec::new();
            for row in rows {
                for idx in 0..TOP_K_MAX {
                    let (id, logit) = row.get(idx).copied().unwrap_or((0, f32::NEG_INFINITY));
                    vals_bytes.extend(logit.to_le_bytes());
                    ids_bytes.extend(id.to_le_bytes());
                }
            }
            mock::queue_download_contents(sg.chain_tokens_out.address(), tok_bytes);
            mock::queue_download_contents(sg.chain_topk_vals_out.address(), vals_bytes);
            mock::queue_download_contents(sg.chain_topk_ids_out.address(), ids_bytes);
        };

    let draft_count = 7usize;
    let prev_drafts = [10, 11, 12, 13, 14, 15, 16];

    // 1. Greedy mode: consecutive rounds with absorb_rows = 1..=7 capture EXACTLY ONE chain graph.
    {
        let mut drafter = build_drafter();
        let slot = drafter.admit().unwrap();
        seed_to_559(&mut drafter, slot);
        let verify_multi = DeviceMultiRows {
            buffer: drafter.executor().scratch.streams_a.raw_address(),
            context: drafter.executor().context_raw_handle(),
            first_row: 0,
            rows: 8,
        };
        let absorb_row_addr = drafter
            .executor()
            .mtp_single_graph
            .as_ref()
            .unwrap()
            .absorb_last_row
            .raw_address();
        let streams_a_addr = drafter.executor().scratch.streams_a.raw_address();

        for absorb_rows in 1..=7usize {
            let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
            let accepted = super::mtp::Accepted {
                count: absorb_rows - 1,
                bonus: *emitted.last().unwrap(),
                emitted,
            };
            let expected_drafts = [30, 31, 32, 33, 34, 35, 36];
            queue_chain_tokens(&drafter, &expected_drafts);
            mock::clear_launches();
            mock::clear_calls();

            let out = drafter
                .draft_next_round(
                    &[super::mtp::DraftNextInput {
                        request: slot,
                        accepted: &accepted,
                        drafts: &prev_drafts,
                        verify_multi,
                    }],
                    draft_count,
                )
                .unwrap();
            assert_eq!(out, vec![expected_drafts.to_vec()]);
            assert_eq!(
                drafter.executor().mtp_chain_graphs.len(),
                1,
                "greedy absorb_rows={absorb_rows}: must keep exactly 1 captured MtpChainGraphKey"
            );
            assert_eq!(
                drafter
                    .executor()
                    .mtp_single_graph
                    .as_ref()
                    .unwrap()
                    .staged_absorb_last_row
                    .as_slice()
                    .unwrap()[0],
                (absorb_rows - 1) as i32,
                "greedy absorb_rows={absorb_rows}: staged_absorb_last_row mismatch"
            );

            let launches = mock::launches();
            if absorb_rows == 1 {
                let v2_launches: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
                    .collect();
                assert_eq!(
                    v2_launches.len(),
                    draft_count * 2,
                    "first greedy round runs eager + capture for mtp_chain_step_link_v2_cuda"
                );
                assert!(
                    launches
                        .iter()
                        .all(|l| l.name != topk_cuda::CHAIN_LINK_KERNEL),
                    "v4 pack must dispatch v2, not legacy v1"
                );
                for s in 0..draft_count {
                    let args = &v2_launches[s].arguments;
                    assert_eq!(args.len(), 24);
                    assert_eq!(args[15], s as u64, "step_idx mismatch at step {s}");
                    let expected_src = if s == 0 { (-1_i32) as u32 as u64 } else { 0u64 };
                    assert_eq!(args[16], expected_src, "src_row mismatch at step {s}");
                    assert_eq!(args[17], 1, "is_greedy must be 1");
                    assert_eq!(args[21], u64::from(s + 1 < draft_count));
                    assert_eq!(args[22], absorb_row_addr, "absorb_last_row_ptr mismatch");
                    assert_eq!(args[23], streams_a_addr, "streams_a_ptr mismatch");
                }
                let hidden_norms: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == "mtp_hidden_norm_kernel")
                    .collect();
                assert!(!hidden_norms.is_empty());
                assert!(
                    hidden_norms.iter().all(|l| l.arguments[5] == 0),
                    "v2 chain must pass first_row=0 to mtp_hidden_norm on every step"
                );
            } else {
                // Subsequent absorb_rows=2..=7 replay the single captured chain graph without
                // launching mtp_chain_step_link_v2_cuda eagerly or capturing a second chain graph.
                assert!(
                    launches
                        .iter()
                        .all(|l| l.name != topk_cuda::CHAIN_LINK_V2_KERNEL),
                    "greedy absorb_rows={absorb_rows}: chain graph must replay without eager launch"
                );
                let ops = mock::calls();
                assert!(
                    ops.iter()
                        .filter(|op| **op == Operation::GraphLaunch)
                        .count()
                        >= 1,
                    "greedy absorb_rows={absorb_rows}: expected chain graph replay"
                );
                assert_eq!(
                    ops.iter()
                        .filter(|op| **op == Operation::EventSynchronize)
                        .count(),
                    1
                );
            }
        }

        // Repeat an already-seen absorb_rows=3: 0 captures, 2 graph launches (absorb + chain), 1 sync.
        let emitted = vec![10, 11, 12];
        let accepted = super::mtp::Accepted {
            count: 2,
            bonus: 12,
            emitted,
        };
        queue_chain_tokens(&drafter, &[40, 41, 42, 43, 44, 45, 46]);
        mock::clear_calls();
        drafter
            .draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                draft_count,
            )
            .unwrap();
        let ops = mock::calls();
        assert_eq!(
            ops.iter()
                .filter(|op| **op == Operation::StreamBeginCapture)
                .count(),
            0
        );
        assert_eq!(
            ops.iter()
                .filter(|op| **op == Operation::GraphLaunch)
                .count(),
            2
        );
        assert_eq!(
            ops.iter()
                .filter(|op| **op == Operation::EventSynchronize)
                .count(),
            1
        );
        assert_eq!(drafter.executor().mtp_chain_graphs.len(), 1);
    }

    // 2. Sampled mode: consecutive rounds with absorb_rows = 1..=7 also capture EXACTLY ONE chain graph.
    {
        let mut drafter = build_drafter();
        let slot = drafter.admit().unwrap();
        seed_to_559(&mut drafter, slot);
        let sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            seed: 77,
            ..Sampling::GREEDY
        };
        drafter.set_sampling(slot, sampling).unwrap();
        let verify_multi = DeviceMultiRows {
            buffer: drafter.executor().scratch.streams_a.raw_address(),
            context: drafter.executor().context_raw_handle(),
            first_row: 0,
            rows: 8,
        };
        let absorb_row_addr = drafter
            .executor()
            .mtp_single_graph
            .as_ref()
            .unwrap()
            .absorb_last_row
            .raw_address();
        let streams_a_addr = drafter.executor().scratch.streams_a.raw_address();
        let cand: &[(i32, f32)] = &[(50, 1.0), (51, 0.5)];
        let expected_drafts = [50, 51, 50, 51, 50, 51, 50];

        for absorb_rows in 1..=7usize {
            let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
            let accepted = super::mtp::Accepted {
                count: absorb_rows - 1,
                bonus: *emitted.last().unwrap(),
                emitted,
            };
            queue_chain_sampled(&drafter, &expected_drafts, &[cand; 7]);
            mock::clear_launches();
            mock::clear_calls();

            let out = drafter
                .draft_next_round(
                    &[super::mtp::DraftNextInput {
                        request: slot,
                        accepted: &accepted,
                        drafts: &prev_drafts,
                        verify_multi,
                    }],
                    draft_count,
                )
                .unwrap();
            assert_eq!(out, vec![expected_drafts.to_vec()]);
            assert_eq!(
                drafter.executor().mtp_chain_graphs.len(),
                1,
                "sampled absorb_rows={absorb_rows}: must keep exactly 1 captured MtpChainGraphKey"
            );
            assert_eq!(
                drafter
                    .executor()
                    .mtp_single_graph
                    .as_ref()
                    .unwrap()
                    .staged_absorb_last_row
                    .as_slice()
                    .unwrap()[0],
                (absorb_rows - 1) as i32,
                "sampled absorb_rows={absorb_rows}: staged_absorb_last_row mismatch"
            );
            let props = drafter.take_proposals(slot);
            assert_eq!(props.len(), draft_count);

            let launches = mock::launches();
            if absorb_rows == 1 {
                let v2_launches: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
                    .collect();
                assert_eq!(v2_launches.len(), draft_count * 2);
                for s in 0..draft_count {
                    let args = &v2_launches[s].arguments;
                    assert_eq!(args.len(), 24);
                    let expected_src = if s == 0 { (-1_i32) as u32 as u64 } else { 0u64 };
                    assert_eq!(args[16], expected_src);
                    assert_eq!(args[17], 0, "is_greedy must be 0");
                    assert_eq!(args[22], absorb_row_addr);
                    assert_eq!(args[23], streams_a_addr);
                }
                let hidden_norms: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == "mtp_hidden_norm_kernel")
                    .collect();
                assert!(!hidden_norms.is_empty());
                assert!(
                    hidden_norms.iter().all(|l| l.arguments[5] == 0),
                    "sampled v2 chain must pass first_row=0 to mtp_hidden_norm on every step"
                );
            } else {
                assert!(
                    launches
                        .iter()
                        .all(|l| l.name != topk_cuda::CHAIN_LINK_V2_KERNEL),
                    "sampled absorb_rows={absorb_rows}: chain graph must replay without eager launch"
                );
                let ops = mock::calls();
                assert_eq!(
                    ops.iter()
                        .filter(|op| **op == Operation::EventSynchronize)
                        .count(),
                    1
                );
                assert_eq!(
                    ops.iter()
                        .filter(|op| **op == Operation::CopyDeviceToHost)
                        .count(),
                    3
                );
            }
        }
    }
}

#[test]
fn wave_q29_legacy_v3_pack_loads_and_captures_per_row_buckets() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v3 = topk_cuda_kernels_v3();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v3.0.clone()),
        mtp_single_graph: true,
        max_context: Some(1024),
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    assert!(exec.mtp_single_graph_active());
    assert!(exec.topk_cuda.as_ref().unwrap().has_chain_link());
    assert!(!exec.topk_cuda.as_ref().unwrap().has_chain_link_v2());
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();

    let slot = drafter.admit().unwrap();
    let chunk_ids = vec![1i64; 80];
    let chunk_multi = vec![0u16; 80 * HC_WIDTH];
    for _ in 0..7 {
        drafter.absorb(slot, &chunk_ids, &chunk_multi).unwrap();
    }
    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };
    let prev_drafts = [10, 11, 12, 13];

    for absorb_rows in 1..=3usize {
        let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
        let accepted = super::mtp::Accepted {
            count: absorb_rows - 1,
            bonus: *emitted.last().unwrap(),
            emitted,
        };
        queue_chain_tokens(&drafter, &[30, 31, 32, 33]);
        mock::clear_launches();
        drafter
            .draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                4,
            )
            .unwrap();
        assert_eq!(
            drafter.executor().mtp_chain_graphs.len(),
            absorb_rows,
            "legacy v3 pack must capture distinct Some(absorb_last_row) buckets"
        );
        let launches = mock::launches();
        let v1_launches: Vec<_> = launches
            .iter()
            .filter(|l| l.name == topk_cuda::CHAIN_LINK_KERNEL)
            .collect();
        assert_eq!(v1_launches.len(), 8);
        assert_eq!(v1_launches[0].arguments.len(), 22);
        assert_eq!(v1_launches[0].arguments[16], (absorb_rows - 1) as u64);
        assert!(
            launches
                .iter()
                .all(|l| l.name != topk_cuda::CHAIN_LINK_V2_KERNEL),
            "legacy v3 pack must never launch v2"
        );
        // First mtp_hidden_norm after absorb uses first_row = absorb_rows - 1 in legacy v1.
        let chain_start = launches
            .iter()
            .position(|l| l.name == topk_cuda::CHAIN_LINK_KERNEL)
            .unwrap();
        let first_chain_norm = launches[chain_start..]
            .iter()
            .find(|l| l.name == "mtp_hidden_norm_kernel")
            .expect("chain mtp_hidden_norm launch");
        assert_eq!(first_chain_norm.arguments[5], (absorb_rows - 1) as u64);
    }

    // Replaying an already-captured absorb_rows=2 bucket reuses its Some(1) graph with 0 captures.
    let accepted = super::mtp::Accepted {
        count: 1,
        bonus: 11,
        emitted: vec![10, 11],
    };
    queue_chain_tokens(&drafter, &[40, 41, 42, 43]);
    mock::clear_calls();
    drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(drafter.executor().mtp_chain_graphs.len(), 3);
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|op| **op == Operation::StreamBeginCapture)
            .count(),
        0
    );
}

/// Finding #4: a launch error inside `--mtp-single-graph` must drain the stream
/// and invalidate partially updated state so shared pinned staging is never
/// stranded `HostInFlight` for subsequent rounds or independent admitted requests.
#[test]
fn mtp_single_graph_launch_error_cleans_up_staging_for_subsequent_requests() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v4 = topk_cuda_kernels_v4();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v4.0.clone()),
        mtp_single_graph: true,
        max_context: Some(1024),
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    assert!(exec.mtp_single_graph_active());
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();

    // Admit two independent requests and initialize both.
    let slot_a = drafter.admit().unwrap();
    let slot_b = drafter.admit().unwrap();
    let init_ids = vec![1i64; 16];
    let init_multi = vec![0u16; 16 * HC_WIDTH];
    drafter.absorb(slot_a, &init_ids, &init_multi).unwrap();
    drafter.absorb(slot_b, &init_ids, &init_multi).unwrap();
    let base_a_before = drafter.base_position(slot_a);
    let base_b_before = drafter.base_position(slot_b);

    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };
    let prev_drafts = [10, 11, 12, 13];
    let accepted = super::mtp::Accepted {
        count: 1,
        bonus: 11,
        emitted: vec![10, 11],
    };

    // 1) Inject a transient `cuLaunchKernel` failure during `slot_a`'s single-graph round.
    mock::fail_once(Operation::LaunchKernel);
    let err = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_a,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("cuLaunchKernel"),
        "expected injected launch failure, got: {err}"
    );
    assert_eq!(drafter.base_position(slot_a), base_a_before);
    assert!(!drafter.executor().slots[slot_a.slot_index()].is_pending());
    assert!(
        drafter.executor().device_multi_rows(slot_a).is_err(),
        "failed single-graph round must invalidate stale device_multi_rows"
    );

    // 2) Immediately run independent `slot_b` WITHOUT any manual stream synchronize:
    //    must succeed and produce 4 drafts (no `pinned host buffer is in flight`).
    queue_chain_tokens(&drafter, &[20, 21, 22, 23]);
    let drafts_b = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_b,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(drafts_b, vec![vec![20, 21, 22, 23]]);
    assert_eq!(drafter.base_position(slot_b), base_b_before + 2);

    // 3) Retry `slot_a` cleanly (this also captures and warms up the graph bucket).
    queue_chain_tokens(&drafter, &[30, 31, 32, 33]);
    let drafts_a = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_a,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(drafts_a, vec![vec![30, 31, 32, 33]]);

    // 4) Also inject a `cuGraphLaunch` failure on the warmed graph and confirm immediate recovery.
    mock::fail_once(Operation::GraphLaunch);
    let graph_err = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_a,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap_err();
    assert!(
        graph_err.to_string().contains("cuGraphLaunch"),
        "expected injected graph launch failure, got: {graph_err}"
    );
    queue_chain_tokens(&drafter, &[40, 41, 42, 43]);
    let drafts_b2 = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot_b,
                accepted: &accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(drafts_b2, vec![vec![40, 41, 42, 43]]);

    drafter.release(slot_b).unwrap();
    drafter.release(slot_a).unwrap();
}

fn topk_cuda_kernels_v5() -> Directory {
    let dir = Directory::new();
    super::topk_cuda::write_mock_pack_v5(&dir.0);
    dir
}

#[test]
fn wave_d2_topk_cuda_v5_fast20_dispatch_and_penalties() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_v5 = topk_cuda_kernels_v5();

    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            topk_cuda_kernels: Some(topk_v5.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(executor1.topk_cuda.as_ref().unwrap().has_topk20());
    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
    }
    let drafts = [1, 2, 3, 4];
    let other = [5, 6, 7, 0];
    let argmax = [1, 2, 3, 4, 6, 5, 6, 7, 0, 6];
    let only = |id: i32| vec![(id, 0.0_f32)];
    let (r0, r1, r2) = (only(1), only(2), only(5));

    // 1. Target mixed batch: slot a has top_k=20 (no penalties), slot b is greedy -> topk20!
    generator
        .set_sampling(
            a,
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                seed: 11,
                ..Sampling::GREEDY
            },
            3,
        )
        .unwrap();
    queue_verify_argmax(&generator, &argmax);
    queue_topk(
        &generator,
        &[&r0, &r1, &r2, &[], &[], &[], &[], &[], &[], &[]],
    );
    mock::clear_launches();
    generator
        .verify_step(&[(a, 6, &drafts), (b, 6, &other)])
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT20_KERNEL),
        "target top_k=20 without penalties must dispatch lm_topk20_split_cuda"
    );
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::MERGE20_KERNEL),
        "target top_k=20 without penalties must dispatch lm_topk20_merge_cuda"
    );
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT_KERNEL));
    assert!(launches.iter().all(|l| l.name != topk_cuda::MERGE_KERNEL));

    // 2. Target with top_k=20 + active repetition penalty -> full top-64 (separate GraphKey)!
    generator
        .set_sampling(
            a,
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                repetition_penalty: 1.1,
                seed: 11,
                ..Sampling::GREEDY
            },
            3,
        )
        .unwrap();
    queue_verify_argmax(&generator, &argmax);
    queue_topk(
        &generator,
        &[&r0, &r1, &r2, &[], &[], &[], &[], &[], &[], &[]],
    );
    mock::clear_launches();
    generator
        .verify_step(&[(a, 6, &drafts), (b, 6, &other)])
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT_KERNEL),
        "target with repetition penalty must fall back to full top-64"
    );
    assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE_KERNEL));
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT20_KERNEL));

    // 3. Target mixed batch: slot a has top_k=20 (no penalties), slot b has top_k=40 -> full top-64!
    //    Use 3 drafts (4 rows/req) so this shape runs eagerly and exposes the exact kernel launches.
    generator
        .set_sampling(
            a,
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                seed: 11,
                ..Sampling::GREEDY
            },
            3,
        )
        .unwrap();
    generator
        .set_sampling(
            b,
            Sampling {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                seed: 22,
                ..Sampling::GREEDY
            },
            3,
        )
        .unwrap();
    let short_drafts = [1, 2, 3];
    let short_other = [5, 6, 7];
    let short_argmax = [1, 2, 3, 6, 5, 6, 7, 6];
    queue_verify_argmax(&generator, &short_argmax);
    queue_topk(&generator, &[&r0, &r1, &r2, &[], &r0, &r1, &r2, &[]]);
    mock::clear_launches();
    generator
        .verify_step(&[(a, 6, &short_drafts), (b, 6, &short_other)])
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT_KERNEL),
        "mixed batch with top_k=40 must fall back to full top-64"
    );
    assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE_KERNEL));
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT20_KERNEL));

    // 4. Drafter ignores penalties: top_k=20 with repetition_penalty=1.2 still uses topk20,
    //    while top_k=32 falls back to full top-64.
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let mtp_pkg = mtp_package(&records);
    let drafter_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v5.0.clone()),
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let host = drafter_opts.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx1, &directory);
    let mut drafter_exec = load_range(&ctx1, &mtp_pkg, &directory, &drafter_opts).unwrap();
    drafter_exec.install_shared_lm_head(shared).unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(drafter_exec, host).unwrap();
    let s0 = drafter.admit().unwrap();
    drafter
        .set_sampling(
            s0,
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                repetition_penalty: 1.2,
                presence_penalty: 0.5,
                seed: 5,
                ..Sampling::GREEDY
            },
        )
        .unwrap();
    let queue_drafter_topk = |d: &super::mtp::BatchedMtpDrafter<'_>, rows: &[&[(i32, f32)]]| {
        let topk = d.executor().topk.as_ref().expect("drafter topk");
        let mut vals_bytes = Vec::new();
        let mut ids_bytes = Vec::new();
        for row in rows {
            for idx in 0..TOP_K_MAX {
                let (id, logit) = row.get(idx).copied().unwrap_or((0, f32::NEG_INFINITY));
                vals_bytes.extend(logit.to_le_bytes());
                ids_bytes.extend(id.to_le_bytes());
            }
        }
        mock::queue_download_contents(topk.logits.address(), vals_bytes);
        mock::queue_download_contents(topk.ids.address(), ids_bytes);
    };
    let drafter_cand: &[(i32, f32)] = &[(10, 2.0), (11, 1.0)];
    let multi2 = vec![0u16; 2 * HC_WIDTH];
    queue_drafter_topk(&drafter, &[drafter_cand, drafter_cand]);
    mock::clear_launches();
    drafter.absorb(s0, &[1, 2], &multi2).unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT20_KERNEL),
        "drafter ignores penalties and must use lm_topk20_split_cuda for top_k=20"
    );
    assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE20_KERNEL));
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT_KERNEL));

    drafter
        .set_sampling(
            s0,
            Sampling {
                temperature: 0.7,
                top_k: 32,
                top_p: 0.9,
                seed: 5,
                ..Sampling::GREEDY
            },
        )
        .unwrap();
    queue_drafter_topk(&drafter, &[drafter_cand, drafter_cand]);
    mock::clear_launches();
    drafter.absorb(s0, &[3, 4], &multi2).unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT_KERNEL),
        "drafter with top_k=32 must use full top-64"
    );
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT20_KERNEL));
}

#[test]
fn wave_d2_mtp_single_graph_v5_1row_absorb_slice_and_v3_link() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let k8_layer0 = kernels_with_k8();
    let qsa = qsa_kernels();
    let topk_v4 = topk_cuda_kernels_v4();
    let topk_v5 = topk_cuda_kernels_v5();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let v4_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v4.0.clone()),
        mtp_single_graph: true,
        max_decode_tokens: Some(8),
        max_context: Some(1024),
        slots: Some(2),
        ..ple_options(&package, &glue_dir)
    };
    let v5_opts = ExecutorOptions {
        topk_cuda_kernels: Some(topk_v5.0.clone()),
        ..v4_opts.clone()
    };
    let host = v5_opts.host_tensors.clone().expect("glue hosts");

    // 0 B VRAM delta vs v4.
    let v4_exec = load_range(&ctx, &package, &k8_layer0, &v4_opts).unwrap();
    let build_drafter = || {
        let mut exec = load_range(&ctx, &package, &k8_layer0, &v5_opts).unwrap();
        assert!(exec.mtp_single_graph_active());
        assert!(exec.topk_cuda.as_ref().unwrap().has_topk20());
        assert!(exec.topk_cuda.as_ref().unwrap().has_chain_link_v3());
        assert_eq!(exec.footprint().weights, v4_exec.footprint().weights);
        assert_eq!(
            exec.footprint().step_scratch,
            v4_exec.footprint().step_scratch
        );
        assert_eq!(
            exec.footprint().allocated(),
            v4_exec.footprint().allocated()
        );
        exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
            .unwrap();
        super::mtp::BatchedMtpDrafter::new(exec, host.clone()).unwrap()
    };

    let seed_to_559 = |drafter: &mut super::mtp::BatchedMtpDrafter<'_>, slot: Request| {
        let chunk_ids = vec![1i64; 80];
        let chunk_multi = vec![0u16; 80 * HC_WIDTH];
        for _ in 0..7 {
            drafter.absorb(slot, &chunk_ids, &chunk_multi).unwrap();
        }
        assert_eq!(drafter.base_position(slot), 559);
    };

    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };

    let queue_chain_sampled =
        |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32], rows: &[&[(i32, f32)]]| {
            let sg = d.executor().mtp_single_graph.as_ref().unwrap();
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut vals_bytes = Vec::new();
            let mut ids_bytes = Vec::new();
            for row in rows {
                for idx in 0..TOP_K_MAX {
                    let (id, logit) = row.get(idx).copied().unwrap_or((0, f32::NEG_INFINITY));
                    vals_bytes.extend(logit.to_le_bytes());
                    ids_bytes.extend(id.to_le_bytes());
                }
            }
            mock::queue_download_contents(sg.chain_tokens_out.address(), tok_bytes);
            mock::queue_download_contents(sg.chain_topk_vals_out.address(), vals_bytes);
            mock::queue_download_contents(sg.chain_topk_ids_out.address(), ids_bytes);
        };

    let draft_count = 7usize;
    let prev_drafts = [10, 11, 12, 13, 14, 15, 16];

    // 1. Greedy: v3 link + 1-row absorb head slice + single Q29 chain bucket across absorb_rows 1..=7.
    {
        let mut drafter = build_drafter();
        let slot = drafter.admit().unwrap();
        seed_to_559(&mut drafter, slot);
        let verify_multi = DeviceMultiRows {
            buffer: drafter.executor().scratch.streams_a.raw_address(),
            context: drafter.executor().context_raw_handle(),
            first_row: 0,
            rows: 8,
        };
        let head_argmax_addr = drafter.executor().scratch.head_argmax.raw_address();
        let streams_a_addr = drafter.executor().scratch.streams_a.raw_address();

        for absorb_rows in 1..=7usize {
            let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
            let accepted = super::mtp::Accepted {
                count: absorb_rows - 1,
                bonus: *emitted.last().unwrap(),
                emitted,
            };
            queue_chain_tokens(&drafter, &[30, 31, 32, 33, 34, 35, 36]);
            mock::clear_launches();
            drafter
                .draft_next_round(
                    &[super::mtp::DraftNextInput {
                        request: slot,
                        accepted: &accepted,
                        drafts: &prev_drafts,
                        verify_multi,
                    }],
                    draft_count,
                )
                .unwrap();
            assert_eq!(
                drafter.executor().mtp_chain_graphs.len(),
                1,
                "v5 greedy absorb_rows={absorb_rows}: Q29 single chain graph must hold"
            );
            let launches = mock::launches();
            if absorb_rows == 1 {
                let v3_launches: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == topk_cuda::CHAIN_LINK_V3_KERNEL)
                    .collect();
                assert_eq!(v3_launches.len(), draft_count * 2);
                assert!(
                    launches
                        .iter()
                        .all(|l| l.name != topk_cuda::CHAIN_LINK_V2_KERNEL
                            && l.name != topk_cuda::CHAIN_LINK_KERNEL),
                    "v5 pack must dispatch v3 chain link"
                );
            } else if absorb_rows == 5 {
                // First time seeing absorb_rows=5 -> absorb executes eagerly + captures.
                // Check 1-row final head slice: draft_head w8a16_gemm has M=1, lm_argmax has grid.x=1
                // and writes head_argmax + 4 * 4, and final hc_combine writes streams_a + 4 * HC_WIDTH * 2.
                let last_row = 4u64;
                let lm_argmax_launches: Vec<_> = launches
                    .iter()
                    .filter(|l| l.name == "lm_argmax_kernel")
                    .collect();
                assert!(!lm_argmax_launches.is_empty());
                for l in &lm_argmax_launches {
                    assert_eq!(l.grid[0], 1, "absorb lm_argmax must run on 1 row");
                    assert_eq!(
                        l.arguments[1],
                        head_argmax_addr + last_row * size_of::<i32>() as u64,
                        "absorb lm_argmax must write row absorb_last_row"
                    );
                }
                let head_gemm = launches
                    .iter()
                    .find(|l| {
                        (l.name == "w8a16_gemv_kernel" || l.name == "w8a16_gemm_kernel")
                            && l.arguments[5] == 128
                    })
                    .expect("draft_head w8a16 gemv/gemm launch");
                assert_eq!(
                    head_gemm.arguments[4], 1,
                    "absorb draft_head GEMM must run with M=1"
                );
                let final_hc_combine = launches
                    .iter()
                    .rev()
                    .find(|l| l.name == "hc_combine_kernel")
                    .expect("final head hc_combine launch");
                assert_eq!(final_hc_combine.grid[0], 1);
                assert_eq!(
                    final_hc_combine.arguments[4],
                    streams_a_addr + last_row * (HC_WIDTH * size_of::<u16>()) as u64,
                    "final head hc_combine must write streams_a[absorb_last_row]"
                );
            }
        }
    }

    // 2. Sampled top_k <= 20: topk20 + v3 + 1-row absorb slice + Q29 single chain bucket;
    //    changing top_k=20 -> top_k=5 stays in 1 bucket; top_k=40 adds full-64 bucket.
    {
        let mut drafter = build_drafter();
        let slot = drafter.admit().unwrap();
        seed_to_559(&mut drafter, slot);
        drafter
            .set_sampling(
                slot,
                Sampling {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 20,
                    seed: 77,
                    ..Sampling::GREEDY
                },
            )
            .unwrap();
        let verify_multi = DeviceMultiRows {
            buffer: drafter.executor().scratch.streams_a.raw_address(),
            context: drafter.executor().context_raw_handle(),
            first_row: 0,
            rows: 8,
        };
        let topk_logits_addr = drafter
            .executor()
            .topk
            .as_ref()
            .unwrap()
            .logits
            .raw_address();
        let topk_ids_addr = drafter.executor().topk.as_ref().unwrap().ids.raw_address();
        let head_argmax_addr = drafter.executor().scratch.head_argmax.raw_address();
        let cand: &[(i32, f32)] = &[(50, 1.0), (51, 0.5)];
        let expected_drafts = [50, 51, 50, 51, 50, 51, 50];

        for absorb_rows in 1..=7usize {
            let emitted: Vec<i32> = (0..absorb_rows as i32).map(|i| 10 + i).collect();
            let accepted = super::mtp::Accepted {
                count: absorb_rows - 1,
                bonus: *emitted.last().unwrap(),
                emitted,
            };
            queue_chain_sampled(&drafter, &expected_drafts, &[cand; 7]);
            mock::clear_launches();
            drafter
                .draft_next_round(
                    &[super::mtp::DraftNextInput {
                        request: slot,
                        accepted: &accepted,
                        drafts: &prev_drafts,
                        verify_multi,
                    }],
                    draft_count,
                )
                .unwrap();
            assert_eq!(
                drafter.executor().mtp_chain_graphs.len(),
                1,
                "v5 sampled absorb_rows={absorb_rows}: must keep exactly 1 chain graph bucket"
            );
            let launches = mock::launches();
            if absorb_rows == 1 {
                assert!(
                    launches
                        .iter()
                        .any(|l| l.name == topk_cuda::CHAIN_LINK_V3_KERNEL)
                );
                assert!(launches.iter().any(|l| l.name == topk_cuda::SPLIT20_KERNEL));
                assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE20_KERNEL));
                assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT_KERNEL));
                assert!(launches.iter().all(|l| l.name != topk_cuda::MERGE_KERNEL));
            } else if absorb_rows == 5 {
                let last_row = 4u64;
                let split20 = launches
                    .iter()
                    .find(|l| l.name == topk_cuda::SPLIT20_KERNEL)
                    .expect("absorb lm_topk20_split_cuda");
                assert_eq!(
                    split20.grid[1], 1,
                    "absorb lm_topk20_split_cuda must run on 1 row"
                );
                let merge20 = launches
                    .iter()
                    .find(|l| l.name == topk_cuda::MERGE20_KERNEL)
                    .expect("absorb lm_topk20_merge_cuda");
                assert_eq!(
                    merge20.grid[0], 1,
                    "absorb lm_topk20_merge_cuda must run on 1 row"
                );
                assert_eq!(
                    merge20.arguments[2],
                    topk_logits_addr + last_row * (TOP_K_MAX * size_of::<f32>()) as u64
                );
                assert_eq!(
                    merge20.arguments[3],
                    topk_ids_addr + last_row * (TOP_K_MAX * size_of::<i32>()) as u64
                );
                assert_eq!(
                    merge20.arguments[4],
                    head_argmax_addr + last_row * size_of::<i32>() as u64
                );
            }
        }

        // Changing top_k from 20 -> 5 stays inside the SAME single topk20 chain graph bucket!
        drafter
            .set_sampling(
                slot,
                Sampling {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 5,
                    seed: 77,
                    ..Sampling::GREEDY
                },
            )
            .unwrap();
        let accepted3 = super::mtp::Accepted {
            count: 2,
            bonus: 12,
            emitted: vec![10, 11, 12],
        };
        queue_chain_sampled(&drafter, &expected_drafts, &[cand; 7]);
        mock::clear_calls();
        drafter
            .draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted3,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                draft_count,
            )
            .unwrap();
        assert_eq!(drafter.executor().mtp_chain_graphs.len(), 1);
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|op| **op == Operation::StreamBeginCapture)
                .count(),
            0,
            "top_k=5 must replay the topk20 chain graph with 0 recaptures"
        );

        // Changing top_k from 5 -> 40 captures a distinct full-64 chain graph bucket.
        drafter
            .set_sampling(
                slot,
                Sampling {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 40,
                    seed: 77,
                    ..Sampling::GREEDY
                },
            )
            .unwrap();
        queue_chain_sampled(&drafter, &expected_drafts, &[cand; 7]);
        mock::clear_launches();
        drafter
            .draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted3,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                draft_count,
            )
            .unwrap();
        assert_eq!(drafter.executor().mtp_chain_graphs.len(), 2);
        let launches = mock::launches();
        assert!(launches.iter().any(|l| l.name == topk_cuda::SPLIT_KERNEL));
        assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE_KERNEL));
        assert!(
            launches
                .iter()
                .any(|l| l.name == topk_cuda::CHAIN_LINK_V3_KERNEL)
        );
        assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT20_KERNEL));
    }
}

#[test]
fn wave_d3_mtp_reuse_qsa_selection_deep_context_skips_scores_and_select_and_copies_row() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v4 = topk_cuda_kernels_v4();
    let select_pack = Directory::new();
    qsa_cuda::write_mock_pack(&select_pack.0);
    let scores_pack = Directory::new();
    qsa_scores_cuda::write_mock_pack(&scores_pack.0);
    let prefill_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    // 1. Validation: --mtp-reuse-qsa-selection requires --mtp-single-graph.
    let bad_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(Arc::clone(&vocab)),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v4.0.clone()),
        mtp_single_graph: false,
        mtp_reuse_qsa_selection: true,
        max_context: Some(16_384),
        slots: Some(2),
        ..ple_options(&package, &glue_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_opts)
        .err()
        .expect("mtp_reuse_qsa_selection without mtp_single_graph must fail");
    assert!(err.to_string().contains("--mtp-single-graph"), "{err}");

    // 2. 0 B VRAM delta vs mtp_single_graph without reuse.
    let base_opts = ExecutorOptions {
        mtp_single_graph: true,
        mtp_reuse_qsa_selection: false,
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(select_pack.0.clone()),
        qsa_scores_cuda: true,
        qsa_scores_cuda_decode: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        qsa_decode_cuda: true,
        qsa_decode_splits_v2: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..bad_opts
    };
    let reuse_opts = ExecutorOptions {
        mtp_reuse_qsa_selection: true,
        ..base_opts.clone()
    };
    let host = reuse_opts.host_tensors.clone().expect("glue hosts");
    let base_exec = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    let mut exec = load_range(&ctx, &package, &directory, &reuse_opts).unwrap();
    assert_eq!(
        exec.footprint().total(),
        base_exec.footprint().total(),
        "--mtp-reuse-qsa-selection must have 0 B VRAM delta"
    );
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();
    let slot = drafter.admit().unwrap();
    drafter
        .absorb(slot, &[1i64; 16], &vec![0u16; 16 * HC_WIDTH])
        .unwrap();

    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };
    let prev_drafts = [10, 11, 12, 13];
    let accepted_3 = super::mtp::Accepted {
        count: 2,
        bonus: 12,
        emitted: vec![10, 11, 12],
    };

    // 3. Short context (visible <= 512): reuse does NOT trigger; chain runs qsa_select normally.
    mock::clear_launches();
    queue_chain_tokens(&drafter, &[20, 21, 22, 23]);
    let short_drafts = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted_3,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(short_drafts, vec![vec![20, 21, 22, 23]]);
    assert!(
        drafter
            .executor()
            .mtp_chain_graphs
            .keys()
            .any(|k| !k.qsa_reuse_selection),
        "short context (visible <= 512) must not activate qsa_reuse_selection"
    );

    // 4. Deep context (visible > 512, pos = 8192 -> visible = 2048 > 512):
    //    absorb runs scores + select; chain copies absorb_last_row -> row 0 and skips BOTH!
    drafter.set_base_position_for_test(slot, 8_192);
    let deep_accepted = super::mtp::Accepted {
        count: 4,
        bonus: 14,
        emitted: vec![10, 11, 12, 13, 14],
    };
    mock::clear_launches();
    queue_chain_tokens(&drafter, &[30, 31, 32, 33]);
    let deep_drafts = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &deep_accepted,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(deep_drafts, vec![vec![30, 31, 32, 33]]);

    // Verify captured chain graph has qsa_reuse_selection == true and qsa_scores_tokens == 0.
    let reuse_keys: Vec<_> = drafter
        .executor()
        .mtp_chain_graphs
        .keys()
        .filter(|k| k.qsa_reuse_selection)
        .copied()
        .collect();
    assert_eq!(
        reuse_keys.len(),
        1,
        "deep context must capture exactly 1 reuse MtpChainGraphKey"
    );
    assert_eq!(reuse_keys[0].qsa_scores_tokens, 0);
    assert_eq!(reuse_keys[0].qsa_splits, 32);

    // Verify the captured chain launches (last graph captured) skipped qsa_index_scores AND qsa_select,
    // while still launching qsa_prefill_attn_split_cuda with 32 splits!
    let cap = mock::captured_launches();
    let chain_start = cap
        .iter()
        .position(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
        .expect("chain link v2 captured");
    let chain_launches = &cap[chain_start..];
    assert!(
        chain_launches
            .iter()
            .all(|l| { !l.name.contains("index_scores") && !l.name.contains("qsa_select") }),
        "chained steps with --mtp-reuse-qsa-selection must skip qsa_index_scores and qsa_select: {:?}",
        chain_launches.iter().map(|l| &l.name).collect::<Vec<_>>()
    );
    assert!(
        chain_launches
            .iter()
            .any(|l| l.name == qsa_prefill_cuda::SPLIT_KERNEL && l.grid == [1, 32, 2]),
        "chained steps must still run QSA attention (32 splits)"
    );

    // 5. Subsequent round with absorb_rows = 1 (accepted.count = 0) reuses the EXACT SAME chain graph!
    let accepted_1 = super::mtp::Accepted {
        count: 0,
        bonus: 15,
        emitted: vec![15],
    };
    queue_chain_tokens(&drafter, &[40, 41, 42, 43]);
    let deep_drafts_2 = drafter
        .draft_next_round(
            &[super::mtp::DraftNextInput {
                request: slot,
                accepted: &accepted_1,
                drafts: &prev_drafts,
                verify_multi,
            }],
            4,
        )
        .unwrap();
    assert_eq!(deep_drafts_2, vec![vec![40, 41, 42, 43]]);
    assert_eq!(
        drafter
            .executor()
            .mtp_chain_graphs
            .keys()
            .filter(|k| k.qsa_reuse_selection)
            .count(),
        1,
        "absorb_rows=1 and absorb_rows=5 must share 1 reuse MtpChainGraphKey"
    );

    drafter.release(slot).unwrap();
}

#[test]
fn wave_d3_mtp_reuse_qsa_selection_boundaries_512_513_and_decode_cuda_min_pos() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v4 = topk_cuda_kernels_v4();
    let select_pack = Directory::new();
    qsa_cuda::write_mock_pack(&select_pack.0);
    let scores_pack = Directory::new();
    qsa_scores_cuda::write_mock_pack(&scores_pack.0);
    let prefill_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    let opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(Arc::clone(&vocab)),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v4.0.clone()),
        mtp_single_graph: true,
        mtp_reuse_qsa_selection: true,
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(select_pack.0.clone()),
        qsa_scores_cuda: true,
        qsa_scores_cuda_decode: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        qsa_decode_cuda: true,
        qsa_decode_splits_v2: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        max_context: Some(16_384),
        slots: Some(2),
        ..ple_options(&package, &glue_dir)
    };
    let host = opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();
    let slot = drafter.admit().unwrap();
    drafter
        .absorb(slot, &[1i64; 16], &vec![0u16; 16 * HC_WIDTH])
        .unwrap();

    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 5,
    };
    let queue_chain_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let sg = d.executor().mtp_single_graph.as_ref().unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(sg.chain_tokens_out.address(), bytes);
    };
    let prev_drafts = [10, 11, 12, 13];
    let accepted_1 = super::mtp::Accepted {
        count: 0,
        bonus: 15,
        emitted: vec![15],
    };
    let step_at_new_base_pos =
        |d: &mut super::mtp::BatchedMtpDrafter<'_>, new_base_pos: i64, toks: Option<&[i32]>| {
            d.set_base_position_for_test(slot, new_base_pos - 1);
            mock::clear_launches();
            if let Some(toks) = toks {
                queue_chain_tokens(d, toks);
            }
            d.draft_next_round(
                &[super::mtp::DraftNextInput {
                    request: slot,
                    accepted: &accepted_1,
                    drafts: &prev_drafts,
                    verify_multi,
                }],
                4,
            )
            .unwrap()
        };

    // 1. new_base_pos = 2047 -> visible_blocks = 512 (<= 512), chain 2048..=2050 (visible = 512):
    //    non-reuse single-graph bucket with qsa_scores_tokens = 0.
    assert_eq!(qsa::visible_blocks(2047), 512);
    let drafts = step_at_new_base_pos(&mut drafter, 2047, Some(&[20, 21, 22, 23]));
    assert_eq!(drafts, vec![vec![20, 21, 22, 23]]);
    assert_eq!(drafter.base_position(slot), 2047);
    assert_eq!(drafter.executor().mtp_chain_graphs.len(), 1);
    let key_2047 = *drafter.executor().mtp_chain_graphs.keys().next().unwrap();
    assert!(!key_2047.qsa_reuse_selection);
    assert_eq!(key_2047.qsa_scores_tokens, 0);
    assert!(!key_2047.qsa_decode_cuda);

    // 2. new_base_pos = 2049 -> visible_blocks = 512 (<= 512), chain 2050..=2052 straddles
    //    visible 512 -> 513: single-graph must cleanly fall back without capturing a chain graph.
    assert_eq!(qsa::visible_blocks(2049), 512);
    let fallback_512 = step_at_new_base_pos(&mut drafter, 2049, None);
    assert_eq!(fallback_512.len(), 1);
    assert_eq!(fallback_512[0].len(), 4);
    assert_eq!(drafter.base_position(slot), 2049);
    assert_eq!(
        drafter.executor().mtp_chain_graphs.len(),
        1,
        "straddling visible 512->513 must fall back cleanly without capturing a new chain graph"
    );
    assert!(
        mock::captured_launches()
            .iter()
            .all(|l| l.name != topk_cuda::CHAIN_LINK_V2_KERNEL),
        "fallback round must not capture a chained single-graph step"
    );

    // 3. new_base_pos = 2050 -> visible_blocks = 512 (<= 512), chain 2051..=2053 (visible = 513):
    //    absorb did not run top-512 select, so reuse MUST remain off while chain scores + selects.
    assert_eq!(qsa::visible_blocks(2050), 512);
    let drafts = step_at_new_base_pos(&mut drafter, 2050, Some(&[30, 31, 32, 33]));
    assert_eq!(drafts, vec![vec![30, 31, 32, 33]]);
    assert_eq!(drafter.base_position(slot), 2050);
    assert!(
        drafter
            .executor()
            .mtp_chain_graphs
            .keys()
            .all(|k| !k.qsa_reuse_selection),
        "new_base_pos=2050 (visible=512) must not activate qsa_reuse_selection"
    );
    assert!(
        drafter
            .executor()
            .mtp_chain_graphs
            .keys()
            .any(|k| !k.qsa_reuse_selection && k.qsa_scores_tokens > 0 && !k.qsa_decode_cuda),
        "new_base_pos=2050 must capture a non-reuse chain graph with scores+select enabled"
    );
    let cap_2050 = mock::captured_launches();
    let chain_start_2050 = cap_2050
        .iter()
        .position(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
        .expect("chain link v2 captured at new_base_pos=2050");
    let chain_2050 = &cap_2050[chain_start_2050..];
    assert!(
        chain_2050
            .iter()
            .any(|l| l.name == qsa_scores_cuda::SCORES_M1_KERNEL),
        "non-reuse chain at new_base_pos=2050 must run qsa_index_scores_m1_cuda"
    );
    assert!(
        chain_2050.iter().any(|l| l.name == qsa_cuda::SELECT_KERNEL),
        "non-reuse chain at new_base_pos=2050 must run qsa_select_cuda"
    );

    // 4. new_base_pos = 2051 -> visible_blocks = 513 (> 512), chain 2052..=2054 (visible = 513):
    //    exact activation boundary for qsa_reuse_selection (< DECODE_CUDA_MIN_POS = 4096).
    assert_eq!(qsa::visible_blocks(2051), 513);
    let drafts = step_at_new_base_pos(&mut drafter, 2051, Some(&[40, 41, 42, 43]));
    assert_eq!(drafts, vec![vec![40, 41, 42, 43]]);
    assert_eq!(drafter.base_position(slot), 2051);
    let reuse_keys_pre: Vec<_> = drafter
        .executor()
        .mtp_chain_graphs
        .keys()
        .filter(|k| k.qsa_reuse_selection)
        .copied()
        .collect();
    assert_eq!(
        reuse_keys_pre.len(),
        1,
        "new_base_pos=2051 (visible=513) must activate qsa_reuse_selection"
    );
    assert_eq!(reuse_keys_pre[0].qsa_scores_tokens, 0);
    assert!(!reuse_keys_pre[0].qsa_decode_cuda);
    let cap_2051 = mock::captured_launches();
    let chain_start_2051 = cap_2051
        .iter()
        .position(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
        .expect("chain link v2 captured at new_base_pos=2051");
    let chain_2051 = &cap_2051[chain_start_2051..];
    assert!(
        chain_2051
            .iter()
            .all(|l| !l.name.contains("index_scores") && !l.name.contains("qsa_select")),
        "reuse chain at new_base_pos=2051 must skip index_scores and qsa_select"
    );
    assert!(
        chain_2051
            .iter()
            .all(|l| l.name != qsa_prefill_cuda::SPLIT_KERNEL),
        "chain below DECODE_CUDA_MIN_POS=4096 must stay on Triton QSA attention"
    );

    // 5. new_base_pos = 4094 -> chain 4095..=4097 straddles DECODE_CUDA_MIN_POS (4095 -> 4096):
    //    even with reuse active, decode_cuda/splits mismatch must cleanly fall back.
    assert_eq!(qsa_prefill_cuda::DECODE_CUDA_MIN_POS, 4096);
    let graphs_before_4094 = drafter.executor().mtp_chain_graphs.len();
    let fallback_4096 = step_at_new_base_pos(&mut drafter, 4094, None);
    assert_eq!(fallback_4096.len(), 1);
    assert_eq!(fallback_4096[0].len(), 4);
    assert_eq!(drafter.base_position(slot), 4094);
    assert_eq!(
        drafter.executor().mtp_chain_graphs.len(),
        graphs_before_4094,
        "straddling DECODE_CUDA_MIN_POS (4095->4096) must fall back cleanly"
    );

    // 6. new_base_pos = 4095 -> chain 4096..=4098 (all >= DECODE_CUDA_MIN_POS):
    //    reuse activates on the CUDA decode attention bucket (32 splits); new_base_pos = 4096
    //    (chain 4097..=4099) reuses the exact same captured chain graph.
    let drafts_4095 = step_at_new_base_pos(&mut drafter, 4095, Some(&[50, 51, 52, 53]));
    assert_eq!(drafts_4095, vec![vec![50, 51, 52, 53]]);
    assert_eq!(drafter.base_position(slot), 4095);
    let reuse_cuda_keys: Vec<_> = drafter
        .executor()
        .mtp_chain_graphs
        .keys()
        .filter(|k| k.qsa_reuse_selection && k.qsa_decode_cuda)
        .copied()
        .collect();
    assert_eq!(reuse_cuda_keys.len(), 1);
    assert_eq!(reuse_cuda_keys[0].qsa_scores_tokens, 0);
    assert_eq!(reuse_cuda_keys[0].qsa_splits, 32);
    let cap_4095 = mock::captured_launches();
    let chain_start_4095 = cap_4095
        .iter()
        .position(|l| l.name == topk_cuda::CHAIN_LINK_V2_KERNEL)
        .expect("chain link v2 captured at new_base_pos=4095");
    let chain_4095 = &cap_4095[chain_start_4095..];
    assert!(
        chain_4095
            .iter()
            .all(|l| !l.name.contains("index_scores") && !l.name.contains("qsa_select")),
        "reuse chain at new_base_pos=4095 must skip index_scores and qsa_select"
    );
    assert!(
        chain_4095
            .iter()
            .any(|l| l.name == qsa_prefill_cuda::SPLIT_KERNEL && l.grid == [1, 32, 2]),
        "chain at >= DECODE_CUDA_MIN_POS must launch qsa_prefill_attn_split_cuda with 32 splits"
    );

    let graphs_before_4096 = drafter.executor().mtp_chain_graphs.len();
    let drafts_4096 = step_at_new_base_pos(&mut drafter, 4096, Some(&[60, 61, 62, 63]));
    assert_eq!(drafts_4096, vec![vec![60, 61, 62, 63]]);
    assert_eq!(drafter.base_position(slot), 4096);
    assert_eq!(
        drafter.executor().mtp_chain_graphs.len(),
        graphs_before_4096,
        "new_base_pos=4096 must reuse the 4095 CUDA decode reuse chain graph"
    );

    drafter.release(slot).unwrap();
}

fn topk_cuda_kernels_v6() -> Directory {
    let dir = Directory::new();
    topk_cuda::write_mock_pack_v6(&dir.0);
    dir
}

fn topk_cuda_kernels_v7() -> Directory {
    let dir = Directory::new();
    topk_cuda::write_mock_pack_v7(&dir.0);
    dir
}

#[test]
fn wave_d12_fast_presence_topk20_dispatches_graphs_avoids_double_penalty_and_falls_back() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_v6 = topk_cuda_kernels_v6();
    let topk_v7 = topk_cuda_kernels_v7();

    // 1. Default off, requires --fast-draft-sampling, and rejects legacy v6 pack when on.
    assert!(!ExecutorOptions::default().fast_presence_topk20);
    assert!(matches!(
        load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                fast_draft_sampling: false,
                fast_presence_topk20: true,
                ..ExecutorOptions::default()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--fast-presence-topk20")
    ));
    assert!(matches!(
        load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                fast_draft_sampling: true,
                fast_presence_topk20: true,
                topk_cuda_kernels: Some(topk_v6.0.clone()),
                ..ExecutorOptions::default()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains(topk_cuda::SPLIT20_PENALIZED_KERNEL)
    ));
    // Legacy v6 pack stays 100% compatible when --fast-presence-topk20 is off.
    let legacy_ok = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            fast_draft_sampling: true,
            fast_presence_topk20: false,
            topk_cuda_kernels: Some(topk_v6.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(!legacy_ok.topk_cuda.as_ref().unwrap().has_penalized_topk20());
    assert!(legacy_ok.presence_topk.is_none());
    drop(legacy_ok);

    // 2. Load v7 pack with --fast-presence-topk20 + --cuda-graph.
    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            fast_presence_topk20: true,
            topk_cuda_kernels: Some(topk_v7.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(executor1.topk_cuda.as_ref().unwrap().has_penalized_topk20());
    // Lazily allocated: 0 B before any eligible presence-penalized slot is configured.
    assert!(executor1.presence_topk.is_none());

    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
    }

    // 3. Configure solo slot `a` with model-card presence penalty + top_k=1 so we can
    //    assert BOTH kernel dispatch AND no double-penalty on the host!
    //    Token 6 is fed as row 0's input (at position 3 == reply_start -> already seen!).
    //    Mock GPU output already subtracted presence_penalty=1.5 once:
    //      token 6: raw 4.0 -> 2.5; token 7: raw 2.0 -> 2.0.
    //    If the host mistakenly subtracted 1.5 a second time, token 6 would become 1.0 < 2.0
    //    and emit 7 instead of 6!
    generator
        .set_sampling(
            a,
            Sampling {
                temperature: 0.7,
                top_k: 1,
                top_p: 0.8,
                presence_penalty: 1.5,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: 11,
            },
            3,
        )
        .unwrap();
    assert!(generator.rank1_executor().presence_topk.is_some());

    let drafts = [6, 1, 2, 3];
    let argmax = [6, 1, 2, 3, 4];
    let row_penalized: &[(i32, f32)] = &[(6, 2.5), (7, 2.0)];
    let row_other = |id: i32| vec![(id, 3.0_f32)];
    let (r1, r2, r3, r4) = (row_other(1), row_other(2), row_other(3), row_other(4));

    queue_verify_argmax(&generator, &argmax);
    queue_topk(&generator, &[row_penalized, &r1, &r2, &r3, &r4]);
    mock::clear_launches();
    let out1 = generator.verify_step(&[(a, 6, &drafts)]).unwrap();
    // Row 0 emitted 6 (no double penalty!) -> draft[0]=6 accepted!
    assert_eq!(out1[0].accepted.emitted[0], 6);
    assert_eq!(out1[0].accepted.count, 4);
    let launches = mock::launches();
    let pen_split = launches
        .iter()
        .find(|l| l.name == topk_cuda::SPLIT20_PENALIZED_KERNEL)
        .expect(
            "solo Rank-1 presence_penalty top_k<=20 must dispatch lm_topk20_penalized_split_cuda",
        );
    assert_eq!(pen_split.grid, [64, 5, 1]);
    assert_eq!(pen_split.block, [256, 1, 1]);
    assert_eq!(pen_split.arguments[6], 1, "has_step_tokens must be 1");
    assert_eq!(
        pen_split.arguments[7], VOCAB_SIZE as u64,
        "V must be VOCAB_SIZE"
    );
    let pen_merge = launches
        .iter()
        .find(|l| l.name == topk_cuda::MERGE20_PENALIZED_KERNEL)
        .expect(
            "solo Rank-1 presence_penalty top_k<=20 must dispatch lm_topk20_penalized_merge_cuda",
        );
    assert_eq!(pen_merge.grid, [5, 1, 1]);
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT_KERNEL));
    assert!(launches.iter().all(|l| l.name != topk_cuda::SPLIT20_KERNEL));
    let buckets_after_first = generator.rank1_executor().graph_bucket_count();

    // Verify commit updated the slot's presence bitmask for accepted reply tokens [6, 6, 1, 2, 3].
    let mask = generator.rank1_executor().samplers[a.rank1.slot_index()]
        .as_ref()
        .unwrap()
        .presence_mask()
        .unwrap();
    for tok in [6usize, 1, 2, 3] {
        assert_ne!(
            (mask[tok >> 5] >> (tok & 31)) & 1,
            0,
            "committed reply token {tok} must be set in host presence_mask"
        );
    }

    // 4. Second solo verify step with a DIFFERENT presence_penalty (2.0 instead of 1.5,
    //    top_k=20 model-card regime) must REPLAY the exact same captured CUDA graph bucket!
    generator
        .set_sampling(
            a,
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.8,
                presence_penalty: 2.0,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: 12,
            },
            3,
        )
        .unwrap();
    queue_verify_argmax(&generator, &argmax);
    queue_topk(&generator, &[row_penalized, &r1, &r2, &r3, &r4]);
    mock::clear_launches();
    generator.verify_step(&[(a, 4, &drafts)]).unwrap();
    assert_eq!(
        generator.rank1_executor().graph_bucket_count(),
        buckets_after_first,
        "changing presence_penalty must reuse the same captured CUDA graph bucket"
    );
    assert!(
        mock::launches()
            .iter()
            .all(|l| l.name != topk_cuda::SPLIT20_PENALIZED_KERNEL),
        "second step must replay captured graph without eager kernel launches"
    );

    // 5. Batched c2+ (`requests.len() == 2`) must seamlessly fall back to lm_topk_split_cuda!
    let other = [5, 6, 7, 0];
    let argmax2 = [6, 1, 2, 3, 4, 5, 6, 7, 0, 4];
    queue_verify_argmax(&generator, &argmax2);
    queue_topk(
        &generator,
        &[row_penalized, &r1, &r2, &r3, &r4, &[], &[], &[], &[], &[]],
    );
    mock::clear_launches();
    generator
        .verify_step(&[(a, 4, &drafts), (b, 4, &other)])
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches.iter().any(|l| l.name == topk_cuda::SPLIT_KERNEL),
        "c2+ batch with presence_penalty must fall back to full lm_topk_split_cuda"
    );
    assert!(launches.iter().any(|l| l.name == topk_cuda::MERGE_KERNEL));
    assert!(
        launches
            .iter()
            .all(|l| l.name != topk_cuda::SPLIT20_PENALIZED_KERNEL)
    );

    // 6. Solo c1 with frequency_penalty != 0 or top_k > 20 must fall back to lm_topk_split_cuda;
    //    solo c1 with presence_penalty == 0 uses unpenalized lm_topk20_split_cuda.
    let short_drafts = [6, 1, 2];
    let short_argmax = [6, 1, 2, 4];
    for (label, sampling, expected_split) in [
        (
            "frequency_penalty active",
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.8,
                presence_penalty: 1.5,
                frequency_penalty: 0.2,
                repetition_penalty: 1.0,
                seed: 13,
            },
            topk_cuda::SPLIT_KERNEL,
        ),
        (
            "top_k > 20",
            Sampling {
                temperature: 0.7,
                top_k: 21,
                top_p: 0.8,
                presence_penalty: 1.5,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: 14,
            },
            topk_cuda::SPLIT_KERNEL,
        ),
        (
            "presence_penalty == 0 uses unpenalized topk20",
            Sampling {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: 15,
            },
            topk_cuda::SPLIT20_KERNEL,
        ),
    ] {
        generator.set_sampling(a, sampling, 3).unwrap();
        if label == "top_k > 20" {
            let d2 = [6, 1];
            let am2 = [6, 1, 4];
            queue_verify_argmax(&generator, &am2);
            queue_topk(&generator, &[row_penalized, &r1, &r4]);
            mock::clear_launches();
            generator.verify_step(&[(a, 4, &d2)]).unwrap();
        } else {
            queue_verify_argmax(&generator, &short_argmax);
            queue_topk(&generator, &[row_penalized, &r1, &r2, &r4]);
            mock::clear_launches();
            generator.verify_step(&[(a, 4, &short_drafts)]).unwrap();
        }
        let launches = mock::launches();
        assert!(
            launches.iter().any(|l| l.name == expected_split),
            "{label}: expected {expected_split}"
        );
        assert!(
            launches
                .iter()
                .all(|l| l.name != topk_cuda::SPLIT20_PENALIZED_KERNEL),
            "{label}: must not dispatch lm_topk20_penalized_split_cuda"
        );
    }
}

#[test]
fn prefill_dequant_cache_accounts_resident_and_peak_and_only_dequants_misses() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let dense = marlin_dense_kernels_with_p1();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        marlin_dense_dequant_cublas: true,
        int8_projections: vec![Int8ProjectionFamily::GdnOut],
        int8_projections_replace: true,
        max_step_tokens: Some(512),
        ..ExecutorOptions::default()
    };
    let dequants = || {
        mock::launches()
            .into_iter()
            .filter(|l| l.name == marlin_dense::DEQUANT_BF16)
            .collect::<Vec<_>>()
    };
    let peak = |opts: &ExecutorOptions| {
        mock::set_memory_info(0, 64 << 30);
        let allocated = mock::allocated_bytes();
        let error = load_with(&ctx, &package, &directory, opts).err().unwrap();
        assert_eq!(mock::allocated_bytes(), allocated);
        mock::set_memory_info(64 << 30, 64 << 30);
        let ExecutorError::DeviceMemory { footprint, .. } = error else {
            panic!("{error}")
        };
        footprint.total()
    };
    let base_peak = peak(&options);
    let base = load_with(&ctx, &package, &directory, &options).unwrap();
    let base_resident = base.footprint().allocated();
    let base_allocated = mock::allocated_bytes();
    assert_eq!(base.prefill_dequant_cache_bytes(), 0);
    drop(base);

    // qkvz is 80 MiB and gdn_out is 30 MiB. Unused allowance never incurs a charge.
    for (mib, used, hits) in [
        (0, 0, 0),
        (29, 0, 0),
        (31, 30, 1),
        (81, 80, 1),
        (110, 110, 2),
    ] {
        let opts = ExecutorOptions {
            prefill_dequant_cache_mib: mib,
            ..options.clone()
        };
        assert_eq!(peak(&opts), base_peak + (used << 20));
        mock::clear_launches();
        let allocated_before_load = mock::allocated_bytes();
        let mut exec = load_with(&ctx, &package, &directory, &opts).unwrap();
        assert_eq!(dequants().len(), hits);
        assert_eq!(exec.prefill_dequant_cache_bytes(), used << 20);
        assert_eq!(exec.footprint().allocated(), base_resident + (used << 20));
        assert_eq!(
            mock::allocated_bytes() - allocated_before_load,
            base_allocated + (used << 20)
        );
        let request = exec.acquire().unwrap();
        exec.initialize_fresh(request).unwrap();
        mock::clear_launches();
        exec.bench_step_prefill(&[decode(request, 512)]).unwrap();
        let misses = dequants();
        assert_eq!(misses.len(), 2 - hits);
        if hits == 1 {
            assert_eq!(
                misses[0].grid[0],
                if used == 30 { 16384 / 64 } else { 2560 / 64 }
            );
        }
    }
    // A peer can use an odd number of bytes on the same physical device. Do
    // not round its usage down to a whole MiB and overcommit the remaining 30 MiB.
    for (reserved, expected) in [(80 << 20, 30 << 20), ((80 << 20) + 1, 0)] {
        let opts = ExecutorOptions {
            prefill_dequant_cache_mib: 110,
            ..options.clone()
        };
        let (peer, _) = Layer0Executor::load_validated_impl(
            &ctx,
            ExecutionPackage::parse(&package)
                .unwrap()
                .validate()
                .unwrap(),
            &directory.0,
            false,
            &opts,
            0.0,
            None,
            None,
            reserved,
        )
        .unwrap();
        assert_eq!(peer.prefill_dequant_cache_bytes(), expected);
    }
}

#[test]
fn wave_p1_marlin_dense_dequant_cublas_and_batch_decode() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let dense_p1 = marlin_dense_kernels_with_p1();

    // 0. Both Wave P1 flags are strictly opt-in (default = false).
    assert!(!ExecutorOptions::default().marlin_dense_dequant_cublas);
    assert!(!ExecutorOptions::default().marlin_dense_batch_decode);

    let base_opts = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_p1.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        int8_projections: vec![Int8ProjectionFamily::GdnOut],
        int8_projections_replace: true,
        max_step_tokens: Some(512),
        ..ExecutorOptions::default()
    };

    // 1. Option validation: both require W8a16Backend::Marlin; dequant-cublas also requires cuBLASLt.
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                w8a16_backend: W8a16Backend::Triton,
                int8_projections: Vec::new(),
                int8_projections_replace: false,
                marlin_dense_batch_decode: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-batch-decode")
    ));
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                w8a16_backend: W8a16Backend::Triton,
                int8_projections: Vec::new(),
                int8_projections_replace: false,
                marlin_dense_dequant_cublas: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-dequant-cublas")
    ));
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                gemm: GemmBackend::Triton,
                marlin_dense_dequant_cublas: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--marlin-dense-dequant-cublas")
    ));

    // 2. VRAM budget accounting:
    //    - batch_decode alone adds 0 B.
    //    - dequant_cublas on a GDN rank adds exactly 16384 * 2560 * 2 B (80 MiB).
    let mut off_exec = load_with(&ctx, &package, &directory, &base_opts).unwrap();
    let mut batch_only_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_batch_decode: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    assert_eq!(
        batch_only_exec.footprint().step_scratch,
        off_exec.footprint().step_scratch,
        "--marlin-dense-batch-decode must add 0 B scratch VRAM"
    );

    let mut p1_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_dequant_cublas: true,
            marlin_dense_batch_decode: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    assert_eq!(
        p1_exec.footprint().step_scratch - off_exec.footprint().step_scratch,
        16_384 * 2_560 * 2,
        "--marlin-dense-dequant-cublas on GDN rank must add exactly 80 MiB scratch VRAM"
    );

    // 3. Co-resident MTP drafter shares Rank 1's 80 MiB scratch buffer (0 B extra VRAM!).
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let mtp_package = mtp_package_with_fc_weights(&records);
    let qsa = qsa_kernels();
    let mtp_base = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        mtp_fc_w8a16: true,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_p1.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        ..ple_options(&mtp_package, &glue_dir)
    };
    let mtp_off = load_range(&ctx, &mtp_package, &directory, &mtp_base).unwrap();
    let mtp_standalone = load_range(
        &ctx,
        &mtp_package,
        &directory,
        &ExecutorOptions {
            marlin_dense_dequant_cublas: true,
            marlin_dense_batch_decode: true,
            ..mtp_base.clone()
        },
    )
    .unwrap();
    assert_eq!(
        mtp_standalone.footprint().step_scratch - mtp_off.footprint().step_scratch,
        2_560 * 2_560 * 2,
        "standalone MTP drafter dequant scratch must size to 2560*2560*2 (12.5 MiB)"
    );
    let shared_scratch = p1_exec
        .shared_marlin_dense_dequant_scratch()
        .expect("Rank 1 exposes reusable dequant scratch");
    let (mtp_shared, _) = Layer0Executor::load_validated_impl(
        &ctx,
        ExecutionPackage::parse(&mtp_package)
            .unwrap()
            .validate()
            .unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            marlin_dense_dequant_cublas: true,
            marlin_dense_batch_decode: true,
            ..mtp_base
        },
        0.0,
        None,
        Some(shared_scratch),
        0,
    )
    .unwrap();
    assert_eq!(
        mtp_shared.footprint().step_scratch,
        mtp_off.footprint().step_scratch,
        "shared MTP drafter dequant scratch must add 0 B VRAM on top of Rank 1"
    );
    assert_eq!(
        mtp_shared
            .marlin_dense
            .as_ref()
            .unwrap()
            .dequant_bf16_buffer()
            .unwrap()
            .raw_address(),
        p1_exec
            .marlin_dense
            .as_ref()
            .unwrap()
            .dequant_bf16_buffer()
            .unwrap()
            .raw_address(),
        "MTP drafter must reuse Rank 1's exact dequant_bf16 device pointer"
    );

    // 4. Wave P1a dispatch at M=512 prefill: dequant + cuBLASLt on in_proj_qkvz and gdn_out,
    //    zero marlin_dense_u8_* launches; OFF keeps marlin_dense_u8_* with zero dequant launches.
    let req_p1 = p1_exec.acquire().unwrap();
    p1_exec.initialize_fresh(req_p1).unwrap();
    mock::clear_launches();
    let _ = p1_exec.bench_step_prefill(&[decode(req_p1, 512)]).unwrap();
    let p1_prefill = mock::launches();
    let dequant_launches: Vec<_> = p1_prefill
        .iter()
        .filter(|l| l.name == marlin_dense::DEQUANT_BF16)
        .collect();
    assert_eq!(
        dequant_launches.len(),
        2,
        "M=512 GDN layer must dequant in_proj_qkvz and gdn_out: {dequant_launches:?}"
    );
    assert_eq!(dequant_launches[0].grid, [16_384 / 64, 2_560 / 64, 1]);
    assert_eq!(dequant_launches[0].block, [128, 1, 1]);
    assert_eq!(dequant_launches[1].grid, [2_560 / 64, 6_144 / 64, 1]);
    assert_eq!(dequant_launches[1].block, [128, 1, 1]);
    assert!(
        p1_prefill
            .iter()
            .all(|l| !l.name.starts_with("marlin_dense_u8_")),
        "M=512 with P1a on GDN layer must route all Marlin dense GEMMs via dequant+cuBLASLt"
    );

    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    mock::clear_launches();
    let _ = off_exec
        .bench_step_prefill(&[decode(req_off, 512)])
        .unwrap();
    let off_prefill = mock::launches();
    assert!(
        off_prefill
            .iter()
            .all(|l| l.name != marlin_dense::DEQUANT_BF16),
        "M=512 with P1a OFF must never launch marlin_dense_dequant_bf16_cuda"
    );
    assert!(
        off_prefill
            .iter()
            .any(|l| l.name.starts_with("marlin_dense_u8_")),
        "M=512 with P1a OFF must run Marlin dense GEMM"
    );

    // 5. Wave P1b dispatch at M=16 (9..=64): multi-CTA s3 on wide in_proj_qkvz and sk4 on gdn_out.
    let req_m16 = batch_only_exec.acquire().unwrap();
    batch_only_exec.initialize_fresh(req_m16).unwrap();
    mock::clear_launches();
    let _ = batch_only_exec
        .bench_step_prefill(&[decode(req_m16, 16)])
        .unwrap();
    let m16_launches: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert_eq!(
        m16_launches.len(),
        2,
        "expected 2 Marlin dense launches at M=16"
    );
    assert_eq!(m16_launches[0].name, "marlin_dense_u8_m16_k64_n128_t128_s3");
    assert_eq!(m16_launches[0].grid, [128, 1, 1]);
    assert_eq!(m16_launches[0].shared_memory_bytes, 31_488);
    assert_eq!(
        m16_launches[1].name,
        "marlin_dense_u8_m16_k128_n64_t128_s3_sk4"
    );
    assert_eq!(m16_launches[1].grid, [160, 1, 1]);
    assert_eq!(m16_launches[1].shared_memory_bytes, 37_248);

    // 6. M <= 8 (M=1 decode and M=6 verify) dispatch is bit-exact untouched when P1b is enabled vs disabled.
    let mut off_m8_exec = load_with(&ctx, &package, &directory, &base_opts).unwrap();
    let mut p1b_m8_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_batch_decode: true,
            ..base_opts
        },
    )
    .unwrap();
    let req_off = off_m8_exec.acquire().unwrap();
    off_m8_exec.initialize_fresh(req_off).unwrap();
    let req_p1b = p1b_m8_exec.acquire().unwrap();
    p1b_m8_exec.initialize_fresh(req_p1b).unwrap();

    // M = 1 (c1 decode)
    mock::clear_launches();
    let _ = off_m8_exec.step(&[decode(req_off, 1)]).unwrap();
    let off_m1: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .map(|l| (l.name, l.grid, l.block, l.shared_memory_bytes))
        .collect();
    mock::clear_launches();
    let _ = p1b_m8_exec.step(&[decode(req_p1b, 1)]).unwrap();
    let p1b_m1: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .map(|l| (l.name, l.grid, l.block, l.shared_memory_bytes))
        .collect();
    assert!(!off_m1.is_empty());
    assert_eq!(
        p1b_m1, off_m1,
        "M=1 decode dispatch must remain bit-exact identical with --marlin-dense-batch-decode"
    );

    // M = 6 (<= 8 verify)
    let req_off_m6 = off_m8_exec.acquire().unwrap();
    off_m8_exec.initialize_fresh(req_off_m6).unwrap();
    let req_p1b_m6 = p1b_m8_exec.acquire().unwrap();
    p1b_m8_exec.initialize_fresh(req_p1b_m6).unwrap();
    mock::clear_launches();
    let _ = off_m8_exec
        .bench_step_prefill(&[decode(req_off_m6, 6)])
        .unwrap();
    let off_m6: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .map(|l| (l.name, l.grid, l.block, l.shared_memory_bytes))
        .collect();
    mock::clear_launches();
    let _ = p1b_m8_exec
        .bench_step_prefill(&[decode(req_p1b_m6, 6)])
        .unwrap();
    let p1b_m6: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_dense_u8_"))
        .map(|l| (l.name, l.grid, l.block, l.shared_memory_bytes))
        .collect();
    assert!(!off_m6.is_empty());
    assert_eq!(
        p1b_m6, off_m6,
        "M=6 (<= 8) dispatch must remain bit-exact identical with --marlin-dense-batch-decode"
    );

    // 7. lm_head (248320 x 2560 > 80 MiB cap) is NEVER dequantized by P1a even at M >= 512.
    let weights_dir = Directory::new();
    let first_word = [0u8, 0u8];
    std::fs::write(weights_dir.0.join("lm_head.bin"), first_word).unwrap();
    let lm_head_bytes = (VOCAB_SIZE * HIDDEN_SIZE * 2) as u64;
    let zero_tail = lm_head_bytes - first_word.len() as u64;
    let mut head_tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .map(|spec| {
            (
                format!("layers.47.{}", spec.name),
                spec.dtype,
                vec![1],
                vec![0; spec.dtype.byte_width() as usize],
            )
        })
        .collect();
    for spec in HEAD_TENSOR_SPECS {
        if spec.name == "lm_head.weight" {
            continue;
        }
        head_tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    let head_pkg = build_package(
        &head_tensors,
        &[
            "shape gdn_decode 47 1 16 4".to_owned(),
            format!(
                "device_tensor lm_head.weight bf16 {VOCAB_SIZE},{HIDDEN_SIZE} row-major 1 {zero_tail}"
            ),
            format!(
                "device_range lm_head.weight lm_head.bin 0 {} {}",
                first_word.len(),
                digest_hex(sha256(&first_word).as_bytes())
            ),
            "provenance lm_head.weight host-copy synthetic.source".to_owned(),
        ],
    );
    let head_opts = ExecutorOptions {
        final_head: true,
        host_dir: Some(weights_dir.0.clone()),
        gemm: GemmBackend::MockCublas,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_p1.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        marlin_dense_dequant_cublas: true,
        int8_projections: vec![Int8ProjectionFamily::LmHead],
        int8_projections_replace: true,
        max_step_tokens: Some(512),
        ..ExecutorOptions::default()
    };
    let (head_opts, _) = open_host_tensors(&head_pkg, &head_opts).unwrap();
    let head_exec = load_with(&ctx, &head_pkg, &directory, &head_opts).unwrap();
    assert_eq!(
        head_exec
            .marlin_dense
            .as_ref()
            .unwrap()
            .dequant_bf16_buffer()
            .unwrap()
            .len(),
        16_384 * 2_560,
        "lm_head must never expand the 80 MiB dequant scratch cap"
    );
    mock::clear_launches();
    let handled = head_exec
        .try_launch_quantized_projection_on(
            &head_exec.stream,
            &head_exec.scratch.normed,
            0,
            "lm_head.weight",
            &head_exec.scratch.head_logits,
            512,
            VOCAB_SIZE as u32,
            HIDDEN_SIZE as u32,
        )
        .unwrap();
    assert!(handled, "lm_head must dispatch via int8 Marlin projection");
    let head_launches = mock::launches();
    assert!(
        head_launches
            .iter()
            .all(|l| l.name != marlin_dense::DEQUANT_BF16),
        "lm_head (248320 x 2560 > 80 MiB) must NEVER dequantize via P1a: {head_launches:?}"
    );
    assert!(
        head_launches
            .iter()
            .any(|l| l.name.starts_with("marlin_dense_u8_") && l.arguments[10] == VOCAB_SIZE as u64),
        "lm_head must remain on Marlin dense GEMM"
    );

    // The grouped head dequantizes successive N panels into the same 80 MiB.
    let v4b = super::marlin_v4b::marlin_dense_kernels_v4b();
    let w4 = load_with(
        &ctx,
        &head_pkg,
        &directory,
        &ExecutorOptions {
            marlin_dense_kernels: Some(v4b.0.clone()),
            int4_projections: vec![Int8ProjectionFamily::LmHead],
            int4_projections_replace: true,
            int8_projections: Vec::new(),
            int8_projections_replace: false,
            ..head_opts
        },
    )
    .unwrap();
    let output = ctx.allocate::<u16>(512 * VOCAB_SIZE).unwrap();
    use crate::cuda::cublaslt::mock::{self as blas_mock, Call};
    blas_mock::clear_calls();
    mock::clear_launches();
    assert!(
        w4.try_launch_quantized_projection_on(
            &w4.stream,
            &w4.scratch.normed,
            0,
            "lm_head.weight",
            &output,
            512,
            VOCAB_SIZE as u32,
            HIDDEN_SIZE as u32
        )
        .unwrap()
    );
    let panels: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name == marlin_dense::DEQUANT_U4)
        .collect();
    assert_eq!(panels.len(), VOCAB_SIZE.div_ceil(16_384));
    let calls = blas_mock::calls();
    assert_eq!(
        calls
            .iter()
            .filter(|c| matches!(c, Call::Matmul { .. }))
            .count(),
        panels.len()
    );
    for width in [16_384, VOCAB_SIZE % 16_384] {
        assert!(calls.iter().any(
            |c| matches!(c, Call::LayoutCreate { rows, cols: 512, ld, .. }
            if *rows == width as u64 && *ld == VOCAB_SIZE as i64)
        ));
    }
    for (index, panel) in panels.iter().enumerate() {
        let first = (index * 16_384) as u64;
        assert_eq!(
            &panel.arguments[3..6],
            &[
                (VOCAB_SIZE as u64 - first).min(16_384),
                HIDDEN_SIZE as u64,
                VOCAB_SIZE as u64
            ]
        );
        assert_eq!(panel.arguments[0] - panels[0].arguments[0], first * 8);
        assert_eq!(panel.arguments[1] - panels[0].arguments[1], first * 2);
        assert_eq!(panel.arguments[2], panels[0].arguments[2]);
    }
}

fn topk_cuda_kernels_v8() -> Directory {
    let directory = Directory::new();
    topk_cuda::write_mock_pack_v8(&directory.0);
    directory
}

/// Wave P4b (`--fast-batch-topk`):
/// 1. Validates load-time prerequisites and rejects `topk_cuda_v7` cleanly while keeping
///    `v7` 100% compatible with `0 B` VRAM delta when `--fast-batch-topk` is OFF.
/// 2. Keeps `batch_presence_topk` lazily allocated (`None` before sampling, `< 0.5 MiB` when ON).
/// 3. Leaves `v13` `c1` (`batch == 1, M <= 8`) 100% untouched on `lm_topk20_penalized_split_cuda`.
/// 4. Dispatches `lm_topk20_penalized_batch_split_cuda` + `lm_topk20_penalized_merge_cuda` for
///    multi-slot `c4` (`M = 20`) with mixed presence penalties + greedy slots, avoids double
///    penalty (`presence_already_applied`), replays captured CUDA graph, and verifies versioned
///    bitmask sync/invalidation across `commit`, `set_sampling`, and `release`.
/// 5. Dispatches Split-V `lm_argmax_{split,merge}_cuda` for greedy `M = 20` and `M = 40` under
///    `--fast-batch-topk` (`splits = 4`), while keeping default OFF on Triton `lm_argmax`.
#[test]
fn wave_p4b_fast_batch_topk_dispatches_m64_argmax_and_multi_slot_presence_and_keeps_c1_untouched() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let ple_dir = embedding_directory();
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v7 = topk_cuda_kernels_v7();
    let topk_v8 = topk_cuda_kernels_v8();

    // Exact GPU 1 VRAM budget check (< 0.5 MiB for P4b alone, < 1 MiB combined with P4a).
    assert!(
        BatchPresenceTopkBuffers::device_bytes() < 512 * 1024,
        "BatchPresenceTopkBuffers must stay < 0.5 MiB, got {} B",
        BatchPresenceTopkBuffers::device_bytes()
    );
    assert!(
        MtpBatchChainBuffers::device_bytes() + BatchPresenceTopkBuffers::device_bytes()
            < 1024 * 1024,
        "Combined P4a + P4b GPU 1 VRAM must stay < 1 MiB"
    );

    // 1. Load validation: --fast-batch-topk requires --fast-draft-sampling and topk_cuda_v8.
    assert!(matches!(
        load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                fast_draft_sampling: false,
                fast_batch_topk: true,
                ..ExecutorOptions::default()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--fast-batch-topk")
    ));
    assert!(matches!(
        load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                fast_draft_sampling: true,
                fast_batch_topk: true,
                topk_cuda_kernels: Some(topk_v7.0.clone()),
                ..ExecutorOptions::default()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains(topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL)
    ));
    // Legacy v7 pack loads cleanly with 0 B extra VRAM when --fast-batch-topk is OFF.
    let v7_off = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            fast_draft_sampling: true,
            fast_batch_topk: false,
            topk_cuda_kernels: Some(topk_v7.0.clone()),
            slots: Some(8),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(v7_off.batch_presence_topk.is_none());
    let v7_off_allocated = v7_off.footprint().allocated();
    drop(v7_off);

    // 2. Load v8 pack with --fast-batch-topk + --fast-presence-topk20 + --fast-argmax-cuda.
    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph: true,
            fast_draft_sampling: true,
            slots: Some(8),
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            cuda_graph: true,
            fast_draft_sampling: true,
            fast_argmax_cuda: true,
            fast_presence_topk20: true,
            fast_batch_topk: true,
            topk_cuda_kernels: Some(topk_v8.0.clone()),
            slots: Some(8),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        executor1
            .topk_cuda
            .as_ref()
            .unwrap()
            .has_penalized_batch_topk20()
    );
    // Lazy allocation: 0 B before any sampled slot is configured.
    assert!(executor1.batch_presence_topk.is_none());
    assert_eq!(executor1.footprint().allocated(), v7_off_allocated);

    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let mut reqs = Vec::new();
    for _ in 0..8 {
        let r = generator.admit().unwrap();
        generator.prefill_chunk_mtp(r, &[1, 2, 3]).unwrap();
        reqs.push(r);
    }

    // 3. Greedy c4 (M = 20) and c8 (M = 40) dispatch Split-V lm_argmax_{split,merge}_cuda (splits=4)!
    let drafts = [6, 1, 2, 3];
    let greedy20: Vec<i32> = [6, 1, 2, 3, 4].repeat(4);
    queue_verify_argmax(&generator, &greedy20);
    mock::clear_launches();
    let g4_inputs: Vec<_> = reqs[..4].iter().map(|&r| (r, 6i64, &drafts[..])).collect();
    generator.verify_step(&g4_inputs).unwrap();
    let launches = mock::launches();
    let am_split20 = launches
        .iter()
        .find(|l| l.name == topk_cuda::ARGMAX_SPLIT_KERNEL)
        .expect("greedy M=20 under --fast-batch-topk must dispatch lm_argmax_split_cuda");
    assert_eq!(am_split20.grid, [4, 20, 1]);
    let am_merge20 = launches
        .iter()
        .find(|l| l.name == topk_cuda::ARGMAX_MERGE_KERNEL)
        .expect("greedy M=20 must dispatch lm_argmax_merge_cuda");
    assert_eq!(am_merge20.grid, [20, 1, 1]);
    assert!(launches.iter().all(|l| l.name != "lm_argmax"));

    let greedy40: Vec<i32> = [6, 1, 2, 3, 4].repeat(8);
    queue_verify_argmax(&generator, &greedy40);
    mock::clear_launches();
    let g8_inputs: Vec<_> = reqs.iter().map(|&r| (r, 4i64, &drafts[..])).collect();
    generator.verify_step(&g8_inputs).unwrap();
    let launches = mock::launches();
    let am_split40 = launches
        .iter()
        .find(|l| l.name == topk_cuda::ARGMAX_SPLIT_KERNEL)
        .expect("greedy M=40 under --fast-batch-topk must dispatch lm_argmax_split_cuda");
    assert_eq!(am_split40.grid, [4, 40, 1]);
    assert!(launches.iter().all(|l| l.name != "lm_argmax"));

    // 4. Configure mixed sampling on slots 0..3 (slot 0: pen=1.5 top_k=1, slot 1: pen=0.7 top_k=20,
    //    slot 2: pen=0.0 top_k=20, slot 3: greedy).
    let s_pen15 = Sampling {
        temperature: 0.7,
        top_k: 1,
        top_p: 0.8,
        presence_penalty: 1.5,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 21,
    };
    let s_pen07 = Sampling {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        presence_penalty: 0.7,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 22,
    };
    let s_nopen = Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 23,
    };
    generator.set_sampling(reqs[0], s_pen15, 3).unwrap();
    generator.set_sampling(reqs[1], s_pen07, 3).unwrap();
    generator.set_sampling(reqs[2], s_nopen, 3).unwrap();
    assert!(generator.rank1_executor().batch_presence_topk.is_some());

    // 4a. Solo c1 (batch == 1, M = 5 <= 8) MUST stay 100% untouched on v13's path!
    let row_pen: &[(i32, f32)] = &[(6, 2.5), (7, 2.0)];
    let row_other = |id: i32| vec![(id, 3.0_f32)];
    let (r1, r2, r3, r4) = (row_other(1), row_other(2), row_other(3), row_other(4));
    queue_verify_argmax(&generator, &[6, 1, 2, 3, 4]);
    queue_topk(&generator, &[row_pen, &r1, &r2, &r3, &r4]);
    mock::clear_launches();
    let solo_out = generator.verify_step(&[(reqs[0], 6, &drafts)]).unwrap();
    assert_eq!(solo_out[0].accepted.emitted[0], 6);
    let launches = mock::launches();
    assert!(
        launches
            .iter()
            .any(|l| l.name == topk_cuda::SPLIT20_PENALIZED_KERNEL && l.grid == [64, 5, 1]),
        "c1 (batch==1, M<=8) must stay on untouched v13 lm_topk20_penalized_split_cuda"
    );
    assert!(
        launches
            .iter()
            .all(|l| l.name != topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL),
        "c1 must NOT dispatch batch penalized split"
    );

    // 4b. Multi-slot c4 (M = 20) dispatches lm_topk20_penalized_batch_split_cuda (grid [4, 20, 1])
    //     + lm_topk20_penalized_merge_cuda (grid [20, 1, 1]), avoids double penalty on slot 0,
    //     and captures a CUDA graph bucket.
    let mut topk20_rows: Vec<&[(i32, f32)]> = Vec::with_capacity(20);
    for _ in 0..4 {
        topk20_rows.extend_from_slice(&[row_pen, &r1, &r2, &r3, &r4]);
    }
    queue_verify_argmax(&generator, &greedy20);
    queue_topk(&generator, &topk20_rows);
    mock::clear_launches();
    let b4_inputs = [
        (reqs[0], 6i64, &drafts[..]),
        (reqs[1], 6i64, &drafts[..]),
        (reqs[2], 6i64, &drafts[..]),
        (reqs[3], 6i64, &drafts[..]),
    ];
    let b4_out = generator.verify_step(&b4_inputs).unwrap();
    assert_eq!(
        b4_out[0].accepted.emitted[0], 6,
        "slot 0 must not double-subtract presence_penalty"
    );
    let launches = mock::launches();
    let bp_split = launches
        .iter()
        .find(|l| l.name == topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL)
        .expect("c4 M=20 sampled batch must dispatch lm_topk20_penalized_batch_split_cuda");
    assert_eq!(bp_split.grid, [4, 20, 1]);
    assert_eq!(bp_split.block, [256, 1, 1]);
    assert_eq!(bp_split.arguments[8], topk_cuda::PRESENCE_MASK_WORDS as u64);
    assert_eq!(bp_split.arguments[9], 1, "has_step_tokens must be 1");
    assert_eq!(bp_split.arguments[10], VOCAB_SIZE as u64);
    let bp_merge = launches
        .iter()
        .find(|l| l.name == topk_cuda::MERGE20_PENALIZED_KERNEL)
        .expect("c4 M=20 sampled batch must dispatch lm_topk20_penalized_merge_cuda");
    assert_eq!(bp_merge.grid, [20, 1, 1]);
    let buckets_after_c4 = generator.rank1_executor().graph_bucket_count();

    // Check versioned mask tracking: slot 0 & 1 uploaded their current version; committing
    // the exact same already-present tokens does not bump presence_mask_version!
    let slot0_idx = reqs[0].rank1.slot_index();
    let slot1_idx = reqs[1].rank1.slot_index();
    let v0_after_first = generator.rank1_executor().samplers[slot0_idx]
        .as_ref()
        .unwrap()
        .presence_mask_version();
    assert_eq!(
        generator
            .rank1_executor()
            .batch_presence_topk
            .as_ref()
            .unwrap()
            .uploaded_mask_version[slot0_idx],
        generator.rank1_executor().samplers[slot0_idx]
            .as_ref()
            .unwrap()
            .presence_mask_version()
            .min(v0_after_first)
    );
    // Run a second c4 verify step: replays captured graph bucket without eager launches!
    queue_verify_argmax(&generator, &greedy20);
    queue_topk(&generator, &topk20_rows);
    mock::clear_launches();
    generator.verify_step(&b4_inputs).unwrap();
    assert_eq!(
        generator.rank1_executor().graph_bucket_count(),
        buckets_after_c4,
        "second c4 verify must replay the captured batch presence topk20 graph"
    );
    assert!(
        mock::launches()
            .iter()
            .all(|l| l.name != topk_cuda::SPLIT20_PENALIZED_BATCH_KERNEL),
        "replayed graph must not run eager batch split launches"
    );
    // Releasing a slot invalidates its cached upload version.
    generator.release(reqs[1]).unwrap();
    assert_eq!(
        generator
            .rank1_executor()
            .batch_presence_topk
            .as_ref()
            .unwrap()
            .uploaded_mask_version[slot1_idx],
        0
    );
    for (idx, r) in reqs.into_iter().enumerate() {
        if idx != 1 {
            generator.release(r).unwrap();
        }
    }
}

/// Wave P4a (`--mtp-batch-fast`):
/// 1. Validates load-time prerequisites (`--mtp-single-graph`, `topk_cuda_v8`), `0 B` VRAM delta
///    when OFF, and `< 64 KiB` (`MtpBatchChainBuffers`) when ON.
/// 2. Multi-request uneven MTP absorb (`batch = 5`, uneven accept lengths `[1, 3, 2, 4, 2]` = 12
///    total rows):
///    - Launches `mtp_gather_last_rows_cuda` (`grid = [5, 1, 1]`) and runs `draft_head` on ONLY 5
///      rows instead of 12 (`w8a16_gemm` M = 5).
///    - Captures an uneven MTP absorb CUDA graph at `batch = 5` (`> 4` legacy cap!).
///    - Captures and replays a multi-request chain graph (`MtpChainGraphKey { batch: 5, ... }`)
///      using `mtp_chain_step_link_batch_cuda` (`grid = [5, 1, 1]`) for both greedy and mixed
///      greedy+sampled batches, advancing all 5 slots' positions and `rewind` parity accurately.
#[test]
fn wave_p4a_mtp_batch_fast_gather_last_rows_uneven_graphs_and_batch_chain() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (glue_dir, records) = mtp_glue_directory_vocab(128);
    let package = mtp_package(&records);
    let k8_layer0 = kernels_with_k8();
    let qsa = qsa_kernels();
    let topk_v7 = topk_cuda_kernels_v7();
    let topk_v8 = topk_cuda_kernels_v8();
    let vocab = Arc::new(DraftVocab::new((0..128).collect()).unwrap());

    assert!(
        MtpBatchChainBuffers::device_bytes() < 64 * 1024,
        "MtpBatchChainBuffers must stay < 64 KiB, got {} B",
        MtpBatchChainBuffers::device_bytes()
    );

    let base_opts = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        cuda_graph: true,
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_v8.0.clone()),
        mtp_single_graph: true,
        mtp_batch_fast: false,
        max_decode_tokens: Some(8),
        max_context: Some(8192),
        slots: Some(8),
        ..ple_options(&package, &glue_dir)
    };

    // 1. Load-time validation: --mtp-batch-fast rejects missing --mtp-single-graph and v7 pack.
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &k8_layer0,
            &ExecutorOptions {
                mtp_single_graph: false,
                mtp_batch_fast: true,
                ..base_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--mtp-batch-fast requires --mtp-single-graph")
    ));
    assert!(matches!(
        load_range(
            &ctx,
            &package,
            &k8_layer0,
            &ExecutorOptions {
                topk_cuda_kernels: Some(topk_v7.0.clone()),
                mtp_batch_fast: true,
                ..base_opts.clone()
            },
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains(topk_cuda::GATHER_LAST_ROWS_KERNEL)
    ));

    // OFF: 0 B extra VRAM vs v7.
    let v7_off = load_range(
        &ctx,
        &package,
        &k8_layer0,
        &ExecutorOptions {
            topk_cuda_kernels: Some(topk_v7.0.clone()),
            ..base_opts.clone()
        },
    )
    .unwrap();
    assert!(
        v7_off
            .mtp_single_graph
            .as_ref()
            .unwrap()
            .batch_chain
            .is_none()
    );
    let off_allocated = v7_off.footprint().allocated();
    drop(v7_off);

    // ON with v8 pack.
    let p4a_opts = ExecutorOptions {
        mtp_batch_fast: true,
        mtp_reuse_qsa_selection: true,
        ..base_opts.clone()
    };
    let host = p4a_opts.host_tensors.clone().expect("glue hosts");
    let mut exec = load_range(&ctx, &package, &k8_layer0, &p4a_opts).unwrap();
    assert!(exec.mtp_batch_fast_active());
    assert!(exec.mtp_batch_fast_chain_active());
    assert!(
        exec.mtp_single_graph
            .as_ref()
            .unwrap()
            .batch_chain
            .is_some()
    );
    assert_eq!(
        exec.footprint().allocated(),
        off_allocated,
        "core executor pool footprint stays identical; only MtpBatchChainBuffers (~33 KiB) is added"
    );
    exec.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128))
        .unwrap();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(exec, host).unwrap();

    // Admit 5 slots and prefill each so all 5 sit in the same steady-state QSA bucket (pos 559).
    let mut slots = Vec::new();
    let chunk_ids = vec![1i64; 80];
    let chunk_multi = vec![0u16; 80 * HC_WIDTH];
    for _ in 0..5 {
        let s = drafter.admit().unwrap();
        for _ in 0..7 {
            drafter.absorb(s, &chunk_ids, &chunk_multi).unwrap();
        }
        assert_eq!(drafter.base_position(s), 559);
        slots.push(s);
    }

    let draft_count = 3usize;
    let accept_lens = [1usize, 3, 2, 4, 2]; // total = 12 uneven rows across batch = 5!
    let prev_drafts = [10i32, 11, 12];
    let expected_tokens: Vec<i32> = (0..(draft_count * 5) as i32).map(|i| 20 + i).collect();
    let queue_batch_tokens = |d: &super::mtp::BatchedMtpDrafter<'_>, toks: &[i32]| {
        let bc = d
            .executor()
            .mtp_single_graph
            .as_ref()
            .unwrap()
            .batch_chain
            .as_ref()
            .unwrap();
        let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        mock::queue_download_contents(bc.chain_tokens_out.address(), bytes);
    };

    // 2. Round 1 (greedy, uneven batch=5): captures uneven absorb graph + batch chain graph,
    //    launches mtp_gather_last_rows_cuda (grid [5, 1, 1]) + mtp_chain_step_link_batch_cuda (grid [5, 1, 1]),
    //    and runs draft_head on ONLY 5 rows instead of 12!
    let verify_multi = DeviceMultiRows {
        buffer: drafter.executor().scratch.streams_a.raw_address(),
        context: drafter.executor().context_raw_handle(),
        first_row: 0,
        rows: 4,
    };
    let make_accepted = |lens: &[usize]| -> Vec<super::mtp::Accepted> {
        lens.iter()
            .map(|&len| {
                let emitted: Vec<i32> = (0..len as i32).map(|i| 10 + i).collect();
                super::mtp::Accepted {
                    count: len - 1,
                    bonus: *emitted.last().unwrap(),
                    emitted,
                }
            })
            .collect()
    };
    fn make_rounds<'a>(
        slots: &[Request],
        prev_drafts: &'a [i32],
        accepted: &'a [super::mtp::Accepted],
        verify_multi: DeviceMultiRows,
    ) -> Vec<super::mtp::DraftNextInput<'a>> {
        slots
            .iter()
            .zip(accepted)
            .map(|(&s, acc)| super::mtp::DraftNextInput {
                request: s,
                drafts: prev_drafts,
                accepted: acc,
                verify_multi,
            })
            .collect()
    }

    queue_batch_tokens(&drafter, &expected_tokens);
    mock::clear_launches();
    let mut post_called = 0usize;
    let accepted1 = make_accepted(&accept_lens);
    let round1 = drafter
        .draft_next_round_with_hooks(
            &make_rounds(&slots, &prev_drafts, &accepted1, verify_multi),
            draft_count,
            &mut |_, _| {},
            &mut || {
                post_called += 1;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(post_called, 1);
    assert_eq!(round1.len(), 5);
    for b in 0..5 {
        let expected_b: Vec<i32> = (0..draft_count)
            .map(|s| expected_tokens[s * 5 + b])
            .collect();
        assert_eq!(round1[b], expected_b, "slot {b} greedy batch drafts");
        assert_eq!(
            drafter.base_position(slots[b]),
            559 + accept_lens[b] as i64,
            "slot {b} base_position must advance by absorb_len"
        );
    }
    let launches = mock::launches();
    let gather = launches
        .iter()
        .find(|l| l.name == topk_cuda::GATHER_LAST_ROWS_KERNEL)
        .expect("uneven batch=5 absorb must launch mtp_gather_last_rows_cuda");
    assert_eq!(gather.grid, [5, 1, 1]);
    assert_eq!(gather.block, [128, 1, 1]);
    // Every draft_head w8a16 kernel in absorb + chained steps must have M = 5 (never 12)!
    let draft_head_ms: Vec<u64> = launches
        .iter()
        .filter(|l| l.name == "w8a16_gemm_kernel" || l.name == "w8a16_gemv_kernel")
        .map(|l| l.arguments[4])
        .collect();
    assert!(!draft_head_ms.is_empty());
    assert!(
        draft_head_ms.iter().all(|&m| m == 5),
        "batch head_last_row_only must compact absorb draft_head from 12 -> 5 rows: {draft_head_ms:?}"
    );
    let link_launches: Vec<_> = launches
        .iter()
        .filter(|l| l.name == topk_cuda::CHAIN_LINK_BATCH_KERNEL)
        .collect();
    // 1 eager warmup + 1 capture pass = 2 * draft_count launches on first round.
    assert_eq!(link_launches.len(), 2 * draft_count);
    assert!(
        link_launches
            .iter()
            .all(|l| l.grid == [5, 1, 1] && l.block == [128, 1, 1])
    );
    let absorb_buckets_after_r1 = drafter.executor().graph_bucket_count();
    assert!(
        absorb_buckets_after_r1 >= 1,
        "uneven batch=5 absorb must capture a CUDA graph bucket under --mtp-batch-fast"
    );

    // 3. Round 2 with the same uneven total_rows=12 (even with DIFFERENT per-request accept lengths
    //    [2, 2, 3, 3, 2] summing to 12!) MUST replay BOTH the uneven absorb graph AND batch chain graph!
    let accept_lens_2 = [2usize, 2, 3, 3, 2];
    queue_batch_tokens(&drafter, &expected_tokens);
    mock::clear_launches();
    let accepted2 = make_accepted(&accept_lens_2);
    let round2 = drafter
        .draft_next_round_with_hooks(
            &make_rounds(&slots, &prev_drafts, &accepted2, verify_multi),
            draft_count,
            &mut |_, _| {},
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(round2.len(), 5);
    assert_eq!(
        drafter.executor().graph_bucket_count(),
        absorb_buckets_after_r1,
        "second uneven batch=5 absorb with same total_rows=12 must reuse the captured absorb graph"
    );
    let launches2 = mock::launches();
    assert!(
        launches2
            .iter()
            .all(|l| l.name != topk_cuda::GATHER_LAST_ROWS_KERNEL
                && l.name != topk_cuda::CHAIN_LINK_BATCH_KERNEL),
        "round 2 must replay captured absorb + chain graphs with zero eager kernel launches"
    );

    // 4. Mixed greedy + sampled batch=5 (slot 0 & 2 sampled, slots 1/3/4 greedy):
    //    verifies mixed per-request sampling_params + proposals parity in batch chain graph!
    let sampling = Sampling {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 77,
    };
    drafter.set_sampling(slots[0], sampling).unwrap();
    drafter.set_sampling(slots[2], sampling).unwrap();
    let bc_addrs = {
        let bc = drafter
            .executor()
            .mtp_single_graph
            .as_ref()
            .unwrap()
            .batch_chain
            .as_ref()
            .unwrap();
        (
            bc.chain_tokens_out.address(),
            bc.chain_topk_vals_out.address(),
            bc.chain_topk_ids_out.address(),
        )
    };
    let tok_bytes: Vec<u8> = expected_tokens
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .collect();
    let mut vals_bytes = Vec::new();
    let mut ids_bytes = Vec::new();
    for s in 0..draft_count {
        for b in 0..5 {
            let tok = expected_tokens[s * 5 + b];
            for k in 0..TOP_K_MAX {
                let (id, val) = if k == 0 {
                    (tok, 5.0_f32)
                } else {
                    (0, f32::NEG_INFINITY)
                };
                vals_bytes.extend(val.to_le_bytes());
                ids_bytes.extend(id.to_le_bytes());
            }
        }
    }
    mock::queue_download_contents(bc_addrs.0, tok_bytes);
    mock::queue_download_contents(bc_addrs.1, vals_bytes);
    mock::queue_download_contents(bc_addrs.2, ids_bytes);
    let round3 = drafter
        .draft_next_round_with_hooks(
            &make_rounds(&slots, &prev_drafts, &accepted1, verify_multi),
            draft_count,
            &mut |_, _| {},
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(drafter.take_proposals(slots[0]).len(), draft_count);
    assert!(drafter.take_proposals(slots[1]).is_empty());
    assert_eq!(drafter.take_proposals(slots[2]).len(), draft_count);
    assert!(drafter.take_proposals(slots[3]).is_empty());
    assert!(drafter.take_proposals(slots[4]).is_empty());
    for (b, row) in round3.iter().enumerate() {
        assert_eq!(row.len(), draft_count, "slot {b} mixed batch draft length");
    }

    // At eight slots one shallow member must disable reuse for the entire chain.
    while slots.len() < 8 {
        slots.push(drafter.admit().unwrap());
    }
    let lens = [2, 3, 1, 4, 2, 3, 1, 2];
    let accepted = make_accepted(&lens);
    let tokens = vec![21; slots.len() * draft_count];
    let selection = drafter
        .executor()
        .states
        .iter()
        .find_map(LayerPools::qsa)
        .unwrap()
        .selection
        .raw_address();
    let stride = SELECTION_STRIDE * size_of::<i32>();
    for (fused_chain, all_deep) in [(true, false), (true, true), (false, false), (false, true)] {
        drafter.executor_mut().mtp_batch_fast = fused_chain;
        for (b, &slot) in slots.iter().enumerate() {
            drafter.set_sampling(slot, Sampling::GREEDY).unwrap();
            drafter.set_base_position_for_test(slot, if !all_deep && b == 7 { 500 } else { 3000 });
        }
        if fused_chain {
            queue_batch_tokens(&drafter, &tokens);
        }
        mock::clear_device_copies();
        drafter
            .draft_next_round(
                &make_rounds(&slots, &prev_drafts, &accepted, verify_multi),
                draft_count,
            )
            .unwrap();
        let copies: Vec<_> = mock::device_copies()
            .into_iter()
            .filter(|c| {
                c.bytes == stride
                    && (selection..selection + (slots.len() * stride) as u64)
                        .contains(&c.destination)
            })
            .map(|c| (c.source, c.destination))
            .collect();
        let mut end = 0;
        let mut expected = Vec::new();
        for (b, len) in lens.iter().enumerate() {
            end += len;
            if all_deep {
                expected.push((
                    selection + ((end - 1) * stride) as u64,
                    selection + (b * stride) as u64,
                ));
            }
        }
        assert_eq!(copies, expected, "fused={fused_chain} all_deep={all_deep}");
        let executor = drafter.executor();
        let captured = if fused_chain {
            executor
                .mtp_chain_graphs
                .keys()
                .any(|k| k.batch == 8 && k.qsa_reuse_selection == all_deep)
        } else {
            executor.graphs.keys().any(|k| {
                k.batch == 8 && k.tokens_per_request == 1 && k.qsa_reuse_selection == all_deep
            })
        };
        assert!(captured, "fused={fused_chain} all_deep={all_deep}");
    }

    mock::clear_device_copies();
    drafter
        .executor()
        .copy_batch_draft_selections(&[1, 0])
        .unwrap();
    let moves: Vec<_> = mock::device_copies()
        .into_iter()
        .filter(|c| c.bytes == stride)
        .map(|c| {
            (
                (c.source - selection) / stride as u64,
                (c.destination - selection) / stride as u64,
            )
        })
        .collect();
    assert_eq!(moves, [(1, 2), (0, 3), (2, 0), (3, 1)]);

    for s in slots {
        drafter.release(s).unwrap();
    }
}

#[test]
fn wave_v4a_prefill_w8a8_int8_tc_vram_dispatch_tiling_and_fallbacks() {
    use crate::cuda::cublaslt::mock as blas_mock;

    mock::reset();
    blas_mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let package = package_with(|spec| {
        (spec.dtype == DType::Bf16
            && spec.shape.len() == 2
            && spec.name != "linear_attn.in_proj_qkvz.weight")
            || matches!(
                spec.name,
                "linear_attn.in_proj_qkvz.sm80_w8a16_q"
                    | "linear_attn.in_proj_qkvz.sm80_w8a16_scale"
            )
    });
    let directory = kernels();
    let dense_p1 = marlin_dense_kernels_with_p1();
    let dense_v4a = marlin_dense_kernels_with_v4a();

    // 0. Strictly opt-in (`default = false`).
    assert!(!ExecutorOptions::default().prefill_w8a8_int8_tc);

    let base_opts = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_v4a.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        int8_projections: vec![Int8ProjectionFamily::GdnOut],
        int8_projections_replace: true,
        max_step_tokens: Some(3072),
        ..ExecutorOptions::default()
    };

    // 1. Prerequisite validation: requires Marlin W8A16, cuBLASLt, and 37-entry V4A kernel pack.
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                w8a16_backend: W8a16Backend::Triton,
                int8_projections: Vec::new(),
                int8_projections_replace: false,
                prefill_w8a8_int8_tc: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--prefill-w8a8-int8-tc")
    ));
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                gemm: GemmBackend::Triton,
                prefill_w8a8_int8_tc: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--prefill-w8a8-int8-tc")
    ));
    assert!(matches!(
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                marlin_dense_kernels: Some(dense_p1.0.clone()),
                prefill_w8a8_int8_tc: true,
                ..base_opts.clone()
            }
        ),
        Err(ExecutorError::Manifest(msg)) if msg.contains(marlin_dense::UNPACK_S8)
    ));

    // 2. VRAM accounting: 0 B delta when OFF; exact ~75.06 MiB (78,710,784 B) when ON;
    //    0 B duplicate when shared with co-resident GPU-1 MTP drafter.
    let off_p1_pack = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_kernels: Some(dense_p1.0.clone()),
            ..base_opts.clone()
        },
    )
    .unwrap();
    let mut off_exec = load_with(&ctx, &package, &directory, &base_opts).unwrap();
    assert_eq!(
        off_exec.footprint().step_scratch,
        off_p1_pack.footprint().step_scratch,
        "V4A pack with --prefill-w8a8-int8-tc OFF must add 0 B VRAM"
    );
    assert!(
        !off_exec
            .marlin_dense
            .as_ref()
            .unwrap()
            .prefill_w8a8_int8_tc_enabled()
    );
    assert!(
        off_exec
            .marlin_dense
            .as_ref()
            .unwrap()
            .prefill_w8a8_scratch()
            .is_none()
    );

    let mut v4a_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            prefill_w8a8_int8_tc: true,
            marlin_dense_dequant_cublas: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    let p1_only_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            marlin_dense_dequant_cublas: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    let expected_w8a8_bytes = marlin_dense::PrefillW8a8Scratch::device_bytes();
    assert_eq!(expected_w8a8_bytes, 78_710_784);
    assert_eq!(
        v4a_exec.footprint().step_scratch - p1_only_exec.footprint().step_scratch,
        expected_w8a8_bytes,
        "--prefill-w8a8-int8-tc must add exact pre-accounted M-tiled scratch bytes"
    );

    // Co-resident GPU-1 MTP drafter shares Rank 1's V4A scratch with 0 B duplicate VRAM.
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let mtp_package = mtp_package_with_fc_weights(&records);
    let qsa = qsa_kernels();
    let mtp_base = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        mtp_fc_w8a16: true,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_v4a.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        ..ple_options(&mtp_package, &glue_dir)
    };
    let mtp_off = load_range(&ctx, &mtp_package, &directory, &mtp_base).unwrap();
    let shared_scratch = v4a_exec
        .shared_marlin_dense_dequant_scratch()
        .expect("Rank 1 exposes shared P1a+V4A scratch");
    let (mtp_shared, _) = Layer0Executor::load_validated_impl(
        &ctx,
        ExecutionPackage::parse(&mtp_package)
            .unwrap()
            .validate()
            .unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            prefill_w8a8_int8_tc: true,
            marlin_dense_dequant_cublas: true,
            ..mtp_base
        },
        0.0,
        None,
        Some(shared_scratch),
        0,
    )
    .unwrap();
    assert_eq!(
        mtp_shared.footprint().step_scratch,
        mtp_off.footprint().step_scratch,
        "shared GPU-1 MTP drafter must add 0 B duplicate V4A/P1a scratch VRAM"
    );

    // 3. Prefill M=3072 dispatch: tiles into 6 clean 512xNxK INT8 TC GEMMs + rescales for
    //    wide-N projections (`N >= PREFILL_W8A8_MIN_N = 8192`):
    //    - GDN `in_proj_qkvz` (`16384x2560`, `N >= 8192`) uses resident raw i8 + f32 scale ->
    //      0 unpacks, 6 quantize, 6 MatmulInt8, 6 rescale!
    //    - Replaced `gdn_out` (`2560x6144`, `N < 8192`) cleanly falls back to BF16
    //      `dequant_bf16` + cuBLASLt (calibrated on live CMP 170HX where N=3072 INT8 TC was +20.7% slower).
    let req = v4a_exec.acquire().unwrap();
    v4a_exec.initialize_fresh(req).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    let _ = v4a_exec.bench_step_prefill(&[decode(req, 3072)]).unwrap();
    let launches_3072 = mock::launches();
    let blas_3072 = blas_mock::calls();

    let unpacks: Vec<_> = launches_3072
        .iter()
        .filter(|l| l.name == marlin_dense::UNPACK_S8)
        .collect();
    assert_eq!(
        unpacks.len(),
        0,
        "M=3072 GDN layer must not unpack gdn_out (N=2560 < PREFILL_W8A8_MIN_N=8192) and reuses resident s8 for in_proj_qkvz: {unpacks:?}"
    );

    let quants: Vec<_> = launches_3072
        .iter()
        .filter(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS)
        .collect();
    assert_eq!(
        quants.len(),
        6,
        "6 tiles x 1 wide-N projection (in_proj_qkvz) = 6 quantize launches"
    );
    for q in &quants {
        assert_eq!(q.grid, [512, 1, 1]);
        assert_eq!(&q.arguments[3..], &[512, 2_560]);
    }

    let rescales: Vec<_> = launches_3072
        .iter()
        .filter(|l| l.name == marlin_dense::RESCALE_S32_TO_BF16)
        .collect();
    assert_eq!(
        rescales.len(),
        6,
        "6 tiles x 1 wide-N projection (in_proj_qkvz) = 6 rescale launches"
    );
    for r in &rescales {
        assert_eq!(r.grid, [16_384_u32.div_ceil(1024), 512, 1]);
        assert_eq!(r.block, [256, 1, 1]);
        assert_eq!(&r.arguments[4..], &[512, 16_384]);
    }

    let int8_gemms: Vec<_> = blas_3072
        .iter()
        .filter(|c| {
            matches!(
                c,
                blas_mock::Call::MatmulInt8 {
                    alpha: 1,
                    beta: 0,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(
        int8_gemms.len(),
        6,
        "6 tiles x 1 wide-N projection (in_proj_qkvz) = 6 INT8 TC GEMMs"
    );
    // Verify all 6 MatmulInt8 calls feed resident `in_proj_qkvz.sm80_w8a16_q` directly.
    let resident_qkvz_ptr = match v4a_exec
        .tensor("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q")
        .unwrap()
    {
        TensorBuffer::I8(buf) => buf.raw_address(),
        _ => panic!("expected resident I8 qkvz"),
    };
    for call in &int8_gemms {
        assert!(matches!(
            call,
            blas_mock::Call::MatmulInt8 { a, .. } if *a == resident_qkvz_ptr
        ));
    }
    assert!(
        launches_3072
            .iter()
            .any(|l| l.name == marlin_dense::DEQUANT_BF16)
            && launches_3072
                .iter()
                .all(|l| !l.name.starts_with("marlin_dense_u8_")),
        "M=3072 with V4A enabled must route gdn_out (N=2560 < 8192) via P1a BF16 dequant+cuBLAS, not Marlin dense"
    );

    // 4. Prefill M=511 (< 512) falls through cleanly (0 INT8 TC launches).
    v4a_exec.commit(req, 3071).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    let _ = v4a_exec.bench_step_prefill(&[decode(req, 511)]).unwrap();
    v4a_exec.commit(req, 510).unwrap();
    let launches_511 = mock::launches();
    let blas_511 = blas_mock::calls();
    assert!(
        launches_511
            .iter()
            .all(|l| l.name != marlin_dense::UNPACK_S8
                && l.name != marlin_dense::QUANTIZE_BF16_ROWS
                && l.name != marlin_dense::RESCALE_S32_TO_BF16),
        "M=511 prefill must fall through without INT8 TC launches"
    );
    assert!(
        !blas_511
            .iter()
            .any(|c| matches!(c, blas_mock::Call::MatmulInt8 { .. })),
        "M=511 prefill must not call INT8 TC matmul"
    );
    assert!(
        launches_511
            .iter()
            .any(|l| l.name.starts_with("marlin_dense_u8_")),
        "M=511 prefill must fall back to Marlin dense"
    );

    // 5. Decode steps (M=1, M=5, and decode StepKind even at M=512) remain 100% lossless (0 INT8 TC).
    for decode_m in [1_usize, 5] {
        mock::clear_launches();
        blas_mock::clear_calls();
        let _ = v4a_exec.bench_step(&[decode(req, decode_m)]).unwrap();
        v4a_exec.commit(req, decode_m - 1).unwrap();
        assert!(
            !blas_mock::calls()
                .iter()
                .any(|c| matches!(c, blas_mock::Call::MatmulInt8 { .. })),
            "decode M={decode_m} must never dispatch lossy INT8 TC"
        );
    }

    // 6. Aux stream guard: secondary stream MUST fall back even when `use_aux_workspace == false`!
    let aux_stream = ctx.stream().unwrap();
    assert_ne!(aux_stream.raw_handle(), v4a_exec.stream.raw_handle());
    let dense = v4a_exec.marlin_dense.as_ref().unwrap();
    let prev_kind = v4a_exec.step_kind.replace(StepKind::GenerationPrefill);
    mock::clear_launches();
    blas_mock::clear_calls();
    let aux_handled = v4a_exec
        .try_launch_prefill_w8a8_int8_tc(
            &aux_stream,
            None,
            dense,
            &v4a_exec.scratch.attn_input,
            0,
            v4a_exec
                .tensor("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q.marlin")
                .unwrap(),
            v4a_exec
                .tensor("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_scale.marlin")
                .unwrap(),
            None,
            &v4a_exec.scratch.qkvz,
            512,
            QKVZ_WIDTH as u32,
            2560,
            false, // NOT proof of primary stream!
        )
        .unwrap();
    assert!(
        !aux_handled,
        "secondary stream must fall back even when use_aux_workspace == false"
    );
    assert!(mock::launches().is_empty());
    assert!(blas_mock::calls().is_empty());

    // 7. Decode StepKind guard at M=512: even on primary stream with M=512, GenerationDecode must fall back!
    v4a_exec.step_kind.set(StepKind::GenerationDecode);
    let decode_512_handled = v4a_exec
        .try_launch_prefill_w8a8_int8_tc(
            &v4a_exec.stream,
            None,
            dense,
            &v4a_exec.scratch.attn_input,
            0,
            v4a_exec
                .tensor("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q.marlin")
                .unwrap(),
            v4a_exec
                .tensor("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_scale.marlin")
                .unwrap(),
            None,
            &v4a_exec.scratch.qkvz,
            512,
            QKVZ_WIDTH as u32,
            2560,
            false,
        )
        .unwrap();
    assert!(
        !decode_512_handled,
        "GenerationDecode must never dispatch lossy W8A8 INT8 TC even at M=512"
    );

    // 8a. Narrow-N (336-row HC < PREFILL_W8A8_MIN_N=8192) cleanly falls through without INT8 TC.
    v4a_exec.step_kind.set(StepKind::GenerationPrefill);
    let hc_w = TensorBuffer::U8(ctx.allocate::<u8>(384 * 2560).unwrap());
    let hc_s = TensorBuffer::Bf16(ctx.allocate::<u16>(384).unwrap());
    let hc_out = ctx.allocate::<u16>(512 * 336).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    let hc_handled = v4a_exec
        .try_launch_prefill_w8a8_int8_tc(
            &v4a_exec.stream,
            None,
            dense,
            &v4a_exec.scratch.attn_input,
            0,
            &hc_w,
            &hc_s,
            None,
            &hc_out,
            512,
            336,
            2560,
            false,
        )
        .unwrap();
    assert!(
        !hc_handled,
        "N=336 < PREFILL_W8A8_MIN_N=8192 must fall through"
    );

    // 8b. Non-128-multiple wide logical N (8240 padded to 8320 >= PREFILL_W8A8_MIN_N=8192):
    // unpacks logical 8240 rows with size_n_padded=8320 and rescales logical 8240 rows!
    let wide_w = TensorBuffer::U8(ctx.allocate::<u8>(8320 * 2560).unwrap());
    let wide_s = TensorBuffer::Bf16(ctx.allocate::<u16>(8320).unwrap());
    let wide_out = ctx.allocate::<u16>(512 * 8240).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    let wide_handled = v4a_exec
        .try_launch_prefill_w8a8_int8_tc(
            &v4a_exec.stream,
            None,
            dense,
            &v4a_exec.scratch.attn_input,
            0,
            &wide_w,
            &wide_s,
            None,
            &wide_out,
            512,
            8240,
            2560,
            false,
        )
        .unwrap();
    v4a_exec.step_kind.set(prev_kind);
    assert!(wide_handled);
    let wide_launches = mock::launches();
    let wide_unpack = wide_launches
        .iter()
        .find(|l| l.name == marlin_dense::UNPACK_S8)
        .expect("8240-row wide projection unpacks logical rows");
    assert_eq!(
        &wide_unpack.arguments[4..],
        &[8240, 2560, 8320],
        "8240-row wide projection must pass logical size_n=8240 and size_n_padded=8320"
    );
    let wide_rescale = wide_launches
        .iter()
        .find(|l| l.name == marlin_dense::RESCALE_S32_TO_BF16)
        .expect("8240-row wide projection rescales logical rows");
    assert_eq!(&wide_rescale.arguments[4..], &[512, 8240]);

    // 9. OFF path: M=512 prefill never runs INT8 TC.
    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    let _ = off_exec
        .bench_step_prefill(&[decode(req_off, 512)])
        .unwrap();
    assert!(
        !blas_mock::calls()
            .iter()
            .any(|c| matches!(c, blas_mock::Call::MatmulInt8 { .. })),
        "OFF path must never run INT8 TC"
    );
}
