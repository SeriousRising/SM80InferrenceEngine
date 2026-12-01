//! Sampled requests in the batched generator (docs/sampling.md, Unit NNNN).

use super::*;
use sample::{Sampling, TOP_K_MAX};

/// Queues the `lm_topk` downloads of one step: each row's leading
/// `(id, logit)` candidates; the rest of a row is id 0 at -inf, which the
/// sampler never draws.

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
        let (ctx0, ctx1) = contexts();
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
    let (ctx0, ctx1) = contexts();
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
    let (ctx0, ctx1) = contexts();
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
    let mut executor = load_with(ctx, &package, &directory, &options).unwrap();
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
    let (ctx0, ctx1) = contexts();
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

/// Finding #4: a launch error inside `--mtp-single-graph` must drain the stream
/// and invalidate partially updated state so shared pinned staging is never
/// stranded `HostInFlight` for subsequent rounds or independent admitted requests.
#[test]
fn mtp_single_graph_launch_error_cleans_up_staging_for_subsequent_requests() {
    let ctx = context();
    let (glue_dir, records) = mtp_glue_directory_with(128, true);
    let package = mtp_package(&records);
    let directory = kernels();
    let qsa = qsa_kernels();
    let topk_v4 = mock_pack(topk_cuda::write_mock_pack);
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
    let mut exec = load_with(&ctx, &package, &directory, &opts).unwrap();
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

#[test]
fn wave_d12_fast_presence_topk20_dispatches_graphs_avoids_double_penalty_and_falls_back() {
    let (ctx0, ctx1) = contexts();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let topk_v6 = mock_pack(topk_cuda::write_mock_pack_v6);
    let topk_v7 = mock_pack(topk_cuda::write_mock_pack_v7);

    // 1. Default off, requires --fast-draft-sampling, and rejects legacy v6 pack when on.
    assert!(!ExecutorOptions::default().fast_presence_topk20);
    assert!(matches!(
        load_with(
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
        load_with(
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
    let legacy_ok = load_with(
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
    let executor0 = load_with(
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
    let executor1 = load_with(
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
fn sampler_respects_greedy_nucleus_temperature_presence_and_seed() {
    let logits = [2.0, 1.0, 0.0];
    let ids = [7, 3, 5];
    let draw = |options: &Sampling, pos| sample::sample(&logits, &ids, 9, options, pos, |_| 0);
    let warm = Sampling {
        temperature: 1.0,
        seed: 42,
        ..Sampling::GREEDY
    };
    for (options, expected) in [
        (Sampling::GREEDY, 9),
        (Sampling { top_k: 1, ..warm }, 7),
        (Sampling { top_p: 0.5, ..warm }, 7),
    ] {
        for pos in 0..32 {
            assert_eq!(draw(&options, pos), expected);
        }
    }
    let penalized = Sampling {
        presence_penalty: 3.0,
        top_k: 1,
        ..warm
    };
    assert_eq!(
        sample::sample(&logits, &ids, 9, &penalized, 0, |id| u32::from(id == 7)),
        3
    );

    let draws = |options: Sampling| (0..256).map(|pos| draw(&options, pos)).collect::<Vec<_>>();
    let original = draws(warm);
    assert_eq!(original, draws(warm));
    assert_ne!(original, draws(Sampling { seed: 43, ..warm }));
    let greedy_fraction = |tokens: &[i32]| tokens.iter().filter(|&&token| token == 7).count();
    assert!(
        greedy_fraction(&draws(Sampling {
            temperature: 0.1,
            ..warm
        })) > greedy_fraction(&draws(Sampling {
            temperature: 2.0,
            ..warm
        }))
    );
}

#[test]
fn without_replacement_tree_rejection_preserves_target_distribution() {
    let ids = [10, 20, 30, 40];
    let q = [3.0, 2.0, 1.0, 0.0];
    let p = [0.0; 4];
    let sampling = Sampling {
        temperature: 1.0,
        seed: 19,
        ..Sampling::GREEDY
    };
    let mut counts = [0; 4];
    let mut branches = [0; 3];
    for position in 0..4096 {
        let proposals = sample::draft_tree_children(&q, &ids, &sampling, position, 2);
        assert_eq!(proposals.len(), 2);
        assert_ne!(proposals[0].token, proposals[1].token);
        assert!(
            proposals[1]
                .q
                .iter()
                .all(|&(id, _)| id != proposals[0].token)
        );
        let (branch, token) = sample::verify_tree_step(
            &p,
            &ids,
            ids[0],
            &sampling,
            position,
            |_| 0,
            &[(0, &proposals[0]), (1, &proposals[1])],
        );
        if let Some(branch) = branch {
            assert_eq!(token, proposals[branch].token);
        }
        branches[branch.unwrap_or(2)] += 1;
        counts[ids.iter().position(|&id| id == token).unwrap()] += 1;
    }
    assert!(branches.iter().all(|&count| count > 0), "{branches:?}");
    assert!(
        counts.iter().all(|count| (923..=1125).contains(count)),
        "{counts:?}"
    );
}
