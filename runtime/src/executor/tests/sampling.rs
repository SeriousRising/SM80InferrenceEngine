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
        generator.set_sampling(a, sampling).unwrap();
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
        generator.set_sampling(a, Sampling::GREEDY).unwrap();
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
    generator.set_sampling(a, sampling).unwrap();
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

#[test]
fn sampling_needs_a_final_head_executor() {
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
    let error = executor.set_sampling(request, warm).unwrap_err();
    assert!(error.to_string().contains("final_head"), "{error}");
}
