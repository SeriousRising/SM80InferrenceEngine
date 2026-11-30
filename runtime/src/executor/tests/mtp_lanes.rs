use super::*;
use crate::executor::generate::MtpDraftStop;
use crate::executor::mtp::{DraftBatchInput, TargetMulti};
use crate::serve::engine::{BatchBackend, BatchedMtpBackend};

#[test]
fn mtp_lane_drafting_matches_singletons_and_skips_retired_lanes() {
    let run = |lanes: &[usize]| {
        let ctx = context();
        let mut drafter = pruned_test_drafter(&ctx);
        drafter.set_lane_threshold(Some(0.4)).unwrap();
        let mut slots = Vec::new();
        for &lane in lanes {
            let slot = drafter.admit().unwrap();
            drafter
                .set_sampling(
                    slot,
                    Sampling {
                        temperature: 1.0,
                        seed: 11 + lane as u64,
                        ..Sampling::GREEDY
                    },
                )
                .unwrap();
            slots.push(slot);
        }
        let candidates: [&[(i32, f32)]; 3] = [
            &[(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0)],
            &[(4, 0.0)],
            &[(2, 0.0), (3, 0.0)],
        ];
        let expected_width = [1, 4, 2];
        let mut rows = Vec::new();
        for &lane in lanes {
            rows.extend(std::iter::repeat_n(&[][..], lane));
            rows.push(candidates[lane]);
        }
        queue_drafter_topk(&drafter, &rows);
        let mut expected_launch_rows = vec![rows.len() as u32];
        for step in 1..4 {
            let rows: Vec<_> = lanes
                .iter()
                .copied()
                .filter(|&lane| step < expected_width[lane])
                .map(|lane| candidates[lane])
                .collect();
            if !rows.is_empty() {
                expected_launch_rows.push(rows.len() as u32);
                queue_drafter_topk(&drafter, &rows);
            }
        }
        let hidden = vec![0u16; 3 * HC_WIDTH];
        let inputs: Vec<_> = lanes
            .iter()
            .zip(&slots)
            .map(|(&lane, &request)| DraftBatchInput {
                request,
                next_token_ids: &[1, 2, 3][..=lane],
                target_multi: TargetMulti::Host(&hidden[..(lane + 1) * HC_WIDTH]),
            })
            .collect();
        mock::clear_launches();
        let chains = drafter.draft_batched(&inputs, 4).unwrap();
        let launches: Vec<_> = mock::launches()
            .iter()
            .filter(|l| l.name == "lm_topk_kernel")
            .map(|l| l.grid[0])
            .collect();
        assert_eq!(
            launches, expected_launch_rows,
            "one packed launch per surviving frontier"
        );
        lanes
            .iter()
            .zip(&slots)
            .zip(chains)
            .map(|((&lane, &slot), tokens)| {
                assert_eq!(tokens.len(), expected_width[lane]);
                let proposals = drafter.take_proposals(slot);
                let base = drafter.base_position(slot);
                assert_eq!(base, lane as i64);
                assert_eq!(
                    drafter.committed_position(slot).unwrap(),
                    base + tokens.len() as i64 - 1
                );
                for (depth, proposal) in proposals.iter().enumerate() {
                    assert_eq!(proposal.position, (base + 2) as u64 + depth as u64);
                    assert_eq!(proposal.token, tokens[depth]);
                    assert_eq!(proposal.drawn_prob(), [0.25, 1.0, 0.5][lane]);
                }
                assert_eq!(proposals.len(), tokens.len());
                drafter.release(slot).unwrap();
                (tokens, proposals)
            })
            .collect::<Vec<_>>()
    };
    let together = run(&[0, 1, 2]);
    for (lane, observed) in together.into_iter().enumerate() {
        assert_eq!(observed, run(&[lane]).pop().unwrap());
    }
}

#[derive(Debug, PartialEq)]
struct LaneOutcome {
    emitted: Vec<i32>,
    accepted: usize,
    next_drafts: Vec<i32>,
    replaced: Vec<(usize, i32)>,
    positions: (i64, i64),
    drafter_base: i64,
    ngram: [i64; 2],
}

fn run_mtp_lane_verify(lanes: &[usize], peer: bool, pipeline: bool) -> Vec<LaneOutcome> {
    mock::reset();
    let ctx0 = Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1 = Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let target = batched_test_generator_with(ctx0, ctx1, peer, true, |options| {
        options.cuda_graph = true;
        options.fast_pipeline_stage = peer && pipeline;
        options.fast_ple_stage = peer && pipeline;
    });
    let mut backend = BatchedMtpBackend::new(target, batched_test_drafter(ctx1), 4)
        .unwrap()
        .with_pipeline_mtp(pipeline)
        .with_mtp_lane_threshold(Some(0.4))
        .unwrap();
    let widths = [1, 4, 2, 3, 4, 2, 1, 3];
    let mut inputs = Vec::new();
    let mut forced = Vec::new();
    let mut remaining = Vec::new();
    let mut targets = Vec::new();
    for &lane in lanes {
        let slot = backend.admit().unwrap();
        let prompt = [1, 2, 3];
        backend
            .prefill_chunk_mtp(slot, &prompt[..1 + lane % 3], None, true)
            .unwrap();
        let drafts: Vec<i32> = (0..widths[lane]).map(|i| ((lane + i) % 6) as i32).collect();
        let count = [0, drafts.len(), drafts.len() / 2][lane % 3];
        let mut rows = drafts.clone();
        rows.push(6);
        if count < drafts.len() {
            rows[count] = 6;
        }
        // Lane 1 stops on EOS after a full accept. Lane 0 exhausts its budget.
        // Lane 4's forced bonus must survive its shorter neighbors' windows.
        let mut force = vec![(widths[lane] + 1, 4)];
        if lane == 1 {
            rows[count] = 7;
        } else if lane == 4 {
            force.insert(0, (widths[lane], 5));
        }
        remaining.push(if lane == 0 { 1 } else { 20 });
        targets.push(rows);
        forced.push(force);
        inputs.push((slot, lane as i64, drafts));
    }
    let stop = MtpDraftStop {
        remaining,
        eos_ids: vec![7],
        forbid_tree_verify: false,
    };
    let slots: Vec<_> = inputs.iter().map(|i| i.0).collect();
    mock::clear_peer_copies();
    mock::clear_launches();
    let outcomes = if pipeline {
        assert!(
            backend
                .mtp_round_pipelined_with_stop(&inputs, &forced, &stop)
                .unwrap()
                .is_empty()
        );
        let mut outcomes = Vec::new();
        for group in 0..2 {
            let rows: Vec<_> = targets
                .iter()
                .skip(group)
                .step_by(2)
                .flatten()
                .copied()
                .collect();
            queue_verify_argmax(backend.generator(), &rows);
            let group_outcomes = if group == 0 {
                backend
                    .mtp_round_pipelined_with_stop(&inputs, &forced, &stop)
                    .unwrap()
            } else {
                backend.mtp_pipeline_drain().unwrap()
            };
            // DeviceMultiRows identifies the actual compact row boundaries of this
            // one target pass. A padded or one-slot-at-a-time verifier fails here.
            let mut next_row = 0;
            for (slot, _) in &group_outcomes {
                let idx = slots.iter().position(|req| req == slot).unwrap();
                let multi = backend
                    .generator()
                    .rank1_executor()
                    .device_multi_rows(slot.target.rank1)
                    .unwrap();
                assert_eq!(multi.first_row(), next_row);
                assert_eq!(multi.rows(), targets[idx].len());
                next_row += multi.rows();
            }
            assert_eq!(next_row, rows.len());
            outcomes.extend(group_outcomes);
        }
        if peer {
            let transfers: Vec<_> = mock::peer_copies().iter().map(|copy| copy.bytes).collect();
            assert_eq!(transfers, [12 * HC_WIDTH * 2, 16 * HC_WIDTH * 2]);
        }
        outcomes
    } else {
        queue_verify_argmax(backend.generator(), &targets.concat());
        slots
            .iter()
            .copied()
            .zip(
                backend
                    .mtp_round_with_stop(&inputs, &forced, &stop)
                    .unwrap(),
            )
            .collect()
    };
    let stats = backend.lane_verify_stats();
    let total_rows: usize = targets.iter().map(Vec::len).sum();
    assert_eq!(stats.rows, total_rows as u64);
    assert_eq!(stats.calls, if pipeline { 2 } else { 1 });
    assert_eq!(
        stats.mixed_calls,
        if lanes.len() > 1 { stats.calls } else { 0 }
    );
    assert_eq!(
        stats.mixed_rows,
        if lanes.len() > 1 { stats.rows } else { 0 }
    );
    assert_eq!(
        backend.stats().drafted_tokens,
        (total_rows - lanes.len()) as u64
    );
    let mut results: Vec<_> = outcomes
        .into_iter()
        .map(|(slot, outcome)| {
            let idx = slots.iter().position(|req| *req == slot).unwrap();
            let lane = lanes[idx];
            let final_position = (lane % 3 + outcome.accepted + 1) as i64;
            let positions = backend
                .generator()
                .committed_positions(slot.target)
                .unwrap();
            assert_eq!(positions, (final_position, final_position));
            let drafter_base = backend.drafter().base_position(slot.drafter);
            if lane <= 1 {
                assert!(outcome.next_drafts.is_empty());
                assert_eq!(drafter_base, (lane % 3) as i64);
            } else {
                assert_eq!(outcome.next_drafts.len(), 4);
                assert_eq!(drafter_base, final_position);
            }
            if lane == 4 {
                assert_eq!(outcome.replaced, [(4, 6)]);
                assert_eq!(outcome.emitted.last(), Some(&5));
            }
            let ngram = backend
                .generator()
                .rank0_ngram_context(slot.target)
                .unwrap();
            backend.release(slot).unwrap();
            (
                idx,
                LaneOutcome {
                    emitted: outcome.emitted,
                    accepted: outcome.accepted,
                    next_drafts: outcome.next_drafts,
                    replaced: outcome.replaced,
                    positions,
                    drafter_base,
                    ngram,
                },
            )
        })
        .collect();
    results.sort_by_key(|(i, _)| *i);
    let fresh = backend.admit().unwrap();
    assert_eq!(
        backend
            .generator()
            .committed_positions(fresh.target)
            .unwrap(),
        (-1, -1)
    );
    assert_eq!(backend.drafter().base_position(fresh.drafter), -1);
    backend.release(fresh).unwrap();
    results.into_iter().map(|(_, o)| o).collect()
}

#[test]
fn mtp_lane_pp2_eight_requests_match_independent_commits() {
    let lanes = [0, 1, 2, 3, 4, 5, 6, 7];
    let independent: Vec<_> = lanes
        .iter()
        .flat_map(|lane| run_mtp_lane_verify(&[*lane], false, false))
        .collect();
    for peer in [false, true] {
        assert_eq!(run_mtp_lane_verify(&lanes, peer, true), independent);
        assert_eq!(run_mtp_lane_verify(&lanes, peer, false), independent);
    }
}

#[test]
fn mtp_lane_sampled_cancel_preserves_staged_survivors_proposals_and_eos() {
    use crate::serve::engine::{BatchEvent, BatchedEngine, BatchedScheduler};

    mock::reset();
    let ctx0 = Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1 = Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let target = batched_test_generator_opts(ctx0, ctx1, true, false, true);
    let backend = BatchedMtpBackend::new(target, batched_test_drafter(ctx1), 4)
        .unwrap()
        .with_pipeline_mtp(true)
        .with_draft_sampling(true)
        .with_mtp_lane_threshold(Some(0.4))
        .unwrap();
    let mut engine =
        BatchedScheduler::new(backend, 3, 16, 4096, vec![7]).with_batched_prefill(true);
    // Identical p and q must accept both drafts. Choose a seed where dropping
    // the retained proposal laws would give a different plain target draw.
    let logits = [0.0, 0.0];
    let ids = [2, 3];
    let sampling = (0..64)
        .map(|seed| Sampling {
            temperature: 1.0,
            seed,
            ..Sampling::GREEDY
        })
        .find(|s| {
            sample::draft(&logits, &ids, s, 3).unwrap().token
                != sample::sample(&logits, &ids, 2, s, 3, |_| 0)
        })
        .unwrap();
    for (id, cap) in [(10, 2), (11, 2), (12, 4)] {
        engine.submit_sampled(id, vec![1], cap, sampling).unwrap();
    }
    let quarter: &[(i32, f32)] = &[(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0)];
    let half: &[(i32, f32)] = &[(2, 0.0), (3, 0.0)];
    let first: &[(i32, f32)] = &[(5, 0.0)];
    queue_topk(engine.backend().generator(), &[first; 3]);
    queue_drafter_topk(engine.backend().drafter(), &[quarter, quarter, half]);
    queue_drafter_topk(engine.backend().drafter(), &[half]);
    let mut events = Vec::new();
    engine.step(&mut events).unwrap();
    assert_eq!(events.len(), 3);
    events.clear();
    engine.step(&mut events).unwrap();
    assert!(events.is_empty());
    assert!(engine.backend().mtp_pipeline_pending());

    let eos: &[(i32, f32)] = &[(7, 0.0)];
    queue_topk(
        engine.backend().generator(),
        &[quarter, eos, half, half, eos],
    );
    engine.cancel(10).unwrap();
    let stats = engine.backend().lane_verify_stats();
    assert_eq!((stats.calls, stats.mixed_calls, stats.rows), (1, 1, 5));
    assert!(!engine.backend().mtp_pipeline_pending());
    engine.cancel(11).unwrap();
    assert_eq!(engine.capacity(), 3);
    engine.submit(13, vec![1, 2], 1).unwrap();
    engine.step(&mut events).unwrap();
    let survivor: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            BatchEvent::Token { id: 12, token } => Some(*token),
            _ => None,
        })
        .collect();
    let draft = |pos| sample::draft(&logits, &ids, &sampling, pos).unwrap().token;
    assert_eq!(survivor, [draft(2), draft(3), 7]);
    assert!(events.contains(&BatchEvent::Finished { id: 12, stop: true }));
    assert!(events.contains(&BatchEvent::Finished {
        id: 13,
        stop: false
    }));
    assert!(!events.iter().any(|e| matches!(
        e,
        BatchEvent::Token { id: 10 | 11, .. } | BatchEvent::Finished { id: 10 | 11, .. }
    )));
    assert!(engine.is_idle());
}
