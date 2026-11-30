use super::*;

#[path = "dflash2_prefill.rs"]
mod prefill;

fn target_k7<'a>(
    ctx0: &'a Context,
    ctx1: &'a Context,
    peer: bool,
) -> generate::BatchedGenerator<'a, 'a> {
    let (r0, r1) = target_k7_ranks(ctx0, ctx1, ExecutorOptions::default());
    let mut target = generate::BatchedGenerator::new(r0, r1).unwrap();
    let mode = if peer {
        generate::PpPeerRequest::On
    } else {
        generate::PpPeerRequest::Off
    };
    let access = target.peer_access().unwrap();
    target.configure_payload(mode, Some(access)).unwrap();
    target
}

fn target_k7_ranks<'a>(
    ctx0: &'a Context,
    ctx1: &'a Context,
    rank1_options: ExecutorOptions,
) -> (Layer0Executor<'a>, Layer0Executor<'a>) {
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let kernels = kernels_with_k8();
    let qsa = qsa_kernels();
    let ple = embedding_directory();
    let gdn = Directory::new();
    gdn_cuda::write_mock_pack_with_delta_replay(&gdn.0);
    let options = |base: ExecutorOptions| ExecutorOptions {
        max_decode_tokens: Some(8),
        max_context: Some(64),
        slots: Some(8),
        fast_commit: true,
        gdn_delta_replay: true,
        gdn_decode_fast: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_cuda_kernels: Some(gdn.0.clone()),
        qsa_kernels: Some(qsa.0.clone()),
        ..base
    };
    let r0 = load_range(
        ctx0,
        &package0,
        &kernels,
        &options(ExecutorOptions {
            pipeline_payload: true,
            ..ple_options(&package0, &ple)
        }),
    )
    .unwrap();
    let r1 = load_range(
        ctx1,
        &package1,
        &kernels,
        &options(ExecutorOptions {
            final_head: true,
            head_multi: true,
            ..rank1_options
        }),
    )
    .unwrap();
    (r0, r1)
}

#[test]
fn dflash2_pair_overlaps_real_rank_calls_and_keeps_each_snapshot_with_its_lanes() {
    for peer in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut target = target_k7(&ctx0, &ctx1, peer);
        target.enable_dflash2_taps().unwrap();
        let slots = (0..8).map(|_| target.admit().unwrap()).collect::<Vec<_>>();
        let prompt_len = |i: usize| 1 + i % 3;
        for (i, slot) in slots.iter().enumerate() {
            target
                .prefill_chunk(*slot, &vec![1; prompt_len(i)])
                .unwrap();
        }
        let r0_stream = target.rank0_executor().stream.raw_handle();
        let r1_stream = target.rank1_executor().stream.raw_handle();
        let order = [3, 1, 7, 0, 6, 4, 2, 5];
        let drafts: Vec<Vec<i32>> = order
            .iter()
            .map(|&i| (0..7).map(|r| ((r + i) % 7) as i32).collect())
            .collect();
        let verify: Vec<_> = order
            .iter()
            .zip(&drafts)
            .map(|(&i, ids)| (slots[i], i as i64, ids.as_slice()))
            .collect();
        let mut forced = vec![vec![]; 8];
        let mut target_rows = Vec::new();
        for (lane, &i) in order.iter().enumerate() {
            let accepted = i;
            let mut rows = drafts[lane].clone();
            rows.push(7);
            rows[accepted] = 7;
            if i == 3 {
                // The model disagreed at row 0. Forcing the draft there allows three accepts.
                rows[0] = 7;
                forced[lane].push((0, drafts[lane][0]));
            }
            target_rows.extend(rows);
        }
        for group in target_rows.chunks(4 * 8) {
            queue_verify_argmax(&target, group);
        }
        let mut primed = false;
        let (groups, _) = target
            .verify_dflash2_pair(&verify, &forced, |rank, rows| {
                let saved = rank.snapshot_dflash2_taps(rows)?;
                if !primed {
                    // Arming after A is saved excludes its serial rank-0 startup.
                    mock::hold_launch_rendezvous(r0_stream, r1_stream);
                    primed = true;
                }
                Ok(saved)
            })
            .unwrap();
        assert!(
            !mock::launch_gate_timed_out(),
            "B rank 0 and A rank 1 must both launch before either finishes"
        );
        for (group_no, group) in groups.iter().enumerate() {
            let lanes = &order[4 * group_no..4 * group_no + 4];
            assert!(
                group.rank0.matches(lanes.iter().map(|&i| (
                    slots[i].rank0,
                    prompt_len(i) as i64,
                    8
                )))
            );
            assert!(
                group.rank1.matches(lanes.iter().map(|&i| (
                    slots[i].rank1,
                    prompt_len(i) as i64,
                    8
                )))
            );
            assert_eq!(group.rows_per_lane, 8);
            for (n, (&i, out)) in lanes.iter().zip(&group.lanes).enumerate() {
                assert_eq!(out.request, slots[i]);
                assert_eq!(out.accepted.count, i);
                let mut expected = drafts[4 * group_no + n][..i].to_vec();
                expected.push(7);
                assert_eq!(out.accepted.emitted, expected);
                assert_eq!(out.replaced, if i == 3 { vec![(0, 7)] } else { vec![] });
                let last = (prompt_len(i) + i) as i64;
                assert_eq!(target.committed_positions(slots[i]).unwrap(), (last, last));
            }
        }
        let address =
            |snapshot: &Dflash2TapSnapshot| snapshot.with_matrix(|m| Ok(m.unwrap().data)).unwrap();
        assert_ne!(address(&groups[0].rank0), address(&groups[1].rank0));
        assert_ne!(address(&groups[0].rank1), address(&groups[1].rank1));
        // Cancellation can arrive immediately after the round. All lanes are
        // settled, and replacing one at the same slot invalidates its old generation.
        target.release(slots[3]).unwrap();
        let reused = target.admit().unwrap();
        assert_eq!(reused.rank0.slot_index(), slots[3].rank0.slot_index());
        assert_ne!(reused, slots[3]);
        assert!(
            !groups[0]
                .rank0
                .matches([reused, slots[1], slots[7], slots[0]].iter().map(|s| (
                    s.rank0,
                    prompt_len(s.rank0.slot_index()) as i64,
                    8
                )))
        );
        target.prefill_chunk(reused, &[1, 2]).unwrap();
        queue_verify_argmax(&target, &[7, 7, 7, 7]);
        queue_verify_argmax(&target, &[7, 7]);
        let tail = [
            (slots[1], 3, &[0][..]),
            (reused, 4, &[0][..]),
            (slots[4], 5, &[0][..]),
        ];
        let (groups, _) = target
            .verify_dflash2_pair(&tail, &[], |r, n| r.snapshot_dflash2_taps(n))
            .unwrap();
        assert_eq!((groups[0].lanes.len(), groups[1].lanes.len()), (2, 1));
        assert_eq!(target.committed_positions(reused).unwrap(), (2, 2));
        assert!(
            groups[0]
                .rank1
                .matches([(slots[1].rank1, 4, 2), (reused.rank1, 2, 2)])
        );
        for (i, slot) in slots.into_iter().enumerate() {
            target.release(if i == 3 { reused } else { slot }).unwrap();
        }
    }
}

#[test]
fn dflash2_pair_errors_resolve_both_groups_and_reject_aliased_slots_before_launch() {
    for failed_rank in [0, 1] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut target = batched_test_generator_opts(&ctx0, &ctx1, true, false, true);
        let a = target.admit().unwrap();
        let b = target.admit().unwrap();
        let row = (a, 1, &[2][..]);
        let hybrid = generate::BatchedRequest {
            rank0: b.rank0,
            rank1: a.rank1,
        };
        let mark = mock::launches().len();
        assert!(
            target
                .verify_dflash2_pair(&[row, (hybrid, 2, &[1])], &[], |_, _| Ok(()))
                .is_err()
        );
        assert_eq!(mock::launches().len(), mark);
        let stream = if failed_rank == 0 {
            target.rank0_executor().stream.raw_handle()
        } else {
            target.rank1_executor().stream.raw_handle()
        };
        let mut primed = false;
        let failed = target.verify_dflash2_pair(&[row, (b, 2, &[1])], &[], |_, _| {
            if !primed {
                mock::fail_once_on_stream(Operation::LaunchKernel, stream);
                primed = true;
            }
            Ok(())
        });
        assert!(primed && failed.is_err());
        target.release(a).unwrap();
        target.release(b).unwrap();
        let next = target.admit().unwrap();
        target.prefill_chunk(next, &[1, 2, 3]).unwrap();
        assert_eq!(target.committed_positions(next).unwrap(), (2, 2));
        target.release(next).unwrap();
    }
}

#[test]
fn dflash2_host_snapshots_keep_the_flat_token_and_layer_order_across_equal_groups() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut target = batched_test_generator_opts(&ctx0, &ctx1, false, false, true);
    target.enable_dflash2_taps().unwrap();
    let slots: Vec<_> = (0..4).map(|_| target.admit().unwrap()).collect();
    for slot in &slots {
        target.prefill_chunk(*slot, &[1, 2]).unwrap();
    }
    let layer_ids = [5, 15, 25, 35, 45];
    let order = [2, 0, 1, 3];
    let verify: Vec<_> = order
        .iter()
        .map(|&i| (slots[i], i as i64, &[1, 2][..]))
        .collect();
    let (groups, _) = target
        .verify_dflash2_pair(&verify, &[], |rank, rows| {
            // Mock kernels do not calculate HC means. Give each live physical row a
            // sentinel from the rank's actual latest-step metadata, independent of
            // which group the pipeline claims it is capturing.
            mock::clear_device_copies();
            let _saved = rank.snapshot_dflash2_taps(rows)?;
            let copies = mock::device_copies();
            let local_layers: Vec<_> = layer_ids
                .into_iter()
                .filter(|id| rank.layers().contains(id))
                .collect();
            assert_eq!(copies.len(), local_layers.len());
            for (layer, copy) in local_layers.into_iter().zip(copies) {
                let mut values = vec![0u16; rows * HIDDEN_SIZE];
                for (i, &live) in rank.scratch.latest_step.iter().enumerate() {
                    if !live {
                        continue;
                    }
                    for r in 0..rank.scratch.output_tokens[i] {
                        let flat = rank.scratch.output_compact[i][r];
                        values[flat * HIDDEN_SIZE..(flat + 1) * HIDDEN_SIZE]
                            .fill((i * 1000 + r * 100 + layer as usize) as u16);
                    }
                }
                mock::queue_download_contents(
                    copy.source,
                    values.into_iter().flat_map(u16::to_le_bytes).collect(),
                );
            }
            rank.read_dflash2_taps(rows)
        })
        .unwrap();
    for (g, group) in groups.into_iter().enumerate() {
        let mut taps = group.rank0;
        taps.extend(group.rank1);
        let features = generate::interleave_dflash2_taps(taps, 6).unwrap();
        for (row, features) in features.chunks_exact(5 * HIDDEN_SIZE).enumerate() {
            let slot = order[g * 2 + row / 3];
            for (slice, layer) in features.chunks_exact(HIDDEN_SIZE).zip(layer_ids) {
                let expected = (slot * 1000 + (row % 3) * 100 + layer as usize) as u16;
                assert!(slice.iter().all(|&value| value == expected));
            }
        }
    }
}
