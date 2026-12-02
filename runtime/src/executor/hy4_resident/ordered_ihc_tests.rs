use super::*;
use crate::cuda::ffi::mock::{LaunchRecord, Operation, StreamOp};
use ordered_ihc::{OrderedIhcSource, SCRATCH_BYTES};

#[test]
fn ordered_ihc_rejects_a_manifest_before_any_cuda_access() {
    mock::reset();
    let temp = TempDir::new("hy4-ihc-unsealed-pack");
    fs::write(temp.0.join("manifest.json"), b"{}").unwrap();
    assert!(
        OrderedIhcSource::open(&temp.0)
            .err()
            .unwrap()
            .contains("manifest must match")
    );
    assert!(mock::calls().is_empty());
}

#[test]
#[ignore = "requires pinned trained L0..2 and L41 slices and both sealed selector images; uses the CUDA mock"]
fn ordered_ihc_trained_pair_composes_with_the_singleton_head() -> Result<(), String> {
    mock::reset();
    cublaslt::mock::reset();
    let dir = env::var_os("HY4_RESIDENT_ORDERED_IHC").ok_or("need HY4_RESIDENT_ORDERED_IHC")?;
    let dir = Path::new(&dir);
    let source = OrderedIhcSource::open(dir)?;
    let temp = TempDir::new("hy4-ihc-mutated-image");
    fs::copy(dir.join("manifest.json"), temp.0.join("manifest.json")).map_err(err)?;
    let mut bad = fs::read(dir.join("candidate.cubin")).map_err(err)?;
    bad[0] ^= 1;
    fs::write(temp.0.join("candidate.cubin"), bad).map_err(err)?;
    assert!(
        OrderedIhcSource::open(&temp.0)
            .err()
            .unwrap()
            .contains("image must match")
    );
    assert!(mock::calls().is_empty());

    let ctx = [0, 1].map(|ordinal| Context::with_driver(mock::driver(), ordinal).unwrap());
    let layout = CacheLayout::new(16_384, 16, 0, 64).map_err(err)?;
    let (mut target, mut store) = submission_scopes::mock_rank_pair(ctx.each_ref(), layout)?;
    assert!(target.ranks.iter().all(|r| r.dev.strict_q1()));
    let before = mock::allocations();
    let before_bytes = mock::allocated_bytes();
    mock::set_function_registers("hy4_ihc_finish", 22);
    assert!(
        source
            .load(&ctx[0])
            .err()
            .unwrap()
            .contains("launch attributes")
    );
    assert_eq!(mock::allocated_bytes(), before_bytes);
    mock::set_function_registers("hy4_ihc_finish", 23);
    let mut packs = [Some(source.load(&ctx[0])?), Some(source.load(&ctx[1])?)];
    assert_eq!(
        mock::allocated_bytes() - before_bytes,
        2 * SCRATCH_BYTES as usize
    );
    let scratch: Vec<_> = mock::allocations()
        .into_iter()
        .filter(|allocation| !before.contains(allocation))
        .collect();
    assert_eq!(scratch.len(), 2);
    assert!(scratch.iter().all(|(_, bytes)| *bytes == 36));
    let head_dir = env::var_os("HY4_RESIDENT_HEAD_SINGLETON").ok_or("need HY4_RESIDENT_HEAD_SINGLETON")?;
    let mut head = Some(OrderedHeadSingletonSource::open(Path::new(&head_dir))?.load(&ctx[1])?);
    assert_eq!(mock::allocated_bytes() - before_bytes, 72);

    let left = store.open(&mut target, 0, &[]).map_err(err)?.0;
    let right = store.open(&mut target, 0, &[]).map_err(err)?.0;
    let prompt = [30; 32];
    let prefill = [
        store.begin_prefill(&mut target, left, &[11]).map_err(err)?,
        store
            .begin_prefill(&mut target, right, &prompt)
            .map_err(err)?,
    ];

    let test_pair = |target: &mut ResidentTarget<'_>, a: &TargetPlan<'_>, b: &TargetPlan<'_>| {
        assert_ne!(a.slot_index(), b.slot_index());
        mock::clear_launches();
        mock::clear_stream_log();
        mock::clear_calls();
        let mut order = Vec::new();
        let logits = target.forward_pair_scoped(a, b, HeadRows::Last, |t, r| {
            order.push((t, r, mock::launches().len()));
        })?;
        assert_eq!(logits.each_ref().map(|v| v.len()), [VOCAB; 2]);
        assert_eq!(
            order.iter().map(|&(t, r, _)| (t, r)).collect::<Vec<_>>(),
            [
                (a.ticket(), 0),
                (a.ticket(), 1),
                (b.ticket(), 0),
                (a.ticket(), 1),
                (b.ticket(), 1)
            ]
        );
        let calls = mock::calls();
        assert!(
            !calls.contains(&Operation::MemoryAllocate) && !calls.contains(&Operation::MemoryFree)
        );
        assert!(
            calls
                .iter()
                .filter(|&&op| op == Operation::StreamSynchronize)
                .count()
                >= 2
        );
        let streams: Vec<_> = mock::stream_log()
            .into_iter()
            .filter_map(|op| match op {
                StreamOp::Launch { stream } => Some(stream),
                _ => None,
            })
            .collect();
        let records = mock::launches();
        assert_eq!(streams.len(), records.len());
        let mut by_rank = [[0; 4]; 2];
        for (i, &(_, rank, first)) in order.iter().enumerate() {
            let end = order.get(i + 1).map_or(records.len(), |next| next.2);
            for launch in &records[first..end] {
                let index = match launch.name.as_str() {
                    "hy4_ihc_terms" => 0,
                    "hy4_ihc_finish" => 1,
                    "hy4_ihc_norm" => 2,
                    ordered_head_singleton::ENTRY => 3,
                    _ => continue,
                };
                by_rank[rank][index] += 1;
            }
        }
        Ok::<_, String>((records, streams, by_rank))
    };

    for (tickets, verify, m) in [(Some(prefill), false, 32), (None, true, 1), (None, true, 2)] {
        let tickets = if let Some(tickets) = tickets {
            tickets
        } else {
            let proposals = vec![66; m - 1];
            [
                store
                    .begin_verify(&mut target, left, 41, &proposals)
                    .map_err(err)?,
                store
                    .begin_verify(&mut target, right, 55, &proposals)
                    .map_err(err)?,
            ]
        };
        let [a, b] = tickets.map(|t| store.target(t).unwrap());
        let (off, _, counts) = test_pair(&mut target, &a, &b)?;
        assert_eq!(counts, [[0; 4]; 2]);
        for ihc in [false, true] {
            let baseline = if ihc {
                for (rank, pack) in target.ranks.iter_mut().zip(&mut packs) {
                    rank.dev.ordered_ihc = pack.take();
                }
                test_pair(&mut target, &a, &b)?.0
            } else {
                off.clone()
            };
            target.head.singleton = head.take();
            let (combined, _, counts) = test_pair(&mut target, &a, &b)?;
            let mut expected = if ihc && verify && m == 1 {
                [[12, 12, 6, 0], [6, 6, 4, 0]]
            } else {
                [[0; 4]; 2]
            };
            expected[1][3] = 2;
            assert_eq!(counts, expected);
            let mut substituted = baseline;
            for launch in substituted.iter_mut().filter(|l| l.name == "hy4_ordered_fp32_head") {
                launch.name = ordered_head_singleton::ENTRY.into();
                launch.grid = [(VOCAB / 32) as u32, 1, 1];
                launch.block = [128, 1, 1];
                launch.arguments[3] = VOCAB as u64;
            }
            assert_eq!(combined, substituted);

            mock::clear_launches();
            let logits = target.forward(&b, HeadRows::Last)?;
            assert_eq!(logits.len(), VOCAB);
            let launches = mock::launches();
            let count = |name| launches.iter().filter(|l| l.name == name).count();
            assert_eq!(count(ordered_head_singleton::ENTRY), 1);
            assert_eq!(count("hy4_ihc_terms"), if ihc && verify && m == 1 { 9 } else { 0 });
            if ihc && verify && m == 2 {
                mock::clear_launches();
                let logits = target.forward_independent_q1_scoped(&b, HeadRows::All, |_, _| ())?;
                assert_eq!(logits.len(), 2 * VOCAB);
                let launches = mock::launches();
                for entry in ["hy4_ihc_terms", "hy4_ihc_finish", "hy4_ihc_norm", ordered_head_singleton::ENTRY] {
                    assert!(!launches.iter().any(|l| l.name == entry), "unexpected {entry}");
                }
            }
            head = target.head.singleton.take();
        }
        let (on, streams, counts) = test_pair(&mut target, &a, &b)?;
        if verify && m == 1 {
            assert_eq!(counts, [[12, 12, 6, 0], [6, 6, 4, 0]]);
            let mut rebuilt = Vec::new();
            let mut stream_scratch = std::collections::BTreeMap::new();
            let mut uses = 0;
            let mut norms = 0;
            let mut heads = 0;
            let mut pairs = on.into_iter().zip(streams);
            while let Some((mut launch, stream)) = pairs.next() {
                match launch.name.as_str() {
                    "hy4_ihc_terms" => {
                        let (finish, consumer) = pairs.next().expect("missing iHC finish");
                        let [x, w, ptr, gates] = launch.arguments[..] else {
                            panic!("terms ABI")
                        };
                        let [fx, base, scale, fp, post, out, fg] = finish.arguments[..] else {
                            panic!("finish ABI")
                        };
                        assert_eq!(finish.name, "hy4_ihc_finish");
                        assert_eq!((stream, x, ptr, gates), (consumer, fx, fp, fg));
                        assert!(scratch.contains(&(ptr, 36)));
                        assert_eq!(*stream_scratch.entry(stream).or_insert(ptr), ptr);
                        assert_eq!(
                            (launch.grid, launch.block),
                            ([1, gates as u32 + 1, 1], [128, 1, 1])
                        );
                        assert_eq!((finish.grid, finish.block), ([1, 12, 1], [256, 1, 1]));
                        assert_eq!(post == 0, gates == 4);
                        heads += usize::from(gates == 4);
                        uses += 1;
                        launch = LaunchRecord {
                            name: "hy4_ordered_hc".into(),
                            grid: [1, 1, 1],
                            block: [32, 1, 1],
                            shared_memory_bytes: 0,
                            arguments: vec![x, w, base, scale, post, out, gates],
                        };
                    }
                    "hy4_ihc_norm" => {
                        assert_eq!((launch.grid, launch.block), ([1, 1, 1], [128, 1, 1]));
                        assert_eq!(launch.arguments[0], launch.arguments[2]);
                        assert_eq!(launch.arguments[3], 3072);
                        launch.name = "hy4_ordered_norm".into();
                        launch.block = [32, 1, 1];
                        norms += 1;
                    }
                    _ => {}
                }
                rebuilt.push(launch);
            }
            assert_eq!(rebuilt, off);
            assert_eq!((uses, norms, heads), (18, 10, 2));
            assert_eq!(stream_scratch.len(), 2);
            assert_ne!(
                stream_scratch.values().next(),
                stream_scratch.values().last()
            );

            target.head.singleton = head.take();
            mock::clear_calls();
            let mut failure_at = None;
            let injected = target.forward_pair_observed::<true, _>(
                &a,
                &b,
                HeadRows::Last,
                |_, _| (),
                |plan, dev, _, _| {
                    if plan.ticket() == b.ticket() && dev.rank == 0 {
                        // Fail the pair while both rank streams have had candidate work.
                        failure_at = Some(mock::calls().len());
                        return Err("mock failure after iHC launches".into());
                    }
                    Ok(())
                },
            );
            assert!(
                injected
                    .unwrap_err()
                    .contains("mock failure after iHC launches")
            );
            let calls = mock::calls();
            assert_eq!(
                calls[failure_at.expect("pair reached the injected failure")..]
                    .iter()
                    .filter(|&&op| op == Operation::StreamSynchronize)
                    .count(),
                2
            );
            assert!(!calls.contains(&Operation::MemoryFree));
            let _ = test_pair(&mut target, &a, &b)?;
            head = target.head.singleton.take();
        } else {
            assert_eq!(counts, [[0; 4]; 2]);
            assert_eq!(on, off);
        }
        for (rank, pack) in target.ranks.iter_mut().zip(&mut packs) {
            *pack = rank.dev.ordered_ihc.take();
        }
        for ticket in tickets {
            if verify {
                store.discard(ticket).map_err(err)?;
            } else {
                store
                    .finish(&mut target, ticket, Decision::Prefill)
                    .map_err(err)?;
            }
        }
    }
    Ok(())
}
