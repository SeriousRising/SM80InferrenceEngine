//! Exercise real rank submissions between authenticated short rank-zero and layer-41
//! checkpoints on the driver mock. The fixture checks range attribution, transfers and
//! copy order. The two complete ranks have a separate physical numerical gate.
use super::*;
use std::cell::RefCell;

struct Range<'a> {
    label: (Ticket, usize),
    peers: usize,
    downloads: usize,
    log: &'a RefCell<Vec<((Ticket, usize), Vec<usize>)>>,
}

impl Drop for Range<'_> {
    fn drop(&mut self) {
        assert_eq!(
            self.peers,
            mock::peer_copies().len(),
            "peer transfer included in a rank range"
        );
        self.log
            .borrow_mut()
            .push((self.label, mock::downloads()[self.downloads..].to_vec()));
    }
}

struct CheckedCopies<'a, 'c>(&'a mut ResidentTarget<'c>, usize);

impl CacheIo for CheckedCopies<'_, '_> {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        let mut want: Vec<_> = ops.iter().map(|op| op.src.rank).collect();
        want.dedup();
        let mut got = Vec::new();
        self.0.copy_scoped(ops, |rank| got.push(rank))?;
        assert_eq!(got, want);
        self.1 += ops.len();
        Ok(())
    }
}

fn with_rank_pair(
    layout: CacheLayout,
    run: impl FnOnce(ResidentTarget<'_>, CacheStore) -> Result<(), String>,
) -> Result<(), String> {
    mock::reset();
    cublaslt::mock::reset();
    let a = Context::with_driver(mock::driver(), 0).map_err(err)?;
    let b = Context::with_driver(mock::driver(), 1).map_err(err)?;
    let (target, store) = mock_rank_pair([&a, &b], layout)?;
    run(target, store)
}

pub(crate) fn mock_rank_pair<'c>(
    [a, b]: [&'c Context; 2],
    layout: CacheLayout,
) -> Result<(ResidentTarget<'c>, CacheStore), String> {
    let last_file = MappedFile::open(Path::new(&env_string("LAST_SLICE")?)).map_err(err)?;
    let last = ReferencePackage::open(
        last_file.bytes(),
        &env_string("LAST_SLICE_SHA256")?,
        Path::new(&env_string("CHECKPOINT")?),
    )
    .map_err(err)?;
    if !matches!(last.manifest().shape,ExecutionShape::Hy4Flash(s) if s.part==Part::Rank1 && s.first_layer==41 && s.last_layer==41)
    {
        return Err(
            "expected the checkpoint-native layer-41 slice and real vocabulary head".into(),
        );
    }
    with_slice(|first, packs, layers| {
        let rows = layout.max_stage_rows();
        let mode = checkpoint_gate::mode()?;
        let r0 = Rank::from_source(
            a,
            0,
            &layout,
            0..layers,
            first,
            packs,
            mode,
            Blas::with_library(a, cublaslt::mock::library()).map_err(err)?,
        )?;
        let r1 = Rank::from_source(
            b,
            1,
            &layout,
            41..42,
            &last,
            packs,
            mode,
            Blas::with_library(b, cublaslt::mock::library()).map_err(err)?,
        )?;
        let mut target = ResidentTarget {
            startup_sources: None,
            head: Head::new(&r1, rows)?,
            input: Input::new(a, first.host_tensors().clone(), rows)?,
            ranks: [r0, r1],
            transfer: Transfer::Peer,
            peer_event: a.sync_event().map_err(err)?,
            peer_event_r1: b.sync_event().map_err(err)?,
            prefill_codec: PrefillCodec::Off,
            pending: None,
            trace_enabled: false,
            routing: HashMap::new(),
            retired: None,
        };
        if let Some(path) = env::var_os("HY4_RESIDENT_MOCK_ORDERED_EXPERT") {
            let source = OrderedExpertPrefillSource::open(Path::new(&path), OrderedExpertWidths::W20)?;
            for rank in &mut target.ranks {
                rank.graph.ordered_expert_prefill = Some(source.load(rank.dev.ctx)?);
            }
        }
        let store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
        Ok((target, store))
    })
}

pub(crate) fn mock_head_scores(target: &ResidentTarget<'_>, tokens: &[usize]) {
    for &token in tokens {
        let mut scores = vec![0; 4 * VOCAB];
        scores[4 * token..4 * token + 4].copy_from_slice(&1.0f32.to_le_bytes());
        mock::queue_download_contents(target.head.logits.raw_address(), scores);
    }
}

#[test]
#[ignore = "requires native HY4_RESIDENT_SLICE and HY4_RESIDENT_LAST_SLICE, their detached digests and both kernel packs; uses the CUDA mock"]
fn capture_ranges_follow_request_and_rank_for_real_submissions() -> Result<(), String> {
    with_rank_pair(CacheLayout::new(16_384, 16, 0, 6).map_err(err)?, |mut target, mut store| {
        let (left, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let (right, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let ta = store.begin_prefill(&mut target, left, &[12]).map_err(err)?;
        let tb = store
            .begin_prefill(&mut target, right, &[29, 41, 58])
            .map_err(err)?;
        let log = RefCell::new(Vec::new());
        let enter = |ticket, rank| Range {
            label: (ticket, rank),
            peers: mock::peer_copies().len(),
            downloads: mock::downloads().len(),
            log: &log,
        };
        let result = target.forward_pair_scoped(
            &store.target(ta).map_err(err)?,
            &store.target(tb).map_err(err)?,
            HeadRows::All,
            enter,
        )?;
        assert_eq!(result.map(|v| v.len()), [VOCAB, 3 * VOCAB]);
        assert_eq!(
            *log.borrow(),
            [
                ((ta, 0), vec![]),
                ((ta, 1), vec![]),
                ((tb, 0), vec![]),
                ((ta, 1), vec![4 * VOCAB]),
                ((tb, 1), vec![3 * 4 * VOCAB])
            ]
        );
        let mut copies = CheckedCopies(&mut target, 0);
        for ticket in [ta, tb] {
            store
                .finish(&mut copies, ticket, Decision::Prefill)
                .map_err(err)?;
        }
        assert!(copies.1 > 2);
        let tc = store.begin_verify(&mut target, left, 7, &[]).map_err(err)?;
        log.borrow_mut().clear();
        let out = target.forward_scoped(&store.target(tc).map_err(err)?, HeadRows::Last, enter)?;
        assert_eq!(out.len(), VOCAB);
        assert_eq!(
            *log.borrow(),
            [((tc, 0), vec![]), ((tc, 1), vec![4 * VOCAB])]
        );
        store.discard(tc).map_err(err)?;
        target.drain()
    })
}

fn env_string(key: &str) -> Result<String, String> {
    env::var(format!("HY4_RESIDENT_{key}")).map_err(err)
}

#[test]
#[ignore = "requires both full trained ranks, DFly2, sealed W12/packed/cyclic32 packs and frozen 14K/81K IDs; uses the CUDA mock"]
fn packed_consumer_preserves_full_rank_launches_and_verification() -> Result<(), String> {
    use crate::executor::sample::Sampling;
    use crate::hy4_dfly::{DflyKernelPack, DflyModel, ResidentDfly};
    use mock::Operation::{CopyDeviceToDevice, CopyDeviceToHost, CopyHostToDevice, CopyPeer,
                          EventSynchronize, StreamSynchronize};

    const PACKED: &str = "hy4_reuse_consume_packed";
    const CYCLIC: &str = "hy4_reuse_project_cyclic32";
    let qualification = env_string("PACKED_QUALIFICATION_SHA256").ok();
    let packed = PackedConsumerSource::open(Path::new(&env_string("PACKED_CONSUMER")?), qualification.as_deref())?;
    let identity = packed.identity();
    let geometry = identity["geometry"].as_array().unwrap();
    let cyclic = Cyclic32Source::open(Path::new(&env_string("CYCLIC32")?))?;
    let checkpoint = env_string("CHECKPOINT")?;
    let packs = env_string("PACKS")?;
    let draft_model = DflyModel::load(Path::new(&env_string("DFLY_PACKAGE")?),
        &env_string("DFLY_MANIFEST_SHA256")?, Path::new(&checkpoint))?;
    let draft_pack = DflyKernelPack::open(Path::new(&env_string("DFLY_CUBIN")?),
        &env_string("DFLY_CUBIN_SHA256")?)?;
    let layout = CacheLayout::new(1_048_576, 1, 0, 64).map_err(err)?;
    mock::reset();
    cublaslt::mock::reset();
    let a = Context::with_driver(mock::driver(), 0).map_err(err)?;
    let b = Context::with_driver(mock::driver(), 1).map_err(err)?;
    let load = |rank: usize, ctx| {
        let file = MappedFile::open(Path::new(&env_string(&format!("RANK{rank}"))?)).map_err(err)?;
        let sha = env_string(&format!("RANK{rank}_SHA256"))?;
        let source = ReferencePackage::open(file.bytes(), &sha, Path::new(&checkpoint)).map_err(err)?;
        let split = layout.split();
        weights_for_rank(source.manifest(), rank, split)?;
        let loaded = Rank::from_source(ctx, rank, &layout, split.span(rank), &source,
            Path::new(&packs), MathMode::ReuseKvPrefillStrictQ1,
            Blas::with_library(ctx, cublaslt::mock::library()).map_err(err)?)?;
        Ok::<_, String>((loaded, source.host_tensors().clone()))
    };
    let (left, host) = load(0, &a)?;
    let (right, _) = load(1, &b)?;
    let mut target = ResidentTarget {
        head: Head::new(&right, 64)?,
        input: Input::new(&a, host, 64)?,
        ranks: [left, right],
        startup_sources: None,
        transfer: Transfer::Peer,
        peer_event: a.sync_event().map_err(err)?,
        peer_event_r1: b.sync_event().map_err(err)?,
        prefill_codec: PrefillCodec::Off,
        pending: None,
        trace_enabled: false,
        routing: HashMap::new(),
        retired: None,
    };
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    let mut packed = [Some(packed.load(&a)?), Some(packed.load(&b)?)];
    let mut cyclic = [Some(cyclic.load(&a)?), Some(cyclic.load(&b)?)];
    let clear_dispatch = || {
        mock::clear_launches();
        mock::clear_calls();
        mock::clear_uploads();
        mock::clear_device_copies();
        mock::clear_peer_copies();
    };
    let copies = || {
        let calls = mock::calls().into_iter()
            .filter(|op| matches!(op, CopyDeviceToDevice | CopyDeviceToHost | CopyHostToDevice | CopyPeer
                                       | EventSynchronize | StreamSynchronize))
            .collect::<Vec<_>>();
        (calls, mock::uploads(), mock::downloads(), mock::device_copies(), mock::peer_copies())
    };
    for (input, depth) in [("PREFILL_14K_IDS", 14_000), ("PREFILL_81K_IDS", 81_000)] {
        let raw = fs::read(env_string(input)?).map_err(err)?;
        assert_eq!(raw.len(), 4 * depth);
        let prompt: Vec<_> = raw.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
        let (slot, _) = store.open(&mut target, 0, &prompt).map_err(err)?;
        for (i, rows) in prompt.chunks(64).enumerate() {
            let past = i * 64;
            let ticket = store.begin_prefill(&mut target, slot, rows).map_err(err)?;
            if (qualification.is_some() && depth == 14_000)
                || matches!(past, 0 | 960 | 4032 | 8064 | 8128 | 8192 | 13888 | 13952 | 14016 | 80960)
            {
                let plan = store.target(ticket).map_err(err)?;
                let head = if past + rows.len() == depth { HeadRows::Last } else { HeadRows::None };
                // Each arm starts before the same incremental page-ID upload.
                let slot_index = plan.slot_index();
                let page_tables = target.ranks.each_mut()
                    .map(|rank| rank.graph.attention.page_table_for_test()[slot_index]);
                clear_dispatch();
                target.forward_prefill_scoped(&plan, head, |_, _| ())?;
                let control = mock::launches();
                let original_copies = copies();
                let heads = geometry.iter().find(|g| g["past"] == past && g["rows"] == rows.len())
                    .map(|g| g["heads"].as_array().unwrap());
                let trials: &[(bool, bool)] = if qualification.is_some() && !matches!(past, 8128 | 13952) {
                    &[(true, false)]
                } else {
                    &[(true, false), (false, true), (true, true)]
                };
                for &(p, c) in trials {
                    for (rank, resident) in target.ranks.iter_mut().enumerate() {
                        resident.graph.attention.page_table_for_test()[slot_index] = page_tables[rank];
                        if p { resident.dev.packed_consumer = packed[rank].take(); }
                        if c { resident.dev.cyclic32 = cyclic[rank].take(); }
                    }
                    clear_dispatch();
                    let before = mock::allocated_bytes();
                    let mut ranks = vec![];
                    target.forward_prefill_scoped(&plan, head, |_, rank| {
                        ranks.push((rank, mock::launches().len()));
                    })?;
                    assert_eq!(mock::allocated_bytes(), before);
                    assert_eq!(copies(), original_copies, "copy or fence differs at {past}+{}", rows.len());
                    let counts = target.last_reuse_dispatches();
                    let expected_proj = if c && past == 13952 { [112, 80] } else { [0, 0] };
                    assert_eq!(counts.map(|x| x.cyclic32), expected_proj);
                    let mut submitted = mock::launches();
                    let mut observed = [0; 2];
                    assert_eq!(submitted.len(), control.len());
                    for (index, launch) in submitted.iter_mut().enumerate() {
                        let baseline = &control[index];
                        if baseline.name == "hy4_reuse_consume" {
                            let should_pack = p && heads.is_some_and(|set| set.iter().any(|h| h == baseline.arguments[16]));
                            assert_eq!(launch.name == PACKED, should_pack);
                        }
                        if launch.name == PACKED {
                            let (rank, _) = ranks.iter().rfind(|&&(_, offset)| offset <= index).unwrap();
                            observed[*rank] += 1;
                            assert_eq!(baseline.name, "hy4_reuse_consume");
                            assert_eq!(control[index - 1].name, "hy4_reuse_project");
                            assert_eq!(launch.arguments[0], launch.arguments[8]);
                            assert_eq!(launch.block, [128, 1, 1]);
                            assert_eq!(launch.shared_memory_bytes, 0);
                            let args = &launch.arguments;
                            let indexed = args[2] != 0;
                            let first = args[14];
                            let count = (rows.len() as u64 - first).min(32);
                            let context = (past + rows.len()) as u64;
                            let heads = if indexed { 32 } else { 64 };
                            let end = past as u64 + first + count;
                            let capacity = end.min(if indexed { count * 2048 } else { 511 + count });
                            let stripe = heads.min(65536 / capacity);
                            assert_eq!(args[9..11], [past as u64, context]);
                            assert_eq!(args[12..14], [capacity, end.min(if indexed { 2048 } else { 512 })]);
                            assert_eq!(args[16], heads);
                            assert_eq!(launch.grid, [count as u32, stripe.min(heads - args[15]) as u32, 1]);
                            launch.name = baseline.name.clone();
                        } else if launch.name == CYCLIC {
                            assert_eq!(baseline.name, "hy4_reuse_project");
                            assert_eq!(launch.grid, [192, 4, 7]);
                            launch.name = baseline.name.clone();
                            launch.grid = baseline.grid;
                        }
                    }
                    assert_eq!(observed, counts.map(|x| x.packed_consumer));
                    if qualification.is_none() && p {
                        let expected = match (past, rows.len()) {
                            (8128, 64) => [86, 70],
                            (13952, 48) => [142, 110],
                            _ => [0, 0],
                        };
                        assert_eq!(observed, expected);
                    }
                    assert_eq!(submitted, control);
                    for (rank, dev) in target.ranks.iter_mut().map(|rank| &mut rank.dev).enumerate() {
                        if p { packed[rank] = dev.packed_consumer.take(); }
                        if c { cyclic[rank] = dev.cyclic32.take(); }
                    }
                }
            }
            store.finish(&mut target, ticket, Decision::Prefill).map_err(err)?;
            clear_dispatch();
        }
        if depth == 14_000 {
            for (rank, dev) in target.ranks.iter_mut().map(|rank| &mut rank.dev).enumerate() {
                dev.packed_consumer = packed[rank].take();
                dev.cyclic32 = cyclic[rank].take();
            }
            for proposed in [&[][..], &[43, 44][..]] {
                let ticket = store.begin_verify(&mut target, slot, 42, proposed).map_err(err)?;
                let plan = store.target(ticket).map_err(err)?;
                target.forward(&plan, HeadRows::All)?;
                if !proposed.is_empty() {
                    target.forward_independent_q1_scoped(&plan, HeadRows::All, |_, _| ())?;
                }
                assert!(target.last_reuse_dispatches().iter().all(|c| c.packed_consumer == 0 && c.cyclic32 == 0));
                store.discard(ticket).map_err(err)?;
            }
            let (ctx, stream, _, _, _) = target.rank1_device();
            let draft = ResidentDfly::load(&draft_model, ctx, stream, &draft_pack)?;
            let ticket = store.begin_draft(slot).map_err(err)?;
            draft.propose(&target, &store.draft(ticket).map_err(err)?, 42, Sampling::GREEDY)?;
            assert!(mock::launches().iter().all(|l| l.name != PACKED && l.name != CYCLIC));
            store.discard(ticket).map_err(err)?;
            drop(draft);
            for (rank, dev) in target.ranks.iter_mut().map(|rank| &mut rank.dev).enumerate() {
                packed[rank] = dev.packed_consumer.take();
                cyclic[rank] = dev.cyclic32.take();
            }
        }
        store.cancel(slot).map_err(err)?;
    }
    target.drain()
}

#[test]
#[ignore = "requires authenticated L0..2/L41 and DFly2 slices, W22 serving packs, and the Pack32 release; uses the CUDA mock"]
fn pack32_trained_pair_preserves_router_operands_and_dispatch_scope() -> Result<(), String> {
    use super::ordered_expert_prefill::{ENTRY, PACK32_ENTRY};
    use crate::executor::sample::Sampling;
    use crate::hy4_dfly::{DflyKernelPack, DflyModel, ResidentDfly};

    let source = Pack32ExpertSource::open(Path::new(&env_string("PACK32_EXPERT")?))?;
    let prefill = OrderedExpertPrefillSource::open(
        Path::new(&env_string("MOCK_ORDERED_EXPERT")?), OrderedExpertWidths::W22,
    )?;
    let draft_model = DflyModel::load(
        Path::new(&env_string("DFLY_PACKAGE")?),
        &env_string("DFLY_MANIFEST_SHA256")?,
        Path::new(&env_string("CHECKPOINT")?),
    )?;
    let draft_pack = DflyKernelPack::open(
        Path::new(&env_string("DFLY_CUBIN")?), &env_string("DFLY_CUBIN_SHA256")?,
    )?;
    with_rank_pair(CacheLayout::new(16_384, 16, 0, 64).map_err(err)?, |mut target, mut store| {
        let [a, b] = [120000, 42].map(|id| {
            store.open(&mut target, 0, &[id]).unwrap().0
        });
        let ready = store.begin_prefill(&mut target, a, &[120000]).map_err(err)?;
        let m1 = store.target(ready).map_err(err)?;
        mock::clear_launches();
        target.forward(&m1, HeadRows::Last)?;
        let single_prefill = mock::launches();
        for rank in &mut target.ranks {
            assert!(rank.graph.moe.pack32_compatible);
            rank.graph.pack32_expert = Some(source.load(rank.dev.ctx)?);
            rank.graph.ordered_expert_prefill = Some(prefill.load(rank.dev.ctx)?);
        }
        mock::clear_launches();
        target.forward(&m1, HeadRows::Last)?;
        assert_eq!(target.last_pack32_expert_dispatches(), [0, 0]);
        assert_eq!(mock::launches(), single_prefill);
        store.finish(&mut target, ready, Decision::Prefill).map_err(err)?;

        let ready = store.begin_prefill(&mut target, b, &[42; 32]).map_err(err)?;
        mock::clear_launches();
        target.forward(&store.target(ready).map_err(err)?, HeadRows::Last)?;
        assert_eq!(target.last_ordered_expert_dispatches(), [6, 3]);
        assert_eq!(target.last_pack32_expert_dispatches(), [0, 0]);
        assert_eq!(mock::launches().iter().filter(|l| l.name == ENTRY).count(), 9);
        store.finish(&mut target, ready, Decision::Prefill).map_err(err)?;

        let ta = store.begin_verify(&mut target, a, 220, &[]).map_err(err)?;
        let tb = store.begin_verify(&mut target, b, 221, &[]).map_err(err)?;
        let plans = [store.target(ta).map_err(err)?, store.target(tb).map_err(err)?];
        let pair = |target: &mut ResidentTarget<'_>| {
            mock::clear_launches();
            let mut ranges = vec![];
            let (logits, counts) = target.forward_verify_pair_scoped(
                &plans[0], &plans[1], HeadRows::All, |ticket, rank| {
                    ranges.push((ticket, rank, mock::launches().len()));
                },
            )?;
            assert_eq!(logits.map(|rows| rows.len()), [VOCAB; 2]);
            Ok::<_, String>((counts, ranges, mock::launches()))
        };
        let (counts, ranges, candidate) = pair(&mut target)?;
        assert_eq!(counts, [[6, 3]; 2]);
        let selected = target.ranks.each_mut().map(|rank| rank.graph.pack32_expert.take());
        let (counts, control_ranges, mut control) = pair(&mut target)?;
        assert_eq!(counts, [[0, 0]; 2]);
        assert_eq!(ranges, control_ranges);
        for (i, (_, rank, start)) in ranges.iter().copied().enumerate() {
            let end = ranges.get(i + 1).map_or(candidate.len(), |r| r.2);
            let changed: Vec<_> = candidate[start..end].iter().filter(|l| l.name == PACK32_ENTRY).collect();
            if changed.is_empty() {
                assert_eq!(rank, 1); // The paired schedule also enters rank 1 for the head alone.
                continue;
            }
            assert_eq!(changed.len(), [6, 3][rank]);
            for trio in changed.chunks_exact(3) {
                assert_eq!(trio.iter().map(|l| l.arguments[7]).collect::<Vec<_>>(), [16, 16, 1]);
                assert!(trio.iter().all(|l| l.grid == [48, 16, 1] && l.block == [128, 1, 1]));
                assert!(trio.iter().all(|l| l.arguments[4..6] == trio[0].arguments[4..6]));
            }
        }
        for launch in &mut control {
            if launch.name == "hy4_fidelity_expert" {
                launch.name = PACK32_ENTRY.into();
            }
        }
        assert_eq!(control, candidate);
        for (rank, kernel) in target.ranks.iter_mut().zip(selected) {
            rank.graph.pack32_expert = kernel;
        }
        mock::clear_launches();
        target.forward_independent_q1_scoped(&plans[0], HeadRows::All, |_, _| ())?;
        assert_eq!(target.last_pack32_expert_dispatches(), [0, 0]);
        assert!(mock::launches().iter().all(|l| l.name != PACK32_ENTRY));
        for ticket in [ta, tb] {
            store.discard(ticket).map_err(err)?;
        }

        let batched = store.begin_verify(&mut target, a, 220, &[221, 222]).map_err(err)?;
        mock::clear_launches();
        target.forward(&store.target(batched).map_err(err)?, HeadRows::All)?;
        assert_eq!(target.last_pack32_expert_dispatches(), [0, 0]);
        assert!(mock::launches().iter().all(|l| l.name != PACK32_ENTRY));
        store.discard(batched).map_err(err)?;

        let (ctx, stream, _, _, _) = target.rank1_device();
        let draft = ResidentDfly::load(&draft_model, ctx, stream, &draft_pack)?;
        let ticket = store.begin_draft(a).map_err(err)?;
        mock::clear_launches();
        draft.propose(&target, &store.draft(ticket).map_err(err)?, 220, Sampling::GREEDY)?;
        let launches = mock::launches();
        assert!(!launches.is_empty() && launches.iter().all(|l| l.name != PACK32_ENTRY));
        store.discard(ticket).map_err(err)?;
        target.drain()
    })
}

#[test]
#[ignore = "requires authenticated rank slices, W12 and cyclic32 packs, and the frozen 81K prompt IDs; uses the CUDA mock"]
fn cyclic32_replaces_only_the_measured_indexed_prefill_projections() -> Result<(), String> {
    use mock::Operation::{CopyDeviceToHost, EventSynchronize, StreamSynchronize};

    let waits_and_reads = || mock::calls().into_iter()
        .filter(|op| matches!(op, CopyDeviceToHost | EventSynchronize | StreamSynchronize))
        .collect::<Vec<_>>();
    let source = Cyclic32Source::open(Path::new(&env_string("CYCLIC32")?))?;
    assert!(checkpoint_gate::mode()?.reuse_kv_prefill());
    with_rank_pair(CacheLayout::new(1_048_576, 1, 0, 64).map_err(err)?, |mut target, mut store| {
        let [left, right] = target.ranks.each_ref().map(|r| source.load(r.dev.ctx));
        let mut kernels = [Some(left?), Some(right?)];
        for (input, depth) in [("PREFILL_14K_IDS", 14_000), ("PREFILL_81K_IDS", 81_000)] {
            let raw = fs::read(env_string(input)?).map_err(err)?;
            assert_eq!(raw.len(), depth * 4);
            let prompt: Vec<_> = raw.chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            let (slot, _) = store.open(&mut target, 0, &prompt).map_err(err)?;
            for (i, rows) in prompt.chunks(64).enumerate() {
                let past = i * 64;
                let ticket = store.begin_prefill(&mut target, slot, rows).map_err(err)?;
                if matches!(past, 13888 | 13952 | 14016 | 80960) {
                    let plan = store.target(ticket).map_err(err)?;
                    let head = if past + rows.len() == depth { HeadRows::Last } else { HeadRows::None };
                    mock::clear_launches();
                    mock::clear_calls();
                    target.forward(&plan, head)?;
                    let control = mock::launches();
                    let calls = waits_and_reads();
                    for (rank, kernel) in target.ranks.iter_mut().zip(&mut kernels) {
                        rank.dev.cyclic32 = kernel.take();
                    }
                    mock::clear_calls();
                    mock::clear_launches();
                    target.forward(&plan, head)?;
                    for (rank, kernel) in target.ranks.iter_mut().zip(&mut kernels) {
                        *kernel = rank.dev.cyclic32.take();
                    }
                    let mut candidate = mock::launches();
                    let mut replaced = 0usize;
                    for (a, b) in control.iter().zip(&mut candidate) {
                        if b.name == "hy4_reuse_project_cyclic32" {
                            assert_eq!(past, 13952);
                            assert_ne!(b.arguments[1], 0);
                            assert_eq!(b.grid, [192, 4, 7]);
                            assert_eq!(a.name, "hy4_reuse_project");
                            assert_eq!(b.arguments[6..8], [13952, (past + rows.len()) as u64]);
                            assert!(b.arguments[9] == 13984 || b.arguments[9] == (past + rows.len()) as u64);
                            b.name = a.name.clone();
                            b.grid = a.grid;
                            replaced += 1;
                        }
                    }
                    assert_eq!(candidate, control);
                    assert_eq!(waits_and_reads(), calls);
                    let counts = if past == 13952 { [32, 16] } else { [0, 0] };
                    assert_eq!(replaced, counts.iter().sum::<usize>());
                    assert_eq!(target.last_reuse_dispatches().map(|calls| calls.cyclic32), counts);
                }
                store.finish(&mut target, ticket, Decision::Prefill).map_err(err)?;
                mock::clear_calls();
            }
            assert_eq!(store.cancel(slot).map_err(err)?, crate::hy4_cache::Cancellation::Released);
        }
        target.drain()
    })
}

#[test]
#[ignore = "requires authenticated L0..2/L41 slices, pinned reuse packs, and the frozen 14K prompt IDs; uses the CUDA mock"]
fn large_prefill_submits_the_full_ticket_on_both_trained_rank_slices() -> Result<(), String> {
    let raw = fs::read(env_string("PREFILL_PROMPT_IDS")?).map_err(err)?;
    assert_eq!(raw.len(), 14_000 * 4);
    let prompt: Vec<_> = raw.chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert!(checkpoint_gate::mode()?.reuse_kv_prefill());
    let layout = CacheLayout::new(1_048_576, 1, 0, 3072).map_err(err)?;
    with_rank_pair(layout, |mut target, mut store| {
        for width in [64usize, 512, 1024, 2048, 3072] {
            let (slot, _) = store.open(&mut target, 0, &prompt).map_err(err)?;
            for (i, rows) in prompt.chunks(width).enumerate() {
                let past = i * width;
                let ticket = store.begin_prefill(&mut target, slot, rows).map_err(err)?;
                mock::clear_launches();
                mock::clear_peer_copies();
                let mut ranks = Vec::new();
                let last = past + rows.len() == prompt.len();
                let scores = target.forward_scoped(
                    &store.target(ticket).map_err(err)?,
                    if last { HeadRows::Last } else { HeadRows::None },
                    |actual, rank| {
                        assert_eq!(actual, ticket);
                        ranks.push(rank);
                    },
                )?;
                assert_eq!(ranks, [0, 1]);
                assert_eq!(scores.len(), if last { VOCAB } else { 0 });
                assert_eq!(
                    mock::peer_copies().iter().map(|copy| copy.bytes).collect::<Vec<_>>(),
                    [rows.len() * HIDDEN * STREAMS * 2],
                );
                let launches = mock::launches();
                let packed: Vec<_> = launches.iter()
                    .filter(|launch| launch.name == "hy4_prefill_index_scores")
                    .collect();
                let end = past + rows.len();
                if end > 2048 {
                    assert!(!packed.is_empty());
                    for l in packed {
                        assert_eq!(l.grid, [rows.len().div_ceil(4) as u32, (end / 4).div_ceil(16) as u32, 1]);
                    }
                } else {
                    assert!(packed.is_empty());
                }
                let slabs: Vec<_> = launches.windows(3)
                    .filter(|ops| ops[0].name == "hy4_reuse_positions")
                    .map(|ops| {
                        assert_eq!(ops[1].name, "hy4_reuse_project");
                        assert_eq!(ops[2].name, "hy4_reuse_consume");
                        ops[2].grid[0] as usize
                    })
                    .collect();
                let expected: Vec<_> = rows.chunks(32)
                    .map(|slab| slab.len())
                    .collect();
                assert_eq!(slabs, expected.repeat(4));
                let commit = store.finish(&mut target, ticket, Decision::Prefill).map_err(err)?;
                assert_eq!((commit.consumed, commit.end), (rows.len(), end));
            }
            assert_eq!(store.cancel(slot).map_err(err)?, crate::hy4_cache::Cancellation::Released);
        }
        target.drain()
    })
}

#[test]
#[ignore = "requires the authenticated L0..2/L41 slices and ordered packs; executes both ranks on the CUDA driver mock"]
fn one_m6_ticket_submits_six_q1_operators_and_one_handoff() -> Result<(), String> {
    with_rank_pair(CacheLayout::new(16_384, 16, 0, 6).map_err(err)?, |mut target, mut store| {
        let (slot, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let pre = store
            .begin_prefill(&mut target, slot, &[120000])
            .map_err(err)?;
        let plan = store.target(pre).map_err(err)?;
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::All, |_, _| ())
                .is_err()
        );
        target.forward(&plan, HeadRows::Last)?;
        store
            .finish(&mut target, pre, Decision::Prefill)
            .map_err(err)?;
        let ticket = store
            .begin_verify(&mut target, slot, 220, &[516, 220, 516, 220, 1366])
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::Last, |_, _| ())
                .is_err()
        );
        mock::clear_launches();
        let peers = mock::peer_copies().len();
        let mut scopes = Vec::new();
        let logits = target
            .forward_independent_q1_scoped(&plan, HeadRows::All, |t, r| scopes.push((t, r)))?;
        assert_eq!(scopes, [(ticket, 0), (ticket, 1)]);
        assert_eq!(mock::peer_copies().len(), peers + 1);
        assert_eq!(mock::peer_copies()[peers].bytes, 6 * HIDDEN * STREAMS * 2);
        assert_eq!(logits.len(), 6 * VOCAB);
        let records = mock::launches();
        let named = |name: &str| {
            records
                .iter()
                .filter(|l| l.name == name)
                .collect::<Vec<_>>()
        };
        for name in [
            "hy4_ordered_hc",
            "hy4_engram_project",
            "hy4_ordered_bf16",
            "hy4_fidelity_input",
        ] {
            let runs = named(name);
            assert!(!runs.is_empty(), "missing {name}");
            let axis = usize::from(matches!(name, "hy4_ordered_bf16" | "hy4_fidelity_input"));
            assert!(runs.iter().all(|r| r.grid[axis] == 1), "{name}");
        }
        let heads = named("hy4_ordered_fp32_head");
        assert_eq!(heads.len(), 6);
        for r in 0..6 {
            assert_eq!(
                heads[r].arguments[0],
                heads[0].arguments[0] + (4 * r * HIDDEN) as u64
            );
            assert_eq!(heads[r].arguments[1], heads[0].arguments[1]);
            assert_eq!(
                heads[r].arguments[2],
                heads[0].arguments[2] + (4 * r * VOCAB) as u64
            );
        }
        assert!(named("hy4_ordered_fp32_batched_head").is_empty());
        let eager = named("hy4_fidelity_eager");
        assert!(!eager.is_empty());
        for layer in eager.chunks_exact(6) {
            for (q, run) in layer.iter().enumerate() {
                assert_eq!(run.arguments[7..], [1, (q + 2) as u64]);
            }
        }
        let dequants = named("hy4_fp8_dequant_bf16").len();
        assert!(dequants > 0);
        mock::clear_launches();
        target.forward(&plan, HeadRows::All)?;
        let ordinary = mock::launches();
        assert_eq!(
            ordinary
                .iter()
                .filter(|r| r.name == "hy4_fp8_dequant_bf16")
                .count(),
            dequants
        );
        assert!(
            ordinary
                .iter()
                .any(|r| r.name == "hy4_ordered_fp32_batched_head" && r.grid[1] == 6)
        );
        assert!(
            ordinary
                .iter()
                .any(|r| r.name == "hy4_ordered_hc" && r.grid[0] == 6)
        );
        mock::fail_once(mock::Operation::LaunchKernel);
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::All, |_, _| ())
                .is_err()
        );
        assert!(target.ranks.iter().all(|r| !r.dev.independent_q1()));
        store.discard(ticket).map_err(err)?;
        assert_eq!(store.committed(slot).map_err(err)?.len(), 1);
        target.drain()
    })
}

#[test]
#[ignore = "requires both sealed selector images, trained target slices and DFly package; uses the CUDA driver mock"]
fn ordered_head_singleton_changes_only_normal_fp32_singleton_dispatch() -> Result<(), String> {
    use crate::executor::sample::Sampling;
    use crate::hy4_dfly::{DflyKernelPack, DflyModel, ResidentDfly};

    let source = OrderedHeadSingletonSource::open(Path::new(&env_string("HEAD_SINGLETON")?))?;
    let ihc = ordered_ihc::OrderedIhcSource::open(Path::new(&env_string("ORDERED_IHC")?))?;
    let draft_model = DflyModel::load(
        Path::new(&env_string("DFLY_PACKAGE")?),
        &env_string("DFLY_MANIFEST_SHA256")?,
        Path::new(&env_string("CHECKPOINT")?),
    )?;
    let draft_pack = DflyKernelPack::open(
        Path::new(&env_string("DFLY_CUBIN")?),
        &env_string("DFLY_CUBIN_SHA256")?,
    )?;
    let entry = ordered_head_singleton::ENTRY;
    let single = "hy4_ordered_fp32_head";
    let batch = "hy4_ordered_fp32_batched_head";
    for split in [21, 22, 23] {
        let layout =
            CacheLayout::with_split(16_384, 16, 0, 64, ResidentSplit::new(split)?).map_err(err)?;
        with_rank_pair(layout, |mut target, mut store| {
            assert!(target.ranks[1].dev.strict_q1());
            let before = mock::allocated_bytes();
            let ctx = target.ranks[1].dev.ctx;
            let mut candidate = Some(source.load(ctx)?);
            assert_eq!(mock::allocated_bytes(), before);
            mock::set_function_registers(entry, 29);
            assert!(
                source
                    .load(ctx)
                    .err()
                    .unwrap()
                    .contains("attributes differ")
            );
            mock::set_function_registers(entry, 30);
            let (slot, _) = store.open(&mut target, 0, &[]).map_err(err)?;
            let seed = store
                .begin_prefill(&mut target, slot, &[120000])
                .map_err(err)?;
            target.forward(&store.target(seed).map_err(err)?, HeadRows::Last)?;
            store
                .finish(&mut target, seed, Decision::Prefill)
                .map_err(err)?;

            for (prefill, rows, which, want) in [
                (true, 36, HeadRows::Last, Some(single)),
                (true, 36, HeadRows::All, Some(batch)),
                (true, 36, HeadRows::None, None),
                (false, 3, HeadRows::All, Some(batch)),
                (false, 1, HeadRows::All, Some(single)),
            ] {
                let ticket = if prefill {
                    store.begin_prefill(&mut target, slot, &vec![220; rows])
                } else {
                    store.begin_verify(&mut target, slot, 220, &vec![516; rows - 1])
                }
                .map_err(err)?;
                let plan = store.target(ticket).map_err(err)?;
                target.forward(&plan, which)?;
                let mut launches = Vec::new();
                let mut staging_allocations = Vec::new();
                for enable in [false, true] {
                    if enable {
                        target.head.singleton = candidate.take();
                    }
                    mock::clear_calls();
                    mock::clear_launches();
                    mock::clear_device_copies();
                    let mut rank_one_begin = 0;
                    let logits = target.forward_scoped(&plan, which, |_, rank| {
                        if rank == 1 {
                            rank_one_begin = mock::launches().len();
                        }
                    })?;
                    assert_eq!(
                        logits.len(),
                        match which {
                            HeadRows::None => 0,
                            HeadRows::Last => VOCAB,
                            HeadRows::All => rows * VOCAB,
                        }
                    );
                    let records = mock::launches();
                    assert!(!mock::calls().contains(&mock::Operation::MemoryAllocate));
                    staging_allocations.push(
                        mock::calls()
                            .iter()
                            .filter(|&&op| op == mock::Operation::MemoryAllocateHost)
                            .count(),
                    );
                    assert!(
                        !records[..rank_one_begin]
                            .iter()
                            .any(|l| l.name.contains("fp32_head"))
                    );
                    if !prefill && rows == 1 {
                        assert!(records.iter().any(|l| l.name == "hy4_direct_q1_attention"));
                    }
                    if matches!(which, HeadRows::Last) {
                        let scratch = &target.ranks[1].graph.scratch.hidden;
                        assert!(mock::device_copies().iter().any(|copy| {
                            copy.source == scratch.raw_address() + ((rows - 1) * HIDDEN * 2) as u64
                                && copy.destination == target.head.input.raw_address()
                                && copy.bytes == HIDDEN * 2
                        }));
                    }
                    launches.push(records);
                }
                candidate = target.head.singleton.take();
                assert_eq!(staging_allocations[0], staging_allocations[1]);
                let [mut off, on]: [_; 2] = launches.try_into().unwrap();
                if want == Some(single) {
                    let h = off.iter_mut().find(|r| r.name == single).unwrap();
                    assert_eq!(
                        h.arguments,
                        [
                            target.head.wide.as_ref().unwrap().raw_address(),
                            target.head.weight.raw_address(),
                            target.head.logits.raw_address(),
                            HIDDEN as u64,
                        ]
                    );
                    assert_eq!((h.grid, h.block), ([VOCAB as u32, 1, 1], [4, 1, 1]));
                    h.name = entry.into();
                    h.arguments[3] = VOCAB as u64;
                    h.grid[0] = (VOCAB / 32) as u32;
                    h.block[0] = 128;
                } else {
                    let heads = off.iter().filter(|r| r.name == batch);
                    let covered = heads
                        .map(|l| {
                            assert_eq!(l.arguments[4], if rows < 4 { 0 } else { 192 });
                            l.grid[1] as usize
                        })
                        .sum::<usize>();
                    assert_eq!(covered, want.map_or(0, |_| rows));
                }
                assert_eq!(off, on);
                store.discard(ticket).map_err(err)?;
            }

            target.head.singleton = candidate;
            let (other, _) = store.open(&mut target, 0, &[]).map_err(err)?;
            let a = store
                .begin_prefill(&mut target, slot, &[220; 36])
                .map_err(err)?;
            let b = store
                .begin_prefill(&mut target, other, &[516; 32])
                .map_err(err)?;
            let mut ranges = Vec::new();
            mock::clear_launches();
            let logits = target.forward_pair_scoped(
                &store.target(a).map_err(err)?,
                &store.target(b).map_err(err)?,
                HeadRows::Last,
                |ticket, rank| ranges.push((ticket, rank, mock::launches().len())),
            )?;
            assert_eq!(logits.map(|row| row.len()), [VOCAB; 2]);
            let records = mock::launches();
            let mut owners = Vec::new();
            for (i, (ticket, rank, first)) in ranges.iter().copied().enumerate() {
                let end = ranges.get(i + 1).map_or(records.len(), |next| next.2);
                owners.extend(
                    records[first..end]
                        .iter()
                        .filter(|l| l.name == entry)
                        .map(|_| (ticket, rank)),
                );
            }
            assert_eq!(owners, [(a, 1), (b, 1)]);
            store.discard(a).map_err(err)?;
            store.discard(b).map_err(err)?;

            let rank = &target.ranks[1];
            // A one-row intersection of a multirow projection retains its reference mode.
            for (logical, segment) in [(3, 0), (36, 192)] {
                mock::clear_launches();
                target.head.read::<true, _>(
                    &rank.dev,
                    &rank.graph.scratch.hidden,
                    (logical - 1) * HIDDEN * 2,
                    1,
                    logical,
                )?;
                let launches = mock::launches();
                let head = launches.last().unwrap();
                assert_eq!(
                    (head.name.as_str(), head.grid[1], head.arguments[4]),
                    (batch, 1, segment)
                );
            }

            let (ctx, stream, _, _, _) = target.rank1_device();
            let draft = ResidentDfly::load(&draft_model, ctx, stream, &draft_pack)?;
            let ticket = store.begin_draft(slot).map_err(err)?;
            mock::clear_launches();
            draft.propose(
                &target,
                &store.draft(ticket).map_err(err)?,
                220,
                Sampling::GREEDY,
            )?;
            let launches = mock::launches();
            for rank in &mut target.ranks {
                rank.dev.ordered_ihc = Some(ihc.load(rank.dev.ctx)?);
            }
            mock::clear_launches();
            draft.propose(
                &target,
                &store.draft(ticket).map_err(err)?,
                220,
                Sampling::GREEDY,
            )?;
            assert_eq!(mock::launches(), launches);
            assert!(!launches.iter().any(|l| l.name == entry));
            let heads: Vec<_> = launches.iter().filter(|l| l.name == single).collect();
            assert_eq!(heads.len(), crate::hy4_dfly::SLOTS);
            assert!(heads.iter().all(|h| {
                h.arguments[1] == target.head.weight.raw_address()
                    && h.arguments[0] != target.head.wide.as_ref().unwrap().raw_address()
                    && h.arguments[2] != target.head.logits.raw_address()
            }));
            store.discard(ticket).map_err(err)?;
            target.drain()
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires authenticated L0..2/L41 slices, the R4 release and frozen W22 prompt IDs; uses the CUDA mock"]
fn index_scores_replace_only_the_paged_score_launch() -> Result<(), String> {
    use super::super::index_scores::{ENTRY, POOL, SELECT, W8};

    struct UnmaterializedPrefix;
    impl CacheIo for UnmaterializedPrefix {
        fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
            Ok(())
        }
    }

    let source = IndexScoresSource::open(Path::new(&env_string("INDEX_SCORES")?))?;
    let packs = env_string("PACKS")?;
    validate_index_score_controls(Path::new(&packs))?;
    let fixtures = [
        ("PREFILL_PROMPT_IDS", 14000, "bbfd229873149c6390b5ec903dcc2c2c9017cae1ba58bd4490dc994269996dbe"),
        ("PREFILL_81K_IDS", 81000, "14af140311adf2045da641f380242022b6899aaeb4bcb19e897ba00e6ca5e879"),
    ];
    let layout = CacheLayout::new(1_048_576, 1, 0, 64).map_err(err)?;
    let reuse = checkpoint_gate::mode()?.reuse_kv_prefill();
    with_rank_pair(layout, |mut target, mut store| {
        mock::set_function_registers(ENTRY, 62);
        assert!(target.ranks[0].dev.install_index_scores(&source).is_err());
        assert!(target.ranks[0].dev.index_scores.is_none());
        mock::set_function_registers(ENTRY, 63);
        for (key, len, digest) in fixtures {
            let raw = fs::read(env_string(key)?).map_err(err)?;
            assert_eq!(raw.len(), len * 4);
            let actual: String = <sha2::Sha256 as sha2::Digest>::digest(&raw)
                .iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(actual, digest);
            let ids: Vec<_> = raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            let first_scored = len / 64 * 64 - 128;
            let mut control = Vec::new();
            for on in [false, true, false] {
                let bytes = mock::allocated_bytes();
                for rank in &mut target.ranks {
                    rank.dev.index_scores = None;
                    if on {
                        rank.dev.install_index_scores(&source)?;
                    }
                }
                assert_eq!(mock::allocated_bytes(), bytes);
                let (slot, _) = store.open(&mut UnmaterializedPrefix, 0, &ids).map_err(err)?;
                for end in (64..=first_scored).step_by(64) {
                    let ticket = store.begin_prefill(&mut UnmaterializedPrefix, slot, &ids[end - 64..end]).map_err(err)?;
                    store.finish(&mut UnmaterializedPrefix, ticket, Decision::Prefill).map_err(err)?;
                }
                let mut observed = Vec::new();
                for (i, tokens) in ids[first_scored..].chunks(64).enumerate() {
                    let past = first_scored + i * 64;
                    let ticket = store.begin_prefill(&mut target, slot, tokens).map_err(err)?;
                    mock::clear_launches();
                    let mut starts = Vec::new();
                    target.forward_scoped(&store.target(ticket).map_err(err)?, HeadRows::None, |t, rank| {
                        assert_eq!(t, ticket);
                        starts.push((rank, mock::launches().len()));
                    })?;
                    let mut launches = mock::launches();
                    assert_eq!(starts.len(), 2);
                    starts.push((2, launches.len()));
                    let selected = on && (len == 14000 && past >= 13888 || len == 81000 && tokens.len() == 64);
                    let expected = [2, 1].map(|n| ScoreDispatches {
                        w8: if selected { 0 } else { n },
                        candidate: if selected { n } else { 0 },
                    });
                    assert_eq!(target.last_score_dispatches(), expected);
                    for pair in starts.windows(2) {
                        let rank = pair[0].0;
                        let ops = &mut launches[pair[0].1..pair[1].1];
                        let mut scores = 0;
                        let groups = (past + tokens.len()) / 4;
                        for j in 1..ops.len() - 1 {
                            let score = &ops[j];
                            if !matches!(score.name.as_str(), W8 | ENTRY) {
                                continue;
                            }
                            scores += 1;
                            assert_eq!(ops[j - 1].name, POOL);
                            assert_eq!(ops[j + 1].name, SELECT);
                            assert_eq!(score.name, if selected { ENTRY } else { W8 });
                            assert_eq!(score.block, [128, 1, 1]);
                            assert_eq!(score.shared_memory_bytes, 0);
                            assert_eq!(score.arguments[6..], [past as u64, tokens.len() as u64, groups as u64, [112, 80][rank]]);
                            assert!(score.arguments[..6].iter().all(|&v| v != 0));
                            assert_eq!(ops[j + 1].arguments[0], score.arguments[5]);
                            assert_eq!(score.grid, [
                                tokens.len().div_ceil(4) as u32,
                                groups.div_ceil(if selected { 32 } else { 16 }) as u32, 1,
                            ]);
                            ops[j].name = W8.into();
                            ops[j].grid[1] = groups.div_ceil(16) as u32;
                        }
                        assert_eq!(scores, [2, 1][rank]);
                        assert_eq!(ops.iter().any(|op| op.name == "hy4_reuse_consume"), reuse);
                    }
                    observed.push(launches);
                    store.finish(&mut target, ticket, Decision::Prefill).map_err(err)?;
                }
                for drafts in [&[][..], &[23, 24, 25, 26][..]] {
                    let ticket = store.begin_verify(&mut target, slot, 22, drafts).map_err(err)?;
                    mock::clear_launches();
                    target.forward_scoped(&store.target(ticket).map_err(err)?, HeadRows::None, |_, _| ())?;
                    assert_eq!(target.last_score_dispatches(), [ScoreDispatches::default(); 2]);
                    assert!(!mock::launches().iter().any(|op| op.name == ENTRY));
                    observed.push(mock::launches());
                    store.discard(ticket).map_err(err)?;
                }
                assert_eq!(store.cancel(slot).map_err(err)?, crate::hy4_cache::Cancellation::Released);
                if control.is_empty() {
                    control = observed;
                } else {
                    assert_eq!(observed, control);
                }
            }
        }
        target.drain()
    })
}
