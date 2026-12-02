use super::*;

fn with_full_mock_split(
    split: ResidentSplit,
    layout: CacheLayout,
    packages: &Path,
    mode: MathMode,
    parallel_routed_upload: bool,
    run: impl FnOnce(ResidentTarget<'_>, CacheStore) -> Result<(), String>,
) -> Result<(), String> {
    let path = |key| env::var(key).map(PathBuf::from).map_err(err);
    let checkpoint = path("HY4_RESIDENT_CHECKPOINT")?;
    let packs = path("HY4_RESIDENT_PACKS")?;
    mock::reset();
    cublaslt::mock::reset();
    let contexts = [0, 1].map(|rank| Context::with_driver(mock::driver(), rank).unwrap());
    let load = |rank: usize| {
        let package = packages.join(format!("rank{rank}.ref.qep"));
        let digest = fs::read_to_string(package.with_extension("qep.manifest.sha256")).map_err(err)?;
        let mapped = MappedFile::open(&package).map_err(err)?;
        let upload = if parallel_routed_upload { RoutedUpload::Parallel } else { RoutedUpload::Serial };
        let source = ReferencePackage::open_for_routed_upload(
            mapped.bytes(), digest.trim(), &checkpoint, upload,
        ).map_err(err)?;
        weights_for_rank(source.manifest(), rank, split)?;
        let ctx = &contexts[rank];
        let dev = Rank::from_source(
            ctx, rank, &layout, split.span(rank), &source, &packs, mode,
            Blas::with_library(ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        Ok::<_, String>((dev, source.host_tensors().clone()))
    };
    let (first, host) = load(0)?;
    let (second, _) = load(1)?;
    let rows = layout.max_stage_rows();
    let target = ResidentTarget {
        input: Input::new(&contexts[0], host, rows)?,
        head: Head::new(&second, rows)?,
        ranks: [first, second],
        transfer: Transfer::Peer,
        pending: None,
        trace_enabled: false,
        routing: HashMap::new(),
        retired: None,
        startup_sources: None,
    };
    let store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
    run(target, store)
}

#[test]
#[ignore = "requires detached rank packages, the desktop checkpoint and the qualified kernel packs"]
fn authentic_split21_graph_executes_single_and_paired_on_mock() -> Result<(), String> {
    let packages = PathBuf::from(env::var("HY4_SPLIT21_PACKAGES").map_err(err)?);
    let split = ResidentSplit::new(21)?;
    let layout = CacheLayout::with_split(16_384, 16, 1, 6, split).map_err(err)?;
    with_full_mock_split(split, layout, &packages, MathMode::Fidelity, false, check_split21)
}

fn check_split21(mut target: ResidentTarget<'_>, mut store: CacheStore) -> Result<(), String> {
    let prompt = [120000, 42, 43];
    let (single, _) = store.open(&mut target, 0, &prompt).map_err(err)?;
    let first = store.begin_prefill(&mut target, single, &prompt).map_err(err)?;
    let mut serial_layers = Vec::new();
    mock::clear_peer_copies();
    let plan = store.target(first).map_err(err)?;
    let one = target.forward_observed::<true, _>(
        &plan, HeadRows::All, |_, _| (), |dev, layer, streams| {
            serial_layers.push((dev.rank, layer, streams.raw_address()));
            Ok(())
        },
    )?;
    assert_eq!(one.len(), prompt.len() * VOCAB);
    let handoffs = mock::peer_copies();
    assert_eq!(handoffs.len(), 1);
    let (left, right) = (serial_layers[20], serial_layers[21]);
    assert_eq!((left.0, left.1, right.0, right.1), (0, 20, 1, 21));
    assert_eq!((handoffs[0].source, handoffs[0].destination), (left.2, right.2));
    assert_eq!(handoffs[0].bytes, prompt.len() * STREAMS * HIDDEN * 2);
    store.finish(&mut target, first, Decision::Prefill).map_err(err)?;
    store.retain(&mut target, single).map_err(err)?;

    let (a, hit) = store.open(&mut target, 0, &prompt).map_err(err)?;
    assert_eq!(hit, prompt.len());
    let other = [120000];
    let (b, miss) = store.open(&mut target, 0, &other).map_err(err)?;
    assert_eq!(miss, 0);
    let verify = store.begin_verify(&mut target, a, 55, &[56, 57]).map_err(err)?;
    let prefill = store.begin_prefill(&mut target, b, &other).map_err(err)?;
    let plans = [store.target(verify).map_err(err)?, store.target(prefill).map_err(err)?];
    let mut paired_layers = [Vec::new(), Vec::new()];
    mock::clear_peer_copies();
    mock::clear_device_copies();
    let both = target.forward_pair_observed::<true, _>(
        &plans[0], &plans[1], HeadRows::All, |_, _| (), |plan, dev, layer, streams| {
            paired_layers[usize::from(plan.ticket() == prefill)]
                .push((dev.rank, layer, streams.raw_address()));
            Ok(())
        },
    )?;
    assert_eq!(both.each_ref().map(Vec::len), [3 * VOCAB, VOCAB]);
    assert_eq!(serial_layers.len(), LAYERS);
    assert_eq!(paired_layers, [serial_layers.clone(), serial_layers]);
    let handoffs = mock::peer_copies();
    assert_eq!(handoffs.iter().map(|copy| copy.bytes).collect::<Vec<_>>(),
               [3 * STREAMS * HIDDEN * 2, STREAMS * HIDDEN * 2]);
    for plan in &plans {
        let hidden = plan.write_hidden();
        assert_eq!(hidden.rank, 1);
        assert!(mock::device_copies().iter().any(|copy|
            copy.source == target.ranks[1].graph.scratch.hidden.raw_address()
                && copy.destination == target.ranks[1].dev.cache.raw_address() + hidden.offset
                && copy.bytes as u64 == hidden.bytes));
    }
    store.discard(verify).map_err(err)?;
    assert_eq!(store.committed(a).map_err(err)?.len(), prompt.len());
    store.finish(&mut target, prefill, Decision::Prefill).map_err(err)?;
    assert_eq!(store.committed(b).map_err(err)?.len(), other.len());
    println!("split21: 42 layers per lane, rank-1 L21, 3 exact handoff shapes, normalized cache destination, discarded verify");
    Ok(())
}

#[test]
#[ignore = "requires all three detached rank pairs, desktop checkpoint, W20 pack and sealed prompt IDs; uses CUDA mock"]
fn ordered_expert_w22_counts_true_cold32_and_final_14k_tickets_for_each_split() -> Result<(), String> {
    use super::super::ordered_expert_prefill::ENTRY;
    use sha2::{Digest, Sha256};

    let path = |key| env::var(key).map(PathBuf::from).map_err(err);
    let ids = |tag, sha, count: usize| -> Result<Vec<u32>, String> {
        let bytes = fs::read(path(tag)?).map_err(err)?;
        assert_eq!(bytes.len(), count * 4);
        let digest: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, sha);
        Ok(bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let short = ids("HY4_W22_COLD32_IDS", "0d1c719f474d242d2b9c8d425a3d6af630fbaa18751d75e6492c0b6129cba23b", 32)?;
    let long = ids("HY4_W22_14K_IDS", "bbfd229873149c6390b5ec903dcc2c2c9017cae1ba58bd4490dc994269996dbe", 14_000)?;
    let packages = path("HY4_W22_SPLIT_PACKAGES")?;
    let pack = path("HY4_W20_EXPERT_PACK")?;
    let old = OrderedExpertPrefillSource::open(&pack, OrderedExpertWidths::W20)?;
    let new = OrderedExpertPrefillSource::open(&pack, OrderedExpertWidths::W22)?;
    for width in [21, 22, 23] {
        let split = ResidentSplit::new(width)?;
        let layout = CacheLayout::with_split(16_384, 16, 0, 64, split).map_err(err)?;
        with_full_mock_split(split, layout, &packages.join(format!("split{width}")),
                             MathMode::ReuseKvPrefillStrictQ1, true, |mut target, mut store| {
            let (cold, hit) = store.open(&mut target, 0, &short).map_err(err)?;
            assert_eq!(hit, 0);
            let (needle, hit) = store.open(&mut target, 0, &long).map_err(err)?;
            assert_eq!(hit, 0);
            let (mut chunks, tail) = long.split_at(218 * 64);
            let first = store.begin_prefill(&mut target, needle, &chunks[..64]).map_err(err)?;
            chunks = &chunks[64..];
            let expected = [3 * (width - 1), 3 * (42 - width)];
            for option in [&old, &new] {
                for rank in &mut target.ranks {
                    rank.graph.ordered_expert_prefill = Some(option.load(rank.dev.ctx)?);
                }
                target.forward(&store.target(first).map_err(err)?, HeadRows::None)?;
                assert_eq!(target.last_ordered_expert_dispatches(), expected);
                mock::clear_launches();
            }
            store.finish(&mut target, first, Decision::Prefill).map_err(err)?;
            // Advance the CPU cache to the true terminal position without executing 217 copies of M64.
            for rows in chunks.chunks_exact(64) {
                let ticket = store.begin_prefill(&mut target, needle, rows).map_err(err)?;
                store.finish(&mut target, ticket, Decision::Prefill).map_err(err)?;
                mock::clear_device_copies();
            }
            assert_eq!(store.committed(needle).map_err(err)?.len(), 13_952);
            let a = store.begin_prefill(&mut target, cold, &short).map_err(err)?;
            let b = store.begin_prefill(&mut target, needle, tail).map_err(err)?;
            let plans = [store.target(a).map_err(err)?, store.target(b).map_err(err)?];
            assert_eq!(plans.each_ref().map(|p| p.rows().len()), [32, 48]);
            for (source, counts) in [(None, [0, 0]), (Some(&old), [0, 0]), (Some(&new), expected)] {
                for rank in &mut target.ranks {
                    rank.graph.ordered_expert_prefill = source.map(|s| s.load(rank.dev.ctx)).transpose()?;
                }
                let mut submissions = Vec::new();
                mock::clear_launches();
                let pair = target.forward_prefill_pair_scoped(&plans[0], &plans[1], [HeadRows::Last; 2], |ticket, rank| {
                    submissions.push((ticket, rank));
                })?;
                assert_eq!(submissions, [(a, 0), (a, 1), (b, 0), (a, 1), (b, 1)]);
                assert_eq!(pair.logits.each_ref().map(Vec::len), [VOCAB; 2]);
                assert_eq!(pair.ordered_expert_dispatches, [counts; 2]);
                let routed: Vec<_> = mock::launches().into_iter().filter(|l| l.name == ENTRY).collect();
                let total = counts.iter().sum::<usize>();
                assert_eq!(routed.len(), 2 * total);
                for rows in [32, 48] {
                    let grid = [24, rows * 16, 1];
                    assert_eq!(routed.iter().filter(|l| l.grid == grid && l.arguments[7] == 16).count(), 2 * total / 3);
                    assert_eq!(routed.iter().filter(|l| l.grid == grid && l.arguments[7] == 1).count(), total / 3);
                }
            }
            store.finish(&mut target, a, Decision::Prefill).map_err(err)?;
            for drafts in [&[][..], &[12, 13, 14, 15, 16][..]] {
                let verify = store.begin_verify(&mut target, cold, 17, drafts).map_err(err)?;
                mock::clear_launches();
                target.forward(&store.target(verify).map_err(err)?, HeadRows::All)?;
                assert_eq!(target.last_ordered_expert_dispatches(), [0, 0]);
                assert!(mock::launches().iter().all(|l| l.name != ENTRY));
                store.discard(verify).map_err(err)?;
            }
            store.finish(&mut target, b, Decision::Prefill).map_err(err)?;
            assert_eq!(store.committed(needle).map_err(err)?.len(), long.len());
            target.drain()
        })?;
        println!("split {width}: [32, 48] paired widths and per-rank counts verified");
    }
    Ok(())
}
