use super::*;

#[test]
#[ignore = "requires detached rank packages, the desktop checkpoint and the qualified kernel packs"]
fn authentic_split21_graph_executes_single_and_paired_on_mock() -> Result<(), String> {
    let path = |key| env::var(key).map(PathBuf::from).map_err(err);
    let packages = path("HY4_SPLIT21_PACKAGES")?;
    let checkpoint = path("HY4_RESIDENT_CHECKPOINT")?;
    let packs = path("HY4_RESIDENT_PACKS")?;
    let split = ResidentSplit::new(21)?;
    let layout = CacheLayout::with_split(16_384, 16, 1, 6, split).map_err(err)?;
    mock::reset();
    cublaslt::mock::reset();
    let contexts = [0, 1].map(|rank| Context::with_driver(mock::driver(), rank).unwrap());
    let load = |rank: usize| {
        let package = packages.join(format!("rank{rank}.ref.qep"));
        let digest = fs::read_to_string(package.with_extension("qep.manifest.sha256")).map_err(err)?;
        let mapped = MappedFile::open(&package).map_err(err)?;
        let source = ReferencePackage::open(mapped.bytes(), digest.trim(), &checkpoint).map_err(err)?;
        weights_for_rank(source.manifest(), rank, split)?;
        let ctx = &contexts[rank];
        let dev = Rank::from_source(
            ctx, rank, &layout, split.span(rank), &source, &packs, MathMode::Fidelity,
            Blas::with_library(ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        Ok::<_, String>((dev, source.host_tensors().clone()))
    };
    let (first, host) = load(0)?;
    let (second, _) = load(1)?;
    let rows = layout.max_stage_rows();
    let mut target = ResidentTarget {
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
    let mut store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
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
