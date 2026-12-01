//! Runtime slot count (`ExecutorOptions::slots`, docs/slots.md).

use super::*;

/// FNV-1a: stable across toolchains, unlike `DefaultHasher`.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Everything the mock driver recorded since its last reset: every
/// allocation (handle and bytes, in order), every launch with its grid and
/// arguments, every device and peer copy, every upload's destination and
/// size, the upload contents recorded since they were enabled, and every
/// download size. Mock device addresses are assigned in
/// allocation order, so equal traces also mean equal allocation order.
fn driver_trace() -> String {
    format!(
        "{:?}{:?}{:?}{:?}{:?}{:?}{:?}",
        mock::allocations(),
        mock::launches(),
        mock::device_copies(),
        mock::peer_copies(),
        mock::uploads(),
        mock::upload_contents(),
        mock::downloads()
    )
}

/// What a client of the generator observes: the tokens of every step and
/// each request's committed positions at the end.
type Observed = (Vec<Vec<i32>>, Vec<(i64, i64)>);

/// Slots 0..=2 are admitted and slot 3 is a fork of slot 0, so the run
/// fills a four-slot executor: serial and flattened prefill, the fork,
/// flattened decode, a batched MTP verify with a different accept count
/// per request, and a decode on the rolled-back state.
fn generator_scenario(generator: &mut generate::BatchedGenerator<'_, '_>) -> Observed {
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    let c = generator.admit().unwrap();
    let mut tokens = vec![vec![
        generator
            .prefill_chunk_mtp(a, &[1, 2, 3, 4, 5, 6, 7, 1])
            .unwrap()
            .next_token,
    ]];
    tokens.push(
        generator
            .prefill_chunks_mtp(&[(b, &[1, 2, 3]), (c, &[4, 5])])
            .unwrap()
            .iter()
            .map(|chunk| chunk.next_token)
            .collect(),
    );
    let d = generator.fork(a).unwrap();
    let requests = [a, b, c, d];
    assert_eq!(
        requests.map(|request| request.rank0.slot_index()),
        [0, 1, 2, 3]
    );
    assert_eq!(
        requests.map(|request| request.rank1.slot_index()),
        [0, 1, 2, 3]
    );
    tokens.push(
        generator
            .decode_step(&[(a, 3), (b, 4), (c, 5), (d, 6)])
            .unwrap(),
    );
    queue_verify_argmax(
        generator,
        &[5, 0, 0, 0, 0, 2, 3, 4, 5, 6, 3, 4, 7, 0, 0, 1, 2, 0, 0, 0],
    );
    let drafts = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [1, 2, 3, 4]];
    let outcomes = generator
        .verify_step(&[
            (a, 7, &drafts[0]),
            (b, 6, &drafts[1]),
            (c, 5, &drafts[2]),
            (d, 4, &drafts[3]),
        ])
        .unwrap();
    tokens.extend(
        outcomes
            .iter()
            .map(|outcome| outcome.accepted.emitted.clone()),
    );
    tokens.push(generator.decode_step(&[(d, 1), (a, 2)]).unwrap());
    let positions = requests
        .iter()
        .map(|&request| generator.committed_positions(request).unwrap())
        .collect();
    for request in requests {
        generator.release(request).unwrap();
    }
    (tokens, positions)
}

/// The drafter's side of the same shape: three admitted slots, slot 3 a
/// fork of slot 0, flattened absorbs and a flattened draft chain.
fn drafter_scenario(drafter: &mut mtp::BatchedMtpDrafter<'_>) -> Observed {
    use mtp::{DraftBatchInput, TargetMulti};
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let c = drafter.admit().unwrap();
    let mut tokens = vec![drafter.absorb(a, &[1, 2, 3], &multi(3)).unwrap().argmax];
    tokens.push(
        drafter
            .draft_after_target(a, &[4, 5], &multi(2), 2)
            .unwrap(),
    );
    let d = drafter.fork(a).unwrap();
    let requests = [a, b, c, d];
    assert_eq!(requests.map(|request| request.slot_index()), [0, 1, 2, 3]);
    let rows = [multi(1), multi(3), multi(2), multi(2)];
    let ids: [&[i64]; 4] = [&[6], &[1, 2, 3], &[4, 5], &[7, 1]];
    let inputs: Vec<_> = (0..4)
        .map(|index| DraftBatchInput {
            request: requests[index],
            next_token_ids: ids[index],
            target_multi: TargetMulti::Host(&rows[index]),
        })
        .collect();
    tokens.extend(
        drafter
            .absorb_batched(&inputs)
            .unwrap()
            .into_iter()
            .map(|step| step.argmax),
    );
    tokens.extend(drafter.draft_batched(&inputs, 3).unwrap());
    let positions = requests
        .iter()
        .map(|&request| {
            (
                drafter.base_position(request),
                drafter.committed_position(request).unwrap(),
            )
        })
        .collect();
    for request in requests {
        drafter.release(request).unwrap();
    }
    (tokens, positions)
}

/// With the default slot count the mock driver sees what it saw on the
/// commit before the slot count was a runtime choice (a3fef96, where these
/// digests were recorded with this same function and the same scenarios):
/// allocation sizes and order, kernel arguments, copy offsets, uploads.
/// Recorded again when `lm_topk` joined the kernel set (Unit NNNN): one more
/// module moves the mock's handles. On that commit the a3fef96 digests still
/// hold with the previous kernel manifest, so greedy steps make the same calls.
/// Recorded again for `qsa_select` with 32 warps (Unit QQQQ): with that launch's
/// block size and shared memory mapped back to the old build's, the NNNN digests hold.
/// And again for its group-maximum prefilter: with the select scratch allocation and
/// the select launch's arguments left out of the trace and its shared memory mapped
/// back, the 32-warp digests hold.
/// And once more when the group size became 16 and the candidate area 8192 (measured on the
/// GPUs): the scratch allocation's size and, on select launches, the shared memory and the
/// `scratch_stride` argument are the only trace inputs that changed (the re-review reproduced
/// both sets of digests from the two sets of constants).
/// Recorded again when mock device addresses moved to disjoint, size-dependent ranges.
#[test]
fn default_slots_keep_the_driver_trace_recorded_before_slots_were_a_choice() {
    let mut digests = Vec::new();
    for (peer, cuda_graph) in [(false, false), (true, false), (false, true)] {
        let (ctx0, ctx1) = contexts();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, cuda_graph, true);
        mock::enable_upload_contents();
        let observed = generator_scenario(&mut generator);
        digests.push(fnv(&format!("{observed:?}{}", driver_trace())));
    }
    let ctx = context();
    let mut drafter = batched_test_drafter(&ctx);
    mock::enable_upload_contents();
    let observed = drafter_scenario(&mut drafter);
    digests.push(fnv(&format!("{observed:?}{}", driver_trace())));
    assert_eq!(
        digests,
        [
            18146544115923218003,
            4940693305312763360,
            14149832144072457192,
            2485819015652036793
        ]
    );
}

/// A per-slot pool as the executor holds it: name, mock handle, and the
/// rows that belong to no slot (the unused row 0 of the `slot + 1` pools).
type Pool = (&'static str, u64, usize);

/// Every device buffer that holds one region per slot.
fn slot_pools(executor: &Layer0Executor<'_>) -> Vec<Pool> {
    let mut pools = Vec::new();
    for pool in &executor.states {
        match pool {
            LayerPools::Gdn(pool) => pools.extend([
                ("conv", pool.conv.address(), 2 * CONV_DIM * 7),
                (
                    "recurrent",
                    pool.recurrent.address(),
                    4 * RECURRENT_STATE_ELEMENTS,
                ),
                ("conv_snapshots", pool.conv_snapshots.address(), 0),
            ]),
            LayerPools::Qsa(caches) => pools.extend([
                ("key", caches.key.address(), 0),
                ("value", caches.value.address(), 0),
                ("compressed", caches.compressed.address(), 0),
                ("ring", caches.ring.address(), 0),
            ]),
        }
    }
    if let Some(ple) = &executor.ple {
        pools.extend([
            ("ple_state", ple.state.address(), 2 * PLE_STATE_ELEMENTS),
            ("ple_snapshots", ple.snapshots.address(), 0),
        ]);
    }
    pools
}

/// Bytes one slot owns in the named pool, restated from the layout in
/// docs/slots.md rather than taken from the executor.
fn bytes_per_slot(name: &str, context: usize) -> usize {
    match name {
        "conv" => 2 * CONV_DIM * 7,
        "recurrent" => 4 * MAX_TOKENS * RECURRENT_STATE_ELEMENTS,
        "conv_snapshots" => 2 * MAX_TOKENS * CONV_HISTORY_ELEMENTS,
        "key" | "value" => 2 * context * QSA_ROW,
        "compressed" => 2 * context / COMPRESS_RATIO * INDEX_DIM,
        "ring" => 2 * RING * INDEX_DIM,
        "ple_state" => 2 * PLE_STATE_ELEMENTS,
        "ple_snapshots" => 2 * MAX_TOKENS * PLE_STATE_ELEMENTS,
        _ => unreachable!("{name}"),
    }
}

/// Rank 0, rank 1 and the drafter loaded with one slot count and context.
struct Sized {
    /// Per executor, each per-slot pool: (name, bytes the mock recorded for
    /// its allocation, bytes that belong to no slot).
    pools: [Vec<(&'static str, usize, usize)>; 3],
    /// Per executor, `slot_pool_bytes()`.
    estimates: [usize; 3],
    slot_counts: [usize; 3],
    /// Every other device allocation's size, in allocation order.
    other: Vec<usize>,
}

fn sized(slots: Option<usize>, max_context: Option<usize>) -> Sized {
    let (ctx0, ctx1) = contexts();
    let generator =
        batched_test_generator_sized(&ctx0, &ctx1, false, false, true, slots, max_context);
    let drafter = batched_test_drafter_sized(&ctx1, slots, max_context);
    let executors = [
        generator.rank0_executor(),
        generator.rank1_executor(),
        drafter.executor(),
    ];
    let recorded: HashMap<u64, usize> = mock::allocations().into_iter().collect();
    let handles: HashSet<u64> = executors
        .iter()
        .flat_map(|executor| slot_pools(executor))
        .map(|(_, handle, _)| handle)
        .collect();
    Sized {
        pools: executors.map(|executor| {
            slot_pools(executor)
                .into_iter()
                .map(|(name, handle, fixed)| (name, recorded[&handle], fixed))
                .collect()
        }),
        estimates: executors.map(|executor| executor.slot_pool_bytes()),
        slot_counts: executors.map(|executor| executor.slot_count()),
        other: mock::allocations()
            .into_iter()
            .filter(|(handle, _)| !handles.contains(handle))
            .map(|(_, bytes)| bytes)
            .collect(),
    }
}

/// Four slots allocate exactly four slots' worth in every per-slot pool
/// and leave every other allocation as it is with sixteen; the context
/// moves only the QSA rows.
#[test]
fn slot_pools_scale_with_slots_and_no_other_allocation_moves() {
    let context = DEFAULT_MAX_CONTEXT;
    let sixteen = sized(None, None);
    let four = sized(Some(4), None);
    assert_eq!(sixteen.slot_counts, [MAX_REQUESTS; 3]);
    assert_eq!(four.slot_counts, [4; 3]);
    assert_eq!(four.other, sixteen.other);
    for (rank, (four, sixteen)) in four.pools.iter().zip(&sixteen.pools).enumerate() {
        assert_eq!(four.len(), sixteen.len());
        assert!(!four.is_empty());
        for (&(name, bytes4, fixed), &(_, bytes16, _)) in four.iter().zip(sixteen) {
            let per_slot = bytes_per_slot(name, context);
            assert_eq!(bytes16, fixed + 16 * per_slot, "rank {rank} {name}");
            assert_eq!(bytes4, fixed + 4 * per_slot, "rank {rank} {name}");
            assert_eq!((bytes4 - fixed) * 16, (bytes16 - fixed) * 4, "{name}");
        }
    }
    // Every pool kind is present, so none escaped the comparison.
    let names: HashSet<_> = four.pools.iter().flatten().map(|pool| pool.0).collect();
    assert_eq!(names.len(), 9);

    let wide = sized(Some(4), Some(2 * context));
    assert_eq!(wide.other.len(), four.other.len());
    for (wide, narrow) in wide.pools.iter().zip(&four.pools) {
        for (&(name, bytes, fixed), &(_, narrow_bytes, _)) in wide.iter().zip(narrow) {
            assert_eq!(
                bytes,
                fixed + 4 * bytes_per_slot(name, 2 * context),
                "{name}"
            );
            let scales = matches!(name, "key" | "value" | "compressed");
            assert_eq!(bytes == 2 * narrow_bytes, scales, "{name}");
            assert_eq!(bytes == narrow_bytes, !scales, "{name}");
        }
    }
}

/// `slot_pool_bytes()` is the sum of what the driver was asked for across
/// the per-slot pools, on every executor and at three shapes.
#[test]
fn slot_pool_estimate_is_what_the_per_slot_pools_allocate() {
    let mut estimates = Vec::new();
    for (slots, max_context) in [(None, None), (Some(4), Some(8192)), (Some(1), Some(64))] {
        let sized = sized(slots, max_context);
        for (rank, pools) in sized.pools.iter().enumerate() {
            let allocated: usize = pools.iter().map(|pool| pool.1).sum();
            assert_eq!(
                sized.estimates[rank], allocated,
                "{slots:?} {max_context:?}"
            );
        }
        estimates.push(sized.estimates);
    }
    assert!(estimates[0] != estimates[1] && estimates[1] != estimates[2]);
}

/// The load-time footprint and its memory check follow the slot count: a
/// device too small for sixteen slots loads four, and the footprint is
/// still exactly what gets allocated.
#[test]
fn footprint_and_memory_check_follow_the_slot_count() {
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = |slots| ExecutorOptions {
        slots,
        ..hybrid_options(&package, &table, &qsa)
    };
    let footprint = |slots| {
        let ctx = context();
        let executor = load_with(&ctx, &package, &directory, &options(slots)).unwrap();
        assert_eq!(executor.footprint().allocated(), mock::allocated_bytes());
        (executor.footprint().total(), executor.slot_pool_bytes())
    };
    let (sixteen, sixteen_pools) = footprint(None);
    let (four, four_pools) = footprint(Some(4));
    assert_eq!(footprint(Some(MAX_REQUESTS)), (sixteen, sixteen_pools));
    assert_eq!(sixteen - four, sixteen_pools - four_pools);
    assert!(four_pools > 0 && four < sixteen);

    let ctx = context();
    mock::set_memory_info(four, 64 << 30);
    assert_eq!(
        load_with(&ctx, &package, &directory, &options(Some(4)))
            .unwrap()
            .slot_count(),
        4
    );
    let Err(error) = load_with(&ctx, &package, &directory, &options(None)) else {
        panic!("sixteen slots must not fit");
    };
    assert!(matches!(error, ExecutorError::DeviceMemory { .. }));
    assert!(error.to_string().contains("--slots"), "{error}");

    for slots in [0, MAX_REQUESTS + 1] {
        let Err(error) = load_with(&ctx, &package, &directory, &options(Some(slots))) else {
            panic!("{slots} slots must be refused");
        };
        assert!(
            error.to_string().contains("slots must be in 1..=16"),
            "{error}"
        );
    }
}

/// One generator run: what the client observed and everything the driver
/// recorded, apart from allocations.
#[derive(Debug, Eq, PartialEq)]
struct Run {
    observed: Observed,
    launches: Vec<mock::LaunchRecord>,
    copies: Vec<mock::DeviceCopy>,
    uploads: Vec<mock::Upload>,
    contents: Vec<Vec<u8>>,
    downloads: Vec<usize>,
}

impl Run {
    fn recorded(observed: Observed) -> Self {
        Self {
            observed,
            launches: mock::launches(),
            copies: mock::device_copies(),
            uploads: mock::uploads(),
            contents: mock::upload_contents(),
            downloads: mock::downloads(),
        }
    }

    fn normalize_device_addresses(&mut self) {
        const ALLOCATION_SPACING: u64 = 1 << 40;
        let allocations = mock::allocations();
        let normalize = |address| {
            let after = allocations.partition_point(|&(base, _)| base <= address);
            if after == 0 {
                return address;
            }
            let (base, bytes) = allocations[after - 1];
            let offset = address - base;
            if offset >= bytes as u64 {
                return address;
            }
            assert!(offset < ALLOCATION_SPACING);
            after as u64 * ALLOCATION_SPACING + offset
        };
        for launch in &mut self.launches {
            for argument in &mut launch.arguments {
                *argument = normalize(*argument);
            }
        }
        for copy in &mut self.copies {
            copy.source = normalize(copy.source);
            copy.destination = normalize(copy.destination);
        }
        for upload in &mut self.uploads {
            upload.destination = normalize(upload.destination);
        }
    }
}

/// Index of the conv kernels' `num_cache_lines` argument (the mock records
/// it for these two builds).
const CACHE_LINES: usize = 11;

fn is_conv(launch: &mock::LaunchRecord) -> bool {
    matches!(
        launch.name.as_str(),
        "causal_conv1d_update_kernel" | "gdn_conv_prefill_kernel"
    )
}

/// Runs the scenario; `inspect` then sees rank 0 and rank 1 in turn.
fn generator_run(slots: Option<usize>, mut inspect: impl FnMut(&Layer0Executor<'_>)) -> Run {
    let (ctx0, ctx1) = contexts();
    let mut generator = batched_test_generator_sized(&ctx0, &ctx1, false, false, true, slots, None);
    mock::enable_upload_contents();
    mock::clear_uploads();
    mock::clear_launches();
    mock::clear_device_copies();
    let observed = generator_scenario(&mut generator);
    inspect(generator.rank0_executor());
    inspect(generator.rank1_executor());
    Run::recorded(observed)
}

/// The same four requests give the same tokens and positions with four
/// slots as with sixteen, through the same launches, copies and uploads:
/// only the conv kernels' line count differs, and it is slots + 1.
#[test]
fn four_requests_run_the_same_with_four_slots_as_with_sixteen() {
    let mut sixteen = generator_run(None, |_| {});
    sixteen.normalize_device_addresses();
    let mut four = generator_run(Some(4), |_| {});
    four.normalize_device_addresses();
    assert_eq!(four.observed, sixteen.observed);
    assert!(four.observed.0.len() >= 8 && four.observed.1.len() == 4);
    let lines = |run: &Run| -> HashSet<u64> {
        run.launches
            .iter()
            .filter(|launch| is_conv(launch))
            .map(|launch| launch.arguments[CACHE_LINES])
            .collect()
    };
    assert_eq!(lines(&sixteen), HashSet::from([17]));
    assert_eq!(lines(&four), HashSet::from([5]));
    for launch in four.launches.iter_mut().filter(|launch| is_conv(launch)) {
        launch.arguments[CACHE_LINES] = 17;
    }
    assert_eq!(four.launches, sixteen.launches);
    assert_eq!(four.copies, sixteen.copies);
    assert_eq!(four.uploads, sixteen.uploads);
    assert_eq!(four.contents, sixteen.contents);
    assert_eq!(four.downloads, sixteen.downloads);
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

/// With four slots, the highest slot's rows end inside every pool. The
/// witness is the driver's own record: the fork's copies into slot 3, the
/// index tables the kernels gather through, and the restore launches.
#[test]
fn the_highest_slot_stays_inside_every_pool_with_four_slots() {
    const SLOTS: usize = 4;
    let mut pools = Vec::new();
    let mut tables = Vec::new();
    let mut restore_pools = Vec::new();
    let run = generator_run(Some(SLOTS), |executor| {
        for (name, handle, fixed) in slot_pools(executor) {
            let rows = SLOTS * bytes_per_slot(name, DEFAULT_MAX_CONTEXT) + fixed;
            pools.push((name, handle, rows));
        }
        let scratch = &executor.scratch;
        let qsa = executor.qsa.as_ref().unwrap();
        // (upload destination, exclusive bound on every staged index)
        tables.extend([
            ("conv", scratch.conv_indices.address(), SLOTS + 1),
            ("causal", scratch.causal_conv_indices.address(), SLOTS + 1),
            (
                "recurrent",
                scratch.recurrent_indices.address(),
                1 + SLOTS * MAX_TOKENS,
            ),
            (
                "accepted",
                scratch.recurrent_accepted.address(),
                MAX_TOKENS + 1,
            ),
            ("request_slot", qsa.request_slot.address(), SLOTS),
            (
                "page_table",
                qsa.page_table.address(),
                SLOTS * DEFAULT_MAX_CONTEXT / PAGE,
            ),
        ]);
        restore_pools.extend(
            executor
                .states
                .iter()
                .filter_map(LayerPools::gdn)
                .map(|pool| pool.conv_snapshots.address()),
        );
    });

    // Copies. Slot 3's region of a pool is its last `per_slot` bytes. The
    // fork copied the head of slot 0's region to the head of it, and the
    // verify commit copied slot 3's PLE snapshot row into its state row;
    // each such copy ends inside the pool the driver allocated.
    let allocated: HashMap<u64, usize> = mock::allocations().into_iter().collect();
    let mut forked = Vec::new();
    let mut region = HashMap::new();
    for &(name, handle, bytes) in &pools {
        assert_eq!(allocated[&handle], bytes, "{name}");
        let per_slot = bytes_per_slot(name, DEFAULT_MAX_CONTEXT) as u64;
        let end = handle + bytes as u64;
        let start = end - per_slot;
        for copy in &run.copies {
            // Exact ends: mock handles are only 0x100 apart, so a range
            // test would also match copies into other buffers.
            if copy.destination == start && copy.source + 3 * per_slot == start {
                assert!(
                    copy.destination + copy.bytes as u64 <= end,
                    "{name}: {copy:?}"
                );
                forked.push(name);
            }
        }
        region.insert((name, handle), (start, end));
    }
    for name in [
        "conv",
        "recurrent",
        "key",
        "value",
        "compressed",
        "ring",
        "ple_state",
    ] {
        let pools = pools.iter().filter(|pool| pool.0 == name).count();
        let copies = forked.iter().filter(|forked| **forked == name).count();
        assert!(pools > 0 && copies == pools, "{name}: {copies} of {pools}");
    }
    let find = |name| {
        let mut regions = region.iter().filter(move |(key, _)| key.0 == name);
        let (_, &(start, end)) = regions.next().expect(name);
        assert!(regions.next().is_none(), "one {name} pool");
        (start, end)
    };
    let (state, _) = find("ple_state");
    let (snapshots, snapshots_end) = find("ple_snapshots");
    let commits: Vec<_> = run
        .copies
        .iter()
        .filter(|copy| {
            copy.destination == state && (snapshots..snapshots_end).contains(&copy.source)
        })
        .collect();
    assert!(!commits.is_empty(), "slot 3 committed a PLE snapshot row");
    for copy in commits {
        assert!(copy.source + copy.bytes as u64 <= snapshots_end, "{copy:?}");
    }

    // Index tables: nothing staged reaches past the last slot's rows, and
    // the last slot's rows were staged.
    assert_eq!(run.uploads.len(), run.contents.len());
    for &(name, destination, bound) in &tables {
        let staged: Vec<i32> = run
            .uploads
            .iter()
            .zip(&run.contents)
            .filter(|(upload, _)| upload.destination == destination)
            .flat_map(|(_, bytes)| i32s(bytes))
            .collect();
        let highest = staged.iter().copied().max().expect(name);
        assert!(staged.iter().all(|&index| index >= 0), "{name}");
        assert!((highest as usize) < bound, "{name}: {highest} of {bound}");
        if name != "accepted" {
            // A staged step uploads its whole batch prefix; the tables
            // that name slot 3 reach the last line of their pool.
            let last = match name {
                "recurrent" => bound - MAX_TOKENS,
                "page_table" => bound - DEFAULT_MAX_CONTEXT / PAGE,
                _ => bound - 1,
            };
            assert!(highest as usize >= last, "{name}: slot 3 staged, {highest}");
        }
    }

    // Restores: nibble i of the two scalars is restore i's slot and row.
    let restores: Vec<_> = run
        .launches
        .iter()
        .filter(|launch| launch.name == "gdn_restore_conv_kernel")
        .collect();
    assert!(!restores.is_empty());
    let mut restored = HashSet::new();
    for launch in restores {
        assert!(restore_pools.contains(&launch.arguments[0]));
        for restore in 0..launch.grid[0] as usize {
            let slot = (launch.arguments[2] >> (4 * restore)) & 15;
            assert!((slot as usize) < SLOTS, "{launch:?}");
            restored.insert(slot);
        }
    }
    assert!(restored.contains(&3));
}

/// Free slots, counted by acquiring until the executor refuses.
fn free_slots(executor: &mut Layer0Executor<'_>) -> usize {
    let mut held = Vec::new();
    while let Ok(request) = executor.acquire() {
        held.push(request);
    }
    for &request in &held {
        executor.release(request).unwrap();
    }
    held.len()
}

/// With four slots held, a fifth acquire and a fork both return the typed
/// error, on the executor, the generator and the drafter, and leak
/// nothing; every handle handed out names a slot below four.
#[test]
fn a_fifth_request_and_a_fork_are_refused_when_four_slots_are_held() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        slots: Some(4),
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let held: Vec<_> = (0..4).map(|_| executor.acquire().unwrap()).collect();
    assert_eq!(
        held.iter()
            .map(|held| held.slot_index())
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    mock::clear_device_copies();
    assert!(matches!(
        executor.acquire(),
        Err(ExecutorError::SlotExhausted)
    ));
    assert!(matches!(
        executor.fork(held[0]),
        Err(ExecutorError::SlotExhausted)
    ));
    assert!(
        mock::device_copies().is_empty(),
        "a refused fork copies nothing"
    );
    // A handle another executor could hold (slot 4 of sixteen) is no
    // request here.
    let foreign = Request {
        slot: 4,
        generation: 1,
    };
    assert!(matches!(
        executor.release(foreign),
        Err(ExecutorError::InvalidRequest)
    ));
    assert!(matches!(
        executor.fork(foreign),
        Err(ExecutorError::InvalidRequest)
    ));
    assert!(matches!(
        executor.step(&[decode(foreign, 1)]),
        Err(ExecutorError::InvalidRequest)
    ));
    executor.release(held[3]).unwrap();
    let fork = executor.fork(held[0]).unwrap();
    assert_eq!(fork.slot_index(), 3);
    for request in [held[0], held[1], held[2], fork] {
        executor.release(request).unwrap();
    }
    assert_eq!(free_slots(&mut executor), 4);
    drop(executor);

    let (ctx0, ctx1) = contexts();
    let mut generator =
        batched_test_generator_sized(&ctx0, &ctx1, false, false, true, Some(4), None);
    assert_eq!(generator.slot_count(), 4);
    let held: Vec<_> = (0..4).map(|_| generator.admit().unwrap()).collect();
    assert!(matches!(
        generator.admit(),
        Err(ExecutorError::SlotExhausted)
    ));
    assert!(matches!(
        generator.fork(held[1]),
        Err(ExecutorError::SlotExhausted)
    ));
    for request in held {
        generator.release(request).unwrap();
    }
    assert_eq!(free_batched_slots(&mut generator), 4);

    let mut drafter = batched_test_drafter_sized(&ctx1, Some(4), None);
    assert_eq!(drafter.slot_count(), 4);
    let held: Vec<_> = (0..4).map(|_| drafter.admit().unwrap()).collect();
    assert!(matches!(drafter.admit(), Err(ExecutorError::SlotExhausted)));
    assert!(matches!(
        drafter.fork(held[2]),
        Err(ExecutorError::SlotExhausted)
    ));
    for &request in &held {
        drafter.release(request).unwrap();
    }
    let again: Vec<_> = (0..4).map(|_| drafter.admit().unwrap()).collect();
    assert!(again.iter().all(|request| request.slot_index() < 4));
}

/// The drafter's four slots run the scenario exactly as sixteen do.
#[test]
fn the_drafter_runs_the_same_with_four_slots_as_with_sixteen() {
    let run = |slots| {
        let ctx = context();
        let mut drafter = batched_test_drafter_sized(&ctx, slots, None);
        mock::enable_upload_contents();
        mock::clear_uploads();
        mock::clear_launches();
        mock::clear_device_copies();
        let observed = drafter_scenario(&mut drafter);
        let mut run = Run::recorded(observed);
        run.normalize_device_addresses();
        run
    };
    let sixteen = run(None);
    assert!(!sixteen.launches.is_empty() && !sixteen.copies.is_empty());
    assert_eq!(run(Some(4)), sixteen);
}

/// The native backends report the executors' slot count to the scheduler,
/// the smallest of the three when they differ, and a scheduler asked for
/// a larger batch admits no more than that.
#[test]
fn native_backends_report_the_executors_slot_count_to_the_scheduler() {
    use crate::serve::engine::{BatchBackend, BatchedEngine, BatchedMtpBackend, BatchedScheduler};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator =
        |slots| batched_test_generator_sized(ctx0, ctx1, false, false, true, slots, None);
    assert_eq!(BatchBackend::slots(&generator(None)), MAX_REQUESTS);
    assert_eq!(BatchBackend::slots(&generator(Some(4))), 4);
    for (target, drafter, slots) in [
        (Some(4), Some(4), 4),
        (Some(4), None, 4),
        (None, Some(3), 3),
        (None, None, MAX_REQUESTS),
    ] {
        let drafter = batched_test_drafter_sized(ctx1, drafter, None);
        let backend = BatchedMtpBackend::new(generator(target), drafter, 4).unwrap();
        assert_eq!(backend.slots(), slots);
        let scheduler = BatchedScheduler::new(backend, 8, 4, DEFAULT_MAX_CONTEXT, vec![0]);
        assert_eq!(scheduler.capacity(), slots.min(8));
    }
}

/// Every conv build is told how many lines its pool has, `slots + 1`, and
/// the highest slot gathers the last of them.
#[test]
fn conv_kernels_receive_the_pool_line_count_in_every_gdn_mode() {
    for gdn_kernels in [
        GdnKernels::Legacy,
        GdnKernels::FusedExact,
        GdnKernels::FusedBatch,
    ] {
        for slots in [4, MAX_REQUESTS] {
            let ctx = context();
            let (package, directory) = (tiny_package(), kernels());
            let options = ExecutorOptions {
                gdn_kernels,
                slots: Some(slots),
                ..ExecutorOptions::default()
            };
            let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
            let held: Vec<_> = (0..slots).map(|_| executor.acquire().unwrap()).collect();
            mock::clear_launches();
            executor.step(&[decode(held[slots - 1], 2)]).unwrap();
            let lines: Vec<u64> = mock::launches()
                .iter()
                .filter_map(|launch| match launch.name.as_str() {
                    "gdn_conv_prepare_kernel" => Some(launch.arguments[21]),
                    "causal_conv1d_update_kernel" => Some(launch.arguments[CACHE_LINES]),
                    _ => None,
                })
                .collect();
            assert_eq!(lines, [slots as u64 + 1], "{gdn_kernels:?} {slots}");
            assert_eq!(
                executor.staging.conv_indices.as_slice().unwrap()[0],
                slots as i32,
                "{gdn_kernels:?}"
            );
        }
    }
}

#[test]
fn reused_slots_reject_stale_generations_and_retained_prefixes_evict_at_capacity() {
    use crate::serve::engine::{BatchedEngine, BatchedScheduler};

    let (ctx0, ctx1) = contexts();
    let mut generator =
        batched_test_generator_sized(&ctx0, &ctx1, false, false, false, Some(4), Some(4096));
    let stale = generator.admit().unwrap();
    generator.release(stale).unwrap();
    let fresh = generator.admit().unwrap();
    assert_eq!(stale.rank0.slot_index(), fresh.rank0.slot_index());
    assert_eq!(stale.rank1.slot_index(), fresh.rank1.slot_index());
    assert_ne!(stale, fresh);
    assert!(matches!(
        generator.fork(stale),
        Err(ExecutorError::InvalidRequest)
    ));
    assert!(matches!(
        generator.decode_step(&[(stale, 3)]),
        Err(ExecutorError::InvalidRequest)
    ));
    assert_eq!(generator.committed_positions(fresh).unwrap(), (-1, -1));
    generator.release(fresh).unwrap();

    let mut scheduler = BatchedScheduler::new(generator, 4, 4, 4096, Vec::new())
        .with_prefix_cache_options(1, false, true);
    for (turn, first, hit) in [(0, 1, false), (1, 1, true), (2, 2, false), (3, 1, false)] {
        let mut prompt = vec![first; 10];
        prompt.push(7);
        let cached = scheduler.submit(turn, prompt, 1).unwrap();
        assert_eq!(cached > 0, hit, "turn {turn}");
        for _ in 0..6 {
            if scheduler.is_idle() {
                break;
            }
            scheduler.step(&mut Vec::new()).unwrap();
        }
        assert!(scheduler.is_idle(), "turn {turn}");
        assert_eq!(scheduler.capacity(), 3);
    }
    assert_eq!(scheduler.prefix_cache_stats().evictions, 2);
}
