use super::*;
use crate::cuda::ffi::mock::LaunchRecord;

fn opt_in_kernels() -> Directory {
    let directory = qsa_kernels();
    let mut manifest = read_manifest(&directory);
    let entries = manifest["kernels"].as_array_mut().unwrap();
    for (name, symbol, arguments, constants, grid, warps, shared) in [
        (
            "qsa_select_tiles",
            "_tile_topk",
            json!([
                ["scores", "*fp32"],
                ["score_stride", "i32"],
                ["positions", "*i32"],
                ["runs", "*i64"],
                ["run_stride", "i32"]
            ]),
            json!({"K": 512, "COMPRESS": 4, "TILE_SIZE": 2048}),
            "(M, N, 1)",
            8,
            16384,
        ),
        (
            "qsa_select_join",
            "_join_runs",
            json!([
                ["positions", "*i32"],
                ["source", "*i64"],
                ["source_stride", "i32"],
                ["target", "*i64"],
                ["target_stride", "i32"],
                ["span", "i32"]
            ]),
            json!({"K": 512, "COMPRESS": 4}),
            "(M, N, 1)",
            4,
            4096,
        ),
        (
            "qsa_select_pack",
            "_pack_selection",
            json!([
                ["positions", "*i32"],
                ["source", "*i64"],
                ["source_stride", "i32"],
                ["output", "*i32"],
                ["span", "i32"]
            ]),
            json!({"K": 512, "COMPRESS": 4}),
            "(M, 1, 1)",
            4,
            2048,
        ),
    ] {
        let cubin = format!("{name}.cubin");
        let image = format!("mock cubin for {symbol}");
        std::fs::write(directory.0.join(&cubin), &image).unwrap();
        let arguments: Vec<_> = arguments
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| json!({"name": pair[0], "type": pair[1]}))
            .collect();
        entries.push(json!({
            "name": name, "entry_symbol": symbol, "arguments": arguments,
            "hidden_arguments": entries[0]["hidden_arguments"], "constexprs": constants,
            "grid": grid, "num_warps": warps, "shared_memory_bytes": shared,
            "cubin": cubin, "sha256": digest_hex(sha256(image.as_bytes()).as_bytes()),
        }));
    }
    write_manifest(&directory, &manifest);
    directory
}

fn selector_launches(launches: Vec<LaunchRecord>) -> Vec<LaunchRecord> {
    launches
        .into_iter()
        .filter(|launch| {
            matches!(
                launch.name.as_str(),
                "qsa_index_scores_kernel"
                    | "qsa_prefill_scores4_round2_kernel"
                    | "qsa_select_kernel"
                    | "_tile_topk"
                    | "_join_runs"
                    | "_pack_selection"
            )
        })
        .collect()
}

#[test]
fn parallel_qsa_manifest_rejects_partial_empty_and_wrong_abi() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let options = hybrid_options(&package, &table, &qsa);
    let path = qsa.0.join("manifest.json");
    let valid: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (field, bad) in [
        ("name", json!("")),
        ("entry_symbol", json!("")),
        ("arguments", json!([])),
        ("constexprs", json!({"K": 512, "COMPRESS": 4})),
        (
            "constexprs",
            json!({"K": 512, "COMPRESS": 4, "TILE_SIZE": 2048, "EXTRA": false}),
        ),
        ("grid", json!("(M, 1, 1)")),
        ("num_warps", json!(4)),
        ("shared_memory_bytes", json!(0)),
        ("cubin", json!(valid["kernels"][0]["cubin"])),
        ("hidden_arguments", json!([])),
        (
            "hidden_arguments",
            json!([
                {"name": "global_scratch", "type": "*i64", "bytes": 0},
                {"name": "profile_scratch", "type": "*i8", "bytes": 0}
            ]),
        ),
        (
            "hidden_arguments",
            json!([
                {"name": "global_scratch", "bytes": 0},
                {"name": "profile_scratch", "type": "*i8", "bytes": 0}
            ]),
        ),
    ] {
        let mut broken = valid.clone();
        broken["kernels"][8][field] = bad;
        std::fs::write(&path, broken.to_string()).unwrap();
        let error = load_with(&ctx, &package, &directory, &options)
            .err()
            .unwrap();
        assert!(
            matches!(
                error,
                ExecutorError::Manifest(_) | ExecutorError::KernelArgumentMismatch(_)
            ),
            "{field}: {error}"
        );
    }

    let mut broken = valid.clone();
    broken["kernels"].as_array_mut().unwrap().pop();
    std::fs::write(&path, broken.to_string()).unwrap();
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::Manifest(msg) if msg.contains("all three")));

    let mut broken = valid.clone();
    broken["kernels"][8]["sha256"] = json!("0".repeat(64));
    std::fs::write(&path, broken.to_string()).unwrap();
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::KernelHashMismatch(name) if name == qsa::SELECT_TILES));

    let mut broken = valid;
    broken["kernels"][8]["sha256"] = json!(digest_hex(sha256(&[]).as_bytes()));
    std::fs::write(qsa.0.join("qsa_select_tiles.cubin"), []).unwrap();
    std::fs::write(path, broken.to_string()).unwrap();
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::Manifest(msg) if msg.contains("empty cubin")));
}

#[test]
fn parallel_qsa_native_verify_uses_two_disjoint_buffers_across_layers_at_max_context() {
    let ctx = context();
    let (directory, table, qsa, legacy) =
        (kernels(), ple_directory(), opt_in_kernels(), qsa_kernels());
    let package = hybrid_package_through(7, false);
    let mut options = ExecutorOptions {
        slots: Some(5),
        max_context: Some(262_144),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &legacy)
    };
    let legacy = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(legacy.qsa.as_ref().unwrap().select_runs.is_empty());
    options.qsa_kernels = Some(qsa.0.clone());
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let scratch = executor.qsa.as_ref().unwrap();
    let [a, b] = scratch.select_runs.as_slice() else {
        panic!("expected two selector run buffers")
    };
    let (a, b) = (a.address(), b.address());
    let a_bytes = 25 * 32 * 512 * 8;
    let b_bytes = 25 * 16 * 512 * 8;
    assert_ne!(a, b);
    assert!(mock::allocations().contains(&(a, a_bytes as usize)));
    assert!(mock::allocations().contains(&(b, b_bytes as usize)));
    assert_eq!(
        executor.footprint.qsa_scratch - legacy.footprint.qsa_scratch,
        (a_bytes + b_bytes) as usize
    );
    let positions = scratch.positions.address();
    let batch: Vec<_> = [0, 2050, 262_138, 8190, 16_383]
        .into_iter()
        .map(|position| {
            let request = executor.acquire().unwrap();
            executor.initialize_fresh(request).unwrap();
            executor.slots[request.slot_index()].position = position;
            decode(request, 5)
        })
        .collect();
    let batch: Vec<_> = [4, 2, 0, 3, 1].map(|index| batch[index].clone()).into();
    mock::clear_launches();
    executor.step_generation_timed(&batch).unwrap();
    let launches = selector_launches(mock::launches());
    let scratch = executor.qsa.as_ref().unwrap();
    assert_eq!(scratch.max_position, 262_143);
    assert_eq!(
        &scratch.staged_positions.as_slice().unwrap()[5..10],
        &[262_139, 262_140, 262_141, 262_142, 262_143]
    );
    assert_eq!(
        &scratch.staged_positions.as_slice().unwrap()[10..15],
        &[1, 2, 3, 4, 5]
    );
    assert_eq!(launches.len(), 14);
    for (layer, stages) in [3, 7].into_iter().zip(launches.as_chunks::<7>().0) {
        let caches = executor.states[layer].qsa().unwrap();
        assert_eq!(
            stages
                .iter()
                .map(|launch| (launch.name.as_str(), launch.grid))
                .collect::<Vec<_>>(),
            [
                ("qsa_index_scores_kernel", [25, 1024, 1]),
                ("_tile_topk", [25, 32, 1]),
                ("_join_runs", [25, 16, 1]),
                ("_join_runs", [25, 8, 1]),
                ("_join_runs", [25, 4, 1]),
                ("_join_runs", [25, 2, 1]),
                ("_pack_selection", [25, 1, 1]),
            ]
        );
        assert_eq!(
            stages[1].arguments,
            [caches.scores.address(), 65_536, positions, a, 32]
        );
        assert_eq!(stages[2].arguments, [positions, a, 32, b, 16, 2048]);
        assert_eq!(stages[3].arguments, [positions, b, 16, a, 32, 4096]);
        assert_eq!(stages[4].arguments, [positions, a, 32, b, 16, 8192]);
        assert_eq!(stages[5].arguments, [positions, b, 16, a, 32, 16384]);
        assert_eq!(
            stages[6].arguments,
            [positions, a, 32, caches.selection.address(), 32768]
        );
    }
}

#[test]
fn parallel_qsa_graphs_cross_exact_visible_boundaries_and_reuse_after_reordering() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let options = ExecutorOptions {
        slots: Some(3),
        max_context: Some(262_144),
        cuda_graph: true,
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let [low, _, high] = std::array::from_fn(|_| {
        let request = executor.acquire().unwrap();
        executor.initialize_fresh(request).unwrap();
        request
    });
    let cases = [
        (2050, 0, false),
        (2051, 2, false),
        (8194, 2, true),
        (8195, 2, true),
        (16_386, 2, true),
        (16_387, 4, false),
        (16_387, 4, true),
        (32_771, 8, false),
        (32_771, 8, true),
        (65_539, 16, false),
        (65_539, 16, true),
        (131_075, 32, false),
        (262_143, 32, true),
        (16_386, 2, true),
        (16_387, 4, true),
        (2050, 0, true),
    ];
    let mut graphs = HashMap::new();
    for (index, (max_position, leaves, replay)) in cases.into_iter().enumerate() {
        executor.slots[high.slot_index()].position = max_position - 1;
        executor.slots[low.slot_index()].position = 0;
        let order = if index % 2 == 0 {
            [high, low]
        } else {
            [low, high]
        };
        let batch = order.map(|request| decode(request, 1));
        mock::clear_launches();
        mock::clear_graph_launches();
        let (_, timing) = executor.step_generation_timed(&batch).unwrap();
        assert_eq!(timing.graph.replay, replay, "position {max_position}");
        assert_eq!(mock::graph_launch_count(), usize::from(replay));
        let scratch = executor.qsa.as_ref().unwrap();
        assert_eq!(
            scratch.staged_positions.as_slice().unwrap()[index % 2],
            max_position as i32
        );
        if replay {
            assert!(selector_launches(mock::launches()).is_empty());
            let handle = mock::graph_launches()[0];
            if let Some(previous) = graphs.insert(leaves, handle) {
                assert_eq!(handle, previous, "position {max_position}");
            }
            assert_eq!(graphs.values().filter(|&&other| other == handle).count(), 1);
        } else {
            let captured = selector_launches(mock::captured_launches());
            let launches = selector_launches(mock::launches());
            assert_eq!(launches.len(), 2 * captured.len());
            assert_eq!(&launches[..captured.len()], captured);
            assert_eq!(&launches[captured.len()..], captured);
            if leaves == 0 {
                assert_eq!(captured.len(), 1);
                assert_eq!(captured[0].name, "qsa_select_kernel");
            } else {
                assert_eq!(captured[0].grid, [2, 1024, 1]);
                assert_eq!(captured[1].grid, [2, leaves, 1]);
                assert_eq!(captured.len(), leaves.ilog2() as usize + 2);
            }
        }
        executor.commit_many(&[(low, 0), (high, 0)]).unwrap();
    }
    assert_eq!(executor.graph_bucket_count(), 6);

    // A short prefill can share the decode launch shape, but never its tree.
    executor.slots[high.slot_index()].position = 16_386;
    let batch = [decode(low, 1), decode(high, 1)];
    mock::clear_launches();
    let (_, timing) = executor.step_generation_prompt(&batch, true, true).unwrap();
    assert!(!timing.graph.replay);
    assert_eq!(
        selector_launches(mock::launches()).last().unwrap().name,
        "qsa_select_kernel"
    );
}

fn decode_fast_pack(qsa: &Directory) {
    let mut manifest = read_manifest(qsa);
    let entries = manifest["kernels"].as_array_mut().unwrap();
    for (base, name, shared, grid) in [
        ("qsa_attention", "qsa_attention_direct_pages", 40960, None),
        (
            "qsa_attention_split",
            "qsa_attention_split_direct",
            40960,
            None,
        ),
        (
            "qsa_index_scores",
            "qsa_index_scores_direct",
            20480,
            Some("(M, cdiv(N, 64), 1)"),
        ),
        (
            "qsa_index_scores",
            "qsa_decode_scores5_direct",
            24576,
            Some("(B, cdiv(N, 64), 1)"),
        ),
    ] {
        let mut entry = entries
            .iter()
            .find(|entry| entry["name"] == base)
            .unwrap()
            .clone();
        let cubin = format!("{name}.cubin");
        let image = format!("mock cubin for {name}");
        std::fs::write(qsa.0.join(&cubin), &image).unwrap();
        entry["name"] = json!(name);
        entry["entry_symbol"] = json!(format!("{name}_kernel"));
        entry["cubin"] = json!(cubin);
        entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        entry["shared_memory_bytes"] = json!(shared);
        if let Some(grid) = grid {
            entry["grid"] = json!(grid);
        }
        if name == "qsa_decode_scores5_direct" {
            entry["constexprs"]["HEADS_PAD"] = json!(32);
        }
        if name == "qsa_attention_split_direct" {
            entry["constexprs"]["DIRECT"] = json!(false);
        }
        entries.push(entry);
    }
    write_manifest(qsa, &manifest);
}

#[test]
fn qsa_decode_fast_dispatches_direct_pages_packed5_and_bucketed_scores() {
    assert_eq!(qsa::default_splits(5, 8192), 13);
    assert_eq!(qsa::default_splits(20, 8192), 4);
    assert_eq!(qsa::default_splits(40, 8192), 2);
    assert_eq!(qsa::default_splits(80, 8192), 1);
    assert_eq!(qsa::score_rows_fast(2048, 262_144, true, false), 4096);
    assert_eq!(qsa::score_rows_fast(24_000, 262_144, true, false), 24_576);
    assert_eq!(qsa::score_rows_fast(46_250, 262_144, true, false), 49_152);

    let ctx = context();
    let (directory, table, qsa_stock) = (kernels(), ple_directory(), qsa_kernels());
    let package = hybrid_package();
    // Missing decode-fast kernels must fail load cleanly when opted in.
    let missing_err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_decode_fast: true,
            ..hybrid_options(&package, &table, &qsa_stock)
        },
    )
    .err()
    .unwrap();
    assert!(
        missing_err.to_string().contains("--qsa-decode-fast"),
        "{missing_err}"
    );

    let qsa_fast = qsa_kernels();
    decode_fast_pack(&qsa_fast);
    let options = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_fast: true,
        ..hybrid_options(&package, &table, &qsa_fast)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let reqs: Vec<Request> = (0..8).map(|_| executor.acquire().unwrap()).collect();
    for &req in &reqs {
        executor.initialize_fresh(req).unwrap();
        executor.slots[req.slot_index()].position = 4095;
    }

    for (count, rows, scorer, score_grid, splits) in [
        (1, 5, "qsa_decode_scores5_direct_kernel", [1, 64, 1], 13),
        (8, 5, "qsa_decode_scores5_direct_kernel", [8, 64, 1], 2),
        (1, 1, "qsa_index_scores_direct_kernel", [1, 64, 1], 16),
    ] {
        for req in &reqs[..count] {
            executor.slots[req.slot_index()].position = 4095;
        }
        let batch: Vec<_> = reqs[..count].iter().map(|&req| decode(req, rows)).collect();
        mock::clear_launches();
        executor.step(&batch).unwrap();
        let launches = mock::launches();
        assert!(
            launches
                .iter()
                .any(|l| l.name == scorer && l.grid == score_grid)
        );
        assert!(launches.iter().any(|l| {
            l.name == "qsa_attention_split_direct_kernel"
                && l.grid == [(count * rows) as u32, 2, splits]
        }));
        let commits: Vec<_> = reqs[..count].iter().map(|&r| (r, rows - 1)).collect();
        executor.commit_many(&commits).unwrap();
        mock::clear_calls();
        executor.step(&batch).unwrap();
        assert!(mock::calls().contains(&Operation::GraphLaunch));
        executor.commit_many(&commits).unwrap();
    }

    // Crossing a 4096-block visible boundary advances GraphKey.qsa_scores_tokens (4096 -> 8192)
    // and captures a new graph bucket instead of replaying the smaller score grid.
    executor.slots[reqs[0].slot_index()].position = 4096 * 4 + 100;
    mock::clear_launches();
    mock::clear_calls();
    executor.step(&[decode(reqs[0], 5)]).unwrap();
    let crossed_launches = mock::launches();
    assert!(
        crossed_launches
            .iter()
            .any(|l| { l.name == "qsa_decode_scores5_direct_kernel" && l.grid == [1, 128, 1] })
    );
    assert!(!mock::calls().contains(&Operation::GraphLaunch));
    executor.commit(reqs[0], 4).unwrap();

    // An unproven StagedStep (qsa_contiguous_pages: false) must NOT replay a captured
    // direct-page graph and must fall back to the stock paged kernels.
    let batch1 = [decode(reqs[0], 5)];
    let mut staged = executor.stage_inputs(&batch1).unwrap();
    staged.qsa_contiguous_pages = false;
    staged.qsa_uniform_five = false;
    mock::clear_launches();
    mock::clear_calls();
    executor.launch_step_graphed(&batch1, staged).unwrap();
    let fallback_launches = mock::launches();
    assert!(!mock::calls().contains(&Operation::GraphLaunch));
    assert!(
        fallback_launches
            .iter()
            .any(|l| l.name == "qsa_index_scores_kernel")
    );
    assert!(
        fallback_launches
            .iter()
            .any(|l| l.name == "qsa_attention_kernel" && l.grid == [5, 2, 13])
    );
    assert!(
        !fallback_launches
            .iter()
            .any(|l| l.name == "qsa_decode_scores5_direct_kernel"
                || l.name == "qsa_attention_split_direct_kernel")
    );
}

#[test]
fn qsa_decode_cuda_switches_at_the_context_boundary_and_respects_scratch() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    decode_fast_pack(&qsa);
    let cuda = mock_pack(qsa_prefill_cuda::write_mock_pack);
    let package = hybrid_package();
    let base = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_fast: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let footprint = load_with(&ctx, &package, &directory, &base)
        .unwrap()
        .footprint()
        .clone();
    for requested in [1, 2, 16] {
        let options = ExecutorOptions {
            qsa_decode_cuda: true,
            qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(requested)),
            qsa_prefill_cuda_kernels: Some(cuda.0.clone()),
            ..base.clone()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        assert_eq!(executor.footprint(), &footprint);
        let req = executor.acquire().unwrap();
        executor.initialize_fresh(req).unwrap();
        let batch = [decode(req, 5)];
        let min = i64::from(qsa_prefill_cuda::DECODE_CUDA_MIN_POS);
        for (max_pos, direct_pages) in [(min - 1, true), (min, true), (min, false)] {
            executor.slots[req.slot_index()].position = max_pos - 5;
            let mut staged = executor.stage_inputs(&batch).unwrap();
            assert!(staged.qsa_contiguous_pages);
            staged.qsa_contiguous_pages = direct_pages;
            mock::clear_launches();
            mock::clear_calls();
            executor.launch_step_graphed(&batch, staged).unwrap();
            let launches = mock::launches();
            assert!(
                !mock::calls().contains(&Operation::GraphLaunch),
                "new graph key"
            );
            let attention = launches
                .iter()
                .find(|l| match l.name.as_str() {
                    "qsa_attention_split_direct_kernel" => max_pos < min,
                    "qsa_prefill_attn_direct_cuda" => max_pos >= min && requested == 1,
                    "qsa_prefill_attn_split_cuda" => max_pos >= min && requested > 1,
                    _ => false,
                })
                .unwrap_or_else(|| panic!("missing attention at {max_pos}, splits={requested}"));
            if max_pos >= min {
                assert_eq!(attention.arguments[11], u64::from(requested));
                assert_eq!(attention.arguments[13], u64::from(direct_pages));
                let partial_slots = executor.qsa.as_ref().unwrap().partial_slots;
                assert!(5 * requested as usize <= partial_slots);
                assert_eq!(
                    launches
                        .iter()
                        .any(|l| l.name == "qsa_prefill_attn_merge_cuda"),
                    requested > 1
                );
            }
        }
    }
}

#[test]
fn qsa_cuda_scorer_uses_bounded_tiles_and_tracks_contiguous_pages() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), opt_in_kernels());
    let scores = mock_pack(qsa_scores_cuda::write_mock_pack);
    let package = hybrid_package();
    let base = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let off = load_with(&ctx, &package, &directory, &base).unwrap();
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_scores_cuda: true,
            qsa_scores_cuda_decode: true,
            qsa_scores_cuda_kernels: Some(scores.0.clone()),
            ..base
        },
    )
    .unwrap();
    assert_eq!(executor.footprint(), off.footprint());

    let req = executor.acquire().unwrap();
    executor.initialize_fresh(req).unwrap();
    for (rows, kind, contiguous, symbol, grid_x) in [
        (
            5,
            StepKind::GenerationDecode,
            true,
            "qsa_index_scores_m8_cuda",
            1,
        ),
        (
            5,
            StepKind::GenerationDecode,
            false,
            "qsa_index_scores_m8_cuda",
            1,
        ),
        (
            80,
            StepKind::GenerationPrefill,
            true,
            "qsa_index_scores_m16_cuda",
            5,
        ),
    ] {
        executor.slots[req.slot_index()].position = 4096;
        executor.step_kind.set(kind);
        let batch = [decode(req, rows)];
        let mut staged = executor.stage_inputs(&batch).unwrap();
        staged.qsa_contiguous_pages = contiguous;
        mock::clear_launches();
        executor.launch_qsa(3, 3, staged, 1).unwrap();
        let launches = mock::launches();
        let score = launches.iter().find(|l| l.name == symbol).expect(symbol);
        assert_eq!(score.grid[0], grid_x);
        assert!(score.grid[1] * 64 <= 65_536 / COMPRESS_RATIO as u32);
        assert_eq!(score.arguments[8], rows as u64);
        assert_eq!(score.arguments[9], u64::from(contiguous));
        let selector = if kind == StepKind::GenerationDecode {
            "_pack_selection"
        } else {
            "qsa_select_kernel"
        };
        assert!(
            launches.iter().any(|l| l.name == selector),
            "M={rows} missing {selector}"
        );
        executor.stream.synchronize().unwrap();
    }
}
