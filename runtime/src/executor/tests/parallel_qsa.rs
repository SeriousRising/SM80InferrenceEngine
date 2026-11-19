use super::*;
use crate::cuda::ffi::mock::LaunchRecord;
use serde_json::{Value, json};

fn opt_in_kernels() -> Directory {
    let directory = qsa_kernels();
    let path = directory.0.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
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
    std::fs::write(path, manifest.to_string()).unwrap();
    directory
}

fn selector_launches(launches: Vec<LaunchRecord>) -> Vec<LaunchRecord> {
    launches
        .into_iter()
        .filter(|launch| {
            matches!(
                launch.name.as_str(),
                "qsa_index_scores_kernel"
                    | "qsa_select_kernel"
                    | "_tile_topk"
                    | "_join_runs"
                    | "_pack_selection"
            )
        })
        .collect()
}

#[test]
fn stock_qsa_manifest_ignores_unrelated_cubins_and_hidden_type_annotations() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let package = hybrid_package();
    let options = ExecutorOptions {
        slots: Some(1),
        max_context: Some(4096),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let path = qsa.0.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    entries[0]["hidden_arguments"][0]["type"] = json!("*i64");
    entries[1]["variants"][0]["hidden_arguments"][0]["type"] = json!({"note": "unused"});
    let mut extra = entries[0].clone();
    extra["name"] = json!("qsa_future_candidate");
    extra["cubin"] = json!("not-installed.cubin");
    extra["arguments"] = json!([]);
    extra["constexprs"] = json!({"COMPRESS": 99});
    entries.insert(0, extra);
    std::fs::write(path, manifest.to_string()).unwrap();

    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    executor.slots[request.slot_index()].position = 2050;
    mock::clear_launches();
    executor
        .step_generation_timed(&[decode(request, 1)])
        .unwrap();
    let launches = selector_launches(mock::launches());
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[0].name, "qsa_index_scores_kernel");
    assert_eq!(launches[1].name, "qsa_select_kernel");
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
        let error = load_range(&ctx, &package, &directory, &options)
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
    let error = load_range(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::Manifest(msg) if msg.contains("all three")));

    let mut broken = valid.clone();
    broken["kernels"][8]["sha256"] = json!("0".repeat(64));
    std::fs::write(&path, broken.to_string()).unwrap();
    let error = load_range(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::KernelHashMismatch(name) if name == qsa::SELECT_TILES));

    let mut broken = valid;
    broken["kernels"][8]["sha256"] = json!(digest_hex(sha256(&[]).as_bytes()));
    std::fs::write(qsa.0.join("qsa_select_tiles.cubin"), []).unwrap();
    std::fs::write(path, broken.to_string()).unwrap();
    let error = load_range(&ctx, &package, &directory, &options)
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
    let legacy = load_range(&ctx, &package, &directory, &options).unwrap();
    assert!(legacy.qsa.as_ref().unwrap().select_runs.is_empty());
    options.qsa_kernels = Some(qsa.0.clone());
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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

#[test]
fn parallel_qsa_out_of_range_configuration_keeps_single_selector_and_legacy_memory() {
    let ctx = context();
    let (directory, table, qsa, legacy) =
        (kernels(), ple_directory(), opt_in_kernels(), qsa_kernels());
    let package = hybrid_package();
    let mut options = ExecutorOptions {
        slots: Some(1),
        max_context: Some(262_208),
        ..hybrid_options(&package, &table, &legacy)
    };
    let legacy = load_range(&ctx, &package, &directory, &options).unwrap();
    options.qsa_kernels = Some(qsa.0.clone());
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.footprint.qsa_scratch, legacy.footprint.qsa_scratch);
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    for position in [8192, 262_147] {
        executor.slots[request.slot_index()].position = position - 1;
        mock::clear_launches();
        executor
            .bench_step_generation(&[decode(request, 1)])
            .unwrap();
        let launches = selector_launches(mock::launches());
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[1].name, "qsa_select_kernel");
        executor.commit(request, 0).unwrap();
    }
}

#[test]
fn parallel_qsa_drafter_absorbs_prompt_with_single_selector_then_drafts_with_tree() {
    use super::super::mtp::MtpDrafter;

    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), opt_in_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().unwrap();
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();
    let mut drafter = MtpDrafter::new(executor, host).unwrap();
    let prompt_multi = vec![0; 80 * HC_WIDTH];
    for _ in 0..26 {
        drafter.absorb(&[1; 80], &prompt_multi).unwrap();
    }
    mock::clear_launches();
    drafter
        .draft_after_prompt_with_hook(&[1], &prompt_multi[..HC_WIDTH], 2, &mut |_| {})
        .unwrap();
    let launches = selector_launches(mock::launches());
    assert_eq!(
        launches
            .iter()
            .map(|launch| launch.name.as_str())
            .collect::<Vec<_>>(),
        [
            "qsa_index_scores_kernel",
            "qsa_select_kernel",
            "qsa_index_scores_kernel",
            "_tile_topk",
            "_pack_selection"
        ]
    );
}
