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

fn full80_pack(qsa: &Directory, stock_columns: bool) -> Value {
    let path = qsa.0.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let stock = entries
        .iter()
        .find(|entry| entry["name"] == "qsa_index_scores")
        .unwrap();
    let cubin = if stock_columns {
        "shared-keys-stock-columns.cubin"
    } else {
        "packed-adjacent.cubin"
    };
    let image = format!("mock cubin for {cubin}");
    std::fs::write(qsa.0.join(cubin), &image).unwrap();
    entries.push(json!({
        "name": "qsa_index_scores_full80",
        "entry_symbol": "qsa_prefill_scores4_round2_kernel",
        "arguments": stock["arguments"],
        "hidden_arguments": stock["hidden_arguments"],
        "constexprs": {
            "INDEX_HEADS": 4, "HEADS_PAD": 16, "D": 128, "RATIO": 4, "PAGE": 64,
            "BLOCK_N": 64, "STOCK_COLUMNS": stock_columns
        },
        "grid": "(cdiv(M, 4), cdiv(N, 64), 1)",
        "num_warps": 4, "num_stages": 2, "shared_memory_bytes": 20480,
        "cubin": cubin, "sha256": digest_hex(sha256(image.as_bytes()).as_bytes()),
    }));
    std::fs::write(path, manifest.to_string()).unwrap();
    manifest
}

#[test]
fn native_qsa_full80_is_a_single_request_prefill_override() {
    let stock = opt_in_kernels();
    let stock_scratch = check_full80_dispatch(&stock.0, false, false);
    let attention = opt_in_kernels();
    flat_attention_pack(&attention);
    assert_eq!(
        check_full80_dispatch(&attention.0, false, true),
        stock_scratch
    );
    for stock_columns in [false, true] {
        let candidate = opt_in_kernels();
        full80_pack(&candidate, stock_columns);
        for flat in [false, true] {
            let score_only = check_full80_dispatch(&candidate.0, true, flat);
            assert_eq!(score_only, stock_scratch);
            if !flat {
                flat_attention_pack(&candidate);
            }
        }
    }
}

#[test]
#[ignore = "requires an AOT QSA kernel pack"]
fn native_qsa_full80_pack_in_fresh_process() {
    let pack = std::env::var_os("SM80_QSA_TEST_PACK").expect("set SM80_QSA_TEST_PACK");
    let mode = std::env::var("SM80_QSA_TEST_MODE").expect("set SM80_QSA_TEST_MODE");
    let (score, flat) = match mode.as_str() {
        "stock" => (false, false),
        "score-only" | "packed-adjacent" | "shared-keys-stock-columns" => (true, false),
        "attention-only" => (false, true),
        "both" => (true, true),
        _ => panic!("unknown test mode: {mode}"),
    };
    let pack = Path::new(&pack);
    let footprint = check_full80_dispatch(pack, score, flat);
    let rank1_footprint = check_full80_rank1(pack, score, flat);
    let drafter_footprint = check_full80_drafter(pack, score, flat);
    eprintln!(
        "full80 mock footprint rank0={footprint} rank1={rank1_footprint} drafter={drafter_footprint}"
    );
}

fn check_full80_dispatch(pack: &Path, score_trial: bool, flat: bool) -> usize {
    let (_, parallel) = read_qsa_manifest(pack).unwrap();
    let ctx = context();
    let (directory, table) = (kernels(), ple_directory());
    let package = hybrid_package();
    let options = ExecutorOptions {
        slots: Some(2),
        max_context: Some(16384),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_kernels: Some(pack.to_owned()),
        ..ple_options(&package, &table)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let footprint = executor.footprint().allocated();
    assert_eq!(footprint, mock::allocated_bytes());
    let other = executor.acquire().unwrap();
    let request = executor.acquire().unwrap();
    for slot in [other, request] {
        executor.initialize_fresh(slot).unwrap();
    }
    mock::clear_launches();
    executor
        .step_generation_prefill_timed(&[decode(request, 80)])
        .unwrap();
    let below_budget = selector_launches(mock::launches());
    assert_eq!(below_budget.len(), 1);
    assert_eq!(below_budget[0].name, "qsa_select_kernel");
    let attention = attention_launches(mock::launches());
    assert_eq!(attention.len(), 1);
    assert_eq!(attention[0].name, attention_symbol(flat));
    executor.commit(request, 79).unwrap();
    for slot in [other, request] {
        executor.slots[slot.slot_index()].position = 8190;
    }
    mock::clear_launches();
    let (_, timing) = executor
        .step_generation_prefill_timed(&[decode(request, 80)])
        .unwrap();
    assert!(!timing.graph.replay);
    assert_eq!(executor.graph_bucket_count(), 0);
    let all_launches = mock::launches();
    let attention = attention_launches(all_launches.clone());
    assert_eq!(attention.len(), 1);
    let direct = &attention[0];
    let scratch = executor.qsa.as_ref().unwrap();
    let caches = executor.states.last().unwrap().qsa().unwrap();
    assert_eq!(direct.name, attention_symbol(flat));
    assert_eq!(direct.grid, [80, 2, 1]);
    assert_eq!(direct.block, [128, 1, 1]);
    assert_eq!(direct.shared_memory_bytes, 40_960);
    if flat {
        assert_eq!(
            direct.arguments,
            [
                scratch.query.address(),
                scratch.qkv.address(),
                caches.key.address(),
                caches.value.address(),
                caches.selection.address(),
                scratch.page_table.address(),
                256,
                executor.scratch.token_request.address(),
                caches.gated.address(),
                scratch.partial_out.address(),
                scratch.partial_lse.address(),
                1,
                u64::from(0.0625f32.to_bits()),
                0,
                0,
            ]
        );
    }
    let launches = selector_launches(all_launches);
    let [score, select] = launches.as_slice() else {
        panic!("expected one scorer and the stock selector: {launches:?}");
    };
    assert_eq!(select.name, "qsa_select_kernel");
    if score_trial {
        assert_eq!(score.name, "qsa_prefill_scores4_round2_kernel");
        assert_eq!(score.grid, [20, 33, 1]);
        assert_eq!(score.block, [128, 1, 1]);
        assert_eq!(score.shared_memory_bytes, 20480);
        let scratch = executor.qsa.as_ref().unwrap();
        let caches = executor.states.last().unwrap().qsa().unwrap();
        assert_eq!(
            score.arguments,
            [
                scratch.index_query.address(),
                caches.compressed.address(),
                scratch.page_table.address(),
                256,
                scratch.positions.address(),
                executor.scratch.token_request.address(),
                caches.scores.address(),
                4096,
                0,
                0
            ]
        );
    } else {
        assert_eq!(score.name, "qsa_index_scores_kernel");
        assert_eq!(score.grid, [80, 33, 1]);
    }
    assert_eq!(
        &scratch.staged_positions.as_slice().unwrap()[..80],
        &(8191..=8270).collect::<Vec<_>>()
    );
    assert_eq!(
        &executor.staging.token_request.as_slice().unwrap()[..80],
        &[0; 80]
    );
    assert_eq!(
        &scratch.staged_page_table.as_slice().unwrap()[..256],
        &(256..512).collect::<Vec<_>>()
    );
    executor.commit(request, 79).unwrap();

    for (batch, grid) in [
        (vec![decode(request, 79)], [79, 33, 1]),
        (vec![decode(request, 41), decode(other, 39)], [80, 33, 1]),
    ] {
        mock::clear_launches();
        executor.step_generation_prefill_timed(&batch).unwrap();
        let all_launches = mock::launches();
        let attention = attention_launches(all_launches.clone());
        assert_eq!(attention.len(), 1);
        assert_eq!(attention[0].name, attention_symbol(false));
        assert_eq!(attention[0].grid, [grid[0], 2, 1]);
        let launches = selector_launches(all_launches);
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, "qsa_index_scores_kernel");
        assert_eq!(launches[0].grid, grid);
        assert_eq!(launches[1].name, "qsa_select_kernel");
        let commits = batch
            .iter()
            .map(|r| (r.request, r.token_count() - 1))
            .collect::<Vec<_>>();
        executor.commit_many(&commits).unwrap();
    }

    executor.cuda_graph = false;
    for rows in [1, 5] {
        mock::clear_launches();
        executor
            .bench_step_generation(&[decode(request, rows)])
            .unwrap();
        let launches = mock::launches();
        let attention = attention_launches(launches.clone());
        assert_eq!(attention[0].name, attention_symbol(false));
        assert!(attention[0].grid[2] > 1);
        assert_eq!(attention[1].name, "qsa_attention_merge_kernel");
        assert_eq!(
            selector_launches(launches)[0].name,
            "qsa_index_scores_kernel"
        );
        executor.commit(request, rows - 1).unwrap();
    }
    executor.cuda_graph = true;
    for rows in [1, 5] {
        let batch = [decode(request, rows), decode(other, rows)];
        for replay in [false, true] {
            mock::clear_launches();
            let (_, timing) = executor.step_generation_timed(&batch).unwrap();
            assert_eq!(timing.graph.replay, replay);
            if replay {
                assert!(selector_launches(mock::launches()).is_empty());
            } else {
                let all_captured = mock::captured_launches();
                let attention = attention_launches(all_captured.clone());
                assert_eq!(attention.len(), 2);
                assert_eq!(attention[0].name, attention_symbol(false));
                assert!(attention[0].grid[2] > 1);
                assert_eq!(attention[1].name, "qsa_attention_merge_kernel");
                let captured = selector_launches(all_captured);
                assert_eq!(captured[0].name, "qsa_index_scores_kernel");
                assert_eq!(captured[0].grid, [(2 * rows) as u32, 64, 1]);
                if parallel {
                    assert_eq!(captured[1].name, "_tile_topk");
                    assert_eq!(captured.last().unwrap().name, "_pack_selection");
                } else {
                    assert_eq!(captured.len(), 2);
                    assert_eq!(captured[1].name, "qsa_select_kernel");
                }
                assert!(
                    !captured
                        .iter()
                        .any(|launch| launch.name == "qsa_prefill_scores4_round2_kernel")
                );
            }
            executor
                .commit_many(&[(request, rows - 1), (other, rows - 1)])
                .unwrap();
        }
    }
    assert_eq!(executor.graph_bucket_count(), 2);

    let released_position = executor.committed_position(request).unwrap();
    assert!(released_position > 8190);
    executor.release(request).unwrap();
    let reused = executor.acquire().unwrap();
    assert_eq!(reused.slot_index(), request.slot_index());
    assert_ne!(reused, request);
    executor.initialize_fresh(reused).unwrap();
    mock::clear_launches();
    mock::clear_calls();
    executor
        .step_generation_prefill_timed(&[decode(reused, 80)])
        .unwrap();
    assert_eq!(
        attention_launches(mock::launches())[0].name,
        attention_symbol(flat)
    );
    assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    executor.commit(reused, 79).unwrap();
    assert_eq!(executor.committed_position(reused).unwrap(), 79);
    footprint
}

#[test]
fn native_qsa_full80_loader_rejects_wrong_abi_and_artifacts() {
    let ctx = context();
    let qsa = qsa_kernels();
    let valid = full80_pack(&qsa, false);
    let path = qsa.0.join("manifest.json");
    let pack = |edit: &dyn Fn(&mut Value)| {
        let mut manifest = valid.clone();
        edit(&mut manifest);
        std::fs::write(&path, manifest.to_string()).unwrap();
        read_qsa_manifest(&qsa.0)
    };
    for (field, value) in [
        ("entry_symbol", json!("qsa_index_scores_kernel")),
        ("arguments", json!([])),
        ("hidden_arguments", json!([])),
        ("grid", json!("(M, cdiv(N, 64), 1)")),
        ("num_warps", json!(8)),
        ("num_stages", json!(3)),
        ("shared_memory_bytes", json!(0)),
        ("cubin", json!("round1-packed.cubin")),
    ] {
        assert!(
            pack(&|m| m["kernels"][8][field] = value.clone()).is_err(),
            "{field}"
        );
    }
    for (field, value) in [
        ("STOCK_COLUMNS", json!(0)),
        ("STOCK_COLUMNS", json!(true)),
        ("STOCK_COLUMNS", Value::Null),
        ("PAGE", json!(32)),
        ("BLOCK_N", json!(32)),
        ("EXTRA", json!(false)),
    ] {
        assert!(
            pack(&|m| m["kernels"][8]["constexprs"][field] = value.clone()).is_err(),
            "{field}"
        );
    }
    for (field, value) in [("type", json!("*i64")), ("bytes", json!(16))] {
        assert!(pack(&|m| m["kernels"][8]["hidden_arguments"][0][field] = value.clone()).is_err());
    }
    assert!(
        pack(&|m| {
            let kernels = m["kernels"].as_array_mut().unwrap();
            let mut duplicate = kernels[8].clone();
            duplicate["cubin"] = json!("shared-keys-stock-columns.cubin");
            duplicate["constexprs"]["STOCK_COLUMNS"] = json!(true);
            kernels.push(duplicate);
        })
        .is_err()
    );
    assert!(
        pack(&|m| {
            let kernels = m["kernels"].as_array_mut().unwrap();
            let mut alias = kernels[8].clone();
            alias["name"] = json!("unrelated");
            kernels.push(alias);
        })
        .is_err()
    );
    assert!(
        pack(&|m| {
            m["format"] = json!("sm80-cuda-kernels/v1");
            for entry in m["kernels"].as_array_mut().unwrap() {
                entry["hidden_arguments"] = json!([]);
                if let Some(variants) = entry["variants"].as_array_mut() {
                    for variant in variants {
                        variant["hidden_arguments"] = json!([]);
                    }
                }
            }
        })
        .is_err()
    );

    let (manifest, parallel) = pack(&|_| {}).unwrap();
    assert!(!parallel);
    let load = || {
        load_qsa_kernels(
            &ctx,
            &qsa.0,
            &manifest,
            &mut HashMap::new(),
            &mut HashMap::new(),
        )
    };
    load().unwrap();
    let cubin = qsa.0.join("packed-adjacent.cubin");
    std::fs::write(&cubin, b"changed").unwrap();
    assert!(
        matches!(load(), Err(ExecutorError::KernelHashMismatch(name)) if name == qsa::FULL80_SCORES)
    );
    std::fs::write(&cubin, []).unwrap();
    assert!(
        matches!(load(), Err(ExecutorError::Manifest(message)) if message.contains("empty cubin"))
    );
    std::fs::remove_file(&cubin).unwrap();
    assert!(matches!(load(), Err(ExecutorError::Io { path, .. }) if path == cubin));
}

#[test]
fn native_qsa_full80_drafter_uses_candidate_for_prompt_absorb_only() {
    let stock = opt_in_kernels();
    let footprint = check_full80_drafter(&stock.0, false, false);
    for (score, flat) in [(true, false), (false, true), (true, true)] {
        let trial = opt_in_kernels();
        if score {
            full80_pack(&trial, true);
        }
        if flat {
            flat_attention_pack(&trial);
        }
        assert_eq!(check_full80_drafter(&trial.0, score, flat), footprint);
    }
}

fn check_full80_drafter(pack: &Path, score: bool, flat: bool) -> usize {
    use super::super::mtp::{DraftBatchInput, MtpDrafter, TargetMulti};

    let (_, parallel) = read_qsa_manifest(pack).unwrap();
    let _ctx0 = context();
    let ctx = Context::with_driver(mock::driver(), 1).unwrap();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let directory = kernels();
    let options = ExecutorOptions {
        qsa_kernels: Some(pack.to_owned()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().unwrap();
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let footprint = executor.footprint().allocated();
    assert_eq!(footprint, mock::allocated_bytes());
    executor
        .install_shared_lm_head(donor_lm_head(&ctx, &directory))
        .unwrap();
    let mut drafter = MtpDrafter::new(executor, host)
        .unwrap()
        .into_batched()
        .unwrap();
    let request = drafter.admit().unwrap();
    let multi = vec![0; 80 * HC_WIDTH];
    let prefill = [DraftBatchInput {
        request,
        next_token_ids: &[1; 80],
        target_multi: TargetMulti::Host(&multi),
    }];
    for _ in 0..25 {
        drafter.absorb_prefill_batched(&prefill).unwrap();
    }
    mock::clear_launches();
    drafter.absorb_prefill_batched(&prefill).unwrap();
    drafter.absorb(request, &[1], &multi[..HC_WIDTH]).unwrap();
    drafter
        .absorb_batched(&[DraftBatchInput {
            request,
            next_token_ids: &[1],
            target_multi: TargetMulti::Host(&multi[..HC_WIDTH]),
        }])
        .unwrap();
    let all_launches = mock::launches();
    let attention = attention_launches(all_launches.clone());
    assert_eq!(
        attention
            .iter()
            .map(|launch| launch.name.as_str())
            .collect::<Vec<_>>(),
        [
            attention_symbol(flat),
            attention_symbol(false),
            "qsa_attention_merge_kernel",
            attention_symbol(false),
            "qsa_attention_merge_kernel",
        ],
    );
    let launches: Vec<_> = selector_launches(all_launches)
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    let score_launch = if score {
        ("qsa_prefill_scores4_round2_kernel".to_owned(), [20, 9, 1])
    } else {
        ("qsa_index_scores_kernel".to_owned(), [80, 9, 1])
    };
    let mut expected = vec![
        score_launch,
        ("qsa_select_kernel".to_owned(), [80, 1, 1]),
        ("qsa_index_scores_kernel".to_owned(), [1, 9, 1]),
        ("qsa_select_kernel".to_owned(), [1, 1, 1]),
        ("qsa_index_scores_kernel".to_owned(), [1, 9, 1]),
    ];
    if parallel {
        expected.extend([
            ("_tile_topk".to_owned(), [1, 2, 1]),
            ("_pack_selection".to_owned(), [1, 1, 1]),
        ]);
    } else {
        expected.push(("qsa_select_kernel".to_owned(), [1, 1, 1]));
    }
    assert_eq!(launches, expected);
    footprint
}

fn attention_symbol(flat: bool) -> &'static str {
    if flat {
        "qsa_attention_direct_pages_kernel"
    } else {
        "qsa_attention_kernel"
    }
}

fn attention_launches(launches: Vec<LaunchRecord>) -> Vec<LaunchRecord> {
    launches
        .into_iter()
        .filter(|launch| launch.name.starts_with("qsa_attention"))
        .collect()
}

fn flat_attention_pack(qsa: &Directory) -> Value {
    let path = qsa.0.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let mut flat = entries
        .iter()
        .find(|entry| entry["name"] == "qsa_attention")
        .unwrap()
        .clone();
    let image = b"mock cubin for qsa_attention_direct_pages";
    let cubin = "qsa_attention_direct_pages.cubin";
    std::fs::write(qsa.0.join(cubin), image).unwrap();
    flat["name"] = json!("qsa_attention_direct_pages");
    flat["entry_symbol"] = json!("qsa_attention_direct_pages_kernel");
    flat["cubin"] = json!(cubin);
    flat["sha256"] = json!(digest_hex(sha256(image).as_bytes()));
    flat["shared_memory_bytes"] = json!(40960);
    entries.push(flat);
    std::fs::write(path, manifest.to_string()).unwrap();
    manifest
}

#[test]
fn native_qsa_full80_flat_attention_uses_staged_eager_prefill() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let package = hybrid_package();
    flat_attention_pack(&qsa);
    let options = ExecutorOptions {
        slots: Some(2),
        max_context: Some(16384),
        pipeline_payload: true,
        cuda_graph: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let _slot_zero = executor.acquire().unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    mock::clear_launches();
    let (_, timing) = executor
        .step_generation_prefill_timed(&[decode(request, 80)])
        .unwrap();
    assert!(!timing.graph.replay);
    assert!(mock::captured_launches().is_empty());
    assert!(mock::launches().iter().any(|launch| {
        launch.name == "qsa_attention_direct_pages_kernel" && launch.grid == [80, 2, 1]
    }));
}

fn check_full80_rank1(pack: &Path, score: bool, flat: bool) -> usize {
    let _ctx0 = context();
    let ctx = Context::with_driver(mock::driver(), 1).unwrap();
    let directory = kernels();
    let package = rank1_package();
    let options = ExecutorOptions {
        slots: Some(1),
        max_context: Some(4096),
        final_head: true,
        qsa_kernels: Some(pack.to_owned()),
        ..ExecutorOptions::default()
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let footprint = executor.footprint().allocated();
    assert_eq!(footprint, mock::allocated_bytes());
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    executor.slots[request.slot_index()].position = 2047;
    for _ in 0..2 {
        mock::clear_launches();
        executor.bench_step_prefill(&[decode(request, 80)]).unwrap();
        let launches = mock::launches();
        let attention = attention_launches(launches.clone());
        assert_eq!(attention.len(), 6);
        assert!(
            attention
                .iter()
                .all(|launch| launch.name == attention_symbol(flat))
        );
        let scorer = if score {
            "qsa_prefill_scores4_round2_kernel"
        } else {
            "qsa_index_scores_kernel"
        };
        assert_eq!(
            launches
                .iter()
                .filter(|launch| launch.name == scorer)
                .count(),
            6
        );
        executor.commit(request, 79).unwrap();
    }
    footprint
}

#[test]
fn native_qsa_full80_flat_attention_falls_back_without_a_staged_proof() {
    let ctx = context();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let package = hybrid_package();
    flat_attention_pack(&qsa);
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.step_kind.set(StepKind::GenerationPrefill);
    let unproven = StagedStep {
        tokens: 80,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: false,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    mock::clear_launches();
    executor.launch_qsa(3, 3, unproven, 1).unwrap();
    assert_eq!(
        attention_launches(mock::launches())[0].name,
        attention_symbol(false)
    );

    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    let staged = executor.stage_inputs(&[decode(request, 80)]).unwrap();
    executor.stream.synchronize().unwrap();
    let scratch = executor.qsa.as_mut().unwrap();
    let pages = scratch.max_context / PAGE;
    // Simulate another staging layout. Swapping two interior pages keeps the same endpoints.
    scratch.staged_page_table.as_mut_slice().unwrap().swap(1, 2);
    executor
        .stream
        .copy_from_host_prefix_async(&scratch.staged_page_table, &scratch.page_table, pages)
        .unwrap();
    mock::clear_launches();
    executor.launch_qsa(3, 3, unproven, 1).unwrap();
    executor.stream.synchronize().unwrap();
    let fallback = attention_launches(mock::launches());
    assert_eq!(fallback.len(), 1);
    assert_eq!(fallback[0].name, attention_symbol(false));

    let staged_again = executor.stage_inputs(&[decode(request, 80)]).unwrap();
    assert_eq!(staged.tokens, staged_again.tokens);
    mock::clear_launches();
    executor.launch_qsa(3, 3, staged_again, 1).unwrap();
    executor.stream.synchronize().unwrap();
    let flat = attention_launches(mock::launches());
    assert_eq!(flat.len(), 1);
    assert_eq!(flat[0].name, attention_symbol(true));
    assert_eq!(flat[0].grid, fallback[0].grid);
    assert_eq!(flat[0].block, fallback[0].block);
    assert_eq!(flat[0].shared_memory_bytes, fallback[0].shared_memory_bytes);

    let public = qsa::plan(&QsaStep {
        tokens: 80,
        requests: 1,
        max_context: 4096,
        max_position: 79,
        splits: 1,
        prefill: true,
        cuda_graph: true,
    })
    .unwrap();
    assert!(public.iter().any(|op| matches!(
        op,
        qsa::Op::Launch {
            kernel: "qsa_attention",
            ..
        }
    )));
    assert!(!public.iter().any(|op| matches!(
        op,
        qsa::Op::Launch {
            kernel: qsa::FULL80_ATTENTION,
            ..
        }
    )));
}

#[test]
fn native_qsa_full80_flat_attention_loader_rejects_wrong_abi_and_artifacts() {
    let ctx = context();
    let qsa = qsa_kernels();
    let valid = flat_attention_pack(&qsa);
    let path = qsa.0.join("manifest.json");
    let pack = |edit: &dyn Fn(&mut Value)| {
        let mut manifest = valid.clone();
        edit(&mut manifest);
        std::fs::write(&path, manifest.to_string()).unwrap();
        read_qsa_manifest(&qsa.0)
    };
    for (field, value) in [
        ("entry_symbol", json!("qsa_attention_kernel")),
        ("arguments", json!([])),
        ("hidden_arguments", json!([])),
        ("grid", json!("(M, 2, N)")),
        ("num_warps", json!(8)),
        ("num_stages", json!(3)),
        ("shared_memory_bytes", json!(20480)),
        ("cubin", json!("qsa_attention.cubin")),
    ] {
        assert!(
            pack(&|m| m["kernels"][8][field] = value.clone()).is_err(),
            "{field}"
        );
    }
    for (field, value) in [
        ("DIRECT", json!(1)),
        ("DIRECT", json!(false)),
        ("PAGE", json!(32)),
        ("SEL_STRIDE", json!(2048)),
    ] {
        assert!(
            pack(&|m| m["kernels"][8]["constexprs"][field] = value.clone()).is_err(),
            "{field}"
        );
    }
    assert!(pack(&|m| m["kernels"][8]["hidden_arguments"][1]["bytes"] = json!(8)).is_err());
    assert!(pack(&|m| m["kernels"][8]["hidden_arguments"][1]["type"] = json!("*i32")).is_err());
    assert!(
        pack(&|m| {
            let kernels = m["kernels"].as_array_mut().unwrap();
            let mut alias = kernels[8].clone();
            alias["name"] = json!("unrelated");
            kernels.push(alias);
        })
        .is_err()
    );
    let (manifest, parallel) = pack(&|_| {}).unwrap();
    assert!(!parallel);
    let load = || {
        load_qsa_kernels(
            &ctx,
            &qsa.0,
            &manifest,
            &mut HashMap::new(),
            &mut HashMap::new(),
        )
    };
    load().unwrap();
    let cubin = qsa.0.join("qsa_attention_direct_pages.cubin");
    std::fs::write(&cubin, b"changed").unwrap();
    assert!(
        matches!(load(), Err(ExecutorError::KernelHashMismatch(name)) if name == qsa::FULL80_ATTENTION)
    );
    std::fs::write(&cubin, []).unwrap();
    assert!(
        matches!(load(), Err(ExecutorError::Manifest(message)) if message.contains("empty cubin"))
    );
    std::fs::remove_file(&cubin).unwrap();
    assert!(matches!(load(), Err(ExecutorError::Io { path, .. }) if path == cubin));
}

fn decode_fast_pack(qsa: &Directory) -> Value {
    let mut manifest = flat_attention_pack(qsa);
    let path = qsa.0.join("manifest.json");
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let score_base = entries
        .iter()
        .find(|entry| entry["name"] == "qsa_index_scores")
        .unwrap()
        .clone();
    let split_base = entries
        .iter()
        .find(|entry| entry["name"] == "qsa_attention_split")
        .unwrap()
        .clone();

    let mut scores5 = score_base.clone();
    let img5 = b"mock cubin for qsa_decode_scores5_direct";
    std::fs::write(qsa.0.join("qsa_decode_scores5_direct.cubin"), img5).unwrap();
    scores5["name"] = json!("qsa_decode_scores5_direct");
    scores5["entry_symbol"] = json!("qsa_decode_scores5_direct_kernel");
    scores5["cubin"] = json!("qsa_decode_scores5_direct.cubin");
    scores5["sha256"] = json!(digest_hex(sha256(img5).as_bytes()));
    scores5["grid"] = json!("(B, cdiv(N, 64), 1)");
    scores5["shared_memory_bytes"] = json!(24576);
    scores5["constexprs"]["HEADS_PAD"] = json!(32);
    entries.push(scores5);

    let mut scores1 = score_base;
    let img1 = b"mock cubin for qsa_index_scores_direct";
    std::fs::write(qsa.0.join("qsa_index_scores_direct.cubin"), img1).unwrap();
    scores1["name"] = json!("qsa_index_scores_direct");
    scores1["entry_symbol"] = json!("qsa_index_scores_direct_kernel");
    scores1["cubin"] = json!("qsa_index_scores_direct.cubin");
    scores1["sha256"] = json!(digest_hex(sha256(img1).as_bytes()));
    scores1["grid"] = json!("(M, cdiv(N, 64), 1)");
    scores1["shared_memory_bytes"] = json!(20480);
    entries.push(scores1);

    let mut split_direct = split_base;
    let img_split = b"mock cubin for qsa_attention_split_direct";
    std::fs::write(qsa.0.join("qsa_attention_split_direct.cubin"), img_split).unwrap();
    split_direct["name"] = json!("qsa_attention_split_direct");
    split_direct["entry_symbol"] = json!("qsa_attention_split_direct_kernel");
    split_direct["cubin"] = json!("qsa_attention_split_direct.cubin");
    split_direct["sha256"] = json!(digest_hex(sha256(img_split).as_bytes()));
    split_direct["shared_memory_bytes"] = json!(40960);
    split_direct["constexprs"]["DIRECT"] = json!(false);
    entries.push(split_direct);

    std::fs::write(path, manifest.to_string()).unwrap();
    manifest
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
    let missing_err = load_range(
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let reqs: Vec<Request> = (0..8).map(|_| executor.acquire().unwrap()).collect();
    for &req in &reqs {
        executor.initialize_fresh(req).unwrap();
        executor.slots[req.slot_index()].position = 4095;
    }

    // c1 (1x5): packed-5 direct scorer with bucketed grid (1, 64, 1) instead of (5, 256, 1)
    // and split-13 direct attention (matching baseline splits for bit-exactness),
    // captured and replayed in a CUDA graph!
    mock::clear_launches();
    executor.step(&[decode(reqs[0], 5)]).unwrap();
    let c1_launches = mock::launches();
    assert!(
        c1_launches
            .iter()
            .any(|l| { l.name == "qsa_decode_scores5_direct_kernel" && l.grid == [1, 64, 1] })
    );
    assert!(
        c1_launches
            .iter()
            .any(|l| { l.name == "qsa_attention_split_direct_kernel" && l.grid == [5, 2, 13] })
    );
    executor.commit(reqs[0], 4).unwrap();
    mock::clear_calls();
    executor.step(&[decode(reqs[0], 5)]).unwrap();
    assert!(mock::calls().contains(&Operation::GraphLaunch));
    executor.commit(reqs[0], 4).unwrap();

    // c8 (8x5): packed-5 direct scorer with grid (8, 64, 1) and direct 2-split attention.
    let batch8: Vec<_> = reqs.iter().map(|&r| decode(r, 5)).collect();
    mock::clear_launches();
    executor.step(&batch8).unwrap();
    let c8_launches = mock::launches();
    assert!(
        c8_launches
            .iter()
            .any(|l| { l.name == "qsa_decode_scores5_direct_kernel" && l.grid == [8, 64, 1] })
    );
    assert!(
        c8_launches
            .iter()
            .any(|l| { l.name == "qsa_attention_split_direct_kernel" && l.grid == [40, 2, 2] })
    );
    for &r in &reqs {
        executor.commit(r, 4).unwrap();
    }

    // 1x1 decode: single-row direct scorer.
    mock::clear_launches();
    executor.step(&[decode(reqs[0], 1)]).unwrap();
    let c1_single = mock::launches();
    assert!(
        c1_single
            .iter()
            .any(|l| { l.name == "qsa_index_scores_direct_kernel" && l.grid == [1, 64, 1] })
    );
    executor.commit(reqs[0], 0).unwrap();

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
fn qsa_decode_fast_loader_rejects_wrong_abi_stage_and_corrupt_cubins() {
    let ctx = context();
    let (directory, table) = (kernels(), ple_directory());
    let package = hybrid_package();
    let load_with = |qsa_dir: &Directory| {
        load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                qsa_decode_fast: true,
                ..hybrid_options(&package, &table, qsa_dir)
            },
        )
    };

    // Wrong num_stages on qsa_decode_scores5_direct must be rejected by strict manifest check.
    {
        let qsa_dir = qsa_kernels();
        let mut manifest = decode_fast_pack(&qsa_dir);
        let entry = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "qsa_decode_scores5_direct")
            .unwrap();
        entry["num_stages"] = json!(3);
        std::fs::write(qsa_dir.0.join("manifest.json"), manifest.to_string()).unwrap();
        assert!(load_with(&qsa_dir).is_err());
    }

    // Wrong HEADS_PAD constexpr on qsa_decode_scores5_direct must be rejected.
    {
        let qsa_dir = qsa_kernels();
        let mut manifest = decode_fast_pack(&qsa_dir);
        let entry = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "qsa_decode_scores5_direct")
            .unwrap();
        entry["constexprs"]["HEADS_PAD"] = json!(16);
        std::fs::write(qsa_dir.0.join("manifest.json"), manifest.to_string()).unwrap();
        assert!(load_with(&qsa_dir).is_err());
    }

    // Wrong DIRECT flag on qsa_attention_split_direct must be rejected.
    {
        let qsa_dir = qsa_kernels();
        let mut manifest = decode_fast_pack(&qsa_dir);
        let entry = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "qsa_attention_split_direct")
            .unwrap();
        entry["constexprs"]["DIRECT"] = json!(true);
        std::fs::write(qsa_dir.0.join("manifest.json"), manifest.to_string()).unwrap();
        assert!(load_with(&qsa_dir).is_err());
    }

    // Corrupted cubin hash on qsa_index_scores_direct must be rejected.
    {
        let qsa_dir = qsa_kernels();
        decode_fast_pack(&qsa_dir);
        std::fs::write(qsa_dir.0.join("qsa_index_scores_direct.cubin"), b"corrupt").unwrap();
        assert!(load_with(&qsa_dir).is_err());
    }

    // Empty cubin on qsa_attention_split_direct must be rejected even with matching hash.
    {
        let qsa_dir = qsa_kernels();
        let mut manifest = decode_fast_pack(&qsa_dir);
        std::fs::write(qsa_dir.0.join("qsa_attention_split_direct.cubin"), b"").unwrap();
        let entry = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "qsa_attention_split_direct")
            .unwrap();
        entry["sha256"] = json!(digest_hex(sha256(b"").as_bytes()));
        std::fs::write(qsa_dir.0.join("manifest.json"), manifest.to_string()).unwrap();
        assert!(load_with(&qsa_dir).is_err());
    }
}

fn qsa_cuda_kernels() -> Directory {
    let dir = Directory::new();
    let cubin = b"fake-qsa-cuda-select-cubin";
    let hash = digest_hex(sha256(cubin).as_bytes());
    std::fs::write(dir.0.join("qsa_select_hist.cubin"), cubin).unwrap();
    let manifest = json!({
        "format": "sm80-cuda-kernels/v1",
        "target": { "backend": "cuda", "architecture": 80, "warp_size": 32 },
        "kernels": [{
            "name": "qsa_select_hist_cuda",
            "entry_symbol": "qsa_select_hist_cuda",
            "cubin": "qsa_select_hist.cubin",
            "sha256": hash,
            "num_warps": 16,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "hidden_arguments": [],
            "grid": "(M, 1, 1)",
            "constexprs": { "BLOCK_TOPK": 512, "RATIO": 4, "SEL_STRIDE": 2052 },
            "arguments": [
                { "name": "scores_ptr", "type": "*fp32" },
                { "name": "scores_stride", "type": "i32" },
                { "name": "positions_ptr", "type": "*i32" },
                { "name": "selection_ptr", "type": "*i32" }
            ]
        }]
    });
    std::fs::write(dir.0.join("manifest.json"), manifest.to_string()).unwrap();
    dir
}

#[test]
fn qsa_cuda_select_replaces_stock_and_parallel_selectors_with_single_launch() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let qsa_cuda_dir = qsa_cuda_kernels();

    // Tampered cubin hash must be rejected on load.
    let bad_dir = qsa_cuda_kernels();
    std::fs::write(bad_dir.0.join("qsa_select_hist.cubin"), b"tampered").unwrap();
    assert!(matches!(
        super::qsa_cuda::QsaCudaBackend::load(&ctx, &bad_dir.0),
        Err(ExecutorError::KernelHashMismatch(_))
    ));

    let options = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let req = executor.acquire().unwrap();
    executor.initialize_fresh(req).unwrap();
    executor.slots[req.slot_index()].position = 20_000;

    // Decode step: launches single qsa_select_hist_cuda instead of 6-launch parallel tree.
    mock::clear_launches();
    executor.step(&[decode(req, 5)]).unwrap();
    let decode_launches = mock::launches();
    assert!(decode_launches.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [5, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(decode_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_select_kernel" | "_tile_topk" | "_join_runs" | "_pack_selection"
    )));
    executor.commit(req, 4).unwrap();

    // Prefill step (M=80): launches single qsa_select_hist_cuda with grid [80, 1, 1].
    mock::clear_launches();
    executor
        .step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    let prefill_launches = mock::launches();
    assert!(prefill_launches.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [80, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(
        prefill_launches
            .iter()
            .all(|l| l.name != "qsa_select_kernel")
    );
}

#[test]
fn qsa_prefill_fast_default_off_validation_and_prefill_dispatch() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let prefill_pack = Directory::new();
    super::qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);

    // 1. Flag validation: --qsa-prefill-cuda-kernels without --qsa-prefill-fast is rejected.
    let bad_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        qsa_prefill_fast: false,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_opts)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-prefill-fast")),
        "{err}"
    );

    // 2. Default OFF leaves prefill on stock Triton qsa_attention / qsa_attention_direct_pages.
    let off_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!off_opts.qsa_prefill_fast);
    let mut off_exec = load_range(&ctx, &package, &directory, &off_opts).unwrap();
    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    off_exec.slots[req_off.slot_index()].position = 4096;
    mock::clear_launches();
    off_exec
        .step_generation_prefill_timed(&[decode(req_off, 80)])
        .unwrap();
    let off_launches = mock::launches();
    assert!(off_launches.iter().any(|l| matches!(
        l.name.as_str(),
        "qsa_attention_kernel" | "qsa_attention_direct_pages_kernel"
    )));
    assert!(off_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_direct_cuda"
            | "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
    )));

    // 3. Opt-in ON dispatches direct on short context, split+merge on deep context,
    //    covers small prefill chunks (M=16) without double-launching Triton merge,
    //    and leaves decode untouched.
    let on_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_prefill_fast: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    // 3a. Short prefill (position 0..79 -> max_position=79, 3 tiles <= 4): single-split direct CUDA.
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    let short_launches = mock::launches();
    let direct = short_launches
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_direct_cuda")
        .expect("short prefill must launch qsa_prefill_attn_direct_cuda");
    assert_eq!(direct.grid, [80, 2, 1]);
    assert_eq!(direct.block, [128, 1, 1]);
    assert_eq!(direct.arguments[11], 1); // num_splits == 1
    assert_eq!(direct.arguments[13], 1); // direct_pages == 1
    assert!(short_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
            | "qsa_attention_kernel"
            | "qsa_attention_direct_pages_kernel"
            | "qsa_attention_merge_kernel"
    )));
    exec.commit(req, 79).unwrap();

    // 3b. Deep prefill M=80 (position=4096 -> 65 tiles): wave-balanced split + CUDA merge.
    exec.slots[req.slot_index()].position = 4096;
    let sm_count = ctx.multi_processor_count().unwrap().max(1) as u32;
    let expected_s80 = super::qsa_prefill_cuda::prefill_splits(80, 4096 + 80, sm_count);
    assert!(expected_s80 > 1);
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    let deep80 = mock::launches();
    let split80 = deep80
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("deep M=80 prefill must launch qsa_prefill_attn_split_cuda");
    let merge80 = deep80
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_merge_cuda")
        .expect("deep M=80 prefill must launch qsa_prefill_attn_merge_cuda");
    assert_eq!(split80.grid, [80, expected_s80, 2]);
    assert_eq!(split80.block, [128, 1, 1]);
    assert_eq!(split80.arguments[11], u64::from(expected_s80));
    assert_eq!(split80.arguments[13], 1);
    assert_eq!(merge80.grid, [80, 6, 1]);
    assert_eq!(merge80.block, [128, 1, 1]);
    assert_eq!(merge80.arguments[4], u64::from(expected_s80));
    assert!(deep80.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_attention_kernel" | "qsa_attention_direct_pages_kernel" | "qsa_attention_merge_kernel"
    )));
    exec.commit(req, 79).unwrap();

    // 3c. Deep prefill M=16 (default_splits > 1, so planner emits split+merge):
    //     must intercept split AND skip Triton qsa_attention_merge_kernel.
    let expected_s16 = super::qsa_prefill_cuda::prefill_splits(16, 4096 + 80 + 16, sm_count);
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(req, 16)])
        .unwrap();
    let deep16 = mock::launches();
    let split16 = deep16
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("deep M=16 prefill must launch qsa_prefill_attn_split_cuda");
    let merge16 = deep16
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_merge_cuda")
        .expect("deep M=16 prefill must launch qsa_prefill_attn_merge_cuda");
    assert_eq!(split16.grid, [16, expected_s16, 2]);
    assert_eq!(merge16.grid, [16, 6, 1]);
    assert_eq!(
        deep16
            .iter()
            .filter(|l| l.name == "qsa_attention_merge_kernel")
            .count(),
        0
    );
    exec.commit(req, 15).unwrap();

    // 3d. Decode step (M=5) stays on Triton attention, never invoking prefill CUDA kernels.
    mock::clear_launches();
    exec.step(&[decode(req, 5)]).unwrap();
    let decode_launches = mock::launches();
    assert!(decode_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_direct_cuda"
            | "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
    )));
    assert!(
        decode_launches
            .iter()
            .any(|l| l.name == "qsa_attention_kernel")
    );

    // 4. Sibling directory discovery (`DIR/../qsa_prefill_cuda`) when path is omitted.
    let parent = Directory::new();
    let child_kernels = parent.0.join("layer0");
    std::fs::create_dir_all(&child_kernels).unwrap();
    for entry in std::fs::read_dir(&directory.0).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), child_kernels.join(entry.file_name())).unwrap();
    }
    super::qsa_prefill_cuda::write_mock_pack(&parent.0.join("qsa_prefill_cuda"));
    let sibling_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        qsa_prefill_fast: true,
        qsa_prefill_cuda_kernels: None,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let sibling_exec =
        load_range(&ctx, &package, &Directory(child_kernels), &sibling_opts).unwrap();
    assert!(sibling_exec.qsa_prefill_cuda.is_some());
}

#[test]
fn qsa_scores_cuda_default_off_validation_dispatch_and_decode_invariance() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let scores_pack = Directory::new();
    super::qsa_scores_cuda::write_mock_pack(&scores_pack.0);

    // 1. Flag validation: --qsa-scores-cuda-kernels without --qsa-scores-cuda is rejected.
    let bad_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        qsa_scores_cuda: false,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_opts)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-scores-cuda")),
        "{err}"
    );

    // 2. Default OFF leaves prefill on stock Triton scorer and loads no qsa_scores_cuda cubin.
    let off_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!off_opts.qsa_scores_cuda);
    let mut off_exec = load_range(&ctx, &package, &directory, &off_opts).unwrap();
    assert!(off_exec.qsa_scores_cuda.is_none());
    let off_footprint = off_exec.footprint.clone();
    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    off_exec.slots[req_off.slot_index()].position = 4096;
    mock::clear_launches();
    off_exec
        .step_generation_prefill_timed(&[decode(req_off, 80)])
        .unwrap();
    let off_launches = mock::launches();
    assert!(off_launches.iter().any(|l| matches!(
        l.name.as_str(),
        "qsa_index_scores_kernel"
            | "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_direct_kernel"
    )));
    assert!(off_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_m16_cuda" | "qsa_index_scores_m32_cuda"
    )));

    // 3. Opt-in ON with M=80: zero extra VRAM, intercepts prefill scorer with direct_pages=1
    //    and direct_pages=0, and keeps decode invariant (never launches CUDA prefill scorer).
    let on_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    assert!(exec.qsa_scores_cuda.is_some());
    assert_eq!(
        exec.footprint, off_footprint,
        "--qsa-scores-cuda must allocate zero extra VRAM"
    );
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();
    exec.slots[req.slot_index()].position = 4096;

    // 3a. Prefill M=80 with contiguous pages (direct_pages = 1).
    let max_pos_80 = 4096 + 80;
    let vis_80 = super::qsa::visible_blocks(max_pos_80);
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    let launches_80 = mock::launches();
    let score_80 = launches_80
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=80 deep prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(score_80.grid, [80u32.div_ceil(16), vis_80.div_ceil(64), 1]);
    assert_eq!(score_80.block, [128, 1, 1]);
    assert_eq!(score_80.shared_memory_bytes, 0);
    assert_eq!(score_80.arguments[3], (65_536 / PAGE) as u64);
    assert_eq!(score_80.arguments[7], (65_536 / COMPRESS_RATIO) as u64);
    assert_eq!(score_80.arguments[8], 80);
    assert_eq!(score_80.arguments[9], 1); // direct_pages == 1
    assert!(launches_80.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_kernel"
            | "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_direct_kernel"
    )));

    // 3b. Prefill M=80 with non-contiguous pages (direct_pages = 0) via launch_qsa.
    exec.step_kind.set(StepKind::GenerationPrefill);
    let noncontig_80 = StagedStep {
        tokens: 80,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: false,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    mock::clear_launches();
    exec.launch_qsa(3, 3, noncontig_80, 1).unwrap();
    exec.step_kind.set(StepKind::Reference);
    let launches_80_dp0 = mock::launches();
    let score_80_dp0 = launches_80_dp0
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=80 direct_pages=0 prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(score_80_dp0.grid, [5, vis_80.div_ceil(64), 1]);
    assert_eq!(score_80_dp0.arguments[8], 80);
    assert_eq!(score_80_dp0.arguments[9], 0); // direct_pages == 0

    exec.commit(req, 79).unwrap();

    // 3c. Decode step (M=5) stays on Triton decode scorer, never invoking qsa_index_scores_m16_cuda.
    mock::clear_launches();
    exec.step(&[decode(req, 5)]).unwrap();
    let decode_launches = mock::launches();
    assert!(decode_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_m16_cuda" | "qsa_index_scores_m32_cuda"
    )));
    assert!(
        decode_launches
            .iter()
            .any(|l| l.name == "qsa_index_scores_kernel")
    );
    exec.commit(req, 4).unwrap();
    mock::clear_launches();
    exec.step_generation_timed(&[decode(req, 5)]).unwrap();
    let gen_decode_launches = mock::launches();
    assert!(gen_decode_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_m16_cuda" | "qsa_index_scores_m32_cuda"
    )));
    assert!(
        gen_decode_launches
            .iter()
            .any(|l| l.name == "qsa_index_scores_kernel")
    );

    // 4. Large prefill chunk M=256 (max_step_tokens = Some(256)) with direct_pages=1 and 0.
    let opts_256 = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        max_step_tokens: Some(256),
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec_256 = load_range(&ctx, &package, &directory, &opts_256).unwrap();
    let req_256 = exec_256.acquire().unwrap();
    exec_256.initialize_fresh(req_256).unwrap();
    exec_256.slots[req_256.slot_index()].position = 4096;
    let max_pos_256 = 4096 + 256;
    let vis_256 = super::qsa::visible_blocks(max_pos_256);

    mock::clear_launches();
    exec_256
        .step_generation_prefill_timed(&[decode(req_256, 256)])
        .unwrap();
    let launches_256 = mock::launches();
    let score_256 = launches_256
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=256 deep prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(
        score_256.grid,
        [256u32.div_ceil(16), vis_256.div_ceil(64), 1]
    );
    assert_eq!(score_256.block, [128, 1, 1]);
    assert_eq!(score_256.arguments[8], 256);
    assert_eq!(score_256.arguments[9], 1); // direct_pages == 1

    exec_256.step_kind.set(StepKind::GenerationPrefill);
    let noncontig_256 = StagedStep {
        tokens: 256,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: false,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    mock::clear_launches();
    exec_256.launch_qsa(3, 3, noncontig_256, 1).unwrap();
    exec_256.step_kind.set(StepKind::Reference);
    let score_256_dp0 = mock::launches()
        .into_iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=256 direct_pages=0 prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(score_256_dp0.grid, [16, vis_256.div_ceil(64), 1]);
    assert_eq!(score_256_dp0.arguments[8], 256);
    assert_eq!(score_256_dp0.arguments[9], 0); // direct_pages == 0

    // 5. GDN-only range does not load qsa_scores_cuda (zero overhead, no pack required).
    let gdn_only_opts = ExecutorOptions {
        layers: Some((0, 0)),
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: Some(PathBuf::from("/nonexistent/qsa_scores_cuda")),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let gdn_exec = load_range(&ctx, &package, &directory, &gdn_only_opts).unwrap();
    assert!(gdn_exec.qsa_scores_cuda.is_none());

    // 6. Sibling directory discovery (`DIR/../qsa_scores_cuda`) when path is omitted.
    let parent = Directory::new();
    let child_kernels = parent.0.join("layer0");
    std::fs::create_dir_all(&child_kernels).unwrap();
    for entry in std::fs::read_dir(&directory.0).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), child_kernels.join(entry.file_name())).unwrap();
    }
    super::qsa_scores_cuda::write_mock_pack(&parent.0.join("qsa_scores_cuda"));
    let sibling_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: None,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let sibling_exec =
        load_range(&ctx, &package, &Directory(child_kernels), &sibling_opts).unwrap();
    assert!(sibling_exec.qsa_scores_cuda.is_some());
}

#[test]
fn qsa_scores_cuda_with_decode_fast_and_full80_pack_keeps_graphed_decode_fast_unaffected() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    decode_fast_pack(&qsa_dir);
    full80_pack(&qsa_dir, false);
    let package = hybrid_package();
    let scores_pack = Directory::new();
    super::qsa_scores_cuda::write_mock_pack(&scores_pack.0);

    let options = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_fast: true,
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec = load_range(&ctx, &package, &directory, &options).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();
    exec.slots[req.slot_index()].position = 4096;

    // 1. M=80 prefill (otherwise eligible for qsa_index_scores_full80 and qsa_index_scores_direct):
    //    must dispatch qsa_index_scores_m16_cuda only.
    let vis_80 = super::qsa::visible_blocks(4096 + 80);
    mock::clear_launches();
    let (_, timing_80) = exec
        .step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    assert!(!timing_80.graph.replay);
    let prefill_80 = mock::launches();
    let score_80 = prefill_80
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=80 prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(score_80.grid, [80u32.div_ceil(16), vis_80.div_ceil(64), 1]);
    assert_eq!(score_80.arguments[8], 80);
    assert_eq!(score_80.arguments[9], 1);
    assert!(prefill_80.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_direct_kernel"
            | "qsa_decode_scores5_direct_kernel"
            | "qsa_index_scores_kernel"
    )));
    exec.commit(req, 79).unwrap();

    // 2. M=32 prefill (otherwise eligible for qsa_index_scores_direct under --qsa-decode-fast):
    //    must also dispatch qsa_index_scores_m16_cuda.
    let vis_32 = super::qsa::visible_blocks(4096 + 80 + 32);
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(req, 32)])
        .unwrap();
    let prefill_32 = mock::launches();
    let score_32 = prefill_32
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=32 prefill must launch qsa_index_scores_m16_cuda");
    assert_eq!(score_32.grid, [32u32.div_ceil(16), vis_32.div_ceil(64), 1]);
    assert_eq!(score_32.arguments[8], 32);
    assert_eq!(score_32.arguments[9], 1);
    assert!(prefill_32.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_direct_kernel"
            | "qsa_decode_scores5_direct_kernel"
            | "qsa_index_scores_kernel"
    )));
    exec.commit(req, 31).unwrap();

    // 3. Graphed 1x5 decode: captures and replays decode-fast packed-5 direct scorer and
    //    direct split-K attention unaffected, never dispatching CUDA prefill scorer.
    mock::clear_launches();
    mock::clear_calls();
    mock::clear_graph_launches();
    let (_, cap5_timing) = exec.step_generation_timed(&[decode(req, 5)]).unwrap();
    assert!(!cap5_timing.graph.replay);
    let captured_5 = mock::captured_launches();
    assert!(
        captured_5
            .iter()
            .any(|l| { l.name == "qsa_decode_scores5_direct_kernel" && l.grid == [1, 64, 1] })
    );
    assert!(
        captured_5
            .iter()
            .any(|l| { l.name == "qsa_attention_split_direct_kernel" && l.grid == [5, 2, 13] })
    );
    assert!(captured_5.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_m16_cuda"
            | "qsa_index_scores_m32_cuda"
            | "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_kernel"
    )));
    exec.commit(req, 4).unwrap();

    mock::clear_launches();
    mock::clear_calls();
    mock::clear_graph_launches();
    let (_, rep5_timing) = exec.step_generation_timed(&[decode(req, 5)]).unwrap();
    assert!(rep5_timing.graph.replay);
    assert_eq!(mock::graph_launch_count(), 1);
    assert!(mock::calls().contains(&Operation::GraphLaunch));
    assert!(mock::launches().iter().all(|l| !l.name.starts_with("qsa_")));
    exec.commit(req, 4).unwrap();

    // 4. Graphed 1x1 decode: captures and replays single-row direct scorer unaffected.
    mock::clear_launches();
    mock::clear_calls();
    mock::clear_graph_launches();
    let (_, cap1_timing) = exec.step_generation_timed(&[decode(req, 1)]).unwrap();
    assert!(!cap1_timing.graph.replay);
    let captured_1 = mock::captured_launches();
    assert!(
        captured_1
            .iter()
            .any(|l| { l.name == "qsa_index_scores_direct_kernel" && l.grid == [1, 64, 1] })
    );
    assert!(captured_1.iter().any(|l| {
        l.name == "qsa_attention_split_direct_kernel" && l.grid[0] == 1 && l.grid[1] == 2
    }));
    assert!(captured_1.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_m16_cuda"
            | "qsa_index_scores_m32_cuda"
            | "qsa_prefill_scores4_round2_kernel"
            | "qsa_index_scores_kernel"
    )));
    exec.commit(req, 0).unwrap();

    mock::clear_launches();
    mock::clear_calls();
    mock::clear_graph_launches();
    let (_, rep1_timing) = exec.step_generation_timed(&[decode(req, 1)]).unwrap();
    assert!(rep1_timing.graph.replay);
    assert_eq!(mock::graph_launch_count(), 1);
    assert!(mock::calls().contains(&Operation::GraphLaunch));
    assert!(mock::launches().iter().all(|l| !l.name.starts_with("qsa_")));
}

#[test]
fn qsa_decode_cuda_default_off_validation_zero_vram_and_dispatch() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let prefill_pack = Directory::new();
    super::qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);

    // 1. Strict flag validation.
    let bad_kernels = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        qsa_prefill_fast: false,
        qsa_decode_cuda: false,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_kernels)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            ExecutorError::Manifest(ref msg)
                if msg.contains("--qsa-prefill-fast") && msg.contains("--qsa-decode-cuda")
        ),
        "{err}"
    );

    let bad_splits_off = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        qsa_decode_cuda: false,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Auto),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_splits_off)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-decode-cuda")),
        "{err}"
    );

    let bad_splits_val = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        qsa_decode_cuda: true,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(3)),
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_splits_val)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-decode-cuda-splits")),
        "{err}"
    );

    // 2. Default OFF baseline + VRAM footprint capture.
    let off_opts = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!off_opts.qsa_decode_cuda);
    assert!(off_opts.qsa_decode_cuda_splits.is_none());
    let mut off_exec = load_range(&ctx, &package, &directory, &off_opts).unwrap();
    let baseline_fp = off_exec.footprint().clone();
    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    off_exec.slots[req_off.slot_index()].position = 4096;
    mock::clear_launches();
    off_exec.step(&[decode(req_off, 5)]).unwrap();
    let off_launches = mock::launches();
    assert!(off_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_direct_cuda"
            | "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
    )));

    // 3. Opt-in ON (`--qsa-decode-cuda` only, default `auto` splits): zero extra VRAM,
    //    split+merge on decode M=5/20/40, skips Triton merge, leaves prefill untouched.
    let on_opts = ExecutorOptions {
        slots: Some(8),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_decode_cuda: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    assert_eq!(exec.footprint(), &baseline_fp, "zero extra VRAM allocation");
    let sm_count = ctx.multi_processor_count().unwrap().max(1) as u32;
    let reqs: Vec<_> = (0..8)
        .map(|_| {
            let req = exec.acquire().unwrap();
            exec.initialize_fresh(req).unwrap();
            exec.slots[req.slot_index()].position = 4096;
            req
        })
        .collect();

    // 3a. Decode M=5 -> auto splits = 16; M=20 -> 4; M=40 -> 4.
    for &(count, m) in &[(1usize, 5u32), (4, 20), (8, 40)] {
        let expected_s = super::qsa_prefill_cuda::decode_splits(m, sm_count);
        assert!(expected_s >= 2);
        let batch: Vec<_> = reqs[..count].iter().map(|&r| decode(r, 5)).collect();
        mock::clear_launches();
        exec.step(&batch).unwrap();
        let launches = mock::launches();
        let split = launches
            .iter()
            .find(|l| l.name == "qsa_prefill_attn_split_cuda")
            .expect("decode must launch qsa_prefill_attn_split_cuda");
        let merge = launches
            .iter()
            .find(|l| l.name == "qsa_prefill_attn_merge_cuda")
            .expect("decode must launch qsa_prefill_attn_merge_cuda");
        assert_eq!(split.grid, [m, expected_s, 2]);
        assert_eq!(split.block, [128, 1, 1]);
        assert_eq!(split.arguments[11], u64::from(expected_s));
        assert_eq!(split.arguments[13], 1); // direct_pages == 1
        assert_eq!(merge.grid, [m, 6, 1]);
        assert_eq!(merge.block, [128, 1, 1]);
        assert_eq!(merge.arguments[4], u64::from(expected_s));
        assert!(launches.iter().all(|l| !matches!(
            l.name.as_str(),
            "qsa_prefill_attn_direct_cuda"
                | "qsa_attention_kernel"
                | "qsa_attention_direct_pages_kernel"
                | "qsa_attention_split_direct_kernel"
                | "qsa_attention_merge_kernel"
        )));
        let commits: Vec<_> = reqs[..count].iter().map(|&r| (r, 4)).collect();
        exec.commit_many(&commits).unwrap();
    }

    // 3b. Short-context gating (< DECODE_CUDA_MIN_POS = 4096): even with --qsa-decode-cuda
    //     and --qsa-decode-fast both ON, max_position < 4096 stays 100% on Triton decode-fast,
    //     and exact boundary max_position == 4096 switches to CUDA decode split+merge.
    let qsa_fast = qsa_kernels();
    decode_fast_pack(&qsa_fast);
    let fast_gate_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_decode_fast: true,
        qsa_decode_cuda: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_fast)
    };
    let mut gate_exec = load_range(&ctx, &package, &directory, &fast_gate_opts).unwrap();
    let req_g = gate_exec.acquire().unwrap();
    gate_exec.initialize_fresh(req_g).unwrap();

    // pos=0 -> max_position=5 (< 4096); pos=4090 -> max_position=4095 (< 4096).
    for &pos in &[0i64, 4090] {
        gate_exec.slots[req_g.slot_index()].position = pos;
        mock::clear_launches();
        gate_exec.step(&[decode(req_g, 5)]).unwrap();
        let launches = mock::launches();
        assert!(
            launches.iter().all(|l| !matches!(
                l.name.as_str(),
                "qsa_prefill_attn_direct_cuda"
                    | "qsa_prefill_attn_split_cuda"
                    | "qsa_prefill_attn_merge_cuda"
            )),
            "pos={pos} (max_position < 4096) must stay on Triton decode-fast"
        );
        if pos == 4090 {
            assert!(
                launches
                    .iter()
                    .any(|l| l.name == "qsa_attention_split_direct_kernel"),
                "pos=4090 (max_position=4095) must launch Triton qsa_attention_split_direct_kernel"
            );
            assert!(
                launches
                    .iter()
                    .any(|l| l.name == "qsa_attention_merge_kernel"),
                "pos=4090 (max_position=4095) must launch Triton qsa_attention_merge_kernel"
            );
        }
        gate_exec.commit(req_g, 4).unwrap();
    }

    // Exact boundary: pos=4091 with 5 tokens -> positions 4092..=4096 -> max_position=4096 (>= DECODE_CUDA_MIN_POS).
    gate_exec.slots[req_g.slot_index()].position = 4091;
    mock::clear_launches();
    gate_exec.step(&[decode(req_g, 5)]).unwrap();
    let at_gate = mock::launches();
    assert!(
        at_gate
            .iter()
            .any(|l| l.name == "qsa_prefill_attn_split_cuda"),
        "max_position=4096 must launch qsa_prefill_attn_split_cuda"
    );
    assert!(
        at_gate
            .iter()
            .any(|l| l.name == "qsa_prefill_attn_merge_cuda"),
        "max_position=4096 must launch qsa_prefill_attn_merge_cuda"
    );
    assert!(at_gate.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_attention_kernel"
            | "qsa_attention_direct_pages_kernel"
            | "qsa_attention_split_direct_kernel"
            | "qsa_attention_merge_kernel"
    )));
    gate_exec.commit(req_g, 4).unwrap();

    // 3c. Non-contiguous page table (`staged.qsa_contiguous_pages == false`) passes direct_pages=0.
    mock::clear_launches();
    exec.launch_qsa(
        3,
        3,
        StagedStep {
            tokens: 5,
            qsa_contiguous_full80: false,
            qsa_contiguous_pages: false,
            qsa_uniform_five: true,
            qsa_extended_ring: false,
            qsa_skip_ring_write: false,
            qsa_reuse_selection: false,
            tree_mode: false,
            gdn_skip_conv_snapshot: false,
        },
        1,
    )
    .unwrap();
    let noncontig = mock::launches();
    let split_nc = noncontig
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("non-contiguous decode must launch split CUDA");
    assert_eq!(split_nc.arguments[13], 0, "direct_pages must be 0");

    // 3d. Prefill stays untouched on Triton when ONLY --qsa-decode-cuda is set.
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(reqs[0], 80)])
        .unwrap();
    let prefill_launches = mock::launches();
    assert!(prefill_launches.iter().any(|l| matches!(
        l.name.as_str(),
        "qsa_attention_kernel" | "qsa_attention_direct_pages_kernel"
    )));
    assert!(prefill_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_direct_cuda"
            | "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
    )));

    // 4. Fixed override `--qsa-decode-cuda-splits 1`: launches direct kernel, zero merge.
    let direct_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_decode_cuda: true,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(1)),
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut direct_exec = load_range(&ctx, &package, &directory, &direct_opts).unwrap();
    let req_d = direct_exec.acquire().unwrap();
    direct_exec.initialize_fresh(req_d).unwrap();
    direct_exec.slots[req_d.slot_index()].position = 4096;
    mock::clear_launches();
    direct_exec.step(&[decode(req_d, 5)]).unwrap();
    let direct_launches = mock::launches();
    let direct = direct_launches
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_direct_cuda")
        .expect("splits=1 must launch qsa_prefill_attn_direct_cuda");
    assert_eq!(direct.grid, [5, 2, 1]);
    assert_eq!(direct.block, [128, 1, 1]);
    assert_eq!(direct.arguments[11], 1);
    assert_eq!(direct.arguments[13], 1);
    assert!(direct_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
            | "qsa_attention_merge_kernel"
    )));

    // 5. Fixed override `--qsa-decode-cuda-splits 2`: launches split=2 + merge.
    let split2_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        qsa_decode_cuda: true,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(2)),
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut split2_exec = load_range(&ctx, &package, &directory, &split2_opts).unwrap();
    let req_s2 = split2_exec.acquire().unwrap();
    split2_exec.initialize_fresh(req_s2).unwrap();
    split2_exec.slots[req_s2.slot_index()].position = 4096;
    mock::clear_launches();
    split2_exec.step(&[decode(req_s2, 5)]).unwrap();
    let s2_launches = mock::launches();
    let s2 = s2_launches
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("splits=2 must launch split CUDA");
    let m2 = s2_launches
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_merge_cuda")
        .expect("splits=2 must launch merge CUDA");
    assert_eq!(s2.grid, [5, 2, 2]);
    assert_eq!(s2.arguments[11], 2);
    assert_eq!(m2.arguments[4], 2);
    assert!(
        s2_launches
            .iter()
            .all(|l| l.name != "qsa_attention_merge_kernel")
    );
}

#[test]
fn qsa_decode_cuda_cuda_graph_static_splits_and_contiguous_key() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let prefill_pack = Directory::new();
    super::qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);

    // 1. Adversarial boundary check (4095 vs 4096): construct a batch where Triton
    //    `default_splits(8, 4095) == 8` equals `--qsa-decode-cuda-splits 8` AND score
    //    bucket / selector / contiguous-page flags are identical across 4095 -> 4096.
    //    `GraphKey.qsa_decode_cuda` must still separate the two buckets so a graph
    //    captured below 4096 is never replayed at >= 4096 and vice versa.
    let qsa_fast = qsa_kernels();
    decode_fast_pack(&qsa_fast);
    let boundary_opts = ExecutorOptions {
        slots: Some(4),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_fast: true,
        qsa_decode_cuda: true,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(8)),
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_fast)
    };
    let mut b_exec = load_range(&ctx, &package, &directory, &boundary_opts).unwrap();
    let b_reqs: Vec<_> = (0..4)
        .map(|_| {
            let r = b_exec.acquire().unwrap();
            b_exec.initialize_fresh(r).unwrap();
            r
        })
        .collect();
    let b_batch: Vec<_> = b_reqs.iter().map(|&r| decode(r, 2)).collect();
    let staged_b = StagedStep {
        tokens: 8,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    b_exec.qsa.as_mut().unwrap().max_position = 4095;
    let key_4095 = b_exec.graph_key(&b_batch, staged_b).expect("key at 4095");
    b_exec.qsa.as_mut().unwrap().max_position = 4096;
    let key_4096 = b_exec.graph_key(&b_batch, staged_b).expect("key at 4096");
    assert_eq!(key_4095.qsa_splits, 8);
    assert_eq!(key_4096.qsa_splits, 8);
    assert_eq!(key_4095.qsa_scores_tokens, key_4096.qsa_scores_tokens);
    assert_eq!(key_4095.qsa_selector, key_4096.qsa_selector);
    assert_eq!(key_4095.qsa_contiguous_pages, key_4096.qsa_contiguous_pages);
    assert!(!key_4095.qsa_decode_cuda);
    assert!(key_4096.qsa_decode_cuda);
    assert_ne!(
        key_4095, key_4096,
        "GraphKey must separate max_position < 4096 (Triton) from >= 4096 (CUDA)"
    );

    // Execute graphed steps across the 4095 <-> 4096 boundary.
    // 2 tokens per request: slot.position=4093 -> positions 4094..=4095 (max_position=4095);
    // slot.position=4094 -> positions 4095..=4096 (max_position=4096).
    let b_commits: Vec<_> = b_reqs.iter().map(|&r| (r, 1)).collect();
    for &r in &b_reqs {
        b_exec.slots[r.slot_index()].position = 4093;
    }
    mock::clear_launches();
    let t_below_cap = b_exec.bench_step_generation(&b_batch).unwrap();
    assert!(!t_below_cap.graph.replay, "max_position=4095 must capture");
    let below_launches = mock::launches();
    assert!(
        below_launches
            .iter()
            .any(|l| l.name == "qsa_attention_split_direct_kernel"),
        "max_position=4095 capture must launch Triton decode-fast"
    );
    assert!(below_launches.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_prefill_attn_direct_cuda"
            | "qsa_prefill_attn_split_cuda"
            | "qsa_prefill_attn_merge_cuda"
    )));
    assert_eq!(b_exec.graph_bucket_count(), 1);
    b_exec.commit_many(&b_commits).unwrap();

    // Another < 4096 step replays the Triton bucket.
    for &r in &b_reqs {
        b_exec.slots[r.slot_index()].position = 4092;
    }
    let t_below_rep = b_exec.bench_step_generation(&b_batch).unwrap();
    assert!(
        t_below_rep.graph.replay,
        "max_position=4094 must replay Triton graph"
    );
    assert_eq!(b_exec.graph_bucket_count(), 1);
    b_exec.commit_many(&b_commits).unwrap();

    // Crossing to max_position=4096 must NOT replay the < 4096 Triton graph: captures CUDA graph.
    for &r in &b_reqs {
        b_exec.slots[r.slot_index()].position = 4094;
    }
    mock::clear_launches();
    let t_above_cap = b_exec.bench_step_generation(&b_batch).unwrap();
    assert!(
        !t_above_cap.graph.replay,
        "max_position=4096 must capture a distinct CUDA graph, never replay < 4096"
    );
    let above_launches = mock::launches();
    assert!(
        above_launches
            .iter()
            .any(|l| l.name == "qsa_prefill_attn_split_cuda")
    );
    assert!(
        above_launches
            .iter()
            .any(|l| l.name == "qsa_prefill_attn_merge_cuda")
    );
    assert_eq!(b_exec.graph_bucket_count(), 2);
    b_exec.commit_many(&b_commits).unwrap();

    // Subsequent >= 4096 steps replay the CUDA bucket.
    for &pos in &[4096i64, 4100, 4120] {
        for &r in &b_reqs {
            b_exec.slots[r.slot_index()].position = pos;
        }
        let t = b_exec.bench_step_generation(&b_batch).unwrap();
        assert!(t.graph.replay, "pos={pos} must replay >= 4096 CUDA graph");
        b_exec.commit_many(&b_commits).unwrap();
    }
    // Returning below 4096 replays the Triton bucket cleanly without creating a 3rd bucket.
    for &r in &b_reqs {
        b_exec.slots[r.slot_index()].position = 4093;
    }
    let t_back_below = b_exec.bench_step_generation(&b_batch).unwrap();
    assert!(
        t_back_below.graph.replay,
        "returning to max_position=4095 must replay Triton graph"
    );
    assert_eq!(b_exec.graph_bucket_count(), 2);
    b_exec.commit_many(&b_commits).unwrap();

    // 2. Contiguous-page GraphKey distinction and static split-K replay with qsa_decode_fast OFF.
    let opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_cuda: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let mut exec = load_range(&ctx, &package, &directory, &opts).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    let batch = [decode(req, 5)];
    let staged_contig = StagedStep {
        tokens: 5,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: true,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    let staged_noncontig = StagedStep {
        qsa_contiguous_pages: false,
        ..staged_contig
    };

    // Below 4096 with qsa_decode_fast OFF: qsa_decode_cuda and qsa_contiguous_pages are both false.
    exec.qsa.as_mut().unwrap().max_position = 4095;
    let key_short = exec.graph_key(&batch, staged_contig).expect("short key");
    assert!(!key_short.qsa_decode_cuda);
    assert!(!key_short.qsa_contiguous_pages);
    assert_eq!(key_short.qsa_splits, qsa::default_splits(5, 4095));

    // At >= 4096: GraphKey distinguishes contiguous vs non-contiguous pages even when qsa_decode_fast is OFF.
    exec.qsa.as_mut().unwrap().max_position = 4096;
    let key_c = exec.graph_key(&batch, staged_contig).expect("graph key");
    let key_nc = exec.graph_key(&batch, staged_noncontig).expect("graph key");
    assert!(key_c.qsa_decode_cuda);
    assert!(key_c.qsa_contiguous_pages);
    assert!(!key_nc.qsa_contiguous_pages);
    assert_ne!(key_c, key_nc);
    let expected_s5 = exec
        .qsa_prefill_cuda
        .as_ref()
        .expect("qsa_prefill_cuda loaded")
        .decode_splits(5, exec.qsa_decode_cuda_splits);
    assert_eq!(key_c.qsa_splits, expected_s5);

    // Deep context (pos >= 4096): captures once, then replays every step across growing positions.
    for (step_idx, pos) in [4096i64, 4101, 4106, 4111].into_iter().enumerate() {
        exec.slots[req.slot_index()].position = pos;
        let timing = exec.bench_step_generation(&[decode(req, 5)]).unwrap();
        exec.commit(req, 4).unwrap();
        if step_idx == 0 {
            assert!(!timing.graph.replay, "first deep-context step captures");
        } else {
            assert!(
                timing.graph.replay,
                "deep step {step_idx} at pos={pos} must replay without eager fallback"
            );
        }
    }
    assert_eq!(exec.graph_bucket_count(), 1);
}

#[test]
fn qsa_scores_cuda_decode_validation_dispatch_buckets_and_legacy_fallback() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let scores_pack = Directory::new();
    super::qsa_scores_cuda::write_mock_pack(&scores_pack.0);
    let legacy_pack = Directory::new();
    super::qsa_scores_cuda::write_mock_pack_legacy_no_m8(&legacy_pack.0);

    // 1. Validation: --qsa-scores-cuda-decode requires --qsa-scores-cuda.
    let bad_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        qsa_scores_cuda: false,
        qsa_scores_cuda_decode: true,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_opts)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-scores-cuda")),
        "{err}"
    );

    // 2. Default OFF baseline footprint (0 B delta when qsa_scores_cuda_decode is ON).
    let base_opts = ExecutorOptions {
        slots: Some(3),
        max_context: Some(65_536),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_scores_cuda: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!base_opts.qsa_scores_cuda_decode);
    let base_exec = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    let base_footprint = base_exec.footprint.clone();
    drop(base_exec);

    // 3. Opt-in ON: 0 B extra VRAM, m8 on M<=8 with bucketed scores_tokens, m16 on M>8.
    let on_opts = ExecutorOptions {
        qsa_scores_cuda_decode: true,
        ..base_opts.clone()
    };
    let mut exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    assert_eq!(
        exec.footprint, base_footprint,
        "--qsa-scores-cuda-decode must allocate 0 B extra VRAM"
    );
    let req0 = exec.acquire().unwrap();
    let req1 = exec.acquire().unwrap();
    exec.initialize_fresh(req0).unwrap();
    exec.initialize_fresh(req1).unwrap();

    // 3a. Graphed decode M=5 at pos=4096 -> bucketed scores_tokens=4096 -> m8 grid=[1, 64, 1].
    exec.slots[req0.slot_index()].position = 4096;
    mock::clear_launches();
    mock::clear_calls();
    let t_cap = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
    assert!(!t_cap.graph.replay);
    let captured_m5 = mock::captured_launches();
    let score_m5 = captured_m5
        .iter()
        .find(|l| l.name == "qsa_index_scores_m8_cuda")
        .expect("M=5 decode must capture qsa_index_scores_m8_cuda");
    assert_eq!(score_m5.grid, [1, 4096 / 64, 1]);
    assert_eq!(score_m5.block, [128, 1, 1]);
    assert_eq!(score_m5.arguments[8], 5);
    assert_eq!(score_m5.arguments[9], 1);
    assert!(captured_m5.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_scores_kernel"
            | "qsa_index_scores_direct_kernel"
            | "qsa_decode_scores5_direct_kernel"
    )));
    exec.commit(req0, 4).unwrap();

    // Subsequent step in same 4096-block bucket replays graph cleanly!
    let t_rep = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
    assert!(t_rep.graph.replay, "same 4096-block bucket must replay");
    exec.commit(req0, 4).unwrap();

    // 3b. Deeper decode at pos=40_000 (visible=10_000 -> bucketed scores_tokens=12_288 -> grid=[1, 192, 1]).
    exec.slots[req0.slot_index()].position = 40_000;
    mock::clear_launches();
    let t_deep = exec.bench_step_generation(&[decode(req0, 1)]).unwrap();
    assert!(!t_deep.graph.replay);
    let captured_m1 = mock::captured_launches();
    let score_m1 = captured_m1
        .iter()
        .find(|l| l.name == "qsa_index_scores_m1_cuda")
        .expect("M=1 deep decode must capture qsa_index_scores_m1_cuda");
    assert_eq!(score_m1.grid, [1, 12_288 / 64, 1]);
    assert_eq!(score_m1.arguments[8], 1);
    exec.commit(req0, 0).unwrap();

    // 3c. Batched decode M=10 (2 reqs x 5 tokens, > 8) -> dispatches qsa_index_scores_m16_cuda!
    exec.slots[req0.slot_index()].position = 4096;
    exec.slots[req1.slot_index()].position = 4096;
    mock::clear_launches();
    let t_m10 = exec
        .bench_step_generation(&[decode(req0, 5), decode(req1, 5)])
        .unwrap();
    assert!(!t_m10.graph.replay);
    let captured_m10 = mock::captured_launches();
    let score_m10 = captured_m10
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("M=10 decode must dispatch qsa_index_scores_m16_cuda");
    assert_eq!(score_m10.grid, [1, 4096 / 64, 1]);
    assert_eq!(score_m10.arguments[8], 10);
    assert!(
        captured_m10
            .iter()
            .all(|l| l.name != "qsa_index_scores_m8_cuda")
    );
    exec.commit_many(&[(req0, 4), (req1, 4)]).unwrap();

    // 3d. GraphKey distinguishes contiguous vs non-contiguous pages even with decode_fast OFF.
    let staged_c = StagedStep {
        tokens: 5,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    let staged_nc = StagedStep {
        qsa_contiguous_pages: false,
        ..staged_c
    };
    exec.qsa.as_mut().unwrap().max_position = 4096;
    let key_c = exec.graph_key(&[decode(req0, 5)], staged_c).unwrap();
    let key_nc = exec.graph_key(&[decode(req0, 5)], staged_nc).unwrap();
    assert!(key_c.qsa_contiguous_pages);
    assert!(!key_nc.qsa_contiguous_pages);
    assert_eq!(key_c.qsa_scores_tokens, 4096);
    assert_ne!(key_c, key_nc);

    // 4. Legacy 2-kernel pack (without m8) loads cleanly and falls back to m16 on decode M<=8.
    let legacy_opts = ExecutorOptions {
        qsa_scores_cuda_decode: true,
        qsa_scores_cuda_kernels: Some(legacy_pack.0.clone()),
        ..base_opts
    };
    let mut legacy_exec = load_range(&ctx, &package, &directory, &legacy_opts).unwrap();
    let lreq = legacy_exec.acquire().unwrap();
    legacy_exec.initialize_fresh(lreq).unwrap();
    legacy_exec.slots[lreq.slot_index()].position = 4096;
    mock::clear_launches();
    legacy_exec
        .bench_step_generation(&[decode(lreq, 5)])
        .unwrap();
    let legacy_captured = mock::captured_launches();
    let legacy_score = legacy_captured
        .iter()
        .find(|l| l.name == "qsa_index_scores_m16_cuda")
        .expect("legacy pack without m8 must fall back to qsa_index_scores_m16_cuda");
    assert_eq!(legacy_score.grid, [1, 4096 / 64, 1]);
    assert_eq!(legacy_score.arguments[8], 5);
}

#[test]
fn qsa_cuda_select_split_validation_vram_dispatch_and_legacy_fallback() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    decode_fast_pack(&qsa_dir);
    let package = hybrid_package();
    let full_pack = Directory::new();
    super::qsa_cuda::write_mock_pack(&full_pack.0);
    let legacy_pack = Directory::new();
    super::qsa_cuda::write_mock_pack_legacy(&legacy_pack.0);

    // 1. Validation: --qsa-cuda-select-split requires --qsa-cuda-select.
    let bad_opts = ExecutorOptions {
        slots: Some(4),
        max_context: Some(131_072),
        qsa_cuda_select: false,
        qsa_cuda_select_split: true,
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &bad_opts)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qsa-cuda-select")),
        "{err}"
    );

    // 2. Default OFF baseline footprint (0 B split scratch when OFF).
    let off_opts = ExecutorOptions {
        slots: Some(4),
        max_context: Some(131_072),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_decode_fast: true,
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(full_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!off_opts.qsa_cuda_select_split);
    let off_exec = load_range(&ctx, &package, &directory, &off_opts).unwrap();
    let off_footprint = off_exec.footprint.clone();
    assert!(off_exec.qsa.as_ref().unwrap().select_split.is_none());
    drop(off_exec);

    // 3. Legacy opt-in ON (without --qsa-scores-fused-hist): preserves exact 16-row allocation (753,920 B < 0.75 MiB).
    let on_opts = ExecutorOptions {
        qsa_cuda_select_split: true,
        ..off_opts.clone()
    };
    let mut exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    assert!(exec.qsa.as_ref().unwrap().select_split.is_some());
    let expected_delta = super::qsa_cuda::QsaCudaSplitScratch::device_bytes_for(
        super::qsa_cuda::LEGACY_MAX_SPLIT_ROWS,
    );
    assert_eq!(expected_delta, 753_920);
    assert_eq!(super::qsa_cuda::LEGACY_MAX_SPLIT_ROWS, 16);
    assert_eq!(super::qsa_cuda::MAX_SPLIT_ROWS, 40);
    assert_eq!(
        exec.footprint.qsa_scratch - off_footprint.qsa_scratch,
        expected_delta
    );
    assert_eq!(
        exec.footprint.total() - off_footprint.total(),
        expected_delta
    );

    let reqs: Vec<_> = (0..4)
        .map(|_| {
            let r = exec.acquire().unwrap();
            exec.initialize_fresh(r).unwrap();
            r
        })
        .collect();

    // 3a. Decode at pos=40_000 -> scores_tokens=12_288 (< 20_480) -> single-kernel fallback!
    exec.slots[reqs[0].slot_index()].position = 40_000;
    mock::clear_launches();
    exec.bench_step_generation(&[decode(reqs[0], 5)]).unwrap();
    let short_cap = mock::captured_launches();
    assert!(short_cap.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [5, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(
        short_cap
            .iter()
            .all(|l| !l.name.starts_with("qsa_select_split_"))
    );
    exec.commit(reqs[0], 4).unwrap();

    // 3b. Deep decode at pos=85_000 -> scores_tokens=24_576 (>= 20_480), M=5 -> 4 split kernels with splits=12!
    exec.slots[reqs[0].slot_index()].position = 85_000;
    mock::clear_launches();
    let t_split_cap = exec.bench_step_generation(&[decode(reqs[0], 5)]).unwrap();
    assert!(!t_split_cap.graph.replay);
    let split_cap = mock::captured_launches();
    let split_names: Vec<_> = split_cap
        .iter()
        .filter(|l| l.name.starts_with("qsa_select_"))
        .map(|l| (l.name.as_str(), l.grid, l.block))
        .collect();
    assert_eq!(
        split_names,
        vec![
            ("qsa_select_split_hist_cuda", [5, 12, 1], [512, 1, 1]),
            ("qsa_select_split_thresh_cuda", [5, 1, 1], [512, 1, 1]),
            ("qsa_select_split_compact_cuda", [5, 12, 1], [512, 1, 1]),
            ("qsa_select_split_finalize_cuda", [5, 1, 1], [512, 1, 1]),
        ]
    );
    exec.commit(reqs[0], 4).unwrap();

    // Replay in same bucket works cleanly!
    let t_split_rep = exec.bench_step_generation(&[decode(reqs[0], 5)]).unwrap();
    assert!(t_split_rep.graph.replay);
    exec.commit(reqs[0], 4).unwrap();

    // 3c. Deep decode M=1 -> splits=32.
    mock::clear_launches();
    exec.bench_step_generation(&[decode(reqs[0], 1)]).unwrap();
    let m1_cap = mock::captured_launches();
    assert!(m1_cap.iter().any(|l| {
        l.name == "qsa_select_split_hist_cuda" && l.grid == [1, 32, 1] && l.block == [512, 1, 1]
    }));
    exec.commit(reqs[0], 0).unwrap();

    // 3d. Deep decode M=20 (4 reqs x 5 tokens > 16) -> single-kernel fallback under legacy split!
    for &r in &reqs {
        exec.slots[r.slot_index()].position = 85_000;
    }
    let batch20: Vec<_> = reqs.iter().map(|&r| decode(r, 5)).collect();
    mock::clear_launches();
    exec.bench_step_generation(&batch20).unwrap();
    let m20_cap = mock::captured_launches();
    assert!(m20_cap.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [20, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(
        m20_cap
            .iter()
            .all(|l| !l.name.starts_with("qsa_select_split_"))
    );
    let commits20: Vec<_> = reqs.iter().map(|&r| (r, 4)).collect();
    exec.commit_many(&commits20).unwrap();

    // 3e. Prefill M=80 -> always single-kernel qsa_select_hist_cuda.
    mock::clear_launches();
    exec.step_generation_prefill_timed(&[decode(reqs[0], 80)])
        .unwrap();
    let pref_launches = mock::launches();
    assert!(pref_launches.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [80, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(
        pref_launches
            .iter()
            .all(|l| !l.name.starts_with("qsa_select_split_"))
    );

    // 4. Legacy 1-kernel pack loads cleanly with qsa_cuda_select_split ON and falls back to 1-kernel.
    let legacy_opts = ExecutorOptions {
        qsa_cuda_select_split: true,
        qsa_cuda_kernels: Some(legacy_pack.0.clone()),
        ..off_opts
    };
    let mut legacy_exec = load_range(&ctx, &package, &directory, &legacy_opts).unwrap();
    assert!(!legacy_exec.qsa_cuda.as_ref().unwrap().has_split());
    let lreq = legacy_exec.acquire().unwrap();
    legacy_exec.initialize_fresh(lreq).unwrap();
    legacy_exec.slots[lreq.slot_index()].position = 40_000;
    mock::clear_launches();
    legacy_exec
        .bench_step_generation(&[decode(lreq, 5)])
        .unwrap();
    let legacy_cap = mock::captured_launches();
    assert!(legacy_cap.iter().any(|l| {
        l.name == "qsa_select_hist_cuda" && l.grid == [5, 1, 1] && l.block == [512, 1, 1]
    }));
    assert!(
        legacy_cap
            .iter()
            .all(|l| !l.name.starts_with("qsa_select_split_"))
    );
}

#[test]
fn wave_d3_qsa_decode_splits_v2_coarse_buckets_and_m1_scores() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let prefill_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);
    let legacy_prefill_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack_legacy_16(&legacy_prefill_pack.0);
    let scores_pack = Directory::new();
    qsa_scores_cuda::write_mock_pack(&scores_pack.0);
    let legacy_scores_v2 = Directory::new();
    qsa_scores_cuda::write_mock_pack_legacy_no_m1(&legacy_scores_v2.0);
    let select_pack = Directory::new();
    qsa_cuda::write_mock_pack(&select_pack.0);

    // 1. Validation: --qsa-decode-splits-v2 requires --qsa-decode-cuda.
    let bad_v2 = ExecutorOptions {
        qsa_kernels: Some(qsa_dir.0.clone()),
        qsa_decode_splits_v2: true,
        ..ple_options(&package, &table)
    };
    let err = load_range(&ctx, &package, &directory, &bad_v2)
        .err()
        .expect("qsa_decode_splits_v2 without qsa_decode_cuda must fail");
    assert!(err.to_string().contains("--qsa-decode-cuda"), "{err}");

    // 2. 0 B VRAM delta for qsa_decode_splits_v2 + qsa_coarse_graph_buckets.
    let base_opts = ExecutorOptions {
        qsa_kernels: Some(qsa_dir.0.clone()),
        cuda_graph: true,
        max_context: Some(262_144),
        slots: Some(4),
        qwen_slim_scratch: true,
        qsa_decode_cuda: true,
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        qsa_scores_cuda: true,
        qsa_scores_cuda_decode: true,
        qsa_scores_cuda_kernels: Some(scores_pack.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_select_split: true,
        qsa_cuda_kernels: Some(select_pack.0.clone()),
        ..ple_options(&package, &table)
    };
    let d3_opts = ExecutorOptions {
        qsa_decode_splits_v2: true,
        qsa_coarse_graph_buckets: true,
        ..base_opts.clone()
    };
    let base_exec = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    let mut exec = load_range(&ctx, &package, &directory, &d3_opts).unwrap();
    assert_eq!(
        exec.footprint().total(),
        base_exec.footprint().total(),
        "Wave D3 decode splits v2 + coarse buckets must have 0 B VRAM delta"
    );

    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    // 3. Verify decode_splits_v2 + m1 scores + coarse Tier 1 (visible <= 20480 -> single-CTA select, 0 recaptures across 4k..80k).
    exec.slots[req.slot_index()].position = 8_192;
    mock::clear_launches();
    let t1 = exec.bench_step_generation(&[decode(req, 1)]).unwrap();
    assert!(!t1.graph.replay);
    let cap_m1_t1 = mock::captured_launches();
    assert!(
        cap_m1_t1
            .iter()
            .any(|l| { l.name == qsa_prefill_cuda::SPLIT_KERNEL && l.grid == [1, 32, 2] }),
        "M=1 with --qsa-decode-splits-v2 must launch 32 splits: {cap_m1_t1:?}"
    );
    assert!(
        cap_m1_t1
            .iter()
            .any(|l| { l.name == qsa_scores_cuda::SCORES_M1_KERNEL && l.grid == [1, 320, 1] }),
        "M=1 with coarse Tier 1 (20480 blocks -> 320 N-tiles) must dispatch m1_cuda: {cap_m1_t1:?}"
    );
    assert!(
        cap_m1_t1
            .iter()
            .any(|l| l.name == qsa_cuda::SELECT_KERNEL && l.grid == [1, 1, 1]),
        "coarse Tier 1 (<=20480 blocks) must use single-CTA select"
    );
    assert!(
        cap_m1_t1
            .iter()
            .all(|l| !l.name.starts_with("qsa_select_split_")),
        "coarse Tier 1 must not trigger split select"
    );
    exec.commit(req, 0).unwrap();

    // Jump from 8k to 60k (still <= 20,480 blocks = 80k tokens): must REPLAY SAME graph (0 cold recapture!).
    exec.slots[req.slot_index()].position = 60_000;
    let t1_replay = exec.bench_step_generation(&[decode(req, 1)]).unwrap();
    assert!(
        t1_replay.graph.replay,
        "coarse Tier 1 must replay same graph from 8k through 60k without recapturing"
    );
    exec.commit(req, 0).unwrap();

    // 4. Coarse Tier 2 (visible > 20,480 -> max_context / 4 = 65,536 blocks = 1024 N-tiles, split select).
    exec.slots[req.slot_index()].position = 120_000;
    mock::clear_launches();
    let t2 = exec.bench_step_generation(&[decode(req, 1)]).unwrap();
    assert!(!t2.graph.replay);
    let cap_m1_t2 = mock::captured_launches();
    assert!(
        cap_m1_t2
            .iter()
            .any(|l| { l.name == qsa_scores_cuda::SCORES_M1_KERNEL && l.grid == [1, 1024, 1] }),
        "coarse Tier 2 (65536 blocks -> 1024 N-tiles) must dispatch m1_cuda: {cap_m1_t2:?}"
    );
    assert!(
        cap_m1_t2
            .iter()
            .any(|l| { l.name == qsa_cuda::SELECT_SPLIT_HIST_KERNEL && l.grid == [1, 32, 1] }),
        "coarse Tier 2 (>20480 blocks) must use 4-kernel split select"
    );
    exec.commit(req, 0).unwrap();

    // Jump from 120k to 220k: must REPLAY SAME Tier 2 graph (0 cold recapture!).
    exec.slots[req.slot_index()].position = 220_000;
    let t2_replay = exec.bench_step_generation(&[decode(req, 1)]).unwrap();
    assert!(
        t2_replay.graph.replay,
        "coarse Tier 2 must replay same graph from 120k through 220k without recapturing"
    );
    exec.commit(req, 0).unwrap();

    // 5. M=5 (2..=8) under --qsa-decode-splits-v2 uses 16 splits and m8 scores.
    mock::clear_launches();
    exec.bench_step_generation(&[decode(req, 5)]).unwrap();
    let cap_m5 = mock::captured_launches();
    assert!(
        cap_m5
            .iter()
            .any(|l| { l.name == qsa_prefill_cuda::SPLIT_KERNEL && l.grid == [5, 16, 2] }),
        "M=5 with --qsa-decode-splits-v2 must launch 16 splits: {cap_m5:?}"
    );
    assert!(
        cap_m5
            .iter()
            .any(|l| l.name == qsa_scores_cuda::SCORES_M8_KERNEL),
        "M=5 must use m8_cuda scorer"
    );
    exec.commit(req, 4).unwrap();

    // 6. Legacy MAX_SPLITS=16 qsa_prefill_cuda pack + legacy v2 scores pack (no m1) cleanly clamp/fallback.
    let legacy_opts = ExecutorOptions {
        qsa_prefill_cuda_kernels: Some(legacy_prefill_pack.0.clone()),
        qsa_scores_cuda_kernels: Some(legacy_scores_v2.0.clone()),
        ..d3_opts
    };
    let mut legacy_exec = load_range(&ctx, &package, &directory, &legacy_opts).unwrap();
    let lreq = legacy_exec.acquire().unwrap();
    legacy_exec.initialize_fresh(lreq).unwrap();
    legacy_exec.slots[lreq.slot_index()].position = 120_000;
    mock::clear_launches();
    legacy_exec
        .bench_step_generation(&[decode(lreq, 1)])
        .unwrap();
    let legacy_cap = mock::captured_launches();
    assert!(
        legacy_cap
            .iter()
            .any(|l| { l.name == qsa_prefill_cuda::SPLIT_KERNEL && l.grid == [1, 16, 2] }),
        "legacy MAX_SPLITS=16 pack must cleanly clamp v2 M=1 splits to 16"
    );
    assert!(
        legacy_cap
            .iter()
            .any(|l| l.name == qsa_scores_cuda::SCORES_M8_KERNEL),
        "legacy v2 scores pack without m1 must cleanly fall back to m8_cuda for M=1"
    );
}

#[test]
fn qsa_prefill_cuda_w4a_dispatches_v2_prefill_and_position_bucketed_decode() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let pack = Directory::new();
    let old_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack(&pack.0);
    qsa_prefill_cuda::write_mock_pack_without_tc(&old_pack.0);
    let options = ExecutorOptions {
        slots: Some(2),
        max_context: Some(8192),
        max_step_tokens: Some(512),
        pipeline_payload: true,
        cuda_graph: true,
        qsa_prefill_attn_tc_v2: true,
        qsa_decode_cuda_all_pos: true,
        qsa_prefill_cuda_kernels: Some(old_pack.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    let err = load_range(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(matches!(err, ExecutorError::Manifest(ref message)
        if message.contains(qsa_prefill_cuda::PREFILL_ATTN_TC_V2_KERNEL)));

    let mut executor = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_prefill_cuda_kernels: Some(pack.0.clone()),
            ..options
        },
    )
    .unwrap();
    let req = executor.acquire().unwrap();
    executor.initialize_fresh(req).unwrap();
    mock::clear_launches();
    executor
        .step_generation_prefill_timed(&[decode(req, 17)])
        .unwrap();
    let launches = mock::launches();
    let tc = launches
        .iter()
        .find(|l| l.name == qsa_prefill_cuda::PREFILL_ATTN_TC_V2_KERNEL)
        .unwrap();
    assert_eq!(tc.grid, [5, 2, 1]);
    assert_eq!(tc.block, [384, 1, 1]);
    assert_eq!(tc.shared_memory_bytes, 61_184);
    assert_eq!(tc.arguments.len(), 17);
    executor.commit(req, 16).unwrap();
    for (position, splits) in [(16, 1), (255, 4), (1023, 8)] {
        executor.slots[req.slot_index()].position = position;
        mock::clear_launches();
        executor.bench_step_generation(&[decode(req, 1)]).unwrap();
        let launches = mock::launches();
        let name = if splits == 1 {
            qsa_prefill_cuda::DIRECT_KERNEL
        } else {
            qsa_prefill_cuda::SPLIT_KERNEL
        };
        let attention = launches.iter().find(|l| l.name == name).unwrap();
        assert_eq!(attention.arguments[11], splits);
        assert_eq!(
            launches
                .iter()
                .any(|l| l.name == qsa_prefill_cuda::MERGE_KERNEL),
            splits > 1
        );
        executor.commit(req, 0).unwrap();
    }
    executor.slots[req.slot_index()].position = 1055;
    mock::clear_launches();
    let output = executor.bench_step_generation(&[decode(req, 1)]).unwrap();
    assert!(
        output.graph.replay,
        "a 32-position advance must reuse the split-8 graph"
    );
    assert!(mock::launches().is_empty());
}

#[test]
fn qsa_prefill_attn_tc_default_off_zero_vram_delta_dispatch_and_legacy_rejection() {
    let ctx = context();
    let (directory, table, qsa_dir) = (kernels(), ple_directory(), opt_in_kernels());
    let package = hybrid_package();
    let pack_with_tc = Directory::new();
    super::qsa_prefill_cuda::write_mock_pack(&pack_with_tc.0);
    let pack_without_tc = Directory::new();
    super::qsa_prefill_cuda::write_mock_pack_without_tc(&pack_without_tc.0);

    // 1. Default OFF: 0 B VRAM delta, accepts legacy pack without TC symbol, dispatches direct_cuda.
    let base_opts = ExecutorOptions {
        slots: Some(2),
        max_context: Some(65_536),
        max_step_tokens: Some(512),
        pipeline_payload: true,
        qsa_prefill_fast: true,
        qsa_prefill_cuda_kernels: Some(pack_without_tc.0.clone()),
        ..hybrid_options(&package, &table, &qsa_dir)
    };
    assert!(!base_opts.qsa_prefill_attn_tc);
    let base_before = mock::allocated_bytes();
    let mut off_exec = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    let off_vram = mock::allocated_bytes() - base_before;

    let req_off = off_exec.acquire().unwrap();
    off_exec.initialize_fresh(req_off).unwrap();
    mock::clear_launches();
    off_exec
        .step_generation_prefill_timed(&[decode(req_off, 80)])
        .unwrap();
    let off_launches = mock::launches();
    assert!(
        off_launches
            .iter()
            .any(|l| l.name == qsa_prefill_cuda::DIRECT_KERNEL && l.grid == [80, 2, 1]),
        "OFF must dispatch legacy direct_cuda: {off_launches:?}"
    );
    assert!(
        off_launches
            .iter()
            .all(|l| l.name != qsa_prefill_cuda::PREFILL_ATTN_TC_KERNEL)
    );
    drop(off_exec);

    // 2. Opt-in ON rejects legacy pack without qsa_prefill_attn_tc_cuda loudly.
    let legacy_on_opts = ExecutorOptions {
        qsa_prefill_attn_tc: true,
        ..base_opts.clone()
    };
    let err = load_range(&ctx, &package, &directory, &legacy_on_opts)
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(qsa_prefill_cuda::PREFILL_ATTN_TC_KERNEL)),
        "legacy pack must fail loudly when --qsa-prefill-attn-tc is on: {err}"
    );

    // 3. Opt-in ON with new pack: 0 B VRAM delta vs OFF, dispatches qsa_prefill_attn_tc_cuda
    //    on single-split prefill (both short M=80 and deep M=512), leaves decode untouched.
    let on_opts = ExecutorOptions {
        qsa_prefill_attn_tc: true,
        qsa_prefill_cuda_kernels: Some(pack_with_tc.0.clone()),
        ..base_opts
    };
    let on_before = mock::allocated_bytes();
    let mut on_exec = load_range(&ctx, &package, &directory, &on_opts).unwrap();
    let on_vram = mock::allocated_bytes() - on_before;
    assert_eq!(
        on_vram, off_vram,
        "expected 0 B VRAM delta when --qsa-prefill-attn-tc is on"
    );

    let req = on_exec.acquire().unwrap();
    on_exec.initialize_fresh(req).unwrap();

    // 3a. Short prefill M=80 (splits == 1): dispatches qsa_prefill_attn_tc_cuda.
    mock::clear_launches();
    on_exec
        .step_generation_prefill_timed(&[decode(req, 80)])
        .unwrap();
    let short_launches = mock::launches();
    let tc80 = short_launches
        .iter()
        .find(|l| l.name == qsa_prefill_cuda::PREFILL_ATTN_TC_KERNEL)
        .expect("short prefill must launch qsa_prefill_attn_tc_cuda");
    assert_eq!(tc80.grid, [20, 2, 1]);
    assert_eq!(tc80.block, [192, 1, 1]);
    assert_eq!(tc80.shared_memory_bytes, 0);
    assert_eq!(tc80.arguments.len(), 15);
    assert_eq!(tc80.arguments[11], 1); // num_splits == 1
    assert_eq!(tc80.arguments[13], 1); // direct_pages == 1
    assert_eq!(tc80.arguments[14], 80); // num_tokens == 80
    assert!(
        short_launches
            .iter()
            .all(|l| l.name != qsa_prefill_cuda::DIRECT_KERNEL)
    );
    on_exec.commit(req, 79).unwrap();

    // 3b. Deep prefill M=512 (splits == 1 on 74 SMs): dispatches qsa_prefill_attn_tc_cuda.
    on_exec.slots[req.slot_index()].position = 4096;
    mock::clear_launches();
    on_exec
        .step_generation_prefill_timed(&[decode(req, 512)])
        .unwrap();
    let deep512 = mock::launches();
    let tc512 = deep512
        .iter()
        .find(|l| l.name == qsa_prefill_cuda::PREFILL_ATTN_TC_KERNEL)
        .expect("deep M=512 prefill must launch qsa_prefill_attn_tc_cuda");
    assert_eq!(tc512.grid, [128, 2, 1]);
    assert_eq!(tc512.block, [192, 1, 1]);
    assert_eq!(tc512.arguments[14], 512);
    assert!(
        deep512
            .iter()
            .all(|l| l.name != qsa_prefill_cuda::DIRECT_KERNEL)
    );
    on_exec.commit(req, 511).unwrap();

    // 3c. Decode step never dispatches qsa_prefill_attn_tc_cuda.
    mock::clear_launches();
    on_exec.bench_step_generation(&[decode(req, 1)]).unwrap();
    let dec_launches = mock::launches();
    assert!(
        dec_launches
            .iter()
            .all(|l| l.name != qsa_prefill_cuda::PREFILL_ATTN_TC_KERNEL)
    );
}
