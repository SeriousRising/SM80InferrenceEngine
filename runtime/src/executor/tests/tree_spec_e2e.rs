use super::*;
use crate::executor::generate::{BatchedGenerator, BatchedRequest};
use crate::executor::mtp::BatchedMtpDrafter;
use crate::executor::sample::Sampling;
use crate::executor::tree_spec::{MtpTreeConfig, MtpTreeTopology, TreeSpec};

fn tree_pack_dirs() -> (Directory, Directory, Directory) {
    let gdn_dir = Directory::new();
    gdn_cuda::write_mock_pack_with_tree(&gdn_dir.0);
    let qsa_dir = Directory::new();
    qsa_cuda::write_mock_pack_with_tree(&qsa_dir.0);
    let topk_dir = Directory::new();
    topk_cuda::write_mock_pack_with_tree(&topk_dir.0);
    (gdn_dir, qsa_dir, topk_dir)
}

#[test]
fn mtp_tree_off_has_zero_vram_delta_and_on_stays_under_one_mib() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_dir, qsa_cuda_dir, _topk_dir) = tree_pack_dirs();
    let qsa_triton = qsa_kernels();
    let hybrid_pkg = hybrid_package_through(3, true);
    let embed_dir = embedding_directory();

    let base_opts = ExecutorOptions {
        pipeline_payload: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        max_context: Some(8192),
        slots: Some(8),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        ..ple_options(&hybrid_pkg, &embed_dir)
    };
    let off_exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &base_opts).unwrap();
    let off_bytes = off_exec.footprint().total();

    let mut on_opts = base_opts.clone();
    on_opts.mtp_tree = MtpTreeConfig {
        enabled: true,
        topology: MtpTreeTopology::Adaptive,
        branch_threshold: 0.80,
        ..MtpTreeConfig::default()
    };
    let on_exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &on_opts).unwrap();
    let on_bytes = on_exec.footprint().total();

    // Default OFF adds literally 0 bytes (verified against explicit disabled config).
    let mut explicit_off = base_opts;
    explicit_off.mtp_tree.enabled = false;
    let explicit_off_exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &explicit_off).unwrap();
    assert_eq!(explicit_off_exec.footprint().total(), off_bytes);

    // Enabling --mtp-tree adds only QSA tree_compressed + metadata (< 1 MiB).
    assert!(on_bytes > off_bytes);
    let delta = on_bytes - off_bytes;
    assert!(
        delta < 1024 * 1024,
        "tree VRAM delta {delta} B must stay well below 1 MiB"
    );
}

#[test]
fn mtp_tree_rejects_legacy_packs_without_tree_kernels() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_tree, qsa_tree, _) = tree_pack_dirs();
    let gdn_legacy = Directory::new();
    gdn_cuda::write_mock_pack_with_fused_norm(&gdn_legacy.0, true);
    let qsa_legacy = Directory::new();
    qsa_cuda::write_mock_pack(&qsa_legacy.0);
    let qsa_triton = qsa_kernels();
    let hybrid_pkg = hybrid_package_through(3, true);
    let embed_dir = embedding_directory();

    let tree_cfg = MtpTreeConfig {
        enabled: true,
        topology: MtpTreeTopology::Fork2,
        branch_threshold: 0.80,
        ..MtpTreeConfig::default()
    };

    // Legacy GDN pack without tree kernels must fail cleanly at load.
    let opts_bad_gdn = ExecutorOptions {
        pipeline_payload: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_legacy.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_tree.0.clone()),
        max_context: Some(8192),
        slots: Some(4),
        max_decode_tokens: Some(8),
        mtp_tree: tree_cfg,
        ..ple_options(&hybrid_pkg, &embed_dir)
    };
    let err = load_range(&ctx, &hybrid_pkg, &k8_layer0, &opts_bad_gdn)
        .err()
        .expect("legacy gdn_cuda pack must fail under --mtp-tree");
    assert!(
        err.to_string().contains("gdn_cuda"),
        "expected gdn_cuda tree manifest error, got {err}"
    );

    // Legacy QSA pack without tree kernels must fail cleanly at load.
    let opts_bad_qsa = ExecutorOptions {
        pipeline_payload: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_tree.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_legacy.0.clone()),
        max_context: Some(8192),
        slots: Some(4),
        max_decode_tokens: Some(8),
        mtp_tree: tree_cfg,
        ..ple_options(&hybrid_pkg, &embed_dir)
    };
    let err = load_range(&ctx, &hybrid_pkg, &k8_layer0, &opts_bad_qsa)
        .err()
        .expect("legacy qsa_cuda pack must fail under --mtp-tree");
    assert!(
        err.to_string().contains("qsa_cuda"),
        "expected qsa_cuda tree manifest error, got {err}"
    );
}

#[test]
fn mtp_tree_rank0_verify_and_commit_tree_launches_tree_kernels_and_tracks_branch_state() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_dir, qsa_cuda_dir, _) = tree_pack_dirs();
    let qsa_triton = qsa_kernels();
    let hybrid_pkg = hybrid_package_through(3, true);
    let embed_dir = embedding_directory();

    let opts = ExecutorOptions {
        pipeline_payload: true,
        cuda_graph: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        max_context: Some(8192),
        slots: Some(4),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        mtp_tree: MtpTreeConfig {
            enabled: true,
            topology: MtpTreeTopology::Fork2,
            branch_threshold: 0.80,
            ..MtpTreeConfig::default()
        },
        ..ple_options(&hybrid_pkg, &embed_dir)
    };
    let mut exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &opts).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    // Seed 6 committed tokens, then advance position to 2053 (`base_len = 2054 >= 2048`,
    // straddling a COMPRESS_RATIO=4 block boundary AND triggering QSA block scoring).
    let seed_req = DecodeRequest {
        request: req,
        tokens_bf16: Vec::new(),
        token_ids: vec![1, 2, 3, 4, 5, 6],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    exec.step_generation_prefill_timed(&[seed_req]).unwrap();
    exec.commit(req, 5).unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), 5);
    assert_eq!(exec.ngram_context(req).unwrap(), [5, 6]);
    exec.slots[req.slot_index()].position = 2053;
    exec.slots[req.slot_index()].qsa_ring_max_written = 2053;
    exec.qsa.as_mut().unwrap().max_position = 2054;

    let tree = TreeSpec::preset(MtpTreeTopology::Fork2);
    // Fork2: 0 -> (1->(2->3->4), 5), (6->7). Secondary branch is [0, 6, 7].
    let tree_tokens = vec![0i64, 1, 2, 3, 4, 5, 6, 7];
    let tree_req = DecodeRequest {
        request: req,
        tokens_bf16: Vec::new(),
        token_ids: tree_tokens.clone(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    mock::clear_launches();
    let (_out, _timing) = exec.step_generation_tree_timed(tree_req, tree).unwrap();
    let launches = mock::launches();
    for expected in [
        gdn_cuda::CONV_PREPARE_BA_TREE_K8_KERNEL,
        gdn_cuda::RECURRENT_TREE_K8_KERNEL,
        gdn_cuda::PLE_SHORT_CONV_TREE_K8_KERNEL,
        qsa_cuda::TREE_QK_NORM_ROPE_CACHE_KERNEL,
        qsa_cuda::TREE_INDEX_PREP_KERNEL,
        qsa_cuda::TREE_BLOCK_SCORES_KERNEL,
        qsa_cuda::TREE_REMAP_SELECTION_KERNEL,
    ] {
        assert!(
            launches.iter().any(|l| l.name == expected),
            "tree verify step must launch {expected}; saw: {:?}",
            launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>()
        );
    }

    // Commit along the secondary branch [0, 6, 7] (accepted_node = 7, accepted_len = 3).
    mock::clear_launches();
    exec.commit_tree(req, &[0, 6, 7], false).unwrap();
    let commit_launches = mock::launches();
    assert!(
        commit_launches
            .iter()
            .any(|l| l.name == gdn_cuda::BATCH_COMMIT_RESTORE_KERNEL),
        "commit_tree must restore GDN conv snapshots"
    );
    let qsa_compact = commit_launches
        .iter()
        .find(|l| l.name == qsa_cuda::TREE_COMMIT_COMPACT_KERNEL)
        .expect("commit_tree must launch qsa_tree_commit_compact_cuda");
    assert_eq!(qsa_compact.grid, [1, 1, 1]); // 1 QSA layer on 0..=3, compact_streams == false
    assert_eq!(qsa_compact.block, [256, 1, 1]);

    // Verify exact post-commit branch state: position += 3 (2053 -> 2056), ngram_context = [6, 7],
    // recurrent_index = 7 (zero-copy shared row under fast_commit!).
    assert_eq!(exec.committed_position(req).unwrap(), 2056);
    assert_eq!(exec.ngram_context(req).unwrap(), [6, 7]);
    assert_eq!(exec.slots[req.slot_index()].recurrent_index, 7);

    // GraphKey separation: linear 8-token step must NOT collide with tree 8-token step!
    let linear_req = DecodeRequest {
        request: req,
        tokens_bf16: Vec::new(),
        token_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    let staged_linear = StagedStep {
        tokens: 8,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: false,
        qsa_extended_ring: true,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    let mut staged_tree = staged_linear;
    staged_tree.tree_mode = true;
    let key_linear = exec
        .graph_key(&[linear_req.clone()], staged_linear)
        .unwrap();
    let key_tree = exec.graph_key(&[linear_req], staged_tree).unwrap();
    assert_ne!(
        key_linear, key_tree,
        "GraphKey must distinguish linear and tree steps"
    );
}

#[test]
fn mtp_tree_rank1_presence_penalized_verify_launches_tree_topk_and_compacts_streams() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_dir, qsa_cuda_dir, topk_dir) = tree_pack_dirs();
    let qsa_triton = qsa_kernels();
    let pkg = rank1_package();

    let opts = ExecutorOptions {
        final_head: true,
        head_multi: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        fast_draft_sampling: true,
        fast_presence_topk20: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        max_context: Some(8192),
        slots: Some(4),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        mtp_tree: MtpTreeConfig {
            enabled: true,
            topology: MtpTreeTopology::DeepAsym,
            branch_threshold: 0.80,
            ..MtpTreeConfig::default()
        },
        ..ExecutorOptions::default()
    };
    let mut exec = load_range(&ctx, &pkg, &k8_layer0, &opts).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();
    let sampling = Sampling {
        temperature: 0.7,
        top_p: 0.8,
        top_k: 20,
        presence_penalty: 1.5,
        seed: 42,
        ..Sampling::GREEDY
    };
    exec.set_sampling(req, sampling, 0).unwrap();

    let tree = TreeSpec::preset(MtpTreeTopology::DeepAsym);
    let step_req = DecodeRequest {
        request: req,
        tokens_bf16: vec![0u16; tree.len * HC_WIDTH],
        token_ids: vec![1, 2, 3, 4, 5, 6, 7, 0],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    mock::clear_launches();
    let (_outcome, _timing) = exec
        .step_generation_tree_verify_keep_multi(step_req, tree, None)
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches
            .iter()
            .any(|l| l.name == topk_cuda::SPLIT20_PENALIZED_TREE_KERNEL),
        "presence-penalized tree verify must launch lm_topk20_penalized_tree_split_cuda"
    );
    assert!(
        launches
            .iter()
            .any(|l| l.name == topk_cuda::MERGE20_PENALIZED_KERNEL),
        "presence-penalized tree verify must launch lm_topk20_penalized_merge_cuda"
    );
    assert!(
        exec.last_step_presence_applied.get(),
        "step_generation_tree_verify_keep_multi must record presence_already_applied=true so CPU never double-subtracts presence_penalty"
    );

    // Committing secondary branch [0, 6, 7] with compact_streams = true must enable
    // streams_a compaction (`compact_streams = 1`, `grid.y = num_qsa + 1`).
    mock::clear_launches();
    exec.commit_tree(req, &[0, 6, 7], true).unwrap();
    let commit_launches = mock::launches();
    let qsa_compact = commit_launches
        .iter()
        .find(|l| l.name == qsa_cuda::TREE_COMMIT_COMPACT_KERNEL)
        .expect("rank1 commit_tree must launch qsa_tree_commit_compact_cuda");
    assert_eq!(qsa_compact.grid, [1, 7, 1]); // 6 QSA layers on rank 1 (24..=47) + 1 streams_a block
    assert_eq!(qsa_compact.block, [256, 1, 1]);
}

#[test]
fn mtp_tree_pp2_generator_and_drafter_frontier_round_with_deferred_rank0_commit() {
    mock::reset();
    let ctx0 = context();
    let ctx1 = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_dir, qsa_cuda_dir, topk_dir) = tree_pack_dirs();
    let qsa_triton = qsa_kernels();

    let pkg0 = hybrid_package_through(23, true);
    let pkg1 = rank1_package();
    let embed_dir = embedding_directory();

    let tree_cfg = MtpTreeConfig {
        enabled: true,
        topology: MtpTreeTopology::Bush,
        branch_threshold: 0.80,
        ..MtpTreeConfig::default()
    };

    let opts0 = ExecutorOptions {
        pipeline_payload: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        max_context: Some(4096),
        slots: Some(2),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        mtp_tree: tree_cfg,
        ..ple_options(&pkg0, &embed_dir)
    };
    let opts1 = ExecutorOptions {
        final_head: true,
        head_multi: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        max_context: Some(4096),
        slots: Some(2),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        mtp_tree: tree_cfg,
        ..ExecutorOptions::default()
    };
    let rank0 = load_range(&ctx0, &pkg0, &k8_layer0, &opts0).unwrap();
    let rank1 = load_range(&ctx1, &pkg1, &k8_layer0, &opts1).unwrap();
    let shared_lm_head = rank1.shared_lm_head().expect("rank1 shared lm_head");
    let mut generator = BatchedGenerator::new(rank0, rank1).unwrap();
    assert!(generator.mtp_tree_enabled());

    // Build Layer-48 MTP drafter on ctx1 with --mtp-tree enabled.
    let glue_dir = Directory::new();
    let embed_bytes = embedding_table();
    let norm_embed_bytes = vec![0u8; HIDDEN_SIZE * 2];
    let norm_hidden_bytes = vec![0u8; HC_WIDTH * 2];
    std::fs::write(glue_dir.0.join(EMBEDDING_FILE), &embed_bytes).unwrap();
    std::fs::write(glue_dir.0.join("norm_embed.bin"), &norm_embed_bytes).unwrap();
    std::fs::write(glue_dir.0.join("norm_hidden.bin"), &norm_hidden_bytes).unwrap();
    let glue_records = vec![
        format!(
            "host_tensor {EMBEDDING} bf16 {TEST_VOCAB},{HIDDEN_SIZE} row-major {EMBEDDING_FILE} 0 {} {}",
            embed_bytes.len(),
            digest_hex(sha256(&embed_bytes).as_bytes())
        ),
        format!("provenance {EMBEDDING} host-copy synthetic"),
        format!(
            "host_tensor mtp.pre_fc_norm_embedding.weight bf16 {HIDDEN_SIZE} row-major norm_embed.bin 0 {} {}",
            norm_embed_bytes.len(),
            digest_hex(sha256(&norm_embed_bytes).as_bytes())
        ),
        "provenance mtp.pre_fc_norm_embedding.weight host-copy synthetic".to_owned(),
        format!(
            "host_tensor {MTP_NORM_HIDDEN} bf16 {HC_WIDTH} row-major norm_hidden.bin 0 {} {}",
            norm_hidden_bytes.len(),
            digest_hex(sha256(&norm_hidden_bytes).as_bytes())
        ),
        format!("provenance {MTP_NORM_HIDDEN} host-copy synthetic"),
    ];
    let mtp_pkg = mtp_package(&glue_records);
    let mtp_parsed = ExecutionPackage::parse(&mtp_pkg).unwrap();
    let mtp_validated = mtp_parsed.validate().unwrap();
    let mtp_host =
        Arc::new(HostTensors::open(&mtp_validated.manifest().host_tensors, &glue_dir.0).unwrap());
    let mtp_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        fast_draft_sampling: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        max_context: Some(4096),
        slots: Some(2),
        max_decode_tokens: Some(8),
        mtp_tree: tree_cfg,
        host_tensors: Some(mtp_host.clone()),
        ..ExecutorOptions::default()
    };
    let mut mtp_exec = load_range(&ctx1, &mtp_pkg, &k8_layer0, &mtp_opts).unwrap();
    mtp_exec.install_shared_lm_head(shared_lm_head).unwrap();
    let mut drafter = BatchedMtpDrafter::new(mtp_exec, mtp_host).unwrap();
    assert!(drafter.mtp_tree_config().enabled);

    let req: BatchedRequest = generator.admit().unwrap();
    let d_req = drafter.admit().unwrap();

    // Run 1 tree verify step on PP=2 with deferred Rank-0 tree commit (`fast_commit`).
    let tree = TreeSpec::preset(MtpTreeTopology::Bush);
    let drafts = [0i32, 1, 2, 3, 4, 5, 6];
    let (outcome, multi, _timing) = generator
        .verify_tree_step_timed(req, 0, &drafts, tree, None, true)
        .unwrap();
    assert!(
        generator.has_deferred_rank0_commit(),
        "verify_tree_step_timed with defer_rank0_commit must defer Rank-0 tree commit"
    );
    assert!(!outcome.accepted_path.is_empty());
    assert_eq!(outcome.emitted_tokens.len(), outcome.accepted_path.len());
    // Preview helpers must reflect pending_rank0_tree_commit BEFORE flushing (Neon B9 / Astra B10).
    let pre_flush_pos = generator.rank0_committed_position(req.rank0).unwrap();
    let pre_flush_ctx = generator.rank0_ngram_context(req).unwrap();
    assert_eq!(pre_flush_pos, outcome.accepted_path.len() as i64 - 1);

    // Run Layer-48 tree drafting while flushing Rank-0's deferred tree commit inside `on_post_launch`.
    let emitted_i64: Vec<i64> = outcome
        .emitted_tokens
        .iter()
        .map(|&id| i64::from(id))
        .collect();
    let mut flushed_in_hook = false;
    let (next_drafts, _next_tree, _next_props) = drafter
        .draft_tree_round_with_hooks(
            d_req,
            &emitted_i64,
            None,
            multi,
            7,
            &mut |_, _| {},
            &mut || {
                generator.flush_deferred_rank0_commit()?;
                flushed_in_hook = true;
                Ok(())
            },
        )
        .unwrap();
    assert!(flushed_in_hook);
    assert!(!generator.has_deferred_rank0_commit());
    assert!(!next_drafts.is_empty());
    // Rank 0 committed position & n-gram context after flush must match the pre-flush preview identically!
    assert_eq!(
        generator.rank0_committed_position(req.rank0).unwrap(),
        pre_flush_pos
    );
    assert_eq!(generator.rank0_ngram_context(req).unwrap(), pre_flush_ctx);

    // Multi-accepted-token absorb (`accepted_tokens.len() == 3`) must read top-k row 2 cleanly,
    // and Layer-48 frontier staging at `base_len = 2054` (straddling block 513) must mark
    // `closed_nodes = -2, closed_blocks = 513` so `qsa_select*` never reads uninitialized scores.
    {
        let exec = drafter.executor_mut();
        let bush = TreeSpec::preset(MtpTreeTopology::Bush);
        let frontier_d2 = bush.frontier_levels()[1].clone(); // depth 2 -> d_off = 1 -> rope_pos = 2055
        let ts = exec.tree_scratch.as_mut().expect("tree scratch");
        ts.upload_for_drafter_frontier(&exec.stream, &bush, &frontier_d2, 2054)
            .unwrap();
        exec.stream.synchronize().unwrap();
        assert_eq!(ts.closed_nodes_slice().unwrap()[0], -2);
        assert_eq!(ts.closed_blocks_slice().unwrap()[0], 513);
    }
    let multi3 = generator
        .rank1_executor()
        .device_multi_rows(req.rank1)
        .unwrap()
        .prefix(3)
        .unwrap();
    let (drafts3, _, _) = drafter
        .draft_tree_round_with_hooks(
            d_req,
            &[0, 1, 2],
            None,
            multi3,
            7,
            &mut |_, _| {},
            &mut || Ok(()),
        )
        .unwrap();
    assert!(!drafts3.is_empty());

    generator.release(req).unwrap();
    drafter.release(d_req).unwrap();
}

#[test]
fn mtp_prefill_cache_only_stops_after_qsa_index_ring_write() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let qsa_triton = qsa_kernels();
    let r1_pkg = rank1_package();
    let r1_opts = ExecutorOptions {
        final_head: true,
        qsa_kernels: Some(qsa_triton.0.clone()),
        max_context: Some(8192),
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let rank1 = load_range(&ctx, &r1_pkg, &k8_layer0, &r1_opts).unwrap();
    let shared_lm_head = rank1.shared_lm_head().expect("rank1 shared lm_head");

    let pkg = mtp_package(&[]);
    let opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        qsa_kernels: Some(qsa_triton.0.clone()),
        mtp_prefill_cache_only: true,
        max_context: Some(8192),
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let mut exec = load_range(&ctx, &pkg, &k8_layer0, &opts).unwrap();
    exec.install_shared_lm_head(shared_lm_head).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    let chunk = DecodeRequest {
        request: req,
        tokens_bf16: Vec::new(),
        token_ids: Vec::new(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: Some(MtpGlueInput {
            normed_embed_bf16: vec![0u16; 16 * HIDDEN_SIZE],
            hidden: MtpHidden::HostNormed(vec![0u16; 16 * HC_WIDTH]),
        }),
        device_inputs: false,
    };

    // 1) Non-final prefill chunk (`skip_prefill_lm_head = true`): must run up through
    //    `qsa_index_ring_write` and skip scores/select/attention/MoE/FinalHC/lm_head.
    mock::clear_launches();
    exec.set_skip_prefill_lm_head(true);
    exec.step_generation_prefill_timed(&[chunk.clone()])
        .unwrap();
    exec.commit(req, 15).unwrap();
    let cache_only_names: Vec<String> = mock::launches().into_iter().map(|l| l.name).collect();
    assert!(
        cache_only_names
            .iter()
            .any(|n| n.contains("qsa_qk_norm_rope_cache")),
        "cache-only prefill must write KV cache: {cache_only_names:?}"
    );
    assert!(
        cache_only_names
            .iter()
            .any(|n| n.contains("qsa_index_ring_write")),
        "cache-only prefill must write QSA ring cache: {cache_only_names:?}"
    );
    for forbidden in [
        "qsa_index_scores",
        "qsa_select",
        "qsa_attention",
        "router_top10",
        "moe_gemm",
        "lm_argmax",
    ] {
        assert!(
            !cache_only_names.iter().any(|n| n.contains(forbidden)),
            "cache-only prefill must skip {forbidden}; saw: {cache_only_names:?}"
        );
    }

    // 2) Final prefill chunk (`skip_prefill_lm_head = false`): must still run full Layer 48 + lm_head.
    mock::clear_launches();
    exec.set_skip_prefill_lm_head(false);
    exec.step_generation_prefill_timed(&[chunk]).unwrap();
    exec.commit(req, 15).unwrap();
    let full_names: Vec<String> = mock::launches().into_iter().map(|l| l.name).collect();
    assert!(
        full_names.iter().any(|n| n.contains("lm_argmax")),
        "final prefill chunk must still run full head: {full_names:?}"
    );
}

#[test]
fn commit_tree_records_sync_event_for_streams_compaction() {
    mock::reset();
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let (gdn_dir, qsa_cuda_dir, topk_dir) = tree_pack_dirs();
    let qsa_triton = qsa_kernels();
    let pkg = rank1_package();

    let opts = ExecutorOptions {
        final_head: true,
        head_multi: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        fast_draft_sampling: true,
        fast_presence_topk20: true,
        topk_cuda_kernels: Some(topk_dir.0.clone()),
        max_context: Some(8192),
        slots: Some(4),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        mtp_tree: MtpTreeConfig {
            enabled: true,
            topology: MtpTreeTopology::Fork5,
            branch_threshold: 0.80,
            single_graph: true,
            deep_sampled: true,
            ..MtpTreeConfig::default()
        },
        ..ExecutorOptions::default()
    };
    let mut exec = load_range(&ctx, &pkg, &k8_layer0, &opts).unwrap();
    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    let tree = TreeSpec::preset(MtpTreeTopology::Fork5);
    let step_req = DecodeRequest {
        request: req,
        tokens_bf16: vec![0u16; tree.len * HC_WIDTH],
        token_ids: vec![1, 2, 3, 4, 5],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    let (_outcome, _timing) = exec
        .step_generation_tree_verify_keep_multi(step_req, tree, None)
        .unwrap();
    // Secondary branch `[0, 4]` triggers streams_a compaction and records a SyncEvent.
    assert!(exec.take_tree_streams_compact_event().is_none());
    exec.commit_tree(req, &[0, 4], true).unwrap();
    let ev = exec
        .take_tree_streams_compact_event()
        .expect("secondary-branch commit_tree must record SyncEvent for drafter stream");
    // Event is consumed once.
    assert!(exec.take_tree_streams_compact_event().is_none());
    exec.wait_stream_event_raw(ev).unwrap();
}
