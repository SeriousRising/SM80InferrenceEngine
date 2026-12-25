//! Comprehensive unit and mock-driver E2E tests for the pure native Rust + SM80
//! CUDA `Qwen4-35B-A3B-Dflash2` drafter, target tap hooks, and serving backend.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::cuda::cublaslt::mock as blas_mock;
use crate::cuda::ffi::mock;
use crate::cuda::{Blas, Context};
use crate::executor::cuda_pack_test::{TempDir, entry, write_pack};
use crate::executor::generate::SingleRankGenerator;
use crate::executor::qwen4_35b_tests::synthetic_qwen4_executor;
use crate::executor::sample::{self, Sampling, TOP_K_MAX};
use crate::executor::small_gemm_cuda::SmallGemmCudaBackend;
use crate::executor::topk_cuda::TopkCudaBackend;
use crate::executor::{Layer0Executor, SharedLmHead};
use crate::serve::engine::{
    BatchBackend, BatchEvent, BatchedEngine, BatchedScheduler, SingleRankDFlash2Backend,
    build_dflash2_proposals,
};

use super::kernels::{
    DFLASH2_CUBIN_NAME, DFLASH2_KERNEL_NAMES, DFlash2KernelManifest, DFlash2KernelPack,
    K_ATTN_CAUSAL_SWA_MERGE, K_ATTN_CAUSAL_SWA_SPLIT, K_EMBED_BLOCK, K_GCONV_FINISH,
    K_GCONV_FINISH_ADD_RMSNORM, K_GCONV_PREPARE, K_K_NORM_ROPE_RING_WRITE, K_QK_NORM_ROPE_BLOCK,
    K_RMSNORM, K_SELECTOR_WALK, K_SILU_MUL,
};
use super::package::{
    DFLASH2_EXPECTED_TENSOR_COUNT, DFLASH2_HIDDEN_SIZE, DFLASH2_MODEL_TYPE, DFLASH2_NUM_LAYERS,
    DFLASH2_PACKAGE_FORMAT, DFLASH2_QSA_DEFAULT_MIN_CTX, DFLASH2_QSA_SIDECAR_TENSOR_COUNT,
    DFLASH2_SELECTOR_TOP_K, DFLASH2_SLIDING_WINDOW, DFLASH2_STEPS, DFLASH2_TARGET_LAYER_IDS,
    DFLASH2_VOCAB_SIZE, DFlash2Config, DFlash2Manifest, DFlash2Weights,
    expected_qsa_sidecar_tensor_shapes, expected_tensor_shapes,
};
use super::{DFlash2LmHead, Qwen4DFlash2Drafter};

/// Appends BF16 tensors of these shapes to the weights file `manifest` describes.
fn append_tensors(manifest: &mut Value, shapes: &BTreeMap<String, Vec<usize>>) {
    for (name, shape) in shapes {
        let offset = manifest["weights_bytes"].as_u64().unwrap();
        let nbytes = 2 * shape.iter().product::<usize>() as u64;
        manifest["tensors"][name] = json!({
            "dtype": "bf16",
            "shape": shape,
            "offset": offset,
            "nbytes": nbytes,
            "sha256": "aa".repeat(32),
        });
        manifest["weights_bytes"] = json!(offset + nbytes);
    }
}

fn build_valid_dflash2_manifest_json() -> Value {
    let mut manifest = json!({
        "format": DFLASH2_PACKAGE_FORMAT,
        "model_type": DFLASH2_MODEL_TYPE,
        "config_sha256": "11".repeat(32),
        "weights_file": "model.safetensors",
        "weights_sha256": "22".repeat(32),
        "weights_bytes": 256,
        "config": {
            "layers": 5,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "is_causal": true,
            "block_size": 8,
            "steps": 7,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
        },
        "tensors": {},
    });
    append_tensors(&mut manifest, &expected_tensor_shapes());
    manifest
}

fn mock_dflash2_kernels() -> Vec<Value> {
    vec![
        entry(
            K_RMSNORM,
            &[
                ("x", "*bf16"),
                ("w", "*bf16"),
                ("out", "*bf16"),
                ("rows", "u32"),
            ],
            "(rows, 1, 1)",
            8,
            json!({"H": 2048}),
        ),
        entry(
            super::kernels::K_ADD_RMSNORM,
            &[
                ("h", "*bf16"),
                ("residual", "*bf16"),
                ("w", "*bf16"),
                ("out", "*bf16"),
                ("rows", "u32"),
            ],
            "(rows, 1, 1)",
            8,
            json!({"H": 2048}),
        ),
        entry(
            K_GCONV_PREPARE,
            &[
                ("x", "*bf16"),
                ("coef", "*bf16"),
                ("base_side0", "*bf16"),
                ("out", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 8, 1)",
            8,
            json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
        ),
        entry(
            K_GCONV_FINISH,
            &[
                ("x", "*bf16"),
                ("coef", "*bf16"),
                ("base_side1", "*bf16"),
                ("out", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 8, 1)",
            8,
            json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
        ),
        entry(
            K_GCONV_FINISH_ADD_RMSNORM,
            &[
                ("x", "*bf16"),
                ("coef", "*bf16"),
                ("base_side1", "*bf16"),
                ("residual", "*bf16"),
                ("w", "*bf16"),
                ("out", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 8, 1)",
            8,
            json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
        ),
        entry(
            K_K_NORM_ROPE_RING_WRITE,
            &[
                ("kv_in", "*bf16"),
                ("k_norm_w", "*bf16"),
                ("slots", "*u32"),
                ("positions", "*u32"),
                ("k_ring", "*bf16"),
                ("v_ring", "*bf16"),
                ("layer_idx", "u32"),
                ("num_layers", "u32"),
                ("rows", "u32"),
            ],
            "(rows, 1, 1)",
            2,
            json!({"KV_HEADS": 2, "D": 128, "WINDOW": 2048}),
        ),
        entry(
            K_QK_NORM_ROPE_BLOCK,
            &[
                ("qkv_in_out", "*bf16"),
                ("q_norm_w", "*bf16"),
                ("k_norm_w", "*bf16"),
                ("positions", "*u32"),
                ("rows", "u32"),
            ],
            "(rows, 18, 1)",
            4,
            json!({"Q_HEADS": 16, "KV_HEADS": 2, "D": 128}),
        ),
        entry(
            K_ATTN_CAUSAL_SWA_SPLIT,
            &[
                ("qkv_block", "*bf16"),
                ("k_ring", "*bf16"),
                ("v_ring", "*bf16"),
                ("slots", "*u32"),
                ("anchor_positions", "*u32"),
                ("ctx_lens", "*u32"),
                ("layer_idx", "u32"),
                ("num_layers", "u32"),
                ("splits", "u32"),
                ("partial_out", "*fp32"),
                ("partial_lse", "*fp32"),
                ("batch", "u32"),
            ],
            "(batch * 2 * splits, 8, 1)",
            8,
            json!({"Q_HEADS": 16, "KV_HEADS": 2, "D": 128, "WINDOW": 2048, "BLOCK": 8, "MAX_SPLITS": 16}),
        ),
        entry(
            K_ATTN_CAUSAL_SWA_MERGE,
            &[
                ("partial_out", "*fp32"),
                ("partial_lse", "*fp32"),
                ("out", "*bf16"),
                ("splits", "u32"),
                ("batch", "u32"),
            ],
            "(batch * 8, 16, 1)",
            4,
            json!({"Q_HEADS": 16, "D": 128, "BLOCK": 8, "MAX_SPLITS": 16}),
        ),
        entry(
            K_SILU_MUL,
            &[("gate_up", "*bf16"), ("out", "*bf16"), ("rows", "u32")],
            "(rows, 3, 1)",
            8,
            json!({"INTER": 6144}),
        ),
        entry(
            K_EMBED_BLOCK,
            &[
                ("embed_table", "*bf16"),
                ("anchors", "*u32"),
                ("out", "*bf16"),
                ("mask_token_id", "u32"),
                ("batch", "u32"),
            ],
            "(batch, 8, 1)",
            8,
            json!({"H": 2048, "BLOCK": 8}),
        ),
        entry(
            K_SELECTOR_WALK,
            &[
                ("pred_cb", "*bf16"),
                ("succ_cb", "*bf16"),
                ("hp", "*bf16"),
                ("anchors", "*u32"),
                ("cand_ids", "*u32"),
                ("unary_vals", "*fp32"),
                ("uniforms", "*fp32"),
                ("temperatures", "*fp32"),
                ("greedy_mask", "*u8"),
                ("draft_tokens_out", "*u32"),
                ("q_rows_out", "*fp32"),
                ("batch", "u32"),
            ],
            "(batch, 1, 1)",
            8,
            json!({"RANK": 256, "TOPK": 16, "STEPS": 7}),
        ),
    ]
}

fn write_mock_dflash2_kernel_pack(dir: &Path) {
    write_pack(dir, DFLASH2_CUBIN_NAME, mock_dflash2_kernels());
}

fn build_mock_drafter<'ctx>(
    ctx: &'ctx Context,
    slots: usize,
) -> (Qwen4DFlash2Drafter<'ctx>, [TempDir; 3]) {
    let kdir = TempDir::new("dflash2_kernels");
    write_mock_dflash2_kernel_pack(&kdir.0);
    let kernel_pack = DFlash2KernelPack::load(ctx, &kdir.0).unwrap();

    let topk_dir = TempDir::new("topk_q4");
    crate::executor::topk_cuda::write_mock_pack_v8(&topk_dir.0);
    let topk = TopkCudaBackend::load(ctx, &topk_dir.0).unwrap();

    let small_gemm_dir = TempDir::new("small_gemm");
    crate::executor::small_gemm_cuda::write_mock_pack(&small_gemm_dir.0);
    let small_gemm = SmallGemmCudaBackend::load(ctx, &small_gemm_dir.0).unwrap();

    let weights = DFlash2Weights::allocate_mock(ctx).unwrap();
    let lm_head_buf = ctx
        .allocate::<u16>(DFLASH2_VOCAB_SIZE * DFLASH2_HIDDEN_SIZE)
        .unwrap();
    let lm_head = SharedLmHead::from_buffer(lm_head_buf);
    let blas = Blas::with_library(ctx, blas_mock::library()).unwrap();
    let stream = ctx.stream().unwrap();

    let drafter = Qwen4DFlash2Drafter::new(
        ctx,
        stream,
        blas,
        kernel_pack,
        weights,
        DFlash2LmHead::Bf16(lm_head),
        None,
        topk,
        Some(small_gemm),
        None,
        None,
        DFLASH2_QSA_DEFAULT_MIN_CTX,
        slots,
        slots,
        64,
        true,
        false,
        false,
    )
    .unwrap();
    (drafter, [kdir, topk_dir, small_gemm_dir])
}

#[test]
fn package_manifest_validates_81_tensors_and_rejects_corruption() {
    let valid_json = build_valid_dflash2_manifest_json();
    let manifest = DFlash2Manifest::parse(&valid_json.to_string()).unwrap();
    assert_eq!(manifest.tensors.len(), DFLASH2_EXPECTED_TENSOR_COUNT);
    assert_eq!(manifest.config, DFlash2Config::qwen4_35b_a3b());
    assert_eq!(
        manifest.config.target_layers_array().unwrap(),
        DFLASH2_TARGET_LAYER_IDS
    );

    // 1. Bad format
    let mut bad = valid_json.clone();
    bad["format"] = json!("sm80-dflash2/v2");
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 2. Bad model_type
    let mut bad = valid_json.clone();
    bad["model_type"] = json!("qwen3_dflash2");
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 3. Non-causal rejected
    let mut bad = valid_json.clone();
    bad["config"]["is_causal"] = json!(false);
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 4. Wrong target_layer_ids
    let mut bad = valid_json.clone();
    bad["config"]["target_layer_ids"] = json!([5, 15, 25, 35, 45]);
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 5. Missing tensor (80 instead of 81)
    let mut bad = valid_json.clone();
    bad["tensors"].as_object_mut().unwrap().remove("fc.weight");
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 6. Wrong tensor dtype
    let mut bad = valid_json.clone();
    bad["tensors"]["fc.weight"]["dtype"] = json!("fp16");
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 7. Wrong tensor shape
    let mut bad = valid_json.clone();
    bad["tensors"]["fc.weight"]["shape"] = json!([2048, 8192]);
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 8. Out-of-bounds offset + nbytes > weights_bytes
    let mut bad = valid_json.clone();
    bad["weights_bytes"] = json!(1024);
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 9. Odd (unaligned) offset
    let mut bad = valid_json.clone();
    bad["tensors"]["norm.weight"]["offset"] = json!(257);
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // 10. Unsafe weights_file path traversal
    for unsafe_path in ["../evil.safetensors", "/etc/passwd", ""] {
        let mut bad = valid_json.clone();
        bad["weights_file"] = json!(unsafe_path);
        assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());
    }
}

#[test]
fn kernel_pack_abi_validation_and_cubin_hash_verification() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();

    // 1. Valid pack.
    let dir = TempDir::new("kpack");
    write_mock_dflash2_kernel_pack(&dir.0);
    let pack = DFlash2KernelPack::load(&ctx, &dir.0).unwrap();
    for name in DFLASH2_KERNEL_NAMES {
        let _ = pack.function(name);
    }

    // 2. Cubin SHA-256 mismatch rejected.
    std::fs::write(dir.0.join(DFLASH2_CUBIN_NAME), b"tampered cubin").unwrap();
    assert!(DFlash2KernelPack::load(&ctx, &dir.0).is_err());

    // 3. Negative manifest cases.
    let manifest = std::fs::read(dir.0.join("manifest.json")).unwrap();
    let base: Value = serde_json::from_slice(&manifest).unwrap();

    // Wrong format
    let mut bad = base.clone();
    bad["format"] = json!("sm80-triton-kernels/v1");
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Non-SM80 architecture
    let mut bad = base.clone();
    bad["target"]["architecture"] = json!(89);
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Missing kernel (11 instead of 12)
    let mut bad = base.clone();
    bad["kernels"].as_array_mut().unwrap().pop();
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Wrong num_warps
    let mut bad = base.clone();
    bad["kernels"][0]["num_warps"] = json!(4);
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Wrong constexpr
    let mut bad = base.clone();
    bad["kernels"][0]["constexprs"]["H"] = json!(2560);
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Wrong grid
    let mut bad = base.clone();
    bad["kernels"][3]["grid"] = json!("(batch, 16, 1)");
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Wrong argument count
    let mut bad = base.clone();
    bad["kernels"][1]["arguments"].as_array_mut().unwrap().pop();
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Wrong element width of the selector's uniforms and greedy mask
    for (index, name, wrong) in [(6, "uniforms", "*fp64"), (8, "greedy_mask", "*u32")] {
        let mut bad = base.clone();
        let selector = bad["kernels"].as_array_mut().unwrap().last_mut().unwrap();
        assert_eq!(selector["arguments"][index]["name"], name);
        selector["arguments"][index]["type"] = json!(wrong);
        assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());
    }
}

#[test]
fn kernel_pack_ignores_retired_entries() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let dir = TempDir::new("kpack_retired");
    let mut entries = mock_dflash2_kernels();
    entries.push(entry(
        "dflash2_hc_combine_mean_2048_cuda",
        &[],
        "(rows, 1, 1)",
        8,
        json!({}),
    ));
    write_pack(&dir.0, DFLASH2_CUBIN_NAME, entries);
    DFlash2KernelPack::load(&ctx, &dir.0).unwrap();
}

#[test]
fn target_hidden_taps_opt_in_copies_five_layers_and_captures_in_graph() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (mut exec, _dirs) = synthetic_qwen4_executor(&ctx, "qwen4_moe", 4, true);

    // Disabled by default: 0 B overhead and no buffer.
    assert!(!exec.dflash2_taps_enabled());
    assert!(exec.dflash2_taps_buffer().is_none());

    // Duplicate tap layer rejected.
    assert!(exec.enable_dflash2_taps([19, 19, 27, 31, 35]).is_err());

    // Enable on canonical layers [19, 23, 27, 31, 35].
    exec.enable_dflash2_taps(DFLASH2_TARGET_LAYER_IDS).unwrap();
    assert!(exec.dflash2_taps_enabled());
    assert_eq!(
        exec.dflash2_taps_buffer().unwrap().len(),
        exec.max_step_tokens() * 5 * DFLASH2_HIDDEN_SIZE
    );

    // (tap index, rows) of every copy into the tap buffer.
    let tap_copies = |exec: &Layer0Executor<'_>, copies: Vec<mock::DeviceCopy>| {
        let taps = exec.dflash2_taps_buffer().unwrap();
        let range = taps.address()..taps.address() + taps.byte_len() as u64;
        copies
            .iter()
            .filter(|copy| range.contains(&copy.destination))
            .map(|copy| {
                let offset = (copy.destination - range.start) as usize;
                (offset / (DFLASH2_HIDDEN_SIZE * 2), copy.rows)
            })
            .collect::<Vec<_>>()
    };
    let five_taps = |rows: usize| (0..5).map(|tap| (tap, rows)).collect::<Vec<_>>();

    let mut generator = SingleRankGenerator::new(exec).unwrap();
    let req = generator.admit().unwrap();

    // Step 1: 4-token prefill with cuda_graph=true captures and replays the 5 attn_mix taps.
    let _tok = generator.prefill_chunk(req, &[1, 2, 3, 4]).unwrap();
    assert_eq!(generator.executor().graph_bucket_count(), 1);
    assert_eq!(
        tap_copies(generator.executor(), mock::captured_copies()),
        five_taps(4)
    );

    // Step 2: first 1-token decode captures the 1-token graph bucket.
    let _ = generator.decode_step(&[(req, 5)]).unwrap();
    assert_eq!(generator.executor().graph_bucket_count(), 2);
    assert_eq!(
        tap_copies(generator.executor(), mock::captured_copies()),
        five_taps(1)
    );

    // Step 3: second 1-token decode replays the cached graph via cuGraphLaunch ->
    // 0 eager tap copies and graph replay count increments!
    mock::clear_device_copies();
    let _ = generator.decode_step(&[(req, 6)]).unwrap();
    assert_eq!(generator.executor().graph_bucket_count(), 2);
    assert!(tap_copies(generator.executor(), mock::device_copies()).is_empty());
    let counts = generator.executor().graph_step_counts();
    assert!(
        counts.values().any(|c| c.replayed >= 1),
        "expected at least one CUDA graph replay: {counts:?}"
    );
    generator.release(req).unwrap();

    // Eager mode (cuda_graph=false) copies exactly 5 taps per step.
    let (mut eager_exec, _eager_dirs) = synthetic_qwen4_executor(&ctx, "qwen4_moe", 2, false);
    eager_exec
        .enable_dflash2_taps(DFLASH2_TARGET_LAYER_IDS)
        .unwrap();
    let mut eager_gen = SingleRankGenerator::new(eager_exec).unwrap();
    let req2 = eager_gen.admit().unwrap();
    mock::clear_device_copies();
    let _ = eager_gen.prefill_chunk(req2, &[1, 2, 3]).unwrap();
    assert_eq!(
        tap_copies(eager_gen.executor(), mock::device_copies()),
        five_taps(3)
    );
    eager_gen.release(req2).unwrap();
}

#[test]
fn drafter_project_draft_graph_small_gemm_and_fork() {
    mock::reset();
    blas_mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (mut drafter, _dirs) = build_mock_drafter(&ctx, 4);
    // Without the split-K tile for small N: that has its own branch in the drafter.
    let small_gemm_launches = || {
        mock::launches()
            .iter()
            .filter(|launch| launch.name.starts_with("bf16_gemm_tc_m8_n8"))
            .count()
    };
    let blas_gemm_launches = || blas_mock::matmul_algorithms().len();
    assert_eq!(drafter.slot_ctx_len(0).unwrap(), 0);

    // 1. Contiguous zero-copy projection on slot 0 (6 tokens at positions 0..6).
    let taps_buf = ctx
        .allocate::<u16>(32 * 5 * DFLASH2_HIDDEN_SIZE)
        .unwrap();
    drafter
        .project_contiguous_rows(&taps_buf, 0, &[0; 6], &[0, 1, 2, 3, 4, 5])
        .unwrap();
    assert_eq!(drafter.slot_ctx_len(0).unwrap(), 6);
    assert!(
        small_gemm_launches() > 0,
        "M=6 <= 8 projection should route through SmallGemmCudaBackend"
    );

    // 2. Non-contiguous batched projection (slot 0 rows 0..3 + slot 1 rows 8..12).
    drafter
        .project_committed_rows(
            &taps_buf,
            &[(0, 3), (8, 4)],
            &[0, 0, 0, 1, 1, 1, 1],
            &[6, 7, 8, 0, 1, 2, 3],
        )
        .unwrap();
    assert_eq!(drafter.slot_ctx_len(0).unwrap(), 9);
    assert_eq!(drafter.slot_ctx_len(1).unwrap(), 4);

    // 3. B=1 draft_block runs eager warmup + captures CUDA graph on first call and replays on second call.
    let small_before = small_gemm_launches();
    let blas_before = blas_gemm_launches();
    let out1 = drafter
        .draft_block(&[0], &[42], &[9], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(out1.draft_tokens.len(), 1);
    assert_eq!(out1.q_rows.len(), 1);
    assert_eq!(drafter.graph_bucket_count(), 1);
    assert_eq!(drafter.graph_replays(), 0);
    assert!(
        small_gemm_launches() > small_before,
        "B=1 (M=8/M=7) dense projections should use SmallGemmCudaBackend"
    );
    assert!(
        blas_gemm_launches() > blas_before,
        "lm_head should still run on cuBLASLt"
    );

    // Second B=1 draft at same (batch=1, splits=1) bucket hits cached graph with 0 new buckets.
    let _ = drafter
        .draft_block(&[0], &[43], &[10], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_bucket_count(), 1);
    assert_eq!(drafter.graph_replays(), 1);

    // 4. B=2 draft_block warms up + captures a second graph bucket and uses cuBLASLt for M=16 > 8.
    let small_b2_before = small_gemm_launches();
    let blas_b2_before = blas_gemm_launches();
    let out_b2 = drafter
        .draft_block(
            &[0, 1],
            &[44, 55],
            &[11, 4],
            &[true, false],
            &[0.0, 0.8],
            &[[0.0; DFLASH2_STEPS], [0.25; DFLASH2_STEPS]],
        )
        .unwrap();
    assert_eq!(out_b2.draft_tokens.len(), 2);
    assert_eq!(out_b2.q_rows.len(), 2);
    assert_eq!(out_b2.cand_ids.len(), 2);
    assert_eq!(drafter.graph_bucket_count(), 2);
    assert_eq!(drafter.graph_replays(), 1);
    assert_eq!(
        small_gemm_launches(),
        small_b2_before,
        "B=2 (M=16/M=14 > 8) should fall back to cuBLASLt"
    );
    assert!(blas_gemm_launches() > blas_b2_before);

    // 5. fork_slot (< WINDOW strided D2D) and full-ring fork (>= WINDOW).
    drafter.fork_slot(0, 2, 9).unwrap();
    assert_eq!(drafter.slot_ctx_len(2).unwrap(), 9);
    assert!(drafter.fork_slot(2, 3, 10).is_err());

    // Project a position >= WINDOW (2048) to exercise full-ring fork_slot path.
    drafter
        .project_contiguous_rows(&taps_buf, 0, &[0], &[DFLASH2_SLIDING_WINDOW as u32 + 10])
        .unwrap();
    assert_eq!(
        drafter.slot_ctx_len(0).unwrap(),
        DFLASH2_SLIDING_WINDOW + 11
    );
    drafter
        .fork_slot(0, 3, DFLASH2_SLIDING_WINDOW + 11)
        .unwrap();
    assert_eq!(
        drafter.slot_ctx_len(3).unwrap(),
        DFLASH2_SLIDING_WINDOW + 11
    );

    drafter.release_slot(3).unwrap();
    assert_eq!(drafter.slot_ctx_len(3).unwrap(), 0);
}

#[test]
fn build_dflash2_proposals_normalizes_deduplicates_and_verifies_losslessly() {
    let drafts = [10u32, 20, 30, 40, 50, 60, 70];
    let mut cand_ids = [[0u32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS];
    let mut q_rows = [[0.0f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS];
    for s in 0..DFLASH2_STEPS {
        // Intentional duplicate candidate ID at k=0 and k=1 to verify deduplication.
        cand_ids[s][0] = drafts[s];
        cand_ids[s][1] = drafts[s];
        cand_ids[s][2] = drafts[s] + 1;
        q_rows[s][0] = 0.25;
        q_rows[s][1] = 0.25;
        q_rows[s][2] = 0.50;
    }
    let props = build_dflash2_proposals(100, &drafts, &cand_ids, &q_rows, 5);
    assert_eq!(props.len(), 5);
    for (s, prop) in props.iter().enumerate() {
        assert_eq!(prop.position, 101 + s as u64);
        assert_eq!(prop.token, drafts[s] as i32);
        assert_eq!(prop.q.len(), 2);
        let drawn = prop.q.iter().find(|(id, _)| *id == prop.token).unwrap();
        assert!((drawn.1 - 0.5).abs() < 1e-6);
    }

    // Verify lossless speculative acceptance using sample::verify:
    // when target p puts 100% mass on draft token 10, sample::verify always accepts 10.
    let sampling = Sampling {
        temperature: 0.7,
        top_k: 16,
        top_p: 0.95,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 7,
    };
    let mut logits = vec![-1e4f32; TOP_K_MAX];
    let mut ids = vec![99i32; TOP_K_MAX];
    logits[0] = 20.0;
    ids[0] = 10;
    let verified = sample::verify(&logits, &ids, 10, &sampling, 101, |_| 0, Some(&props[0]));
    assert_eq!(verified, 10);

    // Degenerate all-zero q_rows safely returns empty proposals so SlotSampler falls back to Plain.
    let zero_q = [[0.0f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS];
    assert!(build_dflash2_proposals(100, &drafts, &cand_ids, &zero_q, 7).is_empty());
}

#[test]
fn single_rank_dflash2_backend_and_batched_scheduler_e2e_greedy_and_sampled() {
    mock::reset();
    blas_mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();

    // Build mock 40-layer Qwen4-35B-A3B target with DFlash2 taps enabled (5-token verify width = 1 anchor + 4 drafts).
    let (mut exec, _dirs) = synthetic_qwen4_executor(&ctx, "qwen4_moe", 8, false);
    let (drafter, _drafter_dirs) = build_mock_drafter(&ctx, 8);
    exec.enable_dflash2_taps(DFLASH2_TARGET_LAYER_IDS).unwrap();

    let argmax_addr = exec.head_argmax_address();
    let (draft_tok_addr, q_rows_addr, cand_ids_addr) = drafter.draft_output_addresses();

    let generator = SingleRankGenerator::new(exec).unwrap();
    let backend = SingleRankDFlash2Backend::new(generator, drafter, 4).unwrap();
    assert_eq!(backend.draft_count(), 4);

    let mut scheduler = BatchedScheduler::new(backend, 2, 16, 1024, vec![999])
        .with_batched_prefill(true)
        .with_prefix_cache_options(2, false, false);

    // Helper to queue mock DFlash2 outputs for a batch of size `b`.
    let queue_draft = |drafts_per_req: &[[u32; DFLASH2_STEPS]]| {
        let mut tok_bytes = Vec::new();
        let mut q_bytes = Vec::new();
        let mut cand_bytes = Vec::new();
        for drafts in drafts_per_req {
            for &t in drafts {
                tok_bytes.extend_from_slice(&t.to_le_bytes());
                // Put valid probability 1.0 on the drafted token at k=0 so Proposal is valid.
                q_bytes.extend_from_slice(&1.0f32.to_le_bytes());
                cand_bytes.extend_from_slice(&(t as i32).to_le_bytes());
                for k in 1..DFLASH2_SELECTOR_TOP_K {
                    q_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                    cand_bytes.extend_from_slice(&((t as i32) + k as i32).to_le_bytes());
                }
            }
        }
        mock::queue_download_contents(draft_tok_addr, tok_bytes);
        mock::queue_download_contents(q_rows_addr, q_bytes);
        mock::queue_download_contents(cand_ids_addr, cand_bytes);
    };
    let queue_argmax = |ids: &[i32]| {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        mock::queue_download_contents(argmax_addr, bytes);
    };

    // --- 1. Solo greedy request: 4-token prompt, prefill emits 1, then verify accepts 2 + bonus ---
    // Prefill emits token 5; drafter proposes [6, 7, 8, 9, 10, 11, 12].
    queue_argmax(&[0, 0, 0, 5]);
    queue_draft(&[[6, 7, 8, 9, 10, 11, 12]]);
    // Verify step: 5 rows (1 anchor + 4 drafts); target argmax agrees with [6, 7], disagrees at draft[2]
    // -> emits [6, 7, 13] (accepted=2). max_tokens = 4 -> total emitted = [5, 6, 7, 13] -> finishes!
    queue_argmax(&[6, 7, 13, 0, 0]);

    scheduler.submit(1, vec![1, 2, 3, 4], 4).unwrap();

    let mut emitted_req1 = Vec::new();
    let mut finished_req1 = false;
    let mut events = Vec::new();
    while !scheduler.is_idle() {
        events.clear();
        scheduler.step(&mut events).unwrap();
        for ev in &events {
            match *ev {
                BatchEvent::Token { id: 1, token } => emitted_req1.push(token),
                BatchEvent::Finished { id: 1, .. } => finished_req1 = true,
                BatchEvent::Failed { id, .. } => panic!("unexpected failure for req {id}"),
                _ => {}
            }
        }
    }
    assert!(finished_req1);
    assert_eq!(emitted_req1, vec![5, 6, 7, 13]);
    assert_eq!(scheduler.backend().stats().rounds, 1);
    assert_eq!(scheduler.backend().stats().accepted_drafts, 2);
    assert_eq!(scheduler.backend().stats().emitted_tokens, 3);

    // --- 2. Batched B=2: one greedy request + one sampled request (temperature=0.7) ---
    let sampled_cfg = Sampling {
        temperature: 0.7,
        top_k: 16,
        top_p: 0.95,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 1234,
    };
    scheduler.submit(2, vec![1, 2, 3, 4, 5], 3).unwrap();
    scheduler
        .submit_sampled(3, vec![6, 7, 8, 9], 3, sampled_cfg)
        .unwrap();

    // Queue batched prefill argmax (9 total rows: req2 has 5, req3 has 4) + batched draft outputs.
    queue_argmax(&[0, 0, 0, 0, 10, 0, 0, 0, 11]);
    queue_draft(&[
        [12, 13, 14, 15, 1, 2, 3],
        [4, 5, 6, 7, 8, 9, 10],
    ]);
    // Queue batched verify argmax (10 total rows: 5 for req2, 5 for req3).
    // req2 (greedy): accepts [12] + bonus 14 -> [10, 12, 14] (len 3 -> done).
    // req3 (sampled): emits 2 more tokens and finishes at max_tokens = 3.
    queue_argmax(&[12, 14, 0, 0, 0, 4, 5, 6, 7, 8]);

    let mut emitted_2 = Vec::new();
    let mut emitted_3 = Vec::new();
    let mut done_2 = false;
    let mut done_3 = false;
    let mut guard = 0usize;
    while !scheduler.is_idle() {
        guard += 1;
        assert!(guard < 32, "batched scheduler failed to terminate");
        if guard >= 2 {
            queue_draft(&[[4, 5, 6, 7, 8, 9, 10]]);
            queue_argmax(&[4, 5, 6, 7, 8]);
        }
        events.clear();
        scheduler.step(&mut events).unwrap();
        for ev in &events {
            match *ev {
                BatchEvent::Token { id: 2, token } => emitted_2.push(token),
                BatchEvent::Token { id: 3, token } => emitted_3.push(token),
                BatchEvent::Finished { id: 2, .. } => done_2 = true,
                BatchEvent::Finished { id: 3, .. } => done_3 = true,
                BatchEvent::Failed { id, .. } => panic!("unexpected failure for req {id}"),
                _ => {}
            }
        }
    }
    assert!(done_2);
    assert!(done_3);
    assert_eq!(emitted_2, vec![10, 12, 14]);
    assert_eq!(emitted_3.len(), 3);
    assert!(scheduler.backend().drafter().graph_bucket_count() >= 1);
    assert!(scheduler.backend().drafter().graph_replays() >= 1);
}

fn write_mock_dflash2_18_kernel_pack(dir: &Path) {
    let mut kernels = mock_dflash2_kernels();
    kernels.extend([
        entry(
            "dflash2_mtp_fusion_prep_2048_cuda",
            &[
                ("res_buf", "*bf16"),
                ("prev_hidden", "*bf16"),
                ("slots", "*i32"),
                ("enorm_w", "*bf16"),
                ("hnorm_w", "*bf16"),
                ("out_4096", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 1, 1)",
            8,
            json!({"H": 2048, "BLOCK": 8}),
        ),
        entry(
            "dflash2_mtp_fusion_apply_2048_cuda",
            &[
                ("fused", "*bf16"),
                ("gate", "*bf16"),
                ("ctx_lens", "*i32"),
                ("min_ctx", "u32"),
                ("res_buf", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 1, 1)",
            8,
            json!({"H": 2048, "BLOCK": 8}),
        ),
        entry(
            "dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda",
            &[
                ("x", "*bf16"),
                ("coef", "*bf16"),
                ("base_side1", "*bf16"),
                ("residual", "*bf16"),
                ("w", "*bf16"),
                ("out", "*bf16"),
                ("batch", "u32"),
            ],
            "(batch, 8, 1)",
            8,
            json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
        ),
        entry(
            "dflash2_qsa_q_norm_rope_block_cuda",
            &[
                ("qg_in_out", "*bf16"),
                ("q_norm_w", "*bf16"),
                ("positions", "*i32"),
                ("rows", "u32"),
            ],
            "(rows, 16, 1)",
            8,
            json!({"Q_HEADS": 16, "QSA_D": 256, "QSA_ROTARY": 64}),
        ),
        entry(
            "dflash2_qsa_sparse_attn_split_cuda",
            &[
                ("qg_block", "*bf16"),
                ("k_cache", "*bf16"),
                ("v_cache", "*bf16"),
                ("slot_sel", "*i32"),
                ("slots", "*i32"),
                ("anchor_positions", "*i32"),
                ("ctx_lens", "*i32"),
                ("layer_idx", "u32"),
                ("num_layers", "u32"),
                ("max_context", "u32"),
                ("min_ctx", "u32"),
                ("splits", "u32"),
                ("partial_out", "*fp32"),
                ("partial_lse", "*fp32"),
                ("batch", "u32"),
            ],
            "(batch * 2 * splits, 8, 1)",
            8,
            json!({
                "Q_HEADS": 16,
                "KV_HEADS": 2,
                "QSA_D": 256,
                "QSA_SEL_STRIDE": 2052,
                "BLOCK": 8,
                "MAX_SPLITS": 16
            }),
        ),
        entry(
            "dflash2_qsa_sparse_attn_merge_gate_cuda",
            &[
                ("partial_out", "*fp32"),
                ("partial_lse", "*fp32"),
                ("qg_block", "*bf16"),
                ("out", "*bf16"),
                ("splits", "u32"),
                ("batch", "u32"),
            ],
            "(batch * 8, 16, 1)",
            8,
            json!({"Q_HEADS": 16, "QSA_D": 256, "BLOCK": 8, "MAX_SPLITS": 16}),
        ),
    ]);
    write_pack(dir, DFLASH2_CUBIN_NAME, kernels);
}

#[test]
fn package_manifest_validates_105_qsa_sidecar_tensors_and_rejects_partial() {
    let mut json_doc = build_valid_dflash2_manifest_json();
    let extra = expected_qsa_sidecar_tensor_shapes();
    assert_eq!(extra.len(), DFLASH2_QSA_SIDECAR_TENSOR_COUNT);
    append_tensors(&mut json_doc, &extra);
    json_doc["has_qsa_sidecar"] = json!(true);

    let manifest = DFlash2Manifest::parse(&json_doc.to_string()).unwrap();
    assert!(manifest.has_qsa_sidecar);
    assert_eq!(
        manifest.tensors.len(),
        DFLASH2_EXPECTED_TENSOR_COUNT + DFLASH2_QSA_SIDECAR_TENSOR_COUNT
    );

    // Partial sidecar (missing one tensor) rejected.
    let mut bad = json_doc.clone();
    bad["tensors"]
        .as_object_mut()
        .unwrap()
        .remove("qsa_sidecars.4.o_proj.weight");
    assert!(DFlash2Manifest::parse(&bad.to_string()).is_err());

    // Flag false with 105 tensors rejected.
    let mut bad_flag = json_doc.clone();
    bad_flag["has_qsa_sidecar"] = json!(false);
    assert!(DFlash2Manifest::parse(&bad_flag.to_string()).is_err());
}

#[test]
fn qsa_sidecar_drafter_context_gating_graphs_fork_and_slot_sync() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();

    let k12_dir = TempDir::new("dflash2_k12");
    write_mock_dflash2_kernel_pack(&k12_dir.0);
    let k12 = DFlash2KernelPack::load(&ctx, &k12_dir.0).unwrap();
    assert!(!k12.has_qsa_sidecar_kernels());

    let k18_dir = TempDir::new("dflash2_k18");
    write_mock_dflash2_18_kernel_pack(&k18_dir.0);
    let k18 = DFlash2KernelPack::load(&ctx, &k18_dir.0).unwrap();
    assert!(k18.has_qsa_sidecar_kernels());

    let topk_dir = TempDir::new("topk_q4_qsa");
    crate::executor::topk_cuda::write_mock_pack_v8(&topk_dir.0);

    let slots = 3usize;
    let max_ctx = 64usize;
    // A drafter with QSA sidecar weights and min_ctx=16.
    let load = |pack| {
        let lm_head = SharedLmHead::from_buffer(
            ctx.allocate::<u16>(DFLASH2_VOCAB_SIZE * DFLASH2_HIDDEN_SIZE)
                .unwrap(),
        );
        let topk = TopkCudaBackend::load(&ctx, &topk_dir.0).unwrap();
        let kv = std::array::from_fn::<_, DFLASH2_NUM_LAYERS, _>(|_| {
            (
                ctx.allocate::<u16>(slots * max_ctx * 512).unwrap(),
                ctx.allocate::<u16>(slots * max_ctx * 512).unwrap(),
            )
        });
        Qwen4DFlash2Drafter::new(
            &ctx,
            ctx.stream().unwrap(),
            Blas::with_library(&ctx, blas_mock::library()).unwrap(),
            pack,
            DFlash2Weights::allocate_mock_with_qsa_sidecar(&ctx).unwrap(),
            DFlash2LmHead::Bf16(lm_head),
            None,
            topk,
            None,
            None,
            Some((kv, max_ctx)),
            16,
            slots,
            slots,
            64,
            true,
            false,
            false,
        )
    };
    // The 12-kernel pack lacks the sidecar kernels, the 18-kernel pack has them.
    assert!(load(k12).is_err());
    let mut drafter = load(k18).unwrap();
    assert!(drafter.has_qsa_sidecar());

    // Sync QSA selection + final hidden tap rows on slot 0.
    let sel_buf = ctx
        .allocate::<i32>(DFLASH2_NUM_LAYERS * 16 * crate::executor::qsa::SELECTION_STRIDE)
        .unwrap();
    let hid_buf = ctx.allocate::<u16>(16 * DFLASH2_HIDDEN_SIZE).unwrap();
    drafter
        .update_qsa_slot_state_async(&sel_buf, &hid_buf, 16, &[0], &[0])
        .unwrap();

    // Project 8 rows -> ctx_len=8 < min_ctx(16) -> captures graph bucket (1, 1, false).
    let taps = ctx
        .allocate::<u16>(24 * DFLASH2_NUM_LAYERS * DFLASH2_HIDDEN_SIZE)
        .unwrap();
    let pos_short: Vec<u32> = (0..8).collect();
    drafter
        .project_contiguous_rows(&taps, 0, &[0; 8], &pos_short)
        .unwrap();
    let _ = drafter
        .draft_block(&[0], &[10], &[8], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_bucket_count(), 1);
    let _ = drafter
        .draft_block(&[0], &[11], &[9], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_replays(), 1);

    // Project rows 8..20 -> ctx_len=20 >= min_ctx(16) -> captures distinct QSA-active bucket (1, 1, true).
    let pos_long: Vec<u32> = (8..20).collect();
    drafter
        .project_contiguous_rows(&taps, 0, &[0; 12], &pos_long)
        .unwrap();
    let _ = drafter
        .draft_block(&[0], &[12], &[20], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_bucket_count(), 2);
    let _ = drafter
        .draft_block(&[0], &[13], &[21], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_replays(), 2);

    // Fork slot 0 -> slot 1 copies ring KV + QSA slot_sel + slot_hidden cleanly.
    drafter.fork_slot(0, 1, 20).unwrap();
    assert_eq!(drafter.slot_ctx_len(1).unwrap(), 20);
}
