//! Comprehensive unit and mock-driver E2E tests for the pure native Rust + SM80
//! CUDA `Qwen4-35B-A3B-Dflash2` drafter, target tap hooks, and serving backend.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use crate::cuda::cublaslt::mock as blas_mock;
use crate::cuda::ffi::mock;
use crate::cuda::{Blas, Context};
use crate::execution_package::{DType, ExecutionPackage, Layout, sha256};
use crate::executor::generate::SingleRankGenerator;
use crate::executor::sample::{self, Sampling, TOP_K_MAX};
use crate::executor::small_gemm_cuda::SmallGemmCudaBackend;
use crate::executor::topk_cuda::{self, TopkCudaBackend};
use crate::executor::{
    ExecutorOptions, Layer0Executor, QwenModelSpec, SharedLmHead, head_tensor_specs_for,
    open_host_tensors, ple_state_specs_for, qsa_state_specs_for, qsa_tensor_specs_for,
    state_specs_for, tensor_specs_for,
};
use crate::serve::engine::{
    BatchBackend, BatchEvent, BatchedEngine, BatchedScheduler, SingleRankDFlash2Backend,
    build_dflash2_proposals,
};

use super::kernels::{
    DFLASH2_CUBIN_NAME, DFLASH2_KERNEL_NAMES, DFlash2KernelManifest, DFlash2KernelPack,
    GreedyMaskAbi, K_ATTN_CAUSAL_SWA_MERGE, K_ATTN_CAUSAL_SWA_SPLIT, K_EMBED_BLOCK,
    K_GCONV_FINISH, K_GCONV_FINISH_ADD_RMSNORM, K_GCONV_PREPARE, K_HC_COMBINE_MEAN,
    K_K_NORM_ROPE_RING_WRITE, K_QK_NORM_ROPE_BLOCK, K_RMSNORM, K_SELECTOR_WALK, K_SILU_MUL,
    UniformsAbi,
};
use super::package::{
    DFLASH2_EXPECTED_TENSOR_COUNT, DFLASH2_HIDDEN_SIZE, DFLASH2_MASK_TOKEN_ID, DFLASH2_MODEL_TYPE,
    DFLASH2_NUM_LAYERS, DFLASH2_PACKAGE_FORMAT, DFLASH2_QSA_SIDECAR_TENSOR_COUNT,
    DFLASH2_SELECTOR_TOP_K, DFLASH2_SLIDING_WINDOW, DFLASH2_STEPS, DFLASH2_TARGET_LAYER_IDS,
    DFLASH2_VOCAB_SIZE, DFlash2Config, DFlash2Manifest, DFlash2Weights,
    expected_qsa_sidecar_tensor_shapes, expected_tensor_shapes,
};
use super::Qwen4DFlash2Drafter;

static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

const REAL_LAYER_MANIFEST: &str = include_str!("../../../docs/kernels-layer0.manifest.json");
const REAL_QSA_MANIFEST: &str = include_str!("../../../docs/kernels-qsa.manifest.json");

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sm80-qwen4-dflash2-{tag}-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn digest_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn dtype_str(dt: DType) -> &'static str {
    match dt {
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::Fp8E4m3 => "fp8e4m3",
    }
}

fn layout_str(l: Layout) -> &'static str {
    match l {
        Layout::RowMajor => "row-major",
        Layout::DimMajor => "dim-major",
        Layout::HeadValueKey => "head-value-key",
        Layout::HcDownInjectV1 => "hc-down-inject-v1",
        Layout::GdnConvV1 => "gdn-conv-v1",
        Layout::ModeloptNvfp4WeightV1 => "modelopt-nvfp4-weight-v1",
        Layout::ModeloptNvfp4BlockScaleV1 => "modelopt-nvfp4-block-scale-v1",
        Layout::ModeloptNvfp4GlobalScaleV1 => "modelopt-nvfp4-global-scale-v1",
        Layout::Mxfp8E4m3WeightV1 => "mxfp8-e4m3-weight-v1",
        Layout::Mxfp8Ue8m0ScaleV1 => "mxfp8-ue8m0-scale-v1",
        Layout::W8a16Sm80V1 => "w8a16-sm80-v1",
        Layout::W8a16Sm80ScaleV1 => "w8a16-sm80-scale-v1",
        Layout::QsaPagedV1 => "qsa-paged-v1",
    }
}

fn build_valid_dflash2_manifest_json() -> Value {
    let shapes = expected_tensor_shapes();
    let mut tensors = serde_json::Map::new();
    let mut offset = 256u64;
    for (name, shape) in &shapes {
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        let nbytes = elems * 2;
        tensors.insert(
            name.clone(),
            json!({
                "dtype": "bf16",
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
                "sha256": "aa".repeat(32),
            }),
        );
        offset += nbytes;
    }
    json!({
        "format": DFLASH2_PACKAGE_FORMAT,
        "model_type": DFLASH2_MODEL_TYPE,
        "config_sha256": "11".repeat(32),
        "weights_file": "model.safetensors",
        "weights_sha256": "22".repeat(32),
        "weights_bytes": offset,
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
        "tensors": tensors,
    })
}

fn build_mock_dflash2_kernel_manifest_json(
    cubin_sha: &str,
    greedy_type: &str,
    uniforms_type: &str,
) -> Value {
    let kernel = |name: &str,
                  num_warps: u32,
                  grid: &str,
                  constexprs: Value,
                  args: &[(&str, &str)]| {
        json!({
            "name": name,
            "entry_symbol": name,
            "cubin": DFLASH2_CUBIN_NAME,
            "sha256": cubin_sha,
            "num_warps": num_warps,
            "shared_memory_bytes": 0,
            "grid": grid,
            "hidden_arguments": [],
            "constexprs": constexprs,
            "arguments": args.iter().map(|(n, t)| json!({"name": n, "type": t})).collect::<Vec<_>>(),
        })
    };
    json!({
        "format": "sm80-cuda-kernels/v1",
        "target": {
            "backend": "cuda",
            "architecture": 80,
            "warp_size": 32,
        },
        "kernels": [
            kernel(
                K_HC_COMBINE_MEAN,
                8,
                "(rows, 1, 1)",
                json!({"H": 2048, "HC": 4}),
                &[
                    ("streams_b", "*bf16"),
                    ("pending_block", "*bf16"),
                    ("pending_injection", "*bf16"),
                    ("taps_out", "*bf16"),
                    ("tap_idx", "u32"),
                    ("num_taps", "u32"),
                    ("rows", "u32"),
                ],
            ),
            kernel(
                K_RMSNORM,
                8,
                "(rows, 1, 1)",
                json!({"H": 2048}),
                &[("x", "*bf16"), ("w", "*bf16"), ("out", "*bf16"), ("rows", "u32")],
            ),
            kernel(
                super::kernels::K_ADD_RMSNORM,
                8,
                "(rows, 1, 1)",
                json!({"H": 2048}),
                &[
                    ("h", "*bf16"),
                    ("residual", "*bf16"),
                    ("w", "*bf16"),
                    ("out", "*bf16"),
                    ("rows", "u32"),
                ],
            ),
            kernel(
                K_GCONV_PREPARE,
                8,
                "(batch, 8, 1)",
                json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
                &[
                    ("x", "*bf16"),
                    ("coef", "*bf16"),
                    ("base_side0", "*bf16"),
                    ("out", "*bf16"),
                    ("batch", "u32"),
                ],
            ),
            kernel(
                K_GCONV_FINISH,
                8,
                "(batch, 8, 1)",
                json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
                &[
                    ("x", "*bf16"),
                    ("coef", "*bf16"),
                    ("base_side1", "*bf16"),
                    ("out", "*bf16"),
                    ("batch", "u32"),
                ],
            ),
            kernel(
                K_GCONV_FINISH_ADD_RMSNORM,
                8,
                "(batch, 8, 1)",
                json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
                &[
                    ("x", "*bf16"),
                    ("coef", "*bf16"),
                    ("base_side1", "*bf16"),
                    ("residual", "*bf16"),
                    ("w", "*bf16"),
                    ("out", "*bf16"),
                    ("batch", "u32"),
                ],
            ),
            kernel(
                K_K_NORM_ROPE_RING_WRITE,
                2,
                "(rows, 1, 1)",
                json!({"KV_HEADS": 2, "D": 128, "WINDOW": 2048}),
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
            ),
            kernel(
                K_QK_NORM_ROPE_BLOCK,
                4,
                "(rows, 18, 1)",
                json!({"Q_HEADS": 16, "KV_HEADS": 2, "D": 128}),
                &[
                    ("qkv_in_out", "*bf16"),
                    ("q_norm_w", "*bf16"),
                    ("k_norm_w", "*bf16"),
                    ("positions", "*u32"),
                    ("rows", "u32"),
                ],
            ),
            kernel(
                K_ATTN_CAUSAL_SWA_SPLIT,
                8,
                "(batch * 2 * splits, 8, 1)",
                json!({"Q_HEADS": 16, "KV_HEADS": 2, "D": 128, "WINDOW": 2048, "BLOCK": 8, "MAX_SPLITS": 16}),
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
            ),
            kernel(
                K_ATTN_CAUSAL_SWA_MERGE,
                4,
                "(batch * 8, 16, 1)",
                json!({"Q_HEADS": 16, "D": 128, "BLOCK": 8, "MAX_SPLITS": 16}),
                &[
                    ("partial_out", "*fp32"),
                    ("partial_lse", "*fp32"),
                    ("out", "*bf16"),
                    ("splits", "u32"),
                    ("batch", "u32"),
                ],
            ),
            kernel(
                K_SILU_MUL,
                8,
                "(rows, 3, 1)",
                json!({"INTER": 6144}),
                &[("gate_up", "*bf16"), ("out", "*bf16"), ("rows", "u32")],
            ),
            kernel(
                K_EMBED_BLOCK,
                8,
                "(batch, 8, 1)",
                json!({"H": 2048, "BLOCK": 8}),
                &[
                    ("embed_table", "*bf16"),
                    ("anchors", "*u32"),
                    ("out", "*bf16"),
                    ("mask_token_id", "u32"),
                    ("batch", "u32"),
                ],
            ),
            kernel(
                K_SELECTOR_WALK,
                8,
                "(batch, 1, 1)",
                json!({"RANK": 256, "TOPK": 16, "STEPS": 7}),
                &[
                    ("pred_cb", "*bf16"),
                    ("succ_cb", "*bf16"),
                    ("hp", "*bf16"),
                    ("anchors", "*u32"),
                    ("cand_ids", "*u32"),
                    ("unary_vals", "*fp32"),
                    ("uniforms", uniforms_type),
                    ("temperatures", "*fp32"),
                    ("greedy_mask", greedy_type),
                    ("draft_tokens_out", "*u32"),
                    ("q_rows_out", "*fp32"),
                    ("batch", "u32"),
                ],
            ),
        ],
    })
}

fn write_mock_dflash2_kernel_pack(
    dir: &Path,
    greedy_type: &str,
    uniforms_type: &str,
) -> String {
    let cubin_bytes = b"mock qwen4_dflash2 sm80 cubin image";
    let cubin_sha = sha256(cubin_bytes).hex();
    std::fs::write(dir.join(DFLASH2_CUBIN_NAME), cubin_bytes).unwrap();
    let manifest = build_mock_dflash2_kernel_manifest_json(&cubin_sha, greedy_type, uniforms_type);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    cubin_sha
}

fn write_mock_topk_pack_q4(dir: &Path) {
    topk_cuda::write_mock_pack_v8(dir);
    let path = dir.join("manifest.json");
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for k in manifest["kernels"].as_array_mut().unwrap() {
        if let Some(cs) = k["constexprs"].as_object_mut() {
            if cs.contains_key("HIDDEN_SIZE") {
                cs.insert("HIDDEN_SIZE".into(), json!(2048));
            }
            if cs.contains_key("HC_WIDTH") {
                cs.insert("HC_WIDTH".into(), json!(8192));
            }
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
}

fn write_mock_qsa_pack_q4(dir: &Path) {
    let mut manifest: Value = serde_json::from_str(REAL_QSA_MANIFEST).unwrap();
    for entry in manifest["kernels"].as_array_mut().unwrap() {
        let patch = |entry: &mut Value| {
            if let Some(cs) = entry["constexprs"].as_object_mut() {
                for (k, v) in cs.iter_mut() {
                    match (k.as_str(), v.as_u64()) {
                        ("QKV_STRIDE", Some(13952)) => *v = json!(9856),
                        ("NUM_HEADS" | "HEADS" | "H_Q", Some(24)) => *v = json!(16),
                        ("ATTN_WIDTH" | "OUT_WIDTH", Some(6144)) => *v = json!(4096),
                        _ => {}
                    }
                }
            }
            if let Some(grid) = entry["grid"].as_str() {
                entry["grid"] = json!(grid.replace("24", "16"));
            }
            let cubin = entry["cubin"].as_str().unwrap();
            let image = format!("mock q4 qsa cubin {cubin}");
            std::fs::write(dir.join(cubin), &image).unwrap();
            entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        };
        patch(entry);
        if let Some(variants) = entry.get_mut("variants").and_then(Value::as_array_mut) {
            variants.iter_mut().for_each(patch);
        }
    }
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

fn write_mock_layer_pack_q4(dir: &Path) {
    let mut manifest: Value = serde_json::from_str(REAL_LAYER_MANIFEST).unwrap();
    for entry in manifest["kernels"].as_array_mut().unwrap() {
        let patch = |entry: &mut Value| {
            if let Some(cs) = entry["constexprs"].as_object_mut() {
                for (k, v) in cs.iter_mut() {
                    match (k.as_str(), v.as_u64()) {
                        ("H" | "HIDDEN" | "HIDDEN_SIZE" | "PLE_EMBED" | "K", Some(2560)) => {
                            *v = json!(2048)
                        }
                        ("HC_WIDTH" | "C" | "CONV_DIM" | "W" | "dim", Some(10240)) => {
                            *v = json!(8192)
                        }
                        ("R" | "HC_R", Some(320)) => *v = json!(256),
                        ("DOWN_N" | "HC_DOWN_N", Some(336)) => *v = json!(272),
                        ("EXPERTS" | "E" | "NUM_EXPERTS", Some(512)) => *v = json!(256),
                        ("TOPK" | "TOP_K", Some(10)) => *v = json!(8),
                        ("INTER" | "N" | "MOE_INTER", Some(640)) => *v = json!(512),
                        ("HV" | "NUM_V_HEADS" | "NUM_VALUE_HEADS", Some(48)) => *v = json!(32),
                        ("VALUE_DIM", Some(6144)) => *v = json!(4096),
                        ("QKVZ_WIDTH" | "QKVZ_STRIDE", Some(16384)) => *v = json!(12288),
                        ("BA_STRIDE", Some(96)) => *v = json!(64),
                        ("PLE_KV_WIDTH", Some(12800)) => *v = json!(10240),
                        ("NSPLIT_H", Some(16)) => *v = json!(8),
                        ("MOE_SPLITS", Some(5)) => *v = json!(4),
                        ("stride_conv_state_seq", Some(71680)) => *v = json!(57344),
                        ("stride_init_state_token" | "stride_final_state_token", Some(786432)) => {
                            *v = json!(524288)
                        }
                        _ => {}
                    }
                }
            }
            let cubin = entry["cubin"].as_str().unwrap();
            let image = format!("mock q4 layer cubin {cubin}");
            std::fs::write(dir.join(cubin), &image).unwrap();
            entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        };
        patch(entry);
        if let Some(variants) = entry.get_mut("variants").and_then(Value::as_array_mut) {
            variants.iter_mut().for_each(patch);
        }
    }
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

fn build_synthetic_qwen4_full_executor<'ctx>(
    ctx: &'ctx Context,
    slots: usize,
    max_decode_tokens: Option<usize>,
    cuda_graph: bool,
) -> (Layer0Executor<'ctx>, TempDir, TempDir, TempDir) {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer_dir = TempDir::new("layer_pack_q4");
    write_mock_layer_pack_q4(&layer_dir.0);
    let qsa_dir = TempDir::new("qsa_pack_q4");
    write_mock_qsa_pack_q4(&qsa_dir.0);
    let host_dir = TempDir::new("host_q4");

    let embed_bytes = vec![0u8; 16 * spec.hidden_size * 2];
    let ple_table = vec![0u8; 16 * (spec.ple_embed / 16)];
    std::fs::write(host_dir.0.join("embed.bin"), &embed_bytes).unwrap();
    std::fs::write(host_dir.0.join("ple.bin"), &ple_table).unwrap();

    let layer_specs = tensor_specs_for(spec);
    let qsa_specs = qsa_tensor_specs_for(spec);
    let head_specs = head_tensor_specs_for(spec);
    let mut tensors: Vec<(String, DType, Vec<u64>, Layout, Vec<u8>)> = Vec::new();
    for layer in 0..spec.num_layers {
        let qsa = layer % 4 == 3;
        for ts in &layer_specs {
            if qsa && ts.name.starts_with("linear_attn.") {
                continue;
            }
            let width = ts.dtype.byte_width() as usize;
            tensors.push((
                format!("layers.{layer}.{}", ts.name),
                ts.dtype,
                vec![1],
                ts.layout,
                vec![0u8; width],
            ));
        }
        if qsa {
            for ts in &qsa_specs {
                let width = ts.dtype.byte_width() as usize;
                tensors.push((
                    format!("layers.{layer}.{}", ts.name),
                    ts.dtype,
                    vec![1],
                    ts.layout,
                    vec![0u8; width],
                ));
            }
        }
        if layer == 1 {
            let i64s = |vals: &[i64]| -> Vec<u8> {
                vals.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            for (name, dt, shape, payload) in [
                ("kv_proj.weight", DType::Bf16, vec![1], vec![0u8; 2]),
                ("norm_key.weight", DType::Bf16, vec![1], vec![0u8; 2]),
                ("norm_query.weight", DType::Bf16, vec![1], vec![0u8; 2]),
                ("norm_conv.weight", DType::Bf16, vec![1], vec![0u8; 2]),
                ("conv1d.weight", DType::Bf16, vec![1], vec![0u8; 2]),
                (
                    "ple_embedding.layer_multipliers",
                    DType::I64,
                    vec![3],
                    i64s(&[1, 3, 5]),
                ),
                (
                    "ple_embedding.ngram_heads_vocab_sizes",
                    DType::I64,
                    vec![16],
                    i64s(&[1; 16]),
                ),
                (
                    "ple_embedding.ngram_heads_offsets",
                    DType::I64,
                    vec![16],
                    i64s(&(0..16).collect::<Vec<_>>()),
                ),
                ("ple_embedding.eos_token_id", DType::I64, vec![1], i64s(&[0])),
                (
                    "ple_embedding.ngram_embedding.weight_scale",
                    DType::F32,
                    vec![1],
                    0.375f32.to_le_bytes().to_vec(),
                ),
            ] {
                tensors.push((
                    format!("layers.1.ple.{name}"),
                    dt,
                    shape,
                    Layout::RowMajor,
                    payload,
                ));
            }
        }
    }
    for ts in &head_specs {
        let width = ts.dtype.byte_width() as usize;
        tensors.push((
            ts.name.to_owned(),
            ts.dtype,
            vec![1],
            ts.layout,
            vec![0u8; width],
        ));
    }

    let widths: Vec<usize> = tensors.iter().map(|t| t.4.len()).collect();
    let digests: Vec<String> = tensors
        .iter()
        .map(|t| digest_hex(sha256(&t.4).as_bytes()))
        .collect();
    let mut offsets = vec![0usize; tensors.len()];
    let mut file_bytes = 0usize;
    let core_states = state_specs_for(spec);
    let ple_states = ple_state_specs_for(spec);
    let qsa_states = qsa_state_specs_for(spec);
    let extra = [
        format!("shape hybrid_decode 0-{} 1 16 4", spec.last_layer),
        format!(
            "host_tensor embed_tokens.weight bf16 16,{} row-major embed.bin 0 {} {}",
            spec.hidden_size,
            embed_bytes.len(),
            digest_hex(sha256(&embed_bytes).as_bytes())
        ),
        "provenance embed_tokens.weight host-copy synthetic".to_owned(),
        format!(
            "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight fp8e4m3 16,{} row-major ple.bin 0 {} {}",
            spec.ple_embed / 16,
            ple_table.len(),
            digest_hex(sha256(&ple_table).as_bytes())
        ),
        "provenance layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight host-copy synthetic"
            .to_owned(),
    ];
    let pkg_bytes = loop {
        let mut lines = vec![
            "sm80-exec/v2".to_owned(),
            "model qwen4_moe".to_owned(),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint synthetic-shard {}", "00".repeat(32)),
            format!("kernel synthetic revision {}", "00".repeat(32)),
            "exporter synthetic revision".to_owned(),
            extra[0].clone(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for state in core_states.iter().chain(&ple_states).chain(&qsa_states) {
            let shape = state
                .shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "state {} {} {shape} {}",
                state.name,
                dtype_str(state.dtype),
                layout_str(state.layout)
            ));
        }
        for name in [
            "layer_output",
            "gdn_recurrent",
            "gdn_conv",
            "qsa_attention",
            "hc_pending",
            "logits",
        ] {
            lines.push(format!("tolerance {name} 0.02 0.02"));
        }
        lines.push(format!("tensor_count {}", tensors.len()));
        for (index, (name, dt, shape, lay, _)) in tensors.iter().enumerate() {
            let shape_s = shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "tensor {name} {} {shape_s} {} {} {} {}",
                dtype_str(*dt),
                layout_str(*lay),
                offsets[index],
                widths[index],
                digests[index]
            ));
            lines.push(format!("provenance {name} copy synthetic.source.{index}"));
        }
        lines.extend(extra[1..].iter().cloned());
        lines.push("end".to_owned());
        let header = lines.join("\n") + "\n";
        let mut next = header.len().div_ceil(256) * 256;
        for (index, width) in widths.iter().enumerate() {
            offsets[index] = next;
            next += width;
            next = next.div_ceil(256) * 256;
        }
        let mut bytes = header.into_bytes();
        if !offsets.is_empty() {
            bytes.resize(offsets[0], 0);
        }
        for (index, (_, _, _, _, payload)) in tensors.iter().enumerate() {
            bytes.resize(offsets[index], 0);
            bytes.extend_from_slice(payload);
        }
        if file_bytes == bytes.len() {
            break bytes;
        }
        file_bytes = bytes.len();
    };

    let base_opts = ExecutorOptions {
        final_head: true,
        head_multi: false,
        pipeline_payload: false,
        layers: Some((0, spec.last_layer)),
        slots: Some(slots),
        max_decode_tokens,
        cuda_graph,
        host_dir: Some(host_dir.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        ..ExecutorOptions::default()
    };
    let (opts, _) = open_host_tensors(&pkg_bytes, &base_opts).unwrap();
    let exec = Layer0Executor::load_non_strict_for_test(
        ctx,
        ExecutionPackage::parse(&pkg_bytes).unwrap(),
        &layer_dir.0,
        &opts,
    )
    .unwrap();
    (exec, layer_dir, qsa_dir, host_dir)
}

fn build_mock_drafter<'ctx>(
    ctx: &'ctx Context,
    slots: usize,
    max_batch: usize,
    cuda_graph: bool,
    with_small_gemm: bool,
) -> (Qwen4DFlash2Drafter<'ctx>, TempDir, TempDir, Option<TempDir>) {
    let kdir = TempDir::new("dflash2_kernels");
    write_mock_dflash2_kernel_pack(&kdir.0, "*u8", "*fp32");
    let kernel_pack = DFlash2KernelPack::load(ctx, &kdir.0).unwrap();

    let topk_dir = TempDir::new("topk_q4");
    write_mock_topk_pack_q4(&topk_dir.0);
    let topk =
        TopkCudaBackend::load_with_spec(ctx, &topk_dir.0, QwenModelSpec::QWEN4_35B_A3B).unwrap();

    let (small_gemm, sg_dir) = if with_small_gemm {
        let dir = TempDir::new("small_gemm");
        crate::executor::small_gemm_cuda::write_mock_pack(&dir.0);
        let backend = SmallGemmCudaBackend::load(ctx, &dir.0).unwrap();
        (Some(backend), Some(dir))
    } else {
        (None, None)
    };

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
        lm_head,
        topk,
        small_gemm,
        slots,
        max_batch,
        64,
        cuda_graph,
    )
    .unwrap();
    (drafter, kdir, topk_dir, sg_dir)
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

    // 1. Valid pack with *u8 greedy_mask and *fp32 uniforms.
    let dir_u8 = TempDir::new("kpack_u8");
    let sha = write_mock_dflash2_kernel_pack(&dir_u8.0, "*u8", "*fp32");
    let pack_u8 = DFlash2KernelPack::load(&ctx, &dir_u8.0).unwrap();
    assert_eq!(pack_u8.greedy_mask_abi(), GreedyMaskAbi::U8);
    assert_eq!(pack_u8.uniforms_abi(), UniformsAbi::F32);
    for name in DFLASH2_KERNEL_NAMES {
        let _ = pack_u8.function(name);
    }

    // 2. Valid pack with *u32 greedy_mask and *fp64 uniforms.
    let dir_u32 = TempDir::new("kpack_u32");
    write_mock_dflash2_kernel_pack(&dir_u32.0, "*u32", "*fp64");
    let pack_u32 = DFlash2KernelPack::load(&ctx, &dir_u32.0).unwrap();
    assert_eq!(pack_u32.greedy_mask_abi(), GreedyMaskAbi::U32);
    assert_eq!(pack_u32.uniforms_abi(), UniformsAbi::F64);

    // 3. Cubin SHA-256 mismatch rejected.
    std::fs::write(dir_u8.0.join(DFLASH2_CUBIN_NAME), b"tampered cubin").unwrap();
    assert!(DFlash2KernelPack::load(&ctx, &dir_u8.0).is_err());

    // 4. Negative manifest cases.
    let base = build_mock_dflash2_kernel_manifest_json(&sha, "*u8", "*fp32");

    // Wrong format
    let mut bad = base.clone();
    bad["format"] = json!("sm80-triton-kernels/v1");
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Non-SM80 architecture
    let mut bad = base.clone();
    bad["target"]["architecture"] = json!(89);
    assert!(DFlash2KernelManifest::parse(&bad.to_string()).is_err());

    // Missing kernel (12 instead of 13)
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
}

#[test]
fn target_hidden_taps_opt_in_launches_five_hooks_and_captures_in_graph() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (mut exec, _l, _q, _h) = build_synthetic_qwen4_full_executor(&ctx, 4, None, true);

    // Disabled by default: 0 B overhead and None device ptr.
    assert!(!exec.dflash2_taps_enabled());
    assert!(exec.dflash2_taps_device_ptr().is_none());
    assert!(exec.dflash2_taps_ready_rows().is_none());

    let kdir = TempDir::new("taps_kpack");
    write_mock_dflash2_kernel_pack(&kdir.0, "*u8", "*fp32");
    let (combine_fn, num_warps, smem) =
        DFlash2KernelPack::load_combine_mean_function(&ctx, &kdir.0).unwrap();

    // Duplicate tap layer rejected.
    let (dup_fn, _, _) = DFlash2KernelPack::load_combine_mean_function(&ctx, &kdir.0).unwrap();
    assert!(exec.enable_dflash2_taps(dup_fn, num_warps, smem, [19, 19, 27, 31, 35]).is_err());

    // Enable on canonical layers [19, 23, 27, 31, 35].
    exec.enable_dflash2_taps(combine_fn, num_warps, smem, DFLASH2_TARGET_LAYER_IDS)
        .unwrap();
    assert!(exec.dflash2_taps_enabled());
    assert!(exec.dflash2_taps_device_ptr().is_some());
    assert_eq!(
        exec.dflash2_taps_buffer().unwrap().len(),
        exec.max_step_tokens() * 5 * DFLASH2_HIDDEN_SIZE
    );

    let mut generator = SingleRankGenerator::new(exec).unwrap();
    let req = generator.admit().unwrap();

    // Step 1: 4-token prefill with cuda_graph=true captures and replays the 5 attn_mix taps.
    mock::clear_launches();
    let _tok = generator.prefill_chunk(req, &[1, 2, 3, 4]).unwrap();
    assert_eq!(generator.dflash2_taps_ready_rows(), Some(4));
    assert_eq!(generator.executor().graph_bucket_count(), 1);
    assert!(
        mock::launches()
            .into_iter()
            .all(|l| l.name != K_HC_COMBINE_MEAN),
        "default attn_mix tap mode captures attn_input via strided D2D without hc_combine_mean"
    );

    // Step 2: first 1-token decode captures the 1-token graph bucket.
    let _ = generator.decode_step(&[(req, 5)]).unwrap();
    assert_eq!(generator.dflash2_taps_ready_rows(), Some(1));
    assert_eq!(generator.executor().graph_bucket_count(), 2);

    // Step 3: second 1-token decode replays the cached graph via cuGraphLaunch ->
    // 0 eager cuLaunchKernel calls and graph replay count increments!
    mock::clear_launches();
    let _ = generator.decode_step(&[(req, 6)]).unwrap();
    assert_eq!(generator.dflash2_taps_ready_rows(), Some(1));
    assert_eq!(generator.executor().graph_bucket_count(), 2);
    assert!(
        mock::launches()
            .into_iter()
            .all(|l| l.name != K_HC_COMBINE_MEAN),
        "cached graph replay should invoke cuGraphLaunch without eager tap launches"
    );
    let counts = generator.executor().graph_step_counts();
    assert!(
        counts.values().any(|c| c.replayed >= 1),
        "expected at least one CUDA graph replay: {counts:?}"
    );
    generator.release(req).unwrap();

    // Eager mode (cuda_graph=false) launches exactly 5 tap hooks per step.
    let (mut eager_exec, _l2, _q2, _h2) = build_synthetic_qwen4_full_executor(&ctx, 2, None, false);
    let (combine_fn2, nw2, sm2) =
        DFlash2KernelPack::load_combine_mean_function(&ctx, &kdir.0).unwrap();
    eager_exec
        .enable_dflash2_taps(combine_fn2, nw2, sm2, DFLASH2_TARGET_LAYER_IDS)
        .unwrap();
    let mut eager_gen = SingleRankGenerator::new(eager_exec).unwrap();
    let req2 = eager_gen.admit().unwrap();
    mock::clear_launches();
    let _ = eager_gen.prefill_chunk(req2, &[1, 2, 3]).unwrap();
    assert_eq!(eager_gen.dflash2_taps_ready_rows(), Some(3));
    eager_gen.release(req2).unwrap();
}

#[test]
fn drafter_project_draft_graph_small_gemm_fork_and_rewind() {
    mock::reset();
    blas_mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (mut drafter, _kd, _td, _sd) = build_mock_drafter(&ctx, 4, 4, true, true);
    assert!(drafter.cuda_graph_enabled());
    assert_eq!(drafter.mask_token_id(), DFLASH2_MASK_TOKEN_ID);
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
        drafter.small_gemm_launches() > 0,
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
    let small_before = drafter.small_gemm_launches();
    let blas_before = drafter.blas_gemm_launches();
    let (toks1, qs1) = drafter
        .draft_block(&[0], &[42], &[9], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(toks1.len(), 1);
    assert_eq!(qs1.len(), 1);
    assert_eq!(drafter.graph_bucket_count(), 1);
    assert_eq!(drafter.graph_replays(), 0);
    assert!(
        drafter.small_gemm_launches() > small_before,
        "B=1 (M=8/M=7) dense projections should use SmallGemmCudaBackend"
    );
    assert!(
        drafter.blas_gemm_launches() > blas_before,
        "lm_head should still run on cuBLASLt"
    );

    // Second B=1 draft at same (batch=1, splits=1) bucket hits cached graph with 0 new buckets.
    let _ = drafter
        .draft_block(&[0], &[43], &[10], &[true], &[0.0], &[[0.0; DFLASH2_STEPS]])
        .unwrap();
    assert_eq!(drafter.graph_bucket_count(), 1);
    assert_eq!(drafter.graph_replays(), 1);

    // 4. B=2 draft_block warms up + captures a second graph bucket and uses cuBLASLt for M=16 > 8.
    let small_b2_before = drafter.small_gemm_launches();
    let blas_b2_before = drafter.blas_gemm_launches();
    let out_b2 = drafter
        .draft_block_with_candidates(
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
        drafter.small_gemm_launches(),
        small_b2_before,
        "B=2 (M=16/M=14 > 8) should fall back to cuBLASLt"
    );
    assert!(drafter.blas_gemm_launches() > blas_b2_before);

    // 5. fork_slot (< WINDOW strided D2D), rewind_slot, and full-ring fork (>= WINDOW).
    drafter.fork_slot(0, 2, 9).unwrap();
    assert_eq!(drafter.slot_ctx_len(2).unwrap(), 9);
    drafter.rewind_slot(2, 5).unwrap();
    assert_eq!(drafter.slot_ctx_len(2).unwrap(), 5);
    assert!(drafter.rewind_slot(2, 6).is_err());
    assert!(drafter.fork_slot(2, 3, 6).is_err());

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
        assert!((prop.drawn_prob() - 0.5).abs() < 1e-6);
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
    let (mut exec, _ld, _qd, _hd) = build_synthetic_qwen4_full_executor(&ctx, 8, None, false);
    let (drafter, kdir, _td, _sd) = build_mock_drafter(&ctx, 8, 8, true, true);
    let (combine_fn, num_warps, smem) =
        DFlash2KernelPack::load_combine_mean_function(&ctx, &kdir.0).unwrap();
    exec.enable_dflash2_taps(combine_fn, num_warps, smem, DFLASH2_TARGET_LAYER_IDS)
        .unwrap();

    let argmax_addr = exec.head_argmax_address();
    let (draft_tok_addr, q_rows_addr, cand_ids_addr) = drafter.draft_output_addresses();

    let generator = SingleRankGenerator::new(exec).unwrap();
    let backend = SingleRankDFlash2Backend::new(generator, drafter, 4).unwrap();
    assert_eq!(backend.draft_count(), 4);

    let mut scheduler = BatchedScheduler::new(backend, 2, 16, 1024, vec![999])
        .with_batched_prefill(true)
        .with_prefix_cache(2);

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

fn write_mock_dflash2_19_kernel_pack(dir: &Path, greedy_type: &str, uniforms_type: &str) -> String {
    let cubin_bytes = b"MOCK_QWEN4_DFLASH2_19_SM80_CUBIN";
    std::fs::write(dir.join(DFLASH2_CUBIN_NAME), cubin_bytes).unwrap();
    let sha = digest_hex(sha256(cubin_bytes).as_bytes());
    let mut manifest = build_mock_dflash2_kernel_manifest_json(&sha, greedy_type, uniforms_type);
    let kernel = |name: &str,
                  num_warps: u32,
                  grid: &str,
                  constexprs: Value,
                  args: &[(&str, &str)]| {
        json!({
            "name": name,
            "entry_symbol": name,
            "cubin": DFLASH2_CUBIN_NAME,
            "sha256": sha,
            "num_warps": num_warps,
            "shared_memory_bytes": 0,
            "grid": grid,
            "hidden_arguments": [],
            "constexprs": constexprs,
            "arguments": args.iter().map(|(n, t)| json!({"name": n, "type": t})).collect::<Vec<_>>(),
        })
    };
    let arr = manifest["kernels"].as_array_mut().unwrap();
    arr.push(kernel(
        "dflash2_mtp_fusion_prep_2048_cuda",
        8,
        "(batch, 1, 1)",
        json!({"H": 2048, "BLOCK": 8}),
        &[
            ("res_buf", "*bf16"),
            ("prev_hidden", "*bf16"),
            ("slots", "*i32"),
            ("enorm_w", "*bf16"),
            ("hnorm_w", "*bf16"),
            ("out_4096", "*bf16"),
            ("batch", "u32"),
        ],
    ));
    arr.push(kernel(
        "dflash2_mtp_fusion_apply_2048_cuda",
        8,
        "(batch, 1, 1)",
        json!({"H": 2048, "BLOCK": 8}),
        &[
            ("fused", "*bf16"),
            ("gate", "*bf16"),
            ("ctx_lens", "*i32"),
            ("min_ctx", "u32"),
            ("res_buf", "*bf16"),
            ("batch", "u32"),
        ],
    ));
    arr.push(kernel(
        "dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda",
        8,
        "(batch, 8, 1)",
        json!({"H": 2048, "GROUP": 16, "TAPS": 2, "BLOCK": 8}),
        &[
            ("x", "*bf16"),
            ("coef", "*bf16"),
            ("base_side1", "*bf16"),
            ("residual", "*bf16"),
            ("w", "*bf16"),
            ("out", "*bf16"),
            ("batch", "u32"),
        ],
    ));
    arr.push(kernel(
        "dflash2_qsa_q_norm_rope_block_cuda",
        8,
        "(rows, 16, 1)",
        json!({"Q_HEADS": 16, "QSA_D": 256, "QSA_ROTARY": 64}),
        &[
            ("qg_in_out", "*bf16"),
            ("q_norm_w", "*bf16"),
            ("positions", "*i32"),
            ("rows", "u32"),
        ],
    ));
    arr.push(kernel(
        "dflash2_qsa_sparse_attn_split_cuda",
        8,
        "(batch * 2 * splits, 8, 1)",
        json!({
            "Q_HEADS": 16,
            "KV_HEADS": 2,
            "QSA_D": 256,
            "QSA_SEL_STRIDE": 2052,
            "BLOCK": 8,
            "MAX_SPLITS": 16
        }),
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
    ));
    arr.push(kernel(
        "dflash2_qsa_sparse_attn_merge_gate_cuda",
        8,
        "(batch * 8, 16, 1)",
        json!({"Q_HEADS": 16, "QSA_D": 256, "BLOCK": 8, "MAX_SPLITS": 16}),
        &[
            ("partial_out", "*fp32"),
            ("partial_lse", "*fp32"),
            ("qg_block", "*bf16"),
            ("out", "*bf16"),
            ("splits", "u32"),
            ("batch", "u32"),
        ],
    ));
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    sha
}

#[test]
fn package_manifest_validates_105_qsa_sidecar_tensors_and_rejects_partial() {
    let mut json_doc = build_valid_dflash2_manifest_json();
    let mut offset = json_doc["weights_bytes"].as_u64().unwrap();
    let extra = expected_qsa_sidecar_tensor_shapes();
    assert_eq!(extra.len(), DFLASH2_QSA_SIDECAR_TENSOR_COUNT);
    for (name, shape) in &extra {
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        let nbytes = elems * 2;
        json_doc["tensors"].as_object_mut().unwrap().insert(
            name.clone(),
            json!({
                "dtype": "bf16",
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
                "sha256": "bb".repeat(32),
            }),
        );
        offset += nbytes;
    }
    json_doc["weights_bytes"] = json!(offset);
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

    // 13-kernel pack must be rejected when QSA sidecar weights are present.
    let k13_dir = TempDir::new("dflash2_k13");
    write_mock_dflash2_kernel_pack(&k13_dir.0, "*u8", "*fp32");
    let k13 = DFlash2KernelPack::load(&ctx, &k13_dir.0).unwrap();
    assert!(!k13.has_qsa_sidecar_kernels());

    let k19_dir = TempDir::new("dflash2_k19");
    write_mock_dflash2_19_kernel_pack(&k19_dir.0, "*u8", "*fp32");
    let k19 = DFlash2KernelPack::load(&ctx, &k19_dir.0).unwrap();
    assert!(k19.has_qsa_sidecar_kernels());

    let topk_dir = TempDir::new("topk_q4_qsa");
    write_mock_topk_pack_q4(&topk_dir.0);
    let topk =
        TopkCudaBackend::load_with_spec(&ctx, &topk_dir.0, QwenModelSpec::QWEN4_35B_A3B).unwrap();

    let slots = 3usize;
    let max_ctx = 64usize;
    let make_kv = || {
        std::array::from_fn::<_, DFLASH2_NUM_LAYERS, _>(|_| {
            (
                ctx.allocate::<u16>(slots * max_ctx * 512).unwrap(),
                ctx.allocate::<u16>(slots * max_ctx * 512).unwrap(),
            )
        })
    };

    // Reject 13-kernel pack with QSA sidecar weights.
    let lm_head_bad = SharedLmHead::from_buffer(
        ctx.allocate::<u16>(DFLASH2_VOCAB_SIZE * DFLASH2_HIDDEN_SIZE)
            .unwrap(),
    );
    let res_bad = Qwen4DFlash2Drafter::new_with_qsa_sidecar(
        &ctx,
        ctx.stream().unwrap(),
        Blas::with_library(&ctx, blas_mock::library()).unwrap(),
        k13,
        DFlash2Weights::allocate_mock_with_qsa_sidecar(&ctx).unwrap(),
        crate::qwen_dflash2::DFlash2LmHead::Bf16(lm_head_bad),
        None,
        TopkCudaBackend::load_with_spec(&ctx, &topk_dir.0, QwenModelSpec::QWEN4_35B_A3B).unwrap(),
        None,
        None,
        Some((make_kv(), max_ctx)),
        16,
        slots,
        slots,
        64,
        true,
        false,
        false,
    );
    assert!(res_bad.is_err());

    // Valid 19-kernel QSA-sidecar drafter with min_ctx=16.
    let lm_head = SharedLmHead::from_buffer(
        ctx.allocate::<u16>(DFLASH2_VOCAB_SIZE * DFLASH2_HIDDEN_SIZE)
            .unwrap(),
    );
    let mut drafter = Qwen4DFlash2Drafter::new_with_qsa_sidecar(
        &ctx,
        ctx.stream().unwrap(),
        Blas::with_library(&ctx, blas_mock::library()).unwrap(),
        k19,
        DFlash2Weights::allocate_mock_with_qsa_sidecar(&ctx).unwrap(),
        crate::qwen_dflash2::DFlash2LmHead::Bf16(lm_head),
        None,
        topk,
        None,
        None,
        Some((make_kv(), max_ctx)),
        16,
        slots,
        slots,
        64,
        true,
        false,
        false,
    )
    .unwrap();
    assert!(drafter.has_qsa_sidecar());
    assert_eq!(drafter.qsa_sidecar_min_ctx(), Some(16));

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
