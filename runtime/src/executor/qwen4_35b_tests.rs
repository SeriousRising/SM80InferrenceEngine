//! Unit & mock E2E tests for `QwenModelSpec::QWEN4_35B_A3B` and single-GPU
//! full-model serving (`SingleRankGenerator`, `SingleRankMtpBackend`,
//! `SingleRankNativeEngine`, and `BatchedScheduler` integration).

use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::generate::SingleRankGenerator;
use super::mtp::MtpDrafter;
use super::*;
use crate::cuda::ffi::mock;
use crate::execution_package::{DType, ExecutionPackage, Layout, sha256};
use crate::serve::engine::{
    BatchBackend, BatchPrefillInput, BatchedEngine, BatchedScheduler, Engine, EngineConfig,
    LoadedSingleRankEngine, SingleRankMtpBackend, SingleRankNativeEngine,
};

static NEXT_TEMP_DIR: AtomicUsize = AtomicUsize::new(0);

const REAL_MANIFEST: &str = include_str!("../../../docs/kernels-layer0.manifest.json");
const QSA_MANIFEST: &str = include_str!("../../../docs/kernels-qsa.manifest.json");

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sm80-qwen4-35b-{tag}-{}-{seq}",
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

fn digest_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn mock_qsa_kernel_pack_q4() -> TempDir {
    let dir = TempDir::new("qsa_kernels_q4");
    let mut manifest: Value = serde_json::from_str(QSA_MANIFEST).unwrap();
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
                let updated = grid.replace("24", "16");
                entry["grid"] = json!(updated);
            }
            let cubin = entry["cubin"].as_str().unwrap();
            let image = format!("mock q4 qsa cubin for {cubin}");
            std::fs::write(dir.0.join(cubin), &image).unwrap();
            entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        };
        patch(entry);
        if let Some(variants) = entry.get_mut("variants").and_then(Value::as_array_mut) {
            variants.iter_mut().for_each(patch);
        }
    }
    std::fs::write(
        dir.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

fn mock_layer_kernel_pack_q4() -> TempDir {
    let dir = TempDir::new("layer_kernels_q4");
    let mut manifest: Value = serde_json::from_str(REAL_MANIFEST).unwrap();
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
            let image = format!("mock q4 cubin for {cubin}");
            std::fs::write(dir.0.join(cubin), &image).unwrap();
            entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        };
        patch(entry);
        if let Some(variants) = entry.get_mut("variants").and_then(Value::as_array_mut) {
            variants.iter_mut().for_each(patch);
        }
    }
    std::fs::write(
        dir.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

/// Builds a QEP v2 package whose `model` header line is `model_name`, with custom
/// tensors (inline or device-ref) and states matching `spec`.
fn build_model_package(
    model_name: &str,
    spec: QwenModelSpec,
    include_ple_states: bool,
    include_qsa_states: bool,
    tensors: &[(String, DType, Vec<u64>, Layout, Vec<u8>)],
    extra: &[String],
) -> Vec<u8> {
    let widths: Vec<usize> = tensors.iter().map(|t| t.4.len()).collect();
    let digests: Vec<String> = tensors
        .iter()
        .map(|t| digest_hex(sha256(&t.4).as_bytes()))
        .collect();
    let mut offsets = vec![0usize; tensors.len()];
    let mut file_bytes = 0usize;
    let core_states = state_specs_for(spec);
    let ple_states = if include_ple_states {
        ple_state_specs_for(spec)
    } else {
        Vec::new()
    };
    let qsa_states = if include_qsa_states {
        qsa_state_specs_for(spec)
    } else {
        Vec::new()
    };
    for _ in 0..8 {
        let mut lines = vec![
            "sm80-exec/v2".to_owned(),
            format!("model {model_name}"),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint synthetic-shard {}", "00".repeat(32)),
            format!("kernel synthetic revision {}", "00".repeat(32)),
            "exporter synthetic revision".to_owned(),
            extra[0].clone(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for state in core_states
            .iter()
            .chain(&ple_states)
            .chain(&qsa_states)
        {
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
            return bytes;
        }
        file_bytes = bytes.len();
    }
    panic!("package layout did not converge");
}

fn is_qsa_layer(layer: u32) -> bool {
    layer % 4 == 3 || layer == QwenModelSpec::QWEN4_35B_A3B.mtp_layer
}

/// Builds a QEP v2 package whose `device_tensor` records have REAL Qwen4-35B-A3B
/// manifest shapes (verified by `validate_package`), backed by a 1-byte `mock.safetensors`
/// plus `zero_tail_bytes` for strict validation tests without multi-GB RAM.
fn build_strict_qwen4_35b_manifest_package(
    model_name: &str,
    layers: &[u32],
    ple_layer: Option<u32>,
    f32_ple_scale: bool,
    with_head: bool,
    with_mtp_tensors: bool,
    mutate_tensor: impl Fn(&str, &mut DType, &mut Vec<u64>, &mut Layout),
) -> (Vec<u8>, TempDir) {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer_specs = tensor_specs_for(spec);
    let qsa_specs = qsa_tensor_specs_for(spec);
    let ple_specs = ple_tensor_specs_for(spec);
    let head_specs = head_tensor_specs_for(spec);

    let host_dir = TempDir::new("strict_q4_host");
    let eight_bytes = [0u8; 8];
    std::fs::write(host_dir.0.join("mock.safetensors"), &eight_bytes).unwrap();
    let hash_for = |n: usize| digest_hex(sha256(&eight_bytes[..n]).as_bytes());

    let mut device_lines = Vec::new();

    let mut push_dev = |name: String, mut dt: DType, mut shape: Vec<u64>, mut lay: Layout| {
        mutate_tensor(&name, &mut dt, &mut shape, &mut lay);
        let elems: u64 = shape.iter().product();
        let unit = dt.byte_width() as u64;
        let bytes = elems * unit;
        let shape_s = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        device_lines.push(format!(
            "device_tensor {name} {} {shape_s} {} 1 {}",
            dtype_str(dt),
            layout_str(lay),
            bytes.saturating_sub(unit),
        ));
        device_lines.push(format!(
            "device_range {name} mock.safetensors 0 {unit} {}",
            hash_for(unit as usize),
        ));
        device_lines.push(format!("provenance {name} copy synthetic"));
    };

    for &layer in layers {
        let qsa = is_qsa_layer(layer);
        for ts in &layer_specs {
            if qsa && ts.name.starts_with("linear_attn.") {
                continue;
            }
            push_dev(
                format!("layers.{layer}.{}", ts.name),
                ts.dtype,
                ts.shape.clone(),
                ts.layout,
            );
        }
        if qsa {
            for ts in &qsa_specs {
                push_dev(
                    format!("layers.{layer}.{}", ts.name),
                    ts.dtype,
                    ts.shape.clone(),
                    ts.layout,
                );
            }
        }
        if ple_layer == Some(layer) {
            for ts in &ple_specs {
                let dt = if ts.name == "ple_embedding.ngram_embedding.weight_scale" && f32_ple_scale
                {
                    DType::F32
                } else {
                    ts.dtype
                };
                push_dev(
                    format!("layers.{layer}.ple.{}", ts.name),
                    dt,
                    ts.shape.clone(),
                    ts.layout,
                );
            }
        }
    }
    if with_head {
        for ts in &head_specs {
            push_dev(
                ts.name.to_owned(),
                ts.dtype,
                ts.shape.clone(),
                ts.layout,
            );
        }
    }
    if with_mtp_tensors {
        let h = spec.hidden_size as u64;
        let hc_w = spec.hc_width() as u64;
        push_dev(
            "mtp.fc_embedding.weight".to_owned(),
            DType::Bf16,
            vec![h, h],
            Layout::RowMajor,
        );
        push_dev(
            "mtp.fc_hidden.weight".to_owned(),
            DType::Bf16,
            vec![h, hc_w],
            Layout::RowMajor,
        );
        push_dev(
            "mtp.norm.weight".to_owned(),
            DType::Bf16,
            vec![h],
            Layout::RowMajor,
        );
    }

    let has_qsa = layers.iter().any(|&l| is_qsa_layer(l));
    let shape_kind = if has_qsa {
        "hybrid_decode"
    } else {
        "gdn_decode"
    };
    let layer_span = if layers.len() == 1 {
        format!("{}", layers[0])
    } else {
        format!("{}-{}", layers[0], layers[layers.len() - 1])
    };
    let mut extra = vec![format!("shape {shape_kind} {layer_span} 1 16 4")];
    extra.extend(device_lines);
    let bytes = build_model_package(model_name, spec, ple_layer.is_some(), has_qsa, &[], &extra);
    (bytes, host_dir)
}

const PLE_FILE: &str = "ple-table-q4.bin";
const EMBED_FILE: &str = "embed-q4.bin";
const MTP_NORM_EMBED_FILE: &str = "mtp-norm-embed-q4.bin";
const MTP_NORM_HIDDEN_FILE: &str = "mtp-norm-hidden-q4.bin";

/// Small synthetic `Qwen4-35B-A3B` host directory (16 vocab tokens x H=2048,
/// 16 PLE heads x 128 FP8 bytes = 2048 PLE_EMBED, MTP glue norms H=2048 & HC_WIDTH=8192).
fn synthetic_qwen4_host_dir() -> (TempDir, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let dir = TempDir::new("host");
    let embed_bytes = vec![0u8; 16 * spec.hidden_size * 2];
    let ple_table: Vec<u8> = (0..16 * (spec.ple_embed / 16))
        .map(|i| (i % 0x7e) as u8)
        .collect();
    let mtp_norm_embed = vec![0u8; spec.hidden_size * 2];
    let mtp_norm_hidden = vec![0u8; spec.hc_width() * 2];
    std::fs::write(dir.0.join(EMBED_FILE), &embed_bytes).unwrap();
    std::fs::write(dir.0.join(PLE_FILE), &ple_table).unwrap();
    std::fs::write(dir.0.join(MTP_NORM_EMBED_FILE), &mtp_norm_embed).unwrap();
    std::fs::write(dir.0.join(MTP_NORM_HIDDEN_FILE), &mtp_norm_hidden).unwrap();
    (dir, embed_bytes, ple_table, mtp_norm_embed, mtp_norm_hidden)
}

/// Builds a lightweight synthetic `Qwen4-35B-A3B` full-model (40 layers 0..=39) package
/// loadable on the mock SM80 driver: tiny inline payloads with `model qwen4_moe`,
/// real PLE hash metadata + `F32` `[1]` `weight_scale`, `embed_tokens.weight [16, 2048]`,
/// and final `lm_head`.
fn synthetic_qwen4_full_model_package(
    embed_bytes: &[u8],
    ple_table: &[u8],
    f32_ple_scale: bool,
) -> Vec<u8> {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer_specs = tensor_specs_for(spec);
    let qsa_specs = qsa_tensor_specs_for(spec);
    let head_specs = head_tensor_specs_for(spec);
    let mut tensors: Vec<(String, DType, Vec<u64>, Layout, Vec<u8>)> = Vec::new();
    for layer in 0..spec.num_layers {
        let qsa = is_qsa_layer(layer);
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
                if f32_ple_scale {
                    (
                        "ple_embedding.ngram_embedding.weight_scale",
                        DType::F32,
                        vec![1],
                        0.375f32.to_le_bytes().to_vec(),
                    )
                } else {
                    (
                        "ple_embedding.ngram_embedding.weight_scale",
                        DType::Bf16,
                        vec![1],
                        0x3ec0u16.to_le_bytes().to_vec(),
                    )
                },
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
    let extra = vec![
        format!("shape hybrid_decode 0-{} 1 16 4", spec.last_layer),
        format!(
            "host_tensor embed_tokens.weight bf16 16,{} row-major {EMBED_FILE} 0 {} {}",
            spec.hidden_size,
            embed_bytes.len(),
            digest_hex(sha256(embed_bytes).as_bytes())
        ),
        "provenance embed_tokens.weight host-copy synthetic".to_owned(),
        format!(
            "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight fp8e4m3 16,{} row-major {PLE_FILE} 0 {} {}",
            spec.ple_embed / 16,
            ple_table.len(),
            digest_hex(sha256(ple_table).as_bytes())
        ),
        "provenance layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight host-copy synthetic"
            .to_owned(),
    ];
    build_model_package("synthetic", spec, true, true, &tensors, &extra)
}

/// Builds a lightweight synthetic `Qwen4-35B-A3B` MTP layer-40 package loadable
/// on the mock SM80 driver.
fn synthetic_qwen4_mtp_package(
    embed_bytes: &[u8],
    mtp_norm_embed: &[u8],
    mtp_norm_hidden: &[u8],
) -> Vec<u8> {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer = spec.mtp_layer;
    let layer_specs = tensor_specs_for(spec);
    let qsa_specs = qsa_tensor_specs_for(spec);
    let head_specs = head_tensor_specs_for(spec);
    let mut tensors: Vec<(String, DType, Vec<u64>, Layout, Vec<u8>)> = Vec::new();
    for ts in &layer_specs {
        if ts.name.starts_with("linear_attn.") {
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
    for ts in &head_specs {
        if ts.name == "lm_head.weight" {
            continue;
        }
        let width = ts.dtype.byte_width() as usize;
        tensors.push((
            ts.name.to_owned(),
            ts.dtype,
            vec![1],
            ts.layout,
            vec![0u8; width],
        ));
    }
    for name in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.norm.weight"] {
        tensors.push((
            name.to_owned(),
            DType::Bf16,
            vec![1],
            Layout::RowMajor,
            vec![0u8; 2],
        ));
    }
    let extra = vec![
        format!("shape hybrid_decode {} 1 16 4", spec.mtp_layer),
        format!(
            "host_tensor embed_tokens.weight bf16 16,{} row-major {EMBED_FILE} 0 {} {}",
            spec.hidden_size,
            embed_bytes.len(),
            digest_hex(sha256(embed_bytes).as_bytes())
        ),
        "provenance embed_tokens.weight host-copy synthetic".to_owned(),
        format!(
            "host_tensor mtp.pre_fc_norm_embedding.weight bf16 {} row-major {MTP_NORM_EMBED_FILE} 0 {} {}",
            spec.hidden_size,
            mtp_norm_embed.len(),
            digest_hex(sha256(mtp_norm_embed).as_bytes())
        ),
        "provenance mtp.pre_fc_norm_embedding.weight host-copy synthetic".to_owned(),
        format!(
            "host_tensor mtp.pre_fc_norm_hidden.weight bf16 {} row-major {MTP_NORM_HIDDEN_FILE} 0 {} {}",
            spec.hc_width(),
            mtp_norm_hidden.len(),
            digest_hex(sha256(mtp_norm_hidden).as_bytes())
        ),
        "provenance mtp.pre_fc_norm_hidden.weight host-copy synthetic".to_owned(),
    ];
    build_model_package("synthetic", spec, false, true, &tensors, &extra)
}

fn queue_argmax_on(executor: &Layer0Executor<'_>, tokens: &[i32]) {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    mock::queue_download_contents(executor.scratch.head_argmax.address(), bytes);
}

#[test]
fn qwen4_35b_model_spec_geometry_and_auto_detection() {
    let q4 = QwenModelSpec::QWEN4_35B_A3B;
    assert_eq!(q4.num_layers, 40);
    assert_eq!(q4.last_layer, 39);
    assert_eq!(q4.mtp_layer, 40);
    assert_eq!(q4.hidden_size, 2048);
    assert_eq!(q4.hc_streams, 4);
    assert_eq!(q4.hc_width(), 8192);
    assert_eq!(q4.hc_lowrank, 256);
    assert_eq!(q4.hc_down_n, 272);
    assert_eq!(q4.experts, 256);
    assert_eq!(q4.top_k, 8);
    assert_eq!(q4.moe_intermediate, 512);
    assert_eq!(q4.gdn_num_v_heads, 32);
    assert_eq!(q4.gdn_conv_dim(), 8192);
    assert_eq!(q4.gdn_value_dim(), 4096);
    assert_eq!(q4.gdn_qkvz_width(), 12288);
    assert_eq!(q4.gdn_ba_stride(), 64);
    assert_eq!(q4.qsa_num_heads, 16);
    assert_eq!(q4.qsa_qkv_index_rows(), 9856);
    assert_eq!(q4.ple_embed, 2048);
    assert_eq!(q4.ple_kv_width(), 10240);
    assert_eq!(q4.vocab_size, 248_320);
    assert_eq!(q4.hc_down_n24_split_k(), 4);
    assert_eq!(q4.hc_combine_160_threads(), 128);
    assert_eq!(q4.hc_rms_splits(), 8);
    assert_eq!(q4.moe_splits(), 4);

    // 1. model qwen4_moe + Qwen4-35B-A3B tensors -> QWEN4_35B_A3B.
    let (bytes, _dir) = build_strict_qwen4_35b_manifest_package(
        "qwen4_moe",
        &[0, 1, 3],
        Some(1),
        true,
        false,
        false,
        |_, _, _, _| {},
    );
    let pkg = ExecutionPackage::parse(&bytes).unwrap();
    assert_eq!(
        QwenModelSpec::from_manifest(pkg.manifest()).unwrap(),
        QwenModelSpec::QWEN4_35B_A3B
    );

    // 2. model synthetic + Qwen4-35B-A3B tensor/state shapes -> infers QWEN4_35B_A3B.
    let (bytes_syn, _dir) = build_strict_qwen4_35b_manifest_package(
        "synthetic",
        &[0, 3],
        None,
        true,
        false,
        false,
        |_, _, _, _| {},
    );
    let pkg_syn = ExecutionPackage::parse(&bytes_syn).unwrap();
    assert_eq!(
        QwenModelSpec::from_manifest(pkg_syn.manifest()).unwrap(),
        QwenModelSpec::QWEN4_35B_A3B
    );

    // 3. model qwen4_exp with Qwen4-35B-A3B (H=2048) shapes -> mismatch rejected.
    let (bytes_exp_mismatch, _dir) = build_strict_qwen4_35b_manifest_package(
        "qwen4_exp",
        &[0, 3],
        None,
        true,
        false,
        false,
        |_, _, _, _| {},
    );
    let pkg_exp_mismatch = ExecutionPackage::parse(&bytes_exp_mismatch).unwrap();
    assert!(QwenModelSpec::from_manifest(pkg_exp_mismatch.manifest()).is_err());

    // 4. model qwen4_moe with mismatched Qwen3.8 state shapes (H=2560) -> error.
    let bad = build_model_package(
        "qwen4_moe",
        QwenModelSpec::QWEN38_FLASH_NEXT,
        false,
        false,
        &[],
        &["shape gdn_decode 0 1 16 4".to_owned()],
    );
    let pkg_bad = ExecutionPackage::parse(&bad).unwrap();
    assert!(QwenModelSpec::from_manifest(pkg_bad.manifest()).is_err());
}

#[test]
fn qwen4_35b_full_40_layer_and_mtp_40_strict_package_validation() {
    let q4 = QwenModelSpec::QWEN4_35B_A3B;
    let all_layers: Vec<u32> = (0..40).collect();
    let qsa_layers: Vec<u32> = all_layers
        .iter()
        .copied()
        .filter(|&l| is_qsa_layer(l))
        .collect();
    assert_eq!(qsa_layers, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);

    let open_host = |bytes: &[u8], dir: &TempDir| {
        let options = ExecutorOptions {
            host_dir: Some(dir.0.clone()),
            ..ExecutorOptions::default()
        };
        open_host_tensors(bytes, &options).unwrap().0.host_tensors.unwrap()
    };

    // Both F32 [1] and BF16 [1] PLE weight_scale validate cleanly on full 40L package.
    for f32_scale in [true, false] {
        let (bytes, dir) = build_strict_qwen4_35b_manifest_package(
            "qwen4_moe",
            &all_layers,
            Some(1),
            f32_scale,
            true,
            false,
            |_, _, _, _| {},
        );
        let host = open_host(&bytes, &dir);
        let pkg = ExecutionPackage::parse(&bytes).unwrap();
        let validated = pkg.validate().unwrap();
        let lp = LoadPackage::Validated(validated);
        assert_eq!(QwenModelSpec::from_manifest(lp.manifest()).unwrap(), q4);
        validate_package(&lp, q4, &all_layers, Some(1), &qsa_layers, Some(&host))
            .unwrap_or_else(|e| panic!("f32_scale={f32_scale} failed: {e}"));
    }

    // Wrong expert count (512 instead of 256) is rejected.
    let (wrong_experts, dir_bad) = build_strict_qwen4_35b_manifest_package(
        "qwen4_moe",
        &[0],
        None,
        true,
        false,
        false,
        |name, _, shape, _| {
            if name == "layers.0.mlp.experts.w13_weight" {
                shape[0] = 512;
            }
        },
    );
    let host_bad = open_host(&wrong_experts, &dir_bad);
    let lp_bad = LoadPackage::Validated(
        ExecutionPackage::parse(&wrong_experts)
            .unwrap()
            .validate()
            .unwrap(),
    );
    assert!(validate_package(&lp_bad, q4, &[0], None, &[], Some(&host_bad)).is_err());

    // Wrong qsa_qkv_index_proj shape (13952 instead of 9856) is rejected.
    let (wrong_qsa, dir_qsa) = build_strict_qwen4_35b_manifest_package(
        "qwen4_moe",
        &[3],
        None,
        true,
        false,
        false,
        |name, _, shape, _| {
            if name == "layers.3.self_attn.qkv_index_proj.weight" {
                shape[0] = 13952;
            }
        },
    );
    let host_qsa = open_host(&wrong_qsa, &dir_qsa);
    let lp_bad_qsa = LoadPackage::Validated(
        ExecutionPackage::parse(&wrong_qsa)
            .unwrap()
            .validate()
            .unwrap(),
    );
    assert!(validate_package(&lp_bad_qsa, q4, &[3], None, &[3], Some(&host_qsa)).is_err());

    // MTP layer 40 package validates strictly with Qwen4-35B-A3B.
    let (mtp_bytes, dir_mtp) = build_strict_qwen4_35b_manifest_package(
        "qwen4_moe",
        &[40],
        None,
        true,
        true,
        true,
        |_, _, _, _| {},
    );
    let host_mtp = open_host(&mtp_bytes, &dir_mtp);
    let lp_mtp = LoadPackage::Validated(
        ExecutionPackage::parse(&mtp_bytes)
            .unwrap()
            .validate()
            .unwrap(),
    );
    assert_eq!(QwenModelSpec::from_manifest(lp_mtp.manifest()).unwrap(), q4);
    validate_package(&lp_mtp, q4, &[40], None, &[40], Some(&host_mtp)).unwrap();
}

#[test]
fn qwen4_35b_ple_host_accepts_f32_and_bf16_weight_scale() {
    let (host_dir, embed_bytes, ple_table, _, _) = synthetic_qwen4_host_dir();
    for (f32_scale, expected) in [(true, 0.375f32), (false, 0.375f32)] {
        let pkg_bytes = synthetic_qwen4_full_model_package(&embed_bytes, &ple_table, f32_scale);
        let validated = ExecutionPackage::parse(&pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let options = ExecutorOptions {
            host_dir: Some(host_dir.0.clone()),
            ..ExecutorOptions::default()
        };
        let (options, _) = open_host_tensors(&pkg_bytes, &options).unwrap();
        let host = options.host_tensors.unwrap();
        let ple = crate::ple::PleHost::from_package(&validated, host, 1)
            .unwrap()
            .expect("layer 1 PLE host");
        assert!(
            (ple.scale - expected).abs() < 1e-6,
            "f32_scale={f32_scale}: got {}, expected {expected}",
            ple.scale
        );
    }
}

#[test]
fn qwen4_35b_cuda_backend_abi_validation_accepts_q4_and_rejects_q38() {
    use super::cuda_pack_test::edit_manifest;

    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let q4 = QwenModelSpec::QWEN4_35B_A3B;
    let q38 = QwenModelSpec::QWEN38_FLASH_NEXT;

    // 1. gdn_cuda (HV=32, CONV_DIM=8192, VALUE_DIM=4096, BA_STRIDE=64, STRIDE_CONV_STATE_SEQ=57344)
    let gdn_dir = TempDir::new("gdn_cuda_q4");
    gdn_cuda::write_mock_pack_with_delta_replay(&gdn_dir.0);
    edit_manifest(&gdn_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HV") {
                    cs.insert("HV".into(), json!(32));
                }
                if cs.contains_key("CONV_DIM") {
                    cs.insert("CONV_DIM".into(), json!(8192));
                }
                if cs.contains_key("VALUE_DIM") {
                    cs.insert("VALUE_DIM".into(), json!(4096));
                }
                if cs.contains_key("BA_STRIDE") {
                    cs.insert("BA_STRIDE".into(), json!(64));
                }
                if cs.contains_key("STRIDE_CONV_STATE_SEQ") {
                    cs.insert("STRIDE_CONV_STATE_SEQ".into(), json!(57344));
                }
                if cs.contains_key("CONV_CHUNKS") {
                    cs.insert("CONV_CHUNKS".into(), json!(64));
                }
                if cs.contains_key("C") {
                    cs.insert("C".into(), json!(8192));
                }
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = grid
                    .replace("48", "32")
                    .replace("80", "64")
                    .replace(", 12,", ", 8,")
                    .replace("(20, 1, 1)", "(16, 1, 1)");
                k["grid"] = json!(updated);
            }
        }
    });
    gdn_cuda::GdnCudaBackend::load_with_spec(&ctx, &gdn_dir.0, true, true, true, q4).unwrap();
    assert!(gdn_cuda::GdnCudaBackend::load_with_spec(&ctx, &gdn_dir.0, true, true, true, q38).is_err());

    // 2. gdn_chunk_cuda (HV=32, CONV_DIM=8192, BA_STRIDE=64, STRIDE_CONV_STATE_SEQ=57344)
    let gdn_chunk_dir = TempDir::new("gdn_chunk_cuda_q4");
    gdn_chunk_cuda::write_mock_pack_v2(&gdn_chunk_dir.0);
    edit_manifest(&gdn_chunk_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HV") {
                    cs.insert("HV".into(), json!(32));
                }
                if cs.contains_key("CONV_DIM") {
                    cs.insert("CONV_DIM".into(), json!(8192));
                }
                if cs.contains_key("BA_STRIDE") {
                    cs.insert("BA_STRIDE".into(), json!(64));
                }
                if cs.contains_key("STRIDE_CONV_STATE_SEQ") {
                    cs.insert("STRIDE_CONV_STATE_SEQ".into(), json!(57344));
                }
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = grid.replace("48", "32").replace("80", "64");
                k["grid"] = json!(updated);
            }
        }
    });
    gdn_chunk_cuda::GdnChunkCudaBackend::load_with_spec(&ctx, &gdn_chunk_dir.0, false, q4).unwrap();
    assert!(
        gdn_chunk_cuda::GdnChunkCudaBackend::load_with_spec(&ctx, &gdn_chunk_dir.0, false, q38)
            .is_err()
    );

    // 3. hc_cuda (H=2048, HC=4, R=256, HC_DOWN_MAX_N=272, SPLIT_K=4, HC_COMBINE_160_THREADS=128)
    let stream = ctx.stream().unwrap();
    let hc_dir = TempDir::new("hc_cuda_q4");
    hc_cuda::write_mock_pack(&hc_dir.0);
    edit_manifest(&hc_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            let name = k["name"].as_str().unwrap().to_owned();
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HC_H") {
                    cs.insert("HC_H".into(), json!(2048));
                }
                if cs.contains_key("HC_R") {
                    cs.insert("HC_R".into(), json!(256));
                }
                if cs.contains_key("HC_DOWN_MAX_N") {
                    cs.insert("HC_DOWN_MAX_N".into(), json!(272));
                }
                if cs.contains_key("SPLIT_K") {
                    cs.insert("SPLIT_K".into(), json!(4));
                }
                if cs.contains_key("CHUNKS") {
                    cs.insert("CHUNKS".into(), json!(4));
                }
            }
            if name == "hc_combine_norm_160_cuda" {
                k["num_warps"] = json!(4);
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = grid
                    .replace("2560", "2048")
                    .replace("40", "32")
                    .replace("10", "8")
                    .replace("70", "48")
                    .replace(", 5,", ", 4,")
                    .replace(", 5)", ", 4)");
                k["grid"] = json!(updated);
            }
        }
    });
    hc_cuda::HcCudaBackend::load_with_spec(
        &ctx,
        &stream,
        &hc_dir.0,
        QwenHcCudaMode::W8a16,
        true,
        true,
        true,
        true,
        16,
        q4,
    )
    .unwrap();
    assert!(
        hc_cuda::HcCudaBackend::load_with_spec(
            &ctx,
            &stream,
            &hc_dir.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            true,
            true,
            16,
            q38
        )
        .is_err()
    );

    // 4. router_cuda (EXPERTS=256, TOPK=8, H=2048, N=512, C=8192, grids "(M, 8, 1)" / "(M, 4, 1)" / "16")
    let router_dir = TempDir::new("router_cuda_q4");
    router_cuda::write_mock_pack_v18(&router_dir.0);
    edit_manifest(&router_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            let name = k["name"].as_str().unwrap().to_owned();
            if let Some(cs) = k["constexprs"].as_object_mut() {
                for (ck, cv) in cs.iter_mut() {
                    match (ck.as_str(), cv.as_u64()) {
                        ("EXPERTS" | "E", Some(512)) => *cv = json!(256),
                        ("TOPK", Some(10)) => *cv = json!(8),
                        ("H" | "HIDDEN" | "EMBED_DIM" | "PLE_DIM", Some(2560)) => *cv = json!(2048),
                        ("N", Some(640)) => *cv = json!(512),
                        ("C" | "CONV_DIM" | "HC_WIDTH", Some(10240)) => *cv = json!(8192),
                        ("BA_WIDTH" | "BA_STRIDE", Some(96)) => *cv = json!(64),
                        ("HALF_WIDTH" | "HV", Some(48)) => *cv = json!(32),
                        ("QKVZ_WIDTH", Some(16384)) => *cv = json!(12288),
                        ("DOWN_WIDTH", Some(336)) => *cv = json!(272),
                        ("LOWRANK_WIDTH", Some(320)) => *cv = json!(256),
                        ("VALUE_DIM", Some(6144)) => *cv = json!(4096),
                        _ => {}
                    }
                }
            }
            if matches!(
                name.as_str(),
                "silu_and_mul_strided_bf16_v2"
                    | "moe_reduce_shared_gate_strided_bf16_v4"
                    | "ple_decode_gate_bf16_cuda"
            ) {
                k["num_warps"] = json!(4);
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = if name.contains("ple_short_conv_prefill") {
                    "(cdiv(M, 8), 16, 1)".to_owned()
                } else if name.contains("ple_short_conv_decode") {
                    grid.replace("(B, 20, 1)", "(B, 16, 1)")
                } else if name.contains("ple_decode_conv") {
                    "(16, 1, 1)".to_owned()
                } else if name.contains("ple_decode_gate") {
                    "(M, 4, 1)".to_owned()
                } else if name.contains("embed_ple_unpack") {
                    "(M, 4, 1)".to_owned()
                } else {
                    grid.replace("(M, 10, 1)", "(M, 8, 1)")
                        .replace("(M, 5, 1)", "(M, 4, 1)")
                };
                k["grid"] = json!(updated);
            }
        }
    });
    router_cuda::RouterCudaBackend::load_with_spec(&ctx, &router_dir.0, true, true, q4).unwrap();
    assert!(
        router_cuda::RouterCudaBackend::load_with_spec(&ctx, &router_dir.0, true, true, q38)
            .is_err()
    );

    // 5. qsa_prefill_cuda (HEADS=16, QKV_STRIDE=9856, merge grid "(M, 4, 1)", merge_one_head "(M, 16, 1)")
    let qsa_pf_dir = TempDir::new("qsa_prefill_cuda_q4");
    qsa_prefill_cuda::write_mock_pack(&qsa_pf_dir.0);
    edit_manifest(&qsa_pf_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HEADS") {
                    cs.insert("HEADS".into(), json!(16));
                }
                if cs.contains_key("QKV_STRIDE") {
                    cs.insert("QKV_STRIDE".into(), json!(9856));
                }
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = grid
                    .replace("(M, 6, 1)", "(M, 4, 1)")
                    .replace("(M, 24, 1)", "(M, 16, 1)");
                k["grid"] = json!(updated);
            }
        }
    });
    qsa_prefill_cuda::QsaPrefillCudaBackend::load_with_spec(&ctx, &qsa_pf_dir.0, q4).unwrap();
    assert!(
        qsa_prefill_cuda::QsaPrefillCudaBackend::load_with_spec(&ctx, &qsa_pf_dir.0, q38).is_err()
    );

    // 6. qsa_cuda (prep_fused grid "(M, 25, 1)", tree grid "(M, 20, 1)", HEADS=16, QKV_STRIDE=9856)
    let qsa_dir = TempDir::new("qsa_cuda_q4");
    qsa_cuda::write_mock_pack_with_tree(&qsa_dir.0);
    edit_manifest(&qsa_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HEADS") {
                    cs.insert("HEADS".into(), json!(16));
                }
                if cs.contains_key("QKV_STRIDE") {
                    cs.insert("QKV_STRIDE".into(), json!(9856));
                }
            }
            if let Some(grid) = k["grid"].as_str() {
                let updated = grid
                    .replace("(M, 33, 1)", "(M, 25, 1)")
                    .replace("(M, 28, 1)", "(M, 20, 1)");
                k["grid"] = json!(updated);
            }
        }
    });
    qsa_cuda::QsaCudaBackend::load_for_with_spec(&ctx, &qsa_dir.0, true, true, q4).unwrap();
    assert!(qsa_cuda::QsaCudaBackend::load_for_with_spec(&ctx, &qsa_dir.0, true, true, q38).is_err());

    // 7. topk_cuda (HIDDEN_SIZE=2048 for mtp_chain_step_link_* kernels)
    let topk_dir = TempDir::new("topk_cuda_q4");
    topk_cuda::write_mock_pack_v8(&topk_dir.0);
    edit_manifest(&topk_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            if let Some(cs) = k["constexprs"].as_object_mut() {
                if cs.contains_key("HIDDEN_SIZE") {
                    cs.insert("HIDDEN_SIZE".into(), json!(2048));
                }
                if cs.contains_key("HC_WIDTH") {
                    cs.insert("HC_WIDTH".into(), json!(8192));
                }
            }
        }
    });
    topk_cuda::TopkCudaBackend::load_with_spec(&ctx, &topk_dir.0, q4).unwrap();
    assert!(topk_cuda::TopkCudaBackend::load_with_spec(&ctx, &topk_dir.0, q38).is_err());
}

#[test]
fn single_rank_qwen4_35b_e2e_prefill_decode_mtp_verify_commit_rollback_and_scheduler() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let qsa = mock_qsa_kernel_pack_q4();
    let (host_dir, embed_bytes, ple_table, mtp_norm_embed, mtp_norm_hidden) =
        synthetic_qwen4_host_dir();

    let full_pkg = synthetic_qwen4_full_model_package(&embed_bytes, &ple_table, true);
    let mtp_pkg = synthetic_qwen4_mtp_package(&embed_bytes, &mtp_norm_embed, &mtp_norm_hidden);

    let full_opts = ExecutorOptions {
        final_head: true,
        head_multi: true,
        pipeline_payload: false,
        layers: Some((0, 39)),
        slots: Some(8),
        host_dir: Some(host_dir.0.clone()),
        qsa_kernels: Some(qsa.0.clone()),
        ..ExecutorOptions::default()
    };
    let (full_opts, _) = open_host_tensors(&full_pkg, &full_opts).unwrap();
    let (target_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&full_pkg).unwrap(),
        &kernels.0,
        false,
        &full_opts,
    )
    .unwrap();
    assert_eq!(target_exec.model_spec(), QwenModelSpec::QWEN4_35B_A3B);
    assert_eq!(target_exec.layers().len(), 40);
    assert!(target_exec.has_embedding());
    assert!(target_exec.has_final_head());
    let shared_lm_head = target_exec
        .shared_lm_head()
        .expect("single-GPU target shares lm_head on same device");

    let mtp_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        slots: Some(8),
        host_dir: Some(host_dir.0.clone()),
        qsa_kernels: Some(qsa.0.clone()),
        ..ExecutorOptions::default()
    };
    let (mtp_opts, _) = open_host_tensors(&mtp_pkg, &mtp_opts).unwrap();
    let mtp_host = Arc::clone(mtp_opts.host_tensors.as_ref().unwrap());
    let (mut mtp_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&mtp_pkg).unwrap(),
        &kernels.0,
        false,
        &mtp_opts,
    )
    .unwrap();
    assert_eq!(mtp_exec.model_spec(), QwenModelSpec::QWEN4_35B_A3B);
    assert_eq!(mtp_exec.layers(), [40]);
    mtp_exec.install_shared_lm_head(shared_lm_head).unwrap();

    let generator = SingleRankGenerator::new(target_exec).unwrap();
    let drafter = MtpDrafter::new(mtp_exec, mtp_host)
        .unwrap()
        .into_batched()
        .unwrap();

    // 1. Direct SingleRankMtpBackend verify/commit/rollback + zero PP=2 transfer.
    let mut backend = SingleRankMtpBackend::new(generator, drafter, 4).unwrap();
    let slots: Vec<_> = (0..3).map(|_| backend.admit().unwrap()).collect();

    // Prefill all 3 slots through BatchBackend::prefill_chunks (MTP absorb + draft).
    queue_argmax_on(backend.generator().executor(), &[7, 6, 5]);
    mock::clear_peer_copies();
    let prefill_inputs = [
        BatchPrefillInput {
            slot: slots[0],
            token_ids: &[1, 2, 3],
            next_first: None,
            want_drafts: true,
        },
        BatchPrefillInput {
            slot: slots[1],
            token_ids: &[2, 3, 4],
            next_first: None,
            want_drafts: true,
        },
        BatchPrefillInput {
            slot: slots[2],
            token_ids: &[3, 4, 5],
            next_first: None,
            want_drafts: true,
        },
    ];
    let prefill_outcomes = backend.prefill_chunks(&prefill_inputs).unwrap();
    assert_eq!(prefill_outcomes.len(), 3);
    assert!(
        mock::peer_copies().is_empty(),
        "single-GPU serving must perform zero PP=2 peer copies"
    );
    for (i, slot) in slots.iter().enumerate() {
        assert_eq!(prefill_outcomes[i].drafts.len(), 4);
        assert_eq!(backend.generator().committed_position(slot.target).unwrap(), 2);
        assert_eq!(backend.drafter().base_position(slot.drafter), 2);
    }

    // Verify round: A accepts 0, B accepts all 4, C accepts 2 (different commit/rollback counts).
    queue_argmax_on(
        backend.generator().executor(),
        &[5, 0, 0, 0, 0, 2, 3, 4, 5, 6, 3, 4, 7, 0, 0],
    );
    let round_outcomes = backend
        .mtp_round(
            &[
                (slots[0], 7, vec![1, 2, 3, 4]),
                (slots[1], 6, vec![2, 3, 4, 5]),
                (slots[2], 5, vec![3, 4, 5, 6]),
            ],
            &[],
        )
        .unwrap();
    assert!(mock::peer_copies().is_empty());
    assert_eq!(
        round_outcomes.iter().map(|o| o.accepted).collect::<Vec<_>>(),
        [0, 4, 2]
    );
    assert_eq!(round_outcomes[0].emitted, [5]);
    assert_eq!(round_outcomes[1].emitted, [2, 3, 4, 5, 6]);
    assert_eq!(round_outcomes[2].emitted, [3, 4, 7]);
    assert_eq!(backend.generator().committed_position(slots[0].target).unwrap(), 3);
    assert_eq!(backend.generator().committed_position(slots[1].target).unwrap(), 7);
    assert_eq!(backend.generator().committed_position(slots[2].target).unwrap(), 5);
    assert_eq!(backend.drafter().base_position(slots[0].drafter), 3);
    assert_eq!(backend.drafter().base_position(slots[1].drafter), 7);
    assert_eq!(backend.drafter().base_position(slots[2].drafter), 5);
    assert_eq!(backend.stats().rounds, 3);
    assert_eq!(backend.stats().accepted_drafts, 6);

    // Second verify round on rolled-back state succeeds cleanly (drafter rewound + re-absorbed).
    queue_argmax_on(backend.generator().executor(), &[0; 15]);
    let round2 = backend
        .mtp_round(
            &[
                (slots[0], 5, vec![0, 0, 0, 0]),
                (slots[1], 6, vec![0, 0, 0, 0]),
                (slots[2], 7, vec![0, 0, 0, 0]),
            ],
            &[],
        )
        .unwrap();
    assert_eq!(
        round2.iter().map(|o| o.accepted).collect::<Vec<_>>(),
        [4, 4, 4]
    );
    for slot in slots {
        backend.release(slot).unwrap();
    }

    // 2. Plug SingleRankMtpBackend directly into BatchedScheduler with PromptPrefixCache!
    let mut scheduler = BatchedScheduler::new(backend, 4, 8, 4096, vec![15])
        .with_batched_prefill(true)
        .with_prefix_cache(2);
    // Queue argmax = 1 (non-EOS) for prefill/decode steps; BatchedScheduler stops at max_tokens=3.
    let req1: u64 = 1;
    let req2: u64 = 2;
    scheduler.submit(req1, vec![1, 2, 3, 4], 3).unwrap();
    scheduler.submit(req2, vec![1, 2, 3, 5], 3).unwrap();
    let mut emitted1 = Vec::new();
    let mut emitted2 = Vec::new();
    let mut done1 = false;
    let mut done2 = false;
    let mut events = Vec::new();
    for _ in 0..16 {
        if done1 && done2 {
            break;
        }
        queue_argmax_on(scheduler.backend().generator().executor(), &[1; 16]);
        events.clear();
        scheduler.step(&mut events).unwrap();
        for event in events.drain(..) {
            match event {
                crate::serve::engine::BatchEvent::Token { id, token } => {
                    if id == req1 {
                        emitted1.push(token);
                    } else if id == req2 {
                        emitted2.push(token);
                    }
                }
                crate::serve::engine::BatchEvent::Finished { id, .. } => {
                    if id == req1 {
                        done1 = true;
                    } else if id == req2 {
                        done2 = true;
                    }
                }
                crate::serve::engine::BatchEvent::Failed { id, cancelled } => {
                    panic!("request {id} failed (cancelled={cancelled})");
                }
            }
        }
    }
    assert!(done1 && done2, "both scheduled single-GPU MTP requests must finish");
    assert_eq!(emitted1.len(), 3);
    assert_eq!(emitted2.len(), 3);
    assert!(mock::peer_copies().is_empty());
}

#[test]
fn single_rank_native_engine_qwen4_35b_serial_prefill_decode_and_eos() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let qsa = mock_qsa_kernel_pack_q4();
    let (host_dir, embed_bytes, ple_table, _, _) = synthetic_qwen4_host_dir();
    let full_pkg = synthetic_qwen4_full_model_package(&embed_bytes, &ple_table, true);

    let full_opts = ExecutorOptions {
        final_head: true,
        pipeline_payload: false,
        layers: Some((0, 39)),
        slots: Some(4),
        host_dir: Some(host_dir.0.clone()),
        qsa_kernels: Some(qsa.0.clone()),
        ..ExecutorOptions::default()
    };
    let (full_opts, _) = open_host_tensors(&full_pkg, &full_opts).unwrap();
    let (target_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&full_pkg).unwrap(),
        &kernels.0,
        false,
        &full_opts,
    )
    .unwrap();
    let loaded = LoadedSingleRankEngine {
        generator: SingleRankGenerator::new(target_exec).unwrap(),
        drafter: None,
        draft_vocab: None,
        draft_head_additional_device_bytes: 0,
    };
    let mut config = EngineConfig::default();
    config.prefill_chunk = 4;
    let mut engine = SingleRankNativeEngine::new(loaded, &config).unwrap();
    let mut emitted = Vec::new();
    let outcome = engine
        .generate(&[1, 2, 3, 4, 5], 4, &[15], &mut |tokens| {
            emitted.extend_from_slice(tokens);
            true
        })
        .unwrap();
    assert_eq!(
        outcome,
        crate::serve::engine::GenerateOutcome::Finished { stop: false }
    );
    assert_eq!(emitted.len(), 4);
    assert!(mock::peer_copies().is_empty());
}

#[test]
fn qwen4_35b_python_builder_manifests_pass_rust_abi_validation() {
    let dir = TempDir::new("py_abi_crosscheck_q4");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let script = r#"
import hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "tools"))
import gdn_cuda, gdn_chunk_cuda, qsa_cuda, qsa_prefill_cuda, hc_cuda, router_cuda, marlin_moe, topk_cuda
out = sys.argv[2]
dummy = b"dummy-cubin-abi-check"
sha = hashlib.sha256(dummy).hexdigest()
def dump(name, m):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    cubins = set()
    if "cubin" in m: cubins.add(m["cubin"])
    for k in m.get("kernels", []):
        if "cubin" in k: cubins.add(k["cubin"])
    for c in cubins:
        open(os.path.join(d, c), "wb").write(dummy)
    open(os.path.join(d, "manifest.json"), "w").write(json.dumps(m))
dump("gdn_cuda", gdn_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
dump("gdn_chunk_cuda", gdn_chunk_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
dump("qsa_cuda", qsa_cuda.manifest_for_digest(sha, tree_sha256_hex=sha, prep_sha256_hex=sha, arch="qwen4_35b"))
dump("qsa_prefill_cuda", qsa_prefill_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
dump("hc_cuda", hc_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
dump("router_cuda", router_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
dump("marlin_moe", marlin_moe.manifest_for_digests({"marlin_moe.cubin": sha, "repack.cubin": sha}, arch="qwen4_35b"))
dump("topk_cuda", topk_cuda.manifest_for_digest(sha, arch="qwen4_35b"))
"#;
    let status = std::process::Command::new("python3")
        .args(["-c", script])
        .arg(repo_root)
        .arg(&dir.0)
        .status()
        .expect("python3 must run");
    assert!(status.success(), "python manifest generator failed");

    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = ctx.stream().unwrap();
    let q4 = QwenModelSpec::QWEN4_35B_A3B;

    gdn_cuda::GdnCudaBackend::load_with_spec(&ctx, &dir.0.join("gdn_cuda"), true, true, true, q4)
        .expect("gdn_cuda Python manifest must pass Rust Q4 ABI");
    gdn_chunk_cuda::GdnChunkCudaBackend::load_with_spec(
        &ctx,
        &dir.0.join("gdn_chunk_cuda"),
        true,
        q4,
    )
    .expect("gdn_chunk_cuda Python manifest must pass Rust Q4 ABI");
    qsa_cuda::QsaCudaBackend::load_for_with_spec(&ctx, &dir.0.join("qsa_cuda"), true, true, q4)
        .expect("qsa_cuda Python manifest must pass Rust Q4 ABI");
    qsa_prefill_cuda::QsaPrefillCudaBackend::load_with_spec(&ctx, &dir.0.join("qsa_prefill_cuda"), q4)
        .expect("qsa_prefill_cuda Python manifest must pass Rust Q4 ABI");
    hc_cuda::HcCudaBackend::load_with_spec(
        &ctx,
        &stream,
        &dir.0.join("hc_cuda"),
        QwenHcCudaMode::W8a16,
        true,
        true,
        true,
        true,
        16,
        q4,
    )
    .expect("hc_cuda Python manifest must pass Rust Q4 ABI");
    router_cuda::RouterCudaBackend::load_with_spec(&ctx, &dir.0.join("router_cuda"), true, true, q4)
        .expect("router_cuda Python manifest must pass Rust Q4 ABI");
    marlin::MarlinBackend::load_with_spec(
        &ctx,
        &stream,
        &dir.0.join("marlin_moe"),
        MoeAlign::default(),
        80,
        8,
        true,
        q4,
    )
    .expect("marlin_moe Python manifest must pass Rust Q4 ABI");
    topk_cuda::TopkCudaBackend::load_with_spec(&ctx, &dir.0.join("topk_cuda"), q4)
        .expect("topk_cuda Python manifest must pass Rust Q4 ABI");
}

fn mock_marlin_pack_q4(dual_w13_global_scale: bool) -> TempDir {
    let dir = TempDir::new("marlin_moe_q4");
    let gemm_arguments = json!([
        {"name":"A","type":"*bf16"}, {"name":"B","type":"*u8"},
        {"name":"C","type":"*bf16"}, {"name":"C_tmp","type":"*fp32"},
        {"name":"b_bias","type":"*bf16"}, {"name":"a_scales","type":"*fp32"},
        {"name":"scales","type":"*u8"}, {"name":"global_scale","type":"*fp32"},
        {"name":"zp","type":"*u8"}, {"name":"sorted_token_ids","type":"*i32"},
        {"name":"expert_ids","type":"*i32"}, {"name":"num_tokens_past_padded","type":"*i32"},
        {"name":"topk_weights","type":"*fp32"}, {"name":"top_k","type":"i32"},
        {"name":"mul_topk_weights","type":"i32"}, {"name":"prob_m","type":"i32"},
        {"name":"prob_n","type":"i32"}, {"name":"prob_k","type":"i32"},
        {"name":"locks","type":"*i32"}, {"name":"has_bias","type":"i32"},
        {"name":"use_atomic_add","type":"i32"}, {"name":"use_fp32_reduce","type":"i32"}
    ]);
    let mut entries = Vec::new();
    let marlin_digest = digest_hex(sha256(b"marlin q4 mock cubin").as_bytes());
    for (name, k, n, threads, shared) in [
        ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57_600),
        ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28_928),
        ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37_120),
    ] {
        let mut constexprs = json!({
            "MOE_BLOCK_SIZE": 8, "THREAD_K": k, "THREAD_N": n,
            "THREADS": threads, "STAGES": 4, "GROUP_BLOCKS": 1
        });
        if dual_w13_global_scale {
            constexprs["dual_w13_global_scale"] = json!(1);
        }
        entries.push(json!({
            "name": name, "entry_symbol": name, "arguments": gemm_arguments.clone(),
            "hidden_arguments": [], "constexprs": constexprs,
            "num_warps": threads / 32, "num_stages": 4,
            "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "marlin_moe.cubin", "sha256": marlin_digest.clone()
        }));
    }
    let repack_digest = digest_hex(sha256(b"repack q4 mock cubin").as_bytes());
    for (name, arguments, warps, shared, constexprs) in [
        (
            "marlin_repack_nvfp4",
            json!([
                {"name":"input","type":"*u8"}, {"name":"output","type":"*u8"},
                {"name":"size_k","type":"i32"}, {"name":"size_n","type":"i32"},
                {"name":"input_expert_stride","type":"i32"},
                {"name":"output_expert_stride","type":"i32"}
            ]),
            8,
            4096,
            json!({}),
        ),
        (
            "marlin_zero_i32",
            json!([{"name":"values","type":"*i32"}, {"name":"count","type":"i32"}]),
            4,
            0,
            json!({}),
        ),
        (
            "marlin_nvfp4_scale_reduce",
            json!([
                {"name":"scales","type":"*u8"}, {"name":"max_scaled","type":"*u32"},
                {"name":"count","type":"i32"}
            ]),
            4,
            0,
            json!({}),
        ),
        (
            "marlin_nvfp4_process_scales",
            json!([
                {"name":"input","type":"*u8"}, {"name":"output","type":"*u8"},
                {"name":"max_scaled","type":"*u32"}, {"name":"groups","type":"i32"},
                {"name":"size_n","type":"i32"}
            ]),
            4,
            0,
            json!({}),
        ),
        (
            "marlin_nvfp4_process_global_scales",
            json!([
                {"name":"input","type":"*fp32"}, {"name":"output","type":"*fp32"},
                {"name":"max_scaled","type":"*u32"}, {"name":"experts","type":"i32"},
                {"name":"input_stride","type":"i32"}
            ]),
            4,
            0,
            if dual_w13_global_scale {
                json!({"dual_w13_global_scale": 1})
            } else {
                json!({})
            },
        ),
        (
            "marlin_moe_align8",
            json!([
                {"name":"topk_ids","type":"*i32"}, {"name":"sorted_token_ids","type":"*i32"},
                {"name":"expert_ids","type":"*i32"}, {"name":"total_tokens_post_pad","type":"*i32"},
                {"name":"tokens","type":"i32"}, {"name":"max_num_tokens_padded","type":"*i32"},
                {"name":"max_num_m_blocks","type":"i32"}
            ]),
            8,
            0,
            json!({"EXPERTS": 256, "TOPK": 8}),
        ),
    ] {
        // Fix max_num_tokens_padded type on align8:
        let mut args_val = arguments;
        if name == "marlin_moe_align8" {
            args_val[5]["type"] = json!("i32");
        }
        entries.push(json!({
            "name": name, "entry_symbol": name, "arguments": args_val,
            "hidden_arguments": [], "constexprs": constexprs, "num_warps": warps,
            "num_stages": 4, "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "repack.cubin", "sha256": repack_digest.clone()
        }));
    }
    std::fs::write(dir.0.join("marlin_moe.cubin"), b"marlin q4 mock cubin").unwrap();
    std::fs::write(dir.0.join("repack.cubin"), b"repack q4 mock cubin").unwrap();
    let manifest = json!({
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": entries
    });
    std::fs::write(
        dir.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir
}

fn synthetic_qwen4_two_layer_marlin_package() -> Vec<u8> {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer_specs = tensor_specs_for(spec);
    let mut tensors: Vec<(String, DType, Vec<u64>, Layout, Vec<u8>)> = Vec::new();
    for layer in 0..2u32 {
        for ts in &layer_specs {
            let (shape, payload) = match ts.name {
                "mlp.experts.w13_weight" => (
                    vec![spec.experts as u64, 16],
                    vec![0x11u8; spec.experts * 16],
                ),
                "mlp.experts.w13_weight_scale" => (
                    vec![spec.experts as u64, 8],
                    vec![0x22u8; spec.experts * 8],
                ),
                "mlp.experts.w13_weight_scale_2" => (
                    vec![spec.experts as u64, 2],
                    vec![0u8; spec.experts * 2 * 4],
                ),
                "mlp.experts.w2_weight" => (
                    vec![spec.experts as u64, 12],
                    vec![0x33u8; spec.experts * 12],
                ),
                "mlp.experts.w2_weight_scale" => (
                    vec![spec.experts as u64, 6],
                    vec![0x44u8; spec.experts * 6],
                ),
                "mlp.experts.w2_weight_scale_2" => (
                    vec![spec.experts as u64],
                    vec![0u8; spec.experts * 4],
                ),
                _ => {
                    let width = ts.dtype.byte_width() as usize;
                    (vec![1], vec![0u8; width])
                }
            };
            tensors.push((
                format!("layers.{layer}.{}", ts.name),
                ts.dtype,
                shape,
                ts.layout,
                payload,
            ));
        }
    }
    let extra = vec!["shape gdn_decode 0-1 1 16 4".to_owned()];
    build_model_package("qwen4_moe", spec, false, false, &tensors, &extra)
}

#[test]
fn moe_offload_rejects_triton_and_marlin_hybrid_backends() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let marlin_dir = mock_marlin_pack_q4(true);
    let pkg = synthetic_qwen4_two_layer_marlin_package();

    for bad_backend in [MoeBackend::Triton, MoeBackend::MarlinHybrid] {
        let opts = ExecutorOptions {
            moe_backend: bad_backend,
            moe_gpu_layers: Some(1),
            marlin_kernels: Some(marlin_dir.0.clone()),
            ..ExecutorOptions::default()
        };
        let err = Layer0Executor::load_timed_impl(
            &ctx,
            ExecutionPackage::parse(&pkg).unwrap(),
            &kernels.0,
            false,
            &opts,
        )
        .err()
        .expect("non-Marlin backend with moe_gpu_layers must be rejected");
        assert!(
            err.to_string().contains("--moe-gpu-layers requires --moe-backend marlin"),
            "unexpected error for {bad_backend:?}: {err}"
        );
    }
}

#[test]
fn moe_offload_gpu_layers_0_and_1_skip_bulk_upload_and_run_sparse_and_full_stream() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let marlin_dir = mock_marlin_pack_q4(true);
    let marlin_fast_dir = TempDir::new("marlin_fast_q4");
    marlin_fast::write_mock_qwen_swiglu_pack(&marlin_fast_dir.0);
    let pkg = synthetic_qwen4_two_layer_marlin_package();

    // 1. `--moe-gpu-layers 1` with MarlinFast + FusedSwiGLU + SinglePass + requested CudaGraph:
    //    layer 0 stays GPU-resident, layer 1 is offloaded, and whole-step CUDA graph auto-disables.
    let opts_g1 = ExecutorOptions {
        pipeline_payload: true,
        moe_backend: MoeBackend::Marlin,
        moe_gpu_layers: Some(1),
        marlin_kernels: Some(marlin_dir.0.clone()),
        marlin_moe_fast: true,
        marlin_moe_fast_kernels: Some(marlin_fast_dir.0.clone()),
        qwen_moe_fused_swiglu: true,
        gdn_kernels: GdnKernels::ChunkPrefill,
        cuda_graph: true,
        fast_startup_single_pass: true,
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let (mut exec_g1, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&pkg).unwrap(),
        &kernels.0,
        false,
        &opts_g1,
    )
    .unwrap();
    assert_eq!(exec_g1.moe_offloaded_layers(), 1);
    assert!(
        !exec_g1.cuda_graph_enabled(),
        "whole-step CUDA graph capture must auto-disable when layers are offloaded"
    );
    for suffix in moe_offload::EXPERT_TENSOR_SUFFIXES {
        assert!(
            exec_g1
                .tensors
                .contains_key(&format!("layers.0.mlp.experts.{suffix}")),
            "layer 0 GPU-resident tensor {suffix} must remain in GPU tensors"
        );
        assert!(
            !exec_g1
                .tensors
                .contains_key(&format!("layers.1.mlp.experts.{suffix}")),
            "layer 1 offloaded tensor {suffix} must NOT be retained in GPU tensors"
        );
    }

    // Run sparse decode (M=1 and M=5) and full-layer prefill (M=64) cleanly.
    let req = exec_g1.acquire().unwrap();
    let hidden_dim = QwenModelSpec::QWEN4_35B_A3B.hc_width();

    for batch in [1usize, 5, 64] {
        mock::clear_launches();
        mock::clear_uploads();
        let req_item = DecodeRequest {
            request: req,
            tokens_bf16: vec![0u16; batch * hidden_dim],
            token_ids: (0..batch as i64).collect(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        if batch <= MAX_TOKENS {
            exec_g1.step(&[req_item]).unwrap();
        } else {
            exec_g1.step_generation_prefill_timed(&[req_item]).unwrap();
        }
        exec_g1.commit(req, batch - 1).unwrap();
        let launches = mock::launches();
        // Both GPU-resident layer 0 and offloaded layer 1 must dispatch Marlin GEMMs.
        let marlin_gemm_launches = launches
            .iter()
            .filter(|l| l.name.contains("marlin_nvfp4_fast_"))
            .count();
        assert_eq!(
            marlin_gemm_launches, 4,
            "batch={batch}: expected 2 layers * 2 Marlin GEMMs (w13_swiglu + w2)"
        );
        let align_launches = launches
            .iter()
            .filter(|l| l.name == "marlin_moe_align8")
            .count();
        if batch <= moe_offload::SPARSE_BATCH_THRESHOLD as usize {
            // Layer 0 uses GPU align8; layer 1 uses CPU sparse alignment (no GPU align8).
            assert_eq!(
                align_launches, 1,
                "batch={batch}: sparse offloaded layer 1 should skip GPU align8"
            );
        } else {
            // Both layer 0 and full-stream layer 1 use GPU align8.
            assert_eq!(
                align_launches, 2,
                "batch={batch}: full-layer stream should run GPU align8 on both layers"
            );
        }
    }
    exec_g1.release(req).unwrap();

    // 2. `--moe-gpu-layers 0`: all layers offloaded, zero routed experts retained in GPU tensors.
    let opts_g0 = ExecutorOptions {
        pipeline_payload: true,
        moe_backend: MoeBackend::Marlin,
        moe_gpu_layers: Some(0),
        marlin_kernels: Some(marlin_dir.0.clone()),
        gdn_kernels: GdnKernels::ChunkPrefill,
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let (mut exec_g0, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&pkg).unwrap(),
        &kernels.0,
        false,
        &opts_g0,
    )
    .unwrap();
    assert_eq!(exec_g0.moe_offloaded_layers(), 2);
    for layer in 0..2u32 {
        for suffix in moe_offload::EXPERT_TENSOR_SUFFIXES {
            assert!(
                !exec_g0
                    .tensors
                    .contains_key(&format!("layers.{layer}.mlp.experts.{suffix}")),
                "layer {layer} offloaded tensor {suffix} must NOT be retained in GPU tensors"
            );
        }
    }
    let req0 = exec_g0.acquire().unwrap();
    for batch in [1usize, 64] {
        mock::clear_launches();
        let req_item = DecodeRequest {
            request: req0,
            tokens_bf16: vec![0u16; batch * hidden_dim],
            token_ids: (0..batch as i64).collect(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        if batch <= MAX_TOKENS {
            exec_g0.step(&[req_item]).unwrap();
        } else {
            exec_g0.step_generation_prefill_timed(&[req_item]).unwrap();
        }
        exec_g0.commit(req0, batch - 1).unwrap();
        let align_launches = mock::launches()
            .iter()
            .filter(|l| l.name == "marlin_moe_align8")
            .count();
        assert_eq!(
            align_launches,
            if batch <= moe_offload::SPARSE_BATCH_THRESHOLD as usize {
                0
            } else {
                2
            }
        );
    }
    exec_g0.release(req0).unwrap();

    // 3. SinglePass still detects SHA-256 corruption in a skipped offloaded inline expert tensor.
    let mut corrupt = pkg.clone();
    // Flip a byte inside the inline tensor payload near the end of the package (layer 1 experts).
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    let corrupt_err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&corrupt).unwrap(),
        &kernels.0,
        false,
        &opts_g1,
    )
    .err()
    .expect("SinglePass must reject corrupted offloaded inline expert tensor");
    assert!(
        matches!(corrupt_err, ExecutorError::Package(PackageError::HashMismatch(_))),
        "expected HashMismatch, got {corrupt_err:?}"
    );
}

#[test]
fn moe_expert_cache_hits_reduce_h2d_copies_and_rejects_invalid_slot_counts() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let marlin_dir = mock_marlin_pack_q4(true);
    let pkg = synthetic_qwen4_two_layer_marlin_package();

    // 1. Invalid `--moe-expert-cache-slots` configurations must be cleanly rejected.
    let invalid_cases: &[(Option<usize>, Option<usize>, &str)] = &[
        (None, Some(16), "--moe-expert-cache-slots requires --moe-gpu-layers"),
        (Some(0), Some(0), "model.top_k"),
        (Some(0), Some(7), "model.top_k"),
        (Some(0), Some(256), "model.experts"),
        (Some(0), Some(300), "model.experts"),
    ];
    for &(gpu_layers, cache_slots, expected_msg) in invalid_cases {
        let bad_opts = ExecutorOptions {
            pipeline_payload: true,
            moe_backend: MoeBackend::Marlin,
            moe_gpu_layers: gpu_layers,
            moe_expert_cache_slots: cache_slots,
            marlin_kernels: Some(marlin_dir.0.clone()),
            gdn_kernels: GdnKernels::ChunkPrefill,
            slots: Some(2),
            ..ExecutorOptions::default()
        };
        let err = Layer0Executor::load_timed_impl(
            &ctx,
            ExecutionPackage::parse(&pkg).unwrap(),
            &kernels.0,
            false,
            &bad_opts,
        )
        .err()
        .unwrap_or_else(|| {
            panic!("expected error for gpu_layers={gpu_layers:?}, cache_slots={cache_slots:?}")
        });
        assert!(
            err.to_string().contains(expected_msg),
            "unexpected error for ({gpu_layers:?}, {cache_slots:?}): {err}"
        );
    }

    // 2. Compare VRAM footprint between uncached (`None`) and cached (`Some(16)`).
    let opts_uncached = ExecutorOptions {
        pipeline_payload: true,
        moe_backend: MoeBackend::Marlin,
        moe_gpu_layers: Some(0),
        moe_expert_cache_slots: None,
        marlin_kernels: Some(marlin_dir.0.clone()),
        gdn_kernels: GdnKernels::ChunkPrefill,
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let (exec_uncached, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&pkg).unwrap(),
        &kernels.0,
        false,
        &opts_uncached,
    )
    .unwrap();
    assert_eq!(exec_uncached.moe_expert_cache_stats(), (0, 0));

    let opts_cached = ExecutorOptions {
        moe_expert_cache_slots: Some(16),
        ..opts_uncached
    };
    let (mut exec_cached, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&pkg).unwrap(),
        &kernels.0,
        false,
        &opts_cached,
    )
    .unwrap();
    assert_eq!(exec_cached.moe_offloaded_layers(), 2);
    let expected_cache_bytes = 2
        * moe_offload::MarlinOffloadStaging::bytes_for_slots(
            QwenModelSpec::QWEN4_35B_A3B,
            true,
            16,
        );
    assert_eq!(
        exec_cached.footprint().weights - exec_uncached.footprint().weights,
        expected_cache_bytes,
        "VRAM footprint must include exact offloaded_layers * per_layer_cache_bytes"
    );
    drop(exec_uncached);

    // 3. Repeat decode steps: step 1 incurs cold misses, step 2 hits cache and issues strictly
    //    fewer H2D weight copies (exact delta = 2 layers * 6 expert tensors = 12 fewer H2Ds).
    let req = exec_cached.acquire().unwrap();
    let hidden_dim = QwenModelSpec::QWEN4_35B_A3B.hc_width();
    let make_req = |batch: usize| DecodeRequest {
        request: req,
        tokens_bf16: vec![0u16; batch * hidden_dim],
        token_ids: (0..batch as i64).collect(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    mock::clear_uploads();
    exec_cached.step(&[make_req(1)]).unwrap();
    exec_cached.commit(req, 0).unwrap();
    let step1_uploads = mock::uploads().len();
    let (hits1, misses1) = exec_cached.moe_expert_cache_stats();
    assert_eq!(hits1, 0);
    assert_eq!(misses1, 2);

    mock::clear_uploads();
    exec_cached.step(&[make_req(1)]).unwrap();
    exec_cached.commit(req, 0).unwrap();
    let step2_uploads = mock::uploads().len();
    let (hits2, misses2) = exec_cached.moe_expert_cache_stats();
    assert!(hits2 > 0, "repeat decode step must record cache hits");
    assert_eq!(hits2, 2);
    assert_eq!(misses2, misses1);
    assert!(
        step2_uploads < step1_uploads,
        "repeat decode step must issue strictly fewer H2D copies: step2={step2_uploads} vs step1={step1_uploads}"
    );
    assert_eq!(
        step1_uploads - step2_uploads,
        2 * 6,
        "expected 2 cached layers * 6 expert tensors = 12 fewer H2D uploads on 100% hit step"
    );

    // 4. Prefill (`batch > SPARSE_BATCH_THRESHOLD`) must stream to staging without disturbing
    //    the LRU cache, so the subsequent decode step still hits 100%.
    exec_cached
        .step_generation_prefill_timed(&[make_req(64)])
        .unwrap();
    exec_cached.commit(req, 63).unwrap();
    assert_eq!(exec_cached.moe_expert_cache_stats(), (2, 2));

    mock::clear_uploads();
    exec_cached.step(&[make_req(1)]).unwrap();
    exec_cached.commit(req, 0).unwrap();
    assert_eq!(exec_cached.moe_expert_cache_stats(), (4, 2));
    assert_eq!(mock::uploads().len(), step2_uploads);

    exec_cached.release(req).unwrap();
}
