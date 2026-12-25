//! Unit & mock E2E tests for `QwenModelSpec::QWEN4_35B_A3B` and single-GPU
//! full-model serving (`SingleRankGenerator` and `SingleRankNativeEngine`).

use serde_json::{Value, json};

use super::cuda_pack_test::{TempDir, edit_manifest, kernel};
use super::generate::SingleRankGenerator;
use super::tests::{
    EMBEDDING_FILE, PLE_TABLE_FILE, QSA_MANIFEST, REAL_MANIFEST, add_ple, all_states,
    build_model_package, dims, dtype, head_tensors, host_tensor, layer_specs, layer_tensors,
    layout, load_with, marlin_kernels, mock_kernel_pack, open_host_tensors, ple_table,
};
use super::*;
use crate::cuda::ffi::mock;
use crate::execution_package::{DType, ExecutionPackage, Layout, sha256};
use crate::serve::engine::{Engine, EngineConfig, SingleRankNativeEngine};

/// Replaces every numeric constexpr of `entry` by `patch(name, value)`.
fn patch_constexprs(entry: &mut Value, patch: impl Fn(&str, u64) -> u64) {
    for (name, value) in entry["constexprs"].as_object_mut().into_iter().flatten() {
        if let Some(number) = value.as_u64() {
            *value = json!(patch(name, number));
        }
    }
}

/// Replaces the grid of `entry`, when it has one, by `patch(grid)`.
fn patch_grid(entry: &mut Value, patch: impl Fn(&str) -> String) {
    if let Some(grid) = entry["grid"].as_str() {
        entry["grid"] = json!(patch(grid));
    }
}

fn mock_qsa_kernel_pack_q4() -> TempDir {
    mock_kernel_pack(QSA_MANIFEST, "mock q4 qsa cubin", |entry| {
        patch_constexprs(entry, |name, value| match (name, value) {
            ("QKV_STRIDE", 13952) => 9856,
            ("NUM_HEADS" | "HEADS" | "H_Q", 24) => 16,
            ("ATTN_WIDTH" | "OUT_WIDTH", 6144) => 4096,
            _ => value,
        });
        patch_grid(entry, |grid| grid.replace("24", "16"));
    })
}

fn mock_layer_kernel_pack_q4() -> TempDir {
    mock_kernel_pack(REAL_MANIFEST, "mock q4 cubin", |entry| {
        patch_constexprs(entry, |name, value| match (name, value) {
            ("H" | "HIDDEN" | "HIDDEN_SIZE" | "PLE_EMBED" | "K", 2560) => 2048,
            ("HC_WIDTH" | "C" | "CONV_DIM" | "dim", 10240) => 8192,
            ("R" | "HC_R", 320) => 256,
            ("DOWN_N" | "HC_DOWN_N", 336) => 272,
            ("EXPERTS" | "E" | "NUM_EXPERTS", 512) => 256,
            ("TOPK" | "TOP_K", 10) => 8,
            ("INTER" | "N" | "MOE_INTER", 640) => 512,
            ("HV" | "NUM_V_HEADS" | "NUM_VALUE_HEADS", 48) => 32,
            ("VALUE_DIM", 6144) => 4096,
            ("QKVZ_WIDTH" | "QKVZ_STRIDE", 16384) => 12288,
            ("BA_STRIDE", 96) => 64,
            ("PLE_KV_WIDTH", 12800) => 10240,
            ("NSPLIT_H", 16) => 8,
            ("MOE_SPLITS", 5) => 4,
            ("stride_conv_state_seq", 71680) => 57344,
            ("stride_init_state_token" | "stride_final_state_token", 786432) => 524288,
            _ => value,
        });
    })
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
    let host_dir = TempDir::new("strict_q4_host");
    let eight_bytes = [0u8; 8];
    std::fs::write(host_dir.0.join("mock.safetensors"), &eight_bytes).unwrap();

    let mut device_lines = Vec::new();
    let mut push_dev = |name: String, mut dt: DType, mut shape: Vec<u64>, mut lay: Layout| {
        mutate_tensor(&name, &mut dt, &mut shape, &mut lay);
        let unit = dt.byte_width() as u64;
        let bytes = shape.iter().product::<u64>() * unit;
        device_lines.push(format!(
            "device_tensor {name} {} {} {} 1 {}",
            dtype(dt),
            dims(&shape),
            layout(lay),
            bytes.saturating_sub(unit),
        ));
        device_lines.push(format!(
            "device_range {name} mock.safetensors 0 {unit} {}",
            sha256(&eight_bytes[..unit as usize]).hex(),
        ));
        device_lines.push(format!("provenance {name} copy synthetic"));
    };

    for &layer in layers {
        for ts in layer_specs(spec, is_qsa_layer(layer)) {
            push_dev(
                format!("layers.{layer}.{}", ts.name),
                ts.dtype,
                ts.shape,
                ts.layout,
            );
        }
        if ple_layer == Some(layer) {
            for ts in ple_tensor_specs_for(spec) {
                let dt = if ts.name == "ple_embedding.ngram_embedding.weight_scale" && f32_ple_scale
                {
                    DType::F32
                } else {
                    ts.dtype
                };
                push_dev(
                    format!("layers.{layer}.ple.{}", ts.name),
                    dt,
                    ts.shape,
                    ts.layout,
                );
            }
        }
    }
    if with_head {
        for ts in head_tensor_specs_for(spec) {
            push_dev(ts.name.to_owned(), ts.dtype, ts.shape, ts.layout);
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
    let mut states = state_specs_for(spec);
    if ple_layer.is_some() {
        states.extend(ple_state_specs_for(spec));
    }
    if has_qsa {
        states.extend(qsa_state_specs_for(spec));
    }
    let bytes = build_model_package(model_name, &states, &[], &extra);
    (bytes, host_dir)
}

/// A lightweight `Qwen4-35B-A3B` full-model package (40 layers 0..=39) that loads on the mock
/// SM80 driver, and its host directory: tiny inline payloads, real PLE hash metadata with an
/// `F32` or `BF16` `[1]` table scale, `embed_tokens.weight [16, 2048]`, and final `lm_head`.
fn synthetic_qwen4_full_model_package(model_name: &str, f32_ple_scale: bool) -> (Vec<u8>, TempDir) {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let embedding = vec![0; 16 * spec.hidden_size * 2];
    let host_dir = TempDir::new("host");
    std::fs::write(host_dir.0.join(EMBEDDING_FILE), &embedding).unwrap();
    std::fs::write(host_dir.0.join(PLE_TABLE_FILE), ple_table(spec)).unwrap();

    let mut tensors = layer_tensors(spec, 0..spec.num_layers, true);
    tensors.extend(head_tensors(spec));
    let mut extra = vec![format!("shape hybrid_decode 0-{} 1 16 4", spec.last_layer)];
    extra.extend(host_tensor(
        EMBEDDING,
        DType::Bf16,
        &[16, spec.hidden_size as u64],
        EMBEDDING_FILE,
        &embedding,
    ));
    // 0.375 in both types.
    let scale: (DType, &[u8]) = if f32_ple_scale {
        (DType::F32, &0.375_f32.to_le_bytes())
    } else {
        (DType::Bf16, &0x3ec0_u16.to_le_bytes())
    };
    add_ple(spec, scale, &mut tensors, &mut extra);
    let bytes = build_model_package(model_name, &all_states(spec), &tensors, &extra);
    (bytes, host_dir)
}

/// The full synthetic model loaded on the mock driver, with the directories it came from.
pub(crate) fn synthetic_qwen4_executor<'ctx>(
    ctx: &'ctx Context,
    model_name: &str,
    slots: usize,
    cuda_graph: bool,
) -> (Layer0Executor<'ctx>, [TempDir; 3]) {
    let kernels = mock_layer_kernel_pack_q4();
    let qsa = mock_qsa_kernel_pack_q4();
    let (package, host_dir) = synthetic_qwen4_full_model_package(model_name, true);
    let options = ExecutorOptions {
        final_head: true,
        layers: Some((0, 39)),
        slots: Some(slots),
        cuda_graph,
        host_dir: Some(host_dir.0.clone()),
        qsa_kernels: Some(qsa.0.clone()),
        ..ExecutorOptions::default()
    };
    let (options, _) = open_host_tensors(&package, &options).unwrap();
    let executor = load_with(ctx, &package, &kernels, &options).unwrap();
    (executor, [kernels, qsa, host_dir])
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
        &state_specs_for(QwenModelSpec::QWEN38_FLASH_NEXT),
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
    for (f32_scale, expected) in [(true, 0.375f32), (false, 0.375f32)] {
        let (pkg_bytes, host_dir) = synthetic_qwen4_full_model_package("synthetic", f32_scale);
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
        let ple = crate::ple::PleHost::from_tensor_lookup(
            |name, host| Ok(validated.tensor_with_host(name, Some(host))),
            host,
            1,
        )
        .unwrap()
        .expect("layer 1 PLE host");
        // FP8 0x38 is 1.0, so its table entry is the scale itself.
        assert_eq!(
            crate::reference::decode_bf16(ple.bf16_lut()[0x38]),
            expected,
            "f32_scale={f32_scale}"
        );
    }
}

#[test]
fn qwen4_35b_cuda_backend_abi_validation_accepts_q4_and_rejects_q38() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let q4 = QwenModelSpec::QWEN4_35B_A3B;
    let q38 = QwenModelSpec::QWEN38_FLASH_NEXT;

    // 1. gdn_cuda (HV=32, CONV_DIM=8192, VALUE_DIM=4096, BA_STRIDE=64, STRIDE_CONV_STATE_SEQ=57344)
    let gdn_dir = TempDir::new("gdn_cuda_q4");
    gdn_cuda::write_mock_pack_with_delta_replay(&gdn_dir.0);
    edit_manifest(&gdn_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            patch_constexprs(k, |name, value| match name {
                "HV" => 32,
                "CONV_DIM" => 8192,
                "VALUE_DIM" => 4096,
                "BA_STRIDE" | "CONV_CHUNKS" => 64,
                "STRIDE_CONV_STATE_SEQ" => 57344,
                _ => value,
            });
            patch_grid(k, |grid| {
                grid.replace("48", "32")
                    .replace("80", "64")
                    .replace(", 12,", ", 8,")
                    .replace("(20, 1, 1)", "(16, 1, 1)")
            });
        }
    });
    gdn_cuda::GdnCudaBackend::load_with_spec(&ctx, &gdn_dir.0, true, true, true, q4).unwrap();
    assert!(gdn_cuda::GdnCudaBackend::load_with_spec(&ctx, &gdn_dir.0, true, true, true, q38).is_err());

    // 2. gdn_chunk_cuda (HV=32, CONV_DIM=8192, BA_STRIDE=64, STRIDE_CONV_STATE_SEQ=57344)
    let gdn_chunk_dir = TempDir::new("gdn_chunk_cuda_q4");
    gdn_chunk_cuda::write_mock_pack_v2(&gdn_chunk_dir.0);
    edit_manifest(&gdn_chunk_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            patch_constexprs(k, |name, value| match name {
                "HV" => 32,
                "CONV_DIM" => 8192,
                "BA_STRIDE" => 64,
                "STRIDE_CONV_STATE_SEQ" => 57344,
                _ => value,
            });
            patch_grid(k, |grid| grid.replace("48", "32").replace("80", "64"));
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
            patch_constexprs(k, |name, value| match name {
                "HC_H" => 2048,
                "HC_R" => 256,
                "HC_DOWN_MAX_N" => 272,
                "SPLIT_K" | "CHUNKS" => 4,
                _ => value,
            });
            if name == "hc_combine_norm_160_cuda" {
                k["num_warps"] = json!(4);
            }
            patch_grid(k, |grid| {
                grid.replace("2560", "2048")
                    .replace("40", "32")
                    .replace("10", "8")
                    .replace("70", "48")
                    .replace(", 5,", ", 4,")
                    .replace(", 5)", ", 4)")
            });
        }
    });
    let load_hc = |spec| {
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
            spec,
        )
    };
    load_hc(q4).unwrap();
    assert!(load_hc(q38).is_err());

    // 4. router_cuda (EXPERTS=256, TOPK=8, H=2048, N=512, C=8192, grids "(M, 8, 1)" / "(M, 4, 1)" / "16")
    let router_dir = TempDir::new("router_cuda_q4");
    router_cuda::write_mock_pack_v18(&router_dir.0);
    edit_manifest(&router_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            let name = k["name"].as_str().unwrap().to_owned();
            patch_constexprs(k, |name, value| match (name, value) {
                ("EXPERTS" | "E", 512) => 256,
                ("TOPK", 10) => 8,
                ("H" | "HIDDEN" | "EMBED_DIM" | "PLE_DIM", 2560) => 2048,
                ("N", 640) => 512,
                ("C" | "CONV_DIM" | "HC_WIDTH", 10240) => 8192,
                ("BA_WIDTH" | "BA_STRIDE", 96) => 64,
                ("HALF_WIDTH" | "HV", 48) => 32,
                ("QKVZ_WIDTH", 16384) => 12288,
                ("DOWN_WIDTH", 336) => 272,
                ("LOWRANK_WIDTH", 320) => 256,
                ("VALUE_DIM", 6144) => 4096,
                _ => value,
            });
            if matches!(
                name.as_str(),
                "silu_and_mul_strided_bf16_v2"
                    | "moe_reduce_shared_gate_strided_bf16_v4"
                    | "ple_decode_gate_bf16_cuda"
            ) {
                k["num_warps"] = json!(4);
            }
            patch_grid(k, |grid| {
                if name.contains("ple_short_conv_prefill") {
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
                }
            });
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
            patch_constexprs(k, |name, value| match name {
                "HEADS" => 16,
                "QKV_STRIDE" => 9856,
                _ => value,
            });
            patch_grid(k, |grid| {
                grid.replace("(M, 6, 1)", "(M, 4, 1)")
                    .replace("(M, 24, 1)", "(M, 16, 1)")
            });
        }
    });
    qsa_prefill_cuda::QsaPrefillCudaBackend::load_with_spec(&ctx, &qsa_pf_dir.0, q4).unwrap();
    assert!(
        qsa_prefill_cuda::QsaPrefillCudaBackend::load_with_spec(&ctx, &qsa_pf_dir.0, q38).is_err()
    );

    // 6. qsa_cuda (prep_fused grid "(M, 25, 1)", HEADS=16, QKV_STRIDE=9856)
    let qsa_dir = TempDir::new("qsa_cuda_q4");
    qsa_cuda::write_mock_pack(&qsa_dir.0);
    edit_manifest(&qsa_dir.0, |m| {
        for k in m["kernels"].as_array_mut().unwrap() {
            patch_constexprs(k, |name, value| match name {
                "HEADS" => 16,
                "QKV_STRIDE" => 9856,
                _ => value,
            });
            patch_grid(k, |grid| grid.replace("(M, 33, 1)", "(M, 25, 1)"));
        }
    });
    qsa_cuda::QsaCudaBackend::load_for_with_spec(&ctx, &qsa_dir.0, true, true, q4).unwrap();
    assert!(qsa_cuda::QsaCudaBackend::load_for_with_spec(&ctx, &qsa_dir.0, true, true, q38).is_err());
}

#[test]
fn single_rank_native_engine_qwen4_35b_serial_prefill_decode_and_eos() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let (target_exec, _dirs) = synthetic_qwen4_executor(&ctx, "synthetic", 4, false);
    let generator = SingleRankGenerator::new(target_exec).unwrap();
    let mut config = EngineConfig::default();
    config.prefill_chunk = 4;
    let mut engine = SingleRankNativeEngine::new(generator, &config);
    let mut emitted = Vec::new();
    let outcome = engine
        .generate(
            &[1, 2, 3, 4, 5],
            4,
            &[15],
            &mut |tokens| {
                emitted.extend_from_slice(tokens);
                true
            },
            &mut || false,
        )
        .unwrap();
    assert_eq!(
        outcome,
        crate::serve::engine::GenerateOutcome::Finished { stop: false }
    );
    assert_eq!(emitted.len(), 4);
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
dump("qsa_cuda", qsa_cuda.manifest_for_digest(sha, prep_sha256_hex=sha, arch="qwen4_35b"))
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
    topk_cuda::TopkCudaBackend::load(&ctx, &dir.0.join("topk_cuda"))
        .expect("topk_cuda Python manifest must pass Rust Q4 ABI");
}

fn mock_marlin_pack_q4() -> TempDir {
    let dir = marlin_kernels();
    edit_manifest(&dir.0, |manifest| {
        kernel(manifest, "marlin_moe_align8")["constexprs"] = json!({"EXPERTS": 256, "TOPK": 8});
    });
    dir
}

fn synthetic_qwen4_two_layer_marlin_package() -> Vec<u8> {
    let spec = QwenModelSpec::QWEN4_35B_A3B;
    let layer_specs = tensor_specs_for(spec);
    let mut tensors = Vec::new();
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
    build_model_package("qwen4_moe", &state_specs_for(spec), &tensors, &extra)
}

#[test]
fn moe_offload_rejects_triton_and_marlin_hybrid_backends() {
    for bad_backend in [MoeBackend::Triton, MoeBackend::MarlinHybrid] {
        let mut config = EngineConfig::default();
        config.options.moe_backend = bad_backend;
        config.options.moe_gpu_layers = Some(1);
        let err = config
            .finish()
            .expect_err("non-Marlin backend with moe_gpu_layers must be rejected");
        assert!(
            err.contains("--moe-gpu-layers requires --moe-backend marlin"),
            "unexpected error for {bad_backend:?}: {err}"
        );
    }
}

#[test]
fn moe_offload_gpu_layers_0_and_1_skip_bulk_upload_and_run_sparse_and_full_stream() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let marlin_dir = mock_marlin_pack_q4();
    let marlin_fast_dir = TempDir::new("marlin_fast_q4");
    marlin_fast::write_mock_qwen_swiglu_pack(&marlin_fast_dir.0);
    let pkg = synthetic_qwen4_two_layer_marlin_package();

    // 1. `--moe-gpu-layers 1` with MarlinFast + FusedSwiGLU + SinglePass + requested CudaGraph:
    //    layer 0 stays GPU-resident, layer 1 is offloaded, and whole-step CUDA graph auto-disables.
    let opts_g1 = ExecutorOptions {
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
    let mut exec_g1 = load_with(&ctx, &pkg, &kernels, &opts_g1).unwrap();
    let offloaded =
        |exec: &Layer0Executor<'_>| exec.moe_offload.as_ref().unwrap().offloaded_layer_count();
    assert_eq!(offloaded(&exec_g1), 1);
    assert!(
        !exec_g1.cuda_graph,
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
        };
        exec_g1.step_generation_timed(&[req_item]).unwrap();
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
        moe_backend: MoeBackend::Marlin,
        moe_gpu_layers: Some(0),
        marlin_kernels: Some(marlin_dir.0.clone()),
        gdn_kernels: GdnKernels::ChunkPrefill,
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let mut exec_g0 = load_with(&ctx, &pkg, &kernels, &opts_g0).unwrap();
    assert_eq!(offloaded(&exec_g0), 2);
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
        };
        exec_g0.step_generation_timed(&[req_item]).unwrap();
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
    let corrupt_err = load_with(&ctx, &corrupt, &kernels, &opts_g1)
        .err()
        .expect("SinglePass must reject corrupted offloaded inline expert tensor");
    assert!(
        matches!(
            corrupt_err,
            ExecutorError::Package(PackageError::HashMismatch(_))
        ),
        "expected HashMismatch, got {corrupt_err:?}"
    );
}

#[test]
fn moe_expert_cache_hits_reduce_h2d_copies_and_rejects_invalid_slot_counts() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let kernels = mock_layer_kernel_pack_q4();
    let marlin_dir = mock_marlin_pack_q4();
    let pkg = synthetic_qwen4_two_layer_marlin_package();

    // 1. Invalid `--moe-expert-cache-slots` configurations must be cleanly rejected.
    let mut config = EngineConfig::default();
    config.options.moe_backend = MoeBackend::Marlin;
    config.options.moe_expert_cache_slots = Some(16);
    let err = config.finish().unwrap_err();
    assert!(
        err.contains("--moe-expert-cache-slots requires --moe-gpu-layers"),
        "unexpected error: {err}"
    );
    for (cache_slots, expected_msg) in [
        (0, "model.top_k"),
        (7, "model.top_k"),
        (256, "model.experts"),
        (300, "model.experts"),
    ] {
        let bad_opts = ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            moe_gpu_layers: Some(0),
            moe_expert_cache_slots: Some(cache_slots),
            marlin_kernels: Some(marlin_dir.0.clone()),
            gdn_kernels: GdnKernels::ChunkPrefill,
            slots: Some(2),
            ..ExecutorOptions::default()
        };
        let err = load_with(&ctx, &pkg, &kernels, &bad_opts)
            .err()
            .unwrap_or_else(|| panic!("expected error for cache_slots={cache_slots}"));
        assert!(
            err.to_string().contains(expected_msg),
            "unexpected error for {cache_slots}: {err}"
        );
    }

    // 2. Compare VRAM footprint between uncached (`None`) and cached (`Some(16)`).
    let opts_uncached = ExecutorOptions {
        moe_backend: MoeBackend::Marlin,
        moe_gpu_layers: Some(0),
        moe_expert_cache_slots: None,
        marlin_kernels: Some(marlin_dir.0.clone()),
        gdn_kernels: GdnKernels::ChunkPrefill,
        slots: Some(2),
        ..ExecutorOptions::default()
    };
    let exec_uncached = load_with(&ctx, &pkg, &kernels, &opts_uncached).unwrap();
    assert_eq!(exec_uncached.moe_expert_cache_stats(), (0, 0));

    let opts_cached = ExecutorOptions {
        moe_expert_cache_slots: Some(16),
        ..opts_uncached
    };
    let mut exec_cached = load_with(&ctx, &pkg, &kernels, &opts_cached).unwrap();
    assert_eq!(
        exec_cached
            .moe_offload
            .as_ref()
            .unwrap()
            .offloaded_layer_count(),
        2
    );
    let expected_cache_bytes = 2
        * moe_offload::MarlinOffloadStaging::bytes_for_slots(
            QwenModelSpec::QWEN4_35B_A3B,
            true,
            16,
        );
    assert_eq!(
        exec_cached.footprint.weights - exec_uncached.footprint.weights,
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
    };

    mock::clear_uploads();
    exec_cached.step_generation_timed(&[make_req(1)]).unwrap();
    exec_cached.commit(req, 0).unwrap();
    let step1_uploads = mock::uploads().len();
    let (hits1, misses1) = exec_cached.moe_expert_cache_stats();
    assert_eq!(hits1, 0);
    assert_eq!(misses1, 2);

    mock::clear_uploads();
    exec_cached.step_generation_timed(&[make_req(1)]).unwrap();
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
    exec_cached.step_generation_timed(&[make_req(1)]).unwrap();
    exec_cached.commit(req, 0).unwrap();
    assert_eq!(exec_cached.moe_expert_cache_stats(), (4, 2));
    assert_eq!(mock::uploads().len(), step2_uploads);

    exec_cached.release(req).unwrap();
}

