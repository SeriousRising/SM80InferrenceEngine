use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::cuda::ffi::mock::{self, Operation};
use crate::execution_package::sha256;

static NEXT_DIRECTORY: AtomicUsize = AtomicUsize::new(0);

const REAL_MANIFEST: &str = include_str!("../../../docs/kernels-layer0.manifest.json");

pub(super) struct Directory(pub(super) PathBuf);

impl Directory {
    fn new() -> Self {
        let sequence = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sm80-layer0-executor-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn context() -> Context {
    mock::reset();
    Context::with_driver(mock::driver(), 0).unwrap()
}

fn decode_ids(request: Request, ids: &[i64]) -> DecodeRequest {
    DecodeRequest {
        token_ids: ids.to_vec(),
        ..decode(request, 0)
    }
}

fn dtype(dtype: DType) -> &'static str {
    match dtype {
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

fn layout(layout: Layout) -> &'static str {
    match layout {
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

fn tiny_package() -> Vec<u8> {
    package_with(|_| false)
}

const PLE_TABLE_FILE: &str = "ple-table.bin";

/// 16 rows of 160 FP8 bytes: one row per n-gram head when every head size is 1.
fn ple_table() -> Vec<u8> {
    (0..16 * 160).map(|index| (index % 0x7e) as u8).collect()
}

/// PLE tensors for layer 1 with real hash metadata (every head maps to its own row).
fn ple_tensors() -> Vec<(String, DType, Vec<u64>, Vec<u8>)> {
    let i64s = |values: &[i64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    let mut tensors: Vec<_> = PLE_TENSOR_SPECS
        .iter()
        .filter(|spec| spec.dtype != DType::I64)
        .map(|spec| {
            // The table scale is 1.0 so staged embeddings equal the FP8 table values.
            let payload = if spec.name.ends_with("weight_scale") {
                0x3f80_u16.to_le_bytes().to_vec()
            } else {
                vec![0; spec.dtype.byte_width() as usize]
            };
            (
                format!("layers.1.ple.{}", spec.name),
                spec.dtype,
                vec![1],
                payload,
            )
        })
        .collect();
    for (name, values) in [
        ("layer_multipliers", vec![3, 5, 7]),
        ("ngram_heads_vocab_sizes", vec![1; 16]),
        ("ngram_heads_offsets", (0..16).collect()),
        ("eos_token_id", vec![248044]),
    ] {
        tensors.push((
            format!("layers.1.ple.ple_embedding.{name}"),
            DType::I64,
            vec![values.len() as u64],
            i64s(&values),
        ));
    }
    tensors
}

type TestTensor = (String, DType, Vec<u64>, Vec<u8>);

fn stub_tensor(name: String, spec: &TensorSpec) -> TestTensor {
    (
        name,
        spec.dtype,
        vec![1],
        vec![0; spec.dtype.byte_width() as usize],
    )
}

fn layer_tensors(layers: impl Iterator<Item = u32>, hybrid: bool) -> Vec<TestTensor> {
    layers
        .flat_map(|layer| {
            let qsa = hybrid && layer % 4 == 3;
            let mixer = if qsa { QSA_TENSOR_SPECS } else { &[] };
            TENSOR_SPECS
                .iter()
                .filter(move |spec| !(qsa && spec.name.starts_with("linear_attn.")))
                .chain(mixer)
                .map(move |spec| stub_tensor(format!("layers.{layer}.{}", spec.name), spec))
        })
        .collect()
}

fn head_tensors() -> impl Iterator<Item = TestTensor> {
    HEAD_TENSOR_SPECS
        .iter()
        .map(|spec| stub_tensor(spec.name.to_owned(), spec))
}

/// Layers 0..=last with `[1]` shapes (plus PLE on layer 1 when asked); the table lives in
/// PLE_TABLE_FILE, which `ple_directory` writes.
fn range_package(last: u32, ple: bool) -> Vec<u8> {
    let mut tensors = layer_tensors(0..=last, false);
    let mut extra = vec![format!("shape gdn_decode 0-{last} 1 16 4")];
    if ple {
        tensors.extend(ple_tensors());
        extra.push(format!(
            "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight fp8e4m3 16,160 row-major {PLE_TABLE_FILE} 0 2560 {}",
            digest_hex(sha256(&ple_table()).as_bytes())
        ));
        extra.push(
            "provenance layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight host-copy synthetic"
                .to_owned(),
        );
    }
    build_package(&tensors, &extra)
}

fn ple_directory() -> Directory {
    let directory = Directory::new();
    std::fs::write(directory.0.join(PLE_TABLE_FILE), ple_table()).unwrap();
    directory
}

fn ple_options(package: &[u8], directory: &Directory) -> ExecutorOptions {
    let options = ExecutorOptions {
        host_dir: Some(directory.0.clone()),
        ..ExecutorOptions::default()
    };
    open_host_tensors(package, &options).unwrap().0
}

/// Real shapes for the BF16 weights cuBLAS reads (it checks buffer lengths); others stay [1].
fn package_with_gemm_weights() -> Vec<u8> {
    package_with(|spec| {
        spec.dtype == DType::Bf16
            && spec.shape.len() == 2
            && spec.name != "linear_attn.in_proj_qkvz.weight"
    })
}

fn package_with(real_shape: impl Fn(&TensorSpec) -> bool) -> Vec<u8> {
    let tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .map(|spec| {
            let shape = if real_shape(spec) {
                spec.shape.to_vec()
            } else {
                vec![1]
            };
            let width = spec.dtype.byte_width() as usize * shape.iter().product::<u64>() as usize;
            (
                format!("layers.0.{}", spec.name),
                spec.dtype,
                shape,
                vec![0; width],
            )
        })
        .collect();
    build_package(&tensors, &["shape gdn_decode 0 1 16 4".to_owned()])
}

/// A package of `(name, dtype, shape, payload)` tensors with every layer-0 state and tolerance;
/// `extra` holds the shape record plus any host-tensor/provenance records.
fn build_package(tensors: &[(String, DType, Vec<u64>, Vec<u8>)], extra: &[String]) -> Vec<u8> {
    let shapes: Vec<_> = tensors.iter().map(|tensor| tensor.2.clone()).collect();
    let widths: Vec<_> = tensors.iter().map(|tensor| tensor.3.len()).collect();
    let payloads: Vec<_> = tensors.iter().map(|tensor| tensor.3.clone()).collect();
    let digests: Vec<_> = payloads
        .iter()
        .map(|payload| digest_hex(sha256(payload).as_bytes()))
        .collect();
    let mut offsets = vec![0_usize; tensors.len()];
    let mut file_bytes = 0_usize;
    for _ in 0..8 {
        let mut lines = vec![
            "sm80-exec/v2".to_owned(),
            "model synthetic".to_owned(),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint synthetic-shard {}", "00".repeat(32)),
            format!("kernel synthetic revision {}", "00".repeat(32)),
            "exporter synthetic revision".to_owned(),
            extra[0].clone(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for spec in STATE_SPECS
            .iter()
            .chain(PLE_STATE_SPECS)
            .chain(QSA_STATE_SPECS)
        {
            lines.push(format!(
                "state {} {} 1 {}",
                spec.name,
                dtype(spec.dtype),
                layout(spec.layout)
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
        for (index, (name, dtype_value, _, _)) in tensors.iter().enumerate() {
            let shape = shapes[index]
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "tensor {} {} {shape} {} {} {} {}",
                name,
                dtype(*dtype_value),
                layout(Layout::RowMajor),
                offsets[index],
                widths[index],
                digests[index]
            ));
            lines.push(format!("provenance {} copy synthetic.source.{index}", name));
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
        bytes.resize(offsets[0], 0);
        for (index, payload) in payloads.iter().enumerate() {
            bytes.resize(offsets[index], 0);
            bytes.extend_from_slice(payload);
        }
        if file_bytes == bytes.len() {
            return bytes;
        }
        file_bytes = bytes.len();
    }
    panic!("package layout did not converge")
}

fn digest_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn kernels() -> Directory {
    mock_kernel_pack(REAL_MANIFEST, "mock cubin")
}

fn mock_kernel_pack(template: &str, image_label: &str) -> Directory {
    let directory = Directory::new();
    let mut manifest: Value = serde_json::from_str(template).unwrap();
    for entry in manifest["kernels"].as_array_mut().unwrap() {
        let build = |entry: &mut Value| {
            let cubin = entry["cubin"].as_str().unwrap();
            let image = format!("{image_label} for {cubin}");
            std::fs::write(directory.0.join(cubin), &image).unwrap();
            entry["sha256"] = json!(sha256(image.as_bytes()).hex());
        };
        build(entry);
        if let Some(variants) = entry.get_mut("variants").and_then(Value::as_array_mut) {
            variants.iter_mut().for_each(build);
        }
    }
    write_manifest(&directory, &manifest);
    directory
}

fn read_manifest(directory: &Directory) -> Value {
    serde_json::from_slice(&std::fs::read(directory.0.join("manifest.json")).unwrap()).unwrap()
}

fn write_manifest(directory: &Directory, manifest: &Value) {
    std::fs::write(
        directory.0.join("manifest.json"),
        serde_json::to_string_pretty(manifest).unwrap(),
    )
    .unwrap();
}

fn cuda_manifest(entries: Vec<Value>) -> Value {
    json!({
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": entries
    })
}

fn mock_pack(write: impl FnOnce(&Path)) -> Directory {
    let directory = Directory::new();
    write(&directory.0);
    directory
}

fn marlin_kernels() -> Directory {
    marlin_kernels_with_dual_scale(true)
}

fn marlin_kernels_with_dual_scale(dual_w13_global_scale: bool) -> Directory {
    let directory = Directory::new();
    let gemm_arguments = serde_json::json!([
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
    let marlin_digest = digest_hex(sha256(b"marlin mock cubin").as_bytes());
    for (name, k, n, threads, shared) in [
        ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57_600),
        ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28_928),
        ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37_120),
    ] {
        let mut constexprs = serde_json::json!({
            "MOE_BLOCK_SIZE": 8, "THREAD_K": k, "THREAD_N": n,
            "THREADS": threads, "STAGES": 4, "GROUP_BLOCKS": 1
        });
        if dual_w13_global_scale {
            constexprs["dual_w13_global_scale"] = serde_json::json!(1);
        }
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": gemm_arguments.clone(),
            "hidden_arguments": [], "constexprs": constexprs,
            "num_warps": threads / 32, "num_stages": 4,
            "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "marlin_moe.cubin", "sha256": marlin_digest.clone()
        }));
    }
    let repack_digest = digest_hex(sha256(b"repack mock cubin").as_bytes());
    for (name, arguments, warps, shared) in [
        (
            "marlin_repack_nvfp4",
            serde_json::json!([
                {"name":"input","type":"*u8"}, {"name":"output","type":"*u8"},
                {"name":"size_k","type":"i32"}, {"name":"size_n","type":"i32"},
                {"name":"input_expert_stride","type":"i32"},
                {"name":"output_expert_stride","type":"i32"}
            ]),
            8,
            4096,
        ),
        (
            "marlin_zero_i32",
            serde_json::json!([
                {"name":"values","type":"*i32"}, {"name":"count","type":"i32"}
            ]),
            4,
            0,
        ),
        (
            "marlin_nvfp4_scale_reduce",
            serde_json::json!([
                {"name":"scales","type":"*u8"}, {"name":"max_scaled","type":"*u32"},
                {"name":"count","type":"i32"}
            ]),
            4,
            0,
        ),
        (
            "marlin_nvfp4_process_scales",
            serde_json::json!([
                {"name":"input","type":"*u8"}, {"name":"output","type":"*u8"},
                {"name":"max_scaled","type":"*u32"}, {"name":"groups","type":"i32"},
                {"name":"size_n","type":"i32"}
            ]),
            4,
            0,
        ),
        (
            "marlin_nvfp4_process_global_scales",
            serde_json::json!([
                {"name":"input","type":"*fp32"}, {"name":"output","type":"*fp32"},
                {"name":"max_scaled","type":"*u32"}, {"name":"experts","type":"i32"},
                {"name":"input_stride","type":"i32"}
            ]),
            4,
            0,
        ),
        (
            "marlin_moe_align8",
            serde_json::json!([
                {"name":"topk_ids","type":"*i32"}, {"name":"sorted_token_ids","type":"*i32"},
                {"name":"expert_ids","type":"*i32"}, {"name":"total_tokens_post_pad","type":"*i32"},
                {"name":"tokens","type":"i32"}, {"name":"max_num_tokens_padded","type":"i32"},
                {"name":"max_num_m_blocks","type":"i32"}
            ]),
            8,
            0,
        ),
    ] {
        let constexprs = if dual_w13_global_scale && name == "marlin_nvfp4_process_global_scales" {
            serde_json::json!({"dual_w13_global_scale": 1})
        } else {
            serde_json::json!({})
        };
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": arguments,
            "hidden_arguments": [], "constexprs": constexprs, "num_warps": warps,
            "num_stages": 4, "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "repack.cubin", "sha256": repack_digest.clone()
        }));
    }
    std::fs::write(directory.0.join("marlin_moe.cubin"), b"marlin mock cubin").unwrap();
    std::fs::write(directory.0.join("repack.cubin"), b"repack mock cubin").unwrap();
    write_manifest(&directory, &cuda_manifest(entries));
    directory
}

fn load<'ctx>(ctx: &'ctx Context, package: &[u8], directory: &Directory) -> Layer0Executor<'ctx> {
    Layer0Executor::load_impl(
        ctx,
        ExecutionPackage::parse(package).unwrap(),
        &directory.0,
        false,
    )
    .unwrap()
}

fn decode(request: Request, tokens: usize) -> DecodeRequest {
    DecodeRequest {
        request,
        tokens_bf16: vec![0; tokens * HC_WIDTH],
        token_ids: (0..tokens as i64).map(|token| 100 + token).collect(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    }
}

/// One commit restore launch: its snapshot pool, its conv pool and the (slot, accepted) pairs
/// its two packed scalars carry.
type Restore = (u64, u64, Vec<(usize, usize)>);

/// Commit restore launches since the last `mock::clear_launches()`.
fn restore_launches() -> Vec<Restore> {
    mock::launches()
        .into_iter()
        .filter(|launch| launch.name == "gdn_restore_conv_kernel")
        .map(|launch| {
            assert_eq!(launch.grid[1..], [80, 1]);
            let entries = launch.grid[0];
            let pairs = (0..entries)
                .map(|entry| {
                    let nibble = |packed: u64| (packed >> (4 * entry) & 15) as usize;
                    (nibble(launch.arguments[2]), nibble(launch.arguments[3]))
                })
                .collect();
            for packed in &launch.arguments[2..] {
                assert_eq!(
                    packed.checked_shr(4 * entries).unwrap_or(0),
                    0,
                    "nibbles past the launched entries stay zero"
                );
            }
            (launch.arguments[0], launch.arguments[1], pairs)
        })
        .collect()
}

fn golden(m: u32, batch: u32) -> Vec<(String, [u32; 3])> {
    let tiles = m.div_ceil(16);
    [
        ("hc_combine_kernel", [m, 4, 1]),
        ("hc_gemma_rms_norm_kernel", [m, 4, 1]),
        ("bf16_gemm_kernel", [tiles, 11, 1]),
        ("hc_lowrank_silu_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 320, 1]),
        ("hc_gated_mix_kernel", [m, 1, 1]),
        ("w8a16_gemm_kernel", [tiles, 256, 1]),
        ("bf16_gemm_kernel", [tiles, 3, 1]),
        ("gdn_conv_history_kernel", [m, 80, 1]),
        ("causal_conv1d_update_kernel", [batch, 80, 1]),
        ("gdn_unpack_qkv_kernel", [m, 80, 1]),
        (
            "fused_sigmoid_gating_delta_rule_update_kernel",
            [1, 4, batch * 48],
        ),
        ("gdn_gated_rms_norm_kernel", [m, 48, 1]),
        ("bf16_gemm_kernel", [tiles, 80, 1]),
        ("hc_combine_kernel", [m, 4, 1]),
        ("hc_gemma_rms_norm_kernel", [m, 4, 1]),
        ("bf16_gemm_kernel", [tiles, 11, 1]),
        ("hc_lowrank_silu_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 320, 1]),
        ("hc_gated_mix_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 16, 1]),
        ("router_top10_kernel", [m, 1, 1]),
        ("nvfp4_gate_up_kernel", [m * 200, 1, 1]),
        ("nvfp4_down_kernel", [m * 800, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 40, 1]),
        ("silu_and_mul_kernel", [m, 5, 1]),
        ("bf16_gemm_kernel", [tiles, 80, 1]),
        ("bf16_gemm_kernel", [tiles, 1, 1]),
        ("moe_reduce_shared_gate_kernel", [m, 10, 1]),
    ]
    .iter()
    .map(|(name, grid)| ((*name).to_owned(), *grid))
    .collect()
}

fn gdn_cuda_decode_pack() -> Directory {
    let directory = mock_pack(gdn_cuda::write_mock_pack_with_tree);
    let mut manifest = read_manifest(&directory);
    manifest["kernels"].as_array_mut().unwrap().retain(|entry| {
        matches!(
            entry["name"].as_str(),
            Some(
                "gdn_prefill_prepare"
                    | "gdn_prefill_warp"
                    | "gdn_recurrent_warp"
                    | "gdn_conv_prepare_ba_cuda"
                    | "gdn_gated_rms_norm_cuda"
            )
        )
    });
    write_manifest(&directory, &manifest);
    directory
}

#[test]
fn load_reports_a_kernel_set_built_before_the_commit_restore() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut manifest = read_manifest(&directory);
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|kernel| kernel["name"] != "gdn_restore_conv");
    write_manifest(&directory, &manifest);
    let error = load_with(&ctx, &package, &directory, &ExecutorOptions::default())
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("no gdn_restore_conv (commit restore); rebuild the layer-0 kernel set"),
        "{error}"
    );
}

#[test]
fn load_reports_a_kernel_set_built_before_the_drafter_hidden_norm() {
    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let mut manifest = read_manifest(&directory);
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|kernel| kernel["name"] != "mtp_hidden_norm");
    write_manifest(&directory, &manifest);
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("no mtp_hidden_norm (drafter hidden norm); rebuild the layer-0 kernel set"),
        "{error}"
    );
    // Only the drafter launches it: the other ranks still load.
    load_with(
        &ctx,
        &tiny_package(),
        &directory,
        &ExecutorOptions::default(),
    )
    .unwrap();
}

#[test]
fn load_uploads_with_one_fence() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    mock::clear_calls();
    let _executor = load(&ctx, &package, &directory);
    let calls = mock::calls();
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Operation::CopyHostToDevice)
            .count(),
        TENSOR_SPECS.len()
    );
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Operation::EventSynchronize)
            .count(),
        1
    );
}

#[test]
fn multi_range_weights_upload_the_same_bytes_as_embedded_weights() {
    let ctx = context();
    mock::enable_upload_contents();
    let directory = kernels();
    let checkpoint = Directory::new();
    let reference_name = "layers.0.linear_attn.dt_bias";
    let reference_bytes = [0x34, 0x12, 0x56, 0x78, 0, 0];
    std::fs::write(
        checkpoint.0.join("weights.bin"),
        [0, 0, 0, 0x34, 0x12, 0, 0, 0, 0, 0x56, 0x78],
    )
    .unwrap();
    let tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .map(|spec| {
            let (shape, payload) = if spec.name == "linear_attn.dt_bias" {
                (vec![3], reference_bytes.to_vec())
            } else {
                (vec![1], vec![0; spec.dtype.byte_width() as usize])
            };
            (
                format!("layers.0.{}", spec.name),
                spec.dtype,
                shape,
                payload,
            )
        })
        .collect();
    let shape = "shape gdn_decode 0 1 16 4".to_owned();
    let embedded = build_package(&tensors, std::slice::from_ref(&shape));
    let extra = [
        shape,
        format!("device_tensor {reference_name} bf16 3 row-major 2 2"),
        format!(
            "device_range {reference_name} weights.bin 3 2 {}",
            digest_hex(sha256(&reference_bytes[..2]).as_bytes())
        ),
        format!(
            "device_range {reference_name} weights.bin 9 2 {}",
            digest_hex(sha256(&reference_bytes[2..4]).as_bytes())
        ),
        format!("provenance {reference_name} host-copy synthetic.source"),
    ];
    let referenced_tensors: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.0 != reference_name)
        .cloned()
        .collect();
    let referenced = build_package(&referenced_tensors, &extra);
    let mut malformed = referenced.clone();
    let needle = b"bf16 3 row-major 2 2";
    let at = malformed
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap()
        + needle.len()
        - 1;
    malformed[at] = b'3';
    assert!(matches!(
        ExecutionPackage::parse(&malformed).unwrap().validate(),
        Err(PackageError::MisalignedDeviceRange(name)) if name == reference_name
    ));

    mock::clear_calls();
    let _embedded = load(&ctx, &embedded, &directory);
    let embedded_pinned = mock::calls()
        .iter()
        .filter(|operation| **operation == Operation::MemoryAllocateHost)
        .count();
    let mut embedded_uploads = mock::upload_contents();
    let embedded_range = embedded_uploads
        .iter()
        .position(|bytes| bytes == &reference_bytes)
        .unwrap();
    embedded_uploads.remove(embedded_range);
    embedded_uploads.sort();
    mock::clear_uploads();
    let options = ExecutorOptions {
        host_dir: Some(checkpoint.0.clone()),
        ..ExecutorOptions::default()
    };
    let options = open_host_tensors(&referenced, &options).unwrap().0;
    mock::clear_calls();
    let _referenced = load_with(&ctx, &referenced, &directory, &options).unwrap();
    let referenced_pinned = mock::calls()
        .iter()
        .filter(|operation| **operation == Operation::MemoryAllocateHost)
        .count();
    assert_eq!(referenced_pinned, embedded_pinned);
    let mut referenced_uploads = mock::upload_contents();
    let tail = referenced_uploads.split_off(referenced_uploads.len() - 1);
    assert_eq!(tail, [reference_bytes.to_vec()]);
    referenced_uploads.sort();
    assert_eq!(referenced_uploads, embedded_uploads);
    std::fs::write(checkpoint.0.join("weights.bin"), [0; 11]).unwrap();
    let options = ExecutorOptions {
        host_dir: Some(checkpoint.0.clone()),
        ..ExecutorOptions::default()
    };
    let options = open_host_tensors(&referenced, &options).unwrap().0;
    let error = load_with(&ctx, &referenced, &directory, &options)
        .err()
        .unwrap();
    assert!(error.to_string().contains("SHA-256 mismatch"), "{error}");

    let options = ExecutorOptions {
        host_dir: Some(checkpoint.0.clone()),
        ..ExecutorOptions::default()
    };
    let options = open_host_tensors(&referenced, &options).unwrap().0;
    std::fs::write(checkpoint.0.join("weights.bin"), [0; 3]).unwrap();
    let error = load_with(&ctx, &referenced, &directory, &options)
        .err()
        .unwrap();
    assert!(error.to_string().contains("weights.bin"), "{error}");
}

#[test]
fn startup_cubins_share_bytes_across_ranks_and_verify_each_manifest() {
    let directory = Directory::new();
    let mut spec = KernelManifest::parse(REAL_MANIFEST)
        .unwrap()
        .kernels
        .remove(0);
    let path = directory.0.join(&spec.cubin);
    std::fs::write(&path, b"first image").unwrap();
    spec.sha256 = *sha256(b"first image").as_bytes();
    let cache = StartupCubins::default();
    let first = cache.during(|| manifest::verify_cubins(&directory.0, [&spec]).unwrap());
    std::fs::write(&path, b"updated image").unwrap();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                cache.during(|| {
                    let second = manifest::verify_cubins(&directory.0, [&spec]).unwrap();
                    assert!(Arc::ptr_eq(&first[&spec.cubin].0, &second[&spec.cubin].0));
                })
            })
            .join()
            .unwrap();
    });
    spec.sha256 = *sha256(b"updated image").as_bytes();
    assert!(matches!(
        cache.during(|| manifest::verify_cubins(&directory.0, [&spec])),
        Err(ExecutorError::KernelHashMismatch(_))
    ));
    assert!(manifest::verify_cubins(&directory.0, [&spec]).is_ok());
}

#[test]
fn verified_kernel_loading_rejects_corrupt_images_missing_symbols_and_bad_abi() {
    let ctx = context();
    let package = tiny_package();
    let options = ExecutorOptions::default();
    for case in ["hash", "symbol", "abi"] {
        let directory = kernels();
        let mut manifest = read_manifest(&directory);
        let kernel = &mut manifest["kernels"][0];
        assert_eq!(kernel["name"], "hc_combine");
        match case {
            "hash" => std::fs::write(
                directory.0.join(kernel["cubin"].as_str().unwrap()),
                b"wrong bytes",
            )
            .unwrap(),
            "symbol" => mock::fail_once(Operation::ModuleGetFunction),
            "abi" => {
                kernel["arguments"][0]["name"] = json!("wrong_ptr");
                write_manifest(&directory, &manifest);
            }
            _ => unreachable!(),
        }
        let error = load_with(&ctx, &package, &directory, &options)
            .err()
            .unwrap();
        match error {
            ExecutorError::KernelHashMismatch(name) if case == "hash" => {
                assert_eq!(name, "hc_combine");
            }
            ExecutorError::Cuda(CudaError::Driver {
                operation: "cuModuleGetFunction",
                ..
            }) if case == "symbol" => {}
            ExecutorError::KernelArgumentMismatch(name) if case == "abi" => {
                assert_eq!(name, "hc_combine");
            }
            error => panic!("{case}: {error}"),
        }
    }
}

#[test]
fn slot_exhaustion_and_double_release_are_typed_errors() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let requests: Vec<_> = (0..MAX_REQUESTS)
        .map(|_| executor.acquire().unwrap())
        .collect();
    assert!(matches!(
        executor.acquire(),
        Err(ExecutorError::SlotExhausted)
    ));
    executor.release(requests[0]).unwrap();
    assert!(matches!(
        executor.release(requests[0]),
        Err(ExecutorError::DoubleRelease)
    ));
    assert!(matches!(
        executor.step(&[decode(requests[0], 1)]),
        Err(ExecutorError::InvalidRequest)
    ));
}

#[test]
fn slot_state_rejects_illegal_transitions() {
    let mut slot = Slot {
        state: SlotState::Ready,
        ..Slot::free(MAX_STEP_TOKENS)
    };
    assert!(matches!(slot.finish_step(), Err(ExecutorError::NoStep)));
    slot.begin_step(StepKind::GenerationPrefill).unwrap();
    assert_eq!(slot.pending_kind().unwrap(), StepKind::GenerationPrefill);
    assert!(matches!(
        slot.begin_step(StepKind::GenerationDecode),
        Err(ExecutorError::StepPending)
    ));
    slot.abort_step().unwrap();
    slot.begin_step(StepKind::GenerationDecode).unwrap();
    slot.finish_step().unwrap();
    assert!(matches!(slot.finish_step(), Err(ExecutorError::NoStep)));

    let mut free = Slot::free(MAX_STEP_TOKENS);
    assert!(matches!(
        free.begin_step(StepKind::Reference),
        Err(ExecutorError::DoubleRelease)
    ));
    assert!(matches!(
        free.abort_step(),
        Err(ExecutorError::DoubleRelease)
    ));
}

#[test]
fn commit_selects_only_the_requested_snapshot() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let request = executor.acquire().unwrap();
    executor.step(&[decode(request, 5)]).unwrap();
    assert_eq!(executor.staging.conv_accepted.as_slice().unwrap()[0], 1);
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        1
    );
    assert_eq!(
        executor.staging.causal_conv_indices.as_slice().unwrap()[0],
        1
    );
    mock::clear_device_copies();
    mock::clear_launches();
    executor.commit(request, 2).unwrap();

    let slot = &executor.slots[0];
    assert_eq!(slot.recurrent_index, 2);
    assert_eq!(slot.position, 3);
    assert!(!slot.is_pending());
    assert!(mock::device_copies().is_empty());
    let pool = executor.states[0].gdn().unwrap();
    let (snapshots, conv) = (pool.conv_snapshots.address(), pool.conv.address());
    assert_eq!(restore_launches(), [(snapshots, conv, vec![(0, 2)])]);
    executor.step(&[decode(request, 1)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        3
    );
    mock::clear_launches();
    executor.commit(request, 0).unwrap();
    assert_eq!(restore_launches(), [(snapshots, conv, vec![(0, 0)])]);
    assert!(matches!(
        executor.commit(request, 2),
        Err(ExecutorError::NoStep)
    ));
}

#[test]
fn cuda_graph_capture_matches_eager_and_replays_with_one_launch() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();

    // Eager reference: golden launches, no graph driver calls at all.
    let mut eager = load(&ctx, &package, &directory);
    let eager_requests: Vec<_> = (0..2).map(|_| eager.acquire().unwrap()).collect();
    let eager_decodes: Vec<_> = eager_requests
        .iter()
        .map(|request| decode(*request, 2))
        .collect();
    mock::clear_calls();
    mock::clear_launches();
    let eager_output = eager.step(&eager_decodes).unwrap();
    let calls = mock::calls();
    assert!(!calls.contains(&Operation::StreamBeginCapture), "{calls:?}");
    assert!(!calls.contains(&Operation::GraphLaunch), "{calls:?}");
    for request in &eager_requests {
        eager.commit(*request, 1).unwrap();
    }

    let options = ExecutorOptions {
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut graph = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..2).map(|_| graph.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 2)).collect();

    // First step of the bucket: executes eagerly, then captures the identical step.
    mock::clear_calls();
    mock::clear_launches();
    mock::clear_device_copies();
    mock::clear_uploads();
    mock::clear_graph_launches();
    let (captured_output, timing) = graph.step_timed(&decodes).unwrap();
    assert!(timing.graph.instantiate_seconds.is_some());
    assert!(!timing.graph.replay);
    let expected = golden(4, 2);
    let captured: Vec<_> = mock::captured_launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(captured, expected);
    // The eager half and the captured half of this step enqueue identical copies.
    let copies = mock::device_copies();
    assert!(
        !copies.is_empty() && copies.len().is_multiple_of(2),
        "{copies:?}"
    );
    let (eager_copies, capture_copies) = copies.split_at(copies.len() / 2);
    assert_eq!(eager_copies, capture_copies);
    assert_eq!(mock::captured_copies(), capture_copies);
    assert_eq!(
        timing.graph.nodes,
        Some(expected.len() + capture_copies.len())
    );
    let calls = mock::calls();
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Operation::GraphInstantiate)
            .count(),
        1
    );
    assert_eq!(mock::graph_launch_count(), 0);
    assert_eq!(graph.graph_bucket_count(), 1);
    assert_eq!(
        super::outputs_first_bit_difference(&eager_output, &captured_output),
        None
    );
    let first_uploads = mock::uploads();
    for request in &requests {
        graph.commit(*request, 1).unwrap();
    }

    // Second step of the bucket: same uploads, no kernel launches, one graph launch.
    mock::clear_calls();
    mock::clear_launches();
    mock::clear_uploads();
    mock::clear_graph_launches();
    let (replay_output, timing) = graph.step_timed(&decodes).unwrap();
    assert!(timing.graph.replay);
    assert_eq!(timing.graph.instantiate_seconds, None);
    assert!(mock::launches().is_empty());
    assert_eq!(mock::graph_launch_count(), 1);
    assert_eq!(mock::uploads(), first_uploads);
    let eager_output = eager.step(&eager_decodes).unwrap();
    assert_eq!(
        super::outputs_first_bit_difference(&eager_output, &replay_output),
        None
    );
}

#[test]
fn cuda_graph_id_only_requests_use_token_count() {
    let ctx = context();
    let package = hybrid_package_through(3, true);
    let (directory, table, qsa) = (kernels(), embedding_directory(), qsa_kernels());
    let options = ExecutorOptions {
        cuda_graph: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize(request, &fresh_state()).unwrap();
    let embedded = || DecodeRequest {
        tokens_bf16: Vec::new(),
        token_ids: vec![2, 5],
        ..decode(request, 0)
    };
    executor.step(&[embedded()]).unwrap();
    assert_eq!(executor.graph_bucket_count(), 1);
    executor.commit(request, 1).unwrap();
    mock::clear_graph_launches();
    executor.step(&[embedded()]).unwrap();
    assert_eq!(mock::graph_launch_count(), 1);
}

#[test]
fn cuda_graph_key_distinguishes_layer_input_mode() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        cuda_graph: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize(request, &fresh_state()).unwrap();
    executor.step(&[decode(request, 2)]).unwrap();
    assert_eq!(executor.graph_bucket_count(), 1);
    executor.commit(request, 1).unwrap();
    let input = || LayerInput {
        streams_bf16: vec![0; 2 * HC_WIDTH],
        block_bf16: vec![0; 2 * HIDDEN_SIZE],
        injection_bf16: vec![0; 2 * HC_STREAMS],
    };
    let mut isolated = decode(request, 2);
    isolated.layer_inputs = (1..4).map(|_| input()).collect();
    executor.step(&[isolated]).unwrap();
    assert_eq!(executor.graph_bucket_count(), 2);
}

#[test]
fn cuda_graph_non_uniform_batch_stays_eager() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let first = executor.acquire().unwrap();
    let second = executor.acquire().unwrap();
    mock::clear_calls();
    mock::clear_launches();
    executor
        .step(&[decode(first, 1), decode(second, 3)])
        .unwrap();
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    assert_eq!(executor.graph_bucket_count(), 0);
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| launch.grid)
        .collect();
    let expected: Vec<_> = golden(4, 2).into_iter().map(|(_, grid)| grid).collect();
    assert_eq!(actual, expected);
}

fn load_with<'ctx>(
    ctx: &'ctx Context,
    package: &[u8],
    kernels: &Directory,
    options: &ExecutorOptions,
) -> Result<Layer0Executor<'ctx>, ExecutorError> {
    Layer0Executor::load_timed_impl(
        ctx,
        ExecutionPackage::parse(package).unwrap(),
        &kernels.0,
        false,
        options,
    )
    .map(|(executor, _)| executor)
}

#[test]
fn range_commit_restores_every_layer_and_the_ple_state() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    assert_eq!(executor.slots[0].ngram_context, [248044; 2]);
    executor.step(&[decode(request, 3)]).unwrap();
    mock::clear_device_copies();
    mock::clear_launches();
    executor.commit(request, 1).unwrap();
    // One conv restore launch per layer; the only copy is the accepted PLE
    // snapshot into slot 0's state.
    assert_eq!(
        restore_launches(),
        (0..3)
            .map(|layer| {
                let pool = executor.states[layer].gdn().unwrap();
                (
                    pool.conv_snapshots.address(),
                    pool.conv.address(),
                    vec![(0, 1)],
                )
            })
            .collect::<Vec<_>>()
    );
    let copies = mock::device_copies();
    assert_eq!(copies.len(), 1);
    let ple = executor.ple.as_ref().unwrap();
    assert_eq!(
        copies[0].source,
        ple.snapshots.address() + (PLE_STATE_ELEMENTS * 2) as u64
    );
    assert_eq!(
        copies[0].destination,
        ple.state.address() + (PLE_STATE_ELEMENTS * 2) as u64
    );
    assert_eq!(copies[0].bytes, PLE_STATE_ELEMENTS * 2);
    // Tokens 100 and 101 were accepted.
    assert_eq!(executor.slots[0].ngram_context, [100, 101]);
    assert_eq!(executor.slots[0].position, 2);
}

#[test]
fn long_prefill_with_ple_hashes_all_rows_and_commits_only_final_history() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();
    let options = ExecutorOptions {
        pipeline_payload: true,
        cuda_graph: true,
        ..ple_options(&package, &table)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    mock::clear_launches();
    let (output, timing) = executor
        .step_generation_timed(&[decode(request, 80)])
        .unwrap();
    assert_eq!(output.requests[0].payload_bf16.len(), 80 * HC_WIDTH);
    assert!(!timing.graph.replay);
    assert_eq!(timing.graph.instantiate_seconds, None);
    assert!(
        mock::launches()
            .iter()
            .all(|launch| launch.name != "gdn_conv_history_kernel")
    );
    assert!(
        mock::launches()
            .iter()
            .any(|launch| launch.name == "ple_short_conv_prefill_kernel"
                && launch.grid == [80, 20, 1])
    );
    assert!(
        mock::launches()
            .iter()
            .any(|launch| launch.name == "ple_final_history_kernel" && launch.grid == [1, 20, 1])
    );
    assert_eq!(executor.scratch.output_tokens[0], 80);
    mock::clear_device_copies();
    mock::clear_launches();
    // Prefill writes only the final state, so a partial commit is rejected.
    assert!(matches!(
        executor.commit(request, 78),
        Err(ExecutorError::InvalidAcceptance { maximum: 79 })
    ));
    executor.commit(request, 79).unwrap();
    assert!(mock::launches().is_empty());
    assert_eq!(executor.committed_position(request).unwrap(), 79);
    assert_eq!(executor.slots[0].ngram_context, [178, 179]);
    assert_eq!(executor.slots[0].recurrent_index, 0);
    let ple = executor.ple.as_ref().unwrap();
    let copies = mock::device_copies();
    let state_copy = copies
        .iter()
        .find(|copy| copy.destination == ple.state.address() + (PLE_STATE_ELEMENTS * 2) as u64)
        .unwrap();
    assert_eq!(state_copy.source, ple.snapshots.address());
    assert_eq!(state_copy.bytes, PLE_STATE_ELEMENTS * 2);
    assert_eq!(copies.len(), 1);
    executor.release(request).unwrap();
}

#[test]
fn ple_packages_need_their_host_table_and_token_ids() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    assert!(matches!(
        load_with(&ctx, &package, &directory, &ExecutorOptions::default()),
        Err(ExecutorError::Ple(_))
    ));
    assert!(matches!(
        open_host_tensors(&package, &ExecutorOptions::default()),
        Err(ExecutorError::Ple(_))
    ));
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    let mut missing = decode(request, 2);
    missing.token_ids.clear();
    assert!(matches!(
        executor.step(&[missing]),
        Err(ExecutorError::InvalidBatch(_))
    ));

    std::fs::write(table.0.join(PLE_TABLE_FILE), b"tampered").unwrap();
    let options = ExecutorOptions {
        host_dir: Some(table.0.clone()),
        ..ExecutorOptions::default()
    };
    assert!(matches!(
        open_host_tensors(&package, &options),
        Err(ExecutorError::Ple(_))
    ));
}

const QSA_MANIFEST: &str = include_str!("../../../docs/kernels-qsa.manifest.json");

/// GDN layers 0..=2 (PLE on layer 1) and QSA layer 3 with `[1]` shapes, `hybrid_decode 0-3`.
fn hybrid_package() -> Vec<u8> {
    hybrid_package_through(3, false)
}

const EMBEDDING_FILE: &str = "embed.bin";

const TEST_VOCAB: usize = 8;

/// `[TEST_VOCAB, 2560]` BF16 rows whose values encode (token, column).
fn embedding_table() -> Vec<u8> {
    (0..TEST_VOCAB * HIDDEN_SIZE)
        .flat_map(|index| ((index / HIDDEN_SIZE * 1000 + index % 997) as u16).to_le_bytes())
        .collect()
}

/// Layers 0..=last in the real [linear x3, full] pattern (QSA at 3, 7, ...), PLE at layer 1, and
/// optionally the token embedding as a host tensor.
fn hybrid_package_through(last: u32, embedding: bool) -> Vec<u8> {
    let mut tensors = layer_tensors(0..=last, true);
    tensors.extend(ple_tensors());
    let mut extra = vec![
        format!("shape hybrid_decode 0-{last} 1 16 4"),
        format!(
            "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight fp8e4m3 16,160 row-major {PLE_TABLE_FILE} 0 2560 {}",
            digest_hex(sha256(&ple_table()).as_bytes())
        ),
        "provenance layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight host-copy synthetic"
            .to_owned(),
    ];
    if embedding {
        let table = embedding_table();
        extra.push(format!(
            "host_tensor {EMBEDDING} bf16 {TEST_VOCAB},{HIDDEN_SIZE} row-major {EMBEDDING_FILE} 0 {} {}",
            table.len(),
            digest_hex(sha256(&table).as_bytes())
        ));
        extra.push(format!("provenance {EMBEDDING} host-copy synthetic"));
    }
    build_package(&tensors, &extra)
}

/// The QSA manifest with mock cubins, in its own directory like a `--set qsa` build.
fn qsa_kernels() -> Directory {
    mock_kernel_pack(QSA_MANIFEST, "mock qsa cubin")
}

fn hybrid_options(package: &[u8], table: &Directory, qsa: &Directory) -> ExecutorOptions {
    ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        ..ple_options(package, table)
    }
}

#[test]
fn qsa_stable_splits_keep_buckets_fixed_across_attention_tiles() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa_kernels) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa_kernels);
    let baseline = load_with(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(baseline.qsa_decode_bucket_for_pos(1, 31).0, 1);
    assert_eq!(baseline.qsa_decode_bucket_for_pos(1, 32).0, 2);

    let options = ExecutorOptions {
        qsa_stable_splits: true,
        ..options
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.footprint(), baseline.footprint());
    let first_scored_pos = ((qsa::BLOCK_TOPK + 1) * qsa::COMPRESS_RATIO - 1) as u32;
    let partial_slots = executor.qsa.as_ref().unwrap().partial_slots;
    for tokens in 1..=64 {
        let short_bucket = executor.qsa_decode_bucket_for_pos(tokens, 0);
        let scored_bucket = executor.qsa_decode_bucket_for_pos(tokens, first_scored_pos);
        assert_eq!(short_bucket.0, qsa::stable_splits(tokens));
        assert!((1..=qsa::MAX_SPLITS).contains(&short_bucket.0));
        assert!(tokens as usize * short_bucket.0 as usize <= partial_slots);
        assert_eq!(scored_bucket.0, short_bucket.0);
        assert_ne!(scored_bucket.1, short_bucket.1);
        for position in 0..qsa_prefill_cuda::DECODE_CUDA_MIN_POS {
            let expected = if position < first_scored_pos {
                short_bucket
            } else {
                scored_bucket
            };
            assert_eq!(
                executor.qsa_decode_bucket_for_pos(tokens, position),
                expected,
                "tokens={tokens}, position={position}"
            );
        }
    }
    assert_eq!(executor.qsa_decode_bucket_for_pos(1, 4096).0, 16);

    for (slots, expected) in [(23, 7), (11, 3), (5, 1)] {
        executor.qsa.as_mut().unwrap().partial_slots = slots;
        assert_eq!(executor.qsa_decode_bucket_for_pos(3, 0).0, expected);
        assert_eq!(executor.qsa_decode_bucket_for_pos(3, 32).0, expected);
        assert!(3 * expected as usize <= slots);
    }
}

#[test]
fn qsa_stable_splits_replay_decode_graph_and_preserve_prefill_splits() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa_kernels) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        cuda_graph: true,
        qsa_stable_splits: true,
        ..hybrid_options(&package, &table, &qsa_kernels)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    executor.slots[request.slot_index()].position = 30;
    let batch = [decode(request, 1)];

    mock::clear_launches();
    executor.step(&batch).unwrap();
    assert_eq!(executor.qsa.as_ref().unwrap().max_position, 31);
    assert!(
        mock::launches()
            .iter()
            .any(|launch| { launch.name == "qsa_attention_kernel" && launch.grid == [1, 2, 8] })
    );
    assert_eq!(executor.graph_bucket_count(), 1);
    executor.commit(request, 0).unwrap();

    mock::clear_calls();
    executor.step(&batch).unwrap();
    assert_eq!(executor.qsa.as_ref().unwrap().max_position, 32);
    assert!(mock::calls().contains(&Operation::GraphLaunch));
    assert_eq!(executor.graph_bucket_count(), 1);
    executor.commit(request, 0).unwrap();

    executor.step_kind.set(StepKind::GenerationPrefill);
    let staged = executor.stage_inputs(&batch).unwrap();
    mock::clear_launches();
    executor.launch_qsa(3, 3, staged, 1).unwrap();
    assert!(
        mock::launches()
            .iter()
            .any(|launch| { launch.name == "qsa_attention_kernel" && launch.grid == [1, 2, 2] })
    );
}

fn fresh_state() -> InitialState {
    fresh_state_for(&[false, false, false, true])
}

fn fresh_state_for(kinds: &[bool]) -> InitialState {
    InitialState {
        layers: kinds
            .iter()
            .copied()
            .map(|qsa| {
                if qsa {
                    LayerState::default()
                } else {
                    LayerState {
                        conv_history_bf16: vec![0; CONV_HISTORY_ELEMENTS],
                        recurrent_f32: vec![0.0; RECURRENT_STATE_ELEMENTS],
                        qsa: None,
                    }
                }
            })
            .collect(),
        position: -1,
        ngram_context: vec![1, 2],
        ple_conv_bf16: Vec::new(),
    }
}

#[test]
fn qsa_caches_follow_the_accepted_count_without_restore_copies() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let _first = executor.acquire().unwrap();
    let request = executor.acquire().unwrap();
    // History for positions 0..=5: six K/V rows, one compressed block, an open group 4..=5.
    let mut state = fresh_state();
    state.position = 5;
    state.layers[3].qsa = Some(QsaHistory {
        key_bf16: vec![1; 6 * QSA_ROW],
        value_bf16: vec![2; 6 * QSA_ROW],
        ring_bf16: vec![3; RING * INDEX_DIM],
        compressed_bf16: vec![4; INDEX_DIM],
    });
    let mut short = state.clone();
    short.layers[3]
        .qsa
        .as_mut()
        .unwrap()
        .compressed_bf16
        .clear();
    assert!(matches!(
        executor.initialize(request, &short),
        Err(ExecutorError::InvalidBatch(_))
    ));
    executor.initialize(request, &state).unwrap();

    executor.step(&[decode(request, 5)]).unwrap();
    let staged = |executor: &Layer0Executor<'_>, len: usize| {
        executor
            .qsa
            .as_ref()
            .unwrap()
            .staged_positions
            .as_slice()
            .unwrap()[..len]
            .to_vec()
    };
    assert_eq!(staged(&executor, 5), [6, 7, 8, 9, 10]);
    mock::clear_device_copies();
    mock::clear_launches();
    executor.commit(request, 1).unwrap();
    // One conv restore launch per GDN layer and the PLE history copy; nothing
    // touches the QSA caches.
    assert_eq!(
        restore_launches(),
        (0..3)
            .map(|layer| {
                let pool = executor.states[layer].gdn().unwrap();
                (
                    pool.conv_snapshots.address(),
                    pool.conv.address(),
                    vec![(1, 1)],
                )
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(mock::launches().len(), 3);
    let copies = mock::device_copies();
    assert_eq!(copies.len(), 1);
    assert_eq!(
        copies[0].destination,
        executor.ple.as_ref().unwrap().state.address() + (2 * PLE_STATE_ELEMENTS * 2) as u64
    );
    // Tokens 0..=1 accepted: the next step rewrites rejected positions 8.. from position 8.
    let output = executor.step(&[decode(request, 2)]).unwrap();
    assert_eq!(staged(&executor, 2), [8, 9]);
    assert_eq!(executor.qsa.as_ref().unwrap().max_position, 9);
    assert_eq!(output.layers[3].requests[0].snapshots[1].position, 9);
    executor.commit(request, 1).unwrap();
    // A step past the allocated context is rejected before anything is staged.
    let mut far = fresh_state();
    far.position = DEFAULT_MAX_CONTEXT as i64 - 3;
    far.layers[3].qsa = Some(QsaHistory {
        key_bf16: vec![0; (DEFAULT_MAX_CONTEXT - 2) * QSA_ROW],
        value_bf16: vec![0; (DEFAULT_MAX_CONTEXT - 2) * QSA_ROW],
        // Position MAX-3 leaves an open compression group (MAX-2 positions), so the ring is due.
        ring_bf16: vec![0; RING * INDEX_DIM],
        compressed_bf16: vec![0; (DEFAULT_MAX_CONTEXT - 2) / 4 * INDEX_DIM],
    });
    executor.initialize(request, &far).unwrap();
    assert!(matches!(
        executor.step(&[decode(request, 3)]),
        Err(ExecutorError::InvalidBatch(_))
    ));
}

fn embedding_directory() -> Directory {
    let directory = ple_directory();
    std::fs::write(directory.0.join(EMBEDDING_FILE), embedding_table()).unwrap();
    directory
}

#[test]
fn footprint_is_exactly_what_the_executor_allocates() {
    for (last, layer_inputs) in [(3, false), (7, true)] {
        let ctx = context();
        let package = hybrid_package_through(last, false);
        let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            layer_inputs,
            max_context: Some(1024),
            ..hybrid_options(&package, &table, &qsa)
        };
        let executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let footprint = executor.footprint();
        assert_eq!(footprint.allocated(), mock::allocated_bytes());
        assert_eq!(footprint.reserve, DEVICE_RESERVE_BYTES);
        assert!(footprint.qsa_cache > 0 && footprint.ple_state > 0);
        assert_eq!(footprint.layer_inputs > 0, layer_inputs);
        assert!(footprint.to_string().contains("gdn_state="));
    }
}

#[test]
fn load_refuses_a_range_that_does_not_fit_in_free_device_memory() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let needed = load_with(&ctx, &package, &directory, &options)
        .unwrap()
        .footprint()
        .total();
    mock::set_memory_info(needed - 1, 64 << 30);
    let allocated = mock::allocated_bytes();
    let Err(error) = load_with(&ctx, &package, &directory, &options) else {
        panic!("load must fail when free memory is short");
    };
    let ExecutorError::DeviceMemory {
        footprint, free, ..
    } = &error
    else {
        panic!("unexpected error {error}");
    };
    assert_eq!((footprint.total(), *free), (needed, needed - 1));
    let message = error.to_string();
    assert!(message.contains("--max-context") && message.contains("weights="));
    assert_eq!(
        mock::allocated_bytes(),
        allocated,
        "nothing may be allocated before the check"
    );
    mock::set_memory_info(needed, 64 << 30);
    load_with(&ctx, &package, &directory, &options).unwrap();
}

#[test]
fn reused_slots_never_read_the_previous_requests_qsa_ring() {
    let ctx = context();
    let package = hybrid_package_through(7, false);
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .unwrap();
    let kinds: Vec<_> = executor.layer_kinds().collect();
    // acquire clears the slot's ring rows in each of the two QSA layers.
    mock::clear_calls();
    let request = executor.acquire().unwrap();
    let uploads = mock::calls()
        .iter()
        .filter(|call| **call == Operation::CopyHostToDevice)
        .count();
    assert_eq!(uploads, 2);
    // Position 5: positions 4..=5 form an open group whose ring rows must be supplied.
    let history = |ring: usize| QsaHistory {
        key_bf16: vec![0; 6 * QSA_ROW],
        value_bf16: vec![0; 6 * QSA_ROW],
        ring_bf16: vec![0; ring],
        compressed_bf16: vec![0; INDEX_DIM],
    };
    let mut state = fresh_state_for(&kinds);
    state.position = 5;
    for layer in [3, 7] {
        state.layers[layer].qsa = Some(history(0));
    }
    assert!(matches!(
        executor.initialize(request, &state),
        Err(ExecutorError::InvalidBatch(_))
    ));
    for layer in [3, 7] {
        state.layers[layer].qsa = Some(history(RING * INDEX_DIM));
    }
    executor.initialize(request, &state).unwrap();
    // Position 7 closes the group: an empty ring is accepted and uploaded as zeros (ring,
    // key, value and compressed rows per QSA layer).
    state.position = 7;
    for layer in [3, 7] {
        state.layers[layer].qsa = Some(QsaHistory {
            key_bf16: vec![0; 8 * QSA_ROW],
            value_bf16: vec![0; 8 * QSA_ROW],
            ring_bf16: Vec::new(),
            compressed_bf16: vec![0; 2 * INDEX_DIM],
        });
    }
    mock::clear_calls();
    executor.initialize(request, &state).unwrap();
    let uploads = mock::calls()
        .iter()
        .filter(|call| **call == Operation::CopyHostToDevice)
        .count();
    assert!(uploads >= 2 * 4, "{uploads}");
}

#[test]
fn kernel_constexprs_must_match_the_executor_constants() {
    let ctx = context();
    let package = hybrid_package();
    let table = ple_directory();
    // Layer-0 set: the GDN conv-history kernel's snapshot depth.
    let directory = kernels();
    let manifest = directory.0.join("manifest.json");
    let text = std::fs::read_to_string(&manifest).unwrap();
    assert!(text.contains("\"SNAPSHOT_TOKENS\": 5"));
    std::fs::write(
        &manifest,
        text.replace("\"SNAPSHOT_TOKENS\": 5", "\"SNAPSHOT_TOKENS\": 6"),
    )
    .unwrap();
    let qsa = qsa_kernels();
    let error = load_with(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("SNAPSHOT_TOKENS=6"), "{error}");
    // QSA set: the ring size.
    let directory = kernels();
    let manifest = qsa.0.join("manifest.json");
    let text = std::fs::read_to_string(&manifest).unwrap();
    assert!(text.contains("\"RING\": 8"));
    std::fs::write(&manifest, text.replace("\"RING\": 8", "\"RING\": 16")).unwrap();
    let error = load_with(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("RING=16"), "{error}");
}

#[test]
fn max_context_must_be_a_page_multiple_before_anything_is_allocated() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    for max_context in [0, 100] {
        let options = ExecutorOptions {
            max_context: Some(max_context),
            ..hybrid_options(&package, &table, &qsa)
        };
        let allocated = mock::allocated_bytes();
        assert!(matches!(
            load_with(&ctx, &package, &directory, &options),
            Err(ExecutorError::InvalidPackage(_))
        ));
        assert_eq!(mock::allocated_bytes(), allocated);
    }
}

/// Layers 24..=47 in the real [linear x3, full] pattern plus the final head; no PLE.
fn rank1_package() -> Vec<u8> {
    let mut tensors = layer_tensors(24..=47, true);
    tensors.extend(head_tensors());
    build_package(&tensors, &["shape hybrid_decode 24-47 1 16 4".to_owned()])
}

const MTP_GLUE_FILE: &str = "mtp-glue.bin";

/// Embedding + glue host tensors for the MTP package, one zeroed file.
fn mtp_glue_directory() -> (Directory, Vec<String>) {
    mtp_glue_directory_with(TEST_VOCAB, false)
}

/// `distinct`: one-hot embedding rows (id i -> 1.0 at column i) and unit
/// norm weights, so the glue output depends on the token id.
fn mtp_glue_directory_with(vocab: usize, distinct: bool) -> (Directory, Vec<String>) {
    let directory = Directory::new();
    let parts: [(&str, String, usize); 3] = [
        (
            EMBEDDING,
            format!("{vocab},{HIDDEN_SIZE}"),
            vocab * HIDDEN_SIZE * 2,
        ),
        (
            "mtp.pre_fc_norm_embedding.weight",
            format!("{HIDDEN_SIZE}"),
            HIDDEN_SIZE * 2,
        ),
        (
            "mtp.pre_fc_norm_hidden.weight",
            format!("{}", HC_STREAMS * HIDDEN_SIZE),
            HC_STREAMS * HIDDEN_SIZE * 2,
        ),
    ];
    let mut bytes = Vec::new();
    let mut extra = Vec::new();
    for (name, shape, len) in parts {
        let offset = bytes.len();
        bytes.resize(offset + len, 0);
        if distinct {
            let one = 0x3F80u16.to_le_bytes();
            let part = &mut bytes[offset..];
            if name == EMBEDDING {
                for id in 0..vocab.min(HIDDEN_SIZE) {
                    let at = (id * HIDDEN_SIZE + id) * 2;
                    part[at..at + 2].copy_from_slice(&one);
                }
            } else {
                for value in part.as_chunks_mut::<2>().0 {
                    value.copy_from_slice(&one);
                }
            }
        }
        extra.push(format!(
            "host_tensor {name} bf16 {shape} row-major {MTP_GLUE_FILE} {offset} {len} {}",
            digest_hex(sha256(&bytes[offset..]).as_bytes())
        ));
        extra.push(format!("provenance {name} host-copy synthetic"));
    }
    std::fs::write(directory.0.join(MTP_GLUE_FILE), bytes).unwrap();
    (directory, extra)
}

/// The layer-48 MTP package: one QSA layer, the mixer (no lm_head — shared
/// from rank 1 at load), glue hosts.
fn mtp_package(glue_records: &[String]) -> Vec<u8> {
    let mut tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .filter(|spec| !spec.name.starts_with("linear_attn."))
        .chain(QSA_TENSOR_SPECS)
        .map(|spec| {
            (
                format!("layers.{MTP_LAYER}.{}", spec.name),
                spec.dtype,
                vec![1],
                vec![0; spec.dtype.byte_width() as usize],
            )
        })
        .collect();
    for spec in HEAD_TENSOR_SPECS
        .iter()
        .filter(|spec| spec.name != "lm_head.weight")
    {
        tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    for name in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"] {
        tensors.push((name.to_owned(), DType::Bf16, vec![1], vec![0; 2]));
    }
    let mut extra = vec!["shape hybrid_decode 48 1 16 4".to_owned()];
    extra.extend(glue_records.iter().cloned());
    build_package(&tensors, &extra)
}

#[test]
fn rewind_rejects_gdn_executors_and_forward_moves() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    assert!(matches!(
        executor.rewind(request, -1),
        Err(ExecutorError::InvalidPackage(_))
    ));
}

/// A drafter reads a kept-multi step's rows by address, with no wait across
/// the two executors' streams. That is sound only while the step has
/// completed on the device before it returns: an event sync must follow its
/// last launch.
#[test]
fn keep_multi_step_completes_on_device_and_names_its_rows() {
    let ctx = context();
    let package = rank1_package();
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        head_multi: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..2).map(|_| executor.acquire().unwrap()).collect();
    for &request in &requests {
        executor.initialize_fresh(request).unwrap();
    }
    assert!(executor.device_multi_rows(requests[1]).is_err());
    mock::clear_calls();
    mock::clear_uploads();
    let batch = [decode(requests[0], 5), decode(requests[1], 5)];
    let (output, _) = executor.step_generation_keep_multi(&batch, false).unwrap();
    let calls = mock::calls();
    let last_launch = calls
        .iter()
        .rposition(|call| *call == Operation::LaunchKernel)
        .unwrap();
    assert!(calls[last_launch..].contains(&Operation::EventSynchronize));

    // Every row's argmax comes down; the multi rows do not.
    assert_eq!(mock::downloads(), [10 * 4]);
    for request in &output.requests {
        assert_eq!(request.argmax.len(), 5);
        assert!(request.multi_bf16.is_empty());
    }
    let rows = executor.device_multi_rows(requests[1]).unwrap();
    assert_eq!(
        rows,
        DeviceMultiRows {
            buffer: executor.scratch.streams_a.address(),
            context: ctx.raw_handle(),
            first_row: 5,
            rows: 5,
        }
    );
    assert_eq!(rows.prefix(3), Some(DeviceMultiRows { rows: 3, ..rows }));
    assert_eq!(rows.prefix(0), None);
    assert_eq!(rows.prefix(6), None);
    assert_eq!(
        rows.last(),
        DeviceMultiRows {
            first_row: 9,
            rows: 1,
            ..rows
        }
    );
    executor
        .commit_many(&[(requests[0], 4), (requests[1], 4)])
        .unwrap();
    // A step without request 1 overwrites its rows, so its handle is refused.
    executor
        .step_generation_keep_multi(&[decode(requests[0], 1)], false)
        .unwrap();
    assert!(executor.device_multi_rows(requests[1]).is_err());
    assert_eq!(executor.device_multi_rows(requests[0]).unwrap().rows(), 1);
    executor.commit(requests[0], 0).unwrap();
    for request in requests {
        executor.release(request).unwrap();
    }
}

#[test]
fn commit_many_restores_decode_entries_with_one_launch_per_gdn_pool() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..6).map(|_| executor.acquire().unwrap()).collect();
    for &request in &requests {
        executor.initialize_fresh(request).unwrap();
    }
    // Slot 4's prefill chunk stays pending while slots 5, 0 and 3 decode.
    executor
        .step_generation_prefill_timed(&[decode(requests[4], 7)])
        .unwrap();
    executor
        .step_generation_timed(&[
            decode(requests[5], 5),
            decode(requests[0], 1),
            decode(requests[3], 3),
        ])
        .unwrap();
    mock::clear_calls();
    mock::clear_device_copies();
    mock::clear_launches();
    executor
        .commit_many(&[
            (requests[4], 6),
            (requests[3], 2),
            (requests[5], 4),
            (requests[0], 0),
        ])
        .unwrap();

    let pools: Vec<_> = executor
        .states
        .iter()
        .filter_map(LayerPools::gdn)
        .map(|pool| (pool.conv_snapshots.address(), pool.conv.address()))
        .collect();
    assert_eq!(pools.len(), 3, "the QSA layer has no pool to restore");
    // One launch per pool carries every decode entry in commit order; the
    // prefill entry already holds its committed history.
    assert_eq!(mock::launches().len(), pools.len());
    assert_eq!(
        restore_launches(),
        pools
            .iter()
            .map(|&(snapshots, conv)| (snapshots, conv, vec![(3, 2), (5, 4), (0, 0)]))
            .collect::<Vec<_>>()
    );
    // Nothing is uploaded or waited on; the per-request PLE histories are the only copies.
    let calls = mock::calls();
    for operation in [
        Operation::StreamSynchronize,
        Operation::EventSynchronize,
        Operation::EventRecord,
        Operation::CopyHostToDevice,
    ] {
        assert!(!calls.contains(&operation), "{operation:?}");
    }
    let ple_state = executor.ple.as_ref().unwrap().state.address();
    assert_eq!(
        mock::device_copies()
            .iter()
            .map(|copy| copy.destination)
            .collect::<Vec<_>>(),
        [4, 3, 5, 0].map(|slot| ple_state + ((slot + 1) * PLE_STATE_ELEMENTS * 2) as u64)
    );
    assert_eq!(
        [4, 3, 5, 0].map(|slot| executor.committed_position(requests[slot]).unwrap()),
        [6, 2, 4, 0]
    );

    executor
        .step_generation_prefill_timed(&[decode(requests[1], 6)])
        .unwrap();
    mock::clear_launches();
    executor.commit_many(&[(requests[1], 5)]).unwrap();
    assert!(
        mock::launches().is_empty(),
        "a prefill commit restores nothing"
    );

    // Sequential commits restore the same pairs, one launch per pool each.
    executor
        .step_generation_timed(&[decode(requests[2], 2), decode(requests[5], 1)])
        .unwrap();
    mock::clear_launches();
    executor.commit(requests[5], 0).unwrap();
    executor.commit(requests[2], 1).unwrap();
    assert_eq!(
        restore_launches(),
        [(5, 0), (2, 1)]
            .iter()
            .flat_map(|&pair| pools.iter().map(move |&(snapshots, conv)| (
                snapshots,
                conv,
                vec![pair]
            )))
            .collect::<Vec<_>>()
    );
    assert_eq!(executor.committed_position(requests[5]).unwrap(), 5);
    assert_eq!(executor.committed_position(requests[2]).unwrap(), 1);
    for request in requests {
        executor.release(request).unwrap();
    }
}

#[test]
fn commit_many_validates_every_entry_before_mutating_state() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let a = executor.acquire().unwrap();
    let b = executor.acquire().unwrap();
    executor.initialize_fresh(a).unwrap();
    executor.initialize_fresh(b).unwrap();
    executor.step(&[decode(a, 1), decode(b, 1)]).unwrap();
    let before: Vec<_> = executor
        .slots
        .iter()
        .map(|slot| {
            (
                slot.is_pending(),
                slot.recurrent_index,
                slot.position,
                slot.ngram_context,
                slot.step_tokens.clone(),
            )
        })
        .collect();
    mock::clear_uploads();
    mock::clear_device_copies();
    assert!(matches!(
        executor.commit_many(&[(a, 0), (a, 0)]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    assert!(matches!(
        executor.commit_many(&[(a, 0), (b, 1)]),
        Err(ExecutorError::InvalidAcceptance { maximum: 0 })
    ));
    let after: Vec<_> = executor
        .slots
        .iter()
        .map(|slot| {
            (
                slot.is_pending(),
                slot.recurrent_index,
                slot.position,
                slot.ngram_context,
                slot.step_tokens.clone(),
            )
        })
        .collect();
    assert_eq!(after, before, "a later invalid entry commits nothing");
    assert!(mock::uploads().is_empty());
    assert!(mock::device_copies().is_empty());
    executor.commit_many(&[(a, 0), (b, 0)]).unwrap();
    assert_eq!(executor.committed_position(a).unwrap(), 0);
    assert_eq!(executor.committed_position(b).unwrap(), 0);
    executor.release(a).unwrap();
    executor.release(b).unwrap();
}

#[test]
fn cuda_graph_capture_stays_eager_below_the_free_memory_floor() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    mock::set_memory_info(GRAPH_CAPTURE_FREE_FLOOR - 1, 64 << 30);
    for expected_eager in 1..=2 {
        let (_, timing) = executor.step_timed(&[decode(request, 1)]).unwrap();
        assert!(!timing.graph.replay);
        assert_eq!(timing.graph.instantiate_seconds, None);
        assert_eq!(executor.graph_bucket_count(), 0);
        assert_eq!(mock::graph_launch_count(), 0);
        assert_eq!(
            executor.graph_step_counts().get(&1),
            Some(&GraphStepCounts {
                replayed: 0,
                eager: expected_eager,
            })
        );
        executor.commit(request, 0).unwrap();
    }
    executor.release(request).unwrap();
}

#[test]
fn fast_pipeline_stage_elides_redundant_target_uploads_and_preserves_launches() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();

    let mut legacy = load_with(&ctx, &package, &directory, &ExecutorOptions::default()).unwrap();
    let mut fast = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            fast_pipeline_stage: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let legacy_reqs: Vec<_> = (0..4).map(|_| legacy.acquire().unwrap()).collect();
    let fast_reqs: Vec<_> = (0..4).map(|_| fast.acquire().unwrap()).collect();
    let legacy_batch: Vec<_> = legacy_reqs.iter().map(|r| decode(*r, 5)).collect();
    let fast_batch: Vec<_> = fast_reqs.iter().map(|r| decode(*r, 5)).collect();

    mock::clear_launches();
    mock::clear_uploads();
    legacy.step(&legacy_batch).unwrap();
    let legacy_launches: Vec<_> = mock::launches()
        .into_iter()
        .map(|l| (l.name, l.grid, l.block))
        .collect();
    let legacy_uploads = mock::uploads();

    mock::clear_launches();
    mock::clear_uploads();
    fast.step(&fast_batch).unwrap();
    let fast_launches: Vec<_> = mock::launches()
        .into_iter()
        .map(|l| (l.name, l.grid, l.block))
        .collect();
    let fast_uploads = mock::uploads();

    assert_eq!(fast_launches, legacy_launches);
    // Fast stage skips pending_block, pending_injection, has_pending, and ones.
    assert_eq!(fast_uploads.len() + 4, legacy_uploads.len());

    assert!(
        !fast.ple_pool.is_some(),
        "fast_pipeline_stage alone must not create PleGatherPool"
    );

    for r in legacy_reqs {
        legacy.commit(r, 0).unwrap();
        legacy.release(r).unwrap();
    }
    for r in fast_reqs {
        fast.commit(r, 0).unwrap();
        fast.release(r).unwrap();
    }
}

#[test]
fn dynamic_large_prefill_default_has_zero_vram_delta_and_bounds_check() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let router_dir = Directory::new();
    router_cuda::write_mock_pack(&router_dir.0);

    let default_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let explicit_80 = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            max_step_tokens: Some(80),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(default_exec.max_step_tokens(), MAX_STEP_TOKENS);
    assert_eq!(explicit_80.max_step_tokens(), MAX_STEP_TOKENS);
    assert_eq!(default_exec.footprint, explicit_80.footprint);

    for invalid in [0, 79, 4097, 8192] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                max_step_tokens: Some(invalid),
                ..ExecutorOptions::default()
            },
        )
        .err()
        .unwrap();
        assert!(matches!(err, ExecutorError::InvalidPackage(_)), "{err}");
    }

    let large_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_dir.0.clone()),
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(large_exec.max_step_tokens(), 256);
    assert!(large_exec.footprint.step_scratch > default_exec.footprint.step_scratch);
    let request = large_exec.slots.len();
    assert_eq!(request, default_exec.slots.len());
    assert_eq!(large_exec.footprint.weights, default_exec.footprint.weights);
    assert_eq!(
        large_exec.footprint.gdn_state,
        default_exec.footprint.gdn_state
    );
}

#[test]
fn upload_device_group_detects_corrupt_range_and_deterministic_earliest_error() {
    use crate::execution_package::{DeviceRangeDescriptor, Sha256};
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_path = dir.0.join("weights.bin");
    let data: Vec<u8> = (0usize..128 * 1024)
        .map(|i| ((i.wrapping_mul(29) ^ 0x5a) & 0xff) as u8)
        .collect();
    std::fs::write(&file_path, &data).unwrap();
    let handle = std::fs::File::open(&file_path).unwrap();

    let make_tensor = |name: &str, count: usize, stride: usize, corrupt_indices: &[usize]| {
        let mut ranges = Vec::with_capacity(count);
        let mut sources = Vec::with_capacity(count);
        let mut total = 0usize;
        for idx in 0..count {
            let offset = idx * stride;
            let slice = &data[offset..offset + stride];
            let hash = if corrupt_indices.contains(&idx) {
                Sha256::from_bytes([0xff; 32])
            } else {
                sha256(slice)
            };
            ranges.push(DeviceRangeDescriptor {
                file: "weights.bin".to_owned(),
                offset: offset as u64,
                byte_length: stride as u64,
                sha256: hash,
            });
            sources.push(DeviceRangeSource {
                file: &handle,
                path: &file_path,
                offset: offset as u64,
                byte_length: stride,
                is_device_only_file: true,
            });
            total += stride;
        }
        (
            DeviceTensorDescriptor {
                name: name.to_owned(),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new(total as u64).unwrap()],
                layout: Layout::RowMajor,
                range_count: count as u64,
                zero_tail_bytes: 0,
                ranges,
            },
            sources,
            total,
        )
    };

    // Case 1: single corrupt range (#37 of 64) in one multi-range tensor.
    let ctx = context();
    mock::enable_upload_contents();
    let stream = ctx.stream().unwrap();
    let (desc, sources, total) = make_tensor("layers.0.moe.w2_weight", 64, 1024, &[37]);
    let mut staging = ctx.allocate_pinned::<u8>(total).unwrap();
    let mut tensors = HashMap::new();
    let err = upload_device_group(
        &ctx,
        &stream,
        &mut staging,
        vec![(desc, sources)],
        &mut tensors,
    )
    .unwrap_err();
    assert!(
        matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "layers.0.moe.w2_weight"),
        "expected HashMismatch for layers.0.moe.w2_weight, got {err:?}"
    );
    assert!(tensors.is_empty());

    // Case 2: multiple corrupt ranges across two tensors; tensor 0 has a larger payload
    // and later range index than tensor 1, yet tensor 0 must deterministically win every run.
    for _ in 0..8 {
        let (desc0, sources0, total0) = make_tensor("tensor_first", 64, 1024, &[12, 48]);
        let (desc1, sources1, total1) = make_tensor("tensor_second", 16, 128, &[0, 5]);
        let mut staging = ctx.allocate_pinned::<u8>(total0 + total1).unwrap();
        let mut tensors = HashMap::new();
        let err = upload_device_group(
            &ctx,
            &stream,
            &mut staging,
            vec![(desc0, sources0), (desc1, sources1)],
            &mut tensors,
        )
        .unwrap_err();
        assert!(
            matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "tensor_first"),
            "expected deterministic earliest HashMismatch on tensor_first, got {err:?}"
        );
    }

    // Case 3: direct adjacent concurrent cancellation race — task 0 is a large (2 MiB)
    // failing range in tensor_first right next to task 1, a tiny (64 B) failing range in
    // tensor_second, so tensor_second finishes and sets `cancelled = true` while
    // tensor_first is still in flight; tensor_first must still deterministically win.
    let race_path = dir.0.join("race.bin");
    let race_len = 2 * 1024 * 1024usize;
    let race_data: Vec<u8> = (0usize..race_len)
        .map(|i| ((i.wrapping_mul(17) ^ 0xa5) & 0xff) as u8)
        .collect();
    std::fs::write(&race_path, &race_data).unwrap();
    let race_handle = std::fs::File::open(&race_path).unwrap();
    let tiny_len = 64usize;
    for _ in 0..8 {
        let first_desc = DeviceTensorDescriptor {
            name: "tensor_first".to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(race_len as u64).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: "race.bin".to_owned(),
                offset: 0,
                byte_length: race_len as u64,
                sha256: Sha256::from_bytes([0xee; 32]),
            }],
        };
        let first_sources = vec![DeviceRangeSource {
            file: &race_handle,
            path: &race_path,
            offset: 0,
            byte_length: race_len,
            is_device_only_file: true,
        }];
        let second_desc = DeviceTensorDescriptor {
            name: "tensor_second".to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(tiny_len as u64).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: "race.bin".to_owned(),
                offset: 0,
                byte_length: tiny_len as u64,
                sha256: Sha256::from_bytes([0xdd; 32]),
            }],
        };
        let second_sources = vec![DeviceRangeSource {
            file: &race_handle,
            path: &race_path,
            offset: 0,
            byte_length: tiny_len,
            is_device_only_file: true,
        }];
        let mut staging = ctx.allocate_pinned::<u8>(race_len + tiny_len).unwrap();
        let mut tensors = HashMap::new();
        let err = upload_device_group(
            &ctx,
            &stream,
            &mut staging,
            vec![(first_desc, first_sources), (second_desc, second_sources)],
            &mut tensors,
        )
        .unwrap_err();
        assert!(
            matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "tensor_first"),
            "expected tensor_first to win adjacent cancellation race, got {err:?}"
        );
        assert!(tensors.is_empty());
    }
}

#[test]
fn load_validated_with_options_matches_load_with_options_on_mock_cuda() {
    let package_bytes = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions::default();

    // Public `load_validated_with_options` (strict_shapes = true) must match
    // `load_with_options` on strict-shape checks and context activation.
    let ctx_raw = context();
    let raw_err = Layer0Executor::load_with_options(
        &ctx_raw,
        ExecutionPackage::parse(&package_bytes).unwrap(),
        &directory.0,
        &options,
    )
    .err()
    .unwrap();
    let ctx_val = context();
    let validated = ExecutionPackage::parse(&package_bytes)
        .unwrap()
        .validate_with_max_workers(2)
        .unwrap();
    let val_err =
        Layer0Executor::load_validated_with_options(&ctx_val, validated, &directory.0, &options)
            .err()
            .unwrap();
    assert_eq!(raw_err.to_string(), val_err.to_string());

    // Full mock-CUDA executor load via `load_validated_impl` must produce bit-identical
    // device uploads and identical footprint to `load_timed_impl`, with zero local
    // package_validation_seconds when pre-validated.
    let ctx_a = context();
    mock::enable_upload_contents();
    let (exec_a, timing_a) = Layer0Executor::load_timed_impl(
        &ctx_a,
        ExecutionPackage::parse(&package_bytes).unwrap(),
        &directory.0,
        false,
        &options,
    )
    .unwrap();
    let uploads_a = mock::upload_contents();
    let footprint_a = exec_a.footprint();
    let layers_a = exec_a.layers().to_vec();

    let ctx_b = context();
    mock::enable_upload_contents();
    let validated = ExecutionPackage::parse(&package_bytes)
        .unwrap()
        .validate_with_max_workers(2)
        .unwrap();
    let (exec_b, timing_b) = Layer0Executor::load_validated_impl(
        &ctx_b,
        validated,
        &directory.0,
        false,
        &options,
        0.0,
        None,
        None,
        0,
    )
    .unwrap();
    let uploads_b = mock::upload_contents();
    assert_eq!(exec_b.footprint(), footprint_a);
    assert_eq!(exec_b.layers(), layers_a.as_slice());
    assert_eq!(uploads_b, uploads_a);
    assert!(timing_a.package_validation_seconds >= 0.0);
    assert_eq!(timing_b.package_validation_seconds, 0.0);

    // `open_host_tensors_from_manifest_cached` matches `open_host_tensors_cached`.
    let pkg = range_package(1, true);
    let ple_dir = ple_directory();
    let host_opts = ExecutorOptions {
        host_dir: Some(ple_dir.0.clone()),
        ..ExecutorOptions::default()
    };
    let mut cache_bytes = VerifiedHostCache::new();
    let (opened_bytes, _) = open_host_tensors_cached(&pkg, &host_opts, &mut cache_bytes).unwrap();
    let validated_range = ExecutionPackage::parse(&pkg).unwrap().validate().unwrap();
    let mut cache_manifest = VerifiedHostCache::new();
    let (opened_manifest, _) = open_host_tensors_from_manifest_cached(
        validated_range.manifest(),
        &host_opts,
        &mut cache_manifest,
    )
    .unwrap();
    assert_eq!(cache_manifest.len(), cache_bytes.len());
    assert_eq!(cache_manifest.misses(), cache_bytes.misses());
    assert!(opened_bytes.host_tensors.is_some());
    assert!(opened_manifest.host_tensors.is_some());
}

#[test]
fn fast_startup_single_pass_matches_two_pass_and_rejects_single_flipped_byte() {
    let package_bytes = range_package(2, false);
    let directory = kernels();
    let baseline_opts = ExecutorOptions {
        layers: Some((0, 0)),
        ..ExecutorOptions::default()
    };
    let single_pass_opts = ExecutorOptions {
        layers: Some((0, 0)),
        fast_startup_single_pass: true,
        startup_hash_workers: Some(2),
        ..ExecutorOptions::default()
    };

    // 1. Valid single-pass load produces bit-identical uploaded tensors and footprint.
    let ctx_base = context();
    mock::enable_upload_contents();
    let (exec_base, _) = Layer0Executor::load_timed_impl(
        &ctx_base,
        ExecutionPackage::parse(&package_bytes).unwrap(),
        &directory.0,
        false,
        &baseline_opts,
    )
    .unwrap();
    let uploads_base = mock::upload_contents();
    let footprint_base = exec_base.footprint();

    let ctx_fast = context();
    mock::enable_upload_contents();
    let (exec_fast, _) = Layer0Executor::load_timed_impl(
        &ctx_fast,
        ExecutionPackage::parse(&package_bytes).unwrap(),
        &directory.0,
        false,
        &single_pass_opts,
    )
    .unwrap();
    let uploads_fast = mock::upload_contents();
    assert_eq!(exec_fast.footprint(), footprint_base);
    assert_eq!(uploads_fast, uploads_base);

    // 2. Flip a single byte in a SELECTED inline `.qep` tensor (layer 0): single-pass MUST reject
    //    with the exact PackageError::HashMismatch name before returning an executor.
    let parsed = ExecutionPackage::parse(&package_bytes).unwrap();
    let selected_tensor = parsed
        .manifest()
        .tensors
        .iter()
        .find(|t| t.name.starts_with("layers.0."))
        .expect("layer 0 inline tensor")
        .clone();
    let mut corrupt_selected = package_bytes.clone();
    corrupt_selected[selected_tensor.offset as usize] ^= 0x01;
    let ctx_err1 = context();
    let err1 = Layer0Executor::load_timed_impl(
        &ctx_err1,
        ExecutionPackage::parse(&corrupt_selected).unwrap(),
        &directory.0,
        false,
        &single_pass_opts,
    )
    .err()
    .expect("single-pass load must reject single flipped byte in selected inline tensor");
    assert!(
        matches!(
            err1,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == &selected_tensor.name
        ),
        "unexpected error: {err1}"
    );

    // 3. Flip a single byte in an UNSELECTED inline `.qep` tensor (layer 1 while loading layer 0):
    //    `verify_remaining_and_finalize` MUST still catch and reject it!
    let unselected_tensor = parsed
        .manifest()
        .tensors
        .iter()
        .find(|t| t.name.starts_with("layers.1."))
        .expect("layer 1 inline tensor")
        .clone();
    let mut corrupt_unselected = package_bytes.clone();
    corrupt_unselected[unselected_tensor.offset as usize + 1] ^= 0x80;
    let ctx_err2 = context();
    let err2 = Layer0Executor::load_timed_impl(
        &ctx_err2,
        ExecutionPackage::parse(&corrupt_unselected).unwrap(),
        &directory.0,
        false,
        &single_pass_opts,
    )
    .err()
    .expect("single-pass load must reject single flipped byte in unselected inline tensor");
    assert!(
        matches!(
            err2,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == &unselected_tensor.name
        ),
        "unexpected error: {err2}"
    );

    // 4. External `device_tensors` uploader with `fast_startup = true` (full-group equal-length
    //    8-wide AVX2 batching across alternating heterogeneous tensor sizes): catches a single
    //    flipped byte and preserves lowest-`(tensor_idx, range_idx)` precedence across corruptions.
    let shard_dir = Directory::new();
    let shard_path = shard_dir.0.join("weights.safetensors");
    let sizes = [4096usize, 512, 4096, 512, 4096, 512, 4096, 512];
    let mut shard_bytes = Vec::new();
    let mut descriptors = Vec::new();
    for (idx, &len) in sizes.iter().enumerate() {
        let offset = shard_bytes.len() as u64;
        let payload: Vec<u8> = (0..len)
            .map(|i| (((i * 37) ^ (idx * 19 + 5)) & 0xff) as u8)
            .collect();
        let digest = crate::execution_package::sha256(&payload);
        shard_bytes.extend_from_slice(&payload);
        descriptors.push(crate::execution_package::DeviceTensorDescriptor {
            name: format!("layers.0.het_{idx}"),
            dtype: crate::execution_package::DType::U8,
            shape: vec![std::num::NonZeroU64::new(len as u64).unwrap()],
            layout: crate::execution_package::Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![crate::execution_package::DeviceRangeDescriptor {
                file: "weights.safetensors".to_owned(),
                offset,
                byte_length: len as u64,
                sha256: digest,
            }],
        });
    }
    std::fs::write(&shard_path, &shard_bytes).unwrap();
    let host = crate::host_tensors::HostTensors::open_with_device(&[], &descriptors, &shard_dir.0)
        .unwrap();
    let ctx_dev = context();
    let stream = ctx_dev.stream().unwrap();
    let total_bytes: u64 = sizes.iter().map(|&s| s as u64).sum();
    let mut uploader = DeviceGroupUploader::new_with_options(
        &ctx_dev,
        total_bytes,
        4096,
        FAST_STARTUP_STAGED_BYTES,
        true,
        Some(2),
        false,
    )
    .unwrap();
    let mut gpu_tensors = HashMap::new();
    let group: Vec<_> = descriptors
        .iter()
        .map(|desc| {
            let (d, r) = host.device(&desc.name).unwrap();
            (d.clone(), r)
        })
        .collect();
    uploader
        .enqueue_group(&ctx_dev, &stream, group, &mut gpu_tensors)
        .unwrap();
    uploader.finish(&stream).unwrap();
    assert_eq!(gpu_tensors.len(), sizes.len());

    // Corrupt both tensor 1 (512 B, smaller size bucket) and tensor 4 (4096 B, larger size bucket):
    // full-group LPT sorting hashes 4096 B first, yet MUST still report tensor 1 (lower tensor_idx)!
    let mut corrupt_shard = shard_bytes.clone();
    corrupt_shard[descriptors[1].ranges[0].offset as usize + 7] ^= 0x01;
    corrupt_shard[descriptors[4].ranges[0].offset as usize + 3] ^= 0x01;
    std::fs::write(&shard_path, &corrupt_shard).unwrap();
    let host_corrupt =
        crate::host_tensors::HostTensors::open_with_device(&[], &descriptors, &shard_dir.0)
            .unwrap();
    let mut gpu_corrupt = HashMap::new();
    let corrupt_group: Vec<_> = descriptors
        .iter()
        .map(|desc| {
            let (d, r) = host_corrupt.device(&desc.name).unwrap();
            (d.clone(), r)
        })
        .collect();
    let dev_err = uploader
        .enqueue_group(&ctx_dev, &stream, corrupt_group, &mut gpu_corrupt)
        .unwrap_err();
    assert!(
        matches!(
            dev_err,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == "layers.0.het_1"
        ),
        "expected deterministic lowest-tensor_idx HashMismatch for layers.0.het_1, got {dev_err}"
    );
}

fn kernels_with_k8() -> Directory {
    let directory = kernels();
    let mut doc = read_manifest(&directory);
    let list = doc["kernels"].as_array_mut().unwrap();
    let find_clone = |list: &[serde_json::Value], name: &str| {
        list.iter()
            .find(|k| k["name"].as_str() == Some(name))
            .unwrap()
            .clone()
    };
    let mut add_cloned = |src_name: &str, dst_name: &str, key: &str, val: u64| {
        let mut entry = find_clone(list, src_name);
        let cubin_name = format!("{dst_name}.cubin");
        let image = format!("mock cubin for {cubin_name}");
        std::fs::write(directory.0.join(&cubin_name), &image).unwrap();
        entry["name"] = serde_json::json!(dst_name);
        entry["cubin"] = serde_json::json!(cubin_name);
        entry["ptx"] = serde_json::json!(format!("{dst_name}.ptx"));
        entry["sha256"] = serde_json::json!(digest_hex(sha256(image.as_bytes()).as_bytes()));
        entry["constexprs"][key] = serde_json::json!(val);
        if let Some(obj) = entry.as_object_mut() {
            obj.remove("variants");
        }
        list.push(entry);
    };
    add_cloned(
        "gdn_conv_history",
        "gdn_conv_history_k8",
        "SNAPSHOT_TOKENS",
        8,
    );
    add_cloned(
        "gdn_restore_conv",
        "gdn_restore_conv_k8",
        "SNAPSHOT_TOKENS",
        8,
    );
    add_cloned("ple_short_conv", "ple_short_conv_k8", "MAX_TOKENS", 8);
    add_cloned("ple_final_history", "ple_final_history_k8", "MAX_TOKENS", 8);

    let ring_hidden = find_clone(list, "gdn_conv_history")["hidden_arguments"].clone();
    let ring_image = b"mock cubin for qsa_ring_snapshot_k8.cubin";
    std::fs::write(directory.0.join("qsa_ring_snapshot_k8.cubin"), ring_image).unwrap();
    list.push(serde_json::json!({
        "name": "qsa_ring_snapshot_k8",
        "entry_symbol": "qsa_ring_snapshot_kernel",
        "arguments": [
            {"name": "qkv_ptr", "type": "*bf16"},
            {"name": "token_request_ptr", "type": "*i32"},
            {"name": "query_start_ptr", "type": "*i32"},
            {"name": "request_slot_ptr", "type": "*i32"},
            {"name": "snapshot_ptr", "type": "*bf16"}
        ],
        "hidden_arguments": ring_hidden,
        "constexprs": {"QKV_STRIDE": 13952, "K_OFFSET": 13824, "D": 128, "MAX_TOKENS": 8},
        "num_warps": 2,
        "num_stages": 2,
        "shared_memory_bytes": 0,
        "grid": "(M, 1, 1)",
        "cubin": "qsa_ring_snapshot_k8.cubin",
        "ptx": "qsa_ring_snapshot_k8.ptx",
        "sha256": digest_hex(sha256(ring_image).as_bytes())
    }));
    write_manifest(&directory, &doc);
    directory
}

fn gdn_cuda_kernels_k8() -> Directory {
    let directory = gdn_cuda_decode_pack();
    let mut doc = read_manifest(&directory);
    let list = doc["kernels"].as_array_mut().unwrap();
    let mut rec_k8 = list
        .iter()
        .find(|k| k["name"].as_str() == Some("gdn_recurrent_warp"))
        .unwrap()
        .clone();
    rec_k8["name"] = serde_json::json!("gdn_recurrent_warp_k8");
    rec_k8["entry_symbol"] = serde_json::json!("gdn_recurrent_warp_k8");
    rec_k8["constexprs"]["SEQLEN"] = serde_json::json!(8);
    rec_k8["constexprs"]["SNAPSHOT_TOKENS"] = serde_json::json!(8);
    rec_k8["constexprs"]["STRIDE_STATE_INDICES"] = serde_json::json!(8);
    list.push(rec_k8);

    let mut conv_k8 = list
        .iter()
        .find(|k| k["name"].as_str() == Some("gdn_conv_prepare_ba_cuda"))
        .unwrap()
        .clone();
    conv_k8["name"] = serde_json::json!("gdn_conv_prepare_ba_k8_cuda");
    conv_k8["entry_symbol"] = serde_json::json!("gdn_conv_prepare_ba_k8_cuda");
    conv_k8["constexprs"]["SEQLEN"] = serde_json::json!(8);
    conv_k8["constexprs"]["SNAPSHOT_TOKENS"] = serde_json::json!(8);
    conv_k8["constexprs"]["STRIDE_STATE_INDICES"] = serde_json::json!(8);
    list.push(conv_k8);

    write_manifest(&directory, &doc);
    directory
}

#[test]
fn wave_q27_qsa_decode_cuda_splits_capped_by_slim_scratch_partial_slots() {
    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let k8_gdn_cuda = gdn_cuda_kernels_k8();
    let qsa_dir = qsa_kernels();
    let prefill_pack = Directory::new();
    qsa_prefill_cuda::write_mock_pack(&prefill_pack.0);
    let hybrid_pkg = hybrid_package_through(3, true);
    let embed_dir = embedding_directory();

    let opts = ExecutorOptions {
        pipeline_payload: true,
        cuda_graph: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(k8_gdn_cuda.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        qwen_slim_scratch: true,
        qsa_decode_cuda: true,
        qsa_decode_cuda_splits: Some(QsaDecodeCudaSplits::Fixed(16)),
        qsa_prefill_cuda_kernels: Some(prefill_pack.0.clone()),
        max_context: Some(8192),
        slots: Some(16),
        max_decode_tokens: Some(8),
        ..ple_options(&hybrid_pkg, &embed_dir)
    };
    let mut exec = load_with(&ctx, &hybrid_pkg, &k8_layer0, &opts).unwrap();
    let partial_slots = exec.qsa.as_ref().expect("QSA scratch").partial_slots;
    assert_eq!(
        partial_slots, 1280,
        "slim scratch with 16 slots x 8 tokens must keep partial_slots = 1280 (0 B extra VRAM)"
    );

    let reqs: Vec<Request> = (0..16)
        .map(|_| {
            let r = exec.acquire().unwrap();
            exec.initialize_fresh(r).unwrap();
            exec.slots[r.slot_index()].position = 4096;
            exec.slots[r.slot_index()].qsa_ring_max_written = 4096;
            r
        })
        .collect();

    // 1) m = 128 (16 slots x 8 tokens) with --qsa-decode-cuda-splits 16:
    //    must cap splits to 1280 / 128 = 10 in BOTH graph_key and launch_qsa.
    let batch_128: Vec<DecodeRequest> = reqs.iter().map(|&r| decode(r, 8)).collect();
    exec.qsa.as_mut().unwrap().max_position = 4096 + 8;
    let staged_128 = StagedStep {
        tokens: 128,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: false,
        qsa_extended_ring: true,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        gdn_skip_conv_snapshot: false,
    };
    let key_128 = exec
        .graph_key(&batch_128, staged_128)
        .expect("graph key for m=128");
    assert!(key_128.qsa_decode_cuda);
    assert_eq!(key_128.qsa_splits, 10);
    assert!(
        128 * key_128.qsa_splits as usize <= partial_slots,
        "graph_key m*splits={} must fit partial_slots={partial_slots}",
        128 * key_128.qsa_splits as usize
    );

    mock::clear_launches();
    let (_, timing_128) = exec.step_generation_timed(&batch_128).unwrap();
    assert!(!timing_128.graph.replay);
    let launches_128 = mock::launches();
    let split_128 = launches_128
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("m=128 decode must launch qsa_prefill_attn_split_cuda");
    let merge_128 = launches_128
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_merge_cuda")
        .expect("m=128 decode must launch qsa_prefill_attn_merge_cuda");
    assert_eq!(split_128.grid, [128, 10, 2]);
    assert_eq!(split_128.arguments[11], 10);
    assert_eq!(merge_128.grid, [128, 6, 1]);
    assert_eq!(merge_128.arguments[4], 10);
    assert_eq!(
        key_128.qsa_splits, split_128.grid[1],
        "graph_key and launch_qsa splits must match"
    );
    assert!(128 * split_128.grid[1] as usize <= partial_slots);
    let commits_128: Vec<(Request, usize)> = reqs.iter().map(|&r| (r, 7)).collect();
    exec.commit_many(&commits_128).unwrap();

    // 2) m = 80 (16 slots x 5 tokens): 80 * 16 = 1280 <= partial_slots, so 16 stays uncapped.
    let batch_80: Vec<DecodeRequest> = reqs.iter().map(|&r| decode(r, 5)).collect();
    exec.qsa.as_mut().unwrap().max_position = 4096 + 16;
    let staged_80 = StagedStep {
        tokens: 80,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: true,
        qsa_uniform_five: true,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        gdn_skip_conv_snapshot: false,
    };
    let key_80 = exec
        .graph_key(&batch_80, staged_80)
        .expect("graph key for m=80");
    assert_eq!(key_80.qsa_splits, 16);
    assert!(80 * key_80.qsa_splits as usize <= partial_slots);

    mock::clear_launches();
    exec.step_generation_timed(&batch_80).unwrap();
    let launches_80 = mock::launches();
    let split_80 = launches_80
        .iter()
        .find(|l| l.name == "qsa_prefill_attn_split_cuda")
        .expect("m=80 decode must launch qsa_prefill_attn_split_cuda");
    assert_eq!(split_80.grid, [80, 16, 2]);
    assert_eq!(split_80.arguments[11], 16);
    let commits_80: Vec<(Request, usize)> = reqs.iter().map(|&r| (r, 4)).collect();
    exec.commit_many(&commits_80).unwrap();
    for r in reqs {
        exec.release(r).unwrap();
    }
}

/// Finding #11: releasing a slot clears its output metadata and bumps generation,
/// so a recycled slot with zero steps never returns the previous request's
/// `DeviceMultiRows` handle.
#[test]
fn recycled_slot_does_not_return_stale_device_multi_rows() {
    let ctx = context();
    let package = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let req_a = executor.acquire().unwrap();
    executor.initialize_fresh(req_a).unwrap();
    let slot_index = req_a.slot_index();
    let decode = |request, tokens| DecodeRequest {
        request,
        tokens_bf16: vec![0u16; tokens * HC_WIDTH],
        token_ids: vec![1; tokens],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    executor
        .step_generation_keep_multi(&[decode(req_a, 3)], false)
        .unwrap();
    let rows_a = executor.device_multi_rows(req_a).unwrap();
    assert_eq!(rows_a.rows(), 3);
    executor.commit(req_a, 2).unwrap();
    executor.release(req_a).unwrap();

    // Acquire recycles slot 0 with bumped generation; before taking any step,
    // `device_multi_rows(req_b)` must fail rather than returning `req_a`'s handle.
    let req_b = executor.acquire().unwrap();
    assert_eq!(req_b.slot_index(), slot_index);
    assert_ne!(req_b, req_a);
    assert!(
        matches!(
            executor.device_multi_rows(req_b),
            Err(ExecutorError::InvalidBatch(_))
        ),
        "recycled slot before any step must not return stale device_multi_rows"
    );

    // After B takes its own 2-row step, `device_multi_rows(req_b)` succeeds with 2 rows.
    executor
        .step_generation_keep_multi(&[decode(req_b, 2)], false)
        .unwrap();
    let rows_b = executor.device_multi_rows(req_b).unwrap();
    assert_eq!(rows_b.rows(), 2);
    executor.commit(req_b, 1).unwrap();

    // Forking B into a free slot also starts with no step outputs for the fork.
    let req_c = executor.fork(req_b).unwrap();
    assert!(
        matches!(
            executor.device_multi_rows(req_c),
            Err(ExecutorError::InvalidBatch(_))
        ),
        "forked slot before any step must not expose stale device_multi_rows"
    );
    executor.release(req_c).unwrap();
    executor.release(req_b).unwrap();
}

/// Finding #21: fresh admission zeroes only the committed recurrent row (row 0,
/// `RECURRENT_STATE_ELEMENTS` = 3 MiB/layer instead of 15 MiB/layer) across all
/// GDN layers + PLE behind a single stream sync, and reused slots remain sound
/// through commit, partial-accept rollback, and aborted steps.
#[test]
fn fresh_admission_zeroes_only_committed_recurrent_row_with_single_sync_and_reused_slot_rollback() {
    let ctx = context();
    // Layers 0..=2 are 3 GDN layers (layer 1 has PLE) with 0 QSA layers, isolating
    // `initialize_states` copies and synchronization cleanly.
    let package = hybrid_package_through(2, true);
    let directory = kernels();
    let embed_dir = embedding_directory();
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            slots: Some(4),
            ..ple_options(&package, &embed_dir)
        },
    )
    .unwrap();
    executor.initialize_states = true;
    let gdn_layers = executor.states.iter().filter_map(LayerPools::gdn).count();
    assert_eq!(gdn_layers, 3);
    assert!(executor.ple.is_some());
    assert!(executor.qsa.is_none());

    let conv_bytes = CONV_DIM * 7 * size_of::<u16>();
    let recurrent_row_bytes = RECURRENT_STATE_ELEMENTS * size_of::<f32>();
    let ple_bytes = PLE_STATE_ELEMENTS * size_of::<u16>();

    let check_acquire_copies = |executor: &Layer0Executor<'_>, slot_idx: usize| {
        let copies = mock::device_copies();
        // 3 GDN layers * 2 copies (conv + 1 recurrent row) + 1 PLE copy = 7 D2D copies.
        assert_eq!(copies.len(), gdn_layers * 2 + 1);
        let mut recurrent_copies = 0usize;
        let mut conv_copies = 0usize;
        let mut ple_copies = 0usize;
        for (layer_idx, pool) in executor
            .states
            .iter()
            .filter_map(LayerPools::gdn)
            .enumerate()
        {
            let conv_dst =
                pool.conv.raw_address() + ((slot_idx + 1) * CONV_DIM * 7 * size_of::<u16>()) as u64;
            let rec_dst = pool.recurrent.raw_address()
                + ((1 + slot_idx * executor.recurrent_slot_stride)
                    * RECURRENT_STATE_ELEMENTS
                    * size_of::<f32>()) as u64;
            let matching_conv: Vec<_> = copies
                .iter()
                .filter(|c| c.destination == conv_dst)
                .collect();
            assert_eq!(matching_conv.len(), 1, "layer {layer_idx} conv copy");
            assert_eq!(matching_conv[0].bytes, conv_bytes);
            conv_copies += 1;

            let matching_rec: Vec<_> = copies.iter().filter(|c| c.destination == rec_dst).collect();
            assert_eq!(
                matching_rec.len(),
                1,
                "layer {layer_idx} recurrent row-0 copy"
            );
            assert_eq!(
                matching_rec[0].bytes, recurrent_row_bytes,
                "fresh admission must copy only 1 recurrent row (3 MiB), not 5 rows (15 MiB)"
            );
            recurrent_copies += 1;
        }
        let ple = executor.ple.as_ref().unwrap();
        let ple_dst = ple.state.raw_address()
            + ((slot_idx + 1) * PLE_STATE_ELEMENTS * size_of::<u16>()) as u64;
        for copy in copies.iter().filter(|c| c.destination == ple_dst) {
            assert_eq!(copy.bytes, ple_bytes);
            ple_copies += 1;
        }
        assert_eq!(conv_copies, gdn_layers);
        assert_eq!(recurrent_copies, gdn_layers);
        assert_eq!(ple_copies, 1);

        let syncs = mock::calls()
            .into_iter()
            .filter(|op| *op == Operation::EventSynchronize)
            .count();
        assert_eq!(
            syncs, 1,
            "fresh admission must group all GDN + PLE resets behind a single stream sync"
        );
    };

    // 1) Fresh admission on slot 0: 1 recurrent row per layer + 1 total sync.
    mock::clear_device_copies();
    mock::clear_calls();
    let req_a = executor.acquire().unwrap();
    assert_eq!(req_a.slot_index(), 0);
    check_acquire_copies(&executor, 0);
    executor.initialize_fresh(req_a).unwrap();

    let decode = |request, tokens| DecodeRequest {
        request,
        tokens_bf16: Vec::new(),
        token_ids: vec![1; tokens],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    // Dirty all 5 recurrent snapshot rows on slot 0 and commit row 3 (`recurrent_index = 3`).
    executor.step_generation_timed(&[decode(req_a, 5)]).unwrap();
    executor.commit(req_a, 3).unwrap();
    assert_eq!(executor.slots[0].recurrent_index, 3);
    executor.release(req_a).unwrap();

    // 2) Reused slot 0: acquire zeroes only row 0 with 1 sync and resets `recurrent_index = 0`.
    mock::clear_device_copies();
    mock::clear_calls();
    let req_b = executor.acquire().unwrap();
    assert_eq!(req_b.slot_index(), 0);
    check_acquire_copies(&executor, 0);
    executor.initialize_fresh(req_b).unwrap();
    assert_eq!(executor.slots[0].recurrent_index, 0);

    // First step on reused slot reads row 0 (`recurrent_accepted == 1`) and writes rows 0..3.
    executor.step_generation_timed(&[decode(req_b, 3)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        1
    );
    assert_eq!(
        &executor.staging.recurrent_indices.as_slice().unwrap()[..5],
        &[1, 2, 3, 4, 5]
    );
    executor.commit(req_b, 2).unwrap();
    assert_eq!(executor.slots[0].recurrent_index, 2);

    // Verify step reads row 2 (`recurrent_accepted == 3`) then partial-accept rolls back to row 0.
    executor.step_generation_timed(&[decode(req_b, 5)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        3
    );
    executor.commit(req_b, 0).unwrap();
    assert_eq!(executor.slots[0].recurrent_index, 0);

    // Next step reads rolled-back row 0 (`recurrent_accepted == 1`).
    executor.step_generation_timed(&[decode(req_b, 2)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        1
    );
    executor.commit(req_b, 1).unwrap();
    assert_eq!(executor.slots[0].recurrent_index, 1);

    // Transient step failure aborts cleanly without corrupting committed `recurrent_index = 1`.
    mock::fail_once(Operation::LaunchKernel);
    assert!(executor.step_generation_timed(&[decode(req_b, 2)]).is_err());
    assert!(!executor.slots[0].is_pending());
    assert_eq!(executor.slots[0].recurrent_index, 1);
    executor.step_generation_timed(&[decode(req_b, 2)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        2
    );
    executor.commit(req_b, 0).unwrap();
    executor.release(req_b).unwrap();
}

#[test]
fn gdn_delta_replay_slot_lifecycle_ping_pong_fork_multi_prefill_and_reference_rejection() {
    let package = tiny_package();
    let directory = kernels();
    let gdn_dir = Directory::new();
    super::gdn_cuda::write_mock_pack_with_delta_replay(&gdn_dir.0);
    let ctx = context();
    let mut exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            slots: Some(4),
            pipeline_payload: true,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_delta_replay: true,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .expect("load executor with --gdn-delta-replay");

    let decode = |req: Request, tokens: usize| DecodeRequest {
        request: req,
        tokens_bf16: vec![0u16; tokens * HC_WIDTH],
        token_ids: vec![1i64; tokens],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };

    let req0 = exec.acquire().unwrap();
    exec.initialize_fresh(req0).unwrap();

    // 1. M2: Reference / capture / bench_step paths are rejected when --gdn-delta-replay is on.
    let err_step = exec.step(&[decode(req0, 1)]).unwrap_err();
    assert!(
        matches!(err_step, ExecutorError::InvalidBatch(_)),
        "step() must reject --gdn-delta-replay, got {err_step:?}"
    );
    let err_timed = exec.step_timed(&[decode(req0, 1)]).unwrap_err();
    assert!(
        matches!(err_timed, ExecutorError::InvalidBatch(_)),
        "step_timed() must reject --gdn-delta-replay, got {err_timed:?}"
    );
    let err_bench = exec.bench_step(&[decode(req0, 1)]).unwrap_err();
    assert!(
        matches!(err_bench, ExecutorError::InvalidBatch(_)),
        "bench_step() must reject --gdn-delta-replay, got {err_bench:?}"
    );

    // 2. Round 1 decode (M=5 chain, fresh slot 0 -> ping row 1, write bank 0, prev_acc=0).
    mock::clear_launches();
    let _ = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
    let r1_launches = mock::launches();
    assert!(
        r1_launches
            .iter()
            .any(|l| l.name == gdn_cuda::DELTA_REPLAY_K8_KERNEL),
        "round 1 must launch gdn_recurrent_delta_replay_k8"
    );
    {
        let GdnDeltaReplayScratch::Legacy(scratch) =
            exec.gdn_delta_replay_scratch.as_ref().unwrap()
        else {
            panic!("expected legacy metadata staging");
        };
        assert_eq!(scratch.host_slot_ids.as_slice().unwrap()[0], 0);
        assert_eq!(scratch.host_base_rows.as_slice().unwrap()[0], 1);
        assert_eq!(scratch.host_dst_rows.as_slice().unwrap()[0], 1);
        let meta = scratch.host_meta_packed.as_slice().unwrap()[0];
        assert_eq!(meta & 0xF, 0, "round 1 prev_acc must be 0");
        assert_eq!((meta >> 5) & 1, 0, "round 1 write_bank must be 0");
    }
    // Commit 3 tokens (accepted=2 -> path [0, 1, 2]): pending replay base=1 -> dst=2, read_bank=0.
    exec.commit(req0, 2).unwrap();
    {
        let slot0 = &exec.slots[req0.slot_index()];
        let pending = slot0
            .delta_pending
            .expect("commit must stage delta_pending");
        assert_eq!(pending.base_row, 1);
        assert_eq!(pending.dst_row, 2);
        assert_eq!(pending.read_bank, 0);
        assert_eq!(pending.accepted_len, 3);
        assert_eq!(pending.path_packed, 0x0000_0210);
        assert_eq!(slot0.delta_write_bank, 1);
        assert_eq!(slot0.recurrent_index, 1);
    }

    // 3. Round 2 decode (M=5 chain -> replays bank 0 [0,1,2] base=1->dst=2, writes bank 1).
    let _ = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
    {
        let GdnDeltaReplayScratch::Legacy(scratch) =
            exec.gdn_delta_replay_scratch.as_ref().unwrap()
        else {
            panic!("expected legacy metadata staging");
        };
        assert_eq!(scratch.host_base_rows.as_slice().unwrap()[0], 1);
        assert_eq!(scratch.host_dst_rows.as_slice().unwrap()[0], 2);
        let meta = scratch.host_meta_packed.as_slice().unwrap()[0];
        assert_eq!(meta & 0xF, 3, "round 2 prev_acc must be 3");
        assert_eq!((meta >> 4) & 1, 0, "round 2 read_bank must be 0");
        assert_eq!((meta >> 5) & 1, 1, "round 2 write_bank must be 1");
        assert_eq!((meta >> 32) as u32, 0x0000_0210);
    }
    // Commit 2 tokens (accepted=1 -> path [0, 1]): ping-pong flips back base=2 -> dst=1, read_bank=1.
    exec.commit(req0, 1).unwrap();
    {
        let slot0 = &exec.slots[req0.slot_index()];
        let pending = slot0
            .delta_pending
            .expect("round 2 commit must stage delta_pending");
        assert_eq!(pending.base_row, 2);
        assert_eq!(pending.dst_row, 1);
        assert_eq!(pending.read_bank, 1);
        assert_eq!(pending.accepted_len, 2);
        assert_eq!(pending.path_packed, 0x0000_0010);
        assert_eq!(slot0.delta_write_bank, 0);
        assert_eq!(slot0.recurrent_index, 0);
    }

    // 4. M1 Scenario A: fork(req0) flushes pending delta and synchronizes pinned scratch so the
    //    immediately following decode step on [req0, req1] never hits HostInFlight.
    mock::clear_launches();
    let req1 = exec.fork(req0).unwrap();
    let fork_launches = mock::launches();
    assert!(
        fork_launches
            .iter()
            .any(|l| l.name == gdn_cuda::FLUSH_DELTA_REPLAY_KERNEL),
        "fork() must flush pending delta replay into active ping/pong row"
    );
    assert!(exec.slots[req0.slot_index()].delta_pending.is_none());
    assert!(exec.slots[req1.slot_index()].delta_pending.is_none());

    // Decode BOTH req0 and req1 cleanly right after fork(), then commit both so both hold pending deltas.
    let _ = exec
        .bench_step_generation(&[decode(req0, 3), decode(req1, 3)])
        .unwrap();
    exec.commit(req0, 1).unwrap();
    exec.commit(req1, 0).unwrap();
    assert!(exec.slots[req0.slot_index()].delta_pending.is_some());
    assert!(exec.slots[req1.slot_index()].delta_pending.is_some());

    // 5. M1 Scenario B: multi-slot prefill continuation flushes BOTH pending slots sequentially
    //    without HostInFlight and clears both pending deltas (while prepare_generation_staging
    //    issues zero CUDA launches).
    mock::clear_launches();
    let prefill_batch = [decode(req0, 4), decode(req1, 4)];
    let prepared = exec
        .prepare_generation_staging(&prefill_batch, StepKind::GenerationPrefill)
        .unwrap();
    assert!(
        mock::launches().is_empty(),
        "prepare_generation_staging must remain strictly pure-host with zero CUDA launches"
    );
    let _ = exec
        .step_generation_prefill_prepared(&prefill_batch, prepared)
        .unwrap();
    let prefill_flushes = mock::launches()
        .into_iter()
        .filter(|l| l.name == gdn_cuda::FLUSH_DELTA_REPLAY_KERNEL)
        .count();
    assert_eq!(
        prefill_flushes, 2,
        "2-slot prefill with 2 pending delta slots must flush both slots"
    );
    assert!(exec.slots[req0.slot_index()].delta_pending.is_none());
    assert!(exec.slots[req1.slot_index()].delta_pending.is_none());
    exec.commit(req0, 3).unwrap();
    exec.commit(req1, 3).unwrap();
    exec.release(req0).unwrap();
    exec.release(req1).unwrap();
}

#[test]
fn w2_packed_lookahead_upload_matches_legacy_rows_and_fences_reuse() {
    let ctx = context();
    let kernels = kernels();
    let qsa = qsa_kernels();
    let host = embedding_directory();
    let package = hybrid_package_through(3, true);
    let router = mock_pack(router_cuda::write_mock_pack);
    let mut manifest = read_manifest(&router);
    let opts = hybrid_options(&package, &host, &qsa);
    let packed_options = ExecutorOptions {
        fast_packed_lookahead: true,
        router_cuda_kernels: Some(router.0.clone()),
        ..opts.clone()
    };
    let missing = load_with(&ctx, &package, &kernels, &packed_options)
        .err()
        .unwrap();
    assert!(missing.to_string().contains("--fast-packed-lookahead"));
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let digest = entries[0]["sha256"].clone();
    entries.push(serde_json::json!({
        "name": router_cuda::EMBED_BROADCAST_PLE_FP8_LUT_KERNEL,
        "entry_symbol": router_cuda::EMBED_BROADCAST_PLE_FP8_LUT_KERNEL,
        "arguments": [
            {"name": "embed_1x", "type": "*bf16"}, {"name": "streams_out", "type": "*bf16"},
            {"name": "ple_fp8", "type": "*u8"}, {"name": "ple_lut", "type": "*u16"},
            {"name": "ple_out", "type": "*bf16"}, {"name": "tokens", "type": "i32"},
        ],
        "hidden_arguments": [],
        "constexprs": {"H": 2560, "HC_STREAMS": 4, "PLE_EMBED": 2560},
        "num_warps": 2,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(M, 5, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    write_manifest(&router, &manifest);
    let mut legacy = load_with(&ctx, &package, &kernels, &opts).unwrap();
    let mut packed = load_with(&ctx, &package, &kernels, &packed_options).unwrap();
    let gpu_stage = ExecutorOptions {
        moe_zero_copy_overlap: true,
        fast_ple_stage: true,
        fast_gpu_embed_ple_upload: true,
        fast_packed_lookahead: false,
        ..packed_options
    };
    let existing_lut = load_with(&ctx, &package, &kernels, &gpu_stage).unwrap();
    let shared_lut = load_with(
        &ctx,
        &package,
        &kernels,
        &ExecutorOptions {
            fast_packed_lookahead: true,
            ..gpu_stage
        },
    )
    .unwrap();
    assert_eq!(existing_lut.footprint(), shared_lut.footprint());
    let mut expected = legacy.footprint().clone();
    expected.ple_state += 256 * size_of::<u16>();
    assert_eq!(packed.footprint(), &expected);
    let old_request = legacy.acquire().unwrap();
    let new_request = packed.acquire().unwrap();
    legacy.initialize_fresh(old_request).unwrap();
    packed.initialize_fresh(new_request).unwrap();
    let ids = [1, 3, 2, 7, 5, 4, 3, 1];
    let kind = StepKind::GenerationPrefill;
    let hint = legacy
        .prepare_ple_and_embed_lookahead(old_request, &ids, 0, None, kind)
        .unwrap()
        .unwrap();
    let expected_embed = hint.embed_bf16;
    let expected_ple = hint.ple_bf16.unwrap();
    let first = packed
        .prepare_ple_and_embed_lookahead(new_request, &ids, 0, None, kind)
        .unwrap()
        .unwrap();
    let first_key = first.packed.unwrap();
    let batch = [decode_ids(new_request, &ids)];
    let (prepared, hit) = packed
        .prepare_generation_staging_with_lookahead(&batch, kind, Some(first))
        .unwrap();
    assert!(hit);
    packed.step_kind.set(kind);
    mock::enable_upload_contents();
    mock::clear_uploads();
    mock::clear_launches();
    packed.upload_prepared_staging(prepared, &batch).unwrap();
    assert!(
        mock::launches()
            .iter()
            .any(|launch| launch.name == router_cuda::EMBED_BROADCAST_PLE_FP8_LUT_KERNEL)
    );
    let all = mock::upload_contents();
    let payload = all
        .iter()
        .find(|content| content.len() == ids.len() * (2 * HIDDEN_SIZE + PLE_EMBED))
        .unwrap();
    let split = ids.len() * HIDDEN_SIZE * 2;
    assert_eq!(
        payload[..split]
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect::<Vec<_>>(),
        expected_embed
    );
    let mut decoded_ple = vec![0; ids.len() * PLE_EMBED];
    packed
        .ple
        .as_ref()
        .unwrap()
        .host
        .dequantize(&payload[split..], &mut decoded_ple);
    assert_eq!(decoded_ple, expected_ple);
    assert!(
        all.iter()
            .all(|content| content.len() != ids.len() * HC_WIDTH * 2)
    );

    let second = packed
        .prepare_ple_and_embed_lookahead(new_request, &[2, 4], 0, None, kind)
        .unwrap()
        .unwrap()
        .packed
        .unwrap();
    assert_ne!(first_key.slot, second.slot);
    {
        let buffers = packed.packed_lookahead.as_ref().unwrap().borrow();
        assert_eq!(
            buffers.buffers[first_key.slot].as_slice().err(),
            Some(CudaError::HostInFlight)
        );
        packed
            .stream
            .copy_from_host_prefix_async(
                &buffers.buffers[second.slot],
                &packed.scratch.normed,
                packed_embed_ple_len(2, true),
            )
            .unwrap();
    }
    assert!(
        packed
            .prepare_ple_and_embed_lookahead(new_request, &[6], 0, None, kind)
            .unwrap()
            .is_none()
    );
    packed.stream.synchronize().unwrap();
    let third = packed
        .prepare_ple_and_embed_lookahead(new_request, &[6], 0, None, kind)
        .unwrap()
        .unwrap()
        .packed
        .unwrap();
    assert_eq!(first_key.slot, third.slot);
    assert_ne!(first_key.generation, third.generation);
}

#[test]
fn w2_gdn_delta_metadata_upload_preserves_pointer_offsets_and_values() {
    let ctx = context();
    let stream = ctx.stream().unwrap();
    let mut metadata = GdnDeltaReplayScratch::new(&ctx, true).unwrap();
    let inputs = [
        ([7, 31, 42], 0x0000_0210_0000_0023),
        ([2, -1, 49], 0x0000_0010_0000_0012),
        ([0, 1, 2], 0x0123_4567_89ab_cdef),
    ];
    for (row, ([slot, base, dst], bits)) in inputs.into_iter().enumerate() {
        metadata.stage(row, slot, base, dst, bits).unwrap();
    }
    let GdnDeltaReplayScratch::Packed { device, .. } = &metadata else {
        panic!()
    };
    let start = device.address();
    mock::enable_upload_contents();
    mock::clear_uploads();
    metadata.upload(&stream, inputs.len()).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(mock::uploads().len(), 1);
    assert_eq!(mock::uploads()[0].destination, start);
    let data = &mock::upload_contents()[0];
    for (row, (indices, bits)) in inputs.into_iter().enumerate() {
        for (array, index) in indices.into_iter().enumerate() {
            let offset = array * MAX_REQUESTS * size_of::<i32>() + row * size_of::<i32>();
            assert_eq!(data[offset..offset + 4], index.to_le_bytes());
        }
        let offset = 3 * MAX_REQUESTS * size_of::<i32>() + row * size_of::<u64>();
        assert_eq!(offset % align_of::<u64>(), 0);
        assert_eq!(data[offset..offset + 8], bits.to_le_bytes());
    }
    assert_eq!(data.len(), 3 * MAX_REQUESTS * 4 + inputs.len() * 8);
}

#[test]
fn ple_decode_cuda_separates_prompt_and_decode_graph_keys() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let host = ple_directory();
    let router = mock_pack(router_cuda::write_mock_pack_v18);
    let base = ExecutorOptions {
        cuda_graph: true,
        moe_zero_copy_overlap: true,
        router_cuda_kernels: Some(router.0.clone()),
        ..ple_options(&package, &host)
    };
    let baseline = load_with(&ctx, &package, &directory, &base).unwrap();
    let options = ExecutorOptions {
        ple_decode_cuda: true,
        ..base
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.footprint(), baseline.footprint());
    let legacy_router = mock_pack(router_cuda::write_mock_pack);
    let error = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            router_cuda_kernels: Some(legacy_router.0.clone()),
            ..options
        },
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("--ple-decode-cuda"));
    let request = executor.acquire().unwrap();
    let batch = [decode_ids(request, &[10])];
    let staged = StagedStep {
        tokens: 1,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: false,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        gdn_skip_conv_snapshot: false,
    };
    executor.step_kind.set(StepKind::GenerationPrompt);
    let prompt_key = executor.graph_key(&batch, staged).unwrap();
    assert!(!prompt_key.ple_decode_cuda);
    executor.step_kind.set(StepKind::GenerationDecode);
    let decode_key = executor.graph_key(&batch, staged).unwrap();
    assert!(decode_key.ple_decode_cuda);
    assert_ne!(prompt_key, decode_key);

    let ple = executor.ple.as_ref().unwrap();
    for (kind, gate, conv) in [
        (
            StepKind::GenerationPrompt,
            "ple_gate_kernel",
            "ple_short_conv_kernel",
        ),
        (
            StepKind::GenerationDecode,
            router_cuda::PLE_GATE_KERNEL,
            router_cuda::PLE_SHORT_CONV_DECODE_KERNEL,
        ),
    ] {
        mock::clear_launches();
        executor.step_kind.set(kind);
        executor.launch_ple(ple, 1, 1, 1).unwrap();
        let launches = mock::launches();
        assert!(launches.iter().any(|l| l.name == gate));
        assert!(launches.iter().any(|l| l.name == conv));
    }
}

mod parallel_qsa;
mod sampling;
mod slots;
fn dense_gemm_entry(
    m: u32,
    k: u32,
    n: u32,
    threads: u32,
    stages: u32,
    shared: u32,
    split_k: bool,
) -> Value {
    let gemm_arguments = serde_json::json!([
        {"name":"A","type":"*bf16"}, {"name":"B","type":"*u8"},
        {"name":"C","type":"*bf16"}, {"name":"C_tmp","type":"*fp32"},
        {"name":"b_bias","type":"*bf16"}, {"name":"a_scales","type":"*fp32"},
        {"name":"scales","type":"*bf16"}, {"name":"global_scale","type":"*fp32"},
        {"name":"zp","type":"*u8"}, {"name":"prob_m","type":"i32"},
        {"name":"prob_n","type":"i32"}, {"name":"prob_k","type":"i32"},
        {"name":"lda","type":"i32"}, {"name":"locks","type":"*i32"},
        {"name":"has_bias","type":"i32"}, {"name":"use_atomic_add","type":"i32"},
        {"name":"use_fp32_reduce","type":"i32"}, {"name":"max_shared_mem","type":"i32"}
    ]);
    let mut name = format!("marlin_dense_u8_m{m}_k{k}_n{n}_t{threads}");
    if stages == 3 {
        name.push_str("_s3");
    }
    if split_k {
        name.push_str("_sk4");
    }
    json!({
        "name": name, "entry_symbol": name, "arguments": gemm_arguments,
        "hidden_arguments": [], "constexprs": {
            "M_BLOCK_8": u32::from(m == 8), "M_BLOCKS": m.div_ceil(16),
            "THREAD_K": k, "THREAD_N": n, "THREADS": threads, "STAGES": stages, "PER_CHANNEL": 1
        },
        "num_warps": threads / 32, "num_stages": stages,
        "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
        "cubin": "marlin_dense.cubin", "sha256": sha256(b"marlin dense mock cubin").hex()
    })
}

pub(super) fn marlin_dense_kernels() -> Directory {
    let directory = Directory::new();
    let mut entries: Vec<_> = [
        (8, 128, 128, 256, 82_944),
        (8, 64, 128, 128, 41_984),
        (8, 128, 64, 128, 49_664),
        (16, 128, 128, 256, 82_944),
        (16, 64, 128, 128, 41_984),
        (16, 128, 64, 128, 49_664),
        (32, 64, 256, 256, 83_968),
        (32, 64, 128, 128, 50_176),
        (32, 128, 64, 128, 66_048),
        (48, 64, 256, 256, 92_160),
        (48, 64, 128, 128, 58_368),
        (48, 128, 64, 128, 82_432),
        (64, 64, 256, 256, 100_352),
        (64, 64, 128, 128, 66_560),
        (64, 128, 64, 128, 98_816),
    ]
    .into_iter()
    .map(|(m, k, n, threads, shared)| dense_gemm_entry(m, k, n, threads, 4, shared, false))
    .collect();
    let repack_digest = digest_hex(sha256(b"dense repack mock cubin").as_bytes());
    for (name, arguments, warps, shared) in [
        (
            "marlin_dense_pack_u8",
            serde_json::json!([
                {"name":"input","type":"*i8"}, {"name":"output","type":"*u32"},
                {"name":"size_n","type":"i32"}, {"name":"size_k","type":"i32"},
                {"name":"size_n_padded","type":"i32"}
            ]),
            8,
            0,
        ),
        (
            "marlin_dense_repack_u8",
            serde_json::json!([
                {"name":"input","type":"*u32"}, {"name":"output","type":"*u32"},
                {"name":"size_k","type":"i32"}, {"name":"size_n","type":"i32"}
            ]),
            8,
            8192,
        ),
        (
            "marlin_dense_permute_scales",
            serde_json::json!([
                {"name":"input","type":"*fp32"}, {"name":"output","type":"*bf16"},
                {"name":"size_n","type":"i32"}, {"name":"size_n_padded","type":"i32"}
            ]),
            8,
            0,
        ),
        (
            "marlin_zero_i32",
            serde_json::json!([
                {"name":"values","type":"*i32"}, {"name":"count","type":"i32"}
            ]),
            4,
            0,
        ),
    ] {
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": arguments,
            "hidden_arguments": [], "constexprs": {}, "num_warps": warps,
            "num_stages": 4, "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "repack.cubin", "sha256": repack_digest.clone()
        }));
    }
    std::fs::write(
        directory.0.join("marlin_dense.cubin"),
        b"marlin dense mock cubin",
    )
    .unwrap();
    std::fs::write(directory.0.join("repack.cubin"), b"dense repack mock cubin").unwrap();
    write_manifest(&directory, &cuda_manifest(entries));
    directory
}

fn extend_dense_pack(
    directory: Directory,
    entries: impl IntoIterator<Item = Value>,
    expected_count: usize,
) -> Directory {
    let mut manifest = read_manifest(&directory);
    let kernels = manifest["kernels"].as_array_mut().unwrap();
    kernels.extend(entries);
    assert_eq!(kernels.len(), expected_count);
    write_manifest(&directory, &manifest);
    directory
}

pub(super) fn marlin_dense_kernels_with_fast_decode() -> Directory {
    let variants = [
        (64, 128, 31_488),
        (64, 64, 18_816),
        (64, 256, 56_832),
        (128, 64, 37_248),
    ];
    extend_dense_pack(
        marlin_dense_kernels_with_quantizer(),
        variants.map(|(k, n, shared)| dense_gemm_entry(8, k, n, 128, 3, shared, false)),
        24,
    )
}

pub(super) fn marlin_dense_kernels_with_n32_decode() -> Directory {
    let variants = [(8, 24_768), (16, 24_768), (32, 37_056)];
    extend_dense_pack(
        marlin_dense_kernels_with_fast_decode(),
        variants.map(|(m, shared)| dense_gemm_entry(m, 128, 32, 128, 3, shared, false)),
        27,
    )
}

pub(super) fn marlin_dense_kernels_with_sk4_decode() -> Directory {
    extend_dense_pack(
        marlin_dense_kernels_with_n32_decode(),
        [dense_gemm_entry(8, 128, 64, 128, 3, 37_248, true)],
        28,
    )
}

pub(super) fn marlin_dense_kernels_with_p1() -> Directory {
    let variants = [
        (16, 64, 128, 31_488, false),
        (32, 64, 128, 37_632, false),
        (48, 64, 128, 43_776, false),
        (16, 128, 64, 37_248, true),
        (32, 128, 64, 49_536, true),
        (48, 128, 64, 61_824, true),
    ];
    let entries = variants
        .map(|(m, k, n, shared, split_k)| dense_gemm_entry(m, k, n, 128, 3, shared, split_k));
    let dequant = json!({
        "name": marlin_dense::DEQUANT_BF16,
        "entry_symbol": marlin_dense::DEQUANT_BF16,
        "arguments": [
            {"name": "b_q_weight", "type": "*u8"},
            {"name": "scales", "type": "*bf16"},
            {"name": "output", "type": "*bf16"},
            {"name": "size_n", "type": "i32"},
            {"name": "size_k", "type": "i32"},
            {"name": "size_n_padded", "type": "i32"}
        ],
        "hidden_arguments": [],
        "constexprs": {},
        "num_warps": 4,
        "num_stages": 4,
        "shared_memory_bytes": 0,
        "grid": "(1, 1, 1)",
        "cubin": "repack.cubin",
        "sha256": sha256(b"dense repack mock cubin").hex()
    });
    extend_dense_pack(
        marlin_dense_kernels_with_sk4_decode(),
        entries.into_iter().chain([dequant]),
        35,
    )
}

#[test]
fn v18_hc_down_epilogue_and_moe_silu_reduce_use_existing_device_scratch() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let hc = mock_pack(hc_cuda::write_mock_pack);
    let router = mock_pack(router_cuda::write_mock_pack_v18);
    let mut manifest = read_manifest(&hc);
    let mut epilogue = manifest["kernels"][0].clone();
    epilogue["name"] = json!(hc_cuda::DOWN_EPILOGUE_KERNEL);
    epilogue["entry_symbol"] = epilogue["name"].clone();
    epilogue["arguments"] = json!([
        {"name": "x_ptr", "type": "*bf16"},
        {"name": "lowrank_out_ptr", "type": "*bf16"},
        {"name": "injection_out_ptr", "type": "*bf16"},
        {"name": "down_n", "type": "i32"},
    ]);
    epilogue["grid"] = json!("(M, 1, 1)");
    epilogue["num_warps"] = json!(3);
    let baseline = ExecutorOptions {
        pipeline_payload: true,
        gemm: GemmBackend::MockCublas,
        hc_kernels: HcKernels::FusedExact,
        qwen_hc_cuda: QwenHcCudaMode::Bf16,
        qwen_hc_cuda_kernels: Some(hc.0.clone()),
        moe_zero_copy_overlap: true,
        router_cuda_kernels: Some(router.0.clone()),
        ..ExecutorOptions::default()
    };
    let active = ExecutorOptions {
        qwen_hc_down_epilogue_cuda: true,
        qwen_moe_silu_reduce_v2: true,
        ..baseline.clone()
    };
    let missing = load_with(&ctx, &package, &directory, &active)
        .err()
        .unwrap();
    assert!(missing.to_string().contains("--qwen-hc-down-epilogue-cuda"));
    manifest["kernels"].as_array_mut().unwrap().push(epilogue);
    write_manifest(&hc, &manifest);

    let legacy_router = mock_pack(router_cuda::write_mock_pack);
    let missing = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            router_cuda_kernels: Some(legacy_router.0.clone()),
            ..active.clone()
        },
    )
    .err()
    .unwrap();
    assert!(missing.to_string().contains("--qwen-moe-silu-reduce-v2"));

    let mut stock = load_with(&ctx, &package, &directory, &baseline).unwrap();
    let mut enabled = load_with(&ctx, &package, &directory, &active).unwrap();
    assert_eq!(stock.footprint(), enabled.footprint());
    for (executor, fast) in [(&mut stock, false), (&mut enabled, true)] {
        let req = executor.acquire().unwrap();
        executor.initialize_fresh(req).unwrap();
        for rows in [5, 17] {
            mock::clear_launches();
            if rows == 5 {
                executor.step(&[decode(req, rows)]).unwrap();
            } else {
                executor
                    .step_generation_prefill_timed(&[decode(req, rows)])
                    .unwrap();
            }
            let launches = mock::launches();
            for (old, new, active) in [
                (
                    "hc_down_epilogue_kernel",
                    hc_cuda::DOWN_EPILOGUE_KERNEL,
                    fast && rows == 17,
                ),
                (
                    router_cuda::SILU_STRIDED_KERNEL,
                    router_cuda::SILU_STRIDED_V2_KERNEL,
                    fast,
                ),
                (
                    router_cuda::MOE_REDUCE_SHARED_GATE_KERNEL,
                    router_cuda::MOE_REDUCE_SHARED_GATE_V4_KERNEL,
                    fast,
                ),
            ] {
                let names: Vec<_> = launches
                    .iter()
                    .filter(|launch| launch.name == old || launch.name == new)
                    .map(|launch| launch.name.as_str())
                    .collect();
                if old == "hc_down_epilogue_kernel" && rows == 5 {
                    assert!(names.is_empty(), "M=5 uses the fused down projection");
                } else {
                    assert!(!names.is_empty(), "M={rows} missing {old}/{new}");
                    assert!(
                        names
                            .iter()
                            .all(|&name| name == if active { new } else { old })
                    );
                }
            }
            if rows == 5 {
                executor.commit(req, rows - 1).unwrap();
            }
        }
    }
}

fn marlin_dense_kernels_with_quantizer() -> Directory {
    let quantizer = json!({
        "name": marlin_dense::QUANTIZE_BF16_ROWS,
        "entry_symbol": marlin_dense::QUANTIZE_BF16_ROWS,
        "arguments": [
            {"name": "input", "type": "*bf16"},
            {"name": "output_q", "type": "*i8"},
            {"name": "output_scales", "type": "*fp32"},
            {"name": "size_n", "type": "i32"},
            {"name": "size_k", "type": "i32"}
        ],
        "hidden_arguments": [],
        "constexprs": {},
        "num_warps": 4,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(N, 1, 1)",
        "cubin": "repack.cubin",
        "sha256": sha256(b"dense repack mock cubin").hex()
    });
    extend_dense_pack(marlin_dense_kernels(), [quantizer], 20)
}
