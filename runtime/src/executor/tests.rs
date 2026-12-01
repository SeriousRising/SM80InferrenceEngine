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

fn contexts() -> (Context, Context) {
    let rank0 = context();
    let rank1 = Context::with_driver(mock::driver(), 1).unwrap();
    (rank0, rank1)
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

/// Layers 0..=last with `[1]` shapes (plus PLE on layer 1 when asked); the table lives in
/// PLE_TABLE_FILE, which `ple_directory` writes.
fn range_package(last: u32, ple: bool) -> Vec<u8> {
    let mut tensors: Vec<_> = (0..=last)
        .flat_map(|layer| {
            TENSOR_SPECS.iter().map(move |spec| {
                (
                    format!("layers.{layer}.{}", spec.name),
                    spec.dtype,
                    vec![1],
                    vec![0; spec.dtype.byte_width() as usize],
                )
            })
        })
        .collect();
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
    std::fs::write(
        directory.0.join("manifest.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "format": "sm80-cuda-kernels/v1",
            "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
            "kernels": entries
        }))
        .unwrap(),
    )
    .unwrap();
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

pub(crate) fn mock_startup_rank(ctx: &Context) -> Layer0Executor<'_> {
    load(ctx, &tiny_package(), &kernels())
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
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(directory.0.join("manifest.json")).unwrap())
            .unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|kernel| kernel["name"] != "gdn_restore_conv");
    std::fs::write(directory.0.join("manifest.json"), manifest.to_string()).unwrap();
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
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(directory.0.join("manifest.json")).unwrap())
            .unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|kernel| kernel["name"] != "mtp_hidden_norm");
    std::fs::write(directory.0.join("manifest.json"), manifest.to_string()).unwrap();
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
    let qsa = |layer: u32| layer % 4 == 3;
    let mut tensors: Vec<_> = (0..=last)
        .flat_map(|layer| {
            let mixer: &[TensorSpec] = if qsa(layer) { QSA_TENSOR_SPECS } else { &[] };
            TENSOR_SPECS
                .iter()
                .filter(move |spec| !(qsa(layer) && spec.name.starts_with("linear_attn.")))
                .chain(mixer)
                .map(move |spec| {
                    (
                        format!("layers.{layer}.{}", spec.name),
                        spec.dtype,
                        vec![1],
                        vec![0; spec.dtype.byte_width() as usize],
                    )
                })
        })
        .collect();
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

fn head_package() -> Vec<u8> {
    let mut tensors: Vec<_> = TENSOR_SPECS
        .iter()
        .map(|spec| {
            (
                format!("layers.47.{}", spec.name),
                spec.dtype,
                vec![1],
                vec![0; spec.dtype.byte_width() as usize],
            )
        })
        .collect();
    for spec in HEAD_TENSOR_SPECS {
        tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    build_package(&tensors, &["shape gdn_decode 47 1 16 4".to_owned()])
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
    let qsa = |layer: u32| layer % 4 == 3;
    let mut tensors: Vec<_> = (24..=47)
        .flat_map(|layer| {
            let mixer: &[TensorSpec] = if qsa(layer) { QSA_TENSOR_SPECS } else { &[] };
            TENSOR_SPECS
                .iter()
                .filter(move |spec| !(qsa(layer) && spec.name.starts_with("linear_attn.")))
                .chain(mixer)
                .map(move |spec| {
                    (
                        format!("layers.{layer}.{}", spec.name),
                        spec.dtype,
                        vec![1],
                        vec![0; spec.dtype.byte_width() as usize],
                    )
                })
        })
        .collect();
    for spec in HEAD_TENSOR_SPECS {
        tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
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

/// A donor executor's lm_head handle for the drafter tests (layer-47 head package).
fn donor_lm_head<'ctx>(ctx: &'ctx Context, directory: &Directory) -> SharedLmHead<'ctx> {
    let options = ExecutorOptions {
        final_head: true,
        ..ExecutorOptions::default()
    };
    let (donor, _) = Layer0Executor::load_timed_impl(
        ctx,
        ExecutionPackage::parse(&head_package()).unwrap(),
        &directory.0,
        false,
        &options,
    )
    .unwrap();
    donor.shared_lm_head().expect("donor head")
}

/// A pruned head built directly on the mock context. The donor path
/// (`quantized_lm_head_pruned`) gathers from a real BF16 head, which the
/// mock's 1-element dummy tensors cannot supply; the gather+quantize
/// math is covered by `gather_quantize_matches_quantizing_the_gathered_rows`.
fn pruned_quantized_lm_head<'ctx>(ctx: &'ctx Context, rows: usize) -> QuantizedLmHead<'ctx> {
    QuantizedLmHead {
        quantized: ctx.allocate(rows * HIDDEN_SIZE).unwrap(),
        scales: ctx.allocate(rows).unwrap(),
        id_map: Some(ctx.allocate(rows).unwrap()),
        rows,
    }
}

#[test]
fn mtp_drafter_steps_rewind_and_commit_counts_on_the_mock() {
    use super::mtp::MtpDrafter;

    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx, &directory);
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let mut drafter = MtpDrafter::new(executor, host).unwrap();
    assert_eq!(drafter.base_position(), -1);

    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    // Prefill chunk: 3 target rows absorbed, no drafts yet.
    mock::clear_launches();
    let absorbed = drafter.absorb(&[1, 2, 3], &multi(3)).unwrap();
    assert_eq!(absorbed.argmax.len(), 3);
    assert_eq!(drafter.base_position(), 2);
    assert_eq!(drafter.committed_position().unwrap(), 2);
    let launches = mock::launches();
    // Device glue first: fc_embedding then fc_hidden GEMMs, then the layer.
    let head: Vec<&str> = launches[..3]
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        head,
        ["bf16_gemm_kernel", "bf16_gemm_kernel", "hc_combine_kernel"]
    );
    let tail: Vec<&str> = launches[launches.len() - 8..]
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        tail,
        [
            "hc_combine_kernel",
            "hc_gemma_rms_norm_kernel",
            "bf16_gemm_kernel",
            "hc_lowrank_silu_kernel",
            "bf16_gemm_kernel",
            "hc_gated_mix_kernel",
            "bf16_gemm_kernel",
            "lm_argmax_kernel",
        ]
    );
    assert!(
        launches
            .iter()
            .any(|launch| launch.name == "qsa_select_kernel")
    );

    // One round: 2 newly committed rows, then a 3-step decode chain for 3 drafts.
    let round = drafter.draft_after_target(&[4, 5], &multi(2), 3).unwrap();
    assert_eq!(round.drafts.len(), 3);
    assert_eq!(round.steps.len(), 3);
    assert_eq!(drafter.base_position(), 4);
    assert_eq!(drafter.committed_position().unwrap(), 6);

    // The next round rewinds the 2 speculative rows before absorbing.
    let round = drafter.draft_after_target(&[6], &multi(1), 1).unwrap();
    assert_eq!(round.drafts.len(), 1);
    assert_eq!(drafter.base_position(), 5);
    assert_eq!(drafter.committed_position().unwrap(), 5);
    drafter.release().unwrap();
}

/// The mock PLE snapshot-restore copy a commit makes into the slot's
/// `ple.state` row: (source offset within `ple.snapshots`, bytes). The
/// offset encodes the accepted index, so it is an exact commit() witness.
/// Filtered by exact destination: mock addresses of unrelated buffers can
/// numerically fall inside the state buffer's span.
fn ple_restore_offsets(generator: &generate::TwoRankGenerator<'_, '_>) -> Vec<(u64, usize)> {
    let ple = generator
        .rank0_executor()
        .ple
        .as_ref()
        .expect("rank 0 has PLE");
    let slot = generator.rank0_request().slot_index() as u64;
    let destination = ple.state.address() + (slot + 1) * (PLE_STATE_ELEMENTS * 2) as u64;
    let snapshots = ple.snapshots.address();
    mock::device_copies()
        .into_iter()
        .filter(|copy| copy.destination == destination && copy.bytes == PLE_STATE_ELEMENTS * 2)
        .map(|copy| (copy.source - snapshots, copy.bytes))
        .collect()
}

/// A spec round (verify 5, commit k) must leave exactly the state a plain
/// chunk of the accepted tokens leaves: committed positions on both ranks,
/// rank 0's PLE n-gram context and snapshot restore, and drafter positions.
/// Every assertion is exact, so a commit(count±1) mutation fails it.
#[test]
fn spec_round_commit_matches_a_plain_chunk_on_both_ranks() {
    use super::mtp::{Accepted, MtpDrafter, draft_next_round};

    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = ple_directory();
    let (glue, records) = mtp_glue_directory();
    let package0 = range_package(23, true);
    let package1 = rank1_package();
    let package_mtp = mtp_package(&records);
    let prompt = [1, 2, 3, 4, 5]; // within TEST_VOCAB for the glue embedding
    let drafts = [0, 0, 7, 0]; // mock argmax is 0: accepts exactly 2

    macro_rules! build {
        ($ctx0:expr, $ctx1:expr) => {{
            let options0 = ExecutorOptions {
                pipeline_payload: true,
                ..ple_options(&package0, &ple_dir)
            };
            let options1 = ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                ..ExecutorOptions::default()
            };
            let executor0 = load_with($ctx0, &package0, &directory, &options0).unwrap();
            let executor1 = load_with($ctx1, &package1, &directory, &options1).unwrap();
            let shared = executor1.shared_lm_head().expect("rank 1 head");
            let options_d = ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                mtp_head: true,
                external_lm_head: true,
                ..ple_options(&package_mtp, &glue)
            };
            let host = options_d.host_tensors.clone().expect("glue hosts");
            let mut drafter_executor =
                load_with($ctx1, &package_mtp, &directory, &options_d).unwrap();
            drafter_executor.install_shared_lm_head(shared).unwrap();
            let drafter = MtpDrafter::new(drafter_executor, host).unwrap();
            let generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
            (generator, drafter)
        }};
    }
    // Prefill both setups identically and absorb the prompt into the drafter.
    let prefill = |generator: &mut generate::TwoRankGenerator<'_, '_>,
                   drafter: &mut MtpDrafter<'_>| {
        let step = generator
            .run_chunk(prompt.to_vec(), vec![0; prompt.len() * HC_WIDTH])
            .unwrap();
        let mut next_ids: Vec<i64> = prompt[1..].to_vec();
        next_ids.push(i64::from(step.next_token));
        drafter.absorb(&next_ids, &step.multi_bf16).unwrap();
        step.next_token
    };

    // A: speculative round through the testable library functions.
    let (ctx0, ctx1) = contexts();
    let (mut generator_a, mut drafter_a) = build!(&ctx0, &ctx1);
    let current = prefill(&mut generator_a, &mut drafter_a);
    mock::clear_device_copies();
    let (accepted_a, step_a) = generator_a
        .verify_round(i64::from(current), &drafts, vec![0; 5 * HC_WIDTH])
        .unwrap();
    let ple_a = ple_restore_offsets(&generator_a);
    assert_eq!(accepted_a.count, 2);
    assert_eq!(accepted_a.emitted, [0, 0, 0]);
    draft_next_round(&mut drafter_a, &accepted_a, &drafts, &step_a.multi_bf16, 4).unwrap();
    let observed_a = (
        generator_a.committed_positions().unwrap(),
        generator_a.rank0_ngram_context().unwrap(),
        ple_a,
        drafter_a.base_position(),
        drafter_a.committed_position().unwrap(),
    );
    drop(drafter_a);
    drop(generator_a);
    drop(ctx1);
    drop(ctx0);

    // B: the plain path over exactly the accepted tokens [current, d1, d2].
    let (ctx0, ctx1) = contexts();
    let (mut generator_b, mut drafter_b) = build!(&ctx0, &ctx1);
    let current_b = prefill(&mut generator_b, &mut drafter_b);
    assert_eq!(current_b, current);
    mock::clear_device_copies();
    let step_b = generator_b
        .run_chunk(vec![i64::from(current), 0, 0], vec![0; 3 * HC_WIDTH])
        .unwrap();
    let ple_b = ple_restore_offsets(&generator_b);
    let accepted_b = Accepted {
        count: 2,
        bonus: step_b.next_token,
        emitted: vec![0, 0, step_b.next_token],
    };
    draft_next_round(&mut drafter_b, &accepted_b, &drafts, &step_b.multi_bf16, 4).unwrap();
    let observed_b = (
        generator_b.committed_positions().unwrap(),
        generator_b.rank0_ngram_context().unwrap(),
        ple_b,
        drafter_b.base_position(),
        drafter_b.committed_position().unwrap(),
    );

    // Exact positions, n-gram context and PLE restore offset below, so
    // commit(count±1) fails (mutation-checked: count+1 gives positions
    // (8,8), context [0, 7] from the rejected draft, a shifted offset).
    assert_eq!(observed_a, observed_b);
    // Exact values: prefill commits through position 4, the round through 7;
    // the PLE restore reads snapshot row (slot*5 + accepted=2); the drafter
    // absorbed 5 + 3 target rows and chained 3 speculative rows.
    let slot = generator_b.rank0_request().slot_index() as u64;
    assert_eq!(observed_b.0, (7, 7));
    assert_eq!(
        observed_b.2,
        [(
            (slot * MAX_TOKENS as u64 + 2) * (PLE_STATE_ELEMENTS * 2) as u64,
            PLE_STATE_ELEMENTS * 2
        )]
    );
    assert_eq!((observed_b.3, observed_b.4), (7, 10));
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

fn overlapped_prefill_generator<'ctx>(
    ctx0: &'ctx Context,
    ctx1: &'ctx Context,
    peer: bool,
) -> generate::TwoRankGenerator<'ctx, 'ctx> {
    overlapped_prefill_parts(ctx0, ctx1, peer, false).0
}

fn overlapped_prefill_parts<'ctx>(
    ctx0: &'ctx Context,
    ctx1: &'ctx Context,
    peer: bool,
    with_drafter: bool,
) -> (
    generate::TwoRankGenerator<'ctx, 'ctx>,
    Option<super::mtp::MtpDrafter<'ctx>>,
) {
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let executor0 = load_with(
        ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_with(
        ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let drafter = with_drafter.then(|| {
        let (glue, records) = mtp_glue_directory_with(TEST_VOCAB, true);
        let package_mtp = mtp_package(&records);
        let options = ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            mtp_head: true,
            external_lm_head: true,
            ..ple_options(&package_mtp, &glue)
        };
        let host = options.host_tensors.clone().expect("glue hosts");
        let mut executor = load_with(ctx1, &package_mtp, &directory, &options).unwrap();
        executor
            .install_shared_lm_head(executor1.shared_lm_head().expect("rank 1 head"))
            .unwrap();
        super::mtp::MtpDrafter::new(executor, host).unwrap()
    });
    let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
    let request = if peer {
        generate::PpPeerRequest::On
    } else {
        generate::PpPeerRequest::Off
    };
    let probe = generator.peer_access().unwrap();
    generator.configure_payload(request, Some(probe)).unwrap();
    (generator, drafter)
}

fn prefill_step_values(chunks: &[generate::PrefillChunk]) -> Vec<(i32, Vec<i32>, Vec<u16>)> {
    chunks
        .iter()
        .map(|chunk| {
            (
                chunk.step.next_token,
                chunk.step.argmax.clone(),
                chunk.step.multi_bf16.clone(),
            )
        })
        .collect()
}

#[test]
fn two_rank_overlapped_prefill_matches_serial_outputs_and_commits() {
    let prompt: Vec<i64> = (0..13).map(|index| index % 7 + 1).collect();
    for peer in [false, true] {
        let (ctx0, ctx1) = contexts();
        let mut serial = overlapped_prefill_generator(&ctx0, &ctx1, peer);
        mock::clear_device_copies();
        let mut expected = Vec::new();
        for chunk in prompt.chunks(5) {
            let step = serial.run_chunk(chunk.to_vec(), Vec::new()).unwrap();
            expected.push((step.next_token, step.argmax, step.multi_bf16));
        }
        let expected = (
            expected,
            serial.committed_positions().unwrap(),
            serial.rank0_ngram_context().unwrap(),
            ple_restore_offsets(&serial),
        );
        serial.release().unwrap();

        let (ctx0, ctx1) = contexts();
        let mut overlapped = overlapped_prefill_generator(&ctx0, &ctx1, peer);
        mock::clear_device_copies();
        let output = overlapped
            .run_prefill_overlap(&prompt, 5, None, 0, false)
            .unwrap();
        let actual = (
            prefill_step_values(&output.chunks),
            overlapped.committed_positions().unwrap(),
            overlapped.rank0_ngram_context().unwrap(),
            ple_restore_offsets(&overlapped),
        );
        assert_eq!(actual, expected, "peer={peer}");
        overlapped.release().unwrap();
    }
}

#[test]
fn two_rank_overlapped_prefill_error_leaves_generator_resettable() {
    let (ctx0, ctx1) = contexts();
    let mut generator = overlapped_prefill_generator(&ctx0, &ctx1, true);
    mock::fail_once_with(Operation::CopyPeer, 700);
    let prompt: Vec<i64> = (0..13).map(|index| index % 7 + 1).collect();
    assert!(
        generator
            .run_prefill_overlap(&prompt, 5, None, 0, false)
            .is_err()
    );
    generator.reset().unwrap();
    assert_eq!(generator.committed_positions().unwrap(), (-1, -1));
    generator.run_chunk(vec![1, 2, 3], Vec::new()).unwrap();
    assert_eq!(generator.committed_positions().unwrap(), (2, 2));
    generator.reset().unwrap();

    mock::fail_once_with(Operation::CopyDeviceToHost, 700);
    assert!(
        generator
            .run_prefill_overlap(&prompt, 5, None, 0, false)
            .is_err()
    );
    generator.reset().unwrap();
    assert_eq!(generator.committed_positions().unwrap(), (-1, -1));
    generator.release().unwrap();
}

fn batched_test_generator<'ctx>(
    ctx0: &'ctx Context,
    ctx1: &'ctx Context,
    peer: bool,
    cuda_graph: bool,
) -> generate::BatchedGenerator<'ctx, 'ctx> {
    batched_test_generator_opts(ctx0, ctx1, peer, cuda_graph, false)
}

/// `head_multi`: rank 1 returns per-row argmax + multi rows, as the
/// MTP verify path requires.
fn batched_test_generator_opts<'ctx>(
    ctx0: &'ctx Context,
    ctx1: &'ctx Context,
    peer: bool,
    cuda_graph: bool,
    head_multi: bool,
) -> generate::BatchedGenerator<'ctx, 'ctx> {
    batched_test_generator_sized(ctx0, ctx1, peer, cuda_graph, head_multi, None, None)
}

/// [`batched_test_generator_opts`] with `slots` and `max_context` on both ranks.
fn batched_test_generator_sized<'ctx>(
    ctx0: &'ctx Context,
    ctx1: &'ctx Context,
    peer: bool,
    cuda_graph: bool,
    head_multi: bool,
    slots: Option<usize>,
    max_context: Option<usize>,
) -> generate::BatchedGenerator<'ctx, 'ctx> {
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let executor0 = load_with(
        ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            cuda_graph,
            slots,
            max_context,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_with(
        ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi,
            cuda_graph,
            slots,
            max_context,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let request = if peer {
        generate::PpPeerRequest::On
    } else {
        generate::PpPeerRequest::Off
    };
    let probe = generator.peer_access().unwrap();
    generator.configure_payload(request, Some(probe)).unwrap();
    generator
}

/// Prefills `prompt` in 2-token chunks and decodes `decodes` single steps
/// for one admitted request; returns every emitted token and the final
/// committed positions.
fn batched_solo_run(
    generator: &mut generate::BatchedGenerator<'_, '_>,
    prompt: &[i64],
    decodes: usize,
) -> (Vec<i32>, (i64, i64)) {
    let request = generator.admit().unwrap();
    let mut tokens = Vec::new();
    let mut last = 0;
    for chunk in prompt.chunks(2) {
        last = generator.prefill_chunk(request, chunk).unwrap();
    }
    tokens.push(last);
    assert_eq!(
        generator.committed_positions(request).unwrap(),
        (prompt.len() as i64 - 1, prompt.len() as i64 - 1)
    );
    for _ in 0..decodes {
        last = generator
            .decode_step(&[(request, i64::from(last))])
            .unwrap()[0];
        tokens.push(last);
    }
    let positions = generator.committed_positions(request).unwrap();
    generator.release(request).unwrap();
    (tokens, positions)
}

#[test]
fn batched_generator_join_leave_and_slot_reuse() {
    let (ctx0, ctx1) = contexts();
    let mut generator = batched_test_generator(&ctx0, &ctx1, false, false);
    let prompt: Vec<i64> = vec![1, 2, 3, 4];

    let a = generator.admit().unwrap();
    let mut last_a = 0;
    for chunk in prompt.chunks(2) {
        last_a = generator.prefill_chunk(a, chunk).unwrap();
    }
    last_a = generator.decode_step(&[(a, i64::from(last_a))]).unwrap()[0];
    // B joins mid-decode; both then step together.
    let b = generator.admit().unwrap();
    let mut last_b = 0;
    for chunk in prompt.chunks(2) {
        last_b = generator.prefill_chunk(b, chunk).unwrap();
    }
    let next = generator
        .decode_step(&[(a, i64::from(last_a)), (b, i64::from(last_b))])
        .unwrap();
    last_b = next[1];
    assert_eq!(generator.committed_positions(a).unwrap(), (5, 5));
    assert_eq!(generator.committed_positions(b).unwrap(), (4, 4));
    // A leaves; B continues alone, then C reuses the freed slots.
    generator.release(a).unwrap();
    assert!(generator.release(a).is_err(), "double release must fail");
    last_b = generator.decode_step(&[(b, i64::from(last_b))]).unwrap()[0];
    let c = generator.admit().unwrap();
    assert_eq!(generator.committed_positions(c).unwrap(), (-1, -1));
    let mut last_c = 0;
    for chunk in prompt.chunks(2) {
        last_c = generator.prefill_chunk(c, chunk).unwrap();
    }
    let next = generator
        .decode_step(&[(b, i64::from(last_b)), (c, i64::from(last_c))])
        .unwrap();
    assert_eq!(next.len(), 2);
    assert_eq!(generator.committed_positions(b).unwrap(), (6, 6));
    assert_eq!(generator.committed_positions(c).unwrap(), (4, 4));
    generator.release(b).unwrap();
    generator.release(c).unwrap();
    // Admission is bounded by the executor's slots, and a full pool
    // errors instead of queueing inside the generator.
    let mut held = Vec::new();
    for _ in 0..MAX_REQUESTS {
        held.push(generator.admit().unwrap());
    }
    assert!(generator.admit().is_err());
    for request in held {
        generator.release(request).unwrap();
    }
}

#[test]
fn batched_generator_error_resolves_pending_steps() {
    let prompt: Vec<i64> = vec![1, 2, 3, 4];
    for (peer, operation) in [
        (false, Operation::CopyDeviceToHost),
        (true, Operation::CopyPeer),
    ] {
        for pipeline in [false, true] {
            let (ctx0, ctx1) = contexts();
            let mut generator = batched_test_generator(&ctx0, &ctx1, peer, false);
            generator.set_pipeline_decode(pipeline);
            let a = generator.admit().unwrap();
            let b = generator.admit().unwrap();
            for request in [a, b] {
                for chunk in prompt.chunks(2) {
                    generator.prefill_chunk(request, chunk).unwrap();
                }
            }
            // Fail the first batched decode step after rank 0 has stepped:
            // the generator must resolve the pending steps so both requests
            // stay releasable and the generator keeps working.
            mock::fail_once_with(operation, 700);
            assert!(
                generator.decode_step(&[(a, 1), (b, 2)]).is_err(),
                "peer={peer} pipeline={pipeline}"
            );
            generator.release(a).unwrap();
            generator.release(b).unwrap();
            let (tokens, positions) = batched_solo_run(&mut generator, &prompt, 2);
            assert_eq!(tokens.len(), 3, "peer={peer} pipeline={pipeline}");
            assert_eq!(positions, (5, 5), "peer={peer} pipeline={pipeline}");
        }
    }
}

fn queue_verify_argmax(generator: &generate::BatchedGenerator<'_, '_>, rows: &[i32]) {
    let bytes: Vec<u8> = rows.iter().flat_map(|id| id.to_le_bytes()).collect();
    mock::queue_download_contents(
        generator.rank1_executor().scratch.head_argmax.address(),
        bytes,
    );
}

#[test]
fn batched_mtp_verify_accepts_each_request_and_commits_its_count() {
    for peer in [false, true] {
        let (ctx0, ctx1) = contexts();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, false, true);
        let requests: Vec<_> = (0..3).map(|_| generator.admit().unwrap()).collect();
        for &request in &requests {
            let chunk = generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
            assert_eq!(chunk.multi_bf16.len(), 3 * HC_WIDTH, "peer={peer}");
            assert_eq!(generator.committed_positions(request).unwrap(), (2, 2));
        }
        let drafts_a = [1, 2, 3, 4];
        let drafts_b = [2, 3, 4, 5];
        let drafts_c = [3, 4, 5, 6];
        // Flattened rank-1 argmax rows in request order: A accepts 0,
        // B accepts all 4, C accepts 2 — different counts in one step.
        queue_verify_argmax(&generator, &[5, 0, 0, 0, 0, 2, 3, 4, 5, 6, 3, 4, 7, 0, 0]);
        mock::clear_launches();
        mock::clear_peer_copies();
        let downloads_before = mock::downloads().len();
        let outcomes = generator
            .verify_step(&[
                (requests[0], 7, &drafts_a),
                (requests[1], 6, &drafts_b),
                (requests[2], 5, &drafts_c),
            ])
            .unwrap();
        // The 15 verify multi rows stay on rank 1's device: the only
        // download that large is rank 0's payload in host mode.
        assert_eq!(
            mock::downloads()[downloads_before..]
                .iter()
                .filter(|bytes| **bytes == 15 * HC_WIDTH * 2)
                .count(),
            usize::from(!peer),
            "peer={peer}"
        );
        assert!(
            mock::launches()
                .iter()
                .any(|launch| { launch.name == "lm_argmax_kernel" && launch.grid == [15, 1, 1] }),
            "one flattened 15-row step: peer={peer}"
        );
        if peer {
            let copies = mock::peer_copies();
            assert_eq!(copies.len(), 3, "one peer copy per request");
            assert!(copies.iter().all(|copy| copy.bytes == 5 * HC_WIDTH * 2));
        }
        let counts: Vec<usize> = outcomes.iter().map(|o| o.accepted.count).collect();
        assert_eq!(counts, [0, 4, 2], "peer={peer}");
        assert_eq!(outcomes[0].accepted.emitted, [5]);
        assert_eq!(outcomes[1].accepted.emitted, [2, 3, 4, 5, 6]);
        assert_eq!(outcomes[2].accepted.emitted, [3, 4, 7]);
        let rank1 = generator.rank1_executor();
        for (index, outcome) in outcomes.iter().enumerate() {
            assert_eq!(
                outcome.multi,
                DeviceMultiRows {
                    buffer: rank1.scratch.streams_a.address(),
                    context: ctx1.raw_handle(),
                    first_row: index * 5,
                    rows: 5,
                },
                "peer={peer}"
            );
        }
        // Committed position = prefill position (2) + accepted + 1 per
        // request: a count±1 commit mutation lands on the wrong slot
        // position here.
        assert_eq!(generator.committed_positions(requests[0]).unwrap(), (3, 3));
        assert_eq!(generator.committed_positions(requests[1]).unwrap(), (7, 7));
        assert_eq!(generator.committed_positions(requests[2]).unwrap(), (5, 5));
        // A second round on the rolled-back state: all-zero target
        // rows, so zero drafts all accept.
        queue_verify_argmax(&generator, &[0; 15]);
        let zeros = [0, 0, 0, 0];
        let outcomes = generator
            .verify_step(&[
                (requests[0], 5, &zeros),
                (requests[1], 6, &zeros),
                (requests[2], 7, &zeros),
            ])
            .unwrap();
        assert!(outcomes.iter().all(|o| o.accepted.count == 4));
        assert_eq!(generator.committed_positions(requests[0]).unwrap(), (8, 8));
        assert_eq!(
            generator.committed_positions(requests[1]).unwrap(),
            (12, 12)
        );
        assert_eq!(
            generator.committed_positions(requests[2]).unwrap(),
            (10, 10)
        );
        for request in requests {
            generator.release(request).unwrap();
        }
    }
}

#[test]
fn batched_mtp_verify_error_resolves_pending_steps() {
    for (peer, operation) in [
        (false, Operation::CopyDeviceToHost),
        (true, Operation::CopyPeer),
    ] {
        let (ctx0, ctx1) = contexts();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, false, true);
        let a = generator.admit().unwrap();
        let b = generator.admit().unwrap();
        for request in [a, b] {
            generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
        }
        mock::fail_once_with(operation, 700);
        let drafts = [1, 2, 3, 4];
        assert!(
            generator
                .verify_step(&[(a, 5, &drafts), (b, 6, &drafts)])
                .is_err(),
            "peer={peer}"
        );
        generator.release(a).unwrap();
        generator.release(b).unwrap();
        // The generator keeps working on fresh slots.
        let c = generator.admit().unwrap();
        generator.prefill_chunk_mtp(c, &[1, 2, 3]).unwrap();
        let outcomes = generator.verify_step(&[(c, 5, &drafts)]).unwrap();
        assert_eq!(outcomes.len(), 1);
        generator.release(c).unwrap();
    }
}

fn batched_test_drafter(ctx: &Context) -> super::mtp::BatchedMtpDrafter<'_> {
    batched_test_drafter_sized(ctx, None, None)
}

fn batched_test_drafter_sized(
    ctx: &Context,
    slots: Option<usize>,
    max_context: Option<usize>,
) -> super::mtp::BatchedMtpDrafter<'_> {
    use super::mtp::MtpDrafter;
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        slots,
        max_context,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(ctx, &directory);
    let mut executor = load_with(ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    // Through the single-request drafter, exercising the conversion
    // `load_engine`-built engines take.
    MtpDrafter::new(executor, host)
        .unwrap()
        .into_batched()
        .unwrap()
}

#[test]
fn batched_mtp_drafter_slots_absorb_draft_and_rewind_independently() {
    use super::mtp::{Accepted, DraftBatchInput, DraftNextInput, TargetMulti};
    let ctx = context();
    let mut drafter = batched_test_drafter(&ctx);
    let verify = ctx.allocate::<u16>(10 * HC_WIDTH).unwrap();
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    assert_ne!(a.slot_index(), b.slot_index());
    assert_eq!(drafter.base_position(a), -1);
    assert_eq!(drafter.committed_position(b).unwrap(), -1);
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];

    // One flattened absorb with different row counts per slot.
    mock::clear_launches();
    let steps = drafter
        .absorb_batched(&[
            DraftBatchInput {
                request: a,
                next_token_ids: &[1, 2, 3],
                target_multi: TargetMulti::Host(&multi(3)),
            },
            DraftBatchInput {
                request: b,
                next_token_ids: &[4, 5],
                target_multi: TargetMulti::Host(&multi(2)),
            },
        ])
        .unwrap();
    assert_eq!(steps[0].argmax.len(), 3);
    assert_eq!(steps[1].argmax.len(), 2);
    assert!(
        mock::launches()
            .iter()
            .any(|launch| launch.name == "lm_argmax_kernel" && launch.grid == [5, 1, 1]),
        "absorb is one flattened 5-row step"
    );
    assert_eq!((drafter.base_position(a), drafter.base_position(b)), (2, 1));
    assert_eq!(drafter.committed_position(a).unwrap(), 2);
    assert_eq!(drafter.committed_position(b).unwrap(), 1);

    // Next round: A absorbed 1 new row, B absorbed 3; both chain to 4
    // drafts in flattened 1-row steps.
    let accepted_a = Accepted {
        count: 0,
        bonus: 6,
        emitted: vec![6],
    };
    let accepted_b = Accepted {
        count: 2,
        bonus: 7,
        emitted: vec![2, 3, 7],
    };
    let drafts = drafter
        .draft_next_round(
            &[
                DraftNextInput {
                    request: a,
                    accepted: &accepted_a,
                    drafts: &[1, 2, 3, 4],
                    verify_multi: verify_rows(&ctx, &verify, 0, 5),
                },
                DraftNextInput {
                    request: b,
                    accepted: &accepted_b,
                    drafts: &[2, 3, 4, 5],
                    verify_multi: verify_rows(&ctx, &verify, 5, 5),
                },
            ],
            4,
        )
        .unwrap();
    assert_eq!(drafts.len(), 2);
    assert!(drafts.iter().all(|drafts| drafts.len() == 4));
    assert_eq!((drafter.base_position(a), drafter.base_position(b)), (3, 4));
    assert_eq!(drafter.committed_position(a).unwrap(), 6);
    assert_eq!(drafter.committed_position(b).unwrap(), 7);

    // Rewinding A alone leaves B's speculative rows untouched.
    drafter.absorb(a, &[6], &multi(1)).unwrap();
    assert_eq!(drafter.base_position(a), 4);
    assert_eq!(drafter.committed_position(a).unwrap(), 4);
    assert_eq!(drafter.base_position(b), 4);
    assert_eq!(drafter.committed_position(b).unwrap(), 7);

    // A released slot comes back fresh; single-slot drafting (the
    // prefill path) works on it without touching B.
    drafter.release(a).unwrap();
    let c = drafter.admit().unwrap();
    assert_eq!(drafter.base_position(c), -1);
    assert_eq!(drafter.committed_position(c).unwrap(), -1);
    let drafted = drafter
        .draft_after_target(c, &[1, 2], &multi(2), 2)
        .unwrap();
    assert_eq!(drafted.len(), 2);
    assert_eq!(drafter.base_position(c), 1);
    assert_eq!(drafter.committed_position(b).unwrap(), 7);
    drafter.release(b).unwrap();
    drafter.release(c).unwrap();
}

/// Builds a pipelined backend with 4 prefilled slots for the routing
/// and error tests. Groups are indices {0, 2} and {1, 3}.
fn pipeline_test_backend(
    peer: bool,
) -> (
    crate::serve::engine::BatchedMtpBackend<'static>,
    Vec<crate::serve::engine::BatchedMtpSlot>,
) {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, peer, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    backend.set_pipeline_mtp(true).unwrap();
    let slots: Vec<_> = (0..4).map(|_| backend.admit().unwrap()).collect();
    for slot in &slots {
        backend
            .prefill_chunk_mtp(*slot, &[1, 2], Some(3), false)
            .unwrap();
        backend.prefill_chunk_mtp(*slot, &[3], None, true).unwrap();
    }
    (backend, slots)
}

#[test]
fn batched_mtp_pipeline_peer_copy_event_outlives_rank0_wait() {
    use crate::serve::engine::BatchBackend;
    use mock::StreamOp;
    // The rank-1 worker publishes the peer copy's raw completion
    // event, and the parent later enqueues `cuStreamWaitEvent` on
    // it. The event must stay alive between its Record and that
    // Wait: not destroyed and not recycled (re-recorded under the
    // same handle after a drop into the stream's spare pool). The
    // ack handshake (`PeerCopyAck`) orders the drop after the wait.
    let (mut backend, slots) = pipeline_test_backend(true);
    let currents = [7_i64, 6, 5, 4];
    let drafts: Vec<Vec<i32>> = (0..4)
        .map(|i| (0..4).map(|j| (i + j) % 8).collect())
        .collect();
    let inputs: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(i, slot)| (*slot, currents[i], drafts[i].clone()))
        .collect();
    let group_argmax = |members: &[usize]| -> Vec<i32> {
        members
            .iter()
            .flat_map(|&i| {
                let mut rows = drafts[i].clone();
                rows.push(1);
                rows
            })
            .collect()
    };
    let stream_start = mock::stream_log().len();
    assert!(
        backend
            .mtp_round_pipelined(&inputs, &[])
            .unwrap()
            .is_empty()
    );
    queue_verify_argmax(backend.generator(), &group_argmax(&[0, 2]));
    let finished = backend.mtp_round_pipelined(&inputs, &[]).unwrap();
    assert_eq!(finished.len(), 2);

    let full_log = mock::stream_log();
    let log = &full_log[stream_start..];
    let copy_at = log
        .iter()
        .position(|op| matches!(op, StreamOp::PeerCopy { .. }))
        .expect("the concurrent step copies the finished group's payload");
    let (record_at, event) = log[copy_at..]
        .iter()
        .enumerate()
        .find_map(|(offset, op)| match op {
            StreamOp::Record { event, .. } => Some((copy_at + offset, *event)),
            _ => None,
        })
        .expect("completion event recorded after the copy");
    let wait_at = log
        .iter()
        .enumerate()
        .find_map(|(position, op)| match op {
            StreamOp::Wait { event: waited, .. } if *waited == event && position > record_at => {
                Some(position)
            }
            _ => None,
        })
        .expect("rank 0 waits on the copy's completion event");
    for op in &log[record_at + 1..wait_at] {
        assert_ne!(
            *op,
            StreamOp::EventDestroy { event },
            "copy event destroyed before rank 0 waited on it"
        );
        assert!(
            !matches!(op, StreamOp::Record { event: again, .. } if *again == event),
            "copy event recycled (re-recorded) before rank 0 waited on it"
        );
    }

    queue_verify_argmax(backend.generator(), &group_argmax(&[1, 3]));
    assert_eq!(backend.mtp_pipeline_drain().unwrap().len(), 2);
    for slot in slots {
        backend.release(slot).unwrap();
    }
}

#[test]
fn batched_mtp_pipeline_rejects_invalid_staged_transitions() {
    use crate::serve::engine::BatchBackend;
    let (mut backend, slots) = pipeline_test_backend(false);
    let drafts = vec![1, 2, 3, 4];
    let inputs: Vec<_> = slots
        .iter()
        .map(|slot| (*slot, 0, drafts.clone()))
        .collect();
    assert!(
        backend
            .mtp_round_pipelined(&inputs, &[])
            .unwrap()
            .is_empty()
    );
    assert!(backend.release(slots[0]).is_err());
    assert!(backend.set_pipeline_mtp(false).is_err());
    assert!(backend.mtp_pipeline_pending());

    queue_verify_argmax(backend.generator(), &[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]);
    assert_eq!(backend.mtp_pipeline_drain().unwrap().len(), 2);
    for slot in &slots {
        backend.release(*slot).unwrap();
    }
    backend.set_pipeline_mtp(false).unwrap();
    assert!(backend.mtp_round_pipelined(&inputs, &[]).is_err());
}

#[test]
fn batched_mtp_pipeline_error_leaves_no_pending_step() {
    use crate::serve::engine::BatchBackend;
    for (peer, operation) in [
        (false, Operation::CopyDeviceToHost),
        (true, Operation::CopyPeer),
    ] {
        // Failure inside the concurrent step (either thread).
        let (mut backend, slots) = pipeline_test_backend(peer);
        let drafts = vec![1, 2, 3, 4];
        let inputs: Vec<_> = slots
            .iter()
            .map(|slot| (*slot, 0, drafts.clone()))
            .collect();
        assert!(
            backend
                .mtp_round_pipelined(&inputs, &[])
                .unwrap()
                .is_empty()
        );
        mock::fail_once_with(operation, 700);
        assert!(
            backend.mtp_round_pipelined(&inputs, &[]).is_err(),
            "peer={peer}"
        );
        assert!(!backend.mtp_pipeline_pending(), "peer={peer}");
        for slot in &slots {
            backend.release(*slot).unwrap();
        }
        // The backend keeps working: a fresh slot runs an immediate solo
        // round on all three executors.
        let fresh = backend.admit().unwrap();
        backend
            .prefill_chunk_mtp(fresh, &[1, 2], Some(3), false)
            .unwrap();
        backend.prefill_chunk_mtp(fresh, &[3], None, true).unwrap();
        queue_verify_argmax(backend.generator(), &[1, 2, 3, 4, 5]);
        let solo = backend
            .mtp_round_pipelined(&[(fresh, 0, drafts.clone())], &[])
            .unwrap();
        assert_eq!(solo.len(), 1);
        assert_eq!(solo[0].1.accepted, 4);
        assert!(!backend.mtp_pipeline_pending());
        backend.release(fresh).unwrap();

        // Failure inside the drain itself.
        let (mut backend, slots) = pipeline_test_backend(peer);
        let inputs: Vec<_> = slots
            .iter()
            .map(|slot| (*slot, 0, drafts.clone()))
            .collect();
        assert!(
            backend
                .mtp_round_pipelined(&inputs, &[])
                .unwrap()
                .is_empty()
        );
        mock::fail_once_with(operation, 700);
        assert!(backend.mtp_pipeline_drain().is_err(), "peer={peer}");
        assert!(!backend.mtp_pipeline_pending(), "peer={peer}");
        for slot in &slots {
            backend.release(*slot).unwrap();
        }
    }
    // Failure while staging (host payload download on rank 0).
    let (mut backend, slots) = pipeline_test_backend(false);
    let inputs: Vec<_> = slots
        .iter()
        .map(|slot| (*slot, 0, vec![1, 2, 3, 4]))
        .collect();
    mock::fail_once_with(Operation::CopyDeviceToHost, 700);
    assert!(backend.mtp_round_pipelined(&inputs, &[]).is_err());
    assert!(!backend.mtp_pipeline_pending());
    for slot in &slots {
        backend.release(*slot).unwrap();
    }
}

/// `rows` verify multi rows starting at `first_row` of `buffer`, named the
/// way rank 1 names them for a drafter in its context.
fn verify_rows(
    ctx: &Context,
    buffer: &DeviceBuffer<'_, u16>,
    first_row: usize,
    rows: usize,
) -> DeviceMultiRows {
    DeviceMultiRows {
        buffer: buffer.address(),
        context: ctx.raw_handle(),
        first_row,
        rows,
    }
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

/// Hidden rows from another CUDA context, or from two buffers in one
/// batch, are rejected before anything is staged.
#[test]
fn batched_mtp_drafter_rejects_foreign_hidden_rows() {
    use super::mtp::{Accepted, DraftNextInput};
    let ctx = context();
    let mut drafter = batched_test_drafter(&ctx);
    let verify = ctx.allocate::<u16>(10 * HC_WIDTH).unwrap();
    let other = ctx.allocate::<u16>(5 * HC_WIDTH).unwrap();
    let slots: Vec<_> = (0..2).map(|_| drafter.admit().unwrap()).collect();
    let accepted = Accepted {
        count: 0,
        bonus: 1,
        emitted: vec![1],
    };
    let round = |rows: [DeviceMultiRows; 2]| -> Vec<DraftNextInput<'_>> {
        slots
            .iter()
            .zip(rows)
            .map(|(request, verify_multi)| DraftNextInput {
                request: *request,
                accepted: &accepted,
                drafts: &[1, 2, 3, 4],
                verify_multi,
            })
            .collect()
    };
    let here = verify_rows(&ctx, &verify, 0, 5);
    let foreign = DeviceMultiRows {
        context: ctx.raw_handle() + 1,
        ..here
    };
    mock::clear_launches();
    for rows in [[foreign, foreign], [here, verify_rows(&ctx, &other, 0, 5)]] {
        assert!(matches!(
            drafter.draft_next_round(&round(rows), 4),
            Err(ExecutorError::InvalidBatch(_))
        ));
    }
    assert!(mock::launches().is_empty());
    // A rejected batch leaves no pending step behind.
    drafter
        .draft_next_round(&round([here, verify_rows(&ctx, &verify, 5, 5)]), 4)
        .unwrap();
    for slot in slots {
        drafter.release(slot).unwrap();
    }
}

/// `BatchedMtpBackend::fork` (Unit FFFF) forks the target pair and the
/// drafter slot together: the fork stands where the source stood on
/// all three executors, and both finish their prefill independently.
#[test]
fn batched_mtp_backend_fork_copies_target_and_drafter_slots() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    let source = backend.admit().unwrap();
    backend
        .prefill_chunk_mtp(source, &[1, 2], Some(3), false)
        .unwrap();
    let fork = backend.fork(source).unwrap();
    assert!(fork.target != source.target && fork.drafter != source.drafter);
    let positions = |backend: &BatchedMtpBackend, slot: crate::serve::BatchedMtpSlot| {
        (
            backend
                .generator()
                .committed_positions(slot.target)
                .unwrap(),
            backend.drafter().committed_position(slot.drafter).unwrap(),
            backend.drafter().base_position(slot.drafter),
        )
    };
    assert_eq!(positions(&backend, source), ((1, 1), 1, 1));
    assert_eq!(positions(&backend, fork), positions(&backend, source));
    for slot in [fork, source] {
        let (_, drafts) = backend.prefill_chunk_mtp(slot, &[3], None, true).unwrap();
        assert_eq!(drafts.len(), 4);
        assert_eq!(positions(&backend, slot).0, (2, 2));
    }
    backend.release(fork).unwrap();
    backend.release(source).unwrap();
    assert!(backend.release(fork).is_err(), "released once");
}

/// A retained slot (`--prefix-cache`) is a copy on all three executors
/// that is no request: it joins no pipeline group and is not counted
/// live. It can be forked while a pipelined MTP group is staged on rank
/// 0, in host and peer modes, and the fork is an ordinary request slot
/// that finishes its own prefill.
#[test]
fn batched_mtp_backend_retained_slot_is_forked_but_is_no_request() {
    use crate::serve::engine::BatchBackend;
    for peer in [false, true] {
        let (mut backend, slots) = pipeline_test_backend(peer);
        assert_eq!(backend.request_accounting(), (4, [2, 2]), "peer={peer}");
        let source = backend.admit().unwrap();
        backend
            .prefill_chunk_mtp(source, &[1, 2], Some(3), false)
            .unwrap();
        let retained = backend.retain(source).unwrap();
        assert_eq!(backend.request_accounting(), (5, [3, 2]), "peer={peer}");
        backend.release(source).unwrap();
        assert_eq!(backend.request_accounting(), (4, [2, 2]), "peer={peer}");
        let positions = |backend: &crate::serve::engine::BatchedMtpBackend,
                         slot: crate::serve::BatchedMtpSlot| {
            (
                backend
                    .generator()
                    .committed_positions(slot.target)
                    .unwrap(),
                backend.drafter().committed_position(slot.drafter).unwrap(),
                backend.drafter().base_position(slot.drafter),
            )
        };
        assert_eq!(positions(&backend, retained), ((1, 1), 1, 1), "peer={peer}");

        let drafts = vec![1, 2, 3, 4];
        let inputs: Vec<_> = slots
            .iter()
            .map(|slot| (*slot, 0, drafts.clone()))
            .collect();
        assert!(
            backend
                .mtp_round_pipelined(&inputs, &[])
                .unwrap()
                .is_empty()
        );
        assert!(backend.mtp_pipeline_pending(), "peer={peer}");
        let fork = backend.fork(retained).unwrap();
        assert_eq!(backend.request_accounting(), (5, [3, 2]), "peer={peer}");
        assert_eq!(positions(&backend, fork), positions(&backend, retained));
        assert_eq!(
            backend.mtp_pipeline_drain().unwrap().len(),
            2,
            "peer={peer}"
        );
        let (_, drafted) = backend.prefill_chunk_mtp(fork, &[3], None, true).unwrap();
        assert_eq!(drafted.len(), 4, "peer={peer}");
        assert_eq!(positions(&backend, fork).0, (2, 2), "peer={peer}");
        assert_eq!(positions(&backend, retained), ((1, 1), 1, 1), "peer={peer}");

        backend.release(retained).unwrap();
        assert_eq!(backend.request_accounting(), (5, [3, 2]), "peer={peer}");
        assert!(backend.release(retained).is_err(), "released once");
        for slot in slots.into_iter().chain([fork]) {
            backend.release(slot).unwrap();
        }
        assert_eq!(backend.request_accounting(), (0, [0, 0]), "peer={peer}");
    }
}

/// A fork whose drafter half fails gives its target slot back: the
/// backend can still fill every remaining slot.
#[test]
fn batched_mtp_backend_failed_drafter_fork_releases_the_target_slot() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    let source = backend.admit().unwrap();
    let stale = backend.admit().unwrap();
    backend.release(stale).unwrap();
    // The target half forks, the drafter half rejects the stale handle.
    let mixed = crate::serve::BatchedMtpSlot {
        target: source.target,
        drafter: stale.drafter,
    };
    assert!(backend.fork(mixed).is_err());
    let rest: Vec<_> = std::iter::from_fn(|| backend.admit().ok()).collect();
    assert_eq!(rest.len(), MAX_REQUESTS - 1);
    for slot in rest {
        backend.release(slot).unwrap();
    }
    backend.release(source).unwrap();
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

/// A request sized right at the batched validation limit must run to its
/// cap without the final (wasted) draft chain stepping past `max_context`:
/// with every draft accepted the drafter reaches prompt + max_tokens +
/// 2K - 3, so validation reserves max(K, 2K - 2) positions (Unit III
/// review finding 1; reserving only K killed the engine at 64/K=4).
#[test]
fn batched_mtp_request_at_the_context_limit_finishes() {
    use super::mtp::MtpDrafter;
    use crate::serve::engine::{BatchEvent, BatchedEngine, BatchedMtpBackend, BatchedScheduler};
    const CONTEXT: usize = 64;
    const K: usize = 4;
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let directory = kernels();
    let qsa = qsa_kernels();
    let package0 = hybrid_package_through(23, true);
    let ple_dir = embedding_directory();
    let executor0 = load_with(
        ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            max_context: Some(CONTEXT),
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_with(
        ctx1,
        &rank1_package(),
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            max_context: Some(CONTEXT),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let probe = generator.peer_access().unwrap();
    generator
        .configure_payload(generate::PpPeerRequest::Off, Some(probe))
        .unwrap();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        max_context: Some(CONTEXT),
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(ctx1, &directory);
    let mut executor = load_with(ctx1, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let drafter = MtpDrafter::new(executor, host)
        .unwrap()
        .into_batched()
        .unwrap();
    let backend = BatchedMtpBackend::new(generator, drafter, K).unwrap();
    // No EOS id is ever produced by the mock (argmax 0), and mock drafts are
    // 0 too, so every round accepts all K drafts.
    let mut engine = BatchedScheduler::new(backend, 2, 80, CONTEXT, vec![-1]);
    // 9 + 52 + 3 = 64 and (52 - 1) % (K + 1) == 1: the last round has one
    // token of budget left, reaches exact context 64 during verify, and skips
    // the next draft chain upon completing.
    let prompt: Vec<i64> = vec![1, 2, 3, 4, 5, 6, 1, 2, 3];
    let reserve = K - 1;
    let max_tokens = CONTEXT - prompt.len() - reserve;
    assert!(engine.validate(prompt.len(), max_tokens + 1).is_err());
    engine.submit(1, prompt, max_tokens).unwrap();
    let mut events = Vec::new();
    let mut steps = 0;
    while !engine.is_idle() {
        engine.step(&mut events).unwrap();
        steps += 1;
        assert!(steps < 1000, "scheduler did not go idle");
    }
    let tokens = events
        .iter()
        .filter(|event| matches!(event, BatchEvent::Token { id: 1, .. }))
        .count();
    assert_eq!(tokens, max_tokens);
    assert!(events.contains(&BatchEvent::Finished { id: 1, stop: false }));
}

/// Free slots, counted by admitting until the generator refuses.
fn free_batched_slots(generator: &mut generate::BatchedGenerator<'_, '_>) -> usize {
    let mut held = Vec::new();
    while let Ok(request) = generator.admit() {
        held.push(request);
    }
    let free = held.len();
    for request in held {
        generator.release(request).unwrap();
    }
    free
}

#[test]
fn batched_generator_fork_failures_leak_no_slot() {
    let (ctx0, ctx1) = contexts();
    let mut generator = batched_test_generator(&ctx0, &ctx1, false, false);
    let source = generator.admit().unwrap();
    generator.prefill_chunk(source, &[1, 2, 3]).unwrap();
    let free = free_batched_slots(&mut generator);
    assert_eq!(free, MAX_REQUESTS - 1);

    // No free slot.
    let held: Vec<_> = (0..free).map(|_| generator.admit().unwrap()).collect();
    assert!(matches!(
        generator.fork(source),
        Err(ExecutorError::SlotExhausted)
    ));
    for request in held {
        generator.release(request).unwrap();
    }
    assert_eq!(free_batched_slots(&mut generator), free);

    // An injected copy failure.
    mock::fail_once(Operation::CopyDeviceToDevice);
    assert!(generator.fork(source).is_err());
    assert_eq!(free_batched_slots(&mut generator), free);

    // Rank 0 forks, rank 1 rejects a stale handle: rank 0's slot is released.
    let stale = generator.admit().unwrap();
    generator.release(stale).unwrap();
    let mixed = generate::BatchedRequest {
        rank0: source.rank0,
        rank1: stale.rank1,
    };
    assert!(generator.fork(mixed).is_err());
    assert_eq!(free_batched_slots(&mut generator), free);

    // A stale (released) source.
    assert!(generator.fork(stale).is_err());
    assert_eq!(free_batched_slots(&mut generator), free);

    // A never-prefilled source forks too: no QSA rows to copy.
    let fresh = generator.admit().unwrap();
    let fork = generator.fork(fresh).unwrap();
    assert_eq!(generator.committed_positions(fork).unwrap(), (-1, -1));
    generator.release(fork).unwrap();
    generator.release(fresh).unwrap();

    // The generator still forks afterwards.
    let fork = generator.fork(source).unwrap();
    assert_eq!(generator.committed_positions(fork).unwrap(), (2, 2));
    assert_eq!(free_batched_slots(&mut generator), free - 1);
    generator.release(fork).unwrap();
    generator.release(source).unwrap();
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
    let manifest_path = directory.0.join("manifest.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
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
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    directory
}

fn gdn_cuda_kernels_k8() -> Directory {
    let directory = gdn_cuda_decode_pack();
    let manifest_path = directory.0.join("manifest.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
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

    std::fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    directory
}

#[test]
fn wave_q27_mtp_drafter_skip_ring_write_prevents_ring_clobber_and_rewind_guard_catches_unguarded() {
    mock::reset();
    let k8_layer0 = kernels_with_k8();
    let qsa_dir = qsa_kernels();
    let r1_pkg = rank1_package();
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);
    let ctx = context();

    // Shared lm_head provider for the layer-48 drafter.
    let r1 = load_with(
        &ctx,
        &r1_pkg,
        &k8_layer0,
        &ExecutorOptions {
            final_head: true,
            head_multi: true,
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(256),
            slots: Some(2),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    // 1) Serial MtpDrafter with kernel_timing=true: base_position % 4 == 2, draft_count = 7.
    let d_opts_serial = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        qsa_kernels: Some(qsa_dir.0.clone()),
        max_context: Some(256),
        slots: Some(2),
        max_decode_tokens: Some(8),
        kernel_timing: true,
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let d_host = d_opts_serial.host_tensors.clone().unwrap();
    let mut d_exec_serial = load_with(&ctx, &mtp_pkg, &k8_layer0, &d_opts_serial).unwrap();
    d_exec_serial
        .install_shared_lm_head(r1.shared_lm_head().unwrap())
        .unwrap();
    let mut drafter = super::mtp::MtpDrafter::new(d_exec_serial, d_host.clone()).unwrap();

    // Absorb 3 tokens (positions 0, 1, 2 -> base_position = 2, base % 4 == 2), then draft 7.
    let target_multi_3 = vec![0u16; 3 * HC_WIDTH];
    let round = drafter
        .draft_after_target(&[1, 2, 3], &target_multi_3, 7)
        .unwrap();
    assert_eq!(round.drafts.len(), 7);
    assert_eq!(round.steps.len(), 7);
    assert_eq!(drafter.base_position(), 2);
    assert_eq!(drafter.committed_position().unwrap(), 8);

    // Chained steps 1..=5 use standard `qsa_index_prep` (WRITE_RING = True);
    // step 6 (7th draft, position 8) MUST use `qsa_index_prep/prefill` (WRITE_RING = False)
    // and MUST NOT launch `qsa_ring_snapshot_k8` or `qsa_index_ring_write`.
    for step_idx in 1..=5 {
        let names: Vec<&str> = round.steps[step_idx]
            .timing
            .kernels
            .iter()
            .map(|k| k.name.as_str())
            .collect();
        assert!(
            names.contains(&"qsa_index_prep"),
            "chained step {step_idx} must launch qsa_index_prep (WRITE_RING=True): {names:?}"
        );
        assert!(
            !names.contains(&"qsa_index_prep/prefill"),
            "chained step {step_idx} must not skip ring write: {names:?}"
        );
    }
    let step6_names: Vec<&str> = round.steps[6]
        .timing
        .kernels
        .iter()
        .map(|k| k.name.as_str())
        .collect();
    assert!(
        step6_names.contains(&"qsa_index_prep/prefill"),
        "chained step 6 (7th draft) must launch qsa_index_prep/prefill (WRITE_RING=False): {step6_names:?}"
    );
    assert!(
        !step6_names.contains(&"qsa_index_prep"),
        "chained step 6 must not launch ring-writing qsa_index_prep: {step6_names:?}"
    );
    assert!(
        !step6_names.contains(&"qsa_ring_snapshot_k8")
            && !step6_names.contains(&"qsa_index_ring_write"),
        "chained step 6 must not launch qsa_ring_snapshot_k8 or qsa_index_ring_write: {step6_names:?}"
    );

    // Subsequent absorb rewinds to base=2 (must pass invariant guard!) and closes group {0,1,2,3}.
    let absorb_step = drafter.absorb(&[4], &vec![0u16; HC_WIDTH]).unwrap();
    assert_eq!(drafter.base_position(), 3);
    assert_eq!(drafter.committed_position().unwrap(), 3);
    let absorb_names: Vec<&str> = absorb_step
        .timing
        .kernels
        .iter()
        .map(|k| k.name.as_str())
        .collect();
    assert!(
        absorb_names.contains(&"qsa_index_prep")
            && !absorb_names.contains(&"qsa_index_prep/prefill"),
        "subsequent absorb must use normal ring-writing qsa_index_prep: {absorb_names:?}"
    );
    drafter.release().unwrap();

    // 2) BatchedMtpDrafter with cuda_graph=true: verifies both distinct GraphKey capture/replay
    //    and ring invariant across base_position % 4 == 2 rounds.
    let d_opts_batched = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        qsa_kernels: Some(qsa_dir.0.clone()),
        max_context: Some(256),
        slots: Some(2),
        max_decode_tokens: Some(8),
        cuda_graph: true,
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let mut d_exec_batched = load_with(&ctx, &mtp_pkg, &k8_layer0, &d_opts_batched).unwrap();
    d_exec_batched
        .install_shared_lm_head(r1.shared_lm_head().unwrap())
        .unwrap();
    let mut batched = super::mtp::BatchedMtpDrafter::new(d_exec_batched, d_host).unwrap();
    let req = batched.admit().unwrap();
    // Round 1: absorb 3 tokens -> base_position = 2 (2 % 4 == 2), chain to 7 drafts.
    let drafts1 = batched
        .draft_after_target(req, &[1, 2, 3], &target_multi_3, 7)
        .unwrap();
    assert_eq!(drafts1.len(), 7);
    assert_eq!(batched.base_position(req), 2);
    assert_eq!(batched.committed_position(req).unwrap(), 8);
    assert_eq!(
        batched.executor().slots[req.slot_index()].qsa_ring_max_written,
        7,
        "step 6 must not advance qsa_ring_max_written past base+5=7"
    );
    // Graph buckets: absorb(3), chained(1, skip=false), chained(1, skip=true) -> 3 distinct buckets.
    assert_eq!(batched.executor().graph_bucket_count(), 3);
    assert!(
        batched
            .executor()
            .graphs
            .keys()
            .any(|k| k.tokens_per_request == 1 && !k.qsa_skip_ring_write)
            && batched
                .executor()
                .graphs
                .keys()
                .any(|k| k.tokens_per_request == 1 && k.qsa_skip_ring_write),
        "GraphKey must separate qsa_skip_ring_write=false and true"
    );

    // Round 2: absorb 4 more tokens (rewind to 2 -> commit positions 3,4,5,6 -> base_position = 6,
    // also 6 % 4 == 2!) and chain to 7 drafts again (positions 7..=12).
    let target_multi_4 = vec![0u16; 4 * HC_WIDTH];
    let drafts2 = batched
        .draft_after_target(req, &[4, 5, 6, 7], &target_multi_4, 7)
        .unwrap();
    assert_eq!(drafts2.len(), 7);
    assert_eq!(batched.base_position(req), 6);
    assert_eq!(batched.committed_position(req).unwrap(), 12);
    assert_eq!(
        batched.executor().slots[req.slot_index()].qsa_ring_max_written,
        11,
        "round 2 step 6 must keep qsa_ring_max_written at base+5=11 (< open_start+8=12)"
    );
    // Subsequent absorb rewinds cleanly to 6 and commits position 7.
    batched.absorb(req, &[1], &vec![0u16; HC_WIDTH]).unwrap();
    assert_eq!(batched.base_position(req), 7);
    assert_eq!(
        batched.executor().slots[req.slot_index()].qsa_ring_max_written,
        7
    );
    batched.release(req).unwrap();

    // 3) Unguarded 6-step ring-writing sequence at base_position % 4 == 2 MUST be rejected by rewind().
    let mut raw_exec = load_with(&ctx, &mtp_pkg, &k8_layer0, &d_opts_serial).unwrap();
    raw_exec
        .install_shared_lm_head(r1.shared_lm_head().unwrap())
        .unwrap();
    let raw_req = raw_exec.acquire().unwrap();
    raw_exec.initialize_fresh(raw_req).unwrap();

    // Absorb 3 tokens -> position = 2 (base % 4 == 2).
    let make_glue_decode = |req: Request, n: usize| DecodeRequest {
        request: req,
        tokens_bf16: Vec::new(),
        token_ids: Vec::new(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: Some(MtpGlueInput {
            normed_embed_bf16: vec![0u16; n * HIDDEN_SIZE],
            hidden: MtpHidden::HostNormed(vec![0u16; n * HC_WIDTH]),
        }),
        device_inputs: false,
    };
    raw_exec
        .step_generation_timed(&[make_glue_decode(raw_req, 3)])
        .unwrap();
    raw_exec.commit(raw_req, 2).unwrap();
    assert_eq!(raw_exec.committed_position(raw_req).unwrap(), 2);
    assert_eq!(raw_exec.slots[raw_req.slot_index()].qsa_ring_max_written, 2);

    // Run 6 unguarded 1-token steps (positions 3..=8) WITHOUT set_qsa_skip_ring_write(true).
    for expected_pos in 3i64..=8 {
        raw_exec
            .step_generation_timed(&[make_glue_decode(raw_req, 1)])
            .unwrap();
        raw_exec.commit(raw_req, 0).unwrap();
        assert_eq!(raw_exec.committed_position(raw_req).unwrap(), expected_pos);
        assert_eq!(
            raw_exec.slots[raw_req.slot_index()].qsa_ring_max_written,
            expected_pos
        );
    }

    // Rewind to base=2 (open_start=0, open_start+8=8 <= qsa_ring_max_written=8) MUST fail!
    let err = raw_exec.rewind(raw_req, 2).unwrap_err();
    assert!(
        matches!(err, ExecutorError::InvalidBatch(ref msg) if msg.contains("QSA ring clobber")),
        "expected QSA ring clobber InvalidBatch error, got {err:?}"
    );
    // Position remains unchanged after rejected rewind; closed group (pos=3, (3+1)%4==0) rewinds cleanly.
    assert_eq!(raw_exec.committed_position(raw_req).unwrap(), 8);
    raw_exec.rewind(raw_req, 3).unwrap();
    assert_eq!(raw_exec.committed_position(raw_req).unwrap(), 3);
    assert_eq!(raw_exec.slots[raw_req.slot_index()].qsa_ring_max_written, 3);
    raw_exec.release(raw_req).unwrap();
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
        tree_mode: false,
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
        tree_mode: false,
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

fn gdn_cuda_kernels_k8_batch_commit() -> Directory {
    let directory = gdn_cuda_kernels_k8();
    let manifest_path = directory.0.join("manifest.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let list = doc["kernels"].as_array_mut().unwrap();
    let base = list[0].clone();
    list.push(serde_json::json!({
        "name": "gdn_batch_commit_restore_cuda",
        "entry_symbol": "gdn_batch_commit_restore_cuda",
        "arguments": [
            {"name": "gdn_snap_ptrs", "type": "*u64"},
            {"name": "gdn_conv_ptrs", "type": "*u64"},
            {"name": "qsa_snap_ptrs", "type": "*u64"},
            {"name": "qsa_ring_ptrs", "type": "*u64"},
            {"name": "gdn_slots", "type": "u64"},
            {"name": "gdn_accepted", "type": "u64"},
            {"name": "qsa_pack0", "type": "u64"},
            {"name": "qsa_pack1", "type": "u64"},
            {"name": "qsa_pack2", "type": "u64"},
            {"name": "qsa_pack3", "type": "u64"},
            {"name": "num_gdn_layers", "type": "i32"},
            {"name": "gdn_restores", "type": "i32"},
            {"name": "num_qsa_layers", "type": "i32"},
            {"name": "qsa_restores", "type": "i32"},
            {"name": "snapshot_tokens", "type": "i32"}
        ],
        "hidden_arguments": [],
        "constexprs": {
            "CONV_DIM": 10240,
            "STATE_LEN": 7,
            "INDEX_DIM": 128,
            "RING": 8
        },
        "num_warps": 4,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(80, B, 1)",
        "cubin": base["cubin"],
        "sha256": base["sha256"]
    }));
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    directory
}

#[test]
fn wave_d4_deferred_rank0_commit_overlap_and_error_safety() {
    let (ctx0, ctx1) = contexts();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let k8_layer0 = kernels_with_k8();
    let batch_k8_gdn = gdn_cuda_kernels_k8_batch_commit();
    let qsa_dir = qsa_kernels();
    let ple_dir = embedding_directory();

    let executor0 = load_with(
        &ctx0,
        &package0,
        &k8_layer0,
        &ExecutorOptions {
            pipeline_payload: true,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_cuda_kernels: Some(batch_k8_gdn.0.clone()),
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(256),
            slots: Some(4),
            max_decode_tokens: Some(8),
            fast_commit: true,
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_with(
        &ctx1,
        &package1,
        &k8_layer0,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_cuda_kernels: Some(batch_k8_gdn.0.clone()),
            qsa_kernels: Some(qsa_dir.0.clone()),
            final_head: true,
            head_multi: true,
            max_context: Some(256),
            slots: Some(4),
            max_decode_tokens: Some(8),
            fast_commit: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    assert!(generator.fast_commit());
    let req = generator.admit().unwrap();
    let next_tok = generator.prefill_chunk(req, &[1, 2, 3]).unwrap();

    // Verify with deferred rank-0 commit: rank 1 commits immediately, rank 0 is deferred,
    // rank0_ngram_context & committed_positions preview the exact post-commit state!
    let drafts = [0i32, 0, 0, 0, 0, 0];
    let (outcomes, timing) = generator
        .verify_step_timed_defer_rank0(&[(req, i64::from(next_tok), &drafts)], &[])
        .unwrap();
    assert!(generator.has_deferred_rank0_commit());
    assert_eq!(timing.commit_rank0_seconds, 0.0);
    let preview_ctx = generator.rank0_ngram_context(req).unwrap();
    let (pos0_before, pos1_before) = generator.committed_positions(req).unwrap();
    assert_eq!(pos0_before, pos1_before);
    assert!(
        generator.has_deferred_rank0_commit(),
        "previewing ngram_context must not flush deferred rank0 commit"
    );

    // Flushing deferred rank-0 commit enqueues 1 single gdn_batch_commit_restore_cuda launch!
    mock::clear_launches();
    let _secs = generator.flush_deferred_rank0_commit().unwrap();
    assert!(!generator.has_deferred_rank0_commit());
    let flush_launches = mock::launches();
    assert_eq!(flush_launches.len(), 1);
    assert_eq!(flush_launches[0].name, "gdn_batch_commit_restore_cuda");
    assert_eq!(
        generator.rank0_ngram_context(req).unwrap(),
        preview_ctx,
        "post-flush ngram_context must match pre-flush preview bit-for-bit"
    );
    assert_eq!(
        generator.committed_positions(req).unwrap(),
        (pos0_before, pos1_before)
    );

    // Auto-flush safety: defer rank-0 commit, then call release() directly -> auto-flushes cleanly!
    let bonus = i64::from(outcomes[0].accepted.bonus);
    let _ = generator
        .verify_step_timed_defer_rank0(&[(req, bonus, &drafts)], &[])
        .unwrap();
    assert!(generator.has_deferred_rank0_commit());
    generator.release(req).unwrap();
    assert!(!generator.has_deferred_rank0_commit());
}

#[test]
fn wave_d13b_batched_mtp_backend_c1_deep_drafts() {
    use crate::serve::engine::{BatchBackend, BatchPrefillInput, BatchedMtpBackend};

    mock::reset();
    let k8_layer0 = kernels_with_k8();
    let k8_gdn_cuda = gdn_cuda_kernels_k8();
    let qsa_dir = qsa_kernels();
    let embed_dir = embedding_directory();
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));

    let make_backend = |c1_drafts: Option<usize>,
                        deep_drafts: Option<usize>,
                        deep_context: usize|
     -> Result<BatchedMtpBackend, String> {
        let r0 = load_with(
            ctx0,
            &r0_pkg,
            &k8_layer0,
            &ExecutorOptions {
                pipeline_payload: true,
                gdn_kernels: GdnKernels::CudaWarp,
                gdn_decode_fast: true,
                gdn_cuda_kernels: Some(k8_gdn_cuda.0.clone()),
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(256),
                slots: Some(4),
                max_decode_tokens: Some(8),
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        let r1 = load_with(
            ctx1,
            &r1_pkg,
            &k8_layer0,
            &ExecutorOptions {
                final_head: true,
                head_multi: true,
                gdn_kernels: GdnKernels::CudaWarp,
                gdn_decode_fast: true,
                gdn_cuda_kernels: Some(k8_gdn_cuda.0.clone()),
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(256),
                slots: Some(4),
                max_decode_tokens: Some(8),
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let d_opts = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(256),
            slots: Some(4),
            max_decode_tokens: Some(8),
            ..ple_options(&mtp_pkg, &glue_dir)
        };
        let d_host = d_opts.host_tensors.clone().unwrap();
        let mut d_exec = load_with(ctx1, &mtp_pkg, &k8_layer0, &d_opts).unwrap();
        d_exec
            .install_shared_lm_head(r1.shared_lm_head().unwrap())
            .unwrap();
        let drafter = super::mtp::BatchedMtpDrafter::new(d_exec, d_host).unwrap();
        let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
        generator.set_overlap_prefill(true).unwrap();

        Ok(BatchedMtpBackend::new(generator, drafter, 4)?
            .with_c1_draft_count(c1_drafts)?
            .with_c1_deep_drafts(deep_drafts, deep_context)?
            .with_pipeline_mtp(true))
    };

    // Builder validation: requires c1_draft_count, 1 <= deep <= c1, deep_context >= 1,
    // and rejects combining with c1_adaptive_ema.
    assert!(make_backend(None, Some(4), 24).is_err());
    assert!(make_backend(Some(7), Some(0), 24).is_err());
    assert!(make_backend(Some(6), Some(7), 24).is_err());
    assert!(make_backend(Some(7), Some(4), 0).is_err());
    assert!(
        make_backend(Some(7), Some(4), 24)
            .unwrap()
            .with_c1_adaptive_ema(true)
            .is_err()
    );

    let make_verify_rows = |drafts: &[i32], want_accept: usize| -> Vec<i32> {
        let k = drafts.len();
        let acc = want_accept.min(k);
        let mut rows = vec![0i32; k + 1];
        rows[..acc].copy_from_slice(&drafts[..acc]);
        rows[acc] = if acc < k {
            (drafts[acc] + 1) & 7
        } else {
            (drafts[k - 1] + 3) & 7
        };
        rows
    };

    let mut backend = make_backend(Some(7), Some(4), 24).unwrap();
    assert!(backend.mtp_pipeline_enabled());
    assert!(backend.prefill_overlap_enabled());
    assert!(backend.variable_draft_lengths());

    // (1) Short solo c1 (prompt=4 < 24): stays on c1_drafts=7 across prefill + pipelined decode,
    //     then crosses threshold=24 mid-generation and transitions cleanly 7 -> 4 without
    //     breaking in-flight PendingVerify::rows - 1!
    let slot_short = backend.admit().unwrap();
    let (mut tok_s, mut drafts_s) = backend
        .prefill_chunk_mtp(slot_short, &[1, 2, 3, 4], None, true)
        .unwrap();
    assert_eq!(drafts_s.len(), 7, "short solo c1 prefill must draft k=7");

    let mut verified_lens = Vec::new();
    let mut drafted_lens = Vec::new();
    // Run 6 pipelined rounds accepting 4 drafts (+1 bonus = 5 tokens/round):
    // pos advances 4 -> 9 -> 14 -> 19 -> 24 -> 29 -> 34.
    for _ in 0..6 {
        let staged_len = drafts_s.len();
        let want_acc = 4.min(staged_len);
        assert!(!backend.mtp_pipeline_pending());
        let before = backend.stats();
        let verify_rows = make_verify_rows(&drafts_s, want_acc);
        queue_verify_argmax(backend.generator(), &verify_rows);
        let out = backend
            .mtp_round_pipelined(&[(slot_short, i64::from(tok_s), drafts_s.clone())], &[])
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, slot_short);
        assert_eq!(out[0].1.accepted, want_acc);
        let after = backend.stats();
        assert_eq!(
            (after.drafted_tokens - before.drafted_tokens) as usize,
            staged_len,
            "mid-generation transition must verify exact staged PendingVerify::rows - 1"
        );
        verified_lens.push(staged_len);
        drafted_lens.push(out[0].1.next_drafts.len());
        tok_s = *out[0].1.emitted.last().unwrap();
        drafts_s = out[0].1.next_drafts.clone();
    }
    assert_eq!(verified_lens[0], 7);
    assert_eq!(verified_lens[1], 7);
    assert_eq!(verified_lens[2], 7);
    assert_eq!(
        *drafted_lens.last().unwrap(),
        4,
        "after crossing threshold=24 solo c1 must draft k=4, got {drafted_lens:?}"
    );
    assert!(
        verified_lens.contains(&7) && verified_lens.contains(&4),
        "crossing run must verify both k=7 (before) and k=4 (after), got {verified_lens:?}"
    );
    let first_deep = drafted_lens
        .iter()
        .position(|&k| k == 4)
        .expect("must transition to deep drafts k=4");
    assert!(
        drafted_lens[..first_deep].iter().all(|&k| k == 7)
            && drafted_lens[first_deep..].iter().all(|&k| k == 4),
        "transition must be monotonic 7 -> 4 with zero bouncing: {drafted_lens:?}"
    );
    backend.release(slot_short).unwrap();

    // (2) Deep solo c1 (prompt=24 >= 24) via prefill_chunk_mtp:
    //     immediately drafts k=4 right from post-prefill (ZERO wasted k=7 rounds!)
    //     and stays on k=4 across pipelined decode + mtp_pipeline_drain.
    let slot_deep = backend.admit().unwrap();
    let deep_prompt: Vec<i64> = (1..=24).map(|i| (i % 7) + 1).collect();
    let (mut tok_d, mut drafts_d) = backend
        .prefill_chunk_mtp(slot_deep, &deep_prompt, None, true)
        .unwrap();
    assert_eq!(
        drafts_d.len(),
        4,
        "deep solo c1 prefill_chunk_mtp must immediately draft k=4 (zero wasted k=7 rounds)"
    );
    for _ in 0..2 {
        queue_verify_argmax(backend.generator(), &make_verify_rows(&drafts_d, 2));
        let out = backend
            .mtp_round_pipelined(&[(slot_deep, i64::from(tok_d), drafts_d.clone())], &[])
            .unwrap();
        assert_eq!(out[0].1.next_drafts.len(), 4);
        tok_d = *out[0].1.emitted.last().unwrap();
        drafts_d = out[0].1.next_drafts.clone();
    }
    queue_verify_argmax(backend.generator(), &make_verify_rows(&drafts_d, 1));
    let solo = backend
        .mtp_round_pipelined(&[(slot_deep, i64::from(tok_d), drafts_d)], &[])
        .unwrap();
    assert_eq!(solo[0].1.next_drafts.len(), 4);
    assert!(backend.mtp_pipeline_drain().unwrap().is_empty());
    backend.release(slot_deep).unwrap();

    // (3) Deep solo c1 via overlapped prefill (prefill_overlapped_with_hint + prefill_drain):
    //     2 chunks of 14 tokens (total 28 >= 24) -> prefill_drain MUST immediately see
    //     post-prefill pos=28 >= 24 and draft k=4 on round 1!
    let slot_ov = backend.admit().unwrap();
    let chunk0: Vec<i64> = (1..=14).map(|i| (i % 7) + 1).collect();
    let chunk1: Vec<i64> = (15..=28).map(|i| (i % 7) + 1).collect();
    backend
        .prefill_overlapped_with_hint(
            &[BatchPrefillInput {
                slot: slot_ov,
                token_ids: &chunk0,
                next_first: Some(chunk1[0]),
                want_drafts: false,
            }],
            false,
            Some((slot_ov, &chunk1)),
        )
        .unwrap();
    backend
        .prefill_overlapped_with_hint(
            &[BatchPrefillInput {
                slot: slot_ov,
                token_ids: &chunk1,
                next_first: None,
                want_drafts: true,
            }],
            false,
            None,
        )
        .unwrap();
    let ov_outcomes = backend.prefill_drain().unwrap();
    assert_eq!(ov_outcomes.len(), 1);
    assert_eq!(
        ov_outcomes[0].drafts.len(),
        4,
        "overlapped prefill_drain on deep solo c1 must immediately draft k=4 with zero wasted k=7 rounds"
    );
    backend.release(slot_ov).unwrap();

    // (4) c2+ stays 100% untouched on draft_count=4 (use deep_drafts=3 != 4 != 7 to prove
    //     c2+ ignores both c1_drafts=7 and c1_deep_drafts=3 at short AND deep positions!).
    let mut backend_c2 = make_backend(Some(7), Some(3), 16).unwrap();
    let slot_1 = backend_c2.admit().unwrap();
    let slot_2 = backend_c2.admit().unwrap();
    let short_p = [1i64, 2, 3, 4];
    let deep_p: Vec<i64> = (1..=20).map(|i| (i % 7) + 1).collect();
    let (mut tok_1, mut drafts_1) = backend_c2
        .prefill_chunk_mtp(slot_1, &short_p, None, true)
        .unwrap();
    let (mut tok_2, mut drafts_2) = backend_c2
        .prefill_chunk_mtp(slot_2, &deep_p, None, true)
        .unwrap();
    assert_eq!(drafts_1.len(), 4, "c2 short prefill must stay on mtp=4");
    assert_eq!(drafts_2.len(), 4, "c2 deep prefill must stay on mtp=4");

    let fill = backend_c2
        .mtp_round_pipelined(
            &[
                (slot_1, i64::from(tok_1), drafts_1.clone()),
                (slot_2, i64::from(tok_2), drafts_2.clone()),
            ],
            &[],
        )
        .unwrap();
    assert!(fill.is_empty());
    for want_acc in [3usize, 1usize] {
        let staged = if backend_c2.mtp_pipeline_pending_contains(slot_1) {
            &drafts_1
        } else {
            &drafts_2
        };
        queue_verify_argmax(backend_c2.generator(), &make_verify_rows(staged, want_acc));
        let out = backend_c2
            .mtp_round_pipelined(
                &[
                    (slot_1, i64::from(tok_1), drafts_1.clone()),
                    (slot_2, i64::from(tok_2), drafts_2.clone()),
                ],
                &[],
            )
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].1.next_drafts.len(),
            4,
            "c2+ pipelined step must stay untouched on draft_count=4"
        );
        if out[0].0 == slot_1 {
            tok_1 = *out[0].1.emitted.last().unwrap();
            drafts_1 = out[0].1.next_drafts.clone();
        } else {
            assert_eq!(out[0].0, slot_2);
            tok_2 = *out[0].1.emitted.last().unwrap();
            drafts_2 = out[0].1.next_drafts.clone();
        }
    }
    let staged = if backend_c2.mtp_pipeline_pending_contains(slot_1) {
        &drafts_1
    } else {
        &drafts_2
    };
    queue_verify_argmax(backend_c2.generator(), &make_verify_rows(staged, 2));
    let drained_c2 = backend_c2.mtp_pipeline_drain().unwrap();
    assert_eq!(drained_c2.len(), 1);
    assert_eq!(drained_c2[0].1.next_drafts.len(), 4);
    backend_c2.release(slot_1).unwrap();
    backend_c2.release(slot_2).unwrap();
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
fn wave_v2a_gdn_linear_conv_window_commit_lifecycle() {
    use crate::executor::tree_spec::{MtpTreeConfig, MtpTreeTopology, TreeSpec};

    let ctx = context();
    let k8_layer0 = kernels_with_k8();
    let gdn_dir = Directory::new();
    gdn_cuda::write_mock_pack_with_tree(&gdn_dir.0);
    let qsa_cuda_dir = Directory::new();
    qsa_cuda::write_mock_pack_with_tree(&qsa_cuda_dir.0);
    let qsa_triton = qsa_kernels();
    let pkg = hybrid_package_through(3, false);
    let embed_dir = embedding_directory();

    let base_opts = ExecutorOptions {
        slots: Some(4),
        max_decode_tokens: Some(8),
        c1_shared_recurrent_k8: true,
        pipeline_payload: true,
        fast_commit: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_kernels: Some(qsa_cuda_dir.0.clone()),
        max_context: Some(8192),
        mtp_tree: MtpTreeConfig {
            enabled: true,
            topology: MtpTreeTopology::DeepAsym,
            branch_threshold: 0.80,
            ..MtpTreeConfig::default()
        },
        ..ple_options(&pkg, &embed_dir)
    };

    // Validation: requires --gdn-decode-fast.
    let err = load_with(
        &ctx,
        &pkg,
        &k8_layer0,
        &ExecutorOptions {
            gdn_decode_fast: false,
            gdn_linear_conv_window_commit: true,
            ..base_opts.clone()
        },
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("--gdn-decode-fast"), "{err}");

    // Legacy gdn_cuda pack without dedicated *_window_cuda entries must be rejected at startup
    // when --gdn-linear-conv-window-commit is enabled (never pass null snapshot_ptr to legacy kernels).
    let legacy_gdn_dir = Directory::new();
    gdn_cuda::write_mock_pack_with_fused_norm(&legacy_gdn_dir.0, false);
    {
        let manifest_path = legacy_gdn_dir.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        manifest["kernels"].as_array_mut().unwrap().retain(|entry| {
            let name = entry["name"].as_str().unwrap_or("");
            name != gdn_cuda::CONV_PREPARE_BA_WINDOW_KERNEL
                && name != gdn_cuda::CONV_PREPARE_BA_K8_WINDOW_KERNEL
        });
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }
    let legacy_err = load_with(
        &ctx,
        &pkg,
        &k8_layer0,
        &ExecutorOptions {
            gdn_cuda_kernels: Some(legacy_gdn_dir.0.clone()),
            gdn_linear_conv_window_commit: true,
            ..base_opts.clone()
        },
    )
    .err()
    .expect("legacy gdn_cuda pack without *_window_cuda must be rejected at startup");
    assert!(
        legacy_err.to_string().contains("rebuild"),
        "expected rebuild hint for legacy gdn_cuda pack, got: {legacy_err}"
    );

    // 0 B VRAM delta vs baseline.
    let baseline = load_with(&ctx, &pkg, &k8_layer0, &base_opts).unwrap();
    let mut exec = load_with(
        &ctx,
        &pkg,
        &k8_layer0,
        &ExecutorOptions {
            gdn_linear_conv_window_commit: true,
            ..base_opts
        },
    )
    .unwrap();
    assert_eq!(
        exec.footprint().total(),
        baseline.footprint().total(),
        "--gdn-linear-conv-window-commit must have exact 0 B VRAM delta"
    );

    let req0 = exec.acquire().unwrap();
    exec.initialize_fresh(req0).unwrap();
    assert_eq!(exec.slots[req0.slot_index()].conv_offset, 0);

    // 1. Multi-round linear decode (T<=5): dispatches dedicated CONV_PREPARE_BA_K8_WINDOW_KERNEL
    //    with snapshot_ptr == 0, conv_accepted tracks conv_offset + 1, and commit_many launches
    //    ZERO gdn_batch_commit_restore_cuda / gdn_restore_conv kernels!
    for (round, (expected_offset, accept)) in [(0usize, 3usize), (3, 4), (4, 1)].iter().enumerate()
    {
        mock::clear_launches();
        let _ = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
        assert_eq!(
            exec.staging.conv_accepted.as_slice().unwrap()[0],
            (*expected_offset + 1) as i32,
            "round {round}: conv_accepted must be conv_offset + 1"
        );
        let conv_launches: Vec<_> = mock::launches()
            .into_iter()
            .filter(|l| l.name == gdn_cuda::CONV_PREPARE_BA_K8_WINDOW_KERNEL)
            .collect();
        assert_eq!(
            conv_launches.len(),
            3,
            "3 GDN layers in hybrid_package_through(3)"
        );
        for l in &conv_launches {
            assert_eq!(
                l.arguments[6], 0,
                "round {round}: linear T<=5 decode must pass snapshot_ptr = nullptr"
            );
        }
        assert!(exec.slots[req0.slot_index()].used_conv_window_commit);

        mock::clear_launches();
        exec.commit(req0, *accept).unwrap();
        let commit_launches = mock::launches();
        assert!(
            commit_launches.iter().all(|l| {
                l.name != gdn_cuda::BATCH_COMMIT_RESTORE_KERNEL
                    && l.name != "gdn_restore_conv"
                    && l.name != "gdn_restore_conv_k8"
            }),
            "round {round}: linear window commit must skip conv restore launches"
        );
        assert_eq!(exec.slots[req0.slot_index()].conv_offset, *accept);
        assert!(!exec.slots[req0.slot_index()].used_conv_window_commit);
    }

    // 2. Abort preserves slot.conv_offset (currently 1) and clears used_conv_window_commit.
    exec.slots[req0.slot_index()]
        .begin_step(StepKind::GenerationDecode)
        .unwrap();
    exec.slots[req0.slot_index()].used_conv_window_commit = true;
    exec.slots[req0.slot_index()].abort_step().unwrap();
    assert_eq!(exec.slots[req0.slot_index()].conv_offset, 1);
    assert!(!exec.slots[req0.slot_index()].used_conv_window_commit);

    // 3. fork() copies conv_offset cleanly to the child slot.
    let req1 = exec.fork(req0).unwrap();
    assert_eq!(
        exec.slots[req1.slot_index()].conv_offset,
        1,
        "fork() must copy conv_offset"
    );
    mock::clear_launches();
    let _ = exec.bench_step_generation(&[decode(req1, 4)]).unwrap();
    assert_eq!(exec.staging.conv_accepted.as_slice().unwrap()[0], 2);
    exec.commit(req1, 2).unwrap();
    assert_eq!(exec.slots[req1.slot_index()].conv_offset, 2);
    exec.release(req1).unwrap();

    // 4. Linear -> Tree -> Linear transition:
    //    Tree verify keeps non-null snapshot_ptr, reads conv_offset + 1, commit_tree restores
    //    into conv[0..3] and resets conv_offset = 0, then next linear step starts at conv_accepted=1.
    let tree = TreeSpec::preset(MtpTreeTopology::DeepAsym);
    let tree_req = DecodeRequest {
        request: req0,
        tokens_bf16: vec![0u16; tree.len * HC_WIDTH],
        token_ids: vec![1, 2, 3, 4, 5, 6, 7, 0],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    mock::clear_launches();
    let _ = exec.step_generation_tree_timed(tree_req, tree).unwrap();
    assert_eq!(
        exec.staging.conv_accepted.as_slice().unwrap()[0],
        2,
        "tree step must read existing conv_offset + 1"
    );
    assert!(!exec.slots[req0.slot_index()].used_conv_window_commit);
    exec.commit_tree(req0, &[0, 1, 2], false).unwrap();
    assert_eq!(
        exec.slots[req0.slot_index()].conv_offset,
        0,
        "commit_tree must reset conv_offset to 0"
    );

    mock::clear_launches();
    let _ = exec.bench_step_generation(&[decode(req0, 5)]).unwrap();
    assert_eq!(exec.staging.conv_accepted.as_slice().unwrap()[0], 1);
    let post_tree_win: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name == gdn_cuda::CONV_PREPARE_BA_K8_WINDOW_KERNEL)
        .collect();
    assert_eq!(post_tree_win.len(), 3);
    for l in &post_tree_win {
        assert_eq!(l.arguments[6], 0);
    }
    exec.commit(req0, 3).unwrap();
    assert_eq!(exec.slots[req0.slot_index()].conv_offset, 3);

    // 4b. Post-launch failure on a window-commit step invalidates the slot so neither a retry
    //     nor fork() can observe overwritten conv history until release().
    let req_abort = exec.fork(req0).unwrap();
    exec.step_kind.set(StepKind::GenerationDecode);
    let abort_err =
        exec.run_timed_with_post_launch(&[decode(req_abort, 5)], None, None, false, |_| {
            Err(ExecutorError::InvalidBatch(
                "synthetic post-launch failure".to_owned(),
            ))
        });
    assert!(abort_err.is_err());
    assert!(
        exec.slots[req_abort.slot_index()].conv_invalidated,
        "post-launch failure on window-commit step must invalidate slot"
    );
    assert!(
        exec.bench_step_generation(&[decode(req_abort, 5)]).is_err(),
        "retrying invalidated slot must be rejected"
    );
    assert!(
        exec.fork(req_abort).is_err(),
        "forking invalidated slot must be rejected"
    );

    // 4c. Batch `[healthy, invalidated]` rejected before mutating healthy slot state (including step()).
    let req_healthy = exec.acquire().unwrap();
    exec.initialize_fresh(req_healthy).unwrap();
    assert!(
        exec.step(&[decode(req_healthy, 1), decode(req_abort, 1)])
            .is_err(),
        "step() with an invalidated slot must fail"
    );
    assert!(
        !exec.slots[req_healthy.slot_index()].is_pending(),
        "healthy slot must not be stranded as StepPending after invalidated batch rejection"
    );
    exec.release(req_healthy).unwrap();
    exec.release(req_abort).unwrap();

    // 4d. Failed 7-token fallback at non-zero conv_offset (3) also overwrites conv[2..6],
    //     so post-launch failure must invalidate the slot even though snapshot_ptr was non-null.
    let req_k7_abort = exec.fork(req0).unwrap();
    assert_eq!(exec.slots[req_k7_abort.slot_index()].conv_offset, 3);
    exec.step_kind.set(StepKind::GenerationDecode);
    let k7_abort_err =
        exec.run_timed_with_post_launch(&[decode(req_k7_abort, 7)], None, None, false, |_| {
            Err(ExecutorError::InvalidBatch(
                "synthetic k7 fallback post-launch failure".to_owned(),
            ))
        });
    assert!(k7_abort_err.is_err());
    assert!(
        exec.slots[req_k7_abort.slot_index()].conv_invalidated,
        "failed 7-token fallback at conv_offset=3 must invalidate slot"
    );
    assert!(
        exec.fork(req_k7_abort).is_err(),
        "forking slot after failed 7-token fallback must be rejected"
    );
    exec.release(req_k7_abort).unwrap();

    // 4e. Public step() pre-launch staging failure (CopyHostToDevice) at conv_offset=3 must
    //     NOT invalidate intact history; post-launch output-download failure (CopyDeviceToHost)
    //     MUST abort pending state, invalidate the slot, and leave it releasable.
    let req_step_fail = exec.fork(req0).unwrap();
    assert_eq!(exec.slots[req_step_fail.slot_index()].conv_offset, 3);
    mock::clear_launches();
    mock::fail_once_with(Operation::CopyHostToDevice, 999);
    assert!(exec.step(&[decode(req_step_fail, 7)]).is_err());
    assert!(
        !exec.slots[req_step_fail.slot_index()].conv_invalidated,
        "pre-launch H2D staging failure in step() must preserve intact conv history"
    );
    assert!(!exec.slots[req_step_fail.slot_index()].is_pending());
    let req_fork_ok = exec.fork(req_step_fail).unwrap();
    exec.release(req_fork_ok).unwrap();

    mock::clear_launches();
    mock::fail_once_with(Operation::CopyDeviceToHost, 999);
    assert!(exec.step(&[decode(req_step_fail, 7)]).is_err());
    assert!(
        exec.slots[req_step_fail.slot_index()].conv_invalidated,
        "post-launch D2H download failure in step() must invalidate overwritten conv history"
    );
    assert!(
        !exec.slots[req_step_fail.slot_index()].is_pending(),
        "post-launch D2H failure in step() must not strand slot as StepPending"
    );
    assert!(exec.fork(req_step_fail).is_err());
    exec.release(req_step_fail).unwrap();

    // 5. k > 4 (token_count = 7 > 5) fallback: passes non-null snapshot_ptr, runs restore on commit,
    //    and resets conv_offset = 0.
    mock::clear_launches();
    let _ = exec.bench_step_generation(&[decode(req0, 7)]).unwrap();
    assert_eq!(exec.staging.conv_accepted.as_slice().unwrap()[0], 4);
    assert!(!exec.slots[req0.slot_index()].used_conv_window_commit);
    let k7_conv: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name == gdn_cuda::CONV_PREPARE_BA_K8_KERNEL)
        .collect();
    assert_eq!(k7_conv.len(), 3);
    for l in &k7_conv {
        assert_ne!(
            l.arguments[6], 0,
            "T=7 > 5 fallback must pass non-null snapshot_ptr"
        );
    }
    mock::clear_launches();
    exec.commit(req0, 6).unwrap();
    assert!(
        mock::launches()
            .iter()
            .any(|l| l.name == gdn_cuda::BATCH_COMMIT_RESTORE_KERNEL),
        "T=7 > 5 commit must run gdn_batch_commit_restore_cuda"
    );
    assert_eq!(
        exec.slots[req0.slot_index()].conv_offset,
        0,
        "T=7 > 5 restore commit must reset conv_offset to 0"
    );
    exec.release(req0).unwrap();
}

#[test]
fn wave_v3_pp_prefill_lossless_pack_vram_transfer_and_fallback() {
    mock::reset();
    let directory = kernels();
    let qsa_dir = qsa_kernels();
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let embed_dir = embedding_directory();
    let router_v17_dir = Directory::new();
    super::router_cuda::write_mock_pack_v17(&router_v17_dir.0);
    let router_legacy_dir = Directory::new();
    super::router_cuda::write_mock_pack(&router_legacy_dir.0);

    // 1) Fail-fast when router_cuda pack lacks bf16_pp_pack_cuda / bf16_pp_unpack_cuda.
    {
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let err = load_with(
            &ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_legacy_dir.0.clone()),
                pp_prefill_lossless_pack: true,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .err()
        .expect("pp_prefill_lossless_pack must fail fast on legacy router_cuda pack");
        assert!(
            err.to_string().contains(router_cuda::BF16_PP_PACK_KERNEL)
                || err.to_string().contains("--pp-prefill-lossless-pack"),
            "{err}"
        );
    }

    // 2) VRAM accounting: 0 B delta when OFF; exact bf16_pp_max_packed_bytes(flat, HC_WIDTH)
    //    on both Rank 0 (peer_packed_send) and Rank 1 (peer_packed_recv) when ON.
    {
        let flat = 128usize;
        let expected_packed_bytes = router_cuda::bf16_pp_max_packed_bytes(flat, HC_WIDTH);
        let (ctx0, ctx1) = contexts();
        let r0_off = load_with(
            &ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                max_step_tokens: Some(flat),
                pp_prefill_lossless_pack: false,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        let mut r0_on = load_with(
            &ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                max_step_tokens: Some(flat),
                pp_prefill_lossless_pack: true,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        assert!(!r0_off.has_peer_lossless_pack());
        assert!(r0_on.has_peer_lossless_pack());
        assert!(r0_off.peer_packed_send_raw_address().is_none());
        assert!(r0_on.peer_packed_send_raw_address().is_some());
        assert_eq!(
            r0_on.footprint().total() - r0_off.footprint().total(),
            expected_packed_bytes,
            "Rank 0 peer_packed_send VRAM delta must be exact"
        );

        let r1_off = load_with(
            &ctx1,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                max_step_tokens: Some(flat),
                pp_prefill_lossless_pack: false,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let mut r1_on = load_with(
            &ctx1,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                max_step_tokens: Some(flat),
                pp_prefill_lossless_pack: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert!(!r1_off.has_peer_lossless_unpack());
        assert!(r1_on.has_peer_lossless_unpack());
        assert!(r1_off.peer_packed_recv_raw_address().is_none());
        assert!(r1_on.peer_packed_recv_raw_address().is_some());
        assert_eq!(
            r1_on.footprint().total() - r1_off.footprint().total(),
            expected_packed_bytes,
            "Rank 1 peer_packed_recv VRAM delta must be exact"
        );

        // 2b) Incompressible fallback: if packed_bytes >= raw_bytes, peer_packed_payload_handle
        //     must return packed_bytes = None pointing to the raw buffer, and Rank 1 must copy
        //     raw bytes directly into scratch.inputs with ZERO bf16_pp_unpack_cuda launches.
        let raw_rows = 4usize;
        let raw_bytes = raw_rows * HC_WIDTH * 2;
        r0_on
            .peer_packed_meta_host
            .as_ref()
            .unwrap()
            .borrow_mut()
            .as_mut_slice()
            .unwrap()[0..4]
            .copy_from_slice(&(raw_bytes as u32).to_le_bytes());
        let req0 = r0_on.acquire().unwrap();
        r0_on.initialize_fresh(req0).unwrap();
        let raw_fallback = r0_on.peer_payload_handle(req0, raw_rows).unwrap();
        let raw_handle = r0_on
            .peer_packed_payload_handle(raw_rows, raw_fallback)
            .unwrap();
        assert_eq!(raw_handle.packed_bytes, None);
        assert_eq!(raw_handle.source, r0_on.streams_a_raw_address());
        mock::clear_launches();
        mock::clear_peer_copies();
        let req1 = r1_on.acquire().unwrap();
        r1_on.initialize_fresh(req1).unwrap();
        let _copy = r1_on
            .copy_peer_payload_handle_into_inputs(raw_handle, raw_rows, false)
            .unwrap();
        assert!(
            !mock::launches()
                .iter()
                .any(|l| l.name == router_cuda::BF16_PP_UNPACK_KERNEL),
            "incompressible raw fallback must NOT launch bf16_pp_unpack_cuda"
        );
        let fallback_copies = mock::peer_copies();
        assert_eq!(fallback_copies.len(), 1);
        assert_eq!(fallback_copies[0].bytes, raw_bytes);
        assert_eq!(
            fallback_copies[0].destination,
            r1_on.scratch.inputs.raw_address()
        );
    }

    // 3) Mock-driver PP=2 prefill transfer across:
    //    - Serial BatchedGenerator::prefill_chunks
    //    - Overlapped BatchedGenerator::prefill_overlapped (both double_buffer=false & true)
    //    Verifies bf16_pp_pack_cuda on Rank 0, reduced-byte cuMemcpyPeerAsync from
    //    peer_packed_send -> peer_packed_recv, and bf16_pp_unpack_cuda on Rank 1.
    for (overlap, double_buffer) in [(false, false), (true, false), (true, true)] {
        let ctx0: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
        let ctx1: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
        let r0 = load_with(
            ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                fast_pipeline_stage: true,
                pp_peer_double_buffer: double_buffer,
                pp_prefill_lossless_pack: true,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        let r1 = load_with(
            ctx1,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                moe_zero_copy_overlap: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                router_cuda_kernels: Some(router_v17_dir.0.clone()),
                fast_pipeline_stage: true,
                pp_peer_double_buffer: false,
                pp_prefill_lossless_pack: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let send_addr = r0.peer_packed_send_raw_address().unwrap();
        let recv_addr = r1.peer_packed_recv_raw_address().unwrap();
        let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
        let probe = generator.peer_access().unwrap();
        generator
            .configure_payload(generate::PpPeerRequest::On, Some(probe))
            .unwrap();
        generator.set_overlap_prefill(overlap).unwrap();

        let req = generator.admit().unwrap();
        let chunk = [1i64, 2, 3, 4];
        let raw_bytes = chunk.len() * HC_WIDTH * 2;
        let num_blocks = router_cuda::bf16_pp_num_blocks(chunk.len(), HC_WIDTH);
        let data_base = router_cuda::bf16_pp_data_base_offset(num_blocks);
        let simulated_packed_bytes = 54_000usize;
        assert!(simulated_packed_bytes >= data_base && simulated_packed_bytes < raw_bytes);
        let mut meta = [0u8; 16];
        meta[0..4].copy_from_slice(&(simulated_packed_bytes as u32).to_le_bytes());
        meta[4..8].copy_from_slice(&(num_blocks as u32).to_le_bytes());
        meta[8..12].copy_from_slice(&(raw_bytes as u32).to_le_bytes());
        meta[12..16].copy_from_slice(&(data_base as u32).to_le_bytes());
        mock::queue_download_contents(send_addr, meta.to_vec());

        mock::clear_launches();
        mock::clear_peer_copies();
        if overlap {
            let input = [generate::PrefillStepInput {
                request: req,
                token_ids: &chunk,
                absorb: None,
                skip_lm_head: false,
            }];
            let _ = generator.prefill_overlapped(None, &input, true, 0).unwrap();
            let _ = generator.prefill_drain(None, 0).unwrap();
        } else {
            let _ = generator.prefill_chunks(&[(req, &chunk)]).unwrap();
        }
        let launches = mock::launches();
        let peer_copies = mock::peer_copies();
        assert!(
            launches
                .iter()
                .any(|l| l.name == router_cuda::BF16_PP_PACK_KERNEL),
            "overlap={overlap} db={double_buffer}: Rank 0 must launch bf16_pp_pack_cuda"
        );
        assert!(
            launches
                .iter()
                .any(|l| l.name == router_cuda::BF16_PP_UNPACK_KERNEL),
            "overlap={overlap} db={double_buffer}: Rank 1 must launch bf16_pp_unpack_cuda"
        );
        assert_eq!(peer_copies.len(), 1);
        assert_eq!(peer_copies[0].source, send_addr);
        assert_eq!(peer_copies[0].destination, recv_addr);
        assert_eq!(
            peer_copies[0].bytes, simulated_packed_bytes,
            "packed peer transfer must copy exact packed byte count (< raw {raw_bytes})"
        );
    }
}

#[test]
fn qsa_v2b_split_histogram_dispatch_and_fused_prep_ring_modes() {
    let ctx = context();
    let package = hybrid_package_through(3, true);
    let layer0 = kernels_with_k8();
    let triton = qsa_kernels();
    let embed = embedding_directory();
    let scores = Directory::new();
    let selector = Directory::new();
    let gdn = Directory::new();
    qsa_scores_cuda::write_mock_pack(&scores.0);
    qsa_cuda::write_mock_pack_with_tree(&selector.0);
    gdn_cuda::write_mock_pack_with_tree(&gdn.0);
    let baseline = ExecutorOptions {
        pipeline_payload: true,
        cuda_graph: true,
        slots: Some(8),
        max_decode_tokens: Some(8),
        max_context: Some(262144),
        c1_shared_recurrent_k8: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn.0.clone()),
        mtp_tree: tree_spec::MtpTreeConfig {
            enabled: true,
            ..Default::default()
        },
        qsa_kernels: Some(triton.0.clone()),
        qsa_cuda_select: true,
        qsa_cuda_select_split: true,
        qsa_cuda_kernels: Some(selector.0.clone()),
        qsa_scores_cuda: true,
        qsa_scores_cuda_decode: true,
        qsa_scores_cuda_kernels: Some(scores.0.clone()),
        qsa_coarse_graph_buckets: true,
        ..ple_options(&package, &embed)
    };
    let bytes = load_with(&ctx, &package, &layer0, &baseline)
        .unwrap()
        .footprint()
        .total();
    let opts = ExecutorOptions {
        qsa_scores_fused_hist: true,
        qsa_visible_tile_loop: true,
        qsa_prep_fused_cuda: true,
        ..baseline
    };
    let mut exec = load_with(&ctx, &package, &layer0, &opts).unwrap();
    assert_eq!(
        exec.footprint().total() - bytes,
        qsa_cuda::QsaCudaSplitScratch::device_bytes_for(qsa_cuda::MAX_SPLIT_ROWS)
            - qsa_cuda::QsaCudaSplitScratch::device_bytes_for(qsa_cuda::LEGACY_MAX_SPLIT_ROWS),
        "--qsa-scores-fused-hist opts into 40-row split scratch (+1,130,880 B) while legacy split stays 16 rows"
    );
    exec.step_kind.set(StepKind::GenerationDecode);
    let layer = exec.layers.iter().position(|&l| l == 3).unwrap();
    let staged = StagedStep {
        tokens: 5,
        qsa_contiguous_full80: false,
        qsa_contiguous_pages: false,
        qsa_uniform_five: false,
        qsa_extended_ring: false,
        qsa_skip_ring_write: false,
        qsa_reuse_selection: false,
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    for (rows, batch, pos, symbol) in [
        (1, 1, 120000, "qsa_index_scores_m1_persist_hist_cuda"),
        (5, 1, 170000, "qsa_index_scores_m8_persist_hist_cuda"),
        (8, 1, 262143, "qsa_index_scores_m8_persist_hist_cuda"),
        (20, 4, 170000, "qsa_index_scores_m16_persist_hist_cuda"),
        (40, 8, 262143, "qsa_index_scores_m16_persist_hist_cuda"),
    ] {
        exec.qsa.as_mut().unwrap().max_position = pos;
        mock::clear_launches();
        exec.launch_qsa(
            layer,
            3,
            StagedStep {
                tokens: rows,
                qsa_extended_ring: rows == 8,
                ..staged
            },
            batch,
        )
        .unwrap();
        let calls = mock::launches();
        let prep = calls
            .iter()
            .find(|l| l.name == qsa_cuda::PREP_KERNEL)
            .unwrap();
        assert_eq!(prep.grid, [rows, 33, 1]);
        assert_eq!(prep.arguments[20], if rows == 8 { 2 } else { 1 });
        assert_eq!(prep.arguments[18] != 0, rows == 8);
        let idx = calls.iter().position(|l| l.name == symbol).unwrap();
        let grid_x = if rows > 8 { rows.div_ceil(16) } else { 1 };
        let wave = ctx.multi_processor_count().unwrap() as u32 * 3;
        assert_eq!(calls[idx].grid, [grid_x, wave / grid_x, 1]);
        assert_eq!(calls[idx + 1].name, qsa_cuda::SELECT_SPLIT_THRESH_KERNEL);
        assert_eq!(calls[idx + 2].name, qsa_cuda::SELECT_SPLIT_COMPACT_KERNEL);
        assert_eq!(calls[idx + 3].name, qsa_cuda::SELECT_SPLIT_FINALIZE_KERNEL);
        assert_eq!(calls[idx].arguments[10], calls[idx + 1].arguments[1]);
        assert!(
            calls
                .iter()
                .all(|l| l.name != qsa_cuda::SELECT_SPLIT_HIST_KERNEL)
        );
    }

    mock::clear_launches();
    exec.launch_qsa(
        layer,
        3,
        StagedStep {
            tree_mode: true,
            ..staged
        },
        1,
    )
    .unwrap();
    let calls = mock::launches();
    let i = calls
        .iter()
        .position(|l| l.name == "qsa_index_scores_m8_persist_cuda")
        .unwrap();
    assert_eq!(calls[i + 1].name, qsa_cuda::TREE_BLOCK_SCORES_KERNEL);
    assert_eq!(calls[i + 2].name, qsa_cuda::SELECT_SPLIT_HIST_KERNEL);
    assert!(calls.iter().all(|l| l.name != qsa_cuda::PREP_KERNEL));

    mock::clear_launches();
    exec.launch_qsa(
        layer,
        3,
        StagedStep {
            qsa_skip_ring_write: true,
            qsa_reuse_selection: true,
            ..staged
        },
        1,
    )
    .unwrap();
    let calls = mock::launches();
    let prep = calls
        .iter()
        .find(|l| l.name == qsa_cuda::PREP_KERNEL)
        .unwrap();
    assert_eq!(prep.arguments[20], 0);
    assert!(
        calls
            .iter()
            .all(|l| !l.name.starts_with("qsa_select") && !l.name.starts_with("qsa_index_scores"))
    );

    exec.qsa.as_mut().unwrap().max_position = 8191;
    mock::clear_launches();
    exec.launch_qsa(layer, 3, staged, 1).unwrap();
    let calls = mock::launches();
    assert!(
        calls
            .iter()
            .any(|l| l.name == "qsa_index_scores_m8_persist_cuda")
    );
    assert!(calls.iter().any(|l| l.name == qsa_cuda::SELECT_KERNEL));

    exec.step_kind.set(StepKind::GenerationPrefill);
    mock::clear_launches();
    exec.launch_qsa_with_cache_only(
        layer,
        3,
        StagedStep {
            tokens: 40,
            ..staged
        },
        1,
        true,
    )
    .unwrap();
    let calls = mock::launches();
    let last = calls.last().unwrap();
    assert_eq!(last.name, qsa_cuda::PREP_KERNEL);
    assert_eq!(last.arguments[20], 3);
    assert!(calls.iter().all(|l| !matches!(
        l.name.as_str(),
        "qsa_index_prep_kernel" | "qsa_index_ring_write_kernel"
    )));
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
fn w2_fast_host_stage_uploads_the_same_drafter_glue_on_consecutive_rounds() {
    let ctx = context();
    let directory = kernels();
    let qsa = qsa_kernels();
    let (host, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let run = |fast| {
        let opts = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            qsa_kernels: Some(qsa.0.clone()),
            fast_host_stage: fast,
            ..ple_options(&package, &host)
        };
        let mut executor = load_with(&ctx, &package, &directory, &opts).unwrap();
        executor
            .install_shared_lm_head(donor_lm_head(&ctx, &directory))
            .unwrap();
        let mut drafter =
            mtp::BatchedMtpDrafter::new(executor, opts.host_tensors.unwrap()).unwrap();
        let r0 = drafter.admit().unwrap();
        let r1 = drafter.admit().unwrap();
        let hidden = vec![0; 2 * HC_WIDTH];
        mock::enable_upload_contents();
        let mut rounds = Vec::new();
        let footprint = drafter.executor().footprint().clone();
        for (a, b) in [([1, 2], [3, 4]), ([3, 2], [1, 4]), ([1, 2], [3, 4])] {
            mock::clear_uploads();
            let embed_target = drafter.executor().scratch.attn_input.address();
            let draft = drafter
                .draft_batched(
                    &[
                        mtp::DraftBatchInput {
                            request: r0,
                            next_token_ids: &a,
                            target_multi: mtp::TargetMulti::Host(&hidden),
                        },
                        mtp::DraftBatchInput {
                            request: r1,
                            next_token_ids: &b,
                            target_multi: mtp::TargetMulti::Host(&hidden),
                        },
                    ],
                    2,
                )
                .unwrap();
            let embed_uploads = mock::uploads()
                .into_iter()
                .zip(mock::upload_contents())
                .filter_map(|(upload, bytes)| (upload.destination == embed_target).then_some(bytes))
                .collect::<Vec<_>>();
            assert_eq!(embed_uploads.len(), 2);
            assert_eq!(embed_uploads[0].len(), 4 * HIDDEN_SIZE * 2);
            rounds.push((draft, embed_uploads));
        }
        (footprint, rounds)
    };
    assert_eq!(run(true), run(false));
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
        tree_mode: false,
        gdn_skip_conv_snapshot: false,
    };
    executor.step_kind.set(StepKind::GenerationPrompt);
    let prompt_key = executor.graph_key(&batch, staged).unwrap();
    assert!(!prompt_key.ple_decode_cuda);
    executor.step_kind.set(StepKind::GenerationDecode);
    let decode_key = executor.graph_key(&batch, staged).unwrap();
    assert!(decode_key.ple_decode_cuda);
    assert_ne!(prompt_key, decode_key);
    let mut tree_staged = staged;
    tree_staged.tree_mode = true;
    let tree_key = executor.graph_key(&batch, tree_staged).unwrap();
    assert!(!tree_key.ple_decode_cuda);
    assert_ne!(decode_key, tree_key);
    assert_ne!(prompt_key, tree_key);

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
mod tree_spec_e2e;

pub(super) fn marlin_dense_kernels() -> Directory {
    let directory = Directory::new();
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
    let mut entries = Vec::new();
    let dense_digest = digest_hex(sha256(b"marlin dense mock cubin").as_bytes());
    // Every GEMM `tools/marlin_dense.py` emits, with its shared-memory size.
    for (name, m8, m_blocks, k, n, threads, shared) in [
        (
            "marlin_dense_u8_m8_k128_n128_t256",
            1,
            1,
            128,
            128,
            256,
            82_944,
        ),
        (
            "marlin_dense_u8_m8_k64_n128_t128",
            1,
            1,
            64,
            128,
            128,
            41_984,
        ),
        (
            "marlin_dense_u8_m8_k128_n64_t128",
            1,
            1,
            128,
            64,
            128,
            49_664,
        ),
        (
            "marlin_dense_u8_m16_k128_n128_t256",
            0,
            1,
            128,
            128,
            256,
            82_944,
        ),
        (
            "marlin_dense_u8_m16_k64_n128_t128",
            0,
            1,
            64,
            128,
            128,
            41_984,
        ),
        (
            "marlin_dense_u8_m16_k128_n64_t128",
            0,
            1,
            128,
            64,
            128,
            49_664,
        ),
        (
            "marlin_dense_u8_m32_k64_n256_t256",
            0,
            2,
            64,
            256,
            256,
            83_968,
        ),
        (
            "marlin_dense_u8_m32_k64_n128_t128",
            0,
            2,
            64,
            128,
            128,
            50_176,
        ),
        (
            "marlin_dense_u8_m32_k128_n64_t128",
            0,
            2,
            128,
            64,
            128,
            66_048,
        ),
        (
            "marlin_dense_u8_m48_k64_n256_t256",
            0,
            3,
            64,
            256,
            256,
            92_160,
        ),
        (
            "marlin_dense_u8_m48_k64_n128_t128",
            0,
            3,
            64,
            128,
            128,
            58_368,
        ),
        (
            "marlin_dense_u8_m48_k128_n64_t128",
            0,
            3,
            128,
            64,
            128,
            82_432,
        ),
        (
            "marlin_dense_u8_m64_k64_n256_t256",
            0,
            4,
            64,
            256,
            256,
            100_352,
        ),
        (
            "marlin_dense_u8_m64_k64_n128_t128",
            0,
            4,
            64,
            128,
            128,
            66_560,
        ),
        (
            "marlin_dense_u8_m64_k128_n64_t128",
            0,
            4,
            128,
            64,
            128,
            98_816,
        ),
    ] {
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": gemm_arguments.clone(),
            "hidden_arguments": [], "constexprs": {
                "M_BLOCK_8": m8, "M_BLOCKS": m_blocks, "THREAD_K": k, "THREAD_N": n,
                "THREADS": threads, "STAGES": 4, "PER_CHANNEL": 1
            },
            "num_warps": threads / 32, "num_stages": 4,
            "shared_memory_bytes": shared, "grid": "(1, 1, 1)",
            "cubin": "marlin_dense.cubin", "sha256": dense_digest.clone()
        }));
    }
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
    std::fs::write(
        directory.0.join("manifest.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "format": "sm80-cuda-kernels/v1",
            "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
            "kernels": entries
        }))
        .unwrap(),
    )
    .unwrap();
    directory
}

pub(super) fn marlin_dense_kernels_with_fast_decode() -> Directory {
    let dir = marlin_dense_kernels_with_quantizer();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let dense_template = entries
        .iter()
        .find(|entry| entry["name"] == "marlin_dense_u8_m8_k64_n128_t128")
        .unwrap()
        .clone();
    let gemm_arguments = dense_template["arguments"].clone();
    let dense_digest = dense_template["sha256"].clone();
    for (name, k, n, threads, shared) in [
        ("marlin_dense_u8_m8_k64_n128_t128_s3", 64, 128, 128, 31_488),
        ("marlin_dense_u8_m8_k64_n64_t128_s3", 64, 64, 128, 18_816),
        ("marlin_dense_u8_m8_k64_n256_t128_s3", 64, 256, 128, 56_832),
        ("marlin_dense_u8_m8_k128_n64_t128_s3", 128, 64, 128, 37_248),
    ] {
        entries.push(serde_json::json!({
            "name": name,
            "entry_symbol": name,
            "arguments": gemm_arguments,
            "hidden_arguments": [],
            "constexprs": {
                "M_BLOCK_8": 1,
                "M_BLOCKS": 1,
                "THREAD_K": k,
                "THREAD_N": n,
                "THREADS": threads,
                "STAGES": 3,
                "PER_CHANNEL": 1
            },
            "num_warps": threads / 32,
            "num_stages": 3,
            "shared_memory_bytes": shared,
            "grid": "(1, 1, 1)",
            "cubin": "marlin_dense.cubin",
            "sha256": dense_digest
        }));
    }
    assert_eq!(entries.len(), 24);
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
}

pub(super) fn marlin_dense_kernels_with_n32_decode() -> Directory {
    let dir = marlin_dense_kernels_with_fast_decode();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let dense_template = entries
        .iter()
        .find(|entry| entry["name"] == "marlin_dense_u8_m8_k128_n64_t128_s3")
        .unwrap()
        .clone();
    let gemm_arguments = dense_template["arguments"].clone();
    let dense_digest = dense_template["sha256"].clone();
    for (name, m8, m_blocks, shared) in [
        ("marlin_dense_u8_m8_k128_n32_t128_s3", 1, 1, 24_768),
        ("marlin_dense_u8_m16_k128_n32_t128_s3", 0, 1, 24_768),
        ("marlin_dense_u8_m32_k128_n32_t128_s3", 0, 2, 37_056),
    ] {
        entries.push(serde_json::json!({
            "name": name,
            "entry_symbol": name,
            "arguments": gemm_arguments,
            "hidden_arguments": [],
            "constexprs": {
                "M_BLOCK_8": m8,
                "M_BLOCKS": m_blocks,
                "THREAD_K": 128,
                "THREAD_N": 32,
                "THREADS": 128,
                "STAGES": 3,
                "PER_CHANNEL": 1
            },
            "num_warps": 4,
            "num_stages": 3,
            "shared_memory_bytes": shared,
            "grid": "(1, 1, 1)",
            "cubin": "marlin_dense.cubin",
            "sha256": dense_digest
        }));
    }
    assert_eq!(entries.len(), 27);
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
}

pub(super) fn marlin_dense_kernels_with_sk4_decode() -> Directory {
    let dir = marlin_dense_kernels_with_n32_decode();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let dense_template = entries
        .iter()
        .find(|entry| entry["name"] == "marlin_dense_u8_m8_k128_n64_t128_s3")
        .unwrap()
        .clone();
    let gemm_arguments = dense_template["arguments"].clone();
    let dense_digest = dense_template["sha256"].clone();
    let name = "marlin_dense_u8_m8_k128_n64_t128_s3_sk4";
    entries.push(serde_json::json!({
        "name": name,
        "entry_symbol": name,
        "arguments": gemm_arguments,
        "hidden_arguments": [],
        "constexprs": {
            "M_BLOCK_8": 1,
            "M_BLOCKS": 1,
            "THREAD_K": 128,
            "THREAD_N": 64,
            "THREADS": 128,
            "STAGES": 3,
            "PER_CHANNEL": 1
        },
        "num_warps": 4,
        "num_stages": 3,
        "shared_memory_bytes": 37_248,
        "grid": "(1, 1, 1)",
        "cubin": "marlin_dense.cubin",
        "sha256": dense_digest
    }));
    assert_eq!(entries.len(), 28);
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
}

pub(super) fn marlin_dense_kernels_with_p1() -> Directory {
    let dir = marlin_dense_kernels_with_sk4_decode();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let dense_template = entries
        .iter()
        .find(|entry| entry["name"] == "marlin_dense_u8_m8_k128_n64_t128_s3")
        .unwrap()
        .clone();
    let gemm_arguments = dense_template["arguments"].clone();
    let dense_digest = dense_template["sha256"].clone();
    let repack_digest = entries
        .iter()
        .find(|entry| entry["cubin"] == "repack.cubin")
        .unwrap()["sha256"]
        .clone();
    for (name, k, n, m_blocks, shared) in [
        ("marlin_dense_u8_m16_k64_n128_t128_s3", 64, 128, 1, 31_488),
        ("marlin_dense_u8_m32_k64_n128_t128_s3", 64, 128, 2, 37_632),
        ("marlin_dense_u8_m48_k64_n128_t128_s3", 64, 128, 3, 43_776),
        (
            "marlin_dense_u8_m16_k128_n64_t128_s3_sk4",
            128,
            64,
            1,
            37_248,
        ),
        (
            "marlin_dense_u8_m32_k128_n64_t128_s3_sk4",
            128,
            64,
            2,
            49_536,
        ),
        (
            "marlin_dense_u8_m48_k128_n64_t128_s3_sk4",
            128,
            64,
            3,
            61_824,
        ),
    ] {
        entries.push(serde_json::json!({
            "name": name,
            "entry_symbol": name,
            "arguments": gemm_arguments,
            "hidden_arguments": [],
            "constexprs": {
                "M_BLOCK_8": 0,
                "M_BLOCKS": m_blocks,
                "THREAD_K": k,
                "THREAD_N": n,
                "THREADS": 128,
                "STAGES": 3,
                "PER_CHANNEL": 1
            },
            "num_warps": 4,
            "num_stages": 3,
            "shared_memory_bytes": shared,
            "grid": "(1, 1, 1)",
            "cubin": "marlin_dense.cubin",
            "sha256": dense_digest
        }));
    }
    entries.push(serde_json::json!({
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
        "sha256": repack_digest
    }));
    assert_eq!(entries.len(), 35);
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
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
    let dir = marlin_dense_kernels();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let digest = entries
        .iter()
        .find(|entry| entry["cubin"] == "repack.cubin")
        .unwrap()["sha256"]
        .clone();
    entries.push(serde_json::json!({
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
        "sha256": digest
    }));
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
}
