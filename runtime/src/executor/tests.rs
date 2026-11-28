use std::sync::atomic::{AtomicUsize, Ordering};

use super::npz::NpzFile;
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
    let directory = Directory::new();
    let parsed = KernelManifest::parse(REAL_MANIFEST).unwrap();
    let mut text = REAL_MANIFEST.to_owned();
    for spec in parsed.kernels {
        for build in std::iter::once(&spec).chain(&spec.variants) {
            let image = format!("mock cubin for {}", build.cubin);
            text = text.replacen(
                &digest_hex(&build.sha256),
                &digest_hex(sha256(image.as_bytes()).as_bytes()),
                1,
            );
            std::fs::write(directory.0.join(&build.cubin), image).unwrap();
        }
    }
    std::fs::write(directory.0.join("manifest.json"), text).unwrap();
    directory
}

fn marlin_kernels() -> Directory {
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
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": gemm_arguments.clone(),
            "hidden_arguments": [], "constexprs": {
                "MOE_BLOCK_SIZE": 8, "THREAD_K": k, "THREAD_N": n,
                "THREADS": threads, "STAGES": 4, "GROUP_BLOCKS": 1
            },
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
        entries.push(serde_json::json!({
            "name": name, "entry_symbol": name, "arguments": arguments,
            "hidden_arguments": [], "constexprs": {}, "num_warps": warps,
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

/// Launches without the commit restores, for tests about a step's own launch list.
fn step_launches() -> Vec<mock::LaunchRecord> {
    mock::launches()
        .into_iter()
        .filter(|launch| launch.name != "gdn_restore_conv_kernel")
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

fn assert_golden(batch: usize, tokens: usize) {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    mock::clear_launches();
    let output = executor.step(&decodes).unwrap();
    assert_eq!(output.layers[0].requests.len(), batch);
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(actual.len(), 29);
    assert_eq!(actual, golden((batch * tokens) as u32, batch as u32));
    assert!(
        mock::launches()
            .iter()
            .all(|launch| launch.block == [128, 1, 1])
    );
}

fn golden_fused(m: u32, batch: u32) -> Vec<(String, [u32; 3])> {
    let legacy = golden(m, batch);
    let tiles = m.div_ceil(16);
    let fused_mix: Vec<(String, [u32; 3])> = [
        ("hc_combine_norm_partial_kernel", [m, 64, 1]),
        ("hc_combine_norm_finish_kernel", [m, 64, 1]),
        ("bf16_gemm_kernel", [tiles, 11, 1]),
        ("hc_down_epilogue_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 320, 1]),
        ("hc_gated_mix_chunks_kernel", [m, 16, 1]),
    ]
    .iter()
    .map(|(name, grid)| ((*name).to_owned(), *grid))
    .collect();
    let mut expected = fused_mix.clone();
    expected.extend(legacy[6..14].iter().cloned());
    expected.extend(fused_mix);
    expected.extend(legacy[20..].iter().cloned());
    expected
}

fn golden_fused_exact(m: u32, batch: u32) -> Vec<(String, [u32; 3])> {
    let legacy = golden(m, batch);
    let tiles = m.div_ceil(16);
    let fused_mix: Vec<(String, [u32; 3])> = [
        ("hc_combine_norm_kernel", [m, 4, 1]),
        ("bf16_gemm_kernel", [tiles, 11, 1]),
        ("hc_down_epilogue_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 320, 1]),
        ("hc_gated_mix_chunks_kernel", [m, 16, 1]),
    ]
    .iter()
    .map(|(name, grid)| ((*name).to_owned(), *grid))
    .collect();
    let mut expected = fused_mix.clone();
    expected.extend(legacy[6..14].iter().cloned());
    expected.extend(fused_mix);
    expected.extend(legacy[20..].iter().cloned());
    expected
}

fn golden_fused_gdn(m: u32, batch: u32) -> Vec<(String, [u32; 3])> {
    let legacy = golden(m, batch);
    let mut expected = legacy[..8].to_vec();
    expected.extend([
        ("gdn_conv_prepare_kernel".to_owned(), [batch, 80, 1]),
        (
            "gdn_recurrent_prepared_kernel".to_owned(),
            [1, 4, batch * 48],
        ),
    ]);
    expected.extend(legacy[12..].iter().cloned());
    expected
}

fn step_launches_gdn(
    batch: usize,
    tokens: usize,
    gdn_kernels: GdnKernels,
) -> Vec<crate::cuda::ffi::mock::LaunchRecord> {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gdn_kernels,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    mock::launches()
}

#[test]
fn fused_gdn_removes_two_launches_and_preserves_prepared_buffer_flow() {
    for tokens in [1, 5] {
        let launches = step_launches_gdn(1, tokens, GdnKernels::FusedExact);
        let actual: Vec<_> = launches
            .iter()
            .map(|launch| (launch.name.clone(), launch.grid))
            .collect();
        assert_eq!(actual, golden_fused_gdn(tokens as u32, 1));
        assert_eq!(actual.len(), 27);
        assert!(launches.iter().all(|launch| !matches!(
            launch.name.as_str(),
            "gdn_conv_history_kernel"
                | "causal_conv1d_update_kernel"
                | "gdn_unpack_qkv_kernel"
                | "fused_sigmoid_gating_delta_rule_update_kernel"
        )));
        let conv = launches
            .iter()
            .find(|launch| launch.name == "gdn_conv_prepare_kernel")
            .unwrap();
        let recurrent = launches
            .iter()
            .find(|launch| launch.name == "gdn_recurrent_prepared_kernel")
            .unwrap();
        for (recurrent_arg, conv_arg) in [(0, 15), (1, 16), (2, 8), (3, 9), (4, 10)] {
            assert_eq!(recurrent.arguments[recurrent_arg], conv.arguments[conv_arg]);
        }
        for output in [6, 7, 8, 9, 10, 15, 16] {
            assert_ne!(conv.arguments[output], conv.arguments[0]);
            assert_ne!(conv.arguments[output], conv.arguments[2]);
        }
        assert_eq!(recurrent.arguments[6], recurrent.arguments[7]);
    }
}

/// Every decode request carries <= 5 rows, so a 4 x 5 = 20-row batched
/// decode step still takes the fused per-sequence kernels.
#[test]
fn fused_gdn_covers_batched_decode_above_five_flattened_tokens() {
    let launches = step_launches_gdn(4, 5, GdnKernels::FusedExact);
    let actual: Vec<_> = launches
        .iter()
        .map(|launch| (launch.name.clone(), launch.grid))
        .collect();
    assert_eq!(actual, golden_fused_gdn(20, 4));
}

#[test]
fn gdn_kernel_selection_is_legacy_by_default_and_validates_the_flag() {
    assert_eq!(GdnKernels::default(), GdnKernels::Legacy);
    assert_eq!(GdnKernels::parse("legacy").unwrap(), GdnKernels::Legacy);
    assert_eq!(
        GdnKernels::parse("fused-exact").unwrap(),
        GdnKernels::FusedExact
    );
    assert_eq!(
        GdnKernels::parse("chunk-prefill").unwrap(),
        GdnKernels::ChunkPrefill
    );
    assert_eq!(
        GdnKernels::parse("fused-batch").unwrap(),
        GdnKernels::FusedBatch
    );
    assert_eq!(
        GdnKernels::parse("cuda-warp").unwrap(),
        GdnKernels::CudaWarp
    );
    assert!(GdnKernels::parse("fast").is_err());
}

fn gdn_cuda_kernels() -> Directory {
    let directory = Directory::new();
    let cubin = b"gdn cuda mock cubin";
    std::fs::write(directory.0.join("gdn_warp.cubin"), cubin).unwrap();
    let digest = digest_hex(sha256(cubin).as_bytes());
    let prepare_args = serde_json::json!([
        {"name":"conv_ptr","type":"*bf16"},
        {"name":"a_ptr","type":"*bf16"},
        {"name":"b_ptr","type":"*bf16"},
        {"name":"A_log_ptr","type":"*fp32"},
        {"name":"dt_bias_ptr","type":"*bf16"},
        {"name":"prepared_q_ptr","type":"*fp32"},
        {"name":"prepared_k_ptr","type":"*fp32"},
        {"name":"v_ptr","type":"*bf16"},
        {"name":"decay_ptr","type":"*fp32"},
        {"name":"beta_ptr","type":"*fp32"},
        {"name":"scale","type":"fp32"},
        {"name":"softplus_beta","type":"fp32"},
        {"name":"softplus_threshold","type":"fp32"}
    ]);
    let recurrent_args = serde_json::json!([
        {"name":"decay","type":"*fp32"},
        {"name":"beta","type":"*fp32"},
        {"name":"q","type":"*fp32"},
        {"name":"k","type":"*fp32"},
        {"name":"v","type":"*bf16"},
        {"name":"o","type":"*bf16"},
        {"name":"h0","type":"*fp32"},
        {"name":"ht","type":"*fp32"},
        {"name":"cu_seqlens","type":"*i32"},
        {"name":"ssm_state_indices","type":"*i32"},
        {"name":"num_accepted_tokens","type":"*i32"},
        {"name":"N","type":"i64"},
        {"name":"T","type":"i64"}
    ]);
    let manifest = serde_json::json!({
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": [
            {
                "name": "gdn_prefill_prepare",
                "entry_symbol": "gdn_prefill_prepare",
                "arguments": prepare_args,
                "hidden_arguments": [],
                "constexprs": {"H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240},
                "num_warps": 1,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(M, 80, 1)",
                "cubin": "gdn_warp.cubin",
                "sha256": digest
            },
            {
                "name": "gdn_prefill_warp",
                "entry_symbol": "gdn_prefill_warp",
                "arguments": recurrent_args,
                "hidden_arguments": [],
                "constexprs": {
                    "H": 16, "HV": 48, "K": 128, "V": 128,
                    "LANES_PER_ROW": 8, "R_V": 1, "WARPS_PER_BLOCK": 2, "V_TILES": 16
                },
                "num_warps": 2,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(16, B * 48, 1)",
                "cubin": "gdn_warp.cubin",
                "sha256": digest
            },
            {
                "name": "gdn_recurrent_warp",
                "entry_symbol": "gdn_recurrent_warp",
                "arguments": recurrent_args,
                "hidden_arguments": [],
                "constexprs": {
                    "H": 16, "HV": 48, "K": 128, "V": 128,
                    "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                    "STREAMING_STORE": 0
                },
                "num_warps": 2,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": "(16, B * 48, 1)",
                "cubin": "gdn_warp.cubin",
                "sha256": digest
            }
        ]
    });
    std::fs::write(
        directory.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    directory
}

#[test]
fn cuda_warp_gdn_launches_raw_cuda_decode_and_prefill_and_validates_hash() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let gdn_dir = gdn_cuda_kernels();

    // Decode step: gdn_conv_prepare + gdn_recurrent_warp with matching prepared buffers.
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let batch = 4usize;
    let tokens = 5usize;
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    let launches = mock::launches();
    let conv = launches
        .iter()
        .find(|launch| launch.name == "gdn_conv_prepare_kernel")
        .expect("decode uses gdn_conv_prepare");
    let rec = launches
        .iter()
        .find(|launch| launch.name == "gdn_recurrent_warp")
        .expect("decode uses gdn_recurrent_warp");
    assert_eq!(rec.grid, [16, (batch * 48) as u32, 1]);
    assert_eq!(rec.block, [64, 1, 1]);
    assert_eq!(rec.shared_memory_bytes, 0);
    for (rec_arg, conv_arg) in [(0, 15), (1, 16), (2, 8), (3, 9), (4, 10)] {
        assert_eq!(rec.arguments[rec_arg], conv.arguments[conv_arg]);
    }
    assert_eq!(rec.arguments[6], rec.arguments[7]);
    assert_eq!(rec.arguments[11], batch as u64);
    assert_eq!(rec.arguments[12], (batch * tokens) as u64);
    assert!(
        !launches
            .iter()
            .any(|launch| launch.name == "gdn_recurrent_prepared_kernel")
    );
    for request in requests {
        executor.commit(request, 1).unwrap();
        executor.release(request).unwrap();
    }

    // Prefill step: gdn_conv_prefill + gdn_conv_final_state + gdn_prefill_prepare + gdn_prefill_warp.
    let prefill_tokens = 16usize;
    let req = executor.acquire().unwrap();
    let prefill_req = DecodeRequest {
        request: req,
        tokens_bf16: vec![0; prefill_tokens * HC_WIDTH],
        token_ids: vec![1; prefill_tokens],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    mock::clear_launches();
    executor.bench_step_prefill(&[prefill_req]).unwrap();
    let prefill_launches = mock::launches();
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_conv_prefill_kernel")
    );
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_conv_final_state_kernel")
    );
    let prep = prefill_launches
        .iter()
        .find(|launch| launch.name == "gdn_prefill_prepare")
        .expect("prefill uses gdn_prefill_prepare");
    let prefill_rec = prefill_launches
        .iter()
        .find(|launch| launch.name == "gdn_prefill_warp")
        .expect("prefill uses gdn_prefill_warp");
    assert_eq!(prep.grid, [prefill_tokens as u32, 80, 1]);
    assert_eq!(prep.block, [32, 1, 1]);
    assert_eq!(prefill_rec.grid, [16, 48, 1]);
    assert_eq!(prefill_rec.block, [64, 1, 1]);
    for (rec_arg, prep_arg) in [(0, 8), (1, 9), (2, 5), (3, 6), (4, 7)] {
        assert_eq!(prefill_rec.arguments[rec_arg], prep.arguments[prep_arg]);
    }
    assert!(
        !prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_unpack_qkv_kernel")
    );
    executor.commit(req, prefill_tokens - 1).unwrap();
    executor.release(req).unwrap();

    // Reject --gdn-cuda-kernels without --gdn-kernels cuda-warp.
    let err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::Legacy,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("must reject mismatched --gdn-cuda-kernels");
    assert!(matches!(err, ExecutorError::Manifest(_)));

    // Corrupt cubin hash must fail at load.
    std::fs::write(gdn_dir.0.join("gdn_warp.cubin"), b"corrupt").unwrap();
    let err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("must reject corrupt cubin");
    assert!(matches!(err, ExecutorError::KernelHashMismatch(_)));
}

fn gdn_cuda_kernels_v2(include_conv_ba: bool, include_gated_norm: bool) -> Directory {
    let directory = Directory::new();
    let cubin = b"gdn cuda mock cubin v2";
    std::fs::write(directory.0.join("gdn_warp.cubin"), cubin).unwrap();
    let digest = digest_hex(sha256(cubin).as_bytes());
    let prepare_args = serde_json::json!([
        {"name":"conv_ptr","type":"*bf16"},
        {"name":"a_ptr","type":"*bf16"},
        {"name":"b_ptr","type":"*bf16"},
        {"name":"A_log_ptr","type":"*fp32"},
        {"name":"dt_bias_ptr","type":"*bf16"},
        {"name":"prepared_q_ptr","type":"*fp32"},
        {"name":"prepared_k_ptr","type":"*fp32"},
        {"name":"v_ptr","type":"*bf16"},
        {"name":"decay_ptr","type":"*fp32"},
        {"name":"beta_ptr","type":"*fp32"},
        {"name":"scale","type":"fp32"},
        {"name":"softplus_beta","type":"fp32"},
        {"name":"softplus_threshold","type":"fp32"}
    ]);
    let recurrent_args = serde_json::json!([
        {"name":"decay","type":"*fp32"},
        {"name":"beta","type":"*fp32"},
        {"name":"q","type":"*fp32"},
        {"name":"k","type":"*fp32"},
        {"name":"v","type":"*bf16"},
        {"name":"o","type":"*bf16"},
        {"name":"h0","type":"*fp32"},
        {"name":"ht","type":"*fp32"},
        {"name":"cu_seqlens","type":"*i32"},
        {"name":"ssm_state_indices","type":"*i32"},
        {"name":"num_accepted_tokens","type":"*i32"},
        {"name":"N","type":"i64"},
        {"name":"T","type":"i64"}
    ]);
    let conv_ba_args = serde_json::json!([
        {"name":"x_ptr","type":"*bf16"},
        {"name":"w_ptr","type":"*bf16"},
        {"name":"conv_state_ptr","type":"*bf16"},
        {"name":"conv_state_indices_ptr","type":"*i32"},
        {"name":"num_accepted_tokens_ptr","type":"*i32"},
        {"name":"query_start_loc_ptr","type":"*i32"},
        {"name":"snapshot_ptr","type":"*bf16"},
        {"name":"o_ptr","type":"*bf16"},
        {"name":"q_ptr","type":"*fp32"},
        {"name":"k_ptr","type":"*fp32"},
        {"name":"v_ptr","type":"*bf16"},
        {"name":"A_log_ptr","type":"*fp32"},
        {"name":"ba_ptr","type":"*bf16"},
        {"name":"dt_bias_ptr","type":"*bf16"},
        {"name":"decay_ptr","type":"*fp32"},
        {"name":"beta_ptr","type":"*fp32"},
        {"name":"scale","type":"fp32"},
        {"name":"softplus_beta","type":"fp32"},
        {"name":"softplus_threshold","type":"fp32"},
        {"name":"batch","type":"i32"},
        {"name":"num_cache_lines","type":"i32"},
        {"name":"stride_x_token","type":"i64"},
        {"name":"stride_o_token","type":"i64"}
    ]);
    let gated_norm_args = serde_json::json!([
        {"name":"core_ptr","type":"*bf16"},
        {"name":"z_ptr","type":"*bf16"},
        {"name":"weight_ptr","type":"*bf16"},
        {"name":"out_ptr","type":"*bf16"},
        {"name":"eps","type":"fp32"},
        {"name":"tokens","type":"i32"},
        {"name":"qkvz_stride","type":"i32"}
    ]);
    let mut kernels = vec![
        serde_json::json!({
            "name": "gdn_prefill_prepare",
            "entry_symbol": "gdn_prefill_prepare",
            "arguments": prepare_args,
            "hidden_arguments": [],
            "constexprs": {"H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240},
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest
        }),
        serde_json::json!({
            "name": "gdn_prefill_warp",
            "entry_symbol": "gdn_prefill_warp",
            "arguments": recurrent_args,
            "hidden_arguments": [],
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 8, "R_V": 1, "WARPS_PER_BLOCK": 2, "V_TILES": 16
            },
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(16, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest
        }),
        serde_json::json!({
            "name": "gdn_recurrent_warp",
            "entry_symbol": "gdn_recurrent_warp",
            "arguments": recurrent_args,
            "hidden_arguments": [],
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128,
                "LANES_PER_ROW": 16, "R_V": 2, "WARPS_PER_BLOCK": 2, "V_TILES": 16,
                "STREAMING_STORE": 0
            },
            "num_warps": 2,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(16, B * 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest
        }),
    ];
    if include_conv_ba {
        kernels.push(serde_json::json!({
            "name": "gdn_conv_prepare_ba_cuda",
            "entry_symbol": "gdn_conv_prepare_ba_cuda",
            "arguments": conv_ba_args,
            "hidden_arguments": [],
            "constexprs": {
                "H": 16, "HV": 48, "K": 128, "V": 128, "CONV_DIM": 10240,
                "SEQLEN": 5, "STATE_LEN": 7, "SNAPSHOT_TOKENS": 5,
                "STRIDE_CONV_STATE_SEQ": 71680, "STRIDE_STATE_INDICES": 5, "BA_STRIDE": 96
            },
            "num_warps": 4,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(B, 80, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest
        }));
    }
    if include_gated_norm {
        kernels.push(serde_json::json!({
            "name": "gdn_gated_rms_norm_cuda",
            "entry_symbol": "gdn_gated_rms_norm_cuda",
            "arguments": gated_norm_args,
            "hidden_arguments": [],
            "constexprs": {"HV": 48, "V": 128, "VALUE_DIM": 6144},
            "num_warps": 1,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 48, 1)",
            "cubin": "gdn_warp.cubin",
            "sha256": digest
        }));
    }
    let manifest = serde_json::json!({
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels
    });
    std::fs::write(
        directory.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    directory
}

#[test]
fn gdn_decode_fast_manifest_compat_dispatch_graphs_and_zero_vram_delta() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let legacy_3 = gdn_cuda_kernels();
    let pack_5 = gdn_cuda_kernels_v2(true, true);
    let missing_conv = gdn_cuda_kernels_v2(false, true);
    let missing_norm = gdn_cuda_kernels_v2(true, false);
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);

    // 1. Legacy 3-kernel pack loads when gdn_decode_fast == false, fails when true.
    let baseline = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: false,
            gdn_cuda_kernels: Some(legacy_3.0.clone()),
            moe_zero_copy_overlap: true,
            router_cuda_kernels: Some(router_pack.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let baseline_vram = baseline.footprint().total();
    drop(baseline);

    for (pack_dir, expected_missing) in [
        (&legacy_3.0, "gdn_conv_prepare_ba_cuda"),
        (&missing_conv.0, "gdn_conv_prepare_ba_cuda"),
        (&missing_norm.0, "gdn_gated_rms_norm_cuda"),
    ] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                gdn_kernels: GdnKernels::CudaWarp,
                gdn_decode_fast: true,
                gdn_cuda_kernels: Some(pack_dir.clone()),
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("must reject pack missing Wave Q21 kernels when gdn_decode_fast=true");
        assert!(
            matches!(&err, ExecutorError::Manifest(msg) if msg.contains(expected_missing)),
            "unexpected error: {err:?}"
        );
    }

    // 2. Reject --gdn-decode-fast without a gdn_cuda mode.
    for mode in [
        GdnKernels::Legacy,
        GdnKernels::FusedExact,
        GdnKernels::FusedBatch,
        GdnKernels::ChunkPrefill,
    ] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                gdn_kernels: mode,
                gdn_decode_fast: true,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("must reject gdn_decode_fast without cuda-warp/cuda-hybrid/cuda-chunk");
        assert!(
            matches!(&err, ExecutorError::Manifest(msg) if msg.contains("--gdn-decode-fast")),
            "unexpected error for {mode:?}: {err:?}"
        );
    }

    // 3. 5-kernel pack loads cleanly when gdn_decode_fast == false AND when true, with 0 B VRAM delta.
    let off_5 = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: false,
            gdn_cuda_kernels: Some(pack_5.0.clone()),
            moe_zero_copy_overlap: true,
            router_cuda_kernels: Some(router_pack.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(off_5.footprint().total(), baseline_vram);
    drop(off_5);

    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_cuda_kernels: Some(pack_5.0.clone()),
            moe_zero_copy_overlap: true,
            router_cuda_kernels: Some(router_pack.0.clone()),
            cuda_graph: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        executor.footprint().total(),
        baseline_vram,
        "Wave Q21 --gdn-decode-fast must add 0 B VRAM"
    );

    // 4. Decode step (batch=3, tokens=5 -> M=15): skips split_ba_bf16 + Triton conv_prepare + Triton gated_rms_norm,
    // launches gdn_conv_prepare_ba_cuda + gdn_recurrent_warp + gdn_gated_rms_norm_cuda, and captures/replays CUDA graph.
    let batch = 3usize;
    let tokens_per_req = 5usize;
    let total_tokens = (batch * tokens_per_req) as u32;
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|req| decode(*req, tokens_per_req))
        .collect();

    mock::clear_launches();
    mock::clear_device_copies();
    let first_step = executor.bench_step_generation(&decodes).unwrap();
    assert!(
        first_step.graph.instantiate_seconds.is_some()
            && first_step.graph.nodes.is_some_and(|n| n > 0),
        "first decode step captures graph"
    );
    assert!(!first_step.graph.replay);
    let launches = mock::launches();
    assert!(
        !launches.iter().any(|l| l.name == "split_ba_bf16"),
        "split_ba_bf16 must be skipped on decode when gdn_decode_fast=true"
    );
    assert!(
        !launches.iter().any(|l| l.name == "gdn_conv_prepare_kernel"),
        "Triton gdn_conv_prepare must be skipped when gdn_decode_fast=true"
    );
    assert!(
        !launches
            .iter()
            .any(|l| l.name == "gdn_gated_rms_norm_kernel"),
        "Triton gdn_gated_rms_norm must be skipped when gdn_decode_fast=true"
    );
    let strided_copies: Vec<_> = mock::device_copies()
        .into_iter()
        .filter(|copy| copy.rows > 1 || copy.source_pitch != copy.row_bytes)
        .collect();
    assert!(
        strided_copies.is_empty(),
        "no strided D2D copies on decode: {strided_copies:?}"
    );

    let conv = launches
        .iter()
        .find(|l| l.name == "gdn_conv_prepare_ba_cuda")
        .expect("decode launches gdn_conv_prepare_ba_cuda");
    let rec = launches
        .iter()
        .find(|l| l.name == "gdn_recurrent_warp")
        .expect("decode launches gdn_recurrent_warp");
    let norm = launches
        .iter()
        .find(|l| l.name == "gdn_gated_rms_norm_cuda")
        .expect("decode launches gdn_gated_rms_norm_cuda");

    assert_eq!(conv.grid, [batch as u32, 80, 1]);
    assert_eq!(conv.block, [128, 1, 1]);
    assert_eq!(conv.shared_memory_bytes, 0);
    assert_eq!(
        conv.arguments[7], 0,
        "decode skips dead conv_output writes when diagnostics=false"
    );
    assert_eq!(conv.arguments[12], executor.scratch.ba.address());
    assert_eq!(conv.arguments[19], batch as u64);
    assert_eq!(conv.arguments[20], (executor.slots.len() + 1) as u64);
    assert_eq!(conv.arguments[21], QKVZ_WIDTH as u64);
    assert_eq!(conv.arguments[22], CONV_DIM as u64);
    for (rec_arg, conv_arg) in [(0, 14), (1, 15), (2, 8), (3, 9), (4, 10)] {
        assert_eq!(rec.arguments[rec_arg], conv.arguments[conv_arg]);
    }

    assert_eq!(norm.grid, [total_tokens, 48, 1]);
    assert_eq!(norm.block, [32, 1, 1]);
    assert_eq!(norm.shared_memory_bytes, 0);
    assert_eq!(norm.arguments[0], executor.scratch.core.address());
    assert_eq!(
        norm.arguments[1],
        executor.scratch.qkvz.address() + (CONV_DIM * 2) as u64
    );
    assert_eq!(norm.arguments[3], executor.scratch.gated.address());
    assert_eq!(norm.arguments[5], total_tokens as u64);
    assert_eq!(norm.arguments[6], QKVZ_WIDTH as u64);

    // Commit step 1, then run step 2 to replay the captured graph with zero eager kernel launches.
    for &req in &requests {
        executor.commit(req, 1).unwrap();
    }
    mock::clear_launches();
    let second_step = executor.bench_step_generation(&decodes).unwrap();
    assert!(second_step.graph.replay, "second decode step replays graph");
    assert!(
        mock::launches().is_empty(),
        "graph replay must not emit eager launches"
    );

    for req in requests {
        executor.commit(req, 1).unwrap();
        executor.release(req).unwrap();
    }

    // 5. Prefill step: retains split_ba_bf16 + gdn_prefill_prepare, replaces Triton gdn_gated_rms_norm with CUDA.
    let prefill_tokens = 16usize;
    let prefill_req = executor.acquire().unwrap();
    mock::clear_launches();
    executor
        .bench_step_prefill(&[DecodeRequest {
            request: prefill_req,
            tokens_bf16: vec![0; prefill_tokens * HC_WIDTH],
            token_ids: vec![1; prefill_tokens],
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        }])
        .unwrap();
    let prefill_launches = mock::launches();
    assert!(prefill_launches.iter().any(|l| l.name == "split_ba_bf16"));
    assert!(
        prefill_launches
            .iter()
            .any(|l| l.name == "gdn_prefill_prepare")
    );
    assert!(
        !prefill_launches
            .iter()
            .any(|l| l.name == "gdn_conv_prepare_ba_cuda")
    );
    assert!(
        !prefill_launches
            .iter()
            .any(|l| l.name == "gdn_gated_rms_norm_kernel")
    );
    let prefill_norm = prefill_launches
        .iter()
        .find(|l| l.name == "gdn_gated_rms_norm_cuda")
        .expect("prefill also uses gdn_gated_rms_norm_cuda");
    assert_eq!(prefill_norm.grid, [prefill_tokens as u32, 48, 1]);
    assert_eq!(prefill_norm.block, [32, 1, 1]);
    assert_eq!(prefill_norm.arguments[5], prefill_tokens as u64);
    assert_eq!(prefill_norm.arguments[6], QKVZ_WIDTH as u64);
    executor.commit(prefill_req, prefill_tokens - 1).unwrap();
    executor.release(prefill_req).unwrap();
}

#[test]
fn gdn_decode_fast_overlaps_in_proj_ba_on_moe_aux_and_preserves_diagnostics_conv_output() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let dense_dir = marlin_dense_kernels();
    let pack_5 = gdn_cuda_kernels_v2(true, true);
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);

    // 1. Marlin W8A16 + gdn_decode_fast + moe_zero_copy_overlap + cuda_graph:
    //    overlaps in_proj_ba on aux_stream (using moe_aux_blas_workspace) against
    //    Marlin in_proj_qkvz on main_stream, joins on error, and captures/replays CUDA graph.
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Cublas,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_dir.0.clone()),
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_cuda_kernels: Some(pack_5.0.clone()),
            moe_zero_copy_overlap: true,
            router_cuda_kernels: Some(router_pack.0.clone()),
            cuda_graph: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let main_stream = executor.stream.raw_handle();
    let aux = executor.moe_aux.as_ref().expect("moe_aux present");
    let aux_stream = aux.stream.raw_handle();
    let fork_event = aux.fork_event.raw_handle();
    let join_event = aux.join_event.raw_handle();
    let aux_ws = executor.moe_aux_blas_workspace.as_ref().unwrap().address();

    let req = executor.acquire().unwrap();
    let decodes = [decode(req, 5)];
    mock::clear_launches();
    mock::clear_stream_log();
    crate::cuda::cublaslt::mock::clear_calls();
    let first = executor.bench_step_generation(&decodes).unwrap();
    assert!(first.graph.instantiate_seconds.is_some());
    assert!(!first.graph.replay);

    // Two fork/join pairs occur on the GDN layer: first for in_proj_ba || in_proj_qkvz,
    // second for shared_mlp || routed_moe.
    let log = mock::stream_log();
    let fork_records: Vec<_> = log
        .iter()
        .enumerate()
        .filter_map(|(i, op)| {
            (*op == mock::StreamOp::Record {
                stream: main_stream,
                event: fork_event,
            })
            .then_some(i)
        })
        .collect();
    let join_waits: Vec<_> = log
        .iter()
        .enumerate()
        .filter_map(|(i, op)| {
            (*op == mock::StreamOp::Wait {
                stream: main_stream,
                event: join_event,
            })
            .then_some(i)
        })
        .collect();
    assert!(
        fork_records.len() >= 2 && join_waits.len() >= 2,
        "expected both GDN in_proj_ba overlap and MoE overlap fork/join pairs: {log:?}"
    );
    assert!(fork_records[0] < join_waits[0]);

    // Verify in_proj_ba (writing executor.scratch.ba) ran on aux_stream with aux_ws.
    let ba_addr = executor.scratch.ba.address();
    let ba_calls: Vec<_> = crate::cuda::cublaslt::mock::calls()
        .into_iter()
        .filter_map(|call| match call {
            crate::cuda::cublaslt::mock::Call::Matmul {
                stream,
                workspace,
                d,
                ..
            } if d == ba_addr => Some((stream, workspace)),
            _ => None,
        })
        .collect();
    assert!(!ba_calls.is_empty(), "expected in_proj_ba cuBLASLt matmul");
    assert!(
        ba_calls.iter().all(|pair| *pair == (aux_stream, aux_ws)),
        "all in_proj_ba calls must run on aux_stream with aux_ws: {ba_calls:?}"
    );

    // Graph replay emits zero eager launches.
    executor.commit(req, 1).unwrap();
    mock::clear_launches();
    let second = executor.bench_step_generation(&decodes).unwrap();
    assert!(second.graph.replay);
    assert!(mock::launches().is_empty());

    // Error recovery: cuBLASLt failure inside aux_stream in_proj_ba MUST still join aux_stream.
    mock::clear_stream_log();
    crate::cuda::cublaslt::mock::fail_once(crate::cuda::cublaslt::mock::Operation::Matmul);
    let err = executor.launch_gdn(0, 0, 5, 1, &executor.scratch.normed);
    assert!(err.is_err(), "expected cuBLASLt failure on aux_stream");
    let err_log = mock::stream_log();
    assert!(
        err_log.contains(&mock::StreamOp::Record {
            stream: aux_stream,
            event: join_event,
        }) && err_log.contains(&mock::StreamOp::Wait {
            stream: main_stream,
            event: join_event,
        }),
        "aux_stream must still join back to main_stream on in_proj_ba error: {err_log:?}"
    );
    executor.commit(req, 1).unwrap();
    executor.release(req).unwrap();
    drop(executor);

    // 2. diagnostics=true (dump_worst=Some) keeps conv_output non-null in gdn_conv_prepare_ba_cuda.
    let dump_dir = Directory::new();
    let mut diag_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_decode_fast: true,
            gdn_cuda_kernels: Some(pack_5.0.clone()),
            moe_zero_copy_overlap: true,
            router_cuda_kernels: Some(router_pack.0.clone()),
            dump_worst: Some(dump_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let dreq = diag_exec.acquire().unwrap();
    mock::clear_launches();
    diag_exec.bench_step_generation(&[decode(dreq, 5)]).unwrap();
    let launches = mock::launches();
    let conv = launches
        .iter()
        .find(|l| l.name == "gdn_conv_prepare_ba_cuda")
        .expect("diagnostics decode launches gdn_conv_prepare_ba_cuda");
    assert_eq!(
        conv.arguments[7],
        diag_exec.scratch.conv_output.address(),
        "diagnostics=true must pass scratch.conv_output to gdn_conv_prepare_ba_cuda"
    );
    diag_exec.commit(dreq, 1).unwrap();
    diag_exec.release(dreq).unwrap();
}

#[test]
fn fused_batch_gdn_launches_smaller_value_tiles_and_preserves_buffer_flow() {
    for batch in [1, 2, 4, 8, 16] {
        for tokens in [1, 5] {
            let launches = step_launches_gdn(batch, tokens, GdnKernels::FusedBatch);
            let mut expected = golden_fused_gdn((batch * tokens) as u32, batch as u32);
            expected
                .iter_mut()
                .find(|(name, _)| name == "gdn_recurrent_prepared_kernel")
                .unwrap()
                .1[1] = 8;
            assert_eq!(
                launches
                    .iter()
                    .map(|launch| (launch.name.clone(), launch.grid))
                    .collect::<Vec<_>>(),
                expected
            );
            let conv = launches
                .iter()
                .find(|launch| launch.name == "gdn_conv_prepare_kernel")
                .unwrap();
            let recurrent = launches
                .iter()
                .find(|launch| launch.name == "gdn_recurrent_prepared_kernel")
                .unwrap();
            assert_eq!(recurrent.block, [128, 1, 1]);
            for (recurrent_arg, conv_arg) in [(0, 15), (1, 16), (2, 8), (3, 9), (4, 10)] {
                assert_eq!(recurrent.arguments[recurrent_arg], conv.arguments[conv_arg]);
            }
            assert_eq!(recurrent.arguments[6], recurrent.arguments[7]);
            assert_eq!(recurrent.arguments[11], batch as u64);
            assert_eq!(recurrent.arguments[12], (batch * tokens) as u64);
        }
    }
}

#[test]
fn fused_batch_gdn_routes_partial_commits_and_permuted_slots_across_steps() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gdn_kernels: GdnKernels::FusedBatch,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..5).map(|_| executor.acquire().unwrap()).collect();
    let mut previous = [0; 5];
    for sweep in 0..5 {
        let order = if sweep % 2 == 0 { [4, 1, 3] } else { [3, 4, 1] };
        let lengths = [5, 2, 4];
        let decodes: Vec<_> = order
            .iter()
            .zip(lengths)
            .map(|(&slot, length)| decode(requests[slot], length))
            .collect();
        mock::clear_launches();
        executor.step(&decodes).unwrap();
        assert_eq!(
            &executor.staging.query_starts.as_slice().unwrap()[..4],
            &[0, 5, 7, 11]
        );
        for (logical, &slot) in order.iter().enumerate() {
            assert_eq!(
                executor.staging.conv_indices.as_slice().unwrap()[logical],
                slot as i32 + 1
            );
            assert_eq!(
                executor.staging.recurrent_accepted.as_slice().unwrap()[logical],
                previous[slot] + 1
            );
            assert_eq!(
                &executor.staging.recurrent_indices.as_slice().unwrap()
                    [logical * 5..logical * 5 + 5],
                &(0..5)
                    .map(|token| (1 + slot * 5 + token) as i32)
                    .collect::<Vec<_>>()
            );
        }
        let recurrent = mock::launches()
            .into_iter()
            .find(|launch| launch.name == "gdn_recurrent_prepared_kernel")
            .unwrap();
        assert_eq!(
            recurrent.arguments[8],
            executor.scratch.query_starts.address()
        );
        assert_eq!(
            recurrent.arguments[9],
            executor.scratch.recurrent_indices.address()
        );
        assert_eq!(
            recurrent.arguments[10],
            executor.scratch.recurrent_accepted.address()
        );
        let accepts = [sweep, sweep % 2, sweep % 4];
        let commits: Vec<_> = order
            .iter()
            .zip(accepts)
            .map(|(&slot, accepted)| (requests[slot], accepted))
            .collect();
        mock::clear_device_copies();
        mock::clear_launches();
        if sweep % 2 == 0 {
            executor.commit_many(&commits).unwrap();
        } else {
            for &(request, accepted) in &commits {
                executor.commit(request, accepted).unwrap();
            }
        }
        assert!(mock::device_copies().is_empty());
        let pool = executor.states[0].gdn().unwrap();
        let launches = restore_launches();
        assert_eq!(launches.len(), if sweep % 2 == 0 { 1 } else { 3 });
        let mut restored = Vec::new();
        for (snapshots, conv, pairs) in launches {
            assert_eq!(
                (snapshots, conv),
                (pool.conv_snapshots.address(), pool.conv.address())
            );
            restored.extend(pairs);
        }
        for (logical, &slot) in order.iter().enumerate() {
            let accepted = accepts[logical];
            assert_eq!(executor.slots[slot].recurrent_index, accepted);
            assert_eq!(restored[logical], (slot, accepted));
            previous[slot] = accepted as i32;
        }
    }
}

#[test]
fn fused_batch_gdn_graphs_key_shapes_and_restage_slot_ownership() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gdn_kernels: GdnKernels::FusedBatch,
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..8).map(|_| executor.acquire().unwrap()).collect();
    for round in 0..2 {
        let order = if round == 0 {
            [7, 1, 4, 2]
        } else {
            [2, 4, 7, 1]
        };
        let decodes: Vec<_> = order
            .iter()
            .map(|&slot| decode(requests[slot], 5))
            .collect();
        let (_, timing) = executor.step_timed(&decodes).unwrap();
        assert_eq!(timing.graph.replay, round == 1);
        assert_eq!(executor.graph_bucket_count(), 1);
        let captured = mock::captured_launches();
        let recurrent = captured
            .iter()
            .find(|launch| launch.name == "gdn_recurrent_prepared_kernel")
            .unwrap();
        assert_eq!(recurrent.grid, [1, 8, 4 * 48]);
        for (logical, &slot) in order.iter().enumerate() {
            assert_eq!(
                executor.staging.recurrent_indices.as_slice().unwrap()[logical * 5],
                (slot * 5 + 1) as i32
            );
        }
        executor
            .commit_many(
                &order
                    .iter()
                    .enumerate()
                    .map(|(logical, &slot)| (requests[slot], logical))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
    }
    let decodes: Vec<_> = requests.iter().map(|&request| decode(request, 5)).collect();
    executor.step(&decodes).unwrap();
    assert_eq!(executor.graph_bucket_count(), 2);
    executor
        .commit_many(
            &requests
                .iter()
                .map(|&request| (request, 4))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    executor
        .step(&[decode(requests[7], 5), decode(requests[1], 3)])
        .unwrap();
    assert_eq!(executor.graph_bucket_count(), 2, "uneven steps stay eager");
}

#[test]
fn fused_batch_gdn_requires_its_build_but_fused_exact_accepts_old_manifests() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(directory.0.join("manifest.json")).unwrap())
            .unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|kernel| kernel["name"] == "gdn_recurrent_prepared")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("variants");
    std::fs::write(directory.0.join("manifest.json"), manifest.to_string()).unwrap();
    let options = ExecutorOptions {
        gdn_kernels: GdnKernels::FusedBatch,
        ..ExecutorOptions::default()
    };
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(error.to_string().contains("no batch build"), "{error}");
    let options = ExecutorOptions {
        gdn_kernels: GdnKernels::FusedExact,
        ..ExecutorOptions::default()
    };
    load_with(&ctx, &package, &directory, &options).unwrap();
    let directory = kernels();
    std::fs::write(
        directory.0.join("gdn_recurrent_prepared.batch.cubin"),
        b"wrong",
    )
    .unwrap();
    assert!(matches!(load_with(&ctx, &package, &directory, &options),
        Err(ExecutorError::KernelHashMismatch(name)) if name == "gdn_recurrent_prepared/batch"));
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
    let error = load_range(&ctx, &package, &directory, &options)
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

fn step_launches_hc(
    batch: usize,
    tokens: usize,
    hc_kernels: HcKernels,
) -> (FusedBuffers, Vec<crate::cuda::ffi::mock::LaunchRecord>) {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        hc_kernels,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let buffers = FusedBuffers::of(&executor);
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    mock::clear_launches();
    mock::clear_device_copies();
    executor.step(&decodes).unwrap();
    (buffers, mock::launches())
}

struct FusedBuffers {
    streams_a: u64,
    streams_b: u64,
    normed: u64,
    down_projection: u64,
    lowrank: u64,
    pending_injection: u64,
    gates: u64,
    attn_input: u64,
    mlp_input: u64,
    head_sample: u64,
    partials: u64,
}

impl FusedBuffers {
    fn of(executor: &Layer0Executor<'_>) -> Self {
        Self {
            streams_a: executor.scratch.streams_a.address(),
            streams_b: executor.scratch.streams_b.address(),
            normed: executor.scratch.normed.address(),
            down_projection: executor.scratch.down_projection.address(),
            lowrank: executor.scratch.lowrank.address(),
            pending_injection: executor.scratch.pending_injection.address(),
            gates: executor.scratch.gates.address(),
            attn_input: executor.scratch.attn_input.address(),
            mlp_input: executor.scratch.mlp_input.address(),
            head_sample: executor.scratch.head_sample.address(),
            partials: executor.scratch.moe_splitk_partials.address(),
        }
    }

    fn is_combined(&self, address: u64) -> bool {
        address == self.streams_a || address == self.streams_b
    }

    fn is_mix_output(&self, address: u64) -> bool {
        [self.attn_input, self.mlp_input, self.head_sample].contains(&address)
    }
}

fn assert_fused_buffers(
    buffers: &FusedBuffers,
    launches: &[crate::cuda::ffi::mock::LaunchRecord],
    expected: usize,
) {
    let shape = |name: &str| -> Option<(&'static [usize], &'static [usize])> {
        match name {
            "hc_combine_norm_kernel" => Some((&[0, 1, 2, 3, 4], &[5, 6])),
            "hc_combine_norm_partial_kernel" => Some((&[0, 1, 2, 3], &[4, 5])),
            "hc_combine_norm_finish_kernel" => Some((&[0, 1, 2], &[3])),
            "hc_down_epilogue_kernel" => Some((&[0], &[1, 2])),
            "hc_gated_mix_chunks_kernel" => Some((&[0, 1], &[2])),
            _ => None,
        }
    };
    let exact = launches
        .iter()
        .any(|launch| launch.name == "hc_down_epilogue_kernel")
        && launches
            .iter()
            .all(|launch| launch.name != "hc_combine_norm_partial_kernel");
    let mut fused = 0;
    let mut last_combine_output = None;
    for (launch_index, launch) in launches.iter().enumerate() {
        if launch.name == "hc_combine_kernel" {
            assert!(buffers.is_combined(launch.arguments[4]));
            last_combine_output = Some(launch.arguments[4]);
            fused += usize::from(exact);
        }
        if launch.name == "hc_gemma_rms_norm_kernel" {
            assert!(buffers.is_combined(launch.arguments[0]));
            assert_eq!(launch.arguments[2], buffers.normed);
            assert_eq!(Some(launch.arguments[0]), last_combine_output);
            fused += usize::from(exact);
        }
        let Some((inputs, outputs)) = shape(&launch.name) else {
            continue;
        };
        fused += 1;
        match launch.name.as_str() {
            "hc_combine_norm_kernel" => {
                assert!(buffers.is_combined(launch.arguments[5]));
                assert_eq!(launch.arguments[6], buffers.normed);
                if launch.arguments[7] == 0 {
                    assert_eq!(launch.arguments[0], launch.arguments[5]);
                }
            }
            "hc_combine_norm_partial_kernel" => {
                assert_eq!(launch.arguments[5], buffers.partials);
                if launch.arguments[6] == 0 {
                    assert_eq!(launch.arguments[4], buffers.normed);
                } else {
                    assert!(buffers.is_combined(launch.arguments[4]));
                }
            }
            "hc_combine_norm_finish_kernel" => {
                assert!(buffers.is_combined(launch.arguments[0]));
                assert_eq!(launch.arguments[2], buffers.partials);
                assert_eq!(launch.arguments[3], buffers.normed);
                let producer = &launches[launch_index - 1];
                assert_eq!(producer.name, "hc_combine_norm_partial_kernel");
                let expected_input = if producer.arguments[6] == 0 {
                    last_combine_output.unwrap()
                } else {
                    producer.arguments[4]
                };
                assert_eq!(launch.arguments[0], expected_input);
            }
            "hc_down_epilogue_kernel" => {
                assert_eq!(launch.arguments[0], buffers.down_projection);
                assert_eq!(launch.arguments[1], buffers.lowrank);
                assert_eq!(launch.arguments[2], buffers.pending_injection);
                let producer = &launches[launch_index - 1];
                assert_eq!(producer.name, "bf16_gemm_kernel");
                assert_eq!(producer.arguments[0], buffers.normed);
                assert_eq!(producer.arguments[2], launch.arguments[0]);
            }
            "hc_gated_mix_chunks_kernel" => {
                assert_eq!(launch.arguments[0], buffers.normed);
                assert_eq!(launch.arguments[1], buffers.gates);
                assert!(buffers.is_mix_output(launch.arguments[2]));
                let producer = &launches[launch_index - 1];
                assert_eq!(producer.name, "bf16_gemm_kernel");
                assert_eq!(producer.arguments[0], buffers.lowrank);
                assert_eq!(producer.arguments[2], launch.arguments[1]);
            }
            _ => unreachable!(),
        }
        for &output in outputs {
            for &input in inputs {
                if launch.name == "hc_combine_norm_kernel"
                    && launch.arguments[7] == 0
                    && output == 5
                    && input == 0
                {
                    continue;
                }
                assert_ne!(
                    launch.arguments[output], launch.arguments[input],
                    "{} output arg {output} aliases input arg {input}",
                    launch.name
                );
            }
        }
        for (index, &output) in outputs.iter().enumerate() {
            for &other in &outputs[index + 1..] {
                assert_ne!(
                    launch.arguments[output], launch.arguments[other],
                    "{} output args {output} and {other} alias",
                    launch.name
                );
            }
        }
    }
    assert_eq!(fused, expected);
}

#[test]
fn fused_hc_step_preserves_kernel_count_and_removes_split_copies() {
    for tokens in [1, 5] {
        let (buffers, launches) = step_launches_hc(1, tokens, HcKernels::FusedElementwise);
        let actual: Vec<_> = launches
            .iter()
            .map(|launch| (launch.name.clone(), launch.grid))
            .collect();
        assert_eq!(actual, golden_fused(tokens as u32, 1));
        assert_eq!(actual.len(), 29);
        assert_eq!(mock::device_copies().len(), 7);
        assert_fused_buffers(&buffers, &launches, 8);
    }
}

#[test]
fn fused_exact_step_fuses_combine_and_rms_with_exact_epilogues() {
    for tokens in [1, 5] {
        let (buffers, launches) = step_launches_hc(1, tokens, HcKernels::FusedExact);
        let actual: Vec<_> = launches
            .iter()
            .map(|launch| (launch.name.clone(), launch.grid))
            .collect();
        assert_eq!(actual, golden_fused_exact(tokens as u32, 1));
        assert_eq!(actual.len(), 27);
        assert_eq!(mock::device_copies().len(), 7);
        assert!(launches.iter().all(|launch| !matches!(
            launch.name.as_str(),
            "hc_combine_kernel"
                | "hc_gemma_rms_norm_kernel"
                | "hc_combine_norm_partial_kernel"
                | "hc_combine_norm_finish_kernel"
                | "hc_lowrank_silu_kernel"
                | "hc_gated_mix_kernel"
        )));
        assert_fused_buffers(&buffers, &launches, 6);
    }
}

#[test]
fn fused_hc_falls_back_to_legacy_above_five_tokens() {
    // The RMS-reordering variant keeps its M<=5 gate at flat M=20.
    let (_, launches) = step_launches_hc(4, 5, HcKernels::FusedElementwise);
    let actual: Vec<_> = launches
        .iter()
        .map(|launch| (launch.name.clone(), launch.grid))
        .collect();
    assert_eq!(actual, golden(20, 4));
    assert_eq!(mock::device_copies().len(), 11);

    // The bit-exact subset stays active above five rows (Unit EEE):
    // the flat M=20 step is exactly the fused-exact golden plan.
    let (_, launches) = step_launches_hc(4, 5, HcKernels::FusedExact);
    let actual: Vec<_> = launches
        .iter()
        .map(|launch| (launch.name.clone(), launch.grid))
        .collect();
    assert_eq!(actual, golden_fused_exact(20, 4));
}

#[test]
fn hc_kernel_selection_is_legacy_by_default_and_validates_the_flag() {
    assert_eq!(HcKernels::default(), HcKernels::Legacy);
    assert_eq!(HcKernels::parse("legacy").unwrap(), HcKernels::Legacy);
    assert_eq!(
        HcKernels::parse("fused-elementwise").unwrap(),
        HcKernels::FusedElementwise
    );
    assert_eq!(
        HcKernels::parse("fused-exact").unwrap(),
        HcKernels::FusedExact
    );
    assert!(HcKernels::parse("wide").is_err());
}

#[test]
fn fused_hc_ple_keeps_the_materialized_entry_combine() {
    let ctx = context();
    let package = range_package(1, true);
    let directory = kernels();
    let ple = ple_directory();
    let options = ExecutorOptions {
        hc_kernels: HcKernels::FusedElementwise,
        ..ple_options(&package, &ple)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    mock::clear_device_copies();
    executor.step(&[decode(request, 5)]).unwrap();
    let launches = mock::launches();
    assert_eq!(launches.len(), 62);
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "hc_combine_kernel")
            .count(),
        1
    );
    let combine_flags: Vec<u64> = launches
        .iter()
        .filter(|launch| launch.name == "hc_combine_norm_partial_kernel")
        .map(|launch| launch.arguments[6])
        .collect();
    assert_eq!(combine_flags, [1, 1, 0, 1]);
    assert!(launches.iter().all(|launch| !matches!(
        launch.name.as_str(),
        "hc_gemma_rms_norm_kernel" | "hc_lowrank_silu_kernel" | "hc_gated_mix_kernel"
    )));
    assert_eq!(mock::device_copies().len(), 14);
    assert_fused_buffers(&FusedBuffers::of(&executor), &launches, 16);
}

#[test]
fn fused_exact_ple_reuses_the_materialized_combine_for_exact_fused_norm() {
    let ctx = context();
    let package = range_package(1, true);
    let directory = kernels();
    let ple = ple_directory();
    let options = ExecutorOptions {
        hc_kernels: HcKernels::FusedExact,
        ..ple_options(&package, &ple)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    mock::clear_device_copies();
    executor.step(&[decode(request, 5)]).unwrap();
    let launches = mock::launches();
    assert_eq!(launches.len(), 58);
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "hc_combine_kernel")
            .count(),
        1
    );
    let combine_norms: Vec<_> = launches
        .iter()
        .filter(|launch| launch.name == "hc_combine_norm_kernel")
        .collect();
    assert_eq!(combine_norms.len(), 4);
    assert_eq!(
        combine_norms
            .iter()
            .map(|launch| launch.arguments[7])
            .collect::<Vec<_>>(),
        [1, 1, 0, 1]
    );
    assert!(launches.iter().all(|launch| !matches!(
        launch.name.as_str(),
        "hc_gemma_rms_norm_kernel"
            | "hc_combine_norm_partial_kernel"
            | "hc_combine_norm_finish_kernel"
            | "hc_lowrank_silu_kernel"
            | "hc_gated_mix_kernel"
    )));
    assert_eq!(mock::device_copies().len(), 14);
    assert_fused_buffers(&FusedBuffers::of(&executor), &launches, 13);
}

#[test]
fn fused_hc_rank0_boundary_keeps_a_standalone_disjoint_combine() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        hc_kernels: HcKernels::FusedElementwise,
        pipeline_payload: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, 1)]).unwrap();
    let launches = mock::launches();
    assert_eq!(launches.len(), 30);
    let boundary = launches.last().unwrap();
    assert_eq!(boundary.name, "hc_combine_kernel");
    assert_eq!(
        boundary.arguments,
        [
            executor.scratch.streams_b.address(),
            executor.scratch.pending_block.address(),
            executor.scratch.pending_injection.address(),
            executor.scratch.ones.address(),
            executor.scratch.streams_a.address(),
        ]
    );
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
fn load_rejects_a_cubin_hash_mismatch() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let spec = &KernelManifest::parse(REAL_MANIFEST).unwrap().kernels[0];
    std::fs::write(directory.0.join(&spec.cubin), b"wrong bytes").unwrap();
    let result = Layer0Executor::load_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
    );
    assert!(matches!(
        result,
        Err(ExecutorError::KernelHashMismatch(name)) if name == "hc_combine"
    ));
}

#[test]
fn load_rejects_a_missing_entry_symbol() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    mock::fail_once(Operation::ModuleGetFunction);
    let result = Layer0Executor::load_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
    );
    assert!(matches!(
        result,
        Err(ExecutorError::Cuda(CudaError::Driver {
            operation: "cuModuleGetFunction",
            ..
        }))
    ));
}

#[test]
fn load_rejects_an_argument_list_mismatch() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let path = directory.0.join("manifest.json");
    let text = std::fs::read_to_string(&path).unwrap().replacen(
        "\"name\": \"streams_ptr\"",
        "\"name\": \"wrong_ptr\"",
        1,
    );
    std::fs::write(path, text).unwrap();
    let result = Layer0Executor::load_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
    );
    assert!(matches!(
        result,
        Err(ExecutorError::KernelArgumentMismatch(name)) if name == "hc_combine"
    ));
}

#[test]
fn step_batch_1_spec_0_matches_golden_launches() {
    assert_golden(1, 1);
}

#[test]
fn step_batch_4_spec_4_matches_golden_launches() {
    assert_golden(4, 5);
}

#[test]
fn step_batch_16_spec_2_matches_golden_launches() {
    assert_golden(16, 3);
}

#[test]
fn in_flight_launch_buffer_is_freed_after_the_stream_fence() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let executor = load(&ctx, &package, &directory);
    let buffer = ctx.allocate::<u16>(320).unwrap();
    executor
        .launch(
            "hc_lowrank_silu",
            1,
            1,
            1,
            &[buffer.as_arg(), buffer.as_arg()],
        )
        .unwrap();
    mock::clear_calls();
    drop(buffer);
    assert!(!mock::calls().contains(&Operation::MemoryFree));
    executor.stream.synchronize().unwrap();
    assert!(mock::calls().contains(&Operation::MemoryFree));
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
fn variable_length_batches_keep_output_request_order() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let first = executor.acquire().unwrap();
    let second = executor.acquire().unwrap();
    let output = executor
        .step(&[decode(first, 1), decode(second, 3)])
        .unwrap();
    assert_eq!(output.layers[0].requests[0].request, first);
    assert_eq!(output.layers[0].requests[0].snapshots.len(), 1);
    assert_eq!(output.layers[0].requests[1].request, second);
    assert_eq!(output.layers[0].requests[1].snapshots.len(), 3);
    assert_eq!(
        &executor.scratch.output_compact[second.slot_index()][..5],
        [1, 2, 3, 0, 0]
    );
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| launch.grid)
        .collect();
    let expected: Vec<_> = golden(4, 2).into_iter().map(|(_, grid)| grid).collect();
    assert_eq!(actual, expected);
}

#[test]
fn timed_step_records_events_around_each_kernel_only_when_asked() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        kernel_timing: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    let decode = decode(request, 1);
    mock::clear_calls();

    let (output, timing) = executor.step_timed(std::slice::from_ref(&decode)).unwrap();
    assert_eq!(output.layers[0].requests.len(), 1);
    assert_eq!(timing.kernels.len(), 29);
    assert!((timing.gpu_seconds - 0.00125).abs() < 1e-9);
    assert!(
        timing
            .kernels
            .iter()
            .all(|kernel| (kernel.gpu_seconds - 0.00125).abs() < 1e-9)
    );
    // The first timed step fills the event pool; creation order is not the point here.
    let calls: Vec<_> = mock::calls()
        .into_iter()
        .filter(|operation| *operation != Operation::EventCreate)
        .collect();
    let launches: Vec<_> = calls
        .iter()
        .enumerate()
        .filter(|(_, operation)| **operation == Operation::LaunchKernel)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(launches.len(), 29);
    for launch in launches {
        assert_eq!(calls[launch - 1], Operation::EventRecord);
        assert_eq!(calls[launch + 1], Operation::EventRecord);
    }
    let first_download = calls
        .iter()
        .position(|operation| *operation == Operation::CopyDeviceToHost)
        .unwrap();
    let whole_step_end = calls[..first_download]
        .iter()
        .rposition(|operation| *operation == Operation::EventRecord)
        .unwrap();
    assert_eq!(calls[whole_step_end + 1], Operation::EventSynchronize);

    executor.commit(request, 0).unwrap();
    mock::clear_calls();
    let benchmark = executor.bench_step(std::slice::from_ref(&decode)).unwrap();
    assert_eq!(benchmark.kernels.len(), 29);
    assert_eq!(benchmark.output_download_seconds, 0.0);
    assert!(!mock::calls().contains(&Operation::CopyDeviceToHost));
    // Events come from the stream's pool once the first steps have created them.
    assert!(!mock::calls().contains(&Operation::EventCreate));

    // Without kernel timing a step records only its start and end events
    // (staging uploads ride the same stream; no metadata fence, Unit PP).
    let mut untimed = load(&ctx, &package, &directory);
    let request = untimed.acquire().unwrap();
    let decode = super::tests::decode(request, 1);
    untimed.bench_step(std::slice::from_ref(&decode)).unwrap();
    untimed.commit(request, 0).unwrap();
    mock::clear_calls();
    let benchmark = untimed.bench_step(std::slice::from_ref(&decode)).unwrap();
    assert!(benchmark.kernels.is_empty());
    assert!(benchmark.gpu_seconds > 0.0);
    let records = mock::calls()
        .iter()
        .filter(|operation| **operation == Operation::EventRecord)
        .count();
    assert_eq!(records, 2);
}

#[test]
fn timed_step_start_event_follows_input_staging() {
    // gpu_seconds must be launch work only: the start event is recorded after the
    // staging uploads, not before host staging.
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let request = executor.acquire().unwrap();
    let decode = decode(request, 2);
    mock::clear_calls();

    executor.bench_step(std::slice::from_ref(&decode)).unwrap();
    let calls = mock::calls();
    let first_record = calls
        .iter()
        .position(|operation| *operation == Operation::EventRecord)
        .unwrap();
    let last_upload = calls
        .iter()
        .rposition(|operation| *operation == Operation::CopyHostToDevice)
        .unwrap();
    let first_launch = calls
        .iter()
        .position(|operation| *operation == Operation::LaunchKernel)
        .unwrap();
    assert!(
        last_upload < first_record && first_record < first_launch,
        "staging must precede every step event: {calls:?}"
    );
}

#[test]
fn qkvz_bf16_option_switches_the_projection() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        qkvz_bf16: Some(true),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, 1)]).unwrap();
    let launches = mock::launches();
    assert_eq!(launches.len(), 29);
    assert!(
        launches
            .iter()
            .all(|launch| launch.name != "w8a16_gemm_kernel"),
        "{launches:?}"
    );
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
fn cuda_graph_captures_tuned_grouped_moe_and_alignment() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..write_moe_tuning(
            &directory,
            &[
                ("nvfp4_gate_up", 80, "grouped_m16_n32_k128_w4"),
                ("nvfp4_down", 80, "grouped_m16_n32_k128_w4"),
            ],
        )
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    let decode = decode(request, 1);
    let (_, timing) = executor.step_timed(std::slice::from_ref(&decode)).unwrap();
    assert!(timing.graph.instantiate_seconds.is_some());
    let captured = mock::captured_launches();
    assert_eq!(
        captured
            .iter()
            .filter(|launch| launch.name == "moe_align_block_size_kernel")
            .count(),
        1
    );
    let gate = captured
        .iter()
        .find(|launch| launch.name == "nvfp4_gate_up_grouped_kernel")
        .unwrap();
    let down = captured
        .iter()
        .find(|launch| launch.name == "nvfp4_down_grouped_kernel")
        .unwrap();
    assert_eq!(gate.grid, [200, 1, 1]);
    assert_eq!(down.grid, [800, 1, 1]);
    executor.commit(request, 0).unwrap();

    mock::clear_launches();
    mock::clear_graph_launches();
    let (_, timing) = executor.step_timed(std::slice::from_ref(&decode)).unwrap();
    assert!(timing.graph.replay);
    assert!(mock::launches().is_empty());
    assert_eq!(mock::graph_launch_count(), 1);
    assert_eq!(executor.graph_bucket_count(), 1);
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

struct TestNpy {
    descr: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn test_npy(descr: &'static str, shape: &[usize], data: Vec<u8>) -> TestNpy {
    TestNpy {
        descr,
        shape: shape.to_vec(),
        data,
    }
}

fn zeros_f32(shape: &[usize]) -> TestNpy {
    test_npy("<f4", shape, vec![0; shape.iter().product::<usize>() * 4])
}

fn zeros_i32(shape: &[usize]) -> TestNpy {
    test_npy("<i4", shape, vec![0; shape.iter().product::<usize>() * 4])
}

fn values_i32(shape: &[usize], values: &[i32]) -> TestNpy {
    test_npy(
        "<i4",
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn values_i64(shape: &[usize], values: &[i64]) -> TestNpy {
    test_npy(
        "<i8",
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn npy_bytes(array: &TestNpy) -> Vec<u8> {
    let shape = array
        .shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let shape = if array.shape.len() == 1 {
        format!("({shape},)")
    } else {
        format!("({shape})")
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}",
        array.descr
    )
    .into_bytes();
    let padding = (16 - ((10 + header.len() + 1) % 16)) % 16;
    header.extend(std::iter::repeat_n(b' ', padding));
    header.push(b'\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&array.data);
    bytes
}

fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn write_npz(path: &Path, arrays: Vec<(impl AsRef<str>, TestNpy)>) {
    let mut bytes = Vec::new();
    let mut central = Vec::new();
    let mut count = 0_u16;
    for (name, array) in arrays {
        let name = format!("{}.npy", name.as_ref()).into_bytes();
        let data = npy_bytes(&array);
        let offset = bytes.len() as u32;
        bytes.extend_from_slice(b"PK\x03\x04");
        push_u16(&mut bytes, 20);
        push_u16(&mut bytes, 0);
        push_u16(&mut bytes, 0);
        push_u16(&mut bytes, 0);
        push_u16(&mut bytes, 0);
        push_u32(&mut bytes, 0);
        push_u32(&mut bytes, data.len() as u32);
        push_u32(&mut bytes, data.len() as u32);
        push_u16(&mut bytes, name.len() as u16);
        push_u16(&mut bytes, 0);
        bytes.extend_from_slice(&name);
        bytes.extend_from_slice(&data);

        central.extend_from_slice(b"PK\x01\x02");
        push_u16(&mut central, 20);
        push_u16(&mut central, 20);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, 0);
        push_u32(&mut central, data.len() as u32);
        push_u32(&mut central, data.len() as u32);
        push_u16(&mut central, name.len() as u16);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, 0);
        push_u32(&mut central, offset);
        central.extend_from_slice(&name);
        count += 1;
    }
    let central_offset = bytes.len() as u32;
    let central_len = central.len() as u32;
    bytes.extend_from_slice(&central);
    bytes.extend_from_slice(b"PK\x05\x06");
    push_u16(&mut bytes, 0);
    push_u16(&mut bytes, 0);
    push_u16(&mut bytes, count);
    push_u16(&mut bytes, count);
    push_u32(&mut bytes, central_len);
    push_u32(&mut bytes, central_offset);
    push_u16(&mut bytes, 0);
    std::fs::write(path, bytes).unwrap();
}

fn write_spec_capture(directory: &Path) {
    write_npz(
        &directory.join("decode_000003.npz"),
        spec_capture_arrays(""),
    );
}

/// One speculative request with two tokens; `prefix` names the layer (`layer01_` etc.).
fn spec_capture_arrays(prefix: &str) -> Vec<(String, TestNpy)> {
    let mut before_conv = zeros_f32(&[1, 2, CONV_DIM, 7]);
    for channel in 0..CONV_DIM {
        for column in 0..7 {
            let offset = (channel * 7 + column) * 4;
            before_conv.data[offset..offset + 4]
                .copy_from_slice(&((channel + column) as f32).to_le_bytes());
        }
    }
    let mut before_recurrent = zeros_f32(&[1, 2, 48, 128, 128]);
    before_recurrent.data[0..4].copy_from_slice(&7.0_f32.to_le_bytes());
    let initial = RECURRENT_STATE_ELEMENTS * 4;
    before_recurrent.data[initial..initial + 4].copy_from_slice(&42.0_f32.to_le_bytes());
    let arrays = vec![
        ("input_streams", zeros_f32(&[2, HC_STREAMS, HIDDEN_SIZE])),
        ("input_positions", values_i64(&[3, 2], &[8, 9, 8, 9, 8, 9])),
        ("input_pending_block", zeros_f32(&[0])),
        ("input_pending_injection", zeros_f32(&[0])),
        ("query_start_loc", values_i32(&[2], &[0, 2])),
        ("spec_query_start_loc", values_i32(&[2], &[0, 2])),
        ("spec_token_indices", values_i32(&[2], &[0, 1])),
        ("accepted_counts", values_i32(&[1], &[2])),
        ("spec_gdn_conv_before", before_conv),
        ("spec_gdn_recurrent_before", before_recurrent),
        ("spec_gdn_conv_after", zeros_f32(&[1, 2, CONV_DIM, 7])),
        ("spec_gdn_recurrent_after", zeros_f32(&[1, 2, 48, 128, 128])),
        ("router_logits", zeros_f32(&[2, 512])),
        ("router_indices", zeros_i32(&[2, 10])),
        ("router_weights", zeros_f32(&[2, 10])),
        ("output_streams", zeros_f32(&[2, HC_STREAMS, HIDDEN_SIZE])),
        ("output_pending_block", zeros_f32(&[2, HIDDEN_SIZE])),
        ("output_pending_injection", zeros_f32(&[2, HC_STREAMS])),
    ];
    arrays
        .into_iter()
        .filter(|(name, _)| prefix.is_empty() || *name != "query_start_loc")
        .map(|(name, array)| (format!("{prefix}{name}"), array))
        .collect()
}

#[test]
fn capture_mode_uses_spec_layout_and_one_token_parallel_step() {
    let ctx = context();
    let package = tiny_package();
    let kernels = kernels();
    let captures = Directory::new();
    write_spec_capture(&captures.0);
    let parsed = NpzFile::read(captures.0.join("decode_000003.npz")).unwrap();
    let requests = super::capture::read_requests(&parsed, "").unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].state.position, 7);
    assert_eq!(requests[0].state.recurrent[0], 42.0);
    for channel in 0..CONV_DIM {
        for column in 0..3 {
            assert_eq!(
                requests[0].state.conv_history[channel * 3 + column],
                (channel + column + 1) as f32
            );
        }
    }
    mock::clear_launches();
    let report = super::capture::run_capture_without_reference(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &kernels.0,
        &captures.0,
        "decode_000003",
        2,
        &ExecutorOptions {
            kernel_timing: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(report.passed);
    assert_eq!(report.timing.step.kernels.len(), 29);
    let benchmark = report.benchmark.unwrap();
    assert_eq!(benchmark.steps.len(), 2);
    assert!(benchmark.steps.iter().all(|step| step.kernels.len() == 29));
    // Three steps, each followed by its commit's restore launch.
    assert_eq!(mock::launches().len(), 3 * (29 + 1));
}

#[test]
fn capture_graph_parity_compares_eager_and_replay_bit_for_bit() {
    let ctx = context();
    let package = tiny_package();
    let kernels = kernels();
    let captures = Directory::new();
    write_spec_capture(&captures.0);
    mock::clear_graph_launches();
    let report = super::capture::run_capture_graph_parity_without_reference(
        &ctx,
        &package,
        &kernels.0,
        &captures.0,
        "decode_000003",
        &ExecutorOptions::default(),
    )
    .unwrap();
    assert_eq!(report.first_difference, None);
    assert!(report.steps_compared >= 3, "{}", report.steps_compared);
    assert!(report.replay_steps >= 2, "{}", report.replay_steps);
    assert_eq!(mock::graph_launch_count(), report.replay_steps);
}

#[test]
fn capture_hc_parity_compares_legacy_and_fused_exact_bit_for_bit() {
    let ctx = context();
    let package = tiny_package();
    let kernels = kernels();
    let captures = Directory::new();
    write_spec_capture(&captures.0);
    let legacy = load_with(
        &ctx,
        &package,
        &kernels,
        &ExecutorOptions {
            hc_kernels: HcKernels::Legacy,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let fused = load_with(
        &ctx,
        &package,
        &kernels,
        &ExecutorOptions {
            hc_kernels: HcKernels::FusedExact,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    mock::clear_launches();
    let report =
        super::capture::hc_parity_with_executors(legacy, fused, &captures.0, "decode_000003")
            .unwrap();
    assert_eq!(report.steps_compared, 1);
    assert_eq!(report.first_difference, None);
    let launches = mock::launches();
    assert_eq!(launches.len(), 56);
    assert!(
        launches
            .iter()
            .any(|launch| launch.name == "hc_combine_kernel")
    );
    assert!(
        launches
            .iter()
            .any(|launch| launch.name == "hc_combine_norm_kernel")
    );
}

#[test]
fn e1_mock_path_reports_both_profiles() {
    let ctx = context();
    let package = tiny_package();
    let kernels = kernels();
    let files = Directory::new();
    write_npz(
        &files.0.join("input.npz"),
        vec![(
            "request_0_streams",
            zeros_f32(&[1, HC_STREAMS, HIDDEN_SIZE]),
        )],
    );
    write_npz(
        &files.0.join("expected.npz"),
        vec![
            (
                "request_0_streams",
                zeros_f32(&[1, HC_STREAMS, HIDDEN_SIZE]),
            ),
            ("request_0_pending_block", zeros_f32(&[1, HIDDEN_SIZE])),
            ("request_0_pending_injection", zeros_f32(&[1, HC_STREAMS])),
            ("request_0_conv_states", zeros_f32(&[1, CONV_DIM, 3])),
            ("request_0_recurrent_states", zeros_f32(&[1, 48, 128, 128])),
            ("request_0_positions", values_i64(&[1], &[1])),
            ("request_0_router_indices", zeros_i32(&[1, 10])),
            ("request_0_router_weights", zeros_f32(&[1, 10])),
            ("request_0_router_logits", zeros_f32(&[1, 512])),
        ],
    );
    let executor = load(&ctx, &package, &kernels);
    mock::clear_launches();
    let report = super::e1::run_e1_with_executor(
        executor,
        files.0.join("input.npz"),
        files.0.join("expected.npz"),
    )
    .unwrap();
    assert!(report.fixed_tolerance_passed);
    assert!(report.vllm_envelope_passed);
    assert_eq!(
        mock::launches().len(),
        29 + 1,
        "the step and its commit restore"
    );
    assert!(report.failures.is_empty());
}

fn load_with<'ctx>(
    ctx: &'ctx Context,
    package: &[u8],
    directory: &Directory,
    options: &ExecutorOptions,
) -> Result<Layer0Executor<'ctx>, ExecutorError> {
    Layer0Executor::load_timed_impl(
        ctx,
        ExecutionPackage::parse(package).unwrap(),
        &directory.0,
        false,
        options,
    )
    .map(|(executor, _)| executor)
}

fn write_tuning(directory: &Directory, entries: &[(u32, &str)]) -> ExecutorOptions {
    let tuning = W8a16Tuning {
        entries: entries
            .iter()
            .map(|(m_max, variant)| TuningEntry {
                n: QKVZ_WIDTH as u32,
                k: HIDDEN_SIZE as u32,
                m_max: *m_max,
                variant: (*variant).to_owned(),
            })
            .collect(),
        measurements: Vec::new(),
    };
    let path = directory.0.join("tuning.json");
    std::fs::write(&path, tuning.to_json()).unwrap();
    ExecutorOptions {
        w8a16_tuning: Some(path),
        ..ExecutorOptions::default()
    }
}

fn write_moe_tuning(directory: &Directory, entries: &[(&str, u32, &str)]) -> ExecutorOptions {
    let tuning = MoeTuning {
        entries: entries
            .iter()
            .map(|(kernel, m_max, variant)| MoeTuningEntry {
                kernel: (*kernel).to_owned(),
                m_max: *m_max,
                variant: (*variant).to_owned(),
            })
            .collect(),
        measurements: Vec::new(),
    };
    let path = directory.0.join("moe-tuning.json");
    std::fs::write(&path, tuning.to_json()).unwrap();
    ExecutorOptions {
        moe_tuning: Some(path),
        ..ExecutorOptions::default()
    }
}

fn tuning_routing() -> MoeTuningRouting {
    let ids: Vec<i32> = (0..800).map(|index| index % 512).collect();
    MoeTuningRouting {
        decode: ids[..50].to_vec(),
        prefill: [ids.clone(), ids.clone(), ids.clone(), ids],
    }
}

fn w8a16_launch(executor: &mut Layer0Executor<'_>, tokens: usize) -> mock::LaunchRecord {
    w8a16_launch_flat(executor, &[tokens])
}

fn w8a16_launch_flat(executor: &mut Layer0Executor<'_>, tokens: &[usize]) -> mock::LaunchRecord {
    let requests: Vec<_> = (0..tokens.len())
        .map(|_| executor.acquire().unwrap())
        .collect();
    let decodes: Vec<_> = requests
        .iter()
        .zip(tokens)
        .map(|(request, tokens)| decode(*request, *tokens))
        .collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    for request in requests {
        executor.commit(request, 0).unwrap();
        executor.release(request).unwrap();
    }
    mock::launches()
        .into_iter()
        .find(|launch| launch.name.starts_with("w8a16_gem"))
        .unwrap()
}

#[test]
fn cublas_backend_replaces_exactly_the_ten_triton_gemms_in_order() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        kernel_timing: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..4).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 5)).collect();
    mock::clear_launches();
    crate::cuda::cublaslt::mock::clear_calls();
    let (_, timing) = executor.step_timed(&decodes).unwrap();

    let expected: Vec<_> = golden(20, 4)
        .into_iter()
        .filter(|(name, _)| name != "bf16_gemm_kernel")
        .collect();
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(actual, expected);
    let shapes: Vec<_> = crate::cuda::cublaslt::mock::calls()
        .into_iter()
        .filter_map(|call| match call {
            crate::cuda::cublaslt::mock::Call::LayoutCreate { rows, cols, .. } => {
                Some((rows, cols))
            }
            _ => None,
        })
        .collect();
    // Weight layouts (K x N) of the first plan per distinct shape, in step order.
    let weights: Vec<_> = shapes.chunks(3).map(|plan| plan[0]).collect();
    assert_eq!(
        weights,
        [
            (10240, 336),
            (320, 10240),
            (2560, 96),
            (6144, 2560),
            (2560, 512),
            (2560, 1280),
            (640, 2560),
            (2560, 1),
        ]
    );
    assert!(shapes.chunks(3).all(|plan| plan[1].1 == 20));
    let names: Vec<_> = timing
        .kernels
        .iter()
        .map(|kernel| kernel.name.as_str())
        .collect();
    assert_eq!(names.len(), 29);
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "cublas_bf16_gemm")
            .count(),
        10
    );
    assert_eq!(names[2], "cublas_bf16_gemm");
    assert_eq!(names[6], "w8a16_gemm");
}

#[test]
fn fused_hc_keeps_all_ten_gemms_on_cublas() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        hc_kernels: HcKernels::FusedElementwise,
        kernel_timing: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    crate::cuda::cublaslt::mock::clear_calls();
    let (_, timing) = executor.step_timed(&[decode(request, 5)]).unwrap();

    let expected: Vec<_> = golden_fused(5, 1)
        .into_iter()
        .filter(|(name, _)| name != "bf16_gemm_kernel")
        .collect();
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(actual, expected);
    let matmuls = crate::cuda::cublaslt::mock::calls()
        .into_iter()
        .filter(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. }))
        .count();
    assert_eq!(matmuls, 10);
    let names: Vec<_> = timing
        .kernels
        .iter()
        .map(|kernel| kernel.name.as_str())
        .collect();
    assert_eq!(names.len(), 29);
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "cublas_bf16_gemm")
            .count(),
        10
    );
    assert_eq!(names[2], "cublas_bf16_gemm");
    assert_eq!(names[4], "cublas_bf16_gemm");
}

#[test]
fn fused_hc_cuda_graph_captures_and_replays_the_same_launch_plan() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        hc_kernels: HcKernels::FusedElementwise,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    let decode = decode(request, 1);
    let (_, timing) = executor.step_timed(std::slice::from_ref(&decode)).unwrap();
    assert!(timing.graph.instantiate_seconds.is_some());
    let captured: Vec<_> = mock::captured_launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(captured, golden_fused(1, 1));
    executor.commit(request, 0).unwrap();

    mock::clear_launches();
    mock::clear_graph_launches();
    let (_, timing) = executor.step_timed(std::slice::from_ref(&decode)).unwrap();
    assert!(timing.graph.replay);
    assert!(mock::launches().is_empty());
    assert_eq!(mock::graph_launch_count(), 1);
}

#[test]
fn cuda_graph_capture_adds_no_cublas_heuristic_calls() {
    use crate::cuda::cublaslt::mock::{self as cublas_mock, Call};
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let count = |calls: &[Call], heuristic: bool| {
        calls
            .iter()
            .filter(|call| matches!(call, Call::Heuristic { .. }) == heuristic)
            .count()
    };

    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        ..ExecutorOptions::default()
    };
    let mut eager = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = eager.acquire().unwrap();
    cublas_mock::clear_calls();
    eager.step(&[decode(request, 2)]).unwrap();
    let eager_calls = cublas_mock::calls();
    let (eager_heuristics, eager_matmuls) = (
        count(&eager_calls, true),
        eager_calls
            .iter()
            .filter(|call| matches!(call, Call::Matmul { .. }))
            .count(),
    );
    assert!(eager_heuristics > 0 && eager_matmuls > 0);

    // Graph first step = eager warmup + capture enqueue: matmuls double, heuristics do not.
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut graph = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = graph.acquire().unwrap();
    let decodes = [decode(request, 2)];
    cublas_mock::clear_calls();
    graph.step(&decodes).unwrap();
    let calls = cublas_mock::calls();
    assert_eq!(count(&calls, true), eager_heuristics);
    assert_eq!(
        calls
            .iter()
            .filter(|call| matches!(call, Call::Matmul { .. }))
            .count(),
        2 * eager_matmuls
    );
    graph.commit(request, 1).unwrap();

    // Replay enqueues no cuBLASLt calls from the host at all.
    cublas_mock::clear_calls();
    graph.step(&decodes).unwrap();
    assert!(cublas_mock::calls().is_empty());
}

#[test]
fn cublas_backend_rejects_a_short_weight_buffer() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    assert!(matches!(
        executor.step(&[decode(request, 1)]),
        Err(ExecutorError::Cuda(CudaError::InvalidLength {
            what: "GEMM weight",
            ..
        }))
    ));
}

#[test]
fn missing_cublas_library_fails_the_load_with_a_typed_error() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::Cublas {
            library: Some(directory.0.join("libcublasLt.so.13")),
        },
        ..ExecutorOptions::default()
    };
    assert!(matches!(
        load_with(&ctx, &package, &directory, &options),
        Err(ExecutorError::Cuda(CudaError::LibraryLoad { .. }))
    ));
}

#[test]
fn tuning_table_selects_the_w8a16_variant_per_m_bucket() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        kernel_timing: true,
        ..write_tuning(
            &directory,
            &[(1, "n16_k512_w2"), (16, "default"), (48, "n32_k256_w4")],
        )
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let launch = w8a16_launch(&mut executor, 1);
    assert_eq!((launch.grid, launch.block), ([1, 1024, 1], [64, 1, 1]));
    let launch = w8a16_launch(&mut executor, 2);
    assert_eq!((launch.grid, launch.block), ([1, 256, 1], [128, 1, 1]));
    let decodes: Vec<_> = (0..4)
        .map(|_| decode(executor.acquire().unwrap(), 5))
        .collect();
    mock::clear_launches();
    let (_, timing) = executor.step_timed(&decodes).unwrap();
    let launch = mock::launches()
        .into_iter()
        .find(|launch| launch.name == "w8a16_gemm_kernel")
        .unwrap();
    assert_eq!((launch.grid, launch.block), ([2, 512, 1], [128, 1, 1]));
    assert_eq!(timing.kernels[6].name, "w8a16_gemm/n32_k256_w4");

    // Above every bucket, and without a table, the manifest default runs.
    let mut untuned = load(&ctx, &package, &directory);
    let launch = w8a16_launch(&mut untuned, 1);
    assert_eq!((launch.grid, launch.block), ([1, 256, 1], [128, 1, 1]));
}

#[test]
fn tuning_table_parsing_and_validation() {
    let table = W8a16Tuning {
        entries: vec![
            TuningEntry {
                n: 16384,
                k: 2560,
                m_max: 16,
                variant: "n32_k256_w4".to_owned(),
            },
            TuningEntry {
                n: 16384,
                k: 2560,
                m_max: 1,
                variant: "default".to_owned(),
            },
        ],
        measurements: vec![TuningMeasurement {
            n: 16384,
            k: 2560,
            m: 1,
            variant: "default".to_owned(),
            median_seconds: 4e-5,
        }],
    };
    let text = table.to_json();
    let parsed = W8a16Tuning::parse(&text).unwrap();
    assert_eq!(parsed.entries, table.entries);
    assert_eq!(parsed.select(16384, 2560, 1), Some("default"));
    assert_eq!(parsed.select(16384, 2560, 2), Some("n32_k256_w4"));
    assert_eq!(parsed.select(16384, 2560, 16), Some("n32_k256_w4"));
    assert_eq!(parsed.select(16384, 2560, 17), None);
    assert_eq!(parsed.select(2560, 6144, 1), None);

    for bad in [
        text.replace(TUNING_FORMAT, "sm80-w8a16-tuning/v0"),
        text.replace("\"m_max\": 1,", "\"m_max\": 0,"),
        text.replace("\"m_max\": 1,", "\"m_max\": 16,"),
        text.replace("\"variant\": \"default\"", "\"variant\": 3"),
        "{".to_owned(),
    ] {
        assert!(
            matches!(W8a16Tuning::parse(&bad), Err(ExecutorError::Tuning(_))),
            "{bad}"
        );
    }

    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = write_tuning(&directory, &[(1, "n128_k64_w4")]);
    assert!(matches!(
        load_with(&ctx, &package, &directory, &options),
        Err(ExecutorError::Tuning(message)) if message.contains("n128_k64_w4")
    ));
}

#[test]
fn moe_tuning_selects_pair_and_grouped_variants_per_kernel() {
    let table = MoeTuning {
        entries: vec![
            MoeTuningEntry {
                kernel: "nvfp4_gate_up".to_owned(),
                m_max: 1,
                variant: "n16_k128_w4".to_owned(),
            },
            MoeTuningEntry {
                kernel: "nvfp4_gate_up".to_owned(),
                m_max: 48,
                variant: "grouped_m16_n32_k128_w4".to_owned(),
            },
        ],
        measurements: Vec::new(),
    };
    let text = table.to_json();
    let parsed = MoeTuning::parse(&text).unwrap();
    assert_eq!(parsed.entries, table.entries);
    assert_eq!(parsed.select("nvfp4_gate_up", 1), Some("n16_k128_w4"));
    assert_eq!(
        parsed.select("nvfp4_gate_up", 20),
        Some("grouped_m16_n32_k128_w4")
    );
    assert_eq!(parsed.select("nvfp4_gate_up", 49), None);
    assert_eq!(parsed.select("nvfp4_down", 1), None);
    for bad in [
        text.replace(MOE_TUNING_FORMAT, "sm80-moe-tuning/v0"),
        text.replace("\"m_max\": 1,", "\"m_max\": 0,"),
        text.replace("\"kernel\": \"nvfp4_gate_up\"", "\"kernel\": 3"),
        "{".to_owned(),
    ] {
        assert!(matches!(
            MoeTuning::parse(&bad),
            Err(ExecutorError::Tuning(_))
        ));
    }

    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        kernel_timing: true,
        ..write_moe_tuning(
            &directory,
            &[
                ("nvfp4_gate_up", 1, "n16_k128_w4"),
                ("nvfp4_gate_up", 48, "grouped_m16_n32_k128_w4"),
                ("nvfp4_down", 1, "n16_k128_w4"),
                ("nvfp4_down", 80, "grouped_m16_n32_k128_w4"),
            ],
        )
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let launches = |executor: &mut Layer0Executor<'_>, tokens: usize| {
        let requests: Vec<_> = (0..tokens.div_ceil(5))
            .map(|_| executor.acquire().unwrap())
            .collect();
        let decodes: Vec<_> = requests
            .iter()
            .enumerate()
            .map(|(index, request)| decode(*request, (tokens - index * 5).min(5)))
            .collect();
        mock::clear_launches();
        executor.step(&decodes).unwrap();
        for request in requests {
            executor.commit(request, 0).unwrap();
            executor.release(request).unwrap();
        }
        mock::launches()
    };
    let first = launches(&mut executor, 1);
    let gate = first
        .iter()
        .find(|launch| launch.name == "nvfp4_gate_up_kernel")
        .unwrap();
    let down = first
        .iter()
        .find(|launch| launch.name == "nvfp4_down_kernel")
        .unwrap();
    assert_eq!(gate.grid, [400, 1, 1]);
    assert_eq!(down.grid, [1600, 1, 1]);
    assert!(
        !first
            .iter()
            .any(|launch| launch.name == "moe_align_block_size_kernel")
    );
    let large = launches(&mut executor, 20);
    let gate = large
        .iter()
        .find(|launch| launch.name == "nvfp4_gate_up_grouped_kernel")
        .unwrap();
    let down = large
        .iter()
        .find(|launch| launch.name == "nvfp4_down_grouped_kernel")
        .unwrap();
    assert_eq!(gate.grid, [20 * 200, 1, 1]);
    assert_eq!(down.grid, [20 * 800, 1, 1]);
    assert_eq!(
        large
            .iter()
            .filter(|launch| launch.name == "moe_align_block_size_kernel")
            .count(),
        1
    );

    let bad = write_moe_tuning(&directory, &[("nvfp4_down", 1, "missing")]);
    assert!(matches!(
        load_with(&ctx, &package, &directory, &bad),
        Err(ExecutorError::Tuning(message)) if message.contains("missing")
    ));
}

#[test]
fn moe_tuning_lut16_splitk_and_gemv_builds_launch_their_phases() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = write_moe_tuning(
        &directory,
        &[
            ("nvfp4_gate_up", 5, "splitk5_lut16_n32_k128_w4"),
            ("nvfp4_down", 5, "lut16_n32_k128_w4"),
            ("nvfp4_gate_up", 80, "default"),
            ("nvfp4_down", 80, "default"),
        ],
    );
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, 5)]).unwrap();
    let launches = mock::launches();
    let names: Vec<_> = launches.iter().map(|launch| launch.name.as_str()).collect();
    let partial = names
        .iter()
        .position(|name| *name == "nvfp4_gate_up_lut16_splitk_kernel")
        .unwrap();
    assert_eq!(launches[partial].grid, [5 * 10 * 20 * 5, 1, 1]);
    assert_eq!(names[partial + 1], "nvfp4_gate_up_splitk_finalize_kernel");
    assert_eq!(launches[partial + 1].grid, [5 * 10, 1, 1]);
    let down = launches
        .iter()
        .find(|launch| launch.name == "nvfp4_down_lut16_kernel")
        .unwrap();
    assert_eq!(down.grid, [5 * 800, 1, 1]);
    assert!(!names.contains(&"moe_align_block_size_kernel"));
    // The default step has 29 launches; the gate-up finalize adds one.
    assert_eq!(launches.len(), 30);
    executor.commit(request, 0).unwrap();
    executor.release(request).unwrap();

    let bad = write_moe_tuning(
        &directory,
        &[("nvfp4_gate_up", 5, "splitk5_lut16_n32_k128_w4_fin")],
    );
    assert!(matches!(
        load_with(&ctx, &package, &directory, &bad),
        Err(ExecutorError::Tuning(message)) if message.contains("finalize")
    ));
}

#[test]
fn every_kernel_variant_is_hash_checked_and_resolved_at_load() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    mock::clear_calls();
    let _executor = load(&ctx, &package, &directory);
    let resolved = mock::calls()
        .iter()
        .filter(|operation| **operation == Operation::ModuleGetFunction)
        .count();
    let expected: usize = KernelManifest::parse(REAL_MANIFEST)
        .unwrap()
        .kernels
        .iter()
        .map(|kernel| 1 + kernel.variants.len())
        .sum();
    assert_eq!(resolved, expected);

    std::fs::write(directory.0.join("w8a16_gemm.n32_k512_w2.cubin"), b"wrong").unwrap();
    let result = Layer0Executor::load_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
    );
    assert!(matches!(
        result,
        Err(ExecutorError::KernelHashMismatch(name)) if name == "w8a16_gemm/n32_k512_w2"
    ));
}

#[test]
fn manifest_variants_are_validated() {
    let manifest: serde_json::Value = serde_json::from_str(REAL_MANIFEST).unwrap();
    let edit = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut manifest = manifest.clone();
        let kernel = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|kernel| kernel["name"] == "w8a16_gemm")
            .unwrap();
        change(&mut kernel["variants"]);
        KernelManifest::parse(&manifest.to_string())
    };
    assert_eq!(
        edit(&|_| {})
            .unwrap()
            .kernels
            .iter()
            .find(|kernel| kernel.name == "w8a16_gemm")
            .unwrap()
            .variants
            .len(),
        19
    );
    let changes: [&dyn Fn(&mut serde_json::Value); 5] = [
        &|variants| variants[1]["name"] = variants[0]["name"].clone(),
        &|variants| variants[0]["name"] = "default".into(),
        &|variants| variants[0]["shared_memory_bytes"] = 49153.into(),
        &|variants| variants[0]["hidden_arguments"] = serde_json::json!([]),
        &|variants| variants[0]["cubin"] = "../x.cubin".into(),
    ];
    for change in changes {
        assert!(matches!(edit(change), Err(ExecutorError::Manifest(_))));
    }
}

#[test]
fn tune_times_every_w8a16_build_at_each_m() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let executor = load(&ctx, &package, &directory);
    mock::clear_launches();
    let tuning = executor.tune_w8a16(&[1, 48], 2).unwrap();
    let launches = mock::launches();
    assert_eq!(launches.len(), (19 + 18) * (3 + 2));
    assert!(
        launches
            .iter()
            .all(|launch| launch.name.starts_with("w8a16_gem"))
    );
    assert_eq!(launches[0].grid, [1, 256, 1]);
    assert_eq!(launches[5].grid, [1, 1024, 1]);
    assert_eq!(launches[90].grid, [512, 1, 1]);
    assert_eq!(launches[95].grid, [3, 256, 1]);
    assert_eq!(tuning.measurements.len(), 37);
    assert!(
        tuning
            .measurements
            .iter()
            .all(|measurement| (measurement.median_seconds - 0.00125).abs() < 1e-9)
    );
    // Mock timings tie, so the first-measured default wins every bucket.
    assert_eq!(
        tuning
            .entries
            .iter()
            .map(|entry| (entry.m_max, entry.variant.as_str()))
            .collect::<Vec<_>>(),
        [(1, "default"), (48, "default")]
    );
    assert!(executor.tune_w8a16(&[81], 1).is_err());
    assert!(executor.tune_w8a16(&[1], 0).is_err());
}

#[test]
fn w8a16_gemv_tuning_is_limited_to_m5() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = write_tuning(&directory, &[(5, "gemv_n32_k128_w4"), (16, "default")]);
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    for tokens in [1, 5] {
        let launch = w8a16_launch(&mut executor, tokens);
        assert_eq!(launch.name, "w8a16_gemv_kernel");
        assert_eq!((launch.grid, launch.block), ([512, 1, 1], [128, 1, 1]));
    }
    let launch = w8a16_launch_flat(&mut executor, &[3, 3]);
    assert_eq!(launch.name, "w8a16_gemm_kernel");
    assert_eq!(launch.grid, [1, 256, 1]);

    let bad = write_tuning(&directory, &[(6, "gemv_n32_k128_w4")]);
    assert!(matches!(
        load_with(&ctx, &package, &directory, &bad),
        Err(ExecutorError::Tuning(message)) if message.contains("m_max <= 5")
    ));
}

fn shared_step_launches(
    executor: &mut Layer0Executor<'_>,
    tokens: &[usize],
) -> Vec<mock::LaunchRecord> {
    let requests: Vec<_> = (0..tokens.len())
        .map(|_| executor.acquire().unwrap())
        .collect();
    let decodes: Vec<_> = requests
        .iter()
        .zip(tokens)
        .map(|(request, tokens)| decode(*request, *tokens))
        .collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    for request in requests {
        executor.commit(request, 0).unwrap();
        executor.release(request).unwrap();
    }
    mock::launches()
}

#[test]
fn quantize_w8a16_rows_matches_the_export_formula() {
    // BF16 bits for [0.5, -1.0, 0.25, 0.0] and an all-zero row.
    let bits = [0x3F00, 0xBF80, 0x3E80, 0, 0, 0, 0, 0];
    let (mut quantized, mut scales) = ([0_i8; 8], [0.0_f32; 2]);
    quantize_w8a16_rows(&bits, 4, &mut quantized, &mut scales).unwrap();
    assert_eq!(scales[0], 1.0 / 127.0);
    assert_eq!(&quantized[..4], &[64, -127, 32, 0]);
    assert_eq!(scales[1], 1e-8 / 127.0);
    assert_eq!(&quantized[4..], &[0, 0, 0, 0]);
}

#[test]
fn shared_int8_launches_gemvs_in_order_at_m_up_to_5() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        shared_int8: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    for suffix in [
        SHARED_GATE_UP_Q,
        SHARED_GATE_UP_SCALE,
        SHARED_DOWN_Q,
        SHARED_DOWN_SCALE,
    ] {
        assert!(
            executor
                .tensors
                .contains_key(&format!("layers.0.mlp.{suffix}")),
            "missing {suffix}"
        );
    }
    assert_eq!(
        executor.footprint.weights,
        load(&ctx, &package, &directory).footprint.weights + SHARED_INT8_LAYER_BYTES
    );

    for tokens in [1_usize, 5] {
        let launches = shared_step_launches(&mut executor, &[tokens]);
        let position = |name: &str| {
            launches
                .iter()
                .position(|launch| launch.name == name)
                .unwrap_or_else(|| panic!("missing {name} at {tokens} tokens"))
        };
        // Routed experts, then shared gate_up GEMV, fused down GEMV, reduce:
        // the shared expert is complete before its only consumer runs, and
        // the fused build drops the standalone silu_and_mul launch.
        assert!(position("nvfp4_down_kernel") < position("w8a16_gemv_kernel"));
        assert!(position("w8a16_gemv_kernel") < position("w8a16_gemv_silu_kernel"));
        assert!(position("w8a16_gemv_silu_kernel") < position("moe_reduce_shared_gate_kernel"));
        assert!(
            launches
                .iter()
                .all(|launch| launch.name != "silu_and_mul_kernel")
        );
        let gate_up = &launches[position("w8a16_gemv_kernel")];
        assert_eq!(gate_up.grid, [40, 1, 1]);
        assert_eq!(&gate_up.arguments[4..], &[tokens as u64, 1280, 2560]);
        let down = &launches[position("w8a16_gemv_silu_kernel")];
        assert_eq!(down.grid, [80, 1, 1]);
        assert_eq!(&down.arguments[4..], &[tokens as u64, 2560, 640]);
        // Buffer flow: down reads gate_up's output buffer (gate||up rows),
        // writes the shared output the reduce consumes, and the int8
        // weights/scales are distinct allocations from every activation.
        assert_eq!(down.arguments[0], gate_up.arguments[3]);
        assert_eq!(
            gate_up.arguments[3],
            executor.scratch.shared_gate_up.address()
        );
        assert_eq!(down.arguments[3], executor.scratch.shared_output.address());
        let reduce = &launches[position("moe_reduce_shared_gate_kernel")];
        assert_eq!(reduce.arguments[1], down.arguments[3]);
        let TensorBuffer::I8(gate_q) =
            &executor.tensors["layers.0.mlp.shared_expert.gate_up_proj.sm80_w8a16_q"]
        else {
            panic!("gate_up int8 copy has the wrong buffer type")
        };
        assert_eq!(gate_up.arguments[1], gate_q.address());
        assert_ne!(gate_up.arguments[1], gate_up.arguments[2]);
        assert_ne!(down.arguments[1], gate_up.arguments[1]);
        for launch in [gate_up, down] {
            assert!(![launch.arguments[0], launch.arguments[3]].contains(&launch.arguments[1]));
        }
    }

    // Above the GEMV bound the BF16 sequence (GEMM, silu, GEMM) returns.
    let launches = shared_step_launches(&mut executor, &[3, 3]);
    assert!(
        launches
            .iter()
            .any(|launch| launch.name == "silu_and_mul_kernel")
    );
    assert!(
        launches
            .iter()
            .all(|launch| launch.name != "w8a16_gemv_silu_kernel")
    );
}

#[test]
fn shared_int8_tuning_entry_can_restore_the_plain_down_gemv() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let tuning = W8a16Tuning {
        entries: vec![TuningEntry {
            n: HIDDEN_SIZE as u32,
            k: SHARED_DOWN_K as u32,
            m_max: 5,
            variant: "gemv_n32_k128_w4".to_owned(),
        }],
        measurements: Vec::new(),
    };
    let path = directory.0.join("tuning.json");
    std::fs::write(&path, tuning.to_json()).unwrap();
    let options = ExecutorOptions {
        shared_int8: true,
        w8a16_tuning: Some(path),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let launches = shared_step_launches(&mut executor, &[5]);
    let names: Vec<_> = launches.iter().map(|launch| launch.name.as_str()).collect();
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "w8a16_gemv_kernel")
            .count(),
        2
    );
    assert!(!names.contains(&"w8a16_gemv_silu_kernel"));
    let silu = names
        .iter()
        .position(|name| *name == "silu_and_mul_kernel")
        .unwrap();
    let gemvs: Vec<_> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| **name == "w8a16_gemv_kernel")
        .map(|(index, _)| index)
        .collect();
    assert!(gemvs[0] < silu && silu < gemvs[1]);

    // The silu-fused build must never be selected for a plain GEMM shape.
    let bad = write_tuning(&directory, &[(5, "gemv_silu_n32_k128_w4")]);
    assert!(matches!(
        load_with(&ctx, &package, &directory, &bad),
        Err(ExecutorError::Tuning(message)) if message.contains("applies silu_and_mul")
    ));
}

#[test]
fn tune_w8a16_covers_the_shared_shapes_only_with_shared_int8() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        shared_int8: true,
        ..ExecutorOptions::default()
    };
    let executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let tuning = executor.tune_w8a16(&[1, 48], 1).unwrap();
    let shapes: Vec<_> = tuning
        .entries
        .iter()
        .map(|entry| (entry.n, entry.k, entry.m_max))
        .collect();
    assert_eq!(
        shapes,
        [
            (16384, 2560, 1),
            (16384, 2560, 48),
            (1280, 2560, 1),
            (2560, 640, 1),
        ]
    );
    assert!(tuning.measurements.iter().any(|measurement| {
        (measurement.n, measurement.k) == (2560, 640)
            && measurement.variant == "gemv_silu_n32_k128_w4"
    }));
    assert!(tuning.measurements.iter().all(|measurement| {
        measurement.variant != "gemv_silu_n32_k128_w4"
            || (measurement.n, measurement.k) == (2560, 640)
    }));

    let plain = load(&ctx, &package, &directory);
    let tuning = plain.tune_w8a16(&[1], 1).unwrap();
    assert!(
        tuning
            .entries
            .iter()
            .all(|entry| (entry.n, entry.k) == (16384, 2560))
    );
}

#[test]
fn tune_moe_times_both_projections_and_every_variant() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let executor = load(&ctx, &package, &directory);
    mock::clear_launches();
    let routing = tuning_routing();
    let tuning = executor.tune_moe(&[1, 48], 2, &routing).unwrap();
    let launches = mock::launches();
    // Per (M, projection): 5 launches of each of 10 candidates, with grouped builds
    // adding alignment and two split-K builds adding their finalize (13 kernels per set).
    assert_eq!(launches.len(), 2 * 2 * 5 * 13);
    assert_eq!(launches[0].name, "nvfp4_gate_up_kernel");
    assert_eq!(launches[0].grid, [200, 1, 1]);
    assert_eq!(launches[65].name, "nvfp4_down_kernel");
    assert_eq!(launches[65].grid, [800, 1, 1]);
    assert_eq!(launches[130].grid, [48 * 200, 1, 1]);
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "moe_align_block_size_kernel")
            .count(),
        20
    );
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name.ends_with("_splitk_finalize_kernel"))
            .count(),
        40
    );
    assert_eq!(tuning.measurements.len(), 40);
    assert_eq!(tuning.entries.len(), 4);
    assert!(tuning.measurements.iter().all(|measurement| {
        let expected = if measurement.variant.starts_with("grouped_")
            || measurement.variant.starts_with("splitk")
        {
            0.0025
        } else {
            0.00125
        };
        (measurement.median_seconds - expected).abs() < 1e-9
    }));
    assert!(
        tuning
            .entries
            .iter()
            .all(|entry| entry.variant == "default")
    );
    assert!(executor.tune_moe(&[81], 1, &routing).is_err());
    assert!(executor.tune_moe(&[1], 0, &routing).is_err());
}

#[test]
fn moe_tuning_routing_reads_decode_and_samples_all_prefill_layers() {
    let directory = Directory::new();
    let decode: Vec<i32> = (0..50).map(|index| (index * 3) % 512).collect();
    write_npz(
        &directory.0.join("decode_000003.npz"),
        vec![("router_indices", values_i32(&[5, 10], &decode))],
    );
    let mut arrays = Vec::new();
    for (layer, prefix) in ["", "layer01_", "layer02_", "layer03_"].iter().enumerate() {
        let ids: Vec<i32> = (0..80)
            .map(|index| (index * 7 + layer as i32 * 11) % 512)
            .collect();
        arrays.push((
            format!("{prefix}router_indices"),
            values_i32(&[8, 10], &ids),
        ));
    }
    write_npz(&directory.0.join("prefill_000000.npz"), arrays);
    let routing = MoeTuningRouting::from_capture(&directory.0, "decode_000003").unwrap();
    assert_eq!(routing.ids_for_m(1), decode[..10]);
    assert_eq!(routing.ids_for_m(5), decode);
    let large = routing.ids_for_m(20);
    assert_eq!(large.len(), 200);
    assert_eq!(
        &large[..10],
        &(0..10).map(|index| index * 7).collect::<Vec<_>>()
    );
    assert_eq!(
        &large[10..20],
        &(0..10)
            .map(|index| (index * 7 + 11) % 512)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        &large[40..50],
        &(10..20).map(|index| index * 7).collect::<Vec<_>>()
    );
}

fn load_range<'ctx>(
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

/// Three layers' golden launches; PLE (kv_proj GEMM, gate, short convolution) follows layer 1's
/// entry combine.
fn range_golden(m: u32, batch: u32) -> Vec<(String, [u32; 3])> {
    let mut launches = golden(m, batch);
    let mut layer1 = golden(m, batch);
    layer1.splice(
        1..1,
        [
            ("bf16_gemm_kernel".to_owned(), [m.div_ceil(16), 400, 1]),
            ("ple_gate_kernel".to_owned(), [m, 4, 1]),
            ("ple_short_conv_kernel".to_owned(), [m, 20, 1]),
        ],
    );
    launches.extend(layer1);
    launches.extend(golden(m, batch));
    launches
}

#[test]
fn range_step_with_ple_matches_golden_launches_and_stages_embeddings() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.layers(), [0, 1, 2]);
    let requests: Vec<_> = (0..2).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 3)).collect();
    mock::clear_launches();
    let output = executor.step(&decodes).unwrap();
    let launches = mock::launches();
    let actual: Vec<_> = launches
        .iter()
        .map(|launch| (launch.name.clone(), launch.grid))
        .collect();
    assert_eq!(actual.len(), 3 * 29 + 3);
    assert_eq!(actual, range_golden(6, 2));
    let conv = launches
        .iter()
        .find(|launch| launch.name == "ple_short_conv_kernel")
        .unwrap();
    assert_eq!(conv.block, [256, 1, 1]);

    assert_eq!(
        output
            .layers
            .iter()
            .map(|layer| layer.layer)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    for (position, layer) in output.layers.iter().enumerate() {
        assert_eq!(layer.requests.len(), 2);
        let ple_len = layer.requests[1].snapshots[2].ple_conv_history_bf16.len();
        assert_eq!(ple_len, if position == 1 { PLE_STATE_ELEMENTS } else { 0 });
    }
    // Every head size is 1, so each token's 16 rows are table rows 0..15 in order.
    let table = ple_table();
    let staged = executor.ple.as_ref().unwrap().staged.as_slice().unwrap();
    for token in 0..6 {
        for (index, &byte) in table.iter().enumerate() {
            let expected = e1::f32_to_bf16(crate::reference::decode_fp8_e4m3(byte));
            assert_eq!(staged[token * PLE_EMBED + index], expected);
        }
    }
    // The dequantization table holds the per-value rounding for every FP8 byte, NaNs included.
    let (_, host) = executor.ple_host().unwrap();
    let bytes: Vec<u8> = (0..=255).collect();
    let mut bf16 = vec![0; 256];
    host.dequantize(&bytes, &mut bf16);
    for (&byte, &value) in bytes.iter().zip(&bf16) {
        let expected = crate::reference::decode_fp8_e4m3(byte) * host.scale;
        assert_eq!(value, e1::f32_to_bf16(expected), "byte {byte:#04x}");
    }
}

#[test]
fn flatten_injections_places_compact_tokens_per_layer_slot() {
    let injection = |streams: Vec<Vec<u16>>, pending: bool| LayerInjection {
        streams_bf16: streams,
        pending_block_bf16: pending.then(|| vec![vec![7; 2 * HIDDEN_SIZE], vec![8; HIDDEN_SIZE]]),
        pending_injection_bf16: pending
            .then(|| vec![vec![9; 2 * HC_STREAMS], vec![10; HC_STREAMS]]),
    };
    let flat = flatten_injections(
        &[2, 1],
        3,
        &[
            injection(vec![vec![1; 2 * HC_WIDTH], vec![2; HC_WIDTH]], true),
            injection(vec![vec![3; 2 * HC_WIDTH], vec![4; HC_WIDTH]], false),
        ],
    )
    .unwrap();
    let slot = MAX_TOKENS * MAX_REQUESTS;
    assert_eq!(flat.streams[0], 1);
    assert_eq!(flat.streams[2 * HC_WIDTH], 2);
    assert_eq!(flat.streams[slot * HC_WIDTH], 3);
    assert_eq!(flat.streams[(slot + 2) * HC_WIDTH], 4);
    assert_eq!(flat.block[0], 7);
    assert_eq!(flat.block[2 * HIDDEN_SIZE], 8);
    assert_eq!(flat.injection[0], 9);
    assert_eq!(flat.has_pending[..4], [1, 1, 1, 0]);
    assert!(
        flat.has_pending[slot..slot + 3]
            .iter()
            .all(|flag| *flag == 0)
    );

    // Wrong slot count, ragged rows and half a pending pair are typed errors.
    assert!(matches!(
        flatten_injections(&[1], 3, &[]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let mut ragged = injection(vec![vec![0; HC_WIDTH]], false);
    ragged.streams_bf16[0].pop();
    assert!(matches!(
        flatten_injections(&[1], 2, &[ragged]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let mut half = injection(vec![vec![0; HC_WIDTH]], false);
    half.pending_block_bf16 = Some(vec![vec![0; HIDDEN_SIZE]]);
    assert!(matches!(
        flatten_injections(&[1], 2, &[half]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    assert!(flatten_injections(&[1], 1, &[]).unwrap().streams.is_empty());
}

#[test]
fn isolated_step_keeps_the_chained_launch_list_and_stays_eager() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();
    let mut options = ple_options(&package, &table);
    options.cuda_graph = true;
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    let decodes = vec![decode(request, 2)];
    let injections: Vec<_> = (0..2)
        .map(|_| LayerInjection {
            streams_bf16: vec![vec![0; 2 * HC_WIDTH]],
            pending_block_bf16: Some(vec![vec![0; 2 * HIDDEN_SIZE]]),
            pending_injection_bf16: Some(vec![vec![0; 2 * HC_STREAMS]]),
        })
        .collect();
    mock::clear_launches();
    mock::clear_graph_launches();
    let (output, timing) = executor.step_isolated_timed(&decodes, &injections).unwrap();
    let isolated: Vec<_> = mock::launches()
        .iter()
        .map(|launch| (launch.name.clone(), launch.grid))
        .collect();
    assert_eq!(isolated, range_golden(2, 1));
    assert!(!timing.graph.replay);
    assert_eq!(mock::graph_launch_count(), 0);
    assert_eq!(executor.graph_bucket_count(), 0);
    assert_eq!(output.layers.len(), 3);
    executor.commit(request, 1).unwrap();
    // A wrong injection count fails before any launch.
    mock::clear_launches();
    assert!(matches!(
        executor.step_isolated_timed(&decodes, &injections[..1]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    assert!(mock::launches().is_empty());
}

#[test]
fn range_commit_restores_every_layer_and_the_ple_state() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
fn stage_breakdown_accounts_for_staging_and_prefetch_is_state_free() {
    // Unit PP: the stage breakdown names every part of stage_inputs, the
    // early prefetch touches no executor state and stages bit-identical
    // PLE rows, and no event is synchronized between the staging uploads
    // and the first kernel (the metadata fence is gone).
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    let table = ple_directory();

    let staged_rows = |prefetch: bool| {
        let options = ple_options(&package, &table);
        let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
        let request = executor.acquire().unwrap();
        if prefetch {
            let (context, position, step_tokens) = {
                let slot = &executor.slots[0];
                (slot.ngram_context, slot.position, slot.step_tokens.clone())
            };
            executor
                .prefetch_token_inputs(request, &[100, 101, 102])
                .unwrap();
            let slot = &executor.slots[0];
            assert_eq!(slot.ngram_context, context, "prefetch must not move state");
            assert_eq!(slot.position, position);
            assert_eq!(slot.step_tokens, step_tokens);
            assert!(!slot.is_pending());
            assert!(executor.prefetch_token_inputs(request, &[]).is_err());
            executor.prefetch_token_inputs(request, &[1; 80]).unwrap();
            assert!(executor.prefetch_token_inputs(request, &[1; 81]).is_err());
        }
        mock::clear_calls();
        let timing = executor.bench_step(&[decode(request, 3)]).unwrap();
        let rows =
            executor.ple.as_ref().unwrap().staged.as_slice().unwrap()[..3 * PLE_EMBED].to_vec();
        (timing, rows, mock::calls())
    };

    let (timing, rows, calls) = staged_rows(true);
    let (_, plain_rows, _) = staged_rows(false);
    assert_eq!(rows, plain_rows, "prefetch must not change staged bytes");

    let ple = timing.ple;
    let accounted = timing.stage.named_seconds()
        + timing.stage.other_seconds
        + ple.ids_seconds
        + ple.gather_seconds
        + ple.dequant_seconds
        + ple.upload_seconds;
    assert!(
        (accounted - timing.stage_inputs_seconds).abs() < 0.002,
        "breakdown {accounted} vs stage_inputs {}",
        timing.stage_inputs_seconds
    );
    assert_eq!(timing.stage.fence_seconds, 0.0);
    assert!(timing.stage.uploads_seconds >= 0.0 && timing.stage.other_seconds >= 0.0);

    let first_upload = calls
        .iter()
        .position(|operation| *operation == Operation::CopyHostToDevice)
        .unwrap();
    let first_launch = calls
        .iter()
        .position(|operation| *operation == Operation::LaunchKernel)
        .unwrap();
    assert!(
        !calls[first_upload..first_launch].contains(&Operation::EventSynchronize),
        "no fence sync between uploads and kernels: {calls:?}"
    );
}

#[test]
fn ple_packages_need_their_host_table_and_token_ids() {
    let ctx = context();
    let package = range_package(2, true);
    let directory = kernels();
    assert!(matches!(
        load_range(&ctx, &package, &directory, &ExecutorOptions::default()),
        Err(ExecutorError::Ple(_))
    ));
    assert!(matches!(
        open_host_tensors(&package, &ExecutorOptions::default()),
        Err(ExecutorError::Ple(_))
    ));
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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

#[test]
fn ranges_without_ple_run_each_layer_with_its_own_state() {
    let ctx = context();
    let package = range_package(1, false);
    let directory = kernels();
    let mut executor = load_range(&ctx, &package, &directory, &ExecutorOptions::default()).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    let output = executor.step(&[decode(request, 2)]).unwrap();
    let mut expected = golden(2, 1);
    expected.extend(golden(2, 1));
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(output.layers.len(), 2);
    assert_ne!(
        executor.states[0].gdn().unwrap().recurrent.address(),
        executor.states[1].gdn().unwrap().recurrent.address()
    );
}

fn f32_values(shape: &[usize], values: impl Iterator<Item = f32>) -> TestNpy {
    test_npy("<f4", shape, values.flat_map(f32::to_le_bytes).collect())
}

#[test]
fn e1_range_mock_compares_every_layer_and_the_ple_state() {
    let ctx = context();
    let package = range_package(2, true);
    let kernels = kernels();
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let files = Directory::new();
    write_npz(
        &files.0.join("input.npz"),
        vec![
            (
                "request_0_streams",
                zeros_f32(&[2, HC_STREAMS, HIDDEN_SIZE]),
            ),
            ("request_0_token_ids", values_i64(&[2], &[5, 6])),
            ("request_0_ngram_context", values_i64(&[2], &[3, 4])),
        ],
    );
    let mut expected = Vec::new();
    for layer in 0..3 {
        let prefix = format!("request_0_layer_{layer}_");
        for (name, array) in [
            ("streams", zeros_f32(&[2, HC_STREAMS, HIDDEN_SIZE])),
            ("pending_block", zeros_f32(&[2, HIDDEN_SIZE])),
            ("pending_injection", zeros_f32(&[2, HC_STREAMS])),
            ("conv_states", zeros_f32(&[2, CONV_DIM, 3])),
            ("recurrent_states", zeros_f32(&[2, 48, 128, 128])),
            ("positions", values_i64(&[2], &[1, 2])),
            ("router_indices", zeros_i32(&[2, 10])),
            ("router_weights", zeros_f32(&[2, 10])),
        ] {
            expected.push((format!("{prefix}{name}"), array));
        }
    }
    // A wrong PLE history must fail only through the layer-1 ple_conv gate.
    expected.push((
        "request_0_layer_1_ple_conv_states".to_owned(),
        f32_values(
            &[2, HC_WIDTH, PLE_STATE_LEN],
            std::iter::repeat_n(1.0, 2 * PLE_STATE_ELEMENTS),
        ),
    ));
    write_npz(&files.0.join("expected.npz"), expected);
    let executor = load_range(&ctx, &package, &kernels, &options).unwrap();
    mock::clear_launches();
    let report = super::e1::run_e1_with_executor(
        executor,
        files.0.join("input.npz"),
        files.0.join("expected.npz"),
    )
    .unwrap();
    // Three PLE launches in the step, then one commit restore per GDN layer.
    assert_eq!(mock::launches().len(), 3 * 29 + 3 + 3);
    assert!(!report.vllm_envelope_passed);
    assert_eq!(
        report.failures,
        ["layer 1: ple_conv failed the vLLM envelope"]
    );
}

#[test]
fn capture_range_reads_layer_prefixed_arrays_and_checks_the_ple_lookup() {
    let ctx = context();
    let package = range_package(2, true);
    let kernels = kernels();
    let table = ple_directory();
    let options = ple_options(&package, &table);
    let captures = Directory::new();
    let mut arrays = spec_capture_arrays("");
    arrays.extend(spec_capture_arrays("layer01_"));
    arrays.extend(spec_capture_arrays("layer02_"));
    let window = PLE_STATE_LEN + 4;
    let mut before = vec![0.0_f32; HC_WIDTH * window];
    for channel in 0..HC_WIDTH {
        for column in 0..window {
            before[channel * window + column] = column as f32;
        }
    }
    // Every head size is 1: each token hashes to rows 0..15, whose bytes ple_table() holds.
    let ids: Vec<i64> = (0..2).flat_map(|_| 0..16).collect();
    let embeddings = (0..2).flat_map(|_| {
        ple_table()
            .into_iter()
            .map(|byte| e1::bf16_to_f32(e1::f32_to_bf16(crate::reference::decode_fp8_e4m3(byte))))
    });
    arrays.extend([
        (
            "layer01_ple_input_ids".to_owned(),
            values_i64(&[2], &[11, 12]),
        ),
        (
            "layer01_ple_ngram_context".to_owned(),
            values_i64(&[1, 2], &[9, 10]),
        ),
        (
            "layer01_ple_ngram_ids".to_owned(),
            values_i64(&[2, 16], &ids),
        ),
        (
            "layer01_ple_embeddings".to_owned(),
            f32_values(&[2, PLE_EMBED], embeddings),
        ),
        (
            // vLLM records the spec state row of the first slot only: [request, channel, window].
            "layer01_ple_spec_conv_before".to_owned(),
            f32_values(&[1, HC_WIDTH, window], before.into_iter()),
        ),
        (
            "layer01_ple_spec_conv_after".to_owned(),
            zeros_f32(&[1, HC_WIDTH, window]),
        ),
    ]);
    write_npz(&captures.0.join("decode_000003.npz"), arrays);
    let parsed = NpzFile::read(captures.0.join("decode_000003.npz")).unwrap();
    let requests = super::capture::read_requests(&parsed, "layer02_").unwrap();
    assert_eq!(requests[0].state.position, 7);
    // accepted_counts = 2 makes window columns 1..=9 the committed PLE history.
    let ple = super::capture::read_ple(&parsed, "layer01_", &requests).unwrap();
    for channel in [0, HC_WIDTH - 1] {
        let history = &ple.histories[0][channel * PLE_STATE_LEN..(channel + 1) * PLE_STATE_LEN];
        assert!(
            history
                .iter()
                .copied()
                .eq((1..=9).map(|column| column as f32))
        );
    }

    let report = super::capture::run_capture_without_reference(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &kernels.0,
        &captures.0,
        "decode_000003",
        0,
        &ExecutorOptions {
            kernel_timing: true,
            ..options
        },
    )
    .unwrap();
    assert!(report.passed);
    assert_eq!(report.timing.step.kernels.len(), 3 * 29 + 3);
}

#[test]
fn capture_rejects_missing_layer_arrays_and_out_of_range_ple_windows() {
    let captures = Directory::new();
    write_npz(
        &captures.0.join("decode_000003.npz"),
        spec_capture_arrays(""),
    );
    let parsed = NpzFile::read(captures.0.join("decode_000003.npz")).unwrap();
    let error = super::capture::read_requests(&parsed, "layer01_")
        .err()
        .unwrap();
    assert!(error.to_string().contains("layer01_input_positions"));

    let mut arrays = spec_capture_arrays("");
    arrays.extend(spec_capture_arrays("layer01_"));
    arrays.extend(spec_capture_arrays("layer02_"));
    arrays.extend([
        (
            "layer01_ple_input_ids".to_owned(),
            values_i64(&[2], &[0, 0]),
        ),
        (
            "layer01_ple_ngram_context".to_owned(),
            values_i64(&[1, 2], &[0, 0]),
        ),
        (
            "layer01_ple_ngram_ids".to_owned(),
            values_i64(&[2, 16], &[0; 32]),
        ),
        (
            "layer01_ple_embeddings".to_owned(),
            zeros_f32(&[2, PLE_EMBED]),
        ),
        (
            "layer01_ple_spec_conv_before".to_owned(),
            zeros_f32(&[1, HC_WIDTH, PLE_STATE_LEN]),
        ),
        (
            "layer01_ple_spec_conv_after".to_owned(),
            zeros_f32(&[1, HC_WIDTH, PLE_STATE_LEN]),
        ),
    ]);
    write_npz(&captures.0.join("decode_000004.npz"), arrays);
    let parsed = NpzFile::read(captures.0.join("decode_000004.npz")).unwrap();
    let requests = super::capture::read_requests(&parsed, "layer02_").unwrap();
    let error = super::capture::read_ple(&parsed, "layer01_", &requests)
        .err()
        .unwrap();
    assert!(error.to_string().contains("out of range"));
}

/// CPU check of the host PLE lookup against a real Unit R capture:
/// SM80_RANGE_PACKAGE=.local/packages/layers0-2.qep SM80_PLE_DIR=.local/model-layers0-3
/// SM80_RANGE_CAPTURE=.local/captures/layers0-3-20261101 cargo test --release -- --ignored real_capture
#[test]
#[ignore = "needs a real range package, its PLE table and a layers 0-3 capture"]
fn real_capture_ple_lookup_matches_vllm() {
    let variable = |name| PathBuf::from(std::env::var_os(name).expect(name));
    let bytes = std::fs::read(variable("SM80_RANGE_PACKAGE")).unwrap();
    let options = ExecutorOptions {
        host_dir: Some(variable("SM80_PLE_DIR")),
        ..ExecutorOptions::default()
    };
    let (options, seconds) = open_host_tensors(&bytes, &options).unwrap();
    let package = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let host = PleHost::from_package(&package, options.host_tensors.unwrap(), 1)
        .unwrap()
        .unwrap();
    let mut steps = 0;
    for entry in std::fs::read_dir(variable("SM80_RANGE_CAPTURE")).unwrap() {
        let path = entry.unwrap().path();
        // Native execution covers decode steps (1..=5 tokens per request), not prefill.
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if !(name.starts_with("decode_") && name.ends_with(".npz")) {
            continue;
        }
        let capture = NpzFile::read(&path).unwrap();
        let counts: Vec<_> = ["", "layer01_", "layer02_"]
            .iter()
            .map(|layer| {
                super::capture::read_requests(&capture, layer)
                    .unwrap()
                    .len()
            })
            .collect();
        let requests = super::capture::read_requests(&capture, "layer01_").unwrap();
        let ple = super::capture::read_ple(&capture, "layer01_", &requests).unwrap();
        let (ids, embeddings) = ple.lookup_mismatches(&host).unwrap();
        println!(
            "{} requests_per_layer={counts:?} ngram_id_mismatches={ids} embedding_mismatches={embeddings}",
            path.display()
        );
        assert_eq!((ids, embeddings), (0, 0));
        steps += 1;
    }
    println!("host_table_validation_seconds={seconds:.3} steps={steps}");
    assert!(steps > 0);
}

/// Capture mode end to end on real data through the mock driver: native values are zeros (no
/// kernels run), so only the printed reference-vs-vllm lines are meaningful. Same variables as
/// `real_capture_ple_lookup_matches_vllm`, plus SM80_RANGE_STEP (default decode_000003).
#[test]
#[ignore = "needs a real range package, its PLE table and a layers 0-3 capture"]
fn real_capture_reference_through_the_mock_driver() {
    let variable = |name| PathBuf::from(std::env::var_os(name).expect(name));
    let step = std::env::var("SM80_RANGE_STEP").unwrap_or_else(|_| "decode_000003".to_owned());
    let ctx = context();
    let (kernels, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        host_dir: Some(variable("SM80_PLE_DIR")),
        qsa_kernels: Some(qsa.0.clone()),
        ..ExecutorOptions::default()
    };
    let report = super::capture::run_capture_comparison_with_bench(
        &ctx,
        variable("SM80_RANGE_PACKAGE"),
        &kernels.0,
        variable("SM80_RANGE_CAPTURE"),
        &step,
        0,
        &options,
    )
    .unwrap();
    assert!(!report.passed, "mock native outputs are zeros");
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
    let directory = Directory::new();
    let mut text = QSA_MANIFEST.to_owned();
    for spec in KernelManifest::parse_any(QSA_MANIFEST).unwrap().kernels {
        for build in std::iter::once(&spec).chain(&spec.variants) {
            let image = format!("mock qsa cubin for {}", build.cubin);
            text = text.replacen(
                &digest_hex(&build.sha256),
                &digest_hex(sha256(image.as_bytes()).as_bytes()),
                1,
            );
            std::fs::write(directory.0.join(&build.cubin), image).unwrap();
        }
    }
    std::fs::write(directory.0.join("manifest.json"), text).unwrap();
    directory
}

fn hybrid_options(package: &[u8], table: &Directory, qsa: &Directory) -> ExecutorOptions {
    ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        ..ple_options(package, table)
    }
}

/// Layer 3's launches: layer 0's list with the GDN mixer replaced by the QSA attention section.
fn qsa_golden(m: u32, batch: u32, attention: &[(&str, [u32; 3])]) -> Vec<(String, [u32; 3])> {
    let tiles = m.div_ceil(16);
    let mut launches = golden(m, batch);
    let mut section = vec![
        ("bf16_gemm_kernel".to_owned(), [tiles, 436, 1]),
        ("qsa_qk_norm_rope_cache_kernel".to_owned(), [m, 28, 1]),
        ("qsa_index_prep_kernel".to_owned(), [m, 5, 1]),
        ("qsa_select_kernel".to_owned(), [m, 1, 1]),
    ];
    section.extend(
        attention
            .iter()
            .map(|(name, grid)| ((*name).to_owned(), *grid)),
    );
    section.push(("bf16_gemm_kernel".to_owned(), [tiles, 80, 1]));
    launches.splice(6..14, section);
    launches
}

#[test]
fn hybrid_step_runs_layers_0_to_3_with_the_qsa_attention_section() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.layers(), [0, 1, 2, 3]);
    assert_eq!(
        executor.layer_kinds().collect::<Vec<_>>(),
        [false, false, false, true]
    );
    let requests: Vec<_> = (0..2).map(|_| executor.acquire().unwrap()).collect();
    for &request in &requests {
        executor.initialize(request, &fresh_state()).unwrap();
    }
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 3)).collect();
    mock::clear_launches();
    let output = executor.step(&decodes).unwrap();
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    let mut expected = range_golden(6, 2);
    // Positions 0..=2: one attention tile, so default_splits picks the split-free kernel.
    expected.extend(qsa_golden(6, 2, &[("qsa_attention_kernel", [6, 2, 1])]));
    assert_eq!(actual, expected);
    let qsa = executor.qsa.as_ref().unwrap();
    assert_eq!(
        &qsa.staged_positions.as_slice().unwrap()[..6],
        [0, 1, 2, 0, 1, 2]
    );
    assert_eq!(&qsa.staged_request_slot.as_slice().unwrap()[..2], [0, 1]);
    let pages = DEFAULT_MAX_CONTEXT / qsa::PAGE;
    let table = qsa.staged_page_table.as_slice().unwrap();
    assert_eq!(table[pages - 1], pages as i32 - 1);
    assert_eq!(table[pages], pages as i32);
    let layer3 = &output.layers[3];
    assert_eq!(layer3.layer, 3);
    for snapshot in &layer3.requests[1].snapshots {
        assert!(snapshot.conv_history_bf16.is_empty() && snapshot.recurrent_f32.is_empty());
        assert_eq!(snapshot.qsa_gated_bf16.len(), qsa::ATTENTION_WIDTH);
        assert_eq!(snapshot.qsa_selection.len(), SELECTION_STRIDE);
        assert_eq!(snapshot.qsa_key_bf16.len(), QSA_ROW);
    }
    assert_eq!(layer3.requests[0].snapshots[2].position, 2);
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
fn every_qsa_operand_resolves_to_a_buffer_of_its_kernel_argument_type() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let executor = load_range(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .unwrap();
    let step = |tokens, requests, max_position, splits| QsaStep {
        tokens,
        requests,
        max_position,
        max_context: DEFAULT_MAX_CONTEXT as u32,
        splits,
        prefill: false,
        cuda_graph: false,
    };
    for case in [step(5, 1, 46, 2), step(80, 16, 3000, 1)] {
        for op in qsa::attention_ops(&case).unwrap() {
            let qsa::Op::Launch { kernel, args, .. } = op else {
                panic!("the attention section has no copies");
            };
            let expected = expected_arguments(kernel)
                .or_else(|| qsa_expected_arguments(kernel))
                .unwrap();
            assert_eq!(args.len(), expected.len(), "{kernel}");
            for (operand, (name, kind)) in args.iter().zip(expected) {
                let ok = match operand {
                    qsa::Operand::Buffer(buffer) => {
                        executor.qsa_operand(3, *buffer).unwrap().kind() == *kind
                    }
                    qsa::Operand::Weight(_) => kind.starts_with('*'),
                    qsa::Operand::I32(_) => *kind == "i32",
                    qsa::Operand::F32(_) => *kind == "fp32",
                };
                assert!(ok, "{kernel}.{name}: {operand:?} for {kind}");
            }
        }
    }
}

#[test]
fn hybrid_load_requires_verified_qsa_kernels() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let error = load_range(&ctx, &package, &directory, &ple_options(&package, &table))
        .err()
        .unwrap();
    assert!(matches!(error, ExecutorError::Manifest(_)), "{error}");
    std::fs::write(qsa.0.join("qsa_select.cubin"), "tampered").unwrap();
    let error = load_range(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .err()
    .unwrap();
    assert!(matches!(error, ExecutorError::KernelHashMismatch(name) if name == "qsa_select"));
    // GDN-only ranges of the same package need no QSA kernels.
    let options = ExecutorOptions {
        layers: Some((0, 2)),
        ..ple_options(&package, &table)
    };
    assert!(
        load_range(&ctx, &package, &directory, &options)
            .unwrap()
            .qsa
            .is_none()
    );
}

#[test]
fn qsa_select_launches_get_the_one_scratch_the_executor_allocated_at_load() {
    let ctx = context();
    let package = hybrid_package_through(7, false);
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let kinds: Vec<_> = executor.layer_kinds().collect();
    let request = executor.acquire().unwrap();
    executor
        .initialize(request, &fresh_state_for(&kinds))
        .unwrap();
    let scratch = match executor.qsa_operand(3, qsa::Buffer::SelectScratch).unwrap() {
        QsaOperand::F32(buffer) => buffer.address(),
        _ => unreachable!(),
    };
    let stride = qsa::select_scratch_stride(DEFAULT_MAX_CONTEXT);
    assert_eq!(
        stride,
        qsa::SELECT_CANDIDATES + DEFAULT_MAX_CONTEXT / 4 / qsa::SELECT_GROUP
    );
    // One f32 per entry, a row per flattened token.
    assert!(mock::allocations().contains(&(scratch, MAX_FLAT_ROWS * stride * 4)));
    let allocated = mock::allocated_bytes();
    for _ in 0..2 {
        mock::clear_launches();
        executor.step(&[decode(request, 2)]).unwrap();
        executor.commit(request, 1).unwrap();
        let selects: Vec<_> = mock::launches()
            .into_iter()
            .filter(|launch| launch.name == "qsa_select_kernel")
            .collect();
        // Layers 3 and 7 share it: each select finishes before the next starts.
        assert_eq!(selects.len(), 2);
        for select in selects {
            assert_eq!(select.arguments[4..6], [scratch, stride as u64]);
        }
    }
    assert_eq!(mock::allocated_bytes(), allocated);
}

#[test]
fn a_qsa_kernel_set_from_before_the_select_scratch_is_refused() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table) = (kernels(), ple_directory());
    let load = |edit: &dyn Fn(&mut serde_json::Value)| {
        let qsa = qsa_kernels();
        let path = qsa.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let select = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|kernel| kernel["name"] == "qsa_select")
            .unwrap();
        edit(select);
        std::fs::write(&path, manifest.to_string()).unwrap();
        load_range(
            &ctx,
            &package,
            &directory,
            &hybrid_options(&package, &table, &qsa),
        )
        .err()
        .unwrap()
    };
    // The build before Unit QQQQ: no scratch pointer and stride.
    let error = load(&|select| select["arguments"].as_array_mut().unwrap().truncate(4));
    assert!(
        matches!(&error, ExecutorError::KernelArgumentMismatch(name) if name == "qsa_select"),
        "{error}"
    );
    assert!(error.to_string().contains("rebuild it"), "{error}");
    // A build whose groups would not fit the scratch the executor sizes.
    let error = load(&|select| select["constexprs"]["SELECT_GROUP"] = 4.into());
    assert!(
        matches!(&error, ExecutorError::Manifest(message) if message.contains("SELECT_GROUP=4")),
        "{error}"
    );
    assert!(mock::allocations().is_empty());
    assert!(!mock::calls().contains(&Operation::StreamCreate));
}

#[test]
fn qsa_caches_follow_the_accepted_count_without_restore_copies() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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

/// One single-request capture step's layer-3 QSA arrays: tokens at `positions`, every slot
/// written, row values encode the position so the rebuilt history can be checked.
fn qsa_step_arrays(positions: &[i64]) -> Vec<(String, TestNpy)> {
    let tokens = positions.len();
    let rows = |width: usize, scale: f32| {
        let values: Vec<u8> = positions
            .iter()
            .flat_map(|&position| vec![(position as f32 + scale).to_le_bytes(); width])
            .flatten()
            .collect();
        values
    };
    let closing: Vec<i64> = positions
        .iter()
        .map(|&position| if position % 4 == 3 { position } else { -1 })
        .collect();
    let compressed: Vec<i64> = positions
        .iter()
        .filter(|&&position| position % 4 == 3)
        .copied()
        .collect();
    let compressed_rows: Vec<u8> = compressed
        .iter()
        .flat_map(|&position| vec![(position as f32 + 0.5).to_le_bytes(); INDEX_DIM])
        .flatten()
        .collect();
    let mut position_rows = positions.to_vec();
    position_rows.extend(positions);
    position_rows.extend(positions);
    vec![
        (
            "layer03_input_positions".to_owned(),
            values_i64(&[3, tokens], &position_rows),
        ),
        (
            "layer03_qsa_main_query_start_loc".to_owned(),
            values_i32(&[2], &[0, tokens as i32]),
        ),
        (
            "layer03_qsa_main_slot_mapping".to_owned(),
            values_i64(&[tokens], positions),
        ),
        (
            "layer03_qsa_kv_written_key".to_owned(),
            test_npy("<f4", &[tokens, 2, 256], rows(QSA_ROW, 0.0)),
        ),
        (
            "layer03_qsa_kv_written_value".to_owned(),
            test_npy("<f4", &[tokens, 2, 256], rows(QSA_ROW, 0.25)),
        ),
        (
            "layer03_qsa_raw_slot_mapping".to_owned(),
            values_i64(&[tokens], positions),
        ),
        (
            "layer03_qsa_raw_key_written".to_owned(),
            test_npy("<f4", &[tokens, 1, 128], rows(INDEX_DIM, 0.75)),
        ),
        (
            "layer03_qsa_compressed_slot_mapping".to_owned(),
            values_i64(&[tokens], &closing),
        ),
        (
            "layer03_qsa_compressed_key_written".to_owned(),
            test_npy("<f4", &[compressed.len(), 1, 128], compressed_rows),
        ),
    ]
}

#[test]
fn qsa_capture_history_is_rebuilt_from_earlier_steps_written_rows() {
    let directory = Directory::new();
    write_npz(
        &directory.0.join("prefill_000000.npz"),
        qsa_step_arrays(&[0, 1, 2, 3, 4, 5]),
    );
    write_npz(
        &directory.0.join("decode_000000.npz"),
        qsa_step_arrays(&[6, 7, 8]),
    );
    // The current and later steps never feed the history.
    write_npz(
        &directory.0.join("decode_000001.npz"),
        qsa_step_arrays(&[9, 10]),
    );
    let history = capture::read_qsa_history(&directory.0, "decode_000001", "layer03_", 8).unwrap();
    let bf16 = |value: f32| e1::f32_to_bf16(value);
    assert_eq!(history.key_bf16.len(), 9 * QSA_ROW);
    for position in 0..9 {
        assert_eq!(history.key_bf16[position * QSA_ROW], bf16(position as f32));
        assert_eq!(
            history.value_bf16[position * QSA_ROW + 7],
            bf16(position as f32 + 0.25)
        );
    }
    // Blocks 0 and 1 closed at positions 3 and 7; position 8 opens group 2 in ring row 0.
    assert_eq!(history.compressed_bf16.len(), 2 * INDEX_DIM);
    assert_eq!(history.compressed_bf16[INDEX_DIM], bf16(7.5));
    assert_eq!(history.ring_bf16[0], bf16(8.75));
    assert_eq!(history.ring_bf16[7 * INDEX_DIM], bf16(7.75));
    // Without decode_000000 the history before position 9 is incomplete.
    std::fs::remove_file(directory.0.join("decode_000000.npz")).unwrap();
    assert!(matches!(
        capture::read_qsa_history(&directory.0, "decode_000001", "layer03_", 8),
        Err(ExecutorError::Npz(_))
    ));
}

#[test]
fn qsa_capture_history_consumes_every_prefill_chunk_in_order() {
    let directory = Directory::new();
    // Two chunked-prefill passes partition positions 0..7; one decode follows.
    write_npz(
        &directory.0.join("prefill_000000.npz"),
        qsa_step_arrays(&[0, 1, 2, 3]),
    );
    write_npz(
        &directory.0.join("prefill_000001.npz"),
        qsa_step_arrays(&[4, 5, 6]),
    );
    write_npz(
        &directory.0.join("decode_000000.npz"),
        qsa_step_arrays(&[7, 8]),
    );
    write_npz(
        &directory.0.join("decode_000001.npz"),
        qsa_step_arrays(&[9]),
    );
    let history = capture::read_qsa_history(&directory.0, "decode_000001", "layer03_", 8).unwrap();
    assert_eq!(history.key_bf16.len(), 9 * QSA_ROW);
    for position in 0..9 {
        assert_eq!(
            history.key_bf16[position * QSA_ROW],
            e1::f32_to_bf16(position as f32),
            "position {position}"
        );
    }
    // Dropping the second chunk is a named, specific error (not a bare coverage failure).
    std::fs::remove_file(directory.0.join("prefill_000001.npz")).unwrap();
    let Err(error) = capture::read_qsa_history(&directory.0, "decode_000001", "layer03_", 8) else {
        panic!("missing prefill chunk must fail");
    };
    assert!(
        error.to_string().contains("prefill_000001"),
        "error should name the missing chunk: {error}"
    );
    // A chunk whose positions do not continue the previous chunk also fails clearly.
    write_npz(
        &directory.0.join("prefill_000001.npz"),
        qsa_step_arrays(&[5, 6, 7]),
    );
    let Err(error) = capture::read_qsa_history(&directory.0, "decode_000001", "layer03_", 8) else {
        panic!("non-contiguous prefill chunk must fail");
    };
    assert!(
        error.to_string().contains("not contiguous"),
        "error should say positions are not contiguous: {error}"
    );
}

#[test]
#[ignore = "set SM80_CAPTURE_DIR to a layers 0-3 capture"]
fn real_capture_qsa_history_is_complete_for_every_decode_step() {
    let directory = PathBuf::from(std::env::var_os("SM80_CAPTURE_DIR").unwrap());
    for step in 0..8 {
        let name = format!("decode_{step:06}");
        let capture = NpzFile::read(directory.join(format!("{name}.npz"))).unwrap();
        let first = capture
            .get("layer03_input_positions")
            .unwrap()
            .i64()
            .unwrap()[0];
        let history = capture::read_qsa_history(&directory, &name, "layer03_", first - 1).unwrap();
        assert_eq!(history.key_bf16.len(), first as usize * QSA_ROW, "{name}");
        println!("{name}: {first} positions of history");
    }
}

#[test]
#[ignore = "set SM80_CAPTURE_DIR to a layers 0-3 capture"]
fn real_capture_parses_through_the_mock_hybrid_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_CAPTURE_DIR").unwrap());
    let ctx = context();
    let package = hybrid_package();
    let (kernels, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    for step in ["decode_000000", "decode_000007"] {
        // Mock device memory reads back zeros, so only parsing and plumbing are checked.
        let report = capture::run_capture_without_reference(
            &ctx,
            ExecutionPackage::parse(&package).unwrap(),
            &kernels.0,
            &directory,
            step,
            0,
            &options,
        )
        .unwrap();
        assert!(!report.passed);
    }
}

#[test]
#[ignore = "set SM80_E1_DIR to the directory holding e1-range0-3-* (or SM80_E1_LAST=23: e1-range0-23-*) references"]
fn real_e1_range_references_parse_through_the_mock_hybrid_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_E1_DIR").unwrap());
    let last: u32 = std::env::var("SM80_E1_LAST").map_or(3, |value| value.parse().unwrap());
    let ctx = context();
    let package = hybrid_package_through(last, false);
    let (kernels, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    for shape in ["s0-b1-s0", "s1-b4-s4", "s2-b16-s2"] {
        let executor = load_range(
            &ctx,
            &package,
            &kernels,
            &hybrid_options(&package, &table, &qsa),
        )
        .unwrap();
        // Mock device memory reads back zeros: only names, shapes and plumbing are checked.
        let report = e1::run_e1_with_executor(
            executor,
            directory.join(format!("e1-range0-{last}-{shape}.inputs.npz")),
            directory.join(format!("e1-range0-{last}-{shape}.npz")),
        )
        .unwrap();
        assert!(!report.vllm_envelope_passed);
        assert!(
            !report
                .failures
                .iter()
                .any(|failure| failure.contains("missing")),
            "{:?}",
            report.failures
        );
    }
}

fn embedding_directory() -> Directory {
    let directory = ple_directory();
    std::fs::write(directory.0.join(EMBEDDING_FILE), embedding_table()).unwrap();
    directory
}

#[test]
fn ranges_hold_several_qsa_layers_each_with_its_own_caches_and_outputs() {
    let ctx = context();
    let package = hybrid_package_through(7, false);
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let mut executor = load_range(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .unwrap();
    let kinds: Vec<_> = executor.layer_kinds().collect();
    assert_eq!(
        kinds,
        [false, false, false, true, false, false, false, true]
    );
    let request = executor.acquire().unwrap();
    executor
        .initialize(request, &fresh_state_for(&kinds))
        .unwrap();
    mock::clear_launches();
    let output = executor.step(&[decode(request, 2)]).unwrap();
    let selects = mock::launches()
        .iter()
        .filter(|launch| launch.name == "qsa_select_kernel")
        .count();
    assert_eq!(selects, 2);
    for layer in [3, 7] {
        let snapshots = &output.layers[layer].requests[0].snapshots;
        assert_eq!(snapshots[1].qsa_selection.len(), SELECTION_STRIDE);
        assert_eq!(snapshots[1].qsa_gated_bf16.len(), qsa::ATTENTION_WIDTH);
    }
    let address = |position, buffer| match executor.qsa_operand(position, buffer).unwrap() {
        QsaOperand::Bf16(buffer) => buffer.address(),
        QsaOperand::I32(buffer) => buffer.address(),
        QsaOperand::F32(buffer) => buffer.address(),
    };
    for buffer in [
        qsa::Buffer::Gated,
        qsa::Buffer::Selection,
        qsa::Buffer::KeyCache,
        qsa::Buffer::Ring,
    ] {
        assert_ne!(address(3, buffer), address(7, buffer), "{buffer:?}");
    }
    // Scores are per layer too and remain addressable after the whole range ran.
    assert_ne!(
        address(3, qsa::Buffer::Scores),
        address(7, qsa::Buffer::Scores)
    );
    assert_eq!(
        address(3, qsa::Buffer::QueryStart),
        address(7, qsa::Buffer::QueryStart)
    );
    executor.commit(request, 1).unwrap();
}

#[test]
fn cuda_graph_covers_six_qsa_layers_with_fixed_per_layer_caches() {
    let ctx = context();
    let package = hybrid_package_through(23, false);
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        cuda_graph: true,
        moe_tuning: write_moe_tuning(
            &directory,
            &[
                ("nvfp4_gate_up", 80, "grouped_m16_n32_k128_w4"),
                ("nvfp4_down", 80, "grouped_m16_n32_k128_w4"),
            ],
        )
        .moe_tuning,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let kinds: Vec<_> = executor.layer_kinds().collect();
    assert_eq!(kinds.iter().filter(|&&qsa| qsa).count(), 6);
    let cache_addresses: Vec<_> = [3, 7, 11, 15, 19, 23]
        .into_iter()
        .map(|position| {
            match executor
                .qsa_operand(position, qsa::Buffer::KeyCache)
                .unwrap()
            {
                QsaOperand::Bf16(buffer) => buffer.address(),
                _ => unreachable!(),
            }
        })
        .collect();
    let request = executor.acquire().unwrap();
    executor
        .initialize(request, &fresh_state_for(&kinds))
        .unwrap();
    executor.step(&[decode(request, 2)]).unwrap();
    assert_eq!(
        mock::captured_launches()
            .iter()
            .filter(|launch| launch.name == "qsa_select_kernel")
            .count(),
        6
    );
    assert_eq!(
        mock::captured_launches()
            .iter()
            .filter(|launch| launch.name == "moe_align_block_size_kernel")
            .count(),
        24
    );
    assert_eq!(executor.graph_bucket_count(), 1);
    executor.commit(request, 1).unwrap();
    mock::clear_graph_launches();
    executor.step(&[decode(request, 2)]).unwrap();
    assert_eq!(mock::graph_launch_count(), 1);
    for (position, &address) in [3, 7, 11, 15, 19, 23].into_iter().zip(&cache_addresses) {
        match executor
            .qsa_operand(position, qsa::Buffer::KeyCache)
            .unwrap()
        {
            QsaOperand::Bf16(buffer) => assert_eq!(buffer.address(), address),
            _ => unreachable!(),
        }
    }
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
        let executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
    let needed = load_range(&ctx, &package, &directory, &options)
        .unwrap()
        .footprint()
        .total();
    mock::set_memory_info(needed - 1, 64 << 30);
    let allocated = mock::allocated_bytes();
    let Err(error) = load_range(&ctx, &package, &directory, &options) else {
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
    load_range(&ctx, &package, &directory, &options).unwrap();
}

#[test]
fn memory_guard_reports_the_footprint_without_qsa_kernel_files() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, empty) = (kernels(), ple_directory(), Directory::new());
    for qsa_kernels in [None, Some(empty.0.clone())] {
        let options = ExecutorOptions {
            qsa_kernels,
            ..ple_options(&package, &table)
        };
        mock::set_memory_info(0, 64 << 30);
        let error = load_range(&ctx, &package, &directory, &options)
            .err()
            .expect("zero free bytes must return the device footprint");
        let ExecutorError::DeviceMemory {
            footprint, free, ..
        } = error
        else {
            panic!("{error}");
        };
        assert_eq!(free, 0);
        assert!(footprint.qsa_cache > 0 && footprint.weights > 0);
        assert_eq!(mock::allocated_bytes(), 0);

        mock::set_memory_info(64 << 30, 64 << 30);
        let error = load_range(&ctx, &package, &directory, &options)
            .err()
            .expect("loading a QSA range requires its manifest");
        match options.qsa_kernels {
            Some(path) => assert!(
                matches!(error, ExecutorError::Io { path: p, .. } if p == path.join("manifest.json"))
            ),
            None => assert!(matches!(error, ExecutorError::Manifest(_))),
        }
        assert_eq!(mock::allocated_bytes(), 0);
    }
}

#[test]
fn token_ids_are_embedded_once_per_hc_stream_when_streams_are_omitted() {
    let ctx = context();
    let package = hybrid_package_through(3, true);
    let (directory, table, qsa) = (kernels(), embedding_directory(), qsa_kernels());
    let mut executor = load_range(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .unwrap();
    assert!(executor.has_embedding());
    let request = executor.acquire().unwrap();
    executor.initialize(request, &fresh_state()).unwrap();
    let embedded = |ids: Vec<i64>| DecodeRequest {
        tokens_bf16: Vec::new(),
        token_ids: ids,
        ..decode(request, 0)
    };
    assert!(matches!(
        executor.step(&[embedded(vec![2, TEST_VOCAB as i64])]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    executor.step(&[embedded(vec![2, 5])]).unwrap();
    let staged = executor.staging.inputs.as_slice().unwrap();
    let rows = embedding_table();
    for (token, id) in [2_usize, 5].into_iter().enumerate() {
        let row: Vec<u16> = rows[id * HIDDEN_SIZE * 2..(id + 1) * HIDDEN_SIZE * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| u16::from_le_bytes(*bytes))
            .collect();
        for stream in 0..HC_STREAMS {
            let start = token * HC_WIDTH + stream * HIDDEN_SIZE;
            assert_eq!(staged[start..start + HIDDEN_SIZE], row[..]);
        }
    }
    executor.commit(request, 1).unwrap();

    // A range that does not start at layer 0 has no embedding to run.
    let options = ExecutorOptions {
        layers: Some((1, 3)),
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert!(!executor.has_embedding());
    let request = executor.acquire().unwrap();
    let state = InitialState {
        layers: fresh_state().layers[1..].to_vec(),
        ..fresh_state()
    };
    executor.initialize(request, &state).unwrap();
    assert!(matches!(
        executor.step(&[DecodeRequest {
            tokens_bf16: Vec::new(),
            ..decode(request, 2)
        }]),
        Err(ExecutorError::InvalidBatch(_))
    ));
}

#[test]
fn isolated_requests_take_their_own_inputs_at_every_later_layer() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let chained = executor.acquire().unwrap();
    let isolated = executor.acquire().unwrap();
    for request in [chained, isolated] {
        executor.initialize(request, &fresh_state()).unwrap();
    }
    let tokens = 3;
    let input = |layer: u16| LayerInput {
        streams_bf16: vec![layer; tokens * HC_WIDTH],
        block_bf16: vec![layer + 10; tokens * HIDDEN_SIZE],
        injection_bf16: vec![layer + 20; tokens * HC_STREAMS],
    };
    let mut wrong = decode(isolated, tokens);
    wrong.layer_inputs = vec![input(1)];
    assert!(matches!(
        executor.step(&[wrong]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let mut request = decode(isolated, tokens);
    request.layer_inputs = (1..4).map(input).collect();
    let before = mock::device_copies().len();
    executor.step(&[decode(chained, 2), request]).unwrap();
    let inputs = executor.layer_inputs.as_ref().unwrap();
    let flat = MAX_TOKENS * MAX_REQUESTS;
    // The isolated request's tokens follow the chained request's two (compact rows 2..5).
    let staged = inputs.staged_streams.as_slice().unwrap();
    for layer in 0..3 {
        let row = layer * flat + 2;
        assert_eq!(staged[row * HC_WIDTH], layer as u16 + 1);
    }
    let copies = &mock::device_copies()[before..];
    for layer in 0..3 {
        let row = layer * flat + 2;
        for (source, target, width) in [
            (&inputs.streams, &executor.scratch.streams_b, HC_WIDTH),
            (&inputs.block, &executor.scratch.pending_block, HIDDEN_SIZE),
            (
                &inputs.injection,
                &executor.scratch.pending_injection,
                HC_STREAMS,
            ),
        ] {
            let expected = mock::DeviceCopy {
                source: source.address() + (row * width * 2) as u64,
                destination: target.address() + (2 * width * 2) as u64,
                bytes: tokens * width * 2,
                source_pitch: tokens * width * 2,
                destination_pitch: tokens * width * 2,
                row_bytes: tokens * width * 2,
                rows: 1,
            };
            assert_eq!(
                copies.iter().filter(|copy| **copy == expected).count(),
                1,
                "layer {} entry copy of width {width}",
                layer + 1
            );
        }
    }
}

#[test]
fn isolated_step_supports_six_qsa_layers_and_id_only_requests() {
    let ctx = context();
    let package = hybrid_package_through(23, true);
    let (directory, table, qsa) = (kernels(), embedding_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let kinds: Vec<_> = executor.layer_kinds().collect();
    assert_eq!(kinds.iter().filter(|&&qsa| qsa).count(), 6);
    let request = executor.acquire().unwrap();
    executor
        .initialize(request, &fresh_state_for(&kinds))
        .unwrap();
    let decodes = [DecodeRequest {
        tokens_bf16: Vec::new(),
        token_ids: vec![2, 5],
        ..decode(request, 0)
    }];
    let injections: Vec<_> = (1..=23_u16)
        .map(|layer| LayerInjection {
            streams_bf16: vec![vec![layer; 2 * HC_WIDTH]],
            pending_block_bf16: Some(vec![vec![layer; 2 * HIDDEN_SIZE]]),
            pending_injection_bf16: Some(vec![vec![layer; 2 * HC_STREAMS]]),
        })
        .collect();
    let (output, timing) = executor.step_isolated_timed(&decodes, &injections).unwrap();
    assert!(!timing.graph.replay);
    assert_eq!(output.layers.len(), 24);
    assert_eq!(
        mock::launches()
            .iter()
            .filter(|launch| launch.name == "qsa_select_kernel")
            .count(),
        6
    );
    assert_eq!(mock::graph_launch_count(), 0);
    for layer in [3, 7, 11, 15, 19, 23] {
        assert_eq!(output.layers[layer].requests[0].snapshots.len(), 2);
    }
}

#[test]
#[ignore = "set SM80_RANGE_PACKAGE to a real package (e.g. layers0-23.qep); validates it on CPU"]
fn real_package_validates_and_reports_its_device_footprint() {
    let path = PathBuf::from(std::env::var_os("SM80_RANGE_PACKAGE").unwrap());
    let mapped = crate::host_tensors::MappedFile::open(&path).unwrap();
    let ctx = context();
    // No free memory: load validates the package, computes the footprint and stops there.
    mock::set_memory_info(0, 64 << 30);
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        host_dir: std::env::var_os("SM80_PLE_DIR").map(PathBuf::from),
        ..ExecutorOptions::default()
    };
    let (options, _) = if options.host_dir.is_some() {
        open_host_tensors(mapped.bytes(), &options).unwrap()
    } else {
        (options, 0.0)
    };
    for max_context in [4096, 32768] {
        let options = ExecutorOptions {
            max_context: Some(max_context),
            ..options.clone()
        };
        let error = Layer0Executor::load_with_options(
            &ctx,
            ExecutionPackage::parse(mapped.bytes()).unwrap(),
            "/nonexistent",
            &options,
        )
        .err()
        .unwrap();
        let ExecutorError::DeviceMemory { footprint, .. } = error else {
            panic!("{error}");
        };
        println!("max_context={max_context} {footprint}");
    }
}

#[test]
#[ignore = "set SM80_RANGE_PACKAGE and SM80_PLE_DIR for a full CPU-side upload timing run"]
fn real_package_loads_and_times_multi_range_upload() {
    let path = PathBuf::from(std::env::var_os("SM80_RANGE_PACKAGE").unwrap());
    let mapped = crate::host_tensors::MappedFile::open(&path).unwrap();
    let ctx = context();
    let options = ExecutorOptions {
        host_dir: Some(PathBuf::from(std::env::var_os("SM80_PLE_DIR").unwrap())),
        ..ExecutorOptions::default()
    };
    let (options, host_seconds) = open_host_tensors(mapped.bytes(), &options).unwrap();
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        ..options
    };
    let started = std::time::Instant::now();
    let (_executor, timing) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(mapped.bytes()).unwrap(),
        &directory.0,
        true,
        &options,
    )
    .unwrap();
    println!(
        "real_load total_ms={:.3} host_table_ms={:.3} package_validation_ms={:.3} weight_upload_ms={:.3} pinned_staging_fill_ms={:.3} device_range_hash_ms={:.3} h2d_upload_fence_ms={:.3} kernel_load_ms={:.3} uploads={}",
        started.elapsed().as_secs_f64() * 1000.0,
        host_seconds * 1000.0,
        timing.package_validation_seconds * 1000.0,
        timing.weight_upload_seconds * 1000.0,
        timing.pinned_staging_seconds * 1000.0,
        timing.device_range_hash_seconds * 1000.0,
        timing.h2d_upload_seconds * 1000.0,
        timing.kernel_load_seconds * 1000.0,
        mock::uploads().len(),
    );
    assert!(timing.device_range_hash_seconds > 0.0);
    assert!(mock::uploads().len() < 1000);
}

/// One light-capture step of layers 0-3 at `positions`: boundary arrays only, all zero.
fn light_step_arrays(positions: &[i64]) -> Vec<(String, TestNpy)> {
    let tokens = positions.len();
    let mut arrays = vec![
        (
            "query_start_loc".to_owned(),
            values_i32(&[3], &[0, tokens as i32, tokens as i32]),
        ),
        (
            "input_ids".to_owned(),
            values_i64(&[tokens], &vec![3; tokens]),
        ),
        (
            "rank_output".to_owned(),
            zeros_f32(&[tokens, HC_STREAMS, HIDDEN_SIZE]),
        ),
        (
            "layer01_ple_input_streams".to_owned(),
            zeros_f32(&[tokens, HC_STREAMS, HIDDEN_SIZE]),
        ),
    ];
    for layer in 0..4_u32 {
        let prefix = capture::layer_prefix(layer);
        let pending = if layer == 0 { 0 } else { tokens };
        for (name, array) in [
            ("input_positions", values_i64(&[tokens], positions)),
            (
                "input_streams",
                zeros_f32(&[tokens, HC_STREAMS, HIDDEN_SIZE]),
            ),
            ("input_pending_block", zeros_f32(&[pending, HIDDEN_SIZE])),
            ("input_pending_injection", zeros_f32(&[pending, HC_STREAMS])),
            (
                "output_streams",
                zeros_f32(&[tokens, HC_STREAMS, HIDDEN_SIZE]),
            ),
            ("output_pending_block", zeros_f32(&[tokens, HIDDEN_SIZE])),
            ("output_pending_injection", zeros_f32(&[tokens, HC_STREAMS])),
            ("router_indices", zeros_i32(&[tokens, 10])),
            ("router_weights", zeros_f32(&[tokens, 10])),
            ("router_logits", zeros_f32(&[tokens, 512])),
        ] {
            arrays.push((format!("{prefix}{name}"), array));
        }
    }
    arrays
}

#[test]
fn replay_runs_a_light_capture_from_position_zero_with_chained_and_isolated_requests() {
    let capture = Directory::new();
    write_npz(
        &capture.0.join("prefill_000000.npz"),
        light_step_arrays(&(0..7).collect::<Vec<_>>()),
    );
    // decode 0 accepts one draft (decode 1 starts at 9); decode 1 is the last step.
    write_npz(
        &capture.0.join("decode_000000.npz"),
        light_step_arrays(&(7..12).collect::<Vec<_>>()),
    );
    write_npz(
        &capture.0.join("decode_000001.npz"),
        light_step_arrays(&(9..14).collect::<Vec<_>>()),
    );
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let zero = compare::Envelope { p99: 0.0, max: 0.0 };
    let mut envelope = replay::ReplayEnvelope {
        rank_output: Some(zero),
        ..replay::ReplayEnvelope::default()
    };
    for layer in 0..4 {
        for mode in [replay::ReplayMode::Chained, replay::ReplayMode::Isolated] {
            let outputs = [
                "streams",
                "pending_block",
                "pending_injection",
                "router_weights",
            ]
            .map(|name| (name.to_owned(), zero));
            envelope
                .layers
                .insert((layer, mode), outputs.into_iter().collect());
        }
    }
    for (envelope, passes) in [(Some(&envelope), true), (None, false)] {
        let executor = load_range(&ctx, &package, &directory, &options).unwrap();
        mock::clear_launches();
        // Mock device memory reads back zeros, matching the all-zero capture.
        let report = replay::replay_with_executor(
            executor,
            &capture.0,
            &replay::ReplayOptions {
                envelope,
                benchmark_steps: 2,
            },
            e1::PhaseTiming::default(),
        )
        .unwrap();
        assert_eq!(report.passed, passes);
        assert_eq!(report.benchmark.unwrap().steps.len(), 2);
        // Prefill 7 = 5 + 2, two decode steps, then two benchmark steps: one router launch
        // per layer per step.
        let routers = mock::launches()
            .iter()
            .filter(|launch| launch.name == "router_top10_kernel")
            .count();
        assert_eq!(routers, (4 + 2) * 4);
    }

    let partial_options = ExecutorOptions {
        layers: Some((0, 2)),
        ..options.clone()
    };
    let mut partial_envelope = envelope.clone();
    partial_envelope.rank_output = Some(compare::Envelope {
        p99: -1.0,
        max: -1.0,
    });
    let executor = load_range(&ctx, &package, &directory, &partial_options).unwrap();
    let report = replay::replay_with_executor(
        executor,
        &capture.0,
        &replay::ReplayOptions {
            envelope: Some(&partial_envelope),
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .unwrap();
    assert!(report.passed, "partial ranges must skip rank_output");

    // A capture whose next step does not continue the committed positions is rejected.
    write_npz(
        &capture.0.join("decode_000001.npz"),
        light_step_arrays(&(13..18).collect::<Vec<_>>()),
    );
    let executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let error = replay::replay_with_executor(
        executor,
        &capture.0,
        &replay::ReplayOptions {
            envelope: None,
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("outside this step"), "{error}");
}

#[test]
fn replay_with_dump_worst_writes_the_dump_and_downloads_diagnostics() {
    // Layer 0's captured router picks experts 1..=10 with a cutoff gap far
    // beyond one BF16 step; the mock's native ids read back all-zero, so every
    // layer-0 token is a real router mismatch with downloaded diagnostics.
    let step_arrays = |positions: &[i64]| {
        let tokens = positions.len();
        let mut arrays = light_step_arrays(positions);
        for (name, array) in &mut arrays {
            if name == "router_indices" {
                *array = values_i32(
                    &[tokens, 10],
                    &(0..tokens).flat_map(|_| 1..=10).collect::<Vec<_>>(),
                );
            }
            if name == "router_logits" {
                let mut row = vec![0_f32; 512];
                row[1..=10].fill(4.0);
                *array = test_npy(
                    "<f4",
                    &[tokens, 512],
                    (0..tokens)
                        .flat_map(|_| row.iter().flat_map(|value| value.to_le_bytes()))
                        .collect(),
                );
            }
        }
        arrays
    };
    let capture = Directory::new();
    write_npz(
        &capture.0.join("prefill_000000.npz"),
        step_arrays(&(0..5).collect::<Vec<_>>()),
    );
    write_npz(
        &capture.0.join("decode_000000.npz"),
        step_arrays(&(5..10).collect::<Vec<_>>()),
    );
    let dump_directory = Directory::new();
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        dump_worst: Some(dump_directory.0.clone()),
        dump_worst_top: 4,
        ..hybrid_options(&package, &table, &qsa)
    };
    let executor = load_range(&ctx, &package, &directory, &options).unwrap();
    // The diagnostics histories are real allocations the footprint must cover.
    assert_eq!(executor.footprint().allocated(), mock::allocated_bytes());
    let report = replay::replay_with_executor(
        executor,
        &capture.0,
        &replay::ReplayOptions {
            envelope: None,
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .unwrap();
    assert!(!report.passed, "statistics-only replay fails every gate");
    let document: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dump_directory.0.join("worst.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(document["format"], crate::executor::dump::DUMP_FORMAT);
    assert_eq!(document["top"], 4);
    let entries = document["entries"].as_array().unwrap();
    assert!(!entries.is_empty());
    assert!(entries.iter().all(|entry| entry["chunk"].is_number()));
    assert!(
        entries
            .iter()
            .any(|entry| entry["mode"] == "isolated" && entry["output"] == "pending_block")
    );
    let router = document["router"].as_array().unwrap();
    let mismatch = router
        .iter()
        .find(|record| record["layer"] == 0 && record["kind"] == "mismatch")
        .expect("a layer-0 router mismatch record");
    assert_eq!(
        mismatch["captured_indices"],
        serde_json::json!([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    );
    assert!(
        mismatch["native_indices"]
            .as_array()
            .unwrap()
            .iter()
            .all(|id| id == 0)
    );
    // The diagnostics histories were downloaded: full native rows are present.
    assert_eq!(mismatch["native_logits"].as_array().unwrap().len(), 512);
    assert_eq!(mismatch["captured_logits"].as_array().unwrap().len(), 512);
    assert_eq!(
        mismatch["native_moe_input"].as_array().unwrap().len(),
        HIDDEN_SIZE
    );
    assert_eq!(mismatch["captured_cutoff"]["kth"], 4.0);
    assert!(mismatch["native_cutoff"].is_object());
}

#[test]
fn replay_chained_exceptions_are_sticky_and_rank_output_skips_last_layer_ties() {
    let capture = Directory::new();
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let zero = compare::Envelope { p99: 0.0, max: 0.0 };
    let wide = compare::Envelope { p99: 2.0, max: 2.0 };
    let failing = compare::Envelope {
        p99: -1.0,
        max: -1.0,
    };
    let mut envelope = replay::ReplayEnvelope {
        rank_output: Some(failing),
        ..replay::ReplayEnvelope::default()
    };
    for layer in 0..4 {
        for mode in [replay::ReplayMode::Chained, replay::ReplayMode::Isolated] {
            let outputs = [
                "streams",
                "pending_block",
                "pending_injection",
                "router_weights",
            ]
            .map(|name| (name.to_owned(), zero));
            envelope
                .layers
                .insert((layer, mode), outputs.into_iter().collect());
        }
    }
    for layer in [1, 2] {
        envelope
            .layers
            .get_mut(&(layer, replay::ReplayMode::Isolated))
            .unwrap()
            .insert("streams".to_owned(), wide);
    }

    let inject_router = |arrays: &mut [(String, TestNpy)], layer: u32, allowed_tie: bool| {
        let prefix = capture::layer_prefix(layer);
        for (name, array) in arrays {
            if name == &format!("{prefix}router_indices") {
                let tokens = array.shape[0];
                let mut ids = vec![0; tokens * 10];
                ids[..10].fill(1);
                *array = values_i32(&[tokens, 10], &ids);
            } else if !allowed_tie && name == &format!("{prefix}router_logits") {
                let tokens = array.shape[0];
                let logits: Vec<f32> = (0..tokens * 512)
                    .map(|index| (index % 512) as f32)
                    .collect();
                *array = test_npy(
                    "<f4",
                    &[tokens, 512],
                    logits
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                );
            }
        }
    };
    let inject_drift = |arrays: &mut [(String, TestNpy)], layers: &[u32]| {
        let targets: Vec<String> = layers
            .iter()
            .map(|layer| format!("{}output_streams", capture::layer_prefix(*layer)))
            .collect();
        for (name, array) in arrays {
            if targets.contains(name) {
                let tokens = array.shape[0];
                *array = test_npy(
                    "<f4",
                    &[tokens, HC_STREAMS, HIDDEN_SIZE],
                    std::iter::repeat_n(1.0_f32, tokens * HC_STREAMS * HIDDEN_SIZE)
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                );
            }
        }
    };
    let run = |envelope: &replay::ReplayEnvelope| {
        let executor = load_range(&ctx, &package, &directory, &options).unwrap();
        replay::replay_with_executor(
            executor,
            &capture.0,
            &replay::ReplayOptions {
                envelope: Some(envelope),
                benchmark_steps: 0,
            },
            e1::PhaseTiming::default(),
        )
        .unwrap()
        .passed
    };

    for (step, positions) in [
        ("prefill_000000", 0..7),
        ("decode_000000", 7..12),
        ("decode_000001", 9..14),
    ] {
        let mut arrays = light_step_arrays(&positions.collect::<Vec<_>>());
        inject_drift(&mut arrays, &[1, 2]);
        if step == "prefill_000000" {
            inject_router(&mut arrays, 0, true);
        }
        write_npz(&capture.0.join(format!("{step}.npz")), arrays);
    }
    assert!(
        run(&envelope),
        "a layer-0 tie must skip nonzero chained drift in its own and every later chunk"
    );

    let mut isolated_failure = envelope.clone();
    for layer in [1, 2] {
        isolated_failure
            .layers
            .get_mut(&(layer, replay::ReplayMode::Isolated))
            .unwrap()
            .insert("streams".to_owned(), zero);
    }
    assert!(
        !run(&isolated_failure),
        "isolated outputs must remain gated while chained drift is skipped"
    );

    let mut exception_gated = envelope.clone();
    exception_gated
        .layers
        .get_mut(&(0, replay::ReplayMode::Isolated))
        .unwrap()
        .insert("streams".to_owned(), wide);
    let mut exception_layer = light_step_arrays(&(0..7).collect::<Vec<_>>());
    inject_router(&mut exception_layer, 0, true);
    inject_drift(&mut exception_layer, &[0]);
    write_npz(&capture.0.join("prefill_000000.npz"), exception_layer);
    assert!(
        !run(&exception_gated),
        "the exception layer's own chained outputs must remain gated"
    );

    let mut before_exception = light_step_arrays(&(0..7).collect::<Vec<_>>());
    inject_router(&mut before_exception, 1, true);
    inject_drift(&mut before_exception, &[0]);
    write_npz(&capture.0.join("prefill_000000.npz"), before_exception);
    assert!(
        !run(&exception_gated),
        "chained layers before the exception must remain gated"
    );

    let mut mismatch = light_step_arrays(&(0..7).collect::<Vec<_>>());
    inject_drift(&mut mismatch, &[1, 2]);
    inject_router(&mut mismatch, 0, false);
    write_npz(&capture.0.join("prefill_000000.npz"), mismatch);
    assert!(!run(&envelope), "a non-tie router mismatch must fail");

    let mut last_layer_tie = light_step_arrays(&(0..7).collect::<Vec<_>>());
    inject_router(&mut last_layer_tie, 3, true);
    write_npz(&capture.0.join("prefill_000000.npz"), last_layer_tie);
    for (step, positions) in [("decode_000000", 7..12), ("decode_000001", 9..14)] {
        write_npz(
            &capture.0.join(format!("{step}.npz")),
            light_step_arrays(&positions.collect::<Vec<_>>()),
        );
    }
    assert!(
        run(&envelope),
        "a last-layer tie must skip rank_output as well as later chunks"
    );

    let mut reference_cut = envelope.clone();
    reference_cut.chained_reference_cut = Some((0, 1, 0));
    for (step, positions) in [
        ("prefill_000000", 0..7),
        ("decode_000000", 7..12),
        ("decode_000001", 9..14),
    ] {
        let mut arrays = light_step_arrays(&positions.collect::<Vec<_>>());
        inject_drift(&mut arrays, &[2]);
        write_npz(&capture.0.join(format!("{step}.npz")), arrays);
    }
    assert!(
        run(&reference_cut),
        "the reference cut must skip downstream drift, later chunks and rank_output"
    );
}

#[test]
fn native_exceptions_include_reference_allowed_qsa_selection_ties() {
    let directory = Directory::new();
    let mut expected = vec![-1; qsa::SELECTION_STRIDE];
    expected[0] = 0;
    expected[1] = 4;
    expected[qsa::SELECTION_STRIDE - 1] = 2;
    let mut actual = expected.clone();
    actual[1] = 8;
    write_npz(
        &directory.0.join("step.npz"),
        vec![
            ("router_indices", zeros_i32(&[1, 10])),
            ("router_logits", zeros_f32(&[1, 512])),
            (
                "qsa_selected",
                values_i32(&[1, qsa::SELECTION_STRIDE], &expected),
            ),
        ],
    );
    let capture = NpzFile::read(directory.0.join("step.npz")).unwrap();
    let request = capture::CaptureRequest::boundary(vec![0], -1);
    let native = RequestOutput {
        request: Request {
            slot: 0,
            generation: 0,
        },
        snapshots: vec![StateSnapshot {
            position: 15,
            qsa_selection: actual,
            ..StateSnapshot::default()
        }],
        router_indices: vec![0; 10],
        router_weights: vec![0.0; 10],
        router_logits: Vec::new(),
        moe_input_bf16: Vec::new(),
    };
    let ties = std::collections::BTreeMap::from([(15, std::collections::BTreeSet::from([1, 2]))]);
    assert_eq!(
        capture::native_exceptions(
            &capture,
            "",
            &request,
            &native,
            &native.router_logits,
            Some(&ties)
        )
        .unwrap(),
        vec![true]
    );
    assert_eq!(
        capture::native_exceptions(&capture, "", &request, &native, &native.router_logits, None)
            .unwrap(),
        vec![false]
    );
}

#[test]
fn replay_rejects_out_of_vocab_ids_instead_of_using_captured_streams() {
    let capture = Directory::new();
    let mut arrays = light_step_arrays(&[0, 1]);
    arrays.retain(|(name, _)| name != "input_ids");
    arrays.push((
        "input_ids".to_owned(),
        values_i64(&[2], &[TEST_VOCAB as i64, TEST_VOCAB as i64]),
    ));
    write_npz(&capture.0.join("prefill_000000.npz"), arrays);
    let ctx = context();
    let package = hybrid_package_through(3, true);
    let (directory, table, qsa) = (kernels(), embedding_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let error = replay::replay_with_executor(
        executor,
        &capture.0,
        &replay::ReplayOptions {
            envelope: None,
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .err()
    .unwrap();
    assert!(
        error.to_string().contains("embedding lookup failed"),
        "{error}"
    );
}

#[test]
#[ignore = "set SM80_CAPTURE_DIR to a layers 0-3 (or 0-23) capture"]
fn real_capture_replays_through_the_mock_hybrid_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_CAPTURE_DIR").unwrap());
    let ctx = context();
    let package = hybrid_package();
    let (kernels, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        layer_inputs: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let executor = load_range(&ctx, &package, &kernels, &options).unwrap();
    mock::clear_launches();
    // Mock device memory reads back zeros: schedule, parsing and plumbing only.
    let report = replay::replay_with_executor(
        executor,
        &directory,
        &replay::ReplayOptions {
            envelope: None,
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .unwrap();
    assert!(!report.passed);
    let steps = mock::launches()
        .iter()
        .filter(|launch| launch.name == "router_top10_kernel")
        .count()
        / 4;
    println!("replayed {steps} chunks");
}

/// Driver calls of one steady-state benchmark step of the layers 0-3 range (Triton GEMMs; with
/// cuBLAS each GEMM launch is one cublasLtMatmul instead) and its mock host enqueue time.
fn range0_3_step_calls(batch: usize, tokens: usize) -> (Vec<Operation>, f64) {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = hybrid_options(&package, &table, &qsa);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    for &request in &requests {
        executor.initialize(request, &fresh_state()).unwrap();
    }
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    let mut calls = Vec::new();
    let mut host = f64::MAX;
    // The first step fills the stream's event pool.
    for _ in 0..4 {
        mock::clear_calls();
        let timing = executor.bench_step(&decodes).unwrap();
        host = host.min(timing.host_enqueue_seconds);
        calls = mock::calls();
        for &request in &requests {
            executor.commit(request, tokens - 1).unwrap();
        }
    }
    (calls, host)
}

#[test]
fn step_driver_calls_do_not_grow_with_batch_or_tokens() {
    let mut counts = Vec::new();
    for (batch, tokens) in [(1, 1), (4, 5), (16, 3)] {
        let (calls, host) = range0_3_step_calls(batch, tokens);
        println!(
            "layers 0-3, b{batch} x {tokens} tokens: {} driver calls per step, mock host enqueue {:.3} ms",
            calls.len(),
            host * 1e3
        );
        assert!(!calls.contains(&Operation::EventCreate));
        let launches = calls
            .iter()
            .filter(|operation| **operation == Operation::LaunchKernel)
            .count();
        assert_eq!(launches, 3 * 29 + 3 + 27);
        counts.push(calls.len());
    }
    // 117 launches, 16 uploads, 42 device copies (2 strided splits per HC mix, 2 for GDN's BA,
    // 5 snapshot arrays per layer), and 2 event records, 1 wait and 1 elapsed-time read
    // (the staging metadata fence and its wait are gone, Unit PP).
    assert_eq!(counts, [179, 179, 179]);
}

#[test]
fn w8a16_quantization_matches_the_numpy_rint_reference() {
    let rows = [
        [127.0, 0.5, 1.5, -0.5, -1.5, 63.5, -127.0],
        [0.0; 7],
        [-127.0, 127.0, 32.0, -32.0, 1.0, -1.0, 0.0],
    ];
    let source: Vec<u16> = rows
        .iter()
        .flatten()
        .map(|value| e1::f32_to_bf16(*value))
        .collect();
    let mut quantized = vec![1; source.len()];
    let mut scales = vec![0.0; rows.len()];
    quantize_w8a16_rows(&source, 7, &mut quantized, &mut scales).unwrap();
    assert_eq!(scales, [1.0, 1e-8 / 127.0, 1.0]);
    assert_eq!(
        quantized,
        [
            127, 0, 2, 0, -2, 64, -127, // np.rint ties to even.
            0, 0, 0, 0, 0, 0, 0, // A zero row uses the 1e-8 scale floor.
            -127, 127, 32, -32, 1, -1, 0,
        ]
    );
    assert!(quantize_w8a16_rows(&source, 0, &mut quantized, &mut scales).is_err());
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
fn final_head_launch_tail_and_outputs() {
    let ctx = context();
    let package = head_package();
    let directory = kernels();
    let options = ExecutorOptions {
        final_head: true,
        draft_head: DraftHead::W8a16,
        ..ExecutorOptions::default()
    };
    let (mut executor, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &options,
    )
    .unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    let output = executor.step(&[decode(request, 2)]).unwrap();
    let launches = mock::launches();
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
    let TensorBuffer::Bf16(expected_head) = executor.tensor("lm_head.weight").unwrap() else {
        panic!("verify head must stay BF16")
    };
    let head_gemm = &launches[launches.len() - 2];
    assert_eq!(head_gemm.arguments[1], expected_head.address());
    assert_eq!(
        &head_gemm.arguments[3..],
        &[2, VOCAB_SIZE as u64, HIDDEN_SIZE as u64]
    );
    // The verify argmax stays unmapped over the full vocabulary, whatever
    // draft-side options are set (Unit XX prunes only the drafter).
    let argmax = &launches[launches.len() - 1];
    assert_eq!(argmax.arguments[3], VOCAB_SIZE as u64);
    assert_eq!(argmax.arguments[4], 0, "verify argmax is never mapped");
    assert_eq!(output.head.len(), 1);
    assert_eq!(output.head[0].sample_bf16.len(), 2 * HIDDEN_SIZE);
    assert_eq!(output.head[0].logits_bf16.len(), 2 * VOCAB_SIZE);
    assert_eq!(output.head[0].argmax.len(), 2);
}

#[test]
fn draft_vocab_validates_ids_and_fills_the_gemv_block_with_real_tokens() {
    assert!(DraftVocab::new(vec![]).is_err());
    assert!(DraftVocab::new(vec![-1]).is_err());
    assert!(DraftVocab::new(vec![VOCAB_SIZE as i32]).is_err());
    assert!(DraftVocab::new(vec![5, 9, 5]).is_err());
    // The file's ids keep rows 0..40; rows 40..128 (GEMV block 32, Marlin N tile 128) are
    // the lowest ids the file lacks, so no head row repeats a token.
    let ids: Vec<i32> = vec![1, 3, 0, 248_000]
        .into_iter()
        .chain((0..36).map(|index| 1000 + index * 7))
        .collect();
    let vocab = DraftVocab::new(ids.clone()).unwrap();
    assert_eq!((vocab.file_len(), vocab.len()), (40, 128));
    assert_eq!(&vocab.ids()[..40], ids.as_slice());
    let fills: Vec<i32> = [2].into_iter().chain(4..91).collect();
    assert_eq!(&vocab.ids()[40..], fills.as_slice());
    assert_eq!(
        vocab.device_bytes(),
        128 * HIDDEN_SIZE + 128 * 4 + 128 * 4,
        "int8 rows + FP32 scales + i32 id map, one per row"
    );
    let exact = DraftVocab::new((0..128).rev().collect()).unwrap();
    assert_eq!(
        exact.ids(),
        (0..128).rev().collect::<Vec<_>>(),
        "nothing filled"
    );
    assert_eq!(exact.file_len(), 128);
    let top = (VOCAB_SIZE as i32 - 3..VOCAB_SIZE as i32).collect::<Vec<_>>();
    assert_eq!(
        DraftVocab::new(top).unwrap().ids()[3..],
        (0..125).collect::<Vec<_>>()
    );
}

#[test]
fn gather_quantize_matches_quantizing_the_gathered_rows() {
    // Six source rows x 4 columns; row scales are 1.0, 2.0 and the zero
    // floor, so the expected int8 values are exact (np.rint semantics).
    let rows: [[f32; 4]; 6] = [
        [127.0, 0.5, -1.5, -127.0],
        [0.0; 4],
        [10.0, 20.0, 30.0, 40.0],
        [254.0, -254.0, 3.0, -3.0],
        [1.0, -1.0, 2.0, -2.0],
        [64.0, -64.0, 32.0, -32.0],
    ];
    let source: Vec<u16> = rows
        .iter()
        .flatten()
        .map(|value| e1::f32_to_bf16(*value))
        .collect();
    // Gather rows 3, 0 and 3 again: a repeated row quantizes identically.
    let mut quantized = vec![1_i8; 3 * 4];
    let mut scales = vec![0.0_f32; 3];
    quantize_gathered_w8a16_rows(&source, 4, &[3, 0, 3], &mut quantized, &mut scales).unwrap();
    assert_eq!(scales, [2.0, 1.0, 2.0]);
    assert_eq!(
        quantized,
        [
            127, -127, 2, -2, // 254/2, -254/2, rint(1.5)=2, rint(-1.5)=-2
            127, 0, -2, -127, // row 0 at scale 1
            127, -127, 2, -2, // the repeat == first gathered row
        ]
    );
    // Out-of-range and shape errors are rejected, never clamped.
    assert!(
        quantize_gathered_w8a16_rows(&source, 4, &[6], &mut quantized[..4], &mut scales[..1])
            .is_err()
    );
    assert!(
        quantize_gathered_w8a16_rows(&source, 4, &[-1], &mut quantized[..4], &mut scales[..1])
            .is_err()
    );
    assert!(
        quantize_gathered_w8a16_rows(&source, 4, &[0, 1], &mut quantized[..4], &mut scales[..1])
            .is_err()
    );
}

#[test]
fn fused_hc_final_head_uses_the_320_column_mixer_and_proven_buffers() {
    for (hc_kernels, expected_names, fused_count) in [
        (
            HcKernels::FusedElementwise,
            vec![
                "hc_combine_norm_partial_kernel",
                "hc_combine_norm_finish_kernel",
                "bf16_gemm_kernel",
                "hc_down_epilogue_kernel",
                "bf16_gemm_kernel",
                "hc_gated_mix_chunks_kernel",
                "bf16_gemm_kernel",
                "lm_argmax_kernel",
            ],
            4,
        ),
        (
            HcKernels::FusedExact,
            vec![
                "hc_combine_norm_kernel",
                "bf16_gemm_kernel",
                "hc_down_epilogue_kernel",
                "bf16_gemm_kernel",
                "hc_gated_mix_chunks_kernel",
                "bf16_gemm_kernel",
                "lm_argmax_kernel",
            ],
            3,
        ),
    ] {
        let ctx = context();
        let package = head_package();
        let directory = kernels();
        let options = ExecutorOptions {
            final_head: true,
            hc_kernels,
            ..ExecutorOptions::default()
        };
        let (mut executor, _) = Layer0Executor::load_timed_impl(
            &ctx,
            ExecutionPackage::parse(&package).unwrap(),
            &directory.0,
            false,
            &options,
        )
        .unwrap();
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        let output = executor.step(&[decode(request, 2)]).unwrap();
        let launches = mock::launches();
        let tail = &launches[launches.len() - expected_names.len()..];
        let names: Vec<&str> = tail.iter().map(|launch| launch.name.as_str()).collect();
        assert_eq!(names, expected_names);
        let down = tail.len() - 6;
        assert_eq!(tail[down].grid, [1, 10, 1]);
        assert_eq!(tail[down + 1].arguments[3], 320);
        assert_fused_buffers(&FusedBuffers::of(&executor), tail, fused_count);
        assert_eq!(output.head[0].sample_bf16.len(), 2 * HIDDEN_SIZE);
        assert_eq!(output.head[0].argmax.len(), 2);
    }
}

#[test]
fn final_head_requires_head_tensors() {
    let ctx = context();
    // Layer 47 without the head section: the range check passes, the tensor check fails.
    let tensors: Vec<_> = TENSOR_SPECS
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
    let package = build_package(&tensors, &["shape gdn_decode 47 1 16 4".to_owned()]);
    let directory = kernels();
    let options = ExecutorOptions {
        final_head: true,
        ..ExecutorOptions::default()
    };
    let result = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &options,
    );
    assert!(matches!(result, Err(ExecutorError::MissingTensor(_))));
}

#[test]
fn final_head_requires_last_layer() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        final_head: true,
        ..ExecutorOptions::default()
    };
    let result = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &options,
    );
    assert!(matches!(
        result,
        Err(ExecutorError::InvalidPackage(message)) if message.contains("last model layer")
    ));
}

#[test]
fn reused_slots_never_read_the_previous_requests_qsa_ring() {
    let ctx = context();
    let package = hybrid_package_through(7, false);
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let mut executor = load_range(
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
    let error = load_range(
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
    let error = load_range(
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
            load_range(&ctx, &package, &directory, &options),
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

#[test]
fn rank1_range_24_47_with_final_head_runs_from_the_pp_payload() {
    let ctx = context();
    let package = rank1_package();
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(executor.layers(), (24..=47).collect::<Vec<_>>());
    let kinds: Vec<_> = executor.layer_kinds().collect();
    assert_eq!(kinds.iter().filter(|qsa| **qsa).count(), 6);
    assert!(executor.footprint().qsa_cache > 0);
    assert_eq!(executor.footprint().allocated(), mock::allocated_bytes());
    // The PP payload is the materialized [T, 10240] rank_output: streams in,
    // no entry pending, no embedding (decode() models exactly that).
    let requests: Vec<_> = (0..2).map(|_| executor.acquire().unwrap()).collect();
    for &request in &requests {
        executor
            .initialize(request, &fresh_state_for(&kinds))
            .unwrap();
    }
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 2)).collect();
    assert!(decodes.iter().all(|decode| decode.entry_pending.is_none()));
    mock::clear_launches();
    let output = executor.step(&decodes).unwrap();
    assert_eq!(output.layers.len(), 24);
    assert_eq!(output.layers[23].layer, 47);
    assert_eq!(output.head.len(), 2);
    for head in &output.head {
        assert_eq!(head.sample_bf16.len(), 2 * HIDDEN_SIZE);
        assert_eq!(head.logits_bf16.len(), 2 * VOCAB_SIZE);
        assert_eq!(head.argmax.len(), 2);
    }
    let launches = mock::launches();
    let tail: Vec<&str> = launches[launches.len() - 8..]
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(tail[7], "lm_argmax_kernel");
    // Six QSA layers ran their attention sections in one step.
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "qsa_select_kernel")
            .count(),
        6
    );
}

const MTP_GLUE_FILE: &str = "mtp-glue.bin";

/// Embedding + glue host tensors for the MTP package, one zeroed file.
fn mtp_glue_directory() -> (Directory, Vec<String>) {
    mtp_glue_directory_with(false)
}

/// `distinct`: one-hot embedding rows (id i -> 1.0 at column i) and unit
/// norm weights, so the glue output depends on the token id.
fn mtp_glue_directory_with(distinct: bool) -> (Directory, Vec<String>) {
    let directory = Directory::new();
    let parts: [(&str, String, usize); 3] = [
        (
            EMBEDDING,
            format!("{TEST_VOCAB},{HIDDEN_SIZE}"),
            TEST_VOCAB * HIDDEN_SIZE * 2,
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
                for id in 0..TEST_VOCAB.min(HIDDEN_SIZE) {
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

fn donor_quantized_lm_head<'ctx>(
    ctx: &'ctx Context,
    directory: &Directory,
) -> QuantizedLmHead<'ctx> {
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
    donor.quantized_lm_head().expect("quantized donor head")
}

#[test]
fn mtp_head_requires_the_layer_48_package() {
    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let base = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        ..ple_options(&package, &glue)
    };
    let wrong_mode = ExecutorOptions {
        final_head: true,
        mtp_head: true,
        ..base.clone()
    };
    assert!(matches!(
        load_range(&ctx, &package, &directory, &wrong_mode),
        Err(ExecutorError::InvalidPackage(_))
    ));
    let range_package = rank1_package();
    let wrong_layer = ExecutorOptions {
        mtp_head: true,
        ..base.clone()
    };
    assert!(matches!(
        load_range(&ctx, &range_package, &directory, &wrong_layer),
        Err(ExecutorError::InvalidPackage(message)) if message.contains("layer 48")
    ));
    // Without external_lm_head the headless package cannot load.
    let no_external = ExecutorOptions {
        mtp_head: true,
        ..base.clone()
    };
    assert!(matches!(
        load_range(&ctx, &package, &directory, &no_external),
        Err(ExecutorError::MissingTensor(name)) if name == "lm_head.weight"
    ));
    let options = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        ..base
    };
    let shared = donor_lm_head(&ctx, &directory);
    let allocated_before = mock::allocated_bytes();
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    assert!(executor.has_mtp_head());
    assert_eq!(executor.layers(), [MTP_LAYER]);
    assert_eq!(executor.footprint().gdn_state, 0);
    // The footprint is exactly this executor's own allocations: the shared
    // lm_head is the donor's allocation, counted there, not here.
    // (mock::allocated_bytes is cumulative, so measure before more loads.)
    assert_eq!(
        executor.footprint().allocated(),
        mock::allocated_bytes() - allocated_before
    );
    // A second install is a duplicate, never a silent swap.
    assert!(matches!(
        executor.install_shared_lm_head(donor_lm_head(&ctx, &directory)),
        Err(ExecutorError::InvalidPackage(_))
    ));
}

#[test]
fn mtp_w8a16_head_is_budgeted_and_uses_quantized_buffers() {
    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let base = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let bf16 = load_range(&ctx, &package, &directory, &base).unwrap();
    let options = ExecutorOptions {
        draft_head: DraftHead::W8a16,
        ..base
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(
        executor.footprint().weights - bf16.footprint().weights,
        W8A16_LM_HEAD_BYTES
    );

    let head = donor_quantized_lm_head(&ctx, &directory);
    let quantized_address = head.quantized.address();
    let scales_address = head.scales.address();
    executor.install_quantized_lm_head(head).unwrap();
    assert!(executor.tensor("lm_head.weight").is_err());

    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, 1)]).unwrap();
    let launches = mock::launches();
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
            "w8a16_gemv_kernel",
            "lm_argmax_kernel",
        ]
    );
    let head_gemm = &launches[launches.len() - 2];
    assert_eq!(head_gemm.arguments[1], quantized_address);
    assert_eq!(head_gemm.arguments[2], scales_address);
    assert_eq!(
        &head_gemm.arguments[4..],
        &[1, VOCAB_SIZE as u64, HIDDEN_SIZE as u64]
    );
    let argmax = &launches[launches.len() - 1];
    assert_eq!(argmax.arguments[3], VOCAB_SIZE as u64);
    assert_eq!(
        argmax.arguments[4], 0,
        "full W8A16 draft argmax is unmapped"
    );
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
fn mtp_pruned_w8a16_head_is_budgeted_and_maps_argmax_on_the_mock() {
    use super::mtp::MtpDrafter;
    use std::sync::Arc;

    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let base = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue)
    };
    let host = base.host_tensors.clone().expect("glue hosts");
    let bf16 = load_range(&ctx, &package, &directory, &base).unwrap();
    let full_options = ExecutorOptions {
        draft_head: DraftHead::W8a16,
        ..base.clone()
    };
    let mut full = load_range(&ctx, &package, &directory, &full_options).unwrap();

    // 40 kept ids fill to 128 rows; the footprint budgets exactly the
    // pruned head (int8 rows + scales + id map), not the full copy.
    let vocab = Arc::new(DraftVocab::new((0..40).map(|index| 100 + index).collect()).unwrap());
    assert_eq!(vocab.len(), 128);
    let options = ExecutorOptions {
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(vocab.clone()),
        ..base
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    assert_eq!(
        executor.footprint().weights - bf16.footprint().weights,
        vocab.device_bytes()
    );
    assert_eq!(
        full.footprint().weights - executor.footprint().weights,
        W8A16_LM_HEAD_BYTES - vocab.device_bytes()
    );

    // Pruned and full heads are not interchangeable between drafters.
    assert!(matches!(
        executor.install_quantized_lm_head(donor_quantized_lm_head(&ctx, &directory)),
        Err(ExecutorError::InvalidPackage(_))
    ));
    assert!(matches!(
        full.install_quantized_lm_head(pruned_quantized_lm_head(&ctx, 128)),
        Err(ExecutorError::InvalidPackage(_))
    ));
    let head = pruned_quantized_lm_head(&ctx, 128);
    let quantized_address = head.quantized.address();
    let scales_address = head.scales.address();
    let map_address = head.id_map.as_ref().expect("map").address();
    executor.install_quantized_lm_head(head).unwrap();
    assert!(executor.tensor("lm_head.weight").is_err());

    // One plain step: GEMV at N=128 (grid cdiv(128, 32) = 4 programs),
    // argmax mapped through the id map, pruned-width logits downloaded.
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    let output = executor.step(&[decode(request, 1)]).unwrap();
    assert_eq!(output.head[0].logits_bf16.len(), 128);
    let launches = mock::launches();
    let head_gemm = &launches[launches.len() - 2];
    assert_eq!(head_gemm.name, "w8a16_gemv_kernel");
    assert_eq!(head_gemm.grid[0], 4);
    assert_eq!(head_gemm.arguments[1], quantized_address);
    assert_eq!(head_gemm.arguments[2], scales_address);
    assert_eq!(&head_gemm.arguments[4..], &[1, 128, HIDDEN_SIZE as u64]);
    let argmax = &launches[launches.len() - 1];
    assert_eq!(argmax.name, "lm_argmax_kernel");
    assert_eq!(argmax.arguments[2], map_address);
    assert_eq!(argmax.arguments[3], 128);
    assert_eq!(
        argmax.arguments[4], 1,
        "pruned argmax maps back to full ids"
    );
    executor.commit(request, 0).unwrap();
    executor.release(request).unwrap();

    // The full drafter chain: every draft step (absorb + decode chain)
    // runs the pruned GEMV and the mapped argmax, so the token fed into
    // the next step's full-vocabulary embedding is already a full id.
    let mut drafter = MtpDrafter::new(executor, host).unwrap();
    mock::clear_launches();
    let round = drafter
        .draft_after_target(&[1, 2], &vec![0u16; 2 * HC_WIDTH], 3)
        .unwrap();
    assert_eq!(round.drafts.len(), 3);
    let launches = mock::launches();
    let gemvs: Vec<_> = launches
        .iter()
        .filter(|launch| launch.name == "w8a16_gemv_kernel")
        .collect();
    assert_eq!(gemvs.len(), 3, "one pruned head GEMV per draft step");
    for gemv in &gemvs {
        assert_eq!(gemv.grid[0], 4);
        assert_eq!(gemv.arguments[1], quantized_address);
        assert_eq!(gemv.arguments[5], 128, "GEMV N is the pruned rows");
    }
    let argmaxes: Vec<_> = launches
        .iter()
        .filter(|launch| launch.name == "lm_argmax_kernel")
        .collect();
    assert_eq!(argmaxes.len(), 3);
    for argmax in &argmaxes {
        assert_eq!(argmax.arguments[2], map_address);
        assert_eq!(argmax.arguments[3], 128);
        assert_eq!(argmax.arguments[4], 1);
    }
    drafter.release().unwrap();
}

/// The device-glue staging layout, byte-exact: normed hidden rows land in
/// the inputs staging (uploaded to scratch.normed for fc_hidden), normed
/// embed rows in pending_block staging (attn_input for fc_embedding),
/// has_pending set, injection zero. The GEMMs themselves are the existing
/// executor `gemm()` path; what this pins is the glue's row layout.
#[test]
fn mtp_glue_stages_normed_rows_byte_exact() {
    use super::mtp::MtpGlue;

    let ctx = context();
    let (glue_dir, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        ..ple_options(&package, &glue_dir)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx, &directory);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let glue = MtpGlue::from_host(host).unwrap();

    // Distinct value per (row, stream) so any transposition shows.
    let bf16 = |value: f32| e1::f32_to_bf16(value);
    let mut multi = vec![0u16; 2 * HC_WIDTH];
    for row in 0..2 {
        for stream in 0..HC_STREAMS {
            let value = bf16((row * HC_STREAMS + stream + 1) as f32);
            multi[(row * HC_STREAMS + stream) * HIDDEN_SIZE
                ..(row * HC_STREAMS + stream + 1) * HIDDEN_SIZE]
                .fill(value);
        }
    }
    let prepared = glue.prepare(&[1, 2], &multi).unwrap();
    let MtpHidden::HostNormed(normed_hidden) = &prepared.hidden else {
        panic!("host rows are normed on the host");
    };
    assert!(normed_hidden.iter().any(|bits| *bits != 0));

    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    let decode = DecodeRequest {
        request,
        tokens_bf16: Vec::new(),
        token_ids: Vec::new(),
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: Some(prepared.clone()),
        device_inputs: false,
    };
    executor.step_generation_timed(&[decode]).unwrap();
    assert_eq!(
        &executor.staging.inputs.as_slice().unwrap()[..2 * HC_WIDTH],
        &normed_hidden[..]
    );
    assert_eq!(
        &executor.staging.pending_block.as_slice().unwrap()[..2 * HIDDEN_SIZE],
        &prepared.normed_embed_bf16[..]
    );
    assert_eq!(
        &executor.staging.has_pending.as_slice().unwrap()[..2],
        [1, 1]
    );
    assert!(
        executor
            .staging
            .pending_injection
            .as_slice()
            .unwrap()
            .iter()
            .all(|bits| *bits == 0)
    );
    executor.commit(request, 1).unwrap();
}

#[test]
fn fused_hc_mtp_drafter_covers_glue_prefill_and_single_token_drafts() {
    use super::mtp::MtpDrafter;

    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        hc_kernels: HcKernels::FusedElementwise,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx, &directory);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let buffers = FusedBuffers::of(&executor);
    let mut drafter = MtpDrafter::new(executor, host).unwrap();
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];

    mock::clear_launches();
    let absorbed = drafter.absorb(&[1, 2], &multi(2)).unwrap();
    assert_eq!(absorbed.argmax.len(), 2);
    let launches = mock::launches();
    let head: Vec<&str> = launches[..3]
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        head,
        [
            "bf16_gemm_kernel",
            "bf16_gemm_kernel",
            "hc_combine_norm_partial_kernel",
        ]
    );
    let tail: Vec<&str> = launches[launches.len() - 8..]
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        tail,
        [
            "hc_combine_norm_partial_kernel",
            "hc_combine_norm_finish_kernel",
            "bf16_gemm_kernel",
            "hc_down_epilogue_kernel",
            "bf16_gemm_kernel",
            "hc_gated_mix_chunks_kernel",
            "bf16_gemm_kernel",
            "lm_argmax_kernel",
        ]
    );
    assert_fused_buffers(&buffers, &launches, 12);

    mock::clear_launches();
    let round = drafter.draft_after_target(&[3], &multi(1), 2).unwrap();
    assert_eq!(round.drafts.len(), 2);
    let launches = mock::launches();
    assert!(launches.iter().all(|launch| !matches!(
        launch.name.as_str(),
        "hc_combine_kernel"
            | "hc_gemma_rms_norm_kernel"
            | "hc_lowrank_silu_kernel"
            | "hc_gated_mix_kernel"
    )));
    assert_fused_buffers(&buffers, &launches, 24);
    drafter.release().unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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

#[test]
fn mtp_drafter_absorbs_an_80_row_prompt_before_single_row_drafts() {
    use super::mtp::MtpDrafter;

    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph: true,
        ..ple_options(&package, &glue)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx, &directory);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let mut drafter = MtpDrafter::new(executor, host).unwrap();
    mock::clear_launches();
    let round = drafter
        .draft_after_target(&vec![1; 80], &vec![0; 80 * HC_WIDTH], 2)
        .unwrap();
    assert_eq!(round.steps.len(), 2);
    assert_eq!(round.steps[0].argmax.len(), 80);
    assert_eq!(round.steps[0].multi_bf16.len(), 80 * HC_WIDTH);
    assert_eq!(round.steps[1].argmax.len(), 1);
    assert_eq!(round.drafts.len(), 2);
    assert_eq!(drafter.base_position(), 79);
    assert_eq!(drafter.committed_position().unwrap(), 80);
    assert!(mock::launches().iter().any(|launch| {
        launch.name == "qsa_qk_norm_rope_cache_kernel" && launch.grid == [80, 28, 1]
    }));
    assert!(round.steps.iter().all(|step| !step.timing.graph.replay));
    drafter.release().unwrap();
}

#[test]
fn drafter_hook_reports_each_draft_prefix_as_it_is_produced() {
    // Unit PP: the hook sees [d1], [d1, d2], ... while later draft steps
    // are still ahead (that's what lets rank-0 prefetch overlap them),
    // and the drafts are the unhooked path's.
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let mut drafter = MtpDrafter::new(executor, host).unwrap();

    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    let mut seen: Vec<Vec<i32>> = Vec::new();
    let round = drafter
        .draft_after_target_with_hook(&[1, 2], &multi(2), 3, &mut |drafts| {
            seen.push(drafts.to_vec());
        })
        .unwrap();
    assert_eq!(seen.len(), 3);
    for (index, prefix) in seen.iter().enumerate() {
        assert_eq!(prefix.len(), index + 1);
        assert_eq!(
            *prefix,
            round.drafts[..index + 1],
            "prefixes of the final drafts"
        );
    }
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
            let executor0 = load_range($ctx0, &package0, &directory, &options0).unwrap();
            let executor1 = load_range($ctx1, &package1, &directory, &options1).unwrap();
            let shared = executor1.shared_lm_head().expect("rank 1 head");
            let options_d = ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                mtp_head: true,
                external_lm_head: true,
                ..ple_options(&package_mtp, &glue)
            };
            let host = options_d.host_tensors.clone().expect("glue hosts");
            let mut drafter_executor =
                load_range($ctx1, &package_mtp, &directory, &options_d).unwrap();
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
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
#[ignore = "set SM80_MTP_PACKAGE to an exported --mtp-package .qep and SM80_CHECKPOINT_DIR to its checkpoint"]
fn real_mtp_package_validates_and_reports_its_device_footprint() {
    let path = PathBuf::from(std::env::var_os("SM80_MTP_PACKAGE").unwrap());
    let mapped = crate::host_tensors::MappedFile::open(&path).unwrap();
    let ctx = context();
    mock::set_memory_info(0, 64 << 30);
    let options = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        host_dir: std::env::var_os("SM80_CHECKPOINT_DIR").map(PathBuf::from),
        qsa_kernels: Some(PathBuf::from("/nonexistent")),
        ..ExecutorOptions::default()
    };
    let (options, _) = open_host_tensors(mapped.bytes(), &options).unwrap();
    // The glue must find its host tensors in the real package.
    super::mtp::MtpGlue::from_host(options.host_tensors.clone().unwrap()).unwrap();
    let error = Layer0Executor::load_with_options(
        &ctx,
        ExecutionPackage::parse(mapped.bytes()).unwrap(),
        "/nonexistent",
        &options,
    )
    .err()
    .unwrap();
    let ExecutorError::DeviceMemory { footprint, .. } = error else {
        panic!("{error}");
    };
    assert_eq!(footprint.gdn_state, 0);
    assert!(footprint.qsa_cache > 0 && footprint.weights > 0);
    println!("mtp package {footprint}");
}

#[test]
fn head_margins_download_one_margin_per_generation_token() {
    let ctx = context();
    let package = head_package();
    let directory = kernels();
    let options = ExecutorOptions {
        final_head: true,
        head_margins: true,
        ..ExecutorOptions::default()
    };
    let (mut executor, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &options,
    )
    .unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    let (output, _) = executor
        .step_generation_timed(&[decode(request, 3)])
        .unwrap();
    let margins = &output.requests[0].margins;
    assert_eq!(margins.len(), 3);
    // Mock logits are all zero: an exact tie at every row.
    assert!(
        margins
            .iter()
            .all(|margin| margin.top1_bf16 == 0 && margin.gap_steps == 0)
    );
    // The download is the full logits slab for the request's rows.
    assert!(mock::downloads().contains(&(3 * VOCAB_SIZE * 2)));
    executor.commit(request, 2).unwrap();

    // A prefill step emits only its last row: one margin, one logits row.
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    mock::clear_uploads();
    let (output, _) = executor
        .step_generation_timed(&[decode(request, 20)])
        .unwrap();
    assert_eq!(output.requests[0].margins.len(), 1);
    assert!(mock::downloads().contains(&(VOCAB_SIZE * 2)));
    assert!(!mock::downloads().contains(&(20 * VOCAB_SIZE * 2)));
    executor.commit(request, 19).unwrap();
}

#[test]
fn top2_margin_counts_bf16_steps_across_signs_ties_and_nan() {
    // 2.0 (0x4000) vs the representable value just below it (0x3FFF): gap 1
    // across an exponent boundary.
    let margin = top2_margin(&[0x3F80, 0x4000, 0x3FFF]);
    assert_eq!(
        (margin.top1_bf16, margin.top2_bf16, margin.gap_steps),
        (0x4000, 0x3FFF, 1)
    );
    // Exact tie at distinct indices: gap 0.
    let margin = top2_margin(&[0x4000, 0x3F80, 0x4000]);
    assert_eq!(margin.gap_steps, 0);
    assert_eq!(margin.top2_bf16, 0x4000);
    // Negatives order by value: -1.0 (0xBF80) over -2.0 (0xC000), 128 steps.
    let margin = top2_margin(&[0xC000, 0xBF80]);
    assert_eq!(
        (margin.top1_bf16, margin.top2_bf16, margin.gap_steps),
        (0xBF80, 0xC000, 128)
    );
    // -0.0 vs +0.0 are adjacent ordered keys but equal values: still gap by
    // bits; -1.0 vs +1.0 spans the whole negative range plus one step.
    let margin = top2_margin(&[0xBF80, 0x3F80]);
    assert_eq!(margin.top1_bf16, 0x3F80);
    assert!(margin.gap_steps > 16000);
    // Runner-up id follows the second value's index.
    let margin = top2_margin(&[0x3F80, 0x4000, 0x3FFF]);
    assert_eq!(margin.top2_id, 2);
    // A NaN row is never a near-tie: gap saturates so thresholds reject it.
    let margin = top2_margin(&[0x4000, 0x7FC1]);
    assert_eq!((margin.top1_bf16, margin.gap_steps), (0x7FC1, u32::MAX));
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

#[test]
#[ignore = "set SM80_E1_RANK1_DIR to the directory holding e1-range24-47-* references"]
fn real_e1_rank1_references_parse_through_the_mock_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_E1_RANK1_DIR").unwrap());
    let ctx = context();
    let package = rank1_package();
    let (kernels, qsa) = (kernels(), qsa_kernels());
    for shape in ["s0-b1-s0", "s1-b4-s4", "s2-b16-s2"] {
        let options = ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            ..ExecutorOptions::default()
        };
        let executor = load_range(&ctx, &package, &kernels, &options).unwrap();
        // Mock device memory reads back zeros: only names, shapes and plumbing are checked.
        let report = e1::run_e1_with_executor(
            executor,
            directory.join(format!("e1-range24-47-{shape}.inputs.npz")),
            directory.join(format!("e1-range24-47-{shape}.npz")),
        )
        .unwrap();
        assert!(
            !report
                .failures
                .iter()
                .any(|failure| failure.contains("missing")),
            "{:?}",
            report.failures
        );
    }
}

#[test]
#[ignore = "set SM80_CAPTURE_RANK1_DIR to a rank24/ capture directory (layers 24-47)"]
fn real_capture_rank1_replays_through_the_mock_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_CAPTURE_RANK1_DIR").unwrap());
    let ctx = context();
    let package = rank1_package();
    let (kernels, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        layer_inputs: true,
        ..ExecutorOptions::default()
    };
    let executor = load_range(&ctx, &package, &kernels, &options).unwrap();
    mock::clear_launches();
    // Mock device memory reads back zeros: schedule, parsing and plumbing only.
    let report = replay::replay_with_executor(
        executor,
        &directory,
        &replay::ReplayOptions {
            envelope: None,
            benchmark_steps: 0,
        },
        e1::PhaseTiming::default(),
    )
    .unwrap();
    assert!(!report.passed);
    let steps = mock::launches()
        .iter()
        .filter(|launch| launch.name == "lm_argmax_kernel")
        .count();
    println!("rank-1 replayed {steps} chunks");
    assert!(steps > 0);
}

#[test]
fn two_rank_generation_orders_payload_copies_and_commits_every_chunk() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let context0 = mock::current_context();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let context1 = mock::current_context();
    let package0 = range_package(23, false);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        ..ExecutorOptions::default()
    };
    let options1 = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        ..ExecutorOptions::default()
    };
    let executor0 = load_range(&ctx0, &package0, &directory, &options0).unwrap();
    let executor1 = load_range(&ctx1, &package1, &directory, &options1).unwrap();
    let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
    assert_eq!(generator.committed_positions().unwrap(), (-1, -1));

    let mut expected_position = -1;
    for tokens in [5, 1] {
        mock::clear_calls();
        mock::clear_launches();
        mock::clear_uploads();
        let history_start = mock::context_history().len();
        let step = generator
            .run_chunk(vec![100; tokens], vec![0; tokens * HC_WIDTH])
            .unwrap();
        assert_eq!(step.next_token, 0);
        assert_eq!(
            &mock::context_history()[history_start..],
            [context0, context1, context0, context1],
            "rank 0 -> rank 1 -> rank 0 commit -> rank 1 commit"
        );
        assert!(!mock::calls().iter().any(|call| matches!(
            call,
            Operation::MemoryAllocateHost | Operation::MemoryFreeHost
        )));
        let launches = step_launches();
        let rank0_launches = 24 * 29 + 1;
        assert_eq!(launches[rank0_launches - 1].name, "hc_combine_kernel");
        assert_eq!(launches.last().unwrap().name, "lm_argmax_kernel");
        assert_eq!(
            launches
                .iter()
                .filter(|launch| launch.name == "lm_argmax_kernel")
                .count(),
            1
        );
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|call| **call == Operation::CopyDeviceToHost)
                .count(),
            2,
            "one pinned [T,10240] payload download plus one argmax"
        );
        assert_eq!(mock::downloads(), [tokens * HC_WIDTH * 2, 4]);
        assert_eq!(
            mock::uploads()
                .iter()
                .filter(|upload| upload.bytes == tokens * HC_WIDTH * 2)
                .count(),
            2,
            "rank-0 input and rank-1 payload uploads (compact prefix only)"
        );
        assert!(
            mock::uploads()
                .iter()
                .all(|upload| upload.bytes != MAX_TOKENS * MAX_REQUESTS * HC_WIDTH * 2),
            "no step uploads the full 16x5 staging buffer"
        );
        expected_position += tokens as i64;
        assert_eq!(
            generator.committed_positions().unwrap(),
            (expected_position, expected_position)
        );
    }
    generator.release().unwrap();
}

#[test]
fn pp_split_ranges_are_complementary_and_keep_ple_on_rank0() {
    assert_eq!(
        pp_layer_ranges(DEFAULT_PP_SPLIT).unwrap(),
        ((0, 23), (24, LAST_LAYER))
    );
    assert_eq!(pp_layer_ranges(26).unwrap(), ((0, 25), (26, 47)));
    assert_eq!(pp_layer_ranges(28).unwrap(), ((0, 27), (28, 47)));
    for invalid in [0, 1, 48, u32::MAX] {
        assert!(pp_layer_ranges(invalid).is_err(), "split {invalid}");
    }
    assert!(
        validate_pp_layers(
            &(0..=25).collect::<Vec<_>>(),
            &(24..=47).collect::<Vec<_>>()
        )
        .is_err()
    );
}

#[test]
fn pp_split_rejects_a_package_without_the_requested_layers() {
    let ctx = context();
    let package = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let options = ExecutorOptions {
        layers: Some((26, 48)),
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        ..ExecutorOptions::default()
    };
    assert!(matches!(
        load_range(&ctx, &package, &directory, &options),
        Err(ExecutorError::InvalidPackage(message)) if message.contains("outside the package")
    ));
}

#[test]
fn two_rank_generation_routes_pp_payload_at_splits_26_and_28() {
    let package0 = hybrid_package_through(27, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    for split in [26, 28] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let (range0, range1) = pp_layer_ranges(split).unwrap();
        let executor0 = load_range(
            &ctx0,
            &package0,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                layers: Some(range0),
                qsa_kernels: Some(qsa.0.clone()),
                ..ple_options(&package0, &ple_dir)
            },
        )
        .unwrap();
        let executor1 = load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                layers: Some(range1),
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert_eq!(executor0.layers(), &(0..split).collect::<Vec<_>>());
        assert_eq!(executor1.layers(), &(split..=47).collect::<Vec<_>>());
        assert_eq!(
            executor0.layer_kinds().collect::<Vec<_>>(),
            (0..split).map(|layer| layer % 4 == 3).collect::<Vec<_>>()
        );
        assert_eq!(
            executor1.layer_kinds().collect::<Vec<_>>(),
            (split..=47).map(|layer| layer % 4 == 3).collect::<Vec<_>>()
        );
        assert!(executor0.has_embedding() && executor0.has_ple());
        assert!(!executor1.has_embedding() && !executor1.has_ple());
        let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
        mock::clear_calls();
        mock::clear_launches();
        mock::clear_uploads();
        let step = generator.run_chunk(vec![1, 2], Vec::new()).unwrap();
        assert_eq!(step.next_token, 0);
        assert_eq!(generator.committed_positions().unwrap(), (1, 1));
        assert_eq!(mock::downloads(), [2 * HC_WIDTH * 2, 4]);
        assert!(
            mock::uploads()
                .iter()
                .any(|upload| upload.bytes == 2 * HC_WIDTH * 2),
            "rank 1 receives the [T,10240] HC payload at split {split}"
        );
        let launches = step_launches();
        assert_eq!(launches.last().unwrap().name, "lm_argmax_kernel");
        assert_eq!(
            launches
                .iter()
                .filter(|launch| launch.name == "qsa_select_kernel")
                .count(),
            12,
            "all and only the model's QSA layers run at split {split}"
        );
        generator.release().unwrap();
    }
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
    let executor0 = load_range(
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
    let executor1 = load_range(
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
        let (glue, records) = mtp_glue_directory_with(true);
        let package_mtp = mtp_package(&records);
        let options = ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            mtp_head: true,
            external_lm_head: true,
            ..ple_options(&package_mtp, &glue)
        };
        let host = options.host_tensors.clone().expect("glue hosts");
        let mut executor = load_range(ctx1, &package_mtp, &directory, &options).unwrap();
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

/// The drafter half of overlapped prefill: same uploads (glue embeddings of
/// each chunk's next ids), drafts and positions as the serial loop, with and
/// without a drafting last chunk.
#[test]
fn two_rank_overlapped_prefill_feeds_the_drafter_like_serial() {
    let prompt: Vec<i64> = (0..13).map(|index| index % 7 + 1).collect();
    for draft_after in [false, true] {
        let run = |overlap: bool| {
            mock::reset();
            mock::enable_upload_contents();
            let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
            let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
            let (mut generator, drafter) = overlapped_prefill_parts(&ctx0, &ctx1, true, true);
            let mut drafter = drafter.unwrap();
            mock::clear_uploads();
            let drafts = if overlap {
                generator
                    .run_prefill_overlap(&prompt, 5, Some(&mut drafter), 2, draft_after)
                    .unwrap()
                    .drafts
            } else {
                let chunks: Vec<&[i64]> = prompt.chunks(5).collect();
                let mut drafts = Vec::new();
                for (index, chunk) in chunks.iter().enumerate() {
                    let step = generator.run_chunk(chunk.to_vec(), Vec::new()).unwrap();
                    let is_last = index + 1 == chunks.len();
                    let mut next_ids = chunk[1..].to_vec();
                    next_ids.push(if is_last {
                        i64::from(step.next_token)
                    } else {
                        chunks[index + 1][0]
                    });
                    if is_last && draft_after {
                        drafts = drafter
                            .draft_after_target(&next_ids, &step.multi_bf16, 2)
                            .unwrap()
                            .drafts;
                    } else {
                        drafter.absorb(&next_ids, &step.multi_bf16).unwrap();
                    }
                }
                drafts
            };
            let mut uploads = mock::upload_contents();
            uploads.sort();
            let state = (
                drafts,
                drafter.base_position(),
                drafter.committed_position().unwrap(),
                generator.committed_positions().unwrap(),
                uploads,
            );
            drafter.release().unwrap();
            generator.release().unwrap();
            state
        };
        let serial = run(false);
        let overlapped = run(true);
        assert_eq!(overlapped.0, serial.0, "drafts, draft_after={draft_after}");
        assert_eq!(
            (overlapped.1, overlapped.2, overlapped.3),
            (serial.1, serial.2, serial.3),
            "positions, draft_after={draft_after}"
        );
        assert!(
            overlapped.4 == serial.4,
            "uploads, draft_after={draft_after}"
        );
    }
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
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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

        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
fn two_rank_overlapped_peer_payload_reuse_waits_for_each_copy() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = overlapped_prefill_generator(&ctx0, &ctx1, true);
    let prompt: Vec<i64> = (0..13).map(|index| index % 7 + 1).collect();
    mock::clear_calls();
    mock::clear_peer_copies();
    generator
        .run_prefill_overlap(&prompt, 5, None, 0, false)
        .unwrap();

    let copies = mock::peer_copies();
    assert_eq!(copies.len(), 3);
    assert!(copies.iter().all(|copy| copy.source == copies[0].source));
    let waits = mock::stream_waits();
    assert_eq!(waits.len(), 2, "one wait before each payload-buffer reuse");
    assert!(waits.iter().all(|(_, event)| *event != 0));
    let calls = mock::calls();
    let copy_positions: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| (*call == Operation::CopyPeer).then_some(index))
        .collect();
    let wait_positions: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| (*call == Operation::StreamWaitEvent).then_some(index))
        .collect();
    assert_eq!(copy_positions.len(), 3);
    assert_eq!(wait_positions.len(), 2);
    for index in 0..2 {
        assert!(copy_positions[index] < wait_positions[index]);
        assert!(wait_positions[index] < copy_positions[index + 1]);
    }
    // Each wait sits on rank 0's stream, waits on the event recorded right
    // after that copy on the copy's stream, and precedes rank 0's next launch.
    use mock::StreamOp;
    let log = mock::stream_log();
    let copies: Vec<(usize, usize)> = log
        .iter()
        .enumerate()
        .filter_map(|(at, op)| match op {
            StreamOp::PeerCopy { stream } => Some((at, *stream)),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 3);
    for (index, &(at, copy_stream)) in copies[..2].iter().enumerate() {
        // Event handles are pooled and re-recorded, so match the wait after
        // this record, not merely after the copy.
        let (record_at, event) = log
            .iter()
            .enumerate()
            .skip(at)
            .find_map(|(position, op)| match op {
                StreamOp::Record { stream, event } if *stream == copy_stream => {
                    Some((position, *event))
                }
                _ => None,
            })
            .expect("completion event recorded after the copy");
        let (wait_at, wait_stream) = log
            .iter()
            .enumerate()
            .find_map(|(position, op)| match op {
                StreamOp::Wait {
                    stream,
                    event: waited,
                } if *waited == event && position > record_at => Some((position, *stream)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no wait on copy {index}'s completion event"));
        assert_ne!(
            wait_stream, copy_stream,
            "rank 0 waits, not the copy stream"
        );
        let next_rank0_launch = log[at..]
            .iter()
            .position(|op| {
                *op == StreamOp::Launch {
                    stream: wait_stream,
                }
            })
            .map(|offset| at + offset)
            .expect("rank 0 launches the next chunk");
        assert!(
            wait_at < next_rank0_launch,
            "copy {index}: the wait must precede rank 0's next launch"
        );
    }
    generator.release().unwrap();
}

#[test]
fn two_rank_overlapped_prefill_error_leaves_generator_resettable() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
    let executor0 = load_range(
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
    let executor1 = load_range(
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
fn batched_generator_concurrent_requests_match_solo_runs() {
    let prompt_a: Vec<i64> = (0..5).map(|index| index % 7 + 1).collect();
    let prompt_b: Vec<i64> = (0..7).map(|index| (index * 3) % 7 + 1).collect();
    for peer in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut solo = batched_test_generator(&ctx0, &ctx1, peer, false);
        let solo_a = batched_solo_run(&mut solo, &prompt_a, 3);
        let solo_b = batched_solo_run(&mut solo, &prompt_b, 3);
        drop(solo);
        drop(ctx1);
        drop(ctx0);

        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator(&ctx0, &ctx1, peer, false);
        let a = generator.admit().unwrap();
        let b = generator.admit().unwrap();
        assert_ne!(a, b);
        // Interleaved chunk prefills, as the scheduler runs them.
        let mut last_a = 0;
        let mut last_b = 0;
        for chunk in prompt_a.chunks(2) {
            last_a = generator.prefill_chunk(a, chunk).unwrap();
        }
        for chunk in prompt_b.chunks(2) {
            last_b = generator.prefill_chunk(b, chunk).unwrap();
        }
        assert_eq!(
            generator.committed_positions(a).unwrap(),
            (prompt_a.len() as i64 - 1, prompt_a.len() as i64 - 1),
            "peer={peer}"
        );
        assert_eq!(
            generator.committed_positions(b).unwrap(),
            (prompt_b.len() as i64 - 1, prompt_b.len() as i64 - 1),
            "peer={peer}"
        );
        let mut tokens_a = vec![last_a];
        let mut tokens_b = vec![last_b];
        for step in 0..3 {
            if step == 0 {
                mock::clear_launches();
                mock::clear_peer_copies();
                mock::clear_uploads();
            }
            let next = generator
                .decode_step(&[(a, i64::from(last_a)), (b, i64::from(last_b))])
                .unwrap();
            if step == 0 {
                // The step really is one flattened 2-row batch per rank,
                // with the payload covering both rows in either mode.
                assert!(
                    mock::launches().iter().any(|launch| {
                        launch.name == "lm_argmax_kernel" && launch.grid == [2, 1, 1]
                    }),
                    "peer={peer}"
                );
                if peer {
                    let copies = mock::peer_copies();
                    assert_eq!(copies.len(), 2, "peer={peer}");
                    assert!(copies.iter().all(|copy| copy.bytes == HC_WIDTH * 2));
                    assert_eq!(
                        copies[1].destination - copies[0].destination,
                        (HC_WIDTH * 2) as u64,
                        "second request lands at compact row 1"
                    );
                } else {
                    assert_eq!(
                        mock::downloads()
                            .iter()
                            .filter(|bytes| **bytes == 2 * HC_WIDTH * 2)
                            .count(),
                        1,
                        "one compact payload download for both requests"
                    );
                }
            }
            (last_a, last_b) = (next[0], next[1]);
            tokens_a.push(last_a);
            tokens_b.push(last_b);
        }
        assert_eq!(
            (tokens_a, generator.committed_positions(a).unwrap()),
            solo_a,
            "peer={peer}"
        );
        assert_eq!(
            (tokens_b, generator.committed_positions(b).unwrap()),
            solo_b,
            "peer={peer}"
        );
        generator.release(a).unwrap();
        generator.release(b).unwrap();
    }
}

#[test]
fn batched_generator_join_leave_and_slot_reuse() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
            mock::reset();
            let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
            let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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

#[test]
fn batched_generator_graph_buckets_split_by_batch_shape() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator(&ctx0, &ctx1, false, true);
    let prompt: Vec<i64> = vec![1, 2, 3];
    let a = generator.admit().unwrap();
    let mut last_a = generator.prefill_chunk(a, &prompt).unwrap();
    for _ in 0..2 {
        last_a = generator.decode_step(&[(a, i64::from(last_a))]).unwrap()[0];
    }
    let buckets_solo = (
        generator.rank0_executor().graph_bucket_count(),
        generator.rank1_executor().graph_bucket_count(),
    );
    assert!(buckets_solo.0 > 0 && buckets_solo.1 > 0);
    let b = generator.admit().unwrap();
    let mut last_b = generator.prefill_chunk(b, &prompt).unwrap();
    for _ in 0..2 {
        let next = generator
            .decode_step(&[(a, i64::from(last_a)), (b, i64::from(last_b))])
            .unwrap();
        (last_a, last_b) = (next[0], next[1]);
    }
    // The 2-request decode shape captures its own buckets on both ranks
    // instead of replaying a 1-request graph.
    assert!(generator.rank0_executor().graph_bucket_count() > buckets_solo.0);
    assert!(generator.rank1_executor().graph_bucket_count() > buckets_solo.1);
    generator.release(a).unwrap();
    generator.release(b).unwrap();
}

fn queue_batched_argmax(
    generator: &generate::BatchedGenerator<'_, '_>,
    ids: &[i32],
    pipeline: bool,
) {
    let split = if pipeline && ids.len() > 1 {
        ids.len().div_ceil(2)
    } else {
        ids.len()
    };
    for group in [&ids[..split], &ids[split..]]
        .into_iter()
        .filter(|group| !group.is_empty())
    {
        let bytes = group
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        mock::queue_download_contents(
            generator.rank1_executor().scratch.head_argmax.address(),
            bytes,
        );
    }
}

#[test]
#[ignore = "release-mode CPU microbenchmark"]
fn ppp_mock_executor_verify_benchmark() {
    const STEPS: usize = 1000;
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, false, true);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator
            .prefill_chunk(request, &[1, 2, 3, 4, 5, 6])
            .unwrap();
    }
    let drafts = [2, 3, 4, 5];
    let mut emitted = 0usize;
    let started = Instant::now();
    for _ in 0..STEPS {
        queue_batched_argmax(&generator, &[0; 10], false);
        let outcomes = generator
            .verify_step(&[(a, 1, &drafts), (b, 2, &drafts)])
            .unwrap();
        emitted += outcomes
            .iter()
            .map(|outcome| outcome.accepted.emitted.len())
            .sum::<usize>();
    }
    let elapsed = started.elapsed();
    assert_eq!(emitted, STEPS * 2);
    generator.release(a).unwrap();
    generator.release(b).unwrap();
    println!(
        "PPP_EXECUTOR_BENCH steps={STEPS} emitted={emitted} elapsed_ms={:.3} ns_per_step={:.0}",
        elapsed.as_secs_f64() * 1e3,
        elapsed.as_nanos() as f64 / STEPS as f64
    );
}

fn batched_dynamic_run(
    generator: &mut generate::BatchedGenerator<'_, '_>,
    requests: usize,
    pipeline: bool,
) -> Vec<(generate::BatchedRequest, Vec<i32>, (i64, i64))> {
    generator.set_pipeline_decode(pipeline);
    let mut records = Vec::new();
    let mut active = Vec::new();
    for index in 0..requests {
        let request = generator.admit().unwrap();
        let prompt = [index as i64 + 1, 2, 3];
        let first = generator.prefill_chunk(request, &prompt).unwrap();
        records.push((request, vec![first], (-1, -1)));
        active.push(index);
    }
    for round in 0..3 {
        let ids: Vec<i32> = active
            .iter()
            .enumerate()
            .map(|(index, _)| index as i32 + 1)
            .collect();
        queue_batched_argmax(generator, &ids, pipeline);
        let inputs: Vec<_> = active
            .iter()
            .map(|&index| {
                let (request, tokens, _) = &records[index];
                (*request, i64::from(*tokens.last().unwrap()))
            })
            .collect();
        let next = generator.decode_step(&inputs).unwrap();
        for (&index, token) in active.iter().zip(next) {
            records[index].1.push(token);
        }
        if round == 0 {
            let leaving = active.remove(0);
            let (request, _, position) = &mut records[leaving];
            *position = generator.committed_positions(*request).unwrap();
            generator.release(*request).unwrap();
        }
        if round == 1 {
            let request = generator.admit().unwrap();
            let index = records.len();
            let prompt = [index as i64 + 1, 2, 3];
            mock::queue_download_contents(
                generator.rank1_executor().scratch.head_argmax.address()
                    + ((prompt.len() - 1) * std::mem::size_of::<i32>()) as u64,
                vec![0; std::mem::size_of::<i32>()],
            );
            let first = generator.prefill_chunk(request, &prompt).unwrap();
            records.push((request, vec![first], (-1, -1)));
            active.push(index);
        }
    }
    for index in active {
        let (request, _, position) = &mut records[index];
        *position = generator.committed_positions(*request).unwrap();
        generator.release(*request).unwrap();
    }
    records
}

#[test]
fn batched_generator_routes_each_requests_input_token_and_payload() {
    for peer in [false, true] {
        for pipeline in [false, true] {
            mock::reset();
            let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
            let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
            let mut generator = batched_test_generator(&ctx0, &ctx1, peer, false);
            generator.set_pipeline_decode(pipeline);
            let requests: Vec<_> = (0..4).map(|_| generator.admit().unwrap()).collect();
            for &request in &requests {
                generator.prefill_chunk(request, &[1, 2, 3]).unwrap();
            }
            let input_tokens = [1_i64, 3, 5, 7];
            let embedding = embedding_table();
            let expected_embeddings: Vec<Vec<u8>> = input_tokens
                .iter()
                .map(|&token| {
                    let row = token as usize * HIDDEN_SIZE * 2;
                    embedding[row..row + HIDDEN_SIZE * 2].repeat(HC_STREAMS)
                })
                .collect();
            let payload_rows: Vec<Vec<u8>> = (0..requests.len())
                .map(|request| {
                    (0..HC_WIDTH)
                        .flat_map(|column| {
                            ((request + 1) as u16 * 1000 + column as u16 % 997).to_le_bytes()
                        })
                        .collect()
                })
                .collect();
            mock::enable_upload_contents();
            mock::clear_uploads();
            if !peer {
                if pipeline {
                    for group in payload_rows.chunks(2) {
                        mock::queue_download_contents(
                            generator.rank0_executor().scratch.streams_a.address(),
                            group.concat(),
                        );
                    }
                } else {
                    mock::queue_download_contents(
                        generator.rank0_executor().scratch.streams_a.address(),
                        payload_rows.concat(),
                    );
                }
            }
            queue_batched_argmax(&generator, &[41, 42, 43, 44], pipeline);
            let inputs: Vec<_> = requests
                .iter()
                .zip(input_tokens)
                .map(|(&request, token)| (request, token))
                .collect();
            assert_eq!(
                generator.decode_step(&inputs).unwrap(),
                [41, 42, 43, 44],
                "peer={peer} pipeline={pipeline}"
            );

            let uploads = mock::uploads();
            let contents = mock::upload_contents();
            assert_eq!(uploads.len(), contents.len());
            let input_rows = |executor: &Layer0Executor<'_>| {
                let destination = executor.scratch.inputs.address();
                let mut rows = Vec::new();
                for (upload, bytes) in uploads.iter().zip(&contents) {
                    if upload.destination == destination {
                        assert_eq!(upload.bytes % (HC_WIDTH * 2), 0);
                        rows.extend(bytes.chunks(HC_WIDTH * 2).map(<[u8]>::to_vec));
                    }
                }
                rows
            };
            assert_eq!(
                input_rows(generator.rank0_executor()),
                expected_embeddings,
                "rank-0 token embedding rows: peer={peer} pipeline={pipeline}"
            );
            let rank1_inputs = input_rows(generator.rank1_executor());
            if peer {
                assert!(rank1_inputs.is_empty());
            } else {
                let first_values = |rows: &[Vec<u8>]| {
                    rows.iter()
                        .map(|row| u16::from_le_bytes([row[0], row[1]]))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    first_values(&rank1_inputs),
                    first_values(&payload_rows),
                    "rank-1 payload row identities: pipeline={pipeline}"
                );
                assert_eq!(
                    rank1_inputs, payload_rows,
                    "rank-1 payload rows: pipeline={pipeline}"
                );
            }
            let metadata = |executor: &Layer0Executor<'_>, request_slots: bool| {
                let destination = if request_slots {
                    executor.qsa.as_ref().unwrap().request_slot.address()
                } else {
                    executor.scratch.token_request.address()
                };
                uploads
                    .iter()
                    .zip(&contents)
                    .filter(|(upload, _)| upload.destination == destination)
                    .flat_map(|(_, bytes)| {
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|bytes| i32::from_le_bytes(*bytes))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let expected_slots: Vec<i32> = requests
                .iter()
                .map(|request| request.rank0.slot_index() as i32)
                .collect();
            let expected_row_requests = if pipeline {
                vec![0, 1, 0, 1]
            } else {
                (0..requests.len() as i32).collect()
            };
            for executor in [generator.rank0_executor(), generator.rank1_executor()] {
                assert_eq!(
                    metadata(executor, true),
                    expected_slots,
                    "request slots: peer={peer} pipeline={pipeline}"
                );
                assert_eq!(
                    metadata(executor, false),
                    expected_row_requests,
                    "row-to-request mapping: peer={peer} pipeline={pipeline}"
                );
            }
            for (request, token) in requests.iter().zip(input_tokens) {
                assert_eq!(
                    generator.rank0_executor().slots[request.rank0.slot_index()].step_tokens[0],
                    token,
                    "rank-0 staged token: peer={peer} pipeline={pipeline}"
                );
                assert_eq!(
                    generator.rank1_executor().slots[request.rank1.slot_index()].step_tokens[0],
                    token,
                    "rank-1 staged token: peer={peer} pipeline={pipeline}"
                );
            }
            for request in requests {
                generator.release(request).unwrap();
            }
        }
    }
}

#[test]
fn batched_generator_pipeline_matches_unpipelined_with_joins_and_leaves() {
    for peer in [false, true] {
        for requests in 2..=6 {
            let run = |pipeline| {
                mock::reset();
                let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
                let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
                let mut generator = batched_test_generator(&ctx0, &ctx1, peer, false);
                batched_dynamic_run(&mut generator, requests, pipeline)
            };
            let expected = run(false);
            let actual = run(true);
            assert_eq!(actual, expected, "peer={peer} requests={requests}");
        }
    }
}

#[test]
fn batched_generator_downloads_argmax_once_and_commits_without_uploads() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator(&ctx0, &ctx1, false, false);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk(request, &[1, 2, 3]).unwrap();
    }
    mock::clear_uploads();
    mock::clear_calls();
    queue_batched_argmax(&generator, &[41, 42], false);
    assert_eq!(generator.decode_step(&[(a, 0), (b, 0)]).unwrap(), [41, 42]);
    assert_eq!(
        mock::downloads()
            .iter()
            .filter(|&&bytes| bytes == 2 * std::mem::size_of::<i32>())
            .count(),
        1,
        "one contiguous two-row argmax download"
    );
    assert!(
        !mock::downloads().contains(&std::mem::size_of::<i32>()),
        "no per-request argmax downloads"
    );
    assert!(
        mock::uploads()
            .iter()
            .all(|upload| upload.bytes != MAX_REQUESTS * std::mem::size_of::<i64>()),
        "commits upload no positions"
    );
    assert_eq!(generator.committed_positions(a).unwrap(), (3, 3));
    assert_eq!(generator.committed_positions(b).unwrap(), (3, 3));
    generator.release(a).unwrap();
    generator.release(b).unwrap();
}

#[test]
fn batched_generator_pipelined_peer_payload_reuse_waits_for_first_group_copy() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator(&ctx0, &ctx1, true, false);
    generator.set_pipeline_decode(true);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk(request, &[1, 2, 3]).unwrap();
    }
    queue_batched_argmax(&generator, &[51, 52], true);
    mock::clear_peer_copies();
    let stream_start = mock::stream_log().len();
    assert_eq!(generator.decode_step(&[(a, 0), (b, 0)]).unwrap(), [51, 52]);
    let copies = mock::peer_copies();
    assert_eq!(copies.len(), 2, "one contiguous payload copy per group");
    assert!(copies.iter().all(|copy| copy.bytes == HC_WIDTH * 2));
    assert_eq!(copies[0].source, copies[1].source);
    assert_eq!(copies[0].destination, copies[1].destination);
    let waits = mock::stream_waits();
    assert_eq!(
        waits.len(),
        1,
        "rank 0 waits before reusing group A's payload"
    );
    use mock::StreamOp;
    let full_log = mock::stream_log();
    let log = &full_log[stream_start..];
    let copy_positions: Vec<usize> = log
        .iter()
        .enumerate()
        .filter_map(|(index, op)| matches!(op, StreamOp::PeerCopy { .. }).then_some(index))
        .collect();
    assert_eq!(copy_positions.len(), 2);
    let (copy_stream, record_at, event) = log[copy_positions[0]..]
        .iter()
        .enumerate()
        .find_map(|(offset, op)| match op {
            StreamOp::Record { stream, event } => {
                Some((*stream, copy_positions[0] + offset, *event))
            }
            _ => None,
        })
        .expect("group A copy has a completion event");
    let (wait_at, wait_stream) = log[record_at..]
        .iter()
        .enumerate()
        .find_map(|(offset, op)| match op {
            StreamOp::Wait {
                stream,
                event: waited,
            } if *waited == event => Some((record_at + offset, *stream)),
            _ => None,
        })
        .expect("rank 0 waits on group A's completion event");
    assert_ne!(wait_stream, copy_stream);
    assert!(copy_positions[0] < record_at && record_at < wait_at);
    assert!(wait_at < copy_positions[1]);
    assert!(log[wait_at..copy_positions[1]].iter().any(|op| {
        *op == StreamOp::Launch {
            stream: wait_stream,
        }
    }));
    assert_eq!(generator.committed_positions(a).unwrap(), (3, 3));
    assert_eq!(generator.committed_positions(b).unwrap(), (3, 3));
    generator.release(a).unwrap();
    generator.release(b).unwrap();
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
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
fn batched_mtp_verify_routes_each_requests_verify_rows() {
    for peer in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, false, true);
        let requests: Vec<_> = (0..2).map(|_| generator.admit().unwrap()).collect();
        for &request in &requests {
            generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
        }
        // Distinct verify rows per request: [current, drafts...].
        let rows_a: Vec<i64> = vec![7, 1, 2, 3, 4];
        let rows_b: Vec<i64> = vec![6, 5, 4, 3, 2];
        let payload_rows: Vec<Vec<u8>> = (0..2)
            .map(|request| {
                (0..5 * HC_WIDTH)
                    .flat_map(|column| {
                        ((request + 1) as u16 * 1000 + (column % 997) as u16).to_le_bytes()
                    })
                    .collect()
            })
            .collect();
        mock::enable_upload_contents();
        mock::clear_uploads();
        mock::clear_peer_copies();
        if !peer {
            mock::queue_download_contents(
                generator.rank0_executor().scratch.streams_a.address(),
                payload_rows.concat(),
            );
        }
        // A accepts all 4 drafts, B accepts none.
        queue_verify_argmax(&generator, &[1, 2, 3, 4, 5, 0, 0, 0, 0, 0]);
        let outcomes = generator
            .verify_step(&[
                (requests[0], rows_a[0], &[1, 2, 3, 4]),
                (requests[1], rows_b[0], &[5, 4, 3, 2]),
            ])
            .unwrap();
        assert_eq!(outcomes[0].accepted.count, 4, "peer={peer}");
        assert_eq!(outcomes[1].accepted.count, 0, "peer={peer}");
        let payload_bytes = 2 * 5 * HC_WIDTH * 2;
        let expected_downloads = if peer {
            vec![10 * std::mem::size_of::<i32>()]
        } else {
            vec![payload_bytes, 10 * std::mem::size_of::<i32>()]
        };
        assert_eq!(
            mock::downloads(),
            expected_downloads,
            "rank 0's host payload and one argmax; the multi rows stay on device: peer={peer}"
        );
        // Each slot staged its own [current, drafts...] rows on both
        // ranks: a cross-request token/draft swap fails here.
        for (request, rows) in requests.iter().zip([&rows_a, &rows_b]) {
            assert_eq!(
                &generator.rank0_executor().slots[request.rank0.slot_index()].step_tokens[..5],
                rows.as_slice(),
                "rank-0 staged rows: peer={peer}"
            );
            assert_eq!(
                &generator.rank1_executor().slots[request.rank1.slot_index()].step_tokens[..5],
                rows.as_slice(),
                "rank-1 staged rows: peer={peer}"
            );
        }
        let uploads = mock::uploads();
        let contents = mock::upload_contents();
        let token_rows = |executor: &Layer0Executor<'_>| {
            let destination = executor.scratch.token_request.address();
            uploads
                .iter()
                .zip(&contents)
                .filter(|(upload, _)| upload.destination == destination)
                .flat_map(|(_, bytes)| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| i32::from_le_bytes(*bytes))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        for executor in [generator.rank0_executor(), generator.rank1_executor()] {
            assert_eq!(
                token_rows(executor),
                [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                "row-to-request mapping: peer={peer}"
            );
        }
        if peer {
            let copies = mock::peer_copies();
            assert_eq!(copies.len(), 2);
            assert!(copies.iter().all(|copy| copy.bytes == 5 * HC_WIDTH * 2));
            assert_eq!(
                copies[1].destination - copies[0].destination,
                (5 * HC_WIDTH * 2) as u64,
                "second request lands at compact row 5"
            );
        } else {
            let destination = generator.rank1_executor().scratch.inputs.address();
            let mut rows = Vec::new();
            for (upload, bytes) in uploads.iter().zip(&contents) {
                if upload.destination == destination {
                    rows.extend(bytes.chunks(HC_WIDTH * 2).map(<[u8]>::to_vec));
                }
            }
            let expected: Vec<Vec<u8>> = payload_rows
                .iter()
                .flat_map(|payload| payload.chunks(HC_WIDTH * 2).map(<[u8]>::to_vec))
                .collect();
            assert_eq!(rows, expected, "rank-1 payload rows in request order");
        }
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
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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

#[test]
fn batched_mtp_verify_graph_buckets_split_by_shape() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, false, true, true);
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    for request in [a, b] {
        generator.prefill_chunk_mtp(request, &[1, 2, 3]).unwrap();
    }
    for _ in 0..2 {
        generator.decode_step(&[(a, 0), (b, 0)]).unwrap();
    }
    let buckets_decode = (
        generator.rank0_executor().graph_bucket_count(),
        generator.rank1_executor().graph_bucket_count(),
    );
    let zeros = [0, 0, 0, 0];
    for _ in 0..2 {
        generator
            .verify_step(&[(a, 0, &zeros), (b, 0, &zeros)])
            .unwrap();
    }
    // The uniform (batch 2, 5 rows) verify shape captures its own
    // buckets on both ranks instead of replaying the decode graph.
    assert!(generator.rank0_executor().graph_bucket_count() > buckets_decode.0);
    assert!(generator.rank1_executor().graph_bucket_count() > buckets_decode.1);
    generator.release(a).unwrap();
    generator.release(b).unwrap();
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
    let mut executor = load_range(ctx, &package, &directory, &options).unwrap();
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

#[test]
fn batched_mtp_drafter_error_resolves_pending_steps() {
    use super::mtp::{DraftBatchInput, TargetMulti};
    let ctx = context();
    let mut drafter = batched_test_drafter(&ctx);
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    drafter.absorb(a, &[1], &multi(1)).unwrap();
    drafter.absorb(b, &[2], &multi(1)).unwrap();
    mock::fail_once_with(Operation::CopyDeviceToHost, 700);
    assert!(
        drafter
            .draft_batched(
                &[
                    DraftBatchInput {
                        request: a,
                        next_token_ids: &[3],
                        target_multi: TargetMulti::Host(&multi(1)),
                    },
                    DraftBatchInput {
                        request: b,
                        next_token_ids: &[4],
                        target_multi: TargetMulti::Host(&multi(1)),
                    },
                ],
                2,
            )
            .is_err()
    );
    // No pending step survives: both slots release, and the drafter
    // keeps working on a fresh slot.
    drafter.release(a).unwrap();
    drafter.release(b).unwrap();
    let c = drafter.admit().unwrap();
    drafter.absorb(c, &[1, 2], &multi(2)).unwrap();
    assert_eq!(drafter.base_position(c), 1);
    drafter.release(c).unwrap();
}

/// The whole Unit III stack on the mock: `BatchedMtpBackend` over the
/// real batched generator + batched drafter — chunked prefill absorb,
/// one flattened verify round with per-request accepts, acceptance
/// stats, and an injected failure leaving all three executors'
/// slots releasable.
#[test]
fn batched_mtp_backend_runs_prefill_verify_and_draft_across_slots() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    let a = backend.admit().unwrap();
    let b = backend.admit().unwrap();
    let mut currents = Vec::new();
    let mut all_drafts = Vec::new();
    for slot in [a, b] {
        backend
            .prefill_chunk_mtp(slot, &[1, 2], Some(3), false)
            .unwrap();
        let (next, drafts) = backend.prefill_chunk_mtp(slot, &[3], None, true).unwrap();
        assert_eq!(drafts.len(), 4, "last prefill chunk drafts the first round");
        currents.push(i64::from(next));
        all_drafts.push(drafts);
        assert_eq!(backend.drafter().base_position(slot.drafter), 2);
        assert_eq!(
            backend
                .generator()
                .committed_positions(slot.target)
                .unwrap(),
            (2, 2)
        );
    }
    // A accepts all 4 (mock drafts are 0), B accepts 2 then bonus 5.
    queue_verify_argmax(backend.generator(), &[0, 0, 0, 0, 0, 0, 0, 5, 0, 0]);
    let outcomes = backend
        .mtp_round(
            &[
                (a, currents[0], all_drafts[0].clone()),
                (b, currents[1], all_drafts[1].clone()),
            ],
            &[],
        )
        .unwrap();
    assert_eq!(outcomes[0].accepted, 4);
    assert_eq!(outcomes[0].emitted, [0, 0, 0, 0, 0]);
    assert_eq!(outcomes[1].accepted, 2);
    assert_eq!(outcomes[1].emitted, [0, 0, 5]);
    assert!(outcomes.iter().all(|o| o.next_drafts.len() == 4));
    assert_eq!(
        backend.generator().committed_positions(a.target).unwrap(),
        (7, 7)
    );
    assert_eq!(
        backend.generator().committed_positions(b.target).unwrap(),
        (5, 5)
    );
    // Drafter bases advanced by each slot's own accepted + 1 rows.
    assert_eq!(backend.drafter().base_position(a.drafter), 7);
    assert_eq!(backend.drafter().base_position(b.drafter), 5);
    let stats = backend.stats();
    assert_eq!(stats.rounds, 2);
    assert_eq!(stats.accepted_drafts, 6);
    assert_eq!(stats.emitted_tokens, 8);
    assert_eq!(stats.mean_emitted_per_round(), 4.0);

    // An injected failure in the next round leaves no pending step on
    // rank 0, rank 1, or the drafter: both slots release.
    mock::fail_once_with(Operation::CopyDeviceToHost, 700);
    assert!(
        backend
            .mtp_round(
                &[
                    (a, 0, outcomes[0].next_drafts.clone()),
                    (b, 5, outcomes[1].next_drafts.clone()),
                ],
                &[],
            )
            .is_err()
    );
    backend.release(a).unwrap();
    backend.release(b).unwrap();
}

/// One request's full record of a mock backend MTP run (Unit OOO):
/// per round the emitted tokens, accepted count and next drafts,
/// plus all three executors' positions right after that round.
#[derive(Debug, PartialEq)]
struct PipelineRoundRecord {
    emitted: Vec<i32>,
    accepted: usize,
    next_drafts: Vec<i32>,
    target: (i64, i64),
    drafter_base: i64,
    drafter_committed: i64,
}

/// Drives `n` requests through 3 MTP rounds on the real backend
/// (mock CUDA), unpipelined or pipelined. Drafts are a distinct
/// rotation per (request, round); queued rank-1 argmax rows plan
/// accepted counts `(i + r) % 5`, so one round mixes 0..=4 accepts.
/// Groups are admit order (smaller group first): group 0 is the
/// even indices, group 1 the odd ones.
fn backend_mtp_pipeline_run(
    peer: bool,
    pipelined: bool,
    n: usize,
) -> Vec<Vec<PipelineRoundRecord>> {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, peer, false, true);
    let drafter = batched_test_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    backend.set_pipeline_mtp(pipelined).unwrap();
    let slots: Vec<_> = (0..n).map(|_| backend.admit().unwrap()).collect();
    for slot in &slots {
        backend
            .prefill_chunk_mtp(*slot, &[1, 2], Some(3), false)
            .unwrap();
        backend.prefill_chunk_mtp(*slot, &[3], None, true).unwrap();
    }
    let drafts_of =
        |i: usize, r: usize| -> Vec<i32> { (0..4).map(|j| ((i + r + j) % 8) as i32).collect() };
    let planned = |i: usize, r: usize| (i + r) % 5;
    let argmax_rows = |i: usize, r: usize| -> Vec<i32> {
        let drafts = drafts_of(i, r);
        let accept = planned(i, r);
        let mut rows = vec![0; 5];
        rows[..accept].copy_from_slice(&drafts[..accept]);
        rows[accept] = if accept < 4 {
            (drafts[accept] + 1) % 8
        } else {
            (drafts[3] + 3) % 8
        };
        rows
    };
    let queue_group_argmax = |backend: &BatchedMtpBackend, members: &[usize], rounds: &[usize]| {
        let rows: Vec<i32> = members
            .iter()
            .flat_map(|&i| argmax_rows(i, rounds[i]))
            .collect();
        queue_verify_argmax(backend.generator(), &rows);
    };
    let rounds_total = 3;
    let mut records: Vec<Vec<PipelineRoundRecord>> = (0..n).map(|_| Vec::new()).collect();
    let mut current = vec![0_i64; n];
    let mut round = vec![0_usize; n];
    // Mirrors the backend's staging: which group (by index parity)
    // is staged, if any.
    let mut staged: Option<usize> = None;
    let mut guard = 0;
    while round.iter().any(|&r| r < rounds_total) {
        guard += 1;
        assert!(guard < 60, "pipeline run must make progress");
        let active: Vec<usize> = (0..n).filter(|&i| round[i] < rounds_total).collect();
        let inputs: Vec<_> = active
            .iter()
            .map(|&i| (slots[i], current[i], drafts_of(i, round[i])))
            .collect();
        let outcomes = if pipelined {
            if let Some(group) = staged {
                let members: Vec<usize> =
                    active.iter().copied().filter(|i| i % 2 == group).collect();
                queue_group_argmax(&backend, &members, &round);
            }
            let outcomes = backend.mtp_round_pipelined(&inputs, &[]).unwrap();
            let other = active.iter().any(|i| i % 2 != staged.unwrap_or(2));
            staged = match staged {
                None => Some(if active.iter().any(|i| i % 2 == 0) {
                    0
                } else {
                    1
                }),
                Some(group) if other => Some(1 - group),
                _ => None,
            };
            outcomes
        } else {
            queue_group_argmax(&backend, &active, &round);
            slots_rounds_zip(&active, backend.mtp_round(&inputs, &[]).unwrap(), &slots)
        };
        for (slot, outcome) in outcomes {
            let i = slots.iter().position(|s| *s == slot).expect("own slot");
            assert_eq!(outcome.accepted, planned(i, round[i]), "request {i}");
            current[i] = i64::from(*outcome.emitted.last().expect("emitted"));
            records[i].push(PipelineRoundRecord {
                emitted: outcome.emitted,
                accepted: outcome.accepted,
                next_drafts: outcome.next_drafts,
                target: backend
                    .generator()
                    .committed_positions(slot.target)
                    .unwrap(),
                drafter_base: backend.drafter().base_position(slot.drafter),
                drafter_committed: backend.drafter().committed_position(slot.drafter).unwrap(),
            });
            round[i] += 1;
        }
    }
    assert!(!backend.mtp_pipeline_pending());
    // Independent position oracle: prompt length 3 (position 2),
    // each round commits accepted + 1 on both target ranks and the
    // drafter base; the drafter then holds 3 chained draft rows.
    for (i, slot) in slots.iter().enumerate() {
        let advanced: i64 = (0..rounds_total).map(|r| planned(i, r) as i64 + 1).sum();
        assert_eq!(records[i].len(), rounds_total);
        assert_eq!(
            records[i][rounds_total - 1].target,
            (2 + advanced, 2 + advanced)
        );
        assert_eq!(records[i][rounds_total - 1].drafter_base, 2 + advanced);
        assert_eq!(
            records[i][rounds_total - 1].drafter_committed,
            2 + advanced + 3
        );
        backend.release(*slot).unwrap();
    }
    let stats = backend.stats();
    assert_eq!(stats.rounds as usize, n * rounds_total);
    records
}

fn slots_rounds_zip(
    active: &[usize],
    outcomes: Vec<crate::serve::engine::MtpRoundOutcome>,
    slots: &[crate::serve::engine::BatchedMtpSlot],
) -> Vec<(
    crate::serve::engine::BatchedMtpSlot,
    crate::serve::engine::MtpRoundOutcome,
)> {
    active.iter().map(|&i| slots[i]).zip(outcomes).collect()
}

#[test]
fn batched_mtp_pipeline_matches_unpipelined_per_request() {
    for n in 2..=6 {
        let expected = backend_mtp_pipeline_run(false, false, n);
        for peer in [false, true] {
            let pipelined = backend_mtp_pipeline_run(peer, true, n);
            assert_eq!(pipelined, expected, "n={n} peer={peer}");
        }
    }
}

/// Builds a pipelined backend with 4 prefilled slots for the routing
/// and error tests. Groups are indices {0, 2} and {1, 3}.
fn pipeline_test_backend(
    peer: bool,
) -> (
    crate::serve::engine::BatchedMtpBackend,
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
fn batched_mtp_pipeline_routes_rows_and_waits_on_peer_payload() {
    use crate::serve::engine::BatchBackend;
    // Distinct verify rows per request: [current, drafts...].
    let currents = [7_i64, 6, 5, 4];
    let drafts: Vec<Vec<i32>> = (0..4)
        .map(|i| (0..4).map(|j| (i + j) % 8).collect())
        .collect();
    for peer in [false, true] {
        let (mut backend, slots) = pipeline_test_backend(peer);
        let inputs: Vec<_> = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| (*slot, currents[i], drafts[i].clone()))
            .collect();
        // Every draft matches its queued argmax row, bonus in row 4.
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
        let payload_of = |i: usize| -> Vec<u8> {
            (0..5 * HC_WIDTH)
                .flat_map(|column| ((i + 1) as u16 * 1000 + (column % 997) as u16).to_le_bytes())
                .collect()
        };
        mock::enable_upload_contents();
        mock::clear_uploads();
        mock::clear_peer_copies();
        mock::clear_launches();
        let stream_start = mock::stream_log().len();
        if !peer {
            mock::queue_download_contents(
                backend
                    .generator()
                    .rank0_executor()
                    .scratch
                    .streams_a
                    .address(),
                [payload_of(0), payload_of(2)].concat(),
            );
        }
        // Call 1 stages group {0, 2} on rank 0 only.
        assert!(
            backend
                .mtp_round_pipelined(&inputs, &[])
                .unwrap()
                .is_empty()
        );
        assert!(backend.mtp_pipeline_pending());
        queue_verify_argmax(backend.generator(), &group_argmax(&[0, 2]));
        if !peer {
            mock::queue_download_contents(
                backend
                    .generator()
                    .rank0_executor()
                    .scratch
                    .streams_a
                    .address(),
                [payload_of(1), payload_of(3)].concat(),
            );
        }
        // Call 2 finishes {0, 2} on device 1 while staging {1, 3}.
        let finished = backend.mtp_round_pipelined(&inputs, &[]).unwrap();
        assert_eq!(finished.len(), 2);
        assert!(finished.iter().all(|(_, outcome)| outcome.accepted == 4));
        queue_verify_argmax(backend.generator(), &group_argmax(&[1, 3]));
        let drained = backend.mtp_pipeline_drain().unwrap();
        assert_eq!(drained.len(), 2);
        assert!(!backend.mtp_pipeline_pending());

        // Each group's drafter absorb read rank 1's verify rows where its
        // group step left them (all four drafts accepted: five rows per
        // request, at compact rows 0 and 5), and no step downloaded a
        // hidden row. Rank 0's host-mode payload is the only download
        // that large.
        let rank1_rows = backend
            .generator()
            .rank1_executor()
            .scratch
            .streams_a
            .address();
        let absorbs: Vec<_> = hidden_norm_launches()
            .into_iter()
            .filter(|launch| launch.arguments[0] == rank1_rows)
            .collect();
        assert_eq!(absorbs.len(), 2, "one absorb per group: peer={peer}");
        for launch in &absorbs {
            assert_eq!(launch.grid, [10, 1, 1], "peer={peer}");
            assert_eq!(launch.arguments[5] & 0xFFFF, 5 << 8, "peer={peer}");
        }
        assert_eq!(
            mock::downloads()
                .iter()
                .filter(|bytes| **bytes >= HC_WIDTH * 2)
                .count(),
            if peer { 0 } else { 2 },
            "peer={peer}"
        );

        // Each slot staged its own verify rows on both ranks.
        for (i, slot) in slots.iter().enumerate() {
            let mut rows = vec![currents[i]];
            rows.extend(drafts[i].iter().map(|id| i64::from(*id)));
            assert_eq!(
                &backend.generator().rank0_executor().slots[slot.target.rank0.slot_index()]
                    .step_tokens[..5],
                rows.as_slice(),
                "rank-0 rows request {i}: peer={peer}"
            );
            assert_eq!(
                &backend.generator().rank1_executor().slots[slot.target.rank1.slot_index()]
                    .step_tokens[..5],
                rows.as_slice(),
                "rank-1 rows request {i}: peer={peer}"
            );
            assert_eq!(
                backend
                    .generator()
                    .committed_positions(slot.target)
                    .unwrap(),
                (7, 7),
                "peer={peer}"
            );
        }
        let uploads = mock::uploads();
        let contents = mock::upload_contents();
        let token_rows = |executor: &Layer0Executor<'_>| {
            let destination = executor.scratch.token_request.address();
            uploads
                .iter()
                .zip(&contents)
                .filter(|(upload, _)| upload.destination == destination)
                .flat_map(|(_, bytes)| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| i32::from_le_bytes(*bytes))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        // Two group steps per rank, each mapping its 10 rows to its
        // own two requests in group order.
        let expected_map = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        assert_eq!(
            token_rows(backend.generator().rank0_executor()),
            expected_map,
            "rank-0 row map: peer={peer}"
        );
        assert_eq!(
            token_rows(backend.generator().rank1_executor()),
            expected_map,
            "rank-1 row map: peer={peer}"
        );
        if peer {
            use mock::StreamOp;
            let copies = mock::peer_copies();
            assert_eq!(copies.len(), 2, "one contiguous copy per finished group");
            assert!(copies.iter().all(|copy| copy.bytes == 10 * HC_WIDTH * 2));
            assert_eq!(copies[0].source, copies[1].source);
            assert_eq!(copies[0].destination, copies[1].destination);
            let full_log = mock::stream_log();
            let log = &full_log[stream_start..];
            let copy_positions: Vec<usize> = log
                .iter()
                .enumerate()
                .filter_map(|(index, op)| matches!(op, StreamOp::PeerCopy { .. }).then_some(index))
                .collect();
            assert_eq!(copy_positions.len(), 2);
            let waits: Vec<usize> = log
                .iter()
                .enumerate()
                .filter_map(|(index, op)| matches!(op, StreamOp::Wait { .. }).then_some(index))
                .collect();
            assert_eq!(
                waits.len(),
                1,
                "rank 0 waits once, before reusing the payload"
            );
            let (copy_stream, record_at, event) = log[copy_positions[0]..]
                .iter()
                .enumerate()
                .find_map(|(offset, op)| match op {
                    StreamOp::Record { stream, event } => {
                        Some((*stream, copy_positions[0] + offset, *event))
                    }
                    _ => None,
                })
                .expect("first group copy has a completion event");
            let StreamOp::Wait {
                stream: wait_stream,
                event: waited,
            } = log[waits[0]]
            else {
                unreachable!()
            };
            assert_eq!(waited, event, "rank 0 waits on the first copy's event");
            assert_ne!(wait_stream, copy_stream);
            assert!(copy_positions[0] < record_at && record_at < waits[0]);
            assert!(waits[0] < copy_positions[1]);
            assert!(
                log[waits[0]..copy_positions[1]].contains(&StreamOp::Launch {
                    stream: wait_stream
                }),
                "rank 0 launches the next group only after the wait"
            );
        } else {
            let destination = backend
                .generator()
                .rank1_executor()
                .scratch
                .inputs
                .address();
            let mut rows = Vec::new();
            for (upload, bytes) in uploads.iter().zip(&contents) {
                if upload.destination == destination {
                    rows.extend(bytes.chunks(HC_WIDTH * 2).map(<[u8]>::to_vec));
                }
            }
            let expected: Vec<Vec<u8>> = [0, 2, 1, 3]
                .iter()
                .flat_map(|&i| {
                    payload_of(i)
                        .chunks(HC_WIDTH * 2)
                        .map(<[u8]>::to_vec)
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(
                rows, expected,
                "rank-1 payload rows arrive per group in order"
            );
        }
        for slot in slots {
            backend.release(slot).unwrap();
        }
    }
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
fn batched_mtp_pipeline_fill_alternates_groups_after_drain() {
    use crate::serve::engine::BatchBackend;
    // A fill after a drain must stage the other group, not group 0
    // again: with drains between fills, always-group-0 starves
    // group 1.
    let (mut backend, slots) = pipeline_test_backend(false);
    let currents = [7_i64, 6, 5, 4];
    let drafts: Vec<Vec<i32>> = (0..4)
        .map(|i| (0..4).map(|j| (i + j) % 8).collect())
        .collect();
    let mut inputs: Vec<_> = slots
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
    // Fill 1 stages group {0, 2}; the drain completes exactly it.
    assert!(
        backend
            .mtp_round_pipelined(&inputs, &[])
            .unwrap()
            .is_empty()
    );
    queue_verify_argmax(backend.generator(), &group_argmax(&[0, 2]));
    let drained = backend.mtp_pipeline_drain().unwrap();
    assert_eq!(
        drained.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
        [slots[0], slots[2]],
        "first fill stages group 0"
    );
    for (slot, outcome) in drained {
        let position = inputs.iter().position(|(s, _, _)| *s == slot).unwrap();
        inputs[position] = (
            slot,
            i64::from(*outcome.emitted.last().expect("round emits")),
            outcome.next_drafts,
        );
    }
    // Fill 2 must stage group {1, 3}.
    assert!(
        backend
            .mtp_round_pipelined(&inputs, &[])
            .unwrap()
            .is_empty()
    );
    queue_verify_argmax(backend.generator(), &group_argmax(&[1, 3]));
    let drained = backend.mtp_pipeline_drain().unwrap();
    assert_eq!(
        drained.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
        [slots[1], slots[3]],
        "the fill after a drain alternates to group 1"
    );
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
        // The backend keeps working: a fresh slot runs a full
        // staged + drained round on all three executors.
        let fresh = backend.admit().unwrap();
        backend
            .prefill_chunk_mtp(fresh, &[1, 2], Some(3), false)
            .unwrap();
        backend.prefill_chunk_mtp(fresh, &[3], None, true).unwrap();
        assert!(
            backend
                .mtp_round_pipelined(&[(fresh, 0, drafts.clone())], &[])
                .unwrap()
                .is_empty()
        );
        queue_verify_argmax(backend.generator(), &[1, 2, 3, 4, 5]);
        let drained = backend.mtp_pipeline_drain().unwrap();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].1.accepted, 4);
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

struct DrafterStaging {
    normed: u64,
    attn_input: u64,
    streams_a: u64,
    head_argmax: u64,
    token_request: u64,
    query_starts: u64,
    norm_hidden_weight: u64,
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

fn hidden_norm_launches() -> Vec<mock::LaunchRecord> {
    mock::launches()
        .into_iter()
        .filter(|launch| launch.name == "mtp_hidden_norm_kernel")
        .collect()
}

/// Asserts one `mtp_hidden_norm` launch: its source buffer, each request's
/// first source row (byte i of the two packed scalars), its flattened row
/// count, and the fixed maps, weight, output and epsilon.
fn assert_hidden_norm_launch(
    launch: &mock::LaunchRecord,
    staging: &DrafterStaging,
    source: u64,
    first_rows: &[u64],
    rows: u32,
) {
    assert_eq!(launch.arguments[0], source, "source buffer");
    assert_eq!(launch.grid, [rows, 1, 1], "one program per row");
    let packed: Vec<u64> = (0..first_rows.len())
        .map(|request| (launch.arguments[5 + request / 8] >> (8 * (request % 8))) & 0xFF)
        .collect();
    assert_eq!(packed, first_rows, "first source row per request");
    assert_eq!(
        launch.arguments[1..5],
        [
            staging.token_request,
            staging.query_starts,
            staging.norm_hidden_weight,
            staging.normed,
        ]
    );
    assert_eq!(launch.arguments[7], u64::from(RMS_EPS.to_bits()));
}

/// A batched drafter over the one-hot glue fixture, plus an independent
/// `MtpGlue` oracle and the executor's staging addresses (captured
/// before the executor moves into the drafter).
fn batched_distinct_drafter(
    ctx: &Context,
) -> (
    super::mtp::BatchedMtpDrafter<'_>,
    super::mtp::MtpGlue,
    DrafterStaging,
) {
    batched_distinct_drafter_with(ctx, false)
}

fn batched_distinct_drafter_with(
    ctx: &Context,
    cuda_graph: bool,
) -> (
    super::mtp::BatchedMtpDrafter<'_>,
    super::mtp::MtpGlue,
    DrafterStaging,
) {
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        cuda_graph,
        ..ple_options(&package, &glue_dir)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let oracle = super::mtp::MtpGlue::from_host(host.clone()).unwrap();
    let shared = donor_lm_head(ctx, &directory);
    let mut executor = load_range(ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let staging = DrafterStaging {
        normed: executor.scratch.normed.address(),
        attn_input: executor.scratch.attn_input.address(),
        streams_a: executor.scratch.streams_a.address(),
        head_argmax: executor.scratch.head_argmax.address(),
        token_request: executor.scratch.token_request.address(),
        query_starts: executor.scratch.query_starts.address(),
        norm_hidden_weight: match executor.tensor(MTP_NORM_HIDDEN).unwrap() {
            TensorBuffer::Bf16(weight) => weight.address(),
            _ => panic!("the hidden norm weight is BF16"),
        },
    };
    let drafter = super::mtp::BatchedMtpDrafter::new(executor, host).unwrap();
    (drafter, oracle, staging)
}

/// Multi rows whose normed form differs per (tag, row): each stream
/// quarter is filled with a tag/row/stream-dependent power of two, so
/// the RMS-norm ratios (not just the scale) differ between rows.
fn distinct_multi(tag: usize, rows: usize) -> Vec<u16> {
    let mut multi = vec![0u16; rows * HC_WIDTH];
    for row in 0..rows {
        for stream in 0..HC_STREAMS {
            let shift = (tag * 3 + row * 5 + stream * 2) % 10;
            let value = e1::f32_to_bf16((1u32 << shift) as f32 * 0.0625);
            multi[(row * HC_STREAMS + stream) * HIDDEN_SIZE
                ..(row * HC_STREAMS + stream + 1) * HIDDEN_SIZE]
                .fill(value);
        }
    }
    multi
}

fn bf16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Every recorded upload to `destination`, in order.
fn staged_uploads(destination: u64) -> Vec<Vec<u8>> {
    let uploads = mock::uploads();
    let contents = mock::upload_contents();
    assert_eq!(uploads.len(), contents.len(), "upload contents enabled");
    uploads
        .iter()
        .zip(&contents)
        .filter(|(upload, _)| upload.destination == destination)
        .map(|(_, bytes)| bytes.clone())
        .collect()
}

/// The bytes one flattened drafter step must stage for host hidden rows:
/// each request's own `prepare` output concatenated in compact (input)
/// order. Returns (normed hidden for `scratch.normed`, normed embed for
/// `attn_input`).
fn expected_glue_step(
    glue: &super::mtp::MtpGlue,
    per_request: &[(&[i64], &[u16])],
) -> (Vec<u8>, Vec<u8>) {
    let (mut hidden, mut embed) = (Vec::new(), Vec::new());
    for &(ids, multi) in per_request {
        let prepared = glue.prepare(ids, multi).unwrap();
        let MtpHidden::HostNormed(normed) = &prepared.hidden else {
            panic!("host rows are normed on the host");
        };
        hidden.extend(bf16_bytes(normed));
        embed.extend(bf16_bytes(&prepared.normed_embed_bf16));
    }
    (hidden, embed)
}

/// The normed embed bytes one flattened drafter step must stage.
fn expected_embed_step(glue: &super::mtp::MtpGlue, per_request: &[&[i64]]) -> Vec<u8> {
    per_request
        .iter()
        .flat_map(|ids| {
            let hidden = vec![0u16; ids.len() * HC_WIDTH];
            bf16_bytes(&glue.prepare(ids, &hidden).unwrap().normed_embed_bf16)
        })
        .collect()
}

/// The drafter's only download is the argmax row of each step.
fn queue_drafter_argmax(staging: &DrafterStaging, argmax: &[i32]) {
    mock::queue_download_contents(
        staging.head_argmax,
        argmax.iter().flat_map(|id| id.to_le_bytes()).collect(),
    );
}

#[test]
fn batched_mtp_drafter_hook_matches_unhooked_and_routes_each_prefix() {
    use super::mtp::{Accepted, DraftNextInput};
    let run = |hooked: bool| {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let (mut drafter, _, staging) = batched_distinct_drafter(&ctx);
        let verify = ctx.allocate::<u16>(8 * HC_WIDTH).unwrap();
        let a = drafter.admit().unwrap();
        let b = drafter.admit().unwrap();
        let accepted_a = Accepted {
            count: 0,
            bonus: 3,
            emitted: vec![3],
        };
        let accepted_b = Accepted {
            count: 1,
            bonus: 4,
            emitted: vec![4, 4],
        };
        let inputs = [
            DraftNextInput {
                request: a,
                accepted: &accepted_a,
                drafts: &[1, 2, 3],
                verify_multi: verify_rows(&ctx, &verify, 0, 4),
            },
            DraftNextInput {
                request: b,
                accepted: &accepted_b,
                drafts: &[4, 5, 6],
                verify_multi: verify_rows(&ctx, &verify, 4, 4),
            },
        ];
        queue_drafter_argmax(&staging, &[1, 0, 4]);
        queue_drafter_argmax(&staging, &[2, 5]);
        queue_drafter_argmax(&staging, &[3, 6]);
        let mut calls = Vec::new();
        let drafts = if hooked {
            drafter
                .draft_next_round_with_hook(&inputs, 3, &mut |request, drafts| {
                    calls.push((request, drafts.to_vec()));
                })
                .unwrap()
        } else {
            drafter.draft_next_round(&inputs, 3).unwrap()
        };
        let positions = [
            (
                drafter.base_position(a),
                drafter.committed_position(a).unwrap(),
            ),
            (
                drafter.base_position(b),
                drafter.committed_position(b).unwrap(),
            ),
        ];
        drafter.release(a).unwrap();
        drafter.release(b).unwrap();
        (drafts, positions, calls)
    };

    let plain = run(false);
    let hooked = run(true);
    assert_eq!(hooked.0, plain.0);
    assert_eq!(hooked.1, plain.1);
    assert_eq!(hooked.0, [[1, 2, 3], [4, 5, 6]]);
    assert!(plain.2.is_empty());
    let requests: Vec<Request> = hooked.2.iter().map(|(request, _)| *request).collect();
    let a = requests[0];
    let b = requests[1];
    assert_eq!(
        hooked.2,
        [
            (a, vec![1]),
            (b, vec![4]),
            (a, vec![1, 2]),
            (b, vec![4, 5]),
            (a, vec![1, 2, 3]),
            (b, vec![4, 5, 6]),
        ]
    );
}

/// A batched decode round keeps hidden rows on device. The absorb after a
/// verify (uneven accepts 0/2/4) norms each request's first count+1 verify
/// rows from rank 1's buffer; every chained position norms each request's
/// own last row from the drafter's previous step. The host uploads only
/// normed embedding rows and downloads only argmax ids.
#[test]
fn batched_mtp_drafter_norms_hidden_rows_on_device() {
    use super::mtp::{Accepted, DraftNextInput};
    let ctx = context();
    let (mut drafter, glue, staging) = batched_distinct_drafter(&ctx);
    let slots: Vec<_> = (0..3).map(|_| drafter.admit().unwrap()).collect();

    // Rank 1's verify rows: six per request (one past the 1+K a real
    // verify leaves), so a one-row window shift stays inside the handle
    // and must be caught by the first-row assertions below.
    let verify = ctx.allocate::<u16>(18 * HC_WIDTH).unwrap();
    let accepted = [
        Accepted {
            count: 0,
            bonus: 5,
            emitted: vec![5],
        },
        Accepted {
            count: 2,
            bonus: 3,
            emitted: vec![6, 7, 3],
        },
        Accepted {
            count: 4,
            bonus: 1,
            emitted: vec![4, 5, 6, 7, 1],
        },
    ];
    let old_drafts: [&[i32]; 3] = [&[1, 2, 3, 4], &[6, 7, 1, 2], &[4, 5, 6, 7]];
    let next_ids: [&[i64]; 3] = [&[5], &[6, 7, 3], &[4, 5, 6, 7, 1]];

    // Absorb argmax rows end each request's block with its first draft;
    // chained positions 2..=4 have distinct argmax per request.
    let chained_argmax: [[i32; 3]; 3] = [[4, 6, 7], [5, 7, 1], [6, 1, 2]];
    mock::enable_upload_contents();
    mock::clear_uploads();
    mock::clear_launches();
    queue_drafter_argmax(&staging, &[2, 3, 4, 5, 6, 7, 1, 2, 3]);
    for argmax in &chained_argmax {
        queue_drafter_argmax(&staging, argmax);
    }
    let inputs: Vec<DraftNextInput<'_>> = slots
        .iter()
        .zip(&accepted)
        .zip(old_drafts)
        .enumerate()
        .map(|(index, ((request, accepted), drafts))| DraftNextInput {
            request: *request,
            accepted,
            drafts,
            verify_multi: verify_rows(&ctx, &verify, index * 6, 6),
        })
        .collect();
    let drafts = drafter.draft_next_round(&inputs, 4).unwrap();
    assert_eq!(drafts, [[2, 4, 5, 6], [5, 6, 7, 1], [3, 7, 1, 2]]);
    // Acceptance bookkeeping: base = old base (-1) + count + 1, and three
    // speculative rows sit past it.
    for (slot, accepted) in slots.iter().zip(&accepted) {
        assert_eq!(drafter.base_position(*slot), accepted.count as i64);
        assert_eq!(
            drafter.committed_position(*slot).unwrap(),
            accepted.count as i64 + 3
        );
    }

    // No hidden row visits the host: each step downloads its argmax ids
    // and nothing else, and uploads no 10,240-wide rows anywhere.
    assert_eq!(mock::downloads(), [9 * 4, 3 * 4, 3 * 4, 3 * 4]);
    assert!(staged_uploads(staging.normed).is_empty());
    for rows in [9, 3] {
        assert!(
            mock::uploads()
                .iter()
                .all(|upload| upload.bytes != rows * HC_WIDTH * 2),
            "a {rows}-row step uploaded hidden rows"
        );
    }

    // The absorb reads rank 1's rows: request i's first count+1 rows
    // start at its own verify row. Each chained step reads the drafter's
    // own previous rows: the last row of each request's absorb block
    // (compact rows 0, 1..=3, 4..=8), then one row per request.
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 4, "absorb + 3 chained steps");
    assert_hidden_norm_launch(&norms[0], &staging, verify.address(), &[0, 6, 12], 9);
    for (launch, first_rows) in norms[1..].iter().zip([[0, 3, 8], [0, 1, 2], [0, 1, 2]]) {
        assert_hidden_norm_launch(launch, &staging, staging.streams_a, &first_rows, 3);
    }

    // The embedding rows are each request's own next ids (accepted
    // drafts, then its bonus), then each request's previous draft.
    let embed_uploads = staged_uploads(staging.attn_input);
    assert_eq!(embed_uploads.len(), 4, "absorb + 3 chained steps");
    assert_eq!(embed_uploads[0], expected_embed_step(&glue, &next_ids));
    for position in 0..3 {
        let tokens: Vec<[i64; 1]> = drafts
            .iter()
            .map(|drafts| [i64::from(drafts[position])])
            .collect();
        let step: Vec<&[i64]> = tokens.iter().map(|token| token.as_slice()).collect();
        assert_eq!(
            embed_uploads[position + 1],
            expected_embed_step(&glue, &step),
            "chained position {} normed embed",
            position + 2
        );
    }
    for slot in slots {
        drafter.release(slot).unwrap();
    }
}

/// CUDA graphs keep replaying drafter steps. The norm launch stays outside
/// the captured step, so one graph serves an absorb reading rank 1's rows
/// and the chained steps reading the drafter's own.
#[test]
fn batched_mtp_drafter_graph_replays_across_hidden_sources() {
    use super::mtp::{Accepted, DraftNextInput};
    let ctx = context();
    let (mut drafter, _, staging) = batched_distinct_drafter_with(&ctx, true);
    let verify = ctx.allocate::<u16>(10 * HC_WIDTH).unwrap();
    let slots: Vec<_> = (0..2).map(|_| drafter.admit().unwrap()).collect();
    // Both requests accept nothing, so the absorb is one row per request:
    // the same graph bucket as every chained step.
    let accepted = Accepted {
        count: 0,
        bonus: 1,
        emitted: vec![1],
    };
    let inputs: Vec<DraftNextInput<'_>> = slots
        .iter()
        .enumerate()
        .map(|(index, request)| DraftNextInput {
            request: *request,
            accepted: &accepted,
            drafts: &[1, 2, 3, 4],
            verify_multi: verify_rows(&ctx, &verify, index * 5, 5),
        })
        .collect();
    mock::clear_launches();
    mock::clear_graph_launches();
    drafter.draft_next_round(&inputs, 4).unwrap();
    assert_eq!(
        mock::graph_launch_count(),
        3,
        "the absorb captures the bucket and the three chained steps replay it"
    );
    let captured = mock::captured_launches();
    assert!(
        captured
            .iter()
            .any(|launch| launch.name == "bf16_gemm_kernel")
    );
    assert!(
        captured
            .iter()
            .all(|launch| launch.name != "mtp_hidden_norm_kernel"),
        "a captured norm would pin one source buffer"
    );
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 4);
    assert_hidden_norm_launch(&norms[0], &staging, verify.address(), &[0, 5], 2);
    for launch in &norms[1..] {
        assert_hidden_norm_launch(launch, &staging, staging.streams_a, &[0, 1], 2);
    }
    for slot in slots {
        drafter.release(slot).unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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

/// Sixteen requests fill both first-row scalars: request i's first source
/// row is byte i, eight requests per scalar.
#[test]
fn batched_mtp_drafter_packs_sixteen_first_rows() {
    use super::mtp::{Accepted, DraftNextInput};
    let ctx = context();
    let (mut drafter, _, staging) = batched_distinct_drafter(&ctx);
    let verify = ctx.allocate::<u16>(MAX_FLAT_ROWS * HC_WIDTH).unwrap();
    let slots: Vec<_> = (0..MAX_REQUESTS)
        .map(|_| drafter.admit().unwrap())
        .collect();
    let accepted = Accepted {
        count: 0,
        bonus: 1,
        emitted: vec![1],
    };
    let inputs: Vec<DraftNextInput<'_>> = slots
        .iter()
        .enumerate()
        .map(|(index, request)| DraftNextInput {
            request: *request,
            accepted: &accepted,
            drafts: &[1, 2, 3, 4],
            verify_multi: verify_rows(&ctx, &verify, index * 5, 5),
        })
        .collect();
    mock::clear_launches();
    drafter.draft_next_round(&inputs, 2).unwrap();
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 2);
    let verify_first: Vec<u64> = (0..16).map(|index| index * 5).collect();
    assert_hidden_norm_launch(&norms[0], &staging, verify.address(), &verify_first, 16);
    let own_first: Vec<u64> = (0..16).collect();
    assert_hidden_norm_launch(&norms[1], &staging, staging.streams_a, &own_first, 16);
    for slot in slots {
        drafter.release(slot).unwrap();
    }
}

/// Hidden rows from another CUDA context, or from two buffers in one
/// batch, are rejected before anything is staged.
#[test]
fn batched_mtp_drafter_rejects_foreign_hidden_rows() {
    use super::mtp::{Accepted, DraftNextInput};
    let ctx = context();
    let (mut drafter, _, _) = batched_distinct_drafter(&ctx);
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

/// Wave Q9: `DeviceMultiRows` staging validation accepts large prefill chunks
/// (`512`, `1024` rows = `MAX_LARGE_STEP_TOKENS`) when `first_row <= u8::MAX`, and
/// rejects `first_row > 255` cleanly before launching any kernel (preventing silent
/// byte truncation).
#[test]
fn device_multi_rows_prefill_accepts_large_chunks_and_rejects_first_row_overflow() {
    use super::mtp::{DraftBatchInput, TargetMulti};
    mock::reset();
    let ctx = context();
    let (glue_dir, records) = mtp_glue_directory_with(true);
    let package = mtp_package(&records);
    let (directory, qsa) = (kernels(), qsa_kernels());
    let options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        max_step_tokens: Some(MAX_LARGE_STEP_TOKENS),
        ..ple_options(&package, &glue_dir)
    };
    let host = options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx, &directory);
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let staging = DrafterStaging {
        normed: executor.scratch.normed.address(),
        attn_input: executor.scratch.attn_input.address(),
        streams_a: executor.scratch.streams_a.address(),
        head_argmax: executor.scratch.head_argmax.address(),
        token_request: executor.scratch.token_request.address(),
        query_starts: executor.scratch.query_starts.address(),
        norm_hidden_weight: match executor.tensor(MTP_NORM_HIDDEN).unwrap() {
            TensorBuffer::Bf16(weight) => weight.address(),
            _ => panic!("the hidden norm weight is BF16"),
        },
    };
    let mut drafter = super::mtp::BatchedMtpDrafter::new(executor, host).unwrap();
    let source = ctx
        .allocate::<u16>(MAX_LARGE_STEP_TOKENS * HC_WIDTH)
        .unwrap();

    // 512-row and 1024-row single-request prefill absorbs with first_row = 0 succeed
    // on device via `mtp_hidden_norm` without uploading host-normed hidden rows.
    for rows in [512usize, MAX_LARGE_STEP_TOKENS] {
        let slot = drafter.admit().unwrap();
        let ids = vec![1i64; rows];
        mock::clear_launches();
        mock::clear_uploads();
        drafter
            .absorb_target(
                slot,
                &ids,
                TargetMulti::Device(verify_rows(&ctx, &source, 0, rows)),
            )
            .unwrap();
        let norms = hidden_norm_launches();
        assert_eq!(norms.len(), 1, "rows={rows}");
        assert_hidden_norm_launch(&norms[0], &staging, source.address(), &[0], rows as u32);
        assert!(
            mock::uploads()
                .iter()
                .all(|upload| upload.destination != staging.normed),
            "device prefill absorb must not upload into scratch.normed: rows={rows}"
        );
        assert_eq!(drafter.base_position(slot), (rows - 1) as i64);
        drafter.release(slot).unwrap();
    }

    // Flattened prefill absorb with `rows = MAX_LARGE_STEP_TOKENS` (1024) and `first_row = 0`
    // also succeeds.
    let slot = drafter.admit().unwrap();
    let ids = vec![1i64; MAX_LARGE_STEP_TOKENS];
    mock::clear_launches();
    drafter
        .absorb_prefill_batched_no_drafts(&[DraftBatchInput {
            request: slot,
            next_token_ids: &ids,
            target_multi: TargetMulti::Device(verify_rows(&ctx, &source, 0, MAX_LARGE_STEP_TOKENS)),
        }])
        .unwrap();
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 1);
    assert_hidden_norm_launch(
        &norms[0],
        &staging,
        source.address(),
        &[0],
        MAX_LARGE_STEP_TOKENS as u32,
    );
    drafter.release(slot).unwrap();

    // Boundary check: `first_row = 255` (`u8::MAX`) is accepted; `first_row = 256` and
    // `first_row = 300` are rejected cleanly before launching any kernel.
    let slot = drafter.admit().unwrap();
    mock::clear_launches();
    drafter
        .absorb_target(
            slot,
            &[1, 2, 3, 4],
            TargetMulti::Device(verify_rows(&ctx, &source, 255, 4)),
        )
        .unwrap();
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 1);
    assert_hidden_norm_launch(&norms[0], &staging, source.address(), &[255], 4);

    for bad_first in [256usize, 300] {
        mock::clear_launches();
        let err = drafter
            .absorb_target(
                slot,
                &[1, 2, 3, 4],
                TargetMulti::Device(verify_rows(&ctx, &source, bad_first, 4)),
            )
            .unwrap_err();
        assert!(
            matches!(err, ExecutorError::InvalidBatch(_)),
            "first_row={bad_first}: {err}"
        );
        assert!(
            mock::launches().is_empty(),
            "rejected first_row={bad_first} must not launch any kernel"
        );
    }
    drafter.release(slot).unwrap();
}

/// Wave Q9: overlapped 2-GPU MTP prefill keeps rank 1's `multi_bf16` on GPU 1 for
/// single-request chunks of any length (`first_row == 0`, including `> 255` rows),
/// and falls back cleanly to host multi rows when a flattened multi-request step has
/// a request with `first_row > u8::MAX`.
#[test]
fn overlapped_prefill_keeps_multi_on_device_for_large_chunk_and_falls_back_on_overflow() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = hybrid_package_through(23, true);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let ple_dir = embedding_directory();
    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            qsa_kernels: Some(qsa.0.clone()),
            max_step_tokens: Some(512),
            ..ple_options(&package0, &ple_dir)
        },
    )
    .unwrap();
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            head_multi: true,
            max_step_tokens: Some(512),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let rank1_streams_a = executor1.scratch.streams_a.address();
    let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
    let probe = generator.peer_access().unwrap();
    generator
        .configure_payload(generate::PpPeerRequest::On, Some(probe))
        .unwrap();
    generator.set_overlap_prefill(true).unwrap();

    let (glue_dir, records) = mtp_glue_directory_with(true);
    let d_package = mtp_package(&records);
    let d_options = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        mtp_head: true,
        external_lm_head: true,
        max_step_tokens: Some(512),
        ..ple_options(&d_package, &glue_dir)
    };
    let host = d_options.host_tensors.clone().expect("glue hosts");
    let shared = donor_lm_head(&ctx1, &directory);
    let mut d_exec = load_range(&ctx1, &d_package, &directory, &d_options).unwrap();
    d_exec.install_shared_lm_head(shared).unwrap();
    let drafter_normed = d_exec.scratch.normed.address();
    let mut drafter = super::mtp::BatchedMtpDrafter::new(d_exec, host).unwrap();

    // Case 1: Single-request 300-token chunk (`> u8::MAX`, `first_row == 0`):
    // rank 1 keeps multi on GPU 1, drafter runs `mtp_hidden_norm` on device.
    let target_a = generator.admit().unwrap();
    let draft_a = drafter.admit().unwrap();
    let prompt_300: Vec<i64> = (0..300).map(|i| (i % 7) + 1).collect();
    generator
        .prefill_overlapped(
            Some(&mut drafter),
            &[generate::PrefillStepInput {
                request: target_a,
                token_ids: &prompt_300,
                absorb: Some(generate::PrefillAbsorb {
                    drafter: draft_a,
                    next_first: None,
                    want_drafts: true,
                }),
                skip_lm_head: false,
            }],
            false,
            2,
        )
        .unwrap();
    mock::clear_launches();
    mock::clear_uploads();
    let downloads_before = mock::downloads().len();
    let outcomes = generator.prefill_drain(Some(&mut drafter), 2).unwrap();
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1.len(), 2);
    assert_eq!(drafter.base_position(draft_a), 299);
    let new_downloads = &mock::downloads()[downloads_before..];
    assert!(
        !new_downloads.contains(&(300 * HC_WIDTH * 2)),
        "rank 1 must not download 300 multi rows: {new_downloads:?}"
    );
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 1);
    assert_eq!(norms[0].arguments[0], rank1_streams_a);
    assert_eq!(norms[0].grid, [300, 1, 1]);
    assert_eq!(norms[0].arguments[5] & 0xFF, 0);
    // Only draft 2's single-row host fallback (row 299 > 255) may touch `drafter.scratch.normed`,
    // never the 300-row prefill absorb.
    assert!(
        mock::uploads()
            .iter()
            .filter(|upload| upload.destination == drafter_normed)
            .all(|upload| upload.bytes == HC_WIDTH * 2),
        "300-row prefill absorb must not upload host-normed hidden rows"
    );
    generator.release(target_a).unwrap();
    drafter.release(draft_a).unwrap();

    // Case 2: Flattened 2-request prefill where request 0 has 260 tokens and request 1 has 4
    // tokens (`first_row = 260 > 255`): falls back cleanly to host multi rows.
    let target_b = generator.admit().unwrap();
    let draft_b = drafter.admit().unwrap();
    let target_c = generator.admit().unwrap();
    let draft_c = drafter.admit().unwrap();
    let prompt_260: Vec<i64> = (0..260).map(|i| (i % 7) + 1).collect();
    let prompt_4 = [1i64, 2, 3, 4];
    generator
        .prefill_overlapped(
            Some(&mut drafter),
            &[
                generate::PrefillStepInput {
                    request: target_b,
                    token_ids: &prompt_260,
                    absorb: Some(generate::PrefillAbsorb {
                        drafter: draft_b,
                        next_first: Some(1),
                        want_drafts: false,
                    }),
                    skip_lm_head: true,
                },
                generate::PrefillStepInput {
                    request: target_c,
                    token_ids: &prompt_4,
                    absorb: Some(generate::PrefillAbsorb {
                        drafter: draft_c,
                        next_first: Some(1),
                        want_drafts: false,
                    }),
                    skip_lm_head: true,
                },
            ],
            true,
            2,
        )
        .unwrap();
    mock::clear_launches();
    mock::clear_uploads();
    let downloads_before = mock::downloads().len();
    let outcomes = generator.prefill_drain(Some(&mut drafter), 2).unwrap();
    assert_eq!(outcomes.len(), 2);
    assert_eq!(drafter.base_position(draft_b), 259);
    assert_eq!(drafter.base_position(draft_c), 3);
    assert!(
        hidden_norm_launches().is_empty(),
        "overflowing flattened prefill must fall back to host hidden norm"
    );
    let new_downloads = &mock::downloads()[downloads_before..];
    assert!(
        new_downloads.contains(&(264 * HC_WIDTH * 2)),
        "host fallback must download flattened multi rows: {new_downloads:?}"
    );
    assert!(
        mock::uploads().iter().any(
            |upload| upload.destination == drafter_normed && upload.bytes == 264 * HC_WIDTH * 2
        ),
        "host fallback must upload host-normed hidden rows into scratch.normed"
    );
    generator.release(target_b).unwrap();
    generator.release(target_c).unwrap();
    drafter.release(draft_b).unwrap();
    drafter.release(draft_c).unwrap();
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

/// Multi-chunk prefill absorb: a non-final chunk's last glue row pairs
/// its last hidden row with the *next chunk's first token*, not the
/// chunk's greedy next token; the final chunk pairs it with the
/// greedy next token.
#[test]
fn batched_mtp_backend_prefill_absorb_uses_next_chunk_first_token() {
    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let (drafter, glue, staging) = batched_distinct_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4).unwrap();
    let slot = backend.admit().unwrap();
    let rank1_argmax = backend
        .generator()
        .rank1_executor()
        .scratch
        .head_argmax
        .address();
    let rank1_streams = backend
        .generator()
        .rank1_executor()
        .scratch
        .streams_a
        .address();

    mock::enable_upload_contents();
    // Chunk [1, 2], next chunk starts at 3; the chunk's greedy next
    // token is queued as 7, so confusing the two changes the embed row.
    let chunk_multi = distinct_multi(40, 2);
    mock::clear_uploads();
    mock::queue_download_contents(
        rank1_argmax,
        [7i32, 7].iter().flat_map(|id| id.to_le_bytes()).collect(),
    );
    mock::queue_download_contents(rank1_streams, bf16_bytes(&chunk_multi));
    let (next, drafts) = backend
        .prefill_chunk_mtp(slot, &[1, 2], Some(3), false)
        .unwrap();
    assert_eq!(next, 7, "queued greedy token reached the backend");
    assert!(drafts.is_empty());
    let (hidden, embed) = expected_glue_step(&glue, &[(&[2, 3], &chunk_multi)]);
    assert_eq!(staged_uploads(staging.normed), [hidden], "chunk 1 hidden");
    assert_eq!(staged_uploads(staging.attn_input), [embed], "chunk 1 embed");

    // Final chunk [3]: greedy next token 6 becomes the absorb id.
    let last_multi = distinct_multi(41, 1);
    mock::clear_uploads();
    mock::clear_launches();
    mock::queue_download_contents(rank1_argmax, 6i32.to_le_bytes().to_vec());
    mock::queue_download_contents(rank1_streams, bf16_bytes(&last_multi));
    let (next, drafts) = backend.prefill_chunk_mtp(slot, &[3], None, true).unwrap();
    assert_eq!(next, 6);
    assert_eq!(drafts.len(), 4);
    let (hidden, embed) = expected_glue_step(&glue, &[(&[6], &last_multi)]);
    // The absorb's rows came from the host; the three chained steps read
    // the drafter's own previous row on device and upload no hidden rows.
    assert_eq!(
        staged_uploads(staging.normed),
        [hidden],
        "last chunk hidden"
    );
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 3);
    for launch in &norms {
        assert_hidden_norm_launch(launch, &staging, staging.streams_a, &[0], 1);
    }
    assert_eq!(
        staged_uploads(staging.attn_input)[0],
        embed,
        "last chunk embed"
    );
    backend.release(slot).unwrap();
}

fn prefill_slot_state(
    generator: &generate::BatchedGenerator<'_, '_>,
    request: generate::BatchedRequest,
) -> ((i64, i64), [i64; 2], [i64; 2]) {
    (
        generator.committed_positions(request).unwrap(),
        generator
            .rank0_executor()
            .ngram_context(request.rank0)
            .unwrap(),
        generator
            .rank1_executor()
            .ngram_context(request.rank1)
            .unwrap(),
    )
}

#[test]
fn batched_generator_prefill_chunks_match_sequential_per_request() {
    let prompts: Vec<Vec<i64>> = vec![
        (0..7).map(|index| index + 1).collect(),
        (0..3).map(|index| (index * 2) % 7 + 1).collect(),
        (0..12).map(|index| (index * 3) % 7 + 1).collect(),
    ];
    for peer in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut solo = batched_test_generator_opts(&ctx0, &ctx1, peer, true, false);
        let mut expected = Vec::new();
        for prompt in &prompts {
            let request = solo.admit().unwrap();
            let mut next = 0;
            for chunk in prompt.chunks(5) {
                next = solo.prefill_chunk(request, chunk).unwrap();
            }
            expected.push((next, prefill_slot_state(&solo, request)));
            solo.release(request).unwrap();
        }
        drop(solo);
        drop(ctx1);
        drop(ctx0);

        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, true, false);
        let requests: Vec<_> = (0..prompts.len())
            .map(|_| generator.admit().unwrap())
            .collect();
        let mut prefilled = vec![0usize; prompts.len()];
        let mut next = vec![0i32; prompts.len()];
        let mut first_batch = true;
        while prefilled
            .iter()
            .zip(&prompts)
            .any(|(done, prompt)| *done < prompt.len())
        {
            let mut rows = 0usize;
            let mut packed = Vec::new();
            let mut packed_indices = Vec::new();
            for (index, prompt) in prompts.iter().enumerate() {
                if prefilled[index] == prompt.len() || rows == MAX_STEP_TOKENS {
                    continue;
                }
                let start = prefilled[index];
                let end = (start + 5)
                    .min(prompt.len())
                    .min(start + MAX_STEP_TOKENS - rows);
                rows += end - start;
                packed.push((requests[index], &prompt[start..end]));
                packed_indices.push(index);
            }
            if first_batch {
                assert_eq!(
                    packed.iter().map(|(_, ids)| ids.len()).collect::<Vec<_>>(),
                    [5, 3, 5],
                    "mixed lengths share the first flattened step"
                );
                first_batch = false;
            }
            let tokens = generator.prefill_chunks(&packed).unwrap();
            for (index, token) in packed_indices.into_iter().zip(tokens) {
                prefilled[index] += packed
                    .iter()
                    .find(|(request, _)| *request == requests[index])
                    .map(|(_, ids)| ids.len())
                    .unwrap();
                next[index] = token;
            }
        }
        for (index, request) in requests.iter().enumerate() {
            assert_eq!(
                (next[index], prefill_slot_state(&generator, *request)),
                expected[index],
                "request {index} state differs from solo prefill: peer={peer}"
            );
            generator.release(*request).unwrap();
        }
        let launches = mock::launches();
        assert!(launches.iter().any(|launch| {
            launch.name == "ple_final_history_kernel" && launch.grid == [3, 20, 1]
        }));
        assert!(
            launches
                .iter()
                .all(|launch| launch.name != "gdn_conv_history_kernel"),
            "even short chunks in an explicit prefill step are final-state-only"
        );
        assert_eq!(generator.rank0_executor().graph_bucket_count(), 0);
        assert_eq!(generator.rank1_executor().graph_bucket_count(), 0);
    }
}

#[test]
fn batched_generator_prefill_routes_rows_payload_and_next_tokens() {
    for peer in [false, true] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, true, false);
        let a = generator.admit().unwrap();
        let b = generator.admit().unwrap();
        let ids_a = [1_i64, 3];
        let ids_b = [3_i64, 5, 7];
        let payloads = [
            (0..2 * HC_WIDTH)
                .map(|index| 1000 + index as u16 % 997)
                .collect::<Vec<_>>(),
            (0..3 * HC_WIDTH)
                .map(|index| 5000 + index as u16 % 991)
                .collect::<Vec<_>>(),
        ];
        mock::enable_upload_contents();
        mock::clear_uploads();
        mock::clear_launches();
        mock::clear_peer_copies();
        if !peer {
            mock::queue_download_contents(
                generator.rank0_executor().scratch.streams_a.address(),
                bf16_bytes(&payloads.concat()),
            );
        }
        mock::queue_download_contents(
            generator.rank1_executor().scratch.head_argmax.address(),
            [0i32, 11, 0, 0, 22]
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect(),
        );
        let next = generator
            .prefill_chunks(&[(a, &ids_a), (b, &ids_b)])
            .unwrap();
        assert_eq!(next, [11, 22], "peer={peer}");
        assert_eq!(generator.committed_positions(a).unwrap(), (1, 1));
        assert_eq!(generator.committed_positions(b).unwrap(), (2, 2));
        for (request, ids) in [(a, ids_a.as_slice()), (b, ids_b.as_slice())] {
            assert_eq!(
                &generator.rank0_executor().slots[request.rank0.slot_index()].step_tokens
                    [..ids.len()],
                ids
            );
            assert_eq!(
                &generator.rank1_executor().slots[request.rank1.slot_index()].step_tokens
                    [..ids.len()],
                ids
            );
        }
        let i32_uploads = |destination: u64| {
            staged_uploads(destination)
                .into_iter()
                .flat_map(|bytes| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| i32::from_le_bytes(*bytes))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        for executor in [generator.rank0_executor(), generator.rank1_executor()] {
            assert_eq!(
                i32_uploads(executor.scratch.token_request.address()),
                [0, 0, 1, 1, 1]
            );
            assert_eq!(
                i32_uploads(executor.scratch.query_starts.address()),
                [0, 2, 5]
            );
            assert_eq!(
                i32_uploads(executor.qsa.as_ref().unwrap().positions.address()),
                [0, 1, 0, 1, 2]
            );
        }
        let embedding = embedding_table();
        let expected_embeddings: Vec<Vec<u8>> = ids_a
            .iter()
            .chain(&ids_b)
            .map(|&token| {
                let row = token as usize * HIDDEN_SIZE * 2;
                embedding[row..row + HIDDEN_SIZE * 2].repeat(HC_STREAMS)
            })
            .collect();
        let input_rows = |executor: &Layer0Executor<'_>| {
            staged_uploads(executor.scratch.inputs.address())
                .into_iter()
                .flat_map(|bytes| {
                    bytes
                        .chunks(HC_WIDTH * 2)
                        .map(<[u8]>::to_vec)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(input_rows(generator.rank0_executor()), expected_embeddings);
        if peer {
            let copies = mock::peer_copies();
            assert_eq!(copies.len(), 2);
            assert_eq!(copies[0].bytes, 2 * HC_WIDTH * 2);
            assert_eq!(copies[1].bytes, 3 * HC_WIDTH * 2);
            assert_eq!(
                copies[1].destination - copies[0].destination,
                (2 * HC_WIDTH * 2) as u64
            );
        } else {
            let expected_payload: Vec<Vec<u8>> = payloads
                .iter()
                .flat_map(|payload| {
                    bf16_bytes(payload)
                        .chunks(HC_WIDTH * 2)
                        .map(<[u8]>::to_vec)
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(input_rows(generator.rank1_executor()), expected_payload);
        }
        let launches = mock::launches();
        assert!(
            launches
                .iter()
                .any(|launch| { launch.name == "lm_argmax_kernel" && launch.grid == [5, 1, 1] })
        );
        assert!(launches.iter().any(|launch| {
            launch.name == "ple_final_history_kernel" && launch.grid == [2, 20, 1]
        }));
        generator.release(a).unwrap();
        generator.release(b).unwrap();
    }
}

#[test]
fn batched_generator_prefill_error_resolves_every_request() {
    for (peer, operation) in [
        (false, Operation::CopyDeviceToHost),
        (true, Operation::CopyPeer),
    ] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator(&ctx0, &ctx1, peer, false);
        let a = generator.admit().unwrap();
        let b = generator.admit().unwrap();
        mock::fail_once_with(operation, 700);
        assert!(
            generator
                .prefill_chunks(&[(a, &[1, 2, 3, 4, 5, 6]), (b, &[2, 3])])
                .is_err(),
            "peer={peer}"
        );
        generator.release(a).unwrap();
        generator.release(b).unwrap();
        let c = generator.admit().unwrap();
        assert_eq!(generator.prefill_chunks(&[(c, &[1, 2])]).unwrap(), [0]);
        generator.release(c).unwrap();
    }
}

#[test]
fn batched_mtp_backend_prefill_chunks_route_absorb_and_drafts() {
    use crate::serve::engine::{BatchBackend, BatchPrefillInput, BatchedMtpBackend};
    mock::reset();
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let generator = batched_test_generator_opts(ctx0, ctx1, false, false, true);
    let (drafter, glue, staging) = batched_distinct_drafter(ctx1);
    let mut backend = BatchedMtpBackend::new(generator, drafter, 2).unwrap();
    let a = backend.admit().unwrap();
    let b = backend.admit().unwrap();
    let target_multi = [distinct_multi(50, 2), distinct_multi(51, 3)];
    let rank1_argmax = backend
        .generator()
        .rank1_executor()
        .scratch
        .head_argmax
        .address();
    let rank1_streams = backend
        .generator()
        .rank1_executor()
        .scratch
        .streams_a
        .address();
    mock::enable_upload_contents();
    mock::clear_uploads();
    mock::clear_launches();
    mock::queue_download_contents(
        rank1_argmax,
        [0i32, 6, 0, 0, 7]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect(),
    );
    mock::queue_download_contents(rank1_streams, bf16_bytes(&target_multi.concat()));
    queue_drafter_argmax(&staging, &[1, 2, 3, 4, 5]);
    queue_drafter_argmax(&staging, &[9]);
    let outcomes = backend
        .prefill_chunks(&[
            BatchPrefillInput {
                slot: a,
                token_ids: &[1, 2],
                next_first: Some(3),
                want_drafts: false,
            },
            BatchPrefillInput {
                slot: b,
                token_ids: &[4, 5, 6],
                next_first: None,
                want_drafts: true,
            },
        ])
        .unwrap();
    assert_eq!(outcomes[0].next_token, 6);
    assert_eq!(outcomes[1].next_token, 7);
    assert!(outcomes[0].drafts.is_empty());
    assert_eq!(outcomes[1].drafts, [5, 9]);
    assert_eq!(
        backend.generator().committed_positions(a.target).unwrap(),
        (1, 1)
    );
    assert_eq!(
        backend.generator().committed_positions(b.target).unwrap(),
        (2, 2)
    );
    assert_eq!(backend.drafter().base_position(a.drafter), 1);
    assert_eq!(backend.drafter().committed_position(a.drafter).unwrap(), 1);
    assert_eq!(backend.drafter().base_position(b.drafter), 2);
    assert_eq!(backend.drafter().committed_position(b.drafter).unwrap(), 3);
    let (hidden, embed) = expected_glue_step(
        &glue,
        &[(&[2, 3], &target_multi[0]), (&[5, 6, 7], &target_multi[1])],
    );
    assert_eq!(
        staged_uploads(staging.normed),
        [hidden],
        "one flattened absorb uses next_first for A and greedy next for B"
    );
    assert_eq!(staged_uploads(staging.attn_input)[0], embed);
    // B alone chains: its hidden row is the last row of its absorb block
    // (compact rows 2..=4), read from the drafter's own device rows.
    assert_eq!(
        staged_uploads(staging.attn_input)[1],
        expected_embed_step(&glue, &[&[5]])
    );
    let norms = hidden_norm_launches();
    assert_eq!(norms.len(), 1);
    assert_hidden_norm_launch(&norms[0], &staging, staging.streams_a, &[4], 1);
    let launches = mock::launches();
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "lm_argmax_kernel" && launch.grid == [5, 1, 1])
            .count(),
        2,
        "target prefill and drafter absorb are each one flattened five-row step"
    );
    backend.release(a).unwrap();
    backend.release(b).unwrap();
}

#[test]
fn batched_mtp_drafter_prefill_error_resolves_every_slot() {
    use super::mtp::{DraftBatchInput, TargetMulti};
    let ctx = context();
    let (mut drafter, _, _) = batched_distinct_drafter(&ctx);
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let multi_a = distinct_multi(60, 6);
    let multi_b = distinct_multi(61, 2);
    mock::fail_once_with(Operation::CopyDeviceToHost, 700);
    assert!(
        drafter
            .absorb_prefill_batched(&[
                DraftBatchInput {
                    request: a,
                    next_token_ids: &[1, 2, 3, 4, 5, 6],
                    target_multi: TargetMulti::Host(&multi_a),
                },
                DraftBatchInput {
                    request: b,
                    next_token_ids: &[6, 7],
                    target_multi: TargetMulti::Host(&multi_b),
                },
            ])
            .is_err()
    );
    drafter.release(a).unwrap();
    drafter.release(b).unwrap();
    let c = drafter.admit().unwrap();
    drafter
        .absorb_prefill_batched(&[DraftBatchInput {
            request: c,
            next_token_ids: &[1, 2],
            target_multi: TargetMulti::Host(&multi_b),
        }])
        .unwrap();
    drafter.release(c).unwrap();
}

#[test]
fn commit_many_packs_sixteen_restores_into_the_launch_scalars() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        pipeline_payload: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let requests: Vec<_> = (0..MAX_REQUESTS)
        .map(|_| executor.acquire().unwrap())
        .collect();
    for &request in &requests {
        executor.initialize_fresh(request).unwrap();
    }
    let batch: Vec<_> = requests.iter().map(|&request| decode(request, 5)).collect();
    executor.step_generation_timed(&batch).unwrap();
    mock::clear_launches();
    // Reverse order puts slot 15 in nibble 0 and slot 0 in bits 60..64.
    let commits: Vec<_> = requests
        .iter()
        .rev()
        .enumerate()
        .map(|(entry, &request)| (request, entry % MAX_TOKENS))
        .collect();
    executor.commit_many(&commits).unwrap();

    let expected: Vec<_> = (0..MAX_REQUESTS)
        .map(|entry| (MAX_REQUESTS - 1 - entry, entry % MAX_TOKENS))
        .collect();
    let launches = restore_launches();
    assert_eq!(launches.len(), 3);
    for (_, _, pairs) in launches {
        assert_eq!(pairs, expected);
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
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
fn cuda_graph_long_context_qsa_replays_with_fixed_score_grid() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let options = ExecutorOptions {
        cuda_graph: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let mut executor = load_range(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    executor.slots[request.slot_index()].position = 2_050;
    let input = decode(request, 1);
    let (_, first) = executor.step_timed(std::slice::from_ref(&input)).unwrap();
    assert!(!first.graph.replay);
    assert!(first.graph.instantiate_seconds.is_some());
    assert!(
        mock::captured_launches().iter().any(|launch| {
            launch.name == "qsa_index_scores_kernel" && launch.grid == [1, 16, 1]
        })
    );
    executor.commit(request, 0).unwrap();
    mock::clear_graph_launches();
    let (_, second) = executor.step_timed(std::slice::from_ref(&input)).unwrap();
    assert!(second.graph.replay);
    assert_eq!(mock::graph_launch_count(), 1);
    assert_eq!(executor.graph_bucket_count(), 1);
    assert_eq!(
        executor.graph_step_counts().get(&1),
        Some(&GraphStepCounts {
            replayed: 1,
            eager: 1,
        })
    );
    executor.commit(request, 0).unwrap();
    executor.release(request).unwrap();
}

#[test]
fn two_rank_long_prefill_commits_final_state_without_snapshot_launches() {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = range_package(23, false);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let executor0 = load_range(
        &ctx0,
        &package0,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            cuda_graph: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let executor1 = load_range(
        &ctx1,
        &package1,
        &directory,
        &ExecutorOptions {
            qsa_kernels: Some(qsa.0.clone()),
            final_head: true,
            cuda_graph: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();

    for (tokens, expected) in [(80usize, 79i64), (7, 86)] {
        mock::clear_launches();
        mock::clear_device_copies();
        let step = generator
            .run_chunk(vec![100; tokens], vec![0; tokens * HC_WIDTH])
            .unwrap();
        assert_eq!(step.next_token, 0);
        assert_eq!(
            generator.committed_positions().unwrap(),
            (expected, expected)
        );
        assert!(!step.rank0.graph.replay && !step.rank1.graph.replay);
        assert_eq!(step.rank0.graph.instantiate_seconds, None);
        assert_eq!(step.rank1.graph.instantiate_seconds, None);
        let launches = mock::launches();
        assert!(
            launches
                .iter()
                .all(|launch| launch.name != "gdn_conv_history_kernel"),
            "prefill must not write per-token GDN history snapshots"
        );
        assert!(
            launches.iter().any(|launch| {
                launch.name == "qsa_qk_norm_rope_cache_kernel"
                    && launch.grid == [tokens as u32, 28, 1]
            }),
            "QSA must process every query row in the chunk"
        );
        assert_eq!(
            launches
                .iter()
                .filter(|launch| launch.name == "qsa_index_ring_write_kernel")
                .count(),
            6,
            "one deferred ring write per QSA layer in the hybrid rank package"
        );
        assert!(launches.iter().any(|launch| {
            launch.name == "lm_argmax_kernel" && launch.grid == [tokens as u32, 1, 1]
        }));
        for executor in [generator.rank0_executor(), generator.rank1_executor()] {
            for pool in executor.states.iter().filter_map(LayerPools::gdn) {
                assert_eq!(
                    pool.recurrent.len(),
                    (1 + MAX_REQUESTS * MAX_TOKENS) * RECURRENT_STATE_ELEMENTS,
                    "prefill must not grow the rollback pool"
                );
                assert!(mock::device_copies().iter().all(|copy| {
                    copy.source != pool.conv_snapshots.address()
                        || copy.destination != pool.conv.address()
                }));
            }
        }
    }
    assert_eq!(generator.rank0_executor().graph_bucket_count(), 0);
    assert_eq!(generator.rank1_executor().graph_bucket_count(), 0);
    assert!(generator.rank0_executor().graph_step_counts().is_empty());
    assert!(generator.rank1_executor().graph_step_counts().is_empty());
    assert!(
        generator
            .run_chunk(vec![100; 81], vec![0; 81 * HC_WIDTH])
            .is_err()
    );
    generator.release().unwrap();
}

/// Exact destinations of one rank's per-layer `save_snapshots` stream
/// copies, for asserting generation steps enqueue none of them.
fn snapshot_stream_destinations(executor: &Layer0Executor<'_>) -> Vec<u64> {
    let base = executor.scratch.output_streams.address();
    (0..executor.layers().len())
        .map(|position| base + (position * MAX_REQUESTS * MAX_TOKENS * HC_WIDTH * 2) as u64)
        .collect()
}

#[test]
fn two_rank_peer_payload_skips_host_staging_and_snapshots() {
    use generate::{PpPayloadMode, PpPeerRequest};

    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = range_package(23, false);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        ..ExecutorOptions::default()
    };
    let options1 = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        head_multi: true,
        ..ExecutorOptions::default()
    };
    let executor0 = load_range(&ctx0, &package0, &directory, &options0).unwrap();
    let executor1 = load_range(&ctx1, &package1, &directory, &options1).unwrap();
    let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
    let probe = generator.peer_access().unwrap();
    assert!(probe.both(), "the mock's two devices peer both ways");
    let (mode, fallback) = generator
        .configure_payload(PpPeerRequest::Auto, Some(probe))
        .unwrap();
    assert_eq!((mode, fallback), (PpPayloadMode::Peer, None));
    generator.set_phase_timing(true);

    let payload_source = generator.rank0_executor().scratch.streams_a.address();
    let inputs_destination = generator.rank1_executor().scratch.inputs.address();
    let snapshot_destinations: Vec<u64> = [
        snapshot_stream_destinations(generator.rank0_executor()),
        snapshot_stream_destinations(generator.rank1_executor()),
    ]
    .concat();

    let mut expected_position = -1;
    for tokens in [5usize, 1] {
        mock::clear_calls();
        mock::clear_launches();
        mock::clear_uploads();
        mock::clear_peer_copies();
        mock::clear_device_copies();
        let step = generator
            .run_chunk(vec![100; tokens], vec![0; tokens * HC_WIDTH])
            .unwrap();
        assert_eq!(step.next_token, 0);
        assert_eq!(step.payload_mode, PpPayloadMode::Peer);
        assert!(step.phases_timed);
        assert!(step.peer_copy_gpu_seconds.is_some());
        // Exactly one peer copy of the whole payload, rank 0 streams_a
        // into rank 1 inputs; no payload download, no payload upload.
        let copies = mock::peer_copies();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].source, payload_source);
        assert_eq!(copies[0].destination, inputs_destination);
        assert_eq!(copies[0].bytes, tokens * HC_WIDTH * 2);
        assert_eq!(
            mock::downloads(),
            [tokens * 4, tokens * HC_WIDTH * 2],
            "rank-1 argmax + multi downloads only (no payload, no duplicate argmax)"
        );
        assert_eq!(
            mock::uploads()
                .iter()
                .filter(|upload| upload.bytes == tokens * HC_WIDTH * 2)
                .count(),
            1,
            "only rank 0's own input upload remains"
        );
        assert!(
            mock::device_copies()
                .iter()
                .all(|copy| !snapshot_destinations.contains(&copy.destination)),
            "generation steps enqueue no save_snapshots copies"
        );
        expected_position += tokens as i64;
        assert_eq!(
            generator.committed_positions().unwrap(),
            (expected_position, expected_position)
        );
    }

    // Commit witness: neither rank waits on its stream.
    let step = generator
        .run_verify(vec![100; 2], vec![0; 2 * HC_WIDTH])
        .unwrap();
    assert_eq!(step.next_token, 0);
    mock::clear_calls();
    generator.commit(1).unwrap();
    let calls = mock::calls();
    assert!(!calls.contains(&Operation::EventSynchronize));
    assert!(!calls.contains(&Operation::StreamSynchronize));
    generator.release().unwrap();
}

#[test]
fn two_rank_peer_fallback_keeps_the_host_payload_path() {
    use generate::{PeerAccess, PpPayloadMode, PpPeerRequest};

    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let package0 = range_package(23, false);
    let package1 = rank1_package();
    let directory = kernels();
    let qsa = qsa_kernels();
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        ..ExecutorOptions::default()
    };
    let options1 = ExecutorOptions {
        qsa_kernels: Some(qsa.0.clone()),
        final_head: true,
        ..ExecutorOptions::default()
    };
    let executor0 = load_range(&ctx0, &package0, &directory, &options0).unwrap();
    let executor1 = load_range(&ctx1, &package1, &directory, &options1).unwrap();
    let mut generator = generate::TwoRankGenerator::new(executor0, executor1).unwrap();
    // A one-way probe under Auto falls back with a reason; On refuses.
    let one_way = PeerAccess {
        rank0_to_rank1: true,
        rank1_to_rank0: false,
    };
    assert!(
        generator
            .configure_payload(PpPeerRequest::On, Some(one_way))
            .is_err()
    );
    let (mode, fallback) = generator
        .configure_payload(PpPeerRequest::Auto, Some(one_way))
        .unwrap();
    assert_eq!(mode, PpPayloadMode::Host);
    assert!(
        fallback
            .expect("fallback reason")
            .contains("rank1->rank0=false")
    );

    mock::clear_peer_copies();
    mock::clear_uploads();
    let step = generator
        .run_chunk(vec![100; 2], vec![0; 2 * HC_WIDTH])
        .unwrap();
    assert_eq!(step.payload_mode, PpPayloadMode::Host);
    assert!(mock::peer_copies().is_empty());
    assert_eq!(mock::downloads(), [2 * HC_WIDTH * 2, 4]);
    generator.release().unwrap();
}

#[test]
fn generation_steps_skip_snapshots_without_changing_outputs() {
    let ctx = context();
    let package = head_package();
    let directory = kernels();
    let options = ExecutorOptions {
        final_head: true,
        head_multi: true,
        ..ExecutorOptions::default()
    };
    let (mut executor, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &options,
    )
    .unwrap();
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    let destinations = snapshot_stream_destinations(&executor);
    assert!(!destinations.is_empty());

    // Full step: snapshots are saved and collected.
    mock::clear_device_copies();
    let (full, _) = executor.step_timed(&[decode(request, 3)]).unwrap();
    assert!(
        mock::device_copies()
            .iter()
            .any(|copy| destinations.contains(&copy.destination)),
        "full steps still save snapshots"
    );
    assert_eq!(full.layers.len(), executor.layers().len());
    assert_eq!(full.head[0].argmax.len(), 3);
    executor.commit(request, 2).unwrap();

    // Generation step of the same shape: no snapshot copies, same outputs.
    mock::clear_device_copies();
    let (generation, _) = executor
        .step_generation_timed(&[decode(request, 3)])
        .unwrap();
    assert!(
        mock::device_copies()
            .iter()
            .all(|copy| !destinations.contains(&copy.destination)),
        "generation steps save no snapshots"
    );
    let generated = &generation.requests[0];
    assert_eq!(generated.argmax, full.head[0].argmax);
    assert_eq!(generated.multi_bf16, full.head[0].multi_bf16);
    assert_eq!(generated.next_token, full.head[0].argmax.last().copied());
    executor.commit(request, 2).unwrap();
    executor.release(request).unwrap();
}

#[test]
fn perf_step_runs_synthetic_steps_and_stamps_families() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    // Kernel timing is an ExecutorOptions flag the mock `load` does not take;
    // load through the options path the CLI uses, minus strict shapes.
    let mut executor = load(&ctx, &package, &directory);
    executor.kernel_timing = true;
    mock::clear_device_copies();
    mock::clear_uploads();
    let report = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Zero,
        1,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .expect("synthetic perf steps on the mock driver");
    assert_eq!(report.tokens, 5);
    assert_eq!(
        mock::downloads(),
        [
            5 * 10 * 4,
            5 * 512 * 2,
            5 * HC_WIDTH * 2,
            5 * HIDDEN_SIZE * 2
        ],
        "only the eager probe downloads ids, real logits, final streams and the last MoE output"
    );
    assert_eq!(report.benchmark.steps.len(), 2);
    assert_eq!(report.benchmark.kernel_launches_per_step, Some(29));
    assert_eq!(
        mock::device_copies().len(),
        4 * 6 + 1,
        "generation decode keeps HC/B-A copies but skips reference snapshots"
    );
    let kernels = &report.benchmark.steps[0].kernels;
    assert_eq!(kernels.len(), 29, "one stamped timing per launch");
    assert!(kernels.iter().all(|kernel| kernel.layer == Some(0)));
    assert!(kernels.iter().all(|kernel| kernel.layer_kind == "gdn"));
    let families: Vec<&str> = kernels.iter().map(|kernel| kernel.family).collect();
    for expected in [
        "hc",
        "gdn_projection",
        "gdn_conv_recurrent",
        "router",
        "moe",
    ] {
        assert!(
            families.contains(&expected),
            "missing {expected} in {families:?}"
        );
    }
    assert!(!families.contains(&"other"), "{families:?}");
    assert!(
        kernels
            .iter()
            .filter(|kernel| kernel.name == "hc_combine")
            .all(|kernel| kernel.family == "hc"),
        "every hc_combine belongs to hc"
    );
    let moe = kernels
        .iter()
        .find(|kernel| kernel.name == "nvfp4_gate_up")
        .unwrap();
    assert_eq!(moe.family, "moe");
    let recurrent = kernels
        .iter()
        .find(|kernel| kernel.name == "fused_sigmoid_gating_delta_rule_update")
        .unwrap();
    assert_eq!(recurrent.family, "gdn_conv_recurrent");
}

#[test]
fn perf_step_cuda_graph_times_replays_without_kernel_events() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let report = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Zero,
        1,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(report.benchmark.graph_replay_steps, 2);
    assert_eq!(report.benchmark.kernel_launches_per_step, None);
    assert!(report.benchmark.steps.iter().all(|step| {
        step.graph.replay
            && step.graph.nodes.is_some_and(|nodes| nodes > 0)
            && step.kernels.is_empty()
    }));
}

#[test]
fn perf_step_qsa_keeps_timed_graph_replays_and_launch_counts_stable() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());
    let graph_options = ExecutorOptions {
        cuda_graph: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let executor = load_range(&ctx, &package, &directory, &graph_options).unwrap();
    let graph = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Zero,
        3,
        50,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(graph.benchmark.graph_replay_steps, 50);
    assert!(graph.benchmark.steps.iter().all(|step| {
        step.graph.replay && step.graph.nodes == graph.benchmark.steps[0].graph.nodes
    }));

    let eager_options = ExecutorOptions {
        kernel_timing: true,
        ..hybrid_options(&package, &table, &qsa)
    };
    let executor = load_range(&ctx, &package, &directory, &eager_options).unwrap();
    let eager = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Zero,
        3,
        50,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(eager.benchmark.kernel_launches_per_step_min, Some(118));
    assert_eq!(eager.benchmark.kernel_launches_per_step_max, Some(118));
    assert_eq!(eager.benchmark.kernel_launches_per_step, Some(118));
    assert!(eager.benchmark.steps.iter().all(|step| {
        step.kernels
            .iter()
            .any(|kernel| kernel.name == "qsa_attention_split")
            && step
                .kernels
                .iter()
                .all(|kernel| kernel.name != "qsa_attention")
    }));

    let executor = load_range(&ctx, &package, &directory, &graph_options).unwrap();
    let error = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Zero,
        0,
        1,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("every timed step must replay"));
}

#[test]
fn perf_step_prefill_runs_an_80_token_generation_chunk() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    executor.kernel_timing = true;
    let report = perf::run_perf_with_executor(
        executor,
        80,
        1,
        perf::PerfInputs::Zero,
        1,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .expect("synthetic 80-token prefill perf steps on the mock driver");
    assert_eq!(report.tokens, 80);
    assert!(report.prefill, "80 tokens must take the prefill path");
    assert_eq!(report.benchmark.steps.len(), 2);
    let kernels = &report.benchmark.steps[0].kernels;
    // The decode step has 29 launches; prefill drops gdn_conv_history
    // (final-state-only) and keeps every other family.
    assert_eq!(kernels.len(), 28, "{kernels:?}");
    assert!(
        kernels
            .iter()
            .all(|kernel| kernel.name != "gdn_conv_history"),
        "prefill writes no per-token conv history"
    );
    let families: Vec<&str> = kernels.iter().map(|kernel| kernel.family).collect();
    for expected in [
        "hc",
        "gdn_projection",
        "gdn_conv_recurrent",
        "router",
        "moe",
    ] {
        assert!(
            families.contains(&expected),
            "missing {expected} in {families:?}"
        );
    }
    assert!(!families.contains(&"other"), "{families:?}");
    // A decode-shaped request cannot masquerade as a prefill bench step.
    let mut executor = load(&ctx, &package, &directory);
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    let decode = DecodeRequest {
        request,
        tokens_bf16: vec![0; 5 * HC_WIDTH],
        token_ids: vec![1; 5],
        entry_pending: None,
        layer_inputs: Vec::new(),
        mtp_glue: None,
        device_inputs: false,
    };
    assert!(executor.bench_step_prefill(&[decode]).is_err());
}

#[test]
fn chunk_prefill_selects_chunk_kernels_at_80_and_legacy_at_5() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gdn_kernels: GdnKernels::ChunkPrefill,
        kernel_timing: true,
        ..ExecutorOptions::default()
    };
    for (tokens, chunk) in [(80_usize, true), (5, false)] {
        let executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let report = perf::run_perf_with_executor(
            executor,
            tokens,
            1,
            perf::PerfInputs::Zero,
            0,
            1,
            crate::executor::e1::PhaseTiming::default(),
        )
        .unwrap_or_else(|error| panic!("perf step at {tokens} tokens: {error}"));
        let names: Vec<&str> = report.benchmark.steps[0]
            .kernels
            .iter()
            .map(|kernel| kernel.name.as_str())
            .collect();
        assert_eq!(report.prefill, chunk);
        for name in [
            "gdn_conv_prefill",
            "gdn_conv_final_state",
            "gdn_chunk_prefill",
        ] {
            assert_eq!(
                names.contains(&name),
                chunk,
                "{name} at {tokens} tokens in {names:?}"
            );
        }
        for name in [
            "causal_conv1d_update",
            "fused_sigmoid_gating_delta_rule_update",
        ] {
            assert_eq!(
                names.contains(&name),
                !chunk,
                "{name} at {tokens} tokens in {names:?}"
            );
        }
        // Decode is 29 launches; chunk prefill drops conv history
        // and swaps conv+recurrent for three launches: also 29.
        assert_eq!(names.len(), 29);
    }
}

#[test]
fn marlin_backend_repacks_then_launches_all_decode_shapes() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_directory = marlin_kernels();
    let options = ExecutorOptions {
        moe_backend: MoeBackend::Marlin,
        marlin_kernels: Some(marlin_directory.0.clone()),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(executor.footprint.weights >= marlin::REPACK_PEAK_BYTES);
    assert!(
        executor.footprint.step_scratch
            >= marlin::MarlinBackend::device_bytes(74, MAX_FLAT_ROWS, 8)
    );

    let load_launches = mock::launches();
    let load_names: Vec<&str> = load_launches
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        load_names,
        [
            "marlin_zero_i32",
            "marlin_zero_i32",
            "marlin_repack_nvfp4",
            "marlin_zero_i32",
            "marlin_nvfp4_scale_reduce",
            "marlin_nvfp4_process_scales",
            "marlin_nvfp4_process_global_scales",
            "marlin_repack_nvfp4",
            "marlin_zero_i32",
            "marlin_nvfp4_scale_reduce",
            "marlin_nvfp4_process_scales",
            "marlin_nvfp4_process_global_scales",
        ]
    );
    for (projection, size_k, size_n, words, groups, global_stride) in [
        (2, 2560, 1280, 409_600, 160, 2),
        (7, 640, 2560, 204_800, 40, 1),
    ] {
        let repack = &load_launches[projection];
        assert_eq!(repack.grid, [74, 512, 1]);
        assert_eq!(repack.block, [256, 1, 1]);
        assert_eq!(repack.shared_memory_bytes, 4096);
        assert_eq!(&repack.arguments[2..], &[size_k, size_n, words, words]);
        let scales = &load_launches[projection + 3];
        assert_eq!(scales.grid, [(groups * size_n / 256) as u32, 512, 1]);
        assert_eq!(&scales.arguments[3..], &[groups, size_n]);
        assert_eq!(load_launches[projection + 4].arguments[4], global_stride);
    }

    for tokens in 1..=5 {
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        executor.step(&[decode(request, tokens)]).unwrap();
        let launches = mock::launches();
        assert_eq!(launches.len(), 31);
        assert!(
            !launches
                .iter()
                .any(|launch| launch.name.starts_with("nvfp4_"))
        );
        assert_eq!(
            launches.last().unwrap().name,
            "moe_reduce_shared_gate_kernel"
        );
        let align = launches
            .iter()
            .find(|launch| launch.name == "marlin_moe_align8")
            .unwrap();
        assert_eq!(&align.arguments[4..], &[tokens as u64, 4_384, 548]);
        let gemms: Vec<_> = launches
            .iter()
            .filter(|launch| launch.name == "marlin_nvfp4_m8_k64_n128_t128")
            .collect();
        assert_eq!(gemms.len(), 2);
        for gemm in &gemms {
            assert_eq!(gemm.grid, [222, 1, 1]);
            assert_eq!(gemm.block, [128, 1, 1]);
            assert_eq!(gemm.shared_memory_bytes, 53_609);
            assert_eq!(gemm.arguments.len(), 22);
            assert_eq!(
                gemm.arguments[3],
                executor.marlin.as_ref().unwrap().c_tmp_buffer().address()
            );
            assert_eq!(
                gemm.arguments[18],
                executor.marlin.as_ref().unwrap().locks_buffer().address()
            );
        }
        assert_eq!(
            gemms[0].arguments[2],
            executor
                .marlin
                .as_ref()
                .unwrap()
                .gate_up_buffer()
                .unwrap()
                .address()
        );
        assert_eq!(
            &gemms[0].arguments[13..18],
            &[10, 0, tokens as u64, 1280, 2560]
        );
        assert_eq!(
            &gemms[1].arguments[13..18],
            &[1, 1, tokens as u64 * 10, 2560, 640]
        );
        assert!(
            launches
                .iter()
                .any(|launch| launch.name == "silu_and_mul_kernel"
                    && launch.grid == [tokens as u32 * 10, 5, 1])
        );
    }
}

#[test]
fn gemm_family_parse_and_selection_rules() {
    assert_eq!(
        GemmFamily::parse_list("hc,router").unwrap(),
        [GemmFamily::Hc, GemmFamily::Router]
    );
    assert_eq!(
        GemmFamily::parse_list(" hc ,hc, shared ").unwrap(),
        [GemmFamily::Hc, GemmFamily::SharedExpert]
    );
    assert_eq!(GemmFamily::parse_list("all").unwrap(), GemmFamily::ALL);
    assert!(GemmFamily::parse_list("").is_err());
    assert!(GemmFamily::parse_list("hc,bogus").is_err());

    // No cuBLAS handle: everything is Triton, family or not.
    assert!(gemm_use_triton(false, None, &[]));
    assert!(gemm_use_triton(false, Some(GemmFamily::Hc), &[]));
    // cuBLAS loaded: default (empty override) is unchanged, family-less
    // GEMMs stay on cuBLAS, only named families move.
    assert!(!gemm_use_triton(true, Some(GemmFamily::Hc), &[]));
    assert!(!gemm_use_triton(true, None, &[GemmFamily::Hc]));
    assert!(gemm_use_triton(
        true,
        Some(GemmFamily::Hc),
        &[GemmFamily::Hc]
    ));
    assert!(!gemm_use_triton(
        true,
        Some(GemmFamily::Router),
        &[GemmFamily::Hc]
    ));

    // hc projections are found by weight name in every section (QSA-plan
    // mixes, final mixer); everything else follows the perf section.
    assert_eq!(
        gemm_family(
            "layers.3.attn_hyper_connection.input_mix_weight_up.weight",
            perf::TimingSection::QsaAttention
        ),
        Some(GemmFamily::Hc)
    );
    assert_eq!(
        gemm_family(
            "hyper_connection_mixer.input_mix_weight_down.weight",
            perf::TimingSection::FinalHead
        ),
        Some(GemmFamily::Hc)
    );
    assert_eq!(
        gemm_family("lm_head.weight", perf::TimingSection::FinalHead),
        Some(GemmFamily::FinalHead)
    );
    assert_eq!(
        gemm_family("layers.0.mlp.gate.weight", perf::TimingSection::Router),
        Some(GemmFamily::Router)
    );
    assert_eq!(
        gemm_family(
            "layers.0.mlp.shared_expert.down_proj.weight",
            perf::TimingSection::Moe
        ),
        Some(GemmFamily::SharedExpert)
    );
    assert_eq!(
        gemm_family("mtp.fc_hidden.weight", perf::TimingSection::FinalHead),
        None
    );

    assert!(!MoeBackend::Triton.use_marlin_for(1));
    assert!(!MoeBackend::Triton.use_marlin_for(5));
    assert!(MoeBackend::Marlin.use_marlin_for(1));
    assert!(!MoeBackend::MarlinHybrid.use_marlin_for(1));
    assert!(MoeBackend::MarlinHybrid.use_marlin_for(2));
    assert!(MoeBackend::MarlinHybrid.use_marlin_for(80));
}
#[test]
fn marlin_dense_repacks_qkvz_at_load_and_serves_all_m_by_splitting() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let dense_directory = marlin_dense_kernels();
    let options = ExecutorOptions {
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_directory.0.clone()),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(executor.footprint.weights >= marlin_dense::repacked_bytes(16_384, 2_560));
    assert!(
        executor.footprint.step_scratch
            >= marlin_dense::MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Narrow)
    );
    // The Triton-layout originals stay resident for M > 16 and the tuner.
    assert!(
        executor
            .tensors
            .contains_key("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q")
    );
    assert!(
        executor
            .tensors
            .contains_key("layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q.marlin")
    );

    let load_launches = mock::launches();
    let load_names: Vec<&str> = load_launches
        .iter()
        .map(|launch| launch.name.as_str())
        .collect();
    assert_eq!(
        load_names,
        [
            "marlin_zero_i32",
            "marlin_dense_pack_u8",
            "marlin_dense_repack_u8",
            "marlin_dense_permute_scales",
        ]
    );
    // All sms*4 lock entries are zeroed (74 SMs on the mock device).
    assert_eq!(load_launches[0].arguments[1], 74 * 4);
    assert_eq!(&load_launches[1].arguments[2..], &[16_384, 2_560, 16_384]);
    let repack = &load_launches[2];
    assert_eq!(repack.grid, [74, 1, 1]);
    assert_eq!(repack.block, [256, 1, 1]);
    assert_eq!(repack.shared_memory_bytes, 8192);
    assert_eq!(&repack.arguments[2..], &[2_560, 16_384]);
    assert_eq!(&load_launches[3].arguments[2..], &[16_384, 16_384]);

    // Steps flatten requests (at most 5 tokens each), so M=16 is
    // four 4-token requests.
    for (per_request, expected) in [
        (vec![1_usize], "marlin_dense_u8_m8_k128_n128_t256"),
        (vec![5], "marlin_dense_u8_m8_k128_n128_t256"),
        (vec![4, 4, 4, 4], "marlin_dense_u8_m16_k128_n128_t256"),
    ] {
        let tokens: usize = per_request.iter().sum();
        let requests: Vec<_> = (0..per_request.len())
            .map(|_| executor.acquire().unwrap())
            .collect();
        let decodes: Vec<_> = requests
            .iter()
            .zip(&per_request)
            .map(|(request, count)| decode(*request, *count))
            .collect();
        mock::clear_launches();
        executor.step(&decodes).unwrap();
        for request in requests {
            executor.commit(request, 0).unwrap();
            executor.release(request).unwrap();
        }
        let launches = mock::launches();
        assert!(
            !launches
                .iter()
                .any(|launch| launch.name.starts_with("w8a16_gem")),
            "M={tokens} must not use the Triton W8A16 kernel"
        );
        let gemm = launches
            .iter()
            .find(|launch| launch.name == expected)
            .unwrap_or_else(|| panic!("M={tokens} must launch {expected}"));
        assert_eq!(gemm.grid, [74, 1, 1]);
        assert_eq!(gemm.block, [256, 1, 1]);
        assert_eq!(gemm.shared_memory_bytes, 163_900);
        assert_eq!(gemm.arguments.len(), 18);
        assert_eq!(
            gemm.arguments[3],
            executor
                .marlin_dense
                .as_ref()
                .unwrap()
                .c_tmp_buffer()
                .address()
        );
        assert_eq!(
            &gemm.arguments[9..13],
            &[tokens as u64, 16_384, 2_560, 2_560]
        );
        assert_eq!(
            gemm.arguments[13],
            executor
                .marlin_dense
                .as_ref()
                .unwrap()
                .locks_buffer()
                .address()
        );
        assert_eq!(&gemm.arguments[14..], &[0, 0, 1, 163_900]);
    }

    // A multi-request decode step above 16 rows splits on Marlin too (16 + 4).
    let requests: Vec<_> = (0..4).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 5)).collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    for request in requests {
        executor.commit(request, 0).unwrap();
        executor.release(request).unwrap();
    }
    let launches = mock::launches();
    assert!(
        !launches
            .iter()
            .any(|launch| launch.name.starts_with("w8a16_gem")),
        "decode at M=20 must not fall back to the Triton W8A16 kernel"
    );
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
            .count(),
        2,
        "decode at M=20 splits into 16 + 4 Marlin calls"
    );

    // A prefill step beyond M=16 splits into <=16-row Marlin calls (Unit EEE);
    // M=20 here is 16 + 4, with offset input/output rows.
    let request = executor.acquire().unwrap();
    executor.initialize_fresh(request).unwrap();
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(request, 20)]).unwrap();
    executor.commit(request, 19).unwrap();
    executor.release(request).unwrap();
    let launches = mock::launches();
    assert!(
        !launches
            .iter()
            .any(|launch| launch.name.starts_with("w8a16_gem")),
        "prefill at M=20 must not fall back to the Triton W8A16 kernel"
    );
    let gemms: Vec<_> = launches
        .iter()
        .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert_eq!(gemms.len(), 2, "M=20 splits into two Marlin calls");
    assert_eq!(gemms[0].name, "marlin_dense_u8_m16_k128_n128_t256");
    assert_eq!(&gemms[0].arguments[9..13], &[16, 16_384, 2_560, 2_560]);
    assert_eq!(gemms[1].name, "marlin_dense_u8_m8_k128_n128_t256");
    assert_eq!(&gemms[1].arguments[9..13], &[4, 16_384, 2_560, 2_560]);
    // Second call reads input row 16 (16*2560 BF16 = 81920 bytes on)
    // and writes output row 16 (16*16384 BF16 elements on).
    assert_eq!(
        gemms[1].arguments[0] - gemms[0].arguments[0],
        16 * 2_560 * 2
    );
    assert_eq!(
        gemms[1].arguments[2] - gemms[0].arguments[2],
        16 * 16_384 * 2
    );
}

/// Dense Marlin GEMM launches of one decode step of `requests` x `tokens` rows
/// (`tokens > 5` runs a single-request prefill bench step instead).
fn marlin_dense_step(
    executor: &mut Layer0Executor<'_>,
    requests: usize,
    tokens: usize,
) -> Vec<mock::LaunchRecord> {
    let ids: Vec<_> = (0..requests).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = ids.iter().map(|id| decode(*id, tokens)).collect();
    mock::clear_launches();
    if tokens > MAX_TOKENS {
        executor.initialize_fresh(ids[0]).unwrap();
        executor.bench_step_prefill(&decodes).unwrap();
    } else {
        executor.step(&decodes).unwrap();
    }
    for id in ids {
        executor.commit(id, tokens - 1).unwrap();
        executor.release(id).unwrap();
    }
    let launches = mock::launches();
    assert!(
        !launches
            .iter()
            .any(|launch| launch.name.starts_with("w8a16_gem")),
        "{requests}x{tokens} must not use the Triton W8A16 kernel"
    );
    launches
        .into_iter()
        .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
        .collect()
}

#[test]
fn marlin_dense_wide_tiles_cover_batched_verify_and_prefill_in_fewest_calls() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let dense_directory = marlin_dense_kernels();
    let load = |tiles| {
        let options = ExecutorOptions {
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_directory.0.clone()),
            marlin_dense_tiles: tiles,
            ..ExecutorOptions::default()
        };
        load_with(&ctx, &package, &directory, &options).unwrap()
    };
    assert_eq!(
        ExecutorOptions::default().marlin_dense_tiles,
        MarlinDenseTiles::Narrow
    );
    let mut narrow = load(MarlinDenseTiles::Narrow);
    let mut wide = load(MarlinDenseTiles::Wide);
    // Wide tiles reduce up to 64 rows per lock slot: c_tmp is 4x the narrow one.
    assert_eq!(
        wide.marlin_dense.as_ref().unwrap().c_tmp_buffer().len(),
        4 * narrow.marlin_dense.as_ref().unwrap().c_tmp_buffer().len()
    );
    assert!(
        wide.footprint.step_scratch - narrow.footprint.step_scratch
            >= marlin_dense::MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Wide)
                - marlin_dense::MarlinDenseBackend::device_bytes(74, MarlinDenseTiles::Narrow)
    );

    // (requests, tokens) -> wide calls as (row offset, rows, kernel).
    type Call = (u64, u64, &'static str);
    let cases: &[(usize, usize, &[Call])] = &[
        // M <= 16: the launch is the Unit ZZ call under either flag.
        (1, 5, &[(0, 5, "marlin_dense_u8_m8_k128_n128_t256")]),
        (4, 4, &[(0, 16, "marlin_dense_u8_m16_k128_n128_t256")]),
        (4, 5, &[(0, 20, "marlin_dense_u8_m32_k64_n256_t256")]),
        // 8 users x (1 + 4 MTP drafts): one m48 call instead of 16 + 16 + 8.
        (8, 5, &[(0, 40, "marlin_dense_u8_m48_k64_n256_t256")]),
        (1, 64, &[(0, 64, "marlin_dense_u8_m64_k64_n256_t256")]),
        (
            1,
            65,
            &[
                (0, 64, "marlin_dense_u8_m64_k64_n256_t256"),
                (64, 1, "marlin_dense_u8_m8_k128_n128_t256"),
            ],
        ),
        // 16 users x 5 rows and an 80-row prefill chunk: 64 + 16 instead of 5 x 16.
        (
            16,
            5,
            &[
                (0, 64, "marlin_dense_u8_m64_k64_n256_t256"),
                (64, 16, "marlin_dense_u8_m16_k128_n128_t256"),
            ],
        ),
        (
            1,
            80,
            &[
                (0, 64, "marlin_dense_u8_m64_k64_n256_t256"),
                (64, 16, "marlin_dense_u8_m16_k128_n128_t256"),
            ],
        ),
    ];
    for &(requests, tokens, expected) in cases {
        let m = (requests * tokens) as u64;
        let narrow_gemms = marlin_dense_step(&mut narrow, requests, tokens);
        let gemms = marlin_dense_step(&mut wide, requests, tokens);
        // One qkvz projection per GDN layer in the tiny package.
        assert_eq!(
            narrow_gemms.len() as u64,
            m.div_ceil(16),
            "{requests}x{tokens}"
        );
        assert_eq!(gemms.len(), expected.len(), "{requests}x{tokens}");
        let base = (gemms[0].arguments[0], gemms[0].arguments[2]);
        let dense = wide.marlin_dense.as_ref().unwrap();
        for (gemm, &(offset, rows, name)) in gemms.iter().zip(expected) {
            assert_eq!(gemm.name, name, "{requests}x{tokens}");
            // Input row r is r*2560 BF16 on, output row r is r*16384 BF16 on.
            assert_eq!(gemm.arguments[0] - base.0, offset * 2_560 * 2);
            assert_eq!(gemm.arguments[2] - base.1, offset * 16_384 * 2);
            assert_eq!(&gemm.arguments[9..13], &[rows, 16_384, 2_560, 2_560]);
            assert_eq!(gemm.arguments[3], dense.c_tmp_buffer().address());
            assert_eq!(gemm.arguments[13], dense.locks_buffer().address());
            assert_eq!(&gemm.arguments[14..], &[0, 0, 1, 163_900]);
            assert_eq!(gemm.grid, [74, 1, 1]);
            assert_eq!(gemm.shared_memory_bytes, 163_900);
            assert_eq!(
                gemm.block,
                [if name.contains("_t256") { 256 } else { 128 }, 1, 1]
            );
        }
        if m <= 16 {
            let shape = |gemm: &mock::LaunchRecord| {
                (
                    gemm.name.clone(),
                    gemm.grid,
                    gemm.block,
                    [&gemm.arguments[9..13], &gemm.arguments[14..]].concat(),
                )
            };
            assert_eq!(
                gemms.iter().map(shape).collect::<Vec<_>>(),
                narrow_gemms.iter().map(shape).collect::<Vec<_>>(),
                "M={m} must launch exactly the narrow call"
            );
        }
    }
}

#[test]
fn marlin_dense_wide_tiles_capture_one_graph_bucket_per_shape() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let dense_directory = marlin_dense_kernels();
    let options = ExecutorOptions {
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_directory.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    // The tile choice is static per executor and a function of total M,
    // which GraphKey already fixes through batch x tokens_per_request.
    // Round 0 captures the bucket, round 1 replays it with one graph launch.
    for round in 0..2 {
        mock::clear_graph_launches();
        marlin_dense_step(&mut executor, 8, 5);
        assert_eq!(executor.graph_bucket_count(), 1);
        assert_eq!(mock::graph_launch_count(), round, "round {round}");
    }
    let captured: Vec<_> = mock::captured_launches()
        .into_iter()
        .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "marlin_dense_u8_m48_k64_n256_t256");
    assert_eq!(captured[0].arguments[9], 40);
    // A different total M is a different bucket with its own split.
    marlin_dense_step(&mut executor, 4, 5);
    assert_eq!(executor.graph_bucket_count(), 2);
    let captured: Vec<_> = mock::captured_launches()
        .into_iter()
        .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "marlin_dense_u8_m32_k64_n256_t256");
}

#[test]
fn marlin_dense_fast_decode_multi_cta_and_cuda_graph_capture() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let dense_dir = marlin_dense_kernels_with_fast_decode();

    // Off by default: 0 B VRAM delta vs legacy and exact single-CTA launch.
    let base_opts = ExecutorOptions {
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_dir.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        ..ExecutorOptions::default()
    };
    assert!(!base_opts.marlin_dense_fast_decode);
    assert!(base_opts.marlin_dense_decode_config.is_none());
    let mut base_exec = load_with(&ctx, &package, &directory, &base_opts).unwrap();
    let base_gemms = marlin_dense_step(&mut base_exec, 1, 5);
    assert_eq!(base_gemms.len(), 1);
    assert_eq!(base_gemms[0].name, "marlin_dense_u8_m8_k128_n128_t256");
    assert_eq!(base_gemms[0].grid, [74, 1, 1]);
    assert_eq!(base_gemms[0].shared_memory_bytes, 163_900);

    // Fast-decode ON with Wide tiles: 0 B extra VRAM, multi-CTA grid, exact smem, graph-safe.
    let fast_opts = ExecutorOptions {
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_dir.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        marlin_dense_fast_decode: true,
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let mut fast_exec = load_with(&ctx, &package, &directory, &fast_opts).unwrap();
    assert_eq!(
        fast_exec.footprint.step_scratch,
        base_exec.footprint.step_scratch
    );
    for round in 0..2 {
        mock::clear_graph_launches();
        marlin_dense_step(&mut fast_exec, 1, 5);
        assert_eq!(fast_exec.graph_bucket_count(), 1);
        assert_eq!(mock::graph_launch_count(), round, "round {round}");
    }
    let captured: Vec<_> = mock::captured_launches()
        .into_iter()
        .filter(|launch| launch.name.starts_with("marlin_dense_u8_"))
        .collect();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "marlin_dense_u8_m8_k128_n64_t128_s3");
    assert_eq!(captured[0].grid, [256, 1, 1]);
    assert_eq!(captured[0].block, [128, 1, 1]);
    assert_eq!(captured[0].shared_memory_bytes, 37_248);
    assert_eq!(captured[0].arguments[17], 37_248);

    // Forced diagnostic override launches the exact requested tile (N=12288 -> 48 n256 tiles < 74 -> grid=74).
    let forced_opts = ExecutorOptions {
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_dir.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        marlin_dense_fast_decode: true,
        marlin_dense_decode_config: Some("marlin_dense_u8_m8_k64_n256_t128_s3".to_owned()),
        ..ExecutorOptions::default()
    };
    let mut forced_exec = load_with(&ctx, &package, &directory, &forced_opts).unwrap();
    let forced_gemms = marlin_dense_step(&mut forced_exec, 1, 5);
    assert_eq!(forced_gemms.len(), 1);
    assert_eq!(forced_gemms[0].name, "marlin_dense_u8_m8_k64_n256_t128_s3");
    assert_eq!(forced_gemms[0].grid, [74, 1, 1]);
    assert_eq!(forced_gemms[0].shared_memory_bytes, 56_832);
}

#[test]
fn marlin_dense_tiles_parse() {
    assert_eq!(
        MarlinDenseTiles::parse("narrow"),
        Ok(MarlinDenseTiles::Narrow)
    );
    assert_eq!(MarlinDenseTiles::parse("wide"), Ok(MarlinDenseTiles::Wide));
    assert!(MarlinDenseTiles::parse("m64").is_err());
}

#[test]
fn w8a16_backend_parse_and_m_gate() {
    assert_eq!(W8a16Backend::parse("triton"), Ok(W8a16Backend::Triton));
    assert_eq!(W8a16Backend::parse("marlin"), Ok(W8a16Backend::Marlin));
    assert!(W8a16Backend::parse("cublas").is_err());
    assert!(!W8a16Backend::Triton.use_marlin_for(5));
    assert!(W8a16Backend::Marlin.use_marlin_for(1));
    assert!(W8a16Backend::Marlin.use_marlin_for(16));
    // Above the 16-row tile the GEMM splits, for prefill and batched decode alike.
    assert!(W8a16Backend::Marlin.use_marlin_for(17));
    assert!(W8a16Backend::Marlin.use_marlin_for(80));
    assert!(!W8a16Backend::Marlin.use_marlin_for(0));
}

#[test]
fn gemm_triton_ops_moves_only_the_named_families() {
    // (override, Triton bf16 grids in step order, remaining cuBLAS GEMMs)
    // at 4 requests x 5 tokens = M 20, tiles = 2 (see `golden`).
    type GemmCase = (&'static [GemmFamily], &'static [[u32; 3]], usize);
    let cases: &[GemmCase] = &[
        (
            &[GemmFamily::Hc],
            &[[2, 11, 1], [2, 320, 1], [2, 11, 1], [2, 320, 1]],
            6,
        ),
        (
            &[GemmFamily::Router, GemmFamily::SharedExpert],
            &[[2, 16, 1], [2, 40, 1], [2, 80, 1], [2, 1, 1]],
            6,
        ),
    ];
    for (families, expected_grids, expected_cublas) in cases {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gemm_triton_families: families.to_vec(),
            kernel_timing: true,
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let requests: Vec<_> = (0..4).map(|_| executor.acquire().unwrap()).collect();
        let decodes: Vec<_> = requests.iter().map(|request| decode(*request, 5)).collect();
        mock::clear_launches();
        crate::cuda::cublaslt::mock::clear_calls();
        let (_, timing) = executor.step_timed(&decodes).unwrap();

        let triton_grids: Vec<_> = mock::launches()
            .into_iter()
            .filter(|launch| launch.name == "bf16_gemm_kernel")
            .map(|launch| launch.grid)
            .collect();
        assert_eq!(&triton_grids, expected_grids, "families {families:?}");
        let names: Vec<_> = timing
            .kernels
            .iter()
            .map(|kernel| kernel.name.as_str())
            .collect();
        assert_eq!(
            names
                .iter()
                .filter(|name| **name == "cublas_bf16_gemm")
                .count(),
            *expected_cublas,
            "families {families:?}"
        );
        assert_eq!(
            names.iter().filter(|name| **name == "bf16_gemm").count(),
            expected_grids.len(),
            "families {families:?}"
        );
    }
}

#[test]
fn gdn_triton_route_uses_gemv_only_at_m5_or_less() {
    for tokens in [1usize, 5] {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            gemm_triton_families: vec![GemmFamily::Gdn],
            qkvz_bf16: Some(true),
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        crate::cuda::cublaslt::mock::clear_calls();
        executor.step(&[decode(request, tokens)]).unwrap();
        let launches: Vec<_> = mock::launches()
            .into_iter()
            .filter(|launch| launch.name.starts_with("bf16_gem"))
            .map(|launch| (launch.name, launch.grid))
            .collect();
        assert_eq!(
            launches,
            [
                ("bf16_gemv_kernel".to_owned(), [512, 1, 1]),
                ("bf16_gemv_splitk_kernel".to_owned(), [6, 8, 1]),
                (
                    "bf16_gemv_reduce_kernel".to_owned(),
                    [((tokens * 96).div_ceil(256)) as u32, 1, 1],
                ),
                ("bf16_gemv_splitk_kernel".to_owned(), [80, 5, 1]),
                (
                    "bf16_gemv_reduce_kernel".to_owned(),
                    [((tokens * 2560).div_ceil(256)) as u32, 1, 1],
                ),
            ]
        );
        assert_eq!(
            crate::cuda::cublaslt::mock::calls()
                .iter()
                .filter(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. }))
                .count(),
            8
        );
    }

    for (backend, families) in [
        (GemmBackend::MockCublas, vec![GemmFamily::Gdn]),
        (GemmBackend::Triton, Vec::new()),
    ] {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: backend,
            gemm_triton_families: families,
            qkvz_bf16: Some(true),
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let request = executor.acquire().unwrap();
        let decodes = if options.gemm == GemmBackend::Triton {
            vec![decode(request, 1)]
        } else {
            let second = executor.acquire().unwrap();
            vec![decode(request, 3), decode(second, 3)]
        };
        mock::clear_launches();
        executor.step(&decodes).unwrap();
        let launches: Vec<_> = mock::launches()
            .into_iter()
            .filter(|launch| launch.name.starts_with("bf16_gem"))
            .map(|launch| (launch.name, launch.grid))
            .collect();
        if options.gemm == GemmBackend::Triton {
            assert_eq!(launches.len(), 11);
            assert!(launches.iter().all(|(name, _)| name == "bf16_gemm_kernel"));
            assert_eq!(launches[2].1, [1, 512, 1]);
            assert_eq!(launches[3].1, [1, 3, 1]);
            assert_eq!(launches[4].1, [1, 80, 1]);
        } else {
            assert_eq!(
                launches,
                [
                    ("bf16_gemm_kernel".to_owned(), [1, 512, 1]),
                    ("bf16_gemm_kernel".to_owned(), [1, 3, 1]),
                    ("bf16_gemm_kernel".to_owned(), [1, 80, 1]),
                ]
            );
        }
    }
}

#[test]
fn small_gemm_parse_eligibility_and_fused_slices() {
    assert_eq!(SmallGemm::parse("cublas"), Ok(SmallGemm::Cublas));
    assert_eq!(SmallGemm::parse("fused"), Ok(SmallGemm::Fused));
    assert_eq!(SmallGemm::parse("triton"), Ok(SmallGemm::Triton));
    assert!(SmallGemm::parse("gemv").is_err());
    assert_eq!(SmallGemm::default(), SmallGemm::Cublas);
    assert_eq!(ExecutorOptions::default().small_gemm, SmallGemm::Cublas);

    // The measured latency-bound shapes (docs/small-gemm.md) route at
    // decode M; bandwidth-bound shapes and larger M do not.
    for (m, n, k) in [
        (1, 336, 10240),
        (5, 320, 10240),
        (5, 10240, 320),
        (5, 96, 2560),
        (5, 512, 2560),
        (5, 1280, 2560),
        (5, 2560, 640),
        (5, 1, 2560),
        (16, 2560, 2560),
    ] {
        assert!(small_gemm_triton_eligible(m, n, k), "({m},{n},{k})");
        assert!(small_gemm_partials_fit(m, n), "({m},{n},{k})");
    }
    for (m, n, k) in [
        (5, 2560, 6144),
        (5, 16384, 2560),
        (5, 13952, 2560),
        (5, 12800, 2560),
        (5, 248320, 2560),
        (17, 512, 2560),
        (20, 336, 10240),
        (40, 96, 2560),
        (0, 512, 2560),
    ] {
        assert!(!small_gemm_triton_eligible(m, n, k), "({m},{n},{k})");
    }
    assert!(!small_gemm_partials_fit(16, 200_000));

    // The fused slices tile the real fused rows contiguously, in
    // router || gate_up || gate order, and the load-time concatenation
    // writes each weight's rows into its own slice, then zero pad rows
    // out to the 1800-row padded stride.
    let slices = fused_mlp_slices();
    assert_eq!(
        slices.map(|slice| (slice.offset, slice.rows)),
        [(0, 512), (512, 1280), (1792, 1)]
    );
    assert_eq!(
        slices.iter().map(|slice| slice.rows).sum::<usize>(),
        FUSED_MLP_ROWS
    );
    assert_eq!(
        (FUSED_MLP_ROWS, FUSED_MLP_PAD_ROWS, FUSED_MLP_N),
        (1793, 7, 1800)
    );
    let router = vec![7_u16; slices[0].rows * 8];
    let gate_up = vec![8_u16; slices[1].rows * 8];
    let gate = vec![9_u16; slices[2].rows * 8];
    let fused = concat_fused_mlp_bits(&router, &gate_up, &gate);
    assert_eq!(fused.len(), FUSED_MLP_N * 8);
    for (slice, fill) in slices.iter().zip([7_u16, 8, 9]) {
        assert!(
            fused[slice.offset * 8..(slice.offset + slice.rows) * 8]
                .iter()
                .all(|bits| *bits == fill),
            "slice at {}",
            slice.offset
        );
    }
    assert!(fused[FUSED_MLP_ROWS * 8..].iter().all(|bits| *bits == 0));
}

#[test]
fn small_gemm_fused_step_replaces_three_mlp_gemms_with_split_copies() {
    let matmul_count = |calls: &[crate::cuda::cublaslt::mock::Call]| {
        calls
            .iter()
            .filter(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. }))
            .count()
    };
    let mut counts = Vec::new();
    let mut weights = Vec::new();
    for mode in [SmallGemm::Cublas, SmallGemm::Fused] {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: mode,
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        weights.push(executor.footprint.weights);
        let fused_weight = executor.tensors.get("layers.0.mlp.small_gemm_fused.weight");
        if mode == SmallGemm::Fused {
            let Some(TensorBuffer::Bf16(buffer)) = fused_weight else {
                panic!("fused weight missing");
            };
            assert_eq!(buffer.len(), FUSED_MLP_N * HIDDEN_SIZE);
        } else {
            assert!(
                fused_weight.is_none(),
                "default load builds no fused weight"
            );
        }
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        mock::clear_device_copies();
        crate::cuda::cublaslt::mock::clear_calls();
        executor.step(&[decode(request, 5)]).unwrap();
        let calls = crate::cuda::cublaslt::mock::calls();
        counts.push(matmul_count(&calls));
        if mode == SmallGemm::Fused {
            // The one fused GEMM reads the concatenated weight into
            // the fused output scratch (cuBLASLt operands: a=weight,
            // d=output).
            let Some(TensorBuffer::Bf16(weight)) =
                executor.tensors.get("layers.0.mlp.small_gemm_fused.weight")
            else {
                panic!("fused weight missing");
            };
            let fused_out = executor.scratch.small_gemm_fused.address();
            assert!(
                calls.iter().any(|call| matches!(
                    call,
                    crate::cuda::cublaslt::mock::Call::Matmul { a, d, .. }
                        if *a == weight.address() && *d == fused_out
                )),
                "no matmul over the fused weight"
            );
            // One strided copy per slice, from its fused-row offset
            // into the buffer the unfused GEMM wrote, rows*5*2 bytes.
            let destinations = [
                executor.scratch.router_logits[0].address(),
                executor.scratch.shared_gate_up.address(),
                executor.scratch.shared_gate.address(),
            ];
            let copies = mock::device_copies();
            for (slice, destination) in fused_mlp_slices().iter().zip(destinations) {
                let copy = copies
                    .iter()
                    .find(|copy| {
                        copy.source == fused_out + (slice.offset * 2) as u64
                            && copy.destination == destination
                            && copy.bytes == slice.rows * 5 * 2
                    })
                    .unwrap_or_else(|| panic!("missing split copy for slice at {}", slice.offset));
                // Pitches and row length in BF16 elements: the source
                // strides by the full fused width, the destination is
                // packed, and M=5 rows are copied.
                assert_eq!(
                    (
                        copy.source_pitch / 2,
                        copy.destination_pitch / 2,
                        copy.row_bytes / 2,
                        copy.rows
                    ),
                    (FUSED_MLP_N, slice.rows, slice.rows, 5),
                    "split copy geometry for slice at {}",
                    slice.offset
                );
            }
        }
    }
    // Ten BF16 cuBLAS GEMMs in the one-layer step; fusion removes the
    // router and shared-gate launches (gate_up folds into the fused
    // one), a net of two fewer matmuls.
    assert_eq!(counts, [10, 8]);
    // The fused load accounts exactly one concatenated weight for the
    // single executed layer.
    assert_eq!(weights[1] - weights[0], FUSED_MLP_LAYER_BYTES);
}

#[test]
fn small_gemm_fused_weights_built_only_when_a_step_can_use_them() {
    let load_weights = |options: &ExecutorOptions| {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let executor = load_with(&ctx, &package, &directory, options).unwrap();
        (
            executor.footprint.weights,
            executor
                .tensors
                .contains_key("layers.0.mlp.small_gemm_fused.weight"),
            executor.footprint.step_scratch,
        )
    };
    let base = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        small_gemm: SmallGemm::Cublas,
        ..ExecutorOptions::default()
    };
    let (base_weights, base_present, base_scratch) = load_weights(&base);
    assert!(!base_present);
    // (options, fused weight built?) — the one `fused_mlp_enabled`
    // predicate gates footprint, load build and scratch together.
    let cases: Vec<(ExecutorOptions, bool)> = vec![
        (
            ExecutorOptions {
                small_gemm: SmallGemm::Fused,
                ..base.clone()
            },
            true,
        ),
        (
            ExecutorOptions {
                small_gemm: SmallGemm::Fused,
                shared_int8: true,
                ..base.clone()
            },
            true,
        ),
        (
            ExecutorOptions {
                small_gemm: SmallGemm::Fused,
                gemm_triton_families: vec![GemmFamily::Router],
                ..base.clone()
            },
            false,
        ),
        (
            ExecutorOptions {
                small_gemm: SmallGemm::Fused,
                gemm_triton_families: vec![GemmFamily::SharedExpert],
                ..base.clone()
            },
            false,
        ),
        (
            ExecutorOptions {
                small_gemm: SmallGemm::Fused,
                gemm_triton_families: GemmFamily::ALL.to_vec(),
                ..base.clone()
            },
            false,
        ),
        (
            ExecutorOptions {
                gemm: GemmBackend::Triton,
                small_gemm: SmallGemm::Fused,
                ..base.clone()
            },
            false,
        ),
    ];
    for (options, built) in &cases {
        let (weights, present, scratch) = load_weights(options);
        assert_eq!(
            present, *built,
            "families {:?}",
            options.gemm_triton_families
        );
        let extra = if *built { FUSED_MLP_LAYER_BYTES } else { 0 };
        let int8 = if options.shared_int8 {
            SHARED_INT8_LAYER_BYTES
        } else {
            0
        };
        assert_eq!(weights, base_weights + extra + int8);
        if *built {
            assert!(scratch > base_scratch, "fused scratch charged");
        } else {
            assert_eq!(scratch, base_scratch, "no fused scratch when unused");
        }
    }
}

#[test]
fn small_gemm_fused_fallbacks_never_touch_the_fused_weight() {
    // Each fallback (router family, shared family, --shared-int8 at
    // M=5) must keep the three unfused projections: no cuBLAS matmul
    // may read the concatenated fused weight.
    let run = |families: Vec<GemmFamily>, shared_int8: bool| {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Fused,
            gemm_triton_families: families,
            shared_int8,
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let fused_address = match executor.tensors.get("layers.0.mlp.small_gemm_fused.weight") {
            Some(TensorBuffer::Bf16(buffer)) => Some(buffer.address()),
            _ => None,
        };
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        crate::cuda::cublaslt::mock::clear_calls();
        executor.step(&[decode(request, 5)]).unwrap();
        let matmul_weights: Vec<u64> = crate::cuda::cublaslt::mock::calls()
            .iter()
            .filter_map(|call| match call {
                crate::cuda::cublaslt::mock::Call::Matmul { a, .. } => Some(*a),
                _ => None,
            })
            .collect();
        (fused_address, matmul_weights)
    };
    for (families, built) in [
        (vec![GemmFamily::Router], false),
        (vec![GemmFamily::SharedExpert], false),
    ] {
        let (fused_address, matmul_weights) = run(families.clone(), false);
        assert_eq!(fused_address.is_some(), built, "families {families:?}");
        if let Some(address) = fused_address {
            assert!(
                !matmul_weights.contains(&address),
                "families {families:?}: a matmul touched the fused weight"
            );
        }
        assert!(!matmul_weights.is_empty(), "step still runs GEMMs");
    }
    // --shared-int8 at M=5: the weight is built (M > 5 can fuse) but
    // this step must run the int8 GEMVs, not the fused GEMM.
    let (fused_address, matmul_weights) = run(Vec::new(), true);
    let address = fused_address.expect("fused weight built under --shared-int8");
    assert!(
        !matmul_weights.contains(&address),
        "--shared-int8 at M=5: a matmul touched the fused weight"
    );
}

#[test]
fn small_gemm_triton_route_validates_dtype_and_lengths_like_cublas() {
    // A short (placeholder) weight must be rejected before the Triton
    // route launches anything, with the cuBLAS validation error.
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        small_gemm: SmallGemm::Triton,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    assert!(matches!(
        executor.step(&[decode(request, 5)]),
        Err(ExecutorError::Cuda(CudaError::InvalidLength {
            what: "GEMM weight",
            ..
        }))
    ));
    assert!(
        mock::launches()
            .iter()
            .all(|launch| launch.name != "bf16_small_gemm_kernel"),
        "no small-GEMM launch on an invalid GEMM"
    );

    // Direct calls at an eligible shape: a non-BF16 weight and an
    // undersized output are both rejected before routing.
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let executor = load_with(&ctx, &package, &directory, &options).unwrap();
    mock::clear_launches();
    let err = executor
        .gemm(
            &executor.scratch.mlp_input,
            "layers.0.mlp.experts.w13_weight",
            &executor.scratch.shared_gate_up,
            5,
            512,
            2560,
        )
        .unwrap_err();
    assert!(
        matches!(&err, ExecutorError::InvalidPackage(message) if message.contains("not a BF16 tensor")),
        "{err}"
    );
    assert!(matches!(
        executor.gemm(
            &executor.scratch.mlp_input,
            "layers.0.mlp.gate.weight",
            &executor.scratch.shared_gate,
            5,
            512,
            2560,
        ),
        Err(ExecutorError::Cuda(CudaError::InvalidLength {
            what: "GEMM output",
            ..
        }))
    ));
    assert!(
        mock::launches()
            .iter()
            .all(|launch| launch.name != "bf16_small_gemm_kernel")
    );
}

#[test]
fn small_gemm_triton_load_checks_the_build_tile_constants() {
    let load_with_const = |kernel: &str, variant: Option<&str>, name: &str, value: u32| {
        let directory = kernels();
        let manifest_path = directory.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let entry = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["name"] == kernel)
            .unwrap_or_else(|| panic!("kernel {kernel} in manifest"));
        let build = match variant {
            Some(label) => entry["variants"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|build| build["name"] == label)
                .unwrap_or_else(|| panic!("variant {label} in manifest")),
            None => entry,
        };
        build["constexprs"][name] = serde_json::json!(value);
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let ctx = context();
        let package = package_with_gemm_weights();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Triton,
            ..ExecutorOptions::default()
        };
        load_with(&ctx, &package, &directory, &options)
            .map(|_| ())
            .map_err(|error| error.to_string())
    };
    // BLOCK_M must cover the routed M range; a larger tile is fine.
    let error = load_with_const("bf16_small_gemm", None, "BLOCK_M", 8).unwrap_err();
    assert!(error.contains("BLOCK_M=8"), "{error}");
    load_with_const("bf16_small_gemm", None, "BLOCK_M", 32).unwrap();
    // Both builds must use the executor's SPLIT_K.
    let error = load_with_const("bf16_small_gemm", None, "SPLIT_K", 4).unwrap_err();
    assert!(
        error.contains("bf16_small_gemm") && error.contains("SPLIT_K=4"),
        "{error}"
    );
    let error = load_with_const("bf16_gemv_reduce", Some("splitk8"), "SPLIT_K", 4).unwrap_err();
    assert!(
        error.contains("bf16_gemv_reduce/splitk8") && error.contains("SPLIT_K=4"),
        "{error}"
    );
}

#[test]
fn small_gemm_triton_step_routes_only_latency_bound_shapes_at_small_m() {
    let run = |requests: usize| {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Triton,
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let decodes: Vec<_> = (0..requests)
            .map(|_| decode(executor.acquire().unwrap(), 5))
            .collect();
        mock::clear_launches();
        crate::cuda::cublaslt::mock::clear_calls();
        executor.step(&decodes).unwrap();
        let small: Vec<_> = mock::launches()
            .into_iter()
            .filter(|launch| launch.name == "bf16_small_gemm_kernel")
            .map(|launch| launch.grid)
            .collect();
        let reduces = mock::launches()
            .into_iter()
            .filter(|launch| launch.name == "bf16_gemv_reduce_kernel")
            .count();
        let matmuls = crate::cuda::cublaslt::mock::calls()
            .iter()
            .filter(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. }))
            .count();
        (small, reduces, matmuls)
    };
    // M=5: hc down/up (x2 mixes), ba, router, gate_up, shared down and
    // the N=1 gate take the split-K kernel, each followed by its
    // reducer; only the 2560x6144 out projection stays on cuBLASLt.
    let (small, reduces, matmuls) = run(1);
    assert_eq!(
        small,
        [
            [6, 8, 1],   // hc down 336
            [160, 8, 1], // hc up 10240
            [2, 8, 1],   // ba 96
            [6, 8, 1],
            [160, 8, 1],
            [8, 8, 1],  // router 512
            [20, 8, 1], // gate_up 1280
            [40, 8, 1], // shared down 2560
            [1, 8, 1],  // shared gate 1
        ]
    );
    assert_eq!(reduces, small.len());
    assert_eq!(matmuls, 1);
    // M=20 is past the kernel's row ceiling: everything stays cuBLAS.
    let (small, reduces, matmuls) = run(4);
    assert!(small.is_empty());
    assert_eq!(reduces, 0);
    assert_eq!(matmuls, 10);
}

#[test]
fn small_gemm_mode_is_part_of_the_graph_key() {
    let key_for = |mode: SmallGemm| {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: mode,
            cuda_graph: true,
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let request = executor.acquire().unwrap();
        executor
            .graph_key(
                &[decode(request, 5)],
                StagedStep {
                    tokens: 5,
                    qsa_contiguous_full80: false,
                    qsa_contiguous_pages: false,
                    qsa_uniform_five: false,
                    qsa_extended_ring: false,
                    qsa_skip_ring_write: false,
                },
            )
            .unwrap()
    };
    let cublas = key_for(SmallGemm::Cublas);
    assert_eq!(cublas.small_gemm, SmallGemm::Cublas);
    for mode in [SmallGemm::Fused, SmallGemm::Triton] {
        let key = key_for(mode);
        assert_eq!(key.small_gemm, mode);
        let mut expected = cublas;
        expected.small_gemm = mode;
        assert_eq!(key, expected, "only the mode differs for {mode:?}");
    }
}

#[test]
fn marlin_hybrid_keeps_both_layouts_and_splits_at_m1() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_directory = marlin_kernels();
    let options = ExecutorOptions {
        moe_backend: MoeBackend::MarlinHybrid,
        marlin_kernels: Some(marlin_directory.0.clone()),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(executor.footprint.weights >= marlin::HYBRID_LAYER_EXTRA_BYTES);

    let tensor_address = |name: &str| match executor.tensors.get(name) {
        Some(TensorBuffer::U8(buffer)) => buffer.address(),
        _ => panic!("missing U8 tensor {name}"),
    };
    let original = tensor_address("layers.0.mlp.experts.w13_weight");
    let repacked = tensor_address("layers.0.mlp.experts.w13_weight.marlin");
    assert_ne!(original, repacked);

    // M == 1: the Triton experts read the original ModelOpt tensors and
    // no Marlin kernel launches.
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, 1)]).unwrap();
    let launches = mock::launches();
    let gate_up = launches
        .iter()
        .find(|launch| launch.name == "nvfp4_gate_up_kernel")
        .expect("Triton gate_up at M=1");
    assert_eq!(gate_up.arguments[1], original);
    assert!(
        !launches
            .iter()
            .any(|launch| launch.name.starts_with("marlin_"))
    );

    // M >= 2: Marlin reads the `.marlin` copies; no Triton expert kernel.
    for tokens in 2..=5 {
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        executor.step(&[decode(request, tokens)]).unwrap();
        let launches = mock::launches();
        assert!(
            !launches
                .iter()
                .any(|launch| launch.name.starts_with("nvfp4_")),
            "tokens {tokens}"
        );
        let gemms: Vec<_> = launches
            .iter()
            .filter(|launch| launch.name == "marlin_nvfp4_m8_k64_n128_t128")
            .collect();
        assert_eq!(gemms.len(), 2, "tokens {tokens}");
        assert_eq!(gemms[0].arguments[1], repacked, "tokens {tokens}");
    }
}

#[test]
fn moe_tuning_is_rejected_for_pure_marlin_but_loaded_for_hybrid() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_directory = marlin_kernels();
    let mut options = write_moe_tuning(&directory, &[("nvfp4_gate_up", 1, "default")]);
    options.marlin_kernels = Some(marlin_directory.0.clone());

    options.moe_backend = MoeBackend::Marlin;
    assert!(matches!(
        load_with(&ctx, &package, &directory, &options),
        Err(ExecutorError::Tuning(_))
    ));

    options.moe_backend = MoeBackend::MarlinHybrid;
    let executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(executor.moe_tuning.is_some());
}

/// Token ids staged without PLE must still be one per row: a mismatch is a
/// typed error before the step starts, not a slice panic mid-staging.
#[test]
fn mismatched_token_ids_without_ple_are_rejected() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let request = executor.acquire().unwrap();
    let mut bad = decode(request, 1);
    bad.token_ids = (0..81).collect();
    assert!(matches!(
        executor.step(&[bad]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    executor.step(&[decode(request, 1)]).unwrap();
    executor.commit(request, 0).unwrap();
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
    let executor0 = load_range(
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
    let executor1 = load_range(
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
    let mut executor = load_range(ctx1, &package, &directory, &options).unwrap();
    executor.install_shared_lm_head(shared).unwrap();
    let drafter = MtpDrafter::new(executor, host)
        .unwrap()
        .into_batched()
        .unwrap();
    let backend = BatchedMtpBackend::new(generator, drafter, K).unwrap();
    // No EOS id is ever produced by the mock (argmax 0), and mock drafts are
    // 0 too, so every round accepts all K drafts.
    let mut engine = BatchedScheduler::new(backend, 2, 80, CONTEXT, vec![-1]);
    // 6 + 52 + 6 = 64 and (52 - 1) % (K + 1) == 1: the last round has one
    // token of budget left, so its draft chain wastes the most positions.
    let prompt: Vec<i64> = vec![1, 2, 3, 4, 5, 6];
    let reserve = K.max(2 * K - 2);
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

/// Batched prefill (Unit JJJ) forces prefill mode for steps of any size; a
/// <=5-row prefill step under `--gdn-kernels fused-exact` must still take
/// the final-state-only builds, not the per-token decode kernels whose
/// snapshots the prefill commit would skip (review finding: tokens 1..n-1
/// dropped out of GDN state).
#[test]
fn small_prefill_steps_under_fused_exact_use_final_state_builds() {
    for mode in [GdnKernels::FusedExact, GdnKernels::FusedBatch] {
        let ctx = context();
        let package = hybrid_package_through(23, true);
        let directory = kernels();
        let qsa = qsa_kernels();
        let ple_dir = embedding_directory();
        let mut executor = load_range(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                qsa_kernels: Some(qsa.0.clone()),
                gdn_kernels: mode,
                ..ple_options(&package, &ple_dir)
            },
        )
        .unwrap();
        for (requests, tokens) in [(1, 3), (2, 2)] {
            let slots: Vec<_> = (0..requests)
                .map(|_| {
                    let request = executor.acquire().unwrap();
                    executor.initialize_fresh(request).unwrap();
                    request
                })
                .collect();
            let batch: Vec<_> = slots
                .iter()
                .map(|request| DecodeRequest {
                    tokens_bf16: Vec::new(),
                    token_ids: (1..=tokens as i64).collect(),
                    ..decode(*request, tokens)
                })
                .collect();
            mock::clear_launches();
            executor.step_generation_prefill_timed(&batch).unwrap();
            let launches = mock::launches();
            assert!(
                !launches.iter().any(|launch| {
                    launch.name == "gdn_conv_prepare_kernel"
                        || launch.name == "gdn_recurrent_prepared_kernel"
                }),
                "{requests}x{tokens} prefill must not use the fused decode kernels"
            );
            for request in slots {
                executor.commit(request, tokens - 1).unwrap();
                assert_eq!(
                    executor.committed_position(request).unwrap(),
                    tokens as i64 - 1
                );
                executor.release(request).unwrap();
            }
        }
    }
}

/// `--perf-requests N` times one flattened N-request decode step.
#[test]
fn perf_step_batches_several_requests() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let executor = load(&ctx, &package, &directory);
    mock::clear_launches();
    let report = perf::run_perf_with_executor(
        executor,
        5,
        4,
        perf::PerfInputs::Zero,
        0,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(report.benchmark.steps.len(), 2);
    // Each timed step is one flattened 4 x 5 = 20-row, 4-request step.
    let launches: Vec<_> = step_launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    let expected = golden(20, 4);
    assert_eq!(launches.len(), 3 * expected.len());
    assert_eq!(launches[expected.len()..2 * expected.len()], expected[..]);
}

#[test]
fn marlin_warp_alignment_keeps_gemm_arguments_and_accepts_legacy_manifests() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_directory = marlin_kernels();
    let mut options = ExecutorOptions {
        moe_backend: MoeBackend::Marlin,
        marlin_kernels: Some(marlin_directory.0.clone()),
        moe_align: MoeAlign::Warp,
        ..ExecutorOptions::default()
    };
    let error = load_with(&ctx, &package, &directory, &options)
        .err()
        .unwrap();
    assert!(error.to_string().contains("rebuilt marlin_moe"));
    let manifest_path = marlin_directory.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let mut warp = entries
        .iter()
        .find(|k| k["name"] == "marlin_moe_align8")
        .unwrap()
        .clone();
    warp["name"] = serde_json::json!("marlin_moe_align8_warp");
    warp["entry_symbol"] = serde_json::json!("marlin_moe_align8_warp");
    entries.push(warp);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let request = executor.acquire().unwrap();
    for tokens in [5, 40, 80] {
        mock::clear_launches();
        if tokens > 5 {
            executor
                .bench_step_prefill(&[decode(request, tokens)])
                .unwrap();
        } else {
            executor.step(&[decode(request, tokens)]).unwrap();
        }
        let launches = mock::launches();
        let align = launches
            .iter()
            .find(|l| l.name == "marlin_moe_align8_warp")
            .unwrap();
        assert_eq!(align.grid, [1, 1, 1]);
        assert_eq!(align.block, [256, 1, 1]);
        assert_eq!(&align.arguments[4..], &[tokens as u64, 4384, 548]);
        assert!(!launches.iter().any(|l| l.name == "marlin_moe_align8"));
        let gemms: Vec<_> = launches
            .iter()
            .filter(|l| l.name.starts_with("marlin_nvfp4_m8_"))
            .collect();
        assert_eq!(gemms.len(), 2);
        assert_eq!(
            &gemms[0].arguments[13..18],
            &[10, 0, tokens as u64, 1280, 2560]
        );
        assert_eq!(
            &gemms[1].arguments[13..18],
            &[1, 1, tokens as u64 * 10, 2560, 640]
        );
        executor.commit(request, tokens - 1).unwrap();
    }
    options.moe_backend = MoeBackend::Triton;
    assert!(
        load_with(&ctx, &package, &directory, &options)
            .err()
            .unwrap()
            .to_string()
            .contains("requires a Marlin")
    );
    assert_eq!(MoeAlign::default(), MoeAlign::Legacy);
    assert_eq!(MoeAlign::parse("warp").unwrap(), MoeAlign::Warp);
    assert!(MoeAlign::parse("atomic").is_err());
}

#[test]
fn perf_random_inputs_keep_timed_launches_and_report_routing_outside_graphs() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    executor.kernel_timing = true;
    let report = perf::run_perf_with_executor(
        executor,
        5,
        8,
        perf::PerfInputs::Random,
        1,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(report.inputs, perf::PerfInputs::Random);
    assert_eq!(report.routing_source, "seeded-uniform-fallback");
    assert_eq!(report.model_router_routing.len(), 1);
    assert_eq!(report.model_router_routing[0].distinct_experts, 1);
    assert_eq!(report.model_router_routing[0].status(), "partial-collapse");
    assert_eq!(report.benchmark.steps.len(), 2);
    assert_eq!(
        report.benchmark.kernel_launches_per_step,
        Some(golden(40, 8).len())
    );
    assert_eq!(report.routing.len(), 1);
    assert_eq!(report.routing[0].layer, 0);
    assert_eq!(report.routing[0].pairs, 400);
    // The mock does not execute the router. The downloaded buffer contains zeros.
    assert_eq!(report.routing[0].distinct_experts, 1);
}

#[test]
fn perf_random_fallback_recaptures_graphs_and_times_only_replays() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..ExecutorOptions::default()
    };
    let executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let report = perf::run_perf_with_executor(
        executor,
        5,
        1,
        perf::PerfInputs::Random,
        1,
        2,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(report.routing_source, "seeded-uniform-fallback");
    assert_eq!(report.model_router_routing.len(), 1);
    assert_eq!(report.model_router_routing[0].distinct_experts, 1);
    assert_eq!(report.model_router_routing[0].status(), "partial-collapse");
    assert_eq!(report.benchmark.steps.len(), 2);
    assert_eq!(report.benchmark.graph_replay_steps, 2);
    assert!(
        report
            .benchmark
            .steps
            .iter()
            .all(|s| s.graph.replay && s.kernels.is_empty())
    );
}

#[test]
fn perf_partial_collapse_restarts_and_retains_model_routing() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let executor = load(&ctx, &package, &directory);
    let history = executor.scratch.router_ids_history.address();
    for distinct in [40, 400] {
        let bytes = (0_i32..800)
            .flat_map(|p| (p % distinct).to_le_bytes())
            .collect();
        mock::queue_download_contents(history, bytes);
    }
    let report = perf::run_perf_with_executor(
        executor,
        5,
        16,
        perf::PerfInputs::Random,
        0,
        1,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert_eq!(report.routing_source, "seeded-uniform-fallback");
    assert_eq!(report.model_router_routing[0].distinct_experts, 40);
    assert_eq!(report.model_router_routing[0].status(), "partial-collapse");
    assert_eq!(report.routing[0].distinct_experts, 400);
    assert_eq!(report.routing[0].status(), "uniform-range");
}

#[test]
fn perf_fallback_checks_real_router_logits() {
    for nonfinite in [0x7f80, 0xff80, 0x7fc0] {
        let ctx = context();
        let package = tiny_package();
        let directory = kernels();
        let executor = load(&ctx, &package, &directory);
        let logits = executor.scratch.router_logits[0].address();
        mock::queue_download_contents(logits, bf16_bytes(&vec![0; 5 * 512]));
        let mut bad = vec![0; 5 * 512];
        bad[5 * 512 - 1] = nonfinite;
        mock::queue_download_contents(logits, bf16_bytes(&bad));
        let error = perf::run_perf_with_executor(
            executor,
            5,
            1,
            perf::PerfInputs::Random,
            0,
            1,
            crate::executor::e1::PhaseTiming::default(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("layer 0: non-finite logits"),
            "{error}"
        );
    }
}

#[test]
fn perf_probe_checks_final_streams_and_last_moe_output() {
    for (pipeline_payload, target) in [(false, "streams"), (true, "streams"), (false, "moe")] {
        let ctx = context();
        let package = tiny_package();
        let directory = kernels();
        let options = ExecutorOptions {
            pipeline_payload,
            ..ExecutorOptions::default()
        };
        let executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let (buffer, width, message) = if target == "moe" {
            (
                &executor.scratch.pending_block,
                HIDDEN_SIZE,
                "last layer MoE output",
            )
        } else {
            let streams = if pipeline_payload {
                &executor.scratch.streams_a
            } else {
                &executor.scratch.streams_b
            };
            (streams, HC_WIDTH, "final streams")
        };
        let mut bad = vec![0; 5 * width];
        bad[5 * width - 1] = 0x7fc0;
        mock::queue_download_contents(buffer.address(), bf16_bytes(&bad));
        let error = perf::run_perf_with_executor(
            executor,
            5,
            1,
            perf::PerfInputs::Zero,
            0,
            1,
            crate::executor::e1::PhaseTiming::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

/// Launches, uploads, downloads and peer copies recorded while `step` ran.
type StepTrace = (
    Vec<mock::LaunchRecord>,
    Vec<Vec<u8>>,
    Vec<usize>,
    Vec<mock::DeviceCopy>,
);

fn traced<T>(step: impl FnOnce() -> T) -> (T, StepTrace) {
    mock::clear_launches();
    mock::clear_uploads();
    mock::clear_peer_copies();
    let output = step();
    let trace = (
        mock::launches(),
        mock::upload_contents(),
        mock::downloads(),
        mock::peer_copies(),
    );
    (output, trace)
}

/// The copies `fork` must queue on `executor` for a source in slot `from`
/// committed at `position` with live recurrent row `recurrent`, as
/// (source, destination, bytes).
fn expected_fork_copies(
    executor: &Layer0Executor<'_>,
    (from, to): (usize, usize),
    position: usize,
    recurrent: usize,
) -> Vec<(u64, u64, usize)> {
    let mut copies = Vec::new();
    let mut push = |base: u64, width: usize, stride: usize, offset: usize, len: usize| {
        if len > 0 {
            copies.push((
                base + ((from * stride + offset) * width) as u64,
                base + ((to * stride + offset) * width) as u64,
                len * width,
            ));
        }
    };
    let rows = position + 1;
    for pool in &executor.states {
        match pool {
            LayerPools::Gdn(pool) => {
                let conv = CONV_DIM * 7;
                push(pool.conv.address(), 2, conv, conv, conv);
                let row = MAX_TOKENS * RECURRENT_STATE_ELEMENTS;
                push(
                    pool.recurrent.address(),
                    4,
                    row,
                    (1 + recurrent) * RECURRENT_STATE_ELEMENTS,
                    RECURRENT_STATE_ELEMENTS,
                );
            }
            LayerPools::Qsa(caches) => {
                let context = executor.qsa.as_ref().unwrap().max_context;
                for buffer in [&caches.key, &caches.value] {
                    push(buffer.address(), 2, context * QSA_ROW, 0, rows * QSA_ROW);
                }
                push(
                    caches.compressed.address(),
                    2,
                    context / COMPRESS_RATIO * INDEX_DIM,
                    0,
                    rows / COMPRESS_RATIO * INDEX_DIM,
                );
                push(
                    caches.ring.address(),
                    2,
                    RING * INDEX_DIM,
                    0,
                    RING * INDEX_DIM,
                );
            }
        }
    }
    if let Some(ple) = &executor.ple {
        let len = PLE_STATE_ELEMENTS;
        push(ple.state.address(), 2, len, len, len);
    }
    copies
}

fn sorted_copies(copies: &[mock::DeviceCopy]) -> Vec<(u64, u64, usize)> {
    let mut copies: Vec<_> = copies
        .iter()
        .map(|copy| (copy.source, copy.destination, copy.bytes))
        .collect();
    copies.sort();
    copies
}

/// Prefills one final-state-only chunk (live recurrent row 0): [1..=6]
/// ends at position 5 inside an open QSA group, and with `closed` two more
/// tokens end at position 7 on a closed group, where a prefix cut on the
/// prefill chunk grid lands. Then, with `verify`, one MTP verify accepting
/// both drafts (three positions further, live recurrent row 2).
fn fork_prefix(
    generator: &mut generate::BatchedGenerator<'_, '_>,
    request: generate::BatchedRequest,
    verify: bool,
    closed: bool,
) {
    let tokens: &[i64] = if closed {
        &[1, 2, 3, 4, 5, 6, 7, 1]
    } else {
        &[1, 2, 3, 4, 5, 6]
    };
    generator.prefill_chunk_mtp(request, tokens).unwrap();
    let position = tokens.len() as i64 - 1;
    assert_eq!(
        generator.committed_positions(request).unwrap(),
        (position, position)
    );
    if verify {
        queue_verify_argmax(generator, &[3, 4, 5]);
        let outcome = generator.verify_step(&[(request, 0, &[3, 4])]).unwrap();
        assert_eq!(outcome[0].accepted.count, 2);
    }
}

struct ForkRun {
    target_traces: Vec<StepTrace>,
    target_tokens: Vec<i32>,
    target_positions: Vec<(i64, i64)>,
    /// Rank 0's PLE n-gram context; the mock PLE table gathers equal rows
    /// for any context, so the traces alone do not pin it.
    target_ngram: [i64; 2],
    source_traces: Vec<StepTrace>,
    source_positions: Vec<(i64, i64)>,
}

/// Slot 0 holds a filler, slot 1 the source (prefix only), slot 2 the
/// target: forked from the source, or admitted and given the same prefix.
/// Then target and source alternate a tail of prefill, decode and verify
/// steps; each step's trace is recorded.
fn fork_or_solo_run(peer: bool, verify: bool, closed: bool, fork: bool) -> ForkRun {
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
    let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, false, true);
    mock::enable_upload_contents();
    let _filler = generator.admit().unwrap();
    let source = generator.admit().unwrap();
    fork_prefix(&mut generator, source, verify, closed);
    mock::clear_device_copies();
    let target = if fork {
        let target = generator.fork(source).unwrap();
        let position = if closed { 7 } else { 5 } + if verify { 3 } else { 0 };
        let recurrent = if verify { 2 } else { 0 };
        let mut expected = Vec::new();
        expected.extend(expected_fork_copies(
            generator.rank0_executor(),
            (1, 2),
            position,
            recurrent,
        ));
        expected.extend(expected_fork_copies(
            generator.rank1_executor(),
            (1, 2),
            position,
            recurrent,
        ));
        expected.sort();
        assert_eq!(
            sorted_copies(&mock::device_copies()),
            expected,
            "peer={peer} verify={verify} closed={closed}"
        );
        target
    } else {
        let target = generator.admit().unwrap();
        fork_prefix(&mut generator, target, verify, closed);
        target
    };
    assert_eq!(target.rank0.slot_index(), 2);
    assert_eq!(target.rank1.slot_index(), 2);
    let mut run = ForkRun {
        target_traces: Vec::new(),
        target_tokens: Vec::new(),
        target_positions: vec![generator.committed_positions(target).unwrap()],
        target_ngram: generator.rank0_executor().slots[2].ngram_context,
        source_traces: Vec::new(),
        source_positions: Vec::new(),
    };
    let step = |generator: &mut generate::BatchedGenerator<'_, '_>,
                request: generate::BatchedRequest,
                kind: usize|
     -> (Vec<i32>, StepTrace) {
        traced(|| match kind {
            0 => vec![
                generator
                    .prefill_chunk_mtp(request, &[5, 6, 7])
                    .unwrap()
                    .next_token,
            ],
            1 => generator.decode_step(&[(request, 3)]).unwrap(),
            _ => {
                queue_verify_argmax(generator, &[0; 4]);
                let outcome = generator.verify_step(&[(request, 4, &[0, 0, 0])]).unwrap();
                outcome[0].accepted.emitted.clone()
            }
        })
    };
    for kind in 0..3 {
        let (tokens, trace) = step(&mut generator, target, kind);
        run.target_tokens.extend(tokens);
        run.target_traces.push(trace);
        run.target_positions
            .push(generator.committed_positions(target).unwrap());
        let (_, trace) = step(&mut generator, source, kind);
        run.source_traces.push(trace);
        run.source_positions
            .push(generator.committed_positions(source).unwrap());
        // Stepping the source leaves the target where its own step put it.
        assert_eq!(
            generator.committed_positions(target).unwrap(),
            *run.target_positions.last().unwrap()
        );
    }
    run
}

#[test]
fn batched_generator_fork_continues_exactly_like_a_solo_request() {
    for (peer, verify, closed) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
        (true, true, true),
    ] {
        let solo = fork_or_solo_run(peer, verify, closed, false);
        let forked = fork_or_solo_run(peer, verify, closed, true);
        let label = format!("peer={peer} verify={verify} closed={closed}");
        assert_eq!(forked.target_positions, solo.target_positions, "{label}");
        assert_eq!(forked.target_tokens, solo.target_tokens, "{label}");
        assert_eq!(forked.target_ngram, solo.target_ngram, "{label}");
        assert_ne!(solo.target_ngram, [0; 2], "{label}");
        for (step, (fork, solo)) in forked
            .target_traces
            .iter()
            .zip(&solo.target_traces)
            .enumerate()
        {
            assert!(!fork.0.is_empty());
            assert_eq!(fork, solo, "target step {step}: {label}");
        }
        // The source after the fork behaves as if the fork never happened.
        assert_eq!(forked.source_positions, solo.source_positions, "{label}");
        for (step, (fork, solo)) in forked
            .source_traces
            .iter()
            .zip(&solo.source_traces)
            .enumerate()
        {
            assert_eq!(fork, solo, "source step {step}: {label}");
        }
    }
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
    mock::reset();
    let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
    let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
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
fn fork_rejects_a_pending_source_and_copies_the_live_recurrent_row() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
    let _filler = executor.acquire().unwrap();
    let source = executor.acquire().unwrap();
    executor.step(&[decode(source, 5)]).unwrap();
    assert!(matches!(
        executor.fork(source),
        Err(ExecutorError::StepPending)
    ));
    assert_eq!(
        executor.slots.iter().filter(|slot| slot.is_free()).count(),
        MAX_REQUESTS - 2
    );
    executor.commit(source, 3).unwrap();
    mock::clear_device_copies();
    let fork = executor.fork(source).unwrap();
    assert_eq!(fork.slot_index(), 2);
    assert_eq!(sorted_copies(&mock::device_copies()), {
        let mut expected = expected_fork_copies(&executor, (1, 2), 4, 3);
        expected.sort();
        expected
    });
    let (copied, original) = (&executor.slots[2], &executor.slots[1]);
    assert_eq!(copied.state, SlotState::Ready);
    assert_eq!(
        (
            copied.position,
            copied.recurrent_index,
            copied.ngram_context
        ),
        (
            original.position,
            original.recurrent_index,
            original.ngram_context
        )
    );
    assert_eq!((copied.position, copied.recurrent_index), (4, 3));
    // The fork's next decode reads its own live row, staged like the source's.
    executor.step(&[decode(fork, 1)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        4
    );
    assert_eq!(executor.staging.conv_indices.as_slice().unwrap()[0], 3);
}

#[test]
fn batched_mtp_drafter_fork_copies_base_position_and_isolates_slots() {
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    let run = |fork: bool| {
        let ctx = context();
        let mut drafter = batched_test_drafter(&ctx);
        mock::enable_upload_contents();
        let _filler = drafter.admit().unwrap();
        let source = drafter.admit().unwrap();
        let prefix = |drafter: &mut super::mtp::BatchedMtpDrafter<'_>, request| {
            drafter.absorb(request, &[1, 2, 3], &multi(3)).unwrap();
            drafter
                .draft_after_target(request, &[4, 5], &multi(2), 2)
                .unwrap();
        };
        prefix(&mut drafter, source);
        let target = if fork {
            let target = drafter.fork(source).unwrap();
            assert_eq!(drafter.base_position(target), drafter.base_position(source));
            assert_eq!(
                drafter.committed_position(target).unwrap(),
                drafter.committed_position(source).unwrap()
            );
            target
        } else {
            let target = drafter.admit().unwrap();
            prefix(&mut drafter, target);
            target
        };
        assert_eq!(target.slot_index(), 2);
        let mut observed = vec![(
            drafter.base_position(target),
            drafter.committed_position(target).unwrap(),
        )];
        let mut traces = Vec::new();
        for (request, ids) in [(target, [6, 7]), (source, [1, 2]), (target, [3, 4])] {
            let (_, trace) = traced(|| drafter.absorb(request, &ids, &multi(2)).unwrap());
            traces.push(trace);
            for request in [target, source] {
                observed.push((
                    drafter.base_position(request),
                    drafter.committed_position(request).unwrap(),
                ));
            }
        }
        (observed, traces)
    };
    let (solo, solo_traces) = run(false);
    let (forked, forked_traces) = run(true);
    assert_eq!(forked, solo);
    assert_eq!(
        forked[0],
        (4, 5),
        "base and speculative position both copied"
    );
    for (step, (fork, solo)) in forked_traces.iter().zip(&solo_traces).enumerate() {
        assert!(!fork.0.is_empty());
        assert_eq!(fork, solo, "step {step}");
    }
}

/// Overlapped batched prefill (Unit IIII, docs/pp-overlap-prefill.md): the
/// real scheduler and backends on the mock driver, with and without
/// `--pp-overlap-prefill`.
mod overlap_prefill {
    use std::collections::BTreeMap;

    use super::*;
    use crate::serve::engine::{
        BatchBackend, BatchEvent, BatchPrefillInput, BatchedEngine, BatchedMtpBackend,
        BatchedScheduler, GroupMember,
    };
    use mock::StreamOp;

    const DRAFTS: usize = 2;

    #[derive(Clone, Copy, Debug)]
    struct Setup {
        peer: bool,
        mtp: bool,
        batched_prefill: bool,
        chunk: usize,
        cuda_graph: bool,
    }

    fn generator(
        peer: bool,
        head_multi: bool,
        cuda_graph: bool,
    ) -> generate::BatchedGenerator<'static, 'static> {
        mock::reset();
        let ctx0: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
        let ctx1: &'static Context =
            Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
        batched_test_generator_opts(ctx0, ctx1, peer, cuda_graph, head_multi)
    }

    fn mtp_backend(peer: bool, overlap: bool) -> BatchedMtpBackend {
        graph_mtp_backend(peer, overlap, false)
    }

    fn graph_mtp_backend(peer: bool, overlap: bool, cuda_graph: bool) -> BatchedMtpBackend {
        let mut generator = generator(peer, true, cuda_graph);
        generator.set_overlap_prefill(overlap).unwrap();
        let ctx1 = generator.rank1_executor().context;
        let drafter = batched_distinct_drafter_with(ctx1, cuda_graph).0;
        BatchedMtpBackend::new(generator, drafter, DRAFTS).unwrap()
    }

    fn plain_backend(peer: bool, overlap: bool) -> generate::BatchedGenerator<'static, 'static> {
        graph_plain_backend(peer, overlap, false)
    }

    fn graph_plain_backend(
        peer: bool,
        overlap: bool,
        cuda_graph: bool,
    ) -> generate::BatchedGenerator<'static, 'static> {
        let mut generator = generator(peer, false, cuda_graph);
        generator.set_overlap_prefill(overlap).unwrap();
        generator
    }

    fn positions(executor: &Layer0Executor<'_>) -> Vec<i64> {
        executor.slots.iter().map(|slot| slot.position).collect()
    }

    fn no_pending_step(executor: &Layer0Executor<'_>) -> bool {
        executor.slots.iter().all(|slot| !slot.is_pending())
    }

    #[derive(Clone, Debug, PartialEq)]
    enum TraceOp {
        Launch(mock::LaunchRecord),
        PeerCopy(mock::DeviceCopy),
    }

    /// Every stream's own launches and peer copies, in its enqueue order.
    /// Needs the launch and copy lists whole since `mock::reset`.
    fn stream_traces() -> BTreeMap<usize, Vec<TraceOp>> {
        let mut launches = mock::launches().into_iter();
        let mut copies = mock::peer_copies().into_iter();
        let mut traces: BTreeMap<usize, Vec<TraceOp>> = BTreeMap::new();
        for op in mock::stream_log() {
            match op {
                StreamOp::Launch { stream } => traces.entry(stream).or_default().push(
                    TraceOp::Launch(launches.next().expect("one record per launch")),
                ),
                StreamOp::PeerCopy { stream } => traces.entry(stream).or_default().push(
                    TraceOp::PeerCopy(copies.next().expect("one record per copy")),
                ),
                _ => {}
            }
        }
        traces
    }

    enum Act {
        Submit(u64, Vec<i64>, usize),
        Group(Vec<(u64, Vec<i64>, usize)>, usize),
        Cancel(u64),
    }

    /// Committed positions of every slot on rank 1 and the drafter
    /// (committed, base); empty drafter list without MTP.
    type Device1 = (Vec<i64>, Vec<(i64, i64)>);

    struct Run {
        /// Per scheduler step: its events and rank 0's committed positions.
        steps: Vec<(Vec<BatchEvent>, Vec<i64>)>,
        device1: Vec<Device1>,
        traces: BTreeMap<usize, Vec<TraceOp>>,
        /// Upload contents per destination buffer, in order.
        uploads: BTreeMap<u64, Vec<Vec<u8>>>,
        device_copies: BTreeMap<u64, Vec<mock::DeviceCopy>>,
        downloads: Vec<usize>,
        graph_launches: usize,
        /// Drafter's `scratch.normed` address when MTP is enabled.
        drafter_normed: Option<u64>,
    }

    fn drive<B: BatchBackend>(
        mut engine: BatchedScheduler<B>,
        script: &[(usize, Act)],
        drafter_normed: Option<u64>,
        probe: impl Fn(&B) -> (Vec<i64>, Device1),
    ) -> Run {
        mock::enable_upload_contents();
        mock::clear_uploads();
        let (mut steps, mut device1) = (Vec::new(), Vec::new());
        for step in 0.. {
            assert!(step < 500, "scheduler did not go idle");
            for (_, act) in script.iter().filter(|(at, _)| *at == step) {
                match act {
                    Act::Submit(id, prompt, max_tokens) => {
                        engine.submit(*id, prompt.clone(), *max_tokens).unwrap();
                    }
                    Act::Group(members, hint) => engine
                        .submit_group(
                            members
                                .iter()
                                .map(|(id, prompt, max_tokens)| GroupMember {
                                    id: *id,
                                    prompt_ids: prompt.clone(),
                                    max_tokens: *max_tokens,
                                    sampling: sample::Sampling::GREEDY,
                                    thinking: false,
                                })
                                .collect(),
                            &[*hint],
                        )
                        .unwrap(),
                    Act::Cancel(id) => engine.cancel(*id).unwrap(),
                }
            }
            if engine.is_idle() {
                if script.iter().all(|(at, _)| *at <= step) {
                    break;
                }
                continue;
            }
            let mut events = Vec::new();
            engine.step(&mut events).unwrap();
            let (rank0, rest) = probe(engine.backend());
            steps.push((events, rank0));
            device1.push(rest);
        }
        let mut uploads: BTreeMap<u64, Vec<Vec<u8>>> = BTreeMap::new();
        for (upload, contents) in mock::uploads().into_iter().zip(mock::upload_contents()) {
            uploads
                .entry(upload.destination)
                .or_default()
                .push(contents);
        }
        let mut device_copies: BTreeMap<u64, Vec<mock::DeviceCopy>> = BTreeMap::new();
        for copy in mock::device_copies() {
            device_copies
                .entry(copy.destination)
                .or_default()
                .push(copy);
        }
        let mut downloads = mock::downloads();
        downloads.sort_unstable();
        Run {
            steps,
            device1,
            traces: stream_traces(),
            uploads,
            device_copies,
            downloads,
            graph_launches: mock::graph_launch_count(),
            drafter_normed,
        }
    }

    fn run(setup: Setup, overlap: bool, script: &[(usize, Act)]) -> Run {
        let eos = vec![-1];
        if setup.mtp {
            let backend = graph_mtp_backend(setup.peer, overlap, setup.cuda_graph);
            let drafter_normed = Some(backend.drafter().executor().scratch.normed.address());
            let engine = BatchedScheduler::new(backend, 8, setup.chunk, DEFAULT_MAX_CONTEXT, eos)
                .with_batched_prefill(setup.batched_prefill);
            drive(engine, script, drafter_normed, |backend| {
                let drafter = backend.drafter();
                (
                    positions(backend.generator().rank0_executor()),
                    (
                        positions(backend.generator().rank1_executor()),
                        positions(drafter.executor())
                            .into_iter()
                            .zip(drafter.base_positions().iter().copied())
                            .collect(),
                    ),
                )
            })
        } else {
            let engine = BatchedScheduler::new(
                graph_plain_backend(setup.peer, overlap, setup.cuda_graph),
                8,
                setup.chunk,
                DEFAULT_MAX_CONTEXT,
                eos,
            )
            .with_batched_prefill(setup.batched_prefill);
            drive(engine, script, None, |backend| {
                (
                    positions(backend.rank0_executor()),
                    (positions(backend.rank1_executor()), Vec::new()),
                )
            })
        }
    }

    fn strip_hidden_norms(traces: &BTreeMap<usize, Vec<TraceOp>>) -> BTreeMap<usize, Vec<TraceOp>> {
        traces
            .iter()
            .map(|(&stream, ops)| {
                let filtered = ops
                    .iter()
                    .filter(|op| {
                        !matches!(
                            op,
                            TraceOp::Launch(launch) if launch.name == "mtp_hidden_norm_kernel"
                        )
                    })
                    .cloned()
                    .collect();
                (stream, filtered)
            })
            .collect()
    }

    fn count_hidden_norms(traces: &BTreeMap<usize, Vec<TraceOp>>) -> usize {
        traces
            .values()
            .flat_map(|ops| ops.iter())
            .filter(|op| {
                matches!(
                    op,
                    TraceOp::Launch(launch) if launch.name == "mtp_hidden_norm_kernel"
                )
            })
            .count()
    }

    fn first_trace_difference(
        on: &BTreeMap<usize, Vec<TraceOp>>,
        off: &BTreeMap<usize, Vec<TraceOp>>,
    ) -> Option<String> {
        if on.keys().ne(off.keys()) {
            return Some("the runs used different streams".to_owned());
        }
        on.iter().zip(off.values()).find_map(|((stream, on), off)| {
            let at = on
                .iter()
                .zip(off)
                .position(|(on, off)| on != off)
                .or_else(|| (on.len() != off.len()).then_some(on.len().min(off.len())))?;
            Some(format!(
                "stream {stream:#x} op {at} of {} / {}: {:?} vs {:?}",
                on.len(),
                off.len(),
                on.get(at),
                off.get(at)
            ))
        })
    }

    /// Asserts the overlapped run equals the serial one wherever a request
    /// can observe it, and returns how many steps ended with a chunk staged.
    fn assert_same(on: &Run, off: &Run, what: &str) -> usize {
        assert_eq!(on.steps, off.steps, "events and rank-0 positions: {what}");
        let mut staged = 0;
        for (step, (on_device1, off_device1)) in on.device1.iter().zip(&off.device1).enumerate() {
            let rank0 = &on.steps[step].1;
            assert_eq!(&off_device1.0, rank0, "serial ranks agree: {what}");
            if &on_device1.0 == rank0 {
                assert_eq!(on_device1, off_device1, "step {step}: {what}");
            } else {
                staged += 1;
                assert!(
                    on_device1
                        .0
                        .iter()
                        .zip(rank0)
                        .all(|(rank1, rank0)| rank1 <= rank0),
                    "rank 1 only trails rank 0, step {step}: {what}"
                );
            }
        }
        assert!(on.device_copies == off.device_copies, "copies: {what}");
        assert_eq!(
            on.graph_launches, off.graph_launches,
            "graph replays: {what}"
        );
        if let Some(normed_buf) = on.drafter_normed {
            // Wave Q9: overlapped MTP prefill keeps rank 1's multi rows on GPU 1 and
            // runs bit-identical `mtp_hidden_norm` on device instead of downloading
            // `multi_bf16` and re-uploading host-normed hidden rows into `drafter.scratch.normed`.
            assert_eq!(
                first_trace_difference(
                    &strip_hidden_norms(&on.traces),
                    &strip_hidden_norms(&off.traces)
                ),
                None,
                "per-stream non-hidden-norm launches and peer copies: {what}"
            );
            assert!(
                count_hidden_norms(&on.traces) > count_hidden_norms(&off.traces),
                "overlapped MTP prefill must run device mtp_hidden_norm: {what}"
            );
            let mut on_uploads = on.uploads.clone();
            let mut off_uploads = off.uploads.clone();
            assert!(
                on_uploads.remove(&normed_buf).is_none(),
                "overlapped MTP prefill must not upload host-normed hidden rows: {what}"
            );
            assert!(
                off_uploads.remove(&normed_buf).is_some(),
                "serial MTP prefill uploads host-normed hidden rows: {what}"
            );
            assert!(
                on_uploads == off_uploads,
                "non-normed uploads per buffer: {what}"
            );
            assert!(
                on.downloads.len() < off.downloads.len(),
                "overlapped MTP prefill must skip rank-1 multi_bf16 downloads: {what}"
            );
        } else {
            assert_eq!(
                first_trace_difference(&on.traces, &off.traces),
                None,
                "per-stream launches and peer copies: {what}"
            );
            assert!(on.uploads == off.uploads, "uploads per buffer: {what}");
            assert_eq!(on.downloads, off.downloads, "downloads: {what}");
        }
        staged
    }

    fn ids(len: usize, salt: i64) -> Vec<i64> {
        (0..len as i64).map(|at| (at * 3 + salt) % 7 + 1).collect()
    }

    fn stream_of(op: &StreamOp) -> Option<usize> {
        match op {
            StreamOp::Launch { stream }
            | StreamOp::PeerCopy { stream }
            | StreamOp::Record { stream, .. }
            | StreamOp::Wait { stream, .. } => Some(*stream),
            StreamOp::EventDestroy { .. } => None,
        }
    }

    fn chunk_input<S: Copy>(
        slot: S,
        prompt: &[i64],
        range: std::ops::Range<usize>,
    ) -> BatchPrefillInput<'_, S> {
        BatchPrefillInput {
            slot,
            token_ids: &prompt[range.clone()],
            next_first: prompt.get(range.end).copied(),
            want_drafts: range.end == prompt.len(),
        }
    }

    /// Per request, each executor sees the same launches, peer copies,
    /// uploads and device copies with and without the flag, the scheduler
    /// emits the same events in the same steps, and all three executors
    /// hold the same committed positions whenever nothing is staged: one
    /// long request, a mix of requests that decode between prefill steps
    /// (one ends on its first token), and a start group whose prefix is
    /// forked, in host and peer modes, with and without MTP and
    /// `--batched-prefill`, on chunks above and below the five-row decode
    /// step, and with CUDA graphs replaying the small steps.
    #[test]
    fn overlapped_prefill_matches_serial_on_every_executor() {
        let prefix = ids(13, 2);
        let member = |tail: &[i64]| [prefix.as_slice(), tail].concat();
        let scenarios: [(&str, Vec<(usize, Act)>); 3] = [
            ("long", vec![(0, Act::Submit(1, ids(23, 0), 3))]),
            (
                "mixed",
                vec![
                    (0, Act::Submit(1, ids(4, 1), 6)),
                    (0, Act::Submit(2, ids(17, 3), 4)),
                    (2, Act::Submit(3, ids(9, 5), 2)),
                    (5, Act::Submit(4, ids(13, 4), 1)),
                ],
            ),
            (
                "group",
                vec![(
                    0,
                    Act::Group(
                        vec![
                            (1, member(&[5, 6, 7]), 3),
                            (2, member(&[3]), 1),
                            (3, member(&[1, 2, 4, 6, 3, 5, 7, 1]), 4),
                        ],
                        13,
                    ),
                )],
            ),
        ];
        for (chunk, cuda_graph) in [(6, false), (3, false), (3, true)] {
            for (peer, mtp, batched_prefill) in [
                (false, false, false),
                (true, false, false),
                (false, true, false),
                (true, true, false),
                (false, false, true),
                (true, false, true),
                (false, true, true),
                (true, true, true),
            ] {
                let setup = Setup {
                    peer,
                    mtp,
                    batched_prefill,
                    chunk,
                    cuda_graph,
                };
                for (name, script) in &scenarios {
                    let what = format!("{name} {setup:?}");
                    let off = run(setup, false, script);
                    let on = run(setup, true, script);
                    let staged = assert_same(&on, &off, &what);
                    assert_eq!(on.graph_launches > 0, cuda_graph, "{what}");
                    assert!(staged > 0, "nothing was ever staged: {what}");
                    if *name == "long" {
                        // Every chunk but the last waits staged for the next.
                        assert_eq!(staged, 23usize.div_ceil(chunk) - 1, "{what}");
                    }
                    assert!(
                        on.steps
                            .iter()
                            .flat_map(|(events, _)| events)
                            .all(|event| !matches!(event, BatchEvent::Failed { .. })),
                        "{what}"
                    );
                }
            }
        }
    }

    /// The engine `sm80-serve --max-batch N` builds honours
    /// `--pp-overlap-prefill`: its first prefill step launches on rank 0
    /// alone, and on both ranks without the flag.
    #[test]
    fn batched_engine_takes_overlapped_prefill_from_the_engine_config() {
        use crate::serve::engine::{EngineConfig, LoadedEngine, native_batched_engine};
        for overlap in [false, true] {
            mock::reset();
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let loaded = LoadedEngine {
                generator: overlapped_prefill_generator(ctx0, ctx1, false),
                drafter: None,
                draft_vocab: None,
                draft_head_additional_device_bytes: 0,
                payload_mode: generate::PpPayloadMode::Host,
                peer_access: None,
            };
            let mut config = EngineConfig::default();
            config.pp_overlap_prefill = overlap;
            config.prefill_chunk = 6;
            let mut engine = native_batched_engine(
                loaded,
                &config,
                2,
                false,
                false,
                false,
                0,
                vec![-1],
                None,
                None,
            )
            .unwrap();
            engine.submit(1, ids(14, 0), 2).unwrap();
            let mark = mock::stream_log().len();
            let mut events = Vec::new();
            engine.step(&mut events).unwrap();
            let streams: std::collections::BTreeSet<usize> = mock::stream_log()[mark..]
                .iter()
                .filter_map(|op| match op {
                    StreamOp::Launch { stream } => Some(*stream),
                    _ => None,
                })
                .collect();
            assert_eq!(
                streams.len(),
                if overlap { 1 } else { 2 },
                "overlap={overlap}"
            );
            while !engine.is_idle() {
                engine.step(&mut events).unwrap();
            }
            assert!(events.contains(&BatchEvent::Finished { id: 1, stop: false }));
        }
    }

    /// Cancelling a request whose chunk is staged finishes that chunk
    /// first, on every executor, and then frees its slots; the other
    /// requests and the executors' traces match the serial run.
    #[test]
    fn overlapped_prefill_cancel_drains_the_staged_request() {
        for cancelled in [1, 2] {
            let script = [
                (0, Act::Submit(1, ids(23, 0), 3)),
                (0, Act::Submit(2, ids(17, 3), 2)),
                (1, Act::Cancel(cancelled)),
            ];
            for (peer, mtp, batched_prefill) in [
                (false, true, false),
                (true, true, false),
                (true, false, true),
                (false, true, true),
            ] {
                let setup = Setup {
                    peer,
                    mtp,
                    batched_prefill,
                    chunk: 6,
                    cuda_graph: false,
                };
                let what = format!("cancel {cancelled} {setup:?}");
                let off = run(setup, false, &script);
                let on = run(setup, true, &script);
                // The cancel arrives with the first step on rank 0 only.
                assert_ne!(on.steps[0].1, on.device1[0].0, "{what}");
                assert_same(&on, &off, &what);
                let survivor = 3 - cancelled;
                assert!(
                    on.steps.iter().flat_map(|(events, _)| events).any(|event| {
                        matches!(event, BatchEvent::Finished { id, .. } if *id == survivor)
                    }),
                    "{what}"
                );
            }
        }
    }

    /// Cancelling a member of a start group while a chunk of its shared
    /// prefix is staged finishes that chunk before the group's slots are
    /// released, whether the member is the prefix owner or still unforked.
    #[test]
    fn overlapped_prefill_group_cancel_drains_the_staged_prefix() {
        let prefix = ids(13, 2);
        let member = |tail: &[i64]| [prefix.as_slice(), tail].concat();
        for cancelled in [1, 2] {
            let script = [
                (
                    0,
                    Act::Group(
                        vec![
                            (1, member(&[5, 6, 7]), 3),
                            (2, member(&[3]), 1),
                            (3, member(&[1, 2, 4]), 2),
                        ],
                        12,
                    ),
                ),
                (0, Act::Submit(9, ids(11, 3), 2)),
                (1, Act::Cancel(cancelled)),
            ];
            for (peer, mtp, batched_prefill) in [
                (false, true, false),
                (true, true, false),
                (true, false, true),
                (false, true, true),
            ] {
                let setup = Setup {
                    peer,
                    mtp,
                    batched_prefill,
                    chunk: 3,
                    cuda_graph: false,
                };
                let what = format!("group cancel {cancelled} {setup:?}");
                let off = run(setup, false, &script);
                let on = run(setup, true, &script);
                // The cancel arrives with the prefix's first chunk staged.
                assert_eq!(on.steps[0].1[0], 2, "{what}");
                assert_ne!(on.steps[0].1[0], on.device1[0].0[0], "{what}");
                assert_same(&on, &off, &what);
                let events = || on.steps.iter().flat_map(|(events, _)| events);
                assert!(
                    events().any(|event| matches!(event, BatchEvent::Finished { id: 9, .. })),
                    "{what}"
                );
                assert!(
                    !events().any(|event| matches!(event, BatchEvent::Finished { id: 1..=3, .. })),
                    "{what}"
                );
            }
        }
    }

    /// A call the generator rejects for its inputs leaves the staged step
    /// in place: the drain still finishes it on rank 1 and the drafter,
    /// and the next chunk follows on all three executors.
    #[test]
    fn rejected_overlapped_prefill_keeps_the_staged_step() {
        let prompts = [ids(9, 0), ids(9, 4)];
        for peer in [false, true] {
            let what = format!("peer={peer}");
            let mut backend = mtp_backend(peer, true);
            let slots = [backend.admit().unwrap(), backend.admit().unwrap()];
            let positions = |backend: &BatchedMtpBackend| {
                let (rank0, rank1) = backend
                    .generator()
                    .committed_positions(slots[0].target)
                    .unwrap();
                (
                    rank0,
                    rank1,
                    backend.drafter().base_position(slots[0].drafter),
                )
            };
            backend
                .prefill_overlapped(&[chunk_input(slots[0], &prompts[0], 0..3)], false)
                .unwrap();
            let staged = positions(&backend);
            assert_eq!(staged.0, 2, "{what}");
            assert_ne!(staged.1, 2, "{what}");
            // No chunks, and two requests in an unflattened step.
            assert!(backend.prefill_overlapped(&[], false).is_err(), "{what}");
            let two = [
                chunk_input(slots[0], &prompts[0], 3..6),
                chunk_input(slots[1], &prompts[1], 0..3),
            ];
            assert!(backend.prefill_overlapped(&two, false).is_err(), "{what}");
            assert!(
                backend.generator().prefill_staged_contains(slots[0].target),
                "{what}"
            );
            assert_eq!(positions(&backend), staged, "{what}");
            assert_eq!(backend.prefill_drain().unwrap().len(), 1, "{what}");
            assert_eq!(positions(&backend), (2, 2, 2), "{what}");
            backend
                .prefill_overlapped(&[chunk_input(slots[0], &prompts[0], 3..6)], false)
                .unwrap();
            assert_eq!(backend.prefill_drain().unwrap().len(), 1, "{what}");
            assert_eq!(positions(&backend), (5, 5, 5), "{what}");
            for slot in slots {
                backend.release(slot).unwrap();
            }
        }
    }

    /// The overlap happened, and rank 0 never rewrites payload rows rank
    /// 1 is still copying. The first call runs rank 0 alone. In the
    /// second, rank 1's launches are held until rank 0 has launched, and
    /// rank 0's end-of-step synchronize is held until rank 1 has launched,
    /// so rank 0's step n+1 and rank 1's step n are in flight at once; in
    /// peer mode rank 0 first waits, on its own stream, on the event
    /// recorded after rank 1's copy, and that event is neither destroyed
    /// nor re-recorded before the wait. The drain then runs rank 1 alone.
    #[test]
    fn overlapped_prefill_runs_rank0_ahead_and_waits_on_the_peer_copy() {
        let prompts = [ids(14, 0), ids(9, 4)];
        for (peer, flattened) in [(false, false), (true, false), (false, true), (true, true)] {
            let what = format!("peer={peer} flattened={flattened}");
            let mut backend = mtp_backend(peer, true);
            let slots = [backend.admit().unwrap(), backend.admit().unwrap()];
            let step = |range: std::ops::Range<usize>| -> Vec<BatchPrefillInput<'_, _>> {
                let count = if flattened { 2 } else { 1 };
                (0..count)
                    .map(|index| chunk_input(slots[index], &prompts[index], range.clone()))
                    .collect()
            };
            let rank0 = backend.generator().rank0_executor().stream.raw_handle();
            let rank1 = backend.generator().rank1_executor().stream.raw_handle();
            let window = |from: usize| mock::stream_log()[from..].to_vec();
            let launches_on = |log: &[StreamOp], stream: usize| {
                log.iter()
                    .filter(|op| **op == StreamOp::Launch { stream })
                    .count()
            };

            let mark = mock::stream_log().len();
            backend.prefill_overlapped(&step(0..3), flattened).unwrap();
            let staged = window(mark);
            assert!(launches_on(&staged, rank0) > 0, "{what}");
            assert!(
                staged
                    .iter()
                    .filter_map(stream_of)
                    .all(|stream| stream == rank0),
                "the staging call touches rank 0 only: {what}"
            );

            mock::hold_launch_rendezvous(rank0, rank1);
            let mark = mock::stream_log().len();
            backend.prefill_overlapped(&step(3..6), flattened).unwrap();
            assert!(
                !mock::launch_gate_timed_out(),
                "the two ranks were not in flight at once: {what}"
            );
            let overlapped = window(mark);
            let first_launch = |stream: usize| {
                overlapped
                    .iter()
                    .position(|op| *op == StreamOp::Launch { stream })
                    .unwrap_or_else(|| panic!("no launch on {stream:#x}: {what}"))
            };
            assert!(first_launch(rank0) < first_launch(rank1), "{what}");
            let copies: Vec<usize> = overlapped
                .iter()
                .enumerate()
                .filter_map(|(at, op)| matches!(op, StreamOp::PeerCopy { .. }).then_some(at))
                .collect();
            let waits: Vec<usize> = overlapped
                .iter()
                .enumerate()
                .filter_map(|(at, op)| matches!(op, StreamOp::Wait { .. }).then_some(at))
                .collect();
            if peer {
                assert_eq!(copies.len(), if flattened { 2 } else { 1 }, "{what}");
                assert!(
                    copies
                        .iter()
                        .all(|at| overlapped[*at] == StreamOp::PeerCopy { stream: rank1 }),
                    "{what}"
                );
                let last_copy = *copies.last().unwrap();
                let (record_at, event) = overlapped[last_copy..]
                    .iter()
                    .enumerate()
                    .find_map(|(offset, op)| match op {
                        StreamOp::Record { stream, event } if *stream == rank1 => {
                            Some((last_copy + offset, *event))
                        }
                        _ => None,
                    })
                    .expect("completion event recorded after the copies");
                assert_eq!(waits.len(), 1, "one wait per payload reuse: {what}");
                assert_eq!(
                    overlapped[waits[0]],
                    StreamOp::Wait {
                        stream: rank0,
                        event
                    },
                    "rank 0 waits on the copy's completion event: {what}"
                );
                assert!(
                    record_at < waits[0] && waits[0] < first_launch(rank0),
                    "{what}"
                );
                for op in &overlapped[record_at + 1..waits[0]] {
                    assert_ne!(*op, StreamOp::EventDestroy { event }, "{what}");
                    assert!(
                        !matches!(op, StreamOp::Record { event: again, .. } if *again == event),
                        "copy event re-recorded before rank 0 waited on it: {what}"
                    );
                }
            } else {
                assert!(copies.is_empty() && waits.is_empty(), "{what}");
            }

            let mark = mock::stream_log().len();
            let drained = backend.prefill_drain().unwrap();
            assert_eq!(drained.len(), step(3..6).len(), "{what}");
            let drain = window(mark);
            assert_eq!(launches_on(&drain, rank0), 0, "{what}");
            assert!(launches_on(&drain, rank1) > 0, "{what}");
            assert!(
                !drain.iter().any(|op| matches!(op, StreamOp::Wait { .. })),
                "{what}"
            );
            for slot in &slots[..step(0..3).len()] {
                assert_eq!(
                    backend
                        .generator()
                        .committed_positions(slot.target)
                        .unwrap(),
                    (5, 5),
                    "{what}"
                );
                assert_eq!(backend.drafter().base_position(slot.drafter), 5, "{what}");
            }
            for slot in slots {
                backend.release(slot).unwrap();
            }
        }
    }

    /// Host staging hands rank 1 each step's own payload rows, per
    /// request, while rank 0 is already producing the next step's.
    #[test]
    fn overlapped_prefill_hands_rank1_each_steps_own_payload() {
        let payload = |tag: u16, rows: usize| -> Vec<u8> {
            (0..rows * HC_WIDTH)
                .flat_map(|at| {
                    (tag * 1000 + (at / HC_WIDTH) as u16 * 50 + (at % 47) as u16).to_le_bytes()
                })
                .collect()
        };
        let prompts = [ids(6, 0), ids(5, 4)];
        // (rows of request 0, rows of request 1) per step.
        let steps = [(3, 2), (2, 3), (1, 0)];
        let mut backend = plain_backend(false, true);
        let slots = [backend.admit().unwrap(), backend.admit().unwrap()];
        let source = backend.rank0_executor().scratch.streams_a.address();
        let destination = backend.rank1_executor().scratch.inputs.address();
        mock::enable_upload_contents();
        mock::clear_uploads();
        for (tag, (rows0, rows1)) in steps.iter().enumerate() {
            mock::queue_download_contents(source, payload(tag as u16 + 1, rows0 + rows1));
        }
        let (mut at0, mut at1) = (0, 0);
        for (rows0, rows1) in steps {
            let mut inputs = vec![chunk_input(slots[0], &prompts[0], at0..at0 + rows0)];
            if rows1 > 0 {
                inputs.push(chunk_input(slots[1], &prompts[1], at1..at1 + rows1));
            }
            BatchBackend::prefill_overlapped(&mut backend, &inputs, true).unwrap();
            (at0, at1) = (at0 + rows0, at1 + rows1);
        }
        assert_eq!(BatchBackend::prefill_drain(&mut backend).unwrap().len(), 1);
        let delivered: Vec<Vec<u8>> = mock::uploads()
            .iter()
            .zip(mock::upload_contents())
            .filter(|(upload, _)| upload.destination == destination)
            .map(|(_, contents)| contents)
            .collect();
        let expected: Vec<Vec<u8>> = steps
            .iter()
            .enumerate()
            .map(|(tag, (rows0, rows1))| payload(tag as u16 + 1, rows0 + rows1))
            .collect();
        assert!(delivered == expected, "rank 1 received another step's rows");
        assert_eq!(backend.committed_positions(slots[0]).unwrap(), (5, 5));
        assert_eq!(backend.committed_positions(slots[1]).unwrap(), (4, 4));
        for slot in slots {
            BatchBackend::release(&mut backend, slot).unwrap();
        }
    }

    /// While a step is staged the generator accepts only the next
    /// overlapped step, the drain, an admit and the release of a request
    /// that is not staged; nothing else can read or move the staged
    /// requests' rank-1 and drafter state. The pipelined-MTP stage and a
    /// staged prefill step exclude each other.
    #[test]
    fn staged_prefill_rejects_every_step_but_the_next_and_the_drain() {
        let prompt = ids(9, 0);
        let mut backend = mtp_backend(false, false);
        let slot = backend.admit().unwrap();
        assert!(
            backend
                .prefill_overlapped(&[chunk_input(slot, &prompt, 0..3)], false)
                .is_err(),
            "the flag is off"
        );
        backend.release(slot).unwrap();

        // The plain generator backend guards its own slots too.
        let mut plain = plain_backend(true, true);
        let (staged, other) = (plain.admit().unwrap(), plain.admit().unwrap());
        BatchBackend::prefill_overlapped(&mut plain, &[chunk_input(staged, &prompt, 0..3)], false)
            .unwrap();
        assert!(BatchBackend::release(&mut plain, staged).is_err());
        assert!(BatchBackend::fork(&mut plain, other).is_err());
        assert!(plain.set_overlap_prefill(false).is_err());
        BatchBackend::release(&mut plain, other).unwrap();
        assert_eq!(BatchBackend::prefill_drain(&mut plain).unwrap().len(), 1);
        assert_eq!(plain.committed_positions(staged).unwrap(), (2, 2));
        plain.set_overlap_prefill(false).unwrap();
        BatchBackend::release(&mut plain, staged).unwrap();

        for peer in [false, true] {
            let mut backend = mtp_backend(peer, true);
            backend.set_pipeline_mtp(true).unwrap();
            let decoding = backend.admit().unwrap();
            backend
                .prefill_chunk_mtp(decoding, &[1, 2], Some(3), false)
                .unwrap();
            let (current, drafts) = backend
                .prefill_chunk_mtp(decoding, &[3], None, true)
                .unwrap();
            let round = [(decoding, i64::from(current), drafts)];
            let staged = backend.admit().unwrap();
            // Two chunks in an unflattened step are refused before rank 0 runs.
            assert!(
                backend
                    .prefill_overlapped(
                        &[
                            chunk_input(staged, &prompt, 0..3),
                            chunk_input(decoding, &prompt, 0..3)
                        ],
                        false
                    )
                    .is_err()
            );
            assert!(!backend.generator().prefill_staged_contains(staged.target));

            backend
                .prefill_overlapped(&[chunk_input(staged, &prompt, 0..3)], false)
                .unwrap();
            assert!(backend.generator().prefill_staged_contains(staged.target));
            assert_eq!(
                backend
                    .generator()
                    .committed_positions(staged.target)
                    .unwrap(),
                (2, -1),
                "rank 0 committed the staged chunk, rank 1 has not seen it"
            );
            assert!(
                backend.mtp_round(&round, &[]).is_err(),
                "verify: peer={peer}"
            );
            assert!(
                backend.mtp_round_pipelined(&round, &[]).is_err(),
                "pipelined MTP stage: peer={peer}"
            );
            assert!(!backend.mtp_pipeline_pending());
            assert!(
                backend.decode_step(&[(decoding, 0)], &[]).is_err(),
                "decode: peer={peer}"
            );
            assert!(backend.fork(staged).is_err(), "fork: peer={peer}");
            assert!(backend.fork(decoding).is_err(), "fork: peer={peer}");
            assert!(backend.release(staged).is_err(), "release: peer={peer}");
            assert!(
                backend
                    .prefill_chunk_mtp(staged, &[1], None, false)
                    .is_err(),
                "serial prefill: peer={peer}"
            );
            assert!(
                backend
                    .prefill_chunks(&[chunk_input(decoding, &prompt, 0..1)])
                    .is_err(),
                "batched prefill: peer={peer}"
            );
            let bystander = backend.admit().unwrap();
            backend.release(bystander).unwrap();
            assert!(
                backend.generator().prefill_staged_contains(staged.target),
                "a refused call leaves the step staged: peer={peer}"
            );

            assert_eq!(backend.prefill_drain().unwrap().len(), 1);
            assert!(backend.prefill_drain().unwrap().is_empty());
            assert_eq!(
                backend
                    .generator()
                    .committed_positions(staged.target)
                    .unwrap(),
                (2, 2)
            );
            assert_eq!(backend.drafter().base_position(staged.drafter), 2);

            // The reverse exclusion: no prefill step is staged behind a
            // staged MTP group.
            assert!(backend.mtp_round_pipelined(&round, &[]).unwrap().is_empty());
            assert!(backend.mtp_pipeline_pending());
            assert!(
                backend
                    .prefill_overlapped(&[chunk_input(staged, &prompt, 3..6)], false)
                    .is_err(),
                "peer={peer}"
            );
            assert!(!backend.generator().prefill_staged_contains(staged.target));
            assert_eq!(backend.mtp_pipeline_drain().unwrap().len(), 1);
            backend.release(staged).unwrap();
            backend.release(decoding).unwrap();
        }
    }

    /// A failure on either thread, in the staging call, the overlapped
    /// call or the drain, leaves nothing staged, no pending step on rank
    /// 0, rank 1 or the drafter, and every slot releasable; the backend
    /// then serves a fresh request.
    #[test]
    fn overlapped_prefill_failure_leaves_no_pending_step() {
        #[derive(Clone, Copy, Debug)]
        enum Call {
            Stage,
            Overlap,
            Drain,
        }
        // Peer mode: only the worker copies peer-to-peer and downloads
        // (rank 1's argmax), only the calling thread waits on an event.
        // Host mode: either thread may hit the failing download or launch.
        let cases = [
            (false, Call::Stage, Operation::CopyDeviceToHost),
            (true, Call::Stage, Operation::LaunchKernel),
            (true, Call::Overlap, Operation::CopyPeer),
            (true, Call::Overlap, Operation::CopyDeviceToHost),
            (true, Call::Overlap, Operation::StreamWaitEvent),
            (false, Call::Overlap, Operation::CopyDeviceToHost),
            (false, Call::Overlap, Operation::LaunchKernel),
            (false, Call::Overlap, Operation::CopyHostToDevice),
            (false, Call::Drain, Operation::CopyDeviceToHost),
            (true, Call::Drain, Operation::CopyPeer),
            (true, Call::Drain, Operation::LaunchKernel),
        ];
        let prompts = [ids(14, 0), ids(9, 4)];
        for flattened in [false, true] {
            for (peer, call, operation) in cases {
                let what = format!("peer={peer} flattened={flattened} {call:?} {operation:?}");
                let mut backend = mtp_backend(peer, true);
                let slots = [backend.admit().unwrap(), backend.admit().unwrap()];
                let step = |range: std::ops::Range<usize>| -> Vec<BatchPrefillInput<'_, _>> {
                    let count = if flattened { 2 } else { 1 };
                    (0..count)
                        .map(|index| chunk_input(slots[index], &prompts[index], range.clone()))
                        .collect()
                };
                let failed = match call {
                    Call::Stage => {
                        mock::fail_once_with(operation, 700);
                        backend.prefill_overlapped(&step(0..3), flattened)
                    }
                    Call::Overlap => {
                        backend.prefill_overlapped(&step(0..3), flattened).unwrap();
                        mock::fail_once_with(operation, 700);
                        backend.prefill_overlapped(&step(3..6), flattened)
                    }
                    Call::Drain => {
                        backend.prefill_overlapped(&step(0..3), flattened).unwrap();
                        mock::fail_once_with(operation, 700);
                        backend.prefill_drain().map(|_| ())
                    }
                };
                assert!(failed.is_err(), "{what}");
                assert!(
                    slots
                        .iter()
                        .all(|slot| !backend.generator().prefill_staged_contains(slot.target)),
                    "{what}"
                );
                assert!(backend.prefill_drain().unwrap().is_empty(), "{what}");
                assert!(
                    no_pending_step(backend.generator().rank0_executor()),
                    "{what}"
                );
                assert!(
                    no_pending_step(backend.generator().rank1_executor()),
                    "{what}"
                );
                assert!(no_pending_step(backend.drafter().executor()), "{what}");
                for slot in slots {
                    backend.release(slot).unwrap();
                }
                let fresh = backend.admit().unwrap();
                let prompt = &prompts[0][..5];
                backend
                    .prefill_overlapped(&[chunk_input(fresh, prompt, 0..3)], flattened)
                    .unwrap();
                backend
                    .prefill_overlapped(&[chunk_input(fresh, prompt, 3..5)], flattened)
                    .unwrap();
                let drained = backend.prefill_drain().unwrap();
                assert_eq!(drained[0].drafts.len(), DRAFTS, "{what}");
                assert_eq!(
                    backend
                        .generator()
                        .committed_positions(fresh.target)
                        .unwrap(),
                    (4, 4),
                    "{what}"
                );
                assert_eq!(backend.drafter().base_position(fresh.drafter), 4, "{what}");
                backend.release(fresh).unwrap();
            }
        }
    }

    /// Direct mock-CUDA verification of Unit P8's real `BatchedGenerator`
    /// mixed-overlap methods (`verify_stage_overlapped_with_prefill_finish`
    /// and `prefill_stage_overlapped_with_verify_finish`) in both Host and
    /// Peer modes, including peer `StreamWaitEvent` ordering and slot
    /// isolation rejection.
    #[test]
    fn mixed_overlap_generator_host_peer_and_slot_isolation() {
        let dec_prompt = ids(4, 1);
        let pre_prompt = ids(9, 2);
        for peer in [false, true] {
            for flattened in [false, true] {
                let what = format!("peer={peer} flattened={flattened}");
                let mut batched = generator(peer, true, false);
                batched.set_overlap_prefill(true).unwrap();
                let ctx1 = batched.rank1_executor().context;
                let mut drafter = batched_distinct_drafter_with(ctx1, false).0;
                let rank0_stream = batched.rank0_executor().stream.raw_handle();

                let dec_t = batched.admit().unwrap();
                let dec_d = drafter.admit().unwrap();
                let pre_t = batched.admit().unwrap();
                let pre_d = drafter.admit().unwrap();

                // Prefill decoder serially and produce initial drafts.
                let chunk = batched.prefill_chunk_mtp(dec_t, &dec_prompt).unwrap();
                let mut absorb_ids: Vec<i64> = dec_prompt[1..].to_vec();
                absorb_ids.push(i64::from(chunk.next_token));
                let cur_tok = chunk.next_token;
                let drafts = drafter
                    .draft_after_target(dec_d, &absorb_ids, &chunk.multi_bf16, DRAFTS)
                    .unwrap();

                let make_prefill = |range: std::ops::Range<usize>| {
                    vec![generate::PrefillStepInput {
                        request: pre_t,
                        token_ids: &pre_prompt[range.clone()],
                        absorb: Some(generate::PrefillAbsorb {
                            drafter: pre_d,
                            next_first: pre_prompt.get(range.end).copied(),
                            want_drafts: range.end == pre_prompt.len(),
                        }),
                        skip_lm_head: range.end < pre_prompt.len(),
                    }]
                };

                // Stage chunk 0 of `pre_t`.
                batched
                    .prefill_overlapped(Some(&mut drafter), &make_prefill(0..3), flattened, DRAFTS)
                    .unwrap();
                assert!(batched.prefill_staged_contains(pre_t), "{what}");

                // Slot isolation: verifying a slot whose prefill is staged must fail
                // and leave the staged prefill intact.
                assert!(
                    batched
                        .verify_stage_overlapped_with_prefill_finish(
                            Some(&mut drafter),
                            &[(pre_t, i64::from(cur_tok), &drafts)],
                            &[],
                            DRAFTS,
                        )
                        .is_err(),
                    "slot isolation on verify_stage_overlapped_with_prefill_finish: {what}"
                );
                assert!(
                    batched.prefill_staged_contains(pre_t),
                    "rejected verify must keep prefill staged: {what}"
                );

                // Overlap direction 1: stage verify for `dec_t` on rank 0 while
                // finishing `pre_t` chunk 0 on rank 1 + drafter.
                let log_before = mock::stream_log().len();
                let (pending_verify, prefill_outcomes) = batched
                    .verify_stage_overlapped_with_prefill_finish(
                        Some(&mut drafter),
                        &[(dec_t, i64::from(cur_tok), &drafts)],
                        &[],
                        DRAFTS,
                    )
                    .unwrap();
                assert!(!batched.prefill_staged(), "{what}");
                assert_eq!(prefill_outcomes.len(), 1, "{what}");
                assert_eq!(
                    batched.committed_positions(pre_t).unwrap(),
                    (2, 2),
                    "{what}"
                );
                assert_eq!(drafter.base_position(pre_d), 2, "{what}");
                assert!(
                    batched.rank0_executor().slots[dec_t.rank0.slot_index()].is_pending(),
                    "verify must stay pending on rank 0: {what}"
                );
                if peer {
                    let ops = &mock::stream_log()[log_before..];
                    assert!(
                        ops.iter().any(|op| matches!(
                            op,
                            StreamOp::Wait { stream, .. } if *stream == rank0_stream
                        )),
                        "peer mode must wait on rank-1 prefill copy before rank-0 verify: {what}"
                    );
                }

                // Slot isolation: prefilling a slot whose verify is staged must fail
                // and resolve the staged verify's pending rank-0 step cleanly.
                let bad_prefill = vec![generate::PrefillStepInput {
                    request: dec_t,
                    token_ids: &pre_prompt[3..6],
                    absorb: Some(generate::PrefillAbsorb {
                        drafter: dec_d,
                        next_first: Some(pre_prompt[6]),
                        want_drafts: false,
                    }),
                    skip_lm_head: true,
                }];
                assert!(
                    batched
                        .prefill_stage_overlapped_with_verify_finish(
                            &mut drafter,
                            pending_verify,
                            &[dec_d],
                            &bad_prefill,
                            flattened,
                            DRAFTS,
                        )
                        .is_err(),
                    "slot isolation on prefill_stage_overlapped_with_verify_finish: {what}"
                );
                assert!(!batched.prefill_staged(), "{what}");
                assert!(no_pending_step(batched.rank0_executor()), "{what}");
                assert!(no_pending_step(batched.rank1_executor()), "{what}");
                assert!(no_pending_step(drafter.executor()), "{what}");

                // Re-stage `dec_t` verify, then run overlap direction 2: stage
                // `pre_t` chunk 1 on rank 0 while finishing `dec_t` verify on rank 1.
                let pending_verify = batched
                    .verify_rank0_stage(&[(dec_t, i64::from(cur_tok), &drafts)], &[])
                    .unwrap();
                let log_before = mock::stream_log().len();
                let (finish, _timing) = batched
                    .prefill_stage_overlapped_with_verify_finish(
                        &mut drafter,
                        pending_verify,
                        &[dec_d],
                        &make_prefill(3..6),
                        flattened,
                        DRAFTS,
                    )
                    .unwrap();
                assert_eq!(finish.outcomes.len(), 1, "{what}");
                assert!(batched.prefill_staged_contains(pre_t), "{what}");
                assert_eq!(
                    batched.committed_positions(pre_t).unwrap(),
                    (5, 2),
                    "{what}"
                );
                assert!(no_pending_step(batched.rank0_executor()), "{what}");
                assert!(no_pending_step(batched.rank1_executor()), "{what}");
                assert!(no_pending_step(drafter.executor()), "{what}");
                if peer {
                    let ops = &mock::stream_log()[log_before..];
                    assert!(
                        ops.iter().any(|op| matches!(
                            op,
                            StreamOp::Wait { stream, .. } if *stream == rank0_stream
                        )),
                        "peer mode must wait on rank-1 verify copy before rank-0 prefill: {what}"
                    );
                }

                // Finish remaining prefill chunks cleanly and release.
                batched
                    .prefill_overlapped(Some(&mut drafter), &make_prefill(6..9), flattened, DRAFTS)
                    .unwrap();
                let drained = batched.prefill_drain(Some(&mut drafter), DRAFTS).unwrap();
                assert_eq!(drained.len(), 1, "{what}");
                assert_eq!(drained[0].1.len(), DRAFTS, "{what}");
                assert_eq!(
                    batched.committed_positions(pre_t).unwrap(),
                    (8, 8),
                    "{what}"
                );
                assert_eq!(drafter.base_position(pre_d), 8, "{what}");

                batched.release(dec_t).unwrap();
                drafter.release(dec_d).unwrap();
                batched.release(pre_t).unwrap();
                drafter.release(pre_d).unwrap();
            }
        }
    }

    /// Injected mock CUDA failures in either mixed-overlap direction on the
    /// real `BatchedMtpBackend` + `BatchedGenerator` leave nothing staged, no
    /// pending step on rank 0, rank 1, or drafter, every slot releasable, and
    /// the backend able to serve a fresh request afterward.
    #[test]
    fn mixed_overlap_error_cleanup_leaves_no_pending_step() {
        #[derive(Clone, Copy, Debug)]
        enum Direction {
            VerifyWithPrefillFinish,
            PrefillWithVerifyFinish,
        }
        let cases = [
            (
                false,
                Direction::VerifyWithPrefillFinish,
                Operation::CopyDeviceToHost,
            ),
            (
                false,
                Direction::VerifyWithPrefillFinish,
                Operation::LaunchKernel,
            ),
            (
                false,
                Direction::VerifyWithPrefillFinish,
                Operation::CopyHostToDevice,
            ),
            (
                true,
                Direction::VerifyWithPrefillFinish,
                Operation::CopyPeer,
            ),
            (
                true,
                Direction::VerifyWithPrefillFinish,
                Operation::CopyDeviceToHost,
            ),
            (
                true,
                Direction::VerifyWithPrefillFinish,
                Operation::StreamWaitEvent,
            ),
            (
                false,
                Direction::PrefillWithVerifyFinish,
                Operation::CopyDeviceToHost,
            ),
            (
                false,
                Direction::PrefillWithVerifyFinish,
                Operation::LaunchKernel,
            ),
            (
                false,
                Direction::PrefillWithVerifyFinish,
                Operation::CopyHostToDevice,
            ),
            (
                true,
                Direction::PrefillWithVerifyFinish,
                Operation::CopyPeer,
            ),
            (
                true,
                Direction::PrefillWithVerifyFinish,
                Operation::CopyDeviceToHost,
            ),
            (
                true,
                Direction::PrefillWithVerifyFinish,
                Operation::StreamWaitEvent,
            ),
        ];
        let dec_prompt = ids(4, 1);
        let pre_prompt = ids(9, 2);

        // Flag off must refuse both mixed-overlap methods cleanly.
        {
            let mut backend = mtp_backend(false, true);
            let slot = backend.admit().unwrap();
            let (tok, drafts) = backend
                .prefill_chunk_mtp(slot, &dec_prompt, None, true)
                .unwrap();
            assert!(
                backend
                    .mtp_stage_overlapped_with_prefill_finish(
                        &[(slot, i64::from(tok), drafts)],
                        &[]
                    )
                    .is_err()
            );
            assert!(
                backend
                    .prefill_overlapped_with_mtp_finish(
                        &[chunk_input(slot, &pre_prompt, 0..3)],
                        false
                    )
                    .is_err()
            );
            backend.release(slot).unwrap();
        }

        for (peer, direction, operation) in cases {
            let what = format!("peer={peer} {direction:?} {operation:?}");
            let mut backend = mtp_backend(peer, true).with_overlap_mixed_turns(true);
            let dec = backend.admit().unwrap();
            let pre = backend.admit().unwrap();
            let (tok, drafts) = backend
                .prefill_chunk_mtp(dec, &dec_prompt, None, true)
                .unwrap();
            let round = [(dec, i64::from(tok), drafts)];

            let failed = match direction {
                Direction::VerifyWithPrefillFinish => {
                    backend
                        .prefill_overlapped(&[chunk_input(pre, &pre_prompt, 0..3)], false)
                        .unwrap();
                    mock::fail_once_with(operation, 700);
                    backend.mtp_stage_overlapped_with_prefill_finish(&round, &[])
                }
                Direction::PrefillWithVerifyFinish => {
                    backend
                        .prefill_overlapped(&[chunk_input(pre, &pre_prompt, 0..3)], false)
                        .unwrap();
                    backend
                        .mtp_stage_overlapped_with_prefill_finish(&round, &[])
                        .unwrap();
                    mock::fail_once_with(operation, 700);
                    backend
                        .prefill_overlapped_with_mtp_finish(
                            &[chunk_input(pre, &pre_prompt, 3..6)],
                            false,
                        )
                        .map(|_| ())
                }
            };
            assert!(failed.is_err(), "{what}");
            assert!(!backend.prefill_staged(), "{what}");
            assert!(!backend.mtp_pipeline_pending(), "{what}");
            assert!(
                no_pending_step(backend.generator().rank0_executor()),
                "{what}"
            );
            assert!(
                no_pending_step(backend.generator().rank1_executor()),
                "{what}"
            );
            assert!(no_pending_step(backend.drafter().executor()), "{what}");
            backend.release(dec).unwrap();
            backend.release(pre).unwrap();

            // Backend remains usable for a fresh request.
            let fresh = backend.admit().unwrap();
            let (fresh_tok, fresh_drafts) = backend
                .prefill_chunk_mtp(fresh, &dec_prompt, None, true)
                .unwrap();
            let outcomes = backend
                .mtp_round(&[(fresh, i64::from(fresh_tok), fresh_drafts)], &[])
                .unwrap();
            assert_eq!(outcomes.len(), 1, "{what}");
            backend.release(fresh).unwrap();
        }
    }

    /// End-to-end `BatchedScheduler<BatchedMtpBackend>` with
    /// `--overlap-mixed-turns` on the mock CUDA driver produces identical
    /// generated tokens to stock non-overlapped serving in Host and Peer
    /// modes across `pipeline` and `batched_prefill` settings.
    #[test]
    fn real_batched_mtp_backend_overlap_mixed_turns_matches_stock() {
        let dec_a = ids(4, 1);
        let dec_b = ids(4, 3);
        let cold_long = ids(15, 5);
        for peer in [false, true] {
            for pipeline in [false, true] {
                for batched_prefill in [false, true] {
                    let what = format!(
                        "peer={peer} pipeline={pipeline} batched_prefill={batched_prefill}"
                    );
                    let run_case = |overlap_mixed: bool| {
                        let backend = mtp_backend(peer, true)
                            .with_pipeline_mtp(pipeline)
                            .with_overlap_mixed_turns(overlap_mixed);
                        let mut engine =
                            BatchedScheduler::new(backend, 4, 3, DEFAULT_MAX_CONTEXT, vec![-1])
                                .with_batched_prefill(batched_prefill)
                                .with_overlap_mixed_turns(overlap_mixed);
                        engine.submit(1, dec_a.clone(), 10).unwrap();
                        engine.submit(2, dec_b.clone(), 10).unwrap();
                        let mut outputs: BTreeMap<u64, (Vec<i32>, Option<bool>)> = BTreeMap::new();
                        let mut submitted_cold = false;
                        for step in 0..300 {
                            if engine.is_idle() {
                                break;
                            }
                            if !submitted_cold
                                && outputs.contains_key(&1)
                                && outputs.contains_key(&2)
                            {
                                engine.submit(3, cold_long.clone(), 4).unwrap();
                                submitted_cold = true;
                            }
                            let mut events = Vec::new();
                            engine.step(&mut events).unwrap();
                            assert!(
                                !engine.backend().prefill_staged()
                                    || !engine.backend().mtp_pipeline_pending(),
                                "both stages active at step {step}: {what}"
                            );
                            for event in events {
                                match event {
                                    BatchEvent::Token { id, token } => {
                                        outputs.entry(id).or_default().0.push(token)
                                    }
                                    BatchEvent::Finished { id, stop } => {
                                        outputs.entry(id).or_default().1 = Some(stop)
                                    }
                                    BatchEvent::Failed { id, .. } => {
                                        panic!("request {id} failed ({what})")
                                    }
                                }
                            }
                        }
                        assert!(submitted_cold, "{what}");
                        assert!(engine.is_idle(), "{what}");
                        assert_eq!(engine.backend().request_accounting(), (0, [0, 0]), "{what}");
                        assert!(
                            no_pending_step(engine.backend().generator().rank0_executor()),
                            "{what}"
                        );
                        assert!(
                            no_pending_step(engine.backend().generator().rank1_executor()),
                            "{what}"
                        );
                        assert!(
                            no_pending_step(engine.backend().drafter().executor()),
                            "{what}"
                        );
                        outputs
                    };
                    assert_eq!(run_case(true), run_case(false), "{what}");
                }
            }
        }
    }

    /// Real `BatchedMtpBackend` with `--rebalance-groups` on the mock CUDA
    /// driver:
    /// 1) Finding #1 out-of-order fill-step rebalance regression:
    ///    `inputs = [s1(g1), s2(g1), s3(g1), s4(g0)]` with `preferred = 0`
    ///    moves older slot `s3` ahead of `s4`, passes the positional snapshot
    ///    check on subsequent rounds, and matches stock outputs (with forced
    ///    rows).
    /// 2) End-to-end `BatchedScheduler<BatchedMtpBackend>` 0-vs-4 tail
    ///    imbalance rebalances to 2-vs-2 and matches stock outputs identically.
    #[test]
    fn real_batched_mtp_backend_rebalance_groups_and_fill_order_regression() {
        for peer in [false, true] {
            let what = format!("peer={peer}");

            // Part A: direct fill-step out-of-order rebalance regression on real BatchedMtpBackend.
            let run_direct = |rebalance: bool| {
                let mut backend = mtp_backend(peer, false)
                    .with_pipeline_mtp(true)
                    .with_rebalance_groups(rebalance);
                // Admit alternating group-0 and group-1 slots, then release three
                // group-0 slots so remaining slots are [s1(g1), s2(g1), s3(g1), s4(g0)].
                let a0 = backend.admit().unwrap(); // g0
                let s1 = backend.admit().unwrap(); // g1
                let a2 = backend.admit().unwrap(); // g0
                let s2 = backend.admit().unwrap(); // g1
                let a4 = backend.admit().unwrap(); // g0
                let s3 = backend.admit().unwrap(); // g1
                let s4 = backend.admit().unwrap(); // g0
                backend.release(a0).unwrap();
                backend.release(a2).unwrap();
                backend.release(a4).unwrap();
                assert_eq!(backend.request_accounting(), (4, [1, 3]), "{what}");

                let active = [s1, s2, s3, s4];
                let mut state = Vec::new();
                let mut emitted: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
                for (i, slot) in active.into_iter().enumerate() {
                    let prompt = ids(4, i as i64 + 1);
                    let (tok, drafts) = backend
                        .prefill_chunk_mtp(slot, &prompt, None, true)
                        .unwrap();
                    emitted.entry(i).or_default().push(tok);
                    state.push((slot, i64::from(tok), drafts));
                }

                let make_forced = |emitted: &BTreeMap<usize, Vec<i32>>| -> Vec<mtp::ForcedRows> {
                    (0..4)
                        .map(|i| {
                            if emitted[&i].len() == 1 && i == 2 {
                                vec![(0, 3)]
                            } else if emitted[&i].len() == 1 && i == 3 {
                                vec![(0, 5)]
                            } else {
                                Vec::new()
                            }
                        })
                        .collect()
                };

                // Round 0 (fill): preferred = 0, so with rebalance=true s3 moves
                // from g1 into g0 ahead of s4 -> [2, 2].
                assert!(
                    backend
                        .mtp_round_pipelined(&state, &make_forced(&emitted))
                        .unwrap()
                        .is_empty(),
                    "{what}"
                );
                if rebalance {
                    assert_eq!(backend.request_accounting(), (4, [2, 2]), "{what}");
                } else {
                    assert_eq!(backend.request_accounting(), (4, [1, 3]), "{what}");
                }

                // Subsequent rounds must pass the real positional snapshot check cleanly.
                for _ in 0..6 {
                    let forced = make_forced(&emitted);
                    let outcomes = backend.mtp_round_pipelined(&state, &forced).unwrap();
                    assert!(!outcomes.is_empty(), "{what}");
                    for (slot, outcome) in outcomes {
                        let idx = state.iter().position(|(s, _, _)| *s == slot).unwrap();
                        let last = *outcome.emitted.last().unwrap();
                        emitted.entry(idx).or_default().extend(outcome.emitted);
                        state[idx].1 = i64::from(last);
                        state[idx].2 = outcome.next_drafts;
                    }
                }
                for (slot, outcome) in backend.mtp_pipeline_drain().unwrap() {
                    let idx = state.iter().position(|(s, _, _)| *s == slot).unwrap();
                    emitted.entry(idx).or_default().extend(outcome.emitted);
                }
                for (slot, _, _) in state {
                    backend.release(slot).unwrap();
                }
                assert_eq!(backend.request_accounting(), (0, [0, 0]), "{what}");
                assert!(
                    no_pending_step(backend.generator().rank0_executor()),
                    "{what}"
                );
                assert!(
                    no_pending_step(backend.generator().rank1_executor()),
                    "{what}"
                );
                assert!(no_pending_step(backend.drafter().executor()), "{what}");
                emitted
                    .into_iter()
                    .map(|(i, toks)| (i, toks.into_iter().take(6).collect::<Vec<_>>()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(run_direct(true), run_direct(false), "direct {what}");

            // Part B: end-to-end scheduler 0-vs-4 tail rebalance on real BatchedMtpBackend.
            let run_sched = |rebalance: bool| {
                let backend = mtp_backend(peer, false)
                    .with_pipeline_mtp(true)
                    .with_rebalance_groups(rebalance);
                let mut engine =
                    BatchedScheduler::new(backend, 8, 8, DEFAULT_MAX_CONTEXT, vec![-1])
                        .with_batched_prefill(true);
                for i in 0..8usize {
                    // Even slots (group 0) finish quickly; odd slots (group 1) form a 0-vs-4 tail.
                    let max_tokens = if i % 2 == 0 { 2 } else { 14 };
                    engine
                        .submit((i + 1) as u64, ids(4, i as i64 + 1), max_tokens)
                        .unwrap();
                }
                let mut outputs: BTreeMap<u64, (Vec<i32>, Option<bool>)> = BTreeMap::new();
                let mut accounting_history = Vec::new();
                for _ in 0..200 {
                    if engine.is_idle() {
                        break;
                    }
                    let mut events = Vec::new();
                    engine.step(&mut events).unwrap();
                    accounting_history.push(engine.backend().request_accounting());
                    for event in events {
                        match event {
                            BatchEvent::Token { id, token } => {
                                outputs.entry(id).or_default().0.push(token)
                            }
                            BatchEvent::Finished { id, stop } => {
                                outputs.entry(id).or_default().1 = Some(stop)
                            }
                            BatchEvent::Failed { id, .. } => {
                                panic!("request {id} failed ({what})")
                            }
                        }
                    }
                }
                assert!(engine.is_idle(), "{what}");
                assert_eq!(engine.backend().request_accounting(), (0, [0, 0]), "{what}");
                assert!(
                    no_pending_step(engine.backend().generator().rank0_executor()),
                    "{what}"
                );
                assert!(
                    no_pending_step(engine.backend().generator().rank1_executor()),
                    "{what}"
                );
                assert!(
                    no_pending_step(engine.backend().drafter().executor()),
                    "{what}"
                );
                (outputs, accounting_history)
            };

            let (stock_outputs, stock_history) = run_sched(false);
            let (rebal_outputs, rebal_history) = run_sched(true);
            assert_eq!(rebal_outputs, stock_outputs, "scheduler {what}");
            assert!(
                stock_history.contains(&(4, [0, 4])),
                "stock should hit 0-vs-4 tail imbalance ({what}): {stock_history:?}"
            );
            assert!(
                rebal_history.contains(&(4, [2, 2])),
                "rebalanced should recover 2-vs-2 tail ({what}): {rebal_history:?}"
            );
        }
    }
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
fn fast_ple_stage_default_off_invariance_bit_exact_staging_and_timing() {
    let ctx = context();
    let directory = kernels();
    let qsa = qsa_kernels();

    // 1. Default-off invariance: fast_ple_stage=false never spawns PleGatherPool.
    //    Also fast_ple_stage=true without PLE or embedding spawns no pool (rank 1 / drafter).
    let tiny = tiny_package();
    let default_exec = load_with(&ctx, &tiny, &directory, &ExecutorOptions::default()).unwrap();
    assert!(!default_exec.fast_ple_stage());
    assert!(default_exec.ple_pool.is_none());
    assert!(default_exec.ple_prefetcher().is_none());
    let no_host_fast = load_with(
        &ctx,
        &tiny,
        &directory,
        &ExecutorOptions {
            fast_ple_stage: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(no_host_fast.fast_ple_stage());
    assert!(
        no_host_fast.ple_pool.is_none(),
        "executor without PLE or embedding must not spawn PleGatherPool"
    );
    assert!(no_host_fast.ple_prefetcher().is_none());

    // 2. Hybrid package with BOTH embedding + PLE (rank 0 path).
    let package = hybrid_package_through(3, true);
    let table = ple_directory();
    std::fs::write(table.0.join(EMBEDDING_FILE), embedding_table()).unwrap();
    let base_opts = hybrid_options(&package, &table, &qsa);

    let default_rank0 = load_range(&ctx, &package, &directory, &base_opts).unwrap();
    assert!(
        default_rank0.ple_pool.is_none(),
        "default fast_ple_stage=false must not allocate PleGatherPool on rank 0"
    );

    let make_exec = |fast_ple: bool, max_step: Option<usize>| {
        let mut opts = base_opts.clone();
        opts.fast_ple_stage = fast_ple;
        opts.max_step_tokens = max_step;
        load_range(&ctx, &package, &directory, &opts).unwrap()
    };

    // Helper: run identical token-id batch on stock vs fast_ple_stage and assert bit-exact
    // staged inputs + PLE rows, zero ple_prefetch_seconds, and additive StepTiming.
    let check_token_batch = |req_counts: &[usize],
                             max_step: Option<usize>,
                             expected_dispatches: usize| {
        let mut stock = make_exec(false, max_step);
        let mut fast = make_exec(true, max_step);
        assert!(fast.ple_pool.is_some());
        assert_eq!(
            fast.ple_pool.as_ref().unwrap().prefetch_threads(),
            crate::ple::MAX_PREFETCH_THREADS
        );
        assert!(fast.ple_prefetcher().is_some());

        let stock_reqs: Vec<_> = (0..req_counts.len())
            .map(|_| stock.acquire().unwrap())
            .collect();
        let fast_reqs: Vec<_> = (0..req_counts.len())
            .map(|_| fast.acquire().unwrap())
            .collect();
        let build_batch = |reqs: &[Request]| -> Vec<DecodeRequest> {
            reqs.iter()
                .zip(req_counts)
                .enumerate()
                .map(|(r, (&request, &n))| DecodeRequest {
                    request,
                    tokens_bf16: Vec::new(),
                    token_ids: (0..n)
                        .map(|t| ((r * 5 + t * 3 + 1) % TEST_VOCAB) as i64)
                        .collect(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: false,
                })
                .collect()
        };
        let total: usize = req_counts.iter().sum();
        let stock_batch = build_batch(&stock_reqs);
        let fast_batch = build_batch(&fast_reqs);

        let before = fast.ple_pool.as_ref().unwrap().dispatch_count();
        let before_madvise = fast.ple_pool.as_ref().unwrap().madvise_chunks();
        let is_prefill = req_counts.iter().any(|&n| n > MAX_TOKENS);
        let _stock_timing = if is_prefill {
            stock.bench_step_prefill(&stock_batch).unwrap()
        } else {
            stock.bench_step(&stock_batch).unwrap()
        };
        let fast_timing = if is_prefill {
            fast.bench_step_prefill(&fast_batch).unwrap()
        } else {
            fast.bench_step(&fast_batch).unwrap()
        };
        let dispatches = fast.ple_pool.as_ref().unwrap().dispatch_count() - before;
        assert_eq!(
            dispatches, expected_dispatches,
            "total={total} dispatch count"
        );
        let madvise_delta = fast.ple_pool.as_ref().unwrap().madvise_chunks() - before_madvise;
        if is_prefill {
            assert!(
                madvise_delta >= 1,
                "prefill step total={total} must issue parallel per-chunk madvise"
            );
        } else {
            assert_eq!(
                madvise_delta, 0,
                "decode step total={total} must skip synchronous madvise"
            );
        }

        let stock_inputs = stock.staging.inputs.as_slice().unwrap()[..total * HC_WIDTH].to_vec();
        let fast_inputs = fast.staging.inputs.as_slice().unwrap()[..total * HC_WIDTH].to_vec();
        assert_eq!(
            fast_inputs, stock_inputs,
            "staged inputs must be bit-identical for total={total}"
        );

        let stock_ple =
            stock.ple.as_ref().unwrap().staged.as_slice().unwrap()[..total * PLE_EMBED].to_vec();
        let fast_ple =
            fast.ple.as_ref().unwrap().staged.as_slice().unwrap()[..total * PLE_EMBED].to_vec();
        assert_eq!(
            fast_ple, stock_ple,
            "staged PLE must be bit-identical for total={total}"
        );

        assert_eq!(
            fast_timing.stage.ple_prefetch_seconds, 0.0,
            "fast_ple_stage must skip per-row madvise prefetch"
        );
        assert_eq!(
            fast_timing.stage.embed_seconds, 0.0,
            "fused embed+PLE stage records timing in ple.gather_seconds"
        );
        assert_eq!(fast_timing.ple.dequant_seconds, 0.0);
        let ple = fast_timing.ple;
        let accounted = fast_timing.stage.named_seconds()
            + fast_timing.stage.other_seconds
            + ple.ids_seconds
            + ple.gather_seconds
            + ple.dequant_seconds
            + ple.upload_seconds;
        assert!(
            (accounted - fast_timing.stage_inputs_seconds).abs() < 0.002,
            "total={total}: breakdown {accounted} vs stage_inputs {}",
            fast_timing.stage_inputs_seconds
        );
    };

    // Small single-request batch (c1: 3 tokens < 8 -> inline, 0 wakeups).
    check_token_batch(&[3], None, 0);
    // Batched decode (c16 x 5 = 80 tokens >= 8 -> single-wake parallel dispatch).
    check_token_batch(&[5; 16], None, 1);
    // Large prefill chunk (256 tokens with max_step_tokens=256 -> single-wake parallel dispatch).
    check_token_batch(&[256], Some(256), 1);

    // 3. Fallback path: tokens_bf16 provided with PLE (uses gather_dequant_parallel_with).
    {
        let mut stock = make_exec(false, None);
        let mut fast = make_exec(true, None);
        let s_reqs: Vec<_> = (0..16).map(|_| stock.acquire().unwrap()).collect();
        let f_reqs: Vec<_> = (0..16).map(|_| fast.acquire().unwrap()).collect();
        let s_batch: Vec<_> = s_reqs.iter().map(|&r| decode(r, 5)).collect();
        let f_batch: Vec<_> = f_reqs.iter().map(|&r| decode(r, 5)).collect();
        let before = fast.ple_pool.as_ref().unwrap().dispatch_count();
        stock.bench_step(&s_batch).unwrap();
        let timing = fast.bench_step(&f_batch).unwrap();
        assert_eq!(
            fast.ple_pool.as_ref().unwrap().dispatch_count() - before,
            1,
            "tokens_bf16 fallback with 80*16 PLE rows must dispatch parallel PLE gather"
        );
        assert_eq!(timing.stage.ple_prefetch_seconds, 0.0);
        let s_ple =
            stock.ple.as_ref().unwrap().staged.as_slice().unwrap()[..80 * PLE_EMBED].to_vec();
        let f_ple =
            fast.ple.as_ref().unwrap().staged.as_slice().unwrap()[..80 * PLE_EMBED].to_vec();
        assert_eq!(
            f_ple, s_ple,
            "fallback PLE staged bytes must be bit-identical"
        );
    }

    // 3b. Embed-only path (layer 0 only: embedding present, PLE absent).
    {
        let mut opts_stock = base_opts.clone();
        opts_stock.layers = Some((0, 0));
        let mut opts_fast = opts_stock.clone();
        opts_fast.fast_ple_stage = true;
        let mut stock = load_range(&ctx, &package, &directory, &opts_stock).unwrap();
        let mut fast = load_range(&ctx, &package, &directory, &opts_fast).unwrap();
        assert!(fast.ple.is_none());
        assert!(fast.ple_pool.is_some());
        let s_reqs: Vec<_> = (0..4).map(|_| stock.acquire().unwrap()).collect();
        let f_reqs: Vec<_> = (0..4).map(|_| fast.acquire().unwrap()).collect();
        let make_embed_batch = |reqs: &[Request]| -> Vec<DecodeRequest> {
            reqs.iter()
                .enumerate()
                .map(|(r, &request)| DecodeRequest {
                    request,
                    tokens_bf16: Vec::new(),
                    token_ids: (0..5)
                        .map(|t| ((r * 3 + t + 2) % TEST_VOCAB) as i64)
                        .collect(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: false,
                })
                .collect()
        };
        let s_batch = make_embed_batch(&s_reqs);
        let f_batch = make_embed_batch(&f_reqs);
        let before = fast.ple_pool.as_ref().unwrap().dispatch_count();
        stock.bench_step(&s_batch).unwrap();
        let timing = fast.bench_step(&f_batch).unwrap();
        assert_eq!(
            fast.ple_pool.as_ref().unwrap().dispatch_count() - before,
            1,
            "20 tokens without PLE must dispatch once for parallel embed staging"
        );
        assert_eq!(timing.stage.ple_prefetch_seconds, 0.0);
        assert_eq!(timing.ple.gather_seconds, 0.0);
        let s_inputs = stock.staging.inputs.as_slice().unwrap()[..20 * HC_WIDTH].to_vec();
        let f_inputs = fast.staging.inputs.as_slice().unwrap()[..20 * HC_WIDTH].to_vec();
        assert_eq!(
            f_inputs, s_inputs,
            "embed-only staged inputs must be bit-identical"
        );
        let accounted = timing.stage.named_seconds() + timing.stage.other_seconds;
        assert!(
            (accounted - timing.stage_inputs_seconds).abs() < 0.002,
            "embed-only breakdown {accounted} vs stage_inputs {}",
            timing.stage_inputs_seconds
        );
    }

    // 4. prefetch_token_inputs validation, test recording, and async pool submission remain intact when fast_ple_stage=true.
    {
        let mut fast = make_exec(true, None);
        let request = fast.acquire().unwrap();
        let (ctx_before, pos_before, step_before) = {
            let slot = &fast.slots[0];
            (slot.ngram_context, slot.position, slot.step_tokens.clone())
        };
        fast.ple_pool().unwrap().take_prefetch_log();
        fast.prefetch_token_inputs(request, &[1, 2, 3]).unwrap();
        assert_eq!(
            fast.prefetch_calls.borrow().as_slice(),
            &[(request, vec![1, 2, 3])]
        );
        assert_eq!(
            fast.ple_pool().unwrap().take_prefetch_log(),
            vec![vec![crate::ple::PrefetchRequest {
                context: ctx_before.to_vec(),
                tokens: vec![1, 2, 3],
            }]]
        );
        assert_eq!(fast.slots[0].ngram_context, ctx_before);
        assert_eq!(fast.slots[0].position, pos_before);
        assert_eq!(fast.slots[0].step_tokens, step_before);
        assert!(fast.prefetch_token_inputs(request, &[]).is_err());
        assert!(fast.prefetch_token_inputs(request, &[1; 81]).is_err());
        fast.release(request).unwrap();
        assert!(fast.prefetch_token_inputs(request, &[1]).is_err());
    }
}

#[test]
fn moe_zero_copy_overlap_eliminates_all_strided_copies_and_dispatches_cuda_router() {
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);

    // Compare baseline (off) vs opt-in (on) across Fused + Legacy HC (all 4 copy_2d sites).
    for (enabled, small_gemm) in [
        (false, SmallGemm::Fused),
        (true, SmallGemm::Fused),
        (true, SmallGemm::Cublas),
    ] {
        let ctx = context();
        let package = package_with_gemm_weights();
        let directory = kernels();
        let options = ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm,
            hc_kernels: HcKernels::Legacy,
            moe_zero_copy_overlap: enabled,
            router_cuda_kernels: enabled.then(|| router_pack.0.clone()),
            ..ExecutorOptions::default()
        };
        let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
        let request = executor.acquire().unwrap();
        mock::clear_launches();
        mock::clear_device_copies();
        mock::clear_stream_log();
        crate::cuda::cublaslt::mock::clear_calls();
        executor
            .bench_step_generation(&[decode(request, 5)])
            .unwrap();

        let copies = mock::device_copies();
        let strided_copies: Vec<_> = copies
            .iter()
            .filter(|copy| copy.rows > 1 || copy.source_pitch != copy.row_bytes)
            .collect();
        let launches = mock::launches();

        if !enabled {
            // 2 legacy HC mixes x 2 + 1 GDN in_proj_ba x 2 + 1 fused MLP x 3 = 9 strided copies.
            assert_eq!(strided_copies.len(), 9, "baseline strided copies");
            assert!(launches.iter().any(|l| l.name == "router_top10_kernel"));
            assert!(!launches.iter().any(|l| l.name == "router_top10_cuda"));
            continue;
        }

        assert!(
            strided_copies.is_empty(),
            "small_gemm={small_gemm:?}: expected 0 strided 2D copies on generation step, got {strided_copies:?}"
        );
        // Legacy HC split (2 mixes) and GDN ba split (1 layer) replaced by fused CUDA splits.
        assert_eq!(
            launches
                .iter()
                .filter(|l| l.name == "split_hc_down_bf16")
                .count(),
            2
        );
        assert_eq!(
            launches
                .iter()
                .filter(|l| l.name == "split_ba_bf16")
                .count(),
            1
        );
        let router = launches
            .iter()
            .find(|l| l.name == "router_top10_cuda")
            .expect("router_top10_cuda launched");
        assert_eq!(router.grid, [2, 1, 1]);
        assert_eq!(router.block, [128, 1, 1]);
        assert_eq!(router.shared_memory_bytes, 0);
        let silu = launches
            .iter()
            .find(|l| l.name == "silu_and_mul_strided_bf16")
            .expect("silu_and_mul_strided_bf16 launched");
        let reduce = launches
            .iter()
            .find(|l| l.name == "moe_reduce_shared_gate_strided_bf16")
            .expect("moe_reduce_shared_gate_strided_bf16 launched");

        if small_gemm == SmallGemm::Fused {
            let fused_addr = executor.scratch.small_gemm_fused.address();
            assert_eq!(router.arguments[0], fused_addr);
            assert_eq!(router.arguments[3], FUSED_MLP_N as u64);
            assert_eq!(router.arguments[4], 5);
            assert_eq!(silu.arguments[0], fused_addr + (512 * 2) as u64);
            assert_eq!(silu.arguments[2], FUSED_MLP_N as u64);
            assert_eq!(
                reduce.arguments[2],
                fused_addr + ((512 + SHARED_GATE_UP_N) * 2) as u64
            );
            assert_eq!(reduce.arguments[4], FUSED_MLP_N as u64);
        } else {
            assert_eq!(
                router.arguments[0],
                executor.scratch.router_logits[0].address()
            );
            assert_eq!(router.arguments[3], 512);
            assert_eq!(silu.arguments[0], executor.scratch.shared_gate_up.address());
            assert_eq!(silu.arguments[2], SHARED_GATE_UP_N as u64);
            assert_eq!(reduce.arguments[2], executor.scratch.shared_gate.address());
            assert_eq!(reduce.arguments[4], 1);
        }
    }
}

#[test]
fn moe_zero_copy_overlap_aux_stream_fork_join_order_and_cublas_error_recovery() {
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        small_gemm: SmallGemm::Cublas,
        moe_zero_copy_overlap: true,
        router_cuda_kernels: Some(router_pack.0.clone()),
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    let main_stream = executor.stream.raw_handle();
    let aux = executor.moe_aux.as_ref().expect("moe_aux present");
    let aux_stream = aux.stream.raw_handle();
    let fork_event = aux.fork_event.raw_handle();
    let join_event = aux.join_event.raw_handle();
    let main_ws = executor.blas.as_ref().unwrap().1.address();
    let aux_ws = executor.moe_aux_blas_workspace.as_ref().unwrap().address();
    assert_ne!(main_stream, aux_stream);
    assert_ne!(main_ws, aux_ws);
    assert_eq!(
        executor.footprint.cublas_workspace,
        2 * CUBLAS_WORKSPACE_BYTES
    );

    let request = executor.acquire().unwrap();
    mock::clear_launches();
    mock::clear_stream_log();
    crate::cuda::cublaslt::mock::clear_calls();
    executor.step(&[decode(request, 5)]).unwrap();

    // Verify exact stream-event fork/join ordering in stream_log.
    let log = mock::stream_log();
    let fork_record = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Record {
                stream: main_stream,
                event: fork_event,
            }
        })
        .expect("fork record on main");
    let fork_wait = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Wait {
                stream: aux_stream,
                event: fork_event,
            }
        })
        .expect("fork wait on aux");
    let join_record = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Record {
                stream: aux_stream,
                event: join_event,
            }
        })
        .expect("join record on aux");
    let join_wait = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Wait {
                stream: main_stream,
                event: join_event,
            }
        })
        .expect("join wait on main");
    assert!(fork_record < fork_wait);
    assert!(fork_wait < join_record);
    assert!(join_record < join_wait);

    // Verify aux kernel & routed kernel stream assignments.
    let launch_streams = mock::launch_streams();
    assert!(launch_streams.contains(&("silu_and_mul_strided_bf16".to_owned(), aux_stream)));
    assert!(launch_streams.contains(&("router_top10_cuda".to_owned(), main_stream)));
    assert!(launch_streams.contains(&(
        "moe_reduce_shared_gate_strided_bf16".to_owned(),
        main_stream
    )));

    // Verify cuBLASLt matmuls on aux_stream use aux_ws and main_stream matmuls use main_ws.
    let matmuls: Vec<(usize, u64)> = crate::cuda::cublaslt::mock::calls()
        .into_iter()
        .filter_map(|call| match call {
            crate::cuda::cublaslt::mock::Call::Matmul {
                stream, workspace, ..
            } => Some((stream, workspace)),
            _ => None,
        })
        .collect();
    let aux_matmuls: Vec<_> = matmuls.iter().filter(|(s, _)| *s == aux_stream).collect();
    let main_matmuls: Vec<_> = matmuls.iter().filter(|(s, _)| *s == main_stream).collect();
    // Unfused shared expert runs 3 cuBLASLt GEMMs on aux_stream: gate_up, down, shared_gate.
    assert_eq!(aux_matmuls.len(), 3);
    assert!(aux_matmuls.iter().all(|(_, ws)| *ws == aux_ws));
    assert!(!main_matmuls.is_empty());
    assert!(main_matmuls.iter().all(|(_, ws)| *ws == main_ws));

    // Error recovery: force a cuBLASLt failure inside aux_stream's shared branch inside
    // launch_moe_zero_copy_overlap. Even on error, aux_stream MUST still join back to
    // main_stream, and the next step's main_stream matmuls still use main_stream + main_ws!
    mock::clear_stream_log();
    crate::cuda::cublaslt::mock::clear_calls();
    crate::cuda::cublaslt::mock::fail_once(crate::cuda::cublaslt::mock::Operation::Matmul);
    let err = executor.launch_moe(0, 0, 5, &executor.scratch.mlp_input);
    assert!(err.is_err(), "expected cuBLASLt failure on aux_stream");
    let err_log = mock::stream_log();
    assert!(
        err_log.contains(&mock::StreamOp::Record {
            stream: aux_stream,
            event: join_event,
        }) && err_log.contains(&mock::StreamOp::Wait {
            stream: main_stream,
            event: join_event,
        }),
        "aux_stream must still join back to main_stream on error: {err_log:?}"
    );
    // Subsequent step runs cleanly and main_stream matmuls remain bound to main_stream + main_ws.
    crate::cuda::cublaslt::mock::clear_calls();
    let request3 = executor.acquire().unwrap();
    executor.step(&[decode(request3, 5)]).unwrap();
    let post_matmuls: Vec<(usize, u64)> = crate::cuda::cublaslt::mock::calls()
        .into_iter()
        .filter_map(|call| match call {
            crate::cuda::cublaslt::mock::Call::Matmul {
                stream, workspace, ..
            } => Some((stream, workspace)),
            _ => None,
        })
        .collect();
    assert!(
        post_matmuls
            .iter()
            .filter(|(s, _)| *s == main_stream)
            .all(|(_, ws)| *ws == main_ws)
    );
    assert!(
        post_matmuls
            .iter()
            .filter(|(s, _)| *s == aux_stream)
            .all(|(_, ws)| *ws == aux_ws)
    );
}

#[test]
fn moe_zero_copy_overlap_load_validation_sibling_discovery_and_graph_capture() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let root = Directory::new();
    let layer0_dir = root.0.join("layer0");
    std::fs::create_dir_all(&layer0_dir).unwrap();
    let src_kernels = kernels();
    for entry in std::fs::read_dir(&src_kernels.0).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), layer0_dir.join(entry.file_name())).unwrap();
    }
    let sibling_router = root.0.join("router_cuda");
    super::router_cuda::write_mock_pack(&sibling_router);

    // --router-cuda-kernels without --moe-zero-copy-overlap is rejected.
    let rejected = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_zero_copy_overlap: false,
            router_cuda_kernels: Some(sibling_router.clone()),
            ..ExecutorOptions::default()
        },
    );
    assert!(rejected.is_err());

    // Sibling router_cuda is discovered automatically when router_cuda_kernels is None,
    // and CUDA graph capture + replay works cleanly with 0 strided copies.
    let (mut executor, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Fused,
            cuda_graph: true,
            moe_zero_copy_overlap: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(executor.router_cuda.is_some());
    let request = executor.acquire().unwrap();
    mock::clear_device_copies();
    executor
        .bench_step_generation(&[decode(request, 5)])
        .unwrap();
    assert_eq!(executor.graph_bucket_count(), 1);
    let strided: Vec<_> = mock::device_copies()
        .into_iter()
        .filter(|copy| copy.rows > 1 || copy.source_pitch != copy.row_bytes)
        .collect();
    assert!(
        strided.is_empty(),
        "expected 0 strided copies in generation graph capture"
    );

    // Corrupt sibling cubin fails load with KernelHashMismatch.
    std::fs::write(sibling_router.join("router_top10.cubin"), b"corrupt").unwrap();
    let corrupt_err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_zero_copy_overlap: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(matches!(corrupt_err, ExecutorError::KernelHashMismatch(_)));
    let _ = root;
}

#[test]
fn moe_zero_copy_overlap_router_logits_reference_vs_generation() {
    let router_pack = Directory::new();
    super::router_cuda::write_mock_pack(&router_pack.0);
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    // Explicitly no --dump-worst (diagnostics == false).
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        small_gemm: SmallGemm::Fused,
        hc_kernels: HcKernels::Legacy,
        moe_zero_copy_overlap: true,
        router_cuda_kernels: Some(router_pack.0.clone()),
        dump_worst: None,
        ..ExecutorOptions::default()
    };
    let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
    assert!(!executor.scratch.diagnostics);

    // 1. Generation step without --dump-worst must perform 0 strided copies.
    let req_gen = executor.acquire().unwrap();
    mock::clear_device_copies();
    executor
        .bench_step_generation(&[decode(req_gen, 5)])
        .unwrap();
    executor.commit(req_gen, 4).unwrap();
    let gen_strided: Vec<_> = mock::device_copies()
        .into_iter()
        .filter(|copy| copy.rows > 1 || copy.source_pitch != copy.row_bytes)
        .collect();
    assert!(
        gen_strided.is_empty(),
        "expected 0 strided copies on generation step without --dump-worst, got {gen_strided:?}"
    );

    // 2. StepKind::Reference without --dump-worst MUST still populate scratch.router_logits[0]
    //    from small_gemm_fused[:, 0:512] so router_logits_for_mismatches reads live logits.
    let req_ref = executor.acquire().unwrap();
    mock::clear_device_copies();
    executor.step(&[decode(req_ref, 5)]).unwrap();
    let ref_strided: Vec<_> = mock::device_copies()
        .into_iter()
        .filter(|copy| copy.rows > 1 || copy.source_pitch != copy.row_bytes)
        .collect();
    assert_eq!(
        ref_strided.len(),
        1,
        "expected exactly 1 strided copy (router_logits) on Reference step, got {ref_strided:?}"
    );
    let copy = ref_strided[0];
    assert_eq!(copy.source, executor.scratch.small_gemm_fused.address());
    assert_eq!(
        copy.destination,
        executor.scratch.router_logits[0].address()
    );
    assert_eq!(copy.source_pitch, FUSED_MLP_N * 2);
    assert_eq!(copy.destination_pitch, 512 * 2);
    assert_eq!(copy.row_bytes, 512 * 2);
    assert_eq!(copy.rows, 5);
}

#[test]
fn marlin_moe_fast_validation_sibling_discovery_zero_extra_vram_and_config_override() {
    let ctx = context();
    let package = tiny_package();
    let root = Directory::new();
    let layer0_dir = root.0.join("layer0");
    std::fs::create_dir_all(&layer0_dir).unwrap();
    let src_kernels = kernels();
    for entry in std::fs::read_dir(&src_kernels.0).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), layer0_dir.join(entry.file_name())).unwrap();
    }
    let marlin_dir = marlin_kernels();
    let sibling_fast = root.0.join("marlin_moe_fast");
    super::marlin_fast::write_mock_pack(&sibling_fast);

    // Reject --marlin-moe-fast-kernels without --marlin-moe-fast.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: false,
            marlin_moe_fast_kernels: Some(sibling_fast.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("--marlin-moe-fast-kernels requires --marlin-moe-fast")
    );

    // Reject --marlin-moe-fast-config without --marlin-moe-fast.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: false,
            marlin_moe_fast_config: Some("auto".to_owned()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("--marlin-moe-fast-config requires --marlin-moe-fast")
    );

    // Reject --marlin-moe-fast without a Marlin MoE backend.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Triton,
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(sibling_fast.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("--marlin-moe-fast requires --moe-backend marlin")
    );

    // Baseline stock Marlin footprint for zero-extra-VRAM comparison.
    let (stock_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(stock_exec.marlin_fast.is_none());

    // Sibling auto-discovery when marlin_moe_fast_kernels is None; zero extra VRAM.
    let (mut fast_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(fast_exec.marlin_fast.is_some());
    assert_eq!(fast_exec.footprint.weights, stock_exec.footprint.weights);
    assert_eq!(
        fast_exec.footprint.step_scratch,
        stock_exec.footprint.step_scratch
    );

    let request = fast_exec.acquire().unwrap();
    mock::clear_launches();
    fast_exec.step(&[decode(request, 5)]).unwrap();
    let launches = mock::launches();
    let fast_gemms: Vec<_> = launches
        .iter()
        .filter(|l| l.name.starts_with("marlin_nvfp4_fast_"))
        .collect();
    assert_eq!(fast_gemms.len(), 2);
    assert!(
        !launches
            .iter()
            .any(|l| l.name.starts_with("marlin_nvfp4_m8_")),
        "stock marlin gemms must not run when --marlin-moe-fast is enabled"
    );
    let marlin = fast_exec.marlin.as_ref().unwrap();
    for gemm in &fast_gemms {
        assert_eq!(gemm.arguments.len(), 22);
        assert_eq!(gemm.arguments[3], marlin.c_tmp_buffer().address());
        assert_eq!(gemm.arguments[18], marlin.locks_buffer().address());
    }
    assert_eq!(
        fast_gemms[0].arguments[2],
        marlin.gate_up_buffer().unwrap().address()
    );
    assert_eq!(&fast_gemms[0].arguments[13..18], &[10, 0, 5, 1280, 2560]);
    assert_eq!(&fast_gemms[1].arguments[13..18], &[1, 1, 50, 2560, 640]);

    // Explicit --marlin-moe-fast-config override dispatches the requested variant.
    let (mut forced_exec, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_config: Some("marlin_nvfp4_fast_m8_k128_n128_t256_s3".to_owned()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let req2 = forced_exec.acquire().unwrap();
    mock::clear_launches();
    forced_exec.step(&[decode(req2, 5)]).unwrap();
    let forced_gemms: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name == "marlin_nvfp4_fast_m8_k128_n128_t256_s3")
        .collect();
    assert_eq!(forced_gemms.len(), 2);
    assert_eq!(forced_gemms[0].block, [256, 1, 1]);
    assert_eq!(forced_gemms[0].shared_memory_bytes, 43_264);

    // Corrupt sibling cubin fails load with KernelHashMismatch.
    std::fs::write(sibling_fast.join("marlin_moe_fast.cubin"), b"corrupt").unwrap();
    let corrupt_err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0_dir,
        false,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(matches!(corrupt_err, ExecutorError::KernelHashMismatch(_)));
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
    let expected_delta = (Scratch::device_bytes(ScratchConfig {
        layers: 1,
        final_head: false,
        head_vocab_rows: VOCAB_SIZE,
        diagnostics: false,
        fused_gdn: false,
        gdn_chunk_cuda: false,
        small_gemm_fused: false,
        flat: 256,
        decode_slot_stride: MAX_TOKENS,
        max_decode_flat: MAX_STEP_TOKENS,
        slim: false,
        splitk_partials_elems: MOE_SPLITS * 256 * 10 * HIDDEN_SIZE,
        prefill_last_logits_compact: false,
        int8_padded_rows: 0,
        peer_staging: false,
    }) - Scratch::device_bytes(ScratchConfig {
        layers: 1,
        final_head: false,
        head_vocab_rows: VOCAB_SIZE,
        diagnostics: false,
        fused_gdn: false,
        gdn_chunk_cuda: false,
        small_gemm_fused: false,
        flat: 80,
        decode_slot_stride: MAX_TOKENS,
        max_decode_flat: MAX_STEP_TOKENS,
        slim: false,
        splitk_partials_elems: MOE_SPLITS * 80 * 10 * HIDDEN_SIZE,
        prefill_last_logits_compact: false,
        int8_padded_rows: 0,
        peer_staging: false,
    })) + (marlin::MarlinBackend::device_bytes(74, 256, 8)
        - marlin::MarlinBackend::device_bytes(74, 80, 8));
    assert_eq!(
        large_exec.footprint.step_scratch - default_exec.footprint.step_scratch,
        expected_delta
    );
    assert_eq!(large_exec.footprint.weights, default_exec.footprint.weights);
    assert_eq!(
        large_exec.footprint.gdn_state,
        default_exec.footprint.gdn_state
    );
}

#[test]
fn dynamic_large_prefill_chunk256_runs_marlin_from_router_cuda_or_marlin_pack() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();

    // Missing marlin_moe_align8_chunk256 in both marlin_moe and router_cuda fails clearly.
    let err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(marlin::ALIGN_CHUNK256_KERNEL)),
        "{err}"
    );

    // Legacy 5-kernel router_cuda pack (without chunk256) also fails clearly.
    let legacy_router_dir = Directory::new();
    router_cuda::write_mock_pack_with_align(&legacy_router_dir.0, false);
    let legacy_err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(legacy_router_dir.0.clone()),
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        matches!(legacy_err, ExecutorError::Manifest(ref msg) if msg.contains(marlin::ALIGN_CHUNK256_KERNEL)),
        "{legacy_err}"
    );

    // 6-kernel router_cuda pack supplies marlin_moe_align8_chunk256 without needing
    // --moe-zero-copy-overlap. Also verify W8a16Tuning clamps M=256 to the M=80 entry.
    let router_dir = Directory::new();
    router_cuda::write_mock_pack(&router_dir.0);
    let tuning_opts = write_tuning(&directory, &[(80, "n32_k256_w4")]);
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_dir.0.clone()),
            w8a16_tuning: tuning_opts.w8a16_tuning,
            kernel_timing: true,
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let req = executor.acquire().unwrap();
    executor.initialize_fresh(req).unwrap();

    // M = 80 still uses legacy marlin_moe_align8 with default 4384 / 548 bounds.
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(req, 80)]).unwrap();
    let launches_80 = mock::launches();
    let align_80 = launches_80
        .iter()
        .find(|l| l.name == "marlin_moe_align8")
        .expect("M=80 uses legacy align");
    assert_eq!(&align_80.arguments[4..7], &[80, 4_384, 548]);
    assert!(
        !launches_80
            .iter()
            .any(|l| l.name == marlin::ALIGN_CHUNK256_KERNEL)
    );
    assert!(!launches_80.iter().any(|l| l.name == "router_top10_cuda"));
    executor.commit(req, 79).unwrap();

    // M = 160 and M = 256 dispatch marlin_moe_align8_chunk256 with 6144 / 768 bounds.
    for m in [160usize, 256usize] {
        mock::clear_launches();
        let timing = executor.bench_step_prefill(&[decode(req, m)]).unwrap();
        let launches = mock::launches();
        let align = launches
            .iter()
            .find(|l| l.name == marlin::ALIGN_CHUNK256_KERNEL)
            .unwrap_or_else(|| panic!("M={m} must dispatch marlin_moe_align8_chunk256"));
        assert_eq!(align.grid, [1, 1, 1]);
        assert_eq!(align.block, [256, 1, 1]);
        assert_eq!(&align.arguments[4..7], &[m as u64, 6_144, 768]);
        // W8a16Tuning clamps M > 80 to the M = 80 entry ("n32_k256_w4").
        assert!(
            timing
                .kernels
                .iter()
                .any(|k| k.name == "w8a16_gemm/n32_k256_w4"),
            "M={m} should reuse the M=80 W8A16 tuning entry"
        );
        executor.commit(req, m - 1).unwrap();
    }

    // M = 257 is rejected.
    assert!(matches!(
        executor.bench_step_prefill(&[decode(req, 257)]),
        Err(ExecutorError::InvalidBatch(_))
    ));

    // Also verify marlin_moe itself supplying marlin_moe_align8_chunk256 (no router_cuda).
    let marlin256_dir = marlin_kernels();
    let manifest_path = marlin256_dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let mut align256 = manifest["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["name"] == "marlin_moe_align8")
        .unwrap()
        .clone();
    align256["name"] = serde_json::json!(marlin::ALIGN_CHUNK256_KERNEL);
    align256["entry_symbol"] = serde_json::json!(marlin::ALIGN_CHUNK256_KERNEL);
    manifest["kernels"].as_array_mut().unwrap().push(align256);
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut marlin_only = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin256_dir.0.clone()),
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(marlin_only.router_cuda.is_none());
    let req2 = marlin_only.acquire().unwrap();
    marlin_only.initialize_fresh(req2).unwrap();
    mock::clear_launches();
    marlin_only
        .bench_step_prefill(&[decode(req2, 256)])
        .unwrap();
    let launches = mock::launches();
    let align = launches
        .iter()
        .find(|l| l.name == marlin::ALIGN_CHUNK256_KERNEL)
        .expect("marlin_moe pack supplies marlin_moe_align8_chunk256");
    assert_eq!(align.grid, [1, 1, 1]);
    assert_eq!(align.block, [256, 1, 1]);
    assert_eq!(&align.arguments[4..7], &[256, 6_144, 768]);
}

#[test]
fn cublaslt_startup_autotune_static_json_and_zero_mid_request_tuning() {
    let defaults = ExecutorOptions::default();
    assert!(!defaults.cublaslt_autotune_startup);
    assert!(defaults.cublaslt_tuning.is_none());
    assert!(defaults.save_cublaslt_tuning.is_none());

    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();

    // Validation: --save-cublaslt-tuning requires --cublaslt-autotune-startup.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            save_cublaslt_tuning: Some(directory.0.join("out.json")),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("--save-cublaslt-tuning without --cublaslt-autotune-startup must fail");
    assert!(
        err.to_string().contains("--save-cublaslt-tuning")
            && err.to_string().contains("--cublaslt-autotune-startup"),
        "{err}"
    );

    // Validation: --cublaslt-autotune-startup rejects GemmBackend::Triton.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::Triton,
            cublaslt_autotune_startup: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("--cublaslt-autotune-startup must reject Triton");
    assert!(
        err.to_string().contains("--cublaslt-autotune-startup")
            && err.to_string().contains("--gemm cublas"),
        "{err}"
    );

    // Validation: --cublaslt-tuning rejects GemmBackend::Triton.
    let err = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::Triton,
            cublaslt_tuning: Some(directory.0.join("in.json")),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("--cublaslt-tuning must reject Triton");
    assert!(
        err.to_string().contains("--cublaslt-tuning") && err.to_string().contains("--gemm cublas"),
        "{err}"
    );

    // Startup autotuning runs ONCE during load, frees temporary buffers before returning,
    // saves JSON, and serving (including CUDA graph capture) triggers ZERO heuristic/tuning calls!
    let tuning_path = directory.0.join("cublaslt_tuning.json");
    crate::cuda::cublaslt::mock::reset();
    crate::cuda::cublaslt::mock::set_heuristic_results(vec![
        crate::cuda::cublaslt::mock::MockHeuristicResult::valid(0xA1, 4096),
        crate::cuda::cublaslt::mock::MockHeuristicResult::valid(0xB2, 4096),
    ]);
    crate::cuda::ffi::mock::clear_calls();
    let (mut executor, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            cublaslt_autotune_startup: true,
            save_cublaslt_tuning: Some(tuning_path.clone()),
            cuda_graph: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    // Temporary x/w/y buffers were freed immediately before load returned.
    assert!(
        crate::cuda::ffi::mock::calls()
            .iter()
            .filter(|op| **op == crate::cuda::ffi::mock::Operation::MemoryFree)
            .count()
            >= 3,
        "startup tuning must free temporary x/w/y buffers before returning"
    );
    let expected_nk = startup_cublaslt_non_vocab_shapes(
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        &[],
    );
    let expected_shapes = expected_nk.len() * CUBLASLT_STARTUP_M.len();
    assert_eq!(
        executor.blas.as_ref().unwrap().0.cached_plan_count(),
        expected_shapes
    );
    assert!(tuning_path.exists());

    // Serving step (decode M=5) hits pre-tuned cache with ZERO heuristic queries or timing events!
    let request = executor.acquire().unwrap();
    crate::cuda::cublaslt::mock::clear_calls();
    executor
        .bench_step_generation(&[decode(request, 5)])
        .unwrap();
    assert!(
        !crate::cuda::cublaslt::mock::calls()
            .iter()
            .any(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Heuristic { .. })),
        "serving must not invoke cuBLASLt heuristic or autotuning for startup-tuned shapes"
    );
    assert_eq!(executor.graph_bucket_count(), 1);

    // Reloading from the saved static JSON populates the exact same cache with ZERO benchmarking!
    crate::cuda::cublaslt::mock::reset();
    let (mut reloaded, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            cublaslt_tuning: Some(tuning_path.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        reloaded.blas.as_ref().unwrap().0.cached_plan_count(),
        expected_shapes
    );
    assert!(
        !crate::cuda::cublaslt::mock::calls()
            .iter()
            .any(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. })),
        "loading static JSON must not run any benchmark matmuls"
    );
    // Serving on a CACHED shape (M=5) hits the loaded JSON cache with ZERO Heuristic calls.
    let req2 = reloaded.acquire().unwrap();
    crate::cuda::cublaslt::mock::clear_calls();
    reloaded.bench_step_generation(&[decode(req2, 5)]).unwrap();
    assert!(
        !crate::cuda::cublaslt::mock::calls()
            .iter()
            .any(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Heuristic { .. }))
    );

    // Serving on an UN-CACHED shape (M=6, not in CUBLASLT_STARTUP_M) falls back to Heuristic(1)
    // and NEVER triggers candidate enumeration or benchmarking!
    let req_uncached = reloaded.acquire().unwrap();
    crate::cuda::cublaslt::mock::clear_calls();
    reloaded
        .bench_step_prefill(&[decode(req_uncached, 6)])
        .unwrap();
    let uncached_calls = crate::cuda::cublaslt::mock::calls();
    assert!(
        uncached_calls.contains(&crate::cuda::cublaslt::mock::Call::Heuristic { requested: 1 }),
        "uncached M=6 must fall back to Heuristic(1)"
    );
    assert!(
        !uncached_calls.iter().any(|call| matches!(
            call,
            crate::cuda::cublaslt::mock::Call::Heuristic { requested } if *requested > 1
        )),
        "uncached M=6 must never run multi-candidate autotuning during serving"
    );
    assert!(
        !uncached_calls.iter().any(|call| matches!(
            call,
            crate::cuda::cublaslt::mock::Call::AlgoConfigSetAttribute { .. }
        )),
        "uncached M=6 must never generate split-K candidates during serving"
    );

    // Seeding a second executor in-memory via `cublaslt_seed_tuning` (as `load_engine` does from
    // rank 0 -> rank 1 -> drafter) skips all already-tuned shapes and inherits extra plans
    // (such as `lm_head`) with zero benchmark matmuls!
    let mut seed_table = executor.export_cublaslt_tuning().unwrap();
    let synthetic_lm_head = crate::cuda::CublasLtAlgoEntry {
        m: 1,
        n: VOCAB_SIZE as u32,
        k: HIDDEN_SIZE as u32,
        ..seed_table.entries[0].clone()
    };
    seed_table.entries.push(synthetic_lm_head);
    crate::cuda::cublaslt::mock::reset();
    let (seeded, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            cublaslt_seed_tuning: Some(seed_table),
            cublaslt_autotune_startup: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        seeded.blas.as_ref().unwrap().0.cached_plan_count(),
        expected_shapes + 1
    );
    assert!(
        seeded
            .blas
            .as_ref()
            .unwrap()
            .0
            .has_plan(1, VOCAB_SIZE as u32, HIDDEN_SIZE as u32),
        "seeded executor must inherit lm_head plans from in-memory seed table"
    );
    assert!(
        !crate::cuda::cublaslt::mock::calls()
            .iter()
            .any(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. })),
        "in-memory seeded startup autotuning must skip all shared shapes"
    );

    // Verify M=16 is in CUBLASLT_STARTUP_M, lm_head uses the compact M schedule, and shapes
    // that never hit cuBLASLt under SmallGemm::Triton, shared_int8, or MTP M=80 are skipped.
    assert!(CUBLASLT_STARTUP_M.contains(&16));
    assert!(CUBLASLT_STARTUP_LM_HEAD_M.contains(&16));
    assert!(!CUBLASLT_STARTUP_LM_HEAD_M.contains(&3));
    assert!(!CUBLASLT_STARTUP_LM_HEAD_M.contains(&64));
    assert!(!startup_cublaslt_shape_active(
        16,
        512,
        HIDDEN_SIZE as u32,
        SmallGemm::Triton,
        false,
        false,
        false
    ));
    assert!(startup_cublaslt_shape_active(
        20,
        512,
        HIDDEN_SIZE as u32,
        SmallGemm::Triton,
        false,
        false,
        false
    ));
    assert!(startup_cublaslt_shape_active(
        16,
        HIDDEN_SIZE as u32,
        6144,
        SmallGemm::Triton,
        false,
        false,
        false
    ));
    assert!(!startup_cublaslt_shape_active(
        5,
        SHARED_GATE_UP_N as u32,
        HIDDEN_SIZE as u32,
        SmallGemm::Cublas,
        false,
        true,
        false
    ));
    assert!(startup_cublaslt_shape_active(
        8,
        SHARED_GATE_UP_N as u32,
        HIDDEN_SIZE as u32,
        SmallGemm::Cublas,
        false,
        true,
        false
    ));
    assert!(!startup_cublaslt_shape_active(
        5,
        FUSED_MLP_N as u32,
        HIDDEN_SIZE as u32,
        SmallGemm::Fused,
        true,
        true,
        false
    ));
    assert!(!startup_cublaslt_shape_active(
        8,
        512,
        HIDDEN_SIZE as u32,
        SmallGemm::Fused,
        true,
        true,
        false
    ));
    assert!(!startup_cublaslt_shape_active(
        80,
        HIDDEN_SIZE as u32,
        HIDDEN_SIZE as u32,
        SmallGemm::Cublas,
        false,
        false,
        true
    ));
    assert!(startup_cublaslt_shape_active(
        64,
        HIDDEN_SIZE as u32,
        HIDDEN_SIZE as u32,
        SmallGemm::Cublas,
        false,
        false,
        true
    ));

    // Combining --cublaslt-tuning + --cublaslt-autotune-startup skips all already-cached shapes!
    crate::cuda::cublaslt::mock::reset();
    let (skipped_all, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            cublaslt_tuning: Some(tuning_path),
            cublaslt_autotune_startup: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        skipped_all.blas.as_ref().unwrap().0.cached_plan_count(),
        expected_shapes
    );
    assert!(
        !crate::cuda::cublaslt::mock::calls()
            .iter()
            .any(|call| matches!(call, crate::cuda::cublaslt::mock::Call::Matmul { .. })),
        "startup autotuning must skip shapes already cached by --cublaslt-tuning"
    );

    // Compatibility with Unit P22 (`max_step_tokens > 80`): startup autotuning also tunes
    // `M = flat` (e.g. 256) with temporary `tmp_x`/`tmp_y` sized to hold `flat` rows.
    crate::cuda::cublaslt::mock::reset();
    let (large_tuned, _) = Layer0Executor::load_timed_impl(
        &ctx,
        ExecutionPackage::parse(&package).unwrap(),
        &directory.0,
        false,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            cublaslt_autotune_startup: true,
            max_step_tokens: Some(256),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        large_tuned.blas.as_ref().unwrap().0.cached_plan_count(),
        expected_nk.len() * (CUBLASLT_STARTUP_M.len() + 1)
    );
    for &(n, k) in &expected_nk {
        assert!(
            large_tuned.blas.as_ref().unwrap().0.has_plan(256, n, k),
            "startup autotuning with max_step_tokens=256 must tune M=256 for ({n}, {k})"
        );
    }

    // Verify startup non-vocab shape coverage across rank 0 (GDN+QSA+PLE), rank 1 (+head),
    // fused MLP, and MTP drafter, and verify temporary non-vocab weight stays <= 80 MiB.
    let rank0_nk = startup_cublaslt_non_vocab_shapes(
        true,
        true,
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        &[],
    );
    assert!(rank0_nk.contains(&(336, HC_WIDTH as u32)));
    assert!(rank0_nk.contains(&(HC_WIDTH as u32, 320)));
    assert!(rank0_nk.contains(&(96, HIDDEN_SIZE as u32)));
    assert!(rank0_nk.contains(&(HIDDEN_SIZE as u32, 6144)));
    assert!(rank0_nk.contains(&(qsa::QKV_INDEX_ROWS as u32, HIDDEN_SIZE as u32)));
    assert!(rank0_nk.contains(&(PLE_KV_WIDTH as u32, PLE_EMBED as u32)));
    assert!(rank0_nk.contains(&(512, HIDDEN_SIZE as u32)));
    assert!(rank0_nk.contains(&(1, HIDDEN_SIZE as u32)));
    assert!(rank0_nk.contains(&(SHARED_GATE_UP_N as u32, HIDDEN_SIZE as u32)));
    assert!(rank0_nk.contains(&(HIDDEN_SIZE as u32, SHARED_DOWN_K as u32)));
    assert!(!rank0_nk.contains(&(VOCAB_SIZE as u32, HIDDEN_SIZE as u32)));
    let max_tmp_bytes = rank0_nk
        .iter()
        .map(|&(n, k)| (n as usize) * (k as usize) * 2)
        .max()
        .unwrap()
        + rank0_nk
            .iter()
            .map(|&(_, k)| 80 * (k as usize) * 2)
            .max()
            .unwrap()
        + rank0_nk
            .iter()
            .map(|&(n, _)| 80 * (n as usize) * 2)
            .max()
            .unwrap();
    assert!(
        max_tmp_bytes <= 80 * 1024 * 1024,
        "temporary startup buffers must stay <= 80 MiB, got {max_tmp_bytes}B"
    );

    let rank1_fused_nk = startup_cublaslt_non_vocab_shapes(
        true,
        true,
        true,
        false,
        false,
        true,
        false,
        true,
        false,
        &[],
    );
    assert!(rank1_fused_nk.contains(&(320, HC_WIDTH as u32)));
    assert!(rank1_fused_nk.contains(&(FUSED_MLP_N as u32, HIDDEN_SIZE as u32)));
    assert!(!rank1_fused_nk.contains(&(PLE_KV_WIDTH as u32, PLE_EMBED as u32)));

    let mtp_nk = startup_cublaslt_non_vocab_shapes(
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        true,
        true,
        &[],
    );
    assert!(mtp_nk.contains(&(HIDDEN_SIZE as u32, HIDDEN_SIZE as u32)));
    assert!(mtp_nk.contains(&(320, HC_WIDTH as u32)));

    // Verify `final_head` lm_head autotuning reuses resident `lm_head.weight` + `head_sample` +
    // `head_logits` directly with zero extra vocab allocations.
    crate::cuda::cublaslt::mock::reset();
    let head_stream = ctx.stream().unwrap();
    let head_ws = ctx.allocate::<u8>(CUBLAS_WORKSPACE_BYTES).unwrap();
    let lm_head_w = ctx.allocate::<u16>(VOCAB_SIZE * HIDDEN_SIZE).unwrap();
    let head_sample = ctx.allocate::<u16>(MAX_FLAT_ROWS * HIDDEN_SIZE).unwrap();
    let head_logits = ctx.allocate::<u16>(MAX_FLAT_ROWS * VOCAB_SIZE).unwrap();
    let mut head_blas = Blas::with_library(&ctx, crate::cuda::cublaslt::mock::library()).unwrap();
    crate::cuda::ffi::mock::clear_calls();
    crate::cuda::cublaslt::mock::clear_calls();
    head_blas
        .autotune_shape(
            &head_stream,
            &head_ws,
            &head_sample,
            &lm_head_w,
            &head_logits,
            1,
            VOCAB_SIZE as u32,
            HIDDEN_SIZE as u32,
        )
        .unwrap();
    assert!(
        !crate::cuda::ffi::mock::calls()
            .contains(&crate::cuda::ffi::mock::Operation::MemoryAllocate),
        "lm_head startup autotune must allocate zero extra device memory"
    );
    assert!(crate::cuda::cublaslt::mock::calls().iter().any(|call| {
        matches!(
            call,
            crate::cuda::cublaslt::mock::Call::Matmul { a, b, d, .. }
                if *a == lm_head_w.address()
                    && *b == head_sample.address()
                    && *d == head_logits.address()
        )
    }));
}

#[test]
fn fast_ple_stage_pipelined_decode_matches_stock_and_streams_async_prefetch() {
    use crate::ple::{MAX_PREFETCH_THREADS, PrefetchRequest};

    let run = |fast_ple_stage: bool, fast_pipeline_stage: bool| {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let package0 = hybrid_package_through(23, true);
        let package1 = rank1_package();
        let directory = kernels();
        let qsa = qsa_kernels();
        let ple_dir = embedding_directory();
        let executor0 = load_range(
            &ctx0,
            &package0,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                qsa_kernels: Some(qsa.0.clone()),
                fast_ple_stage,
                fast_pipeline_stage,
                ..ple_options(&package0, &ple_dir)
            },
        )
        .unwrap();
        let executor1 = load_range(
            &ctx1,
            &package1,
            &directory,
            &ExecutorOptions {
                qsa_kernels: Some(qsa.0.clone()),
                final_head: true,
                head_multi: true,
                fast_ple_stage,
                fast_pipeline_stage,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();

        // Rank 1 has no PLE or embedding table so it must never spawn a PleGatherPool.
        assert!(executor1.ple_pool().is_none());
        assert_eq!(executor0.ple_pool().is_some(), fast_ple_stage);
        assert_eq!(executor0.fast_ple_stage(), fast_ple_stage);
        if let Some(pool) = executor0.ple_pool() {
            assert_eq!(pool.prefetch_threads(), MAX_PREFETCH_THREADS);
        }

        let mut generator = generate::BatchedGenerator::new(executor0, executor1).unwrap();
        let probe = generator.peer_access().unwrap();
        generator
            .configure_payload(generate::PpPeerRequest::On, Some(probe))
            .unwrap();
        let mut drafter = batched_distinct_drafter_with(&ctx1, false).0;

        // 2 pipeline groups x 4 requests x 5 verify tokens (20 tokens per group -> hits
        // PARALLEL_TOKEN_THRESHOLD >= 8 for single-wake fused staging).
        const GROUP_SIZE: usize = 4;
        const DRAFTS: usize = 4;
        let mut group_a = Vec::new();
        let mut group_b = Vec::new();
        let mut drafter_a = Vec::new();
        let mut drafter_b = Vec::new();
        for i in 0..GROUP_SIZE {
            let ra = generator.admit().unwrap();
            let da = drafter.admit().unwrap();
            let prompt_a = vec![1 + (i as i64 % 3), 2 + (i as i64 % 3), 3];
            let chunk_a = generator.prefill_chunk_mtp(ra, &prompt_a).unwrap();
            let mut next_a = prompt_a[1..].to_vec();
            next_a.push(i64::from(chunk_a.next_token));
            let drafts_a = drafter
                .draft_after_target(da, &next_a, &chunk_a.multi_bf16, DRAFTS)
                .unwrap();
            group_a.push((ra, i64::from(chunk_a.next_token), drafts_a));
            drafter_a.push(da);

            let rb = generator.admit().unwrap();
            let db = drafter.admit().unwrap();
            let prompt_b = vec![2 + (i as i64 % 3), 3, 1 + (i as i64 % 3)];
            let chunk_b = generator.prefill_chunk_mtp(rb, &prompt_b).unwrap();
            let mut next_b = prompt_b[1..].to_vec();
            next_b.push(i64::from(chunk_b.next_token));
            let drafts_b = drafter
                .draft_after_target(db, &next_b, &chunk_b.multi_bf16, DRAFTS)
                .unwrap();
            group_b.push((rb, i64::from(chunk_b.next_token), drafts_b));
            drafter_b.push(db);
        }

        // Capture uploads & launches during the steady-state pipelined verify cycle.
        let madvise_before = generator
            .rank0_executor()
            .ple_pool()
            .map(|pool| {
                pool.take_prefetch_log();
                pool.madvise_chunks()
            })
            .unwrap_or(0);
        mock::enable_upload_contents();
        mock::clear_uploads();
        mock::clear_launches();

        let inputs_a: Vec<_> = group_a
            .iter()
            .map(|(r, cur, d)| (*r, *cur, d.as_slice()))
            .collect();
        let pending_a = generator.verify_rank0_stage(&inputs_a, &[]).unwrap();

        let inputs_b: Vec<_> = group_b
            .iter()
            .map(|(r, cur, d)| (*r, *cur, d.as_slice()))
            .collect();
        let (pending_b, finish_a, _step_timing) = generator
            .verify_pipeline_step(&mut drafter, pending_a, &drafter_a, &inputs_b, &[], DRAFTS)
            .unwrap();

        if fast_ple_stage {
            let pool = generator.rank0_executor().ple_pool().expect("ple pool");
            // Decode verify stages rely on async prefetcher and skip synchronous madvise.
            assert_eq!(pool.madvise_chunks() - madvise_before, 0);
            let prefetch_log_after_step = pool.take_prefetch_log();
            // Expect 1 bonus batch + DRAFTS per-step draft batches streamed from GPU 1.
            assert_eq!(prefetch_log_after_step.len(), 1 + DRAFTS);
            let post_contexts_a: Vec<[i64; 2]> = group_a
                .iter()
                .map(|(r, _, _)| generator.rank0_ngram_context(*r).unwrap())
                .collect();
            let expected_bonus: Vec<PrefetchRequest> = post_contexts_a
                .iter()
                .zip(&finish_a.outcomes)
                .map(|(ctx, outcome)| PrefetchRequest {
                    context: ctx.to_vec(),
                    tokens: vec![i64::from(outcome.accepted.bonus)],
                })
                .collect();
            assert_eq!(prefetch_log_after_step[0], expected_bonus);

            for step in 0..DRAFTS {
                let expected_step: Vec<PrefetchRequest> = post_contexts_a
                    .iter()
                    .zip(&finish_a.outcomes)
                    .zip(&finish_a.next_drafts)
                    .map(|((ctx, outcome), drafts)| {
                        let bonus = i64::from(outcome.accepted.bonus);
                        let draft_ctx =
                            generate::draft_token_context_2(*ctx, bonus, &drafts[..=step]);
                        PrefetchRequest {
                            context: draft_ctx.to_vec(),
                            tokens: vec![i64::from(drafts[step])],
                        }
                    })
                    .collect();
                assert_eq!(
                    prefetch_log_after_step[1 + step],
                    expected_step,
                    "draft step {step}"
                );
            }
        }

        let finish_b = generator
            .verify_finish_pending(&mut drafter, pending_b, &drafter_b, DRAFTS)
            .unwrap();

        let r0_inputs_addr = generator.rank0_executor().scratch.inputs.address();
        let r0_ple_addr = generator
            .rank0_executor()
            .ple
            .as_ref()
            .expect("PLE layer present")
            .embeddings
            .address();
        let mut r0_embed_uploads = Vec::new();
        let mut r0_ple_uploads = Vec::new();
        for (upload, bytes) in mock::uploads().into_iter().zip(mock::upload_contents()) {
            if upload.destination == r0_inputs_addr {
                r0_embed_uploads.push(bytes);
            } else if upload.destination == r0_ple_addr {
                r0_ple_uploads.push(bytes);
            }
        }
        assert_eq!(r0_embed_uploads.len(), 2, "two rank-0 verify stages");
        assert_eq!(r0_ple_uploads.len(), 2, "two rank-0 verify stages");

        let launches: Vec<_> = mock::launches()
            .into_iter()
            .map(|l| (l.name, l.grid, l.block))
            .collect();
        let emitted_a: Vec<_> = finish_a
            .outcomes
            .iter()
            .map(|o| o.accepted.emitted.clone())
            .collect();
        let emitted_b: Vec<_> = finish_b
            .outcomes
            .iter()
            .map(|o| o.accepted.emitted.clone())
            .collect();
        let positions: Vec<_> = group_a
            .iter()
            .chain(&group_b)
            .map(|(r, _, _)| generator.committed_positions(*r).unwrap())
            .collect();

        (
            emitted_a,
            finish_a.next_drafts,
            emitted_b,
            finish_b.next_drafts,
            positions,
            r0_embed_uploads,
            r0_ple_uploads,
            launches,
        )
    };

    let stock = run(false, false);
    let p26_only = run(true, false);
    let p26_and_fast = run(true, true);

    assert_eq!(p26_only.0, stock.0, "emitted_a standalone");
    assert_eq!(p26_only.1, stock.1, "next_drafts_a standalone");
    assert_eq!(p26_only.2, stock.2, "emitted_b standalone");
    assert_eq!(p26_only.3, stock.3, "next_drafts_b standalone");
    assert_eq!(p26_only.4, stock.4, "committed positions standalone");
    assert_eq!(p26_only.5, stock.5, "rank-0 embedding uploads standalone");
    assert_eq!(p26_only.6, stock.6, "rank-0 PLE uploads standalone");
    assert_eq!(p26_only.7.len(), stock.7.len(), "launch count standalone");

    assert_eq!(p26_and_fast.0, stock.0, "emitted_a composed");
    assert_eq!(p26_and_fast.1, stock.1, "next_drafts_a composed");
    assert_eq!(p26_and_fast.2, stock.2, "emitted_b composed");
    assert_eq!(p26_and_fast.3, stock.3, "next_drafts_b composed");
    assert_eq!(p26_and_fast.4, stock.4, "committed positions composed");
    assert_eq!(p26_and_fast.5, stock.5, "rank-0 embedding uploads composed");
    assert_eq!(p26_and_fast.6, stock.6, "rank-0 PLE uploads composed");
    assert_eq!(p26_and_fast.7.len(), stock.7.len(), "launch count composed");
}

#[test]
fn upload_device_group_parallel_multi_range_and_zero_tail() {
    use crate::execution_package::DeviceRangeDescriptor;
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_a = dir.0.join("shard_a.bin");
    let file_b = dir.0.join("shard_b.bin");
    let data_a: Vec<u8> = (0usize..128 * 1024)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xff) as u8)
        .collect();
    let data_b: Vec<u8> = (0usize..128 * 1024)
        .map(|i| ((i.wrapping_mul(17).wrapping_add(13)) & 0xff) as u8)
        .collect();
    std::fs::write(&file_a, &data_a).unwrap();
    std::fs::write(&file_b, &data_b).unwrap();

    let handle_a = std::fs::File::open(&file_a).unwrap();
    let handle_b = std::fs::File::open(&file_b).unwrap();

    // 72 independent ranges across two files with heterogeneous lengths plus a non-empty zero tail.
    let mut ranges = Vec::with_capacity(72);
    let mut sources = Vec::with_capacity(72);
    let mut expected = Vec::new();
    for idx in 0..72usize {
        let use_b = idx % 3 == 0;
        let len = 512 + (idx % 7) * 256;
        let offset = idx * 1024;
        let slice = if use_b {
            &data_b[offset..offset + len]
        } else {
            &data_a[offset..offset + len]
        };
        expected.extend_from_slice(slice);
        ranges.push(DeviceRangeDescriptor {
            file: if use_b {
                "shard_b.bin".to_owned()
            } else {
                "shard_a.bin".to_owned()
            },
            offset: offset as u64,
            byte_length: len as u64,
            sha256: sha256(slice),
        });
        sources.push(DeviceRangeSource {
            file: if use_b { &handle_b } else { &handle_a },
            path: if use_b { &file_b } else { &file_a },
            offset: offset as u64,
            byte_length: len,
            is_device_only_file: true,
        });
    }
    let zero_tail_bytes = 1024u64;
    expected.resize(expected.len() + zero_tail_bytes as usize, 0);

    let descriptor = DeviceTensorDescriptor {
        name: "layers.0.moe.w13_weight".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(expected.len() as u64).unwrap()],
        layout: Layout::RowMajor,
        range_count: ranges.len() as u64,
        zero_tail_bytes,
        ranges,
    };

    let ctx = context();
    mock::enable_upload_contents();
    let stream = ctx.stream().unwrap();
    let mut staging = ctx.allocate_pinned::<u8>(expected.len()).unwrap();
    // Pre-fill staging with non-zero poison bytes so zero-tail clearing is genuinely verified.
    staging.as_mut_bytes().unwrap().fill(0xa5);
    let mut tensors = HashMap::new();

    let (staged, hashed, _uploaded) = upload_device_group(
        &ctx,
        &stream,
        &mut staging,
        vec![(descriptor, sources)],
        &mut tensors,
    )
    .unwrap();

    assert!(
        hashed > Duration::ZERO,
        "hashed duration must be positive when ranges are verified"
    );
    assert!(staged > Duration::ZERO || hashed > Duration::ZERO);
    assert!(tensors.contains_key("layers.0.moe.w13_weight"));
    let uploads = mock::upload_contents();
    assert_eq!(uploads.len(), 1);
    assert_eq!(uploads[0], expected);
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
fn upload_device_group_propagates_io_error_and_handles_edge_cases() {
    use crate::execution_package::{DeviceRangeDescriptor, Sha256};
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_path = dir.0.join("short.bin");
    let data = vec![0x42u8; 256];
    std::fs::write(&file_path, &data).unwrap();
    let handle = std::fs::File::open(&file_path).unwrap();

    let ctx = context();
    mock::enable_upload_contents();
    let stream = ctx.stream().unwrap();

    // Edge case 1: empty group returns zero durations and uploads nothing.
    let mut staging = ctx.allocate_pinned::<u8>(1024).unwrap();
    let mut tensors = HashMap::new();
    let (staged, hashed, uploaded) =
        upload_device_group(&ctx, &stream, &mut staging, Vec::new(), &mut tensors).unwrap();
    assert_eq!(
        (staged, hashed, uploaded),
        (Duration::ZERO, Duration::ZERO, Duration::ZERO)
    );
    assert!(tensors.is_empty());
    assert!(mock::upload_contents().is_empty());

    // Edge case 2: zero-length zero-tail + zero-range tensor with non-empty zero tail.
    let range_only_desc = DeviceTensorDescriptor {
        name: "range_only".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(128).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "short.bin".to_owned(),
            offset: 0,
            byte_length: 128,
            sha256: sha256(&data[..128]),
        }],
    };
    let range_only_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 0,
        byte_length: 128,
        is_device_only_file: true,
    }];
    let tail_only_desc = DeviceTensorDescriptor {
        name: "tail_only".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(64).unwrap()],
        layout: Layout::RowMajor,
        range_count: 0,
        zero_tail_bytes: 64,
        ranges: Vec::new(),
    };
    staging.as_mut_bytes().unwrap().fill(0xdd);
    let (_, hashed, _) = upload_device_group(
        &ctx,
        &stream,
        &mut staging,
        vec![
            (range_only_desc, range_only_src),
            (tail_only_desc, Vec::new()),
        ],
        &mut tensors,
    )
    .unwrap();
    assert!(hashed > Duration::ZERO);
    let uploads = mock::upload_contents();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0], vec![0x42u8; 128]);
    assert_eq!(uploads[1], vec![0u8; 64]);

    // Edge case 3: zero-range tensor alone produces hashed == Duration::ZERO.
    let tail_alone = DeviceTensorDescriptor {
        name: "tail_alone".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(32).unwrap()],
        layout: Layout::RowMajor,
        range_count: 0,
        zero_tail_bytes: 32,
        ranges: Vec::new(),
    };
    let mut tensors_alone = HashMap::new();
    let (_, hashed_alone, _) = upload_device_group(
        &ctx,
        &stream,
        &mut staging,
        vec![(tail_alone, Vec::new())],
        &mut tensors_alone,
    )
    .unwrap();
    assert_eq!(hashed_alone, Duration::ZERO);

    // Edge case 4: I/O error (range exceeds file EOF) propagates ExecutorError::Io and beats
    // a later tensor's HashMismatch deterministically.
    let eof_desc = DeviceTensorDescriptor {
        name: "eof_tensor".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(512).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "short.bin".to_owned(),
            offset: 128,
            byte_length: 512,
            sha256: Sha256::from_bytes([0; 32]),
        }],
    };
    let eof_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 128,
        byte_length: 512,
        is_device_only_file: true,
    }];
    let bad_hash_desc = DeviceTensorDescriptor {
        name: "bad_hash_tensor".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(64).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "short.bin".to_owned(),
            offset: 0,
            byte_length: 64,
            sha256: Sha256::from_bytes([0xee; 32]),
        }],
    };
    let bad_hash_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 0,
        byte_length: 64,
        is_device_only_file: true,
    }];
    let mut tensors_err = HashMap::new();
    let err = upload_device_group(
        &ctx,
        &stream,
        &mut staging,
        vec![(eof_desc, eof_src), (bad_hash_desc, bad_hash_src)],
        &mut tensors_err,
    )
    .unwrap_err();
    assert!(
        matches!(err, ExecutorError::Io { ref path, ref source } if path == &file_path && source.kind() == std::io::ErrorKind::UnexpectedEof),
        "expected UnexpectedEof Io error for short.bin, got {err:?}"
    );

    // Edge case 5: staging buffer smaller than tensor byte length fails cleanly with InvalidPackage.
    let mut small_staging = ctx.allocate_pinned::<u8>(16).unwrap();
    let oversized_desc = DeviceTensorDescriptor {
        name: "oversized".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(64).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "short.bin".to_owned(),
            offset: 0,
            byte_length: 64,
            sha256: sha256(&data[..64]),
        }],
    };
    let oversized_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 0,
        byte_length: 64,
        is_device_only_file: true,
    }];
    let err = upload_device_group(
        &ctx,
        &stream,
        &mut small_staging,
        vec![(oversized_desc, oversized_src)],
        &mut HashMap::new(),
    )
    .unwrap_err();
    assert!(
        matches!(err, ExecutorError::InvalidPackage(_)),
        "expected InvalidPackage when staging buffer is too small, got {err:?}"
    );

    // Timing split helper invariants: exact wall-time conservation and positive hash attribution.
    let wall = Duration::from_millis(100);
    let (s, h) = split_parallel_load_wall(wall, 20_000, 80_000, true);
    assert_eq!(s + h, wall);
    assert_eq!(s, Duration::from_millis(20));
    assert_eq!(h, Duration::from_millis(80));
    let (s_tiny, h_tiny) = split_parallel_load_wall(Duration::from_nanos(10), 1000, 1, true);
    assert_eq!(s_tiny + h_tiny, Duration::from_nanos(10));
    assert!(h_tiny >= Duration::from_nanos(1));
    assert_eq!(
        split_parallel_load_wall(wall, 100, 100, false),
        (Duration::ZERO, Duration::ZERO)
    );
}

#[test]
fn device_group_uploader_ping_pong_overlaps_h2d_and_uploads_bit_exact() {
    use crate::execution_package::DeviceRangeDescriptor;
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_path = dir.0.join("ping_pong.bin");
    let data: Vec<u8> = (0usize..32 * 1024)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 3) ^ 0x9b) & 0xff) as u8)
        .collect();
    std::fs::write(&file_path, &data).unwrap();
    let handle = std::fs::File::open(&file_path).unwrap();

    // Four 4096-byte device tensors (3584 bytes payload + 512 bytes zero tail each)
    // uploaded with a 4096-byte group cap so every tensor forms its own device group.
    let group_cap = 4096usize;
    let payload_len = 3584usize;
    let zero_tail = 512usize;
    let mut expected_uploads = Vec::new();
    let make_group = |group_idx: usize| {
        let offset = group_idx * 4096;
        let slice = &data[offset..offset + payload_len];
        let mut expected = slice.to_vec();
        expected.resize(group_cap, 0);
        let desc = DeviceTensorDescriptor {
            name: format!("layers.{group_idx}.moe.w2_weight"),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(group_cap as u64).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: zero_tail as u64,
            ranges: vec![DeviceRangeDescriptor {
                file: "ping_pong.bin".to_owned(),
                offset: offset as u64,
                byte_length: payload_len as u64,
                sha256: sha256(slice),
            }],
        };
        let src = vec![DeviceRangeSource {
            file: &handle,
            path: &file_path,
            offset: offset as u64,
            byte_length: payload_len,
            is_device_only_file: true,
        }];
        (vec![(desc, src)], expected)
    };

    let ctx = context();
    mock::enable_upload_contents();
    let stream = ctx.stream().unwrap();

    // Single-group sizing (device_total <= max_staged_bytes) allocates only 1 buffer.
    let single = DeviceGroupUploader::new(&ctx, 4096, 4096, 4096).unwrap();
    assert_eq!(single.slot_count(), 1);
    drop(single);

    // Multi-group sizing (device_total > max_staged_bytes) allocates 2 ping-pong buffers.
    mock::clear_calls();
    let mut uploader =
        DeviceGroupUploader::new(&ctx, (group_cap * 4) as u64, group_cap as u64, group_cap)
            .unwrap();
    assert_eq!(uploader.slot_count(), 2);
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|op| **op == Operation::MemoryAllocateHost)
            .count(),
        2,
        "expected exactly 2 pinned staging buffers for multi-group ping-pong"
    );
    // Poison both staging buffers so zero-tail clearing is verified in both slots.
    for buf in &mut uploader.staging_buffers {
        buf.as_mut_bytes().unwrap().fill(0xa5);
    }

    let mut tensors = HashMap::new();

    // Group 0 -> slot 0: enqueues H2D + records event with ZERO EventSynchronize.
    mock::clear_calls();
    let (group0, exp0) = make_group(0);
    expected_uploads.push(exp0);
    uploader
        .enqueue_group(&ctx, &stream, group0, &mut tensors)
        .unwrap();
    let calls0 = mock::calls();
    assert_eq!(
        calls0
            .iter()
            .filter(|op| **op == Operation::CopyHostToDevice)
            .count(),
        1
    );
    assert_eq!(
        calls0
            .iter()
            .filter(|op| **op == Operation::EventRecord)
            .count(),
        1
    );
    assert_eq!(
        calls0
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        0,
        "group 0 must not block on EventSynchronize"
    );
    assert_eq!(
        uploader.staging_buffers[0].as_mut_bytes().err(),
        Some(CudaError::HostInFlight),
        "slot 0 must be in flight after group 0"
    );
    assert!(
        uploader.staging_buffers[1].as_mut_bytes().is_ok(),
        "slot 1 must remain idle until group 1"
    );

    // Group 1 -> slot 1: overlaps with slot 0 in flight — STILL ZERO EventSynchronize!
    mock::clear_calls();
    let (group1, exp1) = make_group(1);
    expected_uploads.push(exp1);
    uploader
        .enqueue_group(&ctx, &stream, group1, &mut tensors)
        .unwrap();
    let calls1 = mock::calls();
    assert_eq!(
        calls1
            .iter()
            .filter(|op| **op == Operation::CopyHostToDevice)
            .count(),
        1
    );
    assert_eq!(
        calls1
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        0,
        "group 1 must overlap with group 0 without synchronizing"
    );
    assert_eq!(
        uploader.staging_buffers[0].as_mut_bytes().err(),
        Some(CudaError::HostInFlight)
    );
    assert_eq!(
        uploader.staging_buffers[1].as_mut_bytes().err(),
        Some(CudaError::HostInFlight)
    );

    // Group 2 -> slot 0: waits ONLY for slot 0's group 0 event before reusing slot 0,
    // leaving slot 1 in flight, then enqueues group 2 on slot 0.
    mock::clear_calls();
    let (group2, exp2) = make_group(2);
    expected_uploads.push(exp2);
    uploader
        .enqueue_group(&ctx, &stream, group2, &mut tensors)
        .unwrap();
    let calls2 = mock::calls();
    let sync_pos = calls2
        .iter()
        .position(|op| *op == Operation::EventSynchronize)
        .expect("group 2 must synchronize slot 0 before reusing it");
    let copy_pos = calls2
        .iter()
        .position(|op| *op == Operation::CopyHostToDevice)
        .expect("group 2 must enqueue CopyHostToDevice");
    assert!(
        sync_pos < copy_pos,
        "slot 0 sync must precede group 2 CopyHostToDevice"
    );
    assert_eq!(
        calls2
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        1
    );

    // Group 3 -> slot 1: synchronizes slot 1's group 1 event, then enqueues group 3.
    mock::clear_calls();
    let (group3, exp3) = make_group(3);
    expected_uploads.push(exp3);
    uploader
        .enqueue_group(&ctx, &stream, group3, &mut tensors)
        .unwrap();
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        1
    );

    // Finish drains the remaining 2 slots so both pinned buffers are cleanly idle before drop.
    mock::clear_calls();
    let _waited = uploader.finish(&stream).unwrap();
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|op| **op == Operation::EventSynchronize)
            .count(),
        2
    );
    assert!(uploader.slot_events.iter().all(Option::is_none));
    assert!(uploader.staging_buffers[0].as_mut_bytes().is_ok());
    assert!(uploader.staging_buffers[1].as_mut_bytes().is_ok());

    assert_eq!(tensors.len(), 4);
    assert_eq!(mock::upload_contents(), expected_uploads);
}

#[test]
fn device_group_uploader_error_in_group2_drains_inflight_group1_cleanly() {
    use crate::execution_package::{DeviceRangeDescriptor, Sha256};
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_path = dir.0.join("ping_pong_err.bin");
    let data: Vec<u8> = (0usize..8192)
        .map(|i| ((i.wrapping_mul(19) ^ 0x3c) & 0xff) as u8)
        .collect();
    std::fs::write(&file_path, &data).unwrap();
    let handle = std::fs::File::open(&file_path).unwrap();

    let ctx = context();
    let stream = ctx.stream().unwrap();
    let mut uploader = DeviceGroupUploader::new(&ctx, 8192, 4096, 4096).unwrap();
    assert_eq!(uploader.slot_count(), 2);

    let mut tensors = HashMap::new();
    let group0_desc = DeviceTensorDescriptor {
        name: "group0_valid".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(4096).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "ping_pong_err.bin".to_owned(),
            offset: 0,
            byte_length: 4096,
            sha256: sha256(&data[..4096]),
        }],
    };
    let group0_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 0,
        byte_length: 4096,
        is_device_only_file: true,
    }];
    uploader
        .enqueue_group(&ctx, &stream, vec![(group0_desc, group0_src)], &mut tensors)
        .unwrap();
    assert_eq!(
        uploader.staging_buffers[0].as_mut_bytes().err(),
        Some(CudaError::HostInFlight),
        "group 0 must still be in flight when group 1 starts"
    );

    // Group 1 fails SHA-256 verification while group 0 is in flight on slot 0.
    mock::clear_calls();
    let group1_desc = DeviceTensorDescriptor {
        name: "group1_corrupt".to_owned(),
        dtype: DType::U8,
        shape: vec![NonZeroU64::new(4096).unwrap()],
        layout: Layout::RowMajor,
        range_count: 1,
        zero_tail_bytes: 0,
        ranges: vec![DeviceRangeDescriptor {
            file: "ping_pong_err.bin".to_owned(),
            offset: 4096,
            byte_length: 4096,
            sha256: Sha256::from_bytes([0xde; 32]),
        }],
    };
    let group1_src = vec![DeviceRangeSource {
        file: &handle,
        path: &file_path,
        offset: 4096,
        byte_length: 4096,
        is_device_only_file: true,
    }];
    let err = uploader
        .enqueue_group(&ctx, &stream, vec![(group1_desc, group1_src)], &mut tensors)
        .unwrap_err();
    assert!(
        matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "group1_corrupt"),
        "expected HashMismatch for group1_corrupt, got {err:?}"
    );
    assert!(
        mock::calls().contains(&Operation::StreamSynchronize),
        "error path must drain in-flight H2D via stream synchronize"
    );
    assert!(uploader.slot_events.iter().all(Option::is_none));
    assert!(
        uploader.staging_buffers[0].as_mut_bytes().is_ok(),
        "slot 0 must be reclaimed (no HostInFlight) before returning Err"
    );
    assert!(
        uploader.staging_buffers[1].as_mut_bytes().is_ok(),
        "slot 1 must be idle before returning Err"
    );
    drop(uploader);
}

#[test]
fn upload_device_group_equal_length_batches_and_error_precedence() {
    use crate::execution_package::{DeviceRangeDescriptor, Sha256};
    use std::num::NonZeroU64;

    let dir = Directory::new();
    let file_path = dir.0.join("equal_ranges.bin");
    let data: Vec<u8> = (0usize..64 * 1024)
        .map(|i| ((i.wrapping_mul(53) ^ (i >> 3) ^ 0x6d) & 0xff) as u8)
        .collect();
    std::fs::write(&file_path, &data).unwrap();
    let handle = std::fs::File::open(&file_path).unwrap();

    let ctx = context();
    mock::enable_upload_contents();
    let stream = ctx.stream().unwrap();

    // Case 1: 27 equal-length 1024-byte ranges (3 full 8-way batches + 1 partial 3-way batch)
    // across two tensors through DeviceGroupUploader; verify bit-exact upload contents.
    let build_equal_tensor = |name: &str, base_idx: usize, count: usize, stride: usize| {
        let mut ranges = Vec::with_capacity(count);
        let mut sources = Vec::with_capacity(count);
        let mut expected = Vec::with_capacity(count * stride);
        for local_idx in 0..count {
            let offset = (base_idx + local_idx) * stride;
            let slice = &data[offset..offset + stride];
            expected.extend_from_slice(slice);
            ranges.push(DeviceRangeDescriptor {
                file: "equal_ranges.bin".to_owned(),
                offset: offset as u64,
                byte_length: stride as u64,
                sha256: sha256(slice),
            });
            sources.push(DeviceRangeSource {
                file: &handle,
                path: &file_path,
                offset: offset as u64,
                byte_length: stride,
                is_device_only_file: true,
            });
        }
        let desc = DeviceTensorDescriptor {
            name: name.to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(expected.len() as u64).unwrap()],
            layout: Layout::RowMajor,
            range_count: count as u64,
            zero_tail_bytes: 0,
            ranges,
        };
        (desc, sources, expected)
    };

    let (desc_a, src_a, exp_a) = build_equal_tensor("layers.0.moe.equal_a", 0, 16, 1024);
    let (desc_b, src_b, exp_b) = build_equal_tensor("layers.0.moe.equal_b", 16, 11, 1024);
    let total_bytes = exp_a.len() + exp_b.len();
    let mut uploader =
        DeviceGroupUploader::new(&ctx, total_bytes as u64, total_bytes as u64, total_bytes)
            .unwrap();
    let mut tensors = HashMap::new();
    let (_, hashed, _) = uploader
        .enqueue_group(
            &ctx,
            &stream,
            vec![(desc_a, src_a), (desc_b, src_b)],
            &mut tensors,
        )
        .unwrap();
    uploader.finish(&stream).unwrap();
    assert!(hashed > Duration::ZERO);
    let uploads = mock::upload_contents();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0], exp_a);
    assert_eq!(uploads[1], exp_b);

    // Case 2: multi-range HashMismatch across equal-length batches — tensor 1 has corrupt
    // ranges in batch 2 and batch 3, tensor 0 has a corrupt range in batch 1; tensor 0 wins.
    for _ in 0..8 {
        let (mut d0, s0, e0) = build_equal_tensor("equal_first", 0, 16, 1024);
        let (mut d1, s1, e1) = build_equal_tensor("equal_second", 16, 16, 1024);
        d0.ranges[13].sha256 = Sha256::from_bytes([0xaa; 32]);
        d1.ranges[0].sha256 = Sha256::from_bytes([0xbb; 32]);
        d1.ranges[9].sha256 = Sha256::from_bytes([0xcc; 32]);
        let mut staging = ctx.allocate_pinned::<u8>(e0.len() + e1.len()).unwrap();
        let err = upload_device_group(
            &ctx,
            &stream,
            &mut staging,
            vec![(d0, s0), (d1, s1)],
            &mut HashMap::new(),
        )
        .unwrap_err();
        assert!(
            matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "equal_first"),
            "expected earliest tensor equal_first to win, got {err:?}"
        );
    }

    // Case 3: within a single 8-range equal-length batch, an earlier range's HashMismatch
    // (range 1) must still beat a later range's I/O UnexpectedEof error (range 5).
    for _ in 0..8 {
        let (mut d0, mut s0, e0) = build_equal_tensor("hash_before_io", 0, 8, 1024);
        d0.ranges[1].sha256 = Sha256::from_bytes([0xdd; 32]);
        s0[5].offset = (data.len() - 64) as u64; // triggers UnexpectedEof at range 5
        let mut staging = ctx.allocate_pinned::<u8>(e0.len()).unwrap();
        let err = upload_device_group(
            &ctx,
            &stream,
            &mut staging,
            vec![(d0, s0)],
            &mut HashMap::new(),
        )
        .unwrap_err();
        assert!(
            matches!(err, ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == "hash_before_io"),
            "expected earlier-in-batch HashMismatch to beat later-in-batch Io error, got {err:?}"
        );
    }

    // Case 4: within a single 8-range equal-length batch, an earlier range's I/O error
    // (range 2) must beat a later range's HashMismatch (range 6).
    for _ in 0..8 {
        let (mut d0, mut s0, e0) = build_equal_tensor("io_before_hash", 0, 8, 1024);
        s0[2].offset = (data.len() - 64) as u64; // triggers UnexpectedEof at range 2
        d0.ranges[6].sha256 = Sha256::from_bytes([0xee; 32]);
        let mut staging = ctx.allocate_pinned::<u8>(e0.len()).unwrap();
        let err = upload_device_group(
            &ctx,
            &stream,
            &mut staging,
            vec![(d0, s0)],
            &mut HashMap::new(),
        )
        .unwrap_err();
        assert!(
            matches!(err, ExecutorError::Io { ref path, ref source } if path == &file_path && source.kind() == std::io::ErrorKind::UnexpectedEof),
            "expected earlier-in-batch UnexpectedEof to beat later-in-batch HashMismatch, got {err:?}"
        );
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

fn router_cuda_fast_align_kernels() -> Directory {
    let dir = Directory::new();
    router_cuda::write_mock_pack(&dir.0);
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let chunk256 = entries
        .iter()
        .find(|entry| entry["name"] == router_cuda::ALIGN_CHUNK256_KERNEL)
        .unwrap()
        .clone();
    for (name, block_size) in [
        (router_cuda::ALIGN_FAST_8_KERNEL, 8),
        (router_cuda::ALIGN_FAST_16_KERNEL, 16),
        (router_cuda::ALIGN_FAST_32_KERNEL, 32),
    ] {
        let mut entry = chunk256.clone();
        entry["name"] = name.into();
        entry["entry_symbol"] = name.into();
        entry["num_warps"] = 32.into();
        entry["constexprs"]["MAX_TOKENS"] = 1024.into();
        entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
        entries.push(entry);
    }
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
}

fn router_cuda_v11_kernels() -> Directory {
    router_cuda_v11_with_max_tokens(2048)
}

fn router_cuda_v11_4096_kernels() -> Directory {
    router_cuda_v11_with_max_tokens(4096)
}

fn router_cuda_v11_with_max_tokens(max_tokens: u32) -> Directory {
    let dir = Directory::new();
    router_cuda::write_mock_pack(&dir.0);
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let chunk256 = entries
        .iter()
        .find(|entry| entry["name"] == router_cuda::ALIGN_CHUNK256_KERNEL)
        .unwrap()
        .clone();
    let digest = entries[0]["sha256"].clone();
    for (name, block_size) in [
        (router_cuda::ALIGN_FAST_8_KERNEL, 8u32),
        (router_cuda::ALIGN_FAST_16_KERNEL, 16),
        (router_cuda::ALIGN_FAST_32_KERNEL, 32),
        (router_cuda::ALIGN_FAST_64_KERNEL, 64),
    ] {
        let mut entry = chunk256.clone();
        entry["name"] = name.into();
        entry["entry_symbol"] = name.into();
        entry["num_warps"] = 32.into();
        entry["constexprs"]["MAX_TOKENS"] = max_tokens.into();
        entry["constexprs"]["MOE_BLOCK_SIZE"] = block_size.into();
        entries.push(entry);
    }
    entries.push(serde_json::json!({
        "name": router_cuda::FUSED_ROUTER_ALIGN8_KERNEL,
        "entry_symbol": router_cuda::FUSED_ROUTER_ALIGN8_KERNEL,
        "arguments": [
            {"name": "logits", "type": "*bf16"},
            {"name": "topk_ids", "type": "*i32"},
            {"name": "topk_weights", "type": "*fp32"},
            {"name": "sorted_token_ids", "type": "*i32"},
            {"name": "expert_ids", "type": "*i32"},
            {"name": "total_tokens_post_pad", "type": "*i32"},
            {"name": "logits_stride", "type": "i32"},
            {"name": "tokens", "type": "i32"},
            {"name": "max_num_tokens_padded", "type": "i32"},
            {"name": "max_num_m_blocks", "type": "i32"}
        ],
        "hidden_arguments": [],
        "constexprs": {
            "EXPERTS": 512,
            "MAX_TOKENS": router_cuda::FUSED_ROUTER_ALIGN8_MAX_TOKENS,
            "MOE_BLOCK_SIZE": 8,
            "TOPK": 10
        },
        "num_warps": 16,
        "num_stages": 1,
        "shared_memory_bytes": 0,
        "grid": "(1, 1, 1)",
        "cubin": "router_top10.cubin",
        "sha256": digest
    }));
    std::fs::write(&path, manifest.to_string()).unwrap();
    dir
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

#[test]
fn qwen_hillclimb_wave_q1_fast_align_and_block_sizes() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let fast_moe_dir = Directory::new();
    super::marlin_fast::write_mock_m32_pack(&fast_moe_dir.0, true);
    let router_fast_dir = router_cuda_fast_align_kernels();
    let router_legacy_dir = Directory::new();
    router_cuda::write_mock_pack(&router_legacy_dir.0);

    // M > 256 without fast align kernels fails clearly.
    let err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_legacy_dir.0.clone()),
            max_step_tokens: Some(512),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string().contains("9-kernel router_cuda pack"),
        "expected fast align error, got: {err}"
    );

    // Auto block size + m32_n256 + fast align up to M=1024.
    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_moe_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(1024),
            qwen_moe_block_size: QwenMoeBlockSize::Auto,
            qwen_moe_m32_n256: true,
            qwen_fast_moe_align: true,
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(executor.max_step_tokens(), 1024);
    assert!(executor.footprint.step_scratch >= marlin::MarlinBackend::device_bytes(74, 1024, 32));
    let req = executor.acquire().unwrap();
    executor.initialize_fresh(req).unwrap();

    // M = 5 (<= 80) stays on legacy align8 + m8 fast kernel.
    mock::clear_launches();
    executor.bench_step_generation(&[decode(req, 5)]).unwrap();
    let launches_5 = mock::launches();
    assert!(launches_5.iter().any(|l| l.name == "marlin_moe_align8"));
    assert!(launches_5.iter().any(|l| l.name.contains("_m8_")));
    executor.commit(req, 4).unwrap();

    // M = 128 (81..256) with --qwen-fast-moe-align -> block_size 8 -> fast align8 + m8 fast kernel.
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(req, 128)]).unwrap();
    let launches_128 = mock::launches();
    let align_128 = launches_128
        .iter()
        .find(|l| l.name == router_cuda::ALIGN_FAST_8_KERNEL)
        .expect("M=128 with --qwen-fast-moe-align uses align8 fast");
    assert_eq!(align_128.grid, [1, 1, 1]);
    assert_eq!(align_128.block, [1024, 1, 1]);
    assert!(launches_128.iter().any(|l| l.name.contains("_m8_")));
    executor.commit(req, 127).unwrap();

    // M = 256 -> block_size 16 -> fast align16 + m16 fast kernel.
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(req, 256)]).unwrap();
    let launches_256 = mock::launches();
    let align_256 = launches_256
        .iter()
        .find(|l| l.name == router_cuda::ALIGN_FAST_16_KERNEL)
        .expect("M=256 with auto uses align16 fast");
    assert_eq!(align_256.block, [1024, 1, 1]);
    assert!(launches_256.iter().any(|l| l.name.contains("_m16_")));
    executor.commit(req, 255).unwrap();

    // M = 512 -> block_size 32 -> fast align32 + m32 n256 fast kernel.
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(req, 512)]).unwrap();
    let launches_512 = mock::launches();
    let align_512 = launches_512
        .iter()
        .find(|l| l.name == router_cuda::ALIGN_FAST_32_KERNEL)
        .expect("M=512 with auto uses align32 fast");
    assert_eq!(align_512.block, [1024, 1, 1]);
    assert!(
        launches_512
            .iter()
            .any(|l| l.name.contains("_m32_") && l.name.contains("_n256_")),
        "M=512 with --qwen-moe-m32-n256 must launch m32 n256 fast kernel"
    );
    executor.commit(req, 511).unwrap();

    // M = 1024 -> block_size 32 -> fast align32 with M=1024.
    mock::clear_launches();
    executor.bench_step_prefill(&[decode(req, 1024)]).unwrap();
    let launches_1024 = mock::launches();
    let align_1024 = launches_1024
        .iter()
        .find(|l| l.name == router_cuda::ALIGN_FAST_32_KERNEL)
        .expect("M=1024 with auto uses align32 fast");
    assert_eq!(align_1024.arguments[4], 1024);
    executor.commit(req, 1023).unwrap();
}

#[test]
fn qwen_hillclimb_wave_q1_prefill_last_logits_and_slim_scratch() {
    let package = head_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let router_fast_dir = router_cuda_fast_align_kernels();

    // Verify slim scratch + prefill_last_logits significantly shrink VRAM at flat=512
    // and match actual mock allocated bytes.
    let ctx_full = context();
    let full_exec = load_with(
        &ctx_full,
        &package,
        &directory,
        &ExecutorOptions {
            final_head: true,
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(512),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let ctx_slim = context();
    let mut slim_exec = load_with(
        &ctx_slim,
        &package,
        &directory,
        &ExecutorOptions {
            final_head: true,
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(512),
            qwen_prefill_last_logits: true,
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        slim_exec.footprint.step_scratch < full_exec.footprint.step_scratch,
        "slim+compact logits must shrink step_scratch: slim={} full={}",
        slim_exec.footprint.step_scratch,
        full_exec.footprint.step_scratch
    );

    let req = slim_exec.acquire().unwrap();
    slim_exec.initialize_fresh(req).unwrap();

    // Final prefill chunk (M=16): runs lm_head with M=1 on last row only.
    mock::clear_launches();
    let _ = slim_exec
        .step_generation_prefill_timed(&[decode(req, 16)])
        .unwrap();
    let launches_final = mock::launches();
    let argmax_final: Vec<_> = launches_final
        .iter()
        .filter(|l| l.name == "lm_argmax_kernel")
        .collect();
    assert_eq!(argmax_final.len(), 1);
    assert_eq!(argmax_final[0].grid[0], 1, "last-row lm_argmax runs M=1");
    slim_exec.commit(req, 15).unwrap();

    // Non-final prefill chunk with skip_prefill_lm_head(true): skips lm_head/lm_argmax completely.
    mock::clear_launches();
    slim_exec.set_skip_prefill_lm_head(true);
    let _ = slim_exec
        .step_generation_prefill_timed(&[decode(req, 16)])
        .unwrap();
    let launches_skip = mock::launches();
    assert!(
        !launches_skip.iter().any(|l| l.name == "lm_argmax_kernel"),
        "non-final chunk with set_skip_prefill_lm_head(true) must skip lm_argmax"
    );
    slim_exec.commit(req, 15).unwrap();

    // Slim scratch rejects isolated/reference steps cleanly.
    let err = slim_exec
        .step_isolated_timed(&[decode(req, 1)], &[])
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::InvalidBatch(ref msg) if msg.contains("--qwen-slim-scratch")),
        "expected slim scratch rejection, got: {err}"
    );
}

#[test]
fn qwen_hillclimb_wave_q2_skinny_bf16_dispatch_and_zero_extra_vram() {
    let package = package_with_gemm_weights();
    let directory = kernels();
    let skinny_dir = Directory::new();
    skinny_gemm::write_mock_pack(&skinny_dir.0);

    let ctx_base = context();
    let base_exec = load_with(
        &ctx_base,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let ctx_skinny = context();
    let mut skinny_exec = load_with(
        &ctx_skinny,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            qwen_skinny_bf16: SkinnyBf16Mode::Auto,
            qwen_skinny_bf16_kernels: Some(skinny_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(skinny_exec.footprint, base_exec.footprint);

    let req = skinny_exec.acquire().unwrap();
    skinny_exec.initialize_fresh(req).unwrap();
    mock::clear_launches();
    let _ = skinny_exec
        .bench_step_generation(&[decode(req, 5)])
        .unwrap();
    let launches = mock::launches();
    assert!(
        launches
            .iter()
            .any(|l| l.name == "bf16_gemm_skinny_bf16_cuda"),
        "M=5 auto should dispatch scalar skinny kernel on narrow-N projections"
    );
    assert!(
        launches
            .iter()
            .any(|l| l.name == "bf16_gemm_tc_reg_bf16_cuda"),
        "M=5 auto should dispatch tc_reg kernel on wide-N projections"
    );
}

#[test]
fn qwen_hillclimb_wave_q3_int8_projections_gpu_quantize_and_replace() {
    let package = package_with_gemm_weights();
    let directory = kernels();
    let dense_quant_dir = marlin_dense_kernels_with_quantizer();
    let dense_legacy_dir = marlin_dense_kernels();

    // 1) Legacy 19-kernel pack falls back to host quantization cleanly.
    let ctx_legacy = context();
    mock::clear_launches();
    let legacy_exec = load_with(
        &ctx_legacy,
        &package,
        &directory,
        &ExecutorOptions {
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_legacy_dir.0.clone()),
            int8_projections: vec![Int8ProjectionFamily::GdnOut],
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        !mock::launches()
            .iter()
            .any(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS)
    );
    assert!(
        legacy_exec
            .tensors
            .contains_key("layers.0.linear_attn.out_proj.weight")
    );
    assert!(
        legacy_exec
            .tensors
            .contains_key("layers.0.linear_attn.out_proj.sm80_w8a16_q.marlin")
    );

    // 2) 20-kernel pack runs GPU BF16-to-int8 quantizer + --int8-projections-replace drops BF16!
    let ctx_gpu = context();
    mock::clear_launches();
    let mut gpu_exec = load_with(
        &ctx_gpu,
        &package,
        &directory,
        &ExecutorOptions {
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            marlin_dense_tiles: MarlinDenseTiles::Wide,
            int8_projections: vec![
                Int8ProjectionFamily::GdnOut,
                Int8ProjectionFamily::Shared,
                Int8ProjectionFamily::Hc,
            ],
            int8_projections_replace: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let load_launches = mock::launches();
    assert!(
        load_launches
            .iter()
            .any(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS),
        "20-entry marlin_dense pack must run GPU quantizer"
    );
    assert!(
        !gpu_exec
            .tensors
            .contains_key("layers.0.linear_attn.out_proj.weight"),
        "--int8-projections-replace must drop BF16 original"
    );
    assert!(
        gpu_exec
            .tensors
            .contains_key("layers.0.linear_attn.out_proj.sm80_w8a16_q.marlin")
    );
    assert!(
        gpu_exec.footprint.weights < legacy_exec.footprint.weights,
        "replacing BF16 projections must reduce weight VRAM"
    );

    // Verify wide Marlin tile dispatch at M=32 works without BF16 originals.
    let req = gpu_exec.acquire().unwrap();
    gpu_exec.initialize_fresh(req).unwrap();
    mock::clear_launches();
    let _ = gpu_exec.bench_step_prefill(&[decode(req, 32)]).unwrap();
    let step_launches = mock::launches();
    assert!(
        step_launches
            .iter()
            .any(|l| l.name.starts_with("marlin_dense_u8_m32_")),
        "M=32 with --int8-projections-replace must dispatch wide m32 Marlin dense tiles"
    );
}

#[test]
fn qwen_hillclimb_review_r2_regression_guards() {
    let package = head_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let router_fast_dir = router_cuda_fast_align_kernels();
    let fast_moe_dir = Directory::new();
    super::marlin_fast::write_mock_m32_pack(&fast_moe_dir.0, true);
    let dense_quant_dir = marlin_dense_kernels_with_quantizer();

    // Blocker 1: head_topk_check disables compact head_logits so full-head fallback never overruns.
    let ctx1 = context();
    let topk_exec = load_with(
        &ctx1,
        &package,
        &directory,
        &ExecutorOptions {
            final_head: true,
            head_topk_check: true,
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(512),
            qwen_prefill_last_logits: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(topk_exec.scratch.head_logits.len(), 512 * VOCAB_SIZE);

    // Blocker 2: slim scratch sizes moe_splitk_partials for every enabled consumer
    // (hc_combine_norm_partial, SmallGemm::Triton, and --gemm-triton-ops gdn).
    let ctx2 = context();
    let hc_slim = load_with(
        &ctx2,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            hc_kernels: HcKernels::FusedExact,
            gemm: GemmBackend::MockCublas,
            max_step_tokens: Some(512),
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(hc_slim.scratch.moe_splitk_partials.len() >= 512 * HC_STREAMS * 16);

    let ctx3 = context();
    let triton_small_slim = load_with(
        &ctx3,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            hc_kernels: HcKernels::FusedExact,
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Triton,
            max_step_tokens: Some(512),
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        triton_small_slim.scratch.moe_splitk_partials.len()
            >= MOE_SPLITS * MAX_FLAT_ROWS * 10 * HIDDEN_SIZE
    );

    // Major 2: --perf-step succeeds under --qwen-slim-scratch without overflowing router_ids_history.
    let ctx4 = context();
    let perf_exec = load_with(
        &ctx4,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(512),
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let perf_report = perf::run_perf_with_executor(
        perf_exec,
        512,
        1,
        perf::PerfInputs::Zero,
        0,
        1,
        crate::executor::e1::PhaseTiming::default(),
    )
    .unwrap();
    assert!(perf_report.routing.is_empty());

    // Major 3: --int8-projections shared conflicts with --small-gemm fused.
    let ctx5 = context();
    let err = load_with(
        &ctx5,
        &package,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            small_gemm: SmallGemm::Fused,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            int8_projections: vec![Int8ProjectionFamily::Shared],
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("--int8-projections shared conflicts with --small-gemm fused"),
        "unexpected error: {err}"
    );

    // Major 5: explicit M8 --marlin-moe-fast-config conflicts with switching block sizes.
    let ctx6 = context();
    let err = load_with(
        &ctx6,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_moe_dir.0.clone()),
            marlin_moe_fast_config: Some("marlin_nvfp4_fast_m8_k64_n128_t128_s3".to_owned()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            qwen_moe_block_size: QwenMoeBlockSize::Auto,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("--marlin-moe-fast-config cannot pin"),
        "unexpected error: {err}"
    );

    // Major 1: read_device_multi_row reads row > u8::MAX (e.g. row 300) cleanly for host fallback.
    let ctx7 = context();
    let mut head_exec = load_with(
        &ctx7,
        &package,
        &directory,
        &ExecutorOptions {
            final_head: true,
            head_multi: true,
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            max_step_tokens: Some(512),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let req7 = head_exec.acquire().unwrap();
    head_exec.initialize_fresh(req7).unwrap();
    let _ = head_exec
        .step_generation_prefill_timed(&[decode(req7, 301)])
        .unwrap();
    let last_row = head_exec.device_multi_rows(req7).unwrap().last();
    assert_eq!(last_row.first_row(), 300);
    let host_row = head_exec.read_device_multi_row(last_row).unwrap();
    assert_eq!(host_row.len(), HC_WIDTH);

    // Round-2 Blocker B2: slim scratch + MarlinHybrid budgets M=1 Triton MoE split-K partials.
    let ctx8 = context();
    let hybrid_slim = load_with(
        &ctx8,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::MarlinHybrid,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_fast_dir.0.clone()),
            gemm: GemmBackend::MockCublas,
            max_step_tokens: Some(512),
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(hybrid_slim.scratch.moe_splitk_partials.len() >= MOE_SPLITS * 10 * HIDDEN_SIZE);

    // Round-2 Major M4: post-load footprint.weights under --int8-projections-replace reflects
    // exact resident weights (no transient replace peak overhead left behind).
    let gemm_pkg = package_with_gemm_weights();
    let ctx9 = context();
    let base_dense = load_with(
        &ctx9,
        &gemm_pkg,
        &directory,
        &ExecutorOptions {
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            marlin_dense_tiles: MarlinDenseTiles::Wide,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let ctx10 = context();
    let rep_dense = load_with(
        &ctx10,
        &gemm_pkg,
        &directory,
        &ExecutorOptions {
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            marlin_dense_tiles: MarlinDenseTiles::Wide,
            int8_projections: vec![Int8ProjectionFamily::GdnOut],
            int8_projections_replace: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let plan = int8_projection_plan(&[0], false, &[Int8ProjectionFamily::GdnOut], |_| true);
    let expected_savings =
        int8_projection_replaced_bf16_bytes(&plan) - int8_projection_resident_bytes(&plan);
    assert_eq!(
        base_dense.footprint.weights - rep_dense.footprint.weights,
        expected_savings
    );

    // VM131 hardware fix: `in_proj_ba` [96, 2560] is excluded from `GdnOut` (only 0.48 MB,
    // feeds GDN exp() decay, and pads to 128 -> 40 tiles < 74 SMs). Both `gdn_out` and `qsa`
    // shapes are multiples of 128 so zero padded scratch is allocated.
    assert!(int8_projection_shape("layers.0.linear_attn.in_proj_ba.weight").is_none());
    let gdn_qsa_plan = int8_projection_plan(
        &[0, 3],
        false,
        &[Int8ProjectionFamily::GdnOut, Int8ProjectionFamily::Qsa],
        |_| true,
    );
    assert!(
        gdn_qsa_plan
            .iter()
            .all(|(_, n, _)| marlin_dense::padded_n(*n) == *n),
        "gdn_out and qsa projections must require zero N padding"
    );
    assert!(rep_dense.scratch.int8_padded_output.is_none());
}

#[test]
fn gdn_cuda_hybrid_prefill_uses_chunk_wy_and_decode_uses_cuda_warp() {
    assert_eq!(
        GdnKernels::parse("cuda-hybrid").unwrap(),
        GdnKernels::CudaHybrid
    );
    assert!(GdnKernels::CudaHybrid.uses_gdn_cuda());
    assert!(GdnKernels::CudaWarp.uses_gdn_cuda());
    assert!(!GdnKernels::ChunkPrefill.uses_gdn_cuda());
    assert!(!GdnKernels::Legacy.uses_gdn_cuda());

    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let gdn_dir = gdn_cuda_kernels();

    let mut executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaHybrid,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    // Decode step: gdn_conv_prepare + SM80 CUDA gdn_recurrent_warp (same as CudaWarp).
    let batch = 4usize;
    let tokens = 5usize;
    let requests: Vec<_> = (0..batch).map(|_| executor.acquire().unwrap()).collect();
    let decodes: Vec<_> = requests
        .iter()
        .map(|request| decode(*request, tokens))
        .collect();
    mock::clear_launches();
    executor.step(&decodes).unwrap();
    let decode_launches = mock::launches();
    let conv = decode_launches
        .iter()
        .find(|launch| launch.name == "gdn_conv_prepare_kernel")
        .expect("cuda-hybrid decode must use gdn_conv_prepare");
    let rec = decode_launches
        .iter()
        .find(|launch| launch.name == "gdn_recurrent_warp")
        .expect("cuda-hybrid decode must use gdn_recurrent_warp");
    assert_eq!(rec.grid, [16, (batch * 48) as u32, 1]);
    assert_eq!(rec.block, [64, 1, 1]);
    for (rec_arg, conv_arg) in [(0, 15), (1, 16), (2, 8), (3, 9), (4, 10)] {
        assert_eq!(rec.arguments[rec_arg], conv.arguments[conv_arg]);
    }
    assert!(
        !decode_launches
            .iter()
            .any(|launch| launch.name == "gdn_recurrent_prepared_kernel")
    );
    assert!(
        !decode_launches
            .iter()
            .any(|launch| launch.name == "gdn_chunk_prefill_kernel")
    );
    for request in requests {
        executor.commit(request, 1).unwrap();
        executor.release(request).unwrap();
    }

    // Prefill step: token-parallel conv + gdn_unpack_qkv + WY Tensor-Core gdn_chunk_prefill.
    let prefill_tokens = 16usize;
    let req = executor.acquire().unwrap();
    mock::clear_launches();
    executor
        .bench_step_prefill(&[decode(req, prefill_tokens)])
        .unwrap();
    let prefill_launches = mock::launches();
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_conv_prefill_kernel"),
        "cuda-hybrid prefill must use gdn_conv_prefill"
    );
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_conv_final_state_kernel"),
        "cuda-hybrid prefill must use gdn_conv_final_state"
    );
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_unpack_qkv_kernel"),
        "cuda-hybrid prefill must use gdn_unpack_qkv"
    );
    assert!(
        prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_chunk_prefill_kernel"),
        "cuda-hybrid prefill must use WY Tensor-Core gdn_chunk_prefill"
    );
    assert!(
        !prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_prefill_warp"),
        "cuda-hybrid prefill must not run sequential gdn_prefill_warp"
    );
    assert!(
        !prefill_launches
            .iter()
            .any(|launch| launch.name == "gdn_prefill_prepare"),
        "cuda-hybrid prefill must not run gdn_prefill_prepare"
    );
    executor.commit(req, prefill_tokens - 1).unwrap();
    executor.release(req).unwrap();

    // Missing gdn_chunk_prefill must fail manifest validation for CudaHybrid.
    let no_chunk_dir = Directory::new();
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(directory.0.join("manifest.json")).unwrap())
            .unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|entry| entry["name"] != "gdn_chunk_prefill");
    for entry in std::fs::read_dir(&directory.0).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() != "manifest.json" {
            std::fs::copy(entry.path(), no_chunk_dir.0.join(entry.file_name())).unwrap();
        }
    }
    std::fs::write(
        no_chunk_dir.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let err = load_with(
        &ctx,
        &package,
        &no_chunk_dir,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaHybrid,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("cuda-hybrid must require gdn_chunk_prefill in layer0 kernels");
    assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");
}

#[test]
fn qwen_wave_q7b_m64_and_auto64_block_size_and_2048_chunk_sizing() {
    assert_eq!(
        QwenMoeBlockSize::parse("64").unwrap(),
        QwenMoeBlockSize::M64
    );
    assert_eq!(
        QwenMoeBlockSize::parse("m64").unwrap(),
        QwenMoeBlockSize::M64
    );
    assert_eq!(
        QwenMoeBlockSize::parse("auto64").unwrap(),
        QwenMoeBlockSize::Auto64
    );
    assert_eq!(QwenMoeBlockSize::Auto.max_block_size(), 32);
    assert_eq!(QwenMoeBlockSize::M64.max_block_size(), 64);
    assert_eq!(QwenMoeBlockSize::Auto64.max_block_size(), 64);
    // Auto stays capped at 32 for 100% backward compatibility.
    assert_eq!(QwenMoeBlockSize::Auto.select_for_batch(1536), 32);
    assert_eq!(QwenMoeBlockSize::Auto.select_for_batch(2048), 32);
    // M64 selects 8 below 256 and 64 at >= 256.
    assert_eq!(QwenMoeBlockSize::M64.select_for_batch(255), 8);
    assert_eq!(QwenMoeBlockSize::M64.select_for_batch(256), 64);
    assert_eq!(QwenMoeBlockSize::M64.select_for_batch(2048), 64);
    // Auto64: <256 -> 8, 256..512 -> 16, 512..1536 -> 32, >=1536 -> 64.
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(1), 8);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(255), 8);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(256), 16);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(511), 16);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(512), 32);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(1024), 32);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(1535), 32);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(1536), 64);
    assert_eq!(QwenMoeBlockSize::Auto64.select_for_batch(2048), 64);

    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let router_legacy9_dir = router_cuda_fast_align_kernels();
    let router_v11_dir = router_cuda_v11_kernels();
    let fast_m32_only_dir = Directory::new();
    super::marlin_fast::write_mock_m32_pack(&fast_m32_only_dir.0, true);
    let fast_m64_dir = Directory::new();
    super::marlin_fast::write_mock_m64_pack(&fast_m64_dir.0);

    // Pack missing m64 kernels must be rejected for M64 and Auto64.
    for policy in [QwenMoeBlockSize::M64, QwenMoeBlockSize::Auto64] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_m32_only_dir.0.clone()),
                router_cuda_kernels: Some(router_v11_dir.0.clone()),
                qwen_moe_block_size: policy,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("m64 policy must reject pack without m64 kernels");
        assert!(
            err.to_string().contains("requires m64 kernels"),
            "unexpected error for {policy:?}: {err}"
        );
    }

    // Set realistic SM80 register counts for m64 kernels on mock driver.
    for (name, regs) in super::marlin_fast::M64_KERNEL_NAMES
        .into_iter()
        .zip([174, 176, 168, 168])
    {
        mock::set_function_registers(name, regs);
    }

    // Legacy 9-entry router_cuda pack (no align64, MAX_TOKENS=1024) must be rejected for
    // M64/Auto64 and for max_step_tokens > 1024.
    for (block_policy, max_tokens) in [
        (QwenMoeBlockSize::M64, 512),
        (QwenMoeBlockSize::Auto64, 512),
        (QwenMoeBlockSize::Auto, 2048),
    ] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_m64_dir.0.clone()),
                router_cuda_kernels: Some(router_legacy9_dir.0.clone()),
                max_step_tokens: Some(max_tokens),
                qwen_moe_block_size: block_policy,
                qwen_slim_scratch: true,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("legacy 9-entry router_cuda must be rejected for align64 or >1024 tokens");
        assert!(
            err.to_string().contains("11-kernel router_cuda pack"),
            "unexpected error for ({block_policy:?}, {max_tokens}): {err}"
        );
    }

    // Auto64 + m32_n256 + max_step_tokens=2048 budgets c_tmp for block_size=64 and
    // dispatches align64 + m64_n256 cleanly.
    let executor = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_m64_dir.0.clone()),
            router_cuda_kernels: Some(router_v11_dir.0.clone()),
            max_step_tokens: Some(2048),
            qwen_moe_block_size: QwenMoeBlockSize::Auto64,
            qwen_moe_m32_n256: true,
            qwen_fast_moe_align: true,
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(executor.max_step_tokens(), 2048);
    let marlin = executor.marlin.as_ref().expect("marlin backend");
    assert_eq!(marlin.c_tmp_buffer().len(), 74 * 4 * 64 * 256);
    assert!(
        executor.footprint.step_scratch >= marlin::MarlinBackend::device_bytes(74, 2048, 64),
        "step_scratch must include full M64 c_tmp and 2048 gate_up bytes"
    );
    assert!(
        executor.scratch.sorted_expert_pairs.len() >= marlin::max_tokens_padded_for_block(2048, 64)
    );
    assert!(executor.scratch.expert_block_ids.len() >= marlin::max_m_blocks_for_block(2048, 64));

    mock::clear_launches();
    executor
        .launch_marlin_experts(marlin, 0, 2048, &executor.scratch.mlp_input, false)
        .unwrap();
    let launches = mock::launches();
    let align64 = launches
        .iter()
        .find(|l| l.name == router_cuda::ALIGN_FAST_64_KERNEL)
        .expect("Auto64 at M=2048 must launch marlin_moe_align64_fast_e512_k10");
    assert_eq!(align64.grid, [1, 1, 1]);
    assert_eq!(align64.block, [1024, 1, 1]);
    assert_eq!(align64.arguments[4], 2048);
    let m64_gemm = launches
        .iter()
        .find(|l| l.name == "marlin_nvfp4_fast_m64_k64_n256_t256_s3")
        .expect("Auto64 + m32_n256 at M=2048 must launch m64_n256");
    assert_eq!(m64_gemm.grid, [74, 1, 1]);
    assert_eq!(m64_gemm.block, [256, 1, 1]);
    assert_eq!(m64_gemm.shared_memory_bytes, 62_464);

    // Without --qwen-moe-m32-n256, M64 dispatches the N=128 kernel.
    let exec_n128 = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_m64_dir.0.clone()),
            router_cuda_kernels: Some(router_v11_dir.0.clone()),
            max_step_tokens: Some(2048),
            qwen_moe_block_size: QwenMoeBlockSize::M64,
            qwen_fast_moe_align: true,
            qwen_slim_scratch: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let marlin_n128 = exec_n128.marlin.as_ref().expect("marlin backend");
    mock::clear_launches();
    exec_n128
        .launch_marlin_gemm(
            marlin_n128,
            &exec_n128.scratch.mlp_input,
            exec_n128.tensor("layers.0.mlp.experts.w13_weight").unwrap(),
            marlin_n128.gate_up_buffer().unwrap(),
            exec_n128
                .tensor("layers.0.mlp.experts.w13_weight_scale")
                .unwrap(),
            exec_n128
                .tensor("layers.0.mlp.experts.w13_weight_scale_2")
                .unwrap(),
            &exec_n128.scratch.router_weights,
            10,
            0,
            2048,
            1280,
            2560,
            64,
            false,
        )
        .unwrap();
    let launches_n128 = mock::launches();
    assert_eq!(launches_n128.len(), 1);
    assert_eq!(
        launches_n128[0].name,
        "marlin_nvfp4_fast_m64_k64_n128_t128_s3"
    );
}

#[test]
fn qwen_wave_q15_chunk4096_vram_compat_and_mock_prefill() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let router_2048_dir = router_cuda_v11_kernels();
    let router_4096_dir = router_cuda_v11_4096_kernels();
    let fast_swiglu_dir = Directory::new();
    super::marlin_fast::write_mock_qwen_swiglu_pack(&fast_swiglu_dir.0);
    let gdn_cuda_dir = gdn_cuda_kernels();
    let gdn_chunk_dir = Directory::new();
    super::gdn_chunk_cuda::write_mock_pack(&gdn_chunk_dir.0);
    let hc_cuda_dir = Directory::new();
    super::hc_cuda::write_mock_pack(&hc_cuda_dir.0);
    for (name, regs) in super::marlin_fast::M64_KERNEL_NAMES
        .into_iter()
        .zip([174, 176, 168, 168])
    {
        mock::set_function_registers(name, regs);
    }

    // 1. 0 B VRAM delta at default (None vs Some(80)) and identical VRAM at 2048
    //    between legacy MAX_TOKENS=2048 and new MAX_TOKENS=4096 router_cuda packs.
    let base_80_none = load_with(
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
    let base_80_some = load_with(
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
    assert_eq!(base_80_none.footprint, base_80_some.footprint);

    let load_2048_with = |router_dir: &PathBuf| {
        load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_swiglu_dir.0.clone()),
                router_cuda_kernels: Some(router_dir.clone()),
                max_step_tokens: Some(2048),
                qwen_moe_block_size: QwenMoeBlockSize::Auto64,
                qwen_moe_m32_n256: true,
                qwen_fast_moe_align: true,
                qwen_slim_scratch: true,
                pipeline_payload: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap()
    };
    let exec_2048_legacy = load_2048_with(&router_2048_dir.0);
    let exec_2048_v4096 = load_2048_with(&router_4096_dir.0);
    assert_eq!(exec_2048_legacy.footprint, exec_2048_v4096.footprint);

    // 2. Clean manifest rejection when max_step_tokens > 2048 uses a MAX_TOKENS=2048 pack.
    for flat in [2049usize, 3072, 4096] {
        let err = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_swiglu_dir.0.clone()),
                router_cuda_kernels: Some(router_2048_dir.0.clone()),
                max_step_tokens: Some(flat),
                qwen_moe_block_size: QwenMoeBlockSize::Auto64,
                qwen_slim_scratch: true,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("MAX_TOKENS=2048 pack must be rejected when max_step_tokens > 2048");
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("MAX_TOKENS=4096")),
            "unexpected error for flat={flat}: {err}"
        );
    }

    // 3. Exact scratch VRAM accounting + full mock prefill execution at 3072 and 4096 rows
    //    with router_cuda MAX_TOKENS=4096, gdn_chunk_cuda, hc_cuda, and fused SwiGLU.
    for (rows, block_policy, expected_align, expected_gemm, fused_swiglu) in [
        (
            3072usize,
            QwenMoeBlockSize::Auto,
            router_cuda::ALIGN_FAST_32_KERNEL,
            "marlin_nvfp4_fast_m32_k64_n256_t128_s3",
            false,
        ),
        (
            4096usize,
            QwenMoeBlockSize::Auto64,
            router_cuda::ALIGN_FAST_64_KERNEL,
            "marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu",
            true,
        ),
    ] {
        let mut exec = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_swiglu_dir.0.clone()),
                moe_zero_copy_overlap: true,
                router_cuda_kernels: Some(router_4096_dir.0.clone()),
                hc_kernels: HcKernels::FusedExact,
                qwen_hc_cuda: QwenHcCudaMode::Bf16,
                qwen_hc_cuda_kernels: Some(hc_cuda_dir.0.clone()),
                gdn_kernels: GdnKernels::CudaChunk,
                gdn_cuda_kernels: Some(gdn_cuda_dir.0.clone()),
                gdn_chunk_cuda_kernels: Some(gdn_chunk_dir.0.clone()),
                max_step_tokens: Some(rows),
                qwen_moe_block_size: block_policy,
                qwen_moe_m32_n256: true,
                qwen_moe_fused_swiglu: fused_swiglu,
                qwen_fast_moe_align: true,
                qwen_slim_scratch: true,
                pipeline_payload: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert_eq!(exec.max_step_tokens(), rows);
        let max_block = block_policy.max_block_size();
        let expected_scratch =
            Scratch::device_bytes(ScratchConfig {
                layers: 1,
                final_head: false,
                head_vocab_rows: VOCAB_SIZE,
                diagnostics: false,
                fused_gdn: true,
                gdn_chunk_cuda: true,
                small_gemm_fused: false,
                flat: rows,
                decode_slot_stride: MAX_TOKENS,
                max_decode_flat: MAX_STEP_TOKENS,
                slim: true,
                splitk_partials_elems: (rows * HC_STREAMS * 16)
                    .max(32 * GEMV_MAX_M as usize * HIDDEN_SIZE),
                prefill_last_logits_compact: false,
                int8_padded_rows: 0,
                peer_staging: false,
            }) + marlin::MarlinBackend::device_bytes_for(74, rows, max_block, fused_swiglu)
                + hc_cuda::HcCudaBackend::device_bytes();
        assert_eq!(
            exec.footprint.step_scratch, expected_scratch,
            "exact step_scratch accounting at rows={rows}"
        );
        assert!(
            exec.scratch.sorted_expert_pairs.len()
                >= marlin::max_tokens_padded_for_block(rows, max_block as usize)
        );
        assert!(
            exec.scratch.expert_block_ids.len()
                >= marlin::max_m_blocks_for_block(rows, max_block as usize)
        );

        let slot = exec.acquire().unwrap();
        exec.initialize_fresh(slot).unwrap();
        mock::clear_launches();
        let (_out, _timing) = exec
            .step_generation_prefill_timed(&[decode(slot, rows)])
            .unwrap();
        let launches = mock::launches();
        let hc_norm = launches
            .iter()
            .find(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .expect("hc_combine_norm_cuda must launch");
        assert_eq!(hc_norm.grid, [rows as u32, 4, 1]);
        let wy_prep = launches
            .iter()
            .find(|l| l.name == gdn_chunk_cuda::WY_PREP_KERNEL)
            .expect("gdn_chunk64_wy_prep_cuda must launch");
        assert_eq!(wy_prep.grid, [(rows as u32).div_ceil(64), 48, 1]);
        assert!(
            launches
                .iter()
                .any(|l| l.name == gdn_chunk_cuda::STATE_SCAN_KERNEL)
        );
        let router = launches
            .iter()
            .find(|l| l.name == "router_top10_cuda")
            .expect("router_top10_cuda must launch");
        assert_eq!(router.grid, [(rows as u32).div_ceil(4), 1, 1]);
        let align = launches
            .iter()
            .find(|l| l.name == expected_align)
            .unwrap_or_else(|| panic!("expected {expected_align} at rows={rows}"));
        assert_eq!(align.grid, [1, 1, 1]);
        assert_eq!(align.block, [1024, 1, 1]);
        assert_eq!(align.arguments[4], rows as u64);
        assert!(
            launches.iter().any(|l| l.name == expected_gemm),
            "expected {expected_gemm} at rows={rows}"
        );
        exec.commit(slot, rows - 1).unwrap();
        exec.release(slot).unwrap();
    }
}

#[test]
fn qwen_moe_fused_swiglu_repacks_interleaved_reclaims_vram_and_skips_silu() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let legacy_fast_dir = Directory::new();
    super::marlin_fast::write_mock_m64_pack(&legacy_fast_dir.0);
    let fast_q13_dir = Directory::new();
    super::marlin_fast::write_mock_qwen_swiglu_pack(&fast_q13_dir.0);
    let router_v11_dir = router_cuda_v11_kernels();
    for (name, regs) in super::marlin_fast::M64_KERNEL_NAMES
        .into_iter()
        .zip([174, 176, 168, 168])
    {
        mock::set_function_registers(name, regs);
    }

    // Reject invalid flag combinations cleanly.
    for (bad_opts, expected) in [
        (
            ExecutorOptions {
                moe_backend: MoeBackend::Triton,
                qwen_moe_fused_swiglu: true,
                ..ExecutorOptions::default()
            },
            "--moe-backend marlin",
        ),
        (
            ExecutorOptions {
                moe_backend: MoeBackend::MarlinHybrid,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_q13_dir.0.clone()),
                qwen_moe_fused_swiglu: true,
                ..ExecutorOptions::default()
            },
            "--moe-backend marlin",
        ),
        (
            ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: false,
                qwen_moe_fused_swiglu: true,
                ..ExecutorOptions::default()
            },
            "--marlin-moe-fast",
        ),
        (
            ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(fast_q13_dir.0.clone()),
                marlin_moe_fast_config: Some("marlin_nvfp4_fast_m8_k64_n128_t128_s3".to_owned()),
                qwen_moe_fused_swiglu: true,
                ..ExecutorOptions::default()
            },
            "--marlin-moe-fast-config auto",
        ),
        (
            ExecutorOptions {
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                marlin_moe_fast: true,
                marlin_moe_fast_kernels: Some(legacy_fast_dir.0.clone()),
                qwen_moe_fused_swiglu: true,
                ..ExecutorOptions::default()
            },
            "interleaved repack",
        ),
    ] {
        let err = load_with(&ctx, &package, &directory, &bad_opts)
            .err()
            .expect("invalid qwen_moe_fused_swiglu config must fail");
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(expected)),
            "expected {expected:?}, got {err}"
        );
    }

    // Load baseline (OFF) at max_step_tokens=2048 to verify exact 50 MiB VRAM delta.
    let base_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_q13_dir.0.clone()),
            router_cuda_kernels: Some(router_v11_dir.0.clone()),
            max_step_tokens: Some(2048),
            qwen_moe_block_size: QwenMoeBlockSize::Auto64,
            qwen_moe_m32_n256: true,
            qwen_fast_moe_align: true,
            qwen_slim_scratch: true,
            qwen_moe_fused_swiglu: false,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        base_exec
            .marlin
            .as_ref()
            .unwrap()
            .gate_up_buffer()
            .is_some()
    );

    // Load fused (ON): W13 repacks interleaved, W2 stays standard, gate_up_buffer is None (-50 MiB).
    mock::clear_launches();
    let fused_exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_q13_dir.0.clone()),
            router_cuda_kernels: Some(router_v11_dir.0.clone()),
            max_step_tokens: Some(2048),
            qwen_moe_block_size: QwenMoeBlockSize::Auto64,
            qwen_moe_m32_n256: true,
            qwen_fast_moe_align: true,
            qwen_slim_scratch: true,
            qwen_moe_fused_swiglu: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let load_launches = mock::launches();
    let load_names: Vec<&str> = load_launches.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(
        load_names,
        [
            "marlin_zero_i32",
            "marlin_zero_i32",
            "marlin_repack_nvfp4_interleaved",
            "marlin_zero_i32",
            "marlin_nvfp4_scale_reduce",
            "marlin_nvfp4_process_scales_interleaved",
            "marlin_nvfp4_process_global_scales",
            "marlin_repack_nvfp4",
            "marlin_zero_i32",
            "marlin_nvfp4_scale_reduce",
            "marlin_nvfp4_process_scales",
            "marlin_nvfp4_process_global_scales",
        ]
    );
    let marlin = fused_exec.marlin.as_ref().unwrap();
    assert!(marlin.gate_up_buffer().is_none());
    assert_eq!(
        base_exec.footprint.step_scratch - fused_exec.footprint.step_scratch,
        50 * 1024 * 1024
    );

    // Step dispatch across M=1 (m8), M=256 (m16), M=512 (m32), M=2048 (m64):
    // W13 uses _swiglu writing directly into expert_act with a_scales == 0 and use_fp32_reduce == 1,
    // silu_and_mul_kernel is completely skipped, and W2 runs non-swiglu reading expert_act.
    for (batch, expected_w13, expected_w2) in [
        (
            1u32,
            "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu",
            "marlin_nvfp4_fast_m8_k64_n256_t128_s3",
        ),
        (
            256u32,
            "marlin_nvfp4_fast_m16_k64_n128_t128_s3_swiglu",
            "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
        ),
        (
            512u32,
            "marlin_nvfp4_fast_m32_k64_n256_t128_s3_swiglu",
            "marlin_nvfp4_fast_m32_k64_n256_t128_s3",
        ),
        (
            2048u32,
            "marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu",
            "marlin_nvfp4_fast_m64_k64_n256_t256_s3",
        ),
    ] {
        mock::clear_launches();
        fused_exec
            .launch_marlin_experts(marlin, 0, batch, &fused_exec.scratch.mlp_input, false)
            .unwrap();
        let launches = mock::launches();
        assert!(
            launches.iter().all(|l| l.name != "silu_and_mul_kernel"),
            "batch={batch} must skip standalone silu_and_mul_kernel"
        );
        let gemms: Vec<_> = launches
            .iter()
            .filter(|l| l.name.starts_with("marlin_nvfp4_fast_"))
            .collect();
        assert_eq!(gemms.len(), 2, "batch={batch} must launch W13 + W2");
        assert_eq!(gemms[0].name, expected_w13);
        assert_eq!(
            gemms[0].arguments[2],
            fused_exec.scratch.expert_act.address()
        );
        assert_eq!(
            gemms[0].arguments[5], 0,
            "a_scales must be nullptr for uncapped SwiGLU"
        );
        assert_eq!(
            &gemms[0].arguments[13..18],
            &[10, 0, batch as u64, 1280, 2560]
        );
        assert_eq!(gemms[0].arguments[21], 1, "use_fp32_reduce must be 1");

        assert_eq!(gemms[1].name, expected_w2);
        assert_eq!(
            gemms[1].arguments[0],
            fused_exec.scratch.expert_act.address()
        );
        assert_eq!(
            &gemms[1].arguments[13..18],
            &[1, 1, batch as u64 * 10, 2560, 640]
        );
    }
}

#[test]
fn qwen_wave_q6a_int8_lm_head_quantize_prefill_offset_and_mtp_ordering() {
    use std::sync::Arc;

    assert_eq!(
        Int8ProjectionFamily::parse_list("lm_head").unwrap(),
        vec![Int8ProjectionFamily::LmHead]
    );
    assert!(
        Int8ProjectionFamily::parse_list("all")
            .unwrap()
            .contains(&Int8ProjectionFamily::LmHead)
    );
    assert_eq!(
        int8_projection_shape("lm_head.weight"),
        Some((Int8ProjectionFamily::LmHead, VOCAB_SIZE, HIDDEN_SIZE))
    );
    assert_eq!(
        marlin_dense::padded_n(VOCAB_SIZE),
        VOCAB_SIZE,
        "VOCAB_SIZE must require zero Marlin N padding"
    );

    // Build a head package whose `lm_head.weight` is a checkpoint-backed device tensor of full
    // `[VOCAB_SIZE, HIDDEN_SIZE]` shape (2 bytes on disk + zero_tail_bytes so no huge file).
    let weights_dir = Directory::new();
    let first_word = [0u8, 0u8];
    std::fs::write(weights_dir.0.join("lm_head.bin"), first_word).unwrap();
    let lm_head_bytes = (VOCAB_SIZE * HIDDEN_SIZE * 2) as u64;
    let zero_tail = lm_head_bytes - first_word.len() as u64;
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
        if spec.name == "lm_head.weight" {
            continue;
        }
        tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    let package = build_package(
        &tensors,
        &[
            "shape gdn_decode 47 1 16 4".to_owned(),
            format!(
                "device_tensor lm_head.weight bf16 {VOCAB_SIZE},{HIDDEN_SIZE} row-major 1 {zero_tail}"
            ),
            format!(
                "device_range lm_head.weight lm_head.bin 0 {} {}",
                first_word.len(),
                digest_hex(sha256(&first_word).as_bytes())
            ),
            "provenance lm_head.weight host-copy synthetic.source".to_owned(),
        ],
    );
    let directory = kernels();
    let dense_quant_dir = marlin_dense_kernels_with_quantizer();

    // --int8-projections lm_head conflicts with --gemm-triton-ops final.
    let ctx_conflict = context();
    let conflict_opts = ExecutorOptions {
        final_head: true,
        host_dir: Some(weights_dir.0.clone()),
        gemm: GemmBackend::MockCublas,
        gemm_triton_families: vec![GemmFamily::FinalHead],
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
        int8_projections: vec![Int8ProjectionFamily::LmHead],
        ..ExecutorOptions::default()
    };
    let (conflict_opts, _) = open_host_tensors(&package, &conflict_opts).unwrap();
    let err = load_with(&ctx_conflict, &package, &directory, &conflict_opts)
        .err()
        .expect("lm_head int8 must conflict with --gemm-triton-ops final");
    assert!(
        err.to_string().contains("conflicts with --gemm-triton-ops"),
        "{err}"
    );

    // 1) Immediate-drop standalone load: GPU quantizes lm_head, drops BF16 immediately,
    //    allocates zero padded scratch, and reduces footprint.weights by ~635 MB.
    let ctx_base = context();
    let base_opts = ExecutorOptions {
        final_head: true,
        host_dir: Some(weights_dir.0.clone()),
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        ..ExecutorOptions::default()
    };
    let (base_opts, _) = open_host_tensors(&package, &base_opts).unwrap();
    let base_exec = load_with(&ctx_base, &package, &directory, &base_opts).unwrap();

    let ctx_imm = context();
    let imm_opts = ExecutorOptions {
        int8_projections: vec![Int8ProjectionFamily::LmHead],
        int8_projections_replace: true,
        ..base_opts.clone()
    };
    mock::clear_launches();
    let imm_exec = load_with(&ctx_imm, &package, &directory, &imm_opts).unwrap();
    let quant_launch = mock::launches()
        .into_iter()
        .find(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS)
        .expect("lm_head must use GPU BF16-to-int8 quantizer");
    assert_eq!(quant_launch.grid, [VOCAB_SIZE as u32, 1, 1]);
    assert!(!imm_exec.tensors.contains_key("lm_head.weight"));
    assert!(imm_exec.tensors.contains_key("lm_head.sm80_w8a16_q.marlin"));
    assert!(
        imm_exec
            .tensors
            .contains_key("lm_head.sm80_w8a16_scale.marlin")
    );
    assert!(imm_exec.scratch.int8_padded_output.is_none());
    let expected_savings =
        VOCAB_SIZE * HIDDEN_SIZE * 2 - marlin_dense::repacked_bytes(VOCAB_SIZE, HIDDEN_SIZE);
    assert_eq!(
        base_exec.footprint.weights - imm_exec.footprint.weights,
        expected_savings
    );

    // 2) Deferred-drop load (MTP startup ordering): lm_head.weight BF16 stays resident until
    //    drafter extracts shared/pruned head, then drop_replaced_bf16_lm_head() frees it and
    //    matches immediate-drop resident footprint.
    let ctx_mtp = context();
    let mtp_opts = ExecutorOptions {
        int8_projections: vec![Int8ProjectionFamily::LmHead],
        int8_projections_replace: true,
        defer_replaced_lm_head_drop: true,
        qwen_prefill_last_logits: true,
        ..base_opts.clone()
    };
    let mut rank1 = load_with(&ctx_mtp, &package, &directory, &mtp_opts).unwrap();
    assert!(rank1.tensors.contains_key("lm_head.weight"));
    assert!(rank1.tensors.contains_key("lm_head.sm80_w8a16_q.marlin"));
    assert_eq!(
        rank1.footprint.weights - imm_exec.footprint.weights,
        VOCAB_SIZE * HIDDEN_SIZE * 2
    );
    // Shared BF16 drafter handle succeeds while retained.
    assert!(rank1.shared_lm_head().is_some());
    // Pruned W8A16 drafter quantization from rank1 succeeds while retained.
    let vocab = Arc::new(DraftVocab::new((0..40).map(|i| 10 + i).collect()).unwrap());
    let pruned = rank1.quantized_lm_head_pruned(&vocab).unwrap();
    assert_eq!(pruned.rows(), 128);
    // Drop BF16 original after drafter head extraction.
    assert!(rank1.drop_replaced_bf16_lm_head());
    assert!(!rank1.drop_replaced_bf16_lm_head());
    assert!(!rank1.tensors.contains_key("lm_head.weight"));
    assert_eq!(rank1.footprint.weights, imm_exec.footprint.weights);

    // 3) Execution after BF16 drop:
    //    - generation prefill with --qwen-prefill-last-logits dispatches Marlin dense at
    //      input offset `15 * HIDDEN_SIZE` (last row of M=16 chunk).
    let req = rank1.acquire().unwrap();
    rank1.initialize_fresh(req).unwrap();
    let expected_input_addr =
        rank1.scratch.head_sample.address() + (15 * HIDDEN_SIZE * size_of::<u16>()) as u64;
    let TensorBuffer::U8(marlin_q_buf) = rank1.tensor("lm_head.sm80_w8a16_q.marlin").unwrap()
    else {
        panic!("expected U8 repacked lm_head");
    };
    let marlin_q_addr = marlin_q_buf.address();
    mock::clear_launches();
    let _ = rank1
        .step_generation_prefill_timed(&[decode(req, 16)])
        .unwrap();
    let prefill_launches = mock::launches();
    let prefill_lm = prefill_launches
        .iter()
        .find(|l| l.name.starts_with("marlin_dense_u8_") && l.arguments[1] == marlin_q_addr)
        .expect("prefill_last_logits must dispatch lm_head through Marlin dense");
    assert_eq!(
        prefill_lm.arguments[0], expected_input_addr,
        "prefill_last_logits must offset Marlin dense input pointer to the last row"
    );
    assert_eq!(prefill_lm.arguments[9], 1);
    assert_eq!(prefill_lm.arguments[10], VOCAB_SIZE as u64);
    assert_eq!(prefill_lm.arguments[11], HIDDEN_SIZE as u64);
    rank1.commit(req, 15).unwrap();

    //    - decode step (M=2) dispatches full launch_lm_head through Marlin dense without BF16.
    mock::clear_launches();
    let _ = rank1.bench_step_generation(&[decode(req, 2)]).unwrap();
    let decode_launches = mock::launches();
    let decode_lm = decode_launches
        .iter()
        .find(|l| l.name.starts_with("marlin_dense_u8_") && l.arguments[1] == marlin_q_addr)
        .expect("decode must dispatch lm_head through Marlin dense");
    assert_eq!(decode_lm.arguments[0], rank1.scratch.head_sample.address());
    assert_eq!(decode_lm.arguments[9], 2);
    assert_eq!(decode_lm.arguments[10], VOCAB_SIZE as u64);
    assert_eq!(decode_lm.arguments[11], HIDDEN_SIZE as u64);
}

#[test]
fn qwen_hc_cuda_bf16_w8a16_and_fused_router_align() {
    let package = package_with_gemm_weights();
    let directory = kernels();
    let hc_dir = Directory::new();
    super::hc_cuda::write_mock_pack(&hc_dir.0);
    let marlin_dir = marlin_kernels();
    let dense_quant_dir = marlin_dense_kernels_with_quantizer();
    let router_legacy9_dir = router_cuda_fast_align_kernels();
    let router_v11_dir = router_cuda_v11_kernels();

    // 1) Validation checks for --qwen-hc-cuda and --qwen-fused-router-align.
    let ctx_err = context();
    let err = load_with(
        &ctx_err,
        &package,
        &directory,
        &ExecutorOptions {
            qwen_hc_cuda: QwenHcCudaMode::Bf16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("qwen_hc_cuda must require HcKernels::FusedExact");
    assert!(
        err.to_string().contains("--hc-kernels fused-exact"),
        "{err}"
    );

    for mode in [QwenHcCudaMode::Bf16, QwenHcCudaMode::W8a16] {
        let err = load_with(
            &ctx_err,
            &package,
            &directory,
            &ExecutorOptions {
                hc_kernels: HcKernels::FusedExact,
                qwen_hc_cuda: mode,
                qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
                w8a16_backend: W8a16Backend::Marlin,
                marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
                int8_projections: vec![Int8ProjectionFamily::Hc],
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("qwen_hc_cuda must conflict with --int8-projections hc");
        assert!(
            err.to_string()
                .contains("conflicts with --int8-projections hc"),
            "{err}"
        );
    }
    for invalid_max_m in [0usize, 17] {
        let err = load_with(
            &ctx_err,
            &package,
            &directory,
            &ExecutorOptions {
                hc_kernels: HcKernels::FusedExact,
                qwen_hc_cuda: QwenHcCudaMode::Bf16,
                qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
                qwen_hc_cuda_max_m: invalid_max_m,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("invalid qwen_hc_cuda_max_m must be rejected");
        assert!(err.to_string().contains("--qwen-hc-cuda-max-m"), "{err}");
    }

    let err = load_with(
        &ctx_err,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            qwen_fused_router_align: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("qwen_fused_router_align must require --moe-zero-copy-overlap");
    assert!(err.to_string().contains("--moe-zero-copy-overlap"), "{err}");

    let err = load_with(
        &ctx_err,
        &package,
        &directory,
        &ExecutorOptions {
            moe_zero_copy_overlap: true,
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            router_cuda_kernels: Some(router_legacy9_dir.0.clone()),
            qwen_fused_router_align: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("qwen_fused_router_align must reject legacy 9-entry router_cuda pack");
    assert!(
        err.to_string()
            .contains(router_cuda::FUSED_ROUTER_ALIGN8_KERNEL),
        "{err}"
    );

    // 2) Baseline vs QwenHcCudaMode::Bf16 footprint, M=5 decode launches, and M=32 prefill fallback.
    let ctx_base = context();
    let base_exec = load_with(
        &ctx_base,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let ctx_bf16 = context();
    let mut bf16_exec = load_with(
        &ctx_bf16,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            qwen_hc_cuda: QwenHcCudaMode::Bf16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert_eq!(bf16_exec.footprint.weights, base_exec.footprint.weights);
    assert_eq!(
        bf16_exec.footprint.step_scratch - base_exec.footprint.step_scratch,
        hc_cuda::HcCudaBackend::device_bytes(),
        "hc_cuda v3 must account for exact split-K partials + split_counters scratch"
    );

    let req = bf16_exec.acquire().unwrap();
    bf16_exec.initialize_fresh(req).unwrap();
    mock::clear_launches();
    let _ = bf16_exec.bench_step_generation(&[decode(req, 5)]).unwrap();
    let decode_bf16 = mock::launches();
    assert_eq!(
        decode_bf16
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    let down_launches: Vec<_> = decode_bf16
        .iter()
        .filter(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL)
        .collect();
    assert_eq!(down_launches.len(), 2);
    assert_eq!(down_launches[0].grid, [42, 4, 1]);
    assert_eq!(down_launches[0].block, [256, 1, 1]);
    let up_launches: Vec<_> = decode_bf16
        .iter()
        .filter(|l| l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
        .collect();
    assert_eq!(up_launches.len(), 2);
    assert_eq!(up_launches[0].grid, [320, 1, 1]);
    assert_eq!(up_launches[0].block, [128, 1, 1]);
    assert!(
        !decode_bf16.iter().any(|l| matches!(
            l.name.as_str(),
            "hc_combine_norm_kernel"
                | "hc_down_epilogue_kernel"
                | "hc_gated_mix_chunks_kernel"
                | "hc_down_w8a16_fused_cuda"
                | "hc_up_gated_mix_w8a16_cuda"
        )),
        "M=5 Bf16 decode must bypass Triton HC kernels and W8A16 kernels"
    );
    bf16_exec.commit(req, 4).unwrap();

    // Default threshold is M=16: M=16 stays on hc_cuda v3; M=17 (> 16) keeps hc_combine_norm_cuda
    // and falls back to cuBLASLt + Triton epilogue/mix.
    mock::clear_launches();
    let _ = bf16_exec
        .step_generation_prefill_timed(&[decode(req, 16)])
        .unwrap();
    let prefill_m16 = mock::launches();
    assert_eq!(
        prefill_m16
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        prefill_m16
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
            .count(),
        2
    );
    bf16_exec.commit(req, 15).unwrap();

    mock::clear_launches();
    let _ = bf16_exec
        .step_generation_prefill_timed(&[decode(req, 17)])
        .unwrap();
    let prefill_bf16 = mock::launches();
    assert_eq!(
        prefill_bf16
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert!(
        !prefill_bf16
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL),
        "M=17 prefill (> default max_m=16) must fall back to BF16 cuBLASLt HC GEMMs"
    );
    assert_eq!(
        prefill_bf16
            .iter()
            .filter(|l| l.name == "hc_down_epilogue_kernel")
            .count(),
        2
    );
    assert_eq!(
        prefill_bf16
            .iter()
            .filter(|l| l.name == "hc_gated_mix_chunks_kernel")
            .count(),
        2
    );
    bf16_exec.commit(req, 16).unwrap();

    // Custom --qwen-hc-cuda-max-m 12 enables fused HC kernels at M=12 and falls back at M=13.
    let ctx_m12 = context();
    let mut m12_exec = load_with(
        &ctx_m12,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            qwen_hc_cuda: QwenHcCudaMode::Bf16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            qwen_hc_cuda_max_m: 12,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let req_m12 = m12_exec.acquire().unwrap();
    m12_exec.initialize_fresh(req_m12).unwrap();
    mock::clear_launches();
    let _ = m12_exec
        .step_generation_prefill_timed(&[decode(req_m12, 12)])
        .unwrap();
    let launches_m12 = mock::launches();
    assert_eq!(
        launches_m12
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        launches_m12
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
            .count(),
        2
    );
    m12_exec.commit(req_m12, 11).unwrap();
    mock::clear_launches();
    let _ = m12_exec
        .step_generation_prefill_timed(&[decode(req_m12, 13)])
        .unwrap();
    let launches_m13 = mock::launches();
    assert_eq!(
        launches_m13
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert!(
        !launches_m13
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
    );
    m12_exec.commit(req_m12, 12).unwrap();

    // 3) QwenHcCudaMode::W8a16: GPU quantization via marlin_dense::QUANTIZE_BF16_ROWS,
    //    exact row-major weight footprint accounting, M=5 W8A16 launches, M=32 BF16 fallback.
    let ctx_w8_base = context();
    let w8_base = load_with(
        &ctx_w8_base,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();

    let ctx_w8 = context();
    mock::clear_launches();
    mock::clear_calls();
    let mut w8_exec = load_with(
        &ctx_w8,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let w8_load_launches = mock::launches();
    assert_eq!(
        w8_load_launches
            .iter()
            .filter(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS)
            .count(),
        4,
        "1-layer W8A16 HC load must GPU-quantize 4 HC weights (attn/mlp down + up)"
    );
    assert!(
        !mock::calls().contains(&mock::Operation::CopyDeviceToHost),
        "GPU HC quantization must perform zero host round-trips"
    );
    // Row-major W8A16 bytes for 1 layer: 2 * (336 * (10240 + 4) + 10240 * (320 + 4)).
    let expected_hc_w8_bytes = 2 * (336 * (HC_WIDTH + 4) + HC_WIDTH * (320 + 4));
    assert_eq!(
        w8_exec.footprint.weights - w8_base.footprint.weights,
        expected_hc_w8_bytes
    );
    assert_eq!(
        w8_exec.footprint.step_scratch - w8_base.footprint.step_scratch,
        hc_cuda::HcCudaBackend::device_bytes()
    );
    // Original BF16 weights stay resident alongside `.hc_w8a16_q` and `.hc_w8a16_scale`.
    for stem in [
        "layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
        "layers.0.attn_hyper_connection.input_mix_weight_up",
        "layers.0.mlp_hyper_connection.input_mix_weight_down_block_inject",
        "layers.0.mlp_hyper_connection.input_mix_weight_up",
    ] {
        assert!(w8_exec.tensors.contains_key(&format!("{stem}.weight")));
        assert!(matches!(
            w8_exec.tensors.get(&format!("{stem}.hc_w8a16_q")),
            Some(TensorBuffer::I8(_))
        ));
        assert!(matches!(
            w8_exec.tensors.get(&format!("{stem}.hc_w8a16_scale")),
            Some(TensorBuffer::F32(_))
        ));
    }

    let req_w8 = w8_exec.acquire().unwrap();
    w8_exec.initialize_fresh(req_w8).unwrap();
    mock::clear_launches();
    let _ = w8_exec.bench_step_generation(&[decode(req_w8, 5)]).unwrap();
    let decode_w8 = mock::launches();
    assert_eq!(
        decode_w8
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        decode_w8
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_W8A16_FUSED_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        decode_w8
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL)
            .count(),
        2
    );
    assert!(
        !decode_w8
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
    );
    w8_exec.commit(req_w8, 4).unwrap();

    // Prefill M=32 under W8A16 still keeps hc_combine_norm_cuda and falls back to BF16 cuBLASLt.
    mock::clear_launches();
    let _ = w8_exec
        .step_generation_prefill_timed(&[decode(req_w8, 32)])
        .unwrap();
    let prefill_w8 = mock::launches();
    assert_eq!(
        prefill_w8
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert!(
        !prefill_w8
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_W8A16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL)
    );
    assert_eq!(
        prefill_w8
            .iter()
            .filter(|l| l.name == "hc_down_epilogue_kernel")
            .count(),
        2
    );
    w8_exec.commit(req_w8, 31).unwrap();

    // CPU fallback quantization (no marlin_dense backend) + sibling hc_cuda auto-discovery.
    let sibling_parent = Directory::new();
    let sibling_kernels = sibling_parent.0.join("triton");
    std::fs::create_dir_all(&sibling_kernels).unwrap();
    for entry in std::fs::read_dir(&directory.0).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), sibling_kernels.join(entry.file_name())).unwrap();
    }
    super::hc_cuda::write_mock_pack(&sibling_parent.0.join("hc_cuda"));
    let ctx_cpu_w8 = context();
    mock::clear_launches();
    let cpu_w8_exec = load_with(
        &ctx_cpu_w8,
        &package,
        &Directory(sibling_kernels),
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(
        !mock::launches()
            .iter()
            .any(|l| l.name == marlin_dense::QUANTIZE_BF16_ROWS),
        "without marlin_dense, W8A16 HC must use CPU quantize_w8a16_rows fallback"
    );
    assert!(
        cpu_w8_exec
            .tensors
            .contains_key("layers.0.attn_hyper_connection.input_mix_weight_up.hc_w8a16_q")
    );
    assert_eq!(
        cpu_w8_exec.footprint.weights - base_exec.footprint.weights,
        expected_hc_w8_bytes
    );

    // 3b) Wave Q26-up (--qwen-hc-up-repacked):
    //     - Rejected when --qwen-hc-cuda is off or bf16.
    //     - Legacy 5-entry pack loads with flag OFF, rejects flag ON.
    //     - 7-entry pack with flag ON repacks hc_up at load time with 0 B steady-state VRAM delta,
    //       dispatches hc_up_gated_mix_w8a16_repacked_cuda on M<=max_m decode, leaves flag OFF on
    //       legacy hc_up_gated_mix_w8a16_cuda, and preserves BF16 cuBLASLt prefill fallback for M>16.
    for mode in [QwenHcCudaMode::Off, QwenHcCudaMode::Bf16] {
        let err = load_with(
            &ctx_err,
            &package,
            &directory,
            &ExecutorOptions {
                hc_kernels: HcKernels::FusedExact,
                qwen_hc_cuda: mode,
                qwen_hc_cuda_kernels: mode.is_enabled().then(|| hc_dir.0.clone()),
                qwen_hc_up_repacked: true,
                ..ExecutorOptions::default()
            },
        )
        .err()
        .expect("qwen_hc_up_repacked must require --qwen-hc-cuda w8a16");
        assert!(err.to_string().contains("--qwen-hc-cuda w8a16"), "{err}");
    }

    let hc_legacy5_dir = Directory::new();
    super::hc_cuda::write_mock_pack_legacy5(&hc_legacy5_dir.0);
    let err = load_with(
        &ctx_err,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            qwen_hc_cuda_kernels: Some(hc_legacy5_dir.0.clone()),
            qwen_hc_up_repacked: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("qwen_hc_up_repacked must reject legacy 5-entry hc_cuda pack");
    assert!(
        err.to_string().contains(hc_cuda::UP_REPACK_W8A16_KERNEL),
        "{err}"
    );

    let ctx_legacy5 = context();
    let mut legacy5_exec = load_with(
        &ctx_legacy5,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            qwen_hc_cuda_kernels: Some(hc_legacy5_dir.0.clone()),
            qwen_hc_up_repacked: false,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let req_legacy5 = legacy5_exec.acquire().unwrap();
    legacy5_exec.initialize_fresh(req_legacy5).unwrap();
    mock::clear_launches();
    let _ = legacy5_exec
        .bench_step_generation(&[decode(req_legacy5, 5)])
        .unwrap();
    assert_eq!(
        mock::launches()
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL)
            .count(),
        2
    );
    legacy5_exec.commit(req_legacy5, 4).unwrap();
    drop(legacy5_exec);
    drop(ctx_legacy5);

    // Compare steady-state resident VRAM and transient cumulative allocs between flag OFF and ON
    // on the identical 7-entry pack (`context()` resets mock counters before each load).
    let ctx_off = context();
    let exec_off = load_with(
        &ctx_off,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            qwen_hc_up_repacked: false,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let off_resident_bytes = mock::resident_bytes();
    let off_cumulative_allocs = mock::allocated_bytes();
    let off_footprint = exec_off.footprint.clone();
    drop(exec_off);
    drop(ctx_off);

    let ctx_repacked = context();
    mock::clear_launches();
    mock::clear_calls();
    let mut repacked_exec = load_with(
        &ctx_repacked,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gemm: GemmBackend::MockCublas,
            hc_kernels: HcKernels::FusedExact,
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
            qwen_hc_cuda: QwenHcCudaMode::W8a16,
            qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
            qwen_hc_up_repacked: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    let on_resident_bytes = mock::resident_bytes();
    let on_cumulative_allocs = mock::allocated_bytes();
    assert_eq!(
        on_resident_bytes, off_resident_bytes,
        "qwen_hc_up_repacked must add 0 B net steady-state VRAM"
    );
    assert_eq!(
        on_cumulative_allocs - off_cumulative_allocs,
        hc_cuda::HC_CUDA_UP_REPACK_ELEMENTS,
        "qwen_hc_up_repacked must reuse a single 3,276,800 B transient repack scratch across layers"
    );
    assert_eq!(repacked_exec.footprint.weights, off_footprint.weights);
    assert_eq!(
        repacked_exec.footprint.step_scratch,
        off_footprint.step_scratch
    );
    let repack_load_launches = mock::launches();
    assert_eq!(
        repack_load_launches
            .iter()
            .filter(|l| l.name == hc_cuda::UP_REPACK_W8A16_KERNEL)
            .count(),
        2,
        "1-layer W8A16 repacked load must repack 2 hc_up weights (attn + mlp)"
    );
    for repack_launch in repack_load_launches
        .iter()
        .filter(|l| l.name == hc_cuda::UP_REPACK_W8A16_KERNEL)
    {
        assert_eq!(repack_launch.grid, [320, 1, 1]);
        assert_eq!(repack_launch.block, [128, 1, 1]);
        assert_ne!(repack_launch.arguments[0], repack_launch.arguments[1]);
    }

    // M=5 decode dispatches hc_up_gated_mix_w8a16_repacked_cuda (never raw hc_up_gated_mix_w8a16_cuda).
    let req_rep = repacked_exec.acquire().unwrap();
    repacked_exec.initialize_fresh(req_rep).unwrap();
    mock::clear_launches();
    let _ = repacked_exec
        .bench_step_generation(&[decode(req_rep, 5)])
        .unwrap();
    let decode_rep = mock::launches();
    assert_eq!(
        decode_rep
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        decode_rep
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_W8A16_FUSED_KERNEL)
            .count(),
        2
    );
    assert_eq!(
        decode_rep
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL)
            .count(),
        2
    );
    assert!(
        !decode_rep
            .iter()
            .any(|l| l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL),
        "qwen_hc_up_repacked decode must dispatch repacked kernel exclusively"
    );
    repacked_exec.commit(req_rep, 4).unwrap();

    // Prefill M=32 (> max_m=16) keeps hc_combine_norm_cuda and falls back to untouched BF16 cuBLASLt
    // reading original BF16 input_mix_weight_up.weight (never the repacked .hc_w8a16_q tensor).
    assert!(
        repacked_exec
            .tensors
            .contains_key("layers.0.attn_hyper_connection.input_mix_weight_up.weight")
    );
    assert!(
        repacked_exec
            .tensors
            .contains_key("layers.0.mlp_hyper_connection.input_mix_weight_up.weight")
    );
    mock::clear_launches();
    let _ = repacked_exec
        .step_generation_prefill_timed(&[decode(req_rep, 32)])
        .unwrap();
    let prefill_rep = mock::launches();
    assert_eq!(
        prefill_rep
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        2
    );
    assert!(
        !prefill_rep
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_W8A16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL),
        "M=32 prefill under qwen_hc_up_repacked must fall back to BF16 cuBLASLt"
    );
    assert_eq!(
        prefill_rep
            .iter()
            .filter(|l| l.name == "hc_down_epilogue_kernel")
            .count(),
        2
    );
    assert_eq!(
        prefill_rep
            .iter()
            .filter(|l| l.name == "hc_gated_mix_chunks_kernel")
            .count(),
        2
    );
    repacked_exec.commit(req_rep, 31).unwrap();

    // 4) --qwen-fused-router-align: M=5 launches router_top10_align8_fused_e512_k10 (skipping
    //    separate router_top10_cuda + marlin_moe_align8), M=32 falls back to unfused path.
    for (small_gemm, expected_stride) in [
        (SmallGemm::Fused, FUSED_MLP_N as u64),
        (SmallGemm::Cublas, 512u64),
    ] {
        let ctx_fused = context();
        let mut fused_exec = load_with(
            &ctx_fused,
            &package,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                gemm: GemmBackend::MockCublas,
                small_gemm,
                moe_backend: MoeBackend::Marlin,
                marlin_kernels: Some(marlin_dir.0.clone()),
                moe_zero_copy_overlap: true,
                router_cuda_kernels: Some(router_v11_dir.0.clone()),
                qwen_fused_router_align: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let req_f = fused_exec.acquire().unwrap();
        fused_exec.initialize_fresh(req_f).unwrap();

        mock::clear_launches();
        let _ = fused_exec
            .bench_step_generation(&[decode(req_f, 5)])
            .unwrap();
        let launches_m5 = mock::launches();
        let fused_launch = launches_m5
            .iter()
            .find(|l| l.name == router_cuda::FUSED_ROUTER_ALIGN8_KERNEL)
            .expect("M=5 must launch router_top10_align8_fused_e512_k10");
        let expected_logits_addr = if small_gemm == SmallGemm::Fused {
            fused_exec.scratch.small_gemm_fused.address()
        } else {
            fused_exec.scratch.router_logits[0].address()
        };
        assert_eq!(fused_launch.arguments[0], expected_logits_addr);
        assert_eq!(fused_launch.arguments[6], expected_stride);
        assert_eq!(fused_launch.arguments[7], 5);
        assert_eq!(fused_launch.arguments[8], marlin::MAX_TOKENS_PADDED as u64);
        assert_eq!(fused_launch.arguments[9], marlin::MAX_M_BLOCKS as u64);
        assert!(
            !launches_m5
                .iter()
                .any(|l| l.name == "router_top10_cuda" || l.name == "marlin_moe_align8"),
            "fused router+align8 must skip separate router_top10_cuda and marlin_moe_align8"
        );
        fused_exec.commit(req_f, 4).unwrap();

        mock::clear_launches();
        let _ = fused_exec
            .step_generation_prefill_timed(&[decode(req_f, 32)])
            .unwrap();
        let launches_m32 = mock::launches();
        assert!(
            !launches_m32
                .iter()
                .any(|l| l.name == router_cuda::FUSED_ROUTER_ALIGN8_KERNEL),
            "M=32 (> 16) must not launch fused decode router+align8"
        );
        assert!(
            launches_m32.iter().any(|l| l.name == "router_top10_cuda"),
            "M=32 must fall back to router_top10_cuda"
        );
        assert!(
            launches_m32.iter().any(|l| l.name == "marlin_moe_align8"),
            "M=32 must fall back to marlin_moe_align8"
        );
        fused_exec.commit(req_f, 31).unwrap();
    }
}

#[test]
fn gdn_chunk_cuda_dispatch_scratch_and_mtp_drafter_hc_v2_and_lm_head_footprint() {
    assert_eq!(
        GdnKernels::parse("cuda-chunk").unwrap(),
        GdnKernels::CudaChunk
    );
    assert!(GdnKernels::CudaChunk.uses_gdn_cuda());

    let package = tiny_package();
    let directory = kernels();
    let gdn_dir = gdn_cuda_kernels();
    let gdn_chunk_dir = Directory::new();
    super::gdn_chunk_cuda::write_mock_pack(&gdn_chunk_dir.0);
    let hc_dir = Directory::new();
    super::hc_cuda::write_mock_pack(&hc_dir.0);

    // 1) --gdn-chunk-cuda-kernels rejected when --gdn-kernels != cuda-chunk.
    let ctx_err = context();
    let err = load_with(
        &ctx_err,
        &package,
        &directory,
        &ExecutorOptions {
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            gdn_chunk_cuda_kernels: Some(gdn_chunk_dir.0.clone()),
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("gdn_chunk_cuda_kernels must require GdnKernels::CudaChunk");
    assert!(
        err.to_string().contains("--gdn-kernels cuda-chunk"),
        "{err}"
    );

    // 2) Exact scratch accounting: 0 B extra for CudaWarp, exact workspace for CudaChunk.
    let ctx_warp = context();
    let warp_exec = load_with(
        &ctx_warp,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gdn_kernels: GdnKernels::CudaWarp,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            max_step_tokens: Some(128),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(warp_exec.scratch.gdn_chunk_w.is_none());
    assert!(warp_exec.scratch.gdn_chunk_u.is_none());
    assert!(warp_exec.scratch.gdn_chunk_g_cum.is_none());

    let ctx_chunk = context();
    let mut chunk_exec = load_with(
        &ctx_chunk,
        &package,
        &directory,
        &ExecutorOptions {
            pipeline_payload: true,
            gdn_kernels: GdnKernels::CudaChunk,
            gdn_cuda_kernels: Some(gdn_dir.0.clone()),
            gdn_chunk_cuda_kernels: Some(gdn_chunk_dir.0.clone()),
            max_step_tokens: Some(128),
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(chunk_exec.scratch.gdn_chunk_w.is_some());
    assert!(chunk_exec.scratch.gdn_chunk_u.is_some());
    assert!(chunk_exec.scratch.gdn_chunk_g_cum.is_some());
    let expected_chunk_bytes = 128 * (2 * 48 * 128 * size_of::<u16>() + 48 * size_of::<f32>());
    assert_eq!(
        expected_chunk_bytes,
        gdn_chunk_cuda::GdnChunkCudaBackend::workspace_bytes(128)
    );
    assert_eq!(
        chunk_exec.scratch.gdn_chunk_w.as_ref().unwrap().byte_len(),
        128 * 48 * 128 * size_of::<u16>()
    );
    assert_eq!(
        chunk_exec.scratch.gdn_chunk_u.as_ref().unwrap().byte_len(),
        128 * 48 * 128 * size_of::<u16>()
    );
    assert_eq!(
        chunk_exec
            .scratch
            .gdn_chunk_g_cum
            .as_ref()
            .unwrap()
            .byte_len(),
        128 * 48 * size_of::<f32>()
    );
    assert_eq!(
        chunk_exec.footprint.step_scratch - warp_exec.footprint.step_scratch,
        expected_chunk_bytes
    );

    // Decode step uses gdn_conv_prepare + gdn_recurrent_warp (identical to CudaWarp).
    let req = chunk_exec.acquire().unwrap();
    chunk_exec.initialize_fresh(req).unwrap();
    mock::clear_launches();
    let _ = chunk_exec.bench_step_generation(&[decode(req, 5)]).unwrap();
    let decode_launches = mock::launches();
    assert!(
        decode_launches
            .iter()
            .any(|l| l.name == gdn_cuda::RECURRENT_KERNEL)
    );
    assert!(
        !decode_launches
            .iter()
            .any(|l| l.name == gdn_chunk_cuda::WY_PREP_KERNEL
                || l.name == gdn_chunk_cuda::STATE_SCAN_KERNEL)
    );
    chunk_exec.commit(req, 4).unwrap();

    // Prefill tail (< 64 tokens) falls back to gdn_prefill_warp.
    mock::clear_launches();
    let _ = chunk_exec
        .step_generation_prefill_timed(&[decode(req, 32)])
        .unwrap();
    let tail_launches = mock::launches();
    assert!(
        tail_launches
            .iter()
            .any(|l| l.name == gdn_cuda::PREFILL_PREPARE_KERNEL)
    );
    assert!(
        tail_launches
            .iter()
            .any(|l| l.name == gdn_cuda::PREFILL_KERNEL)
    );
    assert!(
        !tail_launches
            .iter()
            .any(|l| l.name == gdn_chunk_cuda::WY_PREP_KERNEL
                || l.name == gdn_chunk_cuda::STATE_SCAN_KERNEL)
    );
    chunk_exec.commit(req, 31).unwrap();

    // Prefill >= 64 tokens (M=128) launches gdn_prefill_prepare -> wy_prep -> state_scan.
    mock::clear_launches();
    let _ = chunk_exec
        .step_generation_prefill_timed(&[decode(req, 128)])
        .unwrap();
    let chunk_launches = mock::launches();
    assert!(
        chunk_launches
            .iter()
            .any(|l| l.name == gdn_cuda::PREFILL_PREPARE_KERNEL)
    );
    assert!(
        !chunk_launches
            .iter()
            .any(|l| l.name == gdn_cuda::PREFILL_KERNEL)
    );
    let wy = chunk_launches
        .iter()
        .find(|l| l.name == gdn_chunk_cuda::WY_PREP_KERNEL)
        .expect("prefill >= 64 must launch gdn_chunk64_wy_prep_cuda");
    assert_eq!(wy.grid, [2, 48, 1]);
    assert_eq!(wy.block, [128, 1, 1]);
    assert_eq!(&wy.arguments[10..], &[1, 128]);
    let scan = chunk_launches
        .iter()
        .find(|l| l.name == gdn_chunk_cuda::STATE_SCAN_KERNEL)
        .expect("prefill >= 64 must launch gdn_chunk64_state_scan_cuda");
    assert_eq!(scan.grid, [4, 48, 1]);
    assert_eq!(scan.block, [128, 1, 1]);
    assert_eq!(&scan.arguments[11..], &[1, 128]);
    // Verify w/u/g_cum pointers flow from wy_prep into state_scan.
    assert_eq!(wy.arguments[4], scan.arguments[2]);
    assert_eq!(wy.arguments[5], scan.arguments[3]);
    assert_eq!(wy.arguments[6], scan.arguments[4]);
    chunk_exec.commit(req, 127).unwrap();

    // Multi-sequence prefill (B=2, 40 + 40 = 80 >= 64): grid_x = cdiv(80, 64) = 2, grid_y = 96.
    let req2 = chunk_exec.acquire().unwrap();
    chunk_exec.initialize_fresh(req2).unwrap();
    mock::clear_launches();
    let _ = chunk_exec
        .step_generation_prefill_timed(&[decode(req, 40), decode(req2, 40)])
        .unwrap();
    let multi_launches = mock::launches();
    let wy_multi = multi_launches
        .iter()
        .find(|l| l.name == gdn_chunk_cuda::WY_PREP_KERNEL)
        .expect("multi-seq prefill >= 64 must launch wy_prep");
    assert_eq!(wy_multi.grid, [2, 96, 1]);
    assert_eq!(&wy_multi.arguments[10..], &[2, 80]);
    let scan_multi = multi_launches
        .iter()
        .find(|l| l.name == gdn_chunk_cuda::STATE_SCAN_KERNEL)
        .expect("multi-seq prefill >= 64 must launch state_scan");
    assert_eq!(scan_multi.grid, [4, 96, 1]);
    assert_eq!(&scan_multi.arguments[11..], &[2, 80]);
    chunk_exec.commit_many(&[(req, 39), (req2, 39)]).unwrap();
    chunk_exec.release(req).unwrap();
    chunk_exec.release(req2).unwrap();

    // 3) Layer-48 MTP drafter (QSA-only, has_gdn=false):
    //    - accepts GdnKernels::CudaChunk WITHOUT gdn_chunk_cuda_kernels/gdn_cuda_kernels
    //      (0 B gdn_chunk scratch allocated);
    //    - loads hc_cuda v2 (both Bf16 and W8a16) and runs all 3 HC blocks (attn, mlp, final head)
    //      through hc_cuda v2 at M=1;
    //    - accurately transfers BF16 lm_head.weight footprint to drafter when rank 1 replaced
    //      lm_head with Marlin int8 (--draft-head bf16 + --int8-projections-replace on lm_head).
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);
    let qsa_dir = qsa_kernels();
    let dense_quant_dir = marlin_dense_kernels_with_quantizer();

    let ctx_mtp = context();
    // Build a rank-1 head executor with deferred BF16 lm_head drop on the same context.
    let weights_dir = Directory::new();
    let first_word = [0u8, 0u8];
    std::fs::write(weights_dir.0.join("lm_head.bin"), first_word).unwrap();
    let lm_head_bytes = (VOCAB_SIZE * HIDDEN_SIZE * 2) as u64;
    let zero_tail = lm_head_bytes - first_word.len() as u64;
    let mut r1_tensors: Vec<_> = TENSOR_SPECS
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
        if spec.name == "lm_head.weight" {
            continue;
        }
        r1_tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    let r1_pkg = build_package(
        &r1_tensors,
        &[
            "shape gdn_decode 47 1 16 4".to_owned(),
            format!(
                "device_tensor lm_head.weight bf16 {VOCAB_SIZE},{HIDDEN_SIZE} row-major 1 {zero_tail}"
            ),
            format!(
                "device_range lm_head.weight lm_head.bin 0 {} {}",
                first_word.len(),
                digest_hex(sha256(&first_word).as_bytes())
            ),
            "provenance lm_head.weight host-copy synthetic.source".to_owned(),
        ],
    );
    let r1_opts = ExecutorOptions {
        final_head: true,
        host_dir: Some(weights_dir.0.clone()),
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_quant_dir.0.clone()),
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        int8_projections: vec![Int8ProjectionFamily::LmHead],
        int8_projections_replace: true,
        defer_replaced_lm_head_drop: true,
        ..ExecutorOptions::default()
    };
    let (r1_opts, _) = open_host_tensors(&r1_pkg, &r1_opts).unwrap();
    let mut rank1 = load_with(&ctx_mtp, &r1_pkg, &directory, &r1_opts).unwrap();
    let r1_before_drop = rank1.footprint.weights;
    let shared_lm = rank1.shared_lm_head().expect("rank1 deferred BF16 lm_head");
    // Because `shared_lm` still keeps the BF16 lm_head GPU buffer alive for `--draft-head bf16`,
    // dropping rank 1's table entry must NOT subtract those bytes from rank 1's resident footprint.
    assert!(rank1.drop_replaced_bf16_lm_head());
    assert!(!rank1.tensors.contains_key("lm_head.weight"));
    assert_eq!(
        rank1.footprint.weights, r1_before_drop,
        "resident VRAM must remain accounted while BF16 lm_head is retained for draft-head bf16"
    );

    let drafter_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        host_dir: Some(glue_dir.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        hc_kernels: HcKernels::FusedExact,
        qwen_hc_cuda: QwenHcCudaMode::Bf16,
        qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
        gdn_kernels: GdnKernels::CudaChunk,
        // Deliberately unset gdn_cuda_kernels / gdn_chunk_cuda_kernels on QSA-only layer 48!
        max_step_tokens: Some(256),
        ..ExecutorOptions::default()
    };
    let (drafter_opts, _) = open_host_tensors(&mtp_pkg, &drafter_opts).unwrap();
    let mut drafter = load_with(&ctx_mtp, &mtp_pkg, &directory, &drafter_opts).unwrap();
    assert!(drafter.gdn_chunk_cuda.is_none());
    assert!(drafter.scratch.gdn_chunk_w.is_none());
    assert_eq!(drafter.max_step_tokens(), 256);

    let drafter_before_lm = drafter.footprint.weights;
    drafter.install_shared_lm_head(shared_lm).unwrap();
    assert_eq!(
        drafter.footprint.weights, drafter_before_lm,
        "shared lm_head stays counted on donor rank 1 (no double-counting)"
    );

    // Run M=1 step on layer 48 drafter: all 3 HC blocks (attn, mlp, head) use hc_cuda v2.
    let d_req = drafter.acquire().unwrap();
    drafter.initialize_fresh(d_req).unwrap();
    mock::clear_launches();
    let _ = drafter.bench_step_generation(&[decode(d_req, 1)]).unwrap();
    let drafter_launches = mock::launches();
    assert_eq!(
        drafter_launches
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        3
    );
    assert_eq!(
        drafter_launches
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL)
            .count(),
        3
    );
    assert_eq!(
        drafter_launches
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
            .count(),
        3
    );
    drafter.commit(d_req, 0).unwrap();
    drafter.release(d_req).unwrap();

    // Also verify QwenHcCudaMode::W8a16 on the layer-48 MTP drafter: all 3 HC blocks
    // (attn, mlp, head) use hc_cuda v2 W8A16 kernels at M=1.
    let drafter_w8_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        host_dir: Some(glue_dir.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        hc_kernels: HcKernels::FusedExact,
        qwen_hc_cuda: QwenHcCudaMode::W8a16,
        qwen_hc_cuda_kernels: Some(hc_dir.0.clone()),
        gdn_kernels: GdnKernels::CudaChunk,
        max_step_tokens: Some(256),
        ..ExecutorOptions::default()
    };
    let (drafter_w8_opts, _) = open_host_tensors(&mtp_pkg, &drafter_w8_opts).unwrap();
    let mut drafter_w8 = load_with(&ctx_mtp, &mtp_pkg, &directory, &drafter_w8_opts).unwrap();
    assert!(drafter_w8.gdn_chunk_cuda.is_none());
    assert!(drafter_w8.scratch.gdn_chunk_w.is_none());
    drafter_w8
        .install_shared_lm_head(donor_lm_head(&ctx_mtp, &directory))
        .unwrap();
    let d_req_w8 = drafter_w8.acquire().unwrap();
    drafter_w8.initialize_fresh(d_req_w8).unwrap();
    mock::clear_launches();
    let _ = drafter_w8
        .bench_step_generation(&[decode(d_req_w8, 1)])
        .unwrap();
    let drafter_w8_launches = mock::launches();
    assert_eq!(
        drafter_w8_launches
            .iter()
            .filter(|l| l.name == hc_cuda::COMBINE_NORM_KERNEL)
            .count(),
        3
    );
    assert_eq!(
        drafter_w8_launches
            .iter()
            .filter(|l| l.name == hc_cuda::DOWN_W8A16_FUSED_KERNEL)
            .count(),
        3
    );
    assert_eq!(
        drafter_w8_launches
            .iter()
            .filter(|l| l.name == hc_cuda::UP_GATED_MIX_W8A16_KERNEL)
            .count(),
        3
    );
    assert!(
        !drafter_w8_launches
            .iter()
            .any(|l| l.name == hc_cuda::DOWN_BF16_FUSED_KERNEL
                || l.name == hc_cuda::UP_GATED_MIX_BF16_KERNEL)
    );
    drafter_w8.commit(d_req_w8, 0).unwrap();
    drafter_w8.release(d_req_w8).unwrap();
}

#[test]
fn qwen_hillclimb_wave_q11_mtp_skip_head_compact_logits_and_overlapped_staging() {
    use super::mtp::{BatchedMtpDrafter, DraftBatchInput, MtpDrafter, TargetMulti};

    let (glue_dir, glue_records) = mtp_glue_directory_with(true);
    let mtp_pkg = mtp_package(&glue_records);
    let directory = kernels();
    let qsa_dir = qsa_kernels();
    let dense_dir = marlin_dense_kernels_with_quantizer();

    // 1) MTP drafter VRAM footprint at max_step_tokens = 2048:
    //    - `fused_gdn` scratch is gated by `has_gdn` -> 0 B workspace (1-element placeholders)
    //      on QSA-only layer 48 (~32.75 MiB saved).
    //    - `head_logits` sizes to `head_logits_rows * head_vocab_rows`:
    //      with `draft_vocab = 65664` + `--qwen-prefill-last-logits`, `80 * 65664 * 2 B`
    //      = 10.02 MiB (<= 20 MiB) instead of `2048 * 248320 * 2 B` = 970.00 MiB!
    let vocab_65664 = Arc::new(DraftVocab::new((0..65_664).collect()).unwrap());
    assert_eq!(vocab_65664.len(), 65_664);

    let ctx_vram = context();
    let compact_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::W8a16,
        draft_vocab: Some(Arc::clone(&vocab_65664)),
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_kernels: Some(dense_dir.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        gdn_kernels: GdnKernels::CudaChunk,
        max_step_tokens: Some(MAX_LARGE_STEP_TOKENS),
        qwen_prefill_last_logits: true,
        qwen_slim_scratch: true,
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let compact_exec = load_range(&ctx_vram, &mtp_pkg, &directory, &compact_opts).unwrap();
    assert_eq!(compact_exec.scratch.prepared_q.len(), 1);
    assert_eq!(compact_exec.scratch.prepared_k.len(), 1);
    assert_eq!(compact_exec.scratch.decay.len(), 1);
    assert_eq!(compact_exec.scratch.beta.len(), 1);
    assert_eq!(
        compact_exec.scratch.head_logits.len(),
        MAX_STEP_TOKENS * 65_664
    );
    let compact_head_logits_bytes = compact_exec.scratch.head_logits.len() * size_of::<u16>();
    assert!(
        compact_head_logits_bytes <= 20 * 1024 * 1024,
        "compact MTP head_logits must be <= 20 MiB, got {compact_head_logits_bytes} B"
    );

    // Compare against uncompacted BF16 full-vocab (same layer 48, 2048 tokens, last-logits off):
    let full_opts = ExecutorOptions {
        draft_head: DraftHead::Bf16,
        draft_vocab: None,
        qwen_prefill_last_logits: false,
        ..compact_opts.clone()
    };
    let full_exec = load_range(&ctx_vram, &mtp_pkg, &directory, &full_opts).unwrap();
    assert_eq!(
        full_exec.scratch.head_logits.len(),
        MAX_LARGE_STEP_TOKENS * VOCAB_SIZE
    );
    let saved_bytes = full_exec
        .footprint
        .step_scratch
        .saturating_sub(compact_exec.footprint.step_scratch);
    assert_eq!(
        saved_bytes,
        (MAX_LARGE_STEP_TOKENS * VOCAB_SIZE - MAX_STEP_TOKENS * 65_664) * size_of::<u16>()
    );
    assert!(
        saved_bytes > 950 * 1024 * 1024,
        "expected >950 MiB head_logits savings at M=2048, got {saved_bytes}"
    );
    // Also verify `fused_gdn` gating saves `2048 * 4192 * 4 - 16` bytes on QSA-only layer 48
    // in `Scratch::device_bytes`.
    let gdn_scratch_with = Scratch::device_bytes(ScratchConfig {
        layers: 1,
        final_head: true,
        head_vocab_rows: 65_664,
        diagnostics: false,
        fused_gdn: true,
        gdn_chunk_cuda: false,
        small_gemm_fused: false,
        flat: MAX_LARGE_STEP_TOKENS,
        decode_slot_stride: MAX_TOKENS,
        max_decode_flat: MAX_STEP_TOKENS,
        slim: true,
        splitk_partials_elems: 1,
        prefill_last_logits_compact: true,
        int8_padded_rows: 0,
        peer_staging: false,
    });
    let gdn_scratch_without = Scratch::device_bytes(ScratchConfig {
        layers: 1,
        final_head: true,
        head_vocab_rows: 65_664,
        diagnostics: false,
        fused_gdn: false,
        gdn_chunk_cuda: false,
        small_gemm_fused: false,
        flat: MAX_LARGE_STEP_TOKENS,
        decode_slot_stride: MAX_TOKENS,
        max_decode_flat: MAX_STEP_TOKENS,
        slim: true,
        splitk_partials_elems: 1,
        prefill_last_logits_compact: true,
        int8_padded_rows: 0,
        peer_staging: false,
    });
    assert_eq!(
        gdn_scratch_with - gdn_scratch_without,
        (MAX_LARGE_STEP_TOKENS * (2 * 2048 + 2 * 48) - 4) * size_of::<f32>()
    );

    // 2) Mid-prompt MTP prefill absorb skips `lm_head` + `lm_argmax` cleanly, while final
    //    prefill chunk (`want_drafts == true`) runs `lm_head` only on each request's last row
    //    and produces bit-exact identical draft tokens (both W8A16 pruned Marlin and BF16).
    let small_vocab = Arc::new(DraftVocab::new((0..40).map(|i| 10 + i).collect()).unwrap());
    let ctx_head = context();
    let weights_dir = Directory::new();
    let first_word = [0u8, 0u8];
    std::fs::write(weights_dir.0.join("lm_head.bin"), first_word).unwrap();
    let lm_head_bytes = (VOCAB_SIZE * HIDDEN_SIZE * 2) as u64;
    let zero_tail = lm_head_bytes - first_word.len() as u64;
    let mut donor_tensors: Vec<_> = TENSOR_SPECS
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
        if spec.name == "lm_head.weight" {
            continue;
        }
        donor_tensors.push((
            spec.name.to_owned(),
            spec.dtype,
            vec![1],
            vec![0; spec.dtype.byte_width() as usize],
        ));
    }
    let donor_rank1_pkg = build_package(
        &donor_tensors,
        &[
            "shape gdn_decode 47 1 16 4".to_owned(),
            format!(
                "device_tensor lm_head.weight bf16 {VOCAB_SIZE},{HIDDEN_SIZE} row-major 1 {zero_tail}"
            ),
            format!(
                "device_range lm_head.weight lm_head.bin 0 {} {}",
                first_word.len(),
                digest_hex(sha256(&first_word).as_bytes())
            ),
            "provenance lm_head.weight host-copy synthetic.source".to_owned(),
        ],
    );
    let donor_opts = ExecutorOptions {
        final_head: true,
        host_dir: Some(weights_dir.0.clone()),
        ..ExecutorOptions::default()
    };
    let (donor_opts, _) = open_host_tensors(&donor_rank1_pkg, &donor_opts).unwrap();
    let donor_rank1 = load_with(&ctx_head, &donor_rank1_pkg, &directory, &donor_opts).unwrap();
    let make_batched_drafter = |compact: bool, w8a16: bool| -> BatchedMtpDrafter<'_> {
        let opts = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            draft_head: if w8a16 {
                DraftHead::W8a16
            } else {
                DraftHead::Bf16
            },
            draft_vocab: w8a16.then(|| Arc::clone(&small_vocab)),
            w8a16_backend: W8a16Backend::Marlin,
            marlin_dense_kernels: Some(dense_dir.0.clone()),
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_step_tokens: Some(256),
            qwen_prefill_last_logits: compact,
            ..ple_options(&mtp_pkg, &glue_dir)
        };
        let host = opts.host_tensors.clone().unwrap();
        let mut exec = load_range(&ctx_head, &mtp_pkg, &directory, &opts).unwrap();
        if w8a16 {
            let pruned = donor_rank1.quantized_lm_head_pruned(&small_vocab).unwrap();
            exec.install_quantized_lm_head(pruned).unwrap();
        } else {
            exec.install_shared_lm_head(donor_lm_head(&ctx_head, &directory))
                .unwrap();
        }
        BatchedMtpDrafter::new(exec, host).unwrap()
    };

    for w8a16 in [true, false] {
        let mut compact_drafter = make_batched_drafter(true, w8a16);
        let mut full_drafter = make_batched_drafter(false, w8a16);
        let slot_c = compact_drafter.admit().unwrap();
        let slot_f = full_drafter.admit().unwrap();
        let mid_ids: Vec<i64> = (0..16).map(|i| (i % 7) + 1).collect();
        let final_ids: Vec<i64> = (0..12).map(|i| ((i + 3) % 7) + 1).collect();
        let mid_multi = vec![0u16; mid_ids.len() * HC_WIDTH];
        let final_multi = vec![0u16; final_ids.len() * HC_WIDTH];

        // Mid-prompt single-request `absorb_target` (> MAX_TOKENS -> GenerationPrefill):
        // compact drafter skips `lm_argmax` completely.
        mock::clear_launches();
        compact_drafter
            .absorb_target(slot_c, &mid_ids, TargetMulti::Host(&mid_multi))
            .unwrap();
        let mid_launches = mock::launches();
        assert!(
            !mid_launches.iter().any(|l| l.name == "lm_argmax_kernel"),
            "w8a16={w8a16}: mid-prompt absorb_target must skip lm_argmax"
        );
        full_drafter
            .absorb_target(slot_f, &mid_ids, TargetMulti::Host(&mid_multi))
            .unwrap();

        // Mid-prompt flattened `absorb_prefill_batched_no_drafts`: skips `lm_argmax` completely.
        mock::clear_launches();
        compact_drafter
            .absorb_prefill_batched_no_drafts(&[DraftBatchInput {
                request: slot_c,
                next_token_ids: &mid_ids,
                target_multi: TargetMulti::Host(&mid_multi),
            }])
            .unwrap();
        let mid_batched_launches = mock::launches();
        assert!(
            !mid_batched_launches
                .iter()
                .any(|l| l.name == "lm_argmax_kernel"),
            "w8a16={w8a16}: mid-prompt absorb_prefill_batched_no_drafts must skip lm_argmax"
        );
        full_drafter
            .absorb_prefill_batched_no_drafts(&[DraftBatchInput {
                request: slot_f,
                next_token_ids: &mid_ids,
                target_multi: TargetMulti::Host(&mid_multi),
            }])
            .unwrap();

        // Final prefill chunk (`want_drafts == true`): compact drafter runs `lm_head` + `lm_argmax`
        // at M=1 (last row only) and returns bit-exact identical drafts to full drafter!
        mock::clear_launches();
        let drafts_c = compact_drafter
            .draft_after_target_multi(slot_c, &final_ids, TargetMulti::Host(&final_multi), 2)
            .unwrap();
        let final_launches = mock::launches();
        let argmax_launches: Vec<_> = final_launches
            .iter()
            .filter(|l| l.name == "lm_argmax_kernel")
            .collect();
        // 1 for final-row absorb (M=1) + 1 for chained draft 2 (M=1).
        assert_eq!(argmax_launches.len(), 2, "w8a16={w8a16}");
        assert_eq!(
            argmax_launches[0].grid[0], 1,
            "w8a16={w8a16}: final prefill absorb must run lm_argmax on last row only (M=1)"
        );
        let drafts_f = full_drafter
            .draft_after_target_multi(slot_f, &final_ids, TargetMulti::Host(&final_multi), 2)
            .unwrap();
        assert_eq!(drafts_c, drafts_f, "w8a16={w8a16}: drafts must match");
        assert_eq!(
            compact_drafter.base_position(slot_c),
            full_drafter.base_position(slot_f)
        );

        compact_drafter.release(slot_c).unwrap();
        full_drafter.release(slot_f).unwrap();
    }

    // Single-request `MtpDrafter::absorb` also skips `lm_argmax` under `--qwen-prefill-last-logits`.
    let single_opts = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        draft_head: DraftHead::Bf16,
        qsa_kernels: Some(qsa_dir.0.clone()),
        max_step_tokens: Some(256),
        qwen_prefill_last_logits: true,
        ..ple_options(&mtp_pkg, &glue_dir)
    };
    let single_host = single_opts.host_tensors.clone().unwrap();
    let mut single_exec = load_range(&ctx_head, &mtp_pkg, &directory, &single_opts).unwrap();
    single_exec
        .install_shared_lm_head(donor_lm_head(&ctx_head, &directory))
        .unwrap();
    let mut single_drafter = MtpDrafter::new(single_exec, single_host).unwrap();
    let mid_ids = vec![1i64; 16];
    let mid_multi = vec![0u16; 16 * HC_WIDTH];
    mock::clear_launches();
    let _ = single_drafter.absorb(&mid_ids, &mid_multi).unwrap();
    assert!(
        !mock::launches()
            .iter()
            .any(|l| l.name == "lm_argmax_kernel"),
        "single-request MtpDrafter::absorb must skip lm_argmax under --qwen-prefill-last-logits"
    );

    // 3) `prefill_overlapped` with pre-staged `PreparedHostStaging` produces bit-exact
    //    identical outputs to serial `prefill_chunk`/`prefill_chunks` and preserves peer
    //    synchronization order (`WaitEvent` before Rank 0's launches).
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let embed_dir = embedding_directory();
    for (fast, flattened) in [(true, false), (true, true), (false, true)] {
        let make_gen = |overlap: bool| {
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let r0 = load_range(
                ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let r0_stream = r0.stream.raw_handle();
            let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            generator.set_overlap_prefill(overlap).unwrap();
            (generator, r0_stream)
        };

        let (mut serial, _) = make_gen(false);
        let (mut overlapped, rank0_stream) = make_gen(true);
        let s_req = serial.admit().unwrap();
        let o_req = overlapped.admit().unwrap();
        let chunk1 = [1i64, 2, 3, 4, 5, 6];
        let chunk2 = [2i64, 3, 4, 5, 6, 7];

        let _serial_1 = if flattened {
            serial.prefill_chunks(&[(s_req, &chunk1)]).unwrap()[0]
        } else {
            serial.prefill_chunk(s_req, &chunk1).unwrap()
        };
        let serial_2 = if flattened {
            serial.prefill_chunks(&[(s_req, &chunk2)]).unwrap()[0]
        } else {
            serial.prefill_chunk(s_req, &chunk2).unwrap()
        };

        overlapped
            .prefill_overlapped(
                None,
                &[generate::PrefillStepInput {
                    request: o_req,
                    token_ids: &chunk1,
                    absorb: None,
                    skip_lm_head: true,
                }],
                flattened,
                0,
            )
            .unwrap();
        mock::clear_stream_log();
        overlapped
            .prefill_overlapped(
                None,
                &[generate::PrefillStepInput {
                    request: o_req,
                    token_ids: &chunk2,
                    absorb: None,
                    skip_lm_head: false,
                }],
                flattened,
                0,
            )
            .unwrap();
        let log = mock::stream_log();
        let first_wait = log
            .iter()
            .position(
                |op| matches!(op, mock::StreamOp::Wait { stream, .. } if *stream == rank0_stream),
            )
            .expect("peer prefill_overlapped must wait on peer copy event on rank 0 stream");
        let first_launch = log
            .iter()
            .position(
                |op| matches!(op, mock::StreamOp::Launch { stream } if *stream == rank0_stream),
            )
            .expect("rank 0 must launch chunk 2 kernels");
        assert!(
            first_wait < first_launch,
            "fast={fast} flattened={flattened}: rank 0 Wait must precede rank 0 kernel launches"
        );

        let drained = overlapped.prefill_drain(None, 0).unwrap();
        assert_eq!(drained.len(), 1);
        assert_eq!(
            drained[0].0, serial_2,
            "fast={fast} flattened={flattened}: overlapped prefill output must match serial"
        );
        assert_eq!(
            overlapped.committed_positions(o_req).unwrap(),
            serial.committed_positions(s_req).unwrap()
        );

        // Wave Q12 (Review R1 Wave Q11 note 2): in `fast` mode, an early
        // `prepare_generation_staging` error must surface directly rather than
        // being masked by a worker channel-disconnect error.
        if fast && flattened {
            overlapped
                .prefill_overlapped(
                    None,
                    &[generate::PrefillStepInput {
                        request: o_req,
                        token_ids: &chunk1,
                        absorb: None,
                        skip_lm_head: true,
                    }],
                    flattened,
                    0,
                )
                .unwrap();
            let err = overlapped
                .prefill_overlapped(
                    None,
                    &[generate::PrefillStepInput {
                        request: o_req,
                        token_ids: &[-1],
                        absorb: None,
                        skip_lm_head: false,
                    }],
                    flattened,
                    0,
                )
                .err()
                .expect("invalid token id must fail prepare_generation_staging");
            assert!(
                !err.to_string().contains("rank 0 exited before receiving"),
                "fast prefill_overlapped must not mask prepare_generation_staging error: {err}"
            );
        }
    }

    // Wave Q12 (Review R1 Wave Q11 note 1): early error exit from
    // `step_generation_inner_with` must still clear `skip_prefill_lm_head`.
    let ctx_early = context();
    let tiny_pkg = tiny_package();
    let mut no_head_exec = load_with(
        &ctx_early,
        &tiny_pkg,
        &directory,
        &ExecutorOptions::default(),
    )
    .unwrap();
    let early_req = no_head_exec.acquire().unwrap();
    no_head_exec.initialize_fresh(early_req).unwrap();
    no_head_exec.set_skip_prefill_lm_head(true);
    let err = no_head_exec
        .step_generation_prefill_timed(&[decode(early_req, 1)])
        .err()
        .expect("step without pipeline_payload or head must fail");
    assert!(
        err.to_string()
            .contains("generation steps need pipeline_payload or a head"),
        "{err}"
    );
    assert!(
        !no_head_exec.skip_prefill_lm_head.get(),
        "early error exit must reset skip_prefill_lm_head to false"
    );
}

#[test]
fn wave_q14_pp_peer_double_buffer_vram_and_overlapped_prefill() {
    mock::reset();
    let directory = kernels();
    let qsa_dir = qsa_kernels();
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let embed_dir = embedding_directory();

    // 1) VRAM accounting: 0 B delta when OFF; exact +max_flat_rows * HC_WIDTH * 2 on Rank 0
    //    (pipeline_payload only) and 0 B on Rank 1 when ON.
    for max_step_tokens in [None, Some(256)] {
        let flat = max_step_tokens.unwrap_or(MAX_STEP_TOKENS);
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let r0_off = load_range(
            &ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_step_tokens,
                pp_peer_double_buffer: false,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        let r0_on = load_range(
            &ctx0,
            &r0_pkg,
            &directory,
            &ExecutorOptions {
                pipeline_payload: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_step_tokens,
                pp_peer_double_buffer: true,
                ..ple_options(&r0_pkg, &embed_dir)
            },
        )
        .unwrap();
        assert!(!r0_off.has_peer_staging());
        assert!(r0_on.has_peer_staging());
        assert!(r0_off.peer_staging_handle(0, 1).is_err());
        assert!(r0_off.copy_streams_a_to_peer_staging(&[]).is_err());
        let expected_delta = flat * HC_WIDTH * 2;
        assert_eq!(
            r0_on.footprint().total() - r0_off.footprint().total(),
            expected_delta,
            "flat={flat}: rank 0 peer_staging delta must be exact"
        );
        assert_eq!(
            r0_on.footprint().step_scratch - r0_off.footprint().step_scratch,
            expected_delta
        );

        let r1_off = load_range(
            &ctx1,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_step_tokens,
                pp_peer_double_buffer: false,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let r1_on = load_range(
            &ctx1,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_step_tokens,
                pp_peer_double_buffer: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert!(!r1_off.has_peer_staging());
        assert!(!r1_on.has_peer_staging());
        assert_eq!(
            r1_on.footprint().total(),
            r1_off.footprint().total(),
            "flat={flat}: rank 1 must allocate 0 B for pp_peer_double_buffer"
        );
    }

    // 2) BatchedGenerator::prefill_overlapped with pp_peer_double_buffer == true:
    //    - single-request and flattened multi-request (2 unequal requests)
    //    - wait_event_raw occurs AFTER rank 0 launches and BEFORE D2D staging copy
    //    - peer copy reads from peer_staging (not streams_a)
    //    - bit-exact identical outputs vs serial, and early staging error surfaces cleanly.
    for (fast, flattened, multi_req) in [
        (true, false, false),
        (true, true, false),
        (false, true, false),
        (true, true, true),
        (false, true, true),
    ] {
        let make_gen = |overlap: bool, double_buffer: bool| {
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let r0 = load_range(
                ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    pp_peer_double_buffer: double_buffer,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    pp_peer_double_buffer: false,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let r0_stream = r0.stream.raw_handle();
            let r1_stream = r1.stream.raw_handle();
            let staging_addr = r0.peer_staging_raw_address();
            let streams_a_addr = r0.streams_a_raw_address();
            let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            generator.set_overlap_prefill(overlap).unwrap();
            (
                generator,
                r0_stream,
                r1_stream,
                staging_addr,
                streams_a_addr,
            )
        };

        let (mut serial, _, _, _, _) = make_gen(false, false);
        let (mut overlapped, rank0_stream, rank1_stream, staging_addr, streams_a_addr) =
            make_gen(true, true);
        let staging_addr = staging_addr.expect("rank 0 peer_staging allocated");
        assert_ne!(staging_addr, streams_a_addr);

        let s_a = serial.admit().unwrap();
        let o_a = overlapped.admit().unwrap();
        let (s_b, o_b) = if multi_req {
            (
                Some(serial.admit().unwrap()),
                Some(overlapped.admit().unwrap()),
            )
        } else {
            (None, None)
        };
        let chunk1_a = [1i64, 2, 3, 4];
        let chunk2_a = [2i64, 3, 4, 5];
        let chunk1_b = [3i64, 4, 5];
        let chunk2_b = [4i64, 5, 6];

        let serial_2 = if multi_req {
            let s_b = s_b.unwrap();
            let _ = serial
                .prefill_chunks(&[(s_a, &chunk1_a), (s_b, &chunk1_b)])
                .unwrap();
            serial
                .prefill_chunks(&[(s_a, &chunk2_a), (s_b, &chunk2_b)])
                .unwrap()
        } else if flattened {
            let _ = serial.prefill_chunks(&[(s_a, &chunk1_a)]).unwrap();
            serial.prefill_chunks(&[(s_a, &chunk2_a)]).unwrap()
        } else {
            let _ = serial.prefill_chunk(s_a, &chunk1_a).unwrap();
            vec![serial.prefill_chunk(s_a, &chunk2_a).unwrap()]
        };

        let mut inputs1 = vec![generate::PrefillStepInput {
            request: o_a,
            token_ids: &chunk1_a,
            absorb: None,
            skip_lm_head: true,
        }];
        let mut inputs2 = vec![generate::PrefillStepInput {
            request: o_a,
            token_ids: &chunk2_a,
            absorb: None,
            skip_lm_head: false,
        }];
        if let Some(o_b) = o_b {
            inputs1.push(generate::PrefillStepInput {
                request: o_b,
                token_ids: &chunk1_b,
                absorb: None,
                skip_lm_head: true,
            });
            inputs2.push(generate::PrefillStepInput {
                request: o_b,
                token_ids: &chunk2_b,
                absorb: None,
                skip_lm_head: false,
            });
        }

        // Chunk 0: copies streams_a -> peer_staging contiguously from offset 0.
        mock::clear_device_copies();
        overlapped
            .prefill_overlapped(None, &inputs1, flattened, 0)
            .unwrap();
        let staging_copies_0: Vec<_> = mock::device_copies()
            .into_iter()
            .filter(|c| {
                c.destination >= staging_addr
                    && c.destination < staging_addr + (MAX_STEP_TOKENS * HC_WIDTH * 2) as u64
            })
            .collect();
        if multi_req {
            assert_eq!(staging_copies_0.len(), 2);
            assert_eq!(staging_copies_0[0].destination, staging_addr);
            assert_eq!(staging_copies_0[0].bytes, chunk1_a.len() * HC_WIDTH * 2);
            assert_eq!(
                staging_copies_0[1].destination,
                staging_addr + (chunk1_a.len() * HC_WIDTH * 2) as u64
            );
            assert_eq!(staging_copies_0[1].bytes, chunk1_b.len() * HC_WIDTH * 2);
        } else {
            assert_eq!(staging_copies_0.len(), 1);
            assert_eq!(staging_copies_0[0].destination, staging_addr);
            assert_eq!(staging_copies_0[0].bytes, chunk1_a.len() * HC_WIDTH * 2);
        }

        // Chunk 1: concurrent with chunk 0 on rank 1.
        mock::clear_stream_log();
        mock::clear_peer_copies();
        mock::clear_device_copies();
        mock::clear_calls();
        mock::hold_launch_rendezvous(rank0_stream, rank1_stream);
        overlapped
            .prefill_overlapped(None, &inputs2, flattened, 0)
            .unwrap();
        assert!(
            !mock::launch_gate_timed_out(),
            "fast={fast} flattened={flattened} multi={multi_req}: both ranks must run concurrently"
        );

        // Peer copies must read from peer_staging (not streams_a).
        let peer_copies = mock::peer_copies();
        if multi_req {
            assert_eq!(peer_copies.len(), 2);
            assert_eq!(peer_copies[0].source, staging_addr);
            assert_eq!(peer_copies[0].bytes, chunk1_a.len() * HC_WIDTH * 2);
            assert_eq!(
                peer_copies[1].source,
                staging_addr + (chunk1_a.len() * HC_WIDTH * 2) as u64
            );
            assert_eq!(peer_copies[1].bytes, chunk1_b.len() * HC_WIDTH * 2);
        } else {
            assert_eq!(peer_copies.len(), 1);
            assert_eq!(peer_copies[0].source, staging_addr);
            assert_eq!(peer_copies[0].bytes, chunk1_a.len() * HC_WIDTH * 2);
        }
        assert!(peer_copies.iter().all(|c| c.source != streams_a_addr));

        // Rank 0 Wait must occur AFTER ALL rank 0 step layer launches (before post-launch
        // sync_event; commit kernels may run on rank0_stream afterwards) and AFTER rank 1
        // recorded the peer-copy completion event, with no EventDestroy before Wait.
        let log = mock::stream_log();
        let first_r0_launch = log
            .iter()
            .position(
                |op| matches!(op, mock::StreamOp::Launch { stream } if *stream == rank0_stream),
            )
            .expect("rank 0 must launch chunk 2 kernels");
        let r0_wait = log
            .iter()
            .position(
                |op| matches!(op, mock::StreamOp::Wait { stream, .. } if *stream == rank0_stream),
            )
            .expect("rank 0 must wait on chunk 1 peer copy event before staging chunk 2");
        let mock::StreamOp::Wait { event, .. } = log[r0_wait] else {
            unreachable!()
        };
        assert!(
            first_r0_launch < r0_wait,
            "fast={fast} flattened={flattened} multi={multi_req}: rank 0 Wait ({r0_wait}) must follow rank 0 launches ({first_r0_launch})"
        );
        let r0_launches_before_wait = log[..r0_wait]
            .iter()
            .filter(|op| {
                **op == mock::StreamOp::Launch {
                    stream: rank0_stream,
                }
            })
            .count();
        assert!(
            r0_launches_before_wait >= 100,
            "fast={fast} flattened={flattened} multi={multi_req}: expected all rank 0 layer launches before Wait, got {r0_launches_before_wait}"
        );
        let sync_record_after_wait = log[r0_wait + 1..]
            .iter()
            .position(
                |op| matches!(op, mock::StreamOp::Record { stream, .. } if *stream == rank0_stream),
            )
            .map(|offset| r0_wait + 1 + offset)
            .expect("rank 0 must record post-launch sync event after Wait");
        assert!(
            !log[r0_wait + 1..sync_record_after_wait].iter().any(|op| {
                *op == mock::StreamOp::Launch {
                    stream: rank0_stream,
                }
            }),
            "no rank 0 layer launches may occur between post-launch Wait and sync_event Record"
        );
        let last_peer_copy = log
            .iter()
            .rposition(
                |op| matches!(op, mock::StreamOp::PeerCopy { stream } if *stream == rank1_stream),
            )
            .expect("rank 1 peer copy");
        let record_at = log[last_peer_copy..]
            .iter()
            .position(|op| {
                *op == mock::StreamOp::Record {
                    stream: rank1_stream,
                    event,
                }
            })
            .map(|offset| last_peer_copy + offset)
            .expect("completion event recorded after rank 1 peer copy");
        assert!(record_at < r0_wait);
        for op in &log[record_at + 1..r0_wait] {
            assert_ne!(*op, mock::StreamOp::EventDestroy { event });
        }

        // Chunk 2 must also stage streams_a -> peer_staging after StreamWaitEvent.
        let staging_copies_1: Vec<_> = mock::device_copies()
            .into_iter()
            .filter(|c| {
                c.destination >= staging_addr
                    && c.destination < staging_addr + (MAX_STEP_TOKENS * HC_WIDTH * 2) as u64
            })
            .collect();
        assert_eq!(staging_copies_1.len(), if multi_req { 2 } else { 1 });
        let calls = mock::calls();
        let wait_call = calls
            .iter()
            .position(|c| *c == Operation::StreamWaitEvent)
            .expect("StreamWaitEvent call");
        let d2d_after_wait = calls[wait_call + 1..]
            .iter()
            .position(|c| *c == Operation::CopyDeviceToDevice)
            .map(|offset| wait_call + 1 + offset)
            .expect("CopyDeviceToDevice staging copy must follow StreamWaitEvent");
        assert!(
            calls[d2d_after_wait + 1..]
                .iter()
                .any(|c| *c == Operation::EventSynchronize),
            "EventSynchronize must follow staging CopyDeviceToDevice"
        );

        let drained = overlapped.prefill_drain(None, 0).unwrap();
        let drained_tokens: Vec<i32> = drained.into_iter().map(|(tok, _)| tok).collect();
        assert_eq!(
            drained_tokens, serial_2,
            "fast={fast} flattened={flattened} multi={multi_req}: outputs must match serial"
        );
        assert_eq!(
            overlapped.committed_positions(o_a).unwrap(),
            serial.committed_positions(s_a).unwrap()
        );
        if let (Some(o_b), Some(s_b)) = (o_b, s_b) {
            assert_eq!(
                overlapped.committed_positions(o_b).unwrap(),
                serial.committed_positions(s_b).unwrap()
            );
        }

        // Early staging error must not deadlock or be masked by worker channel disconnect.
        if !multi_req {
            overlapped
                .prefill_overlapped(None, &inputs1, flattened, 0)
                .unwrap();
            let err = overlapped
                .prefill_overlapped(
                    None,
                    &[generate::PrefillStepInput {
                        request: o_a,
                        token_ids: &[-1],
                        absorb: None,
                        skip_lm_head: false,
                    }],
                    flattened,
                    0,
                )
                .err()
                .expect("invalid token id must fail prepare_generation_staging");
            assert!(
                !err.to_string().contains("rank 0 exited before receiving"),
                "fast={fast} flattened={flattened}: error must not be masked: {err}"
            );
        }
    }

    // 3) TwoRankGenerator::run_prefill_overlap with pp_peer_double_buffer == true.
    for fast_draft_sampling in [false, true] {
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let make_two_rank = |double_buffer: bool| {
            let r0 = load_range(
                &ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_draft_sampling,
                    pp_peer_double_buffer: double_buffer,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                &ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_draft_sampling,
                    pp_peer_double_buffer: false,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let r0_stream = r0.stream.raw_handle();
            let staging_addr = r0.peer_staging_raw_address();
            let streams_a_addr = r0.streams_a_raw_address();
            let mut generator = generate::TwoRankGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            (generator, r0_stream, staging_addr, streams_a_addr)
        };

        let (mut serial, _, _, _) = make_two_rank(false);
        let (mut overlapped, rank0_stream, staging_addr, streams_a_addr) = make_two_rank(true);
        let staging_addr = staging_addr.expect("TwoRankGenerator rank 0 peer_staging");
        let prompt: Vec<i64> = (0..13).map(|index| index % 7 + 1).collect();

        let mut serial_tokens = Vec::new();
        for chunk in prompt.chunks(5) {
            serial_tokens.push(serial.run_prompt_chunk(chunk.to_vec()).unwrap().next_token);
        }

        mock::clear_calls();
        mock::clear_peer_copies();
        mock::clear_stream_log();
        let out = overlapped
            .run_prefill_overlap(&prompt, 5, None, 0, false)
            .unwrap();
        let overlap_tokens: Vec<i32> = out.chunks.iter().map(|c| c.step.next_token).collect();
        assert_eq!(overlap_tokens, serial_tokens);
        assert_eq!(
            overlapped.committed_positions().unwrap(),
            serial.committed_positions().unwrap()
        );

        let copies = mock::peer_copies();
        assert_eq!(copies.len(), 3);
        assert!(copies.iter().all(|c| c.source == staging_addr));
        assert!(copies.iter().all(|c| c.source != streams_a_addr));
        assert_eq!(mock::stream_waits().len(), 2);

        // On chunks 1 and 2, each rank 0 Wait occurs in post-launch (after that chunk's
        // layer launches and directly before the post-launch sync_event Record).
        let log = mock::stream_log();
        let r0_waits: Vec<usize> = log
            .iter()
            .enumerate()
            .filter_map(|(at, op)| {
                matches!(op, mock::StreamOp::Wait { stream, .. } if *stream == rank0_stream)
                    .then_some(at)
            })
            .collect();
        assert_eq!(r0_waits.len(), 2);
        let launches_before_first_wait = log[..r0_waits[0]]
            .iter()
            .filter(|op| {
                **op == mock::StreamOp::Launch {
                    stream: rank0_stream,
                }
            })
            .count();
        let launches_between_waits = log[r0_waits[0] + 1..r0_waits[1]]
            .iter()
            .filter(|op| {
                **op == mock::StreamOp::Launch {
                    stream: rank0_stream,
                }
            })
            .count();
        assert!(
            launches_before_first_wait >= 200 && launches_between_waits >= 100,
            "fast_d2h={fast_draft_sampling}: expected chunk 0+1 launches before wait 0 ({launches_before_first_wait}) and chunk 2 launches before wait 1 ({launches_between_waits})"
        );
        for &wait_at in &r0_waits {
            let sync_record = log[wait_at + 1..]
                .iter()
                .position(|op| {
                    matches!(op, mock::StreamOp::Record { stream, .. } if *stream == rank0_stream)
                })
                .map(|offset| wait_at + 1 + offset)
                .expect("post-launch sync event recorded after Wait");
            assert!(
                !log[wait_at + 1..sync_record].iter().any(|op| *op
                    == mock::StreamOp::Launch {
                        stream: rank0_stream
                    }),
                "fast_d2h={fast_draft_sampling}: no rank 0 launches between Wait and post-launch sync Record"
            );
        }

        // Error recovery: failing CopyPeer leaves generator resettable without deadlock.
        overlapped.reset().unwrap();
        mock::fail_once_with(Operation::CopyPeer, 700);
        assert!(
            overlapped
                .run_prefill_overlap(&prompt, 5, None, 0, false)
                .is_err()
        );
        overlapped.reset().unwrap();
        assert_eq!(overlapped.committed_positions().unwrap(), (-1, -1));
        overlapped.run_chunk(vec![1, 2, 3], Vec::new()).unwrap();
        assert_eq!(overlapped.committed_positions().unwrap(), (2, 2));
        serial.release().unwrap();
        overlapped.release().unwrap();
    }
}

#[test]
fn wave_q16_overlap_mtp_normed_embed_and_rank0_lookahead() {
    mock::reset();
    let directory = kernels();
    let qsa_dir = qsa_kernels();
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let embed_dir = embedding_directory();
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);

    // -------------------------------------------------------------------------
    // 1) Part A unit check: `BatchedMtpDrafter::prepare_normed_embeds` +
    //    `absorb_prefill_batched_no_drafts_prepared` produces bit-identical
    //    staged `MtpGlueInput` bytes, outputs, and positions vs un-prepared.
    // -------------------------------------------------------------------------
    {
        let ctx = context();
        let make_drafter = || {
            let opts = ExecutorOptions {
                mtp_head: true,
                external_lm_head: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_step_tokens: Some(256),
                qwen_prefill_last_logits: true,
                ..ple_options(&mtp_pkg, &glue_dir)
            };
            let host = opts.host_tensors.clone().unwrap();
            let mut exec = load_range(&ctx, &mtp_pkg, &directory, &opts).unwrap();
            exec.install_shared_lm_head(donor_lm_head(&ctx, &directory))
                .unwrap();
            super::mtp::BatchedMtpDrafter::new(exec, host).unwrap()
        };
        let mut plain = make_drafter();
        let mut prepared_drafter = make_drafter();
        let p0 = plain.admit().unwrap();
        let p1 = plain.admit().unwrap();
        let q0 = prepared_drafter.admit().unwrap();
        let q1 = prepared_drafter.admit().unwrap();
        let ids_a = [1i64, 2, 3, 4, 5, 6];
        let ids_b = [3i64, 4, 5, 6, 7];
        let multi_a: Vec<u16> = (0..ids_a.len() * HC_WIDTH)
            .map(|i| ((i * 17 + 3) & 0x3fff) as u16)
            .collect();
        let multi_b: Vec<u16> = (0..ids_b.len() * HC_WIDTH)
            .map(|i| ((i * 29 + 11) & 0x3fff) as u16)
            .collect();

        // Validation errors on mismatched prepared_embeds must fail cleanly
        // without rewinding or advancing base_positions.
        let bad_inputs = [super::mtp::DraftBatchInput {
            request: q0,
            next_token_ids: &ids_a,
            target_multi: super::mtp::TargetMulti::Host(&multi_a),
        }];
        assert!(
            prepared_drafter
                .absorb_prefill_batched_no_drafts_prepared(&bad_inputs, vec![])
                .is_err()
        );
        assert!(
            prepared_drafter
                .absorb_prefill_batched_no_drafts_prepared(&bad_inputs, vec![vec![0u16; 8]])
                .is_err()
        );
        assert_eq!(prepared_drafter.base_position(q0), -1);

        let plain_steps = plain
            .absorb_prefill_batched_no_drafts(&[
                super::mtp::DraftBatchInput {
                    request: p0,
                    next_token_ids: &ids_a,
                    target_multi: super::mtp::TargetMulti::Host(&multi_a),
                },
                super::mtp::DraftBatchInput {
                    request: p1,
                    next_token_ids: &ids_b,
                    target_multi: super::mtp::TargetMulti::Host(&multi_b),
                },
            ])
            .unwrap();
        let plain_staged_embed = plain.executor().staging.pending_block.as_slice().unwrap()
            [..(ids_a.len() + ids_b.len()) * HIDDEN_SIZE]
            .to_vec();

        let prepared_embeds = prepared_drafter
            .prepare_normed_embeds(&[&ids_a, &ids_b])
            .unwrap();
        let prep_steps = prepared_drafter
            .absorb_prefill_batched_no_drafts_prepared(
                &[
                    super::mtp::DraftBatchInput {
                        request: q0,
                        next_token_ids: &ids_a,
                        target_multi: super::mtp::TargetMulti::Host(&multi_a),
                    },
                    super::mtp::DraftBatchInput {
                        request: q1,
                        next_token_ids: &ids_b,
                        target_multi: super::mtp::TargetMulti::Host(&multi_b),
                    },
                ],
                prepared_embeds,
            )
            .unwrap();
        let prep_staged_embed = prepared_drafter
            .executor()
            .staging
            .pending_block
            .as_slice()
            .unwrap()[..(ids_a.len() + ids_b.len()) * HIDDEN_SIZE]
            .to_vec();

        assert_eq!(prep_staged_embed, plain_staged_embed);
        assert_eq!(prep_steps.len(), plain_steps.len());
        for (a, b) in prep_steps.iter().zip(&plain_steps) {
            assert_eq!(a.argmax, b.argmax);
        }
        assert_eq!(prepared_drafter.base_position(q0), plain.base_position(p0));
        assert_eq!(prepared_drafter.base_position(q1), plain.base_position(p1));
        assert_eq!(
            prepared_drafter.committed_position(q0).unwrap(),
            plain.committed_position(p0).unwrap()
        );
        assert_eq!(
            prepared_drafter.committed_position(q1).unwrap(),
            plain.committed_position(p1).unwrap()
        );
    }

    // -------------------------------------------------------------------------
    // 2) Part A + Part B end-to-end: `BatchedGenerator::prefill_overlapped_with_hint`
    //    with MTP drafter, covering:
    //    - `flattened` in {false, true}
    //    - `pp_peer_double_buffer` in {false, true} (Wave Q14 + Q16 ordering)
    //    - `fast_ple_stage` = true (PleGatherPool fused & copy paths)
    //    - Bit-identical outputs & staged host bytes vs un-hinted / serial
    //    - 0 B extra GPU VRAM across Rank 0, Rank 1, and Drafter
    // -------------------------------------------------------------------------
    let prompt: Vec<i64> = (0..26).map(|i| (i % 7) + 1).collect();
    let chunk0 = &prompt[0..9];
    let chunk1 = &prompt[9..18];
    let chunk2 = &prompt[18..26];
    let draft_count = 3usize;

    for (flattened, double_buffer) in [(false, false), (true, false), (false, true), (true, true)] {
        let make_stack = |overlap: bool, fast: bool, fast_ple: bool| {
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let r0 = load_range(
                ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    fast_ple_stage: fast_ple,
                    pp_peer_double_buffer: double_buffer && overlap,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    head_multi: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: fast,
                    qwen_prefill_last_logits: fast,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let d_opts = ExecutorOptions {
                mtp_head: true,
                external_lm_head: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                fast_pipeline_stage: fast,
                qwen_prefill_last_logits: fast,
                ..ple_options(&mtp_pkg, &glue_dir)
            };
            let d_host = d_opts.host_tensors.clone().unwrap();
            let mut d_exec = load_range(ctx1, &mtp_pkg, &directory, &d_opts).unwrap();
            d_exec
                .install_shared_lm_head(donor_lm_head(ctx1, &directory))
                .unwrap();
            let r0_stream = r0.stream.raw_handle();
            let r0_footprint = r0.footprint().total();
            let r1_footprint = r1.footprint().total();
            let d_footprint = d_exec.footprint().total();
            let drafter = super::mtp::BatchedMtpDrafter::new(d_exec, d_host).unwrap();
            let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            generator.set_overlap_prefill(overlap).unwrap();
            (
                generator,
                drafter,
                r0_stream,
                (r0_footprint, r1_footprint, d_footprint),
            )
        };

        let (mut baseline, mut base_drafter, _, base_fp) = make_stack(true, true, true);
        let (mut hinted, mut hinted_drafter, rank0_stream, hinted_fp) =
            make_stack(true, true, true);
        assert_eq!(
            hinted_fp, base_fp,
            "Wave Q16 must allocate 0 B extra GPU VRAM (flattened={flattened}, double_buffer={double_buffer})"
        );

        let b_req = baseline.admit().unwrap();
        let b_draft = base_drafter.admit().unwrap();
        let h_req = hinted.admit().unwrap();
        let h_draft = hinted_drafter.admit().unwrap();

        fn make_input<'a>(
            req: generate::BatchedRequest,
            dslot: Request,
            ids: &'a [i64],
            next_first: Option<i64>,
            want_drafts: bool,
        ) -> generate::PrefillStepInput<'a> {
            generate::PrefillStepInput {
                request: req,
                token_ids: ids,
                absorb: Some(generate::PrefillAbsorb {
                    drafter: dslot,
                    next_first,
                    want_drafts,
                }),
                skip_lm_head: next_first.is_some(),
            }
        }

        // Run un-hinted overlapped prefill (3 chunks + drain).
        let b0 = [make_input(b_req, b_draft, chunk0, Some(chunk1[0]), false)];
        let b1 = [make_input(b_req, b_draft, chunk1, Some(chunk2[0]), false)];
        let b2 = [make_input(b_req, b_draft, chunk2, None, true)];
        baseline
            .prefill_overlapped(Some(&mut base_drafter), &b0, flattened, draft_count)
            .unwrap();
        baseline
            .prefill_overlapped(Some(&mut base_drafter), &b1, flattened, draft_count)
            .unwrap();
        baseline
            .prefill_overlapped(Some(&mut base_drafter), &b2, flattened, draft_count)
            .unwrap();
        let base_staged_inputs = baseline.rank0_executor().staging.inputs.as_slice().unwrap()
            [..chunk2.len() * HC_WIDTH]
            .to_vec();
        let base_staged_ple = baseline
            .rank0_executor()
            .ple
            .as_ref()
            .unwrap()
            .staged
            .as_slice()
            .unwrap()[..chunk2.len() * PLE_EMBED]
            .to_vec();
        let base_out = baseline
            .prefill_drain(Some(&mut base_drafter), draft_count)
            .unwrap();
        assert_eq!(baseline.prefill_lookahead_hits(), 0);

        // Run hinted overlapped prefill (chunk 0 hints chunk 1, chunk 1 hints chunk 2, chunk 2 has no hint).
        let h0 = [make_input(h_req, h_draft, chunk0, Some(chunk1[0]), false)];
        let h1 = [make_input(h_req, h_draft, chunk1, Some(chunk2[0]), false)];
        let h2 = [make_input(h_req, h_draft, chunk2, None, true)];
        mock::clear_stream_log();
        hinted
            .prefill_overlapped_with_hint(
                Some(&mut hinted_drafter),
                &h0,
                flattened,
                draft_count,
                Some((h_req, chunk1)),
            )
            .unwrap();
        assert!(
            hinted.has_prefill_lookahead(),
            "chunk 0 with hint must populate lookahead cache"
        );
        assert_eq!(hinted.prefill_lookahead_hits(), 0);

        hinted
            .prefill_overlapped_with_hint(
                Some(&mut hinted_drafter),
                &h1,
                flattened,
                draft_count,
                Some((h_req, chunk2)),
            )
            .unwrap();
        assert_eq!(
            hinted.prefill_lookahead_hits(),
            1,
            "chunk 1 must hit chunk 0's lookahead cache"
        );
        assert!(
            hinted.has_prefill_lookahead(),
            "chunk 1 with hint must populate lookahead cache for chunk 2"
        );

        mock::clear_stream_log();
        hinted
            .prefill_overlapped_with_hint(
                Some(&mut hinted_drafter),
                &h2,
                flattened,
                draft_count,
                None,
            )
            .unwrap();
        assert_eq!(
            hinted.prefill_lookahead_hits(),
            2,
            "chunk 2 must hit chunk 1's lookahead cache"
        );
        assert!(!hinted.has_prefill_lookahead());

        if double_buffer {
            // Verify Wave Q14 + Q16 ordering: on chunk 2, Rank 0 Wait occurs in post_launch
            // after chunk 2 launches and before post-launch sync Record.
            let log = mock::stream_log();
            let wait_at = log
                .iter()
                .position(
                    |op| matches!(op, mock::StreamOp::Wait { stream, .. } if *stream == rank0_stream),
                )
                .expect("double-buffer chunk 2 must wait on peer copy event");
            let first_launch = log
                .iter()
                .position(|op| {
                    *op == mock::StreamOp::Launch {
                        stream: rank0_stream,
                    }
                })
                .expect("double-buffer chunk 2 must launch kernels");
            assert!(
                first_launch < wait_at,
                "Wave Q14+Q16: launches must precede post_launch Wait"
            );
        }

        let hinted_staged_inputs = hinted.rank0_executor().staging.inputs.as_slice().unwrap()
            [..chunk2.len() * HC_WIDTH]
            .to_vec();
        let hinted_staged_ple = hinted
            .rank0_executor()
            .ple
            .as_ref()
            .unwrap()
            .staged
            .as_slice()
            .unwrap()[..chunk2.len() * PLE_EMBED]
            .to_vec();
        assert_eq!(
            hinted_staged_inputs, base_staged_inputs,
            "flattened={flattened} double_buffer={double_buffer}: staged inputs must be bit-identical"
        );
        assert_eq!(
            hinted_staged_ple, base_staged_ple,
            "flattened={flattened} double_buffer={double_buffer}: staged PLE must be bit-identical"
        );

        let hinted_out = hinted
            .prefill_drain(Some(&mut hinted_drafter), draft_count)
            .unwrap();
        assert_eq!(
            hinted_out, base_out,
            "flattened={flattened} double_buffer={double_buffer}: outputs and drafts must be bit-identical"
        );
        assert_eq!(
            hinted.committed_positions(h_req).unwrap(),
            baseline.committed_positions(b_req).unwrap()
        );
        assert_eq!(
            hinted.rank0_ngram_context(h_req).unwrap(),
            baseline.rank0_ngram_context(b_req).unwrap()
        );
        assert_eq!(
            hinted_drafter.base_position(h_draft),
            base_drafter.base_position(b_draft)
        );
        assert_eq!(
            hinted_drafter.committed_position(h_draft).unwrap(),
            base_drafter.committed_position(b_draft).unwrap()
        );

        baseline.release(b_req).unwrap();
        hinted.release(h_req).unwrap();
    }

    // -------------------------------------------------------------------------
    // 3) Safety & fallback tests for lookahead misses / invalidation:
    //    - different tokens on next turn -> miss, bit-exact output
    //    - cancelled/released + re-admitted request (same slot index) -> miss, no stale data
    //    - preempted by another request -> miss, bit-exact output
    //    - drain clears lookahead
    //    - out-of-range speculative hint does not break chunk k
    // -------------------------------------------------------------------------
    {
        let make_gen = |overlap: bool| {
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let r0 = load_range(
                ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: true,
                    fast_ple_stage: true,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    fast_pipeline_stage: true,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            generator.set_overlap_prefill(overlap).unwrap();
            generator
        };

        let mut serial = make_gen(false);
        let mut generator = make_gen(true);

        // (a) Different token IDs on chunk 1 than hinted.
        let s_req = serial.admit().unwrap();
        let g_req = generator.admit().unwrap();
        let c0 = [1i64, 2, 3, 4, 5, 6];
        let hinted_c1 = [2i64, 3, 4, 5, 6, 7];
        let actual_c1 = [7i64, 6, 5, 4, 3, 2];
        let _ = serial.prefill_chunk(s_req, &c0).unwrap();
        let serial_tok = serial.prefill_chunk(s_req, &actual_c1).unwrap();

        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: g_req,
                    token_ids: &c0,
                    absorb: None,
                    skip_lm_head: true,
                }],
                false,
                0,
                Some((g_req, &hinted_c1)),
            )
            .unwrap();
        assert!(generator.has_prefill_lookahead());
        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: g_req,
                    token_ids: &actual_c1,
                    absorb: None,
                    skip_lm_head: false,
                }],
                false,
                0,
                None,
            )
            .unwrap();
        assert_eq!(
            generator.prefill_lookahead_hits(),
            0,
            "mismatched tokens must miss the lookahead cache"
        );
        let out = generator.prefill_drain(None, 0).unwrap();
        assert_eq!(out[0].0, serial_tok);
        assert_eq!(
            generator.rank0_ngram_context(g_req).unwrap(),
            serial.rank0_ngram_context(s_req).unwrap()
        );

        // (b) Out-of-range token in speculative hint must NOT fail chunk k, and drain clears cache.
        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: g_req,
                    token_ids: &c0,
                    absorb: None,
                    skip_lm_head: true,
                }],
                false,
                0,
                Some((g_req, &[-999, 1, 2])),
            )
            .unwrap();
        assert!(
            !generator.has_prefill_lookahead(),
            "invalid speculative hint must be silently dropped"
        );
        let _ = generator.prefill_drain(None, 0).unwrap();

        // (c) Release + re-admit (same slot index, new generation) invalidates lookahead.
        let _ = serial.release(s_req);
        generator.release(g_req).unwrap();
        let s_req2 = serial.admit().unwrap();
        let g_req2 = generator.admit().unwrap();
        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: g_req2,
                    token_ids: &c0,
                    absorb: None,
                    skip_lm_head: true,
                }],
                false,
                0,
                Some((g_req2, &hinted_c1)),
            )
            .unwrap();
        assert!(generator.has_prefill_lookahead());
        let _ = generator.prefill_drain(None, 0).unwrap();
        assert!(
            !generator.has_prefill_lookahead(),
            "prefill_drain must clear cached lookahead"
        );
        generator.release(g_req2).unwrap();

        // (d) Preemption by a second request: chunk 0 of req_a hints req_a's chunk 1,
        //     but req_b runs next -> miss, bit-exact output for req_b.
        let req_a = generator.admit().unwrap();
        let req_b = generator.admit().unwrap();
        let serial_b_tok = serial.prefill_chunk(s_req2, &actual_c1).unwrap();
        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: req_a,
                    token_ids: &c0,
                    absorb: None,
                    skip_lm_head: true,
                }],
                false,
                0,
                Some((req_a, &hinted_c1)),
            )
            .unwrap();
        assert!(generator.has_prefill_lookahead());
        generator
            .prefill_overlapped_with_hint(
                None,
                &[generate::PrefillStepInput {
                    request: req_b,
                    token_ids: &actual_c1,
                    absorb: None,
                    skip_lm_head: false,
                }],
                false,
                0,
                None,
            )
            .unwrap();
        assert_eq!(
            generator.prefill_lookahead_hits(),
            0,
            "preempting request must miss the lookahead cache"
        );
        let out_b = generator.prefill_drain(None, 0).unwrap();
        assert_eq!(out_b[0].0, serial_b_tok);
        generator.release(req_a).unwrap();
        generator.release(req_b).unwrap();
        serial.release(s_req2).unwrap();
    }
}

#[test]
fn wave_q17_share_rank1_qsa_step_scratch_with_mtp_drafter() {
    mock::reset();
    let directory = kernels();
    let qsa_dir = qsa_kernels();
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let gdn_only_pkg = tiny_package();
    let embed_dir = embedding_directory();
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);

    fn load_mtp_with_shared<'ctx>(
        ctx: &'ctx Context,
        mtp_pkg: &[u8],
        directory: &Directory,
        opts: &ExecutorOptions,
        shared: Option<SharedQsaStepScratch<'ctx>>,
    ) -> Result<Layer0Executor<'ctx>, ExecutorError> {
        let validated = ExecutionPackage::parse(mtp_pkg)
            .unwrap()
            .validate()
            .unwrap();
        Layer0Executor::load_validated_impl(ctx, validated, &directory.0, false, opts, 0.0, shared)
            .map(|(exec, _)| exec)
    }

    // -------------------------------------------------------------------------
    // 1) qwen_slim_scratch == false: shared_qsa_step_scratch() is None, 0 B delta.
    //    GDN-only executor with qwen_slim_scratch == true also returns None.
    // -------------------------------------------------------------------------
    {
        let ctx = context();
        let r1_off = load_range(
            &ctx,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                head_multi: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(256),
                max_step_tokens: Some(80),
                slots: Some(2),
                qwen_slim_scratch: false,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert!(
            r1_off.shared_qsa_step_scratch().is_none(),
            "shared_qsa_step_scratch() must be None when qwen_slim_scratch is false"
        );

        let d_opts_off = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(256),
            max_step_tokens: Some(80),
            slots: Some(2),
            qwen_slim_scratch: false,
            ..ple_options(&mtp_pkg, &glue_dir)
        };
        let d_plain = load_range(&ctx, &mtp_pkg, &directory, &d_opts_off).unwrap();
        let d_none = load_mtp_with_shared(&ctx, &mtp_pkg, &directory, &d_opts_off, None).unwrap();
        assert_eq!(d_plain.footprint(), d_none.footprint());
        assert!(d_none.shared_qsa_step_scratch().is_none());

        let gdn_only = load_range(
            &ctx,
            &gdn_only_pkg,
            &directory,
            &ExecutorOptions {
                max_context: Some(256),
                max_step_tokens: Some(80),
                slots: Some(2),
                qwen_slim_scratch: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        assert!(
            gdn_only.shared_qsa_step_scratch().is_none(),
            "GDN-only executor has no QSA step scratch to share"
        );
    }

    // -------------------------------------------------------------------------
    // 2) qwen_slim_scratch == true: exact VRAM reduction, actual allocation delta,
    //    pre-load DeviceMemory gate, identical device pointers, and Config A math.
    // -------------------------------------------------------------------------
    let max_ctx = 256usize;
    let flat = 80usize;
    let slots = 2usize;
    let expected_saved = QsaCaches::step_scratch_bytes(max_ctx, flat);
    assert_eq!(
        QsaCaches::step_scratch_bytes(262_144, 4096),
        2 * 4096 * qsa::ATTENTION_WIDTH + 4 * 4096 * (SELECTION_STRIDE + 262_144 / COMPRESS_RATIO),
        "Config A QSA step scratch formula check (1.078 GiB / 1.158 GB)"
    );
    assert_eq!(QsaCaches::step_scratch_bytes(262_144, 4096), 1_157_693_440);

    {
        mock::reset();
        let ctx_other = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx = Context::with_driver(mock::driver(), 1).unwrap();
        assert_ne!(ctx.raw_handle(), ctx_other.raw_handle());
        let r1 = load_range(
            &ctx,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                head_multi: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(max_ctx),
                max_step_tokens: Some(flat),
                slots: Some(slots),
                qwen_slim_scratch: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let exported = r1.shared_qsa_step_scratch().expect(
            "rank 1 with qwen_slim_scratch and QSA layers must export SharedQsaStepScratch",
        );
        assert_eq!(exported.max_context(), max_ctx);
        assert_eq!(exported.max_flat_rows(), flat);
        assert_eq!(exported.byte_len(), expected_saved);

        let d_opts = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(max_ctx),
            max_step_tokens: Some(flat),
            slots: Some(slots),
            qwen_slim_scratch: true,
            ..ple_options(&mtp_pkg, &glue_dir)
        };

        let before_unshared = mock::allocated_bytes();
        let d_unshared = load_mtp_with_shared(&ctx, &mtp_pkg, &directory, &d_opts, None).unwrap();
        let alloc_unshared = mock::allocated_bytes() - before_unshared;

        let before_shared = mock::allocated_bytes();
        let d_shared =
            load_mtp_with_shared(&ctx, &mtp_pkg, &directory, &d_opts, Some(exported)).unwrap();
        let alloc_shared = mock::allocated_bytes() - before_shared;

        // Footprint & actual device allocation savings must match exact step_scratch_bytes.
        assert_eq!(
            d_unshared.footprint().qsa_cache - d_shared.footprint().qsa_cache,
            expected_saved
        );
        assert_eq!(
            d_unshared.footprint().total() - d_shared.footprint().total(),
            expected_saved
        );
        assert_eq!(alloc_unshared - alloc_shared, expected_saved);
        assert_eq!(d_shared.footprint().allocated(), alloc_shared);
        assert_eq!(d_unshared.footprint().allocated(), alloc_unshared);
        assert_eq!(d_shared.footprint().weights, d_unshared.footprint().weights);
        assert_eq!(
            d_shared.footprint().gdn_state,
            d_unshared.footprint().gdn_state
        );
        assert_eq!(
            d_shared.footprint().qsa_scratch,
            d_unshared.footprint().qsa_scratch
        );
        assert_eq!(
            d_shared.footprint().step_scratch,
            d_unshared.footprint().step_scratch
        );

        // Layer 48's gated/selection/scores must point to the exact same device addresses as rank 1.
        let r1_qsa = r1
            .states
            .iter()
            .find_map(LayerPools::qsa)
            .expect("rank 1 QSA layer");
        let d_qsa = d_shared
            .states
            .iter()
            .find_map(LayerPools::qsa)
            .expect("drafter layer 48 QSA");
        assert_eq!(d_qsa.gated.address(), r1_qsa.gated.address());
        assert_eq!(d_qsa.selection.address(), r1_qsa.selection.address());
        assert_eq!(d_qsa.scores.address(), r1_qsa.scores.address());
        // Distinct per-slot KV/compressed/ring caches must still be independently allocated.
        assert_ne!(d_qsa.key.address(), r1_qsa.key.address());
        assert_ne!(d_qsa.value.address(), r1_qsa.value.address());
        assert_ne!(d_qsa.compressed.address(), r1_qsa.compressed.address());
        assert_ne!(d_qsa.ring.address(), r1_qsa.ring.address());

        // Pre-load VRAM check: when free memory fits shared drafter but not unshared,
        // unshared fails with DeviceMemory while shared succeeds.
        let tight_free = d_shared.footprint().total();
        mock::set_memory_info(tight_free, 64 << 30);
        let unshared_err = load_mtp_with_shared(&ctx, &mtp_pkg, &directory, &d_opts, None)
            .err()
            .unwrap();
        assert!(
            matches!(unshared_err, ExecutorError::DeviceMemory { .. }),
            "expected DeviceMemory when free fits only shared drafter, got {unshared_err:?}"
        );
        let _d_fits = load_mtp_with_shared(
            &ctx,
            &mtp_pkg,
            &directory,
            &d_opts,
            r1.shared_qsa_step_scratch(),
        )
        .unwrap();
        mock::set_memory_info(64 << 30, 64 << 30);

        // ---------------------------------------------------------------------
        // 3) Mismatch rejections (via both internal and public APIs).
        // ---------------------------------------------------------------------
        // (a) qwen_slim_scratch == false
        let mut bad_slim = d_opts.clone();
        bad_slim.qwen_slim_scratch = false;
        let err = load_mtp_with_shared(
            &ctx,
            &mtp_pkg,
            &directory,
            &bad_slim,
            r1.shared_qsa_step_scratch(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::InvalidBatch(ref m) if m.contains("qwen-slim-scratch")),
            "unexpected error for qwen_slim_scratch=false: {err:?}"
        );

        // (b) max_context mismatch
        let mut bad_ctx_len = d_opts.clone();
        bad_ctx_len.max_context = Some(128);
        let err = load_mtp_with_shared(
            &ctx,
            &mtp_pkg,
            &directory,
            &bad_ctx_len,
            r1.shared_qsa_step_scratch(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::InvalidBatch(ref m) if m.contains("max_context")),
            "unexpected error for max_context mismatch: {err:?}"
        );

        // (c) max_step_tokens / flat mismatch
        let mut bad_flat = d_opts.clone();
        bad_flat.max_step_tokens = Some(128);
        let err = load_mtp_with_shared(
            &ctx,
            &mtp_pkg,
            &directory,
            &bad_flat,
            r1.shared_qsa_step_scratch(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::InvalidBatch(ref m) if m.contains("max_flat_rows")),
            "unexpected error for max_flat_rows mismatch: {err:?}"
        );

        // (d) different CUDA Context
        let err = load_mtp_with_shared(
            &ctx_other,
            &mtp_pkg,
            &directory,
            &d_opts,
            r1.shared_qsa_step_scratch(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::InvalidBatch(ref m) if m.contains("CUDA context")),
            "unexpected error for different CUDA context: {err:?}"
        );

        // (e) Public `load_validated_with_shared_qsa_step` rejects mismatch cleanly.
        let validated_pub = ExecutionPackage::parse(&mtp_pkg)
            .unwrap()
            .validate()
            .unwrap();
        let pub_err = Layer0Executor::load_validated_with_shared_qsa_step(
            &ctx,
            validated_pub,
            &directory.0,
            &bad_flat,
            r1.shared_qsa_step_scratch(),
        )
        .err()
        .unwrap();
        assert!(
            matches!(pub_err, ExecutorError::InvalidBatch(ref m) if m.contains("max_flat_rows")),
            "public load_validated_with_shared_qsa_step mismatch error: {pub_err:?}"
        );
    }

    // -------------------------------------------------------------------------
    // 4) Sequential rank1 + drafter execution is bit-identical vs unshared.
    // -------------------------------------------------------------------------
    {
        let run_stack = |share_qsa: bool| {
            let ctx0: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
            let ctx1: &'static Context =
                Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
            let r0 = load_range(
                ctx0,
                &r0_pkg,
                &directory,
                &ExecutorOptions {
                    pipeline_payload: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    max_context: Some(max_ctx),
                    max_step_tokens: Some(flat),
                    slots: Some(slots),
                    qwen_slim_scratch: true,
                    ..ple_options(&r0_pkg, &embed_dir)
                },
            )
            .unwrap();
            let r1 = load_range(
                ctx1,
                &r1_pkg,
                &directory,
                &ExecutorOptions {
                    final_head: true,
                    head_multi: true,
                    qsa_kernels: Some(qsa_dir.0.clone()),
                    max_context: Some(max_ctx),
                    max_step_tokens: Some(flat),
                    slots: Some(slots),
                    qwen_slim_scratch: true,
                    ..ExecutorOptions::default()
                },
            )
            .unwrap();
            let d_opts = ExecutorOptions {
                mtp_head: true,
                external_lm_head: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(max_ctx),
                max_step_tokens: Some(flat),
                slots: Some(slots),
                qwen_slim_scratch: true,
                ..ple_options(&mtp_pkg, &glue_dir)
            };
            let d_host = d_opts.host_tensors.clone().unwrap();
            let shared = share_qsa.then(|| r1.shared_qsa_step_scratch().unwrap());
            let mut d_exec =
                load_mtp_with_shared(ctx1, &mtp_pkg, &directory, &d_opts, shared).unwrap();
            d_exec
                .install_shared_lm_head(r1.shared_lm_head().unwrap())
                .unwrap();
            let mut drafter = super::mtp::BatchedMtpDrafter::new(d_exec, d_host).unwrap();
            let mut generator = generate::BatchedGenerator::new(r0, r1).unwrap();
            let probe = generator.peer_access().unwrap();
            generator
                .configure_payload(generate::PpPeerRequest::On, Some(probe))
                .unwrap();
            generator.set_overlap_prefill(true).unwrap();

            let req = generator.admit().unwrap();
            let dslot = drafter.admit().unwrap();
            let prompt: Vec<i64> = (0..18).map(|i| (i % 7) + 1).collect();
            let c0 = &prompt[..9];
            let c1 = &prompt[9..];
            let in0 = [generate::PrefillStepInput {
                request: req,
                token_ids: c0,
                absorb: Some(generate::PrefillAbsorb {
                    drafter: dslot,
                    next_first: Some(c1[0]),
                    want_drafts: false,
                }),
                skip_lm_head: false,
            }];
            let in1 = [generate::PrefillStepInput {
                request: req,
                token_ids: c1,
                absorb: Some(generate::PrefillAbsorb {
                    drafter: dslot,
                    next_first: None,
                    want_drafts: true,
                }),
                skip_lm_head: false,
            }];
            generator
                .prefill_overlapped(Some(&mut drafter), &in0, false, 3)
                .unwrap();
            generator
                .prefill_overlapped(Some(&mut drafter), &in1, false, 3)
                .unwrap();
            let drained = generator.prefill_drain(Some(&mut drafter), 3).unwrap();
            let (first_tok, drafts0) = drained[0].clone();

            // Run a verify + draft round on the shared GPU 1 QSA step scratch.
            let verify_out = generator
                .verify_step(&[(req, i64::from(first_tok), &drafts0)])
                .unwrap();
            let accepted = verify_out[0].accepted.clone();
            let next_drafts = drafter
                .draft_next_round(
                    &[super::mtp::DraftNextInput {
                        request: dslot,
                        accepted: &accepted,
                        drafts: &drafts0,
                        verify_multi: verify_out[0].multi,
                    }],
                    3,
                )
                .unwrap();
            let pos = drafter.committed_position(dslot).unwrap();
            (first_tok, drafts0, accepted.emitted, next_drafts, pos)
        };

        let unshared = run_stack(false);
        let shared = run_stack(true);
        assert_eq!(
            shared, unshared,
            "shared rank-1/drafter QSA step scratch must produce bit-identical prefill, verify, and draft outputs"
        );
    }

    // -------------------------------------------------------------------------
    // 5) Drop-order safety: dropping rank 1 first OR drafter first leaves the
    //    surviving executor usable and frees cleanly with zero errors.
    // -------------------------------------------------------------------------
    for drop_rank1_first in [true, false] {
        let ctx = context();
        let mut r1 = load_range(
            &ctx,
            &r1_pkg,
            &directory,
            &ExecutorOptions {
                final_head: true,
                head_multi: true,
                qsa_kernels: Some(qsa_dir.0.clone()),
                max_context: Some(max_ctx),
                max_step_tokens: Some(flat),
                slots: Some(slots),
                qwen_slim_scratch: true,
                ..ExecutorOptions::default()
            },
        )
        .unwrap();
        let d_opts = ExecutorOptions {
            mtp_head: true,
            external_lm_head: true,
            qsa_kernels: Some(qsa_dir.0.clone()),
            max_context: Some(max_ctx),
            max_step_tokens: Some(flat),
            slots: Some(slots),
            qwen_slim_scratch: true,
            ..ple_options(&mtp_pkg, &glue_dir)
        };
        let d_host = d_opts.host_tensors.clone().unwrap();
        let mut d_exec = load_mtp_with_shared(
            &ctx,
            &mtp_pkg,
            &directory,
            &d_opts,
            r1.shared_qsa_step_scratch(),
        )
        .unwrap();
        d_exec
            .install_shared_lm_head(r1.shared_lm_head().unwrap())
            .unwrap();
        let mut drafter = super::mtp::MtpDrafter::new(d_exec, d_host).unwrap();

        if drop_rank1_first {
            drop(r1);
            let multi = vec![0u16; 3 * HC_WIDTH];
            let step = drafter.absorb(&[1, 2, 3], &multi).unwrap();
            assert_eq!(step.argmax.len(), 3);
            drop(drafter);
        } else {
            drop(drafter);
            let req = r1.acquire().unwrap();
            r1.initialize_fresh(req).unwrap();
            let input = DecodeRequest {
                request: req,
                tokens_bf16: vec![0u16; 3 * HC_WIDTH],
                token_ids: vec![1, 2, 3],
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            };
            let (out, _) = r1.step_generation_prompt(&[input], true, true).unwrap();
            assert_eq!(out.requests.len(), 1);
            r1.commit(req, 2).unwrap();
            r1.release(req).unwrap();
            drop(r1);
        }
    }
}

#[test]
fn qsa_prep_overlap_runs_index_prep_on_aux_stream_with_fork_join_and_error_recovery() {
    let ctx = context();
    let package = hybrid_package();
    let (directory, table, qsa) = (kernels(), ple_directory(), qsa_kernels());

    // 1. Default (`qsa_prep_overlap = false`): no moe_aux stream, sequential single-stream launches.
    let mut seq_exec = load_range(
        &ctx,
        &package,
        &directory,
        &hybrid_options(&package, &table, &qsa),
    )
    .unwrap();
    assert!(seq_exec.moe_aux.is_none());
    let seq_main = seq_exec.stream.raw_handle();
    let seq_req = seq_exec.acquire().unwrap();
    seq_exec.initialize(seq_req, &fresh_state()).unwrap();
    mock::clear_launches();
    mock::clear_stream_log();
    seq_exec
        .bench_step_generation(&[decode(seq_req, 5)])
        .unwrap();
    let seq_log = mock::stream_log();
    assert!(
        seq_log
            .iter()
            .all(|op| !matches!(op, mock::StreamOp::Wait { .. })),
        "qsa_prep_overlap=false must not fork/join any aux stream: {seq_log:?}"
    );
    assert!(
        seq_log.iter().all(|op| match *op {
            mock::StreamOp::Launch { stream } => stream == seq_main,
            _ => true,
        }),
        "qsa_prep_overlap=false must launch every kernel on main_stream: {seq_log:?}"
    );
    let seq_names: Vec<_> = mock::launches().into_iter().map(|l| l.name).collect();
    let qk_pos = seq_names
        .iter()
        .position(|n| n == "qsa_qk_norm_rope_cache_kernel")
        .expect("qsa_qk_norm_rope_cache_kernel");
    let prep_pos = seq_names
        .iter()
        .position(|n| n == "qsa_index_prep_kernel")
        .expect("qsa_index_prep_kernel");
    assert_eq!(prep_pos, qk_pos + 1);
    seq_exec.commit(seq_req, 1).unwrap();
    seq_exec.release(seq_req).unwrap();
    drop(seq_exec);

    // 2. Standalone `qsa_prep_overlap = true` (without `moe_zero_copy_overlap`) + `cuda_graph`:
    //    allocates moe_aux stream+events with 0 B extra cuBLAS workspace, overlaps qsa_index_prep
    //    on aux_stream against qsa_qk_norm_rope_cache on main_stream, captures/replays CUDA graph,
    //    stays sequential on prefill, and joins aux_stream even on launch failure.
    let mut ov_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_prep_overlap: true,
            cuda_graph: true,
            ..hybrid_options(&package, &table, &qsa)
        },
    )
    .unwrap();
    assert!(
        ov_exec.moe_aux_blas_workspace.is_none(),
        "standalone qsa_prep_overlap must not allocate moe_aux_blas_workspace"
    );
    let main_stream = ov_exec.stream.raw_handle();
    let aux = ov_exec.moe_aux.as_ref().expect("moe_aux present");
    let aux_stream = aux.stream.raw_handle();
    let fork_event = aux.fork_event.raw_handle();
    let join_event = aux.join_event.raw_handle();

    let req = ov_exec.acquire().unwrap();
    ov_exec.initialize(req, &fresh_state()).unwrap();
    mock::clear_launches();
    mock::clear_stream_log();
    let first = ov_exec.bench_step_generation(&[decode(req, 5)]).unwrap();
    assert!(first.graph.instantiate_seconds.is_some());
    assert!(!first.graph.replay);

    let log = mock::stream_log();
    let fork_idx = log
        .iter()
        .position(|op| {
            *op == mock::StreamOp::Record {
                stream: main_stream,
                event: fork_event,
            }
        })
        .expect("fork_event recorded on main_stream");
    assert_eq!(
        log.get(fork_idx + 1),
        Some(&mock::StreamOp::Wait {
            stream: aux_stream,
            event: fork_event,
        }),
        "aux_stream must wait on fork_event immediately after fork: {log:?}"
    );
    assert_eq!(
        log.get(fork_idx + 2),
        Some(&mock::StreamOp::Launch { stream: aux_stream }),
        "qsa_index_prep must launch on aux_stream: {log:?}"
    );
    assert_eq!(
        log.get(fork_idx + 3),
        Some(&mock::StreamOp::Launch {
            stream: main_stream,
        }),
        "qsa_qk_norm_rope_cache must launch on main_stream: {log:?}"
    );
    assert_eq!(
        log.get(fork_idx + 4),
        Some(&mock::StreamOp::Record {
            stream: aux_stream,
            event: join_event,
        }),
        "join_event must be recorded on aux_stream: {log:?}"
    );
    assert_eq!(
        log.get(fork_idx + 5),
        Some(&mock::StreamOp::Wait {
            stream: main_stream,
            event: join_event,
        }),
        "main_stream must wait on join_event: {log:?}"
    );

    let launches = mock::launches();
    let prep_idx = launches
        .iter()
        .position(|l| l.name == "qsa_index_prep_kernel")
        .expect("qsa_index_prep_kernel launched");
    let qk_idx = launches
        .iter()
        .position(|l| l.name == "qsa_qk_norm_rope_cache_kernel")
        .expect("qsa_qk_norm_rope_cache_kernel launched");
    assert_eq!(qk_idx, prep_idx + 1);

    // Graph replay emits zero eager launches.
    ov_exec.commit(req, 1).unwrap();
    mock::clear_launches();
    let second = ov_exec.bench_step_generation(&[decode(req, 5)]).unwrap();
    assert!(second.graph.replay);
    assert!(mock::launches().is_empty());

    // Error recovery: LaunchKernel failure on aux_stream (qsa_index_prep) MUST still join aux_stream.
    let err_step = QsaStep {
        tokens: 5,
        requests: 1,
        max_position: 4,
        max_context: ov_exec.qsa.as_ref().unwrap().max_context as u32,
        splits: 1,
        prefill: false,
        cuda_graph: true,
    };
    let err_ops = qsa::attention_ops_with_fast(&err_step, false, ov_exec.max_flat_rows).unwrap();
    let (
        qsa::Op::Launch {
            kernel: qk_k,
            m: qk_m,
            b: qk_b,
            n: qk_n,
            args: qk_args,
        },
        qsa::Op::Launch {
            kernel: prep_k,
            m: prep_m,
            b: prep_b,
            n: prep_n,
            args: prep_args,
        },
    ) = (&err_ops[1], &err_ops[2])
    else {
        panic!("expected qsa_qk_norm_rope_cache and qsa_index_prep at indices 1 and 2");
    };
    mock::clear_stream_log();
    mock::fail_once(Operation::LaunchKernel);
    let err = ov_exec.launch_qsa_prep_overlap(
        3,
        3,
        ov_exec.moe_aux.as_ref().unwrap(),
        (qk_k, *qk_m, *qk_b, *qk_n, qk_args),
        (prep_k, *prep_m, *prep_b, *prep_n, prep_args),
    );
    assert!(err.is_err(), "expected LaunchKernel failure on aux_stream");
    let err_log = mock::stream_log();
    assert!(
        err_log.contains(&mock::StreamOp::Record {
            stream: aux_stream,
            event: join_event,
        }) && err_log.contains(&mock::StreamOp::Wait {
            stream: main_stream,
            event: join_event,
        }),
        "aux_stream must still join back to main_stream on qsa_index_prep error: {err_log:?}"
    );

    // Prefill step (> 5 rows) must NOT fork/overlap.
    ov_exec.commit(req, 1).unwrap();
    mock::clear_stream_log();
    ov_exec.bench_step_prefill(&[decode(req, 8)]).unwrap();
    let prefill_log = mock::stream_log();
    assert!(
        prefill_log.iter().all(|op| match *op {
            mock::StreamOp::Launch { stream } => stream != aux_stream,
            mock::StreamOp::Record { event, .. } => event != fork_event && event != join_event,
            mock::StreamOp::Wait { .. } => false,
            _ => true,
        }),
        "prefill step must not fork/overlap qsa_index_prep: {prefill_log:?}"
    );
    ov_exec.commit(req, 7).unwrap();
    ov_exec.release(req).unwrap();
    drop(ov_exec);

    // 3. `kernel_timing = true` disables overlap so per-kernel events stay single-stream.
    let mut timed_exec = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            qsa_prep_overlap: true,
            kernel_timing: true,
            ..hybrid_options(&package, &table, &qsa)
        },
    )
    .unwrap();
    let timed_aux = timed_exec.moe_aux.as_ref().expect("moe_aux present");
    let timed_aux_stream = timed_aux.stream.raw_handle();
    let treq = timed_exec.acquire().unwrap();
    timed_exec.initialize(treq, &fresh_state()).unwrap();
    mock::clear_stream_log();
    timed_exec
        .bench_step_generation(&[decode(treq, 5)])
        .unwrap();
    let timed_log = mock::stream_log();
    assert!(
        timed_log.iter().all(|op| match *op {
            mock::StreamOp::Launch { stream } => stream != timed_aux_stream,
            _ => true,
        }),
        "kernel_timing=true must not launch qsa_index_prep on aux_stream: {timed_log:?}"
    );
    timed_exec.commit(treq, 1).unwrap();
    timed_exec.release(treq).unwrap();
    drop(timed_exec);

    // 4. Standalone `qsa_prep_overlap = true` with cuBLASLt allocates 0 B extra workspace.
    let cublas_pkg = package_with_gemm_weights();
    let cublas_exec = load_with(
        &ctx,
        &cublas_pkg,
        &directory,
        &ExecutorOptions {
            gemm: GemmBackend::MockCublas,
            qsa_prep_overlap: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(cublas_exec.moe_aux.is_some());
    assert!(
        cublas_exec.moe_aux_blas_workspace.is_none(),
        "standalone qsa_prep_overlap must not allocate 32 MiB moe_aux_blas_workspace even with cuBLASLt"
    );
}

#[test]
fn qwen_moe_m8_grid4_load_validation_and_backend_wiring() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let marlin_dir = marlin_kernels();
    let fast_dir = Directory::new();
    super::marlin_fast::write_mock_qwen_swiglu_pack(&fast_dir.0);

    // Rejects --qwen-moe-m8-grid4 without --marlin-moe-fast.
    let err = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            qwen_moe_m8_grid4: true,
            ..ExecutorOptions::default()
        },
    )
    .err()
    .expect("qwen_moe_m8_grid4 without marlin_moe_fast must fail");
    assert!(
        matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qwen-moe-m8-grid4")),
        "{err}"
    );

    // Wires m8_grid4=true into MarlinFastBackend when enabled.
    let exec = load_with(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            moe_backend: MoeBackend::Marlin,
            marlin_kernels: Some(marlin_dir.0.clone()),
            marlin_moe_fast: true,
            marlin_moe_fast_kernels: Some(fast_dir.0.clone()),
            qwen_moe_m8_grid4: true,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(exec.marlin_fast.as_ref().expect("marlin_fast").m8_grid4);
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
    let directory = gdn_cuda_kernels_v2(true, true);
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
fn wave_q27_extended_mtp_vram_gates_k8_dispatch_qsa_ring_and_rollback() {
    mock::reset();
    let legacy_layer0 = kernels();
    let k8_layer0 = kernels_with_k8();
    let legacy_gdn_cuda = gdn_cuda_kernels_v2(true, true);
    let k8_gdn_cuda = gdn_cuda_kernels_k8();
    let qsa_dir = qsa_kernels();
    let hybrid_pkg = hybrid_package_through(3, true);
    let embed_dir = embedding_directory();

    let ctx = context();
    let base_opts = |gdn_dir: &Directory, max_decode: Option<usize>| ExecutorOptions {
        pipeline_payload: true,
        gdn_kernels: GdnKernels::CudaWarp,
        gdn_decode_fast: true,
        gdn_cuda_kernels: Some(gdn_dir.0.clone()),
        qsa_kernels: Some(qsa_dir.0.clone()),
        max_context: Some(256),
        slots: Some(4),
        max_decode_tokens: max_decode,
        ..ple_options(&hybrid_pkg, &embed_dir)
    };

    // 1) 0 B extra VRAM invariant + legacy k5 pack compatibility when max_decode_tokens is None or Some(5).
    let exec_none = load_range(
        &ctx,
        &hybrid_pkg,
        &legacy_layer0,
        &base_opts(&legacy_gdn_cuda, None),
    )
    .unwrap();
    let exec_five = load_range(
        &ctx,
        &hybrid_pkg,
        &legacy_layer0,
        &base_opts(&legacy_gdn_cuda, Some(5)),
    )
    .unwrap();
    assert_eq!(exec_none.max_decode_tokens(), 5);
    assert_eq!(exec_five.max_decode_tokens(), 5);
    assert_eq!(
        exec_none.footprint(),
        exec_five.footprint(),
        "None and Some(5) must have 0 B VRAM delta"
    );

    // 2) Load-time gates for extended decode tokens (> 5).
    assert!(
        load_range(
            &ctx,
            &hybrid_pkg,
            &k8_layer0,
            &base_opts(&k8_gdn_cuda, Some(4))
        )
        .is_err()
    );
    assert!(
        load_range(
            &ctx,
            &hybrid_pkg,
            &k8_layer0,
            &base_opts(&k8_gdn_cuda, Some(9))
        )
        .is_err()
    );
    let mut no_fast = base_opts(&k8_gdn_cuda, Some(8));
    no_fast.gdn_decode_fast = false;
    assert!(
        load_range(&ctx, &hybrid_pkg, &k8_layer0, &no_fast).is_err(),
        "max_decode_tokens > 5 must require --gdn-decode-fast"
    );
    let mut legacy_gdn_mode = base_opts(&k8_gdn_cuda, Some(8));
    legacy_gdn_mode.gdn_kernels = GdnKernels::Legacy;
    legacy_gdn_mode.gdn_decode_fast = false;
    assert!(
        load_range(&ctx, &hybrid_pkg, &k8_layer0, &legacy_gdn_mode).is_err(),
        "max_decode_tokens > 5 must require cuda-* GDN kernels"
    );
    assert!(
        load_range(
            &ctx,
            &hybrid_pkg,
            &k8_layer0,
            &base_opts(&legacy_gdn_cuda, Some(8))
        )
        .is_err(),
        "max_decode_tokens > 5 must reject legacy gdn_cuda pack missing k8 kernels"
    );
    assert!(
        load_range(
            &ctx,
            &hybrid_pkg,
            &legacy_layer0,
            &base_opts(&k8_gdn_cuda, Some(8))
        )
        .is_err(),
        "max_decode_tokens > 5 must reject legacy layer0 pack missing k8 kernels"
    );

    // 3) Extended k8 executor: k8 dispatch, QSA ring snapshot deferral only for T > 5,
    //    partial-accept rollback for T = 6, 7, 8, and CUDA graph capture/replay.
    let mut k8_opts = base_opts(&k8_gdn_cuda, Some(8));
    k8_opts.cuda_graph = true;
    let mut exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &k8_opts).unwrap();
    assert_eq!(exec.max_decode_tokens(), 8);
    assert!(exec.footprint().gdn_state > exec_none.footprint().gdn_state);
    assert!(exec.footprint().ple_state > exec_none.footprint().ple_state);
    assert!(exec.footprint().qsa_cache > exec_none.footprint().qsa_cache);

    let req = exec.acquire().unwrap();
    exec.initialize_fresh(req).unwrap();

    // T = 5 decode step on k8 executor: uses k8 GDN/PLE stride-8 kernels, but NO QSA ring snapshot.
    mock::clear_launches();
    let (_, _) = exec.step_generation_timed(&[decode(req, 5)]).unwrap();
    let launches_5 = mock::launches();
    assert!(
        launches_5
            .iter()
            .any(|l| l.name == "gdn_conv_prepare_ba_k8_cuda")
    );
    assert!(launches_5.iter().any(|l| l.name == "gdn_recurrent_warp_k8"));
    assert!(
        launches_5
            .iter()
            .any(|l| l.name == "ple_short_conv_k8_kernel" || l.name == "ple_short_conv_kernel")
    );
    assert!(
        !launches_5
            .iter()
            .any(|l| l.name == "qsa_ring_snapshot_kernel"),
        "T <= 5 must NOT launch qsa_ring_snapshot_kernel"
    );
    exec.commit(req, 2).unwrap(); // committed_position = 2 (next first_pos = 3, pos % 4 == 3!)
    assert_eq!(exec.committed_position(req).unwrap(), 2);

    // T = 6, 7, 8 decode steps (covering pos % 4 == 3, 1, 2) + partial-accept rollback + graph replay!
    let mut saw_t8_replay = false;
    for (tokens, accept_idx) in [(6usize, 4usize), (7, 5), (8, 6), (8, 0), (8, 7)] {
        let before_pos = exec.committed_position(req).unwrap();
        mock::clear_launches();
        let (out, timing) = exec.step_generation_timed(&[decode(req, tokens)]).unwrap();
        assert_eq!(out.requests.len(), 1);
        let launches = mock::launches();
        if timing.graph.replay {
            if tokens == 8 {
                saw_t8_replay = true;
            }
        } else {
            assert!(
                launches
                    .iter()
                    .any(|l| l.name == "gdn_conv_prepare_ba_k8_cuda"),
                "T={tokens} must dispatch gdn_conv_prepare_ba_k8_cuda"
            );
            assert!(
                launches.iter().any(|l| l.name == "gdn_recurrent_warp_k8"),
                "T={tokens} must dispatch gdn_recurrent_warp_k8"
            );
            assert!(
                launches
                    .iter()
                    .any(|l| l.name == "qsa_ring_snapshot_kernel"),
                "T={tokens} (>5) must defer QSA ring via qsa_ring_snapshot_kernel"
            );
        }
        mock::clear_launches();
        exec.commit(req, accept_idx).unwrap();
        let commit_launches = mock::launches();
        assert!(
            commit_launches
                .iter()
                .any(|l| l.name == "gdn_restore_conv_kernel"),
            "commit on k8 executor must launch gdn_restore_conv_k8 (entry gdn_restore_conv_kernel)"
        );
        assert_eq!(
            exec.committed_position(req).unwrap(),
            before_pos + accept_idx as i64 + 1,
            "committed_position must advance by accepted + 1 for T={tokens}, accept={accept_idx}"
        );
    }
    assert!(
        saw_t8_replay,
        "repeated T=8 decode step must replay its CUDA graph"
    );

    // 3b) Exhaustive `ring_snapshots -> ring` D2D copy offset/length verification across
    //     `first_pos % 4 in {0, 1, 2, 3}` x `accepted in 0..=7`.
    let (ring_snap_base, ring_base, ring_bytes) = {
        let caches = exec
            .states
            .iter()
            .find_map(LayerPools::qsa)
            .expect("hybrid executor has a QSA layer");
        let snap = caches
            .ring_snapshots
            .as_ref()
            .expect("k8 QSA ring snapshots allocated");
        (
            snap.raw_address(),
            caches.ring.raw_address(),
            (exec.slots.len() * qsa::RING * qsa::INDEX_DIM * size_of::<u16>()) as u64,
        )
    };
    let slot_idx = req.slot_index();
    let elem_bytes = size_of::<u16>();
    for rem0 in 0usize..qsa::COMPRESS_RATIO {
        let first_pos = 8 + rem0;
        for accepted in 0usize..8 {
            exec.slots[slot_idx].position = (first_pos - 1) as i64;
            exec.slots[slot_idx].qsa_ring_max_written = (first_pos - 1) as i64;
            exec.step_generation_timed(&[decode(req, 8)]).unwrap();
            mock::clear_device_copies();
            exec.commit(req, accepted).unwrap();

            let ring_copies: Vec<(u64, u64, usize)> = mock::device_copies()
                .into_iter()
                .filter(|c| c.destination >= ring_base && c.destination < ring_base + ring_bytes)
                .map(|c| {
                    (
                        c.source - ring_snap_base,
                        c.destination - ring_base,
                        c.bytes,
                    )
                })
                .collect();

            let last_pos = first_pos + accepted;
            let rem = (last_pos + 1) % qsa::COMPRESS_RATIO;
            let expected: Vec<(u64, u64, usize)> = if rem > 0 {
                let start_k = (accepted + 1).saturating_sub(rem);
                (start_k..=accepted)
                    .map(|k| {
                        let pos = first_pos + k;
                        let src_off = ((slot_idx * exec.decode_slot_stride + k)
                            * qsa::INDEX_DIM
                            * elem_bytes) as u64;
                        let dst_off = ((slot_idx * qsa::RING + (pos % qsa::RING))
                            * qsa::INDEX_DIM
                            * elem_bytes) as u64;
                        (src_off, dst_off, qsa::INDEX_DIM * elem_bytes)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            assert_eq!(
                ring_copies, expected,
                "ring_snapshots -> ring D2D copies mismatch for first_pos={first_pos} (mod 4={rem0}), accepted={accepted}"
            );
            assert_eq!(
                exec.committed_position(req).unwrap(),
                last_pos as i64,
                "committed_position mismatch for first_pos={first_pos}, accepted={accepted}"
            );
        }
    }
    exec.release(req).unwrap();

    // 4) Full 7-draft (8-verify-token) BatchedMtpBackend roundtrip with c1_draft_count = Some(7),
    //    draft_count = 4, exercising c1 (7 drafts) -> c2 joiner (normalized to 4) -> c1 (7 drafts).
    let r0_pkg = hybrid_package_through(23, true);
    let r1_pkg = rank1_package();
    let (glue_dir, glue_records) = mtp_glue_directory();
    let mtp_pkg = mtp_package(&glue_records);
    let ctx0: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1: &'static Context =
        Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let r0 = load_range(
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
    let r1 = load_range(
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
    let mut d_exec = load_range(ctx1, &mtp_pkg, &k8_layer0, &d_opts).unwrap();
    d_exec
        .install_shared_lm_head(r1.shared_lm_head().unwrap())
        .unwrap();
    let drafter = super::mtp::BatchedMtpDrafter::new(d_exec, d_host).unwrap();
    let generator = generate::BatchedGenerator::new(r0, r1).unwrap();
    assert_eq!(generator.max_decode_tokens(), 8);
    assert_eq!(drafter.max_decode_tokens(), 8);

    use crate::serve::engine::{BatchBackend, BatchedMtpBackend};
    let mut backend = BatchedMtpBackend::new(generator, drafter, 4)
        .unwrap()
        .with_c1_draft_count(Some(7))
        .unwrap();
    assert_eq!(backend.draft_count(), 4);
    assert_eq!(backend.max_draft_count(), 7);
    assert!(backend.variable_draft_lengths());

    // c1 solo request gets 7 drafts after prefill and stays at 7 drafts across verify rounds.
    let slot_a = backend.admit().unwrap();
    let (tok_a, drafts_a) = backend
        .prefill_chunk_mtp(slot_a, &[1, 2, 3, 4], None, true)
        .unwrap();
    assert_eq!(drafts_a.len(), 7, "c1 prefill must propose 7 drafts");
    let out_c1 = backend
        .mtp_round(&[(slot_a, i64::from(tok_a), drafts_a)], &[])
        .unwrap();
    assert_eq!(
        out_c1[0].next_drafts.len(),
        7,
        "c1 verify round must propose 7 drafts"
    );
    let tok_a = *out_c1[0].emitted.last().unwrap();
    let drafts_a_7 = out_c1[0].next_drafts.clone();

    // c2 joiner arrives: gets 4 drafts, mixed [7, 4] batch normalizes to 4 and drafts 4 for both.
    let slot_b = backend.admit().unwrap();
    let (tok_b, drafts_b) = backend
        .prefill_chunk_mtp(slot_b, &[2, 3, 4, 5], None, true)
        .unwrap();
    assert_eq!(drafts_b.len(), 4, "c2 joiner prefill must propose 4 drafts");
    let out_c2 = backend
        .mtp_round(
            &[
                (slot_a, i64::from(tok_a), drafts_a_7),
                (slot_b, i64::from(tok_b), drafts_b),
            ],
            &[],
        )
        .unwrap();
    assert_eq!(
        out_c2[0].next_drafts.len(),
        4,
        "c2 round must drop slot A to 4 drafts"
    );
    assert_eq!(
        out_c2[1].next_drafts.len(),
        4,
        "c2 round must keep slot B at 4 drafts"
    );
    let tok_a = *out_c2[0].emitted.last().unwrap();
    let drafts_a_4 = out_c2[0].next_drafts.clone();

    // Release B -> back to c1: A verifies its 4 drafts and resumes drafting 7 drafts!
    backend.release(slot_b).unwrap();
    let out_back_c1 = backend
        .mtp_round(&[(slot_a, i64::from(tok_a), drafts_a_4)], &[])
        .unwrap();
    assert_eq!(
        out_back_c1[0].next_drafts.len(),
        7,
        "returning to c1 must restore 7 drafts"
    );
    backend.release(slot_a).unwrap();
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
    let r1 = load_range(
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
    let mut d_exec_serial = load_range(&ctx, &mtp_pkg, &k8_layer0, &d_opts_serial).unwrap();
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
    let mut d_exec_batched = load_range(&ctx, &mtp_pkg, &k8_layer0, &d_opts_batched).unwrap();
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
    let mut raw_exec = load_range(&ctx, &mtp_pkg, &k8_layer0, &d_opts_serial).unwrap();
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
    mock::reset();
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
    let mut exec = load_range(&ctx, &hybrid_pkg, &k8_layer0, &opts).unwrap();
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
mod parallel_qsa;
mod sampling;
mod slots;
