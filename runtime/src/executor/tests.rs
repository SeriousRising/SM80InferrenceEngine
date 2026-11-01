use std::sync::atomic::{AtomicUsize, Ordering};

use super::npz::NpzFile;
use super::*;
use crate::cuda::ffi::mock::{self, Operation};
use crate::execution_package::sha256;

static NEXT_DIRECTORY: AtomicUsize = AtomicUsize::new(0);
const REAL_MANIFEST: &str = include_str!("../../../docs/kernels-layer0.manifest.json");

struct Directory(PathBuf);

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
        Layout::W8a16Sm80V1 => "w8a16-sm80-v1",
        Layout::W8a16Sm80ScaleV1 => "w8a16-sm80-scale-v1",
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
        for spec in STATE_SPECS.iter().chain(PLE_STATE_SPECS) {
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
            text = text.replace(
                &digest_hex(&build.sha256),
                &digest_hex(sha256(image.as_bytes()).as_bytes()),
            );
            std::fs::write(directory.0.join(&build.cubin), image).unwrap();
        }
    }
    std::fs::write(directory.0.join("manifest.json"), text).unwrap();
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
    }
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
        ("silu_and_mul_kernel", [m, 1, 1]),
        ("bf16_gemm_kernel", [tiles, 80, 1]),
        ("bf16_gemm_kernel", [tiles, 1, 1]),
        ("moe_reduce_shared_gate_kernel", [m, 1, 1]),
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
    executor.commit(request, 2).unwrap();

    let slot = executor.slots[0];
    assert_eq!(slot.recurrent_index, 2);
    assert_eq!(slot.position, 3);
    assert!(!slot.pending_step);
    let copies = mock::device_copies();
    assert_eq!(copies.len(), 1);
    let source =
        executor.states[0].conv_snapshots.address() + (2 * CONV_HISTORY_ELEMENTS * 2) as u64;
    let destination = executor.states[0].conv.address() + (CONV_DIM * 7 * 2) as u64;
    assert_eq!(copies[0].source, source);
    assert_eq!(copies[0].destination, destination);
    assert_eq!(copies[0].bytes, CONV_HISTORY_ELEMENTS * 2);
    executor.step(&[decode(request, 1)]).unwrap();
    assert_eq!(
        executor.staging.recurrent_accepted.as_slice().unwrap()[0],
        3
    );
    mock::clear_device_copies();
    executor.commit(request, 0).unwrap();
    assert_eq!(mock::device_copies()[0].destination, destination);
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
        executor.scratch.output_compact[second.slot_index()],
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
fn timed_step_records_events_around_each_kernel_and_the_whole_step() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let mut executor = load(&ctx, &package, &directory);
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
    let calls = mock::calls();
    let launches: Vec<_> = calls
        .iter()
        .enumerate()
        .filter(|(_, operation)| **operation == Operation::LaunchKernel)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(launches.len(), 29);
    for launch in launches {
        assert_eq!(calls[launch - 2], Operation::EventRecord);
        assert_eq!(calls[launch - 1], Operation::EventCreate);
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
    let benchmark = executor.bench_step(&[decode]).unwrap();
    assert_eq!(benchmark.kernels.len(), 29);
    assert_eq!(benchmark.output_download_seconds, 0.0);
    assert!(!mock::calls().contains(&Operation::CopyDeviceToHost));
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
        &ExecutorOptions::default(),
    )
    .unwrap();
    assert!(report.passed);
    assert_eq!(report.timing.step.kernels.len(), 29);
    let benchmark = report.benchmark.unwrap();
    assert_eq!(benchmark.steps.len(), 2);
    assert!(benchmark.steps.iter().all(|step| step.kernels.len() == 29));
    assert_eq!(mock::launches().len(), 87);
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
    assert_eq!(mock::launches().len(), 29);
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

fn w8a16_launch(executor: &mut Layer0Executor<'_>, tokens: usize) -> mock::LaunchRecord {
    let request = executor.acquire().unwrap();
    mock::clear_launches();
    executor.step(&[decode(request, tokens)]).unwrap();
    executor.commit(request, 0).unwrap();
    executor.release(request).unwrap();
    mock::launches()
        .into_iter()
        .find(|launch| launch.name == "w8a16_gemm_kernel")
        .unwrap()
}

#[test]
fn cublas_backend_replaces_exactly_the_ten_triton_gemms_in_order() {
    let ctx = context();
    let package = package_with_gemm_weights();
    let directory = kernels();
    let options = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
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
    let options = write_tuning(
        &directory,
        &[(1, "n16_k512_w2"), (16, "default"), (48, "n32_k256_w4")],
    );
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
fn every_w8a16_variant_is_hash_checked_and_resolved_at_load() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    mock::clear_calls();
    let _executor = load(&ctx, &package, &directory);
    let resolved = mock::calls()
        .iter()
        .filter(|operation| **operation == Operation::ModuleGetFunction)
        .count();
    // 18 kernels (16 + the two PLE kernels) plus 17 W8A16 variants.
    assert_eq!(resolved, 18 + 17);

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
    assert_eq!(edit(&|_| {}).unwrap().kernels[5].variants.len(), 17);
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
    assert_eq!(launches.len(), 2 * 18 * (3 + 2));
    assert!(
        launches
            .iter()
            .all(|launch| launch.name == "w8a16_gemm_kernel")
    );
    assert_eq!(launches[0].grid, [1, 256, 1]);
    assert_eq!(launches[5].grid, [1, 1024, 1]);
    assert_eq!(launches[90].grid, [3, 256, 1]);
    assert_eq!(tuning.measurements.len(), 36);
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
    executor.commit(request, 1).unwrap();
    let copies = mock::device_copies();
    // One conv restore per layer, then the accepted PLE snapshot into slot 0's state.
    assert_eq!(copies.len(), 4);
    let ple = executor.ple.as_ref().unwrap();
    assert_eq!(
        copies[3].source,
        ple.snapshots.address() + (PLE_STATE_ELEMENTS * 2) as u64
    );
    assert_eq!(
        copies[3].destination,
        ple.state.address() + (PLE_STATE_ELEMENTS * 2) as u64
    );
    assert_eq!(copies[3].bytes, PLE_STATE_ELEMENTS * 2);
    // Tokens 100 and 101 were accepted.
    assert_eq!(executor.slots[0].ngram_context, [100, 101]);
    assert_eq!(executor.slots[0].position, 2);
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
        executor.states[0].recurrent.address(),
        executor.states[1].recurrent.address()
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
    assert_eq!(mock::launches().len(), 3 * 29 + 3);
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
        &options,
    )
    .unwrap();
    assert!(report.passed);
    assert_eq!(report.timing.step.kernels.len(), 3 * 29 + 3);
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
    let kernels = kernels();
    let options = ExecutorOptions {
        host_dir: Some(variable("SM80_PLE_DIR")),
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
