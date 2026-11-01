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
    let widths: Vec<_> = TENSOR_SPECS
        .iter()
        .map(|spec| spec.dtype.byte_width() as usize)
        .collect();
    let payloads: Vec<_> = widths.iter().map(|width| vec![0_u8; *width]).collect();
    let mut offsets = vec![0_usize; TENSOR_SPECS.len()];
    let mut file_bytes = 0_usize;
    for _ in 0..8 {
        let mut lines = vec![
            "sm80-exec/v2".to_owned(),
            "model synthetic".to_owned(),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint synthetic-shard {}", "00".repeat(32)),
            format!("kernel synthetic revision {}", "00".repeat(32)),
            "exporter synthetic revision".to_owned(),
            "shape gdn_decode 0 1 16 4".to_owned(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for spec in STATE_SPECS {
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
        lines.push(format!("tensor_count {}", TENSOR_SPECS.len()));
        for (index, spec) in TENSOR_SPECS.iter().enumerate() {
            lines.push(format!(
                "tensor {} {} 1 {} {} {} {}",
                spec.name,
                dtype(spec.dtype),
                layout(spec.layout),
                offsets[index],
                widths[index],
                digest_hex(sha256(&payloads[index]).as_bytes())
            ));
            lines.push(format!(
                "provenance {} copy synthetic.source.{index}",
                spec.name
            ));
        }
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
        let image = format!("mock cubin for {}", spec.cubin);
        text = text.replace(
            &digest_hex(&spec.sha256),
            &digest_hex(sha256(image.as_bytes()).as_bytes()),
        );
        std::fs::write(directory.0.join(&spec.cubin), image).unwrap();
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
    assert_eq!(output.requests.len(), batch);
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
    let source = executor.states.conv_snapshots.address() + (2 * CONV_HISTORY_ELEMENTS * 2) as u64;
    let destination = executor.states.conv.address() + (CONV_DIM * 7 * 2) as u64;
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
    assert_eq!(output.requests[0].request, first);
    assert_eq!(output.requests[0].snapshots.len(), 1);
    assert_eq!(output.requests[1].request, second);
    assert_eq!(output.requests[1].snapshots.len(), 3);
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
    assert_eq!(output.requests.len(), 1);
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

fn write_npz(path: &Path, arrays: Vec<(&str, TestNpy)>) {
    let mut bytes = Vec::new();
    let mut central = Vec::new();
    let mut count = 0_u16;
    for (name, array) in arrays {
        let name = format!("{name}.npy").into_bytes();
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
    write_npz(&directory.join("decode_000003.npz"), arrays);
}

#[test]
fn capture_mode_uses_spec_layout_and_one_token_parallel_step() {
    let ctx = context();
    let package = tiny_package();
    let kernels = kernels();
    let captures = Directory::new();
    write_spec_capture(&captures.0);
    let parsed = NpzFile::read(captures.0.join("decode_000003.npz")).unwrap();
    let requests = super::capture::read_requests(&parsed).unwrap();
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
