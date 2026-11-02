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
    let source = executor.states[0].gdn().unwrap().conv_snapshots.address()
        + (2 * CONV_HISTORY_ELEMENTS * 2) as u64;
    let destination = executor.states[0].gdn().unwrap().conv.address() + (CONV_DIM * 7 * 2) as u64;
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

    // Without kernel timing a step records only its start, the metadata fence and its end.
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
    assert_eq!(records, 3);
}

#[test]
fn timed_step_start_event_follows_input_staging() {
    // gpu_seconds must be launch work only: the start event is recorded after the
    // staging uploads and their metadata fence, not before host staging.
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
fn cuda_graph_captures_tuned_grouped_moe_and_alignment() {
    let ctx = context();
    let package = tiny_package();
    let directory = kernels();
    let options = ExecutorOptions {
        cuda_graph: true,
        ..write_moe_tuning(
            &directory,
            &[
                ("nvfp4_gate_up", 1, "grouped_m16_n32_k128_w4"),
                ("nvfp4_down", 1, "grouped_m16_n32_k128_w4"),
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
    assert_eq!(mock::launches().len(), 87);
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
    // 20 kernels (16 + two PLE kernels + MoE alignment + lm_argmax), 17 W8A16 and 2 x 2 MoE variants.
    assert_eq!(resolved, 20 + 17 + 4);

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
        17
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
    assert_eq!(launches.len(), 80);
    assert_eq!(launches[0].name, "nvfp4_gate_up_kernel");
    assert_eq!(launches[0].grid, [200, 1, 1]);
    assert_eq!(launches[20].name, "nvfp4_down_kernel");
    assert_eq!(launches[20].grid, [800, 1, 1]);
    assert_eq!(launches[40].grid, [48 * 200, 1, 1]);
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == "moe_align_block_size_kernel")
            .count(),
        20
    );
    assert_eq!(tuning.measurements.len(), 12);
    assert_eq!(tuning.entries.len(), 4);
    assert!(tuning.measurements.iter().all(|measurement| {
        let expected = if measurement.variant.starts_with("grouped_") {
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
    let mut tensors: Vec<_> = (0..=3_u32)
        .flat_map(|layer| {
            let mixer: &[TensorSpec] = if layer == 3 { QSA_TENSOR_SPECS } else { &[] };
            TENSOR_SPECS
                .iter()
                .filter(move |spec| !(layer == 3 && spec.name.starts_with("linear_attn.")))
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
    build_package(
        &tensors,
        &[
            "shape hybrid_decode 0-3 1 16 4".to_owned(),
            format!(
                "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight fp8e4m3 16,160 row-major {PLE_TABLE_FILE} 0 2560 {}",
                digest_hex(sha256(&ple_table()).as_bytes())
            ),
            "provenance layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight host-copy synthetic"
                .to_owned(),
        ],
    )
}

/// The QSA manifest with mock cubins, in its own directory like a `--set qsa` build.
fn qsa_kernels() -> Directory {
    let directory = Directory::new();
    let mut text = QSA_MANIFEST.to_owned();
    for spec in KernelManifest::parse_any(QSA_MANIFEST).unwrap().kernels {
        let image = format!("mock qsa cubin for {}", spec.cubin);
        text = text.replace(
            &digest_hex(&spec.sha256),
            &digest_hex(sha256(image.as_bytes()).as_bytes()),
        );
        std::fs::write(directory.0.join(&spec.cubin), image).unwrap();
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
    InitialState {
        layers: [false, false, false, true]
            .into_iter()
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
    executor.commit(request, 1).unwrap();
    // One conv restore per GDN layer plus the PLE history; nothing touches the QSA caches.
    let conv: Vec<_> = (0..3)
        .map(|layer| {
            executor.states[layer].gdn().unwrap().conv.address() + (2 * CONV_DIM * 7 * 2) as u64
        })
        .collect();
    let copies = mock::device_copies();
    assert_eq!(copies.len(), 4);
    assert_eq!(
        copies[..3]
            .iter()
            .map(|copy| copy.destination)
            .collect::<Vec<_>>(),
        conv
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
        ring_bf16: Vec::new(),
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
#[ignore = "set SM80_E1_DIR to the directory holding e1-range0-3-* references"]
fn real_e1_range0_3_references_parse_through_the_mock_hybrid_executor() {
    let directory = PathBuf::from(std::env::var_os("SM80_E1_DIR").unwrap());
    let ctx = context();
    let package = hybrid_package();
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
            directory.join(format!("e1-range0-3-{shape}.inputs.npz")),
            directory.join(format!("e1-range0-3-{shape}.npz")),
        )
        .unwrap();
        assert!(!report.vllm_envelope_passed);
        assert!(
            !report
                .failures
                .iter()
                .any(|failure| failure.contains("missing"))
        );
    }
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
    // 5 snapshot arrays per layer), and 3 event records, 2 waits and 1 elapsed-time read.
    assert_eq!(counts, [181, 181, 181]);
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
    assert_eq!(output.head.len(), 1);
    assert_eq!(output.head[0].sample_bf16.len(), 2 * HIDDEN_SIZE);
    assert_eq!(output.head[0].logits_bf16.len(), 2 * VOCAB_SIZE);
    assert_eq!(output.head[0].argmax.len(), 2);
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
