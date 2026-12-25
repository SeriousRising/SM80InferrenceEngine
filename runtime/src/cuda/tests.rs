use super::ffi::mock::{self, Operation};
use super::{
    CaptureMode, CaptureStatus, Context, CudaError, Driver, GraphUpdateResult, LaunchConfig, Result,
};

fn context() -> Context {
    mock::reset();
    Context::with_driver(mock::driver(), 0).unwrap()
}

#[test]
fn device_views_keep_the_owner_and_bound_kernel_and_copy_offsets() {
    let ctx = context();
    let stream = ctx.stream().unwrap();
    let owner = ctx.allocate::<u16>(24).unwrap();
    let base = owner.raw_address();
    let view = owner.view(5, 12).unwrap();
    let nested = view.share().view(2, 4).unwrap();
    assert_eq!(nested.raw_address(), base + 14);
    assert_eq!(nested.byte_len(), 8);
    assert!(owner.view(3, 0).is_err());
    assert!(view.view(9, 4).is_err());
    assert!(view.view(usize::MAX, 1).is_err());
    assert!(nested.as_arg_at(4).is_err());
    assert!(stream.copy_device_bytes(&owner, 12, &nested, 0, 6).is_err());
    let mut data = ctx.allocate_pinned::<u16>(4).unwrap();
    data.as_mut_slice()
        .unwrap()
        .copy_from_slice(&[23, 41, 59, 79]);
    stream.copy_from_host(&data, &nested).unwrap();
    assert_eq!(mock::uploads().last().unwrap().destination, base + 14);
    owner.free().unwrap();
    let read = ctx.allocate_pinned::<u16>(4).unwrap();
    mock::queue_download_contents(
        base + 14,
        data.as_slice()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    stream.copy_to_host_range_len(&view, 2, &read, 4).unwrap();
    assert_eq!(read.as_slice().unwrap(), &[23, 41, 59, 79]);
    drop(view);
    drop(nested);
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|&&v| v == Operation::MemoryFree)
            .count(),
        1
    );
}

#[test]
fn peer_access_probe_and_prefix_copy_go_through_the_driver() {
    let context = context();
    // The mock has two devices; a device cannot peer with itself.
    assert!(context.can_access_peer(1).unwrap());
    assert!(!context.can_access_peer(0).unwrap());
    assert!(matches!(
        context.can_access_peer(2),
        Err(CudaError::InvalidDevice {
            ordinal: 2,
            count: 2
        })
    ));
    let peer = Context::with_driver(mock::driver(), 1).unwrap();
    context.enable_peer_access(&peer).unwrap();
    let calls = mock::calls();
    assert!(calls.contains(&Operation::DeviceCanAccessPeer));
    assert!(calls.contains(&Operation::ContextEnablePeerAccess));

    // Enabling twice is fine: the driver answers
    // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED (704), which counts as success.
    mock::fail_once_with(Operation::ContextEnablePeerAccess, 704);
    context.enable_peer_access(&peer).unwrap();
    mock::fail_once(Operation::ContextEnablePeerAccess);
    assert!(context.enable_peer_access(&peer).is_err());

    // A peer range copy goes through cuMemcpyPeerAsync with exact bounds.
    let peer_stream = peer.stream().unwrap();
    let source = context.allocate::<u16>(8).unwrap();
    let destination = peer.allocate::<u16>(8).unwrap();
    peer_stream
        .copy_peer_range(&source, &context, 2, &destination, 1, 4)
        .unwrap();
    let copies = mock::peer_copies();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].bytes, 8);
    assert!(matches!(
        peer_stream.copy_peer_range(&source, &context, 6, &destination, 0, 4),
        Err(CudaError::InvalidLength { .. })
    ));
    assert!(matches!(
        peer_stream.copy_peer_range(&source, &context, 0, &destination, 0, 0),
        Err(CudaError::InvalidLength { .. })
    ));
    assert_eq!(
        mock::peer_copies().len(),
        1,
        "rejected copies never enqueue"
    );

    let stream = context.stream().unwrap();
    let host = context.allocate_pinned::<u16>(8).unwrap();
    let device = context.allocate::<u16>(8).unwrap();
    stream
        .copy_from_host_prefix_async(&host, &device, 3)
        .unwrap();
    assert!(matches!(
        stream.copy_from_host_prefix_async(&host, &device, 9),
        Err(CudaError::InvalidLength { .. })
    ));
    assert!(matches!(
        stream.copy_from_host_prefix_async(&host, &device, 0),
        Err(CudaError::InvalidLength { .. })
    ));
}

#[test]
fn host_slice_offset_copies_validate_bounds_and_transfer_bytes() {
    mock::reset();
    let context = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = context.stream().unwrap();

    // H2D slice at element offset for f32.
    let device_f32 = context.allocate::<f32>(8).unwrap();
    mock::clear_uploads();
    mock::enable_upload_contents();
    let payload = [1.5f32, -2.25f32, 3.0f32];
    stream
        .copy_from_host_slice_at_async(&payload, &device_f32, 4)
        .unwrap();
    let uploads = mock::uploads();
    assert_eq!(uploads.len(), 1);
    assert_eq!(uploads[0].destination, device_f32.address() + 4 * 4);
    assert_eq!(uploads[0].bytes, 3 * 4);
    let expected_bytes: Vec<u8> = payload.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(mock::upload_contents(), vec![expected_bytes]);

    // Empty and out-of-bounds H2D slices are rejected.
    assert!(matches!(
        stream.copy_from_host_slice_at_async(&[], &device_f32, 0),
        Err(CudaError::InvalidLength { .. })
    ));
    assert!(matches!(
        stream.copy_from_host_slice_at_async(&payload, &device_f32, 6),
        Err(CudaError::InvalidLength { .. })
    ));

    // DtoH slice at element offset for i32.
    let device_i32 = context.allocate::<i32>(8).unwrap();
    let expected = [42i32, 99, 7];
    let queued: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    mock::clear_uploads();
    mock::queue_download_contents(device_i32.address() + 2 * 4, queued);
    let mut dst = [0i32; 3];
    stream
        .copy_to_host_slice_async(&device_i32, 2, &mut dst)
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(dst, expected);

    // Empty and out-of-bounds DtoH slices are rejected.
    let mut empty = [0i32; 0];
    assert!(matches!(
        stream.copy_to_host_slice_async(&device_i32, 0, &mut empty),
        Err(CudaError::InvalidLength { .. })
    ));
    assert!(matches!(
        stream.copy_to_host_slice_async(&device_i32, 6, &mut dst),
        Err(CudaError::InvalidLength { .. })
    ));
}

fn expect_driver_error<T>(result: Result<T>, expected: &'static str) {
    match result {
        Err(CudaError::Driver {
            operation,
            code: 999,
            name,
            description,
        }) => {
            assert_eq!(operation, expected);
            assert_eq!(name, "MOCK_ERROR");
            assert_eq!(description, "mock failure");
        }
        _ => panic!("expected {expected} driver error"),
    }
}

fn position(operation: Operation) -> usize {
    mock::calls()
        .iter()
        .position(|candidate| *candidate == operation)
        .unwrap_or_else(|| panic!("missing {operation:?}"))
}

#[test]
fn graph_capture_instantiate_launch_and_destroy() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<f32>(16).unwrap();
    let config = LaunchConfig::new([3, 2, 1], [32, 1, 1], 64);
    mock::clear_calls();

    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Active);
    stream
        .launch(&function, config, &[buffer.as_arg()])
        .unwrap();
    let graph = stream.end_capture().unwrap();
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);

    assert_eq!(graph.node_count().unwrap(), 1);
    let nodes = graph.kernel_nodes().unwrap();
    assert_eq!(nodes.len(), 1);
    assert_eq!(graph.kernel_node_config(nodes[0]).unwrap(), config);

    let exec = graph.instantiate().unwrap();
    // The template can drop once instantiated; the exec launches on its own.
    drop(graph);
    stream.launch_graph(&exec).unwrap();
    assert_eq!(mock::graph_launch_count(), 1);
    drop(exec);

    let calls = mock::calls();
    for operation in [
        Operation::StreamBeginCapture,
        Operation::StreamEndCapture,
        Operation::GraphGetNodes,
        Operation::GraphNodeGetType,
        Operation::GraphKernelNodeGetParams,
        Operation::GraphInstantiate,
        Operation::GraphDestroy,
        Operation::GraphLaunch,
        Operation::GraphExecDestroy,
    ] {
        assert!(
            calls.contains(&operation),
            "missing {operation:?} in {calls:?}"
        );
    }
    assert!(
        position(Operation::StreamBeginCapture) < position(Operation::LaunchKernel)
            && position(Operation::LaunchKernel) < position(Operation::StreamEndCapture),
        "{calls:?}"
    );
}

#[test]
fn graph_exec_kernel_params_and_update() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<f32>(16).unwrap();

    stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
    stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 32),
            &[buffer.as_arg()],
        )
        .unwrap();
    let graph = stream.end_capture().unwrap();
    let nodes = graph.kernel_nodes().unwrap();
    let exec = graph.instantiate().unwrap();

    let updated = LaunchConfig::new([7, 1, 1], [64, 1, 1], 128);
    exec.set_kernel_node_launch(nodes[0], &function, updated, &[buffer.as_arg()])
        .unwrap();
    // The mock stores exec params in its captured node list.
    assert_eq!(
        mock::captured_launches()[0].grid,
        [7, 1, 1],
        "set_kernel_node_launch did not reach the driver"
    );
    assert_eq!(exec.update(&graph).unwrap(), GraphUpdateResult::Success);
    assert!(mock::calls().contains(&Operation::GraphExecKernelNodeSetParams));
    assert!(mock::calls().contains(&Operation::GraphExecUpdate));
}

#[test]
fn graph_capture_errors_propagate() {
    const CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: i32 = 901;
    let context = context();
    let stream = context.stream().unwrap();
    mock::fail_once(Operation::StreamBeginCapture);
    expect_driver_error(
        stream.begin_capture(CaptureMode::ThreadLocal),
        "cuStreamBeginCapture",
    );
    assert!(!context.is_capturing());
    stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
    assert!(context.is_capturing());
    mock::fail_once_with(
        Operation::StreamEndCapture,
        CUDA_ERROR_STREAM_CAPTURE_INVALIDATED,
    );
    assert!(matches!(
        stream.end_capture(),
        Err(CudaError::Driver {
            operation: "cuStreamEndCapture",
            code: CUDA_ERROR_STREAM_CAPTURE_INVALIDATED,
            ..
        })
    ));
    assert!(!context.is_capturing());
}

#[test]
fn capture_tracking_clears_when_streams_close() {
    let context = context();
    let stream = context.stream().unwrap();
    let other = context.stream().unwrap();
    stream.begin_capture(CaptureMode::Relaxed).unwrap();
    other.begin_capture(CaptureMode::Relaxed).unwrap();

    stream.close().unwrap();
    assert!(context.is_capturing());
    drop(other);
    assert!(!context.is_capturing());
}

#[test]
fn missing_library_is_a_typed_error() {
    let result = Driver::load_library("/definitely/missing/libcuda.so.1");
    assert!(matches!(
        result,
        Err(CudaError::LibraryLoad { library, .. })
            if library == "/definitely/missing/libcuda.so.1"
    ));
}

#[test]
fn dropped_buffer_is_freed_only_after_post_launch_fence() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<f32>(16).unwrap();
    mock::clear_calls();

    stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 32),
            &[buffer.as_arg()],
        )
        .unwrap();
    let completion = stream.record_event().unwrap();
    drop(buffer);
    assert!(!mock::calls().contains(&Operation::MemoryFree));

    completion.synchronize().unwrap();
    let calls = mock::calls();
    let launch = position(Operation::LaunchKernel);
    let record = position(Operation::EventRecord);
    let free = position(Operation::MemoryFree);
    assert!(launch < record && record < free, "{calls:?}");
}

#[test]
fn explicit_free_of_in_flight_buffer_is_deferred() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<u8>(8).unwrap();
    stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 1),
            &[buffer.as_arg()],
        )
        .unwrap();
    let completion = stream.record_event().unwrap();
    mock::clear_calls();

    buffer.free().unwrap();
    assert!(!mock::calls().contains(&Operation::MemoryFree));
    completion.synchronize().unwrap();
    assert!(mock::calls().contains(&Operation::MemoryFree));
}

#[test]
fn failed_event_record_still_retains_launch_buffers() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<u32>(4).unwrap();
    stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 1),
            &[buffer.as_arg()],
        )
        .unwrap();
    mock::fail_once(Operation::EventRecord);
    expect_driver_error(stream.record_event(), "cuEventRecord");
    drop(buffer);
    assert!(!mock::calls().contains(&Operation::MemoryFree));
    mock::clear_calls();

    stream.synchronize().unwrap();
    assert!(mock::calls().contains(&Operation::MemoryFree));
}

#[test]
fn submissions_record_no_events_and_events_are_reused() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let buffer = context.allocate::<u16>(8).unwrap();
    mock::clear_calls();
    for _ in 0..3 {
        stream
            .launch(
                &function,
                LaunchConfig::one_dimensional(1, 1),
                &[buffer.as_arg()],
            )
            .unwrap();
        stream.copy_device_range(&buffer, 0, &buffer, 4, 4).unwrap();
        stream.record_event().unwrap().synchronize().unwrap();
    }
    let count = |operation| {
        mock::calls()
            .iter()
            .filter(|call| **call == operation)
            .count()
    };
    assert_eq!(count(Operation::EventCreate), 1);
    assert_eq!(count(Operation::EventRecord), 3);
    assert_eq!(count(Operation::EventDestroy), 0);
    stream.close().unwrap();
    assert_eq!(count(Operation::EventDestroy), 1);
}

#[test]
fn pinned_buffer_is_inaccessible_until_copy_completes() {
    let context = context();
    let stream = context.stream().unwrap();
    let mut host = context.allocate_pinned::<f32>(4).unwrap();
    host.as_mut_slice().unwrap().copy_from_slice(&[1.0; 4]);
    let device = context.allocate::<f32>(4).unwrap();
    mock::fail_once(Operation::EventSynchronize);

    expect_driver_error(stream.copy_from_host(&host, &device), "cuEventSynchronize");
    assert_eq!(host.as_slice().err(), Some(CudaError::HostInFlight));
    stream.synchronize().unwrap();
    assert_eq!(host.as_slice().unwrap(), [1.0; 4]);
}

#[test]
fn shared_pinned_reads_stay_in_flight_until_the_last_event_completes() {
    let context = context();
    let stream = context.stream().unwrap();
    let mut host = context.allocate_pinned::<u8>(8).unwrap();
    host.as_mut_slice().unwrap().copy_from_slice(&[7; 8]);
    let first = context.allocate::<u16>(4).unwrap();
    let second = context.allocate::<u16>(4).unwrap();

    stream.copy_from_host_bytes_async(&host, 0, &first).unwrap();
    let first_done = stream.record_event().unwrap();
    stream
        .copy_from_host_bytes_async(&host, 0, &second)
        .unwrap();
    let second_done = stream.record_event().unwrap();

    first_done.synchronize().unwrap();
    assert_eq!(host.as_slice().err(), Some(CudaError::HostInFlight));
    assert_eq!(host.as_mut_slice().err(), Some(CudaError::HostInFlight));
    second_done.synchronize().unwrap();
    assert_eq!(host.as_slice().unwrap(), [7; 8]);
}

#[test]
fn copies_and_launches_validate_dimensions() {
    let context = context();
    let stream = context.stream().unwrap();
    let module = context.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let host = context.allocate_pinned::<f32>(2).unwrap();
    let device = context.allocate::<f32>(3).unwrap();

    assert!(matches!(
        stream.copy_from_host(&host, &device),
        Err(CudaError::InvalidLength { what: "copy", .. })
    ));
    assert!(matches!(
        stream.launch(&function, LaunchConfig::one_dimensional(0, 1), &[]),
        Err(CudaError::InvalidLaunch(_))
    ));
    assert!(matches!(
        context.allocate::<f32>(0),
        Err(CudaError::InvalidLength { what: "buffer", .. })
    ));
}

#[test]
fn construction_errors_propagate() {
    for operation in [
        Operation::Init,
        Operation::DeviceGetCount,
        Operation::DeviceGet,
        Operation::DeviceGetAttribute,
        Operation::ContextCreate,
    ] {
        mock::reset();
        mock::fail_once(operation);
        let expected = match operation {
            Operation::Init => "cuInit",
            Operation::DeviceGetCount => "cuDeviceGetCount",
            Operation::DeviceGet => "cuDeviceGet",
            Operation::DeviceGetAttribute => "cuDeviceGetAttribute",
            Operation::ContextCreate => "cuCtxCreate",
            _ => unreachable!(),
        };
        expect_driver_error(Context::with_driver(mock::driver(), 0), expected);
    }
}

#[test]
fn allocation_module_and_stream_creation_errors_propagate() {
    for (operation, expected) in [
        (Operation::StreamCreate, "cuStreamCreate"),
        (Operation::MemoryAllocate, "cuMemAlloc"),
        (Operation::MemoryAllocateHost, "cuMemAllocHost"),
        (Operation::ModuleLoadData, "cuModuleLoadData"),
    ] {
        let context = context();
        mock::fail_once(operation);
        match operation {
            Operation::StreamCreate => expect_driver_error(context.stream(), expected),
            Operation::MemoryAllocate => expect_driver_error(context.allocate::<f32>(4), expected),
            Operation::MemoryAllocateHost => {
                expect_driver_error(context.allocate_pinned::<f32>(4), expected)
            }
            Operation::ModuleLoadData => {
                expect_driver_error(context.load_module(b"module"), expected)
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn launch_event_and_copy_errors_propagate() {
    for (operation, expected) in [
        (Operation::EventCreate, "cuEventCreate"),
        (Operation::EventRecord, "cuEventRecord"),
        (Operation::EventSynchronize, "cuEventSynchronize"),
        (Operation::StreamSynchronize, "cuStreamSynchronize"),
        (Operation::EventElapsedTime, "cuEventElapsedTime"),
        (Operation::ModuleGetFunction, "cuModuleGetFunction"),
        (Operation::LaunchKernel, "cuLaunchKernel"),
        (Operation::CopyHostToDevice, "cuMemcpyHtoDAsync"),
        (Operation::CopyDeviceToHost, "cuMemcpyDtoHAsync"),
    ] {
        let context = context();
        let stream = context.stream().unwrap();
        let module = context.load_module(b"module").unwrap();
        mock::fail_once(operation);
        match operation {
            Operation::EventCreate => expect_driver_error(stream.record_event(), expected),
            Operation::EventRecord => expect_driver_error(stream.record_event(), expected),
            Operation::EventSynchronize => {
                let event = stream.record_event().unwrap();
                expect_driver_error(event.synchronize(), expected);
            }
            Operation::StreamSynchronize => expect_driver_error(stream.synchronize(), expected),
            Operation::EventElapsedTime => {
                let start = stream.record_event().unwrap();
                let end = stream.record_event().unwrap();
                expect_driver_error(start.elapsed_time(&end), expected);
            }
            Operation::ModuleGetFunction => {
                expect_driver_error(module.get_function("kernel"), expected)
            }
            Operation::LaunchKernel => {
                let function = module.get_function("kernel").unwrap();
                expect_driver_error(
                    stream.launch(&function, LaunchConfig::one_dimensional(1, 1), &[]),
                    expected,
                );
            }
            Operation::CopyHostToDevice => {
                let host = context.allocate_pinned::<f32>(4).unwrap();
                let device = context.allocate::<f32>(4).unwrap();
                expect_driver_error(stream.copy_from_host(&host, &device), expected);
            }
            Operation::CopyDeviceToHost => {
                let host = context.allocate_pinned::<f32>(4).unwrap();
                let device = context.allocate::<f32>(4).unwrap();
                expect_driver_error(stream.copy_to_host(&device, &host), expected);
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn explicit_release_errors_propagate() {
    for (operation, expected) in [
        (Operation::MemoryFree, "cuMemFree"),
        (Operation::MemoryFreeHost, "cuMemFreeHost"),
        (Operation::EventDestroy, "cuEventDestroy"),
        (Operation::StreamDestroy, "cuStreamDestroy"),
        (Operation::ContextDestroy, "cuCtxDestroy"),
    ] {
        let context = context();
        match operation {
            Operation::MemoryFree => {
                let buffer = context.allocate::<f32>(4).unwrap();
                mock::fail_once(operation);
                expect_driver_error(buffer.free(), expected);
            }
            Operation::MemoryFreeHost => {
                let buffer = context.allocate_pinned::<f32>(4).unwrap();
                mock::fail_once(operation);
                expect_driver_error(buffer.free(), expected);
            }
            Operation::EventDestroy => {
                let stream = context.stream().unwrap();
                let event = stream.record_event().unwrap();
                stream.synchronize().unwrap();
                mock::fail_once(operation);
                expect_driver_error(event.close(), expected);
            }
            Operation::StreamDestroy => {
                let stream = context.stream().unwrap();
                mock::fail_once(operation);
                expect_driver_error(stream.close(), expected);
            }
            Operation::ContextDestroy => {
                mock::fail_once(operation);
                expect_driver_error(context.close(), expected);
            }
            _ => unreachable!(),
        }
    }
}

mod blas {
    use std::path::Path;

    use super::super::blas::{StridedBytes, strided_intervals_overlap};
    use super::super::cublaslt::mock::{self as blas_mock, ALGORITHM, Call, HEURISTIC_WORKSPACE};
    use super::super::cublaslt::{self, CublasLt};
    use super::super::{Blas, Context, CudaError, DeviceBuffer, Stream};
    use super::{Operation, context, mock};

    const WORKSPACE: usize = 1 << 20;

    struct Buffers<'ctx> {
        x: DeviceBuffer<'ctx, u16>,
        w: DeviceBuffer<'ctx, u16>,
        y: DeviceBuffer<'ctx, u16>,
        workspace: DeviceBuffer<'ctx, u8>,
    }

    fn buffers(context: &Context, m: usize, n: usize, k: usize) -> Buffers<'_> {
        Buffers {
            x: context.allocate(m * k).unwrap(),
            w: context.allocate(n * k).unwrap(),
            y: context.allocate(m * n).unwrap(),
            workspace: context.allocate(WORKSPACE).unwrap(),
        }
    }

    fn blas(context: &Context) -> Blas<'_> {
        blas_mock::reset();
        Blas::with_library(context, blas_mock::library()).unwrap()
    }

    fn gemm<'ctx>(
        blas: &Blas<'ctx>,
        stream: &Stream<'ctx>,
        buffers: &Buffers<'ctx>,
        [m, n, k]: [u32; 3],
    ) -> super::Result<()> {
        blas.gemm_bf16(
            stream,
            &buffers.workspace,
            &buffers.x,
            &buffers.w,
            &buffers.y,
            m,
            n,
            k,
        )
        .map(drop)
    }

    fn expect_blas_error<T>(result: super::Result<T>, expected: &'static str, status: i32) {
        match result {
            Err(CudaError::Blas {
                operation,
                code,
                name,
                ..
            }) => {
                assert_eq!((operation, code), (expected, status));
                assert_eq!(name, "CUBLAS_STATUS_MOCK");
            }
            _ => panic!("expected {expected} cuBLASLt error"),
        }
    }

    fn plan_calls(m: u64, n: u64, k: u64) -> Vec<Call> {
        let layout = |rows, cols, ld| Call::LayoutCreate {
            data_type: cublaslt::R_16BF,
            rows,
            cols,
            ld,
        };
        vec![
            Call::DescCreate {
                compute: cublaslt::COMPUTE_32F,
                scale: cublaslt::R_32F,
            },
            Call::DescSetAttribute {
                attribute: cublaslt::DESC_TRANSA,
                value: cublaslt::OP_T,
            },
            Call::DescSetAttribute {
                attribute: cublaslt::DESC_TRANSB,
                value: cublaslt::OP_N,
            },
            layout(k, n, k as i64),
            layout(k, m, k as i64),
            layout(n, m, n as i64),
            Call::PreferenceCreate,
            Call::PreferenceSetAttribute {
                attribute: cublaslt::PREF_MAX_WORKSPACE_BYTES,
                value: WORKSPACE as u64,
            },
            Call::Heuristic { requested: 1 },
            Call::PreferenceDestroy,
        ]
    }

    #[test]
    fn missing_library_is_a_typed_error() {
        let context = context();
        let result = Blas::new(
            &context,
            Some(Path::new("/definitely/missing/libcublasLt.so.13")),
        );
        assert!(matches!(
            result,
            Err(CudaError::LibraryLoad { library, .. })
                if library == "/definitely/missing/libcublasLt.so.13"
        ));
    }

    #[test]
    fn row_major_gemm_maps_to_a_cached_transposed_column_major_plan() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let buffers = buffers(&context, 5, 336, 10240);
        mock::clear_calls();
        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();

        let layouts = blas_mock::layouts();
        let mut expected = vec![Call::Create];
        expected.extend(plan_calls(5, 336, 10240));
        expected.push(Call::Matmul {
            a: buffers.w.address(),
            b: buffers.x.address(),
            c: buffers.y.address(),
            d: buffers.y.address(),
            a_layout: layouts[0],
            b_layout: layouts[1],
            d_layout: layouts[2],
            alpha: 1.0,
            beta: 0.0,
            algorithm: ALGORITHM,
            workspace: buffers.workspace.address(),
            workspace_bytes: WORKSPACE,
            stream: stream.inner.handle.get() as usize,
        });
        assert_eq!(blas_mock::calls(), expected);
        assert_eq!(mock::calls(), []);

        blas_mock::clear_calls();
        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.len(), 1);
        assert!(matches!(calls[0], Call::Matmul { .. }));

        blas_mock::clear_calls();
        gemm(&blas, &stream, &buffers, [1, 336, 10240]).unwrap();
        assert_eq!(blas_mock::calls()[..10], plan_calls(1, 336, 10240));

        blas_mock::clear_calls();
        drop(blas);
        let calls = blas_mock::calls();
        assert_eq!(
            calls
                .iter()
                .filter(|call| **call == Call::LayoutDestroy)
                .count(),
            6
        );
        assert_eq!(
            calls
                .iter()
                .filter(|call| **call == Call::DescDestroy)
                .count(),
            2
        );
        assert_eq!(calls.last(), Some(&Call::Destroy));
    }

    #[test]
    fn gemm_buffers_stay_alive_until_the_stream_fence() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let Buffers { x, w, y, workspace } = buffers(&context, 2, 96, 2560);
        blas.gemm_bf16(&stream, &workspace, &x, &w, &y, 2, 96, 2560)
            .unwrap();
        mock::clear_calls();
        drop((x, w, y, workspace));
        assert!(!mock::calls().contains(&Operation::MemoryFree));
        stream.synchronize().unwrap();
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|operation| **operation == Operation::MemoryFree)
                .count(),
            4
        );
    }

    #[test]
    fn gemm_validates_shapes_and_workspace_before_calling_cublas() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let buffers = buffers(&context, 5, 512, 2560);
        blas_mock::clear_calls();
        for (shape, what) in [
            ([6, 512, 2560], "GEMM input"),
            ([5, 513, 2560], "GEMM weight"),
            ([10, 512, 1280], "GEMM output"),
        ] {
            let result = gemm(&blas, &stream, &buffers, shape);
            assert!(
                matches!(result, Err(CudaError::InvalidLength { what: actual, .. }) if actual == what)
            );
        }
        assert!(matches!(
            gemm(&blas, &stream, &buffers, [0, 512, 2560]),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(blas_mock::calls().is_empty());

        let small = context.allocate::<u8>(HEURISTIC_WORKSPACE - 1).unwrap();
        let result = blas.gemm_bf16(
            &stream, &small, &buffers.x, &buffers.w, &buffers.y, 5, 512, 2560,
        );
        assert!(matches!(
            result,
            Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: HEURISTIC_WORKSPACE,
                ..
            })
        ));
        assert!(
            !blas_mock::calls()
                .iter()
                .any(|call| matches!(call, Call::Matmul { .. }))
        );
    }

    #[test]
    fn strided_batched_gemm_sets_layout_attributes_and_reuses_plans_during_capture() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        assert!(blas.supports_strided_batch());
        let x = context.allocate::<u16>(48).unwrap();
        let w = context.allocate::<u16>(68).unwrap();
        let y = context.allocate::<u16>(30).unwrap();
        let yf = context.allocate::<f32>(30).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();

        blas.preplan_bf16_strided_batched(WORKSPACE, 2, 3, 4, 3, 16, 16, 8)
            .unwrap();
        blas.preplan_bf16_to_f32_strided_batched(WORKSPACE, 2, 3, 4, 3, 0, 16, 8)
            .unwrap();
        let layouts = blas_mock::layouts();
        let calls = blas_mock::calls();
        let mut expected_layouts = layouts.iter();
        let mut plans = 0;
        for batch in calls.split_inclusive(|call| matches!(call, Call::Heuristic { .. })) {
            if !matches!(batch.last(), Some(Call::Heuristic { .. })) {
                break;
            }
            let strides = if plans == 0 {
                [16_i64, 16, 8]
            } else {
                [0_i64, 16, 8]
            };
            let expected: Vec<_> = expected_layouts
                .by_ref()
                .take(3)
                .zip(strides)
                .flat_map(|(&layout, stride)| {
                    [
                        Call::LayoutSetAttribute {
                            layout,
                            attribute: 5,
                            value: 3,
                            bytes: 4,
                        },
                        Call::LayoutSetAttribute {
                            layout,
                            attribute: 6,
                            value: stride,
                            bytes: 8,
                        },
                    ]
                })
                .collect();
            assert_eq!(
                batch
                    .iter()
                    .filter(|c| matches!(c, Call::LayoutSetAttribute { .. }))
                    .cloned()
                    .collect::<Vec<_>>(),
                expected
            );
            let output_type = if plans == 0 {
                cublaslt::R_16BF
            } else {
                cublaslt::R_32F
            };
            assert!(batch.contains(&Call::LayoutCreate {
                data_type: output_type,
                rows: 3,
                cols: 2,
                ld: 3
            }));
            plans += 1;
        }
        assert_eq!(plans, 2);
        blas_mock::clear_calls();

        stream
            .begin_capture(super::super::CaptureMode::Global)
            .unwrap();
        assert!(matches!(
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &y, 8, 8, 8, 2, 3, 4, 3, 24, 16, 8
            ),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM needs a preplanned shape during stream capture"
            ))
        ));
        blas.gemm_bf16_strided_batched(
            &stream, &workspace, &x, &w, &y, 8, 8, 8, 2, 3, 4, 3, 16, 16, 8,
        )
        .unwrap();
        blas.gemm_bf16_to_f32_strided_batched(
            &stream, &workspace, &x, &w, &yf, 8, 8, 8, 2, 3, 4, 3, 0, 16, 8,
        )
        .unwrap();
        let _graph = stream.end_capture().unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.len(), 2);
        for (i, (call, output)) in calls
            .iter()
            .zip([y.raw_address() + 16, yf.raw_address() + 32])
            .enumerate()
        {
            assert!(
                matches!(call, Call::Matmul { a, b, c, d, a_layout, b_layout, d_layout, .. }
                if *a == w.raw_address() + 16 && *b == x.raw_address() + 16
                && *c == output && *d == output
                && [*a_layout, *b_layout, *d_layout] == layouts[i * 3..i * 3 + 3])
            );
        }
        assert_eq!(blas_mock::heuristics_during_capture(), 0);

        drop(blas);
        let calls = blas_mock::calls();
        assert_eq!(
            calls.iter().filter(|c| **c == Call::LayoutDestroy).count(),
            6
        );
        assert_eq!(calls.iter().filter(|c| **c == Call::DescDestroy).count(), 2);
        assert_eq!(calls.last(), Some(&Call::Destroy));
    }

    #[test]
    fn strided_intervals_overlap_matches_brute_force() {
        let mut regions = Vec::new();
        for base in [0, 1, 5, 10, u64::MAX - 1, u64::MAX] {
            for stride in [0, 1, 2, 3, 7, u64::MAX - 1, u64::MAX] {
                for len in 1..=4 {
                    for count in 0..=4 {
                        regions.push(StridedBytes {
                            base,
                            stride,
                            len,
                            count,
                        });
                    }
                }
            }
        }
        let start = |region: StridedBytes, index| {
            u128::from(region.base) + u128::from(region.stride) * u128::from(index)
        };
        for &a in &regions {
            for &b in &regions {
                let expected = (0..a.count).any(|i| {
                    let a_start = start(a, i);
                    (0..b.count).any(|j| {
                        let b_start = start(b, j);
                        a_start < b_start + u128::from(b.len)
                            && b_start < a_start + u128::from(a.len)
                    })
                });
                assert_eq!(strided_intervals_overlap(a, b), expected, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn strided_batched_gemm_accepts_disjoint_interleaved_matrices() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let shared = context.allocate::<u16>(32).unwrap();
        let w = context.allocate::<u16>(64).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        let gemm = |y_offset| {
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &shared, &w, &shared, 0, 0, y_offset, 1, 8, 8, 2, 0, 16, 16,
            )
        };
        gemm(8).unwrap();
        assert!(matches!(
            gemm(4),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer"
            ))
        ));
        assert_eq!(blas_mock::matmul_algorithms().len(), 1);
    }

    #[test]
    fn strided_batched_gemm_checks_unequal_strides_at_large_batch_count() {
        const BATCHES: u32 = 1_000_000;
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let shared = context.allocate::<u16>(48 * BATCHES as usize).unwrap();
        let w = context.allocate::<u16>(64).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        let gemm = |y_offset| {
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &shared, &w, &shared, 0, 0, y_offset, 1, 8, 8, BATCHES, 0, 32,
                48,
            )
        };
        gemm(8).unwrap();
        assert!(matches!(
            gemm(16),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer"
            ))
        ));
        assert_eq!(blas_mock::matmul_algorithms().len(), 1);
    }

    #[test]
    fn strided_batched_gemm_uses_disjoint_mock_allocations_by_default() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let Buffers { x, w, y, workspace } = buffers(&context, 64, 8, 8);
        blas.gemm_bf16_strided_batched(
            &stream, &workspace, &x, &w, &y, 0, 0, 0, 64, 8, 8, 1, 0, 512, 512,
        )
        .unwrap();
        assert_eq!(blas_mock::matmul_algorithms().len(), 1);
    }

    #[test]
    fn strided_batched_gemm_rejects_overlapping_device_ranges() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let shared = context.allocate::<u16>(3 * 16384).unwrap();
        let other = context.allocate::<u16>(2 * 16384).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        blas_mock::clear_calls();
        assert!(matches!(
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &shared, &other, &shared, 0, 0, 16384, 128, 128, 128, 2,
                16384, 16384, 16384,
            ),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer"
            ))
        ));
        let x = context.allocate::<u16>(16).unwrap();
        let w = context.allocate::<u16>(64).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        assert!(matches!(
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &w, 0, 0, 0, 1, 8, 8, 2, 0, 8, 8,
            ),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer"
            ))
        ));
        assert!(blas_mock::calls().is_empty());

        let y = DeviceBuffer::<u16> {
            address: workspace.raw_address(),
            allocation: workspace.allocation.clone(),
            len: workspace.byte_len() / size_of::<u16>(),
            brand: std::marker::PhantomData,
            element: std::marker::PhantomData,
        };
        blas.preplan_bf16_strided_batched(WORKSPACE, 1, 8, 8, 2, 0, 8, 8)
            .unwrap();
        blas_mock::clear_calls();
        let gemm = |y_offset| {
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &y, 0, 0, y_offset, 1, 8, 8, 2, 0, 8, 8,
            )
        };
        gemm(2048).unwrap();
        assert!(matches!(
            blas_mock::calls().as_slice(),
            [Call::Matmul {
                workspace_bytes: 4096,
                ..
            }]
        ));
        blas_mock::clear_calls();
        assert!(matches!(
            gemm(2040),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM workspace overlaps a matrix buffer"
            ))
        ));
        assert!(blas_mock::calls().is_empty());
    }

    #[test]
    fn strided_batched_gemm_uses_16_byte_alignment() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        let y = context.allocate::<u16>(128).unwrap();
        let x = context.allocate::<u16>(2 * 4608 + 1).unwrap();
        let w = context.allocate::<u16>(2 * 64 * 4608).unwrap();
        let down = |x_offset| {
            blas.gemm_bf16_strided_batched(
                &stream,
                &workspace,
                &x,
                &w,
                &y,
                x_offset,
                0,
                0,
                1,
                64,
                4608,
                2,
                64 * 4608,
                4608,
                64,
            )
        };
        blas_mock::clear_calls();
        down(0).unwrap();
        let calls = blas_mock::calls();
        let before_heuristic = calls
            .iter()
            .take_while(|call| !matches!(call, Call::Heuristic { .. }));
        assert_eq!(
            before_heuristic
                .filter_map(|call| match call {
                    Call::PreferenceSetAttribute { attribute, value }
                        if (5..=8).contains(attribute) =>
                    {
                        Some((*attribute, *value))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>(),
            [(5, 16), (6, 16), (7, 16), (8, 16)],
        );
        assert_eq!(blas_mock::matmul_algorithms().len(), 1);

        blas_mock::clear_calls();
        assert!(matches!(down(1), Err(CudaError::InvalidLaunch(_))));
        assert!(matches!(
            blas.preplan_bf16_strided_batched(16, 1, 3, 8, 2, 24, 8, 3),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(matches!(
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &y, 0, 0, 0, 1, 3, 8, 2, 24, 8, 3,
            ),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(matches!(
            blas.preplan_bf16_to_f32_strided_batched(16, 1, 2, 8, 2, 16, 8, 2),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(blas_mock::calls().is_empty());
    }

    #[test]
    fn strided_batched_gemm_aligns_only_workspace_used_by_the_plan() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let Buffers { x, w, y, workspace } = buffers(&context, 1, 8, 8);
        let workspace = workspace.view(16, WORKSPACE - 16).unwrap();
        assert_ne!(workspace.raw_address() % 256, 0);
        let gemm = |stride_x| {
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &y, 0, 0, 0, 1, 8, 8, 1, 0, stride_x, 8,
            )
        };
        blas.preplan_bf16_strided_batched(workspace.byte_len(), 1, 8, 8, 1, 0, 8, 8)
            .unwrap();
        blas_mock::clear_calls();
        assert!(matches!(
            gemm(8),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM workspace address must be 256-byte aligned"
            ))
        ));
        assert!(blas_mock::calls().is_empty());
        blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 0)]);
        blas.preplan_bf16_strided_batched(workspace.byte_len(), 1, 8, 8, 1, 0, 0, 8)
            .unwrap();
        blas_mock::clear_calls();
        gemm(0).unwrap();
        assert!(matches!(
            blas_mock::calls().as_slice(),
            [Call::Matmul {
                workspace: 0,
                workspace_bytes: 0,
                ..
            }]
        ));
    }

    #[test]
    fn explicit_strided_batched_preplan_preserves_cached_plans_during_capture() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let bf16 = |limit| blas.preplan_bf16_strided_batched(limit, 1, 8, 8, 2, 0, 8, 8);
        let f32 = |limit| blas.preplan_bf16_to_f32_strided_batched(limit, 1, 8, 8, 2, 0, 8, 8);
        bf16(WORKSPACE).unwrap();
        f32(WORKSPACE).unwrap();
        blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 16)]);
        blas_mock::clear_calls();

        for mode in [super::CaptureMode::Global, super::CaptureMode::ThreadLocal] {
            stream.begin_capture(mode).unwrap();
            for result in [bf16(16), f32(16)] {
                assert!(matches!(
                    result,
                    Err(CudaError::InvalidLaunch(
                        "strided-batched GEMM cannot plan or replan during stream capture"
                    ))
                ));
            }
            bf16(WORKSPACE).unwrap();
            f32(WORKSPACE).unwrap();
            let _graph = stream.end_capture().unwrap();
            assert!(blas_mock::calls().is_empty());
        }
        bf16(16).unwrap();
        f32(16).unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.iter().filter(|c| **c == Call::DescDestroy).count(), 2);
    }

    #[test]
    fn failed_end_capture_or_capturing_close_retains_planning_guard_until_capture_stops() {
        // Case 1: failed StreamEndCapture where stream remains Active keeps the guard engaged.
        {
            let context = context();
            let stream = context.stream().unwrap();
            let blas = blas(&context);
            blas.preplan_bf16_strided_batched(WORKSPACE, 1, 8, 8, 2, 0, 8, 8)
                .unwrap();
            blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 16)]);
            blas_mock::clear_calls();

            stream
                .begin_capture(super::CaptureMode::ThreadLocal)
                .unwrap();
            mock::fail_once_with(Operation::StreamEndCapture, 1);
            assert!(stream.end_capture().is_err());
            assert_eq!(
                stream.capture_status().unwrap(),
                super::CaptureStatus::Active
            );
            assert!(matches!(
                blas.preplan_bf16_strided_batched(16, 1, 8, 8, 2, 0, 8, 8),
                Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM cannot plan or replan during stream capture"
                ))
            ));
            assert!(blas_mock::calls().is_empty());

            // Once capture actually ends, replanning is permitted again.
            let _graph = stream.end_capture().unwrap();
            blas.preplan_bf16_strided_batched(16, 1, 8, 8, 2, 0, 8, 8)
                .unwrap();
        }

        // Case 2: closing a capturing stream ends capture BEFORE synchronizing; if ending capture
        // itself fails while the stream remains capturing, the planning guard stays engaged.
        {
            let context = context();
            let stream = context.stream().unwrap();
            let blas = blas(&context);
            blas.preplan_bf16_strided_batched(WORKSPACE, 1, 8, 8, 2, 0, 8, 8)
                .unwrap();
            blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 16)]);
            blas_mock::clear_calls();

            stream.begin_capture(super::CaptureMode::Relaxed).unwrap();
            mock::fail_once_with(Operation::StreamSynchronize, 900);
            mock::clear_calls();
            assert!(stream.close().is_err());
            let close_calls = mock::calls();
            assert_eq!(
                close_calls
                    .iter()
                    .copied()
                    .filter(|op| matches!(
                        op,
                        Operation::StreamEndCapture
                            | Operation::GraphDestroy
                            | Operation::StreamSynchronize
                    ))
                    .collect::<Vec<_>>(),
                vec![
                    Operation::StreamEndCapture,
                    Operation::GraphDestroy,
                    Operation::StreamSynchronize,
                ]
            );
            // Capture genuinely ended before StreamSynchronize failed, so preplan is now safe.
            blas.preplan_bf16_strided_batched(16, 1, 8, 8, 2, 0, 8, 8)
                .unwrap();

            // Now fail StreamEndCapture on close so the stream stays actively capturing:
            let stream2 = context.stream().unwrap();
            blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA2, 0)]);
            blas_mock::clear_calls();
            stream2.begin_capture(super::CaptureMode::Relaxed).unwrap();
            mock::fail_once_with(Operation::StreamEndCapture, 1);
            assert!(stream2.close().is_err());
            assert!(matches!(
                blas.preplan_bf16_strided_batched(0, 1, 8, 8, 2, 0, 8, 8),
                Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM cannot plan or replan during stream capture"
                ))
            ));
            assert!(blas_mock::calls().is_empty());
        }
    }

    #[test]
    fn mock_device_allocation_owners_stay_separate_from_driver_handles() {
        mock::reset();
        let ctx_a = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx_b = Context::with_driver(mock::driver(), 1).unwrap();
        let buf_a = ctx_a.allocate::<u8>(256).unwrap();
        assert_eq!(buf_a.raw_address(), 1_u64 << 32);
        mock::set_next_handle_for_test(((1_usize << 32) - 0x1000) / 0x100 - 1);
        let stream_b = ctx_b.stream().unwrap();
        assert_eq!(stream_b.inner.handle.get() as u64, buf_a.raw_address());
        buf_a.free().unwrap();
    }

    #[test]
    fn strided_batched_preplan_replaces_cached_plan_only_when_a_tighter_plan_fits() {
        let context = context();
        let blas = blas(&context);
        let preplan = |limit| blas.preplan_bf16_to_f32_strided_batched(limit, 1, 8, 8, 2, 0, 8, 8);
        preplan(WORKSPACE).unwrap();
        blas_mock::clear_calls();
        assert!(matches!(
            preplan(1),
            Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: HEURISTIC_WORKSPACE,
                actual: 1,
            })
        ));
        assert!(blas_mock::calls().contains(&Call::Heuristic { requested: 1 }));
        blas_mock::clear_calls();
        preplan(WORKSPACE).unwrap();
        assert!(blas_mock::calls().is_empty());

        blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 1)]);
        preplan(1).unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.iter().filter(|c| **c == Call::DescDestroy).count(), 1);
        assert_eq!(
            calls.iter().filter(|c| **c == Call::LayoutDestroy).count(),
            3
        );
        blas_mock::clear_calls();
        preplan(1).unwrap();
        assert!(blas_mock::calls().is_empty());
    }

    #[test]
    fn strided_batched_gemm_replans_for_smaller_workspace_outside_capture() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let x = context.allocate::<u16>(16).unwrap();
        let w = context.allocate::<u16>(64).unwrap();
        let y = context.allocate::<u16>(16).unwrap();
        let workspace = context.allocate::<u8>(16).unwrap();
        let gemm = || {
            blas.gemm_bf16_strided_batched(
                &stream, &workspace, &x, &w, &y, 0, 0, 0, 1, 8, 8, 2, 0, 8, 8,
            )
        };
        blas.preplan_bf16_strided_batched(WORKSPACE, 1, 8, 8, 2, 0, 8, 8)
            .unwrap();
        blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 16)]);
        blas_mock::clear_calls();
        stream
            .begin_capture(super::super::CaptureMode::Global)
            .unwrap();
        assert!(matches!(gemm(), Err(CudaError::InvalidLaunch(_))));
        let _graph = stream.end_capture().unwrap();
        assert!(blas_mock::calls().is_empty());

        gemm().unwrap();
        assert!(blas_mock::calls().contains(&Call::DescDestroy));
        assert_eq!(
            blas_mock::matmul_algorithms(),
            [[0xA1, 0, 0, 0, 0, 0, 0, 0]]
        );
    }

    #[test]
    fn strided_batched_gemm_rejects_invalid_shapes_ranges_and_missing_api() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let x = context.allocate::<u16>(48).unwrap();
        let w = context.allocate::<u16>(52).unwrap();
        let y = context.allocate::<f32>(24).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        let gemm = |offsets: [usize; 3], [m, n, k, batches]: [u32; 4], [sw, sx, sy]: [i64; 3]| {
            blas.gemm_bf16_to_f32_strided_batched(
                &stream, &workspace, &x, &w, &y, offsets[0], offsets[1], offsets[2], m, n, k,
                batches, sw, sx, sy,
            )
        };
        blas_mock::clear_calls();
        for (shape, strides) in [
            ([0, 3, 4, 3], [16, 16, 8]),
            ([2, 0, 4, 3], [16, 16, 8]),
            ([2, 3, 0, 3], [16, 16, 8]),
            ([2, 3, 4, 0], [16, 16, 8]),
            ([2, 3, 4, u32::MAX], [16, 16, 8]),
            ([2, 3, 4, 3], [-1, 16, 8]),
            ([2, 3, 4, 3], [16, -1, 8]),
            ([2, 3, 4, 3], [16, 16, -1]),
            ([2, 3, 4, 3], [16, 16, 4]),
            ([2, 3, 4, 3], [15, 16, 8]),
            ([2, 3, 4, 3], [16, 15, 8]),
        ] {
            assert!(matches!(
                gemm([0; 3], shape, strides),
                Err(CudaError::InvalidLaunch(_))
            ));
        }
        for (offsets, name, need, len) in [
            ([9, 0, 0], "batched GEMM input", 49, 48),
            ([0, 9, 0], "batched GEMM weight", 53, 52),
            ([0, 0, 3], "batched GEMM output", 25, 24),
        ] {
            assert!(matches!(gemm(offsets, [2, 3, 4, 3], [16, 16, 8]),
                Err(CudaError::InvalidLength { what, expected, actual }) if (what, expected, actual) == (name, need, len)));
        }
        assert!(matches!(
            gemm([usize::MAX, 0, 0], [2, 3, 4, 3], [16, 16, 8]),
            Err(CudaError::SizeOverflow(_))
        ));
        assert!(matches!(
            gemm([0; 3], [2, 3, 4, 4], [16, i64::MAX - 7, 8]),
            Err(CudaError::SizeOverflow(_))
        ));
        assert!(blas_mock::calls().is_empty());

        let unavailable =
            Blas::with_library(&context, blas_mock::library_without_layout_api()).unwrap();
        assert!(!unavailable.supports_strided_batch());
        blas_mock::clear_calls();
        assert!(matches!(
            unavailable.preplan_bf16_strided_batched(WORKSPACE, 2, 3, 4, 3, 16, 16, 8),
            Err(CudaError::InvalidLaunch(
                "strided-batched GEMM requires cublasLtMatrixLayoutSetAttribute"
            ))
        ));
        assert!(blas_mock::calls().is_empty());
        unavailable.preplan_bf16(WORKSPACE, 2, 3, 4).unwrap();

        blas_mock::clear_calls();
        blas_mock::fail_once(blas_mock::Operation::LayoutSetAttribute);
        let failed = blas.preplan_bf16_to_f32_strided_batched(WORKSPACE, 2, 3, 4, 3, 16, 16, 8);
        expect_blas_error(failed, "cublasLtMatrixLayoutSetAttribute", 7);
        let calls = blas_mock::calls();
        assert_eq!(
            calls.iter().filter(|c| **c == Call::LayoutDestroy).count(),
            3
        );
        assert!(calls.contains(&Call::DescDestroy));
        assert!(!calls.iter().any(|c| matches!(c, Call::Heuristic { .. })));
        blas.preplan_bf16_to_f32_strided_batched(WORKSPACE, 2, 3, 4, 3, 16, 16, 8)
            .unwrap();
    }

    #[test]
    fn cublas_errors_propagate_and_release_partial_plans() {
        let context = context();
        let stream = context.stream().unwrap();

        blas_mock::reset();
        blas_mock::fail_once(blas_mock::Operation::Create);
        expect_blas_error(
            Blas::with_library(&context, blas_mock::library()),
            "cublasLtCreate",
            7,
        );

        let blas = blas(&context);
        let buffers = buffers(&context, 1, 2560, 6144);
        let shape = [1, 2560, 6144];

        blas_mock::fail_once(blas_mock::Operation::Heuristic);
        blas_mock::clear_calls();
        expect_blas_error(
            gemm(&blas, &stream, &buffers, shape),
            "cublasLtMatmulAlgoGetHeuristic",
            7,
        );
        let calls = blas_mock::calls();
        assert_eq!(
            calls[calls.len() - 5..],
            [
                Call::PreferenceDestroy,
                Call::LayoutDestroy,
                Call::LayoutDestroy,
                Call::LayoutDestroy,
                Call::DescDestroy,
            ]
        );

        blas_mock::fail_once(blas_mock::Operation::LayoutCreate);
        blas_mock::clear_calls();
        expect_blas_error(
            gemm(&blas, &stream, &buffers, shape),
            "cublasLtMatrixLayoutCreate",
            7,
        );
        assert_eq!(blas_mock::calls().last(), Some(&Call::DescDestroy));
        assert!(!blas_mock::calls().contains(&Call::LayoutDestroy));

        blas_mock::return_no_algorithm();
        expect_blas_error(
            gemm(&blas, &stream, &buffers, shape),
            "cublasLtMatmulAlgoGetHeuristic",
            15,
        );

        let blas = self::blas(&context);
        gemm(&blas, &stream, &buffers, shape).unwrap();
        blas_mock::fail_once(blas_mock::Operation::Matmul);
        mock::clear_calls();
        expect_blas_error(gemm(&blas, &stream, &buffers, shape), "cublasLtMatmul", 7);
        assert!(!mock::calls().contains(&Operation::EventRecord));
    }

    #[test]
    fn stream_wait_event_and_sync_event_fork_join_transfer_pending_resources() {
        let context = context();
        let main = context.stream().unwrap();
        let aux = context.stream().unwrap();
        let fork = context.sync_event().unwrap();
        let join = context.sync_event().unwrap();

        // Standard Event + wait_event records and waits in stream_log.
        mock::clear_stream_log();
        let ev = main.record_event().unwrap();
        aux.wait_event(&ev).unwrap();
        assert_eq!(
            mock::stream_log(),
            [
                mock::StreamOp::Record {
                    stream: main.raw_handle(),
                    event: ev.raw_handle(),
                },
                mock::StreamOp::Wait {
                    stream: aux.raw_handle(),
                    event: ev.raw_handle(),
                },
            ]
        );

        // SyncEvent fork + work on aux + join_stream transfers pending buffers to main.
        mock::clear_stream_log();
        let module = context.load_module(b"cubin").unwrap();
        let function = module.get_function("aux_kernel").unwrap();
        let buf = context.allocate::<u32>(4).unwrap();
        main.record_sync_event(&fork).unwrap();
        aux.wait_sync_event(&fork).unwrap();
        aux.launch(
            &function,
            super::LaunchConfig::one_dimensional(1, 32),
            &[buf.as_arg()],
        )
        .unwrap();
        drop(buf);
        // Buffer is held by aux's pending queue until join transfers it to main,
        // and freed only when main synchronizes!
        main.join_stream(&aux, &join).unwrap();
        assert_eq!(
            mock::stream_log(),
            [
                mock::StreamOp::Record {
                    stream: main.raw_handle(),
                    event: fork.raw_handle(),
                },
                mock::StreamOp::Wait {
                    stream: aux.raw_handle(),
                    event: fork.raw_handle(),
                },
                mock::StreamOp::Launch {
                    stream: aux.raw_handle(),
                },
                mock::StreamOp::Record {
                    stream: aux.raw_handle(),
                    event: join.raw_handle(),
                },
                mock::StreamOp::Wait {
                    stream: main.raw_handle(),
                    event: join.raw_handle(),
                },
            ]
        );
        mock::clear_calls();
        main.synchronize().unwrap();
        assert!(mock::calls().contains(&Operation::MemoryFree));
    }

    #[test]
    fn gemm_bf16_never_triggers_autotuning_on_cache_miss() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let buffers = buffers(&context, 5, 336, 10240);
        blas_mock::set_heuristic_results(vec![
            blas_mock::MockHeuristicResult::valid(0xA1, 1024),
            blas_mock::MockHeuristicResult::valid(0xB2, 1024),
            blas_mock::MockHeuristicResult::valid(0xC3, 1024),
        ]);
        blas_mock::clear_calls();
        mock::clear_calls();

        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();

        let calls = blas_mock::calls();
        assert!(calls.contains(&Call::Heuristic { requested: 1 }));
        assert!(
            !calls
                .iter()
                .any(|call| matches!(call, Call::Heuristic { requested } if *requested > 1))
        );
        let matmuls: Vec<_> = calls
            .iter()
            .filter(|call| matches!(call, Call::Matmul { .. }))
            .collect();
        assert_eq!(matmuls.len(), 1);
        assert!(matches!(
            matmuls[0],
            Call::Matmul {
                algorithm: 0xA1,
                ..
            }
        ));
        assert_eq!(mock::calls(), []);
    }

    #[test]
    fn autotune_shape_filters_benchmarks_selects_fastest_and_caches_for_serving() {
        let context = context();
        let stream = context.stream().unwrap();
        blas_mock::reset();
        let mut blas =
            Blas::with_library(&context, blas_mock::library_without_splitk_api()).unwrap();
        let buffers = buffers(&context, 5, 256, 512);
        blas_mock::set_heuristic_results(vec![
            // Invalid state != 0: must be skipped.
            blas_mock::MockHeuristicResult {
                algorithm: [0xBAD, 0, 0, 0, 0, 0, 0, 0],
                workspace_bytes: 0,
                state: 15,
            },
            // Valid #0 (baseline h0): 2.0 ms
            blas_mock::MockHeuristicResult::valid(0xA1, 4096),
            // Duplicate of #0: must be deduped.
            blas_mock::MockHeuristicResult::valid(0xA1, 4096),
            // Oversized workspace (> WORKSPACE): must be skipped.
            blas_mock::MockHeuristicResult::valid(0xB16, WORKSPACE + 1),
            // Valid #1 (fastest): 0.5 ms
            blas_mock::MockHeuristicResult::valid(0xB2, 8192),
            // Valid #2 (tie at 0.5 ms): lower index #1 must win ties.
            blas_mock::MockHeuristicResult::valid(0xC3, 2048),
            // Valid #3 whose matmul launch fails: must be skipped without failing autotune.
            blas_mock::MockHeuristicResult::valid(0xD4, 1024),
        ]);
        blas_mock::fail_matmul_for([0xD4, 0, 0, 0, 0, 0, 0, 0]);
        mock::queue_elapsed_times([2.0, 0.5, 0.5]);
        blas_mock::clear_calls();
        mock::clear_calls();

        let record = blas
            .autotune_shape(
                &stream,
                &buffers.workspace,
                &buffers.x,
                &buffers.w,
                &buffers.y,
                5,
                256,
                512,
            )
            .unwrap();
        assert_eq!(record.algorithm[0], 0xB2);
        assert_eq!(record.workspace_bytes, 8192);
        assert_eq!(record.tested_candidates, 3);
        assert_eq!(record.best_index, 1);
        assert!((record.speedup - 4.0).abs() < 1e-6);

        let calls = blas_mock::calls();
        assert!(calls.contains(&Call::Heuristic { requested: 16 }));
        let matmul_ids: Vec<u64> = calls
            .iter()
            .filter_map(|call| match call {
                Call::Matmul { algorithm, .. } => Some(*algorithm),
                _ => None,
            })
            .collect();
        // 3 runnable candidates * (2 warmup + 5 timed = 7 calls) + 1 failed warmup for 0xD4 = 22.
        assert_eq!(matmul_ids.len(), 22);
        assert!(!matmul_ids.contains(&0xBAD));
        assert!(!matmul_ids.contains(&0xB16));
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|op| **op == Operation::EventElapsedTime)
                .count(),
            3
        );

        // Serving call hits cached winner 0xB2 in O(1) with zero heuristic queries or events.
        blas_mock::clear_calls();
        mock::clear_calls();
        gemm(&blas, &stream, &buffers, [5, 256, 512]).unwrap();
        let serve_calls = blas_mock::calls();
        assert_eq!(serve_calls.len(), 1);
        assert!(matches!(
            serve_calls[0],
            Call::Matmul {
                algorithm: 0xB2,
                ..
            }
        ));
        assert_eq!(mock::calls(), []);

        // Serving call on an UN-TUNED shape never benchmarks — only Heuristic(1) + 1 Matmul.
        blas_mock::set_heuristic_results(vec![
            blas_mock::MockHeuristicResult::valid(0xA1, 4096),
            blas_mock::MockHeuristicResult::valid(0xB2, 4096),
        ]);
        blas_mock::clear_calls();
        mock::clear_calls();
        gemm(&blas, &stream, &buffers, [4, 256, 512]).unwrap();
        let miss_calls = blas_mock::calls();
        assert!(miss_calls.contains(&Call::Heuristic { requested: 1 }));
        assert_eq!(
            miss_calls
                .iter()
                .filter(|call| matches!(call, Call::Matmul { .. }))
                .count(),
            1
        );
        assert_eq!(mock::calls(), []);
    }

    #[test]
    fn autotune_shape_uses_fp32_only_splitk_2_and_4_and_caps_huge_n() {
        let context = context();
        let stream = context.stream().unwrap();
        blas_mock::reset();
        let mut blas = Blas::with_library(&context, blas_mock::library()).unwrap();
        let buffers = buffers(&context, 4, 512, 2560);
        blas_mock::set_heuristic_results(vec![blas_mock::MockHeuristicResult::valid(0xA1, 4096)]);
        blas_mock::set_algo_check_workspace(8192);
        // Reject splitK=4 so only base + splitK=2 remain; verify splitK=2 with FP32 reduction wins.
        blas_mock::reject_splitk_values([4]);
        mock::queue_elapsed_times([2.0, 0.4]);
        blas_mock::clear_calls();
        mock::clear_calls();

        let record = blas
            .autotune_shape(
                &stream,
                &buffers.workspace,
                &buffers.x,
                &buffers.w,
                &buffers.y,
                4,
                512,
                2560,
            )
            .unwrap();
        assert_eq!(
            record.algorithm,
            [
                0xA1,
                2,
                u64::from(cublaslt::REDUCTION_SCHEME_COMPUTE_TYPE),
                0,
                0,
                0,
                0,
                0
            ]
        );
        // Verify heuristic preference restricts reduction scheme mask to FP32 COMPUTE_TYPE (2_u32).
        assert!(blas_mock::calls().contains(&Call::PreferenceSetAttribute {
            attribute: cublaslt::PREF_REDUCTION_SCHEME_MASK,
            value: u64::from(cublaslt::REDUCTION_SCHEME_COMPUTE_TYPE),
        }));
        // Verify only splitK in [2, 4] and only REDUCTION_SCHEME_COMPUTE_TYPE (never INPLACE).
        let splitk_values: Vec<u32> = blas_mock::calls()
            .into_iter()
            .filter_map(|call| match call {
                Call::AlgoConfigSetAttribute {
                    attribute: cublaslt::ALGO_CONFIG_SPLITK_NUM,
                    value,
                } => Some(value),
                _ => None,
            })
            .collect();
        assert_eq!(splitk_values, vec![2, 4]);
        let reduction_values: Vec<u32> = blas_mock::calls()
            .into_iter()
            .filter_map(|call| match call {
                Call::AlgoConfigSetAttribute {
                    attribute: cublaslt::ALGO_CONFIG_REDUCTION_SCHEME,
                    value,
                } => Some(value),
                _ => None,
            })
            .collect();
        assert!(!reduction_values.is_empty());
        assert!(
            reduction_values
                .iter()
                .all(|&v| v == cublaslt::REDUCTION_SCHEME_COMPUTE_TYPE)
        );
        assert!(
            !reduction_values
                .iter()
                .any(|&v| v == cublaslt::REDUCTION_SCHEME_INPLACE)
        );

        // Huge N (>= 65536) caps heuristic request to 8, sets FP32 reduction mask, and skips split-K generation.
        let huge_x = context.allocate::<u16>(2560).unwrap();
        let huge_w = context.allocate::<u16>(70_000 * 2560).unwrap();
        let huge_y = context.allocate::<u16>(70_000).unwrap();
        blas_mock::clear_calls();
        mock::clear_calls();
        blas.autotune_shape(
            &stream,
            &buffers.workspace,
            &huge_x,
            &huge_w,
            &huge_y,
            1,
            70_000,
            2560,
        )
        .unwrap();
        let huge_calls = blas_mock::calls();
        assert!(huge_calls.contains(&Call::PreferenceSetAttribute {
            attribute: cublaslt::PREF_REDUCTION_SCHEME_MASK,
            value: u64::from(cublaslt::REDUCTION_SCHEME_COMPUTE_TYPE),
        }));
        assert!(huge_calls.contains(&Call::Heuristic { requested: 8 }));
        assert!(
            !huge_calls
                .iter()
                .any(|call| matches!(call, Call::AlgoConfigSetAttribute { .. }))
        );
    }

    #[test]
    fn autotune_shape_rejects_aliasing_and_capture_and_syncs_on_error() {
        let context = context();
        let stream = context.stream().unwrap();
        blas_mock::reset();
        let mut blas = Blas::with_library(&context, blas_mock::library()).unwrap();
        let workspace = context.allocate::<u8>(WORKSPACE).unwrap();
        let shared = context.allocate::<u16>(64).unwrap();
        let other = context.allocate::<u16>(64).unwrap();
        let distinct = context.allocate::<u16>(64).unwrap();

        assert!(matches!(
            blas.autotune_shape(&stream, &workspace, &shared, &other, &shared, 4, 4, 4),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(matches!(
            blas.autotune_shape(&stream, &workspace, &other, &shared, &shared, 4, 4, 4),
            Err(CudaError::InvalidLaunch(_))
        ));

        assert!(matches!(
            blas.autotune_shape(&stream, &workspace, &shared, &shared, &distinct, 4, 4, 4),
            Err(CudaError::InvalidLaunch(_))
        ));
        let f32_out = context.allocate::<f32>(64).unwrap();
        assert!(matches!(
            blas.autotune_shape_f32(&stream, &workspace, &shared, &shared, &f32_out, 4, 4, 4),
            Err(CudaError::InvalidLaunch(_))
        ));

        stream
            .begin_capture(super::CaptureMode::ThreadLocal)
            .unwrap();
        assert!(matches!(
            blas.autotune_shape(&stream, &workspace, &other, &shared, &distinct, 4, 4, 4),
            Err(CudaError::InvalidLaunch(_))
        ));
        let _graph = stream.end_capture().unwrap();

        // Error-path sync: if EventRecord fails after warmup enqueues matmul,
        // benchmark_candidates must synchronize the stream before returning the error so
        // in-flight GPU work finishes before callers drop temporary buffers.
        let tmp_x = context.allocate::<u16>(64).unwrap();
        let tmp_w = context.allocate::<u16>(64).unwrap();
        let tmp_y = context.allocate::<u16>(64).unwrap();
        mock::clear_calls();
        mock::fail_once(Operation::EventRecord);
        let err = blas.autotune_shape(&stream, &workspace, &tmp_x, &tmp_w, &tmp_y, 4, 4, 4);
        assert!(err.is_err());
        assert!(
            mock::calls().contains(&Operation::StreamSynchronize),
            "benchmark_candidates must call stream.synchronize() on error after enqueuing work"
        );
        mock::clear_calls();
        drop((tmp_x, tmp_w, tmp_y));
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|op| **op == Operation::MemoryFree)
                .count(),
            3
        );
    }

    #[test]
    fn cublaslt_tuning_json_roundtrip_and_metadata_or_check_mismatch_rejection() {
        use super::super::{
            CUBLASLT_COMPUTE_MODE, CublasLtAlgoEntry, CublasLtLoadReport, CublasLtTuning,
        };

        let context = context();
        let stream = context.stream().unwrap();
        let info = context.device_info();
        blas_mock::reset();
        let mut blas = Blas::with_library(&context, blas_mock::library()).unwrap();
        let buffers = buffers(&context, 5, 512, 2560);

        // Include full 64-bit values to verify lossless u64 JSON round-trip.
        let winning_algo = [
            0xDEAD_BEEF_CAFE_BABE,
            2,
            u64::from(cublaslt::REDUCTION_SCHEME_COMPUTE_TYPE),
            u64::MAX,
            0,
            1,
            42,
            0x0123_4567_89AB_CDEF,
        ];
        blas_mock::set_heuristic_results(vec![
            blas_mock::MockHeuristicResult::valid(0x1111, 2048),
            blas_mock::MockHeuristicResult {
                algorithm: winning_algo,
                workspace_bytes: 8192,
                state: 0,
            },
        ]);
        mock::queue_elapsed_times([3.0, 0.5]);
        blas.autotune_shape(
            &stream,
            &buffers.workspace,
            &buffers.x,
            &buffers.w,
            &buffers.y,
            5,
            512,
            2560,
        )
        .unwrap();

        let exported = blas.export_tuning();
        assert_eq!(exported.entries.len(), 1);
        assert_eq!(exported.entries[0].algo_data, winning_algo);
        assert_eq!(
            exported.entries[0].cublaslt_version,
            blas_mock::MOCK_VERSION as u64
        );
        assert_eq!(exported.entries[0].sm_major, info.compute_capability_major);
        assert_eq!(exported.entries[0].sm_minor, info.compute_capability_minor);
        assert_eq!(exported.entries[0].compute_mode, CUBLASLT_COMPUTE_MODE);

        let json_text = exported.to_json();
        let parsed = CublasLtTuning::parse(&json_text).unwrap();
        assert_eq!(parsed, exported);

        // Wrong format or malformed JSON is rejected cleanly.
        assert!(CublasLtTuning::parse("{}").is_err());
        assert!(CublasLtTuning::parse(r#"{"format":"wrong/v0","entries":[]}"#).is_err());
        assert!(
            CublasLtTuning::parse(
                r#"{"format":"sm80-cublaslt-tuning/v1","entries":[{"m":0,"n":1,"k":1,"compute_mode":"bf16_f32acc_tn","cublaslt_version":1,"sm_major":8,"sm_minor":0,"algo_data":[0,0,0,0,0,0,0,0]}]}"#
            )
            .is_err()
        );

        // Build a table with 1 valid entry + 4 incompatible entries:
        // - version mismatch
        // - SM arch mismatch
        // - compute_mode mismatch
        // - cublasLtMatmulAlgoCheck rejection
        let rejected_algo = [0xBAD_A160, 0, 0, 0, 0, 0, 0, 0];
        let mixed = CublasLtTuning {
            entries: vec![
                exported.entries[0].clone(),
                CublasLtAlgoEntry {
                    m: 1,
                    cublaslt_version: blas_mock::MOCK_VERSION as u64 + 1,
                    ..exported.entries[0].clone()
                },
                CublasLtAlgoEntry {
                    m: 2,
                    sm_major: info.compute_capability_major + 1,
                    ..exported.entries[0].clone()
                },
                CublasLtAlgoEntry {
                    m: 3,
                    compute_mode: "fp16_wrong".to_owned(),
                    ..exported.entries[0].clone()
                },
                CublasLtAlgoEntry {
                    m: 4,
                    algo_data: rejected_algo,
                    ..exported.entries[0].clone()
                },
            ],
        };

        blas_mock::reset();
        blas_mock::set_algo_check_workspace(8192);
        blas_mock::reject_algorithms([rejected_algo]);
        let mut blas2 = Blas::with_library(&context, blas_mock::library()).unwrap();
        let report = blas2.load_tuning(&mixed, WORKSPACE).unwrap();
        assert_eq!(
            report,
            CublasLtLoadReport {
                loaded: 1,
                skipped_metadata: 3,
                skipped_check: 1,
            }
        );
        assert!(blas2.has_plan(5, 512, 2560));
        assert!(!blas2.has_plan(1, 512, 2560));
        assert!(!blas2.has_plan(2, 512, 2560));
        assert!(!blas2.has_plan(3, 512, 2560));
        assert!(!blas2.has_plan(4, 512, 2560));

        // Loaded shape executes the validated loaded algorithm with zero heuristic calls!
        blas_mock::clear_calls();
        gemm(&blas2, &stream, &buffers, [5, 512, 2560]).unwrap();
        assert_eq!(blas_mock::matmul_algorithms(), vec![winning_algo]);
        assert!(
            !blas_mock::calls()
                .iter()
                .any(|call| matches!(call, Call::Heuristic { .. }))
        );

        // Skipped shape falls back to Heuristic(1) with zero benchmarking.
        blas_mock::clear_calls();
        mock::clear_calls();
        gemm(&blas2, &stream, &buffers, [4, 512, 2560]).unwrap();
        assert!(blas_mock::calls().contains(&Call::Heuristic { requested: 1 }));
        assert_eq!(mock::calls(), []);

        // Changing runtime cuBLASLt version skips previously exported entries gracefully.
        blas_mock::reset();
        blas_mock::set_version(blas_mock::MOCK_VERSION + 100);
        let mut blas_ver_mismatch = Blas::with_library(&context, blas_mock::library()).unwrap();
        assert_eq!(
            blas_ver_mismatch.cublaslt_version(),
            (blas_mock::MOCK_VERSION + 100) as u64
        );
        let report_ver = blas_ver_mismatch.load_tuning(&exported, WORKSPACE).unwrap();
        assert_eq!(report_ver.loaded, 0);
        assert_eq!(report_ver.skipped_metadata, 1);

        // Without cublasLtGetVersion symbol, version falls back to 0 and rejects ALL entries
        // (including entries with cublaslt_version == 0).
        let mut blas_no_ver =
            Blas::with_library(&context, blas_mock::library_without_version_api()).unwrap();
        assert_eq!(blas_no_ver.cublaslt_version(), 0);
        let report_no_ver = blas_no_ver.load_tuning(&exported, WORKSPACE).unwrap();
        assert_eq!(report_no_ver.loaded, 0);
        assert_eq!(report_no_ver.skipped_metadata, 1);
        let zero_ver_table = CublasLtTuning {
            entries: vec![CublasLtAlgoEntry {
                cublaslt_version: 0,
                ..exported.entries[0].clone()
            }],
        };
        let report_zero_ver = blas_no_ver.load_tuning(&zero_ver_table, WORKSPACE).unwrap();
        assert_eq!(report_zero_ver.loaded, 0);
        assert_eq!(report_zero_ver.skipped_metadata, 1);

        // Atomic write replaces target cleanly with no leftover sibling temp files and cleans up on error.
        let tmp_dir =
            std::env::temp_dir().join(format!("sm80-cublaslt-atomic-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let atomic_path = tmp_dir.join("tuning.json");
        exported.write_atomic(&atomic_path).unwrap();
        assert_eq!(
            CublasLtTuning::parse(&std::fs::read_to_string(&atomic_path).unwrap()).unwrap(),
            exported
        );
        // Overwrite existing file atomically.
        exported.write_atomic(&atomic_path).unwrap();
        // Error path: renaming onto an existing directory fails and removes the temp file.
        let dir_target = tmp_dir.join("existing_dir");
        std::fs::create_dir_all(&dir_target).unwrap();
        assert!(exported.write_atomic(&dir_target).is_err());
        let leftovers: Vec<_> = std::fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "atomic write left temporary files behind: {leftovers:?}"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Without cublasLtMatmulAlgoCheck symbol, loaded entries are safely skipped.
        blas_mock::reset();
        let mut blas_no_check =
            Blas::with_library(&context, blas_mock::library_without_splitk_api()).unwrap();
        let report_no_check = blas_no_check.load_tuning(&exported, WORKSPACE).unwrap();
        assert_eq!(report_no_check.loaded, 0);
        assert_eq!(report_no_check.skipped_check, 1);
    }

    #[test]
    fn gemm_s8_s32_plan_layout_alignment_workspace_and_bf16_isolation() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let ws = context.allocate::<u8>(WORKSPACE).unwrap();
        let x = context.allocate::<i8>(512 * 256 + 16).unwrap();
        let w = context.allocate::<i8>(128 * 256 + 16).unwrap();
        let y = context.allocate::<i32>(512 * 128 + 16).unwrap();

        // 1. Dimension validation: M>0 (any integer), K%4==0, N%4==0.
        assert!(matches!(
            blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 0, 128, 256),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(matches!(
            blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 17, 126, 256),
            Err(CudaError::InvalidLaunch(_))
        ));
        assert!(matches!(
            blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 17, 128, 254),
            Err(CudaError::InvalidLaunch(_))
        ));
        // 2. Pointer alignment: < 4-byte aligned rejected; 4-byte allowed; 16-byte preferred.
        assert!(matches!(
            blas.gemm_s8_s32_with_offsets(&stream, &ws, &x, &w, &y, [1, 0, 0], 17, 128, 256),
            Err(CudaError::InvalidLaunch(_))
        ));

        // 3. 16-byte aligned dispatch with odd M=17 verifies exact COL descriptors and host i32 alpha=1, beta=0.
        blas_mock::clear_calls();
        blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 17, 128, 256)
            .unwrap();
        let calls = blas_mock::calls();
        assert!(calls.contains(&Call::DescCreate {
            compute: cublaslt::COMPUTE_32I,
            scale: cublaslt::R_32I,
        }));
        assert!(calls.contains(&Call::DescSetAttribute {
            attribute: cublaslt::DESC_TRANSA,
            value: cublaslt::OP_T,
        }));
        assert!(calls.contains(&Call::DescSetAttribute {
            attribute: cublaslt::DESC_TRANSB,
            value: cublaslt::OP_N,
        }));
        assert!(calls.contains(&Call::LayoutCreate {
            data_type: cublaslt::R_8I,
            rows: 256,
            cols: 128,
            ld: 256,
        }));
        assert!(calls.contains(&Call::LayoutCreate {
            data_type: cublaslt::R_8I,
            rows: 256,
            cols: 17,
            ld: 256,
        }));
        assert!(calls.contains(&Call::LayoutCreate {
            data_type: cublaslt::R_32I,
            rows: 128,
            cols: 17,
            ld: 128,
        }));
        assert!(calls.contains(&Call::PreferenceSetAttribute {
            attribute: cublaslt::PREF_MIN_ALIGNMENT_A_BYTES,
            value: 16,
        }));
        assert!(calls.contains(&Call::PreferenceSetAttribute {
            attribute: cublaslt::PREF_MIN_ALIGNMENT_D_BYTES,
            value: 16,
        }));
        let int8_matmuls: Vec<_> = calls
            .iter()
            .filter(|call| matches!(call, Call::MatmulInt8 { .. }))
            .collect();
        assert_eq!(int8_matmuls.len(), 1);
        assert!(matches!(
            int8_matmuls[0],
            Call::MatmulInt8 {
                a,
                b,
                c,
                d,
                alpha: 1,
                beta: 0,
                workspace,
                workspace_bytes,
                stream: st,
                ..
            } if *a == w.raw_address()
                && *b == x.raw_address()
                && *c == y.raw_address()
                && *d == y.raw_address()
                && *workspace == ws.raw_address()
                && *workspace % 256 == 0
                && *workspace_bytes == blas_mock::HEURISTIC_WORKSPACE
                && *st == stream.raw_handle()
        ));

        // 4. 4-byte aligned (not 16-byte aligned) offset selects a separate 4-byte-aligned plan.
        blas_mock::clear_calls();
        blas.gemm_s8_s32_with_offsets(&stream, &ws, &x, &w, &y, [4, 0, 0], 17, 128, 256)
            .unwrap();
        let align4_calls = blas_mock::calls();
        assert!(align4_calls.contains(&Call::PreferenceSetAttribute {
            attribute: cublaslt::PREF_MIN_ALIGNMENT_B_BYTES,
            value: 4,
        }));
        assert!(blas.has_s8_s32_plan(17, 128, 256, 16));
        assert!(blas.has_s8_s32_plan(17, 128, 256, 4));
        assert_eq!(blas.cached_s8_s32_plan_count(), 2);

        // 5. Strictly isolated from BF16 plans and BF16 tuning JSON export.
        assert_eq!(blas.cached_plan_count(), 0);
        assert!(blas.export_tuning().entries.is_empty());

        // 6. Undersized workspace rejected; stream capture rejects uncached plan creation.
        let tiny_ws = context.allocate::<u8>(256).unwrap();
        assert!(matches!(
            blas.gemm_s8_s32(&stream, &tiny_ws, &x, &w, &y, 512, 128, 256),
            Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                ..
            })
        ));
        stream
            .begin_capture(crate::cuda::CaptureMode::ThreadLocal)
            .unwrap();
        assert!(matches!(
            blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 512, 128, 256),
            Err(CudaError::InvalidLaunch(_))
        ));
        // Cached plan succeeds during capture without querying heuristics.
        let before = blas_mock::heuristics_during_capture();
        blas.gemm_s8_s32(&stream, &ws, &x, &w, &y, 17, 128, 256)
            .unwrap();
        assert_eq!(blas_mock::heuristics_during_capture(), before);
        let _graph = stream.end_capture().unwrap();

        // 7. Dropping Blas destroys every INT8 plan cleanly.
        blas_mock::clear_calls();
        drop(blas);
        let drop_calls = blas_mock::calls();
        assert_eq!(
            drop_calls
                .iter()
                .filter(|c| matches!(c, Call::DescDestroy))
                .count(),
            2
        );
        assert_eq!(
            drop_calls
                .iter()
                .filter(|c| matches!(c, Call::LayoutDestroy))
                .count(),
            6
        );
    }

    #[test]
    fn cublaslt_tuning_validates_sm_count_and_rejects_legacy_74sm_on_a100() {
        use super::super::{CublasLtAlgoEntry, CublasLtTuning};

        for sms in [70, 74, 80, 108, 122, 126] {
            mock::reset();
            mock::set_multiprocessor_count(sms);
            let ctx = Context::with_driver(mock::driver(), 0).unwrap();
            assert_eq!(ctx.sm_count(), sms as u32);
        }

        // Export a table from a 122-SM card0 context.
        mock::reset();
        mock::set_multiprocessor_count(122);
        blas_mock::reset();
        blas_mock::set_algo_check_workspace(8192);
        let ctx122 = Context::with_driver(mock::driver(), 0).unwrap();
        let stream122 = ctx122.stream().unwrap();
        let blas122 = Blas::with_library(&ctx122, blas_mock::library()).unwrap();
        let buffers = buffers(&ctx122, 5, 512, 2560);
        gemm(&blas122, &stream122, &buffers, [5, 512, 2560]).unwrap();
        let exported122 = blas122.export_tuning();
        assert_eq!(exported122.entries.len(), 1);
        assert_eq!(exported122.entries[0].sm_count, Some(122));
        let roundtrip = CublasLtTuning::parse(&exported122.to_json()).unwrap();
        assert_eq!(roundtrip, exported122);

        // Reloading on 122 SMs succeeds.
        let mut blas122_reload = Blas::with_library(&ctx122, blas_mock::library()).unwrap();
        let rep122 = blas122_reload.load_tuning(&roundtrip, WORKSPACE).unwrap();
        assert_eq!(rep122.loaded, 1);
        assert_eq!(rep122.skipped_metadata, 0);

        // Loading a 122-SM table on 126-SM card1 skips metadata mismatch instead of reusing stale tiles.
        mock::reset();
        mock::set_multiprocessor_count(126);
        blas_mock::reset();
        blas_mock::set_algo_check_workspace(8192);
        let ctx126 = Context::with_driver(mock::driver(), 0).unwrap();
        let mut blas126 = Blas::with_library(&ctx126, blas_mock::library()).unwrap();
        let rep126 = blas126.load_tuning(&roundtrip, WORKSPACE).unwrap();
        assert_eq!(rep126.loaded, 0);
        assert_eq!(rep126.skipped_metadata, 1);

        // Legacy table (sm_count: None) loads on 74-SM CMP 170HX but is rejected on 126-SM A100.
        let legacy = CublasLtTuning {
            entries: vec![CublasLtAlgoEntry {
                sm_count: None,
                ..exported122.entries[0].clone()
            }],
        };
        let legacy_parsed = CublasLtTuning::parse(&legacy.to_json()).unwrap();
        assert_eq!(legacy_parsed.entries[0].sm_count, None);
        let rep_legacy_126 = blas126.load_tuning(&legacy_parsed, WORKSPACE).unwrap();
        assert_eq!(rep_legacy_126.loaded, 0);
        assert_eq!(rep_legacy_126.skipped_metadata, 1);

        mock::reset();
        mock::set_multiprocessor_count(74);
        blas_mock::reset();
        blas_mock::set_algo_check_workspace(8192);
        let ctx74 = Context::with_driver(mock::driver(), 0).unwrap();
        let mut blas74 = Blas::with_library(&ctx74, blas_mock::library()).unwrap();
        let rep_legacy_74 = blas74.load_tuning(&legacy_parsed, WORKSPACE).unwrap();
        assert_eq!(rep_legacy_74.loaded, 1);
        assert_eq!(rep_legacy_74.skipped_metadata, 0);
    }

    #[test]
    #[ignore = "set SM80_CUBLASLT_LIBRARY to a real libcublasLt.so to check symbol names"]
    fn real_library_exports_every_symbol() {
        let path = std::env::var_os("SM80_CUBLASLT_LIBRARY").expect("SM80_CUBLASLT_LIBRARY");
        CublasLt::load(Some(Path::new(&path))).unwrap();
        CublasLt::load(None).unwrap();
    }
}
