use super::ffi::mock::{self, Operation};
use super::{
    CaptureMode, CaptureStatus, Context, CudaError, Driver, GraphUpdateResult, LaunchConfig, Result,
};

fn context() -> Context {
    mock::reset();
    Context::with_driver(mock::driver(), 0).unwrap()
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
    let context = context();
    let stream = context.stream().unwrap();
    mock::fail_once(Operation::StreamBeginCapture);
    expect_driver_error(
        stream.begin_capture(CaptureMode::ThreadLocal),
        "cuStreamBeginCapture",
    );
    stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
    mock::fail_once(Operation::StreamEndCapture);
    expect_driver_error(stream.end_capture().map(|_| ()), "cuStreamEndCapture");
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

    use super::super::cublaslt::mock::{self as blas_mock, ALGORITHM, Call, HEURISTIC_WORKSPACE};
    use super::super::cublaslt::{self, CublasLt};
    use super::super::{
        Blas, CaptureMode, Context, CublasAlgorithm, CublasMeasurement, CublasShape, CublasTuning,
        CublasTuningEntry, CublasTuningMetadata, CudaError, DeviceBuffer, Stream,
    };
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

    fn algorithm(index: u64) -> CublasAlgorithm {
        let mut bytes = [0; 64];
        bytes[..8].copy_from_slice(&(ALGORITHM + index).to_ne_bytes());
        CublasAlgorithm {
            bytes,
            heuristic_index: index as u32,
            id: (ALGORITHM + index) as i32,
            tile_id: 0x10 + index as u32,
            stages_id: 0x20 + index as u32,
            split_k: if index == 1 { 4 } else { 1 },
            reduction_scheme: if index == 1 { 2 } else { 0 },
            workspace_bytes: HEURISTIC_WORKSPACE,
        }
    }

    fn metadata() -> CublasTuningMetadata {
        CublasTuningMetadata {
            cublaslt_version: blas_mock::VERSION,
            compute_capability_major: 8,
            compute_capability_minor: 0,
            device_name: "Mock SM80".to_owned(),
        }
    }

    fn tuning(shape: CublasShape) -> CublasTuning {
        CublasTuning {
            metadata: metadata(),
            entries: vec![CublasTuningEntry {
                shape,
                algorithm: algorithm(1),
                median_seconds: 0.00001,
            }],
            measurements: vec![CublasMeasurement {
                shape,
                algorithm: algorithm(0),
                median_seconds: 0.00002,
            }],
        }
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
    fn tuning_table_roundtrips_and_selects_only_an_exact_shape() {
        let context = context();
        let stream = context.stream().unwrap();
        let shape = CublasShape::new(5, 336, 10240);
        let table = tuning(shape);
        let text = table.to_json();
        let parsed = CublasTuning::parse(&text).unwrap();
        assert_eq!(parsed.measurements, table.measurements);
        assert_eq!(parsed.select(shape), Some(&algorithm(1)));
        assert_eq!(parsed.select(CublasShape::new(1, 336, 10240)), None);
        assert!(
            CublasTuning::parse(
                &text.replace("\"reduction_scheme\": 2", "\"reduction_scheme\": 1")
            )
            .is_err()
        );
        assert!(
            CublasTuning::parse(&text.replace(
                &format!("\"algo\": \"{}\"", algorithm(1).blob_hex()),
                "\"algo\": \"00\""
            ))
            .is_err()
        );

        blas_mock::reset();
        let blas =
            Blas::with_library_tuned(&context, blas_mock::library(), Some(&parsed), WORKSPACE)
                .unwrap();
        let buffers = buffers(&context, 5, 336, 10240);
        blas_mock::clear_calls();
        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.len(), 1);
        assert!(matches!(
            calls[0],
            Call::Matmul { algorithm, .. } if algorithm == ALGORITHM + 1
        ));

        blas_mock::clear_calls();
        gemm(&blas, &stream, &buffers, [1, 336, 10240]).unwrap();
        let calls = blas_mock::calls();
        assert!(calls.contains(&Call::Heuristic { requested: 1 }));
        assert!(matches!(
            calls.last(),
            Some(Call::Matmul { algorithm, .. }) if *algorithm == ALGORITHM
        ));
    }

    #[test]
    fn tuning_rejects_environment_mismatches_on_load_and_merge() {
        let context = context();
        let table = tuning(CublasShape::new(5, 336, 10240));
        for field in 0..3 {
            let mut mismatched = table.clone();
            match field {
                0 => mismatched.metadata.cublaslt_version += 1,
                1 => mismatched.metadata.compute_capability_major = 9,
                _ => mismatched.metadata.device_name = "Other GPU".to_owned(),
            }
            blas_mock::reset();
            let result = Blas::with_library_tuned(
                &context,
                blas_mock::library(),
                Some(&mismatched),
                WORKSPACE,
            );
            assert!(matches!(
                result,
                Err(CudaError::Tuning(message)) if message.contains("environment mismatch")
            ));
        }

        let mut left = table.clone();
        let mut right = table;
        right.metadata.cublaslt_version += 1;
        let error = left.merge(right).unwrap_err();
        assert!(error.to_string().contains("environment mismatch"));
    }

    #[test]
    fn tuning_rejects_duplicate_entries_and_inconsistent_reductions() {
        let text = tuning(CublasShape::new(5, 336, 10240)).to_json();
        let mut duplicate: serde_json::Value = serde_json::from_str(&text).unwrap();
        let entry = duplicate["entries"][0].clone();
        duplicate["entries"].as_array_mut().unwrap().push(entry);
        let error = CublasTuning::parse(&duplicate.to_string()).unwrap_err();
        assert!(error.to_string().contains("duplicate (m, n, k) entry"));

        for (split_k, reduction_scheme) in [(1, 2), (4, 0)] {
            let mut invalid: serde_json::Value = serde_json::from_str(&text).unwrap();
            invalid["entries"][0]["split_k"] = serde_json::json!(split_k);
            invalid["entries"][0]["reduction_scheme"] = serde_json::json!(reduction_scheme);
            assert!(CublasTuning::parse(&invalid.to_string()).is_err());
        }
    }

    #[test]
    fn tuned_plan_accepts_valid_algo_check_workspace_and_rejects_over_limit() {
        let context = context();
        let stream = context.stream().unwrap();
        let table = tuning(CublasShape::new(5, 336, 10240));
        let actual_workspace = HEURISTIC_WORKSPACE * 2;
        blas_mock::reset();
        blas_mock::set_algo_check_workspace(actual_workspace);
        let blas =
            Blas::with_library_tuned(&context, blas_mock::library(), Some(&table), WORKSPACE)
                .unwrap();
        let buffers = buffers(&context, 5, 336, 10240);
        let small = context.allocate::<u8>(actual_workspace - 1).unwrap();
        let result = blas.gemm_bf16(
            &stream, &small, &buffers.x, &buffers.w, &buffers.y, 5, 336, 10240,
        );
        assert!(matches!(
            result,
            Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected,
                ..
            }) if expected == actual_workspace
        ));
        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();

        blas_mock::reset();
        blas_mock::set_algo_check_workspace(WORKSPACE + 1);
        let result =
            Blas::with_library_tuned(&context, blas_mock::library(), Some(&table), WORKSPACE);
        assert!(matches!(
            result,
            Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected,
                actual: WORKSPACE,
            }) if expected == WORKSPACE + 1
        ));
    }

    #[test]
    fn tuned_plan_is_validated_at_load_and_captured_with_stable_workspace() {
        let context = context();
        let stream = context.stream().unwrap();
        let buffers = buffers(&context, 5, 336, 10240);
        let table = tuning(CublasShape::new(5, 336, 10240));
        blas_mock::reset();
        blas_mock::fail_once(blas_mock::Operation::AlgoCheck);
        expect_blas_error(
            Blas::with_library_tuned(&context, blas_mock::library(), Some(&table), WORKSPACE),
            "cublasLtMatmulAlgoCheck",
            7,
        );

        let blas =
            Blas::with_library_tuned(&context, blas_mock::library(), Some(&table), WORKSPACE)
                .unwrap();
        blas_mock::clear_calls();
        stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
        gemm(&blas, &stream, &buffers, [5, 336, 10240]).unwrap();
        let _graph = stream.end_capture().unwrap();
        let calls = blas_mock::calls();
        assert_eq!(calls.len(), 1);
        assert!(matches!(
            calls[0],
            Call::Matmul { algorithm, workspace, .. }
                if algorithm == ALGORITHM + 1 && workspace == buffers.workspace.address()
        ));
    }

    #[test]
    fn tuner_requests_32_and_measures_only_deterministic_candidates() {
        let context = context();
        let stream = context.stream().unwrap();
        let blas = blas(&context);
        let buffers = buffers(&context, 5, 336, 10240);
        blas_mock::clear_calls();
        let measurements = blas
            .tune_bf16(
                &stream,
                &buffers.workspace,
                &buffers.x,
                &buffers.w,
                &buffers.y,
                CublasShape::new(5, 336, 10240),
                2,
            )
            .unwrap();
        let batch = super::super::blas::TUNING_BATCH_REPETITIONS;
        assert_eq!(measurements.len(), 2);
        assert_eq!(measurements[0].algorithm, algorithm(0));
        assert_eq!(measurements[1].algorithm, algorithm(1));
        assert!(measurements.iter().all(|measurement| {
            (measurement.median_seconds - 0.00125 / batch as f64).abs() < f64::EPSILON
        }));
        let calls = blas_mock::calls();
        assert!(calls.contains(&Call::Heuristic { requested: 32 }));
        assert!(calls.contains(&Call::PreferenceSetAttribute {
            attribute: 3,
            value: 2,
        }));
        let matmuls: Vec<_> = calls
            .iter()
            .filter_map(|call| match call {
                Call::Matmul { algorithm, .. } => Some(*algorithm),
                _ => None,
            })
            .collect();
        assert_eq!(matmuls.len(), 2 * (3 + 2 * batch));
        assert!(matmuls.contains(&ALGORITHM));
        assert!(matmuls.contains(&(ALGORITHM + 1)));
        assert!(!matmuls.contains(&(ALGORITHM + 2)));

        let event_records = blas_mock::matmul_event_records();
        for candidate in 0..2 {
            let per_candidate =
                &event_records[candidate * (3 + 2 * batch)..(candidate + 1) * (3 + 2 * batch)];
            assert!(
                per_candidate[..3]
                    .iter()
                    .all(|count| *count == candidate * 4)
            );
            for sample in 0..2 {
                let begin = 3 + sample * batch;
                let expected = candidate * 4 + sample * 2 + 1;
                assert!(
                    per_candidate[begin..begin + batch]
                        .iter()
                        .all(|count| *count == expected),
                    "batch must contain {batch} matmuls between one event pair"
                );
            }
        }
        let driver_timing: Vec<_> = mock::calls()
            .into_iter()
            .filter(|operation| {
                matches!(
                    operation,
                    Operation::MemorySet8
                        | Operation::EventRecord
                        | Operation::EventSynchronize
                        | Operation::EventElapsedTime
                )
            })
            .collect();
        assert_eq!(driver_timing.len(), 4 * 5);
        for batch in driver_timing.as_chunks::<5>().0 {
            assert_eq!(
                batch,
                &[
                    Operation::MemorySet8,
                    Operation::EventRecord,
                    Operation::EventRecord,
                    Operation::EventSynchronize,
                    Operation::EventElapsedTime,
                ]
            );
        }
    }

    #[test]
    #[ignore = "set SM80_CUBLASLT_LIBRARY to a real libcublasLt.so to check symbol names"]
    fn real_library_exports_every_symbol() {
        let path = std::env::var_os("SM80_CUBLASLT_LIBRARY").expect("SM80_CUBLASLT_LIBRARY");
        CublasLt::load(Some(Path::new(&path))).unwrap();
        CublasLt::load(None).unwrap();
    }
}
