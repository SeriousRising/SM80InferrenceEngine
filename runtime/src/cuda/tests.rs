use super::ffi::mock::{self, Operation};
use super::{Context, CudaError, Driver, LaunchConfig, Result};

fn context() -> Context {
    mock::reset();
    Context::with_driver(mock::driver(), 0).unwrap()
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

    let completion = stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 32),
            &[buffer.as_arg()],
        )
        .unwrap();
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
    let completion = stream
        .launch(
            &function,
            LaunchConfig::one_dimensional(1, 1),
            &[buffer.as_arg()],
        )
        .unwrap();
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
    mock::fail_once(Operation::EventRecord);
    expect_driver_error(
        stream.launch(
            &function,
            LaunchConfig::one_dimensional(1, 1),
            &[buffer.as_arg()],
        ),
        "cuEventRecord",
    );
    drop(buffer);
    mock::clear_calls();

    stream.synchronize().unwrap();
    assert!(mock::calls().contains(&Operation::MemoryFree));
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
