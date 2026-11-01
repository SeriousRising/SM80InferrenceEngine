use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::rc::Rc;

use super::{CudaError, LaunchConfig, Result};

pub(crate) type DevicePointer = u64;
pub(crate) type ContextHandle = *mut c_void;
pub(crate) type StreamHandle = *mut c_void;
pub(crate) type EventHandle = *mut c_void;
pub(crate) type ModuleHandle = *mut c_void;
pub(crate) type FunctionHandle = *mut c_void;
type DeviceHandle = c_int;
type DriverResult = c_int;

pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

type Init = unsafe extern "C" fn(c_uint) -> DriverResult;
type DeviceGetCount = unsafe extern "C" fn(*mut c_int) -> DriverResult;
type DeviceGet = unsafe extern "C" fn(*mut DeviceHandle, c_int) -> DriverResult;
type DeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, DeviceHandle) -> DriverResult;
type ContextCreate = unsafe extern "C" fn(*mut ContextHandle, c_uint, DeviceHandle) -> DriverResult;
type ContextDestroy = unsafe extern "C" fn(ContextHandle) -> DriverResult;
type StreamCreate = unsafe extern "C" fn(*mut StreamHandle, c_uint) -> DriverResult;
type StreamDestroy = unsafe extern "C" fn(StreamHandle) -> DriverResult;
type StreamSynchronize = unsafe extern "C" fn(StreamHandle) -> DriverResult;
type EventCreate = unsafe extern "C" fn(*mut EventHandle, c_uint) -> DriverResult;
type EventRecord = unsafe extern "C" fn(EventHandle, StreamHandle) -> DriverResult;
type EventSynchronize = unsafe extern "C" fn(EventHandle) -> DriverResult;
type EventElapsedTime = unsafe extern "C" fn(*mut f32, EventHandle, EventHandle) -> DriverResult;
type EventDestroy = unsafe extern "C" fn(EventHandle) -> DriverResult;
type MemoryAllocate = unsafe extern "C" fn(*mut DevicePointer, usize) -> DriverResult;
type MemoryFree = unsafe extern "C" fn(DevicePointer) -> DriverResult;
type MemoryAllocateHost = unsafe extern "C" fn(*mut *mut c_void, usize) -> DriverResult;
type MemoryFreeHost = unsafe extern "C" fn(*mut c_void) -> DriverResult;
type MemoryGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> DriverResult;
type CopyHostToDevice =
    unsafe extern "C" fn(DevicePointer, *const c_void, usize, StreamHandle) -> DriverResult;
type CopyDeviceToHost =
    unsafe extern "C" fn(*mut c_void, DevicePointer, usize, StreamHandle) -> DriverResult;
type CopyDeviceToDevice =
    unsafe extern "C" fn(DevicePointer, DevicePointer, usize, StreamHandle) -> DriverResult;
type CopyDeviceToDevice2D = unsafe extern "C" fn(*const Memory2D, StreamHandle) -> DriverResult;
type ModuleLoadData = unsafe extern "C" fn(*mut ModuleHandle, *const c_void) -> DriverResult;
type ModuleGetFunction =
    unsafe extern "C" fn(*mut FunctionHandle, ModuleHandle, *const c_char) -> DriverResult;
type LaunchKernel = unsafe extern "C" fn(
    FunctionHandle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    StreamHandle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> DriverResult;
type GetErrorName = unsafe extern "C" fn(DriverResult, *mut *const c_char) -> DriverResult;
type GetErrorString = unsafe extern "C" fn(DriverResult, *mut *const c_char) -> DriverResult;

#[repr(C)]
struct Memory2D {
    source_x_bytes: usize,
    source_y: usize,
    source_memory_type: c_uint,
    source_host: *const c_void,
    source_device: DevicePointer,
    source_array: *mut c_void,
    source_pitch: usize,
    destination_x_bytes: usize,
    destination_y: usize,
    destination_memory_type: c_uint,
    destination_host: *mut c_void,
    destination_device: DevicePointer,
    destination_array: *mut c_void,
    destination_pitch: usize,
    width_bytes: usize,
    height: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct DriverApi {
    init: Init,
    device_get_count: DeviceGetCount,
    device_get: DeviceGet,
    device_get_attribute: DeviceGetAttribute,
    context_create: ContextCreate,
    context_destroy: ContextDestroy,
    stream_create: StreamCreate,
    stream_destroy: StreamDestroy,
    stream_synchronize: StreamSynchronize,
    event_create: EventCreate,
    event_record: EventRecord,
    event_synchronize: EventSynchronize,
    event_elapsed_time: EventElapsedTime,
    event_destroy: EventDestroy,
    memory_allocate: MemoryAllocate,
    memory_free: MemoryFree,
    memory_allocate_host: MemoryAllocateHost,
    memory_free_host: MemoryFreeHost,
    memory_get_info: MemoryGetInfo,
    copy_host_to_device: CopyHostToDevice,
    copy_device_to_host: CopyDeviceToHost,
    copy_device_to_device: CopyDeviceToDevice,
    copy_device_to_device_2d: CopyDeviceToDevice2D,
    module_load_data: ModuleLoadData,
    module_get_function: ModuleGetFunction,
    launch_kernel: LaunchKernel,
    get_error_name: GetErrorName,
    get_error_string: GetErrorString,
}

pub(crate) struct Driver {
    api: DriverApi,
}

impl Driver {
    pub(crate) fn load() -> Result<Rc<Self>> {
        Self::load_library("libcuda.so.1")
    }

    pub(crate) fn load_library(library: &str) -> Result<Rc<Self>> {
        let library = DynamicLibrary::open(library)?;
        macro_rules! symbols {
            ($($field:ident: $type:ty = $name:literal / $v2:literal),+ $(,)?) => {
                DriverApi {
                    $($field: library.symbol::<$type>($v2, $name)?),+
                }
            };
        }
        let api = symbols! {
            init: Init = "cuInit" / "cuInit",
            device_get_count: DeviceGetCount = "cuDeviceGetCount" / "cuDeviceGetCount",
            device_get: DeviceGet = "cuDeviceGet" / "cuDeviceGet",
            device_get_attribute: DeviceGetAttribute = "cuDeviceGetAttribute" / "cuDeviceGetAttribute",
            context_create: ContextCreate = "cuCtxCreate" / "cuCtxCreate_v2",
            context_destroy: ContextDestroy = "cuCtxDestroy" / "cuCtxDestroy_v2",
            stream_create: StreamCreate = "cuStreamCreate" / "cuStreamCreate",
            stream_destroy: StreamDestroy = "cuStreamDestroy" / "cuStreamDestroy_v2",
            stream_synchronize: StreamSynchronize = "cuStreamSynchronize" / "cuStreamSynchronize",
            event_create: EventCreate = "cuEventCreate" / "cuEventCreate",
            event_record: EventRecord = "cuEventRecord" / "cuEventRecord",
            event_synchronize: EventSynchronize = "cuEventSynchronize" / "cuEventSynchronize",
            event_elapsed_time: EventElapsedTime = "cuEventElapsedTime" / "cuEventElapsedTime",
            event_destroy: EventDestroy = "cuEventDestroy" / "cuEventDestroy_v2",
            memory_allocate: MemoryAllocate = "cuMemAlloc" / "cuMemAlloc_v2",
            memory_free: MemoryFree = "cuMemFree" / "cuMemFree_v2",
            memory_allocate_host: MemoryAllocateHost = "cuMemAllocHost" / "cuMemAllocHost_v2",
            memory_free_host: MemoryFreeHost = "cuMemFreeHost" / "cuMemFreeHost",
            memory_get_info: MemoryGetInfo = "cuMemGetInfo" / "cuMemGetInfo_v2",
            copy_host_to_device: CopyHostToDevice = "cuMemcpyHtoDAsync" / "cuMemcpyHtoDAsync_v2",
            copy_device_to_host: CopyDeviceToHost = "cuMemcpyDtoHAsync" / "cuMemcpyDtoHAsync_v2",
            copy_device_to_device: CopyDeviceToDevice = "cuMemcpyDtoDAsync" / "cuMemcpyDtoDAsync_v2",
            copy_device_to_device_2d: CopyDeviceToDevice2D = "cuMemcpy2DAsync" / "cuMemcpy2DAsync_v2",
            module_load_data: ModuleLoadData = "cuModuleLoadData" / "cuModuleLoadData",
            module_get_function: ModuleGetFunction = "cuModuleGetFunction" / "cuModuleGetFunction",
            launch_kernel: LaunchKernel = "cuLaunchKernel" / "cuLaunchKernel",
            get_error_name: GetErrorName = "cuGetErrorName" / "cuGetErrorName",
            get_error_string: GetErrorString = "cuGetErrorString" / "cuGetErrorString",
        };
        Ok(Rc::new(Self { api }))
    }

    fn check(&self, result: DriverResult, operation: &'static str) -> Result<()> {
        if result == 0 {
            return Ok(());
        }
        Err(CudaError::Driver {
            operation,
            code: result,
            name: self.error_text(self.api.get_error_name, result, "CUDA_ERROR"),
            description: self.error_text(self.api.get_error_string, result, "CUDA driver error"),
        })
    }

    fn error_text(&self, function: GetErrorName, result: DriverResult, fallback: &str) -> String {
        let mut text = ptr::null();
        // SAFETY: text points to writable storage and the driver writes a static string on success.
        let status = unsafe { function(result, &mut text) };
        if status != 0 || text.is_null() {
            return fallback.to_owned();
        }
        // SAFETY: CUDA guarantees a NUL-terminated static string after a successful query.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    }

    pub(crate) fn init(&self) -> Result<()> {
        // SAFETY: function pointer is loaded from cuInit and flags is valid.
        self.check(unsafe { (self.api.init)(0) }, "cuInit")
    }

    pub(crate) fn device_count(&self) -> Result<c_int> {
        let mut count = 0;
        // SAFETY: count is a valid output pointer.
        self.check(
            unsafe { (self.api.device_get_count)(&mut count) },
            "cuDeviceGetCount",
        )?;
        Ok(count)
    }

    pub(crate) fn device_get(&self, ordinal: c_int) -> Result<DeviceHandle> {
        let mut device = 0;
        // SAFETY: device is a valid output pointer and ordinal was range checked.
        self.check(
            unsafe { (self.api.device_get)(&mut device, ordinal) },
            "cuDeviceGet",
        )?;
        Ok(device)
    }

    pub(crate) fn device_attribute(&self, device: DeviceHandle, attribute: c_int) -> Result<c_int> {
        let mut value = 0;
        // SAFETY: value is a valid output pointer and device is owned by the caller.
        self.check(
            unsafe { (self.api.device_get_attribute)(&mut value, attribute, device) },
            "cuDeviceGetAttribute",
        )?;
        Ok(value)
    }

    pub(crate) fn context_create(&self, device: DeviceHandle) -> Result<ContextHandle> {
        let mut context = ptr::null_mut();
        // SAFETY: context is a valid output pointer and device is valid.
        self.check(
            unsafe { (self.api.context_create)(&mut context, 0, device) },
            "cuCtxCreate",
        )?;
        Ok(context)
    }

    pub(crate) fn context_destroy(&self, context: ContextHandle) -> Result<()> {
        // SAFETY: the context handle is uniquely destroyed once by ContextInner.
        self.check(
            unsafe { (self.api.context_destroy)(context) },
            "cuCtxDestroy",
        )
    }

    pub(crate) fn stream_create(&self) -> Result<StreamHandle> {
        let mut stream = ptr::null_mut();
        // SAFETY: stream is a valid output pointer in the current context.
        self.check(
            unsafe { (self.api.stream_create)(&mut stream, 0) },
            "cuStreamCreate",
        )?;
        Ok(stream)
    }

    pub(crate) fn stream_destroy(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: the stream is synchronized and uniquely destroyed once.
        self.check(
            unsafe { (self.api.stream_destroy)(stream) },
            "cuStreamDestroy",
        )
    }

    pub(crate) fn stream_synchronize(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: stream remains alive for this call.
        self.check(
            unsafe { (self.api.stream_synchronize)(stream) },
            "cuStreamSynchronize",
        )
    }

    pub(crate) fn event_create(&self) -> Result<EventHandle> {
        let mut event = ptr::null_mut();
        // SAFETY: event is a valid output pointer in the current context.
        self.check(
            unsafe { (self.api.event_create)(&mut event, 0) },
            "cuEventCreate",
        )?;
        Ok(event)
    }

    pub(crate) fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<()> {
        // SAFETY: both handles remain alive and event is recorded on this stream.
        self.check(
            unsafe { (self.api.event_record)(event, stream) },
            "cuEventRecord",
        )
    }

    pub(crate) fn event_synchronize(&self, event: EventHandle) -> Result<()> {
        // SAFETY: event remains alive for this call.
        self.check(
            unsafe { (self.api.event_synchronize)(event) },
            "cuEventSynchronize",
        )
    }

    pub(crate) fn event_elapsed_time(&self, start: EventHandle, end: EventHandle) -> Result<f32> {
        let mut milliseconds = 0.0;
        // SAFETY: milliseconds is a valid output pointer and both events remain alive.
        self.check(
            unsafe { (self.api.event_elapsed_time)(&mut milliseconds, start, end) },
            "cuEventElapsedTime",
        )?;
        Ok(milliseconds)
    }

    pub(crate) fn event_destroy(&self, event: EventHandle) -> Result<()> {
        // SAFETY: the event is uniquely destroyed once after its last owner drops.
        self.check(unsafe { (self.api.event_destroy)(event) }, "cuEventDestroy")
    }

    pub(crate) fn memory_allocate(&self, bytes: usize) -> Result<DevicePointer> {
        let mut pointer = 0;
        // SAFETY: pointer is a valid output pointer and bytes is nonzero and checked.
        self.check(
            unsafe { (self.api.memory_allocate)(&mut pointer, bytes) },
            "cuMemAlloc",
        )?;
        Ok(pointer)
    }

    pub(crate) fn memory_free(&self, pointer: DevicePointer) -> Result<()> {
        // SAFETY: allocation ownership ensures this pointer is freed at most once.
        self.check(unsafe { (self.api.memory_free)(pointer) }, "cuMemFree")
    }

    pub(crate) fn memory_allocate_host(&self, bytes: usize) -> Result<*mut c_void> {
        let mut pointer = ptr::null_mut();
        // SAFETY: pointer is a valid output pointer and bytes is nonzero and checked.
        self.check(
            unsafe { (self.api.memory_allocate_host)(&mut pointer, bytes) },
            "cuMemAllocHost",
        )?;
        Ok(pointer)
    }

    pub(crate) fn memory_free_host(&self, pointer: *mut c_void) -> Result<()> {
        // SAFETY: allocation ownership ensures this pointer is freed at most once.
        self.check(
            unsafe { (self.api.memory_free_host)(pointer) },
            "cuMemFreeHost",
        )
    }

    /// (free, total) bytes of the current context's device.
    pub(crate) fn memory_get_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: both are valid output pointers; a context is current on this thread.
        self.check(
            unsafe { (self.api.memory_get_info)(&mut free, &mut total) },
            "cuMemGetInfo",
        )?;
        Ok((free, total))
    }

    pub(crate) fn copy_host_to_device(
        &self,
        destination: DevicePointer,
        source: *const c_void,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: the ownership layer retains both allocations until the copy fence completes.
        self.check(
            unsafe { (self.api.copy_host_to_device)(destination, source, bytes, stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub(crate) fn copy_device_to_host(
        &self,
        destination: *mut c_void,
        source: DevicePointer,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: the ownership layer retains both allocations and blocks host access until completion.
        self.check(
            unsafe { (self.api.copy_device_to_host)(destination, source, bytes, stream) },
            "cuMemcpyDtoHAsync",
        )
    }

    pub(crate) fn copy_device_to_device(
        &self,
        destination: DevicePointer,
        source: DevicePointer,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: the ownership layer retains both allocations until the copy fence completes.
        self.check(
            unsafe { (self.api.copy_device_to_device)(destination, source, bytes, stream) },
            "cuMemcpyDtoDAsync",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_device_to_device_2d(
        &self,
        destination: DevicePointer,
        destination_pitch: usize,
        source: DevicePointer,
        source_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let copy = Memory2D {
            source_x_bytes: 0,
            source_y: 0,
            source_memory_type: 2,
            source_host: ptr::null(),
            source_device: source,
            source_array: ptr::null_mut(),
            source_pitch,
            destination_x_bytes: 0,
            destination_y: 0,
            destination_memory_type: 2,
            destination_host: ptr::null_mut(),
            destination_device: destination,
            destination_array: ptr::null_mut(),
            destination_pitch,
            width_bytes,
            height,
        };
        // SAFETY: copy follows CUDA_MEMCPY2D layout and remains alive for this synchronous call.
        self.check(
            unsafe { (self.api.copy_device_to_device_2d)(&copy, stream) },
            "cuMemcpy2DAsync",
        )
    }

    pub(crate) fn module_load_data(&self, image: &[u8]) -> Result<ModuleHandle> {
        let mut module = ptr::null_mut();
        // SAFETY: image has a trailing NUL and remains alive for the entire load call.
        self.check(
            unsafe { (self.api.module_load_data)(&mut module, image.as_ptr().cast()) },
            "cuModuleLoadData",
        )?;
        Ok(module)
    }

    pub(crate) fn module_get_function(
        &self,
        module: ModuleHandle,
        name: &CStr,
    ) -> Result<FunctionHandle> {
        let mut function = ptr::null_mut();
        // SAFETY: function is a valid output pointer; module and name remain alive.
        self.check(
            unsafe { (self.api.module_get_function)(&mut function, module, name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(function)
    }

    pub(crate) fn launch_kernel(
        &self,
        function: FunctionHandle,
        config: LaunchConfig,
        stream: StreamHandle,
        arguments: &mut [*mut c_void],
    ) -> Result<()> {
        // SAFETY: each argument pointer addresses its typed value for this synchronous driver call.
        self.check(
            unsafe {
                (self.api.launch_kernel)(
                    function,
                    config.grid[0],
                    config.grid[1],
                    config.grid[2],
                    config.block[0],
                    config.block[1],
                    config.block[2],
                    config.shared_memory_bytes,
                    stream,
                    arguments.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
}

#[cfg(test)]
impl Driver {
    pub(crate) fn from_mock(api: DriverApi) -> Rc<Self> {
        Rc::new(Self { api })
    }
}

pub(super) struct DynamicLibrary {
    handle: *mut c_void,
}

impl DynamicLibrary {
    pub(super) fn open(library: &str) -> Result<Self> {
        let library_c = CString::new(library).map_err(|_| CudaError::LibraryLoad {
            library: library.to_owned(),
            message: "library name contains an interior NUL".to_owned(),
        })?;
        // SAFETY: library_c is NUL terminated; dlopen returns an opaque process-local handle.
        let handle = unsafe { dlopen(library_c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(CudaError::LibraryLoad {
                library: library.to_owned(),
                message: loader_error(),
            });
        }
        Ok(Self { handle })
    }

    pub(super) fn symbol<F: Copy>(&self, versioned: &'static str, base: &'static str) -> Result<F> {
        for name in [versioned, base] {
            let name_c = CString::new(name).expect("static symbol names contain no NUL");
            // SAFETY: handle is live and name_c is NUL terminated.
            let pointer = unsafe { dlsym(self.handle, name_c.as_ptr()) };
            if !pointer.is_null() {
                // SAFETY: each requested F is the exact CUDA C signature for this symbol.
                return Ok(unsafe { std::mem::transmute_copy(&pointer) });
            }
        }
        Err(CudaError::MissingSymbol(base))
    }
}

fn loader_error() -> String {
    // SAFETY: dlerror returns either null or a thread-local NUL-terminated diagnostic.
    let error = unsafe { dlerror() };
    if error.is_null() {
        "unknown dynamic loader error".to_owned()
    } else {
        // SAFETY: non-null dlerror results are NUL terminated.
        unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
    }
}

pub(crate) fn zero_host(pointer: *mut c_void, bytes: usize) {
    // SAFETY: the pinned allocation is live, uniquely owned, and at least bytes long.
    unsafe { pointer.write_bytes(0, bytes) }
}

pub(crate) fn host_slice<'a, T>(pointer: *const T, len: usize) -> &'a [T] {
    // SAFETY: PinnedBuffer keeps the allocation live and prevents access while CUDA writes it.
    unsafe { std::slice::from_raw_parts(pointer, len) }
}

pub(crate) fn host_slice_mut<'a, T>(pointer: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: the mutable borrow and in-flight check give exclusive access to the live allocation.
    unsafe { std::slice::from_raw_parts_mut(pointer, len) }
}

// The library handle intentionally lives for the process lifetime so loaded function pointers
// cannot be invalidated while contexts or driver-created objects still exist.
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

#[cfg(test)]
pub(crate) mod mock {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub(crate) enum Operation {
        Init,
        DeviceGetCount,
        DeviceGet,
        DeviceGetAttribute,
        ContextCreate,
        ContextDestroy,
        StreamCreate,
        StreamDestroy,
        StreamSynchronize,
        EventCreate,
        EventRecord,
        EventSynchronize,
        EventElapsedTime,
        EventDestroy,
        MemoryAllocate,
        MemoryFree,
        MemoryAllocateHost,
        MemoryFreeHost,
        MemoryGetInfo,
        CopyHostToDevice,
        CopyDeviceToHost,
        CopyDeviceToDevice,
        ModuleLoadData,
        ModuleGetFunction,
        LaunchKernel,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) struct LaunchRecord {
        pub name: String,
        pub grid: [u32; 3],
        pub block: [u32; 3],
        pub shared_memory_bytes: u32,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) struct DeviceCopy {
        pub source: DevicePointer,
        pub destination: DevicePointer,
        pub bytes: usize,
    }

    #[derive(Default)]
    struct State {
        calls: Vec<Operation>,
        failures: HashMap<Operation, DriverResult>,
        next_handle: usize,
        host_allocations: Vec<Box<[u8]>>,
        functions: HashMap<usize, String>,
        launches: Vec<LaunchRecord>,
        device_copies: Vec<DeviceCopy>,
        allocated_bytes: usize,
        /// (free, total) reported by cuMemGetInfo; None means 64 GiB free of 64 GiB.
        memory_info: Option<(usize, usize)>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    pub(crate) fn reset() {
        STATE.with(|state| *state.borrow_mut() = State::default());
    }

    pub(crate) fn calls() -> Vec<Operation> {
        STATE.with(|state| state.borrow().calls.clone())
    }

    pub(crate) fn clear_calls() {
        STATE.with(|state| state.borrow_mut().calls.clear());
    }

    pub(crate) fn launches() -> Vec<LaunchRecord> {
        STATE.with(|state| state.borrow().launches.clone())
    }

    pub(crate) fn clear_launches() {
        STATE.with(|state| state.borrow_mut().launches.clear());
    }

    /// Bytes requested from cuMemAlloc since the last reset (frees are not subtracted).
    pub(crate) fn allocated_bytes() -> usize {
        STATE.with(|state| state.borrow().allocated_bytes)
    }

    pub(crate) fn set_memory_info(free: usize, total: usize) {
        STATE.with(|state| state.borrow_mut().memory_info = Some((free, total)));
    }

    pub(crate) fn device_copies() -> Vec<DeviceCopy> {
        STATE.with(|state| state.borrow().device_copies.clone())
    }

    pub(crate) fn clear_device_copies() {
        STATE.with(|state| state.borrow_mut().device_copies.clear());
    }

    pub(crate) fn fail_once(operation: Operation) {
        STATE.with(|state| {
            state.borrow_mut().failures.insert(operation, 999);
        });
    }

    fn record(operation: Operation) -> DriverResult {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.calls.push(operation);
            state.failures.remove(&operation).unwrap_or(0)
        })
    }

    fn handle() -> usize {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.next_handle += 1;
            0x1000 + state.next_handle * 0x100
        })
    }

    unsafe extern "C" fn init(_: c_uint) -> DriverResult {
        record(Operation::Init)
    }

    unsafe extern "C" fn device_get_count(count: *mut c_int) -> DriverResult {
        let result = record(Operation::DeviceGetCount);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *count = 1 };
        }
        result
    }

    unsafe extern "C" fn device_get(device: *mut DeviceHandle, _: c_int) -> DriverResult {
        let result = record(Operation::DeviceGet);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *device = 7 };
        }
        result
    }

    unsafe extern "C" fn device_get_attribute(
        value: *mut c_int,
        attribute: c_int,
        _: DeviceHandle,
    ) -> DriverResult {
        let result = record(Operation::DeviceGetAttribute);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe {
                *value = if attribute == DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR {
                    8
                } else {
                    0
                }
            };
        }
        result
    }

    unsafe extern "C" fn context_create(
        context: *mut ContextHandle,
        _: c_uint,
        _: DeviceHandle,
    ) -> DriverResult {
        let result = record(Operation::ContextCreate);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *context = handle() as ContextHandle };
        }
        result
    }

    unsafe extern "C" fn context_destroy(_: ContextHandle) -> DriverResult {
        record(Operation::ContextDestroy)
    }

    unsafe extern "C" fn stream_create(stream: *mut StreamHandle, _: c_uint) -> DriverResult {
        let result = record(Operation::StreamCreate);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *stream = handle() as StreamHandle };
        }
        result
    }

    unsafe extern "C" fn stream_destroy(_: StreamHandle) -> DriverResult {
        record(Operation::StreamDestroy)
    }

    unsafe extern "C" fn stream_synchronize(_: StreamHandle) -> DriverResult {
        record(Operation::StreamSynchronize)
    }

    unsafe extern "C" fn event_create(event: *mut EventHandle, _: c_uint) -> DriverResult {
        let result = record(Operation::EventCreate);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *event = handle() as EventHandle };
        }
        result
    }

    unsafe extern "C" fn event_record(_: EventHandle, _: StreamHandle) -> DriverResult {
        record(Operation::EventRecord)
    }

    unsafe extern "C" fn event_synchronize(_: EventHandle) -> DriverResult {
        record(Operation::EventSynchronize)
    }

    unsafe extern "C" fn event_elapsed_time(
        elapsed: *mut f32,
        _: EventHandle,
        _: EventHandle,
    ) -> DriverResult {
        let result = record(Operation::EventElapsedTime);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *elapsed = 1.25 };
        }
        result
    }

    unsafe extern "C" fn event_destroy(_: EventHandle) -> DriverResult {
        record(Operation::EventDestroy)
    }

    unsafe extern "C" fn memory_allocate(
        pointer: *mut DevicePointer,
        bytes: usize,
    ) -> DriverResult {
        let result = record(Operation::MemoryAllocate);
        if result == 0 {
            STATE.with(|state| state.borrow_mut().allocated_bytes += bytes);
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *pointer = handle() as DevicePointer };
        }
        result
    }

    unsafe extern "C" fn memory_free(_: DevicePointer) -> DriverResult {
        record(Operation::MemoryFree)
    }

    unsafe extern "C" fn memory_allocate_host(
        pointer: *mut *mut c_void,
        bytes: usize,
    ) -> DriverResult {
        let result = record(Operation::MemoryAllocateHost);
        if result == 0 {
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let mut allocation = vec![0; bytes].into_boxed_slice();
                // SAFETY: mock receives the same valid output pointer as the real driver.
                unsafe { *pointer = allocation.as_mut_ptr().cast() };
                state.host_allocations.push(allocation);
            });
        }
        result
    }

    unsafe extern "C" fn memory_free_host(_: *mut c_void) -> DriverResult {
        record(Operation::MemoryFreeHost)
    }

    unsafe extern "C" fn memory_get_info(free: *mut usize, total: *mut usize) -> DriverResult {
        let result = record(Operation::MemoryGetInfo);
        if result == 0 {
            let (bytes_free, bytes_total) = STATE
                .with(|state| state.borrow().memory_info)
                .unwrap_or((64 << 30, 64 << 30));
            // SAFETY: mock receives the same valid output pointers as the real driver.
            unsafe {
                *free = bytes_free;
                *total = bytes_total;
            }
        }
        result
    }

    unsafe extern "C" fn copy_host_to_device(
        _: DevicePointer,
        _: *const c_void,
        _: usize,
        _: StreamHandle,
    ) -> DriverResult {
        record(Operation::CopyHostToDevice)
    }

    unsafe extern "C" fn copy_device_to_host(
        _: *mut c_void,
        _: DevicePointer,
        _: usize,
        _: StreamHandle,
    ) -> DriverResult {
        record(Operation::CopyDeviceToHost)
    }

    unsafe extern "C" fn copy_device_to_device(
        destination: DevicePointer,
        source: DevicePointer,
        bytes: usize,
        _: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyDeviceToDevice);
        if result == 0 {
            STATE.with(|state| {
                state.borrow_mut().device_copies.push(DeviceCopy {
                    source,
                    destination,
                    bytes,
                });
            });
        }
        result
    }

    unsafe extern "C" fn copy_device_to_device_2d(
        copy: *const Memory2D,
        _: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyDeviceToDevice);
        if result == 0 {
            // SAFETY: the safe wrapper supplies a live descriptor for this call.
            let copy = unsafe { &*copy };
            STATE.with(|state| {
                state.borrow_mut().device_copies.push(DeviceCopy {
                    source: copy.source_device,
                    destination: copy.destination_device,
                    bytes: copy.width_bytes * copy.height,
                });
            });
        }
        result
    }

    unsafe extern "C" fn module_load_data(
        module: *mut ModuleHandle,
        _: *const c_void,
    ) -> DriverResult {
        let result = record(Operation::ModuleLoadData);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *module = handle() as ModuleHandle };
        }
        result
    }

    unsafe extern "C" fn module_get_function(
        function: *mut FunctionHandle,
        _: ModuleHandle,
        name: *const c_char,
    ) -> DriverResult {
        let result = record(Operation::ModuleGetFunction);
        if result == 0 {
            let handle = handle();
            // SAFETY: mock receives the same valid output pointer and NUL-terminated name as the real driver.
            unsafe { *function = handle as FunctionHandle };
            // SAFETY: CUDA function names are NUL terminated for the duration of this call.
            let name = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            STATE.with(|state| {
                state.borrow_mut().functions.insert(handle, name);
            });
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn launch_kernel(
        function: FunctionHandle,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_memory_bytes: c_uint,
        _: StreamHandle,
        _: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> DriverResult {
        let result = record(Operation::LaunchKernel);
        if result == 0 {
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let name = state
                    .functions
                    .get(&(function as usize))
                    .cloned()
                    .unwrap_or_default();
                state.launches.push(LaunchRecord {
                    name,
                    grid: [grid_x, grid_y, grid_z],
                    block: [block_x, block_y, block_z],
                    shared_memory_bytes,
                });
            });
        }
        result
    }

    unsafe extern "C" fn get_error_name(_: DriverResult, text: *mut *const c_char) -> DriverResult {
        // SAFETY: static NUL-terminated text and valid output pointer.
        unsafe { *text = c"MOCK_ERROR".as_ptr() };
        0
    }

    unsafe extern "C" fn get_error_string(
        _: DriverResult,
        text: *mut *const c_char,
    ) -> DriverResult {
        // SAFETY: static NUL-terminated text and valid output pointer.
        unsafe { *text = c"mock failure".as_ptr() };
        0
    }

    pub(crate) fn driver() -> Rc<Driver> {
        Driver::from_mock(DriverApi {
            init,
            device_get_count,
            device_get,
            device_get_attribute,
            context_create,
            context_destroy,
            stream_create,
            stream_destroy,
            stream_synchronize,
            event_create,
            event_record,
            event_synchronize,
            event_elapsed_time,
            event_destroy,
            memory_allocate,
            memory_free,
            memory_allocate_host,
            memory_free_host,
            memory_get_info,
            copy_host_to_device,
            copy_device_to_host,
            copy_device_to_device,
            copy_device_to_device_2d,
            module_load_data,
            module_get_function,
            launch_kernel,
            get_error_name,
            get_error_string,
        })
    }
}
