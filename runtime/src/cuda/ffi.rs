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
pub(crate) type GraphHandle = *mut c_void;
pub(crate) type GraphExecHandle = *mut c_void;
pub(crate) type GraphNodeHandle = *mut c_void;
type DeviceHandle = c_int;
type DriverResult = c_int;

pub(crate) const DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(crate) const DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub(crate) const FUNCTION_ATTRIBUTE_NUM_REGS: c_int = 4;
pub(crate) const FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

type Init = unsafe extern "C" fn(c_uint) -> DriverResult;
type DeviceGetCount = unsafe extern "C" fn(*mut c_int) -> DriverResult;
type DeviceGet = unsafe extern "C" fn(*mut DeviceHandle, c_int) -> DriverResult;
type DeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, DeviceHandle) -> DriverResult;
type ContextCreate = unsafe extern "C" fn(*mut ContextHandle, c_uint, DeviceHandle) -> DriverResult;
type ContextDestroy = unsafe extern "C" fn(ContextHandle) -> DriverResult;
type ContextSetCurrent = unsafe extern "C" fn(ContextHandle) -> DriverResult;
type DeviceCanAccessPeer =
    unsafe extern "C" fn(*mut c_int, DeviceHandle, DeviceHandle) -> DriverResult;
type ContextEnablePeerAccess = unsafe extern "C" fn(ContextHandle, c_uint) -> DriverResult;
type StreamCreate = unsafe extern "C" fn(*mut StreamHandle, c_uint) -> DriverResult;
type StreamDestroy = unsafe extern "C" fn(StreamHandle) -> DriverResult;
type StreamSynchronize = unsafe extern "C" fn(StreamHandle) -> DriverResult;
type StreamWaitEvent = unsafe extern "C" fn(StreamHandle, EventHandle, c_uint) -> DriverResult;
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
/// `cuMemcpyPeerAsync(dst, dstCtx, src, srcCtx, bytes, stream)` (CUDA 13.1 `cuda.h`).
type CopyPeer = unsafe extern "C" fn(
    DevicePointer,
    ContextHandle,
    DevicePointer,
    ContextHandle,
    usize,
    StreamHandle,
) -> DriverResult;
type CopyDeviceToDevice2D = unsafe extern "C" fn(*const Memory2D, StreamHandle) -> DriverResult;
type ModuleLoadData = unsafe extern "C" fn(*mut ModuleHandle, *const c_void) -> DriverResult;
type ModuleGetFunction =
    unsafe extern "C" fn(*mut FunctionHandle, ModuleHandle, *const c_char) -> DriverResult;
type FunctionSetAttribute = unsafe extern "C" fn(FunctionHandle, c_int, c_uint) -> DriverResult;
type FunctionGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, FunctionHandle) -> DriverResult;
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
// Graph entry points, checked against the CUDA 13.1 driver header (`cuda.h`, CUDA_VERSION
// 13010) bundled with Triton 3.7.1 under `.local/triton-venv`. Capture modes
// (CUstreamCaptureMode): GLOBAL=0, THREAD_LOCAL=1, RELAXED=2. Capture statuses
// (CUstreamCaptureStatus): NONE=0, ACTIVE=1, INVALIDATED=2. Node types (CUgraphNodeType):
// KERNEL=0, MEMCPY=1, MEMSET=2, HOST=3. Instantiate flags (CUgraphInstantiate_flags):
// AUTO_FREE_ON_LAUNCH=1, UPLOAD=2, DEVICE_LAUNCH=4, USE_NODE_PRIORITY=8; we pass 0.
type StreamBeginCapture = unsafe extern "C" fn(StreamHandle, c_int) -> DriverResult;
type StreamEndCapture = unsafe extern "C" fn(StreamHandle, *mut GraphHandle) -> DriverResult;
type StreamIsCapturing = unsafe extern "C" fn(StreamHandle, *mut c_int) -> DriverResult;
type GraphInstantiate =
    unsafe extern "C" fn(*mut GraphExecHandle, GraphHandle, u64) -> DriverResult;
type GraphLaunch = unsafe extern "C" fn(GraphExecHandle, StreamHandle) -> DriverResult;
type GraphExecDestroy = unsafe extern "C" fn(GraphExecHandle) -> DriverResult;
type GraphDestroy = unsafe extern "C" fn(GraphHandle) -> DriverResult;
type GraphGetNodes =
    unsafe extern "C" fn(GraphHandle, *mut GraphNodeHandle, *mut usize) -> DriverResult;
type GraphNodeGetType = unsafe extern "C" fn(GraphNodeHandle, *mut c_int) -> DriverResult;
type GraphKernelNodeGetParams =
    unsafe extern "C" fn(GraphNodeHandle, *mut KernelNodeParams) -> DriverResult;
type GraphExecKernelNodeSetParams =
    unsafe extern "C" fn(GraphExecHandle, GraphNodeHandle, *const KernelNodeParams) -> DriverResult;
type GraphExecUpdate = unsafe extern "C" fn(
    GraphExecHandle,
    GraphHandle,
    *mut GraphExecUpdateResultInfo,
) -> DriverResult;

/// `CUDA_KERNEL_NODE_PARAMS_v2` (the type `CUDA_KERNEL_NODE_PARAMS` aliases in CUDA 13.1):
/// pointer, seven u32, two pointer arrays, then the v2 `kern`/`ctx` pair.
#[repr(C)]
pub(crate) struct KernelNodeParams {
    pub func: FunctionHandle,
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: ContextHandle,
}

const _: () = assert!(std::mem::size_of::<KernelNodeParams>() == 72);

/// `CUgraphExecUpdateResultInfo`: a `CUgraphExecUpdateResult` (SUCCESS=0, ERROR=1,
/// TOPOLOGY_CHANGED=2, NODE_TYPE_CHANGED=3, FUNCTION_CHANGED=4, PARAMETERS_CHANGED=5,
/// NOT_SUPPORTED=6, UNSUPPORTED_FUNCTION_CHANGE=7, ATTRIBUTES_CHANGED=8) and two nodes.
#[repr(C)]
pub(crate) struct GraphExecUpdateResultInfo {
    pub result: c_int,
    pub error_node: GraphNodeHandle,
    pub error_from_node: GraphNodeHandle,
}

const _: () = assert!(std::mem::size_of::<GraphExecUpdateResultInfo>() == 24);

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
    context_set_current: ContextSetCurrent,
    device_can_access_peer: DeviceCanAccessPeer,
    context_enable_peer_access: ContextEnablePeerAccess,
    stream_create: StreamCreate,
    stream_destroy: StreamDestroy,
    stream_synchronize: StreamSynchronize,
    stream_wait_event: StreamWaitEvent,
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
    copy_peer: CopyPeer,
    module_load_data: ModuleLoadData,
    module_get_function: ModuleGetFunction,
    function_set_attribute: FunctionSetAttribute,
    function_get_attribute: FunctionGetAttribute,
    launch_kernel: LaunchKernel,
    get_error_name: GetErrorName,
    get_error_string: GetErrorString,
    stream_begin_capture: StreamBeginCapture,
    stream_end_capture: StreamEndCapture,
    stream_is_capturing: StreamIsCapturing,
    graph_instantiate: GraphInstantiate,
    graph_launch: GraphLaunch,
    graph_exec_destroy: GraphExecDestroy,
    graph_destroy: GraphDestroy,
    graph_get_nodes: GraphGetNodes,
    graph_node_get_type: GraphNodeGetType,
    graph_kernel_node_get_params: GraphKernelNodeGetParams,
    graph_exec_kernel_node_set_params: GraphExecKernelNodeSetParams,
    graph_exec_update: GraphExecUpdate,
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
            context_set_current: ContextSetCurrent = "cuCtxSetCurrent" / "cuCtxSetCurrent",
            device_can_access_peer: DeviceCanAccessPeer = "cuDeviceCanAccessPeer" / "cuDeviceCanAccessPeer",
            context_enable_peer_access: ContextEnablePeerAccess = "cuCtxEnablePeerAccess" / "cuCtxEnablePeerAccess",
            stream_create: StreamCreate = "cuStreamCreate" / "cuStreamCreate",
            stream_destroy: StreamDestroy = "cuStreamDestroy" / "cuStreamDestroy_v2",
            stream_synchronize: StreamSynchronize = "cuStreamSynchronize" / "cuStreamSynchronize",
            stream_wait_event: StreamWaitEvent = "cuStreamWaitEvent" / "cuStreamWaitEvent",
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
            copy_peer: CopyPeer = "cuMemcpyPeerAsync" / "cuMemcpyPeerAsync",
            module_load_data: ModuleLoadData = "cuModuleLoadData" / "cuModuleLoadData",
            module_get_function: ModuleGetFunction = "cuModuleGetFunction" / "cuModuleGetFunction",
            function_set_attribute: FunctionSetAttribute = "cuFuncSetAttribute" / "cuFuncSetAttribute",
            function_get_attribute: FunctionGetAttribute = "cuFuncGetAttribute" / "cuFuncGetAttribute",
            launch_kernel: LaunchKernel = "cuLaunchKernel" / "cuLaunchKernel",
            get_error_name: GetErrorName = "cuGetErrorName" / "cuGetErrorName",
            get_error_string: GetErrorString = "cuGetErrorString" / "cuGetErrorString",
            stream_begin_capture: StreamBeginCapture = "cuStreamBeginCapture_v2" / "cuStreamBeginCapture_v2",
            stream_end_capture: StreamEndCapture = "cuStreamEndCapture" / "cuStreamEndCapture",
            stream_is_capturing: StreamIsCapturing = "cuStreamIsCapturing" / "cuStreamIsCapturing",
            graph_instantiate: GraphInstantiate = "cuGraphInstantiateWithFlags" / "cuGraphInstantiateWithFlags",
            graph_launch: GraphLaunch = "cuGraphLaunch" / "cuGraphLaunch",
            graph_exec_destroy: GraphExecDestroy = "cuGraphExecDestroy" / "cuGraphExecDestroy",
            graph_destroy: GraphDestroy = "cuGraphDestroy" / "cuGraphDestroy",
            graph_get_nodes: GraphGetNodes = "cuGraphGetNodes" / "cuGraphGetNodes",
            graph_node_get_type: GraphNodeGetType = "cuGraphNodeGetType" / "cuGraphNodeGetType",
            graph_kernel_node_get_params: GraphKernelNodeGetParams = "cuGraphKernelNodeGetParams_v2" / "cuGraphKernelNodeGetParams_v2",
            graph_exec_kernel_node_set_params: GraphExecKernelNodeSetParams = "cuGraphExecKernelNodeSetParams_v2" / "cuGraphExecKernelNodeSetParams_v2",
            graph_exec_update: GraphExecUpdate = "cuGraphExecUpdate_v2" / "cuGraphExecUpdate_v2",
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

    pub(crate) fn device_can_access_peer(
        &self,
        device: DeviceHandle,
        peer: DeviceHandle,
    ) -> Result<bool> {
        let mut can_access = 0;
        // SAFETY: can_access is a valid output pointer and both handles came from cuDeviceGet.
        self.check(
            unsafe { (self.api.device_can_access_peer)(&mut can_access, device, peer) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(can_access != 0)
    }

    pub(crate) fn context_enable_peer_access(&self, peer: ContextHandle) -> Result<()> {
        // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED (704): enabling is idempotent
        // for callers, so a second enable (or one done by another owner of
        // this context pair) is success, not an error.
        const PEER_ACCESS_ALREADY_ENABLED: DriverResult = 704;
        // SAFETY: the caller made its own context current; peer is a live context handle.
        let result = unsafe { (self.api.context_enable_peer_access)(peer, 0) };
        if result == PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        self.check(result, "cuCtxEnablePeerAccess")
    }

    pub(crate) fn context_set_current(&self, context: ContextHandle) -> Result<()> {
        self.check(
            unsafe { (self.api.context_set_current)(context) },
            "cuCtxSetCurrent",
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

    pub(crate) fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<()> {
        // SAFETY: both handles remain alive; CUDA orders the wait on the destination stream.
        self.check(
            unsafe { (self.api.stream_wait_event)(stream, event, 0) },
            "cuStreamWaitEvent",
        )
    }

    pub(crate) fn event_create(&self) -> Result<EventHandle> {
        self.event_create_flags(0)
    }

    pub(crate) fn event_create_flags(&self, flags: u32) -> Result<EventHandle> {
        let mut event = ptr::null_mut();
        // SAFETY: event is a valid output pointer in the current context.
        self.check(
            unsafe { (self.api.event_create)(&mut event, flags) },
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

    pub(crate) fn copy_peer(
        &self,
        destination: DevicePointer,
        destination_context: ContextHandle,
        source: DevicePointer,
        source_context: ContextHandle,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: the ownership layer retains both allocations until the copy
        // fence completes; peer access was enabled between the contexts.
        self.check(
            unsafe {
                (self.api.copy_peer)(
                    destination,
                    destination_context,
                    source,
                    source_context,
                    bytes,
                    stream,
                )
            },
            "cuMemcpyPeerAsync",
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

    pub(crate) fn function_set_attribute(
        &self,
        function: FunctionHandle,
        attribute: c_int,
        value: c_uint,
    ) -> Result<()> {
        self.check(
            unsafe { (self.api.function_set_attribute)(function, attribute, value) },
            "cuFuncSetAttribute",
        )
    }

    pub(crate) fn function_get_attribute(
        &self,
        function: FunctionHandle,
        attribute: c_int,
    ) -> Result<c_int> {
        let mut value = 0;
        self.check(
            unsafe { (self.api.function_get_attribute)(&mut value, attribute, function) },
            "cuFuncGetAttribute",
        )?;
        Ok(value)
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

    pub(crate) fn stream_begin_capture(&self, stream: StreamHandle, mode: c_int) -> Result<()> {
        // SAFETY: stream remains alive; mode is a CUstreamCaptureMode value from the safe layer.
        self.check(
            unsafe { (self.api.stream_begin_capture)(stream, mode) },
            "cuStreamBeginCapture",
        )
    }

    pub(crate) fn stream_end_capture(&self, stream: StreamHandle) -> Result<GraphHandle> {
        let mut graph = ptr::null_mut();
        // SAFETY: graph is a valid output pointer and the stream is capturing.
        self.check(
            unsafe { (self.api.stream_end_capture)(stream, &mut graph) },
            "cuStreamEndCapture",
        )?;
        Ok(graph)
    }

    pub(crate) fn stream_is_capturing(&self, stream: StreamHandle) -> Result<c_int> {
        let mut status = 0;
        // SAFETY: status is a valid output pointer and the stream remains alive.
        self.check(
            unsafe { (self.api.stream_is_capturing)(stream, &mut status) },
            "cuStreamIsCapturing",
        )?;
        Ok(status)
    }

    pub(crate) fn graph_instantiate(&self, graph: GraphHandle) -> Result<GraphExecHandle> {
        let mut exec = ptr::null_mut();
        // SAFETY: exec is a valid output pointer; flags 0 selects no instantiate flags.
        self.check(
            unsafe { (self.api.graph_instantiate)(&mut exec, graph, 0) },
            "cuGraphInstantiateWithFlags",
        )?;
        Ok(exec)
    }

    pub(crate) fn graph_launch(&self, exec: GraphExecHandle, stream: StreamHandle) -> Result<()> {
        // SAFETY: the safe layer keeps the exec and its referenced buffers alive until a fence.
        self.check(
            unsafe { (self.api.graph_launch)(exec, stream) },
            "cuGraphLaunch",
        )
    }

    pub(crate) fn graph_exec_destroy(&self, exec: GraphExecHandle) -> Result<()> {
        // SAFETY: the exec is uniquely destroyed once by its owner.
        self.check(
            unsafe { (self.api.graph_exec_destroy)(exec) },
            "cuGraphExecDestroy",
        )
    }

    pub(crate) fn graph_destroy(&self, graph: GraphHandle) -> Result<()> {
        // SAFETY: the graph is uniquely destroyed once by its owner.
        self.check(unsafe { (self.api.graph_destroy)(graph) }, "cuGraphDestroy")
    }

    pub(crate) fn graph_nodes(&self, graph: GraphHandle) -> Result<Vec<GraphNodeHandle>> {
        let mut count = 0;
        // SAFETY: a null node array asks only for the node count.
        self.check(
            unsafe { (self.api.graph_get_nodes)(graph, ptr::null_mut(), &mut count) },
            "cuGraphGetNodes",
        )?;
        let mut nodes = vec![ptr::null_mut(); count];
        if count > 0 {
            let mut written = count;
            // SAFETY: nodes has room for the count just queried from this unchanging graph.
            self.check(
                unsafe { (self.api.graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut written) },
                "cuGraphGetNodes",
            )?;
            nodes.truncate(written);
        }
        Ok(nodes)
    }

    pub(crate) fn graph_node_type(&self, node: GraphNodeHandle) -> Result<c_int> {
        let mut node_type = 0;
        // SAFETY: node_type is a valid output pointer and the node belongs to a live graph.
        self.check(
            unsafe { (self.api.graph_node_get_type)(node, &mut node_type) },
            "cuGraphNodeGetType",
        )?;
        Ok(node_type)
    }

    pub(crate) fn graph_kernel_node_config(&self, node: GraphNodeHandle) -> Result<LaunchConfig> {
        let mut params = KernelNodeParams {
            func: ptr::null_mut(),
            grid_dim_x: 0,
            grid_dim_y: 0,
            grid_dim_z: 0,
            block_dim_x: 0,
            block_dim_y: 0,
            block_dim_z: 0,
            shared_mem_bytes: 0,
            kernel_params: ptr::null_mut(),
            extra: ptr::null_mut(),
            kern: ptr::null_mut(),
            ctx: ptr::null_mut(),
        };
        // SAFETY: params follows CUDA_KERNEL_NODE_PARAMS_v2 layout; only the launch
        // dimensions are read back, never the driver-owned argument pointers.
        self.check(
            unsafe { (self.api.graph_kernel_node_get_params)(node, &mut params) },
            "cuGraphKernelNodeGetParams",
        )?;
        Ok(LaunchConfig::new(
            [params.grid_dim_x, params.grid_dim_y, params.grid_dim_z],
            [params.block_dim_x, params.block_dim_y, params.block_dim_z],
            params.shared_mem_bytes,
        ))
    }

    pub(crate) fn graph_exec_kernel_node_set_params(
        &self,
        exec: GraphExecHandle,
        node: GraphNodeHandle,
        function: FunctionHandle,
        config: LaunchConfig,
        arguments: &mut [*mut c_void],
    ) -> Result<()> {
        let params = KernelNodeParams {
            func: function,
            grid_dim_x: config.grid[0],
            grid_dim_y: config.grid[1],
            grid_dim_z: config.grid[2],
            block_dim_x: config.block[0],
            block_dim_y: config.block[1],
            block_dim_z: config.block[2],
            shared_mem_bytes: config.shared_memory_bytes,
            kernel_params: arguments.as_mut_ptr(),
            extra: ptr::null_mut(),
            kern: ptr::null_mut(),
            ctx: ptr::null_mut(),
        };
        // SAFETY: params and every argument value stay alive for this synchronous call, whose
        // values the driver copies into the exec.
        self.check(
            unsafe { (self.api.graph_exec_kernel_node_set_params)(exec, node, &params) },
            "cuGraphExecKernelNodeSetParams",
        )
    }

    /// Returns the `CUgraphExecUpdateResult` code; the call itself may also fail.
    pub(crate) fn graph_exec_update(
        &self,
        exec: GraphExecHandle,
        graph: GraphHandle,
    ) -> Result<c_int> {
        let mut info = GraphExecUpdateResultInfo {
            result: 0,
            error_node: ptr::null_mut(),
            error_from_node: ptr::null_mut(),
        };
        // SAFETY: info follows CUgraphExecUpdateResultInfo layout for this synchronous call.
        self.check(
            unsafe { (self.api.graph_exec_update)(exec, graph, &mut info) },
            "cuGraphExecUpdate",
        )?;
        Ok(info.result)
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
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub(crate) enum Operation {
        Init,
        DeviceGetCount,
        DeviceGet,
        DeviceGetAttribute,
        ContextCreate,
        ContextDestroy,
        ContextSetCurrent,
        DeviceCanAccessPeer,
        ContextEnablePeerAccess,
        StreamCreate,
        StreamDestroy,
        StreamSynchronize,
        StreamWaitEvent,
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
        CopyPeer,
        ModuleLoadData,
        ModuleGetFunction,
        FunctionSetAttribute,
        FunctionGetAttribute,
        LaunchKernel,
        StreamBeginCapture,
        StreamEndCapture,
        StreamIsCapturing,
        GraphInstantiate,
        GraphLaunch,
        GraphExecDestroy,
        GraphDestroy,
        GraphGetNodes,
        GraphNodeGetType,
        GraphKernelNodeGetParams,
        GraphExecKernelNodeSetParams,
        GraphExecUpdate,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) struct LaunchRecord {
        pub name: String,
        pub grid: [u32; 3],
        pub block: [u32; 3],
        pub shared_memory_bytes: u32,
        /// Raw pointer values and zero-extended 32-bit scalar arguments for selected test ABIs.
        pub arguments: Vec<u64>,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum StreamOp {
        Launch { stream: usize },
        PeerCopy { stream: usize },
        Record { stream: usize, event: usize },
        Wait { stream: usize, event: usize },
        EventDestroy { event: usize },
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) struct DeviceCopy {
        pub source: DevicePointer,
        pub destination: DevicePointer,
        pub bytes: usize,
        /// Row pitch in bytes at the source (2D copies); `bytes` for 1D.
        pub source_pitch: usize,
        /// Row pitch in bytes at the destination; `bytes` for 1D.
        pub destination_pitch: usize,
        /// Bytes copied per row; `bytes` for 1D.
        pub row_bytes: usize,
        /// Rows copied; 1 for 1D copies.
        pub rows: usize,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) struct Upload {
        pub destination: DevicePointer,
        pub bytes: usize,
    }

    #[derive(Clone, Debug)]
    pub(crate) enum CapturedNode {
        Kernel {
            function: usize,
            record: LaunchRecord,
        },
        Copy(DeviceCopy),
    }

    #[derive(Default)]
    struct State {
        calls: Vec<Operation>,
        failures: HashMap<Operation, DriverResult>,
        stream_failures: HashMap<(Operation, usize), DriverResult>,
        context_history: Vec<usize>,
        resource_contexts: HashMap<usize, usize>,
        device_contexts: HashMap<DevicePointer, usize>,
        next_handle: usize,
        next_device_offset: DevicePointer,
        host_allocations: Vec<Box<[u8]>>,
        functions: HashMap<usize, String>,
        function_registers: HashMap<String, c_int>,
        multiprocessor_count: Option<c_int>,
        max_shared_memory_per_block_optin: Option<c_int>,
        launches: Vec<LaunchRecord>,
        launch_streams: Vec<(String, usize)>,
        device_copies: Vec<DeviceCopy>,
        peer_copies: Vec<DeviceCopy>,
        stream_waits: Vec<(usize, usize)>,
        /// Stream-ordered operations in enqueue order, across threads.
        stream_log: Vec<StreamOp>,
        allocated_bytes: usize,
        /// Every cuMemAlloc since the last reset, in order: (pointer, bytes).
        allocations: Vec<(DevicePointer, usize)>,
        freed_allocations: HashSet<DevicePointer>,
        /// (free, total) reported by cuMemGetInfo; None means 64 GiB free of 64 GiB.
        memory_info: Option<(usize, usize)>,
        uploads: Vec<Upload>,
        downloads: Vec<usize>,
        upload_contents: Vec<Vec<u8>>,
        download_contents: VecDeque<(DevicePointer, Vec<u8>)>,
        record_upload_contents: bool,
        capturing: bool,
        captured: Vec<CapturedNode>,
        graphs: HashMap<usize, Vec<CapturedNode>>,
        last_graph: usize,
        exec_graphs: HashMap<usize, usize>,
        node_graphs: HashMap<usize, usize>,
        node_indices: HashMap<usize, usize>,
        graph_launches: Vec<usize>,
        launch_gate: Option<LaunchGate>,
        elapsed_times: std::collections::VecDeque<f32>,
    }

    struct LaunchGate {
        awaited: usize,
        partner: usize,
        open: bool,
        partner_launched: bool,
        timed_out: bool,
    }

    static LAUNCH_GATE: Condvar = Condvar::new();

    impl State {
        fn capture_node(&mut self, node: CapturedNode) {
            if self.capturing {
                self.captured.push(node);
            }
        }
    }

    static STATE: GlobalState = GlobalState;
    static STATE_STORAGE: OnceLock<Mutex<State>> = OnceLock::new();
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    thread_local! {
        static CURRENT_CONTEXT: Cell<usize> = const { Cell::new(0) };
        static TEST_GUARD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
    }

    struct GlobalState;
    struct GlobalStateRef;

    impl GlobalState {
        fn with<R>(&self, f: impl FnOnce(&GlobalStateRef) -> R) -> R {
            f(&GlobalStateRef)
        }
    }

    impl GlobalStateRef {
        fn lock(&self) -> MutexGuard<'static, State> {
            STATE_STORAGE
                .get_or_init(|| Mutex::new(State::default()))
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        }

        fn borrow(&self) -> MutexGuard<'static, State> {
            self.lock()
        }

        fn borrow_mut(&self) -> MutexGuard<'static, State> {
            self.lock()
        }
    }

    pub(crate) fn reset() {
        TEST_GUARD.with(|guard| {
            let mut guard = guard.borrow_mut();
            if guard.is_none() {
                *guard = Some(TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner));
            }
        });
        CURRENT_CONTEXT.set(0);
        STATE.with(|state| *state.borrow_mut() = State::default());
    }

    pub(crate) fn calls() -> Vec<Operation> {
        STATE.with(|state| state.borrow().calls.clone())
    }

    pub(crate) fn set_function_registers(name: &str, registers: c_int) {
        STATE.with(|state| {
            state
                .borrow_mut()
                .function_registers
                .insert(name.to_owned(), registers)
        });
    }

    pub(crate) fn set_multiprocessor_count(count: c_int) {
        STATE.with(|state| state.borrow_mut().multiprocessor_count = Some(count));
    }

    pub(crate) fn set_max_shared_memory_per_block_optin(bytes: Option<c_int>) {
        STATE.with(|state| state.borrow_mut().max_shared_memory_per_block_optin = bytes);
    }

    pub(crate) fn clear_calls() {
        STATE.with(|state| state.borrow_mut().calls.clear());
    }

    pub(crate) fn launches() -> Vec<LaunchRecord> {
        STATE.with(|state| state.borrow().launches.clone())
    }

    pub(crate) fn launch_streams() -> Vec<(String, usize)> {
        STATE.with(|state| state.borrow().launch_streams.clone())
    }

    pub(crate) fn clear_launches() {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.launches.clear();
            state.launch_streams.clear();
        });
    }

    /// Bytes requested from cuMemAlloc since the last reset (frees are not subtracted).
    pub(crate) fn allocated_bytes() -> usize {
        STATE.with(|state| state.borrow().allocated_bytes)
    }

    pub(crate) fn resident_bytes() -> usize {
        STATE.with(|state| {
            let state = state.borrow();
            state
                .allocations
                .iter()
                .filter(|(pointer, _)| !state.freed_allocations.contains(pointer))
                .map(|(_, bytes)| bytes)
                .sum()
        })
    }

    pub(crate) fn allocations() -> Vec<(DevicePointer, usize)> {
        STATE.with(|state| state.borrow().allocations.clone())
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

    pub(crate) fn peer_copies() -> Vec<DeviceCopy> {
        STATE.with(|state| state.borrow().peer_copies.clone())
    }

    pub(crate) fn clear_peer_copies() {
        STATE.with(|state| state.borrow_mut().peer_copies.clear());
    }

    pub(crate) fn stream_log() -> Vec<StreamOp> {
        STATE.with(|state| state.borrow().stream_log.clone())
    }

    pub(crate) fn clear_stream_log() {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.stream_log.clear();
            state.stream_waits.clear();
        });
    }

    pub(crate) fn stream_waits() -> Vec<(usize, usize)> {
        STATE.with(|state| state.borrow().stream_waits.clone())
    }

    pub(crate) fn uploads() -> Vec<Upload> {
        STATE.with(|state| state.borrow().uploads.clone())
    }

    pub(crate) fn downloads() -> Vec<usize> {
        STATE.with(|state| state.borrow().downloads.clone())
    }

    pub(crate) fn queue_download_contents(destination: DevicePointer, contents: Vec<u8>) {
        STATE.with(|state| {
            state
                .borrow_mut()
                .download_contents
                .push_back((destination, contents));
        });
    }

    pub(crate) fn clear_uploads() {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.uploads.clear();
            state.downloads.clear();
            state.upload_contents.clear();
            state.download_contents.clear();
        });
    }

    pub(crate) fn upload_contents() -> Vec<Vec<u8>> {
        STATE.with(|state| state.borrow().upload_contents.clone())
    }

    pub(crate) fn enable_upload_contents() {
        STATE.with(|state| state.borrow_mut().record_upload_contents = true);
    }

    pub(crate) fn is_capturing() -> bool {
        STATE.with(|state| state.borrow().capturing)
    }

    pub(crate) fn captured_nodes() -> Vec<CapturedNode> {
        STATE.with(|state| {
            let state = state.borrow();
            state
                .graphs
                .get(&state.last_graph)
                .cloned()
                .unwrap_or_default()
        })
    }

    /// Kernel launches of the most recently ended capture, in capture order.
    pub(crate) fn captured_launches() -> Vec<LaunchRecord> {
        STATE.with(|state| {
            let state = state.borrow();
            state
                .graphs
                .get(&state.last_graph)
                .into_iter()
                .flatten()
                .filter_map(|node| match node {
                    CapturedNode::Kernel { record, .. } => Some(record.clone()),
                    CapturedNode::Copy(_) => None,
                })
                .collect()
        })
    }

    /// Device-to-device copies of the most recently ended capture, in capture order.
    pub(crate) fn captured_copies() -> Vec<DeviceCopy> {
        STATE.with(|state| {
            let state = state.borrow();
            state
                .graphs
                .get(&state.last_graph)
                .into_iter()
                .flatten()
                .filter_map(|node| match node {
                    CapturedNode::Kernel { .. } => None,
                    CapturedNode::Copy(copy) => Some(*copy),
                })
                .collect()
        })
    }

    pub(crate) fn graph_launch_count() -> usize {
        STATE.with(|state| state.borrow().graph_launches.len())
    }

    pub(crate) fn graph_launches() -> Vec<usize> {
        STATE.with(|state| state.borrow().graph_launches.clone())
    }

    pub(crate) fn clear_graph_launches() {
        STATE.with(|state| state.borrow_mut().graph_launches.clear());
    }

    pub(crate) fn queue_elapsed_times(times_ms: impl IntoIterator<Item = f32>) {
        STATE.with(|state| state.borrow_mut().elapsed_times.extend(times_ms));
    }

    /// Arms a one-shot rendezvous that only two streams in flight at once
    /// can pass. Launches on every other stream block until `awaited`
    /// launches a kernel, and `awaited`'s next synchronize after that (of
    /// the stream or of an event recorded on it) blocks until `partner` has launched one. A blocked call gives up
    /// after two seconds and sets [`launch_gate_timed_out`].
    pub(crate) fn hold_launch_rendezvous(awaited: usize, partner: usize) {
        STATE.with(|state| {
            state.borrow_mut().launch_gate = Some(LaunchGate {
                awaited,
                partner,
                open: false,
                partner_launched: false,
                timed_out: false,
            });
        });
    }

    pub(crate) fn launch_gate_timed_out() -> bool {
        STATE.with(|state| {
            state
                .borrow()
                .launch_gate
                .as_ref()
                .is_some_and(|gate| gate.timed_out)
        })
    }

    /// Blocks until `passed` holds for the gate; on timeout marks the gate
    /// timed out and releases both holds so nothing blocks twice.
    fn wait_at_launch_gate(state: MutexGuard<'static, State>, passed: fn(&LaunchGate) -> bool) {
        let blocked =
            |state: &mut State| state.launch_gate.as_ref().is_some_and(|gate| !passed(gate));
        let (mut state, _) = LAUNCH_GATE
            .wait_timeout_while(state, std::time::Duration::from_secs(2), blocked)
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(gate) = state.launch_gate.as_mut()
            && !passed(gate)
        {
            gate.open = true;
            gate.partner_launched = true;
            gate.timed_out = true;
            LAUNCH_GATE.notify_all();
        }
    }

    fn wait_for_awaited_launch(stream: usize) {
        let state = GlobalStateRef.lock();
        if state
            .launch_gate
            .as_ref()
            .is_some_and(|gate| stream != gate.awaited && !gate.open)
        {
            wait_at_launch_gate(state, |gate| gate.open);
        }
    }

    /// `event` is the synchronized event; `None` is `awaited`'s own
    /// stream synchronize. An event belongs to the stream that last
    /// recorded it.
    fn pass_synchronize_gate(stream: usize, event: Option<usize>) {
        let state = GlobalStateRef.lock();
        let Some(gate) = state.launch_gate.as_ref() else {
            return;
        };
        let on_awaited = match event {
            None => stream == gate.awaited,
            Some(event) => {
                state.stream_log.iter().rev().find_map(|op| match op {
                    StreamOp::Record {
                        stream,
                        event: recorded,
                    } if *recorded == event => Some(*stream),
                    _ => None,
                }) == Some(gate.awaited)
            }
        };
        if on_awaited && gate.open {
            wait_at_launch_gate(state, |gate| gate.partner_launched);
        }
    }

    pub(crate) fn fail_once(operation: Operation) {
        fail_once_with(operation, 999);
    }

    pub(crate) fn fail_once_with(operation: Operation, code: DriverResult) {
        STATE.with(|state| {
            state.borrow_mut().failures.insert(operation, code);
        });
    }

    pub(crate) fn fail_once_on_stream(operation: Operation, stream: usize) {
        STATE.with(|state| {
            state
                .borrow_mut()
                .stream_failures
                .insert((operation, stream), 999);
        });
    }

    fn record(operation: Operation) -> DriverResult {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.calls.push(operation);
            state.failures.remove(&operation).unwrap_or(0)
        })
    }

    fn record_on_stream(operation: Operation, stream: StreamHandle) -> DriverResult {
        let result = record(operation);
        if result != 0 {
            return result;
        }
        STATE.with(|state| {
            state
                .borrow_mut()
                .stream_failures
                .remove(&(operation, stream as usize))
                .unwrap_or(0)
        })
    }

    fn handle() -> usize {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.next_handle += 1;
            0x1000 + state.next_handle * 0x100
        })
    }

    pub(crate) fn set_next_handle_for_test(next_handle: usize) {
        STATE.with(|state| {
            state.borrow_mut().next_handle = next_handle;
        });
    }

    pub(crate) fn current_context() -> usize {
        CURRENT_CONTEXT.get()
    }

    pub(crate) fn context_history() -> Vec<usize> {
        STATE.with(|state| state.borrow().context_history.clone())
    }

    fn set_current(context: usize) {
        CURRENT_CONTEXT.set(context);
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            if state.context_history.last() != Some(&context) {
                state.context_history.push(context);
            }
        });
    }

    fn register(resource: usize) {
        let context = CURRENT_CONTEXT.get();
        STATE.with(|state| {
            state
                .borrow_mut()
                .resource_contexts
                .insert(resource, context);
        });
    }

    fn check_resource(resource: usize) -> DriverResult {
        let current = CURRENT_CONTEXT.get();
        STATE.with(|state| {
            let state = state.borrow();
            match state.resource_contexts.get(&resource) {
                Some(context) if *context != current => 201,
                _ => 0,
            }
        })
    }

    fn register_device(pointer: DevicePointer) {
        let context = CURRENT_CONTEXT.get();
        STATE.with(|state| {
            state.borrow_mut().device_contexts.insert(pointer, context);
        });
    }

    fn check_device(pointer: DevicePointer) -> DriverResult {
        let current = CURRENT_CONTEXT.get();
        STATE.with(|state| {
            let state = state.borrow();
            match state.device_contexts.get(&pointer) {
                Some(context) if *context != current => 201,
                _ => 0,
            }
        })
    }

    unsafe extern "C" fn init(_: c_uint) -> DriverResult {
        record(Operation::Init)
    }

    unsafe extern "C" fn device_get_count(count: *mut c_int) -> DriverResult {
        let result = record(Operation::DeviceGetCount);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *count = 2 };
        }
        result
    }

    unsafe extern "C" fn device_get(device: *mut DeviceHandle, ordinal: c_int) -> DriverResult {
        let result = record(Operation::DeviceGet);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *device = 7 + ordinal };
        }
        result
    }

    unsafe extern "C" fn device_can_access_peer(
        can_access: *mut c_int,
        device: DeviceHandle,
        peer: DeviceHandle,
    ) -> DriverResult {
        let result = record(Operation::DeviceCanAccessPeer);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *can_access = c_int::from(device != peer) };
        }
        result
    }

    unsafe extern "C" fn context_enable_peer_access(_: ContextHandle, _: c_uint) -> DriverResult {
        record(Operation::ContextEnablePeerAccess)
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
                *value = match attribute {
                    DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => 8,
                    DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
                        STATE.with(|state| state.borrow().multiprocessor_count.unwrap_or(74))
                    }
                    DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => STATE.with(|state| {
                        state
                            .borrow()
                            .max_shared_memory_per_block_optin
                            .unwrap_or(163_900)
                    }),
                    _ => 0,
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
            // SAFETY: the output pointer was just initialized above.
            set_current(unsafe { *context } as usize);
        }
        result
    }

    unsafe extern "C" fn context_destroy(context: ContextHandle) -> DriverResult {
        let result = record(Operation::ContextDestroy);
        if result == 0 && current_context() == context as usize {
            set_current(0);
        }
        result
    }

    unsafe extern "C" fn context_set_current(context: ContextHandle) -> DriverResult {
        let result = record(Operation::ContextSetCurrent);
        if result == 0 {
            set_current(context as usize);
        }
        result
    }

    unsafe extern "C" fn stream_create(stream: *mut StreamHandle, _: c_uint) -> DriverResult {
        let result = record(Operation::StreamCreate);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *stream = handle() as StreamHandle };
            // SAFETY: the output pointer was just initialized above.
            register(unsafe { *stream } as usize);
        }
        result
    }

    unsafe extern "C" fn stream_destroy(stream: StreamHandle) -> DriverResult {
        let result = record(Operation::StreamDestroy);
        if result == 0 {
            check_resource(stream as usize)
        } else {
            result
        }
    }

    unsafe extern "C" fn stream_synchronize(stream: StreamHandle) -> DriverResult {
        pass_synchronize_gate(stream as usize, None);
        let result = record_on_stream(Operation::StreamSynchronize, stream);
        if result == 0 {
            check_resource(stream as usize)
        } else {
            result
        }
    }

    unsafe extern "C" fn stream_wait_event(
        stream: StreamHandle,
        event: EventHandle,
        _: c_uint,
    ) -> DriverResult {
        let result = record_on_stream(Operation::StreamWaitEvent, stream);
        if result == 0 {
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.stream_waits.push((stream as usize, event as usize));
                state.stream_log.push(StreamOp::Wait {
                    stream: stream as usize,
                    event: event as usize,
                });
            });
            let stream_result = check_resource(stream as usize);
            if stream_result != 0 {
                stream_result
            } else {
                STATE.with(|state| {
                    if state
                        .borrow()
                        .resource_contexts
                        .contains_key(&(event as usize))
                    {
                        0
                    } else {
                        201
                    }
                })
            }
        } else {
            result
        }
    }

    unsafe extern "C" fn event_create(event: *mut EventHandle, _: c_uint) -> DriverResult {
        let result = record(Operation::EventCreate);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *event = handle() as EventHandle };
            // SAFETY: the output pointer was just initialized above.
            register(unsafe { *event } as usize);
        }
        result
    }

    unsafe extern "C" fn event_record(event: EventHandle, stream: StreamHandle) -> DriverResult {
        let result = record_on_stream(Operation::EventRecord, stream);
        if result == 0 {
            STATE.with(|state| {
                state.borrow_mut().stream_log.push(StreamOp::Record {
                    stream: stream as usize,
                    event: event as usize,
                })
            });
            let event_result = check_resource(event as usize);
            if event_result != 0 {
                event_result
            } else {
                check_resource(stream as usize)
            }
        } else {
            result
        }
    }

    unsafe extern "C" fn event_synchronize(event: EventHandle) -> DriverResult {
        pass_synchronize_gate(0, Some(event as usize));
        let result = record(Operation::EventSynchronize);
        if result == 0 {
            check_resource(event as usize)
        } else {
            result
        }
    }

    unsafe extern "C" fn event_elapsed_time(
        elapsed: *mut f32,
        first: EventHandle,
        second: EventHandle,
    ) -> DriverResult {
        let result = record(Operation::EventElapsedTime);
        if result == 0 {
            let first_result = check_resource(first as usize);
            if first_result != 0 {
                return first_result;
            }
            let second_result = check_resource(second as usize);
            if second_result != 0 {
                return second_result;
            }
            let ms = STATE
                .with(|state| state.borrow_mut().elapsed_times.pop_front())
                .unwrap_or(1.25);
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *elapsed = ms };
        }
        result
    }

    unsafe extern "C" fn event_destroy(event: EventHandle) -> DriverResult {
        let result = record(Operation::EventDestroy);
        if result == 0 {
            STATE.with(|state| {
                state.borrow_mut().stream_log.push(StreamOp::EventDestroy {
                    event: event as usize,
                })
            });
            check_resource(event as usize)
        } else {
            result
        }
    }

    unsafe extern "C" fn memory_allocate(
        pointer: *mut DevicePointer,
        bytes: usize,
    ) -> DriverResult {
        let result = record(Operation::MemoryAllocate);
        if result == 0 {
            const DEVICE_BASE: u64 = 1 << 32;
            let address = STATE.with(|state| {
                let mut state = state.borrow_mut();
                let address = DEVICE_BASE + state.next_device_offset;
                let span = (bytes.max(1) as u64).checked_next_multiple_of(256)?;
                state.next_device_offset = address.checked_add(span)? - DEVICE_BASE;
                state.allocated_bytes += bytes;
                state.allocations.push((address, bytes));
                Some(address)
            });
            let Some(address) = address else {
                return 2; // CUDA_ERROR_OUT_OF_MEMORY
            };
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *pointer = address };
            register_device(address);
        }
        result
    }

    unsafe extern "C" fn memory_free(pointer: DevicePointer) -> DriverResult {
        let result = record(Operation::MemoryFree);
        if result != 0 {
            return result;
        }
        let result = check_device(pointer);
        if result == 0 {
            STATE.with(|state| state.borrow_mut().freed_allocations.insert(pointer));
        }
        result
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
            // SAFETY: the output pointer was just initialized above.
            register(unsafe { *pointer } as usize);
        }
        result
    }

    unsafe extern "C" fn memory_free_host(pointer: *mut c_void) -> DriverResult {
        let result = record(Operation::MemoryFreeHost);
        if result == 0 {
            check_resource(pointer as usize)
        } else {
            result
        }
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
        destination: DevicePointer,
        source: *const c_void,
        bytes: usize,
        stream: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyHostToDevice);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.uploads.push(Upload { destination, bytes });
                if state.record_upload_contents {
                    // SAFETY: mock callers pass a live host allocation of at least `bytes` bytes.
                    let contents =
                        unsafe { std::slice::from_raw_parts(source.cast::<u8>(), bytes) }.to_vec();
                    state.upload_contents.push(contents);
                }
            });
        }
        result
    }

    unsafe extern "C" fn copy_device_to_host(
        destination: *mut c_void,
        source: DevicePointer,
        bytes: usize,
        stream: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyDeviceToHost);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.downloads.push(bytes);
                let matching = state
                    .download_contents
                    .iter()
                    .position(|(wanted, contents)| *wanted == source && contents.len() == bytes);
                if let Some(index) = matching {
                    let (_, contents) = state.download_contents.remove(index).unwrap();
                    // SAFETY: the queued byte count equals this live destination copy's length.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            contents.as_ptr(),
                            destination.cast::<u8>(),
                            bytes,
                        );
                    }
                }
            });
        }
        result
    }

    unsafe extern "C" fn copy_device_to_device(
        destination: DevicePointer,
        source: DevicePointer,
        bytes: usize,
        stream: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyDeviceToDevice);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let copy = DeviceCopy {
                    source,
                    destination,
                    bytes,
                    source_pitch: bytes,
                    destination_pitch: bytes,
                    row_bytes: bytes,
                    rows: 1,
                };
                state.device_copies.push(copy);
                state.capture_node(CapturedNode::Copy(copy));
            });
        }
        result
    }

    unsafe extern "C" fn copy_peer(
        destination: DevicePointer,
        _: ContextHandle,
        source: DevicePointer,
        _: ContextHandle,
        bytes: usize,
        stream: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyPeer);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.peer_copies.push(DeviceCopy {
                    source,
                    destination,
                    bytes,
                    source_pitch: bytes,
                    destination_pitch: bytes,
                    row_bytes: bytes,
                    rows: 1,
                });
                state.stream_log.push(StreamOp::PeerCopy {
                    stream: stream as usize,
                });
            });
        }
        result
    }

    unsafe extern "C" fn copy_device_to_device_2d(
        copy: *const Memory2D,
        stream: StreamHandle,
    ) -> DriverResult {
        let result = record(Operation::CopyDeviceToDevice);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            // SAFETY: the safe wrapper supplies a live descriptor for this call.
            let copy = unsafe { &*copy };
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let copy = DeviceCopy {
                    source: copy.source_device,
                    destination: copy.destination_device,
                    bytes: copy.width_bytes * copy.height,
                    source_pitch: copy.source_pitch,
                    destination_pitch: copy.destination_pitch,
                    row_bytes: copy.width_bytes,
                    rows: copy.height,
                };
                state.device_copies.push(copy);
                state.capture_node(CapturedNode::Copy(copy));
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
            // SAFETY: the output pointer was just initialized above.
            register(unsafe { *module } as usize);
        }
        result
    }

    unsafe extern "C" fn module_get_function(
        function: *mut FunctionHandle,
        module: ModuleHandle,
        name: *const c_char,
    ) -> DriverResult {
        let result = record(Operation::ModuleGetFunction);
        if result == 0 {
            let context_result = check_resource(module as usize);
            if context_result != 0 {
                return context_result;
            }
            let handle = handle();
            // SAFETY: mock receives the same valid output pointer and NUL-terminated name as the real driver.
            unsafe { *function = handle as FunctionHandle };
            register(handle);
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

    unsafe extern "C" fn function_set_attribute(
        function: FunctionHandle,
        _: c_int,
        _: c_uint,
    ) -> DriverResult {
        let result = record(Operation::FunctionSetAttribute);
        if result == 0 {
            check_resource(function as usize)
        } else {
            result
        }
    }

    unsafe extern "C" fn function_get_attribute(
        value: *mut c_int,
        _: c_int,
        function: FunctionHandle,
    ) -> DriverResult {
        let result = record(Operation::FunctionGetAttribute);
        if result == 0 {
            let function_result = check_resource(function as usize);
            if function_result != 0 {
                return function_result;
            }
            let registers = STATE.with(|state| {
                let state = state.borrow();
                state
                    .functions
                    .get(&(function as usize))
                    .and_then(|name| state.function_registers.get(name))
                    .copied()
                    .unwrap_or(128)
            });
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *value = registers };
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
        stream: StreamHandle,
        argument_values: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> DriverResult {
        wait_for_awaited_launch(stream as usize);
        let result = record_on_stream(Operation::LaunchKernel, stream);
        if result == 0 {
            let function_result = check_resource(function as usize);
            if function_result != 0 {
                return function_result;
            }
            let stream_result = check_resource(stream as usize);
            if stream_result != 0 {
                return stream_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let name = state
                    .functions
                    .get(&(function as usize))
                    .cloned()
                    .unwrap_or_default();
                let (count, scalars): (usize, &[usize]) = match name.as_str() {
                    value
                        if value.starts_with("marlin_nvfp4_m8_")
                            || value.starts_with("marlin_nvfp4_fast_")
                            || value.starts_with("marlin_mxfp8_m") =>
                    {
                        (22, &[13, 14, 15, 16, 17, 19, 20, 21])
                    }
                    value
                        if value.starts_with("marlin_dense_u8_")
                            || value.starts_with("marlin_dense_u4_g128_") =>
                    {
                        (18, &[9, 10, 11, 12, 14, 15, 16, 17])
                    }
                    "marlin_dense_pack_u8" => (5, &[2, 3, 4]),
                    "marlin_dense_repack_u8" | "marlin_dense_permute_scales" => (4, &[2, 3]),
                    "marlin_dense_quantize_bf16_rows"
                    | "marlin_dense_quantize_pack_bf16_u4_g128" => (5, &[3, 4]),
                    "marlin_dense_quantize_pack_gather_bf16_u4_g128" => (6, &[4, 5]),
                    "marlin_dense_repack_u4" => (4, &[2, 3]),
                    "marlin_dense_dequant_bf16_cuda" | "marlin_dense_dequant_u4_g128_bf16_cuda" => {
                        (6, &[3, 4, 5])
                    }
                    "marlin_dense_unpack_s8_cuda" => (7, &[4, 5, 6]),
                    "marlin_dense_rescale_s32_to_bf16_cuda" => (6, &[4, 5]),
                    "marlin_repack_nvfp4" | "marlin_repack_nvfp4_interleaved" => (6, &[2, 3, 4, 5]),
                    "marlin_zero_i32" => (2, &[1]),
                    "marlin_nvfp4_scale_reduce" => (3, &[2]),
                    "marlin_nvfp4_process_scales"
                    | "marlin_nvfp4_process_scales_interleaved"
                    | "marlin_nvfp4_process_global_scales" => (5, &[3, 4]),
                    "marlin_moe_align8"
                    | "marlin_moe_align8_warp"
                    | "marlin_moe_align8_chunk256"
                    | "marlin_moe_align8_e128_k8"
                    | "marlin_moe_align16_e128_k8"
                    | "marlin_moe_align32_e128_k8"
                    | "marlin_moe_align8_fast_e128_k8"
                    | "marlin_moe_align16_fast_e128_k8"
                    | "marlin_moe_align32_fast_e128_k8"
                    | "marlin_moe_align64_fast_e128_k8"
                    | "marlin_moe_align8_fast_e512_k10"
                    | "marlin_moe_align16_fast_e512_k10"
                    | "marlin_moe_align32_fast_e512_k10"
                    | "marlin_moe_align32_fast3072_e512_k10"
                    | "marlin_moe_align64_fast_e512_k10" => (7, &[4, 5, 6]),
                    "ple_short_conv_prefill_cuda" => (10, &[9]),
                    "bf16_pp_pack_cuda" => (4, &[2, 3]),
                    "bf16_pp_unpack_cuda" => (3, &[2]),
                    "router_top10_align8_fused_e512_k10"
                    | "router_top10_align8_m8_v2_e512_k10"
                    | "router_top10_align8_m64_v2_e512_k10" => (10, &[6, 7, 8, 9]),
                    "hc_combine_norm_cuda" | "hc_combine_norm_160_cuda" => (10, &[7, 8, 9]),
                    "hc_down_bf16_fused_cuda" => (9, &[6, 7, 8]),
                    "hc_down_w8a16_fused_cuda" => (10, &[7, 8, 9]),
                    "hc_up_gated_mix_bf16_cuda" => (5, &[4]),
                    "hc_up_gated_mix_w8a16_cuda" => (6, &[5]),
                    "hc_up_repack_w8a16_cuda" => (2, &[]),
                    "hc_up_gated_mix_w8a16_repacked_cuda" => (6, &[5]),
                    "hc_repack_down_w8a16_cuda" => (3, &[1, 2]),
                    "hc_combine_norm_down_w8a16_repacked_m8_cuda" => (17, &[13, 14, 15, 16]),
                    "hc_down_w8a16_repacked_fused_cuda" | "hc_down_w8a16_repacked_n24_sk5_cuda" => {
                        (10, &[7, 8, 9])
                    }
                    "hc_up_gated_mix_w8a16_repacked_m8_cuda" => (8, &[7]),
                    "hc_down_w8a16_repacked_fused_m64_cuda" => (10, &[7, 8, 9]),
                    "hc_up_gated_mix_w8a16_repacked_m64_cuda" => (6, &[5]),
                    "hc_gated_mix_chunks_cuda" => (4, &[3]),
                    "mtp_chain_step_link_cuda" => (22, &[15, 16, 17, 18, 19, 20, 21]),
                    "mtp_chain_step_link_v2_cuda" | "mtp_chain_step_link_v3_cuda" => {
                        (24, &[15, 16, 17, 18, 19, 20, 21])
                    }
                    "mtp_chain_step_link_v4_cuda" => (27, &[15, 16, 17, 18, 19, 20, 21, 26]),
                    "router_sigmoid_top8_align8_e128_k8_cuda"
                    | "router_sigmoid_top8_align16_e128_k8_cuda"
                    | "router_sigmoid_top8_align8_m64_e128_k8_cuda"
                    | "router_sigmoid_top8_align16_m64_e128_k8_cuda"
                    | "router_sigmoid_top8_align8_m64_fast_e128_k8_cuda"
                    | "router_sigmoid_top8_align16_m64_fast_e128_k8_cuda" => {
                        (12, &[7, 8, 9, 10, 11])
                    }
                    "inkling_qkv_prep_cuda" => (21, &[12, 13, 14, 15, 16, 17, 18, 19, 20]),
                    "inkling_qkv_prep_packed_cuda" => {
                        (23, &[13, 14, 15, 16, 17, 18, 19, 20, 21, 22])
                    }
                    "inkling_swa_attn_cuda" => (14, &[10, 11, 12, 13]),
                    "inkling_swa_attn_split_cuda" => (16, &[11, 12, 13, 14, 15]),
                    "inkling_global_attn_split_cuda" => (15, &[11, 12, 13, 14]),
                    "inkling_swa_prefill_bm5_split_cuda"
                    | "inkling_swa_prefill_bm20_split_cuda"
                    | "inkling_swa_prefill_bm20_split_fast_cuda"
                    | "inkling_swa_prefill_bm20_tc_split_cuda" => (18, &[13, 14, 15, 16, 17]),
                    "inkling_global_prefill_bm80_cuda"
                    | "inkling_global_prefill_bm20_cuda"
                    | "inkling_global_prefill_bm20_weighted_cuda"
                    | "inkling_global_prefill_bm20_fast_cuda" => (17, &[13, 14, 15, 16]),
                    "static_sconv4_cuda" => (11, &[7, 8, 9, 10]),
                    "dynamic_sconv4_cuda" => (13, &[8, 9, 10, 11, 12]),
                    "static_kv_sconv4_cuda" => (16, &[12, 13, 14, 15]),
                    "static_kv_sconv4_par_cuda" => (12, &[10, 11]),
                    "sconv4_advance_state_dual_cuda" => (8, &[6, 7]),
                    "static_kv_sconv4_strided_vec8_cuda" => (17, &[12, 13, 14, 15, 16]),
                    "static_kv_sconv4_strided_par_cuda" => (13, &[10, 11, 12]),
                    "sconv4_advance_state_dual_strided_cuda" => (9, &[6, 7, 8]),
                    "sconv4_advance_state_cuda" => (6, &[4, 5]),
                    "static_sconv4_epilogue_64_cuda"
                    | "static_sconv4_epilogue_cuda"
                    | "static_sconv4_epilogue_vec8_cuda" => (14, &[9, 10, 11, 12, 13]),
                    "static_sconv4_epilogue_par_cuda" | "static_sconv4_epilogue_par_vec4_cuda" => {
                        (11, &[7, 8, 9, 10])
                    }
                    "static_sconv4_moe_epilogue_cuda" => (14, &[10, 11, 12, 13]),
                    "static_sconv4_moe_epilogue_w16_cuda"
                    | "static_sconv4_moe_epilogue_vec8_cuda"
                    | "static_sconv4_moe_epilogue_tiled_cuda" => (16, &[10, 11, 12, 13, 14, 15]),
                    "static_sconv4_moe_epilogue_par8_cuda" => (13, &[9, 10, 11, 12]),
                    "sconv4_advance_state_moe_cuda" | "sconv4_advance_state_moe_vec8_cuda" => {
                        (8, &[5, 6, 7])
                    }
                    "attn_residual_fast_v2_cuda"
                    | "attn_residual_fast_v3_cuda"
                    | "attn_residual_fast_vec4_cuda" => (9, &[4, 5, 6, 7, 8]),
                    "attn_residual_rmsnorm_bf16_cuda"
                    | "attn_residual_rmsnorm_bf16_v3_cuda"
                    | "attn_residual_rmsnorm_vec4_cuda" => (11, &[5, 6, 7, 8, 9, 10]),
                    "dual_rmsnorm_concat_bf16_cuda" | "dual_rmsnorm_concat_vec4_cuda" => {
                        (6, &[3, 4, 5])
                    }
                    "batched_dual_rmsnorm_concat_bf16_cuda"
                    | "batched_dual_rmsnorm_concat_vec4_cuda" => (8, &[3, 4, 5, 6, 7]),
                    "message_gate_apply_fg_rmsnorm_bf16_cuda"
                    | "message_gate_apply_fg_rmsnorm_vec4_cuda" => (11, &[5, 6, 7, 8, 9, 10]),
                    "inkling_global_attn_merge_cuda" | "inkling_global_attn_merge_fast_cuda" => {
                        (6, &[5])
                    }
                    "inkling_swa_prefill_bm5_cuda"
                    | "inkling_swa_prefill_bm20_cuda"
                    | "inkling_swa_prefill_bm20_tc_cuda" => (16, &[12, 13, 14, 15]),
                    "dspark_pack_rnn_in_cuda" => (10, &[5, 6, 7, 8, 9]),
                    "lm_topk_softcap_bf16_merge_cuda" => (9, &[6, 7, 8]),
                    "lm_argmax_softcap_f32_split_cuda" | "lm_topk_softcap_f32_split_cuda" => {
                        (6, &[3, 4, 5])
                    }
                    "loop_cd_logits_stats_split_f32_cuda" => (8, &[3, 4, 5, 6, 7]),
                    "loop_cd_logits_apply_f32_cuda" => (12, &[5, 6, 7, 8, 9, 10, 11]),
                    "dspark_add_bias_softcap_argmax_bf16_split_cuda" => (7, &[4, 5, 6]),
                    "dspark_markov_head_argmax_split_cuda" => (10, &[5, 6, 7, 8, 9]),
                    "lm_argmax_softcap_f32_merge_cuda" | "lm_argmax_softcap_bf16_merge_cuda" => {
                        (7, &[4, 5, 6])
                    }
                    "message_gate_up_apply_tc_cuda" => (8, &[5, 6, 7]),
                    "bf16_gemm_skinny_f32_cuda" => (6, &[3, 4, 5]),
                    "bf16_gemm_kernel"
                    | "router_gemm_bf16_cuda"
                    | "bf16_gemm_tc_reg_bf16_cuda"
                    | "bf16_gemm_tc_reg_f32_cuda" => (6, &[3, 4, 5]),
                    "bf16_gemm_tc_m8_n8_cuda"
                    | "bf16_gemm_tc_m8_n16_cuda"
                    | "bf16_gemm_tc_m8_n8_prepacked_cuda" => (7, &[3, 4, 5, 6]),
                    "bf16_silu_mul_gemm_tc_m8_n8_cuda"
                    | "bf16_silu_mul_gemm_tc_m8_n16_cuda"
                    | "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda"
                    | "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda" => (8, &[3, 4, 5, 6, 7]),
                    "bf16_gemm_tc_small_n_sk_cuda" => (7, &[3, 4, 5, 6]),
                    "bf16_gemm_tc_m8_small_n_sk_cuda" => (10, &[5, 6, 7, 8, 9]),
                    "bf16_repack_b_tc_m8_cuda" => (4, &[2, 3]),
                    // Triton expert projections, for the hybrid backend's
                    // original-vs-repacked weight pointer checks.
                    "nvfp4_gate_up_kernel" => (10, &[9]),
                    "nvfp4_down_kernel" => (11, &[10]),
                    "hc_combine_kernel" => (5, &[]),
                    "hc_gemma_rms_norm_kernel" => (4, &[3]),
                    "hc_combine_norm_kernel" => (9, &[7, 8]),
                    "hc_combine_norm_partial_kernel" => (7, &[6]),
                    "hc_combine_norm_finish_kernel" => (5, &[4]),
                    "hc_lowrank_silu_kernel" => (2, &[]),
                    "hc_down_epilogue_kernel" => (4, &[3]),
                    "hc_gated_mix_kernel" => (3, &[]),
                    "hc_gated_mix_chunks_kernel" => (3, &[]),
                    "gdn_conv_prepare_kernel" => (24, &[17, 18, 19, 20, 21]),
                    // The conv ABI's batch and num_cache_lines scalars.
                    "causal_conv1d_update_kernel" | "gdn_conv_prefill_kernel" => (12, &[10, 11]),
                    "gdn_recurrent_prepared_kernel" => (13, &[]),
                    "gdn_prefill_prepare" => (13, &[10, 11, 12]),
                    "gdn_prefill_warp" | "gdn_recurrent_warp" | "gdn_recurrent_warp_k8" => {
                        (13, &[])
                    }
                    "gdn_recurrent_warp_k8_fused_norm" => (21, &[18, 19, 20]),
                    "gdn_conv_prepare_ba_cuda"
                    | "gdn_conv_prepare_ba_k8_cuda"
                    | "gdn_conv_prepare_ba_window_cuda"
                    | "gdn_conv_prepare_ba_k8_window_cuda" => (23, &[16, 17, 18, 19, 20]),
                    "gdn_gated_rms_norm_cuda" => (7, &[4, 5, 6]),
                    "gdn_batch_commit_restore_cuda" => (15, &[10, 11, 12, 13, 14]),
                    "gdn_chunk64_wy_prep_cuda" => (12, &[]),
                    "gdn_chunk64_wy_prep_v5_cuda" | "gdn_chunk64_wy_prep_v6_cuda" => (14, &[]),
                    "gdn_chunk64_state_scan_cuda" | "gdn_chunk64_state_scan_v4_cuda" => (13, &[]),
                    "gdn_chunk64_state_scan_v5_cuda" | "gdn_chunk64_state_scan_v6_cuda" => {
                        (14, &[])
                    }
                    "gdn_conv_prepare_ba_prefill_cuda"
                    | "gdn_conv_prepare_ba_prefill_v4_cuda"
                    | "gdn_conv_prepare_ba_prefill_v5_cuda"
                    | "gdn_conv_prepare_ba_prefill_v6_cuda" => (22, &[15, 16, 17, 18, 19]),
                    "gdn_restore_conv_kernel" => (4, &[]),
                    "qsa_ring_snapshot_kernel" => (5, &[]),
                    "mtp_hidden_norm_kernel" => (8, &[7]),
                    // W8A16 builds and the MoE tail, for the shared-expert
                    // buffer-flow checks.
                    "w8a16_gemm_kernel" | "w8a16_gemv_kernel" | "w8a16_gemv_silu_kernel" => {
                        (7, &[4, 5, 6])
                    }
                    // Head argmax, for the pruned draft head's map/V checks.
                    "lm_argmax_kernel" => (5, &[3, 4]),
                    "lm_topk_kernel" => (4, &[3]),
                    "lm_topk_split_cuda" | "lm_topk20_split_cuda" | "lm_argmax_split_cuda" => {
                        (4, &[3])
                    }
                    "lm_topk20_penalized_split_cuda" => (8, &[6, 7]),
                    "lm_topk20_penalized_batch_split_cuda" => (11, &[8, 9, 10]),
                    "mtp_gather_last_rows_cuda" => (7, &[]),
                    "mtp_chain_step_link_batch_cuda" => (29, &[18, 19, 20, 21, 22, 23, 24]),
                    "lm_topk_merge_cuda"
                    | "lm_topk20_merge_cuda"
                    | "lm_topk20_penalized_merge_cuda" => (9, &[6, 7, 8]),
                    "lm_argmax_merge_cuda" => (7, &[4, 5, 6]),
                    // The select scratch pointer and its stride.
                    "qsa_prep_fused_cuda" => (21, &[11, 19, 20]),
                    n if n.starts_with("qsa_index_scores_m") && n.ends_with("_hist_cuda") => {
                        (11, &[3, 7, 8, 9])
                    }
                    n if n.starts_with("qsa_index_scores_m") && n.ends_with("_persist_cuda") => {
                        (10, &[3, 7, 8, 9])
                    }
                    "qsa_select_kernel" => (6, &[1, 5]),
                    "qsa_select_hist_cuda" => (4, &[1]),
                    "qsa_select_split_hist_cuda" => (4, &[1]),
                    "qsa_select_split_thresh_cuda" => (3, &[]),
                    "qsa_select_split_compact_cuda" => (6, &[1]),
                    "qsa_select_split_finalize_cuda" => (7, &[1]),
                    "qsa_prefill_scores4_round2_kernel"
                    | "qsa_decode_scores5_direct_kernel"
                    | "qsa_index_scores_direct_kernel" => (10, &[3, 7]),
                    "qsa_index_scores_m1_cuda"
                    | "qsa_index_scores_m8_cuda"
                    | "qsa_index_scores_m16_cuda"
                    | "qsa_index_scores_m32_cuda" => (10, &[3, 7, 8, 9]),
                    "qsa_attention_direct_pages_kernel" | "qsa_attention_split_direct_kernel" => {
                        (15, &[6, 11, 12])
                    }
                    "qsa_prefill_attn_direct_cuda" | "qsa_prefill_attn_split_cuda" => {
                        (14, &[6, 11, 12, 13])
                    }
                    "qsa_prefill_attn_tc_v2_cuda" => (17, &[6, 11, 12, 13, 14, 16]),
                    "qsa_prefill_attn_tc_cuda" => (15, &[6, 11, 12, 13, 14]),
                    "qsa_prefill_attn_merge_cuda" => (5, &[4]),
                    "_tile_topk" => (5, &[1, 4]),
                    "_join_runs" => (6, &[2, 4, 5]),
                    "_pack_selection" => (5, &[2, 4]),
                    "silu_and_mul_kernel" => (2, &[]),
                    "moe_reduce_shared_gate_kernel" => (4, &[]),
                    "router_top10_cuda" => (5, &[3, 4]),
                    "silu_and_mul_strided_bf16" => (4, &[2, 3]),
                    "moe_reduce_shared_gate_strided_bf16"
                    | "moe_reduce_shared_gate_strided_bf16_v2" => (6, &[4, 5]),
                    "moe_reduce_top8_bf16_cuda" | "moe_reduce_top8_vec8_bf16_cuda" => {
                        (6, &[3, 4, 5])
                    }
                    "split_ba_bf16" | "split_hc_down_bf16" => (4, &[3]),
                    _ => (0, &[]),
                };
                let mut arguments = Vec::with_capacity(count);
                for (index, _) in (0..count).enumerate() {
                    // SAFETY: the mock's kernel ABI table matches the test launch signatures.
                    let pointer = unsafe { *argument_values.add(index) };
                    // SAFETY: each entry points at its live Rust launch value for this call.
                    arguments.push(if scalars.contains(&index) {
                        unsafe { (pointer as *const i32).read() as u32 as u64 }
                    } else {
                        unsafe { (pointer as *const u64).read() }
                    });
                }
                let record = LaunchRecord {
                    name,
                    grid: [grid_x, grid_y, grid_z],
                    block: [block_x, block_y, block_z],
                    shared_memory_bytes,
                    arguments,
                };
                state
                    .launch_streams
                    .push((record.name.clone(), stream as usize));
                state.launches.push(record.clone());
                state.stream_log.push(StreamOp::Launch {
                    stream: stream as usize,
                });
                // Release the other stream only once this successful launch is in the trace.
                if let Some(gate) = state.launch_gate.as_mut() {
                    if stream as usize == gate.awaited && !gate.open {
                        gate.open = true;
                        LAUNCH_GATE.notify_all();
                    } else if stream as usize == gate.partner && !gate.partner_launched {
                        gate.partner_launched = true;
                        LAUNCH_GATE.notify_all();
                    }
                }
                state.capture_node(CapturedNode::Kernel {
                    function: function as usize,
                    record,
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

    unsafe extern "C" fn stream_begin_capture(stream: StreamHandle, _: c_int) -> DriverResult {
        let result = record(Operation::StreamBeginCapture);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.capturing = true;
                state.captured.clear();
            });
        }
        result
    }

    unsafe extern "C" fn stream_end_capture(
        stream: StreamHandle,
        graph: *mut GraphHandle,
    ) -> DriverResult {
        let result = record(Operation::StreamEndCapture);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            let handle = handle();
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *graph = handle as GraphHandle };
            register(handle);
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.capturing = false;
                let captured = std::mem::take(&mut state.captured);
                state.graphs.insert(handle, captured);
                state.last_graph = handle;
            });
        } else if result == 901 {
            // CUDA_ERROR_STREAM_CAPTURE_INVALIDATED still terminates capture on the stream.
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                state.capturing = false;
                state.captured.clear();
            });
        }
        result
    }

    unsafe extern "C" fn stream_is_capturing(
        stream: StreamHandle,
        status: *mut c_int,
    ) -> DriverResult {
        let result = record(Operation::StreamIsCapturing);
        if result == 0 {
            let context_result = check_resource(stream as usize);
            if context_result != 0 {
                return context_result;
            }
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *status = i32::from(STATE.with(|state| state.borrow().capturing)) };
        }
        result
    }

    unsafe extern "C" fn graph_instantiate(
        exec: *mut GraphExecHandle,
        graph: GraphHandle,
        _: u64,
    ) -> DriverResult {
        let result = record(Operation::GraphInstantiate);
        if result == 0 {
            let context_result = check_resource(graph as usize);
            if context_result != 0 {
                return context_result;
            }
            let handle = handle();
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe { *exec = handle as GraphExecHandle };
            register(handle);
            STATE.with(|state| {
                state
                    .borrow_mut()
                    .exec_graphs
                    .insert(handle, graph as usize);
            });
        }
        result
    }

    unsafe extern "C" fn graph_launch(exec: GraphExecHandle, stream: StreamHandle) -> DriverResult {
        let result = record(Operation::GraphLaunch);
        if result == 0 {
            let exec_result = check_resource(exec as usize);
            if exec_result != 0 {
                return exec_result;
            }
            let stream_result = check_resource(stream as usize);
            if stream_result != 0 {
                return stream_result;
            }
            STATE.with(|state| {
                state.borrow_mut().graph_launches.push(exec as usize);
            });
        }
        result
    }

    unsafe extern "C" fn graph_exec_destroy(_: GraphExecHandle) -> DriverResult {
        record(Operation::GraphExecDestroy)
    }

    unsafe extern "C" fn graph_destroy(_: GraphHandle) -> DriverResult {
        record(Operation::GraphDestroy)
    }

    unsafe extern "C" fn graph_get_nodes(
        graph: GraphHandle,
        nodes: *mut GraphNodeHandle,
        count: *mut usize,
    ) -> DriverResult {
        let result = record(Operation::GraphGetNodes);
        if result == 0 {
            let total = STATE.with(|state| {
                state
                    .borrow()
                    .graphs
                    .get(&(graph as usize))
                    .map_or(0, Vec::len)
            });
            // Like the driver: with an array, *count is its capacity on input and the number written on output.
            // SAFETY: mock receives the same valid in/out pointer as the real driver.
            let filled = if nodes.is_null() {
                total
            } else {
                total.min(unsafe { *count })
            };
            // SAFETY: as above.
            unsafe { *count = filled };
            if !nodes.is_null() {
                for index in 0..filled {
                    let node = handle();
                    STATE.with(|state| {
                        let mut state = state.borrow_mut();
                        state.node_graphs.insert(node, graph as usize);
                        state.node_indices.insert(node, index);
                    });
                    // SAFETY: the wrapper sized the array from the count just reported.
                    unsafe { *nodes.add(index) = node as GraphNodeHandle };
                }
            }
        }
        result
    }

    fn captured_node(node: GraphNodeHandle) -> Option<CapturedNode> {
        STATE.with(|state| {
            let state = state.borrow();
            let graph = state.node_graphs.get(&(node as usize))?;
            let index = state.node_indices.get(&(node as usize))?;
            state.graphs.get(graph)?.get(*index).cloned()
        })
    }

    unsafe extern "C" fn graph_node_get_type(
        node: GraphNodeHandle,
        node_type: *mut c_int,
    ) -> DriverResult {
        let result = record(Operation::GraphNodeGetType);
        if result == 0 {
            // SAFETY: mock receives the same valid output pointer as the real driver.
            unsafe {
                *node_type = match captured_node(node) {
                    Some(CapturedNode::Kernel { .. }) => 0,
                    _ => 1,
                }
            };
        }
        result
    }

    unsafe extern "C" fn graph_kernel_node_get_params(
        node: GraphNodeHandle,
        params: *mut KernelNodeParams,
    ) -> DriverResult {
        let result = record(Operation::GraphKernelNodeGetParams);
        if result == 0
            && let Some(CapturedNode::Kernel { function, record }) = captured_node(node)
        {
            // SAFETY: the wrapper supplies a live params struct for this call.
            unsafe {
                let params = &mut *params;
                params.func = function as FunctionHandle;
                params.grid_dim_x = record.grid[0];
                params.grid_dim_y = record.grid[1];
                params.grid_dim_z = record.grid[2];
                params.block_dim_x = record.block[0];
                params.block_dim_y = record.block[1];
                params.block_dim_z = record.block[2];
                params.shared_mem_bytes = record.shared_memory_bytes;
            }
        }
        result
    }

    unsafe extern "C" fn graph_exec_kernel_node_set_params(
        exec: GraphExecHandle,
        node: GraphNodeHandle,
        params: *const KernelNodeParams,
    ) -> DriverResult {
        let result = record(Operation::GraphExecKernelNodeSetParams);
        if result == 0 {
            // SAFETY: the wrapper supplies a live params struct for this call.
            let params = unsafe { &*params };
            STATE.with(|state| {
                let mut state = state.borrow_mut();
                let Some(graph) = state.exec_graphs.get(&(exec as usize)).copied() else {
                    return;
                };
                let Some(index) = state.node_indices.get(&(node as usize)).copied() else {
                    return;
                };
                if let Some(CapturedNode::Kernel { record, .. }) = state
                    .graphs
                    .get_mut(&graph)
                    .and_then(|nodes| nodes.get_mut(index))
                {
                    record.grid = [params.grid_dim_x, params.grid_dim_y, params.grid_dim_z];
                    record.block = [params.block_dim_x, params.block_dim_y, params.block_dim_z];
                    record.shared_memory_bytes = params.shared_mem_bytes;
                }
            });
        }
        result
    }

    unsafe extern "C" fn graph_exec_update(
        _: GraphExecHandle,
        _: GraphHandle,
        info: *mut GraphExecUpdateResultInfo,
    ) -> DriverResult {
        let result = record(Operation::GraphExecUpdate);
        if result == 0 {
            // SAFETY: the wrapper supplies a live result struct for this call.
            unsafe { (*info).result = 0 };
        }
        result
    }

    pub(crate) fn driver() -> Rc<Driver> {
        Driver::from_mock(DriverApi {
            init,
            device_get_count,
            device_get,
            device_get_attribute,
            context_create,
            context_destroy,
            context_set_current,
            device_can_access_peer,
            context_enable_peer_access,
            stream_create,
            stream_destroy,
            stream_synchronize,
            stream_wait_event,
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
            copy_peer,
            module_load_data,
            module_get_function,
            function_set_attribute,
            function_get_attribute,
            launch_kernel,
            get_error_name,
            get_error_string,
            stream_begin_capture,
            stream_end_capture,
            stream_is_capturing,
            graph_instantiate,
            graph_launch,
            graph_exec_destroy,
            graph_destroy,
            graph_get_nodes,
            graph_node_get_type,
            graph_kernel_node_get_params,
            graph_exec_kernel_node_set_params,
            graph_exec_update,
        })
    }
}
