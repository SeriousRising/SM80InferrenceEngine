use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::error::Error;
use std::ffi::CString;
use std::fmt;
use std::marker::PhantomData;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};

mod blas;
#[cfg(not(test))]
mod cublaslt;
#[cfg(test)]
pub(crate) mod cublaslt;
#[cfg(not(test))]
mod ffi;
#[cfg(test)]
pub(crate) mod ffi;

pub(crate) mod profile;
use profile::{CopyKind, Dispatch};

pub(crate) use ffi::DynamicLibrary;

pub use blas::{
    AutotuneRecord, Blas, CUBLASLT_COMPUTE_MODE, CUBLASLT_TUNING_FORMAT, CublasLtAlgoEntry,
    CublasLtLoadReport, CublasLtTuning,
};

#[cfg(test)]
mod tests;

use ffi::Driver;

pub type Result<T> = std::result::Result<T, CudaError>;

/// Match the two GPU identities from a component receipt using NVIDIA's UUID spelling.
pub(crate) fn distinct_gpu_uuids(left: Option<&str>, right: Option<&str>) -> bool {
    fn valid(id: &str) -> bool {
        id.strip_prefix("GPU-").is_some_and(|uuid| {
            uuid.len() == 36
                && uuid.bytes().enumerate().all(|(index, byte)| match index {
                    8 | 13 | 18 | 23 => byte == b'-',
                    _ => byte.is_ascii_hexdigit(),
                })
        })
    }
    match (left, right) {
        (Some(left), Some(right)) => {
            valid(left) && valid(right) && !left.eq_ignore_ascii_case(right)
        }
        _ => false,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaError {
    LibraryLoad {
        library: String,
        message: String,
    },
    MissingSymbol(&'static str),
    Driver {
        operation: &'static str,
        code: i32,
        name: String,
        description: String,
    },
    Blas {
        operation: &'static str,
        code: i32,
        name: String,
        description: String,
    },
    InvalidDevice {
        ordinal: i32,
        count: i32,
    },
    InvalidLength {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidLaunch(&'static str),
    InteriorNul(&'static str),
    SizeOverflow(&'static str),
    HostInFlight,
    ContextBusy,
}

impl fmt::Display for CudaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoad { library, message } => {
                write!(formatter, "could not load {library}: {message}")
            }
            Self::MissingSymbol(symbol) => write!(formatter, "missing CUDA symbol {symbol}"),
            Self::Driver {
                operation,
                code,
                name,
                description,
            }
            | Self::Blas {
                operation,
                code,
                name,
                description,
            } => write!(
                formatter,
                "{operation} failed with {name} ({code}): {description}"
            ),
            Self::InvalidDevice { ordinal, count } => write!(
                formatter,
                "CUDA device ordinal {ordinal} is outside 0..{count}"
            ),
            Self::InvalidLength {
                what,
                expected,
                actual,
            } => write!(
                formatter,
                "{what} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidLaunch(reason) => {
                write!(formatter, "invalid launch configuration: {reason}")
            }
            Self::InteriorNul(what) => write!(formatter, "{what} contains an interior NUL"),
            Self::SizeOverflow(what) => write!(formatter, "{what} size overflow"),
            Self::HostInFlight => write!(formatter, "pinned host buffer is in flight"),
            Self::ContextBusy => write!(formatter, "CUDA context still has owned streams"),
        }
    }
}

impl Error for CudaError {}

mod sealed {
    pub trait Sealed {}
}

pub trait Element: sealed::Sealed + Copy + 'static {}

macro_rules! elements {
    ($($type:ty),+ $(,)?) => {$ (
        impl sealed::Sealed for $type {}
        impl Element for $type {}
    )+ };
}

elements!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub compute_capability_major: i32,
    pub compute_capability_minor: i32,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_memory_bytes: u32,
}

impl LaunchConfig {
    pub fn new(grid: [u32; 3], block: [u32; 3], shared_memory_bytes: u32) -> Self {
        Self {
            grid,
            block,
            shared_memory_bytes,
        }
    }

    pub fn one_dimensional(grid: u32, block: u32) -> Self {
        Self::new([grid, 1, 1], [block, 1, 1], 0)
    }

    fn validate(self) -> Result<()> {
        if self.grid.contains(&0) {
            return Err(CudaError::InvalidLaunch("grid dimensions must be nonzero"));
        }
        if self.block.contains(&0) {
            return Err(CudaError::InvalidLaunch("block dimensions must be nonzero"));
        }
        Ok(())
    }
}

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CURRENT_CONTEXT: Cell<(u64, ffi::ContextHandle)> = const { Cell::new((0, std::ptr::null_mut())) };
}

fn note_current_context(id: u64, handle: ffi::ContextHandle) {
    CURRENT_CONTEXT.with(|current| current.set((id, handle)));
}

struct ContextInner {
    driver: Rc<Driver>,
    id: u64,
    handle: Cell<ffi::ContextHandle>,
    active_captures: Cell<usize>,
    ordinal: i32,
}

impl ContextInner {
    fn make_current(&self) -> Result<()> {
        let handle = self.handle.get();
        if handle.is_null() {
            return Err(CudaError::InvalidLaunch(
                "cannot make a closed CUDA context current",
            ));
        }
        if CURRENT_CONTEXT.with(|current| current.get()) == (self.id, handle) {
            return Ok(());
        }
        self.driver.context_set_current(handle)?;
        note_current_context(self.id, handle);
        Ok(())
    }

    fn close(&self) -> Result<()> {
        let handle = self.handle.get();
        if handle.is_null() {
            return Ok(());
        }
        self.make_current()?;
        self.handle.replace(std::ptr::null_mut());
        let result = self.driver.context_destroy(handle);
        if result.is_ok() {
            note_current_context(0, std::ptr::null_mut());
        }
        result
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub struct Context {
    inner: Rc<ContextInner>,
    info: DeviceInfo,
}

impl Context {
    pub fn new(ordinal: i32) -> Result<Self> {
        Self::with_any_driver(Driver::load()?, ordinal)
    }

    #[cfg(test)]
    pub(crate) fn with_driver(driver: Rc<Driver>, ordinal: i32) -> Result<Self> {
        Self::with_any_driver(driver, ordinal)
    }

    fn with_any_driver(driver: Rc<Driver>, ordinal: i32) -> Result<Self> {
        driver.init()?;
        let count = driver.device_count()?;
        if ordinal < 0 || ordinal >= count {
            return Err(CudaError::InvalidDevice { ordinal, count });
        }
        let device = driver.device_get(ordinal)?;
        let compute_capability_major =
            driver.device_attribute(device, ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let compute_capability_minor =
            driver.device_attribute(device, ffi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let handle = driver.context_create(device)?;
        let id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        note_current_context(id, handle);
        Ok(Self {
            inner: Rc::new(ContextInner {
                driver,
                id,
                handle: Cell::new(handle),
                active_captures: Cell::new(0),
                ordinal,
            }),
            info: DeviceInfo {
                ordinal,
                compute_capability_major,
                compute_capability_minor,
            },
        })
    }

    pub fn make_current(&self) -> Result<()> {
        self.inner.make_current()
    }

    pub(crate) fn exclusively_owned(&self) -> bool {
        Rc::strong_count(&self.inner) == 1
            && Rc::weak_count(&self.inner) == 0
            && Rc::strong_count(&self.inner.driver) == 1
            && Rc::weak_count(&self.inner.driver) == 0
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.inner.active_captures.get() != 0
    }

    pub(crate) fn raw_handle(&self) -> usize {
        self.inner.handle.get() as usize
    }

    pub fn device_info(&self) -> DeviceInfo {
        self.info
    }

    pub(crate) fn device_uuid(&self) -> Result<[u8; 16]> {
        let device = self.inner.driver.device_get(self.info.ordinal)?;
        self.inner.driver.device_uuid(device)
    }

    pub fn multi_processor_count(&self) -> Result<i32> {
        let device = self.inner.driver.device_get(self.info.ordinal)?;
        self.inner
            .driver
            .device_attribute(device, ffi::DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }

    pub fn max_shared_memory_per_block_optin(&self) -> Result<i32> {
        let device = self.inner.driver.device_get(self.info.ordinal)?;
        self.inner.driver.device_attribute(
            device,
            ffi::DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
    }

    /// `cuDeviceCanAccessPeer` from this context's device to `peer_ordinal`.
    /// A probe only: `false` (or a driver error) keeps callers on host staging.
    pub fn can_access_peer(&self, peer_ordinal: i32) -> Result<bool> {
        let count = self.inner.driver.device_count()?;
        if peer_ordinal < 0 || peer_ordinal >= count {
            return Err(CudaError::InvalidDevice {
                ordinal: peer_ordinal,
                count,
            });
        }
        let device = self.inner.driver.device_get(self.info.ordinal)?;
        let peer = self.inner.driver.device_get(peer_ordinal)?;
        self.inner.driver.device_can_access_peer(device, peer)
    }

    /// `cuCtxEnablePeerAccess` for `peer`'s context from this one. Call only
    /// after [`Context::can_access_peer`] returned true in this direction.
    /// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` counts as success.
    pub fn enable_peer_access(&self, peer: &Context) -> Result<()> {
        self.make_current()?;
        self.inner
            .driver
            .context_enable_peer_access(peer.inner.handle.get())
    }

    pub fn stream(&self) -> Result<Stream<'_>> {
        self.make_current()?;
        let handle = self.inner.driver.stream_create()?;
        Ok(Stream {
            inner: Rc::new(StreamInner {
                context: Rc::clone(&self.inner),
                handle: Cell::new(handle),
                capturing: Cell::new(false),
                in_flight: RefCell::new(VecDeque::new()),
                pending: RefCell::new(Vec::new()),
                spare_events: RefCell::new(Vec::new()),
                next_event: Cell::new(1),
                profile: RefCell::new(None),
            }),
            brand: PhantomData,
        })
    }

    /// Creates a reusable non-timing event (`CU_EVENT_DISABLE_TIMING`) for cross-stream
    /// fork/join dependencies (including inside CUDA graph stream capture).
    pub fn sync_event(&self) -> Result<SyncEvent<'_>> {
        const EVENT_DISABLE_TIMING: u32 = 0x2;
        self.make_current()?;
        let handle = self.inner.driver.event_create_flags(EVENT_DISABLE_TIMING)?;
        Ok(SyncEvent {
            context: Rc::clone(&self.inner),
            driver: Rc::clone(&self.inner.driver),
            handle: Cell::new(handle),
            brand: PhantomData,
        })
    }

    pub fn allocate<T: Element>(&self, len: usize) -> Result<DeviceBuffer<'_, T>> {
        self.make_current()?;
        let bytes = byte_len::<T>(len)?;
        let pointer = self.inner.driver.memory_allocate(bytes)?;
        Ok(DeviceBuffer {
            address: pointer,
            allocation: Rc::new(Allocation {
                context: Rc::clone(&self.inner),
                driver: Rc::clone(&self.inner.driver),
                pointer: Cell::new(pointer),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    pub fn allocate_pinned<T: Element>(&self, len: usize) -> Result<PinnedBuffer<'_, T>> {
        self.make_current()?;
        let bytes = byte_len::<T>(len)?;
        let pointer = self.inner.driver.memory_allocate_host(bytes)?;
        ffi::zero_host(pointer, bytes);
        Ok(PinnedBuffer {
            allocation: Rc::new(HostAllocation {
                allocation: Allocation {
                    context: Rc::clone(&self.inner),
                    driver: Rc::clone(&self.inner.driver),
                    pointer: Cell::new(pointer as ffi::DevicePointer),
                },
                in_flight: Cell::new(0),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    /// (free, total) device memory in bytes, as cuMemGetInfo reports it for this context.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.make_current()?;
        self.inner.driver.memory_get_info()
    }

    pub fn load_module(&self, image: &[u8]) -> Result<Module<'_>> {
        self.make_current()?;
        if image.is_empty() {
            return Err(CudaError::InvalidLength {
                what: "module image",
                expected: 1,
                actual: 0,
            });
        }
        let mut terminated = Vec::with_capacity(image.len() + 1);
        terminated.extend_from_slice(image);
        terminated.push(0);
        let handle = self.inner.driver.module_load_data(&terminated)?;
        Ok(Module {
            context: Rc::clone(&self.inner),
            driver: Rc::clone(&self.inner.driver),
            handle,
            brand: PhantomData,
        })
    }

    pub fn close(self) -> Result<()> {
        if Rc::strong_count(&self.inner) != 1 {
            return Err(CudaError::ContextBusy);
        }
        self.inner.close()
    }
}

fn byte_len<T>(len: usize) -> Result<usize> {
    if len == 0 || std::mem::size_of::<T>() == 0 {
        return Err(CudaError::InvalidLength {
            what: "buffer",
            expected: 1,
            actual: len,
        });
    }
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or(CudaError::SizeOverflow("buffer"))
}

struct Allocation {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    pointer: Cell<ffi::DevicePointer>,
}

impl Allocation {
    fn release(&self) -> Result<()> {
        let pointer = self.pointer.get();
        if pointer == 0 {
            return Ok(());
        }
        self.context.make_current()?;
        self.pointer.replace(0);
        self.driver.memory_free(pointer)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

struct HostAllocation {
    allocation: Allocation,
    in_flight: Cell<usize>,
}

impl HostAllocation {
    fn is_in_flight(&self) -> bool {
        self.in_flight.get() > 0
    }

    fn submit(&self) {
        self.in_flight.set(
            self.in_flight
                .get()
                .checked_add(1)
                .expect("in-flight host operation count overflowed"),
        );
    }

    fn reclaim(&self) {
        self.in_flight.set(
            self.in_flight
                .get()
                .checked_sub(1)
                .expect("in-flight host operation reclaimed exactly once"),
        );
    }

    fn release(&self) -> Result<()> {
        let pointer = self.allocation.pointer.get();
        if pointer == 0 {
            return Ok(());
        }
        self.allocation.context.make_current()?;
        self.allocation.pointer.replace(0);
        self.allocation
            .driver
            .memory_free_host(pointer as *mut std::ffi::c_void)
    }
}

impl Drop for HostAllocation {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

pub struct DeviceBuffer<'ctx, T: Element> {
    address: ffi::DevicePointer,
    allocation: Rc<Allocation>,
    len: usize,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
    element: PhantomData<T>,
}

impl<'ctx, T: Element> DeviceBuffer<'ctx, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub(crate) fn raw_address(&self) -> u64 {
        self.address
    }

    /// Another handle to the same allocation (reference-counted; the device
    /// memory frees when the last handle drops). For weights one executor
    /// loads and another on the same context reads, e.g. the shared lm_head.
    pub fn share(&self) -> Self {
        Self {
            address: self.address,
            allocation: Rc::clone(&self.allocation),
            len: self.len,
            brand: PhantomData,
            element: PhantomData,
        }
    }

    /// A bounded, nonempty element range in the same device allocation.
    /// Kernels and copies retain the original allocation until their stream completes.
    pub fn view(&self, first: usize, len: usize) -> Result<Self> {
        let end = first
            .checked_add(len)
            .ok_or(CudaError::SizeOverflow("device view"))?;
        if len == 0 || end > self.len {
            return Err(CudaError::InvalidLength {
                what: "device view",
                expected: self.len,
                actual: end,
            });
        }
        let bytes = first
            .checked_mul(size_of::<T>())
            .ok_or(CudaError::SizeOverflow("device view"))?;
        let address = self
            .address
            .checked_add(bytes as u64)
            .ok_or(CudaError::SizeOverflow("device pointer"))?;
        Ok(Self {
            address,
            len,
            ..self.share()
        })
    }

    pub(crate) fn is_unique(&self) -> bool {
        Rc::strong_count(&self.allocation) == 1
    }

    pub fn as_arg<'buffer>(&'buffer self) -> KernelArg<'ctx, 'buffer> {
        self.as_arg_at(0)
            .expect("a nonempty device buffer has element zero")
    }

    pub fn as_arg_at<'buffer>(&'buffer self, index: usize) -> Result<KernelArg<'ctx, 'buffer>> {
        if index >= self.len {
            return Err(CudaError::InvalidLength {
                what: "device buffer offset",
                expected: self.len,
                actual: index,
            });
        }
        let byte_offset = index
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CudaError::SizeOverflow("device buffer offset"))?;
        let pointer = self
            .raw_address()
            .checked_add(byte_offset as u64)
            .ok_or(CudaError::SizeOverflow("device pointer"))?;
        Ok(KernelArg {
            value: KernelArgValue::Device {
                pointer,
                allocation: Rc::clone(&self.allocation),
            },
            brand: PhantomData,
            borrow: PhantomData,
        })
    }

    #[cfg(test)]
    pub(crate) fn address(&self) -> u64 {
        self.raw_address()
    }

    pub fn free(self) -> Result<()> {
        if Rc::strong_count(&self.allocation) == 1 {
            self.allocation.release()?;
        }
        Ok(())
    }
}

pub struct PinnedBuffer<'ctx, T: Element> {
    allocation: Rc<HostAllocation>,
    len: usize,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
    element: PhantomData<T>,
}

impl<'ctx, T: Element> PinnedBuffer<'ctx, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn as_slice(&self) -> Result<&[T]> {
        if self.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        Ok(ffi::host_slice(
            self.allocation.allocation.pointer.get() as *const T,
            self.len,
        ))
    }

    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        if self.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        Ok(ffi::host_slice_mut(
            self.allocation.allocation.pointer.get() as *mut T,
            self.len,
        ))
    }

    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        let len = self.byte_len();
        Ok(ffi::host_slice_mut(
            self.allocation.allocation.pointer.get() as *mut u8,
            len,
        ))
    }

    pub fn free(self) -> Result<()> {
        if !self.allocation.is_in_flight() && Rc::strong_count(&self.allocation) == 1 {
            self.allocation.release()?;
        }
        Ok(())
    }
}

pub struct Module<'ctx> {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    handle: ffi::ModuleHandle,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Module<'ctx> {
    pub fn get_function(&self, name: &str) -> Result<Function<'ctx>> {
        self.context.make_current()?;
        let c_name = CString::new(name).map_err(|_| CudaError::InteriorNul("function name"))?;
        let handle = self.driver.module_get_function(self.handle, &c_name)?;
        Ok(Function {
            driver: Rc::clone(&self.driver),
            handle,
            name: name.into(),
            brand: PhantomData,
        })
    }
}

/// Modules are never unloaded, so a function stays valid for its context's lifetime and can be
/// resolved once and kept.
pub struct Function<'ctx> {
    driver: Rc<Driver>,
    handle: ffi::FunctionHandle,
    name: Rc<str>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl Function<'_> {
    pub fn set_max_dynamic_shared_memory(&self, bytes: u32) -> Result<()> {
        self.driver.function_set_attribute(
            self.handle,
            ffi::FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes,
        )
    }

    pub fn num_registers(&self) -> Result<i32> {
        self.driver
            .function_get_attribute(self.handle, ffi::FUNCTION_ATTRIBUTE_NUM_REGS)
    }

    pub(crate) fn launch_attributes(&self) -> Result<(i32, i32, i32, i32, i32)> {
        let get = |attribute| self.driver.function_get_attribute(self.handle, attribute);
        Ok((get(ffi::FUNCTION_ATTRIBUTE_BINARY_VERSION)?,
            get(ffi::FUNCTION_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            get(ffi::FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            get(ffi::FUNCTION_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
            self.num_registers()?))
    }
}

/// Thread interaction mode of a stream capture (`CUstreamCaptureMode`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

/// Capture state of a stream (`CUstreamCaptureStatus`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureStatus {
    None,
    Active,
    Invalidated,
}

/// Outcome of [`GraphExec::update`] (`CUgraphExecUpdateResult`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphUpdateResult {
    Success,
    Error,
    TopologyChanged,
    NodeTypeChanged,
    FunctionChanged,
    ParametersChanged,
    NotSupported,
    UnsupportedFunctionChange,
    AttributesChanged,
    Unknown(i32),
}

impl GraphUpdateResult {
    fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Success,
            1 => Self::Error,
            2 => Self::TopologyChanged,
            3 => Self::NodeTypeChanged,
            4 => Self::FunctionChanged,
            5 => Self::ParametersChanged,
            6 => Self::NotSupported,
            7 => Self::UnsupportedFunctionChange,
            8 => Self::AttributesChanged,
            other => Self::Unknown(other),
        }
    }
}

/// One node of a [`Graph`]; valid while its graph is alive.
#[derive(Clone, Copy, Debug)]
pub struct GraphNode {
    handle: ffi::GraphNodeHandle,
}

/// A captured graph template. Buffers referenced by captured work are not tracked by the
/// graph: callers must keep them alive until every [`GraphExec`] made from it is destroyed
/// and a stream fence has passed its last launch. The executor's graphs only reference
/// buffers the executor itself owns for its whole lifetime.
pub struct Graph<'ctx> {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    handle: Cell<ffi::GraphHandle>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Graph<'ctx> {
    pub fn instantiate(&self) -> Result<GraphExec<'ctx>> {
        self.context.make_current()?;
        let handle = self.driver.graph_instantiate(self.handle.get())?;
        Ok(GraphExec {
            context: Rc::clone(&self.context),
            driver: Rc::clone(&self.driver),
            handle: Cell::new(handle),
            brand: PhantomData,
        })
    }

    pub fn node_count(&self) -> Result<usize> {
        self.context.make_current()?;
        Ok(self.driver.graph_nodes(self.handle.get())?.len())
    }

    /// The graph's kernel nodes (node type `CU_GRAPH_NODE_TYPE_KERNEL`), in driver order.
    pub fn kernel_nodes(&self) -> Result<Vec<GraphNode>> {
        self.context.make_current()?;
        let mut kernel = Vec::new();
        for handle in self.driver.graph_nodes(self.handle.get())? {
            if self.driver.graph_node_type(handle)? == 0 {
                kernel.push(GraphNode { handle });
            }
        }
        Ok(kernel)
    }

    pub fn kernel_node_config(&self, node: GraphNode) -> Result<LaunchConfig> {
        self.context.make_current()?;
        self.driver.graph_kernel_node_config(node.handle)
    }
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            let handle = self.handle.replace(std::ptr::null_mut());
            if !handle.is_null() {
                let _ = self.driver.graph_destroy(handle);
            }
        }
    }
}

/// An instantiated graph, launchable with [`Stream::launch_graph`].
pub struct GraphExec<'ctx> {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    handle: Cell<ffi::GraphExecHandle>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> GraphExec<'ctx> {
    /// Replaces one kernel node's launch in this exec; the template graph is unchanged.
    /// The node must come from the template this exec was instantiated from.
    pub fn set_kernel_node_launch(
        &self,
        node: GraphNode,
        function: &Function<'ctx>,
        config: LaunchConfig,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<()> {
        self.context.make_current()?;
        config.validate()?;
        let mut values = launch_values(args);
        let mut pointers = values
            .iter_mut()
            .map(|value| value.as_mut_pointer())
            .collect::<Vec<_>>();
        self.driver.graph_exec_kernel_node_set_params(
            self.handle.get(),
            node.handle,
            function.handle,
            config,
            &mut pointers,
        )
    }

    /// Updates this exec in place from a same-topology template.
    pub fn update(&self, graph: &Graph<'ctx>) -> Result<GraphUpdateResult> {
        self.context.make_current()?;
        Ok(GraphUpdateResult::from_code(
            self.driver
                .graph_exec_update(self.handle.get(), graph.handle.get())?,
        ))
    }
}

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            let handle = self.handle.replace(std::ptr::null_mut());
            if !handle.is_null() {
                let _ = self.driver.graph_exec_destroy(handle);
            }
        }
    }
}

fn launch_values(args: &[KernelArg<'_, '_>]) -> Vec<LaunchValue> {
    args.iter()
        .map(|argument| match &argument.value {
            KernelArgValue::Device { pointer, .. } => LaunchValue::U64(*pointer),
            KernelArgValue::U32(value) => LaunchValue::U32(*value),
            KernelArgValue::I32(value) => LaunchValue::I32(*value),
            KernelArgValue::U64(value) => LaunchValue::U64(*value),
            KernelArgValue::I64(value) => LaunchValue::I64(*value),
            KernelArgValue::F32(value) => LaunchValue::F32(*value),
            KernelArgValue::F64(value) => LaunchValue::F64(*value),
        })
        .collect()
}

#[derive(Clone)]
enum KernelArgValue {
    Device {
        pointer: ffi::DevicePointer,
        allocation: Rc<Allocation>,
    },
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
}

#[derive(Clone)]
pub struct KernelArg<'ctx, 'buffer> {
    value: KernelArgValue,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
    borrow: PhantomData<&'buffer ()>,
}

macro_rules! scalar_args {
    ($($type:ty => $variant:ident),+ $(,)?) => {$ (
        impl<'ctx, 'buffer> From<$type> for KernelArg<'ctx, 'buffer> {
            fn from(value: $type) -> Self {
                Self {
                    value: KernelArgValue::$variant(value),
                    brand: PhantomData,
                    borrow: PhantomData,
                }
            }
        }
    )+ };
}

scalar_args!(u32 => U32, i32 => I32, u64 => U64, i64 => I64, f32 => F32, f64 => F64);

struct EventInner {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    handle: Cell<ffi::EventHandle>,
    /// The recording stream: it reclaims work up to this event, and a dropped event's handle
    /// goes back to its pool while it is open.
    stream: Weak<StreamInner>,
}

impl EventInner {
    fn make_current(&self) -> Result<()> {
        self.context.make_current()
    }

    fn close(&self) -> Result<()> {
        let handle = self.handle.get();
        if handle.is_null() {
            return Ok(());
        }
        self.make_current()?;
        self.handle.replace(std::ptr::null_mut());
        self.driver.event_destroy(handle)
    }
}

impl Drop for EventInner {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.upgrade()
            && !stream.handle.get().is_null()
            && !self.handle.get().is_null()
        {
            stream
                .spare_events
                .borrow_mut()
                .push(self.handle.replace(std::ptr::null_mut()));
            return;
        }
        let _ = self.close();
    }
}

pub struct Event<'ctx> {
    inner: Rc<EventInner>,
    id: u64,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Event<'ctx> {
    pub fn synchronize(&self) -> Result<()> {
        self.inner.make_current()?;
        let result = self.inner.driver.event_synchronize(self.inner.handle.get());
        if let Some(stream) = self.inner.stream.upgrade() {
            stream.profile_reclaim(self.id, &result);
            result?;
            stream.reclaim_through(self.id)
        } else {
            result
        }
    }

    pub fn elapsed_time(&self, later: &Event<'ctx>) -> Result<f32> {
        self.inner.make_current()?;
        self.inner
            .driver
            .event_elapsed_time(self.inner.handle.get(), later.inner.handle.get())
    }

    pub fn close(self) -> Result<()> {
        self.inner.close()
    }

    pub(crate) fn raw_handle(&self) -> usize {
        self.inner.handle.get() as usize
    }
}

/// Reusable non-timing CUDA event for cross-stream fork/join dependencies.
pub struct SyncEvent<'ctx> {
    context: Rc<ContextInner>,
    driver: Rc<Driver>,
    handle: Cell<ffi::EventHandle>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl SyncEvent<'_> {
    pub(crate) fn raw_handle(&self) -> usize {
        self.handle.get() as usize
    }

    fn close_inner(&self) -> Result<()> {
        let handle = self.handle.get();
        if handle.is_null() {
            return Ok(());
        }
        self.context.make_current()?;
        self.handle.replace(std::ptr::null_mut());
        self.driver.event_destroy(handle)
    }
}

impl Drop for SyncEvent<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

enum Resource {
    Device(Rc<Allocation>),
    Host(Rc<HostAllocation>),
}

struct InFlight {
    id: u64,
    event: Rc<EventInner>,
    resources: Vec<Resource>,
}

struct StreamInner {
    context: Rc<ContextInner>,
    handle: Cell<ffi::StreamHandle>,
    capturing: Cell<bool>,
    in_flight: RefCell<VecDeque<InFlight>>,
    /// Resources of work enqueued since the last recorded event, which covers them. Submissions
    /// record no event of their own: event create + record per copy or launch dominated enqueue.
    pending: RefCell<Vec<Resource>>,
    spare_events: RefCell<Vec<ffi::EventHandle>>,
    next_event: Cell<u64>,
    profile: RefCell<Option<Box<profile::Recorder>>>,
}

impl StreamInner {
    fn event<'ctx>(self: &Rc<Self>) -> Result<Event<'ctx>> {
        let spare = self.spare_events.borrow_mut().pop();
        let handle = match spare {
            Some(handle) => handle,
            None => self.context.driver.event_create()?,
        };
        let id = self.next_event.get();
        self.next_event.set(
            id.checked_add(1)
                .ok_or(CudaError::SizeOverflow("event ID"))?,
        );
        Ok(Event {
            inner: Rc::new(EventInner {
                context: Rc::clone(&self.context),
                driver: Rc::clone(&self.context.driver),
                handle: Cell::new(handle),
                stream: Rc::downgrade(self),
            }),
            id,
            brand: PhantomData,
        })
    }

    /// Keeps a submitted operation's buffers alive until the next recorded event completes.
    fn submit(&self, resources: impl IntoIterator<Item = Resource>) {
        self.pending.borrow_mut().extend(resources);
    }

    fn record<'ctx>(self: &Rc<Self>) -> Result<Event<'ctx>> {
        self.context.make_current()?;
        let event = self.event()?;
        self.context
            .driver
            .event_record(event.inner.handle.get(), self.handle.get())?;
        self.in_flight.borrow_mut().push_back(InFlight {
            id: event.id,
            event: Rc::clone(&event.inner),
            resources: std::mem::take(&mut *self.pending.borrow_mut()),
        });
        Ok(event)
    }

    fn reclaim_through(&self, id: u64) -> Result<()> {
        let mut first_error = None;
        loop {
            let should_reclaim = self
                .in_flight
                .borrow()
                .front()
                .is_some_and(|work| work.id <= id);
            if !should_reclaim {
                break;
            }
            let work = self
                .in_flight
                .borrow_mut()
                .pop_front()
                .expect("front exists");
            if let Err(error) = reclaim_resources(work.resources)
                && first_error.is_none()
            {
                first_error = Some(error);
            }
            drop(work.event);
        }
        first_error.map_or(Ok(()), Err)
    }

    fn synchronize(&self) -> Result<()> {
        self.context.make_current()?;
        let result = self.context.driver.stream_synchronize(self.handle.get());
        self.profile_reclaim(u64::MAX, &result);
        result?;
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        let recorded = self.reclaim_through(u64::MAX);
        reclaim_resources(pending).and(recorded)
    }

    fn clear_capture(&self) {
        if self.capturing.replace(false) {
            let active = &self.context.active_captures;
            active.set(active.get() - 1);
        }
    }

    fn clear_capture_if_stopped(&self) {
        if self.capturing.get()
            && matches!(
                self.context.driver.stream_is_capturing(self.handle.get()),
                Ok(0)
            )
        {
            self.clear_capture();
        }
    }

    fn finish_capture(&self) -> Result<()> {
        if !self.capturing.get() {
            return Ok(());
        }
        self.context.make_current()?;
        match self.context.driver.stream_end_capture(self.handle.get()) {
            Ok(graph) => {
                self.clear_capture();
                let _ = self.context.driver.graph_destroy(graph);
                Ok(())
            }
            Err(error) => {
                self.clear_capture_if_stopped();
                Err(error)
            }
        }
    }

    fn close(&self) -> Result<()> {
        if self.handle.get().is_null() {
            return Ok(());
        }
        if let Err(error) = self.finish_capture().and_then(|()| self.synchronize()) {
            self.profile_reclaim(u64::MAX, &Err(error.clone()));
            if self.context.active_captures.get() == 0 {
                self.profile_close();
            }
            self.handle.replace(std::ptr::null_mut());
            for work in self.in_flight.borrow_mut().drain(..) {
                std::mem::forget(work);
            }
            std::mem::forget(std::mem::take(&mut *self.pending.borrow_mut()));
            // A failed capture termination or synchronization may leave the stream capturing
            // or work running; retain the context indefinitely (keeping active_captures set if needed).
            std::mem::forget(Rc::clone(&self.context));
            return Err(error);
        }
        self.profile_close();
        let mut first_error = None;
        for event in self.spare_events.borrow_mut().drain(..) {
            if let Err(error) = self.context.driver.event_destroy(event)
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        let handle = self.handle.replace(std::ptr::null_mut());
        if let Err(error) = self.context.driver.stream_destroy(handle)
            && first_error.is_none()
        {
            first_error = Some(error);
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Reclaims every resource and reports the first failure.
fn reclaim_resources(resources: Vec<Resource>) -> Result<()> {
    let mut first_error = None;
    for resource in resources {
        if let Err(error) = reclaim_resource(resource)
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

fn reclaim_resource(resource: Resource) -> Result<()> {
    match resource {
        Resource::Device(allocation) => {
            if Rc::strong_count(&allocation) == 1 {
                allocation.release()?;
            }
        }
        Resource::Host(allocation) => {
            allocation.reclaim();
            if Rc::strong_count(&allocation) == 1 {
                allocation.release()?;
            }
        }
    }
    Ok(())
}

pub struct Stream<'ctx> {
    inner: Rc<StreamInner>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Stream<'ctx> {
    pub fn allocate_pinned<T: Element>(&self, len: usize) -> Result<PinnedBuffer<'ctx, T>> {
        self.inner.context.make_current()?;
        let bytes = byte_len::<T>(len)?;
        let pointer = self.inner.context.driver.memory_allocate_host(bytes)?;
        ffi::zero_host(pointer, bytes);
        Ok(PinnedBuffer {
            allocation: Rc::new(HostAllocation {
                allocation: Allocation {
                    context: Rc::clone(&self.inner.context),
                    driver: Rc::clone(&self.inner.context.driver),
                    pointer: Cell::new(pointer as ffi::DevicePointer),
                },
                in_flight: Cell::new(0),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    /// Records an event after all work enqueued so far; synchronizing on it also releases that
    /// work's buffers. Launches and copies record no events of their own.
    pub fn record_event(&self) -> Result<Event<'ctx>> {
        self.inner.record()
    }

    #[cfg(test)]
    pub(crate) fn raw_handle(&self) -> usize {
        self.inner.handle.get() as usize
    }

    /// Orders all subsequent work on this stream after `event` (`cuStreamWaitEvent`).
    pub fn wait_event(&self, event: &Event<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_wait_event(self.inner.handle.get(), event.inner.handle.get())
    }

    /// Records a reusable non-timing event on this stream (`cuEventRecord`).
    pub fn record_sync_event(&self, event: &SyncEvent<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .event_record(event.handle.get(), self.inner.handle.get())
    }

    /// Orders all subsequent work on this stream after `event` (`cuStreamWaitEvent`).
    pub fn wait_sync_event(&self, event: &SyncEvent<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_wait_event(self.inner.handle.get(), event.handle.get())
    }

    /// Joins `other` back onto this stream via `event` (`cuEventRecord` on `other`, then
    /// `cuStreamWaitEvent` on `self`), transferring `other`'s pending resource retentions
    /// onto `self` so they stay alive until `self` completes past the join without
    /// growing `other`'s pending queue across eager steps.
    pub fn join_stream(&self, other: &Stream<'ctx>, event: &SyncEvent<'ctx>) -> Result<()> {
        other.record_sync_event(event)?;
        self.wait_sync_event(event)?;
        let transferred = std::mem::take(&mut *other.inner.pending.borrow_mut());
        if !transferred.is_empty() {
            self.inner.pending.borrow_mut().extend(transferred);
        }
        Ok(())
    }

    pub(crate) fn wait_event_raw(&self, event: usize) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_wait_event(self.inner.handle.get(), event as ffi::EventHandle)
    }

    pub fn launch(
        &self,
        function: &Function<'ctx>,
        config: LaunchConfig,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<()> {
        self.inner.context.make_current()?;
        config.validate()?;
        let mut values = launch_values(args);
        let mut pointers = values
            .iter_mut()
            .map(|value| value.as_mut_pointer())
            .collect::<Vec<_>>();
        self.inner.profile_dispatch(
            || Dispatch::Kernel(Rc::clone(&function.name), function.handle as usize, config),
            0,
            || {
                self.inner.context.driver.launch_kernel(
                    function.handle,
                    config,
                    self.inner.handle.get(),
                    &mut pointers,
                )
            },
        )?;
        self.inner
            .submit(args.iter().filter_map(|argument| match &argument.value {
                KernelArgValue::Device { allocation, .. } => {
                    Some(Resource::Device(Rc::clone(allocation)))
                }
                _ => None,
            }));
        Ok(())
    }

    pub(crate) fn memset_zero<T: Element>(&self, dest: &DeviceBuffer<'ctx, T>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner.context.driver.memset_zero(
            dest.raw_address(), dest.byte_len(), self.inner.handle.get(),
        )?;
        self.inner.submit([Resource::Device(Rc::clone(&dest.allocation))]);
        Ok(())
    }

    pub fn copy_from_host<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy_from_host_async(source, destination)?;
        self.record_event()?.synchronize()
    }

    pub fn copy_from_host_async<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy(source, destination, true)
    }

    pub fn copy_from_host_range<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
    ) -> Result<()> {
        self.copy_from_host_range_async(source, destination, destination_offset)?;
        self.record_event()?.synchronize()
    }

    pub fn copy_from_host_range_async<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let destination_end = destination_offset.checked_add(source.len);
        if destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "device destination range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        if source.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        let destination_pointer = destination
            .raw_address()
            .checked_add((destination_offset * std::mem::size_of::<T>()) as u64)
            .ok_or(CudaError::SizeOverflow("device destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::H2d),
            source.byte_len(),
            || {
                self.inner.context.driver.copy_host_to_device(
                    destination_pointer,
                    source.allocation.allocation.pointer.get() as *mut std::ffi::c_void,
                    source.byte_len(),
                    self.inner.handle.get(),
                )
            },
        )?;
        source.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&destination.allocation)),
            Resource::Host(Rc::clone(&source.allocation)),
        ]);
        Ok(())
    }

    /// Uploads only the first `len` elements of `source` to the start of
    /// `destination`; the rest of both buffers is untouched.
    pub fn copy_from_host_prefix_async<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        if len == 0 || len > source.len || len > destination.len {
            return Err(CudaError::InvalidLength {
                what: "host prefix copy",
                expected: source.len.min(destination.len),
                actual: len,
            });
        }
        if source.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CudaError::SizeOverflow("host prefix copy"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::H2d),
            bytes,
            || {
                self.inner.context.driver.copy_host_to_device(
                    destination.raw_address(),
                    source.allocation.allocation.pointer.get() as *mut std::ffi::c_void,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        source.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&destination.allocation)),
            Resource::Host(Rc::clone(&source.allocation)),
        ]);
        Ok(())
    }

    /// Uploads `len` elements starting at `source_offset` in `source` into `destination`
    /// starting at `destination_offset`. Like [`Self::copy_from_host_bytes_async`], the
    /// source may already have other disjoint reads in flight; mutable access stays blocked
    /// until all submitted reads complete.
    pub fn copy_from_host_subrange_async<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        source_offset: usize,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let source_end = source_offset.checked_add(len);
        let destination_end = destination_offset.checked_add(len);
        if len == 0 || source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "pinned host source subrange",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        if destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "device destination subrange",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let width = std::mem::size_of::<T>();
        let bytes = len
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("host subrange copy"))?;
        let source_byte_offset = source_offset
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("pinned source offset"))?;
        let destination_byte_offset = destination_offset
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("device destination offset"))?;
        let source_pointer = (source.allocation.allocation.pointer.get() as usize)
            .checked_add(source_byte_offset)
            .ok_or(CudaError::SizeOverflow("pinned source pointer"))?
            as *mut std::ffi::c_void;
        let destination_pointer = destination
            .raw_address()
            .checked_add(destination_byte_offset as u64)
            .ok_or(CudaError::SizeOverflow("device destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::H2d),
            bytes,
            || {
                self.inner.context.driver.copy_host_to_device(
                    destination_pointer,
                    source_pointer,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        source.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&destination.allocation)),
            Resource::Host(Rc::clone(&source.allocation)),
        ]);
        Ok(())
    }

    /// Copies one typed device buffer from a byte range of shared pinned staging. The source may
    /// already have other reads in flight; mutable access stays blocked until they complete.
    pub fn copy_from_host_bytes_async<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, u8>,
        source_offset: usize,
        destination: &DeviceBuffer<'ctx, T>,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let source_end = source_offset.checked_add(destination.byte_len());
        if source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "pinned source byte range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        let source_pointer = (source.allocation.allocation.pointer.get() as usize)
            .checked_add(source_offset)
            .ok_or(CudaError::SizeOverflow("pinned source pointer"))?
            as *mut std::ffi::c_void;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::H2d),
            destination.byte_len(),
            || {
                self.inner.context.driver.copy_host_to_device(
                    destination.raw_address(),
                    source_pointer,
                    destination.byte_len(),
                    self.inner.handle.get(),
                )
            },
        )?;
        source.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&destination.allocation)),
            Resource::Host(Rc::clone(&source.allocation)),
        ]);
        Ok(())
    }

    /// Uploads a nonempty host slice `source` into `destination` starting at element offset
    /// `destination_offset`. Works for both pageable and host-resident slices without intermediate
    /// staging allocations; CUDA stages pageable H2D synchronously before returning.
    pub fn copy_from_host_slice_at_async<T: Element>(
        &self,
        source: &[T],
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let len = source.len();
        let destination_end = destination_offset.checked_add(len);
        if len == 0 || destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "device destination slice range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let width = std::mem::size_of::<T>();
        let bytes = len
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("host slice copy"))?;
        let destination_byte_offset = destination_offset
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("device destination slice offset"))?;
        let destination_pointer = destination
            .raw_address()
            .checked_add(destination_byte_offset as u64)
            .ok_or(CudaError::SizeOverflow("device destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::H2d),
            bytes,
            || {
                self.inner.context.driver.copy_host_to_device(
                    destination_pointer,
                    source.as_ptr() as *mut std::ffi::c_void,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner
            .submit([Resource::Device(Rc::clone(&destination.allocation))]);
        Ok(())
    }

    pub fn copy_to_host<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        destination: &PinnedBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy_to_host_async(source, destination)?;
        self.record_event()?.synchronize()
    }

    pub fn copy_to_host_async<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        destination: &PinnedBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy(destination, source, false)
    }

    pub fn copy_to_host_range<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        destination: &PinnedBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy_to_host_range_len(source, source_offset, destination, destination.len)
    }

    pub fn copy_to_host_range_len<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        destination: &PinnedBuffer<'ctx, T>,
        len: usize,
    ) -> Result<()> {
        self.copy_to_host_range_len_async(source, source_offset, destination, len)?;
        self.record_event()?.synchronize()
    }

    /// Enqueues a device-to-host slice copy on this stream without waiting for
    /// completion. The caller must synchronize the stream (or an event recorded
    /// after this call) before reading `destination`.
    pub fn copy_to_host_range_len_async<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        destination: &PinnedBuffer<'ctx, T>,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let source_end = source_offset.checked_add(len);
        if len == 0 || len > destination.len || source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "device source range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        if destination.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        let source_pointer = source
            .raw_address()
            .checked_add((source_offset * std::mem::size_of::<T>()) as u64)
            .ok_or(CudaError::SizeOverflow("device source pointer"))?;
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CudaError::SizeOverflow("device download"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::D2h),
            bytes,
            || {
                self.inner.context.driver.copy_device_to_host(
                    destination.allocation.allocation.pointer.get() as *mut std::ffi::c_void,
                    source_pointer,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        destination.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&source.allocation)),
            Resource::Host(Rc::clone(&destination.allocation)),
        ]);
        Ok(())
    }

    /// Enqueues a device-to-host copy of `destination.len()` elements starting at `source_offset`
    /// in `source` into a host slice `destination`. The caller must keep `destination` pinned in
    /// place and synchronize the stream before reading or releasing it.
    pub fn copy_to_host_slice_async<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        destination: &mut [T],
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let len = destination.len();
        let source_end = source_offset.checked_add(len);
        if len == 0 || source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "device source slice range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        let width = std::mem::size_of::<T>();
        let bytes = len
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("device slice download"))?;
        let source_byte_offset = source_offset
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("device source slice offset"))?;
        let source_pointer = source
            .raw_address()
            .checked_add(source_byte_offset as u64)
            .ok_or(CudaError::SizeOverflow("device source pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::D2h),
            bytes,
            || {
                self.inner.context.driver.copy_device_to_host(
                    destination.as_mut_ptr() as *mut std::ffi::c_void,
                    source_pointer,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner
            .submit([Resource::Device(Rc::clone(&source.allocation))]);
        Ok(())
    }

    fn copy<T: Element>(
        &self,
        host: &PinnedBuffer<'ctx, T>,
        device: &DeviceBuffer<'ctx, T>,
        to_device: bool,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        if host.len != device.len {
            return Err(CudaError::InvalidLength {
                what: "copy",
                expected: device.len,
                actual: host.len,
            });
        }
        if host.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        let host_pointer = host.allocation.allocation.pointer.get() as *mut std::ffi::c_void;
        let device_pointer = device.raw_address();
        if to_device {
            self.inner.profile_dispatch(
                || Dispatch::Copy(CopyKind::H2d),
                device.byte_len(),
                || {
                    self.inner.context.driver.copy_host_to_device(
                        device_pointer,
                        host_pointer,
                        device.byte_len(),
                        self.inner.handle.get(),
                    )
                },
            )?;
        } else {
            self.inner.profile_dispatch(
                || Dispatch::Copy(CopyKind::D2h),
                device.byte_len(),
                || {
                    self.inner.context.driver.copy_device_to_host(
                        host_pointer,
                        device_pointer,
                        device.byte_len(),
                        self.inner.handle.get(),
                    )
                },
            )?;
        }
        host.allocation.submit();
        self.inner.submit([
            Resource::Device(Rc::clone(&device.allocation)),
            Resource::Host(Rc::clone(&host.allocation)),
        ]);
        Ok(())
    }

    pub fn copy_device_range<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let source_end = source_offset.checked_add(len);
        let destination_end = destination_offset.checked_add(len);
        if len == 0 || source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "device source range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        if destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "device destination range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CudaError::SizeOverflow("device copy"))?;
        let source_pointer = source
            .raw_address()
            .checked_add((source_offset * std::mem::size_of::<T>()) as u64)
            .ok_or(CudaError::SizeOverflow("device source pointer"))?;
        let destination_pointer = destination
            .raw_address()
            .checked_add((destination_offset * std::mem::size_of::<T>()) as u64)
            .ok_or(CudaError::SizeOverflow("device destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::D2d),
            bytes,
            || {
                self.inner.context.driver.copy_device_to_device(
                    destination_pointer,
                    source_pointer,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner.submit([
            Resource::Device(Rc::clone(&source.allocation)),
            Resource::Device(Rc::clone(&destination.allocation)),
        ]);
        Ok(())
    }

    /// Copies a byte range between typed allocations on this stream's device.
    /// Both offsets and the length are in bytes, including for BF16 and FP32.
    pub fn copy_device_bytes<S: Element, D: Element>(
        &self,
        source: &DeviceBuffer<'ctx, S>,
        source_offset: usize,
        destination: &DeviceBuffer<'ctx, D>,
        destination_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if !Rc::ptr_eq(&self.inner.context, &source.allocation.context)
            || !Rc::ptr_eq(&self.inner.context, &destination.allocation.context)
        {
            return Err(CudaError::InvalidLaunch(
                "device byte copy crosses contexts",
            ));
        }
        let address = |base: u64, capacity: usize, offset: usize| {
            let end = offset.checked_add(bytes);
            if bytes == 0 || end.is_none_or(|end| end > capacity) {
                return Err(CudaError::InvalidLength {
                    what: "device byte range",
                    expected: capacity,
                    actual: end.unwrap_or(usize::MAX),
                });
            }
            base.checked_add(offset as u64)
                .ok_or(CudaError::SizeOverflow("device byte pointer"))
        };
        let src = address(source.raw_address(), source.byte_len(), source_offset)?;
        let dst = address(
            destination.raw_address(),
            destination.byte_len(),
            destination_offset,
        )?;
        if Rc::ptr_eq(&source.allocation, &destination.allocation)
            && src.abs_diff(dst) < bytes as u64
        {
            return Err(CudaError::InvalidLaunch("overlapping device byte copy"));
        }
        self.inner.context.make_current()?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::D2d),
            bytes,
            || {
                self.inner.context.driver.copy_device_to_device(
                    dst,
                    src,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner.submit([
            Resource::Device(Rc::clone(&source.allocation)),
            Resource::Device(Rc::clone(&destination.allocation)),
        ]);
        Ok(())
    }

    /// `cuMemcpyPeerAsync` of one contiguous range from a peer context's
    /// buffer into this stream's context's buffer, ordered on this stream.
    /// Peer access must already be enabled between the two contexts
    /// ([`Context::enable_peer_access`]); this copy does not enable it.
    /// Bytes move device-to-device: identical contents, no host staging.
    pub fn copy_peer_range<T: Element>(
        &self,
        source: &DeviceBuffer<'_, T>,
        source_context: &Context,
        source_offset: usize,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let source_end = source_offset.checked_add(len);
        let destination_end = destination_offset.checked_add(len);
        if len == 0 || source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "peer source range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        if destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "peer destination range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let width = std::mem::size_of::<T>();
        let bytes = len
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow("peer copy"))?;
        let source_pointer = source
            .raw_address()
            .checked_add((source_offset * width) as u64)
            .ok_or(CudaError::SizeOverflow("peer source pointer"))?;
        let destination_pointer = destination
            .raw_address()
            .checked_add((destination_offset * width) as u64)
            .ok_or(CudaError::SizeOverflow("peer destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::Peer),
            bytes,
            || {
                self.inner.context.driver.copy_peer(
                    destination_pointer,
                    self.inner.context.handle.get(),
                    source_pointer,
                    source_context.inner.handle.get(),
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner.submit([
            Resource::Device(Rc::clone(&source.allocation)),
            Resource::Device(Rc::clone(&destination.allocation)),
        ]);
        Ok(())
    }

    /// The caller owns the source allocation and context until this copy
    /// completes, and must order later source writes after it. Only the
    /// destination allocation is retained by this stream.
    pub(crate) fn copy_peer_raw<T: Element>(
        &self,
        source: u64,
        source_context: usize,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let destination_end = destination_offset.checked_add(len);
        if len == 0 || destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "peer destination range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CudaError::SizeOverflow("peer copy"))?;
        let destination_pointer = destination
            .raw_address()
            .checked_add((destination_offset * std::mem::size_of::<T>()) as u64)
            .ok_or(CudaError::SizeOverflow("peer destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::Peer),
            bytes,
            || {
                self.inner.context.driver.copy_peer(
                    destination_pointer,
                    self.inner.context.handle.get(),
                    source,
                    source_context as ffi::ContextHandle,
                    bytes,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner
            .submit([Resource::Device(Rc::clone(&destination.allocation))]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_device_strided<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        source_offset: usize,
        source_pitch: usize,
        destination: &DeviceBuffer<'ctx, T>,
        destination_offset: usize,
        destination_pitch: usize,
        row_len: usize,
        rows: usize,
    ) -> Result<()> {
        self.inner.context.make_current()?;
        let end = |offset: usize, pitch: usize| {
            if rows == 0 || row_len == 0 || pitch < row_len {
                return None;
            }
            (rows - 1)
                .checked_mul(pitch)
                .and_then(|span| offset.checked_add(span))
                .and_then(|start| start.checked_add(row_len))
        };
        let source_end = end(source_offset, source_pitch);
        let destination_end = end(destination_offset, destination_pitch);
        if source_end.is_none_or(|end| end > source.len) {
            return Err(CudaError::InvalidLength {
                what: "strided device source range",
                expected: source.len,
                actual: source_end.unwrap_or(usize::MAX),
            });
        }
        if destination_end.is_none_or(|end| end > destination.len) {
            return Err(CudaError::InvalidLength {
                what: "strided device destination range",
                expected: destination.len,
                actual: destination_end.unwrap_or(usize::MAX),
            });
        }
        let width = std::mem::size_of::<T>();
        let source_pointer = source
            .raw_address()
            .checked_add((source_offset * width) as u64)
            .ok_or(CudaError::SizeOverflow("device source pointer"))?;
        let destination_pointer = destination
            .raw_address()
            .checked_add((destination_offset * width) as u64)
            .ok_or(CudaError::SizeOverflow("device destination pointer"))?;
        self.inner.profile_dispatch(
            || Dispatch::Copy(CopyKind::D2dStrided),
            row_len * width * rows,
            || {
                self.inner.context.driver.copy_device_to_device_2d(
                    destination_pointer,
                    destination_pitch * width,
                    source_pointer,
                    source_pitch * width,
                    row_len * width,
                    rows,
                    self.inner.handle.get(),
                )
            },
        )?;
        self.inner.submit([
            Resource::Device(Rc::clone(&source.allocation)),
            Resource::Device(Rc::clone(&destination.allocation)),
        ]);
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    pub fn close(self) -> Result<()> {
        self.inner.close()
    }

    /// Starts capturing work enqueued on this stream into a graph. Captured work does not
    /// execute, and neither synchronization nor allocation is legal until [`Self::end_capture`].
    pub fn begin_capture(&self, mode: CaptureMode) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_begin_capture(self.inner.handle.get(), mode as i32)?;
        if !self.inner.capturing.replace(true) {
            let active = &self.inner.context.active_captures;
            active.set(active.get() + 1);
        }
        Ok(())
    }

    /// Ends the capture and returns its graph. Always call this after a successful
    /// [`Self::begin_capture`], even when an enqueue in between failed, so the stream
    /// leaves capture mode.
    pub fn end_capture(&self) -> Result<Graph<'ctx>> {
        self.inner.context.make_current()?;
        match self
            .inner
            .context
            .driver
            .stream_end_capture(self.inner.handle.get())
        {
            Ok(handle) => {
                self.inner.clear_capture();
                Ok(Graph {
                    context: Rc::clone(&self.inner.context),
                    driver: Rc::clone(&self.inner.context.driver),
                    handle: Cell::new(handle),
                    brand: PhantomData,
                })
            }
            Err(error) => {
                // cuStreamEndCapture ends an invalidated capture, while an invalid-handle /
                // driver error can leave capture active; query the stream before clearing.
                self.inner.clear_capture_if_stopped();
                Err(error)
            }
        }
    }

    pub fn capture_status(&self) -> Result<CaptureStatus> {
        self.inner.context.make_current()?;
        Ok(
            match self
                .inner
                .context
                .driver
                .stream_is_capturing(self.inner.handle.get())?
            {
                1 => CaptureStatus::Active,
                2 => CaptureStatus::Invalidated,
                _ => CaptureStatus::None,
            },
        )
    }

    /// Launches an instantiated graph. Referenced buffers stay the caller's
    /// responsibility (see [`Graph`]): nothing is submitted to the stream's fences.
    pub fn launch_graph(&self, exec: &GraphExec<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner.profile_dispatch(
            || Dispatch::Graph,
            0,
            || {
                self.inner
                    .context
                    .driver
                    .graph_launch(exec.handle.get(), self.inner.handle.get())
            },
        )
    }
}

enum LaunchValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl LaunchValue {
    fn as_mut_pointer(&mut self) -> *mut std::ffi::c_void {
        match self {
            Self::U32(value) => value as *mut u32 as *mut std::ffi::c_void,
            Self::I32(value) => value as *mut i32 as *mut std::ffi::c_void,
            Self::U64(value) => value as *mut u64 as *mut std::ffi::c_void,
            Self::I64(value) => value as *mut i64 as *mut std::ffi::c_void,
            Self::F32(value) => value as *mut f32 as *mut std::ffi::c_void,
            Self::F64(value) => value as *mut f64 as *mut std::ffi::c_void,
        }
    }
}
