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

pub use blas::{Blas, CUBLASLT_COMPUTE_MODE, CublasLtAlgoEntry, CublasLtLoadReport, CublasLtTuning};

#[cfg(test)]
mod tests;

use ffi::Driver;

pub type Result<T> = std::result::Result<T, CudaError>;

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
    sm_count: u32,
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
        let sm_count = driver
            .device_attribute(device, ffi::DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
            .max(1) as u32;
        let handle = driver.context_create(device)?;
        let id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        note_current_context(id, handle);
        Ok(Self {
            inner: Rc::new(ContextInner {
                driver,
                id,
                handle: Cell::new(handle),
                active_captures: Cell::new(0),
            }),
            info: DeviceInfo {
                ordinal,
                compute_capability_major,
                compute_capability_minor,
            },
            sm_count,
        })
    }

    pub fn make_current(&self) -> Result<()> {
        self.inner.make_current()
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.inner.active_captures.get() != 0
    }

    pub fn device_info(&self) -> DeviceInfo {
        self.info
    }

    /// Cached live `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` (`>= 1`) queried once at
    /// context initialization (e.g. `70`/`74` CMP 170HX, `80` RTX 3080 Ti, `108` stock A100,
    /// `122`/`126` unlocked A100 80GB).
    pub fn sm_count(&self) -> u32 {
        self.sm_count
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
            inner: EventInner {
                context: Rc::clone(&self.inner),
                handle: Cell::new(handle),
                stream: Weak::new(),
            },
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
                pointer: Cell::new(pointer),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    pub fn allocate_pinned<T: Element>(&self, len: usize) -> Result<PinnedBuffer<'_, T>> {
        allocate_pinned(&self.inner, len)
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
            handle,
            brand: PhantomData,
        })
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

fn allocate_pinned<'ctx, T: Element>(
    context: &Rc<ContextInner>,
    len: usize,
) -> Result<PinnedBuffer<'ctx, T>> {
    context.make_current()?;
    let bytes = byte_len::<T>(len)?;
    let pointer = context.driver.memory_allocate_host(bytes)?;
    ffi::zero_host(pointer, bytes);
    Ok(PinnedBuffer {
        allocation: Rc::new(HostAllocation {
            allocation: Allocation {
                context: Rc::clone(context),
                pointer: Cell::new(pointer as ffi::DevicePointer),
            },
            in_flight: Cell::new(0),
        }),
        len,
        brand: PhantomData,
        element: PhantomData,
    })
}

/// Checks that a buffer of `len` elements holds the `needed` ones.
pub(crate) fn check_len(what: &'static str, len: usize, needed: usize) -> Result<()> {
    if len < needed {
        return Err(CudaError::InvalidLength {
            what,
            expected: needed,
            actual: len,
        });
    }
    Ok(())
}

/// Checks that a buffer of `len` elements holds a `rows` x `cols` matrix.
pub(crate) fn check_matrix(what: &'static str, len: usize, rows: u32, cols: u32) -> Result<()> {
    let needed = (rows as usize)
        .checked_mul(cols as usize)
        .ok_or(CudaError::SizeOverflow(what))?;
    check_len(what, len, needed)
}

/// Checks that `offset..offset + len` is a nonempty range of a buffer with `capacity` elements.
pub(crate) fn check_range(
    what: &'static str,
    offset: usize,
    len: usize,
    capacity: usize,
) -> Result<()> {
    let end = offset.checked_add(len);
    if len == 0 || end.is_none_or(|end| end > capacity) {
        return Err(CudaError::InvalidLength {
            what,
            expected: capacity,
            actual: end.unwrap_or(usize::MAX),
        });
    }
    Ok(())
}

struct Allocation {
    context: Rc<ContextInner>,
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
        self.context.driver.memory_free(pointer)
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
            .context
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

    /// Address of element `index`, which the caller has checked against the length.
    fn address_at(&self, index: usize) -> u64 {
        self.address + (index * size_of::<T>()) as u64
    }

    fn resource(&self) -> Resource {
        Resource::Device(Rc::clone(&self.allocation))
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
        Ok(Self {
            address: self.address_at(first),
            len,
            ..self.share()
        })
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
        Ok(KernelArg {
            value: KernelArgValue::Device {
                pointer: self.address_at(index),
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
}

pub struct PinnedBuffer<'ctx, T: Element> {
    allocation: Rc<HostAllocation>,
    len: usize,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
    element: PhantomData<T>,
}

impl<'ctx, T: Element> PinnedBuffer<'ctx, T> {
    /// Address of element `index`, which the caller has checked against the length.
    fn pointer_at(&self, index: usize) -> *mut std::ffi::c_void {
        let base = self.allocation.allocation.pointer.get();
        (base + (index * size_of::<T>()) as u64) as *mut std::ffi::c_void
    }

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
}

pub struct Module<'ctx> {
    context: Rc<ContextInner>,
    handle: ffi::ModuleHandle,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Module<'ctx> {
    pub fn get_function(&self, name: &str) -> Result<Function<'ctx>> {
        self.context.make_current()?;
        let c_name = CString::new(name).map_err(|_| CudaError::InteriorNul("function name"))?;
        let handle = self
            .context
            .driver
            .module_get_function(self.handle, &c_name)?;
        Ok(Function {
            driver: Rc::clone(&self.context.driver),
            handle,
            brand: PhantomData,
        })
    }
}

/// Modules are never unloaded, so a function stays valid for its context's lifetime and can be
/// resolved once and kept.
pub struct Function<'ctx> {
    driver: Rc<Driver>,
    handle: ffi::FunctionHandle,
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
}

/// Capture state of a stream (`CUstreamCaptureStatus`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureStatus {
    None,
    Active,
    Invalidated,
}

/// A captured graph template. Buffers referenced by captured work are not tracked by the
/// graph: callers must keep them alive until every [`GraphExec`] made from it is destroyed
/// and a stream fence has passed its last launch. The executor's graphs only reference
/// buffers the executor itself owns for its whole lifetime.
pub struct Graph<'ctx> {
    context: Rc<ContextInner>,
    handle: Cell<ffi::GraphHandle>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Graph<'ctx> {
    pub fn instantiate(&self) -> Result<GraphExec<'ctx>> {
        self.context.make_current()?;
        let handle = self.context.driver.graph_instantiate(self.handle.get())?;
        Ok(GraphExec {
            context: Rc::clone(&self.context),
            handle: Cell::new(handle),
            brand: PhantomData,
        })
    }
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            let handle = self.handle.replace(std::ptr::null_mut());
            if !handle.is_null() {
                let _ = self.context.driver.graph_destroy(handle);
            }
        }
    }
}

/// An instantiated graph, launchable with [`Stream::launch_graph`].
pub struct GraphExec<'ctx> {
    context: Rc<ContextInner>,
    handle: Cell<ffi::GraphExecHandle>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            let handle = self.handle.replace(std::ptr::null_mut());
            if !handle.is_null() {
                let _ = self.context.driver.graph_exec_destroy(handle);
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
    handle: Cell<ffi::EventHandle>,
    /// The recording stream: it reclaims work up to this event, and a dropped event's handle
    /// goes back to its pool while it is open. A [`SyncEvent`] has none.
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
        self.context.driver.event_destroy(handle)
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
        let result = self
            .inner
            .context
            .driver
            .event_synchronize(self.inner.handle.get());
        if let Some(stream) = self.inner.stream.upgrade() {
            result?;
            stream.reclaim_through(self.id)
        } else {
            result
        }
    }

    pub fn elapsed_time(&self, later: &Event<'ctx>) -> Result<f32> {
        self.inner.make_current()?;
        self.inner
            .context
            .driver
            .event_elapsed_time(self.inner.handle.get(), later.inner.handle.get())
    }
}

/// Reusable non-timing CUDA event for cross-stream fork/join dependencies.
pub struct SyncEvent<'ctx> {
    inner: EventInner,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

#[cfg(test)]
impl SyncEvent<'_> {
    pub(crate) fn raw_handle(&self) -> usize {
        self.inner.handle.get() as usize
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
        allocate_pinned(&self.inner.context, len)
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

    /// Records a reusable non-timing event on this stream (`cuEventRecord`).
    pub fn record_sync_event(&self, event: &SyncEvent<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .event_record(event.inner.handle.get(), self.inner.handle.get())
    }

    /// Orders all subsequent work on this stream after `event` (`cuStreamWaitEvent`).
    pub fn wait_sync_event(&self, event: &SyncEvent<'ctx>) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_wait_event(self.inner.handle.get(), event.inner.handle.get())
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
        self.inner.context.driver.launch_kernel(
                    function.handle,
                    config,
                    self.inner.handle.get(),
                    &mut pointers,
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
        self.inner.submit([dest.resource()]);
        Ok(())
    }

    /// Keeps the buffers of a host copy alive, and the host side locked, until the copy completes.
    fn submit_host_copy<D: Element, H: Element>(
        &self,
        device: &DeviceBuffer<'ctx, D>,
        host: &PinnedBuffer<'ctx, H>,
    ) {
        host.allocation.submit();
        self.inner.submit([
            device.resource(),
            Resource::Host(Rc::clone(&host.allocation)),
        ]);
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
        check_range(
            "device destination range",
            destination_offset,
            source.len,
            destination.len,
        )?;
        if source.allocation.is_in_flight() {
            return Err(CudaError::HostInFlight);
        }
        self.inner.context.driver.copy_host_to_device(
            destination.address_at(destination_offset),
            source.pointer_at(0),
            source.byte_len(),
            self.inner.handle.get(),
        )?;
        self.submit_host_copy(destination, source);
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
        self.inner.context.driver.copy_host_to_device(
            destination.raw_address(),
            source.pointer_at(0),
            len * size_of::<T>(),
            self.inner.handle.get(),
        )?;
        self.submit_host_copy(destination, source);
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
        check_range(
            "pinned host source subrange",
            source_offset,
            len,
            source.len,
        )?;
        check_range(
            "device destination subrange",
            destination_offset,
            len,
            destination.len,
        )?;
        self.inner.context.driver.copy_host_to_device(
            destination.address_at(destination_offset),
            source.pointer_at(source_offset),
            len * size_of::<T>(),
            self.inner.handle.get(),
        )?;
        self.submit_host_copy(destination, source);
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
        check_range(
            "pinned source byte range",
            source_offset,
            destination.byte_len(),
            source.len,
        )?;
        self.inner.context.driver.copy_host_to_device(
            destination.raw_address(),
            source.pointer_at(source_offset),
            destination.byte_len(),
            self.inner.handle.get(),
        )?;
        self.submit_host_copy(destination, source);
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
        check_range(
            "device destination slice range",
            destination_offset,
            source.len(),
            destination.len,
        )?;
        self.inner.context.driver.copy_host_to_device(
            destination.address_at(destination_offset),
            source.as_ptr() as *mut std::ffi::c_void,
            size_of_val(source),
            self.inner.handle.get(),
        )?;
        self.inner.submit([destination.resource()]);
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
        self.inner.context.driver.copy_device_to_host(
            destination.pointer_at(0),
            source.address_at(source_offset),
            len * size_of::<T>(),
            self.inner.handle.get(),
        )?;
        self.submit_host_copy(source, destination);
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
        check_range(
            "device source slice range",
            source_offset,
            destination.len(),
            source.len,
        )?;
        self.inner.context.driver.copy_device_to_host(
            destination.as_mut_ptr() as *mut std::ffi::c_void,
            source.address_at(source_offset),
            size_of_val(destination),
            self.inner.handle.get(),
        )?;
        self.inner.submit([source.resource()]);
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
        let driver = &self.inner.context.driver;
        let (host_pointer, device_pointer) = (host.pointer_at(0), device.raw_address());
        let (bytes, stream) = (device.byte_len(), self.inner.handle.get());
        if to_device {
            driver.copy_host_to_device(device_pointer, host_pointer, bytes, stream)?;
        } else {
            driver.copy_device_to_host(host_pointer, device_pointer, bytes, stream)?;
        }
        self.submit_host_copy(device, host);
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
        check_range("device source range", source_offset, len, source.len)?;
        check_range(
            "device destination range",
            destination_offset,
            len,
            destination.len,
        )?;
        self.inner.context.driver.copy_device_to_device(
            destination.address_at(destination_offset),
            source.address_at(source_offset),
            len * size_of::<T>(),
            self.inner.handle.get(),
        )?;
        self.inner
            .submit([source.resource(), destination.resource()]);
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
        let width = size_of::<T>();
        self.inner.context.driver.copy_device_to_device_2d(
            destination.address_at(destination_offset),
            destination_pitch * width,
            source.address_at(source_offset),
            source_pitch * width,
            row_len * width,
            rows,
            self.inner.handle.get(),
        )?;
        self.inner
            .submit([source.resource(), destination.resource()]);
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    /// Starts capturing work enqueued on this stream into a graph. Captured work does not
    /// execute, and neither synchronization nor allocation is legal until [`Self::end_capture`].
    pub fn begin_capture(&self) -> Result<()> {
        self.inner.context.make_current()?;
        self.inner
            .context
            .driver
            .stream_begin_capture(self.inner.handle.get(), ffi::STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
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
        self.inner
                    .context
                    .driver
                    .graph_launch(exec.handle.get(), self.inner.handle.get())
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
