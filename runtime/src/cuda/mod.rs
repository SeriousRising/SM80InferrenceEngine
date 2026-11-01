use std::cell::Cell;
use std::collections::VecDeque;
use std::error::Error;
use std::ffi::CString;
use std::fmt;
use std::marker::PhantomData;
use std::rc::{Rc, Weak};

mod ffi;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

struct ContextInner {
    driver: Rc<Driver>,
    handle: Cell<ffi::ContextHandle>,
}

impl ContextInner {
    fn close(&self) -> Result<()> {
        let handle = self.handle.replace(std::ptr::null_mut());
        if handle.is_null() {
            return Ok(());
        }
        self.driver.context_destroy(handle)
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
        Self::with_driver(Driver::load()?, ordinal)
    }

    fn with_driver(driver: Rc<Driver>, ordinal: i32) -> Result<Self> {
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
        Ok(Self {
            inner: Rc::new(ContextInner {
                driver,
                handle: Cell::new(handle),
            }),
            info: DeviceInfo {
                ordinal,
                compute_capability_major,
                compute_capability_minor,
            },
        })
    }

    pub fn device_info(&self) -> DeviceInfo {
        self.info
    }

    pub fn stream(&self) -> Result<Stream<'_>> {
        let handle = self.inner.driver.stream_create()?;
        Ok(Stream {
            inner: Rc::new(StreamInner {
                context: Rc::clone(&self.inner),
                handle: Cell::new(handle),
                in_flight: std::cell::RefCell::new(VecDeque::new()),
                next_event: Cell::new(1),
            }),
            brand: PhantomData,
        })
    }

    pub fn allocate<T: Element>(&self, len: usize) -> Result<DeviceBuffer<'_, T>> {
        let bytes = byte_len::<T>(len)?;
        let pointer = self.inner.driver.memory_allocate(bytes)?;
        Ok(DeviceBuffer {
            allocation: Rc::new(Allocation {
                driver: Rc::clone(&self.inner.driver),
                pointer: Cell::new(pointer),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    pub fn allocate_pinned<T: Element>(&self, len: usize) -> Result<PinnedBuffer<'_, T>> {
        let bytes = byte_len::<T>(len)?;
        let pointer = self.inner.driver.memory_allocate_host(bytes)?;
        ffi::zero_host(pointer, bytes);
        Ok(PinnedBuffer {
            allocation: Rc::new(HostAllocation {
                allocation: Allocation {
                    driver: Rc::clone(&self.inner.driver),
                    pointer: Cell::new(pointer as ffi::DevicePointer),
                },
                in_flight: Cell::new(false),
            }),
            len,
            brand: PhantomData,
            element: PhantomData,
        })
    }

    pub fn load_module(&self, image: &[u8]) -> Result<Module<'_>> {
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
    driver: Rc<Driver>,
    pointer: Cell<ffi::DevicePointer>,
}

impl Allocation {
    fn release(&self) -> Result<()> {
        let pointer = self.pointer.replace(0);
        if pointer == 0 {
            return Ok(());
        }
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
    in_flight: Cell<bool>,
}

impl HostAllocation {
    fn release(&self) -> Result<()> {
        let pointer = self.allocation.pointer.replace(0);
        if pointer == 0 {
            return Ok(());
        }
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

    pub fn as_arg<'buffer>(&'buffer self) -> KernelArg<'ctx, 'buffer> {
        KernelArg {
            value: KernelArgValue::Device {
                pointer: self.allocation.pointer.get(),
                allocation: Rc::clone(&self.allocation),
            },
            brand: PhantomData,
            borrow: PhantomData,
        }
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

    pub fn as_slice(&self) -> Result<&[T]> {
        if self.allocation.in_flight.get() {
            return Err(CudaError::HostInFlight);
        }
        Ok(ffi::host_slice(
            self.allocation.allocation.pointer.get() as *const T,
            self.len,
        ))
    }

    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        if self.allocation.in_flight.get() {
            return Err(CudaError::HostInFlight);
        }
        Ok(ffi::host_slice_mut(
            self.allocation.allocation.pointer.get() as *mut T,
            self.len,
        ))
    }

    pub fn free(self) -> Result<()> {
        if !self.allocation.in_flight.get() && Rc::strong_count(&self.allocation) == 1 {
            self.allocation.release()?;
        }
        Ok(())
    }
}

pub struct Module<'ctx> {
    driver: Rc<Driver>,
    handle: ffi::ModuleHandle,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Module<'ctx> {
    pub fn get_function<'module>(&'module self, name: &str) -> Result<Function<'module, 'ctx>> {
        let name = CString::new(name).map_err(|_| CudaError::InteriorNul("function name"))?;
        let handle = self.driver.module_get_function(self.handle, &name)?;
        Ok(Function {
            handle,
            brand: PhantomData,
        })
    }
}

pub struct Function<'module, 'ctx> {
    handle: ffi::FunctionHandle,
    brand: PhantomData<&'module Module<'ctx>>,
}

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
    driver: Rc<Driver>,
    handle: Cell<ffi::EventHandle>,
}

impl EventInner {
    fn close(&self) -> Result<()> {
        let handle = self.handle.replace(std::ptr::null_mut());
        if handle.is_null() {
            return Ok(());
        }
        self.driver.event_destroy(handle)
    }
}

impl Drop for EventInner {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub struct Event<'ctx> {
    inner: Rc<EventInner>,
    stream: Weak<StreamInner>,
    id: u64,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Event<'ctx> {
    pub fn synchronize(&self) -> Result<()> {
        self.inner
            .driver
            .event_synchronize(self.inner.handle.get())?;
        if let Some(stream) = self.stream.upgrade() {
            stream.reclaim_through(self.id)?;
        }
        Ok(())
    }

    pub fn elapsed_time(&self, later: &Event<'ctx>) -> Result<f32> {
        self.inner
            .driver
            .event_elapsed_time(self.inner.handle.get(), later.inner.handle.get())
    }

    pub fn close(self) -> Result<()> {
        self.inner.close()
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
    in_flight: std::cell::RefCell<VecDeque<InFlight>>,
    next_event: Cell<u64>,
}

impl StreamInner {
    fn event<'ctx>(self: &Rc<Self>) -> Result<Event<'ctx>> {
        let handle = self.context.driver.event_create()?;
        let id = self.next_event.get();
        self.next_event.set(
            id.checked_add(1)
                .ok_or(CudaError::SizeOverflow("event ID"))?,
        );
        Ok(Event {
            inner: Rc::new(EventInner {
                driver: Rc::clone(&self.context.driver),
                handle: Cell::new(handle),
            }),
            stream: Rc::downgrade(self),
            id,
            brand: PhantomData,
        })
    }

    fn track(&self, event: &Event<'_>, resources: Vec<Resource>) {
        self.in_flight.borrow_mut().push_back(InFlight {
            id: event.id,
            event: Rc::clone(&event.inner),
            resources,
        });
    }

    fn record<'ctx>(self: &Rc<Self>, resources: Vec<Resource>) -> Result<Event<'ctx>> {
        let event = self.event()?;
        self.context
            .driver
            .event_record(event.inner.handle.get(), self.handle.get())?;
        self.track(&event, resources);
        Ok(event)
    }

    fn finish_submission(
        self: &Rc<Self>,
        event: &Event<'_>,
        resources: Vec<Resource>,
    ) -> Result<()> {
        self.track(event, resources);
        self.context
            .driver
            .event_record(event.inner.handle.get(), self.handle.get())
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
            for resource in work.resources {
                if let Err(error) = reclaim_resource(resource)
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            drop(work.event);
        }
        first_error.map_or(Ok(()), Err)
    }

    fn synchronize(&self) -> Result<()> {
        self.context.driver.stream_synchronize(self.handle.get())?;
        self.reclaim_through(u64::MAX)
    }

    fn close(&self) -> Result<()> {
        if self.handle.get().is_null() {
            return Ok(());
        }
        if let Err(error) = self.synchronize() {
            self.handle.replace(std::ptr::null_mut());
            for work in self.in_flight.borrow_mut().drain(..) {
                std::mem::forget(work);
            }
            // A failed synchronization may leave work running; retain the context indefinitely.
            std::mem::forget(Rc::clone(&self.context));
            return Err(error);
        }
        let handle = self.handle.replace(std::ptr::null_mut());
        self.context.driver.stream_destroy(handle)
    }
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn reclaim_resource(resource: Resource) -> Result<()> {
    match resource {
        Resource::Device(allocation) => {
            if Rc::strong_count(&allocation) == 1 {
                allocation.release()?;
            }
        }
        Resource::Host(allocation) => {
            allocation.in_flight.set(false);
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
    pub fn record_event(&self) -> Result<Event<'ctx>> {
        self.inner.record(Vec::new())
    }

    pub fn launch(
        &self,
        function: &Function<'_, 'ctx>,
        config: LaunchConfig,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<Event<'ctx>> {
        config.validate()?;
        let event = self.inner.event()?;
        let mut values = args
            .iter()
            .map(|argument| match &argument.value {
                KernelArgValue::Device { pointer, .. } => LaunchValue::U64(*pointer),
                KernelArgValue::U32(value) => LaunchValue::U32(*value),
                KernelArgValue::I32(value) => LaunchValue::I32(*value),
                KernelArgValue::U64(value) => LaunchValue::U64(*value),
                KernelArgValue::I64(value) => LaunchValue::I64(*value),
                KernelArgValue::F32(value) => LaunchValue::F32(*value),
                KernelArgValue::F64(value) => LaunchValue::F64(*value),
            })
            .collect::<Vec<_>>();
        let mut pointers = values
            .iter_mut()
            .map(|value| value.as_mut_pointer())
            .collect::<Vec<_>>();
        let resources = args
            .iter()
            .filter_map(|argument| match &argument.value {
                KernelArgValue::Device { allocation, .. } => {
                    Some(Resource::Device(Rc::clone(allocation)))
                }
                _ => None,
            })
            .collect();
        self.inner.context.driver.launch_kernel(
            function.handle,
            config,
            self.inner.handle.get(),
            &mut pointers,
        )?;
        self.inner.finish_submission(&event, resources)?;
        Ok(event)
    }

    pub fn copy_from_host<T: Element>(
        &self,
        source: &PinnedBuffer<'ctx, T>,
        destination: &DeviceBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy(source, destination, true)
    }

    pub fn copy_to_host<T: Element>(
        &self,
        source: &DeviceBuffer<'ctx, T>,
        destination: &PinnedBuffer<'ctx, T>,
    ) -> Result<()> {
        self.copy(destination, source, false)
    }

    fn copy<T: Element>(
        &self,
        host: &PinnedBuffer<'ctx, T>,
        device: &DeviceBuffer<'ctx, T>,
        to_device: bool,
    ) -> Result<()> {
        if host.len != device.len {
            return Err(CudaError::InvalidLength {
                what: "copy",
                expected: device.len,
                actual: host.len,
            });
        }
        if host.allocation.in_flight.get() {
            return Err(CudaError::HostInFlight);
        }
        let event = self.inner.event()?;
        let host_pointer = host.allocation.allocation.pointer.get() as *mut std::ffi::c_void;
        let device_pointer = device.allocation.pointer.get();
        if to_device {
            self.inner.context.driver.copy_host_to_device(
                device_pointer,
                host_pointer,
                device.byte_len(),
                self.inner.handle.get(),
            )?;
        } else {
            self.inner.context.driver.copy_device_to_host(
                host_pointer,
                device_pointer,
                device.byte_len(),
                self.inner.handle.get(),
            )?;
        }
        host.allocation.in_flight.set(true);
        let resources = vec![
            Resource::Device(Rc::clone(&device.allocation)),
            Resource::Host(Rc::clone(&host.allocation)),
        ];
        self.inner.finish_submission(&event, resources)?;
        event.synchronize()
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    pub fn close(self) -> Result<()> {
        self.inner.close()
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
