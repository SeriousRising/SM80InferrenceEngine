//! Optional in-process libtorch backend for the Qwen DFlash2 draft model.
//! A dedicated thread owns libtorch's CUDA primary context. v16's two target
//! executors use private driver contexts and cache their active context in TLS.
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

const FEATURE_WIDTH: usize = 5 * 2560;
const DRAFT_COUNT: usize = 7;

#[repr(C)]
struct Span {
    slot: i64,
    position: i64,
    value: i64,
}

type ErrorPtr = *const c_char;
type Handle = *mut c_void;
type Open = unsafe extern "C" fn(*const c_char, c_int, i64, *mut Handle) -> ErrorPtr;
type Close = unsafe extern "C" fn(Handle);
type Append = unsafe extern "C" fn(Handle, *const Span, i64, *const u16, i64) -> ErrorPtr;
type Draft = unsafe extern "C" fn(Handle, *const Span, i64, *mut i32) -> ErrorPtr;
type Reset = unsafe extern "C" fn(Handle, i64) -> ErrorPtr;
type Fork = unsafe extern "C" fn(Handle, i64, i64) -> ErrorPtr;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, symbol: *const c_char) -> Handle;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: Handle) -> c_int;
}

fn diagnostic(ptr: ErrorPtr) -> Result<(), String> {
    if ptr.is_null() {
        return Ok(());
    }
    // The bridge and dynamic loader return thread-local, NUL-terminated messages.
    Err(unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned())
}

struct Library(NonNull<c_void>);

impl Library {
    fn open(path: &Path) -> Result<Self, String> {
        let name = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // RTLD_NOW resolves all dependencies before loading any GPU weights.
        NonNull::new(unsafe { dlopen(name.as_ptr(), 2) })
            .map(Self)
            .ok_or_else(|| {
                let error = diagnostic(unsafe { dlerror() }).err().unwrap_or_default();
                format!("failed to load DFlash2 bridge {}: {error}", path.display())
            })
    }

    /// F must be the matching C function pointer from runtime/dflash2/bridge.cpp.
    unsafe fn symbol<F: Copy>(&self, name: &CStr) -> Result<F, String> {
        let ptr = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!(
                "DFlash2 library missing {}",
                name.to_string_lossy()
            ));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

struct Native {
    _library: Library,
    model: NonNull<c_void>,
    close: Close,
    append: Append,
    draft: Draft,
    reset: Reset,
    fork: Fork,
}

impl Native {
    fn load(path: &Path, device: i32, slots: usize) -> Result<Self, String> {
        let library = Library::open(&path.with_file_name("libsm80_dflash2.so"))?;
        let checkpoint = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        let slot_count = i64::try_from(slots).map_err(|e| e.to_string())?;
        // Each signature mirrors the named C entry point. Resolve them all before allocating.
        unsafe {
            let open: Open = library.symbol(c"sm80_dflash2_open")?;
            let close = library.symbol(c"sm80_dflash2_close")?;
            let append = library.symbol(c"sm80_dflash2_append")?;
            let draft = library.symbol(c"sm80_dflash2_draft")?;
            let reset = library.symbol(c"sm80_dflash2_reset")?;
            let fork = library.symbol(c"sm80_dflash2_fork")?;
            let mut model = ptr::null_mut();
            diagnostic(open(checkpoint.as_ptr(), device, slot_count, &mut model))?;
            Ok(Self {
                _library: library,
                model: NonNull::new(model).ok_or("DFlash2 bridge returned an empty model")?,
                close,
                append,
                draft,
                reset,
                fork,
            })
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // The model is uniquely owned and its library stays loaded until after this call.
        unsafe { (self.close)(self.model.as_ptr()) }
    }
}

type Job = Box<dyn FnOnce(&mut Native) + Send>;

pub struct Dflash2 {
    jobs: Option<Sender<Job>>,
    worker: Option<JoinHandle<()>>,
}

impl Dflash2 {
    pub fn load(path: &Path, device: i32, slots: usize) -> Result<Self, String> {
        let path = path.to_owned();
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("qwen-dflash2".into())
            .spawn(move || {
                let mut native = match Native::load(&path, device, slots) {
                    Ok(native) => native,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_ok() {
                    for job in rx {
                        job(&mut native);
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let backend = Self {
            jobs: Some(tx),
            worker: Some(worker),
        };
        ready_rx.recv().map_err(|e| e.to_string())??;
        Ok(backend)
    }

    fn run<T: Send + 'static>(
        &mut self,
        work: impl FnOnce(&mut Native) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.jobs
            .as_ref()
            .ok_or("DFlash2 worker stopped")?
            .send(Box::new(move |model| {
                let _ = tx.send(work(model));
            }))
            .map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?
    }

    pub fn append(&mut self, rows: &[(usize, i64, &[u16])]) -> Result<(), String> {
        let mut spans = Vec::with_capacity(rows.len());
        let mut features = Vec::new();
        for &(slot, position, data) in rows {
            if data.is_empty() || data.len() % FEATURE_WIDTH != 0 {
                return Err("DFlash2 needs five BF16 features per token".into());
            }
            spans.push(Span {
                slot: slot as i64,
                position,
                value: (data.len() / FEATURE_WIDTH) as i64,
            });
            features.extend_from_slice(data);
        }
        self.run(move |m| {
            // spans and features remain live until the synchronous C call returns.
            diagnostic(unsafe {
                (m.append)(
                    m.model.as_ptr(),
                    spans.as_ptr(),
                    spans.len() as i64,
                    features.as_ptr(),
                    (features.len() / FEATURE_WIDTH) as i64,
                )
            })
        })
    }

    pub fn draft(&mut self, requests: &[(usize, i64, i64)]) -> Result<Vec<Vec<i32>>, String> {
        let spans: Vec<_> = requests
            .iter()
            .map(|&(slot, position, token)| Span {
                slot: slot as i64,
                position,
                value: token,
            })
            .collect();
        self.run(move |m| {
            let mut tokens = vec![0; spans.len() * DRAFT_COUNT];
            // The ABI writes exactly seven ids per validated request on success.
            diagnostic(unsafe {
                (m.draft)(
                    m.model.as_ptr(),
                    spans.as_ptr(),
                    spans.len() as i64,
                    tokens.as_mut_ptr(),
                )
            })?;
            Ok(tokens
                .chunks_exact(DRAFT_COUNT)
                .map(|ids| ids.to_vec())
                .collect())
        })
    }

    pub fn reset(&mut self, slot: usize) -> Result<(), String> {
        self.run(move |m| diagnostic(unsafe { (m.reset)(m.model.as_ptr(), slot as i64) }))
    }

    pub fn fork(&mut self, src: usize, dst: usize) -> Result<(), String> {
        self.run(move |m| diagnostic(unsafe { (m.fork)(m.model.as_ptr(), src as i64, dst as i64) }))
    }
}

impl Drop for Dflash2 {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
