//! Optional in-process libtorch backend for the Qwen DFlash2 draft model.
//! A dedicated thread owns libtorch's CUDA primary context. v16's two target
//! executors use private driver contexts and cache their active context in TLS.
use crate::executor::generate::BatchedRequest;
use crate::executor::{Dflash2TapMatrix, Dflash2TapSnapshot};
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
type AppendDevice = unsafe extern "C" fn(
    Handle,
    *const Span,
    i64,
    *const i64,
    *const Dflash2TapMatrix,
    i64,
) -> ErrorPtr;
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
    append_device: Option<AppendDevice>,
    device: i32,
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
            let append_device = library.symbol(c"sm80_dflash2_append_device_v1").ok();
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
                append_device,
                device,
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
    admitted: Vec<Option<BatchedRequest>>,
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
            admitted: vec![None; slots],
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

    /// Require the optional device ABI at startup when the operator selects it.
    pub(crate) fn require_device_handoff(&mut self) -> Result<(), String> {
        self.run(|m| {
            if m.device < 0 {
                return Err("DFlash2 device tap handoff requires a CUDA draft device".into());
            }
            m.append_device.ok_or(
                "DFlash2 bridge lacks sm80_dflash2_append_device_v1; rebuild with --device-taps",
            )?;
            Ok(())
        })
    }

    pub(crate) fn append_device(
        &mut self,
        rank0: Dflash2TapSnapshot,
        rank1: Dflash2TapSnapshot,
        entries: &[(BatchedRequest, i64, usize, usize)],
    ) -> Result<(), String> {
        if !rank0.matches(
            entries
                .iter()
                .map(|&(r, pos, rows, _)| (r.rank0, pos, rows)),
        ) || !rank1.matches(
            entries
                .iter()
                .map(|&(r, pos, rows, _)| (r.rank1, pos, rows)),
        ) {
            return Err(
                "DFlash2 tap snapshot does not match target requests, positions and rows".into(),
            );
        }
        let mut spans = Vec::with_capacity(entries.len());
        let mut physical = Vec::with_capacity(entries.len());
        for &(request, position, rows, committed) in entries {
            self.check_admitted(request)?;
            if committed == 0 || committed > rows {
                return Err("invalid DFlash2 committed prefix".into());
            }
            spans.push(Span {
                slot: request.rank0.slot_index() as i64,
                position,
                value: i64::try_from(committed).map_err(|e| e.to_string())?,
            });
            physical.push(i64::try_from(rows).map_err(|e| e.to_string())?);
        }
        self.run(move |m| {
            let append = m
                .append_device
                .ok_or("DFlash2 bridge lacks device tap handoff")?;
            rank0.with_matrix(|first| {
                rank1.with_matrix(|second| {
                    let matrices: Vec<_> = first.into_iter().chain(second).collect();
                    // Both leases are locked until the bridge drains its source reads on every exit.
                    diagnostic(unsafe {
                        append(
                            m.model.as_ptr(),
                            spans.as_ptr(),
                            spans.len() as i64,
                            physical.as_ptr(),
                            matrices.as_ptr(),
                            matrices.len() as i64,
                        )
                    })
                })
            })
        })
    }

    fn check_admitted(&self, request: BatchedRequest) -> Result<(), String> {
        if self.admitted.get(request.rank0.slot_index()) != Some(&Some(request)) {
            return Err("DFlash2 tap handoff references a released or reused slot".into());
        }
        Ok(())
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
        let binding = self.admitted.get_mut(slot).ok_or("invalid DFlash2 slot")?;
        *binding = None;
        self.run(move |m| diagnostic(unsafe { (m.reset)(m.model.as_ptr(), slot as i64) }))
    }

    pub fn fork(&mut self, src: usize, dst: usize) -> Result<(), String> {
        if src >= self.admitted.len() || dst >= self.admitted.len() {
            return Err("invalid DFlash2 slot".into());
        }
        self.run(move |m| {
            diagnostic(unsafe { (m.fork)(m.model.as_ptr(), src as i64, dst as i64) })
        })?;
        self.admitted[dst] = None;
        Ok(())
    }

    pub(crate) fn reset_request(&mut self, request: BatchedRequest) -> Result<(), String> {
        let slot = request.rank0.slot_index();
        self.reset(slot)?;
        self.admitted[slot] = Some(request);
        Ok(())
    }

    pub(crate) fn fork_request(
        &mut self,
        src: BatchedRequest,
        dst: BatchedRequest,
    ) -> Result<(), String> {
        self.check_admitted(src)?;
        let slot = dst.rank0.slot_index();
        self.fork(src.rank0.slot_index(), slot)?;
        self.admitted[slot] = Some(dst);
        Ok(())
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
