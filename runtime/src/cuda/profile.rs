//! Worker-local CUDA dispatch observations. The application owns all synchronization.
use super::{Context, CudaError, Driver, LaunchConfig, Result, StreamInner, ffi};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

pub(crate) mod coarse;

pub(crate) const DEFAULT_EVERY: NonZeroU32 = NonZeroU32::new(16).unwrap();
const MAX_CELLS: usize = 512;
const MAX_PAIRS: usize = 512;
const MAX_LOG_BYTES: usize = 128 * 1024 * 1024;

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
    static SCOPE: RefCell<Option<Rc<Scope>>> = const { RefCell::new(None) };
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Scope {
    pub response_id: Rc<str>,
    pub group_id: Option<Rc<str>>,
    pub slot: usize,
    pub rank: usize,
    pub phase: &'static str,
    pub round: Option<usize>,
    pub forward_index: Option<usize>,
    pub rows: Option<usize>,
    pub prefill_start: Option<usize>,
}

impl Scope {
    fn record(&self) -> Value {
        json!({"response_id":&*self.response_id,"group_id":self.group_id.as_deref(),
               "slot":self.slot,"phase":self.phase,"round":self.round,
               "forward_index":self.forward_index,"rows":self.rows,
               "prefill_start":self.prefill_start})
    }
}

pub(crate) struct ScopeGuard(Option<Rc<Scope>>);

pub(crate) fn enter(scope: Rc<Scope>) -> ScopeGuard {
    ScopeGuard(SCOPE.replace(Some(scope)))
}

pub(crate) fn is_active() -> bool {
    SESSION.with_borrow(|s| s.as_ref().is_some_and(|s| !s.stopped && s.every.is_some()))
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        SCOPE.replace(self.0.take());
    }
}

pub(crate) struct Session {
    writer: BufWriter<File>,
    path: PathBuf,
    bytes: usize,
    max_bytes: usize,
    stopped: bool,
    every: Option<NonZeroU32>,
    devices: [i32; 2],
}

impl Session {
    fn flag(every: Option<NonZeroU32>) -> &'static str {
        if every.is_some() { "--hy4-cuda-profile" } else { "--hy4-coarse-phases" }
    }

    pub(crate) fn prepare(
        path: &Path,
        every: impl Into<Option<NonZeroU32>>,
        instance: &str,
        contexts: [&Context; 2],
        packs: &[(&str, Option<&Value>)],
    ) -> std::result::Result<Self, String> {
        let every = every.into();
        let devices = contexts.map(|ctx| ctx.device_info().ordinal);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|err| format!("{} {}: {err}", Self::flag(every), path.display()))?;
        let mut session = Self {
            writer: BufWriter::new(file),
            path: path.to_owned(),
            bytes: 0,
            max_bytes: if every.is_some() { MAX_LOG_BYTES } else { 8 * 1024 * 1024 },
            stopped: false,
            every,
            devices,
        };
        let mut setup_probe_ns = [0; 2];
        for (rank, context) in contexts.into_iter().enumerate() {
            let start = Instant::now();
            let result = probe(context);
            setup_probe_ns[rank] = start.elapsed().as_nanos() as u64;
            if let Err(err) = result {
                let error = format!(
                    "{} rank {rank} device {}: {err}",
                    Self::flag(every), devices[rank]
                );
                session.emit(json!({"record":"unavailable","rank":rank,"device":devices[rank],"error":error}));
                return Err(error);
            }
        }
        let mut header = json!({"record":"header","instance_id":instance,
            "pid":std::process::id(),"devices":devices,"setup_probe_ns":setup_probe_ns,
            "max_log_bytes":session.max_bytes});
        if let Some(every) = every {
            header["schema"] = "hy4.cuda_profile.v1".into();
            header["every"] = every.get().into();
            header["max_cells_per_stream"] = MAX_CELLS.into();
            header["max_event_pairs_per_stream"] = MAX_PAIRS.into();
        } else {
            header["schema"] = "hy4.coarse_phases.v2".into();
            header["host_clock"] = coarse::clock_identity().map_err(|e| format!("{}: {e}", Self::flag(every)))?;
            header["max_pending_per_stream"] = coarse::MAX_PENDING.into();
        }
        for (field, identity) in packs {
            if let Some(identity) = identity {
                header[*field] = (*identity).clone();
            }
        }
        session.write(header)
            .map_err(|err| format!("{} {}: {err}", Self::flag(every), path.display()))?;
        Ok(session)
    }

    pub(crate) fn activate(mut self) -> std::result::Result<SessionGuard, String> {
        self.write(json!({"record":"ready"}))
            .map_err(|err| format!("{} {}: {err}", Self::flag(self.every), self.path.display()))?;
        SESSION.with_borrow_mut(|session| {
            if session.is_some() {
                return Err("CUDA profiling is already active on the worker".into());
            }
            *session = Some(self);
            Ok(SessionGuard(std::marker::PhantomData))
        })
    }

    fn write(&mut self, value: Value) -> std::io::Result<()> {
        let mut line = serde_json::to_vec(&value)?;
        if self.bytes + line.len() + 1 > self.max_bytes - 128 {
            line = br#"{"record":"stopped","reason":"log_byte_limit","coverage_incomplete":true}"#
                .to_vec();
            self.stopped = true;
        }
        line.push(b'\n');
        self.writer.write_all(&line)?;
        self.writer.flush()?;
        self.bytes += line.len();
        Ok(())
    }

    fn emit(&mut self, value: Value) {
        if !self.stopped
            && let Err(error) = self.write(value)
        {
            self.stopped = true;
            eprintln!(
                "{} {} stopped: {error}",
                Self::flag(self.every), self.path.display()
            );
        }
    }
}

pub(crate) struct SessionGuard(std::marker::PhantomData<Rc<()>>);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if let Some(mut session) = SESSION.take() {
            session.emit(json!({"record":"end"}));
        }
    }
}

struct Pair(ffi::EventHandle, ffi::EventHandle);

impl Pair {
    fn create(driver: &Driver) -> Result<Self> {
        let start = driver.event_create()?;
        match driver.event_create() {
            Ok(end) => Ok(Self(start, end)),
            Err(error) => {
                let _ = driver.event_destroy(start);
                Err(error)
            }
        }
    }

    fn destroy(self, driver: &Driver) -> Result<()> {
        let start = driver.event_destroy(self.0);
        let end = driver.event_destroy(self.1);
        start.and(end)
    }

    fn elapsed(&self, driver: &Driver) -> Result<f32> {
        let ms = driver.event_elapsed_time(self.0, self.1)?;
        if ms.is_finite() && ms >= 0.0 {
            Ok(ms)
        } else {
            Err(CudaError::InvalidLaunch("invalid CUDA event elapsed time"))
        }
    }
}

fn probe(context: &Context) -> Result<()> {
    let stream = context.stream()?;
    let driver = &context.inner.driver;
    let pair = Pair::create(driver)?;
    let result = (|| {
        driver.event_record(pair.0, stream.inner.handle.get())?;
        driver.event_record(pair.1, stream.inner.handle.get())?;
        stream.synchronize()?;
        pair.elapsed(driver)?;
        Ok(())
    })();
    let destroy = pair.destroy(driver);
    let close = stream.close();
    result.and(destroy).and(close)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum CopyKind {
    H2d,
    D2h,
    Peer,
    D2d,
    D2dStrided,
}

impl CopyKind {
    fn name(self) -> &'static str {
        match self {
            Self::H2d => "h2d",
            Self::D2h => "d2h",
            Self::Peer => "p2p",
            Self::D2d => "d2d",
            Self::D2dStrided => "d2d_strided",
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum Dispatch {
    Kernel(Rc<str>, usize, LaunchConfig),
    Blas(&'static str, [u32; 3], usize),
    Copy(CopyKind),
    Graph,
}

impl Dispatch {
    fn record(&self) -> Value {
        match self {
            Self::Kernel(name, function, launch) => json!({"class":"kernel","name":&**name,
                "function_id":function,
                "grid":launch.grid,"block":launch.block,"shared_memory_bytes":launch.shared_memory_bytes}),
            Self::Blas(name, mnk, batch) => {
                json!({"class":"cublaslt","name":name,"mnk":mnk,"batch":batch})
            }
            Self::Copy(kind) => json!({"class":"copy","name":kind.name()}),
            Self::Graph => json!({"class":"graph","name":"cuGraphLaunch"}),
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CellKey {
    scope: Option<Rc<Scope>>,
    dispatch: Dispatch,
}

#[derive(Default)]
struct Counts {
    eligible: u64,
    failed_dispatch: u64,
    unsupported: u64,
    bytes: u64,
    samples: u64,
    dropped_samples: u64,
    timed: u64,
    incomplete: u64,
    cuda_ms: f64,
    error: Option<String>,
}

impl Counts {
    fn failed_event(&mut self, error: CudaError) {
        self.incomplete += 1;
        self.error.get_or_insert_with(|| error.to_string());
    }

    fn record(&self, key: &CellKey) -> Value {
        json!({"scope":key.scope.as_ref().map(|s| s.record()),"dispatch":key.dispatch.record(),
               "eligible":self.eligible,"failed_dispatch":self.failed_dispatch,"unsupported":self.unsupported,
               "submitted_copy_bytes":matches!(key.dispatch, Dispatch::Copy(_)).then_some(self.bytes),
               "selected":self.samples,"timed":self.timed,"dropped_samples":self.dropped_samples,
               "incomplete":self.incomplete,"cuda_ms_sum":(self.timed != 0).then_some(self.cuda_ms),
               "event_error":self.error})
    }
}

#[derive(Default)]
struct Batch {
    cells: HashMap<CellKey, Counts>,
    pairs: Vec<(CellKey, Pair)>,
}

#[derive(Default)]
pub(super) struct Recorder {
    batches: VecDeque<(u64, Batch)>,
    coarse: VecDeque<(u64, coarse::Sample)>,
    active_cells: usize,
    active_pairs: usize,
    spare: Vec<Pair>,
    dropped_cells_dispatches: u64,
    scope_mismatches: u64,
    sequence: u64,
    timing_disabled: bool,
}

impl StreamInner {
    pub(super) fn profile_dispatch(
        &self,
        dispatch: impl FnOnce() -> Dispatch,
        bytes: usize,
        submit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let profile = SESSION.with_borrow(|s| {
            s.as_ref().filter(|s| !s.stopped).and_then(|s| {
                Some((
                    s.every?,
                    s.devices.iter().position(|&d| d == self.context.ordinal),
                ))
            })
        });
        let Some((every, rank)) = profile else {
            return submit();
        };
        let dispatch = dispatch();
        let mut scope = if dispatch == Dispatch::Copy(CopyKind::Peer) {
            None
        } else {
            SCOPE.with_borrow(Clone::clone)
        };
        let mut state = self.profile.borrow_mut();
        let recorder = state.get_or_insert_with(|| Box::new(Recorder::default()));
        if scope.as_ref().is_some_and(|s| Some(s.rank) != rank) {
            recorder.scope_mismatches += 1;
            scope = None;
        }
        let key = CellKey { scope, dispatch };
        let fence = self.next_event.get();
        if !recorder.batches.back().is_some_and(|(id, _)| *id == fence) {
            if recorder.active_cells == MAX_CELLS {
                recorder.dropped_cells_dispatches += 1;
                return submit();
            }
            recorder.batches.push_back((fence, Batch::default()));
        }
        let batch = &mut recorder.batches.back_mut().expect("dispatch batch").1;
        if !batch.cells.contains_key(&key) {
            if recorder.active_cells == MAX_CELLS {
                recorder.dropped_cells_dispatches += 1;
                return submit();
            }
            recorder.active_cells += 1;
        }
        let counts = batch.cells.entry(key.clone()).or_default();
        if self.context.active_captures.get() != 0 || key.dispatch == Dispatch::Graph {
            let result = submit();
            counts.unsupported += u64::from(result.is_ok());
            counts.failed_dispatch += u64::from(result.is_err());
            return result;
        }
        recorder.sequence = recorder.sequence.wrapping_add(1);
        // Mix the stream-local sequence to avoid sampling the same slot in a repeating layer.
        let mut sample = recorder.sequence.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        sample = (sample ^ (sample >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let selected = (sample >> 32).is_multiple_of(u64::from(every.get()));
        let driver = &self.context.driver;
        let stream = self.handle.get();
        let mut event_error = None;
        let mut dropped = false;
        let pair = if !selected {
            None
        } else if recorder.active_pairs == MAX_PAIRS || recorder.timing_disabled {
            dropped = true;
            None
        } else {
            let mut start = || {
                let pair = match recorder.spare.pop() {
                    Some(pair) => pair,
                    None => Pair::create(driver)?,
                };
                if let Err(error) = driver.event_record(pair.0, stream) {
                    let _ = pair.destroy(driver);
                    return Err(error);
                }
                Ok(pair)
            };
            match start() {
                Ok(pair) => Some(pair),
                Err(error) => {
                    event_error = Some(error);
                    recorder.timing_disabled = true;
                    None
                }
            }
        };
        let result = submit();
        if result.is_err() {
            counts.failed_dispatch += 1;
            if let Some(pair) = pair {
                let _ = pair.destroy(driver);
            }
            if let Some(error) = event_error {
                counts.error.get_or_insert_with(|| error.to_string());
            }
            return result;
        }
        counts.eligible += 1;
        counts.bytes += bytes as u64;
        counts.samples += u64::from(selected);
        counts.dropped_samples += u64::from(dropped);
        if let Some(error) = event_error {
            counts.failed_event(error);
        }
        if let Some(pair) = pair {
            match driver.event_record(pair.1, stream) {
                Ok(()) => {
                    batch.pairs.push((key, pair));
                    recorder.active_pairs += 1;
                }
                Err(error) => {
                    counts.failed_event(error);
                    recorder.timing_disabled = true;
                    let _ = pair.destroy(driver);
                }
            }
        }
        result
    }

    pub(super) fn profile_reclaim(&self, through: u64, result: &Result<()>) {
        let mut state = self.profile.borrow_mut();
        let Some(recorder) = state.as_mut() else {
            return;
        };
        while recorder.coarse.front().is_some_and(|(id, _)| *id <= through) {
            let (_, sample) = recorder.coarse.pop_front().expect("front exists");
            if let Some(pair) = sample.reclaim(self, result) {
                recorder.spare.push(pair);
            }
        }
        let driver = &self.context.driver;
        let mut cells = Vec::new();
        while recorder
            .batches
            .front()
            .is_some_and(|(id, _)| *id <= through)
        {
            let (id, mut batch) = recorder.batches.pop_front().expect("front exists");
            recorder.active_cells -= batch.cells.len();
            recorder.active_pairs -= batch.pairs.len();
            for (key, pair) in batch.pairs {
                let counts = batch.cells.get_mut(&key).expect("sample has a cell");
                if result.is_ok() {
                    match pair.elapsed(driver) {
                        Ok(ms) => {
                            counts.timed += 1;
                            counts.cuda_ms += f64::from(ms);
                        }
                        Err(error) => counts.failed_event(error),
                    }
                    recorder.spare.push(pair);
                } else {
                    counts.incomplete += 1;
                    if self.context.active_captures.get() == 0
                        && self.context.make_current().is_ok()
                    {
                        let _ = pair.destroy(driver);
                    }
                }
            }
            let observations: Vec<_> = batch
                .cells
                .iter()
                .map(|(key, counts)| counts.record(key))
                .collect();
            cells.push(json!({"fence":id,"observations":observations}));
        }
        let dropped = std::mem::take(&mut recorder.dropped_cells_dispatches);
        let mismatches = std::mem::take(&mut recorder.scope_mismatches);
        if cells.is_empty() && dropped == 0 && mismatches == 0 {
            return;
        }
        SESSION.with_borrow_mut(|session| {
            if let Some(s) = session.as_mut() {
                let rank = s.devices.iter().position(|&d| d == self.context.ordinal);
                s.emit(json!({"record":"fence","rank":rank,"device":self.context.ordinal,
                    "stream":self.handle.get() as usize,"through":(through != u64::MAX).then_some(through),
                    "boundary_error":result.as_ref().err().map(ToString::to_string),
                    "dropped_cell_dispatches":dropped,"scope_mismatches":mismatches,"batches":cells}));
            }
        });
    }

    pub(super) fn profile_close(&self) {
        let Some(recorder) = self.profile.borrow_mut().take() else {
            return;
        };
        if recorder.spare.is_empty() {
            return;
        }
        let result = self.context.make_current().and_then(|()| {
            let mut result = Ok(());
            for pair in recorder.spare {
                result = result.and(pair.destroy(&self.context.driver));
            }
            result
        });
        if let Err(error) = result {
            SESSION.with_borrow_mut(|session| {
                if let Some(s) = session.as_mut() {
                    s.emit(json!({"record":"cleanup_error","device":self.context.ordinal,"error":error.to_string()}));
                }
            });
        }
    }
}

#[cfg(test)]
#[path = "profile_tests.rs"]
mod tests;

#[cfg(test)]
mod is_active_tests {
    use super::*;
    use crate::cuda::ffi::mock;

    #[test]
    fn profile_is_active_defaults_false_and_tracks_kernel_profile_session() {
        assert!(!is_active());
        mock::reset();
        let a = Context::with_driver(mock::driver(), 0).unwrap();
        let b = Context::with_driver(mock::driver(), 1).unwrap();
        let path = std::env::temp_dir().join(format!(
            "hy4-cuda-profile-is-active-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        // Coarse phases (every = None) does NOT activate per-kernel profile bypass.
        {
            let _guard = Session::prepare(&path, None, "mock", [&a, &b], &[])
                .unwrap()
                .activate()
                .unwrap();
            assert!(!is_active());
        }
        let _ = std::fs::remove_file(&path);
        // Per-kernel profile (every = Some) activates is_active(), then clears on drop.
        {
            let _guard = Session::prepare(&path, NonZeroU32::new(1).unwrap(), "mock", [&a, &b], &[])
                .unwrap()
                .activate()
                .unwrap();
            assert!(is_active());
        }
        assert!(!is_active());
        let _ = std::fs::remove_file(&path);
    }
}
