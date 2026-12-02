//! Opt-in host-wall and authenticated source accounting during synchronous Hy4 startup.
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Default)]
struct Timing {
    calls: u64,
    first_ns: u64,
    last_ns: u64,
    wall_ns: u64,
}

#[derive(Default)]
struct Counts {
    timings: BTreeMap<(&'static str, &'static str), Timing>,
    files: BTreeMap<(&'static str, &'static str, PathBuf), (u64, u64)>,
    copies: BTreeMap<(&'static str, usize), u64>,
    repack: BTreeMap<&'static str, (u64, u64, u64)>,
}

#[derive(Clone)]
pub(crate) struct Observer(Arc<(Instant, Mutex<Counts>)>);

#[derive(Clone)]
struct Lane {
    observer: Observer,
    name: &'static str,
}

thread_local! {
    // Only the startup caller and its explicitly attached scheduler worker participate.
    static CURRENT: RefCell<Option<Lane>> = const { RefCell::new(None) };
}

pub(crate) struct Scope(Option<Lane>, PhantomData<Rc<()>>);

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}

impl Observer {
    pub(crate) fn enter(&self, name: &'static str) -> Scope {
        let previous = CURRENT.replace(Some(Lane {
            observer: self.clone(),
            name,
        }));
        Scope(previous, PhantomData)
    }
}

pub(crate) fn scope(name: &'static str) -> Option<Scope> {
    observer().map(|o| o.enter(name))
}

pub(crate) fn observer() -> Option<Observer> {
    CURRENT.with_borrow(|lane| lane.as_ref().map(|l| l.observer.clone()))
}

pub(crate) fn inherit_scope() -> impl FnOnce() -> Option<Scope> + Send {
    let lane = CURRENT.with_borrow(Clone::clone);
    move || lane.map(|l| l.observer.enter(l.name))
}

#[inline]
pub(crate) fn enabled() -> bool {
    CURRENT.with_borrow(Option::is_some)
}

fn record(f: impl FnOnce(&mut Counts, &'static str, Instant)) {
    CURRENT.with_borrow(|lane| {
        if let Some(lane) = lane {
            let (start, counts) = &*lane.observer.0;
            f(&mut counts.lock().unwrap(), lane.name, *start);
        }
    });
}

#[must_use]
pub(crate) struct Timer(&'static str, Option<Instant>);

#[inline]
pub(crate) fn span(stage: &'static str) -> Timer {
    Timer(stage, enabled().then(Instant::now))
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(begin) = self.1 {
            let end = Instant::now();
            record(|counts, lane, origin| {
                let t = counts.timings.entry((lane, self.0)).or_default();
                let start_ns = (begin - origin).as_nanos() as u64;
                if t.calls == 0 {
                    t.first_ns = start_ns;
                } else {
                    t.first_ns = t.first_ns.min(start_ns);
                }
                t.calls += 1;
                t.last_ns = t.last_ns.max((end - origin).as_nanos() as u64);
                t.wall_ns += (end - begin).as_nanos() as u64;
            });
        }
    }
}

#[inline]
pub(crate) fn timed<T>(stage: &'static str, run: impl FnOnce() -> T) -> T {
    let _time = span(stage);
    run()
}

/// Credit actual successful submissions. The synchronous API includes its existing fence.
#[inline]
pub(crate) fn h2d<T, E>(
    stage: &'static str,
    bytes: usize,
    submit: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if !enabled() {
        return submit();
    }
    let result = timed(stage, submit)?;
    record(|counts, lane, _| *counts.copies.entry((lane, bytes)).or_default() += 1);
    Ok(result)
}

/// Call after the source digest matches. An operation that rereads a range earns a new pass.
pub(crate) fn verified(pass: &'static str, source: &Path, bytes: u64) {
    record(|counts, lane, _| {
        let (ranges, size) = counts
            .files
            .entry((lane, pass, source.to_owned()))
            .or_default();
        *ranges += 1;
        *size += bytes;
    });
}

pub(crate) fn repack_submitted(codes: usize, scales: usize) {
    record(|counts, lane, _| {
        let (batches, code_bytes, scale_bytes) = counts.repack.entry(lane).or_default();
        *batches += 1;
        *code_bytes += codes as u64;
        *scale_bytes += scales as u64;
    });
}

pub(crate) struct Receipt {
    file: File,
    pub(crate) observer: Observer,
}

fn line(file: &mut File, row: &Value) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(row)?;
    bytes.push(b'\n');
    file.write_all(&bytes)
}

impl Receipt {
    pub(crate) fn create(path: &Path, identity: Value) -> Result<Self, String> {
        let start = Instant::now();
        let unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos() as u64;
        let mut file = File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        line(
            &mut file,
            &json!({
                "schema":"hy4-startup/v1", "event":"start", "pid":std::process::id(),
                "unix_ns":unix_ns,
                "identity":identity,
            }),
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            file,
            observer: Observer(Arc::new((start, Mutex::default()))),
        })
    }

    pub(crate) fn finish(mut self, outcome: &str, detail: Value) -> Result<(), String> {
        let (origin, counts) = &*self.observer.0;
        let elapsed_ns = origin.elapsed().as_nanos() as u64;
        let counts = counts.lock().unwrap();
        let timings: Vec<_> = counts
            .timings
            .iter()
            .map(|(&(scope, stage), t)| {
                json!({
                    "scope":scope,"stage":stage,"calls":t.calls,"host_wall_ns":t.wall_ns,
                    "first_start_ns":t.first_ns,"last_end_ns":t.last_ns,
                })
            })
            .collect();
        let files: Vec<_> = counts.files.iter().map(|((scope, pass, source), (ranges, bytes))| json!({
            "scope":scope,"pass":pass,"source":source,"ranges":ranges,"verified_bytes":bytes,
        })).collect();
        let copies: Vec<_> = counts.copies.iter().map(|(&(scope, bytes), &copies)| json!({
            "scope":scope,"bytes_per_copy":bytes,"copies":copies,"submitted_bytes":bytes as u64 * copies,
        })).collect();
        let repack: Vec<_> = counts.repack.iter().map(|(scope, (batches, codes, scales))| json!({
            "scope":scope,"batches":batches,"input_code_bytes":codes,"input_scale_bytes":scales,
        })).collect();
        let ready = |stage| {
            counts
                .timings
                .get(&("service", stage))
                .filter(|_| outcome == "listener_ready")
                .map(|t| t.last_ns)
        };
        line(&mut self.file, &json!({
            "schema":"hy4-startup/v1","event":"finish","outcome":outcome,"detail":detail,
            "elapsed_ns":elapsed_ns,"worker_ready_ns":ready("worker_start_through_ready_handshake"),
            "listener_ready_ns":ready("listener_bind_and_spawn"),"external_health_ns":null,
            "timings":timings,"verified_files":files,"pinned_h2d":copies,"moe_repack_submissions":repack,
            "timing_basis":"Host monotonic wall time. Parent stages include children. A repeated stage sums its calls; first/last delimit their envelope.",
            "observer_overhead":"Enabled instrumentation samples host clocks and locks in-process counters. It inserts no CUDA events or stream/device fences.",
            "file_basis":"Logical bytes with a matching SHA-256. Repeated passes count again. mmap may hit cache. QEP sources use the detached manifest digest recorded in identity.",
            "h2d_basis":"Successfully submitted explicit pinned copies grouped by size. Existing stream waits can include copies, kernels and earlier work.",
            "unmeasured_file_io":"Unauthenticated pack metadata, OS and driver/library file traffic, mmap faults and physical storage bytes. Join external cold-cache/health observations by process_epoch.",
            "physical_storage_read_bytes":null,"all_process_file_read_bytes":null,
            "h2d_device_ns":null,"repack_device_ns":null,"instrumentation_added_cuda_syncs":0,
        })).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;
