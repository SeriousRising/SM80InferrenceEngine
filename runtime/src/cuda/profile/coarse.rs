//! Coarse stream intervals and host boundaries for serialized Hy4 serving.
use super::{Pair, SCOPE, SESSION, Scope, StreamInner, Value, json};
use crate::cuda::{CudaError, Result, Stream};
use std::rc::Rc;

pub(super) const MAX_PENDING: usize = 32;

pub(crate) fn enabled() -> bool {
    SESSION.with_borrow(|s| s.as_ref().is_some_and(|s| s.every.is_none() && !s.stopped))
}

pub(crate) fn scope() -> Option<Rc<Scope>> {
    if !enabled() {
        return None;
    }
    SCOPE.with_borrow(Clone::clone)
}

pub(crate) fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the clock ID is valid and the writable timespec lives through the call.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) }, 0);
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub(super) fn clock_identity() -> std::io::Result<Value> {
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
    let boot = boot.trim();
    let time_namespace = std::fs::read_link("/proc/self/ns/time")?;
    let stat = std::fs::read_to_string("/proc/self/stat")?;
    let ticks = stat.rsplit_once(") ").and_then(|(_, tail)| tail.split_whitespace().nth(19))
        .ok_or_else(|| std::io::Error::other("missing process start time"))?;
    let mut resolution = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the clock ID is valid and the writable timespec lives through the call.
    if unsafe { libc::clock_getres(libc::CLOCK_MONOTONIC, &mut resolution) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(json!({"name":"CLOCK_MONOTONIC","boot_id":boot,"time_namespace":time_namespace,
        "resolution_ns":resolution.tv_sec as u64 * 1_000_000_000 + resolution.tv_nsec as u64,
        "process_epoch":format!("{boot}/{}/{ticks}", std::process::id())}))
}

pub(crate) fn token_handoff(worker_id: u64, tokens: &[i32], start_ns: u64, end_ns: u64) {
    emit(json!({"record":"token_handoff","worker_id":worker_id,"token_ids":tokens,
                "start_ns":start_ns,"end_ns":end_ns}));
}

fn emit(value: Value) {
    SESSION.with_borrow_mut(|session| {
        if let Some(s) = session.as_mut() {
            s.emit(value);
        }
    });
}

pub(crate) struct HostSpan {
    scope: Rc<Scope>,
    name: &'static str,
    start_ns: u64,
}

pub(crate) fn host(name: &'static str) -> Option<HostSpan> {
    host_for(scope(), name)
}

pub(crate) fn host_for(scope: Option<Rc<Scope>>, name: &'static str) -> Option<HostSpan> {
    let scope = scope?;
    Some(HostSpan {
        scope,
        name,
        start_ns: monotonic_ns(),
    })
}

impl Drop for HostSpan {
    fn drop(&mut self) {
        let end_ns = monotonic_ns();
        emit(
            json!({"record":"host_span","phase":self.name,"scope":self.scope.record(),
                    "start_ns":self.start_ns,"end_ns":end_ns}),
        );
    }
}

fn fault(scope: &Scope, name: &str, error: &CudaError) {
    emit(
        json!({"record":"phase_error","phase":name,"scope":scope.record(),"error":error.to_string()}),
    );
}

pub(crate) struct DeviceSpan {
    stream: Rc<StreamInner>,
    run: Option<Sample>,
}

pub(super) struct Sample {
    scope: Rc<Scope>,
    name: &'static str,
    index: Option<usize>,
    pair: Pair,
}

impl Sample {
    pub(super) fn reclaim(self, stream: &StreamInner, fence: &Result<()>) -> Option<Pair> {
        let driver = &stream.context.driver;
        let result = fence
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|()| self.pair.elapsed(driver));
        match result {
            Ok(ms) => {
                let device = stream.context.ordinal;
                let rank =
                    SESSION.with_borrow(|s| s.as_ref()?.devices.iter().position(|&d| d == device));
                emit(
                    json!({"record":"device_span","scope":self.scope.record(),"phase":self.name,
                    "index":self.index,"rank":rank,"device":device,"context":stream.context.id,
                    "stream":stream.handle.get() as usize,"cuda_ms":ms}),
                );
                Some(self.pair)
            }
            Err(error) => {
                self.fail(stream, &error);
                None
            }
        }
    }

    fn fail(self, stream: &StreamInner, error: &CudaError) {
        fault(&self.scope, self.name, error);
        if stream.context.active_captures.get() == 0 && stream.context.make_current().is_ok() {
            let _ = self.pair.destroy(&stream.context.driver);
        }
    }
}

pub(crate) fn device(
    stream: &Stream<'_>,
    name: &'static str,
    index: Option<usize>,
) -> Option<DeviceSpan> {
    device_for(stream, scope(), name, index)
}

pub(crate) fn device_for(
    stream: &Stream<'_>,
    scope: Option<Rc<Scope>>,
    name: &'static str,
    index: Option<usize>,
) -> Option<DeviceSpan> {
    let scope = scope?;
    let stream = &stream.inner;
    let driver = &stream.context.driver;
    let start = || {
        if stream.context.active_captures.get() != 0 {
            return Err(CudaError::InvalidLaunch(
                "coarse timing during CUDA graph capture",
            ));
        }
        stream.context.make_current()?;
        let mut profile = stream.profile.borrow_mut();
        let recorder = profile.get_or_insert_with(Default::default);
        if recorder.coarse.len() >= MAX_PENDING {
            return Err(CudaError::InvalidLaunch("coarse timing pending limit"));
        }
        let pair = match recorder.spare.pop() {
            Some(pair) => pair,
            None => Pair::create(driver)?,
        };
        if let Err(error) = driver.event_record(pair.0, stream.handle.get()) {
            let _ = pair.destroy(driver);
            return Err(error);
        }
        Ok(pair)
    };
    match start() {
        Ok(pair) => Some(DeviceSpan {
            stream: Rc::clone(stream),
            run: Some(Sample {
                scope,
                name,
                index,
                pair,
            }),
        }),
        Err(error) => {
            fault(&scope, name, &error);
            None
        }
    }
}

impl Drop for DeviceSpan {
    fn drop(&mut self) {
        let run = self.run.take().expect("coarse span owned by guard");
        let stream = &self.stream;
        let result = stream.context.make_current().and_then(|()| {
            stream
                .context
                .driver
                .event_record(run.pair.1, stream.handle.get())
        });
        if let Err(error) = result {
            run.fail(stream, &error);
            return;
        }
        let mut profile = stream.profile.borrow_mut();
        let recorder = profile.as_mut().expect("coarse span on an open stream");
        recorder.coarse.push_back((stream.next_event.get(), run));
    }
}
