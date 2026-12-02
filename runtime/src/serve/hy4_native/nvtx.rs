//! NVTX thread ranges label CUDA submissions. Nsight owns their timestamps and correlates
//! submissions with device activity. The unprofiled scheduler specializes both traits to ().
use super::config::OrderedPrefill;
use super::trace::{group_id, response_id};
use crate::cuda::{DynamicLibrary, profile::{self, coarse}};
use crate::hy4_cache::Slot;
use serde_json::json;
use std::ffi::{CString, c_char, c_int, c_void};
use std::{fmt::Write, marker::PhantomData, rc::Rc};

type Push = unsafe extern "C" fn(*const c_char) -> c_int;
type Pop = unsafe extern "C" fn() -> c_int;

#[derive(Clone, Copy)]
pub(super) struct Nvtx {
    push: Push,
    pop: Pop,
}

impl Nvtx {
    pub fn load() -> Result<Self, String> {
        let library = DynamicLibrary::open("libnvToolsExt.so.1")
            .map_err(|e| format!("--hy4-nvtx requires libnvToolsExt.so.1: {e}"))?;
        let push = library
            .address(c"nvtxRangePushA")
            .ok_or("--hy4-nvtx: missing nvtxRangePushA")?;
        let pop = library
            .address(c"nvtxRangePop")
            .ok_or("--hy4-nvtx: missing nvtxRangePop")?;
        // SAFETY: these are the published C signatures of the two named NVTX exports.
        // DynamicLibrary retains its handle for the process lifetime.
        Ok(unsafe {
            Self {
                push: std::mem::transmute::<*mut c_void, Push>(push.as_ptr()),
                pop: std::mem::transmute::<*mut c_void, Pop>(pop.as_ptr()),
            }
        })
    }

    #[cfg(test)]
    pub fn recording(push: Push, pop: Pop) -> Self {
        Self { push, pop }
    }
}

pub(super) struct ThreadRange {
    pop: Pop,
    // Push/pop uses the calling thread's NVTX stack, including during unwinding.
    same_thread: PhantomData<Rc<()>>,
}

impl Drop for ThreadRange {
    fn drop(&mut self) {
        // SAFETY: enter pushed on this thread, and this guard cannot be sent elsewhere.
        unsafe {
            (self.pop)();
        }
    }
}

pub(super) trait RankRanges {
    const ENABLED: bool;
    type Guard;
    fn enter(&self, rank: usize) -> Self::Guard;
    fn host(&self, _name: &'static str) -> Option<coarse::HostSpan> {
        None
    }
    fn enter_prefill(&self, rank: usize, _rows: usize, _start: usize) -> Self::Guard {
        self.enter(rank)
    }
}

impl RankRanges for () {
    const ENABLED: bool = false;
    type Guard = ();
    #[inline(always)]
    fn enter(&self, _: usize) {}
}

pub(super) struct Labels {
    nvtx: Option<(Nvtx, [CString; 2])>,
    cuda: Option<[Rc<profile::Scope>; 2]>,
}

pub(super) struct RankGuard {
    _nvtx: Option<ThreadRange>,
    _cuda: Option<profile::ScopeGuard>,
}

impl Labels {
    fn enter_scope(&self, rank: usize, prefill: Option<(usize, usize)>) -> RankGuard {
        let nvtx = self.nvtx.as_ref().map(|(nvtx, ranks)| {
            // SAFETY: the label is NUL terminated and the function lives for the process.
            unsafe { (nvtx.push)(ranks[rank].as_ptr()) };
            ThreadRange {
                pop: nvtx.pop,
                same_thread: PhantomData,
            }
        });
        let cuda = self.cuda.as_ref().map(|scopes| {
            let scope = &scopes[rank];
            let scope = if let Some((rows, start)) = prefill {
                Rc::new(profile::Scope {
                    rows: Some(rows),
                    prefill_start: Some(start),
                    ..(**scope).clone()
                })
            } else {
                Rc::clone(scope)
            };
            profile::enter(scope)
        });
        RankGuard {
            _nvtx: nvtx,
            _cuda: cuda,
        }
    }
}

impl RankRanges for Labels {
    const ENABLED: bool = true;
    type Guard = RankGuard;

    fn enter(&self, rank: usize) -> RankGuard {
        self.enter_scope(rank, None)
    }

    fn host(&self, name: &'static str) -> Option<coarse::HostSpan> {
        coarse::host_for(self.cuda.as_ref().filter(|_| coarse::enabled()).map(|s| Rc::clone(&s[0])), name)
    }

    fn enter_prefill(&self, rank: usize, rows: usize, start: usize) -> RankGuard {
        self.enter_scope(rank, Some((rows, start)))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Prefill,
    FirstProposal,
    Verify { forward_index: usize, rows: usize },
    NextProposal,
}

pub(super) trait Profiling {
    type Work: RankRanges;
    fn nvtx_enabled(&self) -> bool {
        false
    }
    fn attach(&mut self, slot: Slot, worker_id: u64);
    fn work(&self, slot: Slot, phase: Phase, group: Option<u64>) -> Result<Self::Work, String>;
    fn advance(&mut self, slot: Slot);
    fn wall(&self, _slot: Slot, _name: &'static str) -> Option<coarse::HostSpan> {
        None
    }
}

impl Profiling for () {
    type Work = ();
    #[inline(always)]
    fn attach(&mut self, _: Slot, _: u64) {}
    #[inline(always)]
    fn work(&self, _: Slot, _: Phase, _: Option<u64>) -> Result<(), String> {
        Ok(())
    }
    #[inline(always)]
    fn advance(&mut self, _: Slot) {}
}

struct Request {
    slot: Slot,
    id: Rc<str>,
    round: usize,
}

pub(super) struct RequestRanges {
    nvtx: Option<Nvtx>,
    cuda: Option<profile::SessionGuard>,
    instance: String,
    devices: [i32; 2],
    ordered_prefill: OrderedPrefill,
    slots: Vec<Option<Request>>,
}

impl RequestRanges {
    pub fn new(
        nvtx: impl Into<Option<Nvtx>>,
        instance: String,
        devices: [i32; 2],
        slots: usize,
        ordered_prefill: OrderedPrefill,
    ) -> Self {
        Self {
            nvtx: nvtx.into(),
            cuda: None,
            instance,
            devices,
            ordered_prefill,
            slots: (0..slots).map(|_| None).collect(),
        }
    }

    pub fn with_cuda(mut self, cuda: Option<profile::SessionGuard>) -> Self {
        self.cuda = cuda;
        self
    }
}

impl Profiling for RequestRanges {
    type Work = Labels;
    fn nvtx_enabled(&self) -> bool {
        self.nvtx.is_some()
    }
    fn attach(&mut self, slot: Slot, worker_id: u64) {
        self.slots[slot.index()] = Some(Request {
            slot,
            id: response_id(&self.instance, worker_id).into(),
            round: 0,
        });
    }

    fn work(&self, slot: Slot, phase: Phase, group: Option<u64>) -> Result<Labels, String> {
        let request = self.slots[slot.index()]
            .as_ref()
            .filter(|req| req.slot == slot)
            .ok_or("profiled submission without an attached request generation")?;
        let (index, name) = match phase {
            Phase::Prefill => (None, "prefill"),
            Phase::FirstProposal if coarse::enabled() => (None, "initial_proposal"),
            Phase::FirstProposal => (None, "next_proposal"),
            Phase::Verify { .. } => (Some(request.round), "verify"),
            Phase::NextProposal => (Some(request.round), "next_proposal"),
        };
        let group = group.map(|n| group_id(&self.instance, n));
        let cuda = self.cuda.as_ref().map(|_| {
            let group_id = group.as_deref().map(Rc::from);
            let (forward_index, rows) = match phase {
                Phase::Verify {
                    forward_index,
                    rows,
                } => (Some(forward_index), Some(rows)),
                _ => (None, None),
            };
            std::array::from_fn(|rank| {
                Rc::new(profile::Scope {
                    response_id: Rc::clone(&request.id),
                    group_id: group_id.clone(),
                    slot: slot.index(),
                    rank,
                    phase: name,
                    round: index,
                    forward_index,
                    rows,
                    prefill_start: None,
                })
            })
        });
        let nvtx = self.nvtx.map(|nvtx| {
            (
                nvtx,
                std::array::from_fn(|rank| {
                    let mut json = json!({"instance_id":self.instance,"group_id":group,"rank":rank,
                "device":self.devices[rank],"work":[[&*request.id,index,name]]});
                    if matches!(phase, Phase::Prefill)
                        && self.ordered_prefill == OrderedPrefill::ReuseKv
                    {
                        // This is the selected policy. A profiler can identify the kernel actually issued.
                        self.ordered_prefill.record(&mut json);
                        json["arithmetic"] = "ordered-fidelity".into();
                    }
                    if let Phase::Verify {
                        forward_index,
                        rows,
                    } = phase
                    {
                        json["target_forward_index"] = forward_index.into();
                        json["target_forward_rows"] = rows.into();
                    }
                    // The legacy PushA ABI takes ASCII. Escape Unicode in user-supplied instance IDs
                    // as JSON UTF-16 sequences so the SQLite export round-trips them in any locale.
                    let mut label = String::from("hy4.work.v1 ");
                    for c in json.to_string().chars() {
                        if c.is_ascii() {
                            label.push(c);
                        } else {
                            for unit in c.encode_utf16(&mut [0; 2]) {
                                write!(label, "\\u{unit:04x}").expect("writing to String");
                            }
                        }
                    }
                    CString::new(label).expect("JSON escapes control characters")
                }),
            )
        });
        Ok(Labels { nvtx, cuda })
    }

    fn wall(&self, slot: Slot, name: &'static str) -> Option<coarse::HostSpan> {
        if self.cuda.is_none() || !coarse::enabled() {
            return None;
        }
        let request = self.slots[slot.index()].as_ref().filter(|req| req.slot == slot)?;
        coarse::host_for(Some(Rc::new(profile::Scope {
            response_id: Rc::clone(&request.id),
            group_id: None,
            slot: slot.index(),
            rank: 0,
            phase: name,
            round: (name == "round_wall").then_some(request.round),
            forward_index: None,
            rows: None,
            prefill_start: None,
        })), name)
    }

    fn advance(&mut self, slot: Slot) {
        // The request generation was checked before the corresponding launch.
        self.slots[slot.index()]
            .as_mut()
            .expect("profiled request")
            .round += 1;
    }
}
