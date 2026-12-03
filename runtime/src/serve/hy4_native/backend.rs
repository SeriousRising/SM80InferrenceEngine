use crate::executor::hy4_resident::{ReuseDispatches, ScoreDispatches};
use super::super::engine::{
    BatchBackend, BatchDecodeInput, BatchDecodeOutcome, BatchPrefillInput, BatchPrefillOutcome,
    MtpRoundOutcome,
};
use super::super::openai::ApiError;
use super::config::VerificationPolicy;
use super::nvtx::{Phase, Profiling, RankRanges};
use super::trace::{PrefillForward, PrefillPair, RequestTrace, Trace, group_id};
use crate::executor::generate::MtpDraftStop;
use crate::executor::hy4::{EOS, VOCAB};
use crate::executor::hy4_resident::{BatchHeadOut, HeadRows, PairedForward, PrefillHandoff};
use crate::executor::mtp::{ForcedRows, forced_rows_of};
use crate::executor::sample::{Sampling, SlotSampler};
use crate::hy4_cache::{
    CacheError, CacheIo, CacheStore, Cancellation, Committed, CopyOp, Decision, PAGE, Slot,
    TargetPlan, Ticket,
};
use crate::hy4_dfly::{DraftBlock, HeadCandidates, SLOTS};
#[cfg(test)]
#[path = "prefill_overlap_tests.rs"]
mod prefill_overlap_tests;
#[path = "verification.rs"]
mod verification;

/// Result of starting a paired fused batch forward pass (`Group A` + `Group B`).
pub(super) enum BatchPairBegin {
    /// Both groups already drained (default fallback wrapping `forward_batch_pair`).
    Completed([BatchHeadOut; 2]),
    /// `Group A`'s head output is ready while `Group B` is executing asynchronously on GPU 1.
    /// The caller may settle/commit `Group A` before draining `Group B` via
    /// [`Target::forward_batch_pair_finish`] (or [`Target::drain_streams`] on error).
    #[allow(dead_code)]
    GroupBInflight(BatchHeadOut),
}

/// Each operation returns after both ranks have finished using the cache ticket, including on error.
pub(super) trait Target: CacheIo {
    fn forward<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String>;
    fn forward_argmax<G>(
        &mut self,
        _plan: &TargetPlan<'_>,
        _head: HeadRows,
        _enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Option<Vec<i32>>, String> {
        Ok(None)
    }
    fn supports_fast_batch(&self) -> bool {
        false
    }
    fn forward_batch(
        &mut self,
        _plans: &[&TargetPlan<'_>],
        _greedy_argmax: bool,
    ) -> Result<BatchHeadOut, String> {
        Err("batched forward unsupported on this target".into())
    }
    fn forward_batch_pair(
        &mut self,
        _group_a: &[&TargetPlan<'_>],
        _group_b: &[&TargetPlan<'_>],
        _greedy_a: bool,
        _greedy_b: bool,
    ) -> Result<[BatchHeadOut; 2], String> {
        Err("paired batched forward unsupported on this target".into())
    }
    /// Split-phase paired fused batch: returns `Group A`'s head output as soon as `Group A`
    /// finishes on GPU 1 and `Group B` has been launched asynchronously on GPU 1, so `Group A`
    /// host decision/commit and Rank 0 commit copies overlap with `Group B` on GPU 1.
    fn forward_batch_pair_begin(
        &mut self,
        group_a: &[&TargetPlan<'_>],
        group_b: &[&TargetPlan<'_>],
        greedy_a: bool,
        greedy_b: bool,
    ) -> Result<BatchPairBegin, String> {
        self.forward_batch_pair(group_a, group_b, greedy_a, greedy_b)
            .map(BatchPairBegin::Completed)
    }
    /// Drain `Group B`'s head output after [`Self::forward_batch_pair_begin`] returned
    /// [`BatchPairBegin::GroupBInflight`].
    fn forward_batch_pair_finish(
        &mut self,
        _group_b_rows: &[usize],
        _greedy_b: bool,
    ) -> Result<BatchHeadOut, String> {
        Err("split-phase paired batched finish unsupported on this target".into())
    }
    /// Whether this target implements the continuous cross-step A/B batched decode
    /// pipeline hooks (`forward_batch_rank0_async`, `forward_batch_handoff_and_rank1_async`,
    /// `forward_batch_rank1_head`).
    fn supports_decode_pipeline(&self) -> bool {
        false
    }
    /// Launches Rank 0 (`embed_batch` + `r0.graph.forward_batch`) asynchronously on GPU 0
    /// for `plans` without synchronizing GPU 0.
    fn forward_batch_rank0_async(&mut self, _plans: &[&TargetPlan<'_>]) -> Result<(), String> {
        Err("batched rank0 async forward unsupported on this target".into())
    }
    /// Prepares Rank 1 host Engrams for `plans` (overlapped with GPU 0 finishing Rank 0),
    /// synchronizes GPU 0 so Rank 0 output is ready and Rank 0 pinned staging buffers are
    /// free, enqueues P2P GPU 0 -> GPU 1 transfer with non-blocking `left.join_stream`,
    /// and launches `r1.graph.forward_batch(plans)` asynchronously on GPU 1.
    fn forward_batch_handoff_and_rank1_async(
        &mut self,
        _plans: &[&TargetPlan<'_>],
    ) -> Result<(), String> {
        Err("batched handoff+rank1 async forward unsupported on this target".into())
    }
    /// Reads the head output for the batch currently executing on GPU 1 (`row_counts` per
    /// plan in submission order), synchronizing ONLY GPU 1 so any concurrently launched
    /// Rank 0 batch on GPU 0 keeps running undisturbed.
    fn forward_batch_rank1_head(
        &mut self,
        _row_counts: &[usize],
        _greedy: bool,
    ) -> Result<BatchHeadOut, String> {
        Err("batched rank1 head read unsupported on this target".into())
    }
    /// Whether this target supports Wave N15 batched short-prompt prefill (grouping up to 8
    /// short prompts <= 128 tokens / <= 512 rows per A/B PP2 overlapped `forward_batch` pass).
    fn supports_batched_prefill(&self) -> bool {
        false
    }
    /// Reads ONLY the final prompt row (`off + r - 1`) for each slot with `want_head[i] == true`
    /// on GPU 1, synchronizing ONLY GPU 1 so any concurrently launched Rank 0 group stays in flight.
    fn forward_batch_rank1_last_head(
        &mut self,
        _row_counts: &[usize],
        _want_head: &[bool],
        _greedy: bool,
    ) -> Result<BatchHeadOut, String> {
        Err("batched rank1 last-head read unsupported on this target".into())
    }
    /// Whether this target supports the zero-inter-rank-host-sync single-terminal prefill fast path.
    fn supports_single_terminal_prefill(&self) -> bool {
        false
    }
    /// Non-blocking single-terminal prefill (GPU-side `join_stream` + GPU `read_argmax` when
    /// `greedy` is true), returning `Ok(token)` for GPU argmax or `Err(logits)` otherwise.
    fn prefill_single_terminal(
        &mut self,
        _plan: &TargetPlan<'_>,
        _greedy: bool,
    ) -> Result<Result<i32, Vec<f32>>, String> {
        Err("single-terminal prefill fast path unsupported on this target".into())
    }
    fn prefill_rank0_async(&mut self, _plan: &TargetPlan<'_>) -> Result<(), String> {
        Err("overlapped prefill unsupported on this target".into())
    }
    /// Pre-stage Rank 1 host Engram lookups for `plan` while GPU 0 runs Rank 0 and GPU 1 is idle.
    fn prefill_prepare_rank1_engrams(&mut self, _plan: &TargetPlan<'_>) -> Result<(), String> {
        Ok(())
    }
    fn prefill_handoff_finish(&mut self, _rows: usize) -> Result<(), String> {
        Err("overlapped prefill unsupported on this target".into())
    }
    /// Deliver the staged Rank 0 chunk's hidden streams from GPU 0 to GPU 1 asynchronously
    /// via CUDA events / double-buffered P2P (no trailing host sync before launching Rank 1 +
    /// next Rank 0). Defaults to [`Self::prefill_handoff_finish`].
    fn prefill_handoff_async(&mut self, rows: usize) -> Result<(), String> {
        self.prefill_handoff_finish(rows)
    }
    fn prefill_rank1_async(&mut self, _plan: &TargetPlan<'_>) -> Result<(), String> {
        Err("overlapped prefill unsupported on this target".into())
    }
    fn prefill_rank1_drain(
        &mut self,
        _plan: &TargetPlan<'_>,
        _head: HeadRows,
    ) -> Result<Vec<f32>, String> {
        Err("overlapped prefill unsupported on this target".into())
    }
    fn drain_streams(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn forward_prefill<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<(Vec<f32>, Option<PrefillHandoff>), String> {
        self.forward(plan, head, false, enter).map(|logits| (logits, None))
    }
    fn forward_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<([Vec<f32>; 2], [[usize; 2]; 2]), String>;
    fn forward_prefill_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<PairedForward, String>;
    fn copy_scoped<G>(
        &mut self,
        ops: &[CopyOp],
        enter: impl FnMut(usize) -> G,
    ) -> Result<(), String>;
    fn restored_head(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String>;
    fn last_score_dispatches(&self) -> [ScoreDispatches; 2] {
        [ScoreDispatches::default(); 2]
    }
    fn last_reuse_dispatches(&self) -> [ReuseDispatches; 2] {
        [ReuseDispatches::default(); 2]
    }
    fn last_ordered_expert_dispatches(&self) -> [usize; 2] {
        [0, 0]
    }
    fn last_pack32_expert_dispatches(&self) -> [usize; 2] {
        [0, 0]
    }
    fn has_drafter(&self) -> bool;
    fn set_routing_trace(&mut self, enabled: bool);
    fn take_routing_trace(&mut self, ticket: Ticket) -> Option<Vec<Vec<u16>>>;
    fn propose(
        &mut self,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String>;
}

/// A cache ticket owns the copies it stages and commits. Admission and fork copies that
/// precede request attachment use the target's ordinary CacheIo implementation.
struct ScopedCopies<'a, T, W>(&'a mut T, &'a W);

impl<T: Target, W: RankRanges> CacheIo for ScopedCopies<'_, T, W> {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        if W::ENABLED {
            self.0.copy_scoped(ops, |rank| self.1.enter(rank))
        } else {
            self.0.copy(ops)
        }
    }
}

struct Session {
    sampler: SlotSampler,
    retain_at: Vec<usize>,
    trace: Option<RequestTrace>,
    draft: Option<DraftBlock>,
}

struct Input<'a> {
    slot: Slot,
    anchor: i64,
    forced: &'a [(usize, i32)],
    drafts: Option<(&'a [i32], usize)>,
}

struct PrefillTicket<'a, W> {
    ticket: Ticket,
    past: usize,
    rows: usize,
    next: Option<i64>,
    started: Option<u64>,
    work: &'a W,
}

impl<W: RankRanges> PrefillTicket<'_, W> {
    fn head(&self) -> HeadRows {
        if self.next.is_some() {
            HeadRows::None
        } else {
            HeadRows::Last
        }
    }

    fn enter(&self, rank: usize) -> W::Guard {
        self.work.enter_prefill(rank, self.rows, self.past)
    }

    fn sample(&self, logits: &[f32], sampler: &SlotSampler) -> Result<i32, String> {
        match self.next {
            // Intermediate chunks already know their next input.
            Some(id) if logits.is_empty() => Ok(id as i32),
            Some(_) => Err("unexpected vocabulary scores for intermediate prefill".into()),
            None => Ok(head(logits)?.sample(sampler, (self.past + self.rows) as u64, &[])),
        }
    }
}

enum StagedPrefill {
    Rank0 {
        slot: Slot,
        ticket: Ticket,
        past: usize,
        rows: usize,
        next: Option<i64>,
        want_drafts: bool,
        prior_outcomes: Vec<BatchPrefillOutcome>,
    },
    Ready(Vec<BatchPrefillOutcome>),
}

pub(super) struct Backend<T, P: Profiling = ()> {
    target: T,
    cache: CacheStore,
    sessions: Vec<Option<Session>>,
    prefixes: usize,
    trace: Option<Trace>,
    profiling: P,
    group: u64,
    pipeline: bool,
    overlap_prefill: bool,
    verification: VerificationPolicy,
    commit_attempts: u64,
    poisoned: bool,
    staged_prefill: Option<StagedPrefill>,
    staged_decode: Option<verification::StagedDecode<P::Work>>,
    prefill_ids_buf: Vec<u32>,
}

fn internal(error: impl std::fmt::Display) -> ApiError {
    ApiError::internal(format!("resident Hy4: {error}"))
}

pub(super) fn validate_ids(ids: &[i64]) -> Result<(), ApiError> {
    if let Some(id) = ids
        .iter()
        .find(|&&id| !(0..VOCAB as i64).contains(&id) || matches!(id, 120120 | 120124))
    {
        return Err(ApiError::bad_request(format!(
            "unsupported Hy4 text input token {id}"
        )));
    }
    Ok(())
}

fn head(logits: &[f32]) -> Result<HeadCandidates, String> {
    if logits.len() != VOCAB {
        return Err(format!(
            "Hy4 target returned {} scores for a {VOCAB}-token vocabulary",
            logits.len()
        ));
    }
    HeadCandidates::from_dense(logits)
}

impl<T: Target, P: Profiling> Backend<T, P> {
    pub fn new(
        target: T,
        cache: CacheStore,
        prefixes: usize,
        pipeline: bool,
        verification: VerificationPolicy,
        trace: Option<Trace>,
        profiling: P,
    ) -> Self {
        let sessions = (0..cache.layout().slots()).map(|_| None).collect();
        Self {
            target,
            cache,
            sessions,
            prefixes,
            trace,
            profiling,
            group: 0,
            pipeline,
            overlap_prefill: false,
            verification,
            commit_attempts: 0,
            poisoned: false,
            staged_prefill: None,
            staged_decode: None,
            prefill_ids_buf: Vec::new(),
        }
    }

    pub fn with_overlap_prefill(mut self, enabled: bool) -> Self {
        self.overlap_prefill = enabled;
        self
    }

    fn open(&mut self, prompt: &[u32]) -> Result<(Slot, usize), ApiError> {
        self.check_healthy()?;
        let (slot, cached) = self
            .cache
            .open(&mut self.target, 0, prompt)
            .map_err(internal)?;
        let (end, interior) = if prompt.len() < PAGE {
            // The pinned template renders hy_start, "user", hy_middle before user content.
            // Include one content token so unrelated short chats do not hit on the template alone.
            let interior = prompt
                .windows(4)
                .position(|w| w[..3] == [120000, 3717, 120001] && w[3] != EOS as u32)
                .map_or(0, |i| i + 4);
            (prompt.len(), interior)
        } else {
            (
                prompt.len() / PAGE * PAGE,
                prompt.len().saturating_sub(1) / PAGE * PAGE,
            )
        };
        let mut cuts = Vec::new();
        if end > cached && (self.prefixes > 1 || interior == 0 || interior == end) {
            cuts.push(end);
        }
        if interior != end && interior > cached {
            cuts.push(interior);
        }
        self.sessions[slot.index()] = Some(Session {
            sampler: SlotSampler::new(Sampling::GREEDY, prompt.len() as u64),
            retain_at: cuts,
            trace: None,
            draft: None,
        });
        Ok((slot, cached))
    }

    fn session(&self, slot: Slot) -> &Session {
        self.sessions[slot.index()].as_ref().expect("live request")
    }

    fn session_mut(&mut self, slot: Slot) -> &mut Session {
        self.sessions[slot.index()].as_mut().expect("live request")
    }

    fn check_healthy(&self) -> Result<(), ApiError> {
        if self.poisoned {
            return Err(internal(
                "worker retired after a cache commit failure; restart sm80-serve",
            ));
        }
        Ok(())
    }

    fn retire_poisoned_slots(
        &mut self,
        slots: impl Iterator<Item = Slot>,
        mut error: ApiError,
    ) -> ApiError {
        self.poisoned = true;
        for slot in slots {
            // Target and draft operations drain before returning, even on failure. A failed
            // commit copy may already have invalidated that slot's generation.
            let retired = match self.cache.cancel(slot) {
                Ok(Cancellation::Released) | Err(CacheError::StaleSlot) => Ok(()),
                Ok(Cancellation::AwaitCompletion(ticket)) => self.cache.discard(ticket),
                Err(error) => Err(error),
            };
            if let Err(reason) = retired {
                error
                    .message
                    .push_str(&format!("; retiring slot {}: {reason}", slot.index()));
            }
            self.sessions[slot.index()] = None;
        }
        error
            .message
            .push_str("; worker retired after a partial cache commit; restart sm80-serve");
        error
    }

    /// The scheduler publishes every result from a submitted step together. Once any commit
    /// starts, a failed step cannot be replayed against the scheduler's old boundaries.
    fn batch<R>(
        &mut self,
        slots: impl Iterator<Item = Slot>,
        run: impl FnOnce(&mut Self) -> Result<R, ApiError>,
    ) -> Result<R, ApiError> {
        self.check_healthy()?;
        let before = self.commit_attempts;
        let error = match run(self) {
            Ok(output) => return Ok(output),
            Err(error) if self.commit_attempts == before => return Err(error),
            Err(error) => error,
        };
        Err(self.retire_poisoned_slots(slots, error))
    }

    /// Target staging becomes visible only after the head, sampling and decision all succeed.
    fn settle<R>(
        &mut self,
        ticket: Ticket,
        result: Result<(Decision, R), String>,
        work: &P::Work,
    ) -> Result<R, ApiError> {
        let _timing = work.host("cache_commit");
        match result {
            Ok((decision, value)) => {
                self.commit_attempts = self.commit_attempts.wrapping_add(1);
                if let Err(err) =
                    self.cache
                        .finish(&mut ScopedCopies(&mut self.target, work), ticket, decision)
                {
                    // A failed device copy may already have retired the slot.
                    let _ = self.cache.discard(ticket);
                    return Err(internal(err));
                }
                Ok(value)
            }
            Err(err) => {
                self.cache.discard(ticket).map_err(internal)?;
                Err(internal(err))
            }
        }
    }

    fn begin_prefill<'a>(
        &mut self,
        slot: Slot,
        ids: &[u32],
        next: Option<i64>,
        work: &'a P::Work,
    ) -> Result<PrefillTicket<'a, P::Work>, ApiError> {
        let _timing = work.host("prefill_stage");
        let started = self.trace.as_ref().map(Trace::nanos);
        let past = self.cache.committed(slot).map_err(internal)?.len();
        let ticket = self
            .cache
            .begin_prefill(&mut ScopedCopies(&mut self.target, work), slot, ids)
            .map_err(internal)?;
        Ok(PrefillTicket {
            ticket,
            past,
            rows: ids.len(),
            next,
            started,
            work,
        })
    }

    fn finish_prefill(
        &mut self,
        step: PrefillTicket<'_, P::Work>,
        token: Result<i32, String>,
        counts: [usize; 2],
        scores: [ScoreDispatches; 2],
        reuse: [ReuseDispatches; 2],
        pair: Option<PrefillPair>,
        handoff: Option<PrefillHandoff>,
    ) -> Result<i32, ApiError> {
        let token = self.settle(
            step.ticket,
            token.map(|t| (Decision::Prefill, t)),
            step.work,
        )?;
        if let (Some(start_ns), Some(trace)) = (step.started, self.trace.as_ref()) {
            let elapsed_ns = trace.nanos() - start_ns;
            if let Some(record) = self.session_mut(step.ticket.slot()).trace.as_mut() {
                record.prefill_forward(PrefillForward {
                    ticket: step.ticket.serial(),
                    past: step.past,
                    rows: step.rows,
                    head: if step.next.is_some() { "none" } else { "last" },
                    start_ns,
                    elapsed_ns,
                    launches_by_rank: counts,
                    index_scores_by_rank: scores,
                    cyclic32_launches_by_rank: reuse.map(|calls| calls.cyclic32),
                    packed_consumer_launches_by_rank: reuse.map(|calls| calls.packed_consumer),
                    pair,
                    handoff,
                });
            }
        }
        Ok(token)
    }

    fn prefill_rows(
        &mut self,
        slot: Slot,
        ids: &[u32],
        next: Option<i64>,
        work: &P::Work,
    ) -> Result<i32, ApiError> {
        let step = self.begin_prefill(slot, ids, next, work)?;
        let result = self.cache.target(step.ticket).map_err(|e| e.to_string()).and_then(|plan| {
            let _timing = work.host("target_wall");
            self.target.forward_prefill(&plan, step.head(), |_, rank| step.enter(rank))
        });
        let (token, handoff) = match result {
            Ok((logits, handoff)) => {
                let _timing = work.host("prefill_sample");
                (step.sample(&logits, &self.session(slot).sampler), handoff)
            }
            Err(error) => (Err(error), None),
        };
        let counts = self.target.last_ordered_expert_dispatches();
        let scores = self.target.last_score_dispatches();
        let reuse = self.target.last_reuse_dispatches();
        self.finish_prefill(step, token, counts, scores, reuse, None, handoff)
    }

    fn prefill(&mut self, slot: Slot, ids: &[i64], next: Option<i64>) -> Result<i32, ApiError> {
        let token = self.prefill_target(slot, ids, next)?;
        self.record_prefill_step(slot, ids.len(), next, token);
        Ok(token)
    }

    fn record_prefill_step(&mut self, slot: Slot, rows: usize, next: Option<i64>, token: i32) {
        if let Some(trace) = &self.trace {
            let time = next.is_none().then(|| trace.nanos());
            if let Some(record) = self.session_mut(slot).trace.as_mut() {
                record.prefill_step(rows);
                if let Some(time) = time {
                    record.prefilled(token, time);
                }
            }
        }
    }

    fn retain_prefill_cut(&mut self, slot: Slot, work: &P::Work) -> Result<(), ApiError> {
        self.cache
            .retain(&mut ScopedCopies(&mut self.target, work), slot)
            .map_err(internal)?;
        self.session_mut(slot).retain_at.pop();
        Ok(())
    }

    fn prefill_target(
        &mut self,
        slot: Slot,
        ids: &[i64],
        next: Option<i64>,
    ) -> Result<i32, ApiError> {
        let work = self
            .profiling
            .work(slot, Phase::Prefill, None)
            .map_err(internal)?;
        let past = self.cache.committed(slot).map_err(internal)?;
        let start = past.len();
        if ids.is_empty() {
            if start == 0 || next.is_some() {
                return Err(internal(
                    "an empty prefill needs a complete retained prompt",
                ));
            }
            let logits = {
                let _rank = work.enter_prefill(1, 1, start);
                self.target.restored_head(&past).map_err(internal)?
            };
            return Ok(head(&logits).map_err(internal)?.sample(
                &self.session(slot).sampler,
                start as u64,
                &[],
            ));
        }
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let mut consumed = 0;
        while let Some(&cut) = self
            .session(slot)
            .retain_at
            .last()
            .filter(|&&n| n <= start + ids.len())
        {
            let mark = cut - start;
            let token = self.prefill_rows(
                slot,
                &tokens[consumed..mark],
                ids.get(mark).copied().or(next),
                &work,
            )?;
            self.retain_prefill_cut(slot, &work)?;
            if mark == ids.len() {
                return Ok(token);
            }
            consumed = mark;
        }
        self.prefill_rows(slot, &tokens[consumed..], next, &work)
    }

    fn single_prefill_ticket(&self, input: &BatchPrefillInput<'_, Slot>) -> Result<bool, ApiError> {
        let end = self.cache.committed(input.slot).map_err(internal)?.len() + input.token_ids.len();
        Ok(!input.token_ids.is_empty()
            && self
                .session(input.slot)
                .retain_at
                .last()
                .is_none_or(|&cut| cut >= end))
    }

    fn prefill_pair(
        &mut self,
        inputs: [&BatchPrefillInput<'_, Slot>; 2],
    ) -> Result<[i32; 2], ApiError> {
        let group = (P::Work::ENABLED || self.trace.is_some()).then(|| {
            self.group += 1;
            self.group
        });
        let [a, b] = inputs;
        let left_work = self
            .profiling
            .work(a.slot, Phase::Prefill, group)
            .map_err(internal)?;
        let right_work = self
            .profiling
            .work(b.slot, Phase::Prefill, group)
            .map_err(internal)?;
        let [left_ids, right_ids] = inputs.map(|input| {
            input
                .token_ids
                .iter()
                .map(|&id| id as u32)
                .collect::<Vec<_>>()
        });
        let left = self.begin_prefill(a.slot, &left_ids, a.next_first, &left_work)?;
        let right = match self.begin_prefill(b.slot, &right_ids, b.next_first, &right_work) {
            Ok(ticket) => ticket,
            Err(error) => {
                self.cache.discard(left.ticket).map_err(internal)?;
                return Err(error);
            }
        };
        let trace = self.trace.as_ref();
        let dispatch_start_ns = trace.map(Trace::nanos);
        let mut submission_ns = [[None; 2]; 2];
        let result = (|| {
            let a = self.cache.target(left.ticket).map_err(|e| e.to_string())?;
            let b = self.cache.target(right.ticket).map_err(|e| e.to_string())?;
            self.target
                .forward_prefill_pair(&a, &b, [left.head(), right.head()], |ticket, rank| {
                    let (lane, step) = if ticket == left.ticket {
                        (0, &left)
                    } else {
                        debug_assert_eq!(ticket, right.ticket);
                        (1, &right)
                    };
                    if let Some(trace) = trace {
                        submission_ns[lane][rank].get_or_insert_with(|| trace.nanos());
                    }
                    step.enter(rank)
                })
        })();
        let dispatch_end_ns = trace.map(Trace::nanos);
        let sample = result.and_then(|forward| {
            let l = left.sample(&forward.logits[0], &self.session(a.slot).sampler)?;
            let r = right.sample(&forward.logits[1], &self.session(b.slot).sampler)?;
            Ok(([l, r], forward.ordered_expert_dispatches, forward.score_dispatches,
                forward.reuse_dispatches, forward.handoffs))
        });
        let (tokens, counts, scores, reuse, handoffs) = match sample {
            Ok(output) => output,
            Err(error) => {
                let l = self.cache.discard(left.ticket);
                let r = self.cache.discard(right.ticket);
                l.and(r).map_err(internal)?;
                return Err(internal(error));
            }
        };
        let timing = |lane| {
            trace.map(|trace| PrefillPair {
                group_id: group_id(&trace.instance, group.expect("traced pair has a group")),
                lane,
                dispatch_start_ns: dispatch_start_ns.unwrap(),
                dispatch_end_ns: dispatch_end_ns.unwrap(),
                first_rank_submission_ns_by_lane: submission_ns
                    .map(|ranks| ranks.map(Option::unwrap)),
            })
        };
        let pairs = [timing(0), timing(1)];
        for (lane, ((step, input), timing)) in
            [left, right].into_iter().zip(inputs).zip(pairs).enumerate()
        {
            let end = step.past + step.rows;
            let work = step.work;
            self.finish_prefill(step, Ok(tokens[lane]), counts[lane], scores[lane],
                reuse[lane], timing, handoffs[lane])?;
            if self.session(input.slot).retain_at.last() == Some(&end) {
                self.retain_prefill_cut(input.slot, work)?;
            }
            self.record_prefill_step(
                input.slot,
                input.token_ids.len(),
                input.next_first,
                tokens[lane],
            );
        }
        // batch() handles a failed settlement or retain after any commit attempt,
        // including discarding a second ticket that has already drained.
        Ok(tokens)
    }

    fn propose(
        &mut self,
        slot: Slot,
        anchor: i32,
        phase: Phase,
        group: Option<u64>,
    ) -> Result<Vec<i32>, ApiError> {
        let work = self.profiling.work(slot, phase, group).map_err(internal)?;
        let _timing = work.host("proposal_wall");
        let sampling = *self.session(slot).sampler.sampling();
        let ticket = self.cache.begin_draft(slot).map_err(internal)?;
        let block = self
            .cache
            .draft(ticket)
            .map_err(|e| e.to_string())
            .and_then(|past| {
                let _rank = work.enter(1);
                self.target.propose(&past, anchor, sampling)
            });
        self.cache.discard(ticket).map_err(internal)?;
        let block = block.map_err(internal)?;
        let tokens = block.proposals().iter().map(|p| p.token).collect();
        let session = self.session_mut(slot);
        if let Some(record) = session.trace.as_mut() {
            record.proposed = true;
            if let Some(launches) = block.kv_projection_launches() {
                record.draft_kv_launches.push(launches);
            }
        }
        session.draft = Some(block);
        Ok(tokens)
    }

    fn prefill_and_propose(
        &mut self,
        slot: Slot,
        ids: &[i64],
        next: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let _timing = self.profiling.wall(slot, "prefill_wall");
        let anchor = self.prefill(slot, ids, next)?;
        self.prefill_proposal(slot, anchor, next, want_drafts)
    }

    fn finish_staged_rank0_async(
        &mut self,
        slot: Slot,
        ticket: Ticket,
        past: usize,
        rows: usize,
        next: Option<i64>,
    ) -> Result<BatchPrefillOutcome, ApiError> {
        if let Err(err) = self.target.prefill_handoff_async(rows) {
            let _ = self.cache.discard(ticket);
            let _ = self.target.drain_streams();
            return Err(internal(err));
        }
        let rank1_res = self
            .cache
            .target(ticket)
            .map_err(|e| e.to_string())
            .and_then(|plan| self.target.prefill_rank1_async(&plan));
        if let Err(err) = rank1_res {
            let _ = self.cache.discard(ticket);
            let _ = self.target.drain_streams();
            return Err(internal(err));
        }
        self.commit_attempts = self.commit_attempts.wrapping_add(1);
        if let Err(err) = self
            .cache
            .finish(&mut self.target, ticket, Decision::Prefill)
        {
            let _ = self.cache.discard(ticket);
            let _ = self.target.drain_streams();
            self.poisoned = true;
            return Err(internal(err));
        }
        if self.session(slot).retain_at.last() == Some(&(past + rows)) {
            if let Err(err) = self.cache.retain(&mut self.target, slot) {
                let _ = self.target.drain_streams();
                self.poisoned = true;
                return Err(internal(err));
            }
            self.session_mut(slot).retain_at.pop();
        }
        let next_token = next.unwrap_or(0) as i32;
        self.record_prefill_step(slot, rows, next, next_token);
        Ok(BatchPrefillOutcome {
            next_token,
            drafts: Vec::new(),
        })
    }

    fn drain_staged_rank0(
        &mut self,
        slot: Slot,
        ticket: Ticket,
        past: usize,
        rows: usize,
        next: Option<i64>,
        want_drafts: bool,
    ) -> Result<BatchPrefillOutcome, ApiError> {
        if let Err(err) = self.target.prefill_handoff_async(rows) {
            let _ = self.cache.discard(ticket);
            let _ = self.target.drain_streams();
            return Err(internal(err));
        }
        let head_rows = if next.is_some() {
            HeadRows::None
        } else {
            HeadRows::Last
        };
        let logits_res = self
            .cache
            .target(ticket)
            .map_err(|e| e.to_string())
            .and_then(|plan| self.target.prefill_rank1_drain(&plan, head_rows));
        let token_res = logits_res.and_then(|logits| match next {
            Some(id) if logits.is_empty() => Ok(id as i32),
            Some(_) => Err("unexpected vocabulary scores for intermediate prefill".into()),
            None => Ok(head(&logits)?.sample(
                &self.session(slot).sampler,
                (past + rows) as u64,
                &[],
            )),
        });
        let token = match token_res {
            Ok(t) => t,
            Err(err) => {
                let _ = self.cache.discard(ticket);
                return Err(internal(err));
            }
        };
        self.commit_attempts = self.commit_attempts.wrapping_add(1);
        if let Err(err) = self
            .cache
            .finish(&mut self.target, ticket, Decision::Prefill)
        {
            let _ = self.cache.discard(ticket);
            self.poisoned = true;
            return Err(internal(err));
        }
        if self.session(slot).retain_at.last() == Some(&(past + rows)) {
            let work = self
                .profiling
                .work(slot, Phase::Prefill, None)
                .map_err(internal)?;
            if let Err(err) = self.retain_prefill_cut(slot, &work) {
                self.poisoned = true;
                return Err(err);
            }
        }
        self.record_prefill_step(slot, rows, next, token);
        let mtp = self.target.has_drafter();
        let (next_token, drafts) = self.prefill_proposal(slot, token, next, mtp && want_drafts)?;
        Ok(BatchPrefillOutcome { next_token, drafts })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipeline_subchunk(
        &mut self,
        slot: Slot,
        tokens: &[i64],
        next: Option<i64>,
        want_drafts: bool,
        prev_from_this_call: bool,
        committed_in_call: &mut bool,
        mut emit_prev_into: Option<&mut Vec<BatchPrefillOutcome>>,
    ) -> Result<(), ApiError> {
        // Convert token IDs on CPU before handoff so it overlaps with in-flight GPU work.
        self.prefill_ids_buf.clear();
        self.prefill_ids_buf.extend(tokens.iter().map(|&t| t as u32));
        let mut rank1_busy = false;
        if let Some(prev) = self.staged_prefill.take() {
            if let StagedPrefill::Rank0 {
                slot: prev_slot,
                ticket: prev_ticket,
                past: prev_past,
                rows: prev_rows,
                next: prev_next,
                want_drafts: prev_want_drafts,
                ..
            } = prev
            {
                let out = if prev_next.is_some() {
                    rank1_busy = true;
                    self.finish_staged_rank0_async(
                        prev_slot,
                        prev_ticket,
                        prev_past,
                        prev_rows,
                        prev_next,
                    )?
                } else {
                    self.drain_staged_rank0(
                        prev_slot,
                        prev_ticket,
                        prev_past,
                        prev_rows,
                        prev_next,
                        prev_want_drafts,
                    )?
                };
                if prev_from_this_call {
                    *committed_in_call = true;
                }
                if let Some(outcomes) = emit_prev_into.as_deref_mut() {
                    outcomes.push(out);
                }
            }
        }
        // Open next chunk (after previous chunk's Rank 0 commit is enqueued on stream0) and
        // launch Rank 0 on GPU 0 concurrently with previous chunk's Rank 1 on GPU 1.
        // Do NOT block on handoff here: return immediately so scheduler/CPU prep overlaps
        // with GPU execution until the next chunk or drain needs GPU 1's input buffer.
        let past = match self.cache.committed(slot) {
            Ok(committed) => committed.len(),
            Err(err) => {
                let _ = self.target.drain_streams();
                return Err(internal(err));
            }
        };
        let ticket = match self
            .cache
            .begin_prefill(&mut self.target, slot, &self.prefill_ids_buf)
        {
            Ok(ticket) => ticket,
            Err(err) => {
                let _ = self.target.drain_streams();
                return Err(internal(err));
            }
        };
        let rows = self.prefill_ids_buf.len();
        let rank0_res = self
            .cache
            .target(ticket)
            .map_err(|e| e.to_string())
            .and_then(|plan| {
                self.target.prefill_rank0_async(&plan)?;
                if !rank1_busy {
                    // GPU 1 is idle while GPU 0 runs the opening chunk of a burst:
                    // hide Rank 1 Engram host lookups behind GPU 0 execution.
                    self.target.prefill_prepare_rank1_engrams(&plan)?;
                }
                Ok(())
            });
        if let Err(err) = rank0_res {
            let _ = self.cache.discard(ticket);
            let _ = self.target.drain_streams();
            return Err(internal(err));
        }
        self.staged_prefill = Some(StagedPrefill::Rank0 {
            slot,
            ticket,
            past,
            rows,
            next,
            want_drafts,
            prior_outcomes: Vec::new(),
        });
        Ok(())
    }

    fn prefill_proposal(
        &mut self,
        slot: Slot,
        anchor: i32,
        next: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let drafts = if want_drafts && i64::from(anchor) != EOS {
            self.propose(slot, anchor, Phase::FirstProposal, None)?
        } else {
            Vec::new()
        };
        if next.is_none()
            && let Some(record) = self.session_mut(slot).trace.as_mut()
        {
            record.prefill_proposal_count = drafts.len();
        }
        Ok((anchor, drafts))
    }

    fn can_batch_short_prefill(&self) -> bool {
        self.target.supports_batched_prefill() && !self.trace.as_ref().is_some_and(|t| t.experts)
    }

    fn eligible_short_prefill_item(
        &self,
        input: &BatchPrefillInput<'_, Slot>,
        max_rows: usize,
    ) -> bool {
        !input.token_ids.is_empty()
            && input.token_ids.len() <= SHORT_PREFILL_MAX_TOKENS.min(max_rows)
    }

    fn open_prefill_group(
        &mut self,
        group: &[BatchPrefillInput<'_, Slot>],
    ) -> Result<Vec<BatchPrefillTicket>, ApiError> {
        let mut tickets = Vec::with_capacity(group.len());
        for inp in group {
            let past = match self.cache.committed(inp.slot) {
                Ok(c) => c.len(),
                Err(err) => {
                    self.discard_prefill_group(&tickets);
                    let _ = self.target.drain_streams();
                    return Err(internal(err));
                }
            };
            self.prefill_ids_buf.clear();
            self.prefill_ids_buf
                .extend(inp.token_ids.iter().map(|&t| t as u32));
            let ticket = match self
                .cache
                .begin_prefill(&mut self.target, inp.slot, &self.prefill_ids_buf)
            {
                Ok(t) => t,
                Err(err) => {
                    self.discard_prefill_group(&tickets);
                    let _ = self.target.drain_streams();
                    return Err(internal(err));
                }
            };
            tickets.push(BatchPrefillTicket {
                slot: inp.slot,
                ticket,
                past,
                rows: inp.token_ids.len(),
                next: inp.next_first,
                want_drafts: inp.want_drafts,
            });
        }
        Ok(tickets)
    }

    fn discard_prefill_group(&mut self, tickets: &[BatchPrefillTicket]) {
        for t in tickets {
            let _ = self.cache.discard(t.ticket);
        }
    }

    fn run_prefill_group_rank0(&mut self, tickets: &[BatchPrefillTicket]) -> Result<(), String> {
        let mut plans = Vec::with_capacity(tickets.len());
        for t in tickets {
            plans.push(self.cache.target(t.ticket).map_err(|e| e.to_string())?);
        }
        let refs: Vec<&TargetPlan<'_>> = plans.iter().collect();
        self.target.forward_batch_rank0_async(&refs)
    }

    fn run_prefill_group_handoff_rank1(
        &mut self,
        tickets: &[BatchPrefillTicket],
    ) -> Result<(), String> {
        let mut plans = Vec::with_capacity(tickets.len());
        for t in tickets {
            plans.push(self.cache.target(t.ticket).map_err(|e| e.to_string())?);
        }
        let refs: Vec<&TargetPlan<'_>> = plans.iter().collect();
        self.target.forward_batch_handoff_and_rank1_async(&refs)
    }

    fn finish_prefill_group(
        &mut self,
        tickets: Vec<BatchPrefillTicket>,
        committed_in_call: &mut bool,
        outcomes: &mut Vec<BatchPrefillOutcome>,
    ) -> Result<(), ApiError> {
        let row_counts: Vec<usize> = tickets.iter().map(|t| t.rows).collect();
        let want_head: Vec<bool> = tickets.iter().map(|t| t.next.is_none()).collect();
        let greedy = tickets
            .iter()
            .all(|t| t.next.is_some() || self.is_unpenalized_greedy(t.slot));
        let head_out = match self
            .target
            .forward_batch_rank1_last_head(&row_counts, &want_head, greedy)
        {
            Ok(out) => out,
            Err(err) => {
                self.discard_prefill_group(&tickets);
                return Err(internal(err));
            }
        };
        let tokens_res: Result<Vec<i32>, String> = (|| match head_out {
            BatchHeadOut::Argmax(rows) => {
                if rows.len() != tickets.len() {
                    return Err("batched prefill argmax count mismatch".into());
                }
                tickets
                    .iter()
                    .zip(rows)
                    .map(|(t, ids)| match t.next {
                        Some(id) => Ok(id as i32),
                        None => ids
                            .first()
                            .copied()
                            .ok_or_else(|| "missing argmax token for terminal prefill slot".into()),
                    })
                    .collect()
            }
            BatchHeadOut::Logits(rows) => {
                if rows.len() != tickets.len() {
                    return Err("batched prefill logits count mismatch".into());
                }
                tickets
                    .iter()
                    .zip(rows)
                    .map(|(t, logits)| match t.next {
                        Some(id) if logits.is_empty() => Ok(id as i32),
                        Some(_) => {
                            Err("unexpected vocabulary scores for intermediate prefill".into())
                        }
                        None => Ok(head(&logits)?.sample(
                            &self.session(t.slot).sampler,
                            (t.past + t.rows) as u64,
                            &[],
                        )),
                    })
                    .collect()
            }
        })();
        let tokens = match tokens_res {
            Ok(toks) => toks,
            Err(err) => {
                self.discard_prefill_group(&tickets);
                return Err(internal(err));
            }
        };
        let mtp = self.target.has_drafter();
        for (idx, (t, token)) in tickets.iter().zip(tokens).enumerate() {
            self.commit_attempts = self.commit_attempts.wrapping_add(1);
            if let Err(err) = self.cache.finish(&mut self.target, t.ticket, Decision::Prefill) {
                for rem in &tickets[idx..] {
                    let _ = self.cache.discard(rem.ticket);
                }
                self.poisoned = true;
                return Err(internal(err));
            }
            *committed_in_call = true;
            // Multi-request short-prompt batching runs the whole short chunk in one pass,
            // dropping any optional interior prefix-cache cut inside (past, end) while
            // preserving any cut at or beyond `end`.
            let end = t.past + t.rows;
            self.session_mut(t.slot)
                .retain_at
                .retain(|&cut| cut <= t.past || cut >= end);
            if self.session(t.slot).retain_at.last() == Some(&end) {
                let work = match self.profiling.work(t.slot, Phase::Prefill, None) {
                    Ok(work) => work,
                    Err(err) => {
                        for rem in &tickets[idx + 1..] {
                            let _ = self.cache.discard(rem.ticket);
                        }
                        self.poisoned = true;
                        return Err(internal(err));
                    }
                };
                if let Err(err) = self.retain_prefill_cut(t.slot, &work) {
                    for rem in &tickets[idx + 1..] {
                        let _ = self.cache.discard(rem.ticket);
                    }
                    self.poisoned = true;
                    return Err(err);
                }
            }
            self.record_prefill_step(t.slot, t.rows, t.next, token);
            let (next_token, drafts) =
                match self.prefill_proposal(t.slot, token, t.next, mtp && t.want_drafts) {
                    Ok(pair) => pair,
                    Err(err) => {
                        for rem in &tickets[idx + 1..] {
                            let _ = self.cache.discard(rem.ticket);
                        }
                        return Err(err);
                    }
                };
            outcomes.push(BatchPrefillOutcome { next_token, drafts });
        }
        Ok(())
    }

    fn partition_short_prefill_groups<'a>(
        run: &'a [BatchPrefillInput<'a, Slot>],
        max_rows: usize,
    ) -> Vec<&'a [BatchPrefillInput<'a, Slot>]> {
        let total_rows: usize = run.iter().map(|i| i.token_ids.len()).sum();
        if run.len() <= SHORT_PREFILL_MAX_SLOTS && total_rows <= max_rows {
            return vec![run];
        }
        if run.len() <= 2 * SHORT_PREFILL_MAX_SLOTS && total_rows <= 2 * max_rows {
            let mid = run.len().div_ceil(2);
            let left_rows: usize = run[..mid].iter().map(|i| i.token_ids.len()).sum();
            let right_rows: usize = run[mid..].iter().map(|i| i.token_ids.len()).sum();
            if left_rows <= max_rows && right_rows <= max_rows {
                return vec![&run[..mid], &run[mid..]];
            }
        }
        let mut groups = Vec::new();
        let mut start = 0usize;
        while start < run.len() {
            let mut end = start;
            let mut rows = 0usize;
            while end < run.len()
                && end - start < SHORT_PREFILL_MAX_SLOTS
                && (end == start || rows + run[end].token_ids.len() <= max_rows)
            {
                rows += run[end].token_ids.len();
                end += 1;
            }
            groups.push(&run[start..end]);
            start = end;
        }
        groups
    }

    fn prefill_short_batch_overlapped(
        &mut self,
        run: &[BatchPrefillInput<'_, Slot>],
        committed_in_call: &mut bool,
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let max_rows = self
            .cache
            .layout()
            .max_stage_rows()
            .min(SHORT_PREFILL_MAX_ROWS);
        let groups = Self::partition_short_prefill_groups(run, max_rows);
        let mut active: Option<Vec<BatchPrefillTicket>> = None;
        let mut outcomes = Vec::with_capacity(run.len());
        let exec = (|| -> Result<(), ApiError> {
            let cur = self.open_prefill_group(groups[0])?;
            if let Err(err) = self.run_prefill_group_rank0(&cur) {
                self.discard_prefill_group(&cur);
                return Err(internal(err));
            }
            active = Some(cur);
            for next_group in &groups[1..] {
                let cur_ref = active.as_ref().unwrap();
                if let Err(err) = self.run_prefill_group_handoff_rank1(cur_ref) {
                    return Err(internal(err));
                }
                let next = self.open_prefill_group(next_group)?;
                if let Err(err) = self.run_prefill_group_rank0(&next) {
                    self.discard_prefill_group(&next);
                    return Err(internal(err));
                }
                let cur = active.replace(next).unwrap();
                self.finish_prefill_group(cur, committed_in_call, &mut outcomes)?;
            }
            if let Some(last) = active.take() {
                if let Err(err) = self.run_prefill_group_handoff_rank1(&last) {
                    self.discard_prefill_group(&last);
                    return Err(internal(err));
                }
                self.finish_prefill_group(last, committed_in_call, &mut outcomes)?;
            }
            self.target.drain_streams().map_err(internal)?;
            Ok(())
        })();
        if let Err(err) = exec {
            let _ = self.target.drain_streams();
            if let Some(rem) = active.take() {
                self.discard_prefill_group(&rem);
            }
            return Err(err);
        }
        Ok(outcomes)
    }

    fn prefill_single_terminal_fast(
        &mut self,
        input: &BatchPrefillInput<'_, Slot>,
        committed_in_call: &mut bool,
    ) -> Result<BatchPrefillOutcome, ApiError> {
        let slot = input.slot;
        let past = self.cache.committed(slot).map_err(internal)?.len();
        self.prefill_ids_buf.clear();
        self.prefill_ids_buf
            .extend(input.token_ids.iter().map(|&t| t as u32));
        let rows = self.prefill_ids_buf.len();
        let ticket = self
            .cache
            .begin_prefill(&mut self.target, slot, &self.prefill_ids_buf)
            .map_err(internal)?;
        let greedy = self.is_unpenalized_greedy(slot);
        let out_res = self
            .cache
            .target(ticket)
            .map_err(|e| e.to_string())
            .and_then(|plan| self.target.prefill_single_terminal(&plan, greedy));
        let token_res = out_res.and_then(|res| match res {
            Ok(tok) => Ok(tok),
            Err(logits) => Ok(head(&logits)?.sample(
                &self.session(slot).sampler,
                (past + rows) as u64,
                &[],
            )),
        });
        let token = match token_res {
            Ok(t) => t,
            Err(err) => {
                let _ = self.cache.discard(ticket);
                return Err(internal(err));
            }
        };
        self.commit_attempts = self.commit_attempts.wrapping_add(1);
        if let Err(err) = self.cache.finish(&mut self.target, ticket, Decision::Prefill) {
            let _ = self.cache.discard(ticket);
            self.poisoned = true;
            return Err(internal(err));
        }
        *committed_in_call = true;
        if self.session(slot).retain_at.last() == Some(&(past + rows)) {
            let work = self
                .profiling
                .work(slot, Phase::Prefill, None)
                .map_err(internal)?;
            if let Err(err) = self.retain_prefill_cut(slot, &work) {
                self.poisoned = true;
                return Err(err);
            }
        }
        self.record_prefill_step(slot, rows, None, token);
        let mtp = self.target.has_drafter();
        let (next_token, drafts) =
            self.prefill_proposal(slot, token, None, mtp && input.want_drafts)?;
        Ok(BatchPrefillOutcome { next_token, drafts })
    }
}

const SHORT_PREFILL_MAX_TOKENS: usize = 128;
const SHORT_PREFILL_MAX_SLOTS: usize = 8;
const SHORT_PREFILL_MAX_ROWS: usize = 512;

struct BatchPrefillTicket {
    slot: Slot,
    ticket: Ticket,
    past: usize,
    rows: usize,
    next: Option<i64>,
    want_drafts: bool,
}

impl<T: Target, P: Profiling> BatchBackend for Backend<T, P> {
    type Slot = Slot;
    fn slots(&self) -> usize {
        if self.poisoned {
            0
        } else {
            self.cache.layout().slots()
        }
    }
    fn attach_request(&mut self, slot: Slot, id: u64, prompt: &[i64], sampling: Sampling) {
        self.profiling.attach(slot, id);
        let _timing = self.profiling.wall(slot, "request_attach");
        // The common scheduler only arms sampled requests. Hy4 greedy requests
        // can also carry penalties and must start with this reply's own history.
        if sampling.is_greedy() {
            self.session_mut(slot).sampler = SlotSampler::new(sampling, prompt.len() as u64);
        }
        let actual = *self.session(slot).sampler.sampling();
        let record = self
            .trace
            .as_ref()
            .map(|trace| trace.begin(id, slot.index(), prompt, actual));
        self.session_mut(slot).trace = record;
    }
    fn finish_request(&mut self, slot: Slot) -> Result<(), ApiError> {
        self.check_healthy()?;
        let _timing = self.profiling.wall(slot, "request_finish");
        let record = self.session_mut(slot).trace.take();
        let k = self.draft_count();
        let logged = match (self.trace.as_mut(), record) {
            (Some(trace), Some(record)) => trace
                .finish(record, k, self.verification, self.profiling.nvtx_enabled())
                .map_err(internal),
            _ => Ok(()),
        };
        let released = self.release(slot);
        logged.and(released)
    }
    fn validate_prompt(&self, prompt: &[i64]) -> Result<(), ApiError> {
        validate_ids(prompt)
    }
    fn admit(&mut self) -> Result<Slot, ApiError> {
        self.open(&[]).map(|(slot, _)| slot)
    }
    fn admit_prompt(&mut self, ids: &[i64]) -> Result<(Slot, usize), ApiError> {
        if self.prefixes == 0 {
            return self.open(&[]);
        }
        let prompt: Vec<_> = ids.iter().map(|&id| id as u32).collect();
        self.open(&prompt)
    }
    fn fork(&mut self, source: Slot) -> Result<Slot, ApiError> {
        self.check_healthy()?;
        let slot = self
            .cache
            .fork(&mut self.target, source)
            .map_err(internal)?;
        self.sessions[slot.index()] = Some(Session {
            sampler: SlotSampler::new(Sampling::GREEDY, 0),
            retain_at: vec![],
            trace: None,
            draft: None,
        });
        Ok(slot)
    }
    fn release(&mut self, slot: Slot) -> Result<(), ApiError> {
        if self.poisoned && self.sessions[slot.index()].is_none() {
            return Ok(());
        }
        match self.cache.cancel(slot).map_err(internal)? {
            Cancellation::Released => {
                self.sessions[slot.index()] = None;
                Ok(())
            }
            Cancellation::AwaitCompletion(_) => {
                Err(internal("release before resident work drained"))
            }
        }
    }
    fn set_sampling(
        &mut self,
        slot: Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        self.check_healthy()?;
        self.session_mut(slot).sampler = SlotSampler::new(sampling, reply_start as u64);
        Ok(())
    }
    fn prefill_chunk(&mut self, slot: Slot, ids: &[i64]) -> Result<i32, ApiError> {
        self.prefill_chunk_with_next(slot, ids, None)
    }
    fn prefill_chunk_with_next(
        &mut self,
        slot: Slot,
        ids: &[i64],
        next: Option<i64>,
    ) -> Result<i32, ApiError> {
        self.batch(std::iter::once(slot), |backend| {
            backend.prefill(slot, ids, next)
        })
    }
    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let mtp = self.target.has_drafter();
        self.batch(inputs.iter().map(|i| i.slot), |backend| {
            let max_rows = backend
                .cache
                .layout()
                .max_stage_rows()
                .min(SHORT_PREFILL_MAX_ROWS);
            let batch_short = backend.can_batch_short_prefill();
            let mut outcomes = Vec::with_capacity(inputs.len());
            let mut i = 0usize;
            while i < inputs.len() {
                if batch_short {
                    let mut seen = std::collections::HashSet::new();
                    let mut j = i;
                    while j < inputs.len()
                        && seen.insert(inputs[j].slot.index())
                        && backend.eligible_short_prefill_item(&inputs[j], max_rows)
                    {
                        j += 1;
                    }
                    if j - i >= 2 {
                        let mut committed = false;
                        let batch_out =
                            backend.prefill_short_batch_overlapped(&inputs[i..j], &mut committed)?;
                        outcomes.extend(batch_out);
                        i = j;
                        continue;
                    }
                }
                let input = &inputs[i];
                if backend.overlap_prefill
                    && i + 1 < inputs.len()
                    && input.slot.index() != inputs[i + 1].slot.index()
                    && backend.single_prefill_ticket(input)?
                    && backend.single_prefill_ticket(&inputs[i + 1])?
                {
                    let pair = [input, &inputs[i + 1]];
                    let tokens = backend.prefill_pair(pair)?;
                    for (input, token) in pair.into_iter().zip(tokens) {
                        let (next_token, drafts) = backend.prefill_proposal(
                            input.slot,
                            token,
                            input.next_first,
                            mtp && input.want_drafts,
                        )?;
                        outcomes.push(BatchPrefillOutcome { next_token, drafts });
                    }
                    i += 2;
                } else {
                    let (next_token, drafts) = backend.prefill_and_propose(
                        input.slot,
                        input.token_ids,
                        input.next_first,
                        mtp && input.want_drafts,
                    )?;
                    outcomes.push(BatchPrefillOutcome { next_token, drafts });
                    i += 1;
                }
            }
            Ok(outcomes)
        })
    }
    fn prefill_overlap_enabled(&self) -> bool {
        self.target.supports_fast_batch()
    }
    fn prefill_staged(&self) -> bool {
        self.staged_prefill.is_some()
    }
    fn prefill_overlapped(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Slot>],
        _flattened: bool,
    ) -> Result<(), ApiError> {
        self.check_healthy()?;
        if inputs.is_empty() {
            return Ok(());
        }
        // Single-terminal fast path (e.g. warm-prefix short tail): avoids inter-rank host sync
        // and uses 2-stage GPU argmax for unpenalized greedy requests.
        if self.staged_prefill.is_none()
            && inputs.len() == 1
            && inputs[0].next_first.is_none()
            && self.target.supports_single_terminal_prefill()
            && !self.trace.as_ref().is_some_and(|t| t.experts)
            && self.single_prefill_ticket(&inputs[0])?
        {
            let mut committed = false;
            match self.prefill_single_terminal_fast(&inputs[0], &mut committed) {
                Ok(out) => {
                    self.staged_prefill = Some(StagedPrefill::Ready(vec![out]));
                    return Ok(());
                }
                Err(err) => {
                    if committed {
                        self.poisoned = true;
                    }
                    return Err(err);
                }
            }
        }
        let max_rows = self
            .cache
            .layout()
            .max_stage_rows()
            .min(SHORT_PREFILL_MAX_ROWS);
        let batch_short = self.can_batch_short_prefill();
        let mut call_outcomes = Vec::with_capacity(inputs.len());
        let mut prev_from_this_call = false;
        let mut prev_is_input_tail = false;
        let mut committed_in_call = false;
        let result = (|| -> Result<(), ApiError> {
            let mut idx = 0usize;
            while idx < inputs.len() {
                if batch_short && inputs.len() - idx >= 2 {
                    let staged_slot = match &self.staged_prefill {
                        Some(StagedPrefill::Rank0 { slot, .. }) => Some(*slot),
                        _ => None,
                    };
                    let mut seen = std::collections::HashSet::new();
                    let mut end_idx = idx;
                    while end_idx < inputs.len()
                        && staged_slot != Some(inputs[end_idx].slot)
                        && seen.insert(inputs[end_idx].slot.index())
                        && self.eligible_short_prefill_item(&inputs[end_idx], max_rows)
                    {
                        end_idx += 1;
                    }
                    if end_idx - idx >= 2 {
                        if let Some(prev) = self.staged_prefill.take() {
                            if let StagedPrefill::Rank0 {
                                slot,
                                ticket,
                                past,
                                rows,
                                next,
                                want_drafts,
                                ..
                            } = prev
                            {
                                let out = self.drain_staged_rank0(
                                    slot,
                                    ticket,
                                    past,
                                    rows,
                                    next,
                                    want_drafts,
                                )?;
                                if prev_from_this_call {
                                    committed_in_call = true;
                                }
                                if prev_is_input_tail {
                                    call_outcomes.push(out);
                                }
                            }
                        }
                        prev_from_this_call = false;
                        prev_is_input_tail = false;
                        let batch_out = self.prefill_short_batch_overlapped(
                            &inputs[idx..end_idx],
                            &mut committed_in_call,
                        )?;
                        call_outcomes.extend(batch_out);
                        idx = end_idx;
                        continue;
                    }
                }
                let input = &inputs[idx];
                idx += 1;
                if input.token_ids.is_empty() {
                    if let Some(prev) = self.staged_prefill.take() {
                        if let StagedPrefill::Rank0 {
                            slot,
                            ticket,
                            past,
                            rows,
                            next,
                            want_drafts,
                            ..
                        } = prev
                        {
                            let out = self
                                .drain_staged_rank0(slot, ticket, past, rows, next, want_drafts)?;
                            if prev_from_this_call {
                                committed_in_call = true;
                            }
                            if prev_is_input_tail {
                                call_outcomes.push(out);
                            }
                        }
                    }
                    prev_from_this_call = false;
                    prev_is_input_tail = false;
                    let mtp = self.target.has_drafter();
                    let (next_token, drafts) = self.prefill_and_propose(
                        input.slot,
                        input.token_ids,
                        input.next_first,
                        mtp && input.want_drafts,
                    )?;
                    committed_in_call = true;
                    call_outcomes.push(BatchPrefillOutcome { next_token, drafts });
                    continue;
                }
                let start = match &self.staged_prefill {
                    Some(StagedPrefill::Rank0 {
                        slot, past, rows, ..
                    }) if *slot == input.slot => *past + *rows,
                    _ => self.cache.committed(input.slot).map_err(internal)?.len(),
                };
                let end = start + input.token_ids.len();
                let interior_marks: Vec<usize> = self
                    .session(input.slot)
                    .retain_at
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&cut| cut > start && cut < end)
                    .map(|cut| cut - start)
                    .collect();
                let mut consumed = 0usize;
                for mark in interior_marks {
                    let sub_next = Some(input.token_ids[mark]);
                    self.pipeline_subchunk(
                        input.slot,
                        &input.token_ids[consumed..mark],
                        sub_next,
                        false,
                        prev_from_this_call,
                        &mut committed_in_call,
                        prev_is_input_tail.then_some(&mut call_outcomes),
                    )?;
                    prev_from_this_call = true;
                    prev_is_input_tail = false;
                    consumed = mark;
                }
                self.pipeline_subchunk(
                    input.slot,
                    &input.token_ids[consumed..],
                    input.next_first,
                    input.want_drafts,
                    prev_from_this_call,
                    &mut committed_in_call,
                    prev_is_input_tail.then_some(&mut call_outcomes),
                )?;
                prev_from_this_call = true;
                prev_is_input_tail = true;
            }
            if let Some(StagedPrefill::Rank0 { prior_outcomes, .. }) = &mut self.staged_prefill {
                *prior_outcomes = call_outcomes;
            } else {
                self.staged_prefill = Some(StagedPrefill::Ready(call_outcomes));
            }
            Ok(())
        })();
        if let Err(err) = result {
            if committed_in_call {
                self.poisoned = true;
            }
            return Err(err);
        }
        Ok(())
    }
    fn prefill_drain(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let Some(staged) = self.staged_prefill.take() else {
            return Ok(Vec::new());
        };
        match staged {
            StagedPrefill::Ready(outcomes) => Ok(outcomes),
            StagedPrefill::Rank0 {
                slot,
                ticket,
                past,
                rows,
                next,
                want_drafts,
                mut prior_outcomes,
            } => {
                let out = self.drain_staged_rank0(slot, ticket, past, rows, next, want_drafts)?;
                prior_outcomes.push(out);
                Ok(prior_outcomes)
            }
        }
    }
    fn decode_step(
        &mut self,
        inputs: &[(Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        let plan: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, &(slot, anchor))| Input {
                slot,
                anchor,
                forced: forced_rows_of(forced, i),
                drafts: None,
            })
            .collect();
        Ok(self
            .rounds(&plan)?
            .into_iter()
            .map(|out| {
                (
                    out.emitted[0],
                    out.replaced.first().map(|(_, token)| *token),
                )
            })
            .collect())
    }
    fn draft_count(&self) -> usize {
        if self.target.has_drafter() { SLOTS } else { 0 }
    }
    fn prefill_chunk_mtp(
        &mut self,
        slot: Slot,
        ids: &[i64],
        next: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        self.batch(std::iter::once(slot), |backend| {
            backend.prefill_and_propose(slot, ids, next, want_drafts)
        })
    }
    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        if forced.iter().any(|f| !f.is_empty()) || stop.remaining.len() != inputs.len() {
            return Err(internal(
                "unexpected forced DFly2 row or missing per-request output budget",
            ));
        }
        let plan: Vec<_> = inputs
            .iter()
            .zip(&stop.remaining)
            .map(|((slot, anchor, drafts), &remaining)| Input {
                slot: *slot,
                anchor: *anchor,
                forced: &[],
                drafts: Some((drafts.as_slice(), remaining)),
            })
            .collect();
        self.rounds(&plan)
    }
    fn decode_pipeline_enabled(&self) -> bool {
        let capture = self.trace.as_ref().is_some_and(|t| t.experts);
        !self.poisoned
            && self.pipeline
            && !capture
            && !self.target.has_drafter()
            && self.target.supports_decode_pipeline()
    }
    fn decode_pipeline_pending(&self) -> bool {
        self.staged_decode.is_some()
    }
    fn decode_step_pipelined(
        &mut self,
        inputs: &[BatchDecodeInput<Self::Slot>],
    ) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        self.decode_step_pipelined_impl(inputs)
    }
    fn decode_pipeline_drain(&mut self) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        self.decode_pipeline_drain_impl()
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use crate::hy4_cache::CacheLayout;

    #[derive(Default)]
    struct PipelineTarget {
        events: Vec<String>,
        split_pair: bool,
        decode_pipeline: bool,
        batched_prefill: bool,
        single_terminal_prefill: bool,
        deterministic_by_token: bool,
        inflight_b_tokens: Vec<Vec<i32>>,
        rank0_staged_tokens: Vec<(usize, Vec<i32>)>,
        rank1_inflight_tokens: Vec<(usize, Vec<i32>)>,
        next_token: i32,
        fail_next_handoff: bool,
        fail_next_rank1_head: bool,
    }

    impl PipelineTarget {
        fn logits_for(token: i32) -> Vec<f32> {
            let mut out = vec![-100.0f32; VOCAB];
            out[token as usize] = 5.0;
            out
        }

        fn predict_row(&self, plan: &TargetPlan<'_>) -> Vec<i32> {
            if self.deterministic_by_token {
                plan.rows()
                    .iter()
                    .map(|row| {
                        // Deterministic per-token progression independent of slot/group,
                        // emitting EOS when input hits a sentinel so uneven termination works.
                        if row.token == 9000 {
                            EOS as i32
                        } else {
                            ((row.token as i32) + 17) % 8000 + 100
                        }
                    })
                    .collect()
            } else {
                vec![(plan.slot_index() as i32) + 100; plan.rows().len()]
            }
        }
    }

    impl CacheIo for PipelineTarget {
        fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
            if !ops.is_empty() {
                self.events.push(format!("copy:{}", ops.len()));
            }
            Ok(())
        }
    }

    impl Target for PipelineTarget {
        fn supports_fast_batch(&self) -> bool {
            true
        }
        fn forward<G>(
            &mut self,
            plan: &TargetPlan<'_>,
            _head: HeadRows,
            _independent_q1: bool,
            _enter: impl FnMut(Ticket, usize) -> G,
        ) -> Result<Vec<f32>, String> {
            self.events.push("serial_forward".into());
            let tok = if self.deterministic_by_token {
                self.predict_row(plan)[0]
            } else {
                self.next_token
            };
            Ok(Self::logits_for(tok))
        }
        fn forward_batch(
            &mut self,
            plans: &[&TargetPlan<'_>],
            greedy_argmax: bool,
        ) -> Result<BatchHeadOut, String> {
            self.events
                .push(format!("batch:{}:greedy={greedy_argmax}", plans.len()));
            if greedy_argmax {
                Ok(BatchHeadOut::Argmax(
                    plans.iter().map(|p| self.predict_row(p)).collect(),
                ))
            } else {
                Ok(BatchHeadOut::Logits(
                    plans
                        .iter()
                        .map(|p| Self::logits_for(self.predict_row(p)[0]))
                        .collect(),
                ))
            }
        }
        fn forward_batch_pair(
            &mut self,
            group_a: &[&TargetPlan<'_>],
            group_b: &[&TargetPlan<'_>],
            greedy_a: bool,
            greedy_b: bool,
        ) -> Result<[BatchHeadOut; 2], String> {
            self.events.push(format!(
                "pair:{}+{}:g={greedy_a},{greedy_b}",
                group_a.len(),
                group_b.len()
            ));
            let make = |group: &[&TargetPlan<'_>], greedy: bool| {
                if greedy {
                    BatchHeadOut::Argmax(group.iter().map(|p| self.predict_row(p)).collect())
                } else {
                    BatchHeadOut::Logits(
                        group
                            .iter()
                            .map(|p| Self::logits_for(self.predict_row(p)[0]))
                            .collect(),
                    )
                }
            };
            Ok([make(group_a, greedy_a), make(group_b, greedy_b)])
        }
        fn forward_batch_pair_begin(
            &mut self,
            group_a: &[&TargetPlan<'_>],
            group_b: &[&TargetPlan<'_>],
            greedy_a: bool,
            greedy_b: bool,
        ) -> Result<BatchPairBegin, String> {
            if !self.split_pair {
                return self
                    .forward_batch_pair(group_a, group_b, greedy_a, greedy_b)
                    .map(BatchPairBegin::Completed);
            }
            self.events.push(format!(
                "pair_begin:{}+{}:g={greedy_a},{greedy_b}",
                group_a.len(),
                group_b.len()
            ));
            let out_a = if greedy_a {
                BatchHeadOut::Argmax(
                    group_a
                        .iter()
                        .map(|p| vec![(p.slot_index() as i32) + 100; p.rows().len()])
                        .collect(),
                )
            } else {
                BatchHeadOut::Logits(
                    group_a
                        .iter()
                        .map(|p| Self::logits_for((p.slot_index() as i32) + 100))
                        .collect(),
                )
            };
            self.inflight_b_tokens = group_b
                .iter()
                .map(|p| vec![(p.slot_index() as i32) + 100; p.rows().len()])
                .collect();
            Ok(BatchPairBegin::GroupBInflight(out_a))
        }
        fn forward_batch_pair_finish(
            &mut self,
            group_b_rows: &[usize],
            greedy_b: bool,
        ) -> Result<BatchHeadOut, String> {
            self.events.push(format!(
                "pair_finish:{}:g={greedy_b}",
                group_b_rows.len()
            ));
            let tokens = std::mem::take(&mut self.inflight_b_tokens);
            assert_eq!(tokens.len(), group_b_rows.len());
            if greedy_b {
                Ok(BatchHeadOut::Argmax(tokens))
            } else {
                Ok(BatchHeadOut::Logits(
                    tokens
                        .into_iter()
                        .map(|t| Self::logits_for(t[0]))
                        .collect(),
                ))
            }
        }
        fn supports_decode_pipeline(&self) -> bool {
            self.decode_pipeline
        }
        fn forward_batch_rank0_async(&mut self, plans: &[&TargetPlan<'_>]) -> Result<(), String> {
            assert!(
                self.rank0_staged_tokens.is_empty(),
                "GPU 0 staging overwritten before handoff"
            );
            self.events.push(format!("r0_async:{}", plans.len()));
            self.rank0_staged_tokens = plans
                .iter()
                .map(|p| (p.slot_index(), self.predict_row(p)))
                .collect();
            Ok(())
        }
        fn forward_batch_handoff_and_rank1_async(
            &mut self,
            plans: &[&TargetPlan<'_>],
        ) -> Result<(), String> {
            assert!(
                self.rank1_inflight_tokens.is_empty(),
                "GPU 1 overwritten before previous head read"
            );
            let staged = std::mem::take(&mut self.rank0_staged_tokens);
            assert_eq!(staged.len(), plans.len());
            for ((slot_idx, _), p) in staged.iter().zip(plans) {
                assert_eq!(*slot_idx, p.slot_index(), "handoff slot mismatch");
            }
            self.events.push(format!("handoff_r1_async:{}", plans.len()));
            self.rank1_inflight_tokens = staged;
            Ok(())
        }
        fn forward_batch_rank1_head(
            &mut self,
            row_counts: &[usize],
            greedy: bool,
        ) -> Result<BatchHeadOut, String> {
            self.events
                .push(format!("r1_head:{}:g={greedy}", row_counts.len()));
            let tokens = std::mem::take(&mut self.rank1_inflight_tokens);
            if self.fail_next_rank1_head {
                self.fail_next_rank1_head = false;
                return Err("injected rank1 head failure".into());
            }
            assert_eq!(tokens.len(), row_counts.len());
            let rows: Vec<Vec<i32>> = tokens.into_iter().map(|(_, t)| t).collect();
            if greedy {
                Ok(BatchHeadOut::Argmax(rows))
            } else {
                Ok(BatchHeadOut::Logits(
                    rows.into_iter().map(|t| Self::logits_for(t[0])).collect(),
                ))
            }
        }
        fn supports_batched_prefill(&self) -> bool {
            self.batched_prefill
        }
        fn forward_batch_rank1_last_head(
            &mut self,
            row_counts: &[usize],
            want_head: &[bool],
            greedy: bool,
        ) -> Result<BatchHeadOut, String> {
            self.events.push(format!(
                "r1_last_head:{}:g={greedy}",
                row_counts.len()
            ));
            let tokens = std::mem::take(&mut self.rank1_inflight_tokens);
            if self.fail_next_rank1_head {
                self.fail_next_rank1_head = false;
                return Err("injected rank1 last-head failure".into());
            }
            assert_eq!(tokens.len(), row_counts.len());
            assert_eq!(want_head.len(), row_counts.len());
            for ((_, t), &r) in tokens.iter().zip(row_counts) {
                assert_eq!(t.len(), r);
            }
            if greedy {
                Ok(BatchHeadOut::Argmax(
                    tokens
                        .into_iter()
                        .zip(want_head)
                        .map(|((_, t), &want)| if want { vec![*t.last().unwrap()] } else { Vec::new() })
                        .collect(),
                ))
            } else {
                Ok(BatchHeadOut::Logits(
                    tokens
                        .into_iter()
                        .zip(want_head)
                        .map(|((_, t), &want)| {
                            if want {
                                Self::logits_for(*t.last().unwrap())
                            } else {
                                Vec::new()
                            }
                        })
                        .collect(),
                ))
            }
        }
        fn supports_single_terminal_prefill(&self) -> bool {
            self.single_terminal_prefill
        }
        fn prefill_single_terminal(
            &mut self,
            plan: &TargetPlan<'_>,
            greedy: bool,
        ) -> Result<Result<i32, Vec<f32>>, String> {
            self.events.push(format!(
                "single_terminal:s{}:r{}:g={greedy}",
                plan.slot_index(),
                plan.rows().len()
            ));
            let tok = if self.deterministic_by_token {
                *self.predict_row(plan).last().unwrap()
            } else {
                self.next_token
            };
            if greedy {
                Ok(Ok(tok))
            } else {
                Ok(Err(Self::logits_for(tok)))
            }
        }
        fn prefill_rank0_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
            self.events.push(format!(
                "r0:s{}:r{}",
                plan.slot_index(),
                plan.rows().len()
            ));
            Ok(())
        }
        fn prefill_prepare_rank1_engrams(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
            self.events.push(format!(
                "prep_r1_engram:s{}:r{}",
                plan.slot_index(),
                plan.rows().len()
            ));
            Ok(())
        }
        fn prefill_handoff_async(&mut self, rows: usize) -> Result<(), String> {
            if self.fail_next_handoff {
                self.fail_next_handoff = false;
                return Err("injected handoff failure".into());
            }
            self.events.push(format!("handoff_async:{rows}"));
            Ok(())
        }
        fn prefill_handoff_finish(&mut self, rows: usize) -> Result<(), String> {
            self.events.push(format!("handoff_sync:{rows}"));
            Ok(())
        }
        fn prefill_rank1_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
            self.events.push(format!(
                "r1_async:s{}:r{}",
                plan.slot_index(),
                plan.rows().len()
            ));
            Ok(())
        }
        fn prefill_rank1_drain(
            &mut self,
            plan: &TargetPlan<'_>,
            head: HeadRows,
        ) -> Result<Vec<f32>, String> {
            self.events.push(format!(
                "r1_drain:s{}:r{}:{head:?}",
                plan.slot_index(),
                plan.rows().len()
            ));
            let tok = if self.deterministic_by_token {
                let rows = self.predict_row(plan);
                *rows.last().unwrap()
            } else {
                self.next_token
            };
            match head {
                HeadRows::None => Ok(Vec::new()),
                HeadRows::Last => Ok(Self::logits_for(tok)),
                HeadRows::All => Ok(vec![0.0; plan.rows().len() * VOCAB]),
            }
        }
        fn drain_streams(&mut self) -> Result<(), String> {
            self.rank0_staged_tokens.clear();
            self.rank1_inflight_tokens.clear();
            self.events.push("drain_streams".into());
            Ok(())
        }
        fn forward_pair<G>(
            &mut self,
            _a: &TargetPlan<'_>,
            _b: &TargetPlan<'_>,
            _head: HeadRows,
            _independent_q1: bool,
            _enter: impl FnMut(Ticket, usize) -> G,
        ) -> Result<([Vec<f32>; 2], [[usize; 2]; 2]), String> {
            unreachable!("not used")
        }
        fn forward_prefill_pair<G>(
            &mut self,
            _a: &TargetPlan<'_>,
            _b: &TargetPlan<'_>,
            _heads: [HeadRows; 2],
            _enter: impl FnMut(Ticket, usize) -> G,
        ) -> Result<PairedForward, String> {
            unreachable!("not used")
        }
        fn copy_scoped<G>(
            &mut self,
            ops: &[CopyOp],
            _enter: impl FnMut(usize) -> G,
        ) -> Result<(), String> {
            self.copy(ops)
        }
        fn restored_head(&mut self, _past: &Committed<'_>) -> Result<Vec<f32>, String> {
            Ok(Self::logits_for(self.next_token))
        }
        fn has_drafter(&self) -> bool {
            false
        }
        fn set_routing_trace(&mut self, _enabled: bool) {}
        fn take_routing_trace(&mut self, _ticket: Ticket) -> Option<Vec<Vec<u16>>> {
            None
        }
        fn propose(
            &mut self,
            _past: &Committed<'_>,
            _anchor: i32,
            _sampling: Sampling,
        ) -> Result<DraftBlock, String> {
            unreachable!("no drafter")
        }
    }

    fn make_backend(slots: usize, prefixes: usize, chunk: usize) -> Backend<PipelineTarget> {
        let layout = CacheLayout::new(16_384, slots, prefixes, chunk).unwrap();
        let bytes = layout.device_bytes();
        let cache = CacheStore::new(layout, bytes).unwrap();
        let target = PipelineTarget {
            next_token: 42,
            ..PipelineTarget::default()
        };
        Backend::new(
            target,
            cache,
            prefixes,
            true,
            VerificationPolicy::PlainQ1,
            None,
            (),
        )
    }

    #[test]
    fn prefill_overlapped_defers_handoff_and_pipelines_interior_prefix_retain_cut() {
        // Prompt of 300 tokens with prefixes=2 -> PAGE=64 -> retain_at = [256].
        // Chunks of 128: [0..128], [128..256], [256..300] (exact boundary) and
        // also test 300 tokens with chunks of 200: [0..200], [200..300] (interior cut at 256!).
        let mut backend = make_backend(16, 2, 200);
        let prompt: Vec<i64> = (10..310).collect();
        let (slot, cached) = backend.admit_prompt(&prompt).unwrap();
        assert_eq!(cached, 0);
        assert_eq!(backend.session(slot).retain_at, vec![256]);

        // Chunk 0: 0..200 -> launches Rank 0 + prepares Rank 1 engrams, returns WITHOUT handoff!
        backend
            .prefill_overlapped(
                &[BatchPrefillInput {
                    slot,
                    token_ids: &prompt[..200],
                    next_first: Some(prompt[200]),
                    want_drafts: false,
                }],
                true,
            )
            .unwrap();
        assert!(backend.prefill_staged());
        assert_eq!(
            backend.target.events,
            vec!["r0:s0:r200", "prep_r1_engram:s0:r200"]
        );
        backend.target.events.clear();

        // Chunk 1: 200..300 spans interior retain_at cut at 256 -> split into 200..256 (56 rows)
        // overlapped with Chunk 0 Rank 1, then 256..300 (44 rows) overlapped with 200..256 Rank 1!
        backend
            .prefill_overlapped(
                &[BatchPrefillInput {
                    slot,
                    token_ids: &prompt[200..300],
                    next_first: None,
                    want_drafts: false,
                }],
                true,
            )
            .unwrap();
        let evs = &backend.target.events;
        assert!(
            !evs.iter().any(|e| e == "serial_forward"),
            "must never fall back to serial forward: {evs:?}"
        );
        // Verify exact overlap order:
        // handoff(200) -> r1_async(200) -> r0(56) -> handoff(56) -> r1_async(56) -> r0(44)
        let stages: Vec<&str> = evs
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            stages,
            vec![
                "handoff_async:200",
                "r1_async:s0:r200",
                "r0:s0:r56",
                "handoff_async:56",
                "r1_async:s0:r56",
                "r0:s0:r44",
            ]
        );
        // Prefix cut at 256 was retained automatically when 56-row subchunk committed!
        assert!(backend.session(slot).retain_at.is_empty());
        assert_eq!(backend.cache.retained(), 1);

        backend.target.events.clear();
        let outcomes = backend.prefill_drain().unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].next_token, 42);
        let drain_stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(drain_stages, vec!["handoff_async:44", "r1_drain:s0:r44:Last"]);
        assert_eq!(backend.cache.committed(slot).unwrap().len(), 300);
    }

    #[test]
    fn prefill_overlapped_pipelines_multi_request_batches_in_order() {
        let mut backend = make_backend(16, 0, 128);
        let s0 = backend.admit().unwrap();
        let s1 = backend.admit().unwrap();
        let s2 = backend.admit().unwrap();
        let p0 = vec![11i64; 64];
        let p1 = vec![22i64; 32];
        let p2 = vec![33i64; 48];
        // s0 is mid-prompt, s1 is terminal, s2 is terminal -> all 3 pipeline cleanly!
        backend
            .prefill_overlapped(
                &[
                    BatchPrefillInput {
                        slot: s0,
                        token_ids: &p0,
                        next_first: Some(99),
                        want_drafts: false,
                    },
                    BatchPrefillInput {
                        slot: s1,
                        token_ids: &p1,
                        next_first: None,
                        want_drafts: false,
                    },
                    BatchPrefillInput {
                        slot: s2,
                        token_ids: &p2,
                        next_first: None,
                        want_drafts: false,
                    },
                ],
                true,
            )
            .unwrap();
        let outcomes = backend.prefill_drain().unwrap();
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0].next_token, 99);
        assert_eq!(outcomes[1].next_token, 42);
        assert_eq!(outcomes[2].next_token, 42);
        assert!(
            !backend
                .target
                .events
                .iter()
                .any(|e| e == "serial_forward")
        );
    }

    #[test]
    fn split_phase_c16_batch_pair_commits_group_a_before_finishing_group_b() {
        let mut backend = make_backend(16, 0, 64);
        backend.target.split_pair = true;
        let mut slots = Vec::with_capacity(16);
        for i in 0..16 {
            let slot = backend.admit().unwrap();
            // Prefill 1 token so slots are ready for decode.
            let _ = backend.prefill_chunk(slot, &[10 + i as i64]).unwrap();
            if i == 0 {
                // Make slot 0 sampled while slots 1..16 stay greedy!
                backend
                    .set_sampling(
                        slot,
                        Sampling {
                            temperature: 0.7,
                            ..Sampling::GREEDY
                        },
                        1,
                    )
                    .unwrap();
            }
            slots.push(slot);
        }
        backend.target.events.clear();
        let inputs: Vec<(Slot, i64)> = slots
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, 20 + i as i64))
            .collect();
        let emitted = backend.decode_step(&inputs, &[]).unwrap();
        assert_eq!(emitted.len(), 16);
        // Every slot i returned token (100 + i) in exact caller order despite A/B regrouping!
        for (i, &(tok, replaced)) in emitted.iter().enumerate() {
            assert_eq!(tok, 100 + i as i32, "slot {i}");
            assert_eq!(replaced, None);
        }
        let begin_pos = backend
            .target
            .events
            .iter()
            .position(|e| e == "pair_begin:8+8:g=true,false")
            .expect("balanced 8+8 with greedy Group A");
        let finish_pos = backend
            .target
            .events
            .iter()
            .position(|e| e == "pair_finish:8:g=false")
            .expect("split finish for Group B");
        // Group A's cache commit copies ran AFTER pair_begin and BEFORE pair_finish!
        assert!(
            backend.target.events[begin_pos + 1..finish_pos]
                .iter()
                .any(|e| e.starts_with("copy:")),
            "Group A commit must overlap before Group B finishes: {:?}",
            backend.target.events
        );
    }

    #[test]
    fn continuous_decode_pipeline_overlaps_c16_ab_groups_with_zero_bubble_and_exact_tokens() {
        let mut backend = make_backend(16, 0, 64);
        backend.target.decode_pipeline = true;
        backend.target.deterministic_by_token = true;
        assert!(backend.decode_pipeline_enabled());
        assert!(!backend.decode_pipeline_pending());

        let mut slots = Vec::with_capacity(16);
        let mut anchors = Vec::with_capacity(16);
        for i in 0..16 {
            let slot = backend.admit().unwrap();
            let first = backend.prefill_chunk(slot, &[10 + (i as i64) * 3]).unwrap();
            if i == 0 {
                // Slot 0 sampled (Group A non-greedy), Group B pure greedy!
                backend
                    .set_sampling(
                        slot,
                        Sampling {
                            temperature: 0.7,
                            ..Sampling::GREEDY
                        },
                        1,
                    )
                    .unwrap();
            }
            slots.push(slot);
            anchors.push(i64::from(first));
        }

        let predict = |tok: i64| ((tok as i32) + 17) % 8000 + 100;
        let make_inputs = |range: std::ops::Range<usize>, cur: &[i64], force_first: Option<i32>| {
            range
                .enumerate()
                .map(|(j, i)| BatchDecodeInput {
                    slot: slots[i],
                    token: cur[i],
                    forced: if j == 0 { force_first } else { None },
                })
                .collect::<Vec<_>>()
        };

        // Opening fill: Group A (slots 0..8) launched async on GPU 0, returns empty.
        backend.target.events.clear();
        let out_fill = backend
            .decode_step_pipelined(&make_inputs(0..8, &anchors, Some(777)))
            .unwrap();
        assert!(out_fill.is_empty());
        assert!(backend.decode_pipeline_pending());
        let stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(stages, vec!["r0_async:8"]);

        // Step 1: Submit Group B (8..16) -> overlaps with Group A (0..8) on GPU 1!
        backend.target.events.clear();
        let expected_a0: Vec<i32> = (0..8).map(|i| predict(anchors[i])).collect();
        let out_a0 = backend
            .decode_step_pipelined(&make_inputs(8..16, &anchors, None))
            .unwrap();
        assert_eq!(out_a0.len(), 8);
        // Slot 0 had forced token 777 replacing its sampled token!
        assert_eq!(out_a0[0].next_token, 777);
        assert_eq!(out_a0[0].replaced, Some(expected_a0[0]));
        anchors[0] = 777;
        for i in 1..8 {
            assert_eq!(out_a0[i].next_token, expected_a0[i], "slot {i}");
            assert_eq!(out_a0[i].replaced, None);
            anchors[i] = i64::from(out_a0[i].next_token);
        }
        // Verify exact zero-bubble overlap order: handoff_r1_async(A) -> r0_async(B) -> r1_head(A)
        let stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            stages,
            vec!["handoff_r1_async:8", "r0_async:8", "r1_head:8:g=false"]
        );

        // Step 2: Submit Group A(t+1) -> overlaps with pure-greedy Group B(t) on GPU 1!
        backend.target.events.clear();
        let expected_b0: Vec<i32> = (8..16).map(|i| predict(anchors[i])).collect();
        let out_b0 = backend
            .decode_step_pipelined(&make_inputs(0..8, &anchors, None))
            .unwrap();
        assert_eq!(out_b0.len(), 8);
        for (j, i) in (8..16).enumerate() {
            assert_eq!(out_b0[j].next_token, expected_b0[j], "slot {i}");
            assert_eq!(out_b0[j].replaced, None);
            anchors[i] = i64::from(out_b0[j].next_token);
        }
        let stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            stages,
            vec!["handoff_r1_async:8", "r0_async:8", "r1_head:8:g=true"]
        );

        // Drain final staged Group A(t+1).
        backend.target.events.clear();
        let expected_a1: Vec<i32> = (0..8).map(|i| predict(anchors[i])).collect();
        let out_a1 = backend.decode_pipeline_drain().unwrap();
        assert!(!backend.decode_pipeline_pending());
        assert_eq!(out_a1.len(), 8);
        for i in 0..8 {
            assert_eq!(out_a1[i].next_token, expected_a1[i], "slot {i}");
        }
        let stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            stages,
            vec!["handoff_r1_async:8", "r1_head:8:g=false", "drain_streams"]
        );
        // Every slot can now be cleanly released.
        for slot in slots {
            backend.release(slot).unwrap();
        }
    }

    #[test]
    fn continuous_decode_pipeline_error_cleans_up_tickets_for_release() {
        let mut backend = make_backend(16, 0, 64);
        backend.target.decode_pipeline = true;
        backend.target.deterministic_by_token = true;
        let mut slots = Vec::with_capacity(8);
        let mut anchors = Vec::with_capacity(8);
        for i in 0..8 {
            let slot = backend.admit().unwrap();
            let first = backend.prefill_chunk(slot, &[100 + i as i64]).unwrap();
            slots.push(slot);
            anchors.push(i64::from(first));
        }
        let group_a: Vec<_> = (0..4)
            .map(|i| BatchDecodeInput {
                slot: slots[i],
                token: anchors[i],
                forced: None,
            })
            .collect();
        let group_b: Vec<_> = (4..8)
            .map(|i| BatchDecodeInput {
                slot: slots[i],
                token: anchors[i],
                forced: None,
            })
            .collect();
        assert!(backend.decode_step_pipelined(&group_a).unwrap().is_empty());
        assert!(backend.decode_pipeline_pending());
        // Inject failure during Group A's Rank 1 head read while Group B is staged on GPU 0.
        backend.target.fail_next_rank1_head = true;
        let err = backend.decode_step_pipelined(&group_b).unwrap_err();
        assert!(err.message.contains("injected rank1 head failure"));
        assert!(!backend.decode_pipeline_pending());
        assert!(backend.target.events.iter().any(|e| e == "drain_streams"));
        // All 8 slots (both Group A and Group B) had their cache tickets discarded cleanly!
        for slot in slots {
            backend.release(slot).unwrap();
        }
    }

    #[test]
    fn continuous_decode_pipeline_scheduler_e2e_c16_cancel_prefill_and_uneven_completion() {
        use super::super::super::engine::{BatchEvent, BatchedEngine, BatchedScheduler};
        use std::collections::BTreeMap;

        let make_engine = |pipelined: bool| {
            let mut backend = make_backend(16, 0, 64);
            backend.target.decode_pipeline = pipelined;
            backend.target.deterministic_by_token = true;
            BatchedScheduler::new(backend, 16, 64, 16_384, vec![EOS]).with_resident_slots(16)
        };

        let run_scenario = |pipelined: bool| -> (BTreeMap<u64, Vec<i32>>, BTreeMap<u64, bool>, usize) {
            let mut engine = make_engine(pipelined);
            for id in 1..=16u64 {
                let prompt = vec![20 + (id as i64) * 5, 40 + (id as i64) * 7];
                // Uneven reply lengths (2..=9) so groups shrink asynchronously!
                let max_tokens = 2 + (id as usize % 8);
                engine.submit(id, prompt, max_tokens).unwrap();
            }
            let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
            let mut finished: BTreeMap<u64, bool> = BTreeMap::new();
            let mut cancelled_once = false;
            let mut submitted_late = false;
            let mut steps = 0usize;
            while !engine.is_idle() {
                let mut evs = Vec::new();
                engine.step(&mut evs).unwrap();
                steps += 1;
                for ev in evs {
                    match ev {
                        BatchEvent::Token { id, token } => tokens.entry(id).or_default().push(token),
                        BatchEvent::Finished { id, stop } => {
                            finished.insert(id, stop);
                        }
                        BatchEvent::Failed { id, .. } => panic!("unexpected failure for {id}"),
                    }
                }
                // Once pipelining has started (after prefill + first decode steps):
                // cancel one staged request (id 4, max_tokens=6) and one unstaged request (id 12, max_tokens=6).
                if !cancelled_once
                    && tokens.get(&4).is_some_and(|v| v.len() >= 2)
                    && tokens.get(&12).is_some_and(|v| v.len() >= 2)
                {
                    cancelled_once = true;
                    engine.cancel(12).unwrap();
                    engine.cancel(4).unwrap();
                }
                // Submit a late request mid-decode once capacity frees up!
                if cancelled_once && !submitted_late && engine.capacity() >= 1 {
                    submitted_late = true;
                    engine.submit(99, vec![300, 301, 302], 5).unwrap();
                }
                assert!(steps < 500, "scheduler failed to converge");
            }
            assert!(!engine.backend().decode_pipeline_pending());
            let r0_async_calls = engine
                .backend()
                .target
                .events
                .iter()
                .filter(|e| e.starts_with("r0_async:"))
                .count();
            (tokens, finished, r0_async_calls)
        };

        let (ref_tokens, ref_finished, ref_async) = run_scenario(false);
        let (pipe_tokens, pipe_finished, pipe_async) = run_scenario(true);
        assert_eq!(ref_async, 0);
        assert!(
            pipe_async >= 6,
            "expected continuous A/B decode pipeline steps, saw {pipe_async}"
        );
        // Every non-cancelled request must match the unpipelined reference token-for-token!
        assert_eq!(pipe_finished, ref_finished);
        for (&id, ref_seq) in &ref_tokens {
            if id == 4 || id == 12 {
                continue;
            }
            assert_eq!(
                pipe_tokens.get(&id),
                Some(ref_seq),
                "request {id} token mismatch between pipelined and unpipelined decode"
            );
        }
    }

    #[test]
    fn batched_short_prompt_prefill_c16_matches_serial_and_overlaps_ab_groups() {
        let run = |batched: bool| -> (Vec<i32>, Vec<usize>, Vec<String>) {
            let mut backend = make_backend(16, 2, 512);
            backend.target.batched_prefill = batched;
            backend.target.deterministic_by_token = true;
            let mut slots = Vec::with_capacity(16);
            let mut prompts: Vec<Vec<i64>> = Vec::with_capacity(16);
            for i in 0..16usize {
                // Variable short prompt lengths 47..=62 (mirroring c16 benchmark prompts).
                let len = 47 + i;
                let prompt: Vec<i64> = (0..len)
                    .map(|k| 100 + (i as i64) * 131 + (k as i64) * 3)
                    .collect();
                let (slot, cached) = backend.admit_prompt(&prompt).unwrap();
                assert_eq!(cached, 0);
                if i == 0 {
                    // Mix a sampled request into Group A while Group B stays pure greedy.
                    backend
                        .set_sampling(
                            slot,
                            Sampling {
                                temperature: 0.7,
                                ..Sampling::GREEDY
                            },
                            len,
                        )
                        .unwrap();
                }
                slots.push(slot);
                prompts.push(prompt);
            }
            let inputs: Vec<BatchPrefillInput<'_, Slot>> = slots
                .iter()
                .zip(&prompts)
                .map(|(&slot, prompt)| BatchPrefillInput {
                    slot,
                    token_ids: prompt,
                    next_first: None,
                    want_drafts: false,
                })
                .collect();
            backend.target.events.clear();
            backend.prefill_overlapped(&inputs, true).unwrap();
            let outcomes = backend.prefill_drain().unwrap();
            assert_eq!(outcomes.len(), 16);
            let committed_lens: Vec<usize> = slots
                .iter()
                .map(|&s| backend.cache.committed(s).unwrap().len())
                .collect();
            for slot in slots {
                backend.release(slot).unwrap();
            }
            let tokens: Vec<i32> = outcomes.into_iter().map(|o| o.next_token).collect();
            let stages: Vec<String> = backend
                .target
                .events
                .into_iter()
                .filter(|e| !e.starts_with("copy:"))
                .collect();
            (tokens, committed_lens, stages)
        };

        let (serial_tokens, serial_lens, _serial_stages) = run(false);
        let (batch_tokens, batch_lens, batch_stages) = run(true);
        assert_eq!(batch_tokens, serial_tokens);
        assert_eq!(batch_lens, serial_lens);
        // Verify exact A/B PP2 overlap across 2 balanced groups of 8 prompts (Group A sampled, Group B greedy):
        assert_eq!(
            batch_stages,
            vec![
                "r0_async:8",
                "handoff_r1_async:8",
                "r0_async:8",
                "r1_last_head:8:g=false",
                "handoff_r1_async:8",
                "r1_last_head:8:g=true",
                "drain_streams",
            ]
        );
    }

    #[test]
    fn batched_short_prompt_prefill_error_cleans_up_all_tickets() {
        let mut backend = make_backend(16, 0, 512);
        backend.target.batched_prefill = true;
        backend.target.deterministic_by_token = true;
        let mut slots = Vec::with_capacity(12);
        let mut prompts = Vec::with_capacity(12);
        for i in 0..12usize {
            slots.push(backend.admit().unwrap());
            prompts.push(vec![50 + i as i64; 50]);
        }
        let inputs: Vec<BatchPrefillInput<'_, Slot>> = slots
            .iter()
            .zip(&prompts)
            .map(|(&slot, prompt)| BatchPrefillInput {
                slot,
                token_ids: prompt,
                next_first: None,
                want_drafts: false,
            })
            .collect();
        // Fail Group A's Rank 1 last-head read while Group B is staged on GPU 0.
        backend.target.fail_next_rank1_head = true;
        let err = backend.prefill_overlapped(&inputs, true).unwrap_err();
        assert!(err.message.contains("injected rank1 last-head failure"));
        assert!(backend.target.events.iter().any(|e| e == "drain_streams"));
        // All 12 slots (both Group A and Group B) had their open tickets discarded cleanly!
        for slot in slots {
            backend.release(slot).unwrap();
        }
    }

    #[test]
    fn single_terminal_prefill_fast_path_uses_gpu_argmax_and_commits_cleanly() {
        let mut backend = make_backend(16, 2, 128);
        backend.target.single_terminal_prefill = true;
        backend.target.deterministic_by_token = true;
        let prompt: Vec<i64> = (100..118).collect();
        let (slot, cached) = backend.admit_prompt(&prompt).unwrap();
        assert_eq!(cached, 0);
        backend.target.events.clear();
        backend
            .prefill_overlapped(
                &[BatchPrefillInput {
                    slot,
                    token_ids: &prompt,
                    next_first: None,
                    want_drafts: false,
                }],
                true,
            )
            .unwrap();
        let outcomes = backend.prefill_drain().unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].next_token, ((117 + 17) % 8000) + 100);
        assert_eq!(backend.cache.committed(slot).unwrap().len(), 18);
        let stages: Vec<&str> = backend
            .target
            .events
            .iter()
            .filter(|e| !e.starts_with("copy:"))
            .map(String::as_str)
            .collect();
        assert_eq!(stages, vec!["single_terminal:s0:r18:g=true"]);
        backend.release(slot).unwrap();
    }

    #[test]
    fn batched_short_prompt_prefill_c16_with_interior_retain_at_batches_cleanly_and_clears_stale_marks() {
        let make_chat_prompt = |i: usize, len: usize| -> Vec<i64> {
            // Mirrors pinned chat template: 14 system tokens + [120000, 3717, 120001, content]
            // so `admit_prompt` registers an interior prefix-cache cut at token 18!
            let mut prompt: Vec<i64> = (0..14).map(|k| 10 + (k as i64)).collect();
            prompt.extend([120000, 3717, 120001, 500 + (i as i64) * 19]);
            while prompt.len() < len {
                let k = prompt.len() as i64;
                prompt.push(1000 + (i as i64) * 131 + k * 3);
            }
            prompt
        };

        for prefixes in [1usize, 2usize] {
            let run = |batched: bool| -> (Vec<i32>, Vec<usize>, Vec<String>) {
                let mut backend = make_backend(16, prefixes, 512);
                backend.target.batched_prefill = batched;
                backend.target.deterministic_by_token = true;
                let mut slots = Vec::with_capacity(16);
                let mut prompts: Vec<Vec<i64>> = Vec::with_capacity(16);
                for i in 0..16usize {
                    let len = 47 + i;
                    let prompt = make_chat_prompt(i, len);
                    let (slot, cached) = backend.admit_prompt(&prompt).unwrap();
                    assert_eq!(cached, 0);
                    // Confirm the interior cut at 18 is present before prefill!
                    assert_eq!(
                        backend.session(slot).retain_at.last(),
                        Some(&18),
                        "prefixes={prefixes} slot {i} expected interior retain_at=18, got {:?}",
                        backend.session(slot).retain_at
                    );
                    if prefixes == 2 {
                        assert_eq!(backend.session(slot).retain_at, vec![len, 18]);
                    } else {
                        assert_eq!(backend.session(slot).retain_at, vec![18]);
                    }
                    slots.push(slot);
                    prompts.push(prompt);
                }
                let inputs: Vec<BatchPrefillInput<'_, Slot>> = slots
                    .iter()
                    .zip(&prompts)
                    .map(|(&slot, prompt)| BatchPrefillInput {
                        slot,
                        token_ids: prompt,
                        next_first: None,
                        want_drafts: false,
                    })
                    .collect();
                backend.target.events.clear();
                backend.prefill_overlapped(&inputs, true).unwrap();
                let outcomes = backend.prefill_drain().unwrap();
                assert_eq!(outcomes.len(), 16);
                let committed_lens: Vec<usize> = slots
                    .iter()
                    .map(|&s| backend.cache.committed(s).unwrap().len())
                    .collect();
                for &s in &slots {
                    assert!(
                        backend.session(s).retain_at.is_empty(),
                        "prefixes={prefixes} slot {} left stale retain_at {:?}",
                        s.index(),
                        backend.session(s).retain_at
                    );
                }
                for slot in slots {
                    backend.release(slot).unwrap();
                }
                let tokens: Vec<i32> = outcomes.into_iter().map(|o| o.next_token).collect();
                let stages: Vec<String> = backend
                    .target
                    .events
                    .into_iter()
                    .filter(|e| !e.starts_with("copy:"))
                    .collect();
                (tokens, committed_lens, stages)
            };

            let (serial_tokens, serial_lens, _serial_stages) = run(false);
            let (batch_tokens, batch_lens, batch_stages) = run(true);
            assert_eq!(batch_tokens, serial_tokens, "prefixes={prefixes}");
            assert_eq!(batch_lens, serial_lens, "prefixes={prefixes}");
            // ALL 16 short prompts must enter prefill_short_batch_overlapped in 2 balanced 8+8 groups!
            assert_eq!(
                batch_stages,
                vec![
                    "r0_async:8",
                    "handoff_r1_async:8",
                    "r0_async:8",
                    "r1_last_head:8:g=true",
                    "handoff_r1_async:8",
                    "r1_last_head:8:g=true",
                    "drain_streams",
                ],
                "prefixes={prefixes}"
            );
        }

        // Single short prompt with interior retain_at=[51, 18] must STILL keep its interior cut untouched!
        let mut backend = make_backend(16, 2, 512);
        backend.target.batched_prefill = true;
        backend.target.single_terminal_prefill = true;
        backend.target.deterministic_by_token = true;
        let prompt = make_chat_prompt(0, 51);
        let (slot, cached) = backend.admit_prompt(&prompt).unwrap();
        assert_eq!(cached, 0);
        assert_eq!(backend.session(slot).retain_at, vec![51, 18]);
        backend.target.events.clear();
        backend
            .prefill_overlapped(
                &[BatchPrefillInput {
                    slot,
                    token_ids: &prompt,
                    next_first: None,
                    want_drafts: false,
                }],
                true,
            )
            .unwrap();
        let outcomes = backend.prefill_drain().unwrap();
        assert_eq!(outcomes.len(), 1);
        assert!(backend.session(slot).retain_at.is_empty());
        // Single-request path split at 18 then 33 (did NOT use batched short prefill).
        assert!(
            !backend
                .target
                .events
                .iter()
                .any(|e| e.starts_with("r0_async:")),
            "single short prompt should not use multi-slot batch path: {:?}",
            backend.target.events
        );
        backend.release(slot).unwrap();
    }
}
