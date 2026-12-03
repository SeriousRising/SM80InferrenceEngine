use crate::executor::hy4_resident::{ReuseDispatches, ScoreDispatches};
use super::super::engine::{BatchBackend, BatchPrefillInput, BatchPrefillOutcome, MtpRoundOutcome};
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
    fn prefill_rank0_async(&mut self, _plan: &TargetPlan<'_>) -> Result<(), String> {
        Err("overlapped prefill unsupported on this target".into())
    }
    fn prefill_handoff_finish(&mut self, _rows: usize) -> Result<(), String> {
        Err("overlapped prefill unsupported on this target".into())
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
    },
    Ready(Vec<BatchPrefillOutcome>),
}

pub(super) struct Backend<T, P = ()> {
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

    /// The scheduler publishes every result from a submitted step together. Once any commit
    /// starts, a failed step cannot be replayed against the scheduler's old boundaries.
    fn batch<R>(
        &mut self,
        slots: impl Iterator<Item = Slot>,
        run: impl FnOnce(&mut Self) -> Result<R, ApiError>,
    ) -> Result<R, ApiError> {
        self.check_healthy()?;
        let before = self.commit_attempts;
        let mut error = match run(self) {
            Ok(output) => return Ok(output),
            Err(error) if self.commit_attempts == before => return Err(error),
            Err(error) => error,
        };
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
        Err(error)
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
            let mut pending = inputs.iter().peekable();
            let mut outcomes = Vec::with_capacity(inputs.len());
            while let Some(input) = pending.next() {
                if backend.overlap_prefill
                    && let Some(other) = pending.peek()
                    && input.slot.index() != other.slot.index()
                    && backend.single_prefill_ticket(input)?
                    && backend.single_prefill_ticket(other)?
                {
                    let other = pending.next().unwrap();
                    let pair = [input, other];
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
                } else {
                    let (next_token, drafts) = backend.prefill_and_propose(
                        input.slot,
                        input.token_ids,
                        input.next_first,
                        mtp && input.want_drafts,
                    )?;
                    outcomes.push(BatchPrefillOutcome { next_token, drafts });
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
        // Only pipeline clean single-request chunks without an interior retain cut,
        // and never overlap over a staged final chunk (`next: None`) that still needs logits.
        let prev_is_terminal = matches!(
            &self.staged_prefill,
            Some(StagedPrefill::Rank0 { next: None, .. })
        );
        let can_pipeline = if !prev_is_terminal && inputs.len() == 1 && !inputs[0].token_ids.is_empty() {
            let input = &inputs[0];
            let committed_after_prev = match &self.staged_prefill {
                Some(StagedPrefill::Rank0 {
                    slot, past, rows, ..
                }) if *slot == input.slot => *past + *rows,
                _ => self.cache.committed(input.slot).map_err(internal)?.len(),
            };
            let end = committed_after_prev + input.token_ids.len();
            self.session(input.slot)
                .retain_at
                .last()
                .is_none_or(|&cut| cut > end)
        } else {
            false
        };
        if !can_pipeline {
            if self.staged_prefill.is_some() {
                let _ = self.prefill_drain()?;
            }
            let outcomes = self.prefill_chunks(inputs)?;
            self.staged_prefill = Some(StagedPrefill::Ready(outcomes));
            return Ok(());
        }
        let input = &inputs[0];
        let ids: Vec<u32> = input.token_ids.iter().map(|&t| t as u32).collect();
        let prev = self.staged_prefill.take();
        if let Some(StagedPrefill::Rank0 {
            slot: prev_slot,
            ticket: prev_ticket,
            rows: prev_rows,
            next: prev_next,
            ..
        }) = prev
        {
            // 1. Launch previous chunk on GPU 1 (async!) and enqueue its commit on both streams.
            let prev_plan_res = self
                .cache
                .target(prev_ticket)
                .map_err(|e| e.to_string())
                .and_then(|plan| self.target.prefill_rank1_async(&plan));
            if let Err(err) = prev_plan_res {
                let _ = self.cache.discard(prev_ticket);
                return Err(internal(err));
            }
            self.commit_attempts = self.commit_attempts.wrapping_add(1);
            if let Err(err) = self
                .cache
                .finish(&mut self.target, prev_ticket, Decision::Prefill)
            {
                let _ = self.cache.discard(prev_ticket);
                self.poisoned = true;
                return Err(internal(err));
            }
            let prev_token = prev_next.unwrap_or(0) as i32;
            self.record_prefill_step(prev_slot, prev_rows, prev_next, prev_token);
        }
        // 2. Open next chunk (after previous chunk's Rank 0 commit is enqueued on stream0) and
        //    launch Rank 0 on GPU 0 concurrently with previous chunk's Rank 1 on GPU 1!
        let past = match self.cache.committed(input.slot) {
            Ok(committed) => committed.len(),
            Err(err) => {
                let _ = self.target.drain_streams();
                return Err(internal(err));
            }
        };
        let ticket = match self.cache.begin_prefill(&mut self.target, input.slot, &ids) {
            Ok(ticket) => ticket,
            Err(err) => {
                let _ = self.target.drain_streams();
                return Err(internal(err));
            }
        };
        let rank0_res = self
            .cache
            .target(ticket)
            .map_err(|e| e.to_string())
            .and_then(|plan| {
                self.target.prefill_rank0_async(&plan)?;
                self.target.prefill_handoff_finish(ids.len())
            });
        if let Err(err) = rank0_res {
            let _ = self.cache.discard(ticket);
            return Err(internal(err));
        }
        self.staged_prefill = Some(StagedPrefill::Rank0 {
            slot: input.slot,
            ticket,
            past,
            rows: ids.len(),
            next: input.next_first,
            want_drafts: input.want_drafts,
        });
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
            } => {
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
                    self.retain_prefill_cut(slot, &work)?;
                }
                self.record_prefill_step(slot, rows, next, token);
                let mtp = self.target.has_drafter();
                let (next_token, drafts) =
                    self.prefill_proposal(slot, token, next, mtp && want_drafts)?;
                Ok(vec![BatchPrefillOutcome { next_token, drafts }])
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
}
