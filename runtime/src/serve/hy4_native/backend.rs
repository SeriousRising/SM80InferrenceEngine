use super::super::engine::{BatchBackend, BatchPrefillInput, BatchPrefillOutcome, MtpRoundOutcome};
use super::super::openai::ApiError;
use super::nvtx::{Phase, Profiling, RankRanges};
use super::trace::{RequestTrace, RoundTiming, Trace, group_id};
use crate::executor::generate::MtpDraftStop;
use crate::executor::hy4::{EOS, VOCAB};
use crate::executor::hy4_resident::HeadRows;
use crate::executor::mtp::{ForcedRows, forced_rows_of};
use crate::executor::sample::{Sampling, SlotSampler};
use crate::hy4_cache::{
    CacheError, CacheIo, CacheStore, Cancellation, Committed, CopyOp, Decision, PAGE, Slot,
    TargetPlan, Ticket,
};
use crate::hy4_dfly::{DraftBlock, HeadCandidates, SLOTS};
use std::time::Instant;

/// Each operation returns after both ranks have finished using the cache ticket, including on error.
pub(super) trait Target: CacheIo {
    fn forward<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String>;
    fn forward_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<[Vec<f32>; 2], String>;
    fn copy_scoped<G>(
        &mut self,
        ops: &[CopyOp],
        enter: impl FnMut(usize) -> G,
    ) -> Result<(), String>;
    fn restored_head(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String>;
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

enum Verify {
    Plain { forced: Option<i32> },
    Speculative { remaining: usize },
}

struct Round<W> {
    ticket: Ticket,
    inputs: Vec<i64>,
    at: u64,
    verify: Verify,
    work: W,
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
    commit_attempts: u64,
    poisoned: bool,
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
            commit_attempts: 0,
            poisoned: false,
        }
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

    fn prefill_rows(
        &mut self,
        slot: Slot,
        ids: &[u32],
        next: Option<i64>,
        work: &P::Work,
    ) -> Result<i32, ApiError> {
        let ticket = self
            .cache
            .begin_prefill(&mut ScopedCopies(&mut self.target, work), slot, ids)
            .map_err(internal)?;
        let result = (|| {
            let plan = self.cache.target(ticket).map_err(|e| e.to_string())?;
            let rows = if next.is_some() {
                HeadRows::None
            } else {
                HeadRows::Last
            };
            let logits = self
                .target
                .forward(&plan, rows, |_, rank| work.enter(rank))?;
            let token = match next {
                // The scheduler discards the intermediate prediction. The next input is known.
                Some(id) => id as i32,
                None => {
                    let position = (plan.past().len() + ids.len()) as u64;
                    head(&logits)?.sample(&self.session(slot).sampler, position, &[])
                }
            };
            Ok((Decision::Prefill, token))
        })();
        self.settle(ticket, result, work)
    }

    fn prefill(&mut self, slot: Slot, ids: &[i64], next: Option<i64>) -> Result<i32, ApiError> {
        let token = self.prefill_target(slot, ids, next)?;
        if next.is_none()
            && let Some(trace) = &self.trace
        {
            let time = trace.nanos();
            if let Some(record) = self.session_mut(slot).trace.as_mut() {
                record.prefilled(token, time);
            }
        }
        Ok(token)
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
                let _rank = work.enter(1);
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
            self.cache
                .retain(&mut ScopedCopies(&mut self.target, &work), slot)
                .map_err(internal)?;
            self.session_mut(slot).retain_at.pop();
            if mark == ids.len() {
                return Ok(token);
            }
            consumed = mark;
        }
        self.prefill_rows(slot, &tokens[consumed..], next, &work)
    }

    fn propose(
        &mut self,
        slot: Slot,
        anchor: i32,
        phase: Phase,
        group: Option<u64>,
    ) -> Result<Vec<i32>, ApiError> {
        let work = self.profiling.work(slot, phase, group).map_err(internal)?;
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
        session.draft = Some(block);
        if let Some(record) = session.trace.as_mut() {
            record.proposed = true;
        }
        Ok(tokens)
    }

    fn prefill_and_propose(
        &mut self,
        slot: Slot,
        ids: &[i64],
        next: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let anchor = self.prefill(slot, ids, next)?;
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

    fn begin_round(
        &mut self,
        input: &Input<'_>,
        group: Option<u64>,
    ) -> Result<Round<P::Work>, ApiError> {
        let Input {
            slot,
            anchor,
            forced,
            drafts,
        } = *input;
        let at = self.cache.committed(slot).map_err(internal)?.len() as u64;
        let (inputs, verify) = if let Some((drafts, remaining)) = drafts {
            if !forced.is_empty() {
                return Err(internal("unexpected forced row in a Hy4 DFly2 round"));
            }
            let block = self
                .session(slot)
                .draft
                .as_ref()
                .ok_or_else(|| internal("missing DFly2 proposal"))?;
            let inputs = block.target_inputs();
            if inputs[0] != anchor
                || drafts.len() != SLOTS
                || !drafts
                    .iter()
                    .zip(&inputs[1..])
                    .all(|(&a, &b)| i64::from(a) == b)
            {
                return Err(internal(
                    "DFly2 proposal does not belong to this target anchor",
                ));
            }
            // Predict EOS or a visual placeholder from its predecessor, without consuming it speculatively.
            let feedable = inputs
                .iter()
                .skip(1)
                .position(|&id| matches!(id, EOS | 120120 | 120124))
                .map_or(inputs.len(), |i| i + 1);
            let width = remaining.min(feedable);
            if width == 0 {
                return Err(internal(
                    "DFly2 verification needs a remaining output token",
                ));
            }
            (inputs[..width].to_vec(), Verify::Speculative { remaining })
        } else {
            let forced = match forced {
                [] => None,
                &[(0, token)] => Some(token),
                _ => return Err(internal("plain decode accepts at most one forced row")),
            };
            (vec![anchor], Verify::Plain { forced })
        };
        let proposals: Vec<_> = inputs[1..].iter().map(|&t| t as u32).collect();
        let work = self
            .profiling
            .work(slot, Phase::Verify, group)
            .map_err(internal)?;
        let ticket = self
            .cache
            .begin_verify(
                &mut ScopedCopies(&mut self.target, &work),
                slot,
                anchor as u32,
                &proposals,
            )
            .map_err(internal)?;
        Ok(Round {
            ticket,
            inputs,
            at,
            verify,
            work,
        })
    }

    fn finish_round(
        &mut self,
        round: Round<P::Work>,
        logits: Vec<f32>,
        group: Option<u64>,
    ) -> Result<(MtpRoundOutcome, usize), ApiError> {
        let Round {
            ticket,
            inputs,
            at,
            verify,
            work,
        } = round;
        let slot = ticket.slot();
        let result = (|| {
            if logits.len() != inputs.len() * VOCAB {
                return Err("wrong number of verification head rows".into());
            }
            let sampler = &self.session(slot).sampler;
            let (emitted, consumed, replaced, redraft, matched_drafts) = match verify {
                Verify::Plain { forced } => {
                    let sampled = head(&logits)?.sample(sampler, at + 1, &[inputs[0] as i32]);
                    let token = forced.unwrap_or(sampled);
                    (
                        vec![token],
                        1,
                        forced
                            .filter(|&t| t != sampled)
                            .map(|_| (0, sampled))
                            .into_iter()
                            .collect(),
                        false,
                        0,
                    )
                }
                Verify::Speculative { remaining } => {
                    let block = self
                        .session(slot)
                        .draft
                        .as_ref()
                        .ok_or("missing verified DFly2 proposal")?;
                    let rows = logits
                        .chunks(VOCAB)
                        .map(head)
                        .collect::<Result<Vec<_>, _>>()?;
                    let verified = block.verify(&rows, sampler, |token| i64::from(token) == EOS)?;
                    let more = verified.emitted.len() < remaining;
                    (
                        verified.emitted,
                        verified.committed_inputs.len(),
                        Vec::new(),
                        more,
                        verified.accepted,
                    )
                }
            };
            let next = *emitted.last().ok_or("empty target decision")?;
            // On acceptance at EOS or the cap the last emitted token is still pending.
            let accepted = consumed - 1;
            let outcome = MtpRoundOutcome {
                emitted,
                accepted,
                next_drafts: Vec::new(),
                replaced,
            };
            Ok((
                Decision::Verify {
                    accepted_drafts: accepted,
                    next_anchor: next as u32,
                },
                (
                    consumed,
                    next,
                    redraft && i64::from(next) != EOS,
                    outcome,
                    matched_drafts,
                ),
            ))
        })();
        let (consumed, next, redraft, mut outcome, matched_drafts) =
            self.settle(ticket, result, &work)?;
        let session = self.session_mut(slot);
        session.draft = None;
        session.sampler.commit(&inputs[..consumed], at);
        if redraft {
            outcome.next_drafts = self.propose(slot, next, Phase::NextProposal, group)?;
        }
        Ok((outcome, matched_drafts))
    }

    fn rounds(&mut self, inputs: &[Input<'_>]) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.batch(inputs.iter().map(|i| i.slot), |backend| {
            backend.run_rounds(inputs)
        })
    }

    fn run_rounds(&mut self, inputs: &[Input<'_>]) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let mut output = Vec::with_capacity(inputs.len());
        for pair in inputs.chunks(if self.pipeline { 2 } else { 1 }) {
            let timing = self.trace.as_ref().map(|_| Instant::now());
            let group = (pair.len() == 2 && (P::Work::ENABLED || timing.is_some())).then(|| {
                self.group += 1;
                self.group
            });
            let experts_enabled = self.trace.as_ref().is_some_and(|trace| trace.experts);
            let output_start = output.len();
            let mut widths = [0; 2];
            let mut matched_drafts = [0; 2];
            let mut experts = [None, None];
            let a = self.begin_round(&pair[0], group)?;
            widths[0] = a.inputs.len();
            if let Some(second) = pair.get(1) {
                let b = match self.begin_round(second, group) {
                    Ok(round) => round,
                    Err(err) => {
                        self.cache.discard(a.ticket).map_err(internal)?;
                        return Err(err);
                    }
                };
                widths[1] = b.inputs.len();
                if experts_enabled {
                    self.target.set_routing_trace(true);
                }
                let result = (|| {
                    let left = self.cache.target(a.ticket).map_err(|e| e.to_string())?;
                    let right = self.cache.target(b.ticket).map_err(|e| e.to_string())?;
                    self.target
                        .forward_pair(&left, &right, HeadRows::All, |ticket, rank| {
                            if !P::Work::ENABLED {
                                None
                            } else if ticket == a.ticket {
                                Some(a.work.enter(rank))
                            } else if ticket == b.ticket {
                                Some(b.work.enter(rank))
                            } else {
                                None
                            }
                        })
                })();
                if experts_enabled {
                    experts = [
                        self.target.take_routing_trace(a.ticket),
                        self.target.take_routing_trace(b.ticket),
                    ];
                    self.target.set_routing_trace(false);
                }
                match result {
                    Ok([left, right]) => {
                        let (left, left_matched) = match self.finish_round(a, left, group) {
                            Ok(outcome) => outcome,
                            Err(error) => {
                                self.cache.discard(b.ticket).map_err(internal)?;
                                return Err(error);
                            }
                        };
                        let (right, right_matched) = self.finish_round(b, right, group)?;
                        matched_drafts = [left_matched, right_matched];
                        output.extend([left, right]);
                    }
                    Err(err) => {
                        let left = self.cache.discard(a.ticket);
                        let right = self.cache.discard(b.ticket);
                        left.and(right).map_err(internal)?;
                        return Err(internal(err));
                    }
                }
            } else {
                if experts_enabled {
                    self.target.set_routing_trace(true);
                }
                let result = self
                    .cache
                    .target(a.ticket)
                    .map_err(|e| e.to_string())
                    .and_then(|plan| {
                        self.target
                            .forward(&plan, HeadRows::All, |_, rank| a.work.enter(rank))
                    });
                if experts_enabled {
                    experts[0] = self.target.take_routing_trace(a.ticket);
                    self.target.set_routing_trace(false);
                }
                match result {
                    Ok(logits) => {
                        let (outcome, matched) = self.finish_round(a, logits, group)?;
                        matched_drafts[0] = matched;
                        output.push(outcome);
                    }
                    Err(err) => {
                        self.cache.discard(a.ticket).map_err(internal)?;
                        return Err(internal(err));
                    }
                }
            }
            if let Some(started) = timing {
                let ms = started.elapsed().as_secs_f64() * 1e3;
                let timing = if let Some(group) = group {
                    let ids: Vec<_> = pair
                        .iter()
                        .filter_map(|r| {
                            self.session(r.slot)
                                .trace
                                .as_ref()
                                .map(|t| t.response_id.clone())
                        })
                        .collect();
                    let trace = self.trace.as_ref().expect("enabled trace");
                    RoundTiming::Paired(
                        serde_json::json!({"group_id":group_id(&trace.instance, group),
                        "response_ids":ids,"elapsed_ms":ms,"expert_batch":"separate"}),
                    )
                } else {
                    RoundTiming::Single(ms)
                };
                for (i, input) in pair.iter().enumerate() {
                    if let Some(record) = self.session_mut(input.slot).trace.as_mut() {
                        record.round(
                            widths[i],
                            input.drafts.map_or(&[][..], |(d, _)| d),
                            matched_drafts[i],
                            &output[output_start + i],
                            &timing,
                            experts[i].take(),
                        );
                    }
                }
            }
        }
        if P::Work::ENABLED {
            for input in inputs {
                self.profiling.advance(input.slot);
            }
        }
        Ok(output)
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
        let record = self.session_mut(slot).trace.take();
        let k = self.draft_count();
        let logged = match (self.trace.as_mut(), record) {
            (Some(trace), Some(record)) => {
                trace.finish(record, k, P::Work::ENABLED).map_err(internal)
            }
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
            inputs
                .iter()
                .map(|input| {
                    let (next_token, drafts) = backend.prefill_and_propose(
                        input.slot,
                        input.token_ids,
                        input.next_first,
                        mtp && input.want_drafts,
                    )?;
                    Ok(BatchPrefillOutcome { next_token, drafts })
                })
                .collect()
        })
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
