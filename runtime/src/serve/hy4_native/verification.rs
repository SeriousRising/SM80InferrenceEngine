//! A logical verify round can own several physical cache tickets. No output is
//! published until all lanes have drained, committed, and prepared their next drafts.
use super::{Backend, BatchPairBegin, Input, ScopedCopies, Target, head, internal};
use crate::executor::hy4::{EOS, VOCAB};
use crate::executor::hy4_resident::{BatchHeadOut, HeadRows};
use crate::hy4_cache::{Decision, Slot, Ticket};
use crate::hy4_dfly::SLOTS;
use crate::serve::engine::{BatchDecodeInput, BatchDecodeOutcome, MtpRoundOutcome};
use crate::serve::hy4_native::config::VerificationPolicy;
use crate::serve::hy4_native::nvtx::{Phase, Profiling, RankRanges};
use crate::serve::hy4_native::trace::{ForwardTrace, RoundTiming, group_id};
use crate::serve::openai::ApiError;
use std::time::Instant;

const MAX_LANE_ROWS: usize = SLOTS + 1;

struct LaneInputs {
    tokens: [i64; MAX_LANE_ROWS],
    len: usize,
}

impl LaneInputs {
    fn single(token: i64) -> Self {
        let mut tokens = [0; MAX_LANE_ROWS];
        tokens[0] = token;
        Self { tokens, len: 1 }
    }

    fn from_slice(src: &[i64]) -> Self {
        debug_assert!(src.len() <= MAX_LANE_ROWS);
        let mut tokens = [0; MAX_LANE_ROWS];
        tokens[..src.len()].copy_from_slice(src);
        Self {
            tokens,
            len: src.len(),
        }
    }

    fn as_slice(&self) -> &[i64] {
        &self.tokens[..self.len]
    }

    fn len(&self) -> usize {
        self.len
    }
}

struct Lane {
    slot: Slot,
    policy: VerificationPolicy,
    inputs: LaneInputs,
    remaining: usize,
    forced: Option<i32>,
    outcome: MtpRoundOutcome,
    matches: usize,
    done: bool,
    forwards: Vec<ForwardTrace>,
}

impl Lane {
    fn next_inputs(&self) -> &[i64] {
        if self.policy == VerificationPolicy::SerialQ1 {
            // Advancing to a draft input requires acceptance on the preceding Q1 ticket.
            let i = self.outcome.emitted.len();
            &self.inputs.as_slice()[i..=i]
        } else {
            self.inputs.as_slice()
        }
    }
}

struct Step<W> {
    ticket: Ticket,
    position: u64,
    work: W,
}

/// Plain-decode group currently staged in-flight on Rank 0 (GPU 0) waiting for
/// its Rank 1 (GPU 1) handoff, head read, and cache commit on the next
/// `decode_step_pipelined` or `decode_pipeline_drain` call.
pub(super) struct StagedDecode<W> {
    lanes: Vec<Lane>,
    steps: Vec<Option<Step<W>>>,
    row_counts: Vec<usize>,
    greedy: bool,
    started: Option<Instant>,
}

impl<T: Target, P: Profiling> Backend<T, P> {
    fn lane(&self, input: &Input<'_>) -> Result<Lane, ApiError> {
        let (policy, inputs, remaining, forced) = if let Some((proposals, remaining)) = input.drafts
        {
            if !input.forced.is_empty() || self.verification == VerificationPolicy::PlainQ1 {
                return Err(internal("unexpected draft or forced row on this verifier"));
            }
            let block = self
                .session(input.slot)
                .draft
                .as_ref()
                .ok_or_else(|| internal("missing DFly2 proposal"))?;
            let tokens = block.target_inputs();
            if tokens[0] != input.anchor
                || proposals.len() != SLOTS
                || !proposals
                    .iter()
                    .zip(&tokens[1..])
                    .all(|(&p, &t)| i64::from(p) == t)
            {
                return Err(internal(
                    "DFly2 proposal does not belong to this target anchor",
                ));
            }
            // Predict an EOS or visual marker from its predecessor without feeding it speculatively.
            let feedable = tokens[1..]
                .iter()
                .position(|&t| matches!(t, EOS | 120120 | 120124))
                .map_or(tokens.len(), |i| i + 1);
            let width = remaining.min(feedable);
            if width == 0 {
                return Err(internal(
                    "DFly2 verification needs a remaining output token",
                ));
            }
            (
                self.verification,
                LaneInputs::from_slice(&tokens[..width]),
                remaining,
                None,
            )
        } else {
            let forced = match input.forced {
                [] => None,
                &[(0, token)] => Some(token),
                _ => return Err(internal("plain decode accepts at most one forced row")),
            };
            (
                VerificationPolicy::PlainQ1,
                LaneInputs::single(input.anchor),
                1,
                forced,
            )
        };
        Ok(Lane {
            slot: input.slot,
            policy,
            inputs,
            remaining,
            forced,
            outcome: MtpRoundOutcome {
                emitted: Vec::new(),
                accepted: 0,
                next_drafts: Vec::new(),
                replaced: Vec::new(),
            },
            matches: 0,
            done: false,
            forwards: Vec::new(),
        })
    }

    fn begin_step(&mut self, lane: &Lane, group: Option<u64>) -> Result<Step<P::Work>, ApiError> {
        let inputs = lane.next_inputs();
        let past = self.cache.committed(lane.slot).map_err(internal)?;
        let position = u64::from(past.origin()) + past.len() as u64;
        let phase = Phase::Verify {
            forward_index: lane.outcome.emitted.len(),
            rows: inputs.len(),
        };
        let work = self
            .profiling
            .work(lane.slot, phase, group)
            .map_err(internal)?;
        let _timing = work.host("verify_stage");
        let mut drafts = [0u32; SLOTS];
        let draft_len = inputs.len() - 1;
        for (dst, &src) in drafts[..draft_len].iter_mut().zip(&inputs[1..]) {
            *dst = src as u32;
        }
        let ticket = self
            .cache
            .begin_verify(
                &mut ScopedCopies(&mut self.target, &work),
                lane.slot,
                inputs[0] as u32,
                &drafts[..draft_len],
            )
            .map_err(internal)?;
        Ok(Step {
            ticket,
            position,
            work,
        })
    }

    fn finish_step_argmax(
        &mut self,
        lane: &mut Lane,
        step: Step<P::Work>,
        argmax_ids: Vec<i32>,
        experts: Option<Vec<Vec<u16>>>,
        pack32_launches: [usize; 2],
    ) -> Result<(), ApiError> {
        let inputs = lane.next_inputs();
        let result = (|| {
            let _timing = step.work.host("verify_decision");
            if argmax_ids.len() != inputs.len() {
                return Err("wrong number of verification argmax rows".into());
            }
            let (emitted, emitted_len, matched, replaced) = match lane.policy {
                VerificationPolicy::PlainQ1 => {
                    let sampled = argmax_ids[0];
                    let replaced = lane.forced.filter(|&t| t != sampled).map(|_| (0, sampled));
                    let mut buf = [0i32; MAX_LANE_ROWS];
                    buf[0] = lane.forced.unwrap_or(sampled);
                    (buf, 1usize, 0, replaced)
                }
                VerificationPolicy::Batch => {
                    let block = self
                        .session(lane.slot)
                        .draft
                        .as_ref()
                        .ok_or("missing DFly2 proposal")?;
                    let proposals = block.proposals();
                    let mut accepted = 0usize;
                    let mut buf = [0i32; MAX_LANE_ROWS];
                    let mut len = 0usize;
                    for (i, &token) in argmax_ids.iter().enumerate() {
                        buf[len] = token;
                        len += 1;
                        let matched = proposals.get(i).is_some_and(|p| p.token == token);
                        accepted += usize::from(matched);
                        if !matched || i64::from(token) == EOS {
                            break;
                        }
                    }
                    (buf, len, accepted, None)
                }
                _ => return Err("GPU argmax only applies to PlainQ1 or Batch greedy".into()),
            };
            if emitted_len == 0 {
                return Err("empty target decision".into());
            }
            let next = emitted[emitted_len - 1];
            let decision = Decision::Verify {
                accepted_drafts: emitted_len - 1,
                next_anchor: next as u32,
            };
            Ok((decision, (emitted, emitted_len, matched, replaced, next)))
        })();
        let (emitted, emitted_len, matched, replaced, next) =
            self.settle(step.ticket, result, &step.work)?;
        let _timing = step.work.host("host_commit");
        self.session_mut(lane.slot)
            .sampler
            .commit(&inputs[..emitted_len], step.position);
        let width = inputs.len();
        lane.outcome
            .emitted
            .extend_from_slice(&emitted[..emitted_len]);
        lane.outcome.replaced.extend(replaced);
        lane.matches += matched;
        lane.outcome.accepted = lane.outcome.emitted.len() - 1;
        lane.done = lane.policy != VerificationPolicy::SerialQ1
            || matched == 0
            || i64::from(next) == EOS
            || lane.outcome.emitted.len() == lane.inputs.len();
        if self.trace.is_some() {
            lane.forwards.push(ForwardTrace {
                rows: width,
                experts,
                pack32_launches,
            });
        }
        Ok(())
    }

    fn finish_step(
        &mut self,
        lane: &mut Lane,
        step: Step<P::Work>,
        logits: Vec<f32>,
        experts: Option<Vec<Vec<u16>>>,
        pack32_launches: [usize; 2],
    ) -> Result<(), ApiError> {
        let inputs = lane.next_inputs();
        let index = lane.outcome.emitted.len();
        let result = (|| {
            let _timing = step.work.host("verify_decision");
            if logits.len() != inputs.len() * VOCAB {
                return Err("wrong number of verification head rows".into());
            }
            let session = self.session(lane.slot);
            let sampler = &session.sampler;
            let anchor = inputs[0] as i32;
            let (emitted, matched, replaced) = match lane.policy {
                VerificationPolicy::PlainQ1 => {
                    let sampled = head(&logits)?.sample(sampler, step.position + 1, &[anchor]);
                    let replaced = lane.forced.filter(|&t| t != sampled).map(|_| (0, sampled));
                    (vec![lane.forced.unwrap_or(sampled)], 0, replaced)
                }
                VerificationPolicy::SerialQ1 => {
                    let block = session.draft.as_ref().ok_or("missing DFly2 proposal")?;
                    let (token, matched) =
                        block.verify_q1(index, &head(&logits)?, sampler, step.position, anchor)?;
                    (vec![token], usize::from(matched), None)
                }
                VerificationPolicy::Batch | VerificationPolicy::IndependentQ1 => {
                    let block = session.draft.as_ref().ok_or("missing DFly2 proposal")?;
                    let rows = logits
                        .chunks_exact(VOCAB)
                        .map(head)
                        .collect::<Result<Vec<_>, _>>()?;
                    let verified = block.verify(&rows, sampler, |t| i64::from(t) == EOS)?;
                    (verified.emitted, verified.accepted, None)
                }
            };
            let next = *emitted.last().ok_or("empty target decision")?;
            let decision = Decision::Verify {
                accepted_drafts: emitted.len() - 1,
                next_anchor: next as u32,
            };
            Ok((decision, (emitted, matched, replaced, next)))
        })();
        let (emitted, matched, replaced, next) = self.settle(step.ticket, result, &step.work)?;
        let _timing = step.work.host("host_commit");
        // KV, selected groups, tail hidden, and sampler history all consume the same input prefix.
        // In serial mode this is the sole Q1 input. The drawn token remains pending.
        self.session_mut(lane.slot)
            .sampler
            .commit(&inputs[..emitted.len()], step.position);
        let width = inputs.len();
        lane.outcome.emitted.extend(emitted);
        lane.outcome.replaced.extend(replaced);
        lane.matches += matched;
        lane.outcome.accepted = lane.outcome.emitted.len() - 1;
        lane.done = lane.policy != VerificationPolicy::SerialQ1
            || matched == 0
            || i64::from(next) == EOS
            || lane.outcome.emitted.len() == lane.inputs.len();
        if self.trace.is_some() {
            lane.forwards.push(ForwardTrace {
                rows: width,
                experts,
                pack32_launches,
            });
        }
        Ok(())
    }

    // Stage one physical call per active lane. Paired calls overlap the ranks, retaining distinct
    // row counts, head shapes and cache tickets. All work drains before either decision is made.
    fn target_step(
        &mut self,
        left: &mut Lane,
        right: Option<&mut Lane>,
        group: Option<u64>,
        capture: bool,
    ) -> Result<(), ApiError> {
        let independent = left.policy == VerificationPolicy::IndependentQ1;
        // Plain fallbacks enter via decode_step. The scheduler passes speculative
        // lanes together in a separate mtp_round_with_stop call.
        debug_assert!(
            right
                .as_ref()
                .is_none_or(|r| (r.policy == VerificationPolicy::IndependentQ1) == independent)
        );
        let a = self.begin_step(left, group)?;
        if let Some(right) = right {
            let b = match self.begin_step(right, group) {
                Ok(step) => step,
                Err(error) => {
                    self.cache.discard(a.ticket).map_err(internal)?;
                    return Err(error);
                }
            };
            if capture {
                self.target.set_routing_trace(true);
            }
            let result = (|| {
                let left = self.cache.target(a.ticket).map_err(|e| e.to_string())?;
                let right = self.cache.target(b.ticket).map_err(|e| e.to_string())?;
                self.target.forward_pair(
                    &left,
                    &right,
                    HeadRows::All,
                    independent,
                    |ticket, rank| {
                        if !P::Work::ENABLED {
                            None
                        } else if ticket == a.ticket {
                            Some(a.work.enter(rank))
                        } else if ticket == b.ticket {
                            Some(b.work.enter(rank))
                        } else {
                            None
                        }
                    },
                )
            })();
            let (ae, be) = if capture {
                let traces = (
                    self.target.take_routing_trace(a.ticket),
                    self.target.take_routing_trace(b.ticket),
                );
                self.target.set_routing_trace(false);
                traces
            } else {
                (None, None)
            };
            let ([al, bl], [ap, bp]) = match result {
                Ok(forward) => forward,
                Err(error) => {
                    let left = self.cache.discard(a.ticket);
                    let right = self.cache.discard(b.ticket);
                    left.and(right).map_err(internal)?;
                    return Err(internal(error));
                }
            };
            if let Err(error) = self.finish_step(left, a, al, ae, ap) {
                self.cache.discard(b.ticket).map_err(internal)?;
                return Err(error);
            }
            self.finish_step(right, b, bl, be, bp)
        } else {
            if capture {
                self.target.set_routing_trace(true);
            }
            let greedy_argmax = !independent
                && matches!(left.policy, VerificationPolicy::PlainQ1 | VerificationPolicy::Batch)
                && self.is_unpenalized_greedy(left.slot);
            let argmax_result = if greedy_argmax {
                self.cache
                    .target(a.ticket)
                    .map_err(|e| e.to_string())
                    .and_then(|plan| {
                        let _timing = a.work.host("target_wall");
                        self.target
                            .forward_argmax(&plan, HeadRows::All, |_, rank| a.work.enter(rank))
                    })
            } else {
                Ok(None)
            };
            match argmax_result {
                Ok(Some(ids)) => {
                    let experts = if capture {
                        let trace = self.target.take_routing_trace(a.ticket);
                        self.target.set_routing_trace(false);
                        trace
                    } else {
                        None
                    };
                    let launches = self.target.last_pack32_expert_dispatches();
                    return self.finish_step_argmax(left, a, ids, experts, launches);
                }
                Err(error) => {
                    if capture {
                        self.target.set_routing_trace(false);
                    }
                    self.cache.discard(a.ticket).map_err(internal)?;
                    return Err(internal(error));
                }
                Ok(None) => {}
            }
            let result = self
                .cache
                .target(a.ticket)
                .map_err(|e| e.to_string())
                .and_then(|plan| {
                    let _timing = a.work.host("target_wall");
                    self.target
                        .forward(&plan, HeadRows::All, independent, |_, rank| {
                            a.work.enter(rank)
                        })
                });
            let experts = if capture {
                let trace = self.target.take_routing_trace(a.ticket);
                self.target.set_routing_trace(false);
                trace
            } else {
                None
            };
            match result {
                Ok(logits) => {
                    let launches = self.target.last_pack32_expert_dispatches();
                    self.finish_step(left, a, logits, experts, launches)
                }
                Err(error) => {
                    self.cache.discard(a.ticket).map_err(internal)?;
                    Err(internal(error))
                }
            }
        }
    }

    pub(super) fn rounds(
        &mut self,
        inputs: &[Input<'_>],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.batch(inputs.iter().map(|i| i.slot), |backend| {
            backend.run_rounds(inputs)
        })
    }

    pub(super) fn is_unpenalized_greedy(&self, slot: Slot) -> bool {
        let s = self.session(slot).sampler.sampling();
        s.is_greedy()
            && s.repetition_penalty == 1.0
            && s.presence_penalty == 0.0
            && s.frequency_penalty == 0.0
    }

    fn discard_remaining_steps(&mut self, steps: &mut [Option<Step<P::Work>>]) {
        for slot in steps.iter_mut() {
            if let Some(step) = slot.take() {
                let _ = self.cache.discard(step.ticket);
            }
        }
    }

    fn settle_batch_group(
        &mut self,
        lanes: &mut [Lane],
        steps: &mut [Option<Step<P::Work>>],
        group: &[usize],
        out: BatchHeadOut,
    ) -> Result<(), ApiError> {
        match out {
            BatchHeadOut::Argmax(id_groups) => {
                if id_groups.len() != group.len() {
                    return Err(internal("wrong number of fused argmax groups"));
                }
                for (&lane_idx, ids) in group.iter().zip(id_groups) {
                    let step = steps[lane_idx].take().expect("matching step");
                    self.finish_step_argmax(&mut lanes[lane_idx], step, ids, None, [0, 0])?;
                }
            }
            BatchHeadOut::Logits(logit_groups) => {
                if logit_groups.len() != group.len() {
                    return Err(internal("wrong number of fused logit groups"));
                }
                for (&lane_idx, logits) in group.iter().zip(logit_groups) {
                    let step = steps[lane_idx].take().expect("matching step");
                    self.finish_step(&mut lanes[lane_idx], step, logits, None, [0, 0])?;
                }
            }
        }
        Ok(())
    }

    fn run_rounds_fused(&mut self, inputs: &[Input<'_>]) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let wall = self.profiling.wall(inputs[0].slot, "round_wall");
        let started = self.trace.as_ref().map(|_| Instant::now());
        let mut lanes = inputs
            .iter()
            .map(|i| self.lane(i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut steps: Vec<Option<Step<P::Work>>> = Vec::with_capacity(lanes.len());
        for lane in &lanes {
            match self.begin_step(lane, None) {
                Ok(step) => steps.push(Some(step)),
                Err(error) => {
                    self.discard_remaining_steps(&mut steps);
                    return Err(error);
                }
            }
        }
        let max_stage = self.cache.layout().max_stage_rows();
        let lane_rows: Vec<usize> = lanes.iter().map(|l| l.next_inputs().len()).collect();
        let lane_greedy: Vec<bool> = lanes
            .iter()
            .map(|l| self.is_unpenalized_greedy(l.slot))
            .collect();
        let waves = match plan_fused_waves(&lane_rows, &lane_greedy, max_stage) {
            Ok(waves) => waves,
            Err(reason) => {
                self.discard_remaining_steps(&mut steps);
                return Err(internal(reason));
            }
        };

        for wave in waves {
            match wave {
                FusedWave::Single { indices, greedy } => {
                    let out = {
                        let plans_res = indices
                            .iter()
                            .map(|&idx| {
                                let ticket = steps[idx].as_ref().expect("active step").ticket;
                                self.cache.target(ticket).map_err(|e| e.to_string())
                            })
                            .collect::<Result<Vec<_>, _>>();
                        plans_res.and_then(|plans| {
                            let refs: Vec<&_> = plans.iter().collect();
                            self.target.forward_batch(&refs, greedy)
                        })
                    };
                    let out = match out {
                        Ok(out) => out,
                        Err(error) => {
                            self.discard_remaining_steps(&mut steps);
                            return Err(internal(error));
                        }
                    };
                    if let Err(err) = self.settle_batch_group(&mut lanes, &mut steps, &indices, out)
                    {
                        self.discard_remaining_steps(&mut steps);
                        return Err(err);
                    }
                }
                FusedWave::Pair {
                    group_a,
                    group_b,
                    greedy_a,
                    greedy_b,
                } => {
                    let begin = {
                        let plans_a = group_a
                            .iter()
                            .map(|&idx| {
                                let ticket = steps[idx].as_ref().expect("active step").ticket;
                                self.cache.target(ticket).map_err(|e| e.to_string())
                            })
                            .collect::<Result<Vec<_>, _>>();
                        let plans_b = group_b
                            .iter()
                            .map(|&idx| {
                                let ticket = steps[idx].as_ref().expect("active step").ticket;
                                self.cache.target(ticket).map_err(|e| e.to_string())
                            })
                            .collect::<Result<Vec<_>, _>>();
                        plans_a.and_then(|pa| {
                            plans_b.and_then(|pb| {
                                let refs_a: Vec<&_> = pa.iter().collect();
                                let refs_b: Vec<&_> = pb.iter().collect();
                                self.target
                                    .forward_batch_pair_begin(&refs_a, &refs_b, greedy_a, greedy_b)
                            })
                        })
                    };
                    let begin = match begin {
                        Ok(begin) => begin,
                        Err(error) => {
                            self.discard_remaining_steps(&mut steps);
                            return Err(internal(error));
                        }
                    };
                    match begin {
                        BatchPairBegin::Completed([out_a, out_b]) => {
                            if let Err(err) =
                                self.settle_batch_group(&mut lanes, &mut steps, &group_a, out_a)
                            {
                                self.discard_remaining_steps(&mut steps);
                                return Err(err);
                            }
                            if let Err(err) =
                                self.settle_batch_group(&mut lanes, &mut steps, &group_b, out_b)
                            {
                                self.discard_remaining_steps(&mut steps);
                                return Err(err);
                            }
                        }
                        BatchPairBegin::GroupBInflight(out_a) => {
                            // Overlap Group A's CPU verification decision, sampler commit, and
                            // Rank 0 cache commit copies with Group B executing on GPU 1.
                            if let Err(err) =
                                self.settle_batch_group(&mut lanes, &mut steps, &group_a, out_a)
                            {
                                let _ = self.target.drain_streams();
                                self.discard_remaining_steps(&mut steps);
                                return Err(err);
                            }
                            let b_rows: Vec<usize> =
                                group_b.iter().map(|&idx| lane_rows[idx]).collect();
                            let out_b = match self
                                .target
                                .forward_batch_pair_finish(&b_rows, greedy_b)
                            {
                                Ok(out_b) => out_b,
                                Err(error) => {
                                    let _ = self.target.drain_streams();
                                    self.discard_remaining_steps(&mut steps);
                                    return Err(internal(error));
                                }
                            };
                            if let Err(err) =
                                self.settle_batch_group(&mut lanes, &mut steps, &group_b, out_b)
                            {
                                self.discard_remaining_steps(&mut steps);
                                return Err(err);
                            }
                        }
                    }
                }
            }
        }

        for lane in &mut lanes {
            self.session_mut(lane.slot).draft = None;
            let next = *lane.outcome.emitted.last().expect("completed target round");
            if lane.policy != VerificationPolicy::PlainQ1
                && lane.outcome.emitted.len() < lane.remaining
                && i64::from(next) != EOS
            {
                lane.outcome.next_drafts =
                    self.propose(lane.slot, next, Phase::NextProposal, None)?;
            }
        }
        let elapsed_ms = started.map(|started| started.elapsed().as_secs_f64() * 1e3);
        drop(wall);
        if let Some(ms) = elapsed_ms {
            let timing = RoundTiming::Single(ms);
            for (lane, input) in lanes.iter().zip(inputs) {
                if let Some(record) = self.session_mut(lane.slot).trace.as_mut() {
                    record.round(
                        lane.policy,
                        &lane.forwards,
                        input.drafts.map_or(&[][..], |(d, _)| d),
                        lane.matches,
                        &lane.outcome,
                        &timing,
                        false,
                    );
                }
            }
        }
        if P::Work::ENABLED {
            for i in inputs {
                self.profiling.advance(i.slot);
            }
        }
        Ok(lanes.into_iter().map(|lane| lane.outcome).collect())
    }

    fn run_rounds(&mut self, inputs: &[Input<'_>]) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let capture = self.trace.as_ref().is_some_and(|t| t.experts);
        if inputs.len() >= 2
            && !capture
            && self.target.supports_fast_batch()
            && matches!(
                self.verification,
                VerificationPolicy::PlainQ1 | VerificationPolicy::Batch
            )
        {
            return self.run_rounds_fused(inputs);
        }
        let mut output = Vec::with_capacity(inputs.len());
        for pair in inputs.chunks(if self.pipeline { 2 } else { 1 }) {
            let wall = self.profiling.wall(pair[0].slot, "round_wall");
            let started = self.trace.as_ref().map(|_| Instant::now());
            let group = (pair.len() == 2 && (P::Work::ENABLED || started.is_some())).then(|| {
                self.group += 1;
                self.group
            });
            let mut lanes = pair
                .iter()
                .map(|i| self.lane(i))
                .collect::<Result<Vec<_>, _>>()?;
            loop {
                let mut active = lanes.iter_mut().filter(|lane| !lane.done);
                let Some(first) = active.next() else {
                    break;
                };
                self.target_step(first, active.next(), group, capture)?;
            }
            for lane in &mut lanes {
                self.session_mut(lane.slot).draft = None;
                let next = *lane.outcome.emitted.last().expect("completed target round");
                if lane.policy != VerificationPolicy::PlainQ1
                    && lane.outcome.emitted.len() < lane.remaining
                    && i64::from(next) != EOS
                {
                    lane.outcome.next_drafts =
                        self.propose(lane.slot, next, Phase::NextProposal, group)?;
                }
            }
            let elapsed_ms = started.map(|started| started.elapsed().as_secs_f64() * 1e3);
            drop(wall);
            if let Some(ms) = elapsed_ms {
                let timing = if let Some(group) = group {
                    let ids: Vec<_> = lanes
                        .iter()
                        .filter_map(|lane| {
                            self.session(lane.slot)
                                .trace
                                .as_ref()
                                .map(|t| &t.response_id)
                        })
                        .collect();
                    let trace = self.trace.as_ref().expect("enabled trace");
                    RoundTiming::Paired(
                        serde_json::json!({"group_id":group_id(&trace.instance, group),"response_ids":ids,"elapsed_ms":ms,"expert_batch":"separate"}),
                    )
                } else {
                    RoundTiming::Single(ms)
                };
                for (lane, input) in lanes.iter().zip(pair) {
                    if let Some(record) = self.session_mut(lane.slot).trace.as_mut() {
                        record.round(
                            lane.policy,
                            &lane.forwards,
                            input.drafts.map_or(&[][..], |(d, _)| d),
                            lane.matches,
                            &lane.outcome,
                            &timing,
                            capture,
                        );
                    }
                }
            }
            output.extend(lanes.into_iter().map(|lane| lane.outcome));
        }
        if P::Work::ENABLED {
            for i in inputs {
                self.profiling.advance(i.slot);
            }
        }
        Ok(output)
    }

    fn stage_decode_group(
        &mut self,
        inputs: &[BatchDecodeInput<Slot>],
    ) -> Result<StagedDecode<P::Work>, ApiError> {
        let max_stage = self.cache.layout().max_stage_rows();
        if inputs.is_empty() || inputs.len() > max_stage {
            return Err(internal(
                "pipelined decode group size is empty or exceeds stage capacity",
            ));
        }
        let started = self.trace.as_ref().map(|_| Instant::now());
        let mut lanes = Vec::with_capacity(inputs.len());
        for input in inputs {
            let forced_buf;
            let forced: &[(usize, i32)] = match input.forced {
                Some(tok) => {
                    forced_buf = [(0usize, tok)];
                    &forced_buf
                }
                None => &[],
            };
            lanes.push(self.lane(&Input {
                slot: input.slot,
                anchor: input.token,
                forced,
                drafts: None,
            })?);
        }
        let greedy = lanes.iter().all(|l| self.is_unpenalized_greedy(l.slot));
        let row_counts: Vec<usize> = lanes.iter().map(|l| l.next_inputs().len()).collect();
        let mut steps = Vec::with_capacity(lanes.len());
        for lane in &lanes {
            match self.begin_step(lane, None) {
                Ok(step) => steps.push(Some(step)),
                Err(error) => {
                    self.discard_remaining_steps(&mut steps);
                    return Err(error);
                }
            }
        }
        Ok(StagedDecode {
            lanes,
            steps,
            row_counts,
            greedy,
            started,
        })
    }

    fn launch_staged_rank0_async(&mut self, staged: &StagedDecode<P::Work>) -> Result<(), String> {
        let plans = staged
            .steps
            .iter()
            .map(|step| {
                let ticket = step.as_ref().expect("active step").ticket;
                self.cache.target(ticket).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&_> = plans.iter().collect();
        self.target.forward_batch_rank0_async(&refs)
    }

    fn launch_staged_handoff_and_rank1_async(
        &mut self,
        staged: &StagedDecode<P::Work>,
    ) -> Result<(), String> {
        let plans = staged
            .steps
            .iter()
            .map(|step| {
                let ticket = step.as_ref().expect("active step").ticket;
                self.cache.target(ticket).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&_> = plans.iter().collect();
        self.target.forward_batch_handoff_and_rank1_async(&refs)
    }

    fn finish_settled_decode(&mut self, staged: StagedDecode<P::Work>) -> Vec<BatchDecodeOutcome> {
        if let Some(started) = staged.started {
            let timing = RoundTiming::Single(started.elapsed().as_secs_f64() * 1e3);
            for lane in &staged.lanes {
                if let Some(record) = self.session_mut(lane.slot).trace.as_mut() {
                    record.round(
                        lane.policy,
                        &lane.forwards,
                        &[],
                        lane.matches,
                        &lane.outcome,
                        &timing,
                        false,
                    );
                }
            }
        }
        if P::Work::ENABLED {
            for lane in &staged.lanes {
                self.profiling.advance(lane.slot);
            }
        }
        staged
            .lanes
            .into_iter()
            .map(|lane| BatchDecodeOutcome {
                next_token: lane.outcome.emitted[0],
                replaced: lane.outcome.replaced.first().map(|&(_, token)| token),
            })
            .collect()
    }

    pub(super) fn decode_step_pipelined_impl(
        &mut self,
        inputs: &[BatchDecodeInput<Slot>],
    ) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        self.check_healthy()?;
        if !self.target.supports_decode_pipeline() {
            return Err(internal("continuous decode pipeline unsupported on target"));
        }
        if self.staged_prefill.is_some() {
            return Err(internal(
                "cannot pipeline decode while a prefill step is staged",
            ));
        }
        let prev = self.staged_decode.take();
        let mut curr = match self.stage_decode_group(inputs) {
            Ok(curr) => curr,
            Err(err) => {
                if let Some(mut prev) = prev {
                    let _ = self.target.drain_streams();
                    self.discard_remaining_steps(&mut prev.steps);
                }
                return Err(err);
            }
        };
        let Some(mut prev) = prev else {
            // Opening fill: launch `curr` asynchronously on GPU 0 and return immediately.
            if let Err(err) = self.launch_staged_rank0_async(&curr) {
                let _ = self.target.drain_streams();
                self.discard_remaining_steps(&mut curr.steps);
                return Err(internal(err));
            }
            self.staged_decode = Some(curr);
            return Ok(Vec::new());
        };
        // Steady-state cross-step overlap:
        // 1. Handoff `prev` GPU 0 -> GPU 1 + launch `prev` asynchronously on GPU 1.
        if let Err(err) = self.launch_staged_handoff_and_rank1_async(&prev) {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            self.discard_remaining_steps(&mut curr.steps);
            return Err(internal(err));
        }
        // 2. Immediately launch `curr` asynchronously on GPU 0 concurrently with `prev` on GPU 1.
        if let Err(err) = self.launch_staged_rank0_async(&curr) {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            self.discard_remaining_steps(&mut curr.steps);
            return Err(internal(err));
        }
        // 3. Read `prev`'s head output on GPU 1 (drains ONLY GPU 1 while GPU 0 runs `curr`).
        let out_prev = match self
            .target
            .forward_batch_rank1_head(&prev.row_counts, prev.greedy)
        {
            Ok(out) => out,
            Err(err) => {
                let _ = self.target.drain_streams();
                self.discard_remaining_steps(&mut prev.steps);
                self.discard_remaining_steps(&mut curr.steps);
                return Err(internal(err));
            }
        };
        // 4. Settle `prev` (CPU decision, sampler commit, and async Rank 1 + Rank 0 cache
        //    commit copies on `prev`'s disjoint slots) while `curr` stays in-flight on GPU 0.
        let before = self.commit_attempts;
        let prev_slots: Vec<Slot> = prev.lanes.iter().map(|l| l.slot).collect();
        let indices: Vec<usize> = (0..prev.lanes.len()).collect();
        if let Err(err) =
            self.settle_batch_group(&mut prev.lanes, &mut prev.steps, &indices, out_prev)
        {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            self.discard_remaining_steps(&mut curr.steps);
            if self.commit_attempts != before {
                let curr_slots = curr.lanes.iter().map(|l| l.slot);
                return Err(
                    self.retire_poisoned_slots(prev_slots.into_iter().chain(curr_slots), err)
                );
            }
            return Err(err);
        }
        let outcomes = self.finish_settled_decode(prev);
        self.staged_decode = Some(curr);
        Ok(outcomes)
    }

    pub(super) fn decode_pipeline_drain_impl(&mut self) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        let Some(mut prev) = self.staged_decode.take() else {
            return Ok(Vec::new());
        };
        if let Err(err) = self.check_healthy() {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            return Err(err);
        }
        if let Err(err) = self.launch_staged_handoff_and_rank1_async(&prev) {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            return Err(internal(err));
        }
        let out_prev = match self
            .target
            .forward_batch_rank1_head(&prev.row_counts, prev.greedy)
        {
            Ok(out) => out,
            Err(err) => {
                let _ = self.target.drain_streams();
                self.discard_remaining_steps(&mut prev.steps);
                return Err(internal(err));
            }
        };
        if let Err(err) = self.target.drain_streams() {
            self.discard_remaining_steps(&mut prev.steps);
            return Err(internal(err));
        }
        let before = self.commit_attempts;
        let prev_slots: Vec<Slot> = prev.lanes.iter().map(|l| l.slot).collect();
        let indices: Vec<usize> = (0..prev.lanes.len()).collect();
        if let Err(err) =
            self.settle_batch_group(&mut prev.lanes, &mut prev.steps, &indices, out_prev)
        {
            let _ = self.target.drain_streams();
            self.discard_remaining_steps(&mut prev.steps);
            if self.commit_attempts != before {
                return Err(self.retire_poisoned_slots(prev_slots.into_iter(), err));
            }
            return Err(err);
        }
        Ok(self.finish_settled_decode(prev))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum FusedWave {
    Single {
        indices: Vec<usize>,
        greedy: bool,
    },
    Pair {
        group_a: Vec<usize>,
        group_b: Vec<usize>,
        greedy_a: bool,
        greedy_b: bool,
    },
}

fn partition_pair(
    indices: &[usize],
    rows: &[usize],
    greedy: &[bool],
    max_stage: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    if indices.len() < 2 {
        return None;
    }
    let total_rows: usize = indices.iter().map(|&i| rows[i]).sum();
    if total_rows > 2 * max_stage {
        return None;
    }
    let first_r = rows[indices[0]];
    let first_g = greedy[indices[0]];
    let rows_uniform = indices.iter().all(|&i| rows[i] == first_r);
    let greedy_uniform = indices.iter().all(|&i| greedy[i] == first_g);
    if rows_uniform && greedy_uniform {
        let mid = indices.len() / 2;
        if mid * first_r <= max_stage && (indices.len() - mid) * first_r <= max_stage {
            return Some((indices[..mid].to_vec(), indices[mid..].to_vec()));
        }
    }

    let mut g_list = Vec::new();
    let mut s_list = Vec::new();
    for &i in indices {
        if greedy[i] {
            g_list.push(i);
        } else {
            s_list.push(i);
        }
    }
    if !rows_uniform {
        g_list.sort_by(|&a, &b| rows[b].cmp(&rows[a]));
        s_list.sort_by(|&a, &b| rows[b].cmp(&rows[a]));
    }

    let mut group_a = Vec::with_capacity(indices.len().div_ceil(2));
    let mut group_b = Vec::with_capacity(indices.len().div_ceil(2));
    let mut rows_a = 0usize;
    let mut rows_b = 0usize;

    if g_list.is_empty() || s_list.is_empty() {
        // Homogeneous greedy/sampled with unequal row counts: LPT load balance across A/B.
        let ordered = if g_list.is_empty() { s_list } else { g_list };
        let total_lanes = ordered.len();
        for (pos, idx) in ordered.into_iter().enumerate() {
            let r = rows[idx];
            let rem_after = total_lanes - pos - 1;
            let must_a = group_a.is_empty() && rem_after == 0;
            let must_b = group_b.is_empty() && rem_after == 0;
            let fits_a = rows_a + r <= max_stage;
            let fits_b = rows_b + r <= max_stage;
            if must_a {
                if !fits_a {
                    return None;
                }
                group_a.push(idx);
                rows_a += r;
            } else if must_b {
                if !fits_b {
                    return None;
                }
                group_b.push(idx);
                rows_b += r;
            } else if fits_a && (!fits_b || rows_a <= rows_b) {
                group_a.push(idx);
                rows_a += r;
            } else if fits_b {
                group_b.push(idx);
                rows_b += r;
            } else {
                return None;
            }
        }
    } else {
        // Mixed greedy + sampled: pack greedy lanes into Group A first (up to target_a) so
        // Group A stays pure-greedy (GPU argmax) whenever enough greedy lanes exist, while
        // keeping Group A and Group B row-balanced.
        let target_a = (total_rows / 2).min(max_stage);
        let max_b = (total_rows - target_a).min(max_stage);
        for idx in g_list {
            let r = rows[idx];
            if (rows_a == 0 || rows_a + r <= target_a) && rows_a + r <= max_stage {
                group_a.push(idx);
                rows_a += r;
            } else if rows_b + r <= max_stage {
                group_b.push(idx);
                rows_b += r;
            } else if rows_a + r <= max_stage {
                group_a.push(idx);
                rows_a += r;
            } else {
                return None;
            }
        }
        for idx in s_list {
            let r = rows[idx];
            if rows_b + r <= max_b && rows_b + r <= max_stage {
                group_b.push(idx);
                rows_b += r;
            } else if rows_a + r <= max_stage && (rows_b + r > max_stage || rows_a <= rows_b) {
                group_a.push(idx);
                rows_a += r;
            } else if rows_b + r <= max_stage {
                group_b.push(idx);
                rows_b += r;
            } else {
                return None;
            }
        }
    }

    if group_a.is_empty() || group_b.is_empty() || rows_a > max_stage || rows_b > max_stage {
        return None;
    }
    Some((group_a, group_b))
}

fn plan_fused_waves(
    rows: &[usize],
    greedy: &[bool],
    max_stage: usize,
) -> Result<Vec<FusedWave>, &'static str> {
    if rows.is_empty()
        || rows.len() != greedy.len()
        || rows.iter().any(|&r| r == 0 || r > max_stage)
    {
        return Err("fused batch row count exceeds stage capacity");
    }
    let all: Vec<usize> = (0..rows.len()).collect();
    let total_rows: usize = rows.iter().sum();
    if rows.len() < 4 && total_rows <= max_stage {
        return Ok(vec![FusedWave::Single {
            greedy: greedy.iter().all(|&g| g),
            indices: all,
        }]);
    }
    if let Some((group_a, group_b)) = partition_pair(&all, rows, greedy, max_stage) {
        let greedy_a = group_a.iter().all(|&i| greedy[i]);
        let greedy_b = group_b.iter().all(|&i| greedy[i]);
        return Ok(vec![FusedWave::Pair {
            group_a,
            group_b,
            greedy_a,
            greedy_b,
        }]);
    }

    // Multi-wave fallback when total rows exceed 2 * max_stage: pack into waves of up to
    // 2 * max_stage rows and pair each wave when possible.
    let mut waves = Vec::new();
    let mut cursor = 0usize;
    while cursor < all.len() {
        let mut wave_end = cursor;
        let mut wave_rows = 0usize;
        while wave_end < all.len() && wave_rows + rows[wave_end] <= 2 * max_stage {
            wave_rows += rows[wave_end];
            wave_end += 1;
        }
        let slice = &all[cursor..wave_end];
        if slice.len() >= 2
            && (slice.len() >= 4 || wave_rows > max_stage)
            && let Some((group_a, group_b)) = partition_pair(slice, rows, greedy, max_stage)
        {
            let greedy_a = group_a.iter().all(|&i| greedy[i]);
            let greedy_b = group_b.iter().all(|&i| greedy[i]);
            waves.push(FusedWave::Pair {
                group_a,
                group_b,
                greedy_a,
                greedy_b,
            });
            cursor = wave_end;
            continue;
        }
        // Single-group sub-wave bounded by max_stage.
        let mut single_end = cursor;
        let mut single_rows = 0usize;
        while single_end < all.len() && single_rows + rows[single_end] <= max_stage {
            single_rows += rows[single_end];
            single_end += 1;
        }
        let single = all[cursor..single_end].to_vec();
        let single_greedy = single.iter().all(|&i| greedy[i]);
        waves.push(FusedWave::Single {
            indices: single,
            greedy: single_greedy,
        });
        cursor = single_end;
    }
    Ok(waves)
}

#[cfg(test)]
mod fused_plan_tests {
    use super::*;

    #[test]
    fn balanced_c8_and_c16_pure_greedy_splits() {
        let c16 = plan_fused_waves(&[1; 16], &[true; 16], 64).unwrap();
        assert_eq!(
            c16,
            vec![FusedWave::Pair {
                group_a: (0..8).collect(),
                group_b: (8..16).collect(),
                greedy_a: true,
                greedy_b: true,
            }]
        );
        let c8 = plan_fused_waves(&[1; 8], &[true; 8], 64).unwrap();
        assert_eq!(
            c8,
            vec![FusedWave::Pair {
                group_a: (0..4).collect(),
                group_b: (4..8).collect(),
                greedy_a: true,
                greedy_b: true,
            }]
        );
        let c2 = plan_fused_waves(&[1; 2], &[true; 2], 64).unwrap();
        assert_eq!(
            c2,
            vec![FusedWave::Single {
                indices: vec![0, 1],
                greedy: true,
            }]
        );
    }

    #[test]
    fn mixed_greedy_and_sampled_preserves_greedy_half_batch_and_balance() {
        // 15 greedy + 1 sampled at index 0 -> Group A gets 8 pure-greedy lanes (GPU argmax!)
        // and Group B gets 7 greedy + 1 sampled (balanced 8+8).
        let mut greedy = [true; 16];
        greedy[0] = false;
        let waves = plan_fused_waves(&[1; 16], &greedy, 64).unwrap();
        assert_eq!(waves.len(), 1);
        let FusedWave::Pair {
            group_a,
            group_b,
            greedy_a,
            greedy_b,
        } = &waves[0]
        else {
            panic!("expected paired wave");
        };
        assert_eq!(group_a.len(), 8);
        assert_eq!(group_b.len(), 8);
        assert!(*greedy_a);
        assert!(!*greedy_b);
        assert!(group_b.contains(&0));

        // 8 greedy + 8 sampled interleaved -> exact 8 greedy in A, 8 sampled in B.
        let interleaved: Vec<bool> = (0..16).map(|i| i % 2 == 0).collect();
        let waves = plan_fused_waves(&[1; 16], &interleaved, 64).unwrap();
        let FusedWave::Pair {
            group_a,
            group_b,
            greedy_a,
            greedy_b,
        } = &waves[0]
        else {
            panic!("expected paired wave");
        };
        assert_eq!(group_a.len(), 8);
        assert_eq!(group_b.len(), 8);
        assert!(*greedy_a);
        assert!(!*greedy_b);
    }

    #[test]
    fn mixed_mtp_row_counts_load_balance_and_multi_wave_overflow() {
        // 4 lanes of 6 rows + 4 lanes of 1 row = 28 rows -> balanced 14 + 14 (not 24 + 4).
        let rows = [6, 6, 6, 6, 1, 1, 1, 1];
        let waves = plan_fused_waves(&rows, &[true; 8], 16).unwrap();
        assert_eq!(waves.len(), 1);
        let FusedWave::Pair {
            group_a,
            group_b,
            greedy_a,
            greedy_b,
        } = &waves[0]
        else {
            panic!("expected paired wave");
        };
        let sum_a: usize = group_a.iter().map(|&i| rows[i]).sum();
        let sum_b: usize = group_b.iter().map(|&i| rows[i]).sum();
        assert_eq!((sum_a, sum_b), (14, 14));
        assert!(*greedy_a && *greedy_b);

        // 16 lanes of 6 rows = 96 rows with max_stage = 32 -> splits cleanly into 2 waves
        // covering all 16 lanes with zero errors.
        let waves = plan_fused_waves(&[6; 16], &[true; 16], 32).unwrap();
        let mut seen = Vec::new();
        for wave in waves {
            match wave {
                FusedWave::Single { indices, .. } => {
                    assert!(indices.len() * 6 <= 32);
                    seen.extend(indices);
                }
                FusedWave::Pair {
                    group_a, group_b, ..
                } => {
                    assert!(group_a.len() * 6 <= 32);
                    assert!(group_b.len() * 6 <= 32);
                    seen.extend(group_a);
                    seen.extend(group_b);
                }
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..16).collect::<Vec<_>>());
    }
}
