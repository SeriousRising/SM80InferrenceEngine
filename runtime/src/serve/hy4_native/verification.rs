//! A logical verify round can own several physical cache tickets. No output is
//! published until all lanes have drained, committed, and prepared their next drafts.
use super::{Backend, Input, ScopedCopies, Target, head, internal};
use crate::executor::hy4::{EOS, VOCAB};
use crate::executor::hy4_resident::{BatchHeadOut, HeadRows};
use crate::hy4_cache::{Decision, Slot, Ticket};
use crate::hy4_dfly::SLOTS;
use crate::serve::engine::MtpRoundOutcome;
use crate::serve::hy4_native::config::VerificationPolicy;
use crate::serve::hy4_native::nvtx::{Phase, Profiling, RankRanges};
use crate::serve::hy4_native::trace::{ForwardTrace, RoundTiming, group_id};
use crate::serve::openai::ApiError;
use std::time::Instant;

struct Lane {
    slot: Slot,
    policy: VerificationPolicy,
    inputs: Vec<i64>,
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
            &self.inputs[i..=i]
        } else {
            &self.inputs
        }
    }
}

struct Step<W> {
    ticket: Ticket,
    position: u64,
    work: W,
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
            (self.verification, tokens[..width].to_vec(), remaining, None)
        } else {
            let forced = match input.forced {
                [] => None,
                &[(0, token)] => Some(token),
                _ => return Err(internal("plain decode accepts at most one forced row")),
            };
            (VerificationPolicy::PlainQ1, vec![input.anchor], 1, forced)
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
        let drafts: Vec<_> = inputs[1..].iter().map(|&t| t as u32).collect();
        let ticket = self
            .cache
            .begin_verify(
                &mut ScopedCopies(&mut self.target, &work),
                lane.slot,
                inputs[0] as u32,
                &drafts,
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
            let (emitted, matched, replaced) = match lane.policy {
                VerificationPolicy::PlainQ1 => {
                    let sampled = argmax_ids[0];
                    let replaced = lane.forced.filter(|&t| t != sampled).map(|_| (0, sampled));
                    (vec![lane.forced.unwrap_or(sampled)], 0, replaced)
                }
                VerificationPolicy::Batch => {
                    let block = self
                        .session(lane.slot)
                        .draft
                        .as_ref()
                        .ok_or("missing DFly2 proposal")?;
                    let proposals = block.proposals();
                    let mut accepted = 0usize;
                    let mut emitted = Vec::with_capacity(argmax_ids.len());
                    for (i, &token) in argmax_ids.iter().enumerate() {
                        emitted.push(token);
                        let matched = proposals.get(i).is_some_and(|p| p.token == token);
                        accepted += usize::from(matched);
                        if !matched || i64::from(token) == EOS {
                            break;
                        }
                    }
                    (emitted, accepted, None)
                }
                _ => return Err("GPU argmax only applies to PlainQ1 or Batch greedy".into()),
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
            let s = self.session(left.slot).sampler.sampling();
            let greedy_argmax = !independent
                && matches!(left.policy, VerificationPolicy::PlainQ1 | VerificationPolicy::Batch)
                && s.is_greedy()
                && s.repetition_penalty == 1.0
                && s.presence_penalty == 0.0
                && s.frequency_penalty == 0.0;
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

    fn is_unpenalized_greedy(&self, slot: Slot) -> bool {
        let s = self.session(slot).sampler.sampling();
        s.is_greedy()
            && s.repetition_penalty == 1.0
            && s.presence_penalty == 0.0
            && s.frequency_penalty == 0.0
    }

    fn run_rounds_fused(&mut self, inputs: &[Input<'_>]) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let wall = self.profiling.wall(inputs[0].slot, "round_wall");
        let started = self.trace.as_ref().map(|_| Instant::now());
        let mut lanes = inputs
            .iter()
            .map(|i| self.lane(i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut steps = Vec::with_capacity(lanes.len());
        for lane in &lanes {
            match self.begin_step(lane, None) {
                Ok(step) => steps.push(step),
                Err(error) => {
                    for s in steps {
                        let _ = self.cache.discard(s.ticket);
                    }
                    return Err(error);
                }
            }
        }
        let max_stage = self.cache.layout().max_stage_rows();
        let use_pair = lanes.len() >= 4;
        let mid = if use_pair { lanes.len() / 2 } else { lanes.len() };
        let rows_a: usize = lanes[..mid].iter().map(|l| l.next_inputs().len()).sum();
        let rows_b: usize = lanes[mid..].iter().map(|l| l.next_inputs().len()).sum();
        let greedy_a = lanes[..mid]
            .iter()
            .all(|l| self.is_unpenalized_greedy(l.slot));
        let greedy_b = lanes[mid..]
            .iter()
            .all(|l| self.is_unpenalized_greedy(l.slot));

        let head_outs = if rows_a <= max_stage && rows_b <= max_stage {
            let plans_res = steps
                .iter()
                .map(|s| self.cache.target(s.ticket).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>();
            let result = plans_res.and_then(|plans| {
                let refs: Vec<&_> = plans.iter().collect();
                if use_pair {
                    let [a, b] = self.target.forward_batch_pair(
                        &refs[..mid],
                        &refs[mid..],
                        greedy_a,
                        greedy_b,
                    )?;
                    Ok(vec![a, b])
                } else {
                    Ok(vec![self.target.forward_batch(&refs, greedy_a)?])
                }
            });
            match result {
                Ok(outs) => outs,
                Err(error) => {
                    for s in steps {
                        let _ = self.cache.discard(s.ticket);
                    }
                    return Err(internal(error));
                }
            }
        } else {
            for s in steps {
                let _ = self.cache.discard(s.ticket);
            }
            return Err(internal("fused batch row count exceeds stage capacity"));
        };

        let mut step_iter = steps.into_iter();
        let mut lane_idx = 0usize;
        for out in head_outs {
            match out {
                BatchHeadOut::Argmax(id_groups) => {
                    for ids in id_groups {
                        let step = step_iter.next().expect("matching step");
                        if let Err(err) =
                            self.finish_step_argmax(&mut lanes[lane_idx], step, ids, None, [0, 0])
                        {
                            for rest in step_iter {
                                let _ = self.cache.discard(rest.ticket);
                            }
                            return Err(err);
                        }
                        lane_idx += 1;
                    }
                }
                BatchHeadOut::Logits(logit_groups) => {
                    for logits in logit_groups {
                        let step = step_iter.next().expect("matching step");
                        if let Err(err) =
                            self.finish_step(&mut lanes[lane_idx], step, logits, None, [0, 0])
                        {
                            for rest in step_iter {
                                let _ = self.cache.discard(rest.ticket);
                            }
                            return Err(err);
                        }
                        lane_idx += 1;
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
}
