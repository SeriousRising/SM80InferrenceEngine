//! One self-draining target wave: rank 0 A, (rank 1 A + rank 0 B), rank 1 B.
use super::{
    BatchedGenerator, BatchedRequest, DecodeRequest, Device1Worker, ExecutorError, ForcedRows,
    GRAPH_LOG_INTERVAL, Layer0Executor, PendingVerify, PpPayloadMode, StepTiming,
    check_verify_inputs, forced_accept, forced_rows_of, log_graph_steps, verify_rank0_stage_on,
};
use crate::executor::{GenerationStepOutput, mtp::Accepted};
use std::time::{Duration, Instant};

pub(crate) struct VerifiedLane {
    pub request: BatchedRequest,
    pub accepted: Accepted,
    pub replaced: ForcedRows,
}

pub(crate) struct VerifiedGroup<S> {
    pub lanes: Vec<VerifiedLane>,
    pub rows_per_lane: usize,
    pub rank0: S,
    pub rank1: S,
}

#[derive(Clone, Copy)]
struct StageSpan {
    start: Instant,
    end: Instant,
    gpu: Duration,
    replay: bool,
}

impl StageSpan {
    fn new(start: Instant, timing: &StepTiming) -> Self {
        Self {
            start,
            end: Instant::now(),
            gpu: Duration::from_secs_f64(timing.gpu_seconds),
            replay: timing.graph.replay,
        }
    }
}

pub(crate) struct PairTiming {
    pub snapshots: Duration,
    pub rank0_event: Duration,
    pub rank1_event: Duration,
    pub event_overlap_lower_bound: Duration,
}

impl PairTiming {
    fn overlap(a: StageSpan, b: StageSpan) -> Duration {
        // Both CUDA event intervals lie inside their respective CPU calls. The
        // excess over their enclosing wall interval bounds their overlap.
        // These intervals include device idle time between kernel launches.
        let host_overlap = a
            .end
            .min(b.end)
            .saturating_duration_since(a.start.max(b.start));
        let envelope = a.end.max(b.end) - a.start.min(b.start);
        (a.gpu + b.gpu).saturating_sub(envelope).min(host_overlap)
    }
}

struct Rank1Step<'a, 'ctx> {
    executor: &'a mut Layer0Executor<'ctx>,
    inputs: &'a [DecodeRequest],
}

// SAFETY: the worker is joined before the owner can use rank 1 again. Only
// rank 0 executes on the caller. Both ranks own distinct CUDA contexts and
// stream resources. The input batch owns its CPU rows and contains no CUDA
// ownership handles. The peer-copy wait is enqueued before either step.
unsafe impl Send for Rank1Step<'_, '_> {}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<&[DecodeRequest]>();
};

impl Rank1Step<'_, '_> {
    fn run(self) -> Result<(GenerationStepOutput, StageSpan), ExecutorError> {
        let start = Instant::now();
        let (output, timing) = self
            .executor
            .step_generation_keep_multi(self.inputs, false)?;
        Ok((output, StageSpan::new(start, &timing)))
    }
}

type VerifyInput<'a> = (BatchedRequest, i64, &'a [i32]);

impl BatchedGenerator<'_, '_> {
    pub(crate) fn dflash2_devices(&self) -> (i32, i32) {
        (
            self.rank0.context.device_info().ordinal,
            self.rank1.context.device_info().ordinal,
        )
    }

    /// `capture` returns independently owned rows. It runs on the caller after
    /// each rank step and before that rank can overwrite its scratch.
    pub(crate) fn verify_dflash2_pair<S>(
        &mut self,
        inputs: &[VerifyInput<'_>],
        forced: &[ForcedRows],
        mut capture: impl FnMut(&mut Layer0Executor<'_>, usize) -> Result<S, ExecutorError>,
    ) -> Result<([VerifiedGroup<S>; 2], PairTiming), ExecutorError> {
        let split = inputs.len().div_ceil(2);
        let (first, second) = inputs.split_at(split);
        if second.is_empty() || (!forced.is_empty() && forced.len() != inputs.len()) {
            return Err(ExecutorError::InvalidBatch(
                "DFlash2 needs two groups and matching forced rows".into(),
            ));
        }
        let rows = first[0].2.len() + 1;
        if inputs.iter().any(|input| input.2.len() + 1 != rows) {
            return Err(ExecutorError::InvalidBatch(
                "DFlash2 verify lanes must have the same draft count".into(),
            ));
        }
        let devices = self.dflash2_devices();
        if devices.0 == devices.1 {
            return Err(ExecutorError::InvalidBatch(
                "DFlash2 target pipeline needs separate GPUs".into(),
            ));
        }
        for (i, (slot, _, _)) in inputs.iter().enumerate() {
            if inputs[..i].iter().any(|(other, _, _)| {
                slot.rank0.slot_index() == other.rank0.slot_index()
                    || slot.rank1.slot_index() == other.rank1.slot_index()
            }) {
                return Err(ExecutorError::InvalidBatch(
                    "DFlash2 verify lanes must own disjoint slots on both ranks".into(),
                ));
            }
        }
        let (first_forced, second_forced) = forced.split_at(split.min(forced.len()));
        let max_drafts = self.max_decode_tokens().saturating_sub(1);
        let capacity = self.max_step_tokens().min(64);
        check_verify_inputs(first, first_forced, max_drafts, capacity)?;
        check_verify_inputs(second, second_forced, max_drafts, capacity)?;

        let a = self.verify_rank0_stage(first, first_forced)?;
        let run = (|| {
            let mut capture_time = Duration::ZERO;
            let mut snapshot = |rank: &mut Layer0Executor<'_>, group: &PendingVerify| {
                let start = Instant::now();
                let saved = capture(rank, group.requests.len() * rows)?;
                capture_time += start.elapsed();
                Ok::<_, ExecutorError>(saved)
            };
            let a0 = snapshot(&mut self.rank0, &a)?;
            self.dflash2_send_payload(&a, true)?;
            self.decode_steps += 1;
            if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
                log_graph_steps(0, &self.rank0);
                log_graph_steps(1, &self.rank1);
            }

            let peer = self.payload_mode == PpPayloadMode::Peer;
            let worker = self.device1_worker.get_or_insert_with(Device1Worker::spawn);
            let r1 = Rank1Step {
                executor: &mut self.rank1,
                inputs: &a.rank1_batch,
            };
            let rank0 = &mut self.rank0;
            let (staged, finished) = worker.run_scoped(
                move || r1.run(),
                || {
                    let start = Instant::now();
                    let b = verify_rank0_stage_on(rank0, peer, second, second_forced)?;
                    let span = StageSpan::new(start, &b.timing0);
                    Ok::<_, ExecutorError>((b, span))
                },
            );
            let (a_output, a1_span) = finished.map_err(ExecutorError::InvalidBatch)??;
            let (b, b0_span) = staged?;
            let b0 = snapshot(&mut self.rank0, &b)?;
            let a1 = snapshot(&mut self.rank1, &a)?;
            let rank0_event = Duration::from_secs_f64(a.timing0.gpu_seconds) + b0_span.gpu;
            let first_group = self.finish_dflash2_group(a, a_output, a0, a1)?;

            self.dflash2_send_payload(&b, false)?;
            let (b_output, b1_span) = Rank1Step {
                executor: &mut self.rank1,
                inputs: &b.rank1_batch,
            }
            .run()?;
            let b1 = snapshot(&mut self.rank1, &b)?;
            let second_group = self.finish_dflash2_group(b, b_output, b0, b1)?;
            let lower_bound = PairTiming::overlap(b0_span, a1_span);
            let origin = b0_span.start.min(a1_span.start);
            eprintln!(
                "DFlash2 target pair: a={} b={} device0={} device1={} b0_start_us={} b0_end_us={} a1_start_us={} a1_end_us={} b0_event_us={} a1_event_us={} b0_replay={} a1_replay={} event_overlap_lb_us={}",
                first.len(),
                second.len(),
                devices.0,
                devices.1,
                (b0_span.start - origin).as_micros(),
                (b0_span.end - origin).as_micros(),
                (a1_span.start - origin).as_micros(),
                (a1_span.end - origin).as_micros(),
                b0_span.gpu.as_micros(),
                a1_span.gpu.as_micros(),
                b0_span.replay as u8,
                a1_span.replay as u8,
                lower_bound.as_micros()
            );
            Ok((
                [first_group, second_group],
                PairTiming {
                    snapshots: capture_time,
                    rank0_event,
                    rank1_event: a1_span.gpu + b1_span.gpu,
                    event_overlap_lower_bound: lower_bound,
                },
            ))
        })();
        if run.is_err() {
            // A failed peer event may leave a copy reading rank 0. Drain the
            // destination before releasing slots or allowing source reuse.
            if self.payload_mode == PpPayloadMode::Peer {
                let _ = self.rank1.stream.synchronize();
            }
            self.resolve_pending_requests(&inputs.iter().map(|i| i.0).collect::<Vec<_>>());
        }
        run
    }

    fn dflash2_send_payload(
        &self,
        group: &PendingVerify,
        reusing_rank0: bool,
    ) -> Result<(), ExecutorError> {
        if let Some(handle) = group.peer_payload {
            let rows = group
                .rank1_batch
                .iter()
                .map(DecodeRequest::token_count)
                .sum();
            let copy = self
                .rank1
                .copy_peer_payload_handle_into_inputs(handle, rows, false)?;
            if reusing_rank0 {
                self.rank0.wait_for_peer_payload(copy.raw_completion())?;
            }
        }
        Ok(())
    }

    fn finish_dflash2_group<S>(
        &mut self,
        group: PendingVerify,
        output: GenerationStepOutput,
        rank0: S,
        rank1: S,
    ) -> Result<VerifiedGroup<S>, ExecutorError> {
        if output.requests.len() != group.requests.len() {
            return Err(ExecutorError::InvalidBatch(
                "DFlash2 rank 1 returned the wrong number of requests".into(),
            ));
        }
        let rows_per_lane = group.drafts[0].len() + 1;
        let mut lanes = Vec::with_capacity(group.requests.len());
        let mut commits0 = Vec::with_capacity(lanes.capacity());
        let mut commits1 = Vec::with_capacity(lanes.capacity());
        for (i, (request, out)) in group.requests.into_iter().zip(output.requests).enumerate() {
            if out.request != request.rank1 || out.argmax.len() != rows_per_lane {
                return Err(ExecutorError::InvalidBatch(
                    "DFlash2 rank 1 returned incorrect verification rows".into(),
                ));
            }
            let (accepted, replaced) = forced_accept(
                &group.drafts[i],
                &out.argmax,
                forced_rows_of(&group.forced, i),
            )?;
            commits0.push((request.rank0, accepted.count));
            commits1.push((request.rank1, accepted.count));
            lanes.push(VerifiedLane {
                request,
                accepted,
                replaced,
            });
        }
        self.rank0.commit_many(&commits0)?;
        self.rank1.commit_many(&commits1)?;
        Ok(VerifiedGroup {
            lanes,
            rows_per_lane,
            rank0,
            rank1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_overlap_requires_intervals_in_excess_of_joint_wall_time() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let span = |start, end, gpu| StageSpan {
            start: now + ms(start),
            end: now + ms(end),
            gpu: ms(gpu),
            replay: true,
        };
        assert_eq!(
            PairTiming::overlap(span(0, 12, 10), span(12, 24, 10)),
            Duration::ZERO
        );
        assert_eq!(
            PairTiming::overlap(span(0, 15, 5), span(10, 25, 6)),
            Duration::ZERO
        );
        assert_eq!(PairTiming::overlap(span(0, 12, 11), span(4, 18, 12)), ms(5));
    }
}
