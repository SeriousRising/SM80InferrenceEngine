use std::time::Instant;

use super::mtp::{Accepted, greedy_accept};
use super::{DecodeRequest, ExecutorError, Layer0Executor, Request, StepTiming};

/// `cuDeviceCanAccessPeer` result for the two PP devices, both directions.
/// The payload still moves through pinned host staging either way (the
/// executor stages rank inputs from host buffers); this probe tells the
/// operator whether a future device-to-device staging bypass can work on
/// this rig at all. Directions are independent on asymmetric PCIe topologies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeerAccess {
    pub rank0_to_rank1: bool,
    pub rank1_to_rank0: bool,
}

impl PeerAccess {
    pub fn both(self) -> bool {
        self.rank0_to_rank1 && self.rank1_to_rank0
    }
}

#[derive(Clone, Debug)]
pub struct TwoRankStep {
    pub next_token: i32,
    /// Rank-1 argmax after every input token; empty unless rank 1 ran with
    /// `head_multi` (MTP verification, docs/mtp.md).
    pub argmax: Vec<i32>,
    /// Rank-1 pre-mixer multi rows `[tokens, 10240]`; empty like `argmax`.
    pub multi_bf16: Vec<u16>,
    /// Rank-1 top-2 margin per input token; empty unless `head_margins`.
    pub margins: Vec<super::TokenMargin>,
    pub rank0: StepTiming,
    pub rank1: StepTiming,
    pub rank0_wall_seconds: f64,
    pub rank1_wall_seconds: f64,
}

impl TwoRankStep {
    /// Sequential rank-0 payload D2H plus rank-1 input/payload staging, not a peer-copy time.
    pub fn transfer_seconds(&self) -> f64 {
        self.rank0.output_download_seconds + self.rank1.stage_inputs_seconds
    }

    pub fn rank0_seconds(&self) -> f64 {
        self.rank0_wall_seconds - self.rank0.output_download_seconds
    }

    pub fn rank1_seconds(&self) -> f64 {
        self.rank1_wall_seconds - self.rank1.stage_inputs_seconds
    }

    pub fn has_graph_warmup(&self) -> bool {
        self.rank0.graph.instantiate_seconds.is_some()
            || self.rank1.graph.instantiate_seconds.is_some()
    }
}

pub struct TwoRankGenerator<'ctx0, 'ctx1> {
    rank0: Layer0Executor<'ctx0>,
    rank1: Layer0Executor<'ctx1>,
    request0: Request,
    request1: Request,
}

impl<'ctx0, 'ctx1> TwoRankGenerator<'ctx0, 'ctx1> {
    pub fn new(
        mut rank0: Layer0Executor<'ctx0>,
        mut rank1: Layer0Executor<'ctx1>,
    ) -> Result<Self, ExecutorError> {
        if rank0.layers() != (0..=23).collect::<Vec<_>>()
            || rank1.layers() != (24..=47).collect::<Vec<_>>()
            || !rank0.has_pipeline_payload()
            || !rank1.has_final_head()
        {
            return Err(ExecutorError::InvalidPackage(
                "two-rank generation needs payload on layers 0-23 and the final head on layers 24-47"
                    .to_owned(),
            ));
        }
        let request0 = rank0.acquire()?;
        rank0.initialize_fresh(request0)?;
        let request1 = rank1.acquire()?;
        rank1.initialize_fresh(request1)?;
        Ok(Self {
            rank0,
            rank1,
            request0,
            request1,
        })
    }

    /// Runs one prefill or decode chunk and commits every token. Empty
    /// `rank0_streams` selects token embedding; otherwise it must contain
    /// `[tokens, 10240]` BF16 values (used by mock tests).
    pub fn run_chunk(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
    ) -> Result<TwoRankStep, ExecutorError> {
        let accepted = token_ids.len().saturating_sub(1);
        let step = self.run_verify(token_ids, rank0_streams)?;
        self.commit(accepted)?;
        Ok(step)
    }

    /// Steps both ranks without committing: the caller verifies drafts
    /// against `step.argmax` and then calls [`Self::commit`] with the
    /// accepted count (docs/mtp.md). On error the caller must still commit
    /// or release, as both ranks hold a pending step.
    pub fn run_verify(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
    ) -> Result<TwoRankStep, ExecutorError> {
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "a generation chunk needs at least one token".to_owned(),
            ));
        }
        let input0 = DecodeRequest {
            request: self.request0,
            tokens_bf16: rank0_streams,
            token_ids: token_ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
        };
        let rank0_started = Instant::now();
        let (mut output0, timing0) = self.rank0.step_generation_timed(&[input0])?;
        let rank0_wall_seconds = rank0_started.elapsed().as_secs_f64();
        let payload = std::mem::take(&mut output0.requests[0].payload_bf16);
        let input1 = DecodeRequest {
            request: self.request1,
            tokens_bf16: payload,
            token_ids,
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
        };
        let rank1_started = Instant::now();
        let (output1, timing1) = self.rank1.step_generation_timed(&[input1])?;
        let rank1_wall_seconds = rank1_started.elapsed().as_secs_f64();
        let next_token = output1.requests[0].next_token.ok_or_else(|| {
            ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
        })?;
        Ok(TwoRankStep {
            next_token,
            argmax: output1.requests[0].argmax.clone(),
            multi_bf16: output1.requests[0].multi_bf16.clone(),
            margins: output1.requests[0].margins.clone(),
            rank0: timing0,
            rank1: timing1,
            rank0_wall_seconds,
            rank1_wall_seconds,
        })
    }

    /// Peer-access capability between the two rank devices (probe only; the
    /// transfer stays on pinned host staging, see [`PeerAccess`]).
    pub fn peer_access(&self) -> Result<PeerAccess, ExecutorError> {
        let ordinal0 = self.rank0.context.device_info().ordinal;
        let ordinal1 = self.rank1.context.device_info().ordinal;
        Ok(PeerAccess {
            rank0_to_rank1: self.rank0.context.can_access_peer(ordinal1)?,
            rank1_to_rank0: self.rank1.context.can_access_peer(ordinal0)?,
        })
    }

    /// Commits the pending step on both ranks through input-token index
    /// `accepted` (the executor's commit contract).
    pub fn commit(&mut self, accepted: usize) -> Result<(), ExecutorError> {
        self.rank0.commit(self.request0, accepted)?;
        self.rank1.commit(self.request1, accepted)
    }

    /// One MTP verify round (docs/mtp.md): steps `[current, drafts...]` on
    /// both ranks, greedily accepts against rank 1's per-row argmax, and
    /// commits both ranks through the accepted prefix (commit index =
    /// accepted count, covering `current` plus the accepted drafts — the
    /// exact state a plain `run_chunk` of those tokens would leave).
    /// Requires rank 1 loaded with `head_multi` so `step.argmax` is filled.
    pub fn verify_round(
        &mut self,
        current: i64,
        drafts: &[i32],
        rank0_streams: Vec<u16>,
    ) -> Result<(Accepted, TwoRankStep), ExecutorError> {
        let mut input = vec![current];
        input.extend(drafts.iter().map(|id| i64::from(*id)));
        let step = self.run_verify(input, rank0_streams)?;
        let accepted = greedy_accept(drafts, &step.argmax)?;
        self.commit(accepted.count)?;
        Ok((accepted, step))
    }

    /// Rank 0's PLE n-gram context (the two tokens before its next step).
    pub fn rank0_ngram_context(&self) -> Result<[i64; 2], ExecutorError> {
        self.rank0.ngram_context(self.request0)
    }

    #[cfg(test)]
    pub(crate) fn rank0_executor(&self) -> &Layer0Executor<'ctx0> {
        &self.rank0
    }

    #[cfg(test)]
    pub(crate) fn rank0_request(&self) -> Request {
        self.request0
    }

    pub fn committed_positions(&self) -> Result<(i64, i64), ExecutorError> {
        Ok((
            self.rank0.committed_position(self.request0)?,
            self.rank1.committed_position(self.request1)?,
        ))
    }

    pub fn release(mut self) -> Result<(), ExecutorError> {
        self.rank0.release(self.request0)?;
        self.rank1.release(self.request1)
    }
}
