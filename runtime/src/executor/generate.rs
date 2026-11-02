use super::{DecodeRequest, ExecutorError, Layer0Executor, Request, StepTiming};

#[derive(Clone, Debug)]
pub struct TwoRankStep {
    pub next_token: i32,
    pub rank0: StepTiming,
    pub rank1: StepTiming,
}

impl TwoRankStep {
    /// Rank 0's payload D2H plus rank 1's payload/metadata H2D staging.
    pub fn transfer_seconds(&self) -> f64 {
        self.rank0.output_download_seconds + self.rank1.stage_inputs_seconds
    }

    pub fn rank0_seconds(&self) -> f64 {
        self.rank0.host_enqueue_seconds + self.rank0.gpu_seconds
    }

    pub fn rank1_seconds(&self) -> f64 {
        self.rank1.host_enqueue_seconds - self.rank1.stage_inputs_seconds
            + self.rank1.gpu_seconds
            + self.rank1.output_download_seconds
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

    /// Runs one prefill or decode chunk. Empty `rank0_streams` selects token embedding;
    /// otherwise it must contain `[tokens, 10240]` BF16 values (used by mock tests).
    pub fn run_chunk(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
    ) -> Result<TwoRankStep, ExecutorError> {
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "a generation chunk needs at least one token".to_owned(),
            ));
        }
        let accepted = token_ids.len() - 1;
        let input0 = DecodeRequest {
            request: self.request0,
            tokens_bf16: rank0_streams,
            token_ids: token_ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
        };
        let (output0, timing0) = self.rank0.step_generation_timed(&[input0])?;
        let payload = output0.requests[0].payload_bf16.clone();
        let input1 = DecodeRequest {
            request: self.request1,
            tokens_bf16: payload,
            token_ids,
            entry_pending: None,
            layer_inputs: Vec::new(),
        };
        let (output1, timing1) = self.rank1.step_generation_timed(&[input1])?;
        let next_token = output1.requests[0].next_token.ok_or_else(|| {
            ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
        })?;
        self.rank0.commit(self.request0, accepted)?;
        self.rank1.commit(self.request1, accepted)?;
        Ok(TwoRankStep {
            next_token,
            rank0: timing0,
            rank1: timing1,
        })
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
