use std::time::Instant;

use crate::ple::PlePrefetcher;

use super::{DecodeRequest, ExecutorError, Layer0Executor, QwenModelSpec, Request, StepTiming};

/// Log per-batch CUDA graph replay counts every N decode steps.
const GRAPH_LOG_INTERVAL: u64 = 2048;

/// Standard default speculative draft width ceiling before extended K=8 decode buffers.
pub const MAX_DRAFTS: usize = 4;

/// Per-round stop information passed from the scheduler so speculative backends
/// can skip drafting when a request finishes on its emitted tokens.
#[derive(Clone, Debug, Default)]
pub struct MtpDraftStop {
    pub remaining: Vec<usize>,
    pub eos_ids: Vec<i64>,
    pub forbid_tree_verify: bool,
}

impl MtpDraftStop {
    pub fn finishes(&self, index: usize, emitted: &[i32]) -> bool {
        if let Some(&rem) = self.remaining.get(index)
            && emitted.len() >= rem
        {
            return true;
        }
        emitted
            .iter()
            .any(|&tok| self.eos_ids.contains(&i64::from(tok)))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Accepted {
    /// Drafts accepted (the longest prefix equal to the target argmax).
    pub count: usize,
    /// Token emitted at the first rejected slot, or the bonus token when
    /// every draft accepted: always a target argmax.
    pub bonus: i32,
    /// Tokens this round emits: accepted drafts, then `bonus`.
    pub emitted: Vec<i32>,
}

/// Greedy speculative acceptance: accept while `drafts[i] == target_argmax[i]`;
/// emit `target_argmax[count]` last.
pub fn greedy_accept(drafts: &[i32], target_argmax: &[i32]) -> Result<Accepted, ExecutorError> {
    if target_argmax.len() < drafts.len() + 1 {
        return Err(ExecutorError::InvalidBatch(format!(
            "verify of {} drafts needs {} target rows, got {}",
            drafts.len(),
            drafts.len() + 1,
            target_argmax.len()
        )));
    }
    let count = drafts
        .iter()
        .zip(target_argmax)
        .take_while(|(draft, target)| draft == target)
        .count();
    let bonus = target_argmax[count];
    let mut emitted = drafts[..count].to_vec();
    emitted.push(bonus);
    Ok(Accepted {
        count,
        bonus,
        emitted,
    })
}

/// Rows of one request's step with forced tokens: `(row, token)`.
pub type ForcedRows = Vec<(usize, i32)>;

/// [`greedy_accept`] after each `forced` row's target is set to its forced token.
pub fn forced_accept(
    drafts: &[i32],
    targets: &[i32],
    forced: &[(usize, i32)],
) -> Result<(Accepted, ForcedRows), ExecutorError> {
    if forced.is_empty() {
        return Ok((greedy_accept(drafts, targets)?, Vec::new()));
    }
    let mut fixed = targets.to_vec();
    for &(row, token) in forced {
        *fixed.get_mut(row).ok_or_else(|| {
            ExecutorError::InvalidBatch(format!(
                "forced row {row} is outside the step's {} target rows",
                targets.len()
            ))
        })? = token;
    }
    let accepted = greedy_accept(drafts, &fixed)?;
    let replaced = forced
        .iter()
        .filter(|(row, token)| *row <= accepted.count && targets[*row] != *token)
        .map(|(row, _)| (*row, targets[*row]))
        .collect();
    Ok((accepted, replaced))
}

/// The forced rows of request `index` in a batch; an empty `forced` means none.
pub fn forced_rows_of(forced: &[ForcedRows], index: usize) -> &[(usize, i32)] {
    forced.get(index).map_or(&[], Vec::as_slice)
}

#[derive(Clone, Debug, Default)]
pub struct BatchedVerifyTiming {
    pub rank1: StepTiming,
    pub accept_seconds: f64,
    pub commit_rank1_seconds: f64,
}

fn log_graph_steps(rank: usize, executor: &Layer0Executor<'_>) {
    let summary = if executor.graph_step_counts().is_empty() {
        "no graphed decode steps".to_owned()
    } else {
        executor
            .graph_step_counts()
            .iter()
            .map(|(batch, counts)| {
                format!("b{batch}={} replay/{} eager", counts.replayed, counts.eager)
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    match executor.context.memory_info() {
        Ok((free, _)) => eprintln!(
            "sm80-serve: CUDA graph steps rank{rank}: {summary}; free device memory {} MiB",
            free / (1 << 20)
        ),
        Err(error) => eprintln!(
            "sm80-serve: CUDA graph steps rank{rank}: {summary}; free device memory unavailable: {error}"
        ),
    }
}

/// Outcome of one request inside [`SingleRankGenerator::verify_step_dflash2_timed`].
#[derive(Clone, Debug)]
pub struct DFlash2VerifyOutcome {
    pub accepted: Accepted,
    pub replaced: Vec<(usize, i32)>,
    /// Starting flat row of this request's verified tokens inside `dflash2_taps_buffer`.
    /// Committed tap rows are `first_tap_row .. first_tap_row + accepted.count + 1`.
    pub first_tap_row: usize,
    /// Absolute sequence position of `first_tap_row` (the anchor token's position).
    pub committed_start_pos: usize,
}

/// Single-GPU full-model generator wrapping one [`Layer0Executor`] that owns
/// every layer `0..=model.last_layer`, the embedding table, PLE, and final head
/// on a single CUDA device — zero PP=2 transfer and zero peer staging.
pub struct SingleRankGenerator<'ctx> {
    executor: Layer0Executor<'ctx>,
    decode_steps: u64,
}

impl<'ctx> SingleRankGenerator<'ctx> {
    pub fn new(executor: Layer0Executor<'ctx>) -> Result<Self, ExecutorError> {
        let model = executor.model_spec();
        let layers = executor.layers();
        if layers.len() != model.num_layers as usize
            || layers
                .iter()
                .enumerate()
                .any(|(index, &layer)| layer != index as u32)
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "single-GPU generation for {} needs layers 0..={}, got {layers:?}",
                model.name, model.last_layer
            )));
        }
        if !executor.has_embedding() {
            return Err(ExecutorError::InvalidPackage(
                "single-GPU generation needs embed_tokens.weight".to_owned(),
            ));
        }
        if !executor.has_final_head() {
            return Err(ExecutorError::InvalidPackage(
                "single-GPU generation needs the final lm_head".to_owned(),
            ));
        }
        Ok(Self {
            executor,
            decode_steps: 0,
        })
    }

    pub fn model_spec(&self) -> QwenModelSpec {
        self.executor.model_spec()
    }

    pub fn executor(&self) -> &Layer0Executor<'ctx> {
        &self.executor
    }

    pub fn slot_count(&self) -> usize {
        self.executor.slot_count()
    }

    pub fn max_decode_tokens(&self) -> usize {
        self.executor.max_decode_tokens()
    }

    pub fn max_step_tokens(&self) -> usize {
        self.executor.max_step_tokens()
    }

    pub fn dflash2_taps_enabled(&self) -> bool {
        self.executor.dflash2_taps_enabled()
    }

    pub fn set_skip_dflash2_taps(&self, skip: bool) {
        self.executor.set_skip_dflash2_taps(skip);
    }

    pub fn dflash2_taps_buffer(&self) -> Option<&crate::cuda::DeviceBuffer<'ctx, u16>> {
        self.executor.dflash2_taps_buffer()
    }

    pub fn dflash2_taps_device_ptr(&self) -> Option<u64> {
        self.executor.dflash2_taps_device_ptr()
    }

    pub fn dflash2_taps_ready_rows(&self) -> Option<usize> {
        self.executor.dflash2_taps_ready_rows()
    }

    pub fn dflash2_qsa_sidecar_taps_enabled(&self) -> bool {
        self.executor.dflash2_qsa_sidecar_taps_enabled()
    }

    pub fn dflash2_qsa_sel_buffer(&self) -> Option<(&crate::cuda::DeviceBuffer<'ctx, i32>, usize)> {
        self.executor.dflash2_qsa_sel_buffer()
    }

    pub fn dflash2_final_hidden_buffer(&self) -> Option<&crate::cuda::DeviceBuffer<'ctx, u16>> {
        self.executor.dflash2_final_hidden_buffer()
    }

    pub fn set_skip_prefill_lm_head(&self, skip: bool) {
        self.executor.set_skip_prefill_lm_head(skip);
    }

    pub fn admit(&mut self) -> Result<Request, ExecutorError> {
        let request = self.executor.acquire()?;
        if let Err(error) = self.executor.initialize_fresh(request) {
            let _ = self.executor.release(request);
            return Err(error);
        }
        Ok(request)
    }

    pub fn fork(&mut self, source: Request) -> Result<Request, ExecutorError> {
        self.executor.fork(source)
    }

    pub fn release(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.executor.release(request)
    }

    pub fn set_sampling(
        &mut self,
        request: Request,
        sampling: super::sample::Sampling,
        reply_start: usize,
    ) -> Result<(), ExecutorError> {
        self.executor.set_sampling(request, sampling, reply_start)
    }

    pub fn set_draft_proposals(
        &mut self,
        request: Request,
        proposals: Vec<super::sample::Proposal>,
    ) -> Result<(), ExecutorError> {
        self.executor.set_draft_proposals(request, proposals)
    }

    pub fn slot_sampling(&self, request: Request) -> Option<super::sample::Sampling> {
        self.executor.slot_sampling(request)
    }

    pub fn committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        self.executor.committed_position(request)
    }

    pub fn ngram_context(&self, request: Request) -> Result<[i64; 2], ExecutorError> {
        self.executor.ngram_context(request)
    }

    pub fn ple_prefetcher(&self) -> Option<PlePrefetcher> {
        self.executor.ple_prefetcher()
    }

    pub fn prefetch_verify(&self, request: Request, current: i64, drafts: &[i32]) {
        let mut ids = vec![current];
        ids.extend(drafts.iter().map(|id| i64::from(*id)));
        let _ = self.executor.prefetch_token_inputs(request, &ids);
    }

    fn resolve_pending(&mut self, requests: &[Request]) {
        for &request in requests {
            let _ = self.executor.resolve_failed_generation_step(request);
        }
    }

    pub fn prefill_chunk(
        &mut self,
        request: Request,
        token_ids: &[i64],
    ) -> Result<i32, ExecutorError> {
        let limit = self.executor.max_step_tokens();
        if token_ids.is_empty() || token_ids.len() > limit {
            return Err(ExecutorError::InvalidBatch(format!(
                "a prefill chunk needs 1..={limit} tokens"
            )));
        }
        let input = DecodeRequest {
            request,
            tokens_bf16: Vec::new(),
            token_ids: token_ids.to_vec(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        let next_token = (|| -> Result<i32, ExecutorError> {
            let (output, _) = self.executor.step_generation_prompt(&[input], false, false)?;
            let next_token = output.requests[0].next_token.ok_or_else(|| {
                ExecutorError::InvalidBatch(
                    "single-GPU executor returned no greedy token".to_owned(),
                )
            })?;
            self.executor.commit(request, token_ids.len() - 1)?;
            Ok(next_token)
        })();
        match next_token {
            Ok(token) => Ok(token),
            Err(error) => {
                self.resolve_pending(&[request]);
                Err(error)
            }
        }
    }

    pub fn prefill_chunks(&mut self, chunks: &[(Request, &[i64])]) -> Result<Vec<i32>, ExecutorError> {
        let limit = self.executor.max_step_tokens();
        let total: usize = chunks.iter().map(|(_, ids)| ids.len()).sum();
        if chunks.is_empty()
            || chunks.len() > super::MAX_REQUESTS
            || total > limit
            || chunks
                .iter()
                .any(|(_, ids)| ids.is_empty() || ids.len() > limit)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched prefill needs nonempty chunks and at most {limit} flattened rows, got {total}"
            )));
        }
        let requests: Vec<_> = chunks.iter().map(|(request, _)| *request).collect();
        let batch: Vec<DecodeRequest> = chunks
            .iter()
            .map(|(request, ids)| DecodeRequest {
                request: *request,
                tokens_bf16: Vec::new(),
                token_ids: ids.to_vec(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let outputs = (|| -> Result<Vec<i32>, ExecutorError> {
            let (output, _) = self.executor.step_generation_prefill_timed(&batch)?;
            let mut result = Vec::with_capacity(chunks.len());
            let mut commits = Vec::with_capacity(chunks.len());
            for ((request, ids), out) in chunks.iter().zip(output.requests) {
                let next_token = out.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch(
                        "single-GPU executor returned no greedy token".to_owned(),
                    )
                })?;
                commits.push((*request, ids.len() - 1));
                result.push(next_token);
            }
            self.executor.commit_many(&commits)?;
            Ok(result)
        })();
        match outputs {
            Ok(outputs) => Ok(outputs),
            Err(error) => {
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    pub fn decode_step(&mut self, inputs: &[(Request, i64)]) -> Result<Vec<i32>, ExecutorError> {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched decode step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        let batch: Vec<DecodeRequest> = inputs
            .iter()
            .map(|(request, token)| DecodeRequest {
                request: *request,
                tokens_bf16: Vec::new(),
                token_ids: vec![*token],
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let stepped = (|| -> Result<Vec<i32>, ExecutorError> {
            let (output, _) = self.executor.step_generation_timed(&batch)?;
            let mut next_tokens = Vec::with_capacity(inputs.len());
            for out in &output.requests {
                next_tokens.push(out.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch(
                        "single-GPU executor returned no greedy token".to_owned(),
                    )
                })?);
            }
            let commits: Vec<_> = inputs.iter().map(|(request, _)| (*request, 0)).collect();
            self.executor.commit_many(&commits)?;
            Ok(next_tokens)
        })();
        match stepped {
            Ok(next) => Ok(next),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    /// Batched DFlash2 verification step on a single GPU. Runs the target model
    /// with 5-layer DFlash2 hidden taps captured on GPU 0, accepts the longest
    /// matching prefix (greedy or exact sampled via `SlotSampler` +
    /// `draft_proposals`), commits `accepted.count`, and returns the flat tap
    /// row offsets for zero-copy on-GPU projection.
    pub fn verify_step_dflash2_timed(
        &mut self,
        inputs: &[(Request, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<(Vec<DFlash2VerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        let max_drafts = self.max_decode_tokens().saturating_sub(1);
        let max_step_tokens = self.max_step_tokens();
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched DFlash2 verify step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        if !forced.is_empty() && forced.len() != inputs.len() {
            return Err(ExecutorError::InvalidBatch(
                "forced rows must cover every verify input or be empty".to_owned(),
            ));
        }
        let drafts_len = inputs[0].2.len();
        if drafts_len == 0 || drafts_len > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 verify draft count must be in 1..={max_drafts}"
            )));
        }
        if inputs.iter().any(|(_, _, drafts)| drafts.len() != drafts_len) {
            return Err(ExecutorError::InvalidBatch(
                "batched DFlash2 verify needs uniform draft counts".to_owned(),
            ));
        }
        let rows = 1 + drafts_len;
        if inputs.len() * rows > max_step_tokens {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched DFlash2 verify flattened rows {} exceeds limit {max_step_tokens}",
                inputs.len() * rows
            )));
        }
        let mut start_positions = Vec::with_capacity(inputs.len());
        for &(request, _, _) in inputs {
            let pos = self.executor.committed_position(request)?;
            let next_pos = usize::try_from(pos + 1).map_err(|_| {
                ExecutorError::InvalidBatch(format!("invalid committed position {pos}"))
            })?;
            start_positions.push(next_pos);
        }
        let stepped = (|| -> Result<(Vec<DFlash2VerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
            let batch: Vec<DecodeRequest> = inputs
                .iter()
                .map(|(request, current, drafts)| {
                    let mut token_ids = Vec::with_capacity(rows);
                    token_ids.push(*current);
                    token_ids.extend(drafts.iter().map(|&id| i64::from(id)));
                    DecodeRequest {
                        request: *request,
                        tokens_bf16: Vec::new(),
                        token_ids,
                        entry_pending: None,
                        layer_inputs: Vec::new(),
                        mtp_glue: None,
                        device_inputs: false,
                    }
                })
                .collect();
            let (output, timing) = self.executor.step_generation_keep_multi(&batch, false)?;
            let accept_started = Instant::now();
            let mut outcomes = Vec::with_capacity(inputs.len());
            let mut commits = Vec::with_capacity(inputs.len());
            for (index, (((request, _, drafts), out), committed_start_pos)) in inputs
                .iter()
                .zip(output.requests)
                .zip(start_positions)
                .enumerate()
            {
                let (accepted, replaced) =
                    forced_accept(drafts, &out.argmax, forced_rows_of(forced, index))?;
                commits.push((*request, accepted.count));
                outcomes.push(DFlash2VerifyOutcome {
                    accepted,
                    replaced,
                    first_tap_row: index * rows,
                    committed_start_pos,
                });
            }
            let accept_seconds = accept_started.elapsed().as_secs_f64();
            let commit_started = Instant::now();
            self.executor.commit_many(&commits)?;
            let commit_seconds = commit_started.elapsed().as_secs_f64();
            Ok((
                outcomes,
                BatchedVerifyTiming {
                    rank1: timing,
                    accept_seconds,
                    commit_rank1_seconds: commit_seconds,
                },
            ))
        })();
        match stepped {
            Ok(res) => Ok(res),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }
}

impl Drop for SingleRankGenerator<'_> {
    fn drop(&mut self) {
        log_graph_steps(0, &self.executor);
    }
}
