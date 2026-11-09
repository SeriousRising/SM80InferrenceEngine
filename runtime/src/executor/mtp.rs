//! Native MTP speculative decoding (docs/mtp.md): greedy acceptance, the
//! `residual_linear_shared` glue (host norms, device FC GEMMs in the
//! executor), and the layer-48 drafter that wraps a single-QSA-layer
//! executor with rewind/rollback by position.

use std::sync::Arc;
use std::time::Instant;

use crate::host_tensors::HostTensors;

use super::e1::{bf16_to_f32, f32_to_bf16};
use super::{
    DecodeRequest, EMBEDDING, ExecutorError, HC_WIDTH, HIDDEN_SIZE, Layer0Executor, MAX_FLAT_ROWS,
    MAX_REQUESTS, MAX_STEP_TOKENS, MAX_TOKENS, MTP_LAYER, MtpGlueInput, RMS_EPS, Request,
    StepTiming,
};

/// Draft tokens per round at most: a verify step holds `MAX_TOKENS` rows.
pub const MAX_DRAFTS: usize = MAX_TOKENS - 1;

/// Host tensor names of the MTP glue norms in the drafter package (the FCs
/// are device tensors the executor GEMMs against).
const NORM_EMBEDDING: &str = "mtp.pre_fc_norm_embedding.weight";
const NORM_HIDDEN: &str = "mtp.pre_fc_norm_hidden.weight";

/// Outcome of verifying one round of drafts against target argmax rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    /// Drafts accepted (the longest prefix equal to the target argmax).
    pub count: usize,
    /// Token emitted at the first rejected slot, or the bonus token when
    /// every draft accepted: always a target argmax.
    pub bonus: i32,
    /// Tokens this round emits: accepted drafts, then `bonus`.
    pub emitted: Vec<i32>,
}

/// vLLM's greedy acceptance (rejection_sampler_utils.py:571): accept while
/// `drafts[i] == target_argmax[i]`; emit `target_argmax[count]` last.
/// `target_argmax` holds one row per verify input token, so it needs
/// `drafts.len() + 1` entries; extra rows are ignored.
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

/// Gemma RMSNorm in f32: `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
fn gemma_rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len());
    let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (mean_square + eps).sqrt().recip();
    x.iter()
        .zip(weight)
        .map(|(v, w)| v * scale * (1.0 + w))
        .collect()
}

fn bf16_round(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| f32_to_bf16(*v)).collect()
}

fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|v| bf16_to_f32(*v)).collect()
}

fn host_bf16(host: &HostTensors, name: &str, elements: usize) -> Result<Vec<f32>, ExecutorError> {
    let (_, bytes) = host
        .get(name)
        .ok_or_else(|| ExecutorError::MissingTensor(name.to_owned()))?;
    if bytes.len() != elements * 2 {
        return Err(ExecutorError::InvalidPackage(format!(
            "{name} must hold {elements} BF16 values"
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
        .collect())
}

/// The host half of the MTP input fusion (mtp.py:366-380): embedding gather
/// plus the two Gemma RMSNorms (elementwise, microseconds). The FC GEMMs run
/// on device in the executor — host f32 GEMVs measured ~78 ms per 5-row
/// absorb on the desktop, essentially the whole draft cost on VM131.
/// Math is f32 with BF16 rounding at every point vLLM stores a BF16 tensor.
pub struct MtpGlue {
    host: Arc<HostTensors>,
    vocab: i64,
    norm_embedding: Vec<f32>,
    norm_hidden: Vec<f32>,
}

impl MtpGlue {
    pub fn from_host(host: Arc<HostTensors>) -> Result<Self, ExecutorError> {
        let (descriptor, _) = host
            .get(EMBEDDING)
            .ok_or_else(|| ExecutorError::MissingTensor(EMBEDDING.to_owned()))?;
        let shape: Vec<u64> = descriptor.shape.iter().map(|d| d.get()).collect();
        if shape.len() != 2 || shape[1] != HIDDEN_SIZE as u64 {
            return Err(ExecutorError::InvalidPackage(format!(
                "{EMBEDDING} must be [vocab, {HIDDEN_SIZE}]"
            )));
        }
        Ok(Self {
            vocab: shape[0] as i64,
            norm_embedding: host_bf16(&host, NORM_EMBEDDING, HIDDEN_SIZE)?,
            norm_hidden: host_bf16(&host, NORM_HIDDEN, HC_WIDTH)?,
            host,
        })
    }

    fn embed(&self, id: i64) -> Result<Vec<f32>, ExecutorError> {
        if !(0..self.vocab).contains(&id) {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft token id {id} is outside the embedding table"
            )));
        }
        let (_, bytes) = self
            .host
            .get(EMBEDDING)
            .ok_or_else(|| ExecutorError::MissingTensor(EMBEDDING.to_owned()))?;
        let start = id as usize * HIDDEN_SIZE * 2;
        Ok(bytes[start..start + HIDDEN_SIZE * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
            .collect())
    }

    /// Normed glue rows for `token_ids` with multi-stream hidden rows
    /// `multi_bf16` (`[tokens, 10240]`), ready for the executor's device
    /// FC GEMMs (`DecodeRequest::mtp_glue`).
    pub fn prepare(
        &self,
        token_ids: &[i64],
        multi_bf16: &[u16],
    ) -> Result<MtpGlueInput, ExecutorError> {
        if multi_bf16.len() != token_ids.len() * HC_WIDTH {
            return Err(ExecutorError::InvalidBatch(
                "MTP glue needs one multi-stream row per token".to_owned(),
            ));
        }
        let mut normed_embed_bf16 = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        let mut normed_hidden_bf16 = Vec::with_capacity(multi_bf16.len());
        for (index, &id) in token_ids.iter().enumerate() {
            normed_embed_bf16.extend(bf16_round(&gemma_rms_norm(
                &self.embed(id)?,
                &self.norm_embedding,
                RMS_EPS,
            )));
            let hidden = widen(&multi_bf16[index * HC_WIDTH..(index + 1) * HC_WIDTH]);
            normed_hidden_bf16.extend(bf16_round(&gemma_rms_norm(
                &hidden,
                &self.norm_hidden,
                RMS_EPS,
            )));
        }
        Ok(MtpGlueInput {
            normed_embed_bf16,
            normed_hidden_bf16,
        })
    }
}

/// Drafts the next round after a verify round accepted `accepted` of
/// `drafts`: the drafter absorbs the `accepted.count + 1` newly committed
/// positions — final token after each is `drafts[..count]` then the bonus,
/// hidden rows are the verify step's first `count + 1` multi rows — then
/// chains to `draft_count` drafts (docs/mtp.md).
pub fn draft_next_round(
    drafter: &mut MtpDrafter<'_>,
    accepted: &Accepted,
    drafts: &[i32],
    verify_multi_bf16: &[u16],
    draft_count: usize,
) -> Result<DraftRound, ExecutorError> {
    draft_next_round_with_hook(
        drafter,
        accepted,
        drafts,
        verify_multi_bf16,
        draft_count,
        &mut |_| {},
    )
}

/// [`draft_next_round`], additionally calling `on_draft` with the drafts
/// known so far after each new draft token is produced. The hook runs
/// while later draft steps are still ahead, so callers can start
/// overlapping work for the next verify step (rank-0 host-row prefetch,
/// Unit PP) with the remaining drafting. It cannot affect the drafts.
pub fn draft_next_round_with_hook(
    drafter: &mut MtpDrafter<'_>,
    accepted: &Accepted,
    drafts: &[i32],
    verify_multi_bf16: &[u16],
    draft_count: usize,
    on_draft: &mut dyn FnMut(&[i32]),
) -> Result<DraftRound, ExecutorError> {
    let rows = accepted.count + 1;
    if verify_multi_bf16.len() < rows * HC_WIDTH {
        return Err(ExecutorError::InvalidBatch(
            "verify step returned too few multi rows to draft from".to_owned(),
        ));
    }
    let mut next_ids: Vec<i64> = drafts[..accepted.count]
        .iter()
        .map(|id| i64::from(*id))
        .collect();
    next_ids.push(i64::from(accepted.bonus));
    drafter.draft_after_target_with_hook(
        &next_ids,
        &verify_multi_bf16[..rows * HC_WIDTH],
        draft_count,
        on_draft,
    )
}

/// One drafter step's outputs and timings.
#[derive(Clone, Debug)]
pub struct DraftStep {
    /// Draft token per row (device argmax of the selected draft lm_head).
    pub argmax: Vec<i32>,
    /// Pre-mixer multi rows `[tokens, 10240]` for the next draft step.
    pub multi_bf16: Vec<u16>,
    pub timing: StepTiming,
    /// Host time for embedding gather + the two norms (FCs are device GEMMs
    /// inside `timing`).
    pub glue_seconds: f64,
    /// Host wall time of this step's executor commit (position advance).
    pub commit_seconds: f64,
    pub wall_seconds: f64,
}

/// Where the host spends a batched decode round's drafting, summed over the
/// absorb and chained steps (the serving log's `draft phases`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftPhaseTiming {
    /// Embedding gather and host norms.
    pub glue_seconds: f64,
    /// Staging copies and upload enqueues.
    pub stage_seconds: f64,
    /// Kernel or graph enqueue.
    pub enqueue_seconds: f64,
    /// Blocked on the step-end event.
    pub wait_seconds: f64,
    /// Argmax and multi-row downloads.
    pub download_seconds: f64,
    /// Executor commit.
    pub commit_seconds: f64,
}

impl DraftPhaseTiming {
    fn add_step(&mut self, step: &DraftStep) {
        self.glue_seconds += step.glue_seconds;
        self.stage_seconds += step.timing.stage_inputs_seconds;
        self.enqueue_seconds += step.timing.host_enqueue_seconds - step.timing.stage_inputs_seconds;
        self.wait_seconds += step.timing.wait_seconds;
        self.download_seconds += step.timing.output_download_seconds;
        self.commit_seconds += step.commit_seconds;
    }

    pub fn per_call_ms(self, calls: u64) -> Self {
        let scale = 1000.0 / calls.max(1) as f64;
        Self {
            glue_seconds: self.glue_seconds * scale,
            stage_seconds: self.stage_seconds * scale,
            enqueue_seconds: self.enqueue_seconds * scale,
            wait_seconds: self.wait_seconds * scale,
            download_seconds: self.download_seconds * scale,
            commit_seconds: self.commit_seconds * scale,
        }
    }
}

impl std::ops::AddAssign for DraftPhaseTiming {
    fn add_assign(&mut self, other: Self) {
        self.glue_seconds += other.glue_seconds;
        self.stage_seconds += other.stage_seconds;
        self.enqueue_seconds += other.enqueue_seconds;
        self.wait_seconds += other.wait_seconds;
        self.download_seconds += other.download_seconds;
        self.commit_seconds += other.commit_seconds;
    }
}

/// One round of drafts: the target-hidden step plus the decode chain.
#[derive(Clone, Debug)]
pub struct DraftRound {
    pub drafts: Vec<i32>,
    pub steps: Vec<DraftStep>,
}

impl DraftRound {
    pub fn glue_seconds(&self) -> f64 {
        self.steps.iter().map(|step| step.glue_seconds).sum()
    }
    pub fn wall_seconds(&self) -> f64 {
        self.steps.iter().map(|step| step.wall_seconds).sum()
    }
    /// Device time of the draft steps (glue GEMMs + layer + head).
    pub fn gpu_seconds(&self) -> f64 {
        self.steps.iter().map(|step| step.timing.gpu_seconds).sum()
    }
    /// Host enqueue time of the draft steps.
    pub fn host_enqueue_seconds(&self) -> f64 {
        self.steps
            .iter()
            .map(|step| step.timing.host_enqueue_seconds)
            .sum()
    }
    /// Executor-commit time summed over the draft steps.
    pub fn commit_seconds(&self) -> f64 {
        self.steps.iter().map(|step| step.commit_seconds).sum()
    }
    /// Output download (argmax + multi rows) time of the draft steps.
    pub fn download_seconds(&self) -> f64 {
        self.steps
            .iter()
            .map(|step| step.timing.output_download_seconds)
            .sum()
    }
    /// Input staging time of the draft steps.
    pub fn stage_seconds(&self) -> f64 {
        self.steps
            .iter()
            .map(|step| step.timing.stage_inputs_seconds)
            .sum()
    }
}

/// The layer-48 drafter on rank 1's device. `base_position` is the last
/// draft row computed from target multi_hidden; speculative decode rows
/// past it are rewound away before the next target-hidden step.
pub struct MtpDrafter<'ctx> {
    executor: Layer0Executor<'ctx>,
    request: Request,
    glue: MtpGlue,
    base_position: i64,
}

impl<'ctx> MtpDrafter<'ctx> {
    pub fn new(
        mut executor: Layer0Executor<'ctx>,
        host: Arc<HostTensors>,
    ) -> Result<Self, ExecutorError> {
        if executor.layers() != [MTP_LAYER] || !executor.has_mtp_head() {
            return Err(ExecutorError::InvalidPackage(
                "the MTP drafter needs the layer-48 package with mtp_head".to_owned(),
            ));
        }
        let glue = MtpGlue::from_host(host)?;
        let request = executor.acquire()?;
        executor.initialize_fresh(request)?;
        Ok(Self {
            executor,
            request,
            glue,
            base_position: -1,
        })
    }

    pub fn base_position(&self) -> i64 {
        self.base_position
    }

    pub fn committed_position(&self) -> Result<i64, ExecutorError> {
        self.executor.committed_position(self.request)
    }

    /// One committed drafter step over `token_ids` rows with hidden rows
    /// `multi_bf16`; the caller owns position accounting via `rewind` first.
    fn step_rows(
        &mut self,
        token_ids: &[i64],
        multi_bf16: &[u16],
    ) -> Result<DraftStep, ExecutorError> {
        if token_ids.is_empty() || token_ids.len() > MAX_STEP_TOKENS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a draft prefill step takes 1..={MAX_STEP_TOKENS} rows"
            )));
        }
        let started = Instant::now();
        let glue_started = Instant::now();
        let glue = self.glue.prepare(token_ids, multi_bf16)?;
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let decode = DecodeRequest {
            request: self.request,
            tokens_bf16: Vec::new(),
            token_ids: Vec::new(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: Some(glue),
            device_inputs: false,
        };
        let (output, timing) = match self.executor.step_generation_timed(&[decode]) {
            Ok(stepped) => stepped,
            Err(error) => {
                let _ = self.executor.resolve_failed_generation_step(self.request);
                return Err(error);
            }
        };
        let result = &output.requests[0];
        if result.argmax.len() != token_ids.len()
            || result.multi_bf16.len() != token_ids.len() * HC_WIDTH
        {
            self.executor.commit(self.request, token_ids.len() - 1)?;
            return Err(ExecutorError::InvalidBatch(
                "the drafter step returned no per-token argmax/multi rows".to_owned(),
            ));
        }
        let commit_started = Instant::now();
        self.executor.commit(self.request, token_ids.len() - 1)?;
        let commit_seconds = commit_started.elapsed().as_secs_f64();
        Ok(DraftStep {
            argmax: result.argmax.clone(),
            multi_bf16: result.multi_bf16.clone(),
            timing,
            glue_seconds,
            commit_seconds,
            wall_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// Rebuilds draft rows for newly committed target positions and drafts
    /// the next `drafts` tokens. `next_token_ids[k]` is the final token at
    /// position `base_position + 2 + k` (the token after the position whose
    /// target multi row is `target_multi` row k); the pair has one entry per
    /// newly committed position (1..=MAX_STEP_TOKENS for prompt absorb).
    pub fn draft_after_target(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
    ) -> Result<DraftRound, ExecutorError> {
        self.draft_after_target_with_hook(next_token_ids, target_multi, drafts, &mut |_| {})
    }

    /// [`Self::draft_after_target`], calling `on_draft` with the drafts
    /// known so far after the absorb step and after each decode step
    /// (see `draft_next_round_with_hook`).
    pub fn draft_after_target_with_hook(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
        on_draft: &mut dyn FnMut(&[i32]),
    ) -> Result<DraftRound, ExecutorError> {
        if drafts == 0 || drafts > MAX_DRAFTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={MAX_DRAFTS}"
            )));
        }
        let mut steps = vec![self.absorb(next_token_ids, target_multi)?];
        let mut tokens = vec![*steps[0].argmax.last().expect("checked rows")];
        on_draft(&tokens);
        for _ in 1..drafts {
            let previous = steps.last().expect("draft steps");
            let last_row = previous.multi_bf16[previous.multi_bf16.len() - HC_WIDTH..].to_vec();
            let previous_token = i64::from(*tokens.last().expect("drafts"));
            let step = self.step_rows(&[previous_token], &last_row)?;
            tokens.push(step.argmax[0]);
            on_draft(&tokens);
            steps.push(step);
        }
        Ok(DraftRound {
            drafts: tokens,
            steps,
        })
    }

    /// The target-hidden step alone (prefill chunks before the last one):
    /// rewinds past speculative rows, writes rows from target multi, and
    /// advances `base_position` past them.
    pub fn absorb(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
    ) -> Result<DraftStep, ExecutorError> {
        self.executor.rewind(self.request, self.base_position)?;
        let step = self.step_rows(next_token_ids, target_multi)?;
        self.base_position = self.executor.committed_position(self.request)?;
        Ok(step)
    }

    pub fn release(mut self) -> Result<(), ExecutorError> {
        self.executor.release(self.request)
    }

    /// Releases the draft request and acquires a fresh one for the next
    /// served request (sm80-serve); speculative rows are gone with the slot.
    pub fn reset(&mut self) -> Result<(), ExecutorError> {
        self.executor.release(self.request)?;
        self.request = self.executor.acquire()?;
        self.executor.initialize_fresh(self.request)?;
        self.base_position = -1;
        Ok(())
    }

    /// Converts into the batched drafter (Unit III): releases the single
    /// draft request and hands the executor and glue over unchanged, so
    /// `load_engine` stays the single construction path (mirrors
    /// `TwoRankGenerator::into_batched`).
    pub fn into_batched(mut self) -> Result<BatchedMtpDrafter<'ctx>, ExecutorError> {
        self.executor.release(self.request)?;
        Ok(BatchedMtpDrafter {
            executor: self.executor,
            glue: self.glue,
            base_positions: [-1; MAX_REQUESTS],
            round_phases: DraftPhaseTiming::default(),
        })
    }
}

/// One request's inputs to a batched target-hidden (absorb) step: the same
/// `(next_token_ids, target_multi)` pair [`MtpDrafter::absorb`] takes, for
/// one drafter slot.
pub struct DraftBatchInput<'a> {
    pub request: Request,
    pub next_token_ids: &'a [i64],
    pub target_multi: &'a [u16],
}

/// One request's inputs to [`BatchedMtpDrafter::draft_next_round`]: its
/// verify outcome, the drafts that were verified, and its verify multi
/// rows (the batched form of [`draft_next_round`]'s arguments).
pub struct DraftNextInput<'a> {
    pub request: Request,
    pub accepted: &'a Accepted,
    pub drafts: &'a [i32],
    pub verify_multi_bf16: &'a [u16],
}

/// Multi-request counterpart of [`MtpDrafter`] for batched MTP serving
/// (Unit III, docs/batched-serving.md). The drafter executor's 16 slots
/// are admitted per served request; each slot carries its own
/// `base_position` with exactly [`MtpDrafter`]'s rewind semantics.
///
/// Drafting flattens across requests: the absorb step is one generation
/// step whose rows are every request's newly committed positions (eager
/// when the counts differ per request — CUDA graphs need uniform rows;
/// graphed when every request accepted the same count), and each chained
/// draft position is one flattened
/// 1-row-per-request step (uniform, so it keys into its own graph
/// bucket). Opt-in batched prompt absorb uses the same flattened,
/// final-state-only prefill path as the target, capped at 80 rows total.
///
/// Error contract: a failed step resolves every involved pending step
/// before the error returns (as [`MtpDrafter::step_rows`] does for one
/// slot), so every involved slot stays releasable.
pub struct BatchedMtpDrafter<'ctx> {
    executor: Layer0Executor<'ctx>,
    glue: MtpGlue,
    /// Per-slot `base_position`, indexed by `Request::slot_index`;
    /// `admit` resets the slot it hands out.
    base_positions: [i64; MAX_REQUESTS],
    /// Decode-round draft phases since the last [`Self::take_round_phases`].
    round_phases: DraftPhaseTiming,
}

impl<'ctx> BatchedMtpDrafter<'ctx> {
    pub fn new(
        executor: Layer0Executor<'ctx>,
        host: Arc<HostTensors>,
    ) -> Result<Self, ExecutorError> {
        if executor.layers() != [MTP_LAYER] || !executor.has_mtp_head() {
            return Err(ExecutorError::InvalidPackage(
                "the MTP drafter needs the layer-48 package with mtp_head".to_owned(),
            ));
        }
        Ok(Self {
            executor,
            glue: MtpGlue::from_host(host)?,
            base_positions: [-1; MAX_REQUESTS],
            round_phases: DraftPhaseTiming::default(),
        })
    }

    /// Phases of every [`Self::draft_next_round`] call since the last take.
    /// Prefill absorbs and the chains that follow them are not counted.
    pub fn take_round_phases(&mut self) -> DraftPhaseTiming {
        std::mem::take(&mut self.round_phases)
    }

    /// Acquires and zeroes one drafter slot. On failure nothing leaks.
    pub fn admit(&mut self) -> Result<Request, ExecutorError> {
        let request = self.executor.acquire()?;
        if let Err(error) = self.executor.initialize_fresh(request) {
            let _ = self.executor.release(request);
            return Err(error);
        }
        self.base_positions[request.slot_index()] = -1;
        Ok(request)
    }

    pub fn release(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.executor.release(request)
    }

    pub fn base_position(&self, request: Request) -> i64 {
        self.base_positions[request.slot_index()]
    }

    pub fn committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        self.executor.committed_position(request)
    }

    /// One committed flattened drafter step: every `(request, token_ids,
    /// multi)` entry contributes its rows to a single generation step,
    /// then every request commits all of its rows via `commit_many`.
    /// The caller owns rewind/base accounting. Per-request `DraftStep`s
    /// share the step's timing (only argmax/multi are consumed batched).
    fn step_rows_batched(
        &mut self,
        rows: &[(Request, &[i64], &[u16])],
        prefill: bool,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        if rows.is_empty() || rows.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft step needs 1..={MAX_REQUESTS} requests"
            )));
        }
        let total: usize = rows.iter().map(|(_, ids, _)| ids.len()).sum();
        if total > MAX_FLAT_ROWS
            || rows
                .iter()
                .any(|(_, ids, _)| ids.is_empty() || ids.len() > MAX_STEP_TOKENS)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft step needs 1..={MAX_STEP_TOKENS} rows per request \
                 and at most {MAX_FLAT_ROWS} flattened rows, got {total}"
            )));
        }
        let started = Instant::now();
        let glue_started = Instant::now();
        let mut batch = Vec::with_capacity(rows.len());
        for &(request, token_ids, multi_bf16) in rows {
            batch.push(DecodeRequest {
                request,
                tokens_bf16: Vec::new(),
                token_ids: Vec::new(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: Some(self.glue.prepare(token_ids, multi_bf16)?),
                device_inputs: false,
            });
        }
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let stepped = if prefill {
            self.executor.step_generation_prefill_timed(&batch)
        } else {
            self.executor.step_generation_timed(&batch)
        };
        let (output, timing) = match stepped {
            Ok(stepped) => stepped,
            Err(error) => {
                for &(request, _, _) in rows {
                    let _ = self.executor.resolve_failed_generation_step(request);
                }
                return Err(error);
            }
        };
        let commits: Vec<(Request, usize)> = rows
            .iter()
            .map(|&(request, ids, _)| (request, ids.len() - 1))
            .collect();
        for (result, (_, token_ids, _)) in output.requests.iter().zip(rows) {
            if result.argmax.len() != token_ids.len()
                || result.multi_bf16.len() != token_ids.len() * HC_WIDTH
            {
                self.executor.commit_many(&commits)?;
                return Err(ExecutorError::InvalidBatch(
                    "the drafter step returned no per-token argmax/multi rows".to_owned(),
                ));
            }
        }
        let commit_started = Instant::now();
        self.executor.commit_many(&commits)?;
        let commit_seconds = commit_started.elapsed().as_secs_f64();
        let wall_seconds = started.elapsed().as_secs_f64();
        Ok(output
            .requests
            .iter()
            .map(|result| DraftStep {
                argmax: result.argmax.clone(),
                multi_bf16: result.multi_bf16.clone(),
                timing: timing.clone(),
                glue_seconds,
                commit_seconds,
                wall_seconds,
            })
            .collect())
    }

    /// [`MtpDrafter::absorb`] for one slot (batched-serving prefill,
    /// which is serial per request and may carry up to
    /// `MAX_STEP_TOKENS` rows).
    pub fn absorb(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: &[u16],
    ) -> Result<DraftStep, ExecutorError> {
        let mut steps = self.absorb_batched(&[DraftBatchInput {
            request,
            next_token_ids,
            target_multi,
        }])?;
        Ok(steps.pop().expect("one absorb input"))
    }

    /// The target-hidden step for every listed slot at once: rewinds
    /// each slot past its speculative rows, steps every request's new
    /// rows flattened, and advances each slot's `base_position`.
    pub fn absorb_batched(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode(inputs, false)
    }

    /// Final-state-only, eager prefill absorb for every listed slot at once.
    pub fn absorb_prefill_batched(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode(inputs, true)
    }

    fn absorb_with_mode(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        prefill: bool,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        for input in inputs {
            let base = self.base_positions[input.request.slot_index()];
            self.executor.rewind(input.request, base)?;
        }
        let rows: Vec<(Request, &[i64], &[u16])> = inputs
            .iter()
            .map(|input| (input.request, input.next_token_ids, input.target_multi))
            .collect();
        let steps = self.step_rows_batched(&rows, prefill)?;
        for input in inputs {
            self.base_positions[input.request.slot_index()] =
                self.executor.committed_position(input.request)?;
        }
        Ok(steps)
    }

    /// [`MtpDrafter::draft_after_target`] for one slot; returns only the
    /// drafts (batched serving keeps no per-step draft timings).
    pub fn draft_after_target(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
    ) -> Result<Vec<i32>, ExecutorError> {
        let mut all = self.draft_batched(
            &[DraftBatchInput {
                request,
                next_token_ids,
                target_multi,
            }],
            drafts,
        )?;
        Ok(all.pop().expect("one draft input"))
    }

    /// Absorbs every listed slot's target rows in one flattened step,
    /// then chains each further draft position as one flattened
    /// 1-row-per-request step. Drafts come back in input order.
    pub fn draft_batched(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        draft_count: usize,
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        if draft_count == 0 || draft_count > MAX_DRAFTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={MAX_DRAFTS}"
            )));
        }
        let steps = self.absorb_batched(inputs)?;
        let absorbed = inputs
            .iter()
            .map(|input| input.request)
            .zip(steps)
            .collect();
        self.draft_chains_batched(absorbed, draft_count)
    }

    /// Chains drafts from an absorb that has already committed. The first
    /// draft is each absorb's last argmax row; later positions step together.
    pub fn draft_chains_batched(
        &mut self,
        absorbed: Vec<(Request, DraftStep)>,
        draft_count: usize,
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        self.draft_chains_batched_with_hook(absorbed, draft_count, &mut |_, _| {})
            .map(|(drafts, _)| drafts)
    }

    fn draft_chains_batched_with_hook(
        &mut self,
        mut absorbed: Vec<(Request, DraftStep)>,
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
    ) -> Result<(Vec<Vec<i32>>, DraftPhaseTiming), ExecutorError> {
        if absorbed.is_empty() || absorbed.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft chain needs 1..={MAX_REQUESTS} requests"
            )));
        }
        if draft_count == 0 || draft_count > MAX_DRAFTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={MAX_DRAFTS}"
            )));
        }
        let mut drafts: Vec<Vec<i32>> = absorbed
            .iter()
            .map(|(_, step)| vec![*step.argmax.last().expect("checked rows")])
            .collect();
        for ((request, _), tokens) in absorbed.iter().zip(&drafts) {
            on_draft(*request, tokens);
        }
        let mut phases = DraftPhaseTiming::default();
        for _ in 1..draft_count {
            let tokens: Vec<[i64; 1]> = drafts
                .iter()
                .map(|tokens| [i64::from(*tokens.last().expect("drafts"))])
                .collect();
            let last_rows: Vec<Vec<u16>> = absorbed
                .iter()
                .map(|(_, step)| step.multi_bf16[step.multi_bf16.len() - HC_WIDTH..].to_vec())
                .collect();
            let rows: Vec<(Request, &[i64], &[u16])> = absorbed
                .iter()
                .zip(&tokens)
                .zip(&last_rows)
                .map(|(((request, _), token), row)| (*request, token.as_slice(), row.as_slice()))
                .collect();
            let steps = self.step_rows_batched(&rows, false)?;
            phases.add_step(&steps[0]);
            for ((tokens, (_, previous)), step) in
                drafts.iter_mut().zip(absorbed.iter_mut()).zip(steps)
            {
                tokens.push(step.argmax[0]);
                *previous = step;
            }
            for ((request, _), tokens) in absorbed.iter().zip(&drafts) {
                on_draft(*request, tokens);
            }
        }
        Ok((drafts, phases))
    }

    /// Batched [`draft_next_round`]: every listed slot absorbs its
    /// `accepted.count + 1` newly committed positions (drafts accepted,
    /// then the bonus; the verify step's first `count + 1` multi rows),
    /// then all slots chain to `draft_count` drafts together.
    pub fn draft_next_round(
        &mut self,
        inputs: &[DraftNextInput<'_>],
        draft_count: usize,
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        self.draft_next_round_with_hook(inputs, draft_count, &mut |_, _| {})
    }

    /// [`Self::draft_next_round`], reporting each request's own growing
    /// draft prefix after the absorb and every chained step. The hook is
    /// observational and cannot change draft or commit semantics.
    pub fn draft_next_round_with_hook(
        &mut self,
        inputs: &[DraftNextInput<'_>],
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        if draft_count == 0 || draft_count > MAX_DRAFTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={MAX_DRAFTS}"
            )));
        }
        let mut next_ids: Vec<Vec<i64>> = Vec::with_capacity(inputs.len());
        for input in inputs {
            let rows = input.accepted.count + 1;
            if input.drafts.len() < input.accepted.count
                || input.verify_multi_bf16.len() < rows * HC_WIDTH
            {
                return Err(ExecutorError::InvalidBatch(
                    "verify step returned too few multi rows to draft from".to_owned(),
                ));
            }
            let mut ids: Vec<i64> = input.drafts[..input.accepted.count]
                .iter()
                .map(|id| i64::from(*id))
                .collect();
            ids.push(i64::from(input.accepted.bonus));
            next_ids.push(ids);
        }
        let batch: Vec<DraftBatchInput<'_>> = inputs
            .iter()
            .zip(&next_ids)
            .map(|(input, ids)| DraftBatchInput {
                request: input.request,
                next_token_ids: ids,
                target_multi: &input.verify_multi_bf16[..ids.len() * HC_WIDTH],
            })
            .collect();
        let steps = self.absorb_batched(&batch)?;
        self.round_phases.add_step(&steps[0]);
        let absorbed = inputs
            .iter()
            .map(|input| input.request)
            .zip(steps)
            .collect();
        let (drafts, chained) =
            self.draft_chains_batched_with_hook(absorbed, draft_count, on_draft)?;
        self.round_phases += chained;
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_accept_counts_the_longest_matching_prefix() {
        let accepted = greedy_accept(&[10, 20, 30, 40], &[10, 20, 99, 40, 50]).unwrap();
        assert_eq!(accepted.count, 2);
        assert_eq!(accepted.bonus, 99);
        assert_eq!(accepted.emitted, [10, 20, 99]);
        let all = greedy_accept(&[1, 2], &[1, 2, 3]).unwrap();
        assert_eq!(all.emitted, [1, 2, 3]);
        let none = greedy_accept(&[7], &[8, 9]).unwrap();
        assert_eq!(none.emitted, [8]);
        assert!(greedy_accept(&[1, 2], &[1, 2]).is_err());
    }

    /// The property the whole design rests on: for any target argmax stream
    /// and any drafts, the speculative loop emits the plain greedy stream.
    #[test]
    fn speculative_loop_emits_the_plain_greedy_stream() {
        // Deterministic pseudo-random streams (LCG), vocab 23.
        let mut state = 0x2545F491u32;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) % 23
        };
        let target: Vec<i32> = (0..400).map(|_| next() as i32).collect();
        let draft_source: Vec<i32> = (0..400).map(|_| next() as i32).collect();
        for drafts_per_round in 1..=MAX_DRAFTS {
            let mut emitted: Vec<i32> = Vec::new();
            // `cursor` counts emitted tokens; verify rows are the target
            // argmax at the positions the round's input tokens sit at.
            let mut rounds = 0;
            while emitted.len() < 120 {
                let start = emitted.len();
                let drafts: Vec<i32> = (0..drafts_per_round)
                    .map(|i| {
                        // Mix correct and wrong guesses so prefixes vary.
                        if (start + i).is_multiple_of(3) {
                            target[start + i]
                        } else {
                            draft_source[start + i]
                        }
                    })
                    .collect();
                let rows = &target[start..start + drafts_per_round + 1];
                let accepted = greedy_accept(&drafts, rows).unwrap();
                assert_eq!(accepted.emitted.len(), accepted.count + 1);
                // The executor commit for this round covers the leading
                // input token plus the accepted drafts (index `count`).
                assert!(accepted.count < drafts_per_round + 1);
                emitted.extend(accepted.emitted);
                rounds += 1;
                assert!(rounds < 200, "loop must make progress");
            }
            assert_eq!(&emitted[..120], &target[..120], "drafts={drafts_per_round}");
        }
    }

    #[test]
    fn draft_phase_timing_sums_steps_and_averages_per_call() {
        let step = DraftStep {
            argmax: Vec::new(),
            multi_bf16: Vec::new(),
            timing: StepTiming {
                stage_inputs_seconds: 0.002,
                host_enqueue_seconds: 0.003,
                wait_seconds: 0.004,
                output_download_seconds: 0.0005,
                ..StepTiming::default()
            },
            glue_seconds: 0.001,
            commit_seconds: 0.00025,
            wall_seconds: 0.0,
        };
        let mut chained = DraftPhaseTiming::default();
        chained.add_step(&step);
        let mut round = DraftPhaseTiming::default();
        round.add_step(&step);
        round += chained;
        let per_call = round.per_call_ms(2);
        let expected = [1.0, 2.0, 1.0, 4.0, 0.5, 0.25];
        let actual = [
            per_call.glue_seconds,
            per_call.stage_seconds,
            per_call.enqueue_seconds,
            per_call.wait_seconds,
            per_call.download_seconds,
            per_call.commit_seconds,
        ];
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
        }
    }

    #[test]
    fn gemma_norm_matches_hand_math() {
        // x=[3,4], mean square 12.5, weight [0,1] -> scale 1/sqrt(12.5+eps).
        let out = gemma_rms_norm(&[3.0, 4.0], &[0.0, 1.0], 0.0);
        let scale = (12.5f32).sqrt().recip();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale * 2.0).abs() < 1e-6);
    }

    #[test]
    fn pending_rows_accept_one_or_per_token() {
        use super::super::{HC_STREAMS, PendingInput};
        let one = PendingInput {
            block_bf16: vec![0; HIDDEN_SIZE],
            injection_bf16: vec![0; HC_STREAMS],
        };
        assert_eq!(one.rows(), Some(1));
        let three = PendingInput {
            block_bf16: vec![0; 3 * HIDDEN_SIZE],
            injection_bf16: vec![0; 3 * HC_STREAMS],
        };
        assert_eq!(three.rows(), Some(3));
        let bad = PendingInput {
            block_bf16: vec![0; 3 * HIDDEN_SIZE],
            injection_bf16: vec![0; HC_STREAMS],
        };
        assert_eq!(bad.rows(), None);
    }
}
