//! Native MTP speculative decoding (docs/mtp.md): greedy acceptance, the
//! host-side `residual_linear_shared` glue, and the layer-48 drafter that
//! wraps a single-QSA-layer executor with rewind/rollback by position.

use std::sync::Arc;
use std::time::Instant;

use crate::host_tensors::HostTensors;

use super::e1::{bf16_to_f32, f32_to_bf16};
use super::{
    DecodeRequest, EMBEDDING, ExecutorError, HC_STREAMS, HC_WIDTH, HIDDEN_SIZE, Layer0Executor,
    MAX_TOKENS, MTP_LAYER, PendingInput, RMS_EPS, Request, StepTiming,
};

/// Draft tokens per round at most: a verify step holds `MAX_TOKENS` rows.
pub const MAX_DRAFTS: usize = MAX_TOKENS - 1;

/// Host tensor names of the MTP glue FCs/norms in the drafter package.
const FC_EMBEDDING: &str = "mtp.fc_embedding.weight";
const FC_HIDDEN: &str = "mtp.fc_hidden.weight";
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

/// Row-major `y = W x` for `W[rows, x.len()]`, f32.
fn gemv(weight: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    debug_assert_eq!(weight.len(), rows * cols);
    let mut out = vec![0.0f32; rows];
    for (row, target) in out.iter_mut().enumerate() {
        *target = weight[row * cols..(row + 1) * cols]
            .iter()
            .zip(x)
            .map(|(w, v)| w * v)
            .sum();
    }
    out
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

/// The MTP input fusion on the host (mtp.py:366-380): per token, the normed
/// token embedding through `fc_embedding` (the pending block) and the normed
/// multi-stream hidden through the shared `fc_hidden` (the input streams).
/// Math is f32 with BF16 rounding at every point vLLM stores a BF16 tensor.
pub struct MtpGlue {
    host: Arc<HostTensors>,
    vocab: i64,
    fc_embedding: Vec<f32>,
    fc_hidden: Vec<f32>,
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
            fc_embedding: host_bf16(&host, FC_EMBEDDING, HIDDEN_SIZE * HIDDEN_SIZE)?,
            fc_hidden: host_bf16(&host, FC_HIDDEN, HIDDEN_SIZE * HIDDEN_SIZE)?,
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

    /// Step inputs for rows `token_ids` with multi-stream hidden rows
    /// `multi_bf16` (`[tokens, 10240]`): input streams and the per-token
    /// entry pending (fc_embedding output, zero injection = unit weight).
    pub fn prepare(
        &self,
        token_ids: &[i64],
        multi_bf16: &[u16],
    ) -> Result<(Vec<u16>, PendingInput), ExecutorError> {
        if multi_bf16.len() != token_ids.len() * HC_WIDTH {
            return Err(ExecutorError::InvalidBatch(
                "MTP glue needs one multi-stream row per token".to_owned(),
            ));
        }
        let mut streams = Vec::with_capacity(multi_bf16.len());
        let mut block = Vec::with_capacity(token_ids.len() * HIDDEN_SIZE);
        for (index, &id) in token_ids.iter().enumerate() {
            let embedding = widen(&bf16_round(&gemma_rms_norm(
                &self.embed(id)?,
                &self.norm_embedding,
                RMS_EPS,
            )));
            block.extend(bf16_round(&gemv(
                &self.fc_embedding,
                &embedding,
                HIDDEN_SIZE,
            )));
            let hidden = widen(&multi_bf16[index * HC_WIDTH..(index + 1) * HC_WIDTH]);
            let normed = widen(&bf16_round(&gemma_rms_norm(
                &hidden,
                &self.norm_hidden,
                RMS_EPS,
            )));
            for stream in 0..HC_STREAMS {
                let part = &normed[stream * HIDDEN_SIZE..(stream + 1) * HIDDEN_SIZE];
                streams.extend(bf16_round(&gemv(&self.fc_hidden, part, HIDDEN_SIZE)));
            }
        }
        Ok((
            streams,
            PendingInput {
                block_bf16: block,
                injection_bf16: vec![0; token_ids.len() * HC_STREAMS],
            },
        ))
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
    drafter.draft_after_target(
        &next_ids,
        &verify_multi_bf16[..rows * HC_WIDTH],
        draft_count,
    )
}

/// One drafter step's outputs and timings.
#[derive(Clone, Debug)]
pub struct DraftStep {
    /// Draft token per row (device argmax of the shared lm_head).
    pub argmax: Vec<i32>,
    /// Pre-mixer multi rows `[tokens, 10240]` for the next draft step.
    pub multi_bf16: Vec<u16>,
    pub timing: StepTiming,
    pub glue_seconds: f64,
    pub wall_seconds: f64,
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
        if token_ids.is_empty() || token_ids.len() > MAX_TOKENS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a draft step takes 1..={MAX_TOKENS} rows"
            )));
        }
        let started = Instant::now();
        let glue_started = Instant::now();
        let (streams, pending) = self.glue.prepare(token_ids, multi_bf16)?;
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let decode = DecodeRequest {
            request: self.request,
            tokens_bf16: streams,
            token_ids: Vec::new(),
            entry_pending: Some(pending),
            layer_inputs: Vec::new(),
        };
        let (output, timing) = self.executor.step_generation_timed(&[decode])?;
        let result = &output.requests[0];
        if result.argmax.len() != token_ids.len()
            || result.multi_bf16.len() != token_ids.len() * HC_WIDTH
        {
            return Err(ExecutorError::InvalidBatch(
                "the drafter step returned no per-token argmax/multi rows".to_owned(),
            ));
        }
        let step = DraftStep {
            argmax: result.argmax.clone(),
            multi_bf16: result.multi_bf16.clone(),
            timing,
            glue_seconds,
            wall_seconds: started.elapsed().as_secs_f64(),
        };
        self.executor.commit(self.request, token_ids.len() - 1)?;
        Ok(step)
    }

    /// Rebuilds draft rows for newly committed target positions and drafts
    /// the next `drafts` tokens. `next_token_ids[k]` is the final token at
    /// position `base_position + 2 + k` (the token after the position whose
    /// target multi row is `target_multi` row k); the pair has one entry per
    /// newly committed position (1..=MAX_TOKENS).
    pub fn draft_after_target(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
    ) -> Result<DraftRound, ExecutorError> {
        if drafts == 0 || drafts > MAX_DRAFTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={MAX_DRAFTS}"
            )));
        }
        let mut steps = vec![self.absorb(next_token_ids, target_multi)?];
        let mut tokens = vec![*steps[0].argmax.last().expect("checked rows")];
        for _ in 1..drafts {
            let previous = steps.last().expect("draft steps");
            let last_row = previous.multi_bf16[previous.multi_bf16.len() - HC_WIDTH..].to_vec();
            let previous_token = i64::from(*tokens.last().expect("drafts"));
            let step = self.step_rows(&[previous_token], &last_row)?;
            tokens.push(step.argmax[0]);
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
    fn gemma_norm_and_gemv_match_hand_math() {
        // x=[3,4], mean square 12.5, weight [0,1] -> scale 1/sqrt(12.5+eps).
        let out = gemma_rms_norm(&[3.0, 4.0], &[0.0, 1.0], 0.0);
        let scale = (12.5f32).sqrt().recip();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale * 2.0).abs() < 1e-6);
        // W = [[1,2],[3,4]], x=[5,6] -> [17, 39].
        assert_eq!(gemv(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], 2), [17.0, 39.0]);
    }

    #[test]
    fn pending_rows_accept_one_or_per_token() {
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
