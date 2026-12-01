//! Native MTP speculative decoding (docs/mtp.md): greedy acceptance, the
//! `residual_linear_shared` glue (embedding norm on the host, hidden norm on
//! the host or on device, device FC GEMMs in the executor), and the layer-48
//! drafter that wraps a single-QSA-layer executor with rewind/rollback by
//! position.

use std::sync::Arc;
use std::time::Instant;

use crate::host_tensors::HostTensors;

use super::e1::{bf16_to_f32, f32_to_bf16};
use super::sample::{Proposal, Sampling};
use super::{
    DecodeRequest, DeviceMultiRows, EMBEDDING, ExecutorError, HC_WIDTH, HIDDEN_SIZE,
    Layer0Executor, MAX_REQUESTS, MAX_TOKENS, MTP_LAYER, MTP_NORM_HIDDEN, MtpGlueInput, MtpHidden,
    RMS_EPS, Request, StepKind, StepTiming,
};

/// Draft tokens per round at most: a verify step holds `MAX_TOKENS` rows.
pub const MAX_DRAFTS: usize = MAX_TOKENS - 1;

/// Default cumulative confidence threshold for `--adaptive-mtp` (Unit P13,
/// SpecDec++ / SVIP).
pub const DEFAULT_ADAPTIVE_MTP_THRESHOLD: f32 = 0.35;

/// Default minimum drafts before `--adaptive-mtp` may early-exit.
pub const DEFAULT_ADAPTIVE_MTP_MIN_DRAFTS: usize = 1;

/// Default minimum batch size at which `--adaptive-mtp` activates (Wave Q30).
pub const DEFAULT_ADAPTIVE_MTP_MIN_BATCH: usize = 1;

/// Confidence-adaptive uniform-batch MTP early-exit parameters
/// (`--adaptive-mtp`, Unit P13 / Wave Q30).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveMtpConfig {
    /// Cumulative confidence threshold in `(0.0, 1.0)`: stop drafting early
    /// after draft step `d >= min_drafts` when group mean cumulative draft
    /// confidence falls strictly below this value.
    pub threshold: f32,
    /// Minimum draft tokens proposed before early-exit can trigger (`1..=max_drafts`).
    pub min_drafts: usize,
    /// Minimum batch size (`1..=MAX_REQUESTS`) at which adaptive early-exit
    /// activates (default `1`, meaning every batch including `c1`).
    pub min_batch: usize,
}

impl Default for AdaptiveMtpConfig {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_ADAPTIVE_MTP_THRESHOLD,
            min_drafts: DEFAULT_ADAPTIVE_MTP_MIN_DRAFTS,
            min_batch: DEFAULT_ADAPTIVE_MTP_MIN_BATCH,
        }
    }
}

impl AdaptiveMtpConfig {
    pub fn validate(self, max_drafts: usize) -> Result<(), ExecutorError> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold >= 1.0 {
            return Err(ExecutorError::InvalidBatch(
                "adaptive MTP threshold must be strictly between 0 and 1".to_owned(),
            ));
        }
        if max_drafts < 2 {
            return Err(ExecutorError::InvalidBatch(
                "adaptive MTP requires max draft count >= 2".to_owned(),
            ));
        }
        if self.min_drafts == 0 || self.min_drafts > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "adaptive MTP min_drafts must be in 1..={max_drafts}"
            )));
        }
        if self.min_batch == 0 || self.min_batch > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "adaptive MTP min_batch must be in 1..={MAX_REQUESTS}"
            )));
        }
        Ok(())
    }

    /// Returns `true` when adaptive early-exit applies to a drafting batch of
    /// `batch_len` requests.
    pub fn applies_to_batch(self, batch_len: usize) -> bool {
        batch_len >= self.min_batch
    }
}

/// SpecDec++ / SVIP uniform-batch stopping rule: updates per-request cumulative
/// confidence `cum_conf[r] *= step_probs[r]` and returns `true` when drafting
/// should stop early at `drafted` tokens (`drafted < max_drafts`,
/// `drafted >= config.min_drafts`, and `mean(cum_conf) < config.threshold`).
pub fn should_stop_adaptive(
    config: AdaptiveMtpConfig,
    drafted: usize,
    max_drafts: usize,
    cum_conf: &mut [f32],
    step_probs: &[f32],
) -> bool {
    debug_assert_eq!(cum_conf.len(), step_probs.len());
    for (cum, &prob) in cum_conf.iter_mut().zip(step_probs) {
        let p = if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        *cum *= p;
    }
    if drafted >= max_drafts || drafted < config.min_drafts || cum_conf.is_empty() {
        return false;
    }
    let mean_conf = cum_conf.iter().copied().sum::<f32>() / cum_conf.len() as f32;
    mean_conf < config.threshold
}

/// Host tensor name of the embedding glue norm in the drafter package (the
/// FCs are device tensors the executor GEMMs against; the hidden norm weight
/// is `MTP_NORM_HIDDEN`, read here and uploaded by the executor).
const NORM_EMBEDDING: &str = "mtp.pre_fc_norm_embedding.weight";

/// Running sums the hidden norm keeps before pairing them up; the
/// `mtp_hidden_norm` kernel's `LANES`.
const HIDDEN_NORM_LANES: usize = 1024;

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

/// Rows of one request's step, each with a token: `(row, token)`. Going
/// into a step, the rows whose token the caller fixes whatever the model
/// chooses; coming out, the rows where that replaced the model's token,
/// with the token the model chose.
pub type ForcedRows = Vec<(usize, i32)>;

/// [`greedy_accept`] after each `forced` row's target is set to its token:
/// that row emits the token, its draft is accepted only when equal to it,
/// and the rows behind it count only behind an accepted draft, as always.
/// A step without drafts (`drafts` empty, one target row) is a plain
/// decode step. Also returns the forced rows the round reached where the
/// model's token was another one.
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

/// The forced rows of request `index` in a batch; an empty `forced` means
/// no request has any.
pub fn forced_rows_of(forced: &[ForcedRows], index: usize) -> &[(usize, i32)] {
    forced.get(index).map_or(&[], Vec::as_slice)
}

/// Gemma RMSNorm in f32: `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
#[cfg(test)]
fn gemma_rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    scale_rows(x, weight, (mean_square + eps).sqrt().recip())
}

#[cfg(test)]
fn scale_rows(x: &[f32], weight: &[f32], scale: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len());
    x.iter()
        .zip(weight)
        .map(|(v, w)| v * scale * (1.0 + w))
        .collect()
}

/// `rsqrt(mean(x^2) + eps)` of a hidden row, operation for operation what
/// the `mtp_hidden_norm` kernel computes (kernels/layer0/hc.py), so a row
/// normed here and a row normed on device are bit-identical. The kernel
/// cannot follow [`gemma_rms_norm`]: Triton's sm_80 build has no correctly
/// rounded divide or sqrt and no fixed order for a 10,240-term sum. Hence
/// the lane sums paired in a fixed order, the multiply by `1 / len` and the
/// three Newton steps, which use only single f32 multiplies and adds.
fn hidden_norm_scale(x: &[f32], eps: f32) -> f32 {
    debug_assert!(x.len().is_multiple_of(HIDDEN_NORM_LANES));
    let mut lanes = [0.0f32; HIDDEN_NORM_LANES];
    for chunk in x.as_chunks::<HIDDEN_NORM_LANES>().0 {
        for (lane, v) in lanes.iter_mut().zip(chunk) {
            *lane += v * v;
        }
    }
    let mut width = HIDDEN_NORM_LANES;
    while width > 1 {
        width /= 2;
        for pair in 0..width {
            lanes[pair] = lanes[2 * pair] + lanes[2 * pair + 1];
        }
    }
    let mean = lanes[0] * (1.0 / x.len() as f32) + eps;
    let mut scale = f32::from_bits(0x5F37_59DFu32.wrapping_sub(mean.to_bits() >> 1));
    for _ in 0..3 {
        scale = scale * (1.5 - 0.5 * mean * scale * scale);
    }
    scale
}

#[cfg(test)]
fn bf16_round(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| f32_to_bf16(*v)).collect()
}

#[cfg(test)]
fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|v| bf16_to_f32(*v)).collect()
}

/// Minimum token count before [`MtpGlue::normed_embed`] / [`MtpGlue::normed_hidden`]
/// fans out across worker threads via `std::thread::scope`.
const PARALLEL_GLUE_THRESHOLD: usize = 64;
const MAX_GLUE_THREADS: usize = 8;

/// Computes one token's Gemma RMSNorm embedding row directly from raw LE BF16 bytes
/// using a caller-owned `[f32; HIDDEN_SIZE]` scratch buffer (zero heap allocations).
/// Summation and rounding order match `gemma_rms_norm` + `bf16_round` bit-for-bit.
fn norm_embed_row(
    embed_bytes: &[u8],
    id: i64,
    weight: &[f32],
    row_buf: &mut [f32; HIDDEN_SIZE],
    out: &mut [u16],
) {
    debug_assert_eq!(weight.len(), HIDDEN_SIZE);
    debug_assert_eq!(out.len(), HIDDEN_SIZE);
    let start = id as usize * HIDDEN_SIZE * 2;
    let raw = &embed_bytes[start..start + HIDDEN_SIZE * 2];
    let mut sum_sq = 0.0f32;
    for (dst, pair) in row_buf.iter_mut().zip(raw.as_chunks::<2>().0) {
        let v = bf16_to_f32(u16::from_le_bytes(*pair));
        *dst = v;
        sum_sq += v * v;
    }
    let mean_square = sum_sq / HIDDEN_SIZE as f32;
    let scale = (mean_square + RMS_EPS).sqrt().recip();
    for ((dst, &v), &w) in out.iter_mut().zip(row_buf.iter()).zip(weight) {
        *dst = f32_to_bf16(v * scale * (1.0 + w));
    }
}

/// Computes one hidden row's `pre_fc_norm_hidden` output using a caller-owned
/// `[f32; HC_WIDTH]` scratch buffer (zero heap allocations per row), bit-identical
/// to `widen` + `hidden_norm_scale` + `scale_rows` + `bf16_round` and `mtp_hidden_norm`.
fn norm_hidden_row(
    row: &[u16; HC_WIDTH],
    weight: &[f32],
    row_buf: &mut [f32; HC_WIDTH],
    out: &mut [u16],
) {
    debug_assert_eq!(weight.len(), HC_WIDTH);
    debug_assert_eq!(out.len(), HC_WIDTH);
    for (dst, &bits) in row_buf.iter_mut().zip(row.iter()) {
        *dst = bf16_to_f32(bits);
    }
    let scale = hidden_norm_scale(row_buf, RMS_EPS);
    for ((dst, &v), &w) in out.iter_mut().zip(row_buf.iter()).zip(weight) {
        *dst = f32_to_bf16(v * scale * (1.0 + w));
    }
}

fn glue_worker_count(rows: usize) -> usize {
    if rows < PARALLEL_GLUE_THRESHOLD {
        return 1;
    }
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, MAX_GLUE_THREADS)
        .min((rows / 8).max(2))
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
/// plus the Gemma RMSNorms. The embedding norm always runs here. The hidden
/// norm runs here only for rows that are already on the host (prefill
/// absorbs, the serial drafter); batched decode norms them on device with
/// the same arithmetic ([`hidden_norm_scale`]). The FC GEMMs run on device
/// in the executor — host f32 GEMVs measured ~78 ms per 5-row absorb on the
/// desktop, essentially the whole draft cost on VM131.
/// Math is f32 with BF16 rounding at every point vLLM stores a BF16 tensor.
pub struct MtpGlue {
    host: Arc<HostTensors>,
    vocab: i64,
    norm_embedding: Vec<f32>,
    norm_hidden: Vec<f32>,
    embed_cache: Option<std::cell::RefCell<NormedEmbedCache>>,
}

const NORMED_EMBED_CACHE_ROWS: usize = 8192;

/// Each instance is tied to one immutable embedding table and one norm weight.
struct NormedEmbedCache {
    ids: Box<[i64]>,
    rows: Box<[u16]>,
}

impl NormedEmbedCache {
    fn new() -> Self {
        Self {
            ids: vec![-1; NORMED_EMBED_CACHE_ROWS].into_boxed_slice(),
            rows: vec![0; NORMED_EMBED_CACHE_ROWS * HIDDEN_SIZE].into_boxed_slice(),
        }
    }

    fn write(&mut self, ids: &[i64], table: &[u8], weight: &[f32], output: &mut [u16]) {
        let mut scratch = [0.0; HIDDEN_SIZE];
        for (&id, dst) in ids.iter().zip(output.chunks_exact_mut(HIDDEN_SIZE)) {
            let index = id as usize % NORMED_EMBED_CACHE_ROWS;
            let row = &mut self.rows[index * HIDDEN_SIZE..(index + 1) * HIDDEN_SIZE];
            if self.ids[index] != id {
                norm_embed_row(table, id, weight, &mut scratch, row);
                self.ids[index] = id;
            }
            dst.copy_from_slice(row);
        }
    }
}

impl MtpGlue {
    pub fn from_host(host: Arc<HostTensors>) -> Result<Self, ExecutorError> {
        Self::from_host_with_cache(host, false)
    }

    fn from_host_with_cache(host: Arc<HostTensors>, fast: bool) -> Result<Self, ExecutorError> {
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
            norm_hidden: host_bf16(&host, MTP_NORM_HIDDEN, HC_WIDTH)?,
            embed_cache: fast.then(|| std::cell::RefCell::new(NormedEmbedCache::new())),
            host,
        })
    }

    #[cfg(test)]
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

    /// `pre_fc_norm_embedding` rows `[tokens, 2560]` for `token_ids`.
    pub(crate) fn normed_embed(&self, token_ids: &[i64]) -> Result<Vec<u16>, ExecutorError> {
        let mut normed = vec![0u16; token_ids.len() * HIDDEN_SIZE];
        self.normed_embed_into(token_ids, &mut normed)?;
        Ok(normed)
    }

    /// Writes `pre_fc_norm_embedding` rows `[tokens, 2560]` for `token_ids`
    /// directly into `out` (exact bit-for-bit match with [`Self::normed_embed`]).
    pub(crate) fn normed_embed_into(
        &self,
        token_ids: &[i64],
        out: &mut [u16],
    ) -> Result<(), ExecutorError> {
        let expected = token_ids.len() * HIDDEN_SIZE;
        if out.len() != expected {
            return Err(ExecutorError::InvalidBatch(format!(
                "MTP embed output slice length {} does not match expected {expected}",
                out.len()
            )));
        }
        for &id in token_ids {
            if !(0..self.vocab).contains(&id) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "draft token id {id} is outside the embedding table"
                )));
            }
        }
        if token_ids.is_empty() {
            return Ok(());
        }
        let (_, embed_bytes) = self
            .host
            .get(EMBEDDING)
            .ok_or_else(|| ExecutorError::MissingTensor(EMBEDDING.to_owned()))?;
        let weight = self.norm_embedding.as_slice();
        if let Some(cache) = &self.embed_cache
            && token_ids.len() <= MAX_REQUESTS * MAX_TOKENS
        {
            cache
                .borrow_mut()
                .write(token_ids, embed_bytes, weight, out);
            return Ok(());
        }
        let workers = glue_worker_count(token_ids.len());
        if workers > 1 {
            let chunk_tokens = token_ids.len().div_ceil(workers);
            std::thread::scope(|scope| {
                for (ids_chunk, out_chunk) in token_ids
                    .chunks(chunk_tokens)
                    .zip(out.chunks_mut(chunk_tokens * HIDDEN_SIZE))
                {
                    scope.spawn(move || {
                        let mut row_buf = [0.0f32; HIDDEN_SIZE];
                        for (&id, out_row) in ids_chunk
                            .iter()
                            .zip(out_chunk.chunks_exact_mut(HIDDEN_SIZE))
                        {
                            norm_embed_row(embed_bytes, id, weight, &mut row_buf, out_row);
                        }
                    });
                }
            });
        } else {
            let mut row_buf = [0.0f32; HIDDEN_SIZE];
            for (&id, out_row) in token_ids.iter().zip(out.chunks_exact_mut(HIDDEN_SIZE)) {
                norm_embed_row(embed_bytes, id, weight, &mut row_buf, out_row);
            }
        }
        Ok(())
    }

    /// Computes `pre_fc_norm_embedding` rows for a batch of per-request token slices,
    /// parallelizing across the flattened batch whenever total rows reach
    /// `PARALLEL_GLUE_THRESHOLD` (Wave P4a). Bit-identical to per-request [`Self::normed_embed`].
    pub(crate) fn normed_embed_batch(
        &self,
        batches: &[&[i64]],
    ) -> Result<Vec<Vec<u16>>, ExecutorError> {
        let total: usize = batches.iter().map(|ids| ids.len()).sum();
        if batches.len() <= 1 || total < PARALLEL_GLUE_THRESHOLD {
            return batches.iter().map(|ids| self.normed_embed(ids)).collect();
        }
        let mut flat_ids = Vec::with_capacity(total);
        for ids in batches {
            flat_ids.extend_from_slice(ids);
        }
        let flat_normed = self.normed_embed(&flat_ids)?;
        let mut out = Vec::with_capacity(batches.len());
        let mut offset = 0usize;
        for ids in batches {
            let elems = ids.len() * HIDDEN_SIZE;
            out.push(flat_normed[offset..offset + elems].to_vec());
            offset += elems;
        }
        Ok(out)
    }

    /// `pre_fc_norm_hidden` rows for `tokens` multi-stream rows
    /// `multi_bf16` (`[tokens, 10240]`) that are already on the host.
    fn normed_hidden(&self, tokens: usize, multi_bf16: &[u16]) -> Result<Vec<u16>, ExecutorError> {
        if multi_bf16.len() != tokens * HC_WIDTH {
            return Err(ExecutorError::InvalidBatch(
                "MTP glue needs one multi-stream row per token".to_owned(),
            ));
        }
        if tokens == 0 {
            return Ok(Vec::new());
        }
        let mut normed = vec![0u16; multi_bf16.len()];
        let weight = self.norm_hidden.as_slice();
        let rows = multi_bf16.as_chunks::<HC_WIDTH>().0;
        let workers = glue_worker_count(tokens);
        if workers > 1 {
            let chunk_rows = tokens.div_ceil(workers);
            std::thread::scope(|scope| {
                for (in_chunk, out_chunk) in rows
                    .chunks(chunk_rows)
                    .zip(normed.chunks_mut(chunk_rows * HC_WIDTH))
                {
                    scope.spawn(move || {
                        let mut row_buf = [0.0f32; HC_WIDTH];
                        for (row, out_row) in
                            in_chunk.iter().zip(out_chunk.chunks_exact_mut(HC_WIDTH))
                        {
                            norm_hidden_row(row, weight, &mut row_buf, out_row);
                        }
                    });
                }
            });
        } else {
            let mut row_buf = [0.0f32; HC_WIDTH];
            for (row, out_row) in rows.iter().zip(normed.chunks_exact_mut(HC_WIDTH)) {
                norm_hidden_row(row, weight, &mut row_buf, out_row);
            }
        }
        Ok(normed)
    }

    /// Normed glue rows for `token_ids` with host multi-stream hidden rows
    /// `multi_bf16` (`[tokens, 10240]`), ready for the executor's device
    /// FC GEMMs (`DecodeRequest::mtp_glue`).
    pub fn prepare(
        &self,
        token_ids: &[i64],
        multi_bf16: &[u16],
    ) -> Result<MtpGlueInput, ExecutorError> {
        Ok(MtpGlueInput {
            hidden: MtpHidden::HostNormed(self.normed_hidden(token_ids.len(), multi_bf16)?),
            normed_embed_bf16: self.normed_embed(token_ids)?,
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
    /// Draft token per row (device argmax of the selected draft lm_head;
    /// on a sampled slot the last row's is drawn, see `proposal`).
    pub argmax: Vec<i32>,
    /// What the last row's token was drawn from (`--draft-sampling`).
    pub proposal: Option<Proposal>,
    /// Draft probability of the last row's proposed token (`--adaptive-mtp`).
    pub draft_confidence: Option<f32>,
    /// Pre-mixer multi rows `[tokens, 10240]` for the next draft step.
    /// Empty from the batched drafter, whose rows stay on device.
    pub multi_bf16: Vec<u16>,
    pub timing: StepTiming,
    /// Host time for embedding gather + host norms (FCs are device GEMMs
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

/// Precomputed `pre_fc_norm_embedding` rows for a single-request [`MtpDrafter`] absorb step.
pub(crate) enum PreparedSingleMtpEmbed {
    /// Host-side normed BF16 rows `[tokens, HIDDEN_SIZE]`.
    Host(Vec<u16>),
    /// Pre-uploaded `[rows, HIDDEN_SIZE]` BF16 rows already resident in
    /// `executor.scratch.mtp_embed_device` (Wave P2).
    DevicePreuploaded { rows: usize },
}

/// Precomputed `pre_fc_norm_embedding` rows for a batched [`BatchedMtpDrafter`] absorb step.
pub(crate) enum PreparedMtpEmbeds {
    /// Host-side normed BF16 rows, one `Vec<u16>` per request in batch order.
    Host(Vec<Vec<u16>>),
    /// Pre-uploaded `[total_rows, HIDDEN_SIZE]` BF16 rows already resident in
    /// `executor.scratch.mtp_embed_device` (Wave P2).
    DevicePreuploaded { total_rows: usize },
}

/// The layer-48 drafter on rank 1's device. `base_position` is the last
/// draft row computed from target multi_hidden; speculative decode rows
/// past it are rewound away before the next target-hidden step.
pub struct MtpDrafter<'ctx> {
    executor: Layer0Executor<'ctx>,
    request: Request,
    glue: MtpGlue,
    base_position: i64,
    adaptive: Option<AdaptiveMtpConfig>,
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
        let glue = MtpGlue::from_host_with_cache(host, executor.fast_host_stage)?;
        let request = executor.acquire()?;
        executor.initialize_fresh(request)?;
        Ok(Self {
            executor,
            request,
            glue,
            base_position: -1,
            adaptive: None,
        })
    }

    /// Enables or disables confidence-adaptive MTP early-exit (`--adaptive-mtp`,
    /// Unit P13). Preserved across [`Self::reset`] and [`Self::into_batched`].
    pub fn set_adaptive_mtp(
        &mut self,
        config: Option<AdaptiveMtpConfig>,
    ) -> Result<(), ExecutorError> {
        self.executor.set_draft_confidence(config.is_some())?;
        self.adaptive = config;
        Ok(())
    }

    pub fn adaptive_mtp(&self) -> Option<AdaptiveMtpConfig> {
        self.adaptive
    }

    /// `MtpDrafter` returns per-step host `multi_bf16` rows and never runs
    /// single-graph replay (only [`BatchedMtpDrafter`] does via
    /// [`Self::into_batched`]), so this is always `false`.
    pub fn single_graph_active(&self) -> bool {
        false
    }

    pub fn max_decode_tokens(&self) -> usize {
        self.executor.max_decode_tokens()
    }

    pub fn max_drafts(&self) -> usize {
        self.executor.max_decode_tokens() - 1
    }

    pub fn base_position(&self) -> i64 {
        self.base_position
    }

    pub fn committed_position(&self) -> Result<i64, ExecutorError> {
        self.executor.committed_position(self.request)
    }

    pub(crate) fn shares_context_with(&self, executor: &Layer0Executor<'_>) -> bool {
        self.executor.context_raw_handle() == executor.context_raw_handle()
    }

    pub(crate) fn has_mtp_embed_async_dma(&self) -> bool {
        self.executor.has_mtp_embed_async_dma()
    }

    pub(crate) fn reclaim_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        self.executor.reclaim_mtp_embed_async_dma()
    }

    pub(crate) fn drain_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        self.executor.drain_mtp_embed_async_dma()
    }

    #[cfg(test)]
    pub(crate) fn executor(&self) -> &Layer0Executor<'ctx> {
        &self.executor
    }

    /// Wave P2 (Part 3, 0 B VRAM): precomputes `token_ids[1..]` (plus `next_first`
    /// when `Some`) into a full `[token_ids.len(), HIDDEN_SIZE]` buffer during Rank 1
    /// execution. When `next_first` is `None`, the final row is filled after Rank 1
    /// returns `next_token` via [`Self::finish_prefill_embed_host`].
    pub(crate) fn prepare_prefill_embed_prefix(
        &self,
        token_ids: &[i64],
        next_first: Option<i64>,
    ) -> Result<Vec<u16>, ExecutorError> {
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed prefix requires nonempty token_ids".to_owned(),
            ));
        }
        let mut out = vec![0u16; token_ids.len() * HIDDEN_SIZE];
        let prefix_len = token_ids.len() - 1;
        if prefix_len > 0 {
            self.glue
                .normed_embed_into(&token_ids[1..], &mut out[..prefix_len * HIDDEN_SIZE])?;
        }
        if let Some(nf) = next_first {
            self.glue
                .normed_embed_into(&[nf], &mut out[prefix_len * HIDDEN_SIZE..])?;
        }
        Ok(out)
    }

    /// Fills the single final row of a host buffer from [`Self::prepare_prefill_embed_prefix`].
    pub(crate) fn finish_prefill_embed_host(
        &self,
        buf: &mut [u16],
        next_token: i32,
    ) -> Result<(), ExecutorError> {
        if buf.len() < HIDDEN_SIZE || !buf.len().is_multiple_of(HIDDEN_SIZE) {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed host buffer has invalid length".to_owned(),
            ));
        }
        let tail_start = buf.len() - HIDDEN_SIZE;
        self.glue
            .normed_embed_into(&[i64::from(next_token)], &mut buf[tail_start..])
    }

    /// Wave P2 (Part 2 + Part 3): computes all known rows (`token_ids[1..]` plus
    /// `next_first` if `Some`) directly into GPU 1's pinned MTP staging buffer and
    /// enqueues an async H2D copy onto `mtp_embed_dma.stream` during Rank 1.
    pub(crate) fn prepare_and_upload_prefill_embed_async(
        &self,
        token_ids: &[i64],
        next_first: Option<i64>,
    ) -> Result<usize, ExecutorError> {
        if token_ids.is_empty() || token_ids.len() > self.executor.max_step_tokens() {
            return Err(ExecutorError::InvalidBatch(format!(
                "prefill embed async upload requires 1..={} tokens, got {}",
                self.executor.max_step_tokens(),
                token_ids.len()
            )));
        }
        let total = token_ids.len();
        self.executor.stage_mtp_embed_pinned_async(|pinned| {
            let prefix_len = total - 1;
            if prefix_len > 0 {
                self.glue
                    .normed_embed_into(&token_ids[1..], &mut pinned[..prefix_len * HIDDEN_SIZE])?;
            }
            if let Some(nf) = next_first {
                self.glue.normed_embed_into(
                    &[nf],
                    &mut pinned[prefix_len * HIDDEN_SIZE..total * HIDDEN_SIZE],
                )?;
                Ok(total)
            } else {
                Ok(prefix_len)
            }
        })?;
        Ok(total)
    }

    /// Orders `self.executor.stream` after the async prefix H2D and uploads the single
    /// final row when `next_token` is `Some` (final chunk).
    pub(crate) fn finalize_prefill_embed_device_async(
        &self,
        total_rows: usize,
        next_token: Option<i32>,
    ) -> Result<(), ExecutorError> {
        if total_rows == 0 {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed device finalize requires at least one row".to_owned(),
            ));
        }
        self.executor.finalize_mtp_embed_device_async(|tail| {
            if let Some(tok) = next_token {
                self.glue
                    .normed_embed_into(&[i64::from(tok)], &mut tail[..HIDDEN_SIZE])?;
                Ok(vec![total_rows - 1])
            } else {
                Ok(Vec::new())
            }
        })
    }

    /// One committed drafter step over `token_ids` rows with hidden rows
    /// `multi_bf16`; the caller owns position accounting via `rewind` first.
    fn step_rows(
        &mut self,
        token_ids: &[i64],
        multi_bf16: &[u16],
        prompt: bool,
        skip_qsa_ring_write: bool,
    ) -> Result<DraftStep, ExecutorError> {
        self.step_rows_with_embed(token_ids, multi_bf16, prompt, skip_qsa_ring_write, None)
    }

    fn step_rows_with_embed(
        &mut self,
        token_ids: &[i64],
        multi_bf16: &[u16],
        prompt: bool,
        skip_qsa_ring_write: bool,
        prepared_embed: Option<PreparedSingleMtpEmbed>,
    ) -> Result<DraftStep, ExecutorError> {
        let limit = self.executor.max_step_tokens();
        if token_ids.is_empty() || token_ids.len() > limit {
            return Err(ExecutorError::InvalidBatch(format!(
                "a draft prefill step takes 1..={limit} rows"
            )));
        }
        let started = Instant::now();
        let glue_started = Instant::now();
        let direct_embed = self.executor.fast_host_stage && !prompt && prepared_embed.is_none();
        let (glue, device_inputs) = match prepared_embed {
            None if direct_embed => {
                let hidden = self.glue.normed_hidden(token_ids.len(), multi_bf16)?;
                let staged = self.executor.staging.pending_block.as_mut_slice()?;
                self.glue
                    .normed_embed_into(token_ids, &mut staged[..token_ids.len() * HIDDEN_SIZE])?;
                (
                    MtpGlueInput {
                        hidden: MtpHidden::HostNormed(hidden),
                        normed_embed_bf16: Vec::new(),
                    },
                    true,
                )
            }
            None => (self.glue.prepare(token_ids, multi_bf16)?, false),
            Some(PreparedSingleMtpEmbed::Host(embed)) => {
                let expected = token_ids.len() * HIDDEN_SIZE;
                if embed.len() != expected {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "prepared MTP embed length {} does not match expected {expected}",
                        embed.len()
                    )));
                }
                (
                    MtpGlueInput {
                        hidden: MtpHidden::HostNormed(
                            self.glue.normed_hidden(token_ids.len(), multi_bf16)?,
                        ),
                        normed_embed_bf16: embed,
                    },
                    false,
                )
            }
            Some(PreparedSingleMtpEmbed::DevicePreuploaded { rows }) => {
                if rows != token_ids.len() {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "pre-uploaded MTP embed rows {rows} does not match token count {}",
                        token_ids.len()
                    )));
                }
                (
                    MtpGlueInput {
                        hidden: MtpHidden::HostNormed(
                            self.glue.normed_hidden(token_ids.len(), multi_bf16)?,
                        ),
                        normed_embed_bf16: Vec::new(),
                    },
                    true,
                )
            }
        };
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let decode = DecodeRequest {
            request: self.request,
            tokens_bf16: Vec::new(),
            token_ids: Vec::new(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: Some(glue),
            device_inputs,
        };
        self.executor.host_mtp_embed_staged = direct_embed;
        self.executor.set_qsa_skip_ring_write(skip_qsa_ring_write);
        let stepped = if prompt {
            self.executor.step_generation_prompt(&[decode], true, true)
        } else {
            self.executor.step_generation_timed(&[decode])
        };
        self.executor.host_mtp_embed_staged = false;
        self.executor.set_qsa_skip_ring_write(false);
        let (output, timing) = match stepped {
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
            proposal: None,
            draft_confidence: result.draft_confidence,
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
        self.draft_with_hook(next_token_ids, target_multi, drafts, on_draft, false)
    }

    pub fn draft_after_prompt_with_hook(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
        on_draft: &mut dyn FnMut(&[i32]),
    ) -> Result<DraftRound, ExecutorError> {
        self.draft_with_hook_and_embed(next_token_ids, target_multi, drafts, on_draft, true, None)
    }

    pub(crate) fn draft_after_prompt_prepared(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
        prepared: PreparedSingleMtpEmbed,
    ) -> Result<DraftRound, ExecutorError> {
        self.draft_with_hook_and_embed(
            next_token_ids,
            target_multi,
            drafts,
            &mut |_| {},
            true,
            Some(prepared),
        )
    }

    fn draft_with_hook(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
        on_draft: &mut dyn FnMut(&[i32]),
        prompt: bool,
    ) -> Result<DraftRound, ExecutorError> {
        self.draft_with_hook_and_embed(next_token_ids, target_multi, drafts, on_draft, prompt, None)
    }

    fn draft_with_hook_and_embed(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        drafts: usize,
        on_draft: &mut dyn FnMut(&[i32]),
        prompt: bool,
        prepared: Option<PreparedSingleMtpEmbed>,
    ) -> Result<DraftRound, ExecutorError> {
        let max_drafts = self.max_drafts();
        if drafts == 0 || drafts > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={max_drafts}"
            )));
        }
        let active_adaptive = self.adaptive.filter(|a| a.applies_to_batch(1));
        let absorb_step = if self.adaptive.is_some() && active_adaptive.is_none() {
            self.executor.set_draft_confidence(false)?;
            let res = self.absorb_inner_with_embed(next_token_ids, target_multi, prompt, prepared);
            let restore = self.executor.set_draft_confidence(true);
            let step = res?;
            restore?;
            step
        } else {
            self.absorb_inner_with_embed(next_token_ids, target_multi, prompt, prepared)?
        };
        let mut steps = vec![absorb_step];
        let mut tokens = vec![*steps[0].argmax.last().expect("checked rows")];
        on_draft(&tokens);
        let mut cum_conf = [1.0_f32];
        if let Some(adaptive) = active_adaptive
            && should_stop_adaptive(
                adaptive,
                1,
                drafts,
                &mut cum_conf,
                &[steps[0].draft_confidence.unwrap_or(1.0)],
            )
        {
            return Ok(DraftRound {
                drafts: tokens,
                steps,
            });
        }
        for step_index in 1..drafts {
            let previous = steps.last().expect("draft steps");
            let last_row = previous.multi_bf16[previous.multi_bf16.len() - HC_WIDTH..].to_vec();
            let previous_token = i64::from(*tokens.last().expect("drafts"));
            // On the 7th draft (step_index == 6), writing position `base + 6` to the
            // 8-entry QSA ring would alias committed open-group row `base - 2` when
            // `base % 4 == 2`. No subsequent step reads this row before `rewind(base)`.
            let skip_qsa_ring_write = step_index >= 6;
            let need_confidence = active_adaptive.is_some() && step_index + 1 < drafts;
            let step = if self.adaptive.is_some() && !need_confidence {
                self.executor.set_draft_confidence(false)?;
                let res = self.step_rows(&[previous_token], &last_row, false, skip_qsa_ring_write);
                let restore = self.executor.set_draft_confidence(true);
                let step = res?;
                restore?;
                step
            } else {
                self.step_rows(&[previous_token], &last_row, false, skip_qsa_ring_write)?
            };
            let step_conf = step.draft_confidence.unwrap_or(1.0);
            tokens.push(step.argmax[0]);
            on_draft(&tokens);
            steps.push(step);
            if let Some(adaptive) = active_adaptive
                && should_stop_adaptive(
                    adaptive,
                    step_index + 1,
                    drafts,
                    &mut cum_conf,
                    &[step_conf],
                )
            {
                break;
            }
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
        self.absorb_with_embed(next_token_ids, target_multi, None)
    }

    pub(crate) fn absorb_prepared(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        prepared: PreparedSingleMtpEmbed,
    ) -> Result<DraftStep, ExecutorError> {
        self.absorb_with_embed(next_token_ids, target_multi, Some(prepared))
    }

    fn absorb_with_embed(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        prepared: Option<PreparedSingleMtpEmbed>,
    ) -> Result<DraftStep, ExecutorError> {
        self.executor.set_skip_prefill_lm_head(true);
        let result = (|| {
            if self.adaptive.is_some() {
                self.executor.set_draft_confidence(false)?;
                let res =
                    self.absorb_inner_with_embed(next_token_ids, target_multi, true, prepared);
                let restore = self.executor.set_draft_confidence(true);
                let step = res?;
                restore?;
                return Ok(step);
            }
            self.absorb_inner_with_embed(next_token_ids, target_multi, true, prepared)
        })();
        self.executor.set_skip_prefill_lm_head(false);
        result
    }

    fn absorb_inner_with_embed(
        &mut self,
        next_token_ids: &[i64],
        target_multi: &[u16],
        prompt: bool,
        prepared: Option<PreparedSingleMtpEmbed>,
    ) -> Result<DraftStep, ExecutorError> {
        self.executor.rewind(self.request, self.base_position)?;
        let step =
            self.step_rows_with_embed(next_token_ids, target_multi, prompt, false, prepared)?;
        self.base_position = self.executor.committed_position(self.request)?;
        Ok(step)
    }

    pub fn release(mut self) -> Result<(), ExecutorError> {
        self.executor.drain_mtp_embed_async_dma()?;
        self.executor.release(self.request)
    }

    /// Releases the draft request and acquires a fresh one for the next
    /// served request (sm80-serve); speculative rows are gone with the slot.
    pub fn reset(&mut self) -> Result<(), ExecutorError> {
        self.executor.drain_mtp_embed_async_dma()?;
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
            proposals: std::array::from_fn(|_| Vec::new()),
            adaptive: self.adaptive,
        })
    }
}

/// The target's multi rows for one request of a batched absorb, one per
/// token.
#[derive(Clone, Copy, Debug)]
pub enum TargetMulti<'a> {
    /// Rows on the host (prefill chunks), `[tokens, 10240]`.
    Host(&'a [u16]),
    /// Rows a step left on device (decode rounds and chained drafts).
    Device(DeviceMultiRows),
}

/// One request's inputs to a batched target-hidden (absorb) step: the same
/// `(next_token_ids, target_multi)` pair [`MtpDrafter::absorb`] takes, for
/// one drafter slot.
pub struct DraftBatchInput<'a> {
    pub request: Request,
    pub next_token_ids: &'a [i64],
    pub target_multi: TargetMulti<'a>,
}

/// One request's inputs to [`BatchedMtpDrafter::draft_next_round`]: its
/// verify outcome, the drafts that were verified, and its verify multi
/// rows, still on rank 1's device (the batched form of
/// [`draft_next_round`]'s arguments).
pub struct DraftNextInput<'a> {
    pub request: Request,
    pub accepted: &'a Accepted,
    pub drafts: &'a [i32],
    pub verify_multi: DeviceMultiRows,
}

/// Multi-request counterpart of [`MtpDrafter`] for batched MTP serving
/// (Unit III, docs/batched-serving.md). The drafter executor's slots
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
/// Hidden rows stay on device on the decode path: a decode absorb reads
/// rank 1's verify rows and a chained step reads this executor's previous
/// rows, both normed by `mtp_hidden_norm`, and no step downloads multi
/// rows. Only a prefill absorb, whose rows the target already downloaded,
/// norms on the host. The host keeps the argmax ids and the embedding norm.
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
    /// Per slot, what each draft of its latest chain was drawn from
    /// (`--draft-sampling`), until the verify step takes them. An absorb
    /// rewinds the chain and empties its slot's entry.
    proposals: [Vec<Proposal>; MAX_REQUESTS],
    /// `--adaptive-mtp` (Unit P13): uniform-batch confidence early-exit.
    adaptive: Option<AdaptiveMtpConfig>,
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
        let glue = MtpGlue::from_host_with_cache(host, executor.fast_host_stage)?;
        Ok(Self {
            executor,
            glue,
            base_positions: [-1; MAX_REQUESTS],
            round_phases: DraftPhaseTiming::default(),
            proposals: std::array::from_fn(|_| Vec::new()),
            adaptive: None,
        })
    }

    /// Enables or disables confidence-adaptive uniform-batch MTP early-exit
    /// (`--adaptive-mtp`, Unit P13).
    pub fn set_adaptive_mtp(
        &mut self,
        config: Option<AdaptiveMtpConfig>,
    ) -> Result<(), ExecutorError> {
        self.executor.set_draft_confidence(config.is_some())?;
        self.adaptive = config;
        Ok(())
    }

    pub fn adaptive_mtp(&self) -> Option<AdaptiveMtpConfig> {
        self.adaptive
    }

    /// True when `--mtp-single-graph` is enabled on the underlying drafter executor.
    pub fn single_graph_active(&self) -> bool {
        self.executor.mtp_single_graph_active()
    }

    /// Opt-in MTP tree speculation configuration (`default = disabled`).
    pub fn mtp_tree_config(&self) -> super::tree_spec::MtpTreeConfig {
        self.executor.mtp_tree_config()
    }

    /// True when `--mtp-batch-fast` is active on the underlying drafter executor.
    pub fn batch_fast_active(&self) -> bool {
        self.executor.mtp_batch_fast_active()
    }

    /// True when `--mtp-batch-fast` + `--mtp-single-graph` multi-request chain graphs are active.
    pub fn batch_fast_chain_active(&self) -> bool {
        self.executor.mtp_batch_fast_chain_active()
    }

    pub fn max_decode_tokens(&self) -> usize {
        self.executor.max_decode_tokens()
    }

    pub fn max_drafts(&self) -> usize {
        self.executor.max_decode_tokens() - 1
    }

    /// Phases of every [`Self::draft_next_round`] call since the last take.
    /// Prefill absorbs and the chains that follow them are not counted.
    pub fn take_round_phases(&mut self) -> DraftPhaseTiming {
        std::mem::take(&mut self.round_phases)
    }

    pub fn slot_count(&self) -> usize {
        self.executor.slot_count()
    }

    /// Acquires and zeroes one drafter slot. On failure nothing leaks.
    pub fn admit(&mut self) -> Result<Request, ExecutorError> {
        let request = self.executor.acquire()?;
        if let Err(error) = self.executor.initialize_fresh(request) {
            let _ = self.executor.release(request);
            return Err(error);
        }
        self.base_positions[request.slot_index()] = -1;
        self.proposals[request.slot_index()].clear();
        Ok(request)
    }

    /// Draws `request`'s drafts from the drafter's distribution from now
    /// until its release (`--draft-sampling`, docs/sampling.md): its
    /// temperature, top-k and top-p, no penalties.
    pub fn set_sampling(
        &mut self,
        request: Request,
        sampling: Sampling,
    ) -> Result<(), ExecutorError> {
        // The drafter applies no penalties: a reply start no token reaches
        // keeps its sampler's counts empty.
        self.executor.set_sampling(request, sampling, usize::MAX)
    }

    /// The proposals behind the drafts of `request`'s latest chain, in
    /// draft order, for the verify step that checks those drafts. Empty
    /// for a greedy slot; shorter than the chain when a row had no
    /// distribution to draw from.
    pub fn take_proposals(&mut self, request: Request) -> Vec<Proposal> {
        std::mem::take(&mut self.proposals[request.slot_index()])
    }

    /// Replaces `request`'s linear draft proposals (used when truncating a pending
    /// branching tree down to its primary chain on a `c1 -> c2+` transition).
    pub(crate) fn set_proposals(&mut self, request: Request, proposals: Vec<Proposal>) {
        self.proposals[request.slot_index()] = proposals;
    }

    /// Forks `source`'s drafter slot and `base_position` into a fresh slot.
    pub fn fork(&mut self, source: Request) -> Result<Request, ExecutorError> {
        let request = self.executor.fork(source)?;
        self.base_positions[request.slot_index()] = self.base_positions[source.slot_index()];
        self.proposals[request.slot_index()].clear();
        Ok(request)
    }

    pub fn release(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.executor.release(request)?;
        self.proposals[request.slot_index()].clear();
        Ok(())
    }

    pub fn base_position(&self, request: Request) -> i64 {
        self.base_positions[request.slot_index()]
    }

    pub fn committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        self.executor.committed_position(request)
    }

    /// True when the drafter executor runs on the same CUDA context as `executor`,
    /// so `DeviceMultiRows` produced by `executor` can be normed directly on device.
    pub(crate) fn shares_context_with(&self, executor: &Layer0Executor<'_>) -> bool {
        self.executor.context_raw_handle() == executor.context_raw_handle()
    }

    #[cfg(test)]
    pub(crate) fn executor(&self) -> &Layer0Executor<'ctx> {
        &self.executor
    }

    #[cfg(test)]
    pub(crate) fn executor_mut(&mut self) -> &mut Layer0Executor<'ctx> {
        &mut self.executor
    }

    #[cfg(test)]
    pub(crate) fn set_base_position_for_test(&mut self, request: Request, pos: i64) {
        let idx = request.slot_index();
        self.base_positions[idx] = pos;
        self.executor.slots[idx].position = pos;
        self.executor.slots[idx].qsa_ring_max_written = pos;
    }

    #[cfg(test)]
    pub(crate) fn base_positions(&self) -> &[i64] {
        &self.base_positions
    }

    #[cfg(test)]
    pub(crate) fn proposals(&self, request: Request) -> &[Proposal] {
        &self.proposals[request.slot_index()]
    }

    /// Pure-CPU embedding gather + `pre_fc_norm_embedding` RMSNorm for each
    /// request's next-token slice, touching zero CUDA state so callers can
    /// overlap it with Rank 1 GPU execution before calling
    /// [`Self::absorb_prefill_batched_no_drafts_prepared`] (Wave Q16).
    pub fn prepare_normed_embeds(
        &self,
        next_token_ids: &[&[i64]],
    ) -> Result<Vec<Vec<u16>>, ExecutorError> {
        self.glue.normed_embed_batch(next_token_ids)
    }

    pub(crate) fn has_mtp_embed_async_dma(&self) -> bool {
        self.executor.has_mtp_embed_async_dma()
    }

    pub(crate) fn reclaim_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        self.executor.reclaim_mtp_embed_async_dma()
    }

    pub(crate) fn drain_mtp_embed_async_dma(&self) -> Result<(), ExecutorError> {
        self.executor.drain_mtp_embed_async_dma()
    }

    /// Wave P2 (Part 3, 0 B VRAM): precomputes all known rows (`chunk[1..]` plus
    /// `next_first` when `Some`) for every request in `plan` during Rank 1 execution.
    /// Final-chunk requests (`next_first == None`) leave row `len - 1` ready to be
    /// filled by [`Self::finish_prefill_embeds_host`] once Rank 1 returns `next_token`.
    pub(crate) fn prepare_prefill_embed_prefixes(
        &self,
        plan: &[(&[i64], Option<i64>)],
    ) -> Result<Vec<Vec<u16>>, ExecutorError> {
        let mut out = Vec::with_capacity(plan.len());
        for &(chunk_ids, next_first) in plan {
            if chunk_ids.is_empty() {
                return Err(ExecutorError::InvalidBatch(
                    "prefill embed prefix requires nonempty chunk_ids".to_owned(),
                ));
            }
            let mut buf = vec![0u16; chunk_ids.len() * HIDDEN_SIZE];
            let prefix_len = chunk_ids.len() - 1;
            if prefix_len > 0 {
                self.glue
                    .normed_embed_into(&chunk_ids[1..], &mut buf[..prefix_len * HIDDEN_SIZE])?;
            }
            if let Some(nf) = next_first {
                self.glue
                    .normed_embed_into(&[nf], &mut buf[prefix_len * HIDDEN_SIZE..])?;
            }
            out.push(buf);
        }
        Ok(out)
    }

    /// Completes any final-chunk rows (`next_first == None`) in host buffers built by
    /// [`Self::prepare_prefill_embed_prefixes`] once Rank 1 returns `next_tokens`.
    pub(crate) fn finish_prefill_embeds_host(
        &self,
        embeds: &mut [Vec<u16>],
        plan: &[(&[i64], Option<i64>)],
        next_tokens: &[i32],
    ) -> Result<(), ExecutorError> {
        if embeds.len() != plan.len() || plan.len() != next_tokens.len() {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed host finish length mismatch".to_owned(),
            ));
        }
        for ((embed, &(chunk_ids, next_first)), &next_token) in
            embeds.iter_mut().zip(plan).zip(next_tokens)
        {
            if next_first.is_none() {
                let tail_start = (chunk_ids.len() - 1) * HIDDEN_SIZE;
                self.glue.normed_embed_into(
                    &[i64::from(next_token)],
                    &mut embed[tail_start..tail_start + HIDDEN_SIZE],
                )?;
            }
        }
        Ok(())
    }

    /// Wave P2 (Part 2 + Part 3): writes all known rows (`chunk[1..]` plus `next_first`
    /// when `Some`) directly into GPU 1's pinned MTP embed staging buffer and immediately
    /// enqueues an async H2D copy onto `mtp_embed_dma.stream` during Rank 1 execution.
    pub(crate) fn prepare_and_upload_prefill_embeds_async(
        &self,
        plan: &[(&[i64], Option<i64>)],
    ) -> Result<usize, ExecutorError> {
        let total: usize = plan.iter().map(|(ids, _)| ids.len()).sum();
        if plan.is_empty()
            || total == 0
            || total > self.executor.max_step_tokens()
            || plan.iter().any(|(ids, _)| ids.is_empty())
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "prefill embed async upload requires nonempty chunks totaling 1..={} rows, got {total}",
                self.executor.max_step_tokens()
            )));
        }
        self.executor.stage_mtp_embed_pinned_async(|pinned| {
            let mut offset = 0usize;
            let mut known_rows_end = 0usize;
            for &(chunk_ids, next_first) in plan {
                let prefix_len = chunk_ids.len() - 1;
                if prefix_len > 0 {
                    self.glue.normed_embed_into(
                        &chunk_ids[1..],
                        &mut pinned[offset * HIDDEN_SIZE..(offset + prefix_len) * HIDDEN_SIZE],
                    )?;
                    known_rows_end = offset + prefix_len;
                }
                if let Some(nf) = next_first {
                    self.glue.normed_embed_into(
                        &[nf],
                        &mut pinned[(offset + prefix_len) * HIDDEN_SIZE
                            ..(offset + chunk_ids.len()) * HIDDEN_SIZE],
                    )?;
                    known_rows_end = offset + chunk_ids.len();
                }
                offset += chunk_ids.len();
            }
            Ok(known_rows_end)
        })?;
        Ok(total)
    }

    /// Orders `self.executor.stream` after the async prefix H2D and uploads ONLY the
    /// final-chunk rows (`next_first == None`) into `scratch.mtp_embed_device`.
    pub(crate) fn finalize_prefill_embeds_device_async(
        &self,
        plan: &[(&[i64], Option<i64>)],
        next_tokens: &[i32],
    ) -> Result<(), ExecutorError> {
        if plan.len() != next_tokens.len() {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed device finalize length mismatch".to_owned(),
            ));
        }
        if plan.iter().any(|(ids, _)| ids.is_empty()) {
            return Err(ExecutorError::InvalidBatch(
                "prefill embed device finalize requires nonempty chunks".to_owned(),
            ));
        }
        let final_count = plan
            .iter()
            .filter(|(_, next_first)| next_first.is_none())
            .count();
        if final_count > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "MTP embed final-row upload count {final_count} exceeds MAX_REQUESTS ({MAX_REQUESTS})"
            )));
        }
        self.executor.finalize_mtp_embed_device_async(|tail| {
            let mut offset = 0usize;
            let mut dst_rows = Vec::with_capacity(final_count);
            for (&(chunk_ids, next_first), &next_token) in plan.iter().zip(next_tokens) {
                if next_first.is_none() {
                    let tail_idx = dst_rows.len();
                    if tail_idx >= MAX_REQUESTS {
                        return Err(ExecutorError::InvalidBatch(format!(
                            "MTP embed final-row upload count exceeds MAX_REQUESTS ({MAX_REQUESTS})"
                        )));
                    }
                    self.glue.normed_embed_into(
                        &[i64::from(next_token)],
                        &mut tail[tail_idx * HIDDEN_SIZE..(tail_idx + 1) * HIDDEN_SIZE],
                    )?;
                    dst_rows.push(offset + chunk_ids.len() - 1);
                }
                offset += chunk_ids.len();
            }
            Ok(dst_rows)
        })
    }

    /// One committed flattened drafter step: every `(request, token_ids,
    /// multi)` entry contributes its rows to a single generation step,
    /// then every request commits all of its rows via `commit_many`.
    /// The caller owns rewind/base accounting. Per-request `DraftStep`s
    /// share the step's timing (only argmax is consumed batched).
    fn step_rows_batched(
        &mut self,
        rows: &[(Request, &[i64], TargetMulti<'_>)],
        kind: StepKind,
        skip_qsa_ring_write: bool,
        reuse_selection: bool,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.executor.reuse_batch_draft_selection = reuse_selection;
        let result = self.step_rows_batched_with(rows, kind, None, skip_qsa_ring_write);
        self.executor.reuse_batch_draft_selection = false;
        result
    }

    fn step_rows_batched_with(
        &mut self,
        rows: &[(Request, &[i64], TargetMulti<'_>)],
        kind: StepKind,
        prepared_embeds: Option<PreparedMtpEmbeds>,
        skip_qsa_ring_write: bool,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.step_rows_batched_with_post_launch(
            rows,
            kind,
            prepared_embeds,
            skip_qsa_ring_write,
            None,
        )
    }

    fn step_rows_batched_with_post_launch(
        &mut self,
        rows: &[(Request, &[i64], TargetMulti<'_>)],
        kind: StepKind,
        prepared_embeds: Option<PreparedMtpEmbeds>,
        skip_qsa_ring_write: bool,
        post_launch: Option<&mut dyn FnMut() -> Result<(), ExecutorError>>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        if rows.is_empty() || rows.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft step needs 1..={MAX_REQUESTS} requests"
            )));
        }
        let limit = self.executor.max_step_tokens();
        let total: usize = rows.iter().map(|(_, ids, _)| ids.len()).sum();
        if total > limit
            || rows
                .iter()
                .any(|(_, ids, _)| ids.is_empty() || ids.len() > limit)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft step needs 1..={limit} rows per request \
                 and at most {limit} flattened rows, got {total}"
            )));
        }
        let device_embed = match &prepared_embeds {
            None => false,
            Some(PreparedMtpEmbeds::Host(embeds)) => {
                if embeds.len() != rows.len() {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "prepared MTP embeds count {} does not match request count {}",
                        embeds.len(),
                        rows.len()
                    )));
                }
                for ((_, token_ids, _), embed) in rows.iter().zip(embeds) {
                    let expected = token_ids.len() * HIDDEN_SIZE;
                    if embed.len() != expected {
                        return Err(ExecutorError::InvalidBatch(format!(
                            "prepared MTP embed length {} does not match expected {expected}",
                            embed.len()
                        )));
                    }
                }
                false
            }
            Some(PreparedMtpEmbeds::DevicePreuploaded { total_rows }) => {
                if *total_rows != total {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "pre-uploaded MTP embed rows {total_rows} does not match total rows {total}"
                    )));
                }
                true
            }
        };
        let started = Instant::now();
        let glue_started = Instant::now();
        let direct_embed = self.executor.fast_host_stage
            && kind == StepKind::GenerationDecode
            && prepared_embeds.is_none()
            && total <= self.executor.max_flat_rows;
        let computed_embeds = if !direct_embed
            && prepared_embeds.is_none()
            && rows.len() > 1
            && total >= PARALLEL_GLUE_THRESHOLD
        {
            let id_slices: Vec<&[i64]> = rows.iter().map(|(_, ids, _)| *ids).collect();
            Some(self.glue.normed_embed_batch(&id_slices)?)
        } else {
            None
        };
        let mut batch = Vec::with_capacity(rows.len());
        let mut prepared_iter = match prepared_embeds {
            Some(PreparedMtpEmbeds::Host(embeds)) => Some(embeds.into_iter()),
            Some(_) => None,
            None => computed_embeds.map(Vec::into_iter),
        };
        for &(request, token_ids, multi) in rows {
            let hidden = match multi {
                TargetMulti::Host(multi_bf16) => {
                    MtpHidden::HostNormed(self.glue.normed_hidden(token_ids.len(), multi_bf16)?)
                }
                TargetMulti::Device(rows) => MtpHidden::Device(rows),
            };
            let normed_embed_bf16 = if device_embed || direct_embed {
                Vec::new()
            } else {
                match prepared_iter.as_mut() {
                    Some(iter) => iter.next().expect("validated prepared_embeds length"),
                    None => self.glue.normed_embed(token_ids)?,
                }
            };
            batch.push(DecodeRequest {
                request,
                tokens_bf16: Vec::new(),
                token_ids: Vec::new(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: Some(MtpGlueInput {
                    normed_embed_bf16,
                    hidden,
                }),
                device_inputs: device_embed || direct_embed,
            });
        }
        if direct_embed {
            let mut offset = 0;
            let pinned = self.executor.staging.pending_block.as_mut_slice()?;
            for (&(_, ids, _), decode) in rows.iter().zip(&batch) {
                if decode.token_count() != ids.len() {
                    return Err(ExecutorError::InvalidBatch(
                        "staged MTP embedding and hidden row counts differ".to_owned(),
                    ));
                }
                let end = offset + ids.len() * HIDDEN_SIZE;
                self.glue.normed_embed_into(ids, &mut pinned[offset..end])?;
                offset = end;
            }
        }
        self.executor.host_mtp_embed_staged = direct_embed;
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        self.executor.set_qsa_skip_ring_write(skip_qsa_ring_write);
        let stepped = match post_launch {
            Some(hook) if kind == StepKind::GenerationDecode => self
                .executor
                .step_generation_keep_multi_with_post_launch(&batch, false, |_| hook()),
            Some(hook) => {
                let res = self
                    .executor
                    .step_generation_inner(&batch, true, false, kind);
                if res.is_ok() {
                    hook()?;
                }
                res
            }
            None => self
                .executor
                .step_generation_inner(&batch, true, false, kind),
        };
        self.executor.host_mtp_embed_staged = false;
        self.executor.set_qsa_skip_ring_write(false);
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
            if result.argmax.len() != token_ids.len() {
                self.executor.commit_many(&commits)?;
                return Err(ExecutorError::InvalidBatch(
                    "the drafter step returned no per-token argmax rows".to_owned(),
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
                proposal: result.proposal.clone(),
                draft_confidence: result.draft_confidence,
                multi_bf16: Vec::new(),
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
        self.absorb_target(request, next_token_ids, TargetMulti::Host(target_multi))
    }

    /// [`Self::absorb`] taking host or device multi rows (`TargetMulti`).
    pub fn absorb_target(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: TargetMulti<'_>,
    ) -> Result<DraftStep, ExecutorError> {
        let mut steps = self.absorb_with_mode_and_confidence(
            &[DraftBatchInput {
                request,
                next_token_ids,
                target_multi,
            }],
            StepKind::GenerationPrompt,
            false,
            true,
            None,
        )?;
        Ok(steps.pop().expect("one absorb input"))
    }

    /// [`Self::absorb_target`] consuming precomputed `pre_fc_norm_embedding`
    /// rows from [`Self::prepare_normed_embeds`] (Wave Q16, non-flattened path).
    pub fn absorb_target_prepared(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: TargetMulti<'_>,
        prepared_embed: Vec<u16>,
    ) -> Result<DraftStep, ExecutorError> {
        self.absorb_target_prepared_with(
            request,
            next_token_ids,
            target_multi,
            PreparedMtpEmbeds::Host(vec![prepared_embed]),
        )
    }

    pub(crate) fn absorb_target_prepared_with(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: TargetMulti<'_>,
        prepared_embeds: PreparedMtpEmbeds,
    ) -> Result<DraftStep, ExecutorError> {
        let mut steps = self.absorb_with_mode_and_confidence(
            &[DraftBatchInput {
                request,
                next_token_ids,
                target_multi,
            }],
            StepKind::GenerationPrompt,
            false,
            true,
            Some(prepared_embeds),
        )?;
        Ok(steps.pop().expect("one absorb input"))
    }

    /// The target-hidden step for every listed slot at once: rewinds
    /// each slot past its speculative rows, steps every request's new
    /// rows flattened, and advances each slot's `base_position`.
    pub fn absorb_batched(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode(inputs, StepKind::GenerationDecode)
    }

    fn absorb_batched_with_post_launch(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence_post_launch(
            inputs,
            StepKind::GenerationDecode,
            true,
            false,
            None,
            Some(post_launch),
        )
    }

    /// Final-state-only, eager prefill absorb for every listed slot at once.
    pub fn absorb_prefill_batched(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode(inputs, StepKind::GenerationPrefill)
    }

    pub(crate) fn absorb_prefill_batched_prepared(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        prepared_embeds: PreparedMtpEmbeds,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence(
            inputs,
            StepKind::GenerationPrefill,
            true,
            false,
            Some(prepared_embeds),
        )
    }

    /// Final-state-only, eager prefill absorb for mid-prompt chunks that do not
    /// need drafts (suppresses `--adaptive-mtp` confidence `lm_topk` + D2H syncs
    /// and skips `lm_head` + `lm_argmax` under `--qwen-prefill-last-logits`).
    pub fn absorb_prefill_batched_no_drafts(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence(inputs, StepKind::GenerationPrefill, false, true, None)
    }

    /// [`Self::absorb_prefill_batched_no_drafts`] consuming precomputed
    /// `pre_fc_norm_embedding` rows from [`Self::prepare_normed_embeds`]
    /// instead of recomputing them after Rank 1 completes (Wave Q16).
    pub fn absorb_prefill_batched_no_drafts_prepared(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        prepared_embeds: Vec<Vec<u16>>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_prefill_batched_no_drafts_prepared_with(
            inputs,
            PreparedMtpEmbeds::Host(prepared_embeds),
        )
    }

    pub(crate) fn absorb_prefill_batched_no_drafts_prepared_with(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        prepared_embeds: PreparedMtpEmbeds,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence(
            inputs,
            StepKind::GenerationPrefill,
            false,
            true,
            Some(prepared_embeds),
        )
    }

    fn absorb_with_mode(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        kind: StepKind,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence(inputs, kind, true, false, None)
    }

    fn absorb_with_mode_and_confidence(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        kind: StepKind,
        allow_confidence: bool,
        skip_prefill_lm_head: bool,
        prepared_embeds: Option<PreparedMtpEmbeds>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        self.absorb_with_mode_and_confidence_post_launch(
            inputs,
            kind,
            allow_confidence,
            skip_prefill_lm_head,
            prepared_embeds,
            None,
        )
    }

    fn absorb_with_mode_and_confidence_post_launch(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        kind: StepKind,
        allow_confidence: bool,
        skip_prefill_lm_head: bool,
        prepared_embeds: Option<PreparedMtpEmbeds>,
        post_launch: Option<&mut dyn FnMut() -> Result<(), ExecutorError>>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        match &prepared_embeds {
            None => {}
            Some(PreparedMtpEmbeds::Host(embeds)) => {
                if embeds.len() != inputs.len() {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "prepared MTP embeds count {} does not match input count {}",
                        embeds.len(),
                        inputs.len()
                    )));
                }
                for (input, embed) in inputs.iter().zip(embeds) {
                    let expected = input.next_token_ids.len() * HIDDEN_SIZE;
                    if embed.len() != expected {
                        return Err(ExecutorError::InvalidBatch(format!(
                            "prepared MTP embed length {} does not match expected {expected}",
                            embed.len()
                        )));
                    }
                }
            }
            Some(PreparedMtpEmbeds::DevicePreuploaded { total_rows }) => {
                let expected: usize = inputs.iter().map(|i| i.next_token_ids.len()).sum();
                if *total_rows != expected {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "pre-uploaded MTP embed rows {total_rows} does not match expected {expected}"
                    )));
                }
            }
        }
        if skip_prefill_lm_head {
            self.executor.set_skip_prefill_lm_head(true);
        }
        let result = (|| {
            let need_confidence = allow_confidence
                && (self
                    .adaptive
                    .is_some_and(|a| a.applies_to_batch(inputs.len()))
                    || (self.executor.mtp_tree_config().enabled
                        && self.executor.draft_confidence_enabled()));
            if self.adaptive.is_some() && !need_confidence {
                self.executor.set_draft_confidence(false)?;
                let res = self.absorb_with_mode_inner_post_launch(
                    inputs,
                    kind,
                    prepared_embeds,
                    post_launch,
                );
                let restore = self.executor.set_draft_confidence(true);
                let steps = res?;
                restore?;
                return Ok(steps);
            }
            self.absorb_with_mode_inner_post_launch(inputs, kind, prepared_embeds, post_launch)
        })();
        if skip_prefill_lm_head {
            self.executor.set_skip_prefill_lm_head(false);
        }
        result
    }

    fn absorb_with_mode_inner_post_launch(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        kind: StepKind,
        prepared_embeds: Option<PreparedMtpEmbeds>,
        post_launch: Option<&mut dyn FnMut() -> Result<(), ExecutorError>>,
    ) -> Result<Vec<DraftStep>, ExecutorError> {
        for input in inputs {
            let base = self.base_positions[input.request.slot_index()];
            self.executor.rewind(input.request, base)?;
            self.proposals[input.request.slot_index()].clear();
        }
        let rows: Vec<(Request, &[i64], TargetMulti<'_>)> = inputs
            .iter()
            .map(|input| (input.request, input.next_token_ids, input.target_multi))
            .collect();
        let steps = self.step_rows_batched_with_post_launch(
            &rows,
            kind,
            prepared_embeds,
            false,
            post_launch,
        )?;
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
        self.draft_after_target_multi(
            request,
            next_token_ids,
            TargetMulti::Host(target_multi),
            drafts,
        )
    }

    /// [`Self::draft_after_target`] taking host or device multi rows (`TargetMulti`).
    pub fn draft_after_target_multi(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: TargetMulti<'_>,
        drafts: usize,
    ) -> Result<Vec<i32>, ExecutorError> {
        let mut all = self.draft_batched_with_mode_prepared(
            &[DraftBatchInput {
                request,
                next_token_ids,
                target_multi,
            }],
            drafts,
            StepKind::GenerationPrompt,
            None,
        )?;
        Ok(all.pop().expect("one draft input"))
    }

    pub(crate) fn draft_after_target_multi_prepared(
        &mut self,
        request: Request,
        next_token_ids: &[i64],
        target_multi: TargetMulti<'_>,
        drafts: usize,
        prepared_embeds: PreparedMtpEmbeds,
    ) -> Result<Vec<i32>, ExecutorError> {
        let mut all = self.draft_batched_with_mode_prepared(
            &[DraftBatchInput {
                request,
                next_token_ids,
                target_multi,
            }],
            drafts,
            StepKind::GenerationPrompt,
            Some(prepared_embeds),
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
        self.draft_batched_with_mode_prepared(inputs, draft_count, StepKind::GenerationDecode, None)
    }

    fn draft_batched_with_mode_prepared(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        draft_count: usize,
        kind: StepKind,
        prepared_embeds: Option<PreparedMtpEmbeds>,
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        let max_drafts = self.max_drafts();
        if draft_count == 0 || draft_count > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={max_drafts}"
            )));
        }
        if kind == StepKind::GenerationDecode
            && prepared_embeds.is_none()
            && inputs.len() == 1
            && draft_count >= 2
            && self.single_graph_active()
            && let Some((drafts, _)) = self.try_draft_single_request_graphed(
                &inputs[0],
                draft_count,
                &mut |_, _| {},
                &mut || Ok(()),
            )?
        {
            return Ok(vec![drafts]);
        }
        if kind == StepKind::GenerationDecode
            && inputs.len() >= 2
            && draft_count >= 2
            && self.batch_fast_chain_active()
            && let Some((drafts, _)) =
                self.try_draft_batch_graphed(inputs, draft_count, &mut |_, _| {}, &mut || Ok(()))?
        {
            return Ok(drafts);
        }
        let total_tokens: usize = inputs.iter().map(|i| i.next_token_ids.len()).sum();
        let last_row_head = !kind.is_prefill()
            && ((inputs.len() == 1 && inputs[0].next_token_ids.len() > 1)
                || (inputs.len() >= 2 && self.batch_fast_active() && total_tokens > inputs.len()));
        if last_row_head {
            self.executor.set_head_last_row_only(true);
        }
        let steps =
            self.absorb_with_mode_and_confidence(inputs, kind, true, false, prepared_embeds);
        if last_row_head {
            self.executor.set_head_last_row_only(false);
        }
        let steps = steps?;
        let absorbed = inputs
            .iter()
            .map(|input| input.request)
            .zip(steps)
            .collect();
        self.draft_chains_batched(absorbed, draft_count)
    }

    /// Wave Q24 (`--mtp-single-graph`): runs single-request (`batch == 1`) absorb +
    /// chained drafts in one GPU graph round with a single host sync. Returns `Ok(None)`
    /// to fall back cleanly to the step-by-step path when dynamic preconditions do not
    /// hold (e.g. crossing a QSA bucket boundary).
    fn try_draft_single_request_graphed(
        &mut self,
        input: &DraftBatchInput<'_>,
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
        on_post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<(Vec<i32>, DraftPhaseTiming)>, ExecutorError> {
        let slot_index = input.request.slot_index();
        let base = self.base_positions[slot_index];
        self.executor.rewind(input.request, base)?;
        self.proposals[slot_index].clear();
        let glue_started = Instant::now();
        let hidden = match input.target_multi {
            TargetMulti::Host(multi_bf16) => MtpHidden::HostNormed(
                self.glue
                    .normed_hidden(input.next_token_ids.len(), multi_bf16)?,
            ),
            TargetMulti::Device(rows) => MtpHidden::Device(rows),
        };
        let normed_embed_bf16 = self.glue.normed_embed(input.next_token_ids)?;
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let Some(mut round) = self
            .executor
            .step_mtp_absorb_and_chain_single_graph_with_post_launch(
                input.request,
                input.next_token_ids.len(),
                normed_embed_bf16,
                hidden,
                draft_count,
                glue_seconds,
                on_post_launch,
            )?
        else {
            return Ok(None);
        };
        let new_base_pos = base + input.next_token_ids.len() as i64;
        self.base_positions[slot_index] = new_base_pos;
        if let Some(adaptive) = self.adaptive.filter(|a| a.applies_to_batch(1))
            && round.is_sampled
        {
            let mut cum_conf = [1.0_f32];
            let mut keep = round.drafts.len();
            for s in 0..round.drafts.len() {
                let prob = round.confidences.get(s).copied().unwrap_or(1.0);
                if should_stop_adaptive(adaptive, s + 1, draft_count, &mut cum_conf, &[prob]) {
                    keep = s + 1;
                    break;
                }
            }
            round.drafts.truncate(keep);
            round.proposals.truncate(keep);
        }
        self.proposals[slot_index] = round.proposals;
        for prefix_len in 1..=round.drafts.len() {
            on_draft(input.request, &round.drafts[..prefix_len]);
        }
        Ok(Some((round.drafts, round.phases)))
    }

    /// Wave P4a (`--mtp-batch-fast` + `--mtp-single-graph`): runs multi-request
    /// (`batch = 2..=8`) absorb + chained drafts in one GPU chain graph round with a
    /// single host sync. Returns `Ok(None)` cleanly to fall back to step-by-step when
    /// dynamic preconditions (e.g. QSA bucket boundary crossing) do not hold.
    fn try_draft_batch_graphed(
        &mut self,
        inputs: &[DraftBatchInput<'_>],
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
        on_post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Option<(Vec<Vec<i32>>, DraftPhaseTiming)>, ExecutorError> {
        let batch_len = inputs.len();
        for input in inputs {
            let slot_index = input.request.slot_index();
            let base = self.base_positions[slot_index];
            self.executor.rewind(input.request, base)?;
            self.proposals[slot_index].clear();
        }
        let glue_started = Instant::now();
        let mut hiddens = Vec::with_capacity(batch_len);
        let mut id_slices = Vec::with_capacity(batch_len);
        let mut requests = Vec::with_capacity(batch_len);
        let mut absorb_counts = Vec::with_capacity(batch_len);
        for input in inputs {
            let hidden = match input.target_multi {
                TargetMulti::Host(multi_bf16) => MtpHidden::HostNormed(
                    self.glue
                        .normed_hidden(input.next_token_ids.len(), multi_bf16)?,
                ),
                TargetMulti::Device(rows) => MtpHidden::Device(rows),
            };
            hiddens.push(hidden);
            id_slices.push(input.next_token_ids);
            requests.push(input.request);
            absorb_counts.push(input.next_token_ids.len());
        }
        let normed_embeds = self.glue.normed_embed_batch(&id_slices)?;
        let glue_seconds = glue_started.elapsed().as_secs_f64();
        let Some(mut round) = self
            .executor
            .step_mtp_absorb_and_chain_batch_graph_with_post_launch(
                &requests,
                &absorb_counts,
                normed_embeds,
                hiddens,
                draft_count,
                glue_seconds,
                on_post_launch,
            )?
        else {
            return Ok(None);
        };
        for input in inputs {
            let slot_index = input.request.slot_index();
            self.base_positions[slot_index] += input.next_token_ids.len() as i64;
        }
        if let Some(adaptive) = self.adaptive.filter(|a| a.applies_to_batch(batch_len))
            && round.has_sampled
        {
            let mut cum_conf = vec![1.0_f32; batch_len];
            let mut keep = draft_count;
            for s in 0..draft_count {
                if should_stop_adaptive(
                    adaptive,
                    s + 1,
                    draft_count,
                    &mut cum_conf,
                    &round.confidences[s],
                ) {
                    keep = s + 1;
                    break;
                }
            }
            for b in 0..batch_len {
                round.drafts[b].truncate(keep);
                round.proposals[b].truncate(keep);
            }
        }
        for (input, props) in inputs.iter().zip(round.proposals) {
            self.proposals[input.request.slot_index()] = props;
        }
        let kept = round.drafts.first().map_or(0, Vec::len);
        for prefix_len in 1..=kept {
            for (input, tokens) in inputs.iter().zip(&round.drafts) {
                on_draft(input.request, &tokens[..prefix_len]);
            }
        }
        Ok(Some((round.drafts, round.phases)))
    }

    /// Chains drafts from an absorb that has already committed. The first
    /// draft is each absorb's last argmax row; later positions step together.
    /// Each chained step reads the previous step's last multi row per request
    /// on device, so the absorb must be this drafter's latest step for every
    /// listed request.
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
        absorbed: Vec<(Request, DraftStep)>,
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
    ) -> Result<(Vec<Vec<i32>>, DraftPhaseTiming), ExecutorError> {
        if absorbed.is_empty() || absorbed.len() > MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched draft chain needs 1..={MAX_REQUESTS} requests"
            )));
        }
        let max_drafts = self.max_drafts();
        if draft_count == 0 || draft_count > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={max_drafts}"
            )));
        }
        let mut drafts: Vec<Vec<i32>> = absorbed
            .iter()
            .map(|(_, step)| vec![*step.argmax.last().expect("checked rows")])
            .collect();
        for ((request, step), tokens) in absorbed.iter().zip(&drafts) {
            self.proposals[request.slot_index()].extend(step.proposal.clone());
            on_draft(*request, tokens);
        }
        let mut phases = DraftPhaseTiming::default();
        let active_adaptive = self.adaptive.filter(|a| a.applies_to_batch(absorbed.len()));
        let mut cum_conf = vec![1.0_f32; absorbed.len()];
        if let Some(adaptive) = active_adaptive {
            let step_probs: Vec<f32> = absorbed
                .iter()
                .map(|(_, step)| step.draft_confidence.unwrap_or(1.0))
                .collect();
            if should_stop_adaptive(adaptive, 1, draft_count, &mut cum_conf, &step_probs) {
                return Ok((drafts, phases));
            }
        }
        let reuse_selection = draft_count > 1
            && self
                .executor
                .prepare_batch_draft_selections(absorbed.iter().map(|(request, _)| *request))?;
        for step_index in 1..draft_count {
            let tokens: Vec<[i64; 1]> = drafts
                .iter()
                .map(|tokens| [i64::from(*tokens.last().expect("drafts"))])
                .collect();
            let mut prev_rows = Vec::with_capacity(absorbed.len());
            for (request, _) in &absorbed {
                prev_rows.push(self.executor.device_multi_rows(*request)?.last());
            }
            // `mtp_hidden_norm` encodes each request's first source row in one byte
            // (`<= 255`). After a >256-row final prefill absorb, fall back to a
            // single-row host copy (20 KiB per request, once per prompt) for draft 2;
            // subsequent draft steps have `first_row < MAX_REQUESTS` and return to device.
            let any_row_overflow = prev_rows
                .iter()
                .any(|previous| previous.first_row() > u8::MAX as usize);
            let host_rows: Vec<Vec<u16>> = if any_row_overflow {
                prev_rows
                    .iter()
                    .map(|previous| self.executor.read_device_multi_row(*previous))
                    .collect::<Result<_, _>>()?
            } else {
                Vec::new()
            };
            let mut rows = Vec::with_capacity(absorbed.len());
            for (index, ((request, _), token)) in absorbed.iter().zip(&tokens).enumerate() {
                let target = if any_row_overflow {
                    TargetMulti::Host(host_rows[index].as_slice())
                } else {
                    TargetMulti::Device(prev_rows[index])
                };
                rows.push((*request, token.as_slice(), target));
            }
            // On the 7th draft (step_index == 6), writing position `base + 6` to the
            // 8-entry QSA ring would alias committed open-group row `base - 2` when
            // `base % 4 == 2`. No subsequent step reads this row before `rewind(base)`.
            let skip_qsa_ring_write = step_index >= 6;
            let need_confidence = active_adaptive.is_some() && step_index + 1 < draft_count;
            let steps = if self.adaptive.is_some() && !need_confidence {
                self.executor.set_draft_confidence(false)?;
                let res = self.step_rows_batched(
                    &rows,
                    StepKind::GenerationDecode,
                    skip_qsa_ring_write,
                    reuse_selection,
                );
                let restore = self.executor.set_draft_confidence(true);
                let steps = res?;
                restore?;
                steps
            } else {
                self.step_rows_batched(
                    &rows,
                    StepKind::GenerationDecode,
                    skip_qsa_ring_write,
                    reuse_selection,
                )?
            };
            phases.add_step(&steps[0]);
            let mut step_probs = Vec::with_capacity(steps.len());
            for (((request, _), tokens), step) in absorbed.iter().zip(&mut drafts).zip(steps) {
                tokens.push(step.argmax[0]);
                self.proposals[request.slot_index()].extend(step.proposal);
                step_probs.push(step.draft_confidence.unwrap_or(1.0));
            }
            for ((request, _), tokens) in absorbed.iter().zip(&drafts) {
                on_draft(*request, tokens);
            }
            if let Some(adaptive) = active_adaptive
                && should_stop_adaptive(
                    adaptive,
                    step_index + 1,
                    draft_count,
                    &mut cum_conf,
                    &step_probs,
                )
            {
                break;
            }
        }
        Ok((drafts, phases))
    }

    /// Batched [`draft_next_round`]: every listed slot absorbs its
    /// `accepted.count + 1` newly committed positions (drafts accepted,
    /// then the bonus; the verify step's first `count + 1` multi rows,
    /// read on rank 1's device), then all slots chain to `draft_count`
    /// drafts together.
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
        self.draft_next_round_with_hooks(inputs, draft_count, on_draft, &mut || Ok(()))
    }

    /// [`Self::draft_next_round_with_hook`] also running `on_post_launch` right after GPU 1
    /// enqueues its draft graph (or absorb step) and before GPU 1 synchronizes, allowing the
    /// caller to enqueue rank-0's commit on GPU 0 concurrently with GPU 1 drafting (Wave D4).
    pub fn draft_next_round_with_hooks(
        &mut self,
        inputs: &[DraftNextInput<'_>],
        draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
        on_post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<Vec<Vec<i32>>, ExecutorError> {
        let max_drafts = self.max_drafts();
        if draft_count == 0 || draft_count > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "draft count must be in 1..={max_drafts}"
            )));
        }
        let mut next_ids: Vec<Vec<i64>> = Vec::with_capacity(inputs.len());
        let mut multi = Vec::with_capacity(inputs.len());
        for input in inputs {
            let rows = input
                .drafts
                .get(..input.accepted.count)
                .zip(input.verify_multi.prefix(input.accepted.count + 1));
            let Some((accepted_drafts, rows)) = rows else {
                return Err(ExecutorError::InvalidBatch(
                    "verify step returned too few multi rows to draft from".to_owned(),
                ));
            };
            let mut ids: Vec<i64> = accepted_drafts.iter().map(|id| i64::from(*id)).collect();
            ids.push(i64::from(input.accepted.bonus));
            next_ids.push(ids);
            multi.push(rows);
        }
        let batch: Vec<DraftBatchInput<'_>> = inputs
            .iter()
            .zip(&next_ids)
            .zip(multi)
            .map(|((input, ids), rows)| DraftBatchInput {
                request: input.request,
                next_token_ids: ids,
                target_multi: TargetMulti::Device(rows),
            })
            .collect();
        if batch.len() == 1
            && draft_count >= 2
            && self.single_graph_active()
            && let Some((drafts, phases)) = self.try_draft_single_request_graphed(
                &batch[0],
                draft_count,
                on_draft,
                on_post_launch,
            )?
        {
            self.round_phases += phases;
            return Ok(vec![drafts]);
        }
        if batch.len() >= 2
            && draft_count >= 2
            && self.batch_fast_chain_active()
            && let Some((drafts, phases)) =
                self.try_draft_batch_graphed(&batch, draft_count, on_draft, on_post_launch)?
        {
            self.round_phases += phases;
            return Ok(drafts);
        }
        let total_tokens: usize = batch.iter().map(|i| i.next_token_ids.len()).sum();
        let last_row_head = (batch.len() == 1 && batch[0].next_token_ids.len() > 1)
            || (batch.len() >= 2 && self.batch_fast_active() && total_tokens > batch.len());
        if last_row_head {
            self.executor.set_head_last_row_only(true);
        }
        let steps = self.absorb_batched_with_post_launch(&batch, on_post_launch);
        if last_row_head {
            self.executor.set_head_last_row_only(false);
        }
        let steps = steps?;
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

    /// Solo (`batch == 1`) opt-in Layer-48 MTP tree drafting round (`--mtp-tree`):
    ///
    /// 1. Absorbs `accepted_tokens` with contiguous Rank-1 `verify_multi` rows (`on_post_launch`
    ///    fires right after GPU 1 enqueue so Rank-0 deferred `commit_tree` overlaps cleanly).
    /// 2. Selects the tree topology for the current context position
    ///    (`TreeSpec::select_for_adaptive_tree` for `Adaptive`, or the explicit preset),
    ///    falling back to a linear chain (`draft_chains_batched_with_hook`) if the
    ///    remaining context room is smaller than the candidate tree.
    /// 3. If branching, expands root `0`'s children from the absorb Top-K and runs one parallel
    ///    frontier step (`step_mtp_tree_frontier`) per remaining internal depth level, returning
    ///    `(drafts, tree, Some(tree_proposals))`.
    /// Orders the drafter's GPU-1 CUDA stream after a raw `CUevent` recorded on Rank 1's stream.
    pub(crate) fn wait_stream_event_raw(&self, event: usize) -> Result<(), ExecutorError> {
        self.executor.wait_stream_event_raw(event)
    }

    pub fn draft_tree_round_with_hooks(
        &mut self,
        request: Request,
        accepted_tokens: &[i64],
        target_history: Option<&super::sample::SlotSampler>,
        verify_multi: DeviceMultiRows,
        linear_draft_count: usize,
        on_draft: &mut dyn FnMut(Request, &[i32]),
        on_post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
    ) -> Result<
        (
            Vec<i32>,
            super::tree_spec::TreeSpec,
            Option<super::tree_spec::TreeProposals>,
        ),
        ExecutorError,
    > {
        use super::tree_spec::{MAX_TREE_NODES, MtpTreeTopology, TreeProposals, TreeSpec};

        let config = self.executor.mtp_tree_config();
        if !config.enabled {
            return Err(ExecutorError::Manifest(
                "draft_tree_round_with_hooks requires --mtp-tree enabled".to_owned(),
            ));
        }
        let max_drafts = self.max_drafts();
        if linear_draft_count == 0 || linear_draft_count > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "linear draft count must be in 1..={max_drafts}"
            )));
        }
        if accepted_tokens.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "draft_tree_round_with_hooks needs at least one accepted token".to_owned(),
            ));
        }

        let slot_index = request.slot_index();
        let base_before_absorb = self.base_positions[slot_index];
        let planned_new_base_pos = base_before_absorb + accepted_tokens.len() as i64;
        let planned_next_root_pos = (planned_new_base_pos + 1).max(0) as usize;
        let planned_max_nodes_room = self
            .executor
            .max_context_limit()
            .map_or(MAX_TREE_NODES, |max_ctx| {
                max_ctx
                    .saturating_sub(planned_next_root_pos)
                    .min(MAX_TREE_NODES)
            })
            .min(self.executor.max_decode_tokens());
        let planned_capped_linear =
            linear_draft_count.min(planned_max_nodes_room.saturating_sub(1).max(1));
        let planned_candidate_tree = match config.topology {
            MtpTreeTopology::Adaptive => TreeSpec::select_for_adaptive_tree(planned_next_root_pos),
            MtpTreeTopology::Chain => TreeSpec::chain(planned_capped_linear + 1),
            other => TreeSpec::preset(other),
        };
        let planned_tree = if planned_max_nodes_room < planned_candidate_tree.len {
            TreeSpec::chain(planned_capped_linear + 1)
        } else {
            planned_candidate_tree
        };

        // Wave v16 (`--mtp-tree-single-graph`): `Fork5` (`[-1, 0, 1, 2, 0]`) only runs
        // linear nodes `0 -> 1 -> 2 -> 3` through Layer 48 (`draft_count = 3`) and draws
        // leaf node `4` from root `0`'s Top-K on host (`Stream::Draft` and `Stream::TreeDraft(0)`
        // share the exact same salt), replacing 3 eager steps + 3 host syncs with 1 graph + 1 sync.
        let presence = target_history.filter(|history| {
            config.proposal_presence
                && planned_tree == TreeSpec::preset(MtpTreeTopology::Fork5)
                && !history.sampling().is_greedy()
                && history.sampling().presence_penalty != 0.0
        });
        // The captured chain already consumed an unpenalized primary draw. When
        // changing Q, draw the root first so its token and recorded Q agree.
        if config.single_graph
            && presence.is_none()
            && planned_tree == TreeSpec::preset(MtpTreeTopology::Fork5)
            && self.executor.mtp_single_graph_active()
        {
            self.executor.rewind(request, base_before_absorb)?;
            self.proposals[slot_index].clear();
            let glue_started = Instant::now();
            let normed_embed_bf16 = self.glue.normed_embed(accepted_tokens)?;
            let glue_seconds = glue_started.elapsed().as_secs_f64();
            if let Some(round) = self
                .executor
                .step_mtp_absorb_and_chain_single_graph_with_root_topk(
                    request,
                    accepted_tokens.len(),
                    normed_embed_bf16,
                    MtpHidden::Device(verify_multi),
                    3,
                    glue_seconds,
                    on_post_launch,
                )?
            {
                self.base_positions[slot_index] = planned_new_base_pos;
                self.round_phases += round.phases;
                let sampling = self
                    .executor
                    .slot_sampling(request)
                    .unwrap_or(Sampling::GREEDY);
                let root_sample_pos = (planned_new_base_pos + 2) as u64;
                if let Some((root_logits, root_ids)) = round.root_topk {
                    let root_props = super::sample::draft_tree_children(
                        &root_logits,
                        &root_ids,
                        &sampling,
                        root_sample_pos,
                        2,
                    );
                    if root_props.len() == 2
                        && round.drafts.len() == 3
                        && root_props[0].token == round.drafts[0]
                    {
                        if round.is_sampled && round.proposals.len() == 3 {
                            let drafts = vec![
                                round.drafts[0],
                                round.drafts[1],
                                round.drafts[2],
                                root_props[1].token,
                            ];
                            on_draft(request, &drafts[..3]);
                            on_draft(request, &drafts[3..4]);
                            let tree_proposals = TreeProposals {
                                tree: planned_tree,
                                proposals: vec![
                                    None,
                                    Some(root_props[0].clone()),
                                    Some(round.proposals[1].clone()),
                                    Some(round.proposals[2].clone()),
                                    Some(root_props[1].clone()),
                                ],
                            };
                            return Ok((drafts, planned_tree, Some(tree_proposals)));
                        }
                        if !round.is_sampled {
                            let drafts = vec![
                                round.drafts[0],
                                round.drafts[1],
                                round.drafts[2],
                                root_props[1].token,
                            ];
                            on_draft(request, &drafts[..3]);
                            on_draft(request, &drafts[3..4]);
                            let prop2 = Proposal {
                                position: root_sample_pos + 1,
                                token: round.drafts[1],
                                q: vec![(round.drafts[1], 1.0)],
                            };
                            let prop3 = Proposal {
                                position: root_sample_pos + 2,
                                token: round.drafts[2],
                                q: vec![(round.drafts[2], 1.0)],
                            };
                            let tree_proposals = TreeProposals {
                                tree: planned_tree,
                                proposals: vec![
                                    None,
                                    Some(root_props[0].clone()),
                                    Some(prop2),
                                    Some(prop3),
                                    Some(root_props[1].clone()),
                                ],
                            };
                            return Ok((drafts, planned_tree, Some(tree_proposals)));
                        }
                    }
                }
                // Degenerate vocab or GPU/CPU tie-break mismatch: fall back losslessly to
                // the linear chain already drafted in this single-graph round.
                self.proposals[slot_index] = round.proposals;
                on_draft(request, &round.drafts);
                let chain_tree = TreeSpec::chain(round.drafts.len() + 1);
                return Ok((round.drafts, chain_tree, None));
            }
        }

        let prev_conf = self.executor.draft_confidence_enabled();
        self.executor.set_draft_confidence(true)?;
        let single_row_head = accepted_tokens.len() > 1;
        if single_row_head {
            self.executor.set_head_last_row_only(true);
        }
        let absorb_res = self.absorb_batched_with_post_launch(
            &[DraftBatchInput {
                request,
                next_token_ids: accepted_tokens,
                target_multi: TargetMulti::Device(verify_multi),
            }],
            on_post_launch,
        );
        if single_row_head {
            self.executor.set_head_last_row_only(false);
        }
        // On an `mtp_head` executor `generation_multi` is always `Some`, so `argmax_first = 0`
        // and `launch_final_head` places the bonus row's top-k outputs at `accepted_tokens.len() - 1`
        // (whether `head_last_row_only` is true or false).
        let last_head_row = accepted_tokens.len() - 1;
        let root_cands = match &absorb_res {
            Ok(_) => self.executor.last_topk_candidates(last_head_row),
            Err(_) => Ok((Vec::new(), Vec::new())),
        };
        let _ = self.executor.set_draft_confidence(prev_conf);
        let mut steps = absorb_res?;
        let absorb_step = steps.pop().expect("one absorb step");
        self.round_phases.add_step(&absorb_step);
        let (mut root_logits, root_ids) = root_cands?;

        let sampling = self
            .executor
            .slot_sampling(request)
            .unwrap_or(Sampling::GREEDY);
        let new_base_pos = self.base_positions[slot_index];
        let next_root_pos = (new_base_pos + 1).max(0) as usize;
        let max_nodes_room = self
            .executor
            .max_context_limit()
            .map_or(MAX_TREE_NODES, |max_ctx| {
                max_ctx.saturating_sub(next_root_pos).min(MAX_TREE_NODES)
            })
            .min(self.executor.max_decode_tokens());
        let capped_linear = linear_draft_count.min(max_nodes_room.saturating_sub(1).max(1));
        let candidate_tree = match config.topology {
            super::tree_spec::MtpTreeTopology::Adaptive => {
                TreeSpec::select_for_adaptive_tree(next_root_pos)
            }
            super::tree_spec::MtpTreeTopology::Chain => TreeSpec::chain(capped_linear + 1),
            other => TreeSpec::preset(other),
        };
        let tree = if max_nodes_room < candidate_tree.len {
            TreeSpec::chain(capped_linear + 1)
        } else {
            candidate_tree
        };

        if tree.is_linear_chain() {
            let (mut drafted, chained) = self.draft_chains_batched_with_hook(
                vec![(request, absorb_step)],
                tree.len - 1,
                on_draft,
            )?;
            self.round_phases += chained;
            let drafts = drafted.pop().expect("one drafted chain");
            let actual_tree = TreeSpec::chain(drafts.len() + 1);
            return Ok((drafts, actual_tree, None));
        }

        // Branching tree: expand root 0 from absorb Top-K and each remaining internal depth
        // level in parallel via `step_mtp_tree_frontier`.
        let root_children = tree.children_of(0);
        let root_sample_pos = (new_base_pos + 2) as u64;
        if let Some(history) = presence {
            history.penalize_root_candidates(
                &mut root_logits,
                &root_ids,
                *accepted_tokens.last().unwrap(),
            );
        }
        let root_props = super::sample::draft_tree_children(
            &root_logits,
            &root_ids,
            &sampling,
            root_sample_pos,
            root_children.len(),
        );
        if root_props.len() < root_children.len() {
            // Degenerate vocab fallback: stay cleanly on linear chain.
            let (mut drafted, chained) = self.draft_chains_batched_with_hook(
                vec![(request, absorb_step)],
                capped_linear,
                on_draft,
            )?;
            self.round_phases += chained;
            let drafts = drafted.pop().expect("one drafted chain");
            let actual_tree = TreeSpec::chain(drafts.len() + 1);
            return Ok((drafts, actual_tree, None));
        }

        // Clear any single-proposal entry from absorb before building tree proposals.
        self.proposals[slot_index].clear();
        let root_multi_dev = self.executor.device_multi_rows(request)?.last();
        let root_hidden = self.executor.read_device_multi_row(root_multi_dev)?;

        let mut node_tokens = [0i32; MAX_TREE_NODES];
        let mut node_hidden: [Option<Vec<u16>>; MAX_TREE_NODES] = std::array::from_fn(|_| None);
        let mut node_proposals: Vec<Option<Proposal>> = vec![None; tree.len];
        node_hidden[0] = Some(root_hidden);
        for (&child_idx, prop) in root_children.iter().zip(root_props) {
            node_tokens[child_idx] = prop.token;
            node_proposals[child_idx] = Some(prop);
            on_draft(request, &[node_tokens[child_idx]]);
        }

        let drafter_base_len = (new_base_pos + 1) as i32;
        let mut expanded_ok = true;
        for frontier_nodes in tree.frontier_levels() {
            let mut token_ids = Vec::with_capacity(frontier_nodes.len());
            let mut parent_hidden = Vec::with_capacity(frontier_nodes.len() * HC_WIDTH);
            for &u in &frontier_nodes {
                token_ids.push(i64::from(node_tokens[u]));
                let p = tree.parent[u] as usize;
                let h = node_hidden[p].as_ref().ok_or_else(|| {
                    ExecutorError::InvalidBatch(format!(
                        "missing parent hidden state for tree node {u} (parent {p})"
                    ))
                })?;
                parent_hidden.extend_from_slice(h);
            }
            let normed_embed_bf16 = self.glue.normed_embed(&token_ids)?;
            let normed_hidden = self
                .glue
                .normed_hidden(frontier_nodes.len(), &parent_hidden)?;
            let req = DecodeRequest {
                request,
                tokens_bf16: Vec::new(),
                token_ids: Vec::new(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: Some(MtpGlueInput {
                    normed_embed_bf16,
                    hidden: MtpHidden::HostNormed(normed_hidden),
                }),
                device_inputs: false,
            };
            let (_argmax, cands, multi_bf16) = self.executor.step_mtp_tree_frontier(
                req,
                &tree,
                &frontier_nodes,
                drafter_base_len,
            )?;
            for (row, &u) in frontier_nodes.iter().enumerate() {
                let row_hidden = multi_bf16[row * HC_WIDTH..(row + 1) * HC_WIDTH].to_vec();
                node_hidden[u] = Some(row_hidden);
                let children = tree.children_of(u);
                if children.is_empty() {
                    continue;
                }
                let sample_pos = (new_base_pos + 2 + i64::from(tree.depth[u])) as u64;
                let child_props = super::sample::draft_tree_children(
                    &cands[row].0,
                    &cands[row].1,
                    &sampling,
                    sample_pos,
                    children.len(),
                );
                if child_props.len() < children.len() {
                    expanded_ok = false;
                    break;
                }
                for (&c, prop) in children.iter().zip(child_props) {
                    node_tokens[c] = prop.token;
                    node_proposals[c] = Some(prop);
                    let path_drafts: Vec<i32> = tree
                        .path_to(c)
                        .into_iter()
                        .skip(1)
                        .map(|n| node_tokens[n])
                        .collect();
                    on_draft(request, &path_drafts);
                }
            }
            if !expanded_ok {
                break;
            }
        }

        if !expanded_ok {
            // Degenerate vocab fallback: emit only the fully populated primary chain prefix.
            let mut primary_drafts = Vec::new();
            let mut primary_props = Vec::new();
            let mut cur = 0usize;
            while let Some(&first_child) = tree.children_of(cur).first() {
                let Some(prop) = node_proposals[first_child].clone() else {
                    break;
                };
                primary_drafts.push(prop.token);
                primary_props.push(prop);
                cur = first_child;
            }
            if primary_drafts.is_empty() {
                primary_drafts.push(*absorb_step.argmax.last().expect("absorb argmax"));
            }
            self.proposals[slot_index] = primary_props;
            on_draft(request, &primary_drafts);
            let chain_tree = TreeSpec::chain(primary_drafts.len() + 1);
            return Ok((primary_drafts, chain_tree, None));
        }

        let drafts = node_tokens[1..tree.len].to_vec();
        let tree_proposals = TreeProposals {
            tree,
            proposals: node_proposals,
        };
        Ok((drafts, tree, Some(tree_proposals)))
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

    #[test]
    fn forced_accept_fixes_a_row_and_accepts_only_its_token_there() {
        let (drafts, targets) = ([10, 20, 30, 40], [10, 20, 99, 40, 50]);
        let plain = greedy_accept(&drafts, &targets).unwrap();
        assert_eq!(
            forced_accept(&drafts, &targets, &[]).unwrap(),
            (plain, vec![])
        );
        // Row 2 is forced to 7: the model's 99 goes, and so does the draft 30.
        let (accepted, replaced) = forced_accept(&drafts, &targets, &[(2, 7)]).unwrap();
        assert_eq!((accepted.count, accepted.bonus), (2, 7));
        assert_eq!(accepted.emitted, [10, 20, 7]);
        assert_eq!(replaced, [(2, 99)]);
        // A draft equal to the model's own token is no better.
        let own = forced_accept(&[10, 20, 99, 40], &targets, &[(2, 7)]).unwrap();
        assert_eq!(own.0.emitted, [10, 20, 7]);
        // A draft that is the forced token is accepted, and the rows behind it count.
        let (accepted, replaced) = forced_accept(&[10, 20, 7, 40], &targets, &[(2, 7)]).unwrap();
        assert_eq!(accepted.emitted, [10, 20, 7, 40, 50]);
        assert_eq!(replaced, [(2, 99)]);
        // The model chose the token itself: nothing was replaced.
        let (accepted, replaced) = forced_accept(&drafts, &targets, &[(1, 20)]).unwrap();
        assert_eq!((accepted.emitted, replaced), (vec![10, 20, 99], vec![]));
        // A forced row behind a rejected draft was never reached.
        let (accepted, replaced) = forced_accept(&drafts, &targets, &[(3, 7)]).unwrap();
        assert_eq!((accepted.emitted, replaced), (vec![10, 20, 99], vec![]));
        // The bonus row, and a decode step's only row.
        let all = [10, 20, 99, 40];
        let (accepted, replaced) = forced_accept(&all, &targets, &[(4, 7)]).unwrap();
        assert_eq!((accepted.count, accepted.bonus), (4, 7));
        assert_eq!(replaced, [(4, 50)]);
        let (accepted, replaced) = forced_accept(&[], &[5], &[(0, 9)]).unwrap();
        assert_eq!((accepted.emitted, replaced), (vec![9], vec![(0, 5)]));
        assert!(forced_accept(&[], &[5], &[(1, 9)]).is_err());
        // An empty list stands for no forced rows in the whole batch.
        assert!(forced_rows_of(&[], 3).is_empty());
        assert_eq!(forced_rows_of(&[vec![], vec![(0, 9)]], 1), [(0, 9)]);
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
            proposal: None,
            draft_confidence: None,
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

    /// The golden rows of tests/test_hc_elementwise_kernels.py
    /// (`mtp_norm_golden_inputs`), which asserts this digest for the
    /// `mtp_hidden_norm` kernel and for its NumPy model: the host norm
    /// and the device norm agree bit for bit.
    #[test]
    fn hidden_norm_matches_the_device_kernel_golden_rows() {
        let bits = |seed: u32, exponent: u32, spread: u32| -> Vec<u16> {
            (0..HC_WIDTH as u32)
                .map(|index| {
                    let mixed = (index * 40503 + seed) ^ (index >> 3);
                    let exponent = exponent + (mixed >> 7) % spread;
                    ((mixed & 0x8000) | (exponent << 7) | (mixed & 0x7F)) as u16
                })
                .collect()
        };
        let weight = widen(&bits(977, 0x78, 4));
        let mut bytes = Vec::new();
        // 32 rows of ordinary magnitudes (2^-9 to 2^6), like real hidden rows.
        for row in 0..32u32 {
            let x = widen(&bits(2971 * row, 0x76 + row % 8, 8));
            let normed = bf16_round(&scale_rows(&x, &weight, hidden_norm_scale(&x, RMS_EPS)));
            bytes.extend(normed.iter().flat_map(|value| value.to_le_bytes()));
        }
        let digest: String = crate::execution_package::sha256(&bytes)
            .as_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            digest,
            "07e77015091f3eb013b88c7d6b79738c9ba90cc59d011b86ba329753f8d32e83"
        );
    }

    /// The digest above shows the two norms are equal, not that they are
    /// right: the Newton scale must also be the reciprocal root.
    #[test]
    fn hidden_norm_scale_is_the_reciprocal_root_mean_square() {
        for magnitude in [0.0f32, 1e-20, 1e-6, 0.03, 1.0, 40.0, 1e6, 1e15] {
            let x: Vec<f32> = (0..HC_WIDTH)
                .map(|index| magnitude * ((index % 97) as f32 - 48.0))
                .collect();
            let mean_square = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64;
            let exact = (mean_square + f64::from(RMS_EPS)).sqrt().recip();
            let scale = f64::from(hidden_norm_scale(&x, RMS_EPS));
            assert!(
                ((scale - exact) / exact).abs() < 1e-6,
                "magnitude {magnitude}: {scale} vs {exact}"
            );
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

    #[test]
    fn adaptive_mtp_stopping_rule_and_validation() {
        let cfg = AdaptiveMtpConfig::default();
        assert!((cfg.threshold - 0.35).abs() < 1e-6);
        assert_eq!(cfg.min_drafts, 1);
        assert_eq!(cfg.min_batch, 1);
        assert!(cfg.applies_to_batch(1));
        assert!(cfg.applies_to_batch(2));
        assert!(!cfg.applies_to_batch(0));
        assert!(cfg.validate(4).is_ok());
        assert!(cfg.validate(2).is_ok());
        assert!(cfg.validate(1).is_err(), "requires max_drafts >= 2");
        for bad_t in [0.0, -0.1, 1.0, 1.5, f32::NAN, f32::INFINITY] {
            let bad = AdaptiveMtpConfig {
                threshold: bad_t,
                ..AdaptiveMtpConfig::default()
            };
            assert!(bad.validate(4).is_err(), "threshold={bad_t}");
        }
        assert!(
            AdaptiveMtpConfig {
                min_drafts: 0,
                ..AdaptiveMtpConfig::default()
            }
            .validate(4)
            .is_err()
        );
        assert!(
            AdaptiveMtpConfig {
                min_drafts: 5,
                ..AdaptiveMtpConfig::default()
            }
            .validate(4)
            .is_err()
        );
        for bad_min_batch in [0, MAX_REQUESTS + 1] {
            let err = AdaptiveMtpConfig {
                min_batch: bad_min_batch,
                ..AdaptiveMtpConfig::default()
            }
            .validate(4)
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("min_batch"),
                "min_batch={bad_min_batch}: {err}"
            );
        }
        let batch2 = AdaptiveMtpConfig {
            min_batch: 2,
            ..AdaptiveMtpConfig::default()
        };
        assert!(batch2.validate(4).is_ok());
        assert!(!batch2.applies_to_batch(1));
        assert!(batch2.applies_to_batch(2));
        assert!(batch2.applies_to_batch(MAX_REQUESTS));
        assert!(
            AdaptiveMtpConfig {
                min_batch: MAX_REQUESTS,
                ..AdaptiveMtpConfig::default()
            }
            .validate(4)
            .is_ok()
        );

        // Single request: stays above threshold for all 4 steps -> never early-exits.
        let mut cum = [1.0_f32];
        assert!(!should_stop_adaptive(cfg, 1, 4, &mut cum, &[0.9]));
        assert!(!should_stop_adaptive(cfg, 2, 4, &mut cum, &[0.9]));
        assert!(!should_stop_adaptive(cfg, 3, 4, &mut cum, &[0.9]));
        assert!(!should_stop_adaptive(cfg, 4, 4, &mut cum, &[0.1]));

        // Drops below threshold at step 2: 0.5 -> 0.25 < 0.35.
        let mut cum = [1.0_f32];
        assert!(!should_stop_adaptive(cfg, 1, 4, &mut cum, &[0.5]));
        assert!(should_stop_adaptive(cfg, 2, 4, &mut cum, &[0.5]));

        // Exact equality with threshold does not early-exit (strict `<`).
        let mut cum = [1.0_f32];
        assert!(!should_stop_adaptive(cfg, 1, 4, &mut cum, &[0.35]));

        // Respects min_drafts=2 while still accumulating step-1 confidence.
        let min2 = AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 2,
            ..AdaptiveMtpConfig::default()
        };
        let mut cum = [1.0_f32];
        assert!(!should_stop_adaptive(min2, 1, 4, &mut cum, &[0.2]));
        assert!((cum[0] - 0.2).abs() < 1e-6);
        assert!(should_stop_adaptive(min2, 2, 4, &mut cum, &[0.9]));

        // Group mean across 2 requests: (0.9 + 0.1)/2 = 0.5 >= 0.35 (continue),
        // then step 2: (0.45 + 0.05)/2 = 0.25 < 0.35 (stop both uniformly).
        let mut cum = [1.0_f32, 1.0];
        assert!(!should_stop_adaptive(cfg, 1, 4, &mut cum, &[0.9, 0.1]));
        assert!(should_stop_adaptive(cfg, 2, 4, &mut cum, &[0.5, 0.5]));
    }

    fn synthetic_mtp_glue(vocab: usize) -> (MtpGlue, std::path::PathBuf) {
        use std::num::NonZeroU64;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::execution_package::{DType, HostTensorDescriptor, Layout, sha256};

        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sm80-mtp-glue-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let gen_bf16 = |len: usize, seed: u32| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for i in 0..len as u32 {
                let mixed = i.wrapping_mul(40503).wrapping_add(seed) ^ (i >> 3);
                let exp = 0x74 + ((mixed >> 7) % 12);
                let bits = ((mixed & 0x8000) | (exp << 7) | (mixed & 0x7F)) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };

        let mut blob = Vec::new();
        let mut descriptors = Vec::new();
        let mut push_tensor = |name: &str, shape: &[usize], data: &[u8]| {
            let offset = blob.len() as u64;
            blob.extend_from_slice(data);
            descriptors.push(HostTensorDescriptor {
                name: name.to_owned(),
                dtype: DType::Bf16,
                shape: shape
                    .iter()
                    .map(|&d| NonZeroU64::new(d as u64).unwrap())
                    .collect(),
                layout: Layout::RowMajor,
                file: "glue.bin".to_owned(),
                offset,
                byte_length: data.len() as u64,
                sha256: sha256(data),
            });
        };

        // Include zero, negative, tiny, and ordinary magnitudes across vocab rows.
        let mut embed_bytes = gen_bf16(vocab * HIDDEN_SIZE, 1337);
        // Row 0: all zeros (exercises RMS_EPS floor).
        embed_bytes[..HIDDEN_SIZE * 2].fill(0);
        push_tensor(EMBEDDING, &[vocab, HIDDEN_SIZE], &embed_bytes);
        let norm_embed_bytes = gen_bf16(HIDDEN_SIZE, 4242);
        push_tensor(NORM_EMBEDDING, &[HIDDEN_SIZE], &norm_embed_bytes);
        let norm_hidden_bytes = gen_bf16(HC_WIDTH, 977);
        push_tensor(MTP_NORM_HIDDEN, &[HC_WIDTH], &norm_hidden_bytes);

        std::fs::write(dir.join("glue.bin"), &blob).unwrap();
        let host = Arc::new(HostTensors::open_with_device(&descriptors, &[], &dir).unwrap());
        (MtpGlue::from_host(host).unwrap(), dir)
    }

    #[test]
    fn w2_normed_embed_cache_preserves_bits_on_hits_and_collisions() {
        let (plain, dir) = synthetic_mtp_glue(NORMED_EMBED_CACHE_ROWS + 4);
        let cached = MtpGlue::from_host_with_cache(Arc::clone(&plain.host), true).unwrap();
        let collision = NORMED_EMBED_CACHE_ROWS as i64 + 1;
        let mut staged = vec![0; 6 * HIDDEN_SIZE];
        for ids in [
            [0, 1, 3, 1, 1, 3],
            [collision, collision, 1, 3, collision, 1],
            [3, 3, 0, 1, 1, 1],
        ] {
            cached.normed_embed_into(&ids, &mut staged).unwrap();
            assert_eq!(staged, plain.normed_embed(&ids).unwrap());
        }
        assert!(cached.normed_embed(&[-1]).is_err());
        assert!(
            cached
                .normed_embed(&[NORMED_EMBED_CACHE_ROWS as i64 + 4])
                .is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn normed_embed_is_bit_identical_to_naive_small_and_parallel() {
        let vocab = 128usize;
        let (glue, dir) = synthetic_mtp_glue(vocab);

        let naive = |ids: &[i64]| -> Vec<u16> {
            let mut out = Vec::with_capacity(ids.len() * HIDDEN_SIZE);
            for &id in ids {
                out.extend(bf16_round(&gemma_rms_norm(
                    &glue.embed(id).unwrap(),
                    &glue.norm_embedding,
                    RMS_EPS,
                )));
            }
            out
        };

        for len in [0usize, 1, 5, 8, 63, 64, 65, 128, 1024] {
            let ids: Vec<i64> = (0..len).map(|i| ((i * 37 + 11) % vocab) as i64).collect();
            let actual = glue.normed_embed(&ids).unwrap();
            let expected = naive(&ids);
            assert_eq!(actual, expected, "normed_embed mismatch at len={len}");
        }

        assert!(matches!(
            glue.normed_embed(&[0, -1, 2]),
            Err(ExecutorError::InvalidBatch(_))
        ));
        assert!(matches!(
            glue.normed_embed(&[0, vocab as i64]),
            Err(ExecutorError::InvalidBatch(_))
        ));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn normed_hidden_is_bit_identical_to_naive_small_and_parallel() {
        let (glue, dir) = synthetic_mtp_glue(4);

        let naive = |multi: &[u16]| -> Vec<u16> {
            let mut out = Vec::with_capacity(multi.len());
            for row in multi.as_chunks::<HC_WIDTH>().0 {
                let hidden = widen(row);
                out.extend(bf16_round(&scale_rows(
                    &hidden,
                    &glue.norm_hidden,
                    hidden_norm_scale(&hidden, RMS_EPS),
                )));
            }
            out
        };

        let make_multi = |tokens: usize| -> Vec<u16> {
            (0..tokens * HC_WIDTH)
                .map(|i| {
                    let i = i as u32;
                    let mixed = i.wrapping_mul(2971).wrapping_add(17) ^ (i >> 4);
                    let exp = 0x76 + ((mixed >> 7) % 8);
                    ((mixed & 0x8000) | (exp << 7) | (mixed & 0x7F)) as u16
                })
                .collect()
        };

        for tokens in [0usize, 1, 5, 63, 64, 128] {
            let multi = make_multi(tokens);
            let actual = glue.normed_hidden(tokens, &multi).unwrap();
            let expected = naive(&multi);
            assert_eq!(
                actual, expected,
                "normed_hidden mismatch at tokens={tokens}"
            );
        }

        assert!(matches!(
            glue.normed_hidden(2, &vec![0u16; HC_WIDTH]),
            Err(ExecutorError::InvalidBatch(_))
        ));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn wave_p2_final_chunk_mtp_glue_equivalence_tokens_1_2_7_3072() {
        let vocab = 128usize;
        let (glue, dir) = synthetic_mtp_glue(vocab);

        for tokens in [1usize, 2, 7, 3072] {
            let chunk: Vec<i64> = (0..tokens)
                .map(|i| ((i * 53 + 19) % vocab) as i64)
                .collect();
            let next_token: i32 = ((tokens * 17 + 5) % vocab) as i32;

            // Non-overlapped reference: [chunk[1], ..., chunk[tokens-1], next_token]
            let mut full_next_ids = chunk[1..].to_vec();
            full_next_ids.push(i64::from(next_token));
            let reference = glue.normed_embed(&full_next_ids).unwrap();

            // Overlapped split: precompute chunk[1..] (tokens - 1 rows) during Rank 1,
            // then compute only the single final row [next_token] after Rank 1 returns.
            let mut split = vec![0u16; tokens * HIDDEN_SIZE];
            let prefix_len = tokens - 1;
            if prefix_len > 0 {
                glue.normed_embed_into(&chunk[1..], &mut split[..prefix_len * HIDDEN_SIZE])
                    .unwrap();
            }
            glue.normed_embed_into(
                &[i64::from(next_token)],
                &mut split[prefix_len * HIDDEN_SIZE..],
            )
            .unwrap();

            assert_eq!(
                split, reference,
                "final-chunk split MtpGlue must be bit-exact for tokens={tokens}"
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn wave_p4a_normed_embed_batch_is_bit_identical_across_parallel_threshold_16() {
        assert_eq!(PARALLEL_GLUE_THRESHOLD, 64);
        let (glue, dir) = synthetic_mtp_glue(32);

        // Cover solo, below-threshold (15), exact-threshold (16), c16/8-req typical (24), and 64.
        let batches: &[&[&[i64]]] = &[
            &[],
            &[&[3]],
            &[&[0, 1, 2], &[], &[31, 15]],
            &[&[0, 1, 2, 3, 4], &[5, 6, 7, 8, 9], &[10, 11, 12, 13, 14]],
            &[
                &[0, 1],
                &[2, 3],
                &[4, 5],
                &[6, 7],
                &[8, 9],
                &[10, 11],
                &[12, 13],
                &[14, 15],
            ],
            &[
                &[0, 1, 2],
                &[3, 4, 5],
                &[6, 7, 8],
                &[9, 10, 11],
                &[12, 13, 14],
                &[15, 16, 17],
                &[18, 19, 20],
                &[21, 22, 23],
            ],
            &[
                &[0, 1, 2, 3, 4, 5, 6, 7],
                &[8, 9, 10, 11, 12, 13, 14, 15],
                &[16, 17, 18, 19, 20, 21, 22, 23],
                &[24, 25, 26, 27, 28, 29, 30, 31],
                &[31, 30, 29, 28, 27, 26, 25, 24],
                &[23, 22, 21, 20, 19, 18, 17, 16],
                &[15, 14, 13, 12, 11, 10, 9, 8],
                &[7, 6, 5, 4, 3, 2, 1, 0],
            ],
        ];
        for slices in batches {
            let expected: Vec<Vec<u16>> = slices
                .iter()
                .map(|ids| glue.normed_embed(ids).unwrap())
                .collect();
            let actual = glue.normed_embed_batch(slices).unwrap();
            assert_eq!(actual, expected, "batch mismatch for slices={slices:?}");
        }
        assert!(matches!(
            glue.normed_embed_batch(&[&[0, 1], &[999]]),
            Err(ExecutorError::InvalidBatch(_))
        ));

        let _ = std::fs::remove_dir_all(dir);
    }
}
