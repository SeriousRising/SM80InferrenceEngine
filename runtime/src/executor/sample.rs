//! Host sampling for shortlists and full-vocabulary Hy4 heads (docs/sampling.md).

use std::collections::HashMap;

/// Candidates `lm_topk` writes per head row (its `CANDIDATES`). `top_k`
/// is clamped to it, and penalties reorder only these candidates.
pub const TOP_K_MAX: usize = 64;

/// One request's sampling parameters, fixed for its whole reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Zero selects greedy decoding. Dense Hy4 targets apply active reply penalties first.
    pub temperature: f32,
    /// Candidates kept after penalties. Dense heads may use the entire vocabulary.
    pub top_k: u32,
    pub top_p: f32,
    /// 1 is off.
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: TOP_K_MAX as u32,
        top_p: 1.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0,
    };

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    pub fn uses_history(&self) -> bool {
        // Two negative-zero penalties can turn a seen -0.0 logit into +0.0.
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.presence_penalty.is_sign_negative()
                && self.frequency_penalty.is_sign_negative())
    }

    /// True when candidate generation needs at most `max_k` raw top-k
    /// candidates without altering the sampled distribution: `top_k` fits in
    /// `1..=max_k` and no history-based penalty is active.
    pub fn fits_topk_fast(&self, max_k: u32) -> bool {
        (1..=max_k).contains(&self.top_k) && !self.uses_history()
    }

    /// True when `presence_penalty` is the sole active history penalty and
    /// `top_k` fits in `1..=max_k`, enabling GPU presence-penalized top-20
    /// (`--fast-presence-topk20`, Wave D12).
    pub fn fits_presence_topk_fast(&self, max_k: u32) -> bool {
        !self.is_greedy()
            && (1..=max_k).contains(&self.top_k)
            && self.presence_penalty != 0.0
            && self.presence_penalty.is_finite()
            && self.frequency_penalty == 0.0
            && self.repetition_penalty == 1.0
    }

    /// True when a sampled slot is eligible for multi-slot GPU top-20
    /// (`--fast-batch-topk`, Wave P4b): `top_k` fits in `1..=max_k`, no
    /// frequency or repetition penalty, and `presence_penalty` is finite
    /// (zero or nonzero, supporting mixed penalized/unpenalized batches).
    pub fn fits_batch_presence_topk_fast(&self, max_k: u32) -> bool {
        !self.is_greedy()
            && (1..=max_k).contains(&self.top_k)
            && self.presence_penalty.is_finite()
            && self.frequency_penalty == 0.0
            && self.repetition_penalty == 1.0
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Independent uniform streams of one seed: the numbers one token position
/// can need (docs/sampling.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    /// A token drawn straight from the target's distribution.
    Plain,
    /// A draft token drawn from the drafter's distribution.
    Draft,
    /// The accept test of a drawn draft.
    Accept,
    /// The token that replaces a rejected draft.
    Residual,
}

/// The uniform draw in `[0, 1)` for the token at absolute `position` of a
/// sequence (prompt tokens included): splitmix64 output number `position`
/// of the stream that `seed` and `stream` name. A function of the three
/// only, so batching and prefix-cache hits cannot change a reply.
pub fn uniform(seed: u64, position: u64, stream: Stream) -> f64 {
    // Plain is salt 0: the values requests drew before streams existed.
    let salt = match stream {
        Stream::Plain => 0,
        Stream::Draft => 0xD1B5_4A32_D192_ED03,
        Stream::Accept => 0x8CB9_2BA7_2F3D_8DD7,
        Stream::Residual => 0xABC9_8388_FB8F_AC03,
    };
    let state =
        mix(seed ^ salt).wrapping_add(position.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (mix(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// The tokens one draw of a head row can return, most likely first, each
/// with its weight, and the weights' sum. None for a greedy request and
/// for a row whose largest logit is not finite (a NaN row, or nothing but
/// infinities).
///
/// Order: repetition penalty (divide a positive logit, multiply a
/// negative one), presence and frequency penalties, temperature, top-k,
/// top-p (the shortest descending prefix whose mass reaches `top_p`).
fn nucleus(
    logits: &[f32],
    ids: &[i32],
    sampling: &Sampling,
    count: impl Fn(i32) -> u32,
) -> Option<(Vec<(i32, f64)>, f64)> {
    if sampling.is_greedy() || !logits.first().is_some_and(|top| top.is_finite()) {
        return None;
    }
    let scored = logits
        .iter()
        .zip(ids)
        .map(|(&logit, &id)| (penalized(logit, id, sampling, &count), id))
        .collect();
    Some(ranked_nucleus(scored, sampling))
}

fn penalized(logit: f32, id: i32, sampling: &Sampling, count: &impl Fn(i32) -> u32) -> f64 {
    let value = f64::from(logit);
    if !sampling.uses_history() {
        return value;
    }
    let seen = count(id);
    if seen == 0 {
        return value;
    }
    let repetition = f64::from(sampling.repetition_penalty);
    let adjusted = if value > 0.0 {
        value / repetition
    } else {
        value * repetition
    };
    adjusted
        - (f64::from(sampling.presence_penalty)
            + f64::from(sampling.frequency_penalty) * f64::from(seen))
}

fn ranked_nucleus(mut scored: Vec<(f64, i32)>, sampling: &Sampling) -> (Vec<(i32, f64)>, f64) {
    let order = |a: &(f64, i32), b: &(f64, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let kept = (sampling.top_k as usize).clamp(1, scored.len());
    if !scored.windows(2).all(|w| order(&w[0], &w[1]).is_le()) {
        if kept < scored.len() {
            scored.select_nth_unstable_by(kept, order);
            scored.truncate(kept);
        }
        scored.sort_unstable_by(order);
    }
    let top = scored[0].0;
    let temperature = f64::from(sampling.temperature);
    let weights: Vec<f64> = scored[..kept]
        .iter()
        .map(|(logit, _)| ((logit - top) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let (mut nucleus, mut mass) = (0, 0.0);
    for weight in &weights {
        mass += weight;
        nucleus += 1;
        if mass >= f64::from(sampling.top_p) * total {
            break;
        }
    }
    let kept = scored[..nucleus]
        .iter()
        .zip(&weights)
        .map(|((_, id), weight)| (*id, *weight))
        .collect();
    (kept, mass)
}

/// Inverse-CDF draw over `weights`, which sum to `mass`.
fn pick(weights: &[(i32, f64)], mass: f64, uniform: f64) -> i32 {
    let mut draw = uniform * mass;
    for (id, weight) in weights {
        if draw < *weight {
            return *id;
        }
        draw -= weight;
    }
    // Rounding left the draw at the end.
    weights[weights.len() - 1].0
}

/// A draft token for one position and the distribution it was drawn from
/// (docs/sampling.md).
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    /// Absolute index of the token the draft stands for.
    pub position: u64,
    pub token: i32,
    /// Every token the draw could have returned, with its probability.
    pub q: Vec<(i32, f64)>,
}

/// Draws the draft for the token at absolute `position` from one drafter
/// head row: the request's temperature, top-k and top-p, no penalties.
/// None where [`verify`] would take the argmax.
pub fn draft(logits: &[f32], ids: &[i32], sampling: &Sampling, position: u64) -> Option<Proposal> {
    let (weights, mass) = nucleus(logits, ids, sampling, |_| 0)?;
    // The rule reads q(d) by the first match, so an id listed twice would understate it.
    debug_assert!(
        weights
            .iter()
            .enumerate()
            .all(|(index, (id, _))| weights[..index].iter().all(|(earlier, _)| earlier != id)),
        "a draft candidate id is listed twice"
    );
    Some(Proposal {
        position,
        token: pick(
            &weights,
            mass,
            uniform(sampling.seed, position, Stream::Draft),
        ),
        q: weights
            .iter()
            .map(|(id, weight)| (*id, weight / mass))
            .collect(),
    })
}

/// The token at absolute `position`, drawn from one head row. `logits`
/// and `ids` are the row's candidates in `lm_topk` order, `argmax` is the
/// device argmax of the row, and `count(id)` is how often the reply so
/// far contains `id`.
///
/// The draw is inverse-CDF over the row's `nucleus`. A greedy request,
/// and a row whose largest logit is not finite, takes `argmax`, which is
/// what greedy decoding emits for it.
///
/// With the `proposal` a verify row's draft came from, this is the
/// speculative-sampling rule: keep the draft `d` with probability
/// `min(1, p(d) / q(d))`, otherwise return a draw from the normalised
/// `max(p - q, 0)`, which is never `d`. The returned token is
/// distributed as `p`, the row's own distribution, for any `q`.
pub fn verify(
    logits: &[f32],
    ids: &[i32],
    argmax: i32,
    sampling: &Sampling,
    position: u64,
    count: impl Fn(i32) -> u32,
    proposal: Option<&Proposal>,
) -> i32 {
    let Some((weights, mass)) = nucleus(logits, ids, sampling, count) else {
        return argmax;
    };
    let Some(proposal) = proposal else {
        return pick(
            &weights,
            mass,
            uniform(sampling.seed, position, Stream::Plain),
        );
    };
    let draft = proposal.token;
    let of = |candidates: &[(i32, f64)], id: i32| {
        candidates
            .iter()
            .find(|(candidate, _)| *candidate == id)
            .map_or(0.0, |(_, weight)| *weight)
    };
    let others: Vec<(i32, f64)> = weights
        .iter()
        .copied()
        .filter(|(id, _)| *id != draft)
        .collect();
    // With no other token p is all on the draft, and the test below can only pass.
    if others.is_empty()
        || uniform(sampling.seed, position, Stream::Accept) * of(&proposal.q, draft)
            < of(&weights, draft) / mass
    {
        return draft;
    }
    let mut residual: Vec<(i32, f64)> = others
        .iter()
        .map(|(id, weight)| (*id, weight / mass - of(&proposal.q, *id)))
        .filter(|(_, weight)| *weight > 0.0)
        .collect();
    // A rejection means p(d) < q(d), so some other token has p > q; only rounding
    // can leave none, and then p without the draft stands in.
    if residual.is_empty() {
        residual = others;
    }
    let total = residual.iter().map(|(_, weight)| weight).sum();
    pick(
        &residual,
        total,
        uniform(sampling.seed, position, Stream::Residual),
    )
}

/// Whether `logits` and `ids` are what `lm_topk` must write for the row
/// `values` (`--check-topk`): its largest values in descending order,
/// lowest id first among equal ones, or for a row with a NaN the first
/// NaN's id with a NaN logit in front.
pub fn candidates_match(values: &[f32], logits: &[f32], ids: &[i32]) -> bool {
    if let Some(nan) = values.iter().position(|value| value.is_nan()) {
        return logits[0].is_nan() && ids[0] == nan as i32;
    }
    let mut order: Vec<usize> = (0..values.len()).collect();
    // -0.0 and +0.0 are one logit, so compare with ==, which total_cmp does not.
    order.sort_by(|a, b| {
        values[*b]
            .partial_cmp(&values[*a])
            .expect("no NaN in this row")
            .then(a.cmp(b))
    });
    order
        .iter()
        .zip(logits.iter().zip(ids))
        .all(|(index, (logit, id))| *index as i32 == *id && values[*index] == *logit)
}

/// A sampled request's state between steps. Track reply tokens only when
/// the penalties can change a score. Prompt tokens are not counted.
#[derive(Clone, Debug)]
pub struct SlotSampler {
    sampling: Sampling,
    /// Absolute index of the first reply token (the prompt's length). A
    /// short last prefill chunk runs as a decode step, so the step kind
    /// cannot tell prompt tokens from reply tokens; the index can.
    reply_start: u64,
    counts: Option<HashMap<i32, u32>>,
    /// Optional O(1) committed-reply presence bitmask (`ceil(V / 32)` u32s)
    /// allocated only when `--fast-presence-topk20` or `--fast-batch-topk` is enabled on this slot.
    presence_mask: Option<Vec<u32>>,
    /// Monotonic version counter incremented when `presence_mask` is enabled or a new bit is set.
    presence_mask_version: u64,
    /// The proposals behind the drafts of the slot's next verify step;
    /// empty when its drafts are greedy.
    proposals: Vec<Proposal>,
}

impl SlotSampler {
    pub fn new(sampling: Sampling, reply_start: u64) -> Self {
        Self {
            sampling,
            reply_start,
            counts: sampling.uses_history().then(HashMap::new),
            presence_mask: None,
            presence_mask_version: 0,
            proposals: Vec::new(),
        }
    }

    /// Allocates and backfills the committed-reply presence bitmask for GPU
    /// `--fast-presence-topk20` / `--fast-batch-topk` staging (`ceil(vocab_size / 32)` u32 words).
    pub fn enable_presence_mask(&mut self, vocab_size: usize) {
        let words = vocab_size.div_ceil(32);
        let mut mask = vec![0u32; words];
        if let Some(counts) = &self.counts {
            for (&id, &count) in counts {
                if count > 0
                    && let Ok(idx) = usize::try_from(id)
                {
                    let word = idx >> 5;
                    if word < mask.len() {
                        mask[word] |= 1u32 << (idx & 31);
                    }
                }
            }
        }
        self.presence_mask = Some(mask);
        self.presence_mask_version = self.presence_mask_version.wrapping_add(1).max(1);
    }

    pub fn presence_mask(&self) -> Option<&[u32]> {
        self.presence_mask.as_deref()
    }

    pub fn presence_mask_version(&self) -> u64 {
        self.presence_mask_version
    }

    pub fn sampling(&self) -> &Sampling {
        &self.sampling
    }

    pub fn reply_start(&self) -> u64 {
        self.reply_start
    }

    /// Hands over the proposals the slot's next verify step's drafts were
    /// drawn from, in draft order. They are used by that step only.
    pub fn set_proposals(&mut self, proposals: Vec<Proposal>) {
        self.proposals = proposals;
    }

    /// The reply tokens among `inputs`, whose first sits at absolute index `at`.
    fn reply(inputs: &[i64], at: u64, reply_start: u64) -> &[i64] {
        let prompt = reply_start.saturating_sub(at).min(inputs.len() as u64);
        &inputs[prompt as usize..]
    }

    /// Samples the head rows `first..` of one step. `inputs` holds every
    /// token the step feeds, row by row, the first at absolute index `at`;
    /// row `r` yields the token at `at + r + 1` and counts the reply
    /// tokens among `inputs[..=r]` (the current token, then the drafts).
    ///
    /// When the drafts fed (`inputs[1..]`) are exactly the stashed
    /// proposals' tokens at their positions, each draft's row applies the
    /// speculative-sampling rule ([`verify`]). Otherwise every row is a
    /// plain draw, which is exact for any draft once the caller accepts
    /// only equal tokens.
    ///
    /// When `presence_already_applied` is true the candidate `logits`
    /// already had `presence_penalty` subtracted on the GPU across the full
    /// vocabulary (`--fast-presence-topk20`), so host sampling skips
    /// re-applying penalties while keeping proposals and streams exact.
    pub fn rows_with_presence_applied(
        &self,
        logits: &[f32],
        ids: &[i32],
        argmax: &[i32],
        inputs: &[i64],
        at: u64,
        first: usize,
        presence_already_applied: bool,
    ) -> Vec<i32> {
        debug_assert!(
            !presence_already_applied
                || (self.sampling.frequency_penalty == 0.0
                    && self.sampling.repetition_penalty == 1.0),
            "presence_already_applied is only valid when presence_penalty is the sole penalty"
        );
        let proposed = inputs.len() == self.proposals.len() + 1
            && self.proposals.iter().zip(&inputs[1..]).zip(at + 1..).all(
                |((proposal, fed), position)| {
                    i64::from(proposal.token) == *fed && proposal.position == position
                },
            );
        argmax
            .iter()
            .enumerate()
            .map(|(row, &argmax)| {
                let step_row = first + row;
                let logits = &logits[row * TOP_K_MAX..(row + 1) * TOP_K_MAX];
                let ids = &ids[row * TOP_K_MAX..(row + 1) * TOP_K_MAX];
                let position = at + step_row as u64 + 1;
                let proposal = self.proposals.get(step_row).filter(|_| proposed);
                if !presence_already_applied && let Some(counts) = &self.counts {
                    let fed = Self::reply(
                        &inputs[..inputs.len().min(step_row + 1)],
                        at,
                        self.reply_start,
                    );
                    verify(
                        logits,
                        ids,
                        argmax,
                        &self.sampling,
                        position,
                        |id| {
                            counts.get(&id).copied().unwrap_or(0)
                                + fed.iter().filter(|fed| **fed == i64::from(id)).count() as u32
                        },
                        proposal,
                    )
                } else {
                    verify(
                        logits,
                        ids,
                        argmax,
                        &self.sampling,
                        position,
                        |_| 0,
                        proposal,
                    )
                }
            })
            .collect()
    }

    /// Counts the reply tokens among a step's committed inputs, the first
    /// of which sits at absolute index `at`, and drops the step's proposals.
    pub fn commit(&mut self, tokens: &[i64], at: u64) {
        self.proposals.clear();
        if let Some(counts) = &mut self.counts {
            for token in Self::reply(tokens, at, self.reply_start) {
                let id = *token as i32;
                *counts.entry(id).or_insert(0) += 1;
                if let Some(mask) = &mut self.presence_mask
                    && let Ok(idx) = usize::try_from(id)
                {
                    let word = idx >> 5;
                    if word < mask.len() {
                        let bit = 1u32 << (idx & 31);
                        if (mask[word] & bit) == 0 {
                            mask[word] |= bit;
                            self.presence_mask_version =
                                self.presence_mask_version.wrapping_add(1).max(1);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warm(temperature: f32) -> Sampling {
        Sampling {
            temperature,
            ..Sampling::GREEDY
        }
    }

    #[test]
    fn temperature_zero_and_top_k_one_take_the_argmax() {
        let (logits, ids) = ([2.0, 1.5, 1.0], [40, 41, 42]);
        for seed in 0..200 {
            let greedy = Sampling {
                seed,
                ..Sampling::GREEDY
            };
            // Greedy returns the device argmax even when it is not candidate 0.
            assert_eq!(verify(&logits, &ids, 99, &greedy, seed, |_| 5, None), 99);
            let top1 = Sampling {
                seed,
                top_k: 1,
                ..warm(1.0)
            };
            assert_eq!(verify(&logits, &ids, 99, &top1, seed, |_| 0, None), 40);
        }
    }

    fn row(probabilities: &[(i32, f64)]) -> (Vec<f32>, Vec<i32>) {
        let mut sorted = probabilities.to_vec();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut logits = vec![f32::NEG_INFINITY; TOP_K_MAX];
        let mut ids = vec![0; TOP_K_MAX];
        for (index, (id, probability)) in sorted.iter().enumerate() {
            logits[index] = probability.ln() as f32;
            ids[index] = *id;
        }
        (logits, ids)
    }

    #[test]
    fn speculative_sampling_preserves_target_and_acceptance_distributions() {
        let cases: &[(&[f64], &[f64])] = &[
            (&[0.7, 0.2, 0.1], &[0.05, 0.15, 0.8]),
            (&[0.5, 0.3, 0.2], &[0.6, 0.4, 0.0]),
            (&[0.6, 0.4, 0.0], &[0.0, 0.4, 0.6]),
            (&[0.25, 0.75, 0.0], &[0.0, 0.0, 1.0]),
            (&[0.5, 0.3, 0.2], &[0.5, 0.3, 0.2]),
            (&[0.1, 0.45, 0.45], &[0.9, 0.05, 0.05]),
        ];
        let logits = |distribution: &[f64]| {
            let probabilities: Vec<_> = distribution
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, prob)| *prob > 0.0)
                .map(|(id, prob)| (id as i32, prob))
                .collect();
            row(&probabilities)
        };
        let seeds = 40_000;
        for &(p, q) in cases {
            let (target_logits, ids) = logits(p);
            let (draft_logits, draft_ids) = logits(q);
            let mut branches = [[0; 3]; 2];
            for seed in 0..seeds {
                let sampling = Sampling { seed, ..warm(1.0) };
                let proposal = draft(&draft_logits, &draft_ids, &sampling, 100).unwrap();
                let token = proposal.token;
                let mut sampler = SlotSampler::new(sampling, 0);
                sampler.set_proposals(vec![proposal]);
                let emitted = sampler.rows_with_presence_applied(
                    &target_logits,
                    &ids,
                    &[ids[0]],
                    &[50, i64::from(token)],
                    99,
                    0,
                    false,
                )[0];
                branches[usize::from(emitted != token)][emitted as usize] += 1;
            }
            for (id, (&p, &q)) in p.iter().zip(q).enumerate() {
                for (observed, expected) in [
                    (branches[0][id], p.min(q)),
                    (branches[1][id], (p - q).max(0.0)),
                ] {
                    assert!(
                        (f64::from(observed) / seeds as f64 - expected).abs() < 0.015,
                        "token {id}: expected {expected}, got {observed}/{seeds}"
                    );
                }
            }
        }
    }
}
