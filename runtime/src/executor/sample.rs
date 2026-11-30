//! Host sampler for the batched serving path (docs/sampling.md): one
//! token from the `lm_topk` candidates of a head row.

use std::collections::HashMap;

/// Candidates `lm_topk` writes per head row (its `CANDIDATES`). `top_k`
/// is clamped to it, and penalties reorder only these candidates.
pub const TOP_K_MAX: usize = 64;

/// One request's sampling parameters, fixed for its whole reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 decodes greedily: the device argmax, with no other field read.
    pub temperature: f32,
    /// Candidates kept after the penalties, `1..=TOP_K_MAX`.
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
    /// `1..=max_k` and either penalties are ignored (MTP drafter) or no
    /// history-based penalty is active.
    pub fn fits_topk_fast(&self, max_k: u32, ignore_penalties: bool) -> bool {
        (1..=max_k).contains(&self.top_k) && (ignore_penalties || !self.uses_history())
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
    /// Tree draft draw for sibling rank `j` (`0` matches `Stream::Draft`).
    TreeDraft(u8),
    /// Tree accept test for sibling rank `j` (`0` matches `Stream::Accept`).
    TreeAccept(u8),
}

/// The uniform draw in `[0, 1)` for the token at absolute `position` of a
/// sequence (prompt tokens included): splitmix64 output number `position`
/// of the stream that `seed` and `stream` name. A function of the three
/// only, so batching and prefix-cache hits cannot change a reply.
pub fn uniform(seed: u64, position: u64, stream: Stream) -> f64 {
    // Plain is salt 0: the values requests drew before streams existed.
    let salt = match stream {
        Stream::Plain => 0,
        Stream::Draft | Stream::TreeDraft(0) => 0xD1B5_4A32_D192_ED03,
        Stream::Accept | Stream::TreeAccept(0) => 0x8CB9_2BA7_2F3D_8DD7,
        Stream::Residual => 0xABC9_8388_FB8F_AC03,
        Stream::TreeDraft(j) => {
            0xD1B5_4A32_D192_ED03u64 ^ u64::from(j).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        }
        Stream::TreeAccept(j) => {
            0x8CB9_2BA7_2F3D_8DD7u64 ^ u64::from(j).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        }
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
    let uses_history = sampling.uses_history();
    let mut scored: Vec<(f64, i32)> = logits
        .iter()
        .zip(ids)
        .map(|(&logit, &id)| {
            let mut logit = f64::from(logit);
            let seen = count(id);
            if seen > 0 && uses_history {
                let repetition = f64::from(sampling.repetition_penalty);
                logit = if logit > 0.0 {
                    logit / repetition
                } else {
                    logit * repetition
                };
                logit -= f64::from(sampling.presence_penalty)
                    + f64::from(sampling.frequency_penalty) * f64::from(seen);
            }
            (logit, id)
        })
        .collect();
    // Skip re-sorting when candidates are already in exact `total_cmp`
    // descending-logit, ascending-id order (the common case from lm_topk).
    let already_ordered = scored
        .windows(2)
        .all(|w| w[1].0.total_cmp(&w[0].0).then(w[0].1.cmp(&w[1].1)).is_le());
    if !already_ordered {
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    }
    let kept = (sampling.top_k as usize).clamp(1, scored.len());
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
    Some((kept, mass))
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

/// The token at absolute `position`, drawn from one head row. `logits`
/// and `ids` are the row's candidates in `lm_topk` order, `argmax` is the
/// device argmax of the row, and `count(id)` is how often the reply so
/// far contains `id`.
///
/// The draw is inverse-CDF over the row's `nucleus`. A greedy request,
/// and a row whose largest logit is not finite, takes `argmax`, which is
/// what greedy decoding emits for it.
pub fn sample(
    logits: &[f32],
    ids: &[i32],
    argmax: i32,
    sampling: &Sampling,
    position: u64,
    count: impl Fn(i32) -> u32,
) -> i32 {
    verify(logits, ids, argmax, sampling, position, count, None)
}

/// A draft token for one position and the distribution it was drawn from
/// (`--draft-sampling`, docs/sampling.md).
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    /// Absolute index of the token the draft stands for.
    pub position: u64,
    pub token: i32,
    /// Every token the draw could have returned, with its probability.
    pub q: Vec<(i32, f64)>,
}

impl Proposal {
    /// Probability `q(token)` of the drawn draft token under its proposal
    /// distribution (`--adaptive-mtp`).
    pub fn drawn_prob(&self) -> f32 {
        self.q
            .iter()
            .find(|(id, _)| *id == self.token)
            .map_or(0.0, |(_, prob)| {
                if prob.is_finite() {
                    (*prob as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
    }
}

/// Top-1 softmax probability over `lm_topk`'s descending candidate logits
/// (`--adaptive-mtp` greedy confidence). Computed in f64; returns `0.0` for
/// empty or non-finite top-logit rows.
pub fn top1_softmax_prob(logits: &[f32]) -> f32 {
    let Some(&top) = logits.first() else {
        return 0.0;
    };
    if !top.is_finite() {
        return 0.0;
    }
    let top = f64::from(top);
    let sum: f64 = logits
        .iter()
        .map(|&logit| {
            if logit.is_finite() {
                (f64::from(logit) - top).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 && sum.is_finite() {
        (1.0 / sum).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Draws the draft for the token at absolute `position` from one drafter
/// head row: the request's temperature, top-k and top-p, no penalties.
/// None where [`sample`] would take the argmax.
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

/// [`sample`] for a verify row. With the `proposal` its draft came from,
/// this is the speculative-sampling rule: keep the draft `d` with
/// probability `min(1, p(d) / q(d))`, otherwise return a draw from the
/// normalised `max(p - q, 0)`, which is never `d`. The returned token is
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

/// Top-1 probability of a draft head row under `sampling` (temperature-scaled nucleus if sampled,
/// or temperature-1 softmax over the returned top-k logits if greedy). Used for confidence-adaptive
/// MTP tree branching.
pub fn top1_probability(logits: &[f32], ids: &[i32], sampling: &Sampling) -> f32 {
    if sampling.is_greedy() {
        return top1_softmax_prob(logits);
    }
    let Some((weights, mass)) = nucleus(logits, ids, sampling, |_| 0) else {
        return 0.0;
    };
    if mass > 0.0 && mass.is_finite() {
        (weights[0].1 / mass).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Draft `fanout` distinct candidate children from one drafter head row:
/// - Greedy (`temperature == 0`): deterministic top-`fanout` distinct tokens by descending logit /
///   ascending token ID (`q = [(tok, 1.0)]`).
/// - Sampled (`temperature > 0`): Without-Replacement sequential draws using stateless
///   `Stream::TreeDraft(j)` (`j == 0` matches `Stream::Draft` bit-for-bit). If `top_p` truncation
///   exhausts the nucleus before `fanout` distinct children are drawn, falls back to un-truncated
///   temperature softmax over remaining finite candidates so every sibling stays distinct and
///   carries its exact conditional distribution `q^{(j)}` for 100% lossless tree verification.
pub fn draft_tree_children(
    logits: &[f32],
    ids: &[i32],
    sampling: &Sampling,
    position: u64,
    fanout: usize,
) -> Vec<Proposal> {
    if fanout == 0 || !logits.first().is_some_and(|top| top.is_finite()) {
        return Vec::new();
    }
    if sampling.is_greedy() {
        let mut order: Vec<(f32, i32)> = logits
            .iter()
            .zip(ids)
            .filter(|(l, _)| l.is_finite())
            .map(|(&l, &id)| (l, id))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = Vec::with_capacity(fanout);
        for &(_, id) in &order {
            if out.iter().any(|p: &Proposal| p.token == id) {
                continue;
            }
            out.push(Proposal {
                position,
                token: id,
                q: vec![(id, 1.0)],
            });
            if out.len() == fanout {
                break;
            }
        }
        return out;
    }

    let Some((base_weights, _base_mass)) = nucleus(logits, ids, sampling, |_| 0) else {
        return Vec::new();
    };
    // Full un-truncated temperature softmax over all finite top-k candidates for fallback when
    // top_p truncates to fewer than `fanout` tokens.
    let mut full_scored: Vec<(f64, i32)> = logits
        .iter()
        .zip(ids)
        .filter(|(l, _)| l.is_finite())
        .map(|(&l, &id)| (f64::from(l), id))
        .collect();
    full_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut dedup_full: Vec<(f64, i32)> = Vec::with_capacity(full_scored.len());
    for (l, id) in full_scored {
        if !dedup_full.iter().any(|(_, seen)| *seen == id) {
            dedup_full.push((l, id));
        }
    }
    let temp = f64::from(sampling.temperature);
    let full_top = dedup_full.first().map_or(0.0, |(l, _)| *l);
    let full_weights: Vec<(i32, f64)> = dedup_full
        .iter()
        .filter_map(|&(l, id)| {
            let w = ((l - full_top) / temp).exp();
            (w > 0.0 && w.is_finite()).then_some((id, w))
        })
        .collect();

    let mut chosen_ids: Vec<i32> = Vec::with_capacity(fanout);
    let mut out = Vec::with_capacity(fanout);
    for j in 0..fanout {
        let mut rem: Vec<(i32, f64)> = base_weights
            .iter()
            .copied()
            .filter(|(id, _)| !chosen_ids.contains(id))
            .collect();
        if rem.is_empty() {
            rem = full_weights
                .iter()
                .copied()
                .filter(|(id, _)| !chosen_ids.contains(id))
                .collect();
        }
        let mass: f64 = rem.iter().map(|(_, w)| *w).sum();
        if rem.is_empty() || !(mass > 0.0 && mass.is_finite()) {
            break;
        }
        let u = uniform(sampling.seed, position, Stream::TreeDraft(j as u8));
        let token = pick(&rem, mass, u);
        let q: Vec<(i32, f64)> = rem.iter().map(|&(id, w)| (id, w / mass)).collect();
        chosen_ids.push(token);
        out.push(Proposal { position, token, q });
    }
    out
}

/// Exact 100% lossless Without-Replacement Sequential Residual Tree Rejection Sampling at one
/// parent node. Returns `(Some(accepted_child_node), token)` if one of `children` is accepted,
/// or `(None, bonus_token)` drawn from the exact residual distribution if all children reject
/// (or if `children` is empty, a plain draw via `Stream::Plain`).
///
/// For `children.len() == 1`, matches [`verify`] bit-for-bit.
pub fn verify_tree_step(
    logits: &[f32],
    ids: &[i32],
    argmax: i32,
    sampling: &Sampling,
    position: u64,
    count: impl Fn(i32) -> u32,
    children: &[(usize, &Proposal)],
) -> (Option<usize>, i32) {
    let Some((weights, mass)) = nucleus(logits, ids, sampling, count) else {
        let matched = children
            .iter()
            .find(|(_, p)| p.token == argmax)
            .map(|&(node, _)| node);
        return (matched, argmax);
    };
    if children.is_empty() {
        let tok = pick(
            &weights,
            mass,
            uniform(sampling.seed, position, Stream::Plain),
        );
        return (None, tok);
    }

    let of = |candidates: &[(i32, f64)], id: i32| {
        candidates
            .iter()
            .find(|(candidate, _)| *candidate == id)
            .map_or(0.0, |(_, weight)| *weight)
    };

    // Maintain normalized residual target distribution `r` (starts as exact target `p`).
    let mut r: Vec<(i32, f64)> = weights.iter().map(|&(id, w)| (id, w / mass)).collect();

    for (j, &(child_node, proposal)) in children.iter().enumerate() {
        let draft = proposal.token;
        let r_draft = of(&r, draft);
        let q_draft = of(&proposal.q, draft);
        let others: Vec<(i32, f64)> = r.iter().copied().filter(|(id, _)| *id != draft).collect();

        if q_draft > 0.0
            && (others.is_empty()
                || uniform(sampling.seed, position, Stream::TreeAccept(j as u8)) * q_draft
                    < r_draft)
        {
            return (Some(child_node), draft);
        }

        // Reject sibling j: update residual r <- max(r - q^{(j)}, 0).
        // Skip renormalizing on the final sibling so B = 1 matches `sample::verify`
        // down to the last ULP (same `(residual, total)` passed to `pick`).
        let mut next_r: Vec<(i32, f64)> = others
            .iter()
            .map(|&(id, w)| (id, w - of(&proposal.q, id)))
            .filter(|(_, w)| *w > 0.0)
            .collect();
        if next_r.is_empty() {
            next_r = others;
        }
        let total: f64 = next_r.iter().map(|(_, w)| *w).sum();
        if total > 0.0 && total.is_finite() {
            if j + 1 < children.len() {
                for (_, w) in &mut next_r {
                    *w /= total;
                }
            }
            r = next_r;
        } else {
            break;
        }
    }

    let total: f64 = r.iter().map(|(_, w)| *w).sum();
    let bonus = if total > 0.0 && total.is_finite() {
        pick(
            &r,
            total,
            uniform(sampling.seed, position, Stream::Residual),
        )
    } else {
        argmax
    };
    (None, bonus)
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
    /// The proposals behind the drafts of the slot's next verify step
    /// (`--draft-sampling`); empty otherwise.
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

    /// Committed reply-token count for `id` (0 when penalties do not use history).
    pub fn committed_count(&self, id: i32) -> u32 {
        self.counts
            .as_ref()
            .and_then(|counts| counts.get(&id).copied())
            .unwrap_or(0)
    }

    /// Rank 1 has committed through the accepted draft. Its emitted bonus is
    /// already in the reply, but will enter the target's history on the next verify.
    pub(super) fn penalize_root_candidates(
        &self,
        logits: &mut [f32],
        mapped_ids: &[i32],
        bonus: i64,
    ) {
        for (logit, &id) in logits.iter_mut().zip(mapped_ids) {
            if i64::from(id) == bonus || self.committed_count(id) > 0 {
                *logit -= self.sampling.presence_penalty;
            }
        }
    }

    /// Committed reply-token count for `id` plus occurrences among a branch's ancestor
    /// `ancestor_tokens` (starting at absolute index `base_position`), isolating siblings.
    pub fn count_with_ancestor_prefix(
        &self,
        id: i32,
        base_position: u64,
        ancestor_tokens: &[i32],
    ) -> u32 {
        let Some(counts) = &self.counts else {
            return 0;
        };
        let prompt = self
            .reply_start
            .saturating_sub(base_position)
            .min(ancestor_tokens.len() as u64) as usize;
        let in_branch = ancestor_tokens[prompt..]
            .iter()
            .filter(|&&tok| tok == id)
            .count() as u32;
        counts.get(&id).copied().unwrap_or(0) + in_branch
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
    pub fn rows(
        &self,
        logits: &[f32],
        ids: &[i32],
        argmax: &[i32],
        inputs: &[i64],
        at: u64,
        first: usize,
    ) -> Vec<i32> {
        self.rows_with_presence_applied(logits, ids, argmax, inputs, at, first, false)
    }

    /// Like [`Self::rows`], but when `presence_already_applied` is true the
    /// candidate `logits` already had `presence_penalty` subtracted on the GPU
    /// across the full vocabulary (`--fast-presence-topk20`), so host sampling
    /// skips re-applying penalties while keeping proposals and streams exact.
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
    use super::super::mtp::greedy_accept;
    use super::*;

    fn warm(temperature: f32) -> Sampling {
        Sampling {
            temperature,
            ..Sampling::GREEDY
        }
    }

    /// Emitted-token frequencies over `seeds` draws of one row.
    fn frequencies(
        logits: &[f32],
        ids: &[i32],
        sampling: Sampling,
        count: impl Fn(i32) -> u32,
    ) -> HashMap<i32, f64> {
        let seeds = 20_000;
        let mut seen = HashMap::new();
        for seed in 0..seeds {
            let sampling = Sampling { seed, ..sampling };
            *seen
                .entry(sample(logits, ids, ids[0], &sampling, 7, &count))
                .or_insert(0.0) += 1.0 / seeds as f64;
        }
        seen
    }

    fn close(actual: Option<&f64>, expected: f64) -> bool {
        // 20,000 draws: a frequency's standard deviation is at most 0.0036.
        (actual.copied().unwrap_or(0.0) - expected).abs() < 0.015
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
            assert_eq!(sample(&logits, &ids, 99, &greedy, seed, |_| 5), 99);
            let top1 = Sampling {
                seed,
                top_k: 1,
                ..warm(1.0)
            };
            assert_eq!(sample(&logits, &ids, 99, &top1, seed, |_| 0), 40);
        }
    }

    #[test]
    fn a_row_without_a_finite_top_logit_takes_the_argmax() {
        let ids = [3, 4];
        for top in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(sample(&[top, 0.0], &ids, 3, &warm(1.0), 0, |_| 0), 3);
        }
    }

    #[test]
    fn temperature_scales_the_distribution() {
        // ln 2 apart: 2:1 at temperature 1, 4:1 at 0.5.
        let (logits, ids) = ([2.0_f32.ln(), 0.0], [1, 2]);
        let cold = frequencies(&logits, &ids, warm(0.5), |_| 0);
        assert!(
            close(cold.get(&1), 0.8) && close(cold.get(&2), 0.2),
            "{cold:?}"
        );
        let unit = frequencies(&logits, &ids, warm(1.0), |_| 0);
        assert!(close(unit.get(&1), 2.0 / 3.0), "{unit:?}");
    }

    #[test]
    fn top_k_and_top_p_truncate_a_hand_written_row() {
        // Probabilities 0.5, 0.25, 0.125, 0.125.
        let logits = [0.0, -(2.0_f32.ln()), -(4.0_f32.ln()), -(4.0_f32.ln())];
        let ids = [10, 11, 12, 13];
        let top2 = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 2,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(close(top2.get(&10), 2.0 / 3.0) && close(top2.get(&11), 1.0 / 3.0));
        assert_eq!(top2.len(), 2, "{top2:?}");
        // 0.5 + 0.25 reaches 0.7, so two tokens stay; 0.5 alone reaches 0.5.
        let nucleus = frequencies(
            &logits,
            &ids,
            Sampling {
                top_p: 0.7,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(
            close(nucleus.get(&10), 2.0 / 3.0) && nucleus.len() == 2,
            "{nucleus:?}"
        );
        let half = frequencies(
            &logits,
            &ids,
            Sampling {
                top_p: 0.5,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert_eq!(half.len(), 1, "{half:?}");
        // top-p applies to the mass top-k kept: 0.5 of {0.5, 0.25} needs both.
        let both = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 2,
                top_p: 0.7,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert_eq!(both.len(), 2, "{both:?}");
        // A top_k above the candidate count keeps them all.
        let all = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 64,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(
            close(all.get(&12), 0.125) && close(all.get(&13), 0.125),
            "{all:?}"
        );
    }

    #[test]
    fn each_penalty_moves_only_tokens_already_in_the_reply() {
        let ln2 = 2.0_f32.ln();
        let seen = |id| if id == 1 { 2 } else { 0 };
        // Presence: token 1 falls from ln 2 to 0 once, however often it occurred.
        let presence = Sampling {
            presence_penalty: ln2,
            ..warm(1.0)
        };
        let got = frequencies(&[ln2, 0.0], &[1, 2], presence, seen);
        assert!(close(got.get(&1), 0.5), "{got:?}");
        // Frequency: ln 2 for each of its two occurrences, to -ln 2 (1:2).
        let frequency = Sampling {
            frequency_penalty: ln2,
            ..warm(1.0)
        };
        let got = frequencies(&[ln2, 0.0], &[1, 2], frequency, seen);
        assert!(close(got.get(&1), 1.0 / 3.0), "{got:?}");
        // Repetition divides a positive logit: 2 ln 2 / 2 = ln 2 (2:1, was 4:1) ...
        let repetition = Sampling {
            repetition_penalty: 2.0,
            ..warm(1.0)
        };
        let got = frequencies(&[2.0 * ln2, 0.0], &[1, 2], repetition, seen);
        assert!(close(got.get(&1), 2.0 / 3.0), "{got:?}");
        // ... and multiplies a negative one: -ln 2 * 2 against 0 (1:4).
        let got = frequencies(&[0.0, -ln2], &[2, 1], repetition, seen);
        assert!(close(got.get(&1), 0.2), "{got:?}");
        // A penalized top-1 no longer wins top-k 1.
        let top1 = Sampling {
            top_k: 1,
            ..presence
        };
        assert_eq!(sample(&[0.5, 0.0], &[1, 2], 1, &top1, 0, seen), 2);
        // No penalty touches a token the reply does not contain.
        let got = frequencies(
            &[ln2, 0.0],
            &[3, 4],
            Sampling {
                frequency_penalty: 9.0,
                ..presence
            },
            seen,
        );
        assert!(close(got.get(&3), 2.0 / 3.0), "{got:?}");
    }

    #[test]
    fn the_draw_depends_on_the_seed_the_position_and_the_stream() {
        let plain = |seed, position| uniform(seed, position, Stream::Plain);
        let draws: Vec<f64> = (0..64).map(|position| plain(1, position)).collect();
        assert!(draws.iter().all(|draw| (0.0..1.0).contains(draw)));
        let mut distinct = draws.clone();
        distinct.sort_by(f64::total_cmp);
        distinct.dedup();
        assert_eq!(distinct.len(), draws.len(), "one seed, 64 positions");
        assert_ne!(plain(1, 5), plain(2, 5));
        assert_eq!(plain(1, 5), plain(1, 5));
        // The plain stream is the generator from before streams existed: these
        // bits were recorded on main at 25dd519, so seeded replies keep their tokens.
        for (seed, position, bits) in [
            (0, 0, 0x3fec_4415_072f_63b9_u64),
            (1, 5, 0x3fe3_1087_e915_296f),
            (11, 13, 0x3fe9_fc10_9c10_4f2d),
            (u64::MAX, 262_143, 0x3fe5_b0c3_57a9_79fd),
            (0xDEAD_BEEF, 1 << 40, 0x3fe5_3633_40ca_25b4),
        ] {
            assert_eq!(plain(seed, position).to_bits(), bits, "{seed} {position}");
        }
        // One position, four numbers.
        let mut streams: Vec<f64> = [
            Stream::Plain,
            Stream::Draft,
            Stream::Accept,
            Stream::Residual,
        ]
        .iter()
        .flat_map(|stream| (0..64).map(|position| uniform(1, position, *stream)))
        .collect();
        streams.sort_by(f64::total_cmp);
        streams.dedup();
        assert_eq!(streams.len(), 4 * 64);
    }

    /// One `lm_topk` row holding `probabilities` (token id, probability) at
    /// temperature 1: 64 candidates, the unused ones id 0 at -inf.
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

    /// Hand-written (p, q) pairs for the speculative-sampling rule.
    type Pair = (&'static str, Vec<(i32, f64)>, Vec<(i32, f64)>);
    fn pairs() -> Vec<Pair> {
        vec![
            (
                "q far from p",
                vec![(1, 0.7), (2, 0.2), (3, 0.1)],
                vec![(1, 0.05), (2, 0.15), (3, 0.8)],
            ),
            (
                "q misses part of p's support",
                vec![(1, 0.5), (2, 0.3), (3, 0.2)],
                vec![(1, 0.6), (2, 0.4)],
            ),
            (
                "drafts with p(d) = 0",
                vec![(1, 0.6), (2, 0.4)],
                vec![(2, 0.3), (3, 0.5), (4, 0.2)],
            ),
            (
                "q is one token of p",
                vec![(1, 0.25), (2, 0.75)],
                vec![(1, 1.0)],
            ),
            (
                "q is one token outside p",
                vec![(1, 0.25), (2, 0.75)],
                vec![(9, 1.0)],
            ),
            (
                "q equals p",
                vec![(1, 0.5), (2, 0.3), (3, 0.2)],
                vec![(1, 0.5), (2, 0.3), (3, 0.2)],
            ),
            ("p is one token", vec![(1, 1.0)], vec![(1, 0.4), (2, 0.6)]),
            // A partial rejection with two replacement tokens: the replacement draw must
            // not share its random number with the accept test.
            (
                "partly rejected, two replacements",
                vec![(1, 0.1), (2, 0.45), (3, 0.45)],
                vec![(1, 0.9), (2, 0.05), (3, 0.05)],
            ),
        ]
    }

    /// The rule is exact for any q: drawing the draft from q and verifying
    /// it against p emits tokens with p's frequencies. Token by token the
    /// accepted branch carries min(p, q) and the rejected branch
    /// max(p - q, 0), so the acceptance rate is sum(min(p, q)); a rejected
    /// row never reports its draft.
    #[test]
    fn a_drawn_draft_verified_by_the_rule_keeps_the_target_distribution() {
        let seeds = 40_000;
        // Standard deviations are below 0.0025 (40,000 draws); the tolerance is 0.015.
        for (name, p, q) in pairs() {
            let (p_logits, p_ids) = row(&p);
            let (q_logits, q_ids) = row(&q);
            let of = |pairs: &[(i32, f64)], id: i32| {
                pairs
                    .iter()
                    .find(|(candidate, _)| *candidate == id)
                    .map_or(0.0, |(_, probability)| *probability)
            };
            let mut drafted = HashMap::new();
            let mut accepted = HashMap::new();
            let mut rejected = HashMap::new();
            for seed in 0..seeds {
                let sampling = Sampling { seed, ..warm(1.0) };
                // The verify row's input sits at 99, so it yields the token at 100.
                let proposal = draft(&q_logits, &q_ids, &sampling, 100).unwrap();
                let token = proposal.token;
                *drafted.entry(token).or_insert(0.0) += 1.0 / seeds as f64;
                let mut sampler = SlotSampler::new(sampling, 0);
                sampler.set_proposals(vec![proposal]);
                let emitted = sampler.rows(
                    &p_logits,
                    &p_ids,
                    &[p_ids[0]],
                    &[50, i64::from(token)],
                    99,
                    0,
                )[0];
                // The accept test, redone from the hand-written numbers; draws at
                // the boundary are left to the frequencies below.
                let (ratio, target) = (
                    uniform(seed, 100, Stream::Accept) * of(&q, token),
                    of(&p, token),
                );
                if ratio > target + 1e-6 {
                    assert_ne!(emitted, token, "{name}: a rejected draft is not emitted");
                } else if ratio < target - 1e-6 {
                    assert_eq!(emitted, token, "{name}: an accepted draft is emitted");
                }
                let branch = if emitted == token {
                    &mut accepted
                } else {
                    &mut rejected
                };
                *branch.entry(emitted).or_insert(0.0) += 1.0 / seeds as f64;
            }
            let mut ids: Vec<i32> = p.iter().chain(&q).map(|(id, _)| *id).collect();
            ids.sort();
            ids.dedup();
            let mut rate = 0.0;
            for id in ids {
                let (p, q) = (of(&p, id), of(&q, id));
                let says = format!("{name}, token {id}: {accepted:?} {rejected:?}");
                assert!(close(drafted.get(&id), q), "{says}: drafts follow q");
                assert!(close(accepted.get(&id), p.min(q)), "{says}: accepted");
                assert!(
                    close(rejected.get(&id), (p - q).max(0.0)),
                    "{says}: rejected"
                );
                let emitted = accepted.get(&id).unwrap_or(&0.0) + rejected.get(&id).unwrap_or(&0.0);
                assert!(close(Some(&emitted), p), "{says}: emitted follows p");
                rate += p.min(q);
            }
            let measured: f64 = accepted.values().sum();
            assert!(
                close(Some(&measured), rate),
                "{name}: acceptance {measured}"
            );
        }
    }

    /// The draft for the token at a position is the inverse-CDF draw with
    /// that position's number of the draft stream, over the request's
    /// temperature, top-k and top-p without penalties, and the proposal
    /// keeps what could have been drawn.
    #[test]
    fn the_draft_draw_uses_the_draft_stream_at_the_tokens_position() {
        // Four equal candidates: the draw is the quarter the number falls in.
        let (logits, ids) = ([0.0_f32; 4], [10, 11, 12, 13]);
        let mut differs_from_plain = false;
        for seed in 0..200 {
            let sampling = Sampling { seed, ..warm(1.0) };
            for position in [0, 7, 262_143] {
                let quarter = |stream| 10 + (uniform(seed, position, stream) * 4.0).floor() as i32;
                let proposal = draft(&logits, &ids, &sampling, position).unwrap();
                assert_eq!(proposal.token, quarter(Stream::Draft));
                assert_eq!(proposal.position, position);
                assert_eq!(proposal.q, [(10, 0.25), (11, 0.25), (12, 0.25), (13, 0.25)]);
                differs_from_plain |= quarter(Stream::Draft) != quarter(Stream::Plain);
            }
        }
        assert!(differs_from_plain, "the seeds separate the two streams");
        // Probabilities 0.5, 0.25, 0.125, 0.125: top-k 2 leaves 2/3 and 1/3,
        // top-p 0.5 the first alone, and a colder draw sharpens them.
        let logits = [0.0, -(2.0_f32.ln()), -(4.0_f32.ln()), -(4.0_f32.ln())];
        let q = |sampling: Sampling| draft(&logits, &ids, &sampling, 3).unwrap().q;
        let top2 = q(Sampling {
            top_k: 2,
            ..warm(1.0)
        });
        assert_eq!(top2.len(), 2);
        assert!((top2[0].1 - 2.0 / 3.0).abs() < 1e-6 && top2[0].0 == 10);
        let half = q(Sampling {
            top_p: 0.5,
            ..warm(1.0)
        });
        assert_eq!(half, [(10, 1.0)]);
        assert!((q(warm(0.5))[0].1 - 16.0 / 22.0).abs() < 1e-6);
        // A penalty is the target's business: the draft's q ignores it.
        let penalized = Sampling {
            presence_penalty: 100.0,
            repetition_penalty: 3.0,
            ..warm(1.0)
        };
        assert_eq!(q(penalized), q(warm(1.0)));
        // No distribution, no proposal: the caller keeps the argmax draft.
        assert_eq!(draft(&logits, &ids, &Sampling::GREEDY, 3), None);
        assert_eq!(draft(&[f32::NAN, 0.0], &[1, 2], &warm(1.0), 3), None);
        assert_eq!(draft(&[], &[], &warm(1.0), 3), None);
    }

    /// A verify step applies the rule only to drafts that are exactly the
    /// stashed proposals at their positions; the bonus row, a step fed other
    /// drafts, and every step after the commit draw plainly.
    #[test]
    fn slot_rows_use_proposals_only_for_the_drafts_they_were_drawn_as() {
        let sampling = Sampling {
            seed: 21,
            ..warm(1.0)
        };
        // Five equal rows over tokens 1..=4; the drafter prefers 4.
        let p: Vec<(i32, f64)> = (1..=4).map(|id| (id, 0.25)).collect();
        let (row_logits, row_ids) = row(&p);
        let (logits, ids) = (row_logits.repeat(5), row_ids.repeat(5));
        let (q_logits, q_ids) = row(&[(4, 0.97), (3, 0.01), (2, 0.01), (1, 0.01)]);
        let at = 40;
        let proposals: Vec<Proposal> = (0..4)
            .map(|draft_index| draft(&q_logits, &q_ids, &sampling, at + 1 + draft_index).unwrap())
            .collect();
        let mut inputs = vec![9_i64];
        inputs.extend(proposals.iter().map(|proposal| i64::from(proposal.token)));
        let plain_at = |at: u64| -> Vec<i32> {
            (0..5)
                .map(|row| sample(&row_logits, &row_ids, 1, &sampling, at + 1 + row, |_| 0))
                .collect()
        };
        let plain = plain_at(at);
        let ruled: Vec<i32> = (0..4)
            .map(|row| {
                let proposal = Some(&proposals[row as usize]);
                verify(
                    &row_logits,
                    &row_ids,
                    1,
                    &sampling,
                    at + 1 + row,
                    |_| 0,
                    proposal,
                )
            })
            .collect();
        assert_ne!(
            ruled,
            plain[..4],
            "the seed separates the rule from a plain draw"
        );

        let mut sampler = SlotSampler::new(sampling, 0);
        let rows = |sampler: &SlotSampler, inputs: &[i64], at: u64| {
            sampler.rows(&logits, &ids, &[1; 5], inputs, at, 0)
        };
        assert_eq!(rows(&sampler, &inputs, at), plain, "no proposals");
        sampler.set_proposals(proposals.clone());
        let got = rows(&sampler, &inputs, at);
        assert_eq!(got[..4], ruled, "each draft's row applies the rule");
        assert_eq!(got[4], plain[4], "the bonus row has no draft");
        // Another draft, another position, or another count: plain draws.
        let mut other = inputs.clone();
        other[2] += 1;
        assert_eq!(rows(&sampler, &other, at), plain, "a draft differs");
        assert_eq!(
            rows(&sampler, &inputs, at + 1),
            plain_at(at + 1),
            "a position differs"
        );
        assert_eq!(
            sampler.rows(&logits, &ids, &[1; 4], &inputs[..4], at, 0),
            plain[..4],
            "fewer drafts than proposals"
        );
        sampler.set_proposals(proposals[..3].to_vec());
        assert_eq!(
            rows(&sampler, &inputs, at),
            plain,
            "fewer proposals than drafts"
        );
        // The commit ends the proposals' step.
        sampler.set_proposals(proposals);
        sampler.commit(&inputs[..1], at);
        assert_eq!(rows(&sampler, &inputs, at), plain, "after the commit");
    }

    /// Penalties shape p on a row with a proposal as on any other row.
    #[test]
    fn penalties_still_apply_to_the_target_of_a_proposed_row() {
        let (logits, ids) = row(&[(7, 0.6), (8, 0.4)]);
        let run = |presence_penalty: f32| -> HashMap<i32, u32> {
            let mut emitted = HashMap::new();
            for seed in 0..400 {
                let sampling = Sampling {
                    seed,
                    presence_penalty,
                    ..warm(1.0)
                };
                let mut sampler = SlotSampler::new(sampling, 0);
                sampler.set_proposals(vec![Proposal {
                    position: 31,
                    token: 7,
                    q: vec![(7, 1.0)],
                }]);
                // The current token is 7, so the row counts one 7 in the reply.
                let token = sampler.rows(&logits, &ids, &[7], &[7, 7], 30, 0)[0];
                *emitted.entry(token).or_insert(0) += 1;
            }
            emitted
        };
        // Unpenalized, p(7) = 0.6 against q(7) = 1: accepted six times in ten.
        let free = run(0.0);
        assert!((200..280).contains(&free[&7]), "{free:?}");
        // Penalized, p(7) is nothing: every draft is rejected for 8.
        assert_eq!(run(100.0), HashMap::from([(8, 400)]));
    }

    /// Sample-then-compare keeps the target distribution: over many seeds
    /// the first emitted token follows the row-0 probabilities whether its
    /// draft was accepted or rejected, and after an accepted draft the
    /// second token follows row 1's, independently of the first.
    #[test]
    fn accepting_only_equal_samples_keeps_the_target_distribution() {
        let ids = [5, 6, 7];
        // Row 0: 0.5, 0.3, 0.2. Row 1: 0.2, 0.2, 0.6.
        let row0 = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
        let row1 = [0.2_f32.ln(), 0.2_f32.ln(), 0.6_f32.ln()];
        let drafts = [6, 7];
        let seeds = 40_000;
        let mut first = HashMap::new();
        let mut second_after_accept = HashMap::new();
        let (mut accepted, mut rejected) = (0, 0);
        for seed in 0..seeds {
            let sampling = Sampling { seed, ..warm(1.0) };
            let targets = [
                sample(&row0, &ids, 5, &sampling, 100, |_| 0),
                sample(&row1, &ids, 7, &sampling, 101, |_| 0),
                sample(&row0, &ids, 5, &sampling, 102, |_| 0),
            ];
            let round = greedy_accept(&drafts, &targets).unwrap();
            *first.entry(round.emitted[0]).or_insert(0.0) += 1.0;
            if round.count == 0 {
                rejected += 1;
                assert_ne!(
                    round.emitted[0], drafts[0],
                    "a rejected draft is not emitted"
                );
            } else {
                accepted += 1;
                assert_eq!(round.emitted[0], drafts[0]);
                *second_after_accept.entry(round.emitted[1]).or_insert(0.0) += 1.0;
            }
        }
        // Standard deviations are below 0.0025 (40,000 draws) and 0.0045
        // (about 12,000 accepted rounds); the tolerance is 0.015.
        let scale = |counts: &HashMap<i32, f64>, total: f64| -> HashMap<i32, f64> {
            counts.iter().map(|(id, n)| (*id, n / total)).collect()
        };
        let first = scale(&first, seeds as f64);
        assert!(
            close(first.get(&5), 0.5) && close(first.get(&6), 0.3) && close(first.get(&7), 0.2),
            "{first:?}"
        );
        assert!(close(Some(&(f64::from(accepted) / seeds as f64)), 0.3));
        assert_eq!(accepted + rejected, seeds as i32);
        let second = scale(&second_after_accept, f64::from(accepted));
        assert!(
            close(second.get(&5), 0.2) && close(second.get(&6), 0.2) && close(second.get(&7), 0.6),
            "{second:?}"
        );
    }

    #[test]
    fn candidates_match_only_the_exact_descending_lowest_id_first_order() {
        let values = [1.0, 3.0, -0.0, 3.0, 0.0, f32::NEG_INFINITY, 2.0];
        // 3.0 twice (ids 1, 3), then 2.0, 1.0, the two zeros by id.
        let (logits, ids) = ([3.0, 3.0, 2.0, 1.0, 0.0], [1, 3, 6, 0, 2]);
        assert!(candidates_match(&values, &logits, &ids));
        assert!(candidates_match(&values, &[3.0, 3.0, 2.0, 1.0, -0.0], &ids));
        assert!(
            !candidates_match(&values, &logits, &[3, 1, 6, 0, 2]),
            "tie order"
        );
        assert!(
            !candidates_match(&values, &logits, &[1, 3, 6, 0, 4]),
            "zero order"
        );
        assert!(
            !candidates_match(&values, &[3.0, 3.0, 2.0, 1.5, 0.0], &ids),
            "value"
        );
        assert!(!candidates_match(
            &values,
            &[3.0, 2.0, 1.0, 0.0, 0.0],
            &[1, 6, 0, 2, 4]
        ));
        let with_nan = [1.0, f32::NAN, 5.0, f32::NAN];
        assert!(candidates_match(&with_nan, &[f32::NAN, 5.0], &[1, 2]));
        assert!(!candidates_match(&with_nan, &[f32::NAN, 5.0], &[3, 2]));
        assert!(!candidates_match(&with_nan, &[5.0, 1.0], &[2, 0]));
    }

    #[test]
    fn neutral_slot_skips_history_and_preserves_signed_zero_order() {
        let mut logits = [f32::NEG_INFINITY; TOP_K_MAX];
        logits[..2].copy_from_slice(&[-0.0, 0.0]);
        let mut ids = [0; TOP_K_MAX];
        ids[..2].copy_from_slice(&[8, 9]);

        for (presence_penalty, frequency_penalty) in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0)] {
            let sampling = Sampling {
                top_k: 1,
                presence_penalty,
                frequency_penalty,
                ..warm(1.0)
            };
            let mut sampler = SlotSampler::new(sampling, 1);
            sampler.commit(&[10, 8], 0);
            assert_eq!(sampler.rows(&logits, &ids, &[8], &[8], 2, 0), [9]);
            assert_eq!(sampler.counts, Default::default());
        }
    }

    #[test]
    fn two_negative_zero_penalties_can_promote_a_seen_negative_zero() {
        let mut logits = [f32::NEG_INFINITY; TOP_K_MAX];
        logits[..2].copy_from_slice(&[-0.0, 0.0]);
        let mut ids = [0; TOP_K_MAX];
        ids[..2].copy_from_slice(&[8, 9]);
        let sampling = Sampling {
            top_k: 1,
            presence_penalty: -0.0,
            frequency_penalty: -0.0,
            ..warm(1.0)
        };
        let mut sampler = SlotSampler::new(sampling, 1);
        assert_eq!(sampler.rows(&logits, &ids, &[8], &[8], 0, 0), [9]);
        assert_eq!(sampler.rows(&logits, &ids, &[8], &[8], 1, 0), [8]);
        sampler.commit(&[10, 8], 0);
        assert_eq!(sampler.rows(&logits, &ids, &[8], &[10], 2, 0), [8]);
    }

    #[test]
    fn neutral_slot_matches_the_public_callback_on_nonfinite_rows() {
        let sampling = warm(1.0);
        let mut logits = [f32::NEG_INFINITY; TOP_K_MAX];
        let ids = std::array::from_fn::<_, TOP_K_MAX, _>(|i| i as i32);
        let history = [0, 1, 2, 3, 4];
        let mut sampler = SlotSampler::new(sampling, 0);
        sampler.commit(&history, 0);

        for top in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0] {
            logits[..5].copy_from_slice(&[top, -f32::NAN, f32::NAN, f32::INFINITY, 0.0]);
            let calls = std::cell::Cell::new(0);
            let expected = sample(&logits, &ids, 99, &sampling, 6, |id| {
                calls.set(calls.get() + 1);
                u32::from(history.contains(&i64::from(id)))
            });
            if top.is_finite() {
                assert_eq!(calls.get(), TOP_K_MAX);
            } else {
                assert_eq!(calls.get(), 0);
                assert_eq!(expected, 99);
            }
            assert_eq!(sampler.rows(&logits, &ids, &[99], &[7], 5, 0), [expected]);
        }
    }

    #[test]
    fn slot_rows_count_the_reply_and_the_drafts_before_each_row() {
        // Two candidates 9 and 8 with equal logits; a presence penalty large
        // enough that a token already in the reply is never drawn.
        let sampling = Sampling {
            presence_penalty: 100.0,
            seed: 3,
            ..warm(1.0)
        };
        let mut logits = vec![f32::NEG_INFINITY; 3 * TOP_K_MAX];
        let mut ids = vec![0; 3 * TOP_K_MAX];
        for row in 0..3 {
            logits[row * TOP_K_MAX..row * TOP_K_MAX + 2].fill(1.0);
            ids[row * TOP_K_MAX..row * TOP_K_MAX + 2].copy_from_slice(&[8, 9]);
        }
        let mut sampler = SlotSampler::new(sampling, 0);
        // Row 0 was fed 8, so it draws 9; row 1 was fed 8 then 9: both are
        // penalized alike, so either may come; row 2 the same.
        let rows = sampler.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0);
        assert_eq!(rows[0], 9);
        // A prefill step feeds no reply tokens: nothing is penalized, and
        // the draw is the plain one for that position.
        let plain = SlotSampler::new(
            Sampling {
                presence_penalty: 0.0,
                ..sampling
            },
            0,
        );
        let unpenalized = plain.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0);
        assert_eq!(
            sampler.rows(&logits, &ids, &[8, 8, 8], &[], 49, 0),
            unpenalized
        );
        // Tokens before the reply's first index are the prompt: a short last
        // prefill chunk feeds them through a decode step, and they are
        // neither counted for its rows nor committed to the counts.
        let mut after_prompt = SlotSampler::new(sampling, 52);
        assert_eq!(
            after_prompt.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0),
            unpenalized
        );
        after_prompt.commit(&[8, 9, 8], 49);
        assert_eq!(
            after_prompt.rows(&logits, &ids, &[8, 8, 8], &[], 49, 0),
            unpenalized
        );
        // The same tokens one index later: the last one is the reply's first.
        after_prompt.commit(&[8, 9, 8], 50);
        for at in 0..50 {
            assert_eq!(after_prompt.rows(&logits, &ids, &[8], &[], at, 0), [9]);
        }
        // Committed tokens stay counted in later steps.
        sampler.commit(&[9], 0);
        for at in 0..50 {
            assert_eq!(sampler.rows(&logits, &ids, &[8], &[], at, 0), [8]);
        }
    }

    #[test]
    fn adaptive_confidence_helpers_compute_exact_probabilities() {
        // Empty and non-finite top logits yield 0 confidence.
        assert_eq!(top1_softmax_prob(&[]), 0.0);
        assert_eq!(top1_softmax_prob(&[f32::NAN, 0.0]), 0.0);
        assert_eq!(top1_softmax_prob(&[f32::INFINITY, 0.0]), 0.0);
        assert_eq!(top1_softmax_prob(&[f32::NEG_INFINITY, 0.0]), 0.0);
        // Single finite logit -> prob 1.0.
        assert!((top1_softmax_prob(&[4.0, f32::NEG_INFINITY]) - 1.0).abs() < 1e-6);
        // Two equal logits -> prob 0.5.
        assert!((top1_softmax_prob(&[2.5, 2.5, f32::NEG_INFINITY]) - 0.5).abs() < 1e-6);
        // ln(3) vs 0 -> 3 / (3 + 1) = 0.75.
        assert!((top1_softmax_prob(&[3.0_f32.ln(), 0.0, f32::NEG_INFINITY]) - 0.75).abs() < 1e-6);
        // 64 uniform logits -> 1/64.
        assert!((top1_softmax_prob(&[0.0; TOP_K_MAX]) - 1.0 / 64.0).abs() < 1e-6);
        // Proposal::drawn_prob returns q(token), or 0 when absent.
        let p = Proposal {
            position: 5,
            token: 12,
            q: vec![(10, 0.6), (12, 0.25), (14, 0.15)],
        };
        assert!((p.drawn_prob() - 0.25).abs() < 1e-6);
        let missing = Proposal {
            position: 5,
            token: 99,
            q: vec![(10, 1.0)],
        };
        assert_eq!(missing.drawn_prob(), 0.0);
    }

    #[test]
    fn fits_presence_topk_fast_gates_model_card_and_rejects_other_penalties() {
        let model_card_non_thinking = Sampling {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
        };
        assert!(model_card_non_thinking.fits_presence_topk_fast(20));
        assert!(
            Sampling {
                top_k: 1,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        // top_k > 20, greedy, zero/non-finite presence, or active frequency/repetition must fall back.
        assert!(
            !Sampling {
                top_k: 21,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        assert!(!Sampling::GREEDY.fits_presence_topk_fast(20));
        assert!(
            !Sampling {
                presence_penalty: 0.0,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        assert!(
            !Sampling {
                presence_penalty: f32::NAN,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        assert!(
            !Sampling {
                presence_penalty: f32::INFINITY,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        assert!(
            !Sampling {
                frequency_penalty: 0.1,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
        assert!(
            !Sampling {
                repetition_penalty: 1.1,
                ..model_card_non_thinking
            }
            .fits_presence_topk_fast(20)
        );
    }

    #[test]
    fn fork5_root_presence_uses_mapped_reply_ids_and_records_both_adjusted_proposals() {
        let sampling = Sampling {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            presence_penalty: 2.0,
            ..Sampling::GREEDY
        };
        let mut history = SlotSampler::new(sampling, 2);
        history.commit(&[73, 19, 1703, 1703], 0);
        let ids = [1703, 73, 901, 19];
        let mut logits = [3.0, 2.0, 1.0, 0.0];
        history.penalize_root_candidates(&mut logits, &ids, 901);
        assert_eq!(logits, [1.0, 2.0, -1.0, 0.0]);
        let draws = draft_tree_children(&logits, &ids, &sampling, 8, 2);
        assert_eq!(draws.len(), 2);
        for (j, draw) in draws.iter().enumerate() {
            let remaining = |id| j == 0 || id != draws[0].token;
            let mass: f64 = logits
                .iter()
                .zip(ids)
                .filter(|(_, id)| remaining(*id))
                .map(|(l, _)| f64::from(*l).exp())
                .sum();
            for (&l, id) in logits.iter().zip(ids) {
                let p = draw
                    .q
                    .iter()
                    .find(|(i, _)| *i == id)
                    .map_or(0.0, |(_, p)| *p);
                let expected = if remaining(id) {
                    f64::from(l).exp() / mass
                } else {
                    0.0
                };
                assert!((p - expected).abs() < 1e-12);
            }
        }
        assert_eq!(history.committed_count(901), 0);
    }

    #[test]
    fn slot_presence_mask_and_presence_already_applied_avoid_double_penalty() {
        let sampling = Sampling {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 19,
        };
        let mut sampler = SlotSampler::new(sampling, 4);
        assert!(sampler.presence_mask().is_none());
        // Prompt tokens (positions 0..4) must never enter counts or presence_mask.
        sampler.commit(&[10, 20, 30, 40], 0);
        // Commit two reply tokens (positions 4, 5) before enabling the mask to verify backfill.
        sampler.commit(&[500, 64_001], 4);
        sampler.enable_presence_mask(super::super::VOCAB_SIZE);
        let mask = sampler.presence_mask().expect("presence mask enabled");
        assert_eq!(mask.len(), super::super::VOCAB_SIZE.div_ceil(32));
        let bit = |mask: &[u32], id: usize| -> bool { ((mask[id >> 5] >> (id & 31)) & 1) != 0 };
        assert!(!bit(mask, 10));
        assert!(!bit(mask, 40));
        assert!(bit(mask, 500));
        assert!(bit(mask, 64_001));
        // Further reply commits set their bits in O(1); prompt tokens are ignored.
        sampler.commit(&[248_319], 6);
        let mask = sampler.presence_mask().unwrap();
        assert!(bit(mask, 248_319));
        assert!(!bit(mask, 248_318));

        // Build a 3-row verify step with inputs = [100, 200, 300] at position 7 (>= reply_start).
        // Row 0 sees {500, 64_001, 248_319} U {100}.
        // Row 1 sees {500, 64_001, 248_319} U {100, 200}.
        // Row 2 sees {500, 64_001, 248_319} U {100, 200, 300}.
        let inputs = [100_i64, 200, 300];
        let raw_cands: [(i32, f32); 4] = [(100, 4.0), (200, 3.75), (300, 3.5), (400, 2.75)];
        let mut raw_logits = vec![f32::NEG_INFINITY; 3 * TOP_K_MAX];
        let mut raw_ids = vec![0_i32; 3 * TOP_K_MAX];
        let mut pen_logits = vec![f32::NEG_INFINITY; 3 * TOP_K_MAX];
        let mut pen_ids = vec![0_i32; 3 * TOP_K_MAX];
        for r in 0..3 {
            let mut pen_row: Vec<(f32, i32)> = raw_cands
                .iter()
                .map(|&(id, val)| {
                    let seen_in_step = inputs[..=r].contains(&i64::from(id));
                    let seen_in_mask = bit(mask, id as usize);
                    let scored = if seen_in_step || seen_in_mask {
                        val - sampling.presence_penalty
                    } else {
                        val
                    };
                    (scored, id)
                })
                .collect();
            pen_row.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (k, &(id, val)) in raw_cands.iter().enumerate() {
                raw_logits[r * TOP_K_MAX + k] = val;
                raw_ids[r * TOP_K_MAX + k] = id;
            }
            for (k, &(val, id)) in pen_row.iter().enumerate() {
                pen_logits[r * TOP_K_MAX + k] = val;
                pen_ids[r * TOP_K_MAX + k] = id;
            }
        }
        let expected = sampler.rows(&raw_logits, &raw_ids, &[100, 100, 100], &inputs, 7, 0);
        let prepenalized = sampler.rows_with_presence_applied(
            &pen_logits,
            &pen_ids,
            &[pen_ids[0], pen_ids[TOP_K_MAX], pen_ids[2 * TOP_K_MAX]],
            &inputs,
            7,
            0,
            true,
        );
        assert_eq!(
            prepenalized, expected,
            "GPU pre-penalized candidates with presence_already_applied=true must match CPU penalty path bit-for-bit"
        );
        // If presence_already_applied were mistakenly false, token 100 would be double-penalized
        // (4.0 - 1.5 - 1.5 = 1.0 instead of 2.5): confirm with top_k=1 that no double penalty happens!
        let top1 = Sampling {
            top_k: 1,
            presence_penalty: 1.5,
            ..sampling
        };
        let mut s_top1 = SlotSampler::new(top1, 0);
        s_top1.commit(&[10], 0);
        // Raw: token 10 = 4.0 (penalized once -> 2.5), token 11 = 2.0 (unpenalized -> 2.0).
        // With 1x penalty, token 10 (2.5) beats token 11 (2.0).
        // With 2x double penalty, token 10 (1.0) would wrongly lose to token 11 (2.0)!
        let mut p_logits = vec![f32::NEG_INFINITY; TOP_K_MAX];
        let mut p_ids = vec![0_i32; TOP_K_MAX];
        p_logits[..2].copy_from_slice(&[2.5, 2.0]);
        p_ids[..2].copy_from_slice(&[10, 11]);
        assert_eq!(
            s_top1.rows_with_presence_applied(&p_logits, &p_ids, &[10], &[99], 1, 0, true),
            vec![10],
            "presence_already_applied=true must not subtract presence_penalty a second time"
        );
        assert_eq!(
            s_top1.rows_with_presence_applied(&p_logits, &p_ids, &[10], &[99], 1, 0, false),
            vec![11],
            "double-penalizing would wrongly flip 10 -> 11"
        );
    }

    #[test]
    fn draft_tree_children_filters_zero_underflow_weights_in_fallback() {
        let sampling = Sampling {
            temperature: 0.01,
            top_p: 0.1,
            top_k: 20,
            seed: 42,
            ..Sampling::GREEDY
        };
        // Token 10 has logit 100.0; token 11 has logit 0.0 -> (0-100)/0.01 = -10000 -> exp() == 0.0.
        let logits = [100.0f32, 0.0, -50.0];
        let ids = [10i32, 11, 12];
        let props = draft_tree_children(&logits, &ids, &sampling, 5, 2);
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].token, 10);
        for p in &props {
            assert!(
                p.q.iter().all(|&(_, prob)| prob > 0.0 && prob.is_finite()),
                "fallback must never emit zero-weight proposal tokens"
            );
        }
    }
}
