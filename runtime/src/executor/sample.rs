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
    let scored = logits
        .iter()
        .zip(ids)
        .map(|(&logit, &id)| (penalized(logit, id, sampling, &count), id))
        .collect();
    Some(ranked_nucleus(scored, sampling, false))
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

fn ranked_nucleus(
    mut scored: Vec<(f64, i32)>,
    sampling: &Sampling,
    dense: bool,
) -> (Vec<(i32, f64)>, f64) {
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
        if dense && *weight == 0. {
            break;
        }
        mass += weight;
        nucleus += 1;
        if (!dense || sampling.top_p < 1.) && mass >= f64::from(sampling.top_p) * total {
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

/// Dense Hy4 heads are authenticated in vocabulary-ID order. Negative infinity
/// masks a token. Rank the complete penalized vocabulary before top-k, and keep
/// all finite candidates for top-p=1 even if the cumulative sum rounds early.
fn dense_weights(
    row: &[f32],
    sampling: &Sampling,
    count: impl Fn(i32) -> u32,
) -> (Vec<(i32, f64)>, f64) {
    // Fast exact nucleus path for top-p < 1.0 on large vocabularies: any token
    // more than 18*T below the peak has relative weight < 1.53e-8, so when the
    // hot subset already contains >= top_p of the total mass (including the exact
    // tail sum down to 42*T where exp(-42) = 5.7e-19), no cold token can enter
    // the nucleus and we sort only ~50-500 hot entries instead of 120,832.
    let top_k = (sampling.top_k as usize).clamp(1, row.len());
    if row.len() >= 1024 && sampling.top_p < 1.0 && top_k == row.len() {
        let uses_history = sampling.uses_history();
        let temperature = f64::from(sampling.temperature);
        let mut peak = f64::NEG_INFINITY;
        if uses_history {
            for (i, &x) in row.iter().enumerate() {
                if x.is_finite() {
                    let s = penalized(x, i as i32, sampling, &count);
                    if s > peak {
                        peak = s;
                    }
                }
            }
        } else {
            for &x in row {
                if x.is_finite() {
                    let s = f64::from(x);
                    if s > peak {
                        peak = s;
                    }
                }
            }
        }
        if peak.is_finite() && temperature > 0.0 {
            let hot_floor = peak - 18.0 * temperature;
            let tail_floor = peak - 42.0 * temperature;
            let mut hot: Vec<(f64, i32)> = Vec::with_capacity(256);
            let mut tail_sum = 0.0f64;
            if uses_history {
                for (i, &x) in row.iter().enumerate() {
                    if x.is_finite() {
                        let s = penalized(x, i as i32, sampling, &count);
                        if s >= hot_floor {
                            hot.push((s, i as i32));
                        } else if s >= tail_floor {
                            tail_sum += ((s - peak) / temperature).exp();
                        }
                    }
                }
            } else {
                for (i, &x) in row.iter().enumerate() {
                    if x.is_finite() {
                        let s = f64::from(x);
                        if s >= hot_floor {
                            hot.push((s, i as i32));
                        } else if s >= tail_floor {
                            tail_sum += ((s - peak) / temperature).exp();
                        }
                    }
                }
            }
            if !hot.is_empty() && hot.len() < row.len() / 2 {
                let order = |a: &(f64, i32), b: &(f64, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                hot.sort_unstable_by(order);
                let weights: Vec<f64> = hot
                    .iter()
                    .map(|(logit, _)| ((logit - peak) / temperature).exp())
                    .collect();
                let hot_sum: f64 = weights.iter().sum();
                let total = hot_sum + tail_sum;
                let threshold = f64::from(sampling.top_p) * total;
                if hot_sum >= threshold {
                    let (mut nucleus, mut mass) = (0, 0.0);
                    for &w in &weights {
                        if w == 0.0 {
                            break;
                        }
                        mass += w;
                        nucleus += 1;
                        if mass >= threshold {
                            break;
                        }
                    }
                    let kept = hot[..nucleus]
                        .iter()
                        .zip(&weights)
                        .map(|((_, id), &weight)| (*id, weight))
                        .collect();
                    return (kept, mass);
                }
            }
        }
    }
    let scored = row
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .map(|(i, &x)| (penalized(x, i as i32, sampling, &count), i as i32))
        .collect();
    ranked_nucleus(scored, sampling, true)
}

/// Greedy target, plain draw, speculative acceptance/replacement and bonus
/// use the same per-position penalty history and full vocabulary.
pub(crate) fn verify_dense(
    row: &[f32],
    raw_argmax: i32,
    sampling: &Sampling,
    position: u64,
    count: impl Fn(i32) -> u32,
    proposal: Option<&Proposal>,
) -> i32 {
    if sampling.is_greedy() {
        if !sampling.uses_history() {
            return raw_argmax;
        }
        let mut best = (f64::NEG_INFINITY, raw_argmax);
        for (i, &x) in row.iter().enumerate().filter(|(_, x)| x.is_finite()) {
            let score = penalized(x, i as i32, sampling, &count);
            if score > best.0 {
                best = (score, i as i32);
            }
        }
        return best.1;
    }
    let (mut weights, mass) = dense_weights(row, sampling, count);
    let Some(q) = proposal else {
        return pick(
            &weights,
            mass,
            uniform(sampling.seed, position, Stream::Plain),
        );
    };
    let pd = weights
        .iter()
        .find(|w| w.0 == q.token)
        .map_or(0., |w| w.1 / mass);
    let qd =
        q.q.iter()
            .find(|w| w.0 == q.token)
            .expect("draft token in q")
            .1;
    if pd >= qd || uniform(sampling.seed, position, Stream::Accept) * qd < pd {
        return q.token;
    }
    // A full-support q makes repeated linear lookups here quadratic. Proposals
    // may also have support outside a smaller or masked target distribution.
    let mut by_id = vec![0.; row.len()];
    for &(id, prob) in &q.q {
        if let Some(value) = by_id.get_mut(id as usize) {
            *value = prob;
        }
    }
    weights.retain_mut(|(id, weight)| {
        *weight = *weight / mass - by_id[*id as usize];
        *weight > 0. && *id != q.token
    });
    if weights.is_empty() {
        // The represented laws have zero positive residual after rounding.
        return q.token;
    }
    let residual_mass = weights.iter().map(|w| w.1).sum();
    pick(
        &weights,
        residual_mass,
        uniform(sampling.seed, position, Stream::Residual),
    )
}

/// Full-width drafter, with no reply penalties. The returned q is exactly the
/// distribution used to choose the on-device predecessor and for verification.
pub(crate) fn draft_dense(row: &[f32], sampling: &Sampling, position: u64) -> Proposal {
    let (weights, mass) = dense_weights(row, sampling, |_| 0);
    Proposal {
        position,
        token: pick(
            &weights,
            mass,
            uniform(sampling.seed, position, Stream::Draft),
        ),
        q: weights.into_iter().map(|(id, w)| (id, w / mass)).collect(),
    }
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
            assert_eq!(sample(&logits, &ids, 99, &greedy, seed, |_| 5), 99);
            let top1 = Sampling {
                seed,
                top_k: 1,
                ..warm(1.0)
            };
            assert_eq!(sample(&logits, &ids, 99, &top1, seed, |_| 0), 40);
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
                let emitted = sampler.rows(
                    &target_logits,
                    &ids,
                    &[ids[0]],
                    &[50, i64::from(token)],
                    99,
                    0,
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
