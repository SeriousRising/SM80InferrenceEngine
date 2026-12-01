//! One target draw per row. Both native and captured heads use the serving
//! sampler's raw top-64 candidates, penalty history, and absolute RNG streams.
use super::{SLOTS, VOCAB};
use crate::executor::sample::{self, Proposal, Sampling, SlotSampler, TOP_K_MAX};
use std::cmp::Ordering;

pub struct HeadCandidates {
    logits: Vec<f32>,
    ids: Vec<i32>,
}

impl HeadCandidates {
    pub fn from_dense(row: &[f32]) -> Result<Self, String> {
        if row.is_empty()
            || row.len() > VOCAB
            || row.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
        {
            return Err("invalid dense Hy4 head row".into());
        }
        let mut ids: Vec<_> = (0..row.len() as i32).collect();
        let order = |&a: &i32, &b: &i32| {
            row[b as usize]
                .partial_cmp(&row[a as usize])
                .unwrap()
                .then(a.cmp(&b))
        };
        if ids.len() > TOP_K_MAX {
            ids.select_nth_unstable_by(TOP_K_MAX, order);
            ids.truncate(TOP_K_MAX);
        }
        ids.sort_unstable_by(order);
        if !row[ids[0] as usize].is_finite() {
            return Err("all Hy4 vocabulary entries are masked".into());
        }
        let logits = ids.iter().map(|&id| row[id as usize]).collect();
        Ok(Self { logits, ids })
    }

    /// A device top-k must supply the same descending-logit, ascending-ID
    /// ordering as the native target. In particular, exact ties use the lower ID.
    pub fn from_top64(logits: [f32; TOP_K_MAX], ids: [i32; TOP_K_MAX]) -> Result<Self, String> {
        if !logits[0].is_finite() || logits.iter().any(|v| v.is_nan()) {
            return Err("invalid device head logits".into());
        }
        for (i, &id) in ids.iter().enumerate() {
            if !(0..VOCAB as i32).contains(&id)
                || ids[..i].contains(&id)
                || (i > 0
                    && logits[i]
                        .partial_cmp(&logits[i - 1])
                        .unwrap()
                        .then(ids[i - 1].cmp(&id))
                        == Ordering::Greater)
            {
                return Err("invalid device top-64 order or token ID".into());
            }
        }
        Ok(Self {
            logits: logits.into(),
            ids: ids.into(),
        })
    }

    pub fn argmax(&self) -> i32 {
        self.ids[0]
    }

    pub(super) fn propose(&self, sampling: &Sampling, position: u64) -> Proposal {
        sample::draft(&self.logits, &self.ids, sampling, position).unwrap_or_else(|| Proposal {
            position,
            token: self.argmax(),
            q: vec![(self.argmax(), 1.)],
        })
    }

    /// `inputs` are the uncommitted ancestors immediately before this output.
    pub fn sample(&self, sampler: &SlotSampler, position: u64, inputs: &[i32]) -> i32 {
        let start = position
            .checked_sub(inputs.len() as u64)
            .expect("ancestors precede sampled position");
        sample::sample(
            &self.logits,
            &self.ids,
            self.argmax(),
            sampler.sampling(),
            position,
            |id| sampler.count_with_ancestor_prefix(id, start, inputs),
        )
    }
}

pub(super) fn check_sampling(s: &Sampling) -> Result<(), String> {
    if !s.is_greedy()
        && (!s.temperature.is_finite()
            || s.temperature < 0.
            || !(1..=TOP_K_MAX as u32).contains(&s.top_k)
            || !s.top_p.is_finite()
            || !(0. < s.top_p && s.top_p <= 1.)
            || !s.repetition_penalty.is_finite()
            || s.repetition_penalty <= 0.
            || !s.presence_penalty.is_finite()
            || !s.frequency_penalty.is_finite())
    {
        return Err("invalid sampled Hy4 decoding parameters".into());
    }
    Ok(())
}

pub struct DraftBlock {
    pub(super) anchor_position: usize,
    pub(super) anchor: i32,
    pub(super) proposals: [Proposal; SLOTS],
    pub(super) sampling: Sampling,
}

pub struct Verified {
    /// Newly sampled output, excluding the anchor which was already emitted.
    pub emitted: Vec<i32>,
    /// Matching draft tokens. A replacement or an all-accept bonus is excluded.
    pub accepted: usize,
    /// Inputs the target actually consumed. The last emitted token is pending.
    pub committed_inputs: Vec<i64>,
}

impl DraftBlock {
    #[cfg(test)]
    pub(crate) fn test_greedy(anchor_position: usize, anchor: i32, tokens: [i32; SLOTS]) -> Self {
        Self::test_point_mass(anchor_position, anchor, tokens, Sampling::GREEDY)
    }

    #[cfg(test)]
    pub(crate) fn test_point_mass(
        anchor_position: usize,
        anchor: i32,
        tokens: [i32; SLOTS],
        sampling: Sampling,
    ) -> Self {
        Self {
            anchor_position,
            anchor,
            sampling,
            proposals: std::array::from_fn(|i| Proposal {
                position: (anchor_position + i + 1) as u64,
                token: tokens[i],
                q: vec![(tokens[i], 1.)],
            }),
        }
    }

    pub fn proposals(&self) -> &[Proposal; SLOTS] {
        &self.proposals
    }

    pub fn target_inputs(&self) -> [i64; SLOTS + 1] {
        std::array::from_fn(|i| {
            i64::from(if i == 0 {
                self.anchor
            } else {
                self.proposals[i - 1].token
            })
        })
    }

    /// Row zero predicts draft zero after feeding the anchor. Row five predicts
    /// the bonus. Pass fewer rows to truncate to an output or context limit.
    pub fn verify(
        &self,
        rows: &[HeadCandidates],
        sampler: &SlotSampler,
        is_stop: impl Fn(i32) -> bool,
    ) -> Result<Verified, String> {
        if rows.is_empty() || rows.len() > SLOTS + 1 || sampler.sampling() != &self.sampling {
            return Err("invalid DFly verification width or sampling parameters".into());
        }
        let mut accepted = 0;
        let mut emitted = Vec::with_capacity(rows.len());
        let mut ancestors = vec![self.anchor];
        let at = self.anchor_position as u64;
        for (i, row) in rows.iter().enumerate() {
            let draft = self.proposals.get(i);
            let token = sample::verify(
                &row.logits,
                &row.ids,
                row.argmax(),
                &self.sampling,
                at + i as u64 + 1,
                |id| sampler.count_with_ancestor_prefix(id, at, &ancestors),
                draft,
            );
            emitted.push(token);
            let matched = draft.is_some_and(|d| d.token == token);
            accepted += usize::from(matched);
            if !matched || is_stop(token) {
                break;
            }
            ancestors.push(token);
        }
        let committed_inputs = self.target_inputs()[..emitted.len()].to_vec();
        Ok(Verified {
            accepted,
            committed_inputs,
            emitted,
        })
    }
}
