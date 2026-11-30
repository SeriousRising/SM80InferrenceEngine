//! Synchronous target verification for the released seven-token DFlash2 block.
use super::engine::{BatchBackend, BatchPrefillInput, BatchPrefillOutcome, MtpRoundOutcome};
use super::openai::ApiError;
use crate::dflash2::Dflash2;
use crate::executor::generate::{BatchedGenerator, BatchedRequest, MtpDraftStop};
use crate::executor::mtp::ForcedRows;
use crate::executor::sample::Sampling;
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) const K: usize = 7;
const WIDTH: usize = crate::executor::HIDDEN_SIZE * 5;

fn internal(e: impl ToString) -> ApiError {
    ApiError::internal(e.to_string())
}

pub(super) struct Backend {
    target: Box<BatchedGenerator<'static, 'static>>,
    model: Dflash2,
    verify_tokens: usize,
}

impl Backend {
    pub(super) fn new(
        mut target: BatchedGenerator<'static, 'static>,
        path: &Path,
        device: i32,
        verify_tokens: usize,
    ) -> Result<Self, String> {
        target.enable_dflash2_taps().map_err(|e| e.to_string())?;
        let model = Dflash2::load(path, device, target.slot_count())?;
        Ok(Self {
            target: Box::new(target),
            model,
            verify_tokens,
        })
    }

    // The committed position comes from the target. Rejected rows still occupy their
    // physical offsets in the flattened tap buffer until the next target step.
    fn absorb(&mut self, layout: &[(BatchedRequest, usize, usize)]) -> Result<(), ApiError> {
        let total = layout.iter().map(|(_, rows, _)| rows).sum();
        let features = self.target.dflash2_features(total).map_err(internal)?;
        let mut entries = Vec::with_capacity(layout.len());
        for &(request, rows, committed) in layout {
            let (last_position, _) = self.target.committed_positions(request).map_err(internal)?;
            entries.push((request.rank0.slot_index(), last_position, rows, committed));
        }
        self.model
            .append(&committed_slices(&features, &entries))
            .map_err(internal)
    }

    fn drafts(&mut self, anchors: &[(BatchedRequest, i32)]) -> Result<Vec<Vec<i32>>, ApiError> {
        if anchors.is_empty() {
            return Ok(Vec::new());
        }
        let requests = anchors
            .iter()
            .map(|&(slot, token)| {
                let (pos, _) = self.target.committed_positions(slot).map_err(internal)?;
                Ok((slot.rank0.slot_index(), pos + 1, i64::from(token)))
            })
            .collect::<Result<Vec<_>, ApiError>>()?;
        let mut drafts = self.model.draft(&requests).map_err(internal)?;
        if drafts.len() != requests.len() || drafts.iter().any(|d| d.len() != K) {
            return Err(internal("unexpected DFlash2 draft block shape"));
        }
        if drafts
            .iter()
            .flatten()
            .any(|&id| !(0..crate::executor::VOCAB_SIZE as i32).contains(&id))
        {
            return Err(internal("DFlash2 returned an invalid target vocabulary ID"));
        }
        for block in &mut drafts {
            block.truncate(self.verify_tokens);
        }
        Ok(drafts)
    }
}

// Each entry holds the bridge slot, last committed token position, physical
// target row count and committed prefix length (anchor included).
fn committed_slices<'a>(
    features: &'a [u16],
    entries: &[(usize, i64, usize, usize)],
) -> Vec<(usize, i64, &'a [u16])> {
    let mut offset = 0;
    entries
        .iter()
        .map(|&(slot, last, rows, committed)| {
            let prefix = &features[offset..offset + committed * WIDTH];
            offset += rows * WIDTH;
            (slot, last + 1 - committed as i64, prefix)
        })
        .collect()
}

impl BatchBackend for Backend {
    type Slot = BatchedRequest;
    fn slots(&self) -> usize {
        self.target.slot_count()
    }
    fn draft_count(&self) -> usize {
        self.verify_tokens
    }
    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        let slot = self.target.admit().map_err(internal)?;
        if let Err(e) = self.model.reset(slot.rank0.slot_index()) {
            self.target.release(slot).map_err(internal)?;
            return Err(internal(e));
        }
        Ok(slot)
    }
    fn fork(&mut self, src: Self::Slot) -> Result<Self::Slot, ApiError> {
        let dst = self.target.fork(src).map_err(internal)?;
        if let Err(e) = self
            .model
            .fork(src.rank0.slot_index(), dst.rank0.slot_index())
        {
            self.target.release(dst).map_err(internal)?;
            return Err(internal(e));
        }
        Ok(dst)
    }
    fn release(&mut self, s: Self::Slot) -> Result<(), ApiError> {
        self.target.release(s).map_err(internal)?;
        self.model.reset(s.rank0.slot_index()).map_err(internal)
    }
    fn set_sampling(
        &mut self,
        s: Self::Slot,
        opts: Sampling,
        start: usize,
    ) -> Result<(), ApiError> {
        self.target.set_sampling(s, opts, start).map_err(internal)
    }
    fn prefill_chunk(&mut self, s: Self::Slot, ids: &[i64]) -> Result<i32, ApiError> {
        let token = self.target.prefill_chunk(s, ids).map_err(internal)?;
        self.absorb(&[(s, ids.len(), ids.len())])?;
        Ok(token)
    }
    fn prefill_chunk_mtp(
        &mut self,
        s: Self::Slot,
        ids: &[i64],
        next: Option<i64>,
        want: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let token = self.prefill_chunk(s, ids)?;
        let drafts = if want && next.is_none() {
            self.drafts(&[(s, token)])?.remove(0)
        } else {
            Vec::new()
        };
        Ok((token, drafts))
    }
    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let chunks: Vec<_> = inputs.iter().map(|i| (i.slot, i.token_ids)).collect();
        let next = self.target.prefill_chunks(&chunks).map_err(internal)?;
        let layout: Vec<_> = chunks
            .iter()
            .map(|&(s, ids)| (s, ids.len(), ids.len()))
            .collect();
        self.absorb(&layout)?;
        let anchors: Vec<_> = inputs
            .iter()
            .zip(&next)
            .filter(|(i, _)| i.want_drafts && i.next_first.is_none())
            .map(|(i, &t)| (i.slot, t))
            .collect();
        let mut blocks = self.drafts(&anchors)?.into_iter();
        Ok(inputs
            .iter()
            .zip(next)
            .map(|(i, next_token)| BatchPrefillOutcome {
                next_token,
                drafts: if i.want_drafts && i.next_first.is_none() {
                    blocks.next().unwrap()
                } else {
                    Vec::new()
                },
            })
            .collect())
    }
    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        let next = BatchBackend::decode_step(self.target.as_mut(), inputs, forced)?;
        self.absorb(&inputs.iter().map(|&(s, _)| (s, 1, 1)).collect::<Vec<_>>())?;
        Ok(next)
    }
    fn mtp_round(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.mtp_round_with_stop(inputs, forced, &MtpDraftStop::default())
    }
    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        if inputs.iter().any(|i| i.2.len() != self.verify_tokens)
            || !(forced.is_empty() || forced.len() == inputs.len())
        {
            return Err(internal("invalid DFlash2 verification batch"));
        }
        let mut results = Vec::new();
        let mut anchors = Vec::new();
        let mut indices = Vec::new();
        let mut target_time = Duration::ZERO;
        let mut absorb_time = Duration::ZERO;
        // Sampled target top-k supports up to 64 flattened rows.
        let page = self.target.max_step_tokens().min(64) / (self.verify_tokens + 1);
        for batch in inputs.chunks(page) {
            let start = results.len();
            let verify: Vec<_> = batch
                .iter()
                .map(|(s, t, d)| (*s, *t, d.as_slice()))
                .collect();
            let forced = if forced.is_empty() {
                forced
            } else {
                &forced[start..start + batch.len()]
            };
            let started = Instant::now();
            let (outcomes, _) = self
                .target
                .verify_step_timed(&verify, forced)
                .map_err(internal)?;
            target_time += started.elapsed();
            let layout: Vec<_> = batch
                .iter()
                .zip(&outcomes)
                .map(|(i, o)| (i.0, i.2.len() + 1, 1 + o.accepted.count))
                .collect();
            let started = Instant::now();
            self.absorb(&layout)?;
            absorb_time += started.elapsed();
            for (input, outcome) in batch.iter().zip(outcomes) {
                let a = outcome.accepted;
                if !stop.finishes(results.len(), &a.emitted) {
                    indices.push(results.len());
                    anchors.push((input.0, a.bonus));
                }
                results.push(MtpRoundOutcome {
                    emitted: a.emitted,
                    accepted: a.count,
                    next_drafts: vec![],
                    replaced: outcome.replaced,
                });
            }
        }
        let started = Instant::now();
        for (i, drafts) in indices.into_iter().zip(self.drafts(&anchors)?) {
            results[i].next_drafts = drafts;
        }
        eprintln!(
            "DFlash2 verify: requests={} drafted={} accepted={} target_us={} absorb_us={} draft_us={} next_draft_requests={} next_draft_tokens={}",
            inputs.len(),
            inputs.len() * self.verify_tokens,
            results.iter().map(|r| r.accepted).sum::<usize>(),
            target_time.as_micros(),
            absorb_time.as_micros(),
            started.elapsed().as_micros(),
            anchors.len(),
            anchors.len() * K
        );
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_suffix_and_reused_slots_keep_independent_features() {
        let features: Vec<_> = (0..16u16)
            .flat_map(|row| std::iter::repeat_n(row, WIDTH))
            .collect();
        // Slot 4 accepts zero drafts after a six-token prefix. Slot 2 accepts
        // two after a thirteen-token prefix. Its rows start after the full
        // eight-row page of slot 4, including the rejected suffix.
        let slices = committed_slices(&features, &[(4, 6, 8, 1), (2, 15, 8, 3)]);
        assert_eq!(slices[0], (4, 6, &features[..WIDTH]));
        assert_eq!(slices[1], (2, 13, &features[8 * WIDTH..11 * WIDTH]));
        // The same slot number after release and a fresh two-row prefill.
        assert_eq!(
            committed_slices(&features[..2 * WIDTH], &[(4, 1, 2, 2)]),
            [(4, 0, &features[..2 * WIDTH])]
        );
    }
}
