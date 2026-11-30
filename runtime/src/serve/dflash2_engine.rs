//! Target verification and feature ownership for the released seven-token DFlash2 block.
use super::engine::{BatchBackend, BatchPrefillInput, BatchPrefillOutcome, MtpRoundOutcome};
use super::openai::ApiError;
use crate::dflash2::Dflash2;
use crate::executor::generate::dflash2_pipeline::{VerifiedGroup, VerifiedLane};
use crate::executor::generate::{
    BatchedGenerator, BatchedRequest, MtpDraftStop, interleave_dflash2_taps,
};
use crate::executor::mtp::ForcedRows;
use crate::executor::sample::Sampling;
use crate::executor::{Dflash2TapSnapshot, ExecutorError, Layer0Executor};
use sha2::{Digest, Sha256};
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
    target_pipeline: bool,
    device_taps: bool,
    serial_groups: bool,
    audit: bool,
}

enum RankTaps {
    Host(Vec<(usize, Vec<u16>)>),
    Device(Dflash2TapSnapshot),
}

impl RankTaps {
    fn capture(
        device: bool,
        rank: &mut Layer0Executor<'_>,
        rows: usize,
    ) -> Result<Self, ExecutorError> {
        if device {
            rank.snapshot_dflash2_taps(rows).map(Self::Device)
        } else {
            rank.read_dflash2_taps(rows).map(Self::Host)
        }
    }
}

#[derive(Default)]
struct VerifyTiming {
    target: Duration,
    snapshots: Duration,
    append: Duration,
    rank0_event: Duration,
    rank1_event: Duration,
    pipeline_pairs: usize,
    overlapping_event_pairs: usize,
    sync_groups: usize,
    event_overlap_lower_bound: Duration,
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
            target_pipeline: false,
            device_taps: false,
            serial_groups: std::env::var("SM80_DFLASH2_SERIAL_GROUPS").as_deref() == Ok("1"),
            audit: std::env::var("SM80_DFLASH2_AUDIT").as_deref() == Ok("1"),
        })
    }

    pub(super) fn with_target_pipeline(mut self, enabled: bool) -> Self {
        self.target_pipeline = enabled;
        self
    }

    pub(super) fn with_device_taps(mut self, enabled: bool) -> Result<Self, String> {
        if enabled {
            self.model.require_device_handoff()?;
        }
        self.device_taps = enabled;
        Ok(self)
    }

    fn capture(&mut self, rows: usize) -> Result<(RankTaps, RankTaps), ApiError> {
        let device = self.device_taps;
        self.target
            .dflash2_tap_pair(rows, |rank, rows| RankTaps::capture(device, rank, rows))
            .map_err(internal)
    }

    fn absorb(&mut self, layout: &[(BatchedRequest, usize, usize)]) -> Result<(), ApiError> {
        let taps = self.capture(layout.iter().map(|(_, rows, _)| rows).sum())?;
        self.append(taps, layout)
    }

    fn append(
        &mut self,
        taps: (RankTaps, RankTaps),
        layout: &[(BatchedRequest, usize, usize)],
    ) -> Result<(), ApiError> {
        let mut entries = Vec::with_capacity(layout.len());
        for &(request, rows, committed) in layout {
            let (pos0, pos1) = self.target.committed_positions(request).map_err(internal)?;
            if pos0 != pos1 || committed == 0 || committed > rows {
                return Err(internal("inconsistent DFlash2 committed target prefix"));
            }
            entries.push((request, pos0 + 1 - committed as i64, rows, committed));
        }
        match taps {
            (RankTaps::Device(rank0), RankTaps::Device(rank1)) => self
                .model
                .append_device(rank0, rank1, &entries)
                .map_err(internal),
            (RankTaps::Host(mut rank0), RankTaps::Host(rank1)) => {
                rank0.extend(rank1);
                let total = layout.iter().map(|e| e.1).sum();
                let features = interleave_dflash2_taps(rank0, total).map_err(internal)?;
                if self.audit {
                    let mut offset = 0;
                    for &(request, first, physical, committed) in &entries {
                        let end = offset + physical * WIDTH;
                        let bytes: Vec<u8> = features[offset..end]
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect();
                        eprintln!(
                            "DFlash2 tap audit: slot={} first={} physical={} committed={} sha256={}",
                            request.rank0.slot_index(),
                            first,
                            physical,
                            committed,
                            Sha256::digest(bytes)
                                .iter()
                                .map(|b| format!("{b:02x}"))
                                .collect::<String>()
                        );
                        offset = end;
                    }
                }
                let spans = committed_slices(
                    &features,
                    entries
                        .into_iter()
                        .map(|(request, first, rows, committed)| {
                            (request.rank0.slot_index(), first, rows, committed)
                        }),
                );
                self.model.append(&spans).map_err(internal)
            }
            _ => Err(internal("mixed DFlash2 tap storage in one target group")),
        }
    }

    fn verify_serial(
        &mut self,
        verify: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
        timing: &mut VerifyTiming,
    ) -> Result<VerifiedGroup<RankTaps>, ApiError> {
        let start = Instant::now();
        let (outcomes, steps) = self
            .target
            .verify_step_timed(verify, forced)
            .map_err(internal)?;
        timing.target += start.elapsed();
        timing.rank0_event += Duration::from_secs_f64(steps.rank0.gpu_seconds);
        timing.rank1_event += Duration::from_secs_f64(steps.rank1.gpu_seconds);
        timing.sync_groups += 1;
        let start = Instant::now();
        let rows_per_lane = verify[0].2.len() + 1;
        let (rank0, rank1) = self.capture(verify.len() * rows_per_lane)?;
        timing.snapshots += start.elapsed();
        let lanes = verify
            .iter()
            .zip(outcomes)
            .map(|(input, out)| VerifiedLane {
                request: input.0,
                accepted: out.accepted,
                replaced: out.replaced,
            })
            .collect();
        Ok(VerifiedGroup {
            lanes,
            rows_per_lane,
            rank0,
            rank1,
        })
    }

    fn verify_wave(
        &mut self,
        inputs: &[(BatchedRequest, i64, Vec<i32>)],
        forced: &[ForcedRows],
        timing: &mut VerifyTiming,
        lanes: &mut Vec<VerifiedLane>,
    ) -> Result<(), ApiError> {
        let verify: Vec<_> = inputs
            .iter()
            .map(|(slot, t, d)| (*slot, *t, d.as_slice()))
            .collect();
        let devices = self.target.dflash2_devices();
        if self.target_pipeline && devices.0 != devices.1 && inputs.len() >= 2 {
            let start = Instant::now();
            let device = self.device_taps;
            let (groups, pair) = self
                .target
                .verify_dflash2_pair(&verify, forced, |rank, rows| {
                    RankTaps::capture(device, rank, rows)
                })
                .map_err(internal)?;
            timing.target += start.elapsed().saturating_sub(pair.snapshots);
            timing.snapshots += pair.snapshots;
            timing.rank0_event += pair.rank0_event;
            timing.rank1_event += pair.rank1_event;
            timing.pipeline_pairs += 1;
            timing.event_overlap_lower_bound += pair.event_overlap_lower_bound;
            timing.overlapping_event_pairs +=
                usize::from(pair.event_overlap_lower_bound.as_micros() > 0);
            for group in groups {
                self.append_verified(group, timing, lanes)?;
            }
        } else {
            // The diagnostic uses the incumbent verifier at identical group shapes.
            let width = if self.serial_groups || self.target_pipeline {
                inputs.len().div_ceil(2)
            } else {
                inputs.len()
            };
            for (i, group) in verify.chunks(width).enumerate() {
                let subset = if forced.is_empty() {
                    forced
                } else {
                    &forced[i * width..i * width + group.len()]
                };
                let group = self.verify_serial(group, subset, timing)?;
                self.append_verified(group, timing, lanes)?;
            }
        }
        Ok(())
    }

    fn append_verified(
        &mut self,
        group: VerifiedGroup<RankTaps>,
        timing: &mut VerifyTiming,
        lanes: &mut Vec<VerifiedLane>,
    ) -> Result<(), ApiError> {
        let start = Instant::now();
        let layout: Vec<_> = group
            .lanes
            .iter()
            .map(|lane| (lane.request, group.rows_per_lane, 1 + lane.accepted.count))
            .collect();
        self.append((group.rank0, group.rank1), &layout)?;
        timing.append += start.elapsed();
        lanes.extend(group.lanes);
        Ok(())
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

// Rejected rows still occupy their original offsets in the target snapshot.
fn committed_slices(
    features: &[u16],
    entries: impl IntoIterator<Item = (usize, i64, usize, usize)>,
) -> Vec<(usize, i64, &[u16])> {
    let mut offset = 0;
    entries
        .into_iter()
        .map(|(slot, first, rows, committed)| {
            let prefix = &features[offset..offset + committed * WIDTH];
            offset += rows * WIDTH;
            (slot, first, prefix)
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
        if let Err(e) = self.model.reset_request(slot) {
            self.target.release(slot).map_err(internal)?;
            return Err(internal(e));
        }
        Ok(slot)
    }
    fn fork(&mut self, src: Self::Slot) -> Result<Self::Slot, ApiError> {
        let dst = self.target.fork(src).map_err(internal)?;
        if let Err(e) = self.model.fork_request(src, dst) {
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
        let token = self
            .target
            .prefill_chunk_with_multi_readback(s, ids, !self.device_taps)
            .map_err(internal)?;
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
        let next = self
            .target
            .prefill_chunks_with_multi_readback(&chunks, !self.device_taps)
            .map_err(internal)?;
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
        let page = self.target.max_step_tokens().min(64) / (self.verify_tokens + 1);
        if page == 0 {
            return Err(internal("DFlash2 verify block exceeds target row capacity"));
        }
        let wave = if self.target_pipeline || self.serial_groups {
            page * 2
        } else {
            page
        };
        let mut lanes = Vec::with_capacity(inputs.len());
        let mut timing = VerifyTiming::default();
        for (i, batch) in inputs.chunks(wave).enumerate() {
            let forced = if forced.is_empty() {
                forced
            } else {
                &forced[i * wave..i * wave + batch.len()]
            };
            self.verify_wave(batch, forced, &mut timing, &mut lanes)?;
        }
        let mut results = Vec::with_capacity(lanes.len());
        let mut anchors = Vec::new();
        let mut indices = Vec::new();
        for (i, lane) in lanes.into_iter().enumerate() {
            let accepted = lane.accepted;
            if !stop.finishes(i, &accepted.emitted) {
                anchors.push((lane.request, accepted.bonus));
                indices.push(i);
            }
            results.push(MtpRoundOutcome {
                emitted: accepted.emitted,
                accepted: accepted.count,
                replaced: lane.replaced,
                next_drafts: Vec::new(),
            });
        }
        let started = Instant::now();
        for (i, drafts) in indices.into_iter().zip(self.drafts(&anchors)?) {
            results[i].next_drafts = drafts;
        }
        let draft_time = started.elapsed();
        if self.audit {
            for (input, result) in inputs.iter().zip(&results) {
                let (last, _) = self.target.committed_positions(input.0).map_err(internal)?;
                eprintln!(
                    "DFlash2 lane audit: slot={} last={} accepted={} emitted={:?} replaced={:?} next={:?}",
                    input.0.rank0.slot_index(),
                    last,
                    result.accepted,
                    result.emitted,
                    result.replaced,
                    result.next_drafts
                );
            }
        }
        eprintln!(
            "DFlash2 verify: requests={} drafted={} accepted={} target_us={} absorb_us={} draft_us={} next_draft_requests={} next_draft_tokens={} pipeline_pairs={} overlapping_event_pairs={} sync_groups={} event_overlap_lb_us={} rank0_event_us={} rank1_event_us={} snapshot_us={} append_us={}",
            inputs.len(),
            inputs.len() * self.verify_tokens,
            results.iter().map(|r| r.accepted).sum::<usize>(),
            timing.target.as_micros(),
            (timing.snapshots + timing.append).as_micros(),
            draft_time.as_micros(),
            anchors.len(),
            anchors.len() * K,
            timing.pipeline_pairs,
            timing.overlapping_event_pairs,
            timing.sync_groups,
            timing.event_overlap_lower_bound.as_micros(),
            timing.rank0_event.as_micros(),
            timing.rank1_event.as_micros(),
            timing.snapshots.as_micros(),
            timing.append.as_micros(),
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
        let slices = committed_slices(&features, [(4, 6, 8, 1), (2, 13, 8, 3)]);
        assert_eq!(slices[0], (4, 6, &features[..WIDTH]));
        assert_eq!(slices[1], (2, 13, &features[8 * WIDTH..11 * WIDTH]));
        // The same slot number after release and a fresh two-row prefill.
        assert_eq!(
            committed_slices(&features[..2 * WIDTH], [(4, 0, 2, 2)]),
            [(4, 0, &features[..2 * WIDTH])]
        );
    }
}
