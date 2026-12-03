//! Five-layer DFly2 for the pinned Hy4 checkpoint. All six backbone rows
//! share the committed target history. Each of the five heads conditions
//! its hidden correction on the token actually proposed at the prior slot.

use super::math::{Arithmetic, Math};
use super::{Boundary, EOS, HIDDEN, Hy4Executor, LAYERS, MAX_PREFIX, VOCAB};
use crate::cuda::Context;
use crate::executor::sample::{Sampling, SlotSampler};
use std::path::Path;

mod backbone;
#[cfg(test)]
mod full_support_test;
mod pack;
pub(crate) mod proposal_head;
mod resident;
#[cfg(test)]
mod tests;
mod verify;
mod weights;
pub use pack::DflyKernelPack;
pub use resident::{DflyMemoryPlan, EMBEDDING_BYTES, ResidentCapture, ResidentDfly};
pub(crate) use resident::{CORRECTION_GRAPH_NODES, KvProjectionSource};
pub use verify::{DraftBlock, HeadCandidates, Verified, sampling_widths};

pub const SLOTS: usize = 5;
const BLOCK: usize = SLOTS + 1;
pub const TARGET_LAYERS: [usize; SLOTS] = [25, 29, 33, 37, 41];
const MASK_TOKEN: i32 = 120009;
const KV_RANK: usize = 512;
const ROPE: usize = 64;
const MAX_SELECTED: usize = 2048;
const MAX_POSITIONS: usize = 1 << 20;

pub struct DflyModel {
    weights: weights::DraftWeights,
}

impl DflyModel {
    /// Loads the DFly2 execution package with the detached manifest digest.
    /// The authenticated final nonexpert shard also supplies the target's
    /// untied embedding and vocabulary head. Keep it immutable while mapped.
    pub fn load(package: &Path, manifest_sha256: &str, checkpoint: &Path) -> Result<Self, String> {
        Ok(Self {
            weights: weights::DraftWeights::load(package, manifest_sha256, checkpoint)?,
        })
    }

    pub fn load_ranges_verified(
        package: &Path,
        manifest_sha256: &str,
        checkpoint: &Path,
        embed_sha256: &crate::execution_package::Sha256,
        head_sha256: Option<&crate::execution_package::Sha256>,
    ) -> Result<Self, String> {
        Ok(Self {
            weights: weights::DraftWeights::load_ranges_verified(
                package,
                manifest_sha256,
                checkpoint,
                embed_sha256,
                head_sha256,
            )?,
        })
    }

    fn math<'a>(
        &self,
        state: &Boundary,
        device: Option<&'a Context>,
        cublaslt: Option<&Path>,
    ) -> Result<Math<'a>, String> {
        match (state.arithmetic(), device) {
            (Some(Arithmetic::Fp32), None) => Ok(Math::CpuF32),
            (Some(Arithmetic::Bf16), None) => Ok(Math::CpuBf16),
            (Some(Arithmetic::Bf16), Some(ctx)) => Math::new(Some(ctx), cublaslt),
            _ => Err("DFly device and captured arithmetic do not match".into()),
        }
    }

    /// Run the six-row backbone and five autoregressive corrections against a
    /// traced target boundary. A supplied context must be the draft/target-head rank.
    pub fn propose(
        &self,
        state: &Boundary,
        anchor: i32,
        sampling: Sampling,
        device: Option<&Context>,
        cublaslt: Option<&Path>,
    ) -> Result<DraftBlock, String> {
        let math = self.math(state, device, cublaslt)?;
        let run = backbone::Run {
            weights: &self.weights,
            math: &math,
            version: state.math_version(),
        };
        Ok(run.run(state, anchor, sampling, None, false)?.0)
    }

    /// Record intermediate hiddens, predecessor and greedy IDs, corrected
    /// states, confidence and full vocabulary logits under the oracle keys.
    /// Teacher forcing is available only for capture, never for verification.
    pub fn capture(
        &self,
        state: &mut Boundary,
        anchor: Option<i32>,
        teacher: Option<&[i32; SLOTS - 1]>,
        device: Option<&Context>,
        cublaslt: Option<&Path>,
    ) -> Result<(), String> {
        self.capture_proposal(state, anchor, Sampling::GREEDY, teacher, device, cublaslt)
            .map(|_| ())
    }

    pub fn capture_proposal(
        &self,
        state: &mut Boundary,
        anchor: Option<i32>,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        device: Option<&Context>,
        cublaslt: Option<&Path>,
    ) -> Result<DraftBlock, String> {
        let math = self.math(state, device, cublaslt)?;
        let anchor = match anchor {
            Some(id) => id,
            None => HeadCandidates::from_dense(last_logits(state)?)?.argmax(),
        };
        let run = backbone::Run {
            weights: &self.weights,
            math: &math,
            version: state.math_version(),
        };
        let (block, trace) = run.run(state, anchor, sampling, teacher, true)?;
        backbone::verify_trace(&trace)?;
        state.outputs.extend(trace);
        Ok(block)
    }
}

fn logits(state: &Boundary) -> Result<&[f32], String> {
    let n = state.tokens().len();
    state
        .output_f32("target.logits")
        .filter(|(s, v)| *s == [1, n, VOCAB] && v.len() == n * VOCAB)
        .map(|(_, v)| v)
        .ok_or_else(|| "missing complete Hy4 target logits".into())
}

fn last_logits(state: &Boundary) -> Result<&[f32], String> {
    logits(state)?
        .rchunks_exact(VOCAB)
        .next()
        .ok_or_else(|| "empty target prefix".into())
}

/// Short-prefix diagnostic. Replay is the target executor's actual state
/// representation: a rejection rebuilds the exact retained prefix on both ranks.
pub struct ReplaySession {
    prefix: Boundary,
    anchor: i32,
    sampler: SlotSampler,
}

impl ReplaySession {
    pub fn start(target: &Hy4Executor, prompt: &[i64], sampling: Sampling) -> Result<Self, String> {
        verify::check_sampling(&sampling)?;
        let mut prefix = Boundary::new(prompt.to_vec())?;
        target.forward(&mut prefix, true)?;
        let n = prompt.len() as u64;
        let sampler = SlotSampler::new(sampling, n);
        let anchor = HeadCandidates::from_dense(last_logits(&prefix)?)?.sample(&sampler, n, &[]);
        Ok(Self {
            prefix,
            anchor,
            sampler,
        })
    }

    /// The target has processed `prefix`; `anchor` has been emitted and is pending.
    pub fn prefix(&self) -> &Boundary {
        &self.prefix
    }
    pub fn anchor(&self) -> i32 {
        self.anchor
    }

    /// `None` means cancelled, EOS already pending, or zero output budget.
    /// Target, sparse history, penalties and pending token change together on success.
    pub fn round(
        &mut self,
        model: &DflyModel,
        target: &Hy4Executor,
        remaining: usize,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Verified>, String> {
        if remaining == 0 || i64::from(self.anchor) == EOS || cancel() {
            return Ok(None);
        }
        let at = self.prefix.tokens().len();
        let capacity = MAX_PREFIX
            .checked_sub(at)
            .filter(|&n| n > 0)
            .ok_or("Hy4 replay context exhausted")?;
        let rank = target
            .ranks
            .last()
            .filter(|r| r.weights.layers.end == LAYERS)
            .ok_or("missing Hy4 head rank")?;
        let block = {
            let ctx = rank.context()?;
            let math = Math::for_backend(target.backend, ctx.as_ref(), target.cublaslt.as_deref())?;
            let run = backbone::Run {
                weights: &model.weights,
                math: &math,
                version: self.prefix.math_version(),
            };
            run.run(
                &self.prefix,
                self.anchor,
                *self.sampler.sampling(),
                None,
                false,
            )?
            .0
        };
        let inputs = block.target_inputs();
        // A terminal or visual placeholder can be verified from its predecessor,
        // but the text target cannot consume the placeholder as a speculative input.
        let feedable = inputs
            .iter()
            .skip(1)
            .position(|&id| matches!(id, EOS | 120120 | 120124))
            .map_or(BLOCK, |offset| offset + 1);
        let n = feedable.min(capacity).min(remaining);
        let replay = |inputs: &[i64],
                      cancel: &mut dyn FnMut() -> bool|
         -> Result<Option<Boundary>, String> {
            let mut ids = self.prefix.tokens().to_vec();
            ids.extend_from_slice(inputs);
            let mut trial = Boundary::with_math(ids, self.prefix.math_version())?;
            target.advance(&mut trial, true, true, cancel)?;
            Ok(trial.output_f32("target.logits").is_some().then_some(trial))
        };
        let Some(mut trial) = replay(&inputs[..n], cancel)? else {
            return Ok(None);
        };
        let rows = logits(&trial)?[at * VOCAB..]
            .as_chunks::<VOCAB>()
            .0
            .iter()
            .map(|row| HeadCandidates::from_dense(row))
            .collect::<Result<Vec<_>, _>>()?;
        let result = block.verify(&rows, &self.sampler, |id| i64::from(id) == EOS)?;
        if result.committed_inputs.len() != n {
            let Some(retained) = replay(&result.committed_inputs, cancel)? else {
                return Ok(None);
            };
            trial = retained;
        }
        if cancel() {
            return Ok(None);
        }
        self.sampler.commit(&result.committed_inputs, at as u64);
        self.prefix = trial;
        self.anchor = *result.emitted.last().unwrap();
        Ok(Some(result))
    }
}
