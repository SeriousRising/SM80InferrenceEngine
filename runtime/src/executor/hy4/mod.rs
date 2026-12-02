//! Native short-prefix execution for the pinned Hy4 target. All 42 layers replay
//! an unpadded text prefix. Cross-rank state is the four-stream host boundary.
//! This diagnostic streams checkpoint matrix tiles and recomputes the prefix on decode.
mod aten_exp;
mod capture;
#[path = "../../hy4_dfly/mod.rs"]
pub mod dfly;
mod forward;
mod math;
mod rope_cache;
pub use rope_cache::{ROPE_PHASE_CACHE_VERSION, RopePhaseSource};
pub(crate) use rope_cache::{PHASE_PAIRS, RopePhaseCache};
mod ordered;
pub(crate) use ordered::ORDERED_HC_PTX;
mod weights;

use capture::Array;
pub use capture::{Boundary, CaptureTrust, CheckedCapture, MathVersion};
pub use math::{Arithmetic, Backend, TILE_ELEMENTS, WORKSPACE_BYTES};
pub(crate) use ordered::{OrderedDevice, load_ordered_norm};
pub use weights::WeightLayout;

use crate::cuda::Context;
use forward::Layer;
use math::Math;
use std::ops::Range;
use std::path::{Path, PathBuf};
use weights::RankWeights;

pub const LAYERS: usize = 42;
pub const DEFAULT_SPLIT: usize = 22;

/// The resident target keeps every DFly2 reuse layer on rank 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidentSplit(usize);

impl ResidentSplit {
    pub const DEFAULT: Self = Self(DEFAULT_SPLIT);

    pub fn new(layer: usize) -> Result<Self, String> {
        if !matches!(layer, 21..=23) {
            return Err("Hy4 --pp-split must be 21, 22, or 23".into());
        }
        Ok(Self(layer))
    }

    pub fn layer(self) -> usize {
        self.0
    }

    pub fn span(self, rank: usize) -> Range<usize> {
        [0..self.0, self.0..LAYERS][rank].clone()
    }
}

pub const MAX_PREFIX: usize = 128;
const CHECKPOINT_CONTEXT: usize = 1_048_576;
pub const HIDDEN: usize = 3072;
pub const STREAMS: usize = 4;
const STREAM_WIDTH: usize = STREAMS * HIDDEN;
const EXPERTS: usize = 512;
pub const VOCAB: usize = 120832;
pub const EOS: i64 = 120025;
pub(crate) const ORDERED_HEAD_PTX: &[u8] = include_bytes!("ordered_head.ptx");

pub(crate) fn validate_prefix(ids: &[i64]) -> Result<(), String> {
    if ids.is_empty() || ids.len() > MAX_PREFIX {
        return Err(format!(
            "Hy4 short-prefix forward requires 1..={MAX_PREFIX} text tokens"
        ));
    }
    validate_text(ids)
}

fn validate_text(ids: &[i64]) -> Result<(), String> {
    if let Some(id) = ids
        .iter()
        .find(|&&id| !(0..VOCAB as i64).contains(&id) || matches!(id, 120120 | 120124))
    {
        return Err(format!("invalid text token {id} for Hy4 forward"));
    }
    Ok(())
}

pub fn rank_spans(range: Range<usize>, split: usize) -> Result<Vec<(usize, Range<usize>)>, String> {
    if range.is_empty() || range.end > LAYERS || !(1..LAYERS).contains(&split) {
        return Err(format!(
            "invalid Hy4 layer range {range:?} or pipeline split {split}"
        ));
    }
    Ok([
        (0, range.start..range.end.min(split)),
        (1, range.start.max(split)..range.end),
    ]
    .into_iter()
    .filter(|(_, r)| !r.is_empty())
    .collect())
}

pub struct RankLayout {
    pub rank: usize,
    pub device: i32,
    pub weights: WeightLayout,
}

struct Rank {
    weights: RankWeights,
    device: Option<i32>,
}

impl Rank {
    fn context(&self) -> Result<Option<Context>, String> {
        self.device
            .map(Context::new)
            .transpose()
            .map_err(|e| e.to_string())
    }
}

pub struct Hy4Executor {
    ranks: Vec<Rank>,
    backend: Backend,
    cublaslt: Option<PathBuf>,
    rope: Option<RopePhaseCache>,
}

impl Hy4Executor {
    pub fn load(
        layouts: Vec<RankLayout>,
        checkpoint: &Path,
        backend: Backend,
        cublaslt: Option<PathBuf>,
    ) -> Result<Self, String> {
        if layouts.is_empty() {
            return Err("Hy4 needs at least one executing rank".into());
        }
        for pair in layouts.windows(2) {
            if pair[0].rank != 0
                || pair[1].rank != 1
                || pair[0].weights.layers.end != pair[1].weights.layers.start
                || (backend.uses_cuda() && pair[0].device == pair[1].device)
            {
                return Err("Hy4 needs adjacent layer ranges on distinct pipeline ranks".into());
            }
        }
        let mut ranks = Vec::with_capacity(layouts.len());
        for layout in layouts {
            let weights = layout.weights.load(checkpoint)?;
            let device = if backend.uses_cuda() {
                let context = Context::new(layout.device).map_err(|e| e.to_string())?;
                Math::for_backend(backend, Some(&context), cublaslt.as_deref())?;
                Some(layout.device)
            } else {
                None
            };
            ranks.push(Rank { weights, device });
        }
        Ok(Self {
            ranks,
            backend,
            cublaslt,
            rope: None,
        })
    }

    pub fn set_cpu_rope_cache(
        &mut self,
        source: &RopePhaseSource,
        checkpoint: &Path,
    ) -> Result<(), String> {
        if self.backend.uses_cuda() {
            return Err("the diagnostic forward cache requires a CPU backend".into());
        }
        self.rope = Some(RopePhaseCache::open(source, checkpoint)?);
        Ok(())
    }

    fn advance(
        &self,
        state: &mut Boundary,
        trace: bool,
        all_logits: bool,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, String> {
        validate_prefix(&state.ids)?;
        let arithmetic = self.backend.arithmetic();
        if state.arithmetic.is_some_and(|a| a != arithmetic) {
            return Err("Hy4 boundary arithmetic differs from requested backend".into());
        }
        state.arithmetic = Some(arithmetic);
        let mut last_logits = None;
        for rank in &self.ranks {
            let span = &rank.weights.layers;
            if state.next_layer != span.start {
                return Err(format!(
                    "rank starts at layer {}, boundary starts at {}",
                    span.start, state.next_layer
                ));
            }
            if span.start == 0 && state.streams.is_empty() {
                state.streams = rank.weights.embed(&state.ids)?;
            }
            if state.streams.len() != state.ids.len() * STREAM_WIDTH {
                return Err("invalid Hy4 rank handoff size".into());
            }
            // Modules remain loaded until their CUDA context closes. Scope the
            // streaming control's context to this execution to bound repeated replays.
            let context = rank.context()?;
            let math = Math::for_backend(self.backend, context.as_ref(), self.cublaslt.as_deref())?;
            for i in span.clone() {
                if cancel() {
                    return Ok(None);
                }
                Layer {
                    index: i,
                    weights: &rank.weights,
                    math: &math,
                    rope_cache: self.rope.as_ref(),
                }
                .run(state, trace)
                .map_err(|e| format!("Hy4 layer {i}: {e}"))?;
            }
            if span.end == LAYERS {
                if cancel() {
                    return Ok(None);
                }
                let (hidden, logits) =
                    forward::head(&rank.weights, &math, &state.streams, all_logits)?;
                if all_logits {
                    state.outputs.insert(
                        "target.hidden".into(),
                        Array::F32(vec![1, state.ids.len(), HIDDEN], hidden),
                    );
                    state.outputs.insert(
                        "target.logits".into(),
                        Array::F32(vec![1, state.ids.len(), VOCAB], logits),
                    );
                } else {
                    last_logits = Some(logits);
                }
            }
        }
        Ok(last_logits)
    }

    pub fn forward(&self, state: &mut Boundary, trace: bool) -> Result<(), String> {
        validate_prefix(state.tokens())?;
        // A later rank or projection can fail. Keep the caller's resume point
        // and previous captures intact until the complete range has succeeded.
        let mut work = Boundary {
            ids: state.ids.clone(),
            arithmetic: state.arithmetic,
            math_version: state.math_version,
            next_layer: state.next_layer,
            streams: state.streams.clone(),
            outputs: Default::default(),
        };
        self.advance(&mut work, trace, true, &mut || false)?;
        state.streams = work.streams;
        state.arithmetic = work.arithmetic;
        state.next_layer = work.next_layer;
        state.outputs.append(&mut work.outputs);
        Ok(())
    }

    pub fn next_token(
        &self,
        ids: &[i64],
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<i32>, String> {
        if self
            .ranks
            .last()
            .is_none_or(|r| r.weights.layers.end != LAYERS)
        {
            return Err("Hy4 generation requires the complete target and LM head".into());
        }
        let mut state = Boundary::new(ids.to_vec())?;
        let Some(logits) = self.advance(&mut state, false, false, cancel)? else {
            return Ok(None);
        };
        // Keep the lowest vocabulary index in an exact tie, as in torch.argmax.
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        Ok(Some(best as i32))
    }

    /// Project a published normalized hidden row with the one-row vocabulary head
    /// used for a cached terminal read. The preceding hyperconnection retains its
    /// original full-query arithmetic.
    pub fn capture_terminal_logits(&self, state: &mut Boundary) -> Result<(), String> {
        let rank = self.ranks.last().ok_or("missing Hy4 LM-head rank")?;
        if rank.weights.layers.end != LAYERS
            || state.next_layer != LAYERS
            || state.arithmetic != Some(self.backend.arithmetic())
        {
            return Err("terminal logits require a matching final Hy4 boundary and rank".into());
        }
        let (shape, hidden) = state
            .output_f32("target.hidden")
            .ok_or("final Hy4 boundary has no normalized hidden rows")?;
        if shape != [1, state.ids.len(), HIDDEN] || state.ids.is_empty() {
            return Err("invalid terminal Hy4 hidden shape".into());
        }
        let context = rank.context()?;
        let math = Math::for_backend(self.backend, context.as_ref(), self.cublaslt.as_deref())?;
        let logits =
            forward::project_logits(&rank.weights, &math, &hidden[hidden.len() - HIDDEN..])?;
        state.outputs.insert(
            "target.terminal_logits".into(),
            Array::F32(vec![1, 1, VOCAB], logits),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
