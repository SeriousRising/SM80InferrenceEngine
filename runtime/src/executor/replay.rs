//! Native replay of a range capture, the gate for PP rank 0's layers 0-23.
//!
//! A light capture (SM80_CAPTURE_FULL_LAYERS) records only boundary arrays for most layers, so
//! the replay never reads layer state. It replays the captured request from position 0 instead,
//! with `tools/compare_range.py`'s schedule: the prefill in chunks of at most 5 tokens (each fully
//! accepted), then each decode step, committing the accepted count implied by the next step's
//! first position. Every chunk is one executor step with two requests:
//!
//! - chained: the executor embeds the token ids (or takes vLLM's layer-0 input when the package
//!   has no embedding) and every later layer consumes the previous layer's native outputs;
//! - isolated: every layer takes vLLM's own captured input and pending block/injection
//!   ([`super::DecodeRequest::layer_inputs`]), so a layer's error is its own.
//!
//! Each (layer, mode) is gated over the whole replay against `ENVELOPE_SCALE` (1.5) times the envelope that
//! `tools/compare_range.py --envelope-output` measured for the NumPy reference under the same
//! schedule, with the usual BF16-ulp, router-exception and p99 (>= 1,000 values) rules. QSA layers
//! captured in full add reference-gated selection ties and the gated attention/K/V rows. The
//! chained last layer is compared with `rank_output` only when it is also the capture's last layer.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use serde_json::Value;

use crate::cuda::Context;
use crate::execution_package::{ExecutionPackage, Tolerance};
use crate::host_tensors::MappedFile;

use super::capture::{
    CaptureComparison, CaptureReport, CaptureRequest, compare_request, layer_prefix,
    native_exceptions, text_positions,
};
use super::compare::{Envelope, bf16_ulp, verdict};
use super::dump::{DumpCollector, DumpContext, DumpContextMeta};
use super::e1::{PhaseTiming, benchmark_report, bf16_to_f32, f32_to_bf16};
use super::npz::NpzFile;
use super::{
    CONV_HISTORY_ELEMENTS, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE,
    InitialState, LAST_LAYER, Layer0Executor, LayerInput, LayerState, MAX_TOKENS,
    RECURRENT_STATE_ELEMENTS, VOCAB_SIZE,
};

/// The array prefix of the first captured layer (`layer24_` on PP rank 1, "" on rank 0).
fn captures_first_prefix(capture: &NpzFile) -> String {
    let mut layers: Vec<u32> = capture
        .arrays
        .keys()
        .filter_map(|name| {
            name.strip_prefix("layer")
                .and_then(|rest| rest.split_once('_'))
                .and_then(|(digits, suffix)| {
                    (suffix == "input_positions").then(|| digits.parse().ok())?
                })
        })
        .collect();
    layers.sort_unstable();
    layers
        .first()
        .map(|layer| layer_prefix(*layer))
        .unwrap_or_default()
}

pub const ENVELOPE_FORMAT: &str = "sm80-replay-envelope/v1";
const WIDTH: usize = HC_STREAMS * HIDDEN_SIZE;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ReplayMode {
    Chained,
    Isolated,
}

impl ReplayMode {
    fn name(self) -> &'static str {
        match self {
            Self::Chained => "chained",
            Self::Isolated => "isolated",
        }
    }
}

/// Per-(layer, mode) envelopes measured by `tools/compare_range.py --envelope-output`.
#[derive(Clone, Debug, Default)]
pub struct ReplayEnvelope {
    pub layers: BTreeMap<(u32, ReplayMode), BTreeMap<String, Envelope>>,
    /// Reference exact cutoff-tie blocks by layer, mode and token position.
    pub selection_ties: BTreeMap<(u32, ReplayMode), BTreeMap<i64, BTreeSet<usize>>>,
    /// Number of replay chunks; absent in envelopes written before this validation was added.
    pub chunk_count: Option<usize>,
    /// First real chained router or QSA-selection mismatch as (chunk, layer, token within chunk).
    pub chained_reference_cut: Option<(usize, u32, usize)>,
    pub rank_output: Option<Envelope>,
    /// Reference chained envelopes pooled over chunk prefixes: (chunk, layer) -> outputs.
    /// The native chained gate is sticky-skipped after its first exception, so it is gated
    /// against the prefix it was actually measured on, not the full-run pool.
    pub chained_prefix: BTreeMap<(usize, u32), BTreeMap<String, Envelope>>,
    pub chained_prefix_rank_output: BTreeMap<usize, Envelope>,
    /// Reference chained-head mismatch sampled rows as (chunk, sampled row): the native
    /// chained head is exempt on exactly these rows, for exactly the recorded kind
    /// (reference drift, not a native error).
    pub chained_head_mismatches: BTreeMap<(usize, usize), HeadMismatchKind>,
}

/// Which head check the reference itself failed on a chained sampled row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeadMismatchKind {
    Argmax,
    Topk,
}

impl ReplayEnvelope {
    /// The prefix table for a measured chained comparison: `Ok(None)` only when the
    /// envelope carries no prefix tables at all (full-run gating); a missing key in a
    /// prefix-carrying envelope is an error, never a silent full-run fallback.
    pub fn chained_prefix_for(
        &self,
        chunk: usize,
        layer: u32,
    ) -> Result<Option<&BTreeMap<String, Envelope>>, ExecutorError> {
        if self.chained_prefix.is_empty() {
            return Ok(None);
        }
        self.chained_prefix
            .get(&(chunk, layer))
            .map(Some)
            .ok_or_else(|| {
                ExecutorError::Npz(format!(
                    "replay envelope: no chained prefix for chunk {chunk} layer {layer}"
                ))
            })
    }

    pub fn chained_prefix_rank_for(&self, chunk: usize) -> Result<Option<Envelope>, ExecutorError> {
        if self.chained_prefix_rank_output.is_empty() {
            return Ok(None);
        }
        self.chained_prefix_rank_output
            .get(&chunk)
            .copied()
            .map(Some)
            .ok_or_else(|| {
                ExecutorError::Npz(format!(
                    "replay envelope: no chained rank-output prefix for chunk {chunk}"
                ))
            })
    }

    pub fn parse(text: &str) -> Result<Self, ExecutorError> {
        let invalid = |message: &str| ExecutorError::Npz(format!("replay envelope: {message}"));
        let root: Value =
            serde_json::from_str(text).map_err(|error| invalid(&error.to_string()))?;
        if root["format"] != ENVELOPE_FORMAT {
            return Err(invalid("unknown format"));
        }
        if root["status"] != "PASS" {
            return Err(invalid("the NumPy reference run did not pass"));
        }
        let envelope = |value: &Value| -> Result<Envelope, ExecutorError> {
            match (value["p99"].as_f64(), value["max"].as_f64()) {
                (Some(p99), Some(max)) if p99 >= 0.0 && max >= 0.0 => Ok(Envelope { p99, max }),
                _ => Err(invalid("every output needs finite p99 and max")),
            }
        };
        let mut result = Self::default();
        let layers = root["envelope"]
            .as_object()
            .ok_or_else(|| invalid("missing envelope"))?;
        for (layer, modes) in layers {
            let layer: u32 = layer
                .parse()
                .map_err(|_| invalid("layer keys are integers"))?;
            for (mode, outputs) in modes.as_object().ok_or_else(|| invalid("modes"))? {
                let mode = match mode.as_str() {
                    "chained" => ReplayMode::Chained,
                    "isolated" => ReplayMode::Isolated,
                    _ => return Err(invalid("modes are chained or isolated")),
                };
                let table = outputs
                    .as_object()
                    .ok_or_else(|| invalid("outputs"))?
                    .iter()
                    .map(|(name, value)| Ok((name.clone(), envelope(value)?)))
                    .collect::<Result<_, ExecutorError>>()?;
                result.layers.insert((layer, mode), table);
            }
        }
        if !root["qsa_selection_ties"].is_null() {
            let ties = root["qsa_selection_ties"]
                .as_object()
                .ok_or_else(|| invalid("qsa_selection_ties must be an object"))?;
            for (layer, modes) in ties {
                let layer: u32 = layer
                    .parse()
                    .map_err(|_| invalid("tie layer keys are integers"))?;
                for (mode, entries) in modes.as_object().ok_or_else(|| invalid("tie modes"))? {
                    let mode = match mode.as_str() {
                        "chained" => ReplayMode::Chained,
                        "isolated" => ReplayMode::Isolated,
                        _ => return Err(invalid("tie modes are chained or isolated")),
                    };
                    let entries = entries
                        .as_array()
                        .ok_or_else(|| invalid("tie entries must be arrays"))?;
                    let by_position = result.selection_ties.entry((layer, mode)).or_default();
                    for entry in entries {
                        let position = entry["position"]
                            .as_i64()
                            .ok_or_else(|| invalid("tie positions must be integers"))?;
                        let blocks = entry["blocks"]
                            .as_array()
                            .ok_or_else(|| invalid("tie blocks must be arrays"))?
                            .iter()
                            .map(|block| {
                                block
                                    .as_u64()
                                    .and_then(|block| usize::try_from(block).ok())
                                    .ok_or_else(|| {
                                        invalid("tie blocks must be nonnegative integers")
                                    })
                            })
                            .collect::<Result<BTreeSet<_>, _>>()?;
                        if by_position.insert(position, blocks).is_some() {
                            return Err(invalid("duplicate tie position"));
                        }
                    }
                }
            }
        }
        if !root["chunk_count"].is_null() {
            result.chunk_count = Some(
                usize::try_from(
                    root["chunk_count"]
                        .as_u64()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| invalid("chunk_count must be a positive integer"))?,
                )
                .map_err(|_| invalid("chunk_count does not fit this host"))?,
            );
        }
        if !root["chained_reference_cut"].is_null() {
            let cut = root["chained_reference_cut"]
                .as_object()
                .ok_or_else(|| invalid("chained_reference_cut must be an object"))?;
            let integer = |name: &str| {
                cut[name].as_u64().ok_or_else(|| {
                    invalid("cut chunk, layer and token must be nonnegative integers")
                })
            };
            let parsed = (
                usize::try_from(integer("chunk")?)
                    .map_err(|_| invalid("cut chunk does not fit this host"))?,
                u32::try_from(integer("layer")?).map_err(|_| invalid("cut layer exceeds u32"))?,
                usize::try_from(integer("token")?)
                    .map_err(|_| invalid("cut token does not fit this host"))?,
            );
            let declared_layers = root["layers"]
                .as_array()
                .ok_or_else(|| invalid("a cut needs the envelope's layers"))?
                .iter()
                .map(|layer| {
                    layer
                        .as_u64()
                        .and_then(|layer| u32::try_from(layer).ok())
                        .ok_or_else(|| invalid("layers must be nonnegative integers"))
                })
                .collect::<Result<BTreeSet<_>, _>>()?;
            if !declared_layers.contains(&parsed.1) {
                return Err(invalid("cut layer is outside the envelope's layers"));
            }
            if parsed.2 >= MAX_TOKENS {
                return Err(invalid("cut token is outside a replay chunk"));
            }
            if result.chunk_count.is_some_and(|count| parsed.0 >= count) {
                return Err(invalid("cut chunk is outside the envelope's chunk count"));
            }
            result.chained_reference_cut = Some(parsed);
        }
        if !root["rank_output"].is_null() {
            result.rank_output = Some(envelope(&root["rank_output"])?);
        }
        if !root["chained_prefix"].is_null() {
            let prefixes = root["chained_prefix"]
                .as_object()
                .ok_or_else(|| invalid("chained_prefix must be an object"))?;
            for (chunk, layers) in prefixes {
                let chunk: usize = chunk
                    .parse()
                    .map_err(|_| invalid("prefix chunk keys are integers"))?;
                if result.chunk_count.is_some_and(|count| chunk >= count) {
                    return Err(invalid(
                        "prefix chunk is outside the envelope's chunk count",
                    ));
                }
                for (layer, outputs) in
                    layers.as_object().ok_or_else(|| invalid("prefix layers"))?
                {
                    let layer: u32 = layer
                        .parse()
                        .map_err(|_| invalid("prefix layer keys are integers"))?;
                    let table = outputs
                        .as_object()
                        .ok_or_else(|| invalid("prefix outputs"))?
                        .iter()
                        .map(|(name, value)| Ok((name.clone(), envelope(value)?)))
                        .collect::<Result<_, ExecutorError>>()?;
                    result.chained_prefix.insert((chunk, layer), table);
                }
            }
        }
        if !root["chained_prefix_rank_output"].is_null() {
            for (chunk, value) in root["chained_prefix_rank_output"]
                .as_object()
                .ok_or_else(|| invalid("chained_prefix_rank_output must be an object"))?
            {
                let chunk: usize = chunk
                    .parse()
                    .map_err(|_| invalid("prefix rank chunk keys are integers"))?;
                if result.chunk_count.is_some_and(|count| chunk >= count) {
                    return Err(invalid(
                        "prefix rank chunk is outside the envelope's chunk count",
                    ));
                }
                result
                    .chained_prefix_rank_output
                    .insert(chunk, envelope(value)?);
            }
        }
        if !root["chained_head_mismatches"].is_null() {
            for entry in root["chained_head_mismatches"]
                .as_array()
                .ok_or_else(|| invalid("chained_head_mismatches must be an array"))?
            {
                let field = |name: &str| {
                    entry[name]
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            invalid("head mismatch chunk/row must be nonnegative integers")
                        })
                };
                let (chunk, row) = (field("chunk")?, field("row")?);
                if result.chunk_count.is_some_and(|count| chunk >= count) {
                    return Err(invalid(
                        "head mismatch chunk is outside the envelope's chunk count",
                    ));
                }
                let kind = match entry["kind"].as_str() {
                    Some("argmax") => HeadMismatchKind::Argmax,
                    Some("topk") => HeadMismatchKind::Topk,
                    _ => return Err(invalid("head mismatch kind must be argmax or topk")),
                };
                if result
                    .chained_head_mismatches
                    .insert((chunk, row), kind)
                    .is_some()
                {
                    return Err(invalid("duplicate head mismatch row"));
                }
            }
        }
        Ok(result)
    }

    pub fn read(path: &Path) -> Result<Self, ExecutorError> {
        let text = std::fs::read_to_string(path).map_err(|source| ExecutorError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&text)
    }
}

/// One executor step of the replay.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Chunk {
    /// Index into the step list.
    step: usize,
    /// Token indices within the step.
    tokens: Vec<usize>,
    positions: Vec<i64>,
    /// Speculative tokens accepted after this chunk (commit argument).
    accepted: usize,
}

/// Capture steps in replay order: the prefill, then decode steps by index.
/// Map step token index -> captured sampled-logits row, where determinable
/// (mirrors tools/compare_range.py `sampled_rows`).
fn sampled_rows(capture: &NpzFile, step_tokens: usize, tokens: &[usize]) -> BTreeMap<usize, usize> {
    let Some(topk) = capture.arrays.get("logits_topk_ids") else {
        return BTreeMap::new();
    };
    let rows = topk.shape.first().copied().unwrap_or(0);
    if rows == step_tokens {
        tokens.iter().map(|&token| (token, token)).collect()
    } else if rows == 1 && step_tokens > 0 && tokens.contains(&(step_tokens - 1)) {
        BTreeMap::from([(step_tokens - 1, 0)])
    } else {
        BTreeMap::new()
    }
}

/// Native final head vs the capture for one chunk (both modes); returns
/// (argmax/top-k mismatches outside near ties, tie exceptions).
/// Whether a top-k set difference is only boundary ambiguity at rank k: every id in the
/// symmetric difference sits within one BF16 step of its own side's k-th value (native
/// logits for native-only ids, captured `logits_topk_values` for captured-only ids).
/// BF16 logits make exact/one-step ties at rank 32 routine, and the capture's
/// argpartition tie order is arbitrary, so the raw set comparison must not gate.
/// Mirrors tools/compare_range.py `topk_boundary_exempt`.
/// An argmax disagreement is a tie only when the native pick is one of the captured
/// top-k ids within one BF16 step of the captured top value. Without captured values
/// there is no tie evidence (a native-side gap must not excuse itself).
/// Mirrors tools/compare_range.py `argmax_tie_excused`.
/// Per-sampled-row head verdict.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HeadRowVerdict {
    Matched,
    /// Excused disagreement: argmax tie evidence, a rank-k boundary difference, or the
    /// recorded reference mismatch kind for this row.
    Tie,
    Mismatched,
}

/// The reference exemption skips only the recorded kind's check: an argmax-kind row
/// still gates its top-k set and vice versa.
fn head_row_verdict(
    argmax_mismatch: bool,
    argmax_tie: bool,
    topk_mismatch: bool,
    boundary_exempt: bool,
    reference_kind: Option<HeadMismatchKind>,
) -> HeadRowVerdict {
    let argmax_fails =
        argmax_mismatch && !argmax_tie && reference_kind != Some(HeadMismatchKind::Argmax);
    let topk_fails = topk_mismatch && reference_kind != Some(HeadMismatchKind::Topk);
    if argmax_fails || topk_fails {
        HeadRowVerdict::Mismatched
    } else if argmax_mismatch || topk_mismatch || boundary_exempt {
        HeadRowVerdict::Tie
    } else {
        HeadRowVerdict::Matched
    }
}

fn argmax_tie_excused(native_argmax: i32, captured_ids: &[i64], captured_values: &[f32]) -> bool {
    let Some(&top) = captured_values.first() else {
        return false;
    };
    captured_ids
        .iter()
        .zip(captured_values)
        .any(|(&id, &value)| {
            id == i64::from(native_argmax) && f64::from((value - top).abs()) <= bf16_ulp(top)
        })
}

fn topk_boundary_exempt(logits: &[f32], wanted_ids: &[i64], wanted_values: &[f32]) -> bool {
    let k = wanted_ids.len();
    if k == 0 || wanted_values.len() != k || logits.len() < k {
        return false;
    }
    let norm = |x: f32| if x == 0.0 { 0.0 } else { x };
    let mut ranked: Vec<f32> = logits.to_vec();
    ranked.sort_by(|a, b| norm(*b).total_cmp(&norm(*a)));
    let ours_cutoff = ranked[k - 1];
    let captured_cutoff = wanted_values[k - 1];
    let mut indices: Vec<i64> = (0..logits.len() as i64).collect();
    indices.sort_by(|&a, &b| {
        norm(logits[b as usize])
            .total_cmp(&norm(logits[a as usize]))
            .then(a.cmp(&b))
    });
    let ours: std::collections::BTreeSet<i64> = indices[..k].iter().copied().collect();
    let wanted: std::collections::BTreeSet<i64> = wanted_ids.iter().copied().collect();
    // Anchored on both cutoffs, so a bogus wanted set cannot self-validate.
    let at_boundary = |value: f32| {
        [ours_cutoff, captured_cutoff]
            .iter()
            .all(|&cutoff| f64::from((value - cutoff).abs()) <= bf16_ulp(cutoff))
    };
    ours.difference(&wanted)
        .all(|&id| at_boundary(logits[id as usize]))
        && wanted.difference(&ours).all(|&id| {
            wanted_ids
                .iter()
                .position(|&wanted| wanted == id)
                .is_some_and(|at| at_boundary(wanted_values[at]))
        })
}

#[allow(clippy::too_many_arguments)]
fn compare_head(
    capture: &NpzFile,
    native: &super::StepOutput,
    tokens: &[usize],
    step_tokens: usize,
    chunk_index: usize,
    chained_exception: Option<(usize, u32, usize)>,
    reference_head_rows: &BTreeMap<(usize, usize), HeadMismatchKind>,
    sample_tolerance: Tolerance,
    logits_tolerance: Option<Tolerance>,
    comparisons: &mut BTreeMap<ReplayMode, CaptureComparison>,
    mut dump: Option<(&mut DumpCollector, usize, &str)>,
) -> Result<(usize, usize), ExecutorError> {
    let widen = |values: &[u16]| values.iter().copied().map(bf16_to_f32).collect::<Vec<_>>();
    let captured_sample = capture
        .arrays
        .get("final_sample")
        .map(|a| a.f32())
        .transpose()?;
    let captured_logits_last = capture
        .arrays
        .get("logits_last")
        .map(|a| a.f32())
        .transpose()?;
    let captured_argmax = capture
        .arrays
        .get("logits_argmax")
        .map(|a| a.i64())
        .transpose()?;
    let captured_topk = capture
        .arrays
        .get("logits_topk_ids")
        .map(|a| a.i64())
        .transpose()?;
    let captured_topk_values = capture
        .arrays
        .get("logits_topk_values")
        .map(|a| a.f32())
        .transpose()?;
    let topk = capture
        .arrays
        .get("logits_topk_ids")
        .and_then(|a| a.shape.get(1))
        .copied()
        .unwrap_or(0);
    let rows = sampled_rows(capture, step_tokens, tokens);
    let (mut mismatches, mut ties) = (0usize, 0usize);
    for (index, mode) in [ReplayMode::Chained, ReplayMode::Isolated]
        .into_iter()
        .enumerate()
    {
        // Same sticky rule as the layer loop (and compare_range.py): the chained head is
        // measured unless an exception already cut this chunk at or below the last layer.
        if mode == ReplayMode::Chained
            && chained_exception
                .is_some_and(|(chunk, layer, _)| chunk_index > chunk || LAST_LAYER > layer)
        {
            continue;
        }
        let actual = &native.head[index];
        let comparison = comparisons.get_mut(&mode).expect("every mode");
        if let Some(expected) = &captured_sample {
            let actual_values = widen(&actual.sample_bf16);
            for (local, &token) in tokens.iter().enumerate() {
                comparison.record_token(
                    "final_sample",
                    &actual_values[local * HIDDEN_SIZE..(local + 1) * HIDDEN_SIZE],
                    None,
                    &expected[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE],
                    sample_tolerance,
                    [false, false],
                );
                if let Some((collector, chunk, step)) = &mut dump {
                    let meta = DumpContextMeta {
                        chunk: Some(*chunk),
                        step: (*step).to_owned(),
                        mode: mode.name().to_owned(),
                        layer: LAST_LAYER,
                    };
                    collector.record_row(
                        (&meta, "final_sample"),
                        token,
                        None,
                        &actual_values[local * HIDDEN_SIZE..(local + 1) * HIDDEN_SIZE],
                        None,
                        &expected[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE],
                        comparison.limit("final_sample"),
                    );
                }
            }
        }
        let actual_logits = widen(&actual.logits_bf16);
        if let (Some(expected_last), Some(&last_token)) = (&captured_logits_last, rows.keys().max())
        {
            let local = tokens
                .iter()
                .position(|&t| t == last_token)
                .expect("mapped token");
            if let Some(tolerance) = logits_tolerance {
                comparison.record_token(
                    "logits",
                    &actual_logits[local * VOCAB_SIZE..(local + 1) * VOCAB_SIZE],
                    None,
                    expected_last,
                    tolerance,
                    [false, false],
                );
                if let Some((collector, chunk, step)) = &mut dump {
                    let meta = DumpContextMeta {
                        chunk: Some(*chunk),
                        step: (*step).to_owned(),
                        mode: mode.name().to_owned(),
                        layer: LAST_LAYER,
                    };
                    collector.record_row(
                        (&meta, "logits"),
                        last_token,
                        None,
                        &actual_logits[local * VOCAB_SIZE..(local + 1) * VOCAB_SIZE],
                        None,
                        expected_last,
                        comparison.limit("logits"),
                    );
                }
            }
        }
        for (&token, &row) in &rows {
            let local = tokens
                .iter()
                .position(|&t| t == token)
                .expect("mapped token");
            let logits = &actual_logits[local * VOCAB_SIZE..(local + 1) * VOCAB_SIZE];
            // Reference chained-head mismatch rows exempt only their recorded kind in
            // chained mode: the reference itself disagrees with vLLM there (drift).
            let reference_kind = (mode == ReplayMode::Chained)
                .then(|| reference_head_rows.get(&(chunk_index, row)).copied())
                .flatten();
            let near_tie = match (&captured_topk, &captured_topk_values) {
                (Some(ids), Some(values)) => argmax_tie_excused(
                    actual.argmax[local],
                    &ids[row * topk..(row + 1) * topk],
                    &values[row * topk..(row + 1) * topk],
                ),
                _ => false,
            };
            let argmax_mismatch = captured_argmax
                .as_ref()
                .is_some_and(|expected_ids| expected_ids[row] != i64::from(actual.argmax[local]));
            // Top-k set differences at the rank-k BF16 boundary are tie-order noise, not
            // errors; without captured values the set check is not decidable and skipped.
            let (topk_mismatch, boundary_exempt) = match (&captured_topk, &captured_topk_values) {
                (Some(expected_topk), Some(expected_values)) => {
                    let wanted_ids = &expected_topk[row * topk..(row + 1) * topk];
                    let wanted_values = &expected_values[row * topk..(row + 1) * topk];
                    let mut indices: Vec<i64> = (0..logits.len() as i64).collect();
                    let norm = |x: f32| if x == 0.0 { 0.0 } else { x };
                    indices.sort_by(|&a, &b| {
                        norm(logits[b as usize])
                            .total_cmp(&norm(logits[a as usize]))
                            .then(a.cmp(&b))
                    });
                    let ours: std::collections::BTreeSet<i64> =
                        indices[..topk].iter().copied().collect();
                    let differ = ours != wanted_ids.iter().copied().collect();
                    let exempt = differ && topk_boundary_exempt(logits, wanted_ids, wanted_values);
                    (differ && !exempt, exempt)
                }
                _ => (false, false),
            };
            match head_row_verdict(
                argmax_mismatch,
                near_tie,
                topk_mismatch,
                boundary_exempt,
                reference_kind,
            ) {
                HeadRowVerdict::Matched => {}
                HeadRowVerdict::Tie => ties += 1,
                HeadRowVerdict::Mismatched => mismatches += 1,
            }
        }
    }
    Ok((mismatches, ties))
}

fn step_names(directory: &Path) -> Result<Vec<String>, ExecutorError> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(|source| ExecutorError::Io {
        path: directory.to_owned(),
        source,
    })? {
        let path = entry
            .map_err(|source| ExecutorError::Io {
                path: directory.to_owned(),
                source,
            })?
            .path();
        if path.extension().is_some_and(|extension| extension == "npz")
            && let Some(stem) = path.file_stem().and_then(|stem| stem.to_str())
            && let Some((kind, index)) = stem.rsplit_once('_')
            && let (Some(kind), Ok(index)) = (
                match kind {
                    "prefill" => Some(0),
                    "decode" => Some(1),
                    _ => None,
                },
                index.parse::<u64>(),
            )
        {
            names.push(((kind, index), stem.to_owned()));
        }
    }
    names.sort();
    if names.first().is_none_or(|((kind, _), _)| *kind != 0) {
        return Err(ExecutorError::Npz(
            "the replay needs the request's prefill step first".to_owned(),
        ));
    }
    Ok(names.into_iter().map(|(_, name)| name).collect())
}

/// The replay schedule of single-request steps whose `positions[s]` are the layer-0 positions.
pub(super) fn schedule(
    names: &[String],
    positions: &[Vec<i64>],
) -> Result<Vec<Chunk>, ExecutorError> {
    let invalid = |message: String| ExecutorError::Npz(message);
    let mut chunks = Vec::new();
    for (step, (name, step_positions)) in names.iter().zip(positions).enumerate() {
        if step_positions.is_empty() || step_positions.windows(2).any(|pair| pair[1] != pair[0] + 1)
        {
            return Err(invalid(format!("{name}: positions are not consecutive")));
        }
        if name.starts_with("prefill") {
            for start in (0..step_positions.len()).step_by(MAX_TOKENS) {
                let tokens: Vec<_> =
                    (start..(start + MAX_TOKENS).min(step_positions.len())).collect();
                chunks.push(Chunk {
                    step,
                    positions: tokens.iter().map(|&token| step_positions[token]).collect(),
                    accepted: tokens.len() - 1,
                    tokens,
                });
            }
            continue;
        }
        if step_positions.len() > MAX_TOKENS {
            return Err(invalid(format!(
                "{name}: more than {MAX_TOKENS} decode tokens"
            )));
        }
        let accepted = match positions.get(step + 1) {
            Some(next) => {
                let accepted = next[0] - step_positions[0] - 1;
                if !(0..step_positions.len() as i64).contains(&accepted) {
                    return Err(invalid(format!(
                        "{name}: the next step starts at {}, outside this step",
                        next[0]
                    )));
                }
                accepted as usize
            }
            None => step_positions.len() - 1,
        };
        chunks.push(Chunk {
            step,
            tokens: (0..step_positions.len()).collect(),
            positions: step_positions.clone(),
            accepted,
        });
    }
    let mut committed = -1;
    for chunk in &chunks {
        if chunk.positions[0] != committed + 1 {
            return Err(invalid(format!(
                "{} starts at {}, but the replay committed through {committed}",
                names[chunk.step], chunk.positions[0]
            )));
        }
        committed = chunk.positions[chunk.accepted];
    }
    Ok(chunks)
}

fn single_request(capture: &NpzFile, name: &str) -> Result<(), ExecutorError> {
    // query_start_loc may be padded with repeated final offsets.
    let query = capture.get("query_start_loc")?.integers()?;
    if query.first() != Some(&0) || query.windows(2).filter(|pair| pair[1] != pair[0]).count() != 1
    {
        return Err(ExecutorError::Npz(format!(
            "{name}: the replay supports single-request captures"
        )));
    }
    Ok(())
}

fn token_ids(capture: &NpzFile) -> Result<Vec<i64>, ExecutorError> {
    match capture.arrays.get("input_ids") {
        Some(ids) => ids.integers(),
        // Captures from before input_ids record the PLE layer's ids (Unit R).
        None => capture.get("layer01_ple_input_ids")?.integers(),
    }
}

fn capture_last_layer(capture: &NpzFile) -> Result<u32, ExecutorError> {
    let mut last = 0;
    for name in capture.arrays.keys() {
        let Some((digits, suffix)) = name
            .strip_prefix("layer")
            .and_then(|name| name.split_once('_'))
        else {
            continue;
        };
        if suffix != "input_streams" || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let layer = digits
            .parse::<u32>()
            .map_err(|_| ExecutorError::Npz(format!("invalid layer input array name {name}")))?;
        last = last.max(layer);
    }
    Ok(last)
}

fn bf16_rows(
    capture: &NpzFile,
    name: &str,
    width: usize,
    tokens: &[usize],
) -> Result<Vec<u16>, ExecutorError> {
    let values = capture.get(name)?.f32()?;
    let mut rows = Vec::with_capacity(tokens.len() * width);
    for &token in tokens {
        let row = values
            .get(token * width..(token + 1) * width)
            .ok_or_else(|| ExecutorError::Npz(format!("{name} is shorter than the step")))?;
        rows.extend(row.iter().copied().map(f32_to_bf16));
    }
    Ok(rows)
}

pub struct ReplayOptions<'a> {
    pub envelope: Option<&'a ReplayEnvelope>,
    pub benchmark_steps: usize,
}

pub fn run_capture_replay(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    replay: &ReplayOptions<'_>,
    options: &ExecutorOptions,
) -> Result<CaptureReport, ExecutorError> {
    let mut timing = PhaseTiming::default();
    let package_path = package_path.as_ref();
    let started = Instant::now();
    let mapped = MappedFile::open(package_path).map_err(|source| ExecutorError::Io {
        path: package_path.to_owned(),
        source,
    })?;
    timing.package_read_seconds = started.elapsed().as_secs_f64();
    let options = ExecutorOptions {
        layer_inputs: true,
        ..options.clone()
    };
    let (options, host_seconds) = super::open_host_tensors(mapped.bytes(), &options)?;
    timing.host_table_seconds = host_seconds;
    let (executor, load_timing) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(mapped.bytes())?,
        kernels_dir,
        &options,
    )?;
    timing.load = load_timing;
    println!("device_footprint {}", executor.footprint());
    replay_with_executor(executor, capture_dir.as_ref(), replay, timing)
}

pub(super) fn replay_with_executor(
    mut executor: Layer0Executor<'_>,
    capture_dir: &Path,
    replay: &ReplayOptions<'_>,
    mut timing: PhaseTiming,
) -> Result<CaptureReport, ExecutorError> {
    let names = step_names(capture_dir)?;
    let captures = names
        .iter()
        .map(|name| NpzFile::read(capture_dir.join(format!("{name}.npz"))))
        .collect::<Result<Vec<_>, _>>()?;
    for (capture, name) in captures.iter().zip(&names) {
        single_request(capture, name)?;
    }
    let positions = captures
        .iter()
        .map(|capture| {
            text_positions(capture, "").or_else(|_| {
                let prefix = captures_first_prefix(capture);
                text_positions(capture, &prefix)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let chunks = schedule(&names, &positions)?;
    let mut dump = executor
        .dump_worst()
        .map(|(_, top)| DumpCollector::new(top));
    let layers = executor.layers().to_vec();
    let kinds: Vec<bool> = executor.layer_kinds().collect();
    let prefixes: Vec<String> = layers.iter().map(|&layer| layer_prefix(layer)).collect();
    let first_prefix = prefixes[0].clone();
    if let Some(envelope) = replay.envelope {
        if envelope
            .chunk_count
            .is_some_and(|count| count != chunks.len())
        {
            return Err(ExecutorError::Npz(format!(
                "replay envelope chunk count does not match the capture schedule ({})",
                chunks.len()
            )));
        }
        if let Some((chunk, layer, token)) = envelope.chained_reference_cut
            && (!layers.contains(&layer)
                || chunks
                    .get(chunk)
                    .is_none_or(|chunk| token >= chunk.tokens.len()))
        {
            return Err(ExecutorError::Npz(
                "replay envelope cut is outside the executed layers or capture schedule".to_owned(),
            ));
        }
    }
    let eos = executor.ple_host().map_or(0, |(_, host)| host.hash.eos());
    let fresh = InitialState {
        layers: kinds
            .iter()
            .map(|&qsa| {
                if qsa {
                    LayerState::default()
                } else {
                    LayerState {
                        conv_history_bf16: vec![0; CONV_HISTORY_ELEMENTS],
                        recurrent_f32: vec![0.0; RECURRENT_STATE_ELEMENTS],
                        qsa: None,
                    }
                }
            })
            .collect(),
        position: -1,
        ngram_context: vec![eos; 2],
        ple_conv_bf16: Vec::new(),
    };
    let chained = executor.acquire()?;
    let isolated = executor.acquire()?;
    for request in [chained, isolated] {
        executor.initialize(request, &fresh)?;
    }
    let mut comparisons: BTreeMap<(ReplayMode, usize), CaptureComparison> = BTreeMap::new();
    for mode in [ReplayMode::Chained, ReplayMode::Isolated] {
        for (position, &layer) in layers.iter().enumerate() {
            comparisons.insert(
                (mode, position),
                CaptureComparison::measured(
                    layer,
                    kinds[position],
                    replay
                        .envelope
                        .and_then(|envelope| envelope.layers.get(&(layer, mode)).cloned())
                        .unwrap_or_default(),
                ),
            );
        }
    }
    let rank_envelope = replay.envelope.and_then(|envelope| envelope.rank_output);
    let mut rank_output = CaptureComparison::measured(
        *layers.last().expect("a nonempty range"),
        false,
        rank_envelope
            .map(|envelope| BTreeMap::from([("rank_output".to_owned(), envelope)]))
            .unwrap_or_default(),
    );
    // Final head comparisons (docs/rank1.md): one per mode, envelope from layer 47.
    let head_active = executor.has_final_head() && layers.last() == Some(&LAST_LAYER);
    let mut head_comparisons: BTreeMap<ReplayMode, CaptureComparison> =
        [ReplayMode::Chained, ReplayMode::Isolated]
            .into_iter()
            .map(|mode| {
                (
                    mode,
                    CaptureComparison::measured(
                        LAST_LAYER,
                        false,
                        replay
                            .envelope
                            .and_then(|envelope| envelope.layers.get(&(LAST_LAYER, mode)).cloned())
                            .unwrap_or_default(),
                    ),
                )
            })
            .collect();
    let reference_head_rows: BTreeMap<(usize, usize), HeadMismatchKind> = replay
        .envelope
        .map(|envelope| envelope.chained_head_mismatches.clone())
        .unwrap_or_default();
    let (mut head_argmax_mismatches, mut head_argmax_ties) = (0usize, 0usize);
    let logits_tolerance = executor.tolerance("logits");
    let mut embedding_mismatches = 0;
    let tolerance = executor.tolerance("layer_output").ok_or_else(|| {
        ExecutorError::InvalidPackage("missing layer_output tolerance".to_owned())
    })?;
    // Last chunk each chained comparison was measured on (prefix-envelope selection).
    let mut chained_last_chunk: Vec<Option<usize>> = vec![None; layers.len()];
    let mut head_last_chunk: Option<usize> = None;
    let mut rank_last_chunk: Option<usize> = None;
    let mut last_decodes = Vec::new();
    let mut first_native_exception: Option<(usize, u32, usize)> = None;
    let reference_cut = replay
        .envelope
        .and_then(|envelope| envelope.chained_reference_cut);
    let mut reference_announced = false;
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        let capture = &captures[chunk.step];
        let ids: Vec<i64> = {
            // Rank-1 captures may not record token ids (nothing on that rank consumes them).
            let all = match token_ids(capture) {
                Ok(ids) => ids,
                Err(_error) if layers[0] > 0 => vec![0; positions[chunk.step].len()],
                Err(error) => return Err(error),
            };
            chunk.tokens.iter().map(|&token| all[token]).collect()
        };
        let layer0_inputs = bf16_rows(
            capture,
            &format!("{first_prefix}input_streams"),
            WIDTH,
            &chunk.tokens,
        )?;
        let embedded = executor.embed(&ids);
        if executor.has_embedding() && embedded.is_none() {
            return Err(ExecutorError::InvalidBatch(format!(
                "embedding lookup failed for replay token ids {ids:?}"
            )));
        }
        if let Some(streams) = &embedded {
            embedding_mismatches += streams
                .iter()
                .zip(&layer0_inputs)
                .filter(|(native, captured)| native != captured)
                .count();
        }
        let mut layer_inputs = Vec::with_capacity(layers.len() - 1);
        for prefix in &prefixes[1..] {
            layer_inputs.push(LayerInput {
                streams_bf16: bf16_rows(
                    capture,
                    &format!("{prefix}input_streams"),
                    WIDTH,
                    &chunk.tokens,
                )?,
                block_bf16: bf16_rows(
                    capture,
                    &format!("{prefix}input_pending_block"),
                    HIDDEN_SIZE,
                    &chunk.tokens,
                )?,
                injection_bf16: bf16_rows(
                    capture,
                    &format!("{prefix}input_pending_injection"),
                    HC_STREAMS,
                    &chunk.tokens,
                )?,
            });
        }
        let decodes = [
            DecodeRequest {
                request: chained,
                // Empty streams: the executor embeds the ids itself.
                tokens_bf16: if embedded.is_some() {
                    Vec::new()
                } else {
                    layer0_inputs.clone()
                },
                token_ids: ids.clone(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            },
            DecodeRequest {
                request: isolated,
                tokens_bf16: layer0_inputs,
                token_ids: ids,
                entry_pending: None,
                layer_inputs,
                mtp_glue: None,
                device_inputs: false,
            },
        ];
        let (native, step_timing) = executor.step_timed(&decodes)?;
        timing.step = step_timing;
        let compared = Instant::now();
        let native_exceptions = prefixes
            .iter()
            .enumerate()
            .map(|(position, prefix)| {
                let request =
                    CaptureRequest::boundary(chunk.tokens.clone(), chunk.positions[0] - 1);
                let native = &native.layers[position].requests[0];
                let captured = capture.get(&format!("{prefix}router_indices"))?.i32()?;
                let ids: Vec<i32> = chunk
                    .tokens
                    .iter()
                    .flat_map(|&flat| captured[flat * 10..(flat + 1) * 10].to_vec())
                    .collect();
                let logits =
                    executor.router_logits_for_mismatches(layers[position], native, &ids, 10)?;
                Ok::<Vec<Vec<bool>>, ExecutorError>(vec![native_exceptions(
                    capture,
                    prefix,
                    &request,
                    native,
                    &logits,
                    replay.envelope.and_then(|envelope| {
                        envelope
                            .selection_ties
                            .get(&(layers[position], ReplayMode::Chained))
                    }),
                )?])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let current_native_exception = first_native_exception.or_else(|| {
            layers.iter().enumerate().find_map(|(position, layer)| {
                native_exceptions[position][0]
                    .iter()
                    .position(|flag| *flag)
                    .map(|token| (chunk_index, *layer, token))
            })
        });
        if first_native_exception.is_none()
            && let Some((chunk, layer, token)) = current_native_exception
        {
            println!(
                "chained: skipped (upstream tie at chunk {chunk} layer {layer} token {token})"
            );
        }
        let active_reference = reference_cut.filter(|(chunk, _, _)| *chunk <= chunk_index);
        if let Some((chunk, layer, token)) = active_reference
            && !reference_announced
        {
            println!(
                "chained: skipped (reference mismatch at chunk {chunk} layer {layer} token {token})"
            );
            reference_announced = true;
        }
        let current_exception = [current_native_exception, active_reference]
            .into_iter()
            .flatten()
            .min_by_key(|(chunk, layer, _)| (*chunk, *layer));
        for (index, mode) in [ReplayMode::Chained, ReplayMode::Isolated]
            .into_iter()
            .enumerate()
        {
            for (position, prefix) in prefixes.iter().enumerate() {
                if mode == ReplayMode::Chained
                    && current_exception.is_some_and(|(chunk, layer, _)| {
                        chunk_index > chunk || layers[position] > layer
                    })
                {
                    continue;
                }
                if mode == ReplayMode::Chained {
                    chained_last_chunk[position] = Some(chunk_index);
                }
                let request =
                    CaptureRequest::boundary(chunk.tokens.clone(), chunk.positions[0] - 1);
                let mut context = dump.as_mut().map(|collector| DumpContext {
                    collector,
                    chunk: Some(chunk_index),
                    step: names[chunk.step].clone(),
                    mode: mode.name().to_owned(),
                    layer: layers[position],
                });
                compare_request(
                    &executor,
                    capture,
                    prefix,
                    &request,
                    &native.layers[position].requests[index],
                    None,
                    replay.envelope.and_then(|envelope| {
                        envelope.selection_ties.get(&(layers[position], mode))
                    }),
                    comparisons.get_mut(&(mode, position)).expect("every layer"),
                    false,
                    context.as_mut(),
                )?;
            }
        }
        if current_exception.is_none()
            && layers.last() == Some(&capture_last_layer(capture)?)
            && let Some(captured) = capture.arrays.get("rank_output")
        {
            rank_last_chunk = Some(chunk_index);
            let captured = captured.f32()?;
            let last = &native.layers[layers.len() - 1].requests[0];
            for (snapshot, &token) in last.snapshots.iter().zip(&chunk.tokens) {
                let widen =
                    |values: &[u16]| values.iter().copied().map(bf16_to_f32).collect::<Vec<_>>();
                let combined = crate::reference::combine(
                    &widen(&snapshot.streams_bf16),
                    Some(&widen(&snapshot.pending_block_bf16)),
                    Some(&widen(&snapshot.pending_injection_bf16)),
                    HC_STREAMS,
                );
                // vLLM's combine writes BF16.
                let combined: Vec<f32> = combined
                    .into_iter()
                    .map(|value| bf16_to_f32(f32_to_bf16(value)))
                    .collect();
                for (index, &value) in combined.iter().enumerate() {
                    rank_output.record(
                        "rank_output",
                        value,
                        None,
                        captured[token * WIDTH + index],
                        tolerance,
                    );
                }
                if let Some(collector) = &mut dump {
                    let meta = DumpContextMeta {
                        chunk: Some(chunk_index),
                        step: names[chunk.step].clone(),
                        mode: ReplayMode::Chained.name().to_owned(),
                        layer: *layers.last().expect("a nonempty range"),
                    };
                    collector.record_row(
                        (&meta, "rank_output"),
                        token,
                        None,
                        &combined,
                        None,
                        &captured[token * WIDTH..(token + 1) * WIDTH],
                        rank_output.limit("rank_output"),
                    );
                }
            }
        }
        if head_active && !native.head.is_empty() {
            if !current_exception
                .is_some_and(|(chunk, layer, _)| chunk_index > chunk || LAST_LAYER > layer)
            {
                head_last_chunk = Some(chunk_index);
            }
            let (mismatches, ties) = compare_head(
                capture,
                &native,
                &chunk.tokens,
                positions[chunk.step].len(),
                chunk_index,
                current_exception,
                &reference_head_rows,
                tolerance,
                logits_tolerance,
                &mut head_comparisons,
                dump.as_mut()
                    .map(|collector| (collector, chunk_index, names[chunk.step].as_str())),
            )?;
            head_argmax_mismatches += mismatches;
            head_argmax_ties += ties;
        }
        first_native_exception = current_native_exception;
        timing.comparison_seconds += compared.elapsed().as_secs_f64();
        for decode in &decodes {
            executor.commit(decode.request, chunk.accepted)?;
        }
        last_decodes = vec![decodes[0].clone()];
    }

    // Gate chained comparisons against the reference envelope of the chunk prefix they
    // were measured on (sticky skip makes the full-run pool unlike-for-like). Envelopes
    // without prefix tables keep the full-run envelope.
    if let Some(envelope) = replay.envelope {
        for (position, &layer) in layers.iter().enumerate() {
            if let Some(chunk) = chained_last_chunk[position]
                && let Some(table) = envelope.chained_prefix_for(chunk, layer)?
                && let Some(comparison) = comparisons.get_mut(&(ReplayMode::Chained, position))
            {
                comparison.set_envelope(table.clone());
            }
        }
        if let Some(chunk) = head_last_chunk
            && let Some(table) = envelope.chained_prefix_for(chunk, LAST_LAYER)?
            && let Some(comparison) = head_comparisons.get_mut(&ReplayMode::Chained)
        {
            comparison.set_envelope(table.clone());
        }
        if let Some(chunk) = rank_last_chunk
            && let Some(prefix) = envelope.chained_prefix_rank_for(chunk)?
        {
            rank_output.set_envelope(BTreeMap::from([("rank_output".to_owned(), prefix)]));
        }
    }
    let mut passed = embedding_mismatches == 0;
    println!(
        "replay chunks={} positions={}..={} layers={}..={}",
        chunks.len(),
        chunks[0].positions[0],
        chunks
            .last()
            .map_or(0, |chunk| *chunk.positions.last().unwrap()),
        layers[0],
        layers[layers.len() - 1],
    );
    for ((mode, position), comparison) in &comparisons {
        println!("layer {} {}", layers[*position], mode.name());
        comparison.print();
        passed &= comparison.passed();
    }
    if executor.has_embedding() {
        println!(
            "native embedding mismatches={embedding_mismatches} {}",
            verdict(embedding_mismatches == 0)
        );
    }
    if head_active {
        for (mode, comparison) in &head_comparisons {
            if comparison.has_outputs() {
                println!("final head {}", mode.name());
                comparison.print();
                passed &= comparison.passed();
            }
        }
        println!(
            "final head argmax mismatches={head_argmax_mismatches} tie_exceptions={head_argmax_ties} {}",
            verdict(head_argmax_mismatches == 0)
        );
        passed &= head_argmax_mismatches == 0;
    }
    if rank_output.has_outputs() {
        println!("rank_output (chained layer {} combined)", rank_output.layer);
        rank_output.print();
        passed &= rank_output.passed();
    } else {
        println!("rank_output not captured");
    }
    println!("capture-replay {}", verdict(passed));
    if let (Some(collector), Some((directory, _))) = (&dump, executor.dump_worst()) {
        let path = collector.write(directory)?;
        println!(
            "dump-worst {} entries={} router={}",
            path.display(),
            collector.entry_count(),
            collector.router_count()
        );
    }

    let mut benchmark = None;
    if replay.benchmark_steps > 0 {
        executor.release(isolated)?;
        let tokens = last_decodes[0].token_count();
        let mut steps = Vec::with_capacity(replay.benchmark_steps);
        for _ in 0..replay.benchmark_steps {
            // Commits do not wait for the device; a timed step must start on an idle stream.
            executor.stream.synchronize()?;
            steps.push(executor.bench_step(&last_decodes)?);
            executor.commit(chained, tokens - 1)?;
        }
        benchmark = Some(benchmark_report(steps));
    }
    Ok(CaptureReport {
        passed,
        timing,
        benchmark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(decodes: usize) -> Vec<String> {
        std::iter::once("prefill_000000".to_owned())
            .chain((0..decodes).map(|index| format!("decode_{index:06}")))
            .collect()
    }

    #[test]
    fn schedule_chunks_the_prefill_and_commits_what_the_next_step_implies() {
        let positions = vec![
            (0..12).collect::<Vec<i64>>(),
            (12..17).collect(),
            (14..19).collect(),
            (19..24).collect(),
        ];
        let chunks = schedule(&names(3), &positions).unwrap();
        let summary: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                (
                    chunk.step,
                    chunk.positions[0],
                    chunk.tokens.len(),
                    chunk.accepted,
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (0, 0, 5, 4),
                (0, 5, 5, 4),
                (0, 10, 2, 1),
                (1, 12, 5, 1),
                (2, 14, 5, 4),
                (3, 19, 5, 4),
            ]
        );
        // A gap or an overlap beyond the step is an error, not a silent resync.
        let mut gap = positions.clone();
        gap[2] = (20..25).collect();
        assert!(schedule(&names(3), &gap).is_err());
        let mut late = positions;
        late[1] = (13..18).collect();
        assert!(schedule(&names(3), &late).is_err());
    }

    #[test]
    fn schedule_continues_across_prefill_files() {
        let names = vec![
            "prefill_000000".to_owned(),
            "prefill_000001".to_owned(),
            "decode_000000".to_owned(),
        ];
        let positions = vec![
            (0..5).collect::<Vec<i64>>(),
            (5..9).collect(),
            (9..14).collect(),
        ];
        let chunks = schedule(&names, &positions).unwrap();
        let summary: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                (
                    chunk.step,
                    chunk.positions[0],
                    chunk.tokens.len(),
                    chunk.accepted,
                )
            })
            .collect();
        assert_eq!(summary, [(0, 0, 5, 4), (1, 5, 4, 3), (2, 9, 5, 4)]);
    }

    #[test]
    fn envelope_files_parse_per_layer_and_mode() {
        let text = r#"{"format": "sm80-replay-envelope/v1", "status": "PASS", "layers": [0, 5, 11],
            "chunk_count": 14,
            "envelope": {"5": {"chained": {"streams": {"p99": 0.001, "max": 0.01, "n": 5}},
                               "isolated": {"streams": {"p99": 0.0005, "max": 0.004}}}},
            "qsa_selection_ties": {"5": {"chained": [{"position": 2048, "blocks": [1, 3]}]}},
            "chained_reference_cut": {"chunk": 6, "layer": 11, "token": 3},
            "rank_output": {"p99": 0.002, "max": 0.03}}"#;
        let envelope = ReplayEnvelope::parse(text).unwrap();
        assert_eq!(
            envelope.layers[&(5, ReplayMode::Chained)]["streams"].max,
            0.01
        );
        assert_eq!(
            envelope.layers[&(5, ReplayMode::Isolated)]["streams"].p99,
            0.0005
        );
        assert_eq!(
            envelope.selection_ties[&(5, ReplayMode::Chained)][&2048],
            BTreeSet::from([1, 3])
        );
        assert_eq!(envelope.chunk_count, Some(14));
        assert_eq!(envelope.chained_reference_cut, Some((6, 11, 3)));
        assert_eq!(envelope.rank_output.unwrap().max, 0.03);
        assert!(ReplayEnvelope::parse(&text.replace("v1", "v0")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("\"token\": 3", "\"token\": -1")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("\"token\": 3", "\"token\": 5")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("\"chunk\": 6", "\"chunk\": 14")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("\"layer\": 11", "\"layer\": 12")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("PASS", "FAIL")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("\"max\": 0.01", "\"max\": -1")).is_err());
        assert!(ReplayEnvelope::parse(&text.replace("isolated", "other")).is_err());
    }

    #[test]
    fn envelope_prefix_and_head_mismatch_fields_parse_and_bound() {
        let text = r#"{"format": "sm80-replay-envelope/v1", "status": "PASS", "layers": [47],
            "chunk_count": 14,
            "envelope": {"47": {"chained": {"streams": {"p99": 0.001, "max": 0.01}}, "isolated": {}}},
            "chained_prefix": {"0": {"47": {"streams": {"p99": 0.002, "max": 0.02},
                                            "final_sample": {"p99": 0.003, "max": 0.03}}}},
            "chained_prefix_rank_output": {"0": {"p99": 0.004, "max": 0.04}},
            "chained_head_mismatches": [{"chunk": 10, "row": 2, "kind": "topk"},
                                        {"chunk": 3, "row": 0, "kind": "argmax"}],
            "rank_output": {"p99": 0.002, "max": 0.03}}"#;
        let envelope = ReplayEnvelope::parse(text).unwrap();
        assert_eq!(
            envelope.chained_head_mismatches[&(10, 2)],
            HeadMismatchKind::Topk
        );
        assert_eq!(
            envelope.chained_head_mismatches[&(3, 0)],
            HeadMismatchKind::Argmax
        );
        // Prefix selection: present key for layers/head, strict on a missing key.
        assert_eq!(
            envelope.chained_prefix_for(0, 47).unwrap().unwrap()["final_sample"].max,
            0.03
        );
        assert!(envelope.chained_prefix_for(1, 47).is_err());
        assert!(envelope.chained_prefix_for(0, 46).is_err());
        assert_eq!(
            envelope.chained_prefix_rank_for(0).unwrap().unwrap().max,
            0.04
        );
        assert!(envelope.chained_prefix_rank_for(1).is_err());
        // No prefix tables at all keeps full-run gating (Ok(None)).
        let bare = r#"{"format": "sm80-replay-envelope/v1", "status": "PASS", "layers": [47],
            "envelope": {"47": {"chained": {}, "isolated": {}}}}"#;
        let bare = ReplayEnvelope::parse(bare).unwrap();
        assert!(bare.chained_prefix_for(0, 47).unwrap().is_none());
        assert!(bare.chained_prefix_rank_for(0).unwrap().is_none());
        // Bounds: chunk keys must fit chunk_count; kind must be argmax/topk; no duplicates.
        assert!(ReplayEnvelope::parse(&text.replace("\"chunk\": 10", "\"chunk\": 14")).is_err());
        assert!(
            ReplayEnvelope::parse(&text.replace(
                "\"chained_prefix_rank_output\": {\"0\"",
                "\"chained_prefix_rank_output\": {\"14\""
            ))
            .is_err()
        );
        assert!(
            ReplayEnvelope::parse(&text.replace("\"kind\": \"topk\"", "\"kind\": \"other\""))
                .is_err()
        );
        assert!(
            ReplayEnvelope::parse(&text.replace(
                "{\"chunk\": 3, \"row\": 0, \"kind\": \"argmax\"}",
                "{\"chunk\": 10, \"row\": 2, \"kind\": \"argmax\"}"
            ))
            .is_err()
        );
    }

    #[test]
    fn head_row_exemption_skips_only_the_recorded_kind() {
        use HeadMismatchKind::*;
        use HeadRowVerdict::*;
        // The real rank1-20261102 row is topk-kind: a native argmax error there must FAIL.
        assert_eq!(
            head_row_verdict(true, false, false, false, Some(Topk)),
            Mismatched
        );
        // ...while its top-k set difference is exempt, and vice versa for argmax-kind rows.
        assert_eq!(head_row_verdict(false, false, true, false, Some(Topk)), Tie);
        assert_eq!(
            head_row_verdict(true, false, false, false, Some(Argmax)),
            Tie
        );
        assert_eq!(
            head_row_verdict(false, false, true, false, Some(Argmax)),
            Mismatched
        );
        // Unexempt paths: captured tie evidence excuses argmax only; boundary excuses top-k only.
        assert_eq!(head_row_verdict(true, true, false, false, None), Tie);
        assert_eq!(
            head_row_verdict(true, false, false, false, None),
            Mismatched
        );
        assert_eq!(head_row_verdict(false, false, true, true, None), Mismatched);
        assert_eq!(head_row_verdict(false, false, false, true, None), Tie);
        assert_eq!(head_row_verdict(false, false, false, false, None), Matched);
    }

    #[test]
    fn chunk_zero_cut_accepts_empty_chained_tables_above_it() {
        let text = r#"{"format": "sm80-replay-envelope/v1", "status": "PASS", "layers": [0, 1],
            "chunk_count": 1,
            "envelope": {"0": {"chained": {"streams": {"p99": 0.001, "max": 0.01}},
                                      "isolated": {}},
                         "1": {"chained": {}, "isolated": {}}},
            "chained_reference_cut": {"chunk": 0, "layer": 0, "token": 0}}"#;
        let envelope = ReplayEnvelope::parse(text).unwrap();
        assert!(envelope.layers[&(1, ReplayMode::Chained)].is_empty());
        assert_eq!(envelope.chained_reference_cut, Some((0, 0, 0)));
    }

    #[test]
    fn measured_envelope_gates_replace_the_built_in_tables() {
        let mut comparison = CaptureComparison::measured(
            9,
            false,
            BTreeMap::from([(
                "streams".to_owned(),
                Envelope {
                    p99: 0.01,
                    max: 0.1,
                },
            )]),
        );
        let tolerance = crate::execution_package::Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        comparison.record("streams", 0.149, None, 0.0, tolerance);
        assert!(comparison.passed());
        comparison.record("streams", 0.151, None, 0.0, tolerance);
        assert!(!comparison.passed());
        // An output the envelope file never measured fails.
        let mut unmeasured = CaptureComparison::measured(9, false, BTreeMap::new());
        unmeasured.record("streams", 0.0, None, 0.0, tolerance);
        assert!(!unmeasured.passed());
    }

    #[test]
    fn argmax_tie_excusal_requires_a_captured_tied_id() {
        let ids = [10, 20, 30];
        let values = [8.0, 8.0, 1.0]; // 10 and 20 exactly tied at the top
        assert!(argmax_tie_excused(20, &ids, &values));
        assert!(!argmax_tie_excused(30, &ids, &values)); // captured, but far below the top
        assert!(!argmax_tie_excused(99, &ids, &values)); // not a captured id
        assert!(!argmax_tie_excused(20, &ids, &[])); // no captured evidence
    }

    #[test]
    fn topk_boundary_ties_at_rank_32_are_exempt_but_real_swaps_are_not() {
        // 40 ids, strictly descending except ids 31/32 tied exactly at the rank-32 cutoff.
        let mut logits: Vec<f32> = (1..=40).rev().map(|value| value as f32).collect();
        logits[32] = logits[31];
        let wanted = |last: i64| -> Vec<i64> { (0..31).chain([last]).collect() };
        let values = |logits: &[f32], ids: &[i64]| -> Vec<f32> {
            ids.iter().map(|&id| logits[id as usize]).collect()
        };
        let tied = wanted(32);
        assert!(topk_boundary_exempt(
            &logits,
            &tied,
            &values(&logits, &tied)
        ));
        // One BF16 step below the cutoff is still boundary ambiguity.
        logits[32] = logits[31] - bf16_ulp(logits[31]) as f32;
        assert!(topk_boundary_exempt(
            &logits,
            &tied,
            &values(&logits, &tied)
        ));
        // A genuinely worse id in the wanted set is a real mismatch.
        logits[32] = logits[31];
        let swapped = wanted(39);
        assert!(!topk_boundary_exempt(
            &logits,
            &swapped,
            &values(&logits, &swapped)
        ));
    }
}
