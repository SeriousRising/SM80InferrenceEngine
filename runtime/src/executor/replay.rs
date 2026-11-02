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
//! schedule, with the usual BF16-ulp, router tie and p99 (>= 1,000 values) rules. QSA layers
//! captured in full add reference-gated selection ties and the gated attention/K/V rows. The
//! chained last layer is compared with `rank_output` only when it is also the capture's last layer.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use serde_json::Value;

use crate::cuda::Context;
use crate::execution_package::ExecutionPackage;
use crate::host_tensors::MappedFile;

use super::capture::{
    CaptureComparison, CaptureReport, CaptureRequest, compare_request, layer_prefix,
    native_exceptions, text_positions,
};
use super::compare::{Envelope, verdict};
use super::e1::{PhaseTiming, benchmark_report, bf16_to_f32, f32_to_bf16};
use super::npz::NpzFile;
use super::{
    CONV_HISTORY_ELEMENTS, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE,
    InitialState, Layer0Executor, LayerInput, LayerState, MAX_TOKENS, RECURRENT_STATE_ELEMENTS,
};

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
}

impl ReplayEnvelope {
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
        .map(|capture| text_positions(capture, ""))
        .collect::<Result<Vec<_>, _>>()?;
    let chunks = schedule(&names, &positions)?;
    let layers = executor.layers().to_vec();
    let kinds: Vec<bool> = executor.layer_kinds().collect();
    let prefixes: Vec<String> = layers.iter().map(|&layer| layer_prefix(layer)).collect();
    if layers[0] != 0 {
        return Err(ExecutorError::Npz(
            "the replay runs ranges that start at layer 0".to_owned(),
        ));
    }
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
    let mut embedding_mismatches = 0;
    let tolerance = executor.tolerance("layer_output").ok_or_else(|| {
        ExecutorError::InvalidPackage("missing layer_output tolerance".to_owned())
    })?;
    let mut last_decodes = Vec::new();
    let mut first_native_exception: Option<(usize, u32, usize)> = None;
    let reference_cut = replay
        .envelope
        .and_then(|envelope| envelope.chained_reference_cut);
    let mut reference_announced = false;
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        let capture = &captures[chunk.step];
        let ids: Vec<i64> = {
            let all = token_ids(capture)?;
            chunk.tokens.iter().map(|&token| all[token]).collect()
        };
        let layer0_inputs = bf16_rows(capture, "input_streams", WIDTH, &chunk.tokens)?;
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
            },
            DecodeRequest {
                request: isolated,
                tokens_bf16: layer0_inputs,
                token_ids: ids,
                entry_pending: None,
                layer_inputs,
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
                Ok::<Vec<Vec<bool>>, ExecutorError>(vec![native_exceptions(
                    capture,
                    prefix,
                    &request,
                    &native.layers[position].requests[0],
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
                let request =
                    CaptureRequest::boundary(chunk.tokens.clone(), chunk.positions[0] - 1);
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
                )?;
            }
        }
        if current_exception.is_none()
            && layers.last() == Some(&capture_last_layer(capture)?)
            && let Some(captured) = capture.arrays.get("rank_output")
        {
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
                for (index, value) in combined.into_iter().enumerate() {
                    // vLLM's combine writes BF16.
                    rank_output.record(
                        "rank_output",
                        bf16_to_f32(f32_to_bf16(value)),
                        None,
                        captured[token * WIDTH + index],
                        tolerance,
                    );
                }
            }
        }
        first_native_exception = current_native_exception;
        timing.comparison_seconds += compared.elapsed().as_secs_f64();
        for decode in &decodes {
            executor.commit(decode.request, chunk.accepted)?;
        }
        last_decodes = vec![decodes[0].clone()];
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
    if rank_output.has_outputs() {
        println!("rank_output (chained layer {} combined)", rank_output.layer);
        rank_output.print();
        passed &= rank_output.passed();
    } else {
        println!("rank_output not captured");
    }
    println!("capture-replay {}", verdict(passed));

    let mut benchmark = None;
    if replay.benchmark_steps > 0 {
        executor.release(isolated)?;
        let tokens = last_decodes[0].token_count();
        let mut steps = Vec::with_capacity(replay.benchmark_steps);
        for _ in 0..replay.benchmark_steps {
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
}
