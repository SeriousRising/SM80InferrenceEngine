use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::{ExecutionPackage, Tolerance};
use crate::reference::{
    RangeInput, RangeReference, RangeState, RequestInput, RequestOutput, RequestState,
};

use super::compare::{
    ENVELOPE_SCALE, ErrorStats, OutputComparisons, compare_router_sets, envelope_for, verdict,
};
use super::e1::{
    BenchmarkReport, PhaseTiming, benchmark_report, bf16_to_f32, expect_shape, f32_to_bf16,
};
use super::npz::NpzFile;
use super::{
    CONV_DIM, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE, InitialState,
    Layer0Executor, LayerState, PLE_STATE_LEN, PendingInput, RECURRENT_STATE_ELEMENTS,
    RequestOutput as NativeRequestOutput,
};

/// Array-name prefix of one layer in a capture: layer 0 is unprefixed, layer L uses
/// `layerLL_` (patches/vllm/capture/models/qwen4_exp/nvidia/layer0_capture.py, Unit R).
fn layer_prefix(layer: u32) -> String {
    if layer == 0 {
        String::new()
    } else {
        format!("layer{layer:02}_")
    }
}

/// `{prefix}{name}`, falling back to the unprefixed step-wide array.
fn layer_array<'a>(
    capture: &'a NpzFile,
    prefix: &str,
    name: &str,
) -> Result<&'a super::npz::NpyArray, ExecutorError> {
    match capture.arrays.get(&format!("{prefix}{name}")) {
        Some(array) => Ok(array),
        None => capture.get(name),
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Group {
    Spec,
    NonSpec,
}

pub(super) struct CaptureRequest {
    group: Group,
    request: usize,
    /// Speculative requests: vLLM's num_accepted_tokens for this step; 0 otherwise.
    accepted: usize,
    token_indices: Vec<usize>,
    input: RequestInput,
    pub(super) state: RequestState,
}

pub struct CaptureReport {
    pub passed: bool,
    pub timing: PhaseTiming,
    pub benchmark: Option<BenchmarkReport>,
}

pub fn run_capture_comparison(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
) -> Result<CaptureReport, ExecutorError> {
    run_capture_comparison_with_bench(
        ctx,
        package_path,
        kernels_dir,
        capture_dir,
        step,
        0,
        &ExecutorOptions::default(),
    )
}

pub fn run_capture_comparison_with_bench(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
    benchmark_steps: usize,
    options: &ExecutorOptions,
) -> Result<CaptureReport, ExecutorError> {
    let mut timing = PhaseTiming::default();
    let package_path = package_path.as_ref();
    let started = Instant::now();
    let package_bytes = std::fs::read(package_path).map_err(|source| ExecutorError::Io {
        path: package_path.to_owned(),
        source,
    })?;
    timing.package_read_seconds = started.elapsed().as_secs_f64();
    let (options, host_seconds) = super::open_host_tensors(&package_bytes, options)?;
    timing.host_table_seconds = host_seconds;
    let (executor, load_timing) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        kernels_dir,
        &options,
    )?;
    let validated = ExecutionPackage::parse(&package_bytes)?.validate()?;
    let reference =
        RangeReference::for_layers(&validated, options.host_tensors.clone(), executor.layers())
            .map_err(|error| ExecutorError::Npz(error.to_string()))?;
    timing.load = load_timing;
    run_with_executor(
        executor,
        capture_dir.as_ref(),
        step,
        Some(&reference),
        benchmark_steps,
        timing,
    )
}

#[cfg(test)]
pub(super) fn run_capture_without_reference(
    ctx: &Context,
    package: ExecutionPackage<'_>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
    benchmark_steps: usize,
    options: &ExecutorOptions,
) -> Result<CaptureReport, ExecutorError> {
    let (executor, _) =
        Layer0Executor::load_timed_impl(ctx, package, kernels_dir.as_ref(), false, options)?;
    run_with_executor(
        executor,
        capture_dir.as_ref(),
        step,
        None,
        benchmark_steps,
        PhaseTiming::default(),
    )
}

fn run_with_executor(
    mut executor: Layer0Executor<'_>,
    capture_dir: &Path,
    step: &str,
    reference: Option<&RangeReference<'_>>,
    benchmark_steps: usize,
    mut timing: PhaseTiming,
) -> Result<CaptureReport, ExecutorError> {
    if step.is_empty() || step.contains(['/', '\\', '\0']) || step == "." || step == ".." {
        return Err(ExecutorError::Npz("invalid capture step name".to_owned()));
    }
    let capture = NpzFile::read(capture_dir.join(format!("{step}.npz")))?;
    let layers = executor.layers().to_vec();
    let prefixes: Vec<String> = layers.iter().map(|&layer| layer_prefix(layer)).collect();
    // Requests of every layer, in the same group/request order (one metadata builder per step).
    let per_layer = prefixes
        .iter()
        .map(|prefix| read_requests(&capture, prefix))
        .collect::<Result<Vec<_>, _>>()?;
    let requests = &per_layer[0];
    if per_layer.iter().any(|layer| layer.len() != requests.len()) {
        return Err(ExecutorError::Npz(
            "capture layers disagree on the request count".to_owned(),
        ));
    }
    let ple = match executor.ple_host() {
        Some((layer, _)) => Some(read_ple(&capture, &layer_prefix(layer), requests)?),
        None => None,
    };
    let mut decodes = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let handle = executor.acquire()?;
        executor.initialize(
            handle,
            &InitialState {
                layers: per_layer
                    .iter()
                    .map(|layer| LayerState {
                        conv_history_bf16: layer[index]
                            .state
                            .conv_history
                            .iter()
                            .copied()
                            .map(f32_to_bf16)
                            .collect(),
                        recurrent_f32: layer[index].state.recurrent.clone(),
                    })
                    .collect(),
                position: request.state.position,
                ngram_context: ple
                    .as_ref()
                    .map_or_else(Vec::new, |ple| ple.contexts[index].clone()),
                ple_conv_bf16: ple.as_ref().map_or_else(Vec::new, |ple| {
                    ple.histories[index]
                        .iter()
                        .copied()
                        .map(f32_to_bf16)
                        .collect()
                }),
            },
        )?;
        decodes.push(DecodeRequest {
            request: handle,
            tokens_bf16: request
                .input
                .streams
                .iter()
                .copied()
                .map(f32_to_bf16)
                .collect(),
            token_ids: ple
                .as_ref()
                .map_or_else(Vec::new, |ple| ple.token_ids[index].clone()),
            entry_pending: match (
                &request.state.pending_block,
                &request.state.pending_injection,
            ) {
                (Some(block), Some(injection)) => Some(PendingInput {
                    block_bf16: block.iter().copied().map(f32_to_bf16).collect(),
                    injection_bf16: injection.iter().copied().map(f32_to_bf16).collect(),
                }),
                _ => None,
            },
        });
    }
    let reference_outputs = match reference {
        Some(model) => {
            let inputs: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(index, request)| RangeInput {
                    input: request.input.clone(),
                    token_ids: ple.as_ref().map_or_else(
                        || vec![0; request.input.tokens],
                        |ple| ple.token_ids[index].clone(),
                    ),
                })
                .collect();
            let states: Vec<_> = (0..requests.len())
                .map(|index| RangeState {
                    layers: per_layer
                        .iter()
                        .enumerate()
                        .map(|(position, layer)| {
                            let mut state = layer[index].state.clone();
                            if position > 0 {
                                state.pending_block = None;
                                state.pending_injection = None;
                            }
                            state
                        })
                        .collect(),
                    ngram_context: ple
                        .as_ref()
                        .map_or_else(Vec::new, |ple| ple.contexts[index].clone()),
                    ple_history: ple
                        .as_ref()
                        .map_or_else(Vec::new, |ple| ple.histories[index].clone()),
                })
                .collect();
            Some(
                model
                    .run_decode_step(&inputs, &states)
                    .map_err(|error| ExecutorError::Npz(error.to_string()))?,
            )
        }
        None => None,
    };
    let (native, step_timing) = executor.step_timed(&decodes)?;
    timing.step = step_timing;
    let started = Instant::now();
    let mut passed = true;
    let single = layers == [0];
    for (position, prefix) in prefixes.iter().enumerate() {
        let mut report = CaptureComparison {
            layer: layers[position],
            ..CaptureComparison::default()
        };
        for (index, request) in per_layer[position].iter().enumerate() {
            compare_request(
                &executor,
                &capture,
                prefix,
                request,
                &native.layers[position].requests[index],
                reference_outputs
                    .as_ref()
                    .map(|outputs| &outputs[position][index]),
                &mut report,
            )?;
        }
        if !single {
            println!("layer {}", layers[position]);
        }
        if let (Some(ple), Some((layer, host))) = (&ple, executor.ple_host())
            && layer == layers[position]
        {
            report.ple_lookup = Some(ple.lookup_mismatches(host)?);
            let tolerance = executor.tolerance("gdn_conv").unwrap();
            let size = PLE_WIDTH * PLE_STATE_LEN;
            for (index, request) in per_layer[position].iter().enumerate() {
                let output = &native.layers[position].requests[index];
                let tokens = request.token_indices.len();
                // Non-speculative captures keep only the final state, like the GDN state gates.
                let compared = match request.group {
                    Group::Spec => 0..tokens,
                    Group::NonSpec => tokens - 1..tokens,
                };
                for token in compared {
                    let captured = &ple.after[index][token * size..(token + 1) * size];
                    let reference = reference_outputs.as_ref().map(|outputs| {
                        &outputs[position][index].ple_conv_states[token * size..(token + 1) * size]
                    });
                    for (element, &value) in captured.iter().enumerate() {
                        report.record(
                            "ple_conv",
                            bf16_to_f32(output.snapshots[token].ple_conv_history_bf16[element]),
                            reference.map(|values| values[element]),
                            value,
                            tolerance,
                        );
                    }
                }
            }
        }
        passed &= report.passed();
        report.print();
    }
    timing.comparison_seconds = started.elapsed().as_secs_f64();
    if !single {
        println!("capture-range {}", verdict(passed));
    }

    for decode in &decodes {
        let tokens = decode.tokens_bf16.len() / (HC_STREAMS * HIDDEN_SIZE);
        executor.commit(decode.request, tokens - 1)?;
    }
    let mut benchmark = None;
    if benchmark_steps > 0 {
        let mut steps = Vec::with_capacity(benchmark_steps);
        for _ in 0..benchmark_steps {
            steps.push(executor.bench_step(&decodes)?);
            for decode in &decodes {
                let tokens = decode.tokens_bf16.len() / (HC_STREAMS * HIDDEN_SIZE);
                executor.commit(decode.request, tokens - 1)?;
            }
        }
        benchmark = Some(benchmark_report(steps));
    }
    Ok(CaptureReport {
        passed,
        timing,
        benchmark,
    })
}

/// PLE inputs and state of the captured PLE layer, per request in `requests` order.
pub(super) struct CapturePle {
    token_ids: Vec<Vec<i64>>,
    contexts: Vec<Vec<i64>>,
    /// Committed short-convolution history before the step, `[10240, 9]` dim-major.
    pub(super) histories: Vec<Vec<f32>>,
    /// Captured n-gram ids `[tokens, heads]` and BF16 embeddings `[tokens, 2560]` per request.
    ngram_ids: Vec<Vec<i64>>,
    embeddings: Vec<Vec<f32>>,
    /// Post-token histories for comparison: spec requests use window [token..token+9] of the
    /// after-state, non-spec requests the final window (ops/ple.py:489-569).
    after: Vec<Vec<f32>>,
}

const PLE_WIDTH: usize = HC_STREAMS * HIDDEN_SIZE;

pub(super) fn read_ple(
    capture: &NpzFile,
    prefix: &str,
    requests: &[CaptureRequest],
) -> Result<CapturePle, ExecutorError> {
    let ids = capture.get(&format!("{prefix}ple_input_ids"))?.integers()?;
    let contexts = capture.get(&format!("{prefix}ple_ngram_context"))?;
    let context_len = *contexts.shape.get(1).unwrap_or(&0);
    if context_len != 2 {
        return Err(ExecutorError::Npz(
            "PLE n-gram context must have 2 columns".to_owned(),
        ));
    }
    let contexts = contexts.integers()?;
    let query = capture.get("query_start_loc")?.i32()?;
    let ngram_ids = capture.get(&format!("{prefix}ple_ngram_ids"))?;
    let heads = *ngram_ids.shape.get(1).unwrap_or(&0);
    let ngram_ids = ngram_ids.integers()?;
    let embeddings = capture.get(&format!("{prefix}ple_embeddings"))?;
    let embed = *embeddings.shape.get(1).unwrap_or(&0);
    let embeddings = embeddings.f32()?;
    let mut result = CapturePle {
        token_ids: Vec::new(),
        contexts: Vec::new(),
        histories: Vec::new(),
        ngram_ids: Vec::new(),
        embeddings: Vec::new(),
        after: Vec::new(),
    };
    for request in requests {
        let first = request.token_indices[0];
        let batch_row = query
            .windows(2)
            .position(|pair| (pair[0] as usize..pair[1] as usize).contains(&first))
            .ok_or_else(|| ExecutorError::Npz("token outside query_start_loc".to_owned()))?;
        result
            .contexts
            .push(contexts[batch_row * 2..batch_row * 2 + 2].to_vec());
        result.token_ids.push(
            request
                .token_indices
                .iter()
                .map(|&token| ids[token])
                .collect(),
        );
        result.ngram_ids.push(
            request
                .token_indices
                .iter()
                .flat_map(|&token| ngram_ids[token * heads..(token + 1) * heads].to_vec())
                .collect(),
        );
        result.embeddings.push(
            request
                .token_indices
                .iter()
                .flat_map(|&token| embeddings[token * embed..(token + 1) * embed].to_vec())
                .collect(),
        );
        let (before, after) = match request.group {
            Group::Spec => (
                capture.get(&format!("{prefix}ple_spec_conv_before"))?,
                capture.get(&format!("{prefix}ple_spec_conv_after"))?,
            ),
            Group::NonSpec => (
                capture.get(&format!("{prefix}ple_conv_before"))?,
                capture.get(&format!("{prefix}ple_conv_after"))?,
            ),
        };
        // Rows are [request, channel, window]; a [request, slot, channel, window] layout keeps
        // the slot column the kernels use (0) first.
        let rows = |array: &super::npz::NpyArray| {
            if array.shape.len() == 4 {
                array.shape[1]
            } else {
                1
            }
        };
        let window = *before.shape.last().unwrap_or(&0);
        if window < PLE_STATE_LEN || *after.shape.last().unwrap_or(&0) != window {
            return Err(ExecutorError::Npz(
                "PLE short-conv window is too small".to_owned(),
            ));
        }
        let row = |array: &super::npz::NpyArray| -> Result<Vec<f32>, ExecutorError> {
            let values = array.f32()?;
            let start = request.request * rows(array) * PLE_WIDTH * window;
            Ok(values[start..start + PLE_WIDTH * window].to_vec())
        };
        // The committed history starts at the accepted-count offset (ops/ple.py:382-386).
        let offset = match request.group {
            Group::Spec => request
                .accepted
                .saturating_sub(1)
                .min(window - PLE_STATE_LEN),
            Group::NonSpec => 0,
        };
        let before = row(before)?;
        let after = row(after)?;
        let tokens = request.token_indices.len();
        let window_at = |values: &[f32], start: usize| -> Vec<f32> {
            let mut history = vec![0.0; PLE_WIDTH * PLE_STATE_LEN];
            for channel in 0..PLE_WIDTH {
                for column in 0..PLE_STATE_LEN {
                    history[channel * PLE_STATE_LEN + column] =
                        values[channel * window + (start + column).min(window - 1)];
                }
            }
            history
        };
        result.histories.push(window_at(&before, offset));
        result.after.push(
            (0..tokens)
                .flat_map(|token| match request.group {
                    Group::Spec => window_at(&after, token),
                    Group::NonSpec => window_at(&after, 0),
                })
                .collect(),
        );
    }
    Ok(result)
}

impl CapturePle {
    /// (n-gram id mismatches, BF16 embedding mismatches) of the host lookup against vLLM.
    pub(super) fn lookup_mismatches(
        &self,
        host: &crate::ple::PleHost,
    ) -> Result<(usize, usize), ExecutorError> {
        let mut ids = 0;
        let mut embeddings = 0;
        for request in 0..self.token_ids.len() {
            let native = host
                .hash
                .ids(&self.token_ids[request], &self.contexts[request]);
            ids += native
                .iter()
                .zip(&self.ngram_ids[request])
                .filter(|(left, right)| left != right)
                .count()
                + native.len().abs_diff(self.ngram_ids[request].len());
            // The executor's staging path: gather the FP8 rows, then the BF16 dequant table.
            let mut fp8 = vec![0; native.len() * host.row_bytes()];
            host.gather(&native, &mut fp8).map_err(ExecutorError::Ple)?;
            let mut values = vec![0; fp8.len()];
            host.dequantize(&fp8, &mut values);
            embeddings += values
                .iter()
                .zip(&self.embeddings[request])
                .filter(|(native, captured)| bf16_to_f32(**native).to_bits() != captured.to_bits())
                .count()
                + values.len().abs_diff(self.embeddings[request].len());
        }
        Ok((ids, embeddings))
    }
}

/// One layer's requests; `layer` is that layer's array prefix (see `layer_prefix`).
pub(super) fn read_requests(
    capture: &NpzFile,
    layer: &str,
) -> Result<Vec<CaptureRequest>, ExecutorError> {
    let positions = text_positions(capture, layer)?;
    let input_streams = layer_array(capture, layer, "input_streams")?;
    let token_count = input_streams.shape[0];
    expect_shape(input_streams, &[token_count, HC_STREAMS, HIDDEN_SIZE])?;
    let input_streams = input_streams.f32()?;
    let pending_block = layer_array(capture, layer, "input_pending_block")?.f32()?;
    let pending_injection = layer_array(capture, layer, "input_pending_injection")?.f32()?;
    if pending_block.len() / HIDDEN_SIZE != pending_injection.len() / HC_STREAMS
        || (!pending_block.is_empty() && pending_block.len() != token_count * HIDDEN_SIZE)
    {
        return Err(ExecutorError::Npz(
            "invalid entry pending shapes".to_owned(),
        ));
    }
    let mut requests = Vec::new();
    for group in [Group::Spec, Group::NonSpec] {
        let prefix = format!("{layer}{}", group.prefix());
        let before_name = format!("{prefix}_gdn_conv_before");
        if !capture.arrays.contains_key(&before_name) {
            continue;
        }
        let before_conv = capture.get(&before_name)?;
        let request_count = before_conv.shape[0];
        let before_conv = before_conv.f32()?;
        let before_recurrent = capture
            .get(&format!("{prefix}_gdn_recurrent_before"))?
            .f32()?;
        let query = capture
            .arrays
            .get(&format!("{prefix}_query_start_loc"))
            .unwrap_or(capture.get("query_start_loc")?)
            .i32()?;
        let gathered = match capture.arrays.get(&format!("{prefix}_token_indices")) {
            Some(indices) => indices.i32()?,
            None => (0..token_count as i32).collect(),
        };
        let accepted = if group == Group::Spec {
            Some(layer_array(capture, layer, "accepted_counts")?.i32()?)
        } else {
            None
        };
        let initial_mask = match layer_array(capture, layer, "has_initial_state") {
            Ok(mask) => Some(mask.bool()?),
            Err(_) => match layer_array(capture, layer, "prefill_has_initial_state") {
                Ok(mask) => Some(mask.bool()?),
                Err(_) => None,
            },
        };
        for request in 0..request_count {
            let start = query[request] as usize;
            let end = query[request + 1] as usize;
            let token_indices: Vec<_> = gathered[start..end]
                .iter()
                .map(|index| *index as usize)
                .collect();
            let tokens = token_indices.len();
            if !(1..=5).contains(&tokens) {
                return Err(ExecutorError::Npz(
                    "capture requests must contain 1..=5 tokens".to_owned(),
                ));
            }
            let mut streams = Vec::with_capacity(tokens * HC_STREAMS * HIDDEN_SIZE);
            for &token in &token_indices {
                streams.extend_from_slice(
                    &input_streams
                        [token * HC_STREAMS * HIDDEN_SIZE..(token + 1) * HC_STREAMS * HIDDEN_SIZE],
                );
            }
            let first = token_indices[0];
            let pending = (!pending_block.is_empty()).then(|| {
                (
                    pending_block[first * HIDDEN_SIZE..(first + 1) * HIDDEN_SIZE].to_vec(),
                    pending_injection[first * HC_STREAMS..(first + 1) * HC_STREAMS].to_vec(),
                )
            });
            let (mut conv_history, mut recurrent) = match group {
                Group::Spec => {
                    let initial = accepted.as_ref().unwrap()[request] - 1;
                    if initial < 0 {
                        return Err(ExecutorError::Npz(
                            "speculative accepted_counts must be positive".to_owned(),
                        ));
                    }
                    let initial = initial as usize;
                    let conv_slots = before_conv.len() / (request_count * CONV_DIM * 7);
                    let conv_base = (request * conv_slots * CONV_DIM * 7) as usize;
                    let mut conv = vec![0.0; CONV_DIM * 3];
                    for channel in 0..CONV_DIM {
                        for column in 0..3 {
                            conv[channel * 3 + column] =
                                before_conv[conv_base + channel * 7 + initial + column];
                        }
                    }
                    let recurrent_slots =
                        before_recurrent.len() / (request_count * RECURRENT_STATE_ELEMENTS);
                    let start = (request * recurrent_slots + initial) * RECURRENT_STATE_ELEMENTS;
                    (
                        conv,
                        before_recurrent[start..start + RECURRENT_STATE_ELEMENTS].to_vec(),
                    )
                }
                Group::NonSpec => {
                    let conv_base = request * CONV_DIM * 7;
                    let mut conv = vec![0.0; CONV_DIM * 3];
                    for channel in 0..CONV_DIM {
                        conv[channel * 3..(channel + 1) * 3].copy_from_slice(
                            &before_conv[conv_base + channel * 7..conv_base + channel * 7 + 3],
                        );
                    }
                    let start = request * RECURRENT_STATE_ELEMENTS;
                    (
                        conv,
                        before_recurrent[start..start + RECURRENT_STATE_ELEMENTS].to_vec(),
                    )
                }
            };
            if group == Group::NonSpec && initial_mask.as_ref().is_some_and(|mask| !mask[request]) {
                conv_history.fill(0.0);
                recurrent.fill(0.0);
            }
            requests.push(CaptureRequest {
                group,
                request,
                accepted: accepted
                    .as_ref()
                    .map_or(0, |accepted| accepted[request].max(0) as usize),
                token_indices,
                input: RequestInput { tokens, streams },
                state: RequestState {
                    conv_history,
                    recurrent,
                    position: positions[first] - 1,
                    pending_block: pending.as_ref().map(|pending| pending.0.clone()),
                    pending_injection: pending.map(|pending| pending.1),
                },
            });
        }
    }
    if requests.is_empty() || requests.len() > 16 {
        return Err(ExecutorError::Npz(
            "capture must contain 1..=16 requests".to_owned(),
        ));
    }
    Ok(requests)
}

fn text_positions(capture: &NpzFile, layer: &str) -> Result<Vec<i64>, ExecutorError> {
    let positions = layer_array(capture, layer, "input_positions")?;
    let values = positions.i64()?;
    match positions.shape.as_slice() {
        [_] => Ok(values),
        [rows, columns] => {
            if *rows == 0
                || (1..*rows)
                    .any(|row| values[..*columns] != values[row * columns..(row + 1) * columns])
            {
                return Err(ExecutorError::Npz(
                    "M-RoPE text position rows must be identical".to_owned(),
                ));
            }
            Ok(values[..*columns].to_vec())
        }
        _ => Err(ExecutorError::Npz(
            "unsupported input_positions shape".to_owned(),
        )),
    }
}

impl Group {
    fn prefix(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::NonSpec => "non_spec",
        }
    }
}

#[derive(Default)]
struct CaptureComparison {
    native: BTreeMap<String, ErrorStats>,
    reference: BTreeMap<String, ErrorStats>,
    native_gates: OutputComparisons,
    reference_gates: OutputComparisons,
    /// PLE layer: host n-gram id and embedding mismatches against vLLM (both must be exact).
    ple_lookup: Option<(usize, usize)>,
    /// Decoder layer whose envelope gates these outputs.
    layer: u32,
}

impl CaptureComparison {
    fn record(
        &mut self,
        name: &str,
        native: f32,
        reference: Option<f32>,
        captured: f32,
        tolerance: Tolerance,
    ) {
        self.native
            .entry(name.to_owned())
            .or_default()
            .record(native, captured, tolerance);
        if let Some(reference) = reference {
            self.reference
                .entry(name.to_owned())
                .or_default()
                .record(reference, captured, tolerance);
        }
    }

    /// Per-token exclusion of router-exception tokens, `[native, reference]`.
    fn record_token(
        &mut self,
        name: &str,
        native: &[f32],
        reference: Option<&[f32]>,
        captured: &[f32],
        tolerance: Tolerance,
        excluded: [bool; 2],
    ) {
        self.native
            .entry(name.to_owned())
            .or_default()
            .record_token(native, captured, tolerance, excluded[0]);
        if let Some(reference) = reference {
            self.reference
                .entry(name.to_owned())
                .or_default()
                .record_token(reference, captured, tolerance, excluded[1]);
        }
    }

    /// (ulp-allowed elements, failed elements, p99 within the envelope) against the capture-wide envelope.
    /// Unmeasured outputs (no envelope for this layer) fail the gate.
    fn gate(&self, name: &str, stats: &ErrorStats) -> (usize, usize, bool) {
        let Some(envelope) = envelope_for(self.layer, name) else {
            return (0, stats.len().max(1), false);
        };
        let (allowed, failed) = stats.over_limit(name, ENVELOPE_SCALE * envelope.max);
        (
            allowed,
            failed,
            stats.p99() <= ENVELOPE_SCALE * envelope.p99,
        )
    }

    fn passed(&self) -> bool {
        self.native_gates.router_mismatches == 0
            && self.native_gates.position_mismatches == 0
            && self.ple_lookup.is_none_or(|lookup| lookup == (0, 0))
            && self.native.iter().all(|(name, stats)| {
                let (_, failed, p99) = self.gate(name, stats);
                failed == 0 && p99
            })
    }

    fn print(&self) {
        for (name, native) in &self.native {
            let envelope = envelope_for(self.layer, name).unwrap_or(super::compare::Envelope {
                p99: f64::NAN,
                max: f64::NAN,
            });
            let (ulp_allowed, failed, p99_pass) = self.gate(name, native);
            println!(
                "native-vs-vllm {name} n={} excluded_tokens={} p50={:.9} p99={:.9} max={:.9} p99_limit={:.9} limit={:.9} bf16_ulp_allowed={ulp_allowed} failed={failed} {}",
                native.len(),
                native.excluded_tokens,
                native.p50(),
                native.p99(),
                native.max(),
                ENVELOPE_SCALE * envelope.p99,
                ENVELOPE_SCALE * envelope.max,
                verdict(failed == 0 && p99_pass),
            );
            if let Some(reference) = self.reference.get(name) {
                println!(
                    "reference-vs-vllm {name} n={} excluded_tokens={} p50={:.9} p99={:.9} max={:.9}",
                    reference.len(),
                    reference.excluded_tokens,
                    reference.p50(),
                    reference.p99(),
                    reference.max(),
                );
            }
        }
        println!(
            "native router_indices mismatches={} tie_exceptions={} near_tie_exceptions={} positions_mismatches={} {}",
            self.native_gates.router_mismatches,
            self.native_gates.router_tie_exceptions,
            self.native_gates.router_near_tie_exceptions,
            self.native_gates.position_mismatches,
            verdict(
                self.native_gates.router_mismatches == 0
                    && self.native_gates.position_mismatches == 0
            ),
        );
        println!(
            "reference router_indices mismatches={} tie_exceptions={} near_tie_exceptions={}",
            self.reference_gates.router_mismatches,
            self.reference_gates.router_tie_exceptions,
            self.reference_gates.router_near_tie_exceptions,
        );
        if let Some((ids, embeddings)) = self.ple_lookup {
            println!(
                "native ple_lookup ngram_id_mismatches={ids} embedding_mismatches={embeddings} {}",
                verdict(ids == 0 && embeddings == 0)
            );
        }
        println!("capture {}", verdict(self.passed()));
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_request(
    executor: &Layer0Executor<'_>,
    capture: &NpzFile,
    layer: &str,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    reference: Option<&RequestOutput>,
    comparison: &mut CaptureComparison,
) -> Result<(), ExecutorError> {
    let array = |name: &str| capture.get(&format!("{layer}{name}"));
    let output_streams = array("output_streams")?.f32()?;
    let output_block = array("output_pending_block")?.f32()?;
    let output_injection = array("output_pending_injection")?.f32()?;
    let captured_ids = array("router_indices")?.i32()?;
    let captured_weights = array("router_weights")?.f32()?;
    let captured_logits = array("router_logits")?.f32()?;
    let positions = text_positions(capture, layer)?;
    let after_conv_array = array(&format!("{}_gdn_conv_after", request.group.prefix()))?;
    let after_recurrent_array = array(&format!("{}_gdn_recurrent_after", request.group.prefix()))?;
    let conv_slots = if request.group == Group::Spec {
        after_conv_array.shape[1]
    } else {
        1
    };
    let recurrent_slots = if request.group == Group::Spec {
        after_recurrent_array.shape[1]
    } else {
        1
    };
    let after_conv = after_conv_array.f32()?;
    let after_recurrent = after_recurrent_array.f32()?;
    let layer_output = executor.tolerance("layer_output").unwrap();
    let hc_pending = executor.tolerance("hc_pending").unwrap();
    let gdn_conv = executor.tolerance("gdn_conv").unwrap();
    let gdn_recurrent = executor.tolerance("gdn_recurrent").unwrap();
    let tokens = request.token_indices.len();
    let request_ids: Vec<i32> = request
        .token_indices
        .iter()
        .flat_map(|&flat| captured_ids[flat * 10..(flat + 1) * 10].to_vec())
        .collect();
    let request_logits: Vec<f32> = request
        .token_indices
        .iter()
        .flat_map(|&flat| {
            captured_logits[flat * 512..(flat + 1) * 512]
                .iter()
                .copied()
        })
        .collect();
    let native_excluded = compare_router_sets(
        &native.router_indices[..tokens * 10],
        &request_ids,
        Some(&request_logits),
        10,
        &mut comparison.native_gates,
    );
    let reference_excluded = match reference {
        Some(reference) => compare_router_sets(
            &reference.router_indices[..tokens * 10],
            &request_ids,
            Some(&request_logits),
            10,
            &mut comparison.reference_gates,
        ),
        None => vec![false; tokens],
    };
    for (token, &flat) in request.token_indices.iter().enumerate() {
        let excluded = [native_excluded[token], reference_excluded[token]];
        let snapshot = &native.snapshots[token];
        for stream in 0..HC_STREAMS {
            for hidden in 0..HIDDEN_SIZE {
                let index = stream * HIDDEN_SIZE + hidden;
                let captured = output_streams[flat * HC_STREAMS * HIDDEN_SIZE + index];
                comparison.record(
                    "streams",
                    bf16_to_f32(snapshot.streams_bf16[index]),
                    reference
                        .map(|output| output.streams[token * HC_STREAMS * HIDDEN_SIZE + index]),
                    captured,
                    layer_output,
                );
            }
        }
        let native_block: Vec<f32> = snapshot
            .pending_block_bf16
            .iter()
            .map(|value| bf16_to_f32(*value))
            .collect();
        comparison.record_token(
            "pending_block",
            &native_block,
            reference.map(|output| {
                &output.pending_block[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE]
            }),
            &output_block[flat * HIDDEN_SIZE..(flat + 1) * HIDDEN_SIZE],
            hc_pending,
            excluded,
        );
        for stream in 0..HC_STREAMS {
            let captured = output_injection[flat * HC_STREAMS + stream];
            comparison.record(
                "pending_injection",
                bf16_to_f32(snapshot.pending_injection_bf16[stream]),
                reference.map(|output| output.pending_injection[token * HC_STREAMS + stream]),
                captured,
                hc_pending,
            );
        }
        comparison.native_gates.position_mismatches +=
            usize::from(snapshot.position != positions[flat]);
        if let Some(reference) = reference {
            comparison.reference_gates.position_mismatches +=
                usize::from(reference.positions[token] != positions[flat]);
        }
        let captured_ids = &captured_ids[flat * 10..(flat + 1) * 10];
        let captured_weights = &captured_weights[flat * 10..(flat + 1) * 10];
        let token_router = token * 10..(token + 1) * 10;
        // Weights are compared only for experts both sides selected; set mismatches belong to the router gate.
        let (native_weights, captured) = shared_router_weights(
            &native.router_indices[token_router.clone()],
            &native.router_weights[token_router.clone()],
            captured_ids,
            captured_weights,
        );
        comparison
            .native
            .entry("router_weights".to_owned())
            .or_default()
            .record_token(&native_weights, &captured, layer_output, excluded[0]);
        if let Some(reference) = reference {
            let (reference_weights, captured) = shared_router_weights(
                &reference.router_indices[token_router.clone()],
                &reference.router_weights[token_router],
                captured_ids,
                captured_weights,
            );
            comparison
                .reference
                .entry("router_weights".to_owned())
                .or_default()
                .record_token(&reference_weights, &captured, layer_output, excluded[1]);
        }
        let include_state =
            request.group == Group::Spec || token + 1 == request.token_indices.len();
        if include_state {
            let reference_token = if request.group == Group::Spec {
                token
            } else {
                reference.map_or(0, |output| output.tokens() - 1)
            };
            for channel in 0..CONV_DIM {
                for column in 0..3 {
                    let captured = match request.group {
                        Group::Spec => {
                            after_conv[(request.request * conv_slots * CONV_DIM * 7)
                                + channel * 7
                                + token
                                + column]
                        }
                        Group::NonSpec => {
                            after_conv[request.request * CONV_DIM * 7 + channel * 7 + column]
                        }
                    };
                    let index = channel * 3 + column;
                    comparison.record(
                        "conv_history",
                        bf16_to_f32(snapshot.conv_history_bf16[index]),
                        reference.map(|output| {
                            output.conv_states[reference_token * CONV_DIM * 3 + index]
                        }),
                        captured,
                        gdn_conv,
                    );
                }
            }
            let captured_start = match request.group {
                Group::Spec => {
                    (request.request * recurrent_slots + token) * RECURRENT_STATE_ELEMENTS
                }
                Group::NonSpec => request.request * RECURRENT_STATE_ELEMENTS,
            };
            let reference_start = reference_token * RECURRENT_STATE_ELEMENTS;
            for element in 0..RECURRENT_STATE_ELEMENTS {
                comparison.record(
                    "recurrent",
                    snapshot.recurrent_f32[element],
                    reference.map(|output| output.recurrent_states[reference_start + element]),
                    after_recurrent[captured_start + element],
                    gdn_recurrent,
                );
            }
        }
    }
    Ok(())
}

/// (actual, captured) weights for the experts both sides selected, aligned by expert ID.
fn shared_router_weights(
    ids: &[i32],
    weights: &[f32],
    captured_ids: &[i32],
    captured_weights: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    ids.iter()
        .zip(weights)
        .filter_map(|(expert, &weight)| {
            captured_ids
                .iter()
                .position(|candidate| candidate == expert)
                .map(|index| (weight, captured_weights[index]))
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_exception_tokens_skip_pending_block_and_real_mismatches_fail() {
        let tolerance = Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        let mut tie = vec![0.0; 512];
        tie[0] = 2.0;
        tie[1] = 2.0;
        let mut gap = vec![0.0; 512];
        for (expert, logit) in gap.iter_mut().take(11).enumerate() {
            *logit = expert as f32;
        }
        for (logits, exception) in [(tie, true), (gap, false)] {
            let mut comparison = CaptureComparison::default();
            let excluded = compare_router_sets(
                &[0; 10],
                &[1; 10],
                Some(&logits),
                10,
                &mut comparison.native_gates,
            );
            assert_eq!(excluded, [exception]);
            comparison.record_token(
                "pending_block",
                &[1.5],
                Some(&[1.0]),
                &[1.0],
                tolerance,
                [excluded[0], false],
            );
            let native = &comparison.native["pending_block"];
            assert_eq!(native.excluded_tokens, usize::from(exception));
            assert_eq!(
                comparison.gate("pending_block", native).1,
                usize::from(!exception)
            );
            assert_eq!(comparison.reference["pending_block"].excluded_tokens, 0);
            assert_eq!(comparison.passed(), exception);
        }

        let mut nonfinite = CaptureComparison::default();
        nonfinite.record_token(
            "pending_block",
            &[f32::NAN],
            None,
            &[1.0],
            tolerance,
            [true, true],
        );
        assert!(!nonfinite.passed());
    }

    #[test]
    fn capture_gate_uses_the_capture_wide_envelope() {
        let tolerance = Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        let limit = ENVELOPE_SCALE * envelope_for(0, "router_weights").unwrap().max;
        let mut comparison = CaptureComparison::default();
        comparison.record("router_weights", 0.0, Some(0.0), 0.0, tolerance);
        for _ in 0..200 {
            comparison.record("router_weights", 0.0, None, 0.0, tolerance);
        }
        comparison.record(
            "router_weights",
            (limit * 0.99) as f32,
            None,
            0.0,
            tolerance,
        );
        assert!(comparison.passed());
        comparison.record(
            "router_weights",
            (limit * 1.01) as f32,
            None,
            0.0,
            tolerance,
        );
        assert!(!comparison.passed());
    }
}
