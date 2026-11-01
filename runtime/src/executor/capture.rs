use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::{ExecutionPackage, Tolerance};
use crate::reference::{Layer0Reference, RequestInput, RequestOutput, RequestState};

use super::compare::{
    ENVELOPE_SCALE, ErrorStats, OutputComparisons, compare_router_sets, envelope, verdict,
};
use super::e1::{
    BenchmarkReport, PhaseTiming, benchmark_report, bf16_to_f32, expect_shape, f32_to_bf16,
};
use super::npz::NpzFile;
use super::{
    CONV_DIM, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE, InitialState,
    Layer0Executor, PendingInput, RECURRENT_STATE_ELEMENTS, RequestOutput as NativeRequestOutput,
};

#[derive(Clone, Copy, Eq, PartialEq)]
enum Group {
    Spec,
    NonSpec,
}

pub(super) struct CaptureRequest {
    group: Group,
    request: usize,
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
    let reference =
        Layer0Reference::from_package(ExecutionPackage::parse(&package_bytes)?.validate()?)
            .map_err(|error| ExecutorError::Npz(error.to_string()))?;
    let (executor, load_timing) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        kernels_dir,
        options,
    )?;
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
) -> Result<CaptureReport, ExecutorError> {
    let executor = Layer0Executor::load_impl(ctx, package, kernels_dir.as_ref(), false)?;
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
    reference: Option<&Layer0Reference<'_>>,
    benchmark_steps: usize,
    mut timing: PhaseTiming,
) -> Result<CaptureReport, ExecutorError> {
    if step.is_empty() || step.contains(['/', '\\', '\0']) || step == "." || step == ".." {
        return Err(ExecutorError::Npz("invalid capture step name".to_owned()));
    }
    let capture = NpzFile::read(capture_dir.join(format!("{step}.npz")))?;
    let requests = read_requests(&capture)?;
    let mut decodes = Vec::with_capacity(requests.len());
    for request in &requests {
        let handle = executor.acquire()?;
        executor.initialize(
            handle,
            &InitialState {
                conv_history_bf16: request
                    .state
                    .conv_history
                    .iter()
                    .copied()
                    .map(f32_to_bf16)
                    .collect(),
                recurrent_f32: request.state.recurrent.clone(),
                position: request.state.position,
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
    let inputs: Vec<_> = requests
        .iter()
        .map(|request| request.input.clone())
        .collect();
    let states: Vec<_> = requests
        .iter()
        .map(|request| request.state.clone())
        .collect();
    let reference_outputs = reference
        .map(|model| model.run_decode_step(&inputs, &states))
        .transpose()
        .map_err(|error| ExecutorError::Npz(error.to_string()))?;
    let (native, step_timing) = executor.step_timed(&decodes)?;
    timing.step = step_timing;
    let started = Instant::now();
    let mut report = CaptureComparison::default();
    for (index, request) in requests.iter().enumerate() {
        compare_request(
            &executor,
            &capture,
            request,
            &native.requests[index],
            reference_outputs.as_ref().map(|outputs| &outputs[index]),
            &mut report,
        )?;
    }
    timing.comparison_seconds = started.elapsed().as_secs_f64();
    let passed = report.passed();
    report.print();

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

pub(super) fn read_requests(capture: &NpzFile) -> Result<Vec<CaptureRequest>, ExecutorError> {
    let positions = text_positions(capture)?;
    let input_streams = capture.get("input_streams")?;
    let token_count = input_streams.shape[0];
    expect_shape(input_streams, &[token_count, HC_STREAMS, HIDDEN_SIZE])?;
    let input_streams = input_streams.f32()?;
    let pending_block = capture.get("input_pending_block")?.f32()?;
    let pending_injection = capture.get("input_pending_injection")?.f32()?;
    if pending_block.len() != pending_injection.len() / HC_STREAMS
        || (!pending_block.is_empty() && pending_block.len() != token_count * HIDDEN_SIZE)
    {
        return Err(ExecutorError::Npz(
            "invalid entry pending shapes".to_owned(),
        ));
    }
    let mut requests = Vec::new();
    for group in [Group::Spec, Group::NonSpec] {
        let prefix = group.prefix();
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
            Some(capture.get("accepted_counts")?.i32()?)
        } else {
            None
        };
        let initial_mask = match capture.arrays.get("has_initial_state") {
            Some(mask) => Some(mask.bool()?),
            None => match capture.arrays.get("prefill_has_initial_state") {
                Some(mask) => Some(mask.bool()?),
                None => None,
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

fn text_positions(capture: &NpzFile) -> Result<Vec<i64>, ExecutorError> {
    let positions = capture.get("input_positions")?;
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
    fn gate(name: &str, stats: &ErrorStats) -> (usize, usize, bool) {
        let envelope = envelope(name).unwrap();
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
            && self.native.iter().all(|(name, stats)| {
                let (_, failed, p99) = Self::gate(name, stats);
                failed == 0 && p99
            })
    }

    fn print(&self) {
        for (name, native) in &self.native {
            let envelope = envelope(name).unwrap();
            let (ulp_allowed, failed, p99_pass) = Self::gate(name, native);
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
        println!("capture {}", verdict(self.passed()));
    }
}

fn compare_request(
    executor: &Layer0Executor<'_>,
    capture: &NpzFile,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    reference: Option<&RequestOutput>,
    comparison: &mut CaptureComparison,
) -> Result<(), ExecutorError> {
    let output_streams = capture.get("output_streams")?.f32()?;
    let output_block = capture.get("output_pending_block")?.f32()?;
    let output_injection = capture.get("output_pending_injection")?.f32()?;
    let captured_ids = capture.get("router_indices")?.i32()?;
    let captured_weights = capture.get("router_weights")?.f32()?;
    let captured_logits = capture.get("router_logits")?.f32()?;
    let positions = text_positions(capture)?;
    let after_conv_array = capture.get(&format!("{}_gdn_conv_after", request.group.prefix()))?;
    let after_recurrent_array =
        capture.get(&format!("{}_gdn_recurrent_after", request.group.prefix()))?;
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
    let request_ids = captured_ids_for_request(capture, request)?;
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

fn captured_ids_for_request(
    capture: &NpzFile,
    request: &CaptureRequest,
) -> Result<Vec<i32>, ExecutorError> {
    let ids = capture.get("router_indices")?.i32()?;
    let mut selected = Vec::with_capacity(request.token_indices.len() * 10);
    for &flat in &request.token_indices {
        selected.extend_from_slice(&ids[flat * 10..(flat + 1) * 10]);
    }
    Ok(selected)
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
                CaptureComparison::gate("pending_block", native).1,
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
        let limit = ENVELOPE_SCALE * envelope("router_weights").unwrap().max;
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
