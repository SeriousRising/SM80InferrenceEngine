use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::{ExecutionPackage, Tolerance};
use crate::reference::{
    RangeInput, RangeReference, RangeState, RequestInput, RequestOutput, RequestState,
};

use super::compare::{
    ENVELOPE_SCALE, Envelope, EnvelopeMode, ErrorStats, OutputComparisons, RouterException,
    UpstreamExceptions, compare_router_sets, envelope_for_mode, router_set_exception,
    selection_tie, shared_router_weights, upstream_exceptions, verdict,
};
use super::dump::{DumpCollector, DumpContext, RouterEntry, cutoff as router_cutoff};
use super::e1::{
    BenchmarkReport, PhaseTiming, benchmark_report, bf16_to_f32, expect_shape, f32_to_bf16,
};
use super::npz::NpzFile;
use super::qsa::{COMPRESS_RATIO, INDEX_DIM, RING, SELECTION_STRIDE};
use super::{
    CONV_DIM, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE, HcKernels,
    InitialState, Layer0Executor, LayerInjection, LayerState, PLE_STATE_LEN, PendingInput, QSA_ROW,
    QsaHistory, RECURRENT_STATE_ELEMENTS, RequestOutput as NativeRequestOutput, StepOutput,
};

/// Array-name prefix of one layer in a capture: layer 0 is unprefixed, layer L uses
/// `layerLL_` (patches/vllm/capture/models/qwen4_exp/nvidia/layer0_capture.py, Unit R).
pub(super) fn layer_prefix(layer: u32) -> String {
    if layer == 0 {
        String::new()
    } else {
        format!("layer{layer:02}_")
    }
}

/// `{prefix}{name}`; layers above zero never fall back to layer 0's arrays.
fn layer_array<'a>(
    capture: &'a NpzFile,
    prefix: &str,
    name: &str,
) -> Result<&'a super::npz::NpyArray, ExecutorError> {
    capture.get(&format!("{prefix}{name}"))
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
    /// This layer's captured per-token entry pending (block `[tokens, hidden]`,
    /// injection `[tokens, streams]` flattened); None when the capture has none.
    /// Feeds the isolated step; `state.pending_*` keeps only the first token.
    pending_tokens: Option<(Vec<f32>, Vec<f32>)>,
}

impl CaptureRequest {
    /// A request seen only through its layer-boundary arrays (replay of light layers).
    pub(super) fn boundary(token_indices: Vec<usize>, position: i64) -> Self {
        Self {
            group: Group::Spec,
            request: 0,
            accepted: 0,
            input: RequestInput {
                tokens: token_indices.len(),
                streams: Vec::new(),
            },
            token_indices,
            state: RequestState {
                conv_history: Vec::new(),
                recurrent: Vec::new(),
                position,
                pending_block: None,
                pending_injection: None,
            },
            pending_tokens: None,
        }
    }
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
    let mapped = crate::host_tensors::MappedFile::open(package_path).map_err(|source| {
        ExecutorError::Io {
            path: package_path.to_owned(),
            source,
        }
    })?;
    let package_bytes = mapped.bytes();
    timing.package_read_seconds = started.elapsed().as_secs_f64();
    let (options, host_seconds) = super::open_host_tensors(package_bytes, options)?;
    timing.host_table_seconds = host_seconds;
    let (executor, load_timing) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(package_bytes)?,
        kernels_dir,
        &options,
    )?;
    let validated = ExecutionPackage::parse(package_bytes)?.validate()?;
    // shortcut: the Rust reference has no QSA layer, so it covers only the GDN layers before the
    // first QSA layer; the QSA layer's envelope comes from tools/compare_layer0.py.
    let gdn_prefix = executor.layer_kinds().take_while(|qsa| !qsa).count();
    let reference = RangeReference::for_layers(
        &validated,
        options.host_tensors.clone(),
        &executor.layers()[..gdn_prefix],
    )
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

pub struct GraphParityReport {
    pub steps_compared: usize,
    /// Steps the graph executor ran as one `cuGraphLaunch`.
    pub replay_steps: usize,
    /// First bit difference between eager and graph outputs, when any.
    pub first_difference: Option<String>,
}

/// `--compare-eager`: the same capture step on two identically initialized executors,
/// one eager and one with CUDA graphs, stepped and committed in lockstep. Every step's
/// outputs must match bit-for-bit, and the run only proves replay when at least two
/// steps actually replayed (the first step of a bucket executes eagerly and captures).
pub fn run_capture_graph_parity(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
    options: &ExecutorOptions,
) -> Result<GraphParityReport, ExecutorError> {
    let package_path = package_path.as_ref();
    let package_bytes = std::fs::read(package_path).map_err(|source| ExecutorError::Io {
        path: package_path.to_owned(),
        source,
    })?;
    let (options, _) = super::open_host_tensors(&package_bytes, options)?;
    let mut eager_options = options.clone();
    eager_options.cuda_graph = false;
    let mut graph_options = options.clone();
    graph_options.cuda_graph = true;
    let (eager, _) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        &kernels_dir,
        &eager_options,
    )?;
    let (graph, _) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        &kernels_dir,
        &graph_options,
    )?;
    graph_parity_with_executors(eager, graph, capture_dir.as_ref(), step)
}

pub struct HcParityReport {
    pub steps_compared: usize,
    /// First bit difference between legacy and fused-exact outputs, when any.
    pub first_difference: Option<String>,
}

/// `--compare-hc-legacy`: run one capture step through the legacy and fused-exact
/// AOT kernel sequences and compare every native output bit-for-bit.
pub fn run_capture_hc_parity(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
    options: &ExecutorOptions,
) -> Result<HcParityReport, ExecutorError> {
    let package_path = package_path.as_ref();
    let package_bytes = std::fs::read(package_path).map_err(|source| ExecutorError::Io {
        path: package_path.to_owned(),
        source,
    })?;
    let (options, _) = super::open_host_tensors(&package_bytes, options)?;
    let legacy_options = ExecutorOptions {
        hc_kernels: HcKernels::Legacy,
        cuda_graph: false,
        ..options.clone()
    };
    let fused_options = ExecutorOptions {
        hc_kernels: HcKernels::FusedExact,
        cuda_graph: false,
        ..options
    };
    let (legacy, _) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        &kernels_dir,
        &legacy_options,
    )?;
    let (fused, _) = Layer0Executor::load_with_options(
        ctx,
        ExecutionPackage::parse(&package_bytes)?,
        &kernels_dir,
        &fused_options,
    )?;
    hc_parity_with_executors(legacy, fused, capture_dir.as_ref(), step)
}

pub(super) fn hc_parity_with_executors(
    mut legacy: Layer0Executor<'_>,
    mut fused: Layer0Executor<'_>,
    capture_dir: &Path,
    step: &str,
) -> Result<HcParityReport, ExecutorError> {
    let legacy_decodes = prepare_decodes(&mut legacy, capture_dir, step)?;
    let fused_decodes = prepare_decodes(&mut fused, capture_dir, step)?;
    let legacy_output = legacy.step(&legacy_decodes)?;
    let fused_output = fused.step(&fused_decodes)?;
    Ok(HcParityReport {
        steps_compared: 1,
        first_difference: super::outputs_first_bit_difference(&legacy_output, &fused_output),
    })
}

#[cfg(test)]
pub(super) fn run_capture_graph_parity_without_reference(
    ctx: &Context,
    package_bytes: &[u8],
    kernels_dir: impl AsRef<Path>,
    capture_dir: impl AsRef<Path>,
    step: &str,
    options: &ExecutorOptions,
) -> Result<GraphParityReport, ExecutorError> {
    let mut eager_options = options.clone();
    eager_options.cuda_graph = false;
    let mut graph_options = options.clone();
    graph_options.cuda_graph = true;
    let (eager, _) = Layer0Executor::load_timed_impl(
        ctx,
        ExecutionPackage::parse(package_bytes)?,
        kernels_dir.as_ref(),
        false,
        &eager_options,
    )?;
    let (graph, _) = Layer0Executor::load_timed_impl(
        ctx,
        ExecutionPackage::parse(package_bytes)?,
        kernels_dir.as_ref(),
        false,
        &graph_options,
    )?;
    graph_parity_with_executors(eager, graph, capture_dir.as_ref(), step)
}

fn graph_parity_with_executors(
    mut eager: Layer0Executor<'_>,
    mut graph: Layer0Executor<'_>,
    capture_dir: &Path,
    step: &str,
) -> Result<GraphParityReport, ExecutorError> {
    let eager_decodes = prepare_decodes(&mut eager, capture_dir, step)?;
    let graph_decodes = prepare_decodes(&mut graph, capture_dir, step)?;
    let mut report = GraphParityReport {
        steps_compared: 0,
        replay_steps: 0,
        first_difference: None,
    };
    for _ in 0..8 {
        let eager_output = eager.step(&eager_decodes)?;
        let (graph_output, timing) = graph.step_timed(&graph_decodes)?;
        report.steps_compared += 1;
        if timing.graph.replay {
            report.replay_steps += 1;
        }
        if let Some(found) = super::outputs_first_bit_difference(&eager_output, &graph_output) {
            report.first_difference = Some(found);
            return Ok(report);
        }
        for (eager_decode, graph_decode) in eager_decodes.iter().zip(&graph_decodes) {
            let tokens = eager_decode.token_count();
            eager.commit(eager_decode.request, tokens - 1)?;
            graph.commit(graph_decode.request, tokens - 1)?;
        }
        if report.replay_steps >= 2 {
            break;
        }
    }
    Ok(report)
}

/// Capture-step setup shared with `run_with_executor`'s first half: acquires and
/// initializes one executor request per captured request and returns its decodes.
fn prepare_decodes(
    executor: &mut Layer0Executor<'_>,
    capture_dir: &Path,
    step: &str,
) -> Result<Vec<DecodeRequest>, ExecutorError> {
    if step.is_empty() || step.contains(['/', '\\', '\0']) || step == "." || step == ".." {
        return Err(ExecutorError::Npz("invalid capture step name".to_owned()));
    }
    let capture = NpzFile::read(capture_dir.join(format!("{step}.npz")))?;
    let layers = executor.layers().to_vec();
    let kinds: Vec<bool> = executor.layer_kinds().collect();
    if kinds[0] {
        return Err(ExecutorError::Npz(
            "capture mode needs a GDN layer first; its metadata describes the requests".to_owned(),
        ));
    }
    let prefixes: Vec<String> = layers.iter().map(|&layer| layer_prefix(layer)).collect();
    let mut per_layer: Vec<Vec<CaptureRequest>> = Vec::with_capacity(layers.len());
    for (prefix, &qsa) in prefixes.iter().zip(&kinds) {
        per_layer.push(if qsa {
            read_qsa_requests(&capture, prefix, &per_layer[0])?
        } else {
            read_requests(&capture, prefix)?
        });
    }
    let histories = prefixes
        .iter()
        .zip(&kinds)
        .zip(&per_layer)
        .map(|((prefix, &qsa), requests)| {
            if !qsa {
                return Ok(None);
            }
            if requests.len() != 1 {
                return Err(ExecutorError::Npz(
                    "QSA history rebuild supports single-request captures".to_owned(),
                ));
            }
            read_qsa_history(capture_dir, step, prefix, requests[0].state.position).map(Some)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let requests = &per_layer[0];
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
                    .zip(&histories)
                    .map(|(layer, history)| LayerState {
                        conv_history_bf16: layer[index]
                            .state
                            .conv_history
                            .iter()
                            .copied()
                            .map(f32_to_bf16)
                            .collect(),
                        recurrent_f32: layer[index].state.recurrent.clone(),
                        qsa: history.clone(),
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
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        });
    }
    Ok(decodes)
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
    // The envelopes are measured on decode steps only (revision 2026-11-02-TIES).
    if step_order(step).is_none_or(|(decode, _)| !decode) {
        return Err(ExecutorError::Npz(format!(
            "capture mode gates decode steps only, not {step}"
        )));
    }
    let capture = NpzFile::read(capture_dir.join(format!("{step}.npz")))?;
    let mut dump = executor
        .dump_worst()
        .map(|(_, top)| DumpCollector::new(top));
    let layers = executor.layers().to_vec();
    let kinds: Vec<bool> = executor.layer_kinds().collect();
    if kinds[0] {
        return Err(ExecutorError::Npz(
            "capture mode needs a GDN layer first; its metadata describes the requests".to_owned(),
        ));
    }
    let prefixes: Vec<String> = layers.iter().map(|&layer| layer_prefix(layer)).collect();
    // Requests of every layer, in the same group/request order (one metadata builder per step).
    let mut per_layer: Vec<Vec<CaptureRequest>> = Vec::with_capacity(layers.len());
    for (prefix, &qsa) in prefixes.iter().zip(&kinds) {
        per_layer.push(if qsa {
            read_qsa_requests(&capture, prefix, &per_layer[0])?
        } else {
            read_requests(&capture, prefix)?
        });
    }
    let histories = prefixes
        .iter()
        .zip(&kinds)
        .zip(&per_layer)
        .map(|((prefix, &qsa), requests)| {
            if !qsa {
                return Ok(None);
            }
            // shortcut: positions identify rows only for one request; multi-request captures
            // need slot mapping through the block tables.
            if requests.len() != 1 {
                return Err(ExecutorError::Npz(
                    "QSA history rebuild supports single-request captures".to_owned(),
                ));
            }
            read_qsa_history(capture_dir, step, prefix, requests[0].state.position).map(Some)
        })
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
    // Initial states are kept: the chained run re-initializes from them after the
    // isolated run commits, so both runs start from the captured `*_before` states.
    let mut initials = Vec::with_capacity(requests.len());
    let mut decodes = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let handle = executor.acquire()?;
        initials.push(InitialState {
            layers: per_layer
                .iter()
                .zip(&histories)
                .map(|(layer, history)| LayerState {
                    conv_history_bf16: layer[index]
                        .state
                        .conv_history
                        .iter()
                        .copied()
                        .map(f32_to_bf16)
                        .collect(),
                    recurrent_f32: layer[index].state.recurrent.clone(),
                    qsa: history.clone(),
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
        });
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
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        });
    }
    for (decode, initial) in decodes.iter().zip(&initials) {
        executor.initialize(decode.request, initial)?;
    }
    let injections = layer_injections(&per_layer[1..])?;
    let reference_outputs = match reference.filter(|model| !model.layers.is_empty()) {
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
                    layers: per_layer[..model.layers.len()]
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
            let teacher_force = (0..model.layers.len())
                .map(|position| {
                    let captured = capture
                        .get(&format!("{}router_indices", prefixes[position]))?
                        .i32()?;
                    Ok(per_layer[position]
                        .iter()
                        .map(|request| {
                            request
                                .token_indices
                                .iter()
                                .flat_map(|&flat| captured[flat * 10..(flat + 1) * 10].to_vec())
                                .collect()
                        })
                        .collect::<Vec<Vec<i32>>>())
                })
                .collect::<Result<Vec<Vec<Vec<i32>>>, ExecutorError>>()?;
            let teacher_logits = (0..model.layers.len())
                .map(|position| {
                    let captured = capture
                        .get(&format!("{}router_logits", prefixes[position]))?
                        .f32()?;
                    Ok(per_layer[position]
                        .iter()
                        .map(|request| {
                            request
                                .token_indices
                                .iter()
                                .flat_map(|&flat| captured[flat * 512..(flat + 1) * 512].to_vec())
                                .collect()
                        })
                        .collect::<Vec<Vec<f32>>>())
                })
                .collect::<Result<Vec<Vec<Vec<f32>>>, ExecutorError>>()?;
            Some(
                model
                    .run_decode_step_with_teacher_force(
                        &inputs,
                        &states,
                        &teacher_force,
                        &teacher_logits,
                    )
                    .map_err(|error| ExecutorError::Npz(error.to_string()))?,
            )
        }
        None => None,
    };
    // Acceptance gate: the isolated run, every layer fed vLLM's captured inputs for
    // that layer. A single-layer range has nothing to inject, so it gates once.
    // The teacher-forced reference is chained, so it only accompanies the chained run.
    let single = layers.len() == 1;
    let (native, step_timing) = if single {
        executor.step_timed(&decodes)?
    } else {
        executor.step_isolated_timed(&decodes, &injections)?
    };
    timing.step = step_timing;
    let started = Instant::now();
    let mut passed = compare_step(
        &executor,
        &capture,
        &prefixes,
        &layers,
        &kinds,
        &per_layer,
        &ple,
        &native,
        if single {
            reference_outputs.as_ref()
        } else {
            None
        },
        if single {
            EnvelopeMode::Chained
        } else {
            EnvelopeMode::Isolated
        },
        None,
        step,
        dump.as_mut(),
    )?;
    commit_decodes(&mut executor, &decodes)?;
    if !single {
        // Drift report: the chained run from the same captured states. A request's
        // layers downstream of a native router exception are reported
        // but not gated: the different expert set, not kernel error, drives them.
        for (decode, initial) in decodes.iter().zip(&initials) {
            executor.initialize(decode.request, initial)?;
        }
        let (chained, _) = executor.step_timed(&decodes)?;
        let exceptions = prefixes
            .iter()
            .enumerate()
            .map(|(position, prefix)| {
                per_layer[position]
                    .iter()
                    .enumerate()
                    .map(|(index, request)| {
                        let native = &chained.layers[position].requests[index];
                        let captured = capture.get(&format!("{prefix}router_indices"))?.i32()?;
                        let ids: Vec<i32> = request
                            .token_indices
                            .iter()
                            .flat_map(|&flat| captured[flat * 10..(flat + 1) * 10].to_vec())
                            .collect();
                        let logits = executor.router_logits_for_mismatches(
                            layers[position],
                            native,
                            &ids,
                            10,
                        )?;
                        native_exceptions(&capture, prefix, request, native, &logits, None)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let upstream = upstream_exceptions(&exceptions, &layers);
        passed &= compare_step(
            &executor,
            &capture,
            &prefixes,
            &layers,
            &kinds,
            &per_layer,
            &ple,
            &chained,
            reference_outputs.as_ref(),
            EnvelopeMode::Chained,
            Some(&upstream),
            step,
            dump.as_mut(),
        )?;
        commit_decodes(&mut executor, &decodes)?;
    }
    timing.comparison_seconds = started.elapsed().as_secs_f64();
    if let (Some(collector), Some((directory, _))) = (&dump, executor.dump_worst()) {
        let path = collector.write(directory)?;
        println!(
            "dump-worst {} entries={} router={}",
            path.display(),
            collector.entry_count(),
            collector.router_count()
        );
    }
    if !single {
        println!("capture-range {}", verdict(passed));
    }
    let mut benchmark = None;
    if benchmark_steps > 0 {
        let mut steps = Vec::with_capacity(benchmark_steps);
        for _ in 0..benchmark_steps {
            steps.push(executor.bench_step(&decodes)?);
            commit_decodes(&mut executor, &decodes)?;
        }
        benchmark = Some(benchmark_report(steps));
    }
    Ok(CaptureReport {
        passed,
        timing,
        benchmark,
    })
}

fn commit_decodes(
    executor: &mut Layer0Executor<'_>,
    decodes: &[DecodeRequest],
) -> Result<(), ExecutorError> {
    for decode in decodes {
        let tokens = decode.token_count();
        executor.commit(decode.request, tokens - 1)?;
    }
    Ok(())
}

/// Isolated-step injections of layers after the first, from their captured inputs.
fn layer_injections(layers: &[Vec<CaptureRequest>]) -> Result<Vec<LayerInjection>, ExecutorError> {
    layers
        .iter()
        .map(|requests| {
            let convert = |values: &[f32]| values.iter().copied().map(f32_to_bf16).collect();
            let pending = requests
                .iter()
                .map(|request| request.pending_tokens.is_some());
            let (block, injection) = if pending.clone().all(|flag| flag) {
                (
                    Some(
                        requests
                            .iter()
                            .map(|request| convert(&request.pending_tokens.as_ref().unwrap().0))
                            .collect(),
                    ),
                    Some(
                        requests
                            .iter()
                            .map(|request| convert(&request.pending_tokens.as_ref().unwrap().1))
                            .collect(),
                    ),
                )
            } else if pending.clone().all(|flag| !flag) {
                (None, None)
            } else {
                return Err(ExecutorError::Npz(
                    "capture layer mixes requests with and without entry pending".to_owned(),
                ));
            };
            Ok(LayerInjection {
                streams_bf16: requests
                    .iter()
                    .map(|request| convert(&request.input.streams))
                    .collect(),
                pending_block_bf16: block,
                pending_injection_bf16: injection,
            })
        })
        .collect()
}

/// Per-token native router and reference-allowed QSA selection-tie exceptions.
pub(super) fn native_exceptions(
    capture: &NpzFile,
    layer: &str,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    native_logits: &[f32],
    selection_ties: Option<&BTreeMap<i64, BTreeSet<usize>>>,
) -> Result<Vec<bool>, ExecutorError> {
    let captured_ids = capture.get(&format!("{layer}router_indices"))?.i32()?;
    let captured_logits = capture.get(&format!("{layer}router_logits"))?.f32()?;
    let tokens = request.token_indices.len();
    let request_ids: Vec<i32> = request
        .token_indices
        .iter()
        .flat_map(|&flat| captured_ids[flat * 10..(flat + 1) * 10].to_vec())
        .collect();
    let request_logits: Vec<f32> = request
        .token_indices
        .iter()
        .flat_map(|&flat| captured_logits[flat * 512..(flat + 1) * 512].to_vec())
        .collect();
    let mut exceptions = compare_router_sets(
        &native.router_indices[..tokens * 10],
        &request_ids,
        Some(native_logits),
        Some(&request_logits),
        10,
        &mut OutputComparisons::default(),
    );
    let Some(selected) = capture.arrays.get(&format!("{layer}qsa_selected")) else {
        return Ok(exceptions);
    };
    let selected = selected.i32()?;
    let as_set = |positions: &[i32]| {
        let mut valid: Vec<i32> = positions.iter().copied().filter(|&p| p >= 0).collect();
        valid.sort_unstable();
        valid.dedup();
        valid
    };
    for (token, exception) in exceptions.iter_mut().enumerate() {
        let flat = request.token_indices[token];
        let expected = &selected[flat * SELECTION_STRIDE..(flat + 1) * SELECTION_STRIDE];
        let actual = &native.snapshots[token].qsa_selection;
        if as_set(expected) != as_set(actual) {
            let snapshot = &native.snapshots[token];
            let complete_blocks =
                usize::try_from(snapshot.position + 1).unwrap_or(0) / COMPRESS_RATIO;
            if selection_tie(
                actual,
                expected,
                complete_blocks,
                selection_ties.and_then(|ties| ties.get(&snapshot.position)),
                COMPRESS_RATIO,
            ) {
                *exception = true;
            }
        }
    }
    Ok(exceptions)
}

/// Compares one native step against the capture under `mode`'s envelopes. Requests
/// with an upstream exception (`upstream[position][request]`) are skipped, not gated.
#[allow(clippy::too_many_arguments)]
fn compare_step(
    executor: &Layer0Executor<'_>,
    capture: &NpzFile,
    prefixes: &[String],
    layers: &[u32],
    kinds: &[bool],
    per_layer: &[Vec<CaptureRequest>],
    ple: &Option<CapturePle>,
    native: &StepOutput,
    reference_outputs: Option<&Vec<Vec<RequestOutput>>>,
    mode: EnvelopeMode,
    upstream: Option<&UpstreamExceptions>,
    step_name: &str,
    mut dump: Option<&mut DumpCollector>,
) -> Result<bool, ExecutorError> {
    let mut passed = true;
    let single = layers.len() == 1;
    for (position, prefix) in prefixes.iter().enumerate() {
        let skipped = |index: usize| upstream.and_then(|rows| rows[position][index]);
        let mut report = CaptureComparison {
            layer: layers[position],
            qsa: kinds[position],
            mode,
            ..CaptureComparison::default()
        };
        for (index, request) in per_layer[position].iter().enumerate() {
            if skipped(index).is_some() {
                continue;
            }
            compare_request(
                executor,
                capture,
                prefix,
                request,
                &native.layers[position].requests[index],
                reference_outputs
                    .and_then(|outputs| outputs.get(position))
                    .map(|outputs| &outputs[index]),
                None,
                &mut report,
                true,
                dump.as_deref_mut()
                    .map(|collector| DumpContext {
                        collector,
                        chunk: None,
                        step: step_name.to_owned(),
                        mode: mode.label().to_owned(),
                        layer: layers[position],
                    })
                    .as_mut(),
            )?;
        }
        if !single {
            println!("layer {} {}", layers[position], mode.label());
        }
        if let (Some(ple), Some((layer, host))) = (&ple, executor.ple_host())
            && layer == layers[position]
        {
            report.ple_lookup = Some(ple.lookup_mismatches(host)?);
            let tolerance = executor.tolerance("gdn_conv").unwrap();
            let size = PLE_WIDTH * PLE_STATE_LEN;
            for (index, request) in per_layer[position].iter().enumerate() {
                if skipped(index).is_some() {
                    continue;
                }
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
        let mut noted = Vec::new();
        for index in 0..per_layer[position].len() {
            if let Some((layer, token)) = skipped(index)
                && !noted.contains(&(layer, token))
            {
                noted.push((layer, token));
                println!("chained: skipped (upstream tie at layer {layer} token {token})");
            }
        }
    }
    Ok(passed)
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
            Group::Spec => request.accepted.checked_sub(1).ok_or_else(|| {
                ExecutorError::Npz("speculative accepted_counts must be positive".to_owned())
            })?,
            Group::NonSpec => 0,
        };
        let before = row(before)?;
        let after = row(after)?;
        let tokens = request.token_indices.len();
        let window_at = |values: &[f32], start: usize| -> Result<Vec<f32>, ExecutorError> {
            if start + PLE_STATE_LEN > window {
                return Err(ExecutorError::Npz(
                    "PLE short-conv window is out of range".to_owned(),
                ));
            }
            let mut history = vec![0.0; PLE_WIDTH * PLE_STATE_LEN];
            for channel in 0..PLE_WIDTH {
                for column in 0..PLE_STATE_LEN {
                    history[channel * PLE_STATE_LEN + column] =
                        values[channel * window + start + column];
                }
            }
            Ok(history)
        };
        result.histories.push(window_at(&before, offset)?);
        result.after.push(
            (0..tokens)
                .map(|token| match request.group {
                    Group::Spec => window_at(&after, token),
                    Group::NonSpec => window_at(&after, 0),
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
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
            let pending_tokens = (!pending_block.is_empty()).then(|| {
                let mut blocks = Vec::with_capacity(tokens * HIDDEN_SIZE);
                let mut injections = Vec::with_capacity(tokens * HC_STREAMS);
                for &token in &token_indices {
                    blocks.extend_from_slice(
                        &pending_block[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE],
                    );
                    injections.extend_from_slice(
                        &pending_injection[token * HC_STREAMS..(token + 1) * HC_STREAMS],
                    );
                }
                (blocks, injections)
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
                pending_tokens,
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

/// A QSA layer's requests: the first layer's request grouping (QSA metadata has no spec/non-spec
/// split) with this layer's own input streams and positions.
fn read_qsa_requests(
    capture: &NpzFile,
    layer: &str,
    template: &[CaptureRequest],
) -> Result<Vec<CaptureRequest>, ExecutorError> {
    let positions = text_positions(capture, layer)?;
    let input_streams = layer_array(capture, layer, "input_streams")?;
    expect_shape(input_streams, &[positions.len(), HC_STREAMS, HIDDEN_SIZE])?;
    let input_streams = input_streams.f32()?;
    let pending_block = layer_array(capture, layer, "input_pending_block")?.f32()?;
    let pending_injection = layer_array(capture, layer, "input_pending_injection")?.f32()?;
    if pending_block.len() / HIDDEN_SIZE != pending_injection.len() / HC_STREAMS
        || (!pending_block.is_empty() && pending_block.len() != positions.len() * HIDDEN_SIZE)
    {
        return Err(ExecutorError::Npz(
            "invalid entry pending shapes".to_owned(),
        ));
    }
    let width = HC_STREAMS * HIDDEN_SIZE;
    Ok(template
        .iter()
        .map(|request| {
            let first = request.token_indices[0];
            let streams = request
                .token_indices
                .iter()
                .flat_map(|&token| input_streams[token * width..(token + 1) * width].to_vec())
                .collect();
            let pending_tokens = (!pending_block.is_empty()).then(|| {
                let mut blocks = Vec::with_capacity(request.token_indices.len() * HIDDEN_SIZE);
                let mut injections = Vec::with_capacity(request.token_indices.len() * HC_STREAMS);
                for &token in &request.token_indices {
                    blocks.extend_from_slice(
                        &pending_block[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE],
                    );
                    injections.extend_from_slice(
                        &pending_injection[token * HC_STREAMS..(token + 1) * HC_STREAMS],
                    );
                }
                (blocks, injections)
            });
            CaptureRequest {
                group: request.group,
                request: request.request,
                accepted: request.accepted,
                token_indices: request.token_indices.clone(),
                input: RequestInput {
                    tokens: request.token_indices.len(),
                    streams,
                },
                state: RequestState {
                    conv_history: Vec::new(),
                    recurrent: Vec::new(),
                    position: positions[first] - 1,
                    pending_block: None,
                    pending_injection: None,
                },
                pending_tokens,
            }
        })
        .collect())
}

/// Order of a capture step: prefills before decodes, then by index.
fn step_order(name: &str) -> Option<(bool, u64)> {
    let (kind, index) = name.rsplit_once('_')?;
    let decode = match kind {
        "prefill" => false,
        "decode" => true,
        _ => return None,
    };
    Some((decode, index.parse().ok()?))
}

/// The QSA layer's caches before `step`, rebuilt from the rows every earlier step wrote (the
/// capture records only each step's written rows; tools/compare_qsa.py `CapturedHistory`).
/// Fails unless every position, compressed block and open-group ring row the step reads is known.
/// `position` is the last position before the step.
pub(super) fn read_qsa_history(
    capture_dir: &Path,
    step: &str,
    layer: &str,
    position: i64,
) -> Result<QsaHistory, ExecutorError> {
    let invalid = |reason: String| ExecutorError::Npz(reason);
    let current = step_order(step).ok_or_else(|| invalid(format!("unknown step name {step}")))?;
    let before = usize::try_from(position + 1)
        .map_err(|_| invalid("negative QSA history position".to_owned()))?;
    let mut earlier = Vec::new();
    for entry in std::fs::read_dir(capture_dir).map_err(|source| ExecutorError::Io {
        path: capture_dir.to_owned(),
        source,
    })? {
        let path = entry
            .map_err(|source| ExecutorError::Io {
                path: capture_dir.to_owned(),
                source,
            })?
            .path();
        if path.extension().is_some_and(|extension| extension == "npz")
            && let Some(order) = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .and_then(step_order)
            && order < current
        {
            earlier.push((order, path));
        }
    }
    earlier.sort();
    // Chunked prefill writes one file per pass; a gap in their indices means a whole
    // chunk of history is absent, which no later step can repair.
    for (expected, index) in earlier
        .iter()
        .filter(|((decode, _), _)| !decode)
        .map(|((_, index), _)| *index)
        .enumerate()
    {
        if index != expected as u64 {
            return Err(invalid(format!(
                "missing prefill chunk prefill_{expected:06} before {step}: \
                 prefill chunks are not contiguous (found prefill_{index:06})"
            )));
        }
    }
    let mut key = vec![0; before * QSA_ROW];
    let mut value = vec![0; before * QSA_ROW];
    let mut compressed = vec![0; before / COMPRESS_RATIO * INDEX_DIM];
    let mut ring = vec![0; RING * INDEX_DIM];
    let mut kv_known = vec![false; before];
    let mut block_known = vec![false; before / COMPRESS_RATIO];
    let mut ring_position = [-1_i64; RING];
    // Prefill chunks must partition the prompt positions in order; the first decode
    // step starts where the last chunk ended.
    let mut prefill_chunks = 0_u64;
    let mut next_prefill_position: Option<i64> = None;
    let mut saw_decode = false;
    for ((decode, _), path) in &earlier {
        let file = NpzFile::read(path)?;
        let array = |name: &str| file.get(&format!("{layer}qsa_{name}"));
        if array("main_query_start_loc")?.len() != 2 {
            return Err(invalid(format!(
                "{}: QSA history rebuild supports single-request captures",
                path.display()
            )));
        }
        let positions = text_positions(&file, layer)?;
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default();
        if positions.is_empty() || positions.iter().any(|&position| position < 0) {
            return Err(invalid(format!("{stem}: invalid QSA history positions")));
        }
        if !decode {
            if positions.windows(2).any(|pair| pair[1] != pair[0] + 1) {
                return Err(invalid(format!(
                    "{stem}: prefill positions are not contiguous within the chunk"
                )));
            }
            if let Some(expected) = next_prefill_position
                && positions[0] != expected
            {
                return Err(invalid(format!(
                    "{stem}: prefill positions are not contiguous with the previous chunk \
                     (expected first position {expected}, found {})",
                    positions[0]
                )));
            }
            next_prefill_position = Some(positions[positions.len() - 1] + 1);
            prefill_chunks += 1;
        } else if !saw_decode {
            saw_decode = true;
            if let Some(expected) = next_prefill_position
                && positions[0] != expected
            {
                return Err(invalid(format!(
                    "missing prefill chunk prefill_{prefill_chunks:06} before {step}: \
                     prefill positions end at {expected} but {stem} starts at {}",
                    positions[0]
                )));
            }
        }
        let rows = |mapping: &str, rows: &str, width: usize| {
            written_rows(&file, layer, mapping, rows, width, &positions)
        };
        let keys = rows("main_slot_mapping", "kv_written_key", QSA_ROW)?;
        let values = rows("main_slot_mapping", "kv_written_value", QSA_ROW)?;
        for ((position, key_row), (_, value_row)) in keys.into_iter().zip(values) {
            if position < before {
                key[position * QSA_ROW..(position + 1) * QSA_ROW].copy_from_slice(&key_row);
                value[position * QSA_ROW..(position + 1) * QSA_ROW].copy_from_slice(&value_row);
                kv_known[position] = true;
            }
        }
        for (position, row) in rows("raw_slot_mapping", "raw_key_written", INDEX_DIM)? {
            let slot = position % RING;
            ring[slot * INDEX_DIM..(slot + 1) * INDEX_DIM].copy_from_slice(&row);
            ring_position[slot] = position as i64;
        }
        for (position, row) in rows(
            "compressed_slot_mapping",
            "compressed_key_written",
            INDEX_DIM,
        )? {
            let block = position / COMPRESS_RATIO;
            if block < block_known.len() {
                compressed[block * INDEX_DIM..(block + 1) * INDEX_DIM].copy_from_slice(&row);
                block_known[block] = true;
            }
        }
    }
    // The current step is the first decode: its first position must continue the
    // last prefill chunk, or a trailing chunk was never recorded.
    if !saw_decode
        && let Some(expected) = next_prefill_position
        && expected != before as i64
    {
        return Err(invalid(format!(
            "missing prefill chunk prefill_{prefill_chunks:06} before {step}: \
             prefill positions end at {expected} but {step} starts at {before}"
        )));
    }
    let open = before - before % COMPRESS_RATIO..before;
    if let Some(missing) = kv_known.iter().position(|known| !known) {
        return Err(invalid(format!(
            "earlier capture steps do not cover the QSA history before {step}: \
             missing KV position {missing}"
        )));
    }
    if let Some(missing) = block_known.iter().position(|known| !known) {
        return Err(invalid(format!(
            "earlier capture steps do not cover the QSA history before {step}: \
             missing compressed block {missing}"
        )));
    }
    if let Some(missing) = open
        .clone()
        .find(|&position| ring_position[position % RING] != position as i64)
    {
        return Err(invalid(format!(
            "earlier capture steps do not cover the QSA history before {step}: \
             missing raw-key ring position {missing}"
        )));
    }
    Ok(QsaHistory {
        key_bf16: key,
        value_bf16: value,
        ring_bf16: ring,
        compressed_bf16: compressed,
    })
}

/// `(position, BF16 row)` for each token whose `{layer}qsa_{mapping}` slot was written, in
/// token order; `rows` holds only the written rows.
fn written_rows(
    file: &NpzFile,
    layer: &str,
    mapping: &str,
    rows: &str,
    width: usize,
    positions: &[i64],
) -> Result<Vec<(usize, Vec<u16>)>, ExecutorError> {
    let mapping = file.get(&format!("{layer}qsa_{mapping}"))?.integers()?;
    let rows = file.get(&format!("{layer}qsa_{rows}"))?.f32()?;
    let tokens: Vec<_> = (0..mapping.len())
        .filter(|&token| mapping[token] >= 0)
        .collect();
    if rows.len() != tokens.len() * width {
        return Err(ExecutorError::Npz(
            "written QSA rows do not match the slot mapping".to_owned(),
        ));
    }
    Ok(tokens
        .into_iter()
        .zip(rows.chunks(width))
        .map(|(token, row)| {
            (
                positions[token] as usize,
                row.iter().copied().map(f32_to_bf16).collect(),
            )
        })
        .collect())
}

/// QSA diagnostics of one request: gated attention, written K/V rows and the exact selection.
fn compare_qsa(
    executor: &Layer0Executor<'_>,
    capture: &NpzFile,
    layer: &str,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    selection_ties: Option<&BTreeMap<i64, BTreeSet<usize>>>,
    comparison: &mut CaptureComparison,
) -> Result<(), ExecutorError> {
    let array = |name: &str| capture.get(&format!("{layer}qsa_{name}"));
    let gated = array("attn_output")?.f32()?;
    let selected = array("selected")?.i32()?;
    let mapping = array("main_slot_mapping")?.integers()?;
    let keys = array("kv_written_key")?.f32()?;
    let values = array("kv_written_value")?.f32()?;
    let attention = executor.tolerance("qsa_attention").unwrap();
    let layer_output = executor.tolerance("layer_output").unwrap();
    let width = super::qsa::ATTENTION_WIDTH;
    for (token, &flat) in request.token_indices.iter().enumerate() {
        let snapshot = &native.snapshots[token];
        for (index, &captured) in gated[flat * width..(flat + 1) * width].iter().enumerate() {
            comparison.record(
                "qsa_attention",
                bf16_to_f32(snapshot.qsa_gated_bf16[index]),
                None,
                captured,
                attention,
            );
        }
        // vLLM lists selected positions in top-k order past 2,048; compare sets, with
        // exceptions only inside the NumPy reference's exact cutoff-tie set.
        let as_set = |positions: &[i32]| {
            let mut valid: Vec<i32> = positions.iter().copied().filter(|&p| p >= 0).collect();
            valid.sort_unstable();
            valid.dedup();
            valid
        };
        let expected = &selected[flat * SELECTION_STRIDE..(flat + 1) * SELECTION_STRIDE];
        if as_set(expected) != as_set(&snapshot.qsa_selection) {
            let complete_blocks =
                usize::try_from(snapshot.position + 1).unwrap_or(0) / COMPRESS_RATIO;
            if selection_tie(
                &snapshot.qsa_selection,
                expected,
                complete_blocks,
                selection_ties.and_then(|ties| ties.get(&snapshot.position)),
                COMPRESS_RATIO,
            ) {
                comparison.native_gates.selection_tie_exceptions += 1;
            } else {
                comparison.native_gates.selection_mismatches += 1;
            }
        }
        if mapping[flat] < 0 {
            continue;
        }
        let row = mapping[..flat].iter().filter(|&&slot| slot >= 0).count();
        for (name, captured, native) in [
            ("kv_key", &keys, &snapshot.qsa_key_bf16),
            ("kv_value", &values, &snapshot.qsa_value_bf16),
        ] {
            for (index, &value) in captured[row * QSA_ROW..(row + 1) * QSA_ROW]
                .iter()
                .enumerate()
            {
                comparison.record(name, bf16_to_f32(native[index]), None, value, layer_output);
            }
        }
    }
    Ok(())
}

pub(super) fn text_positions(capture: &NpzFile, layer: &str) -> Result<Vec<i64>, ExecutorError> {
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
pub(super) struct CaptureComparison {
    native: BTreeMap<String, ErrorStats>,
    reference: BTreeMap<String, ErrorStats>,
    native_gates: OutputComparisons,
    reference_gates: OutputComparisons,
    /// PLE layer: host n-gram id and embedding mismatches against vLLM (both must be exact).
    ple_lookup: Option<(usize, usize)>,
    /// Decoder layer whose envelope gates these outputs.
    pub(super) layer: u32,
    pub(super) qsa: bool,
    mode: EnvelopeMode,
    /// Measured envelopes that replace the built-in tables (replay mode); outputs missing from
    /// the map are unmeasured and fail.
    pub(super) envelope: Option<BTreeMap<String, Envelope>>,
}

impl CaptureComparison {
    /// A comparison gated by `envelope` instead of the built-in tables.
    pub(super) fn measured(layer: u32, qsa: bool, envelope: BTreeMap<String, Envelope>) -> Self {
        Self {
            layer,
            qsa,
            envelope: Some(envelope),
            ..Self::default()
        }
    }

    /// Replace the gating envelope (replay prefix gating selects it after measuring).
    pub(super) fn set_envelope(&mut self, envelope: BTreeMap<String, Envelope>) {
        self.envelope = Some(envelope);
    }

    fn envelope(&self, name: &str) -> Option<Envelope> {
        match &self.envelope {
            Some(table) => table.get(name).copied(),
            None => envelope_for_mode(self.mode, self.layer, name),
        }
    }

    /// The gate's max limit for one output (before the one-BF16-ulp allowance).
    pub(super) fn limit(&self, name: &str) -> Option<f64> {
        self.envelope(name)
            .map(|envelope| ENVELOPE_SCALE * envelope.max)
    }

    pub(super) fn record(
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
    pub(super) fn record_token(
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
        let Some(envelope) = self.envelope(name) else {
            return (0, stats.len().max(1), false);
        };
        let (allowed, failed) = stats.over_limit(name, ENVELOPE_SCALE * envelope.max);
        (
            allowed,
            failed,
            stats.p99_within(ENVELOPE_SCALE * envelope.p99),
        )
    }

    pub(super) fn has_outputs(&self) -> bool {
        !self.native.is_empty()
    }

    pub(super) fn passed(&self) -> bool {
        self.native_gates.router_mismatches == 0
            && self.native_gates.position_mismatches == 0
            && self.native_gates.selection_mismatches == 0
            && self.ple_lookup.is_none_or(|lookup| lookup == (0, 0))
            && self.native.iter().all(|(name, stats)| {
                let (_, failed, p99) = self.gate(name, stats);
                failed == 0 && p99
            })
    }

    pub(super) fn print(&self) {
        for (name, native) in &self.native {
            let envelope = self.envelope(name).unwrap_or(Envelope {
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
            "layer={} native router_indices mismatches={} tie_exceptions={} near_tie_exceptions={} rounding_swap_exceptions={} positions_mismatches={} {}",
            self.layer,
            self.native_gates.router_mismatches,
            self.native_gates.router_tie_exceptions,
            self.native_gates.router_near_tie_exceptions,
            self.native_gates.router_rounding_swap_exceptions,
            self.native_gates.position_mismatches,
            verdict(
                self.native_gates.router_mismatches == 0
                    && self.native_gates.position_mismatches == 0
            ),
        );
        println!(
            "layer={} reference router_indices mismatches={} tie_exceptions={} near_tie_exceptions={} rounding_swap_exceptions={}",
            self.layer,
            self.reference_gates.router_mismatches,
            self.reference_gates.router_tie_exceptions,
            self.reference_gates.router_near_tie_exceptions,
            self.reference_gates.router_rounding_swap_exceptions,
        );
        if self.qsa {
            println!(
                "native qsa_selection mismatches={} tie_exceptions={} {}",
                self.native_gates.selection_mismatches,
                self.native_gates.selection_tie_exceptions,
                verdict(self.native_gates.selection_mismatches == 0)
            );
        }
        if let Some((ids, embeddings)) = self.ple_lookup {
            println!(
                "native ple_lookup ngram_id_mismatches={ids} embedding_mismatches={embeddings} {}",
                verdict(ids == 0 && embeddings == 0)
            );
        }
        println!("capture {}", verdict(self.passed()));
    }
}

/// `with_state` gates GDN conv/recurrent after-states (full captures in step mode); QSA
/// diagnostics run whenever the layer's `qsa_*` arrays exist.
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_request(
    executor: &Layer0Executor<'_>,
    capture: &NpzFile,
    layer: &str,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    reference: Option<&RequestOutput>,
    selection_ties: Option<&BTreeMap<i64, BTreeSet<usize>>>,
    comparison: &mut CaptureComparison,
    with_state: bool,
    dump: Option<&mut DumpContext<'_>>,
) -> Result<(), ExecutorError> {
    let array = |name: &str| capture.get(&format!("{layer}{name}"));
    let output_streams = array("output_streams")?.f32()?;
    let output_block = array("output_pending_block")?.f32()?;
    let output_injection = array("output_pending_injection")?.f32()?;
    let captured_ids = array("router_indices")?.i32()?;
    let captured_weights = array("router_weights")?.f32()?;
    let captured_logits = array("router_logits")?.f32()?;
    let positions = text_positions(capture, layer)?;
    let layer_output = executor.tolerance("layer_output").unwrap();
    let hc_pending = executor.tolerance("hc_pending").unwrap();
    let tokens = request.token_indices.len();
    let gdn_after = if comparison.qsa {
        if capture.arrays.contains_key(&format!("{layer}qsa_selected")) {
            compare_qsa(
                executor,
                capture,
                layer,
                request,
                native,
                selection_ties,
                comparison,
            )?;
        }
        None
    } else if !with_state {
        None
    } else {
        let conv = array(&format!("{}_gdn_conv_after", request.group.prefix()))?;
        let recurrent = array(&format!("{}_gdn_recurrent_after", request.group.prefix()))?;
        let spec = request.group == Group::Spec;
        Some((
            if spec { conv.shape[1] } else { 1 },
            if spec { recurrent.shape[1] } else { 1 },
            conv.f32()?,
            recurrent.f32()?,
        ))
    };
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
    let native_logits =
        executor.router_logits_for_mismatches(comparison.layer, native, &request_ids, 10)?;
    let native_excluded = compare_router_sets(
        &native.router_indices[..tokens * 10],
        &request_ids,
        Some(&native_logits),
        Some(&request_logits),
        10,
        &mut comparison.native_gates,
    );
    let reference_excluded = match reference {
        Some(reference) => compare_router_sets(
            &reference.router_indices[..tokens * 10],
            &request_ids,
            Some(&reference.router_logits),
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
        if include_state
            && let Some((conv_slots, recurrent_slots, after_conv, after_recurrent)) = &gdn_after
        {
            let (conv_slots, recurrent_slots) = (*conv_slots, *recurrent_slots);
            let gdn_conv = executor.tolerance("gdn_conv").unwrap();
            let gdn_recurrent = executor.tolerance("gdn_recurrent").unwrap();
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
    if let Some(dump) = dump {
        record_dump(
            dump,
            capture,
            layer,
            request,
            native,
            reference,
            &output_streams,
            &output_block,
            &output_injection,
            &captured_ids,
            &captured_weights,
            &captured_logits,
            &positions,
            &native_excluded,
            comparison,
        );
    }
    Ok(())
}

/// `--dump-worst` recording for one compared request: worst elements of the
/// gated rows plus router evidence for set-mismatch and over-limit tokens.
#[allow(clippy::too_many_arguments)]
fn record_dump(
    dump: &mut DumpContext<'_>,
    capture: &NpzFile,
    layer: &str,
    request: &CaptureRequest,
    native: &NativeRequestOutput,
    reference: Option<&RequestOutput>,
    output_streams: &[f32],
    output_block: &[f32],
    output_injection: &[f32],
    captured_ids: &[i32],
    captured_weights: &[f32],
    captured_logits: &[f32],
    positions: &[i64],
    native_excluded: &[bool],
    comparison: &CaptureComparison,
) {
    let meta = dump.meta();
    let widen = |values: &[u16]| values.iter().copied().map(bf16_to_f32).collect::<Vec<_>>();
    let captured_moe_input = ["mlp_input", "moe_input"]
        .iter()
        .find_map(|name| capture.arrays.get(&format!("{layer}{name}")))
        .and_then(|array| array.f32().ok());
    let block_limit = comparison.limit("pending_block");
    for (token, &flat) in request.token_indices.iter().enumerate() {
        let position = positions.get(flat).copied();
        let snapshot = &native.snapshots[token];
        let native_streams = widen(&snapshot.streams_bf16);
        dump.collector.record_row(
            (&meta, "streams"),
            flat,
            position,
            &native_streams,
            reference.map(|output| {
                &output.streams
                    [token * HC_STREAMS * HIDDEN_SIZE..(token + 1) * HC_STREAMS * HIDDEN_SIZE]
            }),
            &output_streams[flat * HC_STREAMS * HIDDEN_SIZE..(flat + 1) * HC_STREAMS * HIDDEN_SIZE],
            comparison.limit("streams"),
        );
        let native_block = widen(&snapshot.pending_block_bf16);
        let captured_block = &output_block[flat * HIDDEN_SIZE..(flat + 1) * HIDDEN_SIZE];
        if !native_excluded[token] {
            dump.collector.record_row(
                (&meta, "pending_block"),
                flat,
                position,
                &native_block,
                reference.map(|output| {
                    &output.pending_block[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE]
                }),
                captured_block,
                block_limit,
            );
        }
        let native_injection = widen(&snapshot.pending_injection_bf16);
        dump.collector.record_row(
            (&meta, "pending_injection"),
            flat,
            position,
            &native_injection,
            reference.map(|output| {
                &output.pending_injection[token * HC_STREAMS..(token + 1) * HC_STREAMS]
            }),
            &output_injection[flat * HC_STREAMS..(flat + 1) * HC_STREAMS],
            comparison.limit("pending_injection"),
        );
        let native_ids = &native.router_indices[token * 10..(token + 1) * 10];
        let token_captured_ids = &captured_ids[flat * 10..(flat + 1) * 10];
        let sets_differ = native_ids.iter().any(|id| !token_captured_ids.contains(id))
            || token_captured_ids.iter().any(|id| !native_ids.contains(id));
        // Same failure rule as the gate (ErrorStats::over_limit): over the limit
        // and beyond the one-BF16-ulp allowance pending_block gets as a
        // BF16-stored output.
        let over_limit = !native_excluded[token]
            && block_limit.is_some_and(|limit| {
                native_block
                    .iter()
                    .zip(captured_block)
                    .any(|(&native, &captured)| {
                        !native.is_finite()
                            || !captured.is_finite()
                            || (super::dump::bf16_steps(native, captured) > 1.0
                                && f64::from((native - captured).abs()) > limit)
                    })
            });
        if !sets_differ && !over_limit {
            continue;
        }
        let captured_row = &captured_logits[flat * 512..(flat + 1) * 512];
        let captured_cutoff = router_cutoff(captured_row, 10);
        let native_row = (native.router_logits.len() >= (token + 1) * 512)
            .then(|| native.router_logits[token * 512..(token + 1) * 512].to_vec());
        let exception = router_set_exception(
            native_ids,
            token_captured_ids,
            native_row.as_deref(),
            captured_row,
            10,
        );
        let kind = if !sets_differ {
            "worst_token"
        } else {
            match exception {
                Some(RouterException::Tie) => "tie",
                Some(RouterException::NearTie) => "near_tie",
                Some(RouterException::RoundingSwap) => "rounding_swap",
                None => "mismatch",
            }
        };
        dump.collector.record_router(RouterEntry {
            chunk: meta.chunk,
            step: meta.step.clone(),
            mode: meta.mode.clone(),
            layer: meta.layer,
            token: flat,
            position,
            kind: kind.to_owned(),
            captured_logits: captured_row.to_vec(),
            native_cutoff: native_row.as_deref().and_then(|row| router_cutoff(row, 10)),
            native_logits: native_row,
            captured_indices: token_captured_ids.to_vec(),
            captured_weights: captured_weights[flat * 10..(flat + 1) * 10].to_vec(),
            native_indices: native_ids.to_vec(),
            native_weights: native.router_weights[token * 10..(token + 1) * 10].to_vec(),
            captured_cutoff,
            native_moe_input: (native.moe_input_bf16.len() >= (token + 1) * HIDDEN_SIZE).then(
                || widen(&native.moe_input_bf16[token * HIDDEN_SIZE..(token + 1) * HIDDEN_SIZE]),
            ),
            captured_moe_input: captured_moe_input.as_ref().and_then(|rows| {
                rows.get(flat * HIDDEN_SIZE..(flat + 1) * HIDDEN_SIZE)
                    .map(<[f32]>::to_vec)
            }),
        });
    }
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
        let tie = vec![2.0; 512];
        let mut gap = vec![0.0; 512];
        for (expert, logit) in gap.iter_mut().take(11).enumerate() {
            *logit = expert as f32;
        }
        let actual: Vec<i32> = (0..10).collect();
        let mut reference = actual.clone();
        reference[0] = 10;
        for (logits, exception) in [(tie, true), (gap, false)] {
            let mut comparison = CaptureComparison::default();
            let excluded = compare_router_sets(
                &actual,
                &reference,
                None,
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
        let limit = ENVELOPE_SCALE
            * envelope_for_mode(EnvelopeMode::Chained, 0, "router_weights")
                .unwrap()
                .max;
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
