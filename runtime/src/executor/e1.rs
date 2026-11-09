use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::ExecutionPackage;

use super::compare::{OutputComparisons, compare_router_sets, shared_router_weights};
use super::npz::{NpyArray, NpzFile};
use super::qsa;
use super::{
    CONV_HISTORY_ELEMENTS, DecodeRequest, ExecutorError, ExecutorOptions, HC_STREAMS, HIDDEN_SIZE,
    InitialState, Layer0Executor, LayerState, LoadTiming, MAX_REQUESTS, PLE_STATE_LEN,
    RECURRENT_STATE_ELEMENTS, RequestOutput, StepTiming, VOCAB_SIZE,
};

#[derive(Clone, Debug, Default)]
pub struct PhaseTiming {
    pub package_read_seconds: f64,
    /// Mapping and SHA-256 validation of host tensors (the PLE table); zero without PLE.
    pub host_table_seconds: f64,
    pub load: LoadTiming,
    pub step: StepTiming,
    pub comparison_seconds: f64,
}

#[derive(Clone, Debug)]
pub struct TimingSummary {
    pub median_seconds: f64,
    pub p10_seconds: f64,
    pub p90_seconds: f64,
}

#[derive(Clone, Debug)]
pub struct KernelBenchmark {
    pub name: String,
    pub gpu: TimingSummary,
}

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub steps: Vec<StepTiming>,
    pub host_enqueue: TimingSummary,
    /// Named parts of the host enqueue (`StepTiming::stage_inputs_seconds`, `StepTiming::ple`).
    pub host_split: Vec<(&'static str, TimingSummary)>,
    pub gpu: TimingSummary,
    pub kernels: Vec<KernelBenchmark>,
    /// Timed kernel launches in each step when the count is stable; None otherwise.
    pub kernel_launches_per_step: Option<usize>,
    /// Minimum and maximum timed kernel launches; None without per-kernel timing.
    pub kernel_launches_per_step_min: Option<usize>,
    pub kernel_launches_per_step_max: Option<usize>,
    /// CUDA graphs: total instantiate time across bench steps that captured a bucket.
    pub graph_instantiate_seconds: Option<f64>,
    /// Bench steps that ran as one `cuGraphLaunch`.
    pub graph_replay_steps: usize,
}

#[derive(Clone, Debug)]
pub struct E1Report {
    pub batch: usize,
    pub tokens_per_request: usize,
    pub compared_values: usize,
    pub maximum_absolute_error: f64,
    pub fixed_tolerance_passed: bool,
    pub vllm_envelope_passed: bool,
    pub timing: PhaseTiming,
    pub benchmark: Option<BenchmarkReport>,
    /// Gate failures; the benchmark still runs so timing is available for any numerical verdict.
    pub failures: Vec<String>,
}

pub fn run_e1_comparison(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    input_path: impl AsRef<Path>,
    expected_path: impl AsRef<Path>,
) -> Result<E1Report, ExecutorError> {
    run_e1_comparison_with_bench(
        ctx,
        package_path,
        kernels_dir,
        input_path,
        expected_path,
        0,
        &ExecutorOptions::default(),
    )
}

pub fn run_e1_comparison_with_bench(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    input_path: impl AsRef<Path>,
    expected_path: impl AsRef<Path>,
    benchmark_steps: usize,
    options: &ExecutorOptions,
) -> Result<E1Report, ExecutorError> {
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
    let package = ExecutionPackage::parse(package_bytes)?;
    let (executor, load_timing) =
        Layer0Executor::load_with_options(ctx, package, kernels_dir, &options)?;
    timing.load = load_timing;
    run_e1_with_executor_and_bench(executor, input_path, expected_path, benchmark_steps, timing)
}

#[cfg(test)]
pub(super) fn run_e1_with_executor(
    executor: Layer0Executor<'_>,
    input_path: impl AsRef<Path>,
    expected_path: impl AsRef<Path>,
) -> Result<E1Report, ExecutorError> {
    run_e1_with_executor_and_bench(
        executor,
        input_path,
        expected_path,
        0,
        PhaseTiming::default(),
    )
}

fn run_e1_with_executor_and_bench(
    mut executor: Layer0Executor<'_>,
    input_path: impl AsRef<Path>,
    expected_path: impl AsRef<Path>,
    benchmark_steps: usize,
    mut timing: PhaseTiming,
) -> Result<E1Report, ExecutorError> {
    let input = NpzFile::read(input_path)?;
    let expected = NpzFile::read(expected_path)?;
    let mut batch = 0;
    while input
        .arrays
        .contains_key(&format!("request_{batch}_streams"))
    {
        batch += 1;
    }
    if batch == 0 || batch > MAX_REQUESTS {
        return Err(ExecutorError::Npz(
            "input must contain 1..=16 ordered requests".to_owned(),
        ));
    }
    let tokens = input.get("request_0_streams")?.shape[0];
    if !(1..=5).contains(&tokens) {
        return Err(ExecutorError::Npz("token count must be 1..=5".to_owned()));
    }
    let layers = executor.layers().to_vec();
    let mut requests = Vec::with_capacity(batch);
    let mut decodes = Vec::with_capacity(batch);
    for request in 0..batch {
        let array = input.get(&format!("request_{request}_streams"))?;
        expect_shape(array, &[tokens, HC_STREAMS, HIDDEN_SIZE])?;
        let tokens_bf16 = array.f32()?.into_iter().map(f32_to_bf16).collect();
        let handle = executor.acquire()?;
        let mut token_ids = Vec::new();
        // Ranges with a QSA layer start fresh requests at position -1 (no token before the step).
        let position_name = format!("request_{request}_position");
        let position = match input.arrays.get(&position_name) {
            Some(array) => {
                expect_shape(array, &[1])?;
                Some(array.i64()?[0])
            }
            None => None,
        };
        if executor.has_ple() || position.is_some() {
            let mut context = vec![0; 2];
            if executor.has_ple() {
                let ids = input.get(&format!("request_{request}_token_ids"))?;
                expect_shape(ids, &[tokens])?;
                token_ids = ids.i64()?;
                let array = input.get(&format!("request_{request}_ngram_context"))?;
                expect_shape(array, &[2])?;
                context = array.i64()?;
            }
            executor.initialize(
                handle,
                &InitialState {
                    layers: executor
                        .layer_kinds()
                        .map(|qsa| {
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
                    position: position.unwrap_or(0),
                    ngram_context: context,
                    ple_conv_bf16: Vec::new(),
                },
            )?;
        }
        requests.push(handle);
        decodes.push(DecodeRequest {
            request: handle,
            tokens_bf16,
            token_ids,
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        });
    }
    let (output, step_timing) = executor.step_timed(&decodes)?;
    timing.step = step_timing;
    let started = Instant::now();
    // References for one layer 0 use unindexed names; range references use request_R_layer_L_*.
    let single = !expected
        .arrays
        .contains_key(&format!("request_0_layer_{}_streams", layers[0]));
    if single && layers != [0] {
        return Err(ExecutorError::Npz(
            "the expected NPZ has no request_R_layer_L_* arrays for this range".to_owned(),
        ));
    }
    let mut comparisons = Vec::with_capacity(layers.len());
    for (layer, layer_output) in layers.iter().zip(&output.layers) {
        let mut comparison = OutputComparisons {
            layer: *layer,
            qsa: layer_output.requests[0].snapshots[0]
                .conv_history_bf16
                .is_empty(),
            ..OutputComparisons::default()
        };
        for request in 0..batch {
            let prefix = if single {
                format!("request_{request}_")
            } else {
                format!("request_{request}_layer_{layer}_")
            };
            compare_request(
                &executor,
                &expected,
                &layer_output.requests[request],
                &prefix,
                tokens,
                &mut comparison,
            )?;
        }
        if !single {
            println!("layer {layer}");
        }
        comparison.print();
        comparisons.push(comparison);
    }
    // Final head (docs/rank1.md): fixed-tolerance gate on sample/logits plus an
    // argmax check that exempts reference-flagged near-tie rows. Envelope gating
    // for the head comes from the rank-1 capture (compare_range), not E1.
    let mut head_comparison = OutputComparisons {
        layer: layers.last().copied().unwrap_or(0),
        ..OutputComparisons::default()
    };
    let mut head_argmax_mismatches = 0usize;
    let mut head_argmax_tie_exceptions = 0usize;
    if !output.head.is_empty() {
        let no_exclusions = vec![false; tokens];
        for (request, actual) in output.head.iter().enumerate() {
            let sample = expected.get(&format!("request_{request}_head_sample"))?;
            expect_shape(sample, &[tokens, HIDDEN_SIZE])?;
            record_values(
                &executor,
                "final_sample",
                "layer_output",
                &sample.f32()?,
                &bf16_values(&actual.sample_bf16),
                &no_exclusions,
                &mut head_comparison,
            );
            let logits = expected.get(&format!("request_{request}_head_logits"))?;
            expect_shape(logits, &[tokens, VOCAB_SIZE])?;
            record_values(
                &executor,
                "logits",
                "logits",
                &logits.f32()?,
                &bf16_values(&actual.logits_bf16),
                &no_exclusions,
                &mut head_comparison,
            );
            let argmax = expected.get(&format!("request_{request}_head_argmax"))?;
            expect_shape(argmax, &[tokens])?;
            let near_tie_name = format!("request_{request}_head_near_tie");
            let near_tie: Vec<bool> = match expected.arrays.get(&near_tie_name) {
                Some(_) => expected.get(&near_tie_name)?.bool()?,
                None => vec![false; tokens],
            };
            for ((&expected_id, &actual_id), &tie) in
                argmax.i64()?.iter().zip(&actual.argmax).zip(&near_tie)
            {
                if expected_id != i64::from(actual_id) {
                    if tie {
                        head_argmax_tie_exceptions += 1;
                    } else {
                        head_argmax_mismatches += 1;
                    }
                }
            }
        }
        println!(
            "final head (argmax mismatches {head_argmax_mismatches}, tie exceptions {head_argmax_tie_exceptions})"
        );
        head_comparison.print();
    }
    timing.comparison_seconds = started.elapsed().as_secs_f64();

    for handle in requests.iter().copied() {
        executor.commit(handle, tokens - 1)?;
    }
    let mut benchmark = None;
    if benchmark_steps > 0 {
        let mut steps = Vec::with_capacity(benchmark_steps);
        for _ in 0..benchmark_steps {
            // Commits do not wait for the device; a timed step must start on an idle stream.
            executor.stream.synchronize()?;
            steps.push(executor.bench_step(&decodes)?);
            for handle in requests.iter().copied() {
                executor.commit(handle, tokens - 1)?;
            }
        }
        benchmark = Some(benchmark_report(steps));
    }
    let mut failures = Vec::new();
    if !output.head.is_empty() {
        for (name, stats) in &head_comparison.values {
            if !stats.fixed_pass() {
                failures.push(format!("final head: {name} exceeds the fixed tolerance"));
            }
        }
        if head_argmax_mismatches > 0 {
            failures.push(format!(
                "final head: {head_argmax_mismatches} argmax mismatches outside near-tie rows"
            ));
        }
    }
    for (layer, comparison) in layers.iter().zip(&comparisons) {
        for failure in comparison.envelope_failures() {
            failures.push(if single {
                failure
            } else {
                format!("layer {layer}: {failure}")
            });
        }
    }
    Ok(E1Report {
        batch,
        tokens_per_request: tokens,
        compared_values: comparisons
            .iter()
            .map(OutputComparisons::compared_values)
            .sum::<usize>()
            + head_comparison.compared_values(),
        maximum_absolute_error: comparisons
            .iter()
            .map(OutputComparisons::maximum_absolute_error)
            .fold(0.0, f64::max)
            .max(head_comparison.maximum_absolute_error()),
        fixed_tolerance_passed: comparisons.iter().all(OutputComparisons::fixed_pass)
            && head_comparison.fixed_pass()
            && head_argmax_mismatches == 0,
        vllm_envelope_passed: comparisons.iter().all(OutputComparisons::envelope_pass),
        timing,
        benchmark,
        failures,
    })
}

pub(super) fn benchmark_report(steps: Vec<StepTiming>) -> BenchmarkReport {
    let host_enqueue = summarize(steps.iter().map(|step| step.host_enqueue_seconds).collect());
    let split = |part: fn(&StepTiming) -> f64| summarize(steps.iter().map(part).collect());
    let host_split = vec![
        ("stage_inputs", split(|step| step.stage_inputs_seconds)),
        ("ple_ids", split(|step| step.ple.ids_seconds)),
        ("ple_gather", split(|step| step.ple.gather_seconds)),
        ("ple_dequant", split(|step| step.ple.dequant_seconds)),
        ("ple_upload", split(|step| step.ple.upload_seconds)),
        (
            "launch_and_copies",
            split(|step| step.host_enqueue_seconds - step.stage_inputs_seconds),
        ),
    ];
    let gpu = summarize(steps.iter().map(|step| step.gpu_seconds).collect());
    let mut samples = BTreeMap::<String, Vec<f64>>::new();
    for step in &steps {
        let mut totals = BTreeMap::<String, f64>::new();
        for kernel in &step.kernels {
            *totals.entry(kernel.name.clone()).or_default() += kernel.gpu_seconds;
        }
        for (name, total) in totals {
            samples.entry(name).or_default().push(total);
        }
    }
    let kernels = samples
        .into_iter()
        .map(|(name, values)| KernelBenchmark {
            name,
            gpu: summarize(values),
        })
        .collect();
    let kernel_launches_per_step = steps
        .first()
        .filter(|step| !step.kernels.is_empty())
        .map(|step| step.kernels.len())
        .filter(|count| steps.iter().all(|step| step.kernels.len() == *count));
    let timed = steps.first().is_some_and(|step| !step.kernels.is_empty());
    let (kernel_launches_per_step_min, kernel_launches_per_step_max) = if timed {
        (
            steps.iter().map(|step| step.kernels.len()).min(),
            steps.iter().map(|step| step.kernels.len()).max(),
        )
    } else {
        (None, None)
    };
    let graph_instantiate_seconds = steps
        .iter()
        .filter_map(|step| step.graph.instantiate_seconds)
        .reduce(|total, seconds| total + seconds);
    let graph_replay_steps = steps.iter().filter(|step| step.graph.replay).count();
    BenchmarkReport {
        steps,
        host_enqueue,
        host_split,
        gpu,
        kernels,
        kernel_launches_per_step,
        kernel_launches_per_step_min,
        kernel_launches_per_step_max,
        graph_instantiate_seconds,
        graph_replay_steps,
    }
}

fn summarize(mut values: Vec<f64>) -> TimingSummary {
    values.sort_by(f64::total_cmp);
    let percentile = |p: f64| values[((values.len() - 1) as f64 * p) as usize];
    TimingSummary {
        median_seconds: percentile(0.5),
        p10_seconds: percentile(0.1),
        p90_seconds: percentile(0.9),
    }
}

fn compare_request(
    executor: &Layer0Executor<'_>,
    expected: &NpzFile,
    actual: &RequestOutput,
    prefix: &str,
    tokens: usize,
    comparison: &mut OutputComparisons,
) -> Result<(), ExecutorError> {
    if actual.snapshots.len() != tokens {
        return Err(ExecutorError::Npz("output token count mismatch".to_owned()));
    }
    let prefix = prefix.to_owned();
    let streams = expected.get(&(prefix.clone() + "streams"))?;
    expect_shape(streams, &[tokens, HC_STREAMS, HIDDEN_SIZE])?;
    let block = expected.get(&(prefix.clone() + "pending_block"))?;
    expect_shape(block, &[tokens, HIDDEN_SIZE])?;
    let injection = expected.get(&(prefix.clone() + "pending_injection"))?;
    expect_shape(injection, &[tokens, HC_STREAMS])?;
    let positions = expected.get(&(prefix.clone() + "positions"))?;
    expect_shape(positions, &[tokens])?;
    let positions = positions.i64()?;
    let router_ids = expected.get(&(prefix.clone() + "router_indices"))?;
    expect_shape(router_ids, &[tokens, 10])?;
    let router_weights = expected.get(&(prefix.clone() + "router_weights"))?;
    expect_shape(router_weights, &[tokens, 10])?;
    let router_logits_name = prefix.clone() + "router_logits";
    let router_logits = if expected.arrays.contains_key(&router_logits_name) {
        let logits = expected.get(&router_logits_name)?;
        expect_shape(logits, &[tokens, 512])?;
        Some(logits.f32()?)
    } else {
        None
    };
    let expected_ids = router_ids.i32()?;
    let native_logits =
        executor.router_logits_for_mismatches(comparison.layer, actual, &expected_ids, 10)?;
    let excluded = compare_router_sets(
        &actual.router_indices,
        &expected_ids,
        Some(&native_logits),
        router_logits.as_deref(),
        10,
        comparison,
    );
    let no_exclusions = vec![false; tokens];

    record_values(
        executor,
        "streams",
        "layer_output",
        &streams.f32()?,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.streams_bf16))
            .collect::<Vec<_>>(),
        &no_exclusions,
        comparison,
    );
    record_values(
        executor,
        "pending_block",
        "hc_pending",
        &block.f32()?,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.pending_block_bf16))
            .collect::<Vec<_>>(),
        &excluded,
        comparison,
    );
    record_values(
        executor,
        "pending_injection",
        "hc_pending",
        &injection.f32()?,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.pending_injection_bf16))
            .collect::<Vec<_>>(),
        &no_exclusions,
        comparison,
    );
    if comparison.qsa {
        let gated = expected.get(&(prefix.clone() + "attn_gated"))?;
        expect_shape(gated, &[tokens, qsa::ATTENTION_WIDTH])?;
        record_values(
            executor,
            "qsa_attention",
            "qsa_attention",
            &gated.f32()?,
            &actual
                .snapshots
                .iter()
                .flat_map(|snapshot| bf16_values(&snapshot.qsa_gated_bf16))
                .collect::<Vec<_>>(),
            &no_exclusions,
            comparison,
        );
        let selected = expected.get(&(prefix.clone() + "selected"))?;
        expect_shape(selected, &[tokens, qsa::SELECTION_STRIDE])?;
        let exact_ties = expected.arrays.get(&(prefix.clone() + "qsa_exact_tie"));
        let tied_blocks = expected.arrays.get(&(prefix.clone() + "qsa_tied_blocks"));
        for (row, (expected, snapshot)) in selected
            .i32()?
            .chunks(qsa::SELECTION_STRIDE)
            .zip(&actual.snapshots)
            .enumerate()
        {
            if expected != snapshot.qsa_selection {
                let tied = match (exact_ties, tied_blocks) {
                    (Some(exact), Some(blocks)) if exact.bool()?.get(row) == Some(&true) => {
                        let width = blocks.shape.get(1).copied().ok_or_else(|| {
                            ExecutorError::Npz("qsa_tied_blocks must be a matrix".to_owned())
                        })?;
                        if blocks.shape.first() != Some(&tokens) || width == 0 {
                            return Err(ExecutorError::Npz(
                                "qsa_tied_blocks has the wrong shape".to_owned(),
                            ));
                        }
                        let blocks = blocks.i32()?;
                        Some(
                            blocks[row * width..(row + 1) * width]
                                .iter()
                                .filter(|&&block| block >= 0)
                                .map(|&block| block as usize)
                                .collect::<BTreeSet<_>>(),
                        )
                    }
                    _ => None,
                };
                let complete_blocks =
                    usize::try_from(snapshot.position + 1).unwrap_or(0) / qsa::COMPRESS_RATIO;
                if super::compare::selection_tie(
                    &snapshot.qsa_selection,
                    expected,
                    complete_blocks,
                    tied.as_ref(),
                    qsa::COMPRESS_RATIO,
                ) {
                    comparison.selection_tie_exceptions += 1;
                } else {
                    comparison.selection_mismatches += 1;
                }
            }
        }
    } else {
        let conv = expected.get(&(prefix.clone() + "conv_states"))?;
        expect_shape(conv, &[tokens, super::CONV_DIM, 3])?;
        let recurrent = expected.get(&(prefix.clone() + "recurrent_states"))?;
        expect_shape(recurrent, &[tokens, 48, 128, 128])?;
        record_values(
            executor,
            "conv_history",
            "gdn_conv",
            &conv.f32()?,
            &actual
                .snapshots
                .iter()
                .flat_map(|snapshot| bf16_values(&snapshot.conv_history_bf16))
                .collect::<Vec<_>>(),
            &no_exclusions,
            comparison,
        );
        record_values(
            executor,
            "recurrent",
            "gdn_recurrent",
            &recurrent.f32()?,
            &actual
                .snapshots
                .iter()
                .flat_map(|snapshot| snapshot.recurrent_f32.iter().copied())
                .collect::<Vec<_>>(),
            &no_exclusions,
            comparison,
        );
    }
    let expected_ids = router_ids.i32()?;
    let expected_weights = router_weights.f32()?;
    let tolerance = executor.tolerance("layer_output").unwrap();
    for (token, &excluded) in excluded.iter().enumerate() {
        let range = token * 10..(token + 1) * 10;
        let (weights, expected) = shared_router_weights(
            &actual.router_indices[range.clone()],
            &actual.router_weights[range.clone()],
            &expected_ids[range.clone()],
            &expected_weights[range],
        );
        comparison.record_token("router_weights", &weights, &expected, tolerance, excluded);
    }
    for (token, position) in positions.iter().enumerate() {
        comparison.position_mismatches +=
            usize::from(actual.snapshots[token].position != *position);
    }
    if !actual.snapshots[0].ple_conv_history_bf16.is_empty() {
        let ple = expected.get(&format!("{prefix}ple_conv_states"))?;
        expect_shape(ple, &[tokens, HC_STREAMS * HIDDEN_SIZE, PLE_STATE_LEN])?;
        record_values(
            executor,
            "ple_conv",
            "gdn_conv",
            &ple.f32()?,
            &actual
                .snapshots
                .iter()
                .flat_map(|snapshot| bf16_values(&snapshot.ple_conv_history_bf16))
                .collect::<Vec<_>>(),
            &no_exclusions,
            comparison,
        );
    }
    Ok(())
}

fn record_values(
    executor: &Layer0Executor<'_>,
    name: &str,
    tolerance_name: &str,
    expected: &[f32],
    actual: &[f32],
    excluded: &[bool],
    comparison: &mut OutputComparisons,
) {
    let tolerance = executor
        .tolerance(tolerance_name)
        .expect("validated tolerance record");
    let row = expected.len() / excluded.len();
    for ((expected, actual), &excluded) in
        expected.chunks(row).zip(actual.chunks(row)).zip(excluded)
    {
        comparison.record_token(name, actual, expected, tolerance, excluded);
    }
}

fn bf16_values(values: &[u16]) -> Vec<f32> {
    values.iter().map(|value| bf16_to_f32(*value)).collect()
}

pub fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

pub fn expect_shape(array: &NpyArray, shape: &[usize]) -> Result<(), ExecutorError> {
    if array.shape != shape {
        return Err(ExecutorError::Npz(format!(
            "array shape mismatch: expected {shape:?}, got {:?}",
            array.shape
        )));
    }
    Ok(())
}
