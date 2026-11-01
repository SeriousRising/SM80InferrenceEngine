use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::{ExecutionPackage, Tolerance};

use super::npz::{NpyArray, NpzFile};
use super::{
    DecodeRequest, ExecutorError, HC_STREAMS, HIDDEN_SIZE, Layer0Executor, LoadTiming,
    MAX_REQUESTS, StepOutput, StepTiming,
};

#[derive(Clone, Debug, Default)]
pub struct PhaseTiming {
    pub package_read_seconds: f64,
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
    pub gpu: TimingSummary,
    pub kernels: Vec<KernelBenchmark>,
}

#[derive(Clone, Debug)]
pub struct E1Report {
    pub batch: usize,
    pub tokens_per_request: usize,
    pub compared_values: usize,
    pub maximum_absolute_error: f64,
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
    run_e1_comparison_with_bench(ctx, package_path, kernels_dir, input_path, expected_path, 0)
}

pub fn run_e1_comparison_with_bench(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    input_path: impl AsRef<Path>,
    expected_path: impl AsRef<Path>,
    benchmark_steps: usize,
) -> Result<E1Report, ExecutorError> {
    let mut timing = PhaseTiming::default();
    let package_path = package_path.as_ref();
    let started = Instant::now();
    let package_bytes = std::fs::read(package_path).map_err(|source| ExecutorError::Io {
        path: package_path.to_owned(),
        source,
    })?;
    timing.package_read_seconds = started.elapsed().as_secs_f64();
    let package = ExecutionPackage::parse(&package_bytes)?;
    let (mut executor, load_timing) = Layer0Executor::load_timed(ctx, package, kernels_dir)?;
    timing.load = load_timing;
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
    let mut requests = Vec::with_capacity(batch);
    let mut decodes = Vec::with_capacity(batch);
    for request in 0..batch {
        let array = input.get(&format!("request_{request}_streams"))?;
        expect_shape(array, &[tokens, HC_STREAMS, HIDDEN_SIZE])?;
        let values = array.f32()?;
        let tokens_bf16 = values.into_iter().map(f32_to_bf16).collect();
        let handle = executor.acquire()?;
        requests.push(handle);
        decodes.push(DecodeRequest {
            request: handle,
            tokens_bf16,
        });
    }
    let (output, step_timing) = executor.step_timed(&decodes)?;
    timing.step = step_timing;
    let started = Instant::now();
    let mut comparison = Comparison::default();
    for request in 0..batch {
        compare_request(
            &executor,
            &expected,
            &output,
            request,
            tokens,
            &mut comparison,
        )?;
    }
    timing.comparison_seconds = started.elapsed().as_secs_f64();

    for handle in requests.iter().copied() {
        executor.commit(handle, tokens - 1)?;
    }
    let mut benchmark = None;
    if benchmark_steps > 0 {
        let mut steps = Vec::with_capacity(benchmark_steps);
        for _ in 0..benchmark_steps {
            steps.push(executor.bench_step(&decodes)?);
            for handle in requests.iter().copied() {
                executor.commit(handle, tokens - 1)?;
            }
        }
        benchmark = Some(benchmark_report(steps));
    }
    Ok(E1Report {
        batch,
        tokens_per_request: tokens,
        compared_values: comparison.count,
        maximum_absolute_error: comparison.maximum_error,
        timing,
        benchmark,
        failures: comparison.failures,
    })
}

fn benchmark_report(steps: Vec<StepTiming>) -> BenchmarkReport {
    let host_enqueue = summarize(steps.iter().map(|step| step.host_enqueue_seconds).collect());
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
    BenchmarkReport {
        steps,
        host_enqueue,
        gpu,
        kernels,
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
    output: &StepOutput,
    request: usize,
    tokens: usize,
    comparison: &mut Comparison,
) -> Result<(), ExecutorError> {
    let actual = &output.requests[request];
    if actual.snapshots.len() != tokens {
        return Err(ExecutorError::Npz("output token count mismatch".to_owned()));
    }
    let prefix = format!("request_{request}_");
    let streams = expected.get(&(prefix.clone() + "streams"))?;
    expect_shape(streams, &[tokens, HC_STREAMS, HIDDEN_SIZE])?;
    let streams = streams.f32()?;
    let block = expected.get(&(prefix.clone() + "pending_block"))?;
    expect_shape(block, &[tokens, HIDDEN_SIZE])?;
    let block = block.f32()?;
    let injection = expected.get(&(prefix.clone() + "pending_injection"))?;
    expect_shape(injection, &[tokens, HC_STREAMS])?;
    let injection = injection.f32()?;
    let conv = expected.get(&(prefix.clone() + "conv_states"))?;
    expect_shape(conv, &[tokens, super::CONV_DIM, 3])?;
    let conv = conv.f32()?;
    let recurrent = expected.get(&(prefix.clone() + "recurrent_states"))?;
    expect_shape(recurrent, &[tokens, 48, 128, 128])?;
    let recurrent = recurrent.f32()?;
    let positions = expected.get(&(prefix.clone() + "positions"))?;
    expect_shape(positions, &[tokens])?;
    let positions = positions.i64()?;
    let router_ids = expected.get(&(prefix.clone() + "router_indices"))?;
    expect_shape(router_ids, &[tokens, 10])?;
    let router_ids = router_ids.i32()?;
    let router_weights = expected.get(&(prefix.clone() + "router_weights"))?;
    expect_shape(router_weights, &[tokens, 10])?;
    let router_weights = router_weights.f32()?;

    compare_values(
        executor,
        "streams",
        "layer_output",
        &streams,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.streams_bf16))
            .collect::<Vec<_>>(),
        comparison,
    );
    compare_values(
        executor,
        "pending_block",
        "hc_pending",
        &block,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.pending_block_bf16))
            .collect::<Vec<_>>(),
        comparison,
    );
    compare_values(
        executor,
        "pending_injection",
        "hc_pending",
        &injection,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.pending_injection_bf16))
            .collect::<Vec<_>>(),
        comparison,
    );
    compare_values(
        executor,
        "conv_history",
        "gdn_conv",
        &conv,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| bf16_values(&snapshot.conv_history_bf16))
            .collect::<Vec<_>>(),
        comparison,
    );
    compare_values(
        executor,
        "recurrent",
        "gdn_recurrent",
        &recurrent,
        &actual
            .snapshots
            .iter()
            .flat_map(|snapshot| snapshot.recurrent_f32.iter().copied())
            .collect::<Vec<_>>(),
        comparison,
    );
    compare_values(
        executor,
        "router_weights",
        "layer_output",
        &router_weights,
        &actual.router_weights,
        comparison,
    );
    if actual.router_indices.len() != router_ids.len() {
        comparison.failures.push(format!(
            "router expert length mismatch in request {request}: expected {}, got {}",
            router_ids.len(),
            actual.router_indices.len()
        ));
    } else {
        for token in 0..tokens {
            let range = token * 10..(token + 1) * 10;
            if actual.router_indices[range.clone()] != router_ids[range] {
                comparison.failures.push(format!(
                    "router expert mismatch in request {request}, token {token}"
                ));
            }
        }
    }
    for (token, position) in positions.iter().enumerate().take(tokens) {
        let actual_position = actual.snapshots[token].position;
        if actual_position != *position {
            comparison.failures.push(format!(
                "position mismatch in request {request}, token {token}: expected {position}, got {actual_position}"
            ));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Comparison {
    count: usize,
    maximum_error: f64,
    failures: Vec<String>,
}

fn compare_values(
    executor: &Layer0Executor<'_>,
    label: &str,
    tolerance: &str,
    expected: &[f32],
    actual: &[f32],
    comparison: &mut Comparison,
) {
    if expected.len() != actual.len() {
        comparison.failures.push(format!(
            "{label} length mismatch: expected {}, got {}",
            expected.len(),
            actual.len()
        ));
        return;
    }
    let Some(tolerance) = executor.tolerance(tolerance) else {
        comparison
            .failures
            .push(format!("missing tolerance {tolerance}"));
        return;
    };
    let mut errors = Vec::with_capacity(expected.len());
    let mut over = 0usize;
    let mut first = None;
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        if let Err(message) = compare_value(*expected, *actual, tolerance) {
            over += 1;
            first.get_or_insert(format!("{message} at flat index {index}"));
        }
        let error = f64::from((*actual - *expected).abs());
        errors.push(error);
        comparison.maximum_error = comparison.maximum_error.max(error);
        comparison.count += 1;
    }
    errors.sort_by(f64::total_cmp);
    let percentile = |p: f64| errors[((errors.len() - 1) as f64 * p) as usize];
    eprintln!(
        "{label}: n={} max_abs={:.6} p99.9={:.6} p50={:.6} over_limit={over}",
        errors.len(),
        errors.last().copied().unwrap_or(0.0),
        percentile(0.999),
        percentile(0.5),
    );
    if let Some(message) = first {
        comparison.failures.push(format!(
            "{label}: {over} values over the limit; first: {message}"
        ));
    }
}

fn compare_value(expected: f32, actual: f32, tolerance: Tolerance) -> Result<(), String> {
    if !expected.is_finite() || !actual.is_finite() {
        return Err("non-finite comparison value".to_owned());
    }
    let error = f64::from((actual - expected).abs());
    let limit = tolerance.absolute + tolerance.relative * f64::from(expected.abs());
    if error > limit {
        return Err(format!(
            "value {actual} differs from reference {expected} by {error}, limit {limit}"
        ));
    }
    Ok(())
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

fn expect_shape(array: &NpyArray, shape: &[usize]) -> Result<(), ExecutorError> {
    if array.shape != shape {
        return Err(ExecutorError::Npz(format!(
            "array shape mismatch: expected {shape:?}, got {:?}",
            array.shape
        )));
    }
    Ok(())
}
