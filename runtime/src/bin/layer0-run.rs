use std::error::Error;
use std::path::PathBuf;

use serde_json::{Value, json};
use sm80_runtime::cuda::Context;
use sm80_runtime::executor::capture::run_capture_comparison_with_bench;
use sm80_runtime::executor::e1::{
    BenchmarkReport, PhaseTiming, TimingSummary, run_e1_comparison_with_bench,
};
use sm80_runtime::executor::{StepTiming, compare::verdict};

enum Mode {
    E1 { input: PathBuf, expected: PathBuf },
    Capture { directory: PathBuf, step: String },
}

struct Arguments {
    package: PathBuf,
    kernels: PathBuf,
    mode: Mode,
    device: i32,
    bench: usize,
    timing_json: Option<PathBuf>,
}

fn arguments() -> Result<Option<Arguments>, String> {
    let mut package = None;
    let mut kernels = None;
    let mut input = None;
    let mut expected = None;
    let mut capture = None;
    let mut step = None;
    let mut device = 0;
    let mut bench = 0;
    let mut timing_json = None;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" {
            println!(
                "usage:\n  layer0-run --package FILE.qep --kernels DIR --input INPUT.npz --expected EXPECTED.npz [--device N] [--bench N] [--timing-json FILE]\n  layer0-run --package FILE.qep --kernels DIR --capture DIR --step decode_000003 [--device N] [--bench N] [--timing-json FILE]"
            );
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--package" => package = Some(PathBuf::from(value)),
            "--kernels" => kernels = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--expected" => expected = Some(PathBuf::from(value)),
            "--capture" => capture = Some(PathBuf::from(value)),
            "--step" => step = Some(value),
            "--device" => {
                device = value
                    .parse()
                    .map_err(|_| "--device must be an integer".to_owned())?
            }
            "--bench" => {
                bench = value
                    .parse()
                    .map_err(|_| "--bench must be a nonnegative integer".to_owned())?
            }
            "--timing-json" => timing_json = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown argument {argument}")),
        }
    }
    let mode = match (input, expected, capture, step) {
        (Some(input), Some(expected), None, None) => Mode::E1 { input, expected },
        (None, None, Some(directory), Some(step)) => Mode::Capture { directory, step },
        _ => {
            return Err(
                "use --input with --expected, or --capture with --step, but not both".to_owned(),
            );
        }
    };
    Ok(Some(Arguments {
        package: package.ok_or_else(|| "--package is required".to_owned())?,
        kernels: kernels.ok_or_else(|| "--kernels is required".to_owned())?,
        mode,
        device,
        bench,
        timing_json,
    }))
}

fn milliseconds(seconds: f64) -> f64 {
    seconds * 1000.0
}

fn summary_json(summary: &TimingSummary) -> Value {
    json!({
        "median": milliseconds(summary.median_seconds),
        "p10": milliseconds(summary.p10_seconds),
        "p90": milliseconds(summary.p90_seconds),
    })
}

fn step_json(step: &StepTiming) -> Value {
    json!({
        "host_enqueue_ms": milliseconds(step.host_enqueue_seconds),
        "gpu_ms": milliseconds(step.gpu_seconds),
        "output_download_ms": milliseconds(step.output_download_seconds),
        "kernels": step.kernels.iter().map(|kernel| json!({
            "name": kernel.name,
            "gpu_ms": milliseconds(kernel.gpu_seconds),
        })).collect::<Vec<_>>(),
    })
}

fn timing_json(timing: &PhaseTiming, benchmark: Option<&BenchmarkReport>) -> Value {
    json!({
        "package_read_ms": milliseconds(timing.package_read_seconds),
        "package_validation_ms": milliseconds(timing.load.package_validation_seconds),
        "pinned_staging_fill_ms": milliseconds(timing.load.pinned_staging_seconds),
        "h2d_upload_fence_ms": milliseconds(timing.load.h2d_upload_seconds),
        "kernel_load_ms": milliseconds(timing.load.kernel_load_seconds),
        "step": step_json(&timing.step),
        "comparison_ms": milliseconds(timing.comparison_seconds),
        "benchmark": benchmark.map(|benchmark| json!({
            "host_enqueue_ms": summary_json(&benchmark.host_enqueue),
            "gpu_ms": summary_json(&benchmark.gpu),
            "kernels": benchmark.kernels.iter().map(|kernel| json!({
                "name": kernel.name,
                "gpu_ms": summary_json(&kernel.gpu),
            })).collect::<Vec<_>>(),
            "steps": benchmark.steps.iter().map(step_json).collect::<Vec<_>>(),
        })),
    })
}

fn print_timing(timing: &PhaseTiming, benchmark: Option<&BenchmarkReport>) {
    for (phase, seconds) in [
        ("package_read", timing.package_read_seconds),
        ("package_validation", timing.load.package_validation_seconds),
        ("pinned_staging_fill", timing.load.pinned_staging_seconds),
        ("h2d_upload_fence", timing.load.h2d_upload_seconds),
        ("kernel_load", timing.load.kernel_load_seconds),
    ] {
        eprintln!("timing {phase}_ms={:.3}", milliseconds(seconds));
    }
    eprintln!(
        "timing step_host_enqueue_ms={:.3} step_gpu_ms={:.3}",
        milliseconds(timing.step.host_enqueue_seconds),
        milliseconds(timing.step.gpu_seconds)
    );
    for (index, kernel) in timing.step.kernels.iter().enumerate() {
        eprintln!(
            "timing step_kernel_index={index} name={} gpu_ms={:.3}",
            kernel.name,
            milliseconds(kernel.gpu_seconds)
        );
    }
    for (phase, seconds) in [
        ("output_download", timing.step.output_download_seconds),
        ("comparison", timing.comparison_seconds),
    ] {
        eprintln!("timing {phase}_ms={:.3}", milliseconds(seconds));
    }
    if let Some(benchmark) = benchmark {
        eprintln!(
            "timing bench_steps={} host_enqueue_median_ms={:.3} host_enqueue_p10_ms={:.3} host_enqueue_p90_ms={:.3} gpu_median_ms={:.3} gpu_p10_ms={:.3} gpu_p90_ms={:.3}",
            benchmark.steps.len(),
            milliseconds(benchmark.host_enqueue.median_seconds),
            milliseconds(benchmark.host_enqueue.p10_seconds),
            milliseconds(benchmark.host_enqueue.p90_seconds),
            milliseconds(benchmark.gpu.median_seconds),
            milliseconds(benchmark.gpu.p10_seconds),
            milliseconds(benchmark.gpu.p90_seconds),
        );
        for kernel in &benchmark.kernels {
            eprintln!(
                "timing bench_kernel={} gpu_median_ms={:.3}",
                kernel.name,
                milliseconds(kernel.gpu.median_seconds)
            );
        }
    }
}

fn finish(passed: bool, failures: &[String]) {
    if passed {
        println!("OVERALL PASS");
        return;
    }
    if !failures.is_empty() {
        eprintln!("layer0-run: {}", failures.join("; "));
    }
    println!("OVERALL FAIL");
    std::process::exit(1);
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(arguments) =
        arguments().map_err(|message| format!("{message}\nuse --help for usage"))?
    else {
        return Ok(());
    };
    let context = Context::new(arguments.device)?;
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err("layer0-run requires an SM80 device".into());
    }
    match arguments.mode {
        Mode::E1 { input, expected } => {
            let report = run_e1_comparison_with_bench(
                &context,
                arguments.package,
                arguments.kernels,
                input,
                expected,
                arguments.bench,
            )?;
            print_timing(&report.timing, report.benchmark.as_ref());
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, report.benchmark.as_ref());
                value["batch"] = json!(report.batch);
                value["tokens_per_request"] = json!(report.tokens_per_request);
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            let passed = report.vllm_envelope_passed;
            println!(
                "{{\"status\":\"{}\",\"batch\":{},\"tokens_per_request\":{},\"compared_values\":{},\"maximum_absolute_error\":{:.9},\"fixed_tolerance\":\"{}\",\"vllm_envelope\":\"{}\"}}",
                if passed { "passed" } else { "failed" },
                report.batch,
                report.tokens_per_request,
                report.compared_values,
                report.maximum_absolute_error,
                verdict(report.fixed_tolerance_passed),
                verdict(report.vllm_envelope_passed),
            );
            finish(passed, &report.failures);
        }
        Mode::Capture { directory, step } => {
            let report = run_capture_comparison_with_bench(
                &context,
                arguments.package,
                arguments.kernels,
                directory,
                &step,
                arguments.bench,
            )?;
            print_timing(&report.timing, report.benchmark.as_ref());
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, report.benchmark.as_ref());
                value["step"] = json!(step);
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            finish(report.passed, &[]);
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("layer0-run: {error}");
        let mut source = error.source();
        while let Some(error) = source {
            eprintln!("caused by: {error}");
            source = error.source();
        }
        println!("OVERALL FAIL");
        std::process::exit(1);
    }
}
