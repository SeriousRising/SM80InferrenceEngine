use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

use sm80_runtime::cuda::Context;
use sm80_runtime::executor::capture::run_capture_comparison;
use sm80_runtime::executor::e1::run_e1_comparison;

enum Mode {
    E1 { input: PathBuf, expected: PathBuf },
    Capture { directory: PathBuf, step: String },
}

struct Arguments {
    package: PathBuf,
    kernels: PathBuf,
    mode: Mode,
    device: i32,
}

fn arguments() -> Result<Option<Arguments>, String> {
    let mut package = None;
    let mut kernels = None;
    let mut input = None;
    let mut expected = None;
    let mut capture = None;
    let mut step = None;
    let mut device = 0;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" {
            println!(
                "usage:\n  layer0-run --package FILE.qep --kernels DIR --input INPUT.npz --expected EXPECTED.npz [--device N]\n  layer0-run --package FILE.qep --kernels DIR --capture DIR --step decode_000003 [--device N]"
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
    }))
}

fn run() -> Result<bool, Box<dyn Error>> {
    let Some(arguments) =
        arguments().map_err(|message| format!("{message}\nuse --help for usage"))?
    else {
        return Ok(true);
    };
    let context = Context::new(arguments.device)?;
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err("layer0-run requires an SM80 device".into());
    }
    match arguments.mode {
        Mode::E1 { input, expected } => {
            let report = run_e1_comparison(
                &context,
                arguments.package,
                arguments.kernels,
                input,
                expected,
            )?;
            let passed = report.vllm_envelope_passed;
            println!(
                "{{\"status\":\"{}\",\"batch\":{},\"tokens_per_request\":{},\"compared_values\":{},\"maximum_absolute_error\":{:.9},\"fixed_tolerance\":\"{}\",\"vllm_envelope\":\"{}\"}}",
                if passed { "passed" } else { "failed" },
                report.batch,
                report.tokens_per_request,
                report.compared_values,
                report.maximum_absolute_error,
                if report.fixed_tolerance_passed {
                    "PASS"
                } else {
                    "FAIL"
                },
                if report.vllm_envelope_passed {
                    "PASS"
                } else {
                    "FAIL"
                },
            );
            Ok(passed)
        }
        Mode::Capture { directory, step } => {
            let report = run_capture_comparison(
                &context,
                arguments.package,
                arguments.kernels,
                directory,
                &step,
            )?;
            Ok(report.passed)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("layer0-run: {error}");
            let mut source = error.source();
            while let Some(error) = source {
                eprintln!("caused by: {error}");
                source = error.source();
            }
            ExitCode::from(2)
        }
    }
}
