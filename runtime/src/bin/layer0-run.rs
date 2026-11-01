use std::error::Error;
use std::path::PathBuf;

use sm80_runtime::cuda::Context;
use sm80_runtime::executor::e1::run_e1_comparison;

struct Arguments {
    package: PathBuf,
    kernels: PathBuf,
    input: PathBuf,
    expected: PathBuf,
    device: i32,
}

fn arguments() -> Result<Option<Arguments>, String> {
    let mut package = None;
    let mut kernels = None;
    let mut input = None;
    let mut expected = None;
    let mut device = 0;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" {
            println!(
                "usage: layer0-run --package FILE.qep --kernels DIR --input INPUT.npz --expected EXPECTED.npz [--device N]"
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
            "--device" => {
                device = value
                    .parse()
                    .map_err(|_| "--device must be an integer".to_owned())?
            }
            _ => return Err(format!("unknown argument {argument}")),
        }
    }
    Ok(Some(Arguments {
        package: package.ok_or_else(|| "--package is required".to_owned())?,
        kernels: kernels.ok_or_else(|| "--kernels is required".to_owned())?,
        input: input.ok_or_else(|| "--input is required".to_owned())?,
        expected: expected.ok_or_else(|| "--expected is required".to_owned())?,
        device,
    }))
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
    let report = run_e1_comparison(
        &context,
        arguments.package,
        arguments.kernels,
        arguments.input,
        arguments.expected,
    )?;
    println!(
        "{{\"status\":\"passed\",\"batch\":{},\"tokens_per_request\":{},\"compared_values\":{},\"maximum_absolute_error\":{:.9}}}",
        report.batch,
        report.tokens_per_request,
        report.compared_values,
        report.maximum_absolute_error
    );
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
        std::process::exit(1);
    }
}
