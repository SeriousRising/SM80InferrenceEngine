use std::error::Error;
use std::path::PathBuf;

use sm80_runtime::cuda::Context;
use sm80_runtime::executor::e1::run_e1_comparison;

fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is required")))
}

#[test]
#[ignore = "requires an approved SM80 GPU window and real layer-0 artifacts"]
fn layer0_gpu() -> Result<(), Box<dyn Error>> {
    let context = Context::new(0)?;
    let info = context.device_info();
    assert_eq!(
        (info.compute_capability_major, info.compute_capability_minor),
        (8, 0),
        "layer0_gpu must run on SM80"
    );
    let report = run_e1_comparison(
        &context,
        path("SM80_EXECUTION_PACKAGE"),
        path("SM80_KERNELS_DIR"),
        path("SM80_LAYER0_INPUT_NPZ"),
        path("SM80_LAYER0_EXPECTED_NPZ"),
    )?;
    println!(
        "layer0 GPU passed: B={}, T={}, {} values, max abs error {:.9}",
        report.batch,
        report.tokens_per_request,
        report.compared_values,
        report.maximum_absolute_error
    );
    Ok(())
}
