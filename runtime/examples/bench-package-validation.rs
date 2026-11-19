//! Time the native loader's CPU manifest parse and embedded-tensor validation.
//! Run in release mode. Host tables and external device ranges are checked later during loading.

use sm80_runtime::execution_package::ExecutionPackage;
use sm80_runtime::host_tensors::MappedFile;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: bench-package-validation PACKAGE.qep")?;
    let mapped = MappedFile::open(Path::new(&path))?;
    let start = Instant::now();
    let package = ExecutionPackage::parse(mapped.bytes())?;
    let parsed = Instant::now();
    let validated = package.validate()?;
    let done = Instant::now();
    let manifest = validated.manifest();
    let embedded_bytes: u64 = manifest.tensors.iter().map(|t| t.byte_length).sum();
    let ranges: usize = manifest.device_tensors.iter().map(|t| t.ranges.len()).sum();
    println!(
        "{}",
        serde_json::json!({
            "parse_ms": (parsed - start).as_secs_f64() * 1000.0,
            "validate_ms": (done - parsed).as_secs_f64() * 1000.0,
            "total_ms": (done - start).as_secs_f64() * 1000.0,
            "embedded_tensors": manifest.tensors.len(),
            "embedded_bytes_verified": embedded_bytes,
            "device_ranges_parsed": ranges,
        })
    );
    Ok(())
}
