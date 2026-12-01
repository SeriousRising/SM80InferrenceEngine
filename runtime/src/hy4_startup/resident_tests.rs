use super::*;
use crate::cuda::{cublaslt, ffi::mock};
use crate::hy4_startup::Receipt;
use serde_json::{Value, json};

/// Authenticate the real L0..N rank slice and exercise every normal weight loader on the
/// driver mock. Its independent submission log checks the receipt's H2D byte coverage.
#[test]
#[ignore = "requires staged native rank-zero weights and kernel packs; CPU driver mock"]
fn staged_rank_startup_receipt() -> Result<(), String> {
    let var = |key| std::env::var(key).map_err(err);
    let output = PathBuf::from(var("SM80_HY4_STARTUP_RECEIPT")?);
    let receipt = Receipt::create(
        &output,
        json!({
            "entry_point":"Rank::from_source with CPU CUDA driver mock", "rank":0,
            "package":var("HY4_RESIDENT_SLICE")?, "manifest_sha256":var("HY4_RESIDENT_SLICE_SHA256")?,
            "checkpoint_dir":var("HY4_RESIDENT_CHECKPOINT")?, "kernel_packs":var("HY4_RESIDENT_PACKS")?,
            "page_cache":"uncontrolled", "arithmetic":"native",
        }),
    )?;
    let result = {
        let _scope = receipt.observer.enter("rank0");
        super::tests::with_slice(|source, packs, layers| {
            let _setup = startup::span("mock_rank_setup");
            mock::reset();
            cublaslt::mock::reset();
            let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
            let blas = Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?;
            let layout = CacheLayout::new(16_384, 16, 0, 6).map_err(err)?;
            let _rank = Rank::from_source(
                &ctx,
                0,
                &layout,
                0..layers,
                source,
                packs,
                MathMode::Native,
                blas,
            )?;
            let ranges: u64 = source
                .manifest()
                .device_tensors
                .iter()
                .flat_map(|t| &t.ranges)
                .map(|r| r.byte_length)
                .sum();
            let uploads = mock::uploads();
            let submitted: usize = uploads.iter().map(|op| op.bytes).sum();
            Ok((layers, ranges, uploads.len(), submitted))
        })
    };
    let (layers, ranges, copies, submitted) = result?;
    receipt.finish(
        "cpu_mock_rank_loaded",
        json!({
            "layers":layers,"external_device_manifest_bytes":ranges,
            "mock_driver_h2d_calls":copies,"mock_driver_h2d_bytes":submitted,
        }),
    )?;
    let raw = std::fs::read_to_string(output).map_err(err)?;
    let end: Value = serde_json::from_str(raw.lines().last().unwrap()).map_err(err)?;
    let sizes = end["pinned_h2d"].as_array().unwrap();
    assert_eq!(
        sizes
            .iter()
            .map(|s| s["copies"].as_u64().unwrap())
            .sum::<u64>(),
        copies as u64
    );
    assert_eq!(
        sizes
            .iter()
            .map(|s| s["submitted_bytes"].as_u64().unwrap())
            .sum::<u64>(),
        submitted as u64
    );
    let reloaded = end["verified_files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| {
            matches!(
                row["pass"].as_str(),
                Some("device_upload_pread_sha" | "moe_tensor_pread_sha" | "moe_plane_pread_sha")
            )
        })
        .map(|s| s["verified_bytes"].as_u64().unwrap())
        .sum::<u64>();
    assert_eq!(reloaded, ranges);
    Ok(())
}
