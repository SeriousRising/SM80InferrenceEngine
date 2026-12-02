use super::*;
use crate::cuda::{cublaslt, ffi::mock};
use crate::hy4_startup::Receipt;
use serde_json::{Value, json};

fn probe_rank() -> Result<usize, String> {
    match std::env::var("HY4_RESIDENT_PROBE_RANK").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(0),
        Ok("1") => Ok(1),
        _ => Err("HY4_RESIDENT_PROBE_RANK must be 0 or 1".into()),
    }
}

fn with_slice<T>(
    parallel: bool,
    rank: usize,
    run: impl FnOnce(&ReferencePackage<'_>, &Path, Range<usize>) -> Result<T, String>,
) -> Result<T, String> {
    let var = |key| std::env::var(key).map_err(err);
    let qep = MappedFile::open(Path::new(&var("HY4_RESIDENT_SLICE")?)).map_err(err)?;
    let digest = var("HY4_RESIDENT_SLICE_SHA256")?;
    let checkpoint = var("HY4_RESIDENT_CHECKPOINT")?;
    let packs = var("HY4_RESIDENT_PACKS")?;
    let source = ReferencePackage::open_for_routed_upload(
        qep.bytes(),
        &digest,
        Path::new(&checkpoint),
        parallel,
    )
    .map_err(err)?;
    let expected = [Part::Rank0, Part::Rank1][rank];
    let ExecutionShape::Hy4Flash(shape) = source.manifest().shape else {
        unreachable!("validated Hy4 package");
    };
    let span = shape.first_layer as usize..shape.last_layer as usize + 1;
    if shape.part != expected || !span.clone().all(|i| layer_span(rank).contains(&i)) {
        return Err("expected a native package slice of the requested rank".into());
    }
    run(&source, Path::new(&packs), span)
}

fn load_mock_rank<'a>(
    ctx: &'a Context,
    rank: usize,
    source: &ReferencePackage<'_>,
    packs: &Path,
    span: Range<usize>,
) -> Result<Rank<'a>, String> {
    let blas = Blas::with_library(ctx, cublaslt::mock::library()).map_err(err)?;
    let layout = CacheLayout::new(16_384, 16, 0, 6).map_err(err)?;
    Rank::from_source(
        ctx,
        rank,
        &layout,
        span,
        source,
        packs,
        MathMode::Native,
        blas,
    )
}

/// Hash bytes at the driver's copy boundary, and bind each raw batch to the
/// destinations read from the actual repack kernel arguments.
fn submitted_content() -> Value {
    let mut copies = Vec::new();
    let mut batches = Vec::new();
    let launches = mock::launches();
    let mut kernels = launches
        .iter()
        .filter(|l| matches!(l.name.as_str(), "marlin_repack_nvfp4" | "hy4_repack_scales"));
    let uploads = mock::uploads();
    let digests = mock::take_upload_digests();
    assert_eq!(uploads.len(), digests.len());
    for (upload, digest) in uploads.into_iter().zip(digests) {
        let hash = digest.hex();
        if upload.bytes == MoeLayer::PREPACK_EXTRA_DEVICE_BYTES {
            let codes = kernels.next().unwrap();
            let scales = kernels.next().unwrap();
            assert_eq!(codes.name, "marlin_repack_nvfp4");
            assert_eq!(scales.name, "hy4_repack_scales");
            assert_eq!(codes.arguments[0], upload.destination);
            assert_eq!(
                scales.arguments[0],
                upload.destination + upload.bytes as u64 * 8 / 9
            );
            batches.push((codes.arguments[1], scales.arguments[1], hash));
        } else {
            copies.push((upload.destination, upload.bytes, hash));
        }
    }
    assert!(kernels.next().is_none());
    batches.sort_unstable();
    json!({"copies":copies, "batches_by_destination":batches})
}

/// Authenticate the real rank slice and exercise every normal weight loader on the
/// driver mock. Its independent submission log checks the receipt's H2D byte coverage.
#[test]
#[ignore = "requires staged native rank weights and kernel packs; CPU driver mock"]
fn staged_rank_startup_receipt() -> Result<(), String> {
    let var = |key| std::env::var(key).map_err(err);
    let rank = probe_rank()?;
    let parallel = std::env::var_os("SM80_HY4_PARALLEL_ROUTED_UPLOAD").is_some();
    let content = std::env::var_os("SM80_HY4_STARTUP_COPY_DIGESTS").is_some();
    let output = PathBuf::from(var("SM80_HY4_STARTUP_RECEIPT")?);
    let receipt = Receipt::create(
        &output,
        json!({
            "entry_point":"Rank::from_source with CPU CUDA driver mock", "rank":rank,
            "package":var("HY4_RESIDENT_SLICE")?, "manifest_sha256":var("HY4_RESIDENT_SLICE_SHA256")?,
            "checkpoint_dir":var("HY4_RESIDENT_CHECKPOINT")?, "kernel_packs":var("HY4_RESIDENT_PACKS")?,
            "page_cache":"uncontrolled", "arithmetic":"native",
            "parallel_routed_upload":parallel, "copy_digests":content,
        }),
    )?;
    let result = {
        let _scope = receipt.observer.enter(["rank0", "rank1"][rank]);
        with_slice(parallel, rank, |source, packs, span| {
            let _setup = startup::span("mock_rank_setup");
            mock::reset();
            cublaslt::mock::reset();
            if content {
                mock::enable_upload_digests();
            }
            let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
            let layers = span.len();
            let _rank = load_mock_rank(&ctx, rank, source, packs, span)?;
            let ranges: u64 = source
                .manifest()
                .device_tensors
                .iter()
                .flat_map(|t| &t.ranges)
                .map(|r| r.byte_length)
                .sum();
            let uploads = mock::uploads();
            let submitted: usize = uploads.iter().map(|op| op.bytes).sum();
            Ok((
                layers,
                ranges,
                uploads.len(),
                submitted,
                content.then(submitted_content),
            ))
        })
    };
    let (layers, ranges, copies, submitted, content) = result?;
    receipt.finish(
        "cpu_mock_rank_loaded",
        json!({
            "layers":layers,"external_device_manifest_bytes":ranges,
            "mock_driver_h2d_calls":copies,"mock_driver_h2d_bytes":submitted,
            "mock_driver_h2d_content":content,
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

#[test]
#[ignore = "requires staged target weights with at least one routed layer; CPU driver mock"]
fn retries_parallel_routed_upload_after_repack_failure() -> Result<(), String> {
    let rank = probe_rank()?;
    with_slice(true, rank, |source, packs, span| {
        assert!(span.end > 1);
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        mock::fail_once(mock::Operation::LaunchKernel);
        let Err(error) = load_mock_rank(&ctx, rank, source, packs, span.clone()) else {
            panic!("failed repack reported a loaded rank");
        };
        let layer = span.start.max(1);
        assert!(
            error.contains(&format!("loading Hy4 MoE layer {layer}")),
            "{error}"
        );
        assert!(error.contains("cuLaunchKernel"), "{error}");
        assert!(
            mock::uploads()
                .iter()
                .any(|copy| copy.bytes == MoeLayer::PREPACK_EXTRA_DEVICE_BYTES)
        );
        mock::clear_uploads();
        let rank = load_mock_rank(&ctx, rank, source, packs, span)?;
        assert!(!mock::launches().is_empty());
        drop(rank);
        Ok(())
    })
}

#[test]
#[ignore = "requires a private checkpoint directory with symlinks to staged target weights"]
fn rejects_routed_source_replacement_after_open() -> Result<(), String> {
    let rank = probe_rank()?;
    let name = std::env::var("SM80_HY4_REPLACE_PROBE_LINK").map_err(err)?;
    assert_eq!(
        Path::new(&name).file_name().and_then(|s| s.to_str()),
        Some(name.as_str())
    );
    let path = PathBuf::from(std::env::var("HY4_RESIDENT_CHECKPOINT").map_err(err)?).join(name);
    assert!(path.symlink_metadata().map_err(err)?.is_symlink());
    with_slice(true, rank, |source, packs, span| {
        std::fs::rename(&path, path.with_extension("original-link")).map_err(err)?;
        std::fs::write(&path, b"replacement").map_err(err)?;
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let Err(error) = load_mock_rank(&ctx, rank, source, packs, span) else {
            panic!("changed checkpoint reported a loaded rank");
        };
        assert!(
            error.contains("checkpoint file changed during startup"),
            "{error}"
        );
        Ok(())
    })
}
