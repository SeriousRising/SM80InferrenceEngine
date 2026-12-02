use super::*;

fn probe_routed_upload(parallel: bool) -> RoutedUpload {
    if !parallel {
        RoutedUpload::Serial
    } else if std::env::var_os("SM80_HY4_OFFSET_ROUTED_READERS").is_some() {
        RoutedUpload::OffsetReaders
    } else {
        RoutedUpload::Parallel
    }
}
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
        probe_routed_upload(parallel),
    )
    .map_err(err)?;
    let expected = [Part::Rank0, Part::Rank1][rank];
    let ExecutionShape::Hy4Flash(shape) = source.manifest().shape else {
        unreachable!("validated Hy4 package");
    };
    let span = shape.first_layer as usize..shape.last_layer as usize + 1;
    if shape.part != expected || !span.clone().all(|i| ResidentSplit::DEFAULT.span(rank).contains(&i)) {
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
    mode: MathMode,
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
        mode,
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
            let _rank = load_mock_rank(&ctx, rank, source, packs, span, MathMode::Native)?;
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
        let Err(error) = load_mock_rank(&ctx, rank, source, packs, span.clone(), MathMode::Native) else {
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
        let rank = load_mock_rank(&ctx, rank, source, packs, span, MathMode::Native)?;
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
        let Err(error) = load_mock_rank(&ctx, rank, source, packs, span, MathMode::Native) else {
            panic!("changed checkpoint reported a loaded rank");
        };
        assert!(
            error.contains("checkpoint file changed during startup"),
            "{error}"
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires two staged native rank slices and kernel packs; CPU driver mock"]
fn staged_rank_pair_startup_receipt() -> Result<(), String> {
    let var = |key| std::env::var(key).map_err(err);
    let source = |package, digest| -> Result<RankSource, String> {
        Ok(RankSource {
            package: PathBuf::from(var(package)?),
            manifest_sha256: var(digest)?,
        })
    };
    let sources = [
        source("HY4_RANK0_SLICE", "HY4_RANK0_SLICE_SHA256")?,
        source("HY4_RANK1_SLICE", "HY4_RANK1_SLICE_SHA256")?,
    ];
    let checkpoint = PathBuf::from(var("HY4_RESIDENT_CHECKPOINT")?);
    let packs = PathBuf::from(var("HY4_RESIDENT_PACKS")?);
    let output = PathBuf::from(var("SM80_HY4_STARTUP_RECEIPT")?);
    let overlap = std::env::var_os("SM80_HY4_OVERLAP_RANK_HOST_VERIFY").is_some();
    let expect_overlap = std::env::var_os("SM80_HY4_EXPECT_RANK_HOST_OVERLAP").is_some();
    let digest_copies = std::env::var_os("SM80_HY4_STARTUP_COPY_DIGESTS").is_some();
    let ordered = std::env::var_os("HY4_RESIDENT_ORDERED_PREFILL").is_some();
    let mode = MathMode::select(false, false, ordered, false, false)?;
    let scores = std::env::var_os("HY4_RESIDENT_INDEX_SCORES")
        .map(|path| IndexScoresSource::open(Path::new(&path)))
        .transpose()?;
    if scores.is_some() {
        validate_index_score_controls(&packs)?;
    }
    let fault = std::env::var("SM80_HY4_STARTUP_PAIR_FAULT").unwrap_or_default();
    let receipt = Receipt::create(
        &output,
        json!({
            "entry_point":"rank startup with CPU CUDA driver mock",
            "overlap_rank_host_verify":overlap, "parallel_routed_upload":true,
            "offset_routed_readers":probe_routed_upload(true) == RoutedUpload::OffsetReaders,
            "ordered_prefill":ordered, "index_scores_v1":scores.as_ref().map(IndexScoresSource::identity),
            "rank_manifest_sha256":sources.each_ref().map(|s| &s.manifest_sha256),
            "copy_digests":digest_copies,
        }),
    )?;
    mock::reset();
    cublaslt::mock::reset();
    if digest_copies {
        mock::enable_upload_digests();
    }
    let ctx = [
        Context::with_driver(mock::driver(), 0).map_err(err)?,
        Context::with_driver(mock::driver(), 1).map_err(err)?,
    ];
    let mut owners = Vec::new();
    let result = {
        let _scope = receipt.observer.enter("worker");
        startup_packages::load_pair(&sources, &checkpoint, probe_routed_upload(true), overlap, |rank, source| {
            let _stage = startup::span("mock_owner_load");
            owners.push(rank);
            let ExecutionShape::Hy4Flash(shape) = source.manifest().shape else {
                unreachable!("validated Hy4 package");
            };
            assert_eq!(shape.part, [Part::Rank0, Part::Rank1][rank]);
            if rank == 0 && fault == "rank0-repack" {
                mock::fail_once(mock::Operation::LaunchKernel);
            }
            let span = shape.first_layer as usize..shape.last_layer as usize + 1;
            let loaded = load_mock_rank(&ctx[rank], rank, source, &packs, span, mode)?;
            if rank == 0 && fault == "rank1-checkpoint-replace" {
                let path = checkpoint.join("model-nonexpert-08.safetensors");
                assert!(path.symlink_metadata().map_err(err)?.is_symlink());
                std::fs::rename(&path, path.with_extension("previous")).map_err(err)?;
                std::os::unix::fs::symlink(path.with_extension("alternate"), &path).map_err(err)?;
            }
            Ok((loaded, source.host_tensors().clone()))
        })
        .and_then(|(mut ranks, opened)| {
            if fault == "rank1-package-replace" {
                let path = &sources[1].package;
                std::fs::rename(path, path.with_extension("previous")).map_err(err)?;
                std::fs::write(path, b"replacement rank1 package").map_err(err)?;
            }
            if let Some(file) = opened {
                file.verify().map_err(err)?;
            }
            for (rank, host) in &mut ranks {
                host.verify_startup_identities().map_err(err)?;
                if let Some(source) = &scores {
                    rank.dev.install_index_scores(source)?;
                }
            }
            Ok(())
        })
    };
    drop(ctx);
    let calls = mock::calls();
    for (alloc, free) in [
        (mock::Operation::MemoryAllocate, mock::Operation::MemoryFree),
        (
            mock::Operation::MemoryAllocateHost,
            mock::Operation::MemoryFreeHost,
        ),
        (
            mock::Operation::StreamCreate,
            mock::Operation::StreamDestroy,
        ),
        (
            mock::Operation::ContextCreate,
            mock::Operation::ContextDestroy,
        ),
    ] {
        let count = |op| calls.iter().filter(|&&call| call == op).count();
        assert_eq!(count(alloc), count(free), "{alloc:?} / {free:?}");
    }
    let uploads = mock::uploads();
    let content = digest_copies.then(|| {
        let digests = mock::take_upload_digests();
        assert_eq!(uploads.len(), digests.len());
        let copies: Vec<_> = uploads
            .iter()
            .zip(digests)
            .map(|(u, digest)| (u.destination, u.bytes, digest.hex()))
            .collect();
        let launches: Vec<_> = mock::launches()
            .into_iter()
            .map(|l| (l.name, l.grid, l.block, l.shared_memory_bytes, l.arguments))
            .collect();
        json!({"ordered_copies":copies,"ordered_launches":launches})
    });
    receipt.finish(
        if result.is_ok() {
            "cpu_mock_pair_loaded"
        } else {
            "cpu_mock_pair_failed"
        },
        json!({
            "owner_ranks":owners, "upload_calls":uploads.len(),
            "upload_bytes":uploads.iter().map(|u| u.bytes).sum::<usize>(),
            "ordered_submission_content":content, "error":result.as_ref().err(),
        }),
    )?;
    result?;
    let raw = std::fs::read_to_string(output).map_err(err)?;
    let end: Value = serde_json::from_str(raw.lines().last().unwrap()).map_err(err)?;
    let timings = end["timings"].as_array().unwrap();
    let stage = |scope: &str, name: &str| {
        timings
            .iter()
            .find(|row| row["scope"] == scope && row["stage"] == name)
    };
    let left = stage("rank0", "mock_owner_load").unwrap();
    let right = stage("rank1", "host_map_open_verify").unwrap();
    let left_end = left["last_end_ns"].as_u64().unwrap();
    let right_begin = right["first_start_ns"].as_u64().unwrap();
    assert_eq!(owners, [0, 1]);
    if expect_overlap {
        assert!(
            right_begin < left_end,
            "rank 1 host hashing started after rank 0 loading"
        );
    }
    let device = stage("rank1", "device_preverify_read_sha").unwrap();
    let device_begin = device["first_start_ns"].as_u64().unwrap();
    assert!(device_begin >= left_end);
    assert!(device_begin >= right["last_end_ns"].as_u64().unwrap());
    Ok(())
}
