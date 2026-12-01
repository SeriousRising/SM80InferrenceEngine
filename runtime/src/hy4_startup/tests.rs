use super::*;
use crate::execution_package::hy4::ReferencePackage;
use crate::host_tensors::MappedFile;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "hy4-startup-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn rows(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn repeated_passes_scope_restoration_and_only_successful_copy_bytes() {
    let dir = Directory::new();
    let path = dir.0.join("startup.jsonl");
    let receipt = Receipt::create(&path, json!({"probe":true})).unwrap();
    assert!(!enabled());
    {
        let _main = receipt.observer.enter("service");
        let _time = span("worker_handshake");
        std::thread::scope(|threads| {
            threads
                .spawn(|| {
                    assert!(!enabled());
                    let _worker = receipt.observer.enter("worker");
                    for rank in ["rank0", "rank1"] {
                        let _rank = scope(rank);
                        for _ in 0..2 {
                            timed("read_sha", || verified("pread_sha", Path::new("shard"), 17));
                            h2d("h2d_enqueue", 17, || Ok::<_, ()>(())).unwrap();
                        }
                        assert!(h2d("h2d_enqueue", 19, || Err::<(), _>("rejected")).is_err());
                    }
                    verified("read_sha", Path::new("worker-only"), 1);
                })
                .join()
                .unwrap()
        });
    }
    assert!(!enabled());
    verified("read_sha", Path::new("after_start"), 99);
    receipt.finish("probe", Value::Null).unwrap();
    let events = rows(&path);
    assert_eq!(events.len(), 2);
    let end = &events[1];
    for rank in ["rank0", "rank1"] {
        let file = end["verified_files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["scope"] == rank)
            .unwrap();
        assert_eq!(
            (file["ranges"].as_u64(), file["verified_bytes"].as_u64()),
            (Some(2), Some(34))
        );
        let copy = end["pinned_h2d"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["scope"] == rank)
            .unwrap();
        assert_eq!(
            (copy["copies"].as_u64(), copy["submitted_bytes"].as_u64()),
            (Some(2), Some(34))
        );
    }
    assert_eq!(end["verified_files"].as_array().unwrap().len(), 3);
    assert_eq!(end["pinned_h2d"].as_array().unwrap().len(), 2);
    assert!(end["physical_storage_read_bytes"].is_null());
    assert!(end["h2d_device_ns"].is_null());
    assert_eq!(end["instrumentation_added_cuda_syncs"], 0);
    assert!(Receipt::create(&path, Value::Null).is_err());
}

#[tokio::test]
async fn normal_entry_distinguishes_dry_run_and_failed_tokenizer_authentication() {
    let dir = Directory::new();
    let dry = dir.0.join("dry.jsonl");
    crate::serve::hy4_native::run(vec![]).await.unwrap();
    assert!(fs::read_dir(&dir.0).unwrap().next().is_none());
    let args = |path: &Path| vec!["--startup-trace".into(), path.display().to_string()];
    crate::serve::hy4_native::run(args(&dry)).await.unwrap();
    assert_eq!(rows(&dry)[1]["outcome"], "dry_run");
    fs::write(dir.0.join("tokenizer_config.json"), b"changed").unwrap();
    let failed = dir.0.join("failed.jsonl");
    let mut cmd = args(&failed);
    cmd.extend(["--tokenizer-dir".into(), dir.0.display().to_string()]);
    let error = crate::serve::hy4_native::run(cmd).await.unwrap_err();
    let output = rows(&failed);
    assert!(error.contains("differs from pinned"));
    assert_eq!(output[1]["detail"]["error"], error);
    assert_eq!(output[1]["outcome"], "failed");
    assert_eq!(output[1]["verified_files"], json!([]));
    assert!(
        output[1]["timings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["stage"] == "tokenizer_file_read_sha")
    );
}

/// Runs the same ReferencePackage::open as normal rank startup on a caller-staged package.
#[test]
#[ignore = "requires an independently pinned real Hy4 package and its checkpoint"]
fn staged_package_authentication_receipt() {
    let path = PathBuf::from(std::env::var_os("SM80_HY4_PACKAGE").unwrap());
    let checkpoint = PathBuf::from(std::env::var_os("SM80_HY4_CHECKPOINT").unwrap());
    let digest = std::env::var("SM80_HY4_MANIFEST_SHA256").unwrap();
    let output = PathBuf::from(std::env::var_os("SM80_HY4_STARTUP_RECEIPT").unwrap());
    let receipt = Receipt::create(
        &output,
        json!({
            "entry_point":"CPU ReferencePackage::open", "package":path, "manifest_sha256":digest,
            "checkpoint_dir":checkpoint,"page_cache":"uncontrolled",
        }),
    )
    .unwrap();
    let (host, device) = {
        let _scope = receipt.observer.enter("cpu_package");
        let _time = span("package_open");
        let file = MappedFile::open(&path).unwrap();
        let source = ReferencePackage::open(file.bytes(), &digest, &checkpoint).unwrap();
        let m = source.manifest();
        (m.host_tensors.len(), m.device_tensors.len())
    };
    receipt
        .finish(
            "cpu_package_verified",
            json!({"host_tensors":host,"device_tensors":device}),
        )
        .unwrap();
}

#[test]
#[ignore = "requires a real DFly2 package, shared checkpoint shard and pinned cubin; CPU driver mock"]
fn staged_dfly_startup_receipt() {
    use crate::cuda::{Context, ffi::mock};
    use crate::hy4_dfly::{DflyKernelPack, DflyModel, ResidentDfly};
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let package = path("SM80_HY4_PACKAGE");
    let checkpoint = path("SM80_HY4_CHECKPOINT");
    let digest = std::env::var("SM80_HY4_MANIFEST_SHA256").unwrap();
    let cubin = path("SM80_HY4_DFLY_CUBIN");
    let cubin_pin = std::env::var("SM80_HY4_DFLY_CUBIN_SHA256").unwrap();
    let output = path("SM80_HY4_STARTUP_RECEIPT");
    let receipt = Receipt::create(
        &output,
        json!({
            "entry_point":"ResidentDfly::load with CPU CUDA driver mock","rank":1,
            "package":package,"manifest_sha256":digest,"checkpoint_dir":checkpoint,
            "cubin":cubin,"cubin_sha256":cubin_pin,"page_cache":"uncontrolled",
        }),
    )
    .unwrap();
    let (calls, bytes) = {
        let _scope = receipt.observer.enter("dfly2");
        let _time = span("dfly_load");
        let pack = DflyKernelPack::open(&cubin, &cubin_pin).unwrap();
        let model = timed("dfly_model_open", || {
            DflyModel::load(&package, &digest, &checkpoint)
        })
        .unwrap();
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 1).unwrap();
        let stream = ctx.stream().unwrap();
        let _draft = timed("dfly_resident_load", || {
            ResidentDfly::load(&model, &ctx, &stream, &pack)
        })
        .unwrap();
        let uploads = mock::uploads();
        (
            uploads.len(),
            uploads.iter().map(|u| u.bytes as u64).sum::<u64>(),
        )
    };
    receipt
        .finish(
            "cpu_mock_dfly_loaded",
            json!({"mock_driver_h2d_calls":calls,"mock_driver_h2d_bytes":bytes}),
        )
        .unwrap();
    let result = &rows(&output)[1];
    let observed = result["pinned_h2d"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["submitted_bytes"].as_u64().unwrap())
        .sum::<u64>();
    assert_eq!(observed, bytes);
    let files = result["verified_files"].as_array().unwrap();
    let full = files
        .iter()
        .find(|s| s["pass"] == "dfly_whole_shard_mmap_sha")
        .unwrap();
    assert_eq!(
        full["verified_bytes"],
        fs::metadata(full["source"].as_str().unwrap())
            .unwrap()
            .len()
    );
    let ranges = files
        .iter()
        .find(|s| s["pass"] == "dfly_range_mmap_sha")
        .unwrap();
    assert_eq!(ranges["ranges"], 138);
    assert_eq!(ranges["verified_bytes"], 719_545_738u64);
}
