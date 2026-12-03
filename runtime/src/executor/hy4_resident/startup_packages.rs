use super::RankSource;
use crate::execution_package::hy4::{ReferencePackage, RoutedUpload};
use crate::host_tensors::{MappedFile, OpenedFileIdentity};
use crate::hy4_startup as startup;
use std::path::Path;
use std::thread;

pub(crate) const RANK_HOST_OVERLAP_STACK_BYTES: usize = 256 * 1024;

pub(super) fn load_pair<R>(
    sources: &[RankSource; 2],
    checkpoint: &Path,
    routed_upload: RoutedUpload,
    overlap: bool,
    mut load: impl FnMut(usize, &ReferencePackage<'_>) -> Result<R, String>,
) -> Result<([R; 2], Option<OpenedFileIdentity>), String> {
    let error0 = |e| format!("Hy4 rank 0: {e}");
    let error1 = |e| format!("Hy4 rank 1: {e}");
    if !overlap {
        let rank0 = startup::scope("rank0");
        let rank0_load = startup::span("rank_load");
        let file0 = MappedFile::open(&sources[0].package).map_err(|e| error0(e.to_string()))?;
        let package0 = ReferencePackage::open_for_routed_upload(
            file0.bytes(),
            &sources[0].manifest_sha256,
            checkpoint,
            routed_upload,
        )
        .map_err(|e| error0(e.to_string()))?;
        let first = load(0, &package0).map_err(error0)?;
        drop(package0);
        drop(rank0_load);
        drop(rank0);

        let _scope = startup::scope("rank1");
        let _load = startup::span("rank_load");
        let file1 = MappedFile::open(&sources[1].package).map_err(|e| error1(e.to_string()))?;
        let package1 = ReferencePackage::open_for_routed_upload(
            file1.bytes(),
            &sources[1].manifest_sha256,
            checkpoint,
            routed_upload,
        )
        .map_err(|e| error1(e.to_string()))?;
        let second = load(1, &package1).map_err(error1)?;
        return Ok(([first, second], None));
    }

    // Full overlap mode: open both rank packages immediately, launch Rank 0 and Rank 1
    // host-tensor SHA-256 verification (Engram tables + embeddings) on background workers
    // at t=0, and overlap them completely with Rank 0 + Rank 1 GPU weight uploads. Both
    // verification handles are ALWAYS joined and identity-checked before returning ready.
    let rank0 = startup::scope("rank0");
    let rank0_load = startup::span("rank_load");
    let file0 = MappedFile::open(&sources[0].package).map_err(|e| error0(e.to_string()))?;
    let (package0_host, deferred0) = ReferencePackage::open_deferred_host(
        file0.bytes(),
        &sources[0].manifest_sha256,
        checkpoint,
        routed_upload,
    )
    .map_err(|e| error0(e.to_string()))?;
    let (file1, identity1) =
        MappedFile::open_tracked(&sources[1].package).map_err(|e| error1(e.to_string()))?;
    let (package1_host, deferred1) = ReferencePackage::open_deferred_host(
        file1.bytes(),
        &sources[1].manifest_sha256,
        checkpoint,
        routed_upload,
    )
    .map_err(|e| error1(e.to_string()))?;

    let ranks = thread::scope(|threads| {
        let observer0 = startup::observer();
        let worker0 = deferred0
            .map(|deferred| {
                thread::Builder::new()
                    .name("hy4-rank0-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer0.as_ref().map(|o| o.enter("rank0"));
                        let _stage = startup::span("host_map_open_verify");
                        deferred.verify(8).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error0(e.to_string()))?;
        let observer1 = startup::observer();
        let id1_ref = &identity1;
        let worker1 = deferred1
            .map(|deferred| {
                thread::Builder::new()
                    .name("hy4-rank1-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer1.as_ref().map(|o| o.enter("rank1"));
                        let _stage = startup::span("rank_host_prepare");
                        id1_ref.verify().map_err(|e| e.to_string())?;
                        deferred.verify(4).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error1(e.to_string()))?;

        let package0 = package0_host
            .verify_device_ranges()
            .map_err(|e| error0(e.to_string()));
        let first = package0.and_then(|pkg| {
            let res = load(0, &pkg).map_err(error0);
            drop(pkg);
            res
        });
        drop(rank0_load);
        drop(rank0);

        let _scope = startup::scope("rank1");
        let _load = startup::span("rank_load");
        let second = match first {
            Ok(first_val) => {
                let res = identity1
                    .verify()
                    .map_err(|e| error1(e.to_string()))
                    .and_then(|()| {
                        package1_host
                            .verify_device_ranges()
                            .map_err(|e| error1(e.to_string()))
                    })
                    .and_then(|pkg1| {
                        pkg1.host_tensors()
                            .verify_startup_identities()
                            .map_err(|e| error1(e.to_string()))?;
                        load(1, &pkg1).map_err(error1)
                    });
                res.map(|second_val| [first_val, second_val])
            }
            Err(e) => Err(e),
        };

        // Always join both background SHA-256 verification workers before dropping
        // the mapped files or returning, even if GPU loading failed.
        let verify0_res = worker0.map(|w| {
            startup::timed("rank0_host_overlap_join", || {
                w.join()
                    .map_err(|_| "rank0 host authentication worker panicked".to_owned())?
            })
        });
        let verify1_res = worker1.map(|w| {
            startup::timed("rank_host_overlap_join", || {
                w.join()
                    .map_err(|_| "rank1 host authentication worker panicked".to_owned())?
            })
        });
        let ranks = second?;
        if let Some(res) = verify0_res {
            res.map_err(error0)?;
        }
        if let Some(res) = verify1_res {
            res.map_err(error1)?;
        }
        identity1.verify().map_err(|e| error1(e.to_string()))?;
        Ok::<_, String>(ranks)
    })?;
    Ok((ranks, Some(identity1)))
}
