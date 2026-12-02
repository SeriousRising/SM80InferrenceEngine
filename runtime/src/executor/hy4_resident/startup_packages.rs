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
    let rank0 = startup::scope("rank0");
    let rank0_load = startup::span("rank_load");
    let file0 = MappedFile::open(&sources[0].package).map_err(|e| error0(e.to_string()))?;
    let package0 = ReferencePackage::verify_host(
        file0.bytes(),
        &sources[0].manifest_sha256,
        checkpoint,
        routed_upload,
        overlap,
    )
    .and_then(|package| package.verify_device_ranges())
    .map_err(|e| error0(e.to_string()))?;
    let early = overlap
        .then(|| MappedFile::open_tracked(&sources[1].package))
        .transpose()
        .map_err(|e| error1(e.to_string()))?;

    let ranks = thread::scope(|threads| {
        let worker = early
            .as_ref()
            .map(|(file, identity)| {
                let observer = startup::observer();
                thread::Builder::new()
                    .name("hy4-rank1-auth".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer.as_ref().map(|o| o.enter("rank1"));
                        let _stage = startup::span("rank_host_prepare");
                        identity.verify().map_err(|e| e.to_string())?;
                        ReferencePackage::verify_host(
                            file.bytes(),
                            &sources[1].manifest_sha256,
                            checkpoint,
                            routed_upload,
                            true,
                        )
                        .map_err(|e| e.to_string())
                    })
                    .map(|worker| (identity, worker))
            })
            .transpose()
            .map_err(|e| error1(e.to_string()))?;
        let first = load(0, &package0).map_err(error0);
        drop(package0);
        drop(rank0_load);
        drop(rank0);

        let _scope = startup::scope("rank1");
        let _load = startup::span("rank_load");
        // Join on rank 0 failure too, before releasing the opened files or returning.
        let pending = worker.map(|(identity, worker)| {
            let host = startup::timed("rank_host_overlap_join", || {
                worker
                    .join()
                    .map_err(|_| "host authentication worker panicked".to_owned())?
            });
            (identity, host)
        });
        let first = first?;
        let file1;
        let package1 = if let Some((identity, result)) = pending {
            let host = result.map_err(error1)?;
            identity.verify().map_err(|e| error1(e.to_string()))?;
            host.verify_device_ranges()
        } else {
            file1 = MappedFile::open(&sources[1].package).map_err(|e| error1(e.to_string()))?;
            ReferencePackage::open_for_routed_upload(
                file1.bytes(),
                &sources[1].manifest_sha256,
                checkpoint,
                routed_upload,
            )
        };
        let package1 = package1.map_err(|e| error1(e.to_string()))?;
        if overlap {
            package1
                .host_tensors()
                .verify_startup_identities()
                .map_err(|e| error1(e.to_string()))?;
        }
        let second = load(1, &package1).map_err(error1)?;
        Ok::<_, String>([first, second])
    })?;
    Ok((ranks, early.map(|(_, identity)| identity)))
}
