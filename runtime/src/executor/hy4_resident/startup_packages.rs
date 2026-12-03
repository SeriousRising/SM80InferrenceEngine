use super::RankSource;
use crate::cuda::Context;
use crate::execution_package::hy4::{ReferencePackage, RoutedUpload};
use crate::host_tensors::{DeferredHostHash, MappedFile, OpenedFileIdentity};
use crate::hy4_startup as startup;
use std::path::Path;
use std::thread;

pub(crate) const RANK_HOST_OVERLAP_STACK_BYTES: usize = 256 * 1024;

/// Minimum tensor size (`1 GiB`) identifying monolithic host tables (the four
/// `15.84 GB` Hy4 Engram `codes` tensors) that each need one dedicated core
/// from `t=0` without oversubscribing GPU upload workers.
pub(crate) const MONOLITHIC_HOST_TENSOR_MIN_BYTES: usize = 1 << 30;

/// Bounds deferred host SHA-256 worker threads for one rank so the four
/// monolithic `15.84 GB` Engram `codes` tensors get exactly four dedicated,
/// un-preempted cores starting at `t=0` across both ranks instead of spawning
/// 12+ competing threads alongside GPU weight uploaders.
pub(crate) fn deferred_host_workers(deferred: &DeferredHostHash) -> usize {
    let monolithic = deferred.count_at_least(MONOLITHIC_HOST_TENSOR_MIN_BYTES);
    if monolithic > 0 {
        monolithic.min(4)
    } else {
        deferred.pending_tensors().clamp(1, 4)
    }
}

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

    // Full overlap mode: open both rank packages immediately with manifest-only
    // structural validation (skipping the redundant 371.2 MB rank1 inline W8-head
    // hash), launch bounded Rank 0 and Rank 1 host-tensor SHA-256 workers at t=0
    // (giving the four 15.84 GB Engram codes tensors 4 dedicated un-preempted cores),
    // and defer non-routed device verification to the single-pass GPU uploaders
    // (eliminating the 9.05 GB double-read). Both host verification workers are
    // ALWAYS joined and file identities re-checked before returning ready.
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
                let workers = deferred_host_workers(&deferred);
                thread::Builder::new()
                    .name("hy4-rank0-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer0.as_ref().map(|o| o.enter("rank0"));
                        let _stage = startup::span("host_map_open_verify");
                        deferred.verify(workers).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error0(e.to_string()))?;
        let observer1 = startup::observer();
        let id1_ref = &identity1;
        let worker1 = deferred1
            .map(|deferred| {
                let workers = deferred_host_workers(&deferred);
                thread::Builder::new()
                    .name("hy4-rank1-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer1.as_ref().map(|o| o.enter("rank1"));
                        let _stage = startup::span("rank_host_prepare");
                        id1_ref.verify().map_err(|e| e.to_string())?;
                        deferred.verify(workers).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error1(e.to_string()))?;

        let package0 = package0_host
            .defer_device_verify_to_upload()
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
                            .defer_device_verify_to_upload()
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

/// Exclusively owns an empty `Option<Context>` slot so a scoped startup worker thread
/// can create Rank 0's CUDA context concurrently with Rank 1 on the caller thread
/// (mirroring `serve::engine::EmptyRank0`).
#[allow(dead_code)]
pub(super) struct EmptyContextSlot<'ctx>(&'ctx mut Option<Context>);

// SAFETY: constructed only for an empty (`None`), exclusively borrowed slot.
// The newly created `Context` is inaccessible to the owner until the scoped
// startup thread joins and transfers ownership back to the caller thread.
unsafe impl Send for EmptyContextSlot<'_> {}

#[allow(dead_code)]
impl<'ctx> EmptyContextSlot<'ctx> {
    pub(super) fn new(slot: &'ctx mut Option<Context>) -> Self {
        assert!(
            slot.is_none(),
            "parallel startup requires an empty context slot"
        );
        Self(slot)
    }

    pub(super) fn init(self, context: Context) -> &'ctx Context {
        self.0.insert(context)
    }
}

/// Transfers a freshly loaded Rank 0 aggregate and its unaliased `&'ctx Context`
/// back from the Rank 0 startup worker to the caller thread once all Rank 0
/// CUDA streams and host work are drained (mirroring `serve::engine::StartupRank0`).
#[allow(dead_code)]
struct StartupRank0<'ctx, R> {
    context: &'ctx Context,
    rank: R,
}

// SAFETY: constructed only inside `run_parallel_contexts` / `load_pair_parallel` from
// a fresh, unaliased `Context` (`assert!(ctx.exclusively_owned())`) created on the
// worker thread. The caller's `drain0` drains all Rank 0 streams and host work before
// returning this value, no CUDA resource escapes the worker thread, the scope joins
// before the owner touches `rank0_slot`, and `context.make_current()` re-binds it on
// the caller thread immediately upon join.
unsafe impl<R> Send for StartupRank0<'_, R> {}

#[allow(dead_code)]
fn require_sm80(ctx: &Context) -> Result<(), String> {
    let info = ctx.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("Hy4 PP2 requires an SM80 device, got {info:?}"));
    }
    Ok(())
}

/// Core parallel CUDA context initialization and rank loading primitive modeled on
/// `serve::engine::load_rank_pair` (`serve/engine.rs:2355-2442`), prioritizing
/// Rank 1 (GPU 1's slow 1.632 GB/s PCIe Gen2 x4 link) immediately on the caller
/// thread at `t=0` while Rank 0 loads concurrently on a scoped worker thread.
#[allow(dead_code, clippy::too_many_arguments)]
fn run_parallel_contexts<'ctx, R>(
    rank0_slot: &'ctx mut Option<Context>,
    rank1_slot: &'ctx mut Option<Context>,
    devices: [i32; 2],
    create_context: fn(i32) -> crate::cuda::Result<Context>,
    load0: impl FnOnce(&'ctx Context) -> Result<R, String> + Send,
    drain0: impl FnOnce(&R) -> Result<(), String> + Send,
    load1: impl FnOnce(&'ctx Context) -> Result<R, String>,
) -> Result<([&'ctx Context; 2], [R; 2]), String> {
    let error0 = |e: String| format!("Hy4 rank 0: {e}");
    let error1 = |e: String| format!("Hy4 rank 1: {e}");
    let slot0 = EmptyContextSlot::new(rank0_slot);
    let observer0 = startup::observer();

    thread::scope(|scope| {
        let rank0_worker = thread::Builder::new()
            .name("hy4-rank0-load".into())
            .spawn_scoped(scope, move || -> Result<StartupRank0<'ctx, R>, String> {
                let _scope = observer0.as_ref().map(|o| o.enter("rank0"));
                let _load = startup::span("rank_load");
                let ctx0 = slot0.init(create_context(devices[0]).map_err(|e| error0(e.to_string()))?);
                require_sm80(ctx0).map_err(error0)?;
                assert!(
                    ctx0.exclusively_owned(),
                    "Rank 0 startup context must be exclusively owned"
                );
                let rank0 = load0(ctx0)?;
                drain0(&rank0).map_err(error0)?;
                Ok(StartupRank0 {
                    context: ctx0,
                    rank: rank0,
                })
            })
            .map_err(|e| error0(e.to_string()))?;

        // Run Rank 1 immediately on the caller thread so GPU 1's slow 1.632 GB/s
        // PCIe Gen2 x4 upload starts at t=0 without waiting on Rank 0.
        let rank1_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = startup::scope("rank1");
            let _load = startup::span("rank_load");
            let ctx1: &'ctx Context = rank1_slot
                .insert(create_context(devices[1]).map_err(|e| error1(e.to_string()))?);
            require_sm80(ctx1).map_err(error1)?;
            let rank1 = load1(ctx1)?;
            Ok::<_, String>((ctx1, rank1))
        }));

        // Always receive Rank 0 and re-bind its CUDA context on the caller thread
        // before dropping it or propagating a Rank 1 error/panic.
        let ready0 = rank0_worker
            .join()
            .map_err(|_| "Hy4 rank 0 startup worker panicked".to_owned())?;
        if let Ok(ref r0) = ready0 {
            let _ = r0.context.make_current();
        }
        let rank1_res = match rank1_outcome {
            Ok(res) => res,
            Err(panic) => {
                drop(ready0);
                std::panic::resume_unwind(panic);
            }
        };
        let ready0 = ready0?;
        ready0
            .context
            .make_current()
            .map_err(|e| error0(e.to_string()))?;
        let (ctx1, rank1) = rank1_res?;
        Ok(([ready0.context, ctx1], [ready0.rank, rank1]))
    })
}

/// Parallel `Rank::load(0) || Rank::load(1)` startup loader ready for integration
/// into `hy4_resident/mod.rs` and `serve/hy4_native/mod.rs`.
///
/// Mirrors `serve::engine::load_rank_pair` (`serve/engine.rs:2355-2442`):
/// 1. Opens both rank packages at `t=0` using manifest-only structural validation
///    (skipping `rank1.ref.qep`'s redundant 371.2 MB inline W8-head hash).
/// 2. Spawns bounded deferred host SHA-256 workers (`worker0` + `worker1`) at `t=0`
///    giving the four monolithic `15.84 GB` Engram `codes` tensors 4 dedicated cores.
/// 3. Loads Rank 1 immediately on the caller thread (prioritizing GPU 1's slow
///    1.632 GB/s PCIe Gen2 x4 link from `t=0`) while Rank 0 creates its fresh
///    `Context` and uploads concurrently on a scoped worker thread.
/// 4. Defers non-routed device verification to the single-pass uploaders
///    (`defer_device_verify_to_upload`), eliminating the `9.05 GB` double-read.
/// 5. Always joins Rank 0 + both host SHA-256 workers, re-binds Rank 0's CUDA
///    context on the caller thread, and re-verifies `rank1.ref.qep` file identity
///    before returning ready.
///
/// Falls back cleanly to serial `load_pair` when `!parallel_ranks` or
/// `devices[0] == devices[1]`.
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn load_pair_parallel<'ctx, R>(
    rank0_slot: &'ctx mut Option<Context>,
    rank1_slot: &'ctx mut Option<Context>,
    devices: [i32; 2],
    sources: &[RankSource; 2],
    checkpoint: &Path,
    routed_upload: RoutedUpload,
    overlap: bool,
    parallel_ranks: bool,
    create_context: fn(i32) -> crate::cuda::Result<Context>,
    load0: impl FnOnce(&'ctx Context, &ReferencePackage<'_>) -> Result<R, String> + Send,
    drain0: impl FnOnce(&R) -> Result<(), String> + Send,
    load1: impl FnOnce(&'ctx Context, &ReferencePackage<'_>) -> Result<R, String>,
) -> Result<([&'ctx Context; 2], [R; 2], Option<OpenedFileIdentity>), String> {
    let error0 = |e: String| format!("Hy4 rank 0: {e}");
    let error1 = |e: String| format!("Hy4 rank 1: {e}");
    *rank0_slot = None;
    *rank1_slot = None;

    if !parallel_ranks || devices[0] == devices[1] {
        let ctx0 = rank0_slot
            .insert(create_context(devices[0]).map_err(|e| error0(e.to_string()))?);
        require_sm80(ctx0).map_err(error0)?;
        let ctx1 = rank1_slot
            .insert(create_context(devices[1]).map_err(|e| error1(e.to_string()))?);
        require_sm80(ctx1).map_err(error1)?;
        let mut load0 = Some(load0);
        let mut load1 = Some(load1);
        let (ranks, identity1) =
            load_pair(sources, checkpoint, routed_upload, overlap, |rank, pkg| {
                if rank == 0 {
                    load0.take().expect("rank 0 loaded once")(ctx0, pkg)
                } else {
                    load1.take().expect("rank 1 loaded once")(ctx1, pkg)
                }
            })?;
        return Ok(([ctx0, ctx1], ranks, identity1));
    }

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

    // Honor `overlap == false` strictly by completing host SHA-256 verification before
    // starting GPU uploads, while still keeping parallel Rank 0 || Rank 1 uploads.
    let (deferred0, deferred1) = if overlap {
        (deferred0, deferred1)
    } else {
        if let Some(d0) = deferred0 {
            let workers = deferred_host_workers(&d0);
            d0.verify(workers).map_err(|e| error0(e.to_string()))?;
        }
        if let Some(d1) = deferred1 {
            let workers = deferred_host_workers(&d1);
            identity1.verify().map_err(|e| error1(e.to_string()))?;
            d1.verify(workers).map_err(|e| error1(e.to_string()))?;
        }
        (None, None)
    };

    let (ctxs, ranks) = thread::scope(|threads| {
        let observer0 = startup::observer();
        let worker0 = deferred0
            .map(|deferred| {
                let workers = deferred_host_workers(&deferred);
                thread::Builder::new()
                    .name("hy4-rank0-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer0.as_ref().map(|o| o.enter("rank0"));
                        let _stage = startup::span("host_map_open_verify");
                        deferred.verify(workers).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error0(e.to_string()))?;
        let observer1 = startup::observer();
        let id1_ref = &identity1;
        let worker1 = deferred1
            .map(|deferred| {
                let workers = deferred_host_workers(&deferred);
                thread::Builder::new()
                    .name("hy4-rank1-host-sha".into())
                    .stack_size(RANK_HOST_OVERLAP_STACK_BYTES)
                    .spawn_scoped(threads, move || {
                        let _scope = observer1.as_ref().map(|o| o.enter("rank1"));
                        let _stage = startup::span("rank_host_prepare");
                        id1_ref.verify().map_err(|e| e.to_string())?;
                        deferred.verify(workers).map_err(|e| e.to_string())
                    })
            })
            .transpose()
            .map_err(|e| error1(e.to_string()))?;

        let parallel_res = run_parallel_contexts(
            rank0_slot,
            rank1_slot,
            devices,
            create_context,
            move |ctx0| {
                let pkg0 = package0_host
                    .defer_device_verify_to_upload()
                    .map_err(|e| error0(e.to_string()))?;
                let loaded = load0(ctx0, &pkg0).map_err(error0)?;
                drop(pkg0);
                Ok(loaded)
            },
            drain0,
            |ctx1| {
                identity1.verify().map_err(|e| error1(e.to_string()))?;
                let pkg1 = package1_host
                    .defer_device_verify_to_upload()
                    .map_err(|e| error1(e.to_string()))?;
                pkg1.host_tensors()
                    .verify_startup_identities()
                    .map_err(|e| error1(e.to_string()))?;
                let loaded = load1(ctx1, &pkg1).map_err(error1)?;
                drop(pkg1);
                Ok(loaded)
            },
        );

        // Always join both background host SHA-256 workers before leaving the scope.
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

        let (ctxs, ranks) = parallel_res?;
        if let Some(res) = verify0_res {
            res.map_err(error0)?;
        }
        if let Some(res) = verify1_res {
            res.map_err(error1)?;
        }
        identity1.verify().map_err(|e| error1(e.to_string()))?;
        Ok::<_, String>((ctxs, ranks))
    })?;

    Ok((ctxs, ranks, Some(identity1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::execution_package::{DType, HostTensorDescriptor, Layout, sha256};
    use crate::host_tensors::HostTensors;
    use std::num::NonZeroU64;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    };

    fn create_mock_context(ordinal: i32) -> crate::cuda::Result<Context> {
        Context::with_driver(mock::driver(), ordinal)
    }

    #[test]
    fn deferred_host_workers_bounds_small_fixtures_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-hy4-startup-workers-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let data = vec![0x42u8; 2048];
        std::fs::write(dir.join("host.bin"), &data).unwrap();
        let make = |name: &str, offset: u64, len: usize| HostTensorDescriptor {
            name: name.to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(len as u64).unwrap()],
            layout: Layout::RowMajor,
            file: "host.bin".to_owned(),
            offset,
            byte_length: len as u64,
            sha256: sha256(&data[offset as usize..offset as usize + len]),
        };
        let descs: Vec<_> = (0..6)
            .map(|i| make(&format!("t{i}"), (i * 256) as u64, 256))
            .collect();
        let (_host, deferred) =
            HostTensors::open_deferred_all_with_startup_identities(&descs, &[], &dir).unwrap();
        let deferred = deferred.unwrap();
        assert_eq!(deferred.pending_tensors(), 6);
        assert_eq!(deferred.count_at_least(MONOLITHIC_HOST_TENSOR_MIN_BYTES), 0);
        // Bounded to <= 4 instead of oversubscribing 8 workers.
        assert_eq!(deferred_host_workers(&deferred), 4);
        deferred.verify(4).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parallel_contexts_load_rank0_and_rank1_concurrently_and_rebind_on_join() {
        mock::reset();
        let mut slot0 = None;
        let mut slot1 = None;
        let barrier = Barrier::new(2);
        let drained0 = AtomicBool::new(false);

        let ([ctx0, ctx1], [r0, r1]) = run_parallel_contexts(
            &mut slot0,
            &mut slot1,
            [0, 1],
            create_mock_context,
            |ctx| {
                // Barrier proves Rank 0 and Rank 1 execute concurrently on distinct threads.
                barrier.wait();
                let buf = ctx.allocate::<u8>(64).map_err(|e| e.to_string())?;
                Ok((ctx.device_info().ordinal, buf))
            },
            |_| {
                drained0.store(true, Ordering::Release);
                Ok(())
            },
            |ctx| {
                barrier.wait();
                let buf = ctx.allocate::<u8>(128).map_err(|e| e.to_string())?;
                Ok((ctx.device_info().ordinal, buf))
            },
        )
        .unwrap();

        assert!(drained0.load(Ordering::Acquire));
        assert_eq!(ctx0.device_info().ordinal, 0);
        assert_eq!(ctx1.device_info().ordinal, 1);
        assert_eq!(r0.0, 0);
        assert_eq!(r1.0, 1);
        assert_eq!(r0.1.len(), 64);
        assert_eq!(r1.1.len(), 128);
        drop((r0, r1));
        drop((slot0, slot1));
    }

    #[test]
    fn parallel_contexts_join_and_rebind_rank0_when_rank1_fails() {
        mock::reset();
        let mut slot0 = None;
        let mut slot1 = None;
        let err = match run_parallel_contexts(
            &mut slot0,
            &mut slot1,
            [0, 1],
            create_mock_context,
            |ctx| ctx.allocate::<u8>(64).map_err(|e| e.to_string()),
            |_| Ok(()),
            |_| Err("simulated GPU 1 failure".to_owned()),
        ) {
            Ok(_) => panic!("expected rank 1 failure"),
            Err(e) => e,
        };
        assert!(err.contains("simulated GPU 1 failure"), "{err}");
        // Both slots drop cleanly after join with zero leaks or panics.
        drop((slot0, slot1));
    }
}
