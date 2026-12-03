//! The default checks use the pinned checkpoint headers or the CUDA driver mock.
//! The opt-in replay in checkpoint_gate.rs uses the serving executor on two physical devices.
use super::*;
use crate::executor::hy4::DEFAULT_SPLIT;
use crate::cuda::{cublaslt, ffi::mock};
use crate::executor::cuda_pack_test::TempDir;
use crate::hy4_cache::{CacheStore, Decision};
use std::{env, fs, path::Path, process::Command};

#[path = "checkpoint_gate.rs"]
mod checkpoint_gate;

// The historical calibrated stage gate selects the ordered control with no flags.
// Explicit modifiers use exactly the same selection rules as the full qualification.
pub(super) fn stage_mode() -> Result<MathMode, String> {
    let mode = checkpoint_gate::mode()?;
    if mode.ordered() {
        Ok(mode)
    } else if mode == MathMode::Native && env::var_os("HY4_RESIDENT_FIDELITY").is_none() {
        Ok(MathMode::Fidelity)
    } else {
        Err("trained ordered stage replay requires ordered target arithmetic".into())
    }
}

#[path = "submission_scopes.rs"]
pub(super) mod submission_scopes;

#[path = "split_tests.rs"]
mod split_tests;

#[test]
fn dry_run_authenticates_both_ranks_and_counts_the_three_profiles() {
    let temp = TempDir::new("hy4-resident-headers");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/test_hy4_package.py");
    let export = Command::new("python3")
        .arg(script)
        .arg("--write-header-test-packages")
        .arg(&temp.0)
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "{}",
        String::from_utf8_lossy(&export.stderr)
    );
    let mut config = ResidentConfig {
        split: ResidentSplit::DEFAULT,
        ranks: [0, 1].map(|rank| RankSource {
            package: temp.0.join(format!("rank{rank}.ref.qep")),
            manifest_sha256: fs::read_to_string(
                temp.0.join(format!("rank{rank}.ref.qep.manifest.sha256")),
            )
            .unwrap()
            .trim()
            .to_owned(),
        }),
        checkpoint: temp.0.join("unused-checkpoint"),
        packs: temp.0.join("unused-kernels"),
        cublaslt: None,
        parallel_routed_upload: false,
        offset_routed_readers: false,
        overlap_rank_host_verify: false,
        prefill_dequant_cache_mib: 0,
        experimental_prefill: false,
        experimental_ordered_prefill: false,
        strict_q1: false,
        reuse_kv_prefill: false,
        rope_phase_cache: None,
        fidelity: false,
        fast_decode: false,
    };
    let draft = MappedFile::open(&temp.0.join("dfly2.ref.qep")).unwrap();
    let digest = fs::read_to_string(temp.0.join("dfly2.ref.qep.manifest.sha256")).unwrap();
    let draft = ExecutionPackage::parse_with_manifest_sha256(draft.bytes(), digest.trim())
        .and_then(ExecutionPackage::validate)
        .unwrap();
    let draft_bytes = crate::hy4_dfly::DflyModel::memory_plan(&draft)
        .unwrap()
        .device_bytes;
    let native = [47_306_629_728, 45_373_799_124];
    assert_eq!(config.inspect().unwrap(), native);
    for (context, slots) in [(16_384, 16), (262_144, 5), (1_048_576, 1)] {
        for rows in [64, 3072] {
            let layout = CacheLayout::new(context, slots, 0, rows).unwrap();
            let plan = config.memory_plan(&layout, [74, 74]).unwrap();
            config.fidelity = true;
            let ordered = config.memory_plan(&layout, [74, 74]).unwrap();
            assert_eq!(ordered[0], plan[0]);
            let ihc = config.memory_plan_with_ihc(&layout, [74, 74], true).unwrap();
            let packed = config.memory_plan_with_prefill_transport(&layout, [74, 74], true, true).unwrap();
            let packed_bytes = 19_200 * if rows == 64 { 64 } else { 512 };
            for rank in 0..2 {
                let device = packed_bytes + if rank == 0 { 4 } else { 0 };
                assert_eq!(packed[rank].workspaces, ihc[rank].workspaces + device);
                assert_eq!(packed[rank].peak, ihc[rank].peak + device);
                assert_eq!(packed[rank].host_pinned, ihc[rank].host_pinned + if rank == 0 { 4 } else { 0 });
            }
            for (rank, (baseline, selected)) in ordered.into_iter().zip(ihc).enumerate() {
                let draft = [0, draft_bytes][rank];
                let limit = baseline.with_draft(draft).unwrap().1;
                assert_eq!(selected.workspaces - baseline.workspaces, ordered_ihc::SCRATCH_BYTES);
                assert_eq!(selected.with_draft(draft).unwrap().1 - limit, ordered_ihc::SCRATCH_BYTES);
                mock::reset();
                let ctx = Context::with_driver(mock::driver(), rank as i32).unwrap();
                mock::set_memory_info(limit as usize, 64 << 30);
                baseline.check_free(&ctx, rank, draft).unwrap();
                assert!(selected.check_free(&ctx, rank, draft).is_err());
            }
            assert!(ordered[0].peak <= 64 << 30);
            assert!(ordered[1].with_draft(draft_bytes).unwrap().1 <= 64 << 30);
            assert_eq!(
                ordered[1].peak - plan[1].peak,
                (HEAD_TILE * HIDDEN * 4) as u64
            );
            config.experimental_prefill = true;
            assert!(config.memory_plan(&layout, [74, 74]).is_err());
            config.experimental_prefill = false;
            config.fidelity = false;
            config.experimental_ordered_prefill = true;
            assert_eq!(config.memory_plan(&layout, [74, 74]).unwrap(), ordered);
            config.rope_phase_cache = Some(RopePhaseSource::new("unused-rope".into(), "a".repeat(64)).unwrap());
            let with_rope = config.memory_plan(&layout, [74, 74]).unwrap();
            for (native, exact) in ordered.into_iter().zip(with_rope) {
                let phase_bytes = context as u64 * 512;
                assert_eq!(exact.workspaces - native.workspaces, phase_bytes);
                assert_eq!(exact.peak - native.peak, phase_bytes);
                assert_eq!((exact.weights, exact.cache), (native.weights, native.cache));
            }
            config.prefill_dequant_cache_mib = 512;
            let expanded = config.memory_plan(&layout, [74, 74]).unwrap();
            for (rank, (baseline, candidate)) in with_rope.into_iter().zip(expanded).enumerate() {
                let draft = if rank == 1 { draft_bytes } else { 0 };
                let bytes = 512 << 20;
                assert_eq!(candidate.prefill_dequant_cache_bytes, bytes);
                assert_eq!(candidate.prefill_dequant_cache_matrices, 6);
                assert_eq!((candidate.weights, candidate.cache), (baseline.weights, baseline.cache));
                assert_eq!(candidate.workspaces - baseline.workspaces, bytes);
                assert_eq!(candidate.peak - baseline.peak, bytes);
                let (steady, peak) = candidate.with_draft(draft).unwrap();
                assert_eq!(peak, steady);
                assert!(peak <= 64 << 30);
                mock::reset();
                let ctx = Context::with_driver(mock::driver(), rank as i32).unwrap();
                mock::set_memory_info((peak - 1) as usize, 64 << 30);
                baseline.check_free(&ctx, rank, draft).unwrap();
                let error = candidate.check_free(&ctx, rank, draft).unwrap_err();
                assert!(error.contains(&format!("rank {rank} needs at least {peak}")));
                assert_eq!(mock::allocated_bytes(), 0);
                mock::set_memory_info(peak as usize, 64 << 30);
                candidate.check_free(&ctx, rank, draft).unwrap();
            }
            config.prefill_dequant_cache_mib = 0;
            config.experimental_ordered_prefill = false;
            assert!(config.memory_plan(&layout, [74, 74]).is_err());
            config.rope_phase_cache = None;
            for (rank, report) in plan.into_iter().enumerate() {
                let routed_layers = [21, 20][rank];
                // Marlin duplicates each checkpoint FP32 global scale across its two input lanes.
                let extra_scale_bytes = routed_layers * 3 * 512 * (8 - 4);
                assert_eq!(report.weights, native[rank] + extra_scale_bytes);
                assert_eq!(report.cache, layout.device_bytes()[rank]);
                assert!(report.workspaces >= (device::DEQUANT_ELEMENTS * 2) as u64);
                assert_eq!(
                    report.peak,
                    report.weights + report.workspaces + report.cache
                );
            }
        }
    }
    let layout = CacheLayout::new(16_384, 16, 0, 8).unwrap();
    let plans = config.memory_plan(&layout, [74, 74]).unwrap();
    assert_eq!(plans[0].with_draft(0).unwrap().1, plans[0].peak);
    assert!(plans[1].with_draft(u64::MAX).is_err());
    mock::reset();
    let ctx = [0, 1].map(|rank| Context::with_driver(mock::driver(), rank).unwrap());
    let load_error = |free: u64, draft: u64| {
        mock::set_memory_info(free as usize, 64 << 30);
        let error = ResidentTarget::load_with_draft(ctx.each_ref(), &config, &layout, draft)
            .err()
            .expect("preflight should fail before checkpoint access");
        assert_eq!(mock::allocated_bytes(), 0);
        assert!(mock::uploads().is_empty());
        error
    };
    assert!(load_error(plans[0].peak - 1, 0).contains("rank 0 needs"));
    let free = plans[0].peak.max(plans[1].peak);
    let draft = free - plans[1].with_draft(0).unwrap().0 + 1;
    assert_eq!(plans[1].with_draft(draft).unwrap().1, free + 1);
    assert!(load_error(free, draft).contains("rank 1 needs"));

    config.ranks.swap(0, 1);
    assert!(
        config
            .inspect()
            .unwrap_err()
            .contains("expected Hy4 rank 0")
    );
    config.ranks.swap(0, 1);
    config.ranks[1].manifest_sha256 = "0".repeat(64);
    assert!(config.inspect().is_err());
}

#[test]
fn typed_cache_copies_use_byte_offsets_and_check_device_and_extent() {
    mock::reset();
    let a = Context::with_driver(mock::driver(), 0).unwrap();
    let b = Context::with_driver(mock::driver(), 1).unwrap();
    let stream = a.stream().unwrap();
    let cache = a.allocate::<u8>(2 * HIDDEN * 2).unwrap();
    let hidden = a.allocate::<u16>(HIDDEN + 4).unwrap();
    let foreign = b.allocate::<u16>(HIDDEN).unwrap();
    let len = HIDDEN * 2;
    stream
        .copy_device_bytes(&hidden, 8, &cache, len, len)
        .unwrap();
    stream
        .copy_device_bytes(&cache, len, &hidden, 8, len)
        .unwrap();
    stream
        .copy_device_bytes(&cache, 0, &cache, len, len)
        .unwrap();
    assert!(stream.copy_device_bytes(&cache, 0, &cache, 1, len).is_err());
    assert!(stream.copy_device_bytes(&cache, 0, &cache, 0, len).is_err());
    assert!(
        stream
            .copy_device_bytes(&cache, usize::MAX, &hidden, 0, len)
            .is_err()
    );
    assert!(
        stream
            .copy_device_bytes(&cache, 0, &hidden, 9, len)
            .is_err()
    );
    assert!(stream.copy_device_bytes(&cache, 0, &hidden, 0, 0).is_err());
    assert!(
        stream
            .copy_device_bytes(&foreign, 0, &cache, 0, len)
            .is_err()
    );
    assert!(
        stream
            .copy_device_bytes(&cache, 0, &foreign, 0, len)
            .is_err()
    );
    let copies = mock::device_copies();
    assert_eq!(copies.len(), 3);
    assert_eq!(
        (copies[0].source, copies[0].destination, copies[0].bytes),
        (
            hidden.raw_address() + 8,
            cache.raw_address() + len as u64,
            len
        )
    );
    assert_eq!(
        (copies[1].source, copies[1].destination, copies[1].bytes),
        (copies[0].destination, copies[0].source, len)
    );
    drop(hidden);
    drop(cache);
    stream.synchronize().unwrap();
}

/// Load the same detached, native checkpoint slice for an operator gate or the driver mock.
pub(super) fn with_slice<T>(
    run: impl FnOnce(&ReferencePackage<'_>, &Path, usize) -> Result<T, String>,
) -> Result<T, String> {
    let qep =
        MappedFile::open(Path::new(&env::var("HY4_RESIDENT_SLICE").map_err(err)?)).map_err(err)?;
    let digest = env::var("HY4_RESIDENT_SLICE_SHA256").map_err(err)?;
    let checkpoint = env::var("HY4_RESIDENT_CHECKPOINT").map_err(err)?;
    let packs = PathBuf::from(env::var("HY4_RESIDENT_PACKS").map_err(err)?);
    let source =
        ReferencePackage::open(qep.bytes(), &digest, Path::new(&checkpoint)).map_err(err)?;
    let layers = match source.manifest().shape {
        ExecutionShape::Hy4Flash(s)
            if s.part == Part::Rank0
                && s.first_layer == 0
                && s.last_layer < DEFAULT_SPLIT as u32 =>
        {
            s.last_layer as usize + 1
        }
        _ => return Err("expected a native rank-zero slice within layers 0..22".into()),
    };
    run(&source, &packs, layers)
}

struct NoCopies;
impl CacheIo for NoCopies {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        if ops.is_empty() {
            Ok(())
        } else {
            Err("an empty committed prefix cannot need copies".into())
        }
    }
}

#[test]
#[ignore = "requires authenticated layers 0..2 and pinned reuse prefill packs; uses the CUDA mock"]
fn prefill_dequant_cache_covers_checkpoint_graph_for_indexed_and_sliding_layers() -> Result<(), String> {
    with_slice(|source, packs, layers| {
        assert!(layers >= 3);
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, 6).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx, 0, &layout, 0..3, source, packs, MathMode::ReuseKvPrefillStrictQ1,
            Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
        let prompt = [12, 29, 41, 58, 73];
        let (slot, _) = store.open(&mut NoCopies, 0, &prompt).map_err(err)?;
        let ticket = store.begin_prefill(&mut NoCopies, slot, &prompt).map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        let submit = |rank: &mut Rank<'_>| -> Result<_, String> {
            mock::clear_launches();
            rank.graph.forward(&rank.dev, &plan, None)?;
            rank.dev.stream.synchronize().map_err(err)?;
            Ok(mock::launches())
        };
        let mut control = submit(&mut rank)?;
        let is_dequant = |launch: &mock::LaunchRecord| launch.name == "hy4_fp8_dequant_bf16";
        let expansions: Vec<_> = control.iter().filter(|l| is_dequant(l)).cloned().collect();
        assert_eq!(expansions.len(), 6);
        control.retain(|l| !is_dequant(l));
        let selected = dequant_cache::Plan::select(source.manifest(), 0..3, 336)?;
        mock::clear_launches();
        let before = mock::allocated_bytes();
        assert_eq!(rank.dev.install_prefill_dequant_cache(&selected)?, 336 << 20);
        assert_eq!(mock::allocated_bytes() - before, 336 << 20);
        let cached = mock::launches();
        assert_eq!(cached.len(), expansions.len());
        let mut reverse = HashMap::new();
        for cold in cached {
            assert!(is_dequant(&cold));
            let old = expansions.iter().find(|old| old.arguments[0] == cold.arguments[0]).unwrap();
            assert_eq!((old.arguments[1], &old.arguments[3..], old.grid),
                (cold.arguments[1], &cold.arguments[3..], cold.grid));
            assert_ne!(old.arguments[2], cold.arguments[2]);
            assert!(reverse.insert(cold.arguments[2], old.arguments[2]).is_none());
        }
        for _ in 0..2 {
            let mut launched = submit(&mut rank)?;
            let mut hits = 0;
            for l in &mut launched {
                if l.name == "hy4_ordered_bf16" && let Some(&scratch) = reverse.get(&l.arguments[1]) {
                    l.arguments[1] = scratch;
                    hits += 1;
                }
            }
            assert_eq!(hits, reverse.len());
            assert_eq!(launched, control);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires authenticated layers 0..2 and the W8 release; uses the CUDA mock"]
fn ordered_prefill_pairs_index_and_attention_across_threshold_and_q1() -> Result<(), String> {
    check_normal_attention_dispatch(MathMode::OrderedPrefill)
}

#[test]
#[ignore = "requires authenticated layers 0..2 and the strict-Q1 release; uses the CUDA mock"]
fn strict_q1_uses_the_ordered_multirow_path_on_normal_tickets() -> Result<(), String> {
    check_normal_attention_dispatch(MathMode::StrictQ1)
}

#[test]
#[ignore = "requires authenticated layers 0..2, W8, reuse and strict Q1 packs; CUDA mock"]
fn bounded_reuse_uses_the_w8_scorer_and_preserves_true_q1() -> Result<(), String> {
    check_normal_attention_dispatch(MathMode::ReuseKvPrefillStrictQ1)
}

fn check_normal_attention_dispatch(mode: MathMode) -> Result<(), String> {
    struct DiscardCopies;
    impl CacheIo for DiscardCopies {
        fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
            Ok(())
        }
    }
    with_slice(|source, packs, layers| {
        if layers < 3 {
            return Err("ordered prefill test needs indexed and sliding layers".into());
        }
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, 36).map_err(err)?;
        let blas = Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx,
            0,
            &layout,
            0..3,
            source,
            packs,
            mode,
            blas,
        )?;
        let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
        let (slot, _) = store.open(&mut DiscardCopies, 0, &[]).map_err(err)?;
        let mut past = 0;
        for (start, rows) in [
            (0, 36),
            (36, 1),
            (2046, 2),
            (2048, 3),
            (2051, 1),
            (2052, 36),
        ] {
            // Advance only cache metadata to the boundary. The mock performs no tensor arithmetic.
            while past < start {
                let n = (start - past).min(36);
                let t = store
                    .begin_prefill(&mut DiscardCopies, slot, &vec![12; n])
                    .map_err(err)?;
                store
                    .finish(&mut DiscardCopies, t, Decision::Prefill)
                    .map_err(err)?;
                past += n;
            }
            let t = store
                .begin_prefill(&mut DiscardCopies, slot, &vec![12; rows])
                .map_err(err)?;
            let offset = mock::launches().len();
            let plan = store.target(t).map_err(err)?;
            rank.graph.forward(&rank.dev, &plan, None)?;
            rank.dev.stream.synchronize().map_err(err)?;
            let launches = mock::launches();
            let count = |name: &str| launches[offset..].iter().filter(|l| l.name == name).count();
            let scored = start + rows > 2048;
            let tiled = mode.tiled_rows(rows);
            let reuse = tiled && mode.reuse_kv_prefill();
            let direct = mode.strict_q1() && rows == 1;
            let index_layers = crate::hy4_cache::DSA_LAYERS
                .iter()
                .filter(|&&i| i < 3)
                .count();
            assert_eq!(
                count("hy4_prefill_index_scores"),
                if tiled && scored { index_layers } else { 0 }
            );
            assert_eq!(
                count("hy4_fidelity_index_scores"),
                if !tiled && !direct && scored { index_layers } else { 0 }
            );
            assert_eq!(count("hy4_direct_q1_scores"), if direct && scored { index_layers } else { 0 });
            assert_eq!(count("hy4_index_select"), index_layers);
            assert_eq!(
                count("hy4_prefill_dsa"),
                if tiled && !reuse { index_layers } else { 0 }
            );
            assert_eq!(
                count("hy4_prefill_swa"),
                if tiled && !reuse { 3 - index_layers } else { 0 }
            );
            let tiles = if reuse { rows.div_ceil(32) } else { 0 };
            assert_eq!(count("hy4_reuse_positions"), 3 * tiles);
            let stripes: usize = (0..tiles).map(|i| {
                let count = (rows - i * 32).min(32);
                let end = start + i * 32 + count;
                let dsa_heads = (65536 / end.min(count * 2048)).min(32);
                index_layers * 32usize.div_ceil(dsa_heads) + 3 - index_layers
            }).sum();
            assert_eq!(count("hy4_reuse_project"), stripes);
            assert_eq!(count("hy4_reuse_consume"), stripes);
            assert_eq!(count("hy4_fidelity_eager"), if !tiled && !direct { 3 * rows } else { 0 });
            assert_eq!(count("hy4_direct_q1_attention"), if direct { 3 } else { 0 });
            assert_eq!(
                count("hy4_mla_eager_attention") + count("hy4_index_scores_paged"),
                0
            );
            store
                .finish(&mut DiscardCopies, t, Decision::Prefill)
                .map_err(err)?;
            past += rows;
        }
        if mode.reuse_kv_prefill() {
            let t = store.begin_verify(&mut DiscardCopies, slot, 12, &[12; 5]).map_err(err)?;
            let offset = mock::launches().len();
            rank.graph.forward(&rank.dev, &store.target(t).map_err(err)?, None)?;
            rank.dev.stream.synchronize().map_err(err)?;
            let launches = mock::launches();
            let batch = &launches[offset..];
            assert!(!batch.iter().any(|l| l.name.starts_with("hy4_reuse_")));
            assert_eq!(batch.iter().filter(|l| matches!(l.name.as_str(), "hy4_prefill_dsa" | "hy4_prefill_swa")).count(), 3);
            store.discard(t).map_err(err)?;
        }
        Ok(())
    })
}

/// An authenticated rank-zero slice exercises all operators present in that slice.
/// This verifies real weight names, extents, loads and submissions using a mock CUDA driver.
#[test]
#[ignore = "requires an authenticated native rank-zero slice and compiled SM80 packs; uses the CUDA mock"]
fn submits_checkpoint_rank_slice_on_driver_mock() -> Result<(), String> {
    with_slice(|source, packs, layers| {
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, 6).map_err(err)?;
        let blas = Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?;
        let mode = checkpoint_gate::mode()?;
        let tiled = mode.tiled_rows(5);
        let mut rank = Rank::from_source(&ctx, 0, &layout, 0..layers, source, packs, mode, blas)?;
        let mut input = Input::new(&ctx, source.host_tensors().clone(), layout.max_stage_rows())?;
        let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
        let (slot, _) = store.open(&mut NoCopies, 0, &[]).map_err(err)?;
        let ticket = store
            .begin_prefill(&mut NoCopies, slot, &[12, 29, 41, 58, 73])
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        input.embed(&rank.dev, &rank.graph.scratch, &plan)?;
        rank.graph.forward(&rank.dev, &plan, None)?;
        rank.dev.stream.synchronize().map_err(err)?;
        let launches = mock::launches();
        let count = |name: &str| launches.iter().filter(|l| l.name == name).count();
        let indexed = crate::hy4_cache::DSA_LAYERS
            .iter()
            .filter(|&&i| i < layers)
            .count();
        let engrams = [1, 11, 21].into_iter().filter(|&i| i < layers).count();
        let fidelity = mode.ordered();
        assert_eq!(count("hy4_ihc_pre"), if fidelity { 0 } else { 2 * layers });
        assert_eq!(count("hy4_ihc_post"), 2 * layers);
        assert_eq!(count("hy4_index_select"), indexed);
        assert_eq!(
            count("hy4_mla_eager_attention"),
            if mode == MathMode::Native {
                5 * layers
            } else {
                0
            }
        );
        assert_eq!(
            count("hy4_fidelity_eager"),
            if fidelity && !tiled { 5 * layers } else { 0 }
        );
        assert_eq!(count("hy4_prefill_dsa"), if tiled { indexed } else { 0 });
        assert_eq!(
            count("hy4_prefill_swa"),
            if tiled { layers - indexed } else { 0 }
        );
        assert_eq!(count("hy4_engram_lookup"), engrams);
        assert_eq!(count("hy4_engram_project"), 5 * engrams);
        assert_eq!(count("hy4_engram_apply"), engrams);
        assert_eq!(count("hy4_swiglu"), 1 + 2 * (layers - 1));
        assert_eq!(
            count("hy4_marlin"),
            if fidelity { 0 } else { 3 * (layers - 1) }
        );
        assert_eq!(
            count("hy4_fidelity_expert"),
            if fidelity { 3 * (layers - 1) } else { 0 }
        );
        assert_eq!(count("hy4_fp8_dequant_bf16") > 0, layers > 1);
        assert_eq!(cublaslt::mock::matmul_algorithms().is_empty(), fidelity);
        Ok(())
    })
}

#[test]
fn pp_delivers_exactly_the_live_four_stream_rows_by_peer_or_pinned_host() {
    mock::reset();
    let a = Context::with_driver(mock::driver(), 0).unwrap();
    let b = Context::with_driver(mock::driver(), 1).unwrap();
    let left = a.stream().unwrap();
    let right = b.stream().unwrap();
    let width = HIDDEN * STREAMS;
    let source = a.allocate::<u16>(5 * width).unwrap();
    let dest = b.allocate::<u16>(5 * width).unwrap();
    let rows = 3;
    let bytes = rows * width * 2;
    let mut peer = Transfer::Peer;
    peer.deliver(&a, &left, &source, &right, &dest, rows)
        .unwrap();
    let copies = mock::peer_copies();
    assert_eq!(copies.len(), 1);
    assert_eq!(
        (copies[0].bytes, copies[0].source, copies[0].destination),
        (bytes, source.raw_address(), dest.raw_address())
    );
    assert!(peer.deliver(&a, &left, &source, &right, &dest, 6).is_err());
    assert!(
        peer.deliver(&a, &left, &source, &right, &dest, usize::MAX)
            .is_err()
    );
    assert!(peer.deliver(&a, &left, &source, &right, &dest, 0).is_err());
    assert_eq!(mock::peer_copies().len(), 1);
    let payload: Vec<_> = (0..bytes)
        .map(|i| ((i / 3072 + 31 * i) % 251) as u8)
        .collect();
    mock::queue_download_contents(source.raw_address(), payload.clone());
    mock::enable_upload_contents();
    let mut pinned = Transfer::Host {
        from: a.allocate_pinned(5 * width).unwrap(),
        to: b.allocate_pinned(5 * width).unwrap(),
    };
    pinned
        .deliver(&a, &left, &source, &right, &dest, rows)
        .unwrap();
    assert_eq!(mock::downloads(), [bytes]);
    assert_eq!(mock::upload_contents(), [payload]);
    assert_eq!(mock::uploads()[0].destination, dest.raw_address());
    assert_eq!(mock::peer_copies().len(), 1);
}

#[path = "ordered_projection_tests.rs"]
mod ordered_projection_tests;

#[test]
#[ignore = "requires the authenticated checkpoint slice, original serving packs and W20 cubin; uses CUDA mock"]
fn ordered_expert_prefill_keeps_streamed_planes_and_only_replaces_qualified_projection_launches()
-> Result<(), String> {
    use super::ordered_expert_prefill::ENTRY;
    let root = PathBuf::from(env::var("HY4_W20_EXPERT_PACK").map_err(err)?);
    let image = OrderedExpertPrefillSource::open(&root, OrderedExpertWidths::W20)?;
    let layout = CacheLayout::new(16_384, 16, 0, 132).map_err(err)?;
    struct MockCopies;
    impl CacheIo for MockCopies {
        fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
            Ok(())
        }
    }
    let mut io = MockCopies;
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
    let tokens: Vec<_> = (250..382).collect();
    let prefill = [1, 32, 36, 45, 48, 64, 132].map(|rows| {
        let (slot, _) = store.open(&mut io, 0, &tokens[..rows]).unwrap();
        store.begin_prefill(&mut io, slot, &tokens[..rows]).unwrap()
    });
    let verify = [1, 2, 6].map(|rows| {
        let (slot, _) = store.open(&mut io, 0, &tokens[..1]).unwrap();
        let seed = store.begin_prefill(&mut io, slot, &tokens[..1]).unwrap();
        store.finish(&mut io, seed, Decision::Prefill).unwrap();
        store.begin_verify(&mut io, slot, tokens[1], &tokens[2..rows + 1]).unwrap()
    });
    with_slice(|source, packs, layers| {
        assert!(layers >= 3);
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let other = Context::with_driver(mock::driver(), 1).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx, 0, &layout, 0..3, source, packs, MathMode::ReuseKvPrefillStrictQ1,
            Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        let before = mock::allocated_bytes();
        let mut function = Some(image.load(&ctx)?);
        let _other = image.load(&other)?;
        assert_eq!(mock::allocated_bytes(), before);
        mock::set_function_registers(ENTRY, 31);
        assert!(image.load(&other).err().unwrap().contains("attributes differ"));
        mock::set_function_registers(ENTRY, 32);
        // Keep both passes on the same resident graph and compare the packed-plane bindings.
        for (ticket, independent) in prefill.into_iter().map(|t| (t, false))
            .chain(verify.into_iter().map(|t| (t, false)))
            .chain(verify.into_iter().map(|t| (t, true)))
        {
            let plan = store.target(ticket).map_err(err)?;
            let rows = plan.rows().len();
            rank.dev.independent_q1 = independent;
            let record = |rank: &mut Rank<'_>| {
                mock::clear_launches();
                mock::clear_calls();
                rank.graph.forward(&rank.dev, &plan, None)?;
                rank.dev.stream.synchronize().map_err(err)?;
                assert!(!mock::calls().contains(&mock::Operation::MemoryAllocate));
                Ok::<_, String>((mock::launches(), rank.graph.ordered_expert_dispatches))
            };
            let (off, off_count) = record(&mut rank)?;
            rank.graph.ordered_expert_prefill = function.take();
            let (on, count) = record(&mut rank)?;
            function = rank.graph.ordered_expert_prefill.take();
            assert_eq!(off_count, 0);
            assert_eq!(off.len(), on.len());
            let qualified = !plan.is_verification() && matches!(rows, 36 | 45 | 64);
            let mut top = Vec::new();
            for (old, new) in off.iter().zip(&on) {
                if qualified && old.name == "hy4_fidelity_expert" {
                    assert_eq!(new.name, ENTRY);
                    assert_eq!(new.arguments, old.arguments);
                    assert_eq!(old.grid, [48, rows as u32 * 16, 1]);
                    assert_eq!(new.grid, [24, rows as u32 * 16, 1]);
                    assert_eq!(new.block, [128, 1, 1]);
                    assert_eq!(new.shared_memory_bytes, 0);
                    top.push(new.arguments[7]);
                } else {
                    assert_eq!(old, new, "unrelated launch at width {rows}");
                }
            }
            assert_eq!(top, if qualified { vec![16, 16, 1, 16, 16, 1] } else { vec![] });
            assert_eq!(count, top.len());
            assert!(on.iter().any(|l| l.name == "hy4_ordered_norm"));
            if rows == 132 {
                assert!(on.iter().any(|l| l.name == "hy4_fidelity_expert" && l.grid[1] == 36 * 16));
            }
        }
        Ok(())
    })
}

#[path = "ordered_ihc_tests.rs"]
mod ordered_ihc_tests;
