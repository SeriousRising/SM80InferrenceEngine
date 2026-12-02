use super::*;
use crate::cuda::ffi::mock::{LaunchRecord, Operation};
use crate::hy4_cache::Decision;

const FIXTURE_SHAPES: [(usize, usize, bool); 5] = [
    (1024, 3072, false),
    (128, 3072, false),
    (8192, 1024, true),
    (8192, 1024, false),
    (16384, 1024, true),
];

struct MockCopies;
impl CacheIo for MockCopies {
    fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
        Ok(())
    }
}

#[test]
#[ignore = "requires authenticated checkpoint slice, W17 packs and W18 cubin; uses the CUDA mock"]
fn ordered_projection_prefill_keeps_real_ticket_addresses_and_other_launches() -> Result<(), String>
{
    let mut io = MockCopies;
    let layout = CacheLayout::new(16_384, 16, 0, 64).map_err(err)?;
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
    let tokens: Vec<_> = (250..314).collect();
    let prefill = [1, 2, 3, 5, 6, 13, 32, 45, 64].map(|m| {
        let (slot, _) = store.open(&mut io, 0, &tokens[..m]).unwrap();
        store.begin_prefill(&mut io, slot, &tokens[..m]).unwrap()
    });
    let verify = [1, 2, 6].map(|m| {
        let (slot, _) = store.open(&mut io, 0, &tokens[..1]).unwrap();
        let seed = store.begin_prefill(&mut io, slot, &tokens[..1]).unwrap();
        store.finish(&mut io, seed, Decision::Prefill).unwrap();
        store
            .begin_verify(&mut io, slot, tokens[1], &tokens[2..m + 1])
            .unwrap()
    });
    let bundle = PathBuf::from(env::var("HY4_W18_PROJECTION_BUNDLE").map_err(err)?);
    let allowlist = PathBuf::from(env::var("HY4_W18_MOCK_ALLOWLIST").map_err(err)?);
    let image = ProjectionPrefillSource::open(&bundle, &allowlist, 64)?;
    with_slice(|source, packs, layers| {
        assert!(layers >= 3);
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let other = Context::with_driver(mock::driver(), 1).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx,
            0,
            &layout,
            0..3,
            source,
            packs,
            MathMode::ReuseKvPrefillStrictQ1,
            Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        let before = mock::allocated_bytes();
        mock::clear_calls();
        let mut projection = Some(image.load(&ctx)?);
        let _on_other_rank = image.load(&other)?;
        assert_eq!(mock::allocated_bytes(), before);
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
        mock::set_function_registers("hy4_ordered_bf16_m4_v1", 71);
        assert!(
            image
                .load(&other)
                .err()
                .unwrap()
                .contains("attributes differ")
        );
        mock::set_function_registers("hy4_ordered_bf16_m4_v1", 72);

        let x = alloc(&ctx, 6, HIDDEN)?;
        let w = alloc(&ctx, VOCAB, HIDDEN)?;
        let y = alloc(&ctx, 6, VOCAB)?;
        let mut expanded = std::collections::HashMap::new();
        for cached in [false, true] {
            if cached {
                let selected = dequant_cache::Plan::select(source.manifest(), 0..3, 336)?;
                let before_cache = mock::allocated_bytes();
                mock::clear_launches();
                assert_eq!(
                    rank.dev.install_prefill_dequant_cache(&selected)?,
                    336 << 20
                );
                assert_eq!(mock::allocated_bytes() - before_cache, 336 << 20);
                for l in mock::launches() {
                    assert_eq!(l.name, "hy4_fp8_dequant_bf16");
                    expanded.insert(l.arguments[2], l.arguments[..2].to_vec());
                }
                assert_eq!(expanded.len(), 6);
            }

            for (ticket, independent) in prefill
                .into_iter()
                .map(|t| (t, false))
                .chain(verify.into_iter().map(|t| (t, false)))
                .chain(verify.into_iter().map(|t| (t, true)))
            {
                let plan = store.target(ticket).map_err(err)?;
                let m = plan.rows().len();
                rank.dev.independent_q1 = independent;
                let mut records = Vec::new();
                for enabled in [false, true] {
                    if enabled {
                        rank.dev.projection_prefill = projection.take();
                    }
                    mock::clear_launches();
                    mock::clear_calls();
                    let before = mock::allocated_bytes();
                    rank.graph.forward(&rank.dev, &plan, None)?;
                    let ordered = rank.dev.ordered.as_ref().unwrap();
                    ordered.head_rows(&rank.dev.stream, &x, &w, &y, 1, VOCAB, HIDDEN, 1)?;
                    if plan.is_verification() && m > 1 && !independent {
                        ordered.head_rows(&rank.dev.stream, &x, &w, &y, m, VOCAB, HIDDEN, m)?;
                    }
                    rank.dev.stream.synchronize().map_err(err)?;
                    assert_eq!(mock::allocated_bytes(), before);
                    assert!(!mock::calls().contains(&Operation::MemoryAllocate));
                    records.push(mock::launches());
                }
                projection = rank.dev.projection_prefill.take();
                let [off, on]: [Vec<LaunchRecord>; 2] = records.try_into().unwrap();
                assert_eq!(on.len(), off.len());
                assert!(on.iter().any(|l| l.name == "hy4_ordered_fp32_head"));
                if plan.is_verification() || m == 1 || m == 13 {
                    assert_eq!(
                        on,
                        off,
                        "verification={} independent={independent} M={m}",
                        plan.is_verification()
                    );
                    continue;
                }

                let mut changed = 0;
                let mut fp8_hits = 0;
                let mut fp8_misses = 0;
                for (i, (old, new)) in off.iter().zip(&on).enumerate() {
                    let shape = (
                        old.grid[0] as usize,
                        old.arguments.get(3).copied().unwrap_or(0) as usize,
                    );
                    let scratch = off.get(i.wrapping_sub(1)).is_some_and(|prev| {
                        prev.name == "hy4_fp8_dequant_bf16"
                            && old.arguments.get(1) == prev.arguments.get(2)
                    });
                    let hit = old
                        .arguments
                        .get(1)
                        .is_some_and(|ptr| expanded.contains_key(ptr));
                    let eligible = FIXTURE_SHAPES.contains(&(shape.0, shape.1, scratch || hit));
                    if old.name != "hy4_ordered_bf16" || !eligible {
                        assert_eq!(new, old, "unrelated native launch at M={m}");
                        continue;
                    }
                    let (n, k) = shape;
                    let tile = m.min(4);
                    let (name, grid, block) = if n <= 128 {
                        (
                            "hy4_ordered_bf16_small_v1".to_string(),
                            [n as u32, m.div_ceil(4) as u32, 1],
                            [32, 1, 1],
                        )
                    } else {
                        (
                            format!("hy4_ordered_bf16_m{tile}_v1"),
                            [n.div_ceil(32) as u32, m.div_ceil(tile) as u32, 1],
                            [128, 1, 1],
                        )
                    };
                    assert_eq!(
                        (&new.name, new.grid, new.block, new.shared_memory_bytes),
                        (&name, grid, block, 0)
                    );
                    assert_eq!(&new.arguments[..3], &old.arguments[..3]);
                    assert_eq!(
                        &new.arguments[3..],
                        &[m as u64, n as u64, k as u64, old.arguments[4], 1]
                    );
                    if scratch || hit {
                        if hit {
                            assert!(cached);
                            fp8_hits += 1;
                        } else {
                            assert!(!cached);
                            assert_eq!(on[i - 1].name, "hy4_fp8_dequant_bf16");
                            assert_eq!(on[i - 1].arguments[2], new.arguments[1]);
                            fp8_misses += 1;
                        }
                    }
                    changed += 1;
                }
                assert!(changed >= 6);
                assert_eq!((fp8_hits, fp8_misses), if cached { (2, 0) } else { (0, 2) });
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires authenticated checkpoint slice, W17 packs and W18 cubin; uses the CUDA mock"]
fn ordered_projection_q1_replaces_only_qualified_singleton_target_launches() -> Result<(), String> {
    let layout = CacheLayout::new(16_384, 16, 0, 64).map_err(err)?;
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
    let mut io = MockCopies;

    let bundle = PathBuf::from(env::var("HY4_W18_PROJECTION_BUNDLE").map_err(err)?);
    let allowlist = PathBuf::from(env::var("HY4_W18_MOCK_ALLOWLIST").map_err(err)?);
    let image = ProjectionQ1Source::open(&bundle)?;
    let prefill_image = ProjectionPrefillSource::open(&bundle, &allowlist, 64)?;
    with_slice(|source, packs, layers| {
        assert!(layers >= 3);
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let other = Context::with_driver(mock::driver(), 1).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx,
            0,
            &layout,
            0..3,
            source,
            packs,
            MathMode::ReuseKvPrefillStrictQ1,
            Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        let before = mock::allocated_bytes();
        let mut q1 = Some(image.load(&ctx)?);
        let _on_other_rank = image.load(&other)?;
        rank.dev.projection_prefill = Some(prefill_image.load(&ctx)?);
        assert_eq!(mock::allocated_bytes(), before);
        mock::set_function_registers("hy4_ordered_bf16_m1_v1", 30);
        assert!(
            image
                .load(&other)
                .err()
                .unwrap()
                .contains("attributes differ")
        );
        mock::set_function_registers("hy4_ordered_bf16_m1_v1", 31);

        let x = alloc(&ctx, 6, HIDDEN)?;
        let head_x = alloc(&ctx, 6, HIDDEN)?;
        let w = alloc(&ctx, VOCAB, HIDDEN)?;
        let y = alloc(&ctx, 6, VOCAB)?;
        let unrelated = alloc(&ctx, 1, 1024)?;
        let mut known_fp8 = std::collections::BTreeSet::new();
        let selected = dequant_cache::Plan::select(source.manifest(), 0..3, 336)?;
        rank.dev.install_prefill_dequant_cache(&selected)?;
        let prompt = [21, 22, 23];
        let (slot, _) = store.open(&mut io, 0, &prompt).map_err(err)?;
        for (prefill, m, independent, anchor) in [
            (true, 1, false, 21),
            (true, 32, false, 22),
            (false, 1, false, 24),
            (false, 1, false, 25),
            (false, 1, true, 26),
            (false, 2, false, 27),
            (false, 6, true, 28),
        ] {
            let expect_q1 = !prefill && m == 1 && !independent;
            let ticket = if prefill {
                store.begin_prefill(&mut io, slot, &vec![anchor; m])
            } else {
                store.begin_verify(&mut io, slot, anchor, &vec![anchor + 1; m - 1])
            }
            .map_err(err)?;
            let plan = store.target(ticket).map_err(err)?;
            assert_eq!(m, plan.rows().len());
            let verification = plan.is_verification();
            rank.dev.independent_q1 = independent;
            let mut records = Vec::new();
            for enabled in [false, true] {
                if enabled {
                    rank.dev.projection_q1 = q1.take();
                }
                mock::clear_launches();
                mock::clear_calls();
                let before = mock::allocated_bytes();
                rank.graph.forward(&rank.dev, &plan, None)?;
                rank.dev.linear(
                    "model.layers.0.self_attn.q_a_proj",
                    &x,
                    &unrelated,
                    1,
                    1024,
                    HIDDEN,
                )?;
                let head_rows = if prefill { 1 } else { m };
                rank.dev.ordered.as_ref().unwrap().head_rows(
                    &rank.dev.stream,
                    &head_x,
                    &w,
                    &y,
                    head_rows,
                    VOCAB,
                    HIDDEN,
                    head_rows,
                )?;
                rank.dev.stream.synchronize().map_err(err)?;
                assert_eq!(mock::allocated_bytes(), before);
                assert!(!mock::calls().contains(&Operation::MemoryAllocate));
                records.push(mock::launches());
            }
            q1 = rank.dev.projection_q1.take();
            let [off, on]: [Vec<LaunchRecord>; 2] = records.try_into().unwrap();
            let decision = if prefill {
                Decision::Prefill
            } else {
                Decision::Verify {
                    accepted_drafts: 0,
                    next_anchor: anchor + 1,
                }
            };
            store.finish(&mut io, ticket, decision).map_err(err)?;
            assert_eq!(off.len(), on.len());
            if !expect_q1 {
                assert_eq!(on, off);
                if !verification && m > 1 {
                    assert!(on.iter().any(|row| row.name == "hy4_ordered_bf16_m4_v1"));
                }
                continue;
            }
            let mut changes = 0;
            for (i, (old, new)) in off.iter().zip(&on).enumerate() {
                if old.name != "hy4_ordered_bf16" || old.arguments[2] == unrelated.raw_address() {
                    assert_eq!(new, old);
                    continue;
                }
                let n = old.grid[0];
                let k = old.arguments[3];
                let fp8 = off.get(i.wrapping_sub(1)).is_some_and(|prev| {
                    prev.name == "hy4_fp8_dequant_bf16" && prev.arguments[2] == old.arguments[1]
                });
                if !matches!(
                    (n, k, fp8),
                    (16 | 128 | 8192 | 13824, 3072, false)
                        | (2048 | 8192, 1024, false)
                        | (3072, 8192 | 13824, false)
                        | (8192 | 16384, 1024 | 3072, true)
                        | (3072, 8192 | 16384, true)
                ) {
                    assert_eq!(new, old);
                    continue;
                }
                changes += 1;
                if fp8 {
                    known_fp8.insert((n, k));
                }
                assert_eq!(new.name, "hy4_ordered_bf16_m1_v1");
                assert_eq!(
                    (new.grid, new.block, new.shared_memory_bytes),
                    ([n.div_ceil(8), 1, 1], [128, 1, 1], 0)
                );
                assert_eq!(&new.arguments[..3], &old.arguments[..3]);
                assert_eq!(&new.arguments[3..], &[u64::from(n), k, 1]);
            }
            assert!(changes >= 6, "missing singleton target dispatches");
        }
        assert_eq!(
            known_fp8,
            [
                (3072, 8192),
                (3072, 16384),
                (8192, 1024),
                (8192, 3072),
                (16384, 1024),
                (16384, 3072),
            ]
            .into()
        );
        let q1 = q1.unwrap();
        assert!(!q1.try_launch(
            &rank.dev.stream,
            &x.view(1, HIDDEN).map_err(err)?,
            &w,
            &unrelated,
            8192,
            HIDDEN,
            false
        )?);
        Ok(())
    })
}
