use super::{Attention, visible_tokens};
use crate::cuda::{Blas, Context, DeviceBuffer, cublaslt, ffi::mock};
use crate::executor::hy4_resident::{
    MathMode, RankDevice, Weights, device::err, kernels::Kernels, tests::with_slice,
};
use crate::hy4_cache::{
    Buffer, CacheIo, CacheLayout, CacheStore, CopyOp, Decision, PAGE, TargetPlan,
};

// Advance metadata on the mock. The numerical replay uses checked frozen operands.
struct MetadataOnly;
impl CacheIo for MetadataOnly {
    fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
        Ok(())
    }
}

fn check_launches<'c>(
    attention: &mut Attention<'c>,
    dev: &RankDevice<'c>,
    plan: &TargetPlan<'_>,
    layer: usize,
    x: &DeviceBuffer<'c, u16>,
    out: &DeviceBuffer<'c, u16>,
) -> Result<(), String> {
    let first = mock::launches().len();
    attention.forward(dev, layer, plan, x, out)?;
    dev.stream.synchronize().map_err(err)?;
    let log = mock::launches();
    let calls = |symbol: &str| {
        log[first..]
            .iter()
            .filter(|r| r.name == symbol)
            .collect::<Vec<_>>()
    };
    let past = plan.past().len();
    let rows = plan.rows().len();
    let physical = dev.layout.indexed_pages(layer);
    let indexed = physical.is_some();
    let heads = if indexed { 32 } else { 64 };
    let scored = indexed && past + rows > 2048;
    let address = |span: crate::hy4_cache::Span| dev.cache.raw_address() + span.offset;
    let page_ids = indexed.then(|| {
        address(
            dev.layout
                .span(
                    dev.rank,
                    Buffer::PageIds,
                    plan.slot_index(),
                    0,
                    0,
                    past.div_ceil(PAGE).max(1),
                )
                .unwrap(),
        )
    });
    let tiled = if indexed {
        "hy4_prefill_dsa"
    } else {
        "hy4_prefill_swa"
    };
    let gather = calls("hy4_mla_gather");
    let expand = calls("hy4_fidelity_expand_kv");
    let strict = dev.strict_q1() && (rows == 1 || dev.independent_q1());
    let (eager, scores) = if strict {
        assert!(
            calls("hy4_fidelity_eager").is_empty() && calls("hy4_fidelity_index_scores").is_empty()
        );
        (
            calls("hy4_direct_q1_attention"),
            calls("hy4_direct_q1_scores"),
        )
    } else {
        assert!(
            calls("hy4_direct_q1_attention").is_empty() && calls("hy4_direct_q1_scores").is_empty()
        );
        (
            calls("hy4_fidelity_eager"),
            calls("hy4_fidelity_index_scores"),
        )
    };
    if !dev.independent_q1() && rows > 1 {
        assert_eq!(calls(tiled).len(), 1);
        assert_eq!(calls("hy4_prefill_index_scores").len(), usize::from(scored));
        assert!(gather.is_empty() && expand.is_empty() && eager.is_empty() && scores.is_empty());
        return Ok(());
    }
    assert!(calls(tiled).is_empty() && calls("hy4_prefill_index_scores").is_empty());
    assert_eq!(
        (gather.len(), expand.len(), eager.len()),
        (rows, rows, rows)
    );
    assert_eq!(
        scores.len(),
        if strict { rows } else { 1 } * usize::from(scored)
    );
    assert_eq!(calls("hy4_index_select").len(), usize::from(indexed));
    if let Some(pages) = physical {
        let groups = (past + rows) / 4;
        let selector = calls("hy4_index_select")[0];
        assert_eq!(&selector.arguments[2..], &[past as u64, groups as u64, 512]);
        assert_eq!(
            selector.arguments[1],
            address(plan.write_selection(layer).unwrap())
        );
        if scored {
            let score_base = address(plan.index_scores(layer).unwrap());
            assert_eq!(selector.arguments[0], score_base);
            for (r, launch) in scores.iter().enumerate() {
                let a = &launch.arguments;
                let h = if strict { 1 } else { rows as u32 };
                assert_eq!(launch.grid, [groups.div_ceil(4) as u32, h, 1]);
                assert_eq!(a[0], scores[0].arguments[0] + (r * 16 * 128 * 2) as u64);
                assert_eq!(a[1], scores[0].arguments[1] + (r * 16 * 2) as u64);
                assert_eq!(a[2], address(pages.pooled));
                assert_eq!(Some(a[3]), page_ids);
                assert_eq!(a[4], plan.write_pooled(layer).map_or(0, address));
                assert_eq!(a[5], score_base + (r * groups * 4) as u64);
                let stride = pages.pooled_stride / 256;
                let dims = if strict {
                    [past as u64, (past + r) as u64, groups as u64, stride]
                } else {
                    [past as u64, groups as u64, stride, 0]
                };
                assert_eq!(a[6..], dims);
            }
        } else {
            assert_eq!(selector.arguments[0], 0);
        }
    }
    for q in 0..rows {
        let n = visible_tokens(indexed, past + q);
        let end = (past + q + 1) as u64;
        let g = &gather[q].arguments;
        let e = &expand[q].arguments;
        let a = &eager[q].arguments;
        assert_eq!(gather[q].grid, [n as u32, 1, 1]);
        assert_eq!(g[2], address(plan.write_kv(layer).unwrap()));
        assert_eq!(
            &g[5..8],
            &[past as u64, q as u64, if indexed { 0 } else { 512 }]
        );
        if let Some(pages) = physical {
            assert_eq!(g[0], address(pages.kv));
            assert_eq!(Some(g[1]), page_ids);
            assert_eq!(
                g[3],
                address(plan.write_selection(layer).unwrap()) + q as u64 * 512 * 4
            );
            assert_eq!(g[8], pages.kv_stride / (576 * 2));
        } else {
            assert_eq!(g[0], address(plan.past().swa_ring(layer).unwrap()));
            assert_eq!((g[1], g[3]), (0, 0));
        }
        assert_eq!(expand[q].grid, [n as u32, heads, 1]);
        assert_eq!((e[0], e[3]), (g[4], end));
        assert_eq!((a[1], a[2]), (g[4], e[2]));
        let row_offset = q as u64 * u64::from(heads) * 256 * 2;
        assert_eq!(a[0], attention.q.raw_address() + row_offset);
        let gate_position = if strict { 5 } else { 4 };
        assert_eq!(
            a[gate_position],
            attention.scratch.raw_address() + row_offset
        );
        if strict {
            assert_eq!(eager[q].grid, [heads, 1, 1]);
            assert_eq!((a[3], a[6]), (g[3], a[0]));
            assert_eq!(&a[7..], &[n as u64, end]);
        } else {
            assert_eq!(eager[q].grid, [1, heads, 1]);
            assert_eq!(a[5], a[0]);
            assert_eq!(&a[6..], &[n as u64, 1, end]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires authenticated layers 0..2 and the ordered prefill packs; uses the CUDA mock"]
fn verify_q1_preserves_physical_cache_cut_and_serial_query_shapes() -> Result<(), String> {
    exercise(MathMode::OrderedPrefill)
}

#[test]
#[ignore = "requires the authenticated strict-Q1 and ordered prefill packs; uses the CUDA mock"]
fn strict_verify_q1_uses_same_predictor_for_serial_and_staged_queries() -> Result<(), String> {
    exercise(MathMode::OrderedPrefillStrictQ1)
}

fn exercise(mode: MathMode) -> Result<(), String> {
    with_slice(|source, packs, layers| {
        assert!(layers >= 3);
        mock::reset();
        cublaslt::mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let stream = ctx.stream().map_err(err)?;
        let layout = CacheLayout::new(16384, 16, 0, 64).map_err(err)?;
        let weights = Weights::load(&ctx, &stream, source, &(0..3))?;
        let mut dev = RankDevice::new(
            &ctx,
            stream,
            0,
            &layout,
            weights,
            Kernels::load(&ctx, packs, mode)?,
            Blas::with_library(&ctx, cublaslt::mock::library()).map_err(err)?,
        )?;
        let mut attention = Attention::new(&dev, 6)?;
        let x = ctx.allocate::<u16>(6 * 3072).map_err(err)?;
        let out = ctx.allocate::<u16>(6 * 3072).map_err(err)?;
        let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).map_err(err)?;
        let (slot, _) = store.open(&mut MetadataOnly, 0, &[]).map_err(err)?;
        let mut committed = 0;
        for (past, rows) in [(1, 2), (2047, 6), (2053, 3), (2055, 1)] {
            while committed < past {
                let n = (past - committed).min(64);
                let t = store
                    .begin_prefill(&mut MetadataOnly, slot, &vec![42; n])
                    .map_err(err)?;
                store
                    .finish(&mut MetadataOnly, t, Decision::Prefill)
                    .map_err(err)?;
                committed += n;
            }
            let t = store
                .begin_verify(&mut MetadataOnly, slot, 42, &vec![42; rows - 1])
                .map_err(err)?;
            let plan = store.target(t).map_err(err)?;
            assert!(plan.is_verification());
            for independent in [false, true] {
                dev.independent_q1 = independent;
                for layer in [0, 2] {
                    check_launches(&mut attention, &dev, &plan, layer, &x, &out)?;
                }
            }
            store.discard(t).map_err(err)?;
        }
        Ok(())
    })
}
