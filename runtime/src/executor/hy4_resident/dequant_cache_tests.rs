use super::*;
use crate::cuda::{
    cublaslt,
    ffi::mock::{self, Operation},
};
use crate::hy4_cache::{CacheIo, CacheStore, CopyOp, Decision};

const INDEXED: &str = "model.layers.1.self_attn.q_b_proj";
const SLIDING: &str = "model.layers.3.self_attn.linear_gate";
const NATIVE: &str = "model.layers.0.self_attn.q_b_proj";
const N: usize = 256;
const K: usize = 256;

struct MockCopies;

impl CacheIo for MockCopies {
    fn copy(&mut self, _: &[CopyOp]) -> Result<(), String> {
        Ok(())
    }
}

fn device<'c>(
    ctx: &'c Context,
    rank: usize,
    layout: &CacheLayout,
    mode: super::super::MathMode,
) -> RankDevice<'c> {
    let mut weights = HashMap::new();
    let mut insert = |name, shape, data| {
        weights.insert(
            name,
            Weight {
                shape,
                data,
                prefill_bf16: None,
            },
        );
    };
    for base in [INDEXED, SLIDING] {
        insert(
            format!("{base}.weight"),
            vec![N, K],
            TensorBuffer::U8(alloc(ctx, N, K).unwrap()),
        );
        insert(
            format!("{base}.weight_scale_inv"),
            vec![2, 2],
            TensorBuffer::F32(alloc(ctx, 2, 2).unwrap()),
        );
    }
    insert(
        format!("{NATIVE}.weight"),
        vec![N, K],
        TensorBuffer::Bf16(alloc(ctx, N, K).unwrap()),
    );
    RankDevice::new(
        ctx,
        ctx.stream().unwrap(),
        rank,
        layout,
        Weights(weights),
        Kernels::mock_dequant(ctx, mode),
        Blas::with_library(ctx, cublaslt::mock::library()).unwrap(),
    )
    .unwrap()
}

fn selection(names: &[&'static str]) -> dequant_cache::Plan<'static> {
    dequant_cache::Plan {
        entries: names
            .iter()
            .map(|&base| dequant_cache::Entry { base, n: N, k: K })
            .collect(),
        bytes: (names.len() * 2 * N * K) as u64,
    }
}

#[test]
fn prefill_dequant_cache_submits_same_codes_and_scales_and_reuses_rank_local_addresses() {
    mock::reset();
    cublaslt::mock::reset();
    let ctx = [0, 1].map(|rank| Context::with_driver(mock::driver(), rank).unwrap());
    let layout = CacheLayout::new(16_384, 16, 0, 64).unwrap();
    let mut devices = std::array::from_fn::<_, 2, _>(|rank| {
        device(&ctx[rank], rank, &layout, super::super::MathMode::Fidelity)
    });
    let mut store = CacheStore::new(layout.clone(), layout.device_bytes()).unwrap();
    let (a, _) = store.open(&mut MockCopies, 0, &[17, 18, 19]).unwrap();
    let (b, _) = store.open(&mut MockCopies, 0, &[20, 21, 22]).unwrap();
    let (c, _) = store.open(&mut MockCopies, 0, &[23]).unwrap();
    let seed = store.begin_prefill(&mut MockCopies, b, &[20]).unwrap();
    store
        .finish(&mut MockCopies, seed, Decision::Prefill)
        .unwrap();
    let prefill = store
        .begin_prefill(&mut MockCopies, a, &[17, 18, 19])
        .unwrap();
    let verify = store
        .begin_verify(&mut MockCopies, b, 20, &[21, 22])
        .unwrap();
    let q1 = store.begin_prefill(&mut MockCopies, c, &[23]).unwrap();
    let [prefill, verify, q1] = [prefill, verify, q1].map(|t| store.target(t).unwrap());
    let mut cached_addresses = Vec::new();
    for dev in &mut devices {
        let x = alloc(dev.ctx, 3, K).unwrap();
        let y = alloc(dev.ctx, 3, N).unwrap();
        let expand = "hy4_fp8_dequant_bf16";
        mock::clear_launches();
        for base in [INDEXED, SLIDING, NATIVE] {
            dev.attention_linear(&prefill, base, &x, &y, N, K).unwrap();
        }
        let control = mock::launches();
        assert_eq!(control.iter().filter(|l| l.name == expand).count(), 2);
        let scratch = dev.dequant.raw_address();
        assert_eq!(control[0].arguments[2], scratch);
        assert_eq!(control[1].arguments[1], scratch);

        mock::clear_launches();
        mock::clear_calls();
        assert_eq!(
            dev.install_prefill_dequant_cache(&selection(&[INDEXED]))
                .unwrap(),
            (2 * N * K) as u64
        );
        let cold = &mock::launches()[0];
        assert_eq!(cold.name, expand);
        assert_eq!(
            (&cold.arguments[..2], &cold.arguments[3..], cold.grid),
            (
                &control[0].arguments[..2],
                &control[0].arguments[3..],
                control[0].grid
            )
        );
        let cached = cold.arguments[2];
        assert_ne!(cached, scratch);
        cached_addresses.push(cached);
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|&&op| op == Operation::StreamSynchronize)
                .count(),
            1
        );
        assert_eq!(mock::allocations().last(), Some(&(cached, 2 * N * K)));

        mock::clear_launches();
        mock::clear_calls();
        for _ in 0..3 {
            for base in [INDEXED, SLIDING, NATIVE] {
                dev.attention_linear(&prefill, base, &x, &y, N, K).unwrap();
            }
        }
        for chunk in mock::launches().chunks_exact(4) {
            assert_eq!(chunk[0].arguments[1], cached);
            assert_eq!(chunk[1..], control[2..]);
        }
        assert_eq!(mock::launches().len(), 12);
        assert!(!mock::calls().iter().any(|op| matches!(
            op,
            Operation::MemoryAllocate
                | Operation::StreamSynchronize
                | Operation::CopyDeviceToDevice
                | Operation::CopyHostToDevice
                | Operation::CopyDeviceToHost
        )));

        for plan in [&verify, &q1] {
            mock::clear_launches();
            dev.attention_linear(plan, INDEXED, &x, &y, N, K).unwrap();
            let launches = mock::launches();
            assert_eq!(launches[0], control[0]);
            assert_eq!(launches[1].arguments[1], scratch);
            assert_eq!(launches[1].grid[1], plan.rows().len() as u32);
        }
        dev.independent_q1 = true;
        mock::clear_launches();
        dev.attention_linear(&verify, INDEXED, &x, &y, N, K)
            .unwrap();
        let independent = mock::launches();
        assert_eq!(independent[0], control[0]);
        assert_eq!(independent.len(), 4);
        assert!(
            independent[1..]
                .iter()
                .all(|l| l.arguments[1] == scratch && l.grid[1] == 1)
        );
        dev.stream.synchronize().unwrap();
    }
    assert_ne!(cached_addresses[0], cached_addresses[1]);
}

#[test]
fn failed_prefill_dequant_cache_fill_does_not_publish_partial_weights() {
    mock::reset();
    cublaslt::mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let layout = CacheLayout::new(16_384, 16, 0, 64).unwrap();
    let mut dev = device(&ctx, 0, &layout, super::super::MathMode::Native);
    let selected = selection(&[INDEXED, SLIDING]);

    mock::clear_calls();
    mock::fail_once_with(Operation::MemoryAllocate, 2);
    assert!(
        dev.install_prefill_dequant_cache(&selected)
            .unwrap_err()
            .contains("allocating Hy4 prefill dequant cache")
    );
    assert!(!mock::calls().contains(&Operation::LaunchKernel));

    mock::clear_calls();
    mock::fail_once(Operation::LaunchKernel);
    assert!(
        dev.install_prefill_dequant_cache(&selected)
            .unwrap_err()
            .contains("hy4_fp8_dequant_bf16")
    );
    assert!(mock::calls().contains(&Operation::StreamSynchronize));
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|&&op| op == Operation::MemoryFree)
            .count(),
        2
    );

    let missing = format!("{SLIDING}.weight_scale_inv");
    let scale = dev.weights.0.remove(&missing).unwrap();
    mock::clear_calls();
    mock::clear_launches();
    assert!(
        dev.install_prefill_dequant_cache(&selected)
            .unwrap_err()
            .contains(&missing)
    );
    assert_eq!(mock::launches().len(), 1);
    assert!(mock::calls().contains(&Operation::StreamSynchronize));
    assert!(
        dev.weights
            .0
            .values()
            .all(|weight| weight.prefill_bf16.is_none())
    );
    dev.weights.0.insert(missing, scale);

    mock::clear_calls();
    mock::fail_once(Operation::StreamSynchronize);
    assert!(dev.install_prefill_dequant_cache(&selected).is_err());
    assert!(
        dev.weights
            .0
            .values()
            .all(|weight| weight.prefill_bf16.is_none())
    );
    dev.stream.synchronize().unwrap();
    assert_eq!(
        dev.install_prefill_dequant_cache(&selected).unwrap(),
        selected.bytes
    );
}
