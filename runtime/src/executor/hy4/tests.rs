use super::capture::Array;
use super::math::Math;
use super::weights::{Matrix, MatrixData};
use super::*;

#[test]
fn half_open_ranges_select_only_executing_ranks() {
    assert_eq!(rank_spans(0..3, DEFAULT_SPLIT).unwrap(), [(0, 0..3)]);
    assert_eq!(
        rank_spans(21..23, DEFAULT_SPLIT).unwrap(),
        [(0, 21..22), (1, 22..23)]
    );
    assert_eq!(rank_spans(22..42, DEFAULT_SPLIT).unwrap(), [(1, 22..42)]);
    assert!(rank_spans(22..22, DEFAULT_SPLIT).is_err());
    assert!(rank_spans(0..42, 42).is_err());
    assert!(Boundary::new(vec![120120]).is_err());
    assert!(Boundary::new(vec![0; MAX_PREFIX + 1]).is_err());
}

#[test]
fn projection_unpacks_low_nibble_first_and_applies_both_scales() {
    let w = Matrix {
        data: MatrixData::Nvfp4 {
            codes: &[0x91; 8],
            blocks: &[0x40],
            global: 0.25,
        },
        n: 1,
        k: 16,
    };
    let x = [
        1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.,
    ];
    assert_eq!(Math::CpuBf16.project(&x, w).unwrap(), [2.]);
}

#[test]
fn projection_preserves_absolute_block_coordinates_across_tiles() {
    let codes = vec![0x38; 129 * 130];
    let scales: Vec<_> = [2f32, 3., 5., 7.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let w = Matrix {
        data: MatrixData::BlockFp8 {
            codes: &codes,
            scales: &scales,
        },
        n: 129,
        k: 130,
    };
    let tile = w.tile(127..129, |x| x);
    assert_eq!(
        [tile[127], tile[128], tile[130], tile[258]],
        [2., 3., 5., 7.]
    );
}

#[test]
fn lm_head_preserves_fp32_input_and_single_row_accumulation() {
    let bytes: Vec<_> = [0x3f80u16; 8]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let weight = || Matrix {
        data: MatrixData::Bf16(&bytes),
        n: 1,
        k: 8,
    };
    let x = [16_777_216., 1., -16_777_216., 1.001, 0., 0., 0., 0.];
    assert_eq!(Math::CpuBf16.project_head(&x, weight()).unwrap(), [1.001]);
    let multi = [x, x].concat();
    assert_eq!(
        Math::CpuF32.project_head(&multi, weight()).unwrap(),
        [2.001, 2.001]
    );
}

#[test]
fn batched_fp32_accumulates_independent_192_column_fma_panels() {
    let (m, n, k) = (6, 512, 196);
    let mut trained = vec![0x3f80u16; n * k];
    trained[k + 1] = 0x3f81;
    let bytes: Vec<_> = trained.into_iter().flat_map(u16::to_le_bytes).collect();
    let mut x = vec![0f32; m * k];
    x[0] = 16_777_216.;
    x[192] = 1.;
    x[193] = -16_777_216.;
    let factor = f32::from_bits(1f32.to_bits() + 1);
    let gain = f32::from_bits(0x3f81_0000);
    x[k] = -(gain * factor);
    x[k + 1] = factor;
    let scores = Math::CpuF32
        .project(
            &x,
            Matrix {
                data: MatrixData::Bf16(&bytes),
                n,
                k,
            },
        )
        .unwrap();
    assert_eq!(scores[0], 1.);
    assert_ne!(factor.mul_add(gain, x[k]), 0.);
    assert_eq!(scores[n + 1], factor.mul_add(gain, x[k]));
    let head = Math::CpuBf16
        .project_head(
            &x[..4 * k],
            Matrix {
                data: MatrixData::Bf16(&bytes),
                n,
                k,
            },
        )
        .unwrap();
    assert_eq!(head[0], 1.);
    assert_eq!(head[n + 1], factor.mul_add(gain, x[k]));
}

#[test]
fn target_router_switches_to_fp32_panels_at_four_rows() {
    let bytes = 0x3f80u16.to_le_bytes().repeat(EXPERTS * HIDDEN);
    let weights = || Matrix {
        data: MatrixData::Bf16(&bytes),
        n: EXPERTS,
        k: HIDDEN,
    };
    let mut x = vec![0.; 4 * HIDDEN];
    x[0] = 16_777_216.;
    x[192] = 1.;
    x[193] = -16_777_216.;
    assert_eq!(
        Math::CpuF32.project(&x[..3 * HIDDEN], weights()).unwrap()[0],
        0.
    );
    assert_eq!(Math::CpuF32.project(&x, weights()).unwrap()[0], 1.);
}

#[test]
fn ordered_resident_launches_use_checked_device_buffers_and_preserve_batch_order() {
    use crate::cuda::{Context, ffi::mock};
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = ctx.stream().unwrap();
    let dev = OrderedDevice::new(&ctx).unwrap();
    let rows = 65_536;
    let x = ctx.allocate::<u16>(rows * 32).unwrap();
    let weights = ctx.allocate::<u16>(64).unwrap();
    let result = ctx.allocate::<u16>(rows * 2).unwrap();
    let wide = ctx.allocate::<f32>(rows * 32).unwrap();
    let logits = ctx.allocate::<f32>(rows * 2).unwrap();
    assert!(
        dev.run(&stream, &x, &weights, &result, rows + 1, 2, 32)
            .is_err()
    );
    assert!(dev.run(&stream, &x, &weights, &result, 1, 1, 31).is_err());
    dev.run(&stream, &x, &weights, &result, rows, 2, 32)
        .unwrap();
    dev.widen(&stream, &x, &wide, 96).unwrap();
    dev.head_rows(&stream, &wide, &weights, &logits, 3, 2, 32, 3)
        .unwrap();
    dev.head_rows(&stream, &wide, &weights, &logits, 1, 2, 32, 1)
        .unwrap();
    dev.head_rows(&stream, &wide, &weights, &logits, 1, 2, 32, 257)
        .unwrap();
    assert!(
        dev.head_rows(&stream, &wide, &weights, &logits, 3, 2, 32, 2)
            .is_err()
    );
    dev.norm(&stream, &x, &weights, &result, 3, 32).unwrap();
    let hc = ctx.allocate::<f32>(8 * STREAM_WIDTH).unwrap();
    let base = ctx.allocate::<f32>(8).unwrap();
    let scale = ctx.allocate::<f32>(2).unwrap();
    let gates = ctx.allocate::<f32>(3 * STREAMS).unwrap();
    dev.hc_pre(&stream, &x, &hc, &base, &scale, &gates, &result, 3)
        .unwrap();
    dev.hc_head(&stream, &x, &hc, &base, &scale, &result, 3)
        .unwrap();
    let calls = mock::launches();
    let shapes: Vec<_> = calls
        .iter()
        .map(|c| (c.name.as_str(), c.grid, c.block))
        .collect();
    assert_eq!(
        shapes,
        [
            ("hy4_ordered_bf16", [2, 65534, 1], [16, 1, 1]),
            ("hy4_ordered_bf16", [2, 2, 1], [16, 1, 1]),
            ("hy4_widen_bf16", [1, 1, 1], [128, 1, 1]),
            ("hy4_ordered_fp32_batched_head", [2, 3, 1], [1, 1, 1]),
            ("hy4_ordered_fp32_head", [2, 1, 1], [4, 1, 1]),
            ("hy4_ordered_fp32_batched_head", [2, 1, 1], [1, 1, 1]),
            ("hy4_ordered_norm", [3, 1, 1], [32, 1, 1]),
            ("hy4_ordered_hc", [3, 1, 1], [32, 1, 1]),
            ("hy4_ordered_hc", [3, 1, 1], [32, 1, 1]),
        ]
    );
}

#[test]
fn bf16_capture_preserves_typed_history_head_and_arithmetic() {
    let dir = std::env::temp_dir().join(format!("sm80-hy4-boundary-{}", std::process::id()));
    let path = dir.join("target.safetensors");
    let mut state = Boundary::new(vec![120000, 42]).unwrap();
    state.arithmetic = Some(Arithmetic::Bf16);
    state.next_layer = 42;
    state.streams = vec![-2.; 2 * STREAM_WIDTH];
    state.outputs.insert(
        "target.hidden".into(),
        Array::F32(vec![1, 2, HIDDEN], vec![0.5; 2 * HIDDEN]),
    );
    state.outputs.insert(
        "target.logits".into(),
        Array::F32(vec![1, 2, VOCAB], vec![0.12501; 2 * VOCAB]),
    );
    state.outputs.insert(
        "target.terminal_logits".into(),
        Array::F32(vec![1, 1, VOCAB], vec![0.23567; VOCAB]),
    );
    state
        .outputs
        .insert("history.41.selected".into(), Array::I64(vec![1], vec![1]));
    state.outputs.insert(
        "history.41.rope".into(),
        Array::F32(vec![1, 1, 2, 64], vec![1.5; 128]),
    );
    state.outputs.insert(
        "layer.0.streams".into(),
        Array::F32(vec![1, 2, STREAMS, HIDDEN], vec![4.; 2 * STREAM_WIDTH]),
    );
    state.save(&path, Backend::CpuBf16).unwrap();
    let restored = Boundary::restore(&path).unwrap();
    let (shape, terminal) = restored.output_f32("target.terminal_logits").unwrap();
    assert_eq!(shape, [1, 1, VOCAB]);
    assert_eq!(terminal[0], 0.23567);
    assert_eq!(restored.arithmetic(), Some(Arithmetic::Bf16));
    assert_eq!(
        restored.output_i64("history.41.selected").unwrap(),
        (&[1][..], &[1][..])
    );
    assert_eq!(restored.output_f32("target.logits").unwrap().1[0], 0.12501);
    assert_eq!(restored.output_f32("history.41.rope").unwrap().1[127], 1.5);
    let middle = Boundary::restore_at(&path, Some(1)).unwrap();
    assert_eq!(middle.next_layer(), 1);
    assert_eq!(middle.streams, vec![4.; 2 * STREAM_WIDTH]);
    assert!(middle.output_f32("target.logits").is_none());
    assert_eq!(
        Boundary::captured_streams(&path, 1).unwrap().unwrap(),
        middle.streams
    );
    assert_eq!(
        Boundary::captured_streams(&path, 42).unwrap().unwrap(),
        restored.streams
    );
    assert!(Boundary::captured_streams(&path, 22).unwrap().is_none());
    assert!(Boundary::captured_streams(&path, 43).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
