use super::{Layer0Config, Layer0Reference, RequestInput, RequestOutput, RequestState};
use crate::execution_package::{ExecutionPackage, sha256};

struct Tensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    layout: &'static str,
    data: Vec<u8>,
    offset: usize,
}

impl Tensor {
    fn new(
        name: &str,
        dtype: &'static str,
        shape: &[usize],
        layout: &'static str,
        data: Vec<u8>,
    ) -> Self {
        Self {
            name: format!("layers.0.{name}"),
            dtype,
            shape: shape.to_vec(),
            layout,
            data,
            offset: 0,
        }
    }
}

fn tiny_package() -> Vec<u8> {
    const H: usize = 16;
    const HC: usize = 4;
    const LOWRANK: usize = 3;
    const KH: usize = 2;
    const VH: usize = 4;
    const DK: usize = 3;
    const DV: usize = 2;
    const CONV: usize = 2 * KH * DK + VH * DV;
    const VALUE: usize = VH * DV;
    const EXPERTS: usize = 6;
    const INTERMEDIATE: usize = 16;
    let mut tensors = Vec::new();
    let mut dense = |name: &str, shape: &[usize], layout: &'static str, scale: f32| {
        let count = shape.iter().product();
        let values = generated(count, scale);
        tensors.push(Tensor::new(
            name,
            "bf16",
            shape,
            layout,
            encode_bf16(&values),
        ));
    };
    for role in ["attn_hyper_connection", "mlp_hyper_connection"] {
        dense(
            &format!("{role}.hc_norm.weight"),
            &[HC * H],
            "row-major",
            0.1,
        );
        dense(
            &format!("{role}.input_mix_weight_down_block_inject.weight"),
            &[16, HC * H],
            "hc-down-inject-v1",
            0.08,
        );
        dense(
            &format!("{role}.input_mix_weight_up.weight"),
            &[HC * H, LOWRANK],
            "row-major",
            0.08,
        );
    }
    dense(
        "linear_attn.in_proj_qkvz.weight",
        &[CONV + VALUE, H],
        "row-major",
        0.08,
    );
    dense(
        "linear_attn.in_proj_ba.weight",
        &[2 * VH, H],
        "row-major",
        0.04,
    );
    dense("linear_attn.conv1d.weight", &[CONV, 4], "gdn-conv-v1", 0.08);
    dense("linear_attn.dt_bias", &[VH], "row-major", 0.1);
    dense("linear_attn.norm.weight", &[DV], "row-major", 0.1);
    dense(
        "linear_attn.out_proj.weight",
        &[H, VALUE],
        "row-major",
        0.08,
    );
    dense("mlp.gate.weight", &[EXPERTS, H], "row-major", 0.08);
    dense("mlp.shared_expert_gate.weight", &[1, H], "row-major", 0.08);
    dense(
        "mlp.shared_expert.gate_up_proj.weight",
        &[2 * INTERMEDIATE, H],
        "row-major",
        0.08,
    );
    dense(
        "mlp.shared_expert.down_proj.weight",
        &[H, INTERMEDIATE],
        "row-major",
        0.08,
    );
    let a_log: Vec<f32> = (0..VH).map(|index| -1.0 - index as f32 * 0.1).collect();
    tensors.push(Tensor::new(
        "linear_attn.A_log",
        "f32",
        &[VH],
        "row-major",
        encode_f32(&a_log),
    ));
    tensors.push(Tensor::new(
        "linear_attn.in_proj_qkvz.sm80_w8a16_q",
        "i8",
        &[CONV + VALUE, H],
        "w8a16-sm80-v1",
        vec![0; (CONV + VALUE) * H],
    ));
    tensors.push(Tensor::new(
        "linear_attn.in_proj_qkvz.sm80_w8a16_scale",
        "f32",
        &[CONV + VALUE],
        "w8a16-sm80-scale-v1",
        encode_f32(&[1e-8; CONV + VALUE]),
    ));
    tensors.push(Tensor::new(
        "mlp.experts.w13_weight",
        "u8",
        &[EXPERTS, 2 * INTERMEDIATE, H / 2],
        "modelopt-nvfp4-weight-v1",
        bytes(EXPERTS * 2 * INTERMEDIATE * H / 2),
    ));
    tensors.push(Tensor::new(
        "mlp.experts.w13_weight_scale",
        "fp8e4m3",
        &[EXPERTS, 2 * INTERMEDIATE, H / 16],
        "modelopt-nvfp4-block-scale-v1",
        vec![0x38; EXPERTS * 2 * INTERMEDIATE * H / 16],
    ));
    let mut w13_globals = Vec::new();
    for _ in 0..EXPERTS {
        w13_globals.extend_from_slice(&0.125_f32.to_le_bytes());
        w13_globals.extend_from_slice(&0.75_f32.to_le_bytes());
    }
    tensors.push(Tensor::new(
        "mlp.experts.w13_weight_scale_2",
        "f32",
        &[EXPERTS, 2],
        "modelopt-nvfp4-global-scale-v1",
        w13_globals,
    ));
    tensors.push(Tensor::new(
        "mlp.experts.w2_weight",
        "u8",
        &[EXPERTS, H, INTERMEDIATE / 2],
        "modelopt-nvfp4-weight-v1",
        bytes(EXPERTS * H * INTERMEDIATE / 2),
    ));
    tensors.push(Tensor::new(
        "mlp.experts.w2_weight_scale",
        "fp8e4m3",
        &[EXPERTS, H, INTERMEDIATE / 16],
        "modelopt-nvfp4-block-scale-v1",
        vec![0x38; EXPERTS * H * INTERMEDIATE / 16],
    ));
    tensors.push(Tensor::new(
        "mlp.experts.w2_weight_scale_2",
        "f32",
        &[EXPERTS],
        "modelopt-nvfp4-global-scale-v1",
        encode_f32(&[0.25; EXPERTS]),
    ));
    let states = [
        ("gdn_conv", "bf16", format!("{CONV},7"), "dim-major"),
        (
            "gdn_recurrent",
            "f32",
            format!("5,{VH},{DV},{DK}"),
            "head-value-key",
        ),
        ("hc_streams", "bf16", format!("5,{HC},{H}"), "row-major"),
        ("hc_pending_block", "bf16", format!("5,{H}"), "row-major"),
        (
            "hc_pending_injection",
            "bf16",
            format!("5,{HC}"),
            "row-major",
        ),
        ("position", "i64", "1".to_owned(), "row-major"),
    ];
    let mut file_bytes = 0;
    for _ in 0..10 {
        let header = manifest(&tensors, &states, file_bytes);
        let mut offset = align(header.len());
        for tensor in &mut tensors {
            tensor.offset = offset;
            offset = align(offset + tensor.data.len());
        }
        let updated = tensors.last().unwrap().offset + tensors.last().unwrap().data.len();
        if updated == file_bytes {
            break;
        }
        file_bytes = updated;
    }
    let header = manifest(&tensors, &states, file_bytes);
    let mut package = header.into_bytes();
    for tensor in tensors {
        package.resize(tensor.offset, 0);
        package.extend_from_slice(&tensor.data);
    }
    assert_eq!(package.len(), file_bytes);
    package
}

fn manifest(
    tensors: &[Tensor],
    states: &[(&str, &str, String, &str)],
    file_bytes: usize,
) -> String {
    let mut lines = vec![
        "sm80-exec/v2".to_owned(),
        "model synthetic".to_owned(),
        format!("config_sha256 {}", "00".repeat(32)),
        format!("checkpoint synthetic {}", "00".repeat(32)),
        format!("kernel synthetic v1 {}", "00".repeat(32)),
        "exporter synthetic v2".to_owned(),
        "shape gdn_decode 0 1 16 4".to_owned(),
        "alignment 256".to_owned(),
        format!("file_bytes {file_bytes}"),
    ];
    for (name, dtype, shape, layout) in states {
        lines.push(format!("state {name} {dtype} {shape} {layout}"));
    }
    for (name, absolute, relative) in [
        ("layer_output", "0.02", "0.02"),
        ("gdn_recurrent", "0.0001", "0.0001"),
        ("gdn_conv", "0.01", "0.01"),
        ("hc_pending", "0.02", "0.02"),
        ("logits", "0.05", "0.05"),
    ] {
        lines.push(format!("tolerance {name} {absolute} {relative}"));
    }
    lines.push(format!("tensor_count {}", tensors.len()));
    for tensor in tensors {
        let shape = tensor
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        lines.push(format!(
            "tensor {} {} {} {} {} {} {}",
            tensor.name,
            tensor.dtype,
            shape,
            tensor.layout,
            tensor.offset,
            tensor.data.len(),
            sha256(&tensor.data).hex()
        ));
    }
    for tensor in tensors {
        lines.push(format!("provenance {} copy synthetic", tensor.name));
    }
    lines.push("end".to_owned());
    lines.join("\n") + "\n"
}

fn align(value: usize) -> usize {
    value.div_ceil(256) * 256
}

fn generated(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 37 % 101) as f32 / 100.0 - 0.5) * scale)
        .collect()
}

fn bytes(count: usize) -> Vec<u8> {
    (0..count).map(|index| (index * 31 % 256) as u8).collect()
}

fn encode_bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn layer(bytes: &[u8]) -> Layer0Reference<'_> {
    let package = ExecutionPackage::parse(bytes).unwrap().validate().unwrap();
    Layer0Reference::from_package(package).unwrap()
}

fn state(config: &Layer0Config, position: i64) -> RequestState {
    RequestState {
        conv_history: generated(config.conv_dim() * 3, 0.1),
        recurrent: generated(
            config.num_value_heads * config.value_head_dim * config.key_head_dim,
            0.05,
        ),
        position,
        pending_block: Some(generated(config.hidden_size, 0.05)),
        pending_injection: Some(generated(config.hc_count, 0.1)),
    }
}

fn input(config: &Layer0Config, tokens: usize) -> RequestInput {
    RequestInput {
        tokens,
        streams: generated(tokens * config.hc_count * config.hidden_size, 0.3),
    }
}

fn assert_state_equal(actual: &RequestState, expected: &RequestState) {
    assert_f32_bits(&actual.conv_history, &expected.conv_history);
    assert_f32_bits(&actual.recurrent, &expected.recurrent);
    assert_eq!(actual.position, expected.position);
    assert_f32_bits(
        actual.pending_block.as_ref().unwrap(),
        expected.pending_block.as_ref().unwrap(),
    );
    assert_f32_bits(
        actual.pending_injection.as_ref().unwrap(),
        expected.pending_injection.as_ref().unwrap(),
    );
}

fn assert_f32_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
    }
}

fn assert_output_equal(actual: &RequestOutput, expected: &RequestOutput) {
    assert_eq!(actual, expected);
}

#[test]
fn speculative_tokens_match_sequential_decode() {
    let package = tiny_package();
    let layer = layer(&package);
    let config = layer.config();
    let initial = state(config, 7);
    let full_input = input(config, 5);
    let together = layer
        .run_decode_step(
            std::slice::from_ref(&full_input),
            std::slice::from_ref(&initial),
        )
        .unwrap()
        .remove(0);
    let pending_block = initial.pending_block.clone();
    let pending_injection = initial.pending_injection.clone();
    let mut current = initial;
    let token_size = config.hc_count * config.hidden_size;
    let mut separate = Vec::new();
    for token in 0..5 {
        let input = RequestInput {
            tokens: 1,
            streams: full_input.streams[token * token_size..(token + 1) * token_size].to_vec(),
        };
        let output = layer
            .run_decode_step(&[input], &[current])
            .unwrap()
            .remove(0);
        current = RequestState {
            pending_block: pending_block.clone(),
            pending_injection: pending_injection.clone(),
            ..output.final_state(config).unwrap()
        };
        separate.push(output);
    }
    for token in 0..5 {
        let fields = [
            (&together.streams, &separate[token].streams, token_size),
            (
                &together.pending_block,
                &separate[token].pending_block,
                config.hidden_size,
            ),
            (
                &together.pending_injection,
                &separate[token].pending_injection,
                config.hc_count,
            ),
            (
                &together.conv_states,
                &separate[token].conv_states,
                config.conv_dim() * 3,
            ),
            (
                &together.recurrent_states,
                &separate[token].recurrent_states,
                config.num_value_heads * config.value_head_dim * config.key_head_dim,
            ),
            (
                &together.router_weights,
                &separate[token].router_weights,
                config.top_k,
            ),
        ];
        for (full, single, size) in fields {
            assert_f32_bits(&full[token * size..(token + 1) * size], single);
        }
        assert_eq!(together.positions[token], separate[token].positions[0]);
        assert_eq!(
            &together.router_indices[token * config.top_k..(token + 1) * config.top_k],
            separate[token].router_indices
        );
    }
}

#[test]
fn rollback_matches_prefix_only_run() {
    let package = tiny_package();
    let layer = layer(&package);
    let config = layer.config();
    let initial = state(config, 11);
    let full_input = input(config, 5);
    let full = layer
        .run_decode_step(
            std::slice::from_ref(&full_input),
            std::slice::from_ref(&initial),
        )
        .unwrap()
        .remove(0);
    for accepted in 0..5 {
        let prefix_input = RequestInput {
            tokens: accepted + 1,
            streams: full_input.streams[..(accepted + 1) * config.hc_count * config.hidden_size]
                .to_vec(),
        };
        let prefix = layer
            .run_decode_step(&[prefix_input], std::slice::from_ref(&initial))
            .unwrap()
            .remove(0);
        assert_state_equal(
            &full.rollback_state(accepted, config).unwrap(),
            &prefix.final_state(config).unwrap(),
        );
    }
}

#[test]
fn batch_independence() {
    let package = tiny_package();
    let layer = layer(&package);
    let config = layer.config();
    let inputs: Vec<_> = [1, 3, 5]
        .into_iter()
        .map(|tokens| input(config, tokens))
        .collect();
    let states: Vec<_> = (0..3).map(|index| state(config, index + 2)).collect();
    let batch = layer.run_decode_step(&inputs, &states).unwrap();
    for index in 0..3 {
        let single = layer
            .run_decode_step(&inputs[index..=index], &states[index..=index])
            .unwrap()
            .remove(0);
        assert_output_equal(&batch[index], &single);
    }
}

#[test]
fn e2m1_decode_table_is_exact() {
    let expected: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (nibble, expected) in expected.into_iter().enumerate() {
        assert_eq!(
            super::decode_e2m1(nibble as u8).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn e4m3_decode_table_is_exact() {
    for byte in 0_u8..=255 {
        let exponent = (byte >> 3) & 15;
        let mantissa = byte & 7;
        let expected = if exponent == 15 && mantissa == 7 {
            f32::NAN
        } else {
            let magnitude = if exponent == 0 {
                f32::from(mantissa) * 2.0_f32.powi(-9)
            } else {
                (1.0 + f32::from(mantissa) / 8.0) * 2.0_f32.powi(i32::from(exponent) - 7)
            };
            if byte & 0x80 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        let actual = super::decode_fp8_e4m3(byte);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits(), "byte {byte:#04x}");
        }
    }
}
