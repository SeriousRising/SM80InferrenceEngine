use super::{
    Layer0Config, Layer0Reference, RangeInput, RangeReference, RangeState, RequestInput,
    RequestOutput, RequestState,
};
use crate::execution_package::{ExecutionPackage, sha256};
use crate::host_tensors::HostTensors;
use std::path::PathBuf;
use std::sync::Arc;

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
    tiny_range_package(0, false)
}

const TABLE_ROWS: usize = 60;
const TABLE_ROW_BYTES: usize = 2;
const TABLE_FILE: &str = "table.bin";

/// FP8 table bytes for the tiny PLE layer, avoiding the NaN encodings 0x7f/0xff.
fn table_bytes() -> Vec<u8> {
    (0..TABLE_ROWS * TABLE_ROW_BYTES)
        .map(|index| (index * 29 % 0x7e) as u8)
        .collect()
}

/// Layers 0..=last; layer L > 0 reuses layer 0's tensors with bytes rotated so layers differ.
/// With `ple`, layer 1 gets PLE weights and a two-shard host table in TABLE_FILE.
fn tiny_range_package(last: u32, ple: bool) -> Vec<u8> {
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
    let layer0 = tensors.len();
    for layer in 1..=last as usize {
        for index in 0..layer0 {
            let source = &tensors[index];
            let width = match source.dtype {
                "bf16" => 2,
                "f32" => 4,
                _ => 1,
            };
            let mut data = source.data.clone();
            let rotation = (layer * width) % data.len().max(1);
            data.rotate_left(rotation - rotation % width);
            tensors.push(Tensor {
                name: source
                    .name
                    .replacen("layers.0.", &format!("layers.{layer}."), 1),
                dtype: source.dtype,
                shape: source.shape.clone(),
                layout: source.layout,
                data,
                offset: 0,
            });
        }
    }
    let mut host = Vec::new();
    if ple {
        const W: usize = HC * H;
        const EMBED: usize = 4 * TABLE_ROW_BYTES;
        let mut named = |name: &str, dtype: &'static str, shape: &[usize], data: Vec<u8>| {
            tensors.push(Tensor {
                name: format!("layers.1.ple.{name}"),
                dtype,
                shape: shape.to_vec(),
                layout: "row-major",
                data,
                offset: 0,
            });
        };
        named(
            "kv_proj.weight",
            "bf16",
            &[W + H, EMBED],
            encode_bf16(&generated((W + H) * EMBED, 0.3)),
        );
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            named(
                &format!("{norm}.weight"),
                "bf16",
                &[W],
                encode_bf16(&generated(W, 0.1)),
            );
        }
        named(
            "conv1d.weight",
            "bf16",
            &[W, 4],
            encode_bf16(&generated(W * 4, 0.3)),
        );
        let i64s = |values: &[i64]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        named(
            "ple_embedding.layer_multipliers",
            "i64",
            &[3],
            i64s(&[0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D]),
        );
        named(
            "ple_embedding.ngram_heads_vocab_sizes",
            "i64",
            &[4],
            i64s(&[11, 13, 17, 19]),
        );
        named(
            "ple_embedding.ngram_heads_offsets",
            "i64",
            &[4],
            i64s(&[0, 11, 24, 41]),
        );
        named("ple_embedding.eos_token_id", "i64", &[1], i64s(&[7]));
        named(
            "ple_embedding.ngram_embedding.weight_scale",
            "bf16",
            &[1],
            encode_bf16(&[0.5]),
        );
        let table = table_bytes();
        for shard in 0..2 {
            let bytes = table[shard * table.len() / 2..(shard + 1) * table.len() / 2].to_vec();
            host.push(format!(
                "host_tensor layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight fp8e4m3 {},{TABLE_ROW_BYTES} row-major {TABLE_FILE} {} {} {}",
                TABLE_ROWS / 2,
                shard * bytes.len(),
                bytes.len(),
                sha256(&bytes).hex()
            ));
        }
    }
    let shape = if last == 0 {
        "0".to_owned()
    } else {
        format!("0-{last}")
    };
    let manifest = |tensors: &[Tensor], states: &[(&str, &str, String, &str)], file_bytes| {
        manifest(tensors, states, file_bytes, &shape, &host)
    };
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
    layers: &str,
    host: &[String],
) -> String {
    let mut lines = vec![
        "sm80-exec/v2".to_owned(),
        "model synthetic".to_owned(),
        format!("config_sha256 {}", "00".repeat(32)),
        format!("checkpoint synthetic {}", "00".repeat(32)),
        format!("kernel synthetic v1 {}", "00".repeat(32)),
        "exporter synthetic v2".to_owned(),
        format!("shape gdn_decode {layers} 1 16 4"),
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
    lines.extend(host.iter().cloned());
    for tensor in tensors {
        lines.push(format!("provenance {} copy synthetic", tensor.name));
    }
    for record in host {
        let name = record.split_whitespace().nth(1).unwrap();
        lines.push(format!("provenance {name} host-copy synthetic"));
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
fn router_rounds_to_bf16_and_teacher_forces_only_an_allowed_tie_set() {
    assert_eq!(super::round_bf16(1.002).to_bits(), 1.0_f32.to_bits());
    let package = tiny_package();
    let mut layer = layer(&package);
    layer.config.top_k = 1;
    layer.router.fill(0.0);
    layer.router[0] = 1.0;
    layer.router[16] = 1.002;
    let mut router_input = vec![0.0; 16];
    router_input[0] = 1.0;
    let (_, indices, _, _, probabilities) = layer.moe(&router_input, None);
    assert_eq!(indices, [0]);
    assert_eq!(probabilities[0].to_bits(), probabilities[1].to_bits());

    layer.config.top_k = 2;
    layer.router.fill(0.0);
    let config = layer.config().clone();
    let initial = state(&config, 7);
    let input = input(&config, 1);
    let natural = layer
        .run_decode_step(std::slice::from_ref(&input), std::slice::from_ref(&initial))
        .unwrap()
        .remove(0);
    let forced = layer
        .run_decode_step_with_teacher_force(
            std::slice::from_ref(&input),
            std::slice::from_ref(&initial),
            &[vec![2, 1]],
            &[vec![0.0; 6]],
        )
        .unwrap()
        .remove(0);
    assert_eq!(natural.router_indices, [0, 1]);
    assert_eq!(forced.router_indices, [2, 1]);
    let rejected = layer
        .run_decode_step_with_teacher_force(
            std::slice::from_ref(&input),
            std::slice::from_ref(&initial),
            &[vec![2, 1]],
            &[vec![3.0, 3.0, 0.0, 0.0, 0.0, 0.0]],
        )
        .unwrap()
        .remove(0);
    assert_eq!(rejected.router_indices, natural.router_indices);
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

struct TableDirectory(PathBuf);

impl TableDirectory {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("sm80-ple-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join(TABLE_FILE), table_bytes()).unwrap();
        Self(path)
    }
}

impl Drop for TableDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn range<'a>(bytes: &'a [u8], directory: Option<&TableDirectory>) -> RangeReference<'a> {
    let package = ExecutionPackage::parse(bytes).unwrap().validate().unwrap();
    let host = directory.map(|directory| {
        Arc::new(HostTensors::open(&package.manifest().host_tensors, &directory.0).unwrap())
    });
    RangeReference::from_package(&package, host).unwrap()
}

fn range_state(model: &RangeReference<'_>) -> RangeState {
    let config = model.layers[0].model.config();
    let mut layers: Vec<_> = model.layers.iter().map(|_| state(config, 7)).collect();
    for layer in &mut layers[1..] {
        layer.pending_block = None;
        layer.pending_injection = None;
    }
    let ple_len = model.ple().map_or(0, |ple| {
        config.hc_count * config.hidden_size * ple.state_len()
    });
    RangeState {
        layers,
        ngram_context: vec![1, 2],
        ple_history: generated(ple_len, 0.2),
    }
}

/// The state after accepting tokens 0..=accepted of a range step.
fn commit(
    model: &RangeReference<'_>,
    outputs: &[RequestOutput],
    tokens: &[i64],
    state: &RangeState,
    accepted: usize,
) -> RangeState {
    let config = model.layers[0].model.config();
    let mut next = RangeState {
        layers: Vec::new(),
        ngram_context: [&state.ngram_context[..], &tokens[..=accepted]].concat()[accepted + 1..]
            .to_vec(),
        ple_history: state.ple_history.clone(),
    };
    for (layer, output) in model.layers.iter().zip(outputs) {
        let mut committed = output.rollback_state(accepted, config).unwrap();
        committed.pending_block = None;
        committed.pending_injection = None;
        next.layers.push(committed);
        if layer.ple.is_some() {
            let size = output.ple_conv_states.len() / output.tokens();
            next.ple_history =
                output.ple_conv_states[accepted * size..(accepted + 1) * size].to_vec();
        }
    }
    next.layers[0].pending_block = state.layers[0].pending_block.clone();
    next.layers[0].pending_injection = state.layers[0].pending_injection.clone();
    next
}

#[test]
fn single_layer_range_matches_the_layer0_reference() {
    let package = tiny_package();
    let model = range(&package, None);
    let layer0 = layer(&package);
    let initial = state(layer0.config(), 3);
    let streams = input(layer0.config(), 3);
    let expected = layer0
        .run_decode_step(
            std::slice::from_ref(&streams),
            std::slice::from_ref(&initial),
        )
        .unwrap();
    let actual = model
        .run_decode_step(
            &[RangeInput {
                input: streams,
                token_ids: vec![4, 5, 6],
            }],
            &[RangeState {
                layers: vec![initial],
                ngram_context: Vec::new(),
                ple_history: Vec::new(),
            }],
        )
        .unwrap();
    assert_output_equal(&actual[0][0], &expected[0]);
}

#[test]
fn range_speculative_tokens_match_sequential_decode_with_commit() {
    let package = tiny_range_package(2, true);
    let directory = TableDirectory::new("sequential");
    let model = range(&package, Some(&directory));
    let config = model.layers[0].model.config().clone();
    let initial = range_state(&model);
    let streams = input(&config, 5);
    let tokens = vec![3, 7, 5, 9, 4];
    let together = model
        .run_decode_step(
            &[RangeInput {
                input: streams.clone(),
                token_ids: tokens.clone(),
            }],
            std::slice::from_ref(&initial),
        )
        .unwrap();
    let token_size = config.hc_count * config.hidden_size;
    let mut current = initial;
    for position in 0..5 {
        let single = model
            .run_decode_step(
                &[RangeInput {
                    input: RequestInput {
                        tokens: 1,
                        streams: streams.streams
                            [position * token_size..(position + 1) * token_size]
                            .to_vec(),
                    },
                    token_ids: vec![tokens[position]],
                }],
                &[current.clone()],
            )
            .unwrap();
        for (layer, outputs) in single.iter().enumerate() {
            let full = &together[layer][0];
            let one = &outputs[0];
            let slice = |values: &[f32], tokens: usize| {
                let width = values.len() / tokens;
                values[position * width..(position + 1) * width].to_vec()
            };
            assert_f32_bits(&one.streams, &slice(&full.streams, 5));
            assert_f32_bits(&one.pending_block, &slice(&full.pending_block, 5));
            assert_f32_bits(&one.conv_states, &slice(&full.conv_states, 5));
            assert_f32_bits(&one.recurrent_states, &slice(&full.recurrent_states, 5));
            assert_f32_bits(&one.ple_conv_states, &slice(&full.ple_conv_states, 5));
            let k = config.top_k;
            assert_eq!(
                one.router_indices,
                full.router_indices[position * k..(position + 1) * k]
            );
        }
        let outputs: Vec<_> = single.iter().map(|layer| layer[0].clone()).collect();
        current = commit(&model, &outputs, &tokens[position..], &current, 0);
    }
    assert!(!together[1][0].ple_conv_states.is_empty());
    assert!(together[0][0].ple_conv_states.is_empty());
}

#[test]
fn range_rollback_matches_prefix_only_run() {
    let package = tiny_range_package(2, true);
    let directory = TableDirectory::new("rollback");
    let model = range(&package, Some(&directory));
    let config = model.layers[0].model.config().clone();
    let initial = range_state(&model);
    let streams = input(&config, 5);
    let tokens = vec![2, 4, 6, 8, 10];
    let run = |count: usize| {
        let outputs = model
            .run_decode_step(
                &[RangeInput {
                    input: RequestInput {
                        tokens: count,
                        streams: streams.streams[..count * config.hc_count * config.hidden_size]
                            .to_vec(),
                    },
                    token_ids: tokens[..count].to_vec(),
                }],
                std::slice::from_ref(&initial),
            )
            .unwrap();
        outputs
            .into_iter()
            .map(|layer| layer.into_iter().next().unwrap())
            .collect::<Vec<_>>()
    };
    let full = run(5);
    for accepted in 0..5 {
        let prefix = run(accepted + 1);
        let from_full = commit(&model, &full, &tokens, &initial, accepted);
        let from_prefix = commit(&model, &prefix, &tokens, &initial, accepted);
        assert_eq!(from_full, from_prefix);
        assert_eq!(
            from_full.ngram_context,
            [&[1, 2][..], &tokens[..=accepted]].concat()[accepted + 1..]
        );
    }
}

#[test]
fn ple_changes_layer1_onward_and_needs_its_host_table() {
    let with_ple = tiny_range_package(2, true);
    let without_ple = tiny_range_package(2, false);
    let directory = TableDirectory::new("effect");
    let model = range(&with_ple, Some(&directory));
    let plain = range(&without_ple, None);
    let config = model.layers[0].model.config().clone();
    let request = RangeInput {
        input: input(&config, 2),
        token_ids: vec![1, 2],
    };
    let mut plain_state = range_state(&model);
    plain_state.ple_history.clear();
    let a = model
        .run_decode_step(std::slice::from_ref(&request), &[range_state(&model)])
        .unwrap();
    let b = plain.run_decode_step(&[request], &[plain_state]).unwrap();
    assert_eq!(a[0][0], b[0][0]);
    assert_ne!(a[1][0].streams, b[1][0].streams);
    assert_eq!(a[1][0].ple_conv_states.len(), 2 * 64 * 9);

    let package = ExecutionPackage::parse(&with_ple)
        .unwrap()
        .validate()
        .unwrap();
    assert!(RangeReference::from_package(&package, None).is_err());
}

#[test]
fn final_head_combine_mix_and_argmax() {
    // Tiny head: H=2, HC=2, rank=1, vocab=3. Zero gate weights make the gated
    // mix the plain mean of sigmoid(0)=0.5 * normed streams.
    let head = super::FinalHeadReference::from_parts(
        2,
        2,
        1,
        3,
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0; 4],
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    );
    let streams = [3.0, 4.0, 3.0, 4.0];
    let out = head.forward(&streams, None, None).unwrap();
    assert_eq!(out.multi, streams);
    // Gemma RMSNorm of [3,4] with zero affine: [3,4]/sqrt(12.5+eps); sample is
    // mean over streams of 0.5*normed (identical streams) = 0.5*normed.
    let inv = 1.0 / (12.5f32 + 1e-6).sqrt();
    assert!((out.sample[0] - 0.5 * 3.0 * inv).abs() < 0.01); // BF16-rounded
    assert!((out.sample[1] - 0.5 * 4.0 * inv).abs() < 0.01);
    assert_eq!(out.argmax, 2); // logits [s0, s1, s0+s1]
    assert!(!out.near_tie);

    // Pending combine: weight 2*sigmoid(0/2)=1 adds the block to every stream.
    let combined = head
        .forward(&streams, Some(&[1.0, -1.0]), Some(&[0.0, 0.0]))
        .unwrap();
    assert_eq!(combined.multi, [4.0, 3.0, 4.0, 3.0]);
    assert!(head.forward(&streams, Some(&[1.0, 2.0]), None).is_err());
    assert!(head.forward(&[1.0], None, None).is_err());
}

#[test]
fn final_head_bf16_tie_first_index_and_flagged() {
    let head = super::FinalHeadReference::from_parts(
        2,
        2,
        1,
        3,
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0; 4],
        vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    );
    let out = head.forward(&[3.0, 4.0, 3.0, 4.0], None, None).unwrap();
    assert_eq!(out.argmax, 0);
    assert!(out.near_tie);
}

#[test]
fn nvfp4_w13_unequal_gate_and_up_global_scales_decode_independently() {
    // Test unequal [E, 2] gate/up global scales spanning the exact mtp.ref.qep
    // gate/up ratio range (0.3665..3.5657). Every nibble is 0x22 (+1.0, +1.0)
    // and every FP8 E4M3 block scale is 0x38 (1.0), so each dot product with an
    // all-1.0 input of length K=16 equals 16.0 * global_scale.
    let intermediate = 4;
    let columns = 16;
    let experts = 2;
    let packed = vec![0x22_u8; experts * 2 * intermediate * (columns / 2)];
    let scales = vec![0x38_u8; experts * 2 * intermediate * (columns / 16)];
    let x = vec![1.0_f32; columns];

    for (expert, gate_scale, up_scale) in
        [(0usize, 0.3665_f32, 1.0_f32), (1usize, 3.5657_f32, 1.0_f32)]
    {
        let out = super::nvfp4_linear_w13(
            &x,
            &packed,
            &scales,
            expert,
            intermediate,
            columns,
            gate_scale,
            up_scale,
        );
        assert_eq!(out.len(), 2 * intermediate);
        for row in 0..intermediate {
            assert!(
                (out[row] - 16.0 * gate_scale).abs() < 1e-5,
                "expert {expert} gate row {row}: got {}, expected {}",
                out[row],
                16.0 * gate_scale
            );
            assert!(
                (out[intermediate + row] - 16.0 * up_scale).abs() < 1e-5,
                "expert {expert} up row {row}: got {}, expected {}",
                out[intermediate + row],
                16.0 * up_scale
            );
        }
    }

    // End-to-end Layer0Reference check: scaling only up_scale by `factor` must
    // scale the routed expert output proportionally (and NOT leave it unchanged
    // as the single-scale bug did).
    let raw_equal = tiny_package();
    let base_pkg = ExecutionPackage::parse(&raw_equal)
        .unwrap()
        .validate()
        .unwrap();
    let (desc_offset, desc_len) = {
        let desc = base_pkg
            .manifest()
            .tensors
            .iter()
            .find(|t| t.name == "layers.0.mlp.experts.w13_weight_scale_2")
            .unwrap();
        (desc.offset as usize, desc.byte_length as usize)
    };
    let base_layer = Layer0Reference::from_package(base_pkg).unwrap();
    let cfg = base_layer.config().clone();
    let tokens = input(&cfg, 1);
    let init = state(&cfg, 0);
    let out_base = base_layer
        .run_decode_step(std::slice::from_ref(&tokens), &[init.clone()])
        .unwrap();

    // Flip every expert's up global scale in the serialized package from 0.75 to 0.75 * 3.5657
    // (updating its sha256 header entry) and verify the MoE pending_block changes materially.
    let mut modified = raw_equal.clone();
    let old_slice = &raw_equal[desc_offset..desc_offset + desc_len];
    let mut new_globals = Vec::with_capacity(old_slice.len());
    for pair in old_slice.chunks_exact(8) {
        let gate = f32::from_le_bytes(pair[0..4].try_into().unwrap());
        let up = f32::from_le_bytes(pair[4..8].try_into().unwrap());
        new_globals.extend_from_slice(&gate.to_le_bytes());
        new_globals.extend_from_slice(&(up * 3.5657_f32).to_le_bytes());
    }
    let old_hash = crate::execution_package::sha256(old_slice).hex();
    let new_hash = crate::execution_package::sha256(&new_globals).hex();
    let header_end = raw_equal.windows(5).position(|w| w == b"\nend\n").unwrap() + 5;
    let header = std::str::from_utf8(&raw_equal[..header_end])
        .unwrap()
        .replacen(&old_hash, &new_hash, 1);
    modified[..header.len()].copy_from_slice(header.as_bytes());
    modified[desc_offset..desc_offset + desc_len].copy_from_slice(&new_globals);

    let mod_pkg = ExecutionPackage::parse(&modified)
        .unwrap()
        .validate()
        .unwrap();
    let mod_layer = Layer0Reference::from_package(mod_pkg).unwrap();
    let out_mod = mod_layer
        .run_decode_step(std::slice::from_ref(&tokens), &[init])
        .unwrap();
    assert_eq!(out_base[0].router_indices, out_mod[0].router_indices);
    let max_diff = out_base[0]
        .pending_block
        .iter()
        .zip(&out_mod[0].pending_block)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "changing up global scale in w13_weight_scale_2 must change Layer0Reference MoE output (max_diff={max_diff})"
    );
}
