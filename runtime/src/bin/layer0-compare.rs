use sm80_runtime::execution_package::{ExecutionPackage, Tolerance};
use sm80_runtime::reference::npz::{NpyArray, Npz};
use sm80_runtime::reference::{Layer0Reference, RequestInput, RequestOutput, RequestState};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("layer0-compare: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, Box<dyn Error>> {
    let mut package = None;
    let mut npz = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--package") => {
                package = Some(PathBuf::from(
                    arguments.next().ok_or("--package needs a path")?,
                ))
            }
            Some("--npz") => {
                npz = Some(PathBuf::from(arguments.next().ok_or("--npz needs a path")?))
            }
            _ => {
                return Err(
                    "usage: layer0-compare --package PACKAGE.qep --npz REFERENCE.npz".into(),
                );
            }
        }
    }
    let package = package.ok_or("missing --package")?;
    let npz = npz.ok_or("missing --npz")?;
    let started = Instant::now();
    let expected = Npz::read(npz)?;
    let package_bytes = fs::read(package)?;
    let package = ExecutionPackage::parse(&package_bytes)?.validate()?;
    let tolerances: HashMap<_, _> = package.manifest().tolerances.iter().cloned().collect();
    let model = Layer0Reference::from_package(package)?;
    let config = model.config();
    let mut inputs = Vec::new();
    for request in 0..16 {
        let name = format!("request_{request}_input_streams");
        if !expected.contains(&name) {
            break;
        }
        let array = expected.get(&name)?;
        if array.shape.len() != 3 || array.shape[1..] != [config.hc_count, config.hidden_size] {
            return Err(format!("invalid input shape for request {request}").into());
        }
        inputs.push(RequestInput {
            tokens: array.shape[0],
            streams: array.f32()?.to_vec(),
        });
    }
    if inputs.is_empty() {
        return Err("NPZ contains no request_N_input_streams arrays".into());
    }
    if inputs.len() != 16
        && expected.contains(&format!("request_{}_input_streams", inputs.len() + 1))
    {
        return Err("NPZ request indices are not contiguous".into());
    }
    let states = vec![RequestState::zeros(config); inputs.len()];
    let loaded = Instant::now();
    let actual = model.run_decode_step(&inputs, &states)?;
    let forwarded = Instant::now();
    let mut passed = true;
    let mut stats = FloatStats::default();
    let mut positions_mismatch = 0_usize;
    let mut router_mismatch = 0_usize;
    let mut router_ties = 0_usize;
    let mut router_tie_exceptions = 0_usize;
    for (request, output) in actual.iter().enumerate() {
        let tokens = output.tokens();
        compare_float(
            "streams",
            &output.streams,
            expected.get(&format!("request_{request}_streams"))?,
            &[tokens, config.hc_count, config.hidden_size],
            tolerance(&tolerances, "layer_output")?,
            &mut stats,
        );
        compare_float(
            "pending_block",
            &output.pending_block,
            expected.get(&format!("request_{request}_pending_block"))?,
            &[tokens, config.hidden_size],
            tolerance(&tolerances, "hc_pending")?,
            &mut stats,
        );
        compare_float(
            "pending_injection",
            &output.pending_injection,
            expected.get(&format!("request_{request}_pending_injection"))?,
            &[tokens, config.hc_count],
            tolerance(&tolerances, "hc_pending")?,
            &mut stats,
        );
        compare_float(
            "conv_states",
            &output.conv_states,
            expected.get(&format!("request_{request}_conv_states"))?,
            &[tokens, config.conv_dim(), config.conv_kernel_size - 1],
            tolerance(&tolerances, "gdn_conv")?,
            &mut stats,
        );
        compare_float(
            "recurrent_states",
            &output.recurrent_states,
            expected.get(&format!("request_{request}_recurrent_states"))?,
            &[
                tokens,
                config.num_value_heads,
                config.value_head_dim,
                config.key_head_dim,
            ],
            tolerance(&tolerances, "gdn_recurrent")?,
            &mut stats,
        );
        compare_float(
            "router_weights",
            &output.router_weights,
            expected.get(&format!("request_{request}_router_weights"))?,
            &[tokens, config.top_k],
            tolerance(&tolerances, "layer_output")?,
            &mut stats,
        );
        let positions = expected.get(&format!("request_{request}_positions"))?;
        expect_shape(positions, &[tokens])?;
        for (&actual, &reference) in output.positions.iter().zip(positions.i64()?) {
            positions_mismatch += usize::from(actual != reference);
        }
        let indices = expected.get(&format!("request_{request}_router_indices"))?;
        expect_shape(indices, &[tokens, config.top_k])?;
        compare_router(
            output,
            indices.i32()?,
            config.num_experts,
            config.top_k,
            &mut router_mismatch,
            &mut router_ties,
            &mut router_tie_exceptions,
        );
    }
    print_float_stats("streams", &stats.streams);
    print_float_stats("pending_block", &stats.pending_block);
    print_float_stats("pending_injection", &stats.pending_injection);
    print_float_stats("conv_states", &stats.conv_states);
    print_float_stats("recurrent_states", &stats.recurrent_states);
    print_float_stats("router_weights", &stats.router_weights);
    println!(
        "positions mismatches={positions_mismatch} {}",
        if positions_mismatch == 0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "router_indices mismatches={router_mismatch} tie_tokens={router_ties} tie_exceptions={router_tie_exceptions} {}",
        if router_mismatch == 0 { "PASS" } else { "FAIL" }
    );
    passed &= stats.passed();
    passed &= positions_mismatch == 0 && router_mismatch == 0;
    let finished = Instant::now();
    println!("load_seconds={:.6}", (loaded - started).as_secs_f64());
    println!("forward_seconds={:.6}", (forwarded - loaded).as_secs_f64());
    println!(
        "comparison_seconds={:.6}",
        (finished - forwarded).as_secs_f64()
    );
    println!("total_seconds={:.6}", (finished - started).as_secs_f64());
    println!("OVERALL {}", if passed { "PASS" } else { "FAIL" });
    Ok(passed)
}

fn tolerance<'a>(
    tolerances: &'a HashMap<String, Tolerance>,
    name: &str,
) -> Result<&'a Tolerance, Box<dyn Error>> {
    tolerances
        .get(name)
        .ok_or_else(|| format!("missing tolerance {name}").into())
}

fn expect_shape(array: &NpyArray, expected: &[usize]) -> Result<(), Box<dyn Error>> {
    if array.shape != expected {
        return Err(format!("array shape {:?} does not match {expected:?}", array.shape).into());
    }
    Ok(())
}

#[derive(Default)]
struct FloatStats {
    streams: ErrorStats,
    pending_block: ErrorStats,
    pending_injection: ErrorStats,
    conv_states: ErrorStats,
    recurrent_states: ErrorStats,
    router_weights: ErrorStats,
}

impl FloatStats {
    fn passed(&self) -> bool {
        [
            &self.streams,
            &self.pending_block,
            &self.pending_injection,
            &self.conv_states,
            &self.recurrent_states,
            &self.router_weights,
        ]
        .iter()
        .all(|stats| stats.failures == 0)
    }
}

#[derive(Default)]
struct ErrorStats {
    max_absolute: f64,
    max_relative: f64,
    failures: usize,
}

fn compare_float(
    name: &str,
    actual: &[f32],
    expected: &NpyArray,
    shape: &[usize],
    tolerance: &Tolerance,
    stats: &mut FloatStats,
) {
    if let Err(error) =
        expect_shape(expected, shape).and_then(|_| expected.f32().map(|_| ()).map_err(Into::into))
    {
        println!("{name} max_abs=NA max_rel=NA failures=1 FAIL ({error})");
        match name {
            "streams" => stats.streams.failures += 1,
            "pending_block" => stats.pending_block.failures += 1,
            "pending_injection" => stats.pending_injection.failures += 1,
            "conv_states" => stats.conv_states.failures += 1,
            "recurrent_states" => stats.recurrent_states.failures += 1,
            "router_weights" => stats.router_weights.failures += 1,
            _ => unreachable!(),
        }
        return;
    }
    let reference = expected.f32().unwrap();
    let target = match name {
        "streams" => &mut stats.streams,
        "pending_block" => &mut stats.pending_block,
        "pending_injection" => &mut stats.pending_injection,
        "conv_states" => &mut stats.conv_states,
        "recurrent_states" => &mut stats.recurrent_states,
        "router_weights" => &mut stats.router_weights,
        _ => unreachable!(),
    };
    if actual.len() != reference.len() {
        target.failures += 1;
        return;
    }
    for (&actual, &reference) in actual.iter().zip(reference) {
        if !actual.is_finite() || !reference.is_finite() {
            target.failures += 1;
            target.max_absolute = f64::INFINITY;
            target.max_relative = f64::INFINITY;
            continue;
        }
        let absolute = f64::from((actual - reference).abs());
        let relative = if reference == 0.0 {
            if absolute == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            absolute / f64::from(reference.abs())
        };
        target.max_absolute = target.max_absolute.max(absolute);
        target.max_relative = target.max_relative.max(relative);
        if absolute > tolerance.absolute + tolerance.relative * f64::from(reference.abs()) {
            target.failures += 1;
        }
    }
}

fn print_float_stats(name: &str, stats: &ErrorStats) {
    println!(
        "{name} max_abs={:.9} max_rel={:.9} failures={} {}",
        stats.max_absolute,
        stats.max_relative,
        stats.failures,
        if stats.failures == 0 { "PASS" } else { "FAIL" }
    );
}

fn compare_router(
    output: &RequestOutput,
    expected: &[i32],
    experts: usize,
    top_k: usize,
    mismatches: &mut usize,
    ties: &mut usize,
    tie_exceptions: &mut usize,
) {
    for token in 0..output.tokens() {
        let actual = &output.router_indices[token * top_k..(token + 1) * top_k];
        let reference = &expected[token * top_k..(token + 1) * top_k];
        let probabilities = &output.router_probabilities[token * experts..(token + 1) * experts];
        let mut tie = false;
        for index in 0..top_k.saturating_sub(1) {
            tie |=
                probabilities[actual[index] as usize] == probabilities[actual[index + 1] as usize];
        }
        if top_k < experts {
            let boundary = probabilities[actual[top_k - 1] as usize];
            tie |= (0..experts)
                .filter(|&expert| !actual.contains(&(expert as i32)))
                .any(|expert| probabilities[expert] == boundary);
        }
        *ties += usize::from(tie);
        if actual != reference {
            if tie {
                *tie_exceptions += 1;
            } else {
                *mismatches += 1;
            }
        }
    }
}
