use sm80_runtime::execution_package::{ExecutionPackage, Tolerance};
use sm80_runtime::host_tensors::HostTensors;
use sm80_runtime::reference::npz::{NpyArray, Npz};
use sm80_runtime::reference::{
    RangeInput, RangeReference, RangeState, RequestInput, RequestOutput, RequestState,
};
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str =
    "usage: layer0-compare --package PACKAGE.qep --npz REFERENCE.npz [--ple-dir CHECKPOINT_DIR]";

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

/// Rust CPU reference vs the NumPy reference NPZ (tools/reference_layer0.py), for layer 0 or
/// every layer of a range package (request_R_layer_L_* arrays).
fn run() -> Result<bool, Box<dyn Error>> {
    let mut package = None;
    let mut npz = None;
    let mut ple_dir = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().map(PathBuf::from).ok_or(USAGE);
        match argument.to_str() {
            Some("--package") => package = Some(value()?),
            Some("--npz") => npz = Some(value()?),
            Some("--ple-dir") => ple_dir = Some(value()?),
            _ => return Err(USAGE.into()),
        }
    }
    let package = package.ok_or("missing --package")?;
    let npz = npz.ok_or("missing --npz")?;
    let started = Instant::now();
    let expected = Npz::read(npz)?;
    let package_bytes = fs::read(package)?;
    let package = ExecutionPackage::parse(&package_bytes)?.validate()?;
    let tolerances: HashMap<_, _> = package.manifest().tolerances.iter().cloned().collect();
    let host = match (&ple_dir, package.manifest().host_tensors.is_empty()) {
        (_, true) => None,
        (Some(directory), false) => Some(Arc::new(HostTensors::open(
            &package.manifest().host_tensors,
            directory,
        )?)),
        (None, false) => return Err("the package has PLE; pass --ple-dir".into()),
    };
    let model = RangeReference::from_package(&package, host)?;
    let config = model.layers[0].model.config().clone();
    let indices: Vec<u32> = model.layers.iter().map(|layer| layer.index).collect();
    let indexed = expected.contains(&format!("request_0_layer_{}_streams", indices[0]));
    if !indexed && indices != [0] {
        return Err("the NPZ has no request_R_layer_L_* arrays for this range".into());
    }
    let mut inputs = Vec::new();
    let mut states = Vec::new();
    for request in 0..16 {
        let name = format!("request_{request}_input_streams");
        if !expected.contains(&name) {
            break;
        }
        let array = expected.get(&name)?;
        if array.shape.len() != 3 || array.shape[1..] != [config.hc_count, config.hidden_size] {
            return Err(format!("invalid input shape for request {request}").into());
        }
        let tokens = array.shape[0];
        let (token_ids, ngram_context, ple_history) = match model.ple() {
            Some(ple) => (
                expected
                    .get(&format!("request_{request}_token_ids"))?
                    .i64()?
                    .to_vec(),
                expected
                    .get(&format!("request_{request}_ngram_context"))?
                    .i64()?
                    .to_vec(),
                vec![0.0; config.hc_count * config.hidden_size * ple.state_len()],
            ),
            None => (vec![0; tokens], Vec::new(), Vec::new()),
        };
        inputs.push(RangeInput {
            input: RequestInput {
                tokens,
                streams: array.f32()?.to_vec(),
            },
            token_ids,
        });
        states.push(RangeState {
            layers: vec![RequestState::zeros(&config); indices.len()],
            ngram_context,
            ple_history,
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
    let loaded = Instant::now();
    let actual = model.run_decode_step(&inputs, &states)?;
    let forwarded = Instant::now();
    let mut passed = true;
    for (layer, outputs) in indices.iter().zip(&actual) {
        let mut stats = BTreeMap::new();
        let mut positions_mismatch = 0_usize;
        let mut router_mismatch = 0_usize;
        let mut router_ties = 0_usize;
        let mut router_tie_exceptions = 0_usize;
        for (request, output) in outputs.iter().enumerate() {
            let prefix = if indexed {
                format!("request_{request}_layer_{layer}_")
            } else {
                format!("request_{request}_")
            };
            let tokens = output.tokens();
            let width = config.hc_count * config.hidden_size;
            let recurrent = [
                tokens,
                config.num_value_heads,
                config.value_head_dim,
                config.key_head_dim,
            ];
            let mut checks: Vec<(&str, &[f32], Vec<usize>, &str)> = vec![
                (
                    "streams",
                    &output.streams,
                    vec![tokens, config.hc_count, config.hidden_size],
                    "layer_output",
                ),
                (
                    "pending_block",
                    &output.pending_block,
                    vec![tokens, config.hidden_size],
                    "hc_pending",
                ),
                (
                    "pending_injection",
                    &output.pending_injection,
                    vec![tokens, config.hc_count],
                    "hc_pending",
                ),
                (
                    "conv_states",
                    &output.conv_states,
                    vec![tokens, config.conv_dim(), config.conv_kernel_size - 1],
                    "gdn_conv",
                ),
                (
                    "recurrent_states",
                    &output.recurrent_states,
                    recurrent.to_vec(),
                    "gdn_recurrent",
                ),
                (
                    "router_weights",
                    &output.router_weights,
                    vec![tokens, config.top_k],
                    "layer_output",
                ),
            ];
            if !output.ple_conv_states.is_empty() {
                let window = output.ple_conv_states.len() / (tokens * width);
                checks.push((
                    "ple_conv_states",
                    &output.ple_conv_states,
                    vec![tokens, width, window],
                    "gdn_conv",
                ));
            }
            for (name, values, shape, tolerance_name) in checks {
                compare_float(
                    name,
                    values,
                    expected.get(&format!("{prefix}{name}"))?,
                    &shape,
                    tolerance(&tolerances, tolerance_name)?,
                    stats.entry(name).or_default(),
                );
            }
            let positions = expected.get(&format!("{prefix}positions"))?;
            expect_shape(positions, &[tokens])?;
            for (&actual, &reference) in output.positions.iter().zip(positions.i64()?) {
                positions_mismatch += usize::from(actual != reference);
            }
            let router = expected.get(&format!("{prefix}router_indices"))?;
            expect_shape(router, &[tokens, config.top_k])?;
            compare_router(
                output,
                router.i32()?,
                config.num_experts,
                config.top_k,
                &mut router_mismatch,
                &mut router_ties,
                &mut router_tie_exceptions,
            );
        }
        if indexed {
            println!("layer {layer}");
        }
        for (name, stats) in &stats {
            print_float_stats(name, stats);
        }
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
        passed &= stats.values().all(|stats| stats.failures == 0);
        passed &= positions_mismatch == 0 && router_mismatch == 0;
    }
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
    target: &mut ErrorStats,
) {
    if let Err(error) =
        expect_shape(expected, shape).and_then(|_| expected.f32().map(|_| ()).map_err(Into::into))
    {
        println!("{name} max_abs=NA max_rel=NA failures=1 FAIL ({error})");
        target.failures += 1;
        return;
    }
    let reference = expected.f32().unwrap();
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
