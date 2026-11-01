//! Rust QSA reference vs the NumPy reference on the cases `tools/compare_qsa.py --export-cases`
//! writes (teacher-forced vLLM capture steps), under the package's fixed tolerances.

use sm80_runtime::execution_package::{ExecutionPackage, Tolerance};
use sm80_runtime::reference::npz::Npz;
use sm80_runtime::reference::qsa::{QsaCache, QsaLayerReference};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("qsa-compare: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, Box<dyn Error>> {
    let mut package = None;
    let mut cases = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--package") => package = arguments.next().map(PathBuf::from),
            Some("--cases") => cases = arguments.next().map(PathBuf::from),
            _ => return Err("usage: qsa-compare --package LAYER.qep --cases CASES.npz".into()),
        }
    }
    let cases = Npz::read(cases.ok_or("missing --cases")?)?;
    let bytes = fs::read(package.ok_or("missing --package")?)?;
    let package = ExecutionPackage::parse(&bytes)?.validate()?;
    let tolerances: HashMap<_, _> = package.manifest().tolerances.iter().cloned().collect();
    let tolerance = |name: &str| -> Result<Tolerance, Box<dyn Error>> {
        tolerances
            .get(name)
            .copied()
            .ok_or_else(|| format!("package has no {name} tolerance").into())
    };
    let layer = QsaLayerReference::from_package(&package)?;
    let dims = layer.attention.dims;
    let mut passed = true;
    let mut steps = Vec::new();
    for order in 0.. {
        let name = |key: &str| format!("s{order}_{key}");
        if !cases.contains(&name("input_streams")) {
            break;
        }
        let f32s = |key: &str| -> Result<Vec<f32>, Box<dyn Error>> {
            Ok(cases.get(&name(key))?.f32()?.to_vec())
        };
        let positions: Vec<usize> = cases
            .get(&name("positions"))?
            .i64()?
            .iter()
            .map(|&position| position as usize)
            .collect();
        let mut cache = QsaCache::new(dims);
        cache.key = f32s("cache_key")?;
        cache.value = f32s("cache_value")?;
        cache.ring = f32s("cache_ring")?;
        cache.compressed = f32s("cache_compressed")?;
        let pending = if cases.contains(&name("in_pending_block")) {
            Some((f32s("in_pending_block")?, f32s("in_pending_injection")?))
        } else {
            None
        };
        let output = layer.run_step(
            &f32s("input_streams")?,
            &positions,
            &mut cache,
            pending
                .as_ref()
                .map(|(block, injection)| (&block[..], &injection[..])),
        )?;
        let concat = |field: fn(&sm80_runtime::reference::qsa::QsaTokenOutput) -> &[f32]| {
            output
                .attention
                .iter()
                .flat_map(field)
                .copied()
                .collect::<Vec<f32>>()
        };
        let selected: Vec<i32> = output
            .attention
            .iter()
            .flat_map(|token| token.selected.iter().copied())
            .collect();
        let expected_ids = cases.get(&name("router_indices"))?.i32()?;
        let top_k = layer.config().top_k;
        let router_sets_match = output
            .router_indices
            .chunks(top_k)
            .zip(expected_ids.chunks(top_k))
            .filter(|(actual, expected)| {
                let mut actual = actual.to_vec();
                let mut expected = expected.to_vec();
                actual.sort_unstable();
                expected.sort_unstable();
                actual == expected
            })
            .count();
        let mut checks = vec![
            check(
                "streams",
                &output.streams,
                &f32s("streams")?,
                tolerance("layer_output")?,
            ),
            check(
                "pending_block",
                &output.pending_block,
                &f32s("out_pending_block")?,
                tolerance("hc_pending")?,
            ),
            check(
                "pending_injection",
                &output.pending_injection,
                &f32s("out_pending_injection")?,
                tolerance("hc_pending")?,
            ),
            check(
                "attn_gated",
                &concat(|token| &token.attn_output),
                &f32s("attn_gated")?,
                tolerance("qsa_attention")?,
            ),
            check(
                "attn_output",
                &concat(|token| &token.output),
                &f32s("attn_output")?,
                tolerance("qsa_attention")?,
            ),
            check(
                "query",
                &concat(|token| &token.query),
                &f32s("query")?,
                tolerance("qsa_attention")?,
            ),
            check(
                "key",
                &concat(|token| &token.key),
                &f32s("key")?,
                tolerance("qsa_attention")?,
            ),
        ];
        let selection_exact = selected == cases.get(&name("selected"))?.i32()?;
        let router_exact = router_sets_match == positions.len();
        let step_passed = selection_exact && router_exact && checks.iter().all(|c| c.1);
        passed &= step_passed;
        steps.push(serde_json::json!({
            "step": order,
            "positions": [positions[0], positions[positions.len() - 1]],
            "pass": step_passed,
            "selection_exact": selection_exact,
            "router_set_matches": router_sets_match,
            "tokens": positions.len(),
            "max_abs": checks
                .drain(..)
                .map(|(name, _, max)| (name.to_owned(), serde_json::json!(max)))
                .collect::<serde_json::Map<_, _>>(),
        }));
    }
    if steps.is_empty() {
        return Err("no s<N>_ cases in the NPZ".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({ "pass": passed, "steps": steps }))?
    );
    Ok(passed)
}

/// (name, every element within atol + rtol*|expected|, max abs error).
fn check(
    name: &'static str,
    actual: &[f32],
    expected: &[f32],
    tolerance: Tolerance,
) -> (&'static str, bool, f64) {
    if actual.len() != expected.len() {
        return (name, false, f64::INFINITY);
    }
    let mut ok = true;
    let mut max = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        let error = (f64::from(a) - f64::from(e)).abs();
        ok &= error.is_finite()
            && error <= tolerance.absolute + tolerance.relative * f64::from(e).abs();
        max = max.max(error);
    }
    (name, ok, max)
}
