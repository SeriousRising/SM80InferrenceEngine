//! Isolated replay through the resident rank's actual mmap gather, pinned copies,
//! cache-backed lookup, strided projections, gates and in-place residual update.
use super::*;
use crate::cuda::Blas;
use crate::execution_package::sha256;
use crate::executor::hy4_resident::{MATH_VERSION, MathMode, Rank, tests::with_slice};
use crate::hy4_cache::CacheLayout;
use crate::hy4_engram::TokenHistory;
use serde_json::{Value, json};
use std::{env, fs, path::PathBuf};

fn setting(key: &str) -> Result<String, String> {
    env::var(key).map_err(|e| format!("{key}: {e}"))
}

fn signed_order(word: u16) -> i32 {
    let mag = i32::from(word & 0x7fff);
    if word & 0x8000 == 0 { mag } else { -mag }
}

fn compare_words(stage: &str, actual: &[u16], expected: &[u16]) -> Result<bool, String> {
    if actual.is_empty() || actual.len() != expected.len() {
        return Err(format!("{stage}: incompatible stage extents"));
    }
    let mut bit_differences = 0;
    let mut one = 0;
    let mut over = 0;
    let mut nonfinite = 0;
    let mut max_ulp = 0;
    let mut max_abs = 0f32;
    let mut first_mismatch = None;
    let mut first_failure = None;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let x = f32::from_bits(u32::from(a) << 16);
        let y = f32::from_bits(u32::from(b) << 16);
        let finite = x.is_finite() && y.is_finite();
        let ulp = signed_order(a).abs_diff(signed_order(b));
        nonfinite += usize::from(!finite);
        bit_differences += usize::from(a != b);
        if finite {
            one += usize::from(ulp == 1);
            over += usize::from(ulp > 1);
            max_abs = max_abs.max((x - y).abs());
            max_ulp = max_ulp.max(ulp);
        }
        let detail = || {
            json!({"index":i,"actual":x,"expected":y,"actual_bits":a,"expected_bits":b,
                               "ulp":finite.then_some(ulp),"abs":finite.then(|| (x-y).abs())})
        };
        if a != b || !finite {
            first_mismatch.get_or_insert_with(detail);
        }
        if !finite || ulp > 1 {
            first_failure.get_or_insert_with(detail);
        }
    }
    println!(
        "{}",
        json!({"stage":stage,"elements":actual.len(),"bit_differences":bit_differences,
                          "exact":actual.len()-nonfinite-one-over,"one_ulp":one,"over_one_ulp":over,
                          "nonfinite":nonfinite,"max_ulp":max_ulp,"max_abs":max_abs,
                          "first_mismatch":first_mismatch,"first_failure":first_failure})
    );
    Ok(over == 0 && nonfinite == 0)
}

#[test]
fn engram_fidelity_gate_rejects_nonfinite_and_cross_zero_distance() {
    assert!(compare_words("one", &[0x8000, 0x3f81], &[0, 0x3f80]).unwrap());
    assert!(!compare_words("two", &[0x8001], &[1]).unwrap());
    assert!(!compare_words("nan", &[0x7fc0], &[0x7fc0]).unwrap());
}

#[test]
#[ignore = "requires an authenticated rank-zero slice, frozen Engram case, fidelity packs and selected SM80 device"]
fn resident_engram_matches_frozen_production_stages() -> Result<(), String> {
    if setting("HY4_RESIDENT_FIDELITY")? != "1" {
        return Err("expected HY4_RESIDENT_FIDELITY=1".into());
    }
    let data = fs::read(setting("HY4_ENGRAM_CASE")?).map_err(err)?;
    if sha256(&data).hex() != setting("HY4_ENGRAM_CASE_SHA256")? {
        return Err("frozen Engram case SHA-256 mismatch".into());
    }
    let case: Value = serde_json::from_slice(&data).map_err(err)?;
    if case["format"] != "hy4-engram-fidelity/v1"
        || case["math_contract"] != "production"
        || case["arithmetic"] != "bf16"
        || case["math_version"] != MATH_VERSION
        || case["checkpoint_revision"] != "f9eac06cf022cfd3dc2e8ed423922466b2adcd87"
        || case["transformers_revision"] != "0522432a32b2e89b0020fe28e8ffed350992b561"
    {
        return Err("invalid production Engram case provenance".into());
    }
    let layer = usize::try_from(case["layer"].as_u64().ok_or("missing layer")?).map_err(err)?;
    let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).map_err(err)?;
    let row_ids: Vec<i64> = serde_json::from_value(case["row_ids"].clone()).map_err(err)?;
    let rows = tokens.len();
    let physical: i32 = setting("HY4_RESIDENT_DEVICE")?.parse().map_err(err)?;
    let bf16 = |key: &str, count: usize| -> Result<Vec<u16>, String> {
        let words: Vec<u16> = serde_json::from_value(case[key].clone()).map_err(err)?;
        if words.len() != count {
            return Err(format!("wrong extent for frozen {key}"));
        }
        Ok(words)
    };
    with_slice(|source, packs, layers| {
        if !ENGRAM_LAYERS.contains(&layer) || layer >= layers || !(1..=16_384).contains(&rows) {
            return Err("Engram case exceeds provided rank slice or context".into());
        }
        let ctx = Context::new(physical).map_err(err)?;
        let layout = CacheLayout::new(16_384, 16, 0, rows).map_err(err)?;
        let library = env::var_os("HY4_RESIDENT_CUBLASLT").map(PathBuf::from);
        let blas = Blas::new(&ctx, library.as_deref()).map_err(err)?;
        let mut rank = Rank::from_source(
            &ctx,
            0,
            &layout,
            0..layers,
            source,
            packs,
            MathMode::Fidelity,
            blas,
        )?;
        let dev = &rank.dev;
        let scratch = &rank.graph.scratch;
        let memory = rank
            .graph
            .engrams
            .get_mut(&layer)
            .ok_or("missing rank Engram")?;
        let mut history = TokenHistory::default();
        let grams: Vec<_> = tokens.iter().map(|&id| history.push(id, None)).collect();
        let chosen: Vec<i64> = grams
            .iter()
            .flat_map(|&g| {
                memory
                    .host
                    .row_ids(g)
                    .map(|id| if g.active() { i64::from(id) } else { -1 })
            })
            .collect();
        if chosen != row_ids {
            return Err(format!(
                "layer {layer}: resident host row IDs differ from captured IDs"
            ));
        }
        let upload = bf16("input", rows * STREAM_WIDTH)?;
        let mut host = ctx.allocate_pinned::<u16>(upload.len()).map_err(err)?;
        host.as_mut_slice().map_err(err)?.copy_from_slice(&upload);
        dev.stream
            .copy_from_host_range(&host, &scratch.streams, 0)
            .map_err(err)?;
        memory.apply(
            dev,
            &scratch.engram,
            &format!("model.layers.{layer}.engram_layer"),
            &scratch.streams,
            &scratch.block,
            &grams,
            0,
        )?;
        let span = layout
            .span(0, Buffer::EngramRows, 0, 0, 0, rows)
            .ok_or("invalid lookup extent")?;
        let lookup = ctx.allocate::<u16>(rows * WIDTH).map_err(err)?;
        dev.stream
            .copy_device_bytes(
                &dev.cache,
                dev.cache_range(span)?.start,
                &lookup,
                0,
                lookup.byte_len(),
            )
            .map_err(err)?;
        let mut passed = true;
        for (name, buffer, width) in [
            ("lookup", &lookup, WIDTH),
            ("keys", &scratch.engram.keys, STREAM_WIDTH),
            ("value", &scratch.block, HIDDEN),
            ("gates", &scratch.engram.gates, STREAMS),
            ("updated", &scratch.streams, STREAM_WIDTH),
        ] {
            let n = rows * width;
            dev.stream
                .copy_to_host_range_len(buffer, 0, &host, n)
                .map_err(err)?;
            passed &= compare_words(name, &host.as_slice().map_err(err)?[..n], &bf16(name, n)?)?;
        }
        if passed {
            Ok(())
        } else {
            Err(format!("layer {layer} resident Engram parity failed"))
        }
    })
}
