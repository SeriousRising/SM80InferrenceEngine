//! Worst-element dump for capture and replay runs (`--dump-worst DIR`).
//!
//! The envelope gates report only pooled statistics, which cannot say *which*
//! token, element or expert produced an outlier. With `--dump-worst` the run
//! keeps the `top` largest-error elements per (mode, layer, output) plus a
//! router record for every token whose native expert set differs from the
//! capture's (and for tokens with an over-limit MoE output), and writes them to
//! `DIR/worst.json` (`tools/explain_replay_dump.py` summarizes it). Router
//! records carry the token's captured and native router-logit rows, both expert
//! sets and weights, the top-10 cutoff on both sides, and the MoE input rows
//! when the executor captured them ([`super::ExecutorOptions::dump_worst`]);
//! current vLLM captures record no MoE input, so `captured_moe_input` is null
//! for them. Non-finite values serialize as the strings `"NaN"`/`"inf"`/`"-inf"`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::ExecutorError;
use super::compare::bf16_ulp;

pub const DUMP_FORMAT: &str = "sm80-worst-dump/v1";
pub const DEFAULT_TOP: usize = 16;
/// `worst_token` router records kept per (mode, layer), so a pathological run
/// stays bounded. Set-mismatch records (mismatch/tie/near_tie) are the dump's
/// primary evidence and are never capped.
const MAX_WORST_TOKEN_PER_LAYER: usize = 64;

/// Absolute error in BF16 steps: `|native - captured|` over the smaller ulp,
/// the same yardstick the gates' one-ulp allowance uses.
pub fn bf16_steps(native: f32, captured: f32) -> f64 {
    if !native.is_finite() || !captured.is_finite() {
        return f64::INFINITY;
    }
    let ulp = bf16_ulp(native).min(bf16_ulp(captured));
    if ulp > 0.0 {
        f64::from((native - captured).abs()) / ulp
    } else {
        0.0
    }
}

/// The top-`k` cutoff of a router row: the k-th and (k+1)-th logits and their
/// gap in BF16 steps at the k-th value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cutoff {
    pub kth: f32,
    pub next: f32,
    pub gap_bf16_steps: f64,
}

pub fn cutoff(logits: &[f32], k: usize) -> Option<Cutoff> {
    if k == 0 || logits.len() <= k {
        return None;
    }
    let mut ordered: Vec<f32> = logits.to_vec();
    ordered.sort_by(f32::total_cmp);
    let kth = ordered[ordered.len() - k];
    let next = ordered[ordered.len() - k - 1];
    let ulp = bf16_ulp(kth);
    Some(Cutoff {
        kth,
        next,
        gap_bf16_steps: if ulp > 0.0 {
            f64::from(kth - next) / ulp
        } else {
            0.0
        },
    })
}

/// One worst element of a gated output.
#[derive(Clone, Debug, PartialEq)]
pub struct WorstEntry {
    /// Replay chunk index; capture-step runs have no chunks.
    pub chunk: Option<usize>,
    /// Capture step name (`decode_000003`); empty when the runner does not know it.
    pub step: String,
    /// `chained` / `isolated` in replay, `step` in capture-step mode.
    pub mode: String,
    pub layer: u32,
    pub output: String,
    /// Token index within the capture step.
    pub token: usize,
    pub position: Option<i64>,
    /// Element index within the token's row of the output.
    pub index: usize,
    pub native: f32,
    pub captured: f32,
    /// The CPU reference's value, when the runner computed one.
    pub reference: Option<f32>,
    pub abs_error: f64,
    /// The gate's max limit for this output, when measured.
    pub limit: Option<f64>,
    pub bf16_steps: f64,
}

/// One token's router evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterEntry {
    pub chunk: Option<usize>,
    pub step: String,
    pub mode: String,
    pub layer: u32,
    pub token: usize,
    pub position: Option<i64>,
    /// `mismatch`, `tie`, `near_tie` (set differs, classified on the captured
    /// row) or `worst_token` (sets agree; recorded for an over-limit output).
    pub kind: String,
    pub captured_logits: Vec<f32>,
    pub native_logits: Option<Vec<f32>>,
    pub captured_indices: Vec<i32>,
    pub captured_weights: Vec<f32>,
    pub native_indices: Vec<i32>,
    pub native_weights: Vec<f32>,
    pub captured_cutoff: Option<Cutoff>,
    pub native_cutoff: Option<Cutoff>,
    pub native_moe_input: Option<Vec<f32>>,
    pub captured_moe_input: Option<Vec<f32>>,
}

/// Where a comparison is happening, handed to the compare paths so entries
/// know their chunk, step, mode and layer.
pub struct DumpContext<'a> {
    pub collector: &'a mut DumpCollector,
    pub chunk: Option<usize>,
    pub step: String,
    pub mode: String,
    pub layer: u32,
}

type EntryKey = (String, u32, String);
type RouterKey = (Option<usize>, String, String, u32, usize);

#[derive(Default)]
pub struct DumpCollector {
    top: usize,
    entries: BTreeMap<EntryKey, Vec<WorstEntry>>,
    router: BTreeMap<RouterKey, RouterEntry>,
}

impl DumpCollector {
    /// `top` worst elements per (mode, layer, output); 0 means [`DEFAULT_TOP`].
    pub fn new(top: usize) -> Self {
        Self {
            top: if top == 0 { DEFAULT_TOP } else { top },
            ..Self::default()
        }
    }

    pub fn record(&mut self, entry: WorstEntry) {
        let kept = self
            .entries
            .entry((entry.mode.clone(), entry.layer, entry.output.clone()))
            .or_default();
        if kept.len() >= self.top
            && kept
                .last()
                .is_some_and(|smallest| entry.abs_error <= smallest.abs_error)
        {
            return;
        }
        let at = kept.partition_point(|kept| kept.abs_error >= entry.abs_error);
        kept.insert(at, entry);
        kept.truncate(self.top);
    }

    /// Records a token row of one output, keeping its worst elements.
    #[allow(clippy::too_many_arguments)]
    pub fn record_row(
        &mut self,
        context: (&DumpContextMeta, &str),
        token: usize,
        position: Option<i64>,
        native: &[f32],
        reference: Option<&[f32]>,
        captured: &[f32],
        limit: Option<f64>,
    ) {
        let (meta, output) = context;
        // Built once per row: elements that cannot enter the top-N are rejected
        // against the smallest kept error before any entry is allocated (a
        // replay records ~1e8 elements here).
        let key = (meta.mode.clone(), meta.layer, output.to_owned());
        for (index, (&native, &captured)) in native.iter().zip(captured).enumerate() {
            let abs_error = if native.is_finite() && captured.is_finite() {
                f64::from((native - captured).abs())
            } else {
                f64::INFINITY
            };
            if self.entries.get(&key).is_some_and(|kept| {
                kept.len() >= self.top
                    && kept
                        .last()
                        .is_some_and(|smallest| abs_error <= smallest.abs_error)
            }) {
                continue;
            }
            self.record(WorstEntry {
                chunk: meta.chunk,
                step: meta.step.clone(),
                mode: meta.mode.clone(),
                layer: meta.layer,
                output: output.to_owned(),
                token,
                position,
                index,
                native,
                captured,
                reference: reference.and_then(|row| row.get(index).copied()),
                abs_error,
                limit,
                bf16_steps: bf16_steps(native, captured),
            });
        }
    }

    pub fn record_router(&mut self, entry: RouterEntry) {
        let key = (
            entry.chunk,
            entry.step.clone(),
            entry.mode.clone(),
            entry.layer,
            entry.token,
        );
        // Only worst_token records (sets agree; kept for an over-limit output)
        // are capped, so they cannot crowd out a later mismatch/tie record
        // for the same (mode, layer).
        let worst_token_capped = entry.kind == "worst_token"
            && self
                .router
                .values()
                .filter(|kept| {
                    kept.kind == "worst_token"
                        && kept.mode == entry.mode
                        && kept.layer == entry.layer
                })
                .count()
                >= MAX_WORST_TOKEN_PER_LAYER;
        match self.router.entry(key) {
            std::collections::btree_map::Entry::Occupied(mut occupied) => {
                let kept = occupied.get_mut();
                if kept.native_logits.is_none() {
                    kept.native_logits = entry.native_logits;
                    kept.native_cutoff = entry.native_cutoff;
                }
                if kept.native_moe_input.is_none() {
                    kept.native_moe_input = entry.native_moe_input;
                }
                if kept.captured_moe_input.is_none() {
                    kept.captured_moe_input = entry.captured_moe_input;
                }
                if kept.kind == "worst_token" && entry.kind != "worst_token" {
                    kept.kind = entry.kind;
                }
            }
            std::collections::btree_map::Entry::Vacant(vacant) => {
                if !worst_token_capped {
                    vacant.insert(entry);
                }
            }
        }
    }

    pub fn entry_count(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    pub fn router_count(&self) -> usize {
        self.router.len()
    }

    /// Writes `worst.json` under `directory` (created when missing).
    pub fn write(&self, directory: &Path) -> Result<PathBuf, ExecutorError> {
        std::fs::create_dir_all(directory).map_err(|source| ExecutorError::Io {
            path: directory.to_owned(),
            source,
        })?;
        let entries: Vec<Value> = self
            .entries
            .values()
            .flat_map(|kept| kept.iter().map(entry_json))
            .collect();
        let router: Vec<Value> = self.router.values().map(router_json).collect();
        let document = json!({
            "format": DUMP_FORMAT,
            "top": self.top,
            "entries": entries,
            "router": router,
        });
        let path = directory.join("worst.json");
        let mut bytes = serde_json::to_vec_pretty(&document)
            .map_err(|error| ExecutorError::Npz(format!("worst dump: {error}")))?;
        bytes.push(b'\n');
        std::fs::write(&path, bytes).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        Ok(path)
    }
}

/// The location half of a [`DumpContext`], cloneable without the collector.
#[derive(Clone, Debug)]
pub struct DumpContextMeta {
    pub chunk: Option<usize>,
    pub step: String,
    pub mode: String,
    pub layer: u32,
}

impl DumpContext<'_> {
    pub fn meta(&self) -> DumpContextMeta {
        DumpContextMeta {
            chunk: self.chunk,
            step: self.step.clone(),
            mode: self.mode.clone(),
            layer: self.layer,
        }
    }
}

fn num(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else if value.is_nan() {
        json!("NaN")
    } else if value > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn nums(values: &[f32]) -> Value {
    Value::Array(values.iter().map(|&value| num(f64::from(value))).collect())
}

fn cutoff_json(cutoff: Option<Cutoff>) -> Value {
    match cutoff {
        Some(cutoff) => json!({
            "kth": num(f64::from(cutoff.kth)),
            "next": num(f64::from(cutoff.next)),
            "gap_bf16_steps": num(cutoff.gap_bf16_steps),
        }),
        None => Value::Null,
    }
}

fn entry_json(entry: &WorstEntry) -> Value {
    json!({
        "chunk": entry.chunk,
        "step": entry.step,
        "mode": entry.mode,
        "layer": entry.layer,
        "output": entry.output,
        "token": entry.token,
        "position": entry.position,
        "index": entry.index,
        "native": num(f64::from(entry.native)),
        "captured": num(f64::from(entry.captured)),
        "reference": entry.reference.map(|value| num(f64::from(value))),
        "abs_error": num(entry.abs_error),
        "limit": entry.limit.map(num),
        "bf16_steps": num(entry.bf16_steps),
        "failing": entry.limit.is_some_and(|limit| entry.abs_error > limit && entry.bf16_steps > 1.0),
    })
}

fn router_json(entry: &RouterEntry) -> Value {
    json!({
        "chunk": entry.chunk,
        "step": entry.step,
        "mode": entry.mode,
        "layer": entry.layer,
        "token": entry.token,
        "position": entry.position,
        "kind": entry.kind,
        "captured_logits": nums(&entry.captured_logits),
        "native_logits": entry.native_logits.as_deref().map(nums),
        "captured_indices": entry.captured_indices,
        "captured_weights": nums(&entry.captured_weights),
        "native_indices": entry.native_indices,
        "native_weights": nums(&entry.native_weights),
        "captured_cutoff": cutoff_json(entry.captured_cutoff),
        "native_cutoff": cutoff_json(entry.native_cutoff),
        "native_moe_input": entry.native_moe_input.as_deref().map(nums),
        "captured_moe_input": entry.captured_moe_input.as_deref().map(nums),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(abs_error: f64, index: usize) -> WorstEntry {
        WorstEntry {
            chunk: Some(2),
            step: "decode_000001".to_owned(),
            mode: "isolated".to_owned(),
            layer: 36,
            output: "pending_block".to_owned(),
            token: 3,
            position: Some(41),
            index,
            native: 1.0,
            captured: 1.0 - abs_error as f32,
            reference: None,
            abs_error,
            limit: Some(0.01),
            bf16_steps: 2.0,
        }
    }

    #[test]
    fn collector_keeps_only_the_top_errors_per_output() {
        let mut collector = DumpCollector::new(2);
        for (index, error) in [(0, 0.5), (1, 0.1), (2, 0.9), (3, 0.2)] {
            collector.record(entry(error, index));
        }
        assert_eq!(collector.entry_count(), 2);
        let kept = &collector.entries[&("isolated".to_owned(), 36, "pending_block".to_owned())];
        assert_eq!(
            kept.iter().map(|kept| kept.index).collect::<Vec<_>>(),
            [2, 0]
        );
        // A different output has its own budget.
        let mut other = entry(0.05, 7);
        other.output = "streams".to_owned();
        collector.record(other);
        assert_eq!(collector.entry_count(), 3);
        // Zero means the default.
        assert_eq!(DumpCollector::new(0).top, DEFAULT_TOP);
    }

    #[test]
    fn worst_token_records_are_capped_but_mismatches_never_are() {
        let router = |kind: &str, token: usize| RouterEntry {
            chunk: Some(0),
            step: "prefill_000000".to_owned(),
            mode: "isolated".to_owned(),
            layer: 36,
            token,
            position: None,
            kind: kind.to_owned(),
            captured_logits: Vec::new(),
            native_logits: None,
            captured_indices: Vec::new(),
            captured_weights: Vec::new(),
            native_indices: Vec::new(),
            native_weights: Vec::new(),
            captured_cutoff: None,
            native_cutoff: None,
            native_moe_input: None,
            captured_moe_input: None,
        };
        let mut collector = DumpCollector::new(2);
        for token in 0..MAX_WORST_TOKEN_PER_LAYER + 6 {
            collector.record_router(router("worst_token", token));
        }
        assert_eq!(collector.router_count(), MAX_WORST_TOKEN_PER_LAYER);
        // Mismatches arriving after the worst_token cap fills are still kept.
        for token in 0..MAX_WORST_TOKEN_PER_LAYER + 6 {
            collector.record_router(router("mismatch", 1_000 + token));
            collector.record_router(router("tie", 2_000 + token));
        }
        assert_eq!(
            collector.router_count(),
            MAX_WORST_TOKEN_PER_LAYER + 2 * (MAX_WORST_TOKEN_PER_LAYER + 6)
        );
    }

    #[test]
    fn cutoff_reports_the_gap_in_bf16_steps() {
        // 4.0 has ulp 0.03125; one step below it is 3.96875.
        let mut logits = vec![0.0; 512];
        logits[..10].fill(4.0);
        logits[10] = 4.0 - 0.03125;
        let found = cutoff(&logits, 10).unwrap();
        assert_eq!((found.kth, found.next), (4.0, 4.0 - 0.03125));
        assert!((found.gap_bf16_steps - 1.0).abs() < 1e-9);
        logits[10] = 4.0;
        assert_eq!(cutoff(&logits, 10).unwrap().gap_bf16_steps, 0.0);
        assert_eq!(cutoff(&logits[..10], 10), None);
        // Same-binade neighbours are one step; crossing below 4.0 halves the ulp,
        // so the min-ulp yardstick counts that pair as two steps.
        assert_eq!(bf16_steps(4.0, 4.0 + 0.03125), 1.0);
        assert_eq!(bf16_steps(4.0, 4.0 - 0.03125), 2.0);
        assert_eq!(bf16_steps(f32::NAN, 0.0), f64::INFINITY);
    }

    #[test]
    fn write_round_trips_entries_and_router_rows() {
        let directory = std::env::temp_dir().join(format!("sm80-dump-test-{}", std::process::id()));
        let mut collector = DumpCollector::new(4);
        collector.record(entry(0.5, 11));
        collector.record_router(RouterEntry {
            chunk: Some(2),
            step: "decode_000001".to_owned(),
            mode: "isolated".to_owned(),
            layer: 36,
            token: 3,
            position: Some(41),
            kind: "mismatch".to_owned(),
            captured_logits: vec![0.25; 512],
            native_logits: Some(vec![f32::NAN; 512]),
            captured_indices: (0..10).collect(),
            captured_weights: vec![0.1; 10],
            native_indices: (1..11).collect(),
            native_weights: vec![0.1; 10],
            captured_cutoff: cutoff(&[0.25; 512], 10),
            native_cutoff: None,
            native_moe_input: Some(vec![1.0; 4]),
            captured_moe_input: None,
        });
        // A second record for the same token merges instead of duplicating.
        collector.record_router(RouterEntry {
            chunk: Some(2),
            step: "decode_000001".to_owned(),
            mode: "isolated".to_owned(),
            layer: 36,
            token: 3,
            position: Some(41),
            kind: "worst_token".to_owned(),
            captured_logits: vec![0.25; 512],
            native_logits: None,
            captured_indices: (0..10).collect(),
            captured_weights: vec![0.1; 10],
            native_indices: (1..11).collect(),
            native_weights: vec![0.1; 10],
            captured_cutoff: None,
            native_cutoff: None,
            native_moe_input: None,
            captured_moe_input: Some(vec![2.0; 4]),
        });
        assert_eq!(collector.router_count(), 1);
        let path = collector.write(&directory).unwrap();
        let document: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(document["format"], DUMP_FORMAT);
        assert_eq!(document["entries"][0]["index"], 11);
        assert_eq!(document["entries"][0]["failing"], true);
        let router = &document["router"][0];
        assert_eq!(router["kind"], "mismatch");
        assert_eq!(router["captured_logits"].as_array().unwrap().len(), 512);
        assert_eq!(router["native_logits"][0], "NaN");
        assert_eq!(router["captured_moe_input"][0], 2.0);
        assert_eq!(router["native_cutoff"], Value::Null);
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
