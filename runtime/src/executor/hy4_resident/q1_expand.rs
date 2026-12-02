use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

const ABI: &str = "hy4-q1-expand-kv/v1";
const ENTRY: &str = "hy4_q1_expand_kv_v1";
const MANIFEST_SHA256: &str = "5a119217b738297d0fa2e64ced15743e2b2b1ae0acd313d7c34ef8da691a00d7";
const CUBIN_SHA256: &str = "fe1f37cf6f40bdce529933f1e3b2ab480133a5768d2995e7dc7404e9a19afd05";
const SOURCE_SHA256: &str = "3611fd1a25490448bde6abb9ff13cb30ff87e1f7bb9f573b3200b959525f03de";
const THREADS: u32 = 128;

// Each tuple is (heads, first visible, last visible), with inclusive endpoints.
const ENVELOPE: &[(u32, usize, usize)] =
    &[(32, 32, 64), (32, 2045, 2048), (64, 32, 64), (64, 511, 512)];

const RANGE_ABI: &str = "hy4-q1-expand-kv-range/v3";
const RANGE_FIXTURE_SHA256: &str =
    "1db012e1956928fb5651948e058c9643708f8450b2a549bdd8f4173227d46536";
const STRICT_MANIFEST_SHA256: &str =
    "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3";
const SCALAR_MANIFEST_SHA256: &str =
    "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a";
const MLA_MANIFEST_SHA256: &str =
    "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648";
const RANGE_ENVELOPE: &[VisibleRange] =
    &[(32, 65, 147), (32, 197, 209), (64, 65, 147), (64, 197, 209)];
const TIMED_VISIBLE: &[usize] = &[
    64, 65, 69, 76, 80, 81, 96, 97, 107, 128, 129, 138, 144, 145, 147, 197, 208, 209,
];

type VisibleRange = (u32, usize, usize);

fn qualification_cases() -> impl Iterator<Item = (u32, usize)> {
    [(32, 64, 64), (64, 64, 64)]
        .into_iter()
        .chain(RANGE_ENVELOPE.iter().copied())
        .flat_map(|(heads, lo, hi)| (lo..=hi).map(move |visible| (heads, visible)))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn timing_gain(timing: &Value) -> bool {
    let Some(pairs) = timing["pairs"].as_array().filter(|p| p.len() == 8) else {
        return false;
    };
    let mut scalar = [0.0; 8];
    let mut candidate = [0.0; 8];
    for (i, pair) in pairs.iter().enumerate() {
        let order = if i % 2 == 0 {
            ["scalar", "candidate"]
        } else {
            ["candidate", "scalar"]
        };
        let milliseconds = |name: &str| {
            pair["ms"][name]
                .as_f64()
                .filter(|n| n.is_finite() && *n > 0.0)
        };
        let (Some(a), Some(b)) = (milliseconds("scalar"), milliseconds("candidate")) else {
            return false;
        };
        if pair["order"] != json!(order) {
            return false;
        }
        scalar[i] = a;
        candidate[i] = b;
    }
    scalar.sort_by(f64::total_cmp);
    candidate.sort_by(f64::total_cmp);
    candidate[3] / 2.0 + candidate[4] / 2.0 < scalar[3] / 2.0 + scalar[4] / 2.0
}

fn qualified_range(report: &Value) -> bool {
    if report["format"] != RANGE_ABI
        || report["fixture_sha256"] != RANGE_FIXTURE_SHA256
        || report["device_executed"] != true
        || report["complete"] != true
        || report["passed"] != true
        || report["artifacts_sha256"]
            != json!({
                "candidate": MANIFEST_SHA256, "candidate_cubin": CUBIN_SHA256,
                "direct_q1": STRICT_MANIFEST_SHA256, "mla_fidelity": SCALAR_MANIFEST_SHA256,
                "mla": MLA_MANIFEST_SHA256,
            })
        || report["devices"]
            .as_object()
            .is_none_or(|devices| devices.len() != 2)
    {
        return false;
    }
    let left = &report["devices"]["0"];
    let right = &report["devices"]["1"];
    left["uuid"] != right["uuid"] && [left, right].into_iter().all(|device| {
        device["uuid"].as_str().is_some_and(|uuid| uuid.starts_with("GPU-") && uuid.len() == 40)
            && device["resources"] == json!({"static_shared": 24832, "local": 0, "registers": 61, "binary_version": 80})
            && device["cases"].as_object().is_some_and(|cases| cases.len() == qualification_cases().count())
            && qualification_cases().all(|(heads, visible)| {
                let case = &device["cases"][format!("H{heads}-{visible}")];
                let outputs = &case["result_sha256"];
                case["passed"] == true
                    && case["heads"] == heads
                    && case["visible"] == visible
                    && case["context"] == visible
                    && case["offset_in_ticket"] == 0
                    && case["scalar_grid"] == json!([visible, heads, 1])
                    && case["candidate_grid"] == json!([visible.div_ceil(16), heads, 7])
                    && outputs["scalar"].as_str().is_some_and(is_sha256)
                    && outputs["candidate"] == outputs["scalar"]
                    && (!TIMED_VISIBLE.contains(&visible)
                        || (timing_gain(&case["events"]["expansion"])
                            && timing_gain(&case["events"]["gather_expand_strict_q1"])))
            })
    })
}

fn parse_range_selection(dir: &Path, selection: &Value) -> Result<String, String> {
    let expected = selection["component_receipt_sha256"]
        .as_str()
        .filter(|sha| is_sha256(sha))
        .ok_or("Hy4 Q1 range selection requires a detached component receipt SHA-256")?;
    if selection.as_object().is_none_or(|fields| fields.len() != 4)
        || selection["schema"] != RANGE_ABI
        || selection["manifest_sha256"] != MANIFEST_SHA256
        || selection["ranges"] != json!(RANGE_ENVELOPE)
    {
        return Err("Hy4 Q1 range selection differs from the sealed W22 ranges".into());
    }
    let receipt = read(dir, "component.json")?;
    if sha256(&receipt) != expected {
        return Err("Hy4 Q1 range component receipt digest differs".into());
    }
    let report =
        serde_json::from_slice(&receipt).map_err(|e| format!("Hy4 Q1 range receipt: {e}"))?;
    if !qualified_range(&report) {
        return Err(
            "Hy4 Q1 range selection requires passing CUDA parity and timings on both ordinals"
                .into(),
        );
    }
    Ok(expected.into())
}

fn parse_selection(mut selection: Value) -> Result<Vec<VisibleRange>, String> {
    if selection.as_object().is_none_or(|fields| fields.len() != 3)
        || selection["schema"] != ABI
        || selection["manifest_sha256"] != MANIFEST_SHA256
    {
        return Err("Hy4 Q1 expansion selection schema or manifest differs".into());
    }
    let ranges: Vec<VisibleRange> = serde_json::from_value(selection["ranges"].take())
        .map_err(|e| format!("Hy4 Q1 expansion selection ranges: {e}"))?;
    if ranges.is_empty() {
        return Err("Hy4 Q1 expansion selection requires at least one visible range".into());
    }
    let mut previous = None;
    for &(heads, lo, hi) in &ranges {
        let contained = ENVELOPE
            .iter()
            .any(|&(h, min, max)| heads == h && min <= lo && lo <= hi && hi <= max);
        if !contained || previous.is_some_and(|p| (heads, lo) <= p) {
            return Err(format!(
                "Hy4 Q1 expansion invalid visible range [{heads}, {lo}, {hi}]"
            ));
        }
        previous = Some((heads, hi));
    }
    Ok(ranges)
}

fn launch_shape(
    ranges: &[VisibleRange],
    heads: u32,
    visible: usize,
    context: usize,
    ordinary_singleton: bool,
) -> Option<(LaunchConfig, i32, i32)> {
    let context_i32 = i32::try_from(context).ok()?;
    if context < visible
        || !ranges
            .iter()
            .any(|&(h, lo, hi)| h == heads && (lo..=hi).contains(&visible))
        || ((!ordinary_singleton || context != visible)
            && RANGE_ENVELOPE
                .iter()
                .any(|&(h, lo, hi)| h == heads && (lo..=hi).contains(&visible)))
    {
        return None;
    }
    Some((
        LaunchConfig::new([visible.div_ceil(16) as u32, heads, 7], [THREADS, 1, 1], 0),
        visible as i32,
        context_i32,
    ))
}

pub(crate) struct Q1ExpandSource {
    image: Vec<u8>,
    ranges: Vec<VisibleRange>,
    selection_sha256: String,
    range_receipt_sha256: Option<String>,
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    let path = dir.join(name);
    std::fs::read(&path).map_err(|e| format!("Hy4 Q1 expansion {}: {e}", path.display()))
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl Q1ExpandSource {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        if sha256(&read(dir, "manifest.json")?) != MANIFEST_SHA256 {
            return Err(format!(
                "Hy4 Q1 expansion manifest must match {MANIFEST_SHA256}"
            ));
        }
        let image = read(dir, "project.cubin")?;
        if sha256(&image) != CUBIN_SHA256 {
            return Err(format!("Hy4 Q1 expansion cubin must match {CUBIN_SHA256}"));
        }
        let bytes = read(dir, "selection.json")?;
        let selection: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Hy4 Q1 expansion selection: {e}"))?;
        let (ranges, range_receipt_sha256) = if selection["schema"] == RANGE_ABI {
            let mut ranges: Vec<_> = ENVELOPE.iter().chain(RANGE_ENVELOPE).copied().collect();
            ranges.sort_unstable();
            (ranges, Some(parse_range_selection(dir, &selection)?))
        } else {
            (parse_selection(selection)?, None)
        };
        Ok(Self {
            image,
            ranges,
            selection_sha256: sha256(&bytes),
            range_receipt_sha256,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        let mut identity = json!({
            "abi": ABI, "architecture": "sm_80", "scope": "strict_q1",
            "entry": ENTRY, "manifest_sha256": MANIFEST_SHA256,
            "cubin_sha256": CUBIN_SHA256, "source_sha256": SOURCE_SHA256,
            "selection_sha256": self.selection_sha256,
            "visible_ranges_by_heads": self.ranges,
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        });
        if let Some(pin) = &self.range_receipt_sha256 {
            identity["component_receipt_sha256"] = json!(pin);
        }
        identity
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<Q1Expand<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!(
                "Hy4 Q1 expansion requires SM80 on device {}",
                info.ordinal
            ));
        }
        let err = |e| format!("Hy4 Q1 expansion on device {}: {e}", info.ordinal);
        let function = ctx
            .load_module(&self.image)
            .map_err(err)?
            .get_function(ENTRY)
            .map_err(err)?;
        let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
        if threads < THREADS as i32 || (sm, shared, local, regs) != (80, 24832, 0, 61) {
            return Err(format!(
                "Hy4 Q1 expansion attributes differ on device {}",
                info.ordinal
            ));
        }
        Ok(Q1Expand {
            function,
            ranges: self.ranges.clone(),
        })
    }
}

pub(super) struct Q1Expand<'c> {
    function: Function<'c>,
    ranges: Vec<VisibleRange>,
}

impl<'c> Q1Expand<'c> {
    pub(super) fn try_launch<'a>(
        &self,
        stream: &Stream<'c>,
        heads: u32,
        visible: usize,
        context: usize,
        ordinary_singleton: bool,
        buffers: impl FnOnce() -> [KernelArg<'c, 'a>; 3],
    ) -> Result<bool, String> {
        let Some((config, visible, context)) =
            launch_shape(&self.ranges, heads, visible, context, ordinary_singleton)
        else {
            return Ok(false);
        };
        let [gathered, weights, expanded] = buffers();
        stream
            .launch(
                &self.function,
                config,
                &[gathered, weights, expanded, visible.into(), context.into()],
            )
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_requires_complete_measured_evidence_for_both_ordinals() {
        let selection = json!({
            "schema": RANGE_ABI, "manifest_sha256": MANIFEST_SHA256,
            "ranges": RANGE_ENVELOPE, "component_receipt_sha256": "a".repeat(64),
        });
        assert!(parse_selection(selection).is_err());

        let mut receipt = json!({
            "format": RANGE_ABI, "device_executed": true, "complete": true, "passed": true,
            "fixture_sha256": RANGE_FIXTURE_SHA256,
            "artifacts_sha256": {"candidate": MANIFEST_SHA256, "candidate_cubin": CUBIN_SHA256,
                                 "direct_q1": STRICT_MANIFEST_SHA256, "mla_fidelity": SCALAR_MANIFEST_SHA256,
                                 "mla": MLA_MANIFEST_SHA256},
            "devices": {"0": {"uuid": "GPU-11111111-1111-1111-1111-111111111111", "cases": {}},
                        "1": {"uuid": "GPU-22222222-2222-2222-2222-222222222222", "cases": {}}},
        });
        for ordinal in ["0", "1"] {
            receipt["devices"][ordinal]["resources"] =
                json!({"static_shared": 24832, "local": 0, "registers": 61, "binary_version": 80});
            for (heads, visible) in qualification_cases() {
                let name = format!("H{heads}-{visible}");
                let mut row = json!({
                    "passed": true, "heads": heads, "visible": visible, "context": visible,
                    "offset_in_ticket": 0, "scalar_grid": [visible, heads, 1],
                    "candidate_grid": [visible.div_ceil(16), heads, 7],
                    "result_sha256": {"scalar": "a".repeat(64), "candidate": "a".repeat(64)},
                });
                if TIMED_VISIBLE.contains(&visible) {
                    let pairs: Vec<_> = (0..8).map(|i| json!({
                        "order": if i % 2 == 0 { ["scalar", "candidate"] } else { ["candidate", "scalar"] },
                        "ms": {"scalar": 3.0, "candidate": 1.0},
                    })).collect();
                    row["events"] = json!({
                        "expansion": {"pairs": pairs}, "gather_expand_strict_q1": {"pairs": pairs}
                    });
                }
                receipt["devices"][ordinal]["cases"][name] = row;
            }
        }
        assert!(qualified_range(&receipt));
        let mut bad = receipt.clone();
        bad["devices"]["1"]["cases"]["H64-209"]["events"]["expansion"]["pairs"][0]["ms"]["candidate"] =
            Value::Null;
        assert!(!qualified_range(&bad));
        assert!(!qualified_range(&json!({})));
        receipt["devices"].as_object_mut().unwrap().remove("1");
        assert!(!qualified_range(&receipt));
    }

    #[test]
    fn selection_can_narrow_visible_counts_per_head_count() {
        let selection = |ranges: Value| json!({"schema": ABI, "manifest_sha256": MANIFEST_SHA256, "ranges": ranges});
        let ranges = parse_selection(selection(json!([
            [32, 33, 51],
            [32, 2045, 2048],
            [64, 512, 512]
        ])))
        .unwrap();
        for (heads, visible, context, selected) in [
            (32, 32, 32, false),
            (32, 33, 33, true),
            (32, 51, 51, true),
            (32, 52, 52, false),
            (32, 2048, 4112, true),
            (64, 33, 33, false),
            (64, 511, 511, false),
            (64, 512, 593, true),
            (64, 512, 511, false),
            (64, 512, i32::MAX as usize + 1, false),
        ] {
            assert_eq!(
                launch_shape(&ranges, heads, visible, context, false).is_some(),
                selected
            );
        }
        for ranges in [
            json!([]),
            json!([[32, 1, 32]]),
            json!([[32, 32, 2048]]),
            json!([[64, 512, 511]]),
            json!([[32, 32, 40], [32, 40, 45]]),
            json!([[64, 512, 512], [32, 32, 40]]),
            json!([[16, 32, 64]]),
        ] {
            assert!(parse_selection(selection(ranges)).is_err());
        }
    }

    #[test]
    fn widened_cells_require_an_ordinary_singleton_and_full_visible_context() {
        let ranges: Vec<_> = ENVELOPE.iter().chain(RANGE_ENVELOPE).copied().collect();
        for heads in [32, 64] {
            for visible in [65usize, 147, 197, 209] {
                let (launch, _, _) = launch_shape(&ranges, heads, visible, visible, true).unwrap();
                assert_eq!(launch.grid, [visible.div_ceil(16) as u32, heads, 7]);
                assert!(launch_shape(&ranges, heads, visible, visible, false).is_none());
                assert!(launch_shape(&ranges, heads, visible, visible + 1, true).is_none());
                assert!(launch_shape(ENVELOPE, heads, visible, visible, true).is_none());
            }
            for visible in [31, 148, 196, 210] {
                assert!(launch_shape(&ranges, heads, visible, visible, true).is_none());
            }
            assert!(launch_shape(&ranges, heads, 64, 80, false).is_some());
        }
    }
}
