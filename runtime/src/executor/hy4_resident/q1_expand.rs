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

type VisibleRange = (u32, usize, usize);

fn parse_selection(bytes: &[u8]) -> Result<Vec<VisibleRange>, String> {
    let mut selection: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("Hy4 Q1 expansion selection: {e}"))?;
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
) -> Option<(LaunchConfig, i32, i32)> {
    let context_i32 = i32::try_from(context).ok()?;
    if context < visible
        || !ranges
            .iter()
            .any(|&(h, lo, hi)| h == heads && (lo..=hi).contains(&visible))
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
        Ok(Self {
            image,
            ranges: parse_selection(&bytes)?,
            selection_sha256: sha256(&bytes),
        })
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": ABI, "architecture": "sm_80", "scope": "strict_q1",
            "entry": ENTRY, "manifest_sha256": MANIFEST_SHA256,
            "cubin_sha256": CUBIN_SHA256, "source_sha256": SOURCE_SHA256,
            "selection_sha256": self.selection_sha256,
            "visible_ranges_by_heads": self.ranges,
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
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
        buffers: impl FnOnce() -> [KernelArg<'c, 'a>; 3],
    ) -> Result<bool, String> {
        let Some((config, visible, context)) = launch_shape(&self.ranges, heads, visible, context)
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
    fn selection_can_narrow_visible_counts_per_head_count() {
        let selection = |ranges: Value| {
            serde_json::to_vec(
                &json!({"schema": ABI, "manifest_sha256": MANIFEST_SHA256, "ranges": ranges}),
            )
            .unwrap()
        };
        let ranges = parse_selection(&selection(json!([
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
                launch_shape(&ranges, heads, visible, context).is_some(),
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
            assert!(parse_selection(&selection(ranges)).is_err());
        }
    }
}
