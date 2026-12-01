//! An external capture digest anchors both its payload and its checkpoint claim.
//! Keep the verified bytes private so a later rename or write cannot substitute
//! a different tensor between qualification stages.
use super::{Arithmetic, Boundary, CaptureView, MathVersion};
use crate::execution_package::sha256;
use crate::executor::hy4::{CHECKPOINT_CONTEXT, HIDDEN, LAYERS, STREAMS, VOCAB};
use serde_json::Value;
use std::{fs, path::Path};

const EVIDENCE: &str = "provenance.weight_evidence";
const FULL: &str = "pinned-shards-sha256-v1";
pub(super) const OBSERVED: &str = "observed-ranges-sha256-v1";
// SHA-256 of the canonical filename/length/LFS-digest map of all 50 release shards.
const RELEASE: &str = "9c3c3c07b324c26d45097db2b16bc390b65c31126368043224c7a8c82f4bb9b6";

fn hex_digest(bytes: &[u8]) -> String {
    sha256(bytes)
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureTrust {
    Audited,
    LegacyDiagnostic,
}

impl CaptureTrust {
    pub fn name(self) -> &'static str {
        match self {
            Self::Audited => "audited",
            Self::LegacyDiagnostic => "legacy-diagnostic",
        }
    }
}

pub struct CheckedCapture {
    bytes: Vec<u8>,
    sha256: String,
    trust: CaptureTrust,
    policy: (Arithmetic, MathVersion),
    evidence: Option<(String, String)>,
}

impl CheckedCapture {
    pub fn open(path: &Path, trusted_hex: &str, trust: CaptureTrust) -> Result<Self, String> {
        if trusted_hex.len() != 64 || !trusted_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("expected an externally supplied 64-digit capture SHA-256".into());
        }
        let read = || {
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            let sha256 = hex_digest(&bytes);
            if !sha256.eq_ignore_ascii_case(trusted_hex) {
                return Err(format!(
                    "capture SHA-256 mismatch, expected {trusted_hex}, got {sha256}"
                ));
            }
            let view = CaptureView::parse_source(&bytes, true)?;
            validate_schema(&view)?;
            validate_evidence(&view, trust)?;
            let policy = (view.arithmetic, view.math_version);
            let meta = &view.header["__metadata__"];
            let evidence = meta["weight_provenance"]
                .as_str()
                .zip(meta["weight_evidence_sha256"].as_str())
                .map(|(kind, digest)| (kind.to_owned(), digest.to_owned()));
            Ok(Self {
                bytes,
                sha256,
                trust,
                policy,
                evidence,
            })
        };
        read().map_err(|e: String| format!("{}: {e}", path.display()))
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }
    pub fn trust(&self) -> CaptureTrust {
        self.trust
    }
    pub fn weight_evidence(&self) -> (Option<&str>, Option<&str>) {
        match &self.evidence {
            Some((kind, digest)) => (Some(kind), Some(digest)),
            None => (None, None),
        }
    }
    pub fn policy(&self) -> (Arithmetic, MathVersion) {
        self.policy
    }
    /// Metadata from the same externally checksum-anchored bytes as the tensors.
    pub fn metadata(&self) -> Result<Value, String> {
        Ok(self.view()?.header["__metadata__"].clone())
    }
    pub fn restore(&self) -> Result<Boundary, String> {
        Boundary::read_view(self.view()?, None, CHECKPOINT_CONTEXT)
    }
    pub fn restore_at(&self, next: usize) -> Result<Boundary, String> {
        Boundary::read_view(self.view()?, Some(next), CHECKPOINT_CONTEXT)
    }
    pub(crate) fn replay_at(&self, next: Option<usize>) -> Result<Boundary, String> {
        Boundary::read_view(self.view()?, next, crate::executor::hy4::MAX_PREFIX)
    }
    pub fn streams(&self, next: usize) -> Result<Option<Vec<f32>>, String> {
        let view = self.view()?;
        view.streams(
            next,
            view.next_layer()?,
            view.token_count(CHECKPOINT_CONTEXT)?,
        )
    }
    /// Logical token positions visible to the last captured query of an indexed layer.
    pub fn selected_tokens(&self, layer: usize) -> Result<Option<Vec<u32>>, String> {
        if !crate::hy4_cache::DSA_LAYERS.contains(&layer) {
            return Err(format!("Hy4 layer {layer} has no compressed indexer"));
        }
        let view = self.view()?;
        let key = format!("layer.{layer}.selected");
        let Some(spec) = view.header.get(&key) else {
            return Ok(None);
        };
        if layer >= view.next_layer()? {
            return Err(format!("{key} belongs to an unexecuted layer"));
        }
        let n = view.token_count(CHECKPOINT_CONTEXT)?;
        let k = spec["shape"]
            .get(0)
            .and_then(Value::as_u64)
            .filter(|&k| k <= n.min(2048) as u64)
            .ok_or_else(|| format!("invalid count for {key}"))? as usize;
        let mut ids = Vec::with_capacity(k);
        let mut seen = std::collections::HashSet::with_capacity(k);
        for word in view.tensor(&key, "I64", &[k], 8)?.chunks_exact(8) {
            let id = i64::from_le_bytes(word.try_into().unwrap());
            if id < 0 || id as u64 >= n as u64 || !seen.insert(id) {
                return Err(format!("invalid logical token {id} in {key}"));
            }
            ids.push(id as u32);
        }
        Ok(Some(ids))
    }
    pub fn compare(&self, boundary: &Boundary) -> Result<(Value, bool), String> {
        let (mut report, pass) = boundary.compare_view(self.view()?)?;
        let (mode, digest) = self.weight_evidence();
        report["capture_sha256"] = serde_json::json!(self.sha256());
        report["capture_trust"] = serde_json::json!(self.trust().name());
        report["weight_provenance"] = serde_json::json!(mode);
        report["weight_evidence_sha256"] = serde_json::json!(digest);
        Ok((report, pass))
    }
    fn view(&self) -> Result<CaptureView<'_>, String> {
        CaptureView::parse_source(&self.bytes, true)
    }
}

fn validate_evidence(view: &CaptureView<'_>, trust: CaptureTrust) -> Result<(), String> {
    let meta = &view.header["__metadata__"];
    let mode = meta.get("weight_provenance");
    let claimed = meta.get("weight_evidence_sha256");
    let tensor = view.header.get(EVIDENCE);
    if mode.is_none()
        && claimed.is_none()
        && tensor.is_none()
        && trust == CaptureTrust::LegacyDiagnostic
    {
        return Ok(());
    }
    if meta.get("math_version").is_none() || meta.get("math_contract").is_none() {
        return Err(
            "checkpoint weight evidence needs an explicit math contract and version".into(),
        );
    }
    let mode = mode
        .and_then(Value::as_str)
        .ok_or("missing checkpoint weight_provenance")?;
    let claimed = claimed
        .and_then(Value::as_str)
        .ok_or("missing checkpoint weight_evidence_sha256")?;
    if mode == FULL {
        if claimed != RELEASE {
            return Err("incorrect full-checkpoint release shard digest".into());
        }
    } else if mode != OBSERVED || trust == CaptureTrust::Audited {
        return Err(format!("audited Hy4 capture requires {FULL}, found {mode}"));
    }
    let size = tensor
        .and_then(|t| t["shape"].as_array())
        .filter(|s| s.len() == 1)
        .and_then(|s| s[0].as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .ok_or("missing or invalid checkpoint weight evidence extent")?;
    let bytes = view.tensor(EVIDENCE, "U8", &[size], 1)?;
    if hex_digest(bytes) != claimed {
        return Err("checkpoint weight evidence bytes do not match the claimed SHA-256".into());
    }
    if mode == OBSERVED {
        let ranges: Vec<(&str, u64, u64, &str)> = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid observed checkpoint ranges: {e}"))?;
        if ranges.is_empty()
            || ranges
                .windows(2)
                .any(|pair| (pair[0].0, pair[0].1, pair[0].2) >= (pair[1].0, pair[1].1, pair[1].2))
            || ranges.iter().any(|&(name, off, size, digest)| {
                Path::new(name).file_name().and_then(|v| v.to_str()) != Some(name)
                    || !name.ends_with(".safetensors")
                    || size == 0
                    || off.checked_add(size).is_none()
                    || digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            })
        {
            return Err("invalid observed checkpoint range ledger".into());
        }
    }
    Ok(())
}

fn index(s: &str, limit: usize) -> bool {
    s.parse::<usize>()
        .is_ok_and(|i| i < limit && i.to_string() == s)
}

fn dtype<'a>(name: &str, activation: &'a str) -> Option<(&'a str, usize)> {
    let parts: Vec<_> = name.split('.').collect();
    let kind = match parts.as_slice() {
        ["tokens"] | ["dfly", "block_ids" | "greedy_ids" | "previous_ids"] => "I64",
        ["streams"] | ["target", "hidden"] | ["dfly", "hidden" | "corrected"] => activation,
        ["target", "logits"] | ["dfly", "logits" | "confidence_logits"] => "F32",
        ["provenance", "weight_evidence"] => "U8",
        [
            "layer",
            i,
            "selected" | "expert_ids" | "engram_hash_ids" | "engram_rows",
        ] if index(i, LAYERS) => "I64",
        ["layer", i, "router_logits" | "expert_weights"] if index(i, LAYERS) => "F32",
        ["layer", i, "streams"] if index(i, LAYERS) => activation,
        [
            "history",
            "25" | "29" | "33" | "37" | "41",
            "latent" | "rope",
        ] => activation,
        ["history", "25" | "29" | "33" | "37" | "41", "selected"] => "I64",
        ["dfly", "layer", i, "hidden"] if index(i, 5) => activation,
        [
            "layer",
            i,
            "q_b_proj" | "linear_gate" | "o_proj",
            "last_input" | "last_output",
        ] if index(i, LAYERS) => activation,
        [
            "dfly",
            "layer",
            i,
            "q_b_proj" | "linear_gate" | "o_proj",
            "last_input" | "last_output",
        ] if index(i, 5) => activation,
        _ => return None,
    };
    Some((
        kind,
        match kind {
            "I64" => 8,
            "F32" => 4,
            "BF16" => 2,
            _ => 1,
        },
    ))
}

fn validate_schema(view: &CaptureView<'_>) -> Result<(), String> {
    let (activation, version) = match view.arithmetic {
        Arithmetic::Bf16 => ("BF16", "hy4-reference-v2"),
        Arithmetic::Fp32 => ("F32", "hy4-reference-v1"),
    };
    if view.header["__metadata__"]["format"] != version {
        return Err("expected a versioned independent Hy4 oracle".into());
    }
    let n = view.token_count(CHECKPOINT_CONTEXT)?;
    let end = view.next_layer()?;
    let entries = view
        .header
        .as_object()
        .ok_or("invalid capture tensor map")?;
    let mut extents = Vec::new();
    for (name, desc) in entries.iter().filter(|(k, _)| k.as_str() != "__metadata__") {
        let (dtype, width) =
            dtype(name, activation).ok_or_else(|| format!("unknown Hy4 capture tensor {name}"))?;
        let shape = desc["shape"]
            .as_array()
            .ok_or_else(|| format!("invalid {name} shape"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("invalid capture dimension")
            })
            .collect::<Result<Vec<_>, _>>()?;
        view.tensor(name, dtype, &shape, width)?;
        let offsets = &desc["data_offsets"];
        extents.push((offsets[0].as_u64().unwrap(), offsets[1].as_u64().unwrap()));
        if end != LAYERS && (name.starts_with("target.") || name.starts_with("dfly.")) {
            return Err("unfinished target capture contains final outputs".into());
        }
    }
    extents.sort_unstable();
    let mut used = 0;
    for (start, end) in extents {
        if start != used {
            return Err("overlapping or missing capture data range".into());
        }
        used = end;
    }
    if used != view.data.len() as u64 {
        return Err("unused data after final capture tensor".into());
    }
    let item = if view.arithmetic == Arithmetic::Bf16 {
        2
    } else {
        4
    };
    view.tensor("streams", activation, &[1, n, STREAMS, HIDDEN], item)?;
    if end == LAYERS {
        view.tensor("target.hidden", activation, &[1, n, HIDDEN], item)?;
        view.tensor("target.logits", "F32", &[1, n, VOCAB], 4)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::hy4::capture::{
        ANGELSPEC_REVISION, REVISION, SNAPSHOT, TRANSFORMERS_REVISION,
    };
    use serde_json::json;

    fn fixture(mut meta: Value, evidence: Option<&[u8]>, activation: &str) -> Vec<u8> {
        let end = 8 + 2 * STREAMS * HIDDEN;
        meta["next_layer"] = json!("1");
        let mut header = json!({"__metadata__":meta,
            "tokens":{"dtype":"I64","shape":[1,1],"data_offsets":[0,8]},
            "streams":{"dtype":activation,"shape":[1,1,STREAMS,HIDDEN],"data_offsets":[8,end]}});
        let mut data = 120000i64.to_le_bytes().to_vec();
        data.resize(end, 0);
        if let Some(payload) = evidence {
            header[EVIDENCE] = json!({"dtype":"U8","shape":[payload.len()],"data_offsets":[end,end+payload.len()]});
            data.extend(payload);
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        bytes
    }

    #[test]
    fn audited_capture_requires_external_anchor_full_release_evidence_and_versioned_tensor_dtypes()
    {
        let pins: Value =
            serde_json::from_str(include_str!("../../../package/hy4_pins.json")).unwrap();
        let proof = serde_json::to_vec(&pins["shards"]).unwrap();
        assert_eq!(hex_digest(&proof), RELEASE);
        let legacy = json!({"format":"hy4-reference-v2","arithmetic":"bf16","math_version":"hy4-serving-v1",
            "math_contract":"production","snapshot":SNAPSHOT,"checkpoint_revision":REVISION,
            "checkpoint_metadata_revision":REVISION,"transformers_revision":TRANSFORMERS_REVISION,
            "angelspec_revision":ANGELSPEC_REVISION});
        let mut meta = legacy.clone();
        meta["weight_provenance"] = json!(FULL);
        meta["weight_evidence_sha256"] = json!(RELEASE);
        let path = std::env::temp_dir().join(format!(
            "hy4-checked-capture-{}.safetensors",
            std::process::id()
        ));
        let write = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            hex_digest(bytes)
        };
        let checked = |bytes: &[u8], trust| CheckedCapture::open(&path, &write(bytes), trust);
        let initial = fixture(meta.clone(), Some(&proof), "BF16");
        let verified = checked(&initial, CaptureTrust::Audited).unwrap();
        assert_eq!(
            verified.policy(),
            (Arithmetic::Bf16, MathVersion::Production)
        );
        assert_eq!(verified.trust(), CaptureTrust::Audited);
        assert_eq!(verified.weight_evidence(), (Some(FULL), Some(RELEASE)));
        assert!(CheckedCapture::open(&path, &"00".repeat(32), CaptureTrust::Audited).is_err());
        assert!(
            checked(
                &fixture(meta.clone(), Some(&proof), "F32"),
                CaptureTrust::Audited
            )
            .is_err()
        );
        assert!(
            checked(
                &fixture(meta.clone(), Some(b"unverified"), "BF16"),
                CaptureTrust::Audited
            )
            .is_err()
        );
        let historical = fixture(legacy, None, "BF16");
        assert!(checked(&historical, CaptureTrust::Audited).is_err());
        assert!(checked(&historical, CaptureTrust::LegacyDiagnostic).is_ok());
        meta["weight_provenance"] = json!(OBSERVED);
        meta["checkpoint_revision"] = json!("unverified");
        let ranges = serde_json::to_vec(&json!([[
            "model-experts-L01.safetensors",
            0,
            8,
            "ab".repeat(32)
        ]]))
        .unwrap();
        let observed_sha = hex_digest(&ranges);
        meta["weight_evidence_sha256"] = json!(observed_sha);
        let observed = fixture(meta, Some(&ranges), "BF16");
        assert!(checked(&observed, CaptureTrust::Audited).is_err());
        assert!(CaptureView::parse(&observed).is_err());
        let observed = checked(&observed, CaptureTrust::LegacyDiagnostic).unwrap();
        assert_eq!(
            observed.weight_evidence(),
            (Some(OBSERVED), Some(observed_sha.as_str()))
        );
        assert_eq!(observed.restore_at(1).unwrap().tokens(), [120000]);
        fs::remove_file(&path).unwrap();
        assert_eq!(verified.restore().unwrap().tokens(), [120000]);
        assert_eq!(
            verified.streams(1).unwrap().unwrap(),
            vec![0.; STREAMS * HIDDEN]
        );
    }
}
