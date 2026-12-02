//! Safetensors interchange with tools/reference_hy4.py. A resumed target range
//! needs the whole prefix's streams and IDs, including for Engram on either rank.
mod checked;
use super::{
    Arithmetic, Backend, CHECKPOINT_CONTEXT, HIDDEN, LAYERS, MAX_PREFIX, STREAM_WIDTH, STREAMS,
    validate_prefix, validate_text,
};
use crate::executor::e1::f32_to_bf16;
use crate::host_tensors::MappedFile;
use crate::reference::decode_bf16;
pub use checked::{CaptureTrust, CheckedCapture};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const SNAPSHOT: &str = "d9b859bb971051be663ede512e855900d34c2021f443d248960f5452b7ed53e2";
const REVISION: &str = "f9eac06cf022cfd3dc2e8ed423922466b2adcd87";
const TRANSFORMERS_REVISION: &str = "0522432a32b2e89b0020fe28e8ffed350992b561";
const ANGELSPEC_REVISION: &str = "9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee";

/// The short-prefix eager target bypasses pooled index selection. Downstream
/// DFly and long-context consumers still need the numerical contract of the capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathVersion {
    Production,
    HfEager,
}

impl MathVersion {
    pub fn contract(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::HfEager => "hf-eager",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Production => "hy4-serving-v1",
            Self::HfEager => "hy4-hf-eager-v1",
        }
    }
}

pub(super) enum Array {
    F32(Vec<usize>, Vec<f32>),
    I64(Vec<usize>, Vec<i64>),
}

pub struct Boundary {
    pub(super) ids: Vec<i64>,
    pub(super) arithmetic: Option<Arithmetic>,
    pub(super) math_version: MathVersion,
    pub(super) next_layer: usize,
    pub(super) streams: Vec<f32>,
    pub(super) outputs: BTreeMap<String, Array>,
}

struct CaptureView<'a> {
    header: Value,
    data: &'a [u8],
    arithmetic: Arithmetic,
    math_version: MathVersion,
}
impl<'a> CaptureView<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        Self::parse_source(bytes, false)
    }
    fn parse_source(bytes: &'a [u8], checked: bool) -> Result<Self, String> {
        let size = bytes.get(..8).ok_or("truncated safetensors length")?;
        let size = usize::try_from(u64::from_le_bytes(size.try_into().unwrap()))
            .map_err(|_| "invalid header size")?;
        if size > 8 << 20 {
            return Err("oversized Hy4 capture header".into());
        }
        let header: Value =
            serde_json::from_slice(bytes.get(8..8 + size).ok_or("truncated capture header")?)
                .map_err(|e| e.to_string())?;
        let data = &bytes[8 + size..];
        let meta = &header["__metadata__"];
        let format = meta["format"]
            .as_str()
            .ok_or("missing Hy4 capture format")?;
        let arithmetic = match (format, meta["arithmetic"].as_str()) {
            ("hy4-native-v1" | "hy4-native-v2" | "hy4-reference-v1", Some("fp32")) => {
                Arithmetic::Fp32
            }
            ("hy4-native-v1" | "hy4-native-v2" | "hy4-reference-v2", Some("bf16")) => {
                Arithmetic::Bf16
            }
            _ => return Err("incompatible Hy4 capture arithmetic or version".into()),
        };
        let math_version = match meta.get("math_version") {
            Some(Value::String(s)) if s == MathVersion::Production.tag() => MathVersion::Production,
            Some(Value::String(s)) if s == MathVersion::HfEager.tag() => MathVersion::HfEager,
            None if matches!(
                format,
                "hy4-reference-v1" | "hy4-reference-v2" | "hy4-native-v1"
            ) =>
            {
                MathVersion::HfEager
            }
            _ => return Err("missing or unsupported Hy4 capture math_version".into()),
        };
        let contract = meta.get("math_contract").and_then(Value::as_str);
        if meta.get("math_version").is_some() != meta.get("math_contract").is_some()
            || (meta.get("math_contract").is_some() && contract != Some(math_version.contract()))
        {
            return Err("inconsistent Hy4 capture math_contract and math_version".into());
        }
        if format == "hy4-reference-v1" && meta.get("transformers_revision").is_none() {
            return Err(
                "unversioned v1 capture predates source pins; replay its tokens from layer zero"
                    .into(),
            );
        }
        let revisions_required = matches!(
            format,
            "hy4-reference-v1" | "hy4-reference-v2" | "hy4-native-v2"
        );
        let valid_checkpoint = if meta["weight_provenance"] == checked::OBSERVED {
            checked && meta["checkpoint_revision"] == "unverified"
        } else {
            meta["checkpoint_revision"] == REVISION
        };
        if meta["snapshot"] != SNAPSHOT
            || !valid_checkpoint
            || ((format.starts_with("hy4-reference-") || format == "hy4-native-v2")
                && meta["checkpoint_metadata_revision"] != REVISION)
            || [
                ("transformers_revision", TRANSFORMERS_REVISION),
                ("angelspec_revision", ANGELSPEC_REVISION),
            ]
            .iter()
            .any(|&(key, pin)| (revisions_required || meta.get(key).is_some()) && meta[key] != pin)
        {
            return Err("incompatible Hy4 snapshot or source revision".into());
        }
        Ok(Self {
            header,
            data,
            arithmetic,
            math_version,
        })
    }

    fn floats(&self, name: &str, shape: &[usize], activation: bool) -> Result<Vec<f32>, String> {
        if activation && self.arithmetic == Arithmetic::Bf16 {
            Ok(self
                .tensor(name, "BF16", shape, 2)?
                .chunks_exact(2)
                .map(|b| decode_bf16(u16::from_le_bytes(b.try_into().unwrap())))
                .collect())
        } else {
            Ok(self
                .tensor(name, "F32", shape, 4)?
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect())
        }
    }

    fn next_layer(&self) -> Result<usize, String> {
        self.header["__metadata__"]["next_layer"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n <= LAYERS)
            .ok_or_else(|| "invalid next_layer in capture".into())
    }

    fn token_count(&self, limit: usize) -> Result<usize, String> {
        let n = self.header["tokens"]["shape"]
            .get(1)
            .and_then(Value::as_u64)
            .filter(|n| (1..=limit as u64).contains(n))
            .ok_or_else(|| format!("Hy4 capture needs 1..={limit} text tokens"))?
            as usize;
        self.tensor("tokens", "I64", &[1, n], 8)?;
        Ok(n)
    }

    fn streams(&self, layer: usize, end: usize, tokens: usize) -> Result<Option<Vec<f32>>, String> {
        if layer > LAYERS {
            return Err(format!("invalid Hy4 stream boundary {layer}"));
        }
        if layer > end || (layer == 0 && layer != end) {
            return Ok(None);
        }
        let key = if layer == end {
            "streams".to_owned()
        } else {
            format!("layer.{}.streams", layer - 1)
        };
        if self.header.get(&key).is_none() {
            return Ok(None);
        }
        let values = self.floats(&key, &[1, tokens, STREAMS, HIDDEN], true)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite Hy4 {key}"));
        }
        Ok(Some(values))
    }

    fn tensor(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        item: usize,
    ) -> Result<&[u8], String> {
        let desc = &self.header[name];
        if desc["dtype"] != dtype || desc["shape"] != json!(shape) {
            return Err(format!("invalid {name} capture layout"));
        }
        let offsets = desc["data_offsets"]
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or("invalid capture offsets")?;
        let off = |i: usize| {
            offsets[i]
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or("invalid capture offset")
        };
        let (a, b) = (off(0)?, off(1)?);
        let len = shape
            .iter()
            .try_fold(item, |size, &dim| size.checked_mul(dim))
            .ok_or_else(|| format!("invalid {name} capture size"))?;
        let view = self
            .data
            .get(a..b)
            .filter(|s| s.len() == len)
            .ok_or_else(|| format!("invalid {name} capture extent"))?;
        Ok(view)
    }
}

impl Boundary {
    pub fn new(ids: Vec<i64>) -> Result<Self, String> {
        Self::with_math(ids, MathVersion::Production)
    }

    pub fn with_math(ids: Vec<i64>, math_version: MathVersion) -> Result<Self, String> {
        validate_prefix(&ids)?;
        Ok(Self {
            ids,
            next_layer: 0,
            arithmetic: None,
            math_version,
            streams: Vec::new(),
            outputs: BTreeMap::new(),
        })
    }
    pub fn next_layer(&self) -> usize {
        self.next_layer
    }
    pub fn tokens(&self) -> &[i64] {
        &self.ids
    }

    /// Contiguous [tokens, 4, 3072] streams. BF16 values are widened exactly.
    pub fn streams(&self) -> &[f32] {
        &self.streams
    }

    pub fn arithmetic(&self) -> Option<Arithmetic> {
        self.arithmetic
    }
    pub fn math_version(&self) -> MathVersion {
        self.math_version
    }

    pub fn math_contract(&self) -> &'static str {
        self.math_version.contract()
    }

    pub fn capture_policy(path: &Path) -> Result<(Arithmetic, MathVersion), String> {
        let file = MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let view =
            CaptureView::parse(file.bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((view.arithmetic, view.math_version))
    }

    /// Read only the selected layer's four-stream tensor, including from a
    /// long-context capture. A trace may omit intermediate layer boundaries.
    pub fn captured_streams(path: &Path, next_layer: usize) -> Result<Option<Vec<f32>>, String> {
        let read = || {
            let file = MappedFile::open(path).map_err(|e| e.to_string())?;
            let view = CaptureView::parse(file.bytes())?;
            view.streams(
                next_layer,
                view.next_layer()?,
                view.token_count(CHECKPOINT_CONTEXT)?,
            )
        };
        read().map_err(|e| format!("{}: {e}", path.display()))
    }
    /// BF16 activations are widened exactly. Shape includes the original batch dimension.
    pub fn output_f32(&self, name: &str) -> Option<(&[usize], &[f32])> {
        if let Some(Array::F32(shape, data)) = self.outputs.get(name) {
            Some((shape, data))
        } else {
            None
        }
    }
    pub fn output_i64(&self, name: &str) -> Option<(&[usize], &[i64])> {
        if let Some(Array::I64(shape, data)) = self.outputs.get(name) {
            Some((shape, data))
        } else {
            None
        }
    }

    pub fn restore(path: &Path) -> Result<Self, String> {
        Self::open(path, None, CHECKPOINT_CONTEXT)
    }

    /// Resume an eager target range. Check the short-prefix limit before loading activations.
    pub fn restore_at(path: &Path, start: Option<usize>) -> Result<Self, String> {
        Self::open(path, start, MAX_PREFIX)
    }

    fn open(path: &Path, start: Option<usize>, limit: usize) -> Result<Self, String> {
        let file = MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::read(file.bytes(), start, limit).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn read(bytes: &[u8], start: Option<usize>, limit: usize) -> Result<Self, String> {
        Self::read_view(CaptureView::parse(bytes)?, start, limit)
    }
    fn read_view(
        view: CaptureView<'_>,
        start: Option<usize>,
        limit: usize,
    ) -> Result<Self, String> {
        let header = &view.header;
        let next = view.next_layer()?;
        let n = view.token_count(limit)?;
        let ids = view
            .tensor("tokens", "I64", &[1, n], 8)?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        validate_text(&ids)?;
        let layer = start.unwrap_or(next);
        let streams = view
            .streams(layer, next, n)?
            .ok_or("requested stream boundary is absent from capture")?;
        let mut outputs = BTreeMap::new();
        for i in [25, 29, 33, 37, 41].into_iter().filter(|&i| i < layer) {
            let prefix = format!("history.{i}");
            for (s, width) in [("latent", 512), ("rope", 64)] {
                let key = format!("{prefix}.{s}");
                if !header[&key].is_null() {
                    let shape = vec![1, 1, n, width];
                    let values = view.floats(&key, &shape, true)?;
                    outputs.insert(key, Array::F32(shape, values));
                }
            }
            let key = format!("{prefix}.selected");
            if !header[&key].is_null() {
                let count = header[&key]["shape"]
                    .get(0)
                    .and_then(Value::as_u64)
                    .filter(|&k| k <= n.min(2048) as u64)
                    .ok_or("invalid selected position count")? as usize;
                let data = view
                    .tensor(&key, "I64", &[count], 8)?
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                outputs.insert(key, Array::I64(vec![count], data));
            }
        }
        if layer == LAYERS {
            for (key, rows, width) in [
                ("target.hidden", n, HIDDEN),
                ("target.logits", n, super::VOCAB),
                ("target.terminal_logits", 1, super::VOCAB),
            ] {
                if !header[key].is_null() {
                    let shape = vec![1, rows, width];
                    let values = view.floats(key, &shape, key == "target.hidden")?;
                    outputs.insert(key.to_owned(), Array::F32(shape, values));
                }
            }
        }
        Ok(Self {
            ids,
            arithmetic: Some(view.arithmetic),
            math_version: view.math_version,
            next_layer: layer,
            streams,
            outputs,
        })
    }

    pub fn save(mut self, path: &Path, backend: Backend) -> Result<(), String> {
        let n = self.ids.len();
        if self.streams.len() != n * STREAM_WIDTH {
            return Err("incomplete Hy4 stream boundary".into());
        }
        let arithmetic = self.arithmetic.ok_or("missing Hy4 arithmetic policy")?;
        if arithmetic != backend.arithmetic() {
            return Err("cannot relabel capture arithmetic".into());
        }
        self.outputs
            .insert("tokens".into(), Array::I64(vec![1, n], self.ids));
        self.outputs.insert(
            "streams".into(),
            Array::F32(vec![1, n, STREAMS, HIDDEN], self.streams),
        );
        let mut header = Map::new();
        header.insert(
            "__metadata__".into(),
            json!({
                "format":"hy4-native-v2", "snapshot":SNAPSHOT, "checkpoint_revision":REVISION,
                "transformers_revision":TRANSFORMERS_REVISION, "angelspec_revision":ANGELSPEC_REVISION,
                "math_version":self.math_version.tag(), "math_contract":self.math_version.contract(),
                "checkpoint_metadata_revision":REVISION,
                "arithmetic":arithmetic.name(), "backend":backend.name(), "next_layer":self.next_layer.to_string()
            }),
        );
        if self.outputs.contains_key("target.terminal_logits") {
            header["__metadata__"]["terminal_vocabulary_projection"] =
                json!("last-normalized-hidden-q1");
        }
        let mut start = 0;
        for (name, array) in &self.outputs {
            let (dtype, shape, bytes) = match array {
                Array::F32(shape, v) if is_activation(name) && arithmetic == Arithmetic::Bf16 => {
                    ("BF16", shape, v.len() * 2)
                }
                Array::F32(shape, v) => ("F32", shape, v.len() * 4),
                Array::I64(shape, v) => ("I64", shape, v.len() * 8),
            };
            header.insert(
                name.clone(),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,start+bytes]}),
            );
            start += bytes;
        }
        let mut header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let temp = parent.join(format!(
            ".hy4-forward-{}-{}.tmp",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| e.to_string())?;
        let written = (|| -> std::io::Result<()> {
            let mut out = BufWriter::new(file);
            out.write_all(&(header.len() as u64).to_le_bytes())?;
            out.write_all(&header)?;
            for (name, array) in &self.outputs {
                match array {
                    Array::F32(_, v) if is_activation(name) && arithmetic == Arithmetic::Bf16 => {
                        for x in v {
                            out.write_all(&f32_to_bf16(*x).to_le_bytes())?;
                        }
                    }
                    Array::F32(_, v) => {
                        for x in v {
                            out.write_all(&x.to_le_bytes())?
                        }
                    }
                    Array::I64(_, v) => {
                        for x in v {
                            out.write_all(&x.to_le_bytes())?
                        }
                    }
                }
            }
            out.flush()?;
            drop(out);
            fs::rename(&temp, path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written.map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn is_activation(key: &str) -> bool {
    key == "streams"
        || key.ends_with(".streams")
        || key == "target.hidden"
        || key == "dfly.hidden"
        || key == "dfly.corrected"
        || (key.starts_with("dfly.layer.") && key.ends_with(".hidden"))
        || key.ends_with(".last_input")
        || key.ends_with(".last_output")
        || key.ends_with(".latent")
        || key.ends_with(".rope")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_policy_is_bound_to_both_tags_and_source_pins() {
        let mut meta = json!({
            "format":"hy4-reference-v2", "arithmetic":"bf16", "snapshot":SNAPSHOT,
            "checkpoint_revision":REVISION, "checkpoint_metadata_revision":REVISION,
            "transformers_revision":TRANSFORMERS_REVISION, "angelspec_revision":ANGELSPEC_REVISION
        });
        let parse = |meta: &Value| {
            let header = serde_json::to_vec(&json!({"__metadata__":meta})).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            CaptureView::parse(&bytes).map(|view| (view.arithmetic, view.math_version))
        };
        assert_eq!(
            parse(&meta).unwrap(),
            (Arithmetic::Bf16, MathVersion::HfEager)
        );
        meta["math_contract"] = json!("production");
        meta["math_version"] = json!("hy4-serving-v1");
        assert_eq!(
            parse(&meta).unwrap(),
            (Arithmetic::Bf16, MathVersion::Production)
        );
        meta["math_contract"] = json!("hf-eager");
        assert!(parse(&meta).is_err());
        meta["math_version"] = json!("future");
        assert!(parse(&meta).is_err());
        meta["math_version"] = json!("hy4-hf-eager-v1");
        meta["arithmetic"] = json!("fp32");
        assert!(parse(&meta).is_err());
        meta["format"] = json!("hy4-reference-v1");
        assert_eq!(
            parse(&meta).unwrap(),
            (Arithmetic::Fp32, MathVersion::HfEager)
        );
        meta.as_object_mut()
            .unwrap()
            .remove("transformers_revision");
        assert!(parse(&meta).is_err());
    }
}

fn ordered_bf16(value: f32) -> i32 {
    let bits = crate::executor::e1::f32_to_bf16(value);
    let magnitude = i32::from(bits & 0x7fff);
    if bits >> 15 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn fp_metrics(got: &[f32], expected: impl Iterator<Item = f32>) -> Result<(Value, bool), String> {
    let mut failures = 0;
    let mut worst_ulp = 0;
    let mut worst_index = 0;
    let mut max_abs = 0f32;
    let mut ss = 0f64;
    for (i, (&a, b)) in got.iter().zip(expected).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(format!("non-finite parity input at {i}"));
        }
        let steps = ordered_bf16(a).abs_diff(ordered_bf16(b));
        if steps > worst_ulp {
            worst_ulp = steps;
            worst_index = i;
        }
        failures += usize::from(steps > 1);
        let diff = (a - b).abs();
        max_abs = max_abs.max(diff);
        ss += f64::from(diff) * f64::from(diff);
    }
    Ok((
        json!({"elements":got.len(),"over_1_bf16_ulp":failures,"max_bf16_ulp":worst_ulp,
        "worst_flat_index":worst_index,"max_abs":max_abs,"rms":(ss/got.len() as f64).sqrt()}),
        failures == 0,
    ))
}

impl Boundary {
    /// Compare an isolated or chained range against the same prefix in an oracle capture.
    /// PyTorch's topk(sorted=False) may permute the experts; compare (id, weight) pairs.
    pub fn compare(&self, path: &Path) -> Result<(Value, bool), String> {
        let mapped = MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (mut report, pass) = self.compare_view(CaptureView::parse(mapped.bytes())?)?;
        report["capture_trust"] = json!("unanchored-diagnostic");
        Ok((report, pass))
    }

    fn compare_view(&self, reference: CaptureView<'_>) -> Result<(Value, bool), String> {
        if reference.math_version != self.math_version {
            return Err(format!(
                "Hy4 math_version mismatch: native {}, oracle {}",
                self.math_version.tag(),
                reference.math_version.tag()
            ));
        }
        if Some(reference.arithmetic) != self.arithmetic {
            return Err(format!(
                "Hy4 arithmetic mismatch: native {:?}, oracle {:?}",
                self.arithmetic, reference.arithmetic
            ));
        }

        let n = self.ids.len();
        let ids = reference.tensor("tokens", "I64", &[1, n], 8)?;
        if !self.ids.iter().copied().eq(ids
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap())))
        {
            return Err("reference token ids differ".into());
        }
        let next = reference.header["__metadata__"]["next_layer"]
            .as_str()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or("invalid reference layer boundary")?;
        if self.next_layer == 0 && next != 0 {
            return Err("reference does not contain its embedding boundary".into());
        }
        if next < self.next_layer {
            return Err("reference ends before the requested range".into());
        }
        let mut results = Map::new();
        let mut passed = true;
        let mut compare =
            |key: &str, name: &str, shape: &[usize], v: &[f32]| -> Result<(), String> {
                let values = reference.floats(name, shape, is_activation(key))?;
                let (metrics, pass) = fp_metrics(v, values.into_iter())?;
                passed &= pass;
                results.insert(key.into(), metrics);
                Ok(())
            };
        let boundary_name = if self.next_layer == next {
            "streams".into()
        } else {
            format!("layer.{}.streams", self.next_layer - 1)
        };
        compare(
            "streams",
            &boundary_name,
            &[1, n, STREAMS, HIDDEN],
            &self.streams,
        )?;
        let terminal = self.output_f32("target.terminal_logits").map(|(_, v)| v);
        let scheduled_terminal = terminal.filter(|_| {
            reference.header["__metadata__"]["schedule_terminal_head"] == "q1-last-row"
        });
        for (name, arr) in &self.outputs {
            if let Array::F32(shape, v) = arr
                && !name.ends_with(".expert_weights")
            {
                if name == "target.terminal_logits" && reference.header[name].is_null() {
                    // A whole-query oracle has no independent one-row vocabulary projection.
                    continue;
                }
                if name == "target.logits"
                    && let Some(last_row) = scheduled_terminal
                {
                    // The scheduled envelope stores the actual Q1 vocabulary read in its
                    // final row, leaving all preceding query rows in their original shape.
                    let mut held = v.clone();
                    let last = held
                        .chunks_exact_mut(super::VOCAB)
                        .next_back()
                        .ok_or("missing Hy4 query logits")?;
                    if last_row.len() != last.len() {
                        return Err("invalid terminal Hy4 logits shape".into());
                    }
                    last.copy_from_slice(last_row);
                    compare(name, name, shape, &held)?;
                } else {
                    compare(name, name, shape, v)?;
                }
            }
        }
        for (name, arr) in &self.outputs {
            let Array::I64(shape, v) = arr else { continue };
            let raw = reference.tensor(name, "I64", shape, 8)?;
            let ids: Vec<_> = raw
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            if let Some(prefix) = name.strip_suffix(".expert_ids") {
                let key = format!("{prefix}.expert_weights");
                let Some(Array::F32(_, weights)) = self.outputs.get(&key) else {
                    return Err("missing routed weights".into());
                };
                let ref_raw = reference.tensor(&key, "F32", shape, 4)?;
                let mut differing_sets = 0;
                let mut our_weights = Vec::new();
                let mut ref_weights = Vec::new();
                for (r, (actual, want)) in v
                    .chunks_exact(shape[1])
                    .zip(ids.chunks_exact(shape[1]))
                    .enumerate()
                {
                    if actual.iter().any(|e| !want.contains(e)) {
                        differing_sets += 1;
                        continue;
                    }
                    for (i, id) in actual.iter().enumerate() {
                        let j = r * shape[1] + want.iter().position(|x| x == id).unwrap();
                        our_weights.push(weights[r * shape[1] + i]);
                        ref_weights.push(f32::from_le_bytes(
                            ref_raw[j * 4..j * 4 + 4].try_into().unwrap(),
                        ));
                    }
                }
                passed &= differing_sets == 0;
                results.insert(
                    name.clone(),
                    json!({"rows":n,"different_sets":differing_sets}),
                );
                if !our_weights.is_empty() {
                    let (metrics, p) = fp_metrics(&our_weights, ref_weights.into_iter())?;
                    results.insert(key, metrics);
                    passed &= p;
                }
            } else {
                let same = *v == ids;
                passed &= same;
                results.insert(name.clone(), json!({"exact":same}));
            }
        }
        Ok((
            json!({"passed":passed,"arithmetic":reference.arithmetic.name(),"math_version":self.math_version.tag(),"max_allowed_bf16_ulp":1,"tensors":results,
                "terminal_logits":if scheduled_terminal.is_some() {"compared-to-scheduled-last-row"} else if terminal.is_some() && reference.header["target.terminal_logits"].is_null() {"supplemental-without-reference"} else if terminal.is_some() {"compared"} else {"not-recorded"}}),
            passed,
        ))
    }
}
