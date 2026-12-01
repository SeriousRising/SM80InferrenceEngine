//! CPU-side reader for checkpoint-native Hy4 text and DFly2 reference weights.

use super::{
    DType, DeviceTensorDescriptor, ExecutionPackage, ExecutionShape, Layout, Manifest,
    PackageError, Sha256, TensorProvenance, TensorWithHost, ValidatedPackage, sha256,
};
use crate::host_tensors::{HostTensorError, HostTensors};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::{Arc, LazyLock};

// Each group digest covers the sorted source names, placement, physical dtype/shape, encoding,
// shard, absolute offset and length from the pinned safetensors headers. It excludes payload
// digests. The independent manifest digest binds those to the bytes verified by the exporter.
static PINS: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("hy4_pins.json")).expect("built-in Hy4 checkpoint pins")
});

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    Rank0,
    Rank1,
    Dfly2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Head {
    Native,
    NativeWithW8Head,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shape {
    pub part: Part,
    pub first_layer: u32,
    pub last_layer: u32,
    pub head: Head,
}

fn invalid(message: impl Into<String>) -> PackageError {
    PackageError::InvalidExecutionShape(message.into())
}

impl Shape {
    pub(super) fn parse(part: &str, span: &str, head: &str) -> Result<Self, PackageError> {
        let bounds = span
            .split_once('-')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)));
        let (first_layer, last_layer) = bounds.ok_or_else(|| invalid("invalid Hy4 layer span"))?;
        let part = match part {
            "rank0" if first_layer == 0 && last_layer < 41 => Part::Rank0,
            "rank1" if (1..=41).contains(&first_layer) && last_layer == 41 => Part::Rank1,
            "dfly2" if (first_layer, last_layer) == (0, 4) => Part::Dfly2,
            _ => return Err(invalid("invalid Hy4 package part or layer span")),
        };
        let head = match head {
            "native" => Head::Native,
            "native+w8-head" if part == Part::Rank1 => Head::NativeWithW8Head,
            _ => return Err(invalid("invalid Hy4 head format for package part")),
        };
        Ok(Self {
            part,
            first_layer,
            last_layer,
            head,
        })
    }

    fn source_groups(self) -> BTreeSet<String> {
        let shared = match self.part {
            Part::Rank0 => "embedding",
            Part::Rank1 => "head",
            Part::Dfly2 => return BTreeSet::from(["dfly2".to_owned()]),
        };
        let mut groups = BTreeSet::from([shared.to_owned()]);
        groups.extend((self.first_layer..=self.last_layer).map(|i| format!("layer.{i}")));
        groups
    }
}

/// Checkpoint-native encodings and the two optional derived W8 head tensors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Encoding {
    Native,
    Fp8Block128,
    Fp8Block128Scale,
    Fp8Row,
    Fp8RowScale,
    Nvfp4E2m1,
    Nvfp4Block16Scale,
    Nvfp4GlobalScale,
    W8Head,
    W8HeadScale,
}

impl Encoding {
    pub fn from_provenance(p: &TensorProvenance) -> Result<Self, PackageError> {
        Ok(match p.transform.as_str() {
            "native" => Self::Native,
            "fp8-block128" => Self::Fp8Block128,
            "fp8-block128-scale" => Self::Fp8Block128Scale,
            "fp8-row" => Self::Fp8Row,
            "fp8-row-scale" => Self::Fp8RowScale,
            "nvfp4-e2m1" => Self::Nvfp4E2m1,
            "nvfp4-block16-scale" => Self::Nvfp4Block16Scale,
            "nvfp4-global-scale" => Self::Nvfp4GlobalScale,
            "quantize-w8a16-per-row" => Self::W8Head,
            "w8a16-row-scale" => Self::W8HeadScale,
            other => return Err(invalid(format!("unknown Hy4 encoding {other}"))),
        })
    }

    fn layout(self) -> Layout {
        match self {
            Self::Nvfp4E2m1 => Layout::ModeloptNvfp4WeightV1,
            Self::Nvfp4Block16Scale => Layout::ModeloptNvfp4BlockScaleV1,
            Self::Nvfp4GlobalScale => Layout::ModeloptNvfp4GlobalScaleV1,
            Self::W8Head => Layout::W8a16Sm80V1,
            Self::W8HeadScale => Layout::W8a16Sm80ScaleV1,
            _ => Layout::RowMajor,
        }
    }
}

fn source_group(name: &str) -> Result<String, PackageError> {
    if let Some((index, _)) = name
        .strip_prefix("model.layers.")
        .and_then(|n| n.split_once('.'))
    {
        return Ok(format!("layer.{index}"));
    }
    let group = match name {
        "model.embed_tokens.weight" => "embedding",
        n if n.starts_with("model.dfly_layers.") => "dfly2",
        "model.norm.weight" | "lm_head.weight" => "head",
        n if n.starts_with("model.hc_head.") => "head",
        _ => return Err(invalid(format!("unexpected Hy4 tensor {name}"))),
    };
    Ok(group.to_owned())
}

fn pin_digest(value: &Value) -> Result<Sha256, PackageError> {
    value
        .as_str()
        .ok_or_else(|| invalid("unknown Hy4 checkpoint pin"))
        .and_then(|digest| Sha256::parse(digest, 0))
}

struct Reference<'a> {
    name: &'a str,
    placement: &'static str,
    dtype: DType,
    shape: &'a [NonZeroU64],
    layout: Layout,
    file: &'a str,
    offset: u64,
    size: u64,
}

impl Reference<'_> {
    fn schema_line(&self, provenance: &TensorProvenance) -> Result<String, PackageError> {
        if provenance.sources != [self.name]
            || Encoding::from_provenance(provenance)?.layout() != self.layout
        {
            return Err(invalid(format!(
                "wrong Hy4 layout or source for {}",
                self.name
            )));
        }
        let dtype = match self.dtype {
            DType::Fp8E4m3 => "fp8e4m3",
            DType::U8 => "u8",
            DType::I32 => "i32",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            _ => return Err(PackageError::LayoutDTypeMismatch(self.name.to_owned())),
        };
        let dimensions = if self.shape.is_empty() {
            "scalar".to_owned()
        } else {
            self.shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        Ok(format!(
            "{} {} {dtype} {dimensions} {} {} {} {}\n",
            self.name, self.placement, provenance.transform, self.file, self.offset, self.size
        ))
    }
}

pub(super) fn validate_manifest(
    m: &Manifest,
    shape: Shape,
    header_bytes: usize,
) -> Result<(), PackageError> {
    let id = format!(
        "{}@{}",
        PINS["model"].as_str().unwrap(),
        PINS["revision"].as_str().unwrap()
    );
    if m.model.model_id != id || m.model.config_sha256 != pin_digest(&PINS["config_sha256"])? {
        return Err(invalid("wrong Hy4 checkpoint revision or config digest"));
    }
    if !m.states.is_empty()
        || !m.tolerances.is_empty()
        || !m.kernels.is_empty()
        || m.model.tokenizer_revision.is_some()
        || !m.model.tokenizer_files.is_empty()
        || m.exporter_name != "export_package.py"
        || m.exporter_revision != "hy4-reference-v1"
    {
        return Err(invalid("invalid Hy4 reference package metadata"));
    }

    let provenance: HashMap<_, _> = m
        .provenance
        .iter()
        .map(|p| (p.tensor.as_str(), p))
        .collect();
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut files = BTreeSet::new();
    let mut check = |r: Reference<'_>| -> Result<(), PackageError> {
        let group = source_group(r.name)?;
        groups
            .entry(group)
            .or_default()
            .push(r.schema_line(provenance[r.name])?);
        files.insert(r.file.to_owned());
        Ok(())
    };
    for t in &m.host_tensors {
        check(Reference {
            name: &t.name,
            placement: "host",
            dtype: t.dtype,
            shape: &t.shape,
            layout: t.layout,
            file: &t.file,
            offset: t.offset,
            size: t.byte_length,
        })?;
    }
    for t in &m.device_tensors {
        let [r] = t.ranges.as_slice() else {
            return Err(invalid(format!(
                "expected one native Hy4 range for {}",
                t.name
            )));
        };
        if t.zero_tail_bytes != 0 {
            return Err(invalid(format!("unexpected zero padding on {}", t.name)));
        }
        check(Reference {
            name: &t.name,
            placement: "device",
            dtype: t.dtype,
            shape: &t.shape,
            layout: t.layout,
            file: &r.file,
            offset: r.offset,
            size: r.byte_length,
        })?;
    }
    if files
        != m.model
            .checkpoint_shards
            .iter()
            .map(|s| s.name.clone())
            .collect()
    {
        return Err(invalid(
            "Hy4 checkpoint shard list differs from referenced files",
        ));
    }
    for s in &m.model.checkpoint_shards {
        if s.sha256 != pin_digest(&PINS["shards"][&s.name]["sha256"])? {
            return Err(PackageError::HashMismatch(s.name.clone()));
        }
    }
    if !groups.keys().eq(shape.source_groups().iter()) {
        return Err(invalid("wrong or missing Hy4 tensor group for this part"));
    }
    for (name, mut lines) in groups {
        lines.sort_unstable();
        if sha256(lines.concat().as_bytes()) != pin_digest(&PINS["groups"][&name])? {
            return Err(invalid(format!(
                "Hy4 pinned tensor names, placement, shape, dtype or range differ: {name}"
            )));
        }
    }
    match shape.head {
        Head::Native if m.tensors.is_empty() && m.file_bytes == header_bytes as u64 => Ok(()),
        Head::Native => Err(invalid(
            "native Hy4 reference package must contain only the manifest",
        )),
        Head::NativeWithW8Head => {
            if m.tensors.len() != 2 {
                return Err(invalid("expected both derived W8 head tensors"));
            }
            let mut end = header_bytes as u64;
            for (name, dtype, dims, encoding) in [
                (
                    "lm_head.sm80_w8a16_q",
                    DType::I8,
                    &[120832, 3072][..],
                    Encoding::W8Head,
                ),
                (
                    "lm_head.sm80_w8a16_scale",
                    DType::F32,
                    &[120832][..],
                    Encoding::W8HeadScale,
                ),
            ] {
                let t = m
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or_else(|| invalid(format!("missing derived {name}")))?;
                let p = provenance[name];
                if t.dtype != dtype
                    || t.layout != encoding.layout()
                    || !t.shape.iter().map(|n| n.get()).eq(dims.iter().copied())
                    || p.sources != ["lm_head.weight"]
                    || Encoding::from_provenance(p)? != encoding
                    || t.offset != end.next_multiple_of(super::TENSOR_ALIGNMENT)
                {
                    return Err(invalid(format!("invalid derived Hy4 tensor {name}")));
                }
                end = t.offset + t.byte_length;
            }
            if end != m.file_bytes {
                return Err(invalid("unexpected trailing bytes in Hy4 package"));
            }
            Ok(())
        }
    }
}

fn verify_device_ranges(
    external: &HostTensors,
    tensors: &[DeviceTensorDescriptor],
) -> Result<(), HostTensorError> {
    let verified = external.preverify_device_ranges(None)?;
    for t in tensors {
        let (_, sources) = external
            .device(&t.name)
            .expect("mapped Hy4 device descriptor");
        if verified.get_for_source(&sources[0]) != Some(t.ranges[0].sha256) {
            return Err(HostTensorError::Package(PackageError::HashMismatch(
                t.name.clone(),
            )));
        }
    }
    Ok(())
}

/// Owns the checked external files alongside the manifest that describes them.
pub struct ReferencePackage<'a> {
    package: ValidatedPackage<'a>,
    external: Arc<HostTensors>,
}

impl<'a> ReferencePackage<'a> {
    /// Verify the detached manifest digest, inline weights, host mappings and *all* device
    /// ranges before returning. External checkpoint files must stay immutable while in use.
    pub fn open(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &Path,
    ) -> Result<Self, HostTensorError> {
        let parsed = ExecutionPackage::parse_with_manifest_sha256(bytes, manifest_sha256)
            .map_err(HostTensorError::Package)?;
        if !matches!(parsed.manifest().shape, ExecutionShape::Hy4Flash(_)) {
            return Err(HostTensorError::Package(invalid(
                "expected a Hy4 reference package",
            )));
        }
        let package = parsed.validate().map_err(HostTensorError::Package)?;
        let m = package.manifest();
        let external =
            HostTensors::open_with_device(&m.host_tensors, &m.device_tensors, checkpoint)?;
        verify_device_ranges(&external, &m.device_tensors)?;
        Ok(Self {
            package,
            external: Arc::new(external),
        })
    }

    pub fn manifest(&self) -> &Manifest {
        self.package.manifest()
    }

    /// Share the verified, read-only mappings with host embedding and Engram consumers.
    pub fn host_tensors(&self) -> &Arc<HostTensors> {
        &self.external
    }

    pub fn tensor(&self, name: &str) -> Result<Option<TensorWithHost<'_>>, HostTensorError> {
        self.package
            .read_tensor_with_host(name, Some(&self.external))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::DeviceRangeDescriptor;

    #[test]
    fn preverification_compares_the_disk_digest_with_each_expected_range_digest() {
        let dir =
            std::env::temp_dir().join(format!("sm80-hy4-check-ranges-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("one.safetensors");
        std::fs::write(&path, b"prefixpayloadsuffix").unwrap();
        let tensor = DeviceTensorDescriptor {
            name: "sample".to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(7).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: "one.safetensors".to_owned(),
                offset: 6,
                byte_length: 7,
                sha256: sha256(b"payload"),
            }],
        };
        let tensors = [tensor];
        let verify = || {
            let external = HostTensors::open_with_device(&[], &tensors, &dir)?;
            verify_device_ranges(&external, &tensors)
        };
        verify().unwrap();
        std::fs::write(&path, b"prefixpayloAdsuffix").unwrap();
        assert!(
            matches!(verify(), Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "sample")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
