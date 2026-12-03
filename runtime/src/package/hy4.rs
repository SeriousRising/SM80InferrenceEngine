//! CPU-side reader for checkpoint-native Hy4 text and DFly2 reference weights.

use super::{
    DType, DeviceTensorDescriptor, ExecutionPackage, ExecutionShape, Layout, Manifest,
    PackageError, Sha256, StructurallyValidatedPackage, TensorProvenance, TensorWithHost,
    ValidatedPackage, sha256,
};
use crate::host_tensors::{HostTensorError, HostTensors};
use crate::hy4_startup as startup;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::os::unix::fs::FileExt;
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

    pub(crate) fn matches_target_rank(self, rank: usize, span: std::ops::Range<usize>) -> bool {
        Some(&self.part) == [Part::Rank0, Part::Rank1].get(rank)
            && self.first_layer as usize == span.start
            && self.last_layer as usize + 1 == span.end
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
    include: impl Fn(&DeviceTensorDescriptor) -> bool,
) -> Result<(), HostTensorError> {
    let verified = external.preverify_selected_device_ranges(&include)?;
    for t in tensors.iter().filter(|t| include(t)) {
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

fn routed_plane(tensor: &DeviceTensorDescriptor) -> bool {
    let suffix = tensor
        .name
        .split_once(".mlp.experts.")
        .map(|(_, suffix)| suffix);
    let Some((projection, plane)) = suffix.and_then(|suffix| suffix.split_once('.')) else {
        return false;
    };
    matches!(projection, "gate_proj" | "up_proj" | "down_proj")
        && matches!(
            (plane, tensor.layout),
            ("weight", Layout::ModeloptNvfp4WeightV1)
                | ("weight_scale", Layout::ModeloptNvfp4BlockScaleV1)
        )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoutedUpload {
    Serial,
    Parallel,
    OffsetReaders,
}

impl RoutedUpload {
    pub(crate) fn parallel(self) -> bool {
        self != Self::Serial
    }
}

enum PackageBacking<'a> {
    Validated(ValidatedPackage<'a>),
    /// Detached manifest SHA-256 and all Hy4 pin/layout checks are verified; any
    /// optional inline `.qep` payload (such as the 371.2 MB W8 head in `rank1.ref.qep`
    /// that `ResidentTarget` does not consume) is SHA-256 verified on demand if read.
    Structural(StructurallyValidatedPackage<'a>),
}

impl<'a> PackageBacking<'a> {
    fn manifest(&self) -> &Manifest {
        match self {
            Self::Validated(pkg) => pkg.manifest(),
            Self::Structural(pkg) => pkg.manifest(),
        }
    }

    fn read_tensor_with_host<'b>(
        &'b self,
        name: &str,
        external: &'b HostTensors,
    ) -> Result<Option<TensorWithHost<'b>>, HostTensorError> {
        match self {
            Self::Validated(pkg) => pkg.read_tensor_with_host(name, Some(external)),
            Self::Structural(pkg) => {
                // On-demand FIPS 180-4 SHA-256 verification for any inline tensor read.
                if let Some(inline) = pkg
                    .verified_tensor_with_host(name, None)
                    .map_err(HostTensorError::Package)?
                {
                    return Ok(Some(inline));
                }
                let manifest = pkg.manifest();
                if let Some((descriptor, bytes)) = external.get(name) {
                    if !manifest.host_tensors.contains(descriptor) {
                        return Err(HostTensorError::Package(PackageError::InvalidShape(
                            name.to_owned(),
                        )));
                    }
                    return Ok(Some((
                        descriptor.dtype,
                        descriptor.shape.as_slice(),
                        descriptor.layout,
                        Cow::Borrowed(bytes),
                    )));
                }
                let Some((descriptor, ranges)) = external.device(name) else {
                    return Ok(None);
                };
                if !manifest.device_tensors.contains(descriptor) {
                    return Err(HostTensorError::Package(PackageError::InvalidShape(
                        name.to_owned(),
                    )));
                }
                let mut bytes = Vec::with_capacity(
                    ranges.iter().map(|range| range.byte_length).sum::<usize>()
                        + descriptor.zero_tail_bytes as usize,
                );
                for (range, expected) in ranges.into_iter().zip(&descriptor.ranges) {
                    let start = bytes.len();
                    bytes.resize(start + range.byte_length, 0);
                    range
                        .file
                        .read_exact_at(&mut bytes[start..], range.offset)
                        .map_err(|source| HostTensorError::Io {
                            path: range.path.to_owned(),
                            source,
                        })?;
                    if sha256(&bytes[start..]) != expected.sha256 {
                        return Err(HostTensorError::Package(PackageError::HashMismatch(
                            name.to_owned(),
                        )));
                    }
                }
                bytes.resize(bytes.len() + descriptor.zero_tail_bytes as usize, 0);
                Ok(Some((
                    descriptor.dtype,
                    descriptor.shape.as_slice(),
                    descriptor.layout,
                    Cow::Owned(bytes),
                )))
            }
        }
    }
}

/// Owns the checked external files alongside the manifest that describes them.
pub struct ReferencePackage<'a> {
    package: PackageBacking<'a>,
    external: Arc<HostTensors>,
    routed_upload: RoutedUpload,
}

pub(crate) struct HostVerifiedPackage<'a, 'p> {
    source: ReferencePackage<'a>,
    checkpoint: &'p Path,
}

impl<'a> HostVerifiedPackage<'a, '_> {
    pub(crate) fn verify_device_ranges(self) -> Result<ReferencePackage<'a>, HostTensorError> {
        let tensors = &self.source.manifest().device_tensors;
        let include = |t: &DeviceTensorDescriptor| {
            !self.source.routed_upload.parallel() || !routed_plane(t)
        };
        startup::timed("device_preverify_read_sha", || {
            verify_device_ranges(&self.source.external, tensors, include)
        })?;
        if startup::enabled() {
            // The preverification worker pool reads each distinct extent once.
            let mut seen = BTreeSet::new();
            for r in tensors.iter().filter(|t| include(t)).flat_map(|t| &t.ranges) {
                if seen.insert((&r.file, r.offset, r.byte_length)) {
                    startup::verified(
                        "device_preverify_pread_sha",
                        &self.checkpoint.join(&r.file),
                        r.byte_length,
                    );
                }
            }
        }
        Ok(self.source)
    }

    /// Defers non-routed device range SHA-256 verification to the resident GPU upload
    /// pass when `routed_upload.parallel()` is enabled, eliminating the redundant
    /// `9.05 GB` upfront preverify double-read whose `VerifiedDeviceRanges` was discarded.
    ///
    /// Every consumed device tensor remains 100% FIPS 180-4 SHA-256 verified during upload:
    /// - `Weights::load` (`device.rs:115-134, 291-306`) verifies every non-routed device tensor.
    /// - `MoeLoader::native` / `checked_bytes` (`moe.rs:564-590, 888-931`) verifies every
    ///   routed-layer native tensor and global scale via `ReferencePackage::tensor`.
    /// - `RoutedReader::produce` / `MoeLoader::packed` (`moe.rs:519-538, 754-761`) verifies
    ///   every routed weight/scale plane.
    ///
    /// Non-parallel callers (`RoutedUpload::Serial`) retain eager upfront verification.
    pub(crate) fn defer_device_verify_to_upload(
        self,
    ) -> Result<ReferencePackage<'a>, HostTensorError> {
        if !self.source.routed_upload.parallel() {
            return self.verify_device_ranges();
        }
        Ok(self.source)
    }
}

impl<'a> ReferencePackage<'a> {
    pub(crate) fn validate_package(
        bytes: &'a [u8],
        manifest_sha256: &str,
    ) -> Result<ValidatedPackage<'a>, HostTensorError> {
        let _time = startup::span("qep_manifest_and_inline_sha");
        let parsed = ExecutionPackage::parse_with_manifest_sha256(bytes, manifest_sha256)
            .map_err(HostTensorError::Package)?;
        if !matches!(parsed.manifest().shape, ExecutionShape::Hy4Flash(_)) {
            return Err(HostTensorError::Package(invalid(
                "expected a Hy4 reference package",
            )));
        }
        let header_bytes = parsed.header_bytes;
        let package = parsed.validate().map_err(HostTensorError::Package)?;
        if startup::enabled() {
            let source = Path::new(manifest_sha256);
            startup::verified("qep_manifest_mmap_sha", source, header_bytes as u64);
            for tensor in &package.manifest().tensors {
                startup::verified("qep_inline_mmap_sha", source, tensor.byte_length);
            }
        }
        Ok(package)
    }

    /// Authenticates the detached manifest SHA-256 and all Hy4 structural/pin invariants
    /// without hashing optional inline `.qep` tensors (e.g. `rank1.ref.qep`'s 371.2 MB
    /// derived W8 head) unless a consumer reads them via `verified_tensor_with_host` or
    /// `ReferencePackage::tensor`.
    pub(crate) fn validate_manifest_only(
        bytes: &'a [u8],
        manifest_sha256: &str,
    ) -> Result<StructurallyValidatedPackage<'a>, HostTensorError> {
        let _time = startup::span("qep_manifest_sha");
        let parsed = ExecutionPackage::parse_with_manifest_sha256(bytes, manifest_sha256)
            .map_err(HostTensorError::Package)?;
        if !matches!(parsed.manifest().shape, ExecutionShape::Hy4Flash(_)) {
            return Err(HostTensorError::Package(invalid(
                "expected a Hy4 reference package",
            )));
        }
        let header_bytes = parsed.header_bytes;
        let package = parsed
            .validate_structure_only()
            .map_err(HostTensorError::Package)?;
        if startup::enabled() {
            let source = Path::new(manifest_sha256);
            startup::verified("qep_manifest_mmap_sha", source, header_bytes as u64);
        }
        Ok(package)
    }

    /// Verify the detached manifest digest, inline weights, host mappings and *all* device
    /// ranges before returning. External checkpoint files must stay immutable while in use.
    pub fn open(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &Path,
    ) -> Result<Self, HostTensorError> {
        Self::open_for_routed_upload(bytes, manifest_sha256, checkpoint, RoutedUpload::Serial)
    }

    /// The resident loader must authenticate every deferred routed plane in the bytes
    /// it uploads, and check the opened files' identities before publishing readiness.
    pub(crate) fn open_for_routed_upload(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &Path,
        routed_upload: RoutedUpload,
    ) -> Result<Self, HostTensorError> {
        Self::verify_host(bytes, manifest_sha256, checkpoint, routed_upload, false)?
            .verify_device_ranges()
    }

    pub(crate) fn verify_host<'p>(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &'p Path,
        routed_upload: RoutedUpload,
        track_startup: bool,
    ) -> Result<HostVerifiedPackage<'a, 'p>, HostTensorError> {
        let package = Self::validate_package(bytes, manifest_sha256)?;
        let m = package.manifest();
        if routed_upload.parallel()
            && matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == Part::Dfly2)
        {
            return Err(HostTensorError::Package(invalid(
                "expected a Hy4 target rank",
            )));
        }
        let external = startup::timed("host_map_open_verify", || {
            if routed_upload.parallel() || track_startup {
                HostTensors::open_with_startup_identities(
                    &m.host_tensors,
                    &m.device_tensors,
                    checkpoint,
                )
            } else {
                HostTensors::open_with_device(&m.host_tensors, &m.device_tensors, checkpoint)
            }
        })?;
        if startup::enabled() {
            for t in &m.host_tensors {
                startup::verified("host_mmap_sha", &checkpoint.join(&t.file), t.byte_length);
            }
        }
        Ok(HostVerifiedPackage {
            source: Self {
                package: PackageBacking::Validated(package),
                external: Arc::new(external),
                routed_upload,
            },
            checkpoint,
        })
    }

    /// Opens host mappings and device file descriptors immediately, deferring host-tensor
    /// SHA-256 verification into [`crate::host_tensors::DeferredHostHash`] so callers can
    /// overlap host hashing with GPU weight uploads before returning ready.
    ///
    /// Uses [`Self::validate_manifest_only`] so `rank1.ref.qep`'s optional 371.2 MB inline
    /// W8 head (unused by `ResidentTarget`) is not redundantly hashed on Rank 1 open; any
    /// inline tensor read via [`Self::tensor`] is still SHA-256 verified on demand.
    pub(crate) fn open_deferred_host<'p>(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &'p Path,
        routed_upload: RoutedUpload,
    ) -> Result<(HostVerifiedPackage<'a, 'p>, Option<crate::host_tensors::DeferredHostHash>), HostTensorError>
    {
        let package = Self::validate_manifest_only(bytes, manifest_sha256)?;
        let m = package.manifest();
        if routed_upload.parallel()
            && matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == Part::Dfly2)
        {
            return Err(HostTensorError::Package(invalid(
                "expected a Hy4 target rank",
            )));
        }
        let (external, deferred) = startup::timed("host_map_open_deferred", || {
            HostTensors::open_deferred_all_with_startup_identities(
                &m.host_tensors,
                &m.device_tensors,
                checkpoint,
            )
        })?;
        if startup::enabled() {
            for t in &m.host_tensors {
                startup::verified("host_mmap_sha", &checkpoint.join(&t.file), t.byte_length);
            }
        }
        Ok((
            HostVerifiedPackage {
                source: Self {
                    package: PackageBacking::Structural(package),
                    external,
                    routed_upload,
                },
                checkpoint,
            },
            deferred,
        ))
    }

    /// Diagnostic replay of complete target layers. Validate the original detached package,
    /// then open and hash only the external ranges of those layers. The manifest remains the
    /// original authenticated manifest. Shared embedding/head and unselected layers are absent
    /// from the external tensor map.
    #[cfg(test)]
    pub(crate) fn open_for_layers(
        bytes: &'a [u8],
        manifest_sha256: &str,
        checkpoint: &Path,
        layers: &[usize],
    ) -> Result<Self, HostTensorError> {
        let package = Self::validate_package(bytes, manifest_sha256)?;
        let m = package.manifest();
        let ExecutionShape::Hy4Flash(shape) = &m.shape else {
            unreachable!("validated Hy4 package");
        };
        let span = shape.first_layer as usize..=shape.last_layer as usize;
        // Both target package forms carry the same native layer tensors. Validation
        // above also authenticates the optional inline W8 head when it is present.
        if shape.part == Part::Dfly2
            || layers.is_empty()
            || !layers.iter().all(|layer| span.contains(layer))
        {
            return Err(HostTensorError::Package(invalid(
                "expected native target layers inside the authenticated package span",
            )));
        }
        let prefixes: Vec<_> = layers
            .iter()
            .map(|layer| format!("model.layers.{layer}."))
            .collect();
        let include = |name: &str| prefixes.iter().any(|prefix| name.starts_with(prefix));
        let host: Vec<_> = m
            .host_tensors
            .iter()
            .filter(|t| include(&t.name))
            .cloned()
            .collect();
        let device: Vec<_> = m
            .device_tensors
            .iter()
            .filter(|t| include(&t.name))
            .cloned()
            .collect();
        let external = HostTensors::open_with_device(&host, &device, checkpoint)?;
        verify_device_ranges(&external, &device, |_| true)?;
        Ok(Self {
            package: PackageBacking::Validated(package),
            external: Arc::new(external),
            routed_upload: RoutedUpload::Serial,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        self.package.manifest()
    }

    pub(crate) fn routed_upload(&self) -> RoutedUpload {
        self.routed_upload
    }

    /// Share the verified, read-only mappings with host embedding and Engram consumers.
    pub fn host_tensors(&self) -> &Arc<HostTensors> {
        &self.external
    }

    pub fn tensor(&self, name: &str) -> Result<Option<TensorWithHost<'_>>, HostTensorError> {
        self.package.read_tensor_with_host(name, &self.external)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::DeviceRangeDescriptor;

    #[test]
    #[ignore = "requires an authenticated native PP0 package including trained layers 4 and 8"]
    fn opens_only_the_selected_ranges_of_the_trained_pp0() -> Result<(), Box<dyn std::error::Error>>
    {
        let bytes = std::fs::read(std::env::var("HY4_MOE_PACKAGE")?)?;
        let digest = std::env::var("HY4_MOE_MANIFEST_SHA256")?;
        let root = std::path::PathBuf::from(std::env::var("HY4_MOE_CHECKPOINT")?);
        assert!(ReferencePackage::open_for_layers(&bytes, &"0".repeat(64), &root, &[4]).is_err());
        for layers in [&[][..], &[42][..]] {
            assert!(ReferencePackage::open_for_layers(&bytes, &digest, &root, layers).is_err());
        }
        let source = ReferencePackage::open_for_layers(&bytes, &digest, &root, &[4, 8])?;
        let selected =
            |name: &str| name.starts_with("model.layers.4.") || name.starts_with("model.layers.8.");
        let mut count = 0usize;
        let mut bytes = 0u64;
        for t in &source.manifest().device_tensors {
            let present = source.host_tensors().device(&t.name).is_some();
            assert_eq!(present, selected(&t.name), "{}", t.name);
            if present {
                count += 1;
                bytes += t.ranges.iter().map(|r| r.byte_length).sum::<u64>();
            }
        }
        for t in &source.manifest().host_tensors {
            assert_eq!(
                source.host_tensors().get(&t.name).is_some(),
                selected(&t.name),
                "{}",
                t.name
            );
        }
        for layer in [4, 8] {
            let gate = format!("model.layers.{layer}.mlp.gate.weight");
            assert!(source.host_tensors().device(&gate).is_some());
        }
        println!(
            "verified {count} selected device tensor ranges ({bytes} bytes) in PP0 manifest {digest}"
        );
        Ok(())
    }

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
            verify_device_ranges(&external, &tensors, |_| true)
        };
        verify().unwrap();
        std::fs::write(&path, b"prefixpayloAdsuffix").unwrap();
        assert!(
            matches!(verify(), Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "sample")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn build_structural_test_package(
        inline_bytes: &[u8],
        inline_override_hash: Option<Sha256>,
        device_file: &str,
        device_offset: u64,
        device_bytes: &[u8],
    ) -> (Vec<u8>, String) {
        use crate::execution_package::{FORMAT_VERSION, TENSOR_ALIGNMENT};
        let zero = Sha256::from_bytes([0u8; 32]).hex();
        let data_offset = 4096usize;
        let align = TENSOR_ALIGNMENT as usize;
        let total_bytes = data_offset + inline_bytes.len().div_ceil(align) * align;
        let inline_hash = inline_override_hash.unwrap_or_else(|| sha256(inline_bytes));
        let dev_hash = sha256(device_bytes);

        let mut manifest = String::new();
        manifest.push_str(FORMAT_VERSION);
        manifest.push('\n');
        manifest.push_str("model synthetic-hy4-structural-test\n");
        manifest.push_str(&format!("config_sha256 {zero}\n"));
        manifest.push_str(&format!("checkpoint {device_file} {zero}\n"));
        manifest.push_str(&format!("kernel test_kernel sm80 {zero}\n"));
        manifest.push_str("exporter test-exporter rev1\n");
        manifest.push_str("shape gdn_decode 0 1 16 4\n");
        manifest.push_str(&format!("alignment {TENSOR_ALIGNMENT}\n"));
        manifest.push_str(&format!("file_bytes {total_bytes}\n"));
        manifest.push_str("state gdn_conv f32 2,2 row-major\n");
        manifest.push_str("state gdn_recurrent f32 2,2 row-major\n");
        manifest.push_str("state hc_streams bf16 2,2 row-major\n");
        manifest.push_str("state position i32 2 row-major\n");
        manifest.push_str("tolerance layer_output 0.01 0.01\n");
        manifest.push_str("tolerance gdn_recurrent 0.01 0.01\n");
        manifest.push_str("tolerance gdn_conv 0.01 0.01\n");
        manifest.push_str("tolerance hc_pending 0.01 0.01\n");
        manifest.push_str("tolerance logits 0.01 0.01\n");
        manifest.push_str("tensor_count 1\n");
        manifest.push_str(&format!(
            "tensor inline_head u8 {} row-major {data_offset} {} {}\n",
            inline_bytes.len(),
            inline_bytes.len(),
            inline_hash.hex()
        ));
        manifest.push_str(&format!(
            "device_tensor ext_weight u8 {} row-major 1 0\n",
            device_bytes.len()
        ));
        manifest.push_str(&format!(
            "device_range ext_weight {device_file} {device_offset} {} {}\n",
            device_bytes.len(),
            dev_hash.hex()
        ));
        manifest.push_str("provenance inline_head copy inline_head\n");
        manifest.push_str("provenance ext_weight copy ext_weight\n");
        manifest.push_str("end\n");
        let manifest_sha = sha256(manifest.as_bytes()).hex();

        let mut pkg = manifest.into_bytes();
        pkg.resize(total_bytes, 0);
        pkg[data_offset..data_offset + inline_bytes.len()].copy_from_slice(inline_bytes);
        (pkg, manifest_sha)
    }

    #[test]
    fn structural_backing_verifies_inline_and_device_tensors_on_demand_and_defers_preverify() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-hy4-structural-backing-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let shard_path = dir.join("shard.safetensors");
        std::fs::write(&shard_path, b"01234567good_device_bytes").unwrap();

        let (valid_pkg_bytes, valid_digest) = build_structural_test_package(
            b"inline_w8_head_payload",
            None,
            "shard.safetensors",
            8,
            b"good_device_bytes",
        );
        let parsed =
            ExecutionPackage::parse_with_manifest_sha256(&valid_pkg_bytes, &valid_digest).unwrap();
        let structural = parsed.validate_structure_only().unwrap();
        let external = Arc::new(
            HostTensors::open_with_device(&[], &structural.manifest().device_tensors, &dir)
                .unwrap(),
        );
        let reference = ReferencePackage {
            package: PackageBacking::Structural(structural),
            external,
            routed_upload: RoutedUpload::Parallel,
        };
        let (_, _, _, inline_data) = reference.tensor("inline_head").unwrap().unwrap();
        assert_eq!(inline_data.as_ref(), b"inline_w8_head_payload");
        let (_, _, _, dev_data) = reference.tensor("ext_weight").unwrap().unwrap();
        assert_eq!(dev_data.as_ref(), b"good_device_bytes");

        // Corrupt inline payload: structural open succeeds without hashing unused inline tensor,
        // while reading the inline tensor on demand fails closed with HashMismatch.
        let (bad_inline_bytes, bad_inline_digest) = build_structural_test_package(
            b"inline_w8_head_payload",
            Some(Sha256::from_bytes([0xff; 32])),
            "shard.safetensors",
            8,
            b"good_device_bytes",
        );
        let bad_struct =
            ExecutionPackage::parse_with_manifest_sha256(&bad_inline_bytes, &bad_inline_digest)
                .unwrap()
                .validate_structure_only()
                .unwrap();
        let bad_ext = Arc::new(
            HostTensors::open_with_device(&[], &bad_struct.manifest().device_tensors, &dir)
                .unwrap(),
        );
        let bad_ref = ReferencePackage {
            package: PackageBacking::Structural(bad_struct),
            external: bad_ext,
            routed_upload: RoutedUpload::Parallel,
        };
        assert!(matches!(
            bad_ref.tensor("inline_head"),
            Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "inline_head"
        ));

        // Corrupt external device shard:
        // - Serial mode (`defer_device_verify_to_upload`) falls back to upfront verification -> Err.
        // - Parallel mode defers upfront verification -> Ok on open, then `tensor()` catches HashMismatch!
        std::fs::write(&shard_path, b"01234567BAD__device_bytes").unwrap();
        let serial_struct =
            ExecutionPackage::parse_with_manifest_sha256(&valid_pkg_bytes, &valid_digest)
                .unwrap()
                .validate_structure_only()
                .unwrap();
        let serial_ext = Arc::new(
            HostTensors::open_with_device(&[], &serial_struct.manifest().device_tensors, &dir)
                .unwrap(),
        );
        let serial_hv = HostVerifiedPackage {
            source: ReferencePackage {
                package: PackageBacking::Structural(serial_struct),
                external: serial_ext,
                routed_upload: RoutedUpload::Serial,
            },
            checkpoint: &dir,
        };
        assert!(matches!(
            serial_hv.defer_device_verify_to_upload(),
            Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "ext_weight"
        ));

        let par_struct =
            ExecutionPackage::parse_with_manifest_sha256(&valid_pkg_bytes, &valid_digest)
                .unwrap()
                .validate_structure_only()
                .unwrap();
        let par_ext = Arc::new(
            HostTensors::open_with_device(&[], &par_struct.manifest().device_tensors, &dir)
                .unwrap(),
        );
        let par_hv = HostVerifiedPackage {
            source: ReferencePackage {
                package: PackageBacking::Structural(par_struct),
                external: par_ext,
                routed_upload: RoutedUpload::Parallel,
            },
            checkpoint: &dir,
        };
        let par_ref = par_hv.defer_device_verify_to_upload().unwrap();
        assert!(matches!(
            par_ref.tensor("ext_weight"),
            Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "ext_weight"
        ));

        std::fs::remove_dir_all(dir).unwrap();
    }
}
