use std::borrow::Cow;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::os::unix::fs::FileExt;

#[path = "package/hy4.rs"]
pub mod hy4;

pub const FORMAT_VERSION: &str = "sm80-exec/v2";
pub const FORMAT_VERSION_V3: &str = "sm80-exec/v3";
pub const TENSOR_ALIGNMENT: u64 = 256;
pub const MODEL_QWEN4_EXP: &str = "qwen4_exp";
pub const MODEL_QWEN4_MOE: &str = "qwen4_moe";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Sha256([u8; 32]);

impl Sha256 {
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub(crate) fn hex(self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn parse(value: &str, line: usize) -> Result<Self, PackageError> {
        if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(PackageError::MalformedLine {
                line,
                reason: "SHA-256 must contain 64 hexadecimal digits",
            });
        }
        if value.bytes().any(|byte| byte.is_ascii_uppercase()) {
            return Err(PackageError::MalformedLine {
                line,
                reason: "SHA-256 must use lowercase hexadecimal",
            });
        }
        let mut digest = [0; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).map_err(|_| {
                PackageError::MalformedLine {
                    line,
                    reason: "invalid SHA-256",
                }
            })?;
        }
        Ok(Self(digest))
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    U8,
    I8,
    I32,
    I64,
    Bf16,
    F16,
    F32,
    Fp8E4m3,
}

impl DType {
    pub fn byte_width(self) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::Fp8E4m3 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 => 8,
        }
    }

    fn parse(value: &str, line: usize) -> Result<Self, PackageError> {
        match value {
            "u8" => Ok(Self::U8),
            "i8" => Ok(Self::I8),
            "i32" => Ok(Self::I32),
            "i64" => Ok(Self::I64),
            "bf16" => Ok(Self::Bf16),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            "fp8e4m3" => Ok(Self::Fp8E4m3),
            _ => Err(PackageError::UnknownDType(value.to_owned())),
        }
        .map_err(|error| match error {
            PackageError::UnknownDType(_) => error,
            _ => PackageError::MalformedLine {
                line,
                reason: "invalid dtype",
            },
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Layout {
    RowMajor,
    DimMajor,
    HeadValueKey,
    HcDownInjectV1,
    GdnConvV1,
    ModeloptNvfp4WeightV1,
    ModeloptNvfp4BlockScaleV1,
    ModeloptNvfp4GlobalScaleV1,
    Mxfp8E4m3WeightV1,
    Mxfp8Ue8m0ScaleV1,
    W8a16Sm80V1,
    W8a16Sm80ScaleV1,
    QsaPagedV1,
}

impl Layout {
    fn parse(value: &str) -> Result<Self, PackageError> {
        match value {
            "row-major" => Ok(Self::RowMajor),
            "dim-major" => Ok(Self::DimMajor),
            "head-value-key" => Ok(Self::HeadValueKey),
            "hc-down-inject-v1" => Ok(Self::HcDownInjectV1),
            "gdn-conv-v1" => Ok(Self::GdnConvV1),
            "modelopt-nvfp4-weight-v1" => Ok(Self::ModeloptNvfp4WeightV1),
            "modelopt-nvfp4-block-scale-v1" => Ok(Self::ModeloptNvfp4BlockScaleV1),
            "modelopt-nvfp4-global-scale-v1" => Ok(Self::ModeloptNvfp4GlobalScaleV1),
            "mxfp8-e4m3-weight-v1" => Ok(Self::Mxfp8E4m3WeightV1),
            "mxfp8-ue8m0-scale-v1" => Ok(Self::Mxfp8Ue8m0ScaleV1),
            "w8a16-sm80-v1" => Ok(Self::W8a16Sm80V1),
            "w8a16-sm80-scale-v1" => Ok(Self::W8a16Sm80ScaleV1),
            "qsa-paged-v1" => Ok(Self::QsaPagedV1),
            _ => Err(PackageError::UnknownLayout(value.to_owned())),
        }
    }

    fn accepts(self, dtype: DType) -> bool {
        match self {
            Self::ModeloptNvfp4WeightV1 => dtype == DType::U8,
            Self::ModeloptNvfp4BlockScaleV1 => dtype == DType::Fp8E4m3,
            Self::ModeloptNvfp4GlobalScaleV1 => dtype == DType::F32,
            Self::Mxfp8E4m3WeightV1 => dtype == DType::Fp8E4m3,
            Self::Mxfp8Ue8m0ScaleV1 => dtype == DType::U8,
            Self::W8a16Sm80V1 => dtype == DType::I8,
            Self::W8a16Sm80ScaleV1 => dtype == DType::F32,
            _ => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointShard {
    pub name: String,
    pub sha256: Sha256,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenizerFile {
    pub name: String,
    pub sha256: Sha256,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelRevision {
    pub name: String,
    pub revision: String,
    pub sha256: Sha256,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelFingerprint {
    pub model_id: String,
    pub config_sha256: Sha256,
    pub checkpoint_shards: Vec<CheckpointShard>,
    pub tokenizer_revision: Option<String>,
    pub tokenizer_files: Vec<TokenizerFile>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchBounds {
    min: u16,
    max: u16,
}

impl BatchBounds {
    pub fn new(min: u16, max: u16) -> Result<Self, PackageError> {
        Self::new_with_limit(min, max, 16)
    }

    pub fn new_with_limit(min: u16, max: u16, limit: u16) -> Result<Self, PackageError> {
        if min == 0 || min > max || max > limit {
            return Err(PackageError::InvalidExecutionShape(format!(
                "batch must be within 1..={limit}"
            )));
        }
        Ok(Self { min, max })
    }

    pub fn min(self) -> u16 {
        self.min
    }

    pub fn max(self) -> u16 {
        self.max
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GdnDecodeShape {
    /// Inclusive layer range; `shape gdn_decode 0 ...` is the range 0..=0.
    pub first_layer: u32,
    pub last_layer: u32,
    pub batch: BatchBounds,
    pub max_speculative_tokens: u8,
}

impl GdnDecodeShape {
    pub fn layers(&self) -> std::ops::RangeInclusive<u32> {
        self.first_layer..=self.last_layer
    }
}

/// One QSA (full-attention) decoder layer; same batch and speculative bounds as `gdn_decode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QsaDecodeShape {
    pub layer_index: u32,
    pub batch: BatchBounds,
    pub max_speculative_tokens: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionShape {
    GdnDecode(GdnDecodeShape),
    QsaDecode(QsaDecodeShape),
    /// A layer range mixing GDN and QSA layers; each layer's kind follows from its tensors.
    HybridDecode(GdnDecodeShape),
    Hy4Flash(hy4::Shape),
}

impl ExecutionShape {
    /// The layer range of a `gdn_decode` or `hybrid_decode` package.
    pub fn layer_range(self) -> Option<GdnDecodeShape> {
        match self {
            Self::GdnDecode(shape) | Self::HybridDecode(shape) => Some(shape),
            Self::QsaDecode(_) | Self::Hy4Flash(_) => None,
        }
    }

    fn required_states(self) -> &'static [&'static str] {
        match self {
            Self::Hy4Flash(_) => &[],
            Self::GdnDecode(_) => &["gdn_conv", "gdn_recurrent", "hc_streams", "position"],
            Self::QsaDecode(_) => &[
                "qsa_key",
                "qsa_value",
                "qsa_index_ring",
                "qsa_index_compressed",
                "hc_streams",
                "position",
            ],
            Self::HybridDecode(_) => &[
                "gdn_conv",
                "gdn_recurrent",
                "qsa_key",
                "qsa_value",
                "qsa_index_ring",
                "qsa_index_compressed",
                "hc_streams",
                "position",
            ],
        }
    }

    fn required_tolerances(self) -> &'static [&'static str] {
        match self {
            Self::Hy4Flash(_) => &[],
            Self::GdnDecode(_) => &[
                "layer_output",
                "gdn_recurrent",
                "gdn_conv",
                "hc_pending",
                "logits",
            ],
            Self::QsaDecode(_) => &["layer_output", "qsa_attention", "hc_pending", "logits"],
            Self::HybridDecode(_) => &[
                "layer_output",
                "gdn_recurrent",
                "gdn_conv",
                "qsa_attention",
                "hc_pending",
                "logits",
            ],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateBuffer {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<NonZeroU64>,
    pub layout: Layout,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    pub absolute: f64,
    pub relative: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorDescriptor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<NonZeroU64>,
    pub layout: Layout,
    pub offset: u64,
    pub byte_length: u64,
    pub sha256: Sha256,
}

impl TensorDescriptor {
    fn expected_byte_length(&self) -> Result<u64, PackageError> {
        expected_byte_length(&self.name, &self.shape, self.dtype)
    }
}

fn expected_byte_length(
    name: &str,
    shape: &[NonZeroU64],
    dtype: DType,
) -> Result<u64, PackageError> {
    shape
        .iter()
        .try_fold(1_u64, |product, dimension| {
            product.checked_mul(dimension.get())
        })
        .and_then(|elements| elements.checked_mul(dtype.byte_width()))
        .ok_or_else(|| PackageError::InvalidShape(name.to_owned()))
}

/// A tensor kept outside the package in a checkpoint file (PLE, embedding, or an unchanged
/// device weight), mapped and hash-checked like package tensors. `file` is a logical name the
/// caller resolves inside a directory it supplies.
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensorDescriptor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<NonZeroU64>,
    pub layout: Layout,
    pub file: String,
    pub offset: u64,
    pub byte_length: u64,
    pub sha256: Sha256,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceRangeDescriptor {
    pub file: String,
    pub offset: u64,
    pub byte_length: u64,
    pub sha256: Sha256,
}

/// A device tensor assembled in order from checkpoint ranges and an optional zero tail.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceTensorDescriptor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<NonZeroU64>,
    pub layout: Layout,
    pub range_count: u64,
    pub zero_tail_bytes: u64,
    pub ranges: Vec<DeviceRangeDescriptor>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorProvenance {
    pub tensor: String,
    pub transform: String,
    pub sources: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub model: ModelFingerprint,
    pub kernels: Vec<KernelRevision>,
    pub exporter_name: String,
    pub exporter_revision: String,
    pub shape: ExecutionShape,
    pub file_bytes: u64,
    pub states: Vec<StateBuffer>,
    pub tolerances: Vec<(String, Tolerance)>,
    pub tensors: Vec<TensorDescriptor>,
    pub host_tensors: Vec<HostTensorDescriptor>,
    pub device_tensors: Vec<DeviceTensorDescriptor>,
    pub provenance: Vec<TensorProvenance>,
    pub declared_tensor_count: u64,
}

pub struct ExecutionPackage<'a> {
    manifest: Manifest,
    bytes: &'a [u8],
    header_bytes: usize,
    is_v3: bool,
}

pub struct ValidatedPackage<'a> {
    manifest: Manifest,
    bytes: &'a [u8],
}

/// A structurally validated execution package whose inline tensor payloads have
/// NOT yet been SHA-256 verified (`--fast-startup-single-pass`).
///
/// Crate-private: callers MUST hash every uploaded inline tensor during staged
/// upload and then finish with [`Self::verify_remaining_and_finalize`], which
/// cryptographically verifies every unvisited inline tensor before yielding a
/// [`ValidatedPackage`].
pub(crate) struct StructurallyValidatedPackage<'a> {
    manifest: Manifest,
    bytes: &'a [u8],
}

pub type TensorWithHost<'a> = (DType, &'a [NonZeroU64], Layout, Cow<'a, [u8]>);

impl<'a> ExecutionPackage<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, PackageError> {
        Self::parse_inner(bytes, None)
    }

    /// Hash the exact manifest through `end\n` against an independently supplied digest.
    /// Hy4 reference packages require this entry point.
    pub fn parse_with_manifest_sha256(bytes: &'a [u8], digest: &str) -> Result<Self, PackageError> {
        Self::parse_inner(bytes, Some(Sha256::parse(digest, 1)?))
    }

    fn parse_inner(bytes: &'a [u8], expected: Option<Sha256>) -> Result<Self, PackageError> {
        let marker = b"end\n";
        let header_bytes = bytes
            .windows(marker.len())
            .enumerate()
            .find_map(|(position, window)| {
                (window == marker && (position == 0 || bytes[position - 1] == b'\n'))
                    .then_some(position + marker.len())
            })
            .ok_or(PackageError::MissingEnd)?;
        if expected.is_some_and(|digest| sha256(&bytes[..header_bytes]) != digest) {
            return Err(PackageError::HashMismatch("manifest".to_owned()));
        }
        let text = std::str::from_utf8(&bytes[..header_bytes])
            .map_err(|_| PackageError::NonUtf8Manifest)?;
        if !text.is_ascii() {
            return Err(PackageError::NonUtf8Manifest);
        }
        let mut lines = text.lines().enumerate();
        let is_v3 = match lines.next() {
            Some((_, version)) if version == FORMAT_VERSION => false,
            Some((_, version)) if version == FORMAT_VERSION_V3 => true,
            Some((_, version)) => return Err(PackageError::UnknownVersion(version.to_owned())),
            None => return Err(PackageError::UnknownVersion(String::new())),
        };
        let parse_versioned_layout = |value: &str| -> Result<Layout, PackageError> {
            let layout = parse_layout(value)?;
            if !is_v3
                && matches!(
                    layout,
                    Layout::Mxfp8E4m3WeightV1 | Layout::Mxfp8Ue8m0ScaleV1
                )
            {
                return Err(PackageError::UnknownLayout(value.to_owned()));
            }
            Ok(layout)
        };

        let mut model_id = None;
        let mut config_sha256 = None;
        let mut checkpoint_shards = Vec::new();
        let mut tokenizer_revision = None;
        let mut tokenizer_files = Vec::new();
        let mut kernels = Vec::new();
        let mut exporter = None;
        let mut shape = None;
        let mut file_bytes = None;
        let mut states = Vec::new();
        let mut tolerances = Vec::new();
        let mut tensors = Vec::new();
        let mut host_tensors = Vec::new();
        let mut device_tensors = Vec::new();
        let mut provenance = Vec::new();
        let mut declared_tensor_count = None;
        let mut alignment = None;
        let mut singletons = HashSet::new();

        for (index, line) in lines {
            let line_number = index + 1;
            if line == "end" {
                continue;
            }
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.is_empty() || fields.iter().any(|field| !field.is_ascii()) {
                return Err(PackageError::MalformedLine {
                    line: line_number,
                    reason: "empty or non-ASCII record",
                });
            }
            let kind = fields[0];
            if matches!(
                kind,
                "model"
                    | "config_sha256"
                    | "tokenizer"
                    | "exporter"
                    | "shape"
                    | "alignment"
                    | "file_bytes"
                    | "tensor_count"
            ) && !singletons.insert(kind)
            {
                return Err(PackageError::DuplicateRecord(kind.to_owned()));
            }
            match kind {
                "model" => {
                    expect_fields(&fields, 2, line_number)?;
                    model_id = Some(fields[1].to_owned());
                }
                "config_sha256" => {
                    expect_fields(&fields, 2, line_number)?;
                    config_sha256 = Some(Sha256::parse(fields[1], line_number)?);
                }
                "checkpoint" => {
                    expect_fields(&fields, 3, line_number)?;
                    checkpoint_shards.push(CheckpointShard {
                        name: fields[1].to_owned(),
                        sha256: Sha256::parse(fields[2], line_number)?,
                    });
                }
                "tokenizer" => {
                    expect_fields(&fields, 2, line_number)?;
                    tokenizer_revision = Some(fields[1].to_owned());
                }
                "tokenizer_file" => {
                    expect_fields(&fields, 3, line_number)?;
                    tokenizer_files.push(TokenizerFile {
                        name: fields[1].to_owned(),
                        sha256: Sha256::parse(fields[2], line_number)?,
                    });
                }
                "kernel" => {
                    expect_fields(&fields, 4, line_number)?;
                    kernels.push(KernelRevision {
                        name: fields[1].to_owned(),
                        revision: fields[2].to_owned(),
                        sha256: Sha256::parse(fields[3], line_number)?,
                    });
                }
                "exporter" => {
                    expect_fields(&fields, 3, line_number)?;
                    exporter = Some((fields[1].to_owned(), fields[2].to_owned()));
                }
                "shape" => {
                    if fields.len() < 2 {
                        return Err(PackageError::MalformedLine {
                            line: line_number,
                            reason: "wrong field count",
                        });
                    }
                    let kind = fields[1];
                    match kind {
                        "hy4_flash" if !is_v3 => {
                            expect_fields(&fields, 5, line_number)?;
                            shape = Some(ExecutionShape::Hy4Flash(hy4::Shape::parse(
                                fields[2], fields[3], fields[4],
                            )?));
                        }
                        "gdn_decode" | "qsa_decode" | "hybrid_decode" => {
                            expect_fields(&fields, 6, line_number)?;
                            let (first_layer, last_layer) = match fields[2].split_once('-') {
                                Some(_) if kind == "qsa_decode" => {
                                    return Err(PackageError::InvalidExecutionShape(
                                        "qsa_decode is a single layer".to_owned(),
                                    ));
                                }
                                Some((first, last)) => (
                                    parse_number(first, line_number)?,
                                    parse_number(last, line_number)?,
                                ),
                                None => {
                                    let layer = parse_number(fields[2], line_number)?;
                                    (layer, layer)
                                }
                            };
                            if first_layer > last_layer {
                                return Err(PackageError::InvalidExecutionShape(
                                    "layer range must be ascending".to_owned(),
                                ));
                            }
                            let batch = BatchBounds::new(
                                parse_number(fields[3], line_number)?,
                                parse_number(fields[4], line_number)?,
                            )?;
                            let max_speculative_tokens = parse_number(fields[5], line_number)?;
                            if max_speculative_tokens > 4 {
                                return Err(PackageError::InvalidExecutionShape(
                                    "speculative tokens must be within 0..=4".to_owned(),
                                ));
                            }
                            let range = GdnDecodeShape {
                                first_layer,
                                last_layer,
                                batch,
                                max_speculative_tokens,
                            };
                            shape = Some(match kind {
                                "gdn_decode" => ExecutionShape::GdnDecode(range),
                                "hybrid_decode" => ExecutionShape::HybridDecode(range),
                                _ => ExecutionShape::QsaDecode(QsaDecodeShape {
                                    layer_index: first_layer,
                                    batch,
                                    max_speculative_tokens,
                                }),
                            });
                        }
                        _ => return Err(PackageError::InvalidExecutionShape(kind.to_owned())),
                    }
                }
                "alignment" => {
                    expect_fields(&fields, 2, line_number)?;
                    let parsed = parse_number(fields[1], line_number)?;
                    if parsed != TENSOR_ALIGNMENT {
                        return Err(PackageError::UnsupportedAlignment(parsed));
                    }
                    alignment = Some(parsed);
                }
                "file_bytes" => {
                    expect_fields(&fields, 2, line_number)?;
                    file_bytes = Some(parse_number(fields[1], line_number)?);
                }
                "state" => {
                    expect_fields(&fields, 5, line_number)?;
                    states.push(StateBuffer {
                        name: fields[1].to_owned(),
                        dtype: DType::parse(fields[2], line_number)?,
                        shape: parse_shape(fields[3], line_number)?,
                        layout: parse_versioned_layout(fields[4])?,
                    });
                }
                "tolerance" => {
                    expect_fields(&fields, 4, line_number)?;
                    let absolute: f64 = parse_number(fields[2], line_number)?;
                    let relative: f64 = parse_number(fields[3], line_number)?;
                    if !absolute.is_finite()
                        || !relative.is_finite()
                        || absolute < 0.0
                        || relative < 0.0
                    {
                        return Err(PackageError::InvalidTolerance(fields[1].to_owned()));
                    }
                    tolerances.push((fields[1].to_owned(), Tolerance { absolute, relative }));
                }
                "tensor_count" => {
                    expect_fields(&fields, 2, line_number)?;
                    declared_tensor_count = Some(parse_number(fields[1], line_number)?);
                }
                "tensor" => {
                    expect_fields(&fields, 8, line_number)?;
                    tensors.push(TensorDescriptor {
                        name: fields[1].to_owned(),
                        dtype: DType::parse(fields[2], line_number)?,
                        shape: parse_shape(fields[3], line_number)?,
                        layout: parse_versioned_layout(fields[4])?,
                        offset: parse_number(fields[5], line_number)?,
                        byte_length: parse_number(fields[6], line_number)?,
                        sha256: Sha256::parse(fields[7], line_number)?,
                    });
                }
                "host_tensor" => {
                    expect_fields(&fields, 9, line_number)?;
                    let file = fields[5];
                    if file.contains(['/', '\\']) || file == "." || file == ".." {
                        return Err(PackageError::MalformedLine {
                            line: line_number,
                            reason: "host tensor file must be a plain file name",
                        });
                    }
                    host_tensors.push(HostTensorDescriptor {
                        name: fields[1].to_owned(),
                        dtype: DType::parse(fields[2], line_number)?,
                        shape: parse_shape(fields[3], line_number)?,
                        layout: parse_versioned_layout(fields[4])?,
                        file: file.to_owned(),
                        offset: parse_number(fields[6], line_number)?,
                        byte_length: parse_number(fields[7], line_number)?,
                        sha256: Sha256::parse(fields[8], line_number)?,
                    });
                }
                "device_tensor" => {
                    expect_fields(&fields, 7, line_number)?;
                    device_tensors.push(DeviceTensorDescriptor {
                        name: fields[1].to_owned(),
                        dtype: DType::parse(fields[2], line_number)?,
                        shape: if fields[3] == "scalar" {
                            Vec::new()
                        } else {
                            parse_shape(fields[3], line_number)?
                        },
                        layout: parse_versioned_layout(fields[4])?,
                        range_count: parse_number(fields[5], line_number)?,
                        zero_tail_bytes: parse_number(fields[6], line_number)?,
                        ranges: Vec::new(),
                    });
                }
                "device_range" => {
                    expect_fields(&fields, 6, line_number)?;
                    let file = fields[2];
                    if file.contains(['/', '\\']) || file == "." || file == ".." {
                        return Err(PackageError::MalformedLine {
                            line: line_number,
                            reason: "device range file must be a plain file name",
                        });
                    }
                    let tensor = device_tensors
                        .iter_mut()
                        .find(|tensor| tensor.name == fields[1])
                        .ok_or(PackageError::MalformedLine {
                            line: line_number,
                            reason: "device range references an unknown tensor",
                        })?;
                    tensor.ranges.push(DeviceRangeDescriptor {
                        file: file.to_owned(),
                        offset: parse_number(fields[3], line_number)?,
                        byte_length: parse_number(fields[4], line_number)?,
                        sha256: Sha256::parse(fields[5], line_number)?,
                    });
                }
                "provenance" => {
                    expect_fields(&fields, 4, line_number)?;
                    let sources: Vec<String> = fields[3].split(',').map(str::to_owned).collect();
                    if sources.iter().any(|source| source.is_empty()) {
                        return Err(PackageError::MalformedLine {
                            line: line_number,
                            reason: "provenance sources must be nonempty",
                        });
                    }
                    provenance.push(TensorProvenance {
                        tensor: fields[1].to_owned(),
                        transform: fields[2].to_owned(),
                        sources,
                    });
                }
                _ => return Err(PackageError::UnknownRecord(kind.to_owned())),
            }
        }

        let model = ModelFingerprint {
            model_id: model_id.ok_or(PackageError::MissingRecord("model"))?,
            config_sha256: config_sha256.ok_or(PackageError::MissingRecord("config_sha256"))?,
            checkpoint_shards,
            tokenizer_revision,
            tokenizer_files,
        };
        let (exporter_name, exporter_revision) =
            exporter.ok_or(PackageError::MissingRecord("exporter"))?;
        let manifest = Manifest {
            model,
            kernels,
            exporter_name,
            exporter_revision,
            shape: shape.ok_or(PackageError::MissingRecord("shape"))?,
            file_bytes: file_bytes.ok_or(PackageError::MissingRecord("file_bytes"))?,
            states,
            tolerances,
            tensors,
            host_tensors,
            device_tensors,
            provenance,
            declared_tensor_count: declared_tensor_count
                .ok_or(PackageError::MissingRecord("tensor_count"))?,
        };
        match manifest.shape {
            ExecutionShape::Hy4Flash(_) if expected.is_none() => {
                return Err(PackageError::MissingRecord(
                    "independent Hy4 manifest SHA-256",
                ));
            }
            ExecutionShape::Hy4Flash(_) => {}
            _ if manifest
                .device_tensors
                .iter()
                .any(|tensor| tensor.shape.is_empty()) =>
            {
                return Err(PackageError::InvalidShape(
                    "scalar outside hy4_flash".to_owned(),
                ));
            }
            _ => {}
        }
        if alignment.is_none() {
            return Err(PackageError::MissingRecord("alignment"));
        }
        Ok(Self {
            manifest,
            bytes,
            header_bytes,
            is_v3,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn validate(self) -> Result<ValidatedPackage<'a>, PackageError> {
        self.validate_with_max_workers(usize::MAX)
    }

    pub fn validate_with_max_workers(
        self,
        max_workers: usize,
    ) -> Result<ValidatedPackage<'a>, PackageError> {
        self.validate_with_max_workers_impl(max_workers, None)
            .expect("uncancellable validation cannot be cancelled")
    }

    /// Same as [`Self::validate_with_max_workers`], checking `cancel` between hash
    /// batches so background pre-validation exits promptly if the caller aborts.
    /// Returns `None` when cancelled before completion.
    pub(crate) fn validate_with_max_workers_cancellable(
        self,
        max_workers: usize,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<Result<ValidatedPackage<'a>, PackageError>> {
        self.validate_with_max_workers_impl(max_workers, Some(cancel))
    }

    /// Validates manifest structure, sizes, alignment, and non-overlap without
    /// hashing inline tensor payloads yet, for single-pass hash-during-upload.
    pub(crate) fn validate_structure_only(
        self,
    ) -> Result<StructurallyValidatedPackage<'a>, PackageError> {
        self.validate_manifest_structure()?;
        Ok(StructurallyValidatedPackage {
            manifest: self.manifest,
            bytes: self.bytes,
        })
    }

    fn validate_with_max_workers_impl(
        self,
        max_workers: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Option<Result<ValidatedPackage<'a>, PackageError>> {
        if let Err(err) = self.validate_manifest_structure() {
            return Some(Err(err));
        }
        // Hash in parallel, scheduling largest tensors first (LPT) and grouping equal-length
        // inline tensors into batches of up to 8 for AVX2 multi-buffer SHA-256 while preserving
        // deterministic lowest-index `HashMismatch` reporting across all workers.
        let tensors = &self.manifest.tensors;
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let mismatch = if tensors.is_empty() {
            None
        } else {
            let mut order: Vec<usize> = (0..tensors.len()).collect();
            order.sort_by(|&left, &right| {
                tensors[right]
                    .byte_length
                    .cmp(&tensors[left].byte_length)
                    .then_with(|| left.cmp(&right))
            });
            let mut batches: Vec<std::ops::Range<usize>> = Vec::new();
            let mut start = 0usize;
            while start < order.len() {
                let target_len = tensors[order[start]].byte_length;
                let mut end = start + 1;
                while end < order.len()
                    && end - start < 8
                    && tensors[order[end]].byte_length == target_len
                {
                    end += 1;
                }
                batches.push(start..end);
                start = end;
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let earliest_mismatch = std::sync::atomic::AtomicUsize::new(usize::MAX);
            let workers = std::thread::available_parallelism()
                .map_or(4, usize::from)
                .min(max_workers.max(1))
                .min(batches.len().max(1));
            let bytes = self.bytes;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        let next = &next;
                        let earliest_mismatch = &earliest_mismatch;
                        let cancelled = &cancelled;
                        let order = &order;
                        let batches = &batches;
                        scope.spawn(move || {
                            let mut active_indices = Vec::with_capacity(8);
                            let mut active_slices = Vec::with_capacity(8);
                            let mut local_min: Option<usize> = None;
                            while let Some(batch) =
                                batches.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                            {
                                if cancel.is_some_and(|flag| {
                                    flag.load(std::sync::atomic::Ordering::Acquire)
                                }) {
                                    cancelled.store(true, std::sync::atomic::Ordering::Release);
                                    break;
                                }
                                let bound =
                                    earliest_mismatch.load(std::sync::atomic::Ordering::Acquire);
                                active_indices.clear();
                                active_slices.clear();
                                for &index in &order[batch.clone()] {
                                    if index >= bound {
                                        break;
                                    }
                                    let tensor = &tensors[index];
                                    let t_start = tensor.offset as usize;
                                    let t_end = t_start + tensor.byte_length as usize;
                                    active_indices.push(index);
                                    active_slices.push(&bytes[t_start..t_end]);
                                }
                                if active_slices.is_empty() {
                                    continue;
                                }
                                let digests = crate::sha256_mb::sha256_equal_batch(&active_slices);
                                for (index, actual) in active_indices.iter().copied().zip(digests) {
                                    if actual != tensors[index].sha256 {
                                        earliest_mismatch
                                            .fetch_min(index, std::sync::atomic::Ordering::AcqRel);
                                        local_min =
                                            Some(local_min.map_or(index, |prev| prev.min(index)));
                                        break;
                                    }
                                }
                            }
                            local_min
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .filter_map(|handle| handle.join().expect("hash worker panicked"))
                    .min()
            })
        };
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        if let Some(index) = mismatch {
            return Some(Err(PackageError::HashMismatch(tensors[index].name.clone())));
        }
        Some(Ok(ValidatedPackage {
            manifest: self.manifest,
            bytes: self.bytes,
        }))
    }

    fn validate_manifest_structure(&self) -> Result<(), PackageError> {
        if self.manifest.file_bytes != self.bytes.len() as u64 {
            return Err(PackageError::FileSizeMismatch {
                declared: self.manifest.file_bytes,
                actual: self.bytes.len() as u64,
            });
        }
        if self.manifest.model.checkpoint_shards.is_empty() {
            return Err(PackageError::MissingRecord("checkpoint"));
        }
        if self.manifest.kernels.is_empty()
            && !matches!(self.manifest.shape, ExecutionShape::Hy4Flash(_))
        {
            return Err(PackageError::MissingRecord("kernel"));
        }
        ensure_unique(
            self.manifest
                .model
                .checkpoint_shards
                .iter()
                .map(|shard| shard.name.as_str()),
            "checkpoint",
        )?;
        ensure_unique(
            self.manifest
                .model
                .tokenizer_files
                .iter()
                .map(|file| file.name.as_str()),
            "tokenizer_file",
        )?;
        ensure_unique(
            self.manifest
                .kernels
                .iter()
                .map(|kernel| kernel.name.as_str()),
            "kernel",
        )?;
        ensure_unique(
            self.manifest.states.iter().map(|state| state.name.as_str()),
            "state",
        )?;
        ensure_unique(
            self.manifest
                .tolerances
                .iter()
                .map(|(name, _)| name.as_str()),
            "tolerance",
        )?;
        let all_tensors = ensure_unique(
            self.manifest
                .tensors
                .iter()
                .map(|tensor| tensor.name.as_str())
                .chain(
                    self.manifest
                        .host_tensors
                        .iter()
                        .map(|tensor| tensor.name.as_str()),
                )
                .chain(
                    self.manifest
                        .device_tensors
                        .iter()
                        .map(|tensor| tensor.name.as_str()),
                ),
            "tensor",
        )?;
        let provenance_tensors = ensure_unique(
            self.manifest
                .provenance
                .iter()
                .map(|provenance| provenance.tensor.as_str()),
            "provenance",
        )?;
        for provenance in &self.manifest.provenance {
            if !all_tensors.contains(provenance.tensor.as_str()) {
                return Err(PackageError::UnknownProvenanceTensor(
                    provenance.tensor.clone(),
                ));
            }
        }
        for name in self
            .manifest
            .tensors
            .iter()
            .map(|tensor| &tensor.name)
            .chain(self.manifest.host_tensors.iter().map(|tensor| &tensor.name))
            .chain(
                self.manifest
                    .device_tensors
                    .iter()
                    .map(|tensor| &tensor.name),
            )
        {
            if !provenance_tensors.contains(name.as_str()) {
                return Err(PackageError::MissingProvenance(name.clone()));
            }
        }
        for tensor in &self.manifest.host_tensors {
            if !tensor.layout.accepts(tensor.dtype) {
                return Err(PackageError::LayoutDTypeMismatch(tensor.name.clone()));
            }
            let expected = expected_byte_length(&tensor.name, &tensor.shape, tensor.dtype)?;
            if expected != tensor.byte_length {
                return Err(PackageError::ByteLengthMismatch {
                    tensor: tensor.name.clone(),
                    expected,
                    declared: tensor.byte_length,
                });
            }
            if tensor.offset.checked_add(tensor.byte_length).is_none() {
                return Err(PackageError::TensorOutOfBounds(tensor.name.clone()));
            }
        }
        for tensor in &self.manifest.device_tensors {
            if !tensor.layout.accepts(tensor.dtype) {
                return Err(PackageError::LayoutDTypeMismatch(tensor.name.clone()));
            }
            if tensor.range_count == 0 || tensor.range_count != tensor.ranges.len() as u64 {
                return Err(PackageError::MissingTensors {
                    declared: tensor.range_count,
                    actual: tensor.ranges.len() as u64,
                });
            }
            let width = tensor.dtype.byte_width();
            if !tensor.zero_tail_bytes.is_multiple_of(width)
                || tensor
                    .ranges
                    .iter()
                    .any(|range| !range.byte_length.is_multiple_of(width))
            {
                return Err(PackageError::MisalignedDeviceRange(tensor.name.clone()));
            }
            let mut actual = tensor.zero_tail_bytes;
            for range in &tensor.ranges {
                if range.byte_length == 0 || range.offset.checked_add(range.byte_length).is_none() {
                    return Err(PackageError::TensorOutOfBounds(tensor.name.clone()));
                }
                actual = actual
                    .checked_add(range.byte_length)
                    .ok_or_else(|| PackageError::TensorOutOfBounds(tensor.name.clone()))?;
            }
            let expected = expected_byte_length(&tensor.name, &tensor.shape, tensor.dtype)?;
            if expected != actual {
                return Err(PackageError::ByteLengthMismatch {
                    tensor: tensor.name.clone(),
                    expected,
                    declared: actual,
                });
            }
        }

        for &state in self.manifest.shape.required_states() {
            if !self.manifest.states.iter().any(|item| item.name == state) {
                return Err(PackageError::MissingState(state.to_owned()));
            }
        }
        for &comparison in self.manifest.shape.required_tolerances() {
            if !self
                .manifest
                .tolerances
                .iter()
                .any(|(name, _)| name == comparison)
            {
                return Err(PackageError::MissingTolerance(comparison.to_owned()));
            }
        }

        let actual_count = self.manifest.tensors.len() as u64;
        let has_external_tensors = if self.is_v3 {
            !self.manifest.host_tensors.is_empty() || !self.manifest.device_tensors.is_empty()
        } else {
            !self.manifest.device_tensors.is_empty()
        };
        if (self.manifest.declared_tensor_count == 0 && !has_external_tensors)
            || self.manifest.declared_tensor_count != actual_count
        {
            return Err(PackageError::MissingTensors {
                declared: self.manifest.declared_tensor_count,
                actual: actual_count,
            });
        }
        for tensor in &self.manifest.tensors {
            if !tensor.layout.accepts(tensor.dtype) {
                return Err(PackageError::LayoutDTypeMismatch(tensor.name.clone()));
            }
            let expected = tensor.expected_byte_length()?;
            if expected != tensor.byte_length {
                return Err(PackageError::ByteLengthMismatch {
                    tensor: tensor.name.clone(),
                    expected,
                    declared: tensor.byte_length,
                });
            }
            if tensor.offset % TENSOR_ALIGNMENT != 0 {
                return Err(PackageError::MisalignedOffset {
                    tensor: tensor.name.clone(),
                    offset: tensor.offset,
                });
            }
            if tensor.offset < self.header_bytes as u64 {
                return Err(PackageError::TensorInHeader(tensor.name.clone()));
            }
            let end = tensor
                .offset
                .checked_add(tensor.byte_length)
                .ok_or_else(|| PackageError::TensorOutOfBounds(tensor.name.clone()))?;
            if end > self.bytes.len() as u64 {
                return Err(PackageError::TensorOutOfBounds(tensor.name.clone()));
            }
        }
        let mut by_offset: Vec<_> = self.manifest.tensors.iter().collect();
        by_offset.sort_by_key(|tensor| tensor.offset);
        for pair in by_offset.windows(2) {
            let first = pair[0];
            let second = pair[1];
            if first.offset + first.byte_length > second.offset {
                return Err(PackageError::OverlappingTensors {
                    first: first.name.clone(),
                    second: second.name.clone(),
                });
            }
        }
        if let ExecutionShape::Hy4Flash(shape) = self.manifest.shape {
            hy4::validate_manifest(&self.manifest, shape, self.header_bytes)?;
        }
        Ok(())
    }
}

impl<'a> ValidatedPackage<'a> {
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn tensor(&self, name: &str) -> Option<(&TensorDescriptor, &'a [u8])> {
        self.manifest
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| {
                let start = tensor.offset as usize;
                let end = start + tensor.byte_length as usize;
                (tensor, &self.bytes[start..end])
            })
    }

    /// Tensor metadata without assembling a multi-range device tensor.
    pub fn tensor_metadata_with_host<'b>(
        &'b self,
        name: &str,
        host: Option<&'b crate::host_tensors::HostTensors>,
    ) -> Option<(DType, &'b [NonZeroU64], Layout)> {
        if let Some((descriptor, _)) = self.tensor(name) {
            return Some((descriptor.dtype, &descriptor.shape, descriptor.layout));
        }
        let host = host?;
        if let Some((descriptor, _)) = host.get(name) {
            return Some((
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
            ));
        }
        host.device(name).map(|(descriptor, _)| {
            (
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
            )
        })
    }

    /// An embedded or mapped checkpoint tensor, with the same validated metadata contract.
    /// Multi-range device tensors are assembled for CPU-side consumers.
    pub fn tensor_with_host<'b>(
        &'b self,
        name: &str,
        host: Option<&'b crate::host_tensors::HostTensors>,
    ) -> Option<TensorWithHost<'b>> {
        self.read_tensor_with_host(name, host).ok().flatten()
    }

    fn read_tensor_with_host<'b>(
        &'b self,
        name: &str,
        host: Option<&'b crate::host_tensors::HostTensors>,
    ) -> Result<Option<TensorWithHost<'b>>, crate::host_tensors::HostTensorError> {
        use crate::host_tensors::HostTensorError;
        if let Some((descriptor, bytes)) = self.tensor(name) {
            return Ok(Some((
                descriptor.dtype,
                &descriptor.shape,
                descriptor.layout,
                Cow::Borrowed(bytes),
            )));
        }
        let Some(host) = host else { return Ok(None) };
        let hy4 = matches!(self.manifest.shape, ExecutionShape::Hy4Flash(_));
        if let Some((descriptor, bytes)) = host.get(name) {
            if hy4 && !self.manifest.host_tensors.contains(descriptor) {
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
        let Some((descriptor, ranges)) = host.device(name) else {
            return Ok(None);
        };
        if hy4 && !self.manifest.device_tensors.contains(descriptor) {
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
            if hy4 && sha256(&bytes[start..]) != expected.sha256 {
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

impl<'a> StructurallyValidatedPackage<'a> {
    pub(crate) fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub(crate) fn inline_tensor_by_index(&self, index: usize) -> (&TensorDescriptor, &'a [u8]) {
        let tensor = &self.manifest.tensors[index];
        let start = tensor.offset as usize;
        let end = start + tensor.byte_length as usize;
        (tensor, &self.bytes[start..end])
    }

    pub(crate) fn tensor_metadata_with_host<'b>(
        &'b self,
        name: &str,
        host: Option<&'b crate::host_tensors::HostTensors>,
    ) -> Option<(DType, &'b [NonZeroU64], Layout)> {
        if let Some(descriptor) = self
            .manifest
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
        {
            return Some((descriptor.dtype, &descriptor.shape, descriptor.layout));
        }
        let host = host?;
        if let Some((descriptor, _)) = host.get(name) {
            return Some((
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
            ));
        }
        host.device(name).map(|(descriptor, _)| {
            (
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
            )
        })
    }

    /// Reads one metadata/small tensor, cryptographically verifying its SHA-256
    /// immediately if it is an inline `.qep` tensor.
    pub(crate) fn verified_tensor_with_host<'b>(
        &'b self,
        name: &str,
        host: Option<&'b crate::host_tensors::HostTensors>,
    ) -> Result<Option<TensorWithHost<'b>>, PackageError> {
        if let Some((idx, descriptor)) = self
            .manifest
            .tensors
            .iter()
            .enumerate()
            .find(|(_, tensor)| tensor.name == name)
        {
            let (_, bytes) = self.inline_tensor_by_index(idx);
            let actual = sha256(bytes);
            if actual != descriptor.sha256 {
                return Err(PackageError::HashMismatch(descriptor.name.clone()));
            }
            return Ok(Some((
                descriptor.dtype,
                &descriptor.shape,
                descriptor.layout,
                Cow::Borrowed(bytes),
            )));
        }
        let Some(host) = host else {
            return Ok(None);
        };
        if let Some((descriptor, bytes)) = host.get(name) {
            return Ok(Some((
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
                Cow::Borrowed(bytes),
            )));
        }
        let Some((descriptor, ranges)) = host.device(name) else {
            return Ok(None);
        };
        let mut bytes = Vec::with_capacity(
            ranges.iter().map(|range| range.byte_length).sum::<usize>()
                + descriptor.zero_tail_bytes as usize,
        );
        for (range, expected) in ranges.into_iter().zip(&descriptor.ranges) {
            let start = bytes.len();
            bytes.resize(start + range.byte_length, 0);
            if range
                .file
                .read_exact_at(&mut bytes[start..], range.offset)
                .is_err()
            {
                return Ok(None);
            }
            if sha256(&bytes[start..]) != expected.sha256 {
                return Err(PackageError::HashMismatch(descriptor.name.clone()));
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

    /// Cryptographically verifies every inline tensor whose `verified_mask[i]` is
    /// `false` in parallel using 8-wide AVX2 multi-buffer SHA-256, merges any
    /// mismatch with `prior_mismatch` using lowest-index `.min()` precedence, and
    /// yields a [`ValidatedPackage`] ONLY if every single inline tensor matched.
    pub(crate) fn verify_remaining_and_finalize(
        self,
        verified_mask: &[bool],
        prior_mismatch: Option<usize>,
        max_workers: usize,
    ) -> Result<ValidatedPackage<'a>, PackageError> {
        let tensors = &self.manifest.tensors;
        debug_assert_eq!(verified_mask.len(), tensors.len());
        let bound_init = prior_mismatch.unwrap_or(usize::MAX);
        let mut order: Vec<usize> = (0..tensors.len())
            .filter(|&idx| !verified_mask[idx] && idx < bound_init)
            .collect();
        let remaining_mismatch = if order.is_empty() {
            None
        } else {
            order.sort_by(|&left, &right| {
                tensors[right]
                    .byte_length
                    .cmp(&tensors[left].byte_length)
                    .then_with(|| left.cmp(&right))
            });
            let mut batches: Vec<std::ops::Range<usize>> = Vec::new();
            let mut start = 0usize;
            while start < order.len() {
                let target_len = tensors[order[start]].byte_length;
                let mut end = start + 1;
                while end < order.len()
                    && end - start < 8
                    && tensors[order[end]].byte_length == target_len
                {
                    end += 1;
                }
                batches.push(start..end);
                start = end;
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let earliest_mismatch = std::sync::atomic::AtomicUsize::new(bound_init);
            let workers = std::thread::available_parallelism()
                .map_or(4, usize::from)
                .min(max_workers.max(1))
                .min(batches.len().max(1));
            let bytes = self.bytes;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        let next = &next;
                        let earliest_mismatch = &earliest_mismatch;
                        let order = &order;
                        let batches = &batches;
                        scope.spawn(move || {
                            let mut active_indices = Vec::with_capacity(8);
                            let mut active_slices = Vec::with_capacity(8);
                            let mut local_min: Option<usize> = None;
                            while let Some(batch) =
                                batches.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                            {
                                let bound =
                                    earliest_mismatch.load(std::sync::atomic::Ordering::Acquire);
                                active_indices.clear();
                                active_slices.clear();
                                for &index in &order[batch.clone()] {
                                    if index >= bound {
                                        break;
                                    }
                                    let tensor = &tensors[index];
                                    let t_start = tensor.offset as usize;
                                    let t_end = t_start + tensor.byte_length as usize;
                                    active_indices.push(index);
                                    active_slices.push(&bytes[t_start..t_end]);
                                }
                                if active_slices.is_empty() {
                                    continue;
                                }
                                let digests = crate::sha256_mb::sha256_equal_batch(&active_slices);
                                for (index, actual) in active_indices.iter().copied().zip(digests) {
                                    if actual != tensors[index].sha256 {
                                        earliest_mismatch
                                            .fetch_min(index, std::sync::atomic::Ordering::AcqRel);
                                        local_min =
                                            Some(local_min.map_or(index, |prev| prev.min(index)));
                                        break;
                                    }
                                }
                            }
                            local_min
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .filter_map(|handle| handle.join().expect("hash worker panicked"))
                    .min()
            })
        };
        let mismatch = match (prior_mismatch, remaining_mismatch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(index) = mismatch {
            return Err(PackageError::HashMismatch(tensors[index].name.clone()));
        }
        Ok(ValidatedPackage {
            manifest: self.manifest,
            bytes: self.bytes,
        })
    }
}

fn expect_fields(fields: &[&str], expected: usize, line: usize) -> Result<(), PackageError> {
    if fields.len() == expected {
        Ok(())
    } else {
        Err(PackageError::MalformedLine {
            line,
            reason: "wrong field count",
        })
    }
}

fn parse_number<T: std::str::FromStr>(value: &str, line: usize) -> Result<T, PackageError> {
    value.parse().map_err(|_| PackageError::MalformedLine {
        line,
        reason: "invalid number",
    })
}

fn parse_shape(value: &str, line: usize) -> Result<Vec<NonZeroU64>, PackageError> {
    let dimensions: Result<Vec<_>, _> = value
        .split(',')
        .map(|dimension| {
            dimension
                .parse::<NonZeroU64>()
                .map_err(|_| PackageError::MalformedLine {
                    line,
                    reason: "dimensions must be positive integers",
                })
        })
        .collect();
    let dimensions = dimensions?;
    if dimensions.is_empty() || dimensions.len() > 8 {
        return Err(PackageError::MalformedLine {
            line,
            reason: "shape rank must be within 1..=8",
        });
    }
    Ok(dimensions)
}

fn parse_layout(value: &str) -> Result<Layout, PackageError> {
    Layout::parse(value)
}

fn ensure_unique<'a>(
    values: impl Iterator<Item = &'a str>,
    kind: &'static str,
) -> Result<HashSet<&'a str>, PackageError> {
    let mut names = HashSet::new();
    for name in values {
        if !names.insert(name) {
            return Err(PackageError::DuplicateName {
                kind,
                name: name.to_owned(),
            });
        }
    }
    Ok(names)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PackageError {
    UnknownVersion(String),
    NonUtf8Manifest,
    MissingEnd,
    MalformedLine {
        line: usize,
        reason: &'static str,
    },
    MissingRecord(&'static str),
    DuplicateRecord(String),
    DuplicateName {
        kind: &'static str,
        name: String,
    },
    UnknownRecord(String),
    UnknownDType(String),
    UnknownLayout(String),
    UnsupportedAlignment(u64),
    InvalidExecutionShape(String),
    InvalidTolerance(String),
    MissingState(String),
    MissingTolerance(String),
    MissingProvenance(String),
    UnknownProvenanceTensor(String),
    MissingTensors {
        declared: u64,
        actual: u64,
    },
    InvalidShape(String),
    LayoutDTypeMismatch(String),
    ByteLengthMismatch {
        tensor: String,
        expected: u64,
        declared: u64,
    },
    MisalignedOffset {
        tensor: String,
        offset: u64,
    },
    MisalignedDeviceRange(String),
    TensorInHeader(String),
    TensorOutOfBounds(String),
    OverlappingTensors {
        first: String,
        second: String,
    },
    FileSizeMismatch {
        declared: u64,
        actual: u64,
    },
    HashMismatch(String),
}

impl fmt::Display for PackageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVersion(version) => {
                write!(formatter, "unknown package version: {version}")
            }
            Self::NonUtf8Manifest => write!(formatter, "manifest is not UTF-8/ASCII"),
            Self::MissingEnd => write!(formatter, "manifest has no end record"),
            Self::MalformedLine { line, reason } => {
                write!(formatter, "malformed manifest line {line}: {reason}")
            }
            Self::MissingRecord(record) => write!(formatter, "missing {record} record"),
            Self::DuplicateRecord(record) => write!(formatter, "duplicate {record} record"),
            Self::DuplicateName { kind, name } => {
                write!(formatter, "duplicate {kind} name: {name}")
            }
            Self::UnknownRecord(record) => write!(formatter, "unknown record: {record}"),
            Self::UnknownDType(dtype) => write!(formatter, "unknown dtype: {dtype}"),
            Self::UnknownLayout(layout) => write!(formatter, "unknown layout: {layout}"),
            Self::UnsupportedAlignment(alignment) => {
                write!(formatter, "unsupported tensor alignment: {alignment}")
            }
            Self::InvalidExecutionShape(reason) => {
                write!(formatter, "invalid execution shape: {reason}")
            }
            Self::InvalidTolerance(name) => write!(formatter, "invalid tolerance: {name}"),
            Self::MissingState(name) => write!(formatter, "missing state buffer: {name}"),
            Self::MissingTolerance(name) => write!(formatter, "missing tolerance: {name}"),
            Self::MissingProvenance(tensor) => {
                write!(formatter, "missing provenance for tensor: {tensor}")
            }
            Self::UnknownProvenanceTensor(tensor) => {
                write!(formatter, "provenance references unknown tensor: {tensor}")
            }
            Self::MissingTensors { declared, actual } => write!(
                formatter,
                "tensor count mismatch: declared {declared}, found {actual}"
            ),
            Self::InvalidShape(tensor) => write!(formatter, "shape overflows: {tensor}"),
            Self::LayoutDTypeMismatch(tensor) => {
                write!(formatter, "layout and dtype disagree: {tensor}")
            }
            Self::ByteLengthMismatch {
                tensor,
                expected,
                declared,
            } => write!(
                formatter,
                "byte length mismatch for {tensor}: expected {expected}, declared {declared}"
            ),
            Self::MisalignedOffset { tensor, offset } => {
                write!(formatter, "misaligned offset {offset} for {tensor}")
            }
            Self::MisalignedDeviceRange(tensor) => {
                write!(
                    formatter,
                    "device range length is not dtype-aligned for {tensor}"
                )
            }
            Self::TensorInHeader(tensor) => {
                write!(formatter, "tensor starts in manifest: {tensor}")
            }
            Self::TensorOutOfBounds(tensor) => {
                write!(formatter, "tensor is out of bounds: {tensor}")
            }
            Self::OverlappingTensors { first, second } => {
                write!(formatter, "tensors overlap: {first} and {second}")
            }
            Self::FileSizeMismatch { declared, actual } => write!(
                formatter,
                "file size mismatch: declared {declared}, actual {actual}"
            ),
            Self::HashMismatch(tensor) => write!(formatter, "SHA-256 mismatch: {tensor}"),
        }
    }
}

impl Error for PackageError {}

pub(crate) fn sha256(bytes: &[u8]) -> Sha256 {
    Sha256(crate::fast_sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256(b"abc"),
            Sha256::parse(
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                0,
            )
            .unwrap()
        );
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            Sha256::parse(
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
                0,
            )
            .unwrap()
        );
    }

    fn build_inline_package(tensors: &[(&str, Vec<u8>, Option<Sha256>)]) -> Vec<u8> {
        let zero_hash = Sha256::from_bytes([0u8; 32]).hex();
        let align = TENSOR_ALIGNMENT as usize;
        // First pass: estimate header length generously, align payload start to 256 bytes.
        let data_offset = 16 * 1024usize;
        let mut records = Vec::with_capacity(tensors.len());
        let mut cursor = data_offset;
        for (name, bytes, override_hash) in tensors {
            let digest = override_hash.unwrap_or_else(|| sha256(bytes));
            records.push((name, cursor, bytes.len(), digest));
            cursor += bytes.len().div_ceil(align) * align;
        }
        let total_bytes = cursor;

        let mut manifest = String::new();
        manifest.push_str(FORMAT_VERSION);
        manifest.push('\n');
        manifest.push_str("model synthetic-test\n");
        manifest.push_str(&format!("config_sha256 {zero_hash}\n"));
        manifest.push_str(&format!("checkpoint shard-0.safetensors {zero_hash}\n"));
        manifest.push_str(&format!("kernel test_kernel sm80 {zero_hash}\n"));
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
        manifest.push_str(&format!("tensor_count {}\n", tensors.len()));
        for (name, offset, len, digest) in &records {
            manifest.push_str(&format!(
                "tensor {name} u8 {len} row-major {offset} {len} {}\n",
                digest.hex()
            ));
        }
        for (name, _, _, _) in &records {
            manifest.push_str(&format!("provenance {name} copy {name}\n"));
        }
        manifest.push_str("end\n");
        assert!(
            manifest.len() <= data_offset,
            "manifest exceeded reserved header size"
        );

        let mut package = manifest.into_bytes();
        package.resize(total_bytes, 0);
        for ((_, bytes, _), (_, offset, _, _)) in tensors.iter().zip(&records) {
            package[*offset..*offset + bytes.len()].copy_from_slice(bytes);
        }
        package
    }

    #[test]
    fn serial_and_parallel_validation_agree_and_report_the_first_corrupt_tensor() {
        let names: Vec<_> = (0..18).map(|i| format!("tensor.{i:02}")).collect();
        let mut tensors: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                (
                    name.as_str(),
                    vec![i as u8; if i == 17 { 4096 } else { 256 }],
                    None,
                )
            })
            .collect();
        let good = build_inline_package(&tensors);
        for i in [4, 12, 17] {
            tensors[i].2 = Some(Sha256::from_bytes([0; 32]));
        }
        let corrupt = build_inline_package(&tensors);
        for workers in [1, 2, 4, usize::MAX] {
            let validated = ExecutionPackage::parse(&good)
                .unwrap()
                .validate_with_max_workers(workers)
                .unwrap();
            for (name, data, _) in &tensors {
                assert_eq!(validated.tensor(name).unwrap().1, data);
            }
            let bad = ExecutionPackage::parse(&corrupt)
                .unwrap()
                .validate_with_max_workers(workers);
            assert_eq!(
                bad.err(),
                Some(PackageError::HashMismatch(names[4].clone()))
            );
        }
    }
}
