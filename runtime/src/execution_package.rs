use std::borrow::Cow;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::os::unix::fs::FileExt;

pub const FORMAT_VERSION: &str = "sm80-exec/v2";
pub const TENSOR_ALIGNMENT: u64 = 256;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Sha256([u8; 32]);

impl Sha256 {
    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[cfg(test)]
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
        if min == 0 || min > max || max > 16 {
            return Err(PackageError::InvalidExecutionShape(
                "batch must be within 1..=16".to_owned(),
            ));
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
}

impl ExecutionShape {
    /// The layer range of a `gdn_decode` or `hybrid_decode` package.
    pub fn layer_range(self) -> Option<GdnDecodeShape> {
        match self {
            Self::GdnDecode(shape) | Self::HybridDecode(shape) => Some(shape),
            Self::QsaDecode(_) => None,
        }
    }

    fn required_states(self) -> &'static [&'static str] {
        match self {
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
}

pub struct ValidatedPackage<'a> {
    manifest: Manifest,
    bytes: &'a [u8],
}

pub type TensorWithHost<'a> = (DType, &'a [NonZeroU64], Layout, Cow<'a, [u8]>);

impl<'a> ExecutionPackage<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, PackageError> {
        let marker = b"end\n";
        let header_bytes = bytes
            .windows(marker.len())
            .position(|window| window == marker)
            .map(|position| position + marker.len())
            .ok_or(PackageError::MissingEnd)?;
        let text = std::str::from_utf8(&bytes[..header_bytes])
            .map_err(|_| PackageError::NonUtf8Manifest)?;
        if !text.is_ascii() {
            return Err(PackageError::NonUtf8Manifest);
        }
        let mut lines = text.lines().enumerate();
        match lines.next() {
            Some((_, FORMAT_VERSION)) => {}
            Some((_, version)) => return Err(PackageError::UnknownVersion(version.to_owned())),
            None => return Err(PackageError::UnknownVersion(String::new())),
        }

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
                    expect_fields(&fields, 6, line_number)?;
                    let kind = fields[1];
                    if !matches!(kind, "gdn_decode" | "qsa_decode" | "hybrid_decode") {
                        return Err(PackageError::InvalidExecutionShape(kind.to_owned()));
                    }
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
                        layout: parse_layout(fields[4])?,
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
                        layout: parse_layout(fields[4])?,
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
                        layout: parse_layout(fields[4])?,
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
                        shape: parse_shape(fields[3], line_number)?,
                        layout: parse_layout(fields[4])?,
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
        if alignment.is_none() {
            return Err(PackageError::MissingRecord("alignment"));
        }
        Ok(Self {
            manifest,
            bytes,
            header_bytes,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn validate(self) -> Result<ValidatedPackage<'a>, PackageError> {
        if self.manifest.file_bytes != self.bytes.len() as u64 {
            return Err(PackageError::FileSizeMismatch {
                declared: self.manifest.file_bytes,
                actual: self.bytes.len() as u64,
            });
        }
        if self.manifest.model.checkpoint_shards.is_empty() {
            return Err(PackageError::MissingRecord("checkpoint"));
        }
        if self.manifest.kernels.is_empty() {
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
        ensure_unique(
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
        ensure_unique(
            self.manifest
                .provenance
                .iter()
                .map(|provenance| provenance.tensor.as_str()),
            "provenance",
        )?;
        for provenance in &self.manifest.provenance {
            if !self
                .manifest
                .tensors
                .iter()
                .any(|tensor| tensor.name == provenance.tensor)
                && !self
                    .manifest
                    .host_tensors
                    .iter()
                    .any(|tensor| tensor.name == provenance.tensor)
                && !self
                    .manifest
                    .device_tensors
                    .iter()
                    .any(|tensor| tensor.name == provenance.tensor)
            {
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
            if !self
                .manifest
                .provenance
                .iter()
                .any(|provenance| &provenance.tensor == name)
            {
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
        if self.manifest.declared_tensor_count == 0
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
        // Hash in parallel: a 24-layer package is ~36 GiB (about 2 minutes on one core).
        let next = std::sync::atomic::AtomicUsize::new(0);
        let tensors = &self.manifest.tensors;
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(tensors.len().max(1));
        let bytes = self.bytes;
        let mismatch = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut first = None;
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(tensor) = tensors.get(index) else {
                                return first;
                            };
                            let start = tensor.offset as usize;
                            let end = start + tensor.byte_length as usize;
                            if first.is_none() && sha256(&bytes[start..end]) != tensor.sha256 {
                                first = Some(index);
                            }
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().expect("hash worker panicked"))
                .min()
        });
        if let Some(index) = mismatch {
            return Err(PackageError::HashMismatch(tensors[index].name.clone()));
        }
        Ok(ValidatedPackage {
            manifest: self.manifest,
            bytes: self.bytes,
        })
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
        if let Some((descriptor, bytes)) = self.tensor(name) {
            return Some((
                descriptor.dtype,
                &descriptor.shape,
                descriptor.layout,
                Cow::Borrowed(bytes),
            ));
        }
        let host = host?;
        if let Some((descriptor, bytes)) = host.get(name) {
            return Some((
                descriptor.dtype,
                descriptor.shape.as_slice(),
                descriptor.layout,
                Cow::Borrowed(bytes),
            ));
        }
        let (descriptor, ranges) = host.device(name)?;
        let mut bytes = Vec::with_capacity(
            ranges.iter().map(|range| range.byte_length).sum::<usize>()
                + descriptor.zero_tail_bytes as usize,
        );
        for range in ranges {
            let start = bytes.len();
            bytes.resize(start + range.byte_length, 0);
            range
                .file
                .read_exact_at(&mut bytes[start..], range.offset)
                .ok()?;
        }
        bytes.resize(bytes.len() + descriptor.zero_tail_bytes as usize, 0);
        Some((
            descriptor.dtype,
            descriptor.shape.as_slice(),
            descriptor.layout,
            Cow::Owned(bytes),
        ))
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
) -> Result<(), PackageError> {
    let mut names = HashSet::new();
    for name in values {
        if !names.insert(name) {
            return Err(PackageError::DuplicateName {
                kind,
                name: name.to_owned(),
            });
        }
    }
    Ok(())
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
    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    fn compress(mut state: [u32; 8], block: &[u8]) -> [u32; 8] {
        debug_assert_eq!(block.len(), 64);
        let mut schedule = [0_u32; 64];
        for (index, word) in schedule.iter_mut().take(16).enumerate() {
            let offset = index * 4;
            *word = u32::from_be_bytes([
                block[offset],
                block[offset + 1],
                block[offset + 2],
                block[offset + 3],
            ]);
        }
        for index in 16..64 {
            let x = schedule[index - 15];
            let y = schedule[index - 2];
            let sigma0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let sigma1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(sigma0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(sigma1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(sum1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(schedule[index]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = sum0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (target, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *target = target.wrapping_add(value);
        }
        state
    }

    let mut state = INITIAL;
    let (chunks, remainder) = bytes.as_chunks::<64>();
    for chunk in chunks {
        state = compress(state, chunk);
    }
    let mut final_blocks = [0_u8; 128];
    final_blocks[..remainder.len()].copy_from_slice(remainder);
    final_blocks[remainder.len()] = 0x80;
    let padding = if remainder.len() < 56 { 64 } else { 128 };
    final_blocks[padding - 8..padding]
        .copy_from_slice(&(bytes.len() as u64).wrapping_mul(8).to_be_bytes());
    for chunk in final_blocks[..padding].as_chunks::<64>().0 {
        state = compress(state, chunk);
    }
    let mut digest = [0_u8; 32];
    for (chunk, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    Sha256(digest)
}

#[cfg(test)]
mod tests {
    use super::{Sha256, sha256};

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
}
