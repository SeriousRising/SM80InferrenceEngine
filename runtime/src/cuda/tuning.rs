use std::collections::HashMap;

use serde_json::{Value, json};

use super::{CudaError, Result};

pub const CUBLAS_TUNING_FORMAT: &str = "sm80-cublaslt-tuning/v1";
pub const CUBLAS_ALGORITHM_BYTES: usize = 64;
pub const REDUCTION_NONE: u32 = 0;
pub const REDUCTION_COMPUTE_TYPE: u32 = 2;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CublasShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl CublasShape {
    pub const fn new(m: u32, n: u32, k: u32) -> Self {
        Self { m, n, k }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CublasAlgorithm {
    pub bytes: [u8; CUBLAS_ALGORITHM_BYTES],
    pub heuristic_index: u32,
    pub id: i32,
    pub tile_id: u32,
    pub stages_id: u32,
    pub split_k: u32,
    pub reduction_scheme: u32,
    pub workspace_bytes: usize,
}

impl CublasAlgorithm {
    pub fn blob_hex(&self) -> String {
        self.bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn parse_blob(text: &str) -> Result<[u8; CUBLAS_ALGORITHM_BYTES]> {
        if text.len() != CUBLAS_ALGORITHM_BYTES * 2 || !text.is_ascii() {
            return Err(tuning_error(
                "entry algo must contain 128 hexadecimal characters",
            ));
        }
        let mut bytes = [0; CUBLAS_ALGORITHM_BYTES];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).map_err(|_| {
                tuning_error("entry algo must be lowercase or uppercase hexadecimal")
            })?;
        }
        Ok(bytes)
    }

    fn validate(&self) -> Result<()> {
        if !matches!(
            self.reduction_scheme,
            REDUCTION_NONE | REDUCTION_COMPUTE_TYPE
        ) {
            return Err(tuning_error(
                "entry reduction_scheme must be 0 (none) or 2 (FP32 workspace); atomic and output-type reductions are not accepted",
            ));
        }
        if self.split_k == 0 {
            return Err(tuning_error("entry split_k must be positive"));
        }
        if self.split_k == 1 && self.reduction_scheme != REDUCTION_NONE {
            return Err(tuning_error("entry split_k=1 requires reduction_scheme=0"));
        }
        if self.split_k > 1 && self.reduction_scheme != REDUCTION_COMPUTE_TYPE {
            return Err(tuning_error(
                "entry split_k>1 requires reduction_scheme=2 (FP32 workspace)",
            ));
        }
        Ok(())
    }

    fn to_json(&self) -> Value {
        json!({
            "algo": self.blob_hex(),
            "heuristic_index": self.heuristic_index,
            "id": self.id,
            "tile_id": self.tile_id,
            "stages_id": self.stages_id,
            "split_k": self.split_k,
            "reduction_scheme": self.reduction_scheme,
            "workspace_bytes": self.workspace_bytes,
        })
    }

    fn parse(value: &Value) -> Result<Self> {
        let u32_field = |key: &str| -> Result<u32> {
            value
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|number| u32::try_from(number).ok())
                .ok_or_else(|| tuning_error(&format!("entry {key} must be a u32")))
        };
        let algorithm = Self {
            bytes: Self::parse_blob(
                value
                    .get("algo")
                    .and_then(Value::as_str)
                    .ok_or_else(|| tuning_error("entry algo must be a string"))?,
            )?,
            heuristic_index: u32_field("heuristic_index")?,
            id: value
                .get("id")
                .and_then(Value::as_i64)
                .and_then(|number| i32::try_from(number).ok())
                .ok_or_else(|| tuning_error("entry id must be an i32"))?,
            tile_id: u32_field("tile_id")?,
            stages_id: u32_field("stages_id")?,
            split_k: u32_field("split_k")?,
            reduction_scheme: u32_field("reduction_scheme")?,
            workspace_bytes: value
                .get("workspace_bytes")
                .and_then(Value::as_u64)
                .and_then(|number| usize::try_from(number).ok())
                .ok_or_else(|| tuning_error("entry workspace_bytes must fit usize"))?,
        };
        algorithm.validate()?;
        Ok(algorithm)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CublasTuningEntry {
    pub shape: CublasShape,
    pub algorithm: CublasAlgorithm,
    pub median_seconds: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CublasMeasurement {
    pub shape: CublasShape,
    pub algorithm: CublasAlgorithm,
    pub median_seconds: f64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CublasTuningMetadata {
    pub cublaslt_version: u64,
    pub compute_capability_major: u32,
    pub compute_capability_minor: u32,
    pub device_name: String,
}

impl CublasTuningMetadata {
    fn parse(root: &Value) -> Result<Self> {
        let unsigned = |key: &str, positive: bool| -> Result<u64> {
            root.get(key)
                .and_then(Value::as_u64)
                .filter(|value| !positive || *value > 0)
                .ok_or_else(|| {
                    tuning_error(&format!(
                        "{key} must be a {}u64",
                        if positive { "positive " } else { "" }
                    ))
                })
        };
        Ok(Self {
            cublaslt_version: unsigned("cublaslt_version", true)?,
            compute_capability_major: u32::try_from(unsigned("compute_capability_major", true)?)
                .map_err(|_| tuning_error("compute_capability_major must be a positive u32"))?,
            compute_capability_minor: u32::try_from(unsigned("compute_capability_minor", false)?)
                .map_err(|_| {
                tuning_error("compute_capability_minor must be a u32")
            })?,
            device_name: root
                .get("device_name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| tuning_error("device_name must be a nonempty string"))?
                .to_owned(),
        })
    }

    fn validate(&self, current: &Self) -> Result<()> {
        if self == current {
            return Ok(());
        }
        Err(tuning_error(&format!(
            "environment mismatch: table used cuBLASLt {}, SM {}.{}, {:?}; current environment is cuBLASLt {}, SM {}.{}, {:?}; re-tune for this library and GPU",
            self.cublaslt_version,
            self.compute_capability_major,
            self.compute_capability_minor,
            self.device_name,
            current.cublaslt_version,
            current.compute_capability_major,
            current.compute_capability_minor,
            current.device_name,
        )))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CublasTuning {
    pub metadata: CublasTuningMetadata,
    pub entries: Vec<CublasTuningEntry>,
    pub measurements: Vec<CublasMeasurement>,
}

impl CublasTuning {
    pub fn new(metadata: CublasTuningMetadata) -> Self {
        Self {
            metadata,
            entries: Vec::new(),
            measurements: Vec::new(),
        }
    }

    pub fn select(&self, shape: CublasShape) -> Option<&CublasAlgorithm> {
        self.entries
            .iter()
            .find(|entry| entry.shape == shape)
            .map(|entry| &entry.algorithm)
    }

    pub fn validate_metadata(&self, current: &CublasTuningMetadata) -> Result<()> {
        self.metadata.validate(current)
    }

    pub fn merge(&mut self, other: Self) -> Result<()> {
        self.metadata.validate(&other.metadata)?;
        for entry in other.entries {
            self.entries.retain(|current| current.shape != entry.shape);
            self.entries.push(entry);
        }
        self.entries
            .sort_by_key(|entry| (entry.shape.n, entry.shape.k, entry.shape.m));
        self.measurements.extend(other.measurements);
        Ok(())
    }

    pub fn parse(text: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(text).map_err(|source| tuning_error(&source.to_string()))?;
        if root.get("format").and_then(Value::as_str) != Some(CUBLAS_TUNING_FORMAT) {
            return Err(tuning_error("unsupported cuBLASLt tuning table format"));
        }
        let metadata = CublasTuningMetadata::parse(&root)?;
        let entries = root
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| tuning_error("entries must be an array"))?;
        let mut seen = HashMap::new();
        let mut parsed = Vec::with_capacity(entries.len());
        for entry in entries {
            let dimension = |key: &str| -> Result<u32> {
                entry
                    .get(key)
                    .and_then(Value::as_u64)
                    .and_then(|number| u32::try_from(number).ok())
                    .filter(|number| *number > 0)
                    .ok_or_else(|| tuning_error(&format!("entry {key} must be a positive u32")))
            };
            let shape = CublasShape::new(dimension("m")?, dimension("n")?, dimension("k")?);
            for (key, expected) in [
                ("trans_a", "T"),
                ("trans_b", "N"),
                ("a_dtype", "bf16"),
                ("b_dtype", "bf16"),
                ("c_dtype", "bf16"),
                ("d_dtype", "bf16"),
                ("compute_type", "f32"),
                ("scale_type", "f32"),
            ] {
                if entry.get(key).and_then(Value::as_str) != Some(expected) {
                    return Err(tuning_error(&format!(
                        "entry {key} must be {expected:?} for this wrapper"
                    )));
                }
            }
            if seen.insert(shape, ()).is_some() {
                return Err(tuning_error("duplicate (m, n, k) entry"));
            }
            let algorithm = CublasAlgorithm::parse(entry)?;
            let median_seconds = entry
                .get("median_ms")
                .and_then(Value::as_f64)
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                .map(|milliseconds| milliseconds / 1000.0)
                .ok_or_else(|| tuning_error("entry median_ms must be finite and positive"))?;
            parsed.push(CublasTuningEntry {
                shape,
                algorithm,
                median_seconds,
            });
        }
        let mut measurements = Vec::new();
        if let Some(value) = root.get("measurements") {
            let values = value
                .as_array()
                .ok_or_else(|| tuning_error("measurements must be an array"))?;
            measurements.reserve(values.len());
            for measurement in values {
                let dimension = |key: &str| -> Result<u32> {
                    measurement
                        .get(key)
                        .and_then(Value::as_u64)
                        .and_then(|number| u32::try_from(number).ok())
                        .filter(|number| *number > 0)
                        .ok_or_else(|| {
                            tuning_error(&format!("measurement {key} must be a positive u32"))
                        })
                };
                let shape = CublasShape::new(dimension("m")?, dimension("n")?, dimension("k")?);
                let algorithm = CublasAlgorithm::parse(measurement)?;
                let median_seconds = measurement
                    .get("median_ms")
                    .and_then(Value::as_f64)
                    .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                    .map(|milliseconds| milliseconds / 1000.0)
                    .ok_or_else(|| {
                        tuning_error("measurement median_ms must be finite and positive")
                    })?;
                measurements.push(CublasMeasurement {
                    shape,
                    algorithm,
                    median_seconds,
                });
            }
        }
        Ok(Self {
            metadata,
            entries: parsed,
            measurements,
        })
    }

    pub fn to_json(&self) -> String {
        let measurement = |measurement: &CublasMeasurement| {
            let mut value = json!({
                "m": measurement.shape.m,
                "n": measurement.shape.n,
                "k": measurement.shape.k,
                "median_ms": measurement.median_seconds * 1000.0,
            });
            value.as_object_mut().expect("measurement object").extend(
                measurement
                    .algorithm
                    .to_json()
                    .as_object()
                    .expect("algorithm object")
                    .clone(),
            );
            value
        };
        let entry = |entry: &CublasTuningEntry| {
            let mut value = json!({
                "m": entry.shape.m,
                "n": entry.shape.n,
                "k": entry.shape.k,
                "trans_a": "T",
                "trans_b": "N",
                "a_dtype": "bf16",
                "b_dtype": "bf16",
                "c_dtype": "bf16",
                "d_dtype": "bf16",
                "compute_type": "f32",
                "scale_type": "f32",
                "median_ms": entry.median_seconds * 1000.0,
            });
            value.as_object_mut().expect("entry object").extend(
                entry
                    .algorithm
                    .to_json()
                    .as_object()
                    .expect("algorithm object")
                    .clone(),
            );
            value
        };
        serde_json::to_string_pretty(&json!({
            "format": CUBLAS_TUNING_FORMAT,
            "cublaslt_version": self.metadata.cublaslt_version,
            "compute_capability_major": self.metadata.compute_capability_major,
            "compute_capability_minor": self.metadata.compute_capability_minor,
            "device_name": self.metadata.device_name,
            "layout": "row-major Y[M,N] = X[M,K] * W[N,K]^T; FP32 accumulation",
            "deterministic_reductions": [REDUCTION_NONE, REDUCTION_COMPUTE_TYPE],
            "entries": self.entries.iter().map(entry).collect::<Vec<_>>(),
            "measurements": self.measurements.iter().map(measurement).collect::<Vec<_>>(),
        }))
        .expect("JSON values serialize")
            + "\n"
    }
}

fn tuning_error(message: &str) -> CudaError {
    CudaError::Tuning(message.to_owned())
}
