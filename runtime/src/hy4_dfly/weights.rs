use super::super::weights::{Matrix, MatrixData};
use super::{HIDDEN, VOCAB};
use crate::execution_package::hy4::{Part, ReferencePackage};
use crate::execution_package::{DType, ExecutionShape, sha256};
use crate::host_tensors::MappedFile;
use crate::hy4_startup as startup;
use crate::reference::decode_bf16;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

struct Field {
    dtype: DType,
    shape: Vec<usize>,
    range: Range<usize>,
}

pub(super) struct DraftWeights {
    shard: MappedFile,
    fields: BTreeMap<String, Field>,
    embedding: Range<usize>,
    head: Range<usize>,
}

impl DraftWeights {
    pub(super) fn tensors(&self) -> impl Iterator<Item = (&str, DType, &[usize], &[u8])> {
        self.fields.iter().map(|(key, f)| {
            (
                key.as_str(),
                f.dtype,
                f.shape.as_slice(),
                &self.shard.bytes()[f.range.clone()],
            )
        })
    }
    pub fn load(package: &Path, digest: &str, checkpoint: &Path) -> Result<Self, String> {
        let open =
            |path: &Path| MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()));
        let manifest = open(package)?;
        let package = ReferencePackage::validate_package(manifest.bytes(), digest)
            .map_err(|e| e.to_string())?;
        let m = package.manifest();
        if !matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == Part::Dfly2) {
            return Err("expected the pinned Hy4 DFly2 package".into());
        }
        let [source] = m.model.checkpoint_shards.as_slice() else {
            return Err("expected the single Hy4 DFly2 checkpoint shard".into());
        };
        let path = checkpoint.join(&source.name);
        let shard = open(&path)?;
        // The complete-shard pin authenticates the two shared matrices, which
        // belong to the target rank packages and have no entries in the draft package.
        let bytes = shard.bytes();
        if startup::timed("dfly_shard_mmap_sha", || sha256(bytes)) != source.sha256 {
            return Err(format!("Hy4 checkpoint SHA-256 mismatch: {}", source.name));
        }
        startup::verified("dfly_whole_shard_mmap_sha", &path, bytes.len() as u64);
        let mut fields = BTreeMap::new();
        for desc in &m.device_tensors {
            let [r] = desc.ranges.as_slice() else {
                return Err(format!("split draft tensor {}", desc.name));
            };
            let start = usize::try_from(r.offset).map_err(|_| "invalid draft tensor offset")?;
            let size = usize::try_from(r.byte_length).map_err(|_| "invalid draft tensor size")?;
            let range = start
                ..start
                    .checked_add(size)
                    .ok_or("draft tensor extent overflow")?;
            let data = bytes
                .get(range.clone())
                .ok_or("draft tensor outside checkpoint")?;
            if r.file != source.name
                || startup::timed("dfly_range_mmap_sha", || sha256(data)) != r.sha256
            {
                return Err(format!("invalid pinned source for {}", desc.name));
            }
            startup::verified("dfly_range_mmap_sha", &path, data.len() as u64);
            let key = desc
                .name
                .strip_prefix("model.dfly_layers.")
                .ok_or("invalid draft parameter name")?;
            fields.insert(
                key.to_owned(),
                Field {
                    dtype: desc.dtype,
                    shape: desc.shape.iter().map(|n| n.get() as usize).collect(),
                    range,
                },
            );
        }
        let (embedding, head) = vocab_ranges(bytes)?;
        Ok(Self {
            shard,
            fields,
            embedding,
            head,
        })
    }

    fn array(&self, key: &str, dtype: DType, shape: &[usize]) -> Result<&[u8], String> {
        let f = self
            .fields
            .get(key)
            .ok_or_else(|| format!("missing draft weight {key}"))?;
        if f.dtype != dtype || f.shape != shape {
            return Err(format!(
                "expected {key} to have {dtype:?} shape {shape:?}, found {:?} {:?}",
                f.dtype, f.shape
            ));
        }
        Ok(&self.shard.bytes()[f.range.clone()])
    }

    pub fn vector(&self, key: &str, n: usize) -> Result<Vec<f32>, String> {
        Ok(bf16_row(self.array(key, DType::Bf16, &[n])?))
    }

    pub fn matrix(&self, key: &str, n: usize, k: usize) -> Result<Matrix<'_>, String> {
        let name = format!("{key}.weight");
        let dtype = self
            .fields
            .get(&name)
            .ok_or_else(|| format!("missing draft matrix {name}"))?
            .dtype;
        let data = match dtype {
            DType::Bf16 => MatrixData::Bf16(self.array(&name, dtype, &[n, k])?),
            DType::Fp8E4m3 => MatrixData::BlockFp8 {
                codes: self.array(&name, dtype, &[n, k])?,
                scales: self.array(
                    &format!("{name}_scale_inv"),
                    DType::F32,
                    &[n.div_ceil(128), k.div_ceil(128)],
                )?,
            },
            DType::U8 if k.is_multiple_of(16) => MatrixData::Nvfp4 {
                codes: self.array(&name, dtype, &[n, k / 2])?,
                blocks: self.array(&format!("{name}_scale"), DType::Fp8E4m3, &[n, k / 16])?,
                global: f32::from_le_bytes(
                    self.array(&format!("{name}_scale_2"), DType::F32, &[])?
                        .try_into()
                        .unwrap(),
                ),
            },
            other => return Err(format!("unsupported {other:?} draft matrix {name}")),
        };
        Ok(Matrix { n, k, data })
    }

    /// Decode just one host-resident BF16 row. The rank-1 Math uploads its
    /// fused/projection input on its own stream, including each new predecessor.
    pub fn embed(&self, id: i32) -> Result<Vec<f32>, String> {
        Ok(bf16_row(self.embedding_row(id)?))
    }

    pub(super) fn embedding_row(&self, id: i32) -> Result<&[u8], String> {
        let id = usize::try_from(id)
            .ok()
            .filter(|i| *i < VOCAB)
            .ok_or("draft embedding ID outside vocabulary")?;
        let start = self.embedding.start + id * HIDDEN * 2;
        Ok(&self.shard.bytes()[start..start + HIDDEN * 2])
    }

    pub(super) fn embedding_bytes(&self) -> &[u8] {
        &self.shard.bytes()[self.embedding.clone()]
    }

    pub(super) fn head_bytes(&self) -> &[u8] {
        &self.shard.bytes()[self.head.clone()]
    }

    pub fn head(&self) -> Matrix<'_> {
        Matrix {
            n: VOCAB,
            k: HIDDEN,
            data: MatrixData::Bf16(self.head_bytes()),
        }
    }
}

fn bf16_row(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| decode_bf16(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn vocab_ranges(bytes: &[u8]) -> Result<(Range<usize>, Range<usize>), String> {
    let len = u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or("missing checkpoint header")?
            .try_into()
            .unwrap(),
    );
    let len = usize::try_from(len)
        .ok()
        .filter(|n| *n <= 8 << 20)
        .ok_or("invalid checkpoint header size")?;
    let base = 8 + len;
    let header: Value =
        serde_json::from_slice(bytes.get(8..base).ok_or("truncated checkpoint header")?)
            .map_err(|e| e.to_string())?;
    let extent = |name: &str| -> Result<Range<usize>, String> {
        let field = &header[name];
        if field["dtype"] != "BF16" || field["shape"] != json!([VOCAB, HIDDEN]) {
            return Err(format!("invalid shared BF16 matrix {name}"));
        }
        let offset = |i: usize| {
            field["data_offsets"][i]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .and_then(|n| base.checked_add(n))
                .ok_or("invalid shared matrix offset")
        };
        let range = offset(0)?..offset(1)?;
        if bytes
            .get(range.clone())
            .is_none_or(|b| b.len() != VOCAB * HIDDEN * 2)
        {
            return Err(format!("invalid shared matrix extent {name}"));
        }
        Ok(range)
    };
    Ok((
        extent("model.embed_tokens.weight")?,
        extent("lm_head.weight")?,
    ))
}
