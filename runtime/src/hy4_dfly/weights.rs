use super::super::weights::{Matrix, MatrixData};
use super::{HIDDEN, VOCAB};
use crate::execution_package::hy4::{Part, ReferencePackage};
use crate::execution_package::{DType, ExecutionShape, Sha256, sha256};
use crate::host_tensors::MappedFile;
use crate::hy4_startup as startup;
use crate::reference::decode_bf16;
use crate::sha256_mb::sha256_equal_batch;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const DFLY_RANGE_VERIFY_MAX_WORKERS: usize = 4;
const DFLY_RANGE_VERIFY_MAX_BATCH: usize = 8;

struct Field {
    dtype: DType,
    shape: Vec<usize>,
    range: Range<usize>,
}

struct RangeCheck<'a> {
    error_message: String,
    data: &'a [u8],
    expected: Sha256,
}

/// Verifies a slice of `(data, expected_sha256)` ranges in parallel using LPT scheduling
/// and up to 8-wide AVX2 multi-buffer SHA-256 batches across at most `max_workers` threads,
/// reporting the lowest-index mismatch deterministically.
fn verify_ranges_parallel(checks: &[RangeCheck<'_>], max_workers: usize) -> Result<(), String> {
    if checks.is_empty() {
        return Ok(());
    }
    let mut order: Vec<usize> = (0..checks.len()).collect();
    order.sort_by(|&left, &right| {
        checks[right]
            .data
            .len()
            .cmp(&checks[left].data.len())
            .then_with(|| left.cmp(&right))
    });

    let mut batches: Vec<Range<usize>> = Vec::new();
    let mut start = 0usize;
    while start < order.len() {
        let target_len = checks[order[start]].data.len();
        let mut end = start + 1;
        while end < order.len()
            && end - start < DFLY_RANGE_VERIFY_MAX_BATCH
            && checks[order[end]].data.len() == target_len
        {
            end += 1;
        }
        batches.push(start..end);
        start = end;
    }

    let workers = std::thread::available_parallelism()
        .map_or(2, usize::from)
        .min(max_workers.max(1))
        .min(batches.len().max(1));
    let next = AtomicUsize::new(0);
    let earliest_mismatch = AtomicUsize::new(usize::MAX);

    let mismatch = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let next = &next;
                let earliest_mismatch = &earliest_mismatch;
                let order = &order;
                let batches = &batches;
                scope.spawn(move || {
                    let mut active_indices = Vec::with_capacity(DFLY_RANGE_VERIFY_MAX_BATCH);
                    let mut active_slices = Vec::with_capacity(DFLY_RANGE_VERIFY_MAX_BATCH);
                    let mut local_min: Option<usize> = None;
                    while let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let bound = earliest_mismatch.load(Ordering::Acquire);
                        active_indices.clear();
                        active_slices.clear();
                        for &idx in &order[batch.clone()] {
                            if idx >= bound {
                                break;
                            }
                            active_indices.push(idx);
                            active_slices.push(checks[idx].data);
                        }
                        if active_slices.is_empty() {
                            continue;
                        }
                        let digests = sha256_equal_batch(&active_slices);
                        for (idx, actual) in active_indices.iter().copied().zip(digests) {
                            if actual != checks[idx].expected {
                                earliest_mismatch.fetch_min(idx, Ordering::AcqRel);
                                local_min = Some(local_min.map_or(idx, |prev| prev.min(idx)));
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
            .filter_map(|h| h.join().expect("DFly2 range hash worker panicked"))
            .min()
    });

    if let Some(idx) = mismatch {
        return Err(checks[idx].error_message.clone());
    }
    Ok(())
}

pub(super) struct DraftWeights {
    shard: MappedFile,
    fields: BTreeMap<String, Field>,
    embedding: Range<usize>,
    head: Option<Range<usize>>,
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
        let (fields, checks, verified_sizes) = collect_dfly_ranges(m, &source.name, bytes)?;
        startup::timed("dfly_range_mmap_sha", || {
            verify_ranges_parallel(&checks, DFLY_RANGE_VERIFY_MAX_WORKERS)
        })?;
        for size in verified_sizes {
            startup::verified("dfly_range_mmap_sha", &path, size as u64);
        }
        let (embedding, head) = vocab_ranges(bytes)?;
        Ok(Self {
            shard,
            fields,
            embedding,
            head: Some(head),
        })
    }

    /// Loads DFly2 weights by verifying ONLY the required pinned tensor ranges in a
    /// single parallel AVX2 multi-buffer SHA-256 pass:
    /// - all 138 DFly2 device tensor ranges (`719.5 MB`) against their manifest pins,
    /// - `model.embed_tokens.weight` (`742.4 MB`) against `embed_sha256` (from the
    ///   authenticated Rank 0 manifest), and
    /// - `lm_head.weight` (`742.4 MB`) against `head_sha256` when supplied.
    ///
    /// Eliminates double-hashing `model-nonexpert-09.safetensors` (`3.138 GB` whole-shard
    /// hash + `720 MB` range re-hash) and avoids faulting in ~933 MB of unused vision
    /// weights (and `742 MB` of `lm_head.weight` when `ResidentDfly` shares Rank 1's
    /// already-verified head). If `head_sha256` is `None`, `head_bytes()` / `head()`
    /// fail closed so unverified bytes can never be accessed.
    #[allow(dead_code)]
    pub fn load_ranges_verified(
        package: &Path,
        digest: &str,
        checkpoint: &Path,
        embed_sha256: &Sha256,
        head_sha256: Option<&Sha256>,
    ) -> Result<Self, String> {
        let open =
            |path: &Path| MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()));
        let manifest = open(package)?;
        let package = ReferencePackage::validate_manifest_only(manifest.bytes(), digest)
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
        let bytes = shard.bytes();

        let (embedding, head_range) = vocab_ranges(bytes)?;
        let (fields, mut checks, verified_sizes) = collect_dfly_ranges(m, &source.name, bytes)?;

        let embed_bytes = bytes
            .get(embedding.clone())
            .ok_or("draft embedding outside checkpoint")?;
        checks.push(RangeCheck {
            error_message: "Hy4 DFly2 embedding SHA-256 mismatch: model.embed_tokens.weight"
                .to_owned(),
            data: embed_bytes,
            expected: *embed_sha256,
        });

        let head = if let Some(expected_head) = head_sha256 {
            let head_bytes = bytes
                .get(head_range.clone())
                .ok_or("draft head outside checkpoint")?;
            checks.push(RangeCheck {
                error_message: "Hy4 DFly2 head SHA-256 mismatch: lm_head.weight".to_owned(),
                data: head_bytes,
                expected: *expected_head,
            });
            Some(head_range)
        } else {
            None
        };

        startup::timed("dfly_range_mmap_sha", || {
            verify_ranges_parallel(&checks, DFLY_RANGE_VERIFY_MAX_WORKERS)
        })?;
        for size in verified_sizes {
            startup::verified("dfly_range_mmap_sha", &path, size as u64);
        }
        startup::verified("dfly_embed_mmap_sha", &path, embed_bytes.len() as u64);
        if let Some(ref range) = head {
            startup::verified("dfly_head_mmap_sha", &path, (range.end - range.start) as u64);
        }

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
        let range = self.head.as_ref().expect(
            "DFly2 lm_head.weight was not verified; pass head_sha256 or use DraftWeights::load",
        );
        &self.shard.bytes()[range.clone()]
    }

    pub fn head(&self) -> Matrix<'_> {
        Matrix {
            n: VOCAB,
            k: HIDDEN,
            data: MatrixData::Bf16(self.head_bytes()),
        }
    }
}

fn collect_dfly_ranges<'a>(
    m: &crate::execution_package::Manifest,
    shard_name: &str,
    bytes: &'a [u8],
) -> Result<(BTreeMap<String, Field>, Vec<RangeCheck<'a>>, Vec<usize>), String> {
    let mut fields = BTreeMap::new();
    let mut checks = Vec::with_capacity(m.device_tensors.len());
    let mut verified_sizes = Vec::with_capacity(m.device_tensors.len());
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
        if r.file != shard_name {
            return Err(format!("invalid pinned source for {}", desc.name));
        }
        checks.push(RangeCheck {
            error_message: format!("invalid pinned source for {}", desc.name),
            data,
            expected: r.sha256,
        });
        verified_sizes.push(data.len());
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
    Ok((fields, checks, verified_sizes))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_ranges_parallel_accepts_valid_and_reports_earliest_mismatch() {
        // Mix equal-length batches (exercising 8-way AVX2 multi-buffer SHA-256)
        // with distinct lengths and empty slices.
        let payloads: Vec<Vec<u8>> = (0..18usize)
            .map(|idx| {
                let len = match idx {
                    0 => 0,
                    1..=10 => 4096,
                    11..=16 => 513,
                    _ => 12_345,
                };
                (0..len)
                    .map(|j| ((idx * 31 + j * 17) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let valid: Vec<RangeCheck<'_>> = payloads
            .iter()
            .enumerate()
            .map(|(idx, buf)| RangeCheck {
                error_message: format!("mismatch-{idx}"),
                data: buf,
                expected: sha256(buf),
            })
            .collect();
        verify_ranges_parallel(&valid, 4).unwrap();

        // Corrupt multiple entries (including indices in different length tiers) and verify
        // deterministic lowest-index reporting.
        let mut corrupt: Vec<RangeCheck<'_>> = payloads
            .iter()
            .enumerate()
            .map(|(idx, buf)| RangeCheck {
                error_message: format!("mismatch-{idx}"),
                data: buf,
                expected: if idx == 4 || idx == 13 || idx == 17 {
                    Sha256::from_bytes([0xaa; 32])
                } else {
                    sha256(buf)
                },
            })
            .collect();
        assert_eq!(verify_ranges_parallel(&corrupt, 4).unwrap_err(), "mismatch-4");

        // Corrupt index 0 (empty slice) as well -> index 0 wins deterministically.
        corrupt[0].expected = Sha256::from_bytes([0xbb; 32]);
        assert_eq!(verify_ranges_parallel(&corrupt, 4).unwrap_err(), "mismatch-0");
    }

    #[test]
    #[should_panic(expected = "DFly2 lm_head.weight was not verified")]
    fn head_bytes_fails_closed_when_unverified() {
        let dir = std::env::temp_dir().join(format!("sm80-dfly-head-closed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("dummy.bin");
        std::fs::write(&path, b"placeholder").unwrap();
        let shard = MappedFile::open(&path).unwrap();
        let weights = DraftWeights {
            shard,
            fields: BTreeMap::new(),
            embedding: 0..4,
            head: None,
        };
        let _ = std::fs::remove_dir_all(&dir);
        let _ = weights.head_bytes();
    }
}
