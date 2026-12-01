//! Project the authenticated rank manifest onto exactly the groups the forward will read.
//! Checkpoint files must remain immutable while their verified mappings are in use.
use super::{HIDDEN, LAYERS, VOCAB};
use crate::execution_package::hy4::Part;
use crate::execution_package::{DType, ExecutionPackage, ExecutionShape, HostTensorDescriptor};
use crate::host_tensors::{HostTensors, MappedFile};
use crate::hy4_engram::EngramHost;
use crate::reference::{decode_bf16, decode_fp8_e4m3};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, LazyLock};

pub(super) static FP8: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| decode_fp8_e4m3(i as u8)));
const FP4: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

pub struct WeightLayout {
    descriptors: Vec<HostTensorDescriptor>,
    pub layers: Range<usize>,
    pub host_source_bytes: u64,
    pub device_source_bytes: u64,
}

impl WeightLayout {
    pub fn inspect(
        path: &Path,
        digest: &str,
        rank: usize,
        split: usize,
        layers: Range<usize>,
    ) -> Result<Self, String> {
        let mapped = MappedFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let checked = ExecutionPackage::parse_with_manifest_sha256(mapped.bytes(), digest)
            .and_then(ExecutionPackage::validate)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let m = checked.manifest();
        let (part, span) = match rank {
            0 => (Part::Rank0, 0..split),
            1 => (Part::Rank1, split..LAYERS),
            _ => return Err(format!("invalid Hy4 rank {rank}")),
        };
        if !matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == part
            && s.first_layer as usize == span.start && s.last_layer as usize + 1 == span.end)
            || layers.is_empty()
            || layers.start < span.start
            || layers.end > span.end
        {
            return Err(format!(
                "expected Hy4 rank {rank} package for {span:?}, requested {layers:?}"
            ));
        }
        let needed = |name: &str| {
            if let Some((i, _)) = name
                .strip_prefix("model.layers.")
                .and_then(|n| n.split_once('.'))
            {
                i.parse::<usize>().is_ok_and(|i| layers.contains(&i))
            } else if name == "model.embed_tokens.weight" {
                layers.start == 0
            } else {
                layers.end == LAYERS
            }
        };
        let mut descriptors: Vec<_> = m
            .host_tensors
            .iter()
            .filter(|d| needed(&d.name))
            .cloned()
            .collect();
        let host_source_bytes = descriptors.iter().map(|d| d.byte_length).sum();
        let mut device_source_bytes = 0;
        for t in m.device_tensors.iter().filter(|t| needed(&t.name)) {
            let [source] = t.ranges.as_slice() else {
                return Err(format!(
                    "{} requires a contiguous checkpoint source",
                    t.name
                ));
            };
            device_source_bytes += source.byte_length;
            // The diagnostic streams tiles from these pinned native sources. Mapping them
            // through HostTensors also hashes each complete range once before first use.
            descriptors.push(HostTensorDescriptor {
                name: t.name.clone(),
                dtype: t.dtype,
                shape: t.shape.clone(),
                layout: t.layout,
                file: source.file.clone(),
                offset: source.offset,
                byte_length: source.byte_length,
                sha256: source.sha256,
            });
        }
        Ok(Self {
            descriptors,
            layers,
            host_source_bytes,
            device_source_bytes,
        })
    }

    pub(super) fn load(self, checkpoint: &Path) -> Result<RankWeights, String> {
        let tensors =
            Arc::new(HostTensors::open(&self.descriptors, checkpoint).map_err(|e| e.to_string())?);
        let mut engrams = BTreeMap::new();
        for i in [1, 11, 21, 31]
            .into_iter()
            .filter(|i| self.layers.contains(i))
        {
            engrams.insert(i, EngramHost::from_host(tensors.clone(), i)?);
        }
        Ok(RankWeights {
            tensors,
            engrams,
            layers: self.layers,
        })
    }
}

pub(super) struct RankWeights {
    tensors: Arc<HostTensors>,
    pub engrams: BTreeMap<usize, EngramHost>,
    pub layers: Range<usize>,
}

fn f32_at(bytes: &[u8], index: usize) -> f32 {
    f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

impl RankWeights {
    fn tensor(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<&[u8], String> {
        let (d, bytes) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if d.dtype != dtype
            || !d
                .shape
                .iter()
                .map(|n| n.get())
                .eq(shape.iter().map(|&n| n as u64))
        {
            return Err(format!(
                "invalid shape or dtype for {name}, expected {dtype:?} {shape:?}"
            ));
        }
        Ok(bytes)
    }

    pub fn small(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<Vec<f32>, String> {
        let data = self.tensor(name, dtype, shape)?;
        match dtype {
            DType::Bf16 => Ok(data
                .chunks_exact(2)
                .map(|b| decode_bf16(u16::from_le_bytes([b[0], b[1]])))
                .collect()),
            DType::F32 => Ok(data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()),
            _ => Err(format!("expected a BF16 or FP32 parameter for {name}")),
        }
    }

    pub fn embed(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let data = self.tensor("model.embed_tokens.weight", DType::Bf16, &[VOCAB, HIDDEN])?;
        let mut streams = Vec::with_capacity(ids.len() * super::STREAM_WIDTH);
        for &id in ids {
            let start = id as usize * HIDDEN * 2;
            let row = &data[start..start + HIDDEN * 2];
            let pos = streams.len();
            streams.extend(
                row.chunks_exact(2)
                    .map(|b| decode_bf16(u16::from_le_bytes([b[0], b[1]]))),
            );
            for _ in 1..super::STREAMS {
                streams.extend_from_within(pos..pos + HIDDEN);
            }
        }
        Ok(streams)
    }

    pub fn matrix(
        &self,
        key: &str,
        n: usize,
        k: usize,
        expert: Option<usize>,
    ) -> Result<Matrix<'_>, String> {
        let name = format!("{key}.weight");
        let (d, _) = self
            .tensors
            .get(&name)
            .ok_or_else(|| format!("missing {name}"))?;
        let data = match (d.dtype, expert) {
            (DType::Bf16, None) => MatrixData::Bf16(self.tensor(&name, DType::Bf16, &[n, k])?),
            (DType::Fp8E4m3, None) => MatrixData::BlockFp8 {
                codes: self.tensor(&name, DType::Fp8E4m3, &[n, k])?,
                scales: self.tensor(
                    &format!("{key}.weight_scale_inv"),
                    DType::F32,
                    &[n.div_ceil(128), k.div_ceil(128)],
                )?,
            },
            (DType::U8, Some(e)) if e < super::EXPERTS && k.is_multiple_of(16) => {
                let slice = |stride: usize| e * stride..(e + 1) * stride;
                let codes = self.tensor(&name, DType::U8, &[super::EXPERTS, n, k / 2])?;
                let blocks = self.tensor(
                    &format!("{key}.weight_scale"),
                    DType::Fp8E4m3,
                    &[super::EXPERTS, n, k / 16],
                )?;
                let globals = self.tensor(
                    &format!("{key}.weight_scale_2"),
                    DType::F32,
                    &[super::EXPERTS],
                )?;
                MatrixData::Nvfp4 {
                    codes: &codes[slice(n * k / 2)],
                    blocks: &blocks[slice(n * k / 16)],
                    global: f32_at(globals, e),
                }
            }
            _ => {
                return Err(format!(
                    "unsupported {:?} matrix {name} for expert {expert:?}",
                    d.dtype
                ));
            }
        };
        Ok(Matrix { data, n, k })
    }
}

pub(super) struct Matrix<'a> {
    pub(super) data: MatrixData<'a>,
    pub n: usize,
    pub k: usize,
}
pub(super) enum MatrixData<'a> {
    Bf16(&'a [u8]),
    BlockFp8 {
        codes: &'a [u8],
        scales: &'a [u8],
    },
    Nvfp4 {
        codes: &'a [u8],
        blocks: &'a [u8],
        global: f32,
    },
}

impl Matrix<'_> {
    pub fn tile<T>(&self, rows: Range<usize>, convert: impl Fn(f32) -> T) -> Vec<T> {
        let range = rows.start * self.k..rows.end * self.k;
        match self.data {
            MatrixData::Bf16(bytes) => bytes[range.start * 2..range.end * 2]
                .chunks_exact(2)
                .map(|b| convert(decode_bf16(u16::from_le_bytes([b[0], b[1]]))))
                .collect(),
            MatrixData::BlockFp8 { codes, scales } => {
                let mut out = Vec::with_capacity(range.len());
                let stride = self.k.div_ceil(128);
                for row in rows {
                    for (block, chunk) in codes[row * self.k..(row + 1) * self.k]
                        .chunks(128)
                        .enumerate()
                    {
                        let scale = f32_at(scales, row / 128 * stride + block);
                        out.extend(chunk.iter().map(|&b| convert(FP8[b as usize] * scale)));
                    }
                }
                out
            }
            MatrixData::Nvfp4 {
                codes,
                blocks,
                global,
            } => {
                let mut out = Vec::with_capacity(range.len());
                for (block, &scale) in codes[range.start / 2..range.end / 2]
                    .chunks_exact(8)
                    .zip(&blocks[range.start / 16..range.end / 16])
                {
                    let scale = FP8[scale as usize];
                    for &b in block {
                        out.push(convert((FP4[(b & 15) as usize] * scale) * global));
                        out.push(convert((FP4[(b >> 4) as usize] * scale) * global));
                    }
                }
                out
            }
        }
    }
}
