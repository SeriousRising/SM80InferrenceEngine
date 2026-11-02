//! Host-side PLE pieces shared by the CPU reference and the executor: n-gram hashing and the
//! row lookup into the host-resident FP8 table.
//!
//! Sources (recovered vLLM, `vllm/models/qwen4_exp/nvidia/`): the hash is the CUDA path
//! `ops/ple.py:24-113`; the table is checkpoint-split into equal row shards
//! (`ngram_embedding.py:1003-1035`); dequantization is `embeddings.to(bf16) * scale.to(bf16)`
//! (`ngram_embedding.py:406-417`).

use std::sync::Arc;

use crate::execution_package::{DType, ValidatedPackage};
use crate::executor::e1::f32_to_bf16;
use crate::host_tensors::HostTensors;
use crate::reference::{decode_bf16, decode_fp8_e4m3};

#[derive(Clone, Debug, PartialEq)]
pub struct NgramHash {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    eos: i64,
}

impl NgramHash {
    pub fn new(
        multipliers: Vec<i64>,
        sizes: Vec<i64>,
        offsets: Vec<i64>,
        eos: i64,
    ) -> Result<Self, String> {
        if multipliers.len() < 2
            || sizes.is_empty()
            || sizes.len() != offsets.len()
            || !sizes.len().is_multiple_of(multipliers.len() - 1)
            || sizes.iter().any(|size| *size <= 0)
        {
            return Err("invalid n-gram hash layout".to_owned());
        }
        Ok(Self {
            multipliers,
            sizes,
            offsets,
            eos,
        })
    }

    /// Tokens of context before the step: `ngram_size - 1`.
    pub fn context_len(&self) -> usize {
        self.multipliers.len() - 1
    }

    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    pub fn eos(&self) -> i64 {
        self.eos
    }

    /// One request's ids, `[tokens.len(), heads]` row-major. `context` holds the
    /// `context_len()` tokens before `tokens[0]`, oldest first.
    pub fn ids(&self, tokens: &[i64], context: &[i64]) -> Vec<i64> {
        let context_len = self.context_len();
        assert_eq!(context.len(), context_len, "n-gram context length");
        let heads_per_ngram = self.heads() / context_len;
        let mut ids = Vec::with_capacity(tokens.len() * self.heads());
        for (position, &token) in tokens.iter().enumerate() {
            let mut mixed = vec![token.wrapping_mul(self.multipliers[0]); self.heads()];
            let mut crossed = false;
            for shift in 1..=context_len {
                let mut candidate = if position >= shift {
                    tokens[position - shift]
                } else {
                    context[context_len - shift + position]
                };
                // Older positions stay behind the first EOS boundary.
                if crossed {
                    candidate = self.eos;
                }
                crossed |= candidate == self.eos;
                let term = candidate.wrapping_mul(self.multipliers[shift]);
                for (head, value) in mixed.iter_mut().enumerate() {
                    if head / heads_per_ngram + 2 > shift {
                        *value ^= term;
                    }
                }
            }
            for (head, value) in mixed.into_iter().enumerate() {
                ids.push(value.rem_euclid(self.sizes[head]) + self.offsets[head]);
            }
        }
        ids
    }

    /// The context after accepting `accepted`, oldest first.
    pub fn advance(&self, context: &[i64], accepted: &[i64]) -> Vec<i64> {
        let joined: Vec<i64> = context.iter().chain(accepted).copied().collect();
        joined[joined.len() - self.context_len()..].to_vec()
    }
}

/// Everything the host needs to turn token ids into one PLE layer's embedding rows.
pub struct PleHost {
    pub hash: NgramHash,
    pub scale: f32,
    /// BF16 value of every FP8 byte times the scale; dequantization is per byte, so a lookup
    /// gives the same bits as computing it per value.
    bf16: [u16; 256],
    host: Arc<HostTensors>,
    shards: Vec<String>,
    shard_rows: usize,
    row_bytes: usize,
}

impl PleHost {
    /// The PLE inputs of `layer`, or None when the package has no PLE for it.
    pub fn from_package(
        package: &ValidatedPackage<'_>,
        host: Arc<HostTensors>,
        layer: u32,
    ) -> Result<Option<Self>, String> {
        let prefix = format!("layers.{layer}.ple.ple_embedding.");
        if package
            .tensor_with_host(&format!("{prefix}layer_multipliers"), Some(host.as_ref()))
            .is_none()
        {
            return Ok(None);
        }
        let i64s = |name: &str| -> Result<Vec<i64>, String> {
            let name = format!("{prefix}{name}");
            let (dtype, _, _, bytes) = package
                .tensor_with_host(&name, Some(host.as_ref()))
                .ok_or_else(|| format!("missing tensor {name}"))?;
            if dtype != DType::I64 {
                return Err(format!("{name} must be i64"));
            }
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk))
                .collect())
        };
        let eos = i64s("eos_token_id")?;
        let hash = NgramHash::new(
            i64s("layer_multipliers")?,
            i64s("ngram_heads_vocab_sizes")?,
            i64s("ngram_heads_offsets")?,
            *eos.first().ok_or("empty eos_token_id")?,
        )?;
        let scale_name = format!("{prefix}ngram_embedding.weight_scale");
        let (dtype, _, _, bytes) = package
            .tensor_with_host(&scale_name, Some(host.as_ref()))
            .ok_or_else(|| format!("missing tensor {scale_name}"))?;
        if dtype != DType::Bf16 || bytes.len() != 2 {
            return Err(format!("{scale_name} must be one bf16 value"));
        }
        let scale = decode_bf16(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut shards = Vec::new();
        let mut shard_rows = 0;
        let mut row_bytes = 0;
        while let Some((descriptor, _)) = host.get(&format!(
            "{prefix}ngram_embedding.shard_{}.weight",
            shards.len()
        )) {
            let shape: Vec<u64> = descriptor.shape.iter().map(|value| value.get()).collect();
            if descriptor.dtype != DType::Fp8E4m3 || shape.len() != 2 {
                return Err(format!("{} must be a 2-D fp8 table", descriptor.name));
            }
            if shards.is_empty() {
                (shard_rows, row_bytes) = (shape[0] as usize, shape[1] as usize);
            } else if shape[1] as usize != row_bytes || shape[0] as usize > shard_rows {
                return Err(format!("{} breaks the equal-shard layout", descriptor.name));
            }
            shards.push(descriptor.name.clone());
        }
        if shards.is_empty() {
            return Err(format!(
                "missing host table {prefix}ngram_embedding.shard_0.weight"
            ));
        }
        // vLLM dequantizes as bf16(fp8) * bf16(scale), one BF16 rounding (ngram_embedding.py:417).
        let bf16 = std::array::from_fn(|byte| f32_to_bf16(decode_fp8_e4m3(byte as u8) * scale));
        Ok(Some(Self {
            hash,
            scale,
            bf16,
            host,
            shards,
            shard_rows,
            row_bytes,
        }))
    }

    /// Bytes per table row (one n-gram head's embedding slice).
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn row(&self, id: i64) -> Result<&[u8], String> {
        let id = usize::try_from(id).map_err(|_| format!("negative PLE row {id}"))?;
        let (shard, row) = (id / self.shard_rows, id % self.shard_rows);
        let bytes = self
            .shards
            .get(shard)
            .and_then(|name| self.host.get(name))
            .map(|(_, bytes)| bytes)
            .filter(|bytes| (row + 1) * self.row_bytes <= bytes.len())
            .ok_or_else(|| format!("PLE row {id} is outside the table"))?;
        Ok(&bytes[row * self.row_bytes..(row + 1) * self.row_bytes])
    }

    /// Starts paging in the table rows of `ids` without blocking, so a
    /// later [`Self::gather`] of the same ids overlaps the I/O instead of
    /// faulting on each scattered row serially. Pure hint: rows outside
    /// the table are skipped (the gather still reports them), and no
    /// bytes are read here.
    pub fn prefetch(&self, ids: &[i64]) {
        for &id in ids {
            if let Ok(row) = self.row(id) {
                crate::host_tensors::prefetch_mapped(row);
            }
        }
    }

    /// Copies the FP8 table rows of `ids` into `out`, `row_bytes()` each.
    pub fn gather(&self, ids: &[i64], out: &mut [u8]) -> Result<(), String> {
        if out.len() != ids.len() * self.row_bytes {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        for (target, &id) in out.chunks_exact_mut(self.row_bytes).zip(ids) {
            target.copy_from_slice(self.row(id)?);
        }
        Ok(())
    }

    /// BF16 embeddings of gathered FP8 rows, bit-identical to vLLM's lookup.
    pub fn dequantize(&self, fp8: &[u8], out: &mut [u16]) {
        assert_eq!(fp8.len(), out.len(), "PLE dequantize length");
        for (target, &byte) in out.iter_mut().zip(fp8) {
            *target = self.bf16[usize::from(byte)];
        }
    }

    /// One request's embeddings `[tokens, heads * row_bytes]` as f32, i.e. FP8 value times scale.
    pub fn embeddings(&self, tokens: &[i64], context: &[i64]) -> Result<Vec<f32>, String> {
        let mut values = Vec::with_capacity(tokens.len() * self.hash.heads() * self.row_bytes);
        for id in self.hash.ids(tokens, context) {
            values.extend(
                self.row(id)?
                    .iter()
                    .map(|&byte| decode_fp8_e4m3(byte) * self.scale),
            );
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_ids_match_the_numpy_golden_case() {
        // tests/test_reference_layer0.py GOLDEN_NGRAM_IDS (computed there by the CPU shift path).
        let hash = NgramHash::new(
            vec![0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D],
            vec![11, 13, 17, 19],
            vec![0, 11, 24, 41],
            7,
        )
        .unwrap();
        assert_eq!(
            hash.ids(&[3, 7, 5, 9], &[1, 2]),
            [1, 12, 36, 59, 6, 14, 33, 56, 0, 22, 35, 57, 5, 14, 26, 46]
        );
        assert_eq!(hash.advance(&[1, 2], &[3]), [2, 3]);
        assert_eq!(hash.advance(&[1, 2], &[3, 7, 5]), [7, 5]);
    }
}
