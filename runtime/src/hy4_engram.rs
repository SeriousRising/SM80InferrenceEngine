//! Host-resident n-gram memory for Avifenesh/Hy4-flash-NVFP4.
//! A request owns its raw-token history. Each layer hashes that history against its own
//! checkpoint map, then copies only the selected rows into caller-owned staging slices.

use crate::execution_package::{DType, Layout};
use crate::executor::e1::f32_to_bf16;
use crate::host_tensors::{HostTensorRef, HostTensors};
use crate::reference::decode_fp8_e4m3;
use std::sync::Arc;

pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 96;
pub const WIDTH: usize = HEADS * HEAD_DIM;
pub const PAD: u32 = 120002;
const IMAGE: u32 = 120120;
const VIDEO: u32 = 120124;
const LOOKUP_SIZE: usize = 120818;

/// Newest token first, exactly as HYV4FlashTextModel.build_ngram_tokens emits it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ngram(pub [u32; 3]);

impl Default for Ngram {
    fn default() -> Self {
        Self([PAD; 3])
    }
}

impl Ngram {
    pub fn active(self) -> bool {
        !matches!(self.0[0], PAD | IMAGE | VIDEO)
    }
}

/// Copy this value at a speculative fork. Restoring the copy and advancing only the
/// accepted prefix restores both history slots, including across packed documents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenHistory([u32; 2]);

impl Default for TokenHistory {
    fn default() -> Self {
        Self([PAD; 2])
    }
}

impl TokenHistory {
    pub fn push(&mut self, token: u32, document_position: Option<u32>) -> Ngram {
        let [mut previous, mut older] = self.0;
        if document_position == Some(0) {
            previous = PAD;
        }
        if matches!(document_position, Some(0 | 1)) {
            older = PAD;
        }
        self.0 = [token, previous];
        Ngram([token, previous, older])
    }

    /// Populate a whole chunk, including its device u8 mask, once for all Engram layers.
    pub fn fill_chunk(
        &mut self,
        tokens: &[u32],
        positions: Option<&[u32]>,
        grams: &mut [Ngram],
        mask: &mut [u8],
    ) -> Result<(), String> {
        if grams.len() != tokens.len()
            || mask.len() != tokens.len()
            || positions.is_some_and(|p| p.len() != tokens.len())
        {
            return Err(
                "Engram tokens, positions, n-grams and mask must have equal lengths".into(),
            );
        }
        for (i, &token) in tokens.iter().enumerate() {
            grams[i] = self.push(token, positions.map(|p| p[i]));
            mask[i] = u8::from(grams[i].active());
        }
        Ok(())
    }
}

// Config head vocabularies are n-gram-major. Checkpoint layer indices are zero-based;
// the NumPy PCG64 initial (state, increment) pairs below use default_rng(10007 * (layer+1)),
// engram_seed=0. The bounded draws still depend on the *loaded* canonical map's maximum.
struct LayerSpec {
    sizes: [u32; HEADS],
    state: u128,
    increment: u128,
}

const LAYERS: [LayerSpec; 4] = [
    LayerSpec {
        sizes: [
            10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
            10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259,
        ],
        state: 0x79221ae0_0e5b12fc_211912b1_de2616c8,
        increment: 0xa0f6bd2e_02e9c63a_2b3ac130_20795057,
    },
    LayerSpec {
        sizes: [
            10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
            10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571,
        ],
        state: 0x933a41de_35f4875e_6db3d967_6f05d84f,
        increment: 0xb22bf48a_ae6c16c3_77521562_ea018a75,
    },
    LayerSpec {
        sizes: [
            10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747,
            10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903,
        ],
        state: 0x20dc55ac_e2e32f07_d089cf81_639083d3,
        increment: 0xaf08c083_a938ee06_bb30c070_f796d68d,
    },
    LayerSpec {
        sizes: [
            10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057,
            10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201,
        ],
        state: 0x1bfeab0a_86c3ae71_371e5d0b_7242ea41,
        increment: 0x59df1fe1_7624461e_88ddf133_d0eca19d,
    },
];

fn layer_spec(layer: usize) -> Result<&'static LayerSpec, String> {
    [1, 11, 21, 31]
        .iter()
        .position(|&i| i == layer)
        .map(|i| &LAYERS[i])
        .ok_or_else(|| format!("no Engram table at zero-based layer {layer}"))
}

fn multipliers(spec: &LayerSpec, vocab: u64) -> [u64; 3] {
    let bound = i64::MAX as u64 / vocab / 2;
    let threshold = bound.wrapping_neg() % bound;
    let mut state = spec.state;
    std::array::from_fn(|_| {
        loop {
            // PCG XSL-RR 128/64 followed by NumPy's bounded uint64 multiply-high draw.
            state = state
                .wrapping_mul(0x2360ed05_1fc65da4_4385df64_9fccf645)
                .wrapping_add(spec.increment);
            let word = ((state ^ (state >> 64)) as u64).rotate_right((state >> 122) as u32);
            let product = u128::from(word) * u128::from(bound);
            if product as u64 >= threshold {
                break ((product >> 64) as u64) * 2 + 1;
            }
        }
    })
}

struct HashHeads {
    sizes: [u32; HEADS],
    offsets: [u32; HEADS],
    multipliers: [u64; 3],
}

impl HashHeads {
    fn new(spec: &LayerSpec, lookup: &[u8]) -> Result<Self, String> {
        let mut max_id = 0;
        for bytes in lookup.chunks_exact(4) {
            let id = i32::from_le_bytes(bytes.try_into().unwrap());
            if !(0..LOOKUP_SIZE as i32).contains(&id) {
                return Err(format!("invalid Engram canonical token id {id}"));
            }
            max_id = max_id.max(id);
        }
        let mut rows = 0;
        let offsets = std::array::from_fn(|i| {
            let offset = rows;
            rows += spec.sizes[i];
            offset
        });
        Ok(Self {
            sizes: spec.sizes,
            offsets,
            multipliers: multipliers(spec, max_id as u64 + 1),
        })
    }

    fn rows(&self, gram: Ngram, lookup: &[u8]) -> [u32; HEADS] {
        let mixed: [u64; 3] = std::array::from_fn(|i| {
            let token = gram.0[i] as usize;
            let index = if token < LOOKUP_SIZE {
                token
            } else {
                PAD as usize
            };
            let bytes = &lookup[index * 4..index * 4 + 4];
            u64::from(u32::from_le_bytes(bytes.try_into().unwrap())) * self.multipliers[i]
        });
        let bigram = mixed[0] ^ mixed[1];
        let trigram = bigram ^ mixed[2];
        std::array::from_fn(|h| {
            let hash = if h < HEADS / 2 { bigram } else { trigram };
            self.offsets[h] + (hash % u64::from(self.sizes[h])) as u32
        })
    }
}

/// Borrows row bytes from verified file mappings held alive by the shared owner.
pub struct EngramHost {
    host: Arc<HostTensors>,
    lookup: HostTensorRef,
    codes: HostTensorRef,
    scales: HostTensorRef,
    heads: HashHeads,
    fp8: [f32; 256],
}

impl EngramHost {
    pub fn from_host(host: Arc<HostTensors>, layer: usize) -> Result<Self, String> {
        Self::attach(host, layer, layer_spec(layer)?)
    }

    fn attach(host: Arc<HostTensors>, layer: usize, spec: &LayerSpec) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer}.engram_layer");
        let tensor = |key: &str, dtype: DType, shape: &[usize]| -> Result<HostTensorRef, String> {
            let name = format!("{prefix}.{key}");
            let (desc, bytes) = host
                .get(&name)
                .ok_or_else(|| format!("missing mapped {name}"))?;
            let size = shape.iter().product::<usize>() * dtype.byte_width() as usize;
            if desc.layout != Layout::RowMajor
                || desc.dtype != dtype
                || bytes.len() != size
                || !desc
                    .shape
                    .iter()
                    .map(|n| n.get())
                    .eq(shape.iter().map(|&n| n as u64))
            {
                return Err(format!("{name} must be row-major {dtype:?} {shape:?}"));
            }
            Ok(host.tensor_ref(&name).unwrap())
        };
        let rows = spec.sizes.iter().sum::<u32>() as usize;
        let codes = tensor(
            "multi_head_embedding.embedding.weight",
            DType::Fp8E4m3,
            &[rows, HEAD_DIM],
        )?;
        let scales = tensor(
            "multi_head_embedding.embedding.weight_scale",
            DType::F32,
            &[rows],
        )?;
        let lookup = tensor("lookup_table", DType::I32, &[LOOKUP_SIZE])?;
        let heads = HashHeads::new(spec, host.bytes_at(lookup))?;
        Ok(Self {
            host,
            lookup,
            codes,
            scales,
            heads,
            fp8: std::array::from_fn(|i| decode_fp8_e4m3(i as u8)),
        })
    }

    /// Absolute checkpoint row indices, including the head offsets. The mask is independent.
    pub fn row_ids(&self, gram: Ngram) -> [u32; HEADS] {
        self.heads.rows(gram, self.host.bytes_at(self.lookup))
    }

    fn selected_rows<'a>(&'a self, grams: &'a [Ngram]) -> impl Iterator<Item = (&'a [u8], f32)> {
        let lookup = self.host.bytes_at(self.lookup);
        let codes = self.host.bytes_at(self.codes);
        let scales = self.host.bytes_at(self.scales);
        grams.iter().flat_map(move |&gram| {
            let active = gram.active();
            let ids = if active {
                self.heads.rows(gram, lookup)
            } else {
                [0; HEADS]
            };
            ids.into_iter().map(move |id| {
                if !active {
                    return (&[0; HEAD_DIM][..], 0.0);
                }
                let row = id as usize;
                let gain = f32::from_le_bytes(scales[row * 4..row * 4 + 4].try_into().unwrap());
                (&codes[row * HEAD_DIM..(row + 1) * HEAD_DIM], gain)
            })
        })
    }

    /// Exact staging extents are [tokens, 16, 96] and [tokens, 16]. Masked tokens
    /// emit zeros without faulting in any embedding rows.
    pub fn gather_raw_into(
        &self,
        grams: &[Ngram],
        codes: &mut [u8],
        scales: &mut [f32],
    ) -> Result<(), String> {
        if grams.len().checked_mul(WIDTH) != Some(codes.len())
            || grams.len().checked_mul(HEADS) != Some(scales.len())
        {
            return Err("invalid Engram FP8/FP32 staging lengths".into());
        }
        for ((row, gain), (out, scale)) in self
            .selected_rows(grams)
            .zip(codes.chunks_exact_mut(HEAD_DIM).zip(scales))
        {
            out.copy_from_slice(row);
            *scale = gain;
        }
        Ok(())
    }

    /// Materialize BF16(q.float() * row_scale_f32) for the per-head RMSNorm.
    pub fn gather_bf16_into(&self, grams: &[Ngram], out: &mut [u16]) -> Result<(), String> {
        if grams.len().checked_mul(WIDTH) != Some(out.len()) {
            return Err("invalid Engram BF16 staging length".into());
        }
        for ((row, gain), dst) in self
            .selected_rows(grams)
            .zip(out.chunks_exact_mut(HEAD_DIM))
        {
            for (&code, value) in row.iter().zip(dst) {
                *value = f32_to_bf16(self.fp8[usize::from(code)] * gain);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::{HostTensorDescriptor, sha256};
    use std::num::NonZeroU64;

    fn lookup_bytes() -> Vec<u8> {
        let mut map = vec![0_i32; LOOKUP_SIZE];
        for (token, id) in [(42, 42), (500, 408), (120002, 91804), (120817, 92619)] {
            map[token] = id;
        }
        map.into_iter().flat_map(i32::to_le_bytes).collect()
    }

    // NumPy default_rng(10007 * one_based_layer); canonical ids 42, 408, 92619
    // taken from each released lookup_table at raw ids 42, 500, 120817.
    const RELEASE_ROWS: [[u32; HEADS]; 4] = [
        [
            8222549, 10995387, 29373805, 32710421, 46319415, 60411580, 68234903, 79706499,
            84342910, 96605570, 113137656, 117256487, 132212856, 142769349, 153175283, 164815876,
        ],
        [
            1814160, 19342005, 30752134, 40630188, 46591229, 55712099, 70660639, 77779149,
            87547142, 97486686, 109394706, 115320062, 133984535, 142011496, 149529097, 164189422,
        ],
        [
            8892489, 10779862, 28950089, 36580069, 44276649, 60405487, 68218635, 76098383,
            85150026, 98413699, 110958957, 117061679, 128901119, 142324544, 154024724, 158950175,
        ],
        [
            9396977, 19317532, 27264696, 36525547, 48214691, 59720429, 69792864, 75237795,
            91042753, 98517547, 113295649, 119175056, 126291894, 144107874, 152630678, 155668364,
        ],
    ];

    #[test]
    fn release_hashes_include_canonical_ids_and_all_head_offsets() {
        let lookup = lookup_bytes();
        for (layer, expected) in [1, 11, 21, 31].into_iter().zip(RELEASE_ROWS) {
            let hash = HashHeads::new(layer_spec(layer).unwrap(), &lookup).unwrap();
            assert_eq!(hash.rows(Ngram([42, 500, 120817]), &lookup), expected);
            assert_eq!(
                hash.rows(Ngram([120818, 123456, u32::MAX]), &lookup),
                hash.rows(Ngram([PAD; 3]), &lookup)
            );
        }
        assert!(layer_spec(2).is_err());
        assert_eq!(
            multipliers(&LAYERS[0], 92620),
            [81853575799317, 39690085502883, 24229915018165]
        );
        assert_eq!(
            multipliers(&LAYERS[0], 120818),
            [62749575316035, 30426722171175, 18574837598557]
        );
        assert_eq!(
            multipliers(&LAYERS[0], 3),
            [2527092730177595791, 1225365239759038389, 748058242994132985]
        );
        let mut bad = lookup;
        bad[..4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(HashHeads::new(&LAYERS[0], &bad).is_err());
    }

    #[test]
    #[ignore = "set SM80_HY4_CHECKPOINT to the pinned snapshot with the four canonical maps"]
    fn hashes_from_released_mapped_lookup_tables() {
        use crate::host_tensors::MappedFile;
        use std::path::PathBuf;
        let root = PathBuf::from(
            std::env::var_os("SM80_HY4_CHECKPOINT").expect("set SM80_HY4_CHECKPOINT"),
        );
        let index: serde_json::Value = serde_json::from_reader(
            std::fs::File::open(root.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        for (layer, expected) in [1, 11, 21, 31].into_iter().zip(RELEASE_ROWS) {
            let name = format!("model.layers.{layer}.engram_layer.lookup_table");
            let path = root.join(index["weight_map"][&name].as_str().unwrap());
            let shard = MappedFile::open(&path).unwrap();
            let bytes = shard.bytes();
            let base = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&bytes[8..base]).unwrap();
            let entry = &header[&name];
            assert_eq!(entry["dtype"], "I32");
            assert_eq!(entry["shape"], serde_json::json!([LOOKUP_SIZE]));
            let begin = base + entry["data_offsets"][0].as_u64().unwrap() as usize;
            let end = base + entry["data_offsets"][1].as_u64().unwrap() as usize;
            let lookup = &bytes[begin..end];
            assert_eq!(lookup.len(), LOOKUP_SIZE * 4);
            let hash = HashHeads::new(layer_spec(layer).unwrap(), lookup).unwrap();
            assert_eq!(hash.rows(Ngram([42, 500, 120817]), lookup), expected);
        }
    }

    #[test]
    fn chunk_boundaries_masks_and_speculative_rollback() {
        let mut history = TokenHistory::default();
        let (mut grams, mut mask) = ([Ngram::default(); 3], [255; 3]);
        history
            .fill_chunk(&[7, IMAGE, 11], None, &mut grams, &mut mask)
            .unwrap();
        assert_eq!(
            grams,
            [
                Ngram([7, PAD, PAD]),
                Ngram([IMAGE, 7, PAD]),
                Ngram([11, IMAGE, 7])
            ]
        );
        assert_eq!(mask, [1, 0, 1]);
        let checkpoint = history;
        history
            .fill_chunk(&[PAD, VIDEO, 13], Some(&[3, 0, 1]), &mut grams, &mut mask)
            .unwrap();
        assert_eq!(
            grams,
            [
                Ngram([PAD, 11, IMAGE]),
                Ngram([VIDEO, PAD, PAD]),
                Ngram([13, VIDEO, PAD])
            ]
        );
        assert_eq!(mask, [0, 0, 1]);
        history = checkpoint;
        assert!(
            history
                .fill_chunk(&[99, 100], None, &mut grams, &mut mask)
                .is_err()
        );
        assert_eq!(history, checkpoint);
        history
            .fill_chunk(&[PAD, 21, 22], None, &mut grams, &mut mask)
            .unwrap();
        assert_eq!(
            grams,
            [
                Ngram([PAD, 11, IMAGE]),
                Ngram([21, PAD, 11]),
                Ngram([22, 21, PAD])
            ]
        );
        let mut full = TokenHistory::default();
        for token in [7, IMAGE, 11, PAD, 21, 22] {
            full.push(token, None);
        }
        assert_eq!(history, full);
        assert!(Ngram([u32::MAX, 42, 500]).active());
    }

    #[test]
    fn mapped_rows_use_selected_f32_scales_before_bf16_rounding() {
        use std::io::{Seek, SeekFrom, Write};
        let spec = LayerSpec {
            sizes: [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59],
            ..LAYERS[0]
        };
        let rows = spec.sizes.iter().sum::<u32>() as usize;
        let pattern = [0x01u8, 0x80, 0x3a, 0xc3, 0x7e];
        let decoded = [1.0 / 512.0_f32, -0.0, 1.25, -2.75, 448.0];
        let dir = std::env::temp_dir().join(format!("sm80-hy4-engram-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut file = std::fs::File::create(dir.join("fixture.bin")).unwrap();
        // Only the payload occupies disk blocks. Real checkpoint scale offsets exceed 4 GiB.
        let mut at = (1u64 << 34) + 7;
        file.seek(SeekFrom::Start(at)).unwrap();
        let mut descriptors = Vec::new();
        let mut append = |key: &str, dtype, shape: &[usize], data: Vec<u8>| {
            file.write_all(&data).unwrap();
            descriptors.push(HostTensorDescriptor {
                name: format!("model.layers.1.engram_layer.{key}"),
                dtype,
                shape: shape
                    .iter()
                    .map(|&n| NonZeroU64::new(n as u64).unwrap())
                    .collect(),
                layout: Layout::RowMajor,
                file: "fixture.bin".into(),
                offset: at,
                byte_length: data.len() as u64,
                sha256: sha256(&data),
            });
            at += data.len() as u64;
        };
        let gain = |r: usize| 0.1001_f32 + (r as f32) * 0.00053;
        append("lookup_table", DType::I32, &[LOOKUP_SIZE], lookup_bytes());
        append(
            "multi_head_embedding.embedding.weight",
            DType::Fp8E4m3,
            &[rows, HEAD_DIM],
            (0..rows * HEAD_DIM)
                .map(|i| pattern[(i / HEAD_DIM + i % HEAD_DIM) % pattern.len()])
                .collect(),
        );
        append(
            "multi_head_embedding.embedding.weight_scale",
            DType::F32,
            &[rows],
            (0..rows).flat_map(|r| gain(r).to_le_bytes()).collect(),
        );
        drop(file);
        let host = Arc::new(HostTensors::open(&descriptors, &dir).unwrap());
        assert!(EngramHost::from_host(host.clone(), 1).is_err());
        let memory = EngramHost::attach(host, 1, &spec).unwrap();
        std::fs::remove_dir_all(dir).unwrap(); // The gather below must read from live mappings.
        let grams = [Ngram([42, 500, 120817]), Ngram([VIDEO, 42, 500])];
        let ids = [
            0, 6, 9, 17, 27, 46, 71, 85, 122, 142, 189, 204, 244, 283, 377, 410,
        ];
        assert_eq!(memory.row_ids(grams[0]), ids);
        let mut codes = [255; 2 * WIDTH];
        let mut scales = [-1.; 2 * HEADS];
        let mut bf16 = [0xffff; 2 * WIDTH];
        assert!(
            memory
                .gather_raw_into(&grams, &mut codes, &mut scales[..1])
                .is_err()
        );
        assert!(codes.iter().all(|&c| c == 255));
        memory
            .gather_raw_into(&grams, &mut codes, &mut scales)
            .unwrap();
        memory.gather_bf16_into(&grams, &mut bf16).unwrap();
        for (h, &row) in ids.iter().enumerate() {
            let row = row as usize;
            assert_eq!(scales[h], gain(row));
            for col in 0..HEAD_DIM {
                let i = (row + col) % pattern.len();
                assert_eq!(codes[h * HEAD_DIM + col], pattern[i]);
                assert_eq!(
                    bf16[h * HEAD_DIM + col],
                    f32_to_bf16(decoded[i] * gain(row))
                );
            }
        }
        assert_eq!(scales[HEADS..], [0.; HEADS]);
        assert_eq!(codes[WIDTH..], [0; WIDTH]);
        assert_eq!(bf16[WIDTH..], [0; WIDTH]);
    }
}
