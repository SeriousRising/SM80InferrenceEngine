use super::*;
use crate::executor::sample::{self, Proposal, Stream};
use sha2::{Digest, Sha256};

fn unrestricted(temperature: f32) -> Sampling {
    Sampling {
        temperature,
        top_k: VOCAB as u32,
        top_p: 1.,
        seed: 713,
        ..Sampling::GREEDY
    }
}

#[test]
fn uniform_full_vocab_plain_draft_and_finite_q_residual() {
    let row = HeadCandidates::from_dense(&vec![0.; VOCAB]).unwrap();
    let pos = 12;
    for temp in [0.9, 0.6] {
        let s = unrestricted(temp);
        assert_eq!(sampling_widths(&s), (VOCAB, VOCAB));
        let sampler = SlotSampler::new(s, 0);
        let index = |stream, n| (sample::uniform(s.seed, pos, stream) * n as f64) as i32;
        assert_eq!(row.sample(&sampler, pos, &[]), index(Stream::Plain, VOCAB));
        let proposal = row.propose(&s, pos);
        assert_eq!(proposal.q.len(), VOCAB);
        assert_eq!(proposal.token, index(Stream::Draft, VOCAB));
        assert!(proposal.token >= 64);
        assert!(
            proposal
                .q
                .iter()
                .enumerate()
                .all(|(i, &(id, p))| id == i as i32 && p == 1. / VOCAB as f64)
        );
        // q is uniform on 0..64. A rejection has uniform residual over every
        // remaining ID. This tests the verifier even when the proposal is bounded.
        let q = Proposal {
            position: pos,
            token: 5,
            q: (0..64).map(|id| (id, 1. / 64.)).collect(),
        };
        assert!(sample::uniform(s.seed, pos, Stream::Accept) > 64. / VOCAB as f64);
        let block = DraftBlock {
            anchor_position: pos as usize - 1,
            anchor: 17,
            proposals: std::array::from_fn(|_| q.clone()),
            sampling: s,
            kv_projection_launches: None,
        };
        let result = block
            .verify(std::slice::from_ref(&row), &sampler, |_| false)
            .unwrap();
        assert_eq!(result.accepted, 0);
        assert_eq!(result.emitted, [64 + index(Stream::Residual, VOCAB - 64)]);
        assert_eq!(result.committed_inputs, [17]);
    }
}

#[test]
fn penalties_rank_before_any_cutoff_and_masks_never_receive_mass() {
    let mut logits = vec![f32::NEG_INFINITY; VOCAB];
    logits[..64].fill(4.);
    logits[VOCAB - 1] = 3.;
    let row = HeadCandidates::from_dense(&logits).unwrap();
    for temperature in [0., 0.6] {
        for (repetition, presence, frequency) in [(2., 0., 0.), (1., 2., 0.), (1., 0., 2.)] {
            let s = Sampling {
                temperature,
                top_k: 1,
                repetition_penalty: repetition,
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..Sampling::GREEDY
            };
            let mut sampler = SlotSampler::new(s, 0);
            sampler.commit(&(0..63i64).collect::<Vec<_>>(), 0);
            // Token 63 is the uncommitted anchor. All 64 raw winners have
            // therefore appeared. Only the candidate originally ranked 65th wins.
            assert_eq!(row.sample(&sampler, 64, &[63]), VOCAB as i32 - 1);
            let draft = DraftBlock::test_point_mass(63, 63, [0; SLOTS], s);
            let result = draft
                .verify(std::slice::from_ref(&row), &sampler, |_| false)
                .unwrap();
            assert_eq!(result.emitted, [VOCAB as i32 - 1]);
            assert_eq!(result.committed_inputs, [63]);
            assert_eq!(sampler.committed_count(63), 0);
        }
    }
    let mut small = vec![f32::NEG_INFINITY; 200];
    small[5] = 0.;
    small[100] = -45.;
    small[190] = -46.;
    let tiny = HeadCandidates::from_dense(&small)
        .unwrap()
        .propose(&unrestricted(0.9), 11);
    assert_eq!(
        tiny.q.iter().map(|p| p.0).collect::<Vec<_>>(),
        [5, 100, 190]
    );
    assert!(tiny.q.iter().all(|p| p.1 > 0.));
}

// Hashes and draws are fixed independent CPython/glibc results on the real
// production capture. The serialized q consists of little-endian i32 ID and
// f64 probability pairs in descending score / ascending ID order, slots 0..4.
pub(super) struct Witness {
    pub(super) temperature: f32,
    pub(super) scale: f32,
    q_hash: &'static str,
    draws: [i32; SLOTS],
    plain: [i32; SLOTS],
    verified: [i32; SLOTS],
}

pub(super) const WITNESSES: &[Witness] = &[
    Witness {
        temperature: 0.9,
        scale: 1.0,
        q_hash: "0a89403caefa24bc6e2e0faa0e5166a6e801e5e01937fa56d2767b27a88498be",
        draws: [1001, 220, 16, 220, 3712],
        plain: [28522, 3625, 621, 26851, 33694],
        verified: [25396, 9343, 33647, 72, 90370],
    },
    Witness {
        temperature: 0.6,
        scale: 1.0,
        q_hash: "3c805594065fb2745e991d09d3d07418761182d65ab42e68acedc9b6fc60966a",
        draws: [516, 220, 516, 220, 18],
        plain: [4189, 1692, 20961, 8451, 12985],
        verified: [2659, 348, 273, 562, 18],
    },
    Witness {
        temperature: 0.9,
        scale: 0.0625,
        q_hash: "2ef2454e11eb7f5f93a766f36c5714216af704bd3694fb6243b2dfd0cf6c545f",
        draws: [109866, 102262, 21286, 14014, 76789],
        plain: [54920, 105878, 114024, 29381, 88157],
        verified: [109866, 102262, 21286, 14014, 76789],
    },
    Witness {
        temperature: 0.6,
        scale: 0.0625,
        q_hash: "ed12753fe1b54a9bb7c037109e85f1c46c9de32020fc1761275e699a58a8d4ea",
        draws: [677, 42637, 84221, 119720, 3718],
        plain: [88701, 84703, 19220, 47675, 36950],
        verified: [677, 42637, 84221, 119720, 3718],
    },
];

pub(super) fn capture_logits() -> (Vec<f32>, Vec<f32>) {
    let path = std::env::var_os("HY4_DFLY_INPUT")
        .expect("set HY4_DFLY_INPUT to the production BF16 BOS capture");
    let file = crate::host_tensors::MappedFile::open(std::path::Path::new(&path)).unwrap();
    let bytes = file.bytes();
    assert_eq!(
        crate::execution_package::sha256(bytes).hex(),
        "44ef7032bf384c5106bed0fd36af5a0f39a3a365940d7b4e5e1e025bc9790237"
    );
    let offset = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..offset]).unwrap();
    let read = |name: &str, rows: usize| {
        let t = &header[name];
        assert_eq!(t["dtype"], "F32");
        assert_eq!(t["shape"], serde_json::json!([1, rows, VOCAB]));
        let bounds = t["data_offsets"].as_array().unwrap();
        let raw = &bytes[offset + bounds[0].as_u64().unwrap() as usize
            ..offset + bounds[1].as_u64().unwrap() as usize];
        assert_eq!(raw.len(), rows * VOCAB * 4);
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>()
    };
    let draft = read("dfly.logits", SLOTS);
    let target = read("target.logits", 1);
    (draft, target)
}

impl Witness {
    pub(super) fn sampling(&self) -> Sampling {
        unrestricted(self.temperature)
    }

    pub(super) fn check(&self, actual: &[Proposal; SLOTS], target: &[f32]) {
        let s = self.sampling();
        let sampler = SlotSampler::new(s, 0);
        let scores = target.iter().map(|x| x * self.scale).collect::<Vec<_>>();
        let target = HeadCandidates::from_dense(&scores).unwrap();
        let mut hash = Sha256::new();
        let mut touched_tail = false;
        for (i, p) in actual.iter().enumerate() {
            assert_eq!(p.q.len(), VOCAB);
            assert_eq!(p.token, self.draws[i]);
            for &(id, prob) in &p.q {
                hash.update(id.to_le_bytes());
                hash.update(prob.to_le_bytes());
            }
            touched_tail |= p.q.iter().position(|x| x.0 == p.token).unwrap() >= 64;
            assert_eq!(p.position, 2 + i as u64);
            assert_eq!(target.sample(&sampler, p.position, &[]), self.plain[i]);
            assert_eq!(
                sample::verify_dense(&scores, target.argmax(), &s, p.position, |_| 0, Some(p)),
                self.verified[i]
            );
        }
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, self.q_hash);
        if self.scale < 1. {
            assert!(touched_tail);
        }
    }
}

#[test]
#[ignore = "requires HY4_DFLY_INPUT pointing to the pinned production BF16 BOS capture"]
fn actual_full_sampler_cpu() {
    let (draft, target) = capture_logits();
    for witness in WITNESSES {
        let draws = std::array::from_fn(|i| {
            let scores = draft[i * VOCAB..(i + 1) * VOCAB]
                .iter()
                .map(|v| v * witness.scale)
                .collect::<Vec<_>>();
            HeadCandidates::from_dense(&scores)
                .unwrap()
                .propose(&witness.sampling(), 2 + i as u64)
        });
        witness.check(&draws, &target);
    }
}

#[test]
fn equal_full_laws_accept_all_and_draw_a_plain_bonus() {
    let s = unrestricted(0.6);
    let sampler = SlotSampler::new(s, 1);
    let logits: Vec<_> = (0..151).map(|i| ((i * 23) % 71) as f32 / 13.).collect();
    let rows: [_; SLOTS + 1] =
        std::array::from_fn(|_| HeadCandidates::from_dense(&logits).unwrap());
    let block = DraftBlock {
        anchor: 41,
        anchor_position: 13,
        sampling: s,
        proposals: std::array::from_fn(|i| rows[i].propose(&s, 14 + i as u64)),
        kv_projection_launches: None,
    };
    let verified = block.verify(&rows, &sampler, |_| false).unwrap();
    let mut expected: Vec<_> = block.proposals().iter().map(|q| q.token).collect();
    expected.push(rows[SLOTS].sample(&sampler, 19, &expected));
    assert_eq!(verified.accepted, SLOTS);
    assert_eq!(verified.emitted, expected);
    assert_eq!(verified.committed_inputs, block.target_inputs());
}
