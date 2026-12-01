//! CPU replay of independently captured, externally pinned HF Q1 target and AngelSpec rows.
use super::*;
use crate::executor::hy4::{CaptureTrust, CheckedCapture, VOCAB};
use crate::executor::sample::{self, Proposal, SlotSampler, Stream};
use crate::hy4_dfly::HeadCandidates;
use std::path::{Path, PathBuf};

pub(super) struct Replay {
    ids: Vec<u32>,
    logits: Vec<f32>,
    draft: Option<(Sampling, [Proposal; 5])>,
}

impl Replay {
    pub(super) fn row(&self, at: usize, ids: &[u32]) -> Result<&[f32], String> {
        if ids.len() != 1 || self.ids.get(at) != ids.first() {
            return Err(format!("HF capture has no Q1 row for {ids:?} at {at}"));
        }
        Ok(&self.logits[at * VOCAB..(at + 1) * VOCAB])
    }

    pub(super) fn block(&self, at: usize, anchor: i32, s: Sampling) -> Result<DraftBlock, String> {
        let (params, proposals) = self
            .draft
            .as_ref()
            .ok_or("no recorded draft at this history")?;
        if at != 1 || self.ids.get(at).copied() != Some(anchor as u32) || *params != s {
            return Err(
                "proposal request does not match the recorded HF history or sampler".into(),
            );
        }
        Ok(DraftBlock::test_proposals(at, anchor, proposals.clone(), s))
    }
}

fn root() -> PathBuf {
    std::env::var_os("HY4_Q1_REFERENCE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.local/hy4-reference"))
}

fn pinned(path: &Path, sha: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        crate::execution_package::sha256(&bytes).hex(),
        sha,
        "{}",
        path.display()
    );
    bytes
}

fn target(path: &Path, sha: &str, q1: bool) -> Replay {
    let capture = CheckedCapture::open(path, sha, CaptureTrust::Audited).unwrap();
    let boundary = capture.restore().unwrap();
    let ids: Vec<_> = boundary.tokens().iter().map(|&t| t as u32).collect();
    let meta = capture.metadata().unwrap();
    let schedule: Vec<Value> =
        serde_json::from_str(meta["schedule_calls"].as_str().unwrap()).unwrap();
    if q1 {
        assert_eq!(meta["schedule_terminal_head"], "q1-last-row");
        assert_eq!(schedule.len(), ids.len());
        for (i, call) in schedule.iter().enumerate() {
            assert_eq!(
                (call["past"].as_u64(), call["query"].clone()),
                (Some(i as u64), json!([ids[i]]))
            );
            assert_eq!(call["head_rows"], 1);
            assert_eq!(call["retained_query_rows"], 1);
        }
    } else {
        assert!(
            schedule
                .iter()
                .any(|call| call["query"].as_array().unwrap().len() > 1)
        );
    }
    let (shape, data) = boundary.output_f32("target.logits").unwrap();
    assert_eq!(shape, [1, ids.len(), VOCAB]);
    Replay {
        ids,
        logits: data.to_vec(),
        draft: None,
    }
}

struct Sidecar {
    header: Value,
    data: Vec<u8>,
    start: usize,
}

impl Sidecar {
    fn open(path: &Path, sha: &str) -> Self {
        let data = pinned(path, sha);
        let start = 8 + usize::try_from(u64::from_le_bytes(data[..8].try_into().unwrap())).unwrap();
        let header = serde_json::from_slice(&data[8..start]).unwrap();
        Self {
            header,
            data,
            start,
        }
    }
    fn tensor(&self, name: &str, dtype: &str, rows: usize, width: usize) -> &[u8] {
        let h = &self.header[name];
        assert_eq!(h["dtype"], dtype);
        assert_eq!(h["shape"], json!([rows, VOCAB]));
        let [begin, end]: [usize; 2] = serde_json::from_value(h["data_offsets"].clone()).unwrap();
        assert_eq!(end - begin, rows * VOCAB * width);
        &self.data[self.start + begin..self.start + end]
    }
    fn probabilities(&self, name: &str, rows: usize) -> Vec<f64> {
        self.tensor(name, "F64", rows, 8)
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

fn distribution(scores: &[f32], s: Sampling) -> Vec<(usize, f64)> {
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    if s.is_greedy() {
        return vec![(ids[0], 1.)];
    }
    ids.truncate(s.top_k as usize);
    let maximum = f64::from(scores[ids[0]]);
    let mut weights: Vec<_> = ids
        .into_iter()
        .map(|id| {
            (
                id,
                ((f64::from(scores[id]) - maximum) / f64::from(s.temperature)).exp(),
            )
        })
        .collect();
    let total: f64 = weights.iter().map(|x| x.1).sum();
    let mut sum = 0.;
    let mut n = 0;
    for &(_, w) in &weights {
        n += 1;
        sum += w;
        if s.top_p < 1. && sum >= f64::from(s.top_p) * total {
            break;
        }
    }
    weights.truncate(n);
    for (_, w) in &mut weights {
        *w /= sum;
    }
    weights
}

fn dense(entries: &[(usize, f64)]) -> Vec<f64> {
    let mut by_id = vec![0.; VOCAB];
    for &(id, weight) in entries {
        by_id[id] = weight;
    }
    by_id
}
fn draw(law: &[(usize, f64)], uniform: f64) -> i32 {
    let mut remaining = uniform * law.iter().map(|p| p.1).sum::<f64>();
    for &(id, prob) in law {
        if remaining < prob {
            return id as i32;
        }
        remaining -= prob;
    }
    law.last().unwrap().0 as i32
}

// Enumerate the complete marginal of accept/reject across all proposed IDs,
// including IDs that exist in only one of p and q. No finite-seed frequency estimate.
fn marginal(p: &[f64], q: &[f64]) -> f64 {
    let accepted: Vec<_> = p.iter().zip(q).map(|(&p, &q)| p.min(q)).collect();
    let rejection: f64 = q.iter().zip(&accepted).map(|(q, keep)| q - keep).sum();
    let residual: f64 = p.iter().zip(q).map(|(p, q)| (p - q).max(0.)).sum();
    assert!((rejection - residual).abs() < 5e-12);
    p.iter()
        .zip(q)
        .zip(&accepted)
        .map(|((&p, &q), keep)| {
            let replacement = if residual > 0. {
                rejection * (p - q).max(0.) / residual
            } else {
                0.
            };
            (keep + replacement - p).abs()
        })
        .sum::<f64>()
        / 2.
}

fn proposal(scores: &[f32], s: Sampling, at: u64) -> Proposal {
    if s.is_greedy() {
        let token = HeadCandidates::from_dense(scores).unwrap().argmax();
        Proposal {
            position: at,
            token,
            q: vec![(token, 1.)],
        }
    } else {
        sample::draft_dense(scores, &s, at)
    }
}

const CASES: [(&str, &str, i32, i32); 4] = [
    (
        "dfly_greedy",
        "57b9fa2d331d6c0a63a5f97e1e9b2713707ca552376de629e3615057ebc617bd",
        220,
        17,
    ),
    (
        "dfly_seed713_t09",
        "ae40f98f8aa34e11f47d06884acf8f43f9831304f2bf1e0a3bcd9f5d5d0d5e0c",
        92956,
        2340,
    ),
    (
        "dfly_seed713_t06",
        "a30345d184d2cd21a4f659b63e90692fcca217a1d3947ab36a52d2da207e2827",
        25966,
        983,
    ),
    (
        "dfly_seed6_t08",
        "0c6cec45c16008589eed4fae48f52e7ad3c3b4f8beb0aaa3832ea6f3c7a4560a",
        72,
        18,
    ),
];

#[test]
#[ignore = "requires pinned HF Q1 and AngelSpec artifacts under HY4_Q1_REFERENCE_ROOT/q1-verify"]
fn audited_conditional_laws_and_normal_scheduler_ingress() {
    use config::VerificationPolicy::{PlainQ1, SerialQ1};
    let dir = root().join("q1-verify");
    for (name, sha, plain_bos, correction) in CASES {
        let spec: Value =
            serde_json::from_slice(&pinned(&dir.join(format!("{name}.json")), sha)).unwrap();
        let input = |key: &str| dir.join(spec[key]["file"].as_str().unwrap());
        let pin = |key: &str| spec[key]["sha256"].as_str().unwrap();
        let mut replay = target(&input("full"), pin("full"), true);
        let law = Sidecar::open(&input("law"), pin("law"));
        assert_eq!(law.header["__metadata__"]["target_sha256"], pin("full"));
        let s = Sampling {
            seed: spec["seed"].as_u64().unwrap(),
            temperature: spec["temperature"].as_f64().unwrap() as f32,
            top_k: crate::serve::openai::hy4_top_k(spec["top_k"].as_i64().unwrap()).unwrap(),
            top_p: spec["top_p"].as_f64().unwrap() as f32,
            ..Sampling::GREEDY
        };
        let p = law.probabilities("p", 6);
        let q = law.probabilities("q", 5);
        let raw: Vec<_> = law
            .tensor("draft_logits", "F32", 5, 4)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let drafts: [Proposal; 5] =
            std::array::from_fn(|i| proposal(&raw[i * VOCAB..(i + 1) * VOCAB], s, i as u64 + 2));
        let actual: Vec<_> = drafts.iter().map(|d| d.token).collect();
        assert_eq!(spec["draws"], json!(actual));
        let mut sampler = SlotSampler::new(s, 1);
        let block = DraftBlock::test_proposals(1, 220, drafts.clone(), s);
        let mut max_tv = 0.0_f64;
        for (i, row) in replay.logits[VOCAB..].chunks_exact(VOCAB).enumerate() {
            let scores = HeadCandidates::from_dense(row).unwrap();
            let at = i as u64 + 2;
            let input = block.target_inputs()[i] as i32;
            let plain = distribution(row, s);
            let by_id = dense(&plain);
            assert!(
                by_id
                    .iter()
                    .zip(&p[i * VOCAB..])
                    .take(VOCAB)
                    .all(|(a, b)| (a - b).abs() < 1e-12)
            );
            assert_eq!(
                scores.sample(&sampler, at, &[input]),
                draw(&plain, sample::uniform(s.seed, at, Stream::Plain))
            );
            let (token, matched) = block
                .verify_q1(i, &scores, &sampler, at - 1, input)
                .unwrap();
            if i == 0 {
                assert_eq!((token, matched), (correction, false));
                assert_eq!(spec["pending_anchor"], token);
            }
            if let Some(d) = drafts.get(i) {
                let mut actual_q = vec![0.; VOCAB];
                for &(id, prob) in &d.q {
                    actual_q[id as usize] = prob;
                }
                assert!(
                    actual_q
                        .iter()
                        .zip(&q[i * VOCAB..])
                        .take(VOCAB)
                        .all(|(a, b)| (a - b).abs() < 1e-12)
                );
                max_tv = max_tv.max(marginal(&by_id, &actual_q));
            } else {
                assert!(!matched);
                assert_eq!(token, scores.sample(&sampler, at, &[input]));
            }
            // Rows after a rejection are separate teacher-forced histories from the capture.
            sampler.commit(&[i64::from(input)], at - 1);
        }
        assert!(max_tv < 5e-12);
        if name == "dfly_seed713_t09" {
            // Test both sides of the historical shortlist boundary on the same actual fixed prefix.
            let scores = &replay.logits[VOCAB..2 * VOCAB];
            for width in [1, 20, 64, 65, 128, 4096, VOCAB as u32] {
                let config = Sampling { top_k: width, ..s };
                let p = distribution(scores, config);
                let d = std::array::from_fn(|i| {
                    proposal(&raw[i * VOCAB..(i + 1) * VOCAB], config, 2 + i as u64)
                });
                let by_id = dense(&p);
                let q = dense(&distribution(&raw[..VOCAB], config));
                assert!(marginal(&by_id, &q) < 5e-12);
                let id = d[0].token as usize;
                let keep = sample::uniform(s.seed, 2, Stream::Accept) * q[id] < by_id[id];
                let expected = if keep {
                    id as i32
                } else {
                    let residual: Vec<_> = p
                        .iter()
                        .filter_map(|&(id, w)| (w > q[id]).then_some((id, w - q[id])))
                        .collect();
                    draw(&residual, sample::uniform(s.seed, 2, Stream::Residual))
                };
                let block = DraftBlock::test_proposals(1, 220, d, config);
                let head = HeadCandidates::from_dense(scores).unwrap();
                let sampler = SlotSampler::new(config, 1);
                assert_eq!(
                    block.verify_q1(0, &head, &sampler, 1, 220).unwrap(),
                    (expected, keep)
                );
                assert_eq!(
                    head.sample(&sampler, 2, &[220]),
                    draw(&p, sample::uniform(s.seed, 2, Stream::Plain))
                );
            }
        }
        replay.draft = Some((s, drafts));
        let replay = Arc::new(replay);
        let mut digests = vec![];
        for policy in [PlainQ1, SerialQ1] {
            let (mut engine, audit) = scheduler_with_policy("B", 0, policy, None, ());
            audit.lock().unwrap().replay = Some(replay.clone());
            // Only the greedy normal request naturally follows the captured 220 anchor.
            let expected = if s.is_greedy() {
                vec![plain_bos, correction]
            } else {
                vec![plain_bos]
            };
            engine
                .submit_sampled(42, vec![120000], expected.len(), s)
                .unwrap();
            let output = tokens(&finish(&mut engine), 42);
            assert_eq!(output, expected);
            assert!(
                audit
                    .lock()
                    .unwrap()
                    .runs
                    .iter()
                    .all(|(_, _, row)| row.len() == 1)
            );
            digests.push(
                crate::execution_package::sha256(
                    &output
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .hex(),
            );
        }
        assert_eq!(digests[0], digests[1]);
        println!(
            "{name}: BOS={plain_bos} fixed_anchor_220_correction={correction} max_conditional_TV={max_tv:e} normal_output_sha256={}",
            digests[0]
        );
    }
}

#[test]
#[ignore = "requires pinned HF Q1 and historical multirow controls under HY4_Q1_REFERENCE_ROOT"]
fn audited_q1_prefix_is_invariant_to_the_future_filler() {
    let paths = [
        (
            "q1-verify/forced_71.safetensors",
            "d432d88176c2fa2dc75248c519f1eeb87b4184615fabdce60254ef61cbbef83a",
        ),
        (
            "q1-verify/forced_89.safetensors",
            "7b8c93945d06e0d4a19e87ab8ed19b2b89358a7d9065e3a39101d28088ab8c76",
        ),
        (
            "scheduled-w7/verify_reference.safetensors",
            "dd3e14063b0dd9d93e3613acd0cb66d223269b75bdbf9d8b03daee0587b92d1f",
        ),
        (
            "scheduled-w7/verify_reference_pad89.safetensors",
            "28c99556e058abcceb1ce4a5b6cd327dce3abf51046e773c108392337557e730",
        ),
    ];
    let cases: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(i, (name, sha))| target(&root().join(name), sha, i < 2))
        .collect();
    assert_eq!(cases[0].ids, [120000, 42, 42, 71]);
    assert_eq!(cases[1].ids, [120000, 42, 42, 89]);
    for i in 0..3 * VOCAB {
        assert_eq!(cases[0].logits[i].to_bits(), cases[1].logits[i].to_bits());
    }
    for (i, witness) in [(1, 0.0302398355128693), (2, 0.12664276533294752)] {
        let left = &cases[2].logits[i * VOCAB..(i + 1) * VOCAB];
        let right = &cases[3].logits[i * VOCAB..(i + 1) * VOCAB];
        let p = dense(&distribution(left, HY4_MODEL_CARD));
        let q = dense(&distribution(right, HY4_MODEL_CARD));
        let tv = p.iter().zip(q).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.;
        assert!(
            (tv - witness).abs() < 1e-7,
            "row {i}, historical multirow TV {tv}"
        );
        assert_eq!(
            HeadCandidates::from_dense(left).unwrap().argmax(),
            HeadCandidates::from_dense(right).unwrap().argmax()
        );
    }
}

#[test]
#[ignore = "requires complete normally sampled HF/AngelSpec blocks under HY4_Q1_REFERENCE_ROOT/q1-normal-bos"]
fn audited_normal_bos_uses_its_own_five_draw_block_and_cache_for_serial_and_plain() {
    use config::VerificationPolicy::{PlainQ1, SerialQ1};
    let dir = root().join("q1-normal-bos");
    let index: Value = serde_json::from_slice(&pinned(
        &dir.join("normal-bos-proposals.json"),
        "7d072e366e95f5c9f8a0b3451b5e48a92ea85312076fec736b7aaf75ef832147",
    ))
    .unwrap();
    assert_eq!(
        index["verification_manifest_sha256"],
        "a2e7f1991f900a570e83ee35b9751cef154b75b33a2ce288ee2ce9586d70b2d2"
    );
    for (name, anchor, correction) in [
        ("normal_seed713_t09", 92956, 268),
        ("normal_seed713_t06", 25966, 22584),
        ("normal_seed6_t08", 72, 28),
    ] {
        let case = &index["cases"][name];
        let source = |v: &Value| {
            (
                dir.join(v["file"].as_str().unwrap()),
                v["sha256"].as_str().unwrap().to_owned(),
            )
        };
        let (path, hash) = source(&case["target_verification"]);
        let spec: Value = serde_json::from_slice(&pinned(&path, &hash)).unwrap();
        let (path, hash) = source(&spec["release"]);
        let mut replay = target(&path, &hash, true);
        assert_eq!(replay.ids, [120000, anchor as u32]);
        assert_eq!(spec["pending_anchor"], correction);
        let (path, hash) = source(&case["proposal"]);
        let proposal_bank = Sidecar::open(&path, &hash);
        let s = Sampling {
            temperature: case["temperature"].as_f64().unwrap() as f32,
            top_p: case["top_p"].as_f64().unwrap() as f32,
            top_k: crate::serve::openai::hy4_top_k(case["top_k"].as_i64().unwrap()).unwrap(),
            seed: case["seed"].as_u64().unwrap(),
            ..Sampling::GREEDY
        };
        let raw: Vec<_> = proposal_bank
            .tensor("draft_logits", "F32", 5, 4)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let draws: [Proposal; 5] =
            std::array::from_fn(|i| proposal(&raw[i * VOCAB..(i + 1) * VOCAB], s, 2 + i as u64));
        assert_eq!(case["draws"], json!(draws.each_ref().map(|d| d.token)));
        let q = proposal_bank.probabilities("q", 5);
        for (i, d) in draws.iter().enumerate() {
            let mut actual = vec![0.; VOCAB];
            for &(id, p) in &d.q {
                actual[id as usize] = p;
            }
            assert!(
                actual
                    .iter()
                    .zip(&q[i * VOCAB..])
                    .take(VOCAB)
                    .all(|(a, b)| (a - b).abs() < 1e-12)
            );
        }
        let p = distribution(&replay.logits[VOCAB..], s);
        assert!(marginal(&dense(&p), &q[..VOCAB]) < 5e-12);
        let ordinary = draw(&p, sample::uniform(s.seed, 2, Stream::Plain));
        replay.draft = Some((s, draws));
        let replay = Arc::new(replay);
        for (policy, second) in [(PlainQ1, ordinary), (SerialQ1, correction)] {
            let (mut engine, audit) = scheduler_with_policy("B", 0, policy, None, ());
            audit.lock().unwrap().replay = Some(replay.clone());
            engine.submit_sampled(3, vec![120000], 2, s).unwrap();
            let out = tokens(&finish(&mut engine), 3);
            assert_eq!(out, [anchor, second]);
            let audit = audit.lock().unwrap();
            assert_eq!(
                audit.runs,
                [(0, 0, vec![120000]), (0, 1, vec![anchor as u32])]
            );
            assert_eq!(audit.drafts.len(), usize::from(policy == SerialQ1));
            println!("{name} {} actual normal output={out:?}", policy.name());
        }
    }
}

#[test]
#[ignore = "requires the independently recorded HF six-Q1 forced-match control"]
fn audited_six_serial_forwards_match_plain_greedy_through_the_bonus() {
    use config::VerificationPolicy::{PlainQ1, SerialQ1};
    let mut replay = target(
        &root().join("q1-verify/forced_all_accept.safetensors"),
        "ca414c912e0faccafb81644edc2f33f1f8927241a6ab8e7ad74ee559af4a00d1",
        true,
    );
    let expected: Vec<_> = replay
        .logits
        .chunks_exact(VOCAB)
        .map(|r| HeadCandidates::from_dense(r).unwrap().argmax())
        .collect();
    assert_eq!(expected, [220, 17, 13, 16, 13, 17, 220]);
    let s = Sampling::GREEDY;
    // A deliberately forced all-match law exercises the real HF bonus row.
    // The initial real greedy AngelSpec proposal rejects and is checked separately.
    replay.draft = Some((
        s,
        std::array::from_fn(|i| {
            let token = replay.ids[i + 2] as i32;
            Proposal {
                position: i as u64 + 2,
                token,
                q: vec![(token, 1.)],
            }
        }),
    ));
    let reference = Arc::new(replay);
    let mut hashes = vec![];
    for policy in [PlainQ1, SerialQ1] {
        let (mut engine, audit) = scheduler_with_policy("B", 0, policy, None, ());
        audit.lock().unwrap().replay = Some(reference.clone());
        engine.submit_sampled(3, vec![120000], 7, s).unwrap();
        let ids = tokens(&finish(&mut engine), 3);
        assert_eq!(ids, expected);
        hashes.push(
            crate::execution_package::sha256(
                &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
            .hex(),
        );
        assert_eq!(
            audit
                .lock()
                .unwrap()
                .runs
                .iter()
                .map(|(_, past, ids)| (*past, ids.clone()))
                .collect::<Vec<_>>(),
            reference
                .ids
                .iter()
                .enumerate()
                .map(|(i, &x)| (i, vec![x]))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(hashes[0], hashes[1]);
    println!(
        "audited six-Q1 all-match greedy k0/k5 output SHA256={}",
        hashes[0]
    );
}
