use super::*;
use crate::executor::sample::Proposal;
use std::path::PathBuf;

#[test]
fn trained_mla_gain_distinguishes_compiled_and_eager_rounding() {
    use super::super::MathVersion;
    use crate::executor::e1::f32_to_bf16;
    use crate::reference::decode_bf16;

    // First eight checkpoint values of model.dfly_layers.0.self_attn.q_a_layernorm.weight.
    let gain = [
        0x3f7f, 0x3f7f, 0x3f7a, 0x3f5e, 0x3f69, 0x3f66, 0x3f59, 0x3f65,
    ]
    .map(decode_bf16);
    let input = [-2., -1.5, -1., -0.5, 0.5, 1., 1.5, 2.];
    for (version, expected) in [
        (
            MathVersion::Production,
            [
                0xbfba, 0xbf8c, 0xbf37, 0xbea2, 0x3eaa, 0x3f28, 0x3f6e, 0x3fa7,
            ],
        ),
        (
            MathVersion::HfEager,
            [
                0xbfba, 0xbf8b, 0xbf37, 0xbea2, 0x3eaa, 0x3f28, 0x3f6d, 0x3fa7,
            ],
        ),
    ] {
        let mut output = input;
        backbone::mla_norm(&mut output, &gain, Arithmetic::Bf16, version);
        assert_eq!(output.map(f32_to_bf16), expected);
    }
}

fn row(token: i32) -> HeadCandidates {
    let mut logits = vec![0.; 10];
    logits[token as usize] = 5.;
    HeadCandidates::from_dense(&logits).unwrap()
}

#[test]
fn every_rejection_and_full_accept_commit_exact_input_prefix() {
    let sampler = SlotSampler::new(Sampling::GREEDY, 10);
    let draft = DraftBlock::test_greedy(10, 8, [1, 2, 3, 4, 5]);
    for accepted in 0..=SLOTS {
        let mut ids = vec![1, 2, 3, 4, 5, 7];
        ids[accepted] = 7;
        let rows = ids.into_iter().map(row).collect::<Vec<_>>();
        let checked = draft.verify(&rows, &sampler, |_| false).unwrap();
        assert_eq!(checked.accepted, accepted);
        assert_eq!(
            checked.emitted,
            [&[1, 2, 3, 4, 5][..accepted], &[7]].concat()
        );
        assert_eq!(
            checked.committed_inputs,
            [&[8][..], &[1, 2, 3, 4, 5][..accepted]].concat()
        );
        let mut serial = SlotSampler::new(Sampling::GREEDY, 10);
        for (index, &token) in checked.emitted.iter().enumerate() {
            let at = 10 + index as u64;
            let input = checked.committed_inputs[index] as i32;
            assert_eq!(
                draft
                    .verify_q1(index, &rows[index], &serial, at, input)
                    .unwrap(),
                (token, index < accepted),
            );
            serial.commit(&[i64::from(input)], at);
        }
    }
}

#[test]
fn q1_uses_original_q_and_counts_each_committed_input_once() {
    let scores = [1.5, 1., 1.25, 0.75];
    let rows: [_; SLOTS + 1] =
        std::array::from_fn(|_| HeadCandidates::from_dense(&scores).unwrap());
    let q = HeadCandidates::from_dense(&[0.8, 1.4, 0.7, 0.2]).unwrap();
    let (mut accept, mut reject, mut bonus, mut different_from_plain) = (0, 0, 0, 0);
    let mut history_changed_a_draw = false;
    for seed in 0..256 {
        let s = Sampling {
            temperature: 0.9,
            top_k: VOCAB as u32,
            frequency_penalty: 0.7,
            seed,
            ..Sampling::GREEDY
        };
        let start = 13usize;
        let proposals = std::array::from_fn(|i| q.propose(&s, (start + i + 1) as u64));
        let block = DraftBlock::test_proposals(start, 3, proposals, s);
        let initial = || {
            let mut sampler = SlotSampler::new(s, 11);
            sampler.commit(&[0, 3, 0], 10); // First 0 is in the prompt.
            sampler
        };
        let prior = initial();
        let expected = block.verify(&rows, &prior, |_| false).unwrap();
        let mut serial = initial();
        for (i, &expected_token) in expected.emitted.iter().enumerate() {
            let at = (start + i) as u64;
            let input = block.target_inputs()[i] as i32;
            let (token, matched) = block.verify_q1(i, &rows[i], &serial, at, input).unwrap();
            assert_eq!((token, matched), (expected_token, i < expected.accepted));
            if i == SLOTS {
                assert_eq!(token, rows[i].sample(&serial, at + 1, &[input]));
                bonus += 1;
            } else if matched {
                accept += 1;
                different_from_plain +=
                    usize::from(token != rows[i].sample(&serial, at + 1, &[input]));
            } else {
                reject += 1;
            }
            if i > 0 {
                history_changed_a_draw |=
                    block.verify_q1(i, &rows[i], &prior, at, input).unwrap().0 != token;
            }
            serial.commit(&[i64::from(input)], at);
        }
    }
    assert!(
        accept > 0 && reject > 0 && bonus > 0 && different_from_plain > 0 && history_changed_a_draw
    );
}

#[test]
fn q1_checks_index_absolute_position_input_and_sampler() {
    let block = DraftBlock::test_greedy(29, 7, [1, 2, 3, 4, 5]);
    let row = row(5);
    let sampler = SlotSampler::new(Sampling::GREEDY, 29);
    for (i, at, input) in [
        (6, 35, 5),
        (0, 28, 7),
        (1, 29, 1),
        (0, 29, 1),
        (2, 31, 1),
        (5, 34, 4),
    ] {
        assert!(block.verify_q1(i, &row, &sampler, at, input).is_err());
    }
    let changed = SlotSampler::new(
        Sampling {
            seed: 1,
            ..Sampling::GREEDY
        },
        29,
    );
    assert!(block.verify_q1(0, &row, &changed, 29, 7).is_err());
    // A bonus can repeat the last proposal ID without accepting another draft.
    assert_eq!(
        block.verify_q1(5, &row, &sampler, 34, 5).unwrap(),
        (5, false)
    );
}

#[test]
fn clipped_match_or_eos_is_pending_and_never_creates_a_bonus() {
    let sampler = SlotSampler::new(Sampling::GREEDY, 10);
    let draft = DraftBlock::test_greedy(10, 8, [1, 2, 3, 4, 5]);
    let rows = [1, 2, 3, 4, 5, 7].map(row);
    for limit in 1..=5 {
        let capped = draft.verify(&rows[..limit], &sampler, |_| false).unwrap();
        let stopped = draft
            .verify(&rows, &sampler, |id| id == limit as i32)
            .unwrap();
        assert_eq!(capped.emitted, stopped.emitted);
        assert_eq!(capped.accepted, limit);
        assert_eq!(capped.committed_inputs, draft.target_inputs()[..limit]);
        assert_eq!(stopped.committed_inputs, capped.committed_inputs);
    }
}

#[test]
fn greedy_uses_exact_f32_near_ties_and_first_id_for_signed_zero() {
    let high = f32::from_bits(1f32.to_bits() + 1);
    assert_eq!(
        HeadCandidates::from_dense(&[1., high, high])
            .unwrap()
            .argmax(),
        1
    );
    assert_eq!(
        HeadCandidates::from_dense(&[-0., 0., -1.])
            .unwrap()
            .argmax(),
        0
    );
    let mut values = vec![1.; 100];
    values[99] = high;
    let got = HeadCandidates::from_dense(&values).unwrap();
    assert_eq!(got.argmax(), 99);
    assert!(HeadCandidates::from_dense(&[0., f32::NAN]).is_err());
}

#[test]
fn sampled_partial_overlap_draws_residual_and_preserves_target_mass() {
    let p = HeadCandidates::from_dense(&[0.2f32.ln(), 0.3f32.ln(), 0.5f32.ln()]).unwrap();
    let q = HeadCandidates::from_dense(&[0.8f32.ln(), 0.2f32.ln(), f32::NEG_INFINITY]).unwrap();
    let mut counts = [0i32; 3];
    let mut rejected = 0;
    for seed in 0..16000 {
        let params = Sampling {
            temperature: 1.,
            top_k: 3,
            seed,
            ..Sampling::GREEDY
        };
        let sampler = SlotSampler::new(params, 17);
        let block = DraftBlock {
            anchor_position: 17,
            anchor: 2,
            sampling: params,
            kv_projection_launches: None,
            proposals: std::array::from_fn(|i| q.propose(&params, 18 + i as u64)),
        };
        let result = block
            .verify(std::slice::from_ref(&p), &sampler, |_| false)
            .unwrap();
        let token = result.emitted[0];
        if result.accepted == 0 {
            assert_eq!(block.proposals()[0].token, 0);
            assert!(token == 1 || token == 2);
            rejected += 1;
        }
        counts[token as usize] += 1;
    }
    assert!(rejected > 9000);
    for (count, expected) in counts.into_iter().zip([3200, 4800, 8000]) {
        assert!((count - expected).abs() < 200, "{counts:?}");
    }
}

#[test]
fn retry_reuses_positions_and_rejected_suffix_never_affects_penalties() {
    let s = Sampling {
        temperature: 1.,
        top_k: 1,
        presence_penalty: 10.,
        ..Sampling::GREEDY
    };
    let mut sampler = SlotSampler::new(s, 6);
    sampler.commit(&[1, 7], 5); // Last prompt ID 1 is excluded; reply ID 7 counts.
    let probs = HeadCandidates::from_dense(&[0., 6., 7., 5., 1., 0., 0., 8.]).unwrap();
    let block = DraftBlock {
        anchor: 2,
        anchor_position: 7,
        sampling: s,
        kv_projection_launches: None,
        proposals: std::array::from_fn(|i| Proposal {
            position: 8 + i as u64,
            token: if i == 0 { 1 } else { 7 },
            q: vec![(if i == 0 { 1 } else { 7 }, 1.)],
        }),
    };
    let rows = [&probs, &probs, &probs]
        .map(|_| HeadCandidates::from_dense(&[0., 6., 7., 5., 1., 0., 0., 8.]).unwrap());
    let a = block.verify(&rows, &sampler, |_| false).unwrap();
    let b = block.verify(&rows, &sampler, |_| false).unwrap();
    assert_eq!(a.emitted, vec![1, 3]);
    assert_eq!(a.emitted, b.emitted);
    assert_eq!(a.committed_inputs, vec![2, 1]);
    assert_eq!(sampler.committed_count(1), 0);
    sampler.commit(&a.committed_inputs, 7);
    assert_eq!(sampler.committed_count(7), 1);
    assert_eq!(sampler.committed_count(3), 0);
}

#[test]
#[ignore = "requires authenticated DFly2 weights and a completed target capture"]
fn checkpoint_capture() {
    let path =
        |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")));
    let package = path("HY4_DFLY_PACKAGE");
    let digest = std::env::var("HY4_DFLY_DIGEST")
        .expect("set the detached manifest SHA-256 in HY4_DFLY_DIGEST");
    let model = DflyModel::load(&package, &digest, &path("HY4_DFLY_CHECKPOINT")).unwrap();
    use crate::executor::hy4::{CaptureTrust, CheckedCapture};
    let trust = match std::env::var("HY4_DFLY_CAPTURE_TRUST").as_deref() {
        Err(_) | Ok("audited") => CaptureTrust::Audited,
        Ok("legacy-diagnostic") => CaptureTrust::LegacyDiagnostic,
        _ => panic!("HY4_DFLY_CAPTURE_TRUST must be audited or legacy-diagnostic"),
    };
    let checked = |path: &Path, key: &str| {
        std::env::var(key)
            .ok()
            .map(|digest| CheckedCapture::open(path, &digest, trust).unwrap())
    };
    let input = path("HY4_DFLY_INPUT");
    let mut state = match checked(&input, "HY4_DFLY_INPUT_SHA256") {
        Some(snapshot) => snapshot.restore(),
        None => Boundary::restore(&input),
    }
    .unwrap();
    let device = std::env::var("HY4_DFLY_DEVICE")
        .ok()
        .map(|s| Context::new(s.parse().unwrap()).unwrap());
    let anchor = std::env::var("HY4_DFLY_ANCHOR")
        .ok()
        .map(|s| s.parse().unwrap());
    let teacher = std::env::var("HY4_DFLY_TEACHER").ok().map(|s| {
        s.split(',')
            .map(|id| id.parse::<i32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .expect("four comma-separated teacher IDs")
    });
    let lib = std::env::var_os("HY4_DFLY_CUBLASLT").map(PathBuf::from);
    let env =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_owned());
    let sampling = Sampling {
        temperature: env("HY4_DFLY_TEMPERATURE", "0").parse().unwrap(),
        top_k: match env("HY4_DFLY_TOP_K", "64").parse::<i32>().unwrap() {
            -1 | 0 => VOCAB as u32,
            k if k > 0 && k <= VOCAB as i32 => k as u32,
            k => panic!("invalid Hy4 sampling width {k}"),
        },
        top_p: env("HY4_DFLY_TOP_P", "1").parse().unwrap(),
        seed: env("HY4_DFLY_SEED", "0").parse().unwrap(),
        ..Sampling::GREEDY
    };
    let mut cuda_backend = super::super::Backend::Cuda;
    let block = if let Some(cubin) = std::env::var_os("HY4_DFLY_RESIDENT_CUBIN") {
        cuda_backend = match std::env::var("HY4_DFLY_DEVICE_MATH").as_deref() {
            Err(_) | Ok("ordered") => super::super::Backend::CudaOrdered,
            Ok("tensor-cores") => super::super::Backend::Cuda,
            _ => panic!("HY4_DFLY_DEVICE_MATH must be ordered or tensor-cores"),
        };
        let ids = std::env::var("HY4_DFLY_EMBEDDING_ROWS").ok().map(|s| {
            s.split(',')
                .map(|t| t.parse::<i32>().unwrap())
                .collect::<Vec<_>>()
        });
        let rows = ids.as_ref().map(|v| {
            v.iter()
                .map(|&id| (id, model.weights.embedding_row(id).unwrap()))
                .collect::<Vec<_>>()
        });
        let pack = DflyKernelPack::open(
            Path::new(&cubin),
            &std::env::var("HY4_DFLY_CUBIN_SHA256")
                .expect("set the authenticated DFly image digest in HY4_DFLY_CUBIN_SHA256"),
        )
        .unwrap();
        model
            .capture_resident(
                &mut state,
                ResidentCapture {
                    device: device
                        .as_ref()
                        .expect("resident capture requires HY4_DFLY_DEVICE"),
                    pack: &pack,
                    cublaslt: lib.as_deref(),
                    backend: cuda_backend,
                    sampling,
                    anchor,
                    teacher: teacher.as_ref(),
                    embedding_rows: rows.as_deref(),
                },
            )
            .unwrap()
    } else {
        model
            .capture_proposal(
                &mut state,
                anchor,
                sampling,
                teacher.as_ref(),
                device.as_ref(),
                lib.as_deref(),
            )
            .unwrap()
    };
    // Reconstruct q from the complete logits on CPU, including every possible
    // residual-support token. A matched greedy ID alone cannot pass this check.
    let mut sampling_ok = true;
    let mut max_q_difference = 0f64;
    for (scores, p) in state
        .output_f32("dfly.logits")
        .unwrap()
        .1
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .zip(block.proposals())
    {
        let host = HeadCandidates::from_dense(scores)
            .unwrap()
            .propose(&sampling, p.position);
        sampling_ok &= host.token == p.token && host.q.len() == p.q.len();
        for ((host_id, host_q), (id, q)) in host.q.iter().zip(&p.q) {
            sampling_ok &= host_id == id;
            max_q_difference = max_q_difference.max((host_q - q).abs());
        }
    }
    eprintln!(
        "DFly draws {:?}, CPU sample matches {sampling_ok}, maximum q difference {max_q_difference:e}",
        block.proposals().each_ref().map(|p| p.token)
    );
    eprintln!(
        "DFly previous {:?}, greedy {:?}",
        state.output_i64("dfly.previous_ids").unwrap().1,
        state.output_i64("dfly.greedy_ids").unwrap().1
    );
    let reference = std::env::var_os("HY4_DFLY_REFERENCE");
    let parity = reference.map(|r| {
        let path = Path::new(&r);
        match checked(path, "HY4_DFLY_REFERENCE_SHA256") {
            Some(snapshot) => snapshot.compare(&state),
            None => state.compare(path),
        }
        .unwrap()
    });
    let backend = match (device.is_some(), state.arithmetic().unwrap()) {
        (true, _) => cuda_backend,
        (false, Arithmetic::Fp32) => super::super::Backend::CpuF32,
        (false, Arithmetic::Bf16) => super::super::Backend::CpuBf16,
    };
    state.save(&path("HY4_DFLY_OUTPUT"), backend).unwrap();
    assert!(
        sampling_ok && max_q_difference == 0.,
        "DFly device proposal differs from CPU sampling"
    );
    if let Some((report, passed)) = parity {
        assert!(passed, "{report}");
    }
}
