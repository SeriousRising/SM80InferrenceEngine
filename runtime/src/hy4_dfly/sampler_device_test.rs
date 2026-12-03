use super::*;

/// Exercise the exact serving shortlist, nucleus, RNG and record decoder without
/// a model, target cache, or vocabulary head. Fixtures include a top-64 cutoff
/// through tied signed zeros, adjacent FP32 logits, and FP64 weight underflow.
#[test]
#[ignore = "requires an SM80 device and the authenticated DFly2 kernel pack"]
fn native_sampler() {
    let image = std::env::var_os("HY4_DFLY_RESIDENT_CUBIN").expect("set HY4_DFLY_RESIDENT_CUBIN");
    let digest = std::env::var("HY4_DFLY_CUBIN_SHA256").expect("set HY4_DFLY_CUBIN_SHA256");
    let pack = DflyKernelPack::open(Path::new(&image), &digest).unwrap();
    let ctx = Context::new(std::env::var("HY4_DFLY_DEVICE").unwrap().parse().unwrap()).unwrap();
    let stream = ctx.stream().unwrap();
    let kernels = Kernels::bind(&pack, &ctx).unwrap();
    let shortlist = [ctx.allocate(VOCAB).unwrap(), ctx.allocate(VOCAB).unwrap()];
    let proposal = upload::<u64>(&ctx, &stream, &vec![0u8; PROPOSAL_WORDS * 8]).unwrap();
    let weights = ctx.allocate::<f64>(VOCAB + 1).unwrap();
    let mut different_draws = 0;
    let mut different_supports = 0;
    let mut different_weights = 0;
    let mut max_ulp = 0;
    let mut tested_weights = 0;
    for (top_k, top_p, temp) in [
        (64, 1., 0.),
        (64, 1., 0.81),
        (64, 0.92, 0.37),
        (20, 0.95, 0.8),
        (1, 1., 1.),
    ] {
        let sampling = Sampling {
            top_k,
            top_p,
            temperature: temp,
            seed: 713,
            ..Sampling::GREEDY
        };
        let mut expected = Vec::new();
        let at = MAX_POSITIONS - BLOCK;
        for slot in 0..SLOTS {
            let mut scores = vec![f32::NEG_INFINITY; VOCAB];
            for i in 0..91usize {
                let id = (i * 3053 + 113 * slot) % VOCAB;
                scores[id] = match slot {
                    0 => {
                        if i % 2 == 0 {
                            -0.
                        } else {
                            0.
                        }
                    }
                    1 => f32::from_bits(1f32.to_bits() + (i % 19) as u32),
                    2 => -(((i * 37) % 91) as f32) * 9.13,
                    3 => ((i * 487) % 97) as f32 * 0.135_623_14,
                    _ => ((i + 3) as f32 * 0.018_981).ln(),
                };
            }
            let position = (at + 1 + slot) as u64;
            expected.push(
                HeadCandidates::from_dense(&scores)
                    .unwrap()
                    .propose(&sampling, position),
            );
            let raw = scores
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            let logits = upload::<f32>(&ctx, &stream, &raw).unwrap();
            DeviceSampler {
                stream: &stream,
                kernels: &kernels,
                logits: &logits,
                shortlist: &shortlist,
                proposal: &proposal,
                weights: &weights,
            }
            .choose(slot, position, &sampling)
            .unwrap();
            stream.synchronize().unwrap();
        }
        let header = ctx.allocate_pinned::<u64>(NARROW_WORDS).unwrap();
        let words = read_record(&ctx, &stream, &proposal, &header, &sampling, || {}).unwrap();
        let actual = unpack(&words, at, &sampling).unwrap();
        for (p, q) in expected.iter().zip(actual) {
            different_draws += usize::from(p.token != q.token);
            different_supports += usize::from(p.q.iter().map(|r| r.0).ne(q.q.iter().map(|r| r.0)));
            for ((_, a), (_, b)) in p.q.iter().zip(q.q) {
                tested_weights += 1;
                let ulp = a.to_bits().abs_diff(b.to_bits());
                different_weights += usize::from(ulp != 0);
                max_ulp = max_ulp.max(ulp);
            }
        }
    }
    eprintln!(
        "25 native DFly draws, {tested_weights} q entries, differing draws {different_draws}, differing supports {different_supports}, differing weights {different_weights}, max q ULP {max_ulp}"
    );
    assert_eq!(
        (different_draws, different_supports, different_weights),
        (0, 0, 0)
    );
}

/// Real authenticated FP32 vocabulary heads at two temperatures and two scales.
/// Each case checks all 604160 probabilities, five draws, and target
/// acceptance/residual decisions against fixed independently generated witnesses.
#[test]
#[ignore = "requires SM80, the authenticated wide DFly pack and production BF16 BOS capture"]
fn native_full_sampler() {
    use super::super::full_support_test::{WITNESSES, capture_logits};
    let (draft, target) = capture_logits();
    let image = std::env::var_os("HY4_DFLY_RESIDENT_CUBIN").unwrap();
    let digest = std::env::var("HY4_DFLY_CUBIN_SHA256").unwrap();
    let pack = DflyKernelPack::open(Path::new(&image), &digest).unwrap();
    let ctx = Context::new(std::env::var("HY4_DFLY_DEVICE").unwrap().parse().unwrap()).unwrap();
    let stream = ctx.stream().unwrap();
    let kernels = Kernels::bind(&pack, &ctx).unwrap();
    let shortlist = [ctx.allocate(VOCAB).unwrap(), ctx.allocate(VOCAB).unwrap()];
    let proposal = ctx.allocate::<u64>(PROPOSAL_WORDS).unwrap();
    let mut flags = ctx.allocate_pinned::<u64>(2 * SLOTS).unwrap();
    let weights = ctx.allocate::<f64>(VOCAB + 1).unwrap();
    for witness in WITNESSES {
        let sampling = witness.sampling();
        // Normal execution writes these per-slot validity flags in dfly_embedding.
        flags.as_mut_slice().unwrap().fill(0);
        stream
            .copy_from_host_subrange_async(&flags, 0, &proposal, 0, 2 * SLOTS)
            .unwrap();
        stream.synchronize().unwrap();
        for i in 0..SLOTS {
            let raw = draft[i * VOCAB..(i + 1) * VOCAB]
                .iter()
                .flat_map(|x| (x * witness.scale).to_le_bytes())
                .collect::<Vec<_>>();
            let logits = upload::<f32>(&ctx, &stream, &raw).unwrap();
            DeviceSampler {
                stream: &stream,
                kernels: &kernels,
                logits: &logits,
                shortlist: &shortlist,
                proposal: &proposal,
                weights: &weights,
            }
            .choose(i, 2 + i as u64, &sampling)
            .unwrap();
            stream.synchronize().unwrap();
        }
        let header = ctx.allocate_pinned::<u64>(NARROW_WORDS).unwrap();
        let words = read_record(&ctx, &stream, &proposal, &header, &sampling, || {}).unwrap();
        let actual = unpack(&words, 1, &sampling).unwrap();
        witness.check(&actual, &target);
        eprintln!(
            "native full q: temperature {} scale {}, {} exact probabilities, draws {:?}",
            witness.temperature,
            witness.scale,
            SLOTS * VOCAB,
            actual.each_ref().map(|p| p.token)
        );
    }

    // Check the same transport with a requested width just above 64 and an
    // incomplete sorted run. Partial masks, signed-zero ties and top-p give
    // all five records different lengths.
    for k in [65, 513] {
        let sampling = Sampling {
            temperature: 0.6,
            top_k: k,
            top_p: 0.89,
            seed: 713,
            ..Sampling::GREEDY
        };
        let mut expected = Vec::with_capacity(SLOTS);
        for i in 0..SLOTS {
            let mut scores = vec![f32::NEG_INFINITY; VOCAB];
            for j in 0..(9 + 173 * i) {
                let id = (j * 3191 + 17 * i) % VOCAB;
                scores[id] = if j % 3 == 0 {
                    -0.
                } else if j % 3 == 1 {
                    0.
                } else {
                    (j % 97) as f32 / 31. - 1.5
                };
            }
            expected.push(
                HeadCandidates::from_dense(&scores)
                    .unwrap()
                    .propose(&sampling, 2 + i as u64),
            );
            let raw = scores
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            let logits = upload::<f32>(&ctx, &stream, &raw).unwrap();
            DeviceSampler {
                stream: &stream,
                kernels: &kernels,
                logits: &logits,
                shortlist: &shortlist,
                proposal: &proposal,
                weights: &weights,
            }
            .choose(i, 2 + i as u64, &sampling)
            .unwrap();
            stream.synchronize().unwrap();
        }
        let header = ctx.allocate_pinned::<u64>(NARROW_WORDS).unwrap();
        let words = read_record(&ctx, &stream, &proposal, &header, &sampling, || {}).unwrap();
        assert_eq!(
            words.len(),
            WIDE_HEADER + 2 * expected.iter().map(|p| p.q.len()).sum::<usize>()
        );
        assert_eq!(unpack(&words, 1, &sampling).unwrap().as_slice(), expected);
    }
}

#[test]
fn compact_wide_record_checks_per_slot_extents_ids_and_probabilities() {
    let width = 65;
    let s = Sampling {
        top_k: width,
        temperature: 0.6,
        ..Sampling::GREEDY
    };
    let mut words = vec![0u64; WIDE_HEADER];
    let mut count = 0;
    for (i, n) in [2, 3, 5, 1, 65].into_iter().enumerate() {
        words[i] = (2 * i) as u64;
        words[SLOTS + i] = words[i];
        count += n;
        words[2 * SLOTS + i] = count as u64;
        for j in 0..n {
            words.extend([(2 * i + j) as u64, (1. / n as f64).to_bits()]);
        }
    }
    let rows = unpack(&words, 31, &s).unwrap();
    assert_eq!(rows.each_ref().map(|p| p.q.len()), [2, 3, 5, 1, 65]);
    for (at, new) in [
        (2 * SLOTS, 66),
        (2 * SLOTS + 1, 1),
        (WIDE_HEADER, 120832),
        (WIDE_HEADER + 2, 0),
        (WIDE_HEADER + 1, f64::NAN.to_bits()),
    ] {
        let mut broken = words.clone();
        broken[at] = new;
        assert!(unpack(&broken, 31, &s).is_err());
    }
    assert!(unpack(&words[..words.len() - 1], 31, &s).is_err());
}
