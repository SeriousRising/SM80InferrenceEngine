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
    let shortlist = [
        ctx.allocate(TOP_ROWS).unwrap(),
        ctx.allocate(TOP_ROWS).unwrap(),
    ];
    let proposal = upload::<u64>(&ctx, &stream, &vec![0u8; PROPOSAL_WORDS * 8]).unwrap();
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
            }
            .choose(slot, position, &sampling)
            .unwrap();
            stream.synchronize().unwrap();
        }
        let count = if sampling.is_greedy() {
            SLOTS
        } else {
            PROPOSAL_WORDS
        };
        let host = ctx.allocate_pinned::<u64>(count).unwrap();
        stream.copy_to_host_range(&proposal, 0, &host).unwrap();
        let actual = unpack(host.as_slice().unwrap(), at, &sampling).unwrap();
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
