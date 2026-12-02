use super::*;
use crate::executor::hy4::dfly::resident::kv_projection::{self, Candidate};

const PREFIXES: [(&str, usize, i32, &str); 3] = [
    (
        "cold32_prefill",
        32,
        40,
        "a6c360c97568ab51e4573a4223959ce779705d4b3bd4154f4669c8bd4d78de92",
    ),
    (
        "cold32_q1_1",
        33,
        1134,
        "d3a2928c573c85b29213c94c2260fe1d61bd22aa2c679bae671932b6a2a7486f",
    ),
    (
        "cold32_q1_2",
        34,
        17024,
        "68f7311e0e7ac9156c78cca25310b16e9c74566ac678f408bcaa86eb29b8da9f",
    ),
];

fn kv_inputs() -> (DflyModel, DflyKernelPack, Boundary) {
    let model = DflyModel::load(
        &path("HY4_DFLY_GATE_PACKAGE"),
        DRAFT_MANIFEST,
        &path("HY4_DFLY_GATE_CHECKPOINT"),
    )
    .unwrap();
    let pack = DflyKernelPack::open(&path("HY4_DFLY_GATE_CUBIN"), DRAFT_CUBIN).unwrap();
    (model, pack, bos())
}

fn cold_prefix(name: &str, pin: &str) -> Boundary {
    let file = path("HY4_DFLY_GATE_CASES").join(format!("{name}.safetensors"));
    assert_eq!(sha256(&std::fs::read(&file).unwrap()).hex(), pin);
    Boundary::restore(&file).unwrap()
}

fn check_result(control: &(DraftBlock, Trace), candidate: &(DraftBlock, Trace), at: usize) {
    let (a, x) = control;
    let (b, y) = candidate;
    assert_eq!(a.anchor, b.anchor);
    assert_eq!(a.anchor_position, at);
    assert_eq!(a.anchor_position, b.anchor_position);
    assert_eq!(a.proposals(), b.proposals());
    assert_eq!(q_bytes(a.proposals()), q_bytes(b.proposals()));
    let previous = std::iter::once(i64::from(a.anchor))
        .chain(
            a.proposals()
                .iter()
                .take(SLOTS - 1)
                .map(|p| i64::from(p.token)),
        )
        .collect::<Vec<_>>();
    assert!(matches!(&y["dfly.previous_ids"], Array::I64(_, ids) if ids == &previous));
    assert_eq!(
        b.proposals().each_ref().map(|p| p.position),
        std::array::from_fn(|slot| (at + slot + 1) as u64)
    );
    super::super::super::super::backbone::verify_trace(x).unwrap();
    super::super::super::super::backbone::verify_trace(y).unwrap();
    assert_eq!(x.keys().collect::<Vec<_>>(), y.keys().collect::<Vec<_>>());
    for (key, a) in x {
        match (a, &y[key]) {
            (Array::F32(shape, a), Array::F32(other, b)) => {
                assert_eq!(shape, other);
                assert!(
                    a.iter()
                        .map(|f| f.to_bits())
                        .eq(b.iter().map(|f| f.to_bits())),
                    "{key}"
                );
            }
            (Array::I64(shape, a), Array::I64(other, b)) => {
                assert_eq!(shape, other);
                assert_eq!(a, b, "{key}");
            }
            _ => panic!("different DFly trace dtype for {key}"),
        }
    }
}

fn check_bos(result: &(DraftBlock, Trace), case: &Value) {
    let expected = archived(case);
    let proposals = reference_proposals(&expected, sampling(case));
    assert_eq!(q_bytes(result.0.proposals()), q_bytes(&proposals));
    assert_eq!(q_digest(result.0.proposals()), case["q_sha256"]);
    assert_eq!(
        json!(result.0.proposals().each_ref().map(|p| p.token)),
        case["draws"]
    );
    for (key, narrow) in [("dfly.logits", false), ("dfly.corrected", true)] {
        let Array::F32(shape, actual) = &result.1[key] else {
            panic!("{key}")
        };
        let raw = expected.field(key, if narrow { "BF16" } else { "F32" }, shape);
        let archived_bits = if narrow {
            raw.chunks_exact(2)
                .map(|b| u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16)
                .collect::<Vec<_>>()
        } else {
            raw.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        assert!(
            actual.iter().map(|v| v.to_bits()).eq(archived_bits),
            "{key}"
        );
    }
}

fn run_trace<'c>(
    draft: &ResidentDfly<'c>,
    stream: &Stream<'c>,
    input: &Inputs<'_, 'c>,
    anchor: i32,
    sampling: Sampling,
) -> (DraftBlock, Trace) {
    let mut trace = Trace::new();
    let block = DeviceRun {
        model: draft,
        stream,
        blas: None,
    }
    .propose(input, anchor, sampling, None, Some(&mut trace))
    .unwrap();
    (block, trace)
}

fn run_mock<'c>(
    draft: &ResidentDfly<'c>,
    stream: &Stream<'c>,
    input: &Inputs<'_, 'c>,
    anchor: i32,
    case: &Value,
) -> ((DraftBlock, Trace), Vec<mock::LaunchRecord>) {
    let sampling = sampling(case);
    let expected = archived(case);
    let mut reference = reference_proposals(&expected, sampling);
    for (slot, p) in reference.iter_mut().enumerate() {
        p.position = (input.prefix.position + slot + 1) as u64;
    }
    mock::clear_launches();
    mock::clear_calls();
    let previous_downloads = mock::downloads().len();
    let sizes = queue_proposal_trace(&draft.scratch, &expected, &reference, sampling);
    let result = run_trace(draft, stream, input, anchor, sampling);
    assert_eq!(mock::downloads()[previous_downloads..], sizes);
    (result, mock::launches())
}

#[test]
#[ignore = "isolated W22 GPU gate requiring the pinned cubins, checkpoint and production target captures"]
fn dfly_kv_full_five_physical() {
    let (model, pack_image, bos) = kv_inputs();
    let ordinal = std::env::var("HY4_DFLY_GATE_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let ctx = Context::new(ordinal).unwrap();
    let uuid = ctx
        .device_uuid()
        .unwrap()
        .iter()
        .map(|n| format!("{n:02x}"))
        .collect::<String>();
    assert_eq!(
        uuid,
        [
            "a8100439634227fcdd1af8dddf7e07c2",
            "f03b4a7910cd4acf47debe6a4d056cd8"
        ][ordinal as usize]
    );
    let stream = ctx.stream().unwrap();
    let head = upload::<u16>(&ctx, &stream, model.weights.head_bytes()).unwrap();
    let mut candidate = Some(Candidate::bind(&ctx, &path("HY4_DFLY_KV_CUBIN"), true).unwrap());
    let mut draft = ResidentDfly::load_embeddings(
        &model,
        &ctx,
        &stream,
        &pack_image,
        Backend::CudaOrdered,
        None,
        2 << 20,
        None,
    )
    .unwrap();
    let cases = checked_cases();
    for (name, at, anchor, pin) in std::iter::once(("bos", 1, ANCHOR, INPUT_PIN)).chain(PREFIXES) {
        let cold;
        let state = if at == 1 {
            &bos
        } else {
            cold = cold_prefix(name, pin);
            &cold
        };
        let (prefix, bytes) = pack(state).unwrap();
        assert_eq!((prefix.len, prefix.position), (at, at));
        let cache = upload::<u8>(&ctx, &stream, &bytes).unwrap();
        let input = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        for case in cases["cases"].as_array().unwrap() {
            let mut s = sampling(case);
            if at > 1 && s.is_greedy() {
                s.seed = 17;
            }
            let control = run_trace(&draft, &stream, &input, anchor, s);
            draft.kv_projection = candidate.take();
            draft
                .kv_projection
                .as_ref()
                .unwrap()
                .measure
                .set(s.is_greedy());
            let our = run_trace(&draft, &stream, &input, anchor, s);
            candidate = draft.kv_projection.take();
            check_result(&control, &our, at);
            if at == 1 {
                check_bos(&our, case);
            }
            println!(
                "DFLY_KV_PROPOSAL {}",
                json!({
                    "ordinal": ordinal, "uuid": uuid, "prefix": name, "prefix_sha256": pin,
                    "cache_sha256": sha256(&bytes).hex(), "target_layers": TARGET_LAYERS,
                    "anchor": anchor, "position": at, "mode": case["mode"],
                    "seed": s.seed, "top_k": s.top_k, "top_p": s.top_p, "temperature": s.temperature,
                    "ids": our.0.proposals().each_ref().map(|p| p.token),
                    "positions": our.0.proposals().each_ref().map(|p| p.position),
                    "support": our.0.proposals().each_ref().map(|p| p.q.len()),
                    "raw_logits_each_arm": SLOTS * VOCAB, "q_sha256": q_digest(our.0.proposals()),
                })
            );
        }
    }
}

#[test]
#[ignore = "requires the pinned checkpoint, cubins and trained proposal captures; uses the driver mock"]
fn dfly_kv_full_five_trained_mock() {
    let (model, pack_image, bos) = kv_inputs();
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 1).unwrap();
    let stream = ctx.stream().unwrap();
    let head = upload::<u16>(&ctx, &stream, model.weights.head_bytes()).unwrap();
    let cases = checked_cases();
    let cases = cases["cases"].as_array().unwrap();
    let rows = compact_rows(
        &model,
        cases
            .iter()
            .flat_map(|c| archived(c).ids("dfly.previous_ids"))
            .map(|i| i as i32)
            .chain(PREFIXES.map(|(_, _, anchor, _)| anchor)),
    );
    let mut draft = ResidentDfly::load_embeddings(
        &model,
        &ctx,
        &stream,
        &pack_image,
        Backend::CudaOrdered,
        Some(&rows),
        0,
        None,
    )
    .unwrap();
    let mut candidate = Some(Candidate::bind(&ctx, &path("HY4_DFLY_KV_CUBIN"), false).unwrap());
    for (name, at, anchor, pin) in std::iter::once(("bos", 1, ANCHOR, INPUT_PIN)).chain(PREFIXES) {
        let cold;
        let state = if at == 1 {
            &bos
        } else {
            cold = cold_prefix(name, pin);
            &cold
        };
        let (prefix, bytes) = pack(state).unwrap();
        assert_eq!((prefix.len, prefix.position), (at, at));
        let cache = upload::<u8>(&ctx, &stream, &bytes).unwrap();
        let input = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        for case in cases {
            let (control, a) = run_mock(&draft, &stream, &input, anchor, case);
            draft.kv_projection = candidate.take();
            let (our, b) = run_mock(&draft, &stream, &input, anchor, case);
            candidate = draft.kv_projection.take();
            check_result(&control, &our, at);
            assert_eq!(control.0.kv_projection_launches(), None);
            assert_eq!(our.0.kv_projection_launches(), Some([at + BLOCK, SLOTS]));
            if at == 1 {
                check_bos(&our, case);
            }
            assert_eq!(a.len(), b.len());
            let mut layer = 0;
            let mut head_count = 0;
            for (i, (old, new)) in a.iter().zip(&b).enumerate() {
                if new.name == kv_projection::ENTRY {
                    let shape = [at + BLOCK, kv_projection::N, KV_RANK];
                    assert_eq!(old.name, "dfly_ordered_matmul");
                    assert_eq!(old.arguments[3..], shape.map(|n| n as u64));
                    assert_eq!(new.arguments[..3], old.arguments[..3]);
                    assert_eq!(new.arguments[3], shape[0] as u64);
                    assert_eq!(new.grid, [448, shape[0].div_ceil(4) as u32, 1]);
                    assert_eq!(new.block, [32, 1, 1]);
                    let gather = &b[i - 1];
                    let select = &b[i - 2];
                    assert_eq!(gather.name, "dfly_gather");
                    assert_eq!(select.name, "dfly_selection");
                    let paired = &prefix.layers[layer];
                    assert_eq!(
                        select.arguments[0],
                        cache.raw_address() + paired.selection.offset
                    );
                    assert_eq!(gather.arguments[0], cache.raw_address() + paired.kv.offset);
                    assert_eq!(gather.arguments[5], new.arguments[0]);
                    let attention = b[i + 1..]
                        .iter()
                        .take_while(|dispatch| dispatch.name != "dfly_gather")
                        .find(|dispatch| dispatch.name == "dfly_attention")
                        .unwrap();
                    assert_eq!(attention.arguments[1], new.arguments[2]);
                    let weights = format!("{layer}.self_attn.kv_b_proj");
                    assert_eq!(
                        draft
                            .bf(&format!("{weights}.weight"))
                            .unwrap()
                            .raw_address(),
                        new.arguments[1]
                    );
                    layer += 1;
                } else {
                    assert_eq!(
                        (&old.name, old.grid, old.block, &old.arguments),
                        (&new.name, new.grid, new.block, &new.arguments)
                    );
                }
                if new.name == "hy4_ordered_fp32_head" {
                    head_count += 1;
                    assert_eq!(new.arguments[1], head.raw_address());
                }
            }
            assert_eq!(layer, SLOTS);
            assert_eq!(head_count, SLOTS);
            println!(
                "DFLY_KV_MOCK {}",
                json!({"prefix": name, "mode": case["mode"], "layers": layer, "heads": head_count})
            );
        }
    }
}
