use super::*;
use crate::cuda::ffi::mock;
use crate::execution_package::sha256;
use crate::executor::hy4_resident::OrderedHeadSingletonSource;
use crate::executor::sample::Proposal;
use serde_json::{Value, json};

use super::super::super::proposal_head::{DRAFT_CUBIN, DRAFT_MANIFEST};

const INPUT_PIN: &str = "6fe7c3f00e4ff24e1a6f71c76adb77e3b6732e6853db8dee597c4bd6b1bec6ad";
const ANCHOR: i32 = 220;

#[path = "correction_graph_test.rs"]
mod correction_graph_test;

fn path(name: &str) -> std::path::PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("set {name}"))
        .into()
}

fn inputs() -> (
    DflyModel,
    DflyKernelPack,
    OrderedHeadSingletonSource,
    Boundary,
) {
    let model = DflyModel::load(
        &path("HY4_DFLY_GATE_PACKAGE"),
        DRAFT_MANIFEST,
        &path("HY4_DFLY_GATE_CHECKPOINT"),
    )
    .unwrap();
    let cubin = DflyKernelPack::open(&path("HY4_DFLY_GATE_CUBIN"), DRAFT_CUBIN).unwrap();
    let head = OrderedHeadSingletonSource::open(&path("HY4_DFLY_GATE_HEAD")).unwrap();
    (model, cubin, head, bos())
}

fn bos() -> Boundary {
    let file = path("HY4_DFLY_GATE_CASES").join("bos.safetensors");
    assert_eq!(sha256(&std::fs::read(&file).unwrap()).hex(), INPUT_PIN);
    Boundary::restore(&file).unwrap()
}

fn q_bytes(proposals: &[Proposal; SLOTS]) -> Vec<u8> {
    proposals
        .iter()
        .flat_map(|p| {
            p.q.iter()
                .flat_map(|&(id, prob)| id.to_le_bytes().into_iter().chain(prob.to_le_bytes()))
        })
        .collect()
}

fn q_digest(proposals: &[Proposal; SLOTS]) -> String {
    sha256(&q_bytes(proposals)).hex()
}

fn checked_cases() -> Value {
    let bytes = std::fs::read(path("HY4_DFLY_GATE_CASES").join("cases.json")).unwrap();
    let expected = std::env::var("HY4_DFLY_GATE_CASES_SHA256").unwrap();
    assert_eq!(sha256(&bytes).hex(), expected);
    serde_json::from_slice(&bytes).unwrap()
}

fn sampling(case: &Value) -> Sampling {
    Sampling {
        temperature: case["temperature"].as_f64().unwrap() as f32,
        top_k: case["top_k"].as_u64().unwrap() as u32,
        top_p: case["top_p"].as_f64().unwrap() as f32,
        seed: case["seed"].as_u64().unwrap(),
        ..Sampling::GREEDY
    }
}

fn reference_proposals(expected: &Capture, sampling: Sampling) -> [Proposal; SLOTS] {
    let scores: Vec<_> = expected
        .field("dfly.logits", "F32", &[1, SLOTS, VOCAB])
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    std::array::from_fn(|i| {
        HeadCandidates::from_dense(&scores[i * VOCAB..(i + 1) * VOCAB])
            .unwrap()
            .propose(&sampling, (2 + i) as u64)
    })
}

#[test]
#[ignore = "requires the pinned proposal captures; CPU only"]
fn proposal_head_captured_proposal_laws() {
    for case in checked_cases()["cases"].as_array().unwrap() {
        let proposals = reference_proposals(&archived(case), sampling(case));
        assert_eq!(json!(proposals.each_ref().map(|p| p.token)), case["draws"]);
        assert_eq!(q_digest(&proposals), case["q_sha256"]);
        println!(
            "DFLY_PROPOSAL_REFERENCE {}",
            json!({"mode": case["mode"], "q_bytes": q_bytes(&proposals).len()})
        );
    }
}

struct Capture {
    bytes: Vec<u8>,
    header: Value,
    data: usize,
}

impl Capture {
    fn field(&self, name: &str, dtype: &str, shape: &[usize]) -> &[u8] {
        let field = &self.header[name];
        assert_eq!(field["dtype"], dtype);
        assert_eq!(field["shape"], json!(shape));
        let lo = field["data_offsets"][0].as_u64().unwrap() as usize;
        let hi = field["data_offsets"][1].as_u64().unwrap() as usize;
        &self.bytes[self.data + lo..self.data + hi]
    }

    fn ids(&self, name: &str) -> Vec<i64> {
        self.field(name, "I64", &[1, SLOTS])
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| i64::from_le_bytes(bytes))
            .collect()
    }
}

fn archived(case: &Value) -> Capture {
    let file = path("HY4_DFLY_GATE_CASES").join(case["capture"].as_str().unwrap());
    let bytes = std::fs::read(&file).unwrap();
    assert_eq!(json!(sha256(&bytes).hex()), case["capture_sha256"]);
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = serde_json::from_slice(&bytes[8..data]).unwrap();
    Capture {
        bytes,
        header,
        data,
    }
}

fn compact_rows<'a>(
    model: &'a DflyModel,
    ids: impl IntoIterator<Item = i32>,
) -> Vec<(i32, &'a [u8])> {
    ids.into_iter()
        .chain([MASK_TOKEN, ANCHOR])
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .map(|id| (id, model.weights.embedding_row(id).unwrap()))
        .collect()
}

#[test]
#[ignore = "requires the pinned DFly checkpoint, W15 BOS, W17 DFly pack and W22 cubin; uses the CUDA mock"]
fn proposal_head_dispatches_every_autoregressive_slot() {
    let (model, pack_image, head_image, state) = inputs();
    let (prefix, bytes) = pack(&state).unwrap();
    let rows = compact_rows(&model, [516, 220, 1366]);
    let expected_ids = [516u64, 220, 516, 220, 1366];
    for candidate in [None, Some(&head_image)] {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 1).unwrap();
        let stream = ctx.stream().unwrap();
        let cache = upload::<u8>(&ctx, &stream, &bytes).unwrap();
        let head = upload::<u16>(&ctx, &stream, model.weights.head_bytes()).unwrap();
        let draft = ResidentDfly::load_embeddings(
            &model,
            &ctx,
            &stream,
            &pack_image,
            Backend::CudaOrdered,
            Some(&rows),
            0,
            candidate,
        )
        .unwrap();
        let run = DeviceRun {
            model: &draft,
            stream: &stream,
            blas: None,
        };
        let input = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        for sampling in [
            Sampling::GREEDY,
            Sampling {
                top_k: 20,
                temperature: 0.8,
                top_p: 0.95,
                seed: 6,
                ..Sampling::GREEDY
            },
            Sampling {
                top_k: VOCAB as u32,
                temperature: 0.9,
                seed: 713,
                ..Sampling::GREEDY
            },
        ] {
            let mut words = expected_ids.to_vec();
            let wide = sampling.top_k as usize > TOP_K_MAX;
            if !sampling.is_greedy() {
                words.extend(expected_ids);
                if wide {
                    words.extend(1..=SLOTS as u64);
                    mock::queue_download_contents(
                        draft.scratch.proposal.raw_address() + (WIDE_HEADER * 8) as u64,
                        expected_ids
                            .iter()
                            .flat_map(|&id| [id, 1f64.to_bits()])
                            .flat_map(u64::to_le_bytes)
                            .collect(),
                    );
                } else {
                    for id in expected_ids {
                        words.extend([1, id, 1f64.to_bits()]);
                        words.extend(std::iter::repeat_n(0, DIST_WORDS - 3));
                    }
                }
            }
            mock::queue_download_contents(
                draft.scratch.proposal.raw_address(),
                words.into_iter().flat_map(u64::to_le_bytes).collect(),
            );
            mock::clear_launches();
            let block = run.propose(&input, ANCHOR, sampling, None, None).unwrap();
            assert_eq!(
                block.proposals().each_ref().map(|p| p.token as u64),
                expected_ids
            );
            let launches = mock::launches();
            let heads: Vec<_> = launches
                .iter()
                .enumerate()
                .filter(|(_, r)| r.name.starts_with("hy4_ordered_fp32_head"))
                .collect();
            assert_eq!(heads.len(), SLOTS);
            let embeds: Vec<_> = launches
                .iter()
                .enumerate()
                .filter(|(_, r)| r.name == "dfly_embedding")
                .collect();
            let chooses: Vec<_> = launches
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.name
                        == if wide {
                            "dfly_wide_choose"
                        } else {
                            "dfly_choose"
                        }
                })
                .collect();
            assert_eq!(embeds.len(), SLOTS);
            assert_eq!(chooses.len(), SLOTS);
            for (slot, &(offset, projection)) in heads.iter().enumerate() {
                let (embedding, predecessor) = embeds[slot];
                let (choice, draw) = chooses[slot];
                assert!(embedding < offset - 2 && offset < choice);
                if slot + 1 < SLOTS {
                    assert!(choice < embeds[slot + 1].0);
                }
                let expected_anchor = if slot == 0 {
                    ANCHOR as u64
                } else {
                    u32::MAX as u64
                };
                assert_eq!(
                    &predecessor.arguments[4..],
                    &[expected_anchor, slot.saturating_sub(1) as u64, slot as u64]
                );
                let residual = &launches[offset - 2];
                let widen = &launches[offset - 1];
                assert_eq!(residual.name, "dfly_residual");
                assert_eq!(widen.name, "dfly_widen");
                assert_eq!(
                    widen.arguments,
                    [
                        residual.arguments[0],
                        draft.scratch.head_input.raw_address(),
                        HIDDEN as u64
                    ]
                );
                let (name, grid, threads, fourth) = if candidate.is_some() {
                    ("hy4_ordered_fp32_head_singleton_v1", 3776, 128, VOCAB)
                } else {
                    ("hy4_ordered_fp32_head", VOCAB as u32, 4, HIDDEN)
                };
                assert_eq!(
                    (projection.name.as_str(), projection.grid, projection.block),
                    (name, [grid, 1, 1], [threads, 1, 1])
                );
                assert_eq!(
                    projection.arguments,
                    [
                        widen.arguments[1],
                        head.raw_address(),
                        draft.scratch.logits.raw_address(),
                        fourth as u64
                    ]
                );
                let first = &launches[offset + 1];
                assert_eq!(
                    first.name,
                    if wide {
                        "dfly_sort_tiles"
                    } else {
                        "dfly_top_first"
                    }
                );
                assert_eq!(first.arguments[0], projection.arguments[2]);
                assert_eq!(draw.arguments[1], projection.arguments[2]);
                assert_eq!(draw.arguments[if wide { 4 } else { 3 }], slot as u64);
                assert_eq!(
                    draw.arguments.last().copied(),
                    Some((prefix.position + slot + 1) as u64)
                );
            }
        }
    }
}

#[test]
#[ignore = "operator gate requiring an SM80 device, real checkpoint and pinned trained proposal captures"]
fn proposal_head_full_five_physical() {
    full_five_physical(false);
}

#[test]
#[ignore = "operator gate requiring SM80, the checkpoint and pinned trained proposal captures"]
fn proposal_correction_graph_full_five_physical() {
    full_five_physical(true);
}

fn full_five_physical(compare_graph: bool) {
    full_five(compare_graph, false);
}

#[test]
#[ignore = "requires the pinned trained proposal fixtures; uses the driver mock"]
fn proposal_correction_graph_full_five_mock() {
    full_five(true, true);
}

fn full_five(compare_graph: bool, with_mock: bool) {
    let (model, pack, head, _) = inputs();
    let ordinal: i32 = std::env::var("HY4_DFLY_GATE_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let device = if with_mock {
        mock::reset();
        Context::with_driver(mock::driver(), ordinal).unwrap()
    } else {
        Context::new(ordinal).unwrap()
    };
    for case in checked_cases()["cases"].as_array().unwrap() {
        let expected = archived(case);
        let native_previous = expected.ids("dfly.previous_ids");
        let rows = compact_rows(&model, native_previous.iter().map(|&v| v as i32));
        let reference = reference_proposals(&expected, sampling(case));
        assert_eq!(q_digest(&reference), case["q_sha256"]);
        let run = |image, graph| {
            let mut capture_state = bos();
            let mut expected_downloads = Vec::new();
            let block = model
                .capture_resident_with_head(
                    &mut capture_state,
                    ResidentCapture {
                        device: &device,
                        pack: &pack,
                        cublaslt: None,
                        backend: Backend::CudaOrdered,
                        anchor: Some(ANCHOR),
                        sampling: sampling(case),
                        teacher: None,
                        embedding_rows: Some(&rows),
                    },
                    image,
                    graph,
                    |draft| {
                        if with_mock {
                            mock::clear_uploads();
                            mock::clear_launches();
                            mock::clear_graph_launches();
                            expected_downloads = queue_proposal_trace(
                                &draft.scratch,
                                &expected,
                                &reference,
                                sampling(case),
                            );
                        }
                    },
                )
                .unwrap();
            if with_mock {
                assert_eq!(mock::downloads(), expected_downloads);
                assert_eq!(mock::graph_launch_count(), if graph { SLOTS } else { 0 });
                let launches = mock::launches();
                assert_eq!(
                    launches.iter().filter(|r| r.name == "dfly_widen").count(),
                    if graph { 0 } else { SLOTS }
                );
                assert_eq!(
                    launches
                        .iter()
                        .filter(|r| r.name.starts_with("hy4_ordered_fp32_head"))
                        .count(),
                    SLOTS
                );
                assert_eq!(
                    launches
                        .iter()
                        .filter(|r| matches!(r.name.as_str(), "dfly_choose" | "dfly_wide_choose"))
                        .count(),
                    SLOTS
                );
            }
            let (shape, corrected) = capture_state.output_f32("dfly.corrected").unwrap();
            assert_eq!(shape, [1, SLOTS, HIDDEN]);
            let raw = expected.field("dfly.corrected", "BF16", shape);
            assert_eq!(raw.len(), corrected.len() * 2);
            assert!(
                corrected.iter().map(|x| x.to_bits()).eq(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&bytes| u32::from(u16::from_le_bytes(bytes)) << 16)),
                "corrected BF16 words differ for {}",
                case["mode"]
            );

            let (shape, logits) = capture_state.output_f32("dfly.logits").unwrap();
            assert_eq!(shape, [1, SLOTS, VOCAB]);
            let raw = expected.field("dfly.logits", "F32", shape);
            assert_eq!(raw.len(), logits.len() * 4);
            assert!(
                logits.iter().map(|x| x.to_bits()).eq(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&bytes| u32::from_le_bytes(bytes))),
                "raw logits differ for {}",
                case["mode"]
            );

            for name in ["dfly.previous_ids", "dfly.greedy_ids"] {
                assert_eq!(
                    capture_state.output_i64(name).unwrap().1,
                    expected.ids(name)
                );
            }
            assert_eq!(
                json!(block.proposals().each_ref().map(|p| p.token)),
                case["draws"]
            );
            assert_eq!(
                block.proposals().each_ref().map(|p| p.position),
                [2, 3, 4, 5, 6]
            );
            assert_eq!(q_bytes(block.proposals()), q_bytes(&reference));
            let digests: Vec<_> = corrected
                .chunks_exact(HIDDEN)
                .map(|row| {
                    let bf16: Vec<_> = row.iter()
                        .flat_map(|word| ((word.to_bits() >> 16) as u16).to_le_bytes())
                        .collect();
                    let widened: Vec<_> = row.iter().flat_map(|word| word.to_le_bytes()).collect();
                    json!({"bf16_sha256": sha256(&bf16).hex(), "widened_sha256": sha256(&widened).hex()})
                })
                .collect();
            (block, digests)
        };
        let (original, digests) = run(None, false);
        let (candidate, candidate_digests) = run(Some(&head), false);
        assert_eq!(original.proposals(), candidate.proposals());
        assert_eq!(digests, candidate_digests);
        if compare_graph {
            for image in [None, Some(&head)] {
                let (graph, graph_digests) = run(image, true);
                assert_eq!(original.proposals(), graph.proposals());
                assert_eq!(q_bytes(original.proposals()), q_bytes(graph.proposals()));
                assert_eq!(digests, graph_digests);
            }
            println!(
                "{} {}",
                if with_mock {
                    "DFLY_CORRECTION_PROPOSAL_MOCK"
                } else {
                    "DFLY_CORRECTION_PROPOSAL_CASE"
                },
                json!({
                    "ordinal": ordinal, "mode": case["mode"], "capture_sha256": case["capture_sha256"],
                    "arms": ["eager_incumbent", "eager_singleton", "graph_incumbent", "graph_singleton"],
                    "graph_nodes": CORRECTION_GRAPH_NODES, "corrected_digests": digests,
                    "raw_logits_each_arm": SLOTS * VOCAB, "raw_corrected_each_arm": SLOTS * HIDDEN,
                    "draws": case["draws"], "q_sha256": q_digest(original.proposals()),
                    "q_bytes": q_bytes(original.proposals()).len(), "positions": [2, 3, 4, 5, 6],
                })
            );
        }
        println!(
            "DFLY_PROPOSAL_CASE {}",
            json!({
                "ordinal": ordinal, "mode": case["mode"], "capture_sha256": case["capture_sha256"],
                "raw_logits_each_arm": SLOTS * VOCAB, "raw_corrected_each_arm": SLOTS * HIDDEN,
                "draws": case["draws"], "q_sha256": case["q_sha256"],
            })
        );
    }
}

fn queue_proposal_trace(
    scratch: &Scratch<'_>,
    expected: &Capture,
    proposals: &[Proposal; SLOTS],
    sampling: Sampling,
) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut queue = |address, bytes: &[u8]| {
        sizes.push(bytes.len());
        mock::queue_download_contents(address, bytes.to_vec());
    };
    for layer in 0..SLOTS {
        for (name, source, width) in [
            ("q_b_proj.last_input", &scratch.qa, 1024),
            ("q_b_proj.last_output", &scratch.q, HEADS * QK),
            ("linear_gate.last_input", &scratch.norm, HIDDEN),
            ("linear_gate.last_output", &scratch.gate, HEADS * QK),
            ("o_proj.last_input", &scratch.up, HEADS * QK),
            ("o_proj.last_output", &scratch.delta, HIDDEN),
        ] {
            queue(
                source.raw_address() + ((BLOCK - 1) * width * 2) as u64,
                expected.field(
                    &format!("dfly.layer.{layer}.{name}"),
                    "BF16",
                    &[1, 1, width],
                ),
            );
        }
        queue(
            scratch.hidden.raw_address(),
            expected.field(
                &format!("dfly.layer.{layer}.hidden"),
                "BF16",
                &[1, BLOCK, HIDDEN],
            ),
        );
    }
    queue(
        scratch.hidden.raw_address(),
        expected.field("dfly.hidden", "BF16", &[1, BLOCK, HIDDEN]),
    );
    let corrected = expected.field("dfly.corrected", "BF16", &[1, SLOTS, HIDDEN]);
    let logits = expected.field("dfly.logits", "F32", &[1, SLOTS, VOCAB]);
    for (row, scores) in corrected
        .chunks_exact(HIDDEN * 2)
        .zip(logits.chunks_exact(VOCAB * 4))
    {
        queue(scratch.norm.raw_address(), row);
        queue(scratch.logits.raw_address(), scores);
    }

    let mut header: Vec<_> = proposals.iter().map(|p| p.token as u64).collect();
    let mut payload = Vec::new();
    if !sampling.is_greedy() {
        header.extend(
            expected
                .ids("dfly.greedy_ids")
                .into_iter()
                .map(|id| id as u64),
        );
        for proposal in proposals {
            let words = proposal
                .q
                .iter()
                .flat_map(|&(id, prob)| [id as u64, prob.to_bits()]);
            if sampling.top_k as usize > TOP_K_MAX {
                payload.extend(words);
                header.push((payload.len() / 2) as u64);
            } else {
                header.push(proposal.q.len() as u64);
                header.extend(words);
                header.extend(std::iter::repeat_n(0, 2 * (TOP_K_MAX - proposal.q.len())));
            }
        }
    }
    let bytes = |words: Vec<u64>| {
        words
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>()
    };
    queue(scratch.proposal.raw_address(), &bytes(header));
    if !payload.is_empty() {
        queue(
            scratch.proposal.raw_address() + (WIDE_HEADER * 8) as u64,
            &bytes(payload),
        );
    }
    queue(
        scratch.confidence.raw_address(),
        expected.field("dfly.confidence_logits", "F32", &[1, SLOTS]),
    );
    sizes
}

#[path = "kv_projection_test.rs"]
mod kv_projection_test;
