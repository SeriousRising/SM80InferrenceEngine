use super::*;
use crate::cuda::{PinnedBuffer, ffi::mock::Operation};
use std::time::Instant;

fn graph_inputs() -> (DflyModel, DflyKernelPack) {
    let model = DflyModel::load(
        &path("HY4_DFLY_GATE_PACKAGE"),
        DRAFT_MANIFEST,
        &path("HY4_DFLY_GATE_CHECKPOINT"),
    )
    .unwrap();
    let pack = DflyKernelPack::open(&path("HY4_DFLY_GATE_CUBIN"), DRAFT_CUBIN).unwrap();
    (model, pack)
}

fn test_devices(device: &Context, stream: &Stream<'_>) {
    assert_eq!(device.device_info().compute_capability_major, 8);
    assert_eq!(device.device_info().compute_capability_minor, 0);
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
}

fn run_proposal<'c>(
    draft: &ResidentDfly<'c>,
    stream: &Stream<'c>,
    input: Inputs<'_, 'c>,
    anchor: i32,
    draws: [u64; SLOTS],
    seed: u64,
    fail: bool,
) -> (Vec<mock::LaunchRecord>, Vec<usize>) {
    let sampling = Sampling {
        seed,
        ..Sampling::GREEDY
    };
    let run = DeviceRun {
        model: draft,
        stream,
        blas: None,
    };
    let Inputs { prefix, cache, .. } = input;
    mock::clear_calls();
    mock::clear_launches();
    mock::clear_graph_launches();
    mock::clear_device_copies();
    if fail {
        mock::fail_once(Operation::GraphLaunch);
    } else {
        mock::queue_download_contents(
            draft.scratch.proposal.raw_address(),
            draws.into_iter().flat_map(u64::to_le_bytes).collect(),
        );
    }
    let result = run.propose(&input, anchor, sampling, None, None);
    stream.synchronize().unwrap();
    let launches = mock::launches();
    if fail {
        assert!(
            result
                .err()
                .expect("graph launch must fail")
                .contains("cuGraphLaunch")
        );
        assert!(!launches.iter().any(|r| r.name == "dfly_widen"));
        assert!(mock::calls().contains(&Operation::StreamSynchronize));
        return (launches, Vec::new());
    }
    let block = result.unwrap();
    assert_eq!(block.anchor, anchor);
    assert_eq!(block.anchor_position, prefix.position);
    assert_eq!(block.proposals().each_ref().map(|p| p.token as u64), draws);
    let hidden = draft.scratch.hidden.raw_address();
    let norm = draft.scratch.norm.raw_address();
    let copies = mock::device_copies();
    assert_eq!(
        copies
            .iter()
            .filter(|c| c.destination == norm)
            .map(|c| c.source)
            .collect::<Vec<_>>(),
        (1..=SLOTS)
            .map(|row| hidden + (row * HIDDEN * 2) as u64)
            .collect::<Vec<_>>()
    );
    let embeddings: Vec<_> = launches
        .iter()
        .filter(|r| r.name == "dfly_embedding")
        .collect();
    assert_eq!(embeddings.len(), SLOTS);
    assert_eq!(embeddings[0].arguments[4], anchor as u64);
    for (slot, r) in embeddings.iter().enumerate().skip(1) {
        assert_eq!(
            &r.arguments[4..],
            &[u32::MAX as u64, (slot - 1) as u64, slot as u64]
        );
    }
    let choices: Vec<_> = launches
        .iter()
        .filter(|r| r.name == "dfly_choose")
        .collect();
    assert_eq!(choices.len(), SLOTS);
    for (slot, r) in choices.iter().enumerate() {
        assert_eq!(
            &r.arguments[7..],
            &[sampling.seed, (prefix.position + slot + 1) as u64]
        );
    }
    assert!(
        launches
            .iter()
            .filter(|r| r.name == "dfly_selection")
            .zip(prefix.layers)
            .all(
                |(r, layer)| r.arguments[0] == cache.raw_address() + layer.selection.offset
                    && r.arguments[3] == prefix.len as u64
            )
    );
    assert_eq!(
        mock::graph_launch_count(),
        if draft.correction_graph.is_some() {
            SLOTS
        } else {
            0
        }
    );
    (launches, mock::graph_launches())
}

#[test]
#[ignore = "requires the retained DFly package/cubin, trained BOS/M3 captures and checkpoint shard; uses the driver mock"]
fn correction_graph_trained_driver_mock() {
    let (model, pack_image) = graph_inputs();
    let second = path("HY4_DFLY_GRAPH_M3");
    assert_eq!(
        sha256(&std::fs::read(&second).unwrap()).hex(),
        "7b4f4d250cd040b06598aca214cbc8601adf00f51b3efa36315955c7a4d6e95c"
    );
    let (first, first_cache) = pack(&bos()).unwrap();
    let (mut second, second_cache) = pack(&Boundary::restore(&second).unwrap()).unwrap();
    let rows = compact_rows(&model, [40, 516, 1366, 844, 348]);
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 1).unwrap();
    let stream = ctx.stream().unwrap();
    let caches = [first_cache, second_cache].map(|b| upload::<u8>(&ctx, &stream, &b).unwrap());
    let head = upload::<u16>(&ctx, &stream, model.weights.head_bytes()).unwrap();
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

    mock::fail_once_with(Operation::StreamEndCapture, 901);
    assert!(!draft.prepare_correction_graph(&stream).unwrap());
    test_devices(&ctx, &stream);
    mock::fail_once(Operation::GraphInstantiate);
    assert!(!draft.prepare_correction_graph(&stream).unwrap());
    test_devices(&ctx, &stream);

    let cases = [
        (&first, &caches[0], ANCHOR, [516, 220, 516, 220, 1366]),
        (&second, &caches[1], 40, [844, 220, 348, 220, 1366]),
    ];
    let routes = cases.map(|(prefix, cache, anchor, draws)| {
        (
            Inputs {
                prefix,
                cache,
                head: &head,
            },
            anchor,
            draws,
        )
    });
    let eager = std::array::from_fn::<_, 2, _>(|i| {
        let (input, anchor, draws) = routes[i];
        run_proposal(&draft, &stream, input, anchor, draws, 17 + i as u64, false).0
    });
    mock::clear_calls();
    assert!(draft.prepare_correction_graph(&stream).unwrap());
    assert!(!mock::calls().iter().any(|op| matches!(
        op,
        Operation::MemoryAllocate
            | Operation::MemoryAllocateHost
            | Operation::StreamSynchronize
            | Operation::CopyHostToDevice
            | Operation::CopyDeviceToHost
    )));
    assert!(mock::captured_copies().is_empty());
    let captured = mock::captured_launches();
    assert_eq!(captured.len(), CORRECTION_GRAPH_NODES);
    let (input, anchor, draws) = routes[0];
    run_proposal(&draft, &stream, input, anchor, draws, 17, true);
    let mut handles = Vec::new();
    for (index, eager) in eager.into_iter().enumerate() {
        let (input, anchor, draws) = routes[index];
        let (graphed, replays) = run_proposal(
            &draft,
            &stream,
            input,
            anchor,
            draws,
            17 + index as u64,
            false,
        );
        handles.extend(replays);
        let mut others = Vec::new();
        let mut correction_start = 0;
        for (i, r) in eager
            .iter()
            .enumerate()
            .filter(|(_, r)| r.name == "hy4_ordered_fp32_head")
        {
            let start = i - CORRECTION_GRAPH_NODES;
            assert_eq!(&eager[start..i], captured.as_slice());
            others.extend_from_slice(&eager[correction_start..start]);
            assert_eq!(r.arguments[0], draft.scratch.head_input.raw_address());
            correction_start = i;
        }
        others.extend_from_slice(&eager[correction_start..]);
        assert_eq!(others, graphed);
    }
    assert_eq!(handles.len(), 2 * SLOTS);
    assert!(handles.iter().all(|&handle| handle == handles[0]));

    second.position = usize::MAX;
    let run = DeviceRun {
        model: &draft,
        stream: &stream,
        blas: None,
    };
    mock::clear_calls();
    let input = Inputs {
        prefix: &second,
        cache: &caches[1],
        head: &head,
    };
    assert!(
        run.propose(&input, 40, Sampling::GREEDY, None, None)
            .is_err()
    );
    assert!(mock::calls().is_empty());
}

#[test]
#[ignore = "operator gate requiring SM80, the real checkpoint shard and retained trained proposal captures"]
fn correction_graph_physical() {
    let (model, pack) = graph_inputs();
    let ordinal: i32 = std::env::var("HY4_DFLY_GATE_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let ctx = Context::new(ordinal).unwrap();
    let stream = ctx.stream().unwrap();
    test_devices(&ctx, &stream);
    let manifest = checked_cases();
    let rows = compact_rows(
        &model,
        manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|case| archived(case).ids("dfly.previous_ids"))
            .map(|id| id as i32),
    );
    let mut draft = ResidentDfly::load_embeddings(
        &model,
        &ctx,
        &stream,
        &pack,
        Backend::CudaOrdered,
        Some(&rows),
        0,
        None,
    )
    .unwrap();
    let capture_start = Instant::now();
    assert!(draft.prepare_correction_graph(&stream).unwrap());
    let capture_host_ns = capture_start.elapsed().as_nanos();
    let run = DeviceRun {
        model: &draft,
        stream: &stream,
        blas: None,
    };
    let scratch = &draft.scratch;
    let mut result = Vec::new();
    let corrected = ctx.allocate_pinned::<u16>(HIDDEN).unwrap();
    let widened = ctx.allocate_pinned::<f32>(HIDDEN).unwrap();
    for (case_index, case) in manifest["cases"].as_array().unwrap().iter().enumerate() {
        let archive = archived(case);
        let hidden = archive.field("dfly.hidden", "BF16", &[1, BLOCK, HIDDEN]);
        let reference = archive.field("dfly.corrected", "BF16", &[1, SLOTS, HIDDEN]);
        for (slot, predecessor) in archive.ids("dfly.previous_ids").into_iter().enumerate() {
            let row_bytes = HIDDEN * 2;
            let token = upload::<u16>(
                &ctx,
                &stream,
                model.weights.embedding_row(predecessor as i32).unwrap(),
            )
            .unwrap();
            let hidden = upload::<u16>(
                &ctx,
                &stream,
                &hidden[(slot + 1) * row_bytes..(slot + 2) * row_bytes],
            )
            .unwrap();
            let expected = &reference[slot * row_bytes..(slot + 1) * row_bytes];
            for repetition in 0..=7 {
                let first_graph = (slot + case_index + repetition) % 2 == 0;
                for graph in [first_graph, !first_graph] {
                    stream
                        .copy_device_range(&hidden, 0, &scratch.norm, 0, HIDDEN)
                        .unwrap();
                    stream
                        .copy_device_range(&token, 0, &scratch.token, 0, HIDDEN)
                        .unwrap();
                    stream.synchronize().unwrap();
                    let start = stream.record_event().unwrap();
                    let started = Instant::now();
                    if graph {
                        run.dispatch_correction()
                    } else {
                        run.correct_eager()
                    }
                    .unwrap();
                    let submit_ns = started.elapsed().as_nanos();
                    let end = stream.record_event().unwrap();
                    end.synchronize().unwrap();
                    let event_ms = start.elapsed_time(&end).unwrap();
                    assert!(event_ms.is_finite() && event_ms > 0.0);
                    check_correction(&stream, scratch, &corrected, &widened, expected);
                    if repetition > 0 {
                        result.push(json!({
                            "case": case["mode"], "slot": slot, "repetition": repetition,
                            "graph": graph, "host_submit_ns": submit_ns, "event_ms": event_ms,
                        }));
                    }
                }
            }
        }
    }
    println!(
        "HY4_DFLY_CORRECTION_GRAPH {}",
        json!({
            "device_ordinal": ordinal, "sm": "80", "dfly_manifest_sha256": DRAFT_MANIFEST,
            "dfly_cubin_sha256": DRAFT_CUBIN, "capture_host_ns": capture_host_ns,
            "nodes": CORRECTION_GRAPH_NODES, "compared_words_per_arm": result.len() / 2 * HIDDEN * 2,
            "samples": result,
        })
    );
}

fn check_correction<'c>(
    stream: &Stream<'c>,
    scratch: &Scratch<'c>,
    corrected: &PinnedBuffer<'c, u16>,
    widened: &PinnedBuffer<'c, f32>,
    expected: &[u8],
) {
    assert_eq!(expected.len(), HIDDEN * 2);
    assert_eq!(corrected.len(), HIDDEN);
    assert_eq!(widened.len(), HIDDEN);
    stream
        .copy_to_host_range(&scratch.norm, 0, corrected)
        .unwrap();
    stream.copy_to_host(&scratch.head_input, widened).unwrap();
    for ((word, &bf16), &fp32) in expected
        .chunks_exact(2)
        .zip(corrected.as_slice().unwrap())
        .zip(widened.as_slice().unwrap())
    {
        assert_eq!(word, bf16.to_le_bytes());
        assert_eq!(fp32.to_bits(), u32::from(bf16) << 16);
    }
}

#[test]
fn correction_graph_diagnostic_row_canaries() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = ctx.stream().unwrap();
    let scratch = Scratch::new(&ctx).unwrap();
    let corrected = ctx.allocate_pinned::<u16>(HIDDEN).unwrap();
    let widened = ctx.allocate_pinned::<f32>(HIDDEN).unwrap();
    let norm = scratch.norm.raw_address();
    let row = vec![0x3f80u16; HIDDEN]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let extra = vec![0x4040u16; HIDDEN]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let wide = vec![1.0f32; HIDDEN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    mock::queue_download_contents(norm + (HIDDEN * 2) as u64, extra.clone());
    mock::queue_download_contents(norm, row.clone());
    mock::queue_download_contents(scratch.head_input.raw_address(), wide);
    check_correction(&stream, &scratch, &corrected, &widened, &row);
    let probe = ctx.allocate_pinned::<u16>(HIDDEN + 1).unwrap();
    let mut probe = probe;
    probe.as_mut_slice().unwrap().fill(0x7ac3);
    stream
        .copy_to_host_range_len(&scratch.norm, HIDDEN, &probe, HIDDEN)
        .unwrap();
    let words = probe.as_slice().unwrap();
    assert!(words[..HIDDEN].iter().all(|&word| word == 0x4040));
    assert_eq!(words[HIDDEN], 0x7ac3);
    assert_eq!(mock::downloads(), [HIDDEN * 2, HIDDEN * 4, HIDDEN * 2]);
}

#[test]
#[ignore = "requires trained correction fixtures and the archived DFly pack; uses the driver mock"]
fn correction_graph_diagnostic_dispatch_mock() {
    let (model, pack) = graph_inputs();
    let ordinal: i32 = std::env::var("HY4_DFLY_GATE_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), ordinal).unwrap();
    let stream = ctx.stream().unwrap();
    test_devices(&ctx, &stream);
    let manifest = checked_cases();
    let cases = manifest["cases"].as_array().unwrap();
    let rows = compact_rows(
        &model,
        cases
            .iter()
            .flat_map(|case| archived(case).ids("dfly.previous_ids"))
            .map(|id| id as i32),
    );
    let mut draft = ResidentDfly::load_embeddings(
        &model,
        &ctx,
        &stream,
        &pack,
        Backend::CudaOrdered,
        Some(&rows),
        0,
        None,
    )
    .unwrap();
    assert!(draft.prepare_correction_graph(&stream).unwrap());
    let run = DeviceRun {
        model: &draft,
        stream: &stream,
        blas: None,
    };
    let scratch = &draft.scratch;
    let corrected = ctx.allocate_pinned::<u16>(HIDDEN).unwrap();
    let widened = ctx.allocate_pinned::<f32>(HIDDEN).unwrap();

    mock::clear_graph_launches();
    run.dispatch_correction().unwrap();
    stream.synchronize().unwrap();
    assert_eq!(mock::graph_launch_count(), 1);
    let original = stream.copy_to_host(&scratch.norm, &corrected).unwrap_err();
    assert!(matches!(original, crate::cuda::CudaError::InvalidLength {
        what: "copy", expected, actual,
    } if expected == BLOCK * HIDDEN && actual == HIDDEN));
    println!("DFLY_CORRECTION_ORIGINAL_MOCK {original:?}");

    for case in cases {
        let capture = archived(case);
        let hidden = capture.field("dfly.hidden", "BF16", &[1, BLOCK, HIDDEN]);
        let expected = capture.field("dfly.corrected", "BF16", &[1, SLOTS, HIDDEN]);
        for (slot, predecessor) in capture.ids("dfly.previous_ids").into_iter().enumerate() {
            let bytes = HIDDEN * 2;
            let hidden = upload::<u16>(
                &ctx,
                &stream,
                &hidden[(slot + 1) * bytes..(slot + 2) * bytes],
            )
            .unwrap();
            let token = upload::<u16>(
                &ctx,
                &stream,
                model.weights.embedding_row(predecessor as i32).unwrap(),
            )
            .unwrap();
            let row = &expected[slot * bytes..(slot + 1) * bytes];
            for graph in [false, true] {
                stream
                    .copy_device_range(&hidden, 0, &scratch.norm, 0, HIDDEN)
                    .unwrap();
                stream
                    .copy_device_range(&token, 0, &scratch.token, 0, HIDDEN)
                    .unwrap();
                mock::clear_graph_launches();
                mock::clear_launches();
                if graph {
                    run.dispatch_correction()
                } else {
                    run.correct_eager()
                }
                .unwrap();
                stream.synchronize().unwrap();
                assert_eq!(mock::graph_launch_count(), usize::from(graph));
                assert_eq!(
                    mock::launches().len(),
                    if graph { 0 } else { CORRECTION_GRAPH_NODES }
                );
                mock::queue_download_contents(scratch.norm.raw_address(), row.to_vec());
                mock::queue_download_contents(
                    scratch.head_input.raw_address(),
                    row.chunks_exact(2)
                        .flat_map(|word| [0, 0, word[0], word[1]])
                        .collect(),
                );
                check_correction(&stream, scratch, &corrected, &widened, row);
            }
        }
    }
    println!(
        "DFLY_CORRECTION_DISPATCH_MOCK {}",
        json!({
            "ordinal": ordinal, "rows": cases.len() * SLOTS, "arms": 2,
            "nodes": CORRECTION_GRAPH_NODES, "physical": false,
        })
    );
}
