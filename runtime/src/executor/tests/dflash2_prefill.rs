use super::*;
use crate::serve::engine::{BatchEvent, EngineConfig, LoadedEngine, native_batched_engine};
use std::process::Command;

fn token(slot: usize, position: usize, sampled: bool) -> i32 {
    ((slot + 2 * position + 1 + 3 * usize::from(sampled)) % 8) as i32
}

fn queue_step_outputs(
    rows: &[(usize, usize)],
    argmax: u64,
    topk: Option<(u64, u64)>,
    sources: &[u64],
) {
    let n = rows.len();
    mock::queue_download_contents(
        argmax,
        rows.iter()
            .flat_map(|&(s, p)| token(s, p, false).to_le_bytes())
            .collect(),
    );
    if let Some((logits, ids)) = topk {
        let mut values = vec![f32::NEG_INFINITY; n * sample::TOP_K_MAX];
        let mut candidates = vec![0i32; values.len()];
        for (row, &(s, p)) in rows.iter().enumerate() {
            values[row * sample::TOP_K_MAX] = 1.0;
            candidates[row * sample::TOP_K_MAX] = token(s, p, true);
        }
        mock::queue_download_contents(
            logits,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        );
        mock::queue_download_contents(
            ids,
            candidates.into_iter().flat_map(i32::to_le_bytes).collect(),
        );
    }
    for (tap, &ptr) in sources.iter().enumerate() {
        let bytes = rows
            .iter()
            .flat_map(|&(s, p)| {
                let marker = ((s + 1) * 1000 + p * 10 + tap) as u16;
                std::iter::repeat_n(marker.to_le_bytes(), HIDDEN_SIZE).flatten()
            })
            .collect();
        mock::queue_download_contents(ptr, bytes);
    }
}

fn assert_device_matrices(bridge: &Path, step: usize, n: usize, sources: &[u64]) {
    // The mock records CUDA's real 2-D copy arguments. Check every
    // source, byte pitch and row against the matrices received by the
    // bridge. This carries the same sentinels its host ABI checked.
    let receipt = std::fs::read_to_string(bridge).unwrap();
    let bases: Vec<u64> = receipt
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(receipt.lines().count(), step + 1);
    let copies = mock::device_copies();
    let row_bytes = HIDDEN_SIZE * 2;
    for (tap, &src) in sources.iter().enumerate() {
        let saved: Vec<_> = copies.iter().filter(|c| c.source == src).collect();
        assert_eq!(saved.len(), 1);
        let c = saved[0];
        let (base, column, width) = if tap < 2 {
            (bases[0], tap, 2)
        } else {
            (bases[1], tap - 2, 3)
        };
        assert_eq!(c.destination, base + (column * row_bytes) as u64);
        assert_eq!(
            (c.rows, c.row_bytes, c.source_pitch, c.destination_pitch),
            (n, row_bytes, row_bytes, width * row_bytes)
        );
    }
}

fn run_prefill(
    bridge: &Path,
    lengths: &[usize],
    chunk: usize,
    device: bool,
    sampled: bool,
    last_logits: bool,
) {
    mock::reset();
    let ctx0 = Box::leak(Box::new(Context::with_driver(mock::driver(), 0).unwrap()));
    let ctx1 = Box::leak(Box::new(Context::with_driver(mock::driver(), 1).unwrap()));
    let (mut rank0, mut rank1) = target_k7_ranks(
        ctx0,
        ctx1,
        ExecutorOptions {
            qwen_prefill_last_logits: last_logits,
            fast_draft_sampling: sampled,
            ..ExecutorOptions::default()
        },
    );
    let max_decode = rank1.max_decode_tokens;
    let batched = lengths.len() > 1;
    let mut sources = Vec::new();
    for rank in [&mut rank0, &mut rank1] {
        let start = mock::allocations().len();
        rank.enable_dflash2_taps().unwrap();
        sources.extend(mock::allocations()[start..].iter().map(|&(ptr, _)| ptr));
    }
    assert_eq!(sources.len(), 5);
    let argmax = rank1.scratch.head_argmax.address();
    let topk = sampled.then(|| {
        rank1.ensure_topk_buffers().unwrap();
        let topk = rank1.topk.as_ref().unwrap();
        (topk.logits.address(), topk.ids.address())
    });
    let mut generator = generate::TwoRankGenerator::new(rank0, rank1).unwrap();
    let access = generator.peer_access().unwrap();
    generator
        .configure_payload(generate::PpPeerRequest::On, Some(access))
        .unwrap();
    let loaded = LoadedEngine {
        generator,
        drafter: None,
        draft_vocab: None,
        draft_head_additional_device_bytes: 0,
        payload_mode: generate::PpPayloadMode::Peer,
        peer_access: Some(access),
    };
    let mut config = EngineConfig::default();
    config.dflash2 = Some(bridge.to_owned());
    config.dflash2_device_taps = device;
    config.prefill_chunk = chunk;
    let mut engine = native_batched_engine(
        loaded,
        &config,
        2,
        false,
        false,
        batched,
        0,
        vec![-1],
        None,
        None,
    )
    .unwrap();
    let sampling = sample::Sampling {
        temperature: if sampled { 1.0 } else { 0.0 },
        top_k: 1,
        ..sample::Sampling::GREEDY
    };
    let prompts: Vec<Vec<i64>> = lengths
        .iter()
        .map(|&len| (0..len).map(|i| (i % 7 + 1) as i64).collect())
        .collect();
    let submit = |engine: &mut dyn crate::serve::engine::BatchedEngine| {
        for (slot, prompt) in prompts.iter().enumerate() {
            engine
                .submit_sampled(slot as u64, prompt.clone(), 1, sampling)
                .unwrap();
        }
    };
    submit(engine.as_mut());
    if device && !sampled && !last_logits {
        // A failed rank-1 id read is still an error. Both prompt entry points
        // must leave the slots cancellable, with no tap append for the failed step.
        mock::fail_once_with(Operation::CopyDeviceToHost, 700);
        let mut events = Vec::new();
        assert!(engine.step(&mut events).is_err());
        assert!(events.is_empty());
        assert!(std::fs::read(bridge).unwrap().is_empty());
        for slot in 0..prompts.len() {
            engine.cancel(slot as u64).unwrap();
        }
        assert!(engine.is_idle());
        submit(engine.as_mut());
    }
    let mut events = Vec::new();
    for step in 0..2 {
        // Map each physical row to its slot and absolute prompt position.
        let start = step * chunk;
        let rows: Vec<_> = lengths
            .iter()
            .enumerate()
            .flat_map(|(slot, &len)| {
                (start..(start + chunk).min(len)).map(move |position| (slot, position))
            })
            .collect();
        let n = rows.len();
        mock::clear_uploads();
        mock::clear_launches();
        mock::clear_device_copies();
        queue_step_outputs(&rows, argmax, topk, &sources);
        engine.step(&mut events).unwrap();
        let mut expected_d2h = vec![n * 4];
        if sampled {
            expected_d2h.extend([n * sample::TOP_K_MAX * 4; 2]);
        }
        if !device {
            expected_d2h.push(n * HC_WIDTH * 2);
            expected_d2h.extend([n * HIDDEN_SIZE * 2; 5]);
        }
        let downloads = mock::downloads();
        assert_eq!(
            downloads, expected_d2h,
            "lengths={lengths:?} step={step} device={device} sampled={sampled}"
        );
        let head: Vec<_> = mock::launches()
            .iter()
            .filter(|l| l.name == "lm_argmax_kernel")
            .map(|l| l.grid[0])
            .collect();
        let expected_head = if last_logits && (batched || n > max_decode) {
            vec![1; lengths.iter().filter(|&&len| len > start).count()]
        } else {
            vec![n as u32]
        };
        assert_eq!(head, expected_head, "last-row LM head selection changed");
        if step == 0 {
            eprintln!(
                "DFlash2 prefill CPU driver: rows={n} device={device} sampled={sampled} last_logits={last_logits} d2h_bytes={downloads:?} lm_argmax_rows={head:?}"
            );
        }

        if device {
            assert_device_matrices(bridge, step, n, &sources);
        }
    }
    assert!(engine.is_idle());
    let outputs: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            BatchEvent::Token { id, token } => Some((*id, *token)),
            _ => None,
        })
        .collect();
    let expected: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(s, p)| (s as u64, token(s, p.len() - 1, sampled)))
        .collect();
    assert_eq!(outputs, expected);
}

#[test]
fn dflash2_device_prefill_downloads_only_ids_and_sampling_candidates() {
    let dir = Directory::new();
    assert!(
        Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/dflash2_prefill.c"
                ),
                "-o"
            ])
            .arg(dir.0.join("libsm80_dflash2.so"))
            .status()
            .unwrap()
            .success()
    );
    let bridge = dir.0.join("prefill-receipts");
    for (lengths, chunk) in [(&[6][..], 3), (&[2, 5][..], 3), (&[18][..], 9)] {
        for (sampled, last_logits) in [(false, false), (false, true), (true, true)] {
            for device in [false, true] {
                run_prefill(&bridge, lengths, chunk, device, sampled, last_logits);
            }
        }
    }
}
