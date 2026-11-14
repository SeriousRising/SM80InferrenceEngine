//! Runtime slot count (`ExecutorOptions::slots`, docs/slots.md).

use super::*;

/// FNV-1a: stable across toolchains, unlike `DefaultHasher`.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Everything the mock driver recorded since its last reset: every
/// allocation (handle and bytes, in order), every launch with its grid and
/// arguments, every device and peer copy, every upload's destination and
/// size, the upload contents recorded since they were enabled, and every
/// download size. Device pointers are mock handles handed out in
/// allocation order, so equal traces also mean equal allocation order.
fn driver_trace() -> String {
    format!(
        "{:?}{:?}{:?}{:?}{:?}{:?}{:?}",
        mock::allocations(),
        mock::launches(),
        mock::device_copies(),
        mock::peer_copies(),
        mock::uploads(),
        mock::upload_contents(),
        mock::downloads()
    )
}

/// What a client of the generator observes: the tokens of every step and
/// each request's committed positions at the end.
type Observed = (Vec<Vec<i32>>, Vec<(i64, i64)>);

/// Slots 0..=2 are admitted and slot 3 is a fork of slot 0, so the run
/// fills a four-slot executor: serial and flattened prefill, the fork,
/// flattened decode, a batched MTP verify with a different accept count
/// per request, and a decode on the rolled-back state.
fn generator_scenario(generator: &mut generate::BatchedGenerator<'_, '_>) -> Observed {
    let a = generator.admit().unwrap();
    let b = generator.admit().unwrap();
    let c = generator.admit().unwrap();
    let mut tokens = vec![vec![
        generator
            .prefill_chunk_mtp(a, &[1, 2, 3, 4, 5, 6, 7, 1])
            .unwrap()
            .next_token,
    ]];
    tokens.push(
        generator
            .prefill_chunks_mtp(&[(b, &[1, 2, 3]), (c, &[4, 5])])
            .unwrap()
            .iter()
            .map(|chunk| chunk.next_token)
            .collect(),
    );
    let d = generator.fork(a).unwrap();
    let requests = [a, b, c, d];
    assert_eq!(
        requests.map(|request| request.rank0.slot_index()),
        [0, 1, 2, 3]
    );
    assert_eq!(
        requests.map(|request| request.rank1.slot_index()),
        [0, 1, 2, 3]
    );
    tokens.push(
        generator
            .decode_step(&[(a, 3), (b, 4), (c, 5), (d, 6)])
            .unwrap(),
    );
    queue_verify_argmax(
        generator,
        &[5, 0, 0, 0, 0, 2, 3, 4, 5, 6, 3, 4, 7, 0, 0, 1, 2, 0, 0, 0],
    );
    let drafts = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [1, 2, 3, 4]];
    let outcomes = generator
        .verify_step(&[
            (a, 7, &drafts[0]),
            (b, 6, &drafts[1]),
            (c, 5, &drafts[2]),
            (d, 4, &drafts[3]),
        ])
        .unwrap();
    tokens.extend(
        outcomes
            .iter()
            .map(|outcome| outcome.accepted.emitted.clone()),
    );
    tokens.push(generator.decode_step(&[(d, 1), (a, 2)]).unwrap());
    let positions = requests
        .iter()
        .map(|&request| generator.committed_positions(request).unwrap())
        .collect();
    for request in requests {
        generator.release(request).unwrap();
    }
    (tokens, positions)
}

/// The drafter's side of the same shape: three admitted slots, slot 3 a
/// fork of slot 0, flattened absorbs and a flattened draft chain.
fn drafter_scenario(drafter: &mut mtp::BatchedMtpDrafter<'_>) -> Observed {
    use mtp::{DraftBatchInput, TargetMulti};
    let multi = |rows: usize| vec![0u16; rows * HC_WIDTH];
    let a = drafter.admit().unwrap();
    let b = drafter.admit().unwrap();
    let c = drafter.admit().unwrap();
    let mut tokens = vec![drafter.absorb(a, &[1, 2, 3], &multi(3)).unwrap().argmax];
    tokens.push(
        drafter
            .draft_after_target(a, &[4, 5], &multi(2), 2)
            .unwrap(),
    );
    let d = drafter.fork(a).unwrap();
    let requests = [a, b, c, d];
    assert_eq!(requests.map(|request| request.slot_index()), [0, 1, 2, 3]);
    let rows = [multi(1), multi(3), multi(2), multi(2)];
    let ids: [&[i64]; 4] = [&[6], &[1, 2, 3], &[4, 5], &[7, 1]];
    let inputs: Vec<_> = (0..4)
        .map(|index| DraftBatchInput {
            request: requests[index],
            next_token_ids: ids[index],
            target_multi: TargetMulti::Host(&rows[index]),
        })
        .collect();
    tokens.extend(
        drafter
            .absorb_batched(&inputs)
            .unwrap()
            .into_iter()
            .map(|step| step.argmax),
    );
    tokens.extend(drafter.draft_batched(&inputs, 3).unwrap());
    let positions = requests
        .iter()
        .map(|&request| {
            (
                drafter.base_position(request),
                drafter.committed_position(request).unwrap(),
            )
        })
        .collect();
    for request in requests {
        drafter.release(request).unwrap();
    }
    (tokens, positions)
}

/// With the default slot count the mock driver sees what it saw on the
/// commit before the slot count was a runtime choice (a3fef96, where these
/// digests were recorded with this same function and the same scenarios):
/// allocation sizes and order, kernel arguments, copy offsets, uploads.
#[test]
fn default_slots_keep_the_driver_trace_recorded_before_slots_were_a_choice() {
    let mut digests = Vec::new();
    for (peer, cuda_graph) in [(false, false), (true, false), (false, true)] {
        mock::reset();
        let ctx0 = Context::with_driver(mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(mock::driver(), 1).unwrap();
        let mut generator = batched_test_generator_opts(&ctx0, &ctx1, peer, cuda_graph, true);
        mock::enable_upload_contents();
        let observed = generator_scenario(&mut generator);
        digests.push(fnv(&format!("{observed:?}{}", driver_trace())));
    }
    let ctx = context();
    let mut drafter = batched_test_drafter(&ctx);
    mock::enable_upload_contents();
    let observed = drafter_scenario(&mut drafter);
    digests.push(fnv(&format!("{observed:?}{}", driver_trace())));
    assert_eq!(
        digests,
        [
            10369562782607936876,
            12674693529688683117,
            6339842196973307574,
            2366284695490979346
        ]
    );
}
