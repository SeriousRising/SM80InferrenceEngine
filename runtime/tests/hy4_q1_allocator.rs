//! CPU qualification of the production cache allocator against independent cached-Q1 receipts.
//! CacheIo checks both ranks' copy address ranges. This test does not execute device copies.
use serde_json::Value;
use sha2::{Digest, Sha256};
use sm80_runtime::executor::hy4::{CaptureTrust, CheckedCapture};
use sm80_runtime::hy4_cache::{CacheIo, CacheLayout, CacheStore, Cancellation, CopyOp, Decision};
use sm80_runtime::hy4_engram::TokenHistory;
use std::{env, fs, path::Path};

struct CopyBounds([u64; 2]);

impl CacheIo for CopyBounds {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        for op in ops {
            assert_eq!(op.src.bytes, op.dst.bytes);
            for span in [op.src, op.dst] {
                assert!(span.offset.checked_add(span.bytes).unwrap() <= self.0[span.rank]);
            }
        }
        Ok(())
    }
}

fn audited(dir: &Path, spec: &Value) -> CheckedCapture {
    CheckedCapture::open(
        &dir.join(spec["file"].as_str().unwrap()),
        spec["sha256"].as_str().unwrap(),
        CaptureTrust::Audited,
    )
    .expect("authenticated desktop Q1 capture")
}

#[test]
#[ignore = "requires a detached SHA-256 of the real cached-Q1 oracle manifest"]
fn authenticated_q1_rollback_and_release() {
    let path = env::var("HY4_Q1_MANIFEST").expect("HY4_Q1_MANIFEST");
    let bytes = fs::read(&path).unwrap();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest,
        env::var("HY4_Q1_MANIFEST_SHA256").expect("HY4_Q1_MANIFEST_SHA256")
    );
    let report: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(report["schema"], "hy4-cached-q1-verification-v1");
    let dir = Path::new(&path).parent().unwrap();
    let cases = report["verification_cases"].as_object().unwrap();
    assert_eq!(cases.len(), 5);
    for (name, case) in cases {
        let full_capture = audited(dir, &case["full"]);
        let full = full_capture.restore().unwrap();
        let release = audited(dir, &case["release"]);
        let metadata = release.metadata().unwrap();
        let established = release.restore().unwrap();
        let next = audited(dir, &case["after_pending_q1"]).restore().unwrap();
        let ids: Vec<u32> = full
            .tokens()
            .iter()
            .map(|&id| id.try_into().unwrap())
            .collect();
        assert_eq!(ids.len(), 7);
        assert_eq!(ids[0], 120000);
        for layer in sm80_runtime::hy4_cache::DSA_LAYERS {
            assert_eq!(
                full_capture.selected_tokens(layer).unwrap().unwrap(),
                (0..7).collect::<Vec<u32>>()
            );
        }
        let accepted = case["accepted_drafts"].as_u64().unwrap() as usize;
        let end = 2 + accepted;
        let pending = case["pending_anchor"].as_u64().unwrap() as u32;
        assert_eq!(metadata["schedule_pending_anchor"], pending.to_string());
        assert_eq!(established.tokens(), &full.tokens()[..end]);
        assert_eq!(next.tokens()[..end], *established.tokens());
        assert_eq!(next.tokens()[end..], [i64::from(pending)]);
        assert_eq!(
            established.streams(),
            &full.streams()[..established.streams().len()]
        );
        for key in ["target.hidden", "target.logits"] {
            let (_, expected) = established.output_f32(key).unwrap();
            let (_, actual) = full.output_f32(key).unwrap();
            assert_eq!(actual[..expected.len()], *expected);
        }
        let layout = CacheLayout::new(16384, 16, 0, 6).unwrap();
        let mut io = CopyBounds(layout.device_bytes());
        let mut store = CacheStore::new(layout, io.0).unwrap();
        let free = store.free_pages();
        let (slot, hit) = store.open(&mut io, 0, &ids[..1]).unwrap();
        assert_eq!(hit, 0);
        let ticket = store.begin_prefill(&mut io, slot, &ids[..1]).unwrap();
        assert_eq!(
            store
                .finish(&mut io, ticket, Decision::Prefill)
                .unwrap()
                .end,
            1
        );
        let fork = store.fork(&mut io, slot).unwrap();
        let available = store.free_pages();
        assert_eq!(available, free - 2);
        let proposed = store
            .begin_verify(&mut io, slot, ids[1], &ids[2..])
            .unwrap();
        let result = store
            .finish(
                &mut io,
                proposed,
                Decision::Verify {
                    accepted_drafts: accepted,
                    next_anchor: pending,
                },
            )
            .unwrap();
        assert_eq!(
            (result.end, result.consumed, result.pending_anchor),
            (end, 1 + accepted, Some(pending))
        );
        let mut history = TokenHistory::default();
        for (i, &token) in ids[..end].iter().enumerate() {
            history.push(token, Some(i as u32));
        }
        let view = store.committed(slot).unwrap();
        assert_eq!(
            (view.len(), view.history(), view.pending_anchor()),
            (end, history, Some(pending))
        );
        let mut live_page = [0];
        view.page_ids(0, &mut live_page).unwrap();
        for layer in 0..42 {
            assert!(view.kv(layer, end - 1).is_some());
            assert!(view.kv(layer, end).is_none());
        }
        let unchanged = store.committed(fork).unwrap();
        assert_eq!((unchanged.len(), unchanged.pending_anchor()), (1, None));
        let mut fork_page = [0];
        unchanged.page_ids(0, &mut fork_page).unwrap();
        assert_ne!(live_page, fork_page);
        let continuation = store.begin_verify(&mut io, slot, pending, &[]).unwrap();
        let next_anchor = case["after_pending_q1"]["target_greedy_ids"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_u64()
            .unwrap() as u32;
        assert_eq!(
            store
                .finish(
                    &mut io,
                    continuation,
                    Decision::Verify {
                        accepted_drafts: 0,
                        next_anchor,
                    }
                )
                .unwrap()
                .end,
            end + 1
        );
        assert_eq!(store.free_pages(), available);
        assert_eq!(store.cancel(slot).unwrap(), Cancellation::Released);
        assert_eq!(store.cancel(fork).unwrap(), Cancellation::Released);
        assert_eq!(store.free_pages(), free);
        eprintln!(
            "{name}: {accepted} accepted, {end} committed, pending {pending}, all {free} pages released"
        );
    }
}
