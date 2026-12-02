use super::*;
use crate::cuda::ffi::mock::{self, DeviceCopy, LaunchRecord, Operation};
use crate::executor::hy4::{HIDDEN, STREAMS};
use crate::executor::hy4_resident::{mock_head_scores, mock_rank_pair};
use crate::hy4_cache::CacheLayout;
use crate::serve::engine::EngineContexts;
use crate::serve::http::spawn_worker_batched_with_contexts;
use crate::serve::openai::Message;
use crate::serve::tokenizer::TokenizerError;
use crate::serve::{MockTokenizer, Server, Tokenizer};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;
use std::{path::PathBuf, sync::mpsc};

const WIDTH: usize = 64;
const ENTRY: &str = "hy4_ordered_expert_n64_v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Fault {
    None,
    RightForward,
    RightCommit,
}

#[derive(Debug, PartialEq, Eq)]
struct Scope {
    slot: usize,
    rank: usize,
    prefill: Option<(usize, usize)>,
    group: Option<u64>,
    launches: Vec<LaunchRecord>,
    copies: Vec<DeviceCopy>,
    downloads: Vec<usize>,
}

struct Audit {
    scopes: RefCell<Vec<Scope>>,
    fault: Cell<Fault>,
    right_forwarded: Cell<bool>,
}

impl Default for Audit {
    fn default() -> Self {
        Self {
            scopes: RefCell::default(),
            fault: Cell::new(Fault::None),
            right_forwarded: Cell::new(false),
        }
    }
}

struct Work {
    audit: Rc<Audit>,
    slot: usize,
    group: Option<u64>,
}

struct Capture {
    audit: Rc<Audit>,
    slot: usize,
    group: Option<u64>,
    rank: usize,
    prefill: Option<(usize, usize)>,
    before: [usize; 3],
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.audit.scopes.borrow_mut().push(Scope {
            slot: self.slot,
            rank: self.rank,
            prefill: self.prefill,
            group: self.group,
            launches: mock::launches()[self.before[0]..].to_vec(),
            copies: mock::device_copies()[self.before[1]..].to_vec(),
            downloads: mock::downloads()[self.before[2]..].to_vec(),
        });
    }
}

impl Work {
    fn capture(&self, rank: usize, prefill: Option<(usize, usize)>) -> Capture {
        Capture {
            audit: Rc::clone(&self.audit),
            slot: self.slot,
            group: self.group,
            rank,
            prefill,
            before: [
                mock::launches().len(),
                mock::device_copies().len(),
                mock::downloads().len(),
            ],
        }
    }

    fn fail(&self, fault: Fault, op: Operation) {
        if self.audit.fault.get() == fault {
            self.audit.fault.set(Fault::None);
            mock::fail_once(op);
        }
    }
}

impl RankRanges for Work {
    const ENABLED: bool = true;
    type Guard = Capture;

    fn enter(&self, rank: usize) -> Capture {
        if self.slot == 1 && self.audit.right_forwarded.get() {
            self.fail(Fault::RightCommit, Operation::CopyDeviceToDevice);
        }
        self.capture(rank, None)
    }

    fn enter_prefill(&self, rank: usize, rows: usize, past: usize) -> Capture {
        if self.slot == 1 && rank == 0 {
            self.fail(Fault::RightForward, Operation::LaunchKernel);
        }
        if self.slot == 1 && rank == 1 {
            self.audit.right_forwarded.set(true);
        }
        self.capture(rank, Some((rows, past)))
    }
}

struct AuditProfiling(Rc<Audit>);

impl Profiling for AuditProfiling {
    type Work = Work;

    fn attach(&mut self, _: Slot, _: u64) {}

    fn work(&self, slot: Slot, _: Phase, group: Option<u64>) -> Result<Work, String> {
        Ok(Work {
            audit: Rc::clone(&self.0),
            slot: slot.index(),
            group,
        })
    }

    fn advance(&mut self, _: Slot) {}
}

struct Encoder {
    gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

impl Tokenizer for Encoder {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        _: &[Value],
        _: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        if let Some((ready, release)) = self.gate.take() {
            ready.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(10)).unwrap();
        }
        Ok(if messages[0].content == "left" {
            (12..56).collect()
        } else {
            (300..365).collect()
        })
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        MockTokenizer::default().decode(ids)
    }
}

fn trace_path(name: &str) -> PathBuf {
    let dir = std::env::var_os("HY4_RESIDENT_MOCK_REPORT_DIR").expect("private output directory");
    PathBuf::from(dir).join(name)
}

async fn http_trial(
    label: &str, enabled: bool, codec: bool,
) -> ([Value; 2], Vec<Value>, Vec<Scope>, Vec<DeviceCopy>) {
    let mut args = vec!["--profile", "B", "--instance-id", label];
    if enabled {
        args.push("--pp-overlap-prefill");
    }
    let mut args: Vec<_> = args.into_iter().map(str::to_owned).collect();
    if codec {
        args.extend(["--hy4-pp-prefill-lossless".into(), std::env::var("HY4_PP_PREFILL_CUBIN").unwrap()]);
    }
    let mut options = super::super::Options::parse(args).unwrap();
    let codec_source = options.pp_prefill.take();
    options.serve.thinking = false;
    let profile = options.profile;
    let overlap = options.overlap_prefill;
    let path = trace_path(&format!("http-{label}.jsonl"));
    let trace = Trace::open(
        &path,
        label.into(),
        false,
        false,
        super::super::config::OrderedPrefill::ReuseKv,
        true,
        "mock-checkpoint",
        None,
        None,
        crate::executor::hy4::ResidentSplit::DEFAULT,
    )
    .unwrap();
    let (start, started) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let (report, reports) = mpsc::channel();
    let worker = spawn_worker_batched_with_contexts(false, move |contexts| {
        let layout = CacheLayout::new(profile.context, profile.slots, 0, WIDTH)
            .map_err(|e| e.to_string())?;
        let (mut target, store) = mock_rank_pair(contexts.mock_sm80_pair()?, layout)?;
        if let Some(source) = &codec_source {
            target.install_mock_prefill_codec(source, WIDTH)?;
        }
        mock::clear_launches();
        mock::clear_device_copies();
        mock::clear_peer_copies();
        mock::clear_uploads();
        mock_head_scores(&target, &[65, 66]);
        let audit = Rc::new(Audit::default());
        let device = super::super::Device {
            target,
            draft: None,
        };
        let backend = Backend::new(
            device,
            store,
            0,
            false,
            VerificationPolicy::PlainQ1,
            Some(trace),
            AuditProfiling(audit.clone()),
        )
        .with_overlap_prefill(overlap);
        let scheduler = super::super::scheduler(backend, profile, WIDTH);
        Ok((
            Box::new(Reports {
                scheduler,
                audit,
                report,
            }),
            Box::new(Encoder {
                gate: Some((start, released)),
            }),
            Box::new(MockTokenizer::default()),
        ))
    })
    .unwrap();
    let server = Server::start("127.0.0.1:0".parse().unwrap(), options.serve, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let request = |lane| {
        let client = client.clone();
        let body = json!({
            "messages":[{"role":"user","content":lane}],
            "temperature":0, "max_tokens":1, "return_token_ids":true,
        }).to_string();
        std::fs::write(trace_path(&format!("http-{label}-{lane}-request.json")), body.as_bytes()).unwrap();
        let wire = Request::post(format!("http://{}/v1/chat/completions", server.address))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))
            .unwrap();
        tokio::spawn(async move {
            let response = client.request(wire).await.unwrap();
            assert!(response.status().is_success());
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        })
    };
    let left = request("left");
    started.recv_timeout(Duration::from_secs(10)).unwrap();
    let right = request("right");
    tokio::time::timeout(Duration::from_secs(10), async {
        while worker.inflight() != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    release.send(()).unwrap();
    let replies = tokio::time::timeout(Duration::from_secs(30), async {
        [left.await.unwrap(), right.await.unwrap()]
    })
    .await
    .unwrap();
    drop(client);
    drop(server);
    drop(worker);
    let records: Vec<Value> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let (scopes, peers) = reports.recv_timeout(Duration::from_secs(10)).unwrap();
    (replies, records, scopes, peers)
}

use crate::serve::engine::{BatchEvent, BatchedEngine, GroupMember};

struct Reports<'a> {
    scheduler: Box<dyn BatchedEngine + 'a>,
    audit: Rc<Audit>,
    report: mpsc::Sender<(Vec<Scope>, Vec<DeviceCopy>)>,
}

impl Drop for Reports<'_> {
    fn drop(&mut self) {
        let _ = self
            .report
            .send((self.audit.scopes.take(), mock::peer_copies()));
    }
}

impl BatchedEngine for Reports<'_> {
    fn validate(&self, prompt: usize, output: usize) -> Result<(), ApiError> {
        self.scheduler.validate(prompt, output)
    }

    fn capacity(&self) -> usize {
        self.scheduler.capacity()
    }
    fn resident_slot_limit(&self) -> Option<usize> {
        self.scheduler.resident_slot_limit()
    }
    fn initial_resident_chunk(&self) -> Option<usize> {
        self.scheduler.initial_resident_chunk()
    }
    fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError> {
        self.scheduler.submit_request(request)
    }
    fn submit_group(&mut self, group: Vec<GroupMember>, cuts: &[usize]) -> Result<(), ApiError> {
        self.scheduler.submit_group(group, cuts)
    }
    fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
        self.scheduler.cancel(id)
    }
    fn is_idle(&self) -> bool {
        self.scheduler.is_idle()
    }
    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        self.scheduler.step(events)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires trained slices and the sealed PP cubin; CPU CUDA mock"]
async fn http_pp_prefill_off_on_off_records_native_bytes() {
    let mut expected = None;
    for (label, candidate) in [("codec-off-before", false), ("codec-on", true), ("codec-off-after", false)] {
        let (replies, records, _, peers) = http_trial(label, true, candidate).await;
        let control = [44 * 24_576, if candidate { 64 * 19_200 } else { 64 * 24_576 }, 24_576];
        assert_eq!(peers.iter().map(|p| p.bytes).collect::<Vec<_>>(), control);
        let outputs: Vec<_> = replies.iter().map(|r| r["choices"][0]["token_ids"].clone()).collect();
        assert_eq!(outputs, [json!([65]), json!([66])]);
        let bodies = ["left", "right"].map(|lane| {
            std::fs::read(trace_path(&format!("http-{label}-{lane}-request.json"))).unwrap()
        });
        if let Some(before) = &expected {
            assert_eq!(before, &bodies);
        } else {
            expected = Some(bodies);
        }
        for (lane, reply) in replies.iter().enumerate() {
            let row = records.iter().find(|r| r["response_id"] == reply["id"]).unwrap();
            let forwards = row["prefill_forwards"].as_array().unwrap();
            assert_eq!(forwards[0]["pair"]["lane"], lane);
            for forward in forwards {
                let rows = forward["rows"].as_u64().unwrap();
                let packed = candidate && rows == 64;
                assert_eq!(forward["handoff"]["source"], if packed { "packed" } else if candidate { "raw_unqualified_width" } else { "raw_disabled" });
                assert_eq!(forward["handoff"]["rank0_control_d2h_bytes"], if packed { 4 } else { 0 });
                assert_eq!(forward["handoff"]["peer_bytes"], rows * if packed { 19_200 } else { 24_576 });
            }
        }
        println!("{label}: paired mock HTTP outputs {outputs:?}; peer payloads {control:?}");
    }
}

fn launches_by_ticket(
    scopes: &[Scope],
) -> std::collections::BTreeMap<(usize, usize, usize, usize), (Vec<LaunchRecord>, Vec<usize>)> {
    let mut tickets = std::collections::BTreeMap::<_, (Vec<_>, Vec<_>)>::new();
    for scope in scopes {
        if let Some((rows, past)) = scope.prefill {
            let (launches, downloads) = tickets
                .entry((scope.slot, rows, past, scope.rank))
                .or_default();
            launches.extend(scope.launches.iter().cloned());
            downloads.extend(&scope.downloads);
        }
    }
    tickets
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires trained L0..2/L41 slices, pinned reuse and ordered expert packs; CPU CUDA mock"]
async fn http_prefill_overlap_preserves_real_ticket_submissions() {
    let (off, off_records, off_scopes, off_peers) = http_trial("off", false, false).await;
    let (on, on_records, on_scopes, on_peers) = http_trial("on", true, false).await;
    for lane in 0..2 {
        let width = [44, 65][lane];
        let output = json!([65 + lane]);
        for (reply, records, enabled) in [
            (&off[lane], &off_records, false),
            (&on[lane], &on_records, true),
        ] {
            assert_eq!(reply["usage"]["prompt_tokens"], width);
            assert_eq!(reply["choices"][0]["token_ids"], output);
            let row = records
                .iter()
                .find(|row| row["response_id"] == reply["id"])
                .unwrap();
            assert_eq!(row["output_ids"], output);
            assert_eq!(row["residency"]["slot"], lane);
            let forwards = row["prefill_forwards"].as_array().unwrap();
            let n = width.min(WIDTH);
            assert_eq!(
                row["prefill_step_rows"],
                if lane == 0 {
                    json!([44])
                } else {
                    json!([64, 1])
                }
            );
            assert_eq!(forwards[0]["past"], 0);
            assert_eq!(forwards[0]["rows"], n);
            assert_eq!(forwards[0]["head"], if lane == 0 { "last" } else { "none" });
            assert_eq!(
                forwards[0]["launches_by_rank"],
                if lane == 0 {
                    json!([0, 0])
                } else {
                    json!([6, 3])
                }
            );
            assert_eq!(forwards[0]["pair"].is_object(), enabled);
            if enabled {
                let pair = &forwards[0]["pair"];
                assert_eq!(pair["lane"], lane);
                assert_eq!(pair["group_id"], "on/1");
                let timer = &pair["first_rank_submission_ns_by_lane"];
                let ns = |v: &Value| v.as_u64().unwrap();
                assert!(ns(&pair["dispatch_start_ns"]) <= ns(&timer[0][0]));
                assert!(ns(&timer[0][0]) <= ns(&timer[0][1]));
                assert!(ns(&timer[0][1]) < ns(&timer[1][0]));
                assert!(ns(&timer[1][0]) <= ns(&timer[1][1]));
                assert!(ns(&timer[1][1]) < ns(&pair["dispatch_end_ns"]));
                assert!(
                    ns(&pair["dispatch_end_ns"])
                        <= ns(&forwards[0]["start_ns"]) + ns(&forwards[0]["elapsed_ns"])
                );
            }
            if lane == 1 {
                assert_eq!(forwards[1]["past"], 64);
                assert_eq!(forwards[1]["rows"], 1);
                assert_eq!(forwards[1]["head"], "last");
                assert_eq!(forwards[1]["launches_by_rank"], json!([0, 0]));
                assert!(forwards[1].get("pair").is_none());
            }
        }
    }
    let paired: Vec<_> = on_records
        .iter()
        .map(|r| &r["prefill_forwards"][0])
        .collect();
    assert_ne!(paired[0]["ticket"], paired[1]["ticket"]);
    for field in [
        "group_id",
        "dispatch_start_ns",
        "dispatch_end_ns",
        "first_rank_submission_ns_by_lane",
    ] {
        assert_eq!(paired[0]["pair"][field], paired[1]["pair"][field]);
    }
    assert_eq!(off_peers, on_peers);
    assert_eq!(
        on_peers.iter().map(|p| p.bytes).collect::<Vec<_>>(),
        [44, 64, 1].map(|m| m * HIDDEN * STREAMS * 2)
    );
    let off_tickets = launches_by_ticket(&off_scopes);
    let on_tickets = launches_by_ticket(&on_scopes);
    assert_eq!(off_tickets, on_tickets);
    let mut gather = Vec::new();
    for (&(slot, m, past, rank), (launches, downloads)) in &on_tickets {
        assert!(launches.iter().any(|l| l.name == "hy4_ordered_hc"));
        let chosen: Vec<_> = launches.iter().filter(|l| l.name == ENTRY).collect();
        assert_eq!(
            chosen.len(),
            if m != 64 {
                0
            } else if rank == 0 {
                6
            } else {
                3
            }
        );
        for launch in chosen {
            assert_eq!(launch.grid[1], m as u32 * 16);
            assert!(matches!(launch.arguments[7], 1 | 16));
        }
        assert_eq!(
            downloads.as_slice(),
            if rank == 1 && m != 64 {
                &[VOCAB * 4][..]
            } else {
                &[]
            }
        );
        if rank == 0 && past == 0 {
            gather.push([false, true].map(|indexed| {
                launches
                    .iter()
                    .find(|l| l.name == "hy4_reuse_project" && (l.arguments[1] != 0) == indexed)
                    .unwrap()
                    .arguments
                    .clone()
            }));
        }
        eprintln!(
            "slot={slot} rank={rank} M={m} past={past} launches={}",
            launches.len()
        );
    }
    assert_eq!(gather.len(), 2);
    // The addresses and extents must match the serial arm for each ticket, and the
    // next slot must bind its own cache state.
    let [[a_swa, a_dsa], [b_swa, b_dsa]]: [[Vec<u64>; 2]; 2] = gather.try_into().unwrap();
    assert_ne!(a_swa[0], b_swa[0], "SWA ring address aliases");
    assert_eq!(a_dsa[0], b_dsa[0], "indexed KV uses the same page pool");
    assert_ne!(a_dsa[1], b_dsa[1], "indexed page-ID address aliases");
    for (a, b) in [(a_swa, b_swa), (a_dsa, b_dsa)] {
        assert_ne!(a[2], b[2], "staging KV address aliases");
        assert_eq!(
            &a[3..6],
            &b[3..6],
            "the same rank reuses its projection workspace"
        );
        assert_eq!([a[7], b[7]], [44, 64]);
    }
    let copy_scopes = |scopes: &[Scope]| -> Vec<_> {
        scopes
            .iter()
            .filter(|s| s.prefill.is_none())
            .map(|s| (s.slot, s.rank, s.copies.clone()))
            .collect()
    };
    assert_eq!(copy_scopes(&off_scopes), copy_scopes(&on_scopes));
    let first_commit = |scopes: &[Scope]| scopes.iter().position(|s| s.prefill.is_none()).unwrap();
    let right_rank1 = |scopes: &[Scope]| {
        scopes
            .iter()
            .position(|s| s.slot == 1 && s.rank == 1 && s.prefill == Some((64, 0)))
            .unwrap()
    };
    assert!(first_commit(&off_scopes) < right_rank1(&off_scopes));
    assert!(right_rank1(&on_scopes) < first_commit(&on_scopes));
    assert_eq!(
        on_scopes
            .iter()
            .filter(|s| s.group.is_some() && s.prefill.is_some())
            .map(|s| (s.slot, s.rank, s.prefill.unwrap()))
            .collect::<Vec<_>>(),
        [
            (0, 0, (44, 0)),
            (0, 1, (44, 0)),
            (1, 0, (64, 0)),
            (0, 1, (44, 0)),
            (1, 1, (64, 0))
        ],
    );
    eprintln!(
        "HTTP off/on fixed IDs [65],[66]; separate physical widths, cache bindings, head download and peer/copy order matched"
    );
}

#[test]
#[ignore = "requires trained L0..2/L41 slices and pinned reuse and ordered expert packs; CPU CUDA mock"]
fn trained_prefill_overlap_discards_and_retires_at_the_correct_boundaries() -> Result<(), String> {
    let mut contexts = EngineContexts::default();
    let layout = CacheLayout::new(16_384, 16, 0, WIDTH).map_err(|e| e.to_string())?;
    let (target, cache) = mock_rank_pair(contexts.mock_sm80_pair()?, layout)?;
    let audit = Rc::new(Audit::default());
    let mut backend = Backend::new(
        super::super::Device {
            target,
            draft: None,
        },
        cache,
        0,
        false,
        VerificationPolicy::PlainQ1,
        None,
        AuditProfiling(audit.clone()),
    )
    .with_overlap_prefill(true);
    let a = backend.admit().map_err(|e| e.message)?;
    let b = backend.admit().map_err(|e| e.message)?;
    let first = [12; 45];
    let second = [29; 64];
    let pair = |left, right, next| {
        [
            BatchPrefillInput {
                slot: a,
                token_ids: left,
                next_first: next,
                want_drafts: false,
            },
            BatchPrefillInput {
                slot: b,
                token_ids: right,
                next_first: None,
                want_drafts: false,
            },
        ]
    };
    mock::clear_launches();
    assert!(
        backend
            .prefill_chunks(&pair(&first, &[VOCAB as i64], Some(137)))
            .is_err()
    );
    assert!(mock::launches().is_empty());
    for slot in [a, b] {
        assert_eq!(
            backend
                .cache
                .committed(slot)
                .map_err(|e| e.to_string())?
                .len(),
            0
        );
    }
    audit.fault.set(Fault::RightForward);
    mock::clear_calls();
    let error = backend
        .prefill_chunks(&pair(&first, &second, Some(137)))
        .err()
        .unwrap();
    assert_eq!(audit.fault.get(), Fault::None);
    assert!(
        error.message.contains("cuLaunchKernel failed") && error.message.contains("(999)"),
        "{}",
        error.message
    );
    assert_eq!(backend.commit_attempts, 0);
    assert_eq!(backend.slots(), 16);
    let calls = mock::calls();
    let failed = calls
        .iter()
        .rposition(|&op| op == Operation::LaunchKernel)
        .unwrap();
    assert_eq!(
        calls[failed + 1..]
            .iter()
            .filter(|&&op| op == Operation::StreamSynchronize)
            .count(),
        2
    );
    for slot in [a, b] {
        assert_eq!(
            backend
                .cache
                .committed(slot)
                .map_err(|e| e.to_string())?
                .len(),
            0
        );
    }
    mock_head_scores(&backend.target.target, &[66]);
    let result = backend
        .prefill_chunks(&pair(&first, &second, Some(137)))
        .map_err(|e| e.message)?;
    assert_eq!([result[0].next_token, result[1].next_token], [137, 66]);
    for (slot, n) in [(a, 45), (b, 64)] {
        assert_eq!(
            backend
                .cache
                .committed(slot)
                .map_err(|e| e.to_string())?
                .len(),
            n
        );
    }
    audit.right_forwarded.set(false);
    audit.fault.set(Fault::RightCommit);
    mock_head_scores(&backend.target.target, &[67, 68]);
    let error = backend
        .prefill_chunks(&pair(&[137; 3], &[138; 5], None))
        .err()
        .unwrap();
    assert_eq!(audit.fault.get(), Fault::None);
    assert!(error.message.contains("cuMemcpyDtoD"), "{}", error.message);
    assert!(
        error
            .message
            .contains("worker retired after a partial cache commit")
    );
    assert_eq!(backend.slots(), 0);
    for slot in [a, b] {
        assert!(matches!(
            backend.cache.committed(slot),
            Err(CacheError::StaleSlot)
        ));
        backend.release(slot).map_err(|e| e.message)?;
    }
    eprintln!("injected right prepare, rank-0 launch, and post-left-commit copy failures checked");
    Ok(())
}
