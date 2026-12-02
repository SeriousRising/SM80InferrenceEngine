use super::*;
use crate::serve::engine::{FakeBatchBackend, GroupMember};
use crate::serve::openai::{ApiError, Message};
use crate::serve::tokenizer::{MOCK_EOS, TokenizerError};
use crate::serve::{MockTokenizer, spawn_worker_batched};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

#[test]
fn initial_resident_wait_ends_when_decode_advances_or_a_long_prompt_is_admitted() {
    let (mut scheduler, _) =
        scheduler_with_chunk("B", 0, config::VerificationPolicy::PlainQ1, None, (), 64);
    assert_eq!(scheduler.initial_resident_chunk(), None);
    scheduler.submit(1, vec![24; 45], 8).unwrap();
    assert_eq!(scheduler.initial_resident_chunk(), Some(64));
    let mut events = Vec::new();
    scheduler.step(&mut events).unwrap();
    assert_eq!(scheduler.initial_resident_chunk(), Some(64));
    scheduler.step(&mut events).unwrap();
    assert_eq!(scheduler.initial_resident_chunk(), None);
    scheduler.cancel(1).unwrap();
    scheduler.submit(2, vec![24; 65], 8).unwrap();
    assert_eq!(scheduler.initial_resident_chunk(), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinary_short_bursts_fill_profiles_a_and_b() {
    for profile in ["A", "B"] {
        for policy in [
            config::VerificationPolicy::PlainQ1,
            config::VerificationPolicy::SerialQ1,
        ] {
            short_burst(profile, policy, None, false).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinary_cold_burst_fills_after_earlier_encoder_wait_expires() {
    for profile in ["B", "A"] {
        short_burst(profile, config::VerificationPolicy::SerialQ1, None, true).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the pinned Hy4 tokenizer"]
async fn ordinary_short_bursts_fill_with_pinned_chat_prompts() {
    let dir = std::env::var_os("SM80_HY4_TOKENIZER_DIR").unwrap();
    let tokenizer = Hy4Tokenizer::load(Path::new(&dir)).unwrap();
    for profile in ["A", "B"] {
        for straddles in [false, true] {
            short_burst(
                profile,
                config::VerificationPolicy::SerialQ1,
                Some(tokenizer.clone()),
                straddles,
            )
            .await;
        }
    }
}

struct GatedEncoder {
    inner: Box<dyn Tokenizer + Send>,
    gates: [Option<mpsc::Receiver<()>>; 3],
    encoded: usize,
    first_prompt: Option<Vec<i64>>,
}

impl Tokenizer for GatedEncoder {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        if let Some(gate) = self.gates.get_mut(self.encoded).and_then(Option::take) {
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        self.encoded += 1;
        if let Some(ids) = self.first_prompt.take() {
            return Ok(ids);
        }
        self.inner.encode_chat(messages, tools, kwargs)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.inner.decode(ids)
    }
}

struct GatedEngine {
    inner: BatchedScheduler<Backend<TestTarget>>,
    after_prefill: Mutex<Option<mpsc::Sender<()>>>,
    stepped: bool,
}

impl BatchedEngine for GatedEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        self.inner.validate(prompt_tokens, max_tokens)
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn resident_slot_limit(&self) -> Option<usize> {
        self.inner.resident_slot_limit()
    }

    fn initial_resident_chunk(&self) -> Option<usize> {
        if self.stepped
            && let Some(resume) = self.after_prefill.lock().unwrap().take()
        {
            resume.send(()).unwrap();
        }
        self.inner.initial_resident_chunk()
    }

    fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError> {
        self.inner.submit_request(request)
    }

    fn submit_group(
        &mut self,
        members: Vec<GroupMember>,
        prefixes: &[usize],
    ) -> Result<(), ApiError> {
        self.inner.submit_group(members, prefixes)
    }

    fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
        self.inner.cancel(id)
    }

    fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }

    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        self.inner.step(events)?;
        self.stepped = true;
        Ok(())
    }
}

async fn short_burst(
    name: &str,
    policy: config::VerificationPolicy,
    tokenizer: Option<Hy4Tokenizer>,
    straddles: bool,
) {
    let instance = format!("capacity-{name}-{}-{straddles}", policy.name());
    let mut options = opts(&["--profile", name, "--instance-id", &instance]).unwrap();
    options.serve.thinking = false;
    let count = options.profile.slots;
    let output_tokens = if straddles { 7 } else { 2 };
    let (path, trace) = trace_file(&instance, policy != config::VerificationPolicy::PlainQ1);
    let (started, first_prefill) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let (encode, start_encoding) = mpsc::channel();
    let (resume, resume_encoding) = mpsc::channel();
    let (audit_tx, audit_rx) = std::sync::mpsc::channel();
    let pinned = tokenizer.is_some();
    let chunk = options.prefill_chunk;
    let name = options.profile.name;
    let worker = spawn_worker_batched(move || {
        let prefixes = if straddles { 0 } else { 2 };
        let (engine, audit) = scheduler_with_chunk(name, prefixes, policy, Some(trace), (), chunk);
        {
            let mut audit = audit.lock().unwrap();
            audit.first_prefill_gate = Some((started, gate));
            if straddles {
                audit.draft_matches = Some([5; 2]);
            }
        }
        audit_tx.send(audit).unwrap();
        let encoder: Box<dyn Tokenizer + Send> = match tokenizer {
            Some(tokenizer) => Box::new(tokenizer),
            None => Box::new(MockTokenizer::default()),
        };
        let (engine, encoder): (Box<dyn BatchedEngine>, Box<dyn Tokenizer + Send>) = if straddles {
            // Keep two requests ready before the first prefill. The third spends that
            // turn's wait and stays pending until the scheduler checks again after prefill.
            (
                Box::new(GatedEngine {
                    inner: engine,
                    after_prefill: Mutex::new(Some(resume)),
                    stepped: false,
                }),
                Box::new(GatedEncoder {
                    inner: encoder,
                    gates: [Some(start_encoding), None, Some(resume_encoding)],
                    encoded: 0,
                    first_prompt: None,
                }),
            )
        } else {
            (Box::new(engine), encoder)
        };
        Ok((engine, encoder, Box::new(MockTokenizer::default())))
    })
    .unwrap();
    let audit = audit_rx.recv().unwrap();
    let server = Server::start("127.0.0.1:0".parse().unwrap(), options.serve, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let url = format!("http://{}/v1/chat/completions", server.address);
    let chat = |lane: usize| {
        let client = client.clone();
        let url = url.clone();
        let wire = Request::post(url)
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                json!({
                    "messages":[{"role":"user","content":if pinned {
                        format!("HY-{name}-{:02}-731\nRepeat the code on the first line exactly. Output only that code.", lane + 1)
                    } else {
                        format!("{}{}", "x".repeat(35), char::from(b'A' + lane as u8))
                    }}],
                    "max_tokens":output_tokens, "return_token_ids":true, "seed":17+lane,
                })
                .to_string(),
            )))
            .unwrap();
        tokio::spawn(async move {
            let response = client.request(wire).await.unwrap();
            assert_eq!(response.status(), 200);
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        })
    };
    let lead = if straddles { 3 } else { 1 };
    let mut jobs = (0..lead).map(chat).collect::<Vec<_>>();
    if straddles {
        wait_for_inflight(&worker, lead).await;
        encode.send(()).unwrap();
    }
    tokio::task::spawn_blocking(move || first_prefill.recv_timeout(Duration::from_secs(5)))
        .await
        .unwrap()
        .expect("the first request dispatches with no cohort to wait for");
    jobs.extend((lead..count).map(chat));
    wait_for_inflight(&worker, count).await;
    release.send(()).unwrap();
    let results = tokio::time::timeout(Duration::from_secs(10), async {
        let mut results = Vec::new();
        for job in jobs {
            let reply = job.await.unwrap();
            let first = if pinned { 120031 } else { 108 };
            assert_eq!(
                reply["choices"][0]["token_ids"],
                json!((first..first + output_tokens).collect::<Vec<_>>())
            );
            assert_eq!(reply["usage"]["prompt_tokens"], 45);
            results.push(reply);
        }
        results
    })
    .await
    .expect("every admitted request finishes");

    let records: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), count);
    let mut slots = HashSet::new();
    let mut prompt_hashes = HashSet::new();
    let mut expected_prefill = HashSet::new();
    let mut start = 0;
    let mut end = u64::MAX;
    for reply in results {
        let record = records
            .iter()
            .find(|r| r["response_id"] == reply["id"])
            .unwrap();
        assert_eq!(record["output_ids"], reply["choices"][0]["token_ids"]);
        assert!(prompt_hashes.insert(record["prompt_ids_sha256"].as_str().unwrap()));
        let residency = &record["residency"];
        let slot = residency["slot"].as_u64().unwrap() as usize;
        let cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap() as usize;
        if straddles {
            assert_eq!(cached, 0);
        }
        slots.insert(slot);
        expected_prefill.extend((cached..45).map(|row| (slot, row)));
        start = start.max(residency["start_ns"].as_u64().unwrap());
        end = end.min(residency["end_ns"].as_u64().unwrap());
    }
    assert!(
        slots.len() == count && start < end,
        "{name} {} used {} of {count} slots, last prefill {start}, first release {end}",
        policy.name(),
        slots.len()
    );

    let audit = audit.lock().unwrap();
    let mut prefill_rows = HashSet::new();
    let mut decode_rows = HashSet::new();
    for (slot, position, ids) in &audit.runs {
        if *position < 45 {
            for row in *position..position + ids.len() {
                assert!(
                    prefill_rows.insert((*slot, row)),
                    "duplicate prefill for slot {slot} at {row}"
                );
            }
        } else {
            assert!(
                decode_rows.insert((*slot, *position)),
                "duplicate decode for slot {slot} at {position}"
            );
            assert_eq!(ids.len(), 1);
            assert!((45..45 + output_tokens - 1).contains(position));
        }
    }
    assert_eq!(decode_rows.len(), count * (output_tokens - 1));
    assert_eq!(prefill_rows, expected_prefill);
    assert_eq!(
        audit.drafts.len(),
        if policy == config::VerificationPolicy::PlainQ1 {
            0
        } else {
            count
        }
    );
    assert_eq!(worker.inflight(), 0);
    assert!(!worker.is_dead());
    std::fs::remove_file(path).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn established_http_decode_advances_while_short_waves_queue_and_run() {
    let (resume, gate) = mpsc::channel();
    let shared_rounds = Arc::new(AtomicUsize::new(0));
    let rounds = shared_rounds.clone();
    let worker = spawn_worker_batched(move || {
        let backend = FakeBatchBackend {
            decode_delay: Duration::from_millis(4),
            shared_multi_decode_steps: Some(rounds),
            ..Default::default()
        };
        let engine = BatchedScheduler::new(backend, 3, 512, 4096, vec![i64::from(MOCK_EOS)])
            .with_resident_slots(5);
        let encoder = GatedEncoder {
            inner: Box::new(MockTokenizer::default()),
            gates: [None, Some(gate), None],
            encoded: 0,
            first_prompt: Some(FakeBatchBackend::scripted_prompt(
                &[&[i32::from(b'x')][..]; 128],
            )),
        };
        Ok((
            Box::new(engine),
            Box::new(encoder),
            Box::new(MockTokenizer::default()),
        ))
    })
    .unwrap();
    let config = crate::serve::ServeConfig {
        max_batch: 3,
        resident_slots: Some(5),
        ..Default::default()
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let post = |content: String, max_tokens: usize, stream: bool| {
        let wire = Request::post(format!("http://{}/v1/chat/completions", server.address))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(json!({
                "messages":[{"role":"user","content":content}], "max_tokens":max_tokens, "stream":stream,
            }).to_string()))).unwrap();
        client.request(wire)
    };
    let long = post("Long work".into(), 128, true).await.unwrap();
    assert_eq!(long.status(), 200);
    let mut stream = long.into_body();
    // The assistant role frame and two generated tokens establish the decoder.
    for _ in 0..3 {
        assert!(stream.frame().await.unwrap().unwrap().is_data());
    }
    for wave in 0..2 {
        let short: Vec<_> = (0..4)
            .map(|lane| tokio::spawn(post(format!("Short {wave}/{lane}"), 3, false)))
            .collect();
        if wave == 0 {
            wait_for_inflight(&worker, 5).await;
            tokio::time::timeout(Duration::from_secs(1), async {
                for _ in 0..6 {
                    let frame = stream.frame().await.unwrap().unwrap();
                    let delta = b"\"content\":\"x\"";
                    assert!(
                        frame
                            .data_ref()
                            .unwrap()
                            .windows(delta.len())
                            .any(|part| part == delta)
                    );
                }
            })
            .await
            .expect("established decode must progress with the encoder blocked");
            resume.send(()).unwrap();
        }
        for job in short {
            let response = job.await.unwrap().unwrap();
            assert_eq!(response.status(), 200);
            let body: Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(body["usage"]["completion_tokens"], 3);
        }
        assert_eq!(
            worker.inflight(),
            1,
            "each short HTTP wave finishes before the long request"
        );
    }
    assert!(shared_rounds.load(Ordering::Relaxed) > 0);
    let tail = stream.collect().await.unwrap().to_bytes();
    assert!(tail.ends_with(b"data: [DONE]\n\n"));
    assert_eq!(worker.inflight(), 0);
}

async fn wait_for_inflight(worker: &crate::serve::WorkerHandle, count: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.inflight() != count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all ordinary HTTP requests reached the worker");
}
