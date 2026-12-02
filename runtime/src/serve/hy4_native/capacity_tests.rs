use super::*;
use crate::serve::{MockTokenizer, spawn_worker_batched};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use std::collections::HashSet;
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
            short_burst(profile, policy, None).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the pinned Hy4 tokenizer"]
async fn ordinary_short_bursts_fill_with_pinned_chat_prompts() {
    let dir = std::env::var_os("SM80_HY4_TOKENIZER_DIR").unwrap();
    let tokenizer = Hy4Tokenizer::load(Path::new(&dir)).unwrap();
    for profile in ["A", "B"] {
        short_burst(
            profile,
            config::VerificationPolicy::SerialQ1,
            Some(tokenizer.clone()),
        )
        .await;
    }
}

async fn short_burst(
    name: &str,
    policy: config::VerificationPolicy,
    tokenizer: Option<Hy4Tokenizer>,
) {
    let instance = format!("capacity-{name}-{}", policy.name());
    let mut options = opts(&["--profile", name, "--instance-id", &instance]).unwrap();
    options.serve.thinking = false;
    let count = options.profile.slots;
    let (path, trace) = trace_file(&instance, policy != config::VerificationPolicy::PlainQ1);
    let (started, first_prefill) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let (audit_tx, audit_rx) = std::sync::mpsc::channel();
    let pinned = tokenizer.is_some();
    let chunk = options.prefill_chunk;
    let name = options.profile.name;
    let worker = spawn_worker_batched(move || {
        let (engine, audit) = scheduler_with_chunk(name, 2, policy, Some(trace), (), chunk);
        audit.lock().unwrap().first_prefill_gate = Some((started, gate));
        audit_tx.send(audit).unwrap();
        let encoder: Box<dyn Tokenizer + Send> = match tokenizer {
            Some(tokenizer) => Box::new(tokenizer),
            None => Box::new(MockTokenizer::default()),
        };
        Ok((
            Box::new(engine),
            encoder,
            Box::new(MockTokenizer::default()),
        ))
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
                        format!("HY-{name}-{:02}-{}\nRepeat the code on the first line exactly. Output only that code.", lane + 1, 731 + lane)
                    } else {
                        format!("{}{}", "x".repeat(35), char::from(b'A' + lane as u8))
                    }}],
                    "max_tokens":2, "return_token_ids":true, "seed":17+lane,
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
    let mut jobs = vec![chat(0)];
    tokio::task::spawn_blocking(move || first_prefill.recv_timeout(Duration::from_secs(5)))
        .await
        .unwrap()
        .expect("the first request dispatches with no cohort to wait for");
    jobs.extend((1..count).map(chat));
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.inflight() != count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all ordinary requests reached the worker during the first prefill");
    release.send(()).unwrap();
    let results = tokio::time::timeout(Duration::from_secs(10), async {
        let mut results = Vec::new();
        for job in jobs {
            let reply = job.await.unwrap();
            let first = if pinned { 120031 } else { 108 };
            assert_eq!(reply["choices"][0]["token_ids"], json!([first, first + 1]));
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
    let mut decode_slots = HashSet::new();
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
                decode_slots.insert(*slot),
                "duplicate decode for slot {slot}"
            );
            assert_eq!((*position, ids.len()), (45, 1));
        }
    }
    assert_eq!(decode_slots.len(), count);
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
