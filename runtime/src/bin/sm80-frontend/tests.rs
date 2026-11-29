use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request as HttpRequest, Response, StatusCode};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};

use super::*;

#[derive(Clone)]
enum FakeBehavior {
    Stream {
        chunks: Vec<Bytes>,
        delay: Duration,
        hold: bool,
        fail: bool,
    },
    ChunkedJson {
        chunks: Vec<Bytes>,
        delay: Duration,
    },
    Json(Bytes),
    Status {
        status: StatusCode,
        body: Bytes,
        retry_after: Option<&'static str>,
    },
}

struct FakeUpstream {
    address: SocketAddr,
    behavior: Arc<Mutex<FakeBehavior>>,
    requests: Arc<Mutex<Vec<Bytes>>>,
    closed: Arc<Notify>,
    server: JoinHandle<()>,
}

impl FakeUpstream {
    fn start(behavior: FakeBehavior) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let listener = TcpListener::from_std(listener).unwrap();
        let behavior = Arc::new(Mutex::new(behavior));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let closed = Arc::new(Notify::new());
        let server = {
            let behavior = Arc::clone(&behavior);
            let requests = Arc::clone(&requests);
            let closed = Arc::clone(&closed);
            tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        break;
                    };
                    let behavior = Arc::clone(&behavior);
                    let requests = Arc::clone(&requests);
                    let closed = Arc::clone(&closed);
                    tokio::spawn(async move {
                        let service = service_fn(move |request| {
                            fake_route(
                                request,
                                behavior.lock().unwrap().clone(),
                                Arc::clone(&requests),
                                Arc::clone(&closed),
                            )
                        });
                        let _ = http1::Builder::new()
                            .serve_connection(TokioIo::new(stream), service)
                            .await;
                    });
                }
            })
        };
        Self {
            address,
            behavior,
            requests,
            closed,
            server,
        }
    }

    fn set(&self, behavior: FakeBehavior) {
        *self.behavior.lock().unwrap() = behavior;
    }
}

impl Drop for FakeUpstream {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn fake_route(
    request: HttpRequest<hyper::body::Incoming>,
    behavior: FakeBehavior,
    requests: Arc<Mutex<Vec<Bytes>>>,
    closed: Arc<Notify>,
) -> Result<Response<ResponseBody>, Infallible> {
    if request.uri().path() == "/v1/models" {
        return Ok(json_response(
            StatusCode::OK,
            Bytes::from_static(br#"{"object":"list","data":[]}"#),
        ));
    }
    let body = request.into_body().collect().await.unwrap().to_bytes();
    requests.lock().unwrap().push(body);
    match behavior {
        FakeBehavior::Json(body) => Ok(json_response(StatusCode::OK, body)),
        FakeBehavior::ChunkedJson { chunks, delay } => {
            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(async move {
                for (index, chunk) in chunks.into_iter().enumerate() {
                    if !delay.is_zero() && index > 0 {
                        sleep(delay).await;
                    }
                    if tx.send(Ok(chunk)).is_err() {
                        return;
                    }
                }
            });
            let body = FakeBody { events: rx, closed };
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header(hyper::header::CONTENT_TYPE, "application/json")
                .body(body.boxed())
                .unwrap())
        }
        FakeBehavior::Status {
            status,
            body,
            retry_after,
        } => {
            let mut response = json_response(status, body);
            if let Some(retry_after) = retry_after {
                response
                    .headers_mut()
                    .insert(hyper::header::RETRY_AFTER, retry_after.parse().unwrap());
            }
            Ok(response)
        }
        FakeBehavior::Stream {
            chunks,
            delay,
            hold,
            fail,
        } => {
            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(async move {
                for (index, chunk) in chunks.into_iter().enumerate() {
                    if !delay.is_zero() && index > 0 {
                        sleep(delay).await;
                    }
                    if tx.send(Ok(chunk)).is_err() {
                        return;
                    }
                }
                if fail {
                    sleep(Duration::from_millis(10)).await;
                    let _ = tx.send(Err("injected upstream failure".into()));
                } else if hold {
                    std::future::pending::<()>().await;
                }
            });
            let body = FakeBody { events: rx, closed };
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header(hyper::header::CONTENT_TYPE, "text/event-stream")
                .body(body.boxed())
                .unwrap())
        }
    }
}

struct FakeBody {
    events: mpsc::UnboundedReceiver<Result<Bytes, BoxError>>,
    closed: Arc<Notify>,
}

impl Body for FakeBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.events.poll_recv(cx) {
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(Some(Err(error))) => Poll::Ready(Some(Err(error))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for FakeBody {
    fn drop(&mut self) {
        self.closed.notify_waiters();
    }
}

fn client() -> HttpClient {
    Client::builder(TokioExecutor::new()).build(HttpConnector::new())
}

fn stream_chunks(count: usize) -> Vec<Bytes> {
    (0..count)
        .map(|index| {
            Bytes::from(format!(
                "data: {{\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":{index},\"delta\":{{\"content\":\"x\"}},\"finish_reason\":null}}]}}\n\n"
            ))
        })
        .collect()
}

fn request_body(stream: bool) -> Bytes {
    Bytes::from(format!(
        "{{\"model\":\"qwen3.8-flash-next\",\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}],\"max_tokens\":16,\"stream\":{stream}}}"
    ))
}

fn chat_request(address: SocketAddr, body: Bytes) -> HttpRequest<Full<Bytes>> {
    HttpRequest::post(format!("http://{address}/v1/chat/completions"))
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(Full::new(body))
        .unwrap()
}

fn frontend(fake: &FakeUpstream) -> Frontend {
    frontend_with_capacity(fake, 4)
}

fn frontend_with_capacity(fake: &FakeUpstream, max_requests: usize) -> Frontend {
    let config = Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        upstream: Upstream::new(&format!("http://{}/v1", fake.address)).unwrap(),
        capacities: WorkerCapacities {
            max_requests,
            ..Config::default().capacities
        },
        ..Config::default()
    };
    Frontend::start(config).unwrap()
}

async fn wait_clean(runtime: &RuntimeHandle) {
    timeout(Duration::from_secs(2), async {
        while runtime.usage() != Usage::default() {
            sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("reservation was not released");
}

async fn wait_upstream_close(fake: &FakeUpstream) {
    timeout(Duration::from_secs(2), fake.closed.notified())
        .await
        .expect("upstream response body was not closed");
}

#[tokio::test]
async fn streaming_passes_request_and_sse_bytes_unchanged() {
    let chunks = vec![
        Bytes::from_static(b"data: {\"id\":\"chatcmpl-test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel"),
        Bytes::from_static(b"lo\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n"),
    ];
    let expected = chunks.concat();
    let fake = FakeUpstream::start(FakeBehavior::Stream {
        chunks,
        delay: Duration::ZERO,
        hold: false,
        fail: false,
    });
    let frontend = frontend(&fake);
    let request = request_body(true);
    let response = client()
        .request(chat_request(frontend.address, request.clone()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), expected);
    assert_eq!(fake.requests.lock().unwrap().as_slice(), &[request]);
    wait_clean(&frontend.runtime).await;
}

#[tokio::test]
async fn non_streaming_passes_json_unchanged_and_releases() {
    let upstream_body = Bytes::from_static(
        br#"{ "id": "chatcmpl-test", "choices": [{"message":{"content":"hello"}}] }"#,
    );
    let fake = FakeUpstream::start(FakeBehavior::Json(upstream_body.clone()));
    let frontend = frontend(&fake);
    let request = request_body(false);
    let response = client()
        .request(chat_request(frontend.address, request.clone()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body, upstream_body);
    assert_eq!(fake.requests.lock().unwrap().as_slice(), &[request]);
    wait_clean(&frontend.runtime).await;
}

#[tokio::test]
async fn upstream_4xx_passes_through_unchanged_and_5xx_stays_502() {
    let body_400 = Bytes::from_static(
        br#"{"error":{"message":"temperature 1.0 is not supported","type":"invalid_request_error"}}"#,
    );
    let fake = FakeUpstream::start(FakeBehavior::Status {
        status: StatusCode::BAD_REQUEST,
        body: body_400.clone(),
        retry_after: None,
    });
    let frontend = frontend(&fake);
    let client = client();
    // Non-streaming and streaming requests alike get the real 400.
    for streaming in [false, true] {
        let response = client
            .request(chat_request(frontend.address, request_body(streaming)))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body, body_400);
        wait_clean(&frontend.runtime).await;
    }
    // A 429 shed keeps its status, body, and Retry-After.
    fake.set(FakeBehavior::Status {
        status: StatusCode::TOO_MANY_REQUESTS,
        body: Bytes::from_static(br#"{"error":{"message":"queue is full"}}"#),
        retry_after: Some("7"),
    });
    let response = client
        .request(chat_request(frontend.address, request_body(false)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response.headers().get(hyper::header::RETRY_AFTER).unwrap(),
        "7"
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(body.windows(11).any(|w| w == b"queue is fu"));
    wait_clean(&frontend.runtime).await;
    // A 5xx is a gateway failure, still masked as 502.
    fake.set(FakeBehavior::Status {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        body: Bytes::from_static(b"boom"),
        retry_after: None,
    });
    let response = client
        .request(chat_request(frontend.address, request_body(false)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    response.into_body().collect().await.unwrap();
    wait_clean(&frontend.runtime).await;
}

#[test]
fn reservation_reads_max_completion_tokens_with_precedence() {
    let body = Bytes::from(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":9,"max_completion_tokens":40}"#,
    );
    let estimate = (body.len() / 3) as u64;
    let prepared = prepare_chat(body, 128).unwrap();
    assert_eq!(prepared.reserved_tokens, 40 + estimate);
    let body = Bytes::from(r#"{"messages":[],"max_completion_tokens":null,"max_tokens":7}"#);
    let estimate = (body.len() / 3) as u64;
    let prepared = prepare_chat(body, 128).unwrap();
    assert_eq!(prepared.reserved_tokens, 7 + estimate);
    assert!(
        prepare_chat(Bytes::from(r#"{"max_completion_tokens":"x"}"#), 128).is_err(),
        "non-integer max_completion_tokens is rejected"
    );
}

#[tokio::test]
async fn capacity_rejection_returns_retry_after_and_does_not_leak() {
    let fake = FakeUpstream::start(FakeBehavior::Stream {
        chunks: stream_chunks(1),
        delay: Duration::ZERO,
        hold: true,
        fail: false,
    });
    let frontend = frontend_with_capacity(&fake, 1);
    let client = client();
    let first = client
        .request(chat_request(frontend.address, request_body(true)))
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let rejected = client
        .request(chat_request(frontend.address, request_body(true)))
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        rejected.headers().get(hyper::header::RETRY_AFTER).unwrap(),
        "1"
    );
    rejected.into_body().collect().await.unwrap();
    drop(first);
    wait_upstream_close(&fake).await;
    wait_clean(&frontend.runtime).await;
}

#[tokio::test]
async fn client_disconnect_closes_upstream_then_releases_reservation() {
    let fake = FakeUpstream::start(FakeBehavior::Stream {
        chunks: stream_chunks(1),
        delay: Duration::ZERO,
        hold: true,
        fail: false,
    });
    let frontend = frontend(&fake);
    let body = request_body(true);
    let mut stream = TcpStream::connect(frontend.address).await.unwrap();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        frontend.address,
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.write_all(&body).await.unwrap();
    let mut received = vec![0; 4096];
    let read = timeout(Duration::from_secs(2), stream.read(&mut received))
        .await
        .unwrap()
        .unwrap();
    assert!(read > 0);
    assert!(received[..read].starts_with(b"HTTP/1.1 200 OK"));
    drop(stream);
    wait_upstream_close(&fake).await;
    wait_clean(&frontend.runtime).await;
}

#[tokio::test]
async fn upstream_failure_mid_stream_emits_sse_error_and_releases() {
    let first =
        Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n");
    let fake = FakeUpstream::start(FakeBehavior::Stream {
        chunks: vec![first.clone()],
        delay: Duration::ZERO,
        hold: false,
        fail: true,
    });
    let frontend = frontend(&fake);
    let response = client()
        .request(chat_request(frontend.address, request_body(true)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(body.starts_with(&first));
    let tail = std::str::from_utf8(&body[first.len()..]).unwrap();
    assert!(tail.starts_with("data: {\"error\":"));
    assert!(tail.contains("\"type\":\"upstream_error\""), "{tail}");
    assert!(tail.ends_with("\n\n"));
    wait_clean(&frontend.runtime).await;
}

#[tokio::test]
async fn models_health_and_missing_routes_work() {
    let fake = FakeUpstream::start(FakeBehavior::Json(Bytes::new()));
    let frontend = frontend(&fake);
    let client = client();
    let models = client
        .request(
            HttpRequest::get(format!("http://{}/v1/models", frontend.address))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models.status(), StatusCode::OK);
    let models = models.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(models.as_ref(), br#"{"object":"list","data":[]}"#);

    let health = client
        .request(
            HttpRequest::get(format!("http://{}/health", frontend.address))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    health.into_body().collect().await.unwrap();
    assert_eq!(frontend.runtime.usage(), Usage::default());
}

fn frontend_for_upstream(address: SocketAddr, max_requests: usize) -> Frontend {
    let config = Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        upstream: Upstream::new(&format!("http://{address}/v1")).unwrap(),
        capacities: WorkerCapacities {
            max_requests,
            ..Config::default().capacities
        },
        ..Config::default()
    };
    Frontend::start(config).unwrap()
}

/// Milestone 6 shape: the Bend-admission frontend in front of the native
/// engine's own OpenAI server (`sm80-serve`, here with its mock engine and
/// mock tokenizer so the test stays on CPU). The frontend must pass the
/// native worker's SSE and JSON through unchanged and release the
/// reservation after each shape. Native is single-sequence, so the
/// frontend runs with one admission slot (docs/native-serve.md).
#[tokio::test]
async fn frontend_in_front_of_native_serve_mock() {
    use sm80_runtime::serve::engine::MockEngine as NativeMock;
    use sm80_runtime::serve::tokenizer::{MOCK_EOS, MockTokenizer, mock_reply_ids};
    use sm80_runtime::serve::{ServeConfig, Server as NativeServer, spawn_worker};

    let worker = spawn_worker(vec![i64::from(MOCK_EOS)], || {
        Ok((
            Box::new(NativeMock {
                reply: mock_reply_ids("native mock café"),
                ..NativeMock::default()
            }) as Box<dyn sm80_runtime::serve::Engine>,
            Box::new(MockTokenizer::default()) as Box<dyn sm80_runtime::serve::Tokenizer>,
            Box::new(MockTokenizer::default()) as Box<dyn sm80_runtime::serve::Tokenizer + Send>,
        ))
    })
    .unwrap();
    let native = NativeServer::start(
        "127.0.0.1:0".parse().unwrap(),
        ServeConfig::default(),
        &worker,
    )
    .unwrap();
    let frontend = frontend_for_upstream(native.address, 1);
    let client = client();

    // Streaming through both hops reassembles the mock reply exactly.
    let response = client
        .request(chat_request(
            frontend.address,
            Bytes::from(
                r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],
                    "max_tokens":32,"temperature":0,"stream":true,
                    "stream_options":{"include_usage":true}}"#,
            ),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&body).unwrap();
    let mut streamed = String::new();
    let mut usage = None;
    for event in body.split("\n\n").filter(|event| !event.is_empty()) {
        let payload = event.strip_prefix("data: ").unwrap();
        if payload == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(payload).unwrap();
        if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
            streamed.push_str(content);
        }
        if !chunk["usage"].is_null() {
            usage = Some(chunk["usage"].clone());
        }
    }
    assert_eq!(streamed, "native mock café");
    let usage = usage.expect("usage chunk survives both hops");
    assert_eq!(usage["prompt_tokens"], 3);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
    wait_clean(&frontend.runtime).await;

    // Non-streaming passes the native completion JSON through unchanged.
    let response = client
        .request(chat_request(
            frontend.address,
            Bytes::from(
                r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stream":false}"#,
            ),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let value: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(value["object"], "chat.completion");
    assert_eq!(
        value["choices"][0]["message"]["content"],
        "native mock café"
    );
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    wait_clean(&frontend.runtime).await;

    // /v1/models is proxied from the native worker without admission.
    let models = client
        .request(
            HttpRequest::get(format!("http://{}/v1/models", frontend.address))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models.status(), StatusCode::OK);
    let value: serde_json::Value =
        serde_json::from_slice(&models.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(value["data"][0]["id"], "qwen3.8-flash-next");
    assert_eq!(frontend.runtime.usage(), Usage::default());
}

#[tokio::test]
async fn bend_policy_flag_selects_bend_runtime_policy() {
    assert_eq!(
        parse_args_from(std::iter::empty()).unwrap().policy,
        PolicyKind::Reference
    );
    let config = parse_args_from(["--policy".to_owned(), "bend".to_owned()]).unwrap();
    assert_eq!(config.policy, PolicyKind::Bend);
    let fake = FakeUpstream::start(FakeBehavior::Json(Bytes::new()));
    let frontend = Frontend::start(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        upstream: Upstream::new(&format!("http://{}/v1", fake.address)).unwrap(),
        ..config
    })
    .unwrap();
    assert_eq!(frontend.runtime.policy, PolicyKind::Bend);
}

async fn measure(client: &HttpClient, address: SocketAddr, body: Bytes) -> (Duration, Duration) {
    let started = Instant::now();
    let response = client.request(chat_request(address, body)).await.unwrap();
    let mut body = response.into_body();
    let first = body.frame().await.unwrap().unwrap();
    assert!(first.into_data().is_ok());
    let first_chunk = started.elapsed();
    while let Some(frame) = body.frame().await {
        frame.unwrap();
    }
    (first_chunk, started.elapsed())
}

fn median(values: &mut [Duration]) -> Duration {
    values.sort();
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2
    } else {
        values[middle]
    }
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}

fn report(label: &str, values: &mut [Duration]) -> Duration {
    let median = median(values);
    println!(
        "{label}: median={:.1}us range={:.1}..{:.1}us",
        micros(median),
        micros(*values.first().unwrap()),
        micros(*values.last().unwrap())
    );
    median
}

#[tokio::test]
#[ignore = "localhost latency benchmark"]
async fn latency_benchmark_200_chunks_20_runs() {
    const RUNS: usize = 20;
    let fake = FakeUpstream::start(FakeBehavior::Stream {
        chunks: stream_chunks(200),
        delay: Duration::from_micros(100),
        hold: false,
        fail: false,
    });
    let frontend = frontend(&fake);
    let client = client();
    let body = request_body(true);
    let mut direct_first = Vec::with_capacity(RUNS);
    let mut direct_total = Vec::with_capacity(RUNS);
    let mut frontend_first = Vec::with_capacity(RUNS);
    let mut frontend_total = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let (first, total) = measure(&client, fake.address, body.clone()).await;
        direct_first.push(first);
        direct_total.push(total);
        let (first, total) = measure(&client, frontend.address, body.clone()).await;
        frontend_first.push(first);
        frontend_total.push(total);
    }
    println!("runs={RUNS} streamed_chunks=200");
    let direct_first = report("direct time-to-first-chunk", &mut direct_first);
    let frontend_first = report("frontend time-to-first-chunk", &mut frontend_first);
    let direct_total = report("direct total", &mut direct_total);
    let frontend_total = report("frontend total", &mut frontend_total);
    println!(
        "added median: first_chunk={:.1}us total={:.1}us",
        micros(frontend_first - direct_first),
        micros(frontend_total - direct_total)
    );
    wait_clean(&frontend.runtime).await;
    fake.set(FakeBehavior::Json(Bytes::new()));
}

#[tokio::test]
async fn worker_disconnect_delivers_queued_terminal_events_then_fails_remaining_subscribers() {
    let model = ModelFingerprint::from("qwen3.8-flash-next");
    let capacities = WorkerCapacities {
        max_requests: 4,
        tokens: 1_000,
        cache: 0,
    };
    let (handle, io, _driver) =
        RuntimeHandle::spawn(PolicyKind::Reference, capacities, model.clone());

    let req1 = Request {
        id: RequestId(1),
        generation: Generation(1),
        model: model.clone(),
        reservation: Reservation {
            tokens: 64,
            cache: 0,
        },
    };
    let req2 = Request {
        id: RequestId(2),
        generation: Generation(1),
        model: model.clone(),
        reservation: Reservation {
            tokens: 64,
            cache: 0,
        },
    };
    let (sub1, mut rx1) = handle.submit(req1.clone()).unwrap();
    let (sub2, mut rx2) = handle.submit(req2.clone()).unwrap();
    let h1 = EventHeader {
        submission_id: sub1,
        request_id: req1.id,
        generation: req1.generation,
    };
    let h2 = EventHeader {
        submission_id: sub2,
        request_id: req2.id,
        generation: req2.generation,
    };

    // Queue a complete response for sub1, and only Started for sub2, then drop the worker IO.
    io.events.send(WorkerEvent::Started(h1)).unwrap();
    io.events
        .send(WorkerEvent::Token {
            header: h1,
            text: "finished reply".to_owned(),
        })
        .unwrap();
    io.events.send(WorkerEvent::Completed(h1)).unwrap();
    io.events.send(WorkerEvent::Started(h2)).unwrap();
    drop(io);
    handle.wake();

    // Subscriber 1 must receive all queued events including Completed (never dropped or failed).
    let mut events1 = Vec::new();
    while let Some(ev) = timeout(Duration::from_secs(2), rx1.recv())
        .await
        .expect("sub1 did not finish promptly")
    {
        events1.push(ev);
    }
    assert!(
        matches!(
            events1.as_slice(),
            [
                WorkerEvent::Started(a),
                WorkerEvent::Token { text, .. },
                WorkerEvent::Completed(b),
            ] if *a == h1 && *b == h1 && text == "finished reply"
        ),
        "unexpected sub1 events: {events1:?}"
    );

    // Subscriber 2 must receive its queued Started followed by an explicit Failed event, then close.
    let mut events2 = Vec::new();
    while let Some(ev) = timeout(Duration::from_secs(2), rx2.recv())
        .await
        .expect("sub2 hung after worker disconnect")
    {
        events2.push(ev);
    }
    assert!(
        matches!(
            events2.as_slice(),
            [
                WorkerEvent::Started(a),
                WorkerEvent::Failed { header, error },
            ] if *a == h2 && *header == h2 && error.contains("disconnected")
        ),
        "unexpected sub2 events: {events2:?}"
    );
    assert!(!handle.worker_alive());
    wait_clean(&handle).await;
    assert!(handle.subscribers.lock().unwrap().is_empty());
}

#[tokio::test]
async fn worker_disconnect_discovered_on_submit_preserves_queued_terminal_events_and_fails_inflight()
 {
    let model = ModelFingerprint::from("qwen3.8-flash-next");
    let capacities = WorkerCapacities {
        max_requests: 4,
        tokens: 1_000,
        cache: 0,
    };
    let (handle, io, _driver) =
        RuntimeHandle::spawn(PolicyKind::Reference, capacities, model.clone());

    let req1 = Request {
        id: RequestId(10),
        generation: Generation(1),
        model: model.clone(),
        reservation: Reservation {
            tokens: 32,
            cache: 0,
        },
    };
    let req2 = Request {
        id: RequestId(11),
        generation: Generation(1),
        model: model.clone(),
        reservation: Reservation {
            tokens: 32,
            cache: 0,
        },
    };
    let (sub1, mut rx1) = handle.submit(req1.clone()).unwrap();
    let (sub2, mut rx2) = handle.submit(req2.clone()).unwrap();
    let h1 = EventHeader {
        submission_id: sub1,
        request_id: req1.id,
        generation: req1.generation,
    };
    let h2 = EventHeader {
        submission_id: sub2,
        request_id: req2.id,
        generation: req2.generation,
    };

    // Queue Completed for sub1, drop only the worker's command receiver (simulating worker
    // thread death before events sender drops), and discover death via a new submit().
    io.events.send(WorkerEvent::Started(h1)).unwrap();
    io.events.send(WorkerEvent::Completed(h1)).unwrap();
    let sm80_runtime::WorkerIo {
        commands,
        events: _kept_events,
    } = io;
    drop(commands);

    let req3 = Request {
        id: RequestId(12),
        generation: Generation(1),
        model,
        reservation: Reservation {
            tokens: 32,
            cache: 0,
        },
    };
    assert_eq!(
        handle.submit(req3).unwrap_err(),
        SubmitError::WorkerUnavailable
    );

    let mut events1 = Vec::new();
    while let Some(ev) = timeout(Duration::from_secs(2), rx1.recv())
        .await
        .expect("sub1 timed out")
    {
        events1.push(ev);
    }
    assert!(matches!(
        events1.as_slice(),
        [WorkerEvent::Started(a), WorkerEvent::Completed(b)] if *a == h1 && *b == h1
    ));

    let mut events2 = Vec::new();
    while let Some(ev) = timeout(Duration::from_secs(2), rx2.recv())
        .await
        .expect("sub2 hung after submit discovered worker death")
    {
        events2.push(ev);
    }
    assert!(matches!(
        events2.as_slice(),
        [WorkerEvent::Failed { header, .. }] if *header == h2
    ));
    wait_clean(&handle).await;
    assert!(handle.subscribers.lock().unwrap().is_empty());
}

#[tokio::test]
async fn split_utf8_across_http_frames_succeeds_for_non_streaming_and_sse() {
    // 'é' is UTF-8 [0xC3, 0xA9]; split it right across two consecutive HTTP data frames.
    let json_frame1 = Bytes::from_static(
        b"{\"id\":\"chatcmpl-utf8\",\"choices\":[{\"message\":{\"content\":\"caf\xc3",
    );
    let json_frame2 = Bytes::from_static(b"\xa9\"}}]}");
    let expected_json = [json_frame1.as_ref(), json_frame2.as_ref()].concat();

    let fake = FakeUpstream::start(FakeBehavior::ChunkedJson {
        chunks: vec![json_frame1, json_frame2],
        delay: Duration::from_millis(10),
    });
    let frontend = frontend(&fake);
    let client = client();

    // Non-streaming path: must return HTTP 200 with intact "café" JSON (not 502).
    let response = client
        .request(chat_request(frontend.address, request_body(false)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), expected_json.as_slice());
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["choices"][0]["message"]["content"], "café");
    wait_clean(&frontend.runtime).await;

    // SSE streaming path: must return HTTP 200 with intact "café" SSE events (no upstream_error).
    let sse_frame1 = Bytes::from_static(
        b"data: {\"id\":\"chatcmpl-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"caf\xc3",
    );
    let sse_frame2 = Bytes::from_static(b"\xa9\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n");
    let expected_sse = [sse_frame1.as_ref(), sse_frame2.as_ref()].concat();
    fake.set(FakeBehavior::Stream {
        chunks: vec![sse_frame1, sse_frame2],
        delay: Duration::from_millis(10),
        hold: false,
        fail: false,
    });
    let response = client
        .request(chat_request(frontend.address, request_body(true)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), expected_sse.as_slice());
    let text = std::str::from_utf8(&body).unwrap();
    assert!(text.contains("café"), "missing café in SSE body: {text}");
    assert!(
        !text.contains("upstream_error"),
        "unexpected upstream_error in SSE body: {text}"
    );
    wait_clean(&frontend.runtime).await;
}

#[test]
fn decode_utf8_frame_handles_multibyte_splits_and_rejects_invalid_bytes() {
    let mut pending = Vec::new();
    // 4-byte emoji "😀" = [0xF0, 0x9F, 0x98, 0x80] split 1 byte per frame.
    let mut out = String::new();
    for &byte in "hi😀!".as_bytes() {
        if let Some(chunk) = http_worker::decode_utf8_frame(&mut pending, &[byte]).unwrap() {
            out.push_str(&chunk);
        }
    }
    assert!(pending.is_empty());
    assert_eq!(out, "hi😀!");

    // Invalid continuation byte must still fail.
    let mut bad_pending = Vec::new();
    assert_eq!(
        http_worker::decode_utf8_frame(&mut bad_pending, &[0xC3]).unwrap(),
        None
    );
    assert!(http_worker::decode_utf8_frame(&mut bad_pending, &[0x28]).is_err());
}

#[tokio::test]
async fn omitted_max_tokens_reserves_and_forwards_native_default_cap() {
    use sm80_runtime::serve::ServeConfig;

    let native_default = ServeConfig::default().default_max_tokens as u64;
    assert_eq!(Config::default().default_max_tokens, native_default);
    assert_eq!(native_default, 256);

    let req_body = Bytes::from(
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}"#,
    );
    let prompt_est = (req_body.len() / 3) as u64;
    let prepared = prepare_chat(req_body.clone(), Config::default().default_max_tokens).unwrap();
    assert_eq!(prepared.reserved_tokens, native_default + prompt_est);
    let forwarded_json: serde_json::Value = serde_json::from_slice(&prepared.body).unwrap();
    assert_eq!(forwarded_json["max_tokens"], native_default);

    // End-to-end: a token budget of 142 (which previously admitted 14 + 128 while upstream
    // generated 256) now rejects an omitted-cap request, while a budget covering 256 + prompt_est
    // admits it and forwards max_tokens=256 to upstream.
    let fake = FakeUpstream::start(FakeBehavior::Json(Bytes::from_static(
        br#"{"id":"chatcmpl-default","choices":[{"message":{"content":"ok"}}]}"#,
    )));
    let tight_frontend = Frontend::start(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        upstream: Upstream::new(&format!("http://{}/v1", fake.address)).unwrap(),
        capacities: WorkerCapacities {
            max_requests: 1,
            tokens: 142,
            cache: 0,
        },
        ..Config::default()
    })
    .unwrap();
    let client = client();
    let rejected = client
        .request(chat_request(tight_frontend.address, req_body.clone()))
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    rejected.into_body().collect().await.unwrap();
    assert!(fake.requests.lock().unwrap().is_empty());

    // Custom --default-max-tokens is also enforced consistently on both reservation and upstream.
    let custom_frontend = Frontend::start(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        upstream: Upstream::new(&format!("http://{}/v1", fake.address)).unwrap(),
        capacities: WorkerCapacities {
            max_requests: 1,
            tokens: 64 + prompt_est,
            cache: 0,
        },
        default_max_tokens: 64,
        ..Config::default()
    })
    .unwrap();
    let ok = client
        .request(chat_request(custom_frontend.address, req_body))
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    ok.into_body().collect().await.unwrap();
    let seen = fake.requests.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let seen_json: serde_json::Value = serde_json::from_slice(&seen[0]).unwrap();
    assert_eq!(seen_json["max_tokens"], 64);
    wait_clean(&custom_frontend.runtime).await;
}

#[tokio::test]
async fn frontend_enforces_body_limit_n_choices_model_and_bend_nat_bounds() {
    // Bend policy rejects capacities above 2^24 - 1 at startup (Neon B15).
    let oversized_bend = Frontend::start(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        policy: PolicyKind::Bend,
        capacities: WorkerCapacities {
            max_requests: 1,
            tokens: BEND_NAT_MAX + 1,
            cache: 0,
        },
        ..Config::default()
    });
    assert!(oversized_bend.is_err());

    // `prepare_chat` multiplies `max_tokens` by `n` choices (Astra B26) and extracts `model`.
    let body = Bytes::from_static(
        br#"{"model":"custom-model","messages":[{"role":"user","content":"hi"}],"max_tokens":50,"n":3}"#,
    );
    let prepared = prepare_chat(body.clone(), 16).unwrap();
    assert_eq!(prepared.model.as_deref(), Some("custom-model"));
    assert_eq!(prepared.reserved_tokens, 150 + (body.len() / 3) as u64);

    // Oversized body returns 413 Payload Too Large (Neon B2).
    let fake = FakeUpstream::start(FakeBehavior::Json(Bytes::from_static(
        br#"{"id":"chatcmpl-big","choices":[{"message":{"content":"ok"}}]}"#,
    )));
    let frontend = frontend_with_capacity(&fake, 2);
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let big_body = Bytes::from(vec![b'a'; MAX_BODY_BYTES + 1]);
    let resp = client
        .request(chat_request(frontend.address, big_body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
}
