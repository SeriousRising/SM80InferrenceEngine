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
