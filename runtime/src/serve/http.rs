//! HTTP front door for sm80-serve: a tokio/hyper server whose chat
//! requests are handed to one dedicated worker thread that owns the
//! engine and tokenizer. The engine is single-sequence, so requests run
//! one at a time; up to `max_queued` more wait, the rest get 429 with
//! `Retry-After: 1` (the same contract `sm80-frontend` admission uses).

use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request as HttpRequest, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::engine::{Engine, GenerateOutcome};
use super::openai::{
    ApiError, ChatRequest, PrefixDetokenizer, chunk_json, completion_json, models_json,
    parse_chat_request, sse_done, sse_event, usage_chunk_json,
};
use super::tokenizer::Tokenizer;

type BoxError = Box<dyn Error + Send + Sync>;
type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;

const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub model: String,
    pub default_max_tokens: usize,
    pub allow_nongreedy_as_greedy: bool,
    /// Requests waiting behind the running one; beyond this, 429.
    pub max_queued: usize,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            model: "qwen3.8-flash-next".to_owned(),
            default_max_tokens: 256,
            allow_nongreedy_as_greedy: false,
            max_queued: 16,
        }
    }
}

/// Events from the worker thread to one HTTP request.
enum Event {
    Started {
        prompt_tokens: usize,
    },
    Delta(String),
    Finished {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        text: String,
    },
    Failed(ApiError),
    Aborted,
}

struct InFlight(Arc<AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Job {
    request: ChatRequest,
    events: mpsc::UnboundedSender<Event>,
    cancel: Arc<AtomicBool>,
    _inflight: InFlight,
}

/// Handle to the worker thread; submit through the HTTP server.
pub struct WorkerHandle {
    jobs: std_mpsc::Sender<Job>,
    inflight: Arc<AtomicUsize>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Relaxed)
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        // Closing the job channel ends the worker loop between requests.
        // The handle is the only sender owner via job_sender() clones held
        // by the server state; see Server::start.
        if let Some(thread) = self.thread.take() {
            // Do not join: the server state may still hold a sender clone,
            // and a long generation must not block test teardown. The
            // thread exits with the process / when all senders drop.
            drop(thread);
        }
    }
}

/// Spawns the single worker thread. `factory` runs **on that thread**
/// (the native engine is loaded there and never moves: its executors
/// are not `Send`), and its failure is reported before this returns, so
/// a bad checkpoint/tokenizer is a startup error, not a dead server.
pub fn spawn_worker<F>(eos_ids: Vec<i64>, factory: F) -> Result<WorkerHandle, String>
where
    F: FnOnce() -> Result<(Box<dyn Engine>, Box<dyn Tokenizer>), String> + Send + 'static,
{
    let (tx, rx) = std_mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();
    let inflight = Arc::new(AtomicUsize::new(0));
    let thread = std::thread::spawn(move || {
        let (mut engine, mut tokenizer) = match factory() {
            Ok(pair) => {
                let _ = ready_tx.send(Ok(()));
                pair
            }
            Err(error) => {
                let _ = ready_tx.send(Err(error));
                return;
            }
        };
        while let Ok(job) = rx.recv() {
            run_job(job, engine.as_mut(), tokenizer.as_mut(), &eos_ids);
        }
    });
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(WorkerHandle {
            jobs: tx,
            inflight,
            thread: Some(thread),
        }),
        Ok(Err(error)) => Err(error),
        Err(_) => Err("engine worker thread died during startup".to_owned()),
    }
}

fn run_job(job: Job, engine: &mut dyn Engine, tokenizer: &mut dyn Tokenizer, eos_ids: &[i64]) {
    let Job {
        request,
        events,
        cancel,
        _inflight,
    } = job;
    let send = |event: Event| events.send(event).is_ok();
    if cancel.load(Ordering::Relaxed) {
        let _ = send(Event::Aborted);
        return;
    }
    let prompt_ids =
        match tokenizer.encode_chat(&request.messages, request.chat_template_kwargs.as_ref()) {
            Ok(ids) => ids,
            Err(error) => {
                let _ = send(Event::Failed(ApiError::bad_request(format!(
                    "tokenization failed: {error}"
                ))));
                return;
            }
        };
    let prompt_tokens = prompt_ids.len();
    if let Err(error) = engine.validate(prompt_tokens, request.max_tokens) {
        let _ = send(Event::Failed(error));
        return;
    }
    if !send(Event::Started { prompt_tokens }) {
        return;
    }
    let mut ids: Vec<i32> = Vec::with_capacity(request.max_tokens);
    let mut detokenizer = PrefixDetokenizer::default();
    let mut completion_tokens = 0usize;
    let mut decode_error: Option<String> = None;
    let mut cancelled = false;
    let outcome = engine.generate(&prompt_ids, request.max_tokens, eos_ids, &mut |token| {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            return false;
        }
        ids.push(token);
        completion_tokens += 1;
        match tokenizer.decode(&ids) {
            Ok(decoded) => {
                let delta = detokenizer.push(&decoded, false);
                delta.is_empty() || events.send(Event::Delta(delta)).is_ok()
            }
            Err(error) => {
                decode_error = Some(error);
                false
            }
        }
    });
    match outcome {
        Ok(GenerateOutcome::Finished { stop }) => {
            let text = match tokenizer.decode(&ids) {
                Ok(text) => text,
                Err(error) => {
                    let _ = send(Event::Failed(ApiError::internal(format!(
                        "detokenization failed: {error}"
                    ))));
                    return;
                }
            };
            let tail = detokenizer.push(&text, true);
            if !tail.is_empty() && !send(Event::Delta(tail)) {
                return;
            }
            let _ = send(Event::Finished {
                finish_reason: if stop { "stop" } else { "length" },
                prompt_tokens,
                completion_tokens,
                text,
            });
        }
        Ok(GenerateOutcome::Aborted) => {
            if let Some(error) = decode_error {
                let _ = send(Event::Failed(ApiError::internal(format!(
                    "detokenization failed: {error}"
                ))));
            } else {
                let _ = cancelled;
                let _ = send(Event::Aborted);
            }
        }
        Err(error) => {
            let _ = send(Event::Failed(error));
        }
    }
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone)]
struct AppState {
    config: Arc<ServeConfig>,
    jobs: std_mpsc::Sender<Job>,
    inflight: Arc<AtomicUsize>,
    next_id: Arc<AtomicU64>,
}

pub struct Server {
    pub address: SocketAddr,
    task: JoinHandle<()>,
}

impl Server {
    /// Binds and serves on the current tokio runtime. `worker` is kept
    /// alive by the server's job sender; dropping the server stops
    /// accepting but a running generation finishes on its thread.
    pub fn start(
        listen: SocketAddr,
        config: ServeConfig,
        worker: &WorkerHandle,
    ) -> Result<Self, BoxError> {
        let listener = std::net::TcpListener::bind(listen)?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let listener = TcpListener::from_std(listener)?;
        let state = AppState {
            config: Arc::new(config),
            jobs: worker.jobs.clone(),
            inflight: Arc::clone(&worker.inflight),
            next_id: Arc::new(AtomicU64::new(1)),
        };
        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let state = state.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |request| route(request, state.clone()));
                    if let Err(error) = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await
                        && !error.is_incomplete_message()
                    {
                        eprintln!("sm80-serve connection error: {error}");
                    }
                });
            }
        });
        Ok(Self { address, task })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn route(
    request: HttpRequest<hyper::body::Incoming>,
    state: AppState,
) -> Result<Response<ResponseBody>, Infallible> {
    let response = match (request.method(), request.uri().path()) {
        (&Method::POST, "/v1/chat/completions") => chat(request, state).await,
        (&Method::GET, "/v1/models") => json_response(
            StatusCode::OK,
            models_json(&state.config.model, now_seconds()),
        ),
        (&Method::GET, "/health") => {
            let inflight = state.inflight.load(Ordering::Relaxed);
            json_response(
                StatusCode::OK,
                json!({"status": "ok", "busy": inflight > 0, "inflight": inflight}),
            )
        }
        _ => api_error_response(&ApiError::not_found("not found")),
    };
    Ok(response)
}

/// Cancels the job when the client body is dropped mid-generation.
struct CancelLease(Arc<AtomicBool>);

impl Drop for CancelLease {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

struct BodyInner {
    frames: mpsc::UnboundedReceiver<Bytes>,
    _lease: CancelLease,
}

impl Body for BodyInner {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.frames.poll_recv(cx) {
            Poll::Ready(Some(bytes)) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn chat(
    request: HttpRequest<hyper::body::Incoming>,
    state: AppState,
) -> Response<ResponseBody> {
    let body = match http_body_util::Limited::new(request.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(body) => body.to_bytes(),
        Err(error) => {
            return api_error_response(&ApiError::bad_request(format!(
                "could not read request body: {error}"
            )));
        }
    };
    let prepared = match parse_chat_request(
        &body,
        &state.config.model,
        state.config.default_max_tokens,
        state.config.allow_nongreedy_as_greedy,
    ) {
        Ok(prepared) => prepared,
        Err(error) => return api_error_response(&error),
    };
    let streaming = prepared.stream;
    let include_usage = prepared.include_usage;

    // One running slot plus max_queued waiting; frontend admission keeps
    // this from being the primary shedder under normal operation.
    let limit = 1 + state.config.max_queued;
    if state.inflight.fetch_add(1, Ordering::Relaxed) >= limit {
        state.inflight.fetch_sub(1, Ordering::Relaxed);
        let mut response = api_error_response(&ApiError::too_many_requests(
            "the native engine runs one request at a time and its queue is full",
        ));
        response
            .headers_mut()
            .insert(hyper::header::RETRY_AFTER, "1".parse().unwrap());
        return response;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let (events_tx, mut events_rx) = mpsc::unbounded_channel();
    let job = Job {
        request: prepared,
        events: events_tx,
        cancel: Arc::clone(&cancel),
        _inflight: InFlight(Arc::clone(&state.inflight)),
    };
    if state.jobs.send(job).is_err() {
        return api_error_response(&ApiError::internal("engine worker is not running"));
    }
    let lease = CancelLease(cancel);
    let id = format!("chatcmpl-{}", state.next_id.fetch_add(1, Ordering::Relaxed));
    let created = now_seconds();
    let model = state.config.model.clone();

    // Nothing is sent to the client until the worker has tokenized and
    // validated the request, so those failures stay HTTP errors.
    let prompt_tokens = match events_rx.recv().await {
        Some(Event::Started { prompt_tokens }) => prompt_tokens,
        Some(Event::Failed(error)) => {
            drop(lease);
            return api_error_response(&error);
        }
        _ => {
            drop(lease);
            return api_error_response(&ApiError::internal(
                "engine worker ended before starting the request",
            ));
        }
    };

    if !streaming {
        let mut lease = lease;
        loop {
            match events_rx.recv().await {
                Some(Event::Delta(_)) => {}
                Some(Event::Finished {
                    finish_reason,
                    completion_tokens,
                    text,
                    ..
                }) => {
                    // Dropping the lease after completion only trips a
                    // cancel flag nobody reads any more.
                    drop(std::mem::replace(
                        &mut lease,
                        CancelLease(Arc::new(AtomicBool::new(true))),
                    ));
                    return json_response(
                        StatusCode::OK,
                        completion_json(
                            &id,
                            created,
                            &model,
                            &text,
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                        ),
                    );
                }
                Some(Event::Failed(error)) => return api_error_response(&error),
                Some(Event::Aborted) | Some(Event::Started { .. }) | None => {
                    return api_error_response(&ApiError::internal(
                        "generation ended without a completion",
                    ));
                }
            }
        }
    }

    // Streaming: a relay task shapes worker events into SSE frames.
    let (frames_tx, frames_rx) = mpsc::unbounded_channel::<Bytes>();
    tokio::spawn(async move {
        let send = |text: String| frames_tx.send(Bytes::from(text)).is_ok();
        if !send(sse_event(&chunk_json(
            &id,
            created,
            &model,
            json!({"role": "assistant", "content": ""}),
            None,
        ))) {
            return;
        }
        loop {
            match events_rx.recv().await {
                Some(Event::Delta(text)) => {
                    if !send(sse_event(&chunk_json(
                        &id,
                        created,
                        &model,
                        json!({"content": text}),
                        None,
                    ))) {
                        return;
                    }
                }
                Some(Event::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    let _ = send(sse_event(&chunk_json(
                        &id,
                        created,
                        &model,
                        json!({}),
                        Some(finish_reason),
                    )));
                    if include_usage {
                        let _ = send(sse_event(&usage_chunk_json(
                            &id,
                            created,
                            &model,
                            prompt_tokens,
                            completion_tokens,
                        )));
                    }
                    let _ = send(sse_done().to_owned());
                    return;
                }
                Some(Event::Failed(error)) => {
                    let _ = send(sse_event(&error.body()));
                    return;
                }
                Some(Event::Aborted) | Some(Event::Started { .. }) | None => return,
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(hyper::header::CONTENT_TYPE, "text/event-stream")
        .header(hyper::header::CACHE_CONTROL, "no-cache")
        .body(
            BodyInner {
                frames: frames_rx,
                _lease: lease,
            }
            .boxed(),
        )
        .unwrap()
}

fn api_error_response(error: &ApiError) -> Response<ResponseBody> {
    json_response(
        StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        error.body(),
    )
}

fn json_response(status: StatusCode, value: serde_json::Value) -> Response<ResponseBody> {
    Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(
            Full::new(Bytes::from(value.to_string()))
                .map_err(|never: Infallible| match never {})
                .boxed(),
        )
        .unwrap()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use http_body_util::BodyExt;
    use hyper_util::client::legacy::Client;
    use hyper_util::client::legacy::connect::HttpConnector;
    use hyper_util::rt::TokioExecutor;

    use super::*;
    use crate::serve::engine::MockEngine;
    use crate::serve::tokenizer::{MOCK_EOS, MockTokenizer, mock_reply_ids};

    type HttpClient = Client<HttpConnector, Full<Bytes>>;

    fn client() -> HttpClient {
        Client::builder(TokioExecutor::new()).build(HttpConnector::new())
    }

    struct Harness {
        server: Server,
        _worker: WorkerHandle,
    }

    fn make_harness(engine: MockEngine, config: ServeConfig) -> Harness {
        make_harness_with(engine, MockTokenizer::default(), config)
    }

    fn make_harness_with(
        engine: MockEngine,
        tokenizer: MockTokenizer,
        config: ServeConfig,
    ) -> Harness {
        let worker = spawn_worker(vec![i64::from(MOCK_EOS)], move || {
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(tokenizer) as Box<dyn Tokenizer>,
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        Harness {
            server,
            _worker: worker,
        }
    }

    fn chat_body(extra: &str) -> Bytes {
        Bytes::from(format!(
            r#"{{"model":"qwen3.8-flash-next","messages":[{{"role":"user","content":"hi"}}],"temperature":0{extra}}}"#
        ))
    }

    async fn post(harness: &Harness, body: Bytes) -> Response<hyper::body::Incoming> {
        client()
            .request(
                HttpRequest::post(format!(
                    "http://{}/v1/chat/completions",
                    harness.server.address
                ))
                .header(hyper::header::CONTENT_TYPE, "application/json")
                .body(Full::new(body))
                .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn text(response: Response<hyper::body::Incoming>) -> String {
        String::from_utf8(
            response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap()
    }

    fn sse_payloads(body: &str) -> Vec<String> {
        body.split("\n\n")
            .filter(|event| !event.is_empty())
            .map(|event| event.strip_prefix("data: ").unwrap().to_owned())
            .collect()
    }

    #[tokio::test]
    async fn non_streaming_completion_with_usage() {
        let engine = MockEngine {
            reply: mock_reply_ids("hello"),
            ..MockEngine::default()
        };
        let harness = make_harness(engine, ServeConfig::default());
        let response = post(&harness, chat_body(r#","max_tokens":16"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(value["object"], "chat.completion");
        assert_eq!(value["choices"][0]["message"]["content"], "hello");
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        // Prompt: one marker token + "hi" bytes; completion: 5 bytes + EOS.
        assert_eq!(value["usage"]["prompt_tokens"], 3);
        assert_eq!(value["usage"]["completion_tokens"], 6);
        assert_eq!(value["usage"]["total_tokens"], 9);
    }

    #[tokio::test]
    async fn length_finish_when_capped_before_eos() {
        let engine = MockEngine {
            reply: mock_reply_ids("hello world"),
            ..MockEngine::default()
        };
        let harness = make_harness(engine, ServeConfig::default());
        let response = post(&harness, chat_body(r#","max_tokens":3"#)).await;
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "hel");
        assert_eq!(value["choices"][0]["finish_reason"], "length");
        assert_eq!(value["usage"]["completion_tokens"], 3);
    }

    #[tokio::test]
    async fn streaming_sse_chunks_usage_and_done() {
        let engine = MockEngine {
            reply: mock_reply_ids("café 😀"),
            ..MockEngine::default()
        };
        let harness = make_harness(engine, ServeConfig::default());
        let response = post(
            &harness,
            chat_body(r#","max_tokens":32,"stream":true,"stream_options":{"include_usage":true}"#),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let payloads = sse_payloads(&text(response).await);
        assert_eq!(payloads.last().unwrap(), "[DONE]");
        let chunks: Vec<serde_json::Value> = payloads[..payloads.len() - 1]
            .iter()
            .map(|p| serde_json::from_str(p).unwrap())
            .collect();
        // Role chunk first, then content, finish, and a usage chunk.
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let mut streamed = String::new();
        for chunk in &chunks {
            assert_eq!(chunk["object"], "chat.completion.chunk");
            if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
                streamed.push_str(content);
            }
        }
        assert_eq!(streamed, "café 😀", "split UTF-8 must reassemble exactly");
        let finish = chunks
            .iter()
            .find(|c| !c["choices"][0]["finish_reason"].is_null())
            .unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        let usage = chunks.last().unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 3);
        // "café 😀" is 10 bytes (10 tokens) + EOS.
        assert_eq!(usage["usage"]["completion_tokens"], 11);
        // Without include_usage no usage chunk appears (bench tolerates, OpenAI shape).
        let response = post(&harness, chat_body(r#","stream":true"#)).await;
        let body = text(response).await;
        assert!(!body.contains("\"usage\""), "{body}");
    }

    #[tokio::test]
    async fn error_statuses_are_http_errors_not_streams() {
        let harness = make_harness(MockEngine::default(), ServeConfig::default());
        for (body, status) in [
            (Bytes::from("nope"), StatusCode::BAD_REQUEST),
            (chat_body(r#","temperature":1.0"#), StatusCode::BAD_REQUEST),
            (
                chat_body(r#","max_tokens":99999,"stream":true"#),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let response = post(&harness, body).await;
            assert_eq!(response.status(), status);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert!(value["error"]["message"].is_string(), "{value}");
        }
        // Tokenizer failure maps to 400 before any stream starts.
        let harness2 = make_harness_with(
            MockEngine::default(),
            MockTokenizer {
                fail_encode: true,
                ..MockTokenizer::default()
            },
            ServeConfig::default(),
        );
        let response = post(&harness2, chat_body(r#","stream":true"#)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        text(response).await;
        // Engine failure after Started: non-streaming sees 500.
        let harness3 = make_harness(
            MockEngine {
                fail: true,
                ..MockEngine::default()
            },
            ServeConfig::default(),
        );
        let response = post(&harness3, chat_body("")).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        text(response).await;
    }

    #[tokio::test]
    async fn health_models_and_404() {
        let harness = make_harness(MockEngine::default(), ServeConfig::default());
        let client = client();
        let health = client
            .request(
                HttpRequest::get(format!("http://{}/health", harness.server.address))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(health).await).unwrap();
        assert_eq!(value["status"], "ok");
        let models = client
            .request(
                HttpRequest::get(format!("http://{}/v1/models", harness.server.address))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_str(&text(models).await).unwrap();
        assert_eq!(value["data"][0]["id"], "qwen3.8-flash-next");
        let missing = client
            .request(
                HttpRequest::get(format!("http://{}/v1/nope", harness.server.address))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        text(missing).await;
    }

    #[tokio::test]
    async fn concurrent_requests_queue_then_429_with_retry_after() {
        let engine = MockEngine {
            reply: mock_reply_ids("slow reply here"),
            token_delay: Duration::from_millis(25),
            ..MockEngine::default()
        };
        let harness = make_harness(
            engine,
            ServeConfig {
                max_queued: 0,
                ..ServeConfig::default()
            },
        );
        // Start one slow streaming request and hold its body open.
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        let mut first_body = first.into_body();
        let _first_frame = first_body.frame().await.unwrap().unwrap();
        // Queue is 0 deep: the next request is shed immediately.
        let rejected = post(&harness, chat_body("")).await;
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            rejected.headers().get(hyper::header::RETRY_AFTER).unwrap(),
            "1"
        );
        text(rejected).await;
        // Dropping the first body cancels its generation; service resumes.
        drop(first_body);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut ok = false;
        while tokio::time::Instant::now() < deadline {
            let response = post(&harness, chat_body("")).await;
            if response.status() == StatusCode::OK {
                text(response).await;
                ok = true;
                break;
            }
            text(response).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ok, "server did not recover after client disconnect");
    }
}
