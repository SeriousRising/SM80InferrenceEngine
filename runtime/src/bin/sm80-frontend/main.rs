mod http_worker;

use std::collections::HashMap;
use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::task::{Context, Poll};
use std::thread;

use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Body, Frame};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request as HttpRequest, Response, StatusCode, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
#[cfg(test)]
use sm80_runtime::Usage;
use sm80_runtime::serve::ServeConfig;
use sm80_runtime::{
    BendPolicy, EventHeader, Generation, ModelFingerprint, Request, RequestId, Reservation,
    Runtime, SubmissionId, SubmitError, WorkerCapacities, WorkerEvent,
};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use http_worker::HttpClient;

type BoxError = Box<dyn Error + Send + Sync>;
type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;
type PendingRequests = Arc<Mutex<HashMap<RequestId, PendingRequest>>>;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const BEND_NAT_MAX: u64 = (1u64 << 24) - 1;

#[derive(Clone)]
struct PendingRequest {
    body: Bytes,
}

#[derive(Clone)]
struct Upstream {
    base: Arc<str>,
}

impl Upstream {
    fn new(base: &str) -> Result<Self, BoxError> {
        let uri: Uri = base.parse()?;
        if uri.scheme_str() != Some("http") || uri.authority().is_none() {
            return Err("upstream must be an http URL with an authority".into());
        }
        Ok(Self {
            base: Arc::from(base.trim_end_matches('/')),
        })
    }

    fn chat_uri(&self) -> Result<Uri, BoxError> {
        Ok(format!("{}/chat/completions", self.base).parse()?)
    }

    fn models_uri(&self) -> Result<Uri, BoxError> {
        Ok(format!("{}/models", self.base).parse()?)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum PolicyKind {
    #[default]
    Reference,
    Bend,
}

#[derive(Clone)]
struct Config {
    listen: SocketAddr,
    upstream: Upstream,
    model: ModelFingerprint,
    capacities: WorkerCapacities,
    default_max_tokens: u64,
    policy: PolicyKind,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".parse().unwrap(),
            upstream: Upstream::new("http://127.0.0.1:8000/v1").unwrap(),
            model: ModelFingerprint::from("qwen3.8-flash-next"),
            capacities: WorkerCapacities {
                max_requests: 4,
                tokens: 1_000_000,
                cache: 0,
            },
            default_max_tokens: ServeConfig::default().default_max_tokens as u64,
            policy: PolicyKind::Reference,
        }
    }
}

struct DriverGuard {
    stopped: Arc<AtomicBool>,
    wake: std_mpsc::Sender<()>,
}

impl Drop for DriverGuard {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Relaxed);
        let _ = self.wake.send(());
    }
}

struct Subscriber {
    header: EventHeader,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

#[derive(Clone)]
struct RuntimeHandle {
    runtime: Arc<Mutex<Runtime>>,
    subscribers: Arc<Mutex<HashMap<SubmissionId, Subscriber>>>,
    wake: std_mpsc::Sender<()>,
    #[cfg(test)]
    policy: PolicyKind,
}

impl RuntimeHandle {
    fn spawn(
        policy: PolicyKind,
        capacities: WorkerCapacities,
        model: ModelFingerprint,
    ) -> (Self, sm80_runtime::WorkerIo, DriverGuard) {
        let (runtime, io) = match policy {
            PolicyKind::Reference => Runtime::new(capacities, model),
            PolicyKind::Bend => Runtime::with_policy(capacities, model, BendPolicy::new()),
        };
        // shortcut: worker and dispatcher channels are unbounded, so overload can grow memory.
        let (wake_tx, wake_rx) = std_mpsc::channel();
        let handle = Self {
            runtime: Arc::new(Mutex::new(runtime)),
            subscribers: Arc::new(Mutex::new(HashMap::new())),
            wake: wake_tx.clone(),
            #[cfg(test)]
            policy,
        };
        let stopped = Arc::new(AtomicBool::new(false));
        let dispatcher = handle.clone();
        let dispatcher_stop = Arc::clone(&stopped);
        thread::spawn(move || {
            while !dispatcher_stop.load(Ordering::Relaxed) {
                if wake_rx.recv().is_err() || dispatcher_stop.load(Ordering::Relaxed) {
                    break;
                }
                let (events, worker_alive) = {
                    let mut runtime = dispatcher.runtime.lock().expect("runtime mutex poisoned");
                    let events = runtime.poll();
                    (events, runtime.worker_alive())
                };
                for event in events {
                    let id = event.header().submission_id;
                    let terminal = event.is_terminal();
                    let mut subscribers = dispatcher
                        .subscribers
                        .lock()
                        .expect("subscriber mutex poisoned");
                    if let Some(subscriber) = subscribers.get(&id) {
                        let _ = subscriber.tx.send(event);
                    }
                    if terminal {
                        subscribers.remove(&id);
                    }
                }
                if !worker_alive {
                    let orphaned: Vec<_> = dispatcher
                        .subscribers
                        .lock()
                        .expect("subscriber mutex poisoned")
                        .drain()
                        .collect();
                    for (_, subscriber) in orphaned {
                        let _ = subscriber.tx.send(WorkerEvent::Failed {
                            header: subscriber.header,
                            error: "upstream worker disconnected".to_owned(),
                        });
                    }
                }
            }
        });
        (
            handle,
            io,
            DriverGuard {
                stopped,
                wake: wake_tx,
            },
        )
    }

    fn notifier(&self) -> std_mpsc::Sender<()> {
        self.wake.clone()
    }

    fn wake(&self) {
        let _ = self.wake.send(());
    }

    fn submit(
        &self,
        request: Request,
    ) -> Result<(SubmissionId, mpsc::UnboundedReceiver<WorkerEvent>), SubmitError> {
        let request_id = request.id;
        let generation = request.generation;
        let mut runtime = self.runtime.lock().expect("runtime mutex poisoned");
        let submission = match runtime.submit(request) {
            Ok(submission) => submission,
            Err(error) => {
                let died = !runtime.worker_alive();
                drop(runtime);
                if died {
                    self.wake();
                }
                return Err(error);
            }
        };
        let header = EventHeader {
            submission_id: submission,
            request_id,
            generation,
        };
        let (tx, rx) = mpsc::unbounded_channel();
        self.subscribers
            .lock()
            .expect("subscriber mutex poisoned")
            .insert(submission, Subscriber { header, tx });
        drop(runtime);
        self.wake();
        Ok((submission, rx))
    }

    fn cancel(&self, submission: SubmissionId) {
        self.subscribers
            .lock()
            .expect("subscriber mutex poisoned")
            .remove(&submission);
        self.runtime
            .lock()
            .expect("runtime mutex poisoned")
            .cancel(submission);
        self.wake();
    }

    #[cfg(test)]
    fn usage(&self) -> Usage {
        self.runtime.lock().expect("runtime mutex poisoned").usage()
    }

    fn worker_alive(&self) -> bool {
        self.runtime
            .lock()
            .expect("runtime mutex poisoned")
            .worker_alive()
    }
}

struct RequestLease {
    runtime: RuntimeHandle,
    submission: Option<SubmissionId>,
}

impl RequestLease {
    fn new(runtime: RuntimeHandle, submission: SubmissionId) -> Self {
        Self {
            runtime,
            submission: Some(submission),
        }
    }

    fn finish(&mut self) {
        self.submission = None;
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        if let Some(submission) = self.submission.take() {
            self.runtime.cancel(submission);
        }
    }
}

struct ChannelBody {
    events: mpsc::UnboundedReceiver<WorkerEvent>,
    lease: RequestLease,
    done: bool,
}

impl Body for ChannelBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.events.poll_recv(cx) {
            Poll::Ready(Some(WorkerEvent::Token { text, .. })) => {
                Poll::Ready(Some(Ok(Frame::data(Bytes::from(text)))))
            }
            Poll::Ready(Some(WorkerEvent::Completed(_))) => {
                self.done = true;
                self.lease.finish();
                Poll::Ready(None)
            }
            Poll::Ready(Some(WorkerEvent::Failed { error, .. })) => {
                self.done = true;
                self.lease.finish();
                let event = serde_json::json!({
                    "error": {"message": error, "type": "upstream_error"}
                });
                Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!(
                    "data: {event}\n\n"
                ))))))
            }
            // Only reachable if an upstream error somehow follows Started
            // (headers already sent); surface its body as the SSE error.
            Poll::Ready(Some(WorkerEvent::UpstreamError { body, .. })) => {
                self.done = true;
                self.lease.finish();
                let event = serde_json::json!({
                    "error": {"message": body, "type": "upstream_error"}
                });
                Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!(
                    "data: {event}\n\n"
                ))))))
            }
            Poll::Ready(Some(WorkerEvent::Started(_)))
            | Poll::Ready(Some(WorkerEvent::CancellationAcknowledged(_))) => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            Poll::Ready(None) => {
                self.done = true;
                self.lease.finish();
                let event = serde_json::json!({
                    "error": {
                        "message": "upstream stream ended unexpectedly before completion",
                        "type": "upstream_error"
                    }
                });
                Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!(
                    "data: {event}\n\n"
                ))))))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[derive(Clone)]
struct AppState {
    runtime: RuntimeHandle,
    model: ModelFingerprint,
    policy: PolicyKind,
    pending: PendingRequests,
    upstream: Arc<Upstream>,
    client: HttpClient,
    default_max_tokens: u64,
    next_request: Arc<AtomicU64>,
}

struct Frontend {
    address: SocketAddr,
    #[cfg(test)]
    runtime: RuntimeHandle,
    server: JoinHandle<()>,
    _driver: DriverGuard,
}

impl Frontend {
    fn start(config: Config) -> Result<Self, BoxError> {
        if config.policy == PolicyKind::Bend {
            BendPolicy::validate_capacities(config.capacities)?;
        }
        let listener = std::net::TcpListener::bind(config.listen)?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let listener = TcpListener::from_std(listener)?;
        let (runtime, io, driver) =
            RuntimeHandle::spawn(config.policy, config.capacities, config.model.clone());
        let pending = PendingRequests::default();
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        let client = Client::builder(TokioExecutor::new()).build(connector);
        http_worker::spawn(
            io,
            Arc::clone(&pending),
            Arc::new(config.upstream.clone()),
            client.clone(),
            tokio::runtime::Handle::current(),
            runtime.notifier(),
        );
        let state = AppState {
            runtime: runtime.clone(),
            model: config.model,
            policy: config.policy,
            pending,
            upstream: Arc::new(config.upstream),
            client,
            default_max_tokens: config.default_max_tokens,
            next_request: Arc::new(AtomicU64::new(1)),
        };
        let server = tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        eprintln!("frontend accept error: {error}");
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let state = state.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |request| route(request, state.clone()));
                    if let Err(error) = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await
                        && !error.is_incomplete_message()
                    {
                        eprintln!("frontend connection error: {error}");
                    }
                });
            }
        });
        Ok(Self {
            address,
            #[cfg(test)]
            runtime,
            server,
            _driver: driver,
        })
    }
}

impl Drop for Frontend {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn route(
    request: HttpRequest<hyper::body::Incoming>,
    state: AppState,
) -> Result<Response<ResponseBody>, Infallible> {
    let response = match (request.method(), request.uri().path()) {
        (&Method::POST, "/v1/chat/completions") => chat(request, state).await,
        (&Method::GET, "/v1/models") => models(state).await,
        (&Method::GET, "/health") => health(&state),
        _ => json_response(
            StatusCode::NOT_FOUND,
            Bytes::from_static(br#"{"error":"not found"}"#),
        ),
    };
    Ok(response)
}

fn health(state: &AppState) -> Response<ResponseBody> {
    let (http_status, status) = if state.runtime.worker_alive() {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "worker_unavailable")
    };
    json_response(
        http_status,
        Bytes::from(format!(r#"{{"status":"{status}"}}"#)),
    )
}

async fn models(state: AppState) -> Response<ResponseBody> {
    let request = HttpRequest::get(match state.upstream.models_uri() {
        Ok(uri) => uri,
        Err(error) => return bad_gateway(error),
    })
    .body(Full::new(Bytes::new()))
    .unwrap();
    match state.client.request(request).await {
        Ok(response) => {
            response.map(|body| body.map_err(|error| Box::new(error) as BoxError).boxed())
        }
        Err(error) => bad_gateway(error),
    }
}

async fn chat(
    request: HttpRequest<hyper::body::Incoming>,
    state: AppState,
) -> Response<ResponseBody> {
    let too_large = request
        .headers()
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
        .is_some_and(|len| len > MAX_BODY_BYTES);
    if too_large {
        return payload_too_large(format!("request body exceeds {MAX_BODY_BYTES} bytes"));
    }
    let body = match Limited::new(request.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(body) => body.to_bytes(),
        Err(error) => {
            if error.is::<http_body_util::LengthLimitError>() {
                return payload_too_large(format!("request body exceeds {MAX_BODY_BYTES} bytes"));
            }
            return bad_request(format!("could not read request body: {error}"));
        }
    };
    let prepared = match prepare_chat(body, state.default_max_tokens) {
        Ok(prepared) => prepared,
        Err(error) => return bad_request(error),
    };
    if state.policy == PolicyKind::Bend && prepared.reserved_tokens > BEND_NAT_MAX {
        return bad_request(format!(
            "reserved token budget {} exceeds Bend policy Nat limit {BEND_NAT_MAX}",
            prepared.reserved_tokens
        ));
    }
    let request_id = RequestId(state.next_request.fetch_add(1, Ordering::Relaxed));
    state
        .pending
        .lock()
        .expect("pending request mutex poisoned")
        .insert(
            request_id,
            PendingRequest {
                body: prepared.body,
            },
        );
    let model = prepared
        .model
        .map(|name| ModelFingerprint::from(name.as_str()))
        .unwrap_or_else(|| state.model.clone());
    let request = Request {
        id: request_id,
        generation: Generation(1),
        model,
        reservation: Reservation {
            tokens: prepared.reserved_tokens,
            cache: 0,
        },
    };
    let (submission, events) = match state.runtime.submit(request) {
        Ok(submitted) => submitted,
        Err(error) => {
            state
                .pending
                .lock()
                .expect("pending request mutex poisoned")
                .remove(&request_id);
            return submit_error(error);
        }
    };
    deliver_chat(
        submission,
        events,
        prepared.streaming,
        state.runtime.clone(),
    )
    .await
}

struct PreparedChat {
    body: Bytes,
    streaming: bool,
    reserved_tokens: u64,
    model: Option<String>,
}

fn prepare_chat(body: Bytes, default_max_tokens: u64) -> Result<PreparedChat, String> {
    let mut json: serde_json::Value =
        serde_json::from_slice(&body).map_err(|error| format!("invalid JSON: {error}"))?;
    let object = json
        .as_object_mut()
        .ok_or_else(|| "request body must be a JSON object".to_owned())?;
    let model = match object.get("model") {
        Some(value) if !value.is_null() => Some(
            value
                .as_str()
                .ok_or_else(|| "model must be a string".to_owned())?
                .to_owned(),
        ),
        _ => None,
    };
    let streaming = match object.get("stream") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "stream must be a boolean".to_owned())?,
        None => false,
    };
    let choices = match object.get("n") {
        Some(value) if !value.is_null() => value
            .as_u64()
            .filter(|&n| n >= 1)
            .ok_or_else(|| "n must be a positive integer".to_owned())?,
        _ => 1,
    };
    // max_completion_tokens wins over the deprecated max_tokens, as at
    // the upstream (OpenAI); the reservation must size what will run.
    let (max_tokens, explicit_cap) = match (
        object.get("max_completion_tokens"),
        object.get("max_tokens"),
    ) {
        (Some(value), _) if !value.is_null() => (
            value
                .as_u64()
                .ok_or_else(|| "max_completion_tokens must be a nonnegative integer".to_owned())?,
            true,
        ),
        (_, Some(value)) if !value.is_null() => (
            value
                .as_u64()
                .ok_or_else(|| "max_tokens must be a nonnegative integer".to_owned())?,
            true,
        ),
        _ => (default_max_tokens, false),
    };
    // shortcut: reserve requested output tokens * n choices plus a three-bytes-per-token prompt estimate.
    let completion_tokens = max_tokens
        .checked_mul(choices)
        .ok_or_else(|| "token reservation overflow".to_owned())?;
    let reserved_tokens = completion_tokens
        .checked_add((body.len() / 3) as u64)
        .ok_or_else(|| "token reservation overflow".to_owned())?;
    let forwarded_body = if explicit_cap {
        body
    } else {
        // Forward the resolved output cap so the upstream can never generate
        // more completion tokens than the frontend reserved.
        object.insert("max_tokens".to_owned(), serde_json::json!(max_tokens));
        Bytes::from(
            serde_json::to_vec(&json)
                .map_err(|error| format!("failed to serialize request body: {error}"))?,
        )
    };
    Ok(PreparedChat {
        body: forwarded_body,
        streaming,
        reserved_tokens,
        model,
    })
}

async fn deliver_chat(
    submission: SubmissionId,
    mut events: mpsc::UnboundedReceiver<WorkerEvent>,
    streaming: bool,
    runtime: RuntimeHandle,
) -> Response<ResponseBody> {
    let mut lease = RequestLease::new(runtime, submission);
    match events.recv().await {
        Some(WorkerEvent::Started(_)) => {}
        Some(WorkerEvent::UpstreamError {
            status,
            body,
            retry_after,
            ..
        }) => {
            lease.finish();
            return upstream_error(status, body, retry_after);
        }
        Some(WorkerEvent::Failed { error, .. }) => {
            lease.finish();
            return bad_gateway(error);
        }
        _ => {
            return bad_gateway("worker ended before starting the upstream request");
        }
    }

    if streaming {
        let body = ChannelBody {
            events,
            lease,
            done: false,
        };
        return Response::builder()
            .status(StatusCode::OK)
            .header(hyper::header::CONTENT_TYPE, "text/event-stream")
            .header(hyper::header::CACHE_CONTROL, "no-cache")
            .body(body.boxed())
            .unwrap();
    }

    let mut body = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            WorkerEvent::Token { text, .. } => body.extend_from_slice(text.as_bytes()),
            WorkerEvent::Completed(_) => {
                lease.finish();
                return json_response(StatusCode::OK, Bytes::from(body));
            }
            WorkerEvent::Failed { error, .. } => {
                lease.finish();
                return bad_gateway(error);
            }
            WorkerEvent::UpstreamError {
                status,
                body,
                retry_after,
                ..
            } => {
                lease.finish();
                return upstream_error(status, body, retry_after);
            }
            _ => {}
        }
    }
    bad_gateway("upstream response ended without a completion event")
}

fn submit_error(error: SubmitError) -> Response<ResponseBody> {
    let status = match error {
        SubmitError::AdmissionRejected => StatusCode::TOO_MANY_REQUESTS,
        SubmitError::WorkerUnavailable => StatusCode::SERVICE_UNAVAILABLE,
        SubmitError::DuplicateRequest | SubmitError::ModelMismatch => StatusCode::BAD_REQUEST,
    };
    let mut response = json_response(status, Bytes::from(format!(r#"{{"error":"{error:?}"}}"#)));
    if error == SubmitError::AdmissionRejected {
        response
            .headers_mut()
            .insert(hyper::header::RETRY_AFTER, "1".parse().unwrap());
    }
    response
}

fn bad_request(error: impl std::fmt::Display) -> Response<ResponseBody> {
    json_response(
        StatusCode::BAD_REQUEST,
        Bytes::from(serde_json::json!({"error": error.to_string()}).to_string()),
    )
}

fn payload_too_large(error: impl std::fmt::Display) -> Response<ResponseBody> {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        Bytes::from(serde_json::json!({"error": error.to_string()}).to_string()),
    )
}

/// Passes an upstream 4xx through unchanged: same status and body, plus
/// its `Retry-After` when it sent one (a 429 shed).
fn upstream_error(
    status: u16,
    body: String,
    retry_after: Option<String>,
) -> Response<ResponseBody> {
    let mut response = json_response(
        StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
        Bytes::from(body),
    );
    if let Some(retry_after) = retry_after
        && let Ok(value) = retry_after.parse()
    {
        response
            .headers_mut()
            .insert(hyper::header::RETRY_AFTER, value);
    }
    response
}

fn bad_gateway(error: impl std::fmt::Display) -> Response<ResponseBody> {
    json_response(
        StatusCode::BAD_GATEWAY,
        Bytes::from(serde_json::json!({"error": error.to_string()}).to_string()),
    )
}

fn json_response(status: StatusCode, body: Bytes) -> Response<ResponseBody> {
    Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(full_body(body))
        .unwrap()
}

fn full_body(body: Bytes) -> ResponseBody {
    Full::new(body)
        .map_err(|never: Infallible| match never {})
        .boxed()
}

fn parse_args() -> Result<Config, BoxError> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from(args: impl IntoIterator<Item = String>) -> Result<Config, BoxError> {
    let mut config = Config::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {arg}"))?;
        match arg.as_str() {
            "--listen" => config.listen = value.parse()?,
            "--upstream" => config.upstream = Upstream::new(&value)?,
            "--model" => config.model = ModelFingerprint::from(value.as_str()),
            "--max-requests" => config.capacities.max_requests = value.parse()?,
            "--token-budget" => config.capacities.tokens = value.parse()?,
            "--cache-budget" => config.capacities.cache = value.parse()?,
            "--default-max-tokens" => config.default_max_tokens = value.parse()?,
            "--policy" => {
                config.policy = match value.as_str() {
                    "reference" => PolicyKind::Reference,
                    "bend" => PolicyKind::Bend,
                    _ => return Err(format!("unknown policy: {value}").into()),
                };
            }
            _ => return Err(format!("unknown flag: {arg}").into()),
        }
    }
    Ok(config)
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
    let config = parse_args()?;
    let frontend = Frontend::start(config)?;
    println!("sm80-frontend listening on http://{}", frontend.address);
    let _frontend = frontend;
    std::future::pending::<()>().await;
    Ok(())
}

#[cfg(test)]
mod tests;
