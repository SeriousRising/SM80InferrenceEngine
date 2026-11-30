//! HTTP front door for sm80-serve: a tokio/hyper server whose chat
//! requests are handed to one dedicated worker thread that owns the
//! engine. By default the engine is
//! single-sequence and requests run one at a time; with
//! `--max-batch > 1` the batched worker (`spawn_worker_batched`)
//! decodes up to that many requests together and uses a separate prompt
//! encoder thread. Either way a dedicated
//! detokenization thread owns decode and SSE event delivery, so the
//! engine thread never waits on the tokenizer between rounds (Unit
//! MMM batched, Unit QQQ serial), and up to `max_queued` more wait
//! while the rest get 429 with `Retry-After: 1` (the same contract
//! `sm80-frontend` admission uses).

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request as HttpRequest, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::dp::{DpRouter, RouterState};
use super::engine::{
    BatchEvent, BatchedEngine, Engine, EngineContexts, GenerateOutcome, GroupMember,
};
use super::inkling2;
use super::openai::{
    ApiError, ChatRequest, SamplingPolicy, Usage, chunk_json, completion_json, models_json,
    parse_chat_request_with_format, sse_done, sse_event, tokenize_json, tool_call_json,
    usage_chunk_json, with_reasoning,
};
use super::thinking::{self, Part, ReplyFormat, ReplyStream};
use super::tokenizer::{MAX_BATCH_IDS, MAX_DECODE_ROWS, Tokenizer, TokenizerError, unmark};
use super::tool_calls::ToolCall;
use crate::executor::DEFAULT_MAX_CONTEXT;
use crate::executor::sample::Sampling;

type BoxError = Box<dyn Error + Send + Sync>;
type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;

const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// How long a start group may stay incomplete after its first member.
const GROUP_WAIT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub model: String,
    pub default_max_tokens: usize,
    /// Engine context cap; `max_tokens` above it is clamped to it at parse time.
    pub max_context: usize,
    pub allow_nongreedy_as_greedy: bool,
    /// `--temperature`, `--top-p`, `--top-k`: what a request that omits
    /// the field takes (batched path only). Greedy unless a flag is given.
    pub sampling: Sampling,
    /// `--model-card-sampling`: defaults by reply mode, in place of `sampling`.
    pub model_card_sampling: bool,
    /// Requests waiting behind the running one; beyond this, 429.
    pub max_queued: usize,
    /// Requests decoded together (Unit GGG). 1 keeps the original
    /// one-at-a-time worker; the admission limit is `max_batch +
    /// max_queued` either way.
    pub max_batch: usize,
    /// Whether a request that sends neither `enable_thinking` nor
    /// `reasoning_effort` thinks (`--thinking`).
    pub thinking: bool,
    /// Opt-in fast tokenizer/IPC path (`--fast-tokenizer-ipc`):
    /// tokenizer prefix+exact cache, pipelined prompt encoder, fast stream/non-stream
    /// detokenization, and `TCP_NODELAY`.
    pub fast_tokenizer_ipc: bool,
    /// Reply wire format (`Qwen` by default; `Inkling2` for Inkling-2 models).
    pub reply_format: ReplyFormat,
}

impl ServeConfig {
    /// How requests' sampling fields are treated (docs/sampling.md).
    pub fn sampling_policy(&self) -> SamplingPolicy {
        if self.allow_nongreedy_as_greedy {
            SamplingPolicy::Ignore
        } else if self.max_batch > 1 {
            if self.model_card_sampling {
                SamplingPolicy::MODEL_CARD
            } else {
                SamplingPolicy::flags(self.sampling)
            }
        } else {
            SamplingPolicy::GreedyOnly
        }
    }
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            model: "qwen3.8-flash-next".to_owned(),
            default_max_tokens: 256,
            max_context: DEFAULT_MAX_CONTEXT,
            allow_nongreedy_as_greedy: false,
            sampling: Sampling::GREEDY,
            model_card_sampling: false,
            max_queued: 16,
            max_batch: 1,
            thinking: false,
            fast_tokenizer_ipc: false,
            reply_format: ReplyFormat::Qwen,
        }
    }
}

/// Events from the worker thread to one HTTP request.
pub(super) enum Event {
    Started {
        prompt_tokens: usize,
    },
    Delta(String),
    /// Reasoning text of a thinking request, before its `</think>`.
    Reasoning(String),
    /// One finished `<tool_call>` block of a request that declared tools.
    ToolCall(ToolCall),
    /// `text` is the whole reply, or with thinking or tools its content
    /// outside `reasoning` and the returned `tool_calls`.
    Finished {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: Option<usize>,
        text: String,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    Failed(ApiError),
    Aborted,
    /// The whole reply to a `POST /tokenize` job.
    Tokenized(Vec<i64>),
}

pub(super) struct GroupLeaseCleanup {
    state: Arc<std::sync::Mutex<RouterState>>,
    group_id: String,
    pin_id: u64,
}

impl GroupLeaseCleanup {
    pub(super) fn new(
        state: Arc<std::sync::Mutex<RouterState>>,
        group_id: String,
        pin_id: u64,
    ) -> Self {
        Self {
            state,
            group_id,
            pin_id,
        }
    }
}

impl Drop for GroupLeaseCleanup {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.release_group_lease(&self.group_id, self.pin_id);
    }
}

pub(super) struct InFlight {
    replica: Arc<AtomicUsize>,
    pool: Option<Arc<AtomicUsize>>,
    _group: Option<GroupLeaseCleanup>,
}

impl InFlight {
    pub(super) fn single(replica: Arc<AtomicUsize>) -> Self {
        Self {
            replica,
            pool: None,
            _group: None,
        }
    }

    pub(super) fn pooled(
        replica: Arc<AtomicUsize>,
        pool: Arc<AtomicUsize>,
        group: Option<GroupLeaseCleanup>,
    ) -> Self {
        Self {
            replica,
            pool: Some(pool),
            _group: group,
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.replica.fetch_sub(1, Ordering::AcqRel);
        if let Some(pool) = &self.pool {
            pool.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

pub(super) struct Job {
    pub(super) request: ChatRequest,
    pub(super) events: mpsc::UnboundedSender<Event>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) _inflight: InFlight,
    /// `POST /tokenize` (batched worker only): reply with the prompt ids.
    pub(super) tokenize_only: bool,
    pub(super) reply_format: ReplyFormat,
}

/// One coalescing wake channel for job arrival, tokenizer replies and disconnects.
#[derive(Clone)]
pub(super) struct WakeOnDrop(std_mpsc::SyncSender<()>);

impl WakeOnDrop {
    fn signal(&self) {
        let _ = self.0.try_send(());
    }
}

impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        self.signal();
    }
}

pub(super) struct WakingSender<T> {
    // Fields drop in order: the scheduler must see disconnection when woken.
    pub(super) tx: mpsc::UnboundedSender<T>,
    pub(super) wake: Option<WakeOnDrop>,
}

impl<T> WakingSender<T> {
    pub(super) fn send(&self, item: T) -> Result<(), ()> {
        self.tx.send(item).map_err(|_| ())?;
        if let Some(wake) = &self.wake {
            wake.signal();
        }
        Ok(())
    }
}

/// Handle to the worker thread; submit through the HTTP server.
pub struct WorkerHandle {
    pub(super) jobs: Arc<WakingSender<Job>>,
    pub(super) inflight: Arc<AtomicUsize>,
    /// Set once the engine has failed fatally (executor error or worker
    /// panic). A mid-step executor error can leave a slot with an
    /// uncommitted step, so `reset()` is not trusted afterwards: the
    /// worker stops, `/health` reports 503, and the operator/supervisor
    /// restarts the process (docs/native-serve.md).
    pub(super) dead: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Relaxed)
    }

    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn test_channel() -> (Self, mpsc::UnboundedReceiver<Job>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            Self {
                jobs: Arc::new(WakingSender { tx, wake: None }),
                inflight: Arc::new(AtomicUsize::new(0)),
                dead: Arc::new(AtomicBool::new(false)),
                thread: None,
            },
            rx,
        )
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
/// The factory returns **two** tokenizers (Unit QQQ, as the batched
/// worker does since Unit MMM): one for prompt encoding, which stays
/// on the engine thread, and one moved to the detokenization thread,
/// which owns decode and event delivery so the engine thread never
/// waits on it between generation rounds. Each is its own helper
/// process.
pub fn spawn_worker<F>(eos_ids: Vec<i64>, factory: F) -> Result<WorkerHandle, String>
where
    F: FnOnce() -> Result<
            (
                Box<dyn Engine>,
                Box<dyn Tokenizer>,
                Box<dyn Tokenizer + Send>,
            ),
            String,
        > + Send
        + 'static,
{
    spawn_worker_with_contexts(eos_ids, move |_| factory())
}

pub fn spawn_worker_with_contexts<F>(eos_ids: Vec<i64>, factory: F) -> Result<WorkerHandle, String>
where
    F: for<'ctx> FnOnce(
            &'ctx mut EngineContexts,
        ) -> Result<
            (
                Box<dyn Engine + 'ctx>,
                Box<dyn Tokenizer>,
                Box<dyn Tokenizer + Send>,
            ),
            String,
        > + Send
        + 'static,
{
    let (tx, mut rx) = mpsc::unbounded_channel::<Job>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();
    let inflight = Arc::new(AtomicUsize::new(0));
    let dead = Arc::new(AtomicBool::new(false));
    let thread = {
        let dead = Arc::clone(&dead);
        std::thread::spawn(move || {
            let mut contexts = EngineContexts::default();
            let (mut engine, mut tokenizer, detok_tokenizer) = match factory(&mut contexts) {
                Ok(triple) => {
                    let _ = ready_tx.send(Ok(()));
                    triple
                }
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                    return;
                }
            };
            let (detok_tx, mut notice_rx, detok_thread) = spawn_detok_thread(detok_tokenizer, None);
            let mut next_id: u64 = 1;
            let mut fatal = false;
            while let Some(job) = rx.blocking_recv() {
                let id = next_id;
                next_id += 1;
                // A panic (e.g. capacity overflow) or a fatal engine
                // error stops the worker instead of wedging it: health
                // goes 503 and later requests get 503, never a process
                // that looks alive but can only 500.
                let job_fatal = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_job(
                        job,
                        id,
                        engine.as_mut(),
                        tokenizer.as_mut(),
                        &eos_ids,
                        &detok_tx,
                        &mut notice_rx,
                    )
                })) {
                    Ok(fatal) => fatal,
                    Err(_) => {
                        eprintln!("sm80-serve: engine worker panicked; marking engine dead");
                        true
                    }
                };
                if job_fatal {
                    fatal = true;
                    break;
                }
            }
            if fatal {
                dead.store(true, Ordering::Relaxed);
            }
            // Free queued requests now (they get their 500) instead of after
            // the detok drain below, as the batched worker does.
            drop(rx);
            // Closing the message channel drains and ends the detok
            // thread (queued finishes/failures still deliver); the
            // join waits out that drain, exactly as in the batched
            // worker (see `spawn_worker_batched` for the bound).
            drop(detok_tx);
            if detok_thread.join().is_err() {
                eprintln!("sm80-serve: detokenization thread panicked; marking engine dead");
                dead.store(true, Ordering::Relaxed);
            }
        })
    };
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(WorkerHandle {
            jobs: Arc::new(WakingSender { tx, wake: None }),
            inflight,
            dead,
            thread: Some(thread),
        }),
        Ok(Err(error)) => Err(error),
        Err(_) => Err("engine worker thread died during startup".to_owned()),
    }
}

/// Helper input errors stay 400; timeouts are 500 and an unrecoverable
/// helper is 503 (never a 400 the client could "fix" by resending).
fn tokenizer_api_error(what: &str, error: TokenizerError) -> ApiError {
    match error {
        TokenizerError::Helper(message) => {
            ApiError::bad_request(format!("{what} failed: {message}"))
        }
        TokenizerError::Timeout(message) => ApiError::internal(format!("{what} failed: {message}")),
        TokenizerError::Unavailable(message) => {
            ApiError::unavailable(format!("{what} failed: {message}"))
        }
    }
}

/// Incremental detokenization over a sliding token window. A segment is
/// committed only after its decode verifies as an exact prefix of the
/// window decode. The committed head is tracked by its byte length.
/// `finish` does one authoritative whole-prefix decode.
struct WindowDetokenizer {
    head_bytes: usize,
    start: usize,
    emitted_len: usize,
    decode_time: Duration,
    decode_calls: usize,
}

const DETOK_WINDOW_KEEP: usize = 16;
const DETOK_WINDOW_MAX: usize = 32;

impl WindowDetokenizer {
    fn new() -> Self {
        Self {
            head_bytes: 0,
            start: 0,
            emitted_len: 0,
            decode_time: Duration::ZERO,
            decode_calls: 0,
        }
    }

    fn decode_timed(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        ids: &[i32],
    ) -> Result<String, TokenizerError> {
        let started = Instant::now();
        let result = tokenizer.decode(ids);
        self.decode_time += started.elapsed();
        self.decode_calls += 1;
        result
    }

    fn push_batch(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        ids: &[i32],
    ) -> Result<String, TokenizerError> {
        let window = self.decode_timed(tokenizer, &ids[self.start..])?;
        self.push_decoded(tokenizer, ids, &window)
    }

    fn push_decoded(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        ids: &[i32],
        window: &str,
    ) -> Result<String, TokenizerError> {
        let offset = self.head_bytes;
        if ids.len() - self.start > DETOK_WINDOW_MAX {
            let mut commit = ids.len() - self.start - DETOK_WINDOW_KEEP;
            // A split multi-byte character at the commit point makes the
            // segment decode end in U+FFFD and fail the prefix check;
            // backing off a few ids finds a clean boundary.
            for _ in 0..4 {
                if commit == 0 {
                    break;
                }
                let segment =
                    self.decode_timed(tokenizer, &ids[self.start..self.start + commit])?;
                // A segment ending in U+FFFD may be a split or invalid byte sequence whose
                // lossy decode does not concatenate (lossy(F0 9F 41) != lossy(F0)+lossy(9F 41)).
                // The prefix check assumes a ByteLevel decoder (Qwen2Tokenizer, no space clean-up).
                if segment.ends_with('\u{fffd}') {
                    commit -= 1;
                    continue;
                }
                if window.starts_with(&segment) {
                    self.head_bytes += segment.len();
                    self.start += commit;
                    break;
                }
                commit -= 1;
            }
        }
        Ok(self.emit_delta(window.trim_end_matches('\u{fffd}'), offset))
    }

    fn emit_delta(&mut self, ready: &str, offset: usize) -> String {
        let end = offset + ready.len();
        if end <= self.emitted_len {
            return String::new();
        }
        // The committed head before this decode ends at or before the cursor.
        // A rewrite can put the old cursor inside a character in the new decode.
        let from = ready.ceil_char_boundary(self.emitted_len - offset);
        self.emitted_len = end;
        ready[from..].to_owned()
    }

    /// Final whole-prefix decode; returns (full text, unstreamed tail).
    fn finish(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        ids: &[i32],
    ) -> Result<(String, String), TokenizerError> {
        let text = self.decode_timed(tokenizer, ids)?;
        let tail = self.emit_delta(&text, 0);
        Ok((text, tail))
    }

    /// Final decode for streaming requests: only decodes the active tail window
    /// `ids[self.start..]` (`<= 32` tokens) to flush any trailing bytes that
    /// `push_batch` held back behind `U+FFFD`, without re-decoding the whole reply.
    fn finish_stream(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        ids: &[i32],
    ) -> Result<String, TokenizerError> {
        let window = self.decode_timed(tokenizer, &ids[self.start..])?;
        Ok(self.emit_delta(&window, self.head_bytes))
    }
}

/// The completion cap to run with: `max_tokens`, or the largest smaller
/// cap `validate` accepts when the prompt leaves less room than that. A
/// prompt with no room for one token gets `validate`'s 400
/// (`context_length_exceeded`). `validate` only
/// gets stricter as the cap grows, so a search finds the room without
/// this layer repeating each engine's draft reserve.
fn fit_max_tokens(
    max_tokens: usize,
    validate: impl Fn(usize) -> Result<(), ApiError>,
) -> Result<usize, ApiError> {
    if validate(max_tokens).is_ok() {
        return Ok(max_tokens);
    }
    validate(1)?;
    let (mut fits, mut over) = (1, max_tokens);
    while over - fits > 1 {
        let middle = fits + (over - fits) / 2;
        if validate(middle).is_ok() {
            fits = middle;
        } else {
            over = middle;
        }
    }
    Ok(fits)
}

/// A request's prompt ids and the completion cap it runs with.
fn encode_and_fit(
    tokenizer: &mut dyn Tokenizer,
    request: &ChatRequest,
    validate: impl Fn(usize, usize) -> Result<(), ApiError>,
) -> Result<(Vec<i64>, usize), ApiError> {
    let ids = tokenizer
        .encode_chat(
            &request.messages,
            &request.tools,
            request.chat_template_kwargs.as_ref(),
        )
        .map_err(|error| tokenizer_api_error("tokenization", error))?;
    let max_tokens = fit_max_tokens(request.max_tokens, |cap| validate(ids.len(), cap))?;
    Ok((ids, max_tokens))
}

/// Why the serial emit callback aborted a generation (Unit QQQ). The
/// callback no longer detokenizes; it forwards each committed batch to
/// the detokenization thread and aborts on the HTTP disconnect flag,
/// on a detok notice for this request (its decode failed or its text
/// could no longer be delivered — the detok thread already sent the
/// terminal event), or when the detok thread itself is gone.
enum SerialAbort {
    Cancel,
    DetokNotice,
    DetokGone,
}

/// Runs one serial job: admission (encode, validate, `Started`) stays
/// on the engine thread, then every committed batch is forwarded to
/// the detokenization thread (Unit QQQ) — one `Tokens` per engine
/// batch, the same grouping the old inline `push_batch` calls used —
/// and the engine thread steps again immediately. It never calls
/// `decode`. The engine reset is unchanged: it happens inside the
/// next `generate`, which may now start while this request's detok
/// work is still queued. Returns true when the engine must be marked
/// dead (executor error: state may hold an uncommitted step and
/// `reset()` cannot be trusted; or the detok thread is gone).
fn run_job(
    job: Job,
    id: u64,
    engine: &mut dyn Engine,
    tokenizer: &mut dyn Tokenizer,
    eos_ids: &[i64],
    detok: &std_mpsc::Sender<DetokMsg>,
    notices: &mut mpsc::UnboundedReceiver<DetokNotice>,
) -> bool {
    let Job {
        request,
        events,
        cancel,
        _inflight,
        reply_format,
        ..
    } = job;
    let send = |event: Event| events.send(event).is_ok();
    // Notices queued before this job belong to earlier requests whose
    // engine work already ended; the detok thread already delivered
    // their terminal events, so they free nothing here.
    while notices.try_recv().is_ok() {}
    if cancel.load(Ordering::Relaxed) {
        let _ = send(Event::Aborted);
        return false;
    }
    let started = Instant::now();
    let (prompt_ids, max_tokens) = match encode_and_fit(tokenizer, &request, |prompt, cap| {
        engine.validate(prompt, cap)
    }) {
        Ok(fitted) => fitted,
        Err(error) => {
            let _ = send(Event::Failed(error));
            return false;
        }
    };
    let prompt_tokens = prompt_ids.len();
    if !send(Event::Started { prompt_tokens }) {
        return false;
    }
    // Hand text delivery to the detokenization thread. This thread is
    // the channel's only sender of per-request messages and generates
    // only after admission, so Register always lands before this
    // request's first Tokens.
    let registered = detok.send(DetokMsg::Register {
        id,
        events: events.clone(),
        stream: request.stream,
        thinking: request.thinking,
        reply_format,
        tools: request.tools,
        prompt_tokens,
        cached_tokens: 0,
        started,
        inflight: _inflight,
    });
    if registered.is_err() {
        let _ = send(Event::Failed(ApiError::internal(
            "detokenization thread is not running",
        )));
        return true;
    }
    let mut abort: Option<SerialAbort> = None;
    let cancel_prefill = Arc::clone(&cancel);
    let outcome = engine.generate_with_cancel(
        &prompt_ids,
        max_tokens,
        eos_ids,
        &mut |batch| {
            // A notice for this request means its slot must free now;
            // notices for earlier ids are stale and ignored.
            while let Ok(notice) = notices.try_recv() {
                if notice.id == id {
                    abort = Some(SerialAbort::DetokNotice);
                }
            }
            if abort.is_some() {
                return false;
            }
            if cancel.load(Ordering::Relaxed) {
                abort = Some(SerialAbort::Cancel);
                return false;
            }
            match detok.send(DetokMsg::Tokens {
                id,
                tokens: batch.to_vec(),
            }) {
                Ok(()) => true,
                Err(_) => {
                    abort = Some(SerialAbort::DetokGone);
                    false
                }
            }
        },
        &mut || cancel_prefill.load(Ordering::Relaxed),
    );
    match outcome {
        Ok(GenerateOutcome::Finished { stop }) => {
            // The FIFO channel keeps Finish after this request's last
            // Tokens batch, so the detok thread's final decode sees
            // every id. If a decode failure already removed the detok
            // state, Finish is a no-op there and the client already
            // has its Failed event.
            if detok.send(DetokMsg::Finish { id, stop }).is_err() {
                let _ = send(Event::Failed(ApiError::internal(
                    "detokenization thread is not running",
                )));
                return true;
            }
            false
        }
        Ok(GenerateOutcome::Aborted) => match abort {
            // The detok thread normally already sent this request's
            // terminal event (decode Failed, or a dropped stream); Abort is
            // a no-op for a closed id and still terminates a misattributed one.
            Some(SerialAbort::DetokNotice) => {
                let _ = detok.send(DetokMsg::Abort { id });
                false
            }
            Some(SerialAbort::DetokGone) => {
                let _ = send(Event::Failed(ApiError::internal(
                    "detokenization thread is not running",
                )));
                true
            }
            // Client disconnect (or an engine abort with no recorded
            // cause): the detok state still needs its terminal.
            Some(SerialAbort::Cancel) | None => {
                let _ = detok.send(DetokMsg::Abort { id });
                false
            }
        },
        Err(error) => {
            // Fatal, delivered through the detok queue so this
            // request's already-queued deltas precede the failure,
            // exactly as the batched worker's `fail_all` does. If the
            // detok thread itself is gone, fail the request directly.
            if detok
                .send(DetokMsg::FailAll {
                    ids: vec![id],
                    error: error.clone(),
                })
                .is_err()
            {
                eprintln!("sm80-serve: engine failed mid-request ({error}); marking engine dead");
                let _ = send(Event::Failed(error));
            }
            true
        }
    }
}

/// Engine-side state of one admitted job in the batched worker. The
/// detokenization thread owns everything text-shaped (ids,
/// detokenizer, event sender, inflight lease); the engine thread only
/// needs the scheduler id and the disconnect flag, so a scheduler step
/// never waits on the tokenizer (Unit MMM).
struct ActiveJob {
    id: u64,
    cancel: Arc<AtomicBool>,
}

/// Messages from the engine thread to the detokenization thread. One
/// FIFO channel carries every request, so per-request order (Register,
/// then Tokens batches, then exactly one terminal) is the send order.
enum DetokMsg {
    /// Admission on the engine thread handed this request over.
    Register {
        id: u64,
        events: mpsc::UnboundedSender<Event>,
        /// Whether the client requested SSE streaming (`stream: true`).
        stream: bool,
        /// The reply starts with reasoning, up to `</think>`.
        thinking: bool,
        /// Wire format of generated replies (`Qwen` or `Inkling2`).
        reply_format: ReplyFormat,
        /// The request's declared tools; any make the answer go through
        /// the tool-call parser.
        tools: Vec<Value>,
        prompt_tokens: usize,
        /// Prompt tokens a retained prefix supplied (`--prefix-cache`).
        cached_tokens: usize,
        started: Instant,
        inflight: InFlight,
    },
    /// All of one scheduler step's tokens for this request, in order.
    Tokens { id: u64, tokens: Vec<i32> },
    /// Terminal: flush the final decode, send tail Delta then Finished.
    Finish { id: u64, stop: bool },
    /// Terminal: client disconnect swept by the engine thread.
    Abort { id: u64 },
    /// Terminal: this request alone failed; the engine lives on.
    Fail { id: u64, error: ApiError },
    /// Terminal for each listed id: fatal engine failure. Ids whose
    /// Finish is queued earlier in this channel complete normally,
    /// exactly as the synchronous loop flushed them before failing.
    FailAll { ids: Vec<u64>, error: ApiError },
}

/// What the detokenization thread reports back: a request whose slot
/// the engine thread must release on its next sweep because its text
/// can no longer be delivered (decode failed, or the client is gone).
/// The client-facing terminal event was already sent by the detok
/// thread; the notice only frees the engine slot.
struct DetokNotice {
    id: u64,
}

/// What a request with thinking or tools has been answered so far: the
/// parser over its decoded text and what it delivered.
struct Reply {
    stream: ReplyStream,
    /// Whether this request opened reasoning (`enable_thinking` on Qwen).
    thinking: bool,
    reasoning: String,
    /// Generated tokens up to and including the one that completed
    /// `</think>` (Qwen), or reasoning content tokens inside
    /// `<|content_thinking|>...` blocks (Inkling-2), once counted.
    reasoning_tokens: Option<usize>,
    /// Token-level Inkling-2 reasoning state (split-invariant across MTP steps).
    inkling2_in_reasoning: bool,
    content: String,
    calls: Vec<ToolCall>,
}

/// Per-request state owned by the detokenization thread: the pieces
/// the old synchronous `ActiveJob` held, moved off the engine thread.
struct DetokState {
    events: mpsc::UnboundedSender<Event>,
    stream: bool,
    ids: Vec<i32>,
    detokenizer: WindowDetokenizer,
    /// `Some` for a request that thinks or declared tools.
    reply: Option<Reply>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    started: Instant,
    _inflight: InFlight,
}

impl DetokState {
    fn append_tokens(&mut self, tokens: &[i32]) -> usize {
        let from = self.ids.len();
        self.ids.extend_from_slice(tokens);
        self.completion_tokens += tokens.len();
        from
    }

    /// Sends newly decoded text to the client; false when it is gone.
    /// Without thinking or tools the text is the delta, exactly as
    /// before either existed; otherwise it goes through the parser.
    fn deliver(&mut self, text: String, finish: bool) -> bool {
        let Some(reply) = &mut self.reply else {
            return text.is_empty() || self.events.send(Event::Delta(unmark(text))).is_ok();
        };
        let mut parts = reply.stream.push(&text);
        if finish {
            parts.extend(reply.stream.finish());
        }
        for part in parts {
            let event = match part {
                Part::Reasoning(text) => {
                    reply.reasoning.push_str(&text);
                    Event::Reasoning(text)
                }
                Part::Content(text) => {
                    reply.content.push_str(&text);
                    Event::Delta(text)
                }
                Part::Call(call) => {
                    reply.calls.push(call.clone());
                    Event::ToolCall(call)
                }
            };
            if self.events.send(event).is_err() {
                return false;
            }
        }
        true
    }

    /// `deliver` for a step's tokens, `ids[from..]`. The step in which
    /// the reasoning closes gets its tokens counted: O(1) via `qwen_think_close_id`
    /// when known, with a fallback window decode scan that propagates tokenizer errors.
    fn deliver_step(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        inkling2_ids: Option<&inkling2::Inkling2TokenIds>,
        qwen_think_close_id: Option<i32>,
        text: String,
        window: usize,
        from: usize,
    ) -> Result<bool, TokenizerError> {
        let format = self
            .reply
            .as_ref()
            .map_or(ReplyFormat::Qwen, |reply| reply.stream.format());
        let reasoning = |state: &Self| {
            state
                .reply
                .as_ref()
                .is_some_and(|reply| !reply.stream.answering())
        };
        let was_reasoning = reasoning(self);
        let delivered = self.deliver(text, false);
        let is_reasoning = reasoning(self);
        match format {
            ReplyFormat::Qwen => {
                if was_reasoning && !is_reasoning {
                    let closed = if let Some(close_id) = qwen_think_close_id
                        && let Some(rel) = self.ids[from..].iter().position(|&tok| tok == close_id)
                    {
                        Some(from + rel + 1)
                    } else {
                        let mut found = None;
                        for end in from + 1..=self.ids.len() {
                            let decoded = self
                                .detokenizer
                                .decode_timed(tokenizer, &self.ids[window..end])?;
                            if decoded.contains(thinking::CLOSE) {
                                found = Some(end);
                                break;
                            }
                        }
                        found
                    };
                    if let Some(reply) = &mut self.reply {
                        reply.reasoning_tokens = closed;
                    }
                }
            }
            ReplyFormat::Inkling2 => {
                if let (Some(ids), Some(reply)) = (inkling2_ids, &mut self.reply) {
                    let mut delta_tokens = 0usize;
                    for &tok in &self.ids[from..] {
                        if !reply.inkling2_in_reasoning {
                            if tok == ids.content_thinking {
                                reply.inkling2_in_reasoning = true;
                            }
                        } else if ids.is_reasoning_exit(tok) {
                            reply.inkling2_in_reasoning = false;
                        } else if tok != ids.content_thinking {
                            delta_tokens += 1;
                        }
                    }
                    if delta_tokens > 0 {
                        *reply.reasoning_tokens.get_or_insert(0) += delta_tokens;
                    }
                }
            }
        }
        Ok(delivered)
    }

    /// Applies decoded text to `reply` without sending intermediate delta events
    /// (used for buffered non-streaming replies whose handler only reads `Finished`).
    fn parse_buffered(&mut self, text: String) {
        let Some(reply) = &mut self.reply else {
            return;
        };
        let mut parts = reply.stream.push(&text);
        parts.extend(reply.stream.finish());
        for part in parts {
            match part {
                Part::Reasoning(text) => reply.reasoning.push_str(&text),
                Part::Content(text) => reply.content.push_str(&text),
                Part::Call(call) => reply.calls.push(call),
            }
        }
    }

    /// Computes exact `reasoning_tokens` for a non-streaming reply whose token
    /// IDs were buffered until `Finish`, using O(1) tokenizer calls in the common
    /// case (0 extra decodes when the `</think>` ID is known or for Inkling-2;
    /// O(log N) binary search fallback for custom tokenizers without `token_ids`).
    fn count_buffered_reasoning_tokens(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        inkling2_ids: Option<&inkling2::Inkling2TokenIds>,
        qwen_think_close_id: Option<i32>,
    ) -> Result<(), TokenizerError> {
        let Some(reply) = &mut self.reply else {
            return Ok(());
        };
        match reply.stream.format() {
            ReplyFormat::Qwen => {
                if !reply.thinking {
                    return Ok(());
                }
                if !reply.stream.answering() {
                    reply.reasoning_tokens = Some(self.completion_tokens);
                    return Ok(());
                }
                if let Some(close_id) = qwen_think_close_id
                    && let Some(pos) = self.ids.iter().position(|&tok| tok == close_id)
                {
                    reply.reasoning_tokens = Some(pos + 1);
                    return Ok(());
                }
                // Fallback when the tokenizer does not expose `</think>` via `token_ids`:
                // binary search for the earliest prefix whose decode contains `thinking::CLOSE`.
                let mut lo = 1usize;
                let mut hi = self.ids.len();
                let mut found = None;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let decoded = self.detokenizer.decode_timed(tokenizer, &self.ids[..mid])?;
                    if decoded.contains(thinking::CLOSE) {
                        found = Some(mid);
                        hi = mid - 1;
                    } else {
                        lo = mid + 1;
                    }
                }
                reply.reasoning_tokens = found;
            }
            ReplyFormat::Inkling2 => {
                if let Some(ids) = inkling2_ids {
                    let mut in_reasoning = false;
                    let mut count = 0usize;
                    for &tok in &self.ids {
                        if !in_reasoning {
                            if tok == ids.content_thinking {
                                in_reasoning = true;
                            }
                        } else if ids.is_reasoning_exit(tok) {
                            in_reasoning = false;
                        } else if tok != ids.content_thinking {
                            count += 1;
                        }
                    }
                    if count > 0 {
                        reply.reasoning_tokens = Some(count);
                    }
                }
            }
        }
        Ok(())
    }

    fn log(&self, status: &str) {
        let log_full_ids = std::env::var_os("SM80_LOG_GENERATED_IDS")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if log_full_ids || self.ids.len() <= 16 {
            eprintln!(
                "sm80-serve request: status={status} prompt_tokens={} \
                 completion_tokens={} generated_ids={:?} \
                 detokenize_ms={:.3} decode_calls={} total_ms={:.3} cached_tokens={}",
                self.prompt_tokens,
                self.completion_tokens,
                self.ids,
                self.detokenizer.decode_time.as_secs_f64() * 1e3,
                self.detokenizer.decode_calls,
                self.started.elapsed().as_secs_f64() * 1e3,
                self.cached_tokens,
            );
        } else {
            let head = &self.ids[..8];
            let tail = &self.ids[self.ids.len() - 4..];
            eprintln!(
                "sm80-serve request: status={status} prompt_tokens={} \
                 completion_tokens={} generated_ids_head={:?} generated_ids_tail={:?} \
                 detokenize_ms={:.3} decode_calls={} total_ms={:.3} cached_tokens={}",
                self.prompt_tokens,
                self.completion_tokens,
                head,
                tail,
                self.detokenizer.decode_time.as_secs_f64() * 1e3,
                self.detokenizer.decode_calls,
                self.started.elapsed().as_secs_f64() * 1e3,
                self.cached_tokens,
            );
        }
    }
}

/// The detokenization thread, shared by the serial worker (Unit QQQ)
/// and the batched worker (Unit MMM): sole owner of its tokenizer
/// instance (a second helper process; admission encoding keeps its
/// own on the engine thread). With fast IPC, coalesces already queued updates
/// from distinct streaming slots into one marked-window decode. Each slot still
/// receives the same token deltas in order, followed by its final flush.
/// Exits when every `DetokMsg` sender drops, after draining queued
/// messages. Each queued message can cost one decode, bounded by the
/// tokenizer helper's read timeout, so a helper that keeps wedging
/// (killed and respawned per timeout) bounds the drain at roughly
/// the queued decode count × that timeout, not one timeout.
fn run_detok_loop(
    rx: std_mpsc::Receiver<DetokMsg>,
    tokenizer: &mut dyn Tokenizer,
    notices: WakingSender<DetokNotice>,
    fast_detok: bool,
) {
    let mut states: HashMap<u64, DetokState> = HashMap::new();
    let mut inkling2_ids: Option<Option<inkling2::Inkling2TokenIds>> = None;
    let mut qwen_think_close_id: Option<Option<i32>> = None;
    let mut pending = None;
    while let Some(message) = pending.take().or_else(|| rx.recv().ok()) {
        match message {
            DetokMsg::Register {
                id,
                events,
                stream,
                thinking,
                reply_format,
                tools,
                prompt_tokens,
                cached_tokens,
                started,
                inflight,
            } => {
                if reply_format == ReplyFormat::Inkling2 && inkling2_ids.is_none() {
                    inkling2_ids = Some(inkling2::Inkling2TokenIds::resolve(tokenizer));
                }
                if reply_format == ReplyFormat::Qwen && thinking && qwen_think_close_id.is_none() {
                    qwen_think_close_id =
                        Some(thinking::close_id_for(ReplyFormat::Qwen, tokenizer).ok());
                }
                let needs_reply =
                    reply_format == ReplyFormat::Inkling2 || thinking || !tools.is_empty();
                states.insert(
                    id,
                    DetokState {
                        events,
                        stream,
                        ids: Vec::new(),
                        detokenizer: WindowDetokenizer::new(),
                        reply: needs_reply.then(|| Reply {
                            stream: ReplyStream::new_with_format(reply_format, thinking, tools),
                            thinking,
                            reasoning: String::new(),
                            reasoning_tokens: None,
                            inkling2_in_reasoning: false,
                            content: String::new(),
                            calls: Vec::new(),
                        }),
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens: 0,
                        started,
                        _inflight: inflight,
                    },
                );
            }
            DetokMsg::Tokens { id, tokens } => {
                let Some(first) = states.get_mut(&id) else {
                    continue;
                };
                let mut updates = [(0, 0); MAX_DECODE_ROWS];
                updates[0] = (id, first.append_tokens(&tokens));
                if fast_detok && !first.stream {
                    if first.events.is_closed() {
                        states.remove(&id).expect("registered slot").log("aborted");
                        let _ = notices.send(DetokNotice { id });
                    }
                    continue;
                }

                // The first message has already arrived. Only take other ready streaming
                // windows, stopping before every control message or repeated slot.
                let mut count = 1;
                let mut size = first.ids.len() - first.detokenizer.start;
                while fast_detok && count < MAX_DECODE_ROWS && size < MAX_BATCH_IDS {
                    let Ok(next) = rx.try_recv() else { break };
                    if let DetokMsg::Tokens { id, ref tokens } = next
                        && !updates[..count].iter().any(|&(seen, _)| seen == id)
                        && let Some(state) = states.get_mut(&id)
                        && state.stream
                    {
                        let extra = state.ids.len() - state.detokenizer.start + tokens.len();
                        if extra <= MAX_BATCH_IDS - size {
                            updates[count] = (id, state.append_tokens(tokens));
                            count += 1;
                            size += extra;
                            continue;
                        }
                    }
                    pending = Some(next);
                    break;
                }
                let updates = &updates[..count];
                let decoded = if updates.len() > 1 {
                    let windows: Vec<_> = updates
                        .iter()
                        .map(|(id, _)| {
                            let state = &states[id];
                            &state.ids[state.detokenizer.start..]
                        })
                        .collect();
                    let start = Instant::now();
                    let decoded = tokenizer.decode_marked_batch(&windows);
                    Some((decoded, start.elapsed()))
                } else {
                    None
                };
                let mut results = decoded.map(|(rows, elapsed)| (rows.into_iter(), elapsed));
                for &(id, from) in updates {
                    let state = states.get_mut(&id).expect("active decode slot");
                    let window = state.detokenizer.start;
                    let delta = match &mut results {
                        Some((rows, elapsed)) => {
                            state.detokenizer.decode_time += *elapsed;
                            state.detokenizer.decode_calls += 1;
                            rows.next()
                                .unwrap_or_else(|| {
                                    Err(TokenizerError::Unavailable(
                                        "missing batch decode row".into(),
                                    ))
                                })
                                .and_then(|text| {
                                    state.detokenizer.push_decoded(tokenizer, &state.ids, &text)
                                })
                        }
                        None => state.detokenizer.push_batch(tokenizer, &state.ids),
                    };
                    let delivered = delta.and_then(|delta| {
                        state.deliver_step(
                            tokenizer,
                            inkling2_ids.as_ref().and_then(Option::as_ref),
                            qwen_think_close_id.flatten(),
                            delta,
                            window,
                            from,
                        )
                    });
                    if matches!(delivered, Ok(true)) {
                        continue;
                    }
                    let state = states.remove(&id).expect("active decode slot");
                    if let Err(error) = delivered {
                        state.log("detokenize_failed");
                        let _ = state
                            .events
                            .send(Event::Failed(tokenizer_api_error("detokenization", error)));
                    } else {
                        state.log("aborted");
                    }
                    let _ = notices.send(DetokNotice { id });
                }
            }
            DetokMsg::Finish { id, stop } => {
                let Some(mut state) = states.remove(&id) else {
                    continue;
                };
                let finished = if fast_detok && state.stream {
                    state
                        .detokenizer
                        .finish_stream(tokenizer, &state.ids)
                        .map(|tail| (String::new(), tail))
                } else {
                    state.detokenizer.finish(tokenizer, &state.ids)
                };
                match finished {
                    Ok((text, tail)) => {
                        if fast_detok && !state.stream {
                            if state.events.is_closed() {
                                state.log("aborted");
                                continue;
                            }
                            state.parse_buffered(tail);
                            let i2_ids = inkling2_ids.as_ref().and_then(Option::as_ref);
                            let qwen_close = qwen_think_close_id.flatten();
                            if let Err(error) =
                                state.count_buffered_reasoning_tokens(tokenizer, i2_ids, qwen_close)
                            {
                                state.log("detokenize_failed");
                                let _ = state.events.send(Event::Failed(tokenizer_api_error(
                                    "detokenization",
                                    error,
                                )));
                                continue;
                            }
                            state.log(if stop { "stop" } else { "length" });
                        } else {
                            state.log(if stop { "stop" } else { "length" });
                            if !state.deliver(tail, true) {
                                continue;
                            }
                        }
                        let completion_tokens = state.completion_tokens;
                        let (text, reasoning, reasoning_tokens, tool_calls) =
                            match state.reply.take() {
                                Some(reply) => (
                                    reply.content,
                                    Some(reply.reasoning).filter(|text| !text.is_empty()),
                                    match reply.stream.format() {
                                        // Qwen never closed: every token was reasoning.
                                        ReplyFormat::Qwen if !reply.stream.answering() => {
                                            Some(completion_tokens)
                                        }
                                        _ => reply.reasoning_tokens,
                                    },
                                    reply.calls,
                                ),
                                None => (unmark(text), None, None, Vec::new()),
                            };
                        let _ = state.events.send(Event::Finished {
                            finish_reason: if !tool_calls.is_empty() {
                                "tool_calls"
                            } else if stop {
                                "stop"
                            } else {
                                "length"
                            },
                            prompt_tokens: state.prompt_tokens,
                            completion_tokens,
                            cached_tokens: state.cached_tokens,
                            reasoning_tokens,
                            text,
                            reasoning,
                            tool_calls,
                        });
                    }
                    Err(error) => {
                        state.log("detokenize_failed");
                        let _ = state
                            .events
                            .send(Event::Failed(tokenizer_api_error("detokenization", error)));
                    }
                }
            }
            DetokMsg::Abort { id } => {
                if let Some(state) = states.remove(&id) {
                    state.log("aborted");
                    let _ = state.events.send(Event::Aborted);
                }
            }
            DetokMsg::Fail { id, error } => {
                if let Some(state) = states.remove(&id) {
                    state.log("group_failed");
                    let _ = state.events.send(Event::Failed(error));
                }
            }
            DetokMsg::FailAll { ids, error } => {
                eprintln!("sm80-serve: engine failed ({error}); marking engine dead");
                for id in ids {
                    if let Some(state) = states.remove(&id) {
                        state.log("engine_failed");
                        let _ = state.events.send(Event::Failed(error.clone()));
                    }
                }
            }
        }
    }
    // Senders dropped: states still present never got a terminal
    // message (worker panic path). Dropping their event senders ends
    // those HTTP requests instead of hanging them.
    drop(states);
}

/// Spawns the detokenization thread and its two channels.
fn spawn_detok_thread(
    tokenizer: Box<dyn Tokenizer + Send>,
    wake: Option<WakeOnDrop>,
) -> (
    std_mpsc::Sender<DetokMsg>,
    mpsc::UnboundedReceiver<DetokNotice>,
    std::thread::JoinHandle<()>,
) {
    spawn_detok_thread_with_options(tokenizer, wake, false)
}

fn spawn_detok_thread_with_options(
    mut tokenizer: Box<dyn Tokenizer + Send>,
    wake: Option<WakeOnDrop>,
    fast_detok: bool,
) -> (
    std_mpsc::Sender<DetokMsg>,
    mpsc::UnboundedReceiver<DetokNotice>,
    std::thread::JoinHandle<()>,
) {
    let (msg_tx, msg_rx) = std_mpsc::channel::<DetokMsg>();
    let (notice_tx, notice_rx) = mpsc::unbounded_channel::<DetokNotice>();
    let thread = std::thread::spawn(move || {
        run_detok_loop(
            msg_rx,
            tokenizer.as_mut(),
            WakingSender {
                tx: notice_tx,
                wake,
            },
            fast_detok,
        );
    });
    (msg_tx, notice_rx, thread)
}

enum AdmitOutcome {
    Active(Box<ActiveJob>),
    /// Job rejected/finished individually; the worker continues.
    Rejected,
    /// Engine-level failure during submission; the engine is dead.
    Fatal(ApiError),
}

fn admit_job(
    encoded: EncodedJob,
    id: u64,
    engine: &mut dyn BatchedEngine,
    detok: &std_mpsc::Sender<DetokMsg>,
) -> AdmitOutcome {
    let EncodedJob {
        job,
        prompt_ids,
        started,
    } = encoded;
    let Job {
        request,
        events,
        cancel,
        _inflight,
        reply_format,
        ..
    } = job;
    let send = |event: Event| events.send(event).is_ok();
    if cancel.load(Ordering::Relaxed) {
        let _ = send(Event::Aborted);
        return AdmitOutcome::Rejected;
    }
    let prompt_tokens = prompt_ids.len();
    if request.sampling.temperature > 0.0 {
        // Carries the seed drawn for a request that sent none, so a reply can be reproduced.
        eprintln!(
            "sm80-serve sampling: prompt_tokens={prompt_tokens} {:?}",
            request.sampling
        );
    }
    match engine.submit_request(GroupMember {
        id,
        prompt_ids,
        max_tokens: request.max_tokens,
        sampling: request.sampling,
        thinking: request.thinking,
    }) {
        Ok(cached_tokens) => {
            // Hand text delivery to the detokenization thread. This
            // thread is the channel's only sender of per-request
            // messages and steps only after admission, so Register
            // always lands before this request's first Tokens.
            let registered = detok.send(DetokMsg::Register {
                id,
                events: events.clone(),
                stream: request.stream,
                thinking: request.thinking,
                reply_format,
                tools: request.tools,
                prompt_tokens,
                cached_tokens,
                started,
                inflight: _inflight,
            });
            if registered.is_err() {
                let error = ApiError::internal("detokenization thread is not running");
                let _ = engine.cancel(id);
                let _ = send(Event::Failed(error.clone()));
                return AdmitOutcome::Fatal(error);
            }
            let _ = send(Event::Started { prompt_tokens });
            AdmitOutcome::Active(Box::new(ActiveJob { id, cancel }))
        }
        Err(error) if error.status == 400 => {
            let _ = send(Event::Failed(error));
            AdmitOutcome::Rejected
        }
        Err(error) => {
            let _ = send(Event::Failed(error.clone()));
            AdmitOutcome::Fatal(error)
        }
    }
}

const MEMBER_GONE: &str = "a start group member disconnected before the group started";

/// Jobs taken off the channel between two scheduler steps, so a client
/// looping on `/tokenize` cannot keep the engine from stepping.
const JOBS_PER_STEP: usize = 16;

struct PromptInput {
    messages: Vec<super::openai::Message>,
    tools: Vec<Value>,
    kwargs: Option<Value>,
    cancel: Arc<AtomicBool>,
}

struct PromptOutput {
    ids: Option<Result<Vec<i64>, TokenizerError>>,
    tools: Vec<Value>,
}

/// The scheduler owns the backlog and sends one prompt at a time. Its
/// HTTP reservation can be released on cancellation or group expiry while
/// the single outstanding helper call runs to its own timeout.
struct PromptEncoder {
    inputs: std_mpsc::SyncSender<PromptInput>,
    outputs: std_mpsc::Receiver<PromptOutput>,
    pending: VecDeque<u64>,
    max_inflight: usize,
}

impl PromptEncoder {
    #[cfg(test)]
    fn spawn(tokenizer: Box<dyn Tokenizer + Send>, wake: WakeOnDrop) -> Self {
        Self::spawn_with_capacity(tokenizer, wake, 1)
    }

    fn spawn_with_capacity(
        mut tokenizer: Box<dyn Tokenizer + Send>,
        wake: WakeOnDrop,
        max_inflight: usize,
    ) -> Self {
        let cap = max_inflight.max(1);
        let (inputs, work) = std_mpsc::sync_channel::<PromptInput>(cap);
        let (results, outputs) = std_mpsc::sync_channel(cap);
        std::thread::spawn(move || {
            // Drop the result sender before waking on exit, including on panic.
            let wake = wake;
            let results = results;
            for input in work {
                let ids = (!input.cancel.load(Ordering::Relaxed)).then(|| {
                    tokenizer.encode_chat(&input.messages, &input.tools, input.kwargs.as_ref())
                });
                if results
                    .send(PromptOutput {
                        ids,
                        tools: input.tools,
                    })
                    .is_err()
                {
                    break;
                }
                wake.signal();
            }
        });
        Self {
            inputs,
            outputs,
            pending: VecDeque::with_capacity(cap),
            max_inflight: cap,
        }
    }

    fn dispatch(&mut self, queue: &mut VecDeque<Queued>) -> Result<(), ApiError> {
        while self.pending.len() < self.max_inflight {
            let Some(waiting) = queue
                .iter_mut()
                .flat_map(Queued::jobs_mut)
                .filter(|waiting| matches!(waiting.prompt, PromptState::Unencoded))
                .min_by_key(|waiting| waiting.ticket)
            else {
                break;
            };
            let request = &mut waiting.job.request;
            let input = PromptInput {
                messages: std::mem::take(&mut request.messages),
                tools: std::mem::take(&mut request.tools),
                kwargs: request.chat_template_kwargs.take(),
                cancel: waiting.job.cancel.clone(),
            };
            self.inputs.try_send(input).map_err(|_| encoder_gone())?;
            self.pending.push_back(waiting.ticket);
            waiting.prompt = PromptState::Encoding;
        }
        Ok(())
    }

    fn take_result(&mut self) -> Result<Option<(u64, PromptOutput)>, ApiError> {
        match self.outputs.try_recv() {
            Ok(result) => Ok(Some((
                self.pending.pop_front().expect("one prompt dispatched"),
                result,
            ))),
            Err(std_mpsc::TryRecvError::Empty) => Ok(None),
            Err(std_mpsc::TryRecvError::Disconnected) => Err(encoder_gone()),
        }
    }
}

fn encoder_gone() -> ApiError {
    ApiError::unavailable("prompt encoding thread is not running")
}

enum PromptState {
    Unencoded,
    Encoding,
    Ready(Vec<i64>),
}

struct WaitingJob {
    job: Job,
    ticket: u64,
    started: Instant,
    prompt: PromptState,
}

struct EncodedJob {
    job: Job,
    prompt_ids: Vec<i64>,
    started: Instant,
}

impl WaitingJob {
    fn into_encoded(self) -> EncodedJob {
        let PromptState::Ready(prompt_ids) = self.prompt else {
            unreachable!("only validated prompts can be admitted");
        };
        EncodedJob {
            job: self.job,
            prompt_ids,
            started: self.started,
        }
    }
}

/// An incomplete group is skipped for admission. Once all members
/// arrive it holds its first member's place until encoding and slots
/// are ready. Tokenize requests never enter engine admission.
enum Queued {
    Single(WaitingJob),
    Tokenize(WaitingJob),
    Group {
        key: String,
        count: usize,
        deadline: Instant,
        members: Vec<WaitingJob>,
    },
}

impl Queued {
    fn jobs(&self) -> &[WaitingJob] {
        match self {
            Self::Single(job) | Self::Tokenize(job) => std::slice::from_ref(job),
            Self::Group { members, .. } => members,
        }
    }

    fn jobs_mut(&mut self) -> &mut [WaitingJob] {
        match self {
            Self::Single(job) | Self::Tokenize(job) => std::slice::from_mut(job),
            Self::Group { members, .. } => members,
        }
    }

    fn admission_slots(&self) -> Option<usize> {
        match self {
            Self::Single(_) => Some(1),
            Self::Group { members, count, .. } if members.len() == *count => Some(*count),
            _ => None,
        }
    }

    fn deadline(&self) -> Option<Instant> {
        match self {
            Self::Group {
                count,
                members,
                deadline,
                ..
            } if members.len() < *count => Some(*deadline),
            _ => None,
        }
    }
}

fn discard_dead_jobs(queue: &mut VecDeque<Queued>, group_wait: Duration) {
    let now = Instant::now();
    queue.retain(|entry| {
        let gone = entry.jobs().iter().any(|waiting| waiting.job.cancel.load(Ordering::Relaxed));
        let error = match entry {
            Queued::Group { .. } if gone => ApiError::bad_request(MEMBER_GONE),
            Queued::Group { key, count, members, .. }
                if entry.deadline().is_some_and(|deadline| now >= deadline) =>
            {
                ApiError::bad_request(format!(
                    "start group {key:?} timed out: {} of {count} members arrived within {group_wait:?}",
                    members.len()
                ))
            }
            _ if gone => {
                let _ = entry.jobs()[0].job.events.send(Event::Aborted);
                return false;
            }
            _ => return true,
        };
        fail_waiting(entry, &error);
        false
    });
}

fn fail_waiting(entry: &Queued, error: &ApiError) {
    for waiting in entry.jobs() {
        let _ = waiting.job.events.send(Event::Failed(error.clone()));
    }
}

fn enqueue_job(job: Job, ticket: u64, queue: &mut VecDeque<Queued>, group_wait: Duration) {
    let started = Instant::now();
    let start = job.request.start_group.clone();
    let waiting = WaitingJob {
        job,
        ticket,
        started,
        prompt: PromptState::Unencoded,
    };
    let Some(start) = start else {
        queue.push_back(if waiting.job.tokenize_only {
            Queued::Tokenize(waiting)
        } else {
            Queued::Single(waiting)
        });
        return;
    };
    // A retry must not find an index its dead predecessor still holds.
    discard_dead_jobs(queue, group_wait);
    for entry in queue.iter_mut() {
        if let Queued::Group {
            key,
            count,
            members,
            ..
        } = entry
            && *key == start.id
        {
            let error = if *count != start.count {
                ApiError::bad_request(format!(
                    "start_group.count {} disagrees with the group's first member ({count})",
                    start.count
                ))
            } else if members
                .iter()
                .any(|member| group_index(&member.job) == start.index)
            {
                ApiError::bad_request(format!(
                    "start_group.index {} is already taken in group {:?}",
                    start.index, start.id
                ))
            } else {
                members.push(waiting);
                return;
            };
            let _ = waiting.job.events.send(Event::Failed(error));
            return;
        }
    }
    queue.push_back(Queued::Group {
        key: start.id,
        count: start.count,
        deadline: started + group_wait,
        members: vec![waiting],
    });
}

fn group_index(job: &Job) -> usize {
    job.request
        .start_group
        .as_ref()
        .expect("group member")
        .index
}

fn finish_encoding(
    queue: &mut VecDeque<Queued>,
    ticket: u64,
    output: PromptOutput,
    engine: &dyn BatchedEngine,
) {
    let Some(ids) = output.ids else {
        return;
    };
    let Some((position, member)) = queue.iter().enumerate().find_map(|(position, entry)| {
        entry
            .jobs()
            .iter()
            .position(|job| job.ticket == ticket)
            .map(|member| (position, member))
    }) else {
        // The request or its group can leave while the helper is busy. A
        // retry with the same group id owns a different ticket.
        return;
    };
    let ids = ids.map_err(|error| tokenizer_api_error("tokenization", error));
    if let Queued::Tokenize(_) = &queue[position] {
        let entry = queue.remove(position).expect("position just found");
        let _ = entry.jobs()[0].job.events.send(match ids {
            Ok(ids) => Event::Tokenized(ids),
            Err(error) => Event::Failed(error),
        });
        return;
    }
    let waiting = &mut queue[position].jobs_mut()[member];
    match ids.and_then(|ids| {
        let cap = fit_max_tokens(waiting.job.request.max_tokens, |cap| {
            engine.validate(ids.len(), cap)
        })?;
        Ok((ids, cap))
    }) {
        Ok((ids, cap)) => {
            waiting.job.request.tools = output.tools;
            waiting.job.request.max_tokens = cap;
            waiting.prompt = PromptState::Ready(ids);
        }
        Err(error) => {
            let entry = queue.remove(position).expect("position just found");
            let _ = entry.jobs()[member]
                .job
                .events
                .send(Event::Failed(error.clone()));
            if let Queued::Group { key, members, .. } = entry {
                let index = group_index(&members[member].job);
                // Only the rejected member should get a context-length
                // error. Gateways use its code and wording to trim prompts.
                let cause = if error.code == "context_length_exceeded" {
                    ApiError::bad_request(format!(
                        "start group {key:?} failed: member {index}'s prompt does not fit the context"
                    ))
                } else {
                    ApiError {
                        message: format!(
                            "start group {key:?} failed: member {index} was rejected: {}",
                            error.message
                        ),
                        ..error
                    }
                };
                for (position, waiting) in members.iter().enumerate() {
                    if position != member {
                        let _ = waiting.job.events.send(Event::Failed(cause.clone()));
                    }
                }
            }
        }
    }
}

/// Submits a complete start group as one unit. `Ok` lists the admitted
/// jobs (none when the group was refused); `Err` is a dead engine.
fn admit_group(
    mut members: Vec<EncodedJob>,
    next_id: &mut u64,
    engine: &mut dyn BatchedEngine,
    detok: &std_mpsc::Sender<DetokMsg>,
) -> Result<Vec<ActiveJob>, ApiError> {
    // Replies depend on a request's slot and batch row (near-tie rounding),
    // so index order, not arrival order, keeps a group reproducible.
    members.sort_by_key(|member| group_index(&member.job));
    let hints: Vec<usize> = members
        .iter()
        .flat_map(|member| member.job.request.shared_prefixes.iter().copied())
        .collect();
    let first_id = *next_id;
    *next_id += members.len() as u64;
    for member in &members {
        let sampling = member.job.request.sampling;
        if sampling.temperature > 0.0 {
            eprintln!(
                "sm80-serve sampling: prompt_tokens={} {sampling:?}",
                member.prompt_ids.len()
            );
        }
    }
    // A client can leave while the group is encoding or preparing the submission.
    // This check is the admission boundary. Later departures cancel running slots.
    if members
        .iter()
        .any(|member| member.job.cancel.load(Ordering::Relaxed))
    {
        let error = ApiError::bad_request(MEMBER_GONE);
        for member in &members {
            let _ = member.job.events.send(Event::Failed(error.clone()));
        }
        return Ok(Vec::new());
    }
    let prompt_lens: Vec<usize> = members
        .iter()
        .map(|member| member.prompt_ids.len())
        .collect();
    let submitted = members
        .iter_mut()
        .zip(first_id..)
        .map(|(member, id)| GroupMember {
            id,
            prompt_ids: std::mem::take(&mut member.prompt_ids),
            max_tokens: member.job.request.max_tokens,
            sampling: member.job.request.sampling,
            thinking: member.job.request.thinking,
        })
        .collect();
    let cached_tokens = match engine.submit_group_cached(submitted, &hints) {
        Ok(cached_tokens) => cached_tokens,
        Err(error) => {
            for member in &members {
                let _ = member.job.events.send(Event::Failed(error.clone()));
            }
            return if error.status == 400 {
                Ok(Vec::new())
            } else {
                Err(error)
            };
        }
    };
    let mut actives = Vec::with_capacity(members.len());
    for ((member, prompt_tokens), id) in members.into_iter().zip(prompt_lens).zip(first_id..) {
        let Job {
            request,
            events,
            cancel,
            _inflight,
            reply_format,
            ..
        } = member.job;
        // A member whose client is already gone trips its cancel flag;
        // the sweep then fails the group through the scheduler.
        let _ = events.send(Event::Started { prompt_tokens });
        detok
            .send(DetokMsg::Register {
                id,
                events,
                stream: request.stream,
                thinking: request.thinking,
                reply_format,
                tools: request.tools,
                prompt_tokens,
                cached_tokens,
                started: member.started,
                inflight: _inflight,
            })
            .map_err(|_| ApiError::internal("detokenization thread is not running"))?;
        actives.push(ActiveJob { id, cancel });
    }
    Ok(actives)
}

/// Fails every active job through the detokenization thread (so the
/// failure lands after each request's already-queued deltas and any
/// already-queued Finish still completes) and reports the engine
/// dead, mirroring the single-request worker's fatal path
/// (`/health` 503, operator restart). If the detok thread itself is
/// gone its dropped event senders end the HTTP requests instead.
fn fail_all(actives: Vec<ActiveJob>, detok: &std_mpsc::Sender<DetokMsg>, error: ApiError) -> bool {
    let ids: Vec<u64> = actives.into_iter().map(|active| active.id).collect();
    if detok.send(DetokMsg::FailAll { ids, error }).is_err() {
        eprintln!("sm80-serve: detokenization thread is not running; marking engine dead");
    }
    true
}

/// Only the scheduler mutates admission state; helper threads wake it
/// with results. With no active steps, the next wake or group deadline
/// drives the loop.
fn run_batched_loop(
    mut rx: mpsc::UnboundedReceiver<Job>,
    wakes: std_mpsc::Receiver<()>,
    engine: &mut dyn BatchedEngine,
    mut encoder: PromptEncoder,
    detok: &std_mpsc::Sender<DetokMsg>,
    notices: &mut mpsc::UnboundedReceiver<DetokNotice>,
    group_wait: Duration,
) -> bool {
    let mut actives: Vec<ActiveJob> = Vec::new();
    let mut queue: VecDeque<Queued> = VecDeque::new();
    let mut next_id: u64 = 1;
    let mut ticket = 0;
    let mut channel_closed = false;
    let mut events: Vec<BatchEvent> = Vec::new();
    let fail_fatal = |actives: Vec<ActiveJob>,
                      queue: &mut VecDeque<Queued>,
                      mut rx: mpsc::UnboundedReceiver<Job>,
                      error: ApiError|
     -> bool {
        rx.close();
        while let Some(job) = rx.blocking_recv() {
            let _ = job.events.send(Event::Failed(error.clone()));
        }
        for entry in queue.drain(..) {
            fail_waiting(&entry, &error);
        }
        fail_all(actives, detok, error)
    };
    loop {
        // A failed decode or send already delivered its terminal event.
        loop {
            match notices.try_recv() {
                Ok(notice) => {
                    if let Some(position) = actives.iter().position(|active| active.id == notice.id)
                    {
                        let active = actives.remove(position);
                        if let Err(error) = engine.cancel(active.id) {
                            return fail_fatal(actives, &mut queue, rx, error);
                        }
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    return fail_fatal(
                        actives,
                        &mut queue,
                        rx,
                        ApiError::internal("detokenization thread is not running"),
                    );
                }
            }
        }
        let mut taken = 0;
        while !channel_closed && taken < JOBS_PER_STEP {
            match rx.try_recv() {
                Ok(job) => {
                    taken += 1;
                    ticket += 1;
                    enqueue_job(job, ticket, &mut queue, group_wait);
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => channel_closed = true,
            }
        }
        discard_dead_jobs(&mut queue, group_wait);
        let encode_progress = (|| -> Result<(), ApiError> {
            while let Some((ticket, output)) = encoder.take_result()? {
                finish_encoding(&mut queue, ticket, output, engine);
            }
            encoder.dispatch(&mut queue)
        })();
        if let Err(error) = encode_progress {
            return fail_fatal(actives, &mut queue, rx, error);
        }
        while let Some((position, need)) = queue
            .iter()
            .enumerate()
            .find_map(|(position, entry)| entry.admission_slots().map(|need| (position, need)))
        {
            if engine.capacity() < need
                || queue[position]
                    .jobs()
                    .iter()
                    .any(|waiting| !matches!(waiting.prompt, PromptState::Ready(_)))
            {
                break;
            }
            match queue.remove(position).expect("position just found") {
                Queued::Single(job) => {
                    let id = next_id;
                    next_id += 1;
                    match admit_job(job.into_encoded(), id, engine, detok) {
                        AdmitOutcome::Active(active) => actives.push(*active),
                        AdmitOutcome::Rejected => {}
                        AdmitOutcome::Fatal(error) => {
                            return fail_fatal(actives, &mut queue, rx, error);
                        }
                    }
                }
                Queued::Group { members, .. } => {
                    let encoded = members.into_iter().map(WaitingJob::into_encoded).collect();
                    match admit_group(encoded, &mut next_id, engine, detok) {
                        Ok(admitted) => actives.extend(admitted),
                        Err(error) => return fail_fatal(actives, &mut queue, rx, error),
                    }
                }
                Queued::Tokenize(_) => unreachable!("tokenize requests use no engine slots"),
            }
        }
        if actives.is_empty() {
            if channel_closed {
                return false;
            }
            // A coalesced wake may stand for more than one batch of jobs.
            if taken < JOBS_PER_STEP {
                match queue.iter().filter_map(Queued::deadline).min() {
                    Some(deadline) => {
                        let _ =
                            wakes.recv_timeout(deadline.saturating_duration_since(Instant::now()));
                    }
                    None => {
                        let _ = wakes.recv();
                    }
                }
            }
            continue;
        }
        // Client disconnects release their engine slots before the step.
        let mut index = 0;
        while index < actives.len() {
            if actives[index].cancel.load(Ordering::Relaxed) {
                let active = actives.remove(index);
                if let Err(error) = engine.cancel(active.id) {
                    // The removed request is not in `actives`, so
                    // `fail_fatal` would never reach its detok state;
                    // give it its terminal message first.
                    let _ = detok.send(DetokMsg::Abort { id: active.id });
                    return fail_fatal(actives, &mut queue, rx, error);
                }
                let _ = detok.send(DetokMsg::Abort { id: active.id });
            } else {
                index += 1;
            }
        }
        if actives.is_empty() {
            continue;
        }
        events.clear();
        if let Err(error) = engine.step(&mut events) {
            return fail_fatal(actives, &mut queue, rx, error);
        }
        // Forward the whole step before stepping again: one Tokens
        // batch per request (first-seen order), then every Finish, so
        // a request's terminal always follows its last token batch.
        let mut batches: Vec<(u64, Vec<i32>)> = Vec::new();
        let mut finishes: Vec<(u64, bool)> = Vec::new();
        let mut failures: Vec<(u64, bool)> = Vec::new();
        for event in events.drain(..) {
            match event {
                BatchEvent::Token { id, token } => {
                    if !actives.iter().any(|active| active.id == id) {
                        continue;
                    }
                    match batches.iter_mut().find(|(batch_id, _)| *batch_id == id) {
                        Some((_, tokens)) => tokens.push(token),
                        None => batches.push((id, vec![token])),
                    }
                }
                BatchEvent::Finished { id, stop } => finishes.push((id, stop)),
                BatchEvent::Failed { id, cancelled } => failures.push((id, cancelled)),
            }
        }
        for (id, cancelled) in failures {
            actives.retain(|active| active.id != id);
            let error = if cancelled {
                ApiError::bad_request(MEMBER_GONE)
            } else {
                ApiError::internal(
                    "the start group failed before its first decode round: \
                     a member's slot could not be forked",
                )
            };
            let _ = detok.send(DetokMsg::Fail { id, error });
        }
        for (id, tokens) in batches {
            if detok.send(DetokMsg::Tokens { id, tokens }).is_err() {
                return fail_fatal(
                    actives,
                    &mut queue,
                    rx,
                    ApiError::internal("detokenization thread is not running"),
                );
            }
        }
        for (id, stop) in finishes {
            let Some(position) = actives.iter().position(|active| active.id == id) else {
                continue;
            };
            actives.remove(position);
            if detok.send(DetokMsg::Finish { id, stop }).is_err() {
                return fail_fatal(
                    actives,
                    &mut queue,
                    rx,
                    ApiError::internal("detokenization thread is not running"),
                );
            }
        }
    }
}

/// Batched counterpart of [`spawn_worker`]. The factory still loads the
/// engine and both helpers on the scheduler thread for the startup handshake.
/// Each helper moves to its own thread before serving requests.
pub fn spawn_worker_batched<F>(factory: F) -> Result<WorkerHandle, String>
where
    F: FnOnce() -> Result<
            (
                Box<dyn BatchedEngine>,
                Box<dyn Tokenizer + Send>,
                Box<dyn Tokenizer + Send>,
            ),
            String,
        > + Send
        + 'static,
{
    spawn_worker_batched_with_fast_ipc(false, factory)
}

pub fn spawn_worker_batched_with_fast_ipc<F>(
    fast_tokenizer_ipc: bool,
    factory: F,
) -> Result<WorkerHandle, String>
where
    F: FnOnce() -> Result<
            (
                Box<dyn BatchedEngine>,
                Box<dyn Tokenizer + Send>,
                Box<dyn Tokenizer + Send>,
            ),
            String,
        > + Send
        + 'static,
{
    spawn_worker_batched_with_contexts(fast_tokenizer_ipc, move |_| factory())
}

pub fn spawn_worker_batched_with_contexts<F>(
    fast_tokenizer_ipc: bool,
    factory: F,
) -> Result<WorkerHandle, String>
where
    F: for<'ctx> FnOnce(
            &'ctx mut EngineContexts,
        ) -> Result<
            (
                Box<dyn BatchedEngine + 'ctx>,
                Box<dyn Tokenizer + Send>,
                Box<dyn Tokenizer + Send>,
            ),
            String,
        > + Send
        + 'static,
{
    let (tx, rx) = mpsc::unbounded_channel::<Job>();
    let (wake, wakes) = std_mpsc::sync_channel(1);
    let wake = WakeOnDrop(wake);
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();
    let inflight = Arc::new(AtomicUsize::new(0));
    let dead = Arc::new(AtomicBool::new(false));
    let thread = {
        let dead = Arc::clone(&dead);
        let wake = wake.clone();
        std::thread::spawn(move || {
            let mut contexts = EngineContexts::default();
            let (mut engine, tokenizer, detok_tokenizer) = match factory(&mut contexts) {
                Ok(triple) => triple,
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                    return;
                }
            };
            let encoder = PromptEncoder::spawn_with_capacity(
                tokenizer,
                wake.clone(),
                if fast_tokenizer_ipc { 16 } else { 1 },
            );
            let (detok_tx, mut notice_rx, detok_thread) =
                spawn_detok_thread_with_options(detok_tokenizer, Some(wake), fast_tokenizer_ipc);
            let _ = ready_tx.send(Ok(()));
            let fatal = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_batched_loop(
                    rx,
                    wakes,
                    engine.as_mut(),
                    encoder,
                    &detok_tx,
                    &mut notice_rx,
                    GROUP_WAIT,
                )
            })) {
                Ok(fatal) => fatal,
                Err(_) => {
                    eprintln!("sm80-serve: batched engine worker panicked; marking engine dead");
                    true
                }
            };
            if fatal {
                dead.store(true, Ordering::Relaxed);
            }
            // Closing the message channel drains and ends the detok
            // thread (queued finishes/failures still deliver). The
            // join waits out that drain: each queued message can cost
            // one decode, each bounded by the tokenizer helper read
            // timeout, so a helper that keeps wedging (killed and
            // respawned per timeout) puts the bound at roughly the
            // queued decode count × that timeout, not one timeout.
            // It runs on both the clean-shutdown and engine-death
            // paths.
            drop(detok_tx);
            if detok_thread.join().is_err() {
                eprintln!("sm80-serve: detokenization thread panicked; marking engine dead");
                dead.store(true, Ordering::Relaxed);
            }
        })
    };
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(WorkerHandle {
            jobs: Arc::new(WakingSender {
                tx,
                wake: Some(wake),
            }),
            inflight,
            dead,
            thread: Some(thread),
        }),
        Ok(Err(error)) => Err(error),
        Err(_) => Err("engine worker thread died during startup".to_owned()),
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
    router: Arc<DpRouter>,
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
        let router = Arc::new(DpRouter::single(
            worker,
            config.max_batch.max(1),
            config.max_queued,
        ));
        Self::start_dp(listen, config, router)
    }

    /// Binds and serves across a multi-replica [`DpRouter`] (`--dp 1` or `--dp 2`).
    pub fn start_dp(
        listen: SocketAddr,
        config: ServeConfig,
        router: Arc<DpRouter>,
    ) -> Result<Self, BoxError> {
        let listener = std::net::TcpListener::bind(listen)?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let listener = TcpListener::from_std(listener)?;
        let state = AppState {
            config: Arc::new(config),
            router,
            next_id: Arc::new(AtomicU64::new(1)),
        };
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        eprintln!("sm80-serve accept error: {error}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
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
        (&Method::POST, "/v1/chat/completions") => chat(request, state, false).await,
        (&Method::POST, "/tokenize") if state.config.max_batch > 1 => {
            chat(request, state, true).await
        }
        (&Method::GET, "/v1/models") => json_response(
            StatusCode::OK,
            models_json(
                &state.config.model,
                now_seconds(),
                state.config.max_batch > 1,
            ),
        ),
        (&Method::GET, "/health") => {
            let (healthy, body) = state.router.health_status();
            let status = if healthy {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            };
            json_response(status, body)
        }
        _ => api_error_response(&ApiError::not_found("not found")),
    };
    Ok(response)
}

/// Cancels the job when the client body is dropped mid-generation.
struct CancelLease {
    cancel: Arc<AtomicBool>,
    // Drops after the flag is set, so an idle scheduler wakes to sweep it.
    _wake: Option<WakeOnDrop>,
}

impl Drop for CancelLease {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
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

/// `POST /v1/chat/completions`, and with `tokenize_only` `POST
/// /tokenize`: the same body, queue and admission limit, answered by
/// the worker with the rendered prompt's token ids.
async fn chat(
    request: HttpRequest<hyper::body::Incoming>,
    state: AppState,
    tokenize_only: bool,
) -> Response<ResponseBody> {
    if state.router.all_dead() {
        return api_error_response(&ApiError::unavailable(
            "engine worker died after a fatal error; restart sm80-serve",
        ));
    }
    let oversized = request
        .headers()
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok())
        .is_some_and(|len| len > MAX_BODY_BYTES);
    if oversized {
        return api_error_response(&ApiError::payload_too_large(format!(
            "request body exceeds {MAX_BODY_BYTES} bytes"
        )));
    }
    let body = match http_body_util::Limited::new(request.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(body) => body.to_bytes(),
        Err(error) => {
            if error
                .downcast_ref::<http_body_util::LengthLimitError>()
                .is_some()
            {
                return api_error_response(&ApiError::payload_too_large(format!(
                    "request body exceeds {MAX_BODY_BYTES} bytes"
                )));
            }
            return api_error_response(&ApiError::bad_request(format!(
                "could not read request body: {error}"
            )));
        }
    };
    let prepared = match parse_chat_request_with_format(
        &body,
        &state.config.model,
        state.config.default_max_tokens,
        // A client asks `/tokenize` for `max_model_len` before it fits
        // `max_tokens` to it, so the cap is not applied there.
        if tokenize_only {
            usize::MAX
        } else {
            state.config.max_context
        },
        state.config.sampling_policy(),
        state.config.thinking,
        state.config.reply_format,
    ) {
        Ok(prepared) => prepared,
        Err(error) => return api_error_response(&error),
    };
    let mut prepared = prepared;
    if tokenize_only {
        prepared.start_group = None;
    }
    if let Some(group) = &prepared.start_group
        && group.count > state.config.max_batch
    {
        return api_error_response(&ApiError::bad_request(format!(
            "start_group.count ({}) exceeds --max-batch ({})",
            group.count, state.config.max_batch
        )));
    }
    let streaming = prepared.stream;
    let include_usage = prepared.include_usage;

    let cancel = Arc::new(AtomicBool::new(false));
    let (events_tx, mut events_rx) = mpsc::unbounded_channel();
    let wake = match state.router.dispatch(
        prepared,
        events_tx,
        Arc::clone(&cancel),
        tokenize_only,
        state.config.reply_format,
    ) {
        Ok(wake) => wake,
        Err(error) => {
            let mut response = api_error_response(&error);
            if error.status == 429 {
                response
                    .headers_mut()
                    .insert(hyper::header::RETRY_AFTER, "1".parse().unwrap());
            }
            return response;
        }
    };
    let lease = CancelLease {
        cancel,
        _wake: wake,
    };
    let sequence = state.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-{sequence}");
    let created = now_seconds();
    // `created` keeps ids from repeating in one conversation across a restart.
    let call_id = move |index: usize| format!("call_{created}_{sequence}_{index}");
    let model = state.config.model.clone();

    // Nothing is sent to the client until the worker has tokenized and
    // validated the request, so those failures stay HTTP errors.
    let prompt_tokens = match events_rx.recv().await {
        Some(Event::Started { prompt_tokens }) => prompt_tokens,
        Some(Event::Tokenized(tokens)) => {
            return json_response(
                StatusCode::OK,
                tokenize_json(&tokens, state.config.max_context),
            );
        }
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
        loop {
            match events_rx.recv().await {
                Some(Event::Delta(_) | Event::Reasoning(_) | Event::ToolCall(_)) => {}
                Some(Event::Finished {
                    finish_reason,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    text,
                    reasoning,
                    tool_calls,
                    ..
                }) => {
                    let completion = completion_json(
                        &id,
                        created,
                        &model,
                        &text,
                        tool_calls
                            .iter()
                            .enumerate()
                            .map(|(index, call)| tool_call_json(&call_id(index), call))
                            .collect(),
                        finish_reason,
                        Usage {
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                        },
                    );
                    return json_response(
                        StatusCode::OK,
                        match reasoning {
                            Some(reasoning) => with_reasoning(completion, &reasoning),
                            None => completion,
                        },
                    );
                }
                Some(Event::Failed(error)) => return api_error_response(&error),
                Some(Event::Aborted | Event::Started { .. } | Event::Tokenized(_)) | None => {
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
        let mut calls = 0;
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
                Some(Event::Reasoning(text)) => {
                    if !send(sse_event(&chunk_json(
                        &id,
                        created,
                        &model,
                        json!({"reasoning_content": text}),
                        None,
                    ))) {
                        return;
                    }
                }
                Some(Event::ToolCall(call)) => {
                    let mut entry = tool_call_json(&call_id(calls), &call);
                    entry["index"] = calls.into();
                    calls += 1;
                    if !send(sse_event(&chunk_json(
                        &id,
                        created,
                        &model,
                        json!({"tool_calls": [entry]}),
                        None,
                    ))) {
                        return;
                    }
                }
                Some(Event::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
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
                            Usage {
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens,
                                reasoning_tokens,
                            },
                        )));
                    }
                    let _ = send(sse_done().to_owned());
                    return;
                }
                Some(Event::Failed(error)) => {
                    let _ = send(sse_event(&error.body()));
                    return;
                }
                Some(Event::Aborted | Event::Started { .. } | Event::Tokenized(_)) => return,
                None => {
                    let _ = send(sse_event(
                        &ApiError::internal("generation stream ended unexpectedly").body(),
                    ));
                    return;
                }
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(hyper::header::CONTENT_TYPE, "text/event-stream")
        .header(hyper::header::CACHE_CONTROL, "no-cache")
        .header(hyper::header::SERVER, SERVER_NAME)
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

// A reverse proxy that adds its own `Server` header when the upstream sends
// none (cmp-authproxy writes "cmp-authproxy " with a trailing space, which
// LiteLLM refuses to relay) forwards this one instead.
const SERVER_NAME: &str = "sm80-serve";

fn json_response(status: StatusCode, value: Value) -> Response<ResponseBody> {
    Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .header(hyper::header::SERVER, SERVER_NAME)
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
    use crate::serve::engine::{FakeBatchBackend, MockEngine};
    use crate::serve::openai::parse_chat_request;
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
        // `tokenizer` is the admission (encode) instance; detokenization
        // gets its own plain mock on its own thread (Unit QQQ).
        make_serial_harness_with_detok(
            engine,
            tokenizer,
            Box::new(MockTokenizer::default()),
            config,
        )
    }

    fn make_serial_harness_with_detok(
        engine: MockEngine,
        tokenizer: MockTokenizer,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
        config: ServeConfig,
    ) -> Harness {
        let worker = spawn_worker(vec![i64::from(MOCK_EOS)], move || {
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(tokenizer) as Box<dyn Tokenizer>,
                detok_tokenizer,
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
        http_request(harness, Method::POST, "/v1/chat/completions", body).await
    }

    async fn http_request(
        harness: &Harness,
        method: Method,
        path: &str,
        body: Bytes,
    ) -> Response<hyper::body::Incoming> {
        client()
            .request(
                HttpRequest::builder()
                    .method(method)
                    .uri(format!("http://{}{path}", harness.server.address))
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
        assert_eq!(response.headers()[hyper::header::SERVER], "sm80-serve");
        let streamed = post(&harness, chat_body(r#","max_tokens":16,"stream":true"#)).await;
        assert_eq!(streamed.headers()[hyper::header::SERVER], "sm80-serve");
        let _ = text(streamed).await;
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
                chat_body(r#","tool_choice":"required","stream":true"#),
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
    async fn huge_max_completion_tokens_is_clamped_and_engine_survives() {
        // Regression (H1): this body used to panic the worker thread
        // (capacity overflow) and wedge every later request at 500
        // while /health kept saying ok. It is now served with the cap
        // clamped to the context.
        let harness = make_harness(MockEngine::default(), ServeConfig::default());
        let response = post(
            &harness,
            chat_body(r#","max_completion_tokens":18446744073709551615"#),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let value: Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "mock reply");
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
        text(health).await;
        let response = post(&harness, chat_body(r#","max_tokens":16"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        text(response).await;
    }

    #[tokio::test]
    async fn mid_step_engine_failure_marks_engine_dead_503() {
        // An executor Err mid-step can leave uncommitted state, so the
        // worker stops: this request 500s, /health and later chats 503.
        let harness = make_harness(
            MockEngine {
                fail_after: Some(2),
                ..MockEngine::default()
            },
            ServeConfig::default(),
        );
        let response = post(&harness, chat_body(r#","max_tokens":16"#)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        // The 500 must carry the engine's own message, delivered via
        // FailAll -> Failed (Unit QQQ). A dropped FailAll delivery also
        // yields a 500 here, but with the generic "generation ended
        // without a completion" body.
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        let message = value["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("mock engine failure mid-step"),
            "error body lost the engine message: {value}"
        );
        let client = client();
        let health = client
            .request(
                HttpRequest::get(format!("http://{}/health", harness.server.address))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        let value: serde_json::Value = serde_json::from_str(&text(health).await).unwrap();
        assert_eq!(value["status"], "engine_dead");
        let response = post(&harness, chat_body("")).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        text(response).await;
        assert!(harness._worker.is_dead());
    }

    #[tokio::test]
    async fn oversized_body_is_413() {
        let harness = make_harness(MockEngine::default(), ServeConfig::default());
        let big = Bytes::from(vec![b'x'; MAX_BODY_BYTES + 1]);
        let response = post(&harness, big).await;
        assert_eq!(response.status(), StatusCode::from_u16(413).unwrap());
        text(response).await;
    }

    #[test]
    fn window_detokenizer_is_bounded_and_exact_across_split_utf8() {
        let mut tokenizer = MockTokenizer::default();
        let mut detokenizer = WindowDetokenizer::new();
        let expected = "café 😀 ".repeat(40); // 400 byte-tokens + EOS
        let ids = mock_reply_ids(&expected);
        let mut so_far: Vec<i32> = Vec::new();
        let mut streamed = String::new();
        for batch in ids.chunks(4) {
            so_far.extend_from_slice(batch);
            streamed.push_str(&detokenizer.push_batch(&mut tokenizer, &so_far).unwrap());
        }
        let (text, tail) = detokenizer.finish(&mut tokenizer, &so_far).unwrap();
        streamed.push_str(&tail);
        assert_eq!(streamed, expected);
        assert_eq!(text, expected);
        // Whole-prefix per token would decode ~80k ids in total; the
        // bounded window stays near n * window, plus the final decode.
        assert!(
            tokenizer.decoded_ids < ids.len() * 50,
            "decoded {} ids for {} tokens",
            tokenizer.decoded_ids,
            ids.len()
        );
    }

    #[test]
    #[ignore = "local release benchmark"]
    fn bench_window_detokenizer_push_batch() {
        const PIECES: [&str; 16] = [
            "The", " stream", " has", " café", " and", " 😀", " in", " four", "-", "token",
            " batches", ",", " as", " you", " go", ".\n",
        ];

        struct PieceTokenizer;
        impl Tokenizer for PieceTokenizer {
            fn encode_chat(
                &mut self,
                _: &[crate::serve::openai::Message],
                _: &[Value],
                _: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                unreachable!("the benchmark only decodes")
            }

            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                Ok(ids.iter().map(|&id| PIECES[id as usize]).collect())
            }
        }

        let line = "The stream has café and 😀 in four-token batches, as you go.\n";
        assert_eq!(line.len(), 64);
        for (kib, requests) in [(4, 2048), (24, 512)] {
            let repeats = kib * 1024 / line.len();
            let ids = (0..PIECES.len() as i32)
                .cycle()
                .take(repeats * PIECES.len())
                .collect::<Vec<_>>();
            let expected = line.repeat(repeats);
            let pushes = ids.len() / 4;
            let run = || {
                let mut detokenizer = WindowDetokenizer::new();
                let mut tokenizer = PieceTokenizer;
                let mut streamed = String::with_capacity(expected.len());
                let started = Instant::now();
                for end in (4..=ids.len()).step_by(4) {
                    streamed
                        .push_str(&detokenizer.push_batch(&mut tokenizer, &ids[..end]).unwrap());
                }
                let elapsed = started.elapsed();
                let (decode_calls, decode_time) =
                    (detokenizer.decode_calls, detokenizer.decode_time);
                let (text, tail) = detokenizer.finish(&mut tokenizer, &ids).unwrap();
                streamed.push_str(&tail);
                assert_eq!(text, expected);
                assert_eq!(streamed, expected);
                assert_eq!(decode_calls, pushes + (pushes - 4) / 5);
                (elapsed, decode_time, decode_calls)
            };
            for _ in 0..16 {
                run();
            }
            let (mut elapsed, mut decode_time, mut decode_calls) =
                (Duration::ZERO, Duration::ZERO, 0);
            for _ in 0..requests {
                let (time, decode, calls) = run();
                elapsed += time;
                decode_time += decode;
                decode_calls += calls;
            }
            println!(
                "kib={kib} requests={requests} pushes={} decode_calls={decode_calls} output_bytes={} errors=0 elapsed_ns={} decode_ns={}",
                pushes * requests,
                expected.len() * requests,
                elapsed.as_nanos(),
                decode_time.as_nanos(),
            );
        }
    }

    #[test]
    fn window_detokenizer_matches_whole_prefix_deltas_after_rewrites() {
        struct RewritingTokenizer;
        impl Tokenizer for RewritingTokenizer {
            fn encode_chat(
                &mut self,
                _: &[crate::serve::openai::Message],
                _: &[Value],
                _: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                unreachable!("this tokenizer only decodes")
            }

            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                let text = match (ids.first(), ids.len()) {
                    (Some(0), 36) => "stable \u{fffd}abcde\u{fffd}",
                    (Some(0), 20) => "stable \u{fffd}",
                    (Some(0), 19) => "mismatch",
                    (Some(0), 18) => "stable ",
                    (Some(18), 19) => "é",
                    (Some(18), 20) => "abcdefgéZ\u{fffd}",
                    (Some(18), 21) => "123456789🙂",
                    (Some(18), 22) => "abcdefghijklm!\u{fffd}\u{fffd}",
                    (Some(18), 23) => "\u{fffd}\u{fffd}",
                    (Some(18), 62) => "0123456789 abcdef tail\u{fffd}",
                    (Some(18), 46) => "0123456789 abcdef ",
                    (Some(0), 80) => "stable 0123456789 abcdef tXil\u{fffd}\u{fffd}",
                    _ => panic!("unexpected decode of {ids:?}"),
                };
                Ok(text.to_owned())
            }
        }

        let mut tokenizer = RewritingTokenizer;
        let mut detokenizer = WindowDetokenizer::new();
        let mut prefix = crate::serve::openai::PrefixDetokenizer::default();
        let ids: Vec<i32> = (0..80).collect();
        let (mut start, mut head) = (0, String::new());
        for (end, commit, expected) in [
            (36, Some((18, "stable ")), "stable \u{fffd}abcde"),
            (37, None, ""),
            (38, None, "Z"),
            (39, None, ""),
            (40, None, "!"),
            (41, None, ""),
            (80, Some((46, "0123456789 abcdef ")), "def tail"),
        ] {
            let window = tokenizer.decode(&ids[start..end]).unwrap();
            let old_delta = prefix.push(&format!("{head}{window}"), false);
            assert_eq!(old_delta, expected, "reference at {end} ids");
            let delta = detokenizer.push_batch(&mut tokenizer, &ids[..end]).unwrap();
            assert_eq!(delta, old_delta, "delta at {end} ids");
            if let Some((count, segment)) = commit {
                start += count;
                head.push_str(segment);
            }
        }
        let full = tokenizer.decode(&ids).unwrap();
        let tail = prefix.push(&full, true);
        assert_eq!(tail, "\u{fffd}\u{fffd}");
        assert_eq!(
            detokenizer.finish(&mut tokenizer, &ids).unwrap(),
            (full, tail)
        );
    }

    #[test]
    fn window_detokenizer_matches_the_final_decode_on_invalid_utf8() {
        // F0 9F 41: a truncated 4-byte lead followed by 'A'. Lossy decoding does not
        // concatenate across it, so a commit must never end on U+FFFD.
        let mut bytes = Vec::new();
        for index in 0..60 {
            bytes.extend_from_slice(&[0xF0, 0x9F, 0x41]);
            bytes.extend_from_slice(format!("x{index} ").as_bytes());
        }
        let mut ids: Vec<i32> = bytes.iter().map(|byte| i32::from(*byte)).collect();
        ids.push(crate::serve::tokenizer::MOCK_EOS);
        let expected = String::from_utf8_lossy(&bytes).into_owned();
        for batch_size in [1, 3, 4, 5, 33, 64, 128] {
            let mut tokenizer = MockTokenizer::default();
            let mut detokenizer = WindowDetokenizer::new();
            let mut so_far: Vec<i32> = Vec::new();
            let mut streamed = String::new();
            for batch in ids.chunks(batch_size) {
                so_far.extend_from_slice(batch);
                streamed.push_str(&detokenizer.push_batch(&mut tokenizer, &so_far).unwrap());
            }
            let (text, tail) = detokenizer.finish(&mut tokenizer, &so_far).unwrap();
            streamed.push_str(&tail);
            assert_eq!(text, expected, "batch {batch_size}");
            assert_eq!(streamed, expected, "batch {batch_size}");
        }
    }

    #[test]
    fn window_detokenizer_keeps_marks_and_escapes_whole_at_every_commit_point() {
        // Per round: text with the tag as plain text, a tag token, a mark
        // and an escape-like pair the model wrote, and a character cut in
        // two by a tag token. Rounds differ in length, so commit points
        // and window starts fall on every one of these.
        let tags = [
            "\u{fdd1}think>",
            "\u{fdd1}/think>",
            "\u{fdd1}tool_call>",
            "\u{fdd1}/tool_call>",
        ];
        let (mut ids, mut expected) = (Vec::new(), String::new());
        for round in 0..60 {
            let (tag, pad) = (tags[round % 4], "x".repeat(round % 7));
            ids.extend(serial_ids(&format!(
                "{pad}é </think> {tag} \u{fdd1} \u{fdd2}1 "
            )));
            ids.extend([0xC3, serial_ids(tag)[0], 0xA9]);
            expected.push_str(&format!(
                "{pad}é </think> {tag} \u{fdd2}1 \u{fdd2}21 \u{fffd}{tag}\u{fffd}"
            ));
        }
        let mut started_after_a_tag = false;
        for batch_size in [1, 2, 3, 4, 5, 7] {
            let mut tokenizer = MockTokenizer::default();
            let mut detokenizer = WindowDetokenizer::new();
            let mut so_far: Vec<i32> = Vec::new();
            let (mut streamed, mut unmarked) = (String::new(), String::new());
            for batch in ids.chunks(batch_size) {
                so_far.extend_from_slice(batch);
                let delta = detokenizer.push_batch(&mut tokenizer, &so_far).unwrap();
                streamed.push_str(&delta);
                // What the client is sent: each delta unmarked on its own.
                unmarked.push_str(&unmark(delta));
                let start = detokenizer.start;
                started_after_a_tag |= start > 0 && so_far[start - 1] > MOCK_EOS;
            }
            let (text, tail) = detokenizer.finish(&mut tokenizer, &so_far).unwrap();
            streamed.push_str(&tail);
            unmarked.push_str(&unmark(tail));
            assert_eq!(text, expected, "batch {batch_size}");
            assert_eq!(streamed, expected, "batch {batch_size}");
            assert_eq!(unmarked, unmark(expected.clone()), "batch {batch_size}");
        }
        assert!(
            started_after_a_tag,
            "no window started just after a tag token"
        );
        assert_eq!(expected.matches('\u{fdd1}').count(), 120);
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

    /// The QQQ proof: with the detok tokenizer gate shut (decode
    /// blocked indefinitely), the serial engine still generates
    /// request A to completion and admits request B (its `Started` /
    /// streaming `200`) while detokenization is stuck. The old
    /// synchronous `run_job` could not admit B here: it would still be
    /// inside A's first `push_batch`.
    #[tokio::test]
    async fn serial_engine_keeps_stepping_while_detok_blocked() {
        let control = DetokControl::new(false);
        let engine = MockEngine {
            reply: mock_reply_ids("hello serial"),
            ..MockEngine::default()
        };
        let harness = make_serial_harness_with_detok(
            engine,
            MockTokenizer::default(),
            controlled(&control),
            ServeConfig::default(),
        );
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        // Wait until the detok thread is actually blocked in decode.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while control.decode_started.load(Ordering::Relaxed) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "detok never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // One serial engine: B can only be admitted if A finished
        // generating (and the worker took B off the queue) while A's
        // detokenization was still blocked.
        let second = tokio::time::timeout(
            Duration::from_secs(10),
            post(&harness, chat_body(r#","stream":true"#)),
        )
        .await
        .expect(
            "second request not admitted while detok blocked; engine is stalling on the tokenizer",
        );
        assert_eq!(second.status(), StatusCode::OK);
        control.release_gate();
        assert_eq!(sse_text(&text(first).await), "hello serial");
        assert_eq!(sse_text(&text(second).await), "hello serial");
        assert!(!harness._worker.is_dead());
    }

    /// Slow (lagging, not blocked) serial detokenization: streamed
    /// text, the final text and usage equal the synchronous path's,
    /// computed here by running `WindowDetokenizer` inline over the
    /// same batches `MockEngine` emits (chunks of four). The reply is
    /// longer than the 32-id window, splits multi-byte UTF-8 across
    /// batches, and ends on a truncated lead byte, so the held-back
    /// U+FFFD must arrive as the tail `Delta` before `Finished` — a
    /// Finished-before-tail ordering bug loses it and fails here.
    #[tokio::test]
    async fn serial_slow_detok_text_and_usage_match_synchronous_path() {
        let expected = format!("{}\u{fffd}", "café 😀 ".repeat(10));
        let mut reply = mock_reply_ids(&"café 😀 ".repeat(10));
        reply.insert(reply.len() - 1, 0xC3);
        // The synchronous reference: inline WindowDetokenizer over the
        // engine's batches, exactly what run_job did before Unit QQQ.
        let (sync_text, sync_streamed) = {
            let mut tokenizer = MockTokenizer::default();
            let mut detokenizer = WindowDetokenizer::new();
            let mut so_far: Vec<i32> = Vec::new();
            let mut streamed = String::new();
            for batch in reply.chunks(4) {
                so_far.extend_from_slice(batch);
                streamed.push_str(&detokenizer.push_batch(&mut tokenizer, &so_far).unwrap());
            }
            let (full, tail) = detokenizer.finish(&mut tokenizer, &so_far).unwrap();
            streamed.push_str(&tail);
            (full, streamed)
        };
        assert_eq!(sync_text, expected);
        assert_eq!(sync_streamed, expected);

        let control = DetokControl::new(true);
        control.set_delay(Duration::from_millis(10));
        let engine = MockEngine {
            reply: reply.clone(),
            ..MockEngine::default()
        };
        let harness = make_serial_harness_with_detok(
            engine,
            MockTokenizer::default(),
            controlled(&control),
            ServeConfig::default(),
        );
        let response = post(
            &harness,
            chat_body(r#","max_tokens":256,"stream":true,"stream_options":{"include_usage":true}"#),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = text(response).await;
        assert_eq!(sse_text(&body), sync_streamed);
        let payloads = sse_payloads(&body);
        let usage: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
        assert_eq!(usage["usage"]["prompt_tokens"], 3);
        assert_eq!(usage["usage"]["completion_tokens"], reply.len());
        // Non-streaming: final text and usage from the same detok path.
        let response = post(&harness, chat_body(r#","max_tokens":256"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], sync_text);
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["usage"]["completion_tokens"], reply.len());
        assert!(!harness._worker.is_dead());
    }

    /// A mid-stream disconnect frees the serial engine: the next
    /// request generates from a reset and replies exactly.
    #[tokio::test]
    async fn serial_disconnect_frees_engine_and_next_reply_is_exact() {
        let engine = MockEngine {
            reply: mock_reply_ids("slow serial reply here"),
            token_delay: Duration::from_millis(25),
            ..MockEngine::default()
        };
        let harness = make_harness(engine, ServeConfig::default());
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        let mut first_body = first.into_body();
        let _first_frame = first_body.frame().await.unwrap().unwrap();
        drop(first_body);
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            post(&harness, chat_body(r#","max_tokens":64"#)),
        )
        .await
        .expect("serial engine did not free after disconnect");
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(
            value["choices"][0]["message"]["content"],
            "slow serial reply here"
        );
        assert!(!harness._worker.is_dead());
    }

    /// A decode failure for one request's tokens fails only that
    /// request (same 400 helper error after `Started` as the
    /// synchronous path gave); the next request succeeds while the
    /// failure is still armed, and the failed reply succeeds once it
    /// clears. The engine never dies.
    #[tokio::test]
    async fn serial_detok_error_fails_only_that_request() {
        let control = DetokControl::new(true);
        control.set_fail_token(Some(i32::from(b'X')));
        let engine = MockEngine {
            reply: mock_reply_ids("bad X reply"),
            replies: [mock_reply_ids("bad X reply"), mock_reply_ids("clean reply")]
                .into_iter()
                .collect(),
            ..MockEngine::default()
        };
        let harness = make_serial_harness_with_detok(
            engine,
            MockTokenizer::default(),
            controlled(&control),
            ServeConfig::default(),
        );
        let failing = post(&harness, chat_body(r#","max_tokens":32"#)).await;
        assert_eq!(failing.status(), StatusCode::BAD_REQUEST);
        let value: serde_json::Value = serde_json::from_str(&text(failing).await).unwrap();
        let message = value["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("detokenization failed"),
            "error body is not the detokenization failure: {value}"
        );
        let surviving = post(&harness, chat_body(r#","max_tokens":32"#)).await;
        assert_eq!(surviving.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(surviving).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "clean reply");
        assert!(!harness._worker.is_dead());
        control.set_fail_token(None);
        let recovered = post(&harness, chat_body(r#","max_tokens":32"#)).await;
        assert_eq!(recovered.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(recovered).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "bad X reply");
    }

    /// Streaming variant of the serial engine-death path: the SSE
    /// error event carrying the engine's message arrives *after* the
    /// content deltas already queued for the request, and no finish
    /// chunk follows. A `FailAll` that drops the detok state without
    /// sending `Failed` just ends the stream after the deltas, so the
    /// error-event assertion is what catches it.
    #[tokio::test]
    async fn serial_engine_failure_streaming_sends_sse_error_after_deltas() {
        let engine = MockEngine {
            reply: mock_reply_ids("abcdefghij"),
            fail_after: Some(6),
            ..MockEngine::default()
        };
        let harness = make_harness(engine, ServeConfig::default());
        let response = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let payloads = sse_payloads(&text(response).await);
        assert!(
            !payloads.iter().any(|payload| payload == "[DONE]"),
            "a failed stream must not end with [DONE]: {payloads:?}"
        );
        let chunks: Vec<serde_json::Value> = payloads
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let mut streamed = String::new();
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(
                chunk["choices"][0]["finish_reason"].is_null(),
                "finish chunk before the error event: {chunk}"
            );
            if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
                streamed.push_str(content);
            }
        }
        assert_eq!(streamed, "abcdef", "queued deltas must precede the error");
        let error = chunks.last().unwrap();
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("mock engine failure mid-step"),
            "last SSE event is not the engine error: {error}"
        );
        assert!(harness._worker.is_dead());
    }

    /// A serial `Engine` that emits one `X` token per round forever
    /// (bounded only so a broken abort path fails by count instead of
    /// hanging), counting its emits. It can only stop when the emit
    /// callback refuses, which is what lets the test below prove the
    /// detok notice — not the client cancel flag, never set here —
    /// aborts the generation after a decode failure.
    struct NeverFinishSerialEngine {
        emits: Arc<AtomicUsize>,
    }

    impl Engine for NeverFinishSerialEngine {
        fn generate(
            &mut self,
            _prompt_ids: &[i64],
            _max_tokens: usize,
            _eos_ids: &[i64],
            emit: &mut dyn FnMut(&[i32]) -> bool,
        ) -> Result<GenerateOutcome, ApiError> {
            loop {
                let count = self.emits.fetch_add(1, Ordering::Relaxed) + 1;
                if count > 5_000 {
                    return Ok(GenerateOutcome::Finished { stop: false });
                }
                std::thread::sleep(Duration::from_millis(2));
                if !emit(&[i32::from(b'X')]) {
                    return Ok(GenerateOutcome::Aborted);
                }
            }
        }
    }

    /// Drives `run_job` directly (no HTTP layer, so no disconnect
    /// lease can trip the cancel flag) against a never-finishing
    /// engine whose tokens fail to decode: the detok notice is the
    /// only path that aborts the generation and frees the engine. An
    /// emit callback that ignores notices runs to the 5,000-emit
    /// bound and fails the count assertion.
    #[test]
    fn serial_detok_notice_aborts_never_finishing_engine() {
        let control = DetokControl::new(true);
        control.set_fail_token(Some(i32::from(b'X')));
        let (detok_tx, mut notice_rx, detok_thread) =
            spawn_detok_thread(controlled(&control), None);
        let emits = Arc::new(AtomicUsize::new(0));
        let (job, mut events) = direct_job(Arc::new(AtomicBool::new(false)));
        let (done_tx, done_rx) = std_mpsc::channel();
        let thread_emits = Arc::clone(&emits);
        std::thread::spawn(move || {
            let mut engine = NeverFinishSerialEngine {
                emits: thread_emits,
            };
            let mut tokenizer = MockTokenizer::default();
            let eos = [i64::from(MOCK_EOS)];
            let fatal = run_job(
                job,
                1,
                &mut engine,
                &mut tokenizer,
                &eos,
                &detok_tx,
                &mut notice_rx,
            );
            drop(detok_tx);
            let _ = done_tx.send(fatal);
        });
        match events.blocking_recv() {
            Some(Event::Started { .. }) => {}
            _ => panic!("expected Started"),
        }
        match events.blocking_recv() {
            Some(Event::Failed(error)) => {
                assert!(error.message.contains("detokenization failed"), "{error}");
            }
            _ => panic!("expected Failed after the decode failure"),
        }
        let fatal = done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("run_job did not return after the decode failure");
        detok_thread.join().unwrap();
        let count = emits.load(Ordering::Relaxed);
        assert!(
            count < 100,
            "detok notice did not abort the generation ({count} emits)"
        );
        assert!(
            !fatal,
            "a per-request decode failure must not kill the engine"
        );
    }

    fn make_batched_harness(backend: FakeBatchBackend, config: ServeConfig) -> Harness {
        make_batched_harness_with(
            backend,
            Box::new(MockTokenizer::default()),
            config.max_batch,
            config,
        )
    }

    fn make_batched_harness_with(
        backend: FakeBatchBackend,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
        scheduler_batch: usize,
        config: ServeConfig,
    ) -> Harness {
        make_batched_harness_tuned(backend, detok_tokenizer, scheduler_batch, 2, false, config)
    }

    /// Like `make_batched_harness_with`, but with the scheduler's
    /// prefill chunk and batched-prefill switch exposed. The default
    /// chunk of 2 against multi-token fake prompts serializes prefill
    /// so strictly that no two requests ever decode in the same step;
    /// tests that need a genuinely multi-request step pass a chunk
    /// that covers the whole prompt and/or batched prefill.
    fn make_batched_harness_tuned(
        backend: FakeBatchBackend,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
        scheduler_batch: usize,
        prefill_chunk: usize,
        batched_prefill: bool,
        config: ServeConfig,
    ) -> Harness {
        use crate::serve::engine::BatchedScheduler;
        let worker = spawn_worker_batched(move || {
            Ok((
                Box::new(
                    BatchedScheduler::new(
                        backend,
                        scheduler_batch,
                        prefill_chunk,
                        crate::executor::DEFAULT_MAX_CONTEXT,
                        vec![i64::from(MOCK_EOS)],
                    )
                    .with_batched_prefill(batched_prefill),
                ) as Box<dyn BatchedEngine>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                detok_tokenizer,
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        Harness {
            server,
            _worker: worker,
        }
    }

    /// A batched harness on a prefill chunk of 4 with `entries` retained
    /// prefixes (`--prefix-cache`).
    fn make_cached_harness(
        backend: FakeBatchBackend,
        entries: usize,
        group_cache: bool,
    ) -> Harness {
        use crate::serve::engine::BatchedScheduler;
        let max_batch = if group_cache { 3 } else { 2 };
        let config = ServeConfig {
            max_batch,
            ..ServeConfig::default()
        };
        let worker = spawn_worker_batched(move || {
            Ok((
                Box::new(
                    BatchedScheduler::new(
                        backend,
                        max_batch,
                        4,
                        crate::executor::DEFAULT_MAX_CONTEXT,
                        vec![i64::from(MOCK_EOS)],
                    )
                    .with_prefix_cache(entries)
                    .with_group_prefix_cache(group_cache),
                ) as Box<dyn BatchedEngine>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        Harness {
            server,
            _worker: worker,
        }
    }

    const CONVERSATION: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

    /// A conversation resent turn by turn with `--prefix-cache`: each
    /// turn's text and token counts equal the cache-off server's, and
    /// `usage.prompt_tokens_details.cached_tokens` is the position the
    /// turn was forked at, in the completion and in the streamed usage
    /// chunk. With the cache off it is 0.
    #[tokio::test]
    async fn batched_prefix_cache_reports_cached_tokens_and_keeps_the_text() {
        let cached = make_cached_harness(FakeBatchBackend::default(), 2, false);
        let plain = make_cached_harness(FakeBatchBackend::default(), 0, false);
        // One marker token plus the content bytes: prompts of 22, 37 and
        // 51 tokens, each a prefix of the next.
        for (len, expect) in [(21, 0), (36, 20), (50, 36)] {
            let body = || chat_body_for(&CONVERSATION[..len], r#","max_tokens":32"#);
            let value: serde_json::Value =
                serde_json::from_str(&text(post(&cached, body()).await).await).unwrap();
            let reference: serde_json::Value =
                serde_json::from_str(&text(post(&plain, body()).await).await).unwrap();
            assert_eq!(value["usage"]["prompt_tokens"], len + 1);
            assert_eq!(
                value["usage"]["prompt_tokens_details"]["cached_tokens"],
                expect
            );
            assert_eq!(
                reference["usage"]["prompt_tokens_details"]["cached_tokens"],
                0
            );
            assert_eq!(value["choices"], reference["choices"], "turn of {len}");
            assert_eq!(
                value["usage"]["completion_tokens"],
                reference["usage"]["completion_tokens"]
            );
        }
        // The last turn again, streamed: it continues its own copy at 48.
        let body = chat_body_for(
            &CONVERSATION[..50],
            r#","max_tokens":32,"stream":true,"stream_options":{"include_usage":true}"#,
        );
        let streamed = text(post(&cached, body).await).await;
        let payloads = sse_payloads(&streamed);
        let usage: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
        assert_eq!(usage["usage"]["prompt_tokens"], 51);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 48);
    }

    /// A fatal engine error on a server that holds retained prefixes: the
    /// failing step gives their slots back before the client hears of it.
    #[tokio::test]
    async fn batched_engine_death_releases_retained_prefixes() {
        let released = Arc::new(AtomicUsize::new(0));
        let harness = make_cached_harness(
            FakeBatchBackend {
                shared_released: Some(Arc::clone(&released)),
                // The first reply takes three decode steps.
                fail_decode_on_call: Some(4),
                ..FakeBatchBackend::default()
            },
            2,
            false,
        );
        let first = post(
            &harness,
            chat_body_for(&CONVERSATION[..21], r#","max_tokens":32"#),
        )
        .await;
        assert_eq!(first.status(), StatusCode::OK);
        assert_eq!(released.load(Ordering::Relaxed), 1, "the request's slot");
        let second = post(
            &harness,
            chat_body_for(&CONVERSATION[..36], r#","max_tokens":32"#),
        )
        .await;
        assert_eq!(second.status(), StatusCode::INTERNAL_SERVER_ERROR);
        // Both turns' copies; the failed request's own slot goes with
        // the dropped engine.
        assert_eq!(released.load(Ordering::Relaxed), 3);
    }

    fn chat_body_for(content: &str, extra: &str) -> Bytes {
        Bytes::from(format!(
            r#"{{"model":"qwen3.8-flash-next","messages":[{{"role":"user","content":"{content}"}}],"temperature":0{extra}}}"#
        ))
    }

    /// Sampling end to end over HTTP: a seeded request gets the same
    /// reply alone and beside others, seeds differ, `--temperature` is the
    /// default for a request that sends none, and a server on the solo
    /// path answers 400.
    #[tokio::test]
    async fn batched_server_samples_by_seed_and_the_solo_server_refuses() {
        let body = |fields: &str| {
            Bytes::from(format!(
                r#"{{"messages":[{{"role":"user","content":"alpha prompt"}}]{fields}}}"#
            ))
        };
        let content = |response: Response<hyper::body::Incoming>| async {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            value["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let harness = make_batched_harness(
            FakeBatchBackend::default(),
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let greedy = content(post(&harness, body("")).await).await;
        let mut seeded = Vec::new();
        for seed in 0..8 {
            let fields = format!(r#","temperature":0.8,"seed":{seed}"#);
            seeded.push(content(post(&harness, body(&fields)).await).await);
        }
        let mut distinct = seeded.clone();
        distinct.sort();
        distinct.dedup();
        assert!(distinct.len() >= 3, "{seeded:?}");
        let (a, b, c) = tokio::join!(
            post(&harness, body(r#","temperature":0.8,"seed":5"#)),
            post(&harness, body(r#","temperature":0"#)),
            post(&harness, body(r#","temperature":0.8,"seed":6"#)),
        );
        assert_eq!(content(a).await, seeded[5]);
        assert_eq!(content(b).await, greedy, "greedy beside sampled requests");
        assert_eq!(content(c).await, seeded[6]);

        // `--temperature 0.8`: the request need not send one.
        let flagged = make_batched_harness(
            FakeBatchBackend::default(),
            ServeConfig {
                max_batch: 3,
                sampling: Sampling {
                    temperature: 0.8,
                    ..Sampling::GREEDY
                },
                ..ServeConfig::default()
            },
        );
        let by_flag = content(post(&flagged, body(r#","seed":5"#)).await).await;
        assert_eq!(by_flag, seeded[5]);
        assert_eq!(
            content(post(&flagged, body(r#","temperature":0"#)).await).await,
            greedy
        );

        let solo = make_harness(MockEngine::default(), ServeConfig::default());
        let refused = post(&solo, body(r#","temperature":0.8,"seed":5"#)).await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert!(text(refused).await.contains("--max-batch 2"));
    }

    #[tokio::test]
    async fn batched_concurrent_requests_match_sequential_text() {
        let harness = make_batched_harness(
            FakeBatchBackend::default(),
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let contents = ["alpha prompt", "bravo prompt", "charlie prompt"];
        // One at a time through the same batched worker first.
        let mut sequential = Vec::new();
        for content in contents {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            // Fake reply: marker-first prompts give 4 tokens incl. EOS.
            assert_eq!(value["usage"]["completion_tokens"], 4);
            sequential.push(value["choices"][0]["message"]["content"].clone());
        }
        // Then all three at once: identical per-request text.
        let (a, b, c) = tokio::join!(
            post(&harness, chat_body_for(contents[0], "")),
            post(&harness, chat_body_for(contents[1], "")),
            post(&harness, chat_body_for(contents[2], "")),
        );
        for (response, expected) in [a, b, c].into_iter().zip(&sequential) {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(&value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 4);
        }
        // Streaming works through the batched worker too.
        let response = post(&harness, chat_body_for(contents[0], r#","stream":true"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let payloads = sse_payloads(&text(response).await);
        assert_eq!(payloads.last().unwrap(), "[DONE]");
    }

    /// A step that carries tokens for several requests at once: with
    /// whole-prompt prefill chunks, batched prefill and short prompts,
    /// all three requests are decoding together, and the fake backend
    /// counts decode steps with more than one row to prove it. The
    /// per-request text/usage assertions then also cover the engine
    /// loop's per-step token grouping: routing every step's tokens to
    /// the first request (mutation M5) leaves the others empty and
    /// mangles the first, so it cannot pass here.
    #[tokio::test]
    async fn batched_concurrent_requests_decode_together_in_one_step() {
        let multi_decode_steps = Arc::new(AtomicUsize::new(0));
        let backend = FakeBatchBackend {
            // Steps take long enough that all three HTTP jobs reach
            // the worker before the first request can finish alone.
            decode_delay: Duration::from_millis(30),
            shared_multi_decode_steps: Some(Arc::clone(&multi_decode_steps)),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness_tuned(
            backend,
            Box::new(MockTokenizer::default()),
            3,
            64,
            true,
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let contents = ["a", "b", "c"];
        // Sequential first: single-request steps only.
        let mut sequential = Vec::new();
        for content in contents {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(value["usage"]["completion_tokens"], 4);
            sequential.push(value["choices"][0]["message"]["content"].clone());
        }
        assert_eq!(
            multi_decode_steps.load(Ordering::Relaxed),
            0,
            "sequential requests must not share a decode step"
        );
        // Concurrent: identical per-request text and usage, and at
        // least one decode step really carried several requests.
        let (a, b, c) = tokio::join!(
            post(&harness, chat_body_for(contents[0], "")),
            post(&harness, chat_body_for(contents[1], "")),
            post(&harness, chat_body_for(contents[2], "")),
        );
        for (response, expected) in [a, b, c].into_iter().zip(&sequential) {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(&value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 4);
        }
        assert!(
            multi_decode_steps.load(Ordering::Relaxed) > 0,
            "no decode step carried more than one request; the concurrent \
             assertions above would not catch cross-request routing"
        );
    }

    #[tokio::test]
    async fn batched_mtp_concurrent_requests_match_sequential_text() {
        // Same concurrent-vs-sequential contract through the batched
        // MTP rounds (Unit III): the fake backend rejects any round
        // that hands a slot another request's drafts or token.
        // Whole-prompt chunks + batched prefill + slow rounds make the
        // concurrent phase run MTP rounds over several requests at
        // once (counted by the backend and asserted below), so the
        // text assertions cover a step carrying several requests'
        // tokens — with the default 2-token chunks the requests would
        // never decode together.
        let multi_decode_steps = Arc::new(AtomicUsize::new(0));
        let harness = make_batched_harness_tuned(
            FakeBatchBackend {
                mtp: 4,
                decode_delay: Duration::from_millis(30),
                shared_multi_decode_steps: Some(Arc::clone(&multi_decode_steps)),
                ..FakeBatchBackend::default()
            },
            Box::new(MockTokenizer::default()),
            3,
            64,
            true,
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let contents = ["alpha prompt", "bravo prompt", "charlie prompt"];
        let mut sequential = Vec::new();
        for content in contents {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(value["usage"]["completion_tokens"], 4);
            sequential.push(value["choices"][0]["message"]["content"].clone());
        }
        let (a, b, c) = tokio::join!(
            post(&harness, chat_body_for(contents[0], "")),
            post(&harness, chat_body_for(contents[1], "")),
            post(&harness, chat_body_for(contents[2], "")),
        );
        for (response, expected) in [a, b, c].into_iter().zip(&sequential) {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(&value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 4);
        }
        assert!(
            multi_decode_steps.load(Ordering::Relaxed) > 0,
            "no MTP round carried more than one request; the concurrent \
             assertions above would not catch cross-request routing"
        );
        let response = post(&harness, chat_body_for(contents[0], r#","stream":true"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let payloads = sse_payloads(&text(response).await);
        assert_eq!(payloads.last().unwrap(), "[DONE]");
    }

    #[tokio::test]
    async fn batched_mtp_pipeline_concurrent_requests_match_sequential_text() {
        // The pipelined-MTP path (Unit OOO) through HTTP: concurrent
        // text and usage equal the sequential run, including a
        // disconnect mid-pipeline freeing its slot.
        let harness = make_batched_harness_tuned(
            FakeBatchBackend {
                mtp: 4,
                mtp_pipeline: true,
                decode_delay: Duration::from_millis(20),
                ..FakeBatchBackend::default()
            },
            Box::new(MockTokenizer::default()),
            3,
            64,
            true,
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let contents = ["alpha prompt", "bravo prompt", "charlie prompt"];
        let mut sequential = Vec::new();
        for content in contents {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(value["usage"]["completion_tokens"], 4);
            sequential.push(value["choices"][0]["message"]["content"].clone());
        }
        let (a, b, c) = tokio::join!(
            post(&harness, chat_body_for(contents[0], "")),
            post(&harness, chat_body_for(contents[1], "")),
            post(&harness, chat_body_for(contents[2], "")),
        );
        for (response, expected) in [a, b, c].into_iter().zip(&sequential) {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "stop");
            assert_eq!(&value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 4);
        }
        // Disconnect mid-stream: the cancel drains the staged group,
        // the slot comes back, and the server stays alive.
        let first = post(&harness, chat_body_for(contents[0], r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        let mut first_body = first.into_body();
        let _first_frame = first_body.frame().await.unwrap().unwrap();
        drop(first_body);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut ok = false;
        while tokio::time::Instant::now() < deadline {
            let response = post(&harness, chat_body_for(contents[1], "")).await;
            if response.status() == StatusCode::OK {
                text(response).await;
                ok = true;
                break;
            }
            text(response).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ok, "pipelined server did not recover after disconnect");
        assert!(!harness._worker.is_dead());
    }

    #[tokio::test]
    async fn batched_disconnect_releases_slot_and_server_recovers() {
        let backend = FakeBatchBackend {
            decode_delay: Duration::from_millis(30),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(
            backend,
            ServeConfig {
                max_batch: 2,
                max_queued: 0,
                ..ServeConfig::default()
            },
        );
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        let mut first_body = first.into_body();
        let _first_frame = first_body.frame().await.unwrap().unwrap();
        drop(first_body);
        // The cancelled request's slot comes back; service resumes and
        // the engine is not dead.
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
        assert!(ok, "batched server did not recover after disconnect");
        assert!(!harness._worker.is_dead());
    }

    #[tokio::test]
    async fn batched_engine_failure_marks_engine_dead_503() {
        let backend = FakeBatchBackend {
            fail_decode_on_call: Some(1),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(
            backend,
            ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            },
        );
        let response = post(&harness, chat_body("")).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        // The 500 must carry the engine's own message, delivered via
        // FailAll -> Failed. A FailAll that merely drops the detok
        // state (mutation M4) also yields a 500 here, but with the
        // generic "generation ended without a completion" body.
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        let message = value["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("fake backend decode failure"),
            "error body lost the engine message: {value}"
        );
        let client = client();
        let health = client
            .request(
                HttpRequest::get(format!("http://{}/health", harness.server.address))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        let value: serde_json::Value = serde_json::from_str(&text(health).await).unwrap();
        assert_eq!(value["status"], "engine_dead");
        let response = post(&harness, chat_body("")).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        text(response).await;
        assert!(harness._worker.is_dead());
    }

    /// Streaming variant of the engine-death path: the SSE error
    /// event carrying the engine's message arrives *after* the
    /// content deltas already queued for the request, and no finish
    /// chunk follows. A FailAll that drops states without sending
    /// `Failed` (mutation M4) just ends the stream after the deltas,
    /// so the error-event assertion is what catches it.
    #[tokio::test]
    async fn batched_engine_failure_streaming_sends_sse_error_after_deltas() {
        let backend = FakeBatchBackend {
            // Prefill emits one token, decode call 1 another, call 2 fails.
            fail_decode_on_call: Some(2),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(
            backend,
            ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            },
        );
        let response = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let payloads = sse_payloads(&text(response).await);
        assert!(
            !payloads.iter().any(|payload| payload == "[DONE]"),
            "a failed stream must not end with [DONE]: {payloads:?}"
        );
        let chunks: Vec<serde_json::Value> = payloads
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        // Content deltas before the failure, none carrying a finish.
        let mut streamed = String::new();
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(
                chunk["choices"][0]["finish_reason"].is_null(),
                "finish chunk before the error event: {chunk}"
            );
            if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
                streamed.push_str(content);
            }
        }
        assert!(!streamed.is_empty(), "expected deltas before the error");
        // Last event: the engine's error, after those deltas.
        let error = chunks.last().unwrap();
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("fake backend decode failure"),
            "last SSE event is not the engine error: {error}"
        );
        assert!(harness._worker.is_dead());
    }

    #[tokio::test]
    async fn batched_capacity_plus_queue_then_429() {
        let backend = FakeBatchBackend {
            decode_delay: Duration::from_millis(40),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(
            backend,
            ServeConfig {
                max_batch: 2,
                max_queued: 0,
                ..ServeConfig::default()
            },
        );
        // Hold both batch slots with slow streaming requests.
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        let second = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        assert_eq!(second.status(), StatusCode::OK);
        let mut first_body = first.into_body();
        let mut second_body = second.into_body();
        let _ = first_body.frame().await.unwrap().unwrap();
        let _ = second_body.frame().await.unwrap().unwrap();
        // max_batch (2) + max_queued (0) reached: shed with 429.
        let rejected = post(&harness, chat_body("")).await;
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            rejected.headers().get(hyper::header::RETRY_AFTER).unwrap(),
            "1"
        );
        text(rejected).await;
        drop(first_body);
        drop(second_body);
    }

    use crate::serve::tokenizer::{ControlledMockTokenizer, DetokControl};

    fn controlled(control: &Arc<DetokControl>) -> Box<dyn Tokenizer + Send> {
        Box::new(ControlledMockTokenizer {
            inner: MockTokenizer::default(),
            control: Arc::clone(control),
        })
    }

    fn sse_text(body: &str) -> String {
        let mut text = String::new();
        for payload in sse_payloads(body) {
            if payload == "[DONE]" {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
            if let Some(content) = value["choices"][0]["delta"]["content"].as_str() {
                text.push_str(content);
            }
        }
        text
    }

    #[test]
    fn detok_batch_drains_only_distinct_ready_streams_before_fifo_barriers() {
        #[derive(Default)]
        struct Recording {
            inner: MockTokenizer,
            batches: Vec<Vec<Vec<i32>>>,
        }
        impl Tokenizer for Recording {
            fn encode_chat(
                &mut self,
                _: &[super::super::openai::Message],
                _: &[Value],
                _: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                unreachable!()
            }
            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                self.inner.decode(ids)
            }
            fn decode_marked_batch(
                &mut self,
                rows: &[&[i32]],
            ) -> Vec<super::super::tokenizer::DecodedRow> {
                self.batches.push(rows.iter().map(|r| r.to_vec()).collect());
                rows.iter()
                    .map(|r| {
                        if r.contains(&33) {
                            Err(TokenizerError::helper("bad row"))
                        } else {
                            self.decode(r)
                        }
                    })
                    .collect()
            }
        }
        let (tx, rx) = std_mpsc::channel();
        let (notices, mut notice_rx) = mpsc::unbounded_channel();
        let register = |id| {
            let (events, rx) = mpsc::unbounded_channel();
            tx.send(DetokMsg::Register {
                id,
                events,
                stream: true,
                thinking: false,
                reply_format: ReplyFormat::Qwen,
                tools: Vec::new(),
                prompt_tokens: 3,
                cached_tokens: 0,
                started: Instant::now(),
                inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
            })
            .unwrap();
            rx
        };
        let (mut a, mut b, mut c) = (register(1), register(2), register(3));
        let push = |id, byte: u8| {
            tx.send(DetokMsg::Tokens {
                id,
                tokens: vec![i32::from(byte)],
            })
            .unwrap()
        };
        push(1, b'a');
        push(2, b'!');
        tx.send(DetokMsg::Finish { id: 1, stop: true }).unwrap();
        push(3, b'b');
        let mut d = register(4);
        push(4, b'c');
        push(3, b'd');
        push(3, b'e');
        tx.send(DetokMsg::Abort { id: 4 }).unwrap();
        tx.send(DetokMsg::FailAll {
            ids: vec![3],
            error: ApiError::internal("test failure"),
        })
        .unwrap();
        drop(tx);
        let mut tokenizer = Recording::default();
        run_detok_loop(
            rx,
            &mut tokenizer,
            WakingSender {
                tx: notices,
                wake: None,
            },
            true,
        );
        assert_eq!(
            tokenizer.batches,
            [vec![vec![97], vec![33]], vec![vec![99], vec![98, 100]]]
        );
        assert!(matches!(a.try_recv(), Ok(Event::Delta(v)) if v == "a"));
        assert!(matches!(
            a.try_recv(),
            Ok(Event::Finished {
                completion_tokens: 1,
                ..
            })
        ));
        assert!(matches!(b.try_recv(), Ok(Event::Failed(_))));
        assert_eq!(notice_rx.try_recv().unwrap().id, 2);
        for text in ["b", "d", "e"] {
            assert!(matches!(c.try_recv(), Ok(Event::Delta(v)) if v == text));
        }
        assert!(matches!(c.try_recv(), Ok(Event::Failed(_))));
        assert!(matches!(d.try_recv(), Ok(Event::Delta(v)) if v == "c"));
        assert!(matches!(d.try_recv(), Ok(Event::Aborted)));
    }

    /// Direct detok-thread test: interleaved batches for two requests
    /// (multi-byte UTF-8 split across batch boundaries) must land on
    /// their own receivers, concatenate to exactly the synchronous
    /// decode, and Finish must follow the last Delta. A routing swap
    /// or a Finish-before-flush ordering bug fails here.
    #[test]
    fn detok_thread_routes_per_request_and_orders_finish_after_last_delta() {
        let (tx, _notices, thread) = spawn_detok_thread(Box::new(MockTokenizer::default()), None);
        let (events_a, mut rx_a) = mpsc::unbounded_channel();
        let (events_b, mut rx_b) = mpsc::unbounded_channel();
        for (id, events, prompt_tokens) in [(11, events_a, 3usize), (22, events_b, 5usize)] {
            tx.send(DetokMsg::Register {
                id,
                events,
                stream: true,
                thinking: false,
                reply_format: ReplyFormat::Qwen,
                tools: Vec::new(),
                prompt_tokens,
                cached_tokens: 0,
                started: Instant::now(),
                inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
            })
            .unwrap();
        }
        let ids_a = mock_reply_ids("café A");
        // Request B ends on a truncated UTF-8 lead byte: push_batch
        // holds the U+FFFD back, so the final decode's tail is a
        // non-empty Delta that must precede Finished.
        let mut ids_b: Vec<i32> = "😀B".bytes().map(i32::from).collect();
        ids_b.push(0xC3);
        ids_b.push(MOCK_EOS);
        // Interleave one token at a time so every multi-byte character
        // is split across Tokens messages and requests alternate.
        for index in 0..ids_a.len().max(ids_b.len()) {
            if let Some(token) = ids_a.get(index) {
                tx.send(DetokMsg::Tokens {
                    id: 11,
                    tokens: vec![*token],
                })
                .unwrap();
            }
            if let Some(token) = ids_b.get(index) {
                tx.send(DetokMsg::Tokens {
                    id: 22,
                    tokens: vec![*token],
                })
                .unwrap();
            }
        }
        tx.send(DetokMsg::Finish { id: 22, stop: true }).unwrap();
        tx.send(DetokMsg::Finish {
            id: 11,
            stop: false,
        })
        .unwrap();
        drop(tx);
        thread.join().unwrap();

        for (rx, expected, prompt_tokens, completion_tokens, finish_reason) in [
            (&mut rx_a, "café A", 3usize, ids_a.len(), "length"),
            (&mut rx_b, "😀B\u{fffd}", 5usize, ids_b.len(), "stop"),
        ] {
            let mut streamed = String::new();
            let mut finished = None;
            while let Some(event) = rx.blocking_recv() {
                match event {
                    Event::Delta(delta) => {
                        assert!(finished.is_none(), "Delta arrived after Finished");
                        streamed.push_str(&delta);
                    }
                    Event::Finished {
                        finish_reason: reason,
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        text,
                        ..
                    } => {
                        assert_eq!(reason, finish_reason);
                        assert_eq!(prompt, prompt_tokens);
                        assert_eq!(completion, completion_tokens);
                        finished = Some(text);
                    }
                    _ => panic!("unexpected detok event"),
                }
            }
            assert_eq!(streamed, expected);
            assert_eq!(finished.as_deref(), Some(expected));
        }
    }

    /// The step that closes the reasoning also slides the decode window
    /// past the `</think>` token: the reasoning tokens are counted from
    /// the window the step began with. The tag quoted as plain text in
    /// the same step, before the token and after it, is not counted to.
    #[test]
    fn reasoning_tokens_are_counted_to_the_closing_token_in_the_window_its_step_began_with() {
        // (reasoning tokens, completion tokens, reasoning, text) of a
        // thinking request whose tokens arrive in these two steps.
        let run = |steps: [&str; 2]| {
            let (tx, _notices, thread) =
                spawn_detok_thread(Box::new(MockTokenizer::default()), None);
            let (events, mut rx) = mpsc::unbounded_channel();
            tx.send(DetokMsg::Register {
                id: 7,
                events,
                stream: true,
                thinking: true,
                reply_format: ReplyFormat::Qwen,
                tools: Vec::new(),
                prompt_tokens: 2,
                cached_tokens: 0,
                started: Instant::now(),
                inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
            })
            .unwrap();
            for step in steps {
                tx.send(DetokMsg::Tokens {
                    id: 7,
                    tokens: serial_ids(step),
                })
                .unwrap();
            }
            tx.send(DetokMsg::Finish { id: 7, stop: true }).unwrap();
            drop(tx);
            thread.join().unwrap();
            let mut finished = None;
            while let Some(event) = rx.blocking_recv() {
                if let Event::Finished {
                    reasoning_tokens,
                    completion_tokens,
                    reasoning,
                    text,
                    ..
                } = event
                {
                    finished = Some((reasoning_tokens, completion_tokens, reasoning, text));
                }
            }
            finished.expect("the request finished")
        };
        // 20 ids, then 19: 39 ids keep the last 16, so the window then
        // starts past the tag token, the 21st id.
        assert_eq!(
            run([
                "twenty bytes of it.\n",
                "\u{fdd1}/think>\n\nA 16-byte answer"
            ]),
            (
                Some(21),
                39,
                Some("twenty bytes of it.".to_owned()),
                "A 16-byte answer".to_owned()
            )
        );
        let quoted = "I quote \n</think>\n\n here.\n";
        let closing = format!("{quoted}\u{fdd1}/think>\n\nIt is </think>.");
        assert_eq!(
            run(["Hm. ", &closing]),
            (
                Some(4 + quoted.len() + 1),
                4 + quoted.len() + 1 + "\n\nIt is </think>.".len(),
                Some("Hm. I quote \n</think>\n\n here.".to_owned()),
                "It is </think>.".to_owned()
            )
        );
    }

    /// Shutdown: dropping every sender drains queued work and the
    /// thread joins (bounded wait, no hang).
    #[test]
    fn detok_thread_drains_and_joins_on_sender_drop() {
        let (tx, _notices, thread) = spawn_detok_thread(Box::new(MockTokenizer::default()), None);
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 7,
            events,
            stream: true,
            thinking: false,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 2,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        tx.send(DetokMsg::Tokens {
            id: 7,
            tokens: mock_reply_ids("done"),
        })
        .unwrap();
        tx.send(DetokMsg::Finish { id: 7, stop: true }).unwrap();
        drop(tx);
        let (done_tx, done_rx) = std_mpsc::channel();
        std::thread::spawn(move || {
            let _ = done_tx.send(thread.join());
        });
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("detok thread did not join after sender drop")
            .unwrap();
        let mut saw_finished = false;
        while let Some(event) = rx.blocking_recv() {
            saw_finished |= matches!(event, Event::Finished { .. });
        }
        assert!(saw_finished, "queued Finish was not drained before join");
    }

    #[test]
    fn fast_detok_skips_redundant_decodes_and_preserves_byte_identical_output() {
        struct CountingTokenizer {
            inner: MockTokenizer,
            calls: Arc<AtomicUsize>,
            max_len: Arc<AtomicUsize>,
        }
        impl Tokenizer for CountingTokenizer {
            fn encode_chat(
                &mut self,
                messages: &[super::super::openai::Message],
                tools: &[Value],
                chat_template_kwargs: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                self.inner
                    .encode_chat(messages, tools, chat_template_kwargs)
            }
            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.max_len.fetch_max(ids.len(), Ordering::Relaxed);
                self.inner.decode(ids)
            }
        }

        // 80 bytes with multi-byte UTF-8 and trailing truncated byte so window slides past 32.
        let mut ids: Vec<i32> = "café ".repeat(16).bytes().map(i32::from).collect();
        ids.push(0xC3);
        ids.push(MOCK_EOS);
        let expected = format!("{}\u{fffd}", "café ".repeat(16));

        // 1) stream: false with fast_detok runs exactly 1 decode at Finish and returns exact text.
        let calls = Arc::new(AtomicUsize::new(0));
        let max_len = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingTokenizer {
                inner: MockTokenizer::default(),
                calls: Arc::clone(&calls),
                max_len: Arc::clone(&max_len),
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 1,
            events,
            stream: false,
            thinking: false,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        for &tok in &ids {
            tx.send(DetokMsg::Tokens {
                id: 1,
                tokens: vec![tok],
            })
            .unwrap();
        }
        tx.send(DetokMsg::Finish { id: 1, stop: true }).unwrap();
        drop(tx);
        thread.join().unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let mut got_text = None;
        while let Some(ev) = rx.blocking_recv() {
            if let Event::Finished { text, .. } = ev {
                got_text = Some(text);
            }
        }
        assert_eq!(got_text.as_deref(), Some(expected.as_str()));

        // 2) stream: true with fast_detok never decodes the entire 98-token reply at Finish,
        // yet streams the exact byte-identical concatenated text including the trailing U+FFFD.
        let calls_s = Arc::new(AtomicUsize::new(0));
        let max_len_s = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingTokenizer {
                inner: MockTokenizer::default(),
                calls: Arc::clone(&calls_s),
                max_len: Arc::clone(&max_len_s),
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 2,
            events,
            stream: true,
            thinking: false,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        for &tok in &ids {
            tx.send(DetokMsg::Tokens {
                id: 2,
                tokens: vec![tok],
            })
            .unwrap();
        }
        tx.send(DetokMsg::Finish { id: 2, stop: true }).unwrap();
        drop(tx);
        thread.join().unwrap();
        assert!(
            max_len_s.load(Ordering::Relaxed) <= DETOK_WINDOW_MAX + 1,
            "stream finish must not re-decode the whole reply: max_len={}",
            max_len_s.load(Ordering::Relaxed)
        );
        let mut streamed = String::new();
        while let Some(ev) = rx.blocking_recv() {
            if let Event::Delta(d) = ev {
                streamed.push_str(&d);
            }
        }
        assert_eq!(streamed, expected);
    }

    /// The MMM proof: with the detok tokenizer gate shut (decode
    /// blocked indefinitely), the engine still steps request A to
    /// completion and frees the only scheduler slot, so request B is
    /// admitted (its `Started`/`200`) while detokenization is stuck.
    /// The old synchronous loop could not admit B here.
    #[tokio::test]
    async fn batched_engine_keeps_stepping_while_detok_blocked() {
        let control = DetokControl::new(false);
        let harness = make_batched_harness_with(
            FakeBatchBackend::default(),
            controlled(&control),
            1,
            ServeConfig {
                max_batch: 2,
                max_queued: 4,
                ..ServeConfig::default()
            },
        );
        let first = post(&harness, chat_body(r#","stream":true"#)).await;
        assert_eq!(first.status(), StatusCode::OK);
        // Wait until the detok thread is actually blocked in decode.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while control.decode_started.load(Ordering::Relaxed) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "detok never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // One scheduler slot: B can only be admitted if A finished
        // generating while its detokenization was still blocked.
        let second = tokio::time::timeout(
            Duration::from_secs(10),
            post(&harness, chat_body(r#","stream":true"#)),
        )
        .await
        .expect(
            "second request not admitted while detok blocked; engine is stalling on the tokenizer",
        );
        assert_eq!(second.status(), StatusCode::OK);
        control.release_gate();
        let first_text = sse_text(&text(first).await);
        let second_text = sse_text(&text(second).await);
        assert!(!first_text.is_empty());
        assert_eq!(first_text, second_text, "same prompt, same streamed text");
        assert!(!harness._worker.is_dead());
    }

    /// Slow (lagging, not blocked) detokenization with MTP rounds:
    /// concurrent streamed text and usage equal the sequential run.
    #[tokio::test]
    async fn batched_slow_detok_concurrent_text_and_usage_match_sequential() {
        let control = DetokControl::new(true);
        control.set_delay(Duration::from_millis(25));
        let harness = make_batched_harness_with(
            FakeBatchBackend {
                mtp: 2,
                ..FakeBatchBackend::default()
            },
            controlled(&control),
            3,
            ServeConfig {
                max_batch: 3,
                ..ServeConfig::default()
            },
        );
        let contents = ["alpha prompt", "bravo prompt", "charlie prompt"];
        let mut sequential = Vec::new();
        for content in contents {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(value["usage"]["completion_tokens"], 4);
            sequential.push(value["choices"][0]["message"]["content"].clone());
        }
        let (a, b, c) = tokio::join!(
            post(&harness, chat_body_for(contents[0], "")),
            post(&harness, chat_body_for(contents[1], "")),
            post(&harness, chat_body_for(contents[2], "")),
        );
        for (response, expected) in [a, b, c].into_iter().zip(&sequential) {
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(&value["choices"][0]["message"]["content"], expected);
            assert_eq!(value["usage"]["completion_tokens"], 4);
        }
    }

    /// A decode failure for one request's tokens fails only that
    /// request; its slot frees and the server stays alive.
    #[tokio::test]
    async fn batched_detok_error_fails_only_that_request() {
        let control = DetokControl::new(true);
        let harness = make_batched_harness_with(
            FakeBatchBackend::default(),
            controlled(&control),
            2,
            ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            },
        );
        let mut texts = Vec::new();
        for content in ["alpha prompt", "bravo prompt"] {
            let response = post(&harness, chat_body_for(content, "")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
            texts.push(
                value["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            );
        }
        let fail_byte = texts[0]
            .bytes()
            .find(|byte| !texts[1].bytes().any(|other| other == *byte))
            .expect("replies share every byte; pick other prompts");
        control.set_fail_token(Some(i32::from(fail_byte)));
        let (failing, surviving) = tokio::join!(
            post(&harness, chat_body_for("alpha prompt", "")),
            post(&harness, chat_body_for("bravo prompt", "")),
        );
        // Detokenize failure after Started: same status as the
        // synchronous path (helper error -> 400).
        assert_eq!(failing.status(), StatusCode::BAD_REQUEST);
        text(failing).await;
        assert_eq!(surviving.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(surviving).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], texts[1]);
        assert!(!harness._worker.is_dead());
        // The failed request's slot came back: it succeeds once the
        // tokenizer stops failing.
        control.set_fail_token(None);
        let response = post(&harness, chat_body_for("alpha prompt", "")).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], texts[0]);
    }

    /// A `BatchedEngine` that emits one `X` token per step for every
    /// active request and never finishes any of them, recording every
    /// `cancel(id)` the worker loop makes. A request on it can only
    /// leave the engine through a cancel, which is what lets the
    /// tests below tell the detok-notice and cancel-flag sweeps apart.
    struct NeverFinishEngine {
        active: Vec<u64>,
        cancelled: Arc<std::sync::Mutex<Vec<u64>>>,
        fail_cancel: bool,
        emit: Option<Arc<AtomicBool>>,
    }

    impl BatchedEngine for NeverFinishEngine {
        fn validate(&self, _prompt_tokens: usize, _max_tokens: usize) -> Result<(), ApiError> {
            Ok(())
        }

        fn capacity(&self) -> usize {
            4usize.saturating_sub(self.active.len())
        }

        fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError> {
            self.active.push(request.id);
            Ok(0)
        }

        fn submit_group(
            &mut self,
            members: Vec<GroupMember>,
            _shared_prefixes: &[usize],
        ) -> Result<(), ApiError> {
            self.active.extend(members.iter().map(|member| member.id));
            Ok(())
        }

        fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
            self.cancelled.lock().unwrap().push(id);
            if self.fail_cancel {
                return Err(ApiError::internal("fake cancel failure"));
            }
            self.active.retain(|active| *active != id);
            Ok(())
        }

        fn is_idle(&self) -> bool {
            self.active.is_empty()
        }

        fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
            std::thread::sleep(Duration::from_millis(2));
            if self
                .emit
                .as_ref()
                .is_some_and(|emit| !emit.load(Ordering::Relaxed))
            {
                return Ok(());
            }
            for id in &self.active {
                events.push(BatchEvent::Token {
                    id: *id,
                    token: i32::from(b'X'),
                });
            }
            Ok(())
        }
    }

    /// Runs `run_batched_loop` directly (no HTTP layer, so no
    /// client-disconnect lease can trip the job's cancel flag) over a
    /// `NeverFinishEngine`. The loop thread drops the detok sender
    /// when it returns, so join it before the detok thread.
    fn spawn_batched_loop_direct(
        engine: NeverFinishEngine,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
    ) -> (
        Arc<WakingSender<Job>>,
        std::thread::JoinHandle<bool>,
        std::thread::JoinHandle<()>,
    ) {
        spawn_batched_loop_over(engine, detok_tokenizer, GROUP_WAIT)
    }

    fn spawn_batched_loop_over(
        engine: impl BatchedEngine + Send + 'static,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
        group_wait: Duration,
    ) -> (
        Arc<WakingSender<Job>>,
        std::thread::JoinHandle<bool>,
        std::thread::JoinHandle<()>,
    ) {
        spawn_batched_loop_with_encoder(
            engine,
            Box::new(MockTokenizer::default()),
            detok_tokenizer,
            group_wait,
        )
    }

    fn spawn_batched_loop_with_encoder(
        engine: impl BatchedEngine + Send + 'static,
        tokenizer: Box<dyn Tokenizer + Send>,
        detok_tokenizer: Box<dyn Tokenizer + Send>,
        group_wait: Duration,
    ) -> (
        Arc<WakingSender<Job>>,
        std::thread::JoinHandle<bool>,
        std::thread::JoinHandle<()>,
    ) {
        let (wake, wakes) = std_mpsc::sync_channel(1);
        let wake = WakeOnDrop(wake);
        let (detok_tx, mut notice_rx, detok_thread) =
            spawn_detok_thread(detok_tokenizer, Some(wake.clone()));
        let encoder = PromptEncoder::spawn(tokenizer, wake.clone());
        let (tx, jobs_rx) = mpsc::unbounded_channel::<Job>();
        let jobs = Arc::new(WakingSender {
            tx,
            wake: Some(wake),
        });
        let loop_thread = std::thread::spawn(move || {
            let mut engine = engine;
            let fatal = run_batched_loop(
                jobs_rx,
                wakes,
                &mut engine,
                encoder,
                &detok_tx,
                &mut notice_rx,
                group_wait,
            );
            drop(detok_tx);
            fatal
        });
        (jobs, loop_thread, detok_thread)
    }

    fn direct_job(cancel: Arc<AtomicBool>) -> (Job, mpsc::UnboundedReceiver<Event>) {
        direct_job_with(cancel, chat_body(""))
    }

    fn direct_job_with(
        cancel: Arc<AtomicBool>,
        body: Bytes,
    ) -> (Job, mpsc::UnboundedReceiver<Event>) {
        let (events, rx) = mpsc::unbounded_channel();
        let request = parse_chat_request(
            &body,
            "qwen3.8-flash-next",
            256,
            crate::executor::DEFAULT_MAX_CONTEXT,
            SamplingPolicy::GreedyOnly,
            false,
        )
        .unwrap();
        (
            Job {
                request,
                events,
                cancel,
                _inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
                tokenize_only: false,
                reply_format: ReplyFormat::Qwen,
            },
            rx,
        )
    }

    /// The detok notice frees the engine slot: the request's decode
    /// fails, it can never finish on its own (the fake engine emits
    /// forever), and its cancel flag is never set by the client, so
    /// the notice sweep's `engine.cancel` is the only way it leaves
    /// the engine. An ignored notice (mutation M2) leaves the
    /// recorded cancels empty and the request stepping forever.
    #[test]
    fn detok_notice_cancels_never_finishing_request_after_decode_failure() {
        let control = DetokControl::new(true);
        control.set_fail_token(Some(i32::from(b'X')));
        let cancelled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let engine = NeverFinishEngine {
            active: Vec::new(),
            cancelled: Arc::clone(&cancelled),
            fail_cancel: false,
            emit: None,
        };
        let (jobs, loop_thread, detok_thread) =
            spawn_batched_loop_direct(engine, controlled(&control));
        let cancel = Arc::new(AtomicBool::new(false));
        let (job, mut events) = direct_job(Arc::clone(&cancel));
        jobs.send(job).unwrap();
        match events.blocking_recv() {
            Some(Event::Started { .. }) => {}
            _ => panic!("expected Started"),
        }
        match events.blocking_recv() {
            Some(Event::Failed(error)) => {
                assert!(error.message.contains("detokenization failed"), "{error}");
            }
            _ => panic!("expected Failed after the decode failure"),
        }
        // Only the notice sweep can cancel this request now.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut noticed = Vec::new();
        while Instant::now() < deadline {
            noticed = cancelled.lock().unwrap().clone();
            if !noticed.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // Cleanup that also works if the notice was ignored: trip the
        // cancel flag so the loop can exit once the job channel closes.
        cancel.store(true, Ordering::Relaxed);
        drop(jobs);
        let fatal = loop_thread.join().unwrap();
        detok_thread.join().unwrap();
        assert_eq!(
            noticed,
            vec![1],
            "detok notice did not free the engine slot via engine.cancel"
        );
        assert!(
            !fatal,
            "a per-request decode failure must not kill the engine"
        );
    }

    /// When `engine.cancel` fails during the cancel-flag sweep, the
    /// removed request is not part of the `actives` handed to
    /// `fail_all`; it must still get a terminal message (`Abort`)
    /// instead of hanging until the detok channel closes.
    #[test]
    fn cancel_sweep_failure_still_aborts_the_removed_request() {
        let cancelled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let engine = NeverFinishEngine {
            active: Vec::new(),
            cancelled: Arc::clone(&cancelled),
            fail_cancel: true,
            emit: None,
        };
        let (jobs, loop_thread, detok_thread) =
            spawn_batched_loop_direct(engine, Box::new(MockTokenizer::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (job, mut events) = direct_job(Arc::clone(&cancel));
        jobs.send(job).unwrap();
        match events.blocking_recv() {
            Some(Event::Started { .. }) => {}
            _ => panic!("expected Started"),
        }
        // Client disconnects; the sweep's engine.cancel then fails.
        cancel.store(true, Ordering::Relaxed);
        let mut saw_aborted = false;
        while let Some(event) = events.blocking_recv() {
            saw_aborted |= matches!(event, Event::Aborted);
        }
        drop(jobs);
        let fatal = loop_thread.join().unwrap();
        detok_thread.join().unwrap();
        assert_eq!(
            *cancelled.lock().unwrap(),
            vec![1],
            "the sweep must attempt engine.cancel"
        );
        assert!(
            saw_aborted,
            "removed request never got a terminal message when engine.cancel failed"
        );
        assert!(fatal, "a cancel failure is fatal to the engine");
    }

    // ---- Start groups, /tokenize, capabilities (Unit FFFF) ----

    fn group_body(content: &str, id: &str, count: usize, index: usize, extra: &str) -> Bytes {
        chat_body_for(
            content,
            &format!(r#","start_group":{{"id":"{id}","count":{count},"index":{index}}}{extra}"#),
        )
    }

    async fn send(
        harness: &Harness,
        method: Method,
        path: &str,
        body: Bytes,
    ) -> (StatusCode, serde_json::Value) {
        let response = http_request(harness, method, path, body).await;
        let status = response.status();
        (status, serde_json::from_str(&text(response).await).unwrap())
    }

    async fn chat_json(harness: &Harness, body: Bytes) -> (StatusCode, serde_json::Value) {
        send(harness, Method::POST, "/v1/chat/completions", body).await
    }

    /// Waits until `count` chat requests have been handed to the worker.
    async fn wait_inflight(harness: &Harness, count: u64) {
        for _ in 0..500 {
            let (_, health) = send(harness, Method::GET, "/health", Bytes::new()).await;
            if health["inflight"] == count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("inflight never reached {count}");
    }

    fn batched_config(max_batch: usize) -> ServeConfig {
        ServeConfig {
            max_batch,
            ..ServeConfig::default()
        }
    }

    struct GatedEncoder {
        entered: Arc<tokio::sync::Notify>,
        release: std_mpsc::Receiver<()>,
    }

    fn gated_encoder() -> (GatedEncoder, Arc<tokio::sync::Notify>, std_mpsc::Sender<()>) {
        let entered = Arc::new(tokio::sync::Notify::new());
        let (release, gate) = std_mpsc::channel();
        let encoder = GatedEncoder {
            entered: entered.clone(),
            release: gate,
        };
        (encoder, entered, release)
    }

    impl Tokenizer for GatedEncoder {
        fn encode_chat(
            &mut self,
            messages: &[crate::serve::openai::Message],
            tools: &[Value],
            kwargs: Option<&Value>,
        ) -> Result<Vec<i64>, TokenizerError> {
            if messages[0].content == "blocked" {
                self.entered.notify_one();
                let _ = self.release.recv();
                return Err(TokenizerError::helper("prompt rejected after the gate"));
            }
            assert_ne!(messages[0].content, "panic", "test encoder panic");
            MockTokenizer::default().encode_chat(messages, tools, kwargs)
        }

        fn decode(&mut self, _ids: &[i32]) -> Result<String, TokenizerError> {
            panic!("the prompt encoder never decodes")
        }
    }

    fn make_encoder_harness(
        engine: impl BatchedEngine + Send + 'static,
        encoder: GatedEncoder,
        config: ServeConfig,
    ) -> Harness {
        let worker = spawn_worker_batched(move || {
            Ok((
                Box::new(engine) as Box<dyn BatchedEngine>,
                Box::new(encoder) as Box<dyn Tokenizer + Send>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        Harness {
            server,
            _worker: worker,
        }
    }

    async fn wait_for_encode(entered: &tokio::sync::Notify) {
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("competing prompt did not reach the encoder");
    }

    async fn active_stream_during_prompt_encode(path: &str, body: Bytes) {
        let (encoder, entered, release) = gated_encoder();
        let (mut engine, _) = never_finish_engine();
        let emit = Arc::new(AtomicBool::new(false));
        engine.emit = Some(emit.clone());
        let harness = make_encoder_harness(engine, encoder, batched_config(4));
        let active = post(&harness, chat_body_for("running", r#","stream":true"#)).await;
        assert_eq!(active.status(), StatusCode::OK);
        let mut active = active.into_body();
        let competing = send(&harness, Method::POST, path, body);
        let next_delta = async {
            wait_for_encode(&entered).await;
            // There can be no buffered token delta from before the gate closed.
            emit.store(true, Ordering::Relaxed);
            let delta = tokio::time::timeout(Duration::from_millis(500), async {
                while let Some(frame) = active.frame().await {
                    if frame.unwrap().data_ref().is_some_and(|bytes| {
                        String::from_utf8_lossy(bytes).contains(r#""content":"X""#)
                    }) {
                        return true;
                    }
                }
                false
            })
            .await;
            drop(release);
            delta
        };
        let ((status, error), delta) = tokio::join!(competing, next_delta);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("prompt rejected")
        );
        assert_eq!(
            delta,
            Ok(true),
            "{path} must leave active SSE output running"
        );
    }

    #[tokio::test]
    async fn batched_tokenize_keeps_active_stream_running_while_encode_is_blocked() {
        active_stream_during_prompt_encode("/tokenize", chat_body_for("blocked", "")).await;
    }

    #[tokio::test]
    async fn batched_chat_keeps_active_stream_running_while_encode_is_blocked() {
        active_stream_during_prompt_encode(
            "/v1/chat/completions",
            chat_body_for("blocked", r#","stream":true"#),
        )
        .await;
    }

    #[tokio::test]
    async fn batched_group_keeps_active_stream_running_while_encode_is_blocked() {
        active_stream_during_prompt_encode(
            "/v1/chat/completions",
            group_body("blocked", "overlap", 1, 0, r#","stream":true"#),
        )
        .await;
    }

    async fn open_post(harness: &Harness, path: &str, body: Bytes) -> tokio::net::TcpStream {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(harness.server.address)
            .await
            .unwrap();
        let headers = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(headers.as_bytes()).await.unwrap();
        stream.write_all(&body).await.unwrap();
        stream
    }

    #[tokio::test]
    async fn blocked_tokenize_bounds_admission_and_disconnect_releases_capacity() {
        let (encoder, entered, release) = gated_encoder();
        let config = ServeConfig {
            max_queued: 1,
            ..batched_config(2)
        };
        let harness =
            make_encoder_harness(mock_scheduler(FakeBatchBackend::default()), encoder, config);
        let running = open_post(&harness, "/tokenize", chat_body_for("blocked", "")).await;
        wait_for_encode(&entered).await;
        let queued = open_post(&harness, "/tokenize", chat_body_for("abandoned", "")).await;
        wait_inflight(&harness, 2).await;
        let surviving = send(
            &harness,
            Method::POST,
            "/tokenize",
            chat_body_for("next", ""),
        );
        let check = async {
            wait_inflight(&harness, 3).await;
            let retry = http_request(
                &harness,
                Method::POST,
                "/tokenize",
                chat_body_for("overflow", ""),
            )
            .await;
            assert_eq!(retry.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(retry.headers()[hyper::header::RETRY_AFTER], "1");
            drop(queued);
            wait_inflight(&harness, 2).await;
            drop(running);
            wait_inflight(&harness, 1).await;
            // Both reservations came back while the helper still held
            // the first prompt. The result must go to the surviving job.
            drop(release);
        };
        let ((status, payload), ()) = tokio::join!(surviving, check);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(payload["tokens"], json!([257, 110, 101, 120, 116]));
        wait_inflight(&harness, 0).await;
    }

    #[tokio::test]
    async fn blocked_group_member_disconnect_wakes_idle_scheduler() {
        let (encoder, entered, release) = gated_encoder();
        let harness = make_encoder_harness(
            mock_scheduler(FakeBatchBackend::default()),
            encoder,
            batched_config(2),
        );
        let member = open_post(
            &harness,
            "/v1/chat/completions",
            group_body("blocked", "disconnect", 2, 0, ""),
        )
        .await;
        wait_for_encode(&entered).await;
        let peer = post(
            &harness,
            group_body("peer", "disconnect", 2, 1, r#","stream":true"#),
        );
        let disconnect = async {
            wait_inflight(&harness, 2).await;
            // A duplicate must be rejected even while its original is encoding.
            let (status, value) =
                chat_json(&harness, group_body("duplicate", "disconnect", 2, 1, "")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
            assert!(
                value["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("already taken")
            );
            drop(member);
        };
        let (response, ()) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(peer, disconnect)
        })
        .await
        .expect("group peer did not get a response while encoding was blocked");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(text(response).await.contains(MEMBER_GONE));
        wait_inflight(&harness, 0).await;
        drop(release);
    }

    #[tokio::test]
    async fn encoder_exit_wakes_idle_scheduler_and_marks_service_unavailable() {
        let (encoder, _, _release) = gated_encoder();
        let harness = make_encoder_harness(
            mock_scheduler(FakeBatchBackend::default()),
            encoder,
            batched_config(2),
        );
        let (status, value) = tokio::time::timeout(
            Duration::from_secs(2),
            send(
                &harness,
                Method::POST,
                "/tokenize",
                chat_body_for("panic", ""),
            ),
        )
        .await
        .expect("encoder exit left the request hanging");
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{value}");
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let (status, health) = send(&harness, Method::GET, "/health", Bytes::new()).await;
                if status == StatusCode::SERVICE_UNAVAILABLE {
                    assert_eq!(
                        health,
                        json!({"status": "engine_dead", "busy": false, "inflight": 0})
                    );
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("service still reports healthy after its encoder exited");
        let (status, _) = chat_json(&harness, chat_body_for("retry", "")).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn start_group_fields_are_validated() {
        let harness = make_batched_harness(FakeBatchBackend::default(), batched_config(2));
        for extra in [
            r#","start_group":"g""#,
            r#","start_group":{"id":"g"}"#,
            r#","start_group":{"id":"","count":2,"index":0}"#,
            r#","start_group":{"id":7,"count":2,"index":0}"#,
            r#","start_group":{"id":"g","count":2,"index":2}"#,
            r#","start_group":{"id":"g","count":2,"index":-1}"#,
            r#","start_group":{"id":"g","count":0,"index":0}"#,
            r#","shared_prefixes":4"#,
            r#","shared_prefixes":[4,"x"]"#,
            r#","shared_prefixes":[-1]"#,
        ] {
            let (status, value) = chat_json(&harness, chat_body_for("hi", extra)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}: {value}");
        }
        let (status, value) = chat_json(&harness, group_body("hi", "g", 3, 0, "")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            value["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-batch")
        );

        // One member waits; a repeated index and a different count are
        // refused without disturbing it, and the group then completes.
        let first = chat_json(&harness, group_body("hi", "g", 2, 0, ""));
        let rest = async {
            wait_inflight(&harness, 1).await;
            let (status, value) = chat_json(&harness, group_body("yo", "g", 2, 0, "")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(
                value["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("already taken")
            );
            let (status, value) = chat_json(&harness, group_body("yo", "g", 1, 0, "")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(
                value["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("disagrees")
            );
            chat_json(&harness, group_body("yo", "g", 2, 1, "")).await
        };
        let ((first_status, first), (second_status, second)) = tokio::join!(first, rest);
        assert_eq!(
            (first_status, second_status),
            (StatusCode::OK, StatusCode::OK)
        );
        let (_, alone) = chat_json(&harness, chat_body_for("hi", "")).await;
        assert_eq!(
            first["choices"][0]["message"],
            alone["choices"][0]["message"]
        );
        assert_eq!(second["usage"]["prompt_tokens"], 3);
    }

    /// A member refused on arrival (here its prompt leaves no room in
    /// the context) ends its group at once: the waiting member learns
    /// why instead of timing out.
    #[tokio::test]
    async fn rejected_start_group_member_fails_the_group_at_once() {
        let harness = make_batched_harness(FakeBatchBackend::default(), batched_config(3));
        let waiting = chat_json(&harness, group_body("hi", "bad", 3, 0, ""));
        let rejected = async {
            wait_inflight(&harness, 1).await;
            let long = "y".repeat(DEFAULT_MAX_CONTEXT);
            chat_json(&harness, group_body(&long, "bad", 3, 1, "")).await
        };
        let started = Instant::now();
        let ((waiting_status, waiting), (rejected_status, rejected)) =
            tokio::join!(waiting, rejected);
        assert!(started.elapsed() < GROUP_WAIT / 2, "waited for the timeout");
        assert_eq!(
            (waiting_status, rejected_status),
            (StatusCode::BAD_REQUEST, StatusCode::BAD_REQUEST)
        );
        let cause = rejected["error"]["message"].as_str().unwrap();
        assert!(cause.contains("maximum context length"), "{cause}");
        assert_eq!(rejected["error"]["code"], "context_length_exceeded");
        assert_eq!(waiting["error"]["code"], "invalid_request_error");
        // The waiting member's own prompt fits: it gets neither the code
        // nor the sentence a gateway would read as "compact".
        assert_eq!(
            waiting["error"]["message"].as_str().unwrap(),
            r#"start group "bad" failed: member 1's prompt does not fit the context"#
        );
    }

    #[tokio::test]
    async fn tokenize_and_models_expose_the_group_surface() {
        let released = Arc::new(AtomicUsize::new(0));
        let backend = FakeBatchBackend {
            shared_released: Some(Arc::clone(&released)),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(backend, batched_config(2));
        // The lab client's payload: a chat body plus add_generation_prompt.
        let body = chat_body_for("abc", r#","add_generation_prompt":true,"max_tokens":8"#);
        let (status, value) = send(&harness, Method::POST, "/tokenize", body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            value,
            json!({"count": 4, "max_model_len": DEFAULT_MAX_CONTEXT, "tokens": [257, 97, 98, 99]})
        );
        let (status, _) = send(&harness, Method::POST, "/tokenize", Bytes::from("{}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // `max_tokens` above the context is not applied here, and the
        // chat request clamps it.
        let above = format!(r#","max_tokens":{}"#, DEFAULT_MAX_CONTEXT + 1);
        let (status, value) = send(
            &harness,
            Method::POST,
            "/tokenize",
            chat_body_for("abc", &above),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["max_model_len"], DEFAULT_MAX_CONTEXT);
        wait_inflight(&harness, 0).await;
        assert_eq!(released.load(Ordering::Relaxed), 0);
        let (status, _) = chat_json(&harness, chat_body_for("abc", &above)).await;
        assert_eq!(status, StatusCode::OK);
        wait_inflight(&harness, 0).await;
        assert_eq!(released.load(Ordering::Relaxed), 1);
        let (_, models) = send(&harness, Method::GET, "/v1/models", Bytes::new()).await;
        assert_eq!(
            models["data"][0]["capabilities"]["synchronized_start"],
            true
        );

        // The serial server offers neither.
        let serial = make_harness(MockEngine::default(), ServeConfig::default());
        let body = chat_body_for("abc", "");
        let (status, _) = send(&serial, Method::POST, "/tokenize", body).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (_, models) = send(&serial, Method::GET, "/v1/models", Bytes::new()).await;
        assert!(models["data"][0].get("capabilities").is_none());
        let (status, value) = chat_json(&serial, group_body("hi", "g", 2, 0, "")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    }

    /// A client's whole flow: tokenize every branch, hint the common
    /// prefix, start the group. Text and usage equal the same requests
    /// sent one at a time without a group, and the prefix rows were
    /// copied into the other members' slots instead of prefilled again.
    #[tokio::test]
    async fn start_group_text_and_usage_match_sequential_requests() {
        for (mtp, batched_prefill) in [(0, false), (4, true)] {
            let fork_rows = Arc::new(AtomicUsize::new(0));
            let backend = FakeBatchBackend {
                mtp,
                shared_fork_rows: Some(Arc::clone(&fork_rows)),
                ..FakeBatchBackend::default()
            };
            let harness = make_batched_harness_tuned(
                backend,
                Box::new(MockTokenizer::default()),
                3,
                4,
                batched_prefill,
                batched_config(3),
            );
            let contents = [
                "one shared document; task a",
                "one shared document; task bb",
                "one shared document; task ccc",
            ];
            let mut sequential = Vec::new();
            let mut tokens = Vec::new();
            for content in contents {
                let (status, value) = chat_json(&harness, chat_body_for(content, "")).await;
                assert_eq!(status, StatusCode::OK);
                sequential.push(value);
                let body = chat_body_for(content, "");
                let (_, value) = send(&harness, Method::POST, "/tokenize", body).await;
                tokens.push(value["tokens"].as_array().unwrap().clone());
            }
            let common = (0..tokens[0].len())
                .take_while(|at| tokens.iter().all(|ids| ids.get(*at) == tokens[0].get(*at)))
                .count();
            assert_eq!(common, 1 + "one shared document; task ".len());
            assert_eq!(fork_rows.load(Ordering::Relaxed), 0);

            let extra = format!(r#","shared_prefixes":[{common}]"#);
            let streamed = post(
                &harness,
                group_body(
                    contents[2],
                    "run",
                    3,
                    2,
                    &format!(r#"{extra},"stream":true,"stream_options":{{"include_usage":true}}"#),
                ),
            );
            let (a, b, c) = tokio::join!(
                chat_json(&harness, group_body(contents[0], "run", 3, 0, &extra)),
                chat_json(&harness, group_body(contents[1], "run", 3, 1, &extra)),
                streamed,
            );
            for ((status, value), expected) in [a, b].into_iter().zip(&sequential) {
                assert_eq!(status, StatusCode::OK, "{value}");
                assert_eq!(value["choices"], expected["choices"], "mtp={mtp}");
                assert_eq!(value["usage"], expected["usage"], "mtp={mtp}");
            }
            assert_eq!(c.status(), StatusCode::OK);
            let body = text(c).await;
            assert_eq!(
                sse_text(&body),
                sequential[2]["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
            );
            let payloads = sse_payloads(&body);
            let usage: serde_json::Value =
                serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
            assert_eq!(usage["usage"], sequential[2]["usage"]);
            // 27 common tokens: cut at 26, on the grid of 4 that is 24.
            assert_eq!(fork_rows.load(Ordering::Relaxed), 2 * 24, "mtp={mtp}");
        }
    }

    #[tokio::test]
    async fn group_prefix_cache_usage_reports_only_rows_reused_from_an_earlier_group() {
        let harness = make_cached_harness(
            FakeBatchBackend {
                mtp: 4,
                prefill_overlap: true,
                slot_limit: 5,
                ..FakeBatchBackend::default()
            },
            2,
            true,
        );
        let mut choices = None;
        for (id, expect) in [("cold", 0), ("warm", 20)] {
            let extra = r#","shared_prefixes":[21]"#;
            let (a, b, c) = tokio::join!(
                chat_json(
                    &harness,
                    group_body("abcdefghijklmnopqrsta", id, 3, 0, extra)
                ),
                chat_json(
                    &harness,
                    group_body("abcdefghijklmnopqrstbb", id, 3, 1, extra)
                ),
                post(
                    &harness,
                    group_body(
                        "abcdefghijklmnopqrstccc",
                        id,
                        3,
                        2,
                        &format!(
                            r#"{extra},"stream":true,"stream_options":{{"include_usage":true}}"#
                        ),
                    ),
                ),
            );
            assert_eq!(a.0, StatusCode::OK);
            assert_eq!(b.0, StatusCode::OK);
            assert_eq!(c.status(), StatusCode::OK);
            let body = text(c).await;
            let payloads = sse_payloads(&body);
            let stream_usage: serde_json::Value =
                serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
            let usage = [&a.1["usage"], &b.1["usage"], &stream_usage["usage"]];
            for (usage, prompt_tokens) in usage.into_iter().zip([22, 23, 24]) {
                assert_eq!(usage["prompt_tokens"], prompt_tokens);
                assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], expect);
            }
            let replies = (
                a.1["choices"].clone(),
                b.1["choices"].clone(),
                sse_text(&body),
            );
            if let Some(cold_replies) = &choices {
                assert_eq!(&replies, cold_replies);
            } else {
                choices = Some(replies);
            }
        }
    }

    /// A complete group is not admitted into fewer slots than it has
    /// members: it waits for the running request and then runs whole.
    /// (Admitting it early is a scheduler error, which kills the worker.)
    #[tokio::test]
    async fn start_group_waits_until_all_its_slots_are_free() {
        let backend = FakeBatchBackend {
            decode_delay: Duration::from_millis(25),
            ..FakeBatchBackend::default()
        };
        let harness = make_batched_harness(backend, batched_config(2));
        let running = chat_json(&harness, chat_body_for("running", ""));
        let group = async {
            wait_inflight(&harness, 1).await;
            tokio::join!(
                chat_json(&harness, group_body("left", "pair", 2, 0, "")),
                chat_json(&harness, group_body("right", "pair", 2, 1, "")),
            )
        };
        let ((status, _), (left, right)) = tokio::join!(running, group);
        assert_eq!(status, StatusCode::OK);
        for ((status, value), content) in [(left, "left"), (right, "right")] {
            assert_eq!(status, StatusCode::OK, "{value}");
            let (_, alone) = chat_json(&harness, chat_body_for(content, "")).await;
            assert_eq!(value["choices"], alone["choices"]);
        }
        assert!(!harness._worker.is_dead());
    }

    fn mock_scheduler(backend: FakeBatchBackend) -> impl BatchedEngine + Send + 'static {
        crate::serve::engine::BatchedScheduler::new(
            backend,
            4,
            2,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(MOCK_EOS)],
        )
    }

    struct PauseAfterGroup<E> {
        engine: E,
        group_submitted: bool,
        gate: Option<std_mpsc::Receiver<()>>,
    }

    impl<E: BatchedEngine> BatchedEngine for PauseAfterGroup<E> {
        fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
            self.engine.validate(prompt_tokens, max_tokens)
        }

        fn capacity(&self) -> usize {
            self.engine.capacity()
        }

        fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError> {
            self.engine.submit_request(request)
        }

        fn submit_group(
            &mut self,
            members: Vec<GroupMember>,
            shared_prefixes: &[usize],
        ) -> Result<(), ApiError> {
            self.engine.submit_group(members, shared_prefixes)?;
            self.group_submitted = true;
            Ok(())
        }

        fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
            self.engine.cancel(id)
        }

        fn is_idle(&self) -> bool {
            self.engine.is_idle()
        }

        fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
            if self.group_submitted
                && let Some(gate) = self.gate.take()
            {
                let _ = gate.recv();
                // Give the HTTP scheduler another cancellation sweep
                // before allowing the engine to advance the group.
                return Ok(());
            }
            self.engine.step(events)
        }
    }

    /// The next event, or `None` once the worker has dropped the job.
    /// Panics after 5 s, so a request that is never answered fails its
    /// test instead of hanging the suite.
    fn next_event(events: &mut mpsc::UnboundedReceiver<Event>) -> Option<Event> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match events.try_recv() {
                Ok(event) => return Some(event),
                Err(mpsc::error::TryRecvError::Disconnected) => return None,
                Err(mpsc::error::TryRecvError::Empty) => {
                    assert!(Instant::now() < deadline, "no event within 5 s");
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        }
    }

    fn drain(mut events: mpsc::UnboundedReceiver<Event>) -> Vec<Event> {
        std::iter::from_fn(|| next_event(&mut events)).collect()
    }

    fn live() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    fn never_finish_engine() -> (NeverFinishEngine, Arc<std::sync::Mutex<Vec<u64>>>) {
        let cancelled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let engine = NeverFinishEngine {
            active: Vec::new(),
            cancelled: Arc::clone(&cancelled),
            fail_cancel: false,
            emit: None,
        };
        (engine, cancelled)
    }

    #[test]
    fn group_cancelled_at_submission_fails_every_member_before_headers() {
        let mut engine = mock_scheduler(FakeBatchBackend::default());
        let (detok, _detok_rx) = std_mpsc::channel();
        let cancel = live();
        let mut members = Vec::new();
        let mut replies = Vec::new();
        for index in 0..2 {
            let (job, reply) = direct_job_with(
                if index == 1 { cancel.clone() } else { live() },
                group_body("prompt", "cancel-before-submit", 2, index, ""),
            );
            members.push(EncodedJob {
                job,
                prompt_ids: vec![1, 2, 3],
                started: Instant::now(),
            });
            replies.push(reply);
        }
        let initial_capacity = engine.capacity();
        cancel.store(true, Ordering::Relaxed);
        let result = admit_group(members, &mut 1, &mut engine, &detok).unwrap();
        assert!(result.is_empty());
        assert_eq!(engine.capacity(), initial_capacity);
        for mut reply in replies {
            assert!(
                matches!(next_event(&mut reply), Some(Event::Failed(e)) if e.status == 400 && e.message == MEMBER_GONE)
            );
        }
    }

    #[test]
    fn failed_encoder_reports_unavailable_to_every_accepted_job() {
        let mut engine = mock_scheduler(FakeBatchBackend::default());
        let (sender, inbox) = mpsc::unbounded_channel::<Job>();
        let (_wake, wakes) = std_mpsc::sync_channel(1);
        let (detok, _detok_rx) = std_mpsc::channel();
        let (_notice_tx, mut notices) = mpsc::unbounded_channel();
        let (inputs, _worker) = std_mpsc::sync_channel(1);
        let (completed, outputs) = std_mpsc::sync_channel(1);
        drop(completed);
        let encoder = PromptEncoder {
            inputs,
            outputs,
            pending: VecDeque::new(),
            max_inflight: 1,
        };
        let mut replies = Vec::new();
        for _ in 0..=JOBS_PER_STEP {
            let (job, reply) = direct_job(live());
            sender.send(job).unwrap();
            replies.push(reply);
        }
        assert!(run_batched_loop(
            inbox,
            wakes,
            &mut engine,
            encoder,
            &detok,
            &mut notices,
            GROUP_WAIT
        ));
        for mut reply in replies {
            assert!(
                matches!(next_event(&mut reply), Some(Event::Failed(e)) if e.status == 503 && e.message == encoder_gone().message)
            );
        }
    }

    #[tokio::test]
    async fn disconnected_waiter_frees_queue_place_while_all_slots_are_busy() {
        use tokio::io::AsyncWriteExt;

        let (engine, cancelled) = never_finish_engine();
        let worker = spawn_worker_batched(move || {
            Ok((
                Box::new(engine),
                Box::new(MockTokenizer::default()),
                Box::new(MockTokenizer::default()),
            ))
        })
        .unwrap();
        let config = ServeConfig {
            max_batch: 4,
            max_queued: 1,
            ..ServeConfig::default()
        };
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        let harness = Harness {
            server,
            _worker: worker,
        };
        let mut running = Vec::new();
        for _ in 0..4 {
            let response = post(&harness, chat_body(r#","stream":true"#)).await;
            assert_eq!(response.status(), StatusCode::OK);
            running.push(response);
        }

        // Close a real connection while it is still waiting for response headers.
        let addr = harness.server.address;
        let mut waiting = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = chat_body("");
        let headers = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        waiting.write_all(headers.as_bytes()).await.unwrap();
        waiting.write_all(&body).await.unwrap();
        wait_inflight(&harness, 5).await;
        assert_eq!(
            post(&harness, chat_body("")).await.status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        drop(waiting);
        wait_inflight(&harness, 4).await;

        let replacement = post(&harness, chat_body(r#","stream":true"#));
        tokio::pin!(replacement);
        tokio::select! {
            reply = &mut replacement => panic!("waiter received {} with all slots occupied", reply.status()),
            () = wait_inflight(&harness, 5) => {}
        }
        assert!(cancelled.lock().unwrap().is_empty());
        drop(running.pop());
        let reply = tokio::time::timeout(Duration::from_secs(5), replacement)
            .await
            .expect("replacement should start when one running client leaves");
        assert_eq!(reply.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn group_deadline_expires_during_encode_and_stale_result_ignores_retry() {
        let (encoder, entered, release) = gated_encoder();
        let wait = Duration::from_millis(150);
        let (jobs, loop_thread, detok_thread) = spawn_batched_loop_with_encoder(
            mock_scheduler(FakeBatchBackend::default()),
            Box::new(encoder),
            Box::new(MockTokenizer::default()),
            wait,
        );
        let (job, mut expired) = direct_job_with(live(), group_body("blocked", "retry", 2, 0, ""));
        jobs.send(job).unwrap();
        wait_for_encode(&entered).await;
        let event = tokio::time::timeout(Duration::from_secs(2), expired.recv())
            .await
            .expect("group deadline waited on the encoder");
        match event {
            Some(Event::Failed(error)) => assert!(error.message.contains("timed out: 1 of 2")),
            _ => panic!("expected the incomplete group to expire"),
        }
        let retries: Vec<_> = [0, 1]
            .map(|index| {
                let (job, events) =
                    direct_job_with(live(), group_body("retry prompt", "retry", 2, index, ""));
                jobs.send(job).unwrap();
                events
            })
            .into();
        let (duplicate, mut duplicate_events) =
            direct_job_with(live(), group_body("duplicate", "retry", 2, 1, ""));
        jobs.send(duplicate).unwrap();
        assert!(matches!(
            next_event(&mut duplicate_events),
            Some(Event::Failed(error)) if error.message.contains("already taken")
        ));
        // All members arrived before the deadline. The retry stays
        // queued even when the helper takes longer than that deadline.
        tokio::time::sleep(2 * wait).await;
        drop(release);
        for events in retries {
            let events = drain(events);
            assert!(matches!(
                events.first(),
                Some(Event::Started { prompt_tokens: 13 })
            ));
            assert!(matches!(events.last(), Some(Event::Finished { .. })));
        }
        drop(jobs);
        assert!(!loop_thread.join().unwrap());
        detok_thread.join().unwrap();
    }

    /// A group still incomplete after the wait fails every member that
    /// did arrive. A member whose client left takes its group with it;
    /// one that arrives afterwards starts the group anew. The worker
    /// goes on serving.
    #[test]
    fn incomplete_start_group_times_out_and_the_worker_keeps_serving() {
        let wait = Duration::from_millis(60);
        let (jobs, loop_thread, detok_thread) = spawn_batched_loop_over(
            mock_scheduler(FakeBatchBackend::default()),
            Box::new(MockTokenizer::default()),
            wait,
        );
        let started = Instant::now();
        let (job, first) = direct_job_with(live(), group_body("hi", "late", 3, 0, ""));
        jobs.send(job).unwrap();
        let (job, second) = direct_job_with(live(), group_body("yo", "late", 3, 2, ""));
        jobs.send(job).unwrap();
        for events in [first, second] {
            match drain(events).as_slice() {
                [Event::Failed(error)] => {
                    assert_eq!(error.status, 400);
                    assert!(error.message.contains("timed out: 2 of 3"), "{error}");
                }
                _ => panic!("expected one failure per waiting member"),
            }
        }
        assert!(started.elapsed() >= wait);

        let (job, gone) = direct_job_with(
            Arc::new(AtomicBool::new(true)),
            group_body("hi", "left", 2, 0, ""),
        );
        jobs.send(job).unwrap();
        let (job, stayed) = direct_job_with(live(), group_body("yo", "left", 2, 1, ""));
        jobs.send(job).unwrap();
        for (events, expected) in [(gone, "disconnected"), (stayed, "timed out: 1 of 2")] {
            match drain(events).as_slice() {
                [Event::Failed(error)] => assert!(error.message.contains(expected), "{error}"),
                _ => panic!("expected one failure per member"),
            }
        }

        let (job, events) = direct_job(live());
        jobs.send(job).unwrap();
        let events = drain(events);
        assert!(matches!(events.first(), Some(Event::Started { .. })));
        assert!(matches!(events.last(), Some(Event::Finished { .. })));
        drop(jobs);
        assert!(!loop_thread.join().unwrap());
        detok_thread.join().unwrap();
    }

    /// A complete group whose clients have all gone must not keep its
    /// place at the head of the queue while it waits for slots: the
    /// request behind it is admitted beside the one still running, and
    /// the group's id is free for a retry.
    #[test]
    fn dead_start_group_leaves_the_queue_and_frees_its_id() {
        let (engine, cancelled) = never_finish_engine();
        let (jobs, loop_thread, detok_thread) = spawn_batched_loop_over(
            engine,
            Box::new(MockTokenizer::default()),
            Duration::from_millis(60),
        );
        let running = live();
        let (job, mut running_events) = direct_job(Arc::clone(&running));
        jobs.send(job).unwrap();
        assert!(matches!(
            next_event(&mut running_events),
            Some(Event::Started { .. })
        ));
        // Four members need all four slots; one is taken.
        let clients: Vec<_> = (0..4)
            .map(|index| {
                let cancel = live();
                let (job, events) =
                    direct_job_with(Arc::clone(&cancel), group_body("hi", "g", 4, index, ""));
                jobs.send(job).unwrap();
                (cancel, events)
            })
            .collect();
        let single = live();
        let (job, mut single_events) = direct_job(Arc::clone(&single));
        jobs.send(job).unwrap();
        // The channel is FIFO, so the probe's reply means all four are
        // parked as one complete group before any client leaves.
        let (mut probe, mut probe_events) = direct_job(live());
        probe.tokenize_only = true;
        jobs.send(probe).unwrap();
        assert!(matches!(
            next_event(&mut probe_events),
            Some(Event::Tokenized(_))
        ));
        assert!(
            single_events.try_recv().is_err(),
            "the later chat bypassed a complete group"
        );
        clients[3].0.store(true, Ordering::Relaxed);
        for (_, events) in clients {
            match drain(events).as_slice() {
                [Event::Failed(error)] => {
                    assert_eq!((error.status, error.message.as_str()), (400, MEMBER_GONE))
                }
                _ => panic!("expected one failure per member"),
            }
        }
        assert!(matches!(
            next_event(&mut single_events),
            Some(Event::Started { .. })
        ));
        assert!(cancelled.lock().unwrap().is_empty(), "nothing has left");
        // The retry is taken as a new group's member: it waits for the
        // rest instead of finding its index taken.
        let (job, retry) = direct_job_with(live(), group_body("hi", "g", 4, 0, ""));
        jobs.send(job).unwrap();
        match drain(retry).as_slice() {
            [Event::Failed(error)] => {
                assert!(error.message.contains("timed out: 1 of 4"), "{error}")
            }
            _ => panic!("expected the retry to wait for its group"),
        }
        running.store(true, Ordering::Relaxed);
        single.store(true, Ordering::Relaxed);
        drop(jobs);
        assert!(!loop_thread.join().unwrap());
        detok_thread.join().unwrap();
    }

    #[test]
    fn start_group_is_admitted_in_index_order_whatever_the_arrival_order() {
        let (mut engine, _) = never_finish_engine();
        let (detok, _detok_rx) = std_mpsc::channel();
        let cancels: Vec<_> = (0..3).map(|_| live()).collect();
        let members = [2, 0, 1]
            .map(|index| {
                let (job, _) = direct_job_with(
                    Arc::clone(&cancels[index]),
                    group_body("hi", "g", 3, index, ""),
                );
                EncodedJob {
                    job,
                    prompt_ids: vec![1, 2, 3],
                    started: Instant::now(),
                }
            })
            .into_iter()
            .collect();
        let mut next_id = 7;
        let actives = admit_group(members, &mut next_id, &mut engine, &detok).unwrap();
        assert_eq!(
            actives.iter().map(|active| active.id).collect::<Vec<_>>(),
            [7, 8, 9]
        );
        for (active, cancel) in actives.iter().zip(&cancels) {
            assert!(Arc::ptr_eq(&active.cancel, cancel));
        }
    }

    /// The wait bounds how long a group may stay incomplete, not how
    /// long a complete one may queue for its slots.
    #[test]
    fn complete_start_group_outwaits_the_member_timeout() {
        let wait = Duration::from_millis(100);
        let (engine, _) = never_finish_engine();
        let (jobs, loop_thread, detok_thread) =
            spawn_batched_loop_over(engine, Box::new(MockTokenizer::default()), wait);
        let running = live();
        let (job, mut running_events) = direct_job(Arc::clone(&running));
        jobs.send(job).unwrap();
        assert!(matches!(
            next_event(&mut running_events),
            Some(Event::Started { .. })
        ));
        let mut members: Vec<_> = (0..4)
            .map(|index| {
                let cancel = live();
                let (job, events) =
                    direct_job_with(Arc::clone(&cancel), group_body("hi", "g", 4, index, ""));
                jobs.send(job).unwrap();
                (cancel, events)
            })
            .collect();
        std::thread::sleep(3 * wait);
        for (_, events) in &mut members {
            assert!(
                events.try_recv().is_err(),
                "the group must still be waiting"
            );
        }
        running.store(true, Ordering::Relaxed);
        for (cancel, events) in &mut members {
            assert!(matches!(next_event(events), Some(Event::Started { .. })));
            cancel.store(true, Ordering::Relaxed);
        }
        drop(jobs);
        assert!(!loop_thread.join().unwrap());
        detok_thread.join().unwrap();
    }

    /// After admission a member's disconnect still fails its group, and
    /// the others are told so with the same 400 as before admission.
    #[test]
    fn start_group_peer_disconnect_after_admission_is_a_400() {
        let (release, gate) = std_mpsc::channel();
        let engine = PauseAfterGroup {
            engine: mock_scheduler(FakeBatchBackend::default()),
            group_submitted: false,
            gate: Some(gate),
        };
        let (jobs, loop_thread, detok_thread) =
            spawn_batched_loop_over(engine, Box::new(MockTokenizer::default()), GROUP_WAIT);
        let (job, mut running) = direct_job(live());
        jobs.send(job).unwrap();
        assert!(matches!(
            next_event(&mut running),
            Some(Event::Started { .. })
        ));
        let hint = r#","shared_prefixes":[7]"#;
        let leaving = live();
        let (job, _left) = direct_job_with(
            Arc::clone(&leaving),
            group_body("shared a", "run", 2, 0, hint),
        );
        jobs.send(job).unwrap();
        let (job, mut stayed) = direct_job_with(live(), group_body("shared b", "run", 2, 1, hint));
        jobs.send(job).unwrap();
        assert!(matches!(
            next_event(&mut stayed),
            Some(Event::Started { .. })
        ));
        leaving.store(true, Ordering::Relaxed);
        drop(release);
        match drain(stayed).as_slice() {
            [Event::Failed(error)] => {
                assert_eq!((error.status, error.message.as_str()), (400, MEMBER_GONE))
            }
            _ => panic!("expected the peer's disconnect to fail the member"),
        }
        assert!(matches!(
            drain(running).last(),
            Some(Event::Finished { .. })
        ));
        drop(jobs);
        assert!(!loop_thread.join().unwrap(), "the engine must survive");
        detok_thread.join().unwrap();
    }

    /// A group the scheduler fails before decode (here its fork fails)
    /// ends every member with an error after `Started`, and the engine
    /// stays alive for the next request.
    #[test]
    fn failed_start_group_reaches_every_member_and_spares_the_engine() {
        let backend = FakeBatchBackend {
            fail_fork_on_call: Some(1),
            ..FakeBatchBackend::default()
        };
        let (jobs, loop_thread, detok_thread) = spawn_batched_loop_over(
            mock_scheduler(backend),
            Box::new(MockTokenizer::default()),
            GROUP_WAIT,
        );
        let hint = r#","shared_prefixes":[7]"#;
        let (job, first) = direct_job_with(live(), group_body("shared a", "run", 2, 0, hint));
        jobs.send(job).unwrap();
        let (job, second) = direct_job_with(live(), group_body("shared b", "run", 2, 1, hint));
        jobs.send(job).unwrap();
        for events in [first, second] {
            match drain(events).as_slice() {
                [Event::Started { prompt_tokens: 9 }, Event::Failed(error)] => {
                    assert_eq!(error.status, 500);
                    assert!(error.message.contains("start group failed"), "{error}");
                }
                _ => panic!("expected Started then Failed for each member"),
            }
        }
        let (job, events) = direct_job(live());
        jobs.send(job).unwrap();
        assert!(matches!(drain(events).last(), Some(Event::Finished { .. })));
        drop(jobs);
        assert!(!loop_thread.join().unwrap(), "the engine must survive");
        detok_thread.join().unwrap();
    }

    // ---- Tools, tool calls and the max_tokens clamp (Unit KKKK) ----

    /// What each `encode_chat` received (`[messages, tools]`) and returned.
    type Seen = Arc<std::sync::Mutex<Vec<(Value, Vec<i64>)>>>;

    struct RecordingTokenizer {
        inner: MockTokenizer,
        seen: Seen,
    }

    impl Tokenizer for RecordingTokenizer {
        fn encode_chat(
            &mut self,
            messages: &[crate::serve::openai::Message],
            tools: &[Value],
            chat_template_kwargs: Option<&Value>,
        ) -> Result<Vec<i64>, TokenizerError> {
            let ids = self
                .inner
                .encode_chat(messages, tools, chat_template_kwargs)?;
            let messages: Vec<Value> = messages.iter().map(|m| m.to_json()).collect();
            let mut seen = self.seen.lock().unwrap();
            seen.push((json!([messages, tools]), ids.clone()));
            Ok(ids)
        }

        fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
            self.inner.decode(ids)
        }
    }

    /// Detokenizer for the batched fake, whose reply tokens are a
    /// function of the prompt (three and an EOS for these prompts): the
    /// n-th generated token decodes to the n-th part of a scripted reply.
    struct ScriptedDetok {
        parts: [&'static str; 3],
    }

    impl Tokenizer for ScriptedDetok {
        fn encode_chat(
            &mut self,
            _messages: &[crate::serve::openai::Message],
            _tools: &[Value],
            _chat_template_kwargs: Option<&Value>,
        ) -> Result<Vec<i64>, TokenizerError> {
            Err(TokenizerError::helper("the detokenizer never encodes"))
        }

        fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
            let generated = ids.iter().filter(|id| **id != MOCK_EOS).count();
            // Read as the serial mock reads the script.
            MockTokenizer::default().decode(&mock_reply_ids(&self.parts[..generated].concat()))
        }
    }

    /// A script as the client reads it: each tag token as its text.
    fn plain(script: &str) -> String {
        script.replace('\u{fdd1}', "<")
    }

    /// The serial mock's tokens for a script, a byte or a tag token
    /// each, without the EOS.
    fn serial_ids(script: &str) -> Vec<i32> {
        let mut ids = mock_reply_ids(script);
        ids.pop();
        ids
    }

    /// The serial and the batched server, both replying `parts` joined:
    /// the serial one in engine batches of 4 tokens, the batched one a
    /// part per decode step. A part writes a tag token as decode does,
    /// `\u{fdd1}` for its `<`, and never cuts one; the same tag in plain
    /// characters is text (`mock_reply_ids`).
    fn both_servers(
        parts: [&'static str; 3],
        max_context: usize,
    ) -> Vec<(&'static str, Harness, Seen)> {
        both_servers_thinking(parts, max_context, false)
    }

    /// `both_servers` started with `--thinking on` or `off`.
    fn both_servers_thinking(
        parts: [&'static str; 3],
        max_context: usize,
        thinking: bool,
    ) -> Vec<(&'static str, Harness, Seen)> {
        let recording = |seen: &Seen| RecordingTokenizer {
            inner: MockTokenizer::default(),
            seen: Arc::clone(seen),
        };
        let serial_seen = Seen::default();
        let tokenizer = recording(&serial_seen);
        let engine = MockEngine {
            reply: mock_reply_ids(&parts.concat()),
            max_context,
            ..MockEngine::default()
        };
        let worker = spawn_worker(vec![i64::from(MOCK_EOS)], move || {
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(tokenizer) as Box<dyn Tokenizer>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let config = ServeConfig {
            max_context,
            thinking,
            ..ServeConfig::default()
        };
        let address = "127.0.0.1:0".parse().unwrap();
        let serial = Harness {
            server: Server::start(address, config, &worker).unwrap(),
            _worker: worker,
        };

        let batched_seen = Seen::default();
        let tokenizer = recording(&batched_seen);
        let worker = spawn_worker_batched(move || {
            Ok((
                Box::new(crate::serve::engine::BatchedScheduler::new(
                    FakeBatchBackend::default(),
                    2,
                    2,
                    max_context,
                    vec![i64::from(MOCK_EOS)],
                )) as Box<dyn BatchedEngine>,
                Box::new(tokenizer) as Box<dyn Tokenizer + Send>,
                Box::new(ScriptedDetok { parts }) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let config = ServeConfig {
            max_context,
            max_batch: 2,
            thinking,
            ..ServeConfig::default()
        };
        let batched = Harness {
            server: Server::start(address, config, &worker).unwrap(),
            _worker: worker,
        };
        vec![
            ("serial", serial, serial_seen),
            ("batched", batched, batched_seen),
        ]
    }

    /// A chat body: `messages` plus the fields of `extra`.
    fn request(messages: Value, extra: Value) -> Bytes {
        let mut body = json!({"model": "qwen3.8-flash-next", "messages": messages});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        Bytes::from(body.to_string())
    }

    fn user_hi() -> Value {
        json!([{"role": "user", "content": "hi"}])
    }

    fn weather_tools() -> Value {
        json!([{"type": "function", "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        }}])
    }

    /// Text, then one call; cut before the block and inside it.
    const CALL_REPLY: [&str; 3] = [
        "Checking.\n\n",
        "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOrléans\n</parameter>\n<parameter=days>\n3\n</para",
        "meter>\n</function>\n\u{fdd1}/tool_call>",
    ];

    /// The stream's chunks, after checking it ends with `[DONE]`.
    async fn stream_chunks(harness: &Harness, body: Bytes) -> Vec<Value> {
        let response = post(harness, body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let payloads = sse_payloads(&text(response).await);
        assert_eq!(payloads.last().unwrap(), "[DONE]");
        payloads[..payloads.len() - 1]
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect()
    }

    fn content_deltas(chunks: &[Value]) -> Vec<String> {
        chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .filter(|content| !content.is_empty())
            .map(str::to_owned)
            .collect()
    }

    /// One returned call: OpenAI's shape, `arguments` as JSON text.
    fn assert_weather_call(call: &Value, label: &str) {
        assert_eq!(call["type"], "function", "{label}");
        assert!(call["id"].as_str().unwrap().starts_with("call_"), "{label}");
        assert_eq!(call["function"]["name"], "get_weather", "{label}");
        let arguments = call["function"]["arguments"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}: arguments must be JSON text, got {call}"));
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"city": "Orléans", "days": 3}),
            "{label}"
        );
    }

    #[tokio::test]
    async fn tools_request_returns_tool_calls_non_streaming() {
        for (label, harness, _) in both_servers(CALL_REPLY, DEFAULT_MAX_CONTEXT) {
            let body = request(
                user_hi(),
                json!({"tools": weather_tools(), "max_tokens": 256}),
            );
            let (status, value) = chat_json(&harness, body).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            let choice = &value["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{label}");
            assert_eq!(choice["message"]["content"], "Checking.\n\n", "{label}");
            let calls = choice["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{label}");
            assert_weather_call(&calls[0], label);
            assert!(value["usage"]["completion_tokens"].as_u64().unwrap() > 0);
            assert_eq!(
                value["usage"]["prompt_tokens_details"],
                json!({"cached_tokens": 0}),
                "{label}"
            );
            // A start-group member is answered the same way.
            if label == "batched" {
                let grouped = json!({"tools": weather_tools(), "max_tokens": 256,
                    "start_group": {"id": "g", "count": 1, "index": 0}});
                let (_, member) = chat_json(&harness, request(user_hi(), grouped)).await;
                assert_eq!(member["choices"][0]["finish_reason"], "tool_calls");
                assert_weather_call(&member["choices"][0]["message"]["tool_calls"][0], "group");
            }
        }
    }

    #[tokio::test]
    async fn tools_request_streams_tool_calls_and_no_block_text() {
        for (label, harness, _) in both_servers(CALL_REPLY, DEFAULT_MAX_CONTEXT) {
            // The fields the agent harnesses send, less `reasoning_effort`:
            // with it the request thinks (the thinking tests below).
            let body = request(
                user_hi(),
                json!({"tools": weather_tools(), "max_tokens": 65536, "stream": true,
                    "stream_options": {"include_usage": true}, "store": false}),
            );
            let chunks = stream_chunks(&harness, body).await;
            let deltas = content_deltas(&chunks);
            assert_eq!(deltas.concat(), "Checking.\n\n", "{label}: {deltas:?}");
            let calls: Vec<&Value> = chunks
                .iter()
                .filter_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .collect();
            assert_eq!(calls.len(), 1, "{label}");
            assert_eq!(calls[0]["index"], 0, "{label}");
            assert_weather_call(calls[0], label);
            // The last choice chunk carries the finish reason, alone.
            let (usage, choices) = chunks.split_last().unwrap();
            let (finish, before) = choices.split_last().unwrap();
            assert_eq!(
                finish["choices"][0]["finish_reason"], "tool_calls",
                "{label}"
            );
            assert_eq!(finish["choices"][0]["delta"], json!({}), "{label}");
            for chunk in before {
                assert!(chunk["choices"][0]["finish_reason"].is_null(), "{label}");
            }
            assert_eq!(usage["choices"], json!([]), "{label}");
            assert!(
                usage["usage"]["prompt_tokens"].as_u64().unwrap() > 3,
                "{label}"
            );
            assert_eq!(
                usage["usage"]["prompt_tokens_details"],
                json!({"cached_tokens": 0}),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn two_calls_stream_with_their_own_index_and_id() {
        const REPLY: [&str; 3] = [
            "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n\u{fdd1}/tool_call>\n",
            "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n",
            "\u{fdd1}/tool_call>\n",
        ];
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            let extra = json!({"tools": weather_tools(), "max_tokens": 256});
            let (_, value) = chat_json(&harness, request(user_hi(), extra)).await;
            let message = &value["choices"][0]["message"];
            // Nothing but calls: the content is null, not whitespace.
            assert!(message["content"].is_null(), "{label}: {message}");
            let cities = |calls: &[&Value]| -> Vec<Value> {
                calls
                    .iter()
                    .map(|call| {
                        let arguments = call["function"]["arguments"].as_str().unwrap();
                        serde_json::from_str::<Value>(arguments).unwrap()["city"].clone()
                    })
                    .collect()
            };
            let calls: Vec<&Value> = message["tool_calls"].as_array().unwrap().iter().collect();
            assert_eq!(cities(&calls), ["Oslo", "Rome"], "{label}");
            assert_ne!(calls[0]["id"], calls[1]["id"], "{label}");

            let extra = json!({"tools": weather_tools(), "max_tokens": 256, "stream": true});
            let chunks = stream_chunks(&harness, request(user_hi(), extra)).await;
            assert_eq!(content_deltas(&chunks), Vec::<String>::new(), "{label}");
            let calls: Vec<&Value> = chunks
                .iter()
                .filter_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .collect();
            assert_eq!(cities(&calls), ["Oslo", "Rome"], "{label}");
            assert_eq!(
                (&calls[0]["index"], &calls[1]["index"]),
                (&json!(0), &json!(1))
            );
            assert_ne!(calls[0]["id"], calls[1]["id"], "{label}");
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "tool_calls",
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn call_then_a_block_cut_by_max_tokens_keeps_tool_calls_and_the_cut_text() {
        const REPLY: [&str; 3] = [
            "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n\u{fdd1}/tool_call>",
            "\n\u{fdd1}tool_call>\n<function=get_weather>\n<param",
            "never generated",
        ];
        // The newline between the call and the cut block only separates them.
        let cut = plain(REPLY[1].trim_start());
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            // The cap falls after the second part: a token is a byte or
            // a tag in the serial mock and a part in the batched one.
            let max_tokens = if label == "serial" {
                serial_ids(REPLY[0]).len() + serial_ids(REPLY[1]).len()
            } else {
                2
            };
            let extra = json!({"tools": weather_tools(), "max_tokens": max_tokens});
            let (_, value) = chat_json(&harness, request(user_hi(), extra)).await;
            let choice = &value["choices"][0];
            assert_eq!(value["usage"]["completion_tokens"], max_tokens, "{label}");
            assert_eq!(choice["finish_reason"], "tool_calls", "{label}");
            assert_eq!(choice["message"]["content"], cut, "{label}");
            assert_eq!(
                choice["message"]["tool_calls"].as_array().unwrap().len(),
                1,
                "{label}"
            );

            let extra = json!({"tools": weather_tools(), "max_tokens": max_tokens, "stream": true});
            let chunks = stream_chunks(&harness, request(user_hi(), extra)).await;
            assert_eq!(content_deltas(&chunks).concat(), cut, "{label}");
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "tool_calls",
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn tools_request_without_a_complete_call_loses_no_text() {
        // A plain answer, and a block cut off by the end of the reply.
        for parts in [
            ["It is ", "sunny, 1 < 2", " today."],
            [
                "Sure.\n",
                "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOs",
                "lo",
            ],
        ] {
            let content = plain(&parts.concat());
            for (label, harness, _) in both_servers(parts, DEFAULT_MAX_CONTEXT) {
                let extra = json!({"tools": weather_tools(), "max_tokens": 256});
                let (_, value) = chat_json(&harness, request(user_hi(), extra)).await;
                assert_eq!(
                    value["choices"][0],
                    json!({"index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content}}),
                    "{label}"
                );
                let extra = json!({"tools": weather_tools(), "max_tokens": 256, "stream": true});
                let chunks = stream_chunks(&harness, request(user_hi(), extra)).await;
                assert_eq!(content_deltas(&chunks).concat(), content, "{label}");
                assert_eq!(
                    chunks.last().unwrap()["choices"][0]["finish_reason"],
                    "stop",
                    "{label}"
                );
                assert!(
                    chunks
                        .iter()
                        .all(|chunk| chunk["choices"][0]["delta"].get("tool_calls").is_none()),
                    "{label}"
                );
            }
        }
    }

    #[tokio::test]
    async fn request_without_tools_is_served_exactly_as_before_tools() {
        // The reply holds a well-formed block, but the request declared no tools.
        const REPLY: [&str; 3] = [
            "See <tool_call>\n<function=get_weather>\n<param",
            "eter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
            " ok.",
        ];
        let reply = REPLY.concat();
        // Drops the per-request id and timestamp.
        let shape = |value: &Value| (value["choices"].clone(), value.get("usage").cloned());
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            let plain = json!({"max_tokens": 256});
            let (_, value) = chat_json(&harness, request(user_hi(), plain.clone())).await;
            assert_eq!(
                value["choices"],
                json!([{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": reply}}]),
                "{label}"
            );
            let streaming = json!({"max_tokens": 256, "stream": true,
                "stream_options": {"include_usage": true}});
            let chunks = stream_chunks(&harness, request(user_hi(), streaming.clone())).await;
            // One delta per engine batch, the bytes they have always carried.
            let expected: Vec<String> = if label == "serial" {
                let bytes = reply.as_bytes().chunks(4);
                bytes
                    .map(|c| String::from_utf8(c.to_vec()).unwrap())
                    .collect()
            } else {
                REPLY.iter().map(|part| (*part).to_owned()).collect()
            };
            assert_eq!(content_deltas(&chunks), expected, "{label}");
            assert_eq!(
                chunks[0]["choices"][0]["delta"],
                json!({"role": "assistant", "content": ""}),
                "{label}"
            );
            let finish = &chunks[chunks.len() - 2]["choices"][0];
            assert_eq!(
                finish,
                &json!({"index": 0, "delta": {}, "finish_reason": "stop"}),
                "{label}"
            );
            // Spellings of "no tools" change nothing in either response.
            for no_tools in [
                json!({"tools": []}),
                json!({"tools": null, "tool_choice": null}),
                json!({"tools": weather_tools(), "tool_choice": "none"}),
            ] {
                let mut extra = plain.clone();
                extra["tools"] = no_tools["tools"].clone();
                extra["tool_choice"] = no_tools["tool_choice"].clone();
                let (_, same) = chat_json(&harness, request(user_hi(), extra)).await;
                assert_eq!(shape(&same), shape(&value), "{label}: {no_tools}");
                let mut extra = streaming.clone();
                extra["tools"] = no_tools["tools"].clone();
                extra["tool_choice"] = no_tools["tool_choice"].clone();
                let same = stream_chunks(&harness, request(user_hi(), extra)).await;
                assert_eq!(
                    same.iter().map(shape).collect::<Vec<_>>(),
                    chunks.iter().map(shape).collect::<Vec<_>>(),
                    "{label}: {no_tools}"
                );
            }
        }
    }

    #[tokio::test]
    async fn tool_result_turn_reaches_the_tokenizer_with_object_arguments() {
        let call = |arguments: Value| {
            json!({"id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": arguments}})
        };
        let messages = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "reasoning_content": "look it up",
             "tool_calls": [call(json!("{\"city\": \"Paris\", \"days\": 3}"))]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]);
        let rendered = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up",
             "tool_calls": [call(json!({"city": "Paris", "days": 3}))]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]);
        for (label, harness, seen) in both_servers(CALL_REPLY, DEFAULT_MAX_CONTEXT) {
            for stream in [false, true] {
                let body = request(
                    messages.clone(),
                    json!({"tools": weather_tools(), "max_tokens": 256, "stream": stream}),
                );
                let response = post(&harness, body).await;
                assert_eq!(response.status(), StatusCode::OK, "{label} stream={stream}");
                text(response).await;
                let (received, _) = seen.lock().unwrap().pop().unwrap();
                assert_eq!(
                    received,
                    json!([rendered, weather_tools()]),
                    "{label} stream={stream}"
                );
            }
            // History with tool calls but no tools declared (one harness sends `tools: []`).
            let body = request(messages.clone(), json!({"tools": [], "max_tokens": 256}));
            let (status, value) = chat_json(&harness, body).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            let (received, ids) = seen.lock().unwrap().pop().unwrap();
            assert_eq!(received, json!([rendered, []]), "{label}");
            assert_eq!(value["usage"]["prompt_tokens"], ids.len(), "{label}");
            // Without tools the reply is not parsed for calls.
            assert_eq!(
                value["choices"][0]["message"]["content"],
                plain(&CALL_REPLY.concat())
            );
        }
    }

    #[tokio::test]
    async fn tokenize_with_tools_reports_the_ids_the_chat_request_tokenizes() {
        let mut servers = both_servers(CALL_REPLY, DEFAULT_MAX_CONTEXT);
        let (_, harness, seen) = servers.pop().unwrap();
        let messages = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "sunny"},
        ]);
        let body = request(
            messages.clone(),
            json!({"tools": weather_tools(), "max_tokens": 65536}),
        );
        let (status, tokenized) = send(&harness, Method::POST, "/tokenize", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{tokenized}");
        let (_, chat) = chat_json(&harness, body).await;
        let (_, chat_ids) = seen.lock().unwrap().pop().unwrap();
        assert_eq!(tokenized["tokens"], json!(chat_ids));
        assert_eq!(tokenized["count"], chat["usage"]["prompt_tokens"]);
        // The declared tool is part of the count: without it the prompt is shorter.
        let body = request(messages, json!({}));
        let (_, without) = send(&harness, Method::POST, "/tokenize", body).await;
        assert!(without["count"].as_u64().unwrap() < tokenized["count"].as_u64().unwrap());
    }

    #[tokio::test]
    async fn tool_validation_errors_are_400_on_both_servers() {
        let bad_history = |arguments: &str| {
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c",
                    "type": "function", "function": {"name": "f", "arguments": arguments}}]},
            ])
        };
        for (label, harness, _) in both_servers(CALL_REPLY, DEFAULT_MAX_CONTEXT) {
            for (body, says) in [
                (
                    request(
                        user_hi(),
                        json!({"tools": weather_tools(), "tool_choice": "required"}),
                    ),
                    "tool_choice",
                ),
                (
                    request(
                        user_hi(),
                        json!({"tools": weather_tools(), "stream": true, "tool_choice":
                            {"type": "function", "function": {"name": "get_weather"}}}),
                    ),
                    "tool_choice",
                ),
                (
                    request(user_hi(), json!({"tools": [{"type": "function"}]})),
                    "tools[0]",
                ),
                (
                    request(user_hi(), json!({"tools": "get_weather"})),
                    "tools must be a list",
                ),
                (request(bad_history("not json"), json!({})), "messages[1]"),
                (
                    request(bad_history("[1]"), json!({"stream": true})),
                    "messages[1]",
                ),
            ] {
                let (status, value) = chat_json(&harness, body).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {value}");
                let message = value["error"]["message"].as_str().unwrap();
                assert!(message.contains(says), "{label}: {message}");
            }
        }
    }

    #[tokio::test]
    async fn max_tokens_past_the_room_left_is_clamped_not_refused() {
        // Serial: a 3-token prompt in a 16-position context leaves 13.
        let long = [
            "a long reply that ",
            "does not end ",
            "before the context does",
        ];
        let mut servers = both_servers(long, 16);
        let (_, serial, _) = servers.remove(0);
        // 65536 is over the context itself; 14 is under it but over the room.
        for max_tokens in [65536, 14] {
            let (status, value) = chat_json(
                &serial,
                request(user_hi(), json!({"max_tokens": max_tokens})),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{value}");
            assert_eq!(value["choices"][0]["finish_reason"], "length");
            assert_eq!(
                value["usage"]["completion_tokens"], 13,
                "max_tokens {max_tokens}"
            );
            assert_eq!(value["choices"][0]["message"]["content"], "a long reply ");
        }
        let chunks = stream_chunks(
            &serial,
            request(
                user_hi(),
                json!({"max_tokens": 65536, "stream": true, "stream_options": {"include_usage": true}}),
            ),
        )
        .await;
        assert_eq!(content_deltas(&chunks).concat(), "a long reply ");
        assert_eq!(
            chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
            "length"
        );
        assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 13);
        // Requests that fit run with the cap they asked for.
        for max_tokens in [13, 5] {
            let (_, value) = chat_json(
                &serial,
                request(user_hi(), json!({"max_tokens": max_tokens})),
            )
            .await;
            assert_eq!(value["usage"]["completion_tokens"], max_tokens);
        }
        // A prompt that fills the context has no room for one token.
        let full = json!([{"role": "user", "content": "x".repeat(15)}]);
        for max_tokens in [65536, 1] {
            let (status, value) = chat_json(
                &serial,
                request(full.clone(), json!({"max_tokens": max_tokens})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
            assert_eq!(value["error"]["code"], "context_length_exceeded");
        }
        // One position short of full still gets its one token.
        let nearly = json!([{"role": "user", "content": "x".repeat(14)}]);
        let (_, value) = chat_json(&serial, request(nearly, json!({"max_tokens": 65536}))).await;
        assert_eq!(value["usage"]["completion_tokens"], 1);

        // Batched: the fake replies three tokens and an EOS; a 3-token
        // prompt in a 5-position context leaves 2.
        let (_, batched, _) = both_servers(long, 5).remove(1);
        let grouped =
            json!({"max_tokens": 65536, "start_group": {"id": "g", "count": 1, "index": 0}});
        for extra in [
            json!({"max_tokens": 65536}),
            json!({"max_tokens": 3}),
            grouped,
        ] {
            let (status, value) = chat_json(&batched, request(user_hi(), extra.clone())).await;
            assert_eq!(status, StatusCode::OK, "{extra}: {value}");
            assert_eq!(value["choices"][0]["finish_reason"], "length", "{extra}");
            assert_eq!(value["usage"]["completion_tokens"], 2, "{extra}");
            assert_eq!(
                value["choices"][0]["message"]["content"],
                long[..2].concat()
            );
        }
        let (_, value) = chat_json(&batched, request(user_hi(), json!({"max_tokens": 1}))).await;
        assert_eq!(value["usage"]["completion_tokens"], 1);
        let full = json!([{"role": "user", "content": "x".repeat(4)}]);
        let (status, value) =
            chat_json(&batched, request(full, json!({"max_tokens": 65536}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    }

    // ---- Stop on `<|im_start|>`, OpenAI's context error (Unit RRRR) ----

    #[tokio::test]
    async fn prompt_past_the_context_gets_openais_context_length_error() {
        let parts = ["one ", "two ", "three"];
        for (label, harness, _) in both_servers(parts, 8) {
            // One marker token and seven bytes fill the 8 positions.
            let full = json!([{"role": "user", "content": "x".repeat(7)}]);
            for extra in [json!({}), json!({"max_tokens": 1}), json!({"stream": true})] {
                let (status, value) = chat_json(&harness, request(full.clone(), extra)).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{label}");
                assert_eq!(
                    value,
                    json!({"error": {
                        "message": "This model's maximum context length is 8 tokens. However, \
                                    your messages resulted in 8 tokens. Please reduce the length \
                                    of the messages.",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }}),
                    "{label}"
                );
            }
            if label == "batched" {
                let (status, value) = send(
                    &harness,
                    Method::POST,
                    "/tokenize",
                    request(full, json!({})),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{value}");
                assert_eq!(value["count"], 8);
            }
            // One position of room: max_tokens is lowered, not refused.
            let nearly = json!([{"role": "user", "content": "x".repeat(6)}]);
            let (status, value) =
                chat_json(&harness, request(nearly, json!({"max_tokens": 65536}))).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            assert_eq!(value["usage"]["completion_tokens"], 1, "{label}");
            // Any other 400 keeps the plain shape.
            let (_, value) = chat_json(&harness, request(json!([]), json!({}))).await;
            assert_eq!(value["error"]["code"], "invalid_request_error", "{label}");
            assert!(value["error"].get("param").is_none(), "{label}");
        }
    }

    /// Stands in for `<|im_start|>`: a control id the mock tokenizer
    /// renders as nothing.
    const IM_START: i32 = 258;

    /// A serial server whose model says "ab", `IM_START`, "cd", and
    /// batched servers (plain and MTP 4) whose model says three
    /// characters and then `IM_START` for ever; all end on `ends`.
    fn im_start_servers(ends: &[i64]) -> Vec<(&'static str, Harness)> {
        let address = "127.0.0.1:0".parse().unwrap();
        let mut reply = mock_reply_ids("ab");
        reply.splice(2..2, [IM_START, 99, 100]);
        let engine = MockEngine {
            reply,
            ..MockEngine::default()
        };
        let serial_ends = ends.to_vec();
        let worker = spawn_worker(serial_ends, move || {
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let mut servers = vec![(
            "serial",
            Harness {
                server: Server::start(address, ServeConfig::default(), &worker).unwrap(),
                _worker: worker,
            },
        )];
        for (label, mtp) in [("batched", 0), ("batched mtp", 4)] {
            let ends = ends.to_vec();
            let worker = spawn_worker_batched(move || {
                Ok((
                    Box::new(crate::serve::engine::BatchedScheduler::new(
                        FakeBatchBackend {
                            eos_token: IM_START,
                            mtp,
                            ..FakeBatchBackend::default()
                        },
                        2,
                        2,
                        DEFAULT_MAX_CONTEXT,
                        ends,
                    )) as Box<dyn BatchedEngine>,
                    Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                    Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                ))
            })
            .unwrap();
            let config = ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            };
            servers.push((
                label,
                Harness {
                    server: Server::start(address, config, &worker).unwrap(),
                    _worker: worker,
                },
            ));
        }
        servers
    }

    #[tokio::test]
    async fn a_generated_im_start_ends_the_reply() {
        let ends = [i64::from(MOCK_EOS), i64::from(IM_START)];
        for (label, harness) in im_start_servers(&ends) {
            // Text characters before the token, which is counted and renders nothing.
            let text = if label == "serial" { 2 } else { 3 };
            let (status, value) =
                chat_json(&harness, request(user_hi(), json!({"max_tokens": 12}))).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            assert_eq!(value["choices"][0]["finish_reason"], "stop", "{label}");
            assert_eq!(value["usage"]["completion_tokens"], text + 1, "{label}");
            let content = value["choices"][0]["message"]["content"].as_str().unwrap();
            assert_eq!(content.len(), text, "{label}: {content:?}");
            if label == "serial" {
                assert_eq!(content, "ab");
            }
            let chunks = stream_chunks(
                &harness,
                request(
                    user_hi(),
                    json!({"max_tokens": 12, "stream": true, "stream_options": {"include_usage": true}}),
                ),
            )
            .await;
            assert_eq!(content_deltas(&chunks).concat(), content, "{label}");
            assert_eq!(
                chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
                "stop",
                "{label}"
            );
            assert_eq!(
                chunks.last().unwrap()["usage"]["completion_tokens"],
                text + 1,
                "{label}"
            );
        }
        // An end set without the token (a checkpoint that does not name it,
        // or --eos-id) runs past it as before.
        for (label, harness) in im_start_servers(&[i64::from(MOCK_EOS)]) {
            let (_, value) =
                chat_json(&harness, request(user_hi(), json!({"max_tokens": 12}))).await;
            let (content, finish, tokens) = if label == "serial" {
                ("abcd", "stop", 6)
            } else {
                ("", "length", 12)
            };
            assert_eq!(value["choices"][0]["finish_reason"], finish, "{label}");
            assert_eq!(value["usage"]["completion_tokens"], tokens, "{label}");
            if label == "serial" {
                assert_eq!(value["choices"][0]["message"]["content"], content);
            }
        }
    }

    #[test]
    fn fit_max_tokens_finds_the_room_exactly() {
        let room = |room: usize| {
            move |cap: usize| {
                if cap <= room {
                    Ok(())
                } else {
                    Err(ApiError::bad_request(format!("cap {cap} exceeds the room")))
                }
            }
        };
        for (asked, left, fitted) in [(10, 100, 10), (100, 100, 100), (101, 100, 100)] {
            assert_eq!(fit_max_tokens(asked, room(left)), Ok(fitted));
        }
        for left in [1, 2, 3, 7, 4095, 65535] {
            assert_eq!(fit_max_tokens(65536, room(left)), Ok(left), "room {left}");
        }
        assert_eq!(fit_max_tokens(65536, room(0)).unwrap_err().status, 400);
        assert_eq!(fit_max_tokens(1, room(0)).unwrap_err().status, 400);
    }

    // ---- Thinking and reasoning_content (Unit MMMM) ----

    /// A response without its per-request id and timestamp.
    fn stable(value: &Value) -> Value {
        let mut value = value.clone();
        let fields = value.as_object_mut().unwrap();
        fields.remove("id");
        fields.remove("created");
        value
    }

    #[tokio::test]
    async fn thinking_off_replies_are_what_they_were_before_thinking() {
        // The token a thinking reply would be split at, and a well-formed call.
        const REPLY: [&str; 3] = [
            "Plan.\n\u{fdd1}/think>\n\nChecking",
            ".\n\n\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n\u{fdd1}/tool_call>",
            " ok.",
        ];
        let reply = plain(&REPLY.concat());
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            // A token is a byte or a tag in the serial mock and a part
            // in the batched one; a delta is the text of 4 tokens or of a part.
            let (generated, deltas): (usize, Vec<String>) = if label == "serial" {
                let ids = serial_ids(&REPLY.concat());
                let text = |ids: &[i32]| plain(&MockTokenizer::default().decode(ids).unwrap());
                (ids.len(), ids.chunks(4).map(text).collect())
            } else {
                (3, REPLY.iter().map(|part| plain(part)).collect())
            };
            let usage = json!({"prompt_tokens": 3, "completion_tokens": generated + 1,
                "total_tokens": generated + 4, "prompt_tokens_details": {"cached_tokens": 0}});
            let chunk = |delta: Value, finish: Value| {
                json!({"object": "chat.completion.chunk", "model": "qwen3.8-flash-next",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            };
            let mut streamed = vec![chunk(
                json!({"role": "assistant", "content": ""}),
                json!(null),
            )];
            streamed.extend(
                deltas
                    .iter()
                    .map(|delta| chunk(json!({"content": delta}), json!(null))),
            );
            streamed.push(chunk(json!({}), json!("stop")));
            streamed.push(json!({"object": "chat.completion.chunk",
                "model": "qwen3.8-flash-next", "choices": [], "usage": usage}));
            for off in [
                json!({}),
                json!({"reasoning_effort": "none"}),
                json!({"reasoning_effort": "off"}),
                json!({"reasoning_effort": "minimal"}),
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
                json!({"reasoning_effort": "high",
                    "chat_template_kwargs": {"enable_thinking": false}}),
            ] {
                let mut extra = off.clone();
                extra["max_tokens"] = 256.into();
                let (_, value) = chat_json(&harness, request(user_hi(), extra.clone())).await;
                assert_eq!(
                    stable(&value),
                    json!({"object": "chat.completion", "model": "qwen3.8-flash-next",
                        "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": reply}}],
                        "usage": usage}),
                    "{label}: {off}"
                );
                extra["stream"] = true.into();
                extra["stream_options"] = json!({"include_usage": true});
                let chunks = stream_chunks(&harness, request(user_hi(), extra.clone())).await;
                assert_eq!(
                    chunks.iter().map(stable).collect::<Vec<_>>(),
                    streamed,
                    "{label}: {off}"
                );

                // With tools the call is found and the tag is still content.
                let content = "Plan.\n</think>\n\nChecking.\n\n ok.";
                extra["tools"] = weather_tools();
                let chunks = stream_chunks(&harness, request(user_hi(), extra.clone())).await;
                assert_eq!(content_deltas(&chunks).concat(), content, "{label}: {off}");
                let (last, choices) = chunks.split_last().unwrap();
                // The declared tool is part of the prompt.
                let mut usage = usage.clone();
                usage["prompt_tokens"] = last["usage"]["prompt_tokens"].clone();
                usage["total_tokens"] = last["usage"]["total_tokens"].clone();
                assert_eq!(last["usage"], usage, "{label}: {off}");
                let mut calls = 0;
                for chunk in choices {
                    let delta = chunk["choices"][0]["delta"].as_object().unwrap();
                    calls += usize::from(delta.contains_key("tool_calls"));
                    assert!(
                        delta
                            .keys()
                            .all(|key| ["role", "content", "tool_calls"].contains(&key.as_str())),
                        "{label}: {off}: {chunk}"
                    );
                }
                assert_eq!(calls, 1, "{label}: {off}");
                extra["stream"] = false.into();
                let (_, value) = chat_json(&harness, request(user_hi(), extra)).await;
                let mut value = stable(&value);
                let call = value["choices"][0]["message"]["tool_calls"][0].take();
                assert_eq!(call["function"]["name"], "get_weather", "{label}: {off}");
                assert_eq!(
                    value,
                    json!({"object": "chat.completion", "model": "qwen3.8-flash-next",
                        "choices": [{"index": 0, "finish_reason": "tool_calls",
                            "message": {"role": "assistant", "content": content,
                                "tool_calls": [null]}}],
                        "usage": usage}),
                    "{label}: {off}"
                );
            }
        }
    }

    fn reasoning_deltas(chunks: &[Value]) -> Vec<String> {
        chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["reasoning_content"].as_str())
            .map(str::to_owned)
            .collect()
    }

    /// A thinking request's reply on both servers, not streamed and
    /// streamed: the message, the finish reason and the usage, which the
    /// streamed chunks must add up to. `reasoning_tokens` is (serial,
    /// batched): a token is a byte or a tag in one mock and a part in
    /// the other.
    async fn assert_thinking_reply(
        parts: [&'static str; 3],
        mut extra: Value,
        message: Value,
        finish_reason: &str,
        reasoning_tokens: (usize, usize),
    ) {
        for (label, harness, _) in both_servers(parts, DEFAULT_MAX_CONTEXT) {
            let reasoning_tokens = if label == "serial" {
                reasoning_tokens.0
            } else {
                reasoning_tokens.1
            };
            extra["stream"] = false.into();
            let (status, value) = chat_json(&harness, request(user_hi(), extra.clone())).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            let mut choice = value["choices"][0].clone();
            let calls = choice["message"]
                .as_object_mut()
                .unwrap()
                .remove("tool_calls");
            assert_eq!(
                choice,
                json!({"index": 0, "finish_reason": finish_reason, "message": message}),
                "{label}"
            );
            let usage = &value["usage"];
            let completion_tokens = usage["completion_tokens"].as_u64().unwrap();
            assert!(completion_tokens >= reasoning_tokens as u64, "{label}");
            assert_eq!(
                usage,
                &json!({"prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": completion_tokens,
                    "total_tokens": usage["total_tokens"],
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}),
                "{label}"
            );

            // A start-group member is answered the same way.
            if label == "batched" {
                let mut grouped = extra.clone();
                grouped["start_group"] = json!({"id": "g", "count": 1, "index": 0});
                let (_, member) = chat_json(&harness, request(user_hi(), grouped)).await;
                let mut choice = member["choices"][0].clone();
                // Call ids differ from request to request.
                choice["message"]
                    .as_object_mut()
                    .unwrap()
                    .remove("tool_calls");
                assert_eq!(
                    choice,
                    json!({"index": 0, "finish_reason": finish_reason, "message": message}),
                    "group"
                );
                assert_eq!(member["usage"], value["usage"], "group");
            }

            extra["stream"] = true.into();
            extra["stream_options"] = json!({"include_usage": true});
            let chunks = stream_chunks(&harness, request(user_hi(), extra.clone())).await;
            let (last, choices) = chunks.split_last().unwrap();
            assert_eq!(&last["usage"], usage, "{label}");
            let (finish, deltas) = choices.split_last().unwrap();
            assert_eq!(
                finish["choices"][0],
                json!({"index": 0, "delta": {}, "finish_reason": finish_reason}),
                "{label}"
            );
            let reasoning = reasoning_deltas(deltas).concat();
            assert_eq!(
                json!(Some(reasoning).filter(|text| !text.is_empty())),
                message
                    .get("reasoning_content")
                    .cloned()
                    .unwrap_or_default(),
                "{label}"
            );
            assert_eq!(
                content_deltas(deltas).concat(),
                message["content"].as_str().unwrap_or(""),
                "{label}"
            );
            // Reasoning comes first, in chunks of its own.
            let mut answering = false;
            let mut streamed_calls = Vec::new();
            for chunk in &deltas[1..] {
                assert!(chunk["choices"][0]["finish_reason"].is_null(), "{label}");
                let delta = chunk["choices"][0]["delta"].as_object().unwrap();
                assert_eq!(delta.len(), 1, "{label}: {chunk}");
                if delta.contains_key("reasoning_content") {
                    assert!(!answering, "{label}: reasoning after the answer began");
                } else {
                    answering = true;
                }
                streamed_calls.extend(delta.get("tool_calls").cloned());
            }
            match calls {
                Some(calls) => {
                    let calls = calls.as_array().unwrap();
                    assert_eq!(calls.len(), streamed_calls.len(), "{label}");
                    for (call, streamed) in calls.iter().zip(&streamed_calls) {
                        assert_weather_call(call, label);
                        assert_weather_call(&streamed[0], label);
                    }
                }
                None => assert!(streamed_calls.is_empty(), "{label}"),
            }
        }
    }

    #[tokio::test]
    async fn thinking_reply_returns_reasoning_apart_from_content() {
        // What the harnesses send: no enable_thinking, an effort.
        let extra = json!({"max_tokens": 256, "reasoning_effort": "high", "store": false});
        let message = json!({"role": "assistant", "content": "It is 4.", "reasoning_content": "Two plus\n\ntwo."});
        // The tag token in a step of its own.
        assert_thinking_reply(
            ["Two plus\n\ntwo.\n", "\u{fdd1}/think>", "\n\nIt is 4."],
            extra.clone(),
            message.clone(),
            "stop",
            (16, 2),
        )
        .await;
        // The token and its framing in different steps.
        assert_thinking_reply(
            ["Two plus\n\ntwo.", "\n", "\u{fdd1}/think>\n\nIt is 4."],
            extra.clone(),
            message,
            "stop",
            (16, 3),
        )
        .await;
        // No reasoning at all: the message has no reasoning_content.
        assert_thinking_reply(
            ["\u{fdd1}/think>", "\n\nHi", " there."],
            extra.clone(),
            json!({"role": "assistant", "content": "Hi there."}),
            "stop",
            (1, 1),
        )
        .await;
        // The tag quoted as plain text, with the template's framing, in
        // the reasoning and in the answer: only the token splits, and
        // the reasoning tokens are counted to it. The token comes in
        // the same step as a quoted tag.
        const QUOTING: [&str; 3] = [
            "It ends with \n</think>\n\n",
            ", then </think> again.\n\u{fdd1}/think>\n\nThe tag is ",
            "</think>.",
        ];
        let reasoning = "It ends with \n</think>\n\n, then </think> again.";
        assert_thinking_reply(
            QUOTING,
            extra,
            json!({"role": "assistant", "content": "The tag is </think>.",
                "reasoning_content": reasoning}),
            "stop",
            (reasoning.len() + 2, 2),
        )
        .await;
    }

    #[tokio::test]
    async fn thinking_reasoning_streams_as_it_arrives() {
        let mut servers = both_servers(
            ["Two plus two.\n", "\u{fdd1}/think>", "\n\nIt is 4."],
            DEFAULT_MAX_CONTEXT,
        );
        let (_, serial, _) = servers.remove(0);
        let extra = json!({"max_tokens": 256, "reasoning_effort": "medium", "stream": true});
        let chunks = stream_chunks(&serial, request(user_hi(), extra)).await;
        // One delta per engine batch of 4 tokens, less the newline that
        // could still frame the tag, and less the framing itself.
        assert_eq!(
            reasoning_deltas(&chunks),
            ["Two ", "plus", " two", "."],
            "{chunks:?}"
        );
        assert_eq!(content_deltas(&chunks), ["It ", "is 4", "."]);
    }

    #[tokio::test]
    async fn thinking_tools_request_returns_reasoning_and_only_the_answers_calls() {
        // A well-formed call inside the reasoning, then the real one.
        const REPLY: [&str; 3] = [
            "Maybe \u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n\u{fdd1}/tool_call> first?\n\u{fdd1}/think>\n\n",
            "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\nOrléans\n</parameter>\n<parameter=days>\n3\n</para",
            "meter>\n</function>\n\u{fdd1}/tool_call>",
        ];
        let reasoning = plain(REPLY[0].strip_suffix("\n\u{fdd1}/think>\n\n").unwrap());
        // Up to the closing token: the two newlines after it are not counted.
        let closed = serial_ids(REPLY[0]).len() - 2;
        assert_thinking_reply(
            REPLY,
            json!({"max_tokens": 256, "reasoning_effort": "high", "tools": weather_tools()}),
            json!({"role": "assistant", "content": null, "reasoning_content": reasoning}),
            "tool_calls",
            (closed, 1),
        )
        .await;
        // Without declared tools the answer's block is content.
        let answer = plain(&format!("{}{}", REPLY[1], REPLY[2]));
        assert_thinking_reply(
            REPLY,
            json!({"max_tokens": 256, "reasoning_effort": "high"}),
            json!({"role": "assistant", "content": answer, "reasoning_content": reasoning}),
            "stop",
            (closed, 1),
        )
        .await;
    }

    /// What one request is answered with: finish reason, reasoning,
    /// content, the arguments of each call and the reasoning tokens,
    /// after checking that its stream delivers the same.
    async fn answered(harness: &Harness, mut extra: Value, label: &str) -> Value {
        extra["max_tokens"] = 1024.into();
        let (status, value) = chat_json(harness, request(user_hi(), extra.clone())).await;
        assert_eq!(status, StatusCode::OK, "{label}: {value}");
        let choice = &value["choices"][0];
        let message = &choice["message"];
        let arguments = |calls: Option<&Vec<Value>>| -> Vec<Value> {
            calls
                .into_iter()
                .flatten()
                .map(|call| {
                    serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap()
                })
                .collect()
        };
        let answered = json!({
            "finish_reason": choice["finish_reason"],
            "reasoning": message["reasoning_content"].as_str().unwrap_or(""),
            "content": message["content"].as_str().unwrap_or(""),
            "calls": arguments(message["tool_calls"].as_array()),
            "reasoning_tokens": value["usage"]["completion_tokens_details"]["reasoning_tokens"],
        });
        extra["stream"] = true.into();
        extra["stream_options"] = json!({"include_usage": true});
        let chunks = stream_chunks(harness, request(user_hi(), extra)).await;
        let (usage, choices) = chunks.split_last().unwrap();
        let calls: Vec<Value> = choices
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].as_array())
            .flatten()
            .cloned()
            .collect();
        let streamed = json!({
            "finish_reason": choices.last().unwrap()["choices"][0]["finish_reason"],
            "reasoning": reasoning_deltas(choices).concat(),
            "content": content_deltas(choices).concat(),
            "calls": arguments(Some(&calls)),
            "reasoning_tokens": usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
        });
        assert_eq!(streamed, answered, "{label}");
        answered
    }

    #[tokio::test]
    async fn tags_quoted_as_plain_text_and_literal_marks_reach_the_client_as_text() {
        // An agent quoting this format. The closing tag and a whole
        // block are plain text in the reasoning and again in the answer,
        // beside the mark character itself and text that looks like an
        // escape. The tokens: one `</think>`, in the same step as a
        // quoted one, and one call whose value quotes the tags too.
        const REPLY: [&str; 3] = [
            "Quote \n</think>\n\n and <tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>.\n\u{fdd1}/think>\n\nAs text: </think> <tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call> \u{fdd1} \u{fdd2}1\n\n",
            "\u{fdd1}tool_call>\n<function=get_weather>\n<parameter=city>\n</tool_call> </think> \u{fdd1} \u{fdd2}1\n</parameter>\n</function>\n",
            "\u{fdd1}/tool_call>",
        ];
        let block = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let reasoning = format!("Quote \n</think>\n\n and {block}.");
        let said = format!("As text: </think> {block} \u{fdd1} \u{fdd2}1\n\n");
        let value = "</tool_call> </think> \u{fdd1} \u{fdd2}1";
        let call = format!(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n{value}\n</parameter>\n</function>\n</tool_call>"
        );
        let closed = serial_ids(REPLY[0].split_inclusive("\u{fdd1}/think>").next().unwrap()).len();
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            let closed = if label == "serial" { closed } else { 1 };
            let thinking = json!({"reasoning_effort": "high"});
            let with_tools = |mut extra: Value| {
                extra["tools"] = weather_tools();
                extra
            };
            assert_eq!(
                answered(&harness, with_tools(thinking.clone()), label).await,
                json!({"finish_reason": "tool_calls", "reasoning": reasoning, "content": said,
                    "calls": [{"city": value}], "reasoning_tokens": closed}),
                "{label}"
            );
            assert_eq!(
                answered(&harness, thinking, label).await,
                json!({"finish_reason": "stop", "reasoning": reasoning,
                    "content": format!("{said}{call}"), "calls": [], "reasoning_tokens": closed}),
                "{label}"
            );
            // Thinking off: the `</think>` token is text as well.
            let all = format!("{reasoning}\n</think>\n\n{said}");
            assert_eq!(
                answered(&harness, with_tools(json!({})), label).await,
                json!({"finish_reason": "tool_calls", "reasoning": "", "content": all,
                    "calls": [{"city": value}], "reasoning_tokens": null}),
                "{label}"
            );
            assert_eq!(
                answered(&harness, json!({}), label).await,
                json!({"finish_reason": "stop", "reasoning": "",
                    "content": format!("{all}{call}"), "calls": [], "reasoning_tokens": null}),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn a_block_of_tokens_that_does_not_parse_is_passed_on_as_readable_text() {
        const REPLY: [&str; 3] = [
            "Odd: ",
            "\u{fdd1}tool_call>\n{\"name\": \"get_weather\"}\n\u{fdd1}/tool_call>",
            " done.",
        ];
        for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
            assert_eq!(
                answered(&harness, json!({"tools": weather_tools()}), label).await,
                json!({"finish_reason": "stop", "reasoning": "",
                    "content": "Odd: <tool_call>\n{\"name\": \"get_weather\"}\n</tool_call> done.",
                    "calls": [], "reasoning_tokens": null}),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn thinking_reply_cut_by_max_tokens_inside_the_reasoning_is_all_reasoning() {
        const REPLY: [&str; 3] = ["Thinking a", " long time\n", "never generated"];
        let cut = REPLY[0].len() + REPLY[1].len();
        for tools in [json!(null), weather_tools()] {
            for (label, harness, _) in both_servers(REPLY, DEFAULT_MAX_CONTEXT) {
                let max_tokens = if label == "serial" { cut } else { 2 };
                let extra = json!({"max_tokens": max_tokens, "reasoning_effort": "low",
                    "tools": tools});
                let (_, value) = chat_json(&harness, request(user_hi(), extra.clone())).await;
                assert_eq!(
                    value["choices"][0],
                    json!({"index": 0, "finish_reason": "length", "message": {
                        "role": "assistant", "content": "",
                        "reasoning_content": "Thinking a long time\n"}}),
                    "{label}"
                );
                // Never closed: every generated token was reasoning.
                assert_eq!(value["usage"]["completion_tokens"], max_tokens, "{label}");
                assert_eq!(
                    value["usage"]["completion_tokens_details"],
                    json!({"reasoning_tokens": max_tokens}),
                    "{label}"
                );
                let mut extra = extra;
                extra["stream"] = true.into();
                let chunks = stream_chunks(&harness, request(user_hi(), extra)).await;
                assert_eq!(
                    reasoning_deltas(&chunks).concat(),
                    "Thinking a long time\n",
                    "{label}"
                );
                assert_eq!(content_deltas(&chunks), Vec::<String>::new(), "{label}");
                assert_eq!(
                    chunks.last().unwrap()["choices"][0]["finish_reason"],
                    "length",
                    "{label}"
                );
            }
        }
    }

    #[tokio::test]
    async fn thinking_follows_kwargs_then_effort_then_the_server_default() {
        const REPLY: [&str; 3] = ["Hm.\n", "\u{fdd1}/think>", "\n\nYes."];
        let thinks = |value: &Value| {
            let message = &value["choices"][0]["message"];
            match (&message["reasoning_content"], message["content"].as_str()) {
                (Value::String(reasoning), Some("Yes.")) if reasoning == "Hm." => true,
                (Value::Null, Some(content)) if content == plain(&REPLY.concat()) => false,
                _ => panic!("neither reply shape: {value}"),
            }
        };
        for default_thinking in [false, true] {
            for (label, harness, seen) in
                both_servers_thinking(REPLY, DEFAULT_MAX_CONTEXT, default_thinking)
            {
                for (extra, expected) in [
                    (json!({}), default_thinking),
                    (json!({"reasoning_effort": null}), default_thinking),
                    (json!({"reasoning_effort": "none"}), false),
                    (json!({"reasoning_effort": "medium"}), true),
                    (
                        json!({"chat_template_kwargs": {"enable_thinking": true}}),
                        true,
                    ),
                    (
                        json!({"chat_template_kwargs": {"enable_thinking": false}}),
                        false,
                    ),
                    (
                        json!({"reasoning_effort": "high",
                            "chat_template_kwargs": {"enable_thinking": false}}),
                        false,
                    ),
                    (
                        json!({"reasoning_effort": "none",
                            "chat_template_kwargs": {"enable_thinking": true}}),
                        true,
                    ),
                ] {
                    let says = format!("{label} default={default_thinking}: {extra}");
                    let body = request(user_hi(), extra);
                    let (status, value) = chat_json(&harness, body.clone()).await;
                    assert_eq!(status, StatusCode::OK, "{says}: {value}");
                    assert_eq!(thinks(&value), expected, "{says}");
                    // The template was told the same thing the reply was split by.
                    let (_, ids) = seen.lock().unwrap().pop().unwrap();
                    let marker = crate::serve::tokenizer::MOCK_THINKING;
                    assert_eq!(ids.last() == Some(&marker), expected, "{says}");
                    assert_eq!(value["usage"]["prompt_tokens"], ids.len(), "{says}");
                    if label == "batched" {
                        let (status, tokenized) =
                            send(&harness, Method::POST, "/tokenize", body).await;
                        assert_eq!(status, StatusCode::OK, "{says}: {tokenized}");
                        assert_eq!(tokenized["tokens"], json!(ids), "{says}");
                    }
                }
                for bad in [json!("extreme"), json!(3)] {
                    let body = request(user_hi(), json!({"reasoning_effort": bad}));
                    let mut replies = vec![chat_json(&harness, body.clone()).await];
                    if label == "batched" {
                        replies.push(send(&harness, Method::POST, "/tokenize", body).await);
                    }
                    for (status, value) in replies {
                        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {value}");
                        let message = value["error"]["message"].as_str().unwrap();
                        assert!(
                            message.contains("reasoning_effort") && message.contains("medium"),
                            "{label}: {message}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn effort_level_reaches_the_tokenizer_from_chat_and_tokenize_alike() {
        const REPLY: [&str; 3] = ["Hm.\n", "\u{fdd1}/think>", "\n\nYes."];
        let marker = crate::serve::tokenizer::MOCK_THINKING;
        // The mock tokenizer's prompt for `user_hi()` and these kwargs.
        let prompt = |level: Option<&str>, thinking: bool| {
            let mut ids = vec![257, i64::from(b'h'), i64::from(b'i')];
            ids.extend(level.unwrap_or("").bytes().map(i64::from));
            ids.extend(thinking.then_some(marker));
            ids
        };
        let off = json!({"enable_thinking": false});
        for (label, harness, seen) in both_servers_thinking(REPLY, DEFAULT_MAX_CONTEXT, true) {
            for (extra, expected) in [
                (
                    json!({"reasoning_effort": "low"}),
                    prompt(Some("low"), true),
                ),
                (
                    json!({"reasoning_effort": "medium"}),
                    prompt(Some("medium"), true),
                ),
                (
                    json!({"reasoning_effort": "high"}),
                    prompt(Some("xhigh"), true),
                ),
                (
                    json!({"reasoning_effort": "xhigh"}),
                    prompt(Some("xhigh"), true),
                ),
                (
                    json!({"reasoning_effort": "max"}),
                    prompt(Some("xhigh"), true),
                ),
                // The client's own template level wins.
                (
                    json!({"reasoning_effort": "high",
                        "chat_template_kwargs": {"reasoning_effort": "low"}}),
                    prompt(Some("low"), true),
                ),
                // Thinking on without an effort: the template's default.
                (json!({}), prompt(None, true)),
                // Thinking off: no level.
                (json!({"reasoning_effort": "none"}), prompt(None, false)),
                (
                    json!({"reasoning_effort": "high", "chat_template_kwargs": off}),
                    prompt(None, false),
                ),
            ] {
                let says = format!("{label}: {extra}");
                let body = request(user_hi(), extra);
                let (status, value) = chat_json(&harness, body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{says}: {value}");
                let (_, ids) = seen.lock().unwrap().pop().unwrap();
                assert_eq!(ids, expected, "{says}");
                if label == "batched" {
                    let (status, tokenized) = send(&harness, Method::POST, "/tokenize", body).await;
                    assert_eq!(status, StatusCode::OK, "{says}: {tokenized}");
                    assert_eq!(tokenized["tokens"], json!(expected), "{says}");
                }
            }
            let body = request(
                user_hi(),
                json!({"chat_template_kwargs": {"reasoning_effort": "high"}}),
            );
            let mut replies = vec![chat_json(&harness, body.clone()).await];
            if label == "batched" {
                replies.push(send(&harness, Method::POST, "/tokenize", body).await);
            }
            for (status, value) in replies {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {value}");
                let message = value["error"]["message"].as_str().unwrap();
                assert!(message.contains("xhigh"), "{label}: {message}");
            }
        }
    }

    /// `--tool-call-header-newline` at the client: a mock model writes `<`
    /// straight after `<function=bash>` (the measured fault). Without the
    /// rule the block comes back as text; with it, as a tool call.
    #[tokio::test]
    async fn header_newline_returns_the_faulty_block_as_a_tool_call() {
        use crate::serve::engine::BatchedScheduler;
        use crate::serve::tokenizer::MOCK_FUNCTION;
        use crate::serve::tool_calls::HeaderIds;
        fn spell(text: &str) -> impl Iterator<Item = Vec<i32>> + '_ {
            text.bytes().map(|byte| vec![i32::from(byte)])
        }
        let mut reply = vec![vec![262], vec![10], vec![60], vec![MOCK_FUNCTION]];
        reply.extend(spell("=bash>"));
        reply.push(vec![60]);
        reply.extend(spell(
            "<parameter=command>\nls\n</parameter>\n</function>\n",
        ));
        reply.push(vec![263]);
        let reply: Vec<&[i32]> = reply.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        for (mtp, rule) in [(0, false), (0, true), (4, false), (4, true)] {
            let label = format!("mtp={mtp} rule={rule}");
            let prompt = prompt.clone();
            let config = ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            };
            let worker = spawn_worker_batched(move || {
                let ids = HeaderIds::read(&mut MockTokenizer::default())?;
                let backend = FakeBatchBackend {
                    mtp,
                    ..FakeBatchBackend::default()
                };
                let eos = vec![i64::from(MOCK_EOS)];
                let scheduler =
                    BatchedScheduler::new(backend, 2, 4, crate::executor::DEFAULT_MAX_CONTEXT, eos)
                        .with_tool_call_header_newline(rule.then_some(ids));
                let tokenizer = MockTokenizer {
                    encoded: Some(prompt),
                    ..MockTokenizer::default()
                };
                Ok((
                    Box::new(scheduler) as Box<dyn BatchedEngine>,
                    Box::new(tokenizer) as Box<dyn Tokenizer + Send>,
                    Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                ))
            })
            .unwrap();
            let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
            let harness = Harness {
                server,
                _worker: worker,
            };
            let tools = json!([{"type": "function", "function": {"name": "bash"}}]);
            let body = request(user_hi(), json!({"tools": tools, "max_tokens": 256}));
            let (status, value) = chat_json(&harness, body).await;
            assert_eq!(status, StatusCode::OK, "{label}: {value}");
            let choice = &value["choices"][0];
            if !rule {
                assert_eq!(choice["finish_reason"], "stop", "{label}");
                assert!(choice["message"].get("tool_calls").is_none(), "{label}");
                let content = choice["message"]["content"].as_str().unwrap();
                assert!(
                    content.contains("<function=bash><<parameter"),
                    "{label}: {content}"
                );
                continue;
            }
            assert_eq!(choice["finish_reason"], "tool_calls", "{label}: {value}");
            let call = &choice["message"]["tool_calls"][0]["function"];
            assert_eq!(call["name"], "bash", "{label}");
            assert_eq!(call["arguments"], r#"{"command":"ls"}"#, "{label}");
        }
    }

    /// `--thinking-budget` at the client: a mock model reasons for ten
    /// tokens and closes. With a budget of four the reasoning is its first
    /// four tokens and the answer is what the model wrote behind the
    /// forced `</think>`. `reasoning_tokens` counts through the closing
    /// token, as for a reply that closes itself, so it is the budget plus
    /// one. A request that does not think is answered as without the flag.
    #[tokio::test]
    async fn thinking_budget_cuts_the_reasoning_and_the_answer_follows() {
        use crate::serve::engine::{BatchedScheduler, ThinkingBudget};
        const BUDGET: usize = 4;
        let close = thinking::close_id(&mut MockTokenizer::default()).unwrap();
        let mut reply: Vec<Vec<i32>> = "0123456789".bytes().map(|b| vec![i32::from(b)]).collect();
        reply.push(vec![close]);
        reply.extend("\n\nDone.".bytes().map(|b| vec![i32::from(b)]));
        let reply: Vec<&[i32]> = reply.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        for (mtp, budget) in [(0, None), (0, Some(BUDGET)), (4, None), (4, Some(BUDGET))] {
            let label = format!("mtp={mtp} budget={budget:?}");
            let prompt = prompt.clone();
            let config = ServeConfig {
                max_batch: 2,
                ..ServeConfig::default()
            };
            let worker = spawn_worker_batched(move || {
                let backend = FakeBatchBackend {
                    mtp,
                    ..FakeBatchBackend::default()
                };
                let eos = vec![i64::from(MOCK_EOS)];
                let scheduler =
                    BatchedScheduler::new(backend, 2, 4, crate::executor::DEFAULT_MAX_CONTEXT, eos)
                        .with_thinking_budget(
                            budget.map(|tokens| ThinkingBudget::qwen(tokens, close)),
                        );
                let tokenizer = MockTokenizer {
                    encoded: Some(prompt),
                    ..MockTokenizer::default()
                };
                Ok((
                    Box::new(scheduler) as Box<dyn BatchedEngine>,
                    Box::new(tokenizer) as Box<dyn Tokenizer + Send>,
                    Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                ))
            })
            .unwrap();
            let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
            let harness = Harness {
                server,
                _worker: worker,
            };
            let thinks = answered(&harness, json!({"reasoning_effort": "low"}), &label).await;
            let expected = match budget {
                // Token 4, the model's `4`, became the close.
                Some(_) => json!({"finish_reason": "stop", "reasoning": "0123",
                    "content": "56789</think>\n\nDone.",
                    "calls": [], "reasoning_tokens": BUDGET + 1}),
                None => json!({"finish_reason": "stop", "reasoning": "0123456789",
                    "content": "Done.", "calls": [], "reasoning_tokens": 11}),
            };
            assert_eq!(thinks, expected, "{label}");
            // A start-group member's thinking decision reaches the scheduler too.
            let group = json!({"reasoning_effort": "low",
                "start_group": {"id": "g", "count": 1, "index": 0}});
            assert_eq!(
                answered(&harness, group, &label).await,
                expected,
                "{label}: group"
            );
            let plain = answered(&harness, json!({"reasoning_effort": "none"}), &label).await;
            assert_eq!(plain["reasoning"], "", "{label}");
            assert_eq!(plain["reasoning_tokens"], Value::Null, "{label}");
            assert!(
                plain["content"].as_str().unwrap().starts_with("0123456789"),
                "{label}: {plain}"
            );
        }
    }

    #[tokio::test]
    async fn inkling2_loopback_http_sse_streams_reasoning_content_and_tool_calls() {
        use crate::serve::tokenizer::{MOCK_INKLING2_END_SAMPLING, mock_inkling2_reply_ids};

        let quoted = "<|content_thinking|>not real<|end_message|>";
        let reply = format!(
            "{}Checking weather and quoting {quoted}.{}\
             {}{}Let me look that up. {}\
             {}get_weather{}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"SF\"}}}}{}\
             {}get_weather{}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"NYC\"}}}}{}\
             {}",
            inkling2::CONTENT_THINKING,
            inkling2::END_MESSAGE,
            inkling2::MESSAGE_MODEL,
            inkling2::CONTENT_TEXT,
            inkling2::END_MESSAGE,
            inkling2::MESSAGE_MODEL,
            inkling2::CONTENT_INVOKE_TOOL_JSON,
            inkling2::END_MESSAGE,
            inkling2::MESSAGE_MODEL,
            inkling2::CONTENT_INVOKE_TOOL_JSON,
            inkling2::END_MESSAGE,
            inkling2::CONTENT_MODEL_END_SAMPLING,
        );
        let reply_ids = mock_inkling2_reply_ids(&reply);
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            reply_format: ReplyFormat::Inkling2,
            ..ServeConfig::default()
        };
        let worker = spawn_worker(vec![i64::from(MOCK_INKLING2_END_SAMPLING)], move || {
            let engine = MockEngine {
                reply: reply_ids,
                ..MockEngine::default()
            };
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer>,
                Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        let harness = Harness {
            server,
            _worker: worker,
        };

        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }]);
        let req_body = json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "Weather in SF and NYC?"}],
            "tools": tools,
            "reasoning_effort": 0.7,
            "temperature": 0,
            "max_tokens": 512,
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let response = post(&harness, Bytes::from(req_body.to_string())).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let payloads = sse_payloads(&text(response).await);
        assert_eq!(payloads.last().unwrap(), "[DONE]");
        let chunks: Vec<Value> = payloads[..payloads.len() - 1]
            .iter()
            .map(|p| serde_json::from_str(p).unwrap())
            .collect();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut finish_reason = None;
        for chunk in &chunks {
            if let Some(choice) = chunk["choices"].get(0) {
                let delta = &choice["delta"];
                if let Some(r) = delta["reasoning_content"].as_str() {
                    reasoning.push_str(r);
                }
                if let Some(c) = delta["content"].as_str() {
                    content.push_str(c);
                }
                if let Some(tc) = delta["tool_calls"].as_array() {
                    calls.extend(tc.iter().cloned());
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    finish_reason = Some(reason.to_owned());
                }
            }
        }
        assert_eq!(reasoning, format!("Checking weather and quoting {quoted}."));
        assert_eq!(content, "Let me look that up. ");
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["index"], 0);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"SF"}"#);
        assert_eq!(calls[1]["index"], 1);
        assert_eq!(calls[1]["function"]["name"], "get_weather");
        assert_eq!(calls[1]["function"]["arguments"], r#"{"city":"NYC"}"#);
        let usage = chunks.last().unwrap();
        assert!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .is_some_and(|n| n > 0),
            "expected reasoning_tokens in usage chunk: {usage}"
        );

        // Non-streaming request without tools or thinking still strips Inkling-2 framing.
        let plain_reply = mock_inkling2_reply_ids(&format!(
            "{}Just plain answer.{}{}",
            inkling2::CONTENT_TEXT,
            inkling2::END_MESSAGE,
            inkling2::CONTENT_MODEL_END_SAMPLING,
        ));
        let plain_config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            reply_format: ReplyFormat::Inkling2,
            ..ServeConfig::default()
        };
        let plain_worker = spawn_worker(vec![i64::from(MOCK_INKLING2_END_SAMPLING)], move || {
            let engine = MockEngine {
                reply: plain_reply,
                ..MockEngine::default()
            };
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer>,
                Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let plain_server =
            Server::start("127.0.0.1:0".parse().unwrap(), plain_config, &plain_worker).unwrap();
        let plain_harness = Harness {
            server: plain_server,
            _worker: plain_worker,
        };
        let plain_body = json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 64
        });
        let resp = post(&plain_harness, Bytes::from(plain_body.to_string())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&text(resp).await).unwrap();
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "Just plain answer."
        );
        assert!(
            body["choices"][0]["message"]
                .get("reasoning_content")
                .is_none()
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert!(
            body["usage"].get("completion_tokens_details").is_none(),
            "non-thinking Inkling-2 turn should omit reasoning_tokens: {body}"
        );
    }

    #[tokio::test]
    async fn inkling2_thinking_budget_uses_end_message_token() {
        use crate::serve::engine::{BatchedScheduler, ThinkingBudget};
        use crate::serve::tokenizer::{
            MOCK_INKLING2_CONTENT_TEXT, MOCK_INKLING2_CONTENT_THINKING, MOCK_INKLING2_END_MESSAGE,
            MOCK_INKLING2_END_SAMPLING, MOCK_INKLING2_MESSAGE_MODEL,
        };

        let close = thinking::close_id(&mut MockTokenizer::inkling2()).unwrap();
        assert_eq!(close, MOCK_INKLING2_END_MESSAGE);
        let open = thinking::open_id_for(ReplyFormat::Inkling2, &mut MockTokenizer::inkling2())
            .unwrap()
            .unwrap();
        assert_eq!(open, MOCK_INKLING2_CONTENT_THINKING);
        let stop_ids = inkling2::stop_token_ids(&mut MockTokenizer::inkling2()).unwrap();
        assert!(stop_ids.contains(&i64::from(MOCK_INKLING2_END_SAMPLING)));

        // Prompt 1 generates: <|content_thinking|>0123456789<|end_message|><|message_model|><|content_text|>OK<|end_message|>
        // With budget=5 (counting reasoning content tokens after <|content_thinking|>),
        // '5' is replaced with <|end_message|>, leaving exact reasoning_content "01234".
        let mut reply: Vec<Vec<i32>> = vec![vec![MOCK_INKLING2_CONTENT_THINKING]];
        reply.extend("0123456789".bytes().map(|b| vec![i32::from(b)]));
        reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        reply.push(vec![MOCK_INKLING2_MESSAGE_MODEL]);
        reply.push(vec![MOCK_INKLING2_CONTENT_TEXT]);
        reply.extend("OK".bytes().map(|b| vec![i32::from(b)]));
        reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        reply.push(vec![MOCK_INKLING2_END_SAMPLING]);
        let slices: Vec<&[i32]> = reply.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&slices);

        // Prompt 2: thinking-enabled request where the model skips thinking and emits
        // <|content_text|>0123456789<|end_message|> directly; budget must NOT truncate it.
        let mut direct_reply: Vec<Vec<i32>> = vec![vec![MOCK_INKLING2_CONTENT_TEXT]];
        direct_reply.extend("0123456789".bytes().map(|b| vec![i32::from(b)]));
        direct_reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        direct_reply.push(vec![MOCK_INKLING2_END_SAMPLING]);
        let direct_slices: Vec<&[i32]> = direct_reply.iter().map(Vec::as_slice).collect();
        let direct_prompt = FakeBatchBackend::scripted_prompt(&direct_slices);

        let run_case = |scripted: Vec<i64>, stop: Vec<i64>| async move {
            let config = ServeConfig {
                model: "inkling-2-mini".to_owned(),
                max_batch: 2,
                reply_format: ReplyFormat::Inkling2,
                ..ServeConfig::default()
            };
            let worker = spawn_worker_batched(move || {
                let backend = FakeBatchBackend::default();
                let scheduler = BatchedScheduler::new(
                    backend,
                    2,
                    4,
                    crate::executor::DEFAULT_MAX_CONTEXT,
                    stop,
                )
                .with_thinking_budget(Some(ThinkingBudget::with_open(5, open, close)));
                let tokenizer = MockTokenizer {
                    encoded: Some(scripted),
                    ..MockTokenizer::inkling2()
                };
                Ok((
                    Box::new(scheduler) as Box<dyn BatchedEngine>,
                    Box::new(tokenizer) as Box<dyn Tokenizer + Send>,
                    Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer + Send>,
                ))
            })
            .unwrap();
            let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
            let harness = Harness {
                server,
                _worker: worker,
            };
            let req_body = json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "think"}],
                "reasoning_effort": "high",
                "temperature": 0,
                "max_tokens": 64
            });
            let resp = post(&harness, Bytes::from(req_body.to_string())).await;
            assert_eq!(resp.status(), StatusCode::OK);
            serde_json::from_str::<Value>(&text(resp).await).unwrap()
        };

        let body = run_case(prompt, stop_ids.clone()).await;
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "01234");
        assert_eq!(body["choices"][0]["message"]["content"], "6789OK");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            5
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");

        let direct_body = run_case(direct_prompt, stop_ids).await;
        assert!(
            direct_body["choices"][0]["message"]
                .get("reasoning_content")
                .is_none()
        );
        assert_eq!(
            direct_body["choices"][0]["message"]["content"],
            "0123456789"
        );
        assert!(
            direct_body["usage"]
                .get("completion_tokens_details")
                .is_none()
        );
        assert_eq!(direct_body["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn nonstreaming_qwen_thinking_uses_o1_decode_calls_and_preserves_fields() {
        struct CountingTokenizer {
            inner: MockTokenizer,
            calls: Arc<AtomicUsize>,
            expose_token_ids: bool,
        }
        impl Tokenizer for CountingTokenizer {
            fn encode_chat(
                &mut self,
                messages: &[super::super::openai::Message],
                tools: &[Value],
                chat_template_kwargs: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                self.inner
                    .encode_chat(messages, tools, chat_template_kwargs)
            }
            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.decode(ids)
            }
            fn token_ids(
                &mut self,
                added: &str,
                plain: &[&str],
            ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
                if self.expose_token_ids {
                    self.inner.token_ids(added, plain)
                } else {
                    Ok((None, vec![Vec::new(); plain.len()]))
                }
            }
        }

        // 128-token Qwen thinking reply: 60 reasoning bytes + `</think>` + `\n\n` + 65 answer bytes.
        let think_close =
            thinking::close_id_for(ReplyFormat::Qwen, &mut MockTokenizer::default()).unwrap();
        let reasoning_text = "r".repeat(60);
        let answer_text = "A".repeat(65);
        let mut ids: Vec<i32> = reasoning_text.bytes().map(i32::from).collect();
        ids.push(think_close);
        ids.extend("\n\n".bytes().map(i32::from));
        ids.extend(answer_text.bytes().map(i32::from));
        assert_eq!(ids.len(), 128);

        let calls = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingTokenizer {
                inner: MockTokenizer::default(),
                calls: Arc::clone(&calls),
                expose_token_ids: true,
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 1,
            events,
            stream: false,
            thinking: true,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        for &tok in &ids {
            tx.send(DetokMsg::Tokens {
                id: 1,
                tokens: vec![tok],
            })
            .unwrap();
        }
        tx.send(DetokMsg::Finish { id: 1, stop: true }).unwrap();
        drop(tx);
        thread.join().unwrap();

        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "128-token nonstreaming thinking reply must use O(1) decode calls"
        );
        let mut discarded_deltas = 0usize;
        let mut finished = None;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                Event::Delta(_) | Event::Reasoning(_) | Event::ToolCall(_) => {
                    discarded_deltas += 1;
                }
                Event::Finished {
                    text,
                    reasoning,
                    reasoning_tokens,
                    completion_tokens,
                    ..
                } => {
                    finished = Some((text, reasoning, reasoning_tokens, completion_tokens));
                }
                Event::Started { .. } | Event::Tokenized(_) | Event::Aborted | Event::Failed(_) => {
                    panic!("unexpected event")
                }
            }
        }
        assert_eq!(discarded_deltas, 0);
        assert_eq!(
            finished,
            Some((
                answer_text.clone(),
                Some(reasoning_text.clone()),
                Some(61),
                128
            ))
        );

        // Also verify unclosed 128-token thinking reply (no `</think>`) uses 1 decode call.
        let calls_unclosed = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingTokenizer {
                inner: MockTokenizer::default(),
                calls: Arc::clone(&calls_unclosed),
                expose_token_ids: true,
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 2,
            events,
            stream: false,
            thinking: true,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 1,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        for _ in 0..128 {
            tx.send(DetokMsg::Tokens {
                id: 2,
                tokens: vec![i32::from(b'A')],
            })
            .unwrap();
        }
        tx.send(DetokMsg::Finish { id: 2, stop: false }).unwrap();
        drop(tx);
        thread.join().unwrap();
        assert_eq!(calls_unclosed.load(Ordering::Relaxed), 1);
        let mut unclosed_finished = None;
        while let Some(ev) = rx.blocking_recv() {
            if let Event::Finished {
                text,
                reasoning,
                reasoning_tokens,
                completion_tokens,
                ..
            } = ev
            {
                unclosed_finished = Some((text, reasoning, reasoning_tokens, completion_tokens));
            }
        }
        assert_eq!(
            unclosed_finished,
            Some((String::new(), Some("A".repeat(128)), Some(128), 128))
        );

        // Fallback when tokenizer does not expose `token_ids`: binary search still bounds
        // decodes at O(log N) and produces exact reasoning_tokens.
        let calls_fallback = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingTokenizer {
                inner: MockTokenizer::default(),
                calls: Arc::clone(&calls_fallback),
                expose_token_ids: false,
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 3,
            events,
            stream: false,
            thinking: true,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        for &tok in &ids {
            tx.send(DetokMsg::Tokens {
                id: 3,
                tokens: vec![tok],
            })
            .unwrap();
        }
        tx.send(DetokMsg::Finish { id: 3, stop: true }).unwrap();
        drop(tx);
        thread.join().unwrap();
        assert!(
            calls_fallback.load(Ordering::Relaxed) <= 10,
            "fallback binary search should stay O(log N), got {}",
            calls_fallback.load(Ordering::Relaxed)
        );
        let mut fallback_rt = None;
        while let Some(ev) = rx.blocking_recv() {
            if let Event::Finished {
                reasoning_tokens, ..
            } = ev
            {
                fallback_rt = Some(reasoning_tokens);
            }
        }
        assert_eq!(fallback_rt, Some(Some(61)));
    }

    #[tokio::test]
    async fn serial_http_worker_aborts_long_prefill_on_disconnect_and_unblocks_next_request() {
        struct ChunkedPrefillSerialEngine {
            chunks_run_req1: Arc<AtomicUsize>,
            chunk1_entered: Arc<std::sync::Barrier>,
            allow_chunk1_finish: Arc<std::sync::Barrier>,
            calls: usize,
        }
        impl Engine for ChunkedPrefillSerialEngine {
            fn generate(
                &mut self,
                prompt_ids: &[i64],
                max_tokens: usize,
                eos_ids: &[i64],
                emit: &mut dyn FnMut(&[i32]) -> bool,
            ) -> Result<GenerateOutcome, ApiError> {
                self.generate_with_cancel(prompt_ids, max_tokens, eos_ids, emit, &mut || false)
            }

            fn generate_with_cancel(
                &mut self,
                prompt_ids: &[i64],
                _max_tokens: usize,
                _eos_ids: &[i64],
                emit: &mut dyn FnMut(&[i32]) -> bool,
                should_abort: &mut dyn FnMut() -> bool,
            ) -> Result<GenerateOutcome, ApiError> {
                self.calls += 1;
                if self.calls == 1 {
                    for (index, _chunk) in prompt_ids.chunks(2).enumerate() {
                        if should_abort() {
                            return Ok(GenerateOutcome::Aborted);
                        }
                        self.chunks_run_req1.fetch_add(1, Ordering::SeqCst);
                        if index == 0 {
                            self.chunk1_entered.wait();
                            self.allow_chunk1_finish.wait();
                        }
                        if should_abort() {
                            return Ok(GenerateOutcome::Aborted);
                        }
                    }
                }
                for tok in mock_reply_ids("second ok") {
                    if !emit(&[tok]) {
                        return Ok(GenerateOutcome::Aborted);
                    }
                }
                Ok(GenerateOutcome::Finished { stop: true })
            }
        }

        let chunks_run_req1 = Arc::new(AtomicUsize::new(0));
        let chunk1_entered = Arc::new(std::sync::Barrier::new(2));
        let allow_chunk1_finish = Arc::new(std::sync::Barrier::new(2));
        let engine = ChunkedPrefillSerialEngine {
            chunks_run_req1: Arc::clone(&chunks_run_req1),
            chunk1_entered: Arc::clone(&chunk1_entered),
            allow_chunk1_finish: Arc::clone(&allow_chunk1_finish),
            calls: 0,
        };
        let tokenizer = MockTokenizer {
            encoded: Some((1..=10).collect()),
            ..MockTokenizer::default()
        };
        let worker = spawn_worker(vec![i64::from(MOCK_EOS)], move || {
            Ok((
                Box::new(engine) as Box<dyn Engine>,
                Box::new(tokenizer) as Box<dyn Tokenizer>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap();
        let server = Server::start(
            "127.0.0.1:0".parse().unwrap(),
            ServeConfig::default(),
            &worker,
        )
        .unwrap();
        let harness = Harness {
            server,
            _worker: worker,
        };

        let first = tokio::spawn({
            let addr = harness.server.address;
            async move {
                let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
                let body = chat_body(r#","stream":true,"max_tokens":16"#);
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                use tokio::io::AsyncWriteExt;
                stream.write_all(req.as_bytes()).await.unwrap();
                stream.write_all(&body).await.unwrap();
                // Wait until chunk 1 of prefill has started, then drop socket to disconnect.
                tokio::task::spawn_blocking(move || chunk1_entered.wait())
                    .await
                    .unwrap();
                drop(stream);
            }
        });
        first.await.unwrap();
        // Give hyper a moment to detect TCP close and drop the response future (tripping CancelLease).
        tokio::time::sleep(Duration::from_millis(50)).await;
        allow_chunk1_finish.wait();

        // Second request must complete promptly without waiting for chunks 2..5 of request 1.
        let second = tokio::time::timeout(
            Duration::from_secs(5),
            post(&harness, chat_body(r#","max_tokens":16"#)),
        )
        .await
        .expect("second serial request timed out behind disconnected prefill");
        assert_eq!(second.status(), StatusCode::OK);
        let value: Value = serde_json::from_str(&text(second).await).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], "second ok");
        assert_eq!(
            chunks_run_req1.load(Ordering::SeqCst),
            1,
            "disconnected serial request must abort after chunk 1"
        );
        assert!(!harness._worker.is_dead());
    }

    #[test]
    fn detok_uses_o1_think_close_id_and_propagates_fallback_error() {
        struct CountingThinkTokenizer {
            calls: Arc<AtomicUsize>,
            fail_fallback: bool,
            expose_close_id: bool,
        }
        const CLOSE_ID: i32 = 9001;
        impl Tokenizer for CountingThinkTokenizer {
            fn encode_chat(
                &mut self,
                _messages: &[super::super::openai::Message],
                _tools: &[Value],
                _chat_template_kwargs: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                Ok(vec![1, 2])
            }
            fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if self.fail_fallback && n >= 2 {
                    return Err(TokenizerError::helper("simulated fallback decode failure"));
                }
                let mut out = String::new();
                for &id in ids {
                    if id == CLOSE_ID {
                        out.push_str(thinking::CLOSE);
                    } else {
                        out.push(char::from_u32(id as u32).unwrap_or('?'));
                    }
                }
                Ok(out)
            }
            fn token_ids(
                &mut self,
                added: &str,
                plain: &[&str],
            ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
                let id =
                    (self.expose_close_id && added == "</think>").then_some(i64::from(CLOSE_ID));
                Ok((id, vec![Vec::new(); plain.len()]))
            }
        }

        // 1) Streaming Qwen with known `</think>` ID uses O(1) ID lookup (0 extra decodes)
        //    and coalesces multiple queued `Tokens` batches into a single decode call!
        let calls = Arc::new(AtomicUsize::new(0));
        let (tx, _notices, thread) = spawn_detok_thread_with_options(
            Box::new(CountingThinkTokenizer {
                calls: Arc::clone(&calls),
                fail_fallback: false,
                expose_close_id: true,
            }),
            None,
            true,
        );
        let (events, mut rx) = mpsc::unbounded_channel();
        tx.send(DetokMsg::Register {
            id: 1,
            events,
            stream: true,
            thinking: true,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        // Queue 3 Tokens batches back-to-back covering reasoning + `</think>` + answer.
        tx.send(DetokMsg::Tokens {
            id: 1,
            tokens: vec![i32::from(b'a'), i32::from(b'b')],
        })
        .unwrap();
        tx.send(DetokMsg::Tokens {
            id: 1,
            tokens: vec![CLOSE_ID],
        })
        .unwrap();
        tx.send(DetokMsg::Tokens {
            id: 1,
            tokens: vec![i32::from(b'o'), i32::from(b'k')],
        })
        .unwrap();
        tx.send(DetokMsg::Finish { id: 1, stop: true }).unwrap();
        drop(tx);
        thread.join().unwrap();

        let mut finished = None;
        while let Some(ev) = rx.blocking_recv() {
            if let Event::Finished {
                reasoning_tokens,
                text,
                reasoning,
                ..
            } = ev
            {
                finished = Some((reasoning_tokens, text, reasoning));
            }
        }
        assert_eq!(
            finished,
            Some((Some(3), "ok".to_owned(), Some("ab".to_owned())))
        );
        // 3 per-step streaming decodes + 1 finish, with zero extra `</think>` fallback decodes.
        assert!(
            calls.load(Ordering::Relaxed) <= 4,
            "expected <= 4 decode calls with O(1) close ID, got {}",
            calls.load(Ordering::Relaxed)
        );

        // 2) Astra B32: when `</think>` ID is unknown and fallback binary-search decode fails
        //    in buffered mode, emit `Event::Failed` instead of silently returning `reasoning_tokens: None`.
        let calls_err = Arc::new(AtomicUsize::new(0));
        let (tx2, _notices2, thread2) = spawn_detok_thread_with_options(
            Box::new(CountingThinkTokenizer {
                calls: Arc::clone(&calls_err),
                fail_fallback: true,
                expose_close_id: false,
            }),
            None,
            true,
        );
        let (events2, mut rx2) = mpsc::unbounded_channel();
        tx2.send(DetokMsg::Register {
            id: 2,
            events: events2,
            stream: false,
            thinking: true,
            reply_format: ReplyFormat::Qwen,
            tools: Vec::new(),
            prompt_tokens: 4,
            cached_tokens: 0,
            started: Instant::now(),
            inflight: InFlight::single(Arc::new(AtomicUsize::new(1))),
        })
        .unwrap();
        tx2.send(DetokMsg::Tokens {
            id: 2,
            tokens: vec![i32::from(b'a'), CLOSE_ID, i32::from(b'x')],
        })
        .unwrap();
        tx2.send(DetokMsg::Finish { id: 2, stop: true }).unwrap();
        drop(tx2);
        thread2.join().unwrap();

        let mut saw_failed = false;
        while let Some(ev) = rx2.blocking_recv() {
            if matches!(ev, Event::Failed(_)) {
                saw_failed = true;
            }
        }
        assert!(
            saw_failed,
            "fallback reasoning-token decode error must emit Event::Failed"
        );
    }
}
