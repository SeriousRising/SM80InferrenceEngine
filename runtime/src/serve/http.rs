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
use super::openai::{
    ApiError, ChatRequest, SamplingPolicy, Usage, chunk_json, completion_json, models_json, parse_chat_request_with_format, sse_done, sse_event, tokenize_json,
    tool_call_json, usage_chunk_json, with_reasoning,
};
use super::thinking::{self, Part, ReplyFormat, ReplyStream};
use super::tokenizer::{MAX_BATCH_IDS, MAX_DECODE_ROWS, Tokenizer, TokenizerError, unmark};
use super::tool_calls::ToolCall;
use crate::executor::DEFAULT_MAX_CONTEXT;
use crate::executor::sample::Sampling;

type BoxError = Box<dyn Error + Send + Sync>;
type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;

pub(super) const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// How long a start group may stay incomplete after its first member.
const GROUP_WAIT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub model: String,
    pub default_max_tokens: usize,
    /// Engine context cap; `max_tokens` above it is clamped to it at parse time.
    pub max_context: usize,
    pub allow_nongreedy_as_greedy: bool,
    /// Defaults for omitted request fields on workers that support sampling.
    pub sampling: Sampling,
    /// The worker uses the sampled batch interface even with a single available slot.
    pub single_slot_sampling: bool,
    /// Separate live KV banks from decode batch width on resident workers.
    pub resident_slots: Option<usize>,
    /// `--model-card-sampling` uses checkpoint defaults for omitted fields.
    pub model_card_sampling: bool,
    /// Requests waiting behind the running one; beyond this, 429.
    pub max_queued: usize,
    /// Requests decoded together (Unit GGG). 1 keeps the original
    /// one-at-a-time worker on the default path.
    pub max_batch: usize,
    /// Whether a request that sends neither `enable_thinking` nor
    /// `reasoning_effort` thinks (`--thinking`).
    pub thinking: bool,
    /// Opt-in fast tokenizer/IPC path (`--fast-tokenizer-ipc`):
    /// tokenizer prefix+exact cache, pipelined prompt encoder, fast stream/non-stream
    /// detokenization, and `TCP_NODELAY`.
    pub fast_tokenizer_ipc: bool,
    /// Reply wire format.
    pub reply_format: ReplyFormat,
}

impl ServeConfig {
    pub(super) fn admission_slots(&self) -> usize {
        self.resident_slots.unwrap_or(self.max_batch).max(1)
    }
    /// How requests' sampling fields are treated (docs/sampling.md).
    pub fn sampling_policy(&self) -> SamplingPolicy {
        if self.allow_nongreedy_as_greedy {
            SamplingPolicy::Ignore
        } else if self.max_batch > 1 || self.single_slot_sampling {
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
            single_slot_sampling: false,
            resident_slots: None,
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
        worker_id: u64,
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
        token_ids: Vec<i32>,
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
                        &dead,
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
pub(super) fn fit_max_tokens(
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
    dead: &AtomicBool,
) -> bool {
    let Job {
        request,
        events,
        cancel,
        _inflight,
        reply_format,
        tokenize_only,
        ..
    } = job;
    let send = |event: Event| events.send(event).is_ok();
    // Notices queued before this job belong to earlier requests whose
    // engine work already ended; the detok thread already delivered
    // their terminal events, so they free nothing here.
    while notices.try_recv().is_ok() {}
    if cancel.load(Ordering::Relaxed) {
        drop(_inflight);
        let _ = send(Event::Aborted);
        return false;
    }
    if !tokenize_only
        && (request.thinking_budget.is_some() || request.thinking_answer_reserve.is_some())
    {
        drop(_inflight);
        let _ = send(Event::Failed(ApiError::bad_request(
            "thinking_budget and thinking_answer_reserve require the batched or DFlash2 serving path",
        )));
        return false;
    }
    let started = Instant::now();
    let prompt = tokenizer
        .encode_chat(
            &request.messages,
            &request.tools,
            request.chat_template_kwargs.as_ref(),
        )
        .map_err(|e| tokenizer_api_error("tokenization", e));
    if tokenize_only {
        drop(_inflight);
        let _ = send(match prompt {
            Ok(ids) => Event::Tokenized(ids),
            Err(error) => Event::Failed(error),
        });
        return false;
    }
    let (prompt_ids, max_tokens) = match prompt.and_then(|ids| {
        let cap = fit_max_tokens(request.max_tokens, |cap| engine.validate(ids.len(), cap))?;
        Ok((ids, cap))
    }) {
        Ok(fitted) => fitted,
        Err(error) => {
            drop(_inflight);
            let _ = send(Event::Failed(error));
            return false;
        }
    };
    let prompt_tokens = prompt_ids.len();
    if !send(Event::Started {
        worker_id: id,
        prompt_tokens,
    }) {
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
        return_token_ids: request.return_token_ids,
        thinking: request.thinking,
        reply_format,
        tools: request.tools,
        prompt_tokens,
        cached_tokens: 0,
        started,
        inflight: _inflight,
    });
    if registered.is_err() {
        dead.store(true, Ordering::Release);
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
                dead.store(true, Ordering::Release);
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
                dead.store(true, Ordering::Release);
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
            dead.store(true, Ordering::Release);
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
        return_token_ids: bool,
        /// The reply starts with reasoning, up to `</think>`.
        thinking: bool,
        /// Wire format of generated replies.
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
    /// `</think>`, once counted.
    reasoning_tokens: Option<usize>,
    content: String,
    calls: Vec<ToolCall>,
}

/// Per-request state owned by the detokenization thread: the pieces
/// the old synchronous `ActiveJob` held, moved off the engine thread.
struct DetokState {
    events: mpsc::UnboundedSender<Event>,
    stream: bool,
    return_token_ids: bool,
    reply_format: ReplyFormat,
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
    fn buffered(&self, fast_detok: bool) -> bool {
        !self.stream && fast_detok
    }
    /// Releases the in-flight admission lease before delivering a terminal
    /// event so a client that immediately sends a follow-up request after
    /// receiving the completed response cannot race a 429 against our drop.
    fn finish_with(self, event: Event) {
        let Self {
            events, _inflight, ..
        } = self;
        drop(_inflight);
        let _ = events.send(event);
    }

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
        qwen_think_close_id: Option<i32>,
        text: String,
        window: usize,
        from: usize,
    ) -> Result<bool, TokenizerError> {
        let reasoning = |state: &Self| {
            state
                .reply
                .as_ref()
                .is_some_and(|reply| !reply.stream.answering())
        };
        let was_reasoning = reasoning(self);
        let delivered = self.deliver(text, false);
        let is_reasoning = reasoning(self);
        if was_reasoning && !is_reasoning && self.reply_format == ReplyFormat::Qwen {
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
        Ok(delivered)
    }

    /// Applies decoded text to `reply` without sending intermediate delta events
    /// (used for buffered non-streaming replies whose handler only reads `Finished`).
    fn parse_buffered(&mut self, text: String) {
        let Some(reply) = &mut self.reply else {
            return;
        };
        for part in reply.stream.complete(&text) {
            match part {
                Part::Reasoning(text) => reply.reasoning.push_str(&text),
                Part::Content(text) => reply.content.push_str(&text),
                Part::Call(call) => reply.calls.push(call),
            }
        }
    }

    /// Computes exact `reasoning_tokens` for a non-streaming reply whose token
    /// IDs were buffered until `Finish`, using O(1) tokenizer calls in the common
    /// case (0 extra decodes when the `</think>` ID is known;
    /// O(log N) binary search fallback for custom tokenizers without `token_ids`).
    fn count_buffered_reasoning_tokens(
        &mut self,
        tokenizer: &mut dyn Tokenizer,
        qwen_think_close_id: Option<i32>,
    ) -> Result<(), TokenizerError> {
        let Some(reply) = &mut self.reply else {
            return Ok(());
        };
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
    let mut qwen_think_close_id: Option<Option<i32>> = None;
    let mut pending = None;
    while let Some(message) = pending.take().or_else(|| rx.recv().ok()) {
        match message {
            DetokMsg::Register {
                id,
                events,
                stream,
                return_token_ids,
                thinking,
                reply_format,
                tools,
                prompt_tokens,
                cached_tokens,
                started,
                inflight,
            } => {
                if reply_format == ReplyFormat::Qwen && thinking && qwen_think_close_id.is_none() {
                    qwen_think_close_id = Some(thinking::close_id(tokenizer).ok());
                }
                let needs_reply = thinking || !tools.is_empty();
                states.insert(
                    id,
                    DetokState {
                        events,
                        stream,
                        return_token_ids,
                        reply_format,
                        ids: Vec::new(),
                        detokenizer: WindowDetokenizer::new(),
                        reply: needs_reply.then(|| Reply {
                            stream: ReplyStream::with_format(reply_format, thinking, tools),
                            thinking,
                            reasoning: String::new(),
                            reasoning_tokens: None,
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
                if first.buffered(fast_detok) {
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
                        state.finish_with(Event::Failed(tokenizer_api_error(
                            "detokenization",
                            error,
                        )));
                    } else {
                        state.log("aborted");
                        drop(state);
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
                        if state.buffered(fast_detok) {
                            if state.events.is_closed() {
                                state.log("aborted");
                                continue;
                            }
                            state.parse_buffered(tail);
                            let qwen_close = qwen_think_close_id.flatten();
                            if let Err(error) =
                                state.count_buffered_reasoning_tokens(tokenizer, qwen_close)
                            {
                                state.log("detokenize_failed");
                                state.finish_with(Event::Failed(tokenizer_api_error(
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
                        let prompt_tokens = state.prompt_tokens;
                        let cached_tokens = state.cached_tokens;
                        let (text, reasoning, reasoning_tokens, tool_calls) =
                            match state.reply.take() {
                                Some(reply) => (
                                    reply.content,
                                    Some(reply.reasoning).filter(|text| !text.is_empty()),
                                    if reply.stream.answering() {
                                        reply.reasoning_tokens
                                    } else {
                                        Some(completion_tokens)
                                    },
                                    reply.calls,
                                ),
                                None => (unmark(text), None, None, Vec::new()),
                            };
                        let token_ids = if state.return_token_ids {
                            std::mem::take(&mut state.ids)
                        } else {
                            Vec::new()
                        };
                        state.finish_with(Event::Finished {
                            token_ids,
                            finish_reason: if !tool_calls.is_empty() {
                                "tool_calls"
                            } else if stop {
                                "stop"
                            } else {
                                "length"
                            },
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                            text,
                            reasoning,
                            tool_calls,
                        });
                    }
                    Err(error) => {
                        state.log("detokenize_failed");
                        state.finish_with(Event::Failed(tokenizer_api_error(
                            "detokenization",
                            error,
                        )));
                    }
                }
            }
            DetokMsg::Abort { id } => {
                if let Some(state) = states.remove(&id) {
                    state.log("aborted");
                    state.finish_with(Event::Aborted);
                }
            }
            DetokMsg::Fail { id, error } => {
                if let Some(state) = states.remove(&id) {
                    state.log("group_failed");
                    state.finish_with(Event::Failed(error));
                }
            }
            DetokMsg::FailAll { ids, error } => {
                eprintln!("sm80-serve: engine failed ({error}); marking engine dead");
                for id in ids {
                    if let Some(state) = states.remove(&id) {
                        state.log("engine_failed");
                        state.finish_with(Event::Failed(error.clone()));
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
    dead: &AtomicBool,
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
        drop(_inflight);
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
        thinking_budget: request.thinking_budget,
        thinking_answer_reserve: request.thinking_answer_reserve,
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
                return_token_ids: request.return_token_ids,
                thinking: request.thinking,
                reply_format,
                tools: request.tools,
                prompt_tokens,
                cached_tokens,
                started,
                inflight: _inflight,
            });
            if registered.is_err() {
                dead.store(true, Ordering::Release);
                let error = ApiError::internal("detokenization thread is not running");
                let _ = engine.cancel(id);
                let _ = send(Event::Failed(error.clone()));
                return AdmitOutcome::Fatal(error);
            }
            let _ = send(Event::Started {
                worker_id: id,
                prompt_tokens,
            });
            AdmitOutcome::Active(Box::new(ActiveJob { id, cancel }))
        }
        Err(error) if error.status == 400 => {
            drop(_inflight);
            let _ = send(Event::Failed(error));
            AdmitOutcome::Rejected
        }
        Err(error) => {
            dead.store(true, Ordering::Release);
            drop(_inflight);
            let _ = send(Event::Failed(error.clone()));
            AdmitOutcome::Fatal(error)
        }
    }
}

const MEMBER_GONE: &str = "a start group member disconnected before the group started";

/// Jobs taken off the channel between two scheduler steps, so a client
/// looping on `/tokenize` cannot keep the engine from stepping.
const JOBS_PER_STEP: usize = 16;
const RESIDENT_PROMPT_FILL_WAIT: Duration = Duration::from_millis(10);
// A cheap size hint before we know the actual token count. Only affects coalescing.
const SHORT_CHAT_BYTES_PER_TOKEN: usize = 4;

/// All tokenizer wakes and replacements before a GPU step share one deadline.
fn remaining_fill_wait(deadline: &mut Option<Instant>, now: Instant) -> Option<Duration> {
    let end = *deadline.get_or_insert(now + RESIDENT_PROMPT_FILL_WAIT);
    end.checked_duration_since(now)
        .filter(|wait| !wait.is_zero())
}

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

/// One encoder processes a bounded queue of prompts in dispatch order.
/// Cancellation can release an HTTP reservation while its encode is in flight.
struct PromptEncoder {
    inputs: std_mpsc::SyncSender<PromptInput>,
    outputs: std_mpsc::Receiver<PromptOutput>,
    pending: VecDeque<u64>,
    max_inflight: usize,
}

impl PromptEncoder {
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
    // The encoder takes ownership of messages before the admission loop sees them.
    single_text_bytes: Option<usize>,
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
    let single_text_bytes = match job.request.messages.as_slice() {
        [m] if !m.native_fallback && m.extra.is_empty() && job.request.tools.is_empty() => {
            Some(m.content.len())
        }
        _ => None,
    };
    let waiting = WaitingJob {
        job,
        ticket,
        started,
        prompt: PromptState::Unencoded,
        single_text_bytes,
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
        let Queued::Tokenize(waiting) = queue.remove(position).expect("position just found") else {
            unreachable!()
        };
        let Job {
            events, _inflight, ..
        } = waiting.job;
        drop(_inflight);
        let _ = events.send(match ids {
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
    dead: &AtomicBool,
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
            thinking_budget: member.job.request.thinking_budget,
            thinking_answer_reserve: member.job.request.thinking_answer_reserve,
        })
        .collect();
    let cached_tokens = match engine.submit_group_cached(submitted, &hints) {
        Ok(cached_tokens) => cached_tokens,
        Err(error) => {
            if error.status != 400 {
                dead.store(true, Ordering::Release);
            }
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
        let _ = events.send(Event::Started {
            worker_id: id,
            prompt_tokens,
        });
        detok
            .send(DetokMsg::Register {
                id,
                events,
                stream: request.stream,
                return_token_ids: request.return_token_ids,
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
    dead: &AtomicBool,
) -> bool {
    let mut actives: Vec<ActiveJob> = Vec::new();
    let mut queue: VecDeque<Queued> = VecDeque::new();
    let mut next_id: u64 = 1;
    let mut ticket = 0;
    let mut channel_closed = false;
    let mut events: Vec<BatchEvent> = Vec::new();
    let mut fill_deadline = None;
    let fail_fatal = |actives: Vec<ActiveJob>,
                      queue: &mut VecDeque<Queued>,
                      mut rx: mpsc::UnboundedReceiver<Job>,
                      error: ApiError|
     -> bool {
        // A client can request health as soon as it receives the first terminal error.
        dead.store(true, Ordering::Release);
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
        let mut pending_fill = false;
        while let Some((position, need)) = queue
            .iter()
            .enumerate()
            .find_map(|(position, entry)| entry.admission_slots().map(|need| (position, need)))
        {
            if engine.capacity() < need {
                break;
            }
            let entry = &queue[position];
            if entry
                .jobs()
                .iter()
                .any(|waiting| !matches!(waiting.prompt, PromptState::Ready(_)))
            {
                if let Queued::Single(waiting) = entry
                    && let Some(chunk) = engine.initial_resident_chunk()
                    && waiting
                        .single_text_bytes
                        .is_some_and(|len| len <= chunk.saturating_mul(SHORT_CHAT_BYTES_PER_TOKEN))
                {
                    pending_fill = true;
                }
                break;
            }
            match queue.remove(position).expect("position just found") {
                Queued::Single(job) => {
                    let id = next_id;
                    next_id += 1;
                    match admit_job(job.into_encoded(), id, engine, detok, dead) {
                        AdmitOutcome::Active(active) => actives.push(*active),
                        AdmitOutcome::Rejected => {}
                        AdmitOutcome::Fatal(error) => {
                            return fail_fatal(actives, &mut queue, rx, error);
                        }
                    }
                }
                Queued::Group { members, .. } => {
                    let encoded = members.into_iter().map(WaitingJob::into_encoded).collect();
                    match admit_group(encoded, &mut next_id, engine, detok, dead) {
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
            if queue.is_empty() && taken == 0 {
                fill_deadline = None;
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
        // Coalesce simple short arrivals during initial prefill. Replacing a cancelled
        // queue head cannot renew this budget, and an established decoder never waits.
        if pending_fill && let Some(wait) = remaining_fill_wait(&mut fill_deadline, Instant::now())
        {
            let _ = wakes.recv_timeout(wait);
            continue;
        }
        events.clear();
        if let Err(error) = engine.step(&mut events) {
            return fail_fatal(actives, &mut queue, rx, error);
        }
        // Prefill can outlast the wait while other prompts are still arriving.
        fill_deadline = None;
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
            let sent = detok.send(DetokMsg::Tokens { id, tokens });
            if sent.is_err() {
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
                engine
                    .resident_slot_limit()
                    .unwrap_or(if fast_tokenizer_ipc { 16 } else { 1 }),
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
                    &dead,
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
            config.admission_slots(),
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
        (&Method::GET, "/v1/models") => {
            let listing = models_json(
                &state.config.model,
                now_seconds(),
                state.config.max_batch > 1,
            );
            json_response(StatusCode::OK, listing)
        }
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
        && group.count > state.config.admission_slots()
    {
        let limit = state
            .config
            .resident_slots
            .map_or("--max-batch", |_| "resident slots");
        return api_error_response(&ApiError::bad_request(format!(
            "start_group.count ({}) exceeds {limit} ({})",
            group.count,
            state.config.admission_slots()
        )));
    }
    let streaming = prepared.stream;
    let include_usage = prepared.include_usage;
    let return_token_ids = prepared.return_token_ids;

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
    let created = now_seconds();
    // `created` keeps ids from repeating in one conversation across a restart.
    let call_id = move |index: usize| format!("call_{created}_{sequence}_{index}");
    let model = state.config.model.clone();

    // Nothing is sent to the client until the worker has tokenized and
    // validated the request, so those failures stay HTTP errors.
    let (prompt_tokens, worker_id) = match events_rx.recv().await {
        Some(Event::Started {
            prompt_tokens,
            worker_id,
        }) => (prompt_tokens, worker_id),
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

    let _ = worker_id;
    let id = format!("chatcmpl-{sequence}");
    if !streaming {
        loop {
            match events_rx.recv().await {
                Some(Event::Delta(_) | Event::Reasoning(_) | Event::ToolCall(_)) => {}
                Some(Event::Finished {
                    token_ids,
                    finish_reason,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    text,
                    reasoning,
                    tool_calls,
                    ..
                }) => {
                    let mut completion = completion_json(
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
                    if return_token_ids {
                        completion["choices"][0]["token_ids"] = token_ids.into();
                    }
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
                    token_ids,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    ..
                }) => {
                    let mut finish =
                        chunk_json(&id, created, &model, json!({}), Some(finish_reason));
                    if return_token_ids {
                        finish["choices"][0]["token_ids"] = token_ids.into();
                    }
                    let _ = send(sse_event(&finish));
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

    use hyper_util::{
        client::legacy::{Client, connect::HttpConnector},
        rt::TokioExecutor,
    };

    use super::*;
    use crate::serve::engine::{BatchedScheduler, FakeBatchBackend, MockEngine, ThinkingBudget};
    use crate::serve::tokenizer::{MOCK_EOS, MOCK_FUNCTION, MockTokenizer, mock_reply_ids};
    use crate::serve::tool_calls::HeaderIds;

    #[test]
    fn replacing_a_waiting_prompt_cannot_extend_the_resident_fill_budget() {
        let start = Instant::now();
        let mut deadline = None;
        for ms in [0, 1, 5, 9, 10, 11, 500] {
            let now = start + Duration::from_millis(ms);
            let wait = remaining_fill_wait(&mut deadline, now);
            assert_eq!(wait, (ms < 10).then(|| Duration::from_millis(10 - ms)));
        }
    }

    struct Harness {
        server: Server,
        worker: WorkerHandle,
    }

    impl Harness {
        fn new(worker: WorkerHandle, max_batch: usize, max_queued: usize) -> Self {
            let config = ServeConfig {
                max_batch,
                max_queued,
                ..ServeConfig::default()
            };
            let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
            Self { server, worker }
        }

        async fn request(
            &self,
            method: Method,
            path: &str,
            body: Value,
        ) -> Response<hyper::body::Incoming> {
            let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
            client
                .request(
                    HttpRequest::builder()
                        .method(method)
                        .uri(format!("http://{}{path}", self.server.address))
                        .header(hyper::header::CONTENT_TYPE, "application/json")
                        .body(Full::new(Bytes::from(body.to_string())))
                        .unwrap(),
                )
                .await
                .unwrap()
        }

        async fn chat(&self, extra: Value) -> Response<hyper::body::Incoming> {
            let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            self.request(Method::POST, "/v1/chat/completions", body)
                .await
        }
    }

    fn serial(reply: &str) -> Harness {
        let reply = mock_reply_ids(reply);
        let worker = spawn_worker(vec![i64::from(MOCK_EOS)], move || {
            Ok((
                Box::new(MockEngine {
                    reply,
                    ..MockEngine::default()
                }),
                Box::new(MockTokenizer::default()),
                Box::new(MockTokenizer::default()),
            ))
        })
        .unwrap();
        Harness::new(worker, 1, 0)
    }

    fn batched(
        backend: FakeBatchBackend,
        reply: &[i32],
        header: bool,
        budget: Option<usize>,
    ) -> Harness {
        let rows: Vec<_> = reply.iter().map(std::slice::from_ref).collect();
        let prompt = (!reply.is_empty()).then(|| FakeBatchBackend::scripted_prompt(&rows));
        let worker = spawn_worker_batched_with_fast_ipc(true, move || {
            let mut detok = MockTokenizer::default();
            let ids = header.then(|| HeaderIds::read(&mut detok).unwrap());
            let close = thinking::close_id(&mut detok).ok();
            let budget = budget
                .map(|max| ThinkingBudget::qwen(max, close.expect("mock tokenizer has </think>")));
            let engine = BatchedScheduler::new(backend, 2, 4, 4096, vec![i64::from(MOCK_EOS)])
                .with_tool_call_header_newline(ids)
                .with_think_close_id(close)
                .with_thinking_budget(budget);
            let encode = MockTokenizer {
                encoded: prompt,
                ..MockTokenizer::default()
            };
            Ok((Box::new(engine), Box::new(encode), Box::new(detok)))
        })
        .unwrap();
        Harness::new(worker, 2, 0)
    }

    async fn response_text(response: Response<hyper::body::Incoming>) -> String {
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

    async fn response_json(response: Response<hyper::body::Incoming>) -> Value {
        serde_json::from_str(&response_text(response).await).unwrap()
    }

    #[tokio::test]
    async fn completion_and_sse_agree_across_split_utf8() {
        let expected = "café 😀";
        let reply: Vec<_> = expected.bytes().map(i32::from).collect();
        for harness in [
            serial(expected),
            batched(FakeBatchBackend::default(), &reply, false, None),
        ] {
            for (max_tokens, finish, output) in [(3, "length", "caf"), (32, "stop", expected)] {
                let response = harness.chat(json!({"max_tokens": max_tokens})).await;
                assert_eq!(response.status(), StatusCode::OK);
                let plain = response_json(response).await;
                assert_eq!(plain["choices"][0]["message"]["content"], output);
                assert_eq!(plain["choices"][0]["finish_reason"], finish);

                let response = harness.chat(json!({
                    "max_tokens": max_tokens, "stream": true, "stream_options": {"include_usage": true}
                })).await;
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(
                    response.headers()[hyper::header::CONTENT_TYPE],
                    "text/event-stream"
                );
                let body = response_text(response).await;
                let mut payloads: Vec<_> = body
                    .trim_end()
                    .split("\n\n")
                    .map(|line| line.strip_prefix("data: ").unwrap())
                    .collect();
                assert_eq!(payloads.pop(), Some("[DONE]"));
                let chunks: Vec<Value> = payloads
                    .iter()
                    .map(|s| serde_json::from_str(s).unwrap())
                    .collect();
                assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
                let text: String = chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                    .collect();
                assert_eq!(text, output);
                assert_eq!(
                    chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
                    finish
                );
                assert_eq!(chunks.last().unwrap()["usage"], plain["usage"]);
            }
        }
    }

    #[tokio::test]
    async fn validation_errors_stay_http_errors_and_worker_failure_is_reported() {
        let harness = serial("ok");
        for extra in [
            json!({"temperature": 1, "stream": true}),
            json!({"messages": []}),
            json!({"start_group": {"id": "g", "count": 2, "index": 2}}),
        ] {
            let response = harness.chat(extra).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(response_json(response).await["error"]["message"].is_string());
        }
        let backend = FakeBatchBackend {
            fail_decode_on_call: Some(1),
            ..FakeBatchBackend::default()
        };
        let harness = batched(backend, &[], false, None);
        let failed = harness.chat(json!({})).await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            response_json(failed).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("fake backend decode failure")
        );
        let health = harness.request(Method::GET, "/health", Value::Null).await;
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response_json(health).await["status"], "engine_dead");
    }

    #[tokio::test]
    async fn disconnect_releases_batched_slot() {
        let released = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let backend = FakeBatchBackend {
            decode_delay: Duration::from_millis(30),
            shared_released: Some(released.clone()),
            ..FakeBatchBackend::default()
        };
        let reply = vec![i32::from(b'x'); 200];
        let harness = batched(backend, &reply, false, None);
        let first = harness
            .chat(json!({"stream": true, "max_tokens": 256}))
            .await;
        assert_eq!(first.status(), StatusCode::OK);
        let mut stream = first.into_body();
        stream.frame().await.unwrap().unwrap();
        drop(stream);
        tokio::time::timeout(Duration::from_secs(3), async {
            while released.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            harness.chat(json!({"max_tokens": 1})).await.status(),
            StatusCode::OK
        );
        assert!(!harness.worker.is_dead());
    }

    #[tokio::test]
    async fn tool_header_and_thinking_budget_reach_the_scheduler() {
        let mut tool = vec![262, 10, 60, MOCK_FUNCTION];
        tool.extend(
            "=bash><<parameter=command>\nls\n</parameter>\n</function>\n"
                .bytes()
                .map(i32::from),
        );
        tool.push(263);
        let reasoning: Vec<_> = b"0123456789".iter().copied().map(i32::from).collect();
        for mtp in [0, 4] {
            let backend = || FakeBatchBackend {
                mtp,
                ..FakeBatchBackend::default()
            };
            for header in [false, true] {
                let harness = batched(backend(), &tool, header, None);
                let response = harness
                    .chat(json!({"tools": [{"type": "function", "function": {"name": "bash"}}]}))
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                let body = response_json(response).await;
                let choice = &body["choices"][0];
                if header {
                    assert_eq!(choice["finish_reason"], "tool_calls");
                    let call = &choice["message"]["tool_calls"][0]["function"];
                    assert_eq!(call["name"], "bash");
                    assert_eq!(call["arguments"], r#"{"command":"ls"}"#);
                } else {
                    assert_eq!(choice["finish_reason"], "stop");
                    assert!(
                        choice["message"]["content"]
                            .as_str()
                            .unwrap()
                            .contains("<function=bash><<parameter")
                    );
                }
            }
            let harness = batched(backend(), &reasoning, false, Some(4));
            for (effort, thought, answer) in [
                ("low", json!("0123"), "56789"),
                ("none", Value::Null, "0123456789"),
            ] {
                let response = harness.chat(json!({"reasoning_effort": effort})).await;
                assert_eq!(response.status(), StatusCode::OK);
                let body = response_json(response).await;
                let msg = &body["choices"][0]["message"];
                assert_eq!(msg["reasoning_content"], thought);
                assert_eq!(msg["content"], answer);
                if effort == "low" {
                    assert_eq!(
                        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
                        5
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn per_request_thinking_budget_and_answer_reserve_work_end_to_end() {
        let reasoning: Vec<_> = b"0123456789".iter().copied().map(i32::from).collect();
        // Server has NO --thinking-budget default, but per-request thinking_budget
        // and thinking_answer_reserve still enforce </think> via think_close_id.
        let harness = batched(
            FakeBatchBackend {
                mtp: 4,
                ..FakeBatchBackend::default()
            },
            &reasoning,
            false,
            None,
        );

        // 1. Per-request thinking_budget=3 without server default.
        let response = harness
            .chat(json!({"reasoning_effort": "low", "thinking_budget": 3}))
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = response_json(response).await;
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "012");
        assert_eq!(body["choices"][0]["message"]["content"], "456789");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            4
        );

        // 2. Per-request thinking_answer_reserve=3 with max_tokens=8:
        //    cap = 8 - (3 + 1) = 4 -> 4 thinking tokens ("0123"), </think>, 3 answer tokens ("567").
        let response = harness
            .chat(json!({
                "reasoning_effort": "low",
                "max_tokens": 8,
                "thinking_answer_reserve": 3
            }))
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = response_json(response).await;
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "0123");
        assert_eq!(body["choices"][0]["message"]["content"], "567");
        assert_eq!(body["choices"][0]["finish_reason"], "length");

        // 3. Invalid 0 values rejected with HTTP 400.
        for bad in [
            json!({"reasoning_effort": "low", "thinking_budget": 0}),
            json!({"reasoning_effort": "low", "thinking_answer_reserve": 0}),
        ] {
            let response = harness.chat(bad).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }

        // 4. Non-batched (--max-batch 1) server rejects per-request budget/reserve with 400
        //    and stays healthy for normal requests.
        let solo = serial("ok");
        for req in [
            json!({"reasoning_effort": "low", "thinking_budget": 4}),
            json!({"reasoning_effort": "low", "thinking_answer_reserve": 2}),
        ] {
            let response = solo.chat(req).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        assert!(!solo.worker.is_dead());
        let ok = solo.chat(json!({})).await;
        assert_eq!(ok.status(), StatusCode::OK);

        // 5. Batched server whose tokenizer lacks </think> rejects thinking_budget with 400
        //    without killing the worker or leaking slots.
        let rows: Vec<_> = reasoning.iter().map(std::slice::from_ref).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&rows);
        let worker = spawn_worker_batched_with_fast_ipc(true, move || {
            let engine = BatchedScheduler::new(
                FakeBatchBackend::default(),
                2,
                4,
                4096,
                vec![i64::from(MOCK_EOS)],
            );
            let encode = MockTokenizer {
                encoded: Some(prompt),
                ..MockTokenizer::default()
            };
            Ok((
                Box::new(engine),
                Box::new(encode),
                Box::new(MockTokenizer::default()),
            ))
        })
        .unwrap();
        let no_close = Harness::new(worker, 2, 0);
        let rejected = no_close
            .chat(json!({"reasoning_effort": "low", "thinking_budget": 4}))
            .await;
        assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
        assert!(!no_close.worker.is_dead());
        let ok = no_close.chat(json!({"reasoning_effort": "none"})).await;
        assert_eq!(ok.status(), StatusCode::OK);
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
}
