//! Native OpenAI-compatible HTTP/SSE server for Mistral 5 NemoChonk Nano (95B-A7B, MXFP4)
//! on a single SM80 CMP 170HX (`64 GiB HBM2e`) with Marlin W8A16 dense projections,
//! direct linear MXFP4 MoE, Pixtral Vision, MTP `depth=3`, and Tekken v15 tokenizer.
//!
//! Default behavior is a DRY RUN that validates `params.json` and prints the exact
//! VRAM footprint plan without touching any GPU. Pass `--execute` to load weights and serve.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Frame, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;

const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB safety cap
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_default_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn next_req_id() -> u64 {
    REQ_SEQ.fetch_add(1, Ordering::Relaxed)
}

enum RespBody {
    Full(Full<Bytes>),
    Stream(tokio::sync::mpsc::Receiver<Bytes>),
}

impl From<Full<Bytes>> for RespBody {
    fn from(body: Full<Bytes>) -> Self {
        RespBody::Full(body)
    }
}

impl hyper::body::Body for RespBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.get_mut() {
            RespBody::Full(f) => std::pin::Pin::new(f).poll_frame(cx),
            RespBody::Stream(rx) => match rx.poll_recv(cx) {
                std::task::Poll::Ready(Some(b)) => {
                    std::task::Poll::Ready(Some(Ok(Frame::data(b))))
                }
                std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
                std::task::Poll::Pending => std::task::Poll::Pending,
            },
        }
    }
}

use sm80_runtime::chat_server::{
    chunk_json, error_response, finish_reason, flag_number, flag_value, indexed_tool_calls, json_response,
    models_json, or_exit, serve_connections, tool_calls_json, unsent,
};
use sm80_runtime::cuda::Context;
use sm80_runtime::nemochonk::config::NemoChonkConfig;
use sm80_runtime::nemochonk::tekken::{TOK_THINK, TOK_THINK_END, format_python_json};
use sm80_runtime::nemochonk::vision::pixtral_target_dims;
use sm80_runtime::nemochonk::{
    ChatMessage, DensePrecision, EmbeddingsPlacement, GenerateRequest, GenerateStats, ImageInput,
    NemoChonkEngine, NemoChonkEngineConfig, ReasoningEffort, TekkenTokenizer,
};
use sm80_runtime::serve::openai::{Usage, sse_done, sse_event, usage_json};
use sm80_runtime::serve::tool_calls::ToolCall;

#[derive(Clone, Debug)]
struct CliArgs {
    listen: SocketAddr,
    model_name: String,
    model_dir: PathBuf,
    kernels_dir: PathBuf,
    marlin_dense_kernels_dir: Option<PathBuf>,
    cublaslt: Option<PathBuf>,
    cublaslt_tuning: Option<PathBuf>,
    save_cublaslt_tuning: Option<PathBuf>,
    autotune_cublaslt: bool,
    devices: Vec<i32>,
    max_queue: usize,
    max_context: usize,
    max_chunk: Option<usize>,
    precision: DensePrecision,
    lm_head_precision: DensePrecision,
    embeddings: EmbeddingsPlacement,
    load_vision: bool,
    load_mtp: bool,
    mtp_draft_steps: usize,
    verify_sha256: bool,
    default_thinking_answer_reserve: Option<usize>,
    execute: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:18426".parse().unwrap(),
            model_name: "nemochonk-nano-95b-a7b".to_owned(),
            model_dir: PathBuf::from(
                "/media/charrison/WDBlack/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL",
            ),
            kernels_dir: PathBuf::from(".local/nemochonk-kernels"),
            marlin_dense_kernels_dir: None,
            cublaslt: None,
            cublaslt_tuning: None,
            save_cublaslt_tuning: None,
            autotune_cublaslt: false,
            devices: vec![1],
            max_queue: 16,
            max_context: 1_048_576,
            max_chunk: None,
            precision: DensePrecision::RowMajorW8a16,
            lm_head_precision: DensePrecision::Bf16,
            embeddings: EmbeddingsPlacement::Auto,
            load_vision: true,
            load_mtp: true,
            mtp_draft_steps: 2,
            verify_sha256: false,
            default_thinking_answer_reserve: None,
            execute: false,
        }
    }
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = iter.into_iter();
    let _bin = it.next();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--listen" => {
                let v = flag_value(&mut it, &flag)?;
                args.listen = v
                    .parse()
                    .map_err(|e| format!("invalid --listen `{v}`: {e}"))?;
            }
            "--model" => args.model_name = flag_value(&mut it, &flag)?,
            "--model-dir" => args.model_dir = PathBuf::from(flag_value(&mut it, &flag)?),
            "--kernels" => args.kernels_dir = PathBuf::from(flag_value(&mut it, &flag)?),
            "--marlin-dense-kernels" => {
                args.marlin_dense_kernels_dir = Some(PathBuf::from(flag_value(&mut it, &flag)?));
            }
            "--cublaslt" => args.cublaslt = Some(PathBuf::from(flag_value(&mut it, &flag)?)),
            "--cublaslt-tuning" => args.cublaslt_tuning = Some(PathBuf::from(flag_value(&mut it, &flag)?)),
            "--save-cublaslt-tuning" => {
                args.save_cublaslt_tuning = Some(PathBuf::from(flag_value(&mut it, &flag)?));
            }
            "--autotune-cublaslt" => args.autotune_cublaslt = true,
            "--device" => args.devices = vec![flag_number(&mut it, &flag)?],
            "--devices" => {
                let v = flag_value(&mut it, &flag)?;
                let mut devs = Vec::new();
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        devs.push(s.parse::<i32>().map_err(|e| format!("invalid --devices `{s}`: {e}"))?);
                    }
                }
                if devs.is_empty() {
                    return Err("--devices must list at least one GPU index".to_owned());
                }
                args.devices = devs;
            }
            "--max-queue" => {
                let q: usize = flag_number(&mut it, &flag)?;
                if q == 0 {
                    return Err("--max-queue must be >= 1".to_owned());
                }
                args.max_queue = q;
            }
            "--max-context" => args.max_context = flag_number(&mut it, &flag)?,
            "--max-chunk" => {
                let c: usize = flag_number(&mut it, &flag)?;
                if c < 64 || !c.is_multiple_of(16) {
                    return Err("--max-chunk must be >= 64 and a multiple of 16".to_owned());
                }
                args.max_chunk = Some(c);
            }
            "--precision" => args.precision = DensePrecision::parse(&flag_value(&mut it, &flag)?)?,
            "--lm-head-precision" => {
                args.lm_head_precision = DensePrecision::parse(&flag_value(&mut it, &flag)?)?;
            }
            "--embeddings" => args.embeddings = EmbeddingsPlacement::parse(&flag_value(&mut it, &flag)?)?,
            "--no-vision" => args.load_vision = false,
            "--no-mtp" => args.load_mtp = false,
            "--mtp-draft-steps" => args.mtp_draft_steps = flag_number(&mut it, &flag)?,
            "--verify-sha256" => args.verify_sha256 = true,
            "--thinking-answer-reserve" => {
                let n: usize = flag_number(&mut it, &flag)?;
                if n == 0 {
                    return Err("--thinking-answer-reserve must be >= 1".to_owned());
                }
                args.default_thinking_answer_reserve = Some(n);
            }
            "--execute" => args.execute = true,
            "--help" | "-h" => {
                return Err(
                    "Usage: sm80-nemochonk-serve [--model-dir DIR] [--kernels DIR] [--marlin-dense-kernels DIR] [--precision w8a16|bf16] [--device N] [--max-context N] [--no-vision] [--no-mtp] [--verify-sha256] [--listen ADDR] [--execute]".to_owned(),
                );
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(args)
}

#[derive(Deserialize)]
struct OpenAiChatRequest {
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_min_p")]
    min_p: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    thinking_answer_reserve: Option<usize>,
    #[serde(default)]
    use_mtp: Option<bool>,
    #[serde(default)]
    mtp_steps: Option<usize>,
    #[serde(default)]
    use_cuda_graphs: Option<bool>,
    #[serde(default)]
    stream: bool,
}

fn default_max_tokens() -> usize {
    2048
}
fn default_temperature() -> f32 {
    1.0
}
fn default_top_p() -> f32 {
    1.0
}
fn default_min_p() -> f32 {
    0.005
}

fn count_reasoning_tokens(ids: &[i32]) -> usize {
    let mut count = 0usize;
    let mut in_think = false;
    for &id in ids {
        if id == TOK_THINK {
            in_think = true;
            continue;
        }
        if id == TOK_THINK_END {
            in_think = false;
            continue;
        }
        if in_think {
            count += 1;
        }
    }
    count
}

fn parse_openai_tool_calls(raw: Option<&Value>) -> Vec<ToolCall> {
    let Some(Value::Array(arr)) = raw else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let fn_obj = item.get("function").unwrap_or(item);
        let Some(name) = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let arguments = match fn_obj.get("arguments") {
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    "{}".to_owned()
                } else {
                    s.clone()
                }
            }
            Some(other) if !other.is_null() => other.to_string(),
            _ => "{}".to_owned(),
        };
        out.push(ToolCall {
            name: name.to_owned(),
            arguments,
        });
    }
    out
}

fn usage_of(stats: &GenerateStats, ids: &[i32]) -> Value {
    usage_json(Usage {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.generated_tokens,
        cached_tokens: stats.prefix_cached_tokens,
        reasoning_tokens: Some(count_reasoning_tokens(ids)),
    })
}

fn timings_of(stats: &GenerateStats, device: i32) -> Value {
    json!({
        "device": device,
        "prefill_ms": stats.prefill_ms,
        "decode_ms": stats.decode_ms,
        "decode_tok_s": stats.decode_tok_s,
        "mtp_accepted": stats.mtp_accepted,
        "mtp_proposed": stats.mtp_proposed,
        "prefix_cached_tokens": stats.prefix_cached_tokens
    })
}

type WorkerReply = Result<(Vec<i32>, GenerateStats), String>;

enum StreamEvent {
    Token(i32),
    Done(WorkerReply),
}

struct WorkerJob {
    req: GenerateRequest,
    reply: Option<tokio::sync::oneshot::Sender<WorkerReply>>,
    stream_tx: Option<tokio::sync::mpsc::Sender<StreamEvent>>,
    in_flight: Arc<AtomicUsize>,
}

struct WorkerHandle {
    device: i32,
    tx: mpsc::SyncSender<WorkerJob>,
    /// False while the GPU has not recovered from a failed request, gone once the worker has crashed.
    gpu_ok: Weak<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    last_prefix_hash: Arc<Mutex<u64>>,
    load_time_s: f64,
    measured_vram_bytes: usize,
    embeddings_on_gpu: bool,
}

impl WorkerHandle {
    fn can_serve(&self) -> bool {
        self.gpu_ok.upgrade().is_some_and(|ok| ok.load(Ordering::Acquire))
    }

    /// Queues a request. If the worker cannot take it, returns the error reply for the client.
    fn enqueue(
        &self,
        req: GenerateRequest,
        reply: Option<tokio::sync::oneshot::Sender<WorkerReply>>,
        stream_tx: Option<tokio::sync::mpsc::Sender<StreamEvent>>,
    ) -> Result<(), Response<RespBody>> {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight = Arc::clone(&self.in_flight);
        self.tx.try_send(WorkerJob { req, reply, stream_tx, in_flight }).map_err(|e| {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            match e {
                mpsc::TrySendError::Full(_) => {
                    error_response(StatusCode::TOO_MANY_REQUESTS, "server busy: worker queue full")
                }
                mpsc::TrySendError::Disconnected(_) => {
                    error_response(StatusCode::SERVICE_UNAVAILABLE, "engine worker unavailable")
                }
            }
        })
    }
}

fn compute_prefix_affinity_hash(prompt_ids: &[i32], images: &[ImageInput]) -> u64 {
    let mut h = Sha256::new();
    let take = prompt_ids.len().min(512);
    for &id in &prompt_ids[..take] {
        h.update(id.to_le_bytes());
    }
    if let Some(img) = images.first() {
        h.update((img.width as u64).to_le_bytes());
        h.update((img.height as u64).to_le_bytes());
        let sample = img.rgb.len().min(4096);
        h.update(&img.rgb[..sample]);
    }
    let dig = h.finalize();
    u64::from_le_bytes(dig[..8].try_into().unwrap())
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn decode_ppm_p6(bytes: &[u8]) -> Result<ImageInput, String> {
    if bytes.len() < 7 || &bytes[0..2] != b"P6" {
        return Err("not a binary P6 PPM image".to_owned());
    }
    let mut idx = 2usize;
    let mut nums = Vec::with_capacity(3);
    while nums.len() < 3 {
        while idx < bytes.len() {
            if bytes[idx] == b'#' {
                while idx < bytes.len() && bytes[idx] != b'\n' {
                    idx += 1;
                }
            } else if bytes[idx].is_ascii_whitespace() {
                idx += 1;
            } else {
                break;
            }
        }
        let start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if start == idx {
            return Err("malformed P6 PPM header".to_owned());
        }
        let s = std::str::from_utf8(&bytes[start..idx]).map_err(|e| e.to_string())?;
        nums.push(s.parse::<usize>().map_err(|e| e.to_string())?);
    }
    if idx >= bytes.len() || !bytes[idx].is_ascii_whitespace() {
        return Err("missing whitespace after PPM maxval".to_owned());
    }
    idx += 1;
    let (width, height, maxval) = (nums[0], nums[1], nums[2]);
    if width == 0 || height == 0 {
        return Err(format!("invalid PPM dimensions {width}x{height} (must be non-zero)"));
    }
    if maxval != 255 {
        return Err(format!("unsupported PPM maxval {maxval} (expected 255)"));
    }
    let need = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "PPM dimension overflow".to_owned())?;
    if bytes.len() - idx < need {
        return Err(format!(
            "truncated PPM payload: got {}, need {need}",
            bytes.len() - idx
        ));
    }
    Ok(ImageInput {
        width,
        height,
        rgb: bytes[idx..idx + need].to_vec(),
    })
}

fn decode_image_bytes(bytes: &[u8]) -> Result<ImageInput, String> {
    if bytes.starts_with(b"P6") {
        return decode_ppm_p6(bytes);
    }
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("in-process image decode failed: {e}"))?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    if w == 0 || h == 0 {
        return Err(format!("invalid image dimensions {w}x{h} (must be non-zero)"));
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.pixels() {
        let [r, g, b, a] = px.0;
        if a == 255 {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        } else {
            // Composite transparent pixels cleanly onto white background
            let alpha = a as u32;
            let inv = 255u32 - alpha;
            rgb.push(((r as u32 * alpha + 255u32 * inv + 127) / 255) as u8);
            rgb.push(((g as u32 * alpha + 255u32 * inv + 127) / 255) as u8);
            rgb.push(((b as u32 * alpha + 255u32 * inv + 127) / 255) as u8);
        }
    }
    Ok(ImageInput {
        width: w,
        height: h,
        rgb,
    })
}

fn decode_image_url(url: &str) -> Result<ImageInput, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, payload) = rest
            .split_once(";base64,")
            .ok_or_else(|| "data: image_url must be base64-encoded".to_owned())?;
        let raw = decode_base64(payload)?;
        return decode_image_bytes(&raw);
    }
    if let Some(path) = url.strip_prefix("file://") {
        let allow_file = std::env::var("NEMOCHONK_ALLOW_FILE_IMAGES")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !allow_file {
            return Err(
                "file:// image_url is disabled by default (set NEMOCHONK_ALLOW_FILE_IMAGES=1 to enable)"
                    .to_owned(),
            );
        }
        let raw = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        return decode_image_bytes(&raw);
    }
    Err("unsupported image_url scheme (expected data:<mime>;base64,...)".to_owned())
}

struct ServerState {
    model_name: String,
    precision: String,
    max_context: usize,
    vision_patch_size: usize,
    vision_merge_size: usize,
    vision_max_image_size: usize,
    tokenizer: TekkenTokenizer,
    default_thinking_answer_reserve: Option<usize>,
    workers: Vec<WorkerHandle>,
}

impl ServerState {
    fn select_worker(&self, affinity_hash: u64) -> Option<&WorkerHandle> {
        // Not `can_serve`: after a failure, only the next request can show that the GPU works again.
        let alive: Vec<&WorkerHandle> = self
            .workers
            .iter()
            .filter(|w| w.gpu_ok.strong_count() > 0)
            .collect();
        if alive.is_empty() {
            return None;
        }
        if alive.len() == 1 {
            return Some(alive[0]);
        }
        let min_load = alive
            .iter()
            .map(|w| w.in_flight.load(Ordering::Acquire))
            .min()
            .unwrap_or(0);
        // Prefer sticky prefix-affinity worker if its queue is within +1 of least loaded
        if let Some(sticky) = alive.iter().find(|w| {
            w.last_prefix_hash.lock().map(|g| *g == affinity_hash).unwrap_or(false)
                && w.in_flight.load(Ordering::Acquire) <= min_load + 1
        }) {
            return Some(*sticky);
        }
        alive
            .into_iter()
            .min_by_key(|w| w.in_flight.load(Ordering::Acquire))
    }
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<ServerState>,
) -> Result<Response<RespBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if method == Method::GET && path == "/health" {
        let alive_count = state
            .workers
            .iter()
            .filter(|w| w.can_serve())
            .count();
        let status = if alive_count == state.workers.len() && alive_count > 0 {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        let first = &state.workers[0];
        let devices: Vec<i32> = state.workers.iter().map(|w| w.device).collect();
        let vram_gibs: Vec<f64> = state
            .workers
            .iter()
            .map(|w| w.measured_vram_bytes as f64 / 1073741824.0)
            .collect();
        let in_flight: Vec<usize> = state
            .workers
            .iter()
            .map(|w| w.in_flight.load(Ordering::Acquire))
            .collect();
        return Ok(json_response(
            status,
            json!({
                "status": if status == StatusCode::OK { "ok" } else { "degraded" },
                "model": state.model_name,
                "device": first.device,
                "devices": devices,
                "dp_size": state.workers.len(),
                "alive_workers": alive_count,
                "in_flight": in_flight,
                "precision": state.precision,
                "max_context": state.max_context,
                "load_time_s": state.workers.iter().map(|w| w.load_time_s).fold(0.0f64, f64::max),
                "measured_vram_gib": first.measured_vram_bytes as f64 / 1073741824.0,
                "measured_vram_gibs": vram_gibs,
                "embeddings_on_gpu": first.embeddings_on_gpu
            }),
        ));
    }
    if method == Method::GET && path == "/v1/models" {
        return Ok(json_response(
            StatusCode::OK,
            models_json(&state.model_name, "sm80-nemochonk-serve"),
        ));
    }
    if method == Method::POST && path == "/v1/chat/completions" {
        let body_bytes = match Limited::new(req.into_body(), MAX_REQUEST_BODY_BYTES)
            .collect()
            .await
        {
            Ok(b) => b.to_bytes(),
            Err(e) => {
                let msg = e.to_string();
                let status = if msg.contains("length limit exceeded") {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                };
                return Ok(error_response(status, &format!("read body: {msg}")));
            }
        };
        let chat_req: OpenAiChatRequest = match serde_json::from_slice(&body_bytes) {
            Ok(v) => v,
            Err(e) => {
                return Ok(error_response(StatusCode::BAD_REQUEST, &format!("invalid json: {e}")));
            }
        };
        let effort = match chat_req.reasoning_effort.as_deref() {
            Some(s) => match ReasoningEffort::parse(s) {
                Ok(e) => Some(e),
                Err(err) => return Ok(error_response(StatusCode::BAD_REQUEST, &err)),
            },
            None => Some(ReasoningEffort::High),
        };
        let mut messages = Vec::with_capacity(chat_req.messages.len());
        let mut images: Vec<ImageInput> = Vec::new();
        for m in &chat_req.messages {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_owned();
            let mut image_grids: Vec<(usize, usize)> = Vec::new();
            let content = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => {
                    let mut text = String::new();
                    for p in parts {
                        match p.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                    text.push_str(t);
                                }
                            }
                            Some("image_url") => {
                                let url = p
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str()))
                                    })
                                    .ok_or_else(|| "missing image_url.url".to_owned());
                                let img = match url.and_then(decode_image_url) {
                                    Ok(i) => i,
                                    Err(err) => {
                                        return Ok(error_response(StatusCode::BAD_REQUEST, &err));
                                    }
                                };
                                let (_, _, nrows, ncols) = pixtral_target_dims(
                                    img.height,
                                    img.width,
                                    state.vision_patch_size,
                                    state.vision_merge_size,
                                    state.vision_max_image_size,
                                );
                                image_grids.push((nrows, ncols));
                                images.push(img);
                            }
                            _ => {}
                        }
                    }
                    text
                }
                Some(other) if !other.is_null() => other.to_string(),
                _ => String::new(),
            };
            let reasoning_content = m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let tool_calls = parse_openai_tool_calls(m.get("tool_calls"));
            messages.push(ChatMessage {
                role,
                content,
                image_grids,
                reasoning_content,
                tool_calls,
            });
        }
        let tools_json = chat_req
            .tools
            .as_ref()
            .filter(|t| !t.is_empty())
            .map(|t| format_python_json(&Value::Array(t.clone())));
        let prompt_ids =
            state
                .tokenizer
                .format_chat_with_tools(&messages, tools_json.as_deref(), effort);
        let max_tokens = chat_req
            .max_completion_tokens
            .unwrap_or(chat_req.max_tokens)
            .max(1);
        if prompt_ids.is_empty() {
            return Ok(error_response(StatusCode::BAD_REQUEST, "empty prompt"));
        }
        if prompt_ids.len().checked_add(max_tokens).is_none_or(|total| total > state.max_context) {
            return Ok(error_response(
                StatusCode::BAD_REQUEST,
                &format!(
                    "prompt ({}) + max_tokens ({}) exceeds max_context ({})",
                    prompt_ids.len(),
                    max_tokens,
                    state.max_context
                ),
            ));
        }

        let affinity_hash = compute_prefix_affinity_hash(&prompt_ids, &images);
        let Some(worker) = state.select_worker(affinity_hash) else {
            return Ok(error_response(StatusCode::SERVICE_UNAVAILABLE, "no live engine workers available"));
        };
        if let Ok(mut g) = worker.last_prefix_hash.lock() {
            *g = affinity_hash;
        }
        let req_id = next_req_id();
        let gen_req = GenerateRequest {
            prompt_ids,
            images,
            max_tokens,
            temperature: chat_req.temperature,
            top_p: chat_req.top_p,
            min_p: chat_req.min_p,
            seed: chat_req.seed.unwrap_or_else(next_default_seed),
            thinking_budget: chat_req.thinking_budget,
            thinking_answer_reserve: chat_req
                .thinking_answer_reserve
                .or(state.default_thinking_answer_reserve),
            use_mtp: chat_req.use_mtp.unwrap_or(true),
            mtp_steps: chat_req.mtp_steps,
            use_cuda_graphs: chat_req.use_cuda_graphs.unwrap_or(true),
        };

        let call_id = move |n: usize| format!("call_{req_id}_{n}");
        if chat_req.stream {
            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);
            let (body_tx, body_rx) = tokio::sync::mpsc::channel::<Bytes>(64);
            if let Err(refused) = worker.enqueue(gen_req, None, Some(ev_tx)) {
                return Ok(refused);
            }

            let st = Arc::clone(&state);
            let worker_dev = worker.device;
            tokio::spawn(async move {
                let mut emitted_ids: Vec<i32> = Vec::new();
                let mut sent_r = 0usize;
                let mut sent_c = 0usize;
                let mut sent_role = false;

                while let Some(ev) = ev_rx.recv().await {
                    match ev {
                        StreamEvent::Token(id) => {
                            emitted_ids.push(id);
                            let (r, c, _tcs) = st.tokenizer.parse_assistant_output(&emitted_ids);
                            let mut delta = serde_json::Map::new();
                            if !sent_role {
                                delta.insert("role".to_owned(), json!("assistant"));
                                sent_role = true;
                            }
                            for (field, text, sent) in
                                [("reasoning_content", &r, &mut sent_r), ("content", &c, &mut sent_c)]
                            {
                                // A trailing U+FFFD is a character with bytes still to come.
                                if let Some(new) = unsent(text.trim_end_matches('\u{FFFD}'), sent) {
                                    delta.insert(field.to_owned(), json!(new));
                                }
                            }
                            if delta.contains_key("reasoning_content") || delta.contains_key("content") {
                                let chunk = chunk_json(&st.model_name, Value::Object(delta), None);
                                if body_tx.send(Bytes::from(sse_event(&chunk))).await.is_err() {
                                    // Client disconnected: dropping ev_rx cancels GPU generation!
                                    return;
                                }
                            }
                        }
                        StreamEvent::Done(Ok((ids, stats))) => {
                            let (r, c, tool_calls) = st.tokenizer.parse_assistant_output(&ids);
                            let mut tail_delta = serde_json::Map::new();
                            if !sent_role {
                                tail_delta.insert("role".to_owned(), json!("assistant"));
                            }
                            for (field, text, sent) in
                                [("reasoning_content", &r, &mut sent_r), ("content", &c, &mut sent_c)]
                            {
                                if let Some(new) = unsent(text, sent) {
                                    tail_delta.insert(field.to_owned(), json!(new));
                                }
                            }
                            if !tool_calls.is_empty() {
                                let calls = indexed_tool_calls(tool_calls_json(&tool_calls, call_id));
                                tail_delta.insert("tool_calls".to_owned(), json!(calls));
                            }
                            if tail_delta.contains_key("reasoning_content")
                                || tail_delta.contains_key("content")
                                || tail_delta.contains_key("tool_calls")
                            {
                                let chunk = chunk_json(&st.model_name, Value::Object(tail_delta), None);
                                if body_tx.send(Bytes::from(sse_event(&chunk))).await.is_err() {
                                    return;
                                }
                            }
                            let reason = finish_reason(&tool_calls, &stats.finish_reason);
                            let mut last = chunk_json(&st.model_name, json!({}), Some(reason));
                            last["usage"] = usage_of(&stats, &ids);
                            last["timings"] = timings_of(&stats, worker_dev);
                            let _ = body_tx.send(Bytes::from(sse_event(&last) + sse_done())).await;
                            return;
                        }
                        StreamEvent::Done(Err(err)) => {
                            let event = sse_event(&json!({"error": err})) + sse_done();
                            let _ = body_tx.send(Bytes::from(event)).await;
                            return;
                        }
                    }
                }
            });

            return Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .header("cache-control", "no-cache")
                .body(RespBody::Stream(body_rx))
                .unwrap());
        }

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let worker_dev = worker.device;
        if let Err(refused) = worker.enqueue(gen_req, Some(reply_tx), None) {
            return Ok(refused);
        }
        let result = reply_rx
            .await
            .unwrap_or_else(|_| Err("engine worker dropped request".to_owned()));
        match result {
            Ok((ids, stats)) => {
                let (reasoning, content, tool_calls) = state.tokenizer.parse_assistant_output(&ids);
                let mut msg_obj = json!({
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": content
                });
                if !tool_calls.is_empty() {
                    msg_obj["tool_calls"] = json!(tool_calls_json(&tool_calls, call_id));
                }
                return Ok(json_response(
                    StatusCode::OK,
                    json!({
                        "object": "chat.completion",
                        "model": state.model_name,
                        "choices": [{
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": finish_reason(&tool_calls, &stats.finish_reason)
                        }],
                        "usage": usage_of(&stats, &ids),
                        "timings": timings_of(&stats, worker_dev)
                    }),
                ));
            }
            Err(err) => {
                let status = if err.contains("exceeds max_context") || err.contains("must be non-empty") {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return Ok(error_response(status, &err));
            }
        }
    }

    Ok(error_response(StatusCode::NOT_FOUND, "not found"))
}

#[tokio::main]
async fn main() {
    let args = match parse_args(std::env::args()) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let cfg = or_exit(NemoChonkConfig::from_dir(&args.model_dir).map_err(|e| format!("config error: {e}")));
    let w8a16 = args.precision.is_w8a16();
    let footprint = or_exit(
        cfg.estimate_footprint(args.max_context, w8a16, args.load_vision, args.load_mtp)
            .map_err(|e| format!("footprint error: {e}")),
    );

    if !args.execute {
        let summary = json!({
            "dry_run": true,
            "model": args.model_name,
            "model_dir": args.model_dir,
            "listen": args.listen.to_string(),
            "device": args.devices[0],
            "devices": args.devices,
            "dp_size": args.devices.len(),
            "max_queue": args.max_queue,
            "precision": args.precision.as_str(),
            "embeddings": args.embeddings.as_str(),
            "max_context": args.max_context,
            "load_vision": args.load_vision,
            "load_mtp": args.load_mtp,
            "mtp_draft_steps": args.mtp_draft_steps,
            "footprint_gib": {
                "routed_experts": footprint.routed_experts_bytes as f64 / 1073741824.0,
                "main_dense": footprint.main_dense_bytes as f64 / 1073741824.0,
                "lm_head": footprint.lm_head_bytes as f64 / 1073741824.0,
                "vision": footprint.vision_bytes as f64 / 1073741824.0,
                "mtp": footprint.mtp_bytes as f64 / 1073741824.0,
                "gdp_state": footprint.gdp_state_bytes as f64 / 1073741824.0,
                "kv_cache": footprint.kv_cache_bytes as f64 / 1073741824.0,
                "runtime_scratch": footprint.runtime_scratch_bytes as f64 / 1073741824.0,
                "total_vram": footprint.total_vram_bytes as f64 / 1073741824.0,
                "host_embed": footprint.host_embed_bytes as f64 / 1073741824.0,
                "fits_64gib_cmp170hx": footprint.fits_64gib_cmp170hx,
                "fits_80gib_a100": footprint.fits_80gib_a100
            }
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        return;
    }

    let tokenizer = or_exit(TekkenTokenizer::from_dir(&args.model_dir).map_err(|e| format!("tokenizer error: {e}")));

    let listen_str = args.listen.to_string();
    let prec_str = args.precision.as_str();
    let max_ctx = args.max_context;
    let (vision_patch_size, vision_merge_size, vision_max_image_size) = cfg
        .vision_encoder
        .as_ref()
        .map(|v| (v.patch_size, v.spatial_merge_size, v.max_image_size))
        .unwrap_or((14, 2, 1540));

    // Spawn one dedicated OS GPU worker thread per device in parallel (supports single-GPU and DP=2!).
    let mut pending_workers = Vec::with_capacity(args.devices.len());
    for &dev_id in &args.devices {
        let ecfg = NemoChonkEngineConfig {
            model_dir: args.model_dir.clone(),
            kernels_dir: args.kernels_dir.clone(),
            marlin_dense_kernels_dir: args.marlin_dense_kernels_dir.clone(),
            cublaslt: args.cublaslt.clone(),
            cublaslt_tuning: args.cublaslt_tuning.clone(),
            save_cublaslt_tuning: args.save_cublaslt_tuning.clone(),
            autotune_cublaslt: args.autotune_cublaslt,
            device: dev_id,
            max_context: args.max_context,
            max_chunk: args.max_chunk,
            precision: args.precision,
            lm_head_precision: args.lm_head_precision,
            embeddings_placement: args.embeddings,
            load_vision: args.load_vision,
            load_mtp: args.load_mtp,
            mtp_draft_steps: args.mtp_draft_steps,
            verify_sha256: args.verify_sha256,
        };
        let (worker_tx, worker_rx) = mpsc::sync_channel::<WorkerJob>(args.max_queue);
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, usize, usize, bool), String>>();
        let worker_gpu_ok = Arc::new(AtomicBool::new(true));
        let gpu_ok = Arc::downgrade(&worker_gpu_ok);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let last_prefix_hash = Arc::new(Mutex::new(0u64));

        std::thread::Builder::new()
            .name(format!("nemochonk-gpu-worker-{dev_id}"))
            .spawn(move || {
                let ctx = match Context::new(ecfg.device) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("GPU {dev_id} cuda context error: {e}")));
                        return;
                    }
                };
                let mut engine = match NemoChonkEngine::load(&ctx, &ecfg) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("GPU {dev_id} engine load error: {e}")));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok((
                    engine.load_time_s,
                    engine.footprint.total_vram_bytes,
                    engine.measured_vram_bytes,
                    engine.embeddings_on_gpu,
                )));
                // Declared after `engine`, so that a panic drops it before the engine starts to free its memory.
                let gpu_ok = worker_gpu_ok;
                while let Ok(job) = worker_rx.recv() {
                    // If the GPU did not recover from the last failure, it may have by now.
                    let ready = if gpu_ok.load(Ordering::Acquire) { Ok(()) } else { engine.clean_up() };
                    let res = ready.and_then(|()| {
                        engine.generate(&job.req, |tok| {
                            job.stream_tx
                                .as_ref()
                                .is_none_or(|stx| stx.blocking_send(StreamEvent::Token(tok)).is_ok())
                        })
                    });
                    if let Err(e) = &res {
                        eprintln!("request failed: {e}");
                    }
                    // Before the reply, so that a client who saw the error can trust /health.
                    gpu_ok.store(res.is_ok() || engine.clean_up().is_ok(), Ordering::Release);
                    if let Some(stx) = job.stream_tx {
                        let _ = stx.blocking_send(StreamEvent::Done(res));
                        job.in_flight.fetch_sub(1, Ordering::AcqRel);
                    } else {
                        job.in_flight.fetch_sub(1, Ordering::AcqRel);
                        if let Some(rep) = job.reply {
                            let _ = rep.send(res);
                        }
                    }
                }
            })
            .expect("spawn nemochonk gpu worker");
        pending_workers.push((dev_id, worker_tx, gpu_ok, in_flight, last_prefix_hash, ready_rx));
    }

    let mut workers = Vec::with_capacity(pending_workers.len());
    for (dev_id, tx, gpu_ok, in_flight, last_prefix_hash, ready_rx) in pending_workers {
        let (load_time_s, est_vram_bytes, measured_vram_bytes, embeddings_on_gpu) =
            or_exit(ready_rx.recv().unwrap_or_else(|_| {
                Err(format!("GPU {dev_id} engine worker exited during startup"))
            }));
        eprintln!(
            "sm80-nemochonk-serve worker ready in {:.2}s on GPU {} (precision={}, embeddings={}, max_ctx={}, measured_vram={:.2} GiB, est_vram={:.2} GiB)",
            load_time_s,
            dev_id,
            prec_str,
            if embeddings_on_gpu { "gpu" } else { "host" },
            max_ctx,
            measured_vram_bytes as f64 / 1073741824.0,
            est_vram_bytes as f64 / 1073741824.0,
        );
        workers.push(WorkerHandle {
            device: dev_id,
            tx,
            gpu_ok,
            in_flight,
            last_prefix_hash,
            load_time_s,
            measured_vram_bytes,
            embeddings_on_gpu,
        });
    }
    eprintln!(
        "sm80-nemochonk-serve listening on {} (dp_size={}, devices={:?}, max_queue={})",
        listen_str,
        workers.len(),
        args.devices,
        args.max_queue
    );

    let state = Arc::new(ServerState {
        model_name: args.model_name,
        precision: prec_str.to_owned(),
        max_context: max_ctx,
        vision_patch_size,
        vision_merge_size,
        vision_max_image_size,
        tokenizer,
        default_thinking_answer_reserve: args.default_thinking_answer_reserve,
        workers,
    });

    let listener = TcpListener::bind(args.listen)
        .await
        .expect("bind listen address");
    serve_connections(listener, move |req| handle_request(req, Arc::clone(&state))).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cli_is_dry_run_w8a16_multimodal() {
        let a = parse_args(["sm80-nemochonk-serve".to_owned()]).unwrap();
        assert!(!a.execute);
        assert_eq!(a.precision, DensePrecision::RowMajorW8a16);
        assert!(a.load_vision);
        assert!(a.load_mtp);
        assert_eq!(a.max_context, 1_048_576);
    }

    #[test]
    fn a_worker_whose_gpu_failed_cannot_serve_but_still_gets_requests() {
        let gpu_ok = Arc::new(AtomicBool::new(true));
        let worker = WorkerHandle {
            device: 0,
            tx: mpsc::sync_channel(1).0,
            gpu_ok: Arc::downgrade(&gpu_ok),
            in_flight: Arc::default(),
            last_prefix_hash: Arc::default(),
            load_time_s: 0.0,
            measured_vram_bytes: 0,
            embeddings_on_gpu: true,
        };
        let state = ServerState {
            model_name: String::new(),
            precision: String::new(),
            max_context: 1,
            vision_patch_size: 14,
            vision_merge_size: 2,
            vision_max_image_size: 1540,
            tokenizer: TekkenTokenizer::synthetic_ascii(),
            default_thinking_answer_reserve: None,
            workers: vec![worker],
        };
        assert!(state.workers[0].can_serve() && state.select_worker(0).is_some());

        gpu_ok.store(false, Ordering::Release);
        assert!(!state.workers[0].can_serve() && state.select_worker(0).is_some());

        drop(gpu_ok); // the worker crashed
        assert!(!state.workers[0].can_serve() && state.select_worker(0).is_none());
    }

    #[test]
    fn split_think_and_content_separates_tags() {
        let tok = TekkenTokenizer::synthetic_ascii();
        let mut ids = vec![TOK_THINK];
        ids.extend(tok.encode_text("plan"));
        ids.push(TOK_THINK_END);
        ids.extend(tok.encode_text("Paris"));
        let (r, c, _) = tok.parse_assistant_output(&ids);
        assert_eq!(r, "plan");
        assert_eq!(c, "Paris");
    }

    #[test]
    fn decode_base64_and_ppm_p6_roundtrip() {
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        let img = decode_ppm_p6(&ppm).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.rgb.len(), 12);
        // Base64 of "P6\n1 1\n255\n\x01\x02\x03"
        let b64 = "UDYKMSAxCjI1NQoBAgM=";
        let raw = decode_base64(b64).unwrap();
        let img2 = decode_ppm_p6(&raw).unwrap();
        assert_eq!((img2.width, img2.height, img2.rgb), (1, 1, vec![1, 2, 3]));
    }

    #[test]
    fn openai_request_and_sse_tool_calls_with_usage() {
        let req_json = json!({
            "model": "nemochonk-nano-95b-a7b",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "run pwd"},
                {
                    "role": "assistant",
                    "reasoning_content": "use bash",
                    "content": "",
                    "tool_calls": [{
                        "id": "call00001",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"cmd\":\"pwd\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call00001", "content": "/tmp"}
            ],
            "tools": [{
                "type": "function",
                "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}}
            }],
            "max_completion_tokens": 4096,
            "stream": true
        });
        let parsed: OpenAiChatRequest = serde_json::from_value(req_json).unwrap();
        assert_eq!(parsed.max_completion_tokens, Some(4096));
        assert_eq!(parsed.tools.as_ref().unwrap().len(), 1);
        let tcs = parse_openai_tool_calls(parsed.messages[2].get("tool_calls"));
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, "{\"cmd\":\"pwd\"}");

        let stats = GenerateStats {
            prompt_tokens: 120,
            generated_tokens: 25,
            prefill_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            mtp_accepted: 0,
            mtp_proposed: 0,
            prefix_cached_tokens: 0,
            finish_reason: "stop".to_owned(),
        };
        let calls = indexed_tool_calls(tool_calls_json(&tcs, |n| format!("call_7_{n}")));
        let delta = json!({"reasoning_content": "think", "tool_calls": calls});
        let mut chunk = chunk_json(
            "nemochonk-nano-95b-a7b",
            delta,
            Some(finish_reason(&tcs, &stats.finish_reason)),
        );
        chunk["usage"] = usage_of(&stats, &[]);
        let sse = sse_event(&chunk) + sse_done();
        assert!(sse.contains("\"reasoning_content\":\"think\""));
        assert!(sse.contains("\"tool_calls\""));
        assert!(sse.contains("\"id\":\"call_7_1\""));
        assert!(sse.contains("\"finish_reason\":\"tool_calls\""));
        assert!(sse.contains("\"prompt_tokens\":120"));
        assert!(sse.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn safety_rejects_zero_ppm_and_file_url_by_default() {
        assert!(decode_ppm_p6(b"P6\n0 10\n255\n").is_err());
        assert!(decode_ppm_p6(b"P6\n10 0\n255\n").is_err());
        // file:// is blocked unless NEMOCHONK_ALLOW_FILE_IMAGES=1
        assert!(decode_image_url("file:///etc/passwd").is_err());
        // --devices parses multi-GPU DP list
        let a = parse_args([
            "sm80-nemochonk-serve".to_owned(),
            "--devices".to_owned(),
            "0,1".to_owned(),
        ])
        .unwrap();
        assert_eq!(a.devices, vec![0, 1]);
    }
}
