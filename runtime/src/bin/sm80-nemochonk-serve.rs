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
use std::sync::{Arc, Mutex, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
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

use sm80_runtime::cuda::Context;
use sm80_runtime::nemochonk::config::NemoChonkConfig;
use sm80_runtime::nemochonk::tekken::{TOK_THINK, TOK_THINK_END, format_python_json};
use sm80_runtime::nemochonk::vision::pixtral_target_dims;
use sm80_runtime::nemochonk::{
    ChatMessage, DensePrecision, EmbeddingsPlacement, GenerateRequest, GenerateStats, ImageInput,
    NemoChonkEngine, NemoChonkEngineConfig, ReasoningEffort, TekkenTokenizer, ToolCallSpec,
};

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
        let next_val = |it: &mut std::vec::IntoIter<String>, name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--listen" => {
                let v = it.next().ok_or("missing value for --listen")?;
                args.listen = v
                    .parse()
                    .map_err(|e| format!("invalid --listen `{v}`: {e}"))?;
            }
            "--model" => args.model_name = it.next().ok_or("missing value for --model")?,
            "--model-dir" => {
                args.model_dir = PathBuf::from(it.next().ok_or("missing value for --model-dir")?);
            }
            "--kernels" => {
                args.kernels_dir = PathBuf::from(it.next().ok_or("missing value for --kernels")?);
            }
            "--marlin-dense-kernels" => {
                args.marlin_dense_kernels_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --marlin-dense-kernels")?,
                ));
            }
            "--cublaslt" => {
                args.cublaslt = Some(PathBuf::from(it.next().ok_or("missing value for --cublaslt")?));
            }
            "--cublaslt-tuning" => {
                args.cublaslt_tuning = Some(PathBuf::from(
                    it.next().ok_or("missing value for --cublaslt-tuning")?,
                ));
            }
            "--save-cublaslt-tuning" => {
                args.save_cublaslt_tuning = Some(PathBuf::from(
                    it.next().ok_or("missing value for --save-cublaslt-tuning")?,
                ));
            }
            "--autotune-cublaslt" => args.autotune_cublaslt = true,
            "--device" => {
                let v = it.next().ok_or("missing value for --device")?;
                let d: i32 = v.parse().map_err(|e| format!("invalid --device: {e}"))?;
                args.devices = vec![d];
            }
            "--devices" => {
                let v = it.next().ok_or("missing value for --devices")?;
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
                let v = it.next().ok_or("missing value for --max-queue")?;
                let q: usize = v.parse().map_err(|e| format!("invalid --max-queue: {e}"))?;
                if q == 0 {
                    return Err("--max-queue must be >= 1".to_owned());
                }
                args.max_queue = q;
            }
            "--max-context" => {
                let v = it.next().ok_or("missing value for --max-context")?;
                args.max_context = v.parse().map_err(|e| format!("invalid --max-context: {e}"))?;
            }
            "--max-chunk" => {
                let v = it.next().ok_or("missing value for --max-chunk")?;
                let c: usize = v.parse().map_err(|e| format!("invalid --max-chunk: {e}"))?;
                if c < 64 || !c.is_multiple_of(16) {
                    return Err("--max-chunk must be >= 64 and a multiple of 16".to_owned());
                }
                args.max_chunk = Some(c);
            }
            "--precision" => {
                let v = it.next().ok_or("missing value for --precision")?;
                args.precision = DensePrecision::parse(&v)?;
            }
            "--lm-head-precision" => {
                let v = it.next().ok_or("missing value for --lm-head-precision")?;
                args.lm_head_precision = DensePrecision::parse(&v)?;
            }
            "--embeddings" => {
                let v = it.next().ok_or("missing value for --embeddings")?;
                args.embeddings = EmbeddingsPlacement::parse(&v)?;
            }
            "--no-vision" => args.load_vision = false,
            "--no-mtp" => args.load_mtp = false,
            "--mtp-draft-steps" => {
                let v = it.next().ok_or("missing value for --mtp-draft-steps")?;
                args.mtp_draft_steps = v
                    .parse()
                    .map_err(|e| format!("invalid --mtp-draft-steps: {e}"))?;
            }
            "--verify-sha256" => args.verify_sha256 = true,
            "--thinking-answer-reserve" => {
                let v = it.next().ok_or("missing value for --thinking-answer-reserve")?;
                let n: usize = v
                    .parse()
                    .map_err(|e| format!("invalid --thinking-answer-reserve: {e}"))?;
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
            other => {
                let _ = next_val;
                return Err(format!("unknown argument `{other}`"));
            }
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

fn parse_openai_tool_calls(raw: Option<&Value>) -> Vec<ToolCallSpec> {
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
        out.push(ToolCallSpec {
            name: name.to_owned(),
            arguments,
        });
    }
    out
}

#[cfg(test)]
fn build_sse_response(
    model_name: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCallSpec],
    finish_reason: &str,
    usage: &Value,
) -> String {
    let mut sse = String::new();
    if !reasoning.is_empty() {
        let chunk = json!({
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "reasoning_content": reasoning},
                "finish_reason": Value::Null
            }]
        });
        sse.push_str(&format!("data: {chunk}\n\n"));
    }
    if !content.is_empty() {
        let chunk = json!({
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": Value::Null
            }]
        });
        sse.push_str(&format!("data: {chunk}\n\n"));
    }
    if !tool_calls.is_empty() {
        let tc_deltas: Vec<Value> = tool_calls
            .iter()
            .enumerate()
            .map(|(idx, tc)| {
                json!({
                    "index": idx,
                    "id": format!("call{:05}", idx + 1),
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                    }
                })
            })
            .collect();
        let chunk = json!({
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "tool_calls": tc_deltas},
                "finish_reason": Value::Null
            }]
        });
        sse.push_str(&format!("data: {chunk}\n\n"));
    }
    let final_chunk = json!({
        "object": "chat.completion.chunk",
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish_reason
        }],
        "usage": usage
    });
    sse.push_str(&format!("data: {final_chunk}\n\ndata: [DONE]\n\n"));
    sse
}

#[cfg(test)]
fn split_think_and_content(tok: &TekkenTokenizer, ids: &[i32]) -> (String, String) {
    let (r, c, _) = tok.parse_assistant_output(ids);
    (r, c)
}

fn json_response(status: StatusCode, body: Value) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(RespBody::Full(Full::new(Bytes::from(body.to_string()))))
        .unwrap()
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
    alive: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    last_prefix_hash: Arc<Mutex<u64>>,
    load_time_s: f64,
    measured_vram_bytes: usize,
    embeddings_on_gpu: bool,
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
        let alive: Vec<&WorkerHandle> = self
            .workers
            .iter()
            .filter(|w| w.alive.load(Ordering::Acquire))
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
            .filter(|w| w.alive.load(Ordering::Acquire))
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
            json!({
                "object": "list",
                "data": [{
                    "id": state.model_name,
                    "object": "model",
                    "owned_by": "sm80-nemochonk-serve"
                }]
            }),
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
                return Ok(json_response(status, json!({"error": format!("read body: {msg}")})));
            }
        };
        let chat_req: OpenAiChatRequest = match serde_json::from_slice(&body_bytes) {
            Ok(v) => v,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("invalid json: {e}")}),
                ));
            }
        };
        let effort = match chat_req.reasoning_effort.as_deref() {
            Some(s) => match ReasoningEffort::parse(s) {
                Ok(e) => Some(e),
                Err(err) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": err}))),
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
                                        return Ok(json_response(
                                            StatusCode::BAD_REQUEST,
                                            json!({"error": err}),
                                        ));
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
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": "empty prompt"}),
            ));
        }
        let total_budget = match prompt_ids.len().checked_add(max_tokens) {
            Some(tot) if tot <= state.max_context => tot,
            _ => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({
                        "error": format!(
                            "prompt ({}) + max_tokens ({}) exceeds max_context ({})",
                            prompt_ids.len(),
                            max_tokens,
                            state.max_context
                        )
                    }),
                ));
            }
        };
        let _ = total_budget;

        let affinity_hash = compute_prefix_affinity_hash(&prompt_ids, &images);
        let Some(worker) = state.select_worker(affinity_hash) else {
            return Ok(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": "no live engine workers available"}),
            ));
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

        if chat_req.stream {
            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);
            let (body_tx, body_rx) = tokio::sync::mpsc::channel::<Bytes>(64);
            worker.in_flight.fetch_add(1, Ordering::AcqRel);
            let send_res = worker.tx.try_send(WorkerJob {
                req: gen_req,
                reply: None,
                stream_tx: Some(ev_tx),
                in_flight: Arc::clone(&worker.in_flight),
            });
            match send_res {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    worker.in_flight.fetch_sub(1, Ordering::AcqRel);
                    return Ok(json_response(
                        StatusCode::TOO_MANY_REQUESTS,
                        json!({"error": "server busy: worker queue full"}),
                    ));
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    worker.in_flight.fetch_sub(1, Ordering::AcqRel);
                    return Ok(json_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        json!({"error": "engine worker unavailable"}),
                    ));
                }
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
                            let clean_r = r.trim_end_matches('\u{FFFD}');
                            let clean_c = c.trim_end_matches('\u{FFFD}');
                            let mut delta = serde_json::Map::new();
                            if !sent_role {
                                delta.insert("role".to_owned(), Value::String("assistant".to_owned()));
                                sent_role = true;
                            }
                            if clean_r.len() > sent_r && clean_r.is_char_boundary(sent_r) {
                                delta.insert(
                                    "reasoning_content".to_owned(),
                                    Value::String(clean_r[sent_r..].to_owned()),
                                );
                                sent_r = clean_r.len();
                            }
                            if clean_c.len() > sent_c && clean_c.is_char_boundary(sent_c) {
                                delta.insert(
                                    "content".to_owned(),
                                    Value::String(clean_c[sent_c..].to_owned()),
                                );
                                sent_c = clean_c.len();
                            }
                            if delta.contains_key("reasoning_content") || delta.contains_key("content") {
                                let chunk = json!({
                                    "object": "chat.completion.chunk",
                                    "model": st.model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": Value::Object(delta),
                                        "finish_reason": Value::Null
                                    }]
                                });
                                if body_tx
                                    .send(Bytes::from(format!("data: {chunk}\n\n")))
                                    .await
                                    .is_err()
                                {
                                    // Client disconnected: dropping ev_rx cancels GPU generation!
                                    return;
                                }
                            }
                        }
                        StreamEvent::Done(Ok((ids, stats))) => {
                            let (r, c, tool_calls) = st.tokenizer.parse_assistant_output(&ids);
                            let reasoning_tokens = count_reasoning_tokens(&ids);
                            let finish_reason = if !tool_calls.is_empty() && stats.finish_reason != "length" {
                                "tool_calls"
                            } else {
                                stats.finish_reason.as_str()
                            };
                            let mut tail_delta = serde_json::Map::new();
                            if !sent_role {
                                tail_delta.insert("role".to_owned(), Value::String("assistant".to_owned()));
                            }
                            if r.len() > sent_r && r.is_char_boundary(sent_r) {
                                tail_delta.insert("reasoning_content".to_owned(), Value::String(r[sent_r..].to_owned()));
                            }
                            if c.len() > sent_c && c.is_char_boundary(sent_c) {
                                tail_delta.insert("content".to_owned(), Value::String(c[sent_c..].to_owned()));
                            }
                            if !tool_calls.is_empty() {
                                let tc_deltas: Vec<Value> = tool_calls
                                    .iter()
                                    .enumerate()
                                    .map(|(idx, tc)| {
                                        json!({
                                            "index": idx,
                                            "id": format!("call_{req_id}_{}", idx + 1),
                                            "type": "function",
                                            "function": {
                                                "name": tc.name,
                                                "arguments": tc.arguments
                                            }
                                        })
                                    })
                                    .collect();
                                tail_delta.insert("tool_calls".to_owned(), Value::Array(tc_deltas));
                            }
                            if tail_delta.contains_key("reasoning_content")
                                || tail_delta.contains_key("content")
                                || tail_delta.contains_key("tool_calls")
                            {
                                let chunk = json!({
                                    "object": "chat.completion.chunk",
                                    "model": st.model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": Value::Object(tail_delta),
                                        "finish_reason": Value::Null
                                    }]
                                });
                                if body_tx.send(Bytes::from(format!("data: {chunk}\n\n"))).await.is_err() {
                                    return;
                                }
                            }
                            let final_chunk = json!({
                                "object": "chat.completion.chunk",
                                "model": st.model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason
                                }],
                                "usage": {
                                    "prompt_tokens": stats.prompt_tokens,
                                    "completion_tokens": stats.generated_tokens,
                                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                    "prompt_tokens_details": {
                                        "cached_tokens": stats.prefix_cached_tokens
                                    },
                                    "completion_tokens_details": {
                                        "reasoning_tokens": reasoning_tokens
                                    }
                                },
                                "timings": {
                                    "device": worker_dev,
                                    "prefill_ms": stats.prefill_ms,
                                    "decode_ms": stats.decode_ms,
                                    "decode_tok_s": stats.decode_tok_s,
                                    "mtp_accepted": stats.mtp_accepted,
                                    "mtp_proposed": stats.mtp_proposed,
                                    "prefix_cached_tokens": stats.prefix_cached_tokens
                                }
                            });
                            let _ = body_tx
                                .send(Bytes::from(format!("data: {final_chunk}\n\ndata: [DONE]\n\n")))
                                .await;
                            return;
                        }
                        StreamEvent::Done(Err(err)) => {
                            let err_chunk = json!({"error": err});
                            let _ = body_tx
                                .send(Bytes::from(format!("data: {err_chunk}\n\ndata: [DONE]\n\n")))
                                .await;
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
        worker.in_flight.fetch_add(1, Ordering::AcqRel);
        let worker_dev = worker.device;
        match worker.tx.try_send(WorkerJob {
            req: gen_req,
            reply: Some(reply_tx),
            stream_tx: None,
            in_flight: Arc::clone(&worker.in_flight),
        }) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                worker.in_flight.fetch_sub(1, Ordering::AcqRel);
                return Ok(json_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    json!({"error": "server busy: worker queue full"}),
                ));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                worker.in_flight.fetch_sub(1, Ordering::AcqRel);
                return Ok(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error": "engine worker unavailable"}),
                ));
            }
        }
        let result = match reply_rx.await {
            Ok(r) => r,
            Err(_) => Err("engine worker dropped request".to_owned()),
        };
        match result {
            Ok((ids, stats)) => {
                let (reasoning, content, tool_calls) = state.tokenizer.parse_assistant_output(&ids);
                let reasoning_tokens = count_reasoning_tokens(&ids);
                let finish_reason = if !tool_calls.is_empty() && stats.finish_reason != "length" {
                    "tool_calls"
                } else {
                    stats.finish_reason.as_str()
                };
                let usage = json!({
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_cached_tokens
                    },
                    "completion_tokens_details": {
                        "reasoning_tokens": reasoning_tokens
                    }
                });
                let mut msg_obj = json!({
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": content
                });
                if !tool_calls.is_empty() {
                    let tc_json: Vec<Value> = tool_calls
                        .iter()
                        .enumerate()
                        .map(|(idx, tc)| {
                            json!({
                                "id": format!("call_{req_id}_{}", idx + 1),
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments
                                }
                            })
                        })
                        .collect();
                    msg_obj["tool_calls"] = Value::Array(tc_json);
                }
                return Ok(json_response(
                    StatusCode::OK,
                    json!({
                        "object": "chat.completion",
                        "model": state.model_name,
                        "choices": [{
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": finish_reason
                        }],
                        "usage": usage,
                        "timings": {
                            "device": worker_dev,
                            "prefill_ms": stats.prefill_ms,
                            "decode_ms": stats.decode_ms,
                            "decode_tok_s": stats.decode_tok_s,
                            "mtp_accepted": stats.mtp_accepted,
                            "mtp_proposed": stats.mtp_proposed,
                            "prefix_cached_tokens": stats.prefix_cached_tokens
                        }
                    }),
                ));
            }
            Err(err) => {
                let status = if err.contains("exceeds max_context") || err.contains("must be non-empty") {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return Ok(json_response(status, json!({"error": err})));
            }
        }
    }

    Ok(json_response(
        StatusCode::NOT_FOUND,
        json!({"error": "not found"}),
    ))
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

    let cfg = match NemoChonkConfig::from_dir(&args.model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            std::process::exit(1);
        }
    };
    let w8a16 = args.precision.is_w8a16();
    let footprint = match cfg.estimate_footprint(
        args.max_context,
        w8a16,
        args.load_vision,
        args.load_mtp,
    ) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("footprint error: {e}");
            std::process::exit(1);
        }
    };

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

    let tokenizer = match TekkenTokenizer::from_dir(&args.model_dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer error: {e}");
            std::process::exit(1);
        }
    };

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
        let alive = Arc::new(AtomicBool::new(false));
        let alive_w = Arc::clone(&alive);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let last_prefix_hash = Arc::new(Mutex::new(0u64));

        std::thread::Builder::new()
            .name(format!("nemochonk-gpu-worker-{dev_id}"))
            .spawn(move || {
                struct AliveGuard(Arc<AtomicBool>);
                impl Drop for AliveGuard {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = AliveGuard(Arc::clone(&alive_w));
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
                alive_w.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok((
                    engine.load_time_s,
                    engine.footprint.total_vram_bytes,
                    engine.measured_vram_bytes,
                    engine.embeddings_on_gpu,
                )));
                while let Ok(job) = worker_rx.recv() {
                    let res = if let Some(stx) = &job.stream_tx {
                        let r = engine.generate(&job.req, |tok| {
                            stx.blocking_send(StreamEvent::Token(tok)).is_ok()
                        });
                        let _ = stx.blocking_send(StreamEvent::Done(r));
                        None
                    } else {
                        Some(engine.generate(&job.req, |_| true))
                    };
                    job.in_flight.fetch_sub(1, Ordering::AcqRel);
                    if let (Some(rep), Some(r)) = (job.reply, res) {
                        let _ = rep.send(r);
                    }
                }
            })
            .expect("spawn nemochonk gpu worker");
        pending_workers.push((dev_id, worker_tx, alive, in_flight, last_prefix_hash, ready_rx));
    }

    let mut workers = Vec::with_capacity(pending_workers.len());
    for (dev_id, tx, alive, in_flight, last_prefix_hash, ready_rx) in pending_workers {
        let (load_time_s, est_vram_bytes, measured_vram_bytes, embeddings_on_gpu) =
            match ready_rx.recv() {
                Ok(Ok(info)) => info,
                Ok(Err(e)) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
                Err(_) => {
                    eprintln!("GPU {dev_id} engine worker exited during startup");
                    std::process::exit(1);
                }
            };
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
            alive,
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
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(p) => p,
            Err(_) => continue,
        };
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            let _ = http1::Builder::new()
                .serve_connection(io, service_fn(move |req| handle_request(req, Arc::clone(&st))))
                .await;
        });
    }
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
    fn split_think_and_content_separates_tags() {
        let tok = TekkenTokenizer::synthetic_ascii();
        let mut ids = vec![TOK_THINK];
        ids.extend(tok.encode_text("plan"));
        ids.push(TOK_THINK_END);
        ids.extend(tok.encode_text("Paris"));
        let (r, c) = split_think_and_content(&tok, &ids);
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

        let usage = json!({"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145});
        let sse = build_sse_response(
            "nemochonk-nano-95b-a7b",
            "think",
            "",
            &tcs,
            "tool_calls",
            &usage,
        );
        assert!(sse.contains("\"reasoning_content\":\"think\""));
        assert!(sse.contains("\"tool_calls\""));
        assert!(sse.contains("\"id\":\"call00001\""));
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
