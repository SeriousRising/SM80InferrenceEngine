//! Native OpenAI-compatible HTTP/SSE server for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
//! (+ optional `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter
//!  and 50L ViT-G/14 Perception Encoder) on a single SM80 GPU.
//!
//! Default behavior is a DRY RUN that validates `config.json` and prints the exact VRAM
//! footprint plan without touching any GPU. Pass `--execute` to load weights and serve.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context as TaskContext, Poll};

use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;

use sm80_runtime::cuda::Context;
use sm80_runtime::muse_glimmer::tokenizer::{
    build_openai_tool_calls_json_with_prefix, resolve_reasoning_effort,
};
use sm80_runtime::muse_glimmer::{
    GenerateRequest, GenerateStats, MuseDFlash2Config, MuseEngine, MuseEngineConfig,
    MuseGlimmerConfig, MuseTokenizer, PreprocessedMuseImage, decode_image_bytes,
    is_puli_ternary_dir, preprocess_muse_rgb_with_hash,
};

type ResponseBody = BoxBody<Bytes, Infallible>;
const WORKER_QUEUE_CAP: usize = 16;
const SSE_CHANNEL_CAP: usize = 64;
const HOST_IMAGE_CACHE_MAX: usize = 8;

/// Cancels an in-flight non-streaming request if the client drops the HTTP connection.
struct CancelOnDrop {
    cancel: Arc<AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Streaming SSE response body backed by a bounded channel; dropping the body (e.g. client
/// disconnect) immediately flips `cancel` so the GPU worker aborts between decode rounds.
struct ChannelSseBody {
    rx: tokio::sync::mpsc::Receiver<Bytes>,
    cancel: Arc<AtomicBool>,
}

impl Drop for ChannelSseBody {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Body for ChannelSseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

const USAGE: &str = "\
Usage: sm80-muse-glimmer-serve [OPTIONS]

Native single-card SM80 OpenAI HTTP/SSE server for meta-models/Muse-Glimmer-1.5-30B-NVFP4
(+ optional DFlash-2 assistant drafter & 50L ViT-G/14 Perception Encoder).
Default behavior is a DRY RUN (no GPU access). Pass --execute to load and serve.

Options:
  --execute                        Load weights onto GPU and start HTTP server (default: dry run)
  --model-dir DIR                  Target checkpoint directory (NVFP4 or Puli glimmer-ternary-v1)
  --vision-dir DIR                 Optional external Muse checkpoint directory to load 50L ViT-G/14 from
  --dflash2-dir DIR                Optional DFlash-2 assistant directory
  --kernels DIR                    Directory containing muse_ops.cubin and muse_vision.cubin
  --marlin-moe-dir DIR             SM80 Marlin MoE pack (NVFP4 repack kernels)
  --marlin-moe-fast-dir DIR        SM80 Marlin MoE Fast pack (100% lossless NVFP4 GEMM/SwiGLU)
  --cublaslt PATH                  Optional explicit path to libcublasLt.so
  --cublaslt-tuning PATH           Optional pre-tuned cuBLASLt BF16 JSON table
  --save-cublaslt-tuning PATH      Autotune key BF16 GEMM shapes at startup and save table
  --max-chunk N                    Prefill chunk size (default: 4608 on >=72 GiB, 2048 otherwise)
  --device N                       CUDA device ordinal (default: 0)
  --max-context N                  Maximum KV cache context length in tokens (default: 65536)
  --listen ADDR                    HTTP bind address (default: 127.0.0.1:18428)
  --model NAME                     Served OpenAI model ID (default: muse-glimmer-1.5-30b-nvfp4)
  --no-vision                      Skip loading 50L ViT-G/14 vision encoder (text-only)
  --no-dflash2                     Disable DFlash-2 even if --dflash2-dir is set
  --no-cuda-graph                  Disable static CUDA Graph capture
  -h, --help                       Print this help message and exit";

#[derive(Clone, Debug)]
struct CliArgs {
    listen: SocketAddr,
    model_name: String,
    model_dir: PathBuf,
    vision_dir: Option<PathBuf>,
    dflash2_dir: Option<PathBuf>,
    kernels_dir: PathBuf,
    marlin_moe_dir: PathBuf,
    marlin_moe_fast_dir: PathBuf,
    cublaslt: Option<PathBuf>,
    cublaslt_tuning: Option<PathBuf>,
    save_cublaslt_tuning: Option<PathBuf>,
    max_prefill_chunk: Option<usize>,
    device: i32,
    max_context: usize,
    load_vision: bool,
    enable_dflash2: bool,
    use_cuda_graphs: bool,
    execute: bool,
    show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:18428".parse().unwrap(),
            model_name: "muse-glimmer-1.5-30b-nvfp4".to_owned(),
            model_dir: PathBuf::from(".local/models/Muse-Glimmer-1.5-30B-NVFP4"),
            vision_dir: None,
            dflash2_dir: None,
            kernels_dir: PathBuf::from(".local/muse-glimmer-kernels"),
            marlin_moe_dir: PathBuf::from("kernels/marlin_moe"),
            marlin_moe_fast_dir: PathBuf::from("kernels/marlin_moe_fast"),
            cublaslt: None,
            cublaslt_tuning: None,
            save_cublaslt_tuning: None,
            max_prefill_chunk: None,
            device: 0,
            max_context: 65_536,
            load_vision: true,
            enable_dflash2: true,
            use_cuda_graphs: true,
            execute: false,
            show_help: false,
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
                let v = it.next().ok_or("missing value for --listen")?;
                args.listen = v.parse().map_err(|e| format!("invalid --listen `{v}`: {e}"))?;
            }
            "--model" => args.model_name = it.next().ok_or("missing value for --model")?,
            "--model-dir" => args.model_dir = PathBuf::from(it.next().ok_or("missing value for --model-dir")?),
            "--vision-dir" => args.vision_dir = Some(PathBuf::from(it.next().ok_or("missing value for --vision-dir")?)),
            "--dflash2-dir" => args.dflash2_dir = Some(PathBuf::from(it.next().ok_or("missing value for --dflash2-dir")?)),
            "--kernels" => args.kernels_dir = PathBuf::from(it.next().ok_or("missing value for --kernels")?),
            "--marlin-moe-dir" => args.marlin_moe_dir = PathBuf::from(it.next().ok_or("missing value for --marlin-moe-dir")?),
            "--marlin-moe-fast-dir" => args.marlin_moe_fast_dir = PathBuf::from(it.next().ok_or("missing value for --marlin-moe-fast-dir")?),
            "--cublaslt" => args.cublaslt = Some(PathBuf::from(it.next().ok_or("missing value for --cublaslt")?)),
            "--cublaslt-tuning" => {
                args.cublaslt_tuning = Some(PathBuf::from(it.next().ok_or("missing value for --cublaslt-tuning")?));
            }
            "--save-cublaslt-tuning" => {
                args.save_cublaslt_tuning = Some(PathBuf::from(it.next().ok_or("missing value for --save-cublaslt-tuning")?));
            }
            "--max-chunk" => {
                let v = it.next().ok_or("missing value for --max-chunk")?;
                args.max_prefill_chunk = Some(v.parse().map_err(|e| format!("invalid --max-chunk `{v}`: {e}"))?);
            }
            "--device" => {
                let v = it.next().ok_or("missing value for --device")?;
                args.device = v.parse().map_err(|e| format!("invalid --device `{v}`: {e}"))?;
            }
            "--max-context" => {
                let v = it.next().ok_or("missing value for --max-context")?;
                args.max_context = v.parse().map_err(|e| format!("invalid --max-context `{v}`: {e}"))?;
            }
            "--no-vision" => args.load_vision = false,
            "--no-dflash2" => args.enable_dflash2 = false,
            "--no-cuda-graph" => args.use_cuda_graphs = false,
            "--execute" => args.execute = true,
            "-h" | "--help" => args.show_help = true,
            other => return Err(format!("unknown argument `{other}`\n\n{USAGE}")),
        }
    }
    Ok(args)
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    use_dflash2: Option<bool>,
    #[serde(default)]
    use_cuda_graphs: Option<bool>,
}

enum StreamEvent {
    Tokens(Vec<i32>),
    Done(Result<(Vec<i32>, GenerateStats), String>),
}

struct WorkerJob {
    req: GenerateRequest,
    cancel: Arc<AtomicBool>,
    stream_tx: Option<tokio::sync::mpsc::Sender<StreamEvent>>,
    reply: Option<tokio::sync::oneshot::Sender<Result<(Vec<i32>, GenerateStats), String>>>,
}

struct AppState {
    model_name: String,
    model_attribution: Option<String>,
    max_context: usize,
    tokenizer: MuseTokenizer,
    vision_cfg: sm80_runtime::muse_glimmer::MuseVisionConfig,
    has_dflash2: bool,
    has_vision: bool,
    worker_alive: Arc<AtomicBool>,
    tx: mpsc::SyncSender<WorkerJob>,
    image_cache: Mutex<Vec<([u8; 32], PreprocessedMuseImage)>>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn extract_images_from_messages(
    messages: &[Value],
    vision_cfg: &sm80_runtime::muse_glimmer::MuseVisionConfig,
    image_cache: &Mutex<Vec<([u8; 32], PreprocessedMuseImage)>>,
) -> Result<Vec<PreprocessedMuseImage>, String> {
    let mut images = Vec::new();
    for msg in messages {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(ptype, "video_url" | "video" | "input_video") {
                return Err(format!("unsupported multimodal content type `{ptype}`"));
            }
            if !matches!(ptype, "image_url" | "image" | "input_image") {
                continue;
            }
            let url = part
                .get("image_url")
                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                .or_else(|| part.get("url").and_then(Value::as_str))
                .ok_or_else(|| "image part missing image_url.url".to_owned())?;
            let b64 = if let Some(rest) = url.strip_prefix("data:") {
                rest.split_once(";base64,")
                    .map(|(_, data)| data)
                    .ok_or_else(|| "image data URI must be base64-encoded".to_owned())?
            } else {
                return Err("only data:image/...;base64,... URIs are supported".to_owned());
            };
            let raw = decode_base64(b64)?;
            let mut raw_hash = [0u8; 32];
            raw_hash.copy_from_slice(&Sha256::digest(&raw));
            let cached = {
                let mut guard = image_cache.lock().unwrap();
                if let Some(pos) = guard.iter().position(|(h, _)| *h == raw_hash) {
                    let entry = guard.remove(pos);
                    let cloned = entry.1.clone();
                    guard.push(entry);
                    Some(cloned)
                } else {
                    None
                }
            };
            let pre = if let Some(hit) = cached {
                hit
            } else {
                let (rgb, h, w) = decode_image_bytes(&raw)?;
                let built = preprocess_muse_rgb_with_hash(&rgb, h, w, vision_cfg, Some(raw_hash))?;
                let mut guard = image_cache.lock().unwrap();
                if guard.len() >= HOST_IMAGE_CACHE_MAX {
                    guard.remove(0);
                }
                guard.push((raw_hash, built.clone()));
                built
            };
            images.push(pre);
        }
    }
    Ok(images)
}

fn json_response(status: StatusCode, body: Value) -> Response<ResponseBody> {
    json_response_with_attr(status, body, None)
}

fn json_response_with_attr(
    status: StatusCode,
    body: Value,
    attribution: Option<&str>,
) -> Response<ResponseBody> {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
    let mut b = Response::builder()
        .status(status)
        .header("content-type", "application/json");
    if let Some(attr) = attribution {
        b = b.header("x-model-attribution", attr);
    }
    b.body(Full::new(Bytes::from(bytes)).boxed()).unwrap()
}

fn format_sse_frame(payload: &Value) -> Bytes {
    let mut s = String::from("data: ");
    s.push_str(&serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_owned()));
    s.push_str("\n\n");
    Bytes::from(s)
}

async fn send_sse_chunk(tx: &tokio::sync::mpsc::Sender<Bytes>, payload: &Value) -> bool {
    tx.send(format_sse_frame(payload)).await.is_ok()
}

/// Returns the safe UTF-8 prefix length excluding any trailing incomplete `\u{FFFD}` sequences.
fn safe_stream_prefix_len(s: &str) -> usize {
    let trimmed = s.trim_end_matches('\u{FFFD}');
    trimmed.len()
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<ResponseBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if method == Method::GET && path == "/health" {
        if !state.worker_alive.load(Ordering::Acquire) {
            return Ok(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({
                    "status": "unhealthy",
                    "error": "gpu worker exited",
                    "model": state.model_name,
                }),
            ));
        }
        return Ok(json_response_with_attr(
            StatusCode::OK,
            json!({
                "status": "ok",
                "model": state.model_name,
                "model_attribution": state.model_attribution,
                "max_context": state.max_context,
                "dflash2": state.has_dflash2,
                "vision": state.has_vision,
            }),
            state.model_attribution.as_deref(),
        ));
    }

    if method == Method::GET && path == "/v1/models" {
        let mut entry = json!({
            "id": state.model_name,
            "object": "model",
            "owned_by": "sm80-muse-glimmer-serve",
            "max_model_len": state.max_context,
        });
        if let Some(ref attr) = state.model_attribution {
            entry.as_object_mut().unwrap().insert("model_attribution".to_owned(), json!(attr));
        }
        return Ok(json_response_with_attr(
            StatusCode::OK,
            json!({
                "object": "list",
                "data": [entry]
            }),
            state.model_attribution.as_deref(),
        ));
    }

    if method == Method::POST && path == "/v1/chat/completions" {
        let body_bytes = match req.into_body().collect().await {
            Ok(b) => b.to_bytes(),
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": format!("failed reading body: {e}")}}),
                ));
            }
        };
        let chat: ChatRequest = match serde_json::from_slice(&body_bytes) {
            Ok(c) => c,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": format!("invalid JSON: {e}")}}),
                ));
            }
        };
        if let Some(ref requested) = chat.model
            && !requested.is_empty()
            && requested != &state.model_name
        {
            return Ok(json_response(
                StatusCode::NOT_FOUND,
                json!({"error": {"message": format!("unknown model `{requested}` (served: `{}`)", state.model_name)}}),
            ));
        }

        let images = match extract_images_from_messages(
            &chat.messages,
            &state.vision_cfg,
            &state.image_cache,
        ) {
            Ok(imgs) => imgs,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": e}}),
                ));
            }
        };

        let enable_thinking = chat
            .chat_template_kwargs
            .as_ref()
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool);
        let raw_effort = chat.reasoning_effort.as_deref().or_else(|| {
            chat.chat_template_kwargs
                .as_ref()
                .and_then(|m| m.get("reasoning_effort"))
                .and_then(Value::as_str)
        });
        let effort = resolve_reasoning_effort(raw_effort, enable_thinking);

        let rendered = match state.tokenizer.render_chat_prompt(
            &chat.messages,
            chat.tools.as_deref(),
            effort,
            chat.response_format.as_ref(),
            true,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": e}}),
                ));
            }
        };
        let base_ids = match state.tokenizer.encode(&rendered, true) {
            Ok(ids) => ids,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": e}}),
                ));
            }
        };
        let img_counts: Vec<usize> = images.iter().map(|im| im.num_tokens).collect();
        let (prompt_ids, patch_positions) =
            match state.tokenizer.expand_image_patches(&base_ids, &img_counts) {
                Ok(v) => v,
                Err(e) => {
                    return Ok(json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": {"message": e}}),
                    ));
                }
            };

        if prompt_ids.len() >= state.max_context {
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": {"message": format!("prompt length ({}) must be < max_context ({})", prompt_ids.len(), state.max_context)}}),
            ));
        }
        let requested_max = chat.max_completion_tokens.or(chat.max_tokens).unwrap_or(4096);
        if requested_max == 0 {
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                json!({"error": {"message": "max_tokens / max_completion_tokens must be >= 1"}}),
            ));
        }
        let max_tokens = requested_max.min(state.max_context - prompt_ids.len());

        let gen_req = GenerateRequest {
            prompt_ids,
            images,
            patch_positions,
            eos_ids: state.tokenizer.eos_ids.clone(),
            max_tokens,
            temperature: chat.temperature.unwrap_or(0.0),
            top_p: chat.top_p.unwrap_or(0.95),
            top_k: chat.top_k.unwrap_or(64),
            seed: chat.seed.unwrap_or(42),
            use_dflash2: chat.use_dflash2.unwrap_or(state.has_dflash2),
            use_cuda_graphs: chat.use_cuda_graphs.unwrap_or(true),
        };

        let id = format!(
            "chatcmpl-mg-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_micros())
        );
        let cancel = Arc::new(AtomicBool::new(false));

        if chat.stream.unwrap_or(false) {
            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel::<StreamEvent>(SSE_CHANNEL_CAP);
            let job = WorkerJob {
                req: gen_req,
                cancel: Arc::clone(&cancel),
                stream_tx: Some(ev_tx),
                reply: None,
            };
            match state.tx.try_send(job) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    return Ok(json_response(
                        StatusCode::TOO_MANY_REQUESTS,
                        json!({"error": {"message": "server busy: request queue full"}}),
                    ));
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Ok(json_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({"error": {"message": "worker channel closed"}}),
                    ));
                }
            }

            let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Bytes>(SSE_CHANNEL_CAP);
            let st_stream = Arc::clone(&state);
            let id_stream = id.clone();
            let cancel_stream = Arc::clone(&cancel);
            tokio::spawn(async move {
                if !send_sse_chunk(&sse_tx, &json!({
                    "id": id_stream,
                    "object": "chat.completion.chunk",
                    "model": st_stream.model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                }))
                .await
                {
                    cancel_stream.store(true, Ordering::Relaxed);
                    return;
                }

                let mut all_ids: Vec<i32> = Vec::new();
                let mut sent_reasoning = 0usize;
                let mut sent_content = 0usize;

                while let Some(ev) = ev_rx.recv().await {
                    match ev {
                        StreamEvent::Tokens(toks) => {
                            all_ids.extend_from_slice(&toks);
                            if let Ok(parsed) =
                                st_stream.tokenizer.parse_generated_tokens_streaming(&all_ids, false)
                            {
                                let safe_r = safe_stream_prefix_len(&parsed.reasoning_content);
                                if safe_r > sent_reasoning
                                    && parsed.reasoning_content.is_char_boundary(sent_reasoning)
                                    && parsed.reasoning_content.is_char_boundary(safe_r)
                                {
                                    let delta = &parsed.reasoning_content[sent_reasoning..safe_r];
                                    if !send_sse_chunk(&sse_tx, &json!({
                                        "id": id_stream,
                                        "object": "chat.completion.chunk",
                                        "model": st_stream.model_name,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": delta}, "finish_reason": null}]
                                    }))
                                    .await
                                    {
                                        cancel_stream.store(true, Ordering::Relaxed);
                                        return;
                                    }
                                    sent_reasoning = safe_r;
                                }
                                let safe_c = safe_stream_prefix_len(&parsed.content);
                                if safe_c > sent_content
                                    && parsed.content.is_char_boundary(sent_content)
                                    && parsed.content.is_char_boundary(safe_c)
                                {
                                    let delta = &parsed.content[sent_content..safe_c];
                                    if !send_sse_chunk(&sse_tx, &json!({
                                        "id": id_stream,
                                        "object": "chat.completion.chunk",
                                        "model": st_stream.model_name,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                                    }))
                                    .await
                                    {
                                        cancel_stream.store(true, Ordering::Relaxed);
                                        return;
                                    }
                                    sent_content = safe_c;
                                }
                            }
                        }
                        StreamEvent::Done(Ok((tok_ids, stats))) => {
                            if let Ok(parsed) =
                                st_stream.tokenizer.parse_generated_tokens_streaming(&tok_ids, true)
                            {
                                if parsed.reasoning_content.len() > sent_reasoning
                                    && parsed.reasoning_content.is_char_boundary(sent_reasoning)
                                {
                                    let delta = &parsed.reasoning_content[sent_reasoning..];
                                    let _ = send_sse_chunk(&sse_tx, &json!({
                                        "id": id_stream,
                                        "object": "chat.completion.chunk",
                                        "model": st_stream.model_name,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": delta}, "finish_reason": null}]
                                    }))
                                    .await;
                                }
                                if parsed.content.len() > sent_content
                                    && parsed.content.is_char_boundary(sent_content)
                                {
                                    let delta = &parsed.content[sent_content..];
                                    let _ = send_sse_chunk(&sse_tx, &json!({
                                        "id": id_stream,
                                        "object": "chat.completion.chunk",
                                        "model": st_stream.model_name,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                                    }))
                                    .await;
                                }
                                let tool_calls_json =
                                    build_openai_tool_calls_json_with_prefix(&parsed.tool_calls, &id_stream);
                                if !tool_calls_json.is_empty() {
                                    let indexed: Vec<Value> = tool_calls_json
                                        .iter()
                                        .enumerate()
                                        .map(|(i, tc)| {
                                            let mut m = tc.as_object().cloned().unwrap_or_default();
                                            m.insert("index".to_owned(), json!(i));
                                            Value::Object(m)
                                        })
                                        .collect();
                                    let _ = send_sse_chunk(&sse_tx, &json!({
                                        "id": id_stream,
                                        "object": "chat.completion.chunk",
                                        "model": st_stream.model_name,
                                        "choices": [{"index": 0, "delta": {"tool_calls": indexed}, "finish_reason": null}]
                                    }))
                                    .await;
                                }
                                let finish_reason = if !parsed.tool_calls.is_empty() {
                                    "tool_calls".to_owned()
                                } else {
                                    stats.finish_reason.clone()
                                };
                                let usage = json!({
                                    "prompt_tokens": stats.prompt_tokens,
                                    "completion_tokens": stats.generated_tokens,
                                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                    "completion_tokens_details": {
                                        "reasoning_tokens": parsed.reasoning_tokens,
                                    },
                                    "timings": {
                                        "vision_ms": stats.vision_ms,
                                        "prefill_ms": stats.prefill_ms,
                                        "decode_ms": stats.decode_ms,
                                        "decode_tok_s": stats.decode_tok_s,
                                        "prefix_cache_hit_tokens": stats.prefix_cache_hit_tokens,
                                        "dflash2_rounds": stats.dflash2_rounds,
                                        "dflash2_accepted": stats.dflash2_accepted,
                                        "dflash2_proposed": stats.dflash2_proposed,
                                    }
                                });
                                let _ = send_sse_chunk(&sse_tx, &json!({
                                    "id": id_stream,
                                    "object": "chat.completion.chunk",
                                    "model": st_stream.model_name,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                    "usage": usage,
                                }))
                                .await;
                            }
                            let _ = sse_tx.send(Bytes::from_static(b"data: [DONE]\n\n")).await;
                            break;
                        }
                        StreamEvent::Done(Err(e)) => {
                            let _ = send_sse_chunk(&sse_tx, &json!({"error": {"message": e}})).await;
                            let _ = sse_tx.send(Bytes::from_static(b"data: [DONE]\n\n")).await;
                            break;
                        }
                    }
                }
            });

            let body = ChannelSseBody { rx: sse_rx, cancel }.boxed();
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .header("cache-control", "no-cache");
            if let Some(ref attr) = state.model_attribution {
                resp = resp.header("x-model-attribution", attr.as_str());
            }
            return Ok(resp.body(body).unwrap());
        }

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let mut cancel_guard = CancelOnDrop::new(Arc::clone(&cancel));
        let job = WorkerJob {
            req: gen_req,
            cancel: Arc::clone(&cancel),
            stream_tx: None,
            reply: Some(reply_tx),
        };
        match state.tx.try_send(job) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                cancel_guard.disarm();
                return Ok(json_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    json!({"error": {"message": "server busy: request queue full"}}),
                ));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                cancel_guard.disarm();
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": "worker channel closed"}}),
                ));
            }
        }

        let (tok_ids, stats) = match reply_rx.await {
            Ok(Ok(r)) => {
                cancel_guard.disarm();
                r
            }
            Ok(Err(e)) => {
                cancel_guard.disarm();
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": e}}),
                ));
            }
            Err(_) => {
                cancel_guard.disarm();
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": "worker dropped reply"}}),
                ));
            }
        };

        let parsed = match state.tokenizer.parse_generated_tokens(&tok_ids) {
            Ok(p) => p,
            Err(e) => {
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": e}}),
                ));
            }
        };

        let finish_reason = if !parsed.tool_calls.is_empty() {
            "tool_calls".to_owned()
        } else {
            stats.finish_reason.clone()
        };
        let tool_calls_json = build_openai_tool_calls_json_with_prefix(&parsed.tool_calls, &id);

        let usage = json!({
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.generated_tokens,
            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
            "completion_tokens_details": {
                "reasoning_tokens": parsed.reasoning_tokens,
            },
            "timings": {
                "vision_ms": stats.vision_ms,
                "prefill_ms": stats.prefill_ms,
                "decode_ms": stats.decode_ms,
                "decode_tok_s": stats.decode_tok_s,
                "prefix_cache_hit_tokens": stats.prefix_cache_hit_tokens,
                "dflash2_rounds": stats.dflash2_rounds,
                "dflash2_accepted": stats.dflash2_accepted,
                "dflash2_proposed": stats.dflash2_proposed,
            }
        });

        let mut message = Map::new();
        message.insert("role".to_owned(), json!("assistant"));
        message.insert(
            "content".to_owned(),
            if parsed.content.is_empty() && !tool_calls_json.is_empty() {
                Value::Null
            } else {
                json!(parsed.content)
            },
        );
        if !parsed.reasoning_content.is_empty() {
            message.insert("reasoning_content".to_owned(), json!(parsed.reasoning_content));
        }
        if !tool_calls_json.is_empty() {
            message.insert("tool_calls".to_owned(), Value::Array(tool_calls_json));
        }

        let mut payload = json!({
            "id": id,
            "object": "chat.completion",
            "model": state.model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        });
        if let Some(ref attr) = state.model_attribution {
            payload.as_object_mut().unwrap().insert("model_attribution".to_owned(), json!(attr));
        }
        return Ok(json_response_with_attr(
            StatusCode::OK,
            payload,
            state.model_attribution.as_deref(),
        ));
    }

    Ok(json_response(
        StatusCode::NOT_FOUND,
        json!({"error": {"message": format!("unsupported route {method} {path}")}}),
    ))
}

fn main() {
    let mut args = match parse_args(std::env::args()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if args.show_help {
        println!("{USAGE}");
        return;
    }

    let is_puli = is_puli_ternary_dir(&args.model_dir);
    if is_puli && args.vision_dir.is_none() {
        args.load_vision = false;
    }
    let model_attribution = if is_puli {
        if args.vision_dir.is_some() {
            Some("Based on Loyal Puli 1.5 by Loyal (https://loyal.ai) - modified with external 50L ViT-G/14 vision encoder".to_owned())
        } else {
            Some("Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)".to_owned())
        }
    } else {
        None
    };

    let cfg = match MuseGlimmerConfig::from_dir(&args.model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            std::process::exit(1);
        }
    };
    let dflash_cfg = if args.enable_dflash2 {
        match args.dflash2_dir.as_ref() {
            Some(dir) => match MuseDFlash2Config::from_dir(dir) {
                Ok(dc) => Some(dc),
                Err(e) => {
                    eprintln!("dflash2 config error: {e}");
                    std::process::exit(1);
                }
            },
            None => None,
        }
    } else {
        None
    };

    let fp = cfg.estimate_footprint(args.max_context, dflash_cfg.as_ref(), args.load_vision);
    if !args.execute {
        let plan = json!({
            "mode": "dry_run",
            "format": if is_puli { "glimmer-ternary-v1" } else { "nvfp4" },
            "model_attribution": model_attribution,
            "model_dir": args.model_dir,
            "vision_dir": args.vision_dir,
            "dflash2_dir": if args.enable_dflash2 { &args.dflash2_dir } else { &None },
            "served_model": args.model_name,
            "listen": args.listen.to_string(),
            "device": args.device,
            "max_context": args.max_context,
            "load_vision": args.load_vision,
            "use_cuda_graphs": args.use_cuda_graphs,
            "footprint_gib": {
                "target_text_nvfp4": fp.target_text_nvfp4_bytes as f64 / 1073741824.0,
                "target_embed_lm_head": fp.target_embed_lm_head_bytes as f64 / 1073741824.0,
                "target_vision": fp.target_vision_bytes as f64 / 1073741824.0,
                "dflash2_weights": fp.dflash2_weights_bytes as f64 / 1073741824.0,
                "target_kv_cache": fp.target_kv_cache_bytes as f64 / 1073741824.0,
                "dflash2_kv_cache": fp.dflash2_kv_cache_bytes as f64 / 1073741824.0,
                "scratch_runtime": fp.scratch_and_runtime_bytes as f64 / 1073741824.0,
                "total": fp.total_bytes as f64 / 1073741824.0,
            }
        });
        println!("{}", serde_json::to_string_pretty(&plan).unwrap());
        return;
    }

    if let Some(ref attr) = model_attribution {
        eprintln!("[ATTRIBUTION] {attr}");
    }

    let tokenizer = match MuseTokenizer::from_dir(&args.model_dir, &cfg.eos_token_ids) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer error: {e}");
            std::process::exit(1);
        }
    };

    let (tx, rx) = mpsc::sync_channel::<WorkerJob>(WORKER_QUEUE_CAP);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, f64, bool, bool), String>>();
    let worker_alive = Arc::new(AtomicBool::new(false));
    let worker_alive_bg = Arc::clone(&worker_alive);

    let eng_cfg = MuseEngineConfig {
        model_dir: args.model_dir.clone(),
        vision_dir: args.vision_dir.clone(),
        dflash2_dir: if args.enable_dflash2 {
            args.dflash2_dir.clone()
        } else {
            None
        },
        kernels_dir: args.kernels_dir.clone(),
        marlin_moe_dir: args.marlin_moe_dir.clone(),
        marlin_moe_fast_dir: args.marlin_moe_fast_dir.clone(),
        cublaslt: args.cublaslt.clone(),
        cublaslt_tuning: args.cublaslt_tuning.clone(),
        save_cublaslt_tuning: args.save_cublaslt_tuning.clone(),
        max_prefill_chunk: args.max_prefill_chunk,
        device: args.device,
        max_context: args.max_context,
        load_vision: args.load_vision,
        use_cuda_graphs: args.use_cuda_graphs,
    };

    std::thread::spawn(move || {
        struct AliveGuard(Arc<AtomicBool>);
        impl Drop for AliveGuard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let ctx = match Context::new(eng_cfg.device) {
            Ok(c) => c,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("CUDA Context::new({}): {e}", eng_cfg.device)));
                return;
            }
        };
        let mut engine = match MuseEngine::load(&ctx, eng_cfg) {
            Ok(e) => e,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("MuseEngine::load: {e}")));
                return;
            }
        };
        worker_alive_bg.store(true, Ordering::Release);
        let _alive_guard = AliveGuard(worker_alive_bg);
        let _ = ready_tx.send(Ok((
            engine.load_time_s,
            engine.measured_vram_gib,
            engine.has_dflash2(),
            engine.has_vision(),
        )));
        while let Ok(job) = rx.recv() {
            if let Some(stx) = job.stream_tx {
                let res = engine.generate_streaming(&job.req, Some(&job.cancel), |toks| {
                    stx.blocking_send(StreamEvent::Tokens(toks.to_vec())).is_ok()
                });
                let _ = stx.blocking_send(StreamEvent::Done(res));
            } else {
                let res = engine.generate_streaming(&job.req, Some(&job.cancel), |_| true);
                if let Some(reply) = job.reply {
                    let _ = reply.send(res);
                }
            }
        }
    });

    let (load_s, vram_gib, has_dflash2, has_vision) = match ready_rx.recv() {
        Ok(Ok(info)) => info,
        Ok(Err(e)) => {
            eprintln!("startup failed: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("worker thread exited during startup");
            std::process::exit(1);
        }
    };

    let state = Arc::new(AppState {
        model_name: args.model_name.clone(),
        model_attribution: model_attribution.clone(),
        max_context: args.max_context,
        tokenizer,
        vision_cfg: cfg.vision.clone(),
        has_dflash2,
        has_vision,
        worker_alive,
        tx,
        image_cache: Mutex::new(Vec::with_capacity(HOST_IMAGE_CACHE_MAX)),
    });

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async move {
        let listener = TcpListener::bind(args.listen)
            .await
            .unwrap_or_else(|e| panic!("bind {}: {e}", args.listen));
        eprintln!(
            "sm80-muse-glimmer-serve ready in {load_s:.2}s on GPU {} (max_ctx={}, dflash2={has_dflash2}, vision={has_vision}, cuda_graphs={}, measured_vram={vram_gib:.2} GiB, est_vram={:.2} GiB) listening on {}",
            args.device,
            args.max_context,
            args.use_cuda_graphs,
            fp.total_bytes as f64 / 1073741824.0,
            args.listen
        );
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                continue;
            };
            let _ = stream.set_nodelay(true);
            let io = TokioIo::new(stream);
            let st = Arc::clone(&state);
            tokio::spawn(async move {
                let svc = service_fn(move |req| handle_request(req, Arc::clone(&st)));
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });
}
