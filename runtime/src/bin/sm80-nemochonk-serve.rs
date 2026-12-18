//! Native OpenAI-compatible HTTP/SSE server for Mistral 5 NemoChonk Nano (95B-A7B, MXFP4)
//! on a single SM80 CMP 170HX (`64 GiB HBM2e`) with Marlin W8A16 dense projections,
//! direct linear MXFP4 MoE, Pixtral Vision, MTP `depth=3`, and Tekken v15 tokenizer.
//!
//! Default behavior is a DRY RUN that validates `params.json` and prints the exact
//! VRAM footprint plan without touching any GPU. Pass `--execute` to load weights and serve.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use sm80_runtime::cuda::Context;
use sm80_runtime::nemochonk::config::NemoChonkConfig;
use sm80_runtime::nemochonk::tekken::{TOK_THINK, TOK_THINK_END, format_python_json};
use sm80_runtime::nemochonk::vision::pixtral_target_dims;
use sm80_runtime::nemochonk::{
    ChatMessage, DensePrecision, GenerateRequest, GenerateStats, ImageInput, NemoChonkEngine,
    NemoChonkEngineConfig, ReasoningEffort, TekkenTokenizer, ToolCallSpec,
};

#[derive(Clone, Debug)]
struct CliArgs {
    listen: SocketAddr,
    model_name: String,
    model_dir: PathBuf,
    kernels_dir: PathBuf,
    marlin_dense_kernels_dir: Option<PathBuf>,
    cublaslt: Option<PathBuf>,
    device: i32,
    max_context: usize,
    precision: DensePrecision,
    lm_head_precision: DensePrecision,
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
            device: 1,
            max_context: 1_048_576,
            precision: DensePrecision::RowMajorW8a16,
            lm_head_precision: DensePrecision::Bf16,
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
            "--device" => {
                let v = it.next().ok_or("missing value for --device")?;
                args.device = v.parse().map_err(|e| format!("invalid --device: {e}"))?;
            }
            "--max-context" => {
                let v = it.next().ok_or("missing value for --max-context")?;
                args.max_context = v.parse().map_err(|e| format!("invalid --max-context: {e}"))?;
            }
            "--precision" => {
                let v = it.next().ok_or("missing value for --precision")?;
                args.precision = DensePrecision::parse(&v)?;
            }
            "--lm-head-precision" => {
                let v = it.next().ok_or("missing value for --lm-head-precision")?;
                args.lm_head_precision = DensePrecision::parse(&v)?;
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

fn json_response(status: StatusCode, body: Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .unwrap()
}

type WorkerReply = Result<(Vec<i32>, GenerateStats), String>;

struct WorkerJob {
    req: GenerateRequest,
    reply: tokio::sync::oneshot::Sender<WorkerReply>,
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
    // Fallback for PNG/JPEG/WebP via python3 PIL -> P6 PPM
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("python3")
        .args([
            "-c",
            "import sys, io; from PIL import Image; im=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB'); w,h=im.size; sys.stdout.buffer.write(f'P6\\n{w} {h}\\n255\\n'.encode()+im.tobytes())",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn python3 PIL decoder for non-PPM image: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(bytes)
            .map_err(|e| format!("write image bytes to decoder: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait image decoder: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "image decode failed (use P6 PPM or install Pillow): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    decode_ppm_p6(&out.stdout)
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
        let raw = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        return decode_image_bytes(&raw);
    }
    Err("unsupported image_url scheme (expected data:<mime>;base64,... or file://...)".to_owned())
}

struct ServerState {
    model_name: String,
    device: i32,
    precision: String,
    max_context: usize,
    load_time_s: f64,
    measured_vram_bytes: usize,
    vision_patch_size: usize,
    vision_merge_size: usize,
    vision_max_image_size: usize,
    tokenizer: TekkenTokenizer,
    default_thinking_answer_reserve: Option<usize>,
    worker_tx: mpsc::Sender<WorkerJob>,
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<ServerState>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if method == Method::GET && path == "/health" {
        return Ok(json_response(
            StatusCode::OK,
            json!({
                "status": "ok",
                "model": state.model_name,
                "device": state.device,
                "precision": state.precision,
                "max_context": state.max_context,
                "load_time_s": state.load_time_s,
                "measured_vram_gib": state.measured_vram_bytes as f64 / 1073741824.0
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
        let body_bytes = match req.into_body().collect().await {
            Ok(b) => b.to_bytes(),
            Err(e) => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("read body: {e}")}),
                ));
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
        let gen_req = GenerateRequest {
            prompt_ids,
            images,
            max_tokens,
            temperature: chat_req.temperature,
            top_p: chat_req.top_p,
            min_p: chat_req.min_p,
            seed: chat_req.seed.unwrap_or(0),
            thinking_budget: chat_req.thinking_budget,
            thinking_answer_reserve: chat_req
                .thinking_answer_reserve
                .or(state.default_thinking_answer_reserve),
            use_mtp: chat_req.use_mtp.unwrap_or(true),
            mtp_steps: chat_req.mtp_steps,
            use_cuda_graphs: chat_req.use_cuda_graphs.unwrap_or(true),
        };
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        if state
            .worker_tx
            .send(WorkerJob {
                req: gen_req,
                reply: reply_tx,
            })
            .is_err()
        {
            return Ok(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": "engine worker unavailable"}),
            ));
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
                    "completion_tokens_details": {
                        "reasoning_tokens": reasoning_tokens
                    }
                });
                if chat_req.stream {
                    let sse = build_sse_response(
                        &state.model_name,
                        &reasoning,
                        &content,
                        &tool_calls,
                        finish_reason,
                        &usage,
                    );
                    return Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Full::new(Bytes::from(sse)))
                        .unwrap());
                }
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
                                "id": format!("call{:05}", idx + 1),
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
                            "prefill_ms": stats.prefill_ms,
                            "decode_ms": stats.decode_ms,
                            "decode_tok_s": stats.decode_tok_s,
                            "mtp_accepted": stats.mtp_accepted,
                            "mtp_proposed": stats.mtp_proposed
                        }
                    }),
                ));
            }
            Err(err) => {
                return Ok(json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": err}),
                ));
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
            "device": args.device,
            "precision": args.precision.as_str(),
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
                "fits_64gib_cmp170hx": footprint.fits_64gib_cmp170hx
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

    let ecfg = NemoChonkEngineConfig {
        model_dir: args.model_dir,
        kernels_dir: args.kernels_dir,
        marlin_dense_kernels_dir: args.marlin_dense_kernels_dir,
        cublaslt: args.cublaslt,
        device: args.device,
        max_context: args.max_context,
        precision: args.precision,
        lm_head_precision: args.lm_head_precision,
        load_vision: args.load_vision,
        load_mtp: args.load_mtp,
        mtp_draft_steps: args.mtp_draft_steps,
        verify_sha256: args.verify_sha256,
    };

    // Pin the CUDA Context + NemoChonkEngine onto a single dedicated OS thread.
    let (worker_tx, worker_rx) = mpsc::channel::<WorkerJob>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, usize, usize), String>>();
    let listen_str = args.listen.to_string();
    let dev_id = args.device;
    let prec_str = args.precision.as_str();
    let max_ctx = args.max_context;
    let (vision_patch_size, vision_merge_size, vision_max_image_size) = cfg
        .vision_encoder
        .as_ref()
        .map(|v| (v.patch_size, v.spatial_merge_size, v.max_image_size))
        .unwrap_or((14, 2, 1540));
    std::thread::Builder::new()
        .name("nemochonk-gpu-worker".to_owned())
        .spawn(move || {
            let ctx = match Context::new(ecfg.device) {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("cuda context error: {e}")));
                    return;
                }
            };
            let mut engine = match NemoChonkEngine::load(&ctx, &ecfg) {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("engine load error: {e}")));
                    return;
                }
            };
            let _ = ready_tx.send(Ok((
                engine.load_time_s,
                engine.footprint.total_vram_bytes,
                engine.measured_vram_bytes,
            )));
            while let Ok(job) = worker_rx.recv() {
                let res = engine.generate(&job.req, |_| {});
                let _ = job.reply.send(res);
            }
        })
        .expect("spawn nemochonk gpu worker");

    let (load_time_s, est_vram_bytes, measured_vram_bytes) = match ready_rx.recv() {
        Ok(Ok(info)) => info,
        Ok(Err(e)) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("engine worker exited during startup");
            std::process::exit(1);
        }
    };
    eprintln!(
        "sm80-nemochonk-serve ready in {:.2}s on GPU {} (precision={}, max_ctx={}, measured_vram={:.2} GiB, est_vram={:.2} GiB) listening on {}",
        load_time_s,
        dev_id,
        prec_str,
        max_ctx,
        measured_vram_bytes as f64 / 1073741824.0,
        est_vram_bytes as f64 / 1073741824.0,
        listen_str,
    );

    let state = Arc::new(ServerState {
        model_name: args.model_name,
        device: dev_id,
        precision: prec_str.to_owned(),
        max_context: max_ctx,
        load_time_s,
        measured_vram_bytes,
        vision_patch_size,
        vision_merge_size,
        vision_max_image_size,
        tokenizer,
        default_thinking_answer_reserve: args.default_thinking_answer_reserve,
        worker_tx,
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
}
