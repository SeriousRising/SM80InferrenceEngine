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
use sm80_runtime::nemochonk::tekken::{TOK_THINK, TOK_THINK_END};
use sm80_runtime::nemochonk::{
    ChatMessage, DensePrecision, GenerateRequest, GenerateStats, ImageInput, NemoChonkEngine,
    NemoChonkEngineConfig, ReasoningEffort, TekkenTokenizer,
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
            precision: DensePrecision::MarlinW8a16,
            load_vision: true,
            load_mtp: true,
            mtp_draft_steps: 3,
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
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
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

fn split_think_and_content(tok: &TekkenTokenizer, ids: &[i32]) -> (String, String) {
    let mut reasoning_ids = Vec::new();
    let mut content_ids = Vec::new();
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
            reasoning_ids.push(id);
        } else {
            content_ids.push(id);
        }
    }
    (tok.decode(&reasoning_ids, true), tok.decode(&content_ids, true))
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

struct ServerState {
    model_name: String,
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
        return Ok(json_response(StatusCode::OK, json!({"status": "ok"})));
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
        let images: Vec<ImageInput> = Vec::new();
        for m in &chat_req.messages {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_owned();
            let content = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => {
                    let mut text = String::new();
                    for p in parts {
                        if p.get("type").and_then(|v| v.as_str()) == Some("text")
                            && let Some(t) = p.get("text").and_then(|v| v.as_str())
                        {
                            text.push_str(t);
                        }
                    }
                    text
                }
                _ => String::new(),
            };
            messages.push(ChatMessage {
                role,
                content,
                image_grids: Vec::new(),
            });
        }
        let prompt_ids = state.tokenizer.format_chat(&messages, effort);
        let gen_req = GenerateRequest {
            prompt_ids,
            images,
            max_tokens: chat_req.max_tokens.max(1),
            temperature: chat_req.temperature,
            top_p: chat_req.top_p,
            min_p: chat_req.min_p,
            seed: chat_req.seed.unwrap_or(0),
            thinking_budget: chat_req.thinking_budget,
            thinking_answer_reserve: chat_req
                .thinking_answer_reserve
                .or(state.default_thinking_answer_reserve),
            use_mtp: true,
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
                let (reasoning, content) = split_think_and_content(&state.tokenizer, &ids);
                if chat_req.stream {
                    let mut sse = String::new();
                    if !reasoning.is_empty() {
                        let chunk = json!({
                            "object": "chat.completion.chunk",
                            "model": state.model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": Value::Null}]
                        });
                        sse.push_str(&format!("data: {chunk}\n\n"));
                    }
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": stats.finish_reason}]
                    });
                    sse.push_str(&format!("data: {chunk}\n\ndata: [DONE]\n\n"));
                    return Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Full::new(Bytes::from(sse)))
                        .unwrap());
                }
                return Ok(json_response(
                    StatusCode::OK,
                    json!({
                        "object": "chat.completion",
                        "model": state.model_name,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": reasoning,
                                "content": content
                            },
                            "finish_reason": stats.finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.generated_tokens,
                            "total_tokens": stats.prompt_tokens + stats.generated_tokens
                        },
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
    let w8a16 = args.precision == DensePrecision::MarlinW8a16;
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
        load_vision: args.load_vision,
        load_mtp: args.load_mtp,
        mtp_draft_steps: args.mtp_draft_steps,
        verify_sha256: args.verify_sha256,
    };

    // Pin the CUDA Context + NemoChonkEngine onto a single dedicated OS thread.
    let (worker_tx, worker_rx) = mpsc::channel::<WorkerJob>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, usize), String>>();
    let listen_str = args.listen.to_string();
    let dev_id = args.device;
    let prec_str = args.precision.as_str();
    let max_ctx = args.max_context;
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
            let _ = ready_tx.send(Ok((engine.load_time_s, engine.footprint.total_vram_bytes)));
            while let Ok(job) = worker_rx.recv() {
                let res = engine.generate(&job.req, |_| {});
                let _ = job.reply.send(res);
            }
        })
        .expect("spawn nemochonk gpu worker");

    let (load_time_s, est_vram_bytes) = match ready_rx.recv() {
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
        "sm80-nemochonk-serve ready in {:.2}s on GPU {} (precision={}, max_ctx={}, est_vram={:.2} GiB) listening on {}",
        load_time_s,
        dev_id,
        prec_str,
        max_ctx,
        est_vram_bytes as f64 / 1073741824.0,
        listen_str,
    );

    let state = Arc::new(ServerState {
        model_name: args.model_name,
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
        assert_eq!(a.precision, DensePrecision::MarlinW8a16);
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
}
