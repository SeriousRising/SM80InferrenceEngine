//! Native OpenAI-compatible HTTP/SSE server for `unsloth/Qwen3.8-27B-NVFP4`
//! (+ optional `z-lab/Qwen3.8-27B-DFlash2` W4G32 speculative drafter) on a single SM80 GPU.
//!
//! Default behavior is a DRY RUN that validates `config.json` (and optional DFlash2 `config.json`)
//! and prints the exact VRAM footprint plan without touching any GPU. Pass `--execute` to load
//! weights and serve.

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
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;

use sm80_runtime::cuda::Context;
use sm80_runtime::qwen38_27b::{
    DFlash2Config, GenerateRequest, GenerateStats, Qwen38Config, Qwen38Engine, Qwen38EngineConfig,
    Qwen38Tokenizer, resolve_thinking_mode,
};
use sm80_runtime::serve::tool_calls::ToolCall;

const USAGE: &str = "\
Usage: sm80-qwen38-27b-serve [OPTIONS]

Native single-card SM80 OpenAI HTTP/SSE server for unsloth/Qwen3.8-27B-NVFP4
(+ optional z-lab/Qwen3.8-27B-DFlash2 speculative drafter).
Default behavior is a DRY RUN (no GPU access). Pass --execute to load and serve.

Options:
  --execute                        Load weights onto GPU and start HTTP server (default: dry run)
  --model-dir DIR                  Target checkpoint directory (config.json + safetensors + tokenizer)
  --dflash2-dir DIR                Optional DFlash2 drafter directory (quantized to Marlin W4G128 or W4G32 on load)
  --kernels DIR                    Directory containing qwen38_gemm_fp8_nvfp4.cubin and qwen38_gdn_attn.cubin
  --marlin-dense-dir DIR           Optional SM80 Marlin Dense pack (W8A16 dense projections + W4G128 DFlash2)
  --marlin-moe-dir DIR             Optional SM80 Marlin MoE pack (NVFP4 repack kernels; pair with --marlin-moe-fast-dir)
  --marlin-moe-fast-dir DIR        Optional SM80 Marlin MoE Fast pack (100% lossless NVFP4 56L MLP)
  --cublaslt PATH                  Optional explicit path to libcublasLt.so
  --device N                       CUDA device ordinal (default: 0)
  --max-context N                  Maximum KV cache context length in tokens (default: 65536)
  --listen ADDR                    HTTP bind address (default: 127.0.0.1:18427)
  --model NAME                     Served OpenAI model ID (default: qwen3.8-27b-nvfp4)
  --thinking-answer-reserve N      Default minimum answer tokens reserved before forcing </think>
  --no-dflash2                     Disable DFlash2 drafter even if --dflash2-dir is set
  --no-cuda-graph                  Disable static CUDA Graph capture for decode/verify/draft
  -h, --help                       Print this help message and exit";

#[derive(Clone, Debug)]
struct CliArgs {
    listen: SocketAddr,
    model_name: String,
    model_dir: PathBuf,
    dflash2_dir: Option<PathBuf>,
    kernels_dir: PathBuf,
    marlin_dense_dir: Option<PathBuf>,
    marlin_moe_dir: Option<PathBuf>,
    marlin_moe_fast_dir: Option<PathBuf>,
    cublaslt: Option<PathBuf>,
    device: i32,
    max_context: usize,
    default_thinking_answer_reserve: Option<usize>,
    enable_dflash2: bool,
    use_cuda_graphs: bool,
    execute: bool,
    show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:18427".parse().unwrap(),
            model_name: "qwen3.8-27b-nvfp4".to_owned(),
            model_dir: PathBuf::from(".local/models/Qwen3.8-27B-NVFP4"),
            dflash2_dir: None,
            kernels_dir: PathBuf::from(".local/qwen38-27b-kernels"),
            marlin_dense_dir: None,
            marlin_moe_dir: None,
            marlin_moe_fast_dir: None,
            cublaslt: None,
            device: 0,
            max_context: 65_536,
            default_thinking_answer_reserve: None,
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
                args.listen = v
                    .parse()
                    .map_err(|e| format!("invalid --listen `{v}`: {e}"))?;
            }
            "--model" => args.model_name = it.next().ok_or("missing value for --model")?,
            "--model-dir" => {
                args.model_dir = PathBuf::from(it.next().ok_or("missing value for --model-dir")?);
            }
            "--dflash2-dir" => {
                args.dflash2_dir =
                    Some(PathBuf::from(it.next().ok_or("missing value for --dflash2-dir")?));
            }
            "--kernels" => {
                args.kernels_dir = PathBuf::from(it.next().ok_or("missing value for --kernels")?);
            }
            "--marlin-dense-dir" => {
                args.marlin_dense_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --marlin-dense-dir")?,
                ));
            }
            "--marlin-moe-dir" => {
                args.marlin_moe_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --marlin-moe-dir")?,
                ));
            }
            "--marlin-moe-fast-dir" => {
                args.marlin_moe_fast_dir = Some(PathBuf::from(
                    it.next().ok_or("missing value for --marlin-moe-fast-dir")?,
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
                if args.max_context == 0 {
                    return Err("--max-context must be >= 1".to_owned());
                }
            }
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
            "--no-dflash2" => args.enable_dflash2 = false,
            "--no-cuda-graph" => args.use_cuda_graphs = false,
            "--execute" => args.execute = true,
            "--help" | "-h" => {
                args.show_help = true;
                return Ok(args);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    if args.marlin_moe_dir.is_some() != args.marlin_moe_fast_dir.is_some() {
        return Err("--marlin-moe-dir and --marlin-moe-fast-dir must be provided together".to_owned());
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
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    thinking_answer_reserve: Option<usize>,
    #[serde(default)]
    use_dflash2: Option<bool>,
    #[serde(default)]
    use_cuda_graphs: Option<bool>,
    #[serde(default)]
    stream: bool,
}

fn default_max_tokens() -> usize {
    2048
}
fn default_temperature() -> f32 {
    0.0
}
fn default_top_p() -> f32 {
    0.95
}
fn default_min_p() -> f32 {
    0.0
}

fn build_sse_response(
    model_name: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCall],
    finish_reason: &str,
    usage: &Value,
    timings: &Value,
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
                    "id": format!("call_{:05}", idx + 1),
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
        "usage": usage,
        "timings": timings
    });
    sse.push_str(&format!("data: {final_chunk}\n\ndata: [DONE]\n\n"));
    sse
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

struct EngineReadyInfo {
    load_time_s: f64,
    est_vram_bytes: usize,
    measured_vram_bytes: usize,
    dflash2_enabled: bool,
    marlin_dense_enabled: bool,
    marlin_nvfp4_enabled: bool,
    marlin_nvfp4_dual_scale: bool,
    marlin_nvfp4_fused_swiglu: bool,
    dflash2_marlin_u4_enabled: bool,
}

struct ServerState {
    model_name: String,
    device: i32,
    max_context: usize,
    dflash2_enabled: bool,
    cuda_graphs_enabled: bool,
    marlin_dense_enabled: bool,
    marlin_nvfp4_enabled: bool,
    marlin_nvfp4_dual_scale: bool,
    marlin_nvfp4_fused_swiglu: bool,
    dflash2_marlin_u4_enabled: bool,
    load_time_s: f64,
    measured_vram_bytes: usize,
    tokenizer: Qwen38Tokenizer,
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
                "max_context": state.max_context,
                "dflash2_enabled": state.dflash2_enabled,
                "cuda_graphs_enabled": state.cuda_graphs_enabled,
                "marlin_dense_enabled": state.marlin_dense_enabled,
                "marlin_nvfp4_enabled": state.marlin_nvfp4_enabled,
                "marlin_nvfp4_dual_scale": state.marlin_nvfp4_dual_scale,
                "marlin_nvfp4_fused_swiglu": state.marlin_nvfp4_fused_swiglu,
                "dflash2_marlin_u4_enabled": state.dflash2_marlin_u4_enabled,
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
                    "owned_by": "sm80-qwen38-27b-serve"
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
        let (enable_thinking, effort) = match resolve_thinking_mode(
            chat_req.chat_template_kwargs.as_ref(),
            chat_req.reasoning_effort.as_deref(),
        ) {
            Ok(v) => v,
            Err(err) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": err}))),
        };

        let mut extra_kwargs = chat_req.chat_template_kwargs.clone().unwrap_or_default();
        if let Some(eff) = effort {
            extra_kwargs
                .entry("reasoning_effort".to_owned())
                .or_insert(Value::String(eff));
        }

        let tools = chat_req.tools.unwrap_or_default();
        let (prompt_ids, prompt_opens_think) = match state.tokenizer.encode_chat(
            &chat_req.messages,
            &tools,
            enable_thinking,
            Some(&extra_kwargs),
        ) {
            Ok(v) => v,
            Err(err) => return Ok(json_response(StatusCode::BAD_REQUEST, json!({"error": err}))),
        };

        let max_tokens = chat_req
            .max_completion_tokens
            .unwrap_or(chat_req.max_tokens)
            .max(1);

        let gen_req = GenerateRequest {
            prompt_ids,
            eos_ids: state.tokenizer.eos_ids.clone(),
            think_open_id: state.tokenizer.think_open_id,
            think_close_id: state.tokenizer.think_close_id,
            prompt_opens_think,
            max_tokens,
            temperature: chat_req.temperature,
            top_p: chat_req.top_p,
            min_p: chat_req.min_p,
            seed: chat_req.seed.unwrap_or(0),
            thinking_budget: chat_req.thinking_budget,
            thinking_answer_reserve: chat_req
                .thinking_answer_reserve
                .or(state.default_thinking_answer_reserve),
            use_dflash2: chat_req.use_dflash2.unwrap_or(state.dflash2_enabled),
            use_cuda_graphs: chat_req.use_cuda_graphs.unwrap_or(state.cuda_graphs_enabled),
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
                let parsed = match state.tokenizer.parse_assistant_output(
                    &ids,
                    prompt_opens_think,
                    &tools,
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        return Ok(json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": err}),
                        ));
                    }
                };
                let finish_reason = if !parsed.tool_calls.is_empty() && stats.finish_reason != "length" {
                    "tool_calls"
                } else {
                    stats.finish_reason.as_str()
                };
                let usage = json!({
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "completion_tokens_details": {
                        "reasoning_tokens": parsed.reasoning_tokens
                    }
                });
                let timings = json!({
                    "prefill_ms": stats.prefill_ms,
                    "decode_ms": stats.decode_ms,
                    "decode_tok_s": stats.decode_tok_s,
                    "dflash2_accepted": stats.dflash2_accepted,
                    "dflash2_proposed": stats.dflash2_proposed
                });

                if chat_req.stream {
                    let sse = build_sse_response(
                        &state.model_name,
                        &parsed.reasoning_content,
                        &parsed.content,
                        &parsed.tool_calls,
                        finish_reason,
                        &usage,
                        &timings,
                    );
                    return Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Full::new(Bytes::from(sse)))
                        .unwrap());
                }

                let mut msg_obj = json!({
                    "role": "assistant",
                    "reasoning_content": parsed.reasoning_content,
                    "content": parsed.content
                });
                if !parsed.tool_calls.is_empty() {
                    let tc_json: Vec<Value> = parsed
                        .tool_calls
                        .iter()
                        .enumerate()
                        .map(|(idx, tc)| {
                            json!({
                                "id": format!("call_{:05}", idx + 1),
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
                        "timings": timings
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
            eprintln!("error: {msg}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    if args.show_help {
        println!("{USAGE}");
        return;
    }

    let cfg = match Qwen38Config::from_dir(&args.model_dir) {
        Ok(c) => c,
        Err(e) => {
            if !args.execute && !args.model_dir.exists() {
                // Allow dry-run footprint planning even before weights are downloaded locally
                eprintln!("note: {} not found locally; using canonical Qwen3.8-27B-NVFP4 config for dry-run estimate", args.model_dir.display());
                Qwen38Config::canonical_27b()
            } else {
                eprintln!("config error: {e}");
                std::process::exit(1);
            }
        }
    };

    let effective_dflash2_dir = if args.enable_dflash2 {
        args.dflash2_dir.clone()
    } else {
        None
    };
    let dflash2_cfg = match &effective_dflash2_dir {
        Some(dir) => match DFlash2Config::from_dir(dir) {
            Ok(df) => {
                if let Err(e) = df.validate_against(&cfg) {
                    eprintln!("dflash2 config error: {e}");
                    std::process::exit(1);
                }
                Some(df)
            }
            Err(e) => {
                if !args.execute && !dir.exists() {
                    eprintln!("note: {} not found locally; using canonical Qwen3.8-27B-DFlash2 config for dry-run estimate", dir.display());
                    Some(DFlash2Config::canonical_qwen38_27b())
                } else {
                    eprintln!("dflash2 config error: {e}");
                    std::process::exit(1);
                }
            }
        },
        None => None,
    };

    let footprint = cfg.estimate_footprint(args.max_context, dflash2_cfg.as_ref());

    if !args.execute {
        let gib = 1073741824.0;
        let summary = json!({
            "dry_run": true,
            "model": args.model_name,
            "model_dir": args.model_dir,
            "dflash2_dir": effective_dflash2_dir,
            "kernels_dir": args.kernels_dir,
            "marlin_dense_dir": args.marlin_dense_dir,
            "marlin_moe_dir": args.marlin_moe_dir,
            "marlin_moe_fast_dir": args.marlin_moe_fast_dir,
            "listen": args.listen.to_string(),
            "device": args.device,
            "max_context": args.max_context,
            "cuda_graphs": args.use_cuda_graphs,
            "thinking_answer_reserve": args.default_thinking_answer_reserve,
            "architecture": {
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "linear_attention_layers": cfg.num_linear_layers(),
                "full_attention_layers": cfg.num_full_attn_layers(),
                "intermediate_size": cfg.intermediate_size,
                "vocab_size": cfg.vocab_size
            },
            "footprint_gib": {
                "embed_tokens": footprint.embed_bytes as f64 / gib,
                "lm_head_fp8": footprint.lm_head_bytes as f64 / gib,
                "gdn_weights": footprint.gdn_weight_bytes as f64 / gib,
                "gqa_weights": footprint.gqa_weight_bytes as f64 / gib,
                "mlp_nvfp4": footprint.mlp_nvfp4_bytes as f64 / gib,
                "gdn_state": footprint.gdn_state_bytes as f64 / gib,
                "kv_cache": footprint.kv_cache_bytes as f64 / gib,
                "dflash2_w4g32": footprint.dflash2_weight_bytes as f64 / gib,
                "runtime_scratch": footprint.runtime_scratch_bytes as f64 / gib,
                "total_vram": footprint.total_vram_bytes as f64 / gib,
                "fits_24gib": footprint.fits_24gib,
                "fits_32gib": footprint.fits_32gib,
                "fits_64gib_cmp170hx": footprint.fits_64gib_cmp170hx,
                "fits_80gib_a100": footprint.fits_80gib_a100
            }
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        return;
    }

    let tokenizer = match Qwen38Tokenizer::from_dir(&args.model_dir, &cfg.eos_token_ids) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer error: {e}");
            std::process::exit(1);
        }
    };

    let ecfg = Qwen38EngineConfig {
        model_dir: args.model_dir,
        dflash2_dir: effective_dflash2_dir,
        kernels_dir: args.kernels_dir,
        marlin_dense_dir: args.marlin_dense_dir,
        marlin_moe_dir: args.marlin_moe_dir,
        marlin_moe_fast_dir: args.marlin_moe_fast_dir,
        cublaslt: args.cublaslt,
        device: args.device,
        max_context: args.max_context,
        use_cuda_graphs: args.use_cuda_graphs,
    };

    let (worker_tx, worker_rx) = mpsc::channel::<WorkerJob>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<EngineReadyInfo, String>>();
    let listen_str = args.listen.to_string();
    let dev_id = args.device;
    let max_ctx = args.max_context;
    let cuda_graphs_enabled = args.use_cuda_graphs;

    std::thread::Builder::new()
        .name("qwen38-27b-gpu-worker".to_owned())
        .spawn(move || {
            let ctx = match Context::new(ecfg.device) {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("cuda context error: {e}")));
                    return;
                }
            };
            let mut engine = match Qwen38Engine::load(&ctx, &ecfg) {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("engine load error: {e}")));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(EngineReadyInfo {
                load_time_s: engine.load_time_s,
                est_vram_bytes: engine.footprint.total_vram_bytes,
                measured_vram_bytes: engine.measured_vram_bytes,
                dflash2_enabled: engine.has_dflash2(),
                marlin_dense_enabled: engine.has_marlin_dense(),
                marlin_nvfp4_enabled: engine.has_marlin_nvfp4(),
                marlin_nvfp4_dual_scale: engine.has_marlin_nvfp4_dual_scale(),
                marlin_nvfp4_fused_swiglu: engine.has_marlin_nvfp4_fused_swiglu(),
                dflash2_marlin_u4_enabled: engine.has_dflash2_marlin_u4(),
            }));
            while let Ok(job) = worker_rx.recv() {
                let res = engine.generate(&job.req, |_| {});
                let _ = job.reply.send(res);
            }
        })
        .expect("spawn qwen38-27b gpu worker");

    let ready = match ready_rx.recv() {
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
        "sm80-qwen38-27b-serve ready in {:.2}s on GPU {} (max_ctx={}, dflash2={}, dflash2_marlin_u4={}, marlin_dense={}, marlin_nvfp4={}, dual_scale={}, fused_swiglu={}, cuda_graphs={}, measured_vram={:.2} GiB, est_vram={:.2} GiB) listening on {}",
        ready.load_time_s,
        dev_id,
        max_ctx,
        ready.dflash2_enabled,
        ready.dflash2_marlin_u4_enabled,
        ready.marlin_dense_enabled,
        ready.marlin_nvfp4_enabled,
        ready.marlin_nvfp4_dual_scale,
        ready.marlin_nvfp4_fused_swiglu,
        cuda_graphs_enabled,
        ready.measured_vram_bytes as f64 / 1073741824.0,
        ready.est_vram_bytes as f64 / 1073741824.0,
        listen_str,
    );

    let state = Arc::new(ServerState {
        model_name: args.model_name,
        device: dev_id,
        max_context: max_ctx,
        dflash2_enabled: ready.dflash2_enabled,
        cuda_graphs_enabled,
        marlin_dense_enabled: ready.marlin_dense_enabled,
        marlin_nvfp4_enabled: ready.marlin_nvfp4_enabled,
        marlin_nvfp4_dual_scale: ready.marlin_nvfp4_dual_scale,
        marlin_nvfp4_fused_swiglu: ready.marlin_nvfp4_fused_swiglu,
        dflash2_marlin_u4_enabled: ready.dflash2_marlin_u4_enabled,
        load_time_s: ready.load_time_s,
        measured_vram_bytes: ready.measured_vram_bytes,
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
    fn default_cli_is_dry_run_with_cuda_graphs_enabled() {
        let a = parse_args(["sm80-qwen38-27b-serve".to_owned()]).unwrap();
        assert!(!a.execute);
        assert!(a.enable_dflash2);
        assert!(a.use_cuda_graphs);
        assert!(a.marlin_dense_dir.is_none());
        assert!(a.marlin_moe_dir.is_none());
        assert!(a.marlin_moe_fast_dir.is_none());
        assert_eq!(a.max_context, 65_536);
        assert_eq!(a.model_name, "qwen3.8-27b-nvfp4");
    }

    #[test]
    fn cli_parses_all_flags_cleanly() {
        let a = parse_args(
            [
                "sm80-qwen38-27b-serve",
                "--execute",
                "--model-dir",
                "/models/q38",
                "--dflash2-dir",
                "/models/df2",
                "--kernels",
                "/kernels",
                "--marlin-dense-dir",
                "/kernels/marlin_dense_v17",
                "--marlin-moe-dir",
                "/kernels/marlin_moe_v2",
                "--marlin-moe-fast-dir",
                "/kernels/marlin_moe_fast_v17",
                "--cublaslt",
                "/usr/lib/libcublasLt.so",
                "--device",
                "1",
                "--max-context",
                "131072",
                "--listen",
                "0.0.0.0:18499",
                "--model",
                "custom-q38",
                "--thinking-answer-reserve",
                "128",
                "--no-dflash2",
                "--no-cuda-graph",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert!(a.execute);
        assert_eq!(a.model_dir, PathBuf::from("/models/q38"));
        assert_eq!(a.dflash2_dir, Some(PathBuf::from("/models/df2")));
        assert_eq!(a.kernels_dir, PathBuf::from("/kernels"));
        assert_eq!(
            a.marlin_dense_dir,
            Some(PathBuf::from("/kernels/marlin_dense_v17"))
        );
        assert_eq!(
            a.marlin_moe_dir,
            Some(PathBuf::from("/kernels/marlin_moe_v2"))
        );
        assert_eq!(
            a.marlin_moe_fast_dir,
            Some(PathBuf::from("/kernels/marlin_moe_fast_v17"))
        );
        assert_eq!(a.cublaslt, Some(PathBuf::from("/usr/lib/libcublasLt.so")));
        assert_eq!(a.device, 1);
        assert_eq!(a.max_context, 131_072);
        assert_eq!(a.listen, "0.0.0.0:18499".parse().unwrap());
        assert_eq!(a.model_name, "custom-q38");
        assert_eq!(a.default_thinking_answer_reserve, Some(128));
        assert!(!a.enable_dflash2);
        assert!(!a.use_cuda_graphs);
    }

    #[test]
    fn cli_rejects_half_configured_marlin_moe_flags() {
        let err1 = parse_args(
            ["sm80-qwen38-27b-serve", "--marlin-moe-dir", "/kernels/moe"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap_err();
        assert!(err1.contains("--marlin-moe-dir"));
        let err2 = parse_args(
            [
                "sm80-qwen38-27b-serve",
                "--marlin-moe-fast-dir",
                "/kernels/moe_fast",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();
        assert!(err2.contains("--marlin-moe-fast-dir"));
    }

    #[test]
    fn openai_request_and_sse_include_reasoning_tools_usage_and_timings() {
        let req_json = json!({
            "model": "qwen3.8-27b-nvfp4",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "reasoning_effort": "high",
            "thinking_budget": 512,
            "thinking_answer_reserve": 64,
            "stream": true
        });
        let parsed: OpenAiChatRequest = serde_json::from_value(req_json).unwrap();
        assert_eq!(parsed.thinking_budget, Some(512));
        assert_eq!(parsed.thinking_answer_reserve, Some(64));
        assert!(parsed.stream);

        let tcs = vec![ToolCall {
            name: "bash".to_owned(),
            arguments: "{\"cmd\":\"pwd\"}".to_owned(),
        }];
        let usage = json!({
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
            "completion_tokens_details": {"reasoning_tokens": 12}
        });
        let timings = json!({
            "prefill_ms": 10.5,
            "decode_ms": 40.0,
            "decode_tok_s": 475.0,
            "dflash2_accepted": 14,
            "dflash2_proposed": 21
        });
        let sse = build_sse_response(
            "qwen3.8-27b-nvfp4",
            "plan",
            "done",
            &tcs,
            "tool_calls",
            &usage,
            &timings,
        );
        assert!(sse.contains("\"reasoning_content\":\"plan\""));
        assert!(sse.contains("\"content\":\"done\""));
        assert!(sse.contains("\"tool_calls\""));
        assert!(sse.contains("\"dflash2_accepted\":14"));
        assert!(sse.ends_with("data: [DONE]\n\n"));
    }
}
