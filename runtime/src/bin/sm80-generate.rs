use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde_json::{Value, json};
use sm80_runtime::cuda::Context;
use sm80_runtime::execution_package::ExecutionPackage;
use sm80_runtime::executor::generate::{
    PpPayloadMode, PpPeerRequest, TwoRankGenerator, TwoRankStep,
};
use sm80_runtime::executor::mtp::{MAX_DRAFTS, MtpDrafter, draft_next_round_with_hook};
use sm80_runtime::executor::{
    DraftHead, DraftVocab, ExecutorOptions, GemmBackend, GemmFamily, HcKernels,
    Int8ProjectionFamily, Layer0Executor, MAX_TOKENS, MoeBackend, StepTiming, W8A16_LM_HEAD_BYTES,
    W8a16Backend, open_host_tensors,
};

struct Arguments {
    rank0_package: PathBuf,
    rank1_package: PathBuf,
    mtp_package: Option<PathBuf>,
    mtp: usize,
    draft_vocab_file: Option<PathBuf>,
    draft_vocab_size: Option<usize>,
    record_margins: bool,
    pp_peer: PpPeerRequest,
    phase_timing: bool,
    kernels: PathBuf,
    device0: i32,
    device1: i32,
    prompt: Option<String>,
    prompt_ids: Option<Vec<i64>>,
    max_tokens: usize,
    eos_id: Option<i64>,
    output: PathBuf,
    python: PathBuf,
    tokenizer_helper: PathBuf,
    tokenizer_command: Option<PathBuf>,
    options: ExecutorOptions,
}

fn parse_ids(text: &str) -> Result<Vec<i64>, String> {
    let ids = text
        .replace(',', " ")
        .split_whitespace()
        .map(|value| {
            value
                .parse::<i64>()
                .map_err(|_| "--prompt-ids must contain only integers".to_owned())
                .and_then(|id| {
                    (id >= 0)
                        .then_some(id)
                        .ok_or_else(|| "token ids must be nonnegative".to_owned())
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("--prompt-ids must not be empty".to_owned());
    }
    Ok(ids)
}

/// Reads a `--draft-vocab` file: a JSON list of token ids, most
/// frequent first (`tools/draft_vocab.py`). `size` keeps the first
/// `size` ids (the most frequent ones); asking for more ids than the
/// file holds is an error, never a silent clamp.
fn load_draft_vocab(path: &Path, size: Option<usize>) -> Result<DraftVocab, Box<dyn Error>> {
    let value: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let entries = value
        .as_array()
        .ok_or("--draft-vocab file must be a JSON list of token ids")?;
    if let Some(size) = size
        && size > entries.len()
    {
        return Err(format!(
            "--draft-vocab-size {size} exceeds the {} ids in {}",
            entries.len(),
            path.display()
        )
        .into());
    }
    let all = entries
        .iter()
        .map(|entry| {
            entry
                .as_i64()
                .and_then(|id| i32::try_from(id).ok())
                .ok_or_else(|| "--draft-vocab entries must be integer token ids".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let keep = size.unwrap_or(all.len());
    // tools/draft_vocab.py writes ids sorted ascending, not by frequency: truncating such a
    // file keeps the lowest ids (dropping EOS near 248044), so only whole files are allowed.
    if keep < all.len() && all.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(
            "--draft-vocab-size needs a frequency-ordered id file; this one is sorted by id \
                    (use the whole file or re-rank it most frequent first)"
                .into(),
        );
    }
    Ok(DraftVocab::new(all[..keep].to_vec())?)
}

fn arguments() -> Result<Option<Arguments>, String> {
    let mut rank0_package = None;
    let mut rank1_package = None;
    let mut mtp_package = None;
    let mut mtp = 0usize;
    let mut draft_vocab_file = None;
    let mut draft_vocab_size = None;
    let mut record_margins = false;
    let mut pp_peer = PpPeerRequest::Auto;
    let mut phase_timing = false;
    let mut kernels = None;
    let mut device0 = 0;
    let mut device1 = 1;
    let mut prompt = None;
    let mut prompt_ids = None;
    let mut max_tokens = 64;
    let mut eos_id = None;
    let mut output = None;
    let mut python = PathBuf::from("python3");
    let mut tokenizer_helper = PathBuf::from("../tools/tokenize_prompt.py");
    let mut tokenizer_command = None;
    let mut gemm = "triton".to_owned();
    let mut cublaslt = None;
    let mut options = ExecutorOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" {
            println!(
                "usage: sm80-generate --rank0-package FILE.qep --rank1-package FILE.qep --kernels DIR --qsa-kernels DIR --checkpoint-dir DIR --output FILE (--prompt TEXT | --prompt-ids IDS) [OPTIONS]\n\
                 --device0 N --device1 N       CUDA ordinals (defaults 0 and 1)\n\
                 --max-tokens N               maximum greedy output tokens (default 64)\n\
                 --eos-id N                   override checkpoint text_config.eos_token_id\n\
                 --prompt TEXT                apply chat template with enable_thinking=false\n\
                 --prompt-ids IDS             pre-templated comma/space-separated ids\n\
                 --python PATH --tokenizer-helper PATH | --tokenizer-command PATH\n\
                 --gemm triton|cublas --cublaslt LIBRARY --w8a16-tuning TABLE.json\n\
                 --hc-kernels legacy|fused-elementwise|fused-exact  HC elementwise path at M<=5 (default legacy; projections unchanged)\n\
                 --gemm-triton-ops LIST       BF16 GEMM families on Triton under --gemm cublas (hc,router,shared,qsa,gdn,ple,final,all)\n\
                 --moe-tuning TABLE.json --cuda-graph --max-context N\n\
                 --moe-backend triton|marlin|marlin-hybrid --marlin-kernels DIR  routed experts (default triton; hybrid: Marlin M>=2, Triton M==1, both layouts resident)\n\
                 --w8a16-backend triton|marlin --marlin-dense-kernels DIR  int8 qkvz/draft head on dense Marlin at M<=16 (default triton)\n\
                 --mtp N --mtp-package FILE.qep  MTP speculative decoding with N drafts (1..=4, default off; docs/mtp.md)\n\
                 --draft-head bf16|w8a16       draft lm_head format (default bf16; verify always BF16)\n\
                 --draft-vocab FILE.json      pruned draft vocabulary: JSON list of token ids, most frequent first (requires --draft-head w8a16; verify stays full BF16)\n\
                 --draft-vocab-size N         keep only the first N ids of --draft-vocab (default: the whole file)\n\
                 --kernel-timing              per-kernel GPU times in the report (eager only; refuses --cuda-graph)\n\
                 --record-margins             per-token top-2 logit margins in the report (diagnostic; perturbs timing)\n\
                 --pp-peer auto|on|off        PP payload path (default auto: cuMemcpyPeerAsync when the probe passes, else pinned host)\n\
                 --phase-timing               per-round wall-clock phase breakdown in steps[] and log lines (no extra syncs)\n\
                 --shared-int8                shared expert via load-time int8 W8A16 GEMV copies at M<=5 (opt-in; docs/kernels-moe.md)\n\
                 --int8-projections LIST      BF16 projection families quantized at load onto dense Marlin at M<=16 (gdn_out,shared,qsa,hc,all; needs --w8a16-backend marlin; opt-in, changes weights; docs/int8-projections.md)\n\
                 Prefill and decode both use chunks of at most 5 tokens."
            );
            return Ok(None);
        }
        if argument == "--cuda-graph" {
            options.cuda_graph = true;
            continue;
        }
        if argument == "--kernel-timing" {
            options.kernel_timing = true;
            continue;
        }
        if argument == "--record-margins" {
            record_margins = true;
            continue;
        }
        if argument == "--phase-timing" {
            phase_timing = true;
            continue;
        }
        if argument == "--shared-int8" {
            options.shared_int8 = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--rank0-package" => rank0_package = Some(PathBuf::from(value)),
            "--rank1-package" => rank1_package = Some(PathBuf::from(value)),
            "--mtp-package" => mtp_package = Some(PathBuf::from(value)),
            "--pp-peer" => {
                pp_peer = match value.as_str() {
                    "auto" => PpPeerRequest::Auto,
                    "on" => PpPeerRequest::On,
                    "off" => PpPeerRequest::Off,
                    _ => return Err("--pp-peer must be auto, on or off".to_owned()),
                }
            }
            "--mtp" => {
                mtp = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=MAX_DRAFTS).contains(count))
                    .ok_or_else(|| format!("--mtp must be in 1..={MAX_DRAFTS}"))?
            }
            "--draft-head" => {
                options.draft_head = match value.as_str() {
                    "bf16" => DraftHead::Bf16,
                    "w8a16" => DraftHead::W8a16,
                    _ => return Err("--draft-head must be bf16 or w8a16".to_owned()),
                }
            }
            "--draft-vocab" => draft_vocab_file = Some(PathBuf::from(value)),
            "--draft-vocab-size" => {
                draft_vocab_size = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| {
                            "--draft-vocab-size must be a positive integer".to_owned()
                        })?,
                )
            }
            "--kernels" => kernels = Some(PathBuf::from(value)),
            "--device0" => {
                device0 = value
                    .parse()
                    .map_err(|_| "--device0 must be an integer".to_owned())?
            }
            "--device1" => {
                device1 = value
                    .parse()
                    .map_err(|_| "--device1 must be an integer".to_owned())?
            }
            "--prompt" => prompt = Some(value),
            "--prompt-ids" => prompt_ids = Some(parse_ids(&value)?),
            "--max-tokens" => {
                max_tokens = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| *count > 0)
                    .ok_or_else(|| "--max-tokens must be a positive integer".to_owned())?
            }
            "--eos-id" => {
                eos_id = Some(
                    value
                        .parse()
                        .map_err(|_| "--eos-id must be an integer".to_owned())?,
                )
            }
            "--output" => output = Some(PathBuf::from(value)),
            "--python" => python = PathBuf::from(value),
            "--tokenizer-helper" => tokenizer_helper = PathBuf::from(value),
            "--tokenizer-command" => tokenizer_command = Some(PathBuf::from(value)),
            "--gemm" => gemm = value,
            "--hc-kernels" => options.hc_kernels = HcKernels::parse(&value)?,
            "--gemm-triton-ops" => options.gemm_triton_families = GemmFamily::parse_list(&value)?,
            "--cublaslt" => cublaslt = Some(PathBuf::from(value)),
            "--w8a16-tuning" => options.w8a16_tuning = Some(PathBuf::from(value)),
            "--moe-tuning" => options.moe_tuning = Some(PathBuf::from(value)),
            "--moe-backend" => {
                options.moe_backend = match value.as_str() {
                    "triton" => MoeBackend::Triton,
                    "marlin" => MoeBackend::Marlin,
                    "marlin-hybrid" => MoeBackend::MarlinHybrid,
                    _ => {
                        return Err(
                            "--moe-backend must be triton, marlin or marlin-hybrid".to_owned()
                        );
                    }
                }
            }
            "--marlin-kernels" => options.marlin_kernels = Some(PathBuf::from(value)),
            "--w8a16-backend" => options.w8a16_backend = W8a16Backend::parse(&value)?,
            "--marlin-dense-kernels" => options.marlin_dense_kernels = Some(PathBuf::from(value)),
            "--int8-projections" => {
                options.int8_projections = Int8ProjectionFamily::parse_list(&value)?
            }
            "--checkpoint-dir" | "--ple-dir" => options.host_dir = Some(PathBuf::from(value)),
            "--qsa-kernels" => options.qsa_kernels = Some(PathBuf::from(value)),
            "--max-context" => {
                options.max_context = Some(
                    value
                        .parse()
                        .map_err(|_| "--max-context must be a positive integer".to_owned())?,
                )
            }
            _ => return Err(format!("unknown argument {argument}")),
        }
    }
    options.gemm = match gemm.as_str() {
        "triton" => GemmBackend::Triton,
        "cublas" => GemmBackend::Cublas { library: cublaslt },
        _ => return Err("--gemm must be triton or cublas".to_owned()),
    };
    if matches!(options.moe_backend, MoeBackend::Triton) && options.marlin_kernels.is_some() {
        return Err("--marlin-kernels requires --moe-backend marlin or marlin-hybrid".to_owned());
    }
    if prompt.is_some() == prompt_ids.is_some() {
        return Err("use exactly one of --prompt or --prompt-ids".to_owned());
    }
    if mtp > 0 && mtp_package.is_none() {
        return Err("--mtp needs --mtp-package (tools/export_package.py --mtp-package)".to_owned());
    }
    if mtp == 0 && mtp_package.is_some() {
        return Err("--mtp-package without --mtp would never run".to_owned());
    }
    if mtp == 0 && options.draft_head != DraftHead::Bf16 {
        return Err("--draft-head w8a16 requires --mtp".to_owned());
    }
    if draft_vocab_size.is_some() && draft_vocab_file.is_none() {
        return Err("--draft-vocab-size requires --draft-vocab".to_owned());
    }
    if draft_vocab_file.is_some() && options.draft_head != DraftHead::W8a16 {
        return Err(
            "--draft-vocab requires --draft-head w8a16 (the pruned head is int8)".to_owned(),
        );
    }
    if options.kernel_timing && options.cuda_graph {
        return Err(
            "--kernel-timing needs eager steps; drop --cuda-graph for the timing run".to_owned(),
        );
    }
    Ok(Some(Arguments {
        rank0_package: rank0_package.ok_or_else(|| "--rank0-package is required".to_owned())?,
        rank1_package: rank1_package.ok_or_else(|| "--rank1-package is required".to_owned())?,
        mtp_package,
        mtp,
        draft_vocab_file,
        draft_vocab_size,
        record_margins,
        pp_peer,
        phase_timing,
        kernels: kernels.ok_or_else(|| "--kernels is required".to_owned())?,
        device0,
        device1,
        prompt,
        prompt_ids,
        max_tokens,
        eos_id,
        output: output.ok_or_else(|| "--output is required".to_owned())?,
        python,
        tokenizer_helper,
        tokenizer_command,
        options,
    }))
}

fn tokenizer_call(arguments: &Arguments, flag: &str, value: &str) -> Result<Value, Box<dyn Error>> {
    let checkpoint = arguments
        .options
        .host_dir
        .as_ref()
        .ok_or("--checkpoint-dir is required for tokenization and referenced weights")?;
    let mut command = if let Some(path) = &arguments.tokenizer_command {
        Command::new(path)
    } else {
        let mut command = Command::new(&arguments.python);
        command.arg(&arguments.tokenizer_helper);
        command
    };
    let output = command
        .arg("--checkpoint-dir")
        .arg(checkpoint)
        .arg(flag)
        .arg(value)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "tokenizer helper failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn prompt_ids(arguments: &Arguments) -> Result<Vec<i64>, Box<dyn Error>> {
    if let Some(ids) = &arguments.prompt_ids {
        return Ok(ids.clone());
    }
    let value = tokenizer_call(
        arguments,
        "--prompt",
        arguments.prompt.as_deref().expect("checked prompt"),
    )?;
    let ids = value["prompt_ids"]
        .as_array()
        .ok_or("tokenizer helper returned no prompt_ids")?
        .iter()
        .map(|id| id.as_i64().ok_or("tokenizer returned a non-integer id"))
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("the templated prompt is empty".into());
    }
    Ok(ids)
}

fn append_eos_ids(ids: &mut Vec<i64>, value: &Value) {
    if let Some(id) = value.as_i64() {
        if !ids.contains(&id) {
            ids.push(id);
        }
    } else if let Some(values) = value.as_array() {
        for value in values {
            append_eos_ids(ids, value);
        }
    }
}

fn eos_ids_from_configs(config: &Value, generation: Option<&Value>) -> Vec<i64> {
    let mut ids = Vec::new();
    append_eos_ids(&mut ids, &config["text_config"]["eos_token_id"]);
    append_eos_ids(&mut ids, &config["eos_token_id"]);
    if let Some(generation) = generation {
        append_eos_ids(&mut ids, &generation["eos_token_id"]);
    }
    ids
}

fn eos_ids(arguments: &Arguments) -> Result<Vec<i64>, Box<dyn Error>> {
    if let Some(id) = arguments.eos_id {
        return Ok(vec![id]);
    }
    let checkpoint = arguments
        .options
        .host_dir
        .as_ref()
        .ok_or("--checkpoint-dir is required")?;
    let config: Value = serde_json::from_slice(&std::fs::read(checkpoint.join("config.json"))?)?;
    let generation = match std::fs::read(checkpoint.join("generation_config.json")) {
        Ok(bytes) => Some(serde_json::from_slice::<Value>(&bytes)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let ids = eos_ids_from_configs(&config, generation.as_ref());
    if ids.is_empty() {
        return Err("checkpoint configs have no eos_token_id; use --eos-id".into());
    }
    Ok(ids)
}

fn require_sm80(context: &Context) -> Result<(), Box<dyn Error>> {
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("device {} is not SM80", info.ordinal).into());
    }
    Ok(())
}

fn load_rank<'ctx>(
    context: &'ctx Context,
    package: &Path,
    kernels: &Path,
    options: &ExecutorOptions,
) -> Result<Layer0Executor<'ctx>, Box<dyn Error>> {
    let bytes = std::fs::read(package)?;
    let (options, _) = open_host_tensors(&bytes, options)?;
    let (executor, _) = Layer0Executor::load_with_options(
        context,
        ExecutionPackage::parse(&bytes)?,
        kernels,
        &options,
    )?;
    Ok(executor)
}

fn milliseconds(seconds: f64) -> f64 {
    seconds * 1000.0
}

/// Per-kernel GPU milliseconds summed by kernel name (empty without
/// `--kernel-timing`); separates MoE time from the rest of a 5-token verify.
fn kernel_sums_ms(timing: &sm80_runtime::executor::StepTiming) -> Value {
    let mut sums = serde_json::Map::new();
    for kernel in &timing.kernels {
        let entry = sums
            .entry(kernel.name.clone())
            .or_insert_with(|| json!(0.0));
        *entry = json!(entry.as_f64().unwrap_or(0.0) + milliseconds(kernel.gpu_seconds));
    }
    Value::Object(sums)
}

/// One emitted token's margin record; `top1`/`top2` are exact f32 values
/// widened from BF16, `gap_steps` counts representable BF16 steps between.
fn margin_json(id: i32, margin: &sm80_runtime::executor::TokenMargin) -> Value {
    let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    json!({
        "id": id,
        "top1": widen(margin.top1_bf16),
        "top2": widen(margin.top2_bf16),
        "top2_id": margin.top2_id,
        "gap_steps": margin.gap_steps,
    })
}

/// Breakdown of one rank's `stage_inputs_seconds` (Unit PP): PLE
/// ids/gather/dequant/upload, the non-blocking prefetch issue, token
/// embedding, QSA tables, upload enqueue, the staging fence wait and
/// the residual. Sums to the rank's `*_stage_ms` up to timer resolution.
fn stage_detail_json(timing: &StepTiming) -> Value {
    json!({
        "embed_ms": milliseconds(timing.stage.embed_seconds),
        "ple_ids_ms": milliseconds(timing.ple.ids_seconds),
        "ple_prefetch_ms": milliseconds(timing.stage.ple_prefetch_seconds),
        "ple_gather_ms": milliseconds(timing.ple.gather_seconds),
        "ple_dequant_ms": milliseconds(timing.ple.dequant_seconds),
        "ple_upload_ms": milliseconds(timing.ple.upload_seconds),
        "qsa_ms": milliseconds(timing.stage.qsa_seconds),
        "uploads_ms": milliseconds(timing.stage.uploads_seconds),
        // No staging fence since Unit PP; null rather than a measured 0.
        "fence_ms": Value::Null,
        "other_ms": milliseconds(timing.stage.other_seconds),
    })
}

/// Wall-clock phase breakdown of one two-rank step (`--phase-timing`).
/// GPU times are the step events; host times are `Instant`s around work
/// that already synchronizes, so enabling this adds no sync. Fields the
/// active payload mode does not produce are null, not zero.
fn phases_json(step: &TwoRankStep) -> Value {
    if !step.phases_timed {
        return Value::Null;
    }
    let peer = step.payload_mode == PpPayloadMode::Peer;
    json!({
        "payload_mode": step.payload_mode.as_str(),
        "rank0_stage_ms": milliseconds(step.rank0.stage_inputs_seconds),
        "rank0_stage_detail": stage_detail_json(&step.rank0),
        "rank0_enqueue_ms": milliseconds(
            step.rank0.host_enqueue_seconds - step.rank0.stage_inputs_seconds),
        "rank0_gpu_ms": milliseconds(step.rank0.gpu_seconds),
        "rank0_wall_ms": milliseconds(step.rank0_wall_seconds),
        "payload_download_ms": (!peer)
            .then(|| milliseconds(step.rank0.output_download_seconds)),
        "peer_enqueue_ms": peer.then(|| milliseconds(step.peer_enqueue_seconds)),
        "peer_copy_gpu_ms": step.peer_copy_gpu_seconds.map(milliseconds),
        "rank1_stage_ms": milliseconds(step.rank1.stage_inputs_seconds),
        "rank1_stage_detail": stage_detail_json(&step.rank1),
        "rank1_enqueue_ms": milliseconds(
            step.rank1.host_enqueue_seconds - step.rank1.stage_inputs_seconds),
        "rank1_gpu_ms": milliseconds(step.rank1.gpu_seconds),
        "rank1_wall_ms": milliseconds(step.rank1_wall_seconds),
        "argmax_download_ms": milliseconds(step.rank1.output_download_seconds),
        "accept_ms": milliseconds(step.accept_seconds),
        "commit_rank0_ms": milliseconds(step.commit_rank0_seconds),
        "commit_rank1_ms": milliseconds(step.commit_rank1_seconds),
    })
}

fn step_json(phase: &str, input_tokens: usize, wall_seconds: f64, step: &TwoRankStep) -> Value {
    json!({
        "phase": phase,
        "input_tokens": input_tokens,
        "generated_token": step.next_token,
        "wall_ms": milliseconds(wall_seconds),
        "rank0_ms": milliseconds(step.rank0_seconds()),
        "rank1_ms": milliseconds(step.rank1_seconds()),
        "rank0_wall_ms": milliseconds(step.rank0_wall_seconds),
        "rank1_wall_ms": milliseconds(step.rank1_wall_seconds),
        "transfer_ms": milliseconds(step.transfer_seconds()),
        "payload_mode": step.payload_mode.as_str(),
        "transfer_definition": if step.payload_mode == PpPayloadMode::Peer {
            "cuMemcpyPeerAsync rank0->rank1 device copy (GPU event time when phase-timed, else host enqueue; the copy waits inside rank1 staging)"
        } else {
            "rank0 pinned payload D2H plus rank1 input/payload H2D staging"
        },
        "phases": phases_json(step),
        "rank0_gpu_ms": milliseconds(step.rank0.gpu_seconds),
        "rank1_gpu_ms": milliseconds(step.rank1.gpu_seconds),
        "rank0_host_enqueue_ms": milliseconds(step.rank0.host_enqueue_seconds),
        "rank1_host_enqueue_ms": milliseconds(step.rank1.host_enqueue_seconds),
        "rank0_payload_download_ms": milliseconds(step.rank0.output_download_seconds),
        "rank1_argmax_download_ms": milliseconds(step.rank1.output_download_seconds),
        "rank0_graph": {
            "warmup": step.rank0.graph.instantiate_seconds.is_some(),
            "instantiate_ms": step.rank0.graph.instantiate_seconds.map(milliseconds),
            "replay": step.rank0.graph.replay,
            "nodes": step.rank0.graph.nodes,
        },
        "rank1_graph": {
            "warmup": step.rank1.graph.instantiate_seconds.is_some(),
            "instantiate_ms": step.rank1.graph.instantiate_seconds.map(milliseconds),
            "replay": step.rank1.graph.replay,
            "nodes": step.rank1.graph.nodes,
        },
        "rank0_kernels_ms": kernel_sums_ms(&step.rank0),
        "rank1_kernels_ms": kernel_sums_ms(&step.rank1),
    })
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    Some(if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    })
}

fn latency_summary(values: &[f64]) -> Value {
    json!({"mean_ms": mean(values).map(milliseconds), "median_ms": median(values).map(milliseconds)})
}

/// Median of every numeric phase field across the phase-timed spec steps
/// (values are already milliseconds in the step entries); null when no
/// step was phase-timed.
fn phase_summary(steps: &[Value]) -> Value {
    const KEYS: &[&str] = &[
        "rank0_stage_ms",
        "rank0_enqueue_ms",
        "rank0_gpu_ms",
        "rank0_wall_ms",
        "payload_download_ms",
        "peer_enqueue_ms",
        "peer_copy_gpu_ms",
        "rank1_stage_ms",
        "rank1_enqueue_ms",
        "rank1_gpu_ms",
        "rank1_wall_ms",
        "argmax_download_ms",
        "accept_ms",
        "commit_rank0_ms",
        "commit_rank1_ms",
        "draft_ms",
        "draft_glue_ms",
        "draft_gpu_ms",
        "draft_stage_ms",
        "draft_download_ms",
        "draft_commit_ms",
        "host_glue_ms",
        "round_ms",
    ];
    let mut summary = serde_json::Map::new();
    for key in KEYS {
        let values: Vec<f64> = steps
            .iter()
            .filter_map(|step| step["phases"][key].as_f64())
            .collect();
        if let Some(value) = median(&values) {
            summary.insert((*key).into(), json!(value));
        }
    }
    // Stage-detail medians stay nested under their rank's detail object.
    const DETAIL_KEYS: &[&str] = &[
        "embed_ms",
        "ple_ids_ms",
        "ple_prefetch_ms",
        "ple_gather_ms",
        "ple_dequant_ms",
        "ple_upload_ms",
        "qsa_ms",
        "uploads_ms",
        "fence_ms",
        "other_ms",
    ];
    for detail in ["rank0_stage_detail", "rank1_stage_detail"] {
        let mut detail_summary = serde_json::Map::new();
        for key in DETAIL_KEYS {
            let values: Vec<f64> = steps
                .iter()
                .filter_map(|step| step["phases"][detail][key].as_f64())
                .collect();
            if let Some(value) = median(&values) {
                detail_summary.insert((*key).into(), json!(value));
            }
        }
        if !detail_summary.is_empty() {
            summary.insert(detail.into(), Value::Object(detail_summary));
        }
    }
    if summary.is_empty() {
        Value::Null
    } else {
        Value::Object(summary)
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(arguments) =
        arguments().map_err(|message| format!("{message}\nuse --help for usage"))?
    else {
        return Ok(());
    };
    if let Some(parent) = arguments.output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let prompt_ids = prompt_ids(&arguments)?;
    let eos = eos_ids(&arguments)?;
    // MTP verify/draft steps also touch up to `mtp` speculative positions
    // past the last emitted token, so reserve them in the context too.
    if let Some(max_context) = arguments.options.max_context
        && prompt_ids.len() + arguments.max_tokens + arguments.mtp > max_context
    {
        return Err(format!(
            "prompt ({}) plus max tokens ({}) plus drafts ({}) exceeds --max-context {max_context}",
            prompt_ids.len(),
            arguments.max_tokens,
            arguments.mtp
        )
        .into());
    }

    let draft_vocab = match &arguments.draft_vocab_file {
        Some(path) => {
            let vocab = load_draft_vocab(path, arguments.draft_vocab_size)?;
            eprintln!(
                "draft vocabulary: {} ids ({} padded rows, {} device bytes) from {}",
                vocab.len(),
                vocab.padded_rows(),
                vocab.device_bytes(),
                path.display()
            );
            Some(std::sync::Arc::new(vocab))
        }
        None => None,
    };
    let draft_head_additional_device_bytes = match (&draft_vocab, arguments.options.draft_head) {
        (_, DraftHead::Bf16) => 0,
        (Some(vocab), DraftHead::W8a16) => vocab.device_bytes(),
        (None, DraftHead::W8a16) => W8A16_LM_HEAD_BYTES,
    };

    // Load in this order: each new CUDA context is current on this thread, and weight allocation
    // uses that current context. Later work is explicitly submitted to each executor's own stream.
    let context0 = Context::new(arguments.device0)?;
    require_sm80(&context0)?;
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        ..arguments.options.clone()
    };
    let rank0 = load_rank(
        &context0,
        &arguments.rank0_package,
        &arguments.kernels,
        &options0,
    )?;
    if !rank0.has_embedding() {
        return Err("rank-0 package has no embed_tokens.weight".into());
    }
    eprintln!("loaded rank 0 on device {}", arguments.device0);
    let context1 = Context::new(arguments.device1)?;
    require_sm80(&context1)?;
    let options1 = ExecutorOptions {
        final_head: true,
        head_multi: arguments.mtp > 0,
        head_margins: arguments.record_margins,
        ..arguments.options.clone()
    };
    let rank1 = load_rank(
        &context1,
        &arguments.rank1_package,
        &arguments.kernels,
        &options1,
    )?;
    eprintln!("loaded rank 1 on device {}", arguments.device1);
    let shared_lm_head = if arguments.mtp > 0 && arguments.options.draft_head == DraftHead::Bf16 {
        Some(
            rank1
                .shared_lm_head()
                .ok_or("rank 1 has no lm_head to share with the drafter")?,
        )
    } else {
        None
    };
    let mut drafter = match &arguments.mtp_package {
        Some(package) => {
            let bytes = std::fs::read(package)?;
            let options = ExecutorOptions {
                mtp_head: true,
                external_lm_head: true,
                draft_vocab: draft_vocab.clone(),
                ..arguments.options.clone()
            };
            let (options, _) = open_host_tensors(&bytes, &options)?;
            let host = options
                .host_tensors
                .clone()
                .ok_or("the MTP package needs its host tensors (--checkpoint-dir)")?;
            let (mut executor, _) = Layer0Executor::load_with_options(
                &context1,
                ExecutionPackage::parse(&bytes)?,
                &arguments.kernels,
                &options,
            )?;
            match arguments.options.draft_head {
                DraftHead::Bf16 => executor.install_shared_lm_head(
                    shared_lm_head.ok_or("rank 1 has no lm_head to share with the drafter")?,
                )?,
                DraftHead::W8a16 => {
                    let head = match &draft_vocab {
                        Some(vocab) => rank1.quantized_lm_head_pruned(vocab)?,
                        None => rank1.quantized_lm_head()?,
                    };
                    executor.install_quantized_lm_head(head)?;
                }
            }
            eprintln!(
                "loaded MTP drafter on device {} with {} lm_head{}",
                arguments.device1,
                arguments.options.draft_head.as_str(),
                draft_vocab.as_ref().map_or_else(String::new, |vocab| {
                    format!(
                        " pruned to {} ids ({} rows)",
                        vocab.len(),
                        vocab.padded_rows()
                    )
                })
            );
            Some(MtpDrafter::new(executor, host)?)
        }
        None => None,
    };
    let mut generator = TwoRankGenerator::new(rank0, rank1)?;
    generator.set_phase_timing(arguments.phase_timing);
    // PP payload path (docs/perf-step.md): probe + enable peer access once,
    // after every executor has allocated (peer mappings tax later allocs).
    // Selection falls back to pinned host unless --pp-peer on demands peer.
    let probe = match generator.peer_access() {
        Ok(access) => Some(access),
        Err(error) => {
            if arguments.pp_peer == PpPeerRequest::On {
                return Err(error.into());
            }
            eprintln!("pp peer access probe failed: {error} (pinned-host fallback)");
            None
        }
    };
    let (payload_mode, fallback) = generator.configure_payload(arguments.pp_peer, probe)?;
    let peer_access = probe;
    if let Some(access) = &peer_access {
        eprintln!(
            "pp peer access: device{}->device{}={} device{}->device{}={}",
            arguments.device0,
            arguments.device1,
            access.rank0_to_rank1,
            arguments.device1,
            arguments.device0,
            access.rank1_to_rank0,
        );
    }
    eprintln!(
        "pp payload: {} (--pp-peer {}){}",
        payload_mode.as_str(),
        arguments.pp_peer.as_str(),
        fallback.map_or_else(String::new, |reason| format!(" (fallback: {reason})")),
    );

    let mut generated_ids = Vec::with_capacity(arguments.max_tokens);
    // Aligned with generated_ids when --record-margins (docs/mtp.md).
    let mut token_margins: Vec<Value> = Vec::new();
    let mut steps = Vec::new();
    let mut prefill_seconds = 0.0;
    let mut stopped_on_eos = false;
    // MTP: drafts for the first decode round, produced by the last chunk.
    let mut drafts: Vec<i32> = Vec::new();
    let mut draft_seconds = 0.0f64;
    let chunks: Vec<&[i64]> = prompt_ids.chunks(MAX_TOKENS).collect();
    for (index, chunk) in chunks.iter().enumerate() {
        let started = Instant::now();
        let step = generator.run_chunk(chunk.to_vec(), Vec::new())?;
        let elapsed = started.elapsed().as_secs_f64();
        prefill_seconds += elapsed;
        let is_last = index + 1 == chunks.len();
        steps.push(step_json("prefill", chunk.len(), elapsed, &step));
        if let Some(drafter) = drafter.as_mut() {
            // Draft row at position P embeds the token at P+1 (docs/mtp.md):
            // the following prompt tokens, then the next chunk's first token
            // or, after the last chunk, the first generated token.
            let mut next_ids: Vec<i64> = chunk[1..].to_vec();
            next_ids.push(if is_last {
                i64::from(step.next_token)
            } else {
                chunks[index + 1][0]
            });
            if is_last && arguments.max_tokens > 1 {
                // Page in rank 0's rows for the first verify step while
                // the drafter (rank 1) produces its drafts (Unit PP).
                let round = drafter.draft_after_target_with_hook(
                    &next_ids,
                    &step.multi_bf16,
                    arguments.mtp,
                    &mut |drafts_so_far| {
                        generator.prefetch_rank0_verify(i64::from(step.next_token), drafts_so_far)
                    },
                )?;
                draft_seconds += round.wall_seconds();
                drafts = round.drafts;
            } else {
                draft_seconds += drafter.absorb(&next_ids, &step.multi_bf16)?.wall_seconds;
            }
        }
        if is_last {
            generated_ids.push(step.next_token);
            if arguments.record_margins {
                token_margins.push(margin_json(
                    step.next_token,
                    step.margins.last().ok_or("rank 1 returned no margins")?,
                ));
            }
            println!("token 0 id={} phase=prefill", step.next_token);
            stopped_on_eos = eos.contains(&(step.next_token as i64));
        }
    }

    let mut decode_wall_seconds = Vec::new();
    let mut decode_rank0_seconds = Vec::new();
    let mut decode_rank1_seconds = Vec::new();
    let mut decode_transfer_seconds = Vec::new();
    let mut decode_warmup_seconds = Vec::new();
    let mut decode_steady_seconds = Vec::new();
    // MTP speculative rounds (docs/mtp.md); the plain loop below runs when off.
    let mut accepted_counts: Vec<usize> = Vec::new();
    let mut emitted_counts: Vec<usize> = Vec::new();
    let mut glue_seconds = 0.0f64;
    if let Some(drafter) = drafter.as_mut() {
        while generated_ids.len() < arguments.max_tokens && !stopped_on_eos {
            let current = i64::from(*generated_ids.last().expect("prefill emits one token"));
            let started = Instant::now();
            let (accepted, step) = generator.verify_round(current, &drafts, Vec::new())?;
            let verify_seconds = started.elapsed().as_secs_f64();
            accepted_counts.push(accepted.count);
            let remaining = arguments.max_tokens - generated_ids.len();
            let mut emitted_now = 0usize;
            for (offset, token) in accepted.emitted.iter().take(remaining).enumerate() {
                generated_ids.push(*token);
                if arguments.record_margins {
                    // emitted[offset] was predicted by verify row `offset`.
                    token_margins.push(margin_json(
                        *token,
                        step.margins
                            .get(offset)
                            .ok_or("rank 1 returned no margins")?,
                    ));
                }
                emitted_now += 1;
                println!(
                    "token {} id={} phase=spec accepted={}/{}",
                    generated_ids.len() - 1,
                    token,
                    accepted.count,
                    arguments.mtp
                );
                if eos.contains(&(i64::from(*token))) {
                    stopped_on_eos = true;
                    break;
                }
            }
            emitted_counts.push(emitted_now);
            let mut entry = step_json("spec", 1 + arguments.mtp, verify_seconds, &step);
            entry["drafts"] = json!(drafts);
            entry["accepted"] = json!(accepted.count);
            entry["emitted"] = json!(accepted.emitted);
            entry["emitted_counted"] = json!(emitted_now);
            let mut round_seconds = verify_seconds;
            // (wall, glue, gpu, stage, download, commit) of the draft chain.
            let mut draft_phase: Option<(f64, f64, f64, f64, f64, f64)> = None;
            if !stopped_on_eos && generated_ids.len() < arguments.max_tokens {
                // The next verify step is [bonus, drafts...]; page in
                // rank 0's PLE/embedding rows as each draft appears,
                // overlapping the rest of the draft chain (Unit PP). The
                // bonus token's rows can start before drafting at all.
                generator.prefetch_rank0_verify(i64::from(accepted.bonus), &[]);
                let round = draft_next_round_with_hook(
                    drafter,
                    &accepted,
                    &drafts,
                    &step.multi_bf16,
                    arguments.mtp,
                    &mut |drafts_so_far| {
                        generator.prefetch_rank0_verify(i64::from(accepted.bonus), drafts_so_far)
                    },
                )?;
                glue_seconds += round.glue_seconds();
                draft_seconds += round.wall_seconds();
                round_seconds += round.wall_seconds();
                entry["draft_ms"] = json!(milliseconds(round.wall_seconds()));
                entry["draft_glue_ms"] = json!(milliseconds(round.glue_seconds()));
                entry["draft_gpu_ms"] = json!(milliseconds(round.gpu_seconds()));
                entry["draft_host_enqueue_ms"] = json!(milliseconds(round.host_enqueue_seconds()));
                entry["draft_stage_ms"] = json!(milliseconds(round.stage_seconds()));
                entry["draft_commit_ms"] = json!(milliseconds(round.commit_seconds()));
                entry["draft_download_ms"] = json!(milliseconds(round.download_seconds()));
                draft_phase = Some((
                    round.wall_seconds(),
                    round.glue_seconds(),
                    round.gpu_seconds(),
                    round.stage_seconds(),
                    round.download_seconds(),
                    round.commit_seconds(),
                ));
                entry["draft_steps"] = json!(
                    round
                        .steps
                        .iter()
                        .map(|step| json!({
                            "tokens": step.argmax.len(),
                            "wall_ms": milliseconds(step.wall_seconds),
                            "glue_ms": milliseconds(step.glue_seconds),
                            "gpu_ms": milliseconds(step.timing.gpu_seconds),
                            "host_enqueue_ms": milliseconds(step.timing.host_enqueue_seconds),
                            "stage_ms": milliseconds(step.timing.stage_inputs_seconds),
                            "download_ms": milliseconds(step.timing.output_download_seconds),
                            "commit_ms": milliseconds(step.commit_seconds),
                            "graph_replay": step.timing.graph.replay,
                        }))
                        .collect::<Vec<_>>()
                );
                drafts = round.drafts;
            }
            decode_wall_seconds.push(round_seconds);
            if step.has_graph_warmup() {
                decode_warmup_seconds.push(round_seconds);
            } else {
                decode_steady_seconds.push(round_seconds);
            }
            decode_rank0_seconds.push(step.rank0_seconds());
            decode_rank1_seconds.push(step.rank1_seconds());
            decode_transfer_seconds.push(step.transfer_seconds());
            println!(
                "spec round {} accepted={} emitted={} verify_ms={:.3} round_ms={:.3}",
                accepted_counts.len(),
                accepted.count,
                accepted.emitted.len(),
                milliseconds(verify_seconds),
                milliseconds(round_seconds),
            );
            if step.phases_timed {
                let draft_wall = draft_phase.map_or(0.0, |(wall, ..)| wall);
                // Everything the named phases do not cover: emitted-token
                // bookkeeping, Instant gaps and the peer copy's wait inside
                // rank-1 staging (peer mode, when not separately timed).
                let accounted = step.rank0_wall_seconds
                    + step.peer_enqueue_seconds
                    + step.rank1_wall_seconds
                    + step.accept_seconds
                    + step.commit_rank0_seconds
                    + step.commit_rank1_seconds
                    + draft_wall;
                let host_glue = (round_seconds - accounted).max(0.0);
                if let Some(phases) = entry["phases"].as_object_mut() {
                    phases.insert("round_ms".into(), json!(milliseconds(round_seconds)));
                    phases.insert("host_glue_ms".into(), json!(milliseconds(host_glue)));
                    if let Some((wall, glue, gpu, stage, download, commit)) = draft_phase {
                        phases.insert("draft_ms".into(), json!(milliseconds(wall)));
                        phases.insert("draft_glue_ms".into(), json!(milliseconds(glue)));
                        phases.insert("draft_gpu_ms".into(), json!(milliseconds(gpu)));
                        phases.insert("draft_stage_ms".into(), json!(milliseconds(stage)));
                        phases.insert("draft_download_ms".into(), json!(milliseconds(download)));
                        phases.insert("draft_commit_ms".into(), json!(milliseconds(commit)));
                    }
                }
                println!(
                    "spec round_phase round={} mode={} rank0_stage_ms={:.3} rank0_gpu_ms={:.3} \
                     transfer_ms={:.3} peer_copy_gpu_ms={} rank1_stage_ms={:.3} rank1_gpu_ms={:.3} \
                     argmax_download_ms={:.3} accept_ms={:.3} commit_ms={:.3}+{:.3} \
                     draft_ms={:.3} host_glue_ms={:.3} round_ms={:.3}",
                    accepted_counts.len(),
                    step.payload_mode.as_str(),
                    milliseconds(step.rank0.stage_inputs_seconds),
                    milliseconds(step.rank0.gpu_seconds),
                    milliseconds(step.transfer_seconds()),
                    step.peer_copy_gpu_seconds
                        .map_or_else(|| "n/a".to_owned(), |v| format!("{:.3}", milliseconds(v))),
                    milliseconds(step.rank1.stage_inputs_seconds),
                    milliseconds(step.rank1.gpu_seconds),
                    milliseconds(step.rank1.output_download_seconds),
                    milliseconds(step.accept_seconds),
                    milliseconds(step.commit_rank0_seconds),
                    milliseconds(step.commit_rank1_seconds),
                    milliseconds(draft_wall),
                    milliseconds(host_glue),
                    milliseconds(round_seconds),
                );
                let detail = &step.rank0.stage;
                println!(
                    "spec round_stage round={} rank0_embed_ms={:.3} ple_ids_ms={:.3} \
                     ple_prefetch_ms={:.3} ple_gather_ms={:.3} ple_dequant_ms={:.3} \
                     ple_upload_ms={:.3} qsa_ms={:.3} uploads_ms={:.3} \
                     other_ms={:.3}",
                    accepted_counts.len(),
                    milliseconds(detail.embed_seconds),
                    milliseconds(step.rank0.ple.ids_seconds),
                    milliseconds(detail.ple_prefetch_seconds),
                    milliseconds(step.rank0.ple.gather_seconds),
                    milliseconds(step.rank0.ple.dequant_seconds),
                    milliseconds(step.rank0.ple.upload_seconds),
                    milliseconds(detail.qsa_seconds),
                    milliseconds(detail.uploads_seconds),
                    milliseconds(detail.other_seconds),
                );
            }
            steps.push(entry);
        }
    }
    while generated_ids.len() < arguments.max_tokens && !stopped_on_eos {
        let id = i64::from(*generated_ids.last().expect("prefill emits one token"));
        let started = Instant::now();
        let step = generator.run_chunk(vec![id], Vec::new())?;
        let elapsed = started.elapsed().as_secs_f64();
        decode_wall_seconds.push(elapsed);
        if step.has_graph_warmup() {
            decode_warmup_seconds.push(elapsed);
        } else {
            decode_steady_seconds.push(elapsed);
        }
        decode_rank0_seconds.push(step.rank0_seconds());
        decode_rank1_seconds.push(step.rank1_seconds());
        decode_transfer_seconds.push(step.transfer_seconds());
        generated_ids.push(step.next_token);
        if arguments.record_margins {
            token_margins.push(margin_json(
                step.next_token,
                step.margins.first().ok_or("rank 1 returned no margins")?,
            ));
        }
        stopped_on_eos = eos.contains(&(step.next_token as i64));
        println!(
            "token {} id={} wall_ms={:.3} rank0_ms={:.3} rank1_ms={:.3} transfer_ms={:.3}",
            generated_ids.len() - 1,
            step.next_token,
            milliseconds(elapsed),
            milliseconds(step.rank0_seconds()),
            milliseconds(step.rank1_seconds()),
            milliseconds(step.transfer_seconds()),
        );
        steps.push(step_json("decode", 1, elapsed, &step));
    }
    if let Some(drafter) = drafter.take() {
        drafter.release()?;
    }
    generator.release()?;

    let text_ids = generated_ids
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let text = tokenizer_call(&arguments, "--decode-ids", &text_ids)?["text"]
        .as_str()
        .ok_or("tokenizer helper returned no text")?
        .to_owned();
    println!("generated ids: {text_ids}");
    println!("generated text: {text}");
    println!(
        "prefill_ms={:.3} decode_mean_ms={} decode_median_ms={}",
        milliseconds(prefill_seconds),
        mean(&decode_wall_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
        median(&decode_wall_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
    );
    println!(
        "graph_warmup_steps={} decode_steady_mean_ms={} decode_steady_median_ms={}",
        decode_warmup_seconds.len(),
        mean(&decode_steady_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
        median(&decode_steady_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
    );
    let report = json!({
        "format": "sm80-generation/v1",
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        // Per emitted token when --record-margins: [{id, top1, top2,
        // gap_steps}] aligned with generated_ids. Leave timing claims out
        // of margins runs (the logits download perturbs them).
        "margins": if arguments.record_margins { json!(token_margins) } else { Value::Null },
        "text": text,
        "eos_token_ids": eos,
        "stopped_on_eos": stopped_on_eos,
        "max_tokens": arguments.max_tokens,
        "prefill_ms": milliseconds(prefill_seconds),
        "decode": latency_summary(&decode_wall_seconds),
        "decode_warmup": latency_summary(&decode_warmup_seconds),
        "decode_steady_state": latency_summary(&decode_steady_seconds),
        "decode_rank0": latency_summary(&decode_rank0_seconds),
        "decode_rank1": latency_summary(&decode_rank1_seconds),
        "decode_transfer": latency_summary(&decode_transfer_seconds),
        "prefill_chunk_tokens": MAX_TOKENS,
        "payload_transfer": if payload_mode == PpPayloadMode::Peer {
            "peer-device-copy"
        } else {
            "pinned-host-staging"
        },
        "payload_mode": payload_mode.as_str(),
        "pp_peer_request": arguments.pp_peer.as_str(),
        "phase_timing": arguments.phase_timing,
        "pp_peer_access": peer_access.map(|access| json!({
            "rank0_to_rank1": access.rank0_to_rank1,
            "rank1_to_rank0": access.rank1_to_rank0,
        })),
        "mtp": if arguments.mtp == 0 { Value::Null } else {
            let rounds = accepted_counts.len();
            // Tokens actually emitted (an EOS or --max-tokens truncated
            // round emits fewer than accepted + 1).
            let emitted: usize = emitted_counts.iter().sum();
            let decode_seconds: f64 = decode_wall_seconds.iter().sum();
            // Per-spec-step drafter GPU times (present with or without
            // --phase-timing) so the draft-vocab trade-off is measurable.
            let draft_gpu_ms: Vec<f64> = steps
                .iter()
                .filter_map(|step| step["draft_gpu_ms"].as_f64())
                .collect();
            json!({
                "drafts_per_round": arguments.mtp,
                "draft_head": arguments.options.draft_head.as_str(),
                "verify_head": "bf16",
                "draft_vocab": draft_vocab.as_ref().map(|vocab| json!({
                    "file": arguments.draft_vocab_file.as_ref().map(|path| path.display().to_string()),
                    "ids": vocab.len(),
                    "padded_rows": vocab.padded_rows(),
                    "device_bytes": vocab.device_bytes(),
                })),
                "draft_head_additional_device_bytes": draft_head_additional_device_bytes,
                "rounds": rounds,
                "accepted_counts": accepted_counts,
                "emitted_counts": emitted_counts,
                "mean_accepted_drafts": (rounds > 0).then(|| {
                    accepted_counts.iter().sum::<usize>() as f64 / rounds as f64
                }),
                "mean_emitted_per_round": (rounds > 0).then(|| emitted as f64 / rounds as f64),
                "decode_tokens_per_second": (decode_seconds > 0.0)
                    .then(|| emitted as f64 / decode_seconds),
                "mean_draft_gpu_ms_per_round": mean(&draft_gpu_ms),
                "median_draft_gpu_ms_per_round": median(&draft_gpu_ms),
                "mean_round_ms": mean(&decode_wall_seconds).map(milliseconds),
                "median_round_ms": median(&decode_wall_seconds).map(milliseconds),
                "draft_wall_ms_total_including_prefill_absorb": milliseconds(draft_seconds),
                "draft_glue_ms_total_decode_rounds": milliseconds(glue_seconds),
                // Median per-round phase times with --phase-timing, else null.
                "phases_median_ms": phase_summary(&steps),
            })
        },
        "steps": steps,
    });
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    std::fs::write(&arguments.output, bytes)?;
    eprintln!("wrote {}", arguments.output.display());
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("sm80-generate: {error}");
        let mut source = error.source();
        while let Some(error) = source {
            eprintln!("caused by: {error}");
            source = error.source();
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use sm80_runtime::executor::StepTiming;
    use sm80_runtime::executor::generate::{PpPayloadMode, TwoRankStep};

    use super::{
        eos_ids_from_configs, load_draft_vocab, mean, median, parse_ids, phase_summary, step_json,
    };

    #[test]
    fn prompt_ids_and_latency_statistics_are_well_defined() {
        assert_eq!(parse_ids("1, 2  3").unwrap(), [1, 2, 3]);
        assert!(parse_ids("").is_err());
        assert!(parse_ids("1,-2").is_err());
        assert_eq!(mean(&[]), None);
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
    }

    fn timed_step(mode: PpPayloadMode) -> TwoRankStep {
        let mut rank0 = StepTiming {
            stage_inputs_seconds: 0.001,
            host_enqueue_seconds: 0.003,
            gpu_seconds: 0.020,
            output_download_seconds: 0.002,
            ..StepTiming::default()
        };
        // Unit PP stage breakdown: parts sum to stage_inputs_seconds.
        rank0.stage.embed_seconds = 0.0002;
        rank0.ple.ids_seconds = 0.0001;
        rank0.stage.ple_prefetch_seconds = 0.00005;
        rank0.ple.gather_seconds = 0.0003;
        rank0.ple.dequant_seconds = 0.00005;
        rank0.ple.upload_seconds = 0.00005;
        rank0.stage.qsa_seconds = 0.0001;
        rank0.stage.uploads_seconds = 0.0001;
        rank0.stage.other_seconds = 0.00005;
        let rank1 = StepTiming {
            stage_inputs_seconds: 0.0015,
            host_enqueue_seconds: 0.004,
            gpu_seconds: 0.022,
            output_download_seconds: 0.0005,
            ..StepTiming::default()
        };
        TwoRankStep {
            next_token: 7,
            argmax: vec![7],
            multi_bf16: Vec::new(),
            margins: Vec::new(),
            rank0,
            rank1,
            rank0_wall_seconds: 0.025,
            rank1_wall_seconds: 0.027,
            payload_mode: mode,
            phases_timed: true,
            peer_enqueue_seconds: 0.0002,
            peer_copy_gpu_seconds: Some(0.0004),
            accept_seconds: 0.0001,
            commit_rank0_seconds: 0.0003,
            commit_rank1_seconds: 0.0006,
        }
    }

    #[test]
    fn phase_json_shape_distinguishes_payload_modes() {
        let peer = step_json("spec", 5, 0.06, &timed_step(PpPayloadMode::Peer));
        assert_eq!(peer["payload_mode"], "peer");
        let phases = &peer["phases"];
        assert_eq!(phases["payload_mode"], "peer");
        assert_eq!(phases["rank0_gpu_ms"], 20.0);
        assert_eq!(phases["rank0_enqueue_ms"], 2.0);
        assert_eq!(phases["peer_copy_gpu_ms"], 0.4);
        assert!(phases["peer_enqueue_ms"].is_number());
        assert!(phases["payload_download_ms"].is_null());
        assert_eq!(phases["argmax_download_ms"], 0.5);
        assert_eq!(phases["commit_rank1_ms"], 0.6);
        // Stage detail (Unit PP): every named part present, in ms.
        let detail = &phases["rank0_stage_detail"];
        assert_eq!(detail["embed_ms"], 0.2);
        assert_eq!(detail["ple_ids_ms"], 0.1);
        assert_eq!(detail["ple_gather_ms"], 0.3);
        assert_eq!(detail["ple_dequant_ms"], 0.05);
        assert!(detail["fence_ms"].is_null());
        assert_eq!(detail["other_ms"], 0.05);
        assert!(phases["rank1_stage_detail"]["qsa_ms"].is_number());
        // Peer transfer reports the copy's GPU time when phase-timed.
        assert_eq!(peer["transfer_ms"], 0.4);

        let host = step_json("spec", 5, 0.06, &timed_step(PpPayloadMode::Host));
        assert_eq!(host["phases"]["payload_download_ms"], 2.0);
        assert!(host["phases"]["peer_enqueue_ms"].is_null());
        // Host transfer keeps its old definition: D2H + rank-1 staging.
        assert_eq!(host["transfer_ms"], 3.5);

        let mut untimed = timed_step(PpPayloadMode::Peer);
        untimed.phases_timed = false;
        assert!(step_json("spec", 5, 0.06, &untimed)["phases"].is_null());

        let summary = phase_summary(&[peer, host]);
        assert_eq!(summary["rank0_gpu_ms"], 20.0);
        assert_eq!(summary["peer_copy_gpu_ms"], 0.4);
        assert_eq!(summary["rank0_stage_detail"]["ple_gather_ms"], 0.3);
        assert_eq!(summary["rank0_stage_detail"]["embed_ms"], 0.2);
        assert!(phase_summary(&[]).is_null());
    }

    #[test]
    fn draft_vocab_file_parses_truncates_and_rejects_bad_lists() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-generate-draft-vocab-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ids.json");
        std::fs::write(&file, "[248046, 11, 7, 42, 1000]").unwrap();
        let whole = load_draft_vocab(&file, None).unwrap();
        assert_eq!(whole.ids(), [248046, 11, 7, 42, 1000]);
        // Size keeps the first (most frequent) ids, in file order.
        let sized = load_draft_vocab(&file, Some(3)).unwrap();
        assert_eq!(sized.ids(), [248046, 11, 7]);
        assert!(load_draft_vocab(&file, Some(6)).is_err(), "size above file");
        std::fs::write(&file, "[3, 7, 11, 248046]").unwrap();
        assert!(
            load_draft_vocab(&file, None).is_ok(),
            "whole id-sorted file"
        );
        assert!(
            load_draft_vocab(&file, Some(2)).is_err(),
            "truncating an id-sorted file"
        );
        std::fs::write(&file, "[1, 2, 2]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "duplicate id");
        std::fs::write(&file, "[1, -5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "negative id");
        std::fs::write(&file, "{\"ids\": [1]}").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "not a list");
        std::fs::write(&file, "[1.5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "non-integer id");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eos_stops_on_the_union_of_both_checkpoint_configs() {
        let config = json!({"text_config": {"eos_token_id": 248044}});
        let generation = json!({"eos_token_id": [248046, 248044]});
        assert_eq!(
            eos_ids_from_configs(&config, Some(&generation)),
            [248044, 248046]
        );
        assert_eq!(eos_ids_from_configs(&config, None), [248044]);
    }
}
