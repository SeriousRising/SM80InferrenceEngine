#![recursion_limit = "256"]

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{Value, json};
use sm80_runtime::executor::StepTiming;
use sm80_runtime::executor::dspark::{DSPARK_NUM_TAPS, DSparkDraftRequest, verify_dspark_greedy};
use sm80_runtime::executor::generate::{PpPayloadMode, TwoRankStep};
use sm80_runtime::executor::inkling2::{
    HIDDEN_SIZE as INKLING2_HIDDEN_SIZE, Inkling2StepRequest, TOPK_CANDIDATES,
    VOCAB_SIZE as INKLING2_VOCAB_SIZE,
};
use sm80_runtime::executor::mtp::draft_next_round_with_hook;
use sm80_runtime::serve::PersistentTokenizer;
use sm80_runtime::serve::engine::{ENGINE_USAGE, EngineConfig, eos_ids, load_engine};
use sm80_runtime::serve::inkling2_engine::{inkling2_margin_from_topk, load_inkling2_engine};
use sm80_runtime::serve::tokenizer::unmark;

struct Arguments {
    record_margins: bool,
    decode_text: bool,
    prompt: Option<String>,
    prompt_ids: Option<Vec<i64>>,
    max_tokens: usize,
    output: PathBuf,
    engine: EngineConfig,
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

fn arguments() -> Result<Option<Arguments>, String> {
    arguments_from(std::env::args().skip(1))
}

fn arguments_from(raw_args: impl IntoIterator<Item = String>) -> Result<Option<Arguments>, String> {
    let mut record_margins = false;
    let mut decode_text = false;
    let mut prompt = None;
    let mut prompt_ids = None;
    let mut max_tokens = 64;
    let mut output = None;
    let mut engine = EngineConfig::default();
    let mut args = raw_args.into_iter();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--help" => {
                println!(
                    "usage: sm80-generate --output FILE (--prompt TEXT | --prompt-ids IDS) [OPTIONS]\n\
                     --prompt TEXT                apply chat template with enable_thinking=false\n\
                     --prompt-ids IDS             pre-templated comma/space-separated ids, or @FILE holding them\n\
                     --decode-text                decode text for Inkling-2 --prompt-ids output\n\
                     --max-tokens N               maximum greedy output tokens (default 64)\n\
                     --record-margins             per-token top-2 logit margins in the report (diagnostic; perturbs timing)\n\
                     Engine flags (shared with sm80-serve):\n{ENGINE_USAGE}"
                );
                return Ok(None);
            }
            "--record-margins" => record_margins = true,
            "--decode-text" => decode_text = true,
            "--prompt" | "--prompt-ids" | "--max-tokens" | "--output" => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {argument}"))?;
                match argument.as_str() {
                    "--prompt" => prompt = Some(value),
                    "--prompt-ids" => {
                        // One argument is capped at 128 KiB by the kernel; a
                        // 100k-token prompt has to come from a file.
                        let text = match value.strip_prefix('@') {
                            Some(path) => std::fs::read_to_string(path)
                                .map_err(|error| format!("{path}: {error}"))?,
                            None => value,
                        };
                        prompt_ids = Some(parse_ids(&text)?)
                    }
                    "--max-tokens" => {
                        max_tokens = value
                            .parse::<usize>()
                            .ok()
                            .filter(|count| *count > 0)
                            .ok_or_else(|| "--max-tokens must be a positive integer".to_owned())?
                    }
                    "--output" => output = Some(PathBuf::from(value)),
                    _ => unreachable!(),
                }
            }
            _ => {
                if !engine.apply(&argument, &mut args)? {
                    return Err(format!("unknown argument {argument}"));
                }
            }
        }
    }
    engine.finish()?;
    if engine.options.mtp_batch_fast {
        return Err(
            "--mtp-batch-fast is only supported by sm80-serve with --max-batch 2 or more (BatchedMtpDrafter)"
                .to_owned(),
        );
    }
    if engine.options.mtp_single_graph {
        return Err(
            "--mtp-single-graph is only supported by sm80-serve with --max-batch 2 or more (BatchedMtpDrafter)"
                .to_owned(),
        );
    }
    if engine.mtp_tree {
        return Err(
            "--mtp-tree is only supported by sm80-serve with --max-batch 2 or more (BatchedMtpBackend)"
                .to_owned(),
        );
    }
    if prompt.is_some() == prompt_ids.is_some() {
        return Err("use exactly one of --prompt or --prompt-ids".to_owned());
    }
    if engine.is_inkling2() {
        engine.require_inkling2_packages()?;
    } else {
        engine.require_packages()?;
    }
    Ok(Some(Arguments {
        record_margins,
        decode_text,
        prompt,
        prompt_ids,
        max_tokens,
        output: output.ok_or_else(|| "--output is required".to_owned())?,
        engine,
    }))
}

/// Invokes the tokenizer helper via its `--serve` stdin/stdout JSON-line
/// protocol so long prompts and long generated token-ID lists never cross the
/// OS `MAX_ARG_STRLEN` (`E2BIG`) command-line argument limit.
fn tokenizer_serve_call(arguments: &Arguments, request: &Value) -> Result<Value, Box<dyn Error>> {
    let checkpoint = arguments
        .engine
        .options
        .host_dir
        .as_ref()
        .ok_or("--checkpoint-dir is required for tokenization and referenced weights")?;
    let mut command = if let Some(path) = &arguments.engine.tokenizer_command {
        Command::new(path)
    } else {
        let mut command = Command::new(&arguments.engine.python);
        command.arg(&arguments.engine.tokenizer_helper);
        command
    };
    let mut child = command
        .arg("--checkpoint-dir")
        .arg(checkpoint)
        .arg("--serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let payload = request.to_string();
    let mut stdin = child.stdin.take().ok_or("tokenizer helper has no stdin")?;
    // Write stdin on a helper thread so large payloads (> pipe buffer) cannot
    // deadlock while wait_with_output drains stdout and stderr.
    let writer = std::thread::spawn(move || -> std::io::Result<()> {
        writeln!(stdin, "{payload}")?;
        stdin.flush()?;
        Ok(())
    });
    let output = child.wait_with_output()?;
    let write_result = writer
        .join()
        .map_err(|_| "tokenizer stdin writer thread panicked")?;
    if !output.status.success() {
        return Err(format!(
            "tokenizer helper failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    write_result?;
    let stdout = String::from_utf8(output.stdout)?;
    let line = stdout
        .lines()
        .find(|line| !line.trim().is_empty())
        .ok_or("tokenizer helper produced no output")?;
    let value: Value = serde_json::from_str(line)?;
    if let Some(error) = value.get("error").and_then(Value::as_str) {
        return Err(format!("tokenizer helper: {error}").into());
    }
    Ok(value)
}

fn tokenizer_decode_ids(arguments: &Arguments, ids: &[i32]) -> Result<String, Box<dyn Error>> {
    let value = tokenizer_serve_call(arguments, &json!({"op": "decode_marked", "ids": ids}))?;
    let marked = value["text"]
        .as_str()
        .ok_or("tokenizer helper returned no text")?
        .to_owned();
    Ok(unmark(marked))
}

fn finalize_report(
    output: &Path,
    mut report: Value,
    decode: Option<Result<String, Box<dyn Error>>>,
) -> Result<(), Box<dyn Error>> {
    let mut decode_error = None;
    match decode {
        Some(Ok(text)) => {
            println!("generated text: {text}");
            report["text"] = json!(text);
        }
        Some(Err(error)) => {
            let message = error.to_string();
            eprintln!("sm80-generate: detokenization failed (report preserved): {message}");
            report["text"] = Value::Null;
            report["detokenize_error"] = json!(message);
            decode_error = Some(error);
        }
        None => {
            report["text"] = Value::Null;
        }
    }
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    std::fs::write(output, bytes)?;
    eprintln!("wrote {}", output.display());
    if let Some(error) = decode_error {
        return Err(error);
    }
    Ok(())
}

fn prompt_ids(arguments: &Arguments, decode_text: bool) -> Result<Vec<i64>, Box<dyn Error>> {
    if let Some(ids) = &arguments.prompt_ids {
        // The helper is first needed for the reply text, after the whole run: fail now instead.
        if decode_text {
            let probe_id = i32::try_from(ids[0])
                .map_err(|_| format!("prompt token id {} overflows i32", ids[0]))?;
            tokenizer_decode_ids(arguments, &[probe_id])?;
        }
        return Ok(ids.clone());
    }
    let prompt = arguments.prompt.as_deref().expect("checked prompt");
    let value = tokenizer_serve_call(
        arguments,
        &json!({
            "op": "encode_chat",
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": null,
            "tools": [],
        }),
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

fn prefill_chunk_token(
    out_argmax: &[i32],
    last_row: usize,
    is_last: bool,
    prefill_last_row_logits: bool,
) -> Option<i32> {
    if is_last || !prefill_last_row_logits {
        Some(out_argmax[last_row])
    } else {
        None
    }
}

fn run_inkling2(arguments: &Arguments) -> Result<(), Box<dyn Error>> {
    let config = &arguments.engine;
    let decode_text =
        !config.inkling_loop_cd_logits || arguments.prompt.is_some() || arguments.decode_text;
    let loop_cd_needs_tokenizer = config.inkling_loop_cd_logits
        && (config.inkling_loop_cd_non_thinking_only
            || config.inkling_loop_cd_preserve_control_tokens);
    if loop_cd_needs_tokenizer && config.options.host_dir.is_none() {
        return Err("LoopCD requires a tokenizer in non-thinking-only or preserve-control-tokens mode. Pass --tokenizer-command with --checkpoint-dir, or use --inkling-loop-cd-all-blocks --inkling-loop-cd-no-preserve-control-tokens with --prompt-ids".into());
    }
    let (inkling2_ids, control_ids) = if loop_cd_needs_tokenizer {
        let mut tokenizer = PersistentTokenizer::new(config.tokenizer_command()?)?;
        config.resolve_inkling_loop_cd_tokens(&mut tokenizer)?
    } else {
        (None, Vec::new())
    };
    let prompt_ids = prompt_ids(arguments, decode_text)?;
    let eos = if config.options.host_dir.is_none() {
        config.eos_id.into_iter().collect()
    } else {
        eos_ids(config)?
    };
    let draft_count = arguments.engine.effective_dspark_drafts();
    let max_context = arguments.engine.max_context();
    let reserve = draft_count.max((2 * draft_count).saturating_sub(2));
    if prompt_ids.len() + arguments.max_tokens + reserve > max_context {
        return Err(format!(
            "prompt ({}) plus max tokens ({}) plus draft reserve ({reserve}) exceeds --max-context {max_context}",
            prompt_ids.len(),
            arguments.max_tokens,
        )
        .into());
    }
    let prompt_i32: Vec<i32> = prompt_ids
        .iter()
        .map(|&id| {
            i32::try_from(id)
                .ok()
                .filter(|&v| v >= 0 && (v as usize) < INKLING2_VOCAB_SIZE)
                .ok_or_else(|| format!("prompt token id {id} outside 0..{INKLING2_VOCAB_SIZE}"))
        })
        .collect::<Result<_, _>>()?;

    let mut loaded = load_inkling2_engine(config, config.device0, 1, true)?;
    if !control_ids.is_empty() {
        loaded
            .executor
            .set_loop_cd_control_token_ids(&control_ids)?;
    }
    let mut in_thinking = false;
    let mut row_active = Vec::new();
    let adaptive = arguments.engine.adaptive_mtp_config();
    let req = loaded.executor.admit()?;
    let slot_idx = req.slot_index();
    if let Some(drafter) = loaded.drafter.as_mut() {
        drafter.admit_slot(slot_idx)?;
    }
    let committed_taps_scratch = if loaded.drafter.is_some() {
        Some(loaded.executor.context().allocate::<u16>(
            loaded.executor.options().max_step_tokens * DSPARK_NUM_TAPS * INKLING2_HIDDEN_SIZE,
        )?)
    } else {
        None
    };

    let mut generated_ids: Vec<i32> = Vec::with_capacity(arguments.max_tokens);
    let mut token_margins: Vec<Value> = Vec::new();
    let mut steps: Vec<Value> = Vec::new();
    let mut prefill_seconds = 0.0_f64;
    let mut draft_seconds = 0.0_f64;
    let mut stopped_on_eos = false;
    let mut drafts: Vec<i32> = Vec::new();
    let mut anchor_embed = vec![0_u16; INKLING2_HIDDEN_SIZE];

    let greedy_only = loaded.executor.options().greedy_argmax_fast && !arguments.record_margins;
    let chunks: Vec<&[i32]> = prompt_i32.chunks(arguments.engine.prefill_chunk).collect();
    let prefill_with_absorb_started = Instant::now();
    for (index, chunk) in chunks.iter().enumerate() {
        let is_last = index + 1 == chunks.len();
        let started = Instant::now();
        let out = loaded.executor.step_prefill_with_emit(
            &[Inkling2StepRequest {
                request: req,
                token_ids: chunk.to_vec(),
            }],
            &[is_last],
            greedy_only,
        )?;
        if let Some(ids) = &inkling2_ids {
            in_thinking = ids.advance_thinking(in_thinking, chunk);
        }
        let elapsed = started.elapsed().as_secs_f64();
        prefill_seconds += elapsed;
        let last_row = chunk.len() - 1;
        let chunk_token = prefill_chunk_token(
            &out.argmax,
            last_row,
            is_last,
            loaded.executor.options().prefill_last_row_logits,
        );

        if let Some(drafter) = loaded.drafter.as_mut() {
            let d_started = Instant::now();
            let taps = loaded
                .executor
                .dspark_taps_device()
                .ok_or("Inkling2Executor did not capture DSpark taps")?;
            drafter.absorb_committed(&[slot_idx], &[0, chunk.len() as i32], taps)?;
            loaded.executor.order_after_dspark_absorb(drafter)?;
            if is_last && arguments.max_tokens > 1 {
                let next_token = chunk_token.expect("final prefill chunk emits a token");
                loaded
                    .executor
                    .embed_normed_host_row(next_token, &mut anchor_embed)?;
                let committed_pos = loaded.executor.committed_position(req)?;
                let mut res = drafter.draft_block(
                    &[DSparkDraftRequest {
                        slot: slot_idx,
                        anchor_token: next_token,
                        anchor_embed_bf16: &anchor_embed,
                        sampling: None,
                        first_draft_position: (committed_pos + 2) as u64,
                    }],
                    draft_count,
                    None,
                    adaptive,
                )?;
                drafts = res.pop().expect("one draft result").tokens;
            }
            draft_seconds += d_started.elapsed().as_secs_f64();
        }

        steps.push(json!({
            "phase": "prefill",
            "input_tokens": chunk.len(),
            "generated_token": chunk_token,
            "wall_ms": milliseconds(elapsed),
        }));

        if is_last {
            let next_token = chunk_token.expect("final prefill chunk emits a token");
            generated_ids.push(next_token);
            if arguments.record_margins {
                let row_logits =
                    &out.topk_logits[last_row * TOPK_CANDIDATES..(last_row + 1) * TOPK_CANDIDATES];
                let row_ids =
                    &out.topk_ids[last_row * TOPK_CANDIDATES..(last_row + 1) * TOPK_CANDIDATES];
                let margin = inkling2_margin_from_topk(row_logits, row_ids);
                token_margins.push(margin_json(next_token, &margin));
            }
            println!("token 0 id={next_token} phase=prefill");
            stopped_on_eos = eos.contains(&i64::from(next_token));
        }
    }
    let prefill_including_absorb_seconds = prefill_with_absorb_started.elapsed().as_secs_f64();

    let mut decode_wall_seconds = Vec::new();
    let mut drafted_counts: Vec<usize> = Vec::new();
    let mut accepted_counts: Vec<usize> = Vec::new();
    let mut emitted_counts: Vec<usize> = Vec::new();

    if let Some(drafter) = loaded.drafter.as_mut() {
        let scratch = committed_taps_scratch
            .as_ref()
            .expect("committed_taps_scratch allocated with drafter");
        while generated_ids.len() < arguments.max_tokens && !stopped_on_eos {
            let anchor = *generated_ids.last().expect("prefill emitted one token");
            let verified_drafts = drafts.clone();
            let round_drafts = verified_drafts.len();
            let mut verify_tokens = Vec::with_capacity(1 + round_drafts);
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&verified_drafts);

            let started = Instant::now();
            let requests = [Inkling2StepRequest {
                request: req,
                token_ids: verify_tokens,
            }];
            let mask = inkling2_ids.as_ref().map(|ids| {
                row_active.clear();
                ids.extend_loop_cd_row_mask(in_thinking, &requests[0].token_ids, &mut row_active);
                row_active.as_slice()
            });
            let v_out =
                loaded
                    .executor
                    .step_verify_with_loop_cd_mask(&requests, mask, greedy_only)?;
            let outcome = verify_dspark_greedy(&verified_drafts, &v_out.argmax, &[])?;
            loaded.executor.commit(&[(req, outcome.accepted)])?;
            if let Some(ids) = &inkling2_ids {
                in_thinking =
                    ids.advance_thinking(in_thinking, &requests[0].token_ids[..=outcome.accepted]);
            }
            let verify_seconds = started.elapsed().as_secs_f64();

            drafted_counts.push(round_drafts);
            accepted_counts.push(outcome.accepted);
            let remaining = arguments.max_tokens - generated_ids.len();
            let mut emitted_now = 0_usize;
            for (offset, &tok) in outcome.emitted.iter().take(remaining).enumerate() {
                generated_ids.push(tok);
                if arguments.record_margins {
                    let row_logits = &v_out.topk_logits
                        [offset * TOPK_CANDIDATES..(offset + 1) * TOPK_CANDIDATES];
                    let row_ids =
                        &v_out.topk_ids[offset * TOPK_CANDIDATES..(offset + 1) * TOPK_CANDIDATES];
                    let margin = inkling2_margin_from_topk(row_logits, row_ids);
                    token_margins.push(margin_json(tok, &margin));
                }
                emitted_now += 1;
                println!(
                    "token {} id={tok} phase=spec accepted={}/{}",
                    generated_ids.len() - 1,
                    outcome.accepted,
                    round_drafts
                );
                if eos.contains(&i64::from(tok)) {
                    stopped_on_eos = true;
                    break;
                }
            }
            emitted_counts.push(emitted_now);

            let mut round_seconds = verify_seconds;
            let mut round_draft_seconds = 0.0_f64;
            if !stopped_on_eos && generated_ids.len() < arguments.max_tokens {
                let d_started = Instant::now();
                let keep = outcome.accepted + 1;
                if keep == 1 + round_drafts {
                    let taps = loaded
                        .executor
                        .dspark_taps_device()
                        .ok_or("Inkling2Executor did not capture DSpark taps")?;
                    drafter.absorb_committed(&[slot_idx], &[0, keep as i32], taps)?;
                } else {
                    loaded
                        .executor
                        .copy_dspark_taps_rows(&[(0, keep)], scratch)?;
                    drafter.absorb_committed(&[slot_idx], &[0, keep as i32], scratch)?;
                }
                loaded.executor.order_after_dspark_absorb(drafter)?;
                loaded
                    .executor
                    .embed_normed_host_row(outcome.bonus, &mut anchor_embed)?;
                let committed_pos = loaded.executor.committed_position(req)?;
                let mut res = drafter.draft_block(
                    &[DSparkDraftRequest {
                        slot: slot_idx,
                        anchor_token: outcome.bonus,
                        anchor_embed_bf16: &anchor_embed,
                        sampling: None,
                        first_draft_position: (committed_pos + 2) as u64,
                    }],
                    draft_count,
                    None,
                    adaptive,
                )?;
                drafts = res.pop().expect("one draft result").tokens;
                round_draft_seconds = d_started.elapsed().as_secs_f64();
                draft_seconds += round_draft_seconds;
                round_seconds += round_draft_seconds;
            }
            decode_wall_seconds.push(round_seconds);
            println!(
                "spec round {} drafted={} accepted={} emitted={} verify_ms={:.3} draft_ms={:.3} round_ms={:.3}",
                accepted_counts.len(),
                round_drafts,
                outcome.accepted,
                outcome.emitted.len(),
                milliseconds(verify_seconds),
                milliseconds(round_draft_seconds),
                milliseconds(round_seconds),
            );
            steps.push(json!({
                "phase": "spec",
                "input_tokens": 1 + round_drafts,
                "generated_token": outcome.bonus,
                "wall_ms": milliseconds(verify_seconds),
                "draft_ms": milliseconds(round_draft_seconds),
                "round_ms": milliseconds(round_seconds),
                "drafts": verified_drafts,
                "drafted": round_drafts,
                "accepted": outcome.accepted,
                "emitted": outcome.emitted,
                "emitted_counted": emitted_now,
            }));
        }
    } else {
        while generated_ids.len() < arguments.max_tokens && !stopped_on_eos {
            let cur = *generated_ids.last().expect("prefill emitted one token");
            let started = Instant::now();
            let requests = [Inkling2StepRequest {
                request: req,
                token_ids: vec![cur],
            }];
            let next_in_thinking = inkling2_ids
                .as_ref()
                .map(|ids| ids.step_in_thinking(in_thinking, cur));
            let mask = next_in_thinking.map(|thinking| [!thinking]);
            let out = loaded.executor.step_with_loop_cd_mask(
                &requests,
                mask.as_ref().map(|mask| mask.as_slice()),
                greedy_only,
            )?;
            if let Some(next) = next_in_thinking {
                in_thinking = next;
            }
            let elapsed = started.elapsed().as_secs_f64();
            decode_wall_seconds.push(elapsed);
            let next_token = out.argmax[0];
            generated_ids.push(next_token);
            if arguments.record_margins {
                let margin = inkling2_margin_from_topk(
                    &out.topk_logits[..TOPK_CANDIDATES],
                    &out.topk_ids[..TOPK_CANDIDATES],
                );
                token_margins.push(margin_json(next_token, &margin));
            }
            stopped_on_eos = eos.contains(&i64::from(next_token));
            println!(
                "token {} id={next_token} wall_ms={:.3}",
                generated_ids.len() - 1,
                milliseconds(elapsed),
            );
            steps.push(json!({
                "phase": "decode",
                "input_tokens": 1,
                "generated_token": next_token,
                "wall_ms": milliseconds(elapsed),
            }));
        }
    }

    if let Some(drafter) = loaded.drafter.as_mut() {
        drafter.release_slot(slot_idx)?;
    }
    loaded.executor.release(req)?;

    let text_ids = generated_ids
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let decode = decode_text.then(|| tokenizer_decode_ids(arguments, &generated_ids));
    println!("generated ids: {text_ids}");
    println!(
        "prefill_ms={:.3} prefill_including_absorb_ms={:.3} decode_mean_ms={} decode_median_ms={}",
        milliseconds(prefill_seconds),
        milliseconds(prefill_including_absorb_seconds),
        mean(&decode_wall_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
        median(&decode_wall_seconds).map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.3}", milliseconds(value))
        ),
    );
    let report = json!({
        "format": "sm80-generation/v1",
        "architecture": "inkling2_loop",
        "loop_cd": config.inkling_loop_cd_logits.then(|| json!({
            "omega": config.inkling_loop_cd_omega,
            "adaptive": config.inkling_loop_cd_adaptive,
            "non_thinking_only": config.inkling_loop_cd_non_thinking_only,
            "preserve_control_tokens": config.inkling_loop_cd_preserve_control_tokens,
        })),
        "device": loaded.device,
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        "margins": if arguments.record_margins { json!(token_margins) } else { Value::Null },
        "text": Value::Null,
        "eos_token_ids": eos,
        "stopped_on_eos": stopped_on_eos,
        "max_tokens": arguments.max_tokens,
        "prefill_ms": milliseconds(prefill_seconds),
        "prefill_including_absorb_ms": milliseconds(prefill_including_absorb_seconds),
        "decode": latency_summary(&decode_wall_seconds),
        "prefill_chunk_tokens": arguments.engine.prefill_chunk,
        "mtp": if draft_count == 0 { Value::Null } else {
            let rounds = accepted_counts.len();
            let emitted: usize = emitted_counts.iter().sum();
            let decode_seconds: f64 = decode_wall_seconds.iter().sum();
            json!({
                "drafter": "inkling2_dspark",
                "drafts_per_round": draft_count,
                "adaptive_mtp": arguments.engine.adaptive_mtp_config().map(|cfg| json!({
                    "threshold": cfg.threshold,
                    "min_drafts": cfg.min_drafts,
                    "min_batch": cfg.min_batch,
                })),
                "draft_vocab": loaded.draft_vocab.as_ref().map(|vocab| json!({
                    "file": arguments.engine.draft_vocab_file.as_ref().map(|path| path.display().to_string()),
                    "ids": vocab.file_len(),
                    "rows": vocab.len(),
                })),
                "rounds": rounds,
                "drafted_counts": drafted_counts,
                "accepted_counts": accepted_counts,
                "emitted_counts": emitted_counts,
                "mean_drafted_per_round": (rounds > 0).then(|| {
                    drafted_counts.iter().sum::<usize>() as f64 / rounds as f64
                }),
                "mean_accepted_drafts": (rounds > 0).then(|| {
                    accepted_counts.iter().sum::<usize>() as f64 / rounds as f64
                }),
                "mean_emitted_per_round": (rounds > 0).then(|| emitted as f64 / rounds as f64),
                "decode_tokens_per_second": (decode_seconds > 0.0)
                    .then(|| emitted as f64 / decode_seconds),
                "mean_round_ms": mean(&decode_wall_seconds).map(milliseconds),
                "median_round_ms": median(&decode_wall_seconds).map(milliseconds),
                "draft_wall_ms_total_including_prefill_absorb": milliseconds(draft_seconds),
            })
        },
        "steps": steps,
    });
    finalize_report(&arguments.output, report, decode)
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
    if arguments.engine.is_inkling2() {
        return run_inkling2(&arguments);
    }
    let prompt_ids = prompt_ids(&arguments, true)?;
    let eos = eos_ids(&arguments.engine)?;
    let mtp = arguments.engine.c1_effective_mtp();
    // MTP verify/draft steps also touch up to `mtp` speculative positions
    // past the last emitted token, so reserve them in the context too.
    if let Some(max_context) = arguments.engine.options.max_context
        && prompt_ids.len() + arguments.max_tokens + mtp > max_context
    {
        return Err(format!(
            "prompt ({}) plus max tokens ({}) plus drafts ({}) exceeds --max-context {max_context}",
            prompt_ids.len(),
            arguments.max_tokens,
            mtp
        )
        .into());
    }

    // Shared with sm80-serve (serve::engine::load_engine): ranks, drafter,
    // draft vocabulary/head, and the PP payload path load in the same order.
    let mut contexts = sm80_runtime::serve::engine::EngineContexts::default();
    let loaded = load_engine(&mut contexts, &arguments.engine, arguments.record_margins)?;
    let mut generator = loaded.generator;
    let mut drafter = loaded.drafter;
    let draft_vocab = loaded.draft_vocab;
    let draft_head_additional_device_bytes = loaded.draft_head_additional_device_bytes;
    let payload_mode = loaded.payload_mode;
    let peer_access = loaded.peer_access;

    let mut generated_ids = Vec::with_capacity(arguments.max_tokens);
    // Aligned with generated_ids when --record-margins (docs/mtp.md).
    let mut token_margins: Vec<Value> = Vec::new();
    let mut steps = Vec::new();
    let mut prefill_seconds = 0.0;
    let mut stopped_on_eos = false;
    // MTP: drafts for the first decode round, produced by the last chunk.
    let mut drafts: Vec<i32> = Vec::new();
    let mut draft_seconds = 0.0f64;
    let chunks: Vec<&[i64]> = prompt_ids.chunks(arguments.engine.prefill_chunk).collect();
    let prefill_with_absorb_started = Instant::now();
    if arguments.engine.pp_overlap_prefill {
        let prefill = generator.run_prefill_overlap(
            &prompt_ids,
            arguments.engine.prefill_chunk,
            drafter.as_mut(),
            mtp,
            arguments.max_tokens > 1,
        )?;
        drafts = prefill.drafts;
        for (index, chunk) in prefill.chunks.into_iter().enumerate() {
            prefill_seconds += chunk.work_seconds;
            draft_seconds += chunk.absorb_seconds;
            steps.push(step_json(
                "prefill",
                chunks[index].len(),
                chunk.work_seconds,
                &chunk.step,
            ));
            if index + 1 == chunks.len() {
                let step = &chunk.step;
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
    } else {
        for (index, chunk) in chunks.iter().enumerate() {
            let started = Instant::now();
            let step = generator.run_prompt_chunk(chunk.to_vec())?;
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
                    let round = drafter.draft_after_prompt_with_hook(
                        &next_ids,
                        &step.multi_bf16,
                        mtp,
                        &mut |drafts_so_far| {
                            generator
                                .prefetch_rank0_verify(i64::from(step.next_token), drafts_so_far)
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
    }
    let prefill_including_absorb_seconds = prefill_with_absorb_started.elapsed().as_secs_f64();

    let mut decode_wall_seconds = Vec::new();
    let mut decode_rank0_seconds = Vec::new();
    let mut decode_rank1_seconds = Vec::new();
    let mut decode_transfer_seconds = Vec::new();
    let mut decode_warmup_seconds = Vec::new();
    let mut decode_steady_seconds = Vec::new();
    // MTP speculative rounds (docs/mtp.md); the plain loop below runs when off.
    let mut drafted_counts: Vec<usize> = Vec::new();
    let mut accepted_counts: Vec<usize> = Vec::new();
    let mut emitted_counts: Vec<usize> = Vec::new();
    let mut glue_seconds = 0.0f64;
    if let Some(drafter) = drafter.as_mut() {
        while generated_ids.len() < arguments.max_tokens && !stopped_on_eos {
            let current = i64::from(*generated_ids.last().expect("prefill emits one token"));
            let round_drafts = drafts.len();
            let started = Instant::now();
            let (accepted, step) = generator.verify_round(current, &drafts, Vec::new())?;
            let verify_seconds = started.elapsed().as_secs_f64();
            drafted_counts.push(round_drafts);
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
                    round_drafts
                );
                if eos.contains(&(i64::from(*token))) {
                    stopped_on_eos = true;
                    break;
                }
            }
            emitted_counts.push(emitted_now);
            let mut entry = step_json("spec", 1 + round_drafts, verify_seconds, &step);
            entry["drafts"] = json!(drafts);
            entry["drafted"] = json!(round_drafts);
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
                    mtp,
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
            if arguments.engine.adaptive_mtp {
                println!(
                    "spec round {} drafted={} accepted={} emitted={} verify_ms={:.3} round_ms={:.3}",
                    accepted_counts.len(),
                    round_drafts,
                    accepted.count,
                    accepted.emitted.len(),
                    milliseconds(verify_seconds),
                    milliseconds(round_seconds),
                );
            } else {
                println!(
                    "spec round {} accepted={} emitted={} verify_ms={:.3} round_ms={:.3}",
                    accepted_counts.len(),
                    accepted.count,
                    accepted.emitted.len(),
                    milliseconds(verify_seconds),
                    milliseconds(round_seconds),
                );
            }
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
    let decode = tokenizer_decode_ids(&arguments, &generated_ids);
    println!("generated ids: {text_ids}");
    println!(
        "prefill_ms={:.3} prefill_including_absorb_ms={:.3} decode_mean_ms={} decode_median_ms={}",
        milliseconds(prefill_seconds),
        milliseconds(prefill_including_absorb_seconds),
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
        "text": Value::Null,
        "eos_token_ids": eos,
        "stopped_on_eos": stopped_on_eos,
        "max_tokens": arguments.max_tokens,
        "prefill_ms": milliseconds(prefill_seconds),
        "prefill_including_absorb_ms": milliseconds(prefill_including_absorb_seconds),
        "pp_overlap_prefill": arguments.engine.pp_overlap_prefill,
        "pp_peer_double_buffer": arguments.engine.pp_peer_double_buffer,
        "pp_prefill_async_dma": arguments.engine.pp_prefill_async_dma,
        "pp_split": arguments.engine.pp_split,
        "decode": latency_summary(&decode_wall_seconds),
        "decode_warmup": latency_summary(&decode_warmup_seconds),
        "decode_steady_state": latency_summary(&decode_steady_seconds),
        "decode_rank0": latency_summary(&decode_rank0_seconds),
        "decode_rank1": latency_summary(&decode_rank1_seconds),
        "decode_transfer": latency_summary(&decode_transfer_seconds),
        "prefill_chunk_tokens": arguments.engine.prefill_chunk,
        "payload_transfer": if payload_mode == PpPayloadMode::Peer {
            "peer-device-copy"
        } else {
            "pinned-host-staging"
        },
        "payload_mode": payload_mode.as_str(),
        "pp_peer_request": arguments.engine.pp_peer.as_str(),
        "phase_timing": arguments.engine.phase_timing,
        "pp_peer_access": peer_access.map(|access| json!({
            "rank0_to_rank1": access.rank0_to_rank1,
            "rank1_to_rank0": access.rank1_to_rank0,
        })),
        "mtp": if mtp == 0 { Value::Null } else {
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
                "drafts_per_round": mtp,
                "adaptive_mtp": arguments.engine.adaptive_mtp_config().map(|cfg| json!({
                    "threshold": cfg.threshold,
                    "min_drafts": cfg.min_drafts,
                    "min_batch": cfg.min_batch,
                })),
                "draft_head": arguments.engine.options.draft_head.as_str(),
                "verify_head": "bf16",
                "draft_vocab": draft_vocab.as_ref().map(|vocab| json!({
                    "file": arguments.engine.draft_vocab_file.as_ref().map(|path| path.display().to_string()),
                    "ids": vocab.file_len(),
                    "rows": vocab.len(),
                    "device_bytes": vocab.device_bytes(),
                })),
                "draft_head_additional_device_bytes": draft_head_additional_device_bytes,
                "rounds": rounds,
                "drafted_counts": drafted_counts,
                "accepted_counts": accepted_counts,
                "emitted_counts": emitted_counts,
                "mean_drafted_per_round": (rounds > 0).then(|| {
                    drafted_counts.iter().sum::<usize>() as f64 / rounds as f64
                }),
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
    finalize_report(&arguments.output, report, Some(decode))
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
    use sm80_runtime::executor::StepTiming;
    use sm80_runtime::executor::generate::{PpPayloadMode, TwoRankStep};

    use super::{arguments_from, mean, median, parse_ids, phase_summary, step_json};

    #[test]
    fn loop_cd_cli_defaults_and_rejects_invalid_combinations() {
        let parse = |inkling, flags: &[&str]| {
            let mut args = Vec::from([
                "--kernels",
                "kernels",
                "--prompt-ids",
                "1",
                "--output",
                "out.json",
            ]);
            if inkling {
                args.extend(["--package", "inkling2.qep"]);
            } else {
                args.extend([
                    "--rank0-package",
                    "qwen0.qep",
                    "--rank1-package",
                    "qwen1.qep",
                ]);
            }
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let enable = "--inkling-loop-cd-logits";
        let omega = "--inkling-loop-cd-omega";
        let modes = [
            ("--inkling-loop-cd-adaptive", "--inkling-loop-cd-fixed"),
            (
                "--inkling-loop-cd-non-thinking-only",
                "--inkling-loop-cd-all-blocks",
            ),
            (
                "--inkling-loop-cd-preserve-control-tokens",
                "--inkling-loop-cd-no-preserve-control-tokens",
            ),
        ];
        let off = parse(true, &[]).unwrap().unwrap().engine;
        assert!(!off.inkling_loop_cd_logits);
        assert_eq!(off.inkling_loop_cd_omega, 0.0);
        let on = parse(true, &[enable]).unwrap().unwrap().engine;
        assert!(on.inkling_loop_cd_logits);
        assert_eq!(on.inkling_loop_cd_omega, 0.5);
        assert!(
            on.inkling_loop_cd_adaptive
                && on.inkling_loop_cd_non_thinking_only
                && on.inkling_loop_cd_preserve_control_tokens
        );
        let custom = parse(
            true,
            &[omega, "1.25", modes[0].1, modes[1].1, enable, modes[2].1],
        )
        .unwrap()
        .unwrap()
        .engine;
        assert_eq!(custom.inkling_loop_cd_omega, 1.25);
        assert!(
            !custom.inkling_loop_cd_adaptive
                && !custom.inkling_loop_cd_non_thinking_only
                && !custom.inkling_loop_cd_preserve_control_tokens
        );
        assert_eq!(
            parse(true, &[omega, "0", enable])
                .unwrap()
                .unwrap()
                .engine
                .inkling_loop_cd_omega,
            0.0
        );
        for invalid in ["nan", "inf", "-0.01", "2.01", "text"] {
            assert!(
                matches!(parse(true, &[enable, omega, invalid]), Err(e) if e.contains("finite"))
            );
        }
        assert!(matches!(parse(true, &[omega]), Err(e) if e.contains("needs a value")));
        assert!(matches!(parse(true, &[omega, "0"]), Err(e) if e.contains(enable)));
        assert!(
            matches!(parse(false, &[enable]), Err(e) if e.contains("require an Inkling-2 package"))
        );
        assert!(
            matches!(parse(false, &[omega, "1"]), Err(e) if e.contains("require an Inkling-2 package"))
        );
        let qwen = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny.qep");
        assert!(matches!(
            arguments_from(["--prompt-ids", "1", "--output", "out.json", "--kernels", "kernels"].into_iter().chain(["--package", qwen, enable]).map(str::to_owned)),
            Err(e) if e.contains("require an Inkling-2 package")
        ));
        for (positive, negative) in modes {
            for flags in [[enable, positive, negative], [negative, enable, positive]] {
                assert!(matches!(parse(true, &flags), Err(e) if e.contains("conflicts")));
            }
            for flag in [positive, negative] {
                assert!(matches!(parse(true, &[flag]), Err(e) if e.contains(enable)));
                assert!(
                    matches!(parse(false, &[flag]), Err(e) if e.contains("require an Inkling-2 package"))
                );
            }
        }
    }

    #[test]
    fn loop_cd_generation_checks_for_a_tokenizer_before_loading_the_model() {
        let args = arguments_from(
            [
                "--package",
                "inkling2.qep",
                "--kernels",
                "kernels",
                "--prompt-ids",
                "1",
                "--output",
                "out.json",
                "--inkling-loop-cd-logits",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        let error = super::run_inkling2(&args).unwrap_err().to_string();
        assert!(error.contains("--tokenizer-command"));
        assert!(
            error.contains(
                "--inkling-loop-cd-all-blocks --inkling-loop-cd-no-preserve-control-tokens"
            )
        );
    }

    #[test]
    fn inkling2_prompt_ids_startup_decodes_by_default_except_in_loop_cd() {
        let flags = [
            "--package",
            "inkling2.qep",
            "--kernels",
            "kernels",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
            "--checkpoint-dir",
            "/nonexistent",
            "--tokenizer-command",
            "/nonexistent/tokenizer",
            "--eos-id",
            "200006",
            "--max-tokens",
            "1000000",
        ];
        let loop_cd = [
            "--inkling-loop-cd-logits",
            "--inkling-loop-cd-all-blocks",
            "--inkling-loop-cd-no-preserve-control-tokens",
        ];
        let run = |extra: &[&str]| {
            let args = arguments_from(
                flags
                    .into_iter()
                    .chain(extra.iter().copied())
                    .map(str::to_owned),
            )
            .unwrap()
            .unwrap();
            super::run_inkling2(&args).unwrap_err()
        };
        let error = run(&loop_cd).to_string();
        assert!(error.contains("prompt (2) plus max tokens"), "{error}");
        let mut loop_cd_with_decode = loop_cd.to_vec();
        loop_cd_with_decode.push("--decode-text");
        for extra in [&[][..], &loop_cd_with_decode] {
            let error = run(extra);
            assert_eq!(
                error
                    .downcast_ref::<std::io::Error>()
                    .map(std::io::Error::kind),
                Some(std::io::ErrorKind::NotFound),
                "{extra:?}: {error}"
            );
        }
    }

    #[test]
    fn inkling_wave15_flags_default_off_and_validate_dependencies() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root", "--package", "inkling2.qep"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let scalar = "--inkling-skinny-bf16-gemm";
        let m4 = "--inkling-skinny-bf16-m4";
        let tc_reg = "--inkling-skinny-bf16-tc-reg";
        let tc_reg_m4 = "--inkling-skinny-bf16-tc-reg-m4";
        for (flags, expected) in [
            (&[][..], (false, false, false)),
            (&[scalar, m4][..], (true, false, false)),
            (&[tc_reg][..], (false, true, false)),
            (&[scalar, tc_reg, tc_reg_m4][..], (false, true, true)),
        ] {
            let engine = parse(flags).unwrap().unwrap().engine;
            assert_eq!(
                (
                    engine.inkling_skinny_bf16_m4,
                    engine.inkling_skinny_bf16_tc_reg,
                    engine.inkling_skinny_bf16_tc_reg_m4
                ),
                expected,
            );
        }
        assert!(matches!(parse(&[m4]), Err(e) if e.contains(scalar)));
        for flag in [scalar, tc_reg] {
            assert!(matches!(parse(&[flag, tc_reg_m4]), Err(e)
                if e.contains(scalar) && e.contains(tc_reg)));
        }
        for flag in [m4, tc_reg, tc_reg_m4] {
            assert!(matches!(arguments_from([flag.to_owned()]), Err(e)
                if e.contains("require an Inkling-2 package")));
        }
    }

    #[test]
    fn inkling_wave13_flags_are_independent_and_default_off() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root", "--package", "inkling2.qep"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
                .unwrap()
                .unwrap()
                .engine
        };
        let skinny = "--inkling-skinny-bf16-gemm";
        let smallm = "--inkling-attnres-smallm";
        for (flags, expected) in [
            (&[][..], (false, false)),
            (&[skinny][..], (true, false)),
            (&[smallm][..], (false, true)),
            (
                &[skinny, smallm, "--inkling-attnres-vec4"][..],
                (true, true),
            ),
        ] {
            let engine = parse(flags);
            assert_eq!(
                (
                    engine.inkling_skinny_bf16_gemm,
                    engine.inkling_attnres_smallm
                ),
                expected,
            );
        }
        for flag in [skinny, smallm] {
            assert!(super::ENGINE_USAGE.lines().any(|line| {
                line.trim_start().starts_with(flag) && line.contains("default off")
            }));
            assert!(matches!(
                arguments_from([flag.to_owned()]),
                Err(error) if error.contains("require an Inkling-2 package")
            ));
        }
    }

    #[test]
    fn inkling_wave12_flags_default_off_and_validate_prerequisites() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root", "--package", "inkling2.qep"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let base = parse(&[]).unwrap().unwrap().engine;
        assert!(!base.inkling_swa_bm20_split_fast);
        assert!(!base.inkling_global_bm20_fast);
        assert!(!base.inkling_fast_router_m64);

        let swa = "--inkling-swa-bm20-split-fast";
        let global = "--inkling-global-bm20-fast";
        let router = "--inkling-fast-router-m64";
        let bm20 = "--inkling-prefill-bm20";
        let multiwave = "--inkling-bm20-multiwave";
        let swa_fast = "--inkling-swa-splitk-fast";
        let weighted = "--inkling-bm20-weighted";
        let fused_router = "--inkling-moe-fused-router";
        let fast_align = "--inkling-fast-moe-align";
        let swa_tc = "--inkling-swa-bm20-tc";
        let valid = |flags: &[&str]| parse(flags).unwrap().unwrap().engine;
        assert!(valid(&[swa, bm20, swa_fast, multiwave]).inkling_swa_bm20_split_fast);
        assert!(valid(&[global, bm20, weighted]).inkling_global_bm20_fast);
        assert!(valid(&[router, fused_router, fast_align]).inkling_fast_router_m64);

        for (flag, flags) in [
            (swa, &[swa, bm20, multiwave][..]),
            (swa, &[swa, swa_fast]),
            (global, &[global, bm20]),
            (global, &[global, weighted]),
            (router, &[router, fused_router]),
            (router, &[router, fast_align]),
        ] {
            assert!(matches!(
                parse(flags),
                Err(error) if error.contains(&format!("{flag} requires "))
            ));
        }
        assert!(matches!(
            parse(&[swa, bm20, swa_fast]),
            Err(error) if error.starts_with(swa) && error.contains(multiwave)
        ));
        assert!(matches!(
            parse(&[swa, swa_tc, bm20, multiwave, swa_fast]),
            Err(error) if error.contains("conflicts with --inkling-swa-bm20-tc")
        ));
        assert!(matches!(
            parse(&[global, bm20, weighted, "--inkling-prefill-bm80"]),
            Err(error) if error == "--inkling-global-bm20-fast conflicts with --inkling-prefill-bm80"
        ));
    }

    #[test]
    fn inkling_wave11_flags_are_opt_in_and_require_their_backends() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root", "--package", "inkling2.qep"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let base = parse(&[]).unwrap().unwrap().engine;
        assert!(
            !base.inkling_moe_m64 && !base.inkling_attnres_vec4 && !base.inkling_moe_sconv_par8
        );

        let enabled = parse(&[
            "--inkling-moe-m64",
            "--inkling-attnres-vec4",
            "--inkling-moe-sconv-par8",
            "--marlin-moe-fast",
            "--inkling-fused-proj",
            "--inkling-fast-ops",
        ])
        .unwrap()
        .unwrap()
        .engine;
        assert!(
            enabled.inkling_moe_m64
                && enabled.inkling_attnres_vec4
                && enabled.inkling_moe_sconv_par8
        );

        for (flag, backend) in [
            ("--inkling-moe-m64", "--marlin-moe-fast"),
            ("--inkling-moe-sconv-par8", "--inkling-fused-proj"),
        ] {
            let expected = format!("{flag} requires {backend}");
            assert!(matches!(parse(&[flag]), Err(error) if error.contains(&expected)));
        }
        assert!(matches!(
            parse(&["--inkling-moe-sconv-par8", "--inkling-fused-proj"]),
            Err(error) if error.contains("--inkling-moe-sconv-par8 requires --inkling-fast-ops")
        ));
    }

    #[test]
    fn inkling_wave10_flags_parse_with_their_prerequisites() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root", "--package", "inkling2.qep"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let base = parse(&[]).unwrap().unwrap().engine;
        assert!(
            !base.inkling_fast_moe_align
                && !base.inkling_packed_qkv_prep
                && !base.inkling_fast_sconv_v3
        );

        let enabled = parse(&[
            "--inkling-fast-moe-align",
            "--inkling-packed-qkv-prep",
            "--inkling-fast-sconv-v3",
            "--inkling-fast-ops",
            "--inkling-fast-ops-v2",
            "--inkling-fused-proj",
        ])
        .unwrap()
        .unwrap()
        .engine;
        assert!(
            enabled.inkling_fast_moe_align
                && enabled.inkling_packed_qkv_prep
                && enabled.inkling_fast_sconv_v3
        );

        for (flags, message) in [
            (
                &["--inkling-packed-qkv-prep"][..],
                "--inkling-packed-qkv-prep requires --inkling-fused-proj",
            ),
            (
                &["--inkling-fast-sconv-v3", "--inkling-fused-proj"][..],
                "--inkling-fast-sconv-v3 requires --inkling-fast-ops-v2 and --inkling-fused-proj",
            ),
            (
                &[
                    "--inkling-fast-sconv-v3",
                    "--inkling-fast-ops",
                    "--inkling-fast-ops-v2",
                ][..],
                "--inkling-fast-sconv-v3 requires --inkling-fast-ops-v2 and --inkling-fused-proj",
            ),
        ] {
            let error = parse(flags).err().unwrap();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn inkling_wave5_flags_parse_with_their_prerequisites() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let package = ["--package", "inkling2.qep"];
        let base = parse(&package).unwrap().unwrap().engine;
        assert!(
            !base.inkling_fast_ops_v2
                && !base.inkling_prefill_bm80
                && !base.inkling_swa_splitk_fast
                && !base.inkling_batched_mgate
        );
        let flags = [
            "--inkling-fast-ops",
            "--inkling-fast-ops-v2",
            "--inkling-prefill-bm80",
            "--inkling-swa-splitk",
            "--inkling-swa-splitk-fast",
            "--inkling-fused-proj",
            "--inkling-batched-mgate",
        ];
        let enabled = parse(&[&package[..], &flags].concat())
            .unwrap()
            .unwrap()
            .engine;
        assert!(
            enabled.inkling_fast_ops_v2
                && enabled.inkling_prefill_bm80
                && enabled.inkling_swa_splitk_fast
                && enabled.inkling_batched_mgate
        );
        assert!(!enabled.inkling_prefill_bm20);
        for (flags, expected) in [
            (
                &["--inkling-fast-ops-v2"][..],
                "requires --inkling-fast-ops",
            ),
            (
                &["--inkling-swa-splitk-fast"][..],
                "requires --inkling-swa-splitk",
            ),
            (
                &["--inkling-batched-mgate"][..],
                "requires --inkling-fast-ops-v2 and --inkling-fused-proj",
            ),
            (
                &["--inkling-prefill-bm80", "--inkling-prefill-bm5"][..],
                "mutually exclusive",
            ),
            (
                &["--inkling-prefill-bm80", "--prefill-chunk", "1"][..],
                "requires --prefill-chunk greater than 1",
            ),
        ] {
            let error = parse(&[&package[..], flags].concat()).err().unwrap();
            assert!(error.contains(expected), "{error}");
        }
        let qwen = [
            "--rank0-package",
            "rank0.qep",
            "--rank1-package",
            "rank1.qep",
        ];
        let error = parse(&[&qwen[..], &flags].concat()).err().unwrap();
        assert!(error.contains("require an Inkling-2 package"), "{error}");
    }

    #[test]
    fn inkling_wave4_flags_are_opt_in_and_validate_model_and_fused_projection() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels".to_owned(), "kernels_root".to_owned()];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"].map(str::to_owned));
            args.extend(flags.iter().map(|s| (*s).to_owned()));
            arguments_from(args.into_iter())
        };
        let inkling2 = ["--package", "inkling2_target.qep"];
        let baseline = parse(&inkling2).unwrap().unwrap().engine;
        assert!(!baseline.inkling_greedy_argmax);
        assert!(!baseline.inkling_fast_mgate);
        let argmax = ["--inkling-greedy-argmax"];
        let gate = ["--inkling-fast-mgate", "--inkling-fused-proj"];
        let enabled = parse(&[&inkling2[..], &argmax, &gate].concat())
            .unwrap()
            .unwrap()
            .engine;
        assert!(enabled.inkling_greedy_argmax);
        assert!(enabled.inkling_fast_mgate);
        let error = parse(&[&inkling2[..], &gate[..1]].concat()).err().unwrap();
        assert!(
            error.contains("--inkling-fast-mgate requires --inkling-fused-proj"),
            "{error}"
        );

        let qwen = [
            "--rank0-package",
            "rank0.qep",
            "--rank1-package",
            "rank1.qep",
        ];
        for flags in [&argmax[..], &gate[..]] {
            let error = parse(&[&qwen[..], flags].concat()).err().unwrap();
            assert!(error.contains("require an Inkling-2 package"), "{error}");
        }
    }

    #[test]
    fn inkling_wave3_flags_are_opt_in_and_reject_qwen_and_forced_swiglu() {
        let parse = |flags: &[&str]| {
            let mut args: Vec<_> = flags.iter().map(|s| (*s).to_owned()).collect();
            args.extend(["--kernels", "kernels_root"].map(str::to_owned));
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"].map(str::to_owned));
            arguments_from(args.into_iter())
        };
        let base = ["--package", "inkling2_target.qep"];
        let base_config = parse(&base).unwrap().unwrap().engine;
        assert!(!base_config.inkling_moe_fused_swiglu);
        assert!(!base_config.inkling_moe_fused_router);
        assert!(!base_config.inkling_swa_splitk);

        let flags = [
            "--inkling-moe-fused-swiglu",
            "--inkling-moe-fused-router",
            "--inkling-swa-splitk",
        ];
        let valid = [
            base.as_slice(),
            &flags,
            &[
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "auto",
                "--inkling-prefill-bm20",
                "--inkling-verify-bm5",
                "--dspark-package",
                "draft.qep",
                "--dspark-drafts",
                "3",
            ],
        ]
        .concat();
        let enabled = parse(&valid).unwrap().unwrap().engine;
        assert!(enabled.inkling_moe_fused_swiglu);
        assert!(enabled.inkling_moe_fused_router);
        assert!(enabled.inkling_swa_splitk);
        assert!(
            parse(&[
                "--package",
                "inkling2_target.qep",
                "--marlin-moe-fast",
                "--qwen-moe-fused-swiglu",
            ])
            .err()
            .unwrap()
            .contains("--inkling-moe-fused-swiglu")
        );
        let qwen_fused = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--qsa-kernels",
            "qsa",
            "--checkpoint-dir",
            "ckpt",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-fused-swiglu",
        ])
        .unwrap()
        .unwrap()
        .engine;
        assert!(qwen_fused.options.qwen_moe_fused_swiglu);
        for (args, expected) in [
            (&[flags[0]][..], "requires --marlin-moe-fast"),
            (
                &[
                    flags[0],
                    "--marlin-moe-fast",
                    "--marlin-moe-fast-config",
                    "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
                ][..],
                "requires --marlin-moe-fast-config auto",
            ),
        ] {
            let error = parse(&[base.as_slice(), args].concat()).err().unwrap();
            assert!(error.contains(expected), "{error}");
        }
        for flag in flags {
            let error = parse(&[
                "--rank0-package",
                "rank0.qep",
                "--rank1-package",
                "rank1.qep",
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                flag,
            ])
            .err()
            .unwrap();
            assert!(error.contains("require an Inkling-2 package"), "{error}");
        }
    }

    #[test]
    fn wave9_flags_are_opt_in_and_validate_prerequisites() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let package = ["--package", "inkling2.qep"];
        let flags = [
            "--inkling-swa-bm20-tc",
            "--inkling-fast-attn-merge",
            "--inkling-mgate-vec4",
            "--inkling-autotune-cublaslt",
        ];
        let enabled = |options: &sm80_runtime::serve::engine::EngineConfig| {
            [
                options.inkling_swa_bm20_tc,
                options.inkling_fast_attn_merge,
                options.inkling_mgate_vec4,
                options.inkling_autotune_cublaslt,
            ]
        };
        assert_eq!(
            enabled(&parse(&package).unwrap().unwrap().engine),
            [false; 4]
        );
        for (idx, (flag, prerequisite)) in flags
            .into_iter()
            .zip([
                &["--inkling-prefill-bm20"][..],
                &[],
                &["--inkling-fast-ops"],
                &["--gemm", "cublas"],
            ])
            .enumerate()
        {
            let error = parse(&[
                "--rank0-package",
                "rank0.qep",
                "--rank1-package",
                "rank1.qep",
                flag,
            ])
            .err()
            .unwrap();
            assert!(error.contains("require an Inkling-2 package"), "{error}");
            if !prerequisite.is_empty() {
                let error = parse(&[package.as_slice(), &[flag]].concat())
                    .err()
                    .unwrap();
                let requirement = prerequisite.join(" ");
                assert!(
                    error.contains(&format!("{flag} requires {requirement}")),
                    "{error}"
                );
            }
            let args = [package.as_slice(), &[flag], prerequisite].concat();
            let mut expected = [false; 4];
            expected[idx] = true;
            assert_eq!(enabled(&parse(&args).unwrap().unwrap().engine), expected);
        }
    }

    #[test]
    fn wave8_flags_parse_and_require_an_inkling_package() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--kernels", "kernels_root"];
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"]);
            args.extend_from_slice(flags);
            arguments_from(args.into_iter().map(str::to_owned))
        };
        let package = ["--package", "inkling2.qep"];
        let flags = [
            "--inkling-bm20-weighted",
            "--inkling-fused-moe-sconv-v2",
            "--inkling-attnres-v3",
        ];
        let enabled = |options: &sm80_runtime::serve::engine::EngineConfig| {
            [
                options.inkling_bm20_weighted,
                options.inkling_fused_moe_sconv_v2,
                options.inkling_attnres_v3,
            ]
        };
        assert_eq!(
            enabled(&parse(&package).unwrap().unwrap().engine),
            [false; 3]
        );
        let configured = [
            package.as_slice(),
            &["--inkling-prefill-bm20", "--inkling-fast-ops"],
            &flags,
        ]
        .concat();
        assert_eq!(
            enabled(&parse(&configured).unwrap().unwrap().engine),
            [true; 3]
        );
        for flag in flags {
            let error = parse(&[
                "--rank0-package",
                "rank0.qep",
                "--rank1-package",
                "rank1.qep",
                flag,
            ])
            .err()
            .unwrap();
            assert!(error.contains("require an Inkling-2 package"), "{error}");
        }
    }

    #[test]
    fn rejects_inactive_or_conflicting_inkling_flags() {
        for (flags, expected) in [
            ("--inkling-verify-bm5", "--inkling-verify-bm5 requires"),
            (
                "--inkling-verify-bm5 --dspark-drafts 3",
                "--inkling-verify-bm5 requires",
            ),
            (
                "--inkling-verify-bm5 --dspark-package draft.qep --dspark-drafts 0",
                "--inkling-verify-bm5 requires",
            ),
            (
                "--inkling-prefill-bm5 --prefill-chunk 1",
                "--inkling-prefill-bm5 requires",
            ),
            (
                "--inkling-prefill-bm20 --prefill-chunk 1",
                "--inkling-prefill-bm20 requires",
            ),
            (
                "--inkling-moe-m16 --marlin-moe-fast --marlin-moe-fast-config \
                 marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--inkling-moe-m16 cannot be combined",
            ),
        ] {
            let mut args = vec![
                "--package",
                "inkling2_target.qep",
                "--kernels",
                "kernels_root",
                "--prompt-ids",
                "1,2",
                "--output",
                "out.json",
            ];
            args.extend(flags.split_ascii_whitespace());
            let err = arguments_from(args.into_iter().map(str::to_owned))
                .err()
                .expect("invalid flag combination");
            assert!(err.contains(expected), "{err}");
        }
    }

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
    fn generate_cli_parses_inkling2_and_preserves_qwen() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));

        // Inkling-2 single-GPU package + DSpark k=7 + kernel dirs + record margins.
        let ink = parse(&[
            "--package",
            "inkling2_target.qep",
            "--dspark-package",
            "dspark.qep",
            "--dspark-drafts",
            "7",
            "--marlin-kernels",
            "marlin",
            "--inkling-moe-kernels",
            "moe",
            "--inkling-attn-kernels",
            "attn",
            "--inkling-ops-kernels",
            "ops",
            "--prompt-ids",
            "1,2,3",
            "--max-tokens",
            "32",
            "--record-margins",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(ink.engine.is_inkling2());
        assert_eq!(ink.engine.effective_dspark_drafts(), 7);
        assert!(ink.record_margins);
        assert_eq!(ink.max_tokens, 32);

        // Inkling-2 with --dspark-drafts 0 (greedy target-only decode) and --kernels root.
        let ink0 = parse(&[
            "--package",
            "inkling2_target.qep",
            "--kernels",
            "kernels_root",
            "--dspark-drafts",
            "0",
            "--prompt-ids",
            "10,20",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(ink0.engine.is_inkling2());
        assert_eq!(ink0.engine.effective_dspark_drafts(), 0);

        // --dspark-drafts 8 rejected.
        assert!(
            parse(&[
                "--package",
                "inkling2_target.qep",
                "--kernels",
                "kernels_root",
                "--dspark-package",
                "dspark.qep",
                "--dspark-drafts",
                "8",
                "--prompt-ids",
                "1",
                "--output",
                "out.json",
            ])
            .is_err()
        );

        // Qwen 2-rank CLI preserved; --mtp 5 still rejected.
        let qwen = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(!qwen.engine.is_inkling2());
        assert_eq!(qwen.engine.mtp, 4);

        let qwen_k7 = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--mtp",
            "7",
            "--mtp-package",
            "mtp.qep",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(!qwen_k7.engine.is_inkling2());
        assert_eq!(qwen_k7.engine.mtp, 7);
        assert_eq!(qwen_k7.engine.options.max_decode_tokens, Some(8));

        let err = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--mtp",
            "8",
            "--mtp-package",
            "mtp.qep",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("--mtp must be in 1..=7"), "{err}");

        let wave2 = parse(&[
            "--package",
            "inkling2_target.qep",
            "--kernels",
            "kernels_root",
            "--dspark-package",
            "dspark.qep",
            "--dspark-drafts",
            "3",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
            "--marlin-moe-fast",
            "--inkling-fast-ops",
            "--inkling-prefill-bm20",
            "--inkling-verify-bm5",
            "--inkling-moe-e128",
            "--inkling-moe-m16",
            "--dspark-fast-draft",
        ])
        .unwrap()
        .unwrap();
        assert!(wave2.engine.inkling_fast_ops);
        assert!(wave2.engine.inkling_prefill_bm20);
        assert!(wave2.engine.inkling_verify_bm5);
        assert!(wave2.engine.inkling_moe_e128);
        assert!(wave2.engine.inkling_moe_m16);
        assert!(wave2.engine.dspark_fast_draft);

        // Unit IK4 hill-climb flags parse cleanly in sm80-generate too.
        let ink_fast = parse(&[
            "--package",
            "inkling2_target.qep",
            "--kernels",
            "kernels_root",
            "--dspark-package",
            "dspark.qep",
            "--dspark-drafts",
            "3",
            "--cuda-graph",
            "--inkling-full-graphs",
            "--inkling-marlin-l1",
            "--inkling-fused-proj",
            "--inkling-prefill-bm5",
            "--inkling-prefill-last-logits",
            "--dspark-cuda-graph",
            "--dspark-fold-cache",
            "/tmp/fold-cache",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(ink_fast.engine.inkling_full_graphs);
        assert!(ink_fast.engine.inkling_marlin_l1);
        assert!(ink_fast.engine.inkling_fused_proj);
        assert!(ink_fast.engine.inkling_prefill_bm5);
        assert!(ink_fast.engine.inkling_prefill_last_logits);
        assert!(ink_fast.engine.dspark_cuda_graph);
        assert_eq!(
            ink_fast.engine.dspark_fold_cache.as_deref(),
            Some(std::path::Path::new("/tmp/fold-cache"))
        );
    }

    #[test]
    fn prefill_chunk_receipt_preserves_default_prediction_and_marks_skipped_logits_null() {
        assert_eq!(
            super::prefill_chunk_token(&[11, 77], 1, false, false),
            Some(77)
        );
        assert_eq!(super::prefill_chunk_token(&[0, 0], 1, false, true), None);
        assert_eq!(
            super::prefill_chunk_token(&[0, 42], 1, true, true),
            Some(42)
        );
        assert_eq!(
            super::prefill_chunk_token(&[11, 42], 1, true, false),
            Some(42)
        );
    }

    #[test]
    fn pp_peer_double_buffer_cli_defaults_off_and_validates() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));
        let base = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(!base.engine.pp_peer_double_buffer);

        let enabled = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
            "--pp-overlap-prefill",
            "--pp-peer",
            "on",
            "--pp-peer-double-buffer",
        ])
        .unwrap()
        .unwrap();
        assert!(enabled.engine.pp_peer_double_buffer);

        assert!(
            parse(&[
                "--rank0-package",
                "r0.qep",
                "--rank1-package",
                "r1.qep",
                "--kernels",
                "kernels_root",
                "--prompt-ids",
                "1,2",
                "--output",
                "out.json",
                "--pp-peer-double-buffer",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--rank0-package",
                "r0.qep",
                "--rank1-package",
                "r1.qep",
                "--kernels",
                "kernels_root",
                "--prompt-ids",
                "1,2",
                "--output",
                "out.json",
                "--pp-overlap-prefill",
                "--pp-peer",
                "off",
                "--pp-peer-double-buffer",
            ])
            .is_err()
        );
    }

    #[test]
    fn pp_prefill_async_dma_cli_defaults_off_and_validates() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));
        let base = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(!base.engine.pp_prefill_async_dma);

        let enabled = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
            "--pp-overlap-prefill",
            "--pp-peer",
            "on",
            "--pp-peer-double-buffer",
            "--pp-prefill-async-dma",
        ])
        .unwrap()
        .unwrap();
        assert!(enabled.engine.pp_prefill_async_dma);

        assert!(
            parse(&[
                "--rank0-package",
                "r0.qep",
                "--rank1-package",
                "r1.qep",
                "--kernels",
                "kernels_root",
                "--prompt-ids",
                "1,2",
                "--output",
                "out.json",
                "--pp-overlap-prefill",
                "--pp-prefill-async-dma",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--rank0-package",
                "r0.qep",
                "--rank1-package",
                "r1.qep",
                "--kernels",
                "kernels_root",
                "--prompt-ids",
                "1,2",
                "--output",
                "out.json",
                "--pp-overlap-prefill",
                "--pp-peer-double-buffer",
                "--pp-peer",
                "off",
                "--pp-prefill-async-dma",
            ])
            .is_err()
        );
    }

    #[test]
    fn mtp_single_graph_is_rejected_on_sm80_generate() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));
        let err = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--mtp-package",
            "mtp.qep",
            "--mtp",
            "4",
            "--kernels",
            "kernels_root",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--draft-head",
            "w8a16",
            "--draft-vocab",
            "vocab.json",
            "--mtp-single-graph",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .err()
        .expect("sm80-generate must reject --mtp-single-graph");
        assert!(err.contains("--mtp-single-graph"), "{err}");

        let ok_fc = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--mtp-package",
            "mtp.qep",
            "--mtp",
            "4",
            "--kernels",
            "kernels_root",
            "--w8a16-backend",
            "marlin",
            "--mtp-fc-w8a16",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(ok_fc.engine.options.mtp_fc_w8a16);
        assert!(!ok_fc.engine.options.mtp_single_graph);
        assert!(!ok_fc.engine.options.mtp_batch_fast);
        assert!(!ok_fc.engine.options.fast_batch_topk);

        let tree_err = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--mtp-package",
            "mtp.qep",
            "--kernels",
            "kernels_root",
            "--mtp",
            "4",
            "--mtp-tree",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--qsa-cuda-select",
            "--prompt",
            "hi",
            "--max-tokens",
            "4",
            "--output",
            "out.json",
        ])
        .err()
        .expect("--mtp-tree must be rejected on sm80-generate");
        assert!(tree_err.contains("--mtp-tree"), "{tree_err}");

        let batch_err = parse(&[
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--mtp-package",
            "mtp.qep",
            "--mtp",
            "4",
            "--kernels",
            "kernels_root",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--draft-head",
            "w8a16",
            "--draft-vocab",
            "vocab.json",
            "--mtp-single-graph",
            "--mtp-batch-fast",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ])
        .err()
        .expect("sm80-generate must reject --mtp-batch-fast");
        assert!(batch_err.contains("--mtp-batch-fast"), "{batch_err}");
    }

    #[test]
    fn wave_q31_qsa_decode_flags_default_off_and_validate() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));
        let base = [
            "--rank0-package",
            "r0.qep",
            "--rank1-package",
            "r1.qep",
            "--kernels",
            "kernels_root",
            "--prompt-ids",
            "1,2",
            "--output",
            "out.json",
        ];

        let default = parse(&base).unwrap().unwrap();
        assert!(!default.engine.options.qsa_scores_cuda_decode);
        assert!(!default.engine.options.qsa_cuda_select_split);

        let mut bad_scores = base.to_vec();
        bad_scores.push("--qsa-scores-cuda-decode");
        assert!(
            parse(&bad_scores)
                .err()
                .unwrap()
                .contains("--qsa-scores-cuda")
        );

        let mut bad_split = base.to_vec();
        bad_split.push("--qsa-cuda-select-split");
        assert!(
            parse(&bad_split)
                .err()
                .unwrap()
                .contains("--qsa-cuda-select")
        );

        let mut ok_both = base.to_vec();
        ok_both.extend([
            "--qsa-scores-cuda",
            "--qsa-scores-cuda-decode",
            "--qsa-cuda-select",
            "--qsa-cuda-select-split",
        ]);
        let parsed = parse(&ok_both).unwrap().unwrap();
        assert!(parsed.engine.options.qsa_scores_cuda);
        assert!(parsed.engine.options.qsa_scores_cuda_decode);
        assert!(parsed.engine.options.qsa_cuda_select);
        assert!(parsed.engine.options.qsa_cuda_select_split);
    }

    #[test]
    fn detokenize_over_25000_ids_via_stdin_avoids_e2big() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-generate-e2big-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let helper = dir.join("fake_tok.py");
        std::fs::write(
            &helper,
            r#"import json, sys
assert "--serve" in sys.argv, f"expected --serve, got {sys.argv}"
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "decode_marked":
        ids = req["ids"]
        print(json.dumps({"text": f"count={len(ids)} first={ids[0]} last={ids[-1]}"}), flush=True)
"#,
        )
        .unwrap();
        let args = arguments_from(
            [
                "--rank0-package",
                "r0.qep",
                "--rank1-package",
                "r1.qep",
                "--kernels",
                "kernels_root",
                "--checkpoint-dir",
                dir.to_str().unwrap(),
                "--python",
                "python3",
                "--tokenizer-helper",
                helper.to_str().unwrap(),
                "--prompt-ids",
                "1,2",
                "--output",
                dir.join("out.json").to_str().unwrap(),
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();

        // 26,000 five-digit token IDs (>155 KiB as CSV) exceeds Linux's 128 KiB MAX_ARG_STRLEN.
        let ids: Vec<i32> = (0..26_000).map(|i| 10_000 + (i % 89_999)).collect();
        let decoded = super::tokenizer_decode_ids(&args, &ids)
            .expect("stdin --serve decode must handle >25,000 token IDs without E2BIG");
        assert_eq!(
            decoded,
            format!("count=26000 first={} last={}", ids[0], ids[25_999])
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finalize_report_preserves_ids_and_timing_when_detokenization_fails() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-generate-report-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fail_path = dir.join("failed_detok.json");
        let base_report = serde_json::json!({
            "format": "sm80-generation/v1",
            "prompt_ids": [1, 2, 3],
            "generated_ids": [10001, 10002, 10003],
            "text": serde_json::Value::Null,
            "prefill_ms": 14.25,
            "decode": {"mean_ms": 3.5, "median_ms": 3.4},
        });
        let err = super::finalize_report(
            &fail_path,
            base_report.clone(),
            Some(Err("simulated tokenizer crash".into())),
        )
        .expect_err("detokenization failure must still return Err after saving report");
        assert!(err.to_string().contains("simulated tokenizer crash"));

        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&fail_path).unwrap()).unwrap();
        assert_eq!(saved["prompt_ids"], serde_json::json!([1, 2, 3]));
        assert_eq!(
            saved["generated_ids"],
            serde_json::json!([10001, 10002, 10003])
        );
        assert_eq!(saved["prefill_ms"], serde_json::json!(14.25));
        assert_eq!(saved["decode"]["mean_ms"], serde_json::json!(3.5));
        assert!(saved["text"].is_null());
        assert_eq!(saved["detokenize_error"], "simulated tokenizer crash");

        let ok_path = dir.join("ok_detok.json");
        super::finalize_report(&ok_path, base_report, Some(Ok("hello world".to_owned())))
            .expect("successful detokenization should return Ok");
        let ok_saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&ok_path).unwrap()).unwrap();
        assert_eq!(ok_saved["text"], "hello world");
        assert!(ok_saved.get("detokenize_error").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
