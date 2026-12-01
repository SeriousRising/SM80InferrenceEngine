#![recursion_limit = "256"]

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{Value, json};
use sm80_runtime::executor::StepTiming;
use sm80_runtime::executor::generate::{PpPayloadMode, TwoRankStep};
use sm80_runtime::executor::mtp::draft_next_round_with_hook;
use sm80_runtime::serve::engine::{ENGINE_USAGE, EngineConfig, eos_ids, load_engine};
use sm80_runtime::serve::tokenizer::unmark;

struct Arguments {
    record_margins: bool,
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
                     --max-tokens N               maximum greedy output tokens (default 64)\n\
                     --record-margins             per-token top-2 logit margins in the report (diagnostic; perturbs timing)\n\
                     Engine flags (shared with sm80-serve):\n{ENGINE_USAGE}"
                );
                return Ok(None);
            }
            "--record-margins" => record_margins = true,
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
    engine.require_packages()?;
    Ok(Some(Arguments {
        record_margins,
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
    fn qwen_fused_swiglu_cli_is_opt_in() {
        let parse = |flags: &[&str]| {
            let mut args: Vec<_> = flags.iter().map(|s| (*s).to_owned()).collect();
            args.extend(["--kernels", "kernels_root"].map(str::to_owned));
            args.extend(["--prompt-ids", "1,2", "--output", "out.json"].map(str::to_owned));
            arguments_from(args.into_iter())
        };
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
    fn generate_cli_parses_qwen_draft_counts() {
        let parse = |args: &[&str]| arguments_from(args.iter().map(|s| (*s).to_owned()));

        // Accept the supported Qwen draft counts.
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
