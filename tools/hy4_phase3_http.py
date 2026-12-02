"""Read-only HTTP replay checks for the sealed grouped and Profile B captures."""

import json
from uuid import UUID

from experiments.hy4.traffic import inventory
from tools import bench_hy4_domains as public

bench = public.bench
read = bench.read_json
require = bench.require


def client_id(workload, call):
    return f"{workload}-r{call['repetition']:02d}-{call['phase']}-l{call['lane']:02d}"


def sampling(call, k):
    body = call["body"]
    require(body["top_k"] == -1 and body["top_p"] == 1, "unexpected frozen sampling width")
    width = 120832 if body["temperature"] else 1
    return {"temperature": body["temperature"], "seed": body["seed"], "top_p": body["top_p"],
            "top_k_resolved": 120832, "target_top_k_effective": width,
            "draft_top_k_effective": width if k else None,
            "repetition_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0,
            "target_penalty_order": "before_top_k", "draft_uses_reply_penalties": False if k else None}


def check_native_sampling(call, k, request):
    expected = sampling(call, k)
    observed = request["sampling_parameters"]
    require(set(observed) == set(expected) and all(observed[key] == value for key, value in expected.items()
            if key != "temperature") and abs(observed["temperature"] - expected["temperature"]) < 1e-7
            and request["reasoning"] is False and request["declared_tools"] == 0,
            "native dry admission resolved a different sampler")


def first_delta(path):
    with path.open("rb") as stream:
        for event in bench.bench_chat.sse_events(stream):
            if event == "[DONE]":
                break
            choices = json.loads(event)["choices"]
            if choices and (content := choices[0]["delta"].get("content")):
                return content
    raise ValueError("missing first text delta")


def timing(sample, result, lane, codec):
    start, first, done = (sample[key] for key in ("send_monotonic_s", "first_content_at", "done_monotonic_s"))
    require(0 < start <= first < done and sample["http_wall_s"] == done - start
            and sample["http_ttft_content_s"] == first - start, "invalid archived client timing")
    count = result["completion_tokens"] - 1
    estimate = count / (done - first) if count else None
    require(sample["http_stream_decode_estimate_tok_s"] == estimate, "stored post-first estimate differs")
    sse = lane / "response.sse"
    delta = first_delta(sse)
    token_text = codec.bpe.decode(result["output_ids"][:1]) if codec else None
    # The pinned engine emits one prefill ID. Byte-level detokenization may hold its first text.
    single = bool(token_text and "\ufffd" not in token_text and token_text == delta) if codec else None
    return {"ttft_first_content_s": first - start, "http_wall_s": done - start,
            "post_first_to_done_s": done - first, "first_content_single_prefill_id_confirmed": single,
            "first_content_fragment": delta, "first_prefill_id_text": token_text,
            "post_first_output_tokens": count if single else None,
            "post_first_output_tokens_per_s": estimate if single else None,
            "historical_stream_decode_estimate_tok_s": estimate}


def request_metrics(call, sample, lane, process, codec):
    instance = process["instance"]
    k = process["frozen"]["k"]
    result, quality = public.check_lane(call, lane, instance["instance_id"])
    prompt = bench.read_json(lane / "prompt.json")
    require(sample["process_epoch"] == instance["process_epoch"]
            and sample["request_sha256"] == call["request_sha256"]
            and sample["prompt_ids_sha256"] == call["prompt_ids_sha256"] == prompt["prompt_ids_sha256"]
            and prompt["input_tokens"] == call["input_tokens"]
            and sample["raw_sse_sha256"] == bench.file_digest(lane / "response.sse")
            and sample["output_ids_sha256"] == bench.ids_digest(result["output_ids"])
            and all(sample[key] == value for key, value in result.items() if key != "first_content_at"),
            "request, live tokenization, stream or process receipt differs")
    trace = sample["trace"]
    rounds = trace["rounds"] if trace is not None else None
    verification = {
        "proposed_ids": sum(len(row["proposed_ids"]) for row in rounds) if rounds is not None else (None if k else 0),
        "accepted_proposals": sum(row["accepted"] for row in rounds) if rounds is not None else (None if k else 0),
        "decode_rounds": len(rounds) if rounds is not None else None,
        "verified_rows": sum(row["verify_rows"] for row in rounds) if rounds is not None else None,
        "target_forward_rows": sum(sum(row["target_forward_rows"]) for row in rounds) if rounds is not None else None,
        "counter_source": "joined_native_rounds" if rounds is not None else ("k0_no_draft" if not k else "observer_off"),
        "hardware_dram_bytes": None, "hardware_l2_bytes": None, "device_kernel_time_s": None,
    }
    return {"request_sha256": call["request_sha256"], "prompt_ids_sha256": call["prompt_ids_sha256"],
            "response_id": result["response_id"], "process_epoch": instance["process_epoch"],
            "domain": call["answer_kind"], "temperature": call["body"]["temperature"],
            "repetition": call["repetition"], "input_tokens": result["prompt_tokens"],
            "cached_tokens": result["cached_tokens"], "completion_tokens": result["completion_tokens"],
            "finish_reason": result["finish_reason"], "semantic_constraints_passed": quality,
            "output_ids_sha256": sample["output_ids_sha256"], "raw_sse_sha256": sample["raw_sse_sha256"],
            "expected_effective_sampling": sampling(call, k) if call["body"].get("top_k") == -1 else None,
            "live_effective_sampling_observed": rounds is not None,
            "verification": verification, **timing(sample, result, lane, codec)}


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def replay_stage(matrix, run, stage, checked, codec):
    leg = run / stage["id"]
    process = bench.read_json(leg / "process.json")
    frozen = process["frozen"]
    routes = stage["mode"] == "routes"
    stop = bench.read_json(leg / "stop.json")
    require(frozen["trace_experts"] is routes and frozen["nvtx"] is False
            and stop["owners_released"] is True,
            "wrong timing scope or worker did not release its owners")
    receipt = bench.read_json(leg / "leg.json")
    require({"progress.jsonl", "process.json", "stop.json", "rig.json", "http/observed-startup.json"}
            <= receipt["sha256"].keys()
            and (not routes or "rounds.jsonl" in receipt["sha256"]),
            "grouped progress or native rounds were not sealed by the leg")
    startup = bench.read_json(leg / "http/observed-startup.json")
    boot = str(UUID(bench.read_json(leg / "rig.json")["boot_id"]))
    epoch_boot, epoch_pid, ticks = process["instance"]["process_epoch"].split("/")
    launch, healthy, released = (startup["launch_monotonic_ns"], startup["first_health_monotonic_ns"],
                                 stop["owners_released_monotonic_ns"])
    require(boot == str(UUID(epoch_boot)) == str(UUID(stop["boot_id"])) and int(epoch_pid) == stop["pid"] > 0
            and ticks.isdecimal() and startup["instance"] == process["instance"] and startup["frozen"] == frozen
            and all(type(t) is int for t in (launch, healthy, released)) and 0 < launch <= healthy < released,
            "grouped process identity, boot or ownership interval differs")
    last_request_end = healthy / 1e9
    progress = iter(jsonl(leg / "progress.jsonl"))
    records = []
    offset = 0
    inv = inventory() if routes else None
    total = sum(len(bench.read_json(matrix.parent / f"bodies/{name}.json")["waves"])
                for name in stage["workloads"])
    native = (leg / "rounds.jsonl").read_bytes() if routes else b""
    for name in stage["workloads"]:
        work = bench.read_json(matrix.parent / f"bodies/{name}.json")
        require(len(work["waves"]) == 6 and work["prefix_entries"] == 0, "wrong cold matrix cell")
        for ((call,),) in work["waves"]:
            rep = call["repetition"]
            wave = leg / name / f"{rep:02d}-single"
            data = bench.read_json(wave / "wave.json")
            sample, = data["samples"]
            require(last_request_end <= sample["send_monotonic_s"] <= sample["done_monotonic_s"] <= released / 1e9,
                    "request falls outside its measured serving interval or overlaps the preceding C1 request")
            last_request_end = sample["done_monotonic_s"]
            require(data["observer"] == ("round-and-router" if routes else "off")
                    and sample["cached_tokens"] == 0, "observer mode or cold cache usage differs")
            if routes:
                path = wave / "rounds.jsonl"
                segment, raw = data["trace_segment"], path.read_bytes()
                end = segment["end_byte"]
                require(offset == segment["start_byte"] and native[offset:end] == raw
                        and bench.sha(raw) == segment["source_segment_sha256"]
                        and segment["incomplete_tail_bytes"] == 0, "native trace ownership or byte boundary differs")
                offset = end
                joined, _ = public.route_matrix.join_wave(inv, [call], [sample], jsonl(path), process)
                require(all(sample[key] == value for key, value in json.loads(json.dumps(joined[0])).items()),
                        "native join differs on replay")
            else:
                require(sample["trace"] is None and data["trace_segment"] is None,
                        "unexpected native trace in an ordinary timing arm")
            row = request_metrics(call, sample, wave / "lane-00", process, codec)
            start, completion = next(progress), next(progress)
            shared = {"stage": stage["id"], "profile": stage["profile"], "k": stage["k"],
                      "index": len(records) + 1, "total": total, "workload": name,
                      "request_sha256": call["request_sha256"], "response_dir": f"{name}/{rep:02d}-single"}
            require(start == {"event": "request_started", **shared}, "request start progress differs")
            if codec is None:
                claims = {key: completion[key] for key in ("first_content_single_prefill_id_confirmed",
                          "first_prefill_id_text", "post_first_output_tokens", "post_first_output_tokens_per_s")}
                text = claims["first_prefill_id_text"]
                single = bool(text and "\ufffd" not in text and row["first_content_fragment"] == text)
                require(claims["first_content_single_prefill_id_confirmed"] is single
                        and claims["post_first_output_tokens"] == (row["completion_tokens"] - 1 if single else None)
                        and claims["post_first_output_tokens_per_s"] == (
                            row["historical_stream_decode_estimate_tok_s"] if single else None),
                        "impossible captured first-ID timing")
                row.update(claims)
            require(completion == {"event": "request_completed", **shared, **row}, "request completion progress differs")
            oracle = checked[(stage["id"], row["request_sha256"])]
            require(row["semantic_constraints_passed"] is oracle["quality_passed"], "public semantic replay differs")
            for key in ("greedy_ids_equal", "greedy_text_equal", "greedy_finish_equal", "greedy_reference_required", "passed"):
                row[key] = oracle[key]
            records.append(row)
    require(offset == len(native) and next(progress, None) is None and len(records) == total == 72,
            "grouped request or native trace coverage differs")
    return records


def leg_rows(out):
    reports = [read(file) for file in sorted(out.glob("*/[0-9][0-9]-*/wave.json"))]
    return sorted((s for report in reports for s in report["samples"]),
                  key=lambda s: (s["workload"], s["repetition"], s["phase"], s["lane"]))


def compare_legs(a, b):
    for out in (a, b):
        for name, sha in read(out / "leg.json")["sha256"].items():
            require(bench.file_digest(out / name) == sha, f"stored leg source changed: {out.name}/{name}")
    pa, pb = (read(x / "process.json") for x in (a, b))
    fa, fb = pa["frozen"], pb["frozen"]
    require(fa["binary_sha256"] == fb["binary_sha256"] and fa["hardware_id"] == fb["hardware_id"],
            "cross-arm ELF or host differs")
    for key in ("checkpoint", "tokenizer", "rope_phase_cache", "fidelity", "strict_q1", "reuse_kv_prefill", "device_ordinals"):
        require(fa[key] == fb[key], f"cross-arm {key} differs")
    require(pa["instance"]["process_epoch"] != pb["instance"]["process_epoch"], "arms share a process epoch")
    rigs = [read(path / "rig.json") for path in (a, b)]
    require(all(rigs[0][key] == rigs[1][key] for key in ("columns", "devices", "environment")),
            "cross-arm rig, power cap or CUDA environment differs")
    lrows, rrows = leg_rows(a), leg_rows(b)
    require(lrows and rrows, "cross-arm comparison needs completed HTTP waves")

    public.route_matrix.cross_arm(lrows, rrows)
    left = [p.relative_to(a) for p in sorted(a.glob("*/[0-9][0-9]-*/wave.json"))]
    right = [p.relative_to(b) for p in sorted(b.glob("*/[0-9][0-9]-*/wave.json"))]
    require(left == right, "cross-arm waves differ")
