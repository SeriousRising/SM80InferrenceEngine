#!/usr/bin/env python3
"""Assemble the partial Hy4 baseline offline from the controller's private archive.

Run from the repository root with --archive-root pointing to the controller's
.local archive and --output baselines/hy4-flash-baseline-cmp170hx.json. Use --check
to verify the checked-in file byte for byte. Source paths are archive-relative.

Use --grouped-run and --profile-b-run to replay archived Phase 3 acquisitions.
Supply --cpu-attempt and its detached SHA-256 to check later independent seals
against existing grouped streams. These options do not issue HTTP requests.
"""

import argparse
import csv
from collections import Counter
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.hy4 import cuda_profile, route_matrix, startup_trace
from tools import bench_hy4 as bench
from tools.hy4_reference_identity import RELEASE_SHARDS_SHA256


CONTROLLER = "50c74e8d5b4dbbd1130a2db86b78d360905856e4"
HILLCLIMB = "hillclimb-hy4"
W17_RELEASE = "window/gates-17/campaign"
GROUPED = "window/grouped-domains-v4"
CPU = "w16-cpu-reference"
W81 = "window/w21-long/physical-81k-from-calibration/receipts/physical-81k-from-calibration-ae6abe479fa0.nijx7G1F"
FROZEN_ELF = "7292a227186d07c69d37c88e4549d1eb3530a4094102464dd883bf346a768418"
# Acquisition directory, bundle and digest of the archive-relative source hashes used by the replay.
PUBLISHED_PROFILE_B = {
    "window/continued-qualification/frozen-b-clock-phase3-b-c1-greedy-k0/phase3-b-c1-greedy-k0-p78z6__9": (
        "window/phase3-b-extended-clock", "122c091f04b55e8b72d83a804dd802c76a9778dc1978fa6dda2f9ae949453b8d"),
    "window/continued-qualification/frozen-b-clock-phase3-b-c1-greedy-k5/phase3-b-c1-greedy-k5-t5hs5oka": (
        "window/phase3-b-extended-clock", "2663c2f4c6b5276d76af52f7647003ec40f2b25e4aec8eeb24371c3f967ba372"),
}
WINDOW_PINS = {
    "16": "99a50fb83b696ab1dcbe692c8224d8208771de5f82b4e5f7dda890fa07d5bdc7",
    "17": "8ecc282dc65adc8ec1bbcc55737742742f48094dcbfb0ff60f4e8b53222a421a",
    "18": "56cd7555de7749f27e6ac213e877fd7e21d406e8342b2bc368523b649860bc55",
    "19": "3b42160782ed3f4c63d959c34560d6b60f1bb06302acd3e0765c5d30e4b6514a",
    "20": "0af2d4b169cca7adbecff9652d2d30657a57ef02a57b210578798e2077fd63b8",
    "21": "1d4dc8d3e283688bd454b651b603684755ccc899c1a9c49f1701eacf693cb7cf",
    "22-fp32-head": "7f79efadc9d1d34ee559e144d0e2cc1f524a821dcf00c0ca95fc6b43fc54ee9c",
    "22-ordered-ihc": "1fefedd5c7b022488aef47559986739a917179fe40af9bccfc3d59f48496034f",
    "22-long-components": "39fa6bbb23230c8d8d03b2b7bebdeb9907be60a17656ada5d070e5a5e828d087",
    "22-moe-components": "69ccc2a6c068dcc739407c3ceaabcac71a748b0689b9783bc9a163db0c61af95",
    "22-index-scores-r3": "43c5a6b35f5b7bb8b9da6f9fda032c8fc2a13a900157c3d4fadbd8595926eb17",
    "22-index-scores-r4": "eace3760d302bc21120fcb45b4b429e6ca28c0a21eea0529899b03627706d078",
}
PLACEHOLDERS = {
    "--listen": "<loopback-address>",
    "--instance-id": "<instance-id>",
    "--checkpoint-dir": "<checkpoint>",
    "--tokenizer-dir": "<tokenizer>",
    "--packs": "<kernel-packs>",
    "--rank0-package": "<rank0-package>",
    "--rank1-package": "<rank1-package>",
    "--dfly2-package": "<draft-package>",
    "--dfly2-cubin": "<draft-cubin>",
    "--hy4-rope-cache": "<rope-phase-cache>",
}
HTTP_FIELDS = ("response_id", "prompt_tokens", "completion_tokens", "cached_tokens", "output_ids",
               "content", "finish_reason")


class Archive:
    def __init__(self, root):
        self.root = root.resolve()
        self.sources = {}

    def read(self, path, pin=None):
        relative = Path(path)
        file = (self.root / relative).resolve()
        bench.require(not relative.is_absolute() and ".." not in relative.parts and file.is_relative_to(self.root),
                      f"source escapes archive: {path}")
        raw = file.read_bytes()
        actual = bench.sha(raw)
        bench.require((pin is None or actual == pin) and self.sources.get(path, actual) == actual,
                      f"archive digest mismatch: {path}")
        self.sources[path] = actual
        return raw

    def load(self, path, pin=None):
        return json.loads(self.read(path, pin))


class Window:
    def __init__(self, archive, number, root=None, name=None, pin=None):
        self.archive = archive
        self.source = f"{HILLCLIMB}/configs/{name or f'parity-{number}'}.json"
        self.receipt = archive.load(self.source, pin or WINDOW_PINS[number])
        self.root = root or f"{HILLCLIMB}/{self.receipt['run']}"

    def read(self, path):
        return self.archive.read(f"{self.root}/{path}", self.receipt["raw_sha256"][path])

    def load(self, path):
        return json.loads(self.read(path))

    def traces(self, path):
        rows = [json.loads(line) for line in self.read(path).splitlines()]
        rows = [row for row in rows if row.get("schema") == "hy4-rounds-v1"]
        by_id = {row["response_id"]: row for row in rows}
        bench.require(len(rows) == len(by_id), f"duplicate completion in {path}")
        return by_id


def public_argv(argv):
    values = ["sm80-serve"]
    previous = None
    for token in argv[1:]:
        if previous in PLACEHOLDERS:
            values.append(PLACEHOLDERS[previous])
        elif "/" in token:
            bench.require(previous and previous.startswith("--"), "unexpected path in service argv")
            values.append(f"<{previous.removeprefix('--')}>")
        else:
            values.append(token)
        previous = token
    return values


def process_record(process, device_timing=None):
    argv, service, instance = (process[key] for key in ("argv", "frozen", "instance"))
    bench.require(argv[1] == "hy4" and "--execute" in argv and "--dry-run" not in argv
                  and service["argv_sha256"] == bench.digest(bench.comparable_argv(argv))
                  and instance["launch_argv_sha256"] == bench.digest(argv[1:]),
                  "archived launch identity disagrees with argv")
    profile = argv[argv.index("--profile") + 1]
    shape = tuple(service[key] for key in ("max_context", "slots", "max_batch"))
    split = bench.launch_split(argv[2:])
    bench.require(bench.launch_shape(argv[2:]) == (service["k"], shape)
                  and shape == bench.PROFILES[profile]
                  and service["checkpoint"] == [bench.MODEL, bench.REVISION]
                  and service["tokenizer"] == [bench.TOKENIZER, bench.TOKENIZER_REV],
                  "archived launch has unexpected model or geometry")
    return {
        "elf_sha256": service["binary_sha256"], "argv_sha256": instance["launch_argv_sha256"],
        "argv": public_argv(argv), "profile": profile, "context_tokens_per_slot": shape[0],
        "slots": shape[1], "scheduler_max_batch": shape[2],
        "rank_layers_half_open": [[0, split], [split, 42]], "device_ordinals": service["device_ordinals"],
        "draft_k": service["k"], "verification_policy": service["verification_policy"],
        "dfly2_arithmetic": service["dfly2_arithmetic"], "manifests": service["manifests"],
        "artifacts": service["artifacts"], "sampler_launch_options": service["sampling_launch_options"],
        "timing_instrumentation": {
            "native_round_trace": service["round_trace"], "expert_route_capture": service["trace_experts"],
            "cuda_profile_every": device_timing, "nvtx_flag": service["nvtx"],
            "nvtx_in_native_trace": service["nvtx"] or "--hy4-cuda-profile" in argv,
        },
    }


def attach_process(result, window, name, leg, *, startup=False, device_timing=None, selectors=None):
    path = f"{leg}/process.json"
    process = window.load(path)
    record = process_record(process, device_timing)
    record["source"] = f"{window.root}/{path}"
    selected = {field: process[field] for field in bench.TARGET_SELECTIONS if field in process}
    if selectors:
        selected.update({field: selection for field, selection in selectors.items() if selection is not None})
    process["archived_selectors"] = selected
    for field, selection in selected.items():
        flag = bench.TARGET_PACK_FLAGS[field][0]
        bench.require(flag in process["argv"], f"archived selector lacks launch flag {flag}")
        record[field] = {k: v for k, v in selection.items() if k != "shapes"}
        if "shapes" in selection:
            record[field]["shape_count"] = len(selection["shapes"])
    if startup:
        scope = f"{leg}/http/observed-startup.json"
        ready = window.load(scope)
        bench.require(ready["instance"] == process["instance"] and ready["frozen"] == process["frozen"],
                      "startup identity differs from serving process")
        seconds = (ready["first_health_monotonic_ns"] - ready["launch_monotonic_ns"]) / 1e9
        bench.require(math.isclose(seconds, ready["ready_seconds"]), "startup clocks disagree")
        native = f"{leg}/startup-trace.jsonl"
        window.read(native)
        root = window.archive.root / window.root
        report = startup_trace.read_trace(root / native, root / scope)
        bench.require(report["source_sha256"] == window.receipt["raw_sha256"][native]
                      and report["external_health"]["source_sha256"] == window.receipt["raw_sha256"][scope],
                      "startup source changed during replay")
        record["startup"] = {
            "first_external_health_seconds": seconds,
            "process_read_bytes": ready["process_io_at_first_external_health"]["read_bytes"],
            "gpu_ordinal_memory_mib_and_power_cap_w": ready["device_index_memory_mib_and_power_cap_w"],
            "source": f"{window.root}/{scope}",
            "native_source": f"{window.root}/{native}",
            "listener_ready_trace_seconds": report["finish"]["listener_ready_ns"] / 1e9,
        }
        cache_path = f"{leg}/file-cache-before.json"
        if cache_path in window.receipt["raw_sha256"]:
            record["startup"]["prelaunch_file_residency_bytes_by_category"] = {
                k: v["resident_bytes"] for k, v in window.load(cache_path)["categories"].items()
            }
    bench.require(name not in result["processes"], "duplicate process key")
    result["processes"][name] = record
    return process


def check_response(parsed, expected):
    bench.require(all(parsed[k] == expected[k] for k in HTTP_FIELDS), "SSE differs from capture record")
    ids = bench.token_ids(parsed["output_ids"])
    bench.require((parsed["finish_reason"] == "stop") == (ids[-1] == route_matrix.EOS)
                  and route_matrix.EOS not in ids[:-1], "finish reason and EOS disagree")


def read_sse(window, path, expected):
    raw = window.read(path)
    bench.require(raw.rstrip().splitlines()[-1] == b"data: [DONE]", f"stream has no terminal event: {path}")
    parsed = bench.stream(io.BytesIO(raw), bench.SERVED_ID)
    check_response(parsed, expected)
    return bench.sha(raw)


def check_request(body, digest, sample, process):
    reasoning = body.get("chat_template_kwargs", {"reasoning_effort": body.get("reasoning_effort")})
    bench.require(bench.sha(bench.wire_bytes(body)) == digest
                  and body["model"] == bench.SERVED_ID and reasoning == {"reasoning_effort": "no_think"},
                  "wire bytes, model or reasoning mode differ")
    instance = process["instance"]["instance_id"]
    prefix = bench.sha(instance.encode())[:24]
    bench.require(re.fullmatch(f"chatcmpl-{prefix}-[0-9]+", sample["response_id"])
                  and len(sample["output_ids"]) == sample["completion_tokens"]
                  and bench.completion_length_ok(sample, body["max_tokens"]), "HTTP response identity or usage differs")


def request_metrics(sample, body, prompt_key, ttft, elapsed, process, trace=None):
    check_request(body, sample["request_sha256"], sample, process)
    ids = bench.ids_digest(sample["output_ids"])
    text = bench.sha(sample["content"].encode())
    params = {"max_tokens": body["max_tokens"], "chat_template_kwargs": {"reasoning_effort": "no_think"}}
    key = bench.reference_key({"prompt_ids_sha256": prompt_key, "parameters": params})
    row = {
        "request_sha256": sample["request_sha256"], "prompt_ids_sha256": prompt_key,
        "reference_key": key, "output_ids_sha256": ids, "reply_utf8_sha256": text,
        "prompt_tokens": sample["prompt_tokens"], "cached_tokens": sample["cached_tokens"],
        "completion_tokens_including_eos": sample["completion_tokens"], "finish_reason": sample["finish_reason"],
        "max_output_tokens": body["max_tokens"], "temperature": body["temperature"], "seed": body["seed"],
        "first_content_seconds": ttft, "http_wall_seconds": elapsed, "native_trace": None,
    }
    if ttft is not None:
        bench.require(0 < ttft <= elapsed < math.inf, "invalid measured HTTP duration")
        row["post_first_content_estimate_tok_s"] = ((sample["completion_tokens"] - 1) / (elapsed - ttft)
                                                   if sample["completion_tokens"] > 1 and elapsed > ttft else None)
        row["end_to_end_tok_s"] = sample["completion_tokens"] / elapsed
        cached = sample["cached_tokens"]
        row["uncached_prompt_to_first_content_tok_s"] = (sample["prompt_tokens"] - cached) / ttft if cached is not None else None
    if trace is not None:
        service, instance = process["frozen"], process["instance"]
        selectors = process["archived_selectors"]
        if selectors:
            artifacts = service["artifacts"].copy()
            for field, selection in selectors.items():
                _, image, selector = bench.TARGET_SELECTIONS[field]
                artifacts[f"{field}/manifest.json"] = selection["manifest_sha256"]
                artifacts[f"{field}/{image}"] = selection["cubin_sha256"]
                if selector is not None:
                    artifacts[f"{field}/{selector}"] = selection[selector]
            service = {**service, **selectors, "artifacts": artifacts}
        _, joined = bench.decode_trace(trace, {**sample, "prompt_ids_sha256": prompt_key},
                                      {"service": service, **instance})
        bench.require(trace["checkpoint_revision"] == bench.REVISION and
                      trace["routing_capture_in_timing"] == service["trace_experts"] and
                      trace["nvtx_enabled"] == (service["nvtx"] or "--hy4-cuda-profile" in process["argv"]),
                      "trace timing or checkpoint differs from process")
        sampler = trace["sampling"]
        bench.require(math.isclose(sampler["temperature"], body["temperature"], abs_tol=1e-7)
                      and sampler["seed"] == body["seed"] and sampler["top_p"] == body["top_p"]
                      and sampler["top_k_resolved"] == bench.VOCAB, "trace sampler differs from frozen request")
        rounds = joined["rounds"]
        lane_ms = math.fsum(r["elapsed_ms"] for r in rounds) if rounds and all(
            r["elapsed_ms"] is not None for r in rounds) else None
        row["native_trace"] = {
            "timing_scope": trace["timing_scope"], "sampler": sampler, "rounds": len(rounds),
            "proposed": sum(r["proposed"] for r in rounds), "accepted": sum(r["accepted"] for r in rounds),
            "target_forward_widths": dict(sorted(Counter(
                width for r in rounds for width in (r["target_forward_rows"] or [])
            ).items())), "singleton_lane_round_ms": lane_ms,
            "decode_emitted_tokens": sum(r["emitted"] for r in rounds),
            "traced_decode_tok_s": 1000 * sum(r["emitted"] for r in rounds) / lane_ms if lane_ms else None,
            "mean_distinct_experts_across_rounds": joined["mean_E_eff"],
        }
    return row


def distribution(values):
    return ({"count": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}
            if values else None)


def observation(result, name, process, workload, samples, sources, **extra):
    bench.require(name not in result["observations"] and samples, "empty or duplicate observation")
    metrics = {}
    for field in ("first_content_seconds", "http_wall_seconds", "end_to_end_tok_s",
                  "post_first_content_estimate_tok_s", "uncached_prompt_to_first_content_tok_s"):
        values = [row[field] for row in samples if row.get(field) is not None]
        metrics[field] = distribution(values)
    trace_rates = [(row["native_trace"] or {}).get("traced_decode_tok_s") for row in samples]
    result["observations"][name] = {
        "process": process, "workload": workload, "requests": len(samples), "samples": samples,
        "http_distributions": metrics,
        "traced_decode_tok_s": distribution([rate for rate in trace_rates if rate is not None]),
        "sources": sources, **extra,
    }


def cold_short(result, window, name, leg, process, kind):
    directory = f"{leg}/short"
    summary_path = f"{directory}/summary.json"
    summary = window.load(summary_path)
    barrier = window.load(f"{directory}/barrier.json")
    trace_path = f"{directory}/rounds.jsonl"
    plan_path = f"{directory}/plan.json"
    root = window.root
    raw_trace = window.archive.read(f"{root}/{trace_path}", summary["trace_sha256"])
    plan = window.archive.load(f"{root}/{plan_path}", summary["plan_sha256"])
    trace_rows = [json.loads(line) for line in raw_trace.splitlines()]
    traces = {row["response_id"]: row for row in trace_rows}
    bench.require(len(trace_rows) == len(traces) == len(plan["requests"]), "short plan and native trace counts differ")
    rows, residence = [], []
    for entry in summary["lanes"]:
        lane = entry["lane"]
        lane_path = f"{directory}/lane-{lane:02d}"
        captured = window.load(f"{lane_path}.json")
        stream = captured["response"]
        expected = plan["requests"][lane]
        bench.require(expected["body"] == captured["request"] and
                      expected["request_sha256"] == captured["request_sha256"] and
                      expected["prompt_ids_sha256"] == captured["prompt_ids_sha256"] and
                      expected["expected_answer"] == captured["expected"] and
                      expected["input_tokens"] == stream["prompt_tokens"], "short lane differs from frozen plan")
        raw_sha = read_sse(window, f"{lane_path}.sse", stream)
        bench.require(entry["stream_sha256"] == raw_sha and
                      captured["prompt_ids_sha256"] == bench.ids_digest(captured["prompt_ids"]) ==
                      entry["prompt_ids_sha256"] and entry["trace_joined"] and
                      entry["exact_answer"] and stream["content"].strip() == captured["expected"],
                      "short-lane request, SSE, trace or code mismatch")
        for key in HTTP_FIELDS:
            bench.require(stream[key] == entry[key], "capacity summary differs from saved stream")
        trace = traces[stream["response_id"]]
        resident = bench.checked_residency(trace["residency"], stream["prompt_tokens"], process["frozen"]["slots"])
        bench.require(resident == entry["residency"], "capacity interval differs from native trace")
        residence.append(resident)
        sample = {**stream, "request_sha256": captured["request_sha256"]}
        start, end = captured["client_start_monotonic_ns"], captured["client_end_monotonic_ns"]
        first = stream["first_content_at"]
        row = request_metrics(sample, captured["request"], captured["prompt_ids_sha256"],
                              first - start / 1e9 if first is not None else None, (end - start) / 1e9,
                              process, trace)
        rows.append({**row, "lane": lane, "sse_sha256": raw_sha, "exact_answer": True,
                     "native_residency": resident})
    overlap = bench.residency_overlap(residence, summary["submitted"])
    bench.require(overlap == summary["residency"] and len(rows) == barrier["parties"] == summary["submitted"]
                  == summary["completed_streams"] == summary["trace_joins"]
                  and len(rows) == summary["exact_answers"], "capacity counts or overlap differ")
    observation(result, f"{name}/short", name, kind, rows,
                [f"{window.root}/{p}" for p in (summary_path, trace_path, plan_path, f"{directory}/barrier.json")],
                native_residency=overlap, exact_answers=len(rows), waves=1,
                common_client_in_flight_seconds=summary["common_client_in_flight_ns"] / 1e9,
                cold_cache=all(row["cached_tokens"] == 0 for row in rows),
                full_slot_context_exercised=summary["full_context_exercised"])


def segmented_native(result, window, name, leg, process, case, cold_reference, device_profile=False):
    directory = f"{leg}/{case}"
    run_path = f"{directory}/run.json"
    trace_path = f"{directory}/rounds.jsonl"
    run = window.load(run_path)
    traces = window.traces(trace_path)
    rows, residents = [], []
    for lane, sample in enumerate(run["samples"]):
        base = f"{directory}/lane-{lane}"
        raw_sha = read_sse(window, f"{base}/response.sse", sample)
        body_path = f"{window.root}/{base}/request.json"
        body = window.archive.load(body_path, window.receipt["raw_sha256"].get(f"{base}/request.json"))
        prompt_path = f"{window.root}/{base}/prompt.json"
        prompt = window.archive.load(prompt_path, window.receipt["raw_sha256"].get(f"{base}/prompt.json"))
        prompt_sha = bench.ids_digest(prompt["token_ids"])
        bench.require(prompt_sha == prompt["sha256"] and len(prompt["token_ids"]) == sample["prompt_tokens"],
                      "rendered prompt IDs differ from capture")
        start, first, done = (sample[k] for k in ("send_monotonic_s", "first_content_at", "done_monotonic_s"))
        ttft, elapsed = first - start, done - start
        bench.require(math.isclose(ttft, sample["http_ttft_content_s"])
                      and math.isclose(elapsed, sample["http_wall_s"]), "archived lane clocks disagree")
        trace = traces[sample["response_id"]]
        row = request_metrics(sample, body, prompt_sha, ttft, elapsed, process, trace)
        parity = None
        if case == "cold32":
            parity = row["reference_key"] in cold_reference and cold_reference[row["reference_key"]] == sample["output_ids"]
            bench.require(parity and sample["finish_reason"] == "stop", "cold32 differs from CPU reference")
        resident = bench.checked_residency(trace["residency"], sample["prompt_tokens"], process["frozen"]["slots"])
        residents.append(resident)
        rows.append({**row, "lane": lane, "sse_sha256": raw_sha, "independent_cpu_ids_equal": parity})
    bench.require(len(rows) == run["completed_lanes"] == run["submitted_lanes"] and run["passed"],
                  "retained native wave is incomplete")
    workload = {"cold32": "cold32-greedy-32-output", "c1": "short-repeat-oak-c1",
                "c2": "short-code-echo-c2", "sampled-chat06": "short-repeat-oak-t06",
                "sampled-chat09": "short-repeat-oak-t09", "w8-card06": "integer-multiplication-t06",
                "w8-card09": "integer-multiplication-t09", "q36": "integer-multiplication-36-input"}[case]
    if case == "q36":
        bench.require(all(row["prompt_tokens"] == 36 for row in rows), "q36 is not a 36-input workload")
    extras = {"waves": 1, "native_residency": bench.residency_overlap(residents, len(rows)),
              "http_performance_scope": ("cuda_event_sampled" if device_profile else "round_trace_enabled"),
              "common_http_window_seconds": max(s["done_monotonic_s"] for s in run["samples"])
              - min(s["send_monotonic_s"] for s in run["samples"])}
    sources = [f"{window.root}/{run_path}", f"{window.root}/{trace_path}"]
    if device_profile and case in device_profile:
        path = f"{directory}/cuda-events.json"
        expected = window.load(path)
        raw_profile = f"{leg}/cuda-profile.jsonl"
        window.read(raw_profile)
        request_ids = [sample["response_id"] for sample in run["samples"]]
        events = cuda_profile.summarize(
            window.archive.root / window.root / raw_profile,
            start=expected["from_byte"], end=expected["through_byte"], wave=case, requests=request_ids, top=20,
        )
        bench.require(events["instance_id"] == process["instance"]["instance_id"]
                      and events["every"] == expected["every"]
                      and events["coverage"]["observed_request_ids"] == sorted(request_ids)
                      and expected["coverage"]["attribution_complete"] and not events["errors"]
                      and events["ranks"] == expected["ranks"], "CUDA event window differs from the capture")
        selected = sum(row["selected"] for row in events["ranks"])
        timed = sum(row["timed"] for row in events["ranks"])
        bench.require(selected == timed == device_profile[case], "CUDA event sample count differs")
        sources.extend(f"{window.root}/{p}" for p in (path, raw_profile))
        extras["cuda_event_timing"] = {"samples": timed, "scope": events["timing"],
                                      "from_byte": events["from_byte"], "through_byte": events["through_byte"]}
    observation(result, f"{name}/{case}", name, workload, rows, sources, **extras)


def archived_cold32(result, window, name, leg, process, cold_reference, body, prompt_sha):
    base = f"{leg}/cold32"
    receipt = window.load(f"{base}/receipt.json")
    request_path = f"{window.root}/{base}/request.json"
    wire_body = window.archive.load(request_path, window.receipt["raw_sha256"].get(f"{base}/request.json"))
    bench.require(wire_body == body and bench.sha(bench.wire_bytes(wire_body)) == receipt["source_sha256"],
                  "cold32 wire differs from the capture pin")
    raw = window.read(f"{base}/response.sse")
    sample = bench.stream(io.BytesIO(raw), bench.SERVED_ID)
    trace_path = f"{leg}/rounds.jsonl"
    trace = window.traces(trace_path)[sample["response_id"]]
    bench.require(sample["output_ids"] == receipt["actual_output_ids"] and receipt["passed"], "cold32 SSE differs")
    row = request_metrics({**sample, "request_sha256": bench.sha(bench.wire_bytes(body))},
                          body, prompt_sha, receipt["first_content_s"], receipt["total_s"], process, trace)
    bench.require(cold_reference[row["reference_key"]] == sample["output_ids"] and receipt["output_sha256"] ==
                  row["output_ids_sha256"], "cold32 CPU/reference mismatch")
    observation(result, f"{name}/cold32", name, "cold32-greedy-32-output",
                [{**row, "sse_sha256": bench.sha(raw), "independent_cpu_ids_equal": True}],
                [f"{window.root}/{base}/receipt.json", f"{window.root}/{trace_path}"], waves=1)


def historical_matrix(result, window, name, leg, process, audited, oracle, comparison):
    run_path = f"{leg}/matrix-raw.json"
    trace_path = f"{leg}/rounds.jsonl"
    run = window.load(run_path)
    traces = window.traces(trace_path)
    bench.require(run["service"] == process["frozen"] and
                  all(run[k] == v for k, v in process["instance"].items()),
                  "benchmark receipt belongs to a different process")
    wires = {row["response_id"]: row for row in audited["rows"]}
    compare = {row["response_id"]: row for row in comparison["cases"]}
    for cell in run["cells"]:
        historical_label = cell["spec"]["name"]
        rows, domains = [], set()
        for wave in cell["waves"]:
            for sample in wave["samples"]:
                captured = wires[sample["response_id"]]
                body = captured["wire_body"]
                prompt_sha = sample["prompt_ids_sha256"]
                ttft = sample["first_content_seconds"]
                duration = sample["end_offset_seconds"] - sample["start_offset_seconds"]
                bench.require(math.isclose(duration, sample["elapsed_seconds"], abs_tol=1e-7)
                              and sample["request_sha256"] == captured["request_sha256"]
                              and sample["answer_kind"] == captured["requested_domain"]
                              and sample["content"] == captured["content"], "benchmark wire or timing differs")
                trace = traces[sample["response_id"]]
                row = request_metrics(sample, body, prompt_sha, ttft, duration, process, trace)
                bench.require(row["reference_key"] == sample["reference_key"]
                              and row["output_ids_sha256"] == sample["output_ids_sha256"]
                              and row["reply_utf8_sha256"] == sample["output_text_sha256"]
                              and math.isclose(row["post_first_content_estimate_tok_s"],
                                               sample["stream_decode_estimate_tok_s"]),
                              "historical reply key, reply digest or timing differs")
                parity = None
                if body["temperature"] == 0:
                    case = oracle[row["reference_key"]]
                    joined = compare[sample["response_id"]]
                    parity = {"ids": case["generated_ids"] == sample["output_ids"],
                              "finish_reason": case["finish_reason"] == sample["finish_reason"],
                              "reply_utf8": joined["reply_utf8_byte_equal"]}
                    bench.require(joined["reference_key"] == row["reference_key"]
                                  and joined["native_content_sha256"] == row["reply_utf8_sha256"]
                                  and joined["native_ids_sha256"] == joined["oracle_ids_sha256"] ==
                                  row["output_ids_sha256"] and joined["request_sha256"] == row["request_sha256"]
                                  and all(parity.values()), "historical independent CPU comparison differs")
                domains.add(captured["requested_domain"])
                rows.append({**row, "repetition": wave["repetition"], "lane": sample["lane"],
                             "independent_cpu_parity": parity})
        bench.require(len(domains) == 1 and len(rows) == bench.MIN_REPS, "incomplete historical matrix cell")
        domain = domains.pop()
        workload = historical_label if run["profile"] == "A" else f"c1-{domain}-square-array-greedy"
        observation(result, f"{name}/{historical_label}", name, workload, rows,
                    [f"{window.root}/{run_path}", f"{window.root}/{trace_path}"],
                    historical_cell=historical_label, historical_domain=cell["spec"]["domain"],
                    actual_wire_domain=domain, waves=len(cell["waves"]),
                    raw_sse_sha256=None,
                    raw_sse_missing_reason="The matrix client retained parsed HTTP events and timing, plus a separate native trace.")


def long_request(result, window, name, process, directory, case, proof):
    base = f"{directory}/{case}"
    row_path, trace_path = f"{base}/result.json", f"{base}/rounds.jsonl"
    captured = window.load(row_path)
    body = window.load(f"{directory}/{case}-body.json")
    sample = captured["response"]
    raw_sha = read_sse(window, f"{base}/response.sse", sample)
    prompt = window.read(f"{base}/native-prompt-ids.u32le")
    trace = window.traces(trace_path)[sample["response_id"]]
    prompt_sha = bench.sha(prompt)
    bench.require(raw_sha == captured["sse_sha256"] and len(prompt) == 4 * sample["prompt_tokens"]
                  and prompt_sha == captured["prompt_ids_sha256"] and captured["trace_joined"]
                  and captured["native_tokens_verified"] and captured["cold_qualified"]
                  and captured["exact_answer"] and sample["content"].strip() == captured["expected_answer"],
                  "long request identity, cache state or retrieval differs")
    row = request_metrics({**sample, "request_sha256": captured["request_sha256"]}, body, prompt_sha,
                          captured["ttft_seconds"], captured["client_wall_seconds"], process, trace)
    bench.require(row["output_ids_sha256"] == captured["output_ids_sha256"]
                  and captured["residency"] == trace["residency"], "long reply key or residency differs")
    progress = [json.loads(line) for line in window.read(f"{base}/progress.jsonl").splitlines()]
    first, last = progress[0], progress[-1]
    bench.require(first["response_id"] == last["response_id"] == sample["response_id"]
                  and first["committed"] == 64 and last["committed"] == sample["prompt_tokens"],
                  "native progress is missing either endpoint")
    rows_committed = last["committed"] - first["committed"]
    seconds = (last["trace_ns"] - first["trace_ns"]) / 1e9
    bench.require(seconds > 0, "invalid native progress clocks")
    fraction = case.rsplit("-", 1)[1]
    observation(result, f"{name}/{case}", name, f"cold-needle-{sample['prompt_tokens']}-{fraction}",
                [{**row, "sse_sha256": raw_sha, "exact_answer": True,
                  "independent_cpu_ids_equal": None, "native_residency": trace["residency"]}],
                [f"{window.root}/{p}" for p in (row_path, trace_path, f"{base}/progress.jsonl")],
                waves=1, needle_zero_based_input_index=proof["needle_token_index"],
                prefill={"native_first_to_last_commit_tokens": rows_committed,
                         "native_first_to_last_commit_seconds": seconds,
                         "native_first_to_last_commit_tok_s": rows_committed / seconds,
                         "per_stage_timing": None,
                         "missing_reason": "This HTTP process did not collect per-stage device timing."})


def routed_waves(result, window, archive, route_root, plan, workload, name, leg, process):
    location = f"{route_root}/bodies/{workload}.json"
    work = archive.load(location, plan["files"][f"bodies/{workload}.json"])
    rows, waves = [], []
    for phases in work["waves"]:
        for calls in phases:
            rep, phase = calls[0]["repetition"], calls[0]["phase"]
            directory = f"{leg}/{workload}/{rep:02d}-{phase}"
            record = window.load(f"{directory}/wave.json")
            trace_file = f"{directory}/rounds.jsonl"
            traces = window.traces(trace_file) if trace_file in window.receipt["raw_sha256"] else {}
            for call, sample in zip(calls, record["samples"], strict=True):
                lane = call["lane"]
                lane_dir = f"{directory}/lane-{lane:02d}"
                raw_sha = read_sse(window, f"{lane_dir}/response.sse", sample)
                body = window.load(f"{lane_dir}/request.json")
                bench.require(body == call["body"] and raw_sha == sample["raw_sse_sha256"]
                              and sample["request_sha256"] == call["request_sha256"]
                              and sample["prompt_tokens"] == call["input_tokens"]
                              and sample["cached_tokens"] == call["cached_tokens"],
                              "routed wave raw evidence disagrees with frozen request")
                trace = traces.get(sample["response_id"])
                bench.require(bool(trace) == process["frozen"]["round_trace"],
                              "route capture does not match process timing scope")
                ttft = sample["first_content_at"] - sample["send_monotonic_s"]
                elapsed = sample["done_monotonic_s"] - sample["send_monotonic_s"]
                bench.require(math.isclose(ttft, sample["http_ttft_content_s"])
                              and math.isclose(elapsed, sample["http_wall_s"]), "routed HTTP clocks disagree")
                row = request_metrics(sample, body, call["prompt_ids_sha256"], ttft, elapsed, process, trace)
                rows.append({**row, "repetition": rep, "lane": lane, "sse_sha256": raw_sha})
            waves.append(f"{window.root}/{directory}/wave.json")
    observation(result, f"{name}/{workload}", name, "short-repeat-oak-c1" if workload == "c1-short" else workload,
                rows, [location, *waves], waves=len(waves),
                http_performance_scope="expert_routes_enabled" if process["frozen"]["trace_experts"] else "trace_disabled")


def component_receipts(result, archive):
    for tag in tuple(WINDOW_PINS)[3:]:
        if tag in ("20", "21"):
            continue
        path = f"{HILLCLIMB}/configs/parity-{tag}.json"
        receipt = archive.load(path, WINDOW_PINS[tag])
        if tag == "19":
            native = receipt["normal_http"]
            bench.require(native["failed_before_model_load"] and native["normal_http_throughput"] is None,
                          "W19 must be a dry-only HTTP attempt")
            reports = ("q1-expand-kv-raw-parity.jsonl", "q1-expand-kv-alternating-events.jsonl",
                       "ordered-bf16-serving-gaps-gpu0.jsonl", "ordered-bf16-serving-gaps-gpu1.jsonl")
            sources = [f"{HILLCLIMB}/{receipt['run']}/{name}" for name in reports]
            for source, name in zip(sources, reports, strict=True):
                archive.read(source, receipt["raw_sha256"][name])
            result["component_evidence"]["W19"] = {
                "source": path, "raw_results": sources, "http_timing": None,
                "missing_reason": "GPU display name guard aborted before loading the model.",
                "raw_single_query_kv_cases_across_cards": receipt["q1_expand"]["total_raw_case_runs"],
                "timed_single_query_kv_cases_across_cards": receipt["q1_expand"]["total_timed_case_runs"],
                "new_projection_shapes_qualified_on_both_cards": receipt["ordered_prefill"]["newly_two_card_shapes"],
            }
        else:
            bench.require(receipt["normal_http_measured"] is False,
                          "unexpected W22 component receipt")
            root = receipt["archive"].removeprefix(".local/")
            if tag.startswith("22-index-scores"):
                names = [f"{root}/operator-report.json"]
                archive.read(names[0], receipt["report_sha256"])
            else:
                names = [f"{root}/{name}" for name in receipt["raw_sha256"]
                         if re.fullmatch(r"run/(?:fp32-head-(?:events|parity)-gpu[01]|(?:events|parity)-card[01]|w22-report)\.json", name)]
                for name in names:
                    archive.read(name, receipt["raw_sha256"][name.removeprefix(root + "/")])
                bench.require(names, "missing physical W22 component results")
            result["component_evidence"][f"W{tag}"] = {
                "source": path, "raw_results": names, "scope": "physical component parity and event timing",
                "qualification_passed": receipt["component_qualification_passed"],
                "whole_serving_metrics": None, "missing_reason": "The component process did not serve HTTP.",
            }


def matrix_rows():
    reasons = {
        "decode": "No complete matched W17 ELF four-domain serving campaign; historical processes are reported separately.",
        "concurrent": "No matched W17 ELF repetitions at this concurrency and sampling policy.",
        "transition": "No matched measured c1-to-c4 transition on the frozen ELF.",
        "deep": "No completed exact decode-depth request at this depth on the frozen ELF.",
        "needle": "No completed retrieval at this profile, depth and needle location on the frozen ELF.",
        "cold": "No matched cold prefix timing at this depth on the frozen ELF.",
        "warm": "No matched warm prefix timing with a proven prefix hit at this depth on the frozen ELF.",
        "capacity": "No simultaneous full-context slot wave on the frozen ELF; short occupancy is recorded separately.",
    }
    return {
        profile: {
            cell.name: {"kind": cell.kind, "lanes": cell.lanes, "depth_tokens": cell.depth or None,
                        "needle_fraction": cell.fraction or None, "sampling": cell.sampling,
                        "max_output_tokens_by_draft_k": {"0": cell.max_tokens, "5": k5.max_tokens},
                        "observation_ids": [], "metrics": None, "missing_reason": reasons[cell.kind]}
            for cell, k5 in zip(bench.matrix(profile), bench.matrix(profile, 5), strict=True)
        }
        for profile in bench.PROFILES
    }


def parity_group(observations, names):
    rows = [observations[name]["samples"] for name in names]
    fields = ("request_sha256", "prompt_ids_sha256", "output_ids_sha256", "reply_utf8_sha256", "finish_reason")
    matched = list(zip(*rows, strict=True))
    result = {f"{field}_equal": all(len({row[field] for row in lane}) == 1 for lane in matched) for field in fields}
    bench.require(all(result.values()), f"matched reply group differs: {names}")
    return {"observation_ids": names, "matched_request_groups": len(matched), **result}


def assemble(archive):
    result = {
        "schema": "hy4-cmp170hx-baseline/v1", "status": "partial", "controller_commit": CONTROLLER,
        "serving_model": bench.SERVED_ID, "checkpoint": [bench.MODEL, bench.REVISION],
        "tokenizer": [bench.TOKENIZER, bench.TOKENIZER_REV],
        "checkpoint_shards_sha256_manifest_sha256": RELEASE_SHARDS_SHA256,
        "profiles": {p: dict(zip(("context_tokens_per_slot", "slots", "scheduler_max_batch"), shape))
                     for p, shape in bench.PROFILES.items()},
        "metric_scopes": {
            "first_content_seconds": "Client request send through the first nonempty SSE content.",
            "http_wall_seconds": "Client request send through the completed SSE stream.",
            "post_first_content_estimate_tok_s": "(Completion tokens including EOS minus one) divided by time after first SSE content. Coalesced first events can carry multiple tokens.",
            "end_to_end_tok_s": "Completion tokens including EOS divided by request wall time.",
            "singleton_lane_round_ms": "Sum of per-request native round times when every round has its own elapsed time.",
            "traced_decode_tok_s": "Native round-emitted tokens divided by the sum of their request-local elapsed times. Grouped rounds have no per-lane rate.",
            "uncached_prompt_to_first_content_tok_s": "Prompt tokens minus the reported prefix hit divided by client time to first content.",
            "startup": "Process launch through first successful external health response on the observer's monotonic clock.",
            "collection": "Each observation belongs to one process and workload. Distributions count individual requests. Concurrency waves and device event samples have separate counts.",
        },
        "processes": {}, "observations": {}, "component_evidence": {}, "original_matrix": matrix_rows(),
    }
    w16, w17, w18, w20 = (Window(archive, key) for key in ("16", "17", "18", "20"))
    w21 = Window(archive, "21", root="window/w21-long/qualified-calibration/receipts/qualified-calibration-d335dccc2d2e.rDfQFTzA")
    w81 = Window(archive, "21", root=W81, name="long-http-w21-81k-50",
                 pin="a4cb787d894720217f47901e4c6bcd9f679b0478ab4cb9eb879b864a648b7964")
    pins = archive.load(f"{GROUPED}/pins.json", "d43db5426176d760e75b19a86fde97c37cb7b3928613dddeb8c8bb7f3aaf5e4f")
    campaign_path = f"{W17_RELEASE}/campaign.json"
    campaign = archive.load(campaign_path, pins["w17_campaign_sha256"])
    bench.require(campaign["elf_sha256"] == pins["w17_elf_sha256"] == FROZEN_ELF, "wrong Phase 2 ELF")
    binary = f"{W17_RELEASE}/sm80-serve"
    archive.read(binary, FROZEN_ELF)
    release_path = f"{W17_RELEASE}/provenance/release-receipt.json"
    release = archive.load(release_path, campaign["files"]["provenance/release-receipt.json"])
    source_archive = f"{W17_RELEASE}/provenance/release-src.tar.gz"
    archive.read(source_archive, pins["release_source_archive_sha256"])
    source_manifest = f"{W17_RELEASE}/provenance/release-SHA256SUMS"
    archive.read(source_manifest, pins["release_source_manifest_sha256"])
    bench.require(release["binary_sha256"] == FROZEN_ELF
                  and release["base_head"] == pins["release_base_head"]
                  and release["source_archive_sha256"] == pins["release_source_archive_sha256"]
                  and release["source_manifest_sha256"] == pins["release_source_manifest_sha256"],
                  "Phase 2 release sources disagree")
    rig_path = "w17-native/plain-k0/rig.json"
    rig = archive.load(f"{w17.root}/{rig_path}",
                       "e8643626391caf12e3b1477c32cad328379995da3bd054ecdb7a4227cf40afc0")
    links = list(csv.reader(w17.read("gpu-end.txt").decode().splitlines(), skipinitialspace=True))
    bench.require({row[0] for row in links} == {row[1] for row in rig["devices"]},
                  "window-end PCIe capture belongs to different cards")
    by_card = {row[0]: row[1:] for row in links}
    result["frozen_phase2"] = {
        "elf_sha256": FROZEN_ELF, "base_commit": release["base_head"], "provenance": release_path,
        "executable": binary, "source_archive": source_archive, "source_manifest": source_manifest,
        "campaign": campaign_path,
        "topology": {"accelerators": "2 × NVIDIA CMP 170HX (SM80)", "pipeline_parallel_ranks": 2,
                     "gpu_ordinal_driver_power_cap_w": [[int(r[0]), r[3], float(r[5])] for r in rig["devices"]],
                     "window_end_pcie_generation_and_lanes_by_ordinal": {
                         int(row[0]): [int(n) for n in by_card[row[1]][1:]] for row in rig["devices"]},
                     "sources": [f"{w17.root}/{rig_path}", f"{w17.root}/gpu-end.txt"]},
    }
    cold_path = "hy4-reference/greedy/cold32-independent.json"
    cold = archive.load(cold_path, w17.receipt["independent_cold32_reference_sha256"])
    bench.require(cold["checkpoint"] == [bench.MODEL, bench.REVISION]
                  and cold["tokenizer"] == [bench.TOKENIZER, bench.TOKENIZER_REV]
                  and cold["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256, "cold32 oracle identity differs")
    cold_reference = cold["cases"]
    oracle_path = f"{CPU}/attempt-02.receipt.json"
    oracle = archive.load(oracle_path, "beec89fb2057c2f644ee620bc9a757405c1e57c3508d30043cf9589fc3a97be8")
    bench.require(oracle["status"] == "verified" and oracle["prefill_chunk_size"] == 64
                  and not oracle["dry_run"] and oracle["oracle"]["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256,
                  "historical oracle is not a completed authenticated CPU run")
    cases = {}
    for case in oracle["cases"]:
        seal = case["case_receipt"]
        key = case["reference_key"]
        path = f"{CPU}/reference.cases/{key}.json"
        bench.require(seal["path"].endswith(path) and case["status"] == "verified", "unsealed historical case")
        complete = archive.load(path, seal["sha256"])["case"]
        bench.require(complete["generated_ids"] == case["generated_ids"]
                      and complete["finish_reason"] == case["finish_reason"]
                      and bench.ids_digest(complete["generated_ids"]) == case["output_ids_sha256"],
                      "independent CPU seal differs")
        cases[key] = complete
    compare_path = f"{CPU}/comparison-with-w18.json"
    compare = archive.load(compare_path, "89c8fc1995cedfc4337f836c254e8ba48c1a62094487930c40ca85abbfe64fef")
    wire_path = "window/real-domains/historical-wire-audit.json"
    audit = archive.load(wire_path, "8477b92406a6fb35466259a6956674622a6b0023cac9ab95c6f0e9eefbecb8f3")
    grouped_matrix_path = f"{GROUPED}/payload/domains/matrix.json"
    grouped = archive.load(grouped_matrix_path, pins["grouped_matrix_sha256"])
    grouped_reference_path = f"{GROUPED}/payload/domains/reference.json"
    grouped_reference = archive.load(grouped_reference_path, pins["cpu_reply_snapshot_sha256"])
    grouped_workloads = {}
    for work in grouped["selections"]["grouped-k0"][0]["workloads"]:
        file = f"bodies/{work}.json"
        expected = archive.load(f"{GROUPED}/payload/domains/{file}", grouped["files"][file])
        calls = [call for wave in expected["waves"] for phase in wave for call in phase]
        bench.require(len(calls) == bench.MIN_REPS and all(
            bench.sha(bench.wire_bytes(call["body"])) == call["request_sha256"] for call in calls
        ), "invalid grouped campaign workload")
        grouped_workloads[work] = {"planned_requests_per_process": len(calls),
                                   "request_sha256_in_repetition_order": [c["request_sha256"] for c in calls]}
    grouped_greedy = {bench.reference_key({"prompt_ids_sha256": call["prompt_ids_sha256"],
                                          "parameters": call["body"]})
                      for work in grouped_workloads if work.endswith("-greedy")
                      for wave in archive.load(f"{GROUPED}/payload/domains/bodies/{work}.json")["waves"]
                      for phase in wave for call in phase}
    bench.require(grouped["elf_sha256"] == FROZEN_ELF
                  and set(grouped_reference["cases"]) <= grouped_greedy,
                  "grouped freeze differs from W17 or the independent CPU keys")
    for key, pin in grouped_reference["case_receipts"].items():
        path = f"window/real-domains/full-greedy-reference.cases/{key}.json"
        seal = archive.load(path, pin)
        bench.require(seal["case"]["reference_key"] == key and seal["case"]["status"] == "verified"
                      and seal["case"]["generated_ids"] == grouped_reference["cases"][key]
                      and seal["oracle"]["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256,
                      "grouped independent CPU seal differs")
    result["grouped_four_domain_campaign"] = {
        "elf_sha256": FROZEN_ELF, "matrix": grouped_matrix_path,
        "base_argv_template": public_argv(["sm80-serve", *grouped["argv"]]),
        "workloads": grouped_workloads, "physical_observations": None,
        "timing_missing_reason": "The retained grouped campaign contains frozen inputs, desktop admissions and synthetic loopback. No completed physical grouped campaign is archived.",
        "planned_requests_per_stage": sum(work["planned_requests_per_process"] for work in grouped_workloads.values()),
        "planned_unprofiled_stages_by_policy": {policy: grouped["selections"][f"grouped-{policy}"]
                                                  for policy in ("k0", "k5")},
        "independent_cpu_snapshot": grouped_reference_path,
        "independent_cpu_greedy_cases_in_snapshot": len(grouped_reference["cases"]),
        "planned_greedy_cases": len(grouped_greedy),
    }
    route_root = "window/route-matrix/bundle"
    route_plan_path = f"{route_root}/matrix.json"
    route_plan = archive.load(route_plan_path, pins["phase3_matrix_sha256"])
    result["original_route_plan"] = {"source": route_plan_path, "workloads": route_plan["workloads"]}
    result["independent_parity_sources"] = {"cold32": cold_path, "historical_matrix": oracle_path,
                                           "historical_utf8_comparison": compare_path, "wire_body_audit": wire_path}

    w17_cold_request = archive.load(f"{W17_RELEASE}/workloads/cold32-request.json",
                                    campaign["files"]["workloads/cold32-request.json"])
    for stage in campaign["legs"]:
        label = stage["label"]
        name, leg = f"W17-{label}", f"w17-native/{label}"
        proc = attach_process(result, w17, name, leg, startup=True, device_timing=stage["every"])
        bench.require(proc["frozen"]["binary_sha256"] == FROZEN_ELF, "W17 process used another ELF")
        for case in w17.receipt["normal"][label]["cases"]:
            segmented_native(result, w17, name, leg, proc, case, cold_reference,
                             w17.receipt["device_event_samples"] if stage["every"] else False)

    cold_prompt = archive.load(f"{w17.root}/w17-native/plain-k0/cold32/lane-0/prompt.json")
    cold_prompt_sha = cold_prompt["sha256"]
    for label in ("startup-baseline", "startup-candidate", "b"):
        name, leg = f"W16-{label}", f"native/{label}"
        proc = attach_process(result, w16, name, leg, startup=True)
        if label == "b":
            continue
        cold_short(result, w16, name, leg, proc, "cold-short-code-echo-A5")
        archived_cold32(result, w16, name, leg, proc, cold_reference, w17_cold_request, cold_prompt_sha)
        if label == "startup-candidate":
            historical_matrix(result, w16, name, leg, proc, audit["receipt_sets"]["w16-a"], cases, compare)

    proc = attach_process(result, w18, "W18-B", "profile-b/b", startup=True)
    cold_short(result, w18, "W18-B", "profile-b/b", proc, "cold-short-code-echo-B16")
    archived_cold32(result, w18, "W18-B", "profile-b/b", proc, cold_reference, w17_cold_request, cold_prompt_sha)
    historical_matrix(result, w18, "W18-B", "profile-b/b", proc, audit["receipt_sets"]["w18-b"], cases, compare)

    for stage in route_plan["selections"]["routes-first"]:
        label = stage["id"]
        name, leg = f"W20-routes-{label}", f"routes-first/{label}"
        proc = attach_process(result, w20, name, leg, startup=True)
        bench.require(proc["frozen"]["verification_policy"] == stage["policy"]
                      and proc["frozen"]["k"] == stage["k"]
                      and proc["frozen"]["trace_experts"] == (stage["mode"] == "routes"),
                      "W20 process disagrees with route plan")
        for workload in stage["workloads"]:
            routed_waves(result, w20, archive, route_root, route_plan, workload, name, leg, proc)

    result["flanked_series"] = {}
    for sweep in ("flanked-ordered-prefill", "flanked-strict-q1-expansion"):
        evidence = w20.receipt["job_evidence"][sweep]
        result["flanked_series"][sweep] = {
            "source": w20.source, "series_passed": evidence["series_passed"],
            "whole_serving_speedup": None,
            "missing_reason": "One or more C2 arms had no simultaneous full-prompt residency.",
        }
        for label in evidence["arm_order"]:
            name, leg = f"W20-{sweep}-{label}", f"{sweep}/A-{label}"
            arm = evidence["arms"][label]
            proc = attach_process(result, w20, name, leg, selectors=arm["experiment_identity"])
            bench.require(arm["instance"] == proc["instance"] and
                          arm["elf_sha256"] == proc["frozen"]["binary_sha256"], "flank source identity differs")
            for case in ("c1", "c2", "cold32", "q36"):
                segmented_native(result, w20, name, leg, proc, case, cold_reference)

    for profile in ("A", "B"):
        name, leg = f"W20-{profile}", f"cold-full-capacity/{profile.lower()}"
        proc = attach_process(result, w20, name, leg, startup=True)
        cold_short(result, w20, name, leg, proc, f"cold-short-code-echo-{profile}{proc['frozen']['slots']}")

    for window, name, leg, case, proof in (
        (w18, "W18-1M", "w18-long", "14K-50", w18.receipt["normal_http_14k"]["request"]),
        (w21, "W21-1M-14K", "w21-long", "14K-50", w21.receipt["normal_http_14k"]),
        (w81, "W21-1M-81K", "w21-long", "81K-50", w81.receipt["requests"]["81K-50"]["workload"]),
    ):
        proc = attach_process(result, window, name, leg)
        long_request(result, window, name, proc, leg, case, proof)

    component_receipts(result, archive)
    result["matched_reply_parity"] = {
        f"W17-{case}": parity_group(result["observations"], [
            f"W17-{stage['label']}/{case}" for stage in campaign["legs"]
        ]) for case in ("cold32", "c1", "c2")
    }
    result["matched_reply_parity"]["W20-short-route-observers"] = parity_group(
        result["observations"], [f"W20-routes-{stage['id']}/c1-short"
                                 for stage in route_plan["selections"]["routes-first"]])
    result["matched_reply_parity"]["W18-W21-14K"] = parity_group(
        result["observations"], ["W18-1M/14K-50", "W21-1M-14K/14K-50"])
    for mode in bench.TEMPS:
        cell = f"decode-math-{mode}"
        result["original_matrix"]["A"][cell]["observation_ids"] = [f"W16-startup-candidate/{cell}"]
    result["original_matrix"]["B"]["c1-greedy"]["observation_ids"] = ["W18-B/c1-greedy"]
    result["api_checks"] = {}
    for name, window, leg, expected in (
        ("W16-startup-candidate", w16, "native/startup-candidate", w16.receipt["http_checks"]),
        ("W18-B", w18, "profile-b/b", w18.receipt["profile_b"]["original_http_checks"]),
    ):
        path = f"{leg}/endpoints/checks.json"
        checked = window.load(path)
        bench.require(checked == expected and all(value is True for value in checked.values()), "API checks differ")
        result["api_checks"][name] = {"passed_checks": len(checked), "checks": checked, "source": f"{window.root}/{path}"}
    result["additional_missing"] = {
        "full_1m_retrieval": {"metrics": None, "reason": "The 1M 50% and 99% frozen plans have no complete HTTP capture."},
        "max_context_all_slots": {"metrics": None, "reason": "The positive A5 and B16 overlap used 45-token messages."},
        "cache_matched_startup": {"metrics": None, "reason": "W16 prelaunch cache residency differs between its two A processes."},
        "hardware_ceiling_percent": {"metrics": None, "reason": "Matched full serving workloads with hardware traffic counters are absent."},
    }
    result["counts"] = {
        "processes": len(result["processes"]), "observations": len(result["observations"]),
        "distinct_elfs": len({proc["elf_sha256"] for proc in result["processes"].values()}),
        "http_requests_on_frozen_elf": sum(
            o["requests"] for o in result["observations"].values()
            if result["processes"][o["process"]]["elf_sha256"] == FROZEN_ELF),
        "http_requests": sum(o["requests"] for o in result["observations"].values()),
        "historical_matrix_cells_with_observations": sum(
            bool(cell["observation_ids"]) for rows in result["original_matrix"].values() for cell in rows.values()),
        "historical_matrix_cpu_matched_requests": len(cases),
        "historical_matrix_cpu_matched_output_ids": sum(len(case["generated_ids"]) for case in cases.values()),
        "original_matrix_cells": sum(len(rows) for rows in result["original_matrix"].values()),
        "original_matrix_cells_with_frozen_metrics": sum(
            cell["metrics"] is not None for rows in result["original_matrix"].values() for cell in rows.values()),
        "benchmark_requests_with_raw_sse": sum(
            sample.get("sse_sha256") is not None for o in result["observations"].values() for sample in o["samples"]),
        "cuda_event_samples_in_w17": sum(w17.receipt["device_event_samples"].values()),
        "source_files": len(archive.sources),
    }
    result["source_sha256"] = dict(sorted(archive.sources.items()))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="compare against the existing output without writing")
    parser.add_argument("--seed-only", action="store_true", help="reproduce the original W17 archive seed")
    parser.add_argument("--phase3-evidence-root", type=Path, help="private root for additional campaign evidence")
    parser.add_argument("--grouped-run", type=Path, action="append", default=[],
                        help="retained grouped v4 desktop acquisition, in physical order")
    parser.add_argument("--cpu-attempt", type=Path, help="snapshot of the trusted independent CPU continuation receipt")
    parser.add_argument("--cpu-attempt-sha256", help="detached digest of --cpu-attempt")
    parser.add_argument("--profile-b-bundle", type=Path, action="append", default=[],
                        help="pinned original Profile B bundle (repeat to include multiple versions)")
    parser.add_argument("--profile-b-run", type=Path, action="append", default=[],
                        help="retained original Profile B desktop acquisition")
    parser.add_argument("--profile-b-cpu-attempt", type=Path, action="append", default=[],
                        help="trusted Profile B CPU receipt beside prepared and reference.cases (repeatable)")
    parser.add_argument("--profile-b-cpu-attempt-sha256", action="append", default=[],
                        help="one detached digest per --profile-b-cpu-attempt, in the same order")
    parser.add_argument("--w17-context-archived-cold32", action="store_true",
                        help="verify the historical cold32 retrieval under both draft policies")
    parser.add_argument("--w17-context-bundle", type=Path, action="append", default=[],
                        help="sealed original W17 context bundle (repeat for each selection)")
    parser.add_argument("--w17-context-admission", type=Path, action="append", default=[],
                        help="desktop preflight directory for a supplied context bundle")
    parser.add_argument("--w17-context-run", type=Path, action="append", default=[],
                        help="retained desktop acquisition for a supplied W17 context bundle")
    parser.add_argument("--w17-context-loopback", type=Path, action="append", default=[],
                        help="synthetic W17 context capture for replay without physical qualification")
    args = parser.parse_args(argv)
    if bool(args.cpu_attempt) != bool(args.cpu_attempt_sha256):
        parser.error("provide both --cpu-attempt and --cpu-attempt-sha256")
    if len(args.profile_b_cpu_attempt) != len(args.profile_b_cpu_attempt_sha256):
        parser.error("provide one --profile-b-cpu-attempt-sha256 for each --profile-b-cpu-attempt")
    if any(re.fullmatch(r"[0-9a-f]{64}", pin) is None for pin in args.profile_b_cpu_attempt_sha256):
        parser.error("each --profile-b-cpu-attempt-sha256 must be a lowercase SHA-256 digest")
    if (args.profile_b_run or args.profile_b_cpu_attempt) and not args.profile_b_bundle:
        parser.error("provide --profile-b-bundle with any Profile B acquisition or CPU attempt")
    if (args.w17_context_run or args.w17_context_loopback or args.w17_context_admission) and not args.w17_context_bundle:
        parser.error("provide --w17-context-bundle for each context capture or admission")
    context = bool(args.w17_context_bundle or args.w17_context_archived_cold32)
    explicit = bool(args.grouped_run or args.cpu_attempt or args.profile_b_bundle)
    if (explicit or context) and args.seed_only:
        parser.error("--seed-only cannot include additional acquisitions or CPU attempts")
    published = not args.seed_only and not explicit
    try:
        archive = Archive(args.archive_root)
        report = assemble(archive)
        if published:
            args.profile_b_run = [archive.root / name for name in PUBLISHED_PROFILE_B]
            args.profile_b_bundle = sorted({archive.root / b for b, _ in PUBLISHED_PROFILE_B.values()})
        if args.grouped_run or args.cpu_attempt or args.profile_b_bundle:
            from tools.ingest_hy4_phase3 import ingest

            ingest(report, archive, args)
        if published:
            for name, (_, pin) in PUBLISHED_PROFILE_B.items():
                evidence = {path: digest for path, digest in archive.sources.items() if path.startswith(name + "/")}
                bench.require(bench.digest(evidence) == pin, f"published acquisition evidence differs: {name}")
        if context:
            from tools.ingest_hy4_w17_context import ingest

            ingest(report, archive, args)
        encoded = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if args.check:
            bench.require(args.output.read_bytes() == encoded, "baseline differs from offline assembly")
        else:
            with args.output.open("xb") as file:
                file.write(encoded)
    except (KeyError, ValueError, OSError, TypeError, RuntimeError, StopIteration) as error:
        parser.exit(1, f"Hy4 baseline: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
