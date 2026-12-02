#!/usr/bin/env python3
"""Send one pinned short HTTP wave to an already-running, attested Hy4 worker."""

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request

if __package__:
    from .traffic import bench, require
else:
    from traffic import bench, require


def load_wave(path, sha256, label):
    payload = path.read_bytes()
    require(bench.sha(payload) == sha256, "short-wave plan SHA-256 differs")
    plan = json.loads(payload)
    require(plan["schema"] == "hy4-nsight-short-wave-v1", "wrong short-wave plan schema")
    lanes = plan["waves"][label]
    require(len(lanes) == {"c1": 1, "c2": 2}[label], "wrong short-wave lane count")
    for lane in lanes:
        body = lane["request"]
        require(body["model"] == bench.SERVED_ID and body["stream"] is True
                and body["return_token_ids"] is True and body["stream_options"]["include_usage"] is True
                and body["temperature"] == 0.0 and body["chat_template_kwargs"] == {"reasoning_effort": "no_think"}
                and type(body["max_tokens"]) is int and 2 <= body["max_tokens"] <= 8
                and type(lane["prompt_tokens"]) is int and 1 <= lane["prompt_tokens"] <= 64
                and re.fullmatch("[0-9a-f]{64}", lane["prompt_ids_sha256"]),
                "short-wave request or prompt pin is outside the supported bounds")
        require(bench.token_ids(lane["reference_output_ids"]), "missing historical output IDs")
    return lanes


def verify_receipt(args, frozen, instance):
    planned = bench.read_json(args.capture_plan)
    require(planned["native_nvtx"] is True and frozen["nvtx"] is True and frozen["round_trace"] is True,
            "short wave needs the native NVTX and round-trace flags")
    for key in ("binary_sha256", "base_url", "device_ordinals", "verification_policy"):
        require(planned[key] == frozen[key], f"worker {key} differs from profiler launch")
    for key in ("instance_id", "launch_argv_sha256"):
        require(planned[key] == instance[key], f"worker {key} differs from profiler launch")
    require(Path(planned["round_trace"]).is_absolute(), "need an absolute native round trace")
    return Path(planned["round_trace"])


def post(url, endpoint, body, timeout):
    req = Request(url + endpoint, bench.wire_bytes(body), {"Content-Type": "application/json"})
    return bench.opener().open(req, timeout=timeout)


def prepare_lane(url, lane, directory, timeout):
    directory.mkdir()
    body = lane["request"]
    with post(url, "/tokenize", body, timeout) as reply:
        tokens = bench.token_ids(json.load(reply)["tokens"])
    require(len(tokens) == lane["prompt_tokens"] and bench.ids_digest(tokens) == lane["prompt_ids_sha256"],
            "native rendered prompt differs from its pin")
    bench.write_json(directory / "request.json", body)
    bench.write_json(directory / "prompt.json", {"token_ids": tokens, "sha256": lane["prompt_ids_sha256"]})


def complete(url, lane, directory, timeout, barrier):
    body = lane["request"]
    barrier.wait(timeout)
    begin = time.perf_counter()
    with (directory / "response.sse").open("xb") as raw:
        with post(url, "/v1/chat/completions", body, timeout) as reply:
            result = bench.stream(bench.capture_sse_lines(reply, raw), bench.SERVED_ID)
    end = time.perf_counter()
    bench.write_json(directory / "response.json", result)
    require(result["prompt_tokens"] == lane["prompt_tokens"] and result["output_ids"] is not None
            and bench.completion_length_ok(result, body["max_tokens"]), "unexpected native response shape")
    return {**result, "input_tokens": result["prompt_tokens"], "prompt_ids_sha256": lane["prompt_ids_sha256"],
            "parameters": {"seed": body["seed"]}, "output_ids_source": "stream",
            "agrees_with_historical_output": result["output_ids"] == lane["reference_output_ids"],
            "send_monotonic_s": begin, "done_monotonic_s": end}


def enrich_wave(run, trace):
    bench.enrich(run, trace, None)
    samples = list(bench.sample_iter(run))
    require(run.get("trace_conditions", {}).get("nvtx_enabled") is True
            and all(s.get("trace") and s["trace"]["round_count"] > 0
                    and all(r["target_forward_rows"] for r in s["trace"]["rounds"]) for s in samples),
            "missing native NVTX rounds or target forward widths")
    require(all(g["complete"] for g in run["decode_groups"].values()), "missing a grouped response")
    require(all(s.get("target_mode_complete", True) for s in samples), "incomplete target-mode attestation")
    run["residency"] = bench.residency_overlap(
        [s["residency"] for s in samples if "residency" in s], len(samples)
    )


def execute(args, lanes):
    frozen, instance = bench.process_info(args.pid, args.base_url)
    require(frozen["name"] == "sm80-serve hy4", "expected normal native Hy4 HTTP worker")
    trace = verify_receipt(args, frozen, instance)
    require(bench.attest(frozen, args.pid, 5, require_http_instance=True)[1] == instance,
            "worker changed before the short wave")
    args.directory.mkdir()
    bench.write_json(args.directory / "process.json", {"pid": args.pid, "frozen": frozen, "instance": instance})
    jobs = [(lane, args.directory / f"lane-{idx}") for idx, lane in enumerate(lanes)]
    url = args.base_url.removesuffix("/v1")
    for lane, directory in jobs:
        prepare_lane(url, lane, directory, args.timeout)
    offset = trace.stat().st_size
    run = {"schema": bench.SCHEMA, "run_id": f"{instance['instance_id']}-{args.wave}-nsight", **instance,
           "service": frozen, "service_sha256": bench.digest(frozen), "plan_sha256": args.plan_sha256,
           "diagnostic_only": True, "started_at_utc": bench.utc()}
    barrier = threading.Barrier(len(jobs))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        pending = [pool.submit(complete, url, lane, directory, args.timeout, barrier) for lane, directory in jobs]
        samples = [p.result() for p in pending]
    ids = {s["response_id"] for s in samples}
    require(len(ids) == len(samples), "duplicate native HTTP response ID")
    rounds = args.directory / "rounds.jsonl"
    joined = bench.collect_phase2_rounds(trace, offset, rounds, ids, 5)
    require(joined["matching_records"] == len(samples), "missing or duplicate native request records")
    run["cells"] = [{"name": args.wave, "waves": [{"samples": samples, "primes": []}]}]
    enrich_wave(run, rounds)
    require(bench.attest(frozen, args.pid, 5, require_http_instance=True)[1] == instance,
            "worker changed during the short wave")
    run["completed_at_utc"] = bench.utc()
    bench.write_json(args.directory / "run.json", run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--wave", choices=("c1", "c2"), required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--capture-plan", type=Path, help="JSON from nsight.py collect dry run")
    parser.add_argument("--base-url")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        lanes = load_wave(args.plan, args.plan_sha256, args.wave)
        if not args.execute:
            bench.write_json(None, {"mode": "dry-run", "wave": args.wave, "lanes": lanes})
            return 0
        require(args.directory and args.capture_plan and args.base_url and args.pid and args.pid > 0
                and 1 <= args.timeout <= 60, "execution needs the capture plan, worker PID, URL, output and bounded timeout")
        execute(args, lanes)
        return 0
    except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError) as exc:
        print(f"Hy4 short profiler wave rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
