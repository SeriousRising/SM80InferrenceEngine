#!/usr/bin/env python3
"""Run the four sealed W20-like C1 processes inside the W22 v3 guard."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import http_clock
import operations as ops
import read_phases as phases

ROOT = Path(__file__).resolve().parent
ORDER = ((0, False), (5, False), (0, True), (5, True))
STARTUP_SECONDS = 900
REQUEST_SECONDS = 90


def label(k, capture):
    return ("serial-k5" if k else "plain-k0") + ("-phases" if capture else "-ordinary")


def arm_argv(plan, root, leg, desktop, k, capture):
    stage = {"profile": "A", "k": k, "policy": "serial-q1" if k else "plain-q1", "mode": "off"}
    argv = ops.launch_argv(plan, stage, root, leg, 0, desktop)
    argv[-1:-1] = ["--no-pp-pipeline"]
    if capture:
        argv[-1:-1] = ["--round-trace", str(leg / "rounds.jsonl"),
                       "--hy4-coarse-phases", str(leg / "phases.jsonl")]
    (leg / "service-argv.json").write_text(json.dumps(argv, indent=2) + "\n")
    return argv


def preflight(plan, calls, root, desktop):
    arms = {}
    ops.require(len(calls["waves"]) == 6 and calls["prefix_entries"] == 0, "wrong W20 C1 packet")
    for k, capture in ORDER:
        leg = root / label(k, capture)
        leg.mkdir()
        argv = arm_argv(plan, root, leg, desktop, k, capture)
        codec = ops.bench.Codec(Path(ops.flag(argv, "--tokenizer-dir")))
        ops.verify_frozen_calls({"c1-short": calls}, codec)
        for repeat, phases_ in enumerate(calls["waves"]):
            [[call]] = phases_
            path = leg / f"{repeat:02d}-request.json"
            path.write_bytes(ops.bench.wire_bytes(call["body"]))
            request_argv = argv.copy()
            i = request_argv.index("--startup-trace")
            request_argv[i + 1] = str(leg / f"{repeat:02d}-dry-startup.jsonl")
            with (leg / f"{repeat:02d}-dry.json").open("xb") as out, (leg / f"{repeat:02d}-dry.log").open("xb") as log:
                subprocess.run([*request_argv[:-1], "--dry-run", "--validate-request", str(path)],
                               check=True, stdout=out, stderr=log, timeout=45, cwd=ROOT,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            dry = ops.read(leg / f"{repeat:02d}-dry.json")
            request_ = dry["request"]
            ops.require(dry["mode"] == "dry_run" and dry["profile"] == "A" and dry["pp_split"] == 22
                        and dry["prefix_cache_entries"] == 0 and dry["prefill_chunk"] == 64
                        and dry["devices"] == [0, 1] and dry["round_trace_requested"] is capture
                        and dry.get("coarse_phases_requested", False) is capture
                        and dry["strict_q1"] and dry["reuse_kv_prefill"] and dry["target_manifests_checked"]
                        and dry["tokenizer_checked"] and dry["dfly2_requested"] is bool(k)
                        and dry["verification_policy"] == ("serial-q1" if k else "plain-q1")
                        and not dry["paired_decode_dispatch"] and not dry["expert_capture_requested"]
                        and not dry["nvtx_requested"] and dry.get("cuda_profile_every") is None
                        and request_["prompt_tokens"] == 32 and request_["max_tokens"] == 4
                        and not request_["generation_executed"],
                        f"preflight identity differs under {leg.name}/{repeat}")
        arms[k, capture] = (leg, argv)
    for k in (0, 5):
        off, on = (ops.bench.comparable_argv(arms[k, capture][1]) for capture in (False, True))
        for flag in ("--round-trace", "--hy4-coarse-phases"):
            i = on.index(flag)
            del on[i:i+2]
        ops.require(off == on, "twins differ in more than their observers")
    ops.save(root / "preflight.json", dict(passed=True, launch_order=[label(*a) for a in ORDER],
                                          requests_per_process=6, cuda_opened=False, elf_sha256=plan["elf_sha256"]))
    return arms


def wire_check(path, expected, fields=phases.WIRE_FIELDS):
    with path.open("rb") as stream:
        wire = ops.bench.stream(stream, ops.bench.SERVED_ID)
        ops.require(not stream.read().strip(), f"unexpected data after HTTP [DONE] in {path}")
    ops.require(all(wire[key] == expected[key] for key in fields), "cold HTTP output, usage or finish differs")
    return wire


def live_arm(plan, arm, calls, k, capture, rig, expected):
    leg, argv = arm
    ops.native.no_owner()
    ops.require(ops.gpu_state(plan) == rig, "GPU identity drifted between C1 modes")
    env = {name: os.environ.get(name) for name in ops.DEVICE_ENV}
    ops.require(env["CUDA_VISIBLE_DEVICES"] in (None, "0,1", ",".join(row[1] for row in rig))
                and env["LD_PRELOAD"] is None, "unexpected CUDA mapping or preload")
    ops.save(leg / "rig.json", {"columns": ops.POWER_FIELDS, "devices": rig, "environment": env})
    ops.native.observe_storage(ROOT, argv, leg, time.monotonic() + 90)
    rounds = leg / "rounds.jsonl" if capture else None
    responses = []
    with (leg / "server.log").open("xb") as log, (leg / "owned-process-samples.jsonl").open("x") as samples:
        launch_ns = time.monotonic_ns()
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        worker = ops.native.Worker(proc, argv, {row[1] for row in rig}, False, samples)
        try:
            deadline = time.monotonic() + STARTUP_SECONDS
            while time.monotonic() < deadline:
                if worker.sample() and ops.native.idle(ops.native.get_health(ops.bench)):
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("native worker failed external health deadline")
            elapsed = (time.monotonic_ns() - launch_ns) / 1e9
            frozen, instance = ops.bench.process_info(worker.pid, ops.URL)
            ops.require(ops.bench.attest(frozen, worker.pid, 5, require_http_instance=True)[1] == instance
                        and frozen["binary_sha256"] == plan["elf_sha256"]
                        and worker.identify(worker.pid)["argv"] == argv,
                        "live PID, argv or ELF differs")
            process = dict(frozen=frozen, instance=instance, argv=argv)
            ops.save(leg / "process.json", process)
            with (leg / "startup-trace.jsonl").open() as source:
                startup = json.loads(source.readline())["identity"]
            ops.evidence.process_contract(process, startup)
            ops.require(frozen["artifacts"] == {key: plan["artifacts"][key] for key in frozen["artifacts"]}
                        and frozen["round_trace"] is capture and not frozen["trace_experts"]
                        and startup.get("coarse_phases", False) is capture, "live artifact or observer differs")
            ops.save(leg / "ready.json", dict(startup_seconds=elapsed, process_epoch=instance["process_epoch"]))
            for i, [wave] in enumerate(calls["waves"]):
                out = leg / f"{i:02d}-single"
                out.mkdir()
                ops.boundary_snapshot(plan, out, worker, time.monotonic() + 30, "before", rig)
                packet = out / "packet.json"
                ops.save(packet, dict(workload="c1-short", calls=wave, process=process,
                                      trace=str(rounds) if rounds else None, timeout=REQUEST_SECONDS))
                ops.native.stage_run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--wave-client", str(packet)],
                    out / "client.log", time.monotonic() + REQUEST_SECONDS + 20,
                    lambda: worker.sample(require_ready=True), cwd=ROOT)
                ops.boundary_snapshot(plan, out, worker, time.monotonic() + 30, "after", rig)
                sample, = ops.read(out / "wave.json")["samples"]
                wire = wire_check(out / "lane-00/response.sse", expected[i]["wire"])
                ops.require(sample["response_id"] == wire["response_id"]
                            and sample["request_sha256"] == wave[0]["request_sha256"]
                            and sample["raw_sse_sha256"] == ops.native.digest(out / "lane-00/response.sse")
                            and 0 < sample["http_ttft_content_s"] <= sample["http_wall_s"],
                            "C1 timing or request identity differs")
                responses.append(sample)
            if capture:
                join = dict(replies=responses, expected=expected, instance=instance["instance_id"],
                            process_epoch=instance["process_epoch"], k=k, pid=worker.pid)
                ops.save(leg / "join.json", join)
                report = phases.analyze(leg / "phases.jsonl", rounds, **join)
                report["uuid_and_pci_by_rank"] = [row[1:3] for row in rig]
                ops.save(leg / "phases-report.json", report)
            return process, responses
        finally:
            try:
                worker.stop_worker()
            finally:
                ops.native.scoped_stop(proc)
            released_by = time.monotonic() + 12
            while time.monotonic() < released_by and (ops.native.listener() is not None or ops.native.compute_owners()):
                time.sleep(.25)
            ops.native.no_owner()
            ops.save(leg / "stop.json", dict(pid=proc.pid, exit_code=proc.returncode, owned_resources_released=True))


def compare(plan, results):
    ops.require(set(results) == set(ORDER), "missing or unexpected C1 arm")
    epochs = {p["instance"]["process_epoch"] for p, _ in results.values()}
    instances = {p["instance"]["instance_id"] for p, _ in results.values()}
    ops.require(len(epochs) == len(instances) == len(ORDER), "an observer reused a native instance or process epoch")
    clock = results[0, False][1][0]["http_clock"]
    for process, replies in results.values():
        identity = process["instance"]
        phases.http_epoch(replies, identity["instance_id"], identity["process_epoch"])
        previous_done = -1
        for repetition, reply in enumerate(replies):
            send, _, done = phases.http_window(reply, clock)
            ops.require(reply["repetition"] == repetition and previous_done <= send,
                        "invalid C1 repetition or overlapping HTTP waves")
            previous_done = done
    policies = {}
    for k in (0, 5):
        (ordinary, left), (diagnostic, right) = (results[k, profile] for profile in (False, True))
        ops.require(ordinary["frozen"]["binary_sha256"] == diagnostic["frozen"]["binary_sha256"] == plan["elf_sha256"],
                    "ordinary and diagnostic ELF differ")
        entries = []
        for a, b in zip(left, right, strict=True):
            ops.require(a["repetition"] == b["repetition"] and a["request_sha256"] == b["request_sha256"]
                        and a["prompt_ids_sha256"] == b["prompt_ids_sha256"]
                        and a["response_id"] != b["response_id"]
                        and all(a[key] == b[key] for key in phases.WIRE_FIELDS), "matched cold twins differ")
            entries.append(dict(request_sha256=a["request_sha256"], repetition=a["repetition"],
                                response_ids=[a["response_id"], b["response_id"]],
                                process_epochs=[a["process_epoch"], b["process_epoch"]],
                                output_ids=a["output_ids"],
                                http_clock=[a["http_clock"], b["http_clock"]],
                                ordinary_http_wall_s=a["http_wall_s"], diagnostic_http_wall_s=b["http_wall_s"],
                                ordinary_http_ttft_s=a["http_ttft_content_s"], diagnostic_http_ttft_s=b["http_ttft_content_s"],
                                diagnostic_to_ordinary_wall_ratio=b["http_wall_s"] / a["http_wall_s"]))
        policies[label(k, False)] = dict(requests=entries, median_diagnostic_to_ordinary_wall_ratio=statistics.median(
            e["diagnostic_to_ordinary_wall_ratio"] for e in entries))
    return dict(schema="hy4.c1_comparison.v2", passed=True, elf_sha256=plan["elf_sha256"], policies=policies,
                launch_order=[label(*arm) for arm in ORDER],
                ratio_scope="One fresh process per arm in fixed order. Diagnostic includes round and coarse observers.",
                physical_dram_bytes=None,
                physical_l2_bytes=None, whole_serving_efficiency=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--desktop-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--wave-client", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.wave_client:
        ops.capture_wave(ops.ORIGIN, args.wave_client, args.wave_client.parent, stream_capture=http_clock.capture)
        return
    if args.run is None:
        parser.error("--run is required")
    plan = ops.read(ROOT / "campaign.json")
    calls = ops.read(ROOT / "bodies/c1-short.json")
    expected = ops.read(ROOT / "w20-expected.json")
    args.run.mkdir(mode=0o700)
    try:
        arms = preflight(plan, calls, args.run, args.desktop_root)
        if args.execute:
            rig = ops.gpu_state(plan)
            results = {}
            for k, capture in ORDER:
                results[k, capture] = live_arm(plan, arms[k, capture], calls, k, capture, rig, expected[str(k)])
            ops.save(args.run / "comparison.json", compare(plan, results))
    except Exception as exc:
        ops.save(args.run / "failure.json", dict(passed=False, error=str(exc), type=type(exc).__name__))
        raise


if __name__ == "__main__":
    main()
