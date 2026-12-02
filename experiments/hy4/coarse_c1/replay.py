#!/usr/bin/env python3
"""Replay the sealed C1 analyzer, W20 evidence and trained-slice loopback receipts."""

import argparse
import hashlib
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def must_reject(run, message):
    try:
        run()
    except (RuntimeError, ValueError) as error:
        if message not in str(error):
            raise AssertionError(f"Expected {message!r}, got {error}") from error
        return str(error)
    raise AssertionError(f"Accepted damaged input: {message}")


def sequence_damage(rows, native, join):
    rid = join["replies"][0]["response_id"]
    host = [r for r in rows if r["record"] == "host_span" and r["scope"]["response_id"] == rid]
    prefill = next(r for r in host if r["phase"] == "prefill_wall")
    round_zero = next(r for r in host if r["phase"] == "round_wall" and r["scope"]["round"] == 0)
    end = round_zero["end_ns"]
    earlier = prefill["start_ns"] - round_zero["start_ns"]
    later = end - prefill["end_ns"]
    for row in host:
        shift = earlier if row["scope"]["round"] == 0 else 0
        if row["scope"]["phase"] in ("prefill_wall", "prefill", "initial_proposal"):
            shift = later
        row["start_ns"] += shift
        row["end_ns"] += shift
    assert round_zero["end_ns"] <= prefill["start_ns"]


def swap_fences(rows, _native, join):
    rid = join["replies"][0]["response_id"]
    source, destination = (next(r for r in rows if r.get("phase") == name
                                and r["scope"]["response_id"] == rid and r["scope"]["phase"] == "prefill")
                           for name in ("handoff_source_fence", "handoff_destination_fence"))
    for key in ("start_ns", "end_ns"):
        source[key], destination[key] = destination[key], source[key]


def terminal_proposal(_rows, native, join):
    native[0]["rounds"][-1]["next_proposal_count"] = 5
    join["expected"][0]["decision"]["rounds"][-1]["next_proposal_count"] = 5


def late_first_callback(_rows, _native, join):
    reply = join["replies"][0]
    clock = reply["http_clock"]
    assert clock["first_content_ns"] < clock["done_ns"]
    clock["first_parsed_ns"] = clock["done_ns"] + 1
    clock["done_parsed_ns"] = max(clock["done_parsed_ns"], clock["first_parsed_ns"])


def device(rows, name):
    return next(row for row in rows if row["record"] == "device_span" and row["phase"] == name)


def handoff(rows):
    return next(row for row in rows if row["record"] == "token_handoff")


def damage_matrix(phases, leg, join, out):
    rows = phases.jsonl(leg / "phases.jsonl", 8 * 1024 * 1024)
    native = phases.jsonl(leg / "rounds.jsonl", 1024 * 1024)
    mutants = [
        ("round-before-prefill", sequence_damage, "misordered or overlapping round_wall"),
        ("swapped-fences", swap_fences, "misordered or overlapping handoff_destination_fence"),
        ("zero-peer-copy", lambda r, n, j: device(r, "handoff_peer").update(cuda_ms=0.0), "nonpositive"),
        ("zero-target-launch", lambda r, n, j: device(r, "target_rank0").update(cuda_ms=0.0), "nonpositive"),
        ("missing-launch", lambda r, n, j: r.remove(device(r, "target_head")), "device phases"),
        ("missing-copy", lambda r, n, j: r.remove(device(r, "target_logits_d2h")), "device phases"),
        ("foreign-round-id", lambda r, n, j: n[0]["rounds"][0].update(round_id="foreign/0"), "round owner"),
        ("foreign-scheduler-id", lambda r, n, j: handoff(r).update(worker_id=99), "response IDs differ"),
        ("foreign-phase-id", lambda r, n, j: device(r, "target_rank0")["scope"].update(response_id="foreign"),
         "response IDs differ"),
        ("wrong-k", lambda r, n, j: n[0].update(k=17), "wrong C1 policy"),
        ("zero-native-round", lambda r, n, j: n[0]["rounds"][0].update(elapsed_ms=0), "round owner"),
        ("long-native-round", lambda r, n, j: n[0]["rounds"][0].update(elapsed_ms=1e6), "exceeds its host span"),
        ("wrong-round-count", lambda r, n, j: n[0]["rounds"].pop(), "round count"),
        ("terminal-proposal", terminal_proposal, "terminal proposal suppression"),
        ("late-first-content-callback", late_first_callback, "first-content callback follows a later SSE read"),
        ("foreign-time-namespace", lambda r, n, j: j["replies"][0]["http_clock"].update(time_namespace="time:[42]"),
         "do not share CLOCK_MONOTONIC"),
        ("wrong-anchor", lambda r, n, j: handoff(r).update(token_ids=[123]), "scheduler token handoff"),
    ]
    report = {}
    for name, damage, message in mutants:
        changed_rows, changed_native, changed_join = deepcopy((rows, native, join))
        damage(changed_rows, changed_native, changed_join)
        target = out / name
        target.mkdir()
        phase_path = target / "phases.jsonl"
        round_path = target / "rounds.jsonl"
        dump_rows(phase_path, changed_rows)
        dump_rows(round_path, changed_native)
        dump(target / "join.json", changed_join)
        report[name] = must_reject(lambda: phases.analyze(phase_path, round_path, **changed_join), message)
    return report


def replay_archive(staged, archive, mode, expected, calls, pins):
    ordinary, traced = mode
    summary = {}
    for label in (ordinary, traced):
        leg = archive / label
        process = load(leg / "process.json")
        startup = json.loads((leg / "startup-trace.jsonl").read_bytes().splitlines()[0])["identity"]
        staged.ops.evidence.process_contract(process, startup)
        samples = []
        for i, (call, fixture) in enumerate(zip(calls, expected, strict=True)):
            wave = leg / f"c1-short/{i:02d}-single"
            raw = wave / "lane-00/response.sse"
            request = wave / "lane-00/request.json"
            inputs = [wave / "wave.json", raw, request]
            sample, = load(inputs[0])["samples"]
            wire = staged.wire_check(raw, fixture["wire"])
            assert sample["raw_sse_sha256"] == staged.ops.native.digest(raw)
            assert sample["request_sha256"] == call["request_sha256"] == staged.ops.native.digest(request)
            assert sample["prompt_ids_sha256"] == call["prompt_ids_sha256"] == fixture["prompt_ids_sha256"]
            assert all(wire[key] == sample[key] for key in (*staged.phases.WIRE_FIELDS, "response_id"))
            rows = []
            if label == traced:
                trace = wave / "rounds.jsonl"
                inputs.append(trace)
                rows = staged.phases.jsonl(trace, 1024 * 1024)
                assert len(rows) == 1 and staged.phases.fingerprint(rows[0]) == fixture["decision"]
                staged.phases.verify_rounds(rows[0], wire, process["frozen"]["k"])
            for path in inputs:
                assert staged.ops.native.digest(path) == pins[f"routes-first/{path.relative_to(archive)}"]
            staged.ops.evidence.join_wave(staged.ops.inventory(), [call], [sample], rows, process)
            samples.append(sample)
        identity = process["instance"]
        staged.phases.http_epoch(samples, identity["instance_id"], identity["process_epoch"])
        summary[label] = dict(requests=len(samples), decisions_checked=label == traced,
                              output_ids=samples[0]["output_ids"],
                              median_historical_wall_s=statistics.median(s["http_wall_s"] for s in samples),
                              median_historical_ttft_s=statistics.median(s["http_ttft_content_s"] for s in samples))
    return summary


def replay_mock(staged, plan, archive, traced, leg, k, expected, calls, out):
    phases, ops = staged.phases, staged.ops
    rows = phases.jsonl(leg / "phases.jsonl", 8 * 1024 * 1024)
    native_rows = phases.jsonl(leg / "rounds.jsonl", 1024 * 1024)
    header = rows[0]
    instance, epoch = header["instance_id"], header["host_clock"]["process_epoch"]
    process = load(archive / traced / "process.json")
    process["instance"].update(instance_id=instance, process_epoch=epoch)
    process["frozen"].update(trace_experts=False, binary_sha256=plan["elf_sha256"])
    replies = []
    for i, (native, fixture, call) in enumerate(zip(native_rows, expected, calls, strict=True)):
        raw = leg / f"{i:02d}.sse"
        reply = load(leg / f"{i:02d}.json")
        wire = staged.wire_check(raw, fixture["wire"])
        assert all(wire[key] == reply[key] for key in (*phases.WIRE_FIELDS, "response_id"))
        reply.update(process_epoch=epoch, repetition=i, request_sha256=call["request_sha256"],
                     prompt_ids_sha256=call["prompt_ids_sha256"], raw_sse_sha256=ops.native.digest(raw))
        # The CUDA mock has no RoPE manifest; supply the frozen field only in this adapter replay.
        adapter_native = dict(native, rope_phase_cache=process["frozen"]["rope_phase_cache"])
        joined, groups = ops.evidence.join_wave(ops.inventory(), [call], [reply], [adapter_native], process)
        assert joined[0]["trace"] and not groups
        replies.append(reply)
    join = dict(replies=replies, expected=expected, instance=instance, process_epoch=epoch, pid=header["pid"], k=k)
    dump(out / "join.json", join)
    report = phases.analyze(leg / "phases.jsonl", leg / "rounds.jsonl", **join)
    dump(out / "phases-report.json", report)
    intervals = [row for row in rows if row["record"] == "device_span"]
    assert len(intervals) == 6 * (74 if k else 20)
    assert report["native_round_count"] == 18
    assert all(len(r["scheduler_handoffs"]) == 4 for r in report["requests"])
    for request in report["requests"]:
        for name in ("before_first_content", "after_first_content"):
            part = request[name]
            assert (sum(part["host_phases_ns"].values()) + part["outside_native_request_ns"]
                    + part["native_between_phases_ns"] == part["wall_ns"])
    # Place first content in a known drain to prove deterministic clipping on both sides.
    overlap_join = deepcopy(join)
    reply = overlap_join["replies"][0]
    drain = next(r for r in rows if r.get("phase") == "target_rank0_drain"
                 and r["scope"]["response_id"] == reply["response_id"] and r["scope"]["round"] == 0)
    first = (drain["start_ns"] + drain["end_ns"]) // 2
    reply["http_clock"].update(first_content_ns=first, first_parsed_ns=first)
    reply["http_ttft_content_s"] = (first - reply["http_clock"]["send_ns"]) / 1e9
    overlap = phases.analyze(leg / "phases.jsonl", leg / "rounds.jsonl", **overlap_join)["requests"][0]
    key = "verify/0/0/target_rank0_drain"
    assert overlap["before_first_content"]["nested_host_phases_ns"][key] == first - drain["start_ns"] > 0
    assert overlap["after_first_content"]["nested_host_phases_ns"][key] == drain["end_ns"] - first > 0
    return process, replies, dict(requests=len(replies), native_rounds=report["native_round_count"],
                                  positive_device_spans=len(intervals), output_ids=replies[0]["output_ids"],
                                  round_0_overlaps_first_content_count=sum(
                                      r["before_first_content"]["host_phases_ns"]["round_0"] > 0
                                      and r["after_first_content"]["host_phases_ns"]["round_0"] > 0
                                      for r in report["requests"]),
                                  damage=damage_matrix(phases, leg, join, out))


def comparison_contract(staged, plan, archive, modes, mock):
    # Archived off-mode replies have no v2 clock. The structural test supplies generated epochs
    # and borrows timing from the corresponding mock stream without publishing a latency result.
    combined = {}
    for k, (ordinary, _) in modes.items():
        process, replies = mock[k]
        combined[k, True] = deepcopy((process, replies))
        combined[k, False] = deepcopy((load(archive / ordinary / "process.json"), replies))
    for i, (process, replies) in enumerate(combined.values(), 1):
        identity = process["instance"]
        boot = replies[0]["http_clock"]["boot_id"]
        identity["process_epoch"] = f"{boot}/{i}/1"
        process["frozen"]["binary_sha256"] = plan["elf_sha256"]
        prefix = hashlib.sha256(identity["instance_id"].encode()).hexdigest()[:24]
        for j, row in enumerate(replies, 1):
            row.update(process_epoch=identity["process_epoch"], response_id=f"chatcmpl-{prefix}-{j}")
    report = staged.compare(plan, combined)
    assert all(len(policy["requests"]) == 6 for policy in report["policies"].values())
    replies = combined[0, False][1]
    response_id = replies[1]["response_id"]
    replies[1]["response_id"] = replies[0]["response_id"]
    duplicate = must_reject(lambda: staged.compare(plan, combined), "duplicate")
    replies[1]["response_id"] = response_id
    replies[1]["process_epoch"] = combined[0, True][0]["instance"]["process_epoch"]
    foreign = must_reject(lambda: staged.compare(plan, combined), "foreign process epoch")
    return dict(compared_pairs=12, duplicate_ordinary_id=duplicate, foreign_ordinary_epoch=foreign)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "archive", "mock", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    serve = args.stage.resolve() / "payload/serve"
    sys.path.insert(0, str(serve))
    import followup as staged

    args.output.mkdir(mode=0o700)
    plan, expected = (load(serve / name) for name in ("campaign.json", "w20-expected.json"))
    calls = [wave[0][0] for wave in load(serve / "bodies/c1-short.json")["waves"]]
    pins = load(serve / "provenance/w20-source-pins.json")["files"]
    modes = {0: ("01-a-plain-q1-off", "02-a-plain-q1-routes"), 5: ("03-a-serial-q1-off", "04-a-serial-q1-routes")}
    mock, historic, summary = {}, {}, {}
    for k, names in modes.items():
        fixtures = expected[str(k)]
        historic.update(replay_archive(staged, args.archive, names, fixtures, calls, pins))
        name = "serial-k5" if k else "plain-k0"
        out = args.output / name
        out.mkdir()
        process, replies, receipt = replay_mock(
            staged, plan, args.archive, names[1], args.mock / name, k, fixtures, calls, out)
        mock[k], summary[name] = (process, replies), receipt
    result = dict(archive=historic, mock=summary, comparison=comparison_contract(staged, plan, args.archive, modes, mock))
    dump(args.output / "replay-summary.json", result)
    print(args.output / "replay-summary.json")


if __name__ == "__main__":
    main()
