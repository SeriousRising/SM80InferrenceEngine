#!/usr/bin/env python3
"""Validate a complete serialized C1 epoch and account for its observed spans."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import isfinite
from pathlib import Path


RANK0 = ("target_rank0", None)
TARGET_DEVICE = [RANK0, ("handoff_peer", None), ("target_rank1", None),
                 ("target_head", 0), ("target_logits_d2h", 0)]
TARGET_HOST = ["handoff_wall", "target_rank0_drain", "target_logits_fence", "target_rank1_drain"]
HANDOFF_HOST = ["handoff_source_fence", "handoff_destination_fence"]
DFLY_DEVICE = [("dfly_backbone", None)] + [
    (name, i) for i in range(5) for name in ("dfly_correction", "dfly_head", "dfly_draw")
] + [("dfly_record_d2h", 0), ("dfly_block", None)]
DFLY_HOST = ["dfly_record_fence", "dfly_drain"]
ROUND_FIELDS = ("index", "verification_policy", "proposed_ids", "accepted", "emitted_ids",
                "target_forward_count", "target_forward_rows", "verify_rows", "next_proposal_count")
WIRE_FIELDS = ("output_ids", "content", "finish_reason", "cached_tokens", "prompt_tokens", "completion_tokens")
CLOCK_TOLERANCE_MS = 0.010  # Cumulative event quantization across the disjoint spans.
CLOCK_FIELDS = ("name", "boot_id", "time_namespace")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(0 < len(raw) <= limit and raw.endswith(b"\n"), f"incomplete or oversized JSONL: {path}")
    return [json.loads(line) for line in raw.splitlines()]


def fingerprint(native):
    return {"prefill_output_ids": native["prefill_output_ids"],
            "prefill_proposal_count": native["prefill_proposal_count"],
            "rounds": [{key: row[key] for key in ROUND_FIELDS} for row in native["rounds"]]}


def wall(row):
    return (row["end_ns"] - row["start_ns"]) / 1e6


def partition(parent, children):
    """Return serial host gaps. The children must be disjoint and inside the parent."""
    end = parent["start_ns"]
    gaps = []
    for row in children:
        require(end <= row["start_ns"] <= row["end_ns"] <= parent["end_ns"],
                f"misordered or overlapping {row['phase']} within {parent['phase']}")
        gaps.append((row["start_ns"] - end) / 1e6)
        end = row["end_ns"]
    return sum(gaps) + (parent["end_ns"] - end) / 1e6


def residual(host_ms, device_ms):
    require(device_ms <= host_ms + CLOCK_TOLERANCE_MS,
            f"stream intervals {device_ms:.6f} ms exceed enclosing host wall {host_ms:.6f} ms")
    return [0.0, max(0.0, host_ms - device_ms + CLOCK_TOLERANCE_MS)]


def duration(row, start, end):
    return max(0, min(end, row["end_ns"]) - max(start, row["start_ns"]))


def response_owner(instance, rid):
    prefix = "chatcmpl-" + hashlib.sha256(instance.encode()).hexdigest()[:24] + "-"
    worker = rid.removeprefix(prefix)
    require(rid.startswith(prefix) and worker.isascii() and worker.isdecimal()
            and int(worker) > 0 and str(int(worker)) == worker, "response ID belongs to a different worker epoch")
    return int(worker)


def http_epoch(replies, instance, process_epoch):
    require(len(replies) == 6, "need exactly six HTTP samples in one process")
    owners = [response_owner(instance, row["response_id"]) for row in replies]
    require(all(a < b for a, b in zip(owners, owners[1:]))
            and all(row["process_epoch"] == process_epoch for row in replies),
            "duplicate or misordered response ID or foreign process epoch")
    return owners


def http_window(http, clock):
    client = http["http_clock"]
    require(client["name"] == "CLOCK_MONOTONIC"
            and all(client[field] == clock[field] for field in CLOCK_FIELDS)
            and http["process_epoch"].split("/", 1)[0] == client["boot_id"]
            and type(client["resolution_ns"]) is int and client["resolution_ns"] > 0,
            "HTTP client and native worker do not share CLOCK_MONOTONIC")
    send, first, done, first_parse, done_parse = (client[key] for key in (
        "send_ns", "first_content_ns", "done_ns", "first_parsed_ns", "done_parsed_ns"))
    require(all(type(n) is int for n in (send, first, done, first_parse, done_parse))
            and 0 < send < first <= done <= done_parse and first <= first_parse <= done_parse,
            "invalid HTTP send, first content or complete SSE time")
    require(first == done or first_parse <= done,
            "first-content callback follows a later SSE read")
    for name, value in (("http_wall_s", (done - send) / 1e9), ("http_ttft_content_s", (first - send) / 1e9)):
        require(http[name] == value, f"{name} disagrees with the observed boundaries")
    return send, first, done


def split_wall(start, first, done, native, schedule, details):
    bins = (("before_first_content", start, first), ("after_first_content", first, done))
    result = {}
    for label, left, right in bins:
        top = {name: duration(span, left, right) for name, span in schedule.items()}
        covered = sum(top.values())
        lifetime = duration(native, left, right)
        require(covered <= lifetime <= right - left, "invalid wall partition")
        result[label] = dict(wall_ns=right - left, host_phases_ns=top,
                             native_between_phases_ns=lifetime - covered,
                             outside_native_request_ns=right - left - lifetime,
                             nested_host_phases_ns={name: duration(span, left, right)
                                                    for name, span in details.items()})
    return result


class Request:
    def __init__(self, native, rows, clocks):
        self.native = native
        self.hosts, self.devices = {}, defaultdict(list)
        for row in rows:
            scope = row["scope"]
            require(scope["group_id"] is None and scope["slot"] == native["residency"]["slot"],
                    "capture contains paired work or a foreign slot")
            key = scope["phase"], scope["round"], scope["forward_index"]
            if row["record"] == "host_span":
                named = (*key, row["phase"])
                require(named not in self.hosts and type(row["start_ns"]) is int
                        and type(row["end_ns"]) is int and 0 <= row["start_ns"] <= row["end_ns"],
                        "duplicate or invalid host interval")
                self.hosts[named] = row
            else:
                phase = row["phase"]
                rank = 0 if (phase, row["index"]) == RANK0 else 1
                actual = row["rank"], row["device"], row["context"], row["stream"]
                elapsed = row["cuda_ms"]
                require(actual == clocks[rank] and type(elapsed) in (int, float)
                        and isfinite(elapsed) and elapsed > 0, f"nonpositive or invalid CUDA interval for {phase}")
                self.devices[key].append(row)
        self.details = {
            "/".join("-" if part is None else str(part) for part in key): span
            for key, span in self.hosts.items()
            if key[-1] not in ("request_attach", "request_finish", "prefill_wall", "round_wall")
        }

    def host(self, key, name):
        row = self.hosts.pop((*key, name), None)
        require(row is not None, f"missing {name} for {key}")
        return row

    def device(self, key, expected, rows=None, past=None):
        got = self.devices.pop(key, [])
        require([(r["phase"], r["index"]) for r in got] == expected,
                f"incomplete or misordered device phases for {key}")
        if rows is not None:
            require(all(r["scope"]["rows"] == rows and r["scope"]["prefill_start"] == past for r in got),
                    "phase rows or prefill start differ from native ticket")
        return got

    def target(self, key, rows, past=None):
        target = self.host(key, "target_wall")
        phases = self.device(key, TARGET_DEVICE, rows, past)
        nested = [self.host(key, name) for name in TARGET_HOST]
        handoff = nested[0]
        fences = [self.host(key, name) for name in HANDOFF_HOST]
        gap = partition(target, nested)
        handoff_gap = partition(handoff, fences)
        device_ms = sum(r["cuda_ms"] for r in phases)
        receipt = dict(wall_ms=wall(target), unassigned_nonstream_ms_bounds=residual(wall(target), device_ms),
                       device=phases, nested_host_ms={r["phase"]: wall(r) for r in nested + fences},
                       host_outside_nested_ms=gap, handoff_outside_fences_ms=handoff_gap)
        residual(wall(handoff), phases[1]["cuda_ms"])
        return target, receipt

    def proposal(self, key):
        proposal = self.host(key, "proposal_wall")
        phases = self.device(key, DFLY_DEVICE)
        spans = [self.host(key, name) for name in DFLY_HOST]
        partition(proposal, spans)
        block = phases[-1]["cuda_ms"]
        children = sum(r["cuda_ms"] for r in phases[:-1])
        return proposal, dict(wall_ms=wall(proposal), device=phases,
                              unassigned_block_ms_bounds=residual(block, children),
                              unassigned_nonstream_ms_bounds=residual(wall(proposal), block),
                              nested_host_ms={r["phase"]: wall(r) for r in spans})

    def report(self, handoffs, http, clock):
        native = self.native
        attach = self.host(("request_attach", None, None), "request_attach")
        finish = self.host(("request_finish", None, None), "request_finish")
        prefill = self.host(("prefill_wall", None, None), "prefill_wall")
        key = ("prefill", None, None)
        forward, = native["prefill_forwards"]
        require(forward["rows"] == 32 and forward["past"] == 0 and forward["head"] == "last"
                and forward.get("pair") is None, "expected one cold full-prompt ticket")
        target, target_receipt = self.target(key, forward["rows"], forward["past"])
        host = [self.host(key, name) for name in ("prefill_stage", "prefill_sample", "cache_commit")]
        initial = None
        if native["prefill_proposal_count"]:
            proposal, initial = self.proposal(("initial_proposal", None, None))
            host.append(proposal)
        prefill_result = dict(wall_ms=wall(prefill), target=target_receipt, initial_proposal=initial,
                              host_ms={r["phase"]: wall(r) for r in host},
                              unassigned_host_wall_ms=partition(prefill, [host[0], target, *host[1:]]))

        rounds, schedule = [], {"attach": attach, "prefill": prefill}
        for i, step in enumerate(native["rounds"]):
            round_wall = self.host(("round_wall", i, None), "round_wall")
            schedule[f"round_{i}"] = round_wall
            require(step["elapsed_ms"] <= wall(round_wall) + CLOCK_TOLERANCE_MS,
                    "native round elapsed exceeds its host span")
            segments, forwards = [], []
            for j, rows in enumerate(step["target_forward_rows"]):
                require(rows == 1, "expected native singleton verification")
                key = ("verify", i, j)
                target, receipt = self.target(key, rows)
                host = [self.host(key, name) for name in ("verify_stage", "verify_decision",
                                                          "cache_commit", "host_commit")]
                segments.extend([host[0], target, *host[1:]])
                forwards.append(dict(index=j, target=receipt, host_ms={r["phase"]: wall(r) for r in host}))
            next_proposal = None
            if step["next_proposal_count"]:
                proposal, next_proposal = self.proposal(("next_proposal", i, None))
                segments.append(proposal)
            rounds.append(dict(index=i, wall_ms=wall(round_wall), native_round_ms=step["elapsed_ms"],
                               forwards=forwards, next_proposal=next_proposal,
                               unassigned_host_wall_ms=partition(round_wall, segments)))
        require(not self.hosts and not self.devices, "unexpected leftover phases")
        schedule["finish"] = finish
        begin, end = attach["start_ns"], finish["end_ns"]
        internal = dict(phase="request_lifecycle", start_ns=begin, end_ns=end)
        idle = partition(internal, schedule.values())
        send, first, done = http_window(http, clock)
        require(send <= begin <= end <= done, "native lifetime lies outside its causal HTTP request")
        emissions = [native["prefill_output_ids"], *(step["emitted_ids"] for step in native["rounds"])]
        boundaries = [prefill, *(schedule[f"round_{i}"] for i in range(len(rounds) - 1)), finish]
        next_starts = [schedule[f"round_{i}"]["start_ns"] for i in range(len(rounds))] + [done]
        require(len(handoffs) == len(emissions), "missing or duplicate scheduler handoffs")
        for marker, tokens, prior, following in zip(handoffs, emissions, boundaries, next_starts, strict=True):
            lo, hi = marker["start_ns"], marker["end_ns"]
            require(type(lo) is int and type(hi) is int and prior["end_ns"] <= lo <= hi <= following
                    and marker["token_ids"] == tokens, "misordered or foreign scheduler token handoff")
        anchor = handoffs[0]
        require(anchor["start_ns"] <= first, "client content precedes the scheduler anchor handoff")
        client_boundary = http["http_clock"]
        return dict(response_id=native["response_id"], process_epoch=http["process_epoch"],
                    request_sha256=http["request_sha256"], raw_sse_sha256=http["raw_sse_sha256"],
                    output_ids=native["output_ids"], k=native["k"], native_round_count=len(rounds),
                    prefill=prefill_result, rounds=rounds, host_timeline_ns=[begin, end], host_wall_ms=wall(internal),
                    attach_ms=wall(attach), finish_ms=wall(finish), native_between_phases_ms=idle,
                    host_ranges_ns={name: [row["start_ns"], row["end_ns"]] for name, row in schedule.items()},
                    http_clock=client_boundary, scheduler_handoffs=handoffs,
                    http_wall_ms=(done - send) / 1e6, http_ttft_content_ms=(first - send) / 1e6,
                    http_after_first_content_ms=(done - first) / 1e6,
                    send_to_native_attach_ns=begin - send, native_finish_to_done_ns=done - end,
                    anchor_to_first_content_ns_bounds=[max(0, first - anchor["end_ns"]), first - anchor["start_ns"]],
                    client_parse_lag_ns=[client_boundary["first_parsed_ns"] - first,
                                         client_boundary["done_parsed_ns"] - done],
                    **split_wall(send, first, done, internal, schedule, self.details))


def verify_rounds(native, http, k):
    rounds = native["rounds"]
    output = http["output_ids"]
    rid = http["response_id"]
    policy = "serial-q1" if k else "plain-q1"
    require(type(native["k"]) is int and native["k"] == k and native["verification_policy"] == policy
            and len(output) == 4 and native["prefill_output_ids"] == output[:1]
            and native["prefill_proposal_count"] == k and len(rounds) == 3,
            "wrong C1 policy, output length, initial proposal or round count")
    for i, step in enumerate(rounds):
        elapsed = step["elapsed_ms"]
        next_count = k if i < len(rounds) - 1 else 0
        require(step["index"] == i and step["round_id"] == f"{rid}/{i}"
                and step["verification_policy"] == policy and step["group_timing"] is None
                and step["target_forward_count"] == 1 and step["target_forward_rows"] == [1]
                and step["verify_rows"] == 1 and type(elapsed) in (int, float)
                and isfinite(elapsed) and elapsed > 0, "wrong native round owner, forward count or elapsed time")
        require(len(step["proposed_ids"]) == k and step["next_proposal_count"] == next_count
                and step["emitted_ids"] == output[i + 1:i + 2],
                "round emissions or proposal counts differ, including terminal proposal suppression")


def analyze(phases_path, rounds_path, replies, expected, instance, process_epoch, pid, k, devices=(0, 1)):
    require(len(replies) == 6 and len(expected) == 6, "need exactly six matched cold C1 requests")
    header, ready, *rows = jsonl(phases_path, 8 * 1024 * 1024)
    clock = header["host_clock"]
    require(header["record"] == "header" and header["schema"] == "hy4.coarse_phases.v2"
            and header["instance_id"] == instance and list(devices) == header["devices"]
            and type(pid) is int and pid > 0 and header["pid"] == pid
            and clock["name"] == "CLOCK_MONOTONIC" and clock["process_epoch"] == process_epoch
            and process_epoch.rsplit("/", 2)[:2] == [clock["boot_id"], str(pid)]
            and type(clock["resolution_ns"]) is int and clock["resolution_ns"] > 0
            and k in (0, 5)
            and ready == {"record": "ready"}, "invalid phase capture header or worker identity")
    if rows and rows[-1] == {"record": "end"}:
        rows.pop()
    by_id = defaultdict(list)
    clocks, handoffs = {}, defaultdict(list)
    for row in rows:
        if row["record"] == "token_handoff":
            require(type(row["worker_id"]) is int and row["worker_id"] > 0, "invalid scheduler handoff owner")
            handoffs[row["worker_id"]].append(row)
            continue
        require(row["record"] in ("host_span", "device_span"), f"capture failed or is incomplete: {row}")
        if row["record"] == "device_span":
            rank = row["rank"]
            require(rank in (0, 1) and row["device"] == devices[rank]
                    and all(type(row[k]) is int and row[k] > 0 for k in ("context", "stream")),
                    "invalid rank, CUDA context or stream")
            device_clock = rank, row["device"], row["context"], row["stream"]
            require(clocks.setdefault(rank, device_clock) == device_clock, "clock identity changed during capture")
        by_id[row["scope"]["response_id"]].append(row)
    require(set(clocks) == {0, 1} and clocks[0][2] != clocks[1][2],
            "missing independent context clocks from both ranks")
    ids = [r["response_id"] for r in replies]
    owners = http_epoch(replies, instance, process_epoch)
    traces = jsonl(rounds_path, 1024 * 1024)
    require([r["response_id"] for r in traces] == ids and set(by_id) == set(ids)
            and list(handoffs) == owners, "native, scheduler, HTTP and device response IDs differ")
    result = []
    previous_end = -1
    for native, http, fixture, owner in zip(traces, replies, expected, owners, strict=True):
        rid = native["response_id"]
        require(native["schema"] == "hy4-rounds-v1" and native["instance_id"] == instance
                and native["output_ids"] == http["output_ids"]
                and native["prompt_ids_sha256"] == fixture["prompt_ids_sha256"] == http["prompt_ids_sha256"]
                and native["verification_policy"] == fixture["verification_policy"]
                and not native["nvtx_enabled"] and not native["routing_capture_in_timing"],
                "native IDs, policy or observer scope differs")
        verify_rounds(native, http, k)
        require(all(http[key] == fixture["wire"][key] for key in WIRE_FIELDS)
                and fingerprint(native) == fixture["decision"], "cold reply or native decisions changed")
        receipt = Request(native, by_id[rid], clocks).report(handoffs[owner], http, clock)
        require(previous_end <= http["http_clock"]["send_ns"], "C1 request lifetimes overlap")
        previous_end = http["http_clock"]["done_ns"]
        result.append(receipt)
    return dict(schema="hy4.c1_phase_report.v2", k=k, instance_id=instance, pid=pid,
                process_epoch=process_epoch, host_clock=clock, device_clock_by_rank=clocks,
                expected_requests=6, observed_requests=len(result), native_round_count=sum(r["native_round_count"] for r in result),
                input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (phases_path, rounds_path)},
                accounting="Host phases partition HTTP wall. Nested host spans and independent CUDA durations overlap parent spans.",
                timestamp_uncertainty="Clock resolution is nominal. Client reads include buffering and scheduling. "
                                      "The scheduler enqueue is bracketed by two observations. CUDA event duration is "
                                      "independent of the host clock.",
                requests=result,
                physical_dram_bytes=None, physical_l2_bytes=None, whole_serving_efficiency=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", type=Path)
    parser.add_argument("rounds", type=Path)
    parser.add_argument("join", type=Path, help="Instance, replies and six W20 fixtures")
    args = parser.parse_args()
    packet = json.loads(args.join.read_bytes())
    print(json.dumps(analyze(args.phases, args.rounds, **packet), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
