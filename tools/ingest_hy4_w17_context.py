"""Verify sealed W17 context workloads and replay their retained HTTP evidence offline."""

from collections import defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
from uuid import UUID

from experiments.hy4 import route_matrix, startup_trace
from tools import bench_hy4 as bench
from tools.assemble_hy4_baseline import FROZEN_ELF as ELF, Window, distribution, observation, process_record, request_metrics
from tools.ingest_hy4_phase3 import (
    ABSENT_METRICS, Evidence, SERVING_PACKS, WorkerClock, exclusive_lifetimes, guard_clocks,
    handback, operator_window, ownership_coverage, require, unix_ns, utc, verify_rig,
)
from tools.package_hy4_phase3_b import GROUPED, GROUPED_INVENTORY, ORIGINAL, ORIGINAL_MATRIX


CONTEXT = "window/w17-context-v2"
SEED_PIN = "63d8b5399dcd5647e6a740c03eeed9dbf37188d7680ce5c52a7cbc21440945c3"
CATALOG_PIN = "6d6c6d973340cb0179618f3c2d3e81974e2fdb56c8cd1d02bfaecbc1bffb8724"
SHORT_PINS = {
    "short-k0": "8162f4b7ee1b6c87c1d097ac56cfc0ad9f785622a8c6c107073544f01ce59794",
    "short-k5": "d130590e944f049dc13fb04b335cffa470770b34d7596e6517da362aeeb26645",
}
ORACLE_PIN = "c2f8ba028a0cad252c3b3d277a4a60d344ad217ea072a12978d68a0f649c5a39"
ROPE_PIN = "3d2ce7e5a907dd7cf3f24404505daa18dcfa611095b9e0d196e39bc94f9b8152"
DRAFT_FLAGS = ("--hy4-verify", "--dfly2-package", "--dfly2-manifest-sha256", "--dfly2-cubin",
               "--dfly2-cubin-sha256", "--dfly2-arithmetic")
RAW_FILES = {"response.sse", "sse-events.jsonl", "rounds.jsonl", "native-prompt-ids.u32le",
             "reply.utf8", "health-during.jsonl", "trace-source.json"}
PARTIAL = {"not_submitted", "timeout", "failed", "interrupted"}
EOS = route_matrix.EOS


@dataclass(frozen=True)
class Bundle:
    payload: Path
    pin: str
    plan_pin: str
    plan: dict
    jobs: dict
    members: dict
    cached: dict

    @property
    def job(self):
        return self.jobs["series"][self.plan["series"]]


def policy(k):
    return bench.launch_verification(k, "serial-q1" if k else None)


def call_name(call):
    return f"{call['cell']}-{call['repetition']:02d}-{call['phase']}"


def retain_cut(ids):
    if len(ids) >= 64:
        return (len(ids) - 1) // 64 * 64
    return next((i + 4 for i in range(len(ids) - 3)
                 if ids[i:i+3] == [120000, 3717, 120001] and ids[i+3] != EOS), 0)


def workload(evidence, root, pins, seed, original, codec):
    payload = root / "payload"
    path = payload / "inventory.json"
    inventory = evidence.read(path)
    pin = bench.sha(inventory)
    require(pin in pins, "unknown W17 context inventory")
    series, sealed = pins[pin]
    require(evidence.read(root / "inventory.sha256").decode().split() == [pin, "payload/inventory.json"],
            "W17 context inventory checksum differs")
    members = json.loads(inventory)
    for name, entry in members.items():
        evidence.read(payload / name, entry["sha256"])
    plan_pin = members["domains/context-plan.json"]["sha256"]
    plan = evidence.load(payload / "domains/context-plan.json", plan_pin)
    jobs = evidence.load(payload / "jobs.json", members["jobs.json"]["sha256"])
    k, profile, calls = (plan[key] for key in ("k", "profile", "calls"))
    require(plan["schema"] == "hy4-w17-context-plan/v1" and plan["series"] == series
            and plan["label"] == "w17-" + series and series.endswith(f"-k{k}")
            and plan["elf_sha256"] == members["domains/sm80-serve"]["sha256"] == ELF
            and plan["argv"] == original["argv"] and original["elf_sha256"] == ELF
            and plan["source_pins"] == {"grouped_inventory": GROUPED_INVENTORY, "original_launch": ORIGINAL_MATRIX,
                                       "baseline_matrix": SEED_PIN}
            and plan["prefix_entries"] == int(any(call["phase"] == "warm" for call in calls)),
            "context plan differs from the frozen W17 workload")
    if sealed:
        require([c["cell"] for c in calls] == sealed["cells"]
                and [c["input_tokens"] for c in calls] == sealed["input_tokens"]
                and jobs["series"][series]["minimum_pause_seconds"] == sealed["pause_seconds"],
                "context plan differs from the pinned selection catalog")
    shape = bench.PROFILES[profile]
    matrix = {cell.name: cell for cell in bench.matrix(profile, k)}
    cached, retained, prime = {}, [], None
    for call in calls:
        name = call_name(call)
        phase, rep = call["phase"], call["repetition"]
        cell = matrix[call["cell"]]
        row = seed[profile][cell.name]
        require(name not in cached and call["wire"] == f"wire/{name}.json"
                and call["source"] in ("original-phase3-table", "original-phase3-table+sealed-phase2-full-needle")
                and call["profile"] == profile and call["k"] == k and type(rep) is int and 0 <= rep < bench.MIN_REPS
                and phase in (("prime", "warm") if cell.kind == "warm" else (cell.kind,))
                and (row["kind"], row["depth_tokens"], row["needle_fraction"], row["max_output_tokens_by_draft_k"][str(k)])
                == (cell.kind, cell.depth, cell.fraction or None, cell.max_tokens),
                f"context call differs from the frozen seed: {name}")
        path = "domains/" + call["wire"]
        require(members[path]["sha256"] == call["wire_sha256"], f"wire manifest differs: {name}")
        packet = evidence.read(payload / path, call["wire_sha256"])
        text = json.loads(packet)["messages"][0]["content"]
        params = bench.generation(cell, 17 + rep * 16)
        require(packet == bench.wire_bytes(bench.wire_body(bench.SERVED_ID, text, params))
                and call["seed"] == params["seed"] and call["output_cap"] == cell.max_tokens,
                f"original request body or sampling differs: {name}")
        rendered = codec.render(text)
        ids = codec.encode(rendered)
        reserve = bench.verify_reserve(k, cell.max_tokens)
        require(len(ids) == call["input_tokens"] and bench.ids_digest(ids) == call["prompt_ids_sha256"]
                and len(ids) + cell.max_tokens + reserve <= shape[0], f"original prompt IDs or geometry differ: {name}")
        if cell.kind == "needle":
            answer = call["expected_answer"]
            position = codec.token_position(rendered, rendered.index(answer))
            require(call["answer_kind"] == "exact" and text.count(answer) == 1
                    and position == call["needle_token_index"] and abs(position / len(ids) - cell.fraction) < .01,
                    f"needle differs from the original signed token depth: {name}")
        cut = retain_cut(ids) if plan["prefix_entries"] else 0
        if phase == "warm":
            require(prime is not None, f"sealed warm call has no prime: {name}")
            previous, prime_ids, prime_cut = prime
            shared = bench.prefix_length(prime_ids, ids)
            require((previous["cell"], previous["repetition"]) == (cell.name, rep)
                    and len(ids) == len(prime_ids) and 0 < prime_cut <= shared < len(ids)
                    and shared == previous["shared_tokens"] == call["shared_tokens"]
                    and call["cached_tokens"] in (None, prime_cut), f"sealed cache pair shares the wrong key: {name}")
            cached[name] = prime_cut
        else:
            require(call["cached_tokens"] == 0 and (not retained or ids[:len(retained)] != retained),
                    f"sealed cold call or prime can reuse an earlier key: {name}")
            cached[name] = 0
            retained = ids[:cut]
        prime = (call, ids, cut) if phase == "prime" else None
    return Bundle(payload, pin, plan_pin, plan, jobs, members, cached)


def admissions(evidence, path, bundle):
    record = evidence.load(path / "preflight.json")
    plan = bundle.plan
    k, profile = plan["k"], plan["profile"]
    geometry = bench.PROFILES[profile]
    checks = record["checks"]
    require(record["elf_sha256"] == ELF and (record["k"], record["profile"]) == (k, profile)
            and set(checks) == set(bundle.cached), "native admission call set or process differs")
    for call in plan["calls"]:
        name = call_name(call)
        details = checks[name]
        dry = evidence.load(path / (name + ".json"), details["native_dry_sha256"])
        req = dry["request"]
        reserve = bench.verify_reserve(k, call["output_cap"])
        require((details["wire_sha256"], details["input_tokens"], details["output_cap"], details["cached_tokens"],
                 details["reserve"], details["headroom"]) ==
                (call["wire_sha256"], call["input_tokens"], call["output_cap"], bundle.cached[name],
                 reserve, geometry[0] - call["input_tokens"] - call["output_cap"] - reserve),
                f"native admission differs from the signed workload: {name}")
        flags = dict(target_manifests_checked=True, tokenizer_checked=True, round_trace_requested=True,
                     expert_capture_requested=False, nvtx_requested=False, strict_q1=True, reuse_kv_prefill=True,
                     reuse_kv_prefill_packs_checked=True, dfly2_requested=bool(k), dfly2_manifest_checked=bool(k),
                     dfly2_cubin_abi_checked=bool(k))
        require(dry["mode"] == "dry_run" and dry["profile"] == profile and dry["verification_policy"] == policy(k)
                and (dry["max_context"], dry["slots"], dry["max_batch"]) == geometry and dry["devices"] == [0, 1]
                and dry["arithmetic"] == "ordered-fidelity" and (dry["pp_split"], dry["prefill_chunk"]) == (22, 64)
                and dry["prefix_cache_entries"] == plan["prefix_entries"]
                and dry["rope_phase_cache"]["sha256"] == ROPE_PIN and dry["rope_phase_cache"]["positions_per_rank"] == geometry[0]
                and bool(dry["parallel_routed_upload"]) and dry.get("cuda_profile_every") is None
                and all(dry[key] is value for key, value in flags.items())
                and (req["prompt_tokens"], req["max_tokens"]) == (call["input_tokens"], call["output_cap"])
                and req["sampling"] == "greedy" and req["reasoning"] is req["generation_executed"] is False
                and req["stream"] is True and req["sampling_parameters"]["seed"] == call["seed"]
                and req["sampling_parameters"]["target_top_k_effective"] == 1,
                f"native dry-run options differ: {name}")
    return {"source": evidence.name(path / "preflight.json"), "requests": len(checks)}


def worker_argv(plan, remote):
    domains = remote / "payload/domains"
    leg = remote / "run" / plan["label"]
    instance = f"{remote.name}-{leg.name}"
    values = {"@BASE@": str(domains), "@BUNDLE@": str(domains), "@RUN@": str(leg.parent), "@LEG@": str(leg),
              "@INSTANCE@": instance, "@PROFILE@": plan["profile"], "@PREFIX@": str(plan["prefix_entries"])}
    args = [values.get(word, word.replace("@BUNDLE@", str(domains)).replace("@LEG@", str(leg)))
            for word in plan["argv"]]
    args[args.index("--dfly-k") + 1] = str(plan["k"])
    if not plan["k"]:
        for flag in DRAFT_FLAGS:
            index = args.index(flag)
            del args[index:index+2]
    return [str(domains / "sm80-serve"), *args, "--startup-trace", str(leg / "startup-trace.jsonl"), "--execute"]


def ordered(*points):
    times = [(bench.count(p["monotonic_ns"], "monotonic ns"), unix_ns(utc(p["utc"]))) for p in points]
    require(all(m > 0 for m, _ in times)
            and all(a <= b and aw <= bw for (a, aw), (b, bw) in zip(times, times[1:])),
            "UTC and monotonic context clock order differs")
    offsets = [wall - mono for mono, wall in times]
    # These receipts read wall time first and lack the clock bracket of newer captures.
    require(max(offsets) - min(offsets) <= 5_000_000, "context UTC and monotonic clocks drifted")


def health(point, instance):
    status = point["health"]
    require(point["instance"] == instance and status["status"] == "ok"
            and type(status["inflight"]) is int and status["inflight"] == 0 and status["busy"] is False,
            "context request boundary lacks idle health from the same process")


def process_window(evidence, leg, bundle, remote, takeover, rig, boot, stop, loopback):
    path = leg / "process.json"
    process = evidence.load(path)
    plan, k = bundle.plan, bundle.plan["k"]
    argv = worker_argv(plan, remote)
    frozen, instance = process["frozen"], process["instance"]
    epoch = re.fullmatch(r"([^/]+)/([1-9][0-9]*)/([1-9][0-9]*)", instance["process_epoch"])
    require(epoch is not None and epoch[1] == boot, "context worker boot or process epoch differs")
    pid, ticks = int(epoch[2]), int(epoch[3])
    hardware = evidence.load(leg / "rig.json")
    require(pid > 1 and process["argv"] == argv and instance["instance_id"] == argv[argv.index("--instance-id") + 1]
            and process["plan_sha256"] == bundle.plan_pin and process["guard_snapshot_sha256"] == takeover["snapshot_sha256"]
            and process["takeover_sha256"] == bench.sha(evidence.read(leg.parent / "takeover.json"))
            and process["service_sha256"] == bench.digest(frozen)
            and frozen["binary_sha256"] == ELF and frozen["verification_policy"] == policy(k)
            and frozen["round_trace"] is True and frozen["trace_experts"] is frozen["nvtx"] is False
            and frozen["device_ordinals"] == [0, 1] and hardware["cards"] == rig
            and (loopback or hardware["boot_id"] == boot), "context worker, ELF, policy, rig or guard differs")
    bench.validate_service(frozen, k)
    options = bench.serving_launch_options(argv)
    packs = "domains/packs/"
    expected_artifacts = {name.removeprefix(packs): item["sha256"] for name, item in bundle.members.items()
                          if name.startswith(packs) and name.split("/")[2] in SERVING_PACKS
                          and name.endswith((".cubin", "/manifest.json"))}
    expected_artifacts["rope_phase_cache"] = bundle.members[packs + "hy4-phases-v1.bin"]["sha256"]
    parts = ["rank0", "rank1"]
    if k:
        expected_artifacts.update(dfly2_cubin=bundle.members["domains/dfly/dfly-serving-v1.cubin"]["sha256"],
                                  dfly2_kernel_manifest=bundle.members["domains/dfly/manifest.json"]["sha256"])
        parts.append("dfly2")
    require(frozen["artifacts"] == expected_artifacts
            and frozen["manifests"] == {part: options[f"--{part}-manifest-sha256"] for part in parts},
            "context worker artifacts or package pins differ")
    start, ready = process["start"], process["ready"]
    ordered(start, ready, *([stop] if stop else []))
    if stop:
        require(stop["boot_id"] == boot and stop["pid"] == pid and stop["owners_released"] is True,
                "context worker release belongs to another process")
    record = {**process_record(process), "process_epoch": instance["process_epoch"], "boot_id": boot,
              "source": evidence.name(path), "launch_monotonic_ns": start["monotonic_ns"],
              "first_health_monotonic_ns": ready["monotonic_ns"],
              "owners_released_monotonic_ns": stop["monotonic_ns"] if stop else None}
    startup_path = leg / "startup-trace.jsonl"
    if not loopback or startup_path.is_file():
        require(process["first_health"]["status"] == "ok" and process["first_health"]["inflight"] == 0
                and process["first_health"]["busy"] is False, "missing context worker ready health")
        startup_raw = evidence.read(startup_path)
        startup = startup_trace.read_trace(startup_path)
        finish = startup["finish"]
        require(bench.sha(startup_raw) == startup["source_sha256"] and startup["start"]["pid"] == pid
                and finish["outcome"] == "listener_ready", "missing matching terminal startup event")
        route_matrix.process_contract(process, startup["start"]["identity"])
        wall = startup["start"]["unix_ns"]
        listener = wall + finish["listener_ready_ns"]
        require(unix_ns(utc(start["utc"])) <= wall <= listener <= unix_ns(utc(ready["utc"])) + 999,
                "native startup clock falls outside the worker stamps")
        record.update(native_start_unix_ns=wall, native_listener_ready_unix_ns=listener)
    journal = leg / "owned-process-samples.jsonl"
    if journal.is_file() or (stop and not loopback):
        seen, covered = ownership_coverage(
            evidence.read(journal), argv, pid, ticks, rig, start["monotonic_ns"], ready["monotonic_ns"],
            stop["monotonic_ns"] if stop else None)
        record["last_worker_sample_monotonic_ns"] = seen
        record["last_owned_sample_monotonic_ns"] = covered
    return process, record


def response_id_for(response_id, instance):
    prefix = bench.sha(instance["instance_id"].encode())[:24]
    require(isinstance(response_id, str) and re.fullmatch(f"chatcmpl-{prefix}-[0-9]+", response_id),
            "context response ID belongs to another worker")
    return response_id


def event_replay(raw, points, instance, *, partial=False):
    offset, first, done, rid = 0, None, None, None
    lines = []
    for line in io.BytesIO(raw):
        offset += len(line)
        if line.startswith(b"data:"):
            lines.append((offset, line))
    require(len(points) <= len(lines) if partial else len(points) == len(lines),
            "context SSE event journal differs from raw bytes")
    for point, (end, line) in zip(points, lines):
        require(done is None and point["byte_end"] == end and point["event_sha256"] == bench.sha(line),
                "context SSE event digest, extent or terminator differs")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            require(point["kind"] == "done", "context stream has the wrong terminal event")
            done = point
        else:
            event = json.loads(payload)
            response_id = response_id_for(event["id"], instance)
            require(point["kind"] == "chunk" and (rid is None or rid == response_id)
                    and event["model"] == bench.SERVED_ID, "context stream changed model or response ID")
            rid = response_id
            if first is None and any(choice.get("delta", {}).get("content") for choice in event["choices"]):
                first = point
    return first, done, rid


def read_raw(evidence, directory, row):
    files = {}
    for name, entry in row.get("raw", {}).items():
        require(name in RAW_FILES, "unexpected context raw receipt path")
        raw = evidence.read(directory / name, entry["sha256"])
        require(len(raw) == entry["bytes"], f"context raw byte count differs: {name}")
        files[name] = raw
    return files


def completion(call, sample, trace, process, references):
    service = process["frozen"]
    require(trace["verification_policy"] == service["verification_policy"] and trace["seed"] == call["seed"]
            and bench.trace_has_contract(trace, bench.target_trace_contract(service)),
            "context native completion contract differs")
    resident = bench.checked_residency(trace["residency"], call["input_tokens"], service["slots"])
    require(resident["clock"] == "monotonic_ns_since_trace_open", "context native residency clock differs")
    sampler = trace["sampling"]
    require(sampler["target_top_k_effective"] == 1 and sampler["seed"] == call["seed"]
            and sampler["repetition_penalty"] == 1 and sampler["frequency_penalty"] == sampler["presence_penalty"] == 0,
            "context terminal trace does not report the original greedy sampling")
    ids = bench.token_ids(sample["output_ids"])
    stopped = sample["finish_reason"] == "stop"
    require(stopped == (ids[-1] == EOS) and EOS not in ids[:-1], "context terminal IDs and finish disagree")
    semantic = bench.answer_ok(call["answer_kind"], call["expected_answer"], sample["content"])
    key = bench.reference_key({"prompt_ids_sha256": call["prompt_ids_sha256"],
                               "parameters": {"max_tokens": call["output_cap"],
                                              "chat_template_kwargs": {"reasoning_effort": "no_think"}}})
    expected = references.get(key)
    return {
        "semantic_passed": semantic and stopped,
        "independent_cpu_ids_equal": None if expected is None else ids == expected,
        "output_ids_sha256": bench.ids_digest(ids), "output_utf8_sha256": bench.sha(sample["content"].encode()),
        "round_count": len(trace["rounds"]), "residency": resident,
    }


def replay_call(evidence, leg, bundle, call, row, process, last, stop, source_trace, references):
    name = call_name(call)
    directory = leg / name
    outcome = row["outcome"]
    require(outcome in PARTIAL | {"passed", "answer_mismatch"}, f"unknown context request outcome: {name}")
    attempt = {"outcome": outcome, "cell": call["cell"], "phase": call["phase"], "repetition": call["repetition"],
               "wire_sha256": call["wire_sha256"], "prompt_ids_sha256": call["prompt_ids_sha256"],
               "expected_answer": call["expected_answer"], "needle_token_index": call["needle_token_index"],
               "expected_cached_tokens": bundle.cached[name], "device_prefill_seconds": None, "cell_metrics": None}
    if outcome == "not_submitted":
        require(not (directory / "result.json").is_file(), "unsubmitted context call has a terminal receipt")
        return {**attempt, "reason": row.get("reason")}, last
    require(process is not None, "a context call has no attested worker")
    instance = process["instance"]
    terminal = directory / "result.json"
    latest = directory / "latest.json"
    finalized = terminal.is_file()
    if finalized:
        require(evidence.load(terminal) == row == evidence.load(latest), "context result receipts disagree")
    else:
        require(outcome in PARTIAL and evidence.load(latest)["client_id"] == row["client_id"],
                "missing terminal context call receipt")
    require(row["call"] == name and row["cap_seconds"] == call["cap_seconds"]
            and row["expected_cached_tokens"] == bundle.cached[name] and row["wire_sha256"] == call["wire_sha256"]
            and (row["instance_id"], row["process_epoch"]) == (instance["instance_id"], instance["process_epoch"]),
            "context result differs from sealed call or process")
    packet = evidence.read(directory / "request.json", call["wire_sha256"])
    body = json.loads(packet)
    before = evidence.load(directory / "before.json")
    after_path = directory / "after.json"
    after = evidence.load(after_path) if after_path.is_file() else None
    health(before, instance)
    if after:
        health(after, instance)
    files = read_raw(evidence, directory, row)
    if not finalized:
        for path in (directory / name for name in sorted(RAW_FILES - files.keys())):
            if path.is_file():
                files[path.name] = evidence.read(path)
    prompt = files.get("native-prompt-ids.u32le")
    if prompt is not None:
        require(len(prompt) == 4 * call["input_tokens"] and bench.sha(prompt) == call["prompt_ids_sha256"],
                "live native prompt IDs differ from the sealed original IDs")
    raw = files.get("response.sse", b"")
    points = [json.loads(line) for line in files.get("sse-events.jsonl", b"").splitlines()]
    first, done, rid = event_replay(raw, points, instance, partial=outcome in PARTIAL)
    for key, observed in (("first_content", first), ("done", done), ("response_id", rid)):
        if finalized or key in row:
            require(row.get(key) == observed, "context SSE stamps or response ID differ from the journal")
    observed = [row["prepared"], before, *(row[key] for key in ("tokenized", "submitted") if key in row),
                *points, *(p for p in (row.get("finished"), after) if p is not None)]
    ordered(process["start"], last, *observed, *([stop] if stop else []))
    attempt.update(response_id=rid, raw={name: {"sha256": bench.sha(data), "bytes": len(data)}
                                        for name, data in sorted(files.items())},
                   source=evidence.name(terminal if finalized else latest),
                   idle_boundary_complete=after is not None, sse_sha256=bench.sha(raw) if raw else None)
    if "submitted" in row:
        require("tokenized" in row and prompt is not None, "context submission lacks original native prompt IDs")
        attempt.update(submitted_utc=row["submitted"]["utc"], submitted_monotonic_ns=row["submitted"]["monotonic_ns"])
    attempt.update(first_content_utc=first["utc"] if first else None, done_utc=done["utc"] if done else None)
    if outcome in PARTIAL:
        attempt["reason"] = row.get("error", row.get("reason"))
        if "response" in row:
            response = bench.stream(io.BytesIO(raw), bench.SERVED_ID)
            response.pop("first_content_at")
            require(response == row["response"], "failed context call changed its raw response")
            attempt.update(received_response=response)
        return attempt, observed[-1]

    require(prompt is not None and first is not None and done is not None and raw[done["byte_end"]:].strip() == b""
            and "finished" in row and "submitted" in row
            and done["monotonic_ns"] - before["monotonic_ns"] <= (call["cap_seconds"] + 1) * 10**9,
            "completed context call lacks a terminal stream or exceeded its cap")
    sample = bench.stream(io.BytesIO(raw), bench.SERVED_ID)
    sample.pop("first_content_at")
    require(sample == row["response"] and sample["content"].encode() == files["reply.utf8"]
            and sample["prompt_tokens"] == call["input_tokens"] and sample["cached_tokens"] == bundle.cached[name],
            "context raw reply, native prompt usage or restored cache cut differs")
    origin = json.loads(files["trace-source.json"])
    start, end = origin["start_byte"], origin["end_byte"]
    trace_raw = files["rounds.jsonl"]
    require(origin["source"] == str(Path(process["argv"][0]).parents[2] / "run" / leg.name / "rounds.jsonl")
            and origin["matching_records"] == 1 and origin["incomplete_tail_bytes"] == 0
            and type(start) is type(end) is int and 0 <= start < end <= len(source_trace)
            and (start == 0 or source_trace[start-1:start] == b"\n"), "context native trace range differs")
    segment = source_trace[start:end]
    require(bench.sha(segment) == origin["source_segment_sha256"] and trace_raw.endswith(b"\n")
            and [line for line in segment.splitlines(keepends=True) if json.loads(line)["response_id"] == rid]
            == [trace_raw], "context native completion differs from its process trace")
    trace = json.loads(trace_raw)
    elapsed = lambda p: (p["monotonic_ns"] - row["submitted"]["monotonic_ns"]) / 1e9
    metrics = request_metrics({**sample, "request_sha256": call["wire_sha256"]}, body, call["prompt_ids_sha256"],
                              elapsed(first), elapsed(done), {**process, "archived_selectors": {}}, trace)
    proof = completion(call, sample, trace, process, references)
    require(all(row[key] == value for key, value in proof.items()), "context completion or semantic evidence differs")
    passed = proof["semantic_passed"] and proof["independent_cpu_ids_equal"] is not False
    require(outcome == ("passed" if passed else "answer_mismatch"), "context recorded answer verdict differs")
    attempt.update(**metrics, **{k: v for k, v in proof.items() if k not in metrics}, output_text=sample["content"],
                   output_ids=sample["output_ids"], done_monotonic_ns=done["monotonic_ns"])
    return attempt, after or row["finished"]


def capture(evidence, path, bundle, references, loopback):
    raw = path / "run"
    location = evidence.load(path / "locations.json")
    remote = Path(location["work"])
    plan = bundle.plan
    label, series = plan["label"], plan["series"]
    job, = bundle.job["rows"]
    selected = evidence.load(raw / "selection.json")
    require(location["series"] == series and location["manifest_sha256"] == bundle.pin
            and remote.is_absolute() and ".." not in remote.parts and re.fullmatch("w22-[0-9a-f]{32}", remote.name)
            and (loopback or not remote.is_relative_to("/fixture"))
            and (selected["schema"], selected["remote"], selected["series"], selected["jobs"]) ==
            ("hy4-w22-selection/v1", True, series, [job])
            and bench.count(selected["pause_seconds"], "approved pause") >= bundle.job["minimum_pause_seconds"],
            "context acquisition differs from its sealed guarded selection")
    takeover = evidence.load(raw / "takeover.json")
    predecessor = evidence.load(raw / "predecessor.json", takeover["snapshot_sha256"])
    require(evidence.load(raw / "snapshot-pin.json")["sha256"] == takeover["snapshot_sha256"],
            "context takeover snapshot pin differs")
    rig = evidence.load(raw / "gpu-before.json")
    verify_rig(rig)
    boot = str(UUID(predecessor["boot_id"]))
    incumbent = evidence.load(bundle.payload / "provenance/w20-incumbent.json")
    require(all(predecessor[key] == incumbent[key] for key in ("hostname", "launcher", "launcher_sha256"))
            and all(predecessor[group][key] == value for group in ("proxy", "engine")
                    for key, value in incumbent[group].items() if key not in ("pid", "start_ticks")),
            "context takeover differs from the sealed Qwen incumbent")

    closure = (path / "handoff.json", path / "authenticated-restore.txt", path / "remote-status.json",
               raw / "restored.json", raw / "cleanup.json")
    absent = [evidence.name(p) for p in closure if not p.is_file()]
    lower = unix_ns(utc(takeover["started_utc"]))
    upper = None
    if not absent:
        _, _, _, _, restored_boot, guard_ok, (lower, upper) = handback(
            evidence, path, bundle.payload, bundle.pin, bundle.jobs)
        require(restored_boot == boot, "context guard boot differs")
    else:
        guard_ok = False
    closed = upper is not None
    leg = raw / label
    report_path = leg / "report.json"
    report = evidence.load(report_path) if report_path.is_file() else None
    if report:
        require(report["schema"] == "hy4-w17-context-run/v1" and report["series"] == series
                and set(report["calls"]) == set(bundle.cached) and report["cell_metrics"] is None,
                "context report differs from the sealed call set")
    exit_path = raw / (label + "-exit.json")
    exit_record = evidence.load(exit_path) if exit_path.is_file() else None
    if exit_record:
        operator_end = unix_ns(utc(exit_record["finished_utc"]))
        bounds, _ = operator_window(evidence, path, remote, job, (lower, upper if closed else operator_end), False)
        require(type(exit_record["returncode"]) is int, "invalid guarded context operator exit")
    else:
        bounds = lower, upper
        absent.append(evidence.name(exit_path))
        if (raw / (label + "-operator-argv.json")).is_file():
            operator_window(evidence, path, remote, job, bounds, False)
    preflight = raw / (label + "-preflight")
    admission = admissions(evidence, preflight, bundle) if (preflight / "preflight.json").is_file() else None
    stop_path = leg / "stop.json"
    stop = evidence.load(stop_path) if stop_path.is_file() else None
    process_path = leg / "process.json"
    record = process = None
    covered = False
    stamps = (guard_clocks(evidence, path, job, boot, bool(exit_record), partial=not closed)
              if "clock" in takeover else [])
    observed_until = max(lower, upper or lower, operator_end if exit_record else lower)
    if (raw / "cleanup.json").is_file():
        cleanup_end = unix_ns(utc(evidence.load(raw / "cleanup.json")["finished_utc"]))
        require(observed_until <= cleanup_end, "context guard cleanup predates its recorded activity")
        observed_until = cleanup_end
    if process_path.is_file():
        require(admission is not None, "context worker has no sealed native preflight")
        process, record = process_window(evidence, leg, bundle, remote, takeover, rig, boot, stop, loopback)
        start, ready = (unix_ns(utc(process[key]["utc"])) for key in ("start", "ready"))
        released = unix_ns(utc(stop["utc"])) if stop else ready
        observed_until = max(observed_until, released)
        require(lower <= start <= ready <= released and (bounds[1] is None or released <= bounds[1]),
                "context worker UTC lies outside the guarded operator window")
        for missing in (stop_path, report_path):
            if not missing.is_file():
                absent.append(evidence.name(missing))

    trace_path = leg / "rounds.jsonl"
    trace = evidence.read(trace_path) if trace_path.is_file() else b""
    trace_ids = []
    for line in trace.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        require(process is not None, "native context trace has no attested worker")
        trace_ids.append(response_id_for(json.loads(line)["response_id"], process["instance"]))
    require(len(set(trace_ids)) == len(trace_ids), "duplicate native context completion ID")
    outcomes, response_ids, prime = {}, set(), None
    last = process["ready"] if process else None
    for call in plan["calls"]:
        name = call_name(call)
        directory = leg / name
        result_path = directory / "result.json"
        if result_path.is_file():
            row = evidence.load(result_path)
            if report and exit_record and report["complete"]:
                require(report["calls"][name] == row, "sealed context report and call result differ")
            elif report and report["calls"][name]["outcome"] != "not_submitted":
                require(report["calls"][name] == row, "context report and call result differ")
        elif (directory / "latest.json").is_file():
            row = evidence.load(directory / "latest.json")
            require(not closed or not exit_record, "closed context capture lacks a terminal call receipt")
            if row["outcome"] == "pending":
                # The pending receipt may precede the end of the streamed bytes.
                row = {**row, "outcome": "interrupted", "reason": "No terminal call receipt was retained."}
        else:
            row = report["calls"][name] if report else {"outcome": "not_submitted", "reason": "No call receipt."}
        attempt, last = replay_call(evidence, leg, bundle, call, row, process, last, stop, trace, references)
        if attempt.get("response_id"):
            require(attempt["response_id"] not in response_ids, "duplicate context response ID")
            response_ids.add(attempt["response_id"])
        if "output_ids" in attempt:
            require(attempt["response_id"] in trace_ids, "context response has no native terminal event")
            if call["phase"] == "warm":
                # The sealed prompt digests bind the changed suffix and the restored key to these two native calls.
                if prime and prime["idle_boundary_complete"] and prime["outcome"] == "passed":
                    attempt["prime_response_id"] = prime["response_id"]
                else:
                    attempt["qualification_reason"] = "The same-process prime did not pass with a complete idle boundary."
        prime = attempt if call["phase"] == "prime" else None
        outcomes[name] = attempt
    if last:
        observed_until = max(observed_until, unix_ns(utc(last["utc"])))
        require(bounds[1] is None or unix_ns(utc(last["utc"])) <= bounds[1],
                "context request clock lies outside the guarded operator window")
    if record:
        last_owned = record.get("last_owned_sample_monotonic_ns") or 0
        witnessed = max(last["monotonic_ns"], record.get("last_worker_sample_monotonic_ns") or 0,
                        stop["monotonic_ns"] if stop else 0)
        record["observed_until_monotonic_ns"] = witnessed
        if "native_start_unix_ns" in record:
            clock = WorkerClock.from_worker(record, stamps)
            interval_covered = clock.legacy_guard_coverage(record, bounds)
            if stamps:
                covered = bool(stop and exit_record)
            else:
                covered = bool(exit_record and interval_covered)
            observed_until = max(observed_until, witnessed + clock.minimum)
    if record and stop and record.get("last_owned_sample_monotonic_ns") is not None:
        require(all(row.get("done_monotonic_ns", 0) <= last_owned
                    for row in outcomes.values() if row.get("idle_boundary_complete")),
                "context native ownership journal ends before an idle-bounded request")
    all_passed = all(a["outcome"] == "passed" for a in outcomes.values())
    if report and exit_record:
        complete = "error" not in report and all_passed
        require(report["complete"] is complete and (exit_record["returncode"] == 0) == complete,
                "context exit, report completion and actual calls disagree")
        if complete:
            require(not (trace and not trace.endswith(b"\n")) and response_ids == set(trace_ids),
                    "successful context capture has an incomplete native completion journal")
    qualified = bool(not loopback and guard_ok is True and covered and stop and exit_record and report
                     and exit_record["returncode"] in (0, 2))
    result = {"source": evidence.name(path / "locations.json"), "work_id": remote.name, "series": series,
            "profile": plan["profile"], "k": plan["k"], "boot_id": boot, "takeover_unix_ns": lower,
            "restored_unix_ns": upper, "observed_until_unix_ns": observed_until,
            "operator_exit": exit_record, "missing_closure": absent,
            "guard_closed": closed, "guard_clock_covered": covered, "physical_qualification": qualified,
            "native_admission": admission, "error": report.get("error") if report else None,
            "evidence_class": "synthetic-loopback" if loopback else "guarded-w17-context",
            "attempts": outcomes}
    if stamps:
        result.update(takeover_monotonic_ns=stamps[0][0],
                      observed_until_monotonic_ns=max(stamps[-1][1], record["observed_until_monotonic_ns"]
                                                      if record else 0))
        if (raw / "cleanup.json").is_file():
            result["cleanup_monotonic_ns"] = stamps[-1][1]
    return result, record, set(trace_ids) | response_ids


def archived_cold32(report, evidence, references):
    window = Window(evidence.archive, "17")
    require(window.receipt["restored_qwen_and_proxy"] is True, "archived W17 handback was not authenticated")
    lines = window.read("authenticated-restore.txt").decode().splitlines()
    require("authenticated models OK" in lines and "authenticated chat arithmetic OK 4" in lines,
            "archived W17 restoration probe differs")
    historical, responses, epochs = [], set(), set()
    for k, label in ((0, "plain-k0"), (5, "serial-k5-control")):
        root = evidence.archive.root / CONTEXT / f"short-k{k}/payload"
        members = evidence.load(root / "inventory.json", SHORT_PINS[f"short-k{k}"])
        plan_path = "domains/context-plan.json"
        plan = evidence.load(root / plan_path, members[plan_path]["sha256"])
        call = plan["calls"][0]
        leg = f"w17-native/{label}"
        process = window.load(f"{leg}/process.json")
        require(process["frozen"]["binary_sha256"] == ELF and process["frozen"]["k"] == k
                and process["frozen"]["verification_policy"] == policy(k),
                "archived W17 cold32 process differs")
        case = f"{leg}/cold32"
        lane = f"{case}/lane-0"
        raw = window.read(f"{lane}/response.sse")
        sample = bench.stream(io.BytesIO(raw), bench.SERVED_ID)
        rid = response_id_for(sample["response_id"], process["instance"])
        packet = evidence.read(root / "domains" / call["wire"], call["wire_sha256"])
        body = evidence.archive.load(f"{window.root}/{lane}/request.json")
        prompt = evidence.archive.load(f"{window.root}/{lane}/prompt.json")
        require(bench.wire_bytes(body) == packet and len(prompt["token_ids"]) == sample["prompt_tokens"] == call["input_tokens"]
                and bench.ids_digest(prompt["token_ids"]) == prompt["sha256"] == call["prompt_ids_sha256"]
                and sample["cached_tokens"] == 0, "archived W17 cold32 wire, prompt or cold cache differs")
        proof = completion(call, sample, window.traces(f"{case}/rounds.jsonl")[rid], process, references)
        require(proof["independent_cpu_ids_equal"] is True and proof["semantic_passed"] is False,
                "archived W17 cold32 semantic failure or independent IDs changed")
        oid = f"W17-{label}/cold32"
        old = report["observations"][oid]
        row, = old["samples"]
        require(row["request_sha256"] == call["wire_sha256"] and row["sse_sha256"] == bench.sha(raw)
                and row["output_ids_sha256"] == proof["output_ids_sha256"], "archived W17 cold32 observation differs")
        row.update(response_id=rid, outcome="answer_mismatch", semantic_passed=False,
                   expected_answer=call["expected_answer"], output_text=sample["content"], cell_metrics=None)
        old["cell_metrics"] = None
        historical.append(oid)
        responses.add(rid)
        epochs.add(process["instance"]["process_epoch"])
    cell = report["original_matrix"]["A"]["cold-32"]
    cell["observation_ids"].extend(historical)
    cell["missing_reason"] = "The archived W17 response matched the independent IDs and failed exact OAK retrieval."
    return historical, responses, epochs


def install(report, captured, process_id, qualified, singles):
    for name, row in captured["attempts"].items():
        phase = row["phase"]
        if "output_ids" not in row:
            continue
        oid = f"{process_id}/{name}"
        eligible = (captured["physical_qualification"] and row["outcome"] == "passed"
                    and row["idle_boundary_complete"] and (phase != "warm" or "prime_response_id" in row))
        directory = Path(row["source"]).parent
        sources = [row["source"], *(str(directory / name) for name in row["raw"])]
        observation(report, oid, process_id, row["cell"], [row], sources,
                    qualification="verified_single_request" if eligible else None,
                    http_performance_scope="round_trace_enabled", cell_metrics=None)
        # The raw lane has its timing; only six sealed repetitions produce a cell median.
        report["observations"][oid]["http_distributions"] = None
        report["observations"][oid]["traced_decode_tok_s"] = None
        if phase == "prime":
            continue
        profile, key = captured["profile"], row["cell"]
        cell = report["original_matrix"][profile][key]
        cell["observation_ids"].append(oid)
        if eligible:
            qualified[profile, key, captured["k"]][process_id][row["repetition"]] = oid
            if cell["depth_tokens"] > 52:
                singles.append(oid)
            cell["missing_reason"] = "A verified request is available. A median requires six qualifying repetitions."


def install_medians(report, qualified):
    fields = ("first_content_seconds", "http_wall_seconds", "post_first_content_estimate_tok_s",
              "end_to_end_tok_s", "uncached_prompt_to_first_content_tok_s")
    for (profile, name, k), acquisitions in qualified.items():
        complete = {
            process: [reps[rep] for rep in range(bench.MIN_REPS)] for process, reps in acquisitions.items()
            if sorted(reps) == list(range(bench.MIN_REPS))
        }
        if not complete:
            continue
        measurements = {}
        for process, ids in complete.items():
            samples = [report["observations"][oid]["samples"][0] for oid in ids]
            measurements[process] = {
                "observation_ids": ids,
                "http_distributions": {key: distribution([row[key] for row in samples if row.get(key) is not None])
                                       for key in fields},
            }
        cell = report["original_matrix"][profile][name]
        if cell["metrics"] is None:
            cell["metrics"] = {"0": None, "5": None}
        cell["metrics"][str(k)] = {
            "qualification": "ordinary_w17_context_six_repetitions",
            "observation_ids": [oid for ids in complete.values() for oid in ids],
            "per_process": measurements,
            "device_prefill_seconds": None, **dict.fromkeys(ABSENT_METRICS),
        }
        cell["missing_reason"] = None


def ingest(report, archive, args):
    evidence = Evidence(archive, args.phase3_evidence_root)
    context_root = archive.root / CONTEXT
    seed = evidence.load(context_root / "phase3-seed.json", SEED_PIN)["original_matrix"]
    catalog_path = context_root / "original-depths/selections.json"
    catalog = evidence.load(catalog_path, CATALOG_PIN)
    original = evidence.load(archive.root / GROUPED / "payload" / ORIGINAL, ORIGINAL_MATRIX)
    pins = {row["inventory_sha256"]: (row["series"], row) for row in catalog}
    pins.update({pin: (name, None) for name, pin in SHORT_PINS.items()})
    references = evidence.load(archive.root / "hy4-reference/greedy/cold32-independent.json", ORACLE_PIN)["cases"]
    historical, response_ids, epochs = archived_cold32(report, evidence, references)
    bundles = {}
    if args.w17_context_bundle:
        tokenizer_dir = archive.root / "hy4-serve-language"
        for name, pin in bench.TOKENIZER_PINS.items():
            evidence.read(tokenizer_dir / name, pin)
        codec = bench.Codec(tokenizer_dir)
        for path in args.w17_context_bundle:
            bundle = workload(evidence, path, pins, seed, original, codec)
            require(bundle.pin not in bundles, "duplicate W17 context bundle")
            bundles[bundle.pin] = bundle
    admissions_by_series = {}
    by_admission = {b.plan["label"] + "-preflight": b for b in bundles.values()}
    for path in args.w17_context_admission:
        require(path.name in by_admission, "desktop admission has no supplied pinned context bundle")
        bundle = by_admission[path.name]
        series = bundle.plan["series"]
        require(series not in admissions_by_series, f"duplicate context CPU admission: {series}")
        admissions_by_series[series] = admissions(evidence, path, bundle)

    windows = [c for key in ("profile_b_concurrency_campaign", "grouped_four_domain_campaign")
               for c in report.get(key, {}).get("physical_captures", [])]
    work_ids = {c["work_id"] for c in windows}
    response_ids.update(s["response_id"] for o in report["observations"].values() for s in o["samples"]
                        if s.get("response_id"))
    stream_hashes = {s["sse_sha256"] for o in report["observations"].values() for s in o["samples"] if s.get("sse_sha256")}
    lifetimes = []
    for process in report["processes"].values():
        if process.get("boot_id") and process.get("owners_released_monotonic_ns"):
            source = process["source"]
            if source.startswith("phase3-evidence/"):
                path = evidence.extra.root / source.removeprefix("phase3-evidence/")
            else:
                path = archive.root / source
            epochs.add(evidence.load(path)["instance"]["process_epoch"])
            lifetimes.append((process["boot_id"], process["launch_monotonic_ns"], process["owners_released_monotonic_ns"]))
    captures, singles = [], []
    qualified = defaultdict(lambda: defaultdict(dict))
    for loopback, paths in ((False, args.w17_context_run), (True, args.w17_context_loopback)):
        for path in paths:
            pin = evidence.load(path / "locations.json")["manifest_sha256"]
            require(pin in bundles, "W17 context acquisition has no supplied pinned bundle")
            result, process, ids = capture(evidence, path, bundles[pin], references, loopback)
            work_id = result["work_id"]
            require(work_id not in work_ids and not response_ids.intersection(ids),
                    "duplicate W17 context acquisition or response ID")
            work_ids.add(work_id)
            response_ids.update(ids)
            streams = [a["sse_sha256"] for a in result["attempts"].values() if a.get("response_id") and a.get("sse_sha256")]
            require(len(streams) == len(set(streams)) and not stream_hashes.intersection(streams),
                    "duplicate W17 context response stream")
            stream_hashes.update(streams)
            if process:
                epoch = process["process_epoch"]
                require(epoch not in epochs, "duplicate W17 context process epoch")
                epochs.add(epoch)
            captures.append(result)
            if loopback:
                continue
            windows.append(result)
            if not process:
                continue
            process_id = f"W17-context-{work_id}"
            report["processes"][process_id] = process
            lifetimes.append((process["boot_id"], process["launch_monotonic_ns"], process["observed_until_monotonic_ns"]))
            owned_until = process.get("last_owned_sample_monotonic_ns") or 0
            observed = {name: row for name, row in result["attempts"].items()
                        if "output_ids" in row and row["done_monotonic_ns"] <= owned_until}
            install(report, {**result, "attempts": observed}, process_id, qualified, singles)
            n = len(observed)
            for key in ("http_requests", "http_requests_on_frozen_elf", "benchmark_requests_with_raw_sse"):
                report["counts"][key] += n
    windows.sort(key=lambda window: window["takeover_unix_ns"])
    require(all(a.get("observed_until_unix_ns", a["restored_unix_ns"]) <= b["takeover_unix_ns"]
                for a, b in zip(windows, windows[1:])), "overlapping guarded W17 context acquisitions")
    exclusive_lifetimes(lifetimes)
    guarded_spans = []
    for window in windows:
        if "takeover_monotonic_ns" in window:
            guarded_spans.append((window["boot_id"], window["takeover_monotonic_ns"],
                                  window.get("observed_until_monotonic_ns") or window["cleanup_monotonic_ns"]))
            continue
        # An older guard may lack a monotonic takeover stamp. Its own workers still
        # put a lower bound on the interval during which the acquisition held both cards.
        root = Path(window["source"]).parent
        bounds_by_boot = defaultdict(list)
        for worker in report["processes"].values():
            end = worker.get("observed_until_monotonic_ns") or worker.get("owners_released_monotonic_ns")
            if worker.get("boot_id") and end is not None and Path(worker["source"]).is_relative_to(root):
                bounds_by_boot[worker["boot_id"]].append((worker["launch_monotonic_ns"], end))
        for boot, spans in bounds_by_boot.items():
            guarded_spans.append((boot, min(start for start, _ in spans), max(end for _, end in spans)))
    exclusive_lifetimes(guarded_spans)
    install_medians(report, qualified)
    full_needles = [oid for name, cell in report["original_matrix"]["1M"].items()
                    if name.startswith("needle-1048576-") for oid in cell["observation_ids"] if oid in singles]
    if full_needles:
        report["additional_missing"]["full_1m_retrieval"].update(
            observation_ids=full_needles, reason="Guarded retrieval samples are available at individual depths.")
    report["w17_context_campaign"] = {
        "seed_sha256": SEED_PIN, "selection_catalog": evidence.name(catalog_path),
        "archived_cold32_observation_ids": historical,
        "bundles": [{"series": b.plan["series"], "inventory_sha256": b.pin, "calls": len(b.cached)}
                    for b in bundles.values()],
        "desktop_admissions": admissions_by_series, "captures": captures, "single_depth_observation_ids": singles,
    }
    evidence.merge_sources()
    report["counts"].update(processes=len(report["processes"]), observations=len(report["observations"]),
                            source_files=len(archive.sources), original_matrix_cells_with_frozen_metrics=sum(
                                cell["metrics"] is not None for cells in report["original_matrix"].values()
                                for cell in cells.values()))
    report["source_sha256"] = dict(sorted(archive.sources.items()))
