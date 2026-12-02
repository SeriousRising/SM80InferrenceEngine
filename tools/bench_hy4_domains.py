#!/usr/bin/env python3
"""Freeze and assess genuine Hy4 output domains using the normal route matrix."""

import argparse
import ast
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.hy4 import route_matrix
from tools.hy4_reference_identity import RELEASE_SHARDS_SHA256

bench = route_matrix.bench
SEED = 17
SHORT_CAP = {"json": 48, "code": 64, "math": 48, "prose": 96}
SHORT_WORDS = (45, 52)


def compact_prompt(codec, domain, rep, lane):
    bench.require(domain in SHORT_CAP, "unknown output domain")
    nonce = bench.digest([SEED, "real-output-short", rep, lane])[:10]
    n = 3 + rep * 4 + lane
    if domain == "json":
        task = (f'Return only a JSON array of three objects with integer "id" values {n}, {n+1}, {n+2} '
                'in that order. Each object also has "active": true. No other keys.')
        expected = [{"id": i, "active": True} for i in range(n, n + 3)]
    elif domain == "code":
        task = (f"Write one Python function named lookup with no arguments. Return a literal dict mapping "
                f"the integers {n} through {n+2} to their next integer. Give only the function, no Markdown.")
        expected = {i: i + 1 for i in range(n, n + 3)}
    elif domain == "math":
        task = (f"Compute the six triangular numbers T({n}) through T({n+5}), where T(j) = j*(j+1)/2. "
                "Give only the six ascending results as comma-separated integers.")
        expected = [i * (i + 1) // 2 for i in range(n, n + 6)]
    else:
        opening, ending = "At first light", "the lamp went out."
        task = (f'Write a {SHORT_WORDS[0]} to {SHORT_WORDS[1]} word story about a harbor. Begin "{opening}" '
                f'and end with these exact words and period: "{ending}" '
                f'Mention buoy {n} and a gull. Give only the story.')
        expected = [opening, ending, str(n), "gull"]
    prompt = nonce + "\n" + task
    return bench.Prompt(prompt, codec.encode(codec.render(prompt)), domain, expected)


def frozen_workloads(codec):
    """Return the Phase 3 C1 grid and a matched compact B C1/C4 probe."""
    workloads = {}

    def workload(cell, profiles, timeout, compact=False):
        waves = []
        for rep in range(bench.MIN_REPS):
            calls = []
            for lane in range(cell.lanes):
                if compact:
                    domain = bench.DOMAINS[lane]
                    prompt = compact_prompt(codec, domain, rep, lane)
                    cap = SHORT_CAP[domain]
                else:
                    prompt = bench.prepare(codec, cell, bench.PROFILES["B"][0], rep, lane, SEED, 5)
                    cap = cell.max_tokens
                params = bench.generation(cell, SEED + rep * 16 + lane) | {"max_tokens": cap}
                body = bench.wire_body(bench.SERVED_ID, prompt.text, params)
                calls.append({"body": body, "request_sha256": bench.sha(bench.wire_bytes(body)),
                              "input_tokens": len(prompt.ids), "prompt_ids_sha256": bench.ids_digest(prompt.ids),
                              "answer_kind": prompt.answer_kind,
                              "expected_answer": ({str(k): v for k, v in prompt.expected.items()}
                                                  if prompt.answer_kind == "code" else prompt.expected),
                              "repetition": rep, "lane": lane, "phase": "single", "cached_tokens": 0,
                              "needle_token_index": None, "max_tokens": cap,
                              "reserve_tokens": {str(k): bench.verify_reserve(k, cap) for k in (0, 5)}})
            waves.append([calls])
        workloads[cell.name] = {"profiles": profiles, "waves": waves, "prefix_entries": 0,
                                "request_timeout": timeout}
        if not compact:
            workloads[cell.name]["spec"] = asdict(cell)

    mixed = "real-output-short-c4"
    workload(bench.Cell(mixed, "concurrent", lanes=4), ["B"], 150, compact=True)
    for lane, domain in enumerate(bench.DOMAINS):
        work = workloads[mixed]
        matched = [[[{**calls[lane], "lane": 0}]] for (calls,) in work["waves"]]
        workloads[f"real-output-short-c1-{domain}"] = {**work, "waves": matched}
    for domain in bench.DOMAINS:
        for mode in bench.TEMPS:
            workload(bench.Cell(f"decode-{domain}-{mode}", "decode", domain, mode), ["A", "B"], 300)
    return workloads


def unique_json_object(pairs):
    result = dict(pairs)
    bench.require(len(result) == len(pairs), "duplicate JSON object key")
    return result


def answer_ok(call, content, *, compact=False):
    kind, expected = call["answer_kind"], call["expected_answer"]
    if not bench.answer_ok(kind, expected, content):
        return False
    if kind == "json":
        try:
            json.loads(content, object_pairs_hook=unique_json_object)
        except ValueError:
            return False
    if kind == "code":
        function = ast.parse(content.strip()).body[0]
        node = function.body[0].value
        return (function.returns is None and isinstance(node, ast.Dict) and len(node.keys) == len(expected)
                and all(isinstance(v, ast.Constant) and type(v.value) is int for v in node.keys + node.values))
    if kind == "prose":
        words = re.findall(r"\b[^\W\d_]+(?:['’][^\W\d_]+)*\b", content.casefold())
        return len(set(words)) >= 25 and (not compact or SHORT_WORDS[0] <= len(content.split()) <= SHORT_WORDS[1])
    return True


def check_lane(call, lane, instance):
    """Read the actual frozen wire and SSE. Return the parsed sample and quality result."""
    body = (lane / "request.json").read_bytes()
    bench.require(body == bench.wire_bytes(call["body"]) and bench.sha(body) == call["request_sha256"],
                  "saved request bytes differ from the plan")
    with (lane / "response.sse").open("rb") as stream:
        result = bench.stream(stream, bench.SERVED_ID)
    basic_answer = route_matrix.check_http(call, result, instance)
    full_answer = (result["finish_reason"] == "stop" and basic_answer
                   and answer_ok(call, result["content"], compact=call["max_tokens"] < 192))
    return result, bool(full_answer)


def assess(matrix_path, pin, run, reference_path=None, *, stage_ids=None):
    bench.require(bench.file_digest(matrix_path) == pin, "matrix differs from its detached pin")
    matrix, selection = bench.read_json(matrix_path), bench.read_json(run / "selection.json")
    stages = matrix["selections"][selection["select"]]
    bench.require(selection["plan_sha256"] == pin and selection["stages"] == stages,
                  "run differs from the frozen selection")
    if stage_ids is not None:
        bench.require(set(stage_ids) <= {stage["id"] for stage in stages}, "stage absent from the frozen selection")
        stages = [stage for stage in stages if stage["id"] in stage_ids]
    reference = None
    reference_digest = None
    verified_replies = {}
    if reference_path is not None:
        raw = reference_path.read_bytes()
        reference_digest = bench.sha(raw)
        reference = json.loads(raw)
        trusted = matrix["files"].get("reference.json")
        bench.require(trusted is None or reference_digest == trusted,
                      "CPU reference differs from the frozen matrix snapshot")
        bench.require(reference["schema"] in ("hy4-greedy-reference-v1", "hy4-greedy-replies/v2") and
                      reference["checkpoint"] == [bench.MODEL, bench.REVISION] and
                      reference["tokenizer"] == [bench.TOKENIZER, bench.TOKENIZER_REV] and
                      reference["target_head"] == "native-bf16" and
                      reference["source"].startswith("cpu-bf16-production-hf-chunk64-terminal-q1-greedy-v1 ") and
                      reference["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256,
                      "expected an independent normal-served CPU reference")
        if reference["schema"] == "hy4-greedy-replies/v2":
            bench.require(trusted == reference_digest, "verified reply snapshot must be pinned by the matrix")
            verified_replies = reference["replies"]
            seals = reference["case_receipts"]
            bench.require(verified_replies.keys() == seals.keys() == reference["cases"].keys()
                          and all(re.fullmatch(r"[0-9a-f]{64}", sha) for sha in seals.values())
                          and all(reply["finish_reason"] in ("stop", "length")
                                  and re.fullmatch(r"[0-9a-f]{64}", reply["utf8_sha256"])
                                  for reply in verified_replies.values()),
                          "incomplete independent CPU reply snapshot")
    records, epochs = [], set()
    for stage in stages:
        leg = run / stage["id"]
        receipt = bench.read_json(leg / "leg.json")
        for name, expected in receipt["sha256"].items():
            bench.require(bench.file_digest(leg / name) == expected, f"leg receipt differs: {name}")
        process = bench.read_json(leg / "process.json")
        service, instance = process["frozen"], process["instance"]
        bench.require(receipt["stage"] == stage and service["binary_sha256"] == matrix["elf_sha256"]
                      and service["k"] == stage["k"] and service["round_trace"] == (stage["mode"] == "routes")
                      and service["verification_policy"] == stage["policy"] and
                      (service["max_context"], service["slots"], service["max_batch"]) == bench.PROFILES[stage["profile"]]
                      and instance["process_epoch"] not in epochs, "wrong ELF, topology, policy or reused process")
        epochs.add(instance["process_epoch"])
        seen = set()
        for name in stage["workloads"]:
            file = f"bodies/{name}.json"
            path = matrix_path.parent / file
            bench.require(bench.file_digest(path) == matrix["files"][file] == selection["workload_sha256"][name],
                          "workload bytes differ from the plan")
            work = bench.read_json(path)
            original_b = (stage["profile"] == "B" and work.get("profiles") == ["B"]
                          and any(name == cell.name and cell.kind in ("concurrent", "transition")
                                  and work.get("spec") == asdict(cell) for cell in bench.matrix("B", stage["k"])))
            argv = process["argv"]
            bench.require(int(argv[argv.index("--prefix-cache") + 1]) == work["prefix_entries"],
                          "process cache settings differ from the workload")
            for phases in work["waves"]:
                for calls in phases:
                    rep, phase = calls[0]["repetition"], calls[0]["phase"]
                    wave = leg / name / f"{rep:02d}-{phase}"
                    wave_path = str((wave / "wave.json").relative_to(leg))
                    bench.require(wave_path in receipt["sha256"], "wave is missing from the completed leg receipt")
                    samples = bench.read_json(wave / "wave.json")["samples"]
                    for call, sample in zip(calls, samples, strict=True):
                        lane = call["lane"]
                        directory = wave / f"lane-{lane:02d}"
                        result, quality = check_lane(call, directory, instance["instance_id"])
                        response_id = result["response_id"]
                        bench.require(sample["lane"] == lane and sample["request_sha256"] == call["request_sha256"]
                                      and sample["raw_sse_sha256"] == bench.file_digest(directory / "response.sse")
                                      and all(sample[k] == v for k, v in result.items() if k != "first_content_at"),
                                      "saved SSE differs from the captured wave")
                        bench.require(response_id not in seen, "reused response ID in one process")
                        seen.add(response_id)
                        temp = call["body"]["temperature"]
                        parity = None
                        text_equal = None
                        finish_equal = None
                        needs_reference = temp == 0 and (name.startswith("decode-") or original_b)
                        if needs_reference and reference:
                            key = bench.reference_key({"prompt_ids_sha256": call["prompt_ids_sha256"],
                                                       "parameters": call["body"]})
                            expected = reference["cases"].get(key)
                            if expected is not None:
                                parity = bench.token_ids(expected) == result["output_ids"]
                            if key in verified_replies:
                                reply = verified_replies[key]
                                text_equal = bench.sha(result["content"].encode("utf-8")) == reply["utf8_sha256"]
                                finish_equal = result["finish_reason"] == reply["finish_reason"]
                        records.append({"stage": stage["id"], "workload": name, "rep": rep, "lane": lane,
                                        "domain": call["answer_kind"], "temperature": temp,
                                        "response_id": response_id, "request_sha256": call["request_sha256"],
                                        "completion_tokens": result["completion_tokens"], "quality_passed": quality,
                                        "greedy_ids_equal": parity, "greedy_reference_required": needs_reference,
                                        "greedy_text_equal": text_equal, "greedy_finish_equal": finish_equal,
                                        "passed": quality and (not needs_reference or
                                            (parity is True and text_equal is True and finish_equal is True))})
    return {"plan_sha256": pin, "selection": selection["select"],
            "reference_sha256": reference_digest,
            "passed": bool(records) and all(row["passed"] for row in records), "samples": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = assess(args.matrix, args.plan_sha256, args.run, args.reference)
        with args.output.open("x") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Hy4 domain assessment: {error}\n")
    return int(not result["passed"])


if __name__ == "__main__":
    sys.exit(main())
