#!/usr/bin/env python3
"""Capture one frozen cold32 request per already-running W10 server. Default is a dry run."""
import argparse
import io
import json
from pathlib import Path
import time
from urllib import request

if __package__:
    from . import bench_hy4 as bench
else:
    import bench_hy4 as bench

MODEL = "Hy4-flash-NVFP4"
ELF = "0e65fbb6597700d4ffd7549e8973c439b2ccfb895e4f90a0c2055b25831fbc2f"
MOE = "5b28c9d7a499de2ccb09861f0847c1dc407906d7680046e3ca8ebe36e34c6ac5"
DFLY = "be85d3dda8664f2990dc6d6807f9f6d43669da7bf18d574f757d4c04cbdc6ad0"
PREPARED = "89f87b1a59a25ae417748807dc8677c1b8b968bc8d25e6eb521d285becbafb7f"
PROMPT = "0d1c719f474d242d2b9c8d425a3d6af630fbaa18751d75e6492c0b6129cba23b"
HF_PREFIX = [40, 1134, 17024, 302, 3289, 259, 3051]
HF_REFERENCE = "c2f8ba028a0cad252c3b3d277a4a60d344ad217ea072a12978d68a0f649c5a39"
REFERENCE_KEY = "dc8ac44dcc3bbe195e810b565cb6b33fe6a6222afc18d53dc89dd8e0f288a94b"
POLICIES = {"plain-q1": 0, "serial-q1": 5}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_bytes())


def validate_leg(mode, frozen, instance, result, row):
    require = bench.require
    k = POLICIES[mode]
    require(frozen["binary_sha256"] == ELF and frozen["artifacts"]["moe/manifest.json"] == MOE,
            "incorrect frozen server or MoE pack")
    require(frozen["name"] == "sm80-serve hy4" and frozen["k"] == k and
            frozen["verification_policy"] == mode and frozen["fidelity"] and
            not frozen["tiled_prefill"] and not frozen["ordered_prefill"] and
            (frozen["max_context"], frozen["slots"], frozen["max_batch"]) == (16384, 16, 16),
            "incorrect physical profile, arithmetic or verification selector")
    require(row["schema"] == "hy4-rounds-v1" and row["arithmetic"] == "ordered-fidelity" and
            row["target_math"] == "hy4-serving-v1" and row["verification_policy"] == mode and
            row["k"] == k and row["dfly2_arithmetic"] == frozen["dfly2_arithmetic"] ==
            ("ordered" if k else None), "wrong traced selector or arithmetic")
    if k:
        require(frozen["artifacts"]["dfly2_cubin"] == DFLY, "incorrect DFly cubin")
    require(row["instance_id"] == instance["instance_id"] and row["response_id"] == result["response_id"],
            "HTTP response, process and round trace did not join")
    ids = result["output_ids"]
    require(result["cached_tokens"] == 0 and result["prompt_tokens"] == 32 and row["prompt_ids_sha256"] == PROMPT,
            "request did not exercise the frozen cold 32 tokens")
    require(bool(ids) and ids == row["output_ids"] and len(ids) == result["completion_tokens"] and
            result["finish_reason"] in ("length", "stop"), "incomplete stream or mismatched output IDs")
    require(result["finish_reason"] != "length" or len(ids) == 64, "early length cutoff")
    require(row["seed"] == 17 and row["sampling"]["temperature"] == 0 and
            row["sampling"]["target_top_k_effective"] == 1 and
            row["sampling"]["draft_top_k_effective"] == (1 if k else None), "wrong effective sampling")
    require(row["prefill_proposal_count"] == k and row["prefill_output_ids"] == ids[:1],
            "incorrect first token or initial draft count")
    reconstructed = list(row["prefill_output_ids"])
    offered = k
    for i, r in enumerate(row["rounds"]):
        emitted = r["emitted_ids"]
        proposed = r["proposed_ids"]
        require(r["round_id"] == f'{row["response_id"]}/{i}' and r["index"] == i and
                r["verification_policy"] == (mode if offered else "plain-q1") and
                r["group_timing"] is None, "unexpected round ID, attribution or verifier")
        require(0 < len(emitted) <= offered + 1 and len(proposed) == offered and
                r["target_forward_rows"] == [1] * len(emitted) and
                r["target_forward_count"] == r["verify_rows"] == len(emitted),
                "target did not run one Q1 per emitted token")
        accepted = r["accepted"]
        require(type(accepted) is int and len(emitted)-1 <= accepted <= min(offered, len(emitted))
                and proposed[:accepted] == emitted[:accepted], "incorrect verified prefix")
        reconstructed.extend(emitted)
        offered = r["next_proposal_count"]
        require(offered in (0, k), "unexpected next proposal count")
    require(row["rounds"] and offered == 0 and reconstructed == ids, "partial or unjoined verification rounds")


def capture(a, prepared):
    body = {**prepared["parameters"], "model": MODEL, "messages": [{"role": "user", "content": prepared["prompt"]}]}
    base = bench.service_url(a.base_url)
    plan = {"mode": "execute" if a.execute else "dry_run", "pid": a.pid, "url": base,
            "policy": a.capture, "round_trace": str(a.round_trace), "request": body}
    if not a.execute:
        return plan
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    save(out / "request.json", plan)
    # The parent is responsible for the server. Attest its listener, executable,
    # launch flags and instance response before sending the only inference request.
    bench.require(a.pid and a.round_trace.is_file() and a.round_trace.stat().st_size == 0,
                  "expected a fresh process with an empty round trace")
    proc = Path("/proc") / str(a.pid)
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    actual_trace = proc / "cwd" / argv[argv.index("--round-trace") + 1]
    bench.require(actual_trace.samefile(a.round_trace), "trace is not owned by the specified process")
    def flag(name, default):
        return argv[argv.index(name)+1] if name in argv else default
    bench.require([flag("--pp-split","22"), flag("--prefix-cache","0"), flag("--prefill-chunk","64")] ==
                  ["22","2","64"], "W10 needs split 22, prefix capacity 2 and 64-row chunks")
    frozen, _ = bench.process_info(a.pid, base)
    bench.require(frozen["verification_policy"] == a.capture and frozen["binary_sha256"] == ELF and
                  frozen["artifacts"]["moe/manifest.json"] == MOE, "wrong listening process or pack")
    frozen, instance = bench.attest(frozen, a.pid, a.timeout)
    save(out / "process.json", {"frozen": frozen, "instance": instance, "argv": argv})
    req = request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    with bench.opener().open(req, timeout=a.timeout) as response:
        bench.require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
        raw = response.read()
    (out / "response.sse").write_bytes(raw)
    result = bench.stream(io.BytesIO(raw), MODEL)
    save(out / "response.json", result)
    deadline = time.monotonic() + 10
    while not a.round_trace.stat().st_size and time.monotonic() < deadline:
        time.sleep(.05)
    lines = a.round_trace.read_text().splitlines()
    bench.require(len(lines) == 1, "expected just the captured request on the fresh process")
    row = json.loads(lines[0])
    save(out / "rounds.json", row)
    validate_leg(a.capture, frozen, instance, result, row)
    return {"mode":"captured", "policy":a.capture, "response_id":result["response_id"],
            "output_ids_sha256":bench.ids_digest(result["output_ids"]), "rounds":len(row["rounds"])}


def compare(directories, reference=None):
    processes, responses = [], []
    for mode, path in zip(POLICIES, directories, strict=True):
        p, result, row = read(path / "process.json"), read(path / "response.json"), read(path / "rounds.json")
        parsed = bench.stream(io.BytesIO((path / "response.sse").read_bytes()), MODEL)
        bench.require(all(result[k] == v for k, v in parsed.items() if k != "first_content_at"),
                      "stored result differs from actual stream")
        validate_leg(mode, p["frozen"], p["instance"], result, row)
        processes.append(p)
        responses.append(result)
    left, right = processes
    for key in ("process_epoch", "instance_id"):
        bench.require(left["instance"][key] != right["instance"][key], f"two independent processes need distinct {key}")
    for key in ("checkpoint", "tokenizer", "hardware_id", "device_ordinals", "sampling_launch_options",
                "round_trace", "trace_experts", "nvtx", "startup_trace"):
        bench.require(left["frozen"][key] == right["frozen"][key], f"mismatched controls: {key}")
    for key, value in left["frozen"]["artifacts"].items():
        bench.require(right["frozen"]["artifacts"].get(key) == value, f"mismatched target artifact: {key}")
    for key, value in left["frozen"]["manifests"].items():
        bench.require(right["frozen"]["manifests"].get(key) == value, f"mismatched target package: {key}")
    a, b = (r["output_ids"] for r in responses)
    result = {"identical_complete_greedy_ids": a == b, "output_ids_sha256": [bench.ids_digest(x) for x in (a,b)],
            "first_control_difference": next((i for i in range(max(len(a), len(b))) if a[i:i+1] != b[i:i+1]), None),
            "hf_prefix_ids": HF_PREFIX, "matches_hf_prefix": [x[:len(HF_PREFIX)] == HF_PREFIX for x in (a,b)],
            "absolute_logit_row_37": [x[6] if len(x)>6 else None for x in (a,b)],
            "hf_row_37": HF_PREFIX[-1], "historical_w8_m6_row_37": 3969}
    if reference is not None:
        bench.require(bench.file_digest(reference) == HF_REFERENCE, "wrong complete HF reference SHA256")
        expected = bench.token_ids(read(reference)["cases"][REFERENCE_KEY])
        result.update(hf_reference_sha256=HF_REFERENCE, hf_output_ids_sha256=bench.ids_digest(expected),
                      hf_tokens=len(expected), matches_complete_hf=[x == expected for x in (a,b)],
                      first_hf_difference=[next((i for i in range(max(len(x),len(expected)))
                          if x[i:i+1] != expected[i:i+1]), None) for x in (a,b)])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", choices=tuple(POLICIES))
    group.add_argument("--compare", nargs=2, type=Path, metavar=("PLAIN_DIR", "SERIAL_DIR"))
    p.add_argument("--pid", type=int)
    p.add_argument("--base-url", default="http://127.0.0.1:18431/v1")
    p.add_argument("--round-trace", type=Path)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--reference", type=Path, help="detached, complete HF cold32 reference for offline comparison")
    p.add_argument("--output", required=True, type=Path, help="fresh output directory")
    p.add_argument("--timeout", default=900, type=float)
    p.add_argument("--execute", action="store_true", help="send one actual inference request when --capture is selected")
    a = p.parse_args()
    if a.compare:
        result = compare(a.compare, a.reference)
        a.output.mkdir(parents=True, exist_ok=False)
        save(a.output / "comparison.json", result)
        ok = result["identical_complete_greedy_ids"] and all(result["matches_hf_prefix"]) and all(result.get("matches_complete_hf", []))
    else:
        if not a.prepared or not a.round_trace or (a.execute and not a.pid):
            p.error("--capture needs --prepared and --round-trace, plus --pid for --execute")
        bench.require(bench.file_digest(a.prepared) == PREPARED, "wrong frozen prepared request")
        result = capture(a, read(a.prepared))
        if a.execute:
            save(a.output / "receipt.json", result)
        ok = True
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
