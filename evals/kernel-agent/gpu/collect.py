#!/usr/bin/env python3
"""Turn the raw files of a track B window into results.json for `kae.py gpu-ingest`.

Raw files (written by the window script): gates.txt (name=exit code or count), bench-MODE-SIDEn.json
(tools/bench_suite.py), ids-MODE-SIDEn.json, hash-{1,2}-MODE-SIDEn.json, perf-NAME-i-SIDE.json
(layer0-run --timing-json), quality-SIDEn.json (tools/quality_gate.py), env-*.{csv,txt}.
SIDE is base or cand. Every gate is recomputed from files; a missing file fails its gate.
"""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kaelib import tasks  # noqa: E402


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def exit_gates(raw):
    """gates.txt lines are name=value; a name passes when every value recorded for it is 0."""
    seen = {}
    path = raw / "gates.txt"
    for line in path.read_text().splitlines() if path.is_file() else []:
        name, _, value = line.partition("=")
        seen.setdefault(name.strip(), []).append(value.strip())
    return seen


def bench_value(report, cell, field):
    for item in (report or {}).get("cells", []):
        if item["cell"]["name"] == cell and not item["errors"]:
            if field == "aggregate":
                return item["aggregate_output_tokens_per_second"]
            key = "prefill_tokens_per_second" if field == "prefill_median" else "decode_tokens_per_second"
            return (item.get(key) or {}).get("median")
    return None


def perf_value(timing, family):
    bench = (timing or {}).get("benchmark") or {}
    if family is None:
        return (bench.get("gpu_ms") or {}).get("median")
    return next((f["gpu_ms"]["median"] for f in bench.get("families", []) if f["family"] == family), None)


def collect(task, raw):
    spec = task["gpu"]
    seen = exit_gates(raw)
    zero = lambda name: bool(seen.get(name)) and all(v == "0" for v in seen[name])  # noqa: E731
    gates = {name: zero(name) for name in ("build", "cargo_test", "python_tests", "device_test")}
    if "capture_cand" in seen and "capture_base" in seen:
        # The standing rule: the vLLM capture gate must not pass fewer steps than the base does.
        gates["vllm_capture"] = int(seen["capture_cand"][-1]) >= int(seen["capture_base"][-1]) > 0
    # ids: the candidate's six solo replies equal the base's, in every serving mode and pass.
    pairs = []
    for cand in sorted(raw.glob("ids-*-cand*.json")):
        base = raw / re.sub(r"-cand\d+\.json$", "-base1.json", cand.name)
        pairs.append(load(base) is not None and load(cand) is not None and load(base)["solo"] == load(cand)["solo"])
    if spec["mode"] == "native":
        gates["ids"] = bool(pairs) and all(pairs)
        first = [load(p) for p in sorted(raw.glob("hash-1-*-cand*.json"))]
        second = [load(p) for p in sorted(raw.glob("hash-2-*-cand*.json"))]
        content = lambda reply: reply["choices"][0]["message"]["content"]  # noqa: E731
        gates["reset"] = bool(first) and len(first) == len(second) and all(
            a and b and content(a) == content(b) for a, b in zip(first, second))
    quality = [load(p) for p in sorted(raw.glob("quality-cand*.json"))]
    if quality:
        gates["quality_gate"] = all(q is not None and not q.get("failures") for q in quality)
    metrics = []
    for metric in [*spec["metrics"], *spec.get("guards", [])]:
        values = {"base": [], "cand": []}
        for side in values:
            if metric["source"] == "bench":
                files = sorted(raw.glob(f"bench-{metric['mode']}-{side}*.json"))
                got = [bench_value(load(p), metric["cell"], metric.get("field", "aggregate")) for p in files]
            else:
                files = sorted(raw.glob(f"perf-{metric['perf']}-*-{side}.json"))
                got = [perf_value(load(p), metric.get("family")) for p in files]
            values[side] = [v for v in got if v is not None]
        metrics.append({"name": metric["name"], **values})
    text = lambda name: (raw / name).read_text().strip() if (raw / name).is_file() else None  # noqa: E731
    gpu_rows = [row.split(", ") for row in (text("env-gpu.csv") or "").splitlines()]
    env = {"gpu": gpu_rows, "driver": gpu_rows[0][2] if gpu_rows and len(gpu_rows[0]) > 2 else None,
           "cuda": text("env-cuda.txt"), "kernel": text("env-kernel.txt")}
    return {"task": task["id"], "env": env, "gates": gates, "metrics": metrics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    results = collect(tasks.load(args.task), args.raw)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({"gates": results["gates"], "repeats": {m["name"]: [len(m["base"]), len(m["cand"])] for m in results["metrics"]}}))


if __name__ == "__main__":
    main()
