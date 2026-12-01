"""Summarize a complete VM131 hardware probe. All transfer rates use decimal GB."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(directory):
    exits = json.loads((directory / "exit-codes.json").read_bytes())
    records = load_jsonl(directory / "gpu.jsonl")
    if exits.get("gpu") != 0 or records[-1:] != [{"calibration_complete": True}]:
        raise ValueError("hardware calibration did not finish successfully")
    if {r["gpu"] for r in records if r.get("validated") is True} != {0, 1}:
        raise ValueError("missing successful per-card validation")

    with (directory / "gpu.csv").open() as trace:
        power = csv.DictReader(trace, skipinitialspace=True)
        seen = set()
        for row in power:
            if float(row["power.limit [W]"].split()[0]) != 175:
                raise ValueError("power cap changed during the calibration")
            seen.add(int(row["index"]))
        if seen != {0, 1}:
            raise ValueError("incomplete power trace")

    rates = []
    shapes = set()
    for sample in records:
        if "samples_ms" not in sample:
            continue
        times = sample["samples_ms"]
        if len(times) != 9 or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("invalid CUDA event samples")
        kind = sample["kind"]
        key = (sample["gpu"], kind, sample["m"], sample["n"], sample["k"], sample["work_per_op"])
        if key in shapes:
            raise ValueError(f"duplicate timing series {key}")
        shapes.add(key)
        flops = kind == "bf16_lt_flops"
        unit = "TFLOP/s" if flops else "GB/s"
        work = sample["work_per_op"] / (1e9 if flops else 1e6)
        rates.append({
            **{k: sample[k] for k in ("gpu", "kind", "m", "n", "k", "work_per_op", "batch", "warm_seconds")},
            "median_ms": median(times), "median_rate": work / median(times),
            "fastest_sample_rate": work / min(times), "unit": unit,
        })
    for ordinal in (0, 1):
        indices = {(r["m"], r["n"], r["k"]) for r in rates
                   if r["gpu"] == ordinal and r["kind"] == "bf16_lt_flops"}
        if (8192, 8192, 8192) not in indices or len(indices) != 67:
            raise ValueError(f"incomplete BF16 shape sweep on GPU {ordinal}")

    summary = {"format": "hy4-hardware-calibration/v1", "rates": rates, "power_limit_w": 175}
    storage = directory / "nvme.jsonl"
    if storage.is_file():
        runs = load_jsonl(storage)
        if len(runs) != 7 or any(r["bytes"] != 2**31 or not r["seconds"] > 0 for r in runs):
            raise ValueError("incomplete queue-depth-one storage samples")
        summary["nvme_direct_qd1_GB_s"] = median(r["bytes"] / r["seconds"] / 1e9 for r in runs)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2, allow_nan=False))
