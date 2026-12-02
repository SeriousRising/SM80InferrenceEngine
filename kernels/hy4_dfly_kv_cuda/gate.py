"""Run the trained DFly KV gate through the retained W22 component launcher."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import uuid

ROOT = Path(__file__).resolve().parent
PREFIXES = ("bos", "cold32_prefill", "cold32_q1_1", "cold32_q1_2")
MODES = ("greedy", "seeded_shortlist", "seeded_wide")
WIDTHS = (7, 38, 39, 40)
SHAPE = (14336, 512)
CARD_UUIDS = ("GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8")
PCI = ("00000000:01:00.0", "00000000:02:00.0")
CUBIN = "ca1660ce14089689c9838daa9250aba54883b5792909c891ec0f1ef5393fd9bc"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def case_matrix():
    return [(p, mode) for p in PREFIXES for mode in MODES]


def run_test(name, checkpoint, ordinal, records):
    env = {
        **os.environ,
        "HY4_DFLY_GATE_CHECKPOINT": str(checkpoint),
        "HY4_DFLY_GATE_PACKAGE": str(ROOT / "dfly2.ref.qep"),
        "HY4_DFLY_GATE_CUBIN": str(ROOT / "pack/dfly-serving-v1.cubin"),
        "HY4_DFLY_GATE_CASES": str(ROOT / "cases"),
        "HY4_DFLY_GATE_CASES_SHA256": sha(ROOT / "cases/cases.json"),
        "HY4_DFLY_GATE_DEVICE": str(ordinal),
        "HY4_DFLY_KV_CUBIN": str(ROOT / "project.cubin"),
    }
    result = subprocess.run(
        [str(ROOT / "resident-test"), name, "--ignored", "--nocapture", "--test-threads=1"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240,
    )
    print(result.stdout, flush=True)
    require(result.returncode == 0 and "1 passed" in result.stdout, f"test failed: {name}")
    return {tag: [json.loads(line.split(tag + " ", 1)[1]) for line in result.stdout.splitlines()
                  if tag + " " in line] for tag in records}


def event_summaries(records):
    require([(r["m"], r["draft_layer"]) for r in records] ==
            [(m, layer) for m in WIDTHS for layer in range(5)], "missing or repeated projection")
    sums = {}
    for row in records:
        m, n, k = (row[key] for key in ("m", "n", "k"))
        require((n, k) == SHAPE and row["raw_words"] == m * n
                and row["cubin_sha256"] == CUBIN and row["guard_words"] == 64
                and row["warmup_pairs"] == 2 and row["arms"] == ["incumbent", "candidate"],
                "projection receipt differs")
        pairs = row["pairs_ms"]
        require(len(pairs) == 8 and all(len(pair) == 2 and all(math.isfinite(v) and v > 0 for v in pair)
                                        for pair in pairs), "invalid CUDA event pair")
        totals = sums.setdefault(m, [[0.0, 0.0] for _ in pairs])
        for total, pair in zip(totals, pairs, strict=True):
            total[0] += pair[0]
            total[1] += pair[1]
    result = {}
    for m, pairs in sums.items():
        control, candidate = (list(side) for side in zip(*pairs, strict=True))
        saved = [a - b for a, b in pairs]
        result[str(m)] = {
            "sum_of_five_projection_medians_by_pair_ms": [statistics.median(control), statistics.median(candidate)],
            "sum_of_five_projection_range_ms": [[min(side), max(side)] for side in (control, candidate)],
            "paired_saving_ms": saved,
            "timing_passed": (statistics.median(saved) >= 1.0 and
                              sum(delta > 0 for delta in saved) >= 7 and max(candidate) < min(control)),
        }
    return result


def check_device(ordinal, records):
    proposals = records["DFLY_KV_PROPOSAL"]
    require([(r["prefix"], r["mode"]) for r in proposals] == case_matrix(), "incomplete proposal cases")
    for p in proposals:
        require(p["ordinal"] == ordinal and f"GPU-{uuid.UUID(hex=p['uuid'])}" == CARD_UUIDS[ordinal]
                and p["target_layers"] == [25, 29, 33, 37, 41]
                and p["raw_logits_each_arm"] == 604160 and len(p["ids"]) == len(p["support"]) == 5
                and p["positions"] == list(range(p["position"] + 1, p["position"] + 6)),
                "wrong proposal binding or shape")
    for mode, (top_k, seed) in zip(MODES, ((120832, 0), (20, 6), (120832, 713)), strict=True):
        rows = [p for p in proposals if p["mode"] == mode]
        require(all(p["top_k"] == top_k and p["seed"] == (17 if mode == "greedy" and p["prefix"] != "bos" else seed)
                    for p in rows), f"sampler settings differ: {mode}")
        require([p["anchor"] for p in rows] == [220, 40, 1134, 17024]
                and [p["position"] for p in rows] == [1, 32, 33, 34], "pending anchor or history length differs")
    wide = [p for p in proposals if p["mode"] == "seeded_wide"]
    require(all(min(p["support"]) > 64 for p in wide), "wide sampler did not exercise wide support")
    return event_summaries(records["DFLY_KV_EVENTS"])


def verify_guard(raw):
    before = read(raw / "gpu-before.json")
    require(before == read(raw / "gpu-after.json") and [r[:3] for r in before] ==
            [[str(i), gpu, pci] for i, (gpu, pci) in enumerate(zip(CARD_UUIDS, PCI, strict=True))],
            "rig UUID or PCI identity differs")
    require(read(raw / "dfly-kv-exit.json")["returncode"] == 0 and not read(raw / "cleanup.json")["errors"]
            and (raw / "restored.json").is_file(), "component or restoration failed")
    report = read(raw / "component.json")
    require(report["passed"] is True and report["device_executed"] is True
            and report["candidate_cubin_sha256"] == CUBIN
            and set(report["devices"]) == {"0", "1"}, "incomplete physical receipt")
    devices = {str(i): check_device(i, report["devices"][str(i)]) for i in (0, 1)}
    return {
        "schema": "hy4-dfly-kv-qualification/v1", "passed": True, "physical_component_passed": True,
        "candidate_cubin_sha256": CUBIN, "source_report_sha256": sha(raw / "component.json"),
        "timing_passed": all(by_width[str(m)]["timing_passed"] for by_width in devices.values() for m in WIDTHS[1:]),
        "devices": devices,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "output must be new")
    if args.execute:
        require(os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
                and (args.output.parent / "takeover.json").is_file()
                and (args.output.parent / "dfly-kv-operator-argv.json").is_file(),
                "physical gate requires the W22 takeover and operator receipts")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require(sha(ROOT / "project.cubin") == CUBIN, "candidate image differs")
    report = {"schema": "hy4-dfly-kv-component/v1", "candidate_cubin_sha256": CUBIN,
              "passed": True, "device_executed": args.execute, "devices": {}}
    if args.execute:
        for ordinal in (0, 1):
            records = run_test("dfly_kv_full_five_physical", args.checkpoint, ordinal,
                               ("DFLY_KV_PROPOSAL", "DFLY_KV_EVENTS"))
            check_device(ordinal, records)
            report["devices"][str(ordinal)] = records
    else:
        rows = run_test("dfly_kv_full_five_trained_mock", args.checkpoint, 1, ("DFLY_KV_MOCK",))["DFLY_KV_MOCK"]
        require([(r["prefix"], r["mode"]) for r in rows] == case_matrix()
                and all(r["layers"] == r["heads"] == 5 for r in rows), "incomplete mocked dispatch receipt")
        report["mock_dispatches"] = rows
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
