"""Replay trained DFly2 proposal inputs and verify an exclusive two-card receipt."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
BASELINE = "4e90f5196bc6e309a850ce153f1db191c1808d793a2bae9aac44a22f57729256"
CUBIN = "aa74be9aa079701374a146515c029b20ed06601b379f5de4988ad8aff327e839"
MANIFEST = "5774eb4018a1478e952c5f46560cad10f1e548ed91d6d2f0788748746d1f4be9"
DRAFT_MANIFEST = "5fee9a53ddb395a0cf070d6a9c3b6733c42ef0971883c976547653ea29812def"
DRAFT_CUBIN = "be85d3dda8664f2990dc6d6807f9f6d43669da7bf18d574f757d4c04cbdc6ad0"
BOS = "6fe7c3f00e4ff24e1a6f71c76adb77e3b6732e6853db8dee597c4bd6b1bec6ad"
W15_LAW = "5fbe6ffbbca628d8d333a4ba58cbc22b742503254d35a63651a4fa73a329a5b7"
W15_RUN = "8dc534ee2e80c933af8996519caf0ce1c6a54a94f7cccf123d0f4d67408bb2b3"
W17_ELF = "7292a227186d07c69d37c88e4549d1eb3530a4094102464dd883bf346a768418"
WARMUP, REPEAT = 2, 8
MODES = ["greedy", "seeded_shortlist", "seeded_wide"]
NATIVE = [
    ("dfly_greedy", "parity-20261201T224043Z/dfly-local-greedy.safetensors",
     "b4a004c47696641141fc5d9a5529df0349143ba380da211ff9b566bab43f86ae"),
    ("dfly_seed6_t08", "parity-20261201T230727Z/dfly-early.safetensors",
     "fb38056fbf74d866e92727fe5c4aceedb9d21d054ece73ef5fed0c9e96aed0e4"),
    ("dfly_seed713_t09", "parity-20261201T230727Z/dfly-full-09.safetensors",
     "8e8f8c80455ee501df12ae9d017123b182eeb70bbcded2359424ef1fa6722c76"),
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(path, expected):
    require(sha(path) == expected, f"file SHA-256 differs: {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(parent, dest):
    source = parent / "hy4-fp32-head-v1/final/portable"
    manifest = read(pinned(source / "manifest.json", MANIFEST))
    elf = pinned(source / "evidence/w17.elf", W17_ELF).read_bytes()
    ptx = pinned(source / "w17-head.ptx", BASELINE).read_bytes()
    release = manifest["releases"]["w17"]
    require(len(release["embedded_offsets"]) == 2 and all(
        elf[offset:offset + len(ptx)] == ptx for offset in release["embedded_offsets"]),
        "both W17 release PTX copies must match")
    require((source / "w15-head.ptx").read_bytes() == ptx, "W15 PTX differs")
    for name in ("projection", "head", "cases", "pack", "provenance"):
        (dest / name).mkdir()
    shutil.copyfile(source / "manifest.json", dest / "head/manifest.json")
    shutil.copyfile(pinned(source / "head.cubin", CUBIN), dest / "head/head.cubin")
    for name in ("gate.py", "driver.py", "fixtures.py", "oracle.so"):
        if name in manifest["files"]:
            pinned(source / name, manifest["files"][name])
        shutil.copyfile(source / name, dest / "projection" / name)
    # The reusable CUDA gate names its baseline after W15. The W17 copies were
    # verified above and the offline images also match the W15 release bytes.
    for ext in ("ptx", "cubin"):
        path = source / f"w17-head.{ext}"
        pinned(path, manifest["files"][path.name])
        shutil.copyfile(path, dest / f"projection/w15-head.{ext}")
    shutil.copyfile(dest / "head/head.cubin", dest / "projection/head.cubin")
    local = parent / "hillclimb-hy4"
    w15 = parent / "window/gates-15"
    law = pinned(w15 / "q1/q1-verification.json", W15_LAW)
    raw = pinned(local / "parity-20261202T054858Z/merged-profile-a.jsonl", W15_RUN)
    shutil.copyfile(pinned(w15 / "captures/bos.safetensors", BOS), dest / "cases/bos.safetensors")
    shutil.copyfile(law, dest / "provenance/w15-q1-verification.json")
    shutil.copyfile(raw, dest / "provenance/w15-merged-profile-a.jsonl")
    for name in ("w17-cuda-profile.jsonl", "w17-physical-events.json", "w17-release.json"):
        file = f"evidence/{name}"
        shutil.copyfile(pinned(source / file, manifest["files"][file]), dest / "provenance" / name)
    shutil.copyfile(pinned(local / "configs/parity-22-fp32-head.json",
                          "7f79efadc9d1d34ee559e144d0e2cc1f524a821dcf00c0ca95fc6b43fc54ee9c"),
                    dest / "provenance/w22-head.json")
    w22 = parent / "window/after-w22-projections/fp32-head/fp32-head-0xgdisp9/run"
    historical = read(dest / "provenance/w22-head.json")
    for receipt in sorted(w22.glob("fp32-head-*.json")):
        pin = historical["raw_sha256"].get(f"run/{receipt.name}")
        if pin and re.fullmatch(r"fp32-head-(events|parity)-gpu[01]\.json", receipt.name):
            shutil.copyfile(pinned(receipt, pin), dest / "provenance" / receipt.name)
    shutil.copyfile(pinned(parent / "hy4-reference/local-packages/dfly2.ref.qep", DRAFT_MANIFEST),
                    dest / "dfly2.ref.qep")
    pack = parent / "window/w17-ready/bundle/dfly"
    for name, pin in [("dfly-serving-v1.cubin", DRAFT_CUBIN),
                      ("manifest.json", "54c3e6914e07b04553cee5f7222917ec8c0afa3c414bb9640afa5841ac50560c")]:
        shutil.copyfile(pinned(pack / name, pin), dest / "pack" / name)
    rows = {}
    for line in raw.read_text().splitlines():
        match = re.search(r'(\{"phase":"independent_q1\.dfly_.*)$', line)
        if match:
            row = json.loads(match[1])
            if row["phase"].endswith(".summary"):
                rows[row["phase"]] = row
    cases = []
    for mode, (case, native, pin) in zip(MODES, NATIVE, strict=True):
        oracle = read(law)["verification_cases"][case]
        verified = rows[f"independent_q1.{case}.summary"]
        require(verified["failed_stages"] == 0 and verified["hf_release_matches"] is True
                and verified["accepted"] == oracle["accepted_drafts"]
                and verified["pending_anchor"] == oracle["pending_anchor"],
                f"W15 independent Q1 case failed: {case}")
        file = f"{mode}.safetensors"
        shutil.copyfile(pinned(local / native, pin), dest / "cases" / file)
        cases.append(dict(mode=mode, capture=file, capture_sha256=pin, q_sha256=oracle["ordered_q_sha256"],
                          draws=oracle["draws"], previous=oracle["draft_source"]["previous_ids"],
                          greedy=oracle["draft_source"]["hf_raw_argmax"], seed=oracle["seed"],
                          temperature=oracle["temperature"], top_p=oracle["top_p"],
                          top_k=120832 if oracle["top_k"] == -1 else oracle["top_k"],
                          w15_case=case, w15_release=oracle["release"], w15_verified=verified))
    write(dest / "cases/cases.json", dict(schema="hy4-dfly-proposal-rows/v1", cases=cases,
                                         w15_raw_sha256=W15_RUN, w15_law_sha256=W15_LAW,
                                         bos_sha256=BOS, w17_elf_sha256=W17_ELF))


def data():
    sys.path.insert(0, str(ROOT / "projection"))
    import gate
    import numpy as np
    from fixtures import safetensors_header, tensor

    def ids(file, name, count):
        header, start = safetensors_header(file)
        entry = header[name]
        require(entry["dtype"] == "I64" and entry["shape"] == [1, count], f"invalid {name}")
        lo, hi = entry["data_offsets"]
        with file.open("rb") as stream:
            stream.seek(start + lo)
            return np.frombuffer(stream.read(hi - lo), dtype="<i8").tolist()

    manifest = read(pinned(ROOT / "head/manifest.json", MANIFEST))
    cases = read(ROOT / "cases/cases.json")["cases"]
    require([c["mode"] for c in cases] == MODES, "proposal cases differ")
    rows = []
    for case, (label, _, pin) in zip(cases, NATIVE, strict=True):
        file = pinned(ROOT / "cases" / case["capture"], pin)
        require(case["w15_case"] == label
                and ids(file, "dfly.previous_ids", 5) == case["previous"]
                and ids(file, "dfly.greedy_ids", 5) == case["greedy"]
                and ids(file, "tokens", 1) == [120000], "native capture differs from W15 case")
        corrected, logits = (tensor(file, f"dfly.{name}") for name in ("corrected", "logits"))
        require(corrected.shape == (1, 5, gate.K) and corrected.dtype == np.dtype("<u2")
                and logits.shape == (1, 5, gate.N) and logits.dtype == np.dtype("<f4"), "wrong DFly shape/dtype")
        widened = (corrected.astype("<u4") << 16).view("<f4")
        for slot, (x, raw) in enumerate(zip(widened[0], logits[0].view("<u4"), strict=True)):
            name = f"{case['mode']}-{slot}"
            spec = dict(label=name, logical_m=1, n=gate.N, timed=True, expected_stats=gate.raw_stats(raw))
            rows.append((spec, x, raw))
    return gate, manifest, cases, rows


def rust(mode, checkpoint, ordinal=None):
    env = {**os.environ, "HY4_DFLY_GATE_CHECKPOINT": str(checkpoint),
           "HY4_DFLY_GATE_PACKAGE": str(ROOT / "dfly2.ref.qep"),
           "HY4_DFLY_GATE_CUBIN": str(ROOT / "pack/dfly-serving-v1.cubin"),
           "HY4_DFLY_GATE_HEAD": str(ROOT / "head"),
           "HY4_DFLY_GATE_CASES": str(ROOT / "cases"),
           "HY4_DFLY_GATE_CASES_SHA256": sha(ROOT / "cases/cases.json")}
    if ordinal is not None:
        env["HY4_DFLY_GATE_DEVICE"] = str(ordinal)
    result = subprocess.run([str(ROOT / "resident-test"), mode, "--ignored", "--nocapture", "--test-threads=1"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, flush=True)
    require(result.returncode == 0 and "1 passed" in result.stdout, f"DFly resident test failed: {mode}")
    return [json.loads(line.split("DFLY_PROPOSAL_CASE ", 1)[1]) for line in result.stdout.splitlines()
            if "DFLY_PROPOSAL_CASE " in line]


def run(args):
    gate, manifest, cases, rows = data()
    w = gate.weight(args.checkpoint, manifest["checkpoint"])
    oracle = gate.load_oracle(ROOT / "projection/oracle.so")
    for spec, x, raw in rows:
        gate.exact(raw, gate.host_projection(oracle, x, w, 1), spec["label"])
    rust("proposal_head_captured_proposal_laws", args.checkpoint)
    report = dict(passed=True, device_executed=args.execute, rows=len(rows), raw_words=len(rows) * gate.N,
                  case_bundle_sha256=sha(ROOT / "cases/cases.json"), devices={})
    if args.execute:
        options = argparse.Namespace(events=True, warmup=WARMUP, repeat=REPEAT)
        for ordinal in (0, 1):
            options.device = ordinal
            result = {"device_cases": []}
            gate.device_run(options, ROOT / "projection", manifest,
                            [(spec, x, w, raw) for spec, x, raw in rows], result)
            result["proposal_cases"] = rust("proposal_head_full_five_physical", args.checkpoint, ordinal)
            report["devices"][str(ordinal)] = result
    write(args.output, report)


def verify_guard(raw):
    gate, manifest, cases, rows = data()
    roster = read(raw / "gpu-before.json")
    require(roster == read(raw / "gpu-after.json") and [r[0] for r in roster] == ["0", "1"],
            "physical roster differs")
    require(read(raw / "dfly-proposal-exit.json")["returncode"] == 0, "guarded proposal job failed")
    path = raw / "component.json"
    report = read(path)
    require(report["passed"] is True and report["device_executed"] is True
            and report["rows"] == len(rows) and report["raw_words"] == gate.N * len(rows)
            and report["case_bundle_sha256"] == sha(ROOT / "cases/cases.json")
            and set(report["devices"]) == {"0", "1"}, "incomplete physical receipt")
    medians = {}
    for ordinal, gpu_uuid, *_ in roster:
        result = report["devices"][ordinal]
        identity = result["device"]
        require(identity["ordinal"] == int(ordinal) and identity["arch"] == "sm_80"
                and f"GPU-{uuid.UUID(hex=identity['uuid'])}" == gpu_uuid, "invalid CUDA card UUID")
        specs = [spec for spec, _, _ in rows]
        medians[ordinal] = {}
        for spec, row in zip(specs, result["device_cases"], strict=True):
            name = spec["label"]
            require(row["label"] == name and row["shape_mnk"] == [1, gate.N, gate.K]
                    and row["logical_m"] == 1 and row["parity"] == {
                        side: {"different": 0, **spec["expected_stats"]}
                        for side in ("original", "offline_original", "candidate")}, f"raw parity differs: {name}")
            pairs = row["samples"]
            require(len(pairs) == WARMUP + REPEAT, f"event pair count differs: {name}")
            for i, pair in enumerate(pairs):
                sides = ["original", "candidate"]
                require(pair["warmup"] == (i < WARMUP) and pair["order"] == sides[::1 if i % 2 == 0 else -1]
                        and set(pair["ms"]) == set(sides)
                        and all(math.isfinite(v) and v > 0 for v in pair["ms"].values()), f"bad event pair: {name}")
            measured = [p["ms"] for p in pairs[WARMUP:]]
            ratios = [value["candidate"] / value["original"] for value in measured]
            require(all(ratio <= gate.TOLERANCE for ratio in ratios)
                    and row["timing"]["paired_ratios"] == ratios, f"event gate failed: {name}")
            medians[ordinal][name] = {side: statistics.median(p[side] for p in measured) for side in sides}
        require(result["proposal_cases"] == [
            dict(ordinal=int(ordinal), mode=case["mode"], capture_sha256=case["capture_sha256"],
                 raw_logits_each_arm=5 * gate.N, raw_corrected_each_arm=5 * gate.K,
                 draws=case["draws"], q_sha256=case["q_sha256"]) for case in cases],
                "complete autoregressive draws or Q receipt differs")
    return dict(passed=True, schema="hy4-dfly-proposal-head-qualification/v1",
                physical_component_passed=True, candidate_cubin_sha256=CUBIN, baseline_ptx_sha256=BASELINE,
                dfly_manifest_sha256=DRAFT_MANIFEST, dfly_cubin_sha256=DRAFT_CUBIN, sampler_modes=MODES,
                card_uuids=[r[1] for r in roster], raw_words_per_card=gate.N * len(rows),
                same_input_event_medians_ms=medians, source_component_sha256=sha(path),
                case_bundle_sha256=report["case_bundle_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-parent", type=Path)
    parser.add_argument("--freeze-output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.freeze_parent is not None and args.freeze_output is not None and not args.execute:
        freeze(args.freeze_parent, args.freeze_output)
    elif args.checkpoint is not None and args.output is not None:
        run(args)
    else:
        parser.error("supply freeze inputs or the checkpoint and output")


if __name__ == "__main__":
    main()
