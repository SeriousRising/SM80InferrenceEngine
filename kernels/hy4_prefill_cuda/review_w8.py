#!/usr/bin/env python3
"""Cross-check the immutable W8 receipt against its operands, reference intermediates and v1 replay."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group(archive, prefix):
    return {k.removeprefix(prefix): archive[k] for k in archive.files if k.startswith(prefix)}


def payload(arrays):
    h = hashlib.sha256()
    for key, a in sorted(arrays.items()):
        h.update(f"{key} {a.dtype.str} {a.shape}\n".encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def near(a):
    if a.dtype == np.uint16:
        return int(np.count_nonzero((a & 0x7fff) <= 0x3a80))  # BF16 2**-10
    return int(np.count_nonzero(np.abs(a) <= 2.0 ** -10))


def check_numeric(check, elements, near_zero, masked=0):
    require(check["passed"] and check["elements"] == elements and check["near_zero_elements"] == near_zero
            and check["reference_masked"] == masked, "reference element, mask or near-zero count differs")
    for key in ("bit_mismatches", "over_1ulp", "max_ordered_ulp", "unexpected_nonfinite_or_mask",
                "near_zero_over_1ulp", "near_zero_max_ordered_ulp"):
        require(check[key] == 0, "W8 upstream mismatch: " + key)


def audit_case(name, data, stages, record, rates):
    checks = record["checks"]
    q, h, width = data["q"].shape
    n = len(data["kv"])
    pos, slots = np.arange(n - q, n), np.arange(n)
    causal = slots[None] <= pos[:, None]
    if h == 32:
        ids = data["selected"]
        for r, row in enumerate(ids):
            valid = row[row >= 0]
            require(len(valid) == min(512, int(pos[r]) // 4 + 1) and valid[-1] == pos[r] // 4
                    and np.all(np.diff(valid) > 0) and np.all(row[len(valid):] == -1), f"{name} group order")
            causal[r] &= np.isin(slots // 4, valid)
        frozen_mask = np.unpackbits(data["pinned_mask"], axis=1, count=n, bitorder="little")
        require(np.array_equal(causal, frozen_mask), name + " token mask")
        for key, size in (("selected_vs_frozen", q*512), ("device_selection_vs_pinned_token_mask", q*n)):
            require(checks[key]["passed"] and checks[key]["mismatches"] == 0 and checks[key]["elements"] == size, key)
    else:
        causal &= slots[None] > pos[:, None] - 512
    pairs = int(causal.sum())
    checked, active, counts = Counter(), Counter(), Counter()
    key_tiles = pv_slots = union_keys = 0
    for i in range(0, q, 16):
        last = pos[min(i + 15, q - 1)]
        if h == 64:
            union = np.arange(max(0, pos[i] - 511), last + 1)
            key_tiles += np.unique(union // 16).size
        else:
            valid = np.unique(ids[i:i+16])
            union = ((valid[valid >= 0, None] * 4) + np.arange(4)).ravel()
            union = union[union <= last]
            key_tiles += (len(union) + 15) // 16
        union_keys += len(union)
        pv_slots += 2 * np.unique(union // 2).size
        total = n*h*448
        live = len(union)*h*448
        check_numeric(checks[f"stage_expansion_qtile_{i//16}"], total, total-live+near(stages["expansion"][union]))
        checked["expansion"] += total
        active["expansion"] += live
    for stage in ("scaled", "probability", "ungated", "sigmoid", "gated"):
        values = data["expected"] if stage == "gated" else stages[stage]
        check_numeric(checks["prefill_vs_pinned_eager" if stage == "gated" else "stage_"+stage], values.size, near(values))
        checked[stage] = values.size
        active[stage] = pairs*h if stage in ("scaled", "probability") else values.size
    counts["gated_near_zero"] = near(data["expected"])
    if "archived" in data:
        require(np.array_equal(data["archived"], data["expected"]), name + " model pre-output hook")
        check_numeric(checks["prefill_vs_archived_o_proj_input"], data["expected"].size, counts["gated_near_zero"])
        counts["trained_gated"] = data["expected"].size
    idx_live = idx_mma = 0
    if h == 32:
        checked["selection_ids"] = ids.size
        active["selection_ids"] = int(np.count_nonzero(ids >= 0))
        checked["selection_mask"] = causal.size
        active["selection_mask"] = pairs
    if "scores" in data:
        own = pos // 4
        idx_live = int(own.sum())
        idx_mma = int(((own+15)//16).sum()) * 2*128
        scores = data["scores"]
        expected_mask = np.arange(n//4) >= own[:, None]
        require(np.array_equal(np.isneginf(scores), expected_mask), name + " masked FP32 scores")
        for stage, key, a, live in (("index_scores","index_vs_frozen",scores,idx_live),
                                    ("raw_dots","stage_raw_dots",stages["raw_dots"],idx_live*16)):
            check_numeric(checks[key], a.size, near(a), int(expected_mask.sum()) if stage == "index_scores" else 0)
            checked[stage], active[stage] = a.size, live
    for key, chk in checks.items():
        if "_instrumentation_preserved_" in key:
            require(chk["passed"] and chk.get("mismatches",0) == chk.get("bit_mismatches",0) == 0, key)
    require(record["candidate_first_difference"] == {"attention":None, "index":None},name)
    mma = {"projection_rank1_mma": key_tiles*h*(192+192+448)//8*512 if n > 1 else 0,
           "qk_rank1_mma": key_tiles*h*3*2*256, "pv_rank1_mma": pv_slots*h*32, "index_rank1_mma": idx_mma}
    issued = sum(mma.values())*4096
    for key, value in {**mma,"issued_tensor_flops":issued,"visible_query_key_pairs":pairs,
                       "key_tiles_per_head_per_pass":key_tiles,"queries":q,"past":n-q,"heads":h}.items():
        require(record["work"][key] == value, f"{name} {key}")
    useful = dict(expansion=union_keys*h*448*512*2, qk=pairs*h*256*2, pv=pairs*h*256*2,
                  index_scores=idx_live*16*128*2)
    return dict(past=n-q,rows=q,heads=h,visible_pairs=pairs,union_keys_over_16_query_tiles=union_keys,
                key_tiles_per_pass=key_tiles,checked=dict(checked),active=dict(active),counts=dict(counts),
                w8_issued_tensor_flops=issued,w8_projection_fraction=mma["projection_rank1_mma"]*4096/issued,
                scalar_bos_projection_fmas=record["work"]["bos_projection_scalar_fmas"],
                dense_calibration_equivalent_ms=issued/1e9/rates,staged_useful_flops=useful,
                staged_useful_gflops=sum(useful.values())/1e9,
                raw_scalar_over_one={key:checks[key]["over_1ulp"] for key in ("prefill_vs_scalar","index_vs_scalar") if key in checks},
                raw_scalar_max_ulp={key:checks[key]["max_ordered_ulp"] for key in ("prefill_vs_scalar","index_vs_scalar") if key in checks})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "physical", "hardware", "json"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args()
    w8 = json.loads(args.physical.read_text())
    old_path = args.bundle/"v1/device.json"
    v1 = json.loads(old_path.read_text())
    fixture = args.bundle/"fixture.npz"
    require(sha(fixture) == w8["fixture_sha256"] == "2c43ac11673522a2c3567d4c8932b4c479a45c91bee69fd672eb065bdd1ad935"
            and sha(old_path) == w8["baseline_receipt_sha256"] == "d9b8b616a9b669baf6efcc8b3f6149e1c5cb32959217fd962095235f9b154f3d",
            "frozen artifact digest differs")
    for item, pack in {"candidate":"candidate", "original":"original", "candidate_trace":"candidate/trace-faithful",
                       "original_trace":"candidate/trace-original", "scalar":"mla"}.items():
        manifest = args.bundle/"packs"/pack/"manifest.json"
        expected = w8["scalar_manifest_sha256"] if item == "scalar" else w8["manifests"][item]
        require(sha(manifest) == expected, item+" manifest")
        images = {e["cubin"]:e["sha256"] for e in json.loads(manifest.read_text())["kernels"]}
        require(all(sha(manifest.parent/n) == digest for n,digest in images.items()), item+" image")
    require(w8["complete"] and w8["device_executed"] and w8["candidate_vs_pinned_passed"]
            and not w8["passed"] and not v1["passed"] and w8["sm"] == 80, "expected physical outcomes")
    rates = json.loads(args.hardware.read_text())["rates"]
    rate, = [r for r in rates if (r["gpu"],r["kind"],r["m"],r["n"],r["k"]) == (0,"bf16_lt_flops",8192,8192,8192)]
    cases = {}
    with np.load(fixture, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        for name, case in w8["cases"].items():
            data, stages = (group(archive,f"{name}/{k}/") for k in ("operands","stages"))
            for key, arr in (("payload_sha256",data), ("stage_sha256",stages)):
                require(payload(arr) == w8[key][name] == meta[key][name], name+" "+key)
            if name in v1["cases"]:
                require(all(case["original_release"].get(k) == value for k,value in v1["cases"][name]["checks"].items()),
                        name+" repeated original physical comparison")
            cases[name] = audit_case(name,data,stages,case,rate["median_rate"])
    totals = {key:dict(sum((Counter(c[key]) for c in cases.values()),Counter())) for key in ("checked","active","counts")}
    report = dict(w8_device_sha256=sha(args.physical),original_device_sha256=sha(old_path),fixture_sha256=sha(fixture),
                  aggregate_passed=w8["passed"],candidate_vs_pinned_passed=True,v1_repeated_cases=len(v1["cases"]),
                  reference_rate=rate,measured_w8_kernel_ms=None,cases=cases,totals=totals)
    args.json.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
