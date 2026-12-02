"""Derive cyclic32 comparisons from the six raw orders on each physical card."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

CONTROL = "hy4_reuse_project"
SLAB32 = "hy4_reuse_project_slab32_v1"
CANDIDATE = "hy4_reuse_project_cyclic32"
LOG_SHA = "071e608e1b79fe153752d26f25c26c663370d65c7a8e0a457cdc91b62c8230bc"
PREFLIGHT_SHA = "7c4efef714aaf510ce371b14b0f27849c80e9cfd687a6d32359f281fd181f87f"
MANIFEST_SHA = "0e46577ff789982a68744eb426671bc99a6158e14b117d5e070f75c42b67f00e"
CUBIN_SHA = "593c9f64761717fd3e4c2b3c0bf03bb2f28b38dbc234cf9b9759a75078686945"
CONTROL_SHA = "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d"
SEAL = "1e330021c2626c5bfc0b4a2057fbb853d661066301a4f8b4a4efae7f71f1c2b7"
CARDS = ["a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8"]
INDEXED_14K = {
    "w22-14000-p48-common", "w22-14000-p48-spread",
    "w22-14000-p48-ties", "w22-14000-p48-signed",
    "w22-14000-p64-common", "w22-14000-p64-spread",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scope(events, stripes):
    names = (CONTROL, SLAB32, CANDIDATE)
    orders = [tuple(x) for x in events["order"]]
    require(set(orders) == set(itertools.permutations(names)) and len(orders) == 6,
            "expected each of the six component orders once")
    require(set(events["arms"]) == set(names), "missing component arm")
    arms = {}
    for name, arm in events["arms"].items():
        intervals = arm["stripe_intervals_ms"]
        require(len(intervals) == 6 and all(len(row) == stripes for row in intervals),
                "missing stripe intervals")
        require(all(math.isfinite(x) and x > 0 for row in intervals for x in row), "invalid stripe event")
        totals = [sum(row) for row in intervals]
        require(len(arm["samples_ms"]) == 6 and all(
            math.isclose(a, b, abs_tol=1e-7) for a, b in zip(totals, arm["samples_ms"], strict=True)
        ) and math.isclose(median(totals), arm["median_ms"], abs_tol=1e-7),
                "raw stripe sums or median differ from the receipt")
        arms[name] = dict(samples_ms=totals, median_ms=median(totals), range_ms=[min(totals), max(totals)])
    a, b = (events["arms"][name]["stripe_intervals_ms"] for name in (CONTROL, CANDIDATE))
    return dict(arms=arms, paired_wins=sum(sum(y) < sum(x) for x, y in zip(a, b, strict=True)),
                stripe_wins=sum(v < u for x, y in zip(a, b, strict=True) for u, v in zip(x, y, strict=True)),
                stripe_pairs=stripes * 6, order=orders)


def summarize(path, preflight=None):
    dry = (preflight or path.with_name("cyclic32-preflight.log")).read_bytes()
    require(hashlib.sha256(dry).hexdigest() == PREFLIGHT_SHA, "component launch plan differs")
    planned = {r["case"]: r for r in map(json.loads, dry.splitlines()) if "slabs" in r}
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    header = records[0]
    require(header["mode"] == "cuda" and header["inventory_sha256"] == SEAL
            and header["measured_orders"] == 6 and header["warmup_orders"] == 2
            and header["cubin_sha256"][CANDIDATE] == CUBIN_SHA and header["cubin_sha256"][CONTROL] == CONTROL_SHA
            and records[-1] == {"complete": True, "device_executed": True}, "incomplete or wrong cyclic32 replay")
    devices = {r["ordinal"]: r for r in records if "device" in r}
    require(set(devices) == {0, 1} and [devices[i]["device"]["uuid"] for i in (0, 1)] == CARDS,
            "physical card identity differs")
    for record in devices.values():
        require(record["resources"][CANDIDATE] == {
            "binary_version": 80, "local_bytes_per_thread": 0, "max_blocks_per_sm": 8,
            "registers_per_thread": 64, "static_shared_bytes": 12544,
        }, "cyclic32 resource attributes differ")
    results = [{}, {}]
    for row in records:
        if "slabs" not in row:
            continue
        card, name = row["ordinal"], row["case"]
        heads, rows, past = (row[k] for k in ("heads", "rows", "past"))
        expected = planned.get(name)
        require(expected is not None and (heads, rows, past) == (
            expected["heads"], expected["rows"], expected["past"]), f"{name}: ticket differs from launch plan")
        require(name not in results[card] and row["strict_alias_words_per_arm"] == rows * heads * 256,
                "strict consumer coverage differs")
        stripes = 0
        per_slab = []
        for slab, geometry in zip(row["slabs"], expected["slabs"], strict=True):
            require(all(slab.get(key) == value for key, value in geometry.items()),
                    f"{name}: slab layout or per-arm projection dispatch differs from launch plan")
            count = slab["count"]
            stripe_count = math.ceil(heads / slab["stripe"])
            words_per_arm = slab["union"] * heads * 448
            require(slab["expansion_words_all_arms"] == 3 * words_per_arm, "raw expansion coverage differs")
            stripes += stripe_count
            per_slab.append(dict(count=count, capacity=slab["capacity"], union=slab["union"],
                                 heads_per_stripe=slab["stripe"],
                                 expansion_words_per_arm=words_per_arm,
                                 projection=scope(slab["projection_events"], stripe_count)))
        full = scope(row["map_to_consumer_events"], stripes)
        if name in INDEXED_14K:
            require((past, heads, rows) == (13952, 32, 48 if "-p48-" in name else 64)
                    and [(s["count"], s["capacity"], s["heads_per_stripe"]) for s in per_slab]
                    == [(32, 13984, 4), (rows - 32, past + rows, 4)], "14K component geometry differs")
            require(all(s["paired_wins"] == 6 and s["stripe_wins"] == s["stripe_pairs"]
                        for s in [full, *(slab["projection"] for slab in per_slab)]),
                    f"14K component regressed on card {card}: {name}")
        results[card][name] = dict(past=past, rows=rows, heads=heads, slabs=per_slab,
                                   strict_alias_words=row["strict_alias_words_per_arm"], full=full)
    require(set(results[0]) == set(results[1]) == set(planned) and len(planned) == 34
            and INDEXED_14K <= results[0].keys()
            and {r["ordinal"] for r in records if r.get("case") == "w18-raw-adversarial"
                 and r["checked_words_per_arm"] == 90496} == {0, 1}, "incomplete raw/component coverage")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--preflight", type=Path, help="sealed component geometry, by default beside the log")
    args = parser.parse_args()
    print(json.dumps(summarize(args.log, args.preflight), indent=2))
