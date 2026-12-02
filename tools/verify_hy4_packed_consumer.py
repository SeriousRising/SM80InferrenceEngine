"""Verify the guard's two-card raw consumer receipts after restoration."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import median

ARMS = ("hy4_reuse_consume", "hy4_reuse_consume_packed")
LABEL = "packed-consumer"


def require(condition, text):
    if not condition:
        raise ValueError(text)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def timing(times):
    raw = times["samples"]
    orders = (ARMS, ARMS[::-1])*3
    require([(x["pair"], x["arm"]) for x in raw] ==
            [(i, arm) for i, pair in enumerate(orders) for arm in pair], "arm order differs")
    pins = {x["output_sha256"] for x in raw}
    require(len(pins) == 1 and all(math.isfinite(x["ms"]) and x["ms"] > 0 for x in raw),
            "invalid times or different output words across samples")
    for arm in ARMS:
        values = [x["ms"] for x in raw if x["arm"] == arm]
        require(times["stats"][arm] == dict(median_ms=median(values), min_ms=min(values), max_ms=max(values)),
                "sample statistics differ")
    return raw


def verify(run, *, allow_case_failures=False):
    dry = read_rows(run / (LABEL+"-preflight.log"))
    physical = read_rows(run / (LABEL+".log"))
    require(dry[0]["mode"] == "dry" and dry[-1]["complete"] and not dry[-1]["device_executed"]
            and dry[0]["inventory_sha256"] == physical[0]["inventory_sha256"]
            and dry[0]["binaries"] == physical[0]["binaries"], "dry and physical inventories differ")
    planned = {r["case"]: r for r in dry[1:-1]}
    require(len(planned) == dry[-1]["cases"] and physical[0]["mode"] == "cuda"
            and physical[-1]["complete"] and physical[-1]["device_executed"]
            and physical[-1]["cases_per_ordinal"] == len(planned), "incomplete replay")
    devices = [r["ordinal"] for r in physical if "device" in r]
    expected = {(card, case) for card in (0, 1) for case in planned}
    cases = [r for r in physical if r.get("checked") is True]
    failed = [r for r in physical if "failure" in r]
    require(not failed or allow_case_failures, "component case failed")
    require(devices == [0, 1] and len(cases) + len(failed) == len(expected)
            and {(r["ordinal"], r["case"]) for r in cases + failed} == expected, "missing or extra device case")
    require(all(isinstance(r["failure"], str) and r["failure"]
                and all(r[k] == v for k, v in planned[r["case"]].items()) for r in failed),
            "unbound failed component case")
    rejected = {(r["ordinal"], r["case"]) for r in failed}
    stripes = [r for r in physical if "stripe" in r and (r["ordinal"], r["case"]) not in rejected]
    require(len(stripes) == sum(r["checked_stripes"] for r in cases), "stripe totals differ")
    output = []
    verified_paths = set()
    for r in cases:
        card, name = r["ordinal"], r["case"]
        require(all(r[key] == want for key, want in planned[name].items()), "executed geometry differs")
        full = r["map_through_consume_events"]
        expected_stripes = {(q["first"], h0, min(q["stripe"], r["heads"]-h0)) for q in r["slabs"]
                            for h0 in range(0, r["heads"], q["stripe"])}
        stripe_rows = [x["stripe"] for x in stripes if (x["ordinal"], x["case"]) == (card, name)]
        require(len(stripe_rows) == len(expected_stripes) == r["checked_stripes"]
                and {(s["first"], s["head_start"], s["height"]) for s in stripe_rows} == expected_stripes,
                "missing or extra stripe")
        base = run / (LABEL+"-raw") / f"gpu{card}" / name

        def check(path, pin):
            require(digest(path) == pin and path not in verified_paths, f"incorrect raw bytes in {path}")
            verified_paths.add(path)

        total = {arm: [0.]*6 for arm in ARMS}
        for stripe in stripe_rows:
            samples = timing(stripe["consume_events"]) if full is not None else ()
            for x in samples:
                total[x["arm"]][x["pair"]] += x["ms"]
            require(stripe["raw_sha256"].keys() == set(ARMS), "missing raw arm")
            for arm, pin in stripe["raw_sha256"].items():
                stem = f"q{stripe['first']}-h{stripe['head_start']}-{arm}"
                if full is None:
                    require(pin.keys() == {"trace", "release"}, "missing release or trace")
                    check(base / f"{stem}-release.npz", pin["release"])
                    pin = pin["trace"]
                check(base / f"{stem}.npz", pin)
        row = dict(ordinal=card, case=name, checked_stripes=len(stripe_rows))
        if full is not None:
            timing(full)
            require(full["raw_sha256"].keys() == set(ARMS), "missing whole raw arm")
            for arm, pin in full["raw_sha256"].items():
                check(base / f"whole-{arm}.npy", pin)
            row.update(consumer_summed_samples_ms=total,
                       consumer_summed_median_ms={arm: median(values) for arm, values in total.items()},
                       map_through_consumer=full["stats"])
        output.append(row)
    require({p for p in (run / (LABEL+"-raw")).rglob("*") if p.is_file()} == verified_paths,
            "unexpected raw output files")
    return dict(passed=not failed, inventory_sha256=dry[0]["inventory_sha256"], raw_files=len(verified_paths),
                raw_log_sha256=digest(run / (LABEL+".log")), cases=output,
                **({"failed_cases": failed} if allow_case_failures else {}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
