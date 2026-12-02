"""Replay both physical cards' packed-consumer orders and the W22 handback."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(path) for path in (HERE / "tools", HERE, HERE.parent, HERE.parents[1] / "tools")]
from packed_guard import CUT_MIB, CUT_PREFLIGHT, CUT_SEAL, guard_window, telemetry_peaks
from verify_hy4_packed_consumer import ARMS, digest, read_rows, require, timing, verify

CARDS = ("a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8")
AUTH = b"authenticated models OK\nauthenticated chat arithmetic OK 4\n"
HISTORICAL_SEAL = "16e960b4c1e363599087a804a7e6d9be34721a643453b41c11117891349b087f"
CUTS = {f"cut-{past}-p64-{pattern}" for past, patterns in (
    (0, ("common", "swa")), (960, ("common", "swa")),
    (4032, ("common", "spread", "swa")), (8192, ("common", "spread")),
) for pattern in patterns}


def read(path):
    return json.loads(path.read_bytes())


def handback(archive, incumbent, label):
    run = archive / "run"
    before = read(run / "predecessor.json")
    after = read(run / "restored.json")["predecessor"]
    receipt = read(archive / "handoff.json")
    roster = read(run / "gpu-before.json")
    snapshot = digest(run / "predecessor.json")
    require(read(archive / "remote-status.json") ==
            dict(phase="guarded-window", ok=True, run_created=True, takeover=True, restored=True)
            and read(run / "snapshot-pin.json")["sha256"] == snapshot
            and read(run / "takeover.json")["snapshot_sha256"] == snapshot
            and read(run / f"{label}-exit.json")["returncode"] == 0
            and read(run / "cleanup.json")["errors"] == {}
            and roster == read(run / "gpu-after.json")
            and tuple(r[1].removeprefix("GPU-").replace("-", "") for r in roster) == CARDS
            and read(archive / "incumbent-roster.json") == {"cards": roster, "pid": before["engine"]["pid"]}
            and receipt["roster"] == {"cards": roster, "pid": after["engine"]["pid"]}
            and receipt["restored_sha256"] == digest(run / "restored.json")
            and receipt["probe_sha256"] == digest(archive / "authenticated-restore.txt")
            and all((archive / f"authenticated-{phase}.txt").read_bytes() == AUTH for phase in ("before", "restore"))
            and (run / "gpu.csv").stat().st_size > 0, "W22 handback, roster or authenticated probe differs")
    for key in ("hostname", "launcher", "launcher_sha256", "boot_id"):
        require(before[key] == after[key] == incumbent.get(key, before[key]), f"incumbent {key} changed")
    for group in ("engine", "proxy"):
        epochs = {"pid", "start_ticks"}
        pinned = {k: v for k, v in incumbent[group].items() if k not in epochs}
        require(all(before[group].get(k) == v for k, v in pinned.items())
                and {k: v for k, v in before[group].items() if k not in epochs}
                == {k: v for k, v in after[group].items() if k not in epochs}
                and before[group]["start_ticks"] != after[group]["start_ticks"],
                f"incumbent {group} did not return in a fresh epoch")
    return receipt


def paired(values):
    a, b = values
    return dict(pairs_ms=list(zip(a, b)), median_ms=[median(a), median(b)],
                range_ms=[[min(a), max(a)], [min(b), max(b)]],
                candidate_wins=sum(y < x for x, y in zip(a, b)),
                paired_savings_ms=[x - y for x, y in zip(a, b)])


def orders(samples):
    return [[x["ms"] for x in samples if x["arm"] == arm] for arm in ARMS]


def same_words(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
            "physical output words differ")


def extension_cases(dry, physical, preflight_sha):
    require(dry[0]["inventory_sha256"] == physical[0]["inventory_sha256"] == CUT_SEAL
            and preflight_sha == CUT_PREFLIGHT and physical[0] == (dry[0] | {"mode": "cuda"}),
            "packed-cuts requires its sealed extension inventory and dry geometry")
    planned = [row["case"] for row in dry[1:-1]]
    cases = [row for row in physical if row.get("checked") is True]
    require(len(planned) == len(CUTS) and set(planned) == CUTS and len(cases) == 2 * len(CUTS)
            and {(row["ordinal"], row["case"]) for row in cases} == {(i, case) for i in (0, 1) for case in CUTS}
            and all(row["map_through_consume_events"] is not None for row in cases),
            "packed-cuts requires every timed extension case on both ordinals")


def replay(archive, incumbent, *, extension_payload=None, wide_series=None):
    run = archive / "run"
    raw = read_rows(run / "packed-consumer.log")
    if extension_payload is not None:
        dry = run / "packed-consumer-preflight.log"
        series = wide_series or "packed-cuts"
        if wide_series is None:
            extension_cases(read_rows(dry), raw, digest(dry))
        else:
            component = extension_payload / "packed-consumer"
            plan = read(component / "wide-plan.json")
            points = plan["selections"][series]["points"]
            seals = extension_payload / "wide-preflight-sha256.json"
            inventory = read(extension_payload / "inventory.json")
            require(digest(seals) == inventory[seals.name]["sha256"]
                    and digest(dry) == read(seals)[series],
                    "wide component preflight differs from the sealed binaries and causal geometry")
            preflight = read_rows(dry)
            require(preflight[0]["inventory_sha256"] == digest(component / "inventory.json")
                    and raw[0] == (preflight[0] | {"mode": "cuda"})
                    and len(preflight[1:-1]) == len(points)
                    and all(all(row[k] == point[k] for k in ("case", "past", "rows", "heads"))
                            and row["archived_w22_stage_medians_ms"] is None
                            for row, point in zip(preflight[1:-1], points, strict=True))
                    and all(row["map_through_consume_events"] is not None for row in raw if row.get("checked") is True),
                    "wide component preflight or physical point differs from the selection")
        _, _, rig, *_ = guard_window(archive, extension_payload, series)
        require([r["rig"] for r in raw if "rig" in r] == [rig], "component rig differs from the window guard")
        peaks = telemetry_peaks(run, CUT_MIB)
    else:
        require(raw[0]["inventory_sha256"] == HISTORICAL_SEAL, "expected the historical W22 component inventory")
    proof = verify(run, allow_case_failures=wide_series is not None)
    if extension_payload is None:
        require(proof["raw_files"] == 444, "historical W22 raw file count differs")
    devices = [row for row in raw if "device" in row]
    require(tuple(r["device"]["uuid"] for r in devices) == CARDS
            and all(r["resources"][ARMS[1]] == dict(binary_version=80, local_bytes_per_thread=0,
                                                    max_blocks_per_sm=5, registers_per_thread=30,
                                                    static_shared_bytes=29784) for r in devices),
            "packed consumer device identity or launch attributes differ")
    stripes = {}
    for row in raw:
        if "stripe" in row:
            stripes.setdefault((row["ordinal"], row["case"]), []).append(row["stripe"])
    cases = []
    for row in (r for r in raw if r.get("checked") is True):
        card, name, full = row["ordinal"], row["case"], row["map_through_consume_events"]
        base = run / "packed-consumer-raw" / f"gpu{card}" / name
        case = dict(ordinal=card, case=name, past=row["past"], rows=row["rows"], heads=row["heads"],
                    slabs=row["slabs"], stripes=[])
        sums = [[0.] * 6 for _ in ARMS]
        for stripe in stripes[card, name]:
            stem = f"q{stripe['first']}-h{stripe['head_start']}-"
            with np.load(base / f"{stem}{ARMS[0]}.npz") as a, np.load(base / f"{stem}{ARMS[1]}.npz") as b:
                require(a.files == b.files, "raw stripe observables differ")
                for field in a.files:
                    same_words(a[field], b[field])
                output = a["aliased_output"]
                require(output.shape == (row["rows"], row["heads"], 256) and output.dtype == np.dtype("uint16"),
                        "aliased stripe geometry differs")
                if full is None:
                    for arm in ARMS:
                        with np.load(base / f"{stem}{arm}-release.npz") as release:
                            same_words(output, release["aliased_output"])
            if full is not None:
                samples = timing(stripe["consume_events"])
                require({x["output_sha256"] for x in samples} == {sha256(output.tobytes()).hexdigest()},
                        "timed stripe output differs from archived alias")
                values = orders(samples)
                sums = [[p + q for p, q in zip(x, y)] for x, y in zip(sums, values)]
                case["stripes"].append(dict(geometry=[stripe[k] for k in ("first", "head_start", "height")],
                                            **paired(values)))
        if full is not None:
            a, b = (np.load(base / f"whole-{arm}.npy") for arm in ARMS)
            same_words(a, b)
            require(a.shape == (row["rows"], row["heads"], 256) and a.dtype == np.dtype("uint16"),
                    "aliased whole ticket geometry differs")
            require({x["output_sha256"] for x in timing(full)} == {sha256(a.tobytes()).hexdigest()},
                    "timed full output differs from archived alias")
            case["consumer_summed"] = paired(sums)
            case["map_through_consume"] = paired(orders(full["samples"]))
        cases.append(case)
    extension = {}
    if extension_payload is not None:
        count = len(points) if wide_series else len(CUTS)
        extension = dict(evidence_scope="guarded physical wide component" if wide_series
                         else "guarded physical cut extension", window_peak_gpu_mib=peaks)
        if wide_series:
            extension.update(planned_cases_per_ordinal=count, verified_cases_by_ordinal=[
                sum(row["ordinal"] == card for row in cases) for card in (0, 1)],
                failed_cases=proof["failed_cases"])
        else:
            extension["extension_cases_per_ordinal"] = count
        if (archive / "SYNTHETIC-CPU-FIXTURE").is_file():
            extension.update(evidence_scope="synthetic CPU cut replay", extension_cases_per_ordinal=0,
                             synthetic_extension_cases_per_ordinal=count)
    return dict(schema="hy4-packed-consumer-orders/v1", inventory_sha256=proof["inventory_sha256"],
                raw_files=proof["raw_files"], raw_log_sha256=proof["raw_log_sha256"],
                handback_sha256=digest(archive / "handoff.json"),
                handback=handback(archive, incumbent, "packed-consumer"), cases=cases, **extension)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("--extension", action="store_true")
    parser.add_argument("--wide-series")
    args = parser.parse_args()
    try:
        payload = Path(__file__).resolve().parents[1] if args.extension or args.wide_series else None
        report = replay(args.archive, read(args.incumbent), extension_payload=payload, wide_series=args.wide_series)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        if not args.extension and not args.wide_series:
            raise
        print(json.dumps(dict(evidence_scope="incomplete cut extension", extension_cases_per_ordinal=0,
                              archive=str(args.archive), error=str(exc)), indent=2))
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
