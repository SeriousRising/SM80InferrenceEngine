"""Replay both physical cards' packed-consumer orders and the W22 handback."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from verify_hy4_packed_consumer import ARMS, digest, read_rows, require, timing, verify

CARDS = ("a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8")
AUTH = b"authenticated models OK\nauthenticated chat arithmetic OK 4\n"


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


def replay(archive, incumbent):
    run = archive / "run"
    proof = verify(run)
    raw = read_rows(run / "packed-consumer.log")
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
            require({x["output_sha256"] for x in timing(full)} == {sha256(a.tobytes()).hexdigest()},
                    "timed full output differs from archived alias")
            case["consumer_summed"] = paired(sums)
            case["map_through_consume"] = paired(orders(full["samples"]))
        cases.append(case)
    return dict(schema="hy4-packed-consumer-orders/v1", inventory_sha256=proof["inventory_sha256"],
                raw_files=proof["raw_files"], raw_log_sha256=proof["raw_log_sha256"],
                handback_sha256=digest(archive / "handoff.json"),
                handback=handback(archive, incumbent, "packed-consumer"), cases=cases)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("incumbent", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.archive, read(args.incumbent)), indent=2, allow_nan=False))
