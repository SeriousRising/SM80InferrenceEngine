"""Check the frozen singleton head without loading CUDA unless explicitly requested."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.append(str(here.parent / "hy4_ordered_bf16_cuda"))
from driver import Driver, Ptr, Uint
from fixtures import Checkpoint, digest, file_digest, load_oracle

BASE = "hy4_ordered_fp32_head"
BATCH = "hy4_ordered_fp32_batched_head"
CANDIDATE = "hy4_ordered_fp32_head_singleton_v1"
N, K, THREADS, ROWS_PER_BLOCK = 120832, 3072, 128, 32
GUARD = 64
SENTINEL = 0xa5
TOLERANCE = 0.95


def validate_bundle(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["schema"] != "hy4-fp32-head-singleton/v1":
        raise ValueError("unsupported head manifest")
    for name, expected in manifest["files"].items():
        path = bundle / name
        if not path.resolve().is_relative_to(bundle) or file_digest(path) != expected:
            raise ValueError(f"bundle digest mismatch for {name}")
    return manifest


def read_words(bundle, key, dtype, size):
    data = np.fromfile(bundle / key, dtype=dtype)
    if data.size != size:
        raise ValueError(f"incorrect number of words in {key}: {data.size} != {size}")
    return data


def weight(checkpoint, expected):
    ckpt = Checkpoint(checkpoint)
    if ckpt.index_hash != expected["index_sha256"]:
        raise ValueError("checkpoint index digest differs")
    w = ckpt.raw("lm_head.weight")
    if w.shape != (N, K) or w.dtype != np.dtype("<u2") or digest(w) != expected["weight_sha256"]:
        raise ValueError("checkpoint lm_head.weight differs")
    return w


def raw_stats(words):
    values = words.view("<f4")
    if not np.isfinite(values).all():
        raise ValueError("non-finite FP32 logits")
    return {"words": words.size, "sha256": digest(words),
            "argmax": int(np.argmax(values)), "positive_zero": int(np.count_nonzero(words == 0)),
            "negative_zero": int(np.count_nonzero(words == 0x80000000))}


def exact(want, got, where):
    if want.shape != got.shape:
        raise ValueError(f"incorrect output extent at {where}")
    mismatch = np.flatnonzero(want != got)
    if mismatch.size:
        i = mismatch[0]
        raise ValueError(f"{where}: {mismatch.size} raw differences, first at {i}: "
                         f"expected 0x{want[i]:08x}, got 0x{got[i]:08x}")


def launch(dev, fn, side, case, x, w, out):
    n, logical = case["n"], case["logical_m"]
    args = (Ptr(x), Ptr(w), Ptr(out))
    if side == "candidate":
        if logical != 1 or not 0 < n <= N or w % 16:
            raise ValueError("candidate requires logical M=1, K=3072 and aligned BF16 weights")
        blocks = (n + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
        dev.launch(fn, (blocks, 1, 1), THREADS, (*args, Uint(n)))
    elif logical == 1:
        dev.launch(fn, (n, 1, 1), 4, (*args, Uint(K)))
    else:
        dev.launch(fn, (n, 1, 1), 1, (*args, Uint(K), Uint(0 if logical < 4 else 192)))


def host_projection(oracle, x, w, logical):
    out = np.empty(w.shape[0], dtype="<u4")
    oracle.head_oracle(x, w, out, 1, w.shape[0], K, logical)
    return out


def inspect_inputs(bundle, manifest, checkpoint, report):
    w = weight(checkpoint, manifest["checkpoint"])
    small_w = read_words(bundle, "data/probe-w.bin", "<u2", 35 * K).reshape(35, K)
    oracle = load_oracle(bundle / "oracle.so")
    fixtures = []
    for case in manifest["cases"]:
        x = read_words(bundle, case["x"], "<f4", K)
        weights = small_w if case["n"] == 35 else w
        want = read_words(bundle, case["expected"], "<u4", case["n"])
        exact(want, host_projection(oracle, x, weights, case["logical_m"]), case["label"])
        if raw_stats(want) != case["expected_stats"]:
            raise ValueError(f"invalid expected-word receipt for {case['label']}")
        fixtures.append((case, x, weights, want))
        report["host"].append({"label": case["label"], "different": 0, **raw_stats(want)})
    return fixtures


def run_case(dev, modules, fixture, device_weight, timed, warmup, repeat, result):
    case, x, w, want = fixture
    logical = case["logical_m"]
    name = BASE if logical == 1 else BATCH
    sides = {"original": modules["original"][name], "offline_original": modules["offline"][name]}
    if logical == 1:
        sides["candidate"] = modules["candidate"][CANDIDATE]
    result.update(parity={}, samples=[])
    with ExitStack() as scope:
        d_x = dev.allocate(scope, x.nbytes, x)
        d_w = device_weight if case["n"] == N else dev.allocate(scope, w.nbytes, w)
        size = want.nbytes + 2 * GUARD
        d_out = dev.allocate(scope, size)
        dev.call("cuCtxSynchronize", [])

        def submit(side):
            launch(dev, sides[side], side, case, d_x, d_w, d_out + GUARD)

        def check(where):
            words = dev.read(d_out, size, "u1")
            if np.any(words[:GUARD] != SENTINEL) or np.any(words[-GUARD:] != SENTINEL):
                raise ValueError(f"{where}: projection changed an output canary")
            got = words[GUARD:-GUARD].view("<u4")
            exact(want, got, where)
            stats = raw_stats(got)
            if stats != case["expected_stats"]:
                raise ValueError(f"{where}: argmax or signed zero differs")
            return {"different": 0, **stats}

        for side in sides:
            dev.fill(d_out, size, SENTINEL)
            submit(side)
            dev.sync()
            result["parity"][side] = check(f"{case['label']} {side}")
        if not timed:
            return

        graphs = {side: dev.timed_graph(scope, lambda side=side: submit(side))
                  for side in ("original", "candidate")}
        for i in range(warmup + repeat):
            order = list(graphs) if i % 2 == 0 else list(reversed(graphs))
            pair = {"warmup": i < warmup, "order": order, "ms": {}}
            result["samples"].append(pair)
            for side in order:
                dev.fill(d_out, size, SENTINEL)
                ms = graphs[side]()
                pair["ms"][side] = ms if math.isfinite(ms) else repr(ms)
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"invalid CUDA event interval for {side}: {ms}")
                check(f"{case['label']} {side} pair {i}")
        pairs = [pair["ms"] for pair in result["samples"] if not pair["warmup"]]
        result["timing"] = {}
        for side in graphs:
            times = [pair[side] for pair in pairs]
            median = statistics.median(times)
            result["timing"][side] = dict(median_ms=median, min_ms=min(times), max_ms=max(times),
                                          effective_weight_gb_s=w.nbytes / median / 1e6)
        ratios = [pair["candidate"] / pair["original"] for pair in pairs]
        result["timing"]["paired_ratios"] = ratios
        result["timing"]["accepted"] = all(ratio <= TOLERANCE for ratio in ratios)


def device_run(args, bundle, manifest, fixtures, report):
    with Driver(args.device) as dev:
        report["device"] = {"ordinal": args.device, **dev.identity()}
        files = {"original": "w15-head.ptx", "offline": "w15-head.cubin",
                 "candidate": "head.cubin"}
        modules = {}
        for side, file in files.items():
            module = dev.module(bundle / file)
            names = (CANDIDATE,) if side == "candidate" else (BASE, BATCH)
            modules[side] = {name: dev.function(module, name) for name in names}
        threads = {BASE: 4, BATCH: 1, CANDIDATE: THREADS}
        report["resources"] = {side: {name: dev.resources(fn, threads[name])
                                    for name, fn in functions.items()}
                               for side, functions in modules.items()}
        for side in ("offline", "candidate"):
            for name, actual in report["resources"][side].items():
                expected = manifest["resources"][name]
                if (actual["binary_version"] != 80
                        or actual["local_bytes_per_thread"] != 0
                        or actual["registers_per_thread"] != expected["registers"]
                        or actual["static_shared_bytes"] != expected["shared_bytes"]):
                    raise ValueError(f"driver resources differ for {name}: {actual}")
        with ExitStack() as scope:
            w = next(w for case, _, w, _ in fixtures if case["n"] == N)
            d_w = dev.allocate(scope, w.nbytes, w)
            for fixture in fixtures:
                case = fixture[0]
                if args.events and not case["timed"]:
                    continue
                result = {"label": case["label"], "shape_mnk": [1, case["n"], K],
                          "logical_m": case["logical_m"]}
                report["device_cases"].append(result)
                run_case(dev, modules, fixture, d_w, args.events, args.warmup, args.repeat, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", type=int, choices=(0, 1))
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=12)
    args = parser.parse_args()
    if args.execute != (args.device is not None) or (args.events and not args.execute):
        parser.error("execution requires an explicit --device and --execute")
    if args.warmup < 2 or args.repeat < 6 or args.warmup % 2 or args.repeat % 2:
        parser.error("use an even number of warmup and measured pairs, at least 2 and 6")
    if sys.byteorder != "little":
        parser.error("frozen words require a little-endian host")

    bundle = args.bundle.resolve()
    report = {"status": "failed", "mode": "events" if args.events else "parity" if args.execute else "host",
              "manifest_sha256": None, "host": [], "device_cases": []}
    with args.output.open("x") as f:
        try:
            manifest = validate_bundle(bundle)
            report["manifest_sha256"] = file_digest(bundle / "manifest.json")
            report["checkpoint"] = manifest["checkpoint"]
            fixtures = inspect_inputs(bundle, manifest, args.checkpoint, report)
            if args.execute:
                device_run(args, bundle, manifest, fixtures, report)
            if args.events and (not report["device_cases"] or not all(
                    case["timing"]["accepted"] for case in report["device_cases"])):
                raise ValueError(f"candidate did not save at least {100 * (1 - TOLERANCE):.0f}% in all pairs")
            report["status"] = "passed"
        except Exception as err:
            report["error"] = str(err)
            raise
        finally:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(f"{report['mode']} passed: {len(report['host'])} host cases, "
          f"{len(report['device_cases'])} device cases, {args.output}")


if __name__ == "__main__":
    main()
