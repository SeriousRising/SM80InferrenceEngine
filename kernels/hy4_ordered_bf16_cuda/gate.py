"""Compare original W15 PTX and the candidate on a single explicitly selected SM80."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import json
import statistics
import sys
from pathlib import Path

import numpy as np

# The operator runs this portable entry point with Python's isolated mode.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from driver import Driver, Ptr, Uint
from fixtures import Checkpoint, compare, digest, file_digest, generated_weight, probe_operands

BASE = "hy4_ordered_bf16"
HEAD = "hy4_ordered_fp32_head"
HEAD_BATCH = "hy4_ordered_fp32_batched_head"
FP8 = "hy4_fp8_dequant_bf16"
U32_MAX = 2**32 - 1
GUARD = 64
SENTINEL = 0xA5


@dataclass(frozen=True)
class Launch:
    name: str
    grid: tuple
    threads: int
    args: tuple

    def submit(self, driver, functions):
        driver.launch(functions[self.name], self.grid, self.threads, self.args)


def ceil(a, b):
    return (a + b - 1) // b


def chunks(m, limit):
    while m:
        size = limit - 1 if m == limit + 1 else min(m, limit)
        yield size
        m -= size


def plan(m, n, k, logical, head, narrow, candidate, x, w, out):
    if not (0 < m <= logical and 0 < n < 2**31 and 0 < k < 2**31):
        raise ValueError("invalid projection dimensions")
    align = 4 if head else 32
    if k % align or n * k > U32_MAX:
        raise ValueError("invalid K alignment or weight index extent")
    if head and (narrow or candidate):
        raise ValueError("the head uses its separate unchanged F32 ABI")
    if not head and logical != m:
        raise ValueError("the original backbone launch must preserve the entire logical M")
    if x % (4 if head else 16) or w % 16 or out % (2 if narrow else 4):
        raise ValueError("invalid buffer alignment")
    limit = min(65535, U32_MAX // max(n, k))
    if limit < 3 and m > limit:
        raise ValueError("projection row indexing exceeds uint32")
    start = 0
    for size in chunks(m, limit):
        args = (Ptr(x + start * k * (4 if head else 2)), Ptr(w),
                Ptr(out + start * n * (2 if narrow else 4)))
        if head:
            if logical == 1:
                yield Launch(HEAD, (n, size, 1), 4, args + (Uint(k),))
            else:
                panel = 0 if logical < 4 else 192
                yield Launch(HEAD_BATCH, (n, size, 1), 1, args + (Uint(k), Uint(panel)))
        else:
            panel = 512 if k <= 1024 else 1024
            if not candidate:
                yield Launch(BASE, (n, size, 1), 16, args + (Uint(k), Uint(panel), Uint(narrow)))
            elif logical == 1:
                yield Launch(BASE + "_m1_v1", (ceil(n, 8), 1, 1), 128,
                             args + (Uint(n), Uint(k), Uint(narrow)))
            elif n <= 128:
                yield Launch(BASE + "_small_v1", (n, ceil(size, 4), 1), 32,
                             args + tuple(Uint(v) for v in (size, n, k, panel, narrow)))
            else:
                rows = min(logical, 4)
                yield Launch(BASE + f"_m{rows}_v1", (ceil(n, 32), ceil(size, rows), 1), 128,
                             args + tuple(Uint(v) for v in (size, n, k, panel, narrow)))
        start += size


def read_words(bundle, c, field, dtype, count):
    path = bundle / c[field]
    if path.parent != bundle / "data":
        raise ValueError(f"invalid case path {path}")
    words = np.fromfile(path, dtype=dtype)
    if words.size != count:
        raise ValueError(f"invalid {field} size in {c['label']}")
    return words


def require_words(got, want, where):
    if got.shape != want.shape or got.dtype != want.dtype:
        raise ValueError(f"{where}: shape or dtype differs")
    neq = got != want
    if np.any(neq):
        i = int(np.argmax(neq))
        raise ValueError(f"{where}: {np.count_nonzero(neq)} mismatches, first at {i}: "
                         f"{int(got[i]):#x} vs {int(want[i]):#x}")


def read_weight(checkpoint, key, info):
    if key == "probe":
        data = probe_operands()[1], None, None
    elif key.startswith("generated-"):
        _, n, k = key.split("-")
        data = generated_weight(int(n), int(k)), None, None
    else:
        data = checkpoint.weight(key)
    w, _, _ = data
    if w.shape != (info["n"], info["k"]):
        raise ValueError(f"wrong projection shape for {key}")
    for array, field in zip(data, ("bf16_sha256", "fp8_sha256", "scale_sha256")):
        if (digest(array) if array is not None else None) != info[field]:
            raise ValueError(f"{field} mismatch for {key}")
    return data


def alternating(warmup, repeat, sample):
    order = []
    samples = {"original": [], "candidate": []}
    for i in range(-warmup, repeat):
        pair = ("original", "candidate") if i % 2 == 0 else ("candidate", "original")
        for side in pair:
            ms = sample(side)
            if i >= 0:
                if not 0 < ms < float("inf"):
                    raise ValueError(f"invalid CUDA event interval {ms}")
                samples[side].append(ms)
        if i >= 0:
            order.append(pair)
    return {"order": order, **{
        side: {"samples_ms": t, "median_ms": statistics.median(t),
               "minimum_ms": min(t), "maximum_ms": max(t)}
        for side, t in samples.items()
    }}


def run_case(dev, functions, bundle, case, tensors, warmup, repeat, parity_only):
    m, n, k, logical = (case[s] for s in ("m", "n", "k", "logical_m"))
    head = case["head"]
    w, codes, scales = tensors
    x = read_words(bundle, case, "x", "<f4" if head else "<u2", m * k)
    modes = [("f32", "<u4", False)] if head else [("f32", "<u4", False), ("bf16", "<u2", True)]
    parity = {}
    with ExitStack() as scope:
        d_x = dev.allocate(scope, x.nbytes, x)
        d_w = dev.allocate(scope, w.nbytes, w)
        d_output = dev.allocate(scope, m * n * 4 + 2 * GUARD)
        d_result = d_output + GUARD
        dev.call("cuCtxSynchronize", [])
        dequant = None
        if case["fp8_full"]:
            d_codes = dev.allocate(scope, codes.nbytes, codes)
            d_scales = dev.allocate(scope, scales.nbytes, scales)
            dev.call("cuCtxSynchronize", [])
            dequant = Launch(FP8, (ceil(k, 128), ceil(n, 32), 1), 128,
                             (Ptr(d_codes), Ptr(d_scales), Ptr(d_w), Uint(n), Uint(k)))

        def sentinel(expected):
            dev.fill(d_output, expected.nbytes + 2 * GUARD, SENTINEL)

        def check(expected, where):
            raw = dev.read(d_output, expected.nbytes + 2 * GUARD, "u1")
            if np.any(raw[:GUARD] != SENTINEL) or np.any(raw[-GUARD:] != SENTINEL):
                raise ValueError(f"output boundary overwritten in {where}")
            got = raw[GUARD:-GUARD].view(expected.dtype)
            require_words(got, expected, where)
            return got

        def submission(side, narrow, dequantize=False):
            ops = list(plan(m, n, k, logical, head, narrow, side == "candidate", d_x, d_w, d_result))
            if dequantize:
                ops.insert(0, dequant)

            def submit():
                for op in ops:
                    op.submit(dev, functions)
            return submit

        paths = [("project", False)]
        if dequant is not None:
            paths.append(("fp8_linear", True))

        timings = {}
        for path, full in paths:
            if full:
                dev.fill(d_w, w.nbytes, SENTINEL)
                dequant.submit(dev, functions)
                dev.sync()
                require_words(dev.read(d_w, w.size, "<u2"), w.reshape(-1), case["label"] + " dequant")
            for name, dtype, narrow in modes:
                expected = read_words(bundle, case, name, dtype, m * n)
                independent = (read_words(bundle, case, "canonical", dtype, m * n)
                               if "canonical" in case and (head or narrow) else None)
                sides = ["original"] if head else ["original", "candidate"]
                for side in sides:
                    sentinel(expected)
                    submission(side, narrow, full)()
                    dev.sync()
                    got = check(expected, f"{case['label']} {side} {path} {name}")
                    parity[f"{path}/{side}/{name}"] = {"words": m * n, "different": 0}
                    if independent is not None:
                        require_words(got, independent, f"{case['label']} {side} W15 capture")

                if not (case["timed"] and narrow and not parity_only):
                    continue
                with ExitStack() as graphs:
                    samples = {side: dev.timed_graph(graphs, submission(side, narrow, full))
                               for side in sides}

                    def sample(side):
                        sentinel(expected)
                        ms = samples[side]()
                        check(expected, f"{case['label']} {side} {path} timed")
                        return ms

                    timings[path] = alternating(warmup, repeat, sample)
        return {"label": case["label"], "shape_mnk": [m, n, k], "logical_m": logical,
                "origin": case["origin"], "parity": parity, "timings": timings,
                "weight_bytes": w.nbytes, "flops": 2 * m * n * k,
                "fp8_payload_bytes": codes.nbytes + scales.nbytes if codes is not None else None}


def manifest(bundle):
    p = bundle / "manifest.json"
    out = json.loads(p.read_text())
    for filename, sha in out["files"].items():
        file = bundle / filename
        if not file.is_relative_to(bundle) or ".." in Path(filename).parts or file_digest(file) != sha:
            raise ValueError(f"bundle file digest mismatch for {filename}")
    return out


def inspect_cases(bundle, cases):
    labels = set()
    for case in cases:
        label = case["label"]
        if label in labels:
            raise ValueError(f"duplicate case label {label}")
        labels.add(label)
        m, n, k, logical = (case[s] for s in ("m", "n", "k", "logical_m"))
        head = case["head"]
        for candidate, narrow in [(False, False)] + ([] if head else [(True, True)]):
            if not list(plan(m, n, k, logical, head, narrow, candidate, 16, 32, 64)):
                raise ValueError(f"empty launch list for {label}")
        read_words(bundle, case, "x", "<f4" if head else "<u2", m * k)
        ret = read_words(bundle, case, "f32", "<u4", m * n)
        if not head:
            ret = read_words(bundle, case, "bf16", "<u2", m * n)
        if "canonical" in case:
            recorded = read_words(bundle, case, "canonical", ret.dtype, ret.size)
            require_words(ret, recorded, label + " frozen host vs W15")
            if compare(ret, recorded) != case["host_vs_w15"]:
                raise ValueError(f"W15 receipt disagrees with raw words for {label}")
    by_label = {case["label"]: case for case in cases}
    for label, segment_word in [("probe-m1", 0x40000000), ("probe-m5", 0x40400000)]:
        probe = by_label[label]
        f32 = read_words(bundle, probe, "f32", "<u4", probe["m"] * probe["n"])
        bf16 = read_words(bundle, probe, "bf16", "<u2", f32.size)
        require_words(f32[:7], np.array([0x40000000, segment_word, 0x3F808000,
                      0x3F818000, 0, 0x80010000, 0x807F0000], dtype="<u4"), label)
        require_words(bf16[2:5], np.array([0x3F80, 0x3F82, 0], dtype="<u2"), label)
        if label == "probe-m5":
            i = 2 * probe["n"] + 5
            require_words(bf16[i:i + 1], np.array([0x8000], dtype="<u2"), label)
            require_words(f32[i:i + 1], np.array([0x80004000], dtype="<u4"), label)
    return len(labels)


def main(args):
    if args.execute and (args.checkpoint is None or args.device is None or args.output is None):
        raise ValueError("--execute requires --checkpoint, --device and --output")
    if args.execute and not args.parity_only and (args.repeat < 6 or args.warmup < 2):
        raise ValueError("timing requires at least six measured pairs and two warmup pairs")
    bundle = args.bundle.resolve()
    baked = manifest(bundle)
    fixtures = json.loads((bundle / "cases.json").read_text())
    cases = fixtures["cases"]
    report = {"manifest_sha256": file_digest(bundle / "manifest.json"),
              "fixtures_sha256": baked["files"]["cases.json"],
              "verified_cases": inspect_cases(bundle, cases)}
    if not args.execute:
        print(json.dumps(dict(report, status="host preflight passed"), indent=2))
        return
    if args.output.exists():
        raise ValueError("output file already exists")
    checkpoint = Checkpoint(args.checkpoint)
    if args.timed_only:
        cases = [c for c in cases if c["timed"]]
    elif args.skip_layer_sweep:
        cases = [c for c in cases if not c["layer_sweep"]]
    report["selected_cases"] = len(cases)
    report.update(status="incomplete", checkpoint_index_sha256=checkpoint.index_hash, results=[],
                  warmup_pairs=args.warmup, measured_pairs=args.repeat,
                  parity_only=args.parity_only, skipped_layer_sweep=args.skip_layer_sweep, ordinal=args.device,
                  timing="CUDA events captured in the same graph, warm repeated weight",
                  w15_release_sha256=baked["w15_release_elf_sha256"])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".partial.json")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    try:
        with Driver(args.device) as dev:
            report["device"] = dev.identity()
            functions = {}
            for image, names in baked["modules"].items():
                module = dev.module(bundle / image)
                for symbol in names:
                    functions[symbol] = dev.function(module, symbol)
            report["resource"] = {name: dev.resources(fn, baked["threads"][name])
                                  for name, fn in functions.items()}
            for name in baked["modules"]["projection.cubin"]:
                runtime = report["resource"][name]
                for field in ("registers_per_thread", "static_shared_bytes", "local_bytes_per_thread"):
                    if runtime[field] != baked["candidate_resources"][name][field]:
                        raise ValueError(f"driver and offline {field} differ for {name}")
                if runtime["binary_version"] != 80:
                    raise ValueError(f"{name} loaded a non-SM80 image")
            @lru_cache(maxsize=1)
            def tensors(key):
                return read_weight(checkpoint, key, fixtures["weights"][key])

            for case in cases:
                data = tensors(case["weight"])
                result = run_case(dev, functions, bundle, case, data, args.warmup, args.repeat,
                                  args.parity_only)
                report["results"].append(result)
                print(f"{case['label']} passed", flush=True)
                save()
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--parity-only", action="store_true")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--skip-layer-sweep", action="store_true")
    select.add_argument("--timed-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    main(parser.parse_args())
