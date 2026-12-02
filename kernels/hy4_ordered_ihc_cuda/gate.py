"""Dry by default. Replay the frozen ordered iHC component or run the SM80 device gate."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
Int, Ptr = ct.c_int, ct.c_uint64
WIDTH, HIDDEN, SCRATCH = 12288, 3072, 9
HOT_ROWS = frozenset((1, 2, 3, 7, 8, 9))
HOT_NORM = frozenset((512, 1024, 3072))
BLOCK = {"mix": 32, "norm": 32, "terms": 128, "finish": 256, "parallel_norm": 128}
NAMES = {"mix": "hy4_ordered_hc", "norm": "hy4_ordered_norm",
         "terms": "hy4_ihc_terms", "finish": "hy4_ihc_finish", "parallel_norm": "hy4_ihc_norm"}
GUARD_BYTES = 32
PATTERN = 0xA5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n")


def preflight(bundle, manifest_sha):
    data = (bundle / "manifest.json").read_bytes()
    actual = digest(data)
    if actual != manifest_sha:
        raise ValueError(f"manifest SHA-256 differs: {actual}")
    manifest = json.loads(data)
    if manifest["schema"] != "hy4-ordered-ihc-component-v1":
        raise ValueError("unsupported component manifest")
    for name, sha in manifest["files"].items():
        path = bundle / name
        if not path.resolve().is_relative_to(bundle) or file_digest(path) != sha:
            raise ValueError(f"invalid frozen artifact: {name}")
    return manifest


def load_driver(bundle, manifest):
    path = bundle / "driver.py"
    source = path.read_bytes()
    if digest(source) != manifest["files"]["driver.py"]:
        raise ValueError("CUDA driver helper differs from the frozen bundle")
    module = ModuleType("hy4_ihc_component_driver")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.Driver


def arrays(bundle, case):
    rows = case["rows"]
    expected = {"x": (rows, WIDTH), "weights": (case["gates"], WIDTH),
                "base": (case["gates"],), "scale": (case["gates"] // 4,),
                "collapsed": (rows, HIDDEN)} if case["op"] == "mix" else {
        "x": (rows, case["width"]), "weights": (case["width"],), "output": (rows, case["width"])}
    if case.get("gates") == 8:
        expected["post"] = (rows, 4)
    if set(expected) != set(case["data"]):
        raise ValueError(f"unexpected tensors for {case['name']}")
    result = {}
    for name, shape in expected.items():
        fp32 = name in ("base", "scale", "post") or (name == "weights" and case["op"] == "mix")
        dtype = "<f4" if fp32 else "<u2"
        result[name] = np.fromfile(bundle / case["data"][name], dtype=dtype).reshape(shape)
    return result


def route(case):
    if case["op"] == "mix":
        if case["rows"] not in HOT_ROWS or case["gates"] not in (4, 8):
            return "baseline"
        return "terms+finish"
    if case["rows"] in HOT_ROWS and case["width"] in HOT_NORM:
        return "parallel_norm"
    return "baseline"


def exact(label, have, want):
    if have.dtype != want.dtype or have.shape != want.shape:
        raise ValueError(f"{label}: shape or dtype differs")
    dtype = f"<u{have.itemsize}"
    lhs, rhs = have.view(dtype).reshape(-1), want.view(dtype).reshape(-1)
    mismatch = np.flatnonzero(lhs != rhs)
    if mismatch.size:
        first = int(mismatch[0])
        raise ValueError(f"{label}: {mismatch.size}/{lhs.size} differ, "
                         f"first word {first}: {lhs[first]:#x} != {rhs[first]:#x}")
    negative_zero = 1 << (8 * have.itemsize - 1)
    return {"words": lhs.size, "different": 0, "sha256": digest(have.tobytes()),
            "negative_zero": int(np.count_nonzero(lhs == negative_zero)),
            "positive_zero": int(np.count_nonzero(lhs == 0))}


def inputs(case):
    return ("x", "weights", "base", "scale") if case["op"] == "mix" else ("x", "weights")


def outputs(case):
    if case["op"] == "norm":
        return ("output",)
    return ("post", "collapsed") if case["gates"] == 8 else ("collapsed",)


class HostOracle:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        ptr = np.ctypeslib.ndpointer(flags="C_CONTIGUOUS")
        self.lib.ihc_mix.argtypes = [ptr] * 6 + [Int] * 3
        self.lib.ihc_norm.argtypes = [ptr] * 3 + [Int] * 3
        self.lib.ihc_mix.restype = self.lib.ihc_norm.restype = None

    def run(self, case, raw, staged=False):
        result = {name: np.empty_like(raw[name]) for name in outputs(case)}
        rows = case["rows"]
        if case["op"] == "mix":
            post = result.get("post", np.empty(0, dtype="<f4"))
            self.lib.ihc_mix(*(raw[key] for key in inputs(case)), post, result["collapsed"],
                             rows, case["gates"], staged)
        else:
            out = result["output"]
            if case.get("in_place"):
                out[:] = raw["x"]
            self.lib.ihc_norm(out if case.get("in_place") else raw["x"], raw["weights"],
                              out, rows, case["width"], staged)
        return result


def cpu(bundle, manifest):
    baseline = (bundle / "w17.elf").read_bytes()
    ptx = (bundle / "w17.ptx").read_bytes()
    offset = manifest["baseline"]["elf_offset"]
    if not baseline.startswith(b"\x7fELF") or baseline.count(ptx) != 1 or (
            baseline[offset:offset + len(ptx)] != ptx):
        raise ValueError("W17 ELF at the pinned offset differs from its extracted PTX")
    for label in ("w15", "w20"):
        elf = (bundle / f"{label}.elf").read_bytes()
        other_offset = manifest["baseline"]["other_elf_offsets"][label]
        if elf.count(ptx) != 1 or elf[other_offset:other_offset + len(ptx)] != ptx:
            raise ValueError(f"{label} ELF does not contain the original iHC payload")
    if (bundle / "build/source-rebuild.ptx").read_bytes() != ptx + b"\n":
        raise ValueError("source-rebuild PTX differs")
    original_cubin = (bundle / "w17.cubin").read_bytes()
    if digest(original_cubin) != manifest["baseline"]["offline_cubin_sha256"] or (
            (bundle / "source-rebuild.cubin").read_bytes() != original_cubin):
        raise ValueError("the two original offline cubins differ")
    for filename in ("w17.cubin", "candidate.cubin", "w11-control.cubin"):
        if not (bundle / filename).read_bytes().startswith(b"\x7fELF"):
            raise ValueError(f"expected an ELF cubin for {filename}")
    oracle = HostOracle(bundle / "oracle.so")
    results = {}
    for case in manifest["cases"]:
        raw = arrays(bundle, case)
        modes = {"source_order": oracle.run(case, raw)}
        if route(case) != "baseline":
            modes["staged_order"] = oracle.run(case, raw, staged=True)
        results[case["name"]] = {
            mode: {name: exact(f"{case['name']} {mode} {name}", actual, raw[name])
                   for name, actual in values.items()}
            for mode, values in modes.items()}
        results[case["name"]]["input_sha256"] = {
            name: digest(raw[name].tobytes()) for name in inputs(case)}
    for name, pin in manifest["checkpoint_tensors"].items():
        if manifest["files"][pin["data"]] != pin["sha256"]:
            raise ValueError(f"checkpoint tensor mismatch: {name}")
    return results


def guarded_card(manifest, ordinal):
    device = manifest["cards"][ordinal]
    fields = "index,uuid,pci.bus_id,power.limit,pstate,clocks.sm,clocks.mem,temperature.gpu"
    command = ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    values = subprocess.check_output(command, text=True).splitlines()
    for line in values:
        row = dict(zip(fields.split(","), (v.strip() for v in line.split(",")), strict=True))
        if int(row["index"]) != ordinal:
            continue
        if row["uuid"] != device["uuid"] or row["pci.bus_id"].lower() != device["pci"].lower() or (
                abs(float(row["power.limit"]) - 175.0) > 0.01):
            raise ValueError(f"unexpected GPU identity or power limit: {row}")
        return row
    raise ValueError(f"missing GPU ordinal {ordinal}")


def check_resources(driver, functions):
    report = {}
    for label, entries in functions.items():
        report[label] = {}
        for key, handle in entries.items():
            item = driver.resources(handle, BLOCK[key])
            if item["local_bytes_per_thread"] != 0 or item["binary_version"] != 80:
                raise ValueError(f"{label}/{key}: invalid CUDA resource attributes {item}")
            report[label][key] = item
    return report


def measure_pairs(name, graph, prepare, check, warmup, pairs, result):
    order = []
    result["event_samples"] = order
    for i in range(warmup + pairs):
        sides = ("w17_jit", "candidate") if i % 2 == 0 else ("candidate", "w17_jit")
        observed = {}
        verified = {}
        order.append({"warmup": i < warmup, "order": sides, "milliseconds": observed,
                      "verified": verified})
        for side in sides:
            prepare()
            elapsed = graph[side]()
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"{name}: invalid event interval {elapsed}")
            observed[side] = elapsed
            verified[side] = False
            check(side)
            verified[side] = True
    measured = [item["milliseconds"] for item in order if not item["warmup"]]
    ratios = [sample["candidate"] / sample["w17_jit"] for sample in measured]
    result["paired_candidate_over_baseline"] = {
        "median": median(ratios), "min": min(ratios), "max": max(ratios)}
    result["event_summary_ms"] = {}
    for side in graph:
        values = [sample[side] for sample in measured]
        result["event_summary_ms"][side] = {"median": median(values), "min": min(values),
                                            "max": max(values)}


def device_case(drv, functions, case, raw, events, warmup, pairs, *, result=None):
    operation = case["op"]
    rows = case["rows"]
    schedule = route(case)
    if result is None:
        result = {}
    with ExitStack() as stack:
        in_place = case.get("in_place", False)
        src = {key: drv.allocate(stack, raw[key].nbytes, raw[key])
               for key in inputs(case) if not (key == "x" and in_place)}
        if in_place:
            input_alloc = drv.allocate(stack, raw["x"].nbytes + 2 * GUARD_BYTES)
            src["x"] = input_alloc + GUARD_BYTES
        out = {key: drv.allocate(stack, raw[key].nbytes + 2 * GUARD_BYTES)
               for key in outputs(case)}
        scratch_bytes = rows * SCRATCH * 4 if schedule == "terms+finish" else 0
        scratch = drv.allocate(stack, scratch_bytes + 2 * GUARD_BYTES) if scratch_bytes else 0

        def launch(kind, entry, grid, *args):
            drv.launch(functions[kind][entry], grid, BLOCK[entry], [
                value if isinstance(value, Int) else Ptr(value) for value in args])

        def work(kind):
            x, w = src["x"], src["weights"]
            if operation == "norm":
                dest = x if in_place else out["output"] + GUARD_BYTES
                entry = "parallel_norm" if kind == "candidate" else "norm"
                launch(kind, entry, (rows, 1, 1), x, w, dest, Int(case["width"]))
                return
            base, scale = src["base"], src["scale"]
            post = out["post"] + GUARD_BYTES if "post" in out else 0
            collapsed = out["collapsed"] + GUARD_BYTES
            gates = case["gates"]
            if kind == "candidate":
                launch(kind, "terms", (rows, gates + 1, 1), x, w, scratch + GUARD_BYTES, Int(gates))
                launch(kind, "finish", (rows, HIDDEN // BLOCK["finish"], 1),
                       x, base, scale, scratch + GUARD_BYTES, post, collapsed, Int(gates))
            else:
                launch(kind, "mix", (rows, 1, 1), x, w, base, scale, post, collapsed, Int(gates))

        def prepare():
            for key, ptr in out.items():
                drv.fill(ptr, raw[key].nbytes + 2 * GUARD_BYTES, PATTERN)
            if scratch:
                drv.fill(scratch, scratch_bytes + 2 * GUARD_BYTES, PATTERN)
            if in_place:
                drv.fill(input_alloc, raw["x"].nbytes + 2 * GUARD_BYTES, PATTERN)
                drv.sync()
                drv.call("cuMemcpyHtoD_v2", [Ptr, ct.c_void_p, ct.c_size_t],
                         src["x"], raw["x"].ctypes.data, raw["x"].nbytes)
                exact("in-place norm input", read_guarded(input_alloc, raw["x"]), raw["x"])

        def read_guarded(ptr, arr):
            buf = drv.read(ptr, arr.nbytes + 2 * GUARD_BYTES, "u1")
            if bytes(buf[:GUARD_BYTES]) != bytes([PATTERN]) * GUARD_BYTES or (
                    bytes(buf[-GUARD_BYTES:]) != bytes([PATTERN]) * GUARD_BYTES):
                raise ValueError(f"{case['name']}: output guard changed")
            return buf[GUARD_BYTES:-GUARD_BYTES].view(arr.dtype).reshape(arr.shape)

        def check(kind):
            result = {}
            for key in inputs(case):
                if key == "x" and in_place:
                    continue
                arr = raw[key]
                actual = drv.read(src[key], arr.size, arr.dtype).reshape(arr.shape)
                result[key] = exact(f"{case['name']} {kind} input {key}", actual, arr)
            for key, ptr in out.items():
                arr = raw[key]
                if in_place:
                    exact("unused out allocation", read_guarded(ptr, arr),
                          np.full_like(arr, 0xA5A5))
                    actual = read_guarded(input_alloc, arr)
                else:
                    actual = read_guarded(ptr, arr)
                if kind == "w11":
                    if key == "post":
                        arr = arr.copy()
                        arr.view("<u4")[0, 3] = 0x3DD7F0D4
                result[key] = exact(f"{case['name']} {kind} {key}", actual, arr)
            if scratch:
                arr = np.empty((rows, SCRATCH), dtype="<u4")
                words = read_guarded(scratch, arr)
                if kind == "candidate":
                    used = list(range(case["gates"])) + [8]
                    if np.any(words[:, used] == 0xA5A5A5A5):
                        raise ValueError(f"{case['name']}: unwritten candidate scratch")
                    unused = list(range(case["gates"], 8))
                    if np.any(words[:, unused] != 0xA5A5A5A5):
                        raise ValueError(f"{case['name']}: unused scratch slot written")
                elif np.any(words != 0xA5A5A5A5):
                    raise ValueError(f"{case['name']}: baseline wrote candidate scratch")
            return result

        sides = ["w17_jit", "w17_aot"]
        if schedule != "baseline":
            sides.append("candidate")
        if case.get("w11_control"):
            sides.append("w11")
        parity = {}
        result.update(route=schedule, rows=rows, parity=parity, global_scratch_bytes=scratch_bytes,
                      launch_count={"baseline": 1, "candidate": 2 if scratch_bytes else 1},
                      parameter_bytes={"baseline": 52 if operation == "mix" else 28,
                                       "candidate": 80 if scratch_bytes else
                                       (52 if operation == "mix" else 28)})
        for side in sides:
            prepare()
            work(side)
            drv.sync()
            parity[side] = check(side)

        if not events or not case["timed"]:
            return result
        graph = {side: drv.timed_graph(stack, lambda name=side: work(name))
                 for side in ("w17_jit", "candidate")}
        measure_pairs(case["name"], graph, prepare, check, warmup, pairs, result)
        return result


def execute(bundle, manifest, args, report):
    driver = load_driver(bundle, manifest)
    report["telemetry_before"] = guarded_card(manifest, args.device)
    with driver(args.device) as drv:
        report["device"] = drv.identity()
        uuid = manifest["cards"][args.device]["uuid"].removeprefix("GPU-").replace("-", "")
        if report["device"]["uuid"] != uuid or report["device"]["sms"] != 74:
            raise ValueError("CUDA device identity or SM count differs")
        modules = {"w17_jit": ("w17.ptx", ("mix", "norm")),
                   "w17_aot": ("w17.cubin", ("mix", "norm")),
                   "w11": ("w11-control.cubin", ("mix",)),
                   "candidate": ("candidate.cubin", ("terms", "finish", "parallel_norm"))}
        functions = {}
        for side, (file, entries) in modules.items():
            module = drv.module(bundle / file)
            functions[side] = {key: drv.function(module, NAMES[key]) for key in entries}
        report["device_resources"] = check_resources(drv, functions)
        report["device_cases"] = {}
        for case in manifest["cases"]:
            result = {}
            report["device_cases"][case["name"]] = result
            device_case(drv, functions, case, arrays(bundle, case), args.events, args.warmup,
                        args.pairs, result=result)
    report["telemetry_after"] = guarded_card(manifest, args.device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=HERE)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--device", type=int, choices=(0, 1))
    p.add_argument("--events", action="store_true")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--pairs", type=int, default=12)
    args = p.parse_args()
    if args.execute != (args.device is not None) or (args.events and not args.execute):
        p.error("device work requires both --execute and --device")
    if args.warmup < 2 or args.pairs < 6 or args.pairs % 2:
        p.error("require at least two warmups and an even number of at least six measured pairs")
    bundle = args.bundle.resolve()
    report = {"status": "failed", "manifest_sha256": args.manifest_sha256,
              "mode": "events" if args.events else "device-parity" if args.execute else "cpu-preflight"}
    try:
        manifest = preflight(bundle, args.manifest_sha256)
        report["baseline"] = manifest["baseline"]
        report["cpu_cases"] = cpu(bundle, manifest)
        if args.execute:
            execute(bundle, manifest, args, report)
        report["status"] = "passed"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        save(args.output, report)


if __name__ == "__main__":
    main()
