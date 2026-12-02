"""Run full routed parity and paired CUDA events with the released W9 control."""
import ctypes as C
import json
import math
import statistics
from time import perf_counter_ns

import numpy as np

from cases import CANARY, E, GOLD, GUARD, PACK32_SYMBOL, RESIDUAL_NAMES, SYMBOL, TOP, W, exact, load_layer
from kernels.hy4_prefill_cuda.w9 import event_pair
from tools.test_hy4_mla_device import Device


def launch(dev, name, x, y, *args):
    entry = dev.functions[name]
    spec, _ = entry
    return dev.driver.prepare_launch(entry, (x, y, 1), (32 * spec["num_warps"], 1, 1),
                                     spec["shared_memory_bytes"], args, None)


class Guarded:
    def __init__(self, dev, shape, dtype):
        self.dev, self.shape, self.dtype = dev, shape, np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
        self.base = dev.empty((self.nbytes + 2 * GUARD,), "u1", fill=CANARY)
        self.ptr = self.base + GUARD

    def write(self, a, offset=0):
        a = np.ascontiguousarray(a, self.dtype)
        if offset < 0 or offset + a.nbytes > self.nbytes:
            raise ValueError("guarded upload outside active data")
        self.dev.driver.check(self.dev.lib.cuMemcpyHtoD_v2(self.ptr + offset, a.ctypes.data, a.nbytes))

    def guards(self, name):
        fence = np.full(GUARD, CANARY, "u1")
        exact(self.dev.read(self.base, fence.shape, "u1"), fence, name + " device prefix")
        exact(self.dev.read(self.ptr + self.nbytes, fence.shape, "u1"), fence, name + " device suffix")

    def poison(self):
        self.dev.driver.check(self.dev.lib.cuMemsetD8_v2(self.ptr, CANARY, self.nbytes))

    def read(self, name):
        self.guards(name)
        return self.dev.read(self.ptr, self.shape, self.dtype)


def device_planes(dev, root, layer):
    ids, planes = load_layer(root, layer)
    sms = dev.driver.device_attribute(dev.device, 16)
    resident = {}
    with np.load(root / f"layer-{layer}" / "repack-witness.npz", allow_pickle=False) as a:
        for proj, data in planes.items():
            args = []
            for label, plane in zip(("codes", "scales", "gains"), data, strict=True):
                buf = Guarded(dev, (E, *plane.shape[1:]), plane.dtype)
                for slot, expert in enumerate(ids):
                    buf.write(plane[slot], int(expert) * plane[slot].nbytes)
                buf.guards(proj + " " + label)
                args.append(buf)
            resident[proj] = args
            with dev.scope():
                for slot in (0, len(ids) - 1):
                    code = a[f"{proj}-{slot}-codes"]
                    scale = a[f"{proj}-{slot}-scales"]
                    raw_w = dev.write(code, "u1")
                    raw_s = dev.write(scale, "u1")
                    code_words, scale_bytes = data[0].shape[1], data[1].shape[1]
                    repacked_w = Guarded(dev, (code_words,), "u4")
                    repacked_s = Guarded(dev, (scale_bytes,), "u1")
                    launch(dev, "marlin_repack_nvfp4", sms, 1, raw_w, repacked_w.ptr,
                           W, W, code_words, code_words)()
                    launch(dev, "hy4_repack_scales", (scale_bytes + 255) // 256, 1,
                           raw_s, repacked_s.ptr, W, W // 16)()
                    exact(repacked_w.read(proj + " repacked codes"), data[0][slot], proj + " W9 codes")
                    exact(repacked_s.read(proj + " repacked scales"), data[1][slot], proj + " W9 scales")
    return resident


def measure(dev, events, jobs, warmup, repeat, outputs, *, host_time=False):
    begin, end = events
    order = tuple(jobs)
    warmups, pairs = [], []
    prepared = [(stage, buffer, expected, np.bitwise_not(expected))
                for stage, buffer, expected in outputs]
    for i in range(warmup + repeat):
        turn = order if (i + dev.ordinal) % 2 == 0 else order[::-1]
        pair = dict(order=turn, ms={}, readbacks={})
        if host_time:
            pair["host_ns"] = {}
        (warmups if i < warmup else pairs).append(pair)
        for name in turn:
            stage = "initialize output"
            try:
                for _, buffer, _, poison in prepared:
                    buffer.write(poison)
                if host_time:
                    start_ns = perf_counter_ns()
                stage = "record start"
                dev.driver.check(dev.lib.cuEventRecord(begin, None))
                stage = "submit kernels"
                for run in jobs[name]:
                    run()
                stage = "record end"
                dev.driver.check(dev.lib.cuEventRecord(end, None))
                if host_time:
                    host = pair["host_ns"][name] = dict(enqueue=perf_counter_ns() - start_ns)
                stage = "synchronize"
                dev.driver.check(dev.lib.cuEventSynchronize(end))
                if host_time:
                    host["synchronized"] = perf_counter_ns() - start_ns
                stage = "elapsed time"
                elapsed = C.c_float()
                dev.driver.check(dev.lib.cuEventElapsedTime(C.byref(elapsed), begin, end))
                if elapsed.value <= 0 or not math.isfinite(elapsed.value):
                    raise ValueError("invalid CUDA event interval")
                pair["ms"][name] = elapsed.value
                checks = pair["readbacks"][name] = {}
                for stage, buffer, expected, _ in prepared:
                    checks[stage] = word_diff(buffer.read(stage), expected)
                    if checks[stage]["different"]:
                        return dict(passed=False, warmups=warmups, samples=pairs)
            except (AssertionError, ValueError, OSError, RuntimeError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                pair["error"] = dict(arm=name, operation=stage, message=message)
                if stage in {key for key, *_ in prepared}:
                    pair["readbacks"][name][stage] = {"error": message}
                return dict(passed=False, warmups=warmups, samples=pairs)
    summary = {}
    for name in order:
        scores = [p["ms"][name] for p in pairs]
        summary[name] = dict(median_ms=statistics.median(scores), min_ms=min(scores), max_ms=max(scores))
    return dict(passed=True, warmups=warmups, samples=pairs, **summary)


def word_diff(actual, expected):
    different = np.flatnonzero(actual != expected)
    first = int(different[0]) if different.size else None
    return dict(words=actual.size, different=different.size, first=first)


def residual_jobs(dev, weights, a, reduced):
    if a["ids"].shape != (1, TOP):
        raise ValueError("expected one row for the residual comparison")
    shared, post, skip = (dev.write(a[key], a[key].dtype) for key in
                          ("shared_act", "ffn_post", "ffn_residual"))
    block = Guarded(dev, a["joined"].shape, "u2")
    streams = Guarded(dev, a["layer_streams"].shape, "u2")
    routed_post, shared_down, gain = weights
    return (
        ("joined", launch(dev, "hy4_fidelity_output", 2 * W // 32, 1, reduced, shared,
                          routed_post, shared_down, block.ptr, 1), block),
        ("output", launch(dev, "hy4_ordered_norm", 1, 1, block.ptr, gain, block.ptr, 2 * W), block),
        ("layer_streams", launch(dev, "hy4_ihc_post", 1, 4, post, block.ptr, skip, streams.ptr), streams),
    )


def run_case(dev, events, spec, planes, a, warmup, repeat, residual_weights=None, *, pack32=False):
    active = {}
    inputs = ["pre", "ids", "weights"]
    prefix = "prefix_ids" in a
    if prefix:
        inputs.append("prefix_ids")
    for name in inputs + ["gate", "up", "act", "down", "reduce"]:
        # Physical gate and up are overwritten in place by activation and down.
        if name in ("act", "down"):
            continue
        active[name] = Guarded(dev, a[name].shape, a[name].dtype)
        if name in inputs:
            active[name].write(a[name])
    counts = Guarded(dev, (E,), "i4")
    rows, pairs = a["ids"].shape[0], a["ids"].size
    ptr = {name: x.ptr for name, x in active.items()}
    count_jobs = []
    count_ids = a["ids"].ravel()
    if prefix:
        count_jobs.append(launch(dev, "hy4_fidelity_counts", 1, 1, ptr["prefix_ids"], counts.ptr,
                                 a["prefix_ids"].size, 0))
        count_ids = np.concatenate((a["prefix_ids"].ravel(), count_ids))
    count_jobs.append(launch(dev, "hy4_fidelity_counts", 1, 1, ptr["ids"], counts.ptr, pairs, int(prefix)))
    expected_counts = np.minimum(np.bincount(count_ids, minlength=E), 2).astype("i4")
    if pack32 and (prefix or rows != 1 or pairs != TOP or not np.all(expected_counts[count_ids] == 1)):
        raise ValueError("pack32 requires one row with no prior expert hits")
    jobs = {}
    fixed_act = Guarded(dev, a["act"].shape, a["act"].dtype) if repeat else None
    if fixed_act is not None:
        fixed_act.write(a["act"])
    activation = launch(dev, "hy4_swiglu", (pairs * W + 255) // 256, 1, ptr["gate"], ptr["up"],
                        ptr["gate"], pairs * W, 1)
    reduce = launch(dev, "hy4_reduce", (rows * W + 255) // 256, 1,
                    ptr["up"], ptr["weights"], ptr["reduce"], rows)
    if pack32 and repeat:
        fixed_down = Guarded(dev, a["down"].shape, a["down"].dtype)
        fixed_down.write(a["down"])
        fixed_reduce = launch(dev, "hy4_reduce", (rows * W + 255) // 256, 1,
                              fixed_down.ptr, ptr["weights"], ptr["reduce"], rows)
    finish = residual_jobs(dev, residual_weights, a, ptr["reduce"]) if spec.get("residual") else ()
    checks, control = {}, {}
    candidate = (PACK32_SYMBOL, 32) if pack32 else (SYMBOL, 64)
    for kind, symbol, tile in (("control", "hy4_fidelity_expert", 32), ("candidate", *candidate)):
        def project(name, x, dst, top):
            return launch(dev, symbol, W // tile, pairs, x, *(buf.ptr for buf in planes[name]),
                          ptr["ids"], counts.ptr, dst, top)

        gate = project("gate", ptr["pre"], ptr["gate"], TOP)
        up = project("up", ptr["pre"], ptr["up"], TOP)
        down = project("down", ptr["gate"], ptr["up"], 1)
        run = [*count_jobs, gate, up, activation, down, reduce]
        eager, against_control = {}, {}
        for name in ("gate", "up", "reduce"):
            active[name].poison()
        for count in count_jobs:
            count()
        exact(counts.read("counts"), expected_counts, spec["name"] + " count saturation")
        stages = zip(GOLD, run[-5:], (active[name] for name in ("gate", "up", "gate", "up", "reduce")), strict=True)
        for name, stage, buf in (*stages, *finish):
            if name in ("down", "joined", "layer_streams"):
                buf.poison()
            stage()
            actual = buf.read(name)
            eager[name] = word_diff(actual, a[name])
            if kind == "control":
                control[name] = actual
            else:
                against_control[name] = word_diff(actual, control[name])
        checks[kind + "_vs_eager"] = eager
        if against_control:
            checks["candidate_vs_control"] = against_control
        jobs[kind] = {"routed": run, "gate_full_grid": [gate], "up_full_grid": [up]}
        if fixed_act is not None:
            jobs[kind]["down_full_grid"] = [project("down", fixed_act.ptr, ptr["up"], 1)]
        if pack32 and repeat:
            jobs[kind]["reduce_full_grid"] = [fixed_reduce]
            jobs[kind]["routed_residual"] = [*run, *(submit for _, submit, _ in finish)]

    times = {}
    passed = all(r["different"] == 0 for scope in checks.values() for r in scope.values())
    if repeat and passed:
        # The full chain leaves the activation in gate and the down projection in up.
        # Project-only intervals have one destination and down reads a frozen activation.
        outputs = {
            "routed": [("act", active["gate"], a["act"]), ("down", active["up"], a["down"]),
                       ("reduce", active["reduce"], a["reduce"])],
            "gate_full_grid": [("gate", active["gate"], a["gate"])],
            "up_full_grid": [("up", active["up"], a["up"])],
            "down_full_grid": [("down", active["up"], a["down"])],
        }
        if pack32:
            outputs["routed"].append(("counts", counts, expected_counts))
            outputs["reduce_full_grid"] = [("reduce", active["reduce"], a["reduce"])]
            outputs["routed_residual"] = outputs["routed"] + [
                (name, buf, a[name]) for name, _, buf in finish if name != "joined"
            ]
        for scope in jobs["control"]:
            times[scope] = measure(dev, events, {k: v[scope] for k, v in jobs.items()},
                                   warmup, repeat, outputs[scope], host_time=pack32)
            if not times[scope]["passed"]:
                return dict(spec, checks=checks, events=times, passed=False)
        exact(fixed_act.read("frozen down input"), a["act"], "frozen down input unchanged")
        if pack32:
            exact(fixed_down.read("frozen reduce input"), a["down"], "frozen reduce input unchanged")
    for name in inputs:
        exact(active[name].read(name), a[name], name + " unchanged")
    for name, buffers in planes.items():
        for buf in buffers:
            buf.guards(name + " resident")
    return dict(spec, checks=checks, events=times, passed=passed)


def run_gpu(args, specs, control_names, control_manifest_sha256):
    symbol = PACK32_SYMBOL if args.singleton_pack32 else SYMBOL
    pins = {args.control: control_manifest_sha256, args.release / "candidate": args.candidate_sha256}
    if args.residual_pack:
        pins[args.residual_pack] = args.residual_sha256
    dev = Device(args.device, args.control, manifest_pins=pins)
    dev.packs = [(args.control, control_names), (args.release / "candidate", (symbol,))]
    if args.residual_pack:
        dev.packs.append((args.residual_pack, RESIDUAL_NAMES))
    with dev, event_pair(dev) as events:
        lib = dev.lib
        lib.cuDeviceGetPCIBusId.argtypes = [C.c_char_p, C.c_int, C.c_int]
        pci = C.create_string_buffer(32)
        dev.driver.check(lib.cuDeviceGetPCIBusId(pci, len(pci), dev.device))
        resources = {}
        for name in ("hy4_fidelity_expert", symbol):
            spec, fn = dev.functions[name]
            observed = dict(registers=dev.driver.num_registers(fn),
                            smem_bytes=dev.driver.func_attribute(fn, 1),
                            local_bytes=dev.driver.local_size_bytes(fn))
            want = spec["ptxas"]
            if observed != dict(registers=want["registers"], smem_bytes=want["smem_bytes"], local_bytes=0):
                raise ValueError(f"{name}: loaded SM80 resource usage differs from the release")
            resources[name] = observed
        header = dict(ordinal=args.device, device_pci=pci.value.decode(), sm=80,
                      control_fidelity_sha256=control_names["hy4_fidelity_expert"],
                      candidate_manifest_sha256=args.candidate_sha256,
                      fixtures_sha256=args.fixtures_sha256, resources=resources)
        if args.residual_pack:
            header.update(residual_manifest_sha256=args.residual_sha256,
                          l2_bytes=dev.driver.device_attribute(dev.device, 38))
        if args.singleton_pack32:
            header["timing"] = dict(
                cuda_events="same default stream, start before first kernel and end after last",
                host_enqueue="monotonic nanoseconds, before start event record through end event record",
                host_synchronized="monotonic nanoseconds, before start event record through end event sync",
                excluded="initialization, poison writes, BF16 and guard readbacks",
            )
        print(json.dumps(header), flush=True)
        failed = []
        for layer in sorted({s["layer"] for s in specs}):
            with dev.scope():
                weight = device_planes(dev, args.fixtures, layer)
                residual_weights = None
                if args.residual_pack:
                    with np.load(args.fixtures / f"layer-{layer}" / "residual.npz", allow_pickle=False) as a:
                        residual_weights = [dev.write(a[key], "u2") for key in ("routed_post", "shared_down", "gain")]
                for spec in (s for s in specs if s["layer"] == layer):
                    with dev.scope(), np.load(args.fixtures / spec["file"], allow_pickle=False) as a:
                        repeat = args.repeat if spec["rows"] in (3, 36, 45, 64) and spec["name"] in (
                            "L31-m3", "L19-m36", "L1-m45", "L1-m64") else 0
                        if spec.get("residual"):
                            exact(a["ids"], np.asarray([spec["selected_ids"]], "i4"), "selected expert IDs")
                            repeat = args.repeat
                        result = run_case(dev, events, spec, weight, a, args.warmup, repeat, residual_weights,
                                          pack32=args.singleton_pack32)
                        print(json.dumps(result), flush=True)
                    if not result["passed"]:
                        failed.append(spec["name"])
        if failed:
            raise ValueError(f"raw BF16 parity failed: {', '.join(failed)}")
