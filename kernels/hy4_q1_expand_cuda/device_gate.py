"""Alternate the scalar and tiled SM80 entries over the same resident operands."""

import ctypes as C
import math
import statistics

import numpy as np

from kernels.hy4_mla_cuda.pack import FIDELITY_ABI
from kernels.hy4_prefill_cuda.fixture import digest, physical
from kernels.hy4_prefill_cuda.w9 import event_pair
from tools.test_hy4_mla_device import Device
from .cases import (CANARY, GUARD_WORDS, POISON, SCALAR, SYMBOL, adversarial, adversarial_checks,
                    load_cases, padded, word_check)
from .host import all_passed, canaries, inputs_for_digest

DIRECT_ABI = ("hy4_direct_q1_scores", "hy4_direct_q1_attention")


class Guarded:
    def __init__(self, dev, data, *, tail=None):
        self.dev = dev
        if isinstance(data, np.ndarray):
            self.shape = data.shape
            raw = data.reshape(-1)
        else:
            self.shape = data
            raw = np.full(int(np.prod(data)), CANARY, "u2")
        self.size = raw.size
        self.want = padded(np.concatenate((raw, tail.reshape(-1))) if tail is not None else raw)
        self.base = dev.write(self.want, "u2")
        self.ptr = self.base + 2*GUARD_WORDS

    def read(self):
        got = self.dev.read(self.base, self.want.shape, "u2")
        stop = GUARD_WORDS + self.size
        bounds = {"guard": canaries(got), "tail": word_check(got[stop:], self.want[stop:])}
        return got[GUARD_WORDS:stop].reshape(self.shape), bounds

    def untouched(self):
        return word_check(self.dev.read(self.base, self.want.shape, "u2"), self.want)

    def reset(self):
        self.dev.driver.check(self.dev.lib.cuMemcpyHtoD_v2(self.base, self.want.ctypes.data, self.want.nbytes))


def prepare(dev, name, grid, *args):
    return dev.driver.prepare_launch(dev.functions[name], grid, (128, 1, 1), 0, args, None)


def projectors(dev, v, h, n, x, w, out):
    return {
        "scalar": prepare(dev, SCALAR, (v, h, 1), x, w, out, n),
        "candidate": prepare(dev, SYMBOL, ((v+15)//16, h, 7), x, w, out, v, n),
    }


def selected_groups(dev, case, pages, extent):
    n, past = case.context, case.past
    a = case.data
    groups = extent//4
    scores, checks = 0, {}
    if extent > 2048:
        pooled = np.concatenate((a["pooled"], a.get("future_pool", np.empty((0, 128), "u2"))))
        old, stride = physical(pooled, past//4, 16, pages)
        scores = dev.empty((1, groups), "f4", fill=0xFF)
        iq, head, bank = (dev.write(x, "u2") for x in (a["iq"], a["head"], old))
        fresh = dev.write(pooled[past//4:], "u2") if groups > past//4 else 0
        page_ptr = dev.write(pages, "i4")
        prepare(dev, DIRECT_ABI[0], ((groups+3)//4, 1, 1),
                iq, head, bank, page_ptr, fresh, scores, past, n-1, groups, stride)()
        target = np.full((1, groups), -np.inf, "f4")
        target[:, :n//4] = a["scores"]
        got = dev.read(scores, target.shape, "f4")
        checks["scores_raw"] = word_check(got, target)
    selected = dev.empty((1, 512+32), "i4", fill=0xA5)
    prepare(dev, "hy4_index_select", (1, 1, 1), scores, selected, n-1, groups, 512)()
    raw = dev.read(selected, (1, 512+32), "i4")
    checks["selected_raw"] = word_check(raw[:, :512], a["selected"])
    checks["selected_tail"] = word_check(raw[:, 512:], np.full((1, 32), -1515870811, "i4"))
    return selected, checks


def compare_outputs(checks, a, e, y=None):
    checks["expanded_words"] = word_check(e, a["expansion"])
    if y is not None:
        checks["strict_q1_words"] = word_check(y, a["expected"])
    return checks


def run_case(dev, events, case, *, timing, warmup, repeat):
    a, v, h, n = case.data, case.visible, case.heads, case.context
    old, stride, pages, stage = case.physical()
    groups, selection = selected_groups(dev, case, pages, case.past+len(stage)) if pages is not None else (0, {})
    page_ptr = dev.write(pages, "i4") if pages is not None and len(pages) else 0
    history, staged, weights, query, gate = (Guarded(dev, x) for x in (old, stage, case.weights, a["q"], a["gate"]))
    sinks = dev.write(a["sinks"], "f4")
    tail = (16-v % 16) % 16 + 16
    projection_input = Guarded(dev, a["kv"][case.slots], tail=np.full((tail, 576), POISON, "u2"))
    gathered = Guarded(dev, (v, 576), tail=np.full((tail, 576), POISON, "u2"))
    expanded = Guarded(dev, (v, h, 448), tail=np.full((tail, h, 448), CANARY, "u2"))
    gather = prepare(dev, "hy4_mla_gather", (v, 1, 1), history.ptr, page_ptr, staged.ptr, groups,
                     gathered.ptr, case.past, case.offset, 512 if pages is None else 0, stride)
    consume = prepare(dev, DIRECT_ABI[1], (h, 1, 1), query.ptr, gathered.ptr, expanded.ptr, groups, sinks,
                      gate.ptr, query.ptr, v, n)
    projection = projectors(dev, v, h, n, projection_input.ptr, weights.ptr, expanded.ptr)
    after_gather = projectors(dev, v, h, n, gathered.ptr, weights.ptr, expanded.ptr)

    checks, outputs = {"selection": selection, "query_input": query.untouched()}, {}
    want_x = a["kv"][case.slots]
    for key, project in projection.items():
        expanded.reset()
        project()
        e, bounds = expanded.read()
        p = compare_outputs(bounds, a, e)
        query.reset()
        gathered.reset()
        expanded.reset()
        gather()
        after_gather[key]()
        consume()
        x, x_bounds = gathered.read()
        e2, e_bounds = expanded.read()
        y, y_bounds = query.read()
        checks[key] = {"project_only": p, "gather": dict(x_bounds, raw=word_check(x, want_x)),
                       "pipeline": dict(compare_outputs(e_bounds, a, e2, y), query_output_guard=y_bounds),
                       "project_vs_pipeline": word_check(e, e2)}
        outputs[key] = dict(gathered=x, expansion=e2, result=y)
    checks["a_vs_b"] = {k: word_check(outputs["candidate"][k], value) for k, value in outputs["scalar"].items()}
    checks["unchanged_inputs"] = {name: x.untouched() for name, x in
                                 (("pre_gathered", projection_input), ("old", history), ("staged", staged),
                                  ("weight", weights), ("gate", gate))}
    checks["unchanged_inputs"]["sinks"] = word_check(dev.read(sinks, a["sinks"].shape, "f4"), a["sinks"])
    if pages is not None and len(pages):
        checks["unchanged_inputs"]["page_ids"] = word_check(dev.read(page_ptr, pages.shape, "i4"), pages)
    if groups:
        checks["unchanged_inputs"]["selection_ids"] = word_check(dev.read(groups, a["selected"].shape, "i4"), a["selected"])
    report = dict(context=n, visible=v, heads=h, offset_in_ticket=case.offset,
                  inputs_sha256=digest(inputs_for_digest(case)), checks=checks,
                  result_sha256={k: digest(out) for k, out in outputs.items()})
    if timing and all_passed(checks):
        pipeline = {key: (gather, fn, consume) for key, fn in after_gather.items()}
        report["events"] = {
            "expansion": measure(dev, events, {k: (fn,) for k, fn in projection.items()}, warmup, repeat),
            "gather_expand_strict_q1": measure(dev, events, pipeline, warmup, repeat, restore=query.reset),
        }
        e, bounds = expanded.read()
        y, y_bounds = query.read()
        checks["post_timing"] = dict(compare_outputs(bounds, a, e, y), query_output_guard=y_bounds)
    report["passed"] = all_passed(checks)
    return report


def measure(dev, events, variants, warmup, repeat, restore=None):
    pairs = []
    begin, end = events
    for i in range(warmup+repeat):
        order = ("scalar", "candidate") if i % 2 == 0 else ("candidate", "scalar")
        sample = {}
        for kind in order:
            if restore:
                restore()
            dev.driver.check(dev.lib.cuEventRecord(begin, None))
            for submit in variants[kind]:
                submit()
            dev.driver.check(dev.lib.cuEventRecord(end, None))
            dev.driver.check(dev.lib.cuEventSynchronize(end))
            ms = C.c_float()
            dev.driver.check(dev.lib.cuEventElapsedTime(C.byref(ms), begin, end))
            if not math.isfinite(ms.value) or ms.value <= 0:
                raise ValueError("invalid CUDA event interval")
            sample[kind] = ms.value
        if i >= warmup:
            pairs.append(dict(order=order, ms=sample))
    result = {}
    for kind in variants:
        ms = [s["ms"][kind] for s in pairs]
        result[kind] = dict(median_ms=statistics.median(ms), min_ms=min(ms), max_ms=max(ms))
    return dict(pairs=pairs, **result)


def run_adversarial(dev, n, h):
    x, w, probes = adversarial(n, h)
    guarded_x = Guarded(dev, x, tail=np.full((31, 576), POISON, "u2"))
    guarded_w = Guarded(dev, w)
    y = Guarded(dev, (n, h, 448), tail=np.full((31, h, 448), CANARY, "u2"))
    runs, arrays = {}, {}
    for kind, launch in projectors(dev, n, h, n, guarded_x.ptr, guarded_w.ptr, y.ptr).items():
        y.reset()
        launch()
        arrays[kind], bounds = y.read()
        runs[kind] = dict(bounds, **adversarial_checks(arrays[kind], probes))
    return dict(variants=runs, bit_exact=word_check(arrays["candidate"], arrays["scalar"]),
                gathered_input=guarded_x.untouched(), weight_input=guarded_w.untouched())


def execute(bundle, archive, devices, timing, warmup, repeat, names):
    packs = bundle/"packs"
    extra = [(packs/"mla_fidelity", FIDELITY_ABI), (packs/"direct_q1", DIRECT_ABI),
             (packs/"candidate", (SYMBOL,))]
    report = {}
    for ordinal in devices:
        with Device(ordinal, packs/"mla", extra) as dev, event_pair(dev) as events:
            _, fn = dev.functions[SYMBOL]
            resources = dict(static_shared=dev.driver.func_attribute(fn, 1),
                             local=dev.driver.local_size_bytes(fn), registers=dev.driver.num_registers(fn),
                             binary_version=dev.driver.func_attribute(fn, 6))
            if resources != dict(static_shared=24832, local=0, registers=61, binary_version=80):
                raise ValueError(f"unexpected candidate CUDA resources: {resources}")
            rows = dict(resources=resources, cases={}, adversarial={})
            for case in load_cases(archive, names):
                with dev.scope():
                    record = run_case(dev, events, case, timing=timing, warmup=warmup, repeat=repeat)
                    rows["cases"][case.name] = record
                    print(f"SM80 ordinal {ordinal} {case.name} raw parity {record['passed']}", flush=True)
            for n, h in ((1, 32), (17, 64), (33, 32)):
                with dev.scope():
                    rows["adversarial"][f"{n}x{h}"] = run_adversarial(dev, n, h)
            rows["passed"] = all_passed(rows["cases"]) and all_passed(rows["adversarial"])
            report[str(ordinal)] = rows
    return report
