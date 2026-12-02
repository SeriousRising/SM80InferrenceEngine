"""Compare the sealed W12 chronological consumer and packed consumer on the W22 rig."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as C
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from types import SimpleNamespace

import numpy as np

from kernels.hy4_ordered_bf16_cuda.driver import Driver, Handle, Int, Ptr
from .fixture import pages_for, physical
from .reuse_project_cyclic32 import (CONSUME, POSITIONS, W12, W22_PROBE, W22_RECEIPT, Guarded,
                                    emit, require_pin, sequence, short_cases, slabs_for, upload,
                                    verify_device, w22_cases)

PACKED = "hy4_reuse_consume_packed"
ARMS = (CONSUME, PACKED)
ORDERS = (ARMS, ARMS[::-1])*3
PINS = {
    "w12.cubin": "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d",
    "w12-trace.cubin": "a13cfbe40de2c759463c1a39d026eefd5e4b6ccfb6daaf2c54ca5f8ad4e751e2",
    "w22.json": W22_RECEIPT,
    "w22/component_probe.py": W22_PROBE,
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(root, pin):
    index = root / "inventory.json"
    if pin is not None:
        require_pin(index, pin)
    files = json.loads(index.read_text())
    contents = list(root.rglob("*"))
    if any(p.is_symlink() for p in contents) or {
            p.relative_to(root).as_posix() for p in contents if p.is_file()
    } != files.keys() | {"inventory.json"}:
        raise ValueError("replay directory differs from its sealed inventory")
    for path, expected in (files | PINS).items():
        if digest(root / path) != expected:
            raise ValueError(f"unexpected bytes in {path}")
    return digest(index)


def exact(got, want, label):
    if (got.shape, got.dtype) != (want.shape, want.dtype):
        raise ValueError(f"layout mismatch at {label}: {got.shape} {got.dtype} versus {want.shape} {want.dtype}")
    word = np.dtype(f"u{want.itemsize}")
    actual = got.ravel().view(word)
    expected = want.ravel().view(word)
    if not np.array_equal(actual, expected):
        loc = np.flatnonzero(actual != expected)[:16]
        emit(failed_comparison=label, offsets=loc.tolist(),
             got=actual[loc].tolist(), expected=expected[loc].tolist())
        raise ValueError(f"raw word mismatch at {label}")


def bf16(x):
    raw = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


@dataclass
class Case:
    label: str
    past: int
    q: np.ndarray
    gate: np.ndarray
    sinks: np.ndarray
    kv: np.ndarray
    selected: np.ndarray | None
    expected: np.ndarray | None = None
    weights: np.ndarray | None = None
    expansion: object = None
    archived: dict | None = None

    @property
    def context(self):
        return self.past + len(self.q)

    def slabs(self):
        rows, heads, _ = self.q.shape
        return list(slabs_for(self.past, rows, heads, self.selected))

    def geometry(self):
        rows, heads, _ = self.q.shape
        return dict(case=self.label, past=self.past, rows=rows, heads=heads,
                    slabs=[dict(first=s.first, rows=s.count, capacity=s.cap,
                                union=len(s.slots), stripe=s.stripe,
                                calls=(heads+s.stripe-1)//s.stripe,
                                visible=np.count_nonzero(s.compact >= 0, axis=1).tolist())
                           for s in self.slabs()], archived_w22_stage_medians_ms=self.archived)


def trained_and_short(root):
    for label, a, stages, past, selected, _ in short_cases(root):
        def expansion(slots, heads, stage=stages["expansion"]):
            return stage[slots, heads].transpose(1, 0, 2)

        yield Case(label, past, a["q"], a["gate"], a["sinks"], a["kv"], selected,
                   a["expected"], a["w"], expansion)


def tagged_case(label, past, rows, selected, probe, archived=None):
    heads = 64 if selected is None else 32
    kv = np.zeros((past+rows, 576), np.uint16)
    kv[:, 0] = bf16(1)
    kv[:, 1:4] = probe.tags(np.arange(past+rows))
    query = np.zeros((rows, heads, 256), np.uint16)
    expected = np.zeros_like(query)
    for slab in slabs_for(past, rows, heads, selected):
        counts = np.count_nonzero(slab.compact >= 0, axis=1).astype(np.float32)
        p = probe.fp32(bf16(np.float32(1) / (counts + np.float32(1))))
        values = bf16(np.float32(.5) * probe.fp32(bf16(counts*p)))
        expected[slab.first:slab.first+slab.count, :, 0] = values[:, None]
    weights = np.zeros((heads, 448, 512), np.uint16)
    weights[:, 192, 0] = bf16(1)
    weights[:, np.arange(3), 1+np.arange(3)] = bf16(1)
    weights[:, 3, 0] = bf16(1+np.arange(heads))

    def expansion(slots, h):
        data = np.zeros((h.stop-h.start, len(slots), 448), np.uint16)
        data[:, :, :3] = probe.tags(slots)
        data[:, :, 3] = bf16(1+np.arange(h.start, h.stop))[:, None]
        data[:, :, 192] = bf16(1)
        return data

    return Case(label, past, query, query, np.zeros(heads, np.float32), kv, selected,
                expected, weights, expansion, archived)


def long_cases(root):
    for label, past, rows, _, selected, _, probe, historical in w22_cases(
            root, lambda depth, past, rows, pattern: (depth, past, rows) == (14000, 13952, 48)
            and pattern in ("common", "spread", "swa")):
        yield tagged_case(label, past, rows, selected, probe, historical)
    for pattern in ("common", "spread", "swa"):
        selected = None if pattern == "swa" else probe.score_inputs(8128, 64, pattern)[-1]
        yield tagged_case("synthetic-8128-p64-"+pattern, 8128, 64, selected, probe)


def cut_cases(root):
    probe = SimpleNamespace(**runpy.run_path(str(root / "w22/component_probe.py")))
    for past, patterns in (
        (0, ("common", "swa")),
        (960, ("common", "swa")),
        (4032, ("common", "spread", "swa")),
        (8192, ("common", "spread")),
    ):
        for pattern in patterns:
            ids = None if pattern == "swa" else probe.score_inputs(past, 64, pattern)[-1]
            yield tagged_case(f"cut-{past}-p64-{pattern}", past, 64, ids, probe)


def edge_cases():
    rng = np.random.default_rng(318502)
    geometries = (("sink-before-fold", 9, 4, False), ("ring-pair-and-kblock", 1021, 3, False),
                  ("ring-kblock-1024", 1022, 3, False), ("paged-own-tail", 4093, 5, True),
                  ("swa-overflow", 1022, 3, False), ("dsa-overflow", 4093, 5, True))
    for label, past, rows, indexed in geometries:
        heads = 32 if indexed else 64
        shape = (rows, heads, 256)
        q = bf16(rng.normal(0, .5, size=shape))
        gate = bf16(rng.normal(0, .5, size=shape))
        kv = bf16(rng.normal(0, .5, size=(past+rows, 576)))
        e = bf16(rng.standard_normal((past+rows, heads, 448), dtype=np.float32) * np.float32(.5))
        sinks = rng.normal(0, 1, size=heads).astype(np.float32)
        gate[:, :, :6] = bf16([-90, -89, -0., 0., 89, 90])
        q[0, 0, 0:3] = [0x0001, 0x8001, 0x8000]
        selected = None
        if indexed:
            # The selected prior groups leave alternating holes and the tail
            # spans positions from a reversed old page and from staged rows.
            selected = np.empty((rows, 512), np.int32)
            selected[:, :511] = np.arange(1, 1022, 2)
            selected[:, -1] = np.arange(past, past+rows)//4
        if label.endswith("overflow"):
            latest = past + rows - 1
            e[latest, 0, 0] = 0x7f7f
            q[-1, 0, 0] = 0x7f7f
            q[0, 1, 191:196] = [0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x7f81]
            e[past, 2, 192:199] = [0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x7f81, 0x7f7f, 0xff7f]
            gate[0, 3, 0:4] = [0x7f80, 0xff80, 0x7fc1, 0x7f81]
            sinks[4:7] = [np.inf, -np.inf, np.nan]

        def expansion(slots, h, e=e):
            return e[slots, h].transpose(1, 0, 2)

        yield Case(label, past, q, gate, sinks, kv, selected, expansion=expansion)


def ab(samples):
    results = []
    for i, order in enumerate((*ORDERS[:2], *ORDERS)):
        for arm in order:
            ms, raw = samples[arm]()
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"invalid CUDA event time for {arm}: {ms}")
            if i >= 2:
                results.append(dict(pair=i-2, arm=arm, ms=ms, output_sha256=raw))
    stats = {}
    for arm in ARMS:
        times = [item["ms"] for item in results if item["arm"] == arm]
        stats[arm] = dict(median_ms=median(times), min_ms=min(times), max_ms=max(times))
    return dict(samples=results, stats=stats)


def bind(dev, fn, grid, pointers, ints, tail=()):
    args = (*(Ptr(x) for x in pointers), *(Int(x) for x in ints), *(Ptr(x) for x in tail))
    return lambda: dev.launch(fn, grid, 128, args)


def signed_bytes(data):
    return sha256(data.tobytes()).hexdigest()


class Replay:
    def __init__(self, dev, scope, funcs, case, raw, ordinal, host_expected):
        self.dev, self.scope, self.funcs, self.case = dev, scope, funcs, case
        self.raw, self.ordinal = raw / f"gpu{ordinal}" / case.label, ordinal
        self.host_expected = host_expected
        self.raw.mkdir(parents=True)
        self.rows, self.heads, _ = case.q.shape
        self.slabs = case.slabs()
        self.maps = Guarded(dev, scope, max(s.map_words for s in self.slabs), "i4")
        self.e = Guarded(dev, scope, max(s.expanded_words for s in self.slabs), "u2")
        self.q = Guarded(dev, scope, case.q.size, "u2")
        self.initial = self.upload(case.q)
        self.gates = self.upload(case.gate)
        self.sinks = self.upload(case.sinks)
        ids = None if case.selected is None else pages_for(case.past)
        old, self.pitch = physical(case.kv, case.past, 64, ids)
        if ids is not None and ids.size and (case.archived or case.label.startswith(("synthetic-8128", "cut-"))):
            self.pitch = (7, 5)[ordinal] * 64
            old = np.full(((len(ids)-1)*self.pitch+64, 576), 0x7fc1, "u2")
            old[(ids[:, None]*self.pitch+np.arange(64)).ravel()] = case.kv[:case.past]
        self.old, self.staged = self.upload(old), self.upload(case.kv[case.past:])
        self.pages = 0 if ids is None else self.upload(ids if ids.size else np.zeros(1, "i4"))
        self.selected = 0 if ids is None else self.upload(case.selected)
        self.weights = 0 if case.weights is None else self.upload(case.weights)

    def upload(self, data):
        ptr = upload(self.dev, self.scope, data)
        exact(self.dev.read(ptr, data.size, data.dtype), data.ravel(), self.case.label+"/upload")
        return ptr

    def restore(self):
        self.dev.call("cuMemcpyDtoDAsync_v2", [Ptr, Ptr, C.c_size_t, Handle],
                      self.q.ptr, self.initial, self.case.q.nbytes, self.dev.stream)

    def map_ops(self, slab):
        ref = np.full(self.maps.count, -1, np.int32)
        ref[0], ref[1:1+len(slab.slots)] = len(slab.slots), slab.slots
        ref[1+slab.cap:slab.map_words] = slab.compact.ravel()
        return bind(self.dev, self.funcs[POSITIONS], (1, 1, 1), (self.selected, self.maps.ptr),
                    (self.case.past, slab.first, slab.count, slab.cap, slab.stride)), ref

    def project(self, slab, h0, height):
        return bind(self.dev, self.funcs[W12], ((slab.cap+15)//16, height, 7),
                    (self.old, self.pages, self.staged, self.weights, self.maps.ptr, self.e.ptr),
                    (self.case.past, self.case.context, self.pitch, slab.cap, h0))

    def consume(self, slab, h0, height, symbol, traces=()):
        fn = self.funcs[symbol+"-trace" if traces else symbol]
        return bind(self.dev, fn, (slab.count, height, 1),
                    (self.q.ptr, self.old, self.pages, self.staged, self.maps.ptr, self.e.ptr,
                     self.sinks, self.gates, self.q.ptr),
                    (self.case.past, self.case.context, self.pitch, slab.cap, slab.stride,
                     slab.first, h0, self.heads), traces)

    def expansion(self, slab, heads, project, scratch):
        ref = self.case.expansion(slab.slots, heads)
        height, used, _ = ref.shape
        self.e.poison()
        if self.weights:
            project()
        else:
            padded = np.full((height, slab.cap, 448), 0xffff, "u2")
            padded[:, :used] = ref
            src = upload(self.dev, scratch, padded)
            exact(self.dev.read(src, padded.size, padded.dtype), padded.ravel(), self.case.label+"/pre-expanded upload")
            self.dev.call("cuMemcpyDtoDAsync_v2", [Ptr, Ptr, C.c_size_t, Handle],
                          self.e.ptr, src, padded.nbytes, self.dev.stream)
        self.dev.sync()
        got = self.e.read()
        active = got[:height*slab.cap*448].reshape(height, slab.cap, 448)
        exact(active[:, :used], ref, self.case.label+"/expansion")
        if np.any(active[:, used:] != 0xffff) or np.any(got[active.size:] != 0xffff):
            raise ValueError(f"projection wrote out of bounds for {self.case.label}")

    def guarded_output(self):
        return self.q.read().reshape(self.case.q.shape)

    def raw_result(self, op, name, rows, heads, traces=()):
        self.restore()
        for buf in traces:
            buf.poison()
        op()
        self.dev.sync()
        got = self.guarded_output()
        raw = {"aliased_output": got}
        for key, buf in zip(("scaled", "probability", "ungated", "sigmoid"), traces):
            raw[key] = buf.read()
        path = self.raw / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **raw)
        output = got[rows, heads].copy()
        got[rows, heads] = self.case.q[rows, heads]
        exact(got, self.case.q, f"{self.case.label}/{name}/alias-and-untouched")
        del raw["aliased_output"]
        return output, raw, digest(path)

    def check_trace(self, slab, heads, rows, trace, gated, observed):
        for key, words in trace.items():
            per_key = key in ("scaled", "probability")
            width = self.case.context if per_key else 256
            actual = words.reshape(self.rows, self.heads, width)
            live = np.zeros(actual.shape, bool)
            for i, entries in enumerate(slab.compact):
                where = slab.slots[entries[entries >= 0]] if per_key else slice(None)
                live[slab.first+i, heads, where] = True
            if np.any(actual[~live] != 0xffff):
                raise ValueError(f"{self.case.label}/{key} wrote a masked trace coordinate")
            observed[key][live] = actual[live]
        observed["gated"][rows, heads] = gated

    def sample(self, graph, expected):
        self.restore()
        ms = graph()
        got = self.guarded_output()
        exact(got, expected, self.case.label+"/timed output")
        return ms, signed_bytes(got)

    def run(self):
        full = {arm: [] for arm in ARMS}
        results = []
        edge = self.weights == 0
        observed = {key: np.zeros((self.rows, self.heads, width), "u2")
                    for key, width in (("scaled", self.case.context), ("probability", self.case.context),
                                       ("ungated", 256), ("sigmoid", 256), ("gated", 256))} if edge else {}
        for slab in self.slabs:
            map_op, map_ref = self.map_ops(slab)
            self.maps.poison()
            map_op()
            self.dev.sync()
            exact(self.maps.read(), map_ref, self.case.label+"/map")
            rows = slice(slab.first, slab.first+slab.count)
            for h0 in range(0, self.heads, slab.stripe):
                height = min(slab.stripe, self.heads-h0)
                heads = slice(h0, h0+height)
                project = self.project(slab, h0, height) if not edge else None
                with ExitStack() as scratch:
                    self.expansion(slab, heads, project, scratch)
                    trace_sizes = (self.rows*self.heads*self.case.context,)*2 + (self.case.q.size,)*2
                    traces = [Guarded(self.dev, scratch, size, "u2") for size in trace_sizes] if edge else []
                    ops, raw_hashes = {}, {}
                    for arm in ARMS:
                        consume = self.consume(slab, h0, height, arm, [buf.ptr for buf in traces])
                        got, raw, pin = self.raw_result(consume, f"q{slab.first}-h{h0}-{arm}", rows, heads, traces)
                        if arm == CONSUME:
                            baseline = got
                            reference_trace = raw
                        else:
                            exact(got, baseline, self.case.label+"/incumbent alias")
                            for name, want in reference_trace.items():
                                exact(raw[name], want, self.case.label+"/incumbent "+name)
                        raw_hashes[arm] = pin
                        if edge:
                            release, _, release_pin = self.raw_result(
                                self.consume(slab, h0, height, arm),
                                f"q{slab.first}-h{h0}-{arm}-release", rows, heads)
                            exact(release, got, self.case.label+"/release versus trace")
                            raw_hashes[arm] = dict(trace=pin, release=release_pin)
                            self.check_trace(slab, heads, rows, raw, got, observed)
                            continue
                        exact(got, self.case.expected[rows, heads], self.case.label+"/expected alias")
                        full[arm].extend((map_op, project, consume) if h0 == 0 else (project, consume))
                        ops[arm] = self.dev.timed_graph(scratch, consume)
                    record = dict(first=slab.first, head_start=h0, height=height, raw_sha256=raw_hashes)
                    if not edge:
                        expected = self.case.q.copy()
                        expected[rows, heads] = self.case.expected[rows, heads]
                        record["consume_events"] = ab({
                            arm: lambda arm=arm: self.sample(ops[arm], expected) for arm in ARMS})
                    results.append(record)
                    emit(case=self.case.label, ordinal=self.ordinal, stripe=record)
            exact(self.maps.read(), map_ref, self.case.label+"/map after reads")
        if self.host_expected and {key: signed_bytes(words) for key, words in observed.items()} != self.host_expected:
            raise ValueError(f"{self.case.label} device trace differs from the sealed host oracle")
        combined = None
        if not edge:
            samples = {arm: self.dev.timed_graph(self.scope, sequence(ops)) for arm, ops in full.items()}
            combined = ab({arm: lambda arm=arm: self.sample(samples[arm], self.case.expected) for arm in ARMS})
            for arm in ARMS:
                self.restore()
                samples[arm]()
                path = self.raw / f"whole-{arm}.npy"
                with path.open("xb") as stream:
                    got = self.guarded_output()
                    exact(got, self.case.expected, self.case.label+"/raw whole alias")
                    np.save(stream, got, allow_pickle=False)
                combined.setdefault("raw_sha256", {})[arm] = digest(path)
        emit(ordinal=self.ordinal, **self.case.geometry(), checked_stripes=len(results),
             map_through_consume_events=combined, checked=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seal", required=True, help="SHA-256 of the sealed inventory")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cut-extension", action="store_true", help="time the additional native P64 cut geometries")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.bundle.resolve()
    if not Path(__file__).resolve().is_relative_to(root):
        parser.error("run the module from the sealed replay directory")
    raw = args.raw.resolve() if args.raw is not None else None
    if args.execute and (raw is None or raw.is_relative_to(root) or raw.exists()):
        parser.error("--execute requires a fresh --raw directory outside the sealed replay")
    if args.execute and (not __debug__ or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        parser.error("execution requires enabled assertions and CUDA_DEVICE_ORDER=PCI_BUS_ID")
    if args.execute and (args.cut_extension or (root.parent / "packed_guard.py").is_file()):
        sys.path.insert(0, str(root.parent))
        from packed_guard import require_guard
        require_guard(root.parent, raw.parent, "packed-cuts")
    pin = verify(root, args.seal)
    assembly = json.loads((root / "assembly.json").read_text())
    host = json.loads((root / "host-oracle.json").read_text())
    if host["passed"] is not True or host["device_executed"] is not False:
        raise ValueError("missing sealed CPU parity evidence")
    host_expected = {row["case"]: row["output_sha256"] for row in host["cases"]
                     if row.get("frozen") is False}
    emit(mode="cuda" if args.execute else "dry", inventory_sha256=pin,
         binaries=assembly, rounds=6, warmup_pairs=2)
    # Control exceptional paths before any timing.
    cases = list(cut_cases(root)) if args.cut_extension else [*edge_cases(), *trained_and_short(root), *long_cases(root)]
    if not args.execute:
        for case in cases:
            emit(**case.geometry())
        emit(complete=True, device_executed=False, cases=len(cases))
        return

    roster = runpy.run_path(str(root / "w22" / "roster.py"))
    emit(rig=roster["rig"]())
    if roster["owners"]():
        raise ValueError("exclusive execution requires both devices to be idle")
    raw.mkdir(mode=0o700, parents=True)
    for ordinal in (0, 1):
        with Driver(ordinal) as dev:
            identity = verify_device(dev, ordinal)
            w12, candidate, w12_trace, candidate_trace = [
                dev.module(root / path) for path in ("w12.cubin", "packed.cubin", "w12-trace.cubin",
                                                       "packed-trace.cubin")]
            funcs = {symbol: dev.function(w12, symbol) for symbol in (POSITIONS, W12, CONSUME)}
            funcs[PACKED] = dev.function(candidate, PACKED)
            funcs[CONSUME+"-trace"] = dev.function(w12_trace, CONSUME)
            funcs[PACKED+"-trace"] = dev.function(candidate_trace, PACKED)
            resources = {symbol: dev.resources(fn, 128) for symbol, fn in funcs.items()}
            for arm in (PACKED, PACKED+"-trace"):
                want = assembly[arm]["resources"]
                got = resources[arm]
                if (got["binary_version"], got["local_bytes_per_thread"], got["registers_per_thread"],
                    got["static_shared_bytes"]) != (80, 0, want["REG"], want["SHARED"]):
                    raise ValueError(f"unexpected candidate resources for {arm}: {got}")
            emit(ordinal=ordinal, device=identity, resources=resources)
            for case in cases:
                with ExitStack() as scope:
                    Replay(dev, scope, funcs, case, raw, ordinal, host_expected.get(case.label)).run()
    emit(complete=True, device_executed=True, cases_per_ordinal=len(cases))


if __name__ == "__main__":
    main()
