"""Two-card exact replay of the W12, W18 and cyclic32 projection arms."""

from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as C
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import runpy
import statistics

import numpy as np

from kernels.hy4_ordered_bf16_cuda.driver import Driver, Handle, Int, Ptr
from .fixture import logical_mask, pages_for, physical
from .reuse_geometry import batches, compact_map
from .reuse_project32_v1 import ceildiv, fixtures
from .reuse_project_slab32_v1 import CAPACITY, CONTEXT, PAST, SLOTS, probe_inputs

W12 = "hy4_reuse_project"
W18 = "hy4_reuse_project_slab32_v1"
CYCLIC = "hy4_reuse_project_cyclic32"
POSITIONS = "hy4_reuse_positions"
CONSUME = "hy4_reuse_consume"
ARMS = (W12, W18, CYCLIC)
POINTERS = {**dict.fromkeys(ARMS, 6), POSITIONS: 2, CONSUME: 9}
CUBINS = {
    W12: ("w12.cubin", "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d"),
    W18: ("w18.cubin", "e08cce069daccb4a74d62b9c7a608af8e3f65fdc5e064646243cdffc0a1a735a"),
    CYCLIC: ("cyclic32-593c9f64761717fd.cubin", "593c9f64761717fd3e4c2b3c0bf03bb2f28b38dbc234cf9b9759a75078686945"),
}
W22_RECEIPT = "39fa6bbb23230c8d8d03b2b7bebdeb9907be60a17656ada5d070e5a5e828d087"
W22_PROBE = "b392e093b688128dc2c1273658e262b7f655c73dfb8bb37df8c86b958b7c2f5c"
RIG = (
    ("a8100439634227fcdd1af8dddf7e07c2", "0000:01:00.0"),
    ("f03b4a7910cd4acf47debe6a4d056cd8", "0000:02:00.0"),
)
TILE, GRID_LIMIT = 32, 192
MIN_CAPACITY = 64  # Short fallbacks include the W12 BOS-specific recurrence.
PACKED, CHANNELS, WIDTH = 576, 448, 256
PAD = 256  # Keep the device pointers 256-byte aligned.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require_pin(path, pin):
    if digest(path) != pin:
        raise ValueError(f"unexpected bytes: {path}")
    return path


def seal(root, pin):
    index = root / "inventory.json"
    if pin is not None:
        require_pin(index, pin)
    files = json.loads(index.read_text())
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != files.keys() | {"inventory.json"} or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("replay directory differs from its sealed inventory")
    for path, expected in files.items():
        require_pin(root / path, expected)
    for path, expected in CUBINS.values():
        require_pin(root / path, expected)
    require_pin(root / "w22.json", W22_RECEIPT)
    require_pin(root / "w22" / "component_probe.py", W22_PROBE)
    return digest(index)


def projection(arm, capacity, stripe, context):
    if context == 1 or capacity < MIN_CAPACITY:
        arm = W12
    blocks = (min(GRID_LIMIT, ceildiv(capacity, TILE)) if arm == CYCLIC
              else ceildiv(capacity, 16))
    return arm, (blocks, stripe, 7)


@dataclass
class Slab:
    first: int
    count: int
    cap: int
    stride: int
    stripe: int
    slots: np.ndarray
    compact: np.ndarray

    @property
    def map_words(self):
        return 1 + self.cap + self.count * self.stride

    @property
    def expanded_words(self):
        return self.cap * self.stripe * CHANNELS

    def model(self, heads, context):
        live = len(self.slots)
        model = {}
        for arm in ARMS:
            symbol, grid = projection(arm, self.cap, 1, context)
            tile = TILE if symbol == CYCLIC else 16
            tiles = ceildiv(live, tile)
            model[arm] = dict(symbol=symbol, launched_ctas=grid[0]*heads*7,
                              live_tiles=tiles*heads*7,
                              weight_bytes=tiles*heads*CHANNELS*512*2,
                              latent_bytes=live*heads*512*2*(CHANNELS if context == 1 else 7),
                              issued_flops=(1 if context == 1 else tiles*tile)*heads*CHANNELS*512*2)
        return dict(first=self.first, count=self.count, capacity=self.cap, union=live,
                    stripe=self.stripe, map_bytes=4*self.map_words,
                    expanded_bytes=2*self.expanded_words, cta_model=model)


def slabs_for(past, rows, heads, selected):
    for first, count, cap, stride, stripe in batches(past, rows, heads):
        slots, compact, _ = compact_map(past, first, count, cap, stride, selected)
        yield Slab(first, count, cap, stride, stripe, slots, compact)


def w22_cases(root, include=None):
    probe_file = root / "w22" / "component_probe.py"
    spec = importlib.util.spec_from_file_location("w22_component_probe", probe_file)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    cases = json.loads((root / "w22.json").read_text())["summary"]["cases"]
    pairs = {}
    for row in cases:
        key = tuple(row[k] for k in ("depth", "past", "rows", "pattern"))
        if row["ordinal"] in pairs.setdefault(key, {}):
            raise ValueError(f"duplicate W22 measurement {key}")
        pairs[key][row["ordinal"]] = row
    if len(pairs) != 21 or any(v.keys() != {0, 1} for v in pairs.values()):
        raise ValueError("expected the same 21 W22 geometries on both cards")
    for (depth, past, rows, pattern), measured in pairs.items():
        if include is not None and not include(depth, past, rows, pattern):
            continue
        selected = None if pattern == "swa" else probe.score_inputs(past, rows, pattern)[-1]
        heads = 64 if selected is None else 32
        slabs = list(slabs_for(past, rows, heads, selected))
        unions = [len(slab.slots) for slab in slabs]
        if any(unions != row["work"]["union_positions_per_slab"] for row in measured.values()):
            raise ValueError(f"W22 live unions differ at {(depth, past, rows, pattern)}")
        historical = {rank: row["stage_medians_ms"] for rank, row in measured.items()}
        yield f"w22-{depth}-p{rows}-{pattern}", past, rows, heads, selected, slabs, probe, historical


def upload(dev, scope, data):
    address = dev.allocate(scope, data.nbytes, np.ascontiguousarray(data))
    # Pageable HtoD may return after host staging. The projection's nonblocking
    # stream has no dependency on the default stream used by cuMemcpyHtoD_v2.
    dev.call("cuStreamSynchronize", [Handle], Handle())
    return address


class Guarded:
    def __init__(self, dev, scope, count, dtype):
        self.dev, self.count, self.dtype = dev, count, np.dtype(dtype)
        self.nbytes = self.dtype.itemsize * count
        self.base = dev.allocate(scope, self.nbytes + 2*PAD)
        self.ptr = self.base + PAD
        self.poison()

    def poison(self):
        self.dev.fill(self.base, self.nbytes + 2*PAD, 255)

    def guards(self):
        for at in (self.base, self.ptr + self.nbytes):
            if np.any(self.dev.read(at, PAD, np.uint8) != 255):
                raise ValueError("device buffer canary changed")

    def read(self):
        self.guards()
        return self.dev.read(self.ptr, self.count, self.dtype)


def launches(dev, funcs, symbol, grid, *values):
    p = POINTERS[symbol]
    args = (*(Ptr(value) for value in values[:p]), *(Int(value) for value in values[p:]))
    return lambda: dev.launch(funcs[symbol], grid, 128, args)


def sequence(ops):
    def run():
        for op in ops:
            op()
    return run


def checked_graph(dev, scope, expanded, stripes, label):
    # Keep the serving scratch alias. Save a small slice of each live stripe before
    # the next projection reuses it. The inner events exclude the poison and copy.
    expected = np.stack([prefix for _, prefix in stripes])
    stamps = Guarded(dev, scope, expected.size, np.uint16)
    initial = upload(dev, scope, np.bitwise_not(expected))
    steps, intervals = [], []

    def copy(dest, source, count):
        dev.call("cuMemcpyDtoDAsync_v2", [Ptr, Ptr, C.c_size_t, Handle],
                 dest, source, count, dev.stream)

    for index, (operations, prefix) in enumerate(stripes):
        poison = 0 if prefix[0] == 0xffff else 255
        size = prefix.nbytes
        saved = stamps.ptr + index * size
        work, elapsed = dev.event_span(scope, sequence(operations))
        steps.extend((lambda poison=poison, size=size: dev.fill(expanded.ptr, size, poison),
                      work,
                      lambda saved=saved, size=size: copy(saved, expanded.ptr, size)))
        intervals.append(elapsed)
    graph = dev.timed_graph(scope, sequence(steps))

    def sample():
        copy(stamps.ptr, initial, expected.nbytes)
        elapsed_graph = graph()
        check_words(stamps.read().reshape(expected.shape), expected, label + " stripe readback")
        elapsed_work = [elapsed() for elapsed in intervals]
        if any(not np.isfinite(ms) or ms <= 0 for ms in [elapsed_graph, *elapsed_work]):
            raise ValueError(f"invalid CUDA event time in {label}")
        return elapsed_work, elapsed_graph

    return sample


def alternate(samples):
    # Rotate and reverse so every arm occupies every position twice.
    orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
    results = {arm: [] for arm in ARMS}
    for order in orders[:2]:
        for idx in order:
            samples[ARMS[idx]]()
    for order in orders:
        for idx in order:
            arm = ARMS[idx]
            results[arm].append(samples[arm]())
    arms = {}
    for arm, pairs in results.items():
        stripes, graphs = zip(*pairs, strict=True)
        times = [sum(row) for row in stripes]
        arms[arm] = dict(samples_ms=times, median_ms=statistics.median(times),
                         stripe_intervals_ms=stripes, graph_including_diagnostics_ms=graphs)
    return dict(order=[[ARMS[i] for i in pair] for pair in orders], arms=arms,
                scope="sum of per-stripe CUDA intervals excluding diagnostic writes and copies")


def check_words(got, expected, label):
    np.testing.assert_array_equal(got, expected, err_msg=label)


def check_expansion(buffer, slab, height, reference, label, *, all_padding):
    n = len(slab.slots)
    if all_padding:
        data = buffer.read()
        if np.any(data[height*slab.cap*CHANNELS:] != 0xffff):
            raise ValueError(f"{label}: write outside stripe")
    else:
        buffer.guards()
        data = buffer.dev.read(buffer.ptr, height*slab.cap*CHANNELS, np.uint16)
    got = data[:height*slab.cap*CHANNELS].reshape(height, slab.cap, CHANNELS)
    check_words(got[:, :n], reference, label)
    if all_padding and np.any(got[:, n:] != 0xffff):
        raise ValueError(f"{label}: union padding changed")


def compare(dev, scope, funcs, label, past, selected, slabs, history,
            original, gate, weights, sinks, expected, expected_project):
    rows, heads, _ = original.shape
    context = past + rows
    query = Guarded(dev, scope, original.size, "u2")
    maps = Guarded(dev, scope, max(s.map_words for s in slabs), "i4")
    expanded = Guarded(dev, scope, max(s.expanded_words for s in slabs), "u2")
    q0, w, g, sk = (upload(dev, scope, a) for a in (original, weights, gate, sinks))
    old, pages, staged, pitch = history
    selection = upload(dev, scope, selected) if selected is not None else 0

    def restore():
        dev.call("cuMemcpyDtoDAsync_v2", [Ptr, Ptr, C.c_size_t, Handle],
                 query.ptr, q0, original.nbytes, dev.stream)

    whole = {arm: [] for arm in ARMS}
    results = []
    for slab in slabs:
        set_map = launches(dev, funcs, POSITIONS, (1, 1, 1),
                           selection, maps.ptr, past, slab.first, slab.count, slab.cap, slab.stride)
        map_ref = np.full(maps.count, -1, np.int32)
        map_ref[0] = len(slab.slots)
        map_ref[1:1+len(slab.slots)] = slab.slots
        map_ref[1+slab.cap:slab.map_words] = slab.compact.ravel()
        for arm in ARMS:
            maps.poison()
            set_map()
            dev.sync()
            check_words(maps.read(), map_ref, f"{label}/{arm}/map")

        projects = {arm: [] for arm in ARMS}
        expansion_words = 0
        for h0 in range(0, heads, slab.stripe):
            height = min(slab.stripe, heads-h0)
            h = slice(h0, h0+height)
            r = slice(slab.first, slab.first+slab.count)
            expansion_ref = expected_project(slab.slots, h)
            prefix = expansion_ref[0, 0, :8].copy()
            aliased = original.copy()
            aliased[r, h] = expected[r, h]
            consume = launches(dev, funcs, CONSUME, (slab.count, height, 1),
                               query.ptr, old, pages, staged, maps.ptr, expanded.ptr,
                               sk, g, query.ptr, past, context, pitch, slab.cap, slab.stride,
                               slab.first, h0, heads)
            for arm in ARMS:
                symbol, grid = projection(arm, slab.cap, height, context)
                project = launches(dev, funcs, symbol, grid, old, pages, staged, w, maps.ptr,
                                   expanded.ptr, past, context, pitch, slab.cap, h0)
                projects[arm].append(((project,), prefix))
                ops = (set_map, project, consume) if h0 == 0 else (project, consume)
                whole[arm].append((ops, prefix))
                stamp = f"{label}/{arm}/row{slab.first}/head{h0}"
                restore()
                expanded.poison()
                project()
                dev.sync()
                check_expansion(expanded, slab, height, expansion_ref, stamp, all_padding=True)
                consume()
                dev.sync()
                check_words(query.read(), aliased.ravel(), stamp + "/strict-alias")
                expansion_words += expansion_ref.size

        check_words(maps.read(), map_ref, f"{label}/map after consume")
        with ExitStack() as timers:
            graphs = {arm: checked_graph(dev, timers, expanded, stripes,
                                         f"{label}/{arm}/timed projection")
                      for arm, stripes in projects.items()}

            def sample(arm):
                set_map()
                expanded.poison()
                ms = graphs[arm]()
                check_expansion(expanded, slab, height, expansion_ref,
                                f"{label}/{arm}/timed projection", all_padding=False)
                return ms

            timings = alternate({arm: lambda arm=arm: sample(arm) for arm in ARMS})
        results.append(dict(**slab.model(heads, context), expansion_words_all_arms=expansion_words,
                            projection_events=timings))

    with ExitStack() as timers:
        graphs = {arm: checked_graph(dev, timers, expanded, stripes,
                                     f"{label}/{arm}/timed map through consume")
                  for arm, stripes in whole.items()}

        def sample(arm):
            restore()
            expanded.poison()
            ms = graphs[arm]()
            check_words(query.read(), expected.ravel(), f"{label}/{arm}/timed strict alias")
            return ms

        timings = alternate({arm: lambda arm=arm: sample(arm) for arm in ARMS})
    if selected is not None:
        check_words(dev.read(selection, selected.size, np.int32), selected.ravel(), label + "/selected")
    return dict(case=label, past=past, rows=rows, heads=heads, slabs=results,
                strict_alias_words_per_arm=expected.size, map_to_consumer_events=timings)


def history_layout(past, rank):
    pages = past // 64
    pitch = (7, 5)[rank] * 64
    return pages, pitch, ((pages-1)*pitch+64)*PACKED*2


def long_device(dev, scope, funcs, rank, label, past, rows, heads, selected, slabs, probe, historical):
    def tagged(pos):
        data = np.zeros((len(pos), PACKED), np.uint16)
        data[:, 0] = probe.bf16(1)
        data[:, 1:4] = probe.tags(pos)
        return data

    if selected is None:
        positions = (np.arange(512)-past) % 512 + past - 512
        old, pages, pitch = upload(dev, scope, tagged(positions)), 0, 0
    else:
        page_count, pitch, _ = history_layout(past, rank)
        page_ids = np.arange(page_count-1, -1, -1, dtype=np.int32)
        physical_positions = (page_ids[:, None]*64 + np.arange(64)).ravel()
        packed = tagged(physical_positions).reshape(page_count, 64, PACKED)
        old = probe.paged_upload(dev, scope, packed, pitch*PACKED*2)
        del packed, physical_positions
        pages = upload(dev, scope, page_ids)

    staged = upload(dev, scope, tagged(np.arange(past, past+rows)))
    original = np.zeros((rows, heads, WIDTH), np.uint16)
    expected = np.zeros_like(original)
    for slab in slabs:
        for i, n in enumerate(np.count_nonzero(slab.compact >= 0, axis=1)):
            p = probe.fp32(probe.bf16(np.float32(1) / np.float32(n+1)))
            expected[slab.first+i, :, 0] = probe.bf16(np.float32(.5)*probe.fp32(probe.bf16(n*p)))

    weights = np.zeros((heads, CHANNELS, 512), np.uint16)
    weights[:, 192, 0] = probe.bf16(1)
    weights[:, np.arange(3), 1+np.arange(3)] = probe.bf16(1)
    weights[:, 3, 0] = probe.bf16(1+np.arange(heads))

    def expansion(slots, h):
        data = np.zeros((h.stop-h.start, len(slots), CHANNELS), np.uint16)
        data[:, :, :3] = probe.tags(slots)
        data[:, :, 3] = probe.bf16(1+np.arange(h.start, h.stop))[:, None]
        data[:, :, 192] = probe.bf16(1)
        return data

    result = compare(dev, scope, funcs, label, past, selected, slabs, (old, pages, staged, pitch),
                     original, original, weights, np.zeros(heads, np.float32), expected, expansion)
    return dict(result, archived_w22_stage_medians_ms=historical[rank])


def short_cases(root):
    for name, inputs, stages in fixtures(root / "w8", root / "dense.npz"):
        rows, heads, _ = inputs["q"].shape
        past = len(inputs["kv"])-rows
        selected = inputs.get("selected")
        if "pinned_mask" in inputs:
            packed_mask = np.packbits(logical_mask(inputs), axis=1, bitorder="little")
            check_words(packed_mask, inputs["pinned_mask"], name + "/pinned causal mask")
        yield name, inputs, stages, past, selected, list(slabs_for(past, rows, heads, selected))


def short_device(dev, scope, funcs, label, a, stages, past, selected, slabs):
    ids = None if selected is None else pages_for(past)
    history, pitch = physical(a["kv"], past, 64, ids)
    old, staged = (upload(dev, scope, data) for data in (history, a["kv"][past:]))
    # A non-null page table distinguishes DSA from SWA even at BOS.
    pages = 0 if ids is None else upload(dev, scope, ids if len(ids) else np.zeros(1, np.int32))

    def expansion(slots, h):
        return stages["expansion"][slots, h].transpose(1, 0, 2)

    return compare(dev, scope, funcs, label, past, selected, slabs, (old, pages, staged, pitch),
                   a["q"], a["gate"], a["w"], a["sinks"], a["expected"], expansion)


def check_raw_words(got, expected, label):
    if not np.array_equal(got, expected):
        differences = np.flatnonzero(got.ravel() != expected.ravel())
        first = differences[:16]
        emit(failed_comparison=label, differing_words=int(differences.size), offsets=first.tolist(),
             actual=got.ravel()[first].tolist(), expected=expected.ravel()[first].tolist())
        check_words(got, expected, label)


def raw_device(dev, scope, funcs):
    kv, w, expected = probe_inputs()
    pages = upload(dev, scope, np.array([2], np.int32))
    slots = np.full(1+CAPACITY, -1, np.int32)
    slots[0], slots[1:1+len(SLOTS)] = len(SLOTS), SLOTS
    maps = upload(dev, scope, slots)
    expanded = Guarded(dev, scope, CAPACITY*CHANNELS, "u2")
    for label in ("finite", "nonfinite"):
        if label == "nonfinite":
            kv[:, 19] = np.resize(np.array([0x7f80, 0xff80, 0x7fc1, 0xffc1], "u2"), CONTEXT)
            w[1, ::2, 19] = 0x3f80
        history = np.zeros((3*64, PACKED), np.uint16)
        history[2*64:] = kv[:PAST]
        old, staged, weights = (upload(dev, scope, a) for a in (history, kv[PAST:], w))
        operands = (("old", old, history), ("staged", staged, kv[PAST:]), ("weights", weights, w))
        for name, ptr, source in operands:
            got = dev.read(ptr, source.size, source.dtype)
            check_raw_words(got, source.ravel(), f"raw/{label}/input/{name}")
        for arm in ARMS:
            symbol, grid = projection(arm, CAPACITY, 1, CONTEXT)
            expanded.poison()
            launches(dev, funcs, symbol, grid, old, pages, staged, weights, maps, expanded.ptr,
                     PAST, CONTEXT, 64, CAPACITY, 1)()
            dev.sync()
            got = expanded.read().reshape(CAPACITY, CHANNELS)
            if arm == W12:
                reference = got
            check_raw_words(got, reference, f"raw/{label}/{arm}/W12")
            if label == "finite":
                check_raw_words(got[:len(SLOTS)], expected, f"raw/{label}/{arm}/fixed")
            if np.any(got[len(SLOTS):] != 0xffff):
                raise ValueError(f"raw/{label}/{arm}/union padding changed")
    return dict(case="w18-raw-adversarial", checked_words_per_arm=2*CAPACITY*CHANNELS)


def verify_device(dev, rank):
    identity = dev.identity()
    pci = C.create_string_buffer(24)
    dev.call("cuDeviceGetPCIBusId", [Handle, Int, Int], pci, len(pci), dev.device)
    domain, bus, slot = pci.value.decode().lower().split(":")
    identity["pci"] = f"{int(domain, 16):04x}:{bus}:{slot}"
    if (identity["uuid"], identity["pci"]) != RIG[rank] or identity["sms"] != 74:
        raise ValueError(f"unexpected physical device {identity} at ordinal {rank}")
    return identity


def emit(**event):
    print(json.dumps(event, allow_nan=False, sort_keys=True), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seal", help="SHA-256 of inventory.json from the desktop build")
    parser.add_argument("--execute", action="store_true", help="require an authorized, exclusive rig window")
    args = parser.parse_args()
    if args.execute and not args.seal:
        parser.error("--execute requires the desktop inventory SHA-256")
    root = args.bundle.resolve()
    if not Path(__file__).resolve().is_relative_to(root):
        parser.error("run the module from the sealed replay directory")
    pin = seal(root, args.seal)
    long_cases = list(w22_cases(root))
    emit(mode="cuda" if args.execute else "dry", inventory_sha256=pin,
         cubin_sha256={arm: value[1] for arm, value in CUBINS.items()},
         w22_receipt_sha256=W22_RECEIPT, warmup_orders=2, measured_orders=6)
    if not args.execute:
        for name, past, rows, heads, _, slabs, _, historical in long_cases:
            overlap = (len(np.intersect1d(slabs[0].slots, slabs[1].slots, assume_unique=True))
                       if len(slabs) == 2 else None)
            emit(case=name, past=past, rows=rows, heads=heads, shared_union_positions=overlap,
                 archived_w22_stage_medians_ms=historical,
                 slabs=[slab.model(heads, past+rows) for slab in slabs],
                 history_bytes=[history_layout(past, rank)[2] if heads == 32 else 512*PACKED*2
                                for rank in (0, 1)])
        for name, a, _, past, _, slabs in short_cases(root):
            rows, heads, _ = a["q"].shape
            emit(case=name, past=past, rows=rows, heads=heads,
                 slabs=[slab.model(heads, past+rows) for slab in slabs])
        emit(complete=True, device_executed=False)
        return

    roster = runpy.run_path(str(root / "w22" / "roster.py"))
    emit(rig=roster["rig"]())
    if roster["owners"]():
        raise ValueError("exclusive execution requires both devices to be idle")
    failed_raw = []
    for rank in (0, 1):
        with Driver(rank) as dev:
            identity = verify_device(dev, rank)
            modules = {name: dev.module(root / path) for name, (path, _) in CUBINS.items()}
            funcs = {name: dev.function(modules.get(name, modules[W12]), name) for name in POINTERS}
            resources = {name: dev.resources(fn, 128) for name, fn in funcs.items()}
            candidate = resources[CYCLIC]
            if (candidate["local_bytes_per_thread"], candidate["registers_per_thread"],
                candidate["static_shared_bytes"], candidate["binary_version"]) != (0, 64, 12544, 80):
                raise ValueError(f"wrong cyclic32 device resources: {candidate}")
            emit(ordinal=rank, device=identity, resources=resources)
            try:
                with ExitStack() as scope:
                    emit(ordinal=rank, **raw_device(dev, scope, funcs))
            except AssertionError:
                emit(ordinal=rank, case="w18-raw-adversarial", passed=False)
                failed_raw.append(rank)
                continue
            for case in short_cases(root):
                with ExitStack() as scope:
                    emit(ordinal=rank, **short_device(dev, scope, funcs, *case))
            for case in long_cases:
                with ExitStack() as scope:
                    emit(ordinal=rank, **long_device(dev, scope, funcs, rank, *case))
    if failed_raw:
        raise ValueError(f"raw projection parity failed on ordinals {failed_raw}")
    emit(complete=True, device_executed=True)


if __name__ == "__main__":
    main()
