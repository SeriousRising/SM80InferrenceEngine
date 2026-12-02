"""CUDA Driver parity checks. Importing this module does not initialize a device."""

import ctypes as C
from contextlib import contextmanager
import numpy as np

from kernels.hy4_mla_cuda.pack import ABI, check_attention_shape
from tools._cuda_test_common import Driver, bf16_bits_to_f32_np, f32_to_bf16_bits_np, f32_to_bf16_rn_np as bf16
from tools.test_hy4_mla_reference import CHUNKS, EPS, frequencies, index_scores, select_groups, visibility


class Device:
    """Own a temporary primary context reference, allocations and cubin modules for one run."""

    def __init__(self, ordinal, pack, extra_packs=(), *, manifest_pins=None):
        self.driver = Driver()
        self.lib = self.driver.lib
        self.ordinal, self.pack = ordinal, pack
        self.packs = [(pack, ABI), *extra_packs]
        self.manifest_pins = manifest_pins or {}
        self.modules, self.allocs = [], []
        self.context = C.c_void_p()
        ptr, deviceptr, size = C.c_void_p, C.c_uint64, C.c_size_t
        for name, args in {
            "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
            "cuDevicePrimaryCtxRetain": [C.POINTER(ptr), C.c_int],
            "cuDevicePrimaryCtxRelease_v2": [C.c_int],
            "cuCtxPushCurrent_v2": [ptr], "cuCtxPopCurrent_v2": [C.POINTER(ptr)],
            "cuMemAlloc_v2": [C.POINTER(deviceptr), size], "cuMemFree_v2": [deviceptr],
            "cuMemsetD8_v2": [deviceptr, C.c_ubyte, size],
            "cuMemcpyHtoD_v2": [deviceptr, ptr, size], "cuMemcpyDtoH_v2": [ptr, deviceptr, size],
            "cuMemcpyDtoD_v2": [deviceptr, deviceptr, size], "cuCtxSynchronize": [],
        }.items():
            getattr(self.lib, name).argtypes = args

    def __enter__(self):
        device = C.c_int()
        self.driver.check(self.lib.cuDeviceGet(C.byref(device), self.ordinal))
        self.device = device.value
        capability = tuple(self.driver.device_attribute(self.device, a) for a in (75, 76))
        if capability != (8, 0):
            raise ValueError(f"SM80 device required for qualification, got {capability}")
        self.driver.check(self.lib.cuDevicePrimaryCtxRetain(C.byref(self.context), self.device))
        try:
            self.driver.check(self.lib.cuCtxPushCurrent_v2(self.context))
            try:
                self.functions = {}
                for pack, abi in self.packs:
                    modules, entries = self.driver.load_modules(pack, manifest_sha256=self.manifest_pins.get(pack))
                    self.modules.extend(modules)
                    if set(entries) != set(abi) or self.functions.keys() & entries.keys():
                        raise ValueError("the HY4 parity runner and cubin pack differ; rebuild with --build")
                    self.functions.update(entries)
            except BaseException:
                self.driver.unload(self.modules)
                self.driver.check(self.lib.cuCtxPopCurrent_v2(C.byref(self.context)))
                raise
        except BaseException:
            self.driver.check(self.lib.cuDevicePrimaryCtxRelease_v2(self.device))
            raise
        return self

    def __exit__(self, typ, exc, tb):
        try:
            self.driver.unload(self.modules)
        finally:
            self.driver.check(self.lib.cuCtxPopCurrent_v2(C.byref(self.context)))
            self.driver.check(self.lib.cuDevicePrimaryCtxRelease_v2(self.device))

    @contextmanager
    def scope(self):
        start = len(self.allocs)
        try:
            yield
        finally:
            while len(self.allocs) > start:
                self.driver.check(self.lib.cuMemFree_v2(self.allocs.pop()))

    def empty(self, shape, dtype, fill=255):
        n = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
        p = C.c_uint64()
        self.driver.check(self.lib.cuMemAlloc_v2(C.byref(p), n))
        self.allocs.append(p.value)
        self.driver.check(self.lib.cuMemsetD8_v2(p, fill, n))
        return p.value

    def write(self, data, dtype):
        x = np.ascontiguousarray(f32_to_bf16_bits_np(data) if dtype == "bf16" else data,
                                 dtype="<u2" if dtype == "bf16" else dtype)
        p = self.empty(x.shape, x.dtype)
        self.driver.check(self.lib.cuMemcpyHtoD_v2(p, x.ctypes.data, x.nbytes))
        return p

    def read(self, p, shape, dtype):
        x = np.empty(shape, dtype="<u2" if dtype == "bf16" else dtype)
        self.driver.check(self.lib.cuMemcpyDtoH_v2(x.ctypes.data, p, x.nbytes))
        return bf16_bits_to_f32_np(x) if dtype == "bf16" else x

    def copy(self, dst, src, size):
        if size:
            self.driver.check(self.lib.cuMemcpyDtoD_v2(dst, src, size))

    def run(self, name, grid, *args):
        self.driver.launch_manifest(self.functions[name], (*grid, 1), args, None)


def compare(report, name, actual, expected, *, atol=0, rtol=0, bf16=False):
    report.check(name, actual, expected, atol, rtol, bf16=bf16)


def device_chunks(dev, x, ref, report):
    h, n = x.heads, len(x.thw)
    def check_stage(name, actual, field, rows=slice(None), *, atol, rtol=0, bf16=True):
        compare(report, name, actual, ref[field][rows], atol=atol, rtol=rtol, bf16=bf16)
        if "pinned_stages" in ref:
            compare(report, name + "_vs_pinned", actual, ref["pinned_stages"][field][rows],
                    atol=atol, rtol=rtol, bf16=bf16)

    cap = x.window or n
    cache = dev.empty((cap, 576), "u2", fill=0)
    w = dev.write(x.weight, "bf16")
    norm, sink = dev.write(x.norm, "bf16"), dev.write(x.sinks, "f4")
    cs = [dev.empty((n,32), "f4") for _ in range(2)]
    inv = dev.write(x.inv, "f4")
    dev.run("hy4_rope_frequencies", (n,1), dev.write(x.thw, "i4"), inv, *cs)
    for ptr, name in zip(cs, ("cos", "sin"), strict=True):
        check_stage(name, dev.read(ptr, (n,32), "f4"), name, atol=2e-7, bf16=False)
    if x.index:
        a = x.index
        i_norm = dev.write(a["token_norm"], "bf16")
        pool_w = [dev.write(a[k], "f4") for k in ("w_value", "w_gate", "ape", "norm")]
        tail = dev.empty((3,128), "u2")
        group_cache = dev.empty((n//4,128), "u2")
        group_cs = [dev.empty((n//4,32), "f4") for _ in range(2)]
        dev.run("hy4_rope_frequencies", (n//4,1), dev.write(x.thw[:n//4*4:4], "i4"), inv, *group_cs)

    ring = np.zeros((cap,576), dtype="f4")
    past = 0
    eager_rows, absorbed_rows = [], []
    for length in CHUNKS:
        stop = past + length
        s = slice(past, stop)
        budget = x.budget if x.index and stop > x.budget * 4 else 0
        check_attention_shape(h, past, length, cap, x.window, budget)
        with dev.scope():
            cos, sin = (ptr + past*32*4 for ptr in cs)
            current = dev.empty((length,576), "u2")
            query = dev.write(x.raw_q[s], "bf16")
            dev.run("hy4_mla_prepare_kv", (length,1), dev.write(x.raw_kv[s], "bf16"), norm, cos, sin, current, EPS)
            dev.run("hy4_apply_rope", (length,h), query, cos, sin, query, 256)
            check_stage("query_rope", dev.read(query, (length,h,256), "bf16"), "q", s, atol=1e-5, rtol=.008)
            actual_chunk = dev.read(current, (length,576), "bf16")
            check_stage("prepared_kv", actual_chunk, "kv", s, atol=1e-5, rtol=.008)
            selected = 0
            if x.index:
                tail_n = past % 4
                work = dev.empty((tail_n + length,128), "u2")
                dev.copy(work, tail, tail_n * 256)
                fresh = work + tail_n * 256
                dev.run("hy4_index_norm_keys", (length,1),
                        dev.write(a["projected"][s], "bf16"), i_norm, fresh, EPS)
                check_stage("token_norm", dev.read(fresh, (length,128), "bf16"), "token", s, atol=1e-5, rtol=.008)
                old, filled = past // 4, stop // 4
                new = filled - old
                if new:
                    dev.run("hy4_index_pool", (new,1), work, *pool_w,
                            *(ptr + old*32*4 for ptr in group_cs), group_cache + old*256, EPS)
                    check_stage("group_key", dev.read(group_cache + old*256, (new,128), "bf16"),
                                "pooled", slice(old,filled), atol=2e-5, rtol=.008)
                dev.copy(tail, work + new*4*256, (stop % 4) * 256)
                if budget:
                    iq = dev.write(a["q"][s], "bf16")
                    dev.run("hy4_apply_rope", (length,16), iq, cos, sin, iq, 128)
                    check_stage("index_query_rope", dev.read(iq, (length,16,128), "bf16"),
                                "iq", s, atol=1e-5, rtol=.008)
                    scores = dev.empty((length,filled), "f4")
                    dev.run("hy4_index_scores", ((filled+3)//4,length), iq, dev.write(a["head"][s], "bf16"),
                            group_cache, scores, past, filled)
                    got = dev.read(scores, (length,filled), "f4")
                    expected = ref["scores"][s, :filled]
                    compare(report, "causal_groups", np.isneginf(got), np.isneginf(expected))
                    finite = np.isfinite(expected)
                    compare(report, "index_scores", got[finite], expected[finite], atol=2e-5, rtol=2e-5)
                    selected = dev.empty((length,budget), "i4")
                    dev.run("hy4_index_select", (length,1), scores, selected, past, filled, budget)
                    compare(report, "selected_groups", dev.read(selected, (length,budget), "i4"), ref["groups"][s])
            shp = (length,h,256)
            gate = dev.write(x.gate[s], "bf16")
            absolute = dev.empty((length,h,512), "f4")
            context = dev.empty((length,h,512), "f4")
            output = dev.empty(shp, "u2")
            dev.run("hy4_mla_absorb_query", (length,h), query, w, absolute)
            compare(report, "absorbed_query", dev.read(absolute, (length,h,512), "f4"), ref["absorbed_q"][s],
                    atol=4e-6, rtol=2e-5)
            dev.run("hy4_mla_absorbed_attention", (length,h), query, absolute, cache, current, selected,
                    sink, context, past, cap, x.window, budget)
            compare(report, "latent_context", dev.read(context, (length,h,512), "f4"), ref["context"][s],
                    atol=2e-5, rtol=2e-5)
            dev.run("hy4_mla_project_value", (length,h), context, w, gate, output)
            absorbed_rows.append(dev.read(output, shp, "bf16"))
            first = max(0, past + 1 - x.window) if x.window else 0
            expanded = dev.empty((stop-first,h,448), "u2")
            dev.run("hy4_mla_expand_kv", (stop-first,h), cache, current, w, expanded, past, cap, first)
            check_stage("expanded_kv", dev.read(expanded, (stop-first,h,448), "bf16"),
                        "expanded", slice(first,stop), atol=.0001, rtol=.01)
            dev.run("hy4_mla_eager_attention", (length,h), query, cache, current, expanded, selected, sink,
                    gate, output, past, cap, first, x.window, budget)
            eager_rows.append(dev.read(output, shp, "bf16"))
            dev.run("hy4_mla_commit", (min(length,cap),1), current, cache, past, length, cap)
            for i, row in enumerate(actual_chunk, start=past):
                ring[i % cap] = row
            stored = dev.read(cache, (cap,576), "bf16")
            compare(report, "cache_commit_bytes", stored.view("u4"), ring.view("u4"))
            compare(report, "cache_commit_bf16", stored, ring, bf16=True)
        past = stop
    eager, absorb = np.concatenate(eager_rows), np.concatenate(absorbed_rows)
    compare(report, "device_eager_vs_numpy_eager", eager, ref["eager"], atol=.004, rtol=.01, bf16=True)
    compare(report, "device_absorbed_vs_numpy_absorbed", absorb, ref["absorbed"], atol=.0001, rtol=.01, bf16=True)
    report.drift("device_eager_vs_device_absorbed", eager, absorb)
    if "pinned_eager" in ref:
        compare(report, "device_eager_vs_pinned_eager", eager, ref["pinned_eager"], atol=.0001, rtol=.01, bf16=True)
        report.drift("device_absorbed_vs_pinned_eager", absorb, ref["pinned_eager"])


def boundary(dev, report, sliding):
    # Both contexts cross their actual production limit. Uniform scores plus a per-head
    # sink give each visible token a known mass. A distinct marker per slot detects leakage.
    h, past, length = (64, 513, 5) if sliding else (32, 2047, 9)
    n = past + length
    cap, window, budget = (512, 512, 0) if sliding else (n, 0, 512)
    positions = np.arange(past, n)
    selected_ptr, selected = 0, None
    if not sliding:
        # Identity value projection, zero gates and identical slots give an exact
        # pooled vector before RMSNorm. Truncating this gain changes 64 BF16 channels.
        a = np.tile(np.array([1., 1.5], dtype="f4"), 64)
        keys = dev.write(np.broadcast_to(a, (4,128)), "bf16")
        weights = [dev.write(v, "f4") for v in (np.eye(128), np.zeros((128,128)), np.zeros((4,128)))]
        gain = np.full(128, 1.0038, dtype="f4")
        phases = [dev.write(v, "f4") for v in (np.ones(32), np.zeros(32))]
        out = dev.empty((128,), "u2")
        dev.run("hy4_index_pool", (1,1), keys, *weights, dev.write(gain, "f4"), *phases, out, EPS)
        unit = a / np.sqrt(np.float32(1.625) + EPS)
        compare(report, "analytic_fp32_pool_gain", dev.read(out, (128,), "bf16"), bf16(unit * gain), bf16=True)

        g = n // 4
        # Alternate signed, exact cutoff ties with an order that evicts old groups.
        group = np.arange(g)
        scores = np.where(positions[:, None] % 2, (group % 5 - 2), group).astype("f4")
        selected = select_groups(scores, positions, budget)
        selected_ptr = dev.empty(selected.shape, "i4")
        dev.run("hy4_index_select", (length,1), dev.write(scores, "f4"), selected_ptr, past, g, budget)
        compare(report, "production_group_ids", dev.read(selected_ptr, selected.shape, "i4"), selected)
    check_attention_shape(h, past, length, cap, window, budget)
    rng = np.random.default_rng(2048)
    packed = np.zeros((n,576), dtype="f4")
    packed[:, :512] = bf16(rng.uniform(-1, 1, (n,512)))
    old = np.zeros((cap,576), dtype="f4")
    for t in range(max(0,past-cap), past):
        old[t % cap] = packed[t]
    mask = visibility(positions, n, window, selected)
    sums = mask.astype("f4") @ packed[:, :512]
    sinks = np.linspace(-2, 8, h, dtype="f4")
    expected = sums[:, None, :] / (mask.sum(axis=-1)[:, None, None] + np.exp(sinks)[None, :, None])
    ctx = dev.empty((length,h,512), "f4")
    history, stage = dev.write(old, "bf16"), dev.write(packed[past:], "bf16")
    dev.run("hy4_mla_absorbed_attention", (length,h), dev.empty((length,h,256), "u2", 0),
            dev.empty((length,h,512), "f4", 0), history, stage,
            selected_ptr, dev.write(sinks, "f4"), ctx, past, cap, window, budget)
    compare(report, "production_context", dev.read(ctx, expected.shape, "f4"), expected, atol=2e-6, rtol=2e-5)
    # At full 2048-key/512-window capacity, zero queries make the BF16
    # probabilities uniform per head. Binary value markers give exact token counts.
    first = max(0, past + 1 - window) if sliding else 0
    slots = np.arange(n)
    markers = np.zeros((n,256), dtype="f4")
    markers[slots, slots % 251] = 1
    markers[:,251:] = np.column_stack((slots < 4, slots // 4 == 511, slots // 4 == 512,
                                       slots >= past, slots % 4 == 3))
    expansion = np.zeros((n-first,h,448), dtype="<u2")
    expansion[:,:,192:] = f32_to_bf16_bits_np(markers[first:])[:,None,:]
    out = dev.empty((length,h,256), "u2")
    dev.run("hy4_mla_eager_attention", (length,h), dev.empty((length,h,256), "u2", 0),
            history, stage, dev.write(expansion, "u2"), selected_ptr, dev.write(sinks, "f4"),
            0, out, past, cap, first, window, budget)
    counts = mask.astype("f4") @ markers
    probability = bf16(1 / (mask.sum(axis=-1, dtype="f4")[:,None] + np.exp(sinks)[None,:]))
    expected_eager = bf16(counts[:,None,:] * probability[:,:,None])
    compare(report, "production_eager_mask_and_sink", dev.read(out, expected_eager.shape, "bf16"),
            expected_eager, bf16=True)
    compare(report, "verification_keeps_prefix", dev.read(history, old.shape, "bf16"), old, bf16=True)

    # Only the first two proposals are accepted. Retry their rejected successors
    # with unmistakably different keys and inspect the real ring/page gather.
    accepted = 2
    dev.run("hy4_mla_commit", (accepted,1), stage, history, past, accepted, cap)
    old[(past + np.arange(accepted)) % cap] = packed[past:past+accepted]
    compare(report, "accepted_prefix_only", dev.read(history, old.shape, "bf16"), old, bf16=True)
    next_past = past + accepted
    retry = np.broadcast_to(np.array([31., -37.], dtype="f4")[:,None], (2,576))
    pos = next_past + 1
    group_ptr, pages = 0, 0
    if sliding:
        first = pos + 1 - window
    else:
        first = (pos // 4) * 4
        group_ptr = dev.write([pos // 4], "i4")
        pages = dev.write(np.arange((cap+63)//64), "i4")
    wanted = np.concatenate((packed[first:next_past], retry))
    result = dev.empty(wanted.shape, "u2")
    dev.run("hy4_mla_gather", (len(wanted),1), history, pages, dev.write(retry, "bf16"), group_ptr,
            result, next_past, 1, window, 64)
    compare(report, "retry_after_rejected_suffix", dev.read(result, wanted.shape, "bf16"), wanted, bf16=True)


def paged(dev, report, x):
    """Exercise the resident paged score, gather and compact eager launch on nonconsecutive physical pages."""
    h, past, length = x.heads, 130, 8
    n, bank_layer = past + length, 1
    rng = np.random.default_rng(130 + h)
    def rounded(shape):
        return bf16(rng.standard_normal(shape, dtype=np.float32))
    packed = rounded((n, 576))
    pages = np.array([2, 0, 1], dtype="i4")
    page_ptr = dev.write(pages, "i4")
    stage = dev.write(packed[past:], "bf16")
    positions = np.arange(past, n)
    grid = (length, 1)
    step, start = 4, 1_000_000
    theta = dev.write(x.inv, "f4")
    phase_ptr = [dev.empty((length,32), "f4") for _ in range(2)]
    dev.run("hy4_text_frequencies", grid, theta, *phase_ptr, start, step)
    thw = np.repeat((start + np.arange(length) * step)[:,None], 3, axis=1)
    for buf, expected in zip(phase_ptr, frequencies(thw, x.inv), strict=True):
        compare(report, "absolute_text_phase", dev.read(buf, (length,32), "f4"), expected, atol=2e-7)

    selected = None
    ids_ptr = 0
    if h == 32:
        # Other layers hold poison. Pointer starts inside physical page zero at this layer.
        old = np.full((3,3,64,576), np.nan, dtype="f4")
        for slot in range(past):
            old[pages[slot//64],bank_layer,slot%64] = packed[slot]
        cache = dev.write(old, "bf16") + bank_layer*64*576*2
        stride = 3*64
        k = rounded((n//4,128))
        old_index = np.full((3,3,16,128), np.nan, dtype="f4")
        for g in range(past//4):
            old_index[pages[g//16],bank_layer,g%16] = k[g]
        history = dev.write(old_index, "bf16") + bank_layer*16*128*2
        fresh = dev.write(k[past//4:], "bf16")
        iq, weights = rounded((length,16,128)), rounded((length,16))
        expected = index_scores(iq, weights, k, positions)
        qs, ws = dev.write(iq, "bf16"), dev.write(weights, "bf16")
        scores = dev.empty(expected.shape, "f4")
        for offset, count in ((0,3),(3,length-3)):
            dev.run("hy4_index_scores_paged", ((len(k)+3)//4,count), qs+offset*16*128*2,
                    ws+offset*16*2, history, page_ptr, fresh, scores+offset*len(k)*4, past,
                    len(k), 3*16, offset)
        got = dev.read(scores, expected.shape, "f4")
        finite = np.isfinite(expected)
        compare(report, "paged_score_mask", np.isneginf(got), np.isneginf(expected))
        compare(report, "paged_score_values", got[finite], expected[finite], atol=2e-5, rtol=2e-5)
        selected = select_groups(expected, positions, x.budget)
        ids_ptr = dev.empty(selected.shape, "i4")
        dev.run("hy4_index_select", grid, scores, ids_ptr, past, len(k), x.budget)
        compare(report, "paged_choose_groups", dev.read(ids_ptr, selected.shape, "i4"), selected)
    else:
        stride = 0
        old = np.zeros((x.window,576), dtype="f4")
        for slot in range(past-x.window, past):
            old[slot % x.window] = packed[slot]
        cache = dev.write(old, "bf16")
    mask = visibility(positions, n, x.window, selected)
    from tools.test_hy4_mla_reference import eager
    w = dev.write(x.weight, "bf16")
    sinks = dev.write(x.sinks, "f4")
    for row in range(length):
        with dev.scope():
            keys = packed[mask[row]]
            count = len(keys)
            gathered = dev.empty(keys.shape, "u2")
            gid = ids_ptr + row*x.budget*4 if ids_ptr else 0
            dev.run("hy4_mla_gather", (count,1), cache, page_ptr, stage, gid, gathered, past, row, x.window, stride)
            compare(report, "paged_gather", dev.read(gathered, keys.shape, "bf16"), keys, bf16=True)
            proj = dev.empty((count,h,448), "u2")
            dev.run("hy4_mla_expand_kv", (count,h), 0, gathered, w, proj, 0, count, 0)
            query = x.raw_q[row:row+1]
            dst = dev.write(query, "bf16")
            dev.run("hy4_mla_eager_attention", (1,h), dst, gathered, gathered+(count-1)*576*2, proj,
                    0, sinks, 0, dst, count-1, count, 0, 0, 0)
            dense = np.ones((1,count), dtype=bool)
            expanded = bf16(keys[:,:512] @ x.weight.transpose(0,2,1))
            want = eager(query, keys, expanded, x.sinks, dense, None)
            compare(report, "resident_compact_eager", dev.read(dst, want.shape, "bf16"), want,
                    atol=.004, rtol=.01, bf16=True)
