"""Raw-word device parity and alternated projection-only and attention CUDA events."""
import ctypes as C
from contextlib import ExitStack
from itertools import groupby
import statistics
from typing import NamedTuple

import numpy as np

from .reuse_gate import authenticate as authenticate_w12
from .reuse_gate import device, elapsed, inputs, load_functions, operations, prepare
from .reuse_geometry import compact_map
from .reuse_pack import PACK as W12_PACK
from .reuse_pack import RELEASE_IMAGE, RELEASE_MANIFEST, TRACE_IMAGE, TRACE_MANIFEST
from .reuse_project32_v1 import CONTROL, IMAGE, MANIFEST, SYMBOL, authenticate, fixtures, projection_op, work
from .reuse_cpu import DENSE_FIXTURE
from .w9 import FIXTURE, IMAGE as W8_IMAGE, MANIFEST as W8_MANIFEST, MLA, event_pair, write

CONTROL_LABEL = "release16"


class Variant(NamedTuple):
    label: str
    symbol: str
    image: str
    manifest: str
    authenticate: object
    operation: object
    uses_wide_ctas: bool

    @property
    def branches(self):
        return CONTROL_LABEL,self.label


PROJECT32 = Variant("project32",SYMBOL,IMAGE,MANIFEST,authenticate,projection_op,True)
BRANCHES = PROJECT32.branches


def raw_words(actual, expected):
    if (actual.shape,actual.dtype) != (expected.shape,expected.dtype):
        raise ValueError("raw-word tensor shape or dtype differs")
    dtype = np.dtype(f"u{expected.itemsize}")
    a, b = actual.view(dtype), expected.view(dtype)
    equal = np.array_equal(a,b)
    check = dict(passed=bool(equal),elements=int(a.size),mismatches=0)
    if not equal:
        different = a != b
        i = np.unravel_index(np.argmax(different),a.shape)
        check.update(mismatches=int(np.count_nonzero(different)),first=list(map(int,i)),
                     actual_bits=int(a[i]),expected_bits=int(b[i]))
    return check


def occupancy(dev, functions, symbol):
    _, handle = functions[symbol]
    query = dev.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor
    query.argtypes = [C.POINTER(C.c_int),C.c_void_p,C.c_int,C.c_size_t]
    active = C.c_int()
    dev.driver.check(query(C.byref(active),handle,128,0))
    return dict(driver_max_ctas_per_sm=active.value,
                static_shared_bytes=dev.driver.func_attribute(handle,1),
                registers_per_thread=dev.driver.num_registers(handle),
                local_bytes_per_thread=dev.driver.local_size_bytes(handle))


def launch(dev, functions, op, branch, variant):
    return prepare(dev,functions,variant.operation(op) if branch == variant.label else op)


def alternating(warmup, repeat, sample, branches):
    times = {k:[] for k in branches}
    order = []
    for i in range(-warmup,repeat):
        pair = branches if i%2 == 0 else branches[::-1]
        for branch in pair:
            ms = sample(branch)
            if i >= 0:
                times[branch].append(ms)
        if i >= 0:
            order.append(list(pair))
    return dict(order=order, **{
        branch:dict(samples_ms=t,median_ms=statistics.median(t),minimum_ms=min(t),maximum_ms=max(t))
        for branch,t in times.items()
    })


def validate_projection(dev, p, capacity, heads, slots, stages, h0, *, padding):
    got = dev.read(p["expanded"],(heads,capacity,448),"u2")
    ref = stages["expansion"][slots,h0:h0+heads].transpose(1,0,2)
    checks = {"expansion":raw_words(got[:,:len(slots)],ref)}
    if padding:
        unused = got[:,len(slots):]
        mismatches = np.count_nonzero(unused != 0xffff)
        checks["padding"] = dict(passed=not mismatches,elements=int(unused.size),mismatches=int(mismatches))
    return checks


def parity(dev, functions, a, stages, p, batches, branch, variant):
    rows, heads, _ = a["q"].shape
    context = len(a["kv"])
    dims = dict(scaled=(rows,heads,context),probability=(rows,heads,context),
                ungated=a["q"].shape,sigmoid=a["q"].shape)
    traces = {key:dev.empty(shape,"u2",fill=0) for key,shape in dims.items()}
    checks = {}
    dev.copy(p["q"],p["original"],a["q"].nbytes)
    for geo, h0, op in operations(a,p,tuple(traces.values())):
        first, count, cap, stride, head_batch = geo
        slots, compact = batches[first]
        if op[0] == CONTROL:
            h = min(head_batch,heads-h0)
            dev.driver.check(dev.lib.cuMemsetD8_v2(p["expanded"],255,h*cap*448*2))
        launch(dev,functions,op,branch,variant)()
        if op[0] == "hy4_reuse_positions":
            checks[f"map_count_{first}"] = raw_words(dev.read(p["map"],(1,),"i4"),np.array([len(slots)],"i4"))
            checks[f"map_positions_{first}"] = raw_words(dev.read(p["map"]+4,(len(slots),),"i4"),slots)
            stored = dev.read(p["map"]+4*(1+cap),(count,stride),"i4")
            live = compact >= 0
            checks[f"map_compact_{first}"] = raw_words(stored[live],compact[live])
            if not all(c["passed"] for c in checks.values()):
                return checks  # A bad map cannot safely address KV or the workspace.
        elif op[0] == CONTROL:
            for stage, check in validate_projection(dev,p,cap,h,slots,stages,h0,padding=True).items():
                checks[f"{stage}_{first}_{h0}"] = check
    for key, shape in dims.items():
        checks[key] = raw_words(dev.read(traces[key],shape,"u2"),stages[key])
    checks["gated"] = raw_words(dev.read(p["q"],a["q"].shape,"u2"),a["expected"])
    return checks


def events_for_case(dev, events, functions, p, a, stages, maps, warmup, repeat, variant=PROJECT32):
    by_batch = [list(group) for _,group in groupby(operations(a,p),key=lambda item:item[0][0])]
    results = {}
    for group in by_batch:
        (first, _, cap, _, _), _, position = group[0]
        set_map = prepare(dev,functions,position)
        project = {branch:[launch(dev,functions,op,branch,variant) for _,_,op in group if op[0] == CONTROL]
                   for branch in variant.branches}
        _, last_head, last_op = group[-2]
        h = last_op[1][1]
        slots, _ = maps[first]

        def sample(branch):
            set_map()
            ms = elapsed(dev,events,project[branch])
            check = validate_projection(dev,p,cap,h,slots,stages,last_head,padding=False)["expansion"]
            if not check["passed"]:
                raise ValueError(f"{branch} timed expansion failure at batch {first}, head {last_head}: {check}")
            return ms

        results[str(first)] = alternating(warmup,repeat,sample,variant.branches)

    attention = {branch:[launch(dev,functions,op,branch,variant) for group in by_batch for _,_,op in group]
                 for branch in variant.branches}

    def sample(branch):
        dev.copy(p["q"],p["original"],a["q"].nbytes)
        ms = elapsed(dev,events,attention[branch])
        check = raw_words(dev.read(p["q"],a["q"].shape,"u2"),a["expected"])
        if not check["passed"]:
            raise ValueError(f"{branch} timed gated failure: {check}")
        return ms

    return dict(projection_by_query_batch=results, attention=alternating(warmup,repeat,sample,variant.branches))


def run_case(dev, events, release, trace, a, stages, warmup, repeat, variant):
    rows, heads, _ = a["q"].shape
    context = len(a["kv"])
    p, common = inputs(dev,a)
    for op in common:
        prepare(dev,dev.functions,op)()
    checks = {}
    selected = a.get("selected")
    if p["selected"]:
        checks["selected"] = raw_words(dev.read(p["selected"],(rows,512),"i4"),selected)
    if p["scores"]:
        checks["scores"] = raw_words(dev.read(p["scores"],a["scores"].shape,"f4"),a["scores"])
    report = dict(passed=False,common=checks,geometry={},raw_words={})
    if not all(c["passed"] for c in checks.values()):
        return report

    maps = {}
    for geo, _, op in operations(a,p):
        if op[0] != "hy4_reuse_positions":
            continue
        first, count, cap, stride, head_batch = geo
        slots, compact, _ = compact_map(context-rows,first,count,cap,stride,selected)
        maps[first] = slots, compact
        report["geometry"][str(first)] = dict(count=count,capacity=cap,used=len(slots),head_batch=head_batch,
            **{branch:work(used=len(slots),capacity=cap,heads=heads,context=context,
                           candidate=variant.uses_wide_ctas and branch==variant.label)
               for branch in variant.branches})
    for branch in variant.branches:
        words = parity(dev,trace,a,stages,p,maps,branch,variant)
        report["raw_words"][branch] = words
        if not all(c["passed"] for c in words.values()):
            return report

    # Trace variants prove intermediates. Also check the gated words from both release launch sequences.
    for branch in variant.branches:
        dev.copy(p["q"],p["original"],a["q"].nbytes)
        for _,_,op in operations(a,p):
            launch(dev,release,op,branch,variant)()
        check = raw_words(dev.read(p["q"],a["q"].shape,"u2"),a["expected"])
        report["raw_words"][branch]["release_gated"] = check
        if not check["passed"]:
            return report
    if events:
        report["events"] = events_for_case(dev,events,release,p,a,stages,maps,warmup,repeat,variant)
    report["passed"] = True
    return report


def execute(args, variant=PROJECT32, *, probe=None):
    w8, root = args.bundle, args.w12_packs
    authenticate_w12(w8/"packs/candidate",W8_MANIFEST,W8_IMAGE)
    authenticate_w12(w8/"packs/mla",MLA)
    authenticate_w12(root/W12_PACK,RELEASE_MANIFEST,RELEASE_IMAGE)
    authenticate_w12(root/"trace",TRACE_MANIFEST,TRACE_IMAGE)
    entry = variant.authenticate(args.candidate)
    result = dict(format=f"hy4-reuse-{variant.label}-device/v1",device_executed=True,
        device_ordinal=args.device,required_sm=80,complete=False,passed=False,
        pins=dict(w8_fixture=FIXTURE,dense_fixture=DENSE_FIXTURE,w8_manifest=W8_MANIFEST,
                  w8_cubin=W8_IMAGE,mla_manifest=MLA,w12_manifest=RELEASE_MANIFEST,w12_cubin=RELEASE_IMAGE,
                  w12_trace_manifest=TRACE_MANIFEST,w12_trace_cubin=TRACE_IMAGE,
                  **{f"{variant.label}_manifest":variant.manifest,f"{variant.label}_cubin":variant.image}),cases={})
    if not args.parity_only:
        result.update(warmup=args.warmup,repeat=args.repeat,scopes=dict(
            projection_by_query_batch="All head-stripe projections for one query batch with positions built before the start event.",
            attention="Positions, projections and consumers for all query batches. Q restore and common scoring/selection precede the start event.",
            method="Default-stream CUDA events and alternating paired order. Stage reads and output checks follow the stop event.",
            work="Projection payload counts at the CTA boundary, not measured HBM transactions. Issued FLOPs model padded rows and count separate multiply and add."),
        )
    partial = args.json.with_suffix(".partial.json") if args.json else None
    with ExitStack() as stack:
        dev = stack.enter_context(device(args.device,w8/"packs/candidate",w8/"packs/mla"))
        release = stack.enter_context(load_functions(dev,root/W12_PACK,False))
        trace = stack.enter_context(load_functions(dev,root/"trace",True))
        modules, funcs = dev.driver.load_modules(args.candidate)
        stack.callback(dev.driver.unload,modules)
        if set(funcs) != {variant.symbol} or funcs[variant.symbol][0] != entry:
            raise ValueError("incorrect loaded projection candidate ABI")
        release.update(funcs)
        traced_consumer = {**release, "hy4_reuse_consume":trace["hy4_reuse_consume"]}
        result["occupancy"] = {symbol:occupancy(dev,release,symbol) for symbol in (CONTROL,variant.symbol)}
        if probe:
            with dev.scope():
                result["adversarial"] = probe(dev,release)
            if not result["adversarial"]["passed"]:
                return result
        events = None if args.parity_only else stack.enter_context(event_pair(dev))
        for name,a,stages in fixtures(w8,args.dense,args.case):
            with dev.scope():
                try:
                    report = run_case(dev, events, release, traced_consumer, a, stages,
                                      args.warmup, args.repeat, variant)
                except ValueError as exc:
                    report = dict(passed=False,error=str(exc))
            result["cases"][name] = report
            if partial:
                write(partial,result)
            print(name,report["passed"],flush=True)
    result.update(complete=True,passed=all(v["passed"] for v in result["cases"].values()))
    return result
