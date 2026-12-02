"""SM80 CUDA-event A/B of the sealed W8 release and the bounded KV producer/consumer."""
import ctypes as C
from contextlib import ExitStack, contextmanager
import json
import math
import statistics

import numpy as np

from .device_gate import device
from .faithful_suite import read_group, same_arrays
from .fixture import digest, logical_mask, metrics, pages_for, physical
from .reuse_cpu import DENSE_FIXTURE
from .reuse_geometry import batches, compact_map
from .reuse_pack import PACK, RELEASE_IMAGE, RELEASE_MANIFEST, TRACE_IMAGE, TRACE_MANIFEST, sha, signatures
from .w9 import FIXTURE, IMAGE, MANIFEST, MLA, event_pair, exact, write


def authenticate(directory, manifest_sha, image_sha=None):
    path = directory/"manifest.json"
    if sha(path) != manifest_sha:
        raise ValueError(f"incorrect manifest for {directory}")
    entries = json.loads(path.read_text())["kernels"]
    for file, expected in {(e["cubin"], e["sha256"]) for e in entries}:
        if (image_sha and image_sha != expected) or sha(directory/file) != expected:
            raise ValueError(f"incorrect cubin for {directory/file}")


@contextmanager
def load_functions(dev, directory, trace):
    modules, functions = dev.driver.load_modules(directory)
    try:
        expected = signatures(trace)
        if functions.keys() != expected.keys(): raise ValueError("unexpected KV reuse entry set")
        for name,(spec,_) in functions.items():
            signature = " ".join(f"{a['name']}:{a['type']}" for a in spec["arguments"])
            if (signature,spec["entry_symbol"],spec["num_warps"],spec["shared_memory_bytes"],
                spec.get("hidden_arguments",[])) != (expected[name],name,4,0,[]):
                raise ValueError(f"incorrect device ABI for {name}")
        yield functions
    finally:
        dev.driver.unload(modules)


def inputs(dev, a):
    rows, heads, _ = a["q"].shape
    end = len(a["kv"])
    past = end-rows
    indexed = heads == 32
    ids = pages_for(past)
    old, stride = physical(a["kv"],past,64,ids if indexed else None)
    p = dict(old=dev.write(old,"u2"), pages=dev.write(ids,"i4") if indexed else 0,
             staged=dev.write(a["kv"][past:],"u2"), page_stride=stride,
             original=dev.write(a["q"],"u2"), sinks=dev.write(a["sinks"],"f4"),
             selected=0, scores=0)
    for key in ("q","gate","w"):
        p[key] = dev.write(a[key],"u2")
    shapes = list(batches(past,rows,heads))
    p["map"] = dev.empty((max(1+cap+n*stride for _,n,cap,stride,_ in shapes),),"i4")
    p["expanded"] = dev.empty((max(cap*h for _,_,cap,_,h in shapes),448),"u2")
    common = []
    groups = end//4
    if "iq" in a:
        pooled, step = physical(a["pooled"],past//4,16,ids)
        p["scores"] = dev.empty((rows,groups),"f4")
        common.append(("hy4_prefill_index_scores",((rows+3)//4,(groups+15)//16,1),(
            dev.write(a["iq"],"u2"),dev.write(a["head"],"u2"),dev.write(pooled,"u2"),
            p["pages"],dev.write(a["pooled"][past//4:],"u2"),p["scores"],past,rows,groups,step)))
    if indexed:
        p["selected"] = dev.empty((rows,512),"i4")
        common.append(("hy4_index_select",(rows,1,1),(p["scores"],p["selected"],past,groups,512)))
    return p, common


def control(a, p):
    rows, heads, _ = a["q"].shape
    past = len(a["kv"])-rows
    tail = (p["w"],p["sinks"],p["gate"],p["q"],past,rows)
    if heads == 32:
        name = "hy4_prefill_dsa"
        args = (p["q"],p["old"],p["pages"],p["staged"],p["selected"],*tail,p["page_stride"])
    else:
        name = "hy4_prefill_swa"
        args = (p["q"],p["old"],p["staged"],*tail)
    return name, ((rows+15)//16,heads,1), args


def operations(a, p, trace=()):
    rows, heads, _ = a["q"].shape
    end = len(a["kv"])
    past = end-rows
    history = (p["old"],p["pages"],p["staged"])
    addr = (past,end,p["page_stride"])
    for geometry in batches(past,rows,heads):
        first, n, cap, stride, head_batch = geometry
        yield geometry, 0, ("hy4_reuse_positions",(1,1,1),(
            p["selected"],p["map"],past,first,n,cap,stride))
        for h0 in range(0,heads,head_batch):
            h = min(head_batch,heads-h0)
            yield geometry, h0, ("hy4_reuse_project",((cap+15)//16,h,7),(
                *history,p["w"],p["map"],p["expanded"],*addr,cap,h0))
            yield geometry, h0, ("hy4_reuse_consume",(n,h,1),(
                p["q"],*history,p["map"],p["expanded"],p["sinks"],p["gate"],p["q"],
                *addr,cap,stride,first,h0,heads,*trace))


def prepare(dev, functions, op):
    name, grid, args = op
    return dev.driver.prepare_launch(functions[name],grid,(128,1,1),0,args,None)


def elapsed(dev, events, launchers):
    start, end = events
    dev.driver.check(dev.lib.cuEventRecord(start,None))
    for launch in launchers: launch()
    dev.driver.check(dev.lib.cuEventRecord(end,None))
    dev.driver.check(dev.lib.cuEventSynchronize(end))
    duration = C.c_float()
    dev.driver.check(dev.lib.cuEventElapsedTime(C.byref(duration),start,end))
    if not math.isfinite(duration.value) or duration.value <= 0:
        raise ValueError("invalid CUDA event interval")
    return duration.value


def compact_trace(dev, functions, a, stages, p):
    rows, heads, _ = a["q"].shape
    end = len(a["kv"])
    selected = dev.read(p["selected"],(rows,512),"i4") if heads == 32 else None
    dims = {"scaled":(rows,heads,end),"probability":(rows,heads,end),
            "ungated":a["q"].shape,"sigmoid":a["q"].shape}
    traces = {k:dev.empty(s,"u2",fill=0) for k,s in dims.items()}
    checks = {}
    dev.copy(p["q"],p["original"],a["q"].nbytes)
    for geo, h0, op in operations(a,p,tuple(traces.values())):
        first, count, cap, stride, head_batch = geo
        prepare(dev,functions,op)()
        if op[0] == "hy4_reuse_positions":
            slots, compact, visible = compact_map(end-rows,first,count,cap,stride,selected)
            ref_mask = logical_mask(a)[first:first+count]
            wanted = np.flatnonzero(ref_mask.any(axis=0)).astype("i4")
            checks[f"union_length_{first}"] = same_arrays(dev.read(p["map"],(1,),"i4"),
                                                           np.array([len(slots)],"i4"))
            checks[f"positions_{first}"] = same_arrays(dev.read(p["map"]+4,(len(slots),),"i4"),wanted)
            got = dev.read(p["map"]+4*(1+cap),(count,stride),"i4")
            live = compact >= 0
            checks[f"compact_{first}"] = same_arrays(got[live],compact[live])
            diffs = sum(np.count_nonzero(ref_mask[i]) != len(v) or
                        not np.array_equal(np.flatnonzero(ref_mask[i]),v) for i,v in enumerate(visible))
            checks[f"causal_rows_{first}"] = dict(passed=not diffs,elements=ref_mask.size,mismatches=int(diffs))
        elif op[0] == "hy4_reuse_project":
            h = min(head_batch,heads-h0)
            # Compare the actual outputs, in-place per stripe, before the next producer can overwrite them.
            # Only the occupied union slots are part of the production ABI.
            for local in range(h):
                got = dev.read(p["expanded"]+local*cap*448*2,(len(slots),448),"u2")
                checks[f"expansion_{first}_{h0+local}"] = metrics(got,stages["expansion"][slots,h0+local])
    for name, shape in dims.items():
        checks[name] = metrics(dev.read(traces[name],shape,"u2"),stages[name])
    gated = dev.read(p["q"],a["q"].shape,"u2")
    checks["gated"] = metrics(gated,a["expected"])
    return checks, gated


def run_case(dev, events, release, trace, a, stages, warmup, repeat):
    p, common_ops = inputs(dev,a)
    common = [prepare(dev,dev.functions,op) for op in common_ops]
    candidate_ops = [op for _,_,op in operations(a,p)]
    candidate = [prepare(dev,release,op) for op in candidate_ops]
    w8 = [prepare(dev,dev.functions,control(a,p))]
    branches = {"w8":w8, "reuse":candidate}
    checks, samples = {}, {"attention":{}, "score_select_attention":{}}
    last = {}
    for mode, values in samples.items():
        for name in branches: values[name] = []
        for i in range(warmup+repeat):
            order = ("w8","reuse") if (i+warmup)%2==0 else ("reuse","w8")
            for name in order:
                if mode == "attention":
                    for launch in common: launch()
                dev.copy(p["q"],p["original"],a["q"].nbytes)
                launchers = branches[name] if mode=="attention" else common+branches[name]
                ms = elapsed(dev,events,launchers)
                # Validate each timed result after the stop event, preserving any failing sample.
                actual = dev.read(p["q"],a["q"].shape,"u2")
                last[name] = actual
                key = f"{name}_{mode}"
                if key not in checks or not np.array_equal(actual,a["expected"]):
                    if key not in checks or exact(checks[key]):
                        checks[key] = metrics(actual,a["expected"])
                if i >= warmup: values[name].append(ms)
        for name, times in values.items():
            values[name] = dict(samples_ms=times,median_ms=statistics.median(times))
    if p["scores"]:
        checks["common_ordered_scores"] = metrics(dev.read(p["scores"],a["scores"].shape,"f4"),a["scores"])
    if p["selected"]:
        checks["common_selected_ids"] = same_arrays(dev.read(p["selected"],a["selected"].shape,"i4"),a["selected"])
    if "archived" in a:
        checks["archived_hook_vs_expected"] = metrics(a["expected"],a["archived"])
    # Separate single-run operator events provide attribution. They are not summed as ticket latency.
    dev.copy(p["q"],p["original"],a["q"].nbytes)
    components = []
    for op, fn in zip(candidate_ops,candidate,strict=True):
        components.append(dict(symbol=op[0],grid=op[1],ms=elapsed(dev,events,[fn])))
    trace_checks, traced = compact_trace(dev,trace,a,stages,p)
    checks["reuse_release_vs_w8_release"] = metrics(last["reuse"],last["w8"])
    checks["reuse_release_vs_trace"] = metrics(last["reuse"],traced)
    common_pass = all(exact(v) for k,v in checks.items() if k.startswith(("common_","archived_")))
    return dict(passed=all(exact(v) for v in (*checks.values(),*trace_checks.values())),
                w8_vs_pinned_passed=common_pass and all(exact(v) for k,v in checks.items() if k.startswith("w8_")),
                reuse_vs_pinned_passed=common_pass and all(exact(checks["reuse_"+k]) for k in samples)
                    and all(exact(v) for v in trace_checks.values()),
                checks=checks,trace=trace_checks,events=samples,one_pass_component_events=components,
                common_symbols=[op[0] for op in common_ops])


def execute(args):
    bundle, root = args.bundle, args.pack_root
    authenticate(bundle/"packs/candidate",MANIFEST,IMAGE)
    authenticate(bundle/"packs/mla",MLA)
    authenticate(root/PACK,RELEASE_MANIFEST,RELEASE_IMAGE)
    authenticate(root/"trace",TRACE_MANIFEST,TRACE_IMAGE)
    files = [(bundle/"fixture.npz",FIXTURE)]
    if args.dense: files.append((args.dense,DENSE_FIXTURE))
    result = dict(format="hy4-reuse-prefill-events/v1",device_executed=True,device=args.device,
                  required_sm=80,complete=False,warmup=args.warmup,repeat=args.repeat,
                  timer="CUDA events on the default stream; alternating order, aliased Q restored before start",
                  w8_manifest=MANIFEST,w8_cubin=IMAGE,reuse_manifest=RELEASE_MANIFEST,reuse_cubin=RELEASE_IMAGE,
                  trace_manifest=TRACE_MANIFEST,trace_cubin=TRACE_IMAGE,mla_manifest=MLA,
                  fixture_sha256=[digest for _,digest in files],cases={})
    with ExitStack() as stack:
        archived = []
        names = set()
        for path, pin in files:
            if sha(path)!=pin: raise ValueError(f"incorrect pinned fixture at {path}")
            z = stack.enter_context(np.load(path,allow_pickle=False))
            meta = json.loads(z["metadata"].item())
            available = set(meta["payload_sha256"])
            if names & available: raise ValueError("overlapping case names")
            names |= available
            archived.append((z,meta))
        if args.case and not set(args.case)<=names: raise ValueError("unknown or absent selected cases")
        dev = stack.enter_context(device(args.device,bundle/"packs/candidate",bundle/"packs/mla"))
        release = stack.enter_context(load_functions(dev,root/PACK,False))
        trace = stack.enter_context(load_functions(dev,root/"trace",True))
        events = stack.enter_context(event_pair(dev))
        for z, meta in archived:
            for name in meta["payload_sha256"]:
                if args.case and name not in args.case: continue
                a = read_group(z,name+"/operands/")
                stages = read_group(z,name+"/stages/")
                if digest(a)!=meta["payload_sha256"][name] or digest(stages)!=meta["stage_sha256"][name]:
                    raise ValueError(f"wrong operand/stage digest for {name}")
                with dev.scope():
                    result["cases"][name] = run_case(dev,events,release,trace,a,stages,args.warmup,args.repeat)
                if args.json: write(args.json.with_suffix(".partial.json"),result)
                print(name,result["cases"][name]["passed"],flush=True)
    result.update(complete=True,passed=bool(result["cases"]) and all(v["passed"] for v in result["cases"].values()))
    for key in ("w8_vs_pinned_passed","reuse_vs_pinned_passed"):
        result[key] = all(v[key] for v in result["cases"].values())
    return result
