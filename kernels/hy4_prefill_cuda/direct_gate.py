"""Same-input SM80 raw stages, resident component controls and CUDA events for true direct Q1."""
from contextlib import ExitStack
import ctypes as C
import json
import math
from pathlib import Path
import statistics
import numpy as np

from .direct_fixture import CASES
from .direct_pack import abi
from .faithful_suite import read_group, sha
from .fixture import digest, metrics, pages_for, physical
from .w9 import FIXTURE, MLA, event_pair, write
from kernels.hy4_mla_cuda.pack import FIDELITY_ABI
from tools.test_hy4_mla_device import Device

TRACE_MANIFEST = "bafc8250d5526375b1ff7dcf0e9c589ac2f3ebdac7b2705586f18a80110a778c"
ORDERED_MLA = "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a"
RELEASE = "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3"


def compare(got,want):
    if got.shape!=want.shape or got.dtype!=want.dtype:raise ValueError("incompatible stage")
    if want.dtype==np.int32 or want.dtype==np.bool_:
        wrong=int(np.count_nonzero(got!=want))
        return dict(passed=wrong==0,elements=want.size,mismatches=wrong)
    is_fp32=want.dtype==np.float32
    word="u4" if is_fp32 else "u2"
    if not np.array_equal(got.view(word),want.view(word)):
        check=metrics(got,want)
        check["passed"]=check["bit_mismatches"]==0 and check["unexpected_nonfinite_or_mask"]==0
        return check
    near=int(np.count_nonzero(np.abs(want)<=2**-10) if is_fp32 else np.count_nonzero((want&0x7fff)<=0x3a80))
    return dict(passed=True,elements=want.size,bit_mismatches=0,over_1ulp=0,max_ordered_ulp=0,
                near_zero_abs_threshold=2**-10,near_zero_elements=near,near_zero_over_1ulp=0,near_zero_max_ordered_ulp=0,
                unexpected_nonfinite_or_mask=0,reference_masked=int(np.isneginf(want).sum()) if is_fp32 else 0)


class Launch:
    def __init__(self,dev,events,functions,warmup,repeat,timed):
        self.dev,self.events,self.functions=dev,events,functions
        self.warmup,self.repeat,self.timed=warmup,repeat,timed
        self.times={}

    def run(self,name,grid,args,restore=None):
        dev=self.dev
        fn=dev.driver.prepare_launch(self.functions[name], (*grid,1), (128,1,1), 0, args, None)
        if not self.timed:
            fn()
            return
        begin,end=self.events
        elapsed=[]
        for i in range(self.warmup+self.repeat):
            if restore:dev.copy(*restore)
            dev.driver.check(dev.lib.cuEventRecord(begin,None))
            fn()
            dev.driver.check(dev.lib.cuEventRecord(end,None))
            dev.driver.check(dev.lib.cuEventSynchronize(end))
            ms=C.c_float()
            dev.driver.check(dev.lib.cuEventElapsedTime(C.byref(ms),begin,end))
            if i>=self.warmup:
                if not math.isfinite(ms.value) or ms.value<=0:raise ValueError("invalid CUDA event interval")
                elapsed.append(ms.value)
        self.times[name]=dict(samples_ms=elapsed,median_ms=statistics.median(elapsed),grid=[*grid,1])


def run_case(dev,launch,a,mode,n,offset,future):
    h=a["q"].shape[1]; past=n-1-offset; end=n+future
    physical_groups=end//4
    indexed=h==32; trace=mode=="trace"; ordinary=mode=="ordinary"
    pages=pages_for(past)
    page_ptr=dev.write(pages,"i4")
    kv=np.concatenate((a["kv"],a["future_kv"])) if future else a["kv"]
    old,stride=physical(kv,past,64,pages if indexed else None)
    old_ptr,staged=dev.write(old,"u2"),dev.write(kv[past:],"u2")
    checks,observed={}, {}
    selected=0
    if indexed:
        score_ptr=0
        if end>2048:
            pool=np.concatenate((a["pooled"],a["future_pool"])) if future else a["pooled"]
            pg,ps=physical(pool,past//4,16,pages)
            fresh=dev.write(pool[past//4:],"u2") if physical_groups>past//4 else 0
            score_ptr=dev.empty((1,physical_groups),"f4")
            args=[dev.write(a["iq"],"u2"),dev.write(a["head"],"u2"),dev.write(pg,"u2"),page_ptr,fresh,score_ptr,past]
            if ordinary:
                launch.run("hy4_fidelity_index_scores",((physical_groups+3)//4,1),
                           [*args,physical_groups,ps,offset])
            else:
                dots=dev.empty((1,16,physical_groups),"f4",fill=0) if trace else None
                launch.run("hy4_direct_q1_scores",((physical_groups+3)//4,1),
                           [*args,n-1,physical_groups,ps,*([dots] if trace else [])])
                if trace:
                    want=np.zeros((1,16,physical_groups),"f4");want[:,:,:n//4]=a["stage_raw_dots"]
                    checks["raw_index_dots"]=compare(dev.read(dots,want.shape,"f4"),want)
            want=np.full((1,physical_groups),-np.inf,"f4");want[:,:n//4]=a["scores"]
            observed["scores"]=dev.read(score_ptr,want.shape,"f4")
            checks["signed_index_scores"]=compare(observed["scores"],want)
        selected=dev.empty((1,512),"i4")
        launch.run("hy4_index_select",(1,1),[score_ptr,selected,n-1,physical_groups,512])
        observed["selected"]=dev.read(selected,(1,512),"i4")
        checks["selected"]=compare(observed["selected"],a["selected"])
        visible=4*min(511,(n-1)//4)+(n-1)%4+1
        mask=np.isin(np.arange(n)//4,observed["selected"][0])
        pinned_mask=np.unpackbits(a["pinned_mask"],axis=1,count=n,bitorder="little")[0].astype(bool)
        checks["absolute_causal_mask"]=compare(mask,pinned_mask)
    else:
        visible=min(n,512); mask=np.arange(n)>=n-visible
    slots=np.flatnonzero(mask)
    if len(slots)!=visible:raise ValueError("selected compact row count disagrees with the production geometry")
    gathered=dev.empty((visible,576),"u2")
    launch.run("hy4_mla_gather",(visible,1),[old_ptr,page_ptr if indexed else 0,staged,selected,gathered,past,offset,
                                             0 if indexed else 512,stride])
    checks["gathered_mla"]=compare(dev.read(gathered,(visible,576),"u2"),a["kv"][slots])
    exp=dev.empty((visible,h,448),"u2")
    launch.run("hy4_fidelity_expand_kv",(visible,h),[gathered,dev.write(a["w"],"u2"),exp,n])
    checks["expanded_kv"]=compare(dev.read(exp,(visible,h,448),"u2"),a["expansion"][slots])
    q=dev.write(a["q"],"u2"); original=dev.write(a["q"],"u2"); sinks=dev.write(a["sinks"],"f4")
    gate=dev.write(a["gate"],"u2"); restore=(q,original,a["q"].nbytes)
    if ordinary:
        launch.run("hy4_fidelity_eager",(1,h),[q,gathered,exp,sinks,gate,q,visible,1,n],restore)
    else:
        refs={key:a["stage_"+key] for key in ("scaled","probability","ungated","sigmoid")}
        ptrs=[dev.empty(ref.shape,"u2",fill=0) for ref in refs.values()] if trace else []
        launch.run("hy4_direct_q1_attention",(h,1),[q,gathered,exp,selected,sinks,gate,q,visible,n,*ptrs],restore)
        if trace:
            for (key,ref),p in zip(refs.items(),ptrs,strict=True):
                checks[key]=compare(dev.read(p,ref.shape,"u2"),ref)
    observed["gated"]=dev.read(q,a["expected"].shape,"u2")
    checks["gated"]=compare(observed["gated"],a["expected"])
    if "archived" in a:checks["actual_module_hook"]=compare(observed["gated"],a["archived"])
    return dict(passed=all(c["passed"] for c in checks.values()),checks=checks,kernel_events=launch.times),observed


def execute(args):
    if not args.fixture_sha256 or sha(args.fixture)!=args.fixture_sha256 or sha(args.bundle/"fixture.npz")!=FIXTURE:
        raise ValueError("strict direct-Q1 requires the pinned direct and W8 fixtures")
    cand=args.pack_root/"direct_q1";trace=args.pack_root/"trace";mla=args.bundle/"packs/mla"
    expected={"release":RELEASE,"trace":TRACE_MANIFEST,"mla":MLA,"ordinary":ORDERED_MLA}
    actual={k:sha(v/"manifest.json") for k,v in {"release":cand,"trace":trace,"mla":mla,"ordinary":args.mla_fidelity}.items()}
    if actual!=expected:raise ValueError(f"SM80 component pack pins differ: {actual}")
    names=args.case or list(CASES)
    if len(set(names))!=len(names) or not set(names)<=CASES.keys():raise ValueError("invalid or repeated case")
    report=dict(format="hy4-strict-q1-device/v1",complete=False,device_executed=True,sm=80,ordinal=args.device,
                candidate_gate="exact to pinned direct call and instrumented image",timing_scope="per-kernel CUDA events, resident gather/expansion/scorer/selector/attention",
                fixture_sha256=args.fixture_sha256,w8_fixture_sha256=FIXTURE,manifests=actual,warmup=args.warmup,repeat=args.repeat,cases={})
    with (np.load(args.fixture,allow_pickle=False) as fixture,np.load(args.bundle/"fixture.npz",allow_pickle=False) as w8,
          Device(args.device,mla,[(args.mla_fidelity,FIDELITY_ABI)]) as dev, ExitStack() as stack):
        events=stack.enter_context(event_pair(dev))
        functions={"ordinary":dev.functions}
        for mode,dir in (("release",cand),("trace",trace)):
            modules,specs=dev.driver.load_modules(dir);stack.callback(dev.driver.unload,modules)
            expected_abi=abi(mode=="trace")
            if set(specs)!=set(expected_abi):raise ValueError("invalid direct-Q1 entry set")
            for name,(spec,_) in specs.items():
                argspec=" ".join(f"{p['name']}:{p['type']}" for p in spec["arguments"])
                if (spec["entry_symbol"],argspec,spec["num_warps"],spec["shared_memory_bytes"])!=(name,expected_abi[name],4,0):
                    raise ValueError("invalid direct-Q1 launch ABI")
            functions[mode]={**dev.functions,**specs}
        meta=json.loads(fixture["metadata"].item())
        for name in names:
            c=meta["cases"][name]; saved=read_group(fixture,name+"/")
            if digest(saved)!=c["payload_sha256"]:raise ValueError(name+" operand digest")
            n=c["context"];base=c["source"]
            e=w8[base+"/stages/expansion"][:n].copy()
            e.reshape(-1)[saved.pop("expansion_index")]=saved.pop("expansion_words")
            if digest({"expansion":e})!=c["expansion_sha256"]:raise ValueError(name+" expansion digest")
            a={**saved,"expansion":e,**{k:w8[base+"/operands/"+k] for k in ("w","sinks")}}
            variants={};outputs={}
            for mode in ("release","trace","ordinary"):
                launcher=Launch(dev,events,functions[mode],args.warmup,args.repeat,mode!="trace")
                with dev.scope():
                    variants[mode],outputs[mode]=run_case(dev,launcher,a,mode,n,c["offset_in_ticket"],c["future"])
            instr={k:compare(outputs["trace"][k],v) for k,v in outputs["release"].items()}
            report["cases"][name]=dict(context=n,offset_in_ticket=c["offset_in_ticket"],future=c["future"],variants=variants,
                production_vs_trace=instr,passed=variants["release"]["passed"] and variants["trace"]["passed"] and all(v["passed"] for v in instr.values()))
            if args.json:write(args.json.with_suffix(".partial.json"),report)
            print(name,report["cases"][name]["passed"],flush=True)
    report.update(complete=True,passed=all(c["passed"] for c in report["cases"].values()),
                  ordinary_control_bit_exact=all(c["variants"]["ordinary"]["passed"] for c in report["cases"].values()))
    return report
