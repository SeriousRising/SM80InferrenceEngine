"""Strict compact-map, expansion, score and consumer replay against the original W8 arrays."""
import ctypes as C
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .faithful_suite import read_group
from .fixture import digest, faithful_work, logical_mask, metrics, pages_for, physical, tiles
from .reuse_geometry import batches, compact_map
from .reuse_pack import sha
from .w9 import FIXTURE, exact
from tools.test_hy4_mla_reference import select_groups

DENSE_FIXTURE = "9d5379ed4824f72abf356ea642744e48e8f6d464ad8b130d6f49b80d7e981a18"


class Cpu:
    def __init__(self, tmp):
        source = Path(__file__).parent
        lib = Path(tmp)/"reuse.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-ffp-contract=off", "-fPIC",
                        "-shared", str(source/"faithful_host.cpp"), str(source/"reuse_host.cpp"), "-o", str(lib)], check=True)
        self.lib = C.CDLL(str(lib))
        for symbol, ints, ptrs in (("project_compact",3,4),("index_scores",3,5),("consume_compact",9,12)):
            fn = getattr(self.lib,symbol)
            fn.restype = None
            fn.argtypes = [C.c_int]*ints+[C.c_void_p]*ptrs

    def call(self, symbol, dims, *values):
        if not all(a.flags.c_contiguous for a in values):
            raise ValueError("host replay needs original contiguous storage")
        getattr(self.lib,symbol)(*dims,*[x.ctypes.data for x in values])


def run_case(host, a, frozen):
    rows, heads, _ = a["q"].shape
    end = len(a["kv"])
    past = end-rows
    checks = {}
    selected = select_groups(np.zeros((rows,end//4),"f4"),np.arange(past,end),512) if heads==32 else None
    if "iq" in a:
        groups = end//4
        dots = np.zeros((rows,16,groups),"f4")
        scores = np.zeros((rows,groups),"f4")
        host.call("index_scores",(past,rows,groups),a["iq"],a["head"],a["pooled"],dots,scores)
        checks["raw_index_dots"] = metrics(dots, frozen["raw_dots"])
        checks["index_scores"] = metrics(scores, a["scores"])
        selected = select_groups(scores,np.arange(past,end),512)
    if selected is not None:
        checks["selected_ids"] = dict(passed=np.array_equal(selected,a["selected"]),elements=selected.size,
                                      mismatches=int(np.count_nonzero(selected!=a["selected"])))
    mask = logical_mask(a)
    page_ids = pages_for(past) if heads == 32 else None
    history, page_stride = physical(a["kv"],past,64,page_ids)
    staged = a["kv"][past:]
    outputs = {k:np.zeros_like(frozen[k]) for k in ("scaled","probability","ungated","sigmoid")}
    outputs["gated"] = np.zeros_like(a["q"])
    geometry, projection = [], []
    for first,count,capacity,stride,head_batch in batches(past,rows,heads):
        slots, compact, visible = compact_map(past,first,count,capacity,stride,selected)
        indices = np.flatnonzero(mask[first:first+count].any(axis=0))
        if not np.array_equal(slots,indices) or any(not np.array_equal(np.flatnonzero(mask[first+i]),v) for i,v in enumerate(visible)):
            raise ValueError("compact traversal disagrees with the per-query reference mask")
        gathered = np.empty((len(slots),576),"u2")
        committed = slots < past
        old = slots[committed]
        addresses = old%512 if page_ids is None else page_ids[old//64]*page_stride + old%64
        gathered[committed] = history[addresses]
        gathered[~committed] = staged[slots[~committed]-past]
        checks[f"packed_history_{first}"] = metrics(gathered, a["kv"][slots])
        used = len(slots)
        geom = dict(first=first, count=count, capacity=capacity, union_slots=used, head_batch=head_batch,
                    stripes=(heads+head_batch-1)//head_batch, map_bytes=4*(1+capacity+count*stride),
                    peak_expanded_bytes=capacity*head_batch*448*2, visible_pairs=sum(map(len,visible)),
                    once_projected_key_heads=used*heads, projected_bytes_written=used*heads*448*2)
        geometry.append(geom)
        for h0 in range(0,heads,head_batch):
            h1 = min(heads,h0+head_batch)
            h = h1-h0
            w = a["w"][h0:h1]
            wt = np.ascontiguousarray(w.reshape(-1,512).T)
            expanded = np.empty((used,h,448),"u2")
            host.call("project_compact",(end,used,h),gathered,w,wt,expanded)
            projection.append(metrics(expanded,frozen["expansion"][slots,h0:h1]))
            e = np.ascontiguousarray(expanded.transpose(1,0,2))
            score, prob = (np.zeros((count,h,stride),"u2") for _ in range(2))
            pv, gate, final = (np.empty((count,h,256),"u2") for _ in range(3))
            host.call("consume_compact",(first,count,past,end,heads,h0,h,stride,used),slots,compact,a["q"],a["kv"],e,
                      a["sinks"],a["gate"],score,prob,pv,gate,final)
            for i, ids in enumerate(visible):
                for key, data in (("scaled",score),("probability",prob)):
                    outputs[key][first+i,h0:h1][:,ids] = data[i,:,:len(ids)]
            for key,v in (("ungated",pv),("sigmoid",gate),("gated",final)):
                outputs[key][first:first+count,h0:h1] = v
    for k,v in outputs.items():
        checks[k] = metrics(v, a["expected"] if k=="gated" else frozen[k])
    if "archived" in a:
        checks["actual_module_hook"] = metrics(outputs["gated"],a["archived"])
    if "pinned_mask" in a:
        independent = np.unpackbits(a["pinned_mask"],axis=1,count=end,bitorder="little")
        if not np.array_equal(independent,mask):
            raise ValueError("frozen HF IndexPool mask differs")
    checks["causal_mask"] = dict(passed=True,elements=mask.size,mismatches=0)
    old = faithful_work(a)
    old_tiles = old["key_tiles_per_head_per_pass"]*heads
    new_tiles = sum((b["union_slots"]+15)//16*heads for b in geometry)
    used = sum(b["once_projected_key_heads"] for b in geometry)
    # Count issued arithmetic including padded rows and the 15 zero MMA inner terms in W8.
    bos = end == 1
    issued = 2*(used if bos else new_tiles*16)*448*512
    former = old["projection_rank1_mma"]*4096+2*old["bos_projection_scalar_fmas"]
    work = dict(w8=old, w8_projection_issued_flops=former, reuse_projection_issued_flops=issued,
                reuse_projection_active_flops=2*used*448*512,
                w8_scheduled_projection_channels=(1 if bos else 16)*old_tiles*832,
                reuse_scheduled_projection_channels=(1 if bos else 16)*new_tiles*448,
                w8_projection_weight_bytes_one_read_per_tile=2*old_tiles*832*512,
                reuse_projection_weight_bytes_one_read_per_tile=2*new_tiles*448*512,
                w8_projection_latent_logical_read_bytes=sum(len(ids) for _,ids,_ in tiles(a))*heads*3*512*2,
                reuse_projected_global_write_bytes=2*used*448,
                reuse_projection_latent_logical_read_bytes=2*used*512*(448 if bos else 7),
                reuse_active_consumer_projected_reads_bytes=2*old["visible_query_key_pairs"]*heads*448)
    return dict(passed=all(exact(c) for c in (*checks.values(),*projection)), checks=checks,
                expansion_stripes=projection,batches=geometry,work=work)


def test(bundle, names=None, *, dense=None):
    files = [(bundle/"fixture.npz",FIXTURE)]
    if dense:
        files.append((dense,DENSE_FIXTURE))
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        host = Cpu(tmp)
        for path, expected in files:
            if sha(path) != expected: raise ValueError(f"incorrect fixture digest for {path}")
            with np.load(path,allow_pickle=False) as archive:
                meta = json.loads(archive["metadata"].item())
                for name in meta["payload_sha256"]:
                    if names and name not in names: continue
                    a = read_group(archive,name+"/operands/")
                    frozen = read_group(archive,name+"/stages/")
                    if (digest(a),digest(frozen)) != (meta["payload_sha256"][name],meta["stage_sha256"][name]):
                        raise ValueError(f"incorrect operand/stage set for {name}")
                    results[name] = run_case(host,a,frozen)
                    print(name,results[name]["passed"],flush=True)
    if names and set(results)!=set(names): raise ValueError("unknown or absent case")
    return dict(format="hy4-reuse-prefill-cpu/v1",device_executed=False,fixture_sha256=FIXTURE,
                dense_fixture_sha256=DENSE_FIXTURE if dense else None,
                passed=bool(results) and all(c["passed"] for c in results.values()),cases=results)
