#!/usr/bin/env python3
"""Build or replay the optional ordered SM80 MLA pack against frozen upstream PyTorch outputs."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from kernels.hy4_mla_cuda.pack import ABI, DEFAULT_PACK, FIDELITY_ABI, build_fidelity

class Host:
    """Call the same arithmetic compiled for CPU, without a CUDA runtime or device."""
    def __init__(self, temp):
        import numpy as np
        self.np = np
        so = Path(temp) / "fidelity.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                        "-ffp-contract=off", "-fopenmp", "-fPIC", "-shared",
                        str(ROOT / "kernels/hy4_mla_cuda/fidelity_host.cpp"), "-o", str(so)], check=True)
        self.lib = C.CDLL(str(so))
        self.arrays = []
        for name, (_, _, abi) in {**FIDELITY_ABI, "hy4_apply_rope": ABI["hy4_apply_rope"]}.items():
            fn = getattr(self.lib, name)
            fn.restype = None
            fn.argtypes = [C.c_int, C.c_int] + [
                C.c_void_p if "*" in arg else C.c_float if arg.endswith(":fp32") else C.c_int for arg in abi.split()]

    @contextmanager
    def scope(self):
        start = len(self.arrays)
        try:
            yield
        finally:
            del self.arrays[start:]

    def keep(self, arr):
        self.arrays.append(arr)
        return arr.ctypes.data

    def empty(self, shape, dtype):
        return self.keep(self.np.empty(shape, dtype=dtype))

    def write(self, arr, dtype):
        from tools._cuda_test_common import f32_to_bf16_bits_np
        data = f32_to_bf16_bits_np(arr) if dtype == "bf16" else arr
        # A device upload owns its bytes. In-place kernels must never rewrite the
        # host fixture that supplies the next serial call.
        return self.keep(self.np.array(data, dtype="<u2" if dtype == "bf16" else dtype,
                                       order="C", copy=True))

    def read(self, ptr, shape, dtype):
        from tools._cuda_test_common import bf16_bits_to_f32_np
        typ = self.np.dtype("<u2" if dtype == "bf16" else dtype)
        count = int(self.np.prod(shape))
        memory = (C.c_ubyte * (count * typ.itemsize)).from_address(ptr)
        result = self.np.frombuffer(memory, typ).reshape(shape).copy()
        return bf16_bits_to_f32_np(result) if dtype == "bf16" else result

    def run(self, name, grid, *args):
        getattr(self.lib, name)(*grid, *args)


def compare_case(dev, x, golden, independent, eager, report):
    import numpy as np
    from tools.test_hy4_mla_reference import EPS, select_groups, visibility
    n, h = len(x.thw), x.heads
    inv = dev.write(x.inv, "f4")

    def phases(thw):
        rows = len(thw)
        cs = [dev.empty((rows,32), "f4") for _ in range(2)]
        dev.run("hy4_fidelity_frequencies", (rows,1), dev.write(thw, "i4"), inv, *cs, 0, 1)
        return cs

    cs = phases(x.thw)
    for field, ptr in zip(("cos","sin"), cs, strict=True):
        report.check("phase_"+field, dev.read(ptr, (n,32), "f4"), golden[field], 2e-7, 0)
    query = dev.write(x.raw_q, "bf16")
    dev.run("hy4_apply_rope", (n,h), query, *cs, query, 256)
    def bfcheck(name, actual, target):
        report.check(name, actual, target, .0001, .01, bf16=True)
    bfcheck("query_rope", dev.read(query, (n,h,256), "bf16"), golden["q"])
    kv = dev.empty((n,576), "u2")
    dev.run("hy4_fidelity_prepare_kv", (n,1), dev.write(x.raw_kv, "bf16"), dev.write(x.norm, "bf16"), *cs, kv, EPS)
    packed = dev.read(kv, (n,576), "bf16")
    bfcheck("prepared_kv", packed, golden["kv"])
    groups = None
    if x.index:
        a = x.index
        token = dev.empty((n,128), "u2")
        dev.run("hy4_fidelity_index_norm", (n,1), dev.write(a["projected"], "bf16"),
                dev.write(a["token_norm"], "bf16"), token, EPS)
        bfcheck("index_token", dev.read(token, (n,128), "bf16"), golden["token"])
        g = n//4
        pool = dev.empty((g,128), "u2")
        weights = [dev.write(a[k], "f4") for k in ("w_value","w_gate","ape","norm")]
        dev.run("hy4_fidelity_index_pool", (g,1), token, *weights, *phases(x.thw[:4*g:4]), pool, EPS)
        bfcheck("index_pool", dev.read(pool, (g,128), "bf16"), golden["pooled"])
        iq = dev.write(a["q"], "bf16")
        dev.run("hy4_apply_rope", (n,16), iq, *cs, iq, 128)
        bfcheck("index_query", dev.read(iq, (n,16,128), "bf16"), golden["iq"])
        scores = dev.empty((n,g), "f4")
        dev.run("hy4_fidelity_index_scores", ((g+3)//4,n), iq, dev.write(a["head"], "bf16"),
                0, 0, pool, scores, 0, g, 16, 0)
        actual = dev.read(scores, (n,g), "f4")
        valid = np.isfinite(independent["scores"])
        report.check("index_causal", np.isfinite(actual), valid, 0, 0)
        report.check("index_score", actual[valid], independent["scores"][valid], 2e-5, 2e-5)
        groups = select_groups(actual, np.arange(n), x.budget)
        report.check("index_ids", groups, independent["groups"], 0, 0)
    w = dev.write(x.weight, "bf16")
    ex = dev.empty((n,h,448), "u2")
    dev.run("hy4_fidelity_expand_kv", (n,h), kv, w, ex, n)
    expanded = dev.read(ex, (n,h,448), "bf16")
    bfcheck("kv_b", expanded, golden["expanded"])
    sink, gate = dev.write(x.sinks, "f4"), dev.write(x.gate, "bf16")
    mask = visibility(np.arange(n), n, x.window, groups)
    for row in range(n):
        with dev.scope():
            ids = mask[row]
            count = int(ids.sum())
            at = row*h*256*2
            # Eager operates in place on the query. A compact visible prefix is
            # equivalent to the resident gather, independently checked by the base pack.
            dev.run("hy4_fidelity_eager", (1,h), query+at, dev.write(packed[ids], "bf16"),
                    dev.write(expanded[ids], "bf16"), sink, gate+at, query+at, count, n, n)
    bfcheck("gated_eager", dev.read(query, (n,h,256), "bf16"), eager)


def compare_boundaries(dev, x, golden, independent, archive, report):
    import numpy as np
    from tools._cuda_test_common import bf16_bits_to_f32_np
    from tools.test_hy4_mla_reference import EPS, bf16, select_groups, visibility

    def field(name, shape, dtype="<u2"):
        arr = archive[name]
        if arr.dtype != np.dtype(dtype) or arr.shape != shape or hashlib.sha256(arr).hexdigest() != str(archive[name+".sha256"]):
            raise ValueError(f"invalid boundary fixture field {name}")
        return bf16_bits_to_f32_np(arr) if dtype == "<u2" else arr

    def check(name, got, want):
        report.check(name, got, want, .0001, .01, bf16=True)

    h, p = x.heads, report.prefix
    w, sink = dev.write(x.weight, "bf16"), dev.write(x.sinks, "f4")
    for label, k, q in (("one",1,1), ("three",3,3), ("decode",len(x.thw),1)):
        with dev.scope():
            kv = golden["kv"][:k]
            ex = dev.empty((k,h,448), "u2")
            dev.run("hy4_fidelity_expand_kv", (k,h), dev.write(kv,"bf16"), w, ex, k)
            expanded = dev.read(ex,(k,h,448),"bf16")
            expected = field(f"{p}.{label}.expanded", expanded.shape) if label != "decode" else golden["expanded"]
            check(label+"_kv_b",expanded,expected)
            ids = np.arange(k-q,k)
            mask = visibility(ids,k,x.window,independent["groups"][ids] if x.index else None)
            got = []
            for row, m in zip(ids,mask,strict=True):
                at = dev.write(golden["q"][row],"bf16")
                dev.run("hy4_fidelity_eager", (1,h),at,dev.write(kv[m],"bf16"),dev.write(expanded[m],"bf16"),
                        sink,dev.write(x.gate[row],"bf16"),at,int(m.sum()),q,k)
                got.append(dev.read(at,(h,256),"bf16"))
            check(label+"_gated",np.stack(got),field(f"{p}.{label}.gated",(q,h,256)))
    if not x.index:
        return
    a = x.index
    n, g, past, q = 2056, 514, 2047, 9
    tok = dev.empty((n,128),"u2")
    dev.run("hy4_fidelity_index_norm",(n,1),dev.write(field("long.raw",(n,128)),"bf16"),
            dev.write(a["token_norm"],"bf16"),tok,EPS)
    check("long_token",dev.read(tok,(n,128),"bf16"),field("long.token",(n,128)))
    weights = [dev.write(a[key],"f4") for key in ("w_value","w_gate","ape")]
    cosine, sine = dev.write(np.ones((g,32)),"f4"), dev.write(np.zeros((g,32)),"f4")
    pool = dev.empty((g,128),"u2")
    dev.run("hy4_fidelity_index_pool",(g,1),tok,*weights,dev.write(a["norm"],"f4"),cosine,sine,pool,EPS)
    native = dev.read(pool,(g,128),"bf16")
    check("long_pool_fp32_gain",native,field("long.native",(g,128)))
    dev.run("hy4_fidelity_index_pool",(g,1),tok,*weights,dev.write(bf16(a["norm"]),"f4"),cosine,sine,pool,EPS)
    cast = dev.read(pool,(g,128),"bf16")
    report.hf_cast("long_pool_hf_bf16_gain",cast,field("long.cast",(g,128)))
    report.gain_difference("long_gain_difference",native,cast)
    closed = past//4
    pages = np.arange((past+63)//64-1,-1,-1,dtype="i4")
    history = np.full((len(pages),2,16,128),np.nan,dtype="f4")
    ids = np.arange(closed)
    history[pages[ids//16],1,ids%16] = native[:closed]
    scores = dev.empty((q,g),"f4")
    dev.run("hy4_fidelity_index_scores",((g+3)//4,q),dev.write(field("long.iq",(q,16,128)),"bf16"),
            dev.write(field("long.head",(q,16)),"bf16"),dev.write(history,"bf16")+16*128*2,
            dev.write(pages,"i4"),dev.write(native[closed:],"bf16"),scores,past,g,32,0)
    got, want = dev.read(scores,(q,g),"f4"), field("long.scores",(q,g),"<f4")
    valid = np.isfinite(want)
    report.check("long_causal_mask",np.isfinite(got),valid,0,0)
    report.check("long_scores",got[valid],want[valid],2e-5,2e-5)
    if isinstance(dev,Host):
        selected = select_groups(got,np.arange(past,n),512)
    else:
        out = dev.empty((q,512),"i4")
        dev.run("hy4_index_select",(q,1),scores,out,past,g,512)
        selected = dev.read(out,(q,512),"i4")
    report.check("long_selected",selected,field("long.groups",(q,512),"<i4"),0,0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK.parent/"mla_fidelity")
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--nvcc")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pinned-capture", type=Path)
    parser.add_argument("--boundaries", type=Path, help="optional frozen one/three-row, decode and 2056-token upstream outputs")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not (args.build or args.cpu or args.execute):
        print(json.dumps({"dry_run": True, "entries": sorted(FIDELITY_ABI)}))
        return 0
    if args.build:
        manifest = build_fidelity(args.pack, args.nvcc)
        print(f"Built {len(manifest['kernels'])} ordered kernels in {args.pack}")
    if not (args.cpu or args.execute):
        return 0
    if not args.pinned_capture or args.cpu and args.execute:
        parser.error("select one of --cpu or --execute and provide --pinned-capture")
    import numpy as np
    from tools.test_hy4_mla import Report
    from tools.test_hy4_mla_reference import MODEL_SHA256, restore_fixture, restore_references
    report = Report()
    with ExitStack() as stack:
        if args.execute:
            from tools.test_hy4_mla_device import Device
            dev = stack.enter_context(Device(args.device, args.base_pack, [(args.pack,FIDELITY_ABI)]))
        else:
            dev = Host(stack.enter_context(tempfile.TemporaryDirectory()))
        archive = stack.enter_context(np.load(args.pinned_capture, allow_pickle=False))
        if (str(archive["format"]) != "hy4-pinned-mla-v3" or str(archive["model_sha256"]) != MODEL_SHA256
                or str(archive["index_key_norm_gain"]) != "checkpoint_fp32"):
            raise ValueError("expected pinned v3 checkpoint-native capture")
        digest = hashlib.sha256(args.pinned_capture.read_bytes()).hexdigest()
        boundaries = None
        if args.boundaries:
            boundaries = stack.enter_context(np.load(args.boundaries,allow_pickle=False))
            if (str(boundaries["format"]) != "hy4-fidelity-boundaries-v1" or str(boundaries["base_sha256"]) != digest
                    or str(boundaries["model_sha256"]) != MODEL_SHA256):
                raise ValueError("boundary capture provenance does not match the base capture")
        for h, name in ((32,"dsa32"),(64,"swa64")):
            x, eager = restore_fixture(archive,h,name)
            pinned = restore_references(archive,x,name,"pinned")
            ref = restore_references(archive,x,name)
            report.prefix = name
            with dev.scope():
                compare_case(dev,x,pinned,ref,eager,report)
            if boundaries is not None:
                with dev.scope():
                    compare_boundaries(dev,x,pinned,ref,boundaries,report)
    result = report.finish()
    result.pop("absorbed_vs_eager_1ulp_passed")
    result.update(device_executed=args.execute, math_contract="ordered_eager_checkpoint_fp32_gain",
                  capture_sha256=digest, boundaries_sha256=hashlib.sha256(args.boundaries.read_bytes()).hexdigest()
                  if args.boundaries else None, checks=report.rows)
    if args.execute:
        result["pack_manifest_sha256"] = {
            name: hashlib.sha256((path/"manifest.json").read_bytes()).hexdigest()
            for name,path in (("mla",args.base_pack),("mla_fidelity",args.pack))
        }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,v in report.rows.items():
        if "max_bf16_ulp" in v:
            print(f"{k} max_bf16_ulp={v['max_bf16_ulp']} over_one={v['exceeding_1ulp']}/{v['elements']} bits_differ={v['bit_mismatches']}")
    print(json.dumps({k:v for k,v in result.items() if k!="checks"}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
