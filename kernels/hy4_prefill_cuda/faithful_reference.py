"""PINNED eager intermediates and portable ordered CPU replay on the same array bits."""

import ctypes as C
from pathlib import Path
from types import SimpleNamespace
import subprocess
import numpy as np
import torch
from .cpu_reference import hf, hf_mask, raw, tensor
from .fixture import logical_mask

STAGES = ("expansion", "scaled", "probability", "ungated", "sigmoid", "gated")
INDEX = ("raw_dots", "scores")


def pinned(data, cfg):
    q, kv, w, gate = (tensor(data[k]) for k in ("q", "kv", "w", "gate"))
    rows, heads, _ = q.shape
    end = len(kv)
    expanded = torch.nn.functional.linear(kv[:,:512].contiguous(), w.reshape(-1,512)).reshape(end,heads,448)
    kn, value = expanded.transpose(0,1).split((192,256),dim=-1)
    k = torch.cat((kn,kv[None,:,512:].expand(heads,-1,-1)),dim=-1)
    qt = q.transpose(0,1)[None]
    mask = hf_mask(data,cfg)
    visible = mask[0,0].eq(0).numpy()
    scaled = (qt @ k[None].transpose(2,3)) * .0625
    sink = torch.from_numpy(data["sinks"])
    out, p = hf.eager_attention_forward(SimpleNamespace(sinks=sink,num_key_value_groups=1,training=False),
                                         qt,k[None],value[None],mask,scaling=.0625)
    pw = p[0].transpose(0,1)
    sig = gate.sigmoid()
    stages = dict(expansion=raw(expanded),scaled=raw(scaled[0].transpose(0,1).masked_fill(
                    ~torch.from_numpy(visible[:,None,:]),0)),probability=raw(pw),ungated=raw(out[0]),
                  sigmoid=raw(sig),gated=raw(out[0]*sig))
    if "iq" in data:
        iq, pool, head = (tensor(data[k]).float() for k in ("iq","pooled","head"))
        dots = iq @ pool.T
        logits = ((head * (16**-.5 * 128**-.5))[:,None] @ dots.relu())[:,0]
        hidden = torch.arange(len(pool))[None,:] >= torch.arange(end-rows,end)[:,None]//4
        stages["raw_dots"] = dots.masked_fill(hidden[:,None],0).numpy()
        stages["scores"] = logits.masked_fill(hidden,-torch.inf).numpy()
    return stages, visible


class Host:
    def __init__(self, directory):
        lib = Path(directory) / "prefill-host.so"
        subprocess.run(["c++","-O3","-march=native","-std=c++17","-fPIC","-shared","-fopenmp",
                        "-ffp-contract=off",str(Path(__file__).with_name("faithful_host.cpp")),"-o",str(lib)], check=True)
        self.native = C.CDLL(str(lib))
        for name, ints, ptrs in (("expansion",2,4),("attention",3,11),("index_scores",3,5)):
            fn = getattr(self.native,name)
            fn.restype = None
            fn.argtypes = [C.c_int]*ints + [C.c_void_p]*ptrs

    def run(self, data):
        q,kv,w,g = [data[key] for key in ("q","kv","w","gate")]
        rows,h,_ = q.shape
        n = len(kv)
        mask = np.ascontiguousarray(logical_mask(data), dtype="u1")
        e = np.empty((n,h,448),dtype="u2")
        wt = np.ascontiguousarray(w.reshape(-1,512).T)
        def call(name, ints, arrays):
            if not all(v.flags.c_contiguous for v in arrays):
                raise ValueError("native replay requires contiguous arrays")
            getattr(self.native,name)(*ints,*[v.ctypes.data for v in arrays])
        call("expansion",(n,h),(kv,w,wt,e))
        s,p = [np.zeros((rows,h,n),dtype="u2") for _ in range(2)]
        pv,sig,y = [np.empty_like(q) for _ in range(3)]
        call("attention",(n,rows,h),(q,kv,e,mask,data["sinks"],g,s,p,pv,sig,y))
        out = dict(expansion=e,scaled=s,probability=p,ungated=pv,sigmoid=sig,gated=y)
        if "iq" in data:
            groups = len(data["pooled"])
            dots = np.zeros((rows,16,groups),dtype="f4")
            scores = np.empty((rows,groups),dtype="f4")
            call("index_scores",(n-rows,rows,groups),(data["iq"],data["head"],data["pooled"],dots,scores))
            out.update(raw_dots=dots,scores=scores)
        return out
